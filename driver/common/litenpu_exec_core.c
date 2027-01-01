/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 shared execution core owner: Context single-flight and
 * Session multi-async/thread-safe lifecycle/mode strategy, core-private
 * layout/allocation, submit/wait/cancel/batch orchestration, and context
 * admission diagnostics. Owner state lives in `litenpu_exec_io.c`,
 * `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`, and
 * `litenpu_exec_error.c`.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_runtime_diag.h"
#include "litenpu_runner_internal.h"
#include "litenpu_layout.h"
#include "litenpu_liveness.h"
#include "litenpu_exec_core.h"
#include "litenpu_exec_core_internal.h"
#include "litenpu_exec_core_private.h"

/* Freestanding Constants & Pool-Backed Object Capacities --------------------------------------- */

#ifndef LITENPU_SESSION_MAX_STATIC_IO
#define LITENPU_SESSION_MAX_STATIC_IO 16u
#endif
#ifndef LITENPU_SESSION_MAX_ASYNC_SLOTS
#define LITENPU_SESSION_MAX_ASYNC_SLOTS LITENPU_RUNNER_MAX_ARENA_SLOTS
#endif
#define LITENPU_SESSION_PREPACK_FUSE_MAX_IO 32u
#define LITENPU_SESSION_DYN_IO_ALIGN   16u
#ifndef LITENPU_CONTEXT_MAX_STATIC_IO
#define LITENPU_CONTEXT_MAX_STATIC_IO 16u
#endif
#ifndef LITENPU_CONTEXT_BATCH_LOCAL_ITEMS
#define LITENPU_CONTEXT_BATCH_LOCAL_ITEMS 16u
#endif

#define LITENPU_CTX_HOST_ALLOC_ALIGN    64u

LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_session_block_t) +
                      sizeof(struct litenpu_exec_core) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      session_fits_pool_slot);
LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_session_block_t) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      session_header_fits_pool_slot);
LITENPU_STATIC_ASSERT(sizeof(struct litenpu_exec_core) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      exec_core_fits_session_slot);
LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_context_block_t) <= LITENPU_POOL_CONTEXT_SLOT_BYTES,
                      context_fits_pool_slot);

/* Core State Accessors & Mode-Strategy Locking -------------------------------------------------- */

static size_t sess_align_up_size(size_t val, size_t align)
{
    return (val + (align - 1u)) & ~(align - 1u);
}

litenpu_device_t *litenpu_exec_core_dev(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->dev : NULL;
}

const litenpu_model_t *litenpu_exec_core_model(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->model : NULL;
}

const litenpu_session_cfg_t *litenpu_exec_core_get_cfg(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? &core->cfg : NULL;
}

const litenpu_core_caps_t *litenpu_exec_core_get_caps(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? &core->core_caps : NULL;
}

uint32_t litenpu_exec_core_get_num_inputs(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->num_inputs : 0u;
}

uint32_t litenpu_exec_core_get_num_outputs(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->num_outputs : 0u;
}

litenpu_exec_io_state_t *litenpu_exec_core_state_io(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->io : NULL;
}

litenpu_exec_shape_cache_state_t *litenpu_exec_core_state_shape_cache(
    const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->shape_cache : NULL;
}

litenpu_exec_async_state_t *litenpu_exec_core_state_async(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->async : NULL;
}

litenpu_exec_error_state_t *litenpu_exec_core_state_error(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->error : NULL;
}


static inline void core_lock_impl(litenpu_exec_core_t *core)
{
    if (core == NULL) {
        return;
    }
    if (core->has_os_mtx && core->dev != NULL && core->dev->hooks.mutex_lock != NULL) {
        core->dev->hooks.mutex_lock(core->dev->hooks.user_ctx, core->os_mtx);
    } else {
        litenpu_drv_spin_lock(&core->spin);
    }
}

static inline void core_unlock_impl(litenpu_exec_core_t *core)
{
    if (core == NULL) {
        return;
    }
    if (core->has_os_mtx && core->dev != NULL && core->dev->hooks.mutex_unlock != NULL) {
        core->dev->hooks.mutex_unlock(core->dev->hooks.user_ctx, core->os_mtx);
    } else {
        litenpu_drv_spin_unlock(&core->spin);
    }
}

void litenpu_exec_core_lock(litenpu_exec_core_t *core)
{
    core_lock_impl(core);
}

void litenpu_exec_core_unlock(litenpu_exec_core_t *core)
{
    core_unlock_impl(core);
}

static uint64_t sess_udiv64(uint64_t num, uint64_t den)
{
    uint64_t q = 0ULL;
    uint64_t r = 0ULL;
    int i;

    if (den == 0ULL) {
        return 0ULL;
    }
    if ((num >> 32) == 0ULL && (den >> 32) == 0ULL) {
        uint32_t n32 = (uint32_t)num;
        uint32_t d32 = (uint32_t)den;
        uint32_t q32 = 0u;
        uint32_t r32 = 0u;
        for (i = 31; i >= 0; --i) {
            r32 = (r32 << 1) | ((n32 >> (uint32_t)i) & 1u);
            if (r32 >= d32) {
                r32 -= d32;
                q32 |= (1u << (uint32_t)i);
            }
        }
        return (uint64_t)q32;
    }
    for (i = 63; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= den) {
            r -= den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    return q;
}


/* Core Storage Layout Helpers ------------------------------------------------------------------ */

/* P5.S2 moved the context batch-item pointer/cap from context IO state into the
 * async owner state (16 B LP64 / 8 B RV32). Preserve the pre-split context block
 * allocation size (and host-alloc failure diagnostic required_bytes) with a
 * zeroed trailing reserve instead of duplicating batch state. */
static size_t ctx_block_total_bytes(void)
{
    size_t legacy_batch_reserve = sess_align_up_size(
        sizeof(void *) + sizeof(uint32_t), sizeof(void *));
    return sess_align_up_size(sizeof(litenpu_exec_context_block_t), 8u) +
           sess_align_up_size(
               litenpu_exec_io_ctx_state_size() + legacy_batch_reserve, 8u);
}

static size_t core_arena_total_bytes(const litenpu_device_t *dev)
{
    bool host_alloc = (dev != NULL && dev->hooks.host_alloc != NULL);
    size_t total = 0u;

    total += sess_align_up_size(litenpu_exec_io_state_size(), 8u);
    total += sess_align_up_size(litenpu_exec_shape_cache_state_size(), 8u);
    total += sess_align_up_size(litenpu_exec_async_state_size(), 8u);
    total += sess_align_up_size(litenpu_exec_error_state_size(), 8u);
    if (!host_alloc) {
        total += sess_align_up_size(litenpu_exec_io_async_tracking_bytes(
            (uint32_t)LITENPU_SESSION_STATIC_ASYNC_SLOTS), 8u);
    }
    return total;
}

static size_t core_block_bytes(const litenpu_device_t *dev)
{
    return sess_align_up_size(sizeof(struct litenpu_exec_core), 8u) +
           core_arena_total_bytes(dev);
}

/* Context Block Allocation Helpers ------------------------------------------------------------- */

static void ctx_release_context_block(
    litenpu_device_t   *dev,
    litenpu_context_t  *ctx)
{
    bool owns_heap;
    int32_t slot;
    size_t block_total;

    if (ctx == NULL) {
        return;
    }
    owns_heap = ctx->owns_heap_struct;
    slot = ctx->static_slot;
    block_total = ctx_block_total_bytes();
    litenpu_drv_memzero((void *)ctx, block_total);
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ctx);
    } else if (slot >= 0) {
        litenpu_pool_release((dev != NULL) ? dev->pool : NULL,
                             LITENPU_POOL_CONTEXT, slot);
    }
}

static int ctx_core_block_alloc(
    litenpu_device_t       *dev,
    litenpu_exec_core_t   **core_out)
{
    litenpu_exec_core_t *core = NULL;
    size_t total = core_block_bytes(dev);

    *core_out = NULL;
    if (dev->hooks.host_alloc != NULL) {
        core = (litenpu_exec_core_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx, total, 64u);
        if (core == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(core, total);
        core->core_owns_heap = true;
        core->core_pool_slot = -1;
    } else {
        void *pool_block = NULL;
        int32_t slot = -1;
        int rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_SESSION,
                                    total, &pool_block, &slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        core = (litenpu_exec_core_t *)pool_block;
        litenpu_drv_memzero(core, total);
        core->core_owns_heap = false;
        core->core_pool_slot = slot;
    }
    *core_out = core;
    return LITENPU_OK;
}

static void ctx_core_block_free(
    litenpu_device_t   *dev,
    litenpu_exec_core_t *core)
{
    bool owns_heap;
    int32_t slot;
    size_t total;

    if (core == NULL) {
        return;
    }
    owns_heap = core->core_owns_heap;
    slot = core->core_pool_slot;
    total = (dev != NULL) ? core_block_bytes(dev) : sizeof(*core);
    litenpu_drv_memzero(core, total);
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, core);
    } else if (slot >= 0) {
        litenpu_pool_release((dev != NULL) ? dev->pool : NULL,
                             LITENPU_POOL_SESSION, slot);
    }
}



static void core_fini_resources(litenpu_exec_core_t *core)
{
    litenpu_device_t *dev;

    if (core == NULL) {
        return;
    }
    dev = core->dev;

    litenpu_exec_async_retire(core);

    if (core->runner != NULL) {
        litenpu_runner_destroy(core->runner);
        core->runner = NULL;
    }

    litenpu_exec_async_fini(core);
    litenpu_exec_shape_cache_fini(core);
    litenpu_exec_io_fini(core);
    litenpu_exec_async_ctx_fini(core);

    if (core->has_os_mtx && dev != NULL && dev->hooks.mutex_destroy != NULL &&
        core->os_mtx != NULL) {
        dev->hooks.mutex_destroy(dev->hooks.user_ctx, core->os_mtx);
        core->os_mtx = NULL;
        core->has_os_mtx = false;
    }
}

static int core_init_instance(
    litenpu_exec_core_t        *core,
    const litenpu_model_t      *model,
    litenpu_device_t           *dev,
    const litenpu_session_cfg_t *eff_cfg,
    void                       *ctx_io_storage)
{
    litenpu_model_cfg_t model_cfg;
    litenpu_runner_cfg_t rcfg;
    uint32_t probe_core;
    int rc;

    core->model = model;
    core->dev = dev;
    core->num_inputs = litenpu_model_num_inputs(model);
    core->num_outputs = litenpu_model_num_outputs(model);
    core->cfg = *eff_cfg;
    litenpu_drv_spin_init(&core->spin);

    {
        uint8_t *arena = (uint8_t *)core +
            sess_align_up_size(sizeof(struct litenpu_exec_core), 8u);
        core->io = litenpu_exec_io_state_init_zeroed(arena);
        arena += sess_align_up_size(litenpu_exec_io_state_size(), 8u);
        core->shape_cache = litenpu_exec_shape_cache_state_init_zeroed(arena);
        arena += sess_align_up_size(litenpu_exec_shape_cache_state_size(), 8u);
        core->async = litenpu_exec_async_state_init_zeroed(arena);
        arena += sess_align_up_size(litenpu_exec_async_state_size(), 8u);
        core->error = litenpu_exec_error_state_init_zeroed(arena);
        arena += sess_align_up_size(litenpu_exec_error_state_size(), 8u);
        if (core->io == NULL || core->shape_cache == NULL ||
            core->async == NULL || core->error == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        if (ctx_io_storage != NULL) {
            litenpu_exec_io_attach_ctx(core, ctx_io_storage);
        }
        if (dev->hooks.host_alloc != NULL) {
            uint32_t cap = (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS;
            size_t slots_bytes = litenpu_exec_async_slots_bytes(cap);
            size_t track_off = sess_align_up_size(slots_bytes, 8u);
            size_t track_bytes = sess_align_up_size(
                litenpu_exec_io_async_tracking_bytes(cap), 8u);
            size_t alloc_bytes = track_off + track_bytes;
            void *block = dev->hooks.host_alloc(
                dev->hooks.user_ctx, alloc_bytes, 64u);
            if (block == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            litenpu_drv_memzero(block, alloc_bytes);
            litenpu_exec_async_set_host_slots(core, block, cap, block);
            litenpu_exec_io_set_async_tracking(core,
                (uint8_t *)block + track_off, cap);
        } else {
            uint32_t cap = (uint32_t)LITENPU_SESSION_STATIC_ASYNC_SLOTS;
            size_t track_bytes = litenpu_exec_io_async_tracking_bytes(cap);
            litenpu_drv_memzero(arena, track_bytes);
            litenpu_exec_io_set_async_tracking(core, arena, cap);
        }
    }

    litenpu_runner_cfg_init_default(&rcfg);
    if (eff_cfg->override_runner_cfg) {
        rcfg.fallback_policy  = eff_cfg->fallback_policy;
        rcfg.preferred_core   = eff_cfg->preferred_core;
        rcfg.timeout_ms       = eff_cfg->timeout_ms;
        rcfg.enable_hw_baking = eff_cfg->enable_hw_baking;
    } else {
        litenpu_drv_memzero(&model_cfg, sizeof(model_cfg));
        rc = litenpu_model_get_cfg(model, &model_cfg);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rcfg.fallback_policy  = model_cfg.fallback_policy;
        rcfg.preferred_core   = model_cfg.preferred_core;
        rcfg.timeout_ms       = model_cfg.timeout_ms;
        rcfg.enable_hw_baking = model_cfg.enable_hw_baking;
    }
    rcfg.static_arena_buf   = eff_cfg->static_arena_buf;
    rcfg.static_arena_bytes = eff_cfg->static_arena_bytes;
    rcfg.static_desc_buf    = eff_cfg->static_desc_buf;
    rcfg.static_desc_cap    = eff_cfg->static_desc_cap;
    if (litenpu_sched_is_kernel_backend(dev)) {
        rcfg.preferred_core = LITENPU_CORE_ANY;
    }

    probe_core = (rcfg.preferred_core != LITENPU_CORE_ANY &&
                  rcfg.preferred_core < litenpu_get_num_cores(dev))
                     ? rcfg.preferred_core
                     : 0u;
    rc = litenpu_get_core_caps(dev, probe_core, &core->core_caps);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (eff_cfg->thread_safe &&
        dev->hooks.mutex_init != NULL &&
        dev->hooks.mutex_lock != NULL &&
        dev->hooks.mutex_unlock != NULL &&
        dev->hooks.mutex_destroy != NULL) {
        rc = dev->hooks.mutex_init(dev->hooks.user_ctx, &core->os_mtx);
        if (rc != LITENPU_OK) {
            return rc;
        }
        core->has_os_mtx = true;
    }

    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &core->runner);
    if (rc != LITENPU_OK) {
        return rc;
    }

    {
        uint32_t num_inputs = litenpu_model_num_inputs(model);
        uint32_t num_outputs = litenpu_model_num_outputs(model);
        rc = litenpu_exec_io_init_dyn(core, num_inputs, num_outputs);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    rc = litenpu_model_attach_child((litenpu_model_t *)(uintptr_t)model);
    if (rc != LITENPU_OK) {
        return rc;
    }
    core->model_attached = true;
    return LITENPU_OK;
}

int litenpu_exec_core_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out)
{
    litenpu_session_cfg_t eff_cfg;
    litenpu_exec_session_block_t *block = NULL;
    litenpu_session_t *s = NULL;
    litenpu_exec_core_t *core;
    litenpu_device_t *dev;
    size_t header_bytes;
    size_t total;
    int32_t slot = -1;
    int rc;

    if (model == NULL || sess_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *sess_out = NULL;
    dev = litenpu_model_get_device(model);
    if (dev == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_session_cfg_init_default(&eff_cfg);
    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    }
    header_bytes = sess_align_up_size(sizeof(litenpu_exec_session_block_t), 8u);
    total = header_bytes + core_block_bytes(dev);

    if (dev->hooks.host_alloc != NULL) {
        block = (litenpu_exec_session_block_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            total,
            64u
        );
        if (block == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(block, total);
        s = &block->handle;
        s->owns_heap_struct = true;
        s->static_slot      = -1;
    } else {
        void *pool_block = NULL;
        if (total > LITENPU_POOL_SESSION_SLOT_BYTES) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_SESSION,
                                total, &pool_block, &slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        block = (litenpu_exec_session_block_t *)pool_block;
        litenpu_drv_memzero(block, total);
        s = &block->handle;
        s->owns_heap_struct = false;
        s->static_slot      = slot;
    }
    block->owner_dev = dev;
    core = (litenpu_exec_core_t *)(void *)((uint8_t *)block + header_bytes);
    s->core = core;

    rc = core_init_instance(core, model, dev, &eff_cfg, NULL);
    if (rc != LITENPU_OK) {
        litenpu_exec_core_session_destroy(s);
        return rc;
    }
    *sess_out = s;
    return LITENPU_OK;
}

void litenpu_exec_core_session_destroy(litenpu_session_t *sess)
{
    litenpu_exec_session_block_t *block;
    litenpu_exec_core_t *core;
    litenpu_device_t *dev;
    litenpu_model_t *model = NULL;
    bool model_attached = false;
    bool owns_heap;
    int32_t slot;
    size_t header_bytes;
    size_t total;

    if (sess == NULL) {
        return;
    }
    block = (litenpu_exec_session_block_t *)(void *)sess;
    owns_heap = sess->owns_heap_struct;
    slot = sess->static_slot;
    core = sess->core;
    dev = block->owner_dev;
    header_bytes = sess_align_up_size(sizeof(litenpu_exec_session_block_t), 8u);
    if (core == NULL) {
        /* Partial block cleanup: recover the trailing core from the block,
         * finish any initialized core resources/model attachment, and release
         * the block through the device captured at allocation time. */
        core = (litenpu_exec_core_t *)(void *)((uint8_t *)block + header_bytes);
        if (core->dev != NULL) {
            dev = core->dev;
        }
        model = (litenpu_model_t *)(uintptr_t)core->model;
        model_attached = core->model_attached;
        core_fini_resources(core);
        total = header_bytes + ((dev != NULL) ? core_block_bytes(dev) :
                                sizeof(struct litenpu_exec_core));
        litenpu_drv_memzero((void *)block, total);
        if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, block);
        } else if (slot >= 0) {
            litenpu_pool_release((dev != NULL) ? dev->pool : NULL,
                                 LITENPU_POOL_SESSION, slot);
        }
        if (model_attached && model != NULL) {
            litenpu_model_release_child(model);
        }
        return;
    }
    if (core->dev != NULL) {
        dev = core->dev;
    }
    model = (litenpu_model_t *)(uintptr_t)core->model;
    model_attached = core->model_attached;

    core_fini_resources(core);
    total = header_bytes + ((dev != NULL) ? core_block_bytes(dev) :
                            sizeof(struct litenpu_exec_core));
    litenpu_drv_memzero((void *)block, total);
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, block);
    } else if (slot >= 0) {
        litenpu_pool_release((dev != NULL) ? dev->pool : NULL,
                             LITENPU_POOL_SESSION, slot);
    }
    if (model_attached && model != NULL) {
        litenpu_model_release_child(model);
    }
}

const char *litenpu_exec_core_session_last_error(const litenpu_session_t *sess)
{
    if (sess == NULL) {
        return "NULL session";
    }
    if (sess->core == NULL) {
        return "";
    }
    return litenpu_exec_error_session_get(sess->core);
}

uint64_t litenpu_exec_core_workspace_available_bytes(const litenpu_exec_core_t *core)
{
    if (core == NULL || core->runner == NULL) {
        return 0ULL;
    }
    return litenpu_runner_workspace_available_bytes(core->runner);
}

const litenpu_exec_core_t *litenpu_exec_session_core(const litenpu_session_t *sess)
{
    return (sess != NULL) ? sess->core : NULL;
}

litenpu_runner_t *litenpu_exec_core_runner(const litenpu_exec_core_t *core)
{
    return (core != NULL) ? core->runner : NULL;
}

static litenpu_bo_t *core_find_bo_by_host_ptr(
    litenpu_device_t *dev,
    const void       *ptr,
    uint64_t          need_bytes)
{
    litenpu_bo_t *found = NULL;
    uint32_t i;

    if (dev == NULL || ptr == NULL) {
        return NULL;
    }

    litenpu_dev_lock(dev);
    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL && found == NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u &&
                    bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP &&
                    bo->host_ptr == ptr &&
                    bo->size_bytes >= need_bytes) {
                    found = bo;
                    break;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u &&
                bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP &&
                bo->host_ptr == ptr &&
                bo->size_bytes >= need_bytes) {
                found = bo;
                break;
            }
        }
    }
    litenpu_dev_unlock(dev);
    return found;
}

int litenpu_exec_core_run(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    core_lock_impl(core);
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        litenpu_exec_error_session_set(core, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        core_unlock_impl(core);
        return LITENPU_ERR_NULL_PTR;
    }
    if (core->model != NULL &&
        (num_in != core->num_inputs || num_out != core->num_outputs)) {
        litenpu_exec_error_session_set(core, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        core_unlock_impl(core);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (litenpu_exec_async_has_inflight(core)) {
        litenpu_exec_error_session_set(core, "Session already has an in-flight async request", LITENPU_ERR_BUSY);
        core_unlock_impl(core);
        return LITENPU_ERR_BUSY;
    }
    rc = sess_run_locked(core, inputs, num_in, outputs, num_out,
                         0u, stats_out);
    core_unlock_impl(core);
    return rc;
}

int litenpu_exec_core_run_async(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    int rc;
    if (handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = sess_run_async_impl(
        core, inputs, num_in, outputs, num_out, 0u, false, false, true,
        handle_out, NULL);
    return rc;
}

int litenpu_exec_core_poll(
    litenpu_exec_core_t      *core,
    litenpu_async_handle_t  handle)
{
    litenpu_exec_async_slot_t *slot;
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    core_lock_impl(core);
    slot = litenpu_exec_async_find_slot(core, handle.handle_id);
    if (slot == NULL) {
        core_unlock_impl(core);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (litenpu_exec_async_slot_is_sync_fallback(slot)) {
        rc = litenpu_exec_async_slot_saved_rc(slot);
        if (rc == LITENPU_OK) {
            litenpu_exec_error_session_clear(core);
            rc = LITENPU_POLL_DONE;
        } else {
            litenpu_exec_error_session_set(core, "Async fallback operation failed", rc);
        }
        core_unlock_impl(core);
        return rc;
    }
    if (litenpu_exec_async_slot_failed_cleanup(slot)) {
        rc = litenpu_exec_async_slot_saved_rc(slot);
        if (rc >= 0) {
            rc = LITENPU_ERR_BUSY;
        }
        litenpu_exec_error_session_set(core, "Async request failed or was cancelled", rc);
        core_unlock_impl(core);
        return rc;
    }
    if (litenpu_exec_async_slot_poll_completed(slot)) {
        litenpu_exec_error_session_clear(core);
        core_unlock_impl(core);
        return LITENPU_POLL_DONE;
    }
    rc = litenpu_runner_poll_async(core->runner,
                                   litenpu_exec_async_slot_req(slot));
    if (rc == LITENPU_POLL_PENDING) {
        core_unlock_impl(core);
        return LITENPU_POLL_PENDING;
    }
    if (rc == LITENPU_POLL_DONE) {
        litenpu_run_stats_t st;
        int frc;
        litenpu_drv_memzero(&st, sizeof(st));
        frc = litenpu_runner_finish_async(
            core->runner, litenpu_exec_async_slot_req(slot), 0ULL, 0ULL, &st);
        if (frc != LITENPU_OK) {
            if (frc >= 0) {
                frc = LITENPU_ERR_BACKEND;
            }
            litenpu_exec_async_slot_set_failed(slot, frc);
            litenpu_exec_error_session_set(core, "Async poll finish failed", frc);
            core_unlock_impl(core);
            return frc;
        }
        litenpu_exec_async_slot_mark_poll_done(slot, LITENPU_OK, &st);
        litenpu_exec_error_session_clear(core);
        core_unlock_impl(core);
        return LITENPU_POLL_DONE;
    }
    if (rc >= 0) {
        rc = LITENPU_ERR_BACKEND;
    }
    litenpu_exec_async_slot_set_failed(slot, rc);
    litenpu_exec_error_session_set(core, "Async poll failed", rc);
    core_unlock_impl(core);
    return rc;
}

int litenpu_exec_core_wait(
    litenpu_exec_core_t      *core,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out)
{
    litenpu_exec_async_slot_t *slot;
    litenpu_runner_async_t req_copy;
    litenpu_run_stats_t    local_stats;
    uint64_t               hw_cyc = 0ULL;
    uint64_t               stl_cyc = 0ULL;
    int                    rc = LITENPU_OK;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));

    core_lock_impl(core);
    slot = litenpu_exec_async_find_slot(core, handle.handle_id);
    if (slot == NULL) {
        litenpu_exec_error_session_set(core, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        core_unlock_impl(core);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (litenpu_exec_async_slot_waiting(slot)) {
        litenpu_exec_error_session_set(core, "Async handle already being waited", LITENPU_ERR_BUSY);
        core_unlock_impl(core);
        return LITENPU_ERR_BUSY;
    }
    if (litenpu_exec_async_slot_is_sync_fallback(slot)) {
        rc = litenpu_exec_async_slot_saved_rc(slot);
        if (stats_out != NULL) {
            litenpu_drv_memcpy(stats_out, litenpu_exec_async_slot_saved_stats(slot),
                               sizeof(local_stats));
        }
        if (rc == LITENPU_OK) {
            litenpu_exec_error_session_clear(core);
        } else {
            litenpu_exec_error_session_set(core, "Async fallback operation failed", rc);
        }
        litenpu_exec_async_clear_slot(core, slot);
        core_unlock_impl(core);
        return rc;
    }
    if (litenpu_exec_async_slot_failed_cleanup(slot)) {
        rc = litenpu_exec_async_slot_saved_rc(slot);
        if (rc >= 0) {
            rc = LITENPU_ERR_BUSY;
        }
        litenpu_exec_error_session_set(core, "Async request failed or was cancelled", rc);
        litenpu_exec_async_clear_slot(core, slot);
        core_unlock_impl(core);
        return rc;
    }
    if (litenpu_exec_async_slot_poll_completed(slot)) {
        litenpu_run_stats_t st_copy = *litenpu_exec_async_slot_saved_stats(slot);
        local_stats = st_copy;
        rc = litenpu_exec_async_slot_unpack_outputs(core, slot);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Async output unpack failed", rc);
            litenpu_exec_async_clear_slot(core, slot);
            core_unlock_impl(core);
            return rc;
        }
        if (stats_out != NULL) {
            litenpu_drv_memcpy(stats_out, &local_stats, sizeof(local_stats));
        }
        litenpu_exec_error_session_clear(core);
        litenpu_exec_async_clear_slot(core, slot);
        core_unlock_impl(core);
        return LITENPU_OK;
    }

    litenpu_exec_async_slot_set_waiting(slot, true);
    req_copy      = *litenpu_exec_async_slot_req(slot);
    core_unlock_impl(core);

    {
        uint32_t eff_tmo  = (timeout_ms > 0u) ? timeout_ms : core->cfg.timeout_ms;
        rc = litenpu_wait_with_stats(core->dev, req_copy.fence, eff_tmo, &hw_cyc, &stl_cyc);
        if (rc == LITENPU_ERR_HAL_TIMEOUT) {
            int post_p = litenpu_runner_poll_async(core->runner, &req_copy);
            if (post_p == LITENPU_POLL_PENDING) {
                core_lock_impl(core);
                slot = litenpu_exec_async_find_slot(core, handle.handle_id);
                if (slot != NULL) {
                    litenpu_exec_async_slot_set_req(slot, &req_copy);
                    litenpu_exec_async_slot_set_waiting(slot, false);
                }
                litenpu_exec_error_session_set(core, "Async wait timed out", LITENPU_ERR_HAL_TIMEOUT);
                core_unlock_impl(core);
                return LITENPU_ERR_HAL_TIMEOUT;
            }
            if (post_p == LITENPU_POLL_DONE) {
                rc = litenpu_runner_finish_async(
                    core->runner, &req_copy, 0ULL, 0ULL, &local_stats);
            } else {
                if (post_p >= 0) {
                    post_p = LITENPU_ERR_BACKEND;
                }
                core_lock_impl(core);
                slot = litenpu_exec_async_find_slot(core, handle.handle_id);
                if (slot != NULL) {
                    litenpu_exec_async_slot_set_req(slot, &req_copy);
                    litenpu_exec_async_slot_set_waiting(slot, false);
                    litenpu_exec_async_clear_slot(core, slot);
                }
                litenpu_exec_error_session_set(core, "Async wait failed", post_p);
                core_unlock_impl(core);
                return post_p;
            }
        } else if (rc == LITENPU_OK) {
            rc = litenpu_runner_finish_async(
                core->runner, &req_copy, hw_cyc, stl_cyc, &local_stats);
        } else {
            int post_p = litenpu_runner_poll_async(core->runner, &req_copy);
            if (post_p == LITENPU_POLL_PENDING) {
                core_lock_impl(core);
                slot = litenpu_exec_async_find_slot(core, handle.handle_id);
                if (slot != NULL) {
                    litenpu_exec_async_slot_set_req(slot, &req_copy);
                    litenpu_exec_async_slot_set_waiting(slot, false);
                }
                litenpu_exec_error_session_set(core, "Async wait failed", rc);
                core_unlock_impl(core);
                return rc;
            }
            if (post_p == LITENPU_POLL_DONE) {
                rc = litenpu_runner_finish_async(
                    core->runner, &req_copy, 0ULL, 0ULL, &local_stats);
            } else if (post_p < 0) {
                rc = post_p;
            }
        }
    }

    core_lock_impl(core);
    slot = litenpu_exec_async_find_slot(core, handle.handle_id);
    if (slot == NULL) {
        litenpu_exec_error_session_set(core, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        core_unlock_impl(core);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    litenpu_exec_async_slot_set_req(slot, &req_copy);
    litenpu_exec_async_slot_set_waiting(slot, false);

    if (rc != LITENPU_OK) {
        litenpu_exec_error_session_set(core, "litenpu_runner_wait_async failed", rc);
        litenpu_exec_async_clear_slot(core, slot);
        core_unlock_impl(core);
        return rc;
    }

    rc = litenpu_exec_async_slot_unpack_outputs(core, slot);
    if (rc != LITENPU_OK) {
        litenpu_exec_error_session_set(core, "Async output unpack failed", rc);
        litenpu_exec_async_clear_slot(core, slot);
        core_unlock_impl(core);
        return rc;
    }

    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &local_stats, sizeof(local_stats));
    }
    litenpu_exec_error_session_clear(core);
    litenpu_exec_async_clear_slot(core, slot);
    core_unlock_impl(core);
    return LITENPU_OK;
}

int litenpu_exec_core_cancel_async(
    litenpu_exec_core_t      *core,
    litenpu_async_handle_t  handle)
{
    litenpu_exec_async_slot_t *slot;
    litenpu_runner_async_t req_copy;
    int crc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    core_lock_impl(core);
    slot = litenpu_exec_async_find_slot(core, handle.handle_id);
    if (slot == NULL) {
        litenpu_exec_error_session_set(core, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        core_unlock_impl(core);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (litenpu_exec_async_slot_waiting(slot)) {
        litenpu_exec_error_session_set(core, "Async handle is being waited", LITENPU_ERR_BUSY);
        core_unlock_impl(core);
        return LITENPU_ERR_BUSY;
    }
    if (litenpu_exec_async_slot_is_sync_fallback(slot) ||
        litenpu_exec_async_slot_failed_cleanup(slot) ||
        litenpu_exec_async_slot_poll_completed(slot)) {
        litenpu_exec_error_session_set(core, "Async request already completed", LITENPU_ERR_JOB_NOT_FOUND);
        core_unlock_impl(core);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (!litenpu_exec_async_slot_req(slot)->active ||
        litenpu_exec_async_slot_req(slot)->fence.job_id == 0ULL) {
        litenpu_exec_error_session_set(core, "Async request is not submitted", LITENPU_ERR_BUSY);
        core_unlock_impl(core);
        return LITENPU_ERR_BUSY;
    }
    crc = litenpu_sched_cancel(core->dev, litenpu_exec_async_slot_req(slot)->fence);
    if (crc == LITENPU_OK) {
        req_copy = *litenpu_exec_async_slot_req(slot);
        (void)litenpu_runner_poll_async(core->runner, &req_copy);
        litenpu_exec_async_slot_set_req(slot, &req_copy);
        litenpu_exec_async_slot_set_failed(slot, LITENPU_ERR_BUSY);
        litenpu_exec_async_slot_set_waiting(slot, false);
        litenpu_exec_error_session_clear(core);
        core_unlock_impl(core);
        return LITENPU_OK;
    }
    if (crc == LITENPU_ERR_BUSY) {
        litenpu_exec_error_session_set(core, "Async request is in flight or ring-committed", crc);
    } else {
        litenpu_exec_error_session_set(core, "Scheduler cancel failed", crc);
    }
    core_unlock_impl(core);
    return crc;
}

static void sess_clear_async_slot_with_req_locked(
    litenpu_exec_core_t       *core,
    litenpu_exec_async_slot_t *slot)
{
    litenpu_runner_async_t *req;

    if (core == NULL || slot == NULL) {
        return;
    }
    req = litenpu_exec_async_slot_req(slot);
    if (req != NULL) {
        req->active = false;
    }
    litenpu_exec_async_clear_slot(core, slot);
}

static void sess_accum_run_stats(
    litenpu_run_stats_t       *agg,
    const litenpu_run_stats_t *src,
    bool                       sum_layer_counts)
{
    if (agg == NULL || src == NULL) {
        return;
    }
    agg->logical_ops += src->logical_ops;
    agg->padded_ops  += src->padded_ops;
    if (sum_layer_counts) {
        agg->total_layers        += src->total_layers;
        agg->hw_layers           += src->hw_layers;
        agg->cpu_fallback_layers += src->cpu_fallback_layers;
    } else {
        agg->total_layers         = src->total_layers;
        agg->hw_layers            = src->hw_layers;
        agg->cpu_fallback_layers  = src->cpu_fallback_layers;
    }
}

static void sess_finalize_agg_stats(
    litenpu_device_t    *dev,
    uint64_t             t0,
    litenpu_run_stats_t *agg,
    litenpu_run_stats_t *stats_out)
{
    uint64_t t1;

    if (agg == NULL) {
        return;
    }
    t1 = (dev != NULL && dev->ops != NULL && dev->ops->now_us != NULL)
             ? dev->ops->now_us(dev->bctx) : t0;
    agg->elapsed_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
    if (agg->elapsed_us > 0ULL && agg->logical_ops > 0ULL) {
        uint64_t gops_x100 = sess_udiv64(agg->logical_ops, agg->elapsed_us * 10ULL);
        agg->gops_x100 = (gops_x100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)gops_x100;
    }
    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, agg, sizeof(*agg));
    }
}

int litenpu_exec_core_run_batch(
    litenpu_exec_core_t          *core,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    litenpu_async_handle_t handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
    litenpu_run_stats_t    agg;
    uint64_t               t0;
    uint32_t               W;
    uint32_t               k;
    uint32_t               in_flight = 0u;
    uint32_t               head      = 0u;
    uint32_t               tail      = 0u;
    uint32_t                            run_flags;
    bool                                has_kernel_batch_api;
    int                                 rc = LITENPU_OK;

    if (core == NULL || items == NULL) {
        if (core != NULL) {
            core_lock_impl(core);
            litenpu_exec_error_session_set(core, "NULL argument in litenpu_session_run_batch", LITENPU_ERR_NULL_PTR);
            core_unlock_impl(core);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    /*
     * Batch flag contract: DMA_COHERENT_IO | GROUP_WAIT accepted; the
     * reserved/removed SPREAD bit is rejected with UNSUPPORTED_OP; unknown bits
     * are rejected with INVALID_ARG (unknown-bit precedence) before any item
     * preparation or device/backend call.
     */
    if (num_items == 0u ||
        (flags & ~(LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
                   LITENPU_BATCH_FLAG_SPREAD |
                   LITENPU_BATCH_FLAG_GROUP_WAIT)) != 0u) {
        core_lock_impl(core);
        litenpu_exec_error_session_set(core, "Invalid num_items or flags in litenpu_session_run_batch", LITENPU_ERR_INVALID_ARG);
        core_unlock_impl(core);
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((flags & LITENPU_BATCH_FLAG_SPREAD) != 0u) {
        core_lock_impl(core);
        litenpu_exec_error_session_set(core, "LITENPU_BATCH_FLAG_SPREAD is unsupported", LITENPU_ERR_UNSUPPORTED_OP);
        core_unlock_impl(core);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    core_lock_impl(core);
    if (litenpu_exec_async_has_inflight(core)) {
        litenpu_exec_error_session_set(core, "Session already has an in-flight async request", LITENPU_ERR_BUSY);
        core_unlock_impl(core);
        return LITENPU_ERR_BUSY;
    }
    core_unlock_impl(core);
    run_flags = flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO;

    litenpu_drv_memzero(handles, sizeof(handles));
    litenpu_drv_memzero(&agg, sizeof(agg));
    t0 = (core->dev->ops->now_us != NULL) ? core->dev->ops->now_us(core->dev->bctx) : 0ULL;

    has_kernel_batch_api = litenpu_sched_kernel_batch_supported(core->dev);
    if (litenpu_runner_is_pure_hw_single_seg(core->runner) &&
        !litenpu_runner_forces_cpu(core->runner)) {
        if (!has_kernel_batch_api) {
            uint32_t want = num_items;
            if (want > litenpu_exec_async_slot_cap(core)) {
                want = litenpu_exec_async_slot_cap(core);
            }
            if (want > (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS) {
                want = (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS;
            }
            if (want > 1u) {
                (void)litenpu_runner_ensure_arena_slots(core->runner, want);
            }
        }
        W = litenpu_runner_num_arena_slots(core->runner);
        if (has_kernel_batch_api) {
            W = litenpu_runner_batch_capacity(core->runner);
        }
        if (W == 0u) {
            W = 1u;
        }
        if (W > litenpu_exec_async_slot_cap(core)) {
            W = litenpu_exec_async_slot_cap(core);
        }
        if (W > LITENPU_SESSION_MAX_ASYNC_SLOTS) {
            W = LITENPU_SESSION_MAX_ASYNC_SLOTS;
        }
        if (W > num_items) {
            W = num_items;
        }
    } else {
        W = 1u;
    }

    if (has_kernel_batch_api &&
        litenpu_runner_is_pure_hw_single_seg(core->runner) &&
        !litenpu_runner_forces_cpu(core->runner)) {
        uint32_t offset = 0u;
        while (offset < num_items) {
            uint32_t chunk = num_items - offset;
            litenpu_exec_async_slot_t *batch_slots[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            litenpu_runner_async_t *req;
            uint32_t graph_handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            litenpu_binding_table_t bt_copies[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            const void *bt_ptrs[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            litenpu_fence_t group_fence;
            uint64_t batch_hw  = 0ULL;
            uint64_t batch_stl = 0ULL;
            uint32_t eff_tmo   = (core->cfg.timeout_ms != 0u) ? core->cfg.timeout_ms : core->dev->default_timeout_ms;
            uint32_t c;
            uint32_t prepared = 0u;
            bool     use_batch_api = false;

            if (chunk > W) {
                chunk = W;
            }
            use_batch_api = (chunk > 1u) &&
                            (litenpu_runner_batch_capacity(core->runner) > 1u);
            litenpu_drv_memzero(batch_slots, sizeof(batch_slots));
            litenpu_drv_memzero(graph_handles, sizeof(graph_handles));
            litenpu_drv_memzero(bt_copies, sizeof(bt_copies));
            litenpu_drv_memzero(&group_fence, sizeof(group_fence));

            /* Lock session while preparing slots & copying bindings; `sess_lock -> dev_lock`. */
            core_lock_impl(core);
            if (use_batch_api) {
                litenpu_runner_batch_request_slices(core->runner, chunk);
            }
            for (c = 0u; c < chunk; ++c) {
                const litenpu_batch_item_t *it = &items[offset + c];
                if ((it->num_in > 0u && it->inputs == NULL) ||
                    (it->num_out > 0u && it->outputs == NULL)) {
                    rc = LITENPU_ERR_NULL_PTR;
                    litenpu_exec_error_session_set(core, "NULL item inputs/outputs in litenpu_session_run_batch", rc);
                    break;
                }
                rc = sess_run_async_locked(
                    core, it->inputs, it->num_in, it->outputs, it->num_out,
                    run_flags, true, use_batch_api, false, false,
                    use_batch_api ? c : 0u,
                    &handles[c], &batch_slots[c]);
                if (rc != LITENPU_OK) {
                    break;
                }
                litenpu_exec_async_slot_set_waiting(batch_slots[c], true);
                req = litenpu_exec_async_slot_req(batch_slots[c]);
                rc = litenpu_runner_kernel_graph_bind_request(
                    core->runner, req, &graph_handles[c], &bt_copies[c]);
                if (rc != LITENPU_OK) {
                    litenpu_exec_error_session_set(core, "litenpu_runner_kernel_graph_bind_request failed", rc);
                    break;
                }
                bt_ptrs[c]   = (const void *)&bt_copies[c];
                prepared    += 1u;
            }
            if (rc != LITENPU_OK) {
                if (use_batch_api) {
                    litenpu_runner_batch_request_slices(core->runner, 0u);
                    litenpu_runner_abort_batch_all(core->runner);
                } else {
                    litenpu_runner_abort_prepared_async(core->runner);
                }
                for (c = 0u; c < chunk; ++c) {
                    sess_clear_async_slot_with_req_locked(core, batch_slots[c]);
                }
                core_unlock_impl(core);
                return rc;
            }
            core_unlock_impl(core);

            /*
             * Kernel batch path: backend validates/maps public flags
             * (GROUP_WAIT -> NPU_BATCH_GROUP_FENCE) and returns the kernel group
             * fence; wait exactly once on that returned group fence. Without
             * GROUP_WAIT the backend still returns `group_fence` as the sole
             * batch handle because no per-submit fences are requested.
             */
            rc = litenpu_sched_submit_batch_ext(
                core->dev, graph_handles, bt_ptrs, prepared, flags, &group_fence);
            if (rc != LITENPU_OK) {
                core_lock_impl(core);
                if (rc == LITENPU_ERR_NOT_FOUND || rc == LITENPU_ERR_INVALID_ARG) {
                    litenpu_runner_kernel_graph_invalidate_active(core->runner);
                }
                if (use_batch_api) {
                    litenpu_runner_abort_batch_all(core->runner);
                } else {
                    litenpu_runner_abort_prepared_async(core->runner);
                }
                for (c = 0u; c < prepared; ++c) {
                    sess_clear_async_slot_with_req_locked(core, batch_slots[c]);
                }
                litenpu_exec_error_session_set(core, "submit_batch_ext failed", rc);
                core_unlock_impl(core);
                return rc;
            }

            rc = litenpu_sched_wait_fence_ext(
                core->dev, &group_fence, eff_tmo, &batch_hw, &batch_stl);
            if (rc != LITENPU_OK) {
                core_lock_impl(core);
                if (use_batch_api) {
                    litenpu_runner_abort_batch_all(core->runner);
                } else {
                    litenpu_runner_abort_prepared_async(core->runner);
                }
                for (c = 0u; c < prepared; ++c) {
                    sess_clear_async_slot_with_req_locked(core, batch_slots[c]);
                }
                litenpu_exec_error_session_set(core, "wait_fence_ext failed", rc);
                core_unlock_impl(core);
                return rc;
            }

            agg.hw_cycles    += batch_hw;
            agg.stall_cycles += batch_stl;

            core_lock_impl(core);
            for (c = 0u; c < prepared; ++c) {
                litenpu_exec_async_slot_t *sl = batch_slots[c];
                litenpu_runner_async_t *sreq = litenpu_exec_async_slot_req(sl);
                litenpu_run_stats_t fstats;
                int frc;

                litenpu_drv_memzero(&fstats, sizeof(fstats));
                if (sreq == NULL) {
                    frc = LITENPU_ERR_NULL_PTR;
                } else if (use_batch_api) {
                    frc = litenpu_runner_finish_batch_item(
                        core->runner, sreq->slot_idx, 0ULL, 0ULL, &fstats);
                } else {
                    frc = litenpu_runner_finish_async(
                        core->runner, sreq, 0ULL, 0ULL, &fstats);
                }
                if (frc == LITENPU_OK) {
                    frc = litenpu_exec_async_slot_unpack_outputs(core, sl);
                }
                litenpu_exec_async_clear_slot(core, sl);
                if (frc != LITENPU_OK && rc == LITENPU_OK) {
                    rc = frc;
                }
                if (frc == LITENPU_OK) {
                    sess_accum_run_stats(&agg, &fstats, false);
                }
            }
            core_unlock_impl(core);
            if (rc != LITENPU_OK) {
                return rc;
            }
            offset += prepared;
        }
    } else {
        /*
         * Direct/non-kernel batch path: items are submitted and waited in order
         * as one serial group; GROUP_WAIT keeps that deterministic serial group
         * wait semantics (no silent spread/overlap claim).
         */
        for (k = 0u; k < num_items; ++k) {
            if (in_flight == W) {
                litenpu_run_stats_t fstats;
                litenpu_drv_memzero(&fstats, sizeof(fstats));
                rc = litenpu_exec_core_wait(core, handles[head], 0u, &fstats);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto drain;
                }
                agg.hw_cycles    += fstats.hw_cycles;
                agg.stall_cycles += fstats.stall_cycles;
                sess_accum_run_stats(&agg, &fstats, false);
            }

            rc = sess_run_async_impl(
                core,
                items[k].inputs,
                items[k].num_in,
                items[k].outputs,
                items[k].num_out,
                run_flags,
                false,
                true,
                false,
                &handles[tail],
                NULL
            );
            if (rc != LITENPU_OK) {
                goto drain;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }

    drain:
        while (in_flight > 0u) {
            litenpu_run_stats_t fstats;
            int wrc;
            litenpu_drv_memzero(&fstats, sizeof(fstats));
            wrc = litenpu_exec_core_wait(core, handles[head], 0u, &fstats);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                agg.hw_cycles    += fstats.hw_cycles;
                agg.stall_cycles += fstats.stall_cycles;
                sess_accum_run_stats(&agg, &fstats, false);
            }
        }

        if (rc != LITENPU_OK) {
            core_lock_impl(core);
            if (litenpu_exec_error_session_is_empty(core)) {
                litenpu_exec_error_session_set(core, "Batch inference failed", rc);
            }
            core_unlock_impl(core);
            return rc;
        }
    }

    sess_finalize_agg_stats(core->dev, t0, &agg, stats_out);
    core_lock_impl(core);
    litenpu_exec_error_session_clear(core);
    core_unlock_impl(core);
    return LITENPU_OK;
}

int litenpu_exec_core_bm_model_run_batch(
    litenpu_session_t   *sess,
    const void          *batch_in,
    uint32_t             batch_size,
    uint32_t             sample_in_bytes,
    void                *batch_out,
    uint32_t             sample_out_bytes,
    litenpu_run_stats_t *stats_out)
{
    litenpu_exec_core_t *core;
    litenpu_run_stats_t agg;
    litenpu_bo_t       *in_bo;
    litenpu_bo_t       *out_bo;
    uint64_t            t0;
    uint64_t            t1;
    uint32_t            b;
    uint32_t            num_inputs;
    uint32_t            num_outputs;
    int                 rc = LITENPU_OK;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    core = sess->core;
    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (batch_in == NULL || batch_out == NULL) {
        litenpu_exec_error_session_set(core, "NULL argument in litenpu_bm_model_run_batch", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    if (batch_size == 0u || sample_in_bytes == 0u || sample_out_bytes == 0u) {
        litenpu_exec_error_session_set(core, "Zero batch_size or sample byte size", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    num_inputs = (core->model != NULL) ? litenpu_model_num_inputs(core->model) : 0u;
    num_outputs = (core->model != NULL) ? litenpu_model_num_outputs(core->model) : 0u;
    if (num_inputs != 1u || num_outputs != 1u) {
        litenpu_exec_error_session_set(core, "litenpu_bm_model_run_batch requires 1-IO model", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(&agg, sizeof(agg));
    core_lock_impl(core);
    if (litenpu_exec_async_has_inflight(core)) {
        litenpu_exec_error_session_set(core, "Session already has an in-flight async request", LITENPU_ERR_BUSY);
        core_unlock_impl(core);
        return LITENPU_ERR_BUSY;
    }

    in_bo  = core_find_bo_by_host_ptr(core->dev, batch_in, (uint64_t)batch_size * (uint64_t)sample_in_bytes);
    out_bo = core_find_bo_by_host_ptr(core->dev, batch_out, (uint64_t)batch_size * (uint64_t)sample_out_bytes);
    if (in_bo != NULL && out_bo != NULL) {
        rc = litenpu_runner_run_batch_bo(
            core->runner,
            in_bo,
            sample_in_bytes,
            out_bo,
            sample_out_bytes,
            batch_size,
            0u,
            stats_out
        );
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Batch BO inference failed", rc);
        } else {
            litenpu_exec_error_session_clear(core);
        }
        core_unlock_impl(core);
        return rc;
    }

    t0 = (core->dev->ops->now_us != NULL) ? core->dev->ops->now_us(core->dev->bctx) : 0ULL;

    if (litenpu_runner_is_pure_hw_single_seg(core->runner) &&
        !litenpu_runner_forces_cpu(core->runner)) {
        litenpu_runner_async_t reqs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        uint32_t               want = batch_size;
        uint32_t               nslots;
        uint32_t               W;
        if (want > (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS) {
            want = (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS;
        }
        if (want > 1u) {
            (void)litenpu_runner_ensure_arena_slots(core->runner, want);
        }
        nslots = litenpu_runner_num_arena_slots(core->runner);
        W = (nslots > 0u) ? nslots : 1u;
        uint32_t               in_flight = 0u;
        uint32_t               head      = 0u;
        uint32_t               tail      = 0u;

        if (W > LITENPU_RUNNER_MAX_ARENA_SLOTS) {
            W = LITENPU_RUNNER_MAX_ARENA_SLOTS;
        }
        if (W > batch_size) {
            W = batch_size;
        }
        litenpu_drv_memzero(reqs, sizeof(reqs));

        for (b = 0u; b < batch_size; ++b) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;

            if (in_flight == W) {
                litenpu_run_stats_t fs;
                litenpu_drv_memzero(&fs, sizeof(fs));
                rc = litenpu_runner_wait_async(core->runner, &reqs[head], &fs);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto bm_drain;
                }
                agg.hw_cycles          += fs.hw_cycles;
                agg.stall_cycles       += fs.stall_cycles;
                agg.logical_ops        += fs.logical_ops;
                agg.padded_ops         += fs.padded_ops;
                agg.total_layers        = fs.total_layers;
                agg.hw_layers           = fs.hw_layers;
                agg.cpu_fallback_layers = fs.cpu_fallback_layers;
            }

            in_d.data      = (const uint8_t *)batch_in + ((size_t)b * (size_t)sample_in_bytes);
            in_d.byte_size = sample_in_bytes;
            in_d.bo_opt    = NULL;

            out_d.data      = (uint8_t *)batch_out + ((size_t)b * (size_t)sample_out_bytes);
            out_d.byte_size = sample_out_bytes;
            out_d.bo_opt    = NULL;

            rc = litenpu_runner_submit_async(
                core->runner, b % W, &in_d, 1u, &out_d, 1u, 0u, &reqs[tail]);
            if (rc != LITENPU_OK) {
                goto bm_drain;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }

    bm_drain:
        while (in_flight > 0u) {
            litenpu_run_stats_t fs;
            int wrc;
            litenpu_drv_memzero(&fs, sizeof(fs));
            wrc = litenpu_runner_wait_async(core->runner, &reqs[head], &fs);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                agg.hw_cycles          += fs.hw_cycles;
                agg.stall_cycles       += fs.stall_cycles;
                agg.logical_ops        += fs.logical_ops;
                agg.padded_ops         += fs.padded_ops;
                agg.total_layers        = fs.total_layers;
                agg.hw_layers           = fs.hw_layers;
                agg.cpu_fallback_layers = fs.cpu_fallback_layers;
            }
        }
        if (rc != LITENPU_OK) {
            litenpu_exec_error_session_set(core, "Batch async inference failed", rc);
            core_unlock_impl(core);
            return rc;
        }
    } else {
        for (b = 0u; b < batch_size; ++b) {
            litenpu_run_stats_t frame;
            const uint8_t *in_ptr  = (const uint8_t *)batch_in  + ((size_t)b * (size_t)sample_in_bytes);
            uint8_t       *out_ptr = (uint8_t *)batch_out + ((size_t)b * (size_t)sample_out_bytes);

            litenpu_drv_memzero(&frame, sizeof(frame));
            rc = litenpu_runner_run(
                core->runner,
                in_ptr,
                sample_in_bytes,
                out_ptr,
                sample_out_bytes,
                &frame
            );
            if (rc != LITENPU_OK) {
                litenpu_exec_error_session_set(core, "Batch inference failed in litenpu_runner_run", rc);
                core_unlock_impl(core);
                return rc;
            }

            agg.hw_cycles           += frame.hw_cycles;
            agg.stall_cycles        += frame.stall_cycles;
            agg.logical_ops         += frame.logical_ops;
            agg.padded_ops          += frame.padded_ops;
            agg.total_layers         = frame.total_layers;
            agg.hw_layers            = frame.hw_layers;
            agg.cpu_fallback_layers  = frame.cpu_fallback_layers;
        }
    }

    t1 = (core->dev->ops->now_us != NULL) ? core->dev->ops->now_us(core->dev->bctx) : t0;
    agg.elapsed_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
    if (agg.elapsed_us > 0ULL && agg.logical_ops > 0ULL) {
        uint64_t gops_x100 = sess_udiv64(agg.logical_ops, agg.elapsed_us * 10ULL);
        agg.gops_x100 = (gops_x100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)gops_x100;
    }

    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &agg, sizeof(agg));
    }
    litenpu_exec_error_session_clear(core);
    core_unlock_impl(core);
    return LITENPU_OK;
}

int litenpu_exec_core_test_prepare_legacy_input(
    litenpu_session_t                              *sess,
    uint32_t                                        io_idx,
    const litenpu_tensor_view_t                    *view,
    uint8_t                                        *staging_copy_out,
    size_t                                          staging_copy_cap,
    litenpu_exec_core_test_legacy_prepare_result_t *result_out)
{
    litenpu_exec_core_t *core;

    if (result_out != NULL) {
        litenpu_drv_memzero(result_out, sizeof(*result_out));
    }
    if (sess == NULL || view == NULL || result_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    core = sess->core;
    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_exec_io_test_prepare_legacy_input(
        core, io_idx, view, staging_copy_out, staging_copy_cap, result_out);
}

static bool ctx_try_begin(litenpu_exec_core_t *core)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    uint32_t expected = 0u;
    return __atomic_compare_exchange_n(
        &core->submit_busy, &expected, 1u, false,
        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#else
    if (core->submit_busy != 0u) {
        return false;
    }
    core->submit_busy = 1u;
    return true;
#endif
}

static void ctx_clear_busy_flag(litenpu_exec_core_t *core)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(&core->submit_busy, 0u, __ATOMIC_RELEASE);
#else
    core->submit_busy = 0u;
#endif
}

static void ctx_end(litenpu_exec_core_t *core)
{
    core->busy_handle = 0ULL;
    ctx_clear_busy_flag(core);
}

static void ctx_release_if_handle(litenpu_exec_core_t *core, uint64_t handle_id)
{
    if (core != NULL && handle_id != 0ULL && core->busy_handle == handle_id) {
        ctx_end(core);
    }
}

static bool ctx_mul_u64_safe(uint64_t a, uint64_t b, uint64_t *out)
{
    uint64_t a_lo = a & 0xFFFFFFFFULL;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL;
    uint64_t b_hi = b >> 32;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t mid;

    if (out == NULL) {
        return false;
    }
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
    if ((p0 + mid) < p0) {
        return false;
    }
    *out = p0 + mid;
    return true;
}

static uint32_t ctx_clamp_u32(uint64_t v)
{
    return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
}

static bool ctx_pad64_safe(uint64_t bytes, uint64_t *out)
{
    uint64_t padded;
    if (out == NULL) {
        return false;
    }
    if (bytes > (UINT64_MAX - ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL))) {
        return false;
    }
    padded = LITENPU_PAD64(bytes);
    if (padded < bytes) {
        return false;
    }
    *out = padded;
    return true;
}

static bool ctx_add_u64_safe(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL) {
        return false;
    }
    if (a > (UINT64_MAX - b)) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool ctx_ws_required_bytes(
    const litenpu_rt_model_t *rt,
    uint64_t                 *required_out)
{
    uint64_t required = 0ULL;
    uint32_t slot_count;
    uint32_t i;

    if (rt == NULL || required_out == NULL) {
        return false;
    }
    slot_count = litenpu_rt_model_slot_count(rt);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        uint64_t total = 0ULL;
        uint64_t aligned = 0ULL;
        if (ms == NULL) {
            return false;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (!ctx_mul_u64_safe(ms->plan_size_bytes, (uint64_t)ms->copies, &total)) {
            *required_out = UINT64_MAX;
            return true;
        }
        if (total == 0ULL) {
            continue;
        }
        if (!ctx_pad64_safe(total, &aligned)) {
            *required_out = UINT64_MAX;
            return true;
        }
        if (required > (UINT64_MAX - aligned)) {
            *required_out = UINT64_MAX;
            return true;
        }
        required += aligned;
    }
    *required_out = required;
    return true;
}

static bool ctx_ws_onchip_required_bytes(
    const litenpu_rt_model_t *rt,
    uint64_t                 *required_out)
{
    uint64_t want;
    uint64_t slot_total = 0ULL;
    uint32_t slot_count;
    uint32_t i;
    bool have_slot = false;

    if (rt == NULL || required_out == NULL) {
        return false;
    }
    slot_count = litenpu_rt_model_slot_count(rt);
    want = litenpu_rt_model_get_onchip_required_bytes(rt);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        uint64_t total = 0ULL;
        uint64_t aligned = 0ULL;
        if (ms == NULL) {
            return false;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (!ctx_mul_u64_safe(ms->plan_size_bytes, (uint64_t)ms->copies, &total)) {
            return false;
        }
        if (total == 0ULL) {
            continue;
        }
        if (!ctx_pad64_safe(total, &aligned)) {
            return false;
        }
        if (ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            have_slot = true;
            if (!ctx_add_u64_safe(slot_total, aligned, &slot_total)) {
                return false;
            }
        }
    }
    if (have_slot) {
        if (slot_total > want) {
            want = slot_total;
        }
        if (want > slot_total) {
            uint64_t recomputed = 0ULL;
            uint64_t want_aligned = 0ULL;
            bool replaced = false;
            if (!ctx_pad64_safe(want, &want_aligned)) {
                return false;
            }
            for (i = 0u; i < slot_count; ++i) {
                const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
                uint64_t total = 0ULL;
                uint64_t aligned = 0ULL;
                if (ms == NULL) {
                    return false;
                }
                if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
                    continue;
                }
                if (!ctx_mul_u64_safe(ms->plan_size_bytes,
                                      (uint64_t)ms->copies, &total)) {
                    return false;
                }
                if (total == 0ULL ||
                    ms->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                    continue;
                }
                if (!replaced) {
                    aligned = want_aligned;
                    replaced = true;
                } else if (!ctx_pad64_safe(total, &aligned)) {
                    return false;
                }
                if (!ctx_add_u64_safe(recomputed, aligned, &recomputed)) {
                    return false;
                }
            }
            if (replaced) {
                slot_total = recomputed;
                if (slot_total > want) {
                    want = slot_total;
                }
            }
        }
    }
    *required_out = want;
    return true;
}

static bool ctx_core_compatible_with_model(
    const litenpu_rt_model_t  *rt,
    const litenpu_core_caps_t *caps,
    uint32_t                   feature_mask)
{
    const lp_loaded_package_t *loaded;
    const lp_hw_geometry_t    *model_geom;
    lp_hw_geometry_t           geom;
    uint64_t                   avail_features;

    if (rt == NULL || caps == NULL) {
        return false;
    }
    loaded = litenpu_rt_model_get_loaded(rt);
    if (loaded == NULL) {
        return false;
    }
    if (litenpu_v6_geometry_from_caps(caps, &geom) != LITENPU_OK) {
        return false;
    }
    model_geom = &loaded->header.hw_geometry;
    if (geom.tile_m != model_geom->tile_m ||
        geom.tile_n != model_geom->tile_n ||
        geom.tile_k != model_geom->tile_k ||
        geom.simd_k != model_geom->simd_k ||
        geom.lanes_n != model_geom->lanes_n ||
        geom.dma_bus_width != model_geom->dma_bus_width ||
        geom.onchip_arena_bytes != model_geom->onchip_arena_bytes) {
        return false;
    }
    avail_features = (uint64_t)(caps->feature_mask & feature_mask);
    if (((uint64_t)loaded->header.required_features & ~avail_features) != 0ULL) {
        return false;
    }
    return true;
}

static bool ctx_ws_onchip_available_on_failure(
    litenpu_device_t                  *dev,
    const litenpu_rt_model_t          *rt,
    const litenpu_context_cfg_t       *eff_cfg,
    const litenpu_device_info_t       *dinfo_before,
    bool                               have_dinfo,
    uint64_t                          *avail_out)
{
    litenpu_device_info_t cur;
    uint32_t              num_cores;
    uint32_t              feature_mask;

    if (dev == NULL || rt == NULL || eff_cfg == NULL || avail_out == NULL) {
        return false;
    }
    num_cores = litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        return false;
    }
    if (have_dinfo && dinfo_before != NULL) {
        feature_mask = dinfo_before->feature_mask;
    } else {
        litenpu_drv_memzero(&cur, sizeof(cur));
        if (litenpu_get_device_info(dev, &cur) != LITENPU_OK) {
            return false;
        }
        feature_mask = cur.feature_mask;
    }

    if (eff_cfg->preferred_core != LITENPU_CORE_ANY) {
        litenpu_core_caps_t caps;
        uint32_t core = eff_cfg->preferred_core;
        if (core >= num_cores) {
            return false;
        }
        litenpu_drv_memzero(&caps, sizeof(caps));
        if (litenpu_get_core_caps(dev, core, &caps) != LITENPU_OK) {
            return false;
        }
        if (!ctx_core_compatible_with_model(rt, &caps, feature_mask)) {
            return false;
        }
        *avail_out = litenpu_onchip_avail_bytes(dev, core);
        return true;
    }

    {
        uint32_t preferred_core = litenpu_rt_model_get_preferred_core(rt);
        uint32_t start = (preferred_core != LITENPU_CORE_ANY)
                             ? preferred_core
                             : litenpu_rt_model_get_core_id(rt);
        uint64_t max_avail = 0ULL;
        bool     any_compatible = false;
        uint32_t offset;

        if (start >= num_cores) {
            return false;
        }
        for (offset = 0u; offset < num_cores; ++offset) {
            litenpu_core_caps_t caps;
            uint64_t avail;
            uint32_t core = start + offset;
            if (core >= num_cores) {
                core -= num_cores;
            }
            litenpu_drv_memzero(&caps, sizeof(caps));
            if (litenpu_get_core_caps(dev, core, &caps) != LITENPU_OK) {
                continue;
            }
            if (!ctx_core_compatible_with_model(rt, &caps, feature_mask)) {
                continue;
            }
            any_compatible = true;
            avail = litenpu_onchip_avail_bytes(dev, core);
            if (avail > max_avail) {
                max_avail = avail;
            }
        }
        if (!any_compatible) {
            return false;
        }
        *avail_out = max_avail;
        return true;
    }
}

static bool ctx_ws_scratch_too_small(
    const litenpu_device_t      *dev,
    const litenpu_context_cfg_t *eff_cfg,
    uint64_t                     scratch_need,
    uint64_t                    *avail_out)
{
    uint64_t pool_cap;
    bool has_host;

    if (dev == NULL || eff_cfg == NULL) {
        return false;
    }
    has_host = (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL);
    if (has_host) {
        return false;
    }
    if (eff_cfg->static_arena_buf != NULL) {
        if ((uint64_t)eff_cfg->static_arena_bytes < scratch_need) {
            if (avail_out != NULL) {
                *avail_out = (uint64_t)eff_cfg->static_arena_bytes;
            }
            return true;
        }
        return false;
    }
    pool_cap = (uint64_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES;
    if (scratch_need > pool_cap) {
        if (avail_out != NULL) {
            *avail_out = pool_cap;
        }
        return true;
    }
    return false;
}

static uint32_t ctx_count_free_bo_slots(const litenpu_device_t *dev)
{
    litenpu_device_t *mdev = (litenpu_device_t *)(uintptr_t)dev;
    uint32_t used = 0u;
    uint32_t total = 0u;
    uint32_t i;

    if (dev == NULL) {
        return 0u;
    }
    /* BO pool chunk/slot metadata is mutated under the device lock. */
    litenpu_dev_lock(mdev);
    if (mdev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = mdev->bo_chunks;
        while (chunk != NULL) {
            total += chunk->cap;
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u) {
                    ++used;
                }
            }
            chunk = chunk->next;
        }
    } else if (mdev->bo_slots != NULL) {
        total = mdev->bo_slot_cap;
        for (i = 0u; i < mdev->bo_slot_cap; ++i) {
            if (mdev->bo_slots[i].in_use != 0u) {
                ++used;
            }
        }
    }
    litenpu_dev_unlock(mdev);
    return (total >= used) ? (total - used) : 0u;
}

static void ctx_fill_session_failure_diag(
    litenpu_load_diag_t          *out,
    const litenpu_model_t        *model,
    litenpu_device_t             *dev,
    const litenpu_context_cfg_t  *eff_cfg,
    int                           rc,
    const litenpu_device_info_t  *dinfo_before,
    bool                          have_dinfo)
{
    lp_load_diag_t local;
    litenpu_load_diag_cause_t cause_override = LITENPU_LOAD_DIAG_CAUSE_NONE;
    litenpu_rt_model_t *rt;
    uint64_t ws_req = 0ULL;
    bool ws_req_ok = false;
    uint64_t scratch_need = 0ULL;
    uint64_t static_scratch_avail = 0ULL;
    bool have_static_scratch = false;
    litenpu_device_info_t local_dinfo;
    uint64_t free_before;
    uint64_t total_before;
    litenpu_core_caps_t caps;
    bool have_caps = false;
    uint32_t want_core;
    uint32_t i;

    if (out == NULL) {
        return;
    }
    litenpu_drv_memzero(&local, sizeof(local));
    if (rc == LITENPU_OK) {
        litenpu_exec_error_load_diag_convert(
            out, &local, rc, LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
        return;
    }
    if ((!have_dinfo || dinfo_before == NULL) && dev != NULL) {
        litenpu_drv_memzero(&local_dinfo, sizeof(local_dinfo));
        if (litenpu_get_device_info(dev, &local_dinfo) == LITENPU_OK) {
            dinfo_before = &local_dinfo;
            have_dinfo = true;
        }
    }
    free_before = have_dinfo ? dinfo_before->mem_free_bytes : 0ULL;
    total_before = have_dinfo ? dinfo_before->mem_total_bytes : 0ULL;

    rt = litenpu_model_get_rt_model(model);
    litenpu_drv_memzero(&caps, sizeof(caps));
    if (rt != NULL) {
        ws_req_ok = ctx_ws_required_bytes(rt, &ws_req);
        /* Runner templates live in descriptor/model storage; scratch is cache/async only. */
        scratch_need = litenpu_runner_required_scratch_bytes(rt);
        want_core = eff_cfg->preferred_core;
        if (want_core == LITENPU_CORE_ANY) {
            uint32_t preferred_core =
                litenpu_rt_model_get_preferred_core(rt);
            want_core = (preferred_core != LITENPU_CORE_ANY)
                            ? preferred_core
                            : litenpu_rt_model_get_core_id(rt);
        }
        if (dev != NULL &&
            want_core < litenpu_get_num_cores(dev) &&
            litenpu_get_core_caps(dev, want_core, &caps) == LITENPU_OK) {
            have_caps = true;
        }
        if (dev != NULL && dev->hooks.host_alloc == NULL) {
            if (eff_cfg->static_arena_buf != NULL) {
                static_scratch_avail = (uint64_t)eff_cfg->static_arena_bytes;
                have_static_scratch = true;
            }
        }
    }

    if (rc == LITENPU_ERR_NO_MEM) {
        if (ws_req_ok && have_dinfo && ws_req > total_before) {
            local.required_bytes = ws_req;
            local.available_bytes = total_before;
            cause_override = LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
        } else if (ws_req_ok && have_dinfo && ws_req > free_before) {
            local.required_bytes = ws_req;
            local.available_bytes = free_before;
            cause_override = LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
        } else {
            local.required_bytes = (scratch_need != 0ULL) ? scratch_need : ws_req;
            local.available_bytes = 0ULL;
            cause_override = LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
        }
        litenpu_exec_error_load_diag_convert(out, &local, rc, cause_override, dev);
        return;
    }

    if (rc == LITENPU_ERR_ARENA_TOO_SMALL) {
        uint64_t scratch_avail = 0ULL;
        uint64_t onchip_req = 0ULL;
        uint64_t onchip_avail = 0ULL;
        bool have_scratch_fail;
        bool have_onchip_req = false;
        bool have_onchip_avail = false;

        have_scratch_fail = ctx_ws_scratch_too_small(
            dev, eff_cfg, scratch_need, &scratch_avail);
        if (!have_scratch_fail && rt != NULL) {
            have_onchip_req = ctx_ws_onchip_required_bytes(rt, &onchip_req);
            if (have_onchip_req && onchip_req > 0ULL) {
                have_onchip_avail = ctx_ws_onchip_available_on_failure(
                    dev, rt, eff_cfg, dinfo_before, have_dinfo, &onchip_avail);
            }
        }
        if (!have_scratch_fail && have_onchip_req && onchip_req > 0ULL &&
            have_onchip_avail && onchip_req > onchip_avail) {
            cause_override = LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM;
            local.section_id = (uint16_t)LP_SECTION_ID_EXEC_PLAN;
            local.expected = onchip_req;
            local.actual = onchip_avail;
            local.required_bytes = onchip_req;
            local.available_bytes = onchip_avail;
            local.required_onchip_bytes = ctx_clamp_u32(onchip_req);
            local.available_onchip_bytes = ctx_clamp_u32(onchip_avail);
        } else {
            cause_override = LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL;
            local.required_bytes = scratch_need;
            if (have_scratch_fail) {
                local.available_bytes = scratch_avail;
            } else if (have_static_scratch) {
                local.available_bytes = static_scratch_avail;
            }
        }
        litenpu_exec_error_load_diag_convert(out, &local, rc, cause_override, dev);
        return;
    }

    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        cause_override = LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
        local.section_id = (uint16_t)LP_SECTION_ID_BUFFERS;
        local.required_bytes = ws_req;
        if (rt != NULL && ws_req_ok && have_dinfo) {
            uint32_t free_slots = ctx_count_free_bo_slots(dev);
            uint64_t partial_free = free_before;
            bool starved = false;
            uint32_t slot_count = litenpu_rt_model_slot_count(rt);
            for (i = 0u; i < slot_count; ++i) {
                const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
                uint64_t total = 0ULL;
                uint64_t aligned = 0ULL;
                if (ms == NULL || litenpu_rt_owner_is_model_owned(ms->owner_class)) {
                    continue;
                }
                if (!ctx_mul_u64_safe(ms->plan_size_bytes,
                                      (uint64_t)ms->copies, &total) ||
                    total == 0ULL) {
                    continue;
                }
                if (!ctx_pad64_safe(total, &aligned)) {
                    aligned = 0ULL;
                }
                if (free_slots == 0u) {
                    starved = true;
                    break;
                }
                free_slots -= 1u;
                if (partial_free >= aligned) {
                    partial_free -= aligned;
                } else {
                    partial_free = 0ULL;
                }
            }
            local.available_bytes = starved ? partial_free : free_before;
        } else {
            local.available_bytes = free_before;
        }
        litenpu_exec_error_load_diag_convert(out, &local, rc, cause_override, dev);
        return;
    }

    if (rc == LITENPU_ERR_HW_CAPS_MISMATCH) {
        cause_override = LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH;
        if (rt != NULL && have_caps && have_dinfo) {
            const lp_loaded_package_t *rt_loaded =
                litenpu_rt_model_get_loaded(rt);
            uint64_t avail_features =
                (uint64_t)(caps.feature_mask & dinfo_before->feature_mask);
            uint64_t req_features = (rt_loaded != NULL)
                ? (uint64_t)rt_loaded->header.required_features : 0ULL;
            if ((req_features & ~avail_features) != 0ULL) {
                local.expected = req_features;
                local.actual = avail_features;
            } else {
                lp_hw_geometry_t geom;
                litenpu_drv_memzero(&geom, sizeof(geom));
                if (litenpu_v6_geometry_from_caps(&caps, &geom) == LITENPU_OK) {
                    local.expected = (rt_loaded != NULL)
                        ? rt_loaded->header.hw_geometry.hash : 0ULL;
                    local.actual = geom.hash;
                }
            }
        }
        litenpu_exec_error_load_diag_convert(out, &local, rc, cause_override, dev);
        return;
    }

    litenpu_exec_error_load_diag_convert(
        out, &local, rc, LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
}

int litenpu_exec_core_context_create_ex(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out,
    litenpu_load_diag_t         *diag_out)
{
    litenpu_context_cfg_t eff_cfg;
    litenpu_session_cfg_t scfg;
    litenpu_exec_context_block_t *block = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_exec_core_t *core = NULL;
    void *io_storage = NULL;
    size_t header_bytes;
    size_t block_total;
    litenpu_device_t *dev;
    litenpu_runtime_diag_t cfg_diag;
    litenpu_rt_model_t *rt;
    lp_load_diag_t diag_in;
    uint64_t ws_req = 0ULL;
    bool ws_req_ok = false;
    uint32_t num_inputs;
    uint32_t num_outputs;
    int32_t slot = -1;
    int rc;

    if (diag_out != NULL) {
        litenpu_exec_error_load_diag_convert(
            diag_out, NULL, LITENPU_OK, LITENPU_LOAD_DIAG_CAUSE_NONE, NULL);
    }
    if (model == NULL || ctx_out == NULL) {
        if (ctx_out != NULL) {
            *ctx_out = NULL;
        }
        if (diag_out != NULL) {
            litenpu_exec_error_load_diag_convert(
                diag_out, NULL, LITENPU_ERR_NULL_PTR,
                LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, NULL);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    *ctx_out = NULL;
    dev = litenpu_model_get_device(model);
    if (dev == NULL) {
        if (diag_out != NULL) {
            litenpu_exec_error_load_diag_convert(
                diag_out, NULL, LITENPU_ERR_INVALID_ARG,
                LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, NULL);
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_context_cfg_init_default(&eff_cfg);
    }

    rc = litenpu_runtime_validate_context_cfg(
        &eff_cfg, litenpu_get_num_cores(dev), &cfg_diag);
    if (rc != LITENPU_OK) {
        if (diag_out != NULL) {
            litenpu_drv_memzero(&diag_in, sizeof(diag_in));
            diag_in.expected = (uint64_t)cfg_diag.detail0;
            diag_in.actual = (uint64_t)cfg_diag.detail1;
            litenpu_exec_error_load_diag_convert(
                diag_out, &diag_in, rc,
                LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
        }
        return rc;
    }
    header_bytes = sess_align_up_size(sizeof(litenpu_exec_context_block_t), 8u);
    block_total = ctx_block_total_bytes();

    if (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL) {
        block = (litenpu_exec_context_block_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx, block_total,
            (size_t)LITENPU_CTX_HOST_ALLOC_ALIGN);
        if (block == NULL) {
            litenpu_drv_memzero(&diag_in, sizeof(diag_in));
            diag_in.required_bytes = (uint64_t)block_total;
            diag_in.available_bytes = 0ULL;
            litenpu_exec_error_load_diag_convert(
                diag_out, &diag_in, LITENPU_ERR_NO_MEM,
                LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC, dev);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(block, block_total);
        ctx = &block->handle;
        ctx->owns_heap_struct = true;
        ctx->static_slot = -1;
    } else {
        void *pool_block = NULL;
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_CONTEXT,
                                block_total, &pool_block, &slot);
        if (rc != LITENPU_OK) {
            if (diag_out != NULL) {
                uint32_t cap = 0u;
                uint32_t used = 0u;
                (void)litenpu_pool_usage(dev->pool, LITENPU_POOL_CONTEXT, &cap, &used);
                litenpu_drv_memzero(&diag_in, sizeof(diag_in));
                diag_in.expected = (uint64_t)cap;
                diag_in.actual = (uint64_t)used;
                litenpu_exec_error_load_diag_convert(
                    diag_out, &diag_in, (int32_t)rc,
                    LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED, dev);
            }
            return rc;
        }
        block = (litenpu_exec_context_block_t *)pool_block;
        litenpu_drv_memzero(block, block_total);
        ctx = &block->handle;
        ctx->owns_heap_struct = false;
        ctx->static_slot = slot;
    }
    block->owner_dev = dev;
    io_storage = (void *)((uint8_t *)block + header_bytes);
    num_inputs  = litenpu_model_num_inputs(model);
    num_outputs = litenpu_model_num_outputs(model);
    rc = litenpu_exec_io_ctx_state_init_zeroed(io_storage, dev, num_inputs, num_outputs);
    if (rc != LITENPU_OK) {
        litenpu_exec_io_ctx_state_fini(io_storage, dev);
        ctx_release_context_block(dev, ctx);
        litenpu_drv_memzero(&diag_in, sizeof(diag_in));
        litenpu_exec_error_load_diag_convert(
            diag_out, &diag_in, rc, LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
        return rc;
    }

    rt = litenpu_model_get_rt_model(model);
    if (rt != NULL) {
        ws_req_ok = ctx_ws_required_bytes(rt, &ws_req);
    }
    litenpu_session_cfg_init_default(&scfg);
    scfg.override_runner_cfg = true;
    scfg.fallback_policy     = (litenpu_fallback_policy_t)eff_cfg.fallback_policy;
    scfg.preferred_core      = eff_cfg.preferred_core;
    scfg.timeout_ms          = eff_cfg.timeout_ms;
    scfg.enable_hw_baking    = eff_cfg.enable_hw_baking;
    scfg.thread_safe         = false;
    scfg.enable_shape_cache  = eff_cfg.enable_shape_cache;
    scfg.static_arena_buf    = eff_cfg.static_arena_buf;
    scfg.static_arena_bytes  = eff_cfg.static_arena_bytes;
    scfg.static_staging_buf  = eff_cfg.static_staging_buf;
    scfg.static_staging_bytes = eff_cfg.static_staging_bytes;
    scfg.static_desc_buf     = (litenpu_hw_tile_desc_t *)eff_cfg.static_desc_buf;
    scfg.static_desc_cap     = eff_cfg.static_desc_cap;

    rc = ctx_core_block_alloc(dev, &core);
    if (rc != LITENPU_OK) {
        litenpu_exec_io_ctx_state_fini(io_storage, dev);
        ctx_release_context_block(dev, ctx);
        ctx_fill_session_failure_diag(
            diag_out, model, dev, &eff_cfg, rc, NULL, false);
        return rc;
    }
    ctx->core = core;
    core->dev = dev;
    core->model = model;
    core->ctx_cfg = eff_cfg;
    core->num_inputs = num_inputs;
    core->num_outputs = num_outputs;
    core->submit_busy = 0u;
    core->busy_handle = 0ULL;

    rc = core_init_instance(core, model, dev, &scfg, io_storage);
    if (rc != LITENPU_OK) {
        bool model_attached = core->model_attached;
        core_fini_resources(core);
        if (model_attached) {
            litenpu_model_release_child((litenpu_model_t *)(uintptr_t)model);
        }
        ctx_core_block_free(dev, core);
        ctx->core = NULL;
        litenpu_exec_io_ctx_state_fini(io_storage, dev);
        ctx_release_context_block(dev, ctx);
        ctx_fill_session_failure_diag(
            diag_out, model, dev, &eff_cfg, rc, NULL, false);
        return rc;
    }

    *ctx_out = ctx;
    if (diag_out != NULL) {
        litenpu_drv_memzero(&diag_in, sizeof(diag_in));
        if (ws_req_ok) {
            diag_in.required_bytes = ws_req;
        }
        diag_in.available_bytes =
            (uint64_t)litenpu_exec_core_workspace_available_bytes(core);
        litenpu_exec_error_load_diag_convert(
            diag_out, &diag_in, LITENPU_OK,
            LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
    }
    return LITENPU_OK;
}

void litenpu_exec_core_context_destroy(litenpu_context_t *ctx)
{
    litenpu_exec_context_block_t *block;
    litenpu_device_t *dev;
    litenpu_model_t *model = NULL;
    bool model_attached = false;
    bool owns_heap;
    int32_t slot;
    void *io_storage;
    size_t header_bytes;
    size_t block_total;

    if (ctx == NULL) {
        return;
    }
    block = (litenpu_exec_context_block_t *)(void *)ctx;
    owns_heap = ctx->owns_heap_struct;
    slot = ctx->static_slot;
    dev = block->owner_dev;
    header_bytes = sess_align_up_size(sizeof(litenpu_exec_context_block_t), 8u);
    block_total = ctx_block_total_bytes();
    io_storage = (void *)((uint8_t *)block + header_bytes);
    if (ctx->core != NULL) {
        litenpu_exec_core_t *core = ctx->core;
        if (core->dev != NULL) {
            dev = core->dev;
        }
        model = (litenpu_model_t *)(uintptr_t)core->model;
        model_attached = core->model_attached;
        core_fini_resources(core);
        ctx_core_block_free(dev, core);
        ctx->core = NULL;
        if (model_attached && model != NULL) {
            litenpu_model_release_child(model);
        }
        litenpu_exec_io_ctx_state_fini(io_storage, dev);
        litenpu_drv_memzero((void *)block, block_total);
        if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, block);
        } else if (slot >= 0) {
            litenpu_pool_release((dev != NULL) ? dev->pool : NULL,
                                 LITENPU_POOL_CONTEXT, slot);
        }
        return;
    }
    /* Partial context block without core: release bound-IO storage and the
     * block itself through the device captured at allocation time. */
    litenpu_exec_io_ctx_state_fini(io_storage, dev);
    ctx_release_context_block(dev, ctx);
}

const char *litenpu_exec_core_context_last_error(const litenpu_context_t *ctx)
{
    if (ctx == NULL) {
        return "NULL context";
    }
    return (ctx->core != NULL) ? litenpu_exec_error_context_get(ctx->core) : "";
}

int litenpu_exec_core_context_run(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    const litenpu_tensor_view_t *eff_in = NULL;
    litenpu_tensor_view_t *eff_out = NULL;
    uint32_t eff_num_in = 0u;
    uint32_t eff_num_out = 0u;
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ctx_try_begin(core)) {
        litenpu_exec_error_context_set(core, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    core->busy_handle = 0ULL;
    rc = litenpu_exec_io_context_resolve_inputs(core, inputs, num_in, &eff_in, &eff_num_in);
    if (rc != LITENPU_OK) {
        ctx_end(core);
        return rc;
    }
    rc = litenpu_exec_io_context_resolve_outputs(core, outputs, num_out, &eff_out, &eff_num_out);
    if (rc != LITENPU_OK) {
        ctx_end(core);
        return rc;
    }
    rc = litenpu_exec_core_run(
        core, eff_in, eff_num_in, eff_out, eff_num_out, stats_out);
    if (rc == LITENPU_OK) {
        litenpu_exec_error_context_clear(core);
    } else {
        litenpu_exec_error_context_from_session(core, "Context run failed", rc);
    }
    ctx_end(core);
    return rc;
}

int litenpu_exec_core_context_run_async(
    litenpu_exec_core_t           *core,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    const litenpu_tensor_view_t *eff_in = NULL;
    litenpu_tensor_view_t *eff_out = NULL;
    uint32_t eff_num_in = 0u;
    uint32_t eff_num_out = 0u;
    litenpu_async_handle_t handle;
    int rc;

    if (core == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    litenpu_drv_memzero(&handle, sizeof(handle));
    if (!ctx_try_begin(core)) {
        litenpu_exec_error_context_set(core, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    core->busy_handle = 0ULL;
    rc = litenpu_exec_io_context_resolve_inputs(core, inputs, num_in, &eff_in, &eff_num_in);
    if (rc != LITENPU_OK) {
        ctx_end(core);
        return rc;
    }
    rc = litenpu_exec_io_context_resolve_outputs(core, outputs, num_out, &eff_out, &eff_num_out);
    if (rc != LITENPU_OK) {
        ctx_end(core);
        return rc;
    }
    rc = sess_run_async_impl(
        core, eff_in, eff_num_in, eff_out, eff_num_out, 0u,
        false, false, false, &handle, NULL);
    if (rc != LITENPU_OK) {
        litenpu_exec_error_context_from_session(core, "Context async submit failed", rc);
        ctx_end(core);
        return rc;
    }
    *handle_out = handle;
    core->busy_handle = handle.handle_id;
    litenpu_exec_error_context_clear(core);
    return LITENPU_OK;
}

int litenpu_exec_core_context_poll(
    litenpu_exec_core_t     *core,
    litenpu_async_handle_t handle)
{
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_exec_core_poll(core, handle);
    if (rc == LITENPU_POLL_PENDING) {
        return LITENPU_POLL_PENDING;
    }
    if (rc == LITENPU_POLL_DONE) {
        litenpu_exec_error_context_clear(core);
    } else {
        litenpu_exec_error_context_from_session(core, "Context poll failed", rc);
    }
    if (rc != LITENPU_POLL_PENDING) {
        ctx_release_if_handle(core, handle.handle_id);
    }
    return rc;
}

int litenpu_exec_core_context_wait(
    litenpu_exec_core_t     *core,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out)
{
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_exec_core_wait(core, handle, timeout_ms, stats_out);
    if (rc == LITENPU_ERR_HAL_TIMEOUT) {
        litenpu_exec_error_context_from_session(core, "Context wait timed out", rc);
        return rc;
    }
    if (rc == LITENPU_OK) {
        litenpu_exec_error_context_clear(core);
    } else {
        litenpu_exec_error_context_from_session(core, "Context wait failed", rc);
    }
    ctx_release_if_handle(core, handle.handle_id);
    return rc;
}

int litenpu_exec_core_context_cancel(
    litenpu_exec_core_t     *core,
    litenpu_async_handle_t handle)
{
    int rc;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_exec_core_cancel_async(core, handle);
    if (rc == LITENPU_OK) {
        litenpu_exec_error_context_clear(core);
        ctx_release_if_handle(core, handle.handle_id);
    } else {
        litenpu_exec_error_context_from_session(core, "Context cancel failed", rc);
    }
    return rc;
}

static int ctx_validate_batch_flags(litenpu_exec_core_t *core, uint32_t flags)
{
    litenpu_runtime_diag_t diag;
    uint32_t accepted_flags = 0u;
    int rc;

    rc = litenpu_runtime_validate_batch_flags(flags, &accepted_flags, &diag);
    if (rc != LITENPU_OK) {
        litenpu_exec_error_context_set(core, diag.message[0] != '\0' ? diag.message
                                                   : "Invalid batch flags", rc);
    }
    return rc;
}

static int ctx_resolve_batch_item(
    litenpu_exec_core_t          *core,
    const litenpu_batch_item_t *item,
    litenpu_batch_item_t       *resolved)
{
    const litenpu_tensor_view_t *eff_in = NULL;
    litenpu_tensor_view_t *eff_out = NULL;
    uint32_t eff_num_in = 0u;
    uint32_t eff_num_out = 0u;
    int rc;

    if (item == NULL || resolved == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_exec_io_context_resolve_inputs(core, item->inputs, item->num_in, &eff_in, &eff_num_in);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_exec_io_context_resolve_outputs(core, item->outputs, item->num_out, &eff_out, &eff_num_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    resolved->inputs  = eff_in;
    resolved->num_in  = eff_num_in;
    resolved->outputs = eff_out;
    resolved->num_out = eff_num_out;
    return LITENPU_OK;
}

int litenpu_exec_core_context_run_batch(
    litenpu_exec_core_t          *core,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    litenpu_batch_item_t local_items[LITENPU_CONTEXT_BATCH_LOCAL_ITEMS];
    litenpu_batch_item_t *resolved = local_items;
    bool pre_session_error = false;
    int rc = LITENPU_OK;
    uint32_t i;

    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ctx_try_begin(core)) {
        litenpu_exec_error_context_set(core, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    core->busy_handle = 0ULL;

    if (items == NULL && num_items == 0u) {
        litenpu_batch_item_t bound_item;
        litenpu_drv_memzero(&bound_item, sizeof(bound_item));
        rc = ctx_resolve_batch_item(core, &bound_item, &bound_item);
        if (rc == LITENPU_OK) {
            rc = ctx_validate_batch_flags(core, flags);
            if (rc != LITENPU_OK) {
                pre_session_error = true;
            }
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_exec_core_run_batch(core, &bound_item, 1u, flags, stats_out);
        }
    } else if (items == NULL) {
        litenpu_exec_error_context_set(core, "NULL items array in litenpu_context_run_batch", LITENPU_ERR_NULL_PTR);
        ctx_end(core);
        return LITENPU_ERR_NULL_PTR;
    } else if (num_items == 0u) {
        litenpu_exec_error_context_set(core, "num_items must be > 0", LITENPU_ERR_INVALID_ARG);
        ctx_end(core);
        return LITENPU_ERR_INVALID_ARG;
    } else {
        if (num_items > (uint32_t)LITENPU_CONTEXT_BATCH_LOCAL_ITEMS) {
            uint64_t batch_bytes = 0ULL;
            if (!ctx_mul_u64_safe((uint64_t)num_items,
                                  (uint64_t)sizeof(litenpu_batch_item_t),
                                  &batch_bytes) ||
                batch_bytes > (uint64_t)(~(size_t)0u)) {
                litenpu_exec_error_context_set(core, "Batch item array size overflow", LITENPU_ERR_BOUNDS);
                ctx_end(core);
                return LITENPU_ERR_BOUNDS;
            }
            if (core->dev == NULL || core->dev->hooks.host_alloc == NULL ||
                core->dev->hooks.host_free == NULL) {
                litenpu_exec_error_context_set(core, "Batch items exceed static capacity without host_alloc",
                              LITENPU_ERR_POOL_EXHAUSTED);
                ctx_end(core);
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            rc = litenpu_exec_async_ctx_batch_reserve(core, num_items, &resolved);
            if (rc != LITENPU_OK) {
                litenpu_exec_error_context_set(core, "Failed to allocate resolved batch items", rc);
                ctx_end(core);
                return rc;
            }
        }
        for (i = 0u; i < num_items; ++i) {
            litenpu_drv_memzero(&resolved[i], sizeof(resolved[i]));
            rc = ctx_resolve_batch_item(core, &items[i], &resolved[i]);
            if (rc != LITENPU_OK) {
                break;
            }
        }
        if (rc == LITENPU_OK) {
            rc = ctx_validate_batch_flags(core, flags);
            if (rc != LITENPU_OK) {
                pre_session_error = true;
            }
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_exec_core_run_batch(
                core, resolved, num_items, flags, stats_out);
        }
    }

    if (rc == LITENPU_OK) {
        litenpu_exec_error_context_clear(core);
    } else if (!pre_session_error) {
        litenpu_exec_error_context_from_session(core, "Context batch failed", rc);
    }
    ctx_end(core);
    return rc;
}

#define LITENPU_BATCH_EXT_MAX_ITEMS      1024u
#define LITENPU_BATCH_EXT_LOCAL_ITEMS    16u
#define LITENPU_BATCH_EXT_LOCAL_IOS      32u

static int ctx_batch_ext_prepare_io_view(
    litenpu_exec_core_t         *core,
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    bool                         is_output,
    litenpu_bo_t               **bo_out,
    litenpu_bo_t               **subview_out,
    void                       **data_out,
    uint32_t                    *bytes_out)
{
    litenpu_session_view_info_t va;
    const char *err_msg = NULL;
    int rc;

    *bo_out      = NULL;
    *subview_out = NULL;
    *data_out    = NULL;
    *bytes_out   = 0u;

    rc = litenpu_session_analyze_io_view(info, view, &va, &err_msg);
    if (rc != LITENPU_OK) {
        litenpu_exec_error_context_set(
            core, (err_msg != NULL) ? err_msg : "Invalid tensor view in batch_ext", rc);
        return rc;
    }
    if (!va.is_contiguous || va.needs_quant ||
        va.layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE) {
        litenpu_exec_error_context_set(
            core, "litenpu_context_run_batch_ext requires dense native-dtype views",
            LITENPU_ERR_UNSUPPORTED_OP);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        if ((view->bo_offset & 63ULL) != 0ULL) {
            litenpu_exec_error_context_set(
                core, "IO tensor bo_offset must be 64B aligned", LITENPU_ERR_ALIGNMENT);
            return LITENPU_ERR_ALIGNMENT;
        }
        if (view->bo_offset > bo_sz ||
            va.view_span_bytes > (bo_sz - view->bo_offset)) {
            litenpu_exec_error_context_set(
                core, "IO tensor view exceeds BO bounds", LITENPU_ERR_BOUNDS);
            return LITENPU_ERR_BOUNDS;
        }
        if (view->bo_offset > 0ULL) {
            uint64_t sub_bytes = (va.view_span_bytes > 0ULL)
                ? va.view_span_bytes : (uint64_t)va.model_byte_size;
            if (sub_bytes == 0ULL) {
                sub_bytes = bo_sz - view->bo_offset;
            }
            rc = litenpu_bo_subview(
                core->dev, view->bo, view->bo_offset, sub_bytes, subview_out);
            if (rc != LITENPU_OK) {
                litenpu_exec_error_context_set(
                    core, "Failed to create IO BO subview", rc);
                return rc;
            }
            *bo_out = *subview_out;
        } else {
            *bo_out = view->bo;
        }
        if (view->data != NULL) {
            *data_out = view->data;
        } else {
            void *hptr = litenpu_bo_host_ptr(*bo_out);
            *data_out = hptr;
        }
    } else if (view->data != NULL) {
        *data_out = view->data;
    } else {
        litenpu_exec_error_context_set(
            core, is_output ? "NULL output data/BO in batch_ext"
                            : "NULL input data/BO in batch_ext",
            LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    *bytes_out = va.model_byte_size;
    return LITENPU_OK;
}

int litenpu_exec_core_context_run_batch_ext(
    litenpu_exec_core_t            *core,
    const litenpu_batch_item_ext_t *items,
    uint32_t                        num_items,
    litenpu_run_stats_t            *stats_out)
{
    litenpu_runner_batch_ext_item_t local_ritems[LITENPU_BATCH_EXT_LOCAL_ITEMS];
    litenpu_runner_in_t             local_ins[LITENPU_BATCH_EXT_LOCAL_IOS];
    litenpu_runner_out_t            local_outs[LITENPU_BATCH_EXT_LOCAL_IOS];
    litenpu_bo_t                   *local_subs[LITENPU_BATCH_EXT_LOCAL_IOS * 2u];
    litenpu_runner_batch_ext_item_t *ritems = local_ritems;
    litenpu_runner_in_t             *rins   = local_ins;
    litenpu_runner_out_t            *routs  = local_outs;
    litenpu_bo_t                   **subs   = local_subs;
    void                           *heap_blk = NULL;
    uint32_t                        num_subs = 0u;
    uint32_t                        num_in;
    uint32_t                        num_out;
    uint64_t                        total_in64 = 0ULL;
    uint64_t                        total_out64 = 0ULL;
    uint32_t                        i;
    int                             rc = LITENPU_OK;
    const uint32_t                  allowed_flags =
        (uint32_t)LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST |
        (uint32_t)LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (core == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ctx_try_begin(core)) {
        litenpu_exec_error_context_set(
            core, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    core->busy_handle = 0ULL;

    if (items == NULL) {
        litenpu_exec_error_context_set(
            core, "NULL items array in litenpu_context_run_batch_ext", LITENPU_ERR_NULL_PTR);
        ctx_end(core);
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u || num_items > (uint32_t)LITENPU_BATCH_EXT_MAX_ITEMS) {
        litenpu_exec_error_context_set(
            core, "Invalid num_items in litenpu_context_run_batch_ext", LITENPU_ERR_INVALID_ARG);
        ctx_end(core);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (core->dev == NULL || core->runner == NULL) {
        litenpu_exec_error_context_set(core, "Invalid execution core state", LITENPU_ERR_INVALID_ARG);
        ctx_end(core);
        return LITENPU_ERR_INVALID_ARG;
    }

    num_in  = core->num_inputs;
    num_out = core->num_outputs;
    if (!ctx_mul_u64_safe((uint64_t)num_items, (uint64_t)num_in, &total_in64) ||
        !ctx_mul_u64_safe((uint64_t)num_items, (uint64_t)num_out, &total_out64)) {
        litenpu_exec_error_context_set(core, "Batch IO count overflow", LITENPU_ERR_BOUNDS);
        ctx_end(core);
        return LITENPU_ERR_BOUNDS;
    }

    /* Validate per-item extended flags & override pointers before allocating scratch. */
    for (i = 0u; i < num_items; ++i) {
        if (items[i].reserved0 != 0u ||
            (items[i].flags & ~allowed_flags) != 0u) {
            litenpu_exec_error_context_set(
                core, "Invalid flags or non-zero reserved0 in litenpu_batch_item_ext_t",
                LITENPU_ERR_INVALID_ARG);
            ctx_end(core);
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((items[i].flags & (uint32_t)LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST) != 0u &&
            items[i].const_bo == NULL) {
            litenpu_exec_error_context_set(
                core, "OVERRIDE_CONST flag set with NULL const_bo", LITENPU_ERR_NULL_PTR);
            ctx_end(core);
            return LITENPU_ERR_NULL_PTR;
        }
        if (items[i].const_bo == NULL && items[i].const_bo_offset != 0ULL) {
            litenpu_exec_error_context_set(
                core, "Non-zero const_bo_offset with NULL const_bo", LITENPU_ERR_INVALID_ARG);
            ctx_end(core);
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((items[i].flags & (uint32_t)LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI) != 0u &&
            items[i].epi_bo == NULL) {
            litenpu_exec_error_context_set(
                core, "OVERRIDE_EPI flag set with NULL epi_bo", LITENPU_ERR_NULL_PTR);
            ctx_end(core);
            return LITENPU_ERR_NULL_PTR;
        }
        if (items[i].epi_bo == NULL && items[i].epi_bo_offset != 0ULL) {
            litenpu_exec_error_context_set(
                core, "Non-zero epi_bo_offset with NULL epi_bo", LITENPU_ERR_INVALID_ARG);
            ctx_end(core);
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    if (num_items > (uint32_t)LITENPU_BATCH_EXT_LOCAL_ITEMS ||
        total_in64 > (uint64_t)LITENPU_BATCH_EXT_LOCAL_IOS ||
        total_out64 > (uint64_t)LITENPU_BATCH_EXT_LOCAL_IOS) {
        uint64_t ritems_b = 0ULL;
        uint64_t rins_b   = 0ULL;
        uint64_t routs_b  = 0ULL;
        uint64_t subs_b   = 0ULL;
        uint64_t total_b  = 0ULL;
        uint64_t max_subs = total_in64 + total_out64;

        if (!ctx_mul_u64_safe((uint64_t)num_items, sizeof(*ritems), &ritems_b) ||
            !ctx_mul_u64_safe(total_in64, sizeof(*rins), &rins_b) ||
            !ctx_mul_u64_safe(total_out64, sizeof(*routs), &routs_b) ||
            !ctx_mul_u64_safe(max_subs, sizeof(*subs), &subs_b)) {
            litenpu_exec_error_context_set(core, "Batch ext scratch size overflow", LITENPU_ERR_BOUNDS);
            ctx_end(core);
            return LITENPU_ERR_BOUNDS;
        }
        ritems_b = (ritems_b + 7ULL) & ~7ULL;
        rins_b   = (rins_b   + 7ULL) & ~7ULL;
        routs_b  = (routs_b  + 7ULL) & ~7ULL;
        if (ritems_b > (UINT64_MAX - rins_b) ||
            (ritems_b + rins_b) > (UINT64_MAX - routs_b) ||
            (ritems_b + rins_b + routs_b) > (UINT64_MAX - subs_b)) {
            litenpu_exec_error_context_set(core, "Batch ext scratch size overflow", LITENPU_ERR_BOUNDS);
            ctx_end(core);
            return LITENPU_ERR_BOUNDS;
        }
        total_b = ritems_b + rins_b + routs_b + subs_b;
        if (total_b > (uint64_t)(~(size_t)0u)) {
            litenpu_exec_error_context_set(core, "Batch ext scratch size overflow", LITENPU_ERR_BOUNDS);
            ctx_end(core);
            return LITENPU_ERR_BOUNDS;
        }
        if (core->dev->hooks.host_alloc == NULL || core->dev->hooks.host_free == NULL) {
            litenpu_exec_error_context_set(
                core, "Batch ext items exceed static capacity without host_alloc",
                LITENPU_ERR_POOL_EXHAUSTED);
            ctx_end(core);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        heap_blk = core->dev->hooks.host_alloc(core->dev->hooks.user_ctx, (size_t)total_b, 8u);
        if (heap_blk == NULL) {
            litenpu_exec_error_context_set(
                core, "Failed to allocate batch ext scratch", LITENPU_ERR_NO_MEM);
            ctx_end(core);
            return LITENPU_ERR_NO_MEM;
        }
        ritems = (litenpu_runner_batch_ext_item_t *)heap_blk;
        rins   = (litenpu_runner_in_t *)(void *)((uint8_t *)heap_blk + (size_t)ritems_b);
        routs  = (litenpu_runner_out_t *)(void *)((uint8_t *)heap_blk + (size_t)(ritems_b + rins_b));
        subs   = (litenpu_bo_t **)(void *)((uint8_t *)heap_blk + (size_t)(ritems_b + rins_b + routs_b));
    }

    for (i = 0u; i < num_items; ++i) {
        litenpu_batch_item_t resolved_base;
        litenpu_runner_in_t  *item_ins  = (num_in > 0u) ? &rins[(size_t)i * (size_t)num_in] : NULL;
        litenpu_runner_out_t *item_outs = (num_out > 0u) ? &routs[(size_t)i * (size_t)num_out] : NULL;
        uint32_t j;

        litenpu_drv_memzero(&resolved_base, sizeof(resolved_base));
        rc = ctx_resolve_batch_item(core, &items[i].base, &resolved_base);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
        if (resolved_base.num_in != num_in || resolved_base.num_out != num_out) {
            rc = LITENPU_ERR_INVALID_ARG;
            litenpu_exec_error_context_set(core, "IO count mismatch in batch_ext item", rc);
            goto cleanup;
        }

        for (j = 0u; j < num_in; ++j) {
            const litenpu_io_info_t *info = ltr_runner_input_info(core->runner, j);
            litenpu_bo_t *bo_use = NULL;
            litenpu_bo_t *sub_bo = NULL;
            void         *data_p = NULL;
            uint32_t      nbytes = 0u;

            if (info == NULL) {
                rc = LITENPU_ERR_INVALID_ARG;
                goto cleanup;
            }
            rc = ctx_batch_ext_prepare_io_view(
                core, info, &resolved_base.inputs[j], false,
                &bo_use, &sub_bo, &data_p, &nbytes);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
            if (sub_bo != NULL) {
                subs[num_subs++] = sub_bo;
            }
            litenpu_drv_memzero(&item_ins[j], sizeof(item_ins[j]));
            item_ins[j].data      = data_p;
            item_ins[j].byte_size = nbytes;
            item_ins[j].bo_opt    = bo_use;
        }

        for (j = 0u; j < num_out; ++j) {
            const litenpu_io_info_t *info = ltr_runner_output_info(core->runner, j);
            litenpu_bo_t *bo_use = NULL;
            litenpu_bo_t *sub_bo = NULL;
            void         *data_p = NULL;
            uint32_t      nbytes = 0u;

            if (info == NULL) {
                rc = LITENPU_ERR_INVALID_ARG;
                goto cleanup;
            }
            rc = ctx_batch_ext_prepare_io_view(
                core, info, &resolved_base.outputs[j], true,
                &bo_use, &sub_bo, &data_p, &nbytes);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
            if (sub_bo != NULL) {
                subs[num_subs++] = sub_bo;
            }
            litenpu_drv_memzero(&item_outs[j], sizeof(item_outs[j]));
            item_outs[j].data      = data_p;
            item_outs[j].byte_size = nbytes;
            item_outs[j].bo_opt    = bo_use;
        }

        litenpu_drv_memzero(&ritems[i], sizeof(ritems[i]));
        ritems[i].inputs          = item_ins;
        ritems[i].num_inputs      = num_in;
        ritems[i].outputs         = item_outs;
        ritems[i].num_outputs     = num_out;
        ritems[i].const_bo        = items[i].const_bo;
        ritems[i].const_bo_offset = items[i].const_bo_offset;
        ritems[i].epi_bo          = items[i].epi_bo;
        ritems[i].epi_bo_offset   = items[i].epi_bo_offset;
    }

    core_lock_impl(core);
    if (litenpu_exec_async_has_inflight(core)) {
        rc = LITENPU_ERR_BUSY;
        litenpu_exec_error_context_set(
            core, "Context already has an in-flight async request", rc);
        core_unlock_impl(core);
        goto cleanup;
    }
    rc = litenpu_runner_run_batch_ext(core->runner, ritems, num_items, 0u, stats_out);
    core_unlock_impl(core);
    if (rc == LITENPU_OK) {
        litenpu_exec_error_context_clear(core);
    } else {
        litenpu_exec_error_context_set(core, "Context batch_ext failed", rc);
    }

cleanup:
    for (i = 0u; i < num_subs; ++i) {
        if (subs[i] != NULL) {
            (void)litenpu_bo_free(core->dev, subs[i]);
        }
    }
    if (heap_blk != NULL) {
        core->dev->hooks.host_free(core->dev->hooks.user_ctx, heap_blk);
    }
    ctx_end(core);
    return rc;
}

int litenpu_exec_core_run_parallel_group(
    const litenpu_parallel_item_t *items,
    uint32_t                       num_items,
    uint32_t                       flags,
    litenpu_run_stats_t           *stats_out)
{
    litenpu_device_t *dev0 = NULL;
    litenpu_run_stats_t agg;
    uint64_t t0 = 0ULL;
    uint32_t run_flags;
    uint32_t offset = 0u;
    bool has_kernel_batch_api;
    int rc = LITENPU_OK;

    if (items == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Up-front pointer, single-device, whole-group distinctness, and batch-flag validation
     * BEFORE acquiring any context (never mutate last_error of an unacquired context). */
    {
        uint32_t i;
        uint32_t j;
        litenpu_runtime_diag_t fdiag;
        uint32_t accepted_flags = 0u;

        rc = litenpu_runtime_validate_batch_flags(flags, &accepted_flags, &fdiag);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (i = 0u; i < num_items; ++i) {
            litenpu_exec_core_t *ci;
            if (items[i].ctx == NULL || items[i].ctx->core == NULL) {
                return LITENPU_ERR_NULL_PTR;
            }
            ci = items[i].ctx->core;
            if (ci->dev == NULL || ci->runner == NULL) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (i == 0u) {
                dev0 = ci->dev;
            } else if (ci->dev != dev0) {
                return LITENPU_ERR_INVALID_ARG;
            }
            for (j = 0u; j < i; ++j) {
                if (items[j].ctx->core == ci) {
                    return LITENPU_ERR_BUSY;
                }
            }
        }
    }

    run_flags = flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO;
    litenpu_drv_memzero(&agg, sizeof(agg));
    t0 = (dev0->ops != NULL && dev0->ops->now_us != NULL)
             ? dev0->ops->now_us(dev0->bctx) : 0ULL;
    has_kernel_batch_api = litenpu_sched_kernel_batch_supported(dev0);

    while (offset < num_items) {
        uint32_t chunk = num_items - offset;
        litenpu_exec_core_t       *cores[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        litenpu_batch_item_t       resolved[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        litenpu_async_handle_t     handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        litenpu_exec_async_slot_t *batch_slots[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        uint32_t                   graph_handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        litenpu_binding_table_t    bt_copies[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        const void                *bt_ptrs[LITENPU_SESSION_MAX_ASYNC_SLOTS];
        uint32_t acquired = 0u;
        uint32_t c;
        bool all_pure_hw = true;
        uint32_t max_tmo = 0u;

        if (chunk > (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS) {
            chunk = (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS;
        }
        litenpu_drv_memzero(cores, sizeof(cores));
        litenpu_drv_memzero(resolved, sizeof(resolved));
        litenpu_drv_memzero(handles, sizeof(handles));
        litenpu_drv_memzero(batch_slots, sizeof(batch_slots));
        litenpu_drv_memzero(graph_handles, sizeof(graph_handles));
        litenpu_drv_memzero(bt_copies, sizeof(bt_copies));
        litenpu_drv_memzero(bt_ptrs, sizeof(bt_ptrs));

        /* Acquire single-flight gate on every distinct context in this chunk. */
        for (c = 0u; c < chunk; ++c) {
            litenpu_exec_core_t *ci = items[offset + c].ctx->core;
            if (!ctx_try_begin(ci)) {
                rc = LITENPU_ERR_BUSY;
                break;
            }
            ci->busy_handle = 0ULL;
            cores[c] = ci;
            acquired += 1u;
            if (!litenpu_runner_is_pure_hw_single_seg(ci->runner) ||
                litenpu_runner_forces_cpu(ci->runner)) {
                all_pure_hw = false;
            }
            {
                uint32_t tmo_c = (ci->cfg.timeout_ms != 0u)
                                     ? ci->cfg.timeout_ms
                                     : dev0->default_timeout_ms;
                if (tmo_c > max_tmo) {
                    max_tmo = tmo_c;
                }
            }
        }
        if (rc != LITENPU_OK) {
            for (c = 0u; c < acquired; ++c) {
                ctx_end(cores[c]);
            }
            return rc;
        }

        /* Resolve explicit or bound IO views for each context. */
        for (c = 0u; c < chunk; ++c) {
            litenpu_batch_item_t raw_item;
            litenpu_drv_memzero(&raw_item, sizeof(raw_item));
            raw_item.inputs  = items[offset + c].inputs;
            raw_item.num_in  = items[offset + c].num_in;
            raw_item.outputs = items[offset + c].outputs;
            raw_item.num_out = items[offset + c].num_out;
            if ((raw_item.num_in > 0u && raw_item.inputs == NULL) ||
                (raw_item.num_out > 0u && raw_item.outputs == NULL)) {
                rc = LITENPU_ERR_NULL_PTR;
                litenpu_exec_error_context_set(
                    cores[c], "NULL item inputs/outputs in litenpu_run_parallel_group", rc);
                break;
            }
            rc = ctx_resolve_batch_item(cores[c], &raw_item, &resolved[c]);
            if (rc != LITENPU_OK) {
                break;
            }
        }
        if (rc != LITENPU_OK) {
            for (c = 0u; c < acquired; ++c) {
                ctx_end(cores[c]);
            }
            return rc;
        }

        if (has_kernel_batch_api && all_pure_hw) {
            litenpu_fence_t group_fence;
            uint64_t batch_hw  = 0ULL;
            uint64_t batch_stl = 0ULL;
            uint32_t prepared  = 0u;

            litenpu_drv_memzero(&group_fence, sizeof(group_fence));

            /* Prepare each context independently (holding at most one core lock at a time). */
            for (c = 0u; c < chunk; ++c) {
                litenpu_exec_core_t *ci = cores[c];
                litenpu_runner_async_t *req;

                core_lock_impl(ci);
                rc = sess_run_async_locked(
                    ci, resolved[c].inputs, resolved[c].num_in,
                    resolved[c].outputs, resolved[c].num_out,
                    run_flags, true, false, false, false, 0u,
                    &handles[c], &batch_slots[c]);
                if (rc == LITENPU_OK) {
                    litenpu_exec_async_slot_set_waiting(batch_slots[c], true);
                    req = litenpu_exec_async_slot_req(batch_slots[c]);
                    rc = litenpu_runner_kernel_graph_bind_request(
                        ci->runner, req, &graph_handles[c], &bt_copies[c]);
                    if (rc != LITENPU_OK) {
                        litenpu_exec_error_session_set(
                            ci, "litenpu_runner_kernel_graph_bind_request failed", rc);
                        litenpu_runner_abort_prepared_async(ci->runner);
                        sess_clear_async_slot_with_req_locked(ci, batch_slots[c]);
                        batch_slots[c] = NULL;
                    }
                }
                core_unlock_impl(ci);
                if (rc != LITENPU_OK) {
                    break;
                }
                bt_ptrs[c] = (const void *)&bt_copies[c];
                prepared  += 1u;
            }

            if (rc != LITENPU_OK) {
                uint32_t j;
                for (j = 0u; j < prepared; ++j) {
                    litenpu_exec_core_t *cj = cores[j];
                    core_lock_impl(cj);
                    litenpu_runner_abort_prepared_async(cj->runner);
                    sess_clear_async_slot_with_req_locked(cj, batch_slots[j]);
                    core_unlock_impl(cj);
                }
                for (j = 0u; j < acquired; ++j) {
                    if (j == prepared) {
                        litenpu_exec_error_context_from_session(
                            cores[j], "Parallel group prepare failed", rc);
                    }
                    ctx_end(cores[j]);
                }
                return rc;
            }

            /* Submit all distinct contexts in one kernel SUBMIT_BATCH ioctl + single group wait. */
            rc = litenpu_sched_submit_batch_ext(
                dev0, graph_handles, bt_ptrs, prepared, flags, &group_fence);
            if (rc != LITENPU_OK) {
                uint32_t j;
                for (j = 0u; j < prepared; ++j) {
                    litenpu_exec_core_t *cj = cores[j];
                    core_lock_impl(cj);
                    if (rc == LITENPU_ERR_NOT_FOUND || rc == LITENPU_ERR_INVALID_ARG) {
                        litenpu_runner_kernel_graph_invalidate_active(cj->runner);
                    }
                    litenpu_runner_abort_prepared_async(cj->runner);
                    sess_clear_async_slot_with_req_locked(cj, batch_slots[j]);
                    litenpu_exec_error_session_set(cj, "submit_batch_ext failed", rc);
                    core_unlock_impl(cj);
                    litenpu_exec_error_context_from_session(
                        cj, "Parallel group submit failed", rc);
                    ctx_end(cj);
                }
                return rc;
            }

            rc = litenpu_sched_wait_fence_ext(
                dev0, &group_fence, max_tmo, &batch_hw, &batch_stl);
            if (rc != LITENPU_OK) {
                uint32_t j;
                for (j = 0u; j < prepared; ++j) {
                    litenpu_exec_core_t *cj = cores[j];
                    core_lock_impl(cj);
                    litenpu_runner_abort_prepared_async(cj->runner);
                    sess_clear_async_slot_with_req_locked(cj, batch_slots[j]);
                    litenpu_exec_error_session_set(cj, "wait_fence_ext failed", rc);
                    core_unlock_impl(cj);
                    litenpu_exec_error_context_from_session(
                        cj, "Parallel group wait failed", rc);
                    ctx_end(cj);
                }
                return rc;
            }

            agg.hw_cycles    += batch_hw;
            agg.stall_cycles += batch_stl;

            for (c = 0u; c < prepared; ++c) {
                litenpu_exec_core_t *ci = cores[c];
                litenpu_exec_async_slot_t *sl = batch_slots[c];
                litenpu_runner_async_t *sreq = litenpu_exec_async_slot_req(sl);
                litenpu_run_stats_t fstats;
                int frc;

                litenpu_drv_memzero(&fstats, sizeof(fstats));
                core_lock_impl(ci);
                if (sreq == NULL) {
                    frc = LITENPU_ERR_NULL_PTR;
                } else {
                    frc = litenpu_runner_finish_async(ci->runner, sreq, 0ULL, 0ULL, &fstats);
                }
                if (frc == LITENPU_OK) {
                    frc = litenpu_exec_async_slot_unpack_outputs(ci, sl);
                }
                litenpu_exec_async_clear_slot(ci, sl);
                core_unlock_impl(ci);

                if (frc == LITENPU_OK) {
                    litenpu_exec_error_context_clear(ci);
                    sess_accum_run_stats(&agg, &fstats, true);
                } else {
                    litenpu_exec_error_context_from_session(ci, "Parallel group finish failed", frc);
                    if (rc == LITENPU_OK) {
                        rc = frc;
                    }
                }
                ctx_end(ci);
            }
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            /* Non-kernel / mixed fallback: submit all async items before waiting so multi-core
             * software/baremetal schedulers execute them concurrently across available cores.
             * Any timed-out or un-cancellable ring-committed slot preserves single-flight busy
             * state until retired on context destroy (never clearing submit_busy over live DMA). */
            uint32_t submitted = 0u;
            bool keep_busy[LITENPU_SESSION_MAX_ASYNC_SLOTS];

            litenpu_drv_memzero(keep_busy, sizeof(keep_busy));
            for (c = 0u; c < chunk; ++c) {
                int src = sess_run_async_impl(
                    cores[c],
                    resolved[c].inputs, resolved[c].num_in,
                    resolved[c].outputs, resolved[c].num_out,
                    run_flags, false, false, false, &handles[c], NULL);
                if (src != LITENPU_OK) {
                    litenpu_exec_error_context_from_session(
                        cores[c], "Parallel group async submit failed", src);
                    rc = src;
                    break;
                }
                submitted += 1u;
            }
            for (c = 0u; c < submitted; ++c) {
                litenpu_run_stats_t fstats;
                uint32_t tmo_c = (cores[c]->cfg.timeout_ms != 0u)
                                     ? cores[c]->cfg.timeout_ms
                                     : dev0->default_timeout_ms;
                int wrc;

                if (rc != LITENPU_OK) {
                    int crc = litenpu_exec_core_cancel_async(cores[c], handles[c]);
                    if (crc == LITENPU_OK) {
                        litenpu_exec_async_slot_t *sl;
                        core_lock_impl(cores[c]);
                        sl = litenpu_exec_async_find_slot(cores[c], handles[c].handle_id);
                        sess_clear_async_slot_with_req_locked(cores[c], sl);
                        core_unlock_impl(cores[c]);
                        continue;
                    }
                }
                litenpu_drv_memzero(&fstats, sizeof(fstats));
                wrc = litenpu_exec_core_wait(cores[c], handles[c], tmo_c, &fstats);
                if (wrc == LITENPU_OK) {
                    litenpu_exec_error_context_clear(cores[c]);
                    agg.hw_cycles    += fstats.hw_cycles;
                    agg.stall_cycles += fstats.stall_cycles;
                    sess_accum_run_stats(&agg, &fstats, true);
                } else {
                    int crc;
                    litenpu_exec_async_slot_t *sl;
                    litenpu_exec_error_context_from_session(
                        cores[c], "Parallel group wait failed", wrc);
                    if (rc == LITENPU_OK) {
                        rc = wrc;
                    }
                    crc = litenpu_exec_core_cancel_async(cores[c], handles[c]);
                    core_lock_impl(cores[c]);
                    sl = litenpu_exec_async_find_slot(cores[c], handles[c].handle_id);
                    if (sl != NULL) {
                        if (crc == LITENPU_OK) {
                            sess_clear_async_slot_with_req_locked(cores[c], sl);
                        } else {
                            litenpu_runner_async_t req_copy = *litenpu_exec_async_slot_req(sl);
                            int prc;
                            core_unlock_impl(cores[c]);
                            prc = litenpu_runner_poll_async(cores[c]->runner, &req_copy);
                            core_lock_impl(cores[c]);
                            sl = litenpu_exec_async_find_slot(cores[c], handles[c].handle_id);
                            if (sl != NULL) {
                                if (prc != LITENPU_POLL_PENDING) {
                                    if (prc == LITENPU_POLL_DONE) {
                                        (void)litenpu_runner_finish_async(
                                            cores[c]->runner, &req_copy, 0ULL, 0ULL, NULL);
                                    }
                                    sess_clear_async_slot_with_req_locked(cores[c], sl);
                                } else {
                                    cores[c]->busy_handle = handles[c].handle_id;
                                    keep_busy[c] = true;
                                }
                            }
                        }
                    }
                    core_unlock_impl(cores[c]);
                }
            }
            for (c = 0u; c < acquired; ++c) {
                if (!keep_busy[c]) {
                    ctx_end(cores[c]);
                }
            }
            if (rc != LITENPU_OK) {
                return rc;
            }
        }

        offset += chunk;
    }

    sess_finalize_agg_stats(dev0, t0, &agg, stats_out);
    return LITENPU_OK;
}
