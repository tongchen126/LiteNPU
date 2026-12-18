/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L4 Session, Immutable Model, Framework Tensor View
 * Binding (FP32 boundary quant/dequant, strided packing, 16B zero-copy BO import),
 * 8-entry Shape-Keyed Cache, Baremetal Batch Runner, and 3-Function Delegate API.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"

/* Freestanding Constants & Pool-Backed Object Capacities --------------------------------------- */

#ifndef LITENPU_SESSION_MAX_STATIC_IO
#define LITENPU_SESSION_MAX_STATIC_IO 16u
#endif

#define LITENPU_SESSION_MAX_ASYNC_SLOTS LITENPU_RUNNER_MAX_ARENA_SLOTS
#define LITENPU_SESSION_DYN_IO_ALIGN   16u
#include "litenpu_session_internal.h"

/* Freestanding String & Division Helpers -------------------------------------------------------- */

uint64_t sess_udiv64(uint64_t num, uint64_t den)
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

static size_t sess_strlen(const char *s)
{
    size_t n = 0u;
    if (s == NULL) {
        return 0u;
    }
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

static void sess_copy_str(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;
    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src != NULL) {
        while (i + 1u < cap && src[i] != '\0') {
            dst[i] = src[i];
            ++i;
        }
    }
    dst[i] = '\0';
}

static void sess_append_str(char *dst, size_t cap, const char *src)
{
    size_t pos;
    size_t i = 0u;
    if (dst == NULL || cap == 0u || src == NULL) {
        return;
    }
    pos = sess_strlen(dst);
    while (pos + 1u < cap && src[i] != '\0') {
        dst[pos] = src[i];
        ++pos;
        ++i;
    }
    dst[pos] = '\0';
}

static void sess_append_i32(char *dst, size_t cap, int32_t val)
{
    char tmp[16];
    uint32_t u;
    size_t n = 0u;
    size_t pos;

    if (dst == NULL || cap == 0u) {
        return;
    }
    pos = sess_strlen(dst);
    if (val < 0) {
        if (pos + 1u < cap) {
            dst[pos++] = '-';
        }
        u = (uint32_t)(-(val + 1)) + 1u;
    } else {
        u = (uint32_t)val;
    }
    do {
        uint32_t q = u / 10u;
        uint32_t rem = u - (q * 10u);
        tmp[n++] = (char)('0' + rem);
        u = q;
    } while (u != 0u && n < sizeof(tmp));

    while (n > 0u && pos + 1u < cap) {
        dst[pos++] = tmp[--n];
    }
    dst[pos] = '\0';
}

void sess_set_error(litenpu_session_t *sess, const char *msg, int32_t rc)
{
    if (sess == NULL) {
        return;
    }
    sess_copy_str(sess->last_error, sizeof(sess->last_error), msg);
    if (rc != LITENPU_OK) {
        sess_append_str(sess->last_error, sizeof(sess->last_error), " (rc=");
        sess_append_i32(sess->last_error, sizeof(sess->last_error), rc);
        sess_append_str(sess->last_error, sizeof(sess->last_error), ")");
    }
}

size_t sess_align_up_size(size_t val, size_t align)
{
    return (val + (align - 1u)) & ~(align - 1u);
}

static size_t sess_dyn_io_res_offset(size_t io_count, size_t desc_bytes)
{
    return sess_align_up_size(io_count * desc_bytes,
                              (size_t)LITENPU_SESSION_DYN_IO_ALIGN);
}

static sess_io_res_t *sess_dyn_in_res(litenpu_session_t *sess)
{
    size_t off;

    if (sess == NULL || sess->model == NULL || sess->dyn_run_ins == NULL) {
        return NULL;
    }
    off = sess_dyn_io_res_offset((size_t)sess->model->num_inputs,
                                 sizeof(litenpu_runner_in_t));
    return (sess_io_res_t *)(void *)((uint8_t *)sess->dyn_run_ins + off);
}

static sess_io_res_t *sess_dyn_out_res(litenpu_session_t *sess)
{
    size_t off;

    if (sess == NULL || sess->model == NULL || sess->dyn_run_outs == NULL) {
        return NULL;
    }
    off = sess_dyn_io_res_offset((size_t)sess->model->num_outputs,
                                 sizeof(litenpu_runner_out_t));
    return (sess_io_res_t *)(void *)((uint8_t *)sess->dyn_run_outs + off);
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

void sess_lock_session(litenpu_session_t *sess)
{
    if (sess == NULL) {
        return;
    }
    if (sess->has_os_mtx && sess->dev != NULL && sess->dev->hooks.mutex_lock != NULL) {
        sess->dev->hooks.mutex_lock(sess->dev->hooks.user_ctx, sess->os_mtx);
    } else {
        litenpu_drv_spin_lock(&sess->spin);
    }
}

void sess_unlock_session(litenpu_session_t *sess)
{
    if (sess == NULL) {
        return;
    }
    if (sess->has_os_mtx && sess->dev != NULL && sess->dev->hooks.mutex_unlock != NULL) {
        sess->dev->hooks.mutex_unlock(sess->dev->hooks.user_ctx, sess->os_mtx);
    } else {
        litenpu_drv_spin_unlock(&sess->spin);
    }
}

/* Immutable Model API (`litenpu_model_t`) ------------------------------------------------------ */

void litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy  = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->timeout_ms       = LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    cfg->enable_hw_baking = true;
    cfg->copy_pkg_blob    = (LITENPU_CFG_DEFAULT_COPY_PKG_BLOB != 0) ? true : false;
}

/* Session Lifecycle (`litenpu_session_t`) & Shape-Keyed Cache ---------------------------------- */

void sess_clear_cache_entry(
    litenpu_device_t         *dev,
    sess_shape_cache_entry_t *e)
{
    if (e == NULL) {
        return;
    }
    if (e->ext_bo != NULL && dev != NULL) {
        (void)litenpu_bo_free(dev, e->ext_bo);
        e->ext_bo = NULL;
    }
    if (e->staging_host != NULL && !e->staging_is_static &&
        dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, e->staging_host);
    }
    litenpu_drv_memzero(e, sizeof(*e));
}

void litenpu_session_cfg_init_default(litenpu_session_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->override_runner_cfg = false;
    cfg->fallback_policy     = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core      = LITENPU_CORE_ANY;
    cfg->timeout_ms          = LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    cfg->enable_hw_baking    = true;
    cfg->thread_safe         = true;
    cfg->enable_shape_cache  = true;
}

int litenpu_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out)
{
    litenpu_session_cfg_t eff_cfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_device_t *dev;
    litenpu_session_t *s = NULL;
    int32_t slot = -1;
    uint32_t probe_core;
    int rc;

    if (model == NULL || sess_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *sess_out = NULL;

    dev = model->dev;
    if (dev == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_session_cfg_init_default(&eff_cfg);
    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    }

    litenpu_runner_cfg_init_default(&rcfg);
    if (eff_cfg.override_runner_cfg) {
        rcfg.fallback_policy  = eff_cfg.fallback_policy;
        rcfg.preferred_core   = eff_cfg.preferred_core;
        rcfg.timeout_ms       = eff_cfg.timeout_ms;
        rcfg.enable_hw_baking = eff_cfg.enable_hw_baking;
    } else {
        rcfg.fallback_policy  = model->cfg.fallback_policy;
        rcfg.preferred_core   = model->cfg.preferred_core;
        rcfg.timeout_ms       = model->cfg.timeout_ms;
        rcfg.enable_hw_baking = model->cfg.enable_hw_baking;
    }
    rcfg.static_arena_buf   = eff_cfg.static_arena_buf;
    rcfg.static_arena_bytes = eff_cfg.static_arena_bytes;
    rcfg.static_desc_buf    = eff_cfg.static_desc_buf;
    rcfg.static_desc_cap    = eff_cfg.static_desc_cap;
    if (litenpu_get_kernel_backend_ops(dev->ops) != NULL) {
        rcfg.preferred_core = LITENPU_CORE_ANY;
    }

    if (dev->hooks.host_alloc != NULL) {
        s = (litenpu_session_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            sizeof(struct litenpu_session),
            64u
        );
        if (s == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(s, sizeof(*s));
        s->owns_heap_struct = true;
        s->static_slot      = -1;
    } else {
        void *pool_block = NULL;
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_SESSION,
                                sizeof(struct litenpu_session), &pool_block, &slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        s = (litenpu_session_t *)pool_block;
        litenpu_drv_memzero(s, sizeof(*s));
        s->owns_heap_struct = false;
        s->static_slot      = slot;
    }

    s->model = model;
    s->dev   = dev;
    s->cfg   = eff_cfg;
    s->next_async_id = 1ULL;
    litenpu_drv_spin_init(&s->spin);

    if (dev->hooks.host_alloc != NULL) {
        size_t slots_bytes = (size_t)LITENPU_SESSION_MAX_ASYNC_SLOTS *
                             sizeof(sess_async_slot_t);
        size_t extra_bytes = 0u;
        size_t alloc_bytes;
        if (litenpu_get_kernel_backend_ops(dev->ops) != NULL) {
            extra_bytes = sess_align_up_size(sizeof(sess_batch_runtime_t), 64u);
        }
        alloc_bytes = sess_align_up_size(slots_bytes, 64u) + extra_bytes;
        if (extra_bytes == 0u) {
            alloc_bytes = slots_bytes;
        }
        s->async_slots = (sess_async_slot_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            alloc_bytes,
            64u
        );
        if (s->async_slots == NULL) {
            litenpu_session_destroy(s);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(s->async_slots, alloc_bytes);
        s->async_slot_cap   = LITENPU_SESSION_MAX_ASYNC_SLOTS;
        s->async_slots_heap = true;
    } else {
        s->async_slots      = s->static_async_slots;
        s->async_slot_cap   = LITENPU_SESSION_STATIC_ASYNC_SLOTS;
        s->async_slots_heap = false;
    }

    probe_core = (rcfg.preferred_core != LITENPU_CORE_ANY &&
                  rcfg.preferred_core < litenpu_get_num_cores(dev))
                     ? rcfg.preferred_core
                     : 0u;
    rc = litenpu_get_core_caps(dev, probe_core, &s->core_caps);
    if (rc != LITENPU_OK) {
        litenpu_session_destroy(s);
        return rc;
    }

    if (eff_cfg.thread_safe &&
        dev->hooks.mutex_init != NULL &&
        dev->hooks.mutex_lock != NULL &&
        dev->hooks.mutex_unlock != NULL &&
        dev->hooks.mutex_destroy != NULL) {
        rc = dev->hooks.mutex_init(dev->hooks.user_ctx, &s->os_mtx);
        if (rc != LITENPU_OK) {
            litenpu_session_destroy(s);
            return rc;
        }
        s->has_os_mtx = true;
    }

    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &s->runner);
    if (rc != LITENPU_OK) {
        litenpu_session_destroy(s);
        return rc;
    }

    if (model->num_inputs > LITENPU_SESSION_MAX_STATIC_IO ||
        model->num_outputs > LITENPU_SESSION_MAX_STATIC_IO) {
        uint32_t max_io = (model->num_inputs > model->num_outputs)
                              ? model->num_inputs
                              : model->num_outputs;
        size_t in_desc_off;
        size_t out_desc_off;
        size_t in_block_bytes;
        size_t out_block_bytes;
        if (dev->hooks.host_alloc == NULL) {
            litenpu_session_destroy(s);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        in_desc_off = sess_dyn_io_res_offset((size_t)model->num_inputs,
                                             sizeof(litenpu_runner_in_t));
        out_desc_off = sess_dyn_io_res_offset((size_t)model->num_outputs,
                                              sizeof(litenpu_runner_out_t));
        in_block_bytes = in_desc_off +
            (size_t)model->num_inputs * sizeof(sess_io_res_t);
        out_block_bytes = out_desc_off +
            (size_t)model->num_outputs * sizeof(sess_io_res_t);
        s->dyn_run_ins = (litenpu_runner_in_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            in_block_bytes,
            (size_t)LITENPU_SESSION_DYN_IO_ALIGN
        );
        s->dyn_run_outs = (litenpu_runner_out_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            out_block_bytes,
            (size_t)LITENPU_SESSION_DYN_IO_ALIGN
        );
        if (s->dyn_run_ins == NULL || s->dyn_run_outs == NULL) {
            litenpu_session_destroy(s);
            return LITENPU_ERR_NO_MEM;
        }
        s->dyn_io_cap = max_io;
    }

    rc = sess_model_attach_child((litenpu_model_t *)model);
    if (rc != LITENPU_OK) {
        litenpu_session_destroy(s);
        return rc;
    }
    s->model_attached = true;

    *sess_out = s;
    return LITENPU_OK;
}

void sess_release_io_res_list(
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
        if (r->cache_entry != NULL && r->cache_entry->pin_count > 0u) {
            r->cache_entry->pin_count -= 1u;
            r->cache_entry = NULL;
        }
    }
}

static void sess_clear_async_slot_ex(
    litenpu_device_t  *dev,
    sess_async_slot_t *slot,
    bool               free_tracking_lists)
{
    sess_io_res_t *keep_ins  = NULL;
    sess_io_res_t *keep_outs = NULL;

    if (slot == NULL) {
        return;
    }
    if (slot->ins != NULL) {
        sess_release_io_res_list(dev, slot->ins, slot->num_in);
        if (slot->ins != slot->static_ins) {
            if (free_tracking_lists) {
                if (dev != NULL && dev->hooks.host_free != NULL) {
                    dev->hooks.host_free(dev->hooks.user_ctx, slot->ins);
                }
            } else {
                keep_ins = slot->ins;
            }
        }
    }
    if (slot->outs != NULL) {
        sess_release_io_res_list(dev, slot->outs, slot->num_out);
        if (slot->outs != slot->static_outs) {
            if (free_tracking_lists) {
                if (dev != NULL && dev->hooks.host_free != NULL) {
                    dev->hooks.host_free(dev->hooks.user_ctx, slot->outs);
                }
            } else {
                keep_outs = slot->outs;
            }
        }
    }
    litenpu_drv_memzero(slot, sizeof(*slot));
    if (!free_tracking_lists) {
        slot->ins  = keep_ins;
        slot->outs = keep_outs;
    }
}

static void sess_clear_async_slot(
    litenpu_device_t  *dev,
    sess_async_slot_t *slot)
{
    sess_clear_async_slot_ex(dev, slot, false);
}

uint64_t litenpu_session_workspace_available_bytes(const litenpu_session_t *sess)
{
    if (sess == NULL || sess->runner == NULL) {
        return 0ULL;
    }
    return litenpu_runner_workspace_available_bytes(sess->runner);
}

void litenpu_session_destroy(litenpu_session_t *sess)
{
    litenpu_device_t *dev;
    litenpu_model_t *model = NULL;
    bool model_attached = false;
    bool owns_heap;
    int32_t slot;
    uint32_t i;

    if (sess == NULL) {
        return;
    }
    dev = sess->dev;
    model = (litenpu_model_t *)(uintptr_t)sess->model;
    model_attached = sess->model_attached;
    owns_heap = sess->owns_heap_struct;
    slot = sess->static_slot;

    if (sess->async_slots != NULL) {
        /* First retire/wait any active runner async request before tearing down
         * runner/workspace or slot-owned staging buffers. */
        for (i = 0u; i < sess->async_slot_cap; ++i) {
            sess_async_slot_t *as = &sess->async_slots[i];
            if (!as->in_use || as->is_sync_fallback || as->failed_cleanup ||
                as->poll_completed || !as->runner_req.active ||
                sess->runner == NULL) {
                continue;
            }
            if (as->runner_req.fence.job_id != 0ULL) {
                int crc = litenpu_sched_cancel(dev, as->runner_req.fence);
                if (crc == LITENPU_OK) {
                    (void)litenpu_runner_poll_async(sess->runner, &as->runner_req);
                    continue;
                }
            }
            {
                int wrc = litenpu_runner_wait_async(sess->runner, &as->runner_req, NULL);
                if (wrc == LITENPU_ERR_HAL_TIMEOUT) {
                    int prc = litenpu_runner_poll_async(sess->runner, &as->runner_req);
                    if (prc == LITENPU_POLL_PENDING) {
                        (void)litenpu_runner_wait_async(sess->runner, &as->runner_req, NULL);
                    }
                } else if (wrc != LITENPU_OK) {
                    (void)litenpu_runner_poll_async(sess->runner, &as->runner_req);
                }
            }
        }
    }

    if (sess->runner != NULL) {
        litenpu_runner_destroy(sess->runner);
        sess->runner = NULL;
    }

    if (sess->async_slots != NULL) {
        for (i = 0u; i < sess->async_slot_cap; ++i) {
            sess_clear_async_slot_ex(dev, &sess->async_slots[i], true);
        }
        if (sess->async_slots_heap && dev != NULL && dev->hooks.host_free != NULL) {
            sess_batch_runtime_t *br = sess_batch_runtime_get(sess);
            if (br != NULL && br->stage_block != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, br->stage_block);
                br->stage_block = NULL;
                br->stage_block_bytes = 0u;
            }
            dev->hooks.host_free(dev->hooks.user_ctx, sess->async_slots);
        }
        sess->async_slots = NULL;
    }

    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        sess_clear_cache_entry(dev, &sess->shape_cache[i]);
    }

    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (sess->dyn_run_ins != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess->dyn_run_ins);
        }
        if (sess->dyn_run_outs != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess->dyn_run_outs);
        }
        if (sess->reusable_staging != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess->reusable_staging);
            sess->reusable_staging = NULL;
            sess->reusable_staging_bytes = 0u;
        }
    }

    if (sess->has_os_mtx && dev != NULL && dev->hooks.mutex_destroy != NULL &&
        sess->os_mtx != NULL) {
        dev->hooks.mutex_destroy(dev->hooks.user_ctx, sess->os_mtx);
    }

    {
        litenpu_pool_t *pool = (dev != NULL) ? dev->pool : NULL;
        litenpu_drv_memzero(sess, sizeof(*sess));
        if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess);
        } else if (slot >= 0) {
            litenpu_pool_release(pool, LITENPU_POOL_SESSION, slot);
        }
    }
    if (model_attached && model != NULL) {
        if (sess_model_detach_child(model)) {
            sess_model_finalize(model);
        }
    }
}

const char *litenpu_session_last_error(const litenpu_session_t *sess)
{
    if (sess == NULL) {
        return "NULL session";
    }
    return sess->last_error;
}

/* Strided Tensor Pack / Unpack & Shape-Keyed Cache Lookup -------------------------------------- */

sess_batch_runtime_t *sess_batch_runtime_get(litenpu_session_t *sess)
{
    size_t slots_bytes;
    size_t tail_off;

    if (sess == NULL || sess->async_slots == NULL || !sess->async_slots_heap ||
        sess->dev == NULL || sess->dev->ops == NULL ||
        litenpu_get_kernel_backend_ops(sess->dev->ops) == NULL) {
        return NULL;
    }
    slots_bytes = (size_t)LITENPU_SESSION_MAX_ASYNC_SLOTS *
                  sizeof(sess_async_slot_t);
    tail_off = sess_align_up_size(slots_bytes, 64u);
    return (sess_batch_runtime_t *)(void *)((uint8_t *)sess->async_slots + tail_off);
}

static int sess_batch_stage_compute_caps(litenpu_session_t    *sess,
                                         sess_batch_runtime_t *arena)
{
    uint32_t i;
    uint64_t in_total = 0ULL;
    uint64_t out_total = 0ULL;

    for (i = 0u; i < sess->model->num_inputs; ++i) {
        litenpu_io_info_t info;
        uint32_t           bytes;
        uint64_t           need;
        int rc;

        litenpu_drv_memzero(&info, sizeof(info));
        rc = litenpu_runner_get_input_info(sess->runner, i, &info);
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
    for (i = 0u; i < sess->model->num_outputs; ++i) {
        litenpu_io_info_t info;
        uint64_t           need;
        int rc;

        litenpu_drv_memzero(&info, sizeof(info));
        rc = litenpu_runner_get_output_info(sess->runner, i, &info);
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
    litenpu_session_t *sess,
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
    if (sess == NULL || need_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    br = sess_batch_runtime_get(sess);
    if (br == NULL || br->stage_active == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (br->stage_block == NULL) {
        uint64_t total64;
        size_t   total;
        int      rc;

        if (br->stage_caps_ready == 0u) {
            rc = sess_batch_stage_compute_caps(sess, br);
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
        if (sess->dev == NULL || sess->dev->hooks.host_alloc == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        br->stage_block = (uint8_t *)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx, total, 64u);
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

static int sess_batch_rebind_input_staging(
    litenpu_session_t    *sess,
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
    rc = sess_batch_stage_alloc(sess, false,
                                (copy_bytes > 0u) ? copy_bytes : 1u, &bank);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (copy_bytes > 0u) {
        litenpu_drv_memcpy(bank, tmp, copy_bytes);
    }
    if (res->staging_owned && sess->dev != NULL &&
        sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, tmp);
    }
    res->staging_host  = bank;
    res->staging_bytes = copy_bytes;
    res->staging_owned = false;
    res->staging_reuse = false;
    run_in->data       = bank;
    return LITENPU_OK;
}

static int sess_batch_rebind_output_staging(
    litenpu_session_t     *sess,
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
    rc = sess_batch_stage_alloc(sess, true, need_bytes, &bank);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (res->staging_owned && sess->dev != NULL &&
        sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, tmp);
    }
    res->staging_host  = bank;
    res->staging_bytes = need_bytes;
    res->staging_owned = false;
    res->staging_reuse = false;
    run_out->data      = bank;
    return LITENPU_OK;
}

/*
 * Release this batch item's shape-cache pin once its staging has been rebound
 * into the bounded per-item bank slice. The persistent shape-cache buffer is
 * then reusable by the next sequential item without clobbering pins still held
 * by in-flight/poll-completed async slots; ordinary single-run release paths
 * keep using `sess_release_io_res_list()`.
 */
static void sess_batch_release_cache_pin(sess_io_res_t *res)
{
    if (res == NULL || res->cache_entry == NULL) {
        return;
    }
    if (res->cache_entry->pin_count > 0u) {
        res->cache_entry->pin_count -= 1u;
    }
    res->cache_entry = NULL;
}

int sess_alloc_static_staging_slice_locked(
    litenpu_session_t *sess,
    size_t            *bump_off_io,
    size_t             need_bytes,
    void             **ptr_out)
{
    uintptr_t base;
    size_t    total;
    size_t    cand_off;
    bool      moved;

    *ptr_out = NULL;
    if (sess->cfg.static_staging_buf == NULL || sess->cfg.static_staging_bytes < need_bytes) {
        return LITENPU_ERR_NO_MEM;
    }
    base  = (uintptr_t)sess->cfg.static_staging_buf;
    total = sess->cfg.static_staging_bytes;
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
        if (sess->async_slots == NULL) {
            break;
        }
        for (s = 0u; s < sess->async_slot_cap && !moved; ++s) {
            const sess_async_slot_t *as = &sess->async_slots[s];
            const sess_io_res_t     *lists[2];
            uint32_t                 cnts[2];
            uint32_t                 li;
            if (!as->in_use) {
                continue;
            }
            lists[0] = as->ins;
            cnts[0]  = as->num_in;
            lists[1] = as->outs;
            cnts[1]  = as->num_out;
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

static int sess_run_locked(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    uint32_t                     flags,
    litenpu_run_stats_t         *stats_out)
{
    litenpu_runner_in_t *run_ins;
    litenpu_runner_out_t *run_outs;
    litenpu_runner_prepack_binding_t
        prepack_bindings[LITENPU_SESSION_PREPACK_FUSE_MAX_IO];
    bool allow_fuse = (num_in <= (uint32_t)LITENPU_SESSION_PREPACK_FUSE_MAX_IO);
    sess_io_res_t in_res_static[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t out_res_static[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t *in_res  = in_res_static;
    sess_io_res_t *out_res = out_res_static;
    size_t static_bump_off = 0u;
    uint32_t i;
    int rc = LITENPU_OK;

    if (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    litenpu_drv_memzero(in_res_static, sizeof(in_res_static));
    litenpu_drv_memzero(out_res_static, sizeof(out_res_static));

    if (num_in > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            sess_set_error(sess, "Too many inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        in_res = sess_dyn_in_res(sess);
        if (in_res == NULL) {
            sess_set_error(sess, "Input tracking storage unavailable", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(in_res, (size_t)num_in * sizeof(sess_io_res_t));
    }

    if (num_out > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            sess_set_error(sess, "Too many outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        out_res = sess_dyn_out_res(sess);
        if (out_res == NULL) {
            sess_set_error(sess, "Output tracking storage unavailable", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(out_res, (size_t)num_out * sizeof(sess_io_res_t));
    }

    if (allow_fuse) {
        litenpu_drv_memzero(prepack_bindings, sizeof(prepack_bindings));
    }
    for (i = 0u; i < num_in; ++i) {
        rc = sess_prepare_input_binding(
            sess, i, &inputs[i], false, &static_bump_off, &run_ins[i],
            &in_res[i], allow_fuse ? &prepack_bindings[i] : NULL, allow_fuse);
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = sess_prepare_output_binding(
            sess, i, &outputs[i], false, false, &static_bump_off, &run_outs[i], &out_res[i]);
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    rc = ltr_runner_run_multi_flags_ex(
        sess->runner, run_ins, allow_fuse ? prepack_bindings : NULL, num_in,
        run_outs, num_out, flags, stats_out);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "litenpu_runner_run_multi failed", rc);
        goto done;
    }

    for (i = 0u; i < num_out; ++i) {
        const sess_io_res_t *r = &out_res[i];
        rc = sess_unpack_output_view(
            sess, i, &outputs[i], r->staging_host,
            (uint64_t)r->staging_bytes, r->view_span_bytes,
            r->is_contiguous, r->needs_quant, r->layout_xform,
            r->elem_count, r->elem_bytes
        );
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    sess->last_error[0] = '\0';

done:
    sess_release_io_res_list(sess->dev, in_res, num_in);
    sess_release_io_res_list(sess->dev, out_res, num_out);
    return rc;
}

/* Session Inference Execution (`litenpu_session_run` & Async / Batch APIs) --------------------- */

int litenpu_session_run(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    uint32_t i;
    int rc;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    sess_lock_session(sess);
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        sess_set_error(sess, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        sess_unlock_session(sess);
        return LITENPU_ERR_NULL_PTR;
    }
    if (sess->model != NULL &&
        (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs)) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        sess_unlock_session(sess);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sess->async_slots != NULL) {
        for (i = 0u; i < sess->async_slot_cap; ++i) {
            const sess_async_slot_t *as = &sess->async_slots[i];
            if (as->in_use && !as->is_sync_fallback && !as->failed_cleanup &&
                as->runner_req.active) {
                sess_set_error(sess, "Session already has an in-flight async request", LITENPU_ERR_BUSY);
                sess_unlock_session(sess);
                return LITENPU_ERR_BUSY;
            }
        }
    }
    rc = sess_run_locked(sess, inputs, num_in, outputs, num_out,
                         0u, stats_out);
    sess_unlock_session(sess);
    return rc;
}

static sess_async_slot_t *sess_find_async_slot_locked(
    litenpu_session_t *sess,
    uint64_t           handle_id)
{
    uint32_t i;
    if (sess->async_slots == NULL || handle_id == 0ULL) {
        return NULL;
    }
    for (i = 0u; i < sess->async_slot_cap; ++i) {
        if (sess->async_slots[i].in_use && sess->async_slots[i].handle_id == handle_id) {
            return &sess->async_slots[i];
        }
    }
    return NULL;
}

static int sess_run_async_locked(
    litenpu_session_t           *sess,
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
    sess_async_slot_t          **slot_out)
{
    sess_async_slot_t *slot = NULL;
    sess_batch_runtime_t *br = NULL;
    sess_io_res_t *keep_ins = NULL;
    sess_io_res_t *keep_outs = NULL;
    litenpu_runner_in_t *run_ins;
    litenpu_runner_out_t *run_outs;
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

    if (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    for (i = 0u; i < sess->async_slot_cap; ++i) {
        if (!sess->async_slots[i].in_use) {
            slot = &sess->async_slots[i];
            break;
        }
    }
    if (slot == NULL) {
        sess_set_error(sess, "Session async slot limit reached", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }

    if (slot->ins != NULL && slot->ins != slot->static_ins) {
        keep_ins = slot->ins;
    }
    if (slot->outs != NULL && slot->outs != slot->static_outs) {
        keep_outs = slot->outs;
    }
    litenpu_drv_memzero(slot, sizeof(*slot));
    slot->ins       = keep_ins;
    slot->outs      = keep_outs;
    slot->in_use    = true;
    slot->handle_id = sess->next_async_id++;
    if (sess->next_async_id == 0ULL) {
        sess->next_async_id = 1ULL;
    }

    if (!litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        slot->is_sync_fallback = true;
        slot->saved_rc = sess_run_locked(
            sess, inputs, num_in, outputs, num_out,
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
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Kernel batch slot index out of range", LITENPU_ERR_BUSY);
            return LITENPU_ERR_BUSY;
        }
        br = sess_batch_runtime_get(sess);
        if (br == NULL) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Kernel batch runtime unavailable", LITENPU_ERR_UNSUPPORTED_OP);
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        slot_idx              = batch_idx;
        slot->arena_slot_idx  = batch_idx;
        slot->has_arena_slot  = true;
        found_arena           = true;
    } else {
        if (allow_grow) {
            uint32_t want = sess->async_slot_cap;
            if (want > (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS) {
                want = (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS;
            }
            if (want > 1u) {
                (void)litenpu_runner_ensure_arena_slots(sess->runner, want);
            }
        }
        nslots = litenpu_runner_num_arena_slots(sess->runner);
        if (nslots == 0u) {
            nslots = 1u;
        }
        for (probe = 0u; probe < nslots; ++probe) {
            uint32_t cand = (sess->async_rr_cursor + probe) % nslots;
            bool busy = false;
            uint32_t s;
            for (s = 0u; s < sess->async_slot_cap; ++s) {
                const sess_async_slot_t *as = &sess->async_slots[s];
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
                sess->async_rr_cursor = (cand + 1u) % nslots;
                found_arena           = true;
                break;
            }
        }
    }
    if (!found_arena) {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "All async arena slots are busy", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }

    if (num_in <= LITENPU_SESSION_MAX_STATIC_IO) {
        if (slot->ins != NULL && slot->ins != slot->static_ins &&
            sess->dev->hooks.host_free != NULL) {
            sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, slot->ins);
        }
        slot->ins = slot->static_ins;
    } else if (sess->dev->hooks.host_alloc != NULL) {
        if (slot->ins == NULL) {
            slot->ins = (sess_io_res_t *)sess->dev->hooks.host_alloc(
                sess->dev->hooks.user_ctx,
                (size_t)num_in * sizeof(sess_io_res_t),
                (size_t)LITENPU_SESSION_DYN_IO_ALIGN
            );
            if (slot->ins == NULL) {
                sess_clear_async_slot(sess->dev, slot);
                sess_set_error(sess, "Failed to allocate async input tracking list", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
        }
        litenpu_drv_memzero(slot->ins, (size_t)num_in * sizeof(sess_io_res_t));
    } else {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "Too many async inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    slot->num_in = num_in;

    if (num_out <= LITENPU_SESSION_MAX_STATIC_IO) {
        if (slot->outs != NULL && slot->outs != slot->static_outs &&
            sess->dev->hooks.host_free != NULL) {
            sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, slot->outs);
        }
        slot->outs = slot->static_outs;
    } else if (sess->dev->hooks.host_alloc != NULL) {
        if (slot->outs == NULL) {
            slot->outs = (sess_io_res_t *)sess->dev->hooks.host_alloc(
                sess->dev->hooks.user_ctx,
                (size_t)num_out * sizeof(sess_io_res_t),
                (size_t)LITENPU_SESSION_DYN_IO_ALIGN
            );
            if (slot->outs == NULL) {
                sess_clear_async_slot(sess->dev, slot);
                sess_set_error(sess, "Failed to allocate async output tracking list", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
        }
        litenpu_drv_memzero(slot->outs, (size_t)num_out * sizeof(sess_io_res_t));
    } else {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "Too many async outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    slot->num_out = num_out;

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    if (batch_mode) {
        if (batch_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Kernel batch staging slot index out of range", LITENPU_ERR_BUSY);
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
        rc = sess_prepare_input_binding(
            sess, i, &inputs[i], share_reusable_staging,
            &static_bump_off, &run_ins[i], &slot->ins[i],
            allow_fuse ? &prepack_bindings[i] : NULL, allow_fuse);
        if (rc == LITENPU_OK && batch_mode &&
            !(allow_fuse &&
              (prepack_bindings[i].flags &
               (LITENPU_RUNNER_PREPACK_VIEW |
                LITENPU_RUNNER_PREPACK_STORAGE)) != 0u)) {
            rc = sess_batch_rebind_input_staging(sess, &slot->ins[i], &run_ins[i]);
            if (rc == LITENPU_OK) {
                sess_batch_release_cache_pin(&slot->ins[i]);
            }
        }
        if (rc != LITENPU_OK) {
            if (br != NULL) {
                br->stage_active = 0u;
            }
            sess_clear_async_slot(sess->dev, slot);
            return rc;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = sess_prepare_output_binding(
            sess, i, &outputs[i], true, share_reusable_staging,
            &static_bump_off, &run_outs[i], &slot->outs[i]);
        if (rc == LITENPU_OK && batch_mode) {
            rc = sess_batch_rebind_output_staging(sess, &slot->outs[i], &run_outs[i]);
            if (rc == LITENPU_OK) {
                sess_batch_release_cache_pin(&slot->outs[i]);
            }
        }
        if (rc != LITENPU_OK) {
            if (br != NULL) {
                br->stage_active = 0u;
            }
            sess_clear_async_slot(sess->dev, slot);
            return rc;
        }
    }
    if (br != NULL) {
        br->stage_active = 0u;
    }

    if (batch_mode) {
        rc = ltr_runner_prepare_batch_item_ex(
            sess->runner,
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
            sess->runner,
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
            sess->runner,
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
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, batch_mode ? "litenpu_runner_prepare_batch_item failed"
                                      : (prepare_only ? "litenpu_runner_prepare_async failed"
                                                      : "litenpu_runner_submit_async failed"), rc);
        return rc;
    }

    sess->last_error[0] = '\0';
    handle_out->handle_id = slot->handle_id;
    if (slot_out != NULL) {
        *slot_out = slot;
    }
    return LITENPU_OK;
}

static int sess_run_async_impl(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    uint32_t                     flags,
    bool                         prepare_only,
    bool                         share_reusable_staging,
    bool                         allow_grow,
    litenpu_async_handle_t      *handle_out,
    sess_async_slot_t          **slot_out)
{
    int rc;

    if (sess == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));

    sess_lock_session(sess);
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        sess_set_error(sess, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        sess_unlock_session(sess);
        return LITENPU_ERR_NULL_PTR;
    }

    rc = sess_run_async_locked(
        sess, inputs, num_in, outputs, num_out, flags, prepare_only,
        false, share_reusable_staging, allow_grow, 0u, handle_out, slot_out);
    sess_unlock_session(sess);
    return rc;
}

int sess_run_async_single_flight(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    if (sess == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    return sess_run_async_impl(sess, inputs, num_in, outputs, num_out, 0u,
                               false, false, false, handle_out, NULL);
}

int litenpu_session_run_async(
    litenpu_session_t           *sess,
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
    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = sess_run_async_impl(
        sess, inputs, num_in, outputs, num_out, 0u, false, false, true,
        handle_out, NULL);
    return rc;
}

int litenpu_session_poll(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle)
{
    sess_async_slot_t *slot;
    int rc;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (slot->is_sync_fallback) {
        rc = slot->saved_rc;
        if (rc == LITENPU_OK) {
            sess->last_error[0] = '\0';
            rc = LITENPU_POLL_DONE;
        } else {
            sess_set_error(sess, "Async fallback operation failed", rc);
        }
        sess_unlock_session(sess);
        return rc;
    }
    if (slot->failed_cleanup) {
        rc = slot->saved_rc;
        if (rc >= 0) {
            rc = LITENPU_ERR_BUSY;
        }
        sess_set_error(sess, "Async request failed or was cancelled", rc);
        sess_unlock_session(sess);
        return rc;
    }
    if (slot->poll_completed) {
        sess->last_error[0] = '\0';
        sess_unlock_session(sess);
        return LITENPU_POLL_DONE;
    }
    rc = litenpu_runner_poll_async(sess->runner, &slot->runner_req);
    if (rc == LITENPU_POLL_PENDING) {
        sess_unlock_session(sess);
        return LITENPU_POLL_PENDING;
    }
    if (rc == LITENPU_POLL_DONE) {
        litenpu_run_stats_t st;
        int frc;
        litenpu_drv_memzero(&st, sizeof(st));
        frc = litenpu_runner_finish_async(
            sess->runner, &slot->runner_req, 0ULL, 0ULL, &st);
        if (frc != LITENPU_OK) {
            if (frc >= 0) {
                frc = LITENPU_ERR_BACKEND;
            }
            slot->failed_cleanup = true;
            slot->saved_rc = frc;
            sess_set_error(sess, "Async poll finish failed", frc);
            sess_unlock_session(sess);
            return frc;
        }
        slot->poll_completed = true;
        slot->saved_rc = LITENPU_OK;
        slot->saved_stats = st;
        sess->last_error[0] = '\0';
        sess_unlock_session(sess);
        return LITENPU_POLL_DONE;
    }
    if (rc >= 0) {
        rc = LITENPU_ERR_BACKEND;
    }
    slot->failed_cleanup = true;
    slot->saved_rc = rc;
    sess_set_error(sess, "Async poll failed", rc);
    sess_unlock_session(sess);
    return rc;
}

int litenpu_session_wait(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out)
{
    sess_async_slot_t     *slot;
    litenpu_runner_async_t req_copy;
    litenpu_run_stats_t    local_stats;
    uint32_t               i;
    uint64_t               hw_cyc = 0ULL;
    uint64_t               stl_cyc = 0ULL;
    int                    rc = LITENPU_OK;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));

    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_set_error(sess, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (slot->waiting) {
        sess_set_error(sess, "Async handle already being waited", LITENPU_ERR_BUSY);
        sess_unlock_session(sess);
        return LITENPU_ERR_BUSY;
    }
    if (slot->is_sync_fallback) {
        rc = slot->saved_rc;
        if (stats_out != NULL) {
            litenpu_drv_memcpy(stats_out, &slot->saved_stats, sizeof(local_stats));
        }
        if (rc == LITENPU_OK) {
            sess->last_error[0] = '\0';
        } else {
            sess_set_error(sess, "Async fallback operation failed", rc);
        }
        sess_clear_async_slot(sess->dev, slot);
        sess_unlock_session(sess);
        return rc;
    }
    if (slot->failed_cleanup) {
        rc = slot->saved_rc;
        if (rc >= 0) {
            rc = LITENPU_ERR_BUSY;
        }
        sess_set_error(sess, "Async request failed or was cancelled", rc);
        sess_clear_async_slot(sess->dev, slot);
        sess_unlock_session(sess);
        return rc;
    }
    if (slot->poll_completed) {
        local_stats = slot->saved_stats;
        for (i = 0u; i < slot->num_out; ++i) {
            rc = sess_unpack_output_view(
                sess, i, &slot->outs[i].view, slot->outs[i].staging_host,
                (uint64_t)slot->outs[i].staging_bytes,
                slot->outs[i].view_span_bytes,
                slot->outs[i].is_contiguous, slot->outs[i].needs_quant,
                slot->outs[i].layout_xform, slot->outs[i].elem_count,
                slot->outs[i].elem_bytes);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Async output unpack failed", rc);
                sess_clear_async_slot(sess->dev, slot);
                sess_unlock_session(sess);
                return rc;
            }
        }
        if (stats_out != NULL) {
            litenpu_drv_memcpy(stats_out, &local_stats, sizeof(local_stats));
        }
        sess->last_error[0] = '\0';
        sess_clear_async_slot(sess->dev, slot);
        sess_unlock_session(sess);
        return LITENPU_OK;
    }

    slot->waiting = true;
    req_copy      = slot->runner_req;
    sess_unlock_session(sess);

    {
        uint32_t eff_tmo  = (timeout_ms > 0u) ? timeout_ms : sess->cfg.timeout_ms;
        rc = litenpu_wait_with_stats(sess->dev, req_copy.fence, eff_tmo, &hw_cyc, &stl_cyc);
        if (rc == LITENPU_ERR_HAL_TIMEOUT) {
            int post_p = litenpu_runner_poll_async(sess->runner, &req_copy);
            if (post_p == LITENPU_POLL_PENDING) {
                sess_lock_session(sess);
                slot = sess_find_async_slot_locked(sess, handle.handle_id);
                if (slot != NULL) {
                    slot->runner_req = req_copy;
                    slot->waiting = false;
                }
                sess_set_error(sess, "Async wait timed out", LITENPU_ERR_HAL_TIMEOUT);
                sess_unlock_session(sess);
                return LITENPU_ERR_HAL_TIMEOUT;
            }
            if (post_p == LITENPU_POLL_DONE) {
                rc = litenpu_runner_finish_async(
                    sess->runner, &req_copy, 0ULL, 0ULL, &local_stats);
            } else {
                if (post_p >= 0) {
                    post_p = LITENPU_ERR_BACKEND;
                }
                sess_lock_session(sess);
                slot = sess_find_async_slot_locked(sess, handle.handle_id);
                if (slot != NULL) {
                    slot->runner_req = req_copy;
                    slot->waiting = false;
                    sess_clear_async_slot(sess->dev, slot);
                }
                sess_set_error(sess, "Async wait failed", post_p);
                sess_unlock_session(sess);
                return post_p;
            }
        } else if (rc == LITENPU_OK) {
            rc = litenpu_runner_finish_async(
                sess->runner, &req_copy, hw_cyc, stl_cyc, &local_stats);
        } else {
            int post_p = litenpu_runner_poll_async(sess->runner, &req_copy);
            if (post_p == LITENPU_POLL_PENDING) {
                sess_lock_session(sess);
                slot = sess_find_async_slot_locked(sess, handle.handle_id);
                if (slot != NULL) {
                    slot->runner_req = req_copy;
                    slot->waiting = false;
                }
                sess_set_error(sess, "Async wait failed", rc);
                sess_unlock_session(sess);
                return rc;
            }
            if (post_p == LITENPU_POLL_DONE) {
                rc = litenpu_runner_finish_async(
                    sess->runner, &req_copy, 0ULL, 0ULL, &local_stats);
            } else if (post_p < 0) {
                rc = post_p;
            }
        }
    }

    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_set_error(sess, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    slot->runner_req = req_copy;
    slot->waiting = false;

    if (rc != LITENPU_OK) {
        sess_set_error(sess, "litenpu_runner_wait_async failed", rc);
        sess_clear_async_slot(sess->dev, slot);
        sess_unlock_session(sess);
        return rc;
    }

    for (i = 0u; i < slot->num_out; ++i) {
        rc = sess_unpack_output_view(
            sess,
            i,
            &slot->outs[i].view,
            slot->outs[i].staging_host,
            (uint64_t)slot->outs[i].staging_bytes,
            slot->outs[i].view_span_bytes,
            slot->outs[i].is_contiguous,
            slot->outs[i].needs_quant,
            slot->outs[i].layout_xform,
            slot->outs[i].elem_count,
            slot->outs[i].elem_bytes
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Async output unpack failed", rc);
            sess_clear_async_slot(sess->dev, slot);
            sess_unlock_session(sess);
            return rc;
        }
    }

    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &local_stats, sizeof(local_stats));
    }
    sess->last_error[0] = '\0';
    sess_clear_async_slot(sess->dev, slot);
    sess_unlock_session(sess);
    return LITENPU_OK;
}

int litenpu_session_cancel_async(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle)
{
    sess_async_slot_t     *slot;
    litenpu_runner_async_t req_copy;
    int crc;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_set_error(sess, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (slot->waiting) {
        sess_set_error(sess, "Async handle is being waited", LITENPU_ERR_BUSY);
        sess_unlock_session(sess);
        return LITENPU_ERR_BUSY;
    }
    if (slot->is_sync_fallback || slot->failed_cleanup || slot->poll_completed) {
        sess_set_error(sess, "Async request already completed", LITENPU_ERR_JOB_NOT_FOUND);
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (!slot->runner_req.active || slot->runner_req.fence.job_id == 0ULL) {
        sess_set_error(sess, "Async request is not submitted", LITENPU_ERR_BUSY);
        sess_unlock_session(sess);
        return LITENPU_ERR_BUSY;
    }
    crc = litenpu_sched_cancel(sess->dev, slot->runner_req.fence);
    if (crc == LITENPU_OK) {
        req_copy = slot->runner_req;
        (void)litenpu_runner_poll_async(sess->runner, &req_copy);
        slot->runner_req = req_copy;
        slot->failed_cleanup = true;
        slot->saved_rc = LITENPU_ERR_BUSY;
        slot->waiting = false;
        sess->last_error[0] = '\0';
        sess_unlock_session(sess);
        return LITENPU_OK;
    }
    if (crc == LITENPU_ERR_BUSY) {
        sess_set_error(sess, "Async request is in flight or ring-committed", crc);
    } else {
        sess_set_error(sess, "Scheduler cancel failed", crc);
    }
    sess_unlock_session(sess);
    return crc;
}

int litenpu_session_run_batch(
    litenpu_session_t          *sess,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    litenpu_async_handle_t handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
    litenpu_run_stats_t    agg;
    uint64_t               t0;
    uint64_t               t1;
    uint32_t               W;
    uint32_t               k;
    uint32_t               in_flight = 0u;
    uint32_t               head      = 0u;
    uint32_t               tail      = 0u;
    uint32_t                            run_flags;
    const litenpu_kernel_backend_ops_t *kops;
    bool                                has_kernel_batch_api;
    int                                 rc = LITENPU_OK;

    if (sess == NULL || items == NULL) {
        if (sess != NULL) {
            sess_lock_session(sess);
            sess_set_error(sess, "NULL argument in litenpu_session_run_batch", LITENPU_ERR_NULL_PTR);
            sess_unlock_session(sess);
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
        sess_lock_session(sess);
        sess_set_error(sess, "Invalid num_items or flags in litenpu_session_run_batch", LITENPU_ERR_INVALID_ARG);
        sess_unlock_session(sess);
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((flags & LITENPU_BATCH_FLAG_SPREAD) != 0u) {
        sess_lock_session(sess);
        sess_set_error(sess, "LITENPU_BATCH_FLAG_SPREAD is unsupported", LITENPU_ERR_UNSUPPORTED_OP);
        sess_unlock_session(sess);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    sess_lock_session(sess);
    {
        uint32_t ai;
        for (ai = 0u; ai < sess->async_slot_cap; ++ai) {
            const sess_async_slot_t *as = &sess->async_slots[ai];
            if (as->in_use && !as->is_sync_fallback && !as->failed_cleanup &&
                as->runner_req.active) {
                sess_set_error(sess, "Session already has an in-flight async request", LITENPU_ERR_BUSY);
                sess_unlock_session(sess);
                return LITENPU_ERR_BUSY;
            }
        }
    }
    sess_unlock_session(sess);
    run_flags = flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO;

    litenpu_drv_memzero(handles, sizeof(handles));
    litenpu_drv_memzero(&agg, sizeof(agg));
    t0 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : 0ULL;

    kops = litenpu_get_kernel_backend_ops(sess->dev->ops);
    has_kernel_batch_api = (kops != NULL &&
                            kops->submit_batch_ext != NULL &&
                            kops->wait_fence_ext != NULL);
    if (litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        if (!has_kernel_batch_api) {
            uint32_t want = num_items;
            if (want > sess->async_slot_cap) {
                want = sess->async_slot_cap;
            }
            if (want > (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS) {
                want = (uint32_t)LITENPU_SESSION_MAX_ASYNC_SLOTS;
            }
            if (want > 1u) {
                (void)litenpu_runner_ensure_arena_slots(sess->runner, want);
            }
        }
        W = litenpu_runner_num_arena_slots(sess->runner);
        if (has_kernel_batch_api) {
            W = litenpu_runner_batch_capacity(sess->runner);
        }
        if (W == 0u) {
            W = 1u;
        }
        if (W > sess->async_slot_cap) {
            W = sess->async_slot_cap;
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
        litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        uint32_t offset = 0u;
        while (offset < num_items) {
            uint32_t chunk = num_items - offset;
            sess_async_slot_t *batch_slots[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            uint32_t graph_handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            litenpu_binding_table_t bt_copies[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            const void *bt_ptrs[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            litenpu_fence_t group_fence;
            uint64_t batch_hw  = 0ULL;
            uint64_t batch_stl = 0ULL;
            uint32_t eff_tmo   = (sess->cfg.timeout_ms != 0u) ? sess->cfg.timeout_ms : sess->dev->default_timeout_ms;
            uint32_t c;
            uint32_t prepared = 0u;
            bool     use_batch_api = false;

            if (chunk > W) {
                chunk = W;
            }
            use_batch_api = (chunk > 1u) &&
                            (litenpu_runner_batch_capacity(sess->runner) > 1u);
            litenpu_drv_memzero(batch_slots, sizeof(batch_slots));
            litenpu_drv_memzero(graph_handles, sizeof(graph_handles));
            litenpu_drv_memzero(bt_copies, sizeof(bt_copies));
            litenpu_drv_memzero(&group_fence, sizeof(group_fence));

            /* Lock session while preparing slots & copying bindings; `sess_lock -> dev_lock`. */
            sess_lock_session(sess);
            if (use_batch_api) {
                litenpu_runner_batch_request_slices(sess->runner, chunk);
            }
            for (c = 0u; c < chunk; ++c) {
                const litenpu_batch_item_t *it = &items[offset + c];
                if ((it->num_in > 0u && it->inputs == NULL) ||
                    (it->num_out > 0u && it->outputs == NULL)) {
                    rc = LITENPU_ERR_NULL_PTR;
                    sess_set_error(sess, "NULL item inputs/outputs in litenpu_session_run_batch", rc);
                    break;
                }
                rc = sess_run_async_locked(
                    sess, it->inputs, it->num_in, it->outputs, it->num_out,
                    run_flags, true, use_batch_api, false, false,
                    use_batch_api ? c : 0u,
                    &handles[c], &batch_slots[c]);
                if (rc != LITENPU_OK) {
                    break;
                }
                batch_slots[c]->waiting = true;
                rc = litenpu_sched_ensure_kernel_graph(
                    sess->dev, batch_slots[c]->runner_req.prepared_graph, &graph_handles[c]);
                if (rc != LITENPU_OK) {
                    sess_set_error(sess, "litenpu_sched_ensure_kernel_graph failed", rc);
                    break;
                }
                litenpu_runner_kernel_graph_commit_prepared(
                    sess->runner, batch_slots[c]->runner_req.prepared_graph);
                bt_copies[c] = batch_slots[c]->runner_req.prepared_bindings;
                bt_ptrs[c]   = (const void *)&bt_copies[c];
                prepared    += 1u;
            }
            if (rc != LITENPU_OK) {
                if (use_batch_api) {
                    litenpu_runner_batch_request_slices(sess->runner, 0u);
                    litenpu_runner_abort_batch_all(sess->runner);
                } else {
                    litenpu_runner_abort_prepared_async(sess->runner);
                }
                for (c = 0u; c < chunk; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_unlock_session(sess);
                return rc;
            }
            sess_unlock_session(sess);

            /*
             * Kernel batch path: backend validates/maps public flags
             * (GROUP_WAIT -> NPU_BATCH_GROUP_FENCE) and returns the kernel group
             * fence; wait exactly once on that returned group fence. Without
             * GROUP_WAIT the backend still returns `group_fence` as the sole
             * batch handle because no per-submit fences are requested.
             */
            rc = kops->submit_batch_ext(
                sess->dev->bctx, graph_handles, bt_ptrs, prepared, flags, &group_fence);
            if (rc != LITENPU_OK) {
                sess_lock_session(sess);
                if (rc == LITENPU_ERR_NOT_FOUND || rc == LITENPU_ERR_INVALID_ARG) {
                    litenpu_runner_kernel_graph_invalidate_active(sess->runner);
                }
                if (use_batch_api) {
                    litenpu_runner_abort_batch_all(sess->runner);
                } else {
                    litenpu_runner_abort_prepared_async(sess->runner);
                }
                for (c = 0u; c < prepared; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_set_error(sess, "submit_batch_ext failed", rc);
                sess_unlock_session(sess);
                return rc;
            }

            rc = kops->wait_fence_ext(
                sess->dev->bctx, &group_fence, eff_tmo, &batch_hw, &batch_stl);
            if (rc != LITENPU_OK) {
                sess_lock_session(sess);
                if (use_batch_api) {
                    litenpu_runner_abort_batch_all(sess->runner);
                } else {
                    litenpu_runner_abort_prepared_async(sess->runner);
                }
                for (c = 0u; c < prepared; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_set_error(sess, "wait_fence_ext failed", rc);
                sess_unlock_session(sess);
                return rc;
            }

            agg.hw_cycles    += batch_hw;
            agg.stall_cycles += batch_stl;

            sess_lock_session(sess);
            for (c = 0u; c < prepared; ++c) {
                sess_async_slot_t *sl = batch_slots[c];
                litenpu_run_stats_t fstats;
                uint32_t oi;
                int frc;

                litenpu_drv_memzero(&fstats, sizeof(fstats));
                if (use_batch_api) {
                    frc = litenpu_runner_finish_batch_item(
                        sess->runner, sl->runner_req.slot_idx, 0ULL, 0ULL, &fstats);
                } else {
                    frc = litenpu_runner_finish_async(
                        sess->runner, &sl->runner_req, 0ULL, 0ULL, &fstats);
                }
                if (frc == LITENPU_OK) {
                    for (oi = 0u; oi < sl->num_out; ++oi) {
                        frc = sess_unpack_output_view(
                            sess, oi, &sl->outs[oi].view, sl->outs[oi].staging_host,
                            (uint64_t)sl->outs[oi].staging_bytes,
                            sl->outs[oi].view_span_bytes,
                            sl->outs[oi].is_contiguous, sl->outs[oi].needs_quant,
                            sl->outs[oi].layout_xform,
                            sl->outs[oi].elem_count, sl->outs[oi].elem_bytes);
                        if (frc != LITENPU_OK) {
                            break;
                        }
                    }
                }
                sess_clear_async_slot(sess->dev, sl);
                if (frc != LITENPU_OK && rc == LITENPU_OK) {
                    rc = frc;
                }
                if (frc == LITENPU_OK) {
                    agg.logical_ops        += fstats.logical_ops;
                    agg.padded_ops         += fstats.padded_ops;
                    agg.total_layers        = fstats.total_layers;
                    agg.hw_layers           = fstats.hw_layers;
                    agg.cpu_fallback_layers = fstats.cpu_fallback_layers;
                }
            }
            sess_unlock_session(sess);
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
                rc = litenpu_session_wait(sess, handles[head], 0u, &fstats);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto drain;
                }
                agg.hw_cycles          += fstats.hw_cycles;
                agg.stall_cycles       += fstats.stall_cycles;
                agg.logical_ops        += fstats.logical_ops;
                agg.padded_ops         += fstats.padded_ops;
                agg.total_layers        = fstats.total_layers;
                agg.hw_layers           = fstats.hw_layers;
                agg.cpu_fallback_layers = fstats.cpu_fallback_layers;
            }

            rc = sess_run_async_impl(
                sess,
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
            wrc = litenpu_session_wait(sess, handles[head], 0u, &fstats);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                agg.hw_cycles          += fstats.hw_cycles;
                agg.stall_cycles       += fstats.stall_cycles;
                agg.logical_ops        += fstats.logical_ops;
                agg.padded_ops         += fstats.padded_ops;
                agg.total_layers        = fstats.total_layers;
                agg.hw_layers           = fstats.hw_layers;
                agg.cpu_fallback_layers = fstats.cpu_fallback_layers;
            }
        }

        if (rc != LITENPU_OK) {
            sess_lock_session(sess);
            if (sess->last_error[0] == '\0') {
                sess_set_error(sess, "Batch inference failed", rc);
            }
            sess_unlock_session(sess);
            return rc;
        }
    }

    t1 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : t0;
    agg.elapsed_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
    if (agg.elapsed_us > 0ULL && agg.logical_ops > 0ULL) {
        uint64_t gops_x100 = sess_udiv64(agg.logical_ops, agg.elapsed_us * 10ULL);
        agg.gops_x100 = (gops_x100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)gops_x100;
    }
    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &agg, sizeof(agg));
    }
    sess_lock_session(sess);
    sess->last_error[0] = '\0';
    sess_unlock_session(sess);
    return LITENPU_OK;
}

/* ExecuTorch-Ready 3-Function C Delegate API (`litenpu_delegate_t`) ---------------------------- */

int sess_open_delegate_device(const char *device_uri, litenpu_device_t **dev_out)
{
    static const char *const k_hw_uris[] = {
        "npu://",
        "baremetal://"
    };
    const litenpu_platform_policy_t *policy;
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return litenpu_open_uri(device_uri, NULL, dev_out);
    }
    policy = litenpu_get_platform_policy();
    if (policy != NULL && policy->get_device_uri_env != NULL) {
        const char *env_uri = policy->get_device_uri_env();
        if (env_uri != NULL && env_uri[0] != '\0') {
            return litenpu_open_uri(env_uri, NULL, dev_out);
        }
    }
    for (i = 0u; i < (sizeof(k_hw_uris) / sizeof(k_hw_uris[0])); ++i) {
        rc = litenpu_open_uri(k_hw_uris[i], NULL, dev_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }
    if (policy != NULL && policy->allow_mock_fallback_env != NULL &&
        policy->allow_mock_fallback_env() != 0) {
        return litenpu_open_uri("mock://", NULL, dev_out);
    }
    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
}
