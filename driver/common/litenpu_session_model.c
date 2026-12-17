/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 immutable model API, model child-session lifetime accounting,
 * baremetal batch convenience API, and 3-function delegate API split from
 * `litenpu_session.c`. Zero OS/libc headers and zero direct allocation.
 */

#include "litenpu_types.h"

#include "litenpu_session_internal.h"

/* ExecuTorch Delegate `ETLT` Header Constants & Little-Endian Reader ------------------------- */

#define SESS_ETLT_MAGIC          0x544C5445u /* Little-endian "ETLT" */
#define SESS_ETLT_HEADER_BYTES   16u

static uint32_t sess_read_le32(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) |
           (((uint32_t)p[3]) << 24);
}

struct litenpu_delegate {
    litenpu_device_t  *dev;
    litenpu_model_t   *model;
    litenpu_session_t *sess;
    bool               owns_heap_struct;
    int32_t            static_slot;
};

LITENPU_STATIC_ASSERT(sizeof(struct litenpu_delegate) <= LITENPU_POOL_DELEGATE_SLOT_BYTES,
                      delegate_fits_pool_slot);

/* Model Child-Session Lifetime Accounting ------------------------------------------------------ */

void sess_model_finalize(litenpu_model_t *model)
{
    litenpu_device_t *dev;
    litenpu_pool_t *pool = NULL;
    bool owns_heap;
    int32_t slot;

    if (model == NULL) {
        return;
    }
    dev = model->dev;
    pool = (dev != NULL) ? dev->pool : NULL;
    owns_heap = model->owns_heap_struct;
    slot = model->static_slot;

    litenpu_rt_model_fini(&model->rt);

    litenpu_drv_memzero(model, sizeof(*model));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, model);
    } else if (slot >= 0) {
        litenpu_pool_release(pool, LITENPU_POOL_MODEL, slot);
    }
}

int sess_model_attach_child(litenpu_model_t *model)
{
    int rc = LITENPU_OK;
    if (model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_spin_lock(&model->child_spin);
    if (model->destroy_pending) {
        rc = LITENPU_ERR_BUSY;
    } else {
        model->active_children += 1u;
    }
    litenpu_drv_spin_unlock(&model->child_spin);
    return rc;
}

bool sess_model_detach_child(litenpu_model_t *model)
{
    bool finalize = false;
    if (model == NULL) {
        return false;
    }
    litenpu_drv_spin_lock(&model->child_spin);
    if (model->active_children > 0u) {
        model->active_children -= 1u;
    }
    if (model->active_children == 0u && model->destroy_pending) {
        model->destroy_pending = false;
        finalize = true;
    }
    litenpu_drv_spin_unlock(&model->child_spin);
    return finalize;
}

/* Public Load/Admission Diagnostic Helpers ----------------------------------------------------- */

void litenpu_load_diag_init(litenpu_load_diag_t *diag)
{
    if (diag == NULL) {
        return;
    }
    litenpu_drv_memzero(diag, sizeof(*diag));
    diag->code  = LITENPU_OK;
    diag->cause = LITENPU_LOAD_DIAG_CAUSE_NONE;
}

const char *litenpu_load_diag_cause_name(litenpu_load_diag_cause_t cause)
{
    switch (cause) {
    case LITENPU_LOAD_DIAG_CAUSE_NONE:
        return "none";
    case LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT:
        return "invalid_argument";
    case LITENPU_LOAD_DIAG_CAUSE_PACKAGE:
        return "package";
    case LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH:
        return "hw_caps_mismatch";
    case LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM:
        return "device_oom";
    case LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM:
        return "onchip_oom";
    case LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED:
        return "pool_exhausted";
    case LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL:
        return "arena_too_small";
    case LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC:
        return "host_alloc";
    case LITENPU_LOAD_DIAG_CAUSE_BACKEND:
        return "backend";
    case LITENPU_LOAD_DIAG_CAUSE_OTHER:
    default:
        return "other";
    }
}

static litenpu_load_diag_cause_t sess_pub_classify_cause(
    const litenpu_load_diag_t *diag,
    int                        rc,
    litenpu_device_t          *dev)
{
    if (rc == LITENPU_OK) {
        return LITENPU_LOAD_DIAG_CAUSE_NONE;
    }
    if ((diag->required_onchip_bytes != 0u) ||
        (diag->available_onchip_bytes != 0u)) {
        return LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM;
    }
    switch (rc) {
    case LITENPU_ERR_HW_CAPS_MISMATCH:
        return LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH;
    case LITENPU_ERR_POOL_EXHAUSTED:
        return LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
    case LITENPU_ERR_ARENA_TOO_SMALL:
        return LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL;
    case LITENPU_ERR_NO_MEM: {
        litenpu_device_info_t info;
        if (diag->required_bytes == 0ULL && diag->available_bytes == 0ULL) {
            return LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
        }
        if (diag->available_bytes != 0ULL &&
            diag->available_bytes < diag->required_bytes) {
            return LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
        }
        if (diag->available_bytes == 0ULL && diag->required_bytes != 0ULL) {
            litenpu_drv_memzero(&info, sizeof(info));
            if (dev != NULL &&
                litenpu_get_device_info(dev, &info) == LITENPU_OK &&
                info.mem_free_bytes >= diag->required_bytes) {
                return LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
            }
            return LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
        }
        return LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
    }
    case LITENPU_ERR_BAD_MAGIC:
    case LITENPU_ERR_BAD_ABI:
    case LITENPU_ERR_PKG_TRUNCATED:
    case LITENPU_ERR_CRC_MISMATCH:
    case LITENPU_ERR_BAD_PACKAGE:
    case LITENPU_ERR_BAD_PLAN:
    case LITENPU_ERR_PLAN_COUNT:
        return LITENPU_LOAD_DIAG_CAUSE_PACKAGE;
    case LITENPU_ERR_NULL_PTR:
    case LITENPU_ERR_INVALID_ARG:
    case LITENPU_ERR_ALIGNMENT:
    case LITENPU_ERR_BOUNDS:
    case LITENPU_ERR_UNSUPPORTED_OP:
    case LITENPU_ERR_UNSUPPORTED_DTYPE:
        return LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT;
    case LITENPU_ERR_HAL_DMA:
    case LITENPU_ERR_HAL_CFG:
    case LITENPU_ERR_HAL_TIMEOUT:
    case LITENPU_ERR_IO:
    case LITENPU_ERR_BACKEND:
        return LITENPU_LOAD_DIAG_CAUSE_BACKEND;
    default:
        return LITENPU_LOAD_DIAG_CAUSE_OTHER;
    }
}

static void sess_pub_diag_fill_from_internal(
    litenpu_load_diag_t    *out,
    const lp_load_diag_t   *in,
    int                     rc,
    litenpu_device_t       *dev)
{
    litenpu_load_diag_init(out);
    if (out == NULL) {
        return;
    }
    out->code = rc;
    if (in != NULL) {
        out->section_id             = in->section_id;
        out->reserved0              = in->reserved0;
        out->step_index             = in->step_index;
        out->tile_index             = in->tile_index;
        out->field_offset           = in->field_offset;
        out->expected               = in->expected;
        out->actual                 = in->actual;
        out->required_bytes         = in->required_bytes;
        out->available_bytes        = in->available_bytes;
        out->required_onchip_bytes  = in->required_onchip_bytes;
        out->available_onchip_bytes = in->available_onchip_bytes;
    }
    out->cause = sess_pub_classify_cause(out, rc, dev);
}

static void sess_pub_diag_set_error(
    litenpu_load_diag_t       *out,
    int                        rc,
    litenpu_load_diag_cause_t  cause,
    uint64_t                   required,
    uint64_t                   available)
{
    if (out == NULL) {
        return;
    }
    litenpu_load_diag_init(out);
    out->code              = rc;
    out->cause             = cause;
    out->required_bytes    = required;
    out->available_bytes   = available;
}

int litenpu_model_load_buffer(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out)
{
    return litenpu_model_load_buffer_ex(dev, pkg_blob, pkg_bytes, cfg, model_out, NULL);
}

int litenpu_model_load_buffer_ex(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out)
{
    litenpu_model_cfg_t eff_cfg;
    litenpu_rt_model_cfg_t rt_cfg;
    litenpu_model_t *m = NULL;
    litenpu_device_info_t dinfo_before;
    lp_load_diag_t internal_diag;
    bool have_dinfo = false;
    int32_t slot = -1;
    int rc;

    litenpu_load_diag_init(diag_out);
    if (dev == NULL || pkg_blob == NULL || model_out == NULL) {
        if (model_out != NULL) {
            *model_out = NULL;
        }
        sess_pub_diag_set_error(diag_out, LITENPU_ERR_NULL_PTR,
                                LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, 0ULL, 0ULL);
        return LITENPU_ERR_NULL_PTR;
    }
    *model_out = NULL;
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)0xFFFFFFFFu) {
        if (diag_out != NULL) {
            litenpu_load_diag_init(diag_out);
            diag_out->code           = LITENPU_ERR_BOUNDS;
            diag_out->cause          = LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT;
            diag_out->expected       = (uint64_t)0xFFFFFFFFu;
            diag_out->actual         = (uint64_t)pkg_bytes;
            diag_out->required_bytes = (uint64_t)pkg_bytes;
        }
        return LITENPU_ERR_BOUNDS;
    }
#endif

    litenpu_drv_memzero(&dinfo_before, sizeof(dinfo_before));
    if (litenpu_get_device_info(dev, &dinfo_before) == LITENPU_OK) {
        have_dinfo = true;
    }

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_model_cfg_init_default(&eff_cfg);
        eff_cfg.copy_pkg_blob = (dev->hooks.host_alloc != NULL);
    }

    if (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL) {
        m = (litenpu_model_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            sizeof(struct litenpu_model),
            64u
        );
        if (m == NULL) {
            sess_pub_diag_set_error(diag_out, LITENPU_ERR_NO_MEM,
                                    LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC,
                                    (uint64_t)sizeof(struct litenpu_model), 0ULL);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(m, sizeof(*m));
        m->owns_heap_struct = true;
        m->static_slot      = -1;
    } else {
        void *pool_block = NULL;
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_MODEL,
                                sizeof(struct litenpu_model), &pool_block, &slot);
        if (rc != LITENPU_OK) {
            if (diag_out != NULL) {
                uint32_t cap = 0u;
                uint32_t used = 0u;
                (void)litenpu_pool_usage(dev->pool, LITENPU_POOL_MODEL, &cap, &used);
                litenpu_load_diag_init(diag_out);
                diag_out->code     = (int32_t)rc;
                diag_out->cause    = LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
                diag_out->expected = (uint64_t)cap;
                diag_out->actual   = (uint64_t)used;
            }
            return rc;
        }
        m = (litenpu_model_t *)pool_block;
        litenpu_drv_memzero(m, sizeof(*m));
        m->owns_heap_struct = false;
        m->static_slot      = slot;
    }

    m->dev = dev;
    m->cfg = eff_cfg;
    litenpu_drv_spin_init(&m->child_spin);
    m->active_children = 0u;
    m->destroy_pending = false;
    litenpu_rt_model_cfg_init_default(&rt_cfg);
    rt_cfg.preferred_core = eff_cfg.preferred_core;
    rt_cfg.copy_pkg_blob  = eff_cfg.copy_pkg_blob;
    litenpu_drv_memzero(&internal_diag, sizeof(internal_diag));
    rc = litenpu_rt_model_init(&m->rt, dev, pkg_blob, pkg_bytes, &rt_cfg);
    if (rc != LITENPU_OK) {
        const lp_load_diag_t *rt_diag = litenpu_rt_model_get_diag(&m->rt);
        if (rt_diag != NULL) {
            internal_diag = *rt_diag;
        }
        internal_diag.code = rc;
        litenpu_model_destroy(m);
        sess_pub_diag_fill_from_internal(diag_out, &internal_diag, rc, dev);
        return rc;
    }
    /* Optional model-owned shared baked template cache (static no-host). */
    (void)litenpu_rt_model_attach_shared_templates(&m->rt);
    m->pkg_blob   = m->rt.pkg_blob;
    m->pkg_bytes  = m->rt.pkg_bytes;
    m->num_inputs = m->rt.num_inputs;
    m->num_outputs = m->rt.num_outputs;
    *model_out = m;
    if (diag_out != NULL) {
        litenpu_load_diag_init(diag_out);
        diag_out->code           = LITENPU_OK;
        diag_out->cause          = LITENPU_LOAD_DIAG_CAUSE_NONE;
        diag_out->required_bytes = m->rt.model_bo_required_bytes;
        if (have_dinfo) {
            diag_out->available_bytes = dinfo_before.mem_free_bytes;
        }
    }
    return LITENPU_OK;
}

void litenpu_model_destroy(litenpu_model_t *model)
{
    bool should_finalize = false;

    if (model == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&model->child_spin);
    if (model->active_children == 0u) {
        model->destroy_pending = false;
        should_finalize = true;
    } else {
        model->destroy_pending = true;
    }
    litenpu_drv_spin_unlock(&model->child_spin);
    if (should_finalize) {
        sess_model_finalize(model);
    }
}

litenpu_rt_model_t *litenpu_model_get_rt_model(const litenpu_model_t *model)
{
    return (model != NULL) ? (litenpu_rt_model_t *)&model->rt : NULL;
}

litenpu_device_t *litenpu_model_get_device(const litenpu_model_t *model)
{
    return (model != NULL) ? model->dev : NULL;
}

uint32_t litenpu_model_num_inputs(const litenpu_model_t *model)
{
    return (model != NULL) ? litenpu_rt_model_num_inputs(&model->rt) : 0u;
}

uint32_t litenpu_model_num_outputs(const litenpu_model_t *model)
{
    return (model != NULL) ? litenpu_rt_model_num_outputs(&model->rt) : 0u;
}

int litenpu_model_get_input_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out)
{
    if (model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_rt_model_get_input_info(&model->rt, idx, info_out);
}

int litenpu_model_get_output_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out)
{
    if (model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_rt_model_get_output_info(&model->rt, idx, info_out);
}

int litenpu_model_get_info(
    const litenpu_model_t *model,
    litenpu_model_info_t  *info_out)
{
    litenpu_rt_model_info_t rt_info;
    int rc;

    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_rt_model_get_info(&model->rt, &rt_info);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    info_out->num_layers          = rt_info.num_layers;
    info_out->required_features   = rt_info.required_features;
    info_out->total_arena_bytes   = rt_info.total_arena_bytes;
    info_out->onchip_arena_bytes  = rt_info.onchip_arena_bytes;
    info_out->num_inputs          = rt_info.num_inputs;
    info_out->num_outputs         = rt_info.num_outputs;
    return LITENPU_OK;
}

int litenpu_model_get_load_diag(
    const litenpu_model_t *model,
    litenpu_load_diag_t   *diag_out)
{
    const lp_load_diag_t *rt_diag;
    int rc;

    if (model == NULL || diag_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rt_diag = litenpu_rt_model_get_diag(&model->rt);
    rc = (rt_diag != NULL && rt_diag->code != LITENPU_OK) ? rt_diag->code : LITENPU_OK;
    sess_pub_diag_fill_from_internal(diag_out, rt_diag, rc, model->dev);
    if (rc == LITENPU_OK && diag_out->required_bytes == 0ULL) {
        diag_out->required_bytes = model->rt.model_bo_required_bytes;
    }
    return LITENPU_OK;
}

int litenpu_model_get_header(
    const litenpu_model_t *model,
    lp_pkg_v6_header_t    *hdr_out)
{
    if (model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_rt_model_get_header(&model->rt, hdr_out);
}

/* Baremetal Batch Convenience API -------------------------------------------------------------- */

static litenpu_bo_t *sess_find_bo_by_host_ptr(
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

int litenpu_bm_model_run_batch(
    litenpu_session_t   *sess,
    const void          *batch_in,
    uint32_t             batch_size,
    uint32_t             sample_in_bytes,
    void                *batch_out,
    uint32_t             sample_out_bytes,
    litenpu_run_stats_t *stats_out)
{
    litenpu_run_stats_t agg;
    litenpu_bo_t       *in_bo;
    litenpu_bo_t       *out_bo;
    uint64_t            t0;
    uint64_t            t1;
    uint32_t            b;
    int                 rc = LITENPU_OK;

    if (sess == NULL || batch_in == NULL || batch_out == NULL) {
        if (sess != NULL) {
            sess_set_error(sess, "NULL argument in litenpu_bm_model_run_batch", LITENPU_ERR_NULL_PTR);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (batch_size == 0u || sample_in_bytes == 0u || sample_out_bytes == 0u) {
        sess_set_error(sess, "Zero batch_size or sample byte size", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sess->model->num_inputs != 1u || sess->model->num_outputs != 1u) {
        sess_set_error(sess, "litenpu_bm_model_run_batch requires 1-IO model", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(&agg, sizeof(agg));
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

    in_bo  = sess_find_bo_by_host_ptr(sess->dev, batch_in, (uint64_t)batch_size * (uint64_t)sample_in_bytes);
    out_bo = sess_find_bo_by_host_ptr(sess->dev, batch_out, (uint64_t)batch_size * (uint64_t)sample_out_bytes);
    if (in_bo != NULL && out_bo != NULL) {
        rc = litenpu_runner_run_batch_bo(
            sess->runner,
            in_bo,
            sample_in_bytes,
            out_bo,
            sample_out_bytes,
            batch_size,
            0u,
            stats_out
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Batch BO inference failed", rc);
        } else {
            sess->last_error[0] = '\0';
        }
        sess_unlock_session(sess);
        return rc;
    }

    t0 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : 0ULL;

    if (litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        litenpu_runner_async_t reqs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        uint32_t               want = batch_size;
        uint32_t               nslots;
        uint32_t               W;
        if (want > (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS) {
            want = (uint32_t)LITENPU_RUNNER_MAX_ARENA_SLOTS;
        }
        if (want > 1u) {
            (void)litenpu_runner_ensure_arena_slots(sess->runner, want);
        }
        nslots = litenpu_runner_num_arena_slots(sess->runner);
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
                rc = litenpu_runner_wait_async(sess->runner, &reqs[head], &fs);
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
                sess->runner, b % W, &in_d, 1u, &out_d, 1u, 0u, &reqs[tail]);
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
            wrc = litenpu_runner_wait_async(sess->runner, &reqs[head], &fs);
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
            sess_set_error(sess, "Batch async inference failed", rc);
            sess_unlock_session(sess);
            return rc;
        }
    } else {
        for (b = 0u; b < batch_size; ++b) {
            litenpu_run_stats_t frame;
            const uint8_t *in_ptr  = (const uint8_t *)batch_in  + ((size_t)b * (size_t)sample_in_bytes);
            uint8_t       *out_ptr = (uint8_t *)batch_out + ((size_t)b * (size_t)sample_out_bytes);

            litenpu_drv_memzero(&frame, sizeof(frame));
            rc = litenpu_runner_run(
                sess->runner,
                in_ptr,
                sample_in_bytes,
                out_ptr,
                sample_out_bytes,
                &frame
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Batch inference failed in litenpu_runner_run", rc);
                sess_unlock_session(sess);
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

    t1 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : t0;
    agg.elapsed_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
    if (agg.elapsed_us > 0ULL && agg.logical_ops > 0ULL) {
        uint64_t gops_x100 = sess_udiv64(agg.logical_ops, agg.elapsed_us * 10ULL);
        agg.gops_x100 = (gops_x100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)gops_x100;
    }

    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &agg, sizeof(agg));
    }
    sess->last_error[0] = '\0';
    sess_unlock_session(sess);
    return LITENPU_OK;
}

int litenpu_delegate_init(
    const char                *device_uri,
    const void                *blob,
    size_t                     blob_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_delegate_t       **out)
{
    const void *pkg_ptr = blob;
    size_t pkg_len = blob_bytes;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_delegate_t *dlg = NULL;
    int32_t slot = -1;
    int rc;

    if (blob == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = NULL;

    /* Unwrap optional 16-byte `ETLT` ExecuTorch delegate header if present */
    if (blob_bytes >= SESS_ETLT_HEADER_BYTES) {
        const uint8_t *b = (const uint8_t *)blob;
        if (sess_read_le32(b) == SESS_ETLT_MAGIC) {
            uint32_t et_ver = sess_read_le32(b + 4u);
            uint32_t et_len = sess_read_le32(b + 8u);
            if (et_ver != 1u) {
                return LITENPU_ERR_BAD_ABI;
            }
            if ((size_t)et_len > (blob_bytes - SESS_ETLT_HEADER_BYTES)) {
                return LITENPU_ERR_PKG_TRUNCATED;
            }
            pkg_ptr = (const void *)(b + SESS_ETLT_HEADER_BYTES);
            pkg_len = (size_t)et_len;
        }
    }

    rc = sess_open_delegate_device(device_uri, &dev);
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = litenpu_model_load_buffer(dev, pkg_ptr, pkg_len, cfg, &model);
    if (rc != LITENPU_OK) {
        litenpu_close(dev);
        return rc;
    }

    rc = litenpu_session_create(model, NULL, &sess);
    if (rc != LITENPU_OK) {
        litenpu_model_destroy(model);
        litenpu_close(dev);
        return rc;
    }

    if (dev->hooks.host_alloc != NULL) {
        dlg = (litenpu_delegate_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            sizeof(struct litenpu_delegate),
            16u
        );
        if (dlg == NULL) {
            litenpu_session_destroy(sess);
            litenpu_model_destroy(model);
            litenpu_close(dev);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(dlg, sizeof(*dlg));
        dlg->owns_heap_struct = true;
        dlg->static_slot      = -1;
    } else {
        void *pool_block = NULL;
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_DELEGATE,
                                sizeof(struct litenpu_delegate), &pool_block, &slot);
        if (rc != LITENPU_OK) {
            litenpu_session_destroy(sess);
            litenpu_model_destroy(model);
            litenpu_close(dev);
            return rc;
        }
        dlg = (litenpu_delegate_t *)pool_block;
        litenpu_drv_memzero(dlg, sizeof(*dlg));
        dlg->owns_heap_struct = false;
        dlg->static_slot      = slot;
    }

    dlg->dev   = dev;
    dlg->model = model;
    dlg->sess  = sess;
    *out = dlg;
    return LITENPU_OK;
}

int litenpu_delegate_execute(
    litenpu_delegate_t          *dlg,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    if (dlg == NULL || dlg->sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_session_run(dlg->sess, inputs, num_in, outputs, num_out, stats_out);
}

void litenpu_delegate_destroy(litenpu_delegate_t *dlg)
{
    litenpu_device_t *dev;
    litenpu_pool_t *pool = NULL;
    litenpu_platform_hooks_t hooks_copy;
    bool owns_heap;
    int32_t slot;

    if (dlg == NULL) {
        return;
    }
    dev       = dlg->dev;
    pool      = (dev != NULL) ? dev->pool : NULL;
    owns_heap = dlg->owns_heap_struct;
    slot      = dlg->static_slot;
    litenpu_drv_memzero(&hooks_copy, sizeof(hooks_copy));
    if (dev != NULL) {
        hooks_copy = dev->hooks;
    }

    if (dlg->sess != NULL) {
        litenpu_session_destroy(dlg->sess);
        dlg->sess = NULL;
    }
    if (dlg->model != NULL) {
        litenpu_model_destroy(dlg->model);
        dlg->model = NULL;
    }
    if (dev != NULL) {
        litenpu_close(dev);
        dlg->dev = NULL;
    }

    litenpu_drv_memzero(dlg, sizeof(*dlg));
    if (owns_heap && hooks_copy.host_free != NULL) {
        hooks_copy.host_free(hooks_copy.user_ctx, dlg);
    } else if (slot >= 0) {
        litenpu_pool_release(pool, LITENPU_POOL_DELEGATE, slot);
    }
}

const char *litenpu_delegate_last_error(const litenpu_delegate_t *dlg)
{
    if (dlg == NULL) {
        return "NULL delegate";
    }
    return litenpu_session_last_error(dlg->sess);
}

uint32_t litenpu_delegate_num_inputs(const litenpu_delegate_t *dlg)
{
    return (dlg != NULL && dlg->model != NULL) ? litenpu_model_num_inputs(dlg->model) : 0u;
}

uint32_t litenpu_delegate_num_outputs(const litenpu_delegate_t *dlg)
{
    return (dlg != NULL && dlg->model != NULL) ? litenpu_model_num_outputs(dlg->model) : 0u;
}
