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

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_model_internal.h"
#include "litenpu_exec_core.h"

LITENPU_STATIC_ASSERT(sizeof(struct litenpu_model) <= LITENPU_POOL_MODEL_SLOT_BYTES,
                      model_fits_pool_slot);
LITENPU_STATIC_ASSERT(sizeof(struct litenpu_delegate) <= LITENPU_POOL_DELEGATE_SLOT_BYTES,
                      delegate_fits_pool_slot);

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

/* Model Child-Session Lifetime Accounting ------------------------------------------------------ */

static void model_finalize(litenpu_model_t *model)
{
    litenpu_device_t *dev;
    litenpu_pool_t *pool = NULL;
    litenpu_model_t *shared_donor;
    bool owns_heap;
    int32_t slot;

    if (model == NULL) {
        return;
    }
    dev = model->dev;
    pool = (dev != NULL) ? dev->pool : NULL;
    shared_donor = model->shared_donor;
    owns_heap = model->owns_heap_struct;
    slot = model->static_slot;

    litenpu_rt_model_fini(&model->rt);
    if (shared_donor != NULL) {
        litenpu_model_release_child(shared_donor);
    }

    litenpu_drv_memzero(model, sizeof(*model));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, model);
    } else if (slot >= 0) {
        litenpu_pool_release(pool, LITENPU_POOL_MODEL, slot);
    }
}

int litenpu_model_attach_child(litenpu_model_t *model)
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

void litenpu_model_release_child(litenpu_model_t *model)
{
    bool finalize = false;
    if (model == NULL) {
        return;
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
    if (finalize) {
        model_finalize(model);
    }
}

int litenpu_model_get_cfg(
    const litenpu_model_t *model,
    litenpu_model_cfg_t   *cfg_out)
{
    if (model == NULL || cfg_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memcpy(cfg_out, &model->cfg, sizeof(*cfg_out));
    return LITENPU_OK;
}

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

/* Model Load / Admission Diagnostics (conversion owned by litenpu_exec_error.c) ---------------- */

int litenpu_model_load_buffer(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out)
{
    return litenpu_model_load_buffer_ex(dev, pkg_blob, pkg_bytes, cfg, model_out, NULL);
}

static int model_load_buffer_impl(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    const litenpu_model_t     *shared_weights_donor,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out)
{
    litenpu_model_cfg_t eff_cfg;
    litenpu_rt_model_cfg_t rt_cfg;
    litenpu_model_t *m = NULL;
    litenpu_model_t *donor_pin = NULL;
    lp_load_diag_t internal_diag;
    lp_load_diag_t diag_in;
    int32_t slot = -1;
    int rc;

    litenpu_exec_error_load_diag_convert(
        diag_out, NULL, LITENPU_OK, LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
    if (dev == NULL || pkg_blob == NULL || model_out == NULL) {
        if (model_out != NULL) {
            *model_out = NULL;
        }
        litenpu_exec_error_load_diag_convert(
            diag_out, NULL, LITENPU_ERR_NULL_PTR,
            LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, dev);
        return LITENPU_ERR_NULL_PTR;
    }
    *model_out = NULL;
    if (shared_weights_donor != NULL) {
        if (shared_weights_donor->dev != dev) {
            litenpu_exec_error_load_diag_convert(
                diag_out, NULL, LITENPU_ERR_INVALID_ARG,
                LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, dev);
            return LITENPU_ERR_INVALID_ARG;
        }
        donor_pin = (litenpu_model_t *)(uintptr_t)shared_weights_donor;
        rc = litenpu_model_attach_child(donor_pin);
        if (rc != LITENPU_OK) {
            litenpu_exec_error_load_diag_convert(
                diag_out, NULL, rc,
                LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, dev);
            return rc;
        }
    }
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)0xFFFFFFFFu) {
        if (donor_pin != NULL) {
            litenpu_model_release_child(donor_pin);
        }
        if (diag_out != NULL) {
            litenpu_drv_memzero(&diag_in, sizeof(diag_in));
            diag_in.expected       = (uint64_t)0xFFFFFFFFu;
            diag_in.actual         = (uint64_t)pkg_bytes;
            diag_in.required_bytes = (uint64_t)pkg_bytes;
            litenpu_exec_error_load_diag_convert(
                diag_out, &diag_in, LITENPU_ERR_BOUNDS,
                LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, dev);
        }
        return LITENPU_ERR_BOUNDS;
    }
#endif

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
            if (donor_pin != NULL) {
                litenpu_model_release_child(donor_pin);
            }
            litenpu_drv_memzero(&diag_in, sizeof(diag_in));
            diag_in.required_bytes = (uint64_t)sizeof(struct litenpu_model);
            diag_in.available_bytes = 0ULL;
            litenpu_exec_error_load_diag_convert(
                diag_out, &diag_in, LITENPU_ERR_NO_MEM,
                LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC, dev);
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
            if (donor_pin != NULL) {
                litenpu_model_release_child(donor_pin);
            }
            if (diag_out != NULL) {
                uint32_t cap = 0u;
                uint32_t used = 0u;
                (void)litenpu_pool_usage(dev->pool, LITENPU_POOL_MODEL, &cap, &used);
                litenpu_drv_memzero(&diag_in, sizeof(diag_in));
                diag_in.expected = (uint64_t)cap;
                diag_in.actual   = (uint64_t)used;
                litenpu_exec_error_load_diag_convert(
                    diag_out, &diag_in, (int32_t)rc,
                    LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED, dev);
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
    m->shared_donor    = NULL;
    /*
     * Cross-layer contract (see `litenpu_rt_model_cfg_t`):
     *   1. `FALLBACK_DISABLED` enables `omit_device_params_bo` on pure-HW plans
     *      (no slot[3] VRAM BO; `litenpu_runner_init()` rejects later `FORCE_CPU`
     *      override on models whose slot[3] BO was omitted).
     *   2. `donor_pin` is already attached via `litenpu_model_attach_child()`
     *      above; retain `m->shared_donor` iff `litenpu_rt_model_has_borrowed_bos`
     *      is true and release only after `litenpu_rt_model_fini()` in `model_finalize()`.
     */
    litenpu_rt_model_cfg_init_default(&rt_cfg);
    rt_cfg.preferred_core        = eff_cfg.preferred_core;
    rt_cfg.copy_pkg_blob         = eff_cfg.copy_pkg_blob;
    rt_cfg.omit_device_params_bo = (eff_cfg.fallback_policy == LITENPU_FALLBACK_DISABLED);
    rt_cfg.shared_weights_donor  = (donor_pin != NULL)
        ? &donor_pin->rt
        : NULL;
    litenpu_drv_memzero(&internal_diag, sizeof(internal_diag));
    rc = litenpu_rt_model_init(&m->rt, dev, pkg_blob, pkg_bytes, &rt_cfg);
    if (rc != LITENPU_OK) {
        const lp_load_diag_t *rt_diag = litenpu_rt_model_get_diag(&m->rt);
        if (rt_diag != NULL) {
            internal_diag = *rt_diag;
        }
        internal_diag.code = rc;
        litenpu_model_destroy(m);
        if (donor_pin != NULL) {
            litenpu_model_release_child(donor_pin);
        }
        litenpu_exec_error_load_diag_convert(
            diag_out, &internal_diag, rc,
            LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
        return rc;
    }
    if (donor_pin != NULL) {
        if (litenpu_rt_model_has_borrowed_bos(&m->rt)) {
            m->shared_donor = donor_pin;
        } else {
            litenpu_model_release_child(donor_pin);
        }
    }
    /* Optional model-owned shared baked template cache (static no-host). Failure records
     * `rt.shared_templates_state` and keeps per-runner descriptor/stream fallback usable. */
    {
        int attach_rc = litenpu_rt_model_attach_shared_templates(&m->rt);
        (void)attach_rc;
    }
    m->pkg_blob   = litenpu_rt_model_get_pkg_blob(&m->rt);
    m->pkg_bytes  = litenpu_rt_model_get_pkg_bytes(&m->rt);
    m->num_inputs = litenpu_rt_model_num_inputs(&m->rt);
    m->num_outputs = litenpu_rt_model_num_outputs(&m->rt);
    *model_out = m;
    if (diag_out != NULL) {
        litenpu_drv_memzero(&diag_in, sizeof(diag_in));
        diag_in.required_bytes  =
            litenpu_rt_model_get_model_bo_required_bytes(&m->rt);
        diag_in.available_bytes =
            litenpu_rt_model_get_load_available_bytes(&m->rt);
        litenpu_exec_error_load_diag_convert(
            diag_out, &diag_in, LITENPU_OK,
            LITENPU_LOAD_DIAG_CAUSE_NONE, dev);
    }
    return LITENPU_OK;
}

int litenpu_model_load_buffer_ex(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out)
{
    return model_load_buffer_impl(
        dev, pkg_blob, pkg_bytes, cfg, NULL, model_out, diag_out);
}

int litenpu_model_load_buffer_shared(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    const litenpu_model_t     *shared_weights_donor,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out)
{
    return model_load_buffer_impl(
        dev, pkg_blob, pkg_bytes, cfg, shared_weights_donor, model_out, diag_out);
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
        model_finalize(model);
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
    lp_load_diag_t diag_in;
    int rc;

    if (model == NULL || diag_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rt_diag = litenpu_rt_model_get_diag(&model->rt);
    rc = (rt_diag != NULL && rt_diag->code != LITENPU_OK) ? rt_diag->code : LITENPU_OK;
    if (rt_diag != NULL) {
        diag_in = *rt_diag;
    } else {
        litenpu_drv_memzero(&diag_in, sizeof(diag_in));
    }
    if (rc == LITENPU_OK && diag_in.required_bytes == 0ULL) {
        diag_in.required_bytes =
            litenpu_rt_model_get_model_bo_required_bytes(&model->rt);
    }
    litenpu_exec_error_load_diag_convert(
        diag_out, &diag_in, rc, LITENPU_LOAD_DIAG_CAUSE_NONE, model->dev);
    return LITENPU_OK;
}

/* Baremetal Batch Convenience API -------------------------------------------------------------- */

int litenpu_bm_model_run_batch(
    litenpu_session_t   *sess,
    const void          *batch_in,
    uint32_t             batch_size,
    uint32_t             sample_in_bytes,
    void                *batch_out,
    uint32_t             sample_out_bytes,
    litenpu_run_stats_t *stats_out)
{
    return litenpu_exec_core_bm_model_run_batch(
        sess, batch_in, batch_size, sample_in_bytes,
        batch_out, sample_out_bytes, stats_out);
}

/* Delegate Device Resolution (moved from litenpu_session.c) ------------------------------------ */

static int sess_open_delegate_device(const char *device_uri, litenpu_device_t **dev_out)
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
