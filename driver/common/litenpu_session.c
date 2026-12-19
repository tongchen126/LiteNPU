/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 L4 Session thin compatibility shell. This file keeps only
 * explicit public entry forwarding, legacy default configuration values, and
 * handle/error adaptation; shared execution state, user-tensor staging/bound
 * IO, shape cache, async/batch slots, and error storage live in the core owner
 * modules (`litenpu_exec_core.c`, `litenpu_exec_io.c`,
 * `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`, `litenpu_exec_error.c`);
 * model/delegate APIs live in `litenpu_model.c`.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_exec_core.h"

/* Session Configuration Defaults ---------------------------------------------------------------- */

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

/* Session Lifecycle & Execution Entry Points ---------------------------------------------------- */

int litenpu_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out)
{
    return litenpu_exec_core_session_create(model, cfg, sess_out);
}

void litenpu_session_destroy(litenpu_session_t *sess)
{
    litenpu_exec_core_session_destroy(sess);
}

const char *litenpu_session_last_error(const litenpu_session_t *sess)
{
    return litenpu_exec_core_session_last_error(sess);
}

uint64_t litenpu_session_workspace_available_bytes(const litenpu_session_t *sess)
{
    return litenpu_exec_core_workspace_available_bytes(
        (sess != NULL) ? sess->core : NULL);
}

int litenpu_session_run(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    return litenpu_exec_core_run(
        (sess != NULL) ? sess->core : NULL,
        inputs, num_in, outputs, num_out, stats_out);
}

int litenpu_session_run_async(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    if (handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_exec_core_run_async(
        sess->core, inputs, num_in, outputs, num_out, handle_out);
}

int litenpu_session_poll(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle)
{
    return litenpu_exec_core_poll(
        (sess != NULL) ? sess->core : NULL, handle);
}

int litenpu_session_wait(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out)
{
    return litenpu_exec_core_wait(
        (sess != NULL) ? sess->core : NULL, handle, timeout_ms, stats_out);
}

int litenpu_session_cancel_async(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle)
{
    return litenpu_exec_core_cancel_async(
        (sess != NULL) ? sess->core : NULL, handle);
}

int litenpu_session_run_batch(
    litenpu_session_t          *sess,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    return litenpu_exec_core_run_batch(
        (sess != NULL) ? sess->core : NULL,
        items, num_items, flags, stats_out);
}
