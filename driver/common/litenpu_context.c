/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Public execution context shell entry points. Context state, single-flight
 * submission gate, bound IO validation/storage, and batch execution live in
 * the shared execution core owner modules (`litenpu_exec_core.c`,
 * `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
 * `litenpu_exec_error.c`; bound-IO storage is owned by `exec_io` and batch-item
 * storage by `exec_async`); this file keeps only explicit public handle
 * wrappers and legacy configuration defaults.
 *
 * Strictly freestanding C99: no OS/libc headers, no direct allocator calls,
 * no hidden globals beyond bounded static fallback pools, and no 64-bit `/`
 * or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_context.h"
#include "litenpu_session.h"
#include "litenpu_exec_core.h"

void litenpu_context_cfg_init_default(litenpu_context_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy    = (int)LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core     = LITENPU_CORE_ANY;
    cfg->timeout_ms         = LITENPU_CONTEXT_DEFAULT_TIMEOUT_MS;
    cfg->enable_hw_baking   = true;
    cfg->enable_shape_cache = true;
}

int litenpu_model_create_context(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out)
{
    return litenpu_exec_core_context_create_ex(model, cfg, ctx_out, NULL);
}

int litenpu_model_create_context_ex(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out,
    litenpu_load_diag_t         *diag_out)
{
    return litenpu_exec_core_context_create_ex(model, cfg, ctx_out, diag_out);
}

void litenpu_context_destroy(litenpu_context_t *ctx)
{
    litenpu_exec_core_context_destroy(ctx);
}

const char *litenpu_context_last_error(const litenpu_context_t *ctx)
{
    return litenpu_exec_core_context_last_error(ctx);
}

int litenpu_context_bind_io(
    litenpu_context_t           *ctx,
    const char                  *name,
    const litenpu_tensor_view_t *view)
{
    return litenpu_exec_core_context_bind_io(
        (ctx != NULL) ? ctx->core : NULL, name, view);
}

int litenpu_context_run(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    return litenpu_exec_core_context_run(
        (ctx != NULL) ? ctx->core : NULL,
        inputs, num_in, outputs, num_out, stats_out);
}

int litenpu_context_run_async(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    return litenpu_exec_core_context_run_async(
        (ctx != NULL) ? ctx->core : NULL,
        inputs, num_in, outputs, num_out, handle_out);
}

int litenpu_context_poll(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle)
{
    return litenpu_exec_core_context_poll(
        (ctx != NULL) ? ctx->core : NULL, handle);
}

int litenpu_context_wait(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out)
{
    return litenpu_exec_core_context_wait(
        (ctx != NULL) ? ctx->core : NULL, handle, timeout_ms, stats_out);
}

int litenpu_context_cancel(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle)
{
    return litenpu_exec_core_context_cancel(
        (ctx != NULL) ? ctx->core : NULL, handle);
}

int litenpu_context_run_batch(
    litenpu_context_t          *ctx,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    return litenpu_exec_core_context_run_batch(
        (ctx != NULL) ? ctx->core : NULL,
        items, num_items, flags, stats_out);
}

void litenpu_batch_item_ext_init_default(litenpu_batch_item_ext_t *item)
{
    if (item == NULL) {
        return;
    }
    litenpu_drv_memzero(item, sizeof(*item));
}

int litenpu_context_run_batch_ext(
    litenpu_context_t              *ctx,
    const litenpu_batch_item_ext_t *items,
    uint32_t                        num_items,
    litenpu_run_stats_t            *stats_out)
{
    return litenpu_exec_core_context_run_batch_ext(
        (ctx != NULL) ? ctx->core : NULL,
        items, num_items, stats_out);
}

int litenpu_run_parallel_group(
    const litenpu_parallel_item_t *items,
    uint32_t                       num_items,
    uint32_t                       flags,
    litenpu_run_stats_t           *stats_out)
{
    return litenpu_exec_core_run_parallel_group(
        items, num_items, flags, stats_out);
}
