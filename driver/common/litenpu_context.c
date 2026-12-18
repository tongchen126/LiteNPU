/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 public execution context API.
 *
 * Each `litenpu_context_t` wraps one private `litenpu_session_t` / runner that
 * shares immutable model-owned weight/constant/epilogue BOs and owns isolated
 * per-context workspace BOs. Contexts are not thread-safe; concurrent submits
 * on one context are rejected with `LITENPU_ERR_BUSY` before any device/queue
 * mutation. Distinct contexts on one model may execute concurrently.
 *
 * Strictly freestanding C99: no OS/libc headers, no direct allocator calls,
 * no hidden globals beyond bounded static fallback pools, and no 64-bit `/`
 * or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_context.h"
#include "litenpu_session.h"
#include "litenpu_session_internal.h"
#include "litenpu_runtime_diag.h"
#include "litenpu_runner.h"

/* Static Bounded Capacities & Named Constants -------------------------------------------------- */

#ifndef LITENPU_CONTEXT_MAX_STATIC_IO
#define LITENPU_CONTEXT_MAX_STATIC_IO 16u
#endif
#ifndef LITENPU_CONTEXT_BATCH_LOCAL_ITEMS
#define LITENPU_CONTEXT_BATCH_LOCAL_ITEMS 16u
#endif

#define LITENPU_CTX_ERR_CAP             256u
#define LITENPU_CTX_MAX_SHAPE_DIM       0x7FFFFFFFLL
#define LITENPU_CTX_COUNT_LIMIT         0xFFFFFFFFULL
#define LITENPU_CTX_DIM_LIMIT_4         4u
#define LITENPU_CTX_DIM_LIMIT_3         3u
#define LITENPU_CTX_PACKED_SHIFT        1u
#define LITENPU_CTX_HOST_ALLOC_ALIGN    64u
#define LITENPU_CTX_IO_ALLOC_ALIGN      16u

struct litenpu_context {
    const litenpu_model_t    *model;
    litenpu_device_t         *dev;
    litenpu_session_t        *sess;
    litenpu_context_cfg_t     cfg;
    uint32_t                  submit_busy;
    uint64_t                  busy_handle;
    uint32_t                  err_spin;
    char                      last_error[LITENPU_CTX_ERR_CAP];
    uint32_t                  num_inputs;
    uint32_t                  num_outputs;
    litenpu_tensor_view_t    *in_views;
    litenpu_tensor_view_t    *out_views;
    uint8_t                  *in_bound;
    uint8_t                  *out_bound;
    uint32_t                  in_bound_count;
    uint32_t                  out_bound_count;
    litenpu_tensor_view_t     static_in_views[LITENPU_CONTEXT_MAX_STATIC_IO];
    litenpu_tensor_view_t     static_out_views[LITENPU_CONTEXT_MAX_STATIC_IO];
    uint8_t                   static_in_bound[LITENPU_CONTEXT_MAX_STATIC_IO];
    uint8_t                   static_out_bound[LITENPU_CONTEXT_MAX_STATIC_IO];
    bool                      owns_heap_struct;
    int32_t                   static_slot; /* Pool slot when not heap allocated */
    litenpu_batch_item_t     *batch_items;
    uint32_t                  batch_items_cap;
};

LITENPU_STATIC_ASSERT(sizeof(struct litenpu_context) <= LITENPU_POOL_CONTEXT_SLOT_BYTES,
                      context_fits_pool_slot);

/* Freestanding String & Error Helpers ---------------------------------------------------------- */

static size_t ctx_strlen(const char *s)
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

static void ctx_copy_str(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;
    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src != NULL) {
        while ((i + 1u) < cap && src[i] != '\0') {
            dst[i] = src[i];
            ++i;
        }
    }
    dst[i] = '\0';
}

static void ctx_append_str(char *dst, size_t cap, const char *src)
{
    size_t pos;
    size_t i = 0u;
    if (dst == NULL || cap == 0u || src == NULL) {
        return;
    }
    pos = ctx_strlen(dst);
    while ((pos + 1u) < cap && src[i] != '\0') {
        dst[pos] = src[i];
        ++pos;
        ++i;
    }
    dst[pos] = '\0';
}

static void ctx_append_i32(char *dst, size_t cap, int32_t val)
{
    char tmp[16];
    uint32_t u;
    size_t n = 0u;
    size_t pos;

    if (dst == NULL || cap == 0u) {
        return;
    }
    pos = ctx_strlen(dst);
    if (val < 0) {
        if ((pos + 1u) < cap) {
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

    while (n > 0u && (pos + 1u) < cap) {
        dst[pos++] = tmp[--n];
    }
    dst[pos] = '\0';
}

static void ctx_set_error(litenpu_context_t *ctx, const char *msg, int32_t rc)
{
    if (ctx == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&ctx->err_spin);
    ctx_copy_str(ctx->last_error, sizeof(ctx->last_error), msg);
    if (rc != LITENPU_OK) {
        ctx_append_str(ctx->last_error, sizeof(ctx->last_error), " (rc=");
        ctx_append_i32(ctx->last_error, sizeof(ctx->last_error), rc);
        ctx_append_str(ctx->last_error, sizeof(ctx->last_error), ")");
    }
    litenpu_drv_spin_unlock(&ctx->err_spin);
}

static void ctx_clear_error(litenpu_context_t *ctx)
{
    if (ctx == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&ctx->err_spin);
    ctx->last_error[0] = '\0';
    litenpu_drv_spin_unlock(&ctx->err_spin);
}

static void ctx_error_from_session(
    litenpu_context_t *ctx,
    const char        *fallback_msg,
    int32_t            rc)
{
    const char *se;
    if (ctx == NULL) {
        return;
    }
    se = (ctx->sess != NULL) ? litenpu_session_last_error(ctx->sess) : NULL;
    litenpu_drv_spin_lock(&ctx->err_spin);
    if (se != NULL && se[0] != '\0') {
        ctx_copy_str(ctx->last_error, sizeof(ctx->last_error), se);
    } else {
        ctx_copy_str(ctx->last_error, sizeof(ctx->last_error), fallback_msg);
        if (rc != LITENPU_OK) {
            ctx_append_str(ctx->last_error, sizeof(ctx->last_error), " (rc=");
            ctx_append_i32(ctx->last_error, sizeof(ctx->last_error), rc);
            ctx_append_str(ctx->last_error, sizeof(ctx->last_error), ")");
        }
    }
    litenpu_drv_spin_unlock(&ctx->err_spin);
}

/* Atomic Context Submission Gate --------------------------------------------------------------- */

static bool ctx_try_begin(litenpu_context_t *ctx)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    uint32_t expected = 0u;
    return __atomic_compare_exchange_n(
        &ctx->submit_busy, &expected, 1u, false,
        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#else
    if (ctx->submit_busy != 0u) {
        return false;
    }
    ctx->submit_busy = 1u;
    return true;
#endif
}

static void ctx_clear_busy_flag(litenpu_context_t *ctx)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(&ctx->submit_busy, 0u, __ATOMIC_RELEASE);
#else
    ctx->submit_busy = 0u;
#endif
}

static void ctx_end(litenpu_context_t *ctx)
{
    ctx->busy_handle = 0ULL;
    ctx_clear_busy_flag(ctx);
}

static void ctx_release_if_handle(litenpu_context_t *ctx, uint64_t handle_id)
{
    if (ctx != NULL && handle_id != 0ULL && ctx->busy_handle == handle_id) {
        ctx_end(ctx);
    }
}

/* Pool & Host Allocator Storage Helpers -------------------------------------------------------- */

static void ctx_free_io_storage(litenpu_context_t *ctx)
{
    litenpu_device_t *dev;
    if (ctx == NULL) {
        return;
    }
    dev = ctx->dev;
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (ctx->in_views != NULL && ctx->in_views != ctx->static_in_views) {
            dev->hooks.host_free(dev->hooks.user_ctx, ctx->in_views);
        }
        if (ctx->out_views != NULL && ctx->out_views != ctx->static_out_views) {
            dev->hooks.host_free(dev->hooks.user_ctx, ctx->out_views);
        }
        if (ctx->in_bound != NULL && ctx->in_bound != ctx->static_in_bound) {
            dev->hooks.host_free(dev->hooks.user_ctx, ctx->in_bound);
        }
        if (ctx->out_bound != NULL && ctx->out_bound != ctx->static_out_bound) {
            dev->hooks.host_free(dev->hooks.user_ctx, ctx->out_bound);
        }
    }
    ctx->in_views  = NULL;
    ctx->out_views = NULL;
    ctx->in_bound  = NULL;
    ctx->out_bound = NULL;
}

static void ctx_release_struct(litenpu_context_t *ctx)
{
    litenpu_device_t *dev;
    litenpu_pool_t *pool = NULL;
    bool owns_heap;
    int32_t slot;

    if (ctx == NULL) {
        return;
    }
    dev = ctx->dev;
    pool = (dev != NULL) ? dev->pool : NULL;
    owns_heap = ctx->owns_heap_struct;
    slot = ctx->static_slot;
    if (ctx->batch_items != NULL && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ctx->batch_items);
    }
    ctx->batch_items = NULL;
    ctx->batch_items_cap = 0u;
    litenpu_drv_memzero(ctx, sizeof(*ctx));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ctx);
    } else if (slot >= 0) {
        litenpu_pool_release(pool, LITENPU_POOL_CONTEXT, slot);
    }
}

static int ctx_alloc_io_storage(litenpu_context_t *ctx)
{
    litenpu_device_t *dev = ctx->dev;
    uint32_t max_io;

    ctx->in_views      = ctx->static_in_views;
    ctx->out_views     = ctx->static_out_views;
    ctx->in_bound      = ctx->static_in_bound;
    ctx->out_bound     = ctx->static_out_bound;
    ctx->in_bound_count  = 0u;
    ctx->out_bound_count = 0u;
    litenpu_drv_memzero(ctx->static_in_views, sizeof(ctx->static_in_views));
    litenpu_drv_memzero(ctx->static_out_views, sizeof(ctx->static_out_views));
    litenpu_drv_memzero(ctx->static_in_bound, sizeof(ctx->static_in_bound));
    litenpu_drv_memzero(ctx->static_out_bound, sizeof(ctx->static_out_bound));

    max_io = (ctx->num_inputs > ctx->num_outputs) ? ctx->num_inputs : ctx->num_outputs;
    if (max_io > (uint32_t)LITENPU_CONTEXT_MAX_STATIC_IO) {
        if (dev == NULL || dev->hooks.host_alloc == NULL || dev->hooks.host_free == NULL) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        if (ctx->num_inputs > (uint32_t)LITENPU_CONTEXT_MAX_STATIC_IO) {
            ctx->in_views = (litenpu_tensor_view_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)ctx->num_inputs * sizeof(litenpu_tensor_view_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            ctx->in_bound = (uint8_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)ctx->num_inputs * sizeof(uint8_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            if (ctx->in_views == NULL || ctx->in_bound == NULL) {
                ctx_free_io_storage(ctx);
                return LITENPU_ERR_NO_MEM;
            }
            litenpu_drv_memzero(ctx->in_views,
                                (size_t)ctx->num_inputs * sizeof(litenpu_tensor_view_t));
            litenpu_drv_memzero(ctx->in_bound,
                                (size_t)ctx->num_inputs * sizeof(uint8_t));
        }
        if (ctx->num_outputs > (uint32_t)LITENPU_CONTEXT_MAX_STATIC_IO) {
            ctx->out_views = (litenpu_tensor_view_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)ctx->num_outputs * sizeof(litenpu_tensor_view_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            ctx->out_bound = (uint8_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx,
                (size_t)ctx->num_outputs * sizeof(uint8_t),
                (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
            if (ctx->out_views == NULL || ctx->out_bound == NULL) {
                ctx_free_io_storage(ctx);
                return LITENPU_ERR_NO_MEM;
            }
            litenpu_drv_memzero(ctx->out_views,
                                (size_t)ctx->num_outputs * sizeof(litenpu_tensor_view_t));
            litenpu_drv_memzero(ctx->out_bound,
                                (size_t)ctx->num_outputs * sizeof(uint8_t));
        }
    }
    return LITENPU_OK;
}

/* Static View Validation Helpers --------------------------------------------------------------- */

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

/* Bound/Explicit View Resolution --------------------------------------------------------------- */

static int ctx_resolve_inputs(
    litenpu_context_t            *ctx,
    const litenpu_tensor_view_t  *inputs,
    uint32_t                      num_in,
    const litenpu_tensor_view_t **views_out,
    uint32_t                     *num_out)
{
    if (inputs == NULL && num_in == 0u) {
        if (ctx->in_bound_count != ctx->num_inputs) {
            ctx_set_error(ctx, "Bound input views are incomplete", LITENPU_ERR_INVALID_ARG);
            return LITENPU_ERR_INVALID_ARG;
        }
        *views_out = ctx->in_views;
        *num_out   = ctx->num_inputs;
        return LITENPU_OK;
    }
    if (inputs == NULL) {
        ctx_set_error(ctx, "NULL inputs array", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_in != ctx->num_inputs) {
        ctx_set_error(ctx, "Input tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    *views_out = inputs;
    *num_out   = num_in;
    return LITENPU_OK;
}

static int ctx_resolve_outputs(
    litenpu_context_t      *ctx,
    litenpu_tensor_view_t  *outputs,
    uint32_t                num_out,
    litenpu_tensor_view_t **views_out,
    uint32_t               *out_num)
{
    if (outputs == NULL && num_out == 0u) {
        if (ctx->out_bound_count != ctx->num_outputs) {
            ctx_set_error(ctx, "Bound output views are incomplete", LITENPU_ERR_INVALID_ARG);
            return LITENPU_ERR_INVALID_ARG;
        }
        *views_out = ctx->out_views;
        *out_num   = ctx->num_outputs;
        return LITENPU_OK;
    }
    if (outputs == NULL) {
        ctx_set_error(ctx, "NULL outputs array", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_out != ctx->num_outputs) {
        ctx_set_error(ctx, "Output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    *views_out = outputs;
    *out_num   = num_out;
    return LITENPU_OK;
}

/* Public Load/Admission Diagnostic Helpers ----------------------------------------------------- */

static uint32_t ctx_clamp_u32(uint64_t v)
{
    return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
}

static void ctx_pub_set_error(
    litenpu_load_diag_t       *diag,
    int                        rc,
    litenpu_load_diag_cause_t  cause,
    uint64_t                   required,
    uint64_t                   available)
{
    if (diag == NULL) {
        return;
    }
    litenpu_load_diag_init(diag);
    diag->code            = rc;
    diag->cause           = cause;
    diag->required_bytes  = required;
    diag->available_bytes = available;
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
    uint32_t i;

    if (rt == NULL || required_out == NULL) {
        return false;
    }
    for (i = 0u; i < rt->slot_count; ++i) {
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

/*
 * Mirror workspace admission's per-core ONCHIP reservation request without
 * mutating model/workspace state. This reproduces `litenpu_rt_workspace_init`:
 * the plan-declared requirement and aligned ONCHIP slot span are reconciled,
 * with the first non-empty ONCHIP slot expanded when it must cover the full
 * declared reservation.
 */
static bool ctx_ws_onchip_required_bytes(
    const litenpu_rt_model_t *rt,
    uint64_t                 *required_out)
{
    uint64_t want;
    uint64_t slot_total = 0ULL;
    uint32_t i;
    bool have_slot = false;

    if (rt == NULL || required_out == NULL) {
        return false;
    }
    want = rt->onchip_required_bytes;
    for (i = 0u; i < rt->slot_count; ++i) {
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
            for (i = 0u; i < rt->slot_count; ++i) {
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
    const lp_hw_geometry_t *model_geom;
    lp_hw_geometry_t        geom;
    uint64_t                avail_features;

    if (rt == NULL || caps == NULL) {
        return false;
    }
    if (litenpu_v6_geometry_from_caps(caps, &geom) != LITENPU_OK) {
        return false;
    }
    model_geom = &rt->loaded.header.hw_geometry;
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
    if (((uint64_t)rt->loaded.header.required_features & ~avail_features) != 0ULL) {
        return false;
    }
    return true;
}

/*
 * Reconstruct the per-core ONCHIP availability that workspace core selection
 * observed (explicit core is a hard binding; CORE_ANY scans compatible cores
 * from the model preference/chosen core and reports the maximum available).
 * Workspace rollback restores reservations before this diagnostic runs, so
 * `litenpu_onchip_avail_bytes()` reflects the pre-attempt remaining capacity.
 */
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
        uint32_t start = (rt->preferred_core != LITENPU_CORE_ANY)
                             ? rt->preferred_core
                             : rt->core_id;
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

/* Workspace scratch is checked before core/on-chip selection. */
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

static litenpu_load_diag_cause_t ctx_pub_rc_cause(int rc)
{
    switch (rc) {
    case LITENPU_OK:
        return LITENPU_LOAD_DIAG_CAUSE_NONE;
    case LITENPU_ERR_HW_CAPS_MISMATCH:
        return LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH;
    case LITENPU_ERR_POOL_EXHAUSTED:
        return LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
    case LITENPU_ERR_ARENA_TOO_SMALL:
        return LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL;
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
    case LITENPU_ERR_NO_MEM:
        return LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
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

static void ctx_pub_fill_session_failure_diag(
    litenpu_load_diag_t          *out,
    const litenpu_model_t        *model,
    litenpu_device_t             *dev,
    const litenpu_context_cfg_t  *eff_cfg,
    int                           rc,
    const litenpu_device_info_t  *dinfo_before,
    bool                          have_dinfo)
{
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

    litenpu_load_diag_init(out);
    if (out == NULL) {
        return;
    }
    out->code = rc;
    if (rc == LITENPU_OK) {
        out->cause = LITENPU_LOAD_DIAG_CAUSE_NONE;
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
            want_core = (rt->preferred_core != LITENPU_CORE_ANY)
                            ? rt->preferred_core
                            : rt->core_id;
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
            out->cause = LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
            out->required_bytes = ws_req;
            out->available_bytes = total_before;
            return;
        }
        if (ws_req_ok && have_dinfo && ws_req > free_before) {
            out->cause = LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
            out->required_bytes = ws_req;
            out->available_bytes = free_before;
            return;
        }
        out->cause = LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
        out->required_bytes = (scratch_need != 0ULL) ? scratch_need : ws_req;
        out->available_bytes = 0ULL;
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
            out->cause = LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM;
            out->section_id = (uint16_t)LP_SECTION_ID_EXEC_PLAN;
            out->expected = onchip_req;
            out->actual = onchip_avail;
            out->required_bytes = onchip_req;
            out->available_bytes = onchip_avail;
            out->required_onchip_bytes = ctx_clamp_u32(onchip_req);
            out->available_onchip_bytes = ctx_clamp_u32(onchip_avail);
            return;
        }
        out->cause = LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL;
        out->required_bytes = scratch_need;
        if (have_scratch_fail) {
            out->available_bytes = scratch_avail;
        } else if (have_static_scratch) {
            out->available_bytes = static_scratch_avail;
        }
        return;
    }

    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        out->cause = LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
        out->section_id = (uint16_t)LP_SECTION_ID_BUFFERS;
        out->required_bytes = ws_req;
        if (rt != NULL && ws_req_ok && have_dinfo) {
            uint32_t free_slots = ctx_count_free_bo_slots(dev);
            uint64_t partial_free = free_before;
            bool starved = false;
            for (i = 0u; i < rt->slot_count; ++i) {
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
            out->available_bytes = starved ? partial_free : free_before;
        } else {
            out->available_bytes = free_before;
        }
        return;
    }

    if (rc == LITENPU_ERR_HW_CAPS_MISMATCH) {
        out->cause = LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH;
        if (rt != NULL && have_caps && have_dinfo) {
            uint64_t avail_features =
                (uint64_t)(caps.feature_mask & dinfo_before->feature_mask);
            uint64_t req_features =
                (uint64_t)rt->loaded.header.required_features;
            if ((req_features & ~avail_features) != 0ULL) {
                out->expected = req_features;
                out->actual = avail_features;
            } else {
                lp_hw_geometry_t geom;
                litenpu_drv_memzero(&geom, sizeof(geom));
                if (litenpu_v6_geometry_from_caps(&caps, &geom) == LITENPU_OK) {
                    out->expected = rt->loaded.header.hw_geometry.hash;
                    out->actual = geom.hash;
                }
            }
        }
        return;
    }

    out->cause = ctx_pub_rc_cause(rc);
}

/* Public Configuration & Context Lifecycle ----------------------------------------------------- */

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
    return litenpu_model_create_context_ex(model, cfg, ctx_out, NULL);
}

int litenpu_model_create_context_ex(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out,
    litenpu_load_diag_t         *diag_out)
{
    litenpu_context_cfg_t eff_cfg;
    litenpu_session_cfg_t scfg;
    litenpu_context_t *ctx = NULL;
    litenpu_device_t *dev;
    litenpu_runtime_diag_t cfg_diag;
    litenpu_rt_model_t *rt;
    uint64_t ws_req = 0ULL;
    bool ws_req_ok = false;
    int32_t slot = -1;
    int rc;

    litenpu_load_diag_init(diag_out);
    if (model == NULL || ctx_out == NULL) {
        if (ctx_out != NULL) {
            *ctx_out = NULL;
        }
        ctx_pub_set_error(diag_out, LITENPU_ERR_NULL_PTR,
                          LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, 0ULL, 0ULL);
        return LITENPU_ERR_NULL_PTR;
    }
    *ctx_out = NULL;
    dev = litenpu_model_get_device(model);
    if (dev == NULL) {
        ctx_pub_set_error(diag_out, LITENPU_ERR_INVALID_ARG,
                          LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT, 0ULL, 0ULL);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_context_cfg_init_default(&eff_cfg);
    }

    /* Reject reserved/unsupported configuration and invalid enums/cores early
     * with deterministic diagnostics before allocating context or workspace BOs. */
    rc = litenpu_runtime_validate_context_cfg(
        &eff_cfg, litenpu_get_num_cores(dev), &cfg_diag);
    if (rc != LITENPU_OK) {
        if (diag_out != NULL) {
            litenpu_load_diag_init(diag_out);
            diag_out->code = rc;
            diag_out->cause = ctx_pub_rc_cause(rc);
            diag_out->expected = (uint64_t)cfg_diag.detail0;
            diag_out->actual = (uint64_t)cfg_diag.detail1;
        }
        return rc;
    }

    if (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL) {
        ctx = (litenpu_context_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx, sizeof(struct litenpu_context),
            (size_t)LITENPU_CTX_HOST_ALLOC_ALIGN);
        if (ctx == NULL) {
            ctx_pub_set_error(diag_out, LITENPU_ERR_NO_MEM,
                              LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC,
                              (uint64_t)sizeof(struct litenpu_context), 0ULL);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(ctx, sizeof(*ctx));
        ctx->owns_heap_struct = true;
        ctx->static_slot = -1;
    } else {
        void *pool_block = NULL;
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_CONTEXT,
                                sizeof(struct litenpu_context), &pool_block, &slot);
        if (rc != LITENPU_OK) {
            if (diag_out != NULL) {
                uint32_t cap = 0u;
                uint32_t used = 0u;
                (void)litenpu_pool_usage(dev->pool, LITENPU_POOL_CONTEXT, &cap, &used);
                litenpu_load_diag_init(diag_out);
                diag_out->code = (int32_t)rc;
                diag_out->cause = LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
                diag_out->expected = (uint64_t)cap;
                diag_out->actual = (uint64_t)used;
            }
            return rc;
        }
        ctx = (litenpu_context_t *)pool_block;
        litenpu_drv_memzero(ctx, sizeof(*ctx));
        ctx->owns_heap_struct = false;
        ctx->static_slot = slot;
    }

    ctx->model = model;
    ctx->dev   = dev;
    ctx->cfg   = eff_cfg;
    litenpu_drv_spin_init(&ctx->err_spin);
    ctx->submit_busy = 0u;
    ctx->busy_handle = 0ULL;
    ctx->last_error[0] = '\0';
    ctx->num_inputs  = litenpu_model_num_inputs(model);
    ctx->num_outputs = litenpu_model_num_outputs(model);

    rc = ctx_alloc_io_storage(ctx);
    if (rc != LITENPU_OK) {
        ctx_release_struct(ctx);
        ctx_pub_set_error(diag_out, rc, ctx_pub_rc_cause(rc), 0ULL, 0ULL);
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

    rc = litenpu_session_create(model, &scfg, &ctx->sess);
    if (rc != LITENPU_OK) {
        ctx_free_io_storage(ctx);
        ctx_release_struct(ctx);
        ctx_pub_fill_session_failure_diag(
            diag_out, model, dev, &eff_cfg, rc, NULL, false);
        return rc;
    }

    *ctx_out = ctx;
    if (diag_out != NULL) {
        litenpu_load_diag_init(diag_out);
        diag_out->code  = LITENPU_OK;
        diag_out->cause = LITENPU_LOAD_DIAG_CAUSE_NONE;
        if (ws_req_ok) {
            diag_out->required_bytes = ws_req;
        }
        if (ctx->sess != NULL) {
            diag_out->available_bytes =
                litenpu_session_workspace_available_bytes(ctx->sess);
        }
    }
    return LITENPU_OK;
}

void litenpu_context_destroy(litenpu_context_t *ctx)
{
    if (ctx == NULL) {
        return;
    }
    if (ctx->sess != NULL) {
        litenpu_session_destroy(ctx->sess);
        ctx->sess = NULL;
    }
    ctx_free_io_storage(ctx);
    ctx_release_struct(ctx);
}

const char *litenpu_context_last_error(const litenpu_context_t *ctx)
{
    if (ctx == NULL) {
        return "NULL context";
    }
    return ctx->last_error;
}

/* Named IO Binding & Static Shape/Type Validation ---------------------------------------------- */

int litenpu_context_bind_io(
    litenpu_context_t           *ctx,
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

    if (ctx == NULL || name == NULL || view == NULL) {
        if (ctx != NULL) {
            ctx_set_error(ctx, "NULL argument in litenpu_context_bind_io", LITENPU_ERR_NULL_PTR);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (name[0] == '\0') {
        ctx_set_error(ctx, "Empty IO binding name", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(&in_info, sizeof(in_info));
    litenpu_drv_memzero(&out_info, sizeof(out_info));

    for (i = 0u; i < ctx->num_inputs; ++i) {
        litenpu_io_info_t probe;
        litenpu_drv_memzero(&probe, sizeof(probe));
        rc = litenpu_model_get_input_info(ctx->model, i, &probe);
        if (rc != LITENPU_OK) {
            ctx_set_error(ctx, "Failed to query model input info", rc);
            return rc;
        }
        if (ctx_io_name_eq(probe.name, name)) {
            in_idx = (int32_t)i;
            in_info = probe;
            break;
        }
    }
    for (i = 0u; i < ctx->num_outputs; ++i) {
        litenpu_io_info_t probe;
        litenpu_drv_memzero(&probe, sizeof(probe));
        rc = litenpu_model_get_output_info(ctx->model, i, &probe);
        if (rc != LITENPU_OK) {
            ctx_set_error(ctx, "Failed to query model output info", rc);
            return rc;
        }
        if (ctx_io_name_eq(probe.name, name)) {
            out_idx = (int32_t)i;
            out_info = probe;
            break;
        }
    }
    if (in_idx < 0 && out_idx < 0) {
        ctx_set_error(ctx, "Unknown model IO binding name", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_idx >= 0) {
        rc = litenpu_session_validate_io_view(&in_info, view, &err_msg);
        if (rc != LITENPU_OK) {
            ctx_set_error(ctx, err_msg != NULL ? err_msg : "Invalid input binding view", rc);
            return rc;
        }
    }
    if (out_idx >= 0) {
        rc = litenpu_session_validate_io_view(&out_info, view, &err_msg);
        if (rc != LITENPU_OK) {
            ctx_set_error(ctx, err_msg != NULL ? err_msg : "Invalid output binding view", rc);
            return rc;
        }
    }
    if (in_idx >= 0) {
        uint32_t idx = (uint32_t)in_idx;
        ctx->in_views[idx] = *view;
        if (ctx->in_bound[idx] == 0u) {
            ctx->in_bound[idx] = 1u;
            ctx->in_bound_count += 1u;
        }
    }
    if (out_idx >= 0) {
        uint32_t idx = (uint32_t)out_idx;
        ctx->out_views[idx] = *view;
        if (ctx->out_bound[idx] == 0u) {
            ctx->out_bound[idx] = 1u;
            ctx->out_bound_count += 1u;
        }
    }
    ctx_clear_error(ctx);
    return LITENPU_OK;
}

/* Synchronous, Async, Batch Context Execution -------------------------------------------------- */

int litenpu_context_run(
    litenpu_context_t           *ctx,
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

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ctx_try_begin(ctx)) {
        ctx_set_error(ctx, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    ctx->busy_handle = 0ULL;
    rc = ctx_resolve_inputs(ctx, inputs, num_in, &eff_in, &eff_num_in);
    if (rc != LITENPU_OK) {
        ctx_end(ctx);
        return rc;
    }
    rc = ctx_resolve_outputs(ctx, outputs, num_out, &eff_out, &eff_num_out);
    if (rc != LITENPU_OK) {
        ctx_end(ctx);
        return rc;
    }
    rc = litenpu_session_run(
        ctx->sess, eff_in, eff_num_in, eff_out, eff_num_out, stats_out);
    if (rc == LITENPU_OK) {
        ctx_clear_error(ctx);
    } else {
        ctx_error_from_session(ctx, "Context run failed", rc);
    }
    ctx_end(ctx);
    return rc;
}

int litenpu_context_run_async(
    litenpu_context_t           *ctx,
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

    if (ctx == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    litenpu_drv_memzero(&handle, sizeof(handle));
    if (!ctx_try_begin(ctx)) {
        ctx_set_error(ctx, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    ctx->busy_handle = 0ULL;
    rc = ctx_resolve_inputs(ctx, inputs, num_in, &eff_in, &eff_num_in);
    if (rc != LITENPU_OK) {
        ctx_end(ctx);
        return rc;
    }
    rc = ctx_resolve_outputs(ctx, outputs, num_out, &eff_out, &eff_num_out);
    if (rc != LITENPU_OK) {
        ctx_end(ctx);
        return rc;
    }
    rc = sess_run_async_single_flight(
        ctx->sess, eff_in, eff_num_in, eff_out, eff_num_out, &handle);
    if (rc != LITENPU_OK) {
        ctx_error_from_session(ctx, "Context async submit failed", rc);
        ctx_end(ctx);
        return rc;
    }
    *handle_out = handle;
    ctx->busy_handle = handle.handle_id;
    ctx_clear_error(ctx);
    return LITENPU_OK;
}

int litenpu_context_poll(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle)
{
    int rc;

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_session_poll(ctx->sess, handle);
    if (rc == LITENPU_POLL_PENDING) {
        return LITENPU_POLL_PENDING;
    }
    if (rc == LITENPU_POLL_DONE) {
        ctx_clear_error(ctx);
    } else {
        ctx_error_from_session(ctx, "Context poll failed", rc);
    }
    if (rc != LITENPU_POLL_PENDING) {
        ctx_release_if_handle(ctx, handle.handle_id);
    }
    return rc;
}

int litenpu_context_wait(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out)
{
    int rc;

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_session_wait(ctx->sess, handle, timeout_ms, stats_out);
    if (rc == LITENPU_ERR_HAL_TIMEOUT) {
        ctx_error_from_session(ctx, "Context wait timed out", rc);
        return rc;
    }
    if (rc == LITENPU_OK) {
        ctx_clear_error(ctx);
    } else {
        ctx_error_from_session(ctx, "Context wait failed", rc);
    }
    ctx_release_if_handle(ctx, handle.handle_id);
    return rc;
}

int litenpu_context_cancel(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle)
{
    int rc;

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_session_cancel_async(ctx->sess, handle);
    if (rc == LITENPU_OK) {
        ctx_clear_error(ctx);
        ctx_release_if_handle(ctx, handle.handle_id);
    } else {
        ctx_error_from_session(ctx, "Context cancel failed", rc);
    }
    return rc;
}

static int ctx_validate_batch_flags(litenpu_context_t *ctx, uint32_t flags)
{
    litenpu_runtime_diag_t diag;
    uint32_t accepted_flags = 0u;
    int rc;

    rc = litenpu_runtime_validate_batch_flags(flags, &accepted_flags, &diag);
    if (rc != LITENPU_OK) {
        ctx_set_error(ctx, diag.message[0] != '\0' ? diag.message
                                                   : "Invalid batch flags", rc);
    }
    return rc;
}

static int ctx_resolve_batch_item(
    litenpu_context_t          *ctx,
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
    rc = ctx_resolve_inputs(ctx, item->inputs, item->num_in, &eff_in, &eff_num_in);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = ctx_resolve_outputs(ctx, item->outputs, item->num_out, &eff_out, &eff_num_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    resolved->inputs  = eff_in;
    resolved->num_in  = eff_num_in;
    resolved->outputs = eff_out;
    resolved->num_out = eff_num_out;
    return LITENPU_OK;
}

int litenpu_context_run_batch(
    litenpu_context_t          *ctx,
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

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!ctx_try_begin(ctx)) {
        ctx_set_error(ctx, "Context already has an in-flight or concurrent request", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }
    ctx->busy_handle = 0ULL;

    if (items == NULL && num_items == 0u) {
        litenpu_batch_item_t bound_item;
        litenpu_drv_memzero(&bound_item, sizeof(bound_item));
        rc = ctx_resolve_batch_item(ctx, &bound_item, &bound_item);
        if (rc == LITENPU_OK) {
            rc = ctx_validate_batch_flags(ctx, flags);
            if (rc != LITENPU_OK) {
                pre_session_error = true;
            }
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_session_run_batch(ctx->sess, &bound_item, 1u, flags, stats_out);
        }
    } else if (items == NULL) {
        ctx_set_error(ctx, "NULL items array in litenpu_context_run_batch", LITENPU_ERR_NULL_PTR);
        ctx_end(ctx);
        return LITENPU_ERR_NULL_PTR;
    } else if (num_items == 0u) {
        ctx_set_error(ctx, "num_items must be > 0", LITENPU_ERR_INVALID_ARG);
        ctx_end(ctx);
        return LITENPU_ERR_INVALID_ARG;
    } else {
        if (num_items > (uint32_t)LITENPU_CONTEXT_BATCH_LOCAL_ITEMS) {
            uint64_t batch_bytes = 0ULL;
            if (!ctx_mul_u64_safe((uint64_t)num_items,
                                  (uint64_t)sizeof(litenpu_batch_item_t),
                                  &batch_bytes) ||
                batch_bytes > (uint64_t)(~(size_t)0u)) {
                ctx_set_error(ctx, "Batch item array size overflow", LITENPU_ERR_BOUNDS);
                ctx_end(ctx);
                return LITENPU_ERR_BOUNDS;
            }
            if (ctx->dev == NULL || ctx->dev->hooks.host_alloc == NULL ||
                ctx->dev->hooks.host_free == NULL) {
                ctx_set_error(ctx, "Batch items exceed static capacity without host_alloc",
                              LITENPU_ERR_POOL_EXHAUSTED);
                ctx_end(ctx);
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            if (ctx->batch_items == NULL || ctx->batch_items_cap < num_items) {
                litenpu_batch_item_t *new_items =
                    (litenpu_batch_item_t *)ctx->dev->hooks.host_alloc(
                        ctx->dev->hooks.user_ctx,
                        (size_t)batch_bytes,
                        (size_t)LITENPU_CTX_IO_ALLOC_ALIGN);
                if (new_items == NULL) {
                    ctx_set_error(ctx, "Failed to allocate resolved batch items",
                                  LITENPU_ERR_NO_MEM);
                    ctx_end(ctx);
                    return LITENPU_ERR_NO_MEM;
                }
                if (ctx->batch_items != NULL) {
                    ctx->dev->hooks.host_free(ctx->dev->hooks.user_ctx, ctx->batch_items);
                }
                ctx->batch_items     = new_items;
                ctx->batch_items_cap = num_items;
            }
            resolved = ctx->batch_items;
        }
        for (i = 0u; i < num_items; ++i) {
            litenpu_drv_memzero(&resolved[i], sizeof(resolved[i]));
            rc = ctx_resolve_batch_item(ctx, &items[i], &resolved[i]);
            if (rc != LITENPU_OK) {
                break;
            }
        }
        if (rc == LITENPU_OK) {
            rc = ctx_validate_batch_flags(ctx, flags);
            if (rc != LITENPU_OK) {
                pre_session_error = true;
            }
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_session_run_batch(
                ctx->sess, resolved, num_items, flags, stats_out);
        }
    }

    if (rc == LITENPU_OK) {
        ctx_clear_error(ctx);
    } else if (!pre_session_error) {
        ctx_error_from_session(ctx, "Context batch failed", rc);
    }
    ctx_end(ctx);
    return rc;
}
