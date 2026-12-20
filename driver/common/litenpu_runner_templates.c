/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner - relocated template
 * preparation, descriptor/stream storage and baked/stream template cache
 * helpers split from `litenpu_runner.c`.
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

/*
 * Canonicalize kernel-visible templates (strip OP_SET_BASE address payloads to
 * address-free zero) before any graph-key CRC or graph build. Idempotent;
 * non-kernel and base-reg/no-width64 plans are untouched. Caller static
 * descriptor buffers are writable (populated at create) and remain within the
 * caller-provided descriptor capacity.
 */
static int runner_template_canonicalize_kernel(
    litenpu_runner_t *runner,
    const uint8_t    *templates,
    uint32_t          templates_len)
{
    if (runner == NULL || runner->rt_model == NULL || templates == NULL ||
        runner->has_width64_reloc == 0u ||
        !runner_has_kernel_ops(runner->dev) || templates_len == 0u) {
        return LITENPU_OK;
    }
    if (runner->desc_is_model_shared &&
        templates == (const uint8_t *)(const void *)runner->desc_buf) {
        return LITENPU_OK;
    }
    return litenpu_exec_canonicalize_kernel_templates(
        runner->rt_model, (uint8_t *)(uintptr_t)templates, templates_len);
}

static bool runner_baked_cache_lookup(
    const litenpu_runner_t      *runner,
    const uint8_t               *dst,
    uint32_t                     len,
    uint64_t                     sig,
    const litenpu_rt_hot_view_t *view_hint)
{
    runner_io_cache_t *c;

    if (runner == NULL || dst == NULL) {
        return false;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL || !runner_cache_ws_sync(runner, c, view_hint)) {
        return false;
    }
    return (c->baked_valid != 0u &&
            c->baked_dst == dst &&
            c->baked_len == len &&
            c->baked_sig == sig);
}

void runner_baked_cache_store(
    const litenpu_runner_t *runner,
    const uint8_t          *dst,
    uint32_t                len,
    uint64_t                sig)
{
    runner_io_cache_t *c;

    if (runner == NULL || dst == NULL) {
        return;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL) {
        return;
    }
    c->baked_valid = 0u;
    if (!runner_cache_ws_sync(runner, c, NULL)) {
        return;
    }
    c->baked_dst   = dst;
    c->baked_len   = len;
    c->baked_sig   = sig;
    c->baked_valid = 1u;
}

static void runner_baked_cache_invalidate(const litenpu_runner_t *runner)
{
    runner_io_cache_t *c = runner_cache_ptr(runner);

    if (c != NULL &&
        c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
        c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION) {
        c->baked_valid = 0u;
    }
}

static bool runner_cache_template_lookup(
    litenpu_runner_t                  *runner,
    uint32_t                           slice_idx,
    const litenpu_rt_slot_overrides_t *overrides,
    const uint8_t                     *dst,
    uint64_t                           cap,
    uint32_t                           len)
{
    runner_io_cache_t *c;
    uint64_t           sig = 0ULL;
    int                rc;

    if (runner == NULL || overrides == NULL || dst == NULL ||
        slice_idx >= (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return false;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL || !runner_cache_ws_sync(runner, c, NULL)) {
        return false;
    }
    if (c->tpl_valid[slice_idx] == 0u ||
        c->tpl_dst[slice_idx] != dst ||
        c->tpl_cap[slice_idx] != cap ||
        c->tpl_len[slice_idx] != len) {
        return false;
    }
    rc = runner_template_sig_stream(runner, overrides, &sig);
    if (rc != LITENPU_OK) {
        return false;
    }
    return c->tpl_sig[slice_idx] == sig;
}

static void runner_cache_template_invalidate_slice(
    const litenpu_runner_t *runner,
    uint32_t                slice_idx)
{
    runner_io_cache_t *c = runner_cache_ptr(runner);

    if (c != NULL &&
        c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
        c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION &&
        slice_idx < (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        c->tpl_valid[slice_idx] = 0u;
    }
}

static void runner_cache_template_store(
    litenpu_runner_t                  *runner,
    uint32_t                           slice_idx,
    const litenpu_rt_slot_overrides_t *overrides,
    const uint8_t                     *dst,
    uint64_t                           cap,
    uint32_t                           len)
{
    runner_io_cache_t *c;
    uint64_t           sig = 0ULL;

    if (runner == NULL || overrides == NULL || dst == NULL ||
        slice_idx >= (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL) {
        return;
    }
    c->tpl_valid[slice_idx] = 0u;
    if (!runner_cache_ws_sync(runner, c, NULL)) {
        return;
    }
    if (runner_template_sig_stream(runner, overrides, &sig) != LITENPU_OK) {
        return;
    }
    c->tpl_dst[slice_idx]   = dst;
    c->tpl_cap[slice_idx]   = cap;
    c->tpl_len[slice_idx]   = len;
    c->tpl_sig[slice_idx]   = sig;
    c->tpl_valid[slice_idx] = 1u;
}

/* Relocated Template Preparation Helpers ------------------------------------------------------- */

int runner_relocate_templates_to(
    litenpu_runner_t                   *runner,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint8_t                            *dst,
    uint64_t                            cap_bytes,
    uint32_t                           *len_out)
{
    uint32_t tbytes = litenpu_rt_model_get_loaded(runner->rt_model)->templates_bytes;
    uint32_t len = tbytes;
    int      rc;

    if (len_out != NULL) {
        *len_out = 0u;
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    if (dst == NULL) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    if (cap_bytes < (uint64_t)tbytes) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = litenpu_rt_workspace_prepare_templates_ex(runner->rt_model,
                                                   runner->ws,
                                                   overrides,
                                                   dst, &len);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (len != tbytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (len_out != NULL) {
        *len_out = len;
    }
    return LITENPU_OK;
}

static int runner_ensure_desc_buf(litenpu_runner_t *runner, uint32_t tbytes)
{
    uint32_t desc_need;
    int      rc;

    if (runner == NULL || runner->rt_model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    desc_need = tbytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
    if (runner->desc_buf == NULL) {
        if (runner_has_host_alloc(runner->dev)) {
            size_t desc_alloc = runner_desc_alloc_bytes(runner, tbytes);
            void *mem = runner_host_alloc(runner->dev, desc_alloc,
                                          (size_t)LITENPU_ALIGN_BYTES);
            if (mem == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            runner->heap_descs = mem;
            runner->desc_buf   = (litenpu_hw_tile_desc_t *)mem;
            runner->desc_cap   = desc_need;
        } else {
            void *pool_block = NULL;
            if (desc_need > (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            rc = litenpu_pool_claim(
                runner->dev->pool, LITENPU_POOL_RUNNER_DESCS,
                (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
                &pool_block, &runner->pool_desc_slot);
            if (rc != LITENPU_OK) {
                return rc;
            }
            runner->desc_buf       = (litenpu_hw_tile_desc_t *)pool_block;
            runner->desc_cap       = (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP;
            runner->desc_is_static = true;
        }
    }
    if ((uint64_t)runner->desc_cap * (uint64_t)LP_HW_TILE_DESC_BYTES <
        (uint64_t)tbytes) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    return LITENPU_OK;
}

static int runner_ensure_stream_buf(litenpu_runner_t *runner, uint32_t tbytes)
{
    uint32_t desc_need;
    int      rc;

    if (runner == NULL || runner->rt_model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    if ((tbytes % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    desc_need = tbytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
    if (desc_need == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (runner->stream_desc_buf != NULL) {
        if (runner->stream_slice_count != 0u &&
            runner->stream_slice_stride >= desc_need &&
            (uint64_t)runner->stream_slice_stride *
                (uint64_t)runner->stream_slice_count *
                (uint64_t)LP_HW_TILE_DESC_BYTES >= (uint64_t)tbytes) {
            return LITENPU_OK;
        }
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    if (runner_has_host_alloc(runner->dev)) {
        uint32_t slices = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        uint64_t total_desc = (uint64_t)desc_need * (uint64_t)slices;
        uint64_t total_bytes = (uint64_t)tbytes * (uint64_t)slices;
        void    *mem;

        if (total_desc > (uint64_t)UINT32_MAX ||
            total_bytes > (uint64_t)(~(size_t)0u)) {
            return LITENPU_ERR_NO_MEM;
        }
        mem = runner_host_alloc(runner->dev, (size_t)total_bytes,
                                (size_t)LITENPU_ALIGN_BYTES);
        if (mem == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        runner->heap_stream_descs = mem;
        runner->stream_desc_buf   = (litenpu_hw_tile_desc_t *)mem;
        runner->stream_desc_cap   = (uint32_t)total_desc;
        runner->stream_slice_stride = desc_need;
        runner->stream_slice_count  = slices;
        runner->stream_len          = 0u;
    } else {
        void    *pool_block = NULL;
        uint32_t cap_desc = (uint32_t)LITENPU_RUNNER_STATIC_STREAM_CAP;
        uint32_t slices = cap_desc / desc_need;

        if (slices > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
            slices = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        }
        if (slices == 0u) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        rc = litenpu_pool_claim(
            runner->dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS,
            (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t),
            &pool_block, &runner->pool_stream_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        runner->stream_desc_buf  = (litenpu_hw_tile_desc_t *)pool_block;
        runner->stream_desc_cap  = desc_need * slices;
        runner->stream_is_static = true;
        runner->stream_slice_stride = desc_need;
        runner->stream_slice_count  = slices;
        runner->stream_len          = 0u;
    }
    return LITENPU_OK;
}

static bool runner_overrides_template_compatible(
    const litenpu_runner_t            *runner,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_rt_hot_view_t       *view_hint)
{
    uint32_t i;

    if (overrides == NULL) {
        return true;
    }
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        runner->has_width64_reloc != 0u) {
        return false;
    }
    if (!litenpu_rt_workspace_sync_begin(runner->ws)) {
        return false;
    }
    /* Width-32 relocated templates are address-free apart from per-slot space
     * ids and window offsets. Reuse the baked (NULL-override) template copy
     * whenever every overridden slot resolves to the same effective workspace
     * binding space/window; only genuinely shifted shared-root windows (mixed
     * slot4/6 fallback slices) need per-item stream templates. */
    uint32_t slot_count = (view_hint != NULL)
        ? view_hint->model_slot_count
        : litenpu_rt_model_slot_count(runner->rt_model);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms;
        const litenpu_rt_slot_t *wss;
        const litenpu_bo_t      *ws_bo;
        const litenpu_bo_t      *ov_bo;
        uint64_t                 static_win = 0ULL;
        uint64_t                 override_win = 0ULL;

        if (i >= (uint32_t)LITENPU_RT_MAX_SLOTS ||
            overrides->slot_bos[i] == NULL) {
            continue;
        }
        ms = litenpu_rt_model_get_slot(runner->rt_model, i);
        if (ms == NULL ||
            litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            return false;
        }
        wss = litenpu_rt_workspace_get_slot(runner->ws, i);
        if (wss == NULL ||
            wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
        ws_bo = litenpu_rt_workspace_slot_bo_checked(runner->ws, i);
        if (ws_bo == NULL || ws_bo->in_use == 0u ||
            ws_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
        ov_bo = overrides->slot_bos[i];
        if (ov_bo->in_use == 0u ||
            ov_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
        if (wss->reserved1 != 0u && ws_bo->is_subview != 0u &&
            ws_bo->parent != NULL) {
            if (ws_bo->dev_addr < ws_bo->parent->dev_addr) {
                return false;
            }
            static_win = ws_bo->dev_addr - ws_bo->parent->dev_addr;
        }
        if (ov_bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE &&
            ov_bo->is_subview != 0u && ov_bo->parent != NULL) {
            if (ov_bo->dev_addr < ov_bo->parent->dev_addr) {
                return false;
            }
            override_win = ov_bo->dev_addr - ov_bo->parent->dev_addr;
        } else {
            /* A non-zero logical slot offset rebases the slot's relocated
             * width-32 TILE offsets, so the direct override needs its own
             * stream template instead of the statically baked copy. */
            if (overrides->slot_offsets[i] != 0ULL) {
                return false;
            }
            override_win = 0ULL;
        }
        if (static_win != override_win) {
            return false;
        }
    }
    return true;
}

static bool runner_template_baked_referenced(const litenpu_runner_t *r)
{
    if (r == NULL) {
        return true;
    }
    /* Any active/prepared async or batch item may reference the current
     * descriptor buffer; rebake only while the runner is quiescent. */
    return (r->async_active || r->async_submitted);
}

int runner_get_templates_slice(
    litenpu_runner_t                   *runner,
    const lp_loaded_package_t          *loaded,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint32_t                            slice_idx,
    const uint8_t                     **ptr_out,
    uint32_t                           *len_out,
    litenpu_template_key_cache_t       *tkey_out,
    const litenpu_rt_hot_view_t        *view_hint)
{
    uint32_t tbytes = loaded->templates_bytes;
    bool     direct_active = litenpu_rt_slot_overrides_any(overrides);
    bool     baked_ok;
    int      rc;

    if (ptr_out == NULL || len_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ptr_out = NULL;
    *len_out = 0u;
    if (tkey_out != NULL) {
        litenpu_drv_memzero(tkey_out, sizeof(*tkey_out));
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    if (slice_idx >= (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    baked_ok = runner->cfg.enable_hw_baking &&
               (!direct_active ||
                runner_overrides_template_compatible(runner, overrides, view_hint));
    if (baked_ok) {
        uint64_t baked_sig = 0ULL;
        bool     valid = false;

        if (runner->desc_buf == NULL && !runner->desc_is_caller &&
            !runner->desc_is_model_shared) {
            rc = runner_ensure_desc_buf(runner, tbytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (runner->desc_buf != NULL) {
            rc = runner_template_sig_baked(runner, view_hint, &baked_sig);
            if (rc != LITENPU_OK) {
                return rc;
            }
            valid = (runner->baked_len == tbytes &&
                     runner_baked_cache_lookup(runner,
                                               (const uint8_t *)runner->desc_buf,
                                               tbytes, baked_sig, view_hint));
            if (!valid && !runner->desc_is_caller &&
                !runner->desc_is_model_shared &&
                !runner_template_baked_referenced(runner)) {
                uint32_t len = 0u;
                rc = runner_relocate_templates_to(
                    runner, NULL,
                    (uint8_t *)runner->desc_buf,
                    (uint64_t)runner->desc_cap *
                        (uint64_t)LP_HW_TILE_DESC_BYTES,
                    &len);
                if (rc != LITENPU_OK) {
                    runner->baked_len = 0u;
                    runner_baked_cache_invalidate(runner);
                    return rc;
                }
                if (len != tbytes) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                runner->baked_len = len;
                runner_baked_cache_store(runner,
                                         (const uint8_t *)runner->desc_buf,
                                         len, baked_sig);
                valid = true;
            }
        }
        if (valid) {
            if (runner->has_width64_reloc != 0u) {
                rc = runner_template_canonicalize_kernel(
                    runner, (const uint8_t *)runner->desc_buf,
                    runner->baked_len);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            *ptr_out = (const uint8_t *)runner->desc_buf;
            *len_out = runner->baked_len;
            if (tkey_out != NULL) {
                if (runner->desc_is_caller) {
                    /* Caller static descriptor storage may be mutated externally. */
                    tkey_out->cacheable = 0u;
                    tkey_out->signature = 0ULL;
                } else {
                    tkey_out->cacheable = 1u;
                    tkey_out->signature = baked_sig;
                }
            }
            return LITENPU_OK;
        }
    }
    rc = runner_ensure_stream_buf(runner, tbytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner->stream_desc_buf == NULL ||
        slice_idx >= runner->stream_slice_count ||
        runner->stream_slice_stride == 0u ||
        (uint64_t)runner->stream_slice_stride *
            (uint64_t)LP_HW_TILE_DESC_BYTES < (uint64_t)tbytes) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    {
        uint64_t stride_bytes =
            (uint64_t)runner->stream_slice_stride *
            (uint64_t)LP_HW_TILE_DESC_BYTES;
        uint64_t cap = stride_bytes;
        uint8_t *dst = (uint8_t *)runner->stream_desc_buf +
                       ((uint64_t)slice_idx * stride_bytes);

        if (runner_cache_template_lookup(runner, slice_idx, overrides,
                                         dst, cap, tbytes)) {
            runner->stream_len = tbytes;
        } else {
            runner_cache_template_invalidate_slice(runner, slice_idx);
            rc = runner_relocate_templates_to(runner, overrides,
                                              dst, cap,
                                              &runner->stream_len);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (runner->stream_len != tbytes) {
                return LITENPU_ERR_BAD_PLAN;
            }
            runner_cache_template_store(runner, slice_idx, overrides,
                                        dst, cap, tbytes);
        }
        if (runner->has_width64_reloc != 0u) {
            rc = runner_template_canonicalize_kernel(runner, dst, tbytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        *ptr_out = dst;
        *len_out = tbytes;
    }
    if (tkey_out != NULL) {
        uint64_t sig = 0ULL;
        rc = runner_template_sig_stream(runner, overrides, &sig);
        if (rc != LITENPU_OK) {
            return rc;
        }
        tkey_out->signature = sig;
        tkey_out->cacheable = 1u;
    }
    return LITENPU_OK;
}
