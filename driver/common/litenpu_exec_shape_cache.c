/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 execution-core shape-cache owner: shape-keyed analyzed view
 * cache, ext-BO/staging/pin/sequence ownership, eviction, and cache accessors.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_exec_core.h"
#include "litenpu_exec_core_internal.h"
#include "litenpu_exec_shape_cache_internal.h"

LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_shape_cache_state_t) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      exec_shape_cache_state_fits_session_slot);

static void core_shape_cache_fill_view(
    const sess_shape_cache_entry_t *e,
    litenpu_exec_core_shape_cache_view_t *view_out);

static void sess_clear_cache_entry(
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

static inline bool sess_cache_key_matches(
    const sess_shape_cache_entry_t *e,
    uint8_t                         is_output,
    uint8_t                         io_idx,
    uint8_t                         layout_xform,
    bool                            want_native,
    const litenpu_io_info_t        *info,
    const litenpu_tensor_view_t    *view)
{
    uint32_t d;

    if (!e->valid || e->is_output != is_output || e->io_idx != io_idx ||
        e->dtype != view->dtype || e->layout != view->layout || e->ndim != view->ndim ||
        e->layout_xform != layout_xform ||
        e->model_bytes != info->byte_size ||
        e->info_dtype != info->dtype || e->info_layout != info->layout ||
        e->prepack_kind != info->prepack_kind ||
        e->prepack_storage != want_native ||
        view->ndim > (uint32_t)LITENPU_TENSOR_MAX_DIMS) {
        return false;
    }
    for (d = 0u; d < view->ndim; ++d) {
        if (e->shape[d] != view->shape[d] || e->byte_strides[d] != view->byte_strides[d]) {
            return false;
        }
    }
    return true;
}

static int sess_cached_view_binding_check(
    const litenpu_tensor_view_t    *view,
    const litenpu_io_info_t        *info,
    const sess_shape_cache_entry_t *e,
    const char                    **err_msg_out)
{
    bool packed4;

    if (view == NULL || info == NULL || e == NULL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "NULL tensor view or IO info";
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "Unsupported tensor view layout";
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (view->bo != NULL) {
        if (view->bo->in_use == 0u ||
            view->bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            if (err_msg_out != NULL) {
                *err_msg_out = "Tensor view BO is invalid or ONCHIP";
            }
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((view->bo_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
            if (err_msg_out != NULL) {
                *err_msg_out = "Tensor view bo_offset must be 64-byte aligned";
            }
            return LITENPU_ERR_ALIGNMENT;
        }
    } else if (view->data == NULL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "Tensor view data pointer is NULL";
        }
        return LITENPU_ERR_NULL_PTR;
    }

    packed4 = ((e->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                e->dtype == (uint8_t)LITENPU_DTYPE_UINT4) &&
               e->dtype == info->dtype);
    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        uint32_t native_storage = 0u;
        int      native = sess_view_native_prepack_check(view, info, &native_storage);
        if (native < 0) {
            if (err_msg_out != NULL) {
                *err_msg_out = "Native prepacked storage view requires contiguous byte_strides";
            }
            return LITENPU_ERR_INVALID_ARG;
        }
        if (packed4) {
            if (view->bo_offset > bo_sz ||
                (uint64_t)info->byte_size > (bo_sz - view->bo_offset)) {
                if (err_msg_out != NULL) {
                    *err_msg_out = "Tensor view bo_offset + byte_size exceeds BO size";
                }
                return LITENPU_ERR_BOUNDS;
            }
        } else {
            uint64_t req_b = (uint64_t)info->byte_size;
            if (native > 0 && (uint64_t)native_storage > req_b) {
                req_b = (uint64_t)native_storage;
            }
            if (view->data == NULL && e->view_span_bytes > req_b) {
                req_b = e->view_span_bytes;
            }
            if (view->bo_offset > bo_sz ||
                (uint64_t)info->byte_size > (bo_sz - view->bo_offset) ||
                req_b > (bo_sz - view->bo_offset)) {
                if (err_msg_out != NULL) {
                    *err_msg_out = "Tensor view bo_offset + strided span exceeds BO size";
                }
                return LITENPU_ERR_BOUNDS;
            }
        }
    }
    if (!packed4 &&
        view->data == NULL &&
        (view->bo == NULL || sess_view_host_ptr(view) == NULL) &&
        (!e->is_contiguous || e->needs_quant ||
         e->layout_xform != (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE ||
         litenpu_io_requires_prepack(info))) {
        if (err_msg_out != NULL) {
            *err_msg_out = "Staged/quantized/prepack tensor view requires host data pointer";
        }
        return LITENPU_ERR_NULL_PTR;
    }
    return LITENPU_OK;
}



/* Shape Cache State Owner API ---------------------------------------------------------------- */

size_t litenpu_exec_shape_cache_state_size(void)
{
    return sizeof(struct litenpu_exec_shape_cache_state);
}

litenpu_exec_shape_cache_state_t *litenpu_exec_shape_cache_state_init(void *storage)
{
    litenpu_exec_shape_cache_state_t *st = (litenpu_exec_shape_cache_state_t *)storage;

    if (st == NULL) {
        return NULL;
    }
    litenpu_drv_memzero(st, sizeof(*st));
    return st;
}

/* Caller-zeroed core arena init (avoids re-zeroing storage already cleared by
 * the core block allocation path). */
litenpu_exec_shape_cache_state_t *litenpu_exec_shape_cache_state_init_zeroed(
    void *storage)
{
    return (litenpu_exec_shape_cache_state_t *)storage;
}

void litenpu_exec_shape_cache_fini(litenpu_exec_core_t *core)
{
    litenpu_exec_shape_cache_state_t *st;
    litenpu_device_t *dev;
    uint32_t i;

    if (core == NULL) {
        return;
    }
    st = litenpu_exec_core_state_shape_cache(core);
    if (st == NULL || st->cache_use_seq == 0ULL) {
        return;
    }
    dev = litenpu_exec_core_dev(core);
    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        sess_clear_cache_entry(dev, &st->entries[i]);
    }
}

int litenpu_exec_shape_cache_try_lookup(
    litenpu_exec_core_t *core,
    uint8_t is_output,
    uint8_t io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    bool want_native,
    sess_shape_cache_entry_t **entry_out,
    litenpu_exec_core_shape_cache_view_t *snapshot_out,
    bool *hit_out,
    const char **err_msg_out)
{
    const litenpu_session_cfg_t *cfg;
    litenpu_exec_shape_cache_state_t *st;
    int32_t hit = -1;
    uint32_t i;
    const char *err_msg = NULL;
    int rc;

    if (entry_out != NULL) {
        *entry_out = NULL;
    }
    if (snapshot_out != NULL) {
        litenpu_drv_memzero(snapshot_out, sizeof(*snapshot_out));
    }
    if (hit_out != NULL) {
        *hit_out = false;
    }
    if (err_msg_out != NULL) {
        *err_msg_out = NULL;
    }
    if (core == NULL) {
        return LITENPU_OK;
    }
    cfg = litenpu_exec_core_get_cfg(core);
    st = litenpu_exec_core_state_shape_cache(core);
    if (cfg == NULL || st == NULL || !cfg->enable_shape_cache ||
        view == NULL || info == NULL ||
        view->layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL ||
        view->ndim > (uint32_t)LITENPU_TENSOR_MAX_DIMS) {
        return LITENPU_OK;
    }

    /*
     * Warm shape-cache fast path: look up the analyzed view descriptor before
     * running the full shape/stride analysis. Only dynamic binding fields are
     * re-validated on hit; geometry/dtype/layout/prepack-flag changes miss and
     * fall through to the full analyzer.
     */
    {
        bool    probe_lookup = true;
        bool    probe_quant  = false;
        uint8_t probe_xform  = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;

        if (view->dtype == info->dtype) {
            probe_quant = false;
        } else if (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
                   (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                    info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) {
            probe_quant = true;
        } else {
            probe_lookup = false;
        }
        if (probe_lookup) {
            if (view->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                view->dtype == (uint8_t)LITENPU_DTYPE_UINT4 ||
                ((view->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW ||
                  view->layout == (uint8_t)LITENPU_IO_LAYOUT_NHWC) && !probe_quant)) {
                probe_xform = (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE;
            } else {
                probe_xform = sess_detect_layout_xform(view, info, probe_quant);
            }
            for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
                const sess_shape_cache_entry_t *ce = &st->entries[i];
                if (sess_cache_key_matches(ce, is_output, io_idx, probe_xform,
                                           want_native, info, view)) {
                    hit = (int32_t)i;
                    break;
                }
            }
        }
        if (hit >= 0) {
            sess_shape_cache_entry_t *ce = &st->entries[(uint32_t)hit];
            rc = sess_cached_view_binding_check(view, info, ce, &err_msg);
            if (rc != LITENPU_OK) {
                if (err_msg_out != NULL) {
                    *err_msg_out = err_msg;
                }
                return rc;
            }
            ce->last_used_seq = ++st->cache_use_seq;
            ce->pin_count    += 1u;
            if (entry_out != NULL) {
                *entry_out = ce;
            }
            if (snapshot_out != NULL) {
                core_shape_cache_fill_view(ce, snapshot_out);
            }
            if (hit_out != NULL) {
                *hit_out = true;
            }
        }
    }
    return LITENPU_OK;
}

sess_shape_cache_entry_t *litenpu_exec_shape_cache_store(
    litenpu_exec_core_t *core,
    uint8_t is_output,
    uint8_t io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    bool want_native,
    uint8_t layout_xform,
    bool is_contig,
    bool needs_quant,
    uint32_t elem_count,
    uint32_t elem_bytes,
    uint64_t view_span_bytes)
{
    const litenpu_session_cfg_t *cfg;
    litenpu_exec_shape_cache_state_t *st;
    sess_shape_cache_entry_t *e = NULL;
    int32_t hit = -1;
    int32_t free_idx = -1;
    int32_t evict_idx = -1;
    uint64_t lru_seq = 0xFFFFFFFFFFFFFFFFULL;
    uint32_t i;

    if (core == NULL || view == NULL || info == NULL) {
        return NULL;
    }
    cfg = litenpu_exec_core_get_cfg(core);
    st = litenpu_exec_core_state_shape_cache(core);
    if (cfg == NULL || st == NULL || !cfg->enable_shape_cache) {
        return NULL;
    }
    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        const sess_shape_cache_entry_t *ce = &st->entries[i];
        if (sess_cache_key_matches(ce, is_output, io_idx, layout_xform,
                                   want_native, info, view)) {
            hit = (int32_t)i;
            break;
        }
        if (!ce->valid && free_idx < 0) {
            free_idx = (int32_t)i;
        }
        if (ce->valid && ce->pin_count == 0u && ce->last_used_seq < lru_seq) {
            lru_seq   = ce->last_used_seq;
            evict_idx = (int32_t)i;
        }
    }
    if (hit >= 0) {
        e = &st->entries[(uint32_t)hit];
        e->last_used_seq = ++st->cache_use_seq;
        e->pin_count    += 1u;
    } else {
        int32_t use_slot = (free_idx >= 0) ? free_idx : evict_idx;
        if (use_slot >= 0) {
            e = &st->entries[(uint32_t)use_slot];
            if (e->valid) {
                sess_clear_cache_entry(litenpu_exec_core_dev(core), e);
            }
            litenpu_drv_memzero(e, sizeof(*e));
            e->valid         = true;
            e->is_output     = is_output;
            e->io_idx        = io_idx;
            e->dtype         = view->dtype;
            e->layout        = view->layout;
            e->layout_xform  = layout_xform;
            e->info_dtype    = info->dtype;
            e->info_layout   = info->layout;
            e->prepack_kind  = info->prepack_kind;
            e->prepack_storage = want_native;
            e->ndim          = view->ndim;
            e->is_contiguous = is_contig;
            e->needs_quant   = needs_quant;
            e->elem_count    = elem_count;
            e->elem_bytes    = elem_bytes;
            e->model_bytes   = info->byte_size;
            e->view_span_bytes = view_span_bytes;
            e->pin_count     = 1u;
            e->last_used_seq = ++st->cache_use_seq;
            for (i = 0u; i < view->ndim; ++i) {
                e->shape[i]        = view->shape[i];
                e->byte_strides[i] = view->byte_strides[i];
            }
        }
    }
    return e;
}

void litenpu_exec_shape_cache_entry_snapshot(
    const sess_shape_cache_entry_t *e,
    litenpu_exec_core_shape_cache_view_t *view_out)
{
    if (view_out == NULL) {
        return;
    }
    core_shape_cache_fill_view(e, view_out);
}

void litenpu_exec_shape_cache_staging_get(
    const sess_shape_cache_entry_t *e,
    void **host_out,
    size_t *bytes_out,
    bool *is_static_out)
{
    if (host_out != NULL) {
        *host_out = (e != NULL) ? e->staging_host : NULL;
    }
    if (bytes_out != NULL) {
        *bytes_out = (e != NULL) ? e->staging_bytes : 0u;
    }
    if (is_static_out != NULL) {
        *is_static_out = (e != NULL) ? e->staging_is_static : false;
    }
}

void litenpu_exec_shape_cache_staging_set(
    sess_shape_cache_entry_t *e,
    void *host,
    size_t bytes,
    bool is_static)
{
    if (e == NULL) {
        return;
    }
    e->staging_host      = host;
    e->staging_bytes     = bytes;
    e->staging_is_static = is_static;
}

uint32_t litenpu_exec_shape_cache_pin_count(const sess_shape_cache_entry_t *e)
{
    return (e != NULL) ? e->pin_count : 0u;
}

void litenpu_exec_shape_cache_pin_release(sess_shape_cache_entry_t *e)
{
    if (e != NULL && e->pin_count > 0u) {
        e->pin_count -= 1u;
    }
}

bool litenpu_exec_shape_cache_ext_bo_get(
    const sess_shape_cache_entry_t *e,
    litenpu_bo_t **bo_out,
    litenpu_dev_addr_t *phys_out,
    void **host_out)
{
    if (e == NULL) {
        return false;
    }
    if (bo_out != NULL) {
        *bo_out = e->ext_bo;
    }
    if (phys_out != NULL) {
        *phys_out = e->ext_bo_phys;
    }
    if (host_out != NULL) {
        *host_out = e->ext_bo_host;
    }
    return (e->ext_bo != NULL);
}

bool litenpu_exec_shape_cache_ext_bo_can_replace(const sess_shape_cache_entry_t *e)
{
    if (e == NULL) {
        return true;
    }
    return (e->ext_bo == NULL || e->pin_count <= 1u) ? true : false;
}

void litenpu_exec_shape_cache_ext_bo_clear(
    litenpu_device_t *dev, sess_shape_cache_entry_t *e)
{
    if (e == NULL) {
        return;
    }
    if (e->ext_bo != NULL) {
        if (dev != NULL) {
            (void)litenpu_bo_free(dev, e->ext_bo);
        }
        e->ext_bo      = NULL;
        e->ext_bo_phys = LITENPU_DEV_ADDR_INVALID;
        e->ext_bo_host = NULL;
    }
}

void litenpu_exec_shape_cache_ext_bo_set(
    sess_shape_cache_entry_t *e,
    litenpu_bo_t *bo,
    litenpu_dev_addr_t phys,
    void *host)
{
    if (e == NULL) {
        return;
    }
    e->ext_bo      = bo;
    e->ext_bo_phys = phys;
    e->ext_bo_host = host;
}

static inline void core_shape_cache_fill_view(
    const sess_shape_cache_entry_t        *e,
    litenpu_exec_core_shape_cache_view_t  *view_out)
{
    litenpu_drv_memzero(view_out, sizeof(*view_out));
    if (e == NULL) {
        return;
    }
    view_out->valid            = e->valid;
    view_out->is_output        = e->is_output;
    view_out->io_idx           = e->io_idx;
    view_out->dtype            = e->dtype;
    view_out->layout           = e->layout;
    view_out->layout_xform     = e->layout_xform;
    view_out->info_dtype       = e->info_dtype;
    view_out->info_layout      = e->info_layout;
    view_out->prepack_kind     = e->prepack_kind;
    view_out->is_contiguous    = e->is_contiguous;
    view_out->needs_quant      = e->needs_quant;
    view_out->prepack_storage  = e->prepack_storage;
    view_out->elem_count       = e->elem_count;
    view_out->elem_bytes       = e->elem_bytes;
    view_out->model_bytes      = e->model_bytes;
    view_out->view_span_bytes  = e->view_span_bytes;
    view_out->has_staging      = (e->staging_host != NULL);
    view_out->staging_id       = (e->staging_host != NULL)
        ? (uint64_t)(uintptr_t)e->staging_host : 0ULL;
    view_out->staging_bytes    = e->staging_bytes;
    view_out->staging_is_static = e->staging_is_static;
    view_out->has_ext_bo       = (e->ext_bo != NULL);
    view_out->pin_count        = e->pin_count;
    view_out->last_used_seq    = e->last_used_seq;
}

uint64_t litenpu_exec_core_cache_use_seq(const litenpu_exec_core_t *core)
{
    litenpu_exec_shape_cache_state_t *st;
    if (core == NULL) {
        return 0ULL;
    }
    st = litenpu_exec_core_state_shape_cache(core);
    return (st != NULL) ? st->cache_use_seq : 0ULL;
}

uint32_t litenpu_exec_core_shape_cache_valid_count(const litenpu_exec_core_t *core)
{
    litenpu_exec_shape_cache_state_t *st;
    uint32_t i;
    uint32_t count = 0u;
    if (core == NULL) {
        return 0u;
    }
    st = litenpu_exec_core_state_shape_cache(core);
    if (st == NULL) {
        return 0u;
    }
    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        if (st->entries[i].valid) {
            count += 1u;
        }
    }
    return count;
}

bool litenpu_exec_core_shape_cache_all_unpinned(const litenpu_exec_core_t *core)
{
    litenpu_exec_shape_cache_state_t *st;
    uint32_t i;
    if (core == NULL) {
        return false;
    }
    st = litenpu_exec_core_state_shape_cache(core);
    if (st == NULL) {
        return false;
    }
    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        if (st->entries[i].valid && st->entries[i].pin_count != 0u) {
            return false;
        }
    }
    return true;
}

bool litenpu_exec_core_shape_cache_peek(
    const litenpu_exec_core_t             *core,
    uint32_t                               index,
    litenpu_exec_core_shape_cache_view_t  *view_out)
{
    if (view_out == NULL) {
        return false;
    }
    litenpu_drv_memzero(view_out, sizeof(*view_out));
    litenpu_exec_shape_cache_state_t *st;
    if (core == NULL || index >= LITENPU_SESSION_SHAPE_CACHE) {
        return false;
    }
    st = litenpu_exec_core_state_shape_cache(core);
    if (st == NULL) {
        return false;
    }
    core_shape_cache_fill_view(&st->entries[index], view_out);
    return view_out->valid;
}

bool litenpu_exec_core_shape_cache_find(
    const litenpu_exec_core_t             *core,
    uint8_t                                is_output,
    uint32_t                               io_idx,
    uint8_t                                dtype,
    uint8_t                                layout,
    litenpu_exec_core_shape_cache_view_t  *view_out)
{
    litenpu_exec_shape_cache_state_t *st;
    uint32_t i;
    if (view_out != NULL) {
        litenpu_drv_memzero(view_out, sizeof(*view_out));
    }
    if (core == NULL) {
        return false;
    }
    st = litenpu_exec_core_state_shape_cache(core);
    if (st == NULL) {
        return false;
    }
    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        const sess_shape_cache_entry_t *e = &st->entries[i];
        if (e->valid && e->is_output == is_output && e->io_idx == io_idx &&
            e->dtype == dtype && e->layout == layout) {
            if (view_out != NULL) {
                core_shape_cache_fill_view(e, view_out);
            }
            return true;
        }
    }
    return false;
}
