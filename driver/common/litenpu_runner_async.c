/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner - synchronous and async
 * execution orchestration, scratch layout, async slots/batch and batch BO
 * execution helpers split from `litenpu_runner.c`.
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

static bool runner_batch_any_active(const litenpu_runner_t *r);

static bool runner_model_has_state_inout(const litenpu_runner_t *r)
{
    uint32_t i;

    if (r == NULL) {
        return false;
    }
    if (r->inputs != NULL) {
        for (i = 0u; i < r->num_inputs; ++i) {
            if (r->inputs[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                return true;
            }
        }
    }
    if (r->outputs != NULL) {
        for (i = 0u; i < r->num_outputs; ++i) {
            if (r->outputs[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                return true;
            }
        }
    }
    return false;
}

static litenpu_bo_t *runner_find_bo_by_host_ptr(
    litenpu_device_t *dev,
    const void       *ptr,
    uint64_t          need_bytes)
{
    litenpu_bo_t *best = NULL;
    uint32_t      i;

    if (dev == NULL || ptr == NULL) {
        return NULL;
    }
    litenpu_dev_lock(dev);
    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u &&
                    bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP &&
                    bo->host_ptr == ptr &&
                    bo->size_bytes >= need_bytes) {
                    if (best == NULL || bo->size_bytes < best->size_bytes) {
                        best = bo;
                    }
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
                if (best == NULL || bo->size_bytes < best->size_bytes) {
                    best = bo;
                }
            }
        }
    }
    litenpu_dev_unlock(dev);
    return best;
}

static bool runner_async_bo_skip_host_sync(const litenpu_bo_t *bo)
{
    litenpu_mem_kind_t kind;

    if (bo == NULL) {
        return false;
    }
    if (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return true;
    }
    kind = litenpu_bo_memory_kind(bo);
    return (kind == LITENPU_MEM_KIND_DEVICE_ONLY) ||
           (kind == LITENPU_MEM_KIND_ONCHIP);
}

/* Non-Kernel Multi-Slot Async State Layout in Scratch Tail ------------------------------- */
/*
 * Single source of truth for runner workspace scratch layout (IO cache, async
 * header, async slot states, slice BO views, descriptor area) plus the shared
 * descriptor stride/layout arithmetic used by the batch state. All offsets,
 * capacities, alignment constants and compile-time budget assertions are
 * defined/checked here; other runner modules consume this helper instead of
 * re-deriving region offsets or strides.
 */
LITENPU_STATIC_ASSERT(
    (LITENPU_RUNNER_SCRATCH_ALIGN & (LITENPU_RUNNER_SCRATCH_ALIGN - 1u)) == 0u,
    runner_scratch_align_pow2);
LITENPU_STATIC_ASSERT(
    (LITENPU_RUNNER_DESC_ALIGN & (LITENPU_RUNNER_DESC_ALIGN - 1u)) == 0u,
    runner_desc_align_pow2);
LITENPU_STATIC_ASSERT(
    sizeof(runner_async_hdr_t) <= LITENPU_RUNNER_SCRATCH_HEADER_BYTES,
    runner_scratch_header_capacity);
LITENPU_STATIC_ASSERT(
    sizeof(runner_async_slot_state_t) <= LITENPU_RUNNER_SCRATCH_SLOT_STRIDE,
    runner_scratch_slot_capacity);
LITENPU_STATIC_ASSERT(
    LITENPU_RUNNER_SCRATCH_HEADER_BYTES % LITENPU_RUNNER_SCRATCH_ALIGN == 0u,
    runner_scratch_header_align);
LITENPU_STATIC_ASSERT(
    LITENPU_RUNNER_SCRATCH_SLOT_STRIDE % LITENPU_RUNNER_SCRATCH_ALIGN == 0u,
    runner_scratch_slot_align);
LITENPU_STATIC_ASSERT(
    LITENPU_RUNNER_SCRATCH_WORST_CASE_BYTES <=
        (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
    runner_static_scratch_fits_budget);

static bool runner_align_up_sz(size_t v, size_t align, size_t *out)
{
    size_t rem;
    if (out == NULL || align == 0u || (align & (align - 1u)) != 0u) {
        return false;
    }
    rem = v & (align - 1u);
    if (rem == 0u) {
        *out = v;
        return true;
    }
    if (v > ((size_t)(~(size_t)0u) - (align - 1u))) {
        return false;
    }
    *out = v + align - rem;
    return true;
}

static bool runner_mul_u64_to_size(uint64_t a, uint64_t b, size_t *out)
{
    uint64_t p;
    if (out == NULL) {
        return false;
    }
    if (a != 0ULL && b > (UINT64_MAX / a)) {
        return false;
    }
    p = a * b;
    if (p > (uint64_t)(~(size_t)0u)) {
        return false;
    }
    *out = (size_t)p;
    return true;
}

/*
 * Smallest offset `>= min_off` such that `base + offset` is 64-byte aligned
 * in absolute memory. For `base == 0` this is the canonical align-up of a
 * relative/absolute region start; sharing this helper keeps the layout helper
 * and the async-header hot path on one alignment formula.
 */
static bool runner_scratch_align_off(uintptr_t base, size_t min_off, size_t *out)
{
    const size_t align = (size_t)LITENPU_RUNNER_SCRATCH_ALIGN;
    size_t       base_mis = (size_t)(base & (uintptr_t)(align - 1u));
    size_t       desired = (align - base_mis) & (align - 1u);
    size_t       add = (desired - (min_off & (align - 1u))) & (align - 1u);

    if (out == NULL) {
        return false;
    }
    if (min_off > ((size_t)(~(size_t)0u) - add)) {
        return false;
    }
    *out = min_off + add;
    return true;
}

/*
 * Shared aligned descriptor strides for runner async and batch IO descriptor
 * regions (`in_stride`/`out_stride` are multiples of LITENPU_RUNNER_DESC_ALIGN).
 */
static bool runner_desc_strides(
    uint32_t  num_inputs,
    uint32_t  num_outputs,
    size_t   *in_stride_out,
    size_t   *out_stride_out)
{
    size_t in_stride = 0u;
    size_t out_stride = 0u;

    if (in_stride_out == NULL || out_stride_out == NULL) {
        return false;
    }
    if (!runner_mul_u64_to_size((uint64_t)num_inputs,
                                (uint64_t)sizeof(litenpu_runner_in_t),
                                &in_stride) ||
        !runner_mul_u64_to_size((uint64_t)num_outputs,
                                (uint64_t)sizeof(litenpu_runner_out_t),
                                &out_stride) ||
        !runner_align_up_sz(in_stride, (size_t)LITENPU_RUNNER_DESC_ALIGN,
                            &in_stride) ||
        !runner_align_up_sz(out_stride, (size_t)LITENPU_RUNNER_DESC_ALIGN,
                            &out_stride)) {
        return false;
    }
    *in_stride_out = in_stride;
    *out_stride_out = out_stride;
    return true;
}

int litenpu_runner_scratch_layout_calc(
    const void                       *scratch_base,
    size_t                            scratch_bytes,
    uint32_t                          num_inputs,
    uint32_t                          num_outputs,
    uint32_t                          slot_count,
    uint32_t                          async_slot_cap,
    litenpu_runner_scratch_layout_t  *out)
{
    uintptr_t base_addr = 0u;
    size_t    cache_off = 0u;
    size_t    cache_bytes = sizeof(runner_io_cache_t);
    size_t    cache_end;
    size_t    async_off;
    size_t    hdr_bytes = (size_t)LITENPU_RUNNER_SCRATCH_HEADER_BYTES;
    size_t    slot_stride = (size_t)LITENPU_RUNNER_SCRATCH_SLOT_STRIDE;
    size_t    in_stride = 0u;
    size_t    out_stride = 0u;
    size_t    slots_bytes = 0u;
    size_t    slice_bytes = 0u;
    size_t    desc_bytes = 0u;
    size_t    slots_rel;
    size_t    slice_rel;
    size_t    desc_rel;
    size_t    off;
    size_t    one_slice;
    uint64_t  desc_stride_total;
    size_t    max_size = (size_t)(~(size_t)0u);

    if (out == NULL ||
        async_slot_cap > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (scratch_base != NULL) {
        base_addr = (uintptr_t)scratch_base;
        if (base_addr > ((uintptr_t)(~(uintptr_t)0u) -
                         (uintptr_t)(LITENPU_RUNNER_SCRATCH_ALIGN - 1u))) {
            return LITENPU_ERR_BOUNDS;
        }
    }
    if (!runner_scratch_align_off(base_addr, 0u, &cache_off) ||
        cache_off > (max_size - cache_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }
    cache_end = cache_off + cache_bytes;
    if (scratch_base != NULL && cache_end > scratch_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    /*
     * All region starts are 64-byte aligned in absolute memory for any
     * caller-supplied scratch base (including unaligned bases): compute the
     * smallest async header offset `>= cache_end` such that
     * `(base_address + async_off) % 64 == 0`. For a 64-byte-aligned base
     * (or NULL scratch_base sizing) this reduces to align_up(cache_end, 64).
     */
    if (!runner_scratch_align_off(base_addr, cache_end, &async_off)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (hdr_bytes == 0u || slot_stride == 0u ||
        !runner_desc_strides(num_inputs, num_outputs, &in_stride, &out_stride)) {
        return LITENPU_ERR_BOUNDS;
    }
    out->scratch_bytes = scratch_bytes;
    out->cache_off     = cache_off;
    out->cache_bytes   = cache_bytes;
    out->async_off     = async_off;
    out->slot_cap      = async_slot_cap;
    out->slot_stride   = slot_stride;
    out->in_stride     = in_stride;
    out->out_stride    = out_stride;
    out->header_bytes  = hdr_bytes;
    if (async_slot_cap == 0u) {
        out->total_bytes    = cache_end;
        out->required_bytes = cache_bytes +
                              (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES;
        out->slots_off      = async_off;
        out->slice_off      = async_off;
        out->desc_off       = async_off;
        if (out->total_bytes != cache_off + cache_bytes ||
            out->required_bytes !=
                cache_bytes + (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES) {
            return LITENPU_ERR_BOUNDS;
        }
        return LITENPU_OK;
    }
    off = hdr_bytes;
    if (!runner_align_up_sz(off, (size_t)LITENPU_RUNNER_SCRATCH_ALIGN, &off)) {
        return LITENPU_ERR_BOUNDS;
    }
    slots_rel = off;
    if (!runner_mul_u64_to_size((uint64_t)async_slot_cap,
                                (uint64_t)slot_stride, &slots_bytes) ||
        slots_bytes > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    off += slots_bytes;
    if (!runner_align_up_sz(off, (size_t)LITENPU_RUNNER_SCRATCH_ALIGN, &off)) {
        return LITENPU_ERR_BOUNDS;
    }
    slice_rel = off;
    if (!runner_mul_u64_to_size((uint64_t)slot_count,
                                (uint64_t)sizeof(litenpu_bo_t), &one_slice) ||
        !runner_mul_u64_to_size((uint64_t)async_slot_cap,
                                (uint64_t)one_slice, &slice_bytes) ||
        slice_bytes > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    off += slice_bytes;
    if (!runner_align_up_sz(off, (size_t)LITENPU_RUNNER_SCRATCH_ALIGN, &off)) {
        return LITENPU_ERR_BOUNDS;
    }
    desc_rel = off;
    desc_stride_total = (uint64_t)in_stride + (uint64_t)out_stride;
    if (desc_stride_total < (uint64_t)in_stride ||
        !runner_mul_u64_to_size((uint64_t)async_slot_cap,
                                desc_stride_total, &desc_bytes) ||
        desc_bytes > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    off += desc_bytes;
    if (async_off > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (scratch_base != NULL &&
        (async_off > scratch_bytes || off > (scratch_bytes - async_off))) {
        return LITENPU_ERR_BOUNDS;
    }
    /*
     * Canonical sizing adds cache_bytes + off + slack; guard all 32-bit
     * size_t wrap combinations before publishing required_bytes/total_bytes.
     */
    if (off > (max_size - cache_bytes) ||
        (max_size - cache_bytes - off) <
            (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES) {
        return LITENPU_ERR_BOUNDS;
    }
    out->async_bytes = off;
    out->slots_off   = async_off + slots_rel;
    out->slots_bytes = slots_bytes;
    out->slice_off   = async_off + slice_rel;
    out->slice_bytes = slice_bytes;
    out->desc_off    = async_off + desc_rel;
    out->desc_bytes  = desc_bytes;
    out->total_bytes = async_off + off;
    out->required_bytes = cache_bytes + off +
                          (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES;
    /*
     * Explicit region-order/non-overlap/capacity invariants. Every region has
     * its own recorded offset/capacity and all boundaries are monotonic inside
     * the canonical required_bytes budget.
     */
    if (out->cache_off > out->async_off ||
        out->cache_off + out->cache_bytes > out->async_off ||
        out->async_off + out->header_bytes > out->slots_off ||
        out->slots_off + out->slots_bytes > out->slice_off ||
        out->slice_off + out->slice_bytes > out->desc_off ||
        out->desc_off + out->desc_bytes > out->total_bytes ||
        out->total_bytes > out->required_bytes ||
        out->slots_bytes != (size_t)out->slot_cap * out->slot_stride ||
        out->desc_bytes !=
            (size_t)out->slot_cap * (out->in_stride + out->out_stride) ||
        out->slice_bytes !=
            (size_t)out->slot_cap * (size_t)slot_count *
                sizeof(litenpu_bo_t)) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

uint64_t litenpu_runner_required_scratch_bytes(const struct litenpu_rt_model *rt)
{
    litenpu_runner_scratch_layout_t layout;

    if (rt == NULL) {
        return 0ULL;
    }
    if (litenpu_runner_scratch_layout_calc(
            NULL, (size_t)(~(size_t)0u),
            litenpu_rt_model_num_inputs(rt),
            litenpu_rt_model_num_outputs(rt),
            litenpu_rt_model_slot_count(rt),
            (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS, &layout) != LITENPU_OK) {
        return 0ULL;
    }
    return (uint64_t)layout.required_bytes;
}

int runner_async_state_init(litenpu_runner_t *r)
{
    const litenpu_rt_workspace_t *ws;
    runner_io_cache_t            *cache;
    litenpu_runner_scratch_layout_t layout;
    uint8_t                      *base;
    size_t                        scratch_bytes;
    uint32_t                      slot_count;
    runner_async_hdr_t           *hdr;
    uint32_t                      i;
    int                           rc;

    if (r == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    r->async_slot_cap = 0u;
    r->async_arena_slots = 1u;
    r->async_state_ready = 0u;
    if (r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    ws = r->ws;
    base          = litenpu_rt_workspace_get_scratch(ws);
    scratch_bytes = litenpu_rt_workspace_get_scratch_bytes(ws);
    if (base == NULL || !litenpu_rt_workspace_is_initialized(ws)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    cache = runner_cache_ptr(r);
    if (cache == NULL) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    slot_count = litenpu_rt_model_slot_count(r->rt_model);
    /*
     * The workspace admission step already required the canonical full
     * max-async layout (`litenpu_runner_required_scratch_bytes()`); compute
     * that layout once explicitly instead of silently shrinking the async
     * slot capacity when scratch is undersized.
     */
    rc = litenpu_runner_scratch_layout_calc(
        base, scratch_bytes, r->num_inputs, r->num_outputs, slot_count,
        (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS, &layout);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_drv_memzero(base + layout.async_off, layout.async_bytes);
    hdr = (runner_async_hdr_t *)(void *)(base + layout.async_off);
    hdr->magic            = (uint32_t)LITENPU_RUNNER_ASYNC_MAGIC;
    hdr->version          = (uint32_t)LITENPU_RUNNER_ASYNC_VERSION;
    hdr->slot_cap         = layout.slot_cap;
    hdr->slot_stride      = (uint32_t)layout.slot_stride;
    hdr->slice_slot_count = slot_count;
    hdr->in_stride        = (uint32_t)layout.in_stride;
    hdr->out_stride       = (uint32_t)layout.out_stride;
    hdr->slice_ready      = 0u;
    hdr->slots            = (runner_async_slot_state_t *)(void *)(base + layout.slots_off);
    hdr->slice_bos        = (litenpu_bo_t *)(void *)(base + layout.slice_off);
    hdr->desc_base        = (uint8_t *)(void *)(base + layout.desc_off);
    for (i = 0u; i < layout.slot_cap; ++i) {
        runner_async_slot_state_t *st =
            (runner_async_slot_state_t *)(void *)((uint8_t *)hdr->slots +
                                                  ((size_t)i * layout.slot_stride));
        uint8_t *d = hdr->desc_base +
                     ((size_t)i * (layout.in_stride + layout.out_stride));
        st->ins  = (litenpu_runner_in_t *)(void *)d;
        st->outs = (litenpu_runner_out_t *)(void *)(d + layout.in_stride);
    }
    r->async_slot_cap    = layout.slot_cap;
    r->async_arena_slots = 1u;
    r->async_state_ready = 1u;
    return LITENPU_OK;
}

runner_async_hdr_t *runner_async_state_get(const litenpu_runner_t *r)
{
    const litenpu_rt_workspace_t *ws;
    runner_io_cache_t            *cache;
    uint8_t                      *scratch;
    size_t                        scratch_bytes;
    uintptr_t                     base;
    size_t                        cache_off;
    size_t                        cache_end_rel;
    size_t                        state_off;
    runner_async_hdr_t           *hdr;
    size_t                        max_size = (size_t)(~(size_t)0u);

    if (r == NULL || r->async_state_ready == 0u || r->ws == NULL ||
        r->rt_model == NULL) {
        return NULL;
    }
    ws = r->ws;
    cache = runner_cache_ptr(r);
    if (cache == NULL) {
        return NULL;
    }
    if (r->cache_fast != NULL) {
        /*
         * The async header begins at the same absolute-64B-aligned cache end as
         * `litenpu_runner_scratch_layout_calc()`'s `async_off`. The cache anchor
         * is the absolute-64B-aligned first scratch region, so the hot path
         * derives the header with the shared alignment primitive without a
         * per-call workspace scratch accessor.
         */
        if (!runner_scratch_align_off((uintptr_t)cache,
                                      sizeof(runner_io_cache_t),
                                      &state_off)) {
            return NULL;
        }
        hdr = (runner_async_hdr_t *)(void *)((uint8_t *)cache + state_off);
    } else {
        if (!litenpu_rt_workspace_get_scratch_view(ws, &scratch,
                                                   &scratch_bytes)) {
            return NULL;
        }
        base = (uintptr_t)scratch;
        if ((uintptr_t)cache < base) {
            return NULL;
        }
        if ((uintptr_t)cache - base > (uintptr_t)max_size) {
            return NULL;
        }
        cache_off = (size_t)((uintptr_t)cache - base);
        if (cache_off > scratch_bytes ||
            sizeof(runner_io_cache_t) > (scratch_bytes - cache_off) ||
            cache_off > (max_size - sizeof(runner_io_cache_t))) {
            return NULL;
        }
        cache_end_rel = cache_off + sizeof(runner_io_cache_t);
        if (!runner_scratch_align_off(base, cache_end_rel, &state_off)) {
            return NULL;
        }
        if (state_off > scratch_bytes ||
            sizeof(runner_async_hdr_t) > (scratch_bytes - state_off)) {
            return NULL;
        }
        hdr = (runner_async_hdr_t *)(void *)(scratch + state_off);
    }
    if (hdr->magic != (uint32_t)LITENPU_RUNNER_ASYNC_MAGIC ||
        hdr->version != (uint32_t)LITENPU_RUNNER_ASYNC_VERSION ||
        hdr->slot_cap == 0u ||
        hdr->slot_cap > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS ||
        hdr->slots == NULL || hdr->slice_bos == NULL || hdr->desc_base == NULL) {
        return NULL;
    }
    return hdr;
}

runner_async_slot_state_t *runner_async_slot_at(
    const runner_async_hdr_t *hdr,
    uint32_t                  slot_idx)
{
    if (hdr == NULL || slot_idx >= hdr->slot_cap) {
        return NULL;
    }
    return (runner_async_slot_state_t *)(void *)(
        (uint8_t *)hdr->slots + ((size_t)slot_idx * (size_t)hdr->slot_stride));
}

static litenpu_bo_t *runner_async_slice_at(
    const runner_async_hdr_t *hdr,
    uint32_t                  slot_idx,
    uint32_t                  model_slot)
{
    if (hdr == NULL || slot_idx >= hdr->slot_cap ||
        model_slot >= hdr->slice_slot_count) {
        return NULL;
    }
    return &hdr->slice_bos[
        ((size_t)slot_idx * (size_t)hdr->slice_slot_count) + (size_t)model_slot];
}

static bool runner_workspace_has_onchip_slots(const litenpu_rt_workspace_t *ws,
                                               const litenpu_rt_model_t *rt)
{
    uint32_t i;

    if (ws == NULL || rt == NULL) {
        return true;
    }
    uint32_t slot_count = litenpu_rt_model_slot_count(rt);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        const litenpu_rt_slot_t *wss = litenpu_rt_workspace_get_slot(ws, i);
        if (ms == NULL || wss == NULL) {
            return true;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return true;
        }
    }
    return false;
}

static int runner_ws_slice_geometry(
    const litenpu_runner_t *r,
    uint32_t                slot,
    uint32_t                slot_count,
    uint64_t                ws_fallback_slot_bytes,
    uint64_t               *base_out,
    uint64_t               *stride_out,
    uint64_t               *item_off_out,
    bool                   *shared_parent_out)
{
    const litenpu_rt_slot_t *ms;
    const litenpu_rt_slot_t *wss;
    int32_t                  pair_fb = -1;
    int32_t                  pair_sib = -1;
    uint32_t                 i;
    uint64_t                 base;
    uint64_t                 stride;
    uint64_t                 item_off = 0ULL;

    if (r == NULL || r->rt_model == NULL || r->ws == NULL ||
        base_out == NULL || stride_out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (item_off_out != NULL) {
        *item_off_out = 0ULL;
    }
    if (shared_parent_out != NULL) {
        *shared_parent_out = false;
    }
    /* Detect a mixed ONCHIP-fallback subview pair sharing one ARENA root. */
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms_i = litenpu_rt_model_get_slot(r->rt_model, i);
        const litenpu_rt_slot_t *wss_i = litenpu_rt_workspace_get_slot(r->ws, i);
        uint32_t                 j;

        if (ms_i == NULL || wss_i == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (litenpu_rt_owner_is_model_owned(ms_i->owner_class)) {
            continue;
        }
        if (wss_i->reserved1 != 0u && wss_i->bo != NULL &&
            wss_i->bo->in_use != 0u && wss_i->bo->is_subview != 0u &&
            wss_i->bo->parent != NULL) {
            pair_fb = (int32_t)i;
            for (j = 0u; j < slot_count; ++j) {
                const litenpu_rt_slot_t *wss_j =
                    litenpu_rt_workspace_get_slot(r->ws, j);
                if (wss_j != NULL && wss_j->bo == wss_i->bo->parent) {
                    pair_sib = (int32_t)j;
                    break;
                }
            }
            break;
        }
    }
    if (pair_fb >= 0 && pair_sib >= 0 &&
        (slot == (uint32_t)pair_fb || slot == (uint32_t)pair_sib)) {
        const litenpu_rt_slot_t *ms_s =
            litenpu_rt_model_get_slot(r->rt_model, (uint32_t)pair_sib);
        const litenpu_rt_slot_t *wss_f =
            litenpu_rt_workspace_get_slot(r->ws, (uint32_t)pair_fb);
        uint64_t base_s;
        uint64_t base_f;
        uint64_t pad_s;
        uint64_t pad_f;

        if (ms_s == NULL || wss_f == NULL ||
            ms_s->plan_size_bytes == 0ULL || ms_s->copies == 0u ||
            ms_s->plan_size_bytes > (UINT64_MAX / (uint64_t)ms_s->copies)) {
            return LITENPU_ERR_BAD_PLAN;
        }
        base_s = ms_s->plan_size_bytes * (uint64_t)ms_s->copies;
        base_f = ws_fallback_slot_bytes;
        if (base_f == 0ULL) {
            base_f = wss_f->bo_size_bytes;
        }
        if (base_f == 0ULL && wss_f->bo != NULL) {
            base_f = wss_f->bo->size_bytes;
        }
        if (base_s == 0ULL || base_f == 0ULL ||
            base_s > (UINT64_MAX - (uint64_t)LITENPU_ALIGN_BYTES + 1ULL) ||
            base_f > (UINT64_MAX - (uint64_t)LITENPU_ALIGN_BYTES + 1ULL)) {
            return (base_s == 0ULL || base_f == 0ULL)
                ? LITENPU_ERR_BAD_PLAN : LITENPU_ERR_BOUNDS;
        }
        pad_s = LITENPU_PAD64(base_s);
        pad_f = LITENPU_PAD64(base_f);
        if (pad_s > (UINT64_MAX - pad_f)) {
            return LITENPU_ERR_BOUNDS;
        }
        stride = pad_s + pad_f;
        if (stride == 0ULL) {
            return LITENPU_ERR_BOUNDS;
        }
        if (slot == (uint32_t)pair_fb) {
            base     = base_f;
            item_off = pad_s;
        } else {
            base     = base_s;
            item_off = 0ULL;
        }
        if (base_out != NULL) {
            *base_out = base;
        }
        if (stride_out != NULL) {
            *stride_out = stride;
        }
        if (item_off_out != NULL) {
            *item_off_out = item_off;
        }
        if (shared_parent_out != NULL) {
            *shared_parent_out = true;
        }
        return LITENPU_OK;
    }
    ms = litenpu_rt_model_get_slot(r->rt_model, slot);
    wss = litenpu_rt_workspace_get_slot(r->ws, slot);
    if (ms == NULL || wss == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (wss->reserved1 != 0u && ws_fallback_slot_bytes != 0ULL) {
        base = ws_fallback_slot_bytes;
    } else {
        if (ms->plan_size_bytes == 0ULL || ms->copies == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (ms->plan_size_bytes > (UINT64_MAX / (uint64_t)ms->copies)) {
            return LITENPU_ERR_BOUNDS;
        }
        base = ms->plan_size_bytes * (uint64_t)ms->copies;
    }
    if (base == 0ULL || base > (UINT64_MAX - (uint64_t)LITENPU_ALIGN_BYTES + 1ULL)) {
        return (base == 0ULL) ? LITENPU_ERR_BAD_PLAN : LITENPU_ERR_BOUNDS;
    }
    stride = LITENPU_PAD64(base);
    if (stride < base || stride == 0ULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *base_out   = base;
    *stride_out = stride;
    return LITENPU_OK;
}

static int runner_async_refresh_slices(litenpu_runner_t *r,
                                       runner_async_hdr_t *hdr)
{
    litenpu_rt_model_t *rt;
    uint32_t            slot_count;
    uint32_t            i;
    uint32_t            s;
    uint64_t            fallback_slot_bytes;
    bool                changed = (hdr->slice_ready == 0u);

    if (r == NULL || hdr == NULL || r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rt = r->rt_model;
    slot_count = litenpu_rt_model_slot_count(rt);
    fallback_slot_bytes =
        litenpu_rt_workspace_get_onchip_fallback_slot_bytes(r->ws);
    if (hdr->slice_slot_count != slot_count ||
        slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        litenpu_bo_t            *root;
        if (ms == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        root = litenpu_rt_owner_is_model_owned(ms->owner_class)
            ? NULL
            : litenpu_rt_slot_bo(rt, r->ws, i);
        if (hdr->slice_roots[i] != root) {
            changed = true;
        }
    }
    if (!changed) {
        return LITENPU_OK;
    }
    for (s = 0u; s < hdr->slot_cap; ++s) {
        for (i = 0u; i < slot_count; ++i) {
            litenpu_bo_t *v = runner_async_slice_at(hdr, s, i);
            const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
            const litenpu_rt_slot_t *wss =
                litenpu_rt_workspace_get_slot(r->ws, i);
            if (v == NULL || ms == NULL || wss == NULL) {
                return LITENPU_ERR_BAD_PLAN;
            }
            litenpu_drv_memzero(v, sizeof(*v));
            if (s >= r->async_arena_slots ||
                litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
                wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
                continue;
            }
            {
                litenpu_bo_t *root = litenpu_rt_slot_bo(rt, r->ws, i);
                uint64_t base;
                uint64_t stride;
                uint64_t item_off = 0ULL;
                uint64_t off;
                bool shared_parent = false;
                int rc;

                if (root == NULL || root->in_use == 0u) {
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                rc = runner_ws_slice_geometry(r, i, slot_count,
                                              fallback_slot_bytes,
                                              &base, &stride, &item_off,
                                              &shared_parent);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (shared_parent && root->is_subview != 0u &&
                    root->parent != NULL) {
                    root = root->parent;
                }
                if (runner_async_bo_skip_host_sync(root) ||
                    root->host_ptr == NULL) {
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                if ((uint64_t)s > (UINT64_MAX / stride)) {
                    return LITENPU_ERR_BOUNDS;
                }
                off = (uint64_t)s * stride;
                if (off > (UINT64_MAX - item_off)) {
                    return LITENPU_ERR_BOUNDS;
                }
                off += item_off;
                if (off > root->size_bytes ||
                    base > (root->size_bytes - off)) {
                    return LITENPU_ERR_BOUNDS;
                }
                v->dev_addr    = root->dev_addr + off;
                v->size_bytes  = base;
                v->alloc_bytes = base;
                v->sub_offset  = root->sub_offset + off;
                v->host_ptr    = (void *)((uint8_t *)root->host_ptr + (size_t)off);
                v->parent      = shared_parent ? root : NULL;
                v->ref_count   = 1u;
                v->pin_count   = 0u;
                v->owner_core  = root->owner_core;
                v->generation  = root->generation;
                v->slot_index  = root->slot_index;
                v->partition   = root->partition;
                v->space_id    = root->space_id;
                v->is_subview  = shared_parent ? 1u : 0u;
                v->in_use      = 1u;
                v->is_imported = 0u;
                v->reserved    = (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE;
                v->owner_dev   = root->owner_dev;
                v->alloc_flags = root->alloc_flags;
                v->memory_kind = (uint8_t)litenpu_bo_memory_kind(root);
            }
        }
    }
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        hdr->slice_roots[i] = (ms != NULL && !litenpu_rt_owner_is_model_owned(ms->owner_class))
            ? litenpu_rt_slot_bo(rt, r->ws, i) : NULL;
    }
    hdr->slice_ready = 1u;
    return LITENPU_OK;
}

static bool runner_async_slot_any_active(const litenpu_runner_t *r,
                                         const runner_async_hdr_t *hdr)
{
    uint32_t i;
    if (r == NULL || hdr == NULL) {
        return false;
    }
    for (i = 0u; i < hdr->slot_cap; ++i) {
        const runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
        if (st != NULL && st->active != 0u) {
            return true;
        }
    }
    return false;
}

static int runner_async_ensure_slices(litenpu_runner_t *r,
                                      uint32_t           want,
                                      uint32_t          *achieved_out)
{
    runner_async_hdr_t *hdr;
    uint32_t            target;
    uint32_t            n;
    int                 rc = LITENPU_OK;
    int                 grow_rc = LITENPU_ERR_NO_MEM;

    if (achieved_out != NULL) {
        *achieved_out = 0u;
    }
    if (r == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (achieved_out != NULL) {
        *achieved_out = r->async_arena_slots;
    }
    if (r->ws == NULL || r->rt_model == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    hdr = runner_async_state_get(r);
    if (hdr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (want <= r->async_arena_slots) {
        return runner_async_refresh_slices(r, hdr);
    }
    if (want > hdr->slot_cap) {
        want = hdr->slot_cap;
    }
    if (want <= r->async_arena_slots) {
        return runner_async_refresh_slices(r, hdr);
    }
    if (runner_async_slot_any_active(r, hdr) || runner_batch_any_active(r)) {
        return LITENPU_OK; /* Never grow workspace roots while DMA may use them. */
    }
    if (r->has_width64_reloc != 0u ||
        litenpu_rt_model_slot_count(r->rt_model) >
            (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return LITENPU_OK;
    }
    if (runner_workspace_has_onchip_slots(r->ws, r->rt_model) &&
        litenpu_rt_workspace_get_allow_onchip_ddr_fallback(r->ws) == 0u) {
        return LITENPU_OK;
    }
    /* Require host-visible workspace roots for synthetic slice views. Actual
     * ONCHIP slots are demoted to DDR fallback by grow_slices when allowed. */
    uint32_t slot_count = litenpu_rt_model_slot_count(r->rt_model);
    for (n = 0u; n < slot_count; ++n) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(r->rt_model, n);
        const litenpu_rt_slot_t *wss = litenpu_rt_workspace_get_slot(r->ws, n);
        litenpu_bo_t            *root;
        if (ms == NULL || wss == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            continue;
        }
        root = litenpu_rt_slot_bo(r->rt_model, r->ws, n);
        if (root == NULL || runner_async_bo_skip_host_sync(root) ||
            root->host_ptr == NULL) {
            return LITENPU_OK;
        }
    }
    {
        uint32_t gen_before = litenpu_rt_workspace_mutation_generation(r->ws);
        target = want;
        while (target > r->async_arena_slots) {
            grow_rc = litenpu_rt_workspace_grow_slices(r->ws, target);
            if (grow_rc == LITENPU_OK) {
                break;
            }
            if (target > 2u && (target - 1u) > r->async_arena_slots) {
                target = 2u;
                continue;
            }
            target = r->async_arena_slots;
            break;
        }
        if (grow_rc != LITENPU_OK || target <= r->async_arena_slots) {
            if (achieved_out != NULL) {
                *achieved_out = r->async_arena_slots;
            }
            return LITENPU_OK;
        }
        if (litenpu_rt_workspace_mutation_generation(r->ws) != gen_before) {
            runner_batch_state_recover(r);
        }
    }
    r->async_arena_slots = target;
    hdr->slice_ready = 0u;
    rc = litenpu_rt_workspace_build_binding_table(r->rt_model, r->ws,
                                                  &r->bindings);
    if (rc != LITENPU_OK) {
        if (achieved_out != NULL) {
            *achieved_out = r->async_arena_slots;
        }
        return rc;
    }
    runner_bindings_mark_synced(r);
    {
        runner_io_cache_t *c = runner_cache_prepare(r);
        if (c != NULL) {
            (void)runner_cache_ws_sync(r, c, NULL);
        }
    }
    rc = runner_async_refresh_slices(r, hdr);
    if (achieved_out != NULL) {
        *achieved_out = r->async_arena_slots;
    }
    return rc;
}

uint32_t litenpu_runner_ensure_arena_slots(litenpu_runner_t *runner,
                                           uint32_t          want)
{
    uint32_t achieved = 0u;
    if (runner == NULL) {
        return 0u;
    }
    if (want == 0u) {
        want = 1u;
    }
    if (runner_async_ensure_slices(runner, want, &achieved) != LITENPU_OK) {
        return runner->async_arena_slots;
    }
    return achieved;
}

bool runner_has_multi_async(const litenpu_runner_t *r)
{
    return (r != NULL && r->async_state_ready != 0u &&
            r->async_slot_cap != 0u);
}

static void runner_refresh_async_active(litenpu_runner_t *r)
{
    runner_async_hdr_t *hdr;

    if (r == NULL) {
        return;
    }
    hdr = runner_async_state_get(r);
    r->async_active = (hdr != NULL && runner_async_slot_any_active(r, hdr));
}

/* Kernel Batch State Layout / Eligibility Helpers ---------------------------------------------- */

bool runner_batch_supported_model_raw(const litenpu_runner_t *r)
{
    const lp_loaded_package_t *loaded;
    uint32_t                   i;

    if (r == NULL || r->dev == NULL || r->rt_model == NULL || !r->rt_ready ||
        !runner_has_host_alloc(r->dev) || !runner_has_kernel_ops(r->dev)) {
        return false;
    }
    if (!r->plan_info.pure_hw_single_seg || r->plan_info.hw_layers == 0u ||
        runner_model_has_state_inout(r)) {
        return false;
    }
    loaded = litenpu_rt_model_get_loaded(r->rt_model);
    if (loaded == NULL || loaded->pkg == NULL) {
        return false;
    }
    if (litenpu_rt_model_slot_count(r->rt_model) >
        (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    if (loaded->reloc_count > 0u &&
        loaded->relocs_raw == NULL) {
        return false;
    }
    /* Each batch item relocates its own width-32/ONCHIP-window descriptor copy
     * into a disjoint prepared-slot template slice; width-64 OP_SET_BASE
     * relocations remain unsupported for repeatable batch items. */
    for (i = 0u; i < loaded->reloc_count; ++i) {
        lp_reloc_t rel;
        litenpu_drv_memzero(&rel, sizeof(rel));
        if (lp_load_read_reloc(loaded, i, &rel) != LITENPU_OK) {
            return false;
        }
        if (rel.width != (uint8_t)LP_RELOC_WIDTH_32) {
            return false;
        }
    }
    uint32_t slot_count = litenpu_rt_model_slot_count(r->rt_model);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(r->rt_model, i);
        if (ms == NULL) {
            return false;
        }
    }
    return true;
}

static bool runner_batch_supported_model(const litenpu_runner_t *r)
{
    if (r == NULL) {
        return false;
    }
    if (r->batch_support_ready != 0u) {
        return r->batch_supported_cached != 0u;
    }
    return runner_batch_supported_model_raw(r);
}

size_t runner_batch_state_bytes_raw(const litenpu_runner_t *r)
{
    size_t in_stride = 0u;
    size_t out_stride = 0u;
    size_t total;

    if (!runner_batch_supported_model_raw(r)) {
        return 0u;
    }
    if (r->num_inputs >
            (uint32_t)(UINT32_MAX / (uint32_t)sizeof(litenpu_runner_in_t)) ||
        r->num_outputs >
            (uint32_t)(UINT32_MAX / (uint32_t)sizeof(litenpu_runner_out_t))) {
        return 0u;
    }
    if (!runner_desc_strides(r->num_inputs, r->num_outputs,
                             &in_stride, &out_stride) ||
        in_stride > (SIZE_MAX - out_stride)) {
        return 0u;
    }
    if ((in_stride + out_stride) >
        ((SIZE_MAX - (size_t)LITENPU_RUNNER_BATCH_STATE_HEADER_BYTES - 128u) /
         (size_t)LITENPU_RUNNER_BATCH_MAX_ITEMS)) {
        return 0u;
    }
    total = (size_t)LITENPU_RUNNER_BATCH_STATE_HEADER_BYTES;
    total += (size_t)LITENPU_RUNNER_BATCH_MAX_ITEMS * (in_stride + out_stride);
    total += (size_t)LITENPU_RUNNER_BATCH_STATE_SLACK_BYTES;
    return total;
}

size_t runner_batch_state_bytes(const litenpu_runner_t *r)
{
    if (r == NULL) {
        return 0u;
    }
    if (r->batch_support_ready != 0u) {
        return r->batch_state_bytes_cached;
    }
    return runner_batch_state_bytes_raw(r);
}

int runner_batch_state_init(
    litenpu_runner_t *r,
    void             *storage,
    size_t            bytes)
{
    size_t need;

    if (r == NULL || storage == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (r->batch_state != NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    need = runner_batch_state_bytes(r);
    if (need == 0u || bytes < need ||
        bytes < sizeof(litenpu_runner_batch_state_t)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(storage, bytes);
    r->batch_state = (litenpu_runner_batch_state_t *)storage;
    return LITENPU_OK;
}

void runner_batch_state_fini(litenpu_runner_t *r)
{
    if (r == NULL || r->batch_state == NULL) {
        return;
    }
    litenpu_drv_memzero(r->batch_state, sizeof(*r->batch_state));
    r->batch_state = NULL;
}

litenpu_runner_batch_state_t *runner_batch_state_get(litenpu_runner_t *r)
{
    if (r == NULL || r->batch_state == NULL) {
        return NULL;
    }
    if (runner_batch_state_bytes(r) == 0u) {
        return NULL;
    }
    return r->batch_state;
}

static int runner_batch_state_desc_init(
    litenpu_runner_t             *r,
    litenpu_runner_batch_state_t *bs)
{
    size_t    in_stride = 0u;
    size_t    out_stride = 0u;
    uintptr_t addr;
    uintptr_t aligned;

    if (r == NULL || bs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (bs->desc_base != NULL) {
        return LITENPU_OK;
    }
    if (!runner_desc_strides(r->num_inputs, r->num_outputs,
                             &in_stride, &out_stride) ||
        in_stride > (size_t)UINT32_MAX || out_stride > (size_t)UINT32_MAX) {
        return LITENPU_ERR_NO_MEM;
    }
    addr = (uintptr_t)(void *)(bs + 1);
    aligned = (addr + (uintptr_t)(LITENPU_RUNNER_BATCH_DESC_ALIGN - 1u)) &
              ~(uintptr_t)(LITENPU_RUNNER_BATCH_DESC_ALIGN - 1u);
    if (aligned < addr) {
        return LITENPU_ERR_NO_MEM;
    }
    bs->in_stride  = (uint32_t)in_stride;
    bs->out_stride = (uint32_t)out_stride;
    bs->desc_base  = (uint8_t *)aligned;
    return LITENPU_OK;
}

static void runner_batch_item_desc_ptrs(
    const litenpu_runner_batch_state_t *bs,
    uint32_t                            idx,
    litenpu_runner_batch_item_t        *it)
{
    size_t   per = (size_t)bs->in_stride + (size_t)bs->out_stride;
    uint8_t *p   = bs->desc_base + ((size_t)idx * per);
    it->ins  = (litenpu_runner_in_t *)(void *)p;
    it->outs = (litenpu_runner_out_t *)(void *)(p + bs->in_stride);
}

static bool runner_batch_slice_slot_sig_eq(
    const runner_batch_slice_slot_sig_t *a,
    const runner_batch_slice_slot_sig_t *b)
{
    return (a->slot_bo == b->slot_bo &&
            a->root == b->root &&
            a->host_ptr == b->host_ptr &&
            a->owner_dev == b->owner_dev &&
            a->dev_addr == b->dev_addr &&
            a->size_bytes == b->size_bytes &&
            a->sub_offset == b->sub_offset &&
            a->base == b->base &&
            a->stride == b->stride &&
            a->item_off == b->item_off &&
            a->wss_bo_size == b->wss_bo_size &&
            a->wss_alloc == b->wss_alloc &&
            a->wss_plan_size == b->wss_plan_size &&
            a->root_generation == b->root_generation &&
            a->wss_bo_generation == b->wss_bo_generation &&
            a->copies == b->copies &&
            a->ms_owner_class == b->ms_owner_class &&
            a->ms_space_id == b->ms_space_id &&
            a->ms_layout_onchip == b->ms_layout_onchip &&
            a->wss_space_id == b->wss_space_id &&
            a->wss_reserved1 == b->wss_reserved1 &&
            a->wss_layout_onchip == b->wss_layout_onchip &&
            a->root_space_id == b->root_space_id &&
            a->root_partition == b->root_partition &&
            a->root_slot_index == b->root_slot_index &&
            a->shared_parent == b->shared_parent &&
            a->slice_active == b->slice_active);
}

static bool runner_batch_slice_sig_eq(
    const runner_batch_slice_sig_t *a,
    const runner_batch_slice_sig_t *b)
{
    uint32_t i;

    if (a == NULL || b == NULL || a->valid == 0u || b->valid == 0u ||
        a->model != b->model || a->ws != b->ws ||
        a->ws_mutation_generation != b->ws_mutation_generation ||
        a->slot_count != b->slot_count ||
        a->onchip_fallback_mask != b->onchip_fallback_mask ||
        a->onchip_fallback_slot_bytes != b->onchip_fallback_slot_bytes ||
        a->onchip_fallback_bytes != b->onchip_fallback_bytes ||
        a->onchip_ddr_fallback != b->onchip_ddr_fallback ||
        a->allow_onchip_ddr_fallback != b->allow_onchip_ddr_fallback ||
        a->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    for (i = 0u; i < a->slot_count; ++i) {
        if (!runner_batch_slice_slot_sig_eq(&a->slots[i], &b->slots[i])) {
            return false;
        }
    }
    return true;
}

static int runner_batch_slice_sig_build(
    const litenpu_runner_t *r,
    runner_batch_slice_sig_t *out)
{
    const litenpu_rt_model_t     *rt;
    const litenpu_rt_workspace_t *ws;
    litenpu_rt_batch_view_t       v;
    uint32_t                      slot_count;
    uint32_t                      i;

    if (r == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rt = r->rt_model;
    ws = r->ws;
    if (rt == NULL || ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_rt_workspace_batch_view_get(rt, ws, &v);
    if (v.workspace_model != rt || !v.workspace_initialized) {
        return LITENPU_ERR_INVALID_ARG;
    }
    slot_count = v.slot_count;
    if (slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS ||
        v.workspace_slot_count < slot_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    out->model                         = rt;
    out->ws                            = ws;
    out->ws_mutation_generation        = v.mutation_generation;
    out->slot_count                    = slot_count;
    out->onchip_fallback_mask          = v.onchip_fallback_mask;
    out->onchip_fallback_slot_bytes    = v.onchip_fallback_slot_bytes;
    out->onchip_fallback_bytes         = v.onchip_fallback_bytes;
    out->onchip_ddr_fallback           = v.onchip_ddr_fallback;
    out->allow_onchip_ddr_fallback     = v.allow_onchip_ddr_fallback;
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t          *ms = litenpu_rt_model_get_slot(rt, i);
        const litenpu_rt_slot_t          *wss = litenpu_rt_workspace_get_slot(ws, i);
        runner_batch_slice_slot_sig_t    *s = &out->slots[i];
        litenpu_bo_t                     *root;
        uint64_t                          base = 0ULL;
        uint64_t                          stride = 0ULL;
        uint64_t                          item_off = 0ULL;
        bool                              shared_parent = false;
        int                               grc;

        if (ms == NULL || wss == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        s->ms_owner_class  = ms->owner_class;
        s->ms_space_id     = ms->space_id;
        s->ms_layout_onchip = ms->layout_onchip;
        s->wss_space_id    = wss->space_id;
        s->wss_reserved1   = wss->reserved1;
        s->wss_layout_onchip = wss->layout_onchip;
        s->wss_bo_generation = wss->bo_generation;
        s->wss_plan_size   = wss->plan_size_bytes;
        s->wss_bo_size     = wss->bo_size_bytes;
        s->wss_alloc       = wss->alloc_bytes;
        s->copies          = ms->copies;
        s->slot_bo         = wss->bo;
        if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
            wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
            s->slice_active = 0u;
            continue;
        }
        root = litenpu_rt_slot_bo(rt, ws, i);
        if (root == NULL || root->in_use == 0u ||
            runner_async_bo_skip_host_sync(root) || root->host_ptr == NULL) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        grc = runner_ws_slice_geometry(r, i, v.slot_count,
                                       v.onchip_fallback_slot_bytes,
                                       &base, &stride, &item_off,
                                       &shared_parent);
        if (grc != LITENPU_OK) {
            return grc;
        }
        if (shared_parent && root->is_subview != 0u && root->parent != NULL) {
            root = root->parent;
            if (root->in_use == 0u ||
                runner_async_bo_skip_host_sync(root) || root->host_ptr == NULL) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
        }
        s->root             = root;
        s->host_ptr         = root->host_ptr;
        s->owner_dev        = root->owner_dev;
        s->dev_addr         = root->dev_addr;
        s->size_bytes       = root->size_bytes;
        s->sub_offset       = root->sub_offset;
        s->root_generation  = root->generation;
        s->root_space_id    = root->space_id;
        s->root_partition   = root->partition;
        s->root_slot_index  = root->slot_index;
        s->base             = base;
        s->stride           = stride;
        s->item_off         = item_off;
        s->shared_parent    = shared_parent ? 1u : 0u;
        s->slice_active     = 1u;
    }
    out->valid = 1u;
    return LITENPU_OK;
}

static bool runner_batch_slices_signature_valid(
    const litenpu_runner_t             *r,
    const litenpu_runner_batch_state_t *bs)
{
    const litenpu_rt_workspace_t *ws;
    runner_batch_slice_sig_t      cur;
    uint32_t                      epoch_before = 0u;

    if (r == NULL || bs == NULL || bs->slices_ready == 0u ||
        bs->slices_achieved == 0u || bs->slice_sig.valid == 0u) {
        return false;
    }
    ws = r->ws;
    if (r->dev != NULL) {
        epoch_before = litenpu_dev_bo_epoch_load(r->dev);
    }
    /* Fast path: workspace roots/windows only change on slice growth/demotion
     * (mutation generation) or BO reincarnation (device bo_epoch). Avoid a
     * full per-slot geometry snapshot rebuild on every warm batch item. */
    if (r->dev != NULL && ws != NULL && r->rt_model != NULL &&
        bs->slice_epoch_valid != 0u &&
        bs->slice_dev_epoch == epoch_before &&
        bs->slice_sig.model == r->rt_model &&
        bs->slice_sig.ws == ws) {
        litenpu_rt_batch_view_t v;

        litenpu_rt_workspace_batch_view_get(r->rt_model, ws, &v);
        if (bs->slice_sig.ws_mutation_generation == v.mutation_generation &&
            bs->slice_sig.slot_count == v.slot_count &&
            bs->slice_sig.onchip_fallback_mask == v.onchip_fallback_mask &&
            bs->slice_sig.onchip_fallback_slot_bytes ==
                v.onchip_fallback_slot_bytes &&
            bs->slice_sig.onchip_fallback_bytes == v.onchip_fallback_bytes &&
            bs->slice_sig.onchip_ddr_fallback == v.onchip_ddr_fallback &&
            bs->slice_sig.allow_onchip_ddr_fallback ==
                v.allow_onchip_ddr_fallback) {
            return true;
        }
    }
    if (runner_batch_slice_sig_build(r, &cur) != LITENPU_OK) {
        return false;
    }
    if (!runner_batch_slice_sig_eq(&cur, &bs->slice_sig)) {
        return false;
    }
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(r->dev, 4u);
    {
        litenpu_runner_batch_state_t *mbs =
            (litenpu_runner_batch_state_t *)(uintptr_t)bs;
        /* Publish the pre-build snapshot: a bump during validation forces rescan. */
        mbs->slice_dev_epoch = epoch_before;
        mbs->slice_epoch_valid = (r->dev != NULL) ? 1u : 0u;
    }
    return true;
}

static void runner_batch_slice_state_reset(litenpu_runner_batch_state_t *bs)
{
    if (bs == NULL) {
        return;
    }
    bs->slices_ready    = 0u;
    bs->slices_achieved = 0u;
    bs->slice_dev_epoch = 0u;
    bs->slice_epoch_valid = 0u;
    litenpu_drv_memzero(&bs->slice_sig, sizeof(bs->slice_sig));
    litenpu_drv_memzero(bs->slice_bos, sizeof(bs->slice_bos));
}

static bool runner_batch_any_active(const litenpu_runner_t *r)
{
    litenpu_runner_batch_state_t *bs;

    if (r == NULL) {
        return false;
    }
    bs = runner_batch_state_get((litenpu_runner_t *)(uintptr_t)r);
    return (bs != NULL && (bs->batch_active != 0u || bs->active_count != 0u));
}

void runner_batch_state_recover(litenpu_runner_t *r)
{
    litenpu_runner_batch_state_t *bs;

    if (r == NULL) {
        return;
    }
    bs = runner_batch_state_get(r);
    if (bs == NULL || bs->batch_active != 0u || bs->active_count != 0u) {
        return;
    }
    runner_batch_slice_state_reset(bs);
}

static bool runner_batch_work_active(
    const litenpu_runner_t             *r,
    const litenpu_runner_batch_state_t *bs)
{
    runner_async_hdr_t *hdr;

    if (r == NULL) {
        return true;
    }
    if (bs != NULL && (bs->batch_active != 0u || bs->active_count != 0u)) {
        return true;
    }
    if (r->async_active || r->async_submitted) {
        return true;
    }
    hdr = runner_async_state_get(r);
    return (hdr != NULL && runner_async_slot_any_active(r, hdr));
}

static int runner_batch_build_slice_views(
    litenpu_runner_t             *r,
    litenpu_runner_batch_state_t *bs,
    uint32_t                      want_slices)
{
    uint32_t epoch_before = 0u;
    uint32_t i;
    uint32_t item;
    uint64_t fallback_slot_bytes = 0ULL;
    int      rc;

    if (r == NULL || bs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (want_slices == 0u) {
        want_slices = 1u;
    }
    if (want_slices > (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        want_slices = (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
    }
    if (r->ws == NULL || r->rt_model == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bs->slices_ready != 0u && bs->slice_sig.valid != 0u &&
        bs->slices_achieved >= want_slices &&
        runner_batch_slices_signature_valid(r, bs)) {
        return LITENPU_OK;
    }
    if (runner_batch_work_active(r, bs)) {
        return LITENPU_ERR_BUSY;
    }
    runner_batch_slice_state_reset(bs);
    rc = litenpu_rt_workspace_grow_slices(r->ws, want_slices);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_rt_workspace_build_binding_table(r->rt_model, r->ws,
                                                  &r->bindings);
    if (rc != LITENPU_OK) {
        return rc;
    }
    runner_bindings_mark_synced(r);
    /* Grow/binding setup above is complete; snapshot before scanning roots/views. */
    if (r->dev != NULL) {
        epoch_before = litenpu_dev_bo_epoch_load(r->dev);
    }
    uint32_t slot_count = litenpu_rt_model_slot_count(r->rt_model);
    fallback_slot_bytes =
        litenpu_rt_workspace_get_onchip_fallback_slot_bytes(r->ws);
    for (i = 0u; i < slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(r->rt_model, i);
        const litenpu_rt_slot_t *wss = litenpu_rt_workspace_get_slot(r->ws, i);
        litenpu_bo_t            *root;
        uint64_t                 base;
        uint64_t                 stride;
        uint64_t                 item_off = 0ULL;
        bool                     shared_parent = false;
        int                      grc;

        if (ms == NULL || wss == NULL) {
            rc = LITENPU_ERR_BAD_PLAN;
            goto fail;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
            wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
            continue;
        }
        grc = runner_ws_slice_geometry(r, i, slot_count,
                                       fallback_slot_bytes,
                                       &base, &stride, &item_off,
                                       &shared_parent);
        if (grc != LITENPU_OK) {
            rc = grc;
            goto fail;
        }
        root = litenpu_rt_slot_bo(r->rt_model, r->ws, i);
        if (root == NULL || root->in_use == 0u) {
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto fail;
        }
        if (shared_parent && root->is_subview != 0u &&
            root->parent != NULL) {
            root = root->parent;
            if (root->in_use == 0u) {
                rc = LITENPU_ERR_UNSUPPORTED_OP;
                goto fail;
            }
        }
        if (runner_async_bo_skip_host_sync(root) || root->host_ptr == NULL) {
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto fail;
        }
        for (item = 0u; item < want_slices; ++item) {
            litenpu_bo_t *v = &bs->slice_bos[item][i];
            uint64_t      off;

            if ((uint64_t)item > (UINT64_MAX / stride)) {
                rc = LITENPU_ERR_BOUNDS;
                goto fail;
            }
            off = (uint64_t)item * stride;
            if (off > (UINT64_MAX - item_off)) {
                rc = LITENPU_ERR_BOUNDS;
                goto fail;
            }
            off += item_off;
            if (off > root->size_bytes ||
                base > (root->size_bytes - off)) {
                rc = LITENPU_ERR_BOUNDS;
                goto fail;
            }
            litenpu_drv_memzero(v, sizeof(*v));
            v->dev_addr    = root->dev_addr + off;
            v->size_bytes  = base;
            v->alloc_bytes = base;
            v->sub_offset  = root->sub_offset + off;
            v->host_ptr    = (void *)((uint8_t *)root->host_ptr + (size_t)off);
            v->parent      = shared_parent ? root : NULL;
            v->ref_count   = 1u;
            v->pin_count   = 0u;
            v->owner_core  = root->owner_core;
            v->generation  = root->generation;
            v->slot_index  = root->slot_index;
            v->partition   = root->partition;
            v->space_id    = root->space_id;
            v->is_subview  = shared_parent ? 1u : 0u;
            v->in_use      = 1u;
            v->is_imported = 0u;
            v->reserved    = (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE;
            v->owner_dev   = root->owner_dev;
            v->alloc_flags = root->alloc_flags;
            v->memory_kind = (uint8_t)litenpu_bo_memory_kind(root);
        }
    }
    rc = runner_batch_slice_sig_build(r, &bs->slice_sig);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(r->dev, 5u);
    /* Publish the pre-scan snapshot: a bump during build forces validation next call. */
    bs->slice_dev_epoch = epoch_before;
    bs->slice_epoch_valid = (r->dev != NULL) ? 1u : 0u;
    bs->slices_achieved = want_slices;
    bs->slices_ready    = 1u;
    return LITENPU_OK;
fail:
    runner_batch_slice_state_reset(bs);
    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
}

void litenpu_runner_batch_request_slices(litenpu_runner_t *runner, uint32_t want)
{
    if (runner == NULL) {
        return;
    }
    if (want > (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        want = (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
    }
    runner->batch_requested_slices = want;
}

static void runner_async_unpin_io(
    litenpu_runner_t          *r,
    const litenpu_runner_in_t *ins,
    const litenpu_runner_out_t *outs,
    uint32_t                  *in_pinned,
    uint32_t                  *out_pinned)
{
    if (out_pinned != NULL && *out_pinned > 0u && outs != NULL) {
        runner_unpin_outputs(r, outs, *out_pinned);
        *out_pinned = 0u;
    }
    if (in_pinned != NULL && *in_pinned > 0u && ins != NULL) {
        runner_unpin_inputs(r, ins, *in_pinned);
        *in_pinned = 0u;
    }
}

static void runner_async_unpin_active(litenpu_runner_t *r)
{
    if (r == NULL) {
        return;
    }
    runner_async_unpin_io(r, r->active_ins, r->active_outs,
                          &r->active_in_pinned, &r->active_out_pinned);
}

static void runner_async_clear_state(litenpu_runner_t *r)
{
    r->async_active         = false;
    r->async_submitted      = false;
    r->active_sync_output_bo = false;
    r->active_num_in        = 0u;
    r->active_num_out       = 0u;
    r->active_in_pinned      = 0u;
    r->active_out_pinned     = 0u;
    r->active_direct_in_bo   = NULL;
    r->active_direct_out_bo  = NULL;
}

static void runner_async_record_terminal(litenpu_runner_t *r, int32_t rc)
{
    if (r == NULL) {
        return;
    }
    r->async_completed_valid = true;
    r->async_completed_fence = r->active_fence;
    r->async_completed_rc    = rc;
    litenpu_drv_memzero(&r->async_completed_stats,
                        sizeof(r->async_completed_stats));
    runner_async_unpin_active(r);
    runner_async_clear_state(r);
}

static int runner_async_flush_outputs(
    litenpu_runner_t                  *r,
    const litenpu_rt_slot_overrides_t *overrides,
    litenpu_runner_out_t              *outs,
    uint32_t                           num_out,
    bool                               sync_output_bo,
    bool                               direct_out_active)
{
    int rc;

    rc = litenpu_exec_sync_workspace_ex(
        r->rt_model, r->ws, litenpu_rt_workspace_sync_state(r->ws),
        LITENPU_SYNC_FROM_DEV, overrides);
    if (rc == LITENPU_OK) {
        rc = runner_copy_outputs_from_workspace(r, outs, num_out,
                                                sync_output_bo,
                                                direct_out_active,
                                                overrides);
    }
    return rc;
}

static int runner_async_complete(
    litenpu_runner_t    *r,
    uint64_t             hw_cyc,
    uint64_t             stl_cyc,
    litenpu_run_stats_t *stats_out)
{
    litenpu_fence_t      fence = r->active_fence;
    uint32_t             num_out = r->active_num_out;
    litenpu_runner_out_t *outs = r->active_outs;
    bool                 sync_output_bo = r->active_sync_output_bo;
    bool                 direct_out_active = (r->active_direct_out_bo != NULL);
    litenpu_rt_slot_overrides_t overrides;
    litenpu_run_stats_t  local_stats;
    int                  rc;

    litenpu_rt_slot_overrides_init(&overrides);
    overrides.slot_bos[LITENPU_RUNNER_SLOT_INPUT]  = r->active_direct_in_bo;
    overrides.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = r->active_direct_out_bo;
    if (r->active_direct_in_bo != NULL && r->inputs != NULL) {
        overrides.slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
            (uint64_t)r->inputs[0].arena_offset;
        if (runner_async_bo_skip_host_sync(r->active_direct_in_bo)) {
            overrides.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
        }
    }
    if (r->active_direct_out_bo != NULL && r->outputs != NULL) {
        overrides.slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
            (uint64_t)r->outputs[0].arena_offset;
    }
    if (direct_out_active &&
        ((!sync_output_bo && r->caps.mem_is_device_local == 0u) ||
         runner_async_bo_skip_host_sync(r->active_direct_out_bo))) {
        overrides.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
    }
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));
    rc = runner_async_flush_outputs(r, &overrides, outs, num_out,
                                    sync_output_bo, direct_out_active);
    if (rc != LITENPU_OK) {
        runner_async_record_terminal(r, rc);
        return rc;
    }
    runner_build_stats(r, r->active_t0_us, hw_cyc, stl_cyc,
                       r->plan_info.logical_ops, r->plan_info.padded_ops,
                       &local_stats);
    r->async_completed_valid = true;
    r->async_completed_fence = fence;
    r->async_completed_stats = local_stats;
    r->async_completed_rc    = LITENPU_OK;
    if (stats_out != NULL) {
        *stats_out = local_stats;
    }
    runner_async_unpin_active(r);
    runner_async_clear_state(r);
    return LITENPU_OK;
}

void runner_async_destroy_wait(litenpu_runner_t *r)
{
    litenpu_fence_t fence;
    uint32_t        slice_ms;

    if (r == NULL || !r->async_active) {
        return;
    }
    if (!r->async_submitted || r->dev == NULL ||
        r->active_fence.job_id == 0ULL) {
        /* Prepared but never submitted: no DMA can reference BOs. */
        runner_async_unpin_active(r);
        runner_async_clear_state(r);
        return;
    }
    fence = r->active_fence;
    slice_ms = (r->cfg.timeout_ms != 0u &&
                r->cfg.timeout_ms < (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS)
        ? r->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS;

    /* Retire queued/deferred work deterministically without waiting for ring slots. */
    if (litenpu_sched_cancel(r->dev, fence) == LITENPU_OK) {
        int prc = litenpu_poll(r->dev, fence);
        if (prc == LITENPU_POLL_DONE) {
            (void)runner_async_complete(r, 0ULL, 0ULL, NULL);
            return;
        }
        if (prc != LITENPU_POLL_PENDING && prc < 0) {
            runner_async_record_terminal(r, prc);
            return;
        }
    }

    /*
     * Destroy must never release BO pins/workspace while DMA may still touch them.
     * Loop bounded wait/poll slices until the scheduler reports a terminal
     * completion/fault/cancel/reset; the scheduler watchdog automatically
     * soft-resets and drains a stalled core on timeout. Normal wait/poll callers
     * keep their timeout semantics (timeout retains pending state and pins).
     */
    for (;;) {
        uint64_t hw_cyc = 0ULL;
        uint64_t stl_cyc = 0ULL;
        int wrc = litenpu_wait_with_stats(r->dev, fence, slice_ms,
                                          &hw_cyc, &stl_cyc);
        int prc;

        if (wrc == LITENPU_OK) {
            (void)runner_async_complete(r, hw_cyc, stl_cyc, NULL);
            return;
        }
        prc = litenpu_poll(r->dev, fence);
        if (prc == LITENPU_POLL_PENDING) {
            continue;
        }
        if (prc == LITENPU_POLL_DONE) {
            (void)runner_async_complete(r, 0ULL, 0ULL, NULL);
            return;
        }
        runner_async_record_terminal(r, prc);
        return;
    }
}

/* Async Execution (Pure-HW Single Segment) ----------------------------------------------------- */

static int runner_prepare_async_single(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    const uint8_t *templates = NULL;
    uint32_t       templates_len = 0u;
    litenpu_template_key_cache_t tkey;
    bool           coherent_io;
    bool           direct_in = false;
    bool           direct_out = false;
    bool           direct_active = false;
    litenpu_rt_slot_overrides_t overrides;
    litenpu_binding_table_t effective_bindings;
    litenpu_rt_hot_view_t hot_view;
    const lp_loaded_package_t *loaded;
    uint64_t       t0;
    uint32_t       i;
    uint32_t       kg_cap;
    int            rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner_model_has_state_inout(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL ||
        runner->active_ins == NULL || runner->active_outs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!litenpu_rt_hot_view_get_bindings(runner->rt_model, runner->ws,
                                          runner->bindings_cache_valid != 0u,
                                          runner->bindings_cache_mutation,
                                          runner->bindings_cache_version,
                                          runner->bindings_cache_bo_epoch,
                                          &hot_view)) {
        rc = runner_sync_workspace_bindings(runner);
        if (rc != LITENPU_OK) {
            return rc;
        }
        litenpu_rt_hot_view_get(runner->rt_model, runner->ws, &hot_view);
    }
    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    litenpu_rt_slot_overrides_init(&overrides);
    runner_plan_direct_overrides(runner, inputs, prepack_bindings,
                                 num_inputs, outputs,
                                 num_outputs, coherent_io, &overrides,
                                 &direct_in, &direct_out, &hot_view);
    direct_active = litenpu_rt_slot_overrides_any(&overrides);
    (void)slot_idx; /* Single production workspace slot (num_arena_slots == 1). */
    t0 = runner_now_us(runner->dev);

    for (i = 0u; i < num_inputs; ++i) {
        runner->active_ins[i] = inputs[i];
    }
    for (i = 0u; i < num_outputs; ++i) {
        runner->active_outs[i] = outputs[i];
    }
    runner->active_num_in     = num_inputs;
    runner->active_num_out    = num_outputs;
    runner->active_in_pinned  = 0u;
    runner->active_out_pinned = 0u;
    runner->active_direct_in_bo  = NULL;
    runner->active_direct_out_bo = NULL;

    rc = runner_pin_inputs(runner, inputs, num_inputs,
                           &runner->active_in_pinned);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    rc = runner_pin_outputs(runner, outputs, num_outputs,
                            &runner->active_out_pinned);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, outputs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            runner_async_unpin_active(runner);
            runner->active_num_in  = 0u;
            runner->active_num_out = 0u;
            return rc;
        }
    }
    rc = runner_copy_inputs_to_workspace(runner, inputs, prepack_bindings,
                                         num_inputs,
                                         true, direct_in, &overrides, NULL);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_in) {
        rc = runner_sync_direct_input(runner, &overrides, inputs, num_inputs,
                                      coherent_io);
        if (rc != LITENPU_OK) {
            runner_async_unpin_active(runner);
            runner->active_num_in  = 0u;
            runner->active_num_out = 0u;
            return rc;
        }
    }
    kg_cap = runner_kg_capacity(runner);
    loaded = hot_view.loaded;
    rc = runner_get_templates_slice(runner, loaded, &overrides, 0u,
                                    &templates, &templates_len,
                                    (kg_cap > 0u) ? &tkey : NULL, &hot_view);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_active) {
        rc = runner_get_binding_table_cached(runner, &overrides,
                                             &effective_bindings, &hot_view);
    } else {
        effective_bindings = runner->bindings;
        rc = LITENPU_OK;
    }
    if (rc == LITENPU_OK) {
        litenpu_kernel_graph_key_t key;
        uint32_t                   handle_in = 0u;
        lp_reloc_binding_reloc_t  *uapi_reloc_buf = NULL;
        uint32_t                   uapi_reloc_cap = 0u;

        if (kg_cap > 0u) {
            rc = runner_kernel_key_build(runner, loaded, templates,
                                         templates_len,
                                         runner->plan_info.first_segment_offset_bytes,
                                         runner->plan_info.first_segment_bytes,
                                         (uint32_t)effective_bindings.valid_mask,
                                         &runner->kg_cache[0], &tkey, &key);
            if (rc == LITENPU_OK) {
                handle_in = runner_kg_prepare_active(runner, &key, &tkey);
            }
        } else {
            /* No kernel graph cache: skip key/CRC; release any uncached handle. */
            handle_in = runner_kg_prepare_active(runner, NULL, NULL);
        }
        if (rc == LITENPU_OK) {
            if (runner->has_width64_reloc != 0u) {
                uapi_reloc_buf = runner_kernel_reloc_scratch(runner,
                                                             &uapi_reloc_cap);
            }
            rc = litenpu_exec_build_hw_graph_cached(runner->rt_model,
                                                    templates,
                                                    templates_len,
                                                    &effective_bindings,
                                                    uapi_reloc_buf,
                                                    uapi_reloc_cap,
                                                    &runner->active_graph);
            if (rc == LITENPU_OK) {
                runner->active_graph.kernel_graph_handle = handle_in;
            }
        }
    }
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }

    req_out->slot_idx        = 0u;
    req_out->core_id         = runner->effective_core;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out =
        ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u) &&
        !(direct_out &&
          runner_async_bo_skip_host_sync(
              overrides.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT]));
    req_out->out_copy_mask   = (num_outputs == 1u)
        ? (uint32_t)LITENPU_RUNNER_OUT_MASK_ONE
        : (uint32_t)LITENPU_RUNNER_OUT_MASK_ALL;
    if (num_outputs > 0u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
    }
    req_out->prepared_graph    = &runner->active_graph;
    req_out->prepared_bindings = effective_bindings;

    runner->active_direct_in_bo  = overrides.slot_bos[LITENPU_RUNNER_SLOT_INPUT];
    runner->active_direct_out_bo = overrides.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT];
    runner->async_active           = true;
    runner->async_submitted        = false;
    runner->active_sync_output_bo  = req_out->sync_direct_out;
    runner->async_completed_valid  = false;
    runner->async_completed_rc     = LITENPU_OK;
    runner->active_core_id         = runner->effective_core;
    runner->active_t0_us           = t0;
    litenpu_drv_memzero(&runner->active_fence, sizeof(runner->active_fence));
    return LITENPU_OK;
}

static void runner_abort_prepared_async_single(litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return;
    }
    if (!runner->async_active || runner->async_submitted) {
        return;
    }
    runner_async_unpin_active(runner);
    runner_async_clear_state(runner);
}

/* Kernel Batch Item Preparation / Finish / Abort ----------------------------------------------- */

static void runner_batch_item_unpin(
    litenpu_runner_t            *r,
    litenpu_runner_batch_item_t *it)
{
    if (r == NULL || it == NULL) {
        return;
    }
    runner_async_unpin_io(r, it->ins, it->outs,
                          &it->in_pinned, &it->out_pinned);
}

uint32_t litenpu_runner_batch_capacity(const litenpu_runner_t *runner)
{
    if (runner == NULL || runner->batch_state == NULL ||
        !runner_batch_supported_model(runner) ||
        runner_batch_state_bytes(runner) == 0u) {
        return 1u;
    }
    {
        const litenpu_runner_batch_state_t *bs =
            runner_batch_state_get((litenpu_runner_t *)(uintptr_t)runner);
        if (bs != NULL && bs->slices_ready != 0u &&
            bs->slices_achieved > 0u) {
            if (runner_batch_slices_signature_valid(runner, bs)) {
                return bs->slices_achieved;
            }
            return (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
        }
    }
    return (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
}

int ltr_runner_prepare_batch_item_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    const uint8_t                *templates = NULL;
    uint32_t                      templates_len = 0u;
    litenpu_template_key_cache_t  tkey;
    bool                          coherent_io;
    bool                          direct_in = false;
    bool                          direct_out = false;
    litenpu_rt_slot_overrides_t   direct_ov;
    litenpu_rt_slot_overrides_t   merged;
    litenpu_runner_batch_state_t *bs;
    litenpu_runner_batch_item_t  *it;
    litenpu_rt_hot_view_t         hot_view;
    uint64_t                      t0;
    uint32_t                      i;
    uint32_t                      kg_entry_idx = 0u;
    uint8_t                       kg_entry_new = 0u;
    bool                          kg_entry_reserved = false;
    int                           rc;
    uint32_t kg_cap;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    if (slot_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner_model_has_state_inout(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bs = runner_batch_state_get(runner);
    if (bs == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->async_active && bs->batch_active == 0u) {
        return LITENPU_ERR_BUSY;
    }
    it = &bs->items[slot_idx];
    if (it->active != 0u) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_sync_workspace_bindings(runner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_batch_state_desc_init(runner, bs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_drv_memzero(it, sizeof(*it));
    runner_batch_item_desc_ptrs(bs, slot_idx, it);

    {
        uint32_t want_slices = slot_idx + 1u;
        if (runner->batch_requested_slices > want_slices) {
            want_slices = runner->batch_requested_slices;
        }
        runner->batch_requested_slices = 0u;
        rc = runner_batch_build_slice_views(runner, bs, want_slices);
    }
    if (rc != LITENPU_OK) {
        litenpu_drv_memzero(it, sizeof(*it));
        return rc;
    }
    if (bs->slices_achieved == 0u || slot_idx >= bs->slices_achieved) {
        litenpu_drv_memzero(it, sizeof(*it));
        return LITENPU_ERR_NO_MEM;
    }

    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    litenpu_drv_memzero(&direct_ov, sizeof(direct_ov));
    litenpu_drv_memzero(&merged, sizeof(merged));
    litenpu_rt_hot_view_get(runner->rt_model, runner->ws, &hot_view);
    runner_plan_direct_overrides(runner, inputs, prepack_bindings,
                                 num_inputs, outputs,
                                 num_outputs, coherent_io, &direct_ov,
                                 &direct_in, &direct_out, &hot_view);
    t0 = runner_now_us(runner->dev);

    for (i = 0u; i < num_inputs; ++i) {
        it->ins[i] = inputs[i];
    }
    for (i = 0u; i < num_outputs; ++i) {
        it->outs[i] = outputs[i];
    }
    it->num_in  = num_inputs;
    it->num_out = num_outputs;

    rc = runner_pin_inputs(runner, it->ins, num_inputs, &it->in_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    rc = runner_pin_outputs(runner, it->outs, num_outputs, &it->out_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, outputs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }

    merged = direct_ov;
    {
        uint32_t slot_count = hot_view.model_slot_count;
        for (i = 0u; i < slot_count; ++i) {
            if (bs->slice_bos[slot_idx][i].in_use != 0u &&
            merged.slot_bos[i] == NULL) {
            merged.slot_bos[i]     = &bs->slice_bos[slot_idx][i];
            merged.slot_offsets[i] = 0ULL;
            if (i < 32u) {
                merged.no_pin_mask |= (1u << i);
            }
            }
        }
    }
    if (direct_in &&
        runner_async_bo_skip_host_sync(direct_ov.slot_bos[LITENPU_RUNNER_SLOT_INPUT])) {
        merged.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
    }
    if (direct_out &&
        runner_async_bo_skip_host_sync(direct_ov.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT])) {
        merged.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
    }
    it->overrides      = merged;
    it->direct_in_bo   = direct_in ? direct_ov.slot_bos[LITENPU_RUNNER_SLOT_INPUT] : NULL;
    it->direct_out_bo  = direct_out ? direct_ov.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] : NULL;

    rc = runner_copy_inputs_to_workspace(runner, inputs, prepack_bindings,
                                         num_inputs,
                                         true, direct_in, &it->overrides, NULL);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_in) {
        rc = runner_sync_direct_input(runner, &it->overrides, inputs,
                                      num_inputs, coherent_io);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }
    kg_cap = runner_kg_capacity(runner);
    rc = runner_get_templates_slice(runner, hot_view.loaded,
                                    &it->overrides, slot_idx,
                                    &templates, &templates_len,
                                    (kg_cap > 0u) ? &tkey : NULL, &hot_view);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    rc = runner_get_binding_table_cached(runner, &it->overrides,
                                         &it->bindings, &hot_view);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    {
        uint32_t handle_in = 0u;
        lp_reloc_binding_reloc_t *uapi_reloc_buf = NULL;
        uint32_t uapi_reloc_cap = 0u;

        if (kg_cap > 0u) {
            rc = runner_kg_prepare_prepared(runner, templates, templates_len,
                                            (uint32_t)it->bindings.valid_mask,
                                            &tkey, &handle_in,
                                            &kg_entry_idx, &kg_entry_new);
            if (rc != LITENPU_OK) {
                goto fail;
            }
            kg_entry_reserved = true;
        } else {
            handle_in = runner_kg_prepare_active(runner, NULL, NULL);
        }
        if (runner->has_width64_reloc != 0u) {
            uapi_reloc_buf = runner_kernel_reloc_scratch(runner, &uapi_reloc_cap);
        }
        rc = litenpu_exec_build_hw_graph_cached(runner->rt_model,
                                                templates, templates_len,
                                                &it->bindings,
                                                uapi_reloc_buf, uapi_reloc_cap,
                                                &it->graph);
        if (rc != LITENPU_OK) {
            goto fail;
        }
        it->graph.kernel_graph_handle = handle_in;
        if (kg_cap > 0u &&
            runner_has_kernel_ops(runner->dev)) {
            rc = runner_kg_ensure_prepared_graph(runner, &it->graph,
                                                 kg_entry_idx);
            if (rc != LITENPU_OK) {
                kg_entry_reserved = false;
                goto fail;
            }
            it->kg_entry_idx   = kg_entry_idx;
            it->kg_entry_new   = kg_entry_new;
        }
    }

    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }

    it->t0_us           = t0;
    it->sync_direct_out =
        (((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u) &&
         !(direct_out && runner_async_bo_skip_host_sync(it->direct_out_bo)))
            ? 1u : 0u;
    it->active          = 1u;
    bs->batch_active    = 1u;
    bs->active_count   += 1u;
    runner->async_active      = true;
    runner->async_submitted   = false;
    runner->async_completed_valid = false;
    runner->async_completed_rc    = LITENPU_OK;

    req_out->slot_idx        = slot_idx;
    req_out->core_id         = runner->effective_core;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out = it->sync_direct_out;
    req_out->out_copy_mask   = (num_outputs == 1u)
        ? (uint32_t)LITENPU_RUNNER_OUT_MASK_ONE
        : (uint32_t)LITENPU_RUNNER_OUT_MASK_ALL;
    if (num_outputs > 0u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
    }
    req_out->prepared_graph    = &it->graph;
    req_out->prepared_bindings = it->bindings;
    litenpu_drv_memzero(&req_out->fence, sizeof(req_out->fence));
    return LITENPU_OK;

fail:
    if (kg_entry_reserved && kg_entry_new != 0u) {
        litenpu_kernel_graph_entry_t *ke =
            runner_kg_prepared_entry_at(runner, kg_entry_idx);
        if (ke != NULL && ke->handle == 0u) {
            runner_kg_clear_prepared_entry(runner, kg_entry_idx);
        }
    }
    runner_batch_item_unpin(runner, it);
    litenpu_drv_memzero(it, sizeof(*it));
    if (bs->batch_active == 0u) {
        runner->async_active = false;
    }
    return rc;
}

int litenpu_runner_prepare_batch_item(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    return ltr_runner_prepare_batch_item_ex(runner, slot_idx, inputs, NULL,
                                            num_inputs, outputs, num_outputs,
                                            flags, req_out);
}

int litenpu_runner_finish_batch_item(
    litenpu_runner_t    *runner,
    uint32_t             slot_idx,
    uint64_t             hw_cyc,
    uint64_t             stl_cyc,
    litenpu_run_stats_t *stats_out)
{
    litenpu_runner_batch_state_t *bs;
    litenpu_runner_batch_item_t  *it;
    litenpu_run_stats_t           local_stats;
    int                           rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (slot_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bs = runner_batch_state_get(runner);
    if (bs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    it = &bs->items[slot_idx];
    if (it->active == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    rc = runner_async_flush_outputs(runner, &it->overrides, it->outs,
                                    it->num_out, it->sync_direct_out != 0u,
                                    it->direct_out_bo != NULL);
    if (rc == LITENPU_OK) {
        litenpu_drv_memzero(&local_stats, sizeof(local_stats));
        runner_build_stats(runner, it->t0_us, hw_cyc, stl_cyc,
                           runner->plan_info.logical_ops,
                           runner->plan_info.padded_ops,
                           &local_stats);
        if (stats_out != NULL) {
            *stats_out = local_stats;
        }
    }
    runner_batch_item_unpin(runner, it);
    litenpu_drv_memzero(it, sizeof(*it));
    if (bs->active_count > 0u) {
        bs->active_count -= 1u;
    }
    if (bs->active_count == 0u) {
        bs->batch_active = 0u;
        runner->async_active    = false;
        runner->async_submitted = false;
    }
    return rc;
}

void litenpu_runner_abort_batch_all(litenpu_runner_t *runner)
{
    litenpu_runner_batch_state_t *bs;
    uint32_t                      i;

    if (runner == NULL) {
        return;
    }
    bs = runner_batch_state_get(runner);
    if (bs == NULL || bs->batch_active == 0u) {
        return;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS; ++i) {
        litenpu_runner_batch_item_t *it = &bs->items[i];
        if (it->active != 0u) {
            runner_batch_item_unpin(runner, it);
            litenpu_drv_memzero(it, sizeof(*it));
        }
    }
    bs->active_count  = 0u;
    bs->batch_active  = 0u;
    runner->batch_requested_slices = 0u;
    runner->async_active        = false;
    runner->async_submitted     = false;
    runner->active_num_in       = 0u;
    runner->active_num_out      = 0u;
    runner->active_in_pinned    = 0u;
    runner->active_out_pinned   = 0u;
    runner->active_direct_in_bo = NULL;
    runner->active_direct_out_bo = NULL;
    runner->active_sync_output_bo = false;
}

static int runner_submit_async_single(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    litenpu_submit_opts_t opts;
    litenpu_fence_t       fence;
    int                   rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_prepare_async_single(runner, slot_idx, inputs,
                                     prepack_bindings, num_inputs,
                                     outputs, num_outputs, flags, req_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = runner->effective_core;
    opts.flags          = (uint32_t)LITENPU_SUBMIT_FLAG_KEEP_BASES;
    litenpu_drv_memzero(&fence, sizeof(fence));
    rc = litenpu_submit_graph(runner->dev, &runner->active_graph,
                              &req_out->prepared_bindings, &opts, &fence);
    runner_kg_active_submit_result(runner, rc);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner_async_clear_state(runner);
        req_out->active = false;
        return rc;
    }
    runner->active_fence     = fence;
    runner->async_submitted  = true;
    runner->active_core_id   = fence.core_id;
    req_out->fence           = fence;
    req_out->core_id         = fence.core_id;
    req_out->active          = true;
    return LITENPU_OK;
}

static int runner_poll_async_single(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    int rc;

    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner->async_active) {
        if (runner->async_completed_valid &&
            runner->async_completed_fence.job_id == req->fence.job_id) {
            if (runner->async_completed_rc != LITENPU_OK) {
                return runner->async_completed_rc;
            }
            return LITENPU_POLL_DONE;
        }
        if (!req->active) {
            return LITENPU_POLL_DONE;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!runner->async_submitted) {
        return LITENPU_POLL_PENDING;
    }
    rc = litenpu_poll(runner->dev, runner->active_fence);
    if (rc == LITENPU_POLL_PENDING) {
        return LITENPU_POLL_PENDING;
    }
    if (rc < 0) {
        runner_async_record_terminal(runner, rc);
        req->active = false;
        return rc;
    }
    {
        uint64_t hw_cyc = 0ULL;
        uint64_t stl_cyc = 0ULL;
        if (runner->dev != NULL && runner->dev->ops != NULL &&
            runner->dev->ops->reg_read32 != NULL) {
            hw_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, runner->active_core_id,
                LITENPU_REG_PERF_CYCLES);
            stl_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, runner->active_core_id,
                LITENPU_REG_PERF_STALL_CYCLES);
        }
        rc = runner_async_complete(runner, hw_cyc, stl_cyc, NULL);
        req->active = false;
        return (rc == LITENPU_OK) ? LITENPU_POLL_DONE : rc;
    }
}

static int runner_finish_async_single(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    int rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner->async_active) {
        if (runner->async_completed_valid &&
            runner->async_completed_fence.job_id == req->fence.job_id) {
            if (runner->async_completed_rc != LITENPU_OK) {
                return runner->async_completed_rc;
            }
            if (stats_out != NULL) {
                *stats_out = runner->async_completed_stats;
            }
            runner->async_completed_valid = false;
            return LITENPU_OK;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!req->active) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_async_complete(runner, hw_cyc, stl_cyc, stats_out);
    req->active = false;
    return rc;
}

static int runner_wait_async_single(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    uint64_t hw_cyc = 0ULL;
    uint64_t stl_cyc = 0ULL;
    uint32_t timeout_ms;
    int      rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner->async_active) {
        if (runner->async_completed_valid &&
            runner->async_completed_fence.job_id == req->fence.job_id) {
            if (runner->async_completed_rc != LITENPU_OK) {
                return runner->async_completed_rc;
            }
            if (stats_out != NULL) {
                *stats_out = runner->async_completed_stats;
            }
            runner->async_completed_valid = false;
            return LITENPU_OK;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!req->active || !runner->async_submitted) {
        return LITENPU_ERR_INVALID_ARG;
    }
    timeout_ms = (runner->cfg.timeout_ms != 0u)
        ? runner->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    rc = litenpu_wait_with_stats(runner->dev, runner->active_fence,
                                 timeout_ms, &hw_cyc, &stl_cyc);
    if (rc == LITENPU_ERR_HAL_TIMEOUT) {
        /* Timeout keeps active request and BO pins; retry wait/poll remains valid. */
        return rc;
    }
    if (rc != LITENPU_OK) {
        runner_async_record_terminal(runner, rc);
        req->active = false;
        return rc;
    }
    rc = runner_async_complete(runner, hw_cyc, stl_cyc, stats_out);
    req->active = false;
    return rc;
}

/* Multi-Slot Async State Helpers (non-kernel / baremetal path) -------------------------------- */

static void runner_async_slot_unpin(litenpu_runner_t          *r,
                                    runner_async_slot_state_t *st)
{
    if (r == NULL || st == NULL) {
        return;
    }
    runner_async_unpin_io(r, st->ins, st->outs, &st->in_pinned,
                          &st->out_pinned);
}

static void runner_async_slot_clear_active(litenpu_runner_t          *r,
                                           runner_async_slot_state_t *st)
{
    if (st == NULL) {
        return;
    }
    runner_async_slot_unpin(r, st);
    st->active           = 0u;
    st->submitted        = 0u;
    st->kg_entry_new     = 0u;
    st->kg_entry_idx     = 0u;
    st->num_in           = 0u;
    st->num_out          = 0u;
    st->direct_in_bo     = NULL;
    st->direct_out_bo    = NULL;
    st->sync_direct_out  = 0u;
    st->core_id          = 0u;
    st->t0_us            = 0ULL;
    litenpu_drv_memzero(&st->fence, sizeof(st->fence));
    litenpu_drv_memzero(&st->overrides, sizeof(st->overrides));
    litenpu_drv_memzero(&st->bindings, sizeof(st->bindings));
    litenpu_drv_memzero(&st->graph, sizeof(st->graph));
    if (r != NULL) {
        runner_refresh_async_active(r);
    }
}

static void runner_async_record_terminal_multi(
    litenpu_runner_t          *r,
    runner_async_slot_state_t *st,
    int32_t                    rc)
{
    litenpu_fence_t fence;

    if (st == NULL) {
        return;
    }
    fence                  = st->fence;
    st->completed_valid    = 1u;
    st->completed_fence    = fence;
    st->completed_rc       = rc;
    litenpu_drv_memzero(&st->completed_stats, sizeof(st->completed_stats));
    runner_async_slot_clear_active(r, st);
}

static int runner_async_complete_multi(
    litenpu_runner_t          *r,
    runner_async_slot_state_t *st,
    uint64_t                   hw_cyc,
    uint64_t                   stl_cyc,
    litenpu_run_stats_t       *stats_out)
{
    litenpu_fence_t     fence;
    litenpu_run_stats_t local_stats;
    int                 rc;

    if (r == NULL || st == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fence = st->fence;
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));
    /* Coherent IO skips only the external output publish sync via
     * `skip_sync_mask`; internal workspace boundary syncs remain required. */
    rc = runner_async_flush_outputs(r, &st->overrides, st->outs,
                                    st->num_out, st->sync_direct_out != 0u,
                                    st->direct_out_bo != NULL);
    if (rc != LITENPU_OK) {
        runner_async_record_terminal_multi(r, st, rc);
        return rc;
    }
    runner_build_stats(r, st->t0_us, hw_cyc, stl_cyc,
                       r->plan_info.logical_ops, r->plan_info.padded_ops,
                       &local_stats);
    st->completed_valid = 1u;
    st->completed_fence = fence;
    st->completed_stats = local_stats;
    st->completed_rc    = LITENPU_OK;
    if (stats_out != NULL) {
        *stats_out = local_stats;
    }
    runner_async_slot_clear_active(r, st);
    return LITENPU_OK;
}

static runner_async_slot_state_t *runner_async_find_slot(
    litenpu_runner_t             *r,
    const litenpu_runner_async_t *req)
{
    runner_async_hdr_t       *hdr;
    runner_async_slot_state_t *st;
    uint32_t                  i;

    if (r == NULL || req == NULL) {
        return NULL;
    }
    hdr = runner_async_state_get(r);
    if (hdr == NULL) {
        return NULL;
    }
    st = runner_async_slot_at(hdr, req->slot_idx);
    if (st != NULL) {
        if (st->active != 0u) {
            if (st->submitted != 0u) {
                if (st->fence.job_id != 0ULL &&
                    (req->fence.job_id == 0ULL ||
                     req->fence.job_id == st->fence.job_id)) {
                    return st;
                }
            } else if (req->fence.job_id == 0ULL) {
                return st;
            }
        } else if (st->completed_valid != 0u && req->fence.job_id != 0ULL &&
                   st->completed_fence.job_id == req->fence.job_id) {
            return st;
        }
    }
    if (req->fence.job_id == 0ULL) {
        return NULL;
    }
    for (i = 0u; i < hdr->slot_cap; ++i) {
        st = runner_async_slot_at(hdr, i);
        if (st == NULL) {
            continue;
        }
        if (st->active != 0u && st->submitted != 0u &&
            st->fence.job_id == req->fence.job_id) {
            return st;
        }
        if (st->active == 0u && st->completed_valid != 0u &&
            st->completed_fence.job_id == req->fence.job_id) {
            return st;
        }
    }
    return NULL;
}

static int runner_prepare_async_multi(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    runner_async_hdr_t       *hdr;
    runner_async_slot_state_t *st;
    litenpu_rt_slot_overrides_t merged;
    litenpu_rt_hot_view_t     hot_view;
    litenpu_template_key_cache_t tkey;
    const uint8_t            *templates = NULL;
    uint32_t                  templates_len = 0u;
    bool                      coherent_io;
    bool                      direct_in = false;
    bool                      direct_out = false;
    uint64_t                  t0;
    uint32_t                  i;
    uint32_t                  kg_entry_idx = 0u;
    uint8_t                   kg_entry_new = 0u;
    bool                      kg_entry_reserved = false;
    int                       rc;
    uint32_t kg_cap;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner_model_has_state_inout(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    hdr = runner_async_state_get(runner);
    if (hdr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (slot_idx >= hdr->slot_cap) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (slot_idx >= runner->async_arena_slots) {
        uint32_t achieved = runner->async_arena_slots;
        int erc = runner_async_ensure_slices(runner, slot_idx + 1u, &achieved);
        if (erc != LITENPU_OK) {
            return erc;
        }
        if (achieved <= slot_idx) {
            return LITENPU_ERR_BUSY;
        }
    }
    if (slot_idx > 0u) {
        rc = runner_async_refresh_slices(runner, hdr);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    st = runner_async_slot_at(hdr, slot_idx);
    if (st == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active != 0u) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!litenpu_rt_hot_view_get_bindings(runner->rt_model, runner->ws,
                                          runner->bindings_cache_valid != 0u,
                                          runner->bindings_cache_mutation,
                                          runner->bindings_cache_version,
                                          runner->bindings_cache_bo_epoch,
                                          &hot_view)) {
        rc = runner_sync_workspace_bindings(runner);
        if (rc != LITENPU_OK) {
            return rc;
        }
        litenpu_rt_hot_view_get(runner->rt_model, runner->ws, &hot_view);
    }
    st->completed_valid = 0u;
    st->completed_rc    = LITENPU_OK;
    litenpu_drv_memzero(&st->completed_fence, sizeof(st->completed_fence));
    litenpu_drv_memzero(&st->completed_stats, sizeof(st->completed_stats));
    for (i = 0u; i < num_inputs; ++i) {
        st->ins[i] = inputs[i];
    }
    for (i = 0u; i < num_outputs; ++i) {
        st->outs[i] = outputs[i];
    }
    st->num_in        = num_inputs;
    st->num_out       = num_outputs;
    st->in_pinned     = 0u;
    st->out_pinned    = 0u;
    st->direct_in_bo  = NULL;
    st->direct_out_bo = NULL;

    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    litenpu_rt_slot_overrides_init(&merged);
    runner_plan_direct_overrides(runner, st->ins, prepack_bindings,
                                 num_inputs, st->outs, num_outputs, coherent_io,
                                 &merged, &direct_in, &direct_out, &hot_view);
    if (slot_idx > 0u) {
        uint32_t slot_count = hot_view.model_slot_count;
        for (i = 0u; i < slot_count; ++i) {
            litenpu_bo_t *sv;
            if (merged.slot_bos[i] != NULL) {
                continue;
            }
            sv = runner_async_slice_at(hdr, slot_idx, i);
            if (sv != NULL && sv->in_use != 0u) {
                merged.slot_bos[i]     = sv;
                merged.slot_offsets[i] = 0ULL;
                if (i < 32u) {
                    merged.no_pin_mask |= (1u << i);
                }
            }
        }
    }
    if (direct_in &&
        runner_async_bo_skip_host_sync(merged.slot_bos[LITENPU_RUNNER_SLOT_INPUT])) {
        merged.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
    }
    if (direct_out &&
        runner_async_bo_skip_host_sync(merged.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT])) {
        merged.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
    }
    st->overrides     = merged;
    st->direct_in_bo  = direct_in ? merged.slot_bos[LITENPU_RUNNER_SLOT_INPUT] : NULL;
    st->direct_out_bo = direct_out ? merged.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] : NULL;
    t0 = runner_now_us(runner->dev);
    st->t0_us = t0;

    rc = runner_pin_inputs(runner, st->ins, num_inputs, &st->in_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    rc = runner_pin_outputs(runner, st->outs, num_outputs, &st->out_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, st->outs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }
    rc = runner_copy_inputs_to_workspace(runner, st->ins, prepack_bindings,
                                         num_inputs, true, direct_in,
                                         &merged, NULL);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_in) {
        rc = runner_sync_direct_input(runner, &merged, st->ins,
                                      num_inputs, coherent_io);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }
    kg_cap = runner_kg_capacity(runner);
    rc = runner_get_templates_slice(runner, hot_view.loaded,
                                    &merged, slot_idx,
                                    &templates, &templates_len,
                                    (kg_cap > 0u) ? &tkey : NULL, &hot_view);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (litenpu_rt_slot_overrides_any(&merged)) {
        rc = runner_get_binding_table_cached(runner, &merged, &st->bindings,
                                             &hot_view);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    } else {
        st->bindings = runner->bindings;
    }
    {
        uint32_t handle_in = 0u;
        lp_reloc_binding_reloc_t *uapi_reloc_buf = NULL;
        uint32_t uapi_reloc_cap = 0u;

        if (kg_cap > 0u) {
            rc = runner_kg_prepare_prepared(runner, templates, templates_len,
                                            (uint32_t)st->bindings.valid_mask,
                                            &tkey, &handle_in,
                                            &kg_entry_idx, &kg_entry_new);
            if (rc != LITENPU_OK) {
                goto fail;
            }
            kg_entry_reserved = true;
        } else {
            handle_in = runner_kg_prepare_active(runner, NULL, NULL);
        }
        if (runner->has_width64_reloc != 0u) {
            uapi_reloc_buf = runner_kernel_reloc_scratch(runner, &uapi_reloc_cap);
        }
        rc = litenpu_exec_build_hw_graph_cached(runner->rt_model,
                                                templates, templates_len,
                                                &st->bindings,
                                                uapi_reloc_buf, uapi_reloc_cap,
                                                &st->graph);
        if (rc != LITENPU_OK) {
            goto fail;
        }
        st->graph.kernel_graph_handle = handle_in;
        if (kg_cap > 0u &&
            runner_has_kernel_ops(runner->dev)) {
            rc = runner_kg_ensure_prepared_graph(runner, &st->graph,
                                                 kg_entry_idx);
            if (rc != LITENPU_OK) {
                kg_entry_reserved = false;
                goto fail;
            }
            st->kg_entry_idx   = kg_entry_idx;
            st->kg_entry_new   = kg_entry_new;
        }
    }
    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }
    st->sync_direct_out =
        ((!coherent_io) &&
         !(direct_out && runner_async_bo_skip_host_sync(st->direct_out_bo)))
            ? 1u : 0u;
    st->submitted       = 0u;
    litenpu_drv_memzero(&st->fence, sizeof(st->fence));
    st->core_id         = runner->effective_core;
    litenpu_drv_memzero(&st->completed_fence, sizeof(st->completed_fence));
    st->completed_valid = 0u;
    st->completed_rc    = LITENPU_OK;
    st->active          = 1u;
    req_out->slot_idx        = slot_idx;
    req_out->core_id         = runner->effective_core;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out = (st->sync_direct_out != 0u);
    req_out->out_copy_mask   = (num_outputs == 1u)
        ? (uint32_t)LITENPU_RUNNER_OUT_MASK_ONE
        : (uint32_t)LITENPU_RUNNER_OUT_MASK_ALL;
    if (num_outputs > 0u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
    }
    req_out->prepared_graph    = &st->graph;
    req_out->prepared_bindings = st->bindings;
    litenpu_drv_memzero(&req_out->fence, sizeof(req_out->fence));
    runner_refresh_async_active(runner);
    return LITENPU_OK;

fail:
    if (kg_entry_reserved && kg_entry_new != 0u) {
        litenpu_kernel_graph_entry_t *ke =
            runner_kg_prepared_entry_at(runner, kg_entry_idx);
        if (ke != NULL && ke->handle == 0u) {
            runner_kg_clear_prepared_entry(runner, kg_entry_idx);
        }
    }
    runner_async_slot_clear_active(runner, st);
    return rc;
}

static int runner_submit_async_multi(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    runner_async_hdr_t       *hdr;
    runner_async_slot_state_t *st;
    litenpu_submit_opts_t     opts;
    litenpu_fence_t           fence;
    uint32_t                  h_before;
    bool                      kernel_mode;
    int                       rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    hdr = runner_async_state_get(runner);
    if (hdr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    rc = runner_prepare_async_multi(runner, slot_idx, inputs,
                                    prepack_bindings, num_inputs,
                                    outputs, num_outputs, flags, req_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    st = runner_async_slot_at(hdr, req_out->slot_idx);
    if (st == NULL || st->active == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    kernel_mode = (runner_kg_capacity(runner) > 0u &&
                   runner_has_kernel_ops(runner->dev));
    h_before = st->graph.kernel_graph_handle;
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = runner->effective_core;
    opts.flags          = (uint32_t)LITENPU_SUBMIT_FLAG_KEEP_BASES;
    litenpu_drv_memzero(&fence, sizeof(fence));
    rc = litenpu_submit_graph(runner->dev, &st->graph, &st->bindings,
                              &opts, &fence);
    runner_kg_prepared_submit_result(
        runner, &st->graph, h_before, st->kg_entry_idx, st->kg_entry_new,
        kernel_mode, rc);
    if (rc != LITENPU_OK) {
        runner_async_slot_clear_active(runner, st);
        req_out->active = false;
        return rc;
    }
    st->fence       = fence;
    st->submitted   = 1u;
    st->core_id     = fence.core_id;
    req_out->fence  = fence;
    req_out->core_id = fence.core_id;
    req_out->active = true;
    runner_refresh_async_active(runner);
    return LITENPU_OK;
}

static int runner_poll_async_multi(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    runner_async_slot_state_t *st;
    int                        rc;

    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = runner_async_find_slot(runner, req);
    if (st == NULL) {
        if (!req->active) {
            return LITENPU_POLL_DONE;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active == 0u) {
        if (st->completed_valid != 0u) {
            if (st->completed_rc != LITENPU_OK) {
                return st->completed_rc;
            }
            return LITENPU_POLL_DONE;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->submitted == 0u) {
        return LITENPU_POLL_PENDING;
    }
    rc = litenpu_poll(runner->dev, st->fence);
    if (rc == LITENPU_POLL_PENDING) {
        return LITENPU_POLL_PENDING;
    }
    if (rc < 0) {
        runner_async_record_terminal_multi(runner, st, rc);
        req->active = false;
        return rc;
    }
    {
        uint64_t hw_cyc = 0ULL;
        uint64_t stl_cyc = 0ULL;
        if (runner->dev != NULL && runner->dev->ops != NULL &&
            runner->dev->ops->reg_read32 != NULL) {
            hw_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, st->core_id, LITENPU_REG_PERF_CYCLES);
            stl_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, st->core_id, LITENPU_REG_PERF_STALL_CYCLES);
        }
        rc = runner_async_complete_multi(runner, st, hw_cyc, stl_cyc, NULL);
        req->active = false;
        return (rc == LITENPU_OK) ? LITENPU_POLL_DONE : rc;
    }
}

static int runner_finish_async_multi(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    runner_async_slot_state_t *st;
    int                        rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = runner_async_find_slot(runner, req);
    if (st == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active != 0u) {
        if (!req->active) {
            return LITENPU_ERR_INVALID_ARG;
        }
        rc = runner_async_complete_multi(runner, st, hw_cyc, stl_cyc, stats_out);
        req->active = false;
        return rc;
    }
    if (st->completed_valid != 0u) {
        rc = st->completed_rc;
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (stats_out != NULL) {
            *stats_out = st->completed_stats;
        }
        st->completed_valid = 0u;
        return LITENPU_OK;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static int runner_wait_async_multi(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    runner_async_slot_state_t *st;
    uint64_t                   hw_cyc = 0ULL;
    uint64_t                   stl_cyc = 0ULL;
    uint32_t                   timeout_ms;
    int                        rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = runner_async_find_slot(runner, req);
    if (st == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active == 0u) {
        if (st->completed_valid != 0u) {
            rc = st->completed_rc;
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (stats_out != NULL) {
                *stats_out = st->completed_stats;
            }
            st->completed_valid = 0u;
            return LITENPU_OK;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!req->active || st->submitted == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    timeout_ms = (runner->cfg.timeout_ms != 0u)
        ? runner->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    rc = litenpu_wait_with_stats(runner->dev, st->fence, timeout_ms,
                                 &hw_cyc, &stl_cyc);
    if (rc == LITENPU_ERR_HAL_TIMEOUT) {
        return rc;
    }
    if (rc != LITENPU_OK) {
        runner_async_record_terminal_multi(runner, st, rc);
        req->active = false;
        return rc;
    }
    rc = runner_async_complete_multi(runner, st, hw_cyc, stl_cyc, stats_out);
    req->active = false;
    return rc;
}

static void runner_abort_prepared_async_multi(litenpu_runner_t *runner)
{
    runner_async_hdr_t *hdr;
    uint32_t            i;

    if (runner == NULL) {
        return;
    }
    hdr = runner_async_state_get(runner);
    if (hdr == NULL) {
        return;
    }
    for (i = 0u; i < hdr->slot_cap; ++i) {
        runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
        if (st != NULL && st->active != 0u && st->submitted == 0u) {
            runner_async_slot_clear_active(runner, st);
        }
    }
}

void runner_async_destroy_wait_multi(litenpu_runner_t *r)
{
    runner_async_hdr_t *hdr;
    uint32_t            slice_ms;

    if (r == NULL) {
        return;
    }
    hdr = runner_async_state_get(r);
    if (hdr == NULL) {
        return;
    }
    slice_ms = (r->cfg.timeout_ms != 0u &&
                r->cfg.timeout_ms < (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS)
        ? r->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS;
    for (;;) {
        uint32_t i;
        bool     found = false;
        for (i = 0u; i < hdr->slot_cap; ++i) {
            runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
            litenpu_fence_t            fence;
            bool                       finished = false;
            if (st == NULL || st->active == 0u) {
                continue;
            }
            found = true;
            if (st->submitted == 0u || r->dev == NULL ||
                st->fence.job_id == 0ULL) {
                runner_async_slot_clear_active(r, st);
                break;
            }
            fence = st->fence;
            if (litenpu_sched_cancel(r->dev, fence) == LITENPU_OK) {
                int prc = litenpu_poll(r->dev, fence);
                if (prc == LITENPU_POLL_DONE) {
                    (void)runner_async_complete_multi(r, st, 0ULL, 0ULL, NULL);
                    finished = true;
                } else if (prc != LITENPU_POLL_PENDING && prc < 0) {
                    runner_async_record_terminal_multi(r, st, prc);
                    finished = true;
                }
            }
            if (!finished) {
                for (;;) {
                    uint64_t hw_cyc = 0ULL;
                    uint64_t stl_cyc = 0ULL;
                    int      wrc;
                    int      prc;
                    wrc = litenpu_wait_with_stats(r->dev, fence, slice_ms,
                                                  &hw_cyc, &stl_cyc);
                    if (wrc == LITENPU_OK) {
                        (void)runner_async_complete_multi(r, st, hw_cyc,
                                                          stl_cyc, NULL);
                        break;
                    }
                    prc = litenpu_poll(r->dev, fence);
                    if (prc == LITENPU_POLL_PENDING) {
                        continue;
                    }
                    if (prc == LITENPU_POLL_DONE) {
                        (void)runner_async_complete_multi(r, st, 0ULL, 0ULL,
                                                          NULL);
                        break;
                    }
                    runner_async_record_terminal_multi(r, st, prc);
                    break;
                }
            }
            break;
        }
        if (!found) {
            break;
        }
        runner_refresh_async_active(r);
    }
    runner_refresh_async_active(r);
}

/* Public Async Wrappers (kernel/single fallback vs non-kernel multi-slot) ---------------------- */

int ltr_runner_prepare_async_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_prepare_async_multi(runner, slot_idx, inputs,
                                          prepack_bindings, num_inputs,
                                          outputs, num_outputs, flags, req_out);
    }
    return runner_prepare_async_single(runner, slot_idx, inputs,
                                       prepack_bindings, num_inputs,
                                       outputs, num_outputs, flags, req_out);
}

int litenpu_runner_prepare_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    return ltr_runner_prepare_async_ex(runner, slot_idx, inputs, NULL,
                                       num_inputs, outputs, num_outputs,
                                       flags, req_out);
}

void litenpu_runner_abort_prepared_async(litenpu_runner_t *runner)
{
    if (runner_has_multi_async(runner)) {
        runner_abort_prepared_async_multi(runner);
        return;
    }
    runner_abort_prepared_async_single(runner);
}

int ltr_runner_submit_async_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_submit_async_multi(runner, slot_idx, inputs,
                                         prepack_bindings, num_inputs,
                                         outputs, num_outputs, flags, req_out);
    }
    return runner_submit_async_single(runner, slot_idx, inputs,
                                      prepack_bindings, num_inputs,
                                      outputs, num_outputs, flags, req_out);
}

int litenpu_runner_submit_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    return ltr_runner_submit_async_ex(runner, slot_idx, inputs, NULL,
                                      num_inputs, outputs, num_outputs,
                                      flags, req_out);
}

int litenpu_runner_poll_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    if (runner_has_multi_async(runner)) {
        return runner_poll_async_multi(runner, req);
    }
    return runner_poll_async_single(runner, req);
}

int litenpu_runner_finish_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_finish_async_multi(runner, req, hw_cyc, stl_cyc,
                                         stats_out);
    }
    return runner_finish_async_single(runner, req, hw_cyc, stl_cyc, stats_out);
}

int litenpu_runner_wait_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_wait_async_multi(runner, req, stats_out);
    }
    return runner_wait_async_single(runner, req, stats_out);
}

/* Batch BO Execution --------------------------------------------------------------------------- */

static void runner_batch_make_subview(litenpu_bo_t *v,
                                      litenpu_bo_t *parent,
                                      uint64_t      offset,
                                      uint64_t      size_bytes,
                                      uint8_t       tag)
{
    const litenpu_bo_t *root;
    size_t              off_sz = (size_t)offset;

    if (v == NULL || parent == NULL) {
        return;
    }
    root = (parent->is_subview != 0u && parent->parent != NULL)
        ? parent->parent : parent;
    litenpu_drv_memzero(v, sizeof(*v));
    v->dev_addr    = parent->dev_addr + offset;
    v->size_bytes  = size_bytes;
    v->alloc_bytes = size_bytes;
    v->sub_offset  = parent->sub_offset + offset;
    v->host_ptr    = (parent->host_ptr != NULL &&
                      !runner_async_bo_skip_host_sync(root))
        ? (void *)((uint8_t *)parent->host_ptr + off_sz) : NULL;
    v->parent      = (litenpu_bo_t *)root;
    v->ref_count   = 1u;
    v->pin_count   = 0u;
    v->owner_core  = parent->owner_core;
    v->generation  = parent->generation;
    v->slot_index  = parent->slot_index;
    v->partition   = parent->partition;
    v->space_id    = parent->space_id;
    v->is_subview  = 1u;
    v->in_use      = 1u;
    v->is_imported = 0u;
    v->reserved    = tag;
    v->owner_dev   = root->owner_dev;
    v->alloc_flags = root->alloc_flags;
    v->memory_kind = (uint8_t)litenpu_bo_memory_kind(root);
}

static bool runner_batch_direct_parent_eligible(
    litenpu_runner_t        *runner,
    bool                     is_output,
    const litenpu_io_info_t *info,
    litenpu_bo_t            *parent,
    uint32_t                 frame_stride,
    uint32_t                 batch_size,
    uint32_t                 frame_bytes)
{
    litenpu_bo_t       view0;
    litenpu_mem_kind_t kind;

    if (runner == NULL || info == NULL || parent == NULL ||
        frame_bytes == 0u || parent->in_use == 0u) {
        return false;
    }
    kind = litenpu_bo_memory_kind(parent);
    if (kind == LITENPU_MEM_KIND_ONCHIP ||
        kind == LITENPU_MEM_KIND_MODEL_OWNED) {
        return false;
    }
    if (kind == LITENPU_MEM_KIND_DEVICE_ONLY ||
        kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        if (parent->host_ptr != NULL) {
            return false;
        }
        if (kind == LITENPU_MEM_KIND_IMPORTED_DMABUF &&
            runner->caps.mem_is_device_local != 0u) {
            return false;
        }
    } else {
        if (kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
            if (runner->caps.mem_is_device_local != 0u) {
                return false;
            }
            if (is_output &&
                (litenpu_bo_alloc_flags(parent) &
                 (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u) {
                return false;
            }
        }
        if (runner_async_bo_skip_host_sync(parent) ||
            parent->host_ptr == NULL) {
            return false;
        }
    }
    if ((parent->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        (parent->sub_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return false;
    }
    if (batch_size > 1u &&
        (frame_stride & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return false;
    }
    if (runner_bo_aliases_slot_pool(runner, parent)) {
        return false;
    }
    runner_batch_make_subview(&view0, parent, 0ULL, (uint64_t)frame_bytes, 0u);
    return runner_direct_io_eligible(runner, is_output, false, 0u, info, &view0,
                                     NULL, NULL);
}

static int runner_batch_sync_staged_out(
    litenpu_runner_t *runner,
    litenpu_bo_t     *out_bo,
    uint32_t          out_frame_stride,
    uint32_t          out_bytes,
    uint32_t          batch_size)
{
    litenpu_range_sync_plan_t sync_plan;
    uint32_t                  fi;
    int                       rc = LITENPU_OK;

    if (runner_async_bo_skip_host_sync(out_bo)) {
        return LITENPU_OK;
    }
    litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                 runner->rt_model, runner->ws);
    if (out_bytes > 0u) {
        for (fi = 0u; fi < batch_size; ++fi) {
            rc = runner_range_sync_add_bo(
                &sync_plan, out_bo,
                (uint64_t)fi * (uint64_t)out_frame_stride,
                (uint64_t)out_bytes,
                LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                break;
            }
        }
    }
    if (rc == LITENPU_OK) {
        rc = runner_range_sync_flush(&sync_plan);
    }
    return rc;
}

int litenpu_runner_run_batch_bo(
    litenpu_runner_t    *runner,
    litenpu_bo_t        *in_bo,
    uint32_t             in_frame_stride,
    litenpu_bo_t        *out_bo,
    uint32_t             out_frame_stride,
    uint32_t             batch_size,
    uint32_t             flags,
    litenpu_run_stats_t *stats_out)
{
    const litenpu_io_info_t *in_info;
    const litenpu_io_info_t *out_info;
    uint32_t      in_bytes;
    uint32_t      out_bytes;
    uint64_t      in_need;
    uint64_t      out_need;
    uint8_t      *in_host;
    uint8_t      *out_host;
    uint64_t      t0;
    uint64_t      logical_ops = 0ULL;
    uint64_t      padded_ops = 0ULL;
    uint64_t      hw_cyc = 0ULL;
    uint64_t      stl_cyc = 0ULL;
    uint32_t      f;
    bool          coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    bool          in_is_dev_res = false;
    bool          out_is_dev_res = false;
    bool          pure_hw_no_overlap = false;
    bool          direct_in_ok = false;
    bool          direct_out_ok = false;
    bool          in_pinned = false;
    bool          out_pinned = false;
    int           rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || in_bo == NULL || out_bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (batch_size == 0u || runner->num_inputs != 1u ||
        runner->num_outputs != 1u ||
        runner->inputs == NULL || runner->outputs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (runner_model_has_state_inout(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (in_bo->in_use == 0u || out_bo->in_use == 0u ||
        in_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        out_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return LITENPU_ERR_INVALID_ARG;
    }
    {
        litenpu_mem_kind_t in_kind = litenpu_bo_memory_kind(in_bo);
        litenpu_mem_kind_t out_kind = litenpu_bo_memory_kind(out_bo);
        if (in_kind == LITENPU_MEM_KIND_ONCHIP ||
            out_kind == LITENPU_MEM_KIND_ONCHIP ||
            in_kind == LITENPU_MEM_KIND_MODEL_OWNED ||
            out_kind == LITENPU_MEM_KIND_MODEL_OWNED) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((in_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF ||
             out_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF ||
             in_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR ||
             out_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) &&
            runner->caps.mem_is_device_local != 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (out_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR &&
            (litenpu_bo_alloc_flags(out_bo) &
             (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        in_is_dev_res  = (in_kind == LITENPU_MEM_KIND_DEVICE_ONLY ||
                          in_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF);
        out_is_dev_res = (out_kind == LITENPU_MEM_KIND_DEVICE_ONLY ||
                          out_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF);
    }
    if ((in_bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        (out_bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    in_info  = &runner->inputs[0];
    out_info = &runner->outputs[0];
    in_bytes = in_info->byte_size;
    out_bytes = out_info->byte_size;
    if (batch_size > 1u &&
        (in_frame_stride < in_bytes || out_frame_stride < out_bytes)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    {
        uint64_t in_span  = (uint64_t)(batch_size - 1u) * (uint64_t)in_frame_stride;
        uint64_t out_span = (uint64_t)(batch_size - 1u) * (uint64_t)out_frame_stride;
        if (in_span > (UINT64_MAX - (uint64_t)in_bytes) ||
            out_span > (UINT64_MAX - (uint64_t)out_bytes)) {
            return LITENPU_ERR_BOUNDS;
        }
        in_need  = in_span + (uint64_t)in_bytes;
        out_need = out_span + (uint64_t)out_bytes;
    }
    if (in_need > in_bo->size_bytes || out_need > out_bo->size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    in_host  = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    if ((!in_is_dev_res && in_bytes > 0u && in_host == NULL) ||
        (!out_is_dev_res && out_bytes > 0u && out_host == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }
    pure_hw_no_overlap =
        litenpu_runner_is_pure_hw_single_seg(runner) &&
        !litenpu_runner_forces_cpu(runner) &&
        runner->plan_info.cpu_fallback_layers == 0u &&
        runner->plan_info.layout_layers == 0u &&
        !runner_bo_ranges_overlap(in_bo, in_need, out_bo, out_need);
    if (pure_hw_no_overlap) {
        direct_in_ok = runner_batch_direct_parent_eligible(
            runner, false, in_info, in_bo, in_frame_stride, batch_size,
            in_bytes);
        direct_out_ok = runner_batch_direct_parent_eligible(
            runner, true, out_info, out_bo, out_frame_stride, batch_size,
            out_bytes);
    }
    if (in_is_dev_res || out_is_dev_res) {
        if (!pure_hw_no_overlap ||
            in_info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT ||
            out_info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT ||
            (in_is_dev_res && !direct_in_ok) ||
            (out_is_dev_res && !direct_out_ok)) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }
    rc = litenpu_bo_pin(runner->dev, in_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    in_pinned = true;
    rc = litenpu_bo_pin(runner->dev, out_bo);
    if (rc != LITENPU_OK) {
        (void)litenpu_bo_unpin(runner->dev, in_bo);
        return rc;
    }
    out_pinned = true;

    t0 = runner_now_us(runner->dev);
    if (pure_hw_no_overlap && runner_has_multi_async(runner)) {
        litenpu_runner_async_t reqs[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
        litenpu_bo_t            in_views[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
        litenpu_bo_t            out_views[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
        uint32_t                want;
        uint32_t                W;
        uint32_t                in_flight = 0u;
        uint32_t                head      = 0u;
        uint32_t                tail      = 0u;

        want = batch_size;
        if (want > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
            want = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        }
        if (!direct_in_ok && !direct_out_ok) {
            /* Fully staged fallback (e.g. unaligned/padded stride): keep the
             * single workspace slice and per-frame staged copies. */
            W = 1u;
        } else {
            W = litenpu_runner_ensure_arena_slots(runner, want);
        }
        if (W == 0u) {
            W = 1u;
        }
        if (W > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
            W = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        }
        litenpu_drv_memzero(reqs, sizeof(reqs));
        litenpu_drv_memzero(in_views, sizeof(in_views));
        litenpu_drv_memzero(out_views, sizeof(out_views));
        /* Submit in descending frame order so the final submitted frame is
         * frame 0 using slot 0's root bindings (keeps scheduler KEEP_BASES
         * state aligned with a subsequent single-frame root request). */
        for (f = batch_size; f > 0u; --f) {
            uint32_t             frame = f - 1u;
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;
            litenpu_run_stats_t  fs;
            uint32_t             slot;
            uint64_t             in_off;
            uint64_t             out_off;

            if (in_flight == W) {
                litenpu_drv_memzero(&fs, sizeof(fs));
                rc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto batch_fast_drain;
                }
                hw_cyc      = runner_add_sat_u64(hw_cyc, fs.hw_cycles);
                stl_cyc     = runner_add_sat_u64(stl_cyc, fs.stall_cycles);
                logical_ops = runner_add_sat_u64(logical_ops, fs.logical_ops);
                padded_ops  = runner_add_sat_u64(padded_ops, fs.padded_ops);
            }
            slot    = frame % W;
            in_off  = (uint64_t)frame * (uint64_t)in_frame_stride;
            out_off = (uint64_t)frame * (uint64_t)out_frame_stride;
            litenpu_drv_memzero(&in_d, sizeof(in_d));
            litenpu_drv_memzero(&out_d, sizeof(out_d));
            in_d.byte_size  = in_bytes;
            out_d.byte_size = out_bytes;
            if (direct_in_ok && (in_is_dev_res || in_bytes == 0u || in_host != NULL)) {
                runner_batch_make_subview(
                    &in_views[slot], in_bo, in_off, (uint64_t)in_bytes,
                    (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN);
                in_d.bo_opt = &in_views[slot];
                in_d.data   = NULL;
            } else {
                in_d.bo_opt = NULL;
                in_d.data   = (in_bytes > 0u)
                    ? (const void *)(in_host + (size_t)in_off) : NULL;
            }
            if (direct_out_ok && (out_is_dev_res || out_bytes == 0u || out_host != NULL)) {
                runner_batch_make_subview(
                    &out_views[slot], out_bo, out_off, (uint64_t)out_bytes,
                    (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT);
                out_d.bo_opt = &out_views[slot];
                out_d.data   = NULL;
            } else {
                out_d.bo_opt = NULL;
                out_d.data   = (out_bytes > 0u)
                    ? (void *)(out_host + (size_t)out_off) : NULL;
            }
            rc = litenpu_runner_submit_async(runner, slot, &in_d, 1u,
                                             &out_d, 1u, flags, &reqs[tail]);
            if (rc != LITENPU_OK) {
                goto batch_fast_drain;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }
    batch_fast_drain:
        while (in_flight > 0u) {
            litenpu_run_stats_t fs;
            int                 wrc;
            litenpu_drv_memzero(&fs, sizeof(fs));
            wrc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                hw_cyc      = runner_add_sat_u64(hw_cyc, fs.hw_cycles);
                stl_cyc     = runner_add_sat_u64(stl_cyc, fs.stall_cycles);
                logical_ops = runner_add_sat_u64(logical_ops, fs.logical_ops);
                padded_ops  = runner_add_sat_u64(padded_ops, fs.padded_ops);
            }
        }
        if (rc == LITENPU_OK && !direct_out_ok && !out_is_dev_res && !coherent_io) {
            rc = runner_batch_sync_staged_out(runner, out_bo,
                                              out_frame_stride, out_bytes,
                                              batch_size);
        }
    } else {
        for (f = 0u; f < batch_size; ++f) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;
            litenpu_bo_t         in_view;
            litenpu_bo_t         out_view;
            litenpu_run_stats_t  fs;
            uint64_t             in_off  = (uint64_t)f * (uint64_t)in_frame_stride;
            uint64_t             out_off = (uint64_t)f * (uint64_t)out_frame_stride;

            litenpu_drv_memzero(&in_d, sizeof(in_d));
            litenpu_drv_memzero(&out_d, sizeof(out_d));
            litenpu_drv_memzero(&fs, sizeof(fs));
            in_d.byte_size  = in_bytes;
            out_d.byte_size = out_bytes;
            if (direct_in_ok && (in_is_dev_res || in_bytes == 0u || in_host != NULL)) {
                runner_batch_make_subview(
                    &in_view, in_bo, in_off, (uint64_t)in_bytes,
                    (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN);
                in_d.bo_opt = &in_view;
                in_d.data   = NULL;
            } else {
                in_d.data = (in_bytes > 0u)
                    ? (in_host + (size_t)in_off) : NULL;
            }
            if (direct_out_ok && (out_is_dev_res || out_bytes == 0u || out_host != NULL)) {
                runner_batch_make_subview(
                    &out_view, out_bo, out_off, (uint64_t)out_bytes,
                    (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT);
                out_d.bo_opt = &out_view;
                out_d.data   = NULL;
            } else {
                out_d.data = (out_bytes > 0u)
                    ? (out_host + (size_t)out_off) : NULL;
            }
            rc = runner_run_multi_impl(runner, &in_d, NULL, 1u, &out_d, 1u,
                                       coherent_io, &fs);
            if (rc != LITENPU_OK) {
                break;
            }
            hw_cyc        = runner_add_sat_u64(hw_cyc, fs.hw_cycles);
            stl_cyc       = runner_add_sat_u64(stl_cyc, fs.stall_cycles);
            logical_ops   = runner_add_sat_u64(logical_ops, fs.logical_ops);
            padded_ops    = runner_add_sat_u64(padded_ops, fs.padded_ops);
        }
        if (rc == LITENPU_OK && !direct_out_ok && !out_is_dev_res && !coherent_io) {
            rc = runner_batch_sync_staged_out(runner, out_bo,
                                              out_frame_stride, out_bytes,
                                              batch_size);
        }
    }
    if (rc == LITENPU_OK && stats_out != NULL) {
        runner_build_stats(runner, t0, hw_cyc, stl_cyc,
                           logical_ops, padded_ops, stats_out);
    }
    if (out_pinned) {
        (void)litenpu_bo_unpin(runner->dev, out_bo);
    }
    if (in_pinned) {
        (void)litenpu_bo_unpin(runner->dev, in_bo);
    }
    return rc;
}

/* Synchronous Execution (co-located hot execution path with async/batch) ----------------------- */

int runner_run_multi_impl(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    bool                                      coherent_io,
    litenpu_run_stats_t                      *stats_out)
{
    const uint8_t      *templates = NULL;
    uint32_t            templates_len = 0u;
    litenpu_template_key_cache_t tkey;
    uint32_t            exec_flags;
    bool                sync_input_to_dev;
    bool                input_pre_synced = false;
    bool                direct_in = false;
    bool                direct_out = false;
    bool                direct_active = false;
    litenpu_rt_slot_overrides_t overrides;
    litenpu_binding_table_t run_bindings;
    const litenpu_binding_table_t *exec_bindings = NULL;
    uint32_t            pin_in_done = 0u;
    uint32_t            pin_out_done = 0u;
    uint32_t            kg_cache_cap = 0u;
    const lp_loaded_package_t *loaded;
    litenpu_rt_hot_view_t hot_view;
    lp_reloc_binding_reloc_t *uapi_reloc_buf = NULL;
    uint32_t            uapi_reloc_cap = 0u;
    uint64_t            t0;
    litenpu_run_stats_t local_stats;
    int                 rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!litenpu_rt_hot_view_get_bindings(runner->rt_model, runner->ws,
                                          runner->bindings_cache_valid != 0u,
                                          runner->bindings_cache_mutation,
                                          runner->bindings_cache_version,
                                          runner->bindings_cache_bo_epoch,
                                          &hot_view)) {
        rc = runner_sync_workspace_bindings(runner);
        if (rc != LITENPU_OK) {
            return rc;
        }
        litenpu_rt_hot_view_get(runner->rt_model, runner->ws, &hot_view);
    }
    exec_bindings = &runner->bindings;
    litenpu_rt_slot_overrides_init(&overrides);
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    runner_plan_direct_overrides(runner, inputs, prepack_bindings,
                                 num_inputs, outputs,
                                 num_outputs, coherent_io, &overrides,
                                 &direct_in, &direct_out, &hot_view);
    if (runner->num_inputs == 1u && runner->num_outputs == 1u &&
        num_inputs == 1u && num_outputs == 1u &&
        runner->inputs != NULL && runner->outputs != NULL &&
        (runner->inputs[0].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT ||
         runner->outputs[0].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) &&
        (!direct_in || !direct_out)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    direct_active = litenpu_rt_slot_overrides_any(&overrides);
    kg_cache_cap = runner_kg_capacity(runner);
    loaded = hot_view.loaded;
    rc = runner_get_templates_slice(runner, loaded, &overrides, 0u,
                                    &templates, &templates_len,
                                    (kg_cache_cap > 0u) ? &tkey : NULL,
                                    &hot_view);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (direct_active) {
        rc = runner_get_binding_table_cached(runner, &overrides,
                                             &run_bindings, &hot_view);
        if (rc != LITENPU_OK) {
            return rc;
        }
        exec_bindings = &run_bindings;
    }
    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }
    exec_flags = litenpu_runner_forces_cpu(runner)
        ? (uint32_t)LITENPU_EXEC_FLAG_FORCE_CPU
        : (uint32_t)LITENPU_EXEC_FLAG_NONE;
    sync_input_to_dev =
        ((exec_flags & (uint32_t)LITENPU_EXEC_FLAG_FORCE_CPU) == 0u) &&
        (runner->plan_info.hw_layers > 0u);
    t0 = runner_now_us(runner->dev);
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));

    rc = runner_pin_inputs(runner, inputs, num_inputs, &pin_in_done);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    rc = runner_pin_outputs(runner, outputs, num_outputs, &pin_out_done);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, outputs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }
    rc = runner_copy_inputs_to_workspace(runner, inputs, prepack_bindings,
                                         num_inputs,
                                         sync_input_to_dev, direct_in,
                                         &overrides, &input_pre_synced);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    if (direct_in && sync_input_to_dev &&
        (runner_direct_input_coherent_skip(runner, coherent_io) ||
         runner_async_bo_skip_host_sync(
             overrides.slot_bos[LITENPU_RUNNER_SLOT_INPUT]))) {
        /* Caller coherent shared or explicit DEVICE_ONLY direct input BO needs
         * no host TO_DEV boundary sync; keep non-coherent and device-local
         * HOST_VISIBLE / IMPORTED_USERPTR direct inputs synced. */
        input_pre_synced = true;
    }
    if (direct_out &&
        runner_async_bo_skip_host_sync(
            overrides.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT])) {
        overrides.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
    }
    if (input_pre_synced) {
        exec_flags |= (uint32_t)LITENPU_EXEC_FLAG_INPUT_PRE_SYNCED;
    }
    if (kg_cache_cap > 0u) {
        /* Cache entries own handles; detach the async mirror before the executor
         * may replace/reuse entry 0 for synchronous segments. */
        runner_kg_detach_active_mirror(runner);
        if (runner_kg_prepared_count(runner) > 0u && exec_bindings != NULL) {
            litenpu_kernel_graph_key_t sync_key;
            rc = runner_kernel_key_build(runner, loaded, templates,
                                         templates_len,
                                         runner->plan_info.first_segment_offset_bytes,
                                         runner->plan_info.first_segment_bytes,
                                         (uint32_t)exec_bindings->valid_mask,
                                         &runner->kg_cache[0], &tkey,
                                         &sync_key);
            if (rc == LITENPU_OK) {
                (void)runner_kg_prepare_active(runner, &sync_key, &tkey);
            } else {
                goto cleanup;
            }
        }
    }
    if (runner->has_width64_reloc != 0u) {
        uapi_reloc_buf = runner_kernel_reloc_scratch(runner, &uapi_reloc_cap);
    }
    rc = litenpu_exec_run_sync_cached_view(runner->rt_model,
                                           runner->ws,
                                           hot_view.sync,
                                           templates,
                                           templates_len,
                                           exec_bindings,
                                           runner->cfg.preferred_core,
                                           exec_flags,
                                           runner->cfg.timeout_ms,
                                           &overrides,
                                           runner,
                                           &tkey,
                                           &hot_view,
                                           uapi_reloc_buf,
                                           uapi_reloc_cap,
                                           &local_stats);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    /* Coherent IO skips only external output publish sync; workspace
     * INPUT/OUTPUT boundary syncs above/below remain required by the plan. */
    rc = runner_copy_outputs_from_workspace(runner, outputs, num_outputs,
                                            !coherent_io, direct_out,
                                            &overrides);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    if (stats_out != NULL) {
        runner_build_stats(runner, t0, local_stats.hw_cycles,
                           local_stats.stall_cycles,
                           runner->plan_info.logical_ops,
                           runner->plan_info.padded_ops,
                           stats_out);
    }

cleanup:
    runner_unpin_outputs(runner, outputs, pin_out_done);
    runner_unpin_inputs(runner, inputs, pin_in_done);
    return rc;
}

int litenpu_runner_run_multi(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    litenpu_run_stats_t       *stats_out)
{
    return runner_run_multi_impl(runner, inputs, NULL, num_inputs,
                                 outputs, num_outputs, false, stats_out);
}

int ltr_runner_run_multi_flags_ex(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_run_stats_t                      *stats_out)
{
    bool coherent_io;
    int  rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    return runner_run_multi_impl(runner, inputs, prepack_bindings, num_inputs,
                                 outputs, num_outputs, coherent_io, stats_out);
}

int litenpu_runner_run_multi_flags(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_run_stats_t       *stats_out)
{
    return ltr_runner_run_multi_flags_ex(runner, inputs, NULL, num_inputs,
                                         outputs, num_outputs, flags,
                                         stats_out);
}

int litenpu_runner_run(
    litenpu_runner_t    *runner,
    const void          *in_data,
    size_t               in_bytes,
    void                *out_data,
    size_t               out_bytes,
    litenpu_run_stats_t *stats_out)
{
    litenpu_runner_in_t  in_desc;
    litenpu_runner_out_t out_desc;

    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->num_inputs != 1u || runner->num_outputs != 1u) {
        return LITENPU_ERR_INVALID_ARG;
    }
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (in_bytes > (size_t)UINT32_MAX || out_bytes > (size_t)UINT32_MAX) {
        return LITENPU_ERR_INVALID_ARG;
    }
#endif
    litenpu_drv_memzero(&in_desc, sizeof(in_desc));
    litenpu_drv_memzero(&out_desc, sizeof(out_desc));
    in_desc.data        = in_data;
    in_desc.byte_size   = (uint32_t)in_bytes;
    out_desc.data       = out_data;
    out_desc.byte_size  = (uint32_t)out_bytes;
    if (runner_model_has_state_inout(runner)) {
        in_desc.bo_opt  = runner_find_bo_by_host_ptr(
            runner->dev, in_data, (uint64_t)in_bytes);
        out_desc.bo_opt = runner_find_bo_by_host_ptr(
            runner->dev, out_data, (uint64_t)out_bytes);
    }
    return litenpu_runner_run_multi(runner, &in_desc, 1u, &out_desc, 1u, stats_out);
}

/* Hot Execution Helper Accessors (co-located with execution loops) ----------------------------- */

uint64_t runner_now_us(const litenpu_device_t *dev)
{
    if (dev != NULL && dev->ops != NULL && dev->ops->now_us != NULL) {
        return dev->ops->now_us(dev->bctx);
    }
    return 0ULL;
}

void runner_build_stats(
    const litenpu_runner_t *r,
    uint64_t                t0_us,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    uint64_t                logical_ops,
    uint64_t                padded_ops,
    litenpu_run_stats_t    *stats_out)
{
    uint64_t t1;
    uint64_t elapsed_us;
    uint64_t g100;

    if (stats_out == NULL) {
        return;
    }
    litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    t1 = runner_now_us(r->dev);
    elapsed_us = (t1 >= t0_us) ? (t1 - t0_us) : 0ULL;
    stats_out->elapsed_us          = elapsed_us;
    stats_out->hw_cycles           = hw_cyc;
    stats_out->stall_cycles        = stl_cyc;
    stats_out->logical_ops         = logical_ops;
    stats_out->padded_ops          = padded_ops;
    stats_out->total_layers        = r->plan_info.total_layers;
    stats_out->hw_layers           = r->plan_info.hw_layers;
    stats_out->cpu_fallback_layers = r->plan_info.cpu_fallback_layers;
    if (elapsed_us > 0ULL && logical_ops > 0ULL &&
        elapsed_us <= LITENPU_U64_DIV10_LIMIT) {
        g100 = ltr_udiv64(logical_ops, elapsed_us * 10ULL);
        stats_out->gops_x100 = (g100 > (uint64_t)LITENPU_RUNNER_GOPS_X100_MAX)
            ? LITENPU_RUNNER_GOPS_X100_MAX
            : (uint32_t)g100;
    }
}

bool runner_has_kernel_ops(const litenpu_device_t *dev)
{
    return litenpu_sched_is_kernel_backend(dev);
}

/* Flag Validation Helper (co-located with sync/async/batch entrypoints) ------------------------ */

int runner_validate_flags(uint32_t flags)
{
    uint32_t allowed = (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
                       (uint32_t)LITENPU_BATCH_FLAG_SPREAD |
                       (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT;

    if ((flags & ~allowed) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    /* Reserved/removed SPREAD bit (UAPI v3): deterministic reject, never no-op. */
    if ((flags & (uint32_t)LITENPU_BATCH_FLAG_SPREAD) != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

/* Single-Fence Extended Batch (`const_bo_offset` / `epi_bo_offset` + `OP_SET_BASE`) ----------- */

#define LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS 16u
#define LITENPU_RUNNER_BATCH_EXT_TOKEN_BITS  36u

static int runner_batch_ext_map_reloc_rc(int rrc)
{
    if (rrc == LP_RELOC_BINDING_OK) {
        return LITENPU_OK;
    }
    if (rrc == LP_RELOC_BINDING_ERR_ALIGNMENT) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (rrc == LP_RELOC_BINDING_ERR_BOUNDS) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static int runner_batch_ext_validate_override_bo(
    const litenpu_runner_t *runner,
    litenpu_bo_t           *bo,
    uint64_t                offset,
    uint32_t                space_id,
    uint64_t                min_bytes,
    uint8_t                 space_access_flags,
    bool                    is_kernel,
    uint64_t               *span_out)
{
    uint64_t eff_dev_addr;
    uint8_t  eff_phys_bits;
    int      rrc;

    if (span_out != NULL) {
        *span_out = 0ULL;
    }
    if (bo == NULL) {
        return LITENPU_OK;
    }
    if (bo->in_use == 0u || bo->owner_dev != runner->dev ||
        bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
        bo->partition == (uint8_t)LITENPU_BO_ONCHIP ||
        bo->partition == (uint8_t)LITENPU_BO_CMDQ_RING) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo->is_subview != 0u &&
        (bo->parent == NULL || bo->parent->in_use == 0u ||
         bo->parent->owner_dev != runner->dev)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (is_kernel) {
        /* Kernel backend encodes `(handle << 36) | sub_offset` in `dev_addr`.
         * Validate offset + span within the 36-bit token offset space here; the
         * kernel independently validates `bo->dev_addr + offset + span` against
         * hardware `phys_addr_bits` on submit. */
        eff_dev_addr  = bo->sub_offset;
        eff_phys_bits = (uint8_t)LITENPU_RUNNER_BATCH_EXT_TOKEN_BITS;
    } else {
        eff_dev_addr  = bo->dev_addr;
        eff_phys_bits = runner->caps.phys_addr_bits;
    }
    rrc = lp_reloc_binding_validate_space_override(
        space_id, offset, bo->size_bytes, eff_dev_addr, eff_phys_bits,
        min_bytes, 0ULL, space_access_flags, 1u, span_out);
    return runner_batch_ext_map_reloc_rc(rrc);
}

static int runner_batch_ext_sync_flush_add(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir)
{
    int rc;

    if (bo == NULL || size_bytes == 0ULL || runner_async_bo_skip_host_sync(bo)) {
        return LITENPU_OK;
    }
    rc = runner_range_sync_add_bo(plan, bo, offset_bytes, size_bytes, dir);
    if (rc == LITENPU_ERR_POOL_EXHAUSTED || rc == LITENPU_ERR_NO_MEM) {
        int frc = runner_range_sync_flush(plan);
        if (frc != LITENPU_OK) {
            return frc;
        }
        rc = runner_range_sync_add_bo(plan, bo, offset_bytes, size_bytes, dir);
    }
    return rc;
}

static bool runner_batch_stage_bo_live(
    const litenpu_bo_t *bo,
    uint32_t            expected_gen)
{
    return (bo != NULL &&
            bo->in_use != 0u &&
            expected_gen != 0u &&
            bo->generation == expected_gen &&
            bo->host_ptr != NULL);
}

static int runner_batch_ext_acquire_stage_bo(
    litenpu_runner_t       *runner,
    litenpu_bo_partition_t  partition,
    uint64_t                req_bytes,
    litenpu_bo_t          **cached_bo_slot,
    uint64_t               *cached_bytes_slot,
    uint32_t               *cached_gen_slot,
    litenpu_bo_t          **bo_out,
    bool                   *owned_temp_out)
{
    litenpu_bo_t *bo = NULL;
    uint64_t      alloc_bytes = req_bytes;
    int           rc;

    *bo_out         = NULL;
    *owned_temp_out = false;
    if (runner == NULL || runner->dev == NULL || req_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (cached_bo_slot != NULL && cached_bytes_slot != NULL &&
        cached_gen_slot != NULL) {
        if (runner_batch_stage_bo_live(*cached_bo_slot, *cached_gen_slot)) {
            if (*cached_bytes_slot >= req_bytes &&
                (*cached_bo_slot)->size_bytes >= req_bytes) {
                *bo_out = *cached_bo_slot;
                return LITENPU_OK;
            }
            /* Grow high-water mark: free old cached BO before allocating larger one. */
            (void)litenpu_bo_free(runner->dev, *cached_bo_slot);
        }
        *cached_bo_slot    = NULL;
        *cached_bytes_slot = 0ULL;
        *cached_gen_slot   = 0u;

        /* Page-align cached staging BO (4 KiB) so small batch-size variations reuse
         * one allocation; fall back to exact `req_bytes` if tight VRAM rejects padding. */
        if (req_bytes <= (UINT64_MAX - 4095ULL)) {
            alloc_bytes = (req_bytes + 4095ULL) & ~4095ULL;
        }
        rc = litenpu_bo_alloc(runner->dev, partition, alloc_bytes, &bo);
        if (rc != LITENPU_OK && alloc_bytes > req_bytes) {
            alloc_bytes = req_bytes;
            rc = litenpu_bo_alloc(runner->dev, partition, alloc_bytes, &bo);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (bo == NULL || bo->host_ptr == NULL) {
            if (bo != NULL) {
                (void)litenpu_bo_free(runner->dev, bo);
            }
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        *cached_bo_slot    = bo;
        *cached_bytes_slot = (bo->size_bytes >= alloc_bytes) ? bo->size_bytes : alloc_bytes;
        *cached_gen_slot   = bo->generation;
        *bo_out            = bo;
        return LITENPU_OK;
    }

    /* Fallback if runner scratch cache is unavailable: uncached temporary BO. */
    rc = litenpu_bo_alloc(runner->dev, partition, req_bytes, &bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (bo == NULL || bo->host_ptr == NULL) {
        if (bo != NULL) {
            (void)litenpu_bo_free(runner->dev, bo);
        }
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    *bo_out         = bo;
    *owned_temp_out = true;
    return LITENPU_OK;
}

int litenpu_runner_run_batch_ext(
    litenpu_runner_t                      *runner,
    const litenpu_runner_batch_ext_item_t *items,
    uint32_t                               num_items,
    uint32_t                               flags,
    litenpu_run_stats_t                   *stats_out)
{
    const lp_loaded_package_t    *loaded;
    const uint8_t                *tpl_ptr = NULL;
    uint32_t                      tpl_len = 0u;
    litenpu_template_key_cache_t  tkey;
    lp_hwd_eval_inputs_t          eval_in;
    uint8_t                       tpl_access[LP_RELOC_BINDING_SPACE_COUNT];
    uint64_t                      tpl_min_bytes[LP_RELOC_BINDING_SPACE_COUNT];
    uint32_t                      tpl_used_mask = 0u;
    uint64_t                      plan_w_bytes   = 0ULL;
    uint64_t                      plan_epi_bytes = 0ULL;
    uint64_t                      in_slot_bytes  = 0ULL;
    uint64_t                      out_slot_bytes = 0ULL;
    uint64_t                      req_w_span;
    uint64_t                      req_epi_span;
    uint64_t                      in_stride  = 0ULL;
    uint64_t                      out_stride = 0ULL;
    bool                          is_kernel;
    bool                          coherent_io;
    bool                          need_in_stage  = false;
    bool                          need_out_stage = false;
    bool                          own_in_stage   = false;
    bool                          own_out_stage  = false;
    litenpu_bo_t                 *in_stage_bo  = NULL;
    litenpu_bo_t                 *out_stage_bo = NULL;
    runner_io_cache_t            *stage_cache  = NULL;
    litenpu_binding_table_t       local_bts[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS];
    uint8_t                       local_dir_in[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS];
    uint8_t                       local_dir_out[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS];
    uint32_t                      local_gh[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS];
    const void                   *local_bt_ptrs[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS];
    litenpu_graph_batch_item_t    local_gitems[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS];
    litenpu_binding_table_t      *bts      = local_bts;
    uint8_t                      *dir_in   = local_dir_in;
    uint8_t                      *dir_out  = local_dir_out;
    uint32_t                     *gh_arr   = local_gh;
    const void                  **bt_ptrs  = local_bt_ptrs;
    litenpu_graph_batch_item_t   *gitems   = local_gitems;
    void                         *heap_blk = NULL;
    litenpu_bo_t                 *local_pins[LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS * 4u];
    litenpu_bo_t                **pins     = local_pins;
    uint32_t                      pin_cap  = LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS * 4u;
    uint32_t                      num_pins = 0u;
    uint64_t                      t0;
    uint64_t                      hw_cyc  = 0ULL;
    uint64_t                      stl_cyc = 0ULL;
    uint32_t                      eff_tmo;
    uint32_t                      slot_count;
    uint32_t                      s;
    uint32_t                      i;
    int                           rc = LITENPU_OK;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || items == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner->dev == NULL || runner->rt_model == NULL || runner->ws == NULL || !runner->rt_ready) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!runner->plan_info.pure_hw_single_seg || runner->plan_info.hw_layers == 0u ||
        litenpu_runner_forces_cpu(runner) || runner->has_width64_reloc != 0u ||
        runner_model_has_state_inout(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    t0          = runner_now_us(runner->dev);
    is_kernel   = runner_has_kernel_ops(runner->dev);
    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    eff_tmo     = (runner->cfg.timeout_ms != 0u)
        ? runner->cfg.timeout_ms
        : runner->dev->default_timeout_ms;

    rc = runner_sync_workspace_bindings(runner);
    if (rc != LITENPU_OK) {
        return rc;
    }

    loaded = litenpu_rt_model_get_loaded(runner->rt_model);
    if (loaded == NULL || loaded->templates_bytes == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }

    litenpu_drv_memzero(&tkey, sizeof(tkey));
    rc = runner_get_templates_slice(runner, loaded, NULL, 0u,
                                    &tpl_ptr, &tpl_len, &tkey, NULL);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (tpl_ptr == NULL || tpl_len == 0u ||
        (tpl_len % (uint32_t)LP_HWD_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }

    /* Evaluate relocated templates through the single shared reloc/binding authority. */
    litenpu_drv_memzero(&eval_in, sizeof(eval_in));
    eval_in.tile_m       = runner->caps.tile_m ? runner->caps.tile_m : (uint32_t)LITENPU_DEFAULT_TILE_M;
    eval_in.tile_n       = runner->caps.tile_n ? runner->caps.tile_n : (uint32_t)LITENPU_DEFAULT_TILE_N;
    eval_in.tile_k       = runner->caps.tile_k ? runner->caps.tile_k : (uint32_t)LITENPU_DEFAULT_TILE_K;
    eval_in.simd_k       = runner->caps.simd_k ? runner->caps.simd_k : (uint32_t)LITENPU_DEFAULT_SIMD_K;
    eval_in.lanes_n      = runner->caps.lanes_n ? runner->caps.lanes_n : (uint32_t)LITENPU_DEFAULT_LANES_N;
    eval_in.dma_bytes    = runner->caps.dma_bytes ? runner->caps.dma_bytes : (uint32_t)LITENPU_DEFAULT_DMA_BYTES;
    eval_in.feature_mask = runner->caps.feature_mask;
    eval_in.dtype_mask   = runner->caps.dtype_mask;
    eval_in.onchip_bytes = runner->caps.onchip_bytes;
    rc = runner_batch_ext_map_reloc_rc(
        lp_reloc_binding_eval_templates_space_access(
            tpl_ptr, tpl_len, &eval_in, tpl_access, tpl_min_bytes, &tpl_used_mask));
    if (rc != LITENPU_OK) {
        return rc;
    }

    slot_count = litenpu_rt_model_slot_count(runner->rt_model);
    for (s = 0u; s < slot_count; ++s) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(runner->rt_model, s);
        if (ms == NULL) {
            continue;
        }
        if (ms->space_id == (uint8_t)LP_HWD_SPACE_WEIGHTS) {
            plan_w_bytes = ms->plan_size_bytes;
        } else if (ms->space_id == (uint8_t)LP_HWD_SPACE_LUT) {
            plan_epi_bytes = ms->plan_size_bytes;
        } else if (ms->space_id == (uint8_t)LP_HWD_SPACE_INPUT) {
            in_slot_bytes = ms->plan_size_bytes;
        } else if (ms->space_id == (uint8_t)LP_HWD_SPACE_OUTPUT) {
            out_slot_bytes = ms->plan_size_bytes;
        }
    }
    req_w_span = (tpl_min_bytes[LP_HWD_SPACE_WEIGHTS] > plan_w_bytes)
        ? tpl_min_bytes[LP_HWD_SPACE_WEIGHTS] : plan_w_bytes;
    req_epi_span = (tpl_min_bytes[LP_HWD_SPACE_LUT] > plan_epi_bytes)
        ? tpl_min_bytes[LP_HWD_SPACE_LUT] : plan_epi_bytes;

    /* Allocate dynamic scratch arrays when `num_items > 16`. */
    if (num_items > (uint32_t)LITENPU_RUNNER_BATCH_EXT_LOCAL_ITEMS) {
        size_t bts_b   = ((size_t)num_items * sizeof(*bts) + 7u) & ~(size_t)7u;
        size_t dir_b   = ((size_t)num_items * 2u + 7u) & ~(size_t)7u;
        size_t gh_b    = ((size_t)num_items * sizeof(*gh_arr) + 7u) & ~(size_t)7u;
        size_t btp_b   = ((size_t)num_items * sizeof(*bt_ptrs) + 7u) & ~(size_t)7u;
        size_t gi_b    = ((size_t)num_items * sizeof(*gitems) + 7u) & ~(size_t)7u;
        size_t p_cap   = (size_t)num_items * 4u;
        size_t pins_b  = p_cap * sizeof(*pins);
        size_t total_b = bts_b + dir_b + gh_b + btp_b + gi_b + pins_b;

        if (!runner_has_host_alloc(runner->dev)) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        heap_blk = runner_host_alloc(runner->dev, total_b, 8u);
        if (heap_blk == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        bts     = (litenpu_binding_table_t *)heap_blk;
        dir_in  = (uint8_t *)heap_blk + bts_b;
        dir_out = dir_in + (size_t)num_items;
        gh_arr  = (uint32_t *)(void *)((uint8_t *)heap_blk + bts_b + dir_b);
        bt_ptrs = (const void **)(void *)((uint8_t *)heap_blk + bts_b + dir_b + gh_b);
        gitems  = (litenpu_graph_batch_item_t *)(void *)((uint8_t *)heap_blk + bts_b + dir_b + gh_b + btp_b);
        pins    = (litenpu_bo_t **)(void *)((uint8_t *)heap_blk + bts_b + dir_b + gh_b + btp_b + gi_b);
        pin_cap = (uint32_t)p_cap;
    }

    /* 1. Validate every item's IO, const_bo/epi_bo overrides, and direct-IO eligibility. */
    for (i = 0u; i < num_items; ++i) {
        const litenpu_runner_batch_ext_item_t *it = &items[i];
        uint64_t w_span = 0ULL;
        uint64_t epi_span = 0ULL;

        dir_in[i]  = 0u;
        dir_out[i] = 0u;

        rc = runner_validate_io(runner, it->inputs, NULL, it->num_inputs,
                                it->outputs, it->num_outputs);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
        rc = runner_batch_ext_validate_override_bo(
            runner, it->const_bo, it->const_bo_offset,
            (uint32_t)LP_HWD_SPACE_WEIGHTS, req_w_span,
            tpl_access[LP_HWD_SPACE_WEIGHTS], is_kernel, &w_span);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
        rc = runner_batch_ext_validate_override_bo(
            runner, it->epi_bo, it->epi_bo_offset,
            (uint32_t)LP_HWD_SPACE_LUT, req_epi_span,
            tpl_access[LP_HWD_SPACE_LUT], is_kernel, &epi_span);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }

        if (it->num_inputs == 1u && it->inputs[0].bo_opt != NULL &&
            runner->inputs[0].arena_offset == 0u) {
            litenpu_liveness_result_t lv;
            if (runner_direct_io_eligible(
                    runner, false, false, 0u, &runner->inputs[0],
                    it->inputs[0].bo_opt, it->inputs[0].data, &lv)) {
                dir_in[i] = 1u;
            }
        }
        if (dir_in[i] == 0u && runner->num_inputs > 0u) {
            need_in_stage = true;
        }

        if (it->num_outputs == 1u && it->outputs[0].bo_opt != NULL &&
            runner->outputs[0].arena_offset == 0u) {
            litenpu_liveness_result_t lv;
            if (runner_direct_io_eligible(
                    runner, true, false, 0u, &runner->outputs[0],
                    it->outputs[0].bo_opt, it->outputs[0].data, &lv)) {
                dir_out[i] = 1u;
            }
        }
        if (dir_out[i] == 0u && runner->num_outputs > 0u) {
            need_out_stage = true;
        }
    }

    /* 2. Reuse (or grow) cached high-water-mark staging BOs for host-pointer/non-direct IO. */
    if (need_in_stage || need_out_stage) {
        stage_cache = runner_cache_prepare(runner);
    }
    if (need_in_stage) {
        if (in_slot_bytes == 0ULL) {
            rc = LITENPU_ERR_BAD_PLAN;
            goto cleanup;
        }
        in_stride = LITENPU_PAD64(in_slot_bytes);
        if (in_stride == 0ULL || (uint64_t)num_items > (UINT64_MAX / in_stride)) {
            rc = LITENPU_ERR_BOUNDS;
            goto cleanup;
        }
        rc = runner_batch_ext_acquire_stage_bo(
            runner, LITENPU_BO_INPUT, (uint64_t)num_items * in_stride,
            (stage_cache != NULL) ? &stage_cache->batch_in_stage_bo : NULL,
            (stage_cache != NULL) ? &stage_cache->batch_in_stage_bytes : NULL,
            (stage_cache != NULL) ? &stage_cache->batch_in_stage_gen : NULL,
            &in_stage_bo, &own_in_stage);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }
    if (need_out_stage) {
        if (out_slot_bytes == 0ULL) {
            rc = LITENPU_ERR_BAD_PLAN;
            goto cleanup;
        }
        out_stride = LITENPU_PAD64(out_slot_bytes);
        if (out_stride == 0ULL || (uint64_t)num_items > (UINT64_MAX / out_stride)) {
            rc = LITENPU_ERR_BOUNDS;
            goto cleanup;
        }
        rc = runner_batch_ext_acquire_stage_bo(
            runner, LITENPU_BO_OUTPUT, (uint64_t)num_items * out_stride,
            (stage_cache != NULL) ? &stage_cache->batch_out_stage_bo : NULL,
            (stage_cache != NULL) ? &stage_cache->batch_out_stage_bytes : NULL,
            (stage_cache != NULL) ? &stage_cache->batch_out_stage_gen : NULL,
            &out_stage_bo, &own_out_stage);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }

    /* 3. Pin all caller-supplied BOs (`const_bo`, `epi_bo`, direct `in_bo`/`out_bo`). */
    for (i = 0u; i < num_items; ++i) {
        litenpu_bo_t *cands[4];
        uint32_t c;

        cands[0] = items[i].const_bo;
        cands[1] = items[i].epi_bo;
        cands[2] = (dir_in[i] != 0u) ? items[i].inputs[0].bo_opt : NULL;
        cands[3] = (dir_out[i] != 0u) ? items[i].outputs[0].bo_opt : NULL;

        for (c = 0u; c < 4u; ++c) {
            if (cands[c] == NULL) {
                continue;
            }
            if (num_pins >= pin_cap) {
                rc = LITENPU_ERR_POOL_EXHAUSTED;
                goto cleanup;
            }
            rc = litenpu_bo_pin(runner->dev, cands[c]);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
            pins[num_pins++] = cands[c];
        }
    }

    /* 4. Populate staged inputs & perform coalesced TO_DEV syncs for host-visible BOs. */
    {
        litenpu_range_sync_plan_t sync_plan;
        litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                     runner->rt_model, runner->ws);

        for (i = 0u; i < num_items; ++i) {
            const litenpu_runner_batch_ext_item_t *it = &items[i];

            if (dir_in[i] != 0u) {
                if (!runner_direct_input_coherent_skip(runner, coherent_io)) {
                    rc = runner_batch_ext_sync_flush_add(
                        &sync_plan, it->inputs[0].bo_opt, 0ULL,
                        (uint64_t)runner->inputs[0].byte_size, LITENPU_SYNC_TO_DEV);
                    if (rc != LITENPU_OK) {
                        goto cleanup;
                    }
                }
            } else if (in_stage_bo != NULL && it->num_inputs > 0u) {
                uint8_t *slice_dst = (uint8_t *)in_stage_bo->host_ptr +
                                     (size_t)((uint64_t)i * in_stride);
                uint32_t j;
                for (j = 0u; j < it->num_inputs; ++j) {
                    const litenpu_io_info_t *info = &runner->inputs[j];
                    const uint8_t *src = (const uint8_t *)it->inputs[j].data;
                    ltr_row_layout_t lay;

                    if (src == NULL && it->inputs[j].bo_opt != NULL) {
                        src = (const uint8_t *)it->inputs[j].bo_opt->host_ptr;
                    }
                    if (src == NULL && info->byte_size > 0u) {
                        rc = LITENPU_ERR_NULL_PTR;
                        goto cleanup;
                    }
                    rc = ltr_resolve_row_layout(
                        runner->rt_model, info, (uint8_t)LP_BUF_OWNER_INPUT, &lay);
                    if (rc != LITENPU_OK) {
                        goto cleanup;
                    }
                    if (lay.found && lay.row_stride_bytes > lay.row_bytes) {
                        uint64_t written = 0ULL;
                        rc = ltr_copy_input_rows(&lay, src,
                                                 slice_dst + info->arena_offset,
                                                 (uint8_t)LITENPU_RUNNER_ROW_PAD_BYTE,
                                                 &written);
                        if (rc != LITENPU_OK) {
                            goto cleanup;
                        }
                    } else if (info->byte_size > 0u) {
                        litenpu_drv_memcpy(slice_dst + info->arena_offset,
                                           src, (size_t)info->byte_size);
                    }
                }
            }

            if (it->const_bo != NULL && req_w_span > 0ULL) {
                rc = runner_batch_ext_sync_flush_add(
                    &sync_plan, it->const_bo, it->const_bo_offset,
                    req_w_span, LITENPU_SYNC_TO_DEV);
                if (rc != LITENPU_OK) {
                    goto cleanup;
                }
            }
            if (it->epi_bo != NULL && req_epi_span > 0ULL) {
                rc = runner_batch_ext_sync_flush_add(
                    &sync_plan, it->epi_bo, it->epi_bo_offset,
                    req_epi_span, LITENPU_SYNC_TO_DEV);
                if (rc != LITENPU_OK) {
                    goto cleanup;
                }
            }
        }

        if (in_stage_bo != NULL) {
            rc = runner_batch_ext_sync_flush_add(
                &sync_plan, in_stage_bo, 0ULL,
                (uint64_t)num_items * in_stride, LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        }
        rc = runner_range_sync_flush(&sync_plan);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }

    /* 5. Build per-item binding tables (`OP_SET_BASE` targets for WEIGHTS/LUT/IN/OUT). */
    for (i = 0u; i < num_items; ++i) {
        const litenpu_runner_batch_ext_item_t *it = &items[i];

        bts[i] = runner->bindings;
        if (it->const_bo != NULL) {
            rc = litenpu_binding_set_addr(
                &bts[i], (uint8_t)LP_HWD_SPACE_WEIGHTS,
                it->const_bo->dev_addr + it->const_bo_offset);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        }
        if (it->epi_bo != NULL) {
            rc = litenpu_binding_set_addr(
                &bts[i], (uint8_t)LP_HWD_SPACE_LUT,
                it->epi_bo->dev_addr + it->epi_bo_offset);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        }
        if (dir_in[i] != 0u) {
            rc = litenpu_binding_set_addr(
                &bts[i], (uint8_t)LP_HWD_SPACE_INPUT,
                it->inputs[0].bo_opt->dev_addr);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        } else if (in_stage_bo != NULL) {
            rc = litenpu_binding_set_addr(
                &bts[i], (uint8_t)LP_HWD_SPACE_INPUT,
                in_stage_bo->dev_addr + (uint64_t)i * in_stride);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        }
        if (dir_out[i] != 0u) {
            rc = litenpu_binding_set_addr(
                &bts[i], (uint8_t)LP_HWD_SPACE_OUTPUT,
                it->outputs[0].bo_opt->dev_addr);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        } else if (out_stage_bo != NULL) {
            rc = litenpu_binding_set_addr(
                &bts[i], (uint8_t)LP_HWD_SPACE_OUTPUT,
                out_stage_bo->dev_addr + (uint64_t)i * out_stride);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        }
        if (!is_kernel) {
            /* All workspace & caller BOs are already pinned by the runner for this
             * synchronous batch; clear spaces 0..6 `bo_refs` so large batches never
             * overflow the scheduler's 8-BO per-job pin set, while preserving space 7
             * (ONCHIP) affinity/pinning. */
            uint32_t sp;
            for (sp = 0u; sp < LITENPU_NUM_BASE_REG_SPACES; ++sp) {
                bts[i].bo_refs[sp] = NULL;
            }
        }
    }

    /* 6. Submit all `num_items` as 1 single-fence CommandRing v2 batch and wait once. */
    if (is_kernel && litenpu_sched_kernel_batch_supported(runner->dev)) {
        litenpu_cmd_graph_t kg_graph;
        litenpu_fence_t     group_fence;
        uint32_t            kg_handle = 0u;
        uint32_t            kg_entry_idx = 0u;
        uint8_t             kg_entry_new = 0u;
        uint32_t            used_mask = tpl_used_mask;
        uint32_t            handle_before = 0u;

        litenpu_drv_memzero(&kg_graph, sizeof(kg_graph));
        litenpu_drv_memzero(&group_fence, sizeof(group_fence));
        rc = runner_kg_prepare_prepared(
            runner, tpl_ptr, tpl_len, used_mask, &tkey,
            &kg_handle, &kg_entry_idx, &kg_entry_new);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
        kg_graph.descs               = (litenpu_hw_tile_desc_t *)(uintptr_t)tpl_ptr;
        kg_graph.num_descs           = tpl_len / (uint32_t)LP_HWD_BYTES;
        kg_graph.max_descs           = kg_graph.num_descs;
        kg_graph.required_features   = loaded->header.required_features;
        kg_graph.used_space_mask     = used_mask;
        kg_graph.finalized           = true;
        kg_graph.kernel_graph_handle = kg_handle;
        handle_before                = kg_handle;

        rc = runner_kg_ensure_prepared_graph(runner, &kg_graph, kg_entry_idx);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
        kg_handle = kg_graph.kernel_graph_handle;

        for (i = 0u; i < num_items; ++i) {
            gh_arr[i]  = kg_handle;
            bt_ptrs[i] = (const void *)&bts[i];
        }

        rc = litenpu_sched_submit_batch_ext(
            runner->dev, gh_arr, bt_ptrs, num_items,
            (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT, &group_fence);
        runner_kg_prepared_submit_result(
            runner, &kg_graph, handle_before, kg_entry_idx, kg_entry_new, true, rc);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
        rc = litenpu_sched_wait_fence_ext(
            runner->dev, &group_fence, eff_tmo, &hw_cyc, &stl_cyc);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    } else if (!is_kernel) {
        litenpu_cmd_graph_t   g;
        litenpu_submit_opts_t opts;
        uint32_t              offset = 0u;

        litenpu_drv_memzero(&g, sizeof(g));
        g.descs             = (litenpu_hw_tile_desc_t *)(uintptr_t)tpl_ptr;
        g.num_descs         = tpl_len / (uint32_t)LP_HWD_BYTES;
        g.max_descs         = g.num_descs;
        g.required_features = loaded->header.required_features;
        g.used_space_mask   = tpl_used_mask;
        g.finalized         = true;

        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = runner->cfg.preferred_core;
        opts.flags          = LITENPU_SUBMIT_FLAG_KEEP_BASES;

        for (i = 0u; i < num_items; ++i) {
            gitems[i].graph    = &g;
            gitems[i].bindings = &bts[i];
        }

        while (offset < num_items) {
            uint32_t        chunk = num_items - offset;
            litenpu_fence_t fence;
            uint64_t        chw = 0ULL;
            uint64_t        cstl = 0ULL;

            litenpu_drv_memzero(&fence, sizeof(fence));
            rc = litenpu_submit_graph_batch(
                runner->dev, &gitems[offset], chunk, &opts, &fence);
            while (rc == LITENPU_ERR_BOUNDS && chunk > 1u) {
                /* Huge batch exceeds HW CommandRing size: split only as needed. */
                chunk = chunk / 2u;
                rc = litenpu_submit_graph_batch(
                    runner->dev, &gitems[offset], chunk, &opts, &fence);
            }
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
            rc = litenpu_wait_with_stats(runner->dev, fence, eff_tmo, &chw, &cstl);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
            hw_cyc  = runner_add_sat_u64(hw_cyc, chw);
            stl_cyc = runner_add_sat_u64(stl_cyc, cstl);
            offset += chunk;
        }
    } else {
        rc = LITENPU_ERR_UNSUPPORTED_OP;
        goto cleanup;
    }

    /* 7. Sync outputs FROM_DEV & unpack staged outputs back to caller host buffers. */
    {
        litenpu_range_sync_plan_t sync_plan;
        litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                     runner->rt_model, runner->ws);

        if (out_stage_bo != NULL) {
            rc = runner_batch_ext_sync_flush_add(
                &sync_plan, out_stage_bo, 0ULL,
                (uint64_t)num_items * out_stride, LITENPU_SYNC_FROM_DEV);
            if (rc != LITENPU_OK) {
                goto cleanup;
            }
        }
        if (!coherent_io) {
            for (i = 0u; i < num_items; ++i) {
                if (dir_out[i] != 0u) {
                    rc = runner_batch_ext_sync_flush_add(
                        &sync_plan, items[i].outputs[0].bo_opt, 0ULL,
                        (uint64_t)runner->outputs[0].byte_size, LITENPU_SYNC_FROM_DEV);
                    if (rc != LITENPU_OK) {
                        goto cleanup;
                    }
                }
            }
        }
        rc = runner_range_sync_flush(&sync_plan);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }

        if (out_stage_bo != NULL) {
            for (i = 0u; i < num_items; ++i) {
                const litenpu_runner_batch_ext_item_t *it = &items[i];
                const uint8_t *slice_src;
                uint32_t j;

                if (dir_out[i] != 0u || it->num_outputs == 0u) {
                    continue;
                }
                slice_src = (const uint8_t *)out_stage_bo->host_ptr +
                            (size_t)((uint64_t)i * out_stride);
                for (j = 0u; j < it->num_outputs; ++j) {
                    const litenpu_io_info_t *info = &runner->outputs[j];
                    uint8_t *dst = (uint8_t *)it->outputs[j].data;
                    ltr_row_layout_t lay;

                    if (dst == NULL && it->outputs[j].bo_opt != NULL) {
                        dst = (uint8_t *)it->outputs[j].bo_opt->host_ptr;
                    }
                    if (dst == NULL && info->byte_size > 0u) {
                        rc = LITENPU_ERR_NULL_PTR;
                        goto cleanup;
                    }
                    rc = ltr_resolve_row_layout(
                        runner->rt_model, info, (uint8_t)LP_BUF_OWNER_OUTPUT, &lay);
                    if (rc != LITENPU_OK) {
                        goto cleanup;
                    }
                    if (lay.found && lay.row_stride_bytes > lay.row_bytes) {
                        rc = ltr_copy_output_logical(
                            &lay, slice_src + info->arena_offset, dst);
                        if (rc != LITENPU_OK) {
                            goto cleanup;
                        }
                    } else if (info->byte_size > 0u) {
                        litenpu_drv_memcpy(dst, slice_src + info->arena_offset,
                                           (size_t)info->byte_size);
                    }
                }
            }
        }
    }

    if (stats_out != NULL) {
        uint64_t total_log = (runner->plan_info.logical_ops <= (UINT64_MAX / (uint64_t)num_items))
            ? (runner->plan_info.logical_ops * (uint64_t)num_items) : UINT64_MAX;
        uint64_t total_pad = (runner->plan_info.padded_ops <= (UINT64_MAX / (uint64_t)num_items))
            ? (runner->plan_info.padded_ops * (uint64_t)num_items) : UINT64_MAX;
        runner_build_stats(runner, t0, hw_cyc, stl_cyc, total_log, total_pad, stats_out);
    }

cleanup:
    for (i = 0u; i < num_pins; ++i) {
        if (pins[i] != NULL) {
            litenpu_bo_unpin(runner->dev, pins[i]);
        }
    }
    if (own_out_stage && out_stage_bo != NULL) {
        (void)litenpu_bo_free(runner->dev, out_stage_bo);
    }
    if (own_in_stage && in_stage_bo != NULL) {
        (void)litenpu_bo_free(runner->dev, in_stage_bo);
    }
    if (heap_blk != NULL) {
        runner->dev->hooks.host_free(runner->dev->hooks.user_ctx, heap_blk);
    }
    return rc;
}
