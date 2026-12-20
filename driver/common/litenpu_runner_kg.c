/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner - kernel graph handle
 * cache/lifecycle, CRC helper, template signature and workspace-binding
 * snapshot helpers split from `litenpu_runner.c`.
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

static const uint32_t g_runner_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = LITENPU_RUNNER_CRC32_INIT;
    size_t   i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        uint8_t b = data[i];
        crc = (crc >> LITENPU_RUNNER_CRC32_NIBBLE_SHIFT) ^
              g_runner_crc32_nibble_tbl[(crc ^ b) & LITENPU_RUNNER_CRC32_NIBBLE_MASK];
        crc = (crc >> LITENPU_RUNNER_CRC32_NIBBLE_SHIFT) ^
              g_runner_crc32_nibble_tbl[(crc ^ (uint32_t)(b >> LITENPU_RUNNER_CRC32_NIBBLE_SHIFT)) &
                                        LITENPU_RUNNER_CRC32_NIBBLE_MASK];
    }
    return ~crc;
}

/* Template-Content Generation Signatures (for kernel graph key CRC caching) -------------------- */

static uint64_t runner_sig_mix(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= LITENPU_RUNNER_SIG_FNV_PRIME;
    return h;
}

/*
 * Hash the current per-slot bindings that can affect relocated template bytes:
 *   - `valid` / `space_id` / `window_offset` / `reloc_bias` always (ONCHIP
 *     uses raw offsets, mixed shared-root fallback uses window offsets, and
 *     direct-IO overrides rebase width-32 TILE offsets via `reloc_bias`);
 *   - `base_addr64` only when the plan contains width-64 OP_SET_BASE relocs.
 * Width-32 (default v6) templates are address-free: base addresses are passed
 * via the per-submit scheduler binding table, so changing a direct-BO subview
 * address must not invalidate the relocated template cache.
 */
static int runner_template_sig_bindings(
    const litenpu_runner_t             *r,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint64_t                            seed,
    uint64_t                           *sig_out)
{
    uint64_t h = seed;
    uint32_t i;
    const lp_loaded_package_t *loaded;

    if (r == NULL || r->rt_model == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    loaded = litenpu_rt_model_get_loaded(r->rt_model);
    h = runner_sig_mix(h, (uint64_t)(uintptr_t)loaded->templates_raw);
    h = runner_sig_mix(h, (uint64_t)loaded->templates_bytes);
    h = runner_sig_mix(h, (uint64_t)loaded->reloc_count);
    h = runner_sig_mix(h, (uint64_t)r->has_width64_reloc);
    if (!litenpu_rt_workspace_sync_begin(r->ws)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    uint32_t slot_count = litenpu_rt_model_slot_count(r->rt_model);
    for (i = 0u; i < slot_count; ++i) {
        lp_slot_binding_t b;
        int rc;

        litenpu_drv_memzero(&b, sizeof(b));
        rc = litenpu_rt_workspace_get_slot_binding_ex_checked(
            r->rt_model, r->ws, i, overrides, true, &b);
        if (rc != LITENPU_OK) {
            return rc;
        }
        h = runner_sig_mix(h, (uint64_t)b.valid);
        h = runner_sig_mix(h, (uint64_t)b.space_id);
        h = runner_sig_mix(h, b.window_offset);
        h = runner_sig_mix(h, (uint64_t)b.reloc_bias);
        if (r->has_width64_reloc != 0u) {
            h = runner_sig_mix(h, b.base_addr64);
        }
    }
    *sig_out = h;
    return LITENPU_OK;
}

/*
 * Baked runner descriptor storage (`desc_buf` when runner-owned heap/static-pool
 * or model-shared immutable copy) depends on the workspace static bindings
 * (NULL overrides). Grow/demotion/shared-root window changes alter the
 * signature so stale baked descriptors are never reused. Caller-supplied
 * `static_desc_buf` is externally mutable, so its key is never cache-trusted.
 */
static int runner_template_sig_baked_compute(
    const litenpu_runner_t *r,
    uint64_t               *sig_out)
{
    uint64_t seed;

    if (r == NULL || r->rt_model == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    seed = LITENPU_RUNNER_SIG_SEED;
    seed = runner_sig_mix(seed, LITENPU_RUNNER_SIG_TAG_BAKED);
    seed = runner_sig_mix(seed, (uint64_t)(uintptr_t)r->desc_buf);
    seed = runner_sig_mix(
        seed,
        (uint64_t)litenpu_rt_model_get_loaded(r->rt_model)->templates_bytes);
    return runner_template_sig_bindings(r, NULL, seed, sig_out);
}

int runner_template_sig_baked(
    const litenpu_runner_t      *r,
    const litenpu_rt_hot_view_t *view_hint,
    uint64_t                    *sig_out)
{
    uint32_t mutation;
    uint32_t bo_epoch;

    if (r == NULL || r->rt_model == NULL || r->ws == NULL ||
        r->dev == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    mutation = (view_hint != NULL)
        ? view_hint->sync_mutation_generation
        : litenpu_rt_workspace_mutation_generation(r->ws);
    bo_epoch = litenpu_dev_bo_epoch_load(r->dev);
    if (r->baked_sig_valid != 0u &&
        r->baked_sig_mutation == mutation &&
        r->baked_sig_bo_epoch == bo_epoch &&
        litenpu_rt_workspace_sync_begin(r->ws)) {
        *sig_out = r->baked_sig_cached;
        return LITENPU_OK;
    }
    {
        litenpu_runner_t *mr = (litenpu_runner_t *)(uintptr_t)r;
        int rc = runner_template_sig_baked_compute(r, sig_out);
        if (rc != LITENPU_OK) {
            mr->baked_sig_valid = 0u;
            return rc;
        }
        mr->baked_sig_cached = *sig_out;
        mr->baked_sig_mutation = mutation;
        mr->baked_sig_bo_epoch = bo_epoch;
        mr->baked_sig_valid = 1u;
    }
    return LITENPU_OK;
}

int runner_template_sig_stream(
    litenpu_runner_t                   *r,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint64_t                           *sig_out)
{
    uint64_t seed;

    if (r == NULL || r->rt_model == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    seed = LITENPU_RUNNER_SIG_SEED;
    seed = runner_sig_mix(seed, LITENPU_RUNNER_SIG_TAG_STREAM);
    seed = runner_sig_mix(seed, (uint64_t)(uintptr_t)r->stream_desc_buf);
    return runner_template_sig_bindings(r, overrides, seed, sig_out);
}

static uint64_t runner_binding_overrides_sig(
    const litenpu_runner_t            *runner,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_rt_hot_view_t       *view_hint)
{
    uint64_t h = LITENPU_RUNNER_SIG_SEED;
    uint32_t bo_epoch = 0u;
    uint32_t i;

    if (runner == NULL || runner->rt_model == NULL) {
        return 1ULL;
    }
    if (runner->dev != NULL) {
        bo_epoch = litenpu_dev_bo_epoch_load(runner->dev);
    }
    h = runner_sig_mix(h, (view_hint != NULL)
        ? (uint64_t)view_hint->sync_mutation_generation
        : ((runner->ws != NULL)
            ? (uint64_t)litenpu_rt_workspace_mutation_generation(runner->ws)
            : 0ULL));
    h = runner_sig_mix(h, (view_hint != NULL)
        ? (uint64_t)view_hint->sync_bind_version
        : ((runner->ws != NULL)
            ? (uint64_t)litenpu_rt_workspace_sync_bind_version(runner->ws)
            : 0ULL));
    h = runner_sig_mix(h, (uint64_t)bo_epoch);
    if (overrides == NULL) {
        h = runner_sig_mix(h, 0ULL);
    } else {
        uint32_t slot_count = (view_hint != NULL)
            ? view_hint->model_slot_count
            : litenpu_rt_model_slot_count(runner->rt_model);
        uint32_t limit = (slot_count < (uint32_t)LITENPU_RT_MAX_SLOTS)
            ? slot_count : (uint32_t)LITENPU_RT_MAX_SLOTS;
        for (i = 0u; i < limit; ++i) {
            const litenpu_bo_t *bo = overrides->slot_bos[i];
            h = runner_sig_mix(h, (uint64_t)i + 1ULL);
            h = runner_sig_mix(h, (uint64_t)((overrides->no_pin_mask >> i) & 1u));
            if (bo == NULL) {
                h = runner_sig_mix(h, 0ULL);
                continue;
            }
            h = runner_sig_mix(h, (uint64_t)(uintptr_t)bo);
            h = runner_sig_mix(h, (uint64_t)bo->generation);
            h = runner_sig_mix(h, (uint64_t)bo->in_use);
            h = runner_sig_mix(h, (uint64_t)bo->space_id);
            h = runner_sig_mix(h, (uint64_t)bo->is_subview);
            h = runner_sig_mix(h, (uint64_t)bo->reserved);
            h = runner_sig_mix(h, (uint64_t)(uintptr_t)bo->parent);
            h = runner_sig_mix(h, bo->dev_addr);
            h = runner_sig_mix(h, bo->size_bytes);
            h = runner_sig_mix(h, bo->sub_offset);
            h = runner_sig_mix(h, (uint64_t)bo->slot_index);
            h = runner_sig_mix(h, (uint64_t)bo->partition);
            h = runner_sig_mix(h, overrides->slot_offsets[i]);
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

int runner_get_binding_table_cached(
    litenpu_runner_t                 *runner,
    const litenpu_rt_slot_overrides_t *overrides,
    litenpu_binding_table_t          *bt_out,
    const litenpu_rt_hot_view_t      *view_hint)
{
    runner_io_cache_t *c;
    uint64_t           sig;
    uint32_t           i;
    int                rc;

    if (runner == NULL || runner->rt_model == NULL || bt_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!litenpu_rt_workspace_sync_begin(runner->ws)) {
        return litenpu_rt_workspace_build_binding_table_ex(
            runner->rt_model, runner->ws, overrides, bt_out);
    }
    sig = runner_binding_overrides_sig(runner, overrides, view_hint);
    c = runner_cache_prepare(runner);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BINDING_CACHE_SLOTS; ++i) {
            if (c->binding_cache[i].sig == sig) {
                *bt_out = c->binding_cache[i].bt;
                return LITENPU_OK;
            }
        }
    }
    rc = litenpu_rt_workspace_build_binding_table_ex(
        runner->rt_model, runner->ws, overrides, bt_out);
    if (rc == LITENPU_OK && c != NULL) {
        uint32_t use = c->binding_rr &
                       ((uint32_t)LITENPU_RUNNER_BINDING_CACHE_SLOTS - 1u);
        c->binding_rr = (use + 1u) &
                        ((uint32_t)LITENPU_RUNNER_BINDING_CACHE_SLOTS - 1u);
        c->binding_cache[use].sig = sig;
        c->binding_cache[use].bt  = *bt_out;
    }
    return rc;
}

void runner_cache_invalidate_ws_dependent(runner_io_cache_t *c)
{
    if (c == NULL) {
        return;
    }
    c->baked_valid = 0u;
    litenpu_drv_memzero(c->tpl_valid, sizeof(c->tpl_valid));
    litenpu_drv_memzero(&c->override_cache, sizeof(c->override_cache));
    litenpu_drv_memzero(c->direct_cache, sizeof(c->direct_cache));
    litenpu_drv_memzero(c->binding_cache, sizeof(c->binding_cache));
    c->direct_rr = 0u;
    c->binding_rr = 0u;
}

void runner_bindings_mark_synced(litenpu_runner_t *r)
{
    const litenpu_rt_sync_state_t *sync;

    if (r == NULL || r->ws == NULL) {
        return;
    }
    sync = litenpu_rt_workspace_sync_state_const(r->ws);
    if (sync == NULL) {
        return;
    }
    r->bindings_cache_mutation = litenpu_rt_sync_state_mutation_generation(sync);
    r->bindings_cache_version = litenpu_rt_sync_state_bind_version(sync);
    r->bindings_cache_bo_epoch = litenpu_rt_sync_state_bind_epoch_seen(sync);
    r->bindings_cache_valid = 1u;
}

/*
 * Workspace lifecycle entry guard: validate/recover workspace-owned BOs and
 * refresh the runner-owned static scheduler binding table whenever workspace
 * BO recovery/grow changed any slot binding or generation.  The warm fast path
 * mirrors `litenpu_rt_workspace_sync_begin()`'s memoized checks directly and
 * returns without calling it when the cached binding snapshot and BO epoch are
 * still current, avoiding an extra per-entry/per-item sync_begin call that the
 * runtime probe counts and timing gates measure.  Any version/generation/epoch
 * change (including P4.S2 recovery/grow/reinit) falls through to sync_begin and
 * binding-table refresh.
 */
int runner_sync_workspace_bindings(litenpu_runner_t *r)
{
    const litenpu_rt_workspace_t *ws;
    const litenpu_rt_sync_state_t *sync;
    uint32_t mut;
    uint32_t ver;
    int      rc;

    if (r == NULL || r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    ws = r->ws;
    if (r->bindings_cache_valid != 0u &&
        litenpu_rt_workspace_bindings_cached_valid(
            ws, r->bindings_cache_mutation, r->bindings_cache_version,
            r->bindings_cache_bo_epoch)) {
        return LITENPU_OK;
    }
    if (!litenpu_rt_workspace_sync_begin(ws)) {
        const lp_load_diag_t *d = litenpu_rt_workspace_get_diag(ws);
        return (d != NULL && d->code != LITENPU_OK)
            ? (int)d->code
            : LITENPU_ERR_BAD_PLAN;
    }
    sync = litenpu_rt_workspace_sync_state_const(ws);
    if (sync == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    mut = litenpu_rt_sync_state_mutation_generation(sync);
    ver = litenpu_rt_sync_state_bind_version(sync);
    if (r->bindings_cache_valid == 0u ||
        r->bindings_cache_mutation != mut ||
        r->bindings_cache_version != ver ||
        r->bindings_cache_bo_epoch !=
            litenpu_rt_sync_state_bind_epoch_seen(sync)) {
        rc = litenpu_rt_workspace_build_binding_table(r->rt_model, ws,
                                                      &r->bindings);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    /* Always refresh the snapshot epoch after a full sync_begin validation
     * (including reinit/grow recovery where version/generation may replay). */
    runner_bindings_mark_synced(r);
    return LITENPU_OK;
}

/* Kernel Graph Handle Cache Helpers (kernel backend path only) -------------------------------- */

static bool runner_kernel_key_eq(
    const litenpu_kernel_graph_key_t *a,
    const litenpu_kernel_graph_key_t *b)
{
    return (a->template_offset == b->template_offset) &&
           (a->template_size == b->template_size) &&
           (a->num_descs == b->num_descs) &&
           (a->required_features == b->required_features) &&
           (a->used_space_mask == b->used_space_mask) &&
           (a->desc_crc32 == b->desc_crc32);
}

static inline __attribute__((always_inline)) int runner_kernel_key_build_impl(
    const litenpu_runner_t              *r,
    const lp_loaded_package_t           *loaded,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             seg_off,
    uint32_t                             seg_len,
    uint32_t                             used_space_mask,
    const litenpu_kernel_graph_entry_t  *cache_entry,
    const litenpu_template_key_cache_t  *template_cache,
    bool                                 canonicalize,
    litenpu_kernel_graph_key_t          *out)
{
    if (r == NULL || r->rt_model == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (templates == NULL || seg_len == 0u ||
        (seg_len % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
        seg_off > templates_len ||
        seg_len > (templates_len - seg_off)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (canonicalize && r->has_width64_reloc != 0u &&
        !(r->desc_is_model_shared &&
          templates == (const uint8_t *)(const void *)r->desc_buf) &&
        runner_has_kernel_ops(r->dev)) {
        int rc = litenpu_exec_canonicalize_kernel_templates(
            r->rt_model, (uint8_t *)(uintptr_t)templates, templates_len);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (cache_entry != NULL && template_cache != NULL &&
        template_cache->cacheable != 0u &&
        cache_entry->key_valid != 0u &&
        cache_entry->template_sig_valid != 0u &&
        cache_entry->template_sig == template_cache->signature &&
        cache_entry->key.template_offset == seg_off &&
        cache_entry->key.template_size == seg_len &&
        cache_entry->key.num_descs ==
            (seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES) &&
        cache_entry->key.required_features ==
            loaded->header.required_features &&
        cache_entry->key.used_space_mask == used_space_mask) {
        *out = cache_entry->key;
        return LITENPU_OK;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    out->template_offset   = seg_off;
    out->template_size     = seg_len;
    out->num_descs         = seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES;
    out->required_features =
        loaded->header.required_features;
    out->used_space_mask   = used_space_mask;
    out->desc_crc32        = litenpu_runner_crc32(templates + seg_off,
                                                   (size_t)seg_len);
    return LITENPU_OK;
}

int runner_kernel_key_build(
    const litenpu_runner_t              *r,
    const lp_loaded_package_t           *loaded,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             seg_off,
    uint32_t                             seg_len,
    uint32_t                             used_space_mask,
    const litenpu_kernel_graph_entry_t  *cache_entry,
    const litenpu_template_key_cache_t  *template_cache,
    litenpu_kernel_graph_key_t          *out)
{
    return runner_kernel_key_build_impl(r, loaded, templates, templates_len,
                                        seg_off, seg_len, used_space_mask,
                                        cache_entry, template_cache, true,
                                        out);
}

/*
 * Kernel UAPI relocation scratch sizing/carving.
 *
 * Kernel-mode graphs built from compiler plans must carry canonical raw
 * `npu_graph_reloc_v2`-layout relocations for every `OP_SET_BASE` template
 * (`template_index`, `field_offset=4`, width64, kind/offset from the plan
 * relocation, bindable space from the template). The relocation table is
 * plan/segment metadata independent of binding base tokens, so one bounded
 * per-runner table sized to the plan template count (maximum possible
 * `OP_SET_BASE` descriptors) is reserved and reused by the graph producer.
 * Non-kernel runners, base-reg plans (no width64 relocs) and host-less static
 * profiles pay no extra scratch bytes/calls. For runner-owned heap descriptor
 * buffers the scratch sits at the tail of `heap_descs`; for caller-supplied
 * `static_desc_buf` (exact `desc_need` capacity is honored and never
 * overflowed) the runner allocates a dedicated bounded reloc scratch at create
 * through the host allocator (`heap_descs` points to that reloc-only block and
 * destroy frees it). The warm inference path performs no allocation.
 */
size_t runner_reloc_scratch_bytes(const litenpu_runner_t *r, uint32_t templates_bytes)
{
    uint32_t count;

    if (r == NULL || r->dev == NULL || templates_bytes == 0u ||
        r->has_width64_reloc == 0u ||
        !runner_has_kernel_ops(r->dev) ||
        (templates_bytes % (uint32_t)LP_HWD_BYTES) != 0u) {
        return 0u;
    }
    /* templates_bytes is 32-bit and each descriptor yields 24 reloc bytes for
     * every 64 template bytes, so the product always fits a 32-bit size_t. */
    count = templates_bytes / (uint32_t)LP_HWD_BYTES;
    return (size_t)count * sizeof(lp_reloc_binding_reloc_t);
}

size_t runner_desc_alloc_bytes(const litenpu_runner_t *r, uint32_t templates_bytes)
{
    return (size_t)templates_bytes +
           runner_reloc_scratch_bytes(r, templates_bytes);
}

lp_reloc_binding_reloc_t *runner_kernel_reloc_scratch(
    const litenpu_runner_t *r,
    uint32_t               *cap_out)
{
    const lp_loaded_package_t *loaded;
    uint32_t                   tbytes;
    uint32_t                   cap;
    uint64_t                   need;

    if (cap_out != NULL) {
        *cap_out = 0u;
    }
    if (r == NULL || r->dev == NULL || r->rt_model == NULL ||
        r->has_width64_reloc == 0u ||
        !runner_has_kernel_ops(r->dev)) {
        return NULL;
    }
    loaded = litenpu_rt_model_get_loaded(r->rt_model);
    if (loaded == NULL || loaded->templates_bytes == 0u ||
        (loaded->templates_bytes % (uint32_t)LP_HWD_BYTES) != 0u) {
        return NULL;
    }
    tbytes = loaded->templates_bytes;
    cap = tbytes / (uint32_t)LP_HWD_BYTES;
    need = (uint64_t)cap * (uint64_t)sizeof(lp_reloc_binding_reloc_t);
    if (r->heap_descs != NULL && r->desc_is_caller) {
        /* Dedicated reloc-only host allocation for caller static_desc_buf. */
        if (cap_out != NULL) {
            *cap_out = cap;
        }
        return (lp_reloc_binding_reloc_t *)(void *)r->heap_descs;
    }
    if (r->heap_descs != NULL &&
        r->desc_buf == (litenpu_hw_tile_desc_t *)(void *)r->heap_descs) {
        if (cap_out != NULL) {
            *cap_out = cap;
        }
        return (lp_reloc_binding_reloc_t *)(void *)(
            (uint8_t *)r->heap_descs + (size_t)tbytes);
    }
    if (r->desc_buf != NULL && !r->desc_is_model_shared) {
        uint64_t capacity = (uint64_t)r->desc_cap *
                            (uint64_t)LP_HW_TILE_DESC_BYTES;
        if (capacity >= (uint64_t)tbytes + need) {
            if (cap_out != NULL) {
                *cap_out = cap;
            }
            return (lp_reloc_binding_reloc_t *)(void *)(
                (uint8_t *)(void *)r->desc_buf + (size_t)tbytes);
        }
    }
    return NULL;
}

static uint32_t runner_kg_prepared_base(const litenpu_runner_t *r)
{
    return (r != NULL) ? r->plan_info.hw_layers : 0u;
}

uint32_t runner_kg_prepared_count(const litenpu_runner_t *r)
{
    if (r == NULL || !r->plan_info.pure_hw_single_seg) {
        return 0u;
    }
    return (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
}

uint32_t runner_kg_capacity(const litenpu_runner_t *r)
{
    if (r == NULL || r->kg_cache == NULL) {
        return 0u;
    }
    return r->plan_info.hw_layers + runner_kg_prepared_count(r);
}

litenpu_kernel_graph_entry_t *runner_kg_prepared_entry_at(
    litenpu_runner_t *runner,
    uint32_t          entry_idx)
{
    uint32_t base;
    uint32_t count;

    if (runner == NULL || runner->kg_cache == NULL) {
        return NULL;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    if (count == 0u || entry_idx < base || entry_idx >= (base + count)) {
        return NULL;
    }
    return &runner->kg_cache[entry_idx];
}

/* Runner-Owned Synchronous Segment Graph Cache Helpers ----------------------------------------- */

static inline __attribute__((always_inline)) bool runner_kg_sync_cache_entry(
    const litenpu_runner_t              *runner,
    uint32_t                             segment_ordinal,
    litenpu_kernel_graph_entry_t       **entry_out)
{
    uint32_t cap;

    if (entry_out != NULL) {
        *entry_out = NULL;
    }
    if (runner == NULL || runner->kg_cache == NULL) {
        return false;
    }
    cap = runner->plan_info.hw_layers +
          (runner->plan_info.pure_hw_single_seg
               ? (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS : 0u);
    if (segment_ordinal >= cap) {
        return false;
    }
    if (entry_out != NULL) {
        *entry_out = &runner->kg_cache[segment_ordinal];
    }
    return true;
}

int litenpu_runner_kernel_graph_cache_prepare(
    litenpu_device_t                    *dev,
    litenpu_runner_t                    *runner,
    uint32_t                             segment_ordinal,
    const uint8_t                       *relocated_templates,
    uint32_t                             templates_len,
    uint32_t                             seg_off,
    uint32_t                             seg_len,
    const litenpu_binding_table_t       *bindings,
    const litenpu_template_key_cache_t  *template_cache,
    const lp_loaded_package_t           *loaded,
    bool                                *cache_entry_present_out,
    bool                                *handle_reused_out,
    litenpu_cmd_graph_t                 *graph)
{
    litenpu_kernel_graph_entry_t *cache_entry = NULL;
    litenpu_device_t             *rel_dev;
    litenpu_kernel_graph_key_t    cache_key;
    uint32_t                      handle_in = 0u;
    int                           rc;

    if (cache_entry_present_out != NULL) {
        *cache_entry_present_out = false;
    }
    if (handle_reused_out != NULL) {
        *handle_reused_out = false;
    }
    if (graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner_kg_sync_cache_entry(runner, segment_ordinal, &cache_entry)) {
        return LITENPU_OK;
    }
    if (cache_entry_present_out != NULL) {
        *cache_entry_present_out = true;
    }
    if (bindings == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rel_dev = (dev != NULL) ? dev : runner->dev;
    if (loaded == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_kernel_key_build_impl(runner, loaded,
                                      relocated_templates, templates_len,
                                      seg_off, seg_len,
                                      (uint32_t)bindings->valid_mask,
                                      cache_entry, template_cache, false,
                                      &cache_key);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (cache_entry->key_valid != 0u &&
        runner_kernel_key_eq(&cache_entry->key, &cache_key)) {
        handle_in = cache_entry->handle;
        if (handle_reused_out != NULL && handle_in != 0u) {
            *handle_reused_out = true;
        }
    } else {
        if (cache_entry->handle != 0u) {
            (void)litenpu_sched_kernel_graph_release_handle(
                rel_dev, &cache_entry->handle);
        }
        cache_entry->key       = cache_key;
        cache_entry->key_valid = 1u;
        cache_entry->handle    = 0u;
        handle_in              = 0u;
    }
    if (template_cache != NULL && template_cache->cacheable != 0u) {
        cache_entry->template_sig       = template_cache->signature;
        cache_entry->template_sig_valid = 1u;
    } else {
        cache_entry->template_sig       = 0ULL;
        cache_entry->template_sig_valid = 0u;
    }
    graph->kernel_graph_handle = handle_in;
    return LITENPU_OK;
}

void litenpu_runner_kernel_graph_cache_commit(
    litenpu_device_t        *dev,
    litenpu_runner_t        *runner,
    uint32_t                 segment_ordinal,
    litenpu_cmd_graph_t     *graph,
    int                      submit_rc)
{
    litenpu_kernel_graph_entry_t *cache_entry = NULL;

    if (graph == NULL) {
        return;
    }
    if (runner_kg_sync_cache_entry(runner, segment_ordinal, &cache_entry)) {
        cache_entry->handle = graph->kernel_graph_handle;
        return;
    }
    if (submit_rc != LITENPU_OK && graph->kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(dev, graph);
    }
}

void litenpu_runner_kernel_graph_cache_release_uncached(
    litenpu_device_t        *dev,
    litenpu_runner_t        *runner,
    uint32_t                 segment_ordinal,
    litenpu_cmd_graph_t     *graph)
{
    litenpu_kernel_graph_entry_t *cache_entry = NULL;

    if (graph == NULL) {
        return;
    }
    if (runner_kg_sync_cache_entry(runner, segment_ordinal, &cache_entry)) {
        return;
    }
    if (graph->kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(dev, graph);
    }
}

static bool runner_kg_handle_referenced(
    const litenpu_runner_t       *r,
    uint32_t                      handle,
    const litenpu_cmd_graph_t    *exclude_graph)
{
    const runner_async_hdr_t *hdr;
    runner_async_hdr_t       *hdr_mut;
    const litenpu_runner_batch_state_t *bs;
    uint32_t i;

    if (r == NULL || handle == 0u) {
        return false;
    }
    if (&r->active_graph != exclude_graph &&
        r->active_graph.kernel_graph_handle == handle) {
        return true;
    }
    hdr_mut = runner_async_state_get(r);
    hdr = hdr_mut;
    if (hdr != NULL) {
        for (i = 0u; i < hdr->slot_cap; ++i) {
            const runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
            if (st != NULL && st->active != 0u &&
                st->graph.kernel_graph_handle == handle &&
                &st->graph != exclude_graph) {
                return true;
            }
        }
    }
    bs = runner_batch_state_get((litenpu_runner_t *)(uintptr_t)r);
    if (bs != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS; ++i) {
            const litenpu_runner_batch_item_t *it = &bs->items[i];
            if (it->active != 0u &&
                it->graph.kernel_graph_handle == handle &&
                &it->graph != exclude_graph) {
                return true;
            }
        }
    }
    return false;
}

static void runner_kg_zero_graph_refs(
    litenpu_runner_t *r,
    uint32_t          handle)
{
    runner_async_hdr_t *hdr;
    litenpu_runner_batch_state_t *bs;
    uint32_t i;

    if (r == NULL || handle == 0u) {
        return;
    }
    if (r->active_graph.kernel_graph_handle == handle) {
        r->active_graph.kernel_graph_handle = 0u;
    }
    hdr = runner_async_state_get(r);
    if (hdr != NULL) {
        for (i = 0u; i < hdr->slot_cap; ++i) {
            runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
            if (st != NULL && st->graph.kernel_graph_handle == handle) {
                st->graph.kernel_graph_handle = 0u;
            }
        }
    }
    bs = runner_batch_state_get(r);
    if (bs != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS; ++i) {
            if (bs->items[i].graph.kernel_graph_handle == handle) {
                bs->items[i].graph.kernel_graph_handle = 0u;
            }
        }
    }
}

static bool runner_kg_try_release_entry_handle(
    litenpu_runner_t             *runner,
    litenpu_kernel_graph_entry_t *e)
{
    uint32_t h;

    if (e == NULL) {
        return true;
    }
    if (e->handle == 0u) {
        return true;
    }
    if (runner == NULL) {
        return false;
    }
    if (runner_kg_handle_referenced(runner, e->handle, NULL)) {
        return false;
    }
    h = e->handle;
    (void)litenpu_sched_kernel_graph_release_handle(runner->dev, &e->handle);
    runner_kg_zero_graph_refs(runner, h);
    litenpu_drv_memzero(e, sizeof(*e));
    return true;
}

static void runner_kg_drop_prepared_handle_no_destroy(
    litenpu_runner_t *runner,
    uint32_t          handle)
{
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (runner == NULL || runner->kg_cache == NULL || handle == 0u) {
        return;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->handle == handle) {
            e->handle             = 0u;
            e->key_valid          = 0u;
            e->template_sig       = 0ULL;
            e->template_sig_valid = 0u;
        }
    }
    runner_kg_zero_graph_refs(runner, handle);
}

void runner_kg_clear_prepared_entry(
    litenpu_runner_t *runner,
    uint32_t          entry_idx)
{
    litenpu_kernel_graph_entry_t *e = runner_kg_prepared_entry_at(runner,
                                                                 entry_idx);
    if (e == NULL) {
        return;
    }
    litenpu_drv_memzero(e, sizeof(*e));
}

static const litenpu_kernel_graph_entry_t *runner_kg_prepared_find_handle(
    const litenpu_runner_t *runner,
    uint32_t                handle,
    uint32_t               *entry_idx_out)
{
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (entry_idx_out != NULL) {
        *entry_idx_out = 0u;
    }
    if (runner == NULL || runner->kg_cache == NULL || handle == 0u) {
        return NULL;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    for (i = 0u; i < count; ++i) {
        const litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->handle == handle) {
            if (entry_idx_out != NULL) {
                *entry_idx_out = base + i;
            }
            return e;
        }
    }
    return NULL;
}

static bool runner_kg_prepared_key_cached(
    const litenpu_runner_t             *runner,
    uint32_t                            seg_off,
    uint32_t                            seg_len,
    uint32_t                            used_space_mask,
    const litenpu_template_key_cache_t *template_cache,
    litenpu_kernel_graph_key_t         *key_out,
    uint32_t                           *entry_idx_out)
{
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (runner == NULL || runner->kg_cache == NULL || key_out == NULL ||
        template_cache == NULL || template_cache->cacheable == 0u) {
        return false;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    for (i = 0u; i < count; ++i) {
        const litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->key_valid == 0u || e->handle == 0u ||
            e->template_sig_valid == 0u ||
            e->template_sig != template_cache->signature) {
            continue;
        }
        if (e->key.template_offset != seg_off ||
            e->key.template_size != seg_len ||
            e->key.num_descs !=
                (seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES) ||
            e->key.required_features !=
                litenpu_rt_model_get_loaded(runner->rt_model)->header.required_features ||
            e->key.used_space_mask != used_space_mask) {
            continue;
        }
        *key_out = e->key;
        if (entry_idx_out != NULL) {
            *entry_idx_out = base + i;
        }
        return true;
    }
    return false;
}

static bool runner_kg_entry_key_matches(
    const litenpu_kernel_graph_entry_t *e,
    const litenpu_kernel_graph_key_t   *key,
    const litenpu_template_key_cache_t *template_cache)
{
    if (e == NULL || key == NULL || e->key_valid == 0u || e->handle == 0u) {
        return false;
    }
    if (!runner_kernel_key_eq(&e->key, key)) {
        return false;
    }
    if (template_cache != NULL && template_cache->cacheable != 0u &&
        e->template_sig_valid != 0u &&
        e->template_sig != template_cache->signature) {
        return false;
    }
    return true;
}

static int runner_kg_pick_prepared_slot(
    litenpu_runner_t *runner,
    uint32_t          base,
    uint32_t          count,
    uint32_t         *chosen_out)
{
    uint32_t i;

    if (runner == NULL || chosen_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->key_valid == 0u && e->handle == 0u) {
            *chosen_out = base + i;
            return LITENPU_OK;
        }
    }
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->handle == 0u) {
            *chosen_out = base + i;
            return LITENPU_OK;
        }
    }
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (runner_kg_try_release_entry_handle(runner, e)) {
            *chosen_out = base + i;
            return LITENPU_OK;
        }
    }
    return LITENPU_ERR_POOL_EXHAUSTED;
}

int runner_kg_prepare_prepared(
    litenpu_runner_t                    *runner,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             used_space_mask,
    const litenpu_template_key_cache_t  *template_cache,
    uint32_t                            *handle_out,
    uint32_t                            *entry_idx_out,
    uint8_t                             *entry_new_out)
{
    litenpu_kernel_graph_key_t key;
    uint32_t base;
    uint32_t count;
    uint32_t i;
    uint32_t chosen = 0u;
    uint32_t seg_off;
    uint32_t seg_len;
    int      rc;

    if (handle_out != NULL) {
        *handle_out = 0u;
    }
    if (entry_idx_out != NULL) {
        *entry_idx_out = 0u;
    }
    if (entry_new_out != NULL) {
        *entry_new_out = 0u;
    }
    if (runner == NULL || runner->kg_cache == NULL || templates == NULL ||
        handle_out == NULL || entry_idx_out == NULL || entry_new_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    if (count == 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    seg_off = runner->plan_info.first_segment_offset_bytes;
    seg_len = runner->plan_info.first_segment_bytes;
    litenpu_drv_memzero(&key, sizeof(key));
    if (!runner_kg_prepared_key_cached(runner, seg_off, seg_len,
                                       used_space_mask, template_cache,
                                       &key, entry_idx_out)) {
        rc = runner_kernel_key_build(runner,
                                     litenpu_rt_model_get_loaded(runner->rt_model),
                                     templates, templates_len,
                                     seg_off, seg_len, used_space_mask,
                                     NULL, NULL, &key);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (i = 0u; i < count; ++i) {
            const litenpu_kernel_graph_entry_t *e =
                &runner->kg_cache[base + i];
            if (runner_kg_entry_key_matches(e, &key, template_cache)) {
                *entry_idx_out = base + i;
                break;
            }
        }
    }
    if (*entry_idx_out >= base && *entry_idx_out < (base + count) &&
        runner->kg_cache[*entry_idx_out].key_valid != 0u) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[*entry_idx_out];
        if (template_cache != NULL && template_cache->cacheable != 0u) {
            e->template_sig       = template_cache->signature;
            e->template_sig_valid = 1u;
        } else {
            e->template_sig       = 0ULL;
            e->template_sig_valid = 0u;
        }
        *handle_out    = e->handle;
        *entry_new_out = 0u;
        return LITENPU_OK;
    }
    *entry_idx_out = 0u;
    rc = runner_kg_pick_prepared_slot(runner, base, count, &chosen);
    if (rc != LITENPU_OK) {
        return rc;
    }
    /* Move a matching sync-cache handle (kg_cache[0]) into the prepared slot
     * so batch/async and sync share one owner/handle without duplicating a
     * graph_create or leaving a dangling handle in the sync cache. */
    {
        litenpu_kernel_graph_entry_t *e0 = &runner->kg_cache[0];
        litenpu_kernel_graph_entry_t *e  = &runner->kg_cache[chosen];
        if (runner_kg_entry_key_matches(e0, &key, template_cache)) {
            uint32_t h = e0->handle;
            if (e->handle != 0u &&
                !runner_kg_try_release_entry_handle(runner, e)) {
                return LITENPU_ERR_BUSY;
            }
            litenpu_drv_memzero(e0, sizeof(*e0));
            litenpu_drv_memzero(e, sizeof(*e));
            e->key       = key;
            e->key_valid = 1u;
            e->handle    = h;
            if (template_cache != NULL && template_cache->cacheable != 0u) {
                e->template_sig       = template_cache->signature;
                e->template_sig_valid = 1u;
            }
            *handle_out    = h;
            *entry_idx_out = chosen;
            *entry_new_out = 0u;
            return LITENPU_OK;
        }
    }
    {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[chosen];
        if (e->handle != 0u &&
            !runner_kg_try_release_entry_handle(runner, e)) {
            return LITENPU_ERR_BUSY;
        }
        litenpu_drv_memzero(e, sizeof(*e));
        e->key       = key;
        e->key_valid = 1u;
        e->handle    = 0u;
        if (template_cache != NULL && template_cache->cacheable != 0u) {
            e->template_sig       = template_cache->signature;
            e->template_sig_valid = 1u;
        }
        *handle_out    = 0u;
        *entry_idx_out = chosen;
        *entry_new_out = 1u;
    }
    return LITENPU_OK;
}

int runner_kg_ensure_prepared_graph(
    litenpu_runner_t          *runner,
    litenpu_cmd_graph_t       *graph,
    uint32_t                   entry_idx)
{
    litenpu_kernel_graph_entry_t *e;
    uint32_t                      kh;
    int                           rc;

    if (runner == NULL || graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    e = runner_kg_prepared_entry_at(runner, entry_idx);
    if (e == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    kh = graph->kernel_graph_handle;
    if (kh == 0u) {
        rc = litenpu_sched_ensure_kernel_graph(runner->dev, graph, &kh);
        if (rc != LITENPU_OK) {
            runner_kg_clear_prepared_entry(runner, entry_idx);
            graph->kernel_graph_handle = 0u;
            return rc;
        }
        graph->kernel_graph_handle = kh;
    }
    if (kh == 0u) {
        runner_kg_clear_prepared_entry(runner, entry_idx);
        return LITENPU_ERR_BACKEND;
    }
    if (e->handle != 0u && e->handle != kh) {
        uint32_t old = e->handle;
        if (runner_kg_handle_referenced(runner, old, NULL)) {
            return LITENPU_ERR_BUSY;
        }
        (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                        &e->handle);
        runner_kg_zero_graph_refs(runner, old);
    }
    e->handle = kh;
    return LITENPU_OK;
}

static void runner_kg_release_new_entry_on_submit_fail(
    litenpu_runner_t          *runner,
    litenpu_cmd_graph_t       *graph,
    uint32_t                   entry_idx,
    uint8_t                    entry_new)
{
    litenpu_kernel_graph_entry_t *e;

    if (runner == NULL || graph == NULL || entry_new == 0u) {
        return;
    }
    e = runner_kg_prepared_entry_at(runner, entry_idx);
    if (e == NULL || e->handle == 0u) {
        return;
    }
    if (runner_kg_handle_referenced(runner, e->handle, graph)) {
        return;
    }
    {
        uint32_t h = e->handle;
        (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                        &e->handle);
        if (graph->kernel_graph_handle == h) {
            graph->kernel_graph_handle = 0u;
        }
        litenpu_drv_memzero(e, sizeof(*e));
    }
}

void litenpu_runner_kernel_graph_commit_prepared(
    litenpu_runner_t          *runner,
    const litenpu_cmd_graph_t *graph)
{
    litenpu_kernel_graph_entry_t *e;
    uint32_t                      h;
    uint32_t                      entry_idx = 0u;

    if (runner == NULL || graph == NULL || runner_kg_capacity(runner) == 0u) {
        return;
    }
    h = graph->kernel_graph_handle;
    if (h == 0u) {
        return;
    }
    if (runner_kg_prepared_find_handle(runner, h, &entry_idx) != NULL) {
        return;
    }
    if (graph == &runner->active_graph) {
        e = &runner->kg_cache[0];
        if (e->handle == h) {
            return;
        }
        if (e->handle != 0u) {
            (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                            &e->handle);
        }
        e->handle = h;
        if (runner->active_graph.kernel_graph_handle == h) {
            runner->active_graph.kernel_graph_handle = 0u;
        }
        return;
    }
    {
        uint32_t base = runner_kg_prepared_base(runner);
        uint32_t count = runner_kg_prepared_count(runner);
        uint32_t i;
        for (i = 0u; i < count; ++i) {
            litenpu_kernel_graph_entry_t *pe = &runner->kg_cache[base + i];
            if (pe->key_valid != 0u) {
                continue;
            }
            if (pe->handle == h) {
                return;
            }
            if (pe->handle == 0u) {
                pe->handle = h;
                return;
            }
            if (runner_kg_try_release_entry_handle(runner, pe)) {
                pe->handle = h;
                return;
            }
        }
    }
}

static void runner_kg_commit_active(litenpu_runner_t *runner)
{
    uint32_t                      h;
    litenpu_kernel_graph_entry_t *e;

    if (runner == NULL || runner_kg_capacity(runner) == 0u) {
        return;
    }
    h = runner->active_graph.kernel_graph_handle;
    if (h == 0u) {
        return;
    }
    e = &runner->kg_cache[0];
    if (e->handle == h) {
        return;
    }
    if (e->handle != 0u) {
        (void)litenpu_sched_kernel_graph_release_handle(runner->dev, &e->handle);
    }
    e->handle = h;
}

int litenpu_runner_kernel_graph_bind_request(
    litenpu_runner_t        *runner,
    litenpu_runner_async_t  *request,
    uint32_t                *handle_out,
    litenpu_binding_table_t *bindings_out)
{
    litenpu_cmd_graph_t *graph;
    uint32_t             kh = 0u;
    int                  rc;

    if (runner == NULL || request == NULL || handle_out == NULL ||
        bindings_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    graph = request->prepared_graph;
    if (graph == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = litenpu_sched_ensure_kernel_graph(runner->dev, graph, &kh);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (kh == 0u) {
        return LITENPU_ERR_BACKEND;
    }
    litenpu_runner_kernel_graph_commit_prepared(runner, graph);
    *handle_out   = kh;
    *bindings_out = request->prepared_bindings;
    return LITENPU_OK;
}

void runner_kg_active_submit_result(litenpu_runner_t *runner, int submit_rc)
{
    if (runner == NULL) {
        return;
    }
    if (runner_kg_capacity(runner) > 0u) {
        if ((submit_rc == LITENPU_ERR_NOT_FOUND ||
             submit_rc == LITENPU_ERR_INVALID_ARG) &&
            runner->active_graph.kernel_graph_handle == 0u) {
            /* Scheduler already destroyed the stale handle; clear cache only. */
            runner->kg_cache[0].handle = 0u;
        } else if (runner->active_graph.kernel_graph_handle != 0u) {
            runner_kg_commit_active(runner);
        }
    } else if (submit_rc != LITENPU_OK &&
               runner->active_graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &runner->active_graph);
    }
}

void runner_kg_prepared_submit_result(
    litenpu_runner_t    *runner,
    litenpu_cmd_graph_t *graph,
    uint32_t             handle_before_submit,
    uint32_t             entry_idx,
    uint8_t              entry_new,
    bool                 kernel_mode,
    int                  submit_rc)
{
    if (runner == NULL || graph == NULL) {
        return;
    }
    if (kernel_mode) {
        if (submit_rc == LITENPU_OK) {
            if (graph->kernel_graph_handle != 0u) {
                litenpu_runner_kernel_graph_commit_prepared(runner, graph);
            }
        } else if (submit_rc == LITENPU_ERR_NOT_FOUND ||
                   submit_rc == LITENPU_ERR_INVALID_ARG) {
            if (graph->kernel_graph_handle == 0u) {
                /* Scheduler already destroyed/cleared the stale graph handle;
                 * clear cache ownership without issuing a second graph_destroy. */
                runner_kg_drop_prepared_handle_no_destroy(runner,
                                                          handle_before_submit);
            } else {
                /* Validation failed before scheduler touched the handle: release
                 * only a newly created unreferenced handle; cached/shared owns it. */
                runner_kg_release_new_entry_on_submit_fail(
                    runner, graph, entry_idx, entry_new);
            }
        } else {
            /* Non-stale failure: release a freshly created, unreferenced handle;
             * a shared/cached handle retains cache ownership. */
            runner_kg_release_new_entry_on_submit_fail(runner, graph,
                                                       entry_idx, entry_new);
        }
    } else if (submit_rc != LITENPU_OK &&
               graph->kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev, graph);
    }
}

void litenpu_runner_kernel_graph_invalidate_active(litenpu_runner_t *runner)
{
    litenpu_kernel_graph_entry_t *e = NULL;
    uint32_t h_active;
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (runner == NULL) {
        return;
    }
    if (runner_kg_capacity(runner) > 0u) {
        base  = runner_kg_prepared_base(runner);
        count = runner_kg_prepared_count(runner);
        for (i = 0u; i < count; ++i) {
            litenpu_kernel_graph_entry_t *pe = &runner->kg_cache[base + i];
            if (pe->handle != 0u) {
                uint32_t h = pe->handle;
                (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                                &pe->handle);
                runner_kg_zero_graph_refs(runner, h);
            }
            litenpu_drv_memzero(pe, sizeof(*pe));
        }
        e = &runner->kg_cache[0];
    }
    h_active = runner->active_graph.kernel_graph_handle;
    if (h_active != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &runner->active_graph);
    }
    if (e != NULL) {
        if (e->handle == h_active) {
            e->handle = 0u;
        } else if (e->handle != 0u) {
            uint32_t old = e->handle;
            if (runner->active_graph.kernel_graph_handle == old) {
                runner->active_graph.kernel_graph_handle = 0u;
            }
            (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                             &e->handle);
        }
    } else if (runner->active_graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &runner->active_graph);
    }
}

uint32_t runner_kg_prepare_active(
    litenpu_runner_t                    *r,
    const litenpu_kernel_graph_key_t    *key,
    const litenpu_template_key_cache_t  *template_cache)
{
    litenpu_kernel_graph_entry_t *e;

    if (r == NULL) {
        return 0u;
    }
    if (runner_kg_capacity(r) == 0u) {
        if (r->active_graph.kernel_graph_handle != 0u) {
            (void)litenpu_sched_kernel_graph_release(r->dev,
                                                     &r->active_graph);
        }
        return 0u;
    }
    if (key == NULL) {
        return 0u;
    }
    e = &r->kg_cache[0];
    if (e->key_valid != 0u && runner_kernel_key_eq(&e->key, key)) {
        if (template_cache != NULL && template_cache->cacheable != 0u) {
            e->template_sig       = template_cache->signature;
            e->template_sig_valid = 1u;
        } else {
            e->template_sig       = 0ULL;
            e->template_sig_valid = 0u;
        }
        return e->handle;
    }
    {
        uint32_t base  = runner_kg_prepared_base(r);
        uint32_t count = runner_kg_prepared_count(r);
        uint32_t i;

        for (i = 0u; i < count; ++i) {
            litenpu_kernel_graph_entry_t *pe = &r->kg_cache[base + i];
            if (!runner_kg_entry_key_matches(pe, key, template_cache)) {
                continue;
            }
            {
                uint32_t h = pe->handle;
                if (e->handle != 0u) {
                    uint32_t old = e->handle;
                    if (r->active_graph.kernel_graph_handle == old) {
                        r->active_graph.kernel_graph_handle = 0u;
                    }
                    (void)litenpu_sched_kernel_graph_release_handle(
                        r->dev, &e->handle);
                }
                litenpu_drv_memzero(e, sizeof(*e));
                e->key       = *key;
                e->key_valid = 1u;
                e->handle    = h;
                if (template_cache != NULL &&
                    template_cache->cacheable != 0u) {
                    e->template_sig       = template_cache->signature;
                    e->template_sig_valid = 1u;
                } else {
                    e->template_sig       = 0ULL;
                    e->template_sig_valid = 0u;
                }
                litenpu_drv_memzero(pe, sizeof(*pe));
                return h;
            }
        }
    }
    if (e->handle != 0u) {
        uint32_t old = e->handle;
        if (r->active_graph.kernel_graph_handle == old) {
            r->active_graph.kernel_graph_handle = 0u;
        }
        (void)litenpu_sched_kernel_graph_release_handle(r->dev, &e->handle);
    }
    e->key       = *key;
    e->key_valid = 1u;
    e->handle    = 0u;
    if (template_cache != NULL && template_cache->cacheable != 0u) {
        e->template_sig       = template_cache->signature;
        e->template_sig_valid = 1u;
    } else {
        e->template_sig       = 0ULL;
        e->template_sig_valid = 0u;
    }
    return 0u;
}

void runner_kg_detach_active_mirror(litenpu_runner_t *r)
{
    if (r == NULL || runner_kg_capacity(r) == 0u) {
        return;
    }
    runner_kg_commit_active(r);
    r->active_graph.kernel_graph_handle = 0u;
}

void runner_kg_release_all(litenpu_runner_t *r)
{
    uint32_t cap;
    uint32_t i;

    if (r == NULL) {
        return;
    }
    cap = runner_kg_capacity(r);
    if (cap > 0u) {
        if (r->active_graph.kernel_graph_handle != 0u) {
            runner_kg_commit_active(r);
        }
        for (i = 0u; i < cap; ++i) {
            if (r->kg_cache[i].handle != 0u) {
                uint32_t old = r->kg_cache[i].handle;
                if (r->active_graph.kernel_graph_handle == old) {
                    r->active_graph.kernel_graph_handle = 0u;
                }
                (void)litenpu_sched_kernel_graph_release_handle(
                    r->dev, &r->kg_cache[i].handle);
            }
            litenpu_drv_memzero(&r->kg_cache[i], sizeof(r->kg_cache[i]));
        }
    }
    if (r->active_graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(r->dev, &r->active_graph);
    }
}
