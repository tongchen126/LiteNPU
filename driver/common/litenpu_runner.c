/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner - lifecycle/init/destroy,
 * host/device helpers and introspection after the mechanical runner split
 * (synchronous/async/batch execution lives in `litenpu_runner_async.c`;
 * template/kg/IO/rows helpers live in their `litenpu_runner_*.c` modules).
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

LITENPU_STATIC_ASSERT(sizeof(struct litenpu_runner) <= LITENPU_POOL_RUNNER_SLOT_BYTES,
                      runner_fits_pool_slot);

/* Host / Device Allocation Helpers ------------------------------------------------------------- */

void *runner_host_alloc(litenpu_device_t *dev, size_t size, size_t align)
{
    if (dev == NULL || dev->hooks.host_alloc == NULL || size == 0u) {
        return NULL;
    }
    return dev->hooks.host_alloc(dev->hooks.user_ctx, size, align);
}

static void runner_host_free(litenpu_device_t *dev, void *ptr)
{
    if (dev != NULL && dev->hooks.host_free != NULL && ptr != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ptr);
    }
}

bool runner_has_host_alloc(const litenpu_device_t *dev)
{
    return (dev != NULL &&
            dev->hooks.host_alloc != NULL &&
            dev->hooks.host_free != NULL);
}


/* Lifecycle Helpers ---------------------------------------------------------------------------- */

static int runner_alloc_struct(litenpu_device_t *dev, litenpu_runner_t **out)
{
    litenpu_runner_t *r = NULL;
    void             *pool_block = NULL;
    int32_t           slot = -1;
    int               rc;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = NULL;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((dev->hooks.host_alloc == NULL) != (dev->hooks.host_free == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dev->hooks.host_alloc != NULL) {
        r = (litenpu_runner_t *)runner_host_alloc(dev, sizeof(struct litenpu_runner),
                                                  (size_t)LITENPU_ALIGN_BYTES);
        if (r == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r, sizeof(*r));
        r->owns_heap_runner = true;
        r->static_slot      = -1;
    } else {
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_RUNNER,
                                sizeof(struct litenpu_runner), &pool_block, &slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r = (litenpu_runner_t *)pool_block;
        litenpu_drv_memzero(r, sizeof(*r));
        r->owns_heap_runner = false;
        r->static_slot      = slot;
    }
    r->pool_desc_slot    = -1;
    r->pool_stream_slot  = -1;
    r->pool_scratch_slot = -1;
    r->dev = dev;
    *out = r;
    return LITENPU_OK;
}

static int runner_init_common(
    litenpu_runner_t              *r,
    litenpu_rt_model_t            *rt,
    bool                           owns_rt,
    const litenpu_runner_cfg_t    *cfg_in)
{
    litenpu_device_t            *dev;
    litenpu_runner_cfg_t         eff_cfg;
    litenpu_rt_workspace_cfg_t   wcfg;
    const lp_loaded_package_t   *loaded;
    void                        *pool_block = NULL;
    bool                         has_host;
    bool                         shared_template;
    uint32_t                     tbytes;
    uint32_t                     desc_need;
    uint32_t                     i;
    int                          rc;

    if (r == NULL || rt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    dev = r->dev;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (cfg_in != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg_in, sizeof(eff_cfg));
    } else {
        litenpu_runner_cfg_init_default(&eff_cfg);
    }
    if (eff_cfg.timeout_ms == 0u) {
        eff_cfg.timeout_ms = (dev->default_timeout_ms != 0u)
            ? dev->default_timeout_ms
            : (uint32_t)LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    }
    if (eff_cfg.fallback_policy != LITENPU_FALLBACK_AUTO_CPU &&
        eff_cfg.fallback_policy != LITENPU_FALLBACK_DISABLED &&
        eff_cfg.fallback_policy != LITENPU_FALLBACK_FORCE_CPU) {
        return LITENPU_ERR_INVALID_ARG;
    }
    loaded = litenpu_rt_model_get_loaded(rt);
    if (!litenpu_rt_model_is_initialized(rt) ||
        litenpu_rt_model_get_device(rt) != dev ||
        loaded == NULL || loaded->pkg == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    r->num_cores = litenpu_get_num_cores(dev);
    if (r->num_cores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (eff_cfg.preferred_core != LITENPU_CORE_ANY &&
        eff_cfg.preferred_core >= r->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((litenpu_rt_model_num_inputs(rt) > 0u &&
         litenpu_rt_model_get_inputs(rt) == NULL) ||
        (litenpu_rt_model_num_outputs(rt) > 0u &&
         litenpu_rt_model_get_outputs(rt) == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    r->cfg         = eff_cfg;
    r->rt_model    = rt;
    r->owns_rt_model = owns_rt;
    r->rt_ready    = true;
    r->pkg_blob    = litenpu_rt_model_get_pkg_blob(rt);
    r->inputs      = litenpu_rt_model_get_inputs(rt);
    r->outputs     = litenpu_rt_model_get_outputs(rt);
    r->num_inputs  = litenpu_rt_model_num_inputs(rt);
    r->num_outputs = litenpu_rt_model_num_outputs(rt);
    litenpu_drv_memzero(r->io_cache_ins, sizeof(r->io_cache_ins));
    litenpu_drv_memzero(r->io_cache_outs, sizeof(r->io_cache_outs));
    r->num_layers            = loaded->plan.step_count;
    r->num_steps             = loaded->plan.step_count;
    r->source_op_count       = loaded->plan.source_op_count;
    r->required_features     = loaded->header.required_features;
    r->total_arena_bytes     = loaded->plan.total_arena_bytes;
    r->total_onchip_bytes    = loaded->plan.total_onchip_bytes;
    r->workspace_bytes       = loaded->workspace_bytes;
    r->model_resident_bytes  = loaded->model_resident_bytes;
    r->onchip_required_bytes = loaded->onchip_required_bytes;

    if (loaded->plan_cache != NULL) {
        r->plan_info = loaded->plan_cache->plan_info;
    } else {
        rc = litenpu_exec_inspect_plan(rt, &r->plan_info);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    r->hw_layers           = r->plan_info.hw_layers;
    r->cpu_fallback_layers = r->plan_info.cpu_fallback_layers;
    /* DISABLED rejects genuine CPU operator fallback layers only. Frozen layout-only
     * mechanics (COPY_STRIDED/PAD_TAIL/TRANSPOSE/QUANTIZE/DEQUANTIZE/SYNC_RANGE)
     * execute in declared order on the host path but are not operator fallback. */
    if (r->cfg.fallback_policy == LITENPU_FALLBACK_DISABLED &&
        r->plan_info.cpu_fallback_layers > 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    /* A model loaded with `omit_device_params_bo` (`FALLBACK_DISABLED` on pure-HW
     * plans) omits v6 buffer slot[3] (CPU fallback params) from device VRAM;
     * reject an explicit `FORCE_CPU` context override fail-fast instead of
     * failing mid-run. */
    if (r->cfg.fallback_policy == LITENPU_FALLBACK_FORCE_CPU &&
        loaded->constants_bytes > 0u) {
        const litenpu_rt_slot_t *s3 = litenpu_rt_model_get_slot(rt, 3u);
        if (s3 != NULL && s3->plan_size_bytes > 0ULL && s3->bo == NULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    tbytes = loaded->templates_bytes;
    if ((tbytes % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    desc_need = tbytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
    if (eff_cfg.static_desc_buf != NULL &&
        eff_cfg.static_desc_cap < desc_need) {
        return LITENPU_ERR_BOUNDS;
    }

    has_host = runner_has_host_alloc(dev);

    r->has_width64_reloc = 0u;
    if (loaded->plan_cache != NULL) {
        r->has_width64_reloc =
            ((loaded->plan_cache->flags & LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC) != 0u)
                ? 1u : 0u;
    } else {
        for (i = 0u; i < loaded->reloc_count; ++i) {
            lp_reloc_t rel;
            litenpu_drv_memzero(&rel, sizeof(rel));
            rc = lp_load_read_reloc(loaded, i, &rel);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (rel.width == (uint8_t)LP_RELOC_WIDTH_64) {
                r->has_width64_reloc = 1u;
                break;
            }
        }
    }
    shared_template = (!has_host &&
                       eff_cfg.enable_hw_baking &&
                       eff_cfg.static_desc_buf == NULL &&
                       tbytes > 0u &&
                       litenpu_rt_model_get_shared_templates(rt) != NULL &&
                       litenpu_rt_model_get_shared_templates_bytes(rt) == tbytes &&
                       tbytes <= (uint32_t)LITENPU_MODEL_TEMPLATE_SLOT_BYTES);

    r->batch_supported_cached =
        runner_batch_supported_model_raw(r) ? 1u : 0u;
    r->batch_state_bytes_cached = (r->batch_supported_cached != 0u)
        ? runner_batch_state_bytes_raw(r) : 0u;
    r->batch_support_ready = 1u;

    if (runner_has_kernel_ops(dev) && has_host && r->plan_info.hw_layers > 0u) {
        uint32_t prepared_cap = r->plan_info.pure_hw_single_seg
            ? (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS : 0u;
        uint32_t kg_cap = r->plan_info.hw_layers;
        size_t   kg_bytes;
        size_t   batch_bytes = runner_batch_state_bytes(r);
        void    *kg_mem;

        if (kg_cap > (UINT32_MAX - prepared_cap)) {
            return LITENPU_ERR_NO_MEM;
        }
        kg_cap += prepared_cap;
        kg_bytes = (size_t)kg_cap * sizeof(litenpu_kernel_graph_entry_t);

        kg_mem = runner_host_alloc(dev, kg_bytes, 64u);
        if (kg_mem == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(kg_mem, kg_bytes);
        r->kg_cache = (litenpu_kernel_graph_entry_t *)kg_mem;
        if (batch_bytes != 0u) {
            void *batch_mem = runner_host_alloc(dev, batch_bytes, 64u);
            if (batch_mem == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            rc = runner_batch_state_init(r, batch_mem, batch_bytes);
            if (rc != LITENPU_OK) {
                runner_host_free(dev, batch_mem);
                return rc;
            }
        }
    }

    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = eff_cfg.preferred_core;
    /* Public contexts/sessions/adapters transparently fall back the ONCHIP
     * workspace to DDR ARENA when all compatible cores lack per-core ONCHIP
     * capacity; direct runtime workspace init stays strict by default. */
    wcfg.allow_onchip_ddr_fallback = true;
    /* FORCE_CPU executes every declared step on the host CPU through slot host
     * pointers; map planned ONCHIP workspace slots to host-visible DDR ARENA
     * up front instead of allocating a host-pointer-less ONCHIP BO. */
    wcfg.force_ddr_workspace =
        (eff_cfg.fallback_policy == LITENPU_FALLBACK_FORCE_CPU);
    {
        litenpu_runner_scratch_layout_t layout;
        uint64_t need;
        rc = litenpu_runner_scratch_layout_calc(
            NULL, (size_t)(~(size_t)0u), r->num_inputs, r->num_outputs,
            litenpu_rt_model_slot_count(r->rt_model),
            (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS,
            &layout);
        if (rc != LITENPU_OK) {
            return rc;
        }
        need = (uint64_t)layout.required_bytes;
        if (!has_host && eff_cfg.static_arena_buf == NULL &&
            need > (uint64_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES) {
            /*
             * Static pool scratch is fixed at LITENPU_RUNNER_STATIC_SCRATCH_BYTES;
             * the layout helper/static assert budget covers every static-profile
             * model (32/32/16/4 worst case <= 20,480 B). Reject an oversized
             * request deterministically instead of silently shrinking async
             * slot capacity.
             */
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }
        wcfg.scratch_bytes = need;
    }
    if (has_host) {
        rc = litenpu_rt_workspace_create(dev, rt, &wcfg, &r->ws_dyn);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r->ws         = r->ws_dyn;
        r->ws_dynamic = true;
        r->ws_ready   = true;
    } else {
        if (eff_cfg.static_arena_buf != NULL) {
            wcfg.static_scratch_buf   = eff_cfg.static_arena_buf;
            wcfg.static_scratch_bytes = eff_cfg.static_arena_bytes;
        } else {
            pool_block = NULL;
            rc = litenpu_pool_claim(
                dev->pool, LITENPU_POOL_RUNNER_SCRATCH,
                (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
                &pool_block, &r->pool_scratch_slot);
            if (rc != LITENPU_OK) {
                return rc;
            }
            wcfg.static_scratch_buf   = pool_block;
            wcfg.static_scratch_bytes = (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES;
        }
        /*
         * Runner templates live in model-shared or runner descriptor/stream
         * buffers; workspace scratch only carries per-runner cache/async state,
         * sized above and validated against the static scratch pool slot
         * (explicit ARENA_TOO_SMALL above, no silent shrink). The static
         * embedded workspace links the runner-owned sync sidecar.
         */
        wcfg.sync_state = &r->ws_owned_sync;
        rc = litenpu_rt_workspace_init(&r->ws_owned, dev, rt, &wcfg);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r->ws         = &r->ws_owned;
        r->ws_dynamic = false;
        r->ws_ready   = true;
    }
    r->caps           = *litenpu_rt_workspace_get_caps(r->ws);
    r->effective_core = litenpu_rt_workspace_get_core_id(r->ws);

    runner_cache_init(r);
    rc = runner_async_state_init(r);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_rt_workspace_build_binding_table(rt, r->ws, &r->bindings);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (eff_cfg.static_desc_buf != NULL) {
        r->desc_buf       = eff_cfg.static_desc_buf;
        r->desc_cap       = eff_cfg.static_desc_cap;
        r->desc_is_caller = true;
        /*
         * Caller-owned descriptor storage is never used for reloc scratch
         * overflow (exact `desc_cap == desc_need` is valid). Kernel-mode
         * width64 plans get a dedicated bounded reloc table allocated once
         * at create through the host allocator; `heap_descs` owns that block
         * and runner destroy frees it. Non-kernel/base-reg/no-width64 plans
         * allocate nothing extra.
         */
        if (has_host) {
            size_t reloc_bytes = runner_reloc_scratch_bytes(r, tbytes);
            if (reloc_bytes > 0u) {
                void *reloc_mem = runner_host_alloc(
                    dev, reloc_bytes, (size_t)LITENPU_ALIGN_BYTES);
                if (reloc_mem == NULL) {
                    return LITENPU_ERR_NO_MEM;
                }
                litenpu_drv_memzero(reloc_mem, reloc_bytes);
                r->heap_descs = reloc_mem;
            }
        }
    } else if (shared_template) {
        r->desc_buf              = (litenpu_hw_tile_desc_t *)(uintptr_t)
            litenpu_rt_model_get_shared_templates(rt);
        r->desc_cap              = desc_need;
        r->desc_is_model_shared  = true;
    } else if (has_host) {
        /*
         * Allocate the runner-owned baked descriptor buffer once at create so
         * the first inference performs no hidden template-buffer allocation;
         * template relocation/baking itself remains lazy on first use.
         */
        if (tbytes > 0u) {
            size_t desc_alloc = runner_desc_alloc_bytes(r, tbytes);
            void *mem = runner_host_alloc(dev, desc_alloc,
                                          (size_t)LITENPU_ALIGN_BYTES);
            if (mem == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            r->heap_descs = mem;
            r->desc_buf   = (litenpu_hw_tile_desc_t *)mem;
            r->desc_cap   = desc_need;
        }
    } else if (eff_cfg.enable_hw_baking) {
        if (desc_need > (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        pool_block = NULL;
        rc = litenpu_pool_claim(
            dev->pool, LITENPU_POOL_RUNNER_DESCS,
            (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
            &pool_block, &r->pool_desc_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r->desc_buf       = (litenpu_hw_tile_desc_t *)pool_block;
        r->desc_cap       = (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP;
        r->desc_is_static = true;
    }

    if (has_host) {
        /* Stream relocation storage is allocated lazily only on non-baked paths. */
    } else if (!shared_template && !eff_cfg.enable_hw_baking && tbytes > 0u) {
        /* Non-baked runners always relocate through the stream buffer; claim now so
         * create reports static stream capacity/pool exhaustion deterministically. */
        if (desc_need > (uint32_t)LITENPU_RUNNER_STATIC_STREAM_CAP) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        pool_block = NULL;
        rc = litenpu_pool_claim(
            dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS,
            (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t),
            &pool_block, &r->pool_stream_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        {
            uint32_t slices = (uint32_t)LITENPU_RUNNER_STATIC_STREAM_CAP /
                              desc_need;
            if (slices > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
                slices = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
            }
            if (slices == 0u) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            r->stream_desc_buf     = (litenpu_hw_tile_desc_t *)pool_block;
            r->stream_desc_cap     = desc_need * slices;
            r->stream_is_static    = true;
            r->stream_slice_stride = desc_need;
            r->stream_slice_count  = slices;
        }
    }
    /* Baking-enabled non-shared static runners use their runner descriptor slot for
     * baked templates and claim a stream slot lazily in `runner_ensure_stream_buf()`
     * only if a runtime override/fallback actually needs stream relocation. */

    /*
     * Model-owned shared templates are already baked at attach time; borrowed
     * read-only by every context. Caller-supplied static descriptor storage
     * keeps the legacy create-time populate contract. Runner-owned storage is
     * baked/relocated on first use so create/init does not pay for unused
     * baked/stream templates.
     */
    if (eff_cfg.enable_hw_baking && tbytes > 0u) {
        if (shared_template) {
            uint64_t bsig = 0ULL;
            r->baked_len = tbytes;
            if (runner_template_sig_baked(r, NULL, &bsig) == LITENPU_OK) {
                runner_baked_cache_store(r, (const uint8_t *)r->desc_buf,
                                         r->baked_len, bsig);
            }
        } else if (r->desc_is_caller) {
            uint64_t bsig = 0ULL;
            rc = runner_relocate_templates_to(
                r, NULL,
                (uint8_t *)r->desc_buf,
                (uint64_t)r->desc_cap * (uint64_t)LP_HW_TILE_DESC_BYTES,
                &r->baked_len);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (runner_template_sig_baked(r, NULL, &bsig) == LITENPU_OK) {
                runner_baked_cache_store(r, (const uint8_t *)r->desc_buf,
                                         r->baked_len, bsig);
            }
        }
    }

    /* Active async descriptor storage. */
    if (r->num_inputs <= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO &&
        r->num_outputs <= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO) {
        r->active_ins  = r->static_active_ins;
        r->active_outs = r->static_active_outs;
    } else if (has_host) {
        size_t in_bytes  = (size_t)((r->num_inputs > 0u) ? r->num_inputs : 1u) *
                           sizeof(litenpu_runner_in_t);
        size_t out_bytes = (size_t)((r->num_outputs > 0u) ? r->num_outputs : 1u) *
                           sizeof(litenpu_runner_out_t);
        r->heap_active_ins = runner_host_alloc(dev, in_bytes, 16u);
        if (r->heap_active_ins == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        r->heap_active_outs = runner_host_alloc(dev, out_bytes, 16u);
        r->active_ins  = (litenpu_runner_in_t *)r->heap_active_ins;
        r->active_outs = (litenpu_runner_out_t *)r->heap_active_outs;
        if (r->heap_active_outs == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r->heap_active_ins, in_bytes);
        litenpu_drv_memzero(r->heap_active_outs, out_bytes);
    } else {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO; ++i) {
        litenpu_drv_memzero(&r->static_active_ins[i], sizeof(r->static_active_ins[i]));
        litenpu_drv_memzero(&r->static_active_outs[i], sizeof(r->static_active_outs[i]));
    }
    return LITENPU_OK;
}

/* Public Default Config, Size & Package Runner Construction ------------------------------------ */

void litenpu_runner_cfg_init_default(litenpu_runner_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy  = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->timeout_ms       = LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    cfg->enable_hw_baking = true;
}

int litenpu_runner_create(
    litenpu_device_t           *dev,
    const void                 *pkg_blob,
    size_t                      pkg_bytes,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out)
{
    litenpu_runner_t         *r = NULL;
    litenpu_rt_model_cfg_t    rt_cfg;
    int                       rc;

    if (dev == NULL || pkg_blob == NULL || runner_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *runner_out = NULL;
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)UINT32_MAX) {
        return LITENPU_ERR_BOUNDS;
    }
#endif
    rc = runner_alloc_struct(dev, &r);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_rt_model_cfg_init_default(&rt_cfg);
    rt_cfg.preferred_core = (cfg != NULL) ? cfg->preferred_core : LITENPU_CORE_ANY;
    rt_cfg.copy_pkg_blob  = runner_has_host_alloc(dev);
    r->owns_rt_model      = true;
    rc = litenpu_rt_model_init(&r->rt_owned, dev, pkg_blob, pkg_bytes, &rt_cfg);
    if (rc != LITENPU_OK) {
        litenpu_runner_destroy(r);
        return rc;
    }
    r->rt_model = &r->rt_owned;
    r->rt_ready = true;
    rc = runner_init_common(r, &r->rt_owned, true, cfg);
    if (rc != LITENPU_OK) {
        litenpu_runner_destroy(r);
        return rc;
    }
    *runner_out = r;
    return LITENPU_OK;
}

int litenpu_runner_create_from_model(
    litenpu_device_t           *dev,
    const struct litenpu_model *model,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out)
{
    litenpu_rt_model_t *rt;
    litenpu_runner_t   *r = NULL;
    int                 rc;

    if (dev == NULL || model == NULL || runner_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *runner_out = NULL;
    rt = litenpu_model_get_rt_model(model);
    if (rt == NULL || !litenpu_rt_model_is_initialized(rt) ||
        litenpu_rt_model_get_device(rt) != dev) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_alloc_struct(dev, &r);
    if (rc != LITENPU_OK) {
        return rc;
    }
    r->rt_model      = rt;
    r->owns_rt_model = false;
    r->rt_ready      = true;
    rc = runner_init_common(r, rt, false, cfg);
    if (rc != LITENPU_OK) {
        litenpu_runner_destroy(r);
        return rc;
    }
    *runner_out = r;
    return LITENPU_OK;
}

void litenpu_runner_destroy(litenpu_runner_t *runner)
{
    litenpu_device_t *dev;
    litenpu_pool_t   *pool;
    bool              owns_heap;
    int32_t           slot;
    int32_t           desc_slot;
    int32_t           stream_slot;
    int32_t           scratch_slot;

    if (runner == NULL) {
        return;
    }
    dev          = runner->dev;
    pool         = (dev != NULL) ? dev->pool : NULL;
    owns_heap    = runner->owns_heap_runner;
    slot         = runner->static_slot;
    desc_slot    = runner->pool_desc_slot;
    stream_slot  = runner->pool_stream_slot;
    scratch_slot = runner->pool_scratch_slot;

    litenpu_runner_abort_batch_all(runner);
    if (runner->async_active) {
        if (runner_has_multi_async(runner)) {
            runner_async_destroy_wait_multi(runner);
        } else {
            runner_async_destroy_wait(runner);
        }
    }
    /* Release all cached/active kernel graph handles after async drain, exactly once. */
    runner_kg_release_all(runner);
    /* Release cached `run_batch_ext()` staging BOs BEFORE workspace scratch teardown. */
    if (dev != NULL && runner->ws_ready) {
        runner_io_cache_t *c = runner_cache_ptr(runner);
        if (c != NULL &&
            c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
            c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION) {
            if (c->batch_out_stage_bo != NULL) {
                if (c->batch_out_stage_bo->in_use != 0u &&
                    c->batch_out_stage_gen != 0u &&
                    c->batch_out_stage_bo->generation == c->batch_out_stage_gen) {
                    (void)litenpu_bo_free(dev, c->batch_out_stage_bo);
                }
                c->batch_out_stage_bo    = NULL;
                c->batch_out_stage_bytes = 0ULL;
                c->batch_out_stage_gen   = 0u;
            }
            if (c->batch_in_stage_bo != NULL) {
                if (c->batch_in_stage_bo->in_use != 0u &&
                    c->batch_in_stage_gen != 0u &&
                    c->batch_in_stage_bo->generation == c->batch_in_stage_gen) {
                    (void)litenpu_bo_free(dev, c->batch_in_stage_bo);
                }
                c->batch_in_stage_bo    = NULL;
                c->batch_in_stage_bytes = 0ULL;
                c->batch_in_stage_gen   = 0u;
            }
        }
    }
    if (runner->ws_dynamic && runner->ws_dyn != NULL) {
        litenpu_rt_workspace_destroy(runner->ws_dyn);
    } else if (runner->ws_ready && runner->ws == &runner->ws_owned) {
        litenpu_rt_workspace_fini(&runner->ws_owned);
    }
    if (runner->owns_rt_model && runner->rt_ready &&
        runner->rt_model == &runner->rt_owned) {
        litenpu_rt_model_fini(&runner->rt_owned);
    }
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (runner->heap_descs != NULL) {
            runner_host_free(dev, runner->heap_descs);
        }
        if (runner->heap_stream_descs != NULL) {
            runner_host_free(dev, runner->heap_stream_descs);
        }
        if (runner->heap_active_ins != NULL) {
            runner_host_free(dev, runner->heap_active_ins);
        }
        if (runner->heap_active_outs != NULL) {
            runner_host_free(dev, runner->heap_active_outs);
        }
        if (runner->kg_cache != NULL) {
            runner_host_free(dev, runner->kg_cache);
            runner->kg_cache = NULL;
        }
        if (runner->batch_state != NULL) {
            void *batch_mem = (void *)runner->batch_state;
            runner_batch_state_fini(runner);
            runner_host_free(dev, batch_mem);
        }
    } else {
        runner->kg_cache = NULL;
        runner_batch_state_fini(runner);
    }
    litenpu_pool_release(pool, LITENPU_POOL_RUNNER_DESCS, desc_slot);
    litenpu_pool_release(pool, LITENPU_POOL_RUNNER_STREAM_DESCS, stream_slot);
    litenpu_pool_release(pool, LITENPU_POOL_RUNNER_SCRATCH, scratch_slot);
    litenpu_drv_memzero(runner, sizeof(*runner));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        runner_host_free(dev, runner);
    } else if (slot >= 0) {
        litenpu_pool_release(pool, LITENPU_POOL_RUNNER, slot);
    }
}

/* Introspection -------------------------------------------------------------------------------- */

uint32_t litenpu_runner_num_inputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_inputs : 0u;
}

uint32_t litenpu_runner_num_outputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_outputs : 0u;
}

int litenpu_runner_get_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_inputs || runner->inputs == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(out, &runner->inputs[idx], sizeof(*out));
    return LITENPU_OK;
}

int litenpu_runner_get_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_outputs || runner->outputs == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(out, &runner->outputs[idx], sizeof(*out));
    return LITENPU_OK;
}

int litenpu_runner_get_pkg_summary(
    const litenpu_runner_t *runner,
    uint32_t               *num_layers_out,
    uint32_t               *hw_layers_out,
    uint32_t               *cpu_layers_out,
    uint32_t               *arena_bytes_out)
{
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_layers_out != NULL) {
        *num_layers_out = runner->num_layers;
    }
    if (hw_layers_out != NULL) {
        *hw_layers_out = runner->hw_layers;
    }
    if (cpu_layers_out != NULL) {
        *cpu_layers_out = runner->cpu_fallback_layers;
    }
    if (arena_bytes_out != NULL) {
        *arena_bytes_out = (runner->total_arena_bytes > (uint64_t)LITENPU_RUNNER_U32_MAX)
            ? LITENPU_RUNNER_U32_MAX
            : (uint32_t)runner->total_arena_bytes;
    }
    return LITENPU_OK;
}

uint64_t litenpu_runner_workspace_available_bytes(const litenpu_runner_t *runner)
{
    if (runner == NULL || runner->ws == NULL ||
        !litenpu_rt_workspace_is_initialized(runner->ws)) {
        return 0ULL;
    }
    return litenpu_rt_workspace_get_available_bytes(runner->ws);
}

uint32_t litenpu_runner_num_arena_slots(const litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return 0u;
    }
    return (runner->async_arena_slots != 0u) ? runner->async_arena_slots : 1u;
}

bool litenpu_runner_is_pure_hw_single_seg(const litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return false;
    }
    return runner->plan_info.pure_hw_single_seg;
}

bool litenpu_runner_forces_cpu(const litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return false;
    }
    return runner->cfg.fallback_policy == LITENPU_FALLBACK_FORCE_CPU;
}

int litenpu_runner_get_io_copy_stats(
    const litenpu_runner_t         *runner,
    litenpu_runner_io_copy_stats_t *stats_out)
{
    if (runner == NULL || stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memcpy(stats_out, &runner->io_stats, sizeof(*stats_out));
    return LITENPU_OK;
}

void litenpu_runner_reset_io_copy_stats(litenpu_runner_t *runner)
{
    if (runner != NULL) {
        litenpu_drv_memzero(&runner->io_stats, sizeof(runner->io_stats));
    }
}
