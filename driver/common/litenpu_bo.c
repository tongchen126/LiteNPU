/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 unified device lifecycle, backend URI registry,
 * 64-bit Buffer Object (`litenpu_bo_t`) allocator / subview slicer / cache-DMA
 * coherency sync, and per-core `AddrSpaceID=7` On-Chip Scratchpad bump allocator.
 *
 * Zero OS/POSIX/libc headers and zero `malloc`/`free`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"

#ifdef LITENPU_TEST_BO_EPOCH_HOOKS
void (*litenpu_test_bo_epoch_hook)(litenpu_device_t *dev, uint32_t new_epoch) = NULL;
void (*litenpu_test_bo_epoch_snapshot_hook)(const litenpu_device_t *dev, uint32_t point) = NULL;
#endif

#if LITENPU_CFG_KERNEL_BUILD
/* Kernel shared-subset build compiles only `litenpu_bo.c` (not `litenpu_pool.c`),
 * and always supplies platform allocator hooks instead of static fallback backing. */
#include "litenpu_pool_impl.h"
#endif

/* Explicit Link-Time Registration Entries ------------------------------------------------------ */

static bool bo_bitmap_active_for_pool(const litenpu_device_t *dev);

static void bo_release_backend_backing_locked(
    litenpu_device_t   *dev,
    const litenpu_bo_t *bo)
{
    litenpu_mem_kind_t kind;

    if (dev == NULL || bo == NULL || bo->is_subview != 0u ||
        bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return;
    }

    kind = litenpu_bo_memory_kind(bo);
    if (bo->mem_ext_owned != 0u ||
        kind == LITENPU_MEM_KIND_DEVICE_ONLY ||
        kind == LITENPU_MEM_KIND_IMPORTED_USERPTR ||
        kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        const litenpu_backend_mem_ext_ops_t *ext =
            litenpu_backend_mem_ext_lookup(dev->ops);
        if (ext != NULL && ext->mem_free_ex != NULL) {
            ext->mem_free_ex(dev->bctx, bo->mem_handle, kind);
        }
        return;
    }

    if (bo->is_imported == 0u &&
        dev->ops != NULL && dev->ops->mem_free64 != NULL) {
        dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
    }
}

#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
/*
 * Sentinel entries keep the custom registry sections non-empty whenever
 * `litenpu_bo.o` is linked without optional platform/backend objects. Real
 * entries are emitted by the linked backend/platform objects and discovered
 * deterministically through linker section boundaries (no weak attributes and
 * no constructor-order dependency).
 */
static const litenpu_backend_registration_t g_bo_backend_registration_sentinel
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = { NULL, NULL, NULL };
static const litenpu_platform_hooks_provider_t g_bo_platform_hooks_sentinel
    LITENPU_LINK_SECTION_ENTRY(LITENPU_PLATFORM_HOOK_SECTION) = { NULL };
static const litenpu_platform_policy_t g_bo_platform_policy_sentinel
    LITENPU_LINK_SECTION_ENTRY(LITENPU_PLATFORM_POLICY_SECTION) = { NULL, NULL };
static const litenpu_backend_sync_caps_registration_t g_bo_sync_caps_sentinel
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_SYNC_CAPS_SECTION) = { NULL, 0u };

extern const litenpu_backend_registration_t __start_litenpu_reg_backends[];
extern const litenpu_backend_registration_t __stop_litenpu_reg_backends[];
extern const litenpu_platform_hooks_provider_t __start_litenpu_reg_platform_hooks[];
extern const litenpu_platform_hooks_provider_t __stop_litenpu_reg_platform_hooks[];
extern const litenpu_platform_policy_t __start_litenpu_reg_platform_policies[];
extern const litenpu_platform_policy_t __stop_litenpu_reg_platform_policies[];
extern const litenpu_backend_sync_caps_registration_t __start_litenpu_reg_backend_sync_caps[];
extern const litenpu_backend_sync_caps_registration_t __stop_litenpu_reg_backend_sync_caps[];
#endif

#if LITENPU_CFG_LINUX_LIBRARY_INIT
/*
 * Explicit init hook referencing the platform-layer registration function pulls
 * `linux_backends_init.o` (and thus the Linux/NPU/mock backend objects, default
 * platform hooks and policy entries) into static `liblitenpu.a` links.
 */
static void litenpu_ensure_platform_defaults(void)
{
    /*
     * Registration is idempotent and validates the explicit link-time registry
     * entries; no hidden "inited" mutable global state is kept in this module.
     */
    (void)litenpu_platform_register_defaults();
}
#endif

const litenpu_kernel_backend_ops_t *litenpu_get_kernel_backend_ops(
    const litenpu_backend_ops_t *ops)
{
    if (ops == NULL) {
        return NULL;
    }
#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    {
        const litenpu_backend_registration_t *entry;
        for (entry = __start_litenpu_reg_backends;
             entry < __stop_litenpu_reg_backends;
             ++entry) {
            if (entry->get_ops != NULL && entry->match_kernel_ops != NULL &&
                entry->get_ops() == ops) {
                return entry->match_kernel_ops(ops);
            }
        }
    }
#endif
    return NULL;
}

uint32_t litenpu_drv_backend_sync_caps(const litenpu_backend_ops_t *ops)
{
    if (ops == NULL) {
        return 0u;
    }
#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    {
        const litenpu_backend_sync_caps_registration_t *entry;
        for (entry = __start_litenpu_reg_backend_sync_caps;
             entry < __stop_litenpu_reg_backend_sync_caps;
             ++entry) {
            if (entry->ops == ops) {
                return entry->sync_caps;
            }
        }
    }
#endif
    return 0u;
}

const litenpu_platform_policy_t *litenpu_get_platform_policy(void)
{
#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    const litenpu_platform_policy_t *entry;
    for (entry = __start_litenpu_reg_platform_policies;
         entry < __stop_litenpu_reg_platform_policies;
         ++entry) {
        if (entry->get_device_uri_env != NULL || entry->allow_mock_fallback_env != NULL) {
            return entry;
        }
    }
#endif
    return NULL;
}

static int litenpu_apply_default_platform_hooks(litenpu_platform_hooks_t *out)
{
#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    const litenpu_platform_hooks_provider_t *entry;
    for (entry = __start_litenpu_reg_platform_hooks;
         entry < __stop_litenpu_reg_platform_hooks;
         ++entry) {
        if (entry->get_hooks != NULL) {
            return entry->get_hooks(out);
        }
    }
    return LITENPU_ERR_NOT_FOUND;
#else
#if LITENPU_CFG_KERNEL_BUILD
    return litenpu_get_default_platform_hooks(out);
#else
    (void)out;
    return LITENPU_ERR_NOT_FOUND;
#endif
#endif
}

int litenpu_register_backend(const char *scheme, const litenpu_backend_ops_t *ops)
{
    size_t len = 0u;

    if (scheme == NULL || ops == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    while (scheme[len] != '\0') {
        ++len;
        if (len >= 16u) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    if (len == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    {
        const litenpu_backend_registration_t *entry;
        for (entry = __start_litenpu_reg_backends;
             entry < __stop_litenpu_reg_backends;
             ++entry) {
            if (entry->scheme != NULL && entry->get_ops != NULL &&
                litenpu_drv_scheme_eq(scheme, len, entry->scheme)) {
                if (entry->get_ops() != ops) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                return LITENPU_OK;
            }
        }
        /* The explicit link-time registry is authoritative; unknown schemes are not registered. */
        return LITENPU_ERR_NOT_FOUND;
    }
#else
    /* Kernel shared-subset build has no URI section registry (backends are passed explicitly). */
    return LITENPU_OK;
#endif
}

static const litenpu_backend_ops_t *litenpu_resolve_uri_backend(const char *uri, size_t *scheme_len_out)
{
    size_t slen = 0u;

    while (uri[slen] != '\0' && uri[slen] != ':' && uri[slen] != '?' && uri[slen] != '/') {
        ++slen;
    }
    if (scheme_len_out != NULL) {
        *scheme_len_out = slen;
    }
    if (slen == 0u) {
        return NULL;
    }

#if LITENPU_CFG_USE_LINK_TIME_REGISTRY
    {
        const litenpu_backend_registration_t *entry;
        for (entry = __start_litenpu_reg_backends;
             entry < __stop_litenpu_reg_backends;
             ++entry) {
            if (entry->scheme != NULL && entry->get_ops != NULL &&
                litenpu_drv_scheme_eq(uri, slen, entry->scheme)) {
                return entry->get_ops();
            }
        }
    }
#endif

    return NULL;
}

static void release_device_pools(litenpu_device_t *dev)
{
    litenpu_pool_t *pool          = dev->pool;
    int32_t dev_slot              = dev->pool_dev_slot;
    bool owns_heap                = dev->owns_heap_dev;
    litenpu_platform_hooks_t hk   = dev->hooks;
    void *os_mtx                  = dev->os_mtx;
    litenpu_bo_chunk_t *chunk     = dev->bo_chunks;
    litenpu_sched_job_slot_t *js  = dev->job_slots_dynamic ? dev->job_slots : NULL;
    litenpu_deferred_job_t *dq    = dev->deferred_dynamic ? dev->deferred_queue : NULL;

    litenpu_pool_release(pool, LITENPU_POOL_BO_POOLS,   dev->pool_bo_slot);
    litenpu_pool_release(pool, LITENPU_POOL_JOB_POOLS,  dev->pool_job_slot);
    litenpu_pool_release(pool, LITENPU_POOL_DEFERRED_DESCS, dev->pool_def_slot);

    if (hk.host_free != NULL) {
        while (chunk != NULL) {
            litenpu_bo_chunk_t *next = chunk->next;
            if (chunk->slots != NULL) {
                hk.host_free(hk.user_ctx, chunk->slots);
            }
            hk.host_free(hk.user_ctx, chunk);
            chunk = next;
        }
        if (js != NULL) {
            hk.host_free(hk.user_ctx, js);
        }
        if (dq != NULL) {
            hk.host_free(hk.user_ctx, dq);
        }
    }

    if (os_mtx != NULL && hk.mutex_destroy != NULL) {
        hk.mutex_destroy(hk.user_ctx, os_mtx);
    }

    if (owns_heap && hk.host_free != NULL) {
        hk.host_free(hk.user_ctx, dev);
    } else {
        litenpu_pool_release(pool, LITENPU_POOL_DEVICE, dev_slot);
    }
}

/* Device Configuration & Lifecycle Implementation ---------------------------------------------- */

void litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->cmdq_ring_order        = (uint8_t)LITENPU_CMDQ_DEFAULT_RING_ORDER;
    cfg->enable_irqs            = false;
    cfg->override_dma_timeout   = false;
    cfg->dma_timeout_cycles     = LITENPU_DMA_TIMEOUT_DEFAULT;
    cfg->default_timeout_ms     = LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    cfg->watchdog_stall_ms      = 0u;
    cfg->max_inflight_dma_cores = 0u;
}

static bool backend_ops_valid(const litenpu_backend_ops_t *ops)
{
    const litenpu_kernel_backend_ops_t *kops;
    if (ops == NULL) {
        return false;
    }
    kops = litenpu_get_kernel_backend_ops(ops);
    if (kops != NULL) {
        return (ops->get_num_cores     != NULL) &&
               (ops->get_core_topology != NULL) &&
               (ops->mem_alloc64       != NULL) &&
               (ops->mem_free64        != NULL) &&
               (ops->mem_sync64        != NULL) &&
               (ops->now_us            != NULL) &&
               (kops->graph_create     != NULL) &&
               (kops->graph_destroy    != NULL) &&
               (kops->submit_graph_ext != NULL) &&
               (kops->wait_fence_ext   != NULL);
    }
    return (ops->get_num_cores     != NULL) &&
           (ops->get_core_topology != NULL) &&
           (ops->reg_read32        != NULL) &&
           (ops->reg_write32       != NULL) &&
           (ops->mem_alloc64       != NULL) &&
           (ops->mem_free64        != NULL) &&
           (ops->mem_sync64        != NULL) &&
           (ops->now_us            != NULL);
}

int litenpu_open(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_device_t          **dev_out)
{
    const char *eff_uri = (uri != NULL && uri[0] != '\0') ? uri : "npu://";
    return litenpu_open_uri_pool(eff_uri, cfg, NULL, dev_out);
}

int litenpu_open_uri(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_device_t          **dev_out)
{
    return litenpu_open_uri_pool(uri, cfg, NULL, dev_out);
}

int litenpu_open_uri_pool(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_pool_t             *pool,
    litenpu_device_t          **dev_out)
{
    size_t scheme_len = 0u;
    const litenpu_backend_ops_t *ops;
    void *bctx = NULL;
    int rc;

    if (uri == NULL || dev_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_out = NULL;

#if LITENPU_CFG_LINUX_LIBRARY_INIT
    litenpu_ensure_platform_defaults();
#endif

    ops = litenpu_resolve_uri_backend(uri, &scheme_len);
    if (ops == NULL) {
        return (scheme_len == 0u) ? LITENPU_ERR_INVALID_ARG : LITENPU_ERR_NOT_FOUND;
    }
    if (ops->open == NULL) {
        return LITENPU_ERR_BACKEND;
    }

    rc = ops->open(uri, (cfg != NULL) ? cfg->backend_cfg : NULL, &bctx);
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = litenpu_open_with_backend_pool(ops, bctx, true, cfg, pool, dev_out);
    if (rc != LITENPU_OK) {
        if (ops->close != NULL) {
            ops->close(bctx);
        }
        return rc;
    }
    return LITENPU_OK;
}

int litenpu_open_with_backend(
    const litenpu_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litenpu_device_cfg_t  *cfg,
    litenpu_device_t           **dev_out)
{
    return litenpu_open_with_backend_pool(ops, bctx, take_ownership, cfg, NULL, dev_out);
}

int litenpu_open_with_backend_pool(
    const litenpu_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litenpu_device_cfg_t  *cfg,
    litenpu_pool_t              *pool,
    litenpu_device_t           **dev_out)
{
    litenpu_device_cfg_t eff_cfg;
    litenpu_device_t *dev = NULL;
    litenpu_pool_t *eff_pool;
    void *pool_block = NULL;
    int32_t dev_slot = -1;
    uint32_t num_cores;
    uint32_t i;
    int rc;

    if (ops == NULL || dev_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_out = NULL;

#if LITENPU_CFG_LINUX_LIBRARY_INIT
    litenpu_ensure_platform_defaults();
#endif

    if (!backend_ops_valid(ops)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_device_cfg_init_default(&eff_cfg);
    }

    if (eff_cfg.platform_hooks.host_alloc == NULL &&
        eff_cfg.platform_hooks.mutex_lock == NULL) {
        (void)litenpu_apply_default_platform_hooks(&eff_cfg.platform_hooks);
    }

    if (eff_cfg.platform_hooks.host_alloc != NULL && eff_cfg.platform_hooks.host_free == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    num_cores = ops->get_num_cores(bctx);
    if (num_cores == 0u || num_cores > LITENPU_MAX_CORES) {
        return LITENPU_ERR_INVALID_ARG;
    }

    eff_pool = (pool != NULL) ? pool : litenpu_pool_default();

    /* 1. Claim `litenpu_device_t` storage from caller pool, host allocator, or bound pool policy. */
    if (eff_cfg.pools.device_storage != NULL) {
        uintptr_t raw_addr = (uintptr_t)eff_cfg.pools.device_storage;
        uintptr_t aligned  = (raw_addr + (uintptr_t)(sizeof(uint64_t) - 1u)) &
                             ~(uintptr_t)(sizeof(uint64_t) - 1u);
        size_t pad_bytes   = (size_t)(aligned - raw_addr);
        if (eff_cfg.pools.device_storage_bytes <= pad_bytes ||
            (eff_cfg.pools.device_storage_bytes - pad_bytes) < sizeof(struct litenpu_device)) {
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }
        dev = (litenpu_device_t *)aligned;
    } else if (eff_cfg.platform_hooks.host_alloc != NULL) {
        dev = (litenpu_device_t *)eff_cfg.platform_hooks.host_alloc(
            eff_cfg.platform_hooks.user_ctx,
            sizeof(struct litenpu_device),
            64u
        );
        if (dev == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
    } else {
        rc = litenpu_pool_claim(eff_pool, LITENPU_POOL_DEVICE,
                                sizeof(struct litenpu_device), &pool_block, &dev_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        dev = (litenpu_device_t *)pool_block;
    }

    litenpu_drv_memzero(dev, sizeof(*dev));
    dev->pool                 = eff_pool;
    dev->hooks                = eff_cfg.platform_hooks;
    dev->owns_heap_dev        = (eff_cfg.pools.device_storage == NULL &&
                                 eff_cfg.platform_hooks.host_alloc != NULL);
    dev->pool_dev_slot        = dev_slot;
    dev->pool_bo_slot         = -1;
    dev->pool_job_slot        = -1;
    dev->pool_def_slot        = -1;
    litenpu_sched_pin_bitmap_init(dev);

    if (dev->hooks.mutex_init != NULL &&
        dev->hooks.mutex_lock != NULL &&
        dev->hooks.mutex_unlock != NULL &&
        dev->hooks.mutex_destroy != NULL) {
        rc = dev->hooks.mutex_init(dev->hooks.user_ctx, &dev->os_mtx);
        if (rc != LITENPU_OK) {
            release_device_pools(dev);
            return rc;
        }
    }

    /* 2. Claim BO metadata pool (caller pool, pointer-stable dynamic chunks, or static array). */
    if (eff_cfg.pools.bo_slots != NULL) {
        if (eff_cfg.pools.bo_slot_cap == 0u) {
            release_device_pools(dev);
            return LITENPU_ERR_INVALID_ARG;
        }
        dev->bo_slots    = eff_cfg.pools.bo_slots;
        dev->bo_slot_cap = eff_cfg.pools.bo_slot_cap;
        litenpu_drv_memzero(dev->bo_slots, (size_t)dev->bo_slot_cap * sizeof(litenpu_bo_t));
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            dev->bo_slots[i].slot_index = (uint16_t)i;
        }
    } else if (dev->hooks.host_alloc != NULL) {
        litenpu_bo_chunk_t *c0 = (litenpu_bo_chunk_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx, sizeof(litenpu_bo_chunk_t), 64u);
        litenpu_bo_t *slots0 = NULL;
        if (c0 == NULL) {
            release_device_pools(dev);
            return LITENPU_ERR_NO_MEM;
        }
        slots0 = (litenpu_bo_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)LITENPU_DEFAULT_DYN_BO_SLOTS * sizeof(litenpu_bo_t),
            64u
        );
        if (slots0 == NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, c0);
            release_device_pools(dev);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(slots0, (size_t)LITENPU_DEFAULT_DYN_BO_SLOTS * sizeof(litenpu_bo_t));
        for (i = 0u; i < LITENPU_DEFAULT_DYN_BO_SLOTS; ++i) {
            slots0[i].slot_index = (uint16_t)i;
        }
        c0->next               = NULL;
        c0->cap                = LITENPU_DEFAULT_DYN_BO_SLOTS;
        c0->slots              = slots0;
        dev->bo_chunks         = c0;
        dev->bo_slots          = slots0;
        dev->bo_slot_cap       = LITENPU_DEFAULT_DYN_BO_SLOTS;
        dev->bo_pools_dynamic  = true;
    } else {
        pool_block = NULL;
        rc = litenpu_pool_claim(eff_pool, LITENPU_POOL_BO_POOLS,
                                (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t),
                                &pool_block, &dev->pool_bo_slot);
        if (rc != LITENPU_OK) {
            release_device_pools(dev);
            return rc;
        }
        dev->bo_slots            = (litenpu_bo_t *)pool_block;
        dev->bo_slot_cap         = LITENPU_DEFAULT_BO_SLOTS;
        litenpu_drv_memzero(dev->bo_slots, (size_t)dev->bo_slot_cap * sizeof(litenpu_bo_t));
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            dev->bo_slots[i].slot_index = (uint16_t)i;
        }
    }
    litenpu_drv_memzero(dev->bo_free_bitmap, sizeof(dev->bo_free_bitmap));
    if (bo_bitmap_active_for_pool(dev)) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            dev->bo_free_bitmap[i >> 5] |= (1u << (i & 31u));
        }
    }
    dev->bo_used_bytes = 0ULL;

    /* 3. Claim scheduler job/fence tracking pool. */
    if (eff_cfg.pools.job_slots != NULL) {
        if (eff_cfg.pools.job_slot_cap == 0u) {
            release_device_pools(dev);
            return LITENPU_ERR_INVALID_ARG;
        }
        dev->job_slots    = eff_cfg.pools.job_slots;
        dev->job_slot_cap = eff_cfg.pools.job_slot_cap;
    } else if (dev->hooks.host_alloc != NULL) {
        dev->job_slots = (litenpu_sched_job_slot_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)LITENPU_DEFAULT_DYN_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t),
            64u
        );
        if (dev->job_slots == NULL) {
            release_device_pools(dev);
            return LITENPU_ERR_NO_MEM;
        }
        dev->job_slot_cap      = LITENPU_DEFAULT_DYN_JOB_SLOTS;
        dev->job_slots_dynamic = true;
    } else {
        pool_block = NULL;
        rc = litenpu_pool_claim(eff_pool, LITENPU_POOL_JOB_POOLS,
                                (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t),
                                &pool_block, &dev->pool_job_slot);
        if (rc != LITENPU_OK) {
            release_device_pools(dev);
            return rc;
        }
        dev->job_slots    = (litenpu_sched_job_slot_t *)pool_block;
        dev->job_slot_cap = LITENPU_DEFAULT_JOB_SLOTS;
    }
    litenpu_drv_memzero(dev->job_slots, (size_t)dev->job_slot_cap * sizeof(litenpu_sched_job_slot_t));
    for (i = 0u; i < dev->job_slot_cap; ++i) {
        int32_t next_idx = ((i + 1u) < dev->job_slot_cap) ? (int32_t)(i + 1u) : -1;
        litenpu_job_slot_set_next(&dev->job_slots[i], next_idx);
    }
    dev->free_job_head    = (dev->job_slot_cap > 0u) ? 0 : -1;
    dev->retired_job_head = -1;
    dev->retired_job_tail = -1;

    /* 4. Deferred software priority staging queue & descriptor pool. */
    if (dev->hooks.host_alloc != NULL) {
        dev->deferred_queue = (litenpu_deferred_job_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)LITENPU_DEFAULT_DYN_DEF_QUEUE * sizeof(litenpu_deferred_job_t),
            64u
        );
        if (dev->deferred_queue == NULL) {
            release_device_pools(dev);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(
            dev->deferred_queue,
            (size_t)LITENPU_DEFAULT_DYN_DEF_QUEUE * sizeof(litenpu_deferred_job_t)
        );
        dev->deferred_queue_cap = LITENPU_DEFAULT_DYN_DEF_QUEUE;
        dev->deferred_dynamic   = true;
    } else {
        dev->deferred_queue     = dev->static_deferred_queue;
        dev->deferred_queue_cap = LITENPU_DEFERRED_QUEUE_CAP;
        dev->deferred_dynamic   = false;
#if (LITENPU_DEFERRED_DESC_CAP > 0u)
        {
            pool_block = NULL;
            rc = litenpu_pool_claim(
                eff_pool, LITENPU_POOL_DEFERRED_DESCS,
                (size_t)LITENPU_DEFERRED_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
                &pool_block, &dev->pool_def_slot);
            if (rc == LITENPU_OK) {
                dev->deferred_descs    = (litenpu_hw_tile_desc_t *)pool_block;
                dev->deferred_desc_cap = LITENPU_DEFERRED_DESC_CAP;
            } else {
                dev->pool_def_slot     = -1;
                dev->deferred_descs    = NULL;
                dev->deferred_desc_cap = 0u;
            }
        }
#else
        dev->deferred_descs    = NULL;
        dev->deferred_desc_cap = 0u;
#endif
    }

    dev->ops                    = ops;
    dev->bctx                   = bctx;
    dev->owns_bctx              = take_ownership;
    dev->enable_irqs            = eff_cfg.enable_irqs;
    dev->override_dma_timeout   = eff_cfg.override_dma_timeout;
    dev->dma_timeout_cycles     = eff_cfg.dma_timeout_cycles;
    dev->default_timeout_ms     = (eff_cfg.default_timeout_ms != 0u)
        ? eff_cfg.default_timeout_ms
        : LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    dev->watchdog_stall_ms      = eff_cfg.watchdog_stall_ms;
    dev->max_inflight_dma_cores = eff_cfg.max_inflight_dma_cores;
    dev->requested_ring_order   = (eff_cfg.cmdq_ring_order != 0u)
        ? eff_cfg.cmdq_ring_order
        : (uint8_t)LITENPU_CMDQ_DEFAULT_RING_ORDER;
    dev->num_cores              = num_cores;
    dev->next_job_id            = 1ULL;

    LITENPU_LOCK_INIT(&dev->lock);
    litenpu_drv_spin_init(&dev->spin);
    litenpu_drv_spin_init(&dev->admission_spin);

    /* 5. Discover per-core capabilities & verify HW ABI version (`3`) + geometry. */
    for (i = 0u; i < num_cores; ++i) {
        rc = ops->get_core_topology(bctx, i, &dev->cores[i].caps);
        if (rc != LITENPU_OK) {
            LITENPU_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return rc;
        }
        dev->cores[i].caps.core_id = i;
        /* Hardware ABI (`CAPS0[31:24]`), independent of the model package ABI. */
        if (dev->cores[i].caps.abi_version != (uint8_t)LITENPU_HW_ABI_VERSION) {
            LITENPU_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return LITENPU_ERR_BAD_ABI;
        }
        /* Geometry gate: weights are packed per (simd_k, lanes_n) group; reject degenerate caps. */
        if (dev->cores[i].caps.simd_k == 0u || dev->cores[i].caps.lanes_n == 0u ||
            dev->cores[i].caps.tile_k == 0u || dev->cores[i].caps.tile_n == 0u ||
            (dev->cores[i].caps.tile_k % dev->cores[i].caps.simd_k) != 0u ||
            (dev->cores[i].caps.tile_n % dev->cores[i].caps.lanes_n) != 0u) {
            LITENPU_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
        if (dev->cores[i].caps.phys_addr_bits == 0u) {
            dev->cores[i].caps.phys_addr_bits = (uint8_t)LITENPU_PHYS_ADDR_BITS;
        }
        if (dev->cores[i].caps.max_ring_order == 0u) {
            dev->cores[i].caps.max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
        }
    }

    /* 6. Initialize per-core `CommandRing v2` buffers, CSRs, and scheduler state. */
    if (litenpu_get_kernel_backend_ops(ops) == NULL) {
        rc = litenpu_sched_init_device(dev, &eff_cfg);
        if (rc != LITENPU_OK) {
            litenpu_sched_shutdown_device(dev);
            LITENPU_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return rc;
        }
    }

    *dev_out = dev;
    return LITENPU_OK;
}

void litenpu_close(litenpu_device_t *dev)
{
    uint32_t i;
    const litenpu_backend_ops_t *ops;
    void *bctx;
    bool owns_bctx;

    if (dev == NULL) {
        return;
    }

    litenpu_dev_lock(dev);
    if (litenpu_get_kernel_backend_ops(dev->ops) == NULL) {
        litenpu_sched_shutdown_device(dev);
    }

    /* Release any remaining user-allocated/imported root non-ONCHIP BOs to prevent leaks. */
    if (dev->ops != NULL) {
        if (dev->bo_chunks != NULL) {
            litenpu_bo_chunk_t *chunk = dev->bo_chunks;
            while (chunk != NULL) {
                for (i = 0u; i < chunk->cap; ++i) {
                    litenpu_bo_t *bo = &chunk->slots[i];
                    if (bo->in_use != 0u && bo->is_subview == 0u &&
                        bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                        bo_release_backend_backing_locked(dev, bo);
                    }
                    bo->in_use = 0u;
                }
                chunk = chunk->next;
            }
        } else if (dev->bo_slots != NULL) {
            for (i = 0u; i < dev->bo_slot_cap; ++i) {
                litenpu_bo_t *bo = &dev->bo_slots[i];
                if (bo->in_use != 0u && bo->is_subview == 0u &&
                    bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                    bo_release_backend_backing_locked(dev, bo);
                }
                bo->in_use = 0u;
            }
        }
    }
    (void)litenpu_dev_bo_epoch_bump(dev);

    ops       = dev->ops;
    bctx      = dev->bctx;
    owns_bctx = dev->owns_bctx;
    litenpu_dev_unlock(dev);

    LITENPU_LOCK_DESTROY(&dev->lock);
    release_device_pools(dev);

    if (owns_bctx && ops != NULL && ops->close != NULL) {
        ops->close(bctx);
    }
}

uint32_t litenpu_get_num_cores(const litenpu_device_t *dev)
{
    if (dev == NULL) {
        return 0u;
    }
    return dev->num_cores;
}

int litenpu_get_core_caps(
    const litenpu_device_t *dev,
    uint32_t                core_id,
    litenpu_core_caps_t    *caps_out)
{
    if (dev == NULL || caps_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= dev->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memcpy(caps_out, &dev->cores[core_id].caps, sizeof(*caps_out));
    return LITENPU_OK;
}

int litenpu_soft_reset_core(litenpu_device_t *dev, uint32_t core_id)
{
    int rc;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (litenpu_get_kernel_backend_ops(dev->ops) != NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    litenpu_dev_lock(dev);
    if (core_id >= dev->num_cores) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = litenpu_sched_reset_core_locked(
        dev, core_id, false, LITENPU_ERR_CORE_RESET, 0u, false
    );
    litenpu_dev_unlock(dev);
    return rc;
}

int litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *info_out)
{
    uint32_t c;
    uint64_t used_bytes = 0ULL;
    const char *ops_name;
    size_t nlen = 0u;
    const litenpu_kernel_backend_ops_t *kops;

    if (dev == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    kops = litenpu_get_kernel_backend_ops(dev->ops);
    if (kops != NULL && kops->query_device_info != NULL) {
        return kops->query_device_info(dev->bctx, info_out);
    }

    litenpu_dev_lock(dev);
    litenpu_drv_memzero(info_out, sizeof(*info_out));

    if (dev->num_cores > 0u) {
        const litenpu_core_caps_t *c0 = &dev->cores[0].caps;
        info_out->abi_version         = (uint32_t)c0->abi_version;
        info_out->drv_version         = (uint32_t)LITENPU_DRV_VERSION;
        info_out->num_cores           = dev->num_cores;
        info_out->tile_m              = (uint32_t)c0->tile_m;
        info_out->tile_n              = (uint32_t)c0->tile_n;
        info_out->tile_k              = (uint32_t)c0->tile_k;
        info_out->simd_k              = (uint32_t)c0->simd_k;
        info_out->lanes_n             = (uint32_t)c0->lanes_n;
        info_out->dma_bytes           = (uint32_t)c0->dma_bytes;
        info_out->feature_mask        = c0->feature_mask;
        info_out->feature_mask_any    = c0->feature_mask;
        info_out->dtype_mask          = c0->dtype_mask;
        info_out->mem_is_device_local = c0->mem_is_device_local;
        info_out->phys_addr_bits      = c0->phys_addr_bits;
        info_out->mem_total_bytes     = c0->vram_bytes;
    }

    for (c = 0u; c < dev->num_cores; ++c) {
        const litenpu_core_state_t *core = &dev->cores[c];
        info_out->feature_mask       &= core->caps.feature_mask;
        info_out->feature_mask_any   |= core->caps.feature_mask;
        info_out->dtype_mask         &= core->caps.dtype_mask;
        info_out->onchip_total_bytes += core->caps.onchip_bytes;
        if (!core->ring_is_static_pool) {
            used_bytes += core->ring_alloc_bytes;
        }
    }

    used_bytes += dev->bo_used_bytes;

    info_out->mem_free_bytes = (info_out->mem_total_bytes > used_bytes)
        ? (info_out->mem_total_bytes - used_bytes)
        : 0ULL;

    ops_name = (dev->ops != NULL && dev->ops->name != NULL) ? dev->ops->name : "litenpu";
    while (ops_name[nlen] != '\0' && nlen < (sizeof(info_out->name) - 1u)) {
        info_out->name[nlen] = ops_name[nlen];
        ++nlen;
    }
    info_out->name[nlen] = '\0';

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_get_hw_info(litenpu_device_t *dev, litenpu_hw_info_t *out)
{
    litenpu_device_info_t dinfo;
    litenpu_core_caps_t caps;
    uint32_t ncores;
    uint32_t c;
    uint32_t cmdq_min = 0xFFFFFFFFu;
    uint32_t ring_min = 0xFFFFFFFFu;
    uint32_t phys0 = 0u;
    uint64_t onchip_min = 0ULL;
    uint64_t vram0 = 0ULL;
    bool any_info = false;
    bool missing_info = false;
    bool mismatch = false;
    uint32_t ref_flags = 0u;
    uint32_t ref_cfg = 0u;
    uint64_t ref_npu_clk = 0ULL;
    uint64_t ref_sys_clk = 0ULL;
    int rc;

    if (dev == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    out->abi_version = LITENPU_HW_INFO_ABI_VERSION;
    out->struct_size = (uint32_t)sizeof(*out);

    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        return rc;
    }

    ncores = litenpu_get_num_cores(dev);
    if (ncores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (c = 0u; c < ncores; ++c) {
        bool has_info;

        rc = litenpu_get_core_caps(dev, c, &caps);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (c == 0u) {
            cmdq_min   = caps.cmdq_fifo_depth;
            ring_min   = caps.max_ring_order;
            phys0      = caps.phys_addr_bits;
            onchip_min = caps.onchip_bytes;
            vram0      = caps.vram_bytes;
        } else {
            if (caps.cmdq_fifo_depth < cmdq_min) {
                cmdq_min = caps.cmdq_fifo_depth;
            }
            if (caps.max_ring_order < ring_min) {
                ring_min = caps.max_ring_order;
            }
            if (caps.onchip_bytes < onchip_min) {
                onchip_min = caps.onchip_bytes;
            }
        }

        has_info = (caps.info_flags != 0u) || (caps.npu_clk_hz != 0ULL) ||
                   (caps.sys_clk_hz != 0ULL) || (caps.hw_config_id != 0u);
        if (!has_info) {
            missing_info = true;
            continue;
        }
        if (!any_info) {
            any_info     = true;
            ref_flags    = caps.info_flags;
            ref_npu_clk  = caps.npu_clk_hz;
            ref_sys_clk  = caps.sys_clk_hz;
            ref_cfg      = caps.hw_config_id;
        } else if (caps.info_flags != ref_flags ||
                   caps.npu_clk_hz != ref_npu_clk ||
                   caps.sys_clk_hz != ref_sys_clk ||
                   caps.hw_config_id != ref_cfg) {
            mismatch = true;
        }
    }
    if (any_info && (missing_info || mismatch)) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (any_info) {
        out->info_flags   = ref_flags & (uint32_t)LITENPU_HW_INFO_FLAG_MASK;
        out->npu_clk_hz   = (out->info_flags & (uint32_t)LITENPU_HW_INFO_FLAG_CLOCKS_VALID)
            ? ref_npu_clk : 0ULL;
        out->sys_clk_hz   = (out->info_flags & (uint32_t)LITENPU_HW_INFO_FLAG_CLOCKS_VALID)
            ? ref_sys_clk : 0ULL;
        out->hw_config_id = (out->info_flags & (uint32_t)LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID)
            ? ref_cfg : 0u;
    }

    out->num_cores           = (dinfo.num_cores != 0u) ? dinfo.num_cores : ncores;
    out->hw_abi_version      = dinfo.abi_version;
    out->drv_version         = dinfo.drv_version;
    out->tile_m              = dinfo.tile_m;
    out->tile_n              = dinfo.tile_n;
    out->tile_k              = dinfo.tile_k;
    out->simd_k              = dinfo.simd_k;
    out->lanes_n             = dinfo.lanes_n;
    out->dma_bytes           = dinfo.dma_bytes;
    out->feature_mask        = dinfo.feature_mask;
    out->feature_mask_any    = dinfo.feature_mask_any;
    out->dtype_mask          = dinfo.dtype_mask;
    out->cmdq_fifo_depth     = (cmdq_min == 0xFFFFFFFFu) ? 0u : cmdq_min;
    out->max_ring_order      = (ring_min == 0xFFFFFFFFu) ? 0u : ring_min;
    out->mem_is_device_local = dinfo.mem_is_device_local;
    out->phys_addr_bits      = (dinfo.phys_addr_bits != 0u) ? dinfo.phys_addr_bits : phys0;
    out->vram_bytes          = vram0;
    out->onchip_per_core_bytes = onchip_min;
    out->onchip_total_bytes  = dinfo.onchip_total_bytes;
    out->mem_total_bytes     = dinfo.mem_total_bytes;
    return LITENPU_OK;
}

int litenpu_device_reset(litenpu_device_t *dev)
{
    uint32_t c;
    int first_rc = LITENPU_OK;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (litenpu_get_kernel_backend_ops(dev->ops) != NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    litenpu_dev_lock(dev);
    for (c = 0u; c < dev->num_cores; ++c) {
        int rc = litenpu_sched_reset_core_locked(
            dev, c, false, LITENPU_ERR_CORE_RESET, 0u, false
        );
        if (rc != LITENPU_OK && first_rc == LITENPU_OK) {
            first_rc = rc;
        }
    }
    litenpu_dev_unlock(dev);
    return first_rc;
}

/* 64-Bit Buffer Object (`litenpu_bo_t`) Allocation, Subview & Sync APIs ------------------------ */

static uint32_t bo_bitmap_first_free(const uint32_t *bitmap, uint32_t cap)
{
    uint32_t words = (cap + 31u) >> 5;
    uint32_t w;
    uint32_t bits;

    for (w = 0u; w < words; ++w) {
        bits = bitmap[w];
        if (w == (words - 1u) && ((cap & 31u) != 0u)) {
            bits &= (1u << (cap & 31u)) - 1u;
        }
        if (bits != 0u) {
            uint32_t bit = w << 5;
            while ((bits & 1u) == 0u) {
                bits >>= 1;
                bit  += 1u;
            }
            return bit;
        }
    }
    return cap;
}

static bool bo_bitmap_active_for_pool(const litenpu_device_t *dev)
{
    return (dev->bo_slots != NULL &&
            dev->bo_slot_cap != 0u &&
            dev->bo_slot_cap <= (uint32_t)LITENPU_BO_FREE_BITMAP_SLOTS);
}

void litenpu_bo_mark_freed_locked(litenpu_device_t *dev, litenpu_bo_t *bo)
{
    uintptr_t p;
    uintptr_t base;
    uintptr_t span;

    if (dev == NULL || bo == NULL || !bo_bitmap_active_for_pool(dev)) {
        return;
    }
    p    = (uintptr_t)bo;
    base = (uintptr_t)dev->bo_slots;
    span = (uintptr_t)dev->bo_slot_cap * sizeof(litenpu_bo_t);
    if (p >= base && p < (base + span)) {
        uint32_t idx = (uint32_t)bo->slot_index;
        if (idx < dev->bo_slot_cap) {
            dev->bo_free_bitmap[idx >> 5] |= (1u << (idx & 31u));
        }
    }
}

static litenpu_bo_t *bo_slot_activate_locked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint32_t          idx)
{
    uint32_t gen = bo->generation + 1u;

    if (gen == 0u) {
        gen = 1u;
    }
    litenpu_drv_memzero(bo, sizeof(*bo));
    bo->slot_index = (uint16_t)idx;
    bo->generation = gen;
    bo->in_use     = 1u;
    bo->owner_dev  = dev;
    /* Publication bump is performed by the caller after all BO metadata/accounting writes. */
    return bo;
}

static litenpu_bo_t *alloc_bo_slot_locked(litenpu_device_t *dev)
{
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk;
        litenpu_bo_chunk_t *tail  = NULL;
        uint32_t last_cap         = LITENPU_DEFAULT_DYN_BO_SLOTS;

        if (bo_bitmap_active_for_pool(dev)) {
            uint32_t idx = bo_bitmap_first_free(dev->bo_free_bitmap, dev->bo_slot_cap);
            if (idx < dev->bo_slot_cap) {
                dev->bo_free_bitmap[idx >> 5] &= ~(1u << (idx & 31u));
                return bo_slot_activate_locked(dev, &dev->bo_slots[idx], idx);
            }
            /* Primary chunk is bitmap-tracked and full; inspect growth chunks only. */
            chunk = dev->bo_chunks->next;
        } else {
            chunk = dev->bo_chunks;
        }

        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use == 0u) {
                    return bo_slot_activate_locked(dev, &chunk->slots[i], i);
                }
            }
            last_cap = chunk->cap;
            tail     = chunk;
            chunk    = chunk->next;
        }

        if (tail == NULL) {
            /* Bitmap path skipped the primary chunk; recover tail/cap for dynamic growth. */
            chunk = dev->bo_chunks;
            while (chunk != NULL) {
                last_cap = chunk->cap;
                tail     = chunk;
                chunk    = chunk->next;
            }
        }

        if (dev->bo_pools_dynamic && dev->hooks.host_alloc != NULL) {
            uint32_t new_cap = (last_cap < 65536u) ? (last_cap * 2u) : 65536u;
            litenpu_bo_chunk_t *nc = (litenpu_bo_chunk_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx, sizeof(litenpu_bo_chunk_t), 64u);
            litenpu_bo_t *slots = NULL;
            if (nc == NULL) {
                return NULL;
            }
            slots = (litenpu_bo_t *)dev->hooks.host_alloc(
                dev->hooks.user_ctx, (size_t)new_cap * sizeof(litenpu_bo_t), 64u);
            if (slots == NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, nc);
                return NULL;
            }
            litenpu_drv_memzero(slots, (size_t)new_cap * sizeof(litenpu_bo_t));
            for (i = 0u; i < new_cap; ++i) {
                slots[i].slot_index = (uint16_t)i;
            }
            nc->next  = NULL;
            nc->cap   = new_cap;
            nc->slots = slots;
            if (tail != NULL) {
                tail->next = nc;
            } else {
                dev->bo_chunks = nc;
            }
            slots[0].in_use     = 1u;
            slots[0].generation = 1u;
            slots[0].owner_dev  = dev;
            /* Caller completes slot initialization and publishes the epoch bump. */
            return &slots[0];
        }
        return NULL;
    }

    if (bo_bitmap_active_for_pool(dev)) {
        uint32_t idx = bo_bitmap_first_free(dev->bo_free_bitmap, dev->bo_slot_cap);
        if (idx < dev->bo_slot_cap) {
            dev->bo_free_bitmap[idx >> 5] &= ~(1u << (idx & 31u));
            return bo_slot_activate_locked(dev, &dev->bo_slots[idx], idx);
        }
        return NULL;
    }

    for (i = 0u; i < dev->bo_slot_cap; ++i) {
        if (dev->bo_slots[i].in_use == 0u) {
            return bo_slot_activate_locked(dev, &dev->bo_slots[i], i);
        }
    }
    return NULL;
}

static bool partition_to_space_id(litenpu_bo_partition_t partition, uint8_t *space_id_out)
{
    switch (partition) {
    case LITENPU_BO_RAW:
    case LITENPU_BO_CMDQ_RING:
        *space_id_out = (uint8_t)LITENPU_SPACE_RAW;
        return true;
    case LITENPU_BO_WEIGHTS:
    case LITENPU_BO_ARENA:
    case LITENPU_BO_INPUT:
    case LITENPU_BO_OUTPUT:
    case LITENPU_BO_AUX_KV:
    case LITENPU_BO_LUT:
    case LITENPU_BO_ONCHIP:
        *space_id_out = (uint8_t)partition;
        return true;
    default:
        return false;
    }
}

static int onchip_alloc_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    uint64_t          align_bytes,
    uint8_t           owner_kind,
    uint32_t          owner_id,
    uint16_t          owner_epoch,
    litenpu_bo_t    **bo_out)
{
    litenpu_core_state_t *core;
    uint64_t eff_align = (align_bytes < (uint64_t)LITENPU_ALIGN_BYTES)
        ? (uint64_t)LITENPU_ALIGN_BYTES
        : align_bytes;
    uint64_t aligned_off;
    uint64_t alloc_bytes;
    litenpu_bo_t *bo;

    if ((eff_align & (eff_align - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (core_id >= dev->num_cores || size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    core        = &dev->cores[core_id];
    aligned_off = LITENPU_ALIGN_UP64(core->onchip_bump_off, eff_align);
    alloc_bytes = LITENPU_PAD64(size_bytes);
    if (alloc_bytes < size_bytes || aligned_off < core->onchip_bump_off) {
        return LITENPU_ERR_NO_MEM;
    }
    if (core->caps.onchip_bytes == 0ULL ||
        aligned_off > core->caps.onchip_bytes ||
        alloc_bytes > (core->caps.onchip_bytes - aligned_off)) {
        return LITENPU_ERR_NO_MEM;
    }

    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    bo->dev_addr    = aligned_off;
    bo->size_bytes  = size_bytes;
    bo->alloc_bytes = alloc_bytes;
    bo->sub_offset  = 0ULL;
    bo->host_ptr    = NULL;
    bo->parent      = NULL;
    bo->ref_count   = 1u;
    bo->pin_count   = 0u;
    bo->owner_core  = core_id;
    bo->partition   = (uint8_t)LITENPU_BO_ONCHIP;
    bo->space_id    = (uint8_t)LITENPU_SPACE_ONCHIP;
    bo->is_subview  = 0u;
    bo->onchip_owner       = owner_kind;
    bo->onchip_state       = (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE;
    bo->onchip_owner_id    = owner_id;
    bo->onchip_owner_epoch = owner_epoch;
    bo->mem_handle         = NULL;
    bo->alloc_flags        = 0u;
    bo->memory_kind        = (uint8_t)LITENPU_MEM_KIND_ONCHIP;
    bo->mem_ext_owned      = 0u;

    core->onchip_bump_off = aligned_off + alloc_bytes;
    (void)litenpu_dev_bo_epoch_bump(dev);
    *bo_out = bo;
    return LITENPU_OK;
}

int litenpu_bo_alloc(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out)
{
    return litenpu_bo_alloc_ex(
        dev, partition, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES, 0u, bo_out);
}

int litenpu_bo_alloc_aligned(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    litenpu_bo_t         **bo_out)
{
    return litenpu_bo_alloc_ex(
        dev, partition, size_bytes, align_bytes, 0u, bo_out);
}

int litenpu_bo_alloc_ex(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    uint32_t               flags,
    litenpu_bo_t         **bo_out)
{
    uint8_t space_id = 0u;
    uint64_t eff_align;
    uint64_t alloc_bytes;
    litenpu_mem_kind_t requested_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    litenpu_mem_kind_t actual_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    litenpu_dev_addr_t dev_addr = LITENPU_DEV_ADDR_INVALID;
    void *host_ptr = NULL;
    void *mem_handle = NULL;
    const litenpu_backend_mem_ext_ops_t *ext = NULL;
    bool use_mem_ext = false;
    litenpu_bo_t *bo;
    int rc;

    if (dev == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    rc = litenpu_bo_alloc_flags_to_mem_kind(flags, &requested_kind);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (size_bytes == 0ULL || !partition_to_space_id(partition, &space_id)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (align_bytes == 0ULL) {
        align_bytes = (uint64_t)LITENPU_ALIGN_BYTES;
    }
    if ((align_bytes & (align_bytes - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    eff_align = (align_bytes < (uint64_t)LITENPU_ALIGN_BYTES)
        ? (uint64_t)LITENPU_ALIGN_BYTES
        : align_bytes;

    if (partition == LITENPU_BO_ONCHIP) {
        if (flags != 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        litenpu_dev_lock(dev);
        rc = onchip_alloc_locked(dev, 0u, size_bytes, eff_align,
                                 (uint8_t)LITENPU_ONCHIP_OWNER_MANUAL,
                                 0u, 0u, bo_out);
        litenpu_dev_unlock(dev);
        return rc;
    }

    alloc_bytes = LITENPU_PAD64(size_bytes);
    if (alloc_bytes < size_bytes) {
        return LITENPU_ERR_NO_MEM;
    }

    ext = litenpu_backend_mem_ext_lookup(dev->ops);
    if (requested_kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
        if (ext == NULL ||
            ext->mem_alloc_ex == NULL ||
            ext->mem_free_ex == NULL ||
            ((ext->caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY) == 0u)) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        use_mem_ext = true;
    } else if (ext != NULL && ext->mem_alloc_ex != NULL && ext->mem_free_ex != NULL) {
        use_mem_ext = true;
    }

    litenpu_dev_lock(dev);
    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    if (use_mem_ext) {
        rc = ext->mem_alloc_ex(
            dev->bctx,
            alloc_bytes,
            eff_align,
            (uint32_t)partition,
            flags,
            &actual_kind,
            &dev_addr,
            &host_ptr,
            &mem_handle);
        if (rc == LITENPU_OK) {
            bool kind_bad = (actual_kind != requested_kind) ||
                            (dev_addr == LITENPU_DEV_ADDR_INVALID) ||
                            (requested_kind == LITENPU_MEM_KIND_DEVICE_ONLY && host_ptr != NULL);
            if (kind_bad) {
                ext->mem_free_ex(dev->bctx, mem_handle, actual_kind);
                rc = LITENPU_ERR_BACKEND;
            }
        }
    } else {
        actual_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
        rc = dev->ops->mem_alloc64(dev->bctx, alloc_bytes, eff_align, &dev_addr, &host_ptr);
    }

    if (rc != LITENPU_OK) {
        bo->in_use    = 0u;
        bo->owner_dev = NULL;
        litenpu_bo_mark_freed_locked(dev, bo);
        /* Rollback restored the slot/bitmap; publish that state before unlock. */
        (void)litenpu_dev_bo_epoch_bump(dev);
        litenpu_dev_unlock(dev);
        return rc;
    }

    bo->dev_addr      = dev_addr;
    bo->size_bytes    = size_bytes;
    bo->alloc_bytes   = alloc_bytes;
    bo->sub_offset    = 0ULL;
    bo->host_ptr      = (requested_kind == LITENPU_MEM_KIND_DEVICE_ONLY) ? NULL : host_ptr;
    bo->parent        = NULL;
    bo->ref_count     = 1u;
    bo->pin_count     = 0u;
    bo->owner_core    = 0u;
    bo->partition     = (uint8_t)partition;
    bo->space_id      = space_id;
    bo->is_subview    = 0u;
    bo->is_imported   = 0u;
    bo->mem_handle    = use_mem_ext ? mem_handle : NULL;
    bo->alloc_flags   = flags;
    bo->memory_kind   = (uint8_t)actual_kind;
    bo->mem_ext_owned = use_mem_ext ? 1u : 0u;
    if (space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
        dev->bo_used_bytes += alloc_bytes;
    }
    (void)litenpu_dev_bo_epoch_bump(dev);

    *bo_out = bo;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_alloc_caps(
    litenpu_device_t        *dev,
    litenpu_bo_alloc_caps_t *caps_out)
{
    const litenpu_backend_mem_ext_ops_t *ext;
    litenpu_device_info_t dinfo;
    uint32_t mem_is_local = 0u;
    uint64_t max_alloc = 0ULL;
    int rc;

    if (dev == NULL || caps_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(caps_out, sizeof(*caps_out));

    ext = litenpu_backend_mem_ext_lookup(dev->ops);
    if (ext != NULL && ext->get_alloc_caps != NULL) {
        rc = ext->get_alloc_caps(dev->bctx, caps_out);
        if (rc != LITENPU_OK) {
            litenpu_drv_memzero(caps_out, sizeof(*caps_out));
            return rc;
        }
        if (caps_out->abi_version != (uint32_t)LITENPU_BO_ALLOC_CAPS_ABI_VERSION ||
            caps_out->struct_size != (uint32_t)sizeof(litenpu_bo_alloc_caps_t)) {
            litenpu_drv_memzero(caps_out, sizeof(*caps_out));
            return LITENPU_ERR_BAD_ABI;
        }
        caps_out->reserved[0] = 0ULL;
        caps_out->reserved[1] = 0ULL;
        caps_out->reserved[2] = 0ULL;
        return LITENPU_OK;
    }

    litenpu_drv_memzero(&dinfo, sizeof(dinfo));
    if (litenpu_get_device_info(dev, &dinfo) == LITENPU_OK) {
        mem_is_local = (dinfo.mem_is_device_local != 0u) ? 1u : 0u;
        max_alloc    = dinfo.mem_total_bytes;
    } else {
        litenpu_dev_lock(dev);
        if (dev->num_cores > 0u) {
            mem_is_local = (dev->cores[0].caps.mem_is_device_local != 0u) ? 1u : 0u;
            max_alloc    = dev->cores[0].caps.vram_bytes;
        }
        litenpu_dev_unlock(dev);
    }

    litenpu_bo_alloc_caps_init_legacy(caps_out, mem_is_local, max_alloc);
    if (ext != NULL) {
        if ((ext->caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY) != 0u &&
            ext->mem_alloc_ex != NULL && ext->mem_free_ex != NULL) {
            caps_out->caps |= (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY;
            caps_out->supported_alloc_flags |= (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY;
            if ((ext->caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) != 0u) {
                caps_out->caps |= (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO;
            }
        }
        if ((ext->caps & (uint32_t)LITENPU_BO_CAP_BO_RW) != 0u &&
            ext->mem_write != NULL && ext->mem_read != NULL) {
            caps_out->caps |= (uint32_t)LITENPU_BO_CAP_BO_RW;
        }
        if (mem_is_local == 0u &&
            (ext->caps & (uint32_t)LITENPU_BO_CAP_IMPORT_USERPTR) != 0u &&
            ext->mem_import_userptr != NULL && ext->mem_free_ex != NULL) {
            caps_out->caps |= (uint32_t)LITENPU_BO_CAP_IMPORT_USERPTR;
            caps_out->supported_import_flags |= (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE;
            caps_out->userptr_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
        }
    }
    return LITENPU_OK;
}

int litenpu_bo_subview(
    litenpu_device_t *dev,
    litenpu_bo_t     *parent,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    litenpu_bo_t    **sub_bo_out)
{
    litenpu_bo_t *root;
    litenpu_bo_t *sub;
    void *sub_host = NULL;

    if (dev == NULL || parent == NULL || sub_bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *sub_bo_out = NULL;

    if ((offset_bytes & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_dev_lock(dev);
    if (parent->in_use == 0u ||
        (parent->owner_dev != NULL && parent->owner_dev != dev)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (offset_bytes > parent->size_bytes || size_bytes > (parent->size_bytes - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }
    if (parent->sub_offset > ((~(uint64_t)0ULL) - offset_bytes) ||
        parent->dev_addr > ((~(uint64_t)0ULL) - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }

    root = (parent->is_subview != 0u && parent->parent != NULL) ? parent->parent : parent;
    if (root->in_use == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (root->ref_count == 0xFFFFFFFFu) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    sub = alloc_bo_slot_locked(dev);
    if (sub == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    if (parent->host_ptr != NULL &&
        litenpu_bo_memory_kind(root) != LITENPU_MEM_KIND_DEVICE_ONLY &&
        litenpu_bo_memory_kind(root) != LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        if (sizeof(size_t) >= 8u || offset_bytes <= (uint64_t)(~(size_t)0u)) {
            sub_host = (void *)((uint8_t *)parent->host_ptr + (size_t)offset_bytes);
        } else {
            sub_host = NULL;
        }
    }

    root->ref_count += 1u;

    sub->dev_addr           = parent->dev_addr + offset_bytes;
    sub->size_bytes         = size_bytes;
    sub->alloc_bytes        = size_bytes;
    sub->sub_offset         = parent->sub_offset + offset_bytes;
    sub->host_ptr           = sub_host;
    sub->parent             = root;
    sub->ref_count          = 1u;
    sub->pin_count          = 0u;
    sub->owner_core         = parent->owner_core;
    sub->partition          = parent->partition;
    sub->space_id           = parent->space_id;
    sub->is_subview         = 1u;
    sub->is_imported        = 0u;
    sub->onchip_owner       = parent->onchip_owner;
    sub->onchip_state       = parent->onchip_state;
    sub->onchip_owner_id    = parent->onchip_owner_id;
    sub->onchip_owner_epoch = parent->onchip_owner_epoch;
    sub->mem_handle         = NULL;
    sub->alloc_flags        = root->alloc_flags;
    sub->memory_kind        = (uint8_t)litenpu_bo_memory_kind(root);
    sub->mem_ext_owned      = 0u;
    (void)litenpu_dev_bo_epoch_bump(dev);

    *sub_bo_out = sub;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_import_external(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    litenpu_dev_addr_t     dev_addr,
    void                  *host_ptr,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out)
{
    uint8_t space_id = 0u;
    litenpu_bo_t *bo;

    if (dev == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    if (size_bytes == 0ULL ||
        partition == LITENPU_BO_ONCHIP ||
        dev_addr == LITENPU_DEV_ADDR_INVALID ||
        !partition_to_space_id(partition, &space_id)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }

    litenpu_dev_lock(dev);
    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    bo->dev_addr      = dev_addr;
    bo->size_bytes    = size_bytes;
    bo->alloc_bytes   = size_bytes;
    bo->sub_offset    = 0ULL;
    bo->host_ptr      = host_ptr;
    bo->parent        = NULL;
    bo->ref_count     = 1u;
    bo->pin_count     = 0u;
    bo->owner_core    = 0u;
    bo->partition     = (uint8_t)partition;
    bo->space_id      = space_id;
    bo->is_subview    = 0u;
    bo->is_imported   = 1u;
    bo->mem_handle    = NULL;
    bo->alloc_flags   = 0u;
    bo->memory_kind   = (uint8_t)LITENPU_MEM_KIND_HOST_VISIBLE;
    bo->mem_ext_owned = 0u;
    (void)litenpu_dev_bo_epoch_bump(dev);

    *bo_out = bo;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_import_userptr(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    void                  *host_ptr,
    uint64_t               size_bytes,
    uint32_t               flags,
    litenpu_bo_t         **bo_out)
{
    uint8_t space_id = 0u;
    const litenpu_backend_mem_ext_ops_t *ext;
    litenpu_dev_addr_t dev_addr = LITENPU_DEV_ADDR_INVALID;
    void *mem_handle = NULL;
    litenpu_bo_t *bo;
    int rc;

    if (dev == NULL || host_ptr == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    if ((flags & ~((uint32_t)LITENPU_BO_IMPORT_FLAGS_KNOWN_MASK)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes == 0ULL ||
        partition == LITENPU_BO_ONCHIP ||
        !partition_to_space_id(partition, &space_id)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sizeof(size_t) < 8u && size_bytes > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }
    if ((((uintptr_t)host_ptr) & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (((uintptr_t)host_ptr + (size_t)size_bytes) < (uintptr_t)host_ptr) {
        return LITENPU_ERR_BOUNDS;
    }

    ext = litenpu_backend_mem_ext_lookup(dev->ops);
    if (ext == NULL ||
        ext->mem_import_userptr == NULL ||
        ext->mem_free_ex == NULL ||
        ((ext->caps & (uint32_t)LITENPU_BO_CAP_IMPORT_USERPTR) == 0u)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    litenpu_dev_lock(dev);
    if (dev->num_cores > 0u && dev->cores[0].caps.mem_is_device_local != 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    rc = ext->mem_import_userptr(
        dev->bctx,
        (uint32_t)partition,
        host_ptr,
        size_bytes,
        flags,
        &dev_addr,
        &mem_handle);
    if (rc == LITENPU_OK && dev_addr == LITENPU_DEV_ADDR_INVALID) {
        ext->mem_free_ex(dev->bctx, mem_handle, LITENPU_MEM_KIND_IMPORTED_USERPTR);
        rc = LITENPU_ERR_BACKEND;
    }
    if (rc != LITENPU_OK) {
        bo->in_use    = 0u;
        bo->owner_dev = NULL;
        litenpu_bo_mark_freed_locked(dev, bo);
        (void)litenpu_dev_bo_epoch_bump(dev);
        litenpu_dev_unlock(dev);
        return rc;
    }

    bo->dev_addr      = dev_addr;
    bo->size_bytes    = size_bytes;
    bo->alloc_bytes   = size_bytes;
    bo->sub_offset    = 0ULL;
    bo->host_ptr      = host_ptr;
    bo->parent        = NULL;
    bo->ref_count     = 1u;
    bo->pin_count     = 0u;
    bo->owner_core    = 0u;
    bo->partition     = (uint8_t)partition;
    bo->space_id      = space_id;
    bo->is_subview    = 0u;
    bo->is_imported   = 1u;
    bo->mem_handle    = mem_handle;
    bo->alloc_flags   = flags;
    bo->memory_kind   = (uint8_t)LITENPU_MEM_KIND_IMPORTED_USERPTR;
    bo->mem_ext_owned = 1u;
    (void)litenpu_dev_bo_epoch_bump(dev);

    *bo_out = bo;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_import_dmabuf_internal(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    int                    dmabuf_fd,
    uint32_t               flags,
    litenpu_bo_t         **bo_out)
{
    uint8_t space_id = 0u;
    const litenpu_backend_mem_ext_ops_t *ext;
    uint64_t size_bytes = 0ULL;
    uint64_t alloc_bytes = 0ULL;
    litenpu_dev_addr_t dev_addr = LITENPU_DEV_ADDR_INVALID;
    void *mem_handle = NULL;
    litenpu_bo_t *bo;
    int rc;

    if (dev == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    if (flags != 0u ||
        dmabuf_fd < 0 ||
        partition == LITENPU_BO_ONCHIP ||
        !partition_to_space_id(partition, &space_id)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    ext = litenpu_backend_mem_ext_lookup(dev->ops);
    if (ext == NULL ||
        ext->mem_import_dmabuf == NULL ||
        ext->mem_free_ex == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    litenpu_dev_lock(dev);
    if (dev->num_cores > 0u && dev->cores[0].caps.mem_is_device_local != 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    rc = ext->mem_import_dmabuf(
        dev->bctx,
        dmabuf_fd,
        flags,
        &size_bytes,
        &dev_addr,
        &mem_handle);
    if (rc == LITENPU_OK) {
        alloc_bytes = LITENPU_PAD64(size_bytes);
        if (size_bytes == 0ULL ||
            alloc_bytes < size_bytes ||
            dev_addr == LITENPU_DEV_ADDR_INVALID ||
            (dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
            mem_handle == NULL) {
            if (mem_handle != NULL) {
                ext->mem_free_ex(dev->bctx, mem_handle, LITENPU_MEM_KIND_IMPORTED_DMABUF);
            }
            rc = LITENPU_ERR_BACKEND;
        }
    }
    if (rc != LITENPU_OK) {
        bo->in_use    = 0u;
        bo->owner_dev = NULL;
        litenpu_bo_mark_freed_locked(dev, bo);
        (void)litenpu_dev_bo_epoch_bump(dev);
        litenpu_dev_unlock(dev);
        return rc;
    }

    bo->dev_addr      = dev_addr;
    bo->size_bytes    = size_bytes;
    bo->alloc_bytes   = alloc_bytes;
    bo->sub_offset    = 0ULL;
    bo->host_ptr      = NULL;
    bo->parent        = NULL;
    bo->ref_count     = 1u;
    bo->pin_count     = 0u;
    bo->owner_core    = 0u;
    bo->partition     = (uint8_t)partition;
    bo->space_id      = space_id;
    bo->is_subview    = 0u;
    bo->is_imported   = 1u;
    bo->mem_handle    = mem_handle;
    bo->alloc_flags   = flags;
    bo->memory_kind   = (uint8_t)LITENPU_MEM_KIND_IMPORTED_DMABUF;
    bo->mem_ext_owned = 1u;
    (void)litenpu_dev_bo_epoch_bump(dev);

    *bo_out = bo;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_export_dmabuf_internal(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint32_t          flags,
    int              *dmabuf_fd_out)
{
    const litenpu_backend_mem_ext_ops_t *ext;
    void *mem_handle = NULL;
    int fd = -1;
    int rc;

    if (dev == NULL || bo == NULL || dmabuf_fd_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dmabuf_fd_out = -1;

    if (flags != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    ext = litenpu_backend_mem_ext_lookup(dev->ops);
    if (ext == NULL || ext->mem_export_dmabuf == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    litenpu_dev_lock(dev);
    if (dev->num_cores > 0u && dev->cores[0].caps.mem_is_device_local != 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo->in_use == 0u ||
        (bo->owner_dev != NULL && bo->owner_dev != dev)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo->is_subview != 0u ||
        bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        bo->is_imported != 0u ||
        bo->mem_ext_owned == 0u ||
        bo->mem_handle == NULL ||
        litenpu_bo_memory_kind(bo) != LITENPU_MEM_KIND_HOST_VISIBLE) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    mem_handle = bo->mem_handle;
    rc = ext->mem_export_dmabuf(dev->bctx, mem_handle, flags, &fd);
    litenpu_dev_unlock(dev);

    if (rc != LITENPU_OK) {
        return rc;
    }
    if (fd < 0) {
        return LITENPU_ERR_BACKEND;
    }
    *dmabuf_fd_out = fd;
    return LITENPU_OK;
}

const char *litenpu_strerror(int err_code)
{
    switch (err_code) {
    case LITENPU_OK:                   return "OK";
    case LITENPU_ERR_NULL_PTR:         return "Null pointer";
    case LITENPU_ERR_ALIGNMENT:        return "Invalid alignment";
    case LITENPU_ERR_BAD_MAGIC:        return "Bad package magic";
    case LITENPU_ERR_BAD_ABI:          return "Incompatible ABI version";
    case LITENPU_ERR_PKG_TRUNCATED:    return "Truncated package";
    case LITENPU_ERR_CRC_MISMATCH:     return "CRC32 mismatch";
    case LITENPU_ERR_ARENA_TOO_SMALL:  return "Arena too small";
    case LITENPU_ERR_HW_CAPS_MISMATCH: return "Hardware capabilities mismatch";
    case LITENPU_ERR_UNSUPPORTED_OP:   return "Unsupported operator";
    case LITENPU_ERR_UNSUPPORTED_DTYPE:return "Unsupported data type";
    case LITENPU_ERR_HAL_DMA:          return "Hardware DMA error";
    case LITENPU_ERR_HAL_CFG:          return "Hardware configuration error";
    case LITENPU_ERR_HAL_TIMEOUT:      return "Hardware timeout";
    case LITENPU_ERR_BOUNDS:           return "Out of bounds";
    case LITENPU_ERR_IO:               return "I/O error";
    case LITENPU_ERR_JOB_TABLE_FULL:   return "Job table full";
    case LITENPU_ERR_JOB_NOT_FOUND:    return "Job not found";
    case LITENPU_ERR_JOB_BUSY:         return "Job busy";
    case LITENPU_ERR_INVALID_ARG:      return "Invalid argument";
    case LITENPU_ERR_NO_MEM:           return "Out of memory";
    case LITENPU_ERR_POOL_EXHAUSTED:   return "Metadata pool exhausted";
    case LITENPU_ERR_NOT_FOUND:        return "Not found";
    case LITENPU_ERR_BUSY:             return "Resource busy";
    case LITENPU_ERR_BACKEND:          return "Backend error";
    case LITENPU_ERR_CORE_RESET:       return "Core reset occurred";
    case LITENPU_ERR_BAD_PACKAGE:      return "Malformed package section/TLV";
    case LITENPU_ERR_BAD_PLAN:         return "Invalid execution plan";
    case LITENPU_ERR_PLAN_COUNT:       return "Package must contain exactly one execution plan";
    default:                           return "Unknown error";
    }
}

int litenpu_bo_pin_locked(litenpu_bo_t *bo)
{
    litenpu_bo_t *root;

    if (bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (bo->in_use == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    root = (bo->is_subview != 0u && bo->parent != NULL) ? bo->parent : bo;
    if (root->in_use == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bo->pin_count == 0xFFFFFFFFu || (root != bo && root->pin_count == 0xFFFFFFFFu)) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    bo->pin_count += 1u;
    if (root != bo) {
        root->pin_count += 1u;
    }
    return LITENPU_OK;
}

void litenpu_bo_unpin_locked(litenpu_bo_t *bo)
{
    litenpu_bo_t *root;

    if (bo == NULL || bo->in_use == 0u) {
        return;
    }
    root = (bo->is_subview != 0u && bo->parent != NULL) ? bo->parent : bo;
    if (bo->pin_count > 0u) {
        bo->pin_count -= 1u;
    }
    if (root != bo && root != NULL && root->in_use != 0u && root->pin_count > 0u) {
        root->pin_count -= 1u;
    }
}

int litenpu_bo_pin(litenpu_device_t *dev, litenpu_bo_t *bo)
{
    int rc;

    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_dev_lock(dev);
    rc = litenpu_bo_pin_locked(bo);
    litenpu_dev_unlock(dev);
    return rc;
}

int litenpu_bo_unpin(litenpu_device_t *dev, litenpu_bo_t *bo)
{
    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_dev_lock(dev);
    if (bo->in_use == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_bo_unpin_locked(bo);
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo)
{
    uint16_t saved_idx;
    uint8_t saved_space;
    uint32_t saved_core;
    uint64_t saved_onchip_end = 0ULL;
    uint64_t saved_alloc_bytes = 0ULL;

    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_dev_lock(dev);
    if (bo->in_use == 0u ||
        (bo->owner_dev != NULL && bo->owner_dev != dev)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    if (bo->is_subview != 0u) {
        litenpu_bo_t *root = bo->parent;
        if (bo->pin_count > 0u ||
            (root != NULL && root->pin_count > 0u &&
             bo->reserved != (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW)) {
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_BUSY;
        }
        if (root != NULL && root->in_use != 0u && root->ref_count > 1u) {
            root->ref_count -= 1u;
        }
        saved_idx = bo->slot_index;
        {
            uint32_t saved_gen = bo->generation;
            litenpu_drv_memzero(bo, sizeof(*bo));
            bo->slot_index = saved_idx;
            bo->generation = saved_gen;
            litenpu_bo_mark_freed_locked(dev, bo);
        }
        (void)litenpu_dev_bo_epoch_bump(dev);
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }

    if (bo->pin_count > 0u || bo->ref_count > 1u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BUSY;
    }

    saved_space = bo->space_id;
    saved_core  = bo->owner_core;
    saved_alloc_bytes = bo->alloc_bytes;
    if (saved_space == (uint8_t)LITENPU_SPACE_ONCHIP) {
        saved_onchip_end = bo->dev_addr + bo->alloc_bytes;
    }
    if (saved_space != (uint8_t)LITENPU_SPACE_ONCHIP &&
        bo->is_imported == 0u &&
        dev->bo_used_bytes >= saved_alloc_bytes) {
        dev->bo_used_bytes -= saved_alloc_bytes;
    }
    bo_release_backend_backing_locked(dev, bo);

    saved_idx = bo->slot_index;
    {
        uint32_t saved_gen = bo->generation;
        litenpu_drv_memzero(bo, sizeof(*bo));
        bo->slot_index = saved_idx;
        bo->generation = saved_gen;
        litenpu_bo_mark_freed_locked(dev, bo);
    }

    /* Rewind on-chip bump pointer only when the freed BO touched the high-water mark. */
    if (saved_space == (uint8_t)LITENPU_SPACE_ONCHIP && saved_core < dev->num_cores &&
        saved_onchip_end >= dev->cores[saved_core].onchip_bump_off) {
        uint64_t max_end = 0ULL;
        uint32_t i;
        if (dev->bo_chunks != NULL) {
            const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
            while (chunk != NULL) {
                for (i = 0u; i < chunk->cap; ++i) {
                    const litenpu_bo_t *other = &chunk->slots[i];
                    if (other->in_use != 0u && other->is_subview == 0u &&
                        other->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                        other->owner_core == saved_core) {
                        uint64_t end = other->dev_addr + other->alloc_bytes;
                        if (end > max_end) {
                            max_end = end;
                        }
                    }
                }
                chunk = chunk->next;
            }
        } else if (dev->bo_slots != NULL) {
            for (i = 0u; i < dev->bo_slot_cap; ++i) {
                const litenpu_bo_t *other = &dev->bo_slots[i];
                if (other->in_use != 0u && other->is_subview == 0u &&
                    other->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                    other->owner_core == saved_core) {
                    uint64_t end = other->dev_addr + other->alloc_bytes;
                    if (end > max_end) {
                        max_end = end;
                    }
                }
            }
        }
        dev->cores[saved_core].onchip_bump_off = max_end;
    }
    (void)litenpu_dev_bo_epoch_bump(dev);

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

static int bo_sync_range_impl(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    bool              use_full_size,
    uint32_t          dir)
{
    litenpu_dev_addr_t sync_dev_addr;
    void *sync_host_ptr = NULL;
    uint64_t eff_size;
    const litenpu_backend_ops_t *ops;
    void *bctx;

    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dir == 0u || (dir & ~(LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_dev_lock(dev);
    if (bo->in_use == 0u ||
        (bo->owner_dev != NULL && bo->owner_dev != dev) ||
        bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_DEVICE_ONLY) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    eff_size = use_full_size ? bo->size_bytes : size_bytes;
    if (offset_bytes > bo->size_bytes || eff_size > (bo->size_bytes - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }
    if (eff_size == 0ULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }
    if (bo->host_ptr != NULL) {
        if (sizeof(size_t) < 8u &&
            (offset_bytes > (uint64_t)(~(size_t)0u) || eff_size > (uint64_t)(~(size_t)0u))) {
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_BOUNDS;
        }
        sync_host_ptr = (void *)((uint8_t *)bo->host_ptr + (size_t)offset_bytes);
    }

    sync_dev_addr = bo->dev_addr + offset_bytes;
    ops           = dev->ops;
    bctx          = dev->bctx;
    litenpu_dev_unlock(dev);

    /* Execute blocking DMA/cache sync unlocked so concurrent threads/cores never stall. */
    return ops->mem_sync64(bctx, sync_dev_addr, sync_host_ptr, eff_size, dir);
}

int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)
{
    return bo_sync_range_impl(dev, bo, 0ULL, 0ULL, true, dir);
}

int litenpu_bo_sync_range(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir)
{
    return bo_sync_range_impl(dev, bo, offset_bytes, size_bytes, false, dir);
}

static int bo_rw_impl(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    const void       *src_host,
    void             *dst_host,
    uint64_t          size_bytes,
    bool              is_write)
{
    const litenpu_bo_t *root;
    litenpu_mem_kind_t kind;
    void *root_handle;
    uint8_t mem_ext_owned;
    void *bo_host_ptr;
    litenpu_dev_addr_t bo_dev_addr;
    uint64_t root_offset;
    const litenpu_backend_ops_t *ops;
    const litenpu_backend_mem_ext_ops_t *ext;
    void *bctx;

    if (dev == NULL || bo == NULL || (is_write ? (src_host == NULL) : (dst_host == NULL))) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_dev_lock(dev);
    if (bo->in_use == 0u || (bo->owner_dev != NULL && bo->owner_dev != dev)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    root = (bo->is_subview != 0u && bo->parent != NULL) ? bo->parent : bo;
    if (root->in_use == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    kind = litenpu_bo_memory_kind(root);
    if (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP || kind == LITENPU_MEM_KIND_ONCHIP) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (offset_bytes > bo->size_bytes || size_bytes > (bo->size_bytes - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }
    if (bo->sub_offset > ((~(uint64_t)0ULL) - offset_bytes) ||
        bo->dev_addr > ((~(uint64_t)0ULL) - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }
    root_offset = bo->sub_offset + offset_bytes;
    if (root_offset > root->size_bytes || size_bytes > (root->size_bytes - root_offset)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }
    if (bo->pin_count > 0u || root->pin_count > 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BUSY;
    }
    if (is_write &&
        kind == LITENPU_MEM_KIND_IMPORTED_USERPTR &&
        ((root->alloc_flags & (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) == 0u)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    root_handle   = root->mem_handle;
    mem_ext_owned = root->mem_ext_owned;
    bo_host_ptr   = bo->host_ptr;
    bo_dev_addr   = bo->dev_addr;
    ops           = dev->ops;
    bctx          = dev->bctx;
    litenpu_dev_unlock(dev);

    ext = litenpu_backend_mem_ext_lookup(ops);
    if (kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
        if (ext == NULL || mem_ext_owned == 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (is_write) {
            if (ext->mem_write == NULL) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            return ext->mem_write(bctx, root_handle, root_offset, src_host, size_bytes);
        }
        if (ext->mem_read == NULL) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        return ext->mem_read(bctx, root_handle, root_offset, dst_host, size_bytes);
    }

    if (kind == LITENPU_MEM_KIND_HOST_VISIBLE ||
        kind == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
        if (bo_host_ptr != NULL) {
            uint8_t *bo_byte_ptr;
            int rc;

            if (sizeof(size_t) < 8u &&
                (offset_bytes > (uint64_t)(~(size_t)0u) ||
                 size_bytes > (uint64_t)(~(size_t)0u))) {
                return LITENPU_ERR_BOUNDS;
            }
            bo_byte_ptr = (uint8_t *)bo_host_ptr + (size_t)offset_bytes;
            if (is_write) {
                litenpu_drv_memcpy(bo_byte_ptr, src_host, (size_t)size_bytes);
                if (ops != NULL && ops->mem_sync64 != NULL) {
                    return ops->mem_sync64(
                        bctx, bo_dev_addr + offset_bytes, bo_byte_ptr,
                        size_bytes, LITENPU_SYNC_TO_DEV);
                }
                return LITENPU_OK;
            }
            if (ops != NULL && ops->mem_sync64 != NULL) {
                rc = ops->mem_sync64(
                    bctx, bo_dev_addr + offset_bytes, bo_byte_ptr,
                    size_bytes, LITENPU_SYNC_FROM_DEV);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            litenpu_drv_memcpy(dst_host, bo_byte_ptr, (size_t)size_bytes);
            return LITENPU_OK;
        }

        if (ext != NULL && mem_ext_owned != 0u) {
            if (is_write && ext->mem_write != NULL) {
                return ext->mem_write(bctx, root_handle, root_offset, src_host, size_bytes);
            }
            if (!is_write && ext->mem_read != NULL) {
                return ext->mem_read(bctx, root_handle, root_offset, dst_host, size_bytes);
            }
        }
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_bo_write(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes)
{
    return bo_rw_impl(dev, bo, dst_offset, src_host, NULL, size_bytes, true);
}

int litenpu_bo_read(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes)
{
    return bo_rw_impl(dev, bo, src_offset, NULL, dst_host, size_bytes, false);
}

/* On-Chip Block RAM Scratchpad (`AddrSpaceID = 7`) Bump Allocator ------------------------------ */

int litenpu_onchip_alloc(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    litenpu_bo_t    **bo_out)
{
    int rc;
    if (dev == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    litenpu_dev_lock(dev);
    rc = onchip_alloc_locked(dev, core_id, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES,
                             (uint8_t)LITENPU_ONCHIP_OWNER_MANUAL,
                             0u, 0u, bo_out);
    litenpu_dev_unlock(dev);
    return rc;
}

int litenpu_onchip_owner_claim(
    litenpu_device_t *dev,
    uint32_t         *owner_id_out,
    uint16_t         *owner_epoch_out)
{
    uint32_t id;
    uint16_t epoch;

    if (dev == NULL || owner_id_out == NULL || owner_epoch_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *owner_id_out = 0u;
    *owner_epoch_out = 0u;

    litenpu_dev_lock(dev);
    id = dev->next_onchip_owner_id + 1u;
    if (id == 0u) {
        id = 1u;
    }
    epoch = (uint16_t)(dev->next_onchip_owner_epoch + 1u);
    if (epoch == 0u) {
        epoch = 1u;
    }
    dev->next_onchip_owner_id = id;
    dev->next_onchip_owner_epoch = epoch;
    *owner_id_out = id;
    *owner_epoch_out = epoch;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_onchip_alloc_owned(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    uint32_t          owner_id,
    uint16_t          owner_epoch,
    litenpu_bo_t    **bo_out)
{
    int rc;

    if (dev == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;
    if (owner_id == 0u || owner_epoch == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_dev_lock(dev);
    rc = onchip_alloc_locked(dev, core_id, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES,
                             (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE,
                             owner_id, owner_epoch, bo_out);
    litenpu_dev_unlock(dev);
    return rc;
}

static bool onchip_core_has_pinned_locked(const litenpu_device_t *dev, uint32_t core_id)
{
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u &&
                    bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                    bo->owner_core == core_id &&
                    bo->pin_count > 0u) {
                    return true;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u &&
                bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                bo->owner_core == core_id &&
                bo->pin_count > 0u) {
                return true;
            }
        }
    }
    return false;
}

/*
 * Explicit ONCHIP lifecycle rule: workspace `ACTIVE` allocations remain owned by
 * their live context and are never reclaimed by core reset; only caller-owned
 * manual allocations (legacy safe-to-invalidate explicit reset) and workspace
 * allocations explicitly detached to `RELEASED`/`ABANDONED` are eligible. Pinned
 * BOs, subviews, and roots with live subview references are always preserved.
 */
static bool onchip_bo_reclaimable_locked(const litenpu_bo_t *bo)
{
    if (bo == NULL || bo->in_use == 0u ||
        bo->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
        bo->partition != (uint8_t)LITENPU_BO_ONCHIP) {
        return false;
    }
    if (bo->is_subview != 0u || bo->pin_count > 0u || bo->ref_count > 1u) {
        return false;
    }
    if (bo->onchip_owner == (uint8_t)LITENPU_ONCHIP_OWNER_MANUAL &&
        bo->onchip_state == (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE) {
        return true;
    }
    if (bo->onchip_owner == (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE &&
        (bo->onchip_state == (uint8_t)LITENPU_ONCHIP_STATE_RELEASED ||
         bo->onchip_state == (uint8_t)LITENPU_ONCHIP_STATE_ABANDONED)) {
        return true;
    }
    return false;
}

static void onchip_bo_release_metadata_locked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo)
{
    uint16_t saved_idx = bo->slot_index;
    uint32_t saved_gen = bo->generation;

    litenpu_drv_memzero(bo, sizeof(*bo));
    bo->slot_index = saved_idx;
    bo->generation = saved_gen;
    litenpu_bo_mark_freed_locked(dev, bo);
}

static uint64_t onchip_core_recompute_bump_locked(
    const litenpu_device_t *dev,
    uint32_t                core_id)
{
    uint64_t max_end = 0ULL;
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u && bo->is_subview == 0u &&
                    bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
                    bo->owner_core == core_id) {
                    uint64_t end = bo->dev_addr + bo->alloc_bytes;
                    if (end > max_end) {
                        max_end = end;
                    }
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u && bo->is_subview == 0u &&
                bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
                bo->owner_core == core_id) {
                uint64_t end = bo->dev_addr + bo->alloc_bytes;
                if (end > max_end) {
                    max_end = end;
                }
            }
        }
    }
    return max_end;
}

/* Keep ONCHIP subviews coherent with a detached root so a pre-existing subview
 * cannot appear independently ACTIVE/bindable after root detach. (No production
 * runtime path creates ONCHIP subviews today, but internal callers may.) */
static void onchip_sync_subview_state_locked(
    litenpu_device_t *dev,
    const litenpu_bo_t *root,
    uint8_t            new_state)
{
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                litenpu_bo_t *sub = &chunk->slots[i];
                if (sub->in_use != 0u && sub->is_subview != 0u &&
                    sub->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
                    sub->parent == root) {
                    sub->onchip_state = new_state;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litenpu_bo_t *sub = &dev->bo_slots[i];
            if (sub->in_use != 0u && sub->is_subview != 0u &&
                sub->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP &&
                sub->parent == root) {
                sub->onchip_state = new_state;
            }
        }
    }
}

int litenpu_onchip_bo_detach(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint32_t          owner_id,
    uint16_t          owner_epoch,
    bool              abandoned)
{
    uint8_t new_state;
    bool    changed = false;
    int     rc = LITENPU_OK;

    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (owner_id == 0u || owner_epoch == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    new_state = abandoned ? (uint8_t)LITENPU_ONCHIP_STATE_ABANDONED
                          : (uint8_t)LITENPU_ONCHIP_STATE_RELEASED;

    litenpu_dev_lock(dev);
    if (bo->in_use == 0u || bo->owner_dev != dev ||
        bo->space_id != (uint8_t)LP_HWD_SPACE_ONCHIP ||
        bo->partition != (uint8_t)LITENPU_BO_ONCHIP ||
        bo->is_subview != 0u ||
        bo->onchip_owner != (uint8_t)LITENPU_ONCHIP_OWNER_WORKSPACE ||
        bo->onchip_owner_id != owner_id ||
        bo->onchip_owner_epoch != owner_epoch) {
        rc = LITENPU_ERR_INVALID_ARG;
    } else if (bo->onchip_state == (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE) {
        bo->onchip_state = new_state;
        changed = true;
    } else if (bo->onchip_state == (uint8_t)LITENPU_ONCHIP_STATE_RELEASED &&
               abandoned) {
        bo->onchip_state = new_state;
        changed = true;
    } else if (bo->onchip_state == new_state) {
        /* Idempotent transition. */
    } else {
        rc = LITENPU_ERR_INVALID_ARG;
    }
    if (rc == LITENPU_OK && changed) {
        onchip_sync_subview_state_locked(dev, bo, new_state);
        (void)litenpu_dev_bo_epoch_bump(dev);
    }
    litenpu_dev_unlock(dev);
    return rc;
}

int litenpu_onchip_reclaim_core_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool              require_unpinned)
{
    litenpu_core_state_t *core;
    uint32_t i;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= dev->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (require_unpinned && onchip_core_has_pinned_locked(dev, core_id)) {
        return LITENPU_ERR_BUSY;
    }
    core = &dev->cores[core_id];

    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->owner_core == core_id &&
                    onchip_bo_reclaimable_locked(bo)) {
                    onchip_bo_release_metadata_locked(dev, bo);
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->owner_core == core_id &&
                onchip_bo_reclaimable_locked(bo)) {
                onchip_bo_release_metadata_locked(dev, bo);
            }
        }
    }

    core->onchip_bump_off = onchip_core_recompute_bump_locked(dev, core_id);
    core->onchip_reclaim_epoch += 1u;
    if (core->onchip_reclaim_epoch == 0u) {
        core->onchip_reclaim_epoch = 1u;
    }
    (void)litenpu_dev_bo_epoch_bump(dev);
    return LITENPU_OK;
}

int litenpu_onchip_reset(litenpu_device_t *dev, uint32_t core_id)
{
    int rc;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_dev_lock(dev);
    rc = litenpu_onchip_reclaim_core_locked(dev, core_id, true);
    litenpu_dev_unlock(dev);
    return rc;
}

uint32_t litenpu_onchip_core_reclaim_epoch(
    const litenpu_device_t *dev,
    uint32_t                core_id)
{
    litenpu_device_t *mdev = (litenpu_device_t *)(uintptr_t)dev;
    uint32_t          epoch;

    if (dev == NULL) {
        return 0u;
    }
    litenpu_dev_lock(mdev);
    if (core_id >= mdev->num_cores) {
        litenpu_dev_unlock(mdev);
        return 0u;
    }
    epoch = mdev->cores[core_id].onchip_reclaim_epoch;
    litenpu_dev_unlock(mdev);
    return epoch;
}

void *litenpu_bo_host_ptr(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? bo->host_ptr : NULL;
}

uint64_t litenpu_bo_size(const litenpu_bo_t *bo)
{
    return (bo != NULL) ? bo->size_bytes : 0ULL;
}

uint64_t litenpu_onchip_avail_bytes(const litenpu_device_t *dev, uint32_t core_id)
{
    litenpu_device_t *mdev = (litenpu_device_t *)(uintptr_t)dev;
    uint64_t aligned_off;
    uint64_t cap;
    uint64_t avail;
    if (dev == NULL) {
        return 0ULL;
    }
    /*
     * `onchip_bump_off` is updated under the device lock by ONCHIP alloc/free,
     * reset, and scheduler reclamation. Take the same lock here so concurrent
     * admission/diagnostic reads observe a synchronized snapshot (no data race
     * against `litenpu_bo_free()` rewind; lock acquisition order remains
     * admission lock -> device lock).
     */
    litenpu_dev_lock(mdev);
    if (core_id >= mdev->num_cores) {
        litenpu_dev_unlock(mdev);
        return 0ULL;
    }
    aligned_off = LITENPU_PAD64(mdev->cores[core_id].onchip_bump_off);
    cap         = mdev->cores[core_id].caps.onchip_bytes;
    avail       = (aligned_off < cap) ? (cap - aligned_off) : 0ULL;
    litenpu_dev_unlock(mdev);
    return avail;
}
