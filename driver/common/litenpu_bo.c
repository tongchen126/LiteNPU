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
#if defined(LITENPU_LINK_LINUX_BACKENDS) && !defined(LITENPU_FREESTANDING) && !defined(LITENPU_PROFILE_BAREMETAL)
#include "litenpu_linux.h"
#endif

/* Built-In Zero-Malloc Static Fallback Pools --------------------------------------------------- */

static uint32_t                 g_pool_spin = 0u;
static struct litenpu_device    g_static_devices[LITENPU_DEFAULT_MAX_DEVICES];
static uint8_t                  g_static_dev_used[LITENPU_DEFAULT_MAX_DEVICES];

static litenpu_bo_t             g_static_bo_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFAULT_BO_SLOTS];
static uint8_t                  g_static_bo_pool_used[LITENPU_DEFAULT_MAX_DEVICES];

static litenpu_sched_job_slot_t g_static_job_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFAULT_JOB_SLOTS];
static uint8_t                  g_static_job_pool_used[LITENPU_DEFAULT_MAX_DEVICES];

#if (LITENPU_DEFERRED_DESC_CAP > 0u)
#define LITENPU_DEF_DESC_ARRAY_LEN LITENPU_DEFERRED_DESC_CAP
static litenpu_hw_tile_desc_t   g_static_def_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEF_DESC_ARRAY_LEN];
static uint8_t                  g_static_def_pool_used[LITENPU_DEFAULT_MAX_DEVICES];
#endif

/* Pluggable URI Backend Registry & Optional Weak Built-In Backend Hooks ------------------------ */

typedef struct {
    char                        scheme[16];
    const litenpu_backend_ops_t *ops;
} litenpu_backend_reg_entry_t;

static litenpu_backend_reg_entry_t g_backend_registry[LITENPU_MAX_BACKEND_SCHEMES];

#if defined(__GNUC__) || defined(__clang__)
/*
 * Optional backend hooks resolved only when the corresponding backend source is
 * linked: `mock://` for host/test builds and `baremetal://` for bare-metal builds.
 * The default Linux production library links neither; removed legacy Linux
 * bring-up schemes have no hooks and resolve to LITENPU_ERR_NOT_FOUND.
 */
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_mock_ops(void);
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_baremetal_ops(void);
__attribute__((weak)) int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out);
#if !defined(__KERNEL__)
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_npu_dev_ops(void);
__attribute__((weak)) const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops);
#endif
#endif

#if defined(LITENPU_LINK_LINUX_BACKENDS) && !defined(LITENPU_FREESTANDING) && !defined(LITENPU_PROFILE_BAREMETAL)
/*
 * Strong reference to `litenpu_linux_init()` (declared in internal `litenpu_linux.h`)
 * ensures static `liblitenpu.a` links pull `linux_backends_init.o` and its backend
 * objects (and constructor) whenever `litenpu_open*()` is referenced. Freestanding,
 * bare-metal, and kernel builds do not define `LITENPU_LINK_LINUX_BACKENDS` and omit
 * this path entirely.
 */
static void litenpu_ensure_linux_backends_linked(void)
{
    static uint32_t inited = 0u;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    if (__atomic_load_n(&inited, __ATOMIC_ACQUIRE) == 0u) {
        (void)litenpu_linux_init();
        __atomic_store_n(&inited, 1u, __ATOMIC_RELEASE);
    }
#else
    if (inited == 0u) {
        (void)litenpu_linux_init();
        inited = 1u;
    }
#endif
}
#endif

const litenpu_kernel_backend_ops_t *litenpu_get_kernel_backend_ops(
    const litenpu_backend_ops_t *ops)
{
    if (ops == NULL) {
        return NULL;
    }
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__KERNEL__)
    if (litenpu_npu_dev_match_kernel_ops != NULL) {
        return litenpu_npu_dev_match_kernel_ops(ops);
    }
#endif
    return NULL;
}

int litenpu_register_backend(const char *scheme, const litenpu_backend_ops_t *ops)
{
    size_t len = 0u;
    uint32_t i;
    int32_t free_idx = -1;

    if (scheme == NULL || ops == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    while (scheme[len] != '\0') {
        ++len;
        if (len >= sizeof(g_backend_registry[0].scheme)) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    if (len == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_spin_lock(&g_pool_spin);
    for (i = 0u; i < LITENPU_MAX_BACKEND_SCHEMES; ++i) {
        if (g_backend_registry[i].ops != NULL) {
            if (litenpu_drv_scheme_eq(scheme, len, g_backend_registry[i].scheme)) {
                g_backend_registry[i].ops = ops;
                litenpu_drv_spin_unlock(&g_pool_spin);
                return LITENPU_OK;
            }
        } else if (free_idx < 0) {
            free_idx = (int32_t)i;
        }
    }

    if (free_idx < 0) {
        litenpu_drv_spin_unlock(&g_pool_spin);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    for (i = 0u; i < (uint32_t)len; ++i) {
        g_backend_registry[free_idx].scheme[i] = litenpu_drv_tolower(scheme[i]);
    }
    g_backend_registry[free_idx].scheme[len] = '\0';
    g_backend_registry[free_idx].ops         = ops;
    litenpu_drv_spin_unlock(&g_pool_spin);
    return LITENPU_OK;
}

static const litenpu_backend_ops_t *litenpu_resolve_uri_backend(const char *uri, size_t *scheme_len_out)
{
    size_t slen = 0u;
    uint32_t i;

    while (uri[slen] != '\0' && uri[slen] != ':' && uri[slen] != '?' && uri[slen] != '/') {
        ++slen;
    }
    if (scheme_len_out != NULL) {
        *scheme_len_out = slen;
    }
    if (slen == 0u) {
        return NULL;
    }

    litenpu_drv_spin_lock(&g_pool_spin);
    for (i = 0u; i < LITENPU_MAX_BACKEND_SCHEMES; ++i) {
        if (g_backend_registry[i].ops != NULL &&
            litenpu_drv_scheme_eq(uri, slen, g_backend_registry[i].scheme)) {
            const litenpu_backend_ops_t *found = g_backend_registry[i].ops;
            litenpu_drv_spin_unlock(&g_pool_spin);
            return found;
        }
    }
    litenpu_drv_spin_unlock(&g_pool_spin);

#if defined(__GNUC__) || defined(__clang__)
    if (litenpu_drv_scheme_eq(uri, slen, "mock") && litenpu_backend_mock_ops != NULL) {
        return litenpu_backend_mock_ops();
    }
    /*
     * Canonical bare-metal scheme is `baremetal://`; legacy `soc://` and
     * `litex://` are deprecated aliases that converge on the same bare-metal
     * backend ops table.
     */
    if ((litenpu_drv_scheme_eq(uri, slen, "baremetal") ||
         litenpu_drv_scheme_eq(uri, slen, "soc") ||
         litenpu_drv_scheme_eq(uri, slen, "litex")) &&
        litenpu_backend_baremetal_ops != NULL) {
        return litenpu_backend_baremetal_ops();
    }
#if !defined(__KERNEL__)
    if ((litenpu_drv_scheme_eq(uri, slen, "npu") ||
         litenpu_drv_scheme_eq(uri, slen, "npu_dev")) &&
        litenpu_backend_npu_dev_ops != NULL) {
        return litenpu_backend_npu_dev_ops();
    }
#endif
#endif

    return NULL;
}

/* Static Pool Claim & Release Helpers ---------------------------------------------------------- */

static int32_t claim_static_slot(uint8_t *used_arr, uint32_t cap)
{
    uint32_t i;
    int32_t found = -1;
    litenpu_drv_spin_lock(&g_pool_spin);
    for (i = 0u; i < cap; ++i) {
        if (used_arr[i] == 0u) {
            used_arr[i] = 1u;
            found = (int32_t)i;
            break;
        }
    }
    litenpu_drv_spin_unlock(&g_pool_spin);
    return found;
}

static void release_static_slot(uint8_t *used_arr, int32_t slot, uint32_t cap)
{
    if (slot >= 0 && (uint32_t)slot < cap) {
        litenpu_drv_spin_lock(&g_pool_spin);
        used_arr[(uint32_t)slot] = 0u;
        litenpu_drv_spin_unlock(&g_pool_spin);
    }
}

static void release_device_pools(litenpu_device_t *dev)
{
    int32_t dev_slot              = dev->static_dev_slot;
    bool owns_heap                = dev->owns_heap_dev;
    litenpu_platform_hooks_t hk   = dev->hooks;
    void *os_mtx                  = dev->os_mtx;
    litenpu_bo_chunk_t *chunk     = dev->bo_chunks;
    litenpu_sched_job_slot_t *js  = dev->job_slots_dynamic ? dev->job_slots : NULL;
    litenpu_deferred_job_t *dq    = dev->deferred_dynamic ? dev->deferred_queue : NULL;

    release_static_slot(g_static_bo_pool_used,  dev->static_bo_pool_slot,  LITENPU_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_job_pool_used, dev->static_job_pool_slot, LITENPU_DEFAULT_MAX_DEVICES);
#if (LITENPU_DEFERRED_DESC_CAP > 0u)
    release_static_slot(g_static_def_pool_used, dev->static_def_pool_slot, LITENPU_DEFAULT_MAX_DEVICES);
#endif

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
        release_static_slot(g_static_dev_used, dev_slot, LITENPU_DEFAULT_MAX_DEVICES);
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
    return litenpu_open_uri(eff_uri, cfg, dev_out);
}

int litenpu_open_uri(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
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

#if defined(LITENPU_LINK_LINUX_BACKENDS) && !defined(LITENPU_FREESTANDING) && !defined(LITENPU_PROFILE_BAREMETAL)
    litenpu_ensure_linux_backends_linked();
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

    rc = litenpu_open_with_backend(ops, bctx, true, cfg, dev_out);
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
    litenpu_device_cfg_t eff_cfg;
    litenpu_device_t *dev = NULL;
    int32_t dev_slot = -1;
    uint32_t num_cores;
    uint32_t i;
    int rc;

    if (ops == NULL || dev_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_out = NULL;

#if defined(LITENPU_LINK_LINUX_BACKENDS) && !defined(LITENPU_FREESTANDING) && !defined(LITENPU_PROFILE_BAREMETAL)
    litenpu_ensure_linux_backends_linked();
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
#if defined(__GNUC__) || defined(__clang__)
        if (litenpu_get_default_platform_hooks != NULL) {
            (void)litenpu_get_default_platform_hooks(&eff_cfg.platform_hooks);
        }
#endif
    }

    if (eff_cfg.platform_hooks.host_alloc != NULL && eff_cfg.platform_hooks.host_free == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    num_cores = ops->get_num_cores(bctx);
    if (num_cores == 0u || num_cores > LITENPU_MAX_CORES) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* 1. Claim `litenpu_device_t` storage from caller pool, host allocator, or static table. */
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
        dev_slot = claim_static_slot(g_static_dev_used, LITENPU_DEFAULT_MAX_DEVICES);
        if (dev_slot < 0) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        dev = &g_static_devices[(uint32_t)dev_slot];
    }

    litenpu_drv_memzero(dev, sizeof(*dev));
    dev->hooks                = eff_cfg.platform_hooks;
    dev->owns_heap_dev        = (eff_cfg.pools.device_storage == NULL &&
                                 eff_cfg.platform_hooks.host_alloc != NULL);
    dev->static_dev_slot      = dev_slot;
    dev->static_bo_pool_slot  = -1;
    dev->static_job_pool_slot = -1;
    dev->static_def_pool_slot = -1;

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
        int32_t bo_pool = claim_static_slot(g_static_bo_pool_used, LITENPU_DEFAULT_MAX_DEVICES);
        if (bo_pool < 0) {
            release_device_pools(dev);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        dev->static_bo_pool_slot = bo_pool;
        dev->bo_slots            = g_static_bo_pools[(uint32_t)bo_pool];
        dev->bo_slot_cap         = LITENPU_DEFAULT_BO_SLOTS;
        litenpu_drv_memzero(dev->bo_slots, (size_t)dev->bo_slot_cap * sizeof(litenpu_bo_t));
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            dev->bo_slots[i].slot_index = (uint16_t)i;
        }
    }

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
        int32_t job_pool = claim_static_slot(g_static_job_pool_used, LITENPU_DEFAULT_MAX_DEVICES);
        if (job_pool < 0) {
            release_device_pools(dev);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        dev->static_job_pool_slot = job_pool;
        dev->job_slots            = g_static_job_pools[(uint32_t)job_pool];
        dev->job_slot_cap         = LITENPU_DEFAULT_JOB_SLOTS;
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
            int32_t def_pool = claim_static_slot(g_static_def_pool_used, LITENPU_DEFAULT_MAX_DEVICES);
            if (def_pool >= 0) {
                dev->static_def_pool_slot = def_pool;
                dev->deferred_descs       = g_static_def_pools[(uint32_t)def_pool];
                dev->deferred_desc_cap    = LITENPU_DEFERRED_DESC_CAP;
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

    /* Release any remaining user-allocated root non-ONCHIP, non-imported BOs to prevent leaks. */
    if (dev->ops != NULL && dev->ops->mem_free64 != NULL) {
        if (dev->bo_chunks != NULL) {
            litenpu_bo_chunk_t *chunk = dev->bo_chunks;
            while (chunk != NULL) {
                for (i = 0u; i < chunk->cap; ++i) {
                    litenpu_bo_t *bo = &chunk->slots[i];
                    if (bo->in_use != 0u && bo->is_subview == 0u && bo->is_imported == 0u &&
                        bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                        dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
                    }
                    bo->in_use = 0u;
                }
                chunk = chunk->next;
            }
        } else if (dev->bo_slots != NULL) {
            for (i = 0u; i < dev->bo_slot_cap; ++i) {
                litenpu_bo_t *bo = &dev->bo_slots[i];
                if (bo->in_use != 0u && bo->is_subview == 0u && bo->is_imported == 0u &&
                    bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                    dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
                }
                bo->in_use = 0u;
            }
        }
    }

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
    uint32_t i;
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

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u && bo->is_subview == 0u && bo->is_imported == 0u &&
                    bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                    used_bytes += bo->alloc_bytes;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u && bo->is_subview == 0u && bo->is_imported == 0u &&
                bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                used_bytes += bo->alloc_bytes;
            }
        }
    }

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

static litenpu_bo_t *alloc_bo_slot_locked(litenpu_device_t *dev)
{
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        litenpu_bo_chunk_t *tail  = NULL;
        uint32_t last_cap         = LITENPU_DEFAULT_DYN_BO_SLOTS;

        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use == 0u) {
                    litenpu_bo_t *bo = &chunk->slots[i];
                    litenpu_drv_memzero(bo, sizeof(*bo));
                    bo->slot_index = (uint16_t)i;
                    bo->in_use     = 1u;
                    return bo;
                }
            }
            last_cap = chunk->cap;
            tail     = chunk;
            chunk    = chunk->next;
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
            slots[0].in_use = 1u;
            return &slots[0];
        }
        return NULL;
    }

    for (i = 0u; i < dev->bo_slot_cap; ++i) {
        if (dev->bo_slots[i].in_use == 0u) {
            litenpu_bo_t *bo = &dev->bo_slots[i];
            litenpu_drv_memzero(bo, sizeof(*bo));
            bo->slot_index = (uint16_t)i;
            bo->in_use     = 1u;
            return bo;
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
    bo->owner_core  = core_id;
    bo->partition   = (uint8_t)LITENPU_BO_ONCHIP;
    bo->space_id    = (uint8_t)LITENPU_SPACE_ONCHIP;
    bo->is_subview  = 0u;

    core->onchip_bump_off = aligned_off + alloc_bytes;
    *bo_out = bo;
    return LITENPU_OK;
}

int litenpu_bo_alloc(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out)
{
    return litenpu_bo_alloc_aligned(dev, partition, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES, bo_out);
}

int litenpu_bo_alloc_aligned(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    litenpu_bo_t         **bo_out)
{
    uint8_t space_id = 0u;
    uint64_t eff_align;
    uint64_t alloc_bytes;
    litenpu_dev_addr_t dev_addr = LITENPU_DEV_ADDR_INVALID;
    void *host_ptr = NULL;
    litenpu_bo_t *bo;
    int rc;

    if (dev == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bo_out = NULL;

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
        litenpu_dev_lock(dev);
        rc = onchip_alloc_locked(dev, 0u, size_bytes, eff_align, bo_out);
        litenpu_dev_unlock(dev);
        return rc;
    }

    alloc_bytes = LITENPU_PAD64(size_bytes);
    if (alloc_bytes < size_bytes) {
        return LITENPU_ERR_NO_MEM;
    }

    litenpu_dev_lock(dev);
    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    rc = dev->ops->mem_alloc64(dev->bctx, alloc_bytes, eff_align, &dev_addr, &host_ptr);
    if (rc != LITENPU_OK) {
        bo->in_use = 0u;
        litenpu_dev_unlock(dev);
        return rc;
    }

    bo->dev_addr    = dev_addr;
    bo->size_bytes  = size_bytes;
    bo->alloc_bytes = alloc_bytes;
    bo->sub_offset  = 0ULL;
    bo->host_ptr    = host_ptr;
    bo->parent      = NULL;
    bo->ref_count   = 1u;
    bo->owner_core  = 0u;
    bo->partition   = (uint8_t)partition;
    bo->space_id    = space_id;
    bo->is_subview  = 0u;

    *bo_out = bo;
    litenpu_dev_unlock(dev);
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
    if (parent->in_use == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (offset_bytes > parent->size_bytes || size_bytes > (parent->size_bytes - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }

    root = (parent->is_subview != 0u && parent->parent != NULL) ? parent->parent : parent;
    if (root->in_use == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    sub = alloc_bo_slot_locked(dev);
    if (sub == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    if (parent->host_ptr != NULL) {
        if (sizeof(size_t) >= 8u || offset_bytes <= (uint64_t)(~(size_t)0u)) {
            sub_host = (void *)((uint8_t *)parent->host_ptr + (size_t)offset_bytes);
        } else {
            sub_host = NULL;
        }
    }

    root->ref_count += 1u;

    sub->dev_addr    = parent->dev_addr + offset_bytes;
    sub->size_bytes  = size_bytes;
    sub->alloc_bytes = size_bytes;
    sub->sub_offset  = parent->sub_offset + offset_bytes;
    sub->host_ptr    = sub_host;
    sub->parent      = root;
    sub->ref_count   = 1u;
    sub->owner_core  = parent->owner_core;
    sub->partition   = parent->partition;
    sub->space_id    = parent->space_id;
    sub->is_subview  = 1u;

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

    bo->dev_addr    = dev_addr;
    bo->size_bytes  = size_bytes;
    bo->alloc_bytes = size_bytes;
    bo->sub_offset  = 0ULL;
    bo->host_ptr    = host_ptr;
    bo->parent      = NULL;
    bo->ref_count   = 1u;
    bo->owner_core  = 0u;
    bo->partition   = (uint8_t)partition;
    bo->space_id    = space_id;
    bo->is_subview  = 0u;
    bo->is_imported = 1u;

    *bo_out = bo;
    litenpu_dev_unlock(dev);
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

int litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo)
{
    uint16_t saved_idx;
    uint8_t saved_space;
    uint32_t saved_core;

    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_dev_lock(dev);
    if (bo->in_use == 0u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    if (bo->is_subview != 0u) {
        litenpu_bo_t *root = bo->parent;
        if (root != NULL && root->ref_count > 1u) {
            root->ref_count -= 1u;
        }
        saved_idx = bo->slot_index;
        litenpu_drv_memzero(bo, sizeof(*bo));
        bo->slot_index = saved_idx;
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }

    if (bo->ref_count > 1u) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BUSY;
    }

    saved_space = bo->space_id;
    saved_core  = bo->owner_core;
    if (saved_space != (uint8_t)LITENPU_SPACE_ONCHIP && bo->is_imported == 0u) {
        dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
    }

    saved_idx = bo->slot_index;
    litenpu_drv_memzero(bo, sizeof(*bo));
    bo->slot_index = saved_idx;

    /* Rewind on-chip bump pointer to remaining high-water mark (0 when active count == 0). */
    if (saved_space == (uint8_t)LITENPU_SPACE_ONCHIP && saved_core < dev->num_cores) {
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
    if (bo->in_use == 0u || bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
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
    rc = onchip_alloc_locked(dev, core_id, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES, bo_out);
    litenpu_dev_unlock(dev);
    return rc;
}

int litenpu_onchip_reset(litenpu_device_t *dev, uint32_t core_id)
{
    uint32_t i;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_dev_lock(dev);
    if (core_id >= dev->num_cores) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    dev->cores[core_id].onchip_bump_off = 0ULL;
    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u &&
                    bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                    bo->owner_core == core_id) {
                    uint16_t saved_idx = bo->slot_index;
                    litenpu_drv_memzero(bo, sizeof(*bo));
                    bo->slot_index = saved_idx;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u &&
                bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                bo->owner_core == core_id) {
                uint16_t saved_idx = bo->slot_index;
                litenpu_drv_memzero(bo, sizeof(*bo));
                bo->slot_index = saved_idx;
            }
        }
    }
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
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
    uint64_t aligned_off;
    uint64_t cap;
    if (dev == NULL || core_id >= dev->num_cores) {
        return 0ULL;
    }
    aligned_off = LITENPU_PAD64(dev->cores[core_id].onchip_bump_off);
    cap         = dev->cores[core_id].caps.onchip_bytes;
    return (aligned_off < cap) ? (cap - aligned_off) : 0ULL;
}
