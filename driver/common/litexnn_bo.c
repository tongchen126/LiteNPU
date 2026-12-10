/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 unified device lifecycle, backend URI registry,
 * 64-bit Buffer Object (`litexnn_bo_t`) allocator / subview slicer / cache-DMA
 * coherency sync, and per-core `AddrSpaceID=7` On-Chip Scratchpad bump allocator.
 *
 * Zero OS/POSIX/libc headers and zero `malloc`/`free`.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_internal.h"

/* Built-In Zero-Malloc Static Fallback Pools --------------------------------------------------- */

static uint32_t                 g_pool_spin = 0u;
static struct litexnn_device    g_static_devices[LITEXNN_DEFAULT_MAX_DEVICES];
static uint8_t                  g_static_dev_used[LITEXNN_DEFAULT_MAX_DEVICES];

static litexnn_bo_t             g_static_bo_pools[LITEXNN_DEFAULT_MAX_DEVICES][LITEXNN_DEFAULT_BO_SLOTS];
static uint8_t                  g_static_bo_pool_used[LITEXNN_DEFAULT_MAX_DEVICES];

static litexnn_sched_job_slot_t g_static_job_pools[LITEXNN_DEFAULT_MAX_DEVICES][LITEXNN_DEFAULT_JOB_SLOTS];
static uint8_t                  g_static_job_pool_used[LITEXNN_DEFAULT_MAX_DEVICES];

static litexnn_hw_tile_desc_t   g_static_def_pools[LITEXNN_DEFAULT_MAX_DEVICES][LITEXNN_DEFERRED_DESC_CAP];
static uint8_t                  g_static_def_pool_used[LITEXNN_DEFAULT_MAX_DEVICES];

/* Pluggable URI Backend Registry & Optional Weak Built-In Backend Hooks ------------------------ */

typedef struct {
    char                        scheme[16];
    const litexnn_backend_ops_t *ops;
} litexnn_backend_reg_entry_t;

static litexnn_backend_reg_entry_t g_backend_registry[LITEXNN_MAX_BACKEND_SCHEMES];

#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) const litexnn_backend_ops_t *litexnn_backend_mock_ops(void);
__attribute__((weak)) const litexnn_backend_ops_t *litexnn_backend_baremetal_ops(void);
__attribute__((weak)) const litexnn_backend_ops_t *litexnn_backend_linux_uio_ops(void);
__attribute__((weak)) const litexnn_backend_ops_t *litexnn_backend_pcie_ops(void);
#endif

int litexnn_register_backend(const char *scheme, const litexnn_backend_ops_t *ops)
{
    size_t len = 0u;
    uint32_t i;
    int32_t free_idx = -1;

    if (scheme == NULL || ops == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    while (scheme[len] != '\0') {
        ++len;
        if (len >= sizeof(g_backend_registry[0].scheme)) {
            return LITEXNN_ERR_INVALID_ARG;
        }
    }
    if (len == 0u) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    litexnn_drv_spin_lock(&g_pool_spin);
    for (i = 0u; i < LITEXNN_MAX_BACKEND_SCHEMES; ++i) {
        if (g_backend_registry[i].ops != NULL) {
            if (litexnn_drv_scheme_eq(scheme, len, g_backend_registry[i].scheme)) {
                g_backend_registry[i].ops = ops;
                litexnn_drv_spin_unlock(&g_pool_spin);
                return LITEXNN_OK;
            }
        } else if (free_idx < 0) {
            free_idx = (int32_t)i;
        }
    }

    if (free_idx < 0) {
        litexnn_drv_spin_unlock(&g_pool_spin);
        return LITEXNN_ERR_POOL_EXHAUSTED;
    }

    for (i = 0u; i < (uint32_t)len; ++i) {
        g_backend_registry[free_idx].scheme[i] = litexnn_drv_tolower(scheme[i]);
    }
    g_backend_registry[free_idx].scheme[len] = '\0';
    g_backend_registry[free_idx].ops         = ops;
    litexnn_drv_spin_unlock(&g_pool_spin);
    return LITEXNN_OK;
}

static const litexnn_backend_ops_t *litexnn_resolve_uri_backend(const char *uri, size_t *scheme_len_out)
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

    litexnn_drv_spin_lock(&g_pool_spin);
    for (i = 0u; i < LITEXNN_MAX_BACKEND_SCHEMES; ++i) {
        if (g_backend_registry[i].ops != NULL &&
            litexnn_drv_scheme_eq(uri, slen, g_backend_registry[i].scheme)) {
            const litexnn_backend_ops_t *found = g_backend_registry[i].ops;
            litexnn_drv_spin_unlock(&g_pool_spin);
            return found;
        }
    }
    litexnn_drv_spin_unlock(&g_pool_spin);

#if defined(__GNUC__) || defined(__clang__)
    if (litexnn_drv_scheme_eq(uri, slen, "mock") && litexnn_backend_mock_ops != NULL) {
        return litexnn_backend_mock_ops();
    }
    if ((litexnn_drv_scheme_eq(uri, slen, "baremetal") ||
         litexnn_drv_scheme_eq(uri, slen, "soc") ||
         litexnn_drv_scheme_eq(uri, slen, "litex")) &&
        litexnn_backend_baremetal_ops != NULL) {
        return litexnn_backend_baremetal_ops();
    }
    if ((litexnn_drv_scheme_eq(uri, slen, "uio") ||
         litexnn_drv_scheme_eq(uri, slen, "linux_uio") ||
         litexnn_drv_scheme_eq(uri, slen, "devmem")) &&
        litexnn_backend_linux_uio_ops != NULL) {
        return litexnn_backend_linux_uio_ops();
    }
    if ((litexnn_drv_scheme_eq(uri, slen, "pcie") ||
         litexnn_drv_scheme_eq(uri, slen, "pcie_linux")) &&
        litexnn_backend_pcie_ops != NULL) {
        return litexnn_backend_pcie_ops();
    }
#endif

    return NULL;
}

/* Static Pool Claim & Release Helpers ---------------------------------------------------------- */

static int32_t claim_static_slot(uint8_t *used_arr, uint32_t cap)
{
    uint32_t i;
    int32_t found = -1;
    litexnn_drv_spin_lock(&g_pool_spin);
    for (i = 0u; i < cap; ++i) {
        if (used_arr[i] == 0u) {
            used_arr[i] = 1u;
            found = (int32_t)i;
            break;
        }
    }
    litexnn_drv_spin_unlock(&g_pool_spin);
    return found;
}

static void release_static_slot(uint8_t *used_arr, int32_t slot, uint32_t cap)
{
    if (slot >= 0 && (uint32_t)slot < cap) {
        litexnn_drv_spin_lock(&g_pool_spin);
        used_arr[(uint32_t)slot] = 0u;
        litexnn_drv_spin_unlock(&g_pool_spin);
    }
}

static void release_device_pools(litexnn_device_t *dev)
{
    int32_t dev_slot = dev->static_dev_slot;
    release_static_slot(g_static_bo_pool_used,  dev->static_bo_pool_slot,  LITEXNN_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_job_pool_used, dev->static_job_pool_slot, LITEXNN_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_def_pool_used, dev->static_def_pool_slot, LITEXNN_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_dev_used,      dev_slot,                  LITEXNN_DEFAULT_MAX_DEVICES);
}

/* Device Configuration & Lifecycle Implementation ---------------------------------------------- */

void litexnn_device_cfg_init_default(litexnn_device_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litexnn_drv_memzero(cfg, sizeof(*cfg));
    cfg->cmdq_ring_order      = (uint8_t)LITEXNN_CMDQ_DEFAULT_RING_ORDER;
    cfg->enable_irqs          = false;
    cfg->override_dma_timeout = false;
    cfg->dma_timeout_cycles   = LITEXNN_DMA_TIMEOUT_DEFAULT;
    cfg->default_timeout_ms   = LITEXNN_DEFAULT_WAIT_TIMEOUT_MS;
}

static bool backend_ops_valid(const litexnn_backend_ops_t *ops)
{
    if (ops == NULL) {
        return false;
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

int litexnn_open_uri(
    const char                 *uri,
    const litexnn_device_cfg_t *cfg,
    litexnn_device_t          **dev_out)
{
    size_t scheme_len = 0u;
    const litexnn_backend_ops_t *ops;
    void *bctx = NULL;
    int rc;

    if (uri == NULL || dev_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    *dev_out = NULL;

    ops = litexnn_resolve_uri_backend(uri, &scheme_len);
    if (ops == NULL) {
        return (scheme_len == 0u) ? LITEXNN_ERR_INVALID_ARG : LITEXNN_ERR_NOT_FOUND;
    }
    if (ops->open == NULL) {
        return LITEXNN_ERR_BACKEND;
    }

    rc = ops->open(uri, (cfg != NULL) ? cfg->backend_cfg : NULL, &bctx);
    if (rc != LITEXNN_OK) {
        return rc;
    }

    rc = litexnn_open_with_backend(ops, bctx, true, cfg, dev_out);
    if (rc != LITEXNN_OK) {
        if (ops->close != NULL) {
            ops->close(bctx);
        }
        return rc;
    }
    return LITEXNN_OK;
}

int litexnn_open_with_backend(
    const litexnn_backend_ops_t *ops,
    void                        *bctx,
    bool                         take_ownership,
    const litexnn_device_cfg_t  *cfg,
    litexnn_device_t           **dev_out)
{
    litexnn_device_cfg_t eff_cfg;
    litexnn_device_t *dev = NULL;
    int32_t dev_slot = -1;
    uint32_t num_cores;
    uint32_t i;
    int rc;

    if (ops == NULL || dev_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    *dev_out = NULL;

    if (!backend_ops_valid(ops)) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    if (cfg != NULL) {
        litexnn_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litexnn_device_cfg_init_default(&eff_cfg);
    }

    num_cores = ops->get_num_cores(bctx);
    if (num_cores == 0u || num_cores > LITEXNN_MAX_CORES) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    /* 1. Claim `litexnn_device_t` storage from caller pool or built-in static table. */
    if (eff_cfg.pools.device_storage != NULL) {
        uintptr_t raw_addr = (uintptr_t)eff_cfg.pools.device_storage;
        uintptr_t aligned  = (raw_addr + (uintptr_t)(sizeof(uint64_t) - 1u)) &
                             ~(uintptr_t)(sizeof(uint64_t) - 1u);
        size_t pad_bytes   = (size_t)(aligned - raw_addr);
        if (eff_cfg.pools.device_storage_bytes <= pad_bytes ||
            (eff_cfg.pools.device_storage_bytes - pad_bytes) < sizeof(struct litexnn_device)) {
            return LITEXNN_ERR_ARENA_TOO_SMALL;
        }
        dev = (litexnn_device_t *)aligned;
    } else {
        dev_slot = claim_static_slot(g_static_dev_used, LITEXNN_DEFAULT_MAX_DEVICES);
        if (dev_slot < 0) {
            return LITEXNN_ERR_POOL_EXHAUSTED;
        }
        dev = &g_static_devices[(uint32_t)dev_slot];
    }

    litexnn_drv_memzero(dev, sizeof(*dev));
    dev->static_dev_slot      = dev_slot;
    dev->static_bo_pool_slot  = -1;
    dev->static_job_pool_slot = -1;
    dev->static_def_pool_slot = -1;

    /* 2. Claim BO metadata pool. */
    if (eff_cfg.pools.bo_slots != NULL) {
        if (eff_cfg.pools.bo_slot_cap == 0u) {
            release_device_pools(dev);
            return LITEXNN_ERR_INVALID_ARG;
        }
        dev->bo_slots    = eff_cfg.pools.bo_slots;
        dev->bo_slot_cap = eff_cfg.pools.bo_slot_cap;
    } else {
        int32_t bo_pool = claim_static_slot(g_static_bo_pool_used, LITEXNN_DEFAULT_MAX_DEVICES);
        if (bo_pool < 0) {
            release_device_pools(dev);
            return LITEXNN_ERR_POOL_EXHAUSTED;
        }
        dev->static_bo_pool_slot = bo_pool;
        dev->bo_slots            = g_static_bo_pools[(uint32_t)bo_pool];
        dev->bo_slot_cap         = LITEXNN_DEFAULT_BO_SLOTS;
    }
    litexnn_drv_memzero(dev->bo_slots, (size_t)dev->bo_slot_cap * sizeof(litexnn_bo_t));
    for (i = 0u; i < dev->bo_slot_cap; ++i) {
        dev->bo_slots[i].slot_index = (uint16_t)i;
    }

    /* 3. Claim scheduler job/fence tracking pool. */
    if (eff_cfg.pools.job_slots != NULL) {
        if (eff_cfg.pools.job_slot_cap == 0u) {
            release_device_pools(dev);
            return LITEXNN_ERR_INVALID_ARG;
        }
        dev->job_slots    = eff_cfg.pools.job_slots;
        dev->job_slot_cap = eff_cfg.pools.job_slot_cap;
    } else {
        int32_t job_pool = claim_static_slot(g_static_job_pool_used, LITEXNN_DEFAULT_MAX_DEVICES);
        if (job_pool < 0) {
            release_device_pools(dev);
            return LITEXNN_ERR_POOL_EXHAUSTED;
        }
        dev->static_job_pool_slot = job_pool;
        dev->job_slots            = g_static_job_pools[(uint32_t)job_pool];
        dev->job_slot_cap         = LITEXNN_DEFAULT_JOB_SLOTS;
    }
    litexnn_drv_memzero(dev->job_slots, (size_t)dev->job_slot_cap * sizeof(litexnn_sched_job_slot_t));

    /* 4. Optional deferred software priority staging pool (gracefully 0 if all static slots busy). */
    {
        int32_t def_pool = claim_static_slot(g_static_def_pool_used, LITEXNN_DEFAULT_MAX_DEVICES);
        if (def_pool >= 0) {
            dev->static_def_pool_slot = def_pool;
            dev->deferred_descs       = g_static_def_pools[(uint32_t)def_pool];
            dev->deferred_desc_cap    = LITEXNN_DEFERRED_DESC_CAP;
        }
    }

    dev->ops                  = ops;
    dev->bctx                 = bctx;
    dev->owns_bctx            = take_ownership;
    dev->enable_irqs          = eff_cfg.enable_irqs;
    dev->override_dma_timeout = eff_cfg.override_dma_timeout;
    dev->dma_timeout_cycles   = eff_cfg.dma_timeout_cycles;
    dev->default_timeout_ms   = (eff_cfg.default_timeout_ms != 0u)
        ? eff_cfg.default_timeout_ms
        : LITEXNN_DEFAULT_WAIT_TIMEOUT_MS;
    dev->requested_ring_order = (eff_cfg.cmdq_ring_order != 0u)
        ? eff_cfg.cmdq_ring_order
        : (uint8_t)LITEXNN_CMDQ_DEFAULT_RING_ORDER;
    dev->num_cores            = num_cores;
    dev->next_job_id          = 1ULL;

    LITEXNN_LOCK_INIT(&dev->lock);
    litexnn_drv_spin_init(&dev->spin);

    /* 5. Discover per-core capabilities & verify ABI version (`3`). */
    for (i = 0u; i < num_cores; ++i) {
        rc = ops->get_core_topology(bctx, i, &dev->cores[i].caps);
        if (rc != LITEXNN_OK) {
            LITEXNN_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return rc;
        }
        dev->cores[i].caps.core_id = i;
        if (dev->cores[i].caps.abi_version != (uint8_t)LITEXNN_ABI_VERSION) {
            LITEXNN_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return LITEXNN_ERR_BAD_ABI;
        }
        if (dev->cores[i].caps.phys_addr_bits == 0u) {
            dev->cores[i].caps.phys_addr_bits = (uint8_t)LITEXNN_PHYS_ADDR_BITS;
        }
        if (dev->cores[i].caps.max_ring_order == 0u) {
            dev->cores[i].caps.max_ring_order = (uint8_t)LITEXNN_CMDQ_MAX_RING_ORDER;
        }
    }

    /* 6. Initialize per-core `CommandRing v2` buffers, CSRs, and scheduler state. */
    rc = litexnn_sched_init_device(dev, &eff_cfg);
    if (rc != LITEXNN_OK) {
        litexnn_sched_shutdown_device(dev);
        LITEXNN_LOCK_DESTROY(&dev->lock);
        release_device_pools(dev);
        return rc;
    }

    *dev_out = dev;
    return LITEXNN_OK;
}

void litexnn_close(litexnn_device_t *dev)
{
    uint32_t i;
    const litexnn_backend_ops_t *ops;
    void *bctx;
    bool owns_bctx;

    if (dev == NULL) {
        return;
    }

    litexnn_dev_lock(dev);
    litexnn_sched_shutdown_device(dev);

    /* Release any remaining user-allocated root non-ONCHIP BOs to prevent backend leaks. */
    if (dev->bo_slots != NULL && dev->ops != NULL && dev->ops->mem_free64 != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litexnn_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u && bo->is_subview == 0u &&
                bo->space_id != (uint8_t)LITEXNN_SPACE_ONCHIP) {
                dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
            }
            bo->in_use = 0u;
        }
    }

    ops       = dev->ops;
    bctx      = dev->bctx;
    owns_bctx = dev->owns_bctx;
    litexnn_dev_unlock(dev);

    LITEXNN_LOCK_DESTROY(&dev->lock);
    release_device_pools(dev);

    if (owns_bctx && ops != NULL && ops->close != NULL) {
        ops->close(bctx);
    }
}

uint32_t litexnn_get_num_cores(const litexnn_device_t *dev)
{
    if (dev == NULL) {
        return 0u;
    }
    return dev->num_cores;
}

int litexnn_get_core_caps(
    const litexnn_device_t *dev,
    uint32_t                core_id,
    litexnn_core_caps_t    *caps_out)
{
    if (dev == NULL || caps_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (core_id >= dev->num_cores) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    litexnn_drv_memcpy(caps_out, &dev->cores[core_id].caps, sizeof(*caps_out));
    return LITEXNN_OK;
}

int litexnn_soft_reset_core(litexnn_device_t *dev, uint32_t core_id)
{
    int rc;
    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    litexnn_dev_lock(dev);
    if (core_id >= dev->num_cores) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }
    rc = litexnn_sched_reset_core_locked(
        dev, core_id, false, LITEXNN_ERR_CORE_RESET, 0u, false
    );
    litexnn_dev_unlock(dev);
    return rc;
}

/* 64-Bit Buffer Object (`litexnn_bo_t`) Allocation, Subview & Sync APIs ------------------------ */

static litexnn_bo_t *alloc_bo_slot_locked(litexnn_device_t *dev)
{
    uint32_t i;
    for (i = 0u; i < dev->bo_slot_cap; ++i) {
        if (dev->bo_slots[i].in_use == 0u) {
            litexnn_bo_t *bo = &dev->bo_slots[i];
            litexnn_drv_memzero(bo, sizeof(*bo));
            bo->slot_index = (uint16_t)i;
            bo->in_use     = 1u;
            return bo;
        }
    }
    return NULL;
}

static bool partition_to_space_id(litexnn_bo_partition_t partition, uint8_t *space_id_out)
{
    switch (partition) {
    case LITEXNN_BO_RAW:
    case LITEXNN_BO_CMDQ_RING:
        *space_id_out = (uint8_t)LITEXNN_SPACE_RAW;
        return true;
    case LITEXNN_BO_WEIGHTS:
    case LITEXNN_BO_ARENA:
    case LITEXNN_BO_INPUT:
    case LITEXNN_BO_OUTPUT:
    case LITEXNN_BO_AUX_KV:
    case LITEXNN_BO_LUT:
    case LITEXNN_BO_ONCHIP:
        *space_id_out = (uint8_t)partition;
        return true;
    default:
        return false;
    }
}

static int onchip_alloc_locked(
    litexnn_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    uint64_t          align_bytes,
    litexnn_bo_t    **bo_out)
{
    litexnn_core_state_t *core;
    uint64_t eff_align = (align_bytes < (uint64_t)LITEXNN_ALIGN_BYTES)
        ? (uint64_t)LITEXNN_ALIGN_BYTES
        : align_bytes;
    uint64_t aligned_off;
    uint64_t alloc_bytes;
    litexnn_bo_t *bo;

    if ((eff_align & (eff_align - 1ULL)) != 0ULL) {
        return LITEXNN_ERR_ALIGNMENT;
    }
    if (core_id >= dev->num_cores || size_bytes == 0ULL) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    core        = &dev->cores[core_id];
    aligned_off = LITEXNN_ALIGN_UP64(core->onchip_bump_off, eff_align);
    alloc_bytes = LITEXNN_PAD64(size_bytes);
    if (alloc_bytes < size_bytes || aligned_off < core->onchip_bump_off) {
        return LITEXNN_ERR_NO_MEM;
    }
    if (core->caps.onchip_bytes == 0ULL ||
        aligned_off > core->caps.onchip_bytes ||
        alloc_bytes > (core->caps.onchip_bytes - aligned_off)) {
        return LITEXNN_ERR_NO_MEM;
    }

    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        return LITEXNN_ERR_POOL_EXHAUSTED;
    }

    bo->dev_addr    = aligned_off;
    bo->size_bytes  = size_bytes;
    bo->alloc_bytes = alloc_bytes;
    bo->sub_offset  = 0ULL;
    bo->host_ptr    = NULL;
    bo->parent      = NULL;
    bo->ref_count   = 1u;
    bo->owner_core  = core_id;
    bo->partition   = (uint8_t)LITEXNN_BO_ONCHIP;
    bo->space_id    = (uint8_t)LITEXNN_SPACE_ONCHIP;
    bo->is_subview  = 0u;

    core->onchip_bump_off = aligned_off + alloc_bytes;
    *bo_out = bo;
    return LITEXNN_OK;
}

int litexnn_bo_alloc(
    litexnn_device_t      *dev,
    litexnn_bo_partition_t partition,
    uint64_t               size_bytes,
    litexnn_bo_t         **bo_out)
{
    return litexnn_bo_alloc_aligned(dev, partition, size_bytes, (uint64_t)LITEXNN_ALIGN_BYTES, bo_out);
}

int litexnn_bo_alloc_aligned(
    litexnn_device_t      *dev,
    litexnn_bo_partition_t partition,
    uint64_t               size_bytes,
    uint64_t               align_bytes,
    litexnn_bo_t         **bo_out)
{
    uint8_t space_id = 0u;
    uint64_t eff_align;
    uint64_t alloc_bytes;
    litexnn_dev_addr_t dev_addr = LITEXNN_DEV_ADDR_INVALID;
    void *host_ptr = NULL;
    litexnn_bo_t *bo;
    int rc;

    if (dev == NULL || bo_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    if (size_bytes == 0ULL || !partition_to_space_id(partition, &space_id)) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    if (align_bytes == 0ULL) {
        align_bytes = (uint64_t)LITEXNN_ALIGN_BYTES;
    }
    if ((align_bytes & (align_bytes - 1ULL)) != 0ULL) {
        return LITEXNN_ERR_ALIGNMENT;
    }
    eff_align = (align_bytes < (uint64_t)LITEXNN_ALIGN_BYTES)
        ? (uint64_t)LITEXNN_ALIGN_BYTES
        : align_bytes;

    if (partition == LITEXNN_BO_ONCHIP) {
        litexnn_dev_lock(dev);
        rc = onchip_alloc_locked(dev, 0u, size_bytes, eff_align, bo_out);
        litexnn_dev_unlock(dev);
        return rc;
    }

    alloc_bytes = LITEXNN_PAD64(size_bytes);
    if (alloc_bytes < size_bytes) {
        return LITEXNN_ERR_NO_MEM;
    }

    litexnn_dev_lock(dev);
    bo = alloc_bo_slot_locked(dev);
    if (bo == NULL) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_POOL_EXHAUSTED;
    }

    rc = dev->ops->mem_alloc64(dev->bctx, alloc_bytes, eff_align, &dev_addr, &host_ptr);
    if (rc != LITEXNN_OK) {
        bo->in_use = 0u;
        litexnn_dev_unlock(dev);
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
    litexnn_dev_unlock(dev);
    return LITEXNN_OK;
}

int litexnn_bo_subview(
    litexnn_device_t *dev,
    litexnn_bo_t     *parent,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    litexnn_bo_t    **sub_bo_out)
{
    litexnn_bo_t *root;
    litexnn_bo_t *sub;
    void *sub_host = NULL;

    if (dev == NULL || parent == NULL || sub_bo_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    *sub_bo_out = NULL;

    if ((offset_bytes & ((uint64_t)LITEXNN_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return LITEXNN_ERR_ALIGNMENT;
    }
    if (size_bytes == 0ULL) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    litexnn_dev_lock(dev);
    if (parent->in_use == 0u) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }
    if (offset_bytes > parent->size_bytes || size_bytes > (parent->size_bytes - offset_bytes)) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_BOUNDS;
    }

    root = (parent->is_subview != 0u && parent->parent != NULL) ? parent->parent : parent;
    if (root->in_use == 0u) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }

    sub = alloc_bo_slot_locked(dev);
    if (sub == NULL) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_POOL_EXHAUSTED;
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
    litexnn_dev_unlock(dev);
    return LITEXNN_OK;
}

int litexnn_bo_free(litexnn_device_t *dev, litexnn_bo_t *bo)
{
    uint16_t saved_idx;

    if (dev == NULL || bo == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_dev_lock(dev);
    if (bo->in_use == 0u) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }

    if (bo->is_subview != 0u) {
        litexnn_bo_t *root = bo->parent;
        if (root != NULL && root->ref_count > 1u) {
            root->ref_count -= 1u;
        }
        saved_idx = bo->slot_index;
        litexnn_drv_memzero(bo, sizeof(*bo));
        bo->slot_index = saved_idx;
        litexnn_dev_unlock(dev);
        return LITEXNN_OK;
    }

    if (bo->ref_count > 1u) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_BUSY;
    }

    if (bo->space_id != (uint8_t)LITEXNN_SPACE_ONCHIP) {
        dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
    }

    saved_idx = bo->slot_index;
    litexnn_drv_memzero(bo, sizeof(*bo));
    bo->slot_index = saved_idx;
    litexnn_dev_unlock(dev);
    return LITEXNN_OK;
}

int litexnn_bo_sync(litexnn_device_t *dev, litexnn_bo_t *bo, uint32_t dir)
{
    if (dev == NULL || bo == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    return litexnn_bo_sync_range(dev, bo, 0ULL, bo->size_bytes, dir);
}

int litexnn_bo_sync_range(
    litexnn_device_t *dev,
    litexnn_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir)
{
    litexnn_dev_addr_t sync_dev_addr;
    void *sync_host_ptr = NULL;
    int rc;

    if (dev == NULL || bo == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (dir == 0u || (dir & ~(LITEXNN_SYNC_TO_DEV | LITEXNN_SYNC_FROM_DEV)) != 0u) {
        return LITEXNN_ERR_INVALID_ARG;
    }

    litexnn_dev_lock(dev);
    if (bo->in_use == 0u || bo->space_id == (uint8_t)LITEXNN_SPACE_ONCHIP) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }
    if (offset_bytes > bo->size_bytes || size_bytes > (bo->size_bytes - offset_bytes)) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_BOUNDS;
    }
    if (size_bytes == 0ULL) {
        litexnn_dev_unlock(dev);
        return LITEXNN_OK;
    }
    if (bo->host_ptr != NULL) {
        if (sizeof(size_t) < 8u &&
            (offset_bytes > (uint64_t)(~(size_t)0u) || size_bytes > (uint64_t)(~(size_t)0u))) {
            litexnn_dev_unlock(dev);
            return LITEXNN_ERR_BOUNDS;
        }
        sync_host_ptr = (void *)((uint8_t *)bo->host_ptr + (size_t)offset_bytes);
    }

    sync_dev_addr = bo->dev_addr + offset_bytes;
    rc = dev->ops->mem_sync64(dev->bctx, sync_dev_addr, sync_host_ptr, size_bytes, dir);
    litexnn_dev_unlock(dev);
    return rc;
}

/* On-Chip Block RAM Scratchpad (`AddrSpaceID = 7`) Bump Allocator ------------------------------ */

int litexnn_onchip_alloc(
    litexnn_device_t *dev,
    uint32_t          core_id,
    uint64_t          size_bytes,
    litexnn_bo_t    **bo_out)
{
    int rc;
    if (dev == NULL || bo_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    *bo_out = NULL;

    litexnn_dev_lock(dev);
    rc = onchip_alloc_locked(dev, core_id, size_bytes, (uint64_t)LITEXNN_ALIGN_BYTES, bo_out);
    litexnn_dev_unlock(dev);
    return rc;
}

int litexnn_onchip_reset(litexnn_device_t *dev, uint32_t core_id)
{
    uint32_t i;
    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_dev_lock(dev);
    if (core_id >= dev->num_cores) {
        litexnn_dev_unlock(dev);
        return LITEXNN_ERR_INVALID_ARG;
    }

    dev->cores[core_id].onchip_bump_off = 0ULL;
    for (i = 0u; i < dev->bo_slot_cap; ++i) {
        litexnn_bo_t *bo = &dev->bo_slots[i];
        if (bo->in_use != 0u &&
            bo->space_id == (uint8_t)LITEXNN_SPACE_ONCHIP &&
            bo->owner_core == core_id) {
            uint16_t saved_idx = bo->slot_index;
            litexnn_drv_memzero(bo, sizeof(*bo));
            bo->slot_index = saved_idx;
        }
    }
    litexnn_dev_unlock(dev);
    return LITEXNN_OK;
}

uint64_t litexnn_onchip_avail_bytes(const litexnn_device_t *dev, uint32_t core_id)
{
    uint64_t aligned_off;
    uint64_t cap;
    if (dev == NULL || core_id >= dev->num_cores) {
        return 0ULL;
    }
    aligned_off = LITEXNN_PAD64(dev->cores[core_id].onchip_bump_off);
    cap         = dev->cores[core_id].caps.onchip_bytes;
    return (aligned_off < cap) ? (cap - aligned_off) : 0ULL;
}
