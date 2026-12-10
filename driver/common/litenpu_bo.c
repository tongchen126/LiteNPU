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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu_internal.h"

/* Built-In Zero-Malloc Static Fallback Pools --------------------------------------------------- */

static uint32_t                 g_pool_spin = 0u;
static struct litenpu_device    g_static_devices[LITENPU_DEFAULT_MAX_DEVICES];
static uint8_t                  g_static_dev_used[LITENPU_DEFAULT_MAX_DEVICES];

static litenpu_bo_t             g_static_bo_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFAULT_BO_SLOTS];
static uint8_t                  g_static_bo_pool_used[LITENPU_DEFAULT_MAX_DEVICES];

static litenpu_sched_job_slot_t g_static_job_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFAULT_JOB_SLOTS];
static uint8_t                  g_static_job_pool_used[LITENPU_DEFAULT_MAX_DEVICES];

static litenpu_hw_tile_desc_t   g_static_def_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFERRED_DESC_CAP];
static uint8_t                  g_static_def_pool_used[LITENPU_DEFAULT_MAX_DEVICES];

/* Pluggable URI Backend Registry & Optional Weak Built-In Backend Hooks ------------------------ */

typedef struct {
    char                        scheme[16];
    const litenpu_backend_ops_t *ops;
} litenpu_backend_reg_entry_t;

static litenpu_backend_reg_entry_t g_backend_registry[LITENPU_MAX_BACKEND_SCHEMES];

#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_mock_ops(void);
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_baremetal_ops(void);
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_linux_uio_ops(void);
__attribute__((weak)) const litenpu_backend_ops_t *litenpu_backend_pcie_ops(void);
#endif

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
    if ((litenpu_drv_scheme_eq(uri, slen, "baremetal") ||
         litenpu_drv_scheme_eq(uri, slen, "soc") ||
         litenpu_drv_scheme_eq(uri, slen, "litex")) &&
        litenpu_backend_baremetal_ops != NULL) {
        return litenpu_backend_baremetal_ops();
    }
    if ((litenpu_drv_scheme_eq(uri, slen, "uio") ||
         litenpu_drv_scheme_eq(uri, slen, "linux_uio") ||
         litenpu_drv_scheme_eq(uri, slen, "devmem")) &&
        litenpu_backend_linux_uio_ops != NULL) {
        return litenpu_backend_linux_uio_ops();
    }
    if ((litenpu_drv_scheme_eq(uri, slen, "pcie") ||
         litenpu_drv_scheme_eq(uri, slen, "pcie_linux")) &&
        litenpu_backend_pcie_ops != NULL) {
        return litenpu_backend_pcie_ops();
    }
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
    int32_t dev_slot = dev->static_dev_slot;
    release_static_slot(g_static_bo_pool_used,  dev->static_bo_pool_slot,  LITENPU_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_job_pool_used, dev->static_job_pool_slot, LITENPU_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_def_pool_used, dev->static_def_pool_slot, LITENPU_DEFAULT_MAX_DEVICES);
    release_static_slot(g_static_dev_used,      dev_slot,                  LITENPU_DEFAULT_MAX_DEVICES);
}

/* Device Configuration & Lifecycle Implementation ---------------------------------------------- */

void litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->cmdq_ring_order      = (uint8_t)LITENPU_CMDQ_DEFAULT_RING_ORDER;
    cfg->enable_irqs          = false;
    cfg->override_dma_timeout = false;
    cfg->dma_timeout_cycles   = LITENPU_DMA_TIMEOUT_DEFAULT;
    cfg->default_timeout_ms   = LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
}

static bool backend_ops_valid(const litenpu_backend_ops_t *ops)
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

    if (!backend_ops_valid(ops)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_device_cfg_init_default(&eff_cfg);
    }

    num_cores = ops->get_num_cores(bctx);
    if (num_cores == 0u || num_cores > LITENPU_MAX_CORES) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* 1. Claim `litenpu_device_t` storage from caller pool or built-in static table. */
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
    } else {
        dev_slot = claim_static_slot(g_static_dev_used, LITENPU_DEFAULT_MAX_DEVICES);
        if (dev_slot < 0) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        dev = &g_static_devices[(uint32_t)dev_slot];
    }

    litenpu_drv_memzero(dev, sizeof(*dev));
    dev->static_dev_slot      = dev_slot;
    dev->static_bo_pool_slot  = -1;
    dev->static_job_pool_slot = -1;
    dev->static_def_pool_slot = -1;

    /* 2. Claim BO metadata pool. */
    if (eff_cfg.pools.bo_slots != NULL) {
        if (eff_cfg.pools.bo_slot_cap == 0u) {
            release_device_pools(dev);
            return LITENPU_ERR_INVALID_ARG;
        }
        dev->bo_slots    = eff_cfg.pools.bo_slots;
        dev->bo_slot_cap = eff_cfg.pools.bo_slot_cap;
    } else {
        int32_t bo_pool = claim_static_slot(g_static_bo_pool_used, LITENPU_DEFAULT_MAX_DEVICES);
        if (bo_pool < 0) {
            release_device_pools(dev);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        dev->static_bo_pool_slot = bo_pool;
        dev->bo_slots            = g_static_bo_pools[(uint32_t)bo_pool];
        dev->bo_slot_cap         = LITENPU_DEFAULT_BO_SLOTS;
    }
    litenpu_drv_memzero(dev->bo_slots, (size_t)dev->bo_slot_cap * sizeof(litenpu_bo_t));
    for (i = 0u; i < dev->bo_slot_cap; ++i) {
        dev->bo_slots[i].slot_index = (uint16_t)i;
    }

    /* 3. Claim scheduler job/fence tracking pool. */
    if (eff_cfg.pools.job_slots != NULL) {
        if (eff_cfg.pools.job_slot_cap == 0u) {
            release_device_pools(dev);
            return LITENPU_ERR_INVALID_ARG;
        }
        dev->job_slots    = eff_cfg.pools.job_slots;
        dev->job_slot_cap = eff_cfg.pools.job_slot_cap;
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

    /* 4. Optional deferred software priority staging pool (gracefully 0 if all static slots busy). */
    {
        int32_t def_pool = claim_static_slot(g_static_def_pool_used, LITENPU_DEFAULT_MAX_DEVICES);
        if (def_pool >= 0) {
            dev->static_def_pool_slot = def_pool;
            dev->deferred_descs       = g_static_def_pools[(uint32_t)def_pool];
            dev->deferred_desc_cap    = LITENPU_DEFERRED_DESC_CAP;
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
        : LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    dev->requested_ring_order = (eff_cfg.cmdq_ring_order != 0u)
        ? eff_cfg.cmdq_ring_order
        : (uint8_t)LITENPU_CMDQ_DEFAULT_RING_ORDER;
    dev->num_cores            = num_cores;
    dev->next_job_id          = 1ULL;

    LITENPU_LOCK_INIT(&dev->lock);
    litenpu_drv_spin_init(&dev->spin);

    /* 5. Discover per-core capabilities & verify ABI version (`3`). */
    for (i = 0u; i < num_cores; ++i) {
        rc = ops->get_core_topology(bctx, i, &dev->cores[i].caps);
        if (rc != LITENPU_OK) {
            LITENPU_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return rc;
        }
        dev->cores[i].caps.core_id = i;
        if (dev->cores[i].caps.abi_version != (uint8_t)LITENPU_ABI_VERSION) {
            LITENPU_LOCK_DESTROY(&dev->lock);
            release_device_pools(dev);
            return LITENPU_ERR_BAD_ABI;
        }
        if (dev->cores[i].caps.phys_addr_bits == 0u) {
            dev->cores[i].caps.phys_addr_bits = (uint8_t)LITENPU_PHYS_ADDR_BITS;
        }
        if (dev->cores[i].caps.max_ring_order == 0u) {
            dev->cores[i].caps.max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
        }
    }

    /* 6. Initialize per-core `CommandRing v2` buffers, CSRs, and scheduler state. */
    rc = litenpu_sched_init_device(dev, &eff_cfg);
    if (rc != LITENPU_OK) {
        litenpu_sched_shutdown_device(dev);
        LITENPU_LOCK_DESTROY(&dev->lock);
        release_device_pools(dev);
        return rc;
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
    litenpu_sched_shutdown_device(dev);

    /* Release any remaining user-allocated root non-ONCHIP BOs to prevent backend leaks. */
    if (dev->bo_slots != NULL && dev->ops != NULL && dev->ops->mem_free64 != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u && bo->is_subview == 0u &&
                bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
                dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
            }
            bo->in_use = 0u;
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

/* 64-Bit Buffer Object (`litenpu_bo_t`) Allocation, Subview & Sync APIs ------------------------ */

static litenpu_bo_t *alloc_bo_slot_locked(litenpu_device_t *dev)
{
    uint32_t i;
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

int litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo)
{
    uint16_t saved_idx;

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

    if (bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP) {
        dev->ops->mem_free64(dev->bctx, bo->dev_addr, bo->host_ptr, bo->alloc_bytes);
    }

    saved_idx = bo->slot_index;
    litenpu_drv_memzero(bo, sizeof(*bo));
    bo->slot_index = saved_idx;
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)
{
    if (dev == NULL || bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_bo_sync_range(dev, bo, 0ULL, bo->size_bytes, dir);
}

int litenpu_bo_sync_range(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir)
{
    litenpu_dev_addr_t sync_dev_addr;
    void *sync_host_ptr = NULL;
    int rc;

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
    if (offset_bytes > bo->size_bytes || size_bytes > (bo->size_bytes - offset_bytes)) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_BOUNDS;
    }
    if (size_bytes == 0ULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_OK;
    }
    if (bo->host_ptr != NULL) {
        if (sizeof(size_t) < 8u &&
            (offset_bytes > (uint64_t)(~(size_t)0u) || size_bytes > (uint64_t)(~(size_t)0u))) {
            litenpu_dev_unlock(dev);
            return LITENPU_ERR_BOUNDS;
        }
        sync_host_ptr = (void *)((uint8_t *)bo->host_ptr + (size_t)offset_bytes);
    }

    sync_dev_addr = bo->dev_addr + offset_bytes;
    rc = dev->ops->mem_sync64(dev->bctx, sync_dev_addr, sync_host_ptr, size_bytes, dir);
    litenpu_dev_unlock(dev);
    return rc;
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
    litenpu_dev_unlock(dev);
    return LITENPU_OK;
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
