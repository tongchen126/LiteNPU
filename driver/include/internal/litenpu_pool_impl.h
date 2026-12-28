/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pool module implementation included once by `driver/common/litenpu_pool.c`
 * in user-space/library builds, and inline by `litenpu_bo.c` only for the
 * minimal kernel shared-subset build (which does not compile `litenpu_pool.c`
 * and always supplies platform hooks instead of static fallback backing).
 */

#ifndef LITENPU_DRV_POOL_IMPL_H
#define LITENPU_DRV_POOL_IMPL_H

#include "litenpu_internal.h"

/* Built-In Explicit Default Pool Backing Storage (Owned by This Module Only) ------------------- */

#if !LITENPU_CFG_KERNEL_BUILD
static struct litenpu_device litenpu_pool_default_devices[LITENPU_DEFAULT_MAX_DEVICES];
static litenpu_bo_t litenpu_pool_default_bo_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFAULT_BO_SLOTS];
static litenpu_sched_job_slot_t litenpu_pool_default_job_pools[LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFAULT_JOB_SLOTS];
#if (LITENPU_DEFERRED_DESC_CAP > 0u)
static litenpu_hw_tile_desc_t litenpu_pool_default_def_pools
    [LITENPU_DEFAULT_MAX_DEVICES][LITENPU_DEFERRED_DESC_CAP];
#endif

#define LITENPU_POOL_WORDS(bytes) ((((size_t)(bytes)) + 7u) / 8u)

static uint64_t litenpu_pool_default_contexts
    [LITENPU_CONTEXT_STATIC_CONTEXTS]
    [LITENPU_POOL_WORDS(LITENPU_POOL_CONTEXT_SLOT_BYTES)];
static uint64_t litenpu_pool_default_sessions
    [LITENPU_SESSION_STATIC_SESSIONS]
    [LITENPU_POOL_WORDS(LITENPU_POOL_SESSION_SLOT_BYTES)];
static uint64_t litenpu_pool_default_models
    [LITENPU_SESSION_STATIC_MODELS]
    [LITENPU_POOL_WORDS(LITENPU_POOL_MODEL_SLOT_BYTES)];
static uint64_t litenpu_pool_default_model_plan_caches
    [LITENPU_SESSION_STATIC_MODELS]
    [LITENPU_POOL_WORDS(LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES)];
static uint64_t litenpu_pool_default_model_templates
    [LITENPU_SESSION_STATIC_MODELS]
    [LITENPU_POOL_WORDS(LITENPU_MODEL_TEMPLATE_SLOT_BYTES)];
static uint64_t litenpu_pool_default_delegates
    [LITENPU_SESSION_STATIC_DELEGATES]
    [LITENPU_POOL_WORDS(LITENPU_POOL_DELEGATE_SLOT_BYTES)];
static uint64_t litenpu_pool_default_runners
    [LITENPU_RUNNER_STATIC_MAX_SLOTS]
    [LITENPU_POOL_WORDS(LITENPU_POOL_RUNNER_SLOT_BYTES)];
static litenpu_hw_tile_desc_t litenpu_pool_default_runner_descs
    [LITENPU_RUNNER_STATIC_MAX_SLOTS][LITENPU_RUNNER_STATIC_DESC_CAP];
static litenpu_hw_tile_desc_t litenpu_pool_default_runner_stream_descs
    [LITENPU_RUNNER_STATIC_MAX_SLOTS][LITENPU_RUNNER_STATIC_STREAM_CAP];
static uint64_t litenpu_pool_default_runner_scratch
    [LITENPU_RUNNER_STATIC_MAX_SLOTS]
    [LITENPU_POOL_WORDS(LITENPU_RUNNER_STATIC_SCRATCH_BYTES)];
#endif /* !LITENPU_CFG_KERNEL_BUILD */

static litenpu_pool_t litenpu_pool_default_state = {
    NULL,
    NULL,
    0u,
    0u,
    {
#if !LITENPU_CFG_KERNEL_BUILD
        { (uint8_t *)litenpu_pool_default_devices,
          sizeof(struct litenpu_device),
          (uint32_t)LITENPU_DEFAULT_MAX_DEVICES, 0u },
        { (uint8_t *)litenpu_pool_default_bo_pools,
          (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t),
          (uint32_t)LITENPU_DEFAULT_MAX_DEVICES, 0u },
        { (uint8_t *)litenpu_pool_default_job_pools,
          (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t),
          (uint32_t)LITENPU_DEFAULT_MAX_DEVICES, 0u },
#if (LITENPU_DEFERRED_DESC_CAP > 0u)
        { (uint8_t *)litenpu_pool_default_def_pools,
          (size_t)LITENPU_DEFERRED_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
          (uint32_t)LITENPU_DEFAULT_MAX_DEVICES, 0u },
#else
        { NULL, 0u, 0u, 0u },
#endif
        { (uint8_t *)litenpu_pool_default_contexts,
          (size_t)LITENPU_POOL_CONTEXT_SLOT_BYTES,
          (uint32_t)LITENPU_CONTEXT_STATIC_CONTEXTS, 0u },
        { (uint8_t *)litenpu_pool_default_sessions,
          (size_t)LITENPU_POOL_SESSION_SLOT_BYTES,
          (uint32_t)LITENPU_SESSION_STATIC_SESSIONS, 0u },
        { (uint8_t *)litenpu_pool_default_models,
          (size_t)LITENPU_POOL_MODEL_SLOT_BYTES,
          (uint32_t)LITENPU_SESSION_STATIC_MODELS, 0u },
        { (uint8_t *)litenpu_pool_default_delegates,
          (size_t)LITENPU_POOL_DELEGATE_SLOT_BYTES,
          (uint32_t)LITENPU_SESSION_STATIC_DELEGATES, 0u },
        { (uint8_t *)litenpu_pool_default_runners,
          (size_t)LITENPU_POOL_RUNNER_SLOT_BYTES,
          (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS, 0u },
        { (uint8_t *)litenpu_pool_default_runner_descs,
          (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
          (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS, 0u },
        { (uint8_t *)litenpu_pool_default_runner_stream_descs,
          (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t),
          (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS, 0u },
        { (uint8_t *)litenpu_pool_default_runner_scratch,
          (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
          (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS, 0u },
        { (uint8_t *)litenpu_pool_default_model_plan_caches,
          (size_t)LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES,
          (uint32_t)LITENPU_SESSION_STATIC_MODELS, 0u },
        { (uint8_t *)litenpu_pool_default_model_templates,
          (size_t)LITENPU_MODEL_TEMPLATE_SLOT_BYTES,
          (uint32_t)LITENPU_SESSION_STATIC_MODELS, 0u },
#else
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
        { NULL, 0u, 0u, 0u },
#endif
    },
    { { 0u }, }
};

/* Aggregate built-in static backing budget (bare-metal profile only). */
#if !LITENPU_CFG_KERNEL_BUILD && LITENPU_CFG_PROFILE_BAREMETAL
#define LITENPU_POOL_DEFAULT_BACKING_BYTES ( \
    sizeof(litenpu_pool_default_devices) + \
    sizeof(litenpu_pool_default_bo_pools) + \
    sizeof(litenpu_pool_default_job_pools) + \
    sizeof(litenpu_pool_default_contexts) + \
    sizeof(litenpu_pool_default_sessions) + \
    sizeof(litenpu_pool_default_models) + \
    sizeof(litenpu_pool_default_model_plan_caches) + \
    sizeof(litenpu_pool_default_model_templates) + \
    sizeof(litenpu_pool_default_delegates) + \
    sizeof(litenpu_pool_default_runners) + \
    sizeof(litenpu_pool_default_runner_descs) + \
    sizeof(litenpu_pool_default_runner_stream_descs) + \
    sizeof(litenpu_pool_default_runner_scratch) )
LITENPU_STATIC_ASSERT(
    LITENPU_POOL_DEFAULT_BACKING_BYTES + sizeof(litenpu_pool_default_state) <=
        (size_t)LITENPU_POOL_STATIC_BUDGET_BYTES,
    baremetal_pool_static_backing_budget);
#endif

void litenpu_pool_policy_init(litenpu_pool_policy_t *policy)
{
    uint32_t i;
    if (policy == NULL) {
        return;
    }
    litenpu_drv_memzero(policy, sizeof(*policy));
    for (i = 0u; i < (uint32_t)LITENPU_POOL_KIND_COUNT; ++i) {
        policy->regions[i].reserved = 0u;
    }
}

int litenpu_pool_init(litenpu_pool_t *pool, const litenpu_pool_policy_t *policy)
{
    uint32_t i;
    uint32_t cap;

    if (pool == NULL || policy == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < (uint32_t)LITENPU_POOL_KIND_COUNT; ++i) {
        const litenpu_pool_region_cfg_t *src = &policy->regions[i];
        cap = src->capacity;
        if (cap > LITENPU_POOL_MAX_SLOTS) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (cap != 0u) {
            if (src->storage == NULL || src->slot_bytes == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (src->slot_bytes > (((size_t)(~(size_t)0u)) / (size_t)cap)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }
    if (policy->ops != NULL &&
        (policy->ops->claim == NULL || policy->ops->release == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(pool, sizeof(*pool));
    pool->ops = policy->ops;
    pool->user_ctx = policy->user_ctx;
    litenpu_drv_spin_init(&pool->spin);
    for (i = 0u; i < (uint32_t)LITENPU_POOL_KIND_COUNT; ++i) {
        const litenpu_pool_region_cfg_t *src = &policy->regions[i];
        litenpu_pool_region_t *dst = &pool->regions[i];
        dst->storage    = (src->capacity != 0u) ? (uint8_t *)src->storage : NULL;
        dst->slot_bytes = (src->capacity != 0u) ? src->slot_bytes : 0u;
        dst->capacity   = src->capacity;
        dst->reserved   = 0u;
    }
    return LITENPU_OK;
}

litenpu_pool_t *litenpu_pool_default(void)
{
    return &litenpu_pool_default_state;
}

int litenpu_pool_claim(
    litenpu_pool_t       *pool,
    litenpu_pool_kind_t   kind,
    size_t                required_slot_bytes,
    void                **slot_ptr_out,
    int32_t              *slot_index_out)
{
    litenpu_pool_region_t *region;
    uint32_t i;

    if (slot_ptr_out != NULL) {
        *slot_ptr_out = NULL;
    }
    if (slot_index_out != NULL) {
        *slot_index_out = -1;
    }
    if (pool == NULL || slot_ptr_out == NULL || slot_index_out == NULL ||
        required_slot_bytes == 0u ||
        (uint32_t)kind >= (uint32_t)LITENPU_POOL_KIND_COUNT) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (pool->ops != NULL && pool->ops->claim != NULL) {
        return pool->ops->claim(pool->user_ctx, kind, required_slot_bytes,
                                slot_ptr_out, slot_index_out);
    }

    litenpu_drv_spin_lock(&pool->spin);
    region = &pool->regions[kind];
    if (region->storage == NULL || region->capacity == 0u ||
        required_slot_bytes > region->slot_bytes) {
        litenpu_drv_spin_unlock(&pool->spin);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    for (i = 0u; i < region->capacity && i < LITENPU_POOL_MAX_SLOTS; ++i) {
        if (pool->used[kind][i] == 0u) {
            pool->used[kind][i] = 1u;
            *slot_ptr_out = (void *)(region->storage + ((size_t)i * region->slot_bytes));
            *slot_index_out = (int32_t)i;
            litenpu_drv_spin_unlock(&pool->spin);
            return LITENPU_OK;
        }
    }
    litenpu_drv_spin_unlock(&pool->spin);
    return LITENPU_ERR_POOL_EXHAUSTED;
}

void litenpu_pool_release(
    litenpu_pool_t       *pool,
    litenpu_pool_kind_t   kind,
    int32_t               slot_index)
{
    litenpu_pool_region_t *region;

    if (pool == NULL || slot_index < 0 ||
        (uint32_t)kind >= (uint32_t)LITENPU_POOL_KIND_COUNT) {
        return;
    }
    if (pool->ops != NULL && pool->ops->release != NULL) {
        pool->ops->release(pool->user_ctx, kind, slot_index);
        return;
    }
    litenpu_drv_spin_lock(&pool->spin);
    region = &pool->regions[kind];
    if ((uint32_t)slot_index < region->capacity &&
        (uint32_t)slot_index < LITENPU_POOL_MAX_SLOTS) {
        pool->used[kind][(uint32_t)slot_index] = 0u;
    }
    litenpu_drv_spin_unlock(&pool->spin);
}

int litenpu_pool_usage(
    litenpu_pool_t       *pool,
    litenpu_pool_kind_t   kind,
    uint32_t             *capacity_out,
    uint32_t             *used_out)
{
    litenpu_pool_region_t *region;
    uint32_t i;
    uint32_t used = 0u;

    if (capacity_out != NULL) {
        *capacity_out = 0u;
    }
    if (used_out != NULL) {
        *used_out = 0u;
    }
    if (pool == NULL || capacity_out == NULL || used_out == NULL ||
        (uint32_t)kind >= (uint32_t)LITENPU_POOL_KIND_COUNT) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (pool->ops != NULL && pool->ops->claim != NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    litenpu_drv_spin_lock(&pool->spin);
    region = &pool->regions[kind];
    for (i = 0u; i < region->capacity && i < LITENPU_POOL_MAX_SLOTS; ++i) {
        if (pool->used[kind][i] != 0u) {
            ++used;
        }
    }
    *capacity_out = region->capacity;
    *used_out = used;
    litenpu_drv_spin_unlock(&pool->spin);
    return LITENPU_OK;
}

/*
 * Single strong definition of the process/module-wide backend memory-extension
 * registry (`litenpu_backend_mem_ext_*`, ADR-0016 §2). Compiled once into
 * `litenpu_pool.o` for all non-kernel Linux and bare-metal links (keeping
 * `litenpu_bo.o` free of mutable globals) and once into `litenpu_bo.o` for the
 * kernel shared-subset build (`LITENPU_CFG_KERNEL_BUILD != 0`), overriding the
 * weak fallback in `driver/backends/linux_backends_init.c`.
 *
 * Written as explicit function definitions (mirroring
 * `LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()`) so static call-chain ownership
 * audits resolve `litenpu_backend_mem_ext_lookup()` without macro expansion.
 */
#if LITENPU_BACKEND_MEM_EXT_USE_SECTION
static const litenpu_backend_mem_ext_registration_t
    g_litenpu_backend_mem_ext_sentinel
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_MEM_EXT_SECTION) = { NULL, NULL };
extern const litenpu_backend_mem_ext_registration_t
    __start_litenpu_reg_backend_mem_ext[];
extern const litenpu_backend_mem_ext_registration_t
    __stop_litenpu_reg_backend_mem_ext[];
#endif

static litenpu_backend_mem_ext_table_t g_litenpu_backend_mem_ext_explicit_table;

int litenpu_backend_mem_ext_register_explicit(
    const litenpu_backend_ops_t         *ops,
    const litenpu_backend_mem_ext_ops_t *ext)
{
    return litenpu_backend_mem_ext_table_register(
        &g_litenpu_backend_mem_ext_explicit_table, ops, ext);
}

int litenpu_backend_mem_ext_unregister_explicit(
    const litenpu_backend_ops_t *ops)
{
    return litenpu_backend_mem_ext_table_unregister(
        &g_litenpu_backend_mem_ext_explicit_table, ops);
}

const litenpu_backend_mem_ext_ops_t *litenpu_backend_mem_ext_lookup(
    const litenpu_backend_ops_t *ops)
{
    const litenpu_backend_mem_ext_ops_t *found = NULL;

    if (ops == NULL) {
        return NULL;
    }
    if (litenpu_backend_mem_ext_table_find(
            &g_litenpu_backend_mem_ext_explicit_table, ops, &found)) {
        return found;
    }
#if LITENPU_BACKEND_MEM_EXT_USE_SECTION
    {
        const litenpu_backend_mem_ext_registration_t *entry;
        for (entry = __start_litenpu_reg_backend_mem_ext;
             entry < __stop_litenpu_reg_backend_mem_ext;
             ++entry) {
            if (entry->ops == ops) {
                return litenpu_backend_mem_ext_validate(entry->ext);
            }
        }
    }
#endif
    return NULL;
}

#endif /* LITENPU_DRV_POOL_IMPL_H */
