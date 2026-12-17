/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Explicit runtime metadata/object pool and allocator policy contract used by
 * `driver/common` freestanding modules. Business modules never own fallback
 * bitmap/spin/backing globals; they claim and release typed slots through an
 * explicit `litenpu_pool_t` bound to the device (default policy or caller
 * supplied policy/hooks).
 */

#ifndef LITENPU_DRV_POOL_H
#define LITENPU_DRV_POOL_H

#include "litenpu_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pool Block Kinds & Bounded Slot Table Limits ------------------------------------------------ */

typedef enum {
    LITENPU_POOL_DEVICE = 0,         /* `struct litenpu_device` fallback storage */
    LITENPU_POOL_BO_POOLS,           /* Per-device BO metadata slot arrays */
    LITENPU_POOL_JOB_POOLS,          /* Per-device scheduler job-slot arrays */
    LITENPU_POOL_DEFERRED_DESCS,     /* Per-device deferred descriptor arrays */
    LITENPU_POOL_CONTEXT,            /* `struct litenpu_context` objects */
    LITENPU_POOL_SESSION,            /* `struct litenpu_session` objects */
    LITENPU_POOL_MODEL,              /* `struct litenpu_model` objects */
    LITENPU_POOL_DELEGATE,           /* `struct litenpu_delegate` objects */
    LITENPU_POOL_RUNNER,             /* `struct litenpu_runner` objects */
    LITENPU_POOL_RUNNER_DESCS,       /* Per-runner baked descriptor blocks */
    LITENPU_POOL_RUNNER_STREAM_DESCS,/* Per-runner stream descriptor blocks */
    LITENPU_POOL_RUNNER_SCRATCH,     /* Per-runner static arena/scratch blocks */
    LITENPU_POOL_MODEL_PLAN_CACHE,   /* Per-model decoded immutable plan cache blocks */
    LITENPU_POOL_KIND_COUNT
} litenpu_pool_kind_t;

#define LITENPU_POOL_MAX_SLOTS 128u

/* Default raw-slot byte spans for opaque module-private objects (overridable). */
#ifndef LITENPU_POOL_CONTEXT_SLOT_BYTES
#define LITENPU_POOL_CONTEXT_SLOT_BYTES        5184u
#endif
#ifndef LITENPU_POOL_SESSION_SLOT_BYTES
#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#define LITENPU_POOL_SESSION_SLOT_BYTES        17856u
#else
#define LITENPU_POOL_SESSION_SLOT_BYTES        32832u
#endif
#endif
#ifndef LITENPU_POOL_MODEL_SLOT_BYTES
#define LITENPU_POOL_MODEL_SLOT_BYTES          3776u
#endif
#ifndef LITENPU_POOL_DELEGATE_SLOT_BYTES
#define LITENPU_POOL_DELEGATE_SLOT_BYTES       64u
#endif
#ifndef LITENPU_POOL_RUNNER_SLOT_BYTES
#define LITENPU_POOL_RUNNER_SLOT_BYTES         13568u
#endif
#ifndef LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES
#define LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES 16384u
#endif
#ifndef LITENPU_POOL_RUNNER_SCRATCH_SLOT_BYTES
#define LITENPU_POOL_RUNNER_SCRATCH_SLOT_BYTES  16384u
#endif

/* Explicit Caller-Configurable Pool Policy/Allocator Interface --------------------------------- */

typedef struct {
    void    *storage;      /* 64-bit aligned backing storage for `capacity` slots */
    size_t   slot_bytes;   /* Stride between slots (`>=` module required size) */
    uint32_t capacity;     /* Number of slots (`<= LITENPU_POOL_MAX_SLOTS`) */
    uint32_t reserved;
} litenpu_pool_region_cfg_t;

typedef struct litenpu_pool_ops {
    int  (*claim)(
        void                 *user_ctx,
        litenpu_pool_kind_t   kind,
        size_t                slot_bytes,
        void                **slot_ptr_out,
        int32_t              *slot_index_out);
    void (*release)(
        void                 *user_ctx,
        litenpu_pool_kind_t   kind,
        int32_t               slot_index);
} litenpu_pool_ops_t;

typedef struct {
    const litenpu_pool_ops_t *ops;      /* Optional custom allocator callbacks */
    void                     *user_ctx; /* Opaque callback context */
    litenpu_pool_region_cfg_t regions[LITENPU_POOL_KIND_COUNT];
} litenpu_pool_policy_t;

typedef struct {
    uint8_t *storage;
    size_t   slot_bytes;
    uint32_t capacity;
    uint32_t reserved;
} litenpu_pool_region_t;

typedef struct litenpu_pool {
    const litenpu_pool_ops_t *ops;
    void                     *user_ctx;
    uint32_t                  spin;
    uint32_t                  reserved;
    litenpu_pool_region_t     regions[LITENPU_POOL_KIND_COUNT];
    uint8_t                   used[LITENPU_POOL_KIND_COUNT][LITENPU_POOL_MAX_SLOTS];
} litenpu_pool_t;

/* Explicit Pool API ---------------------------------------------------------------------------- */

void litenpu_pool_policy_init(litenpu_pool_policy_t *policy);
int  litenpu_pool_init(litenpu_pool_t *pool, const litenpu_pool_policy_t *policy);
litenpu_pool_t *litenpu_pool_default(void);
int  litenpu_pool_claim(
    litenpu_pool_t       *pool,
    litenpu_pool_kind_t   kind,
    size_t                required_slot_bytes,
    void                **slot_ptr_out,
    int32_t              *slot_index_out);
void litenpu_pool_release(
    litenpu_pool_t       *pool,
    litenpu_pool_kind_t   kind,
    int32_t               slot_index);
int  litenpu_pool_usage(
    litenpu_pool_t       *pool,
    litenpu_pool_kind_t   kind,
    uint32_t             *capacity_out,
    uint32_t             *used_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_POOL_H */
