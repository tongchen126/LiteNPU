/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Compile-time gated internal profiling hooks and stable counter schema.
 *
 * Contract:
 *   - `LITENPU_PROFILE_ENABLED` defaults to `0`. In that configuration all hooks
 *     (`LITENPU_PROFILE_MARK/COUNTER/ADD`) expand to no-ops that do not evaluate
 *     their arguments and emit no code or data (zero overhead / zero ABI impact).
 *   - Hosted profiling builds may compile one or more TUs with
 *     `-DLITENPU_PROFILE_ENABLED=1`. Hooks then update a caller-owned
 *     `litenpu_profile_counters_t` instance; counters are never stored globally.
 *   - Counter/phase indices and `litenpu_profile_counters_t` layout are a stable
 *     schema (`LITENPU_PROFILE_SCHEMA_VERSION`) shared with diagnostics/tests.
 */

#ifndef LITENPU_DRV_PROFILE_H
#define LITENPU_DRV_PROFILE_H

#include "litenpu_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_PROFILE_ENABLED
#define LITENPU_PROFILE_ENABLED 0
#endif

#ifndef LITENPU_PROFILE_SCHEMA_VERSION
#define LITENPU_PROFILE_SCHEMA_VERSION 1u
#endif

#define LITENPU_PROFILE_PHASE_COUNT   12u
#define LITENPU_PROFILE_COUNTER_COUNT 16u

/* Phase marks: monotonic event counts at coarse runtime stage boundaries. */
typedef enum {
    LITENPU_PROFILE_PHASE_DEVICE_OPEN   = 0,
    LITENPU_PROFILE_PHASE_MODEL_LOAD    = 1,
    LITENPU_PROFILE_PHASE_SESSION_CREATE = 2,
    LITENPU_PROFILE_PHASE_SESSION_RUN   = 3,
    LITENPU_PROFILE_PHASE_DESC_BAKE     = 4,
    LITENPU_PROFILE_PHASE_DESC_STREAM   = 5,
    LITENPU_PROFILE_PHASE_SCHED_SUBMIT  = 6,
    LITENPU_PROFILE_PHASE_SCHED_WAIT    = 7,
    LITENPU_PROFILE_PHASE_SYNC          = 8,
    LITENPU_PROFILE_PHASE_CPU_FALLBACK  = 9,
    LITENPU_PROFILE_PHASE_BATCH         = 10,
    LITENPU_PROFILE_PHASE_TEARDOWN      = 11
} litenpu_profile_phase_t;

/* Counter slots: cumulative work/event counts; overflow wraps modulo 2^64. */
typedef enum {
    LITENPU_PROFILE_COUNTER_DESCS_BAKED       = 0,
    LITENPU_PROFILE_COUNTER_DESCS_STREAMED    = 1,
    LITENPU_PROFILE_COUNTER_DESCS_SUBMITTED   = 2,
    LITENPU_PROFILE_COUNTER_BO_ALLOCS         = 3,
    LITENPU_PROFILE_COUNTER_BO_FREES          = 4,
    LITENPU_PROFILE_COUNTER_SYNC_BYTES        = 5,
    LITENPU_PROFILE_COUNTER_CPU_FALLBACK_LAYERS = 6,
    LITENPU_PROFILE_COUNTER_HW_LAYERS         = 7,
    LITENPU_PROFILE_COUNTER_ASYNC_SUBMITS     = 8,
    LITENPU_PROFILE_COUNTER_ASYNC_WAITS       = 9,
    LITENPU_PROFILE_COUNTER_BATCH_ITEMS       = 10,
    LITENPU_PROFILE_COUNTER_POOL_STATIC_CLAIMS = 11,
    LITENPU_PROFILE_COUNTER_POOL_DYNAMIC_ALLOCS = 12,
    LITENPU_PROFILE_COUNTER_DEFERRED_PUSHES   = 13,
    LITENPU_PROFILE_COUNTER_WATCHDOG_RESETS   = 14,
    LITENPU_PROFILE_COUNTER_ERRORS            = 15
} litenpu_profile_counter_t;

/* Profiling schema v1 record (caller-owned, zero-initialized via `litenpu_profile_init`). */
typedef struct litenpu_profile_counters {
    uint64_t phases[LITENPU_PROFILE_PHASE_COUNT];
    uint64_t counters[LITENPU_PROFILE_COUNTER_COUNT];
} litenpu_profile_counters_t;

static inline void litenpu_profile_init(litenpu_profile_counters_t *counters)
{
    uint32_t i;
    if (counters == NULL) {
        return;
    }
    for (i = 0u; i < LITENPU_PROFILE_PHASE_COUNT; ++i) {
        counters->phases[i] = 0ULL;
    }
    for (i = 0u; i < LITENPU_PROFILE_COUNTER_COUNT; ++i) {
        counters->counters[i] = 0ULL;
    }
}

/*
 * Disabled mode is the default and is guaranteed zero-cost: arguments are not
 * evaluated (no variable reads, calls, or emitted stores).
 */
#if defined(LITENPU_PROFILE_ENABLED) && (LITENPU_PROFILE_ENABLED != 0)
#define LITENPU_PROFILE_MARK(counters_ptr, phase_id) \
    do { \
        litenpu_profile_counters_t *litenpu_profile__c = (counters_ptr); \
        if (litenpu_profile__c != NULL) { \
            litenpu_profile__c->phases[(uint32_t)(phase_id)] += 1ULL; \
        } \
    } while (0)
#define LITENPU_PROFILE_COUNTER(counters_ptr, counter_id) \
    do { \
        litenpu_profile_counters_t *litenpu_profile__c = (counters_ptr); \
        if (litenpu_profile__c != NULL) { \
            litenpu_profile__c->counters[(uint32_t)(counter_id)] += 1ULL; \
        } \
    } while (0)
#define LITENPU_PROFILE_ADD(counters_ptr, counter_id, delta) \
    do { \
        litenpu_profile_counters_t *litenpu_profile__c = (counters_ptr); \
        if (litenpu_profile__c != NULL) { \
            litenpu_profile__c->counters[(uint32_t)(counter_id)] += (uint64_t)(delta); \
        } \
    } while (0)
#else
#define LITENPU_PROFILE_MARK(counters_ptr, phase_id) ((void)0)
#define LITENPU_PROFILE_COUNTER(counters_ptr, counter_id) ((void)0)
#define LITENPU_PROFILE_ADD(counters_ptr, counter_id, delta) ((void)0)
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PROFILE_H */
