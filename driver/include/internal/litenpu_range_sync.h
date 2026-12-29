/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 MF-16 precise range-sync plan and dirty-range coalescing module.
 *
 * Contract:
 *   - Caller-owned fixed-capacity plan (`litenpu_range_sync_plan_t`) and
 *     caller-owned metrics (`litenpu_range_sync_metrics_t`); zero heap
 *     allocation, zero hidden mutable globals, strictly freestanding C99.
 *   - Ranges target either a runtime buffer slot (resolved through
 *     `litenpu_rt_slot_bo()` using the plan-bound `model` / `workspace`) or a
 *     caller-supplied BO. Offsets are byte offsets relative to the target BO
 *     logical base; for a subview, `litenpu_bo_sync_range()` preserves the
 *     existing subview base+offset arithmetic.
 *   - Filtering (deterministic no-ops with skip counters): unused
 *     slots/BOs, zero-length ranges, immutable model-owned slots
 *     (WEIGHTS/CONSTANT: weights, epilogue, full CONSTANTS) and ONCHIP-space
 *     BOs are skipped.
 *   - Validation order is deterministic: argument/direction validation,
 *     target lookup (`LITENPU_ERR_BOUNDS` for an out-of-range slot), unused
 *     target skip, BO state/bounds/overflow validation, zero-length skip,
 *     immutable skip, ONCHIP skip, then fixed-capacity admission
 *     (`LITENPU_ERR_POOL_EXHAUSTED`). Range overflow and bounds are checked
 *     against the BO logical size; zero-length ranges still require
 *     `offset_bytes <= bo->size_bytes`. Invalid requests leave the plan
 *     unchanged.
 *   - Coalescing: accepted ranges are sorted canonically by target BO
 *     (device address, metadata slot), direction, offset, size, and source
 *     slot. Overlapping and adjacent ranges with the same BO and the same
 *     direction are merged into one exact range. Different directions are
 *     never merged (avoids widening a sync to bytes not requested in that
 *     direction).
 *   - Execution: merged ranges are synced with `litenpu_bo_sync_range()`
 *     (exact ranges, never whole-BO `litenpu_bo_sync()`). On backends that
 *     advertise the direction's `LITENPU_SYNC_CAP_*_FULL_CACHE` capability,
 *     consecutive same-direction ranges are collapsed into one maintenance call
 *     using the first range in the run with a non-NULL host pointer as carrier
 *     (so a NULL-host/device-local leading range cannot skip cache maintenance
 *     for host-backed peers); all logical range bytes remain accounted in
 *     `bytes_synced`. Merged ranges are pre-validated before the first backend
 *     call; the first failure aborts deterministically and is returned directly.
 *     Metrics reflect completed work plus the failing call, with no silent loss.
 *
 * The plan is intentionally small and fixed-capacity so runner/session code
 * can embed it in caller-owned storage without allocator hooks.
 */

#ifndef LITENPU_DRV_RANGE_SYNC_H
#define LITENPU_DRV_RANGE_SYNC_H

#include "litenpu_types.h"

#include "litenpu_bo.h"
#include "litenpu_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed-Capacity Plan Constants ---------------------------------------------------------------- */

#ifndef LITENPU_RANGE_SYNC_MAX_RANGES
#define LITENPU_RANGE_SYNC_MAX_RANGES 32u
#endif

#define LITENPU_RANGE_SYNC_SLOT_DIRECT 0xFFFFFFFFu
#define LITENPU_RANGE_SYNC_DIR_MASK \
    ((uint32_t)(LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV))

/* Optional plan execution flags (`litenpu_range_sync_plan_t.flags`, D2B.5b). */
#define LITENPU_RANGE_SYNC_FLAG_NONE       0u
#define LITENPU_RANGE_SYNC_FLAG_FORCE_SYNC (1u << 0) /* Force explicit sync even if kernel submit covers WHOLE_CACHE */

/* One Validated, Non-Skipped Range Entry ------------------------------------------------------ */

typedef struct {
    litenpu_bo_t *bo;           /* Resolved target BO (root, workspace, or subview) */
    uint64_t      offset_bytes; /* Offset relative to `bo` logical base */
    uint64_t      size_bytes;   /* Non-zero byte length */
    uint32_t      dir;          /* `LITENPU_SYNC_TO_DEV` / `LITENPU_SYNC_FROM_DEV` bits */
    uint32_t      slot;         /* Source slot index, or `LITENPU_RANGE_SYNC_SLOT_DIRECT` */
} litenpu_range_sync_range_t;

/* Caller-Owned Fixed-Capacity Sync Plan ------------------------------------------------------- */

typedef struct litenpu_range_sync_plan {
    litenpu_device_t                  *dev;
    const litenpu_rt_model_t          *model; /* Optional; required for slot-target additions */
    const litenpu_rt_workspace_t      *ws;    /* Optional; required for non-model slot additions */
    const litenpu_rt_slot_overrides_t *overrides; /* Optional direct-IO slot BO overrides */
    uint64_t                           range_count_before; /* Accepted non-skipped ranges */
    uint64_t                           skipped_immutable;
    uint64_t                           skipped_onchip;
    uint64_t                           skipped_zero;
    uint64_t                           skipped_unused;
    uint32_t                           count; /* Raw entries before execute, merged after */
    uint32_t                           skip_slot_mask; /* Bit `slot`: suppress exact-boundary sync */
    uint32_t                           flags; /* `LITENPU_RANGE_SYNC_FLAG_*` */
    uint32_t                           reserved_pad;
    litenpu_range_sync_range_t         ranges[LITENPU_RANGE_SYNC_MAX_RANGES];
} litenpu_range_sync_plan_t;

/* Caller-Owned Deterministic MF-16 Metrics ---------------------------------------------------- */

typedef struct {
    uint64_t range_count_before; /* Accepted non-skipped ranges accumulated in plan */
    uint64_t range_count_after;  /* Coalesced ranges after canonical sort/merge */
    uint64_t bytes_synced;       /* Bytes covered by successful `litenpu_bo_sync_range` calls */
    uint64_t bo_sync_calls;      /* Calls issued, including the call that failed */
    uint64_t skipped_immutable;  /* Model-owned immutable slot/BO skips */
    uint64_t skipped_onchip;     /* ONCHIP-space BO skips */
    uint64_t skipped_zero;       /* Zero-length range no-ops */
    uint64_t skipped_unused;     /* Missing/unused slot BO skips */
    int      first_error;        /* First non-OK error, or `LITENPU_OK` */
    /* Stage 2B D2B.5a/5b additive sync/coalescing attribution counters. */
    uint64_t coalesced_flushes;         /* Redundant flushes coalesced or suppressed */
    uint64_t suppressed_kernel_to_dev;  /* Pre-submit TO_DEV ranges covered by kernel Point 1 */
    uint64_t suppressed_kernel_from_dev;/* Post-wait FROM_DEV ranges covered by kernel Point 2 */
    uint64_t whole_cache_to_dev_calls;  /* Userspace whole-cache TO_DEV flushes issued */
    uint64_t whole_cache_from_dev_calls;/* Userspace whole-cache FROM_DEV flushes issued */
} litenpu_range_sync_metrics_t;

/* Userspace Internal/Debug Sync & Flush Instrumentation (Stage 2B D2B.5a / ADR-0019 §5) ------- */

typedef struct {
    uint64_t whole_cache_flush_to_dev;    /* Userspace-emitted whole-cache TO_DEV flushes */
    uint64_t whole_cache_flush_from_dev;  /* Userspace-emitted whole-cache FROM_DEV flushes */
    uint64_t bo_sync_calls;               /* Total `litenpu_bo_sync_range` calls issued */
    uint64_t bo_sync_to_dev_calls;        /* TO_DEV `litenpu_bo_sync_range` calls issued */
    uint64_t bo_sync_from_dev_calls;      /* FROM_DEV `litenpu_bo_sync_range` calls issued */
    uint64_t bo_sync_bytes;               /* Total logical bytes synced */
    uint64_t h2c_staging_bytes;           /* H2C / input staging bytes recorded */
    uint64_t c2h_staging_bytes;           /* C2H / output staging bytes recorded */
    uint64_t coalesced_to_dev_flushes;    /* Redundant TO_DEV flushes coalesced or suppressed */
    uint64_t coalesced_from_dev_flushes;  /* Redundant FROM_DEV flushes coalesced or suppressed */
    uint64_t suppressed_kernel_to_dev;    /* Pre-submit TO_DEV syncs covered by kernel Point 1 */
    uint64_t suppressed_kernel_from_dev;  /* Post-wait FROM_DEV syncs covered by kernel Point 2 */
    uint64_t suppressed_coherent_syncs;   /* Syncs skipped on COHERENT/UNCACHED (Stage R2 reserved) */
    uint64_t plan_exec_calls;             /* Total `litenpu_range_sync_plan_execute` calls */
    uint64_t run_count;                   /* Total execution runs recorded by `litenpu_exec_io.c` */
} litenpu_sync_inst_stats_t;

/* Plan Lifecycle & Range Accumulation --------------------------------------------------------- */

/*
 * Initialize a caller-owned plan bound to `dev`, optional `model` and `ws`.
 * Does not allocate or retain pointers beyond the supplied runtime objects.
 */
void litenpu_range_sync_plan_init(
    litenpu_range_sync_plan_t       *plan,
    litenpu_device_t                *dev,
    const litenpu_rt_model_t        *model,
    const litenpu_rt_workspace_t    *ws);

/*
 * Override-aware variant: slot-target additions resolve overridden non-model
 * slots through `overrides` and skip (as deterministic no-ops) slots selected
 * by `skip_slot_mask` bit `slot` (`0..31`).
 */
void litenpu_range_sync_plan_init_ex(
    litenpu_range_sync_plan_t              *plan,
    litenpu_device_t                       *dev,
    const litenpu_rt_model_t               *model,
    const litenpu_rt_workspace_t           *ws,
    const litenpu_rt_slot_overrides_t      *overrides,
    uint32_t                                skip_slot_mask);

/*
 * Clear accumulated entries and skip counters while preserving the
 * `dev`/`model`/`ws` binding.
 */
void litenpu_range_sync_plan_reset(litenpu_range_sync_plan_t *plan);

/*
 * Add a range relative to a compiler/runtime buffer slot. Requires the plan
 * to be bound to a model (and workspace for non-model-owned slots). Returns
 * `LITENPU_OK` for accepted ranges and deterministic skips; returns a
 * validation/admission error without mutating the plan otherwise. When
 * `ws_validated` is true the workspace was validated once at operation entry
 * (`litenpu_rt_workspace_sync_begin()`), so slot lookups use the checked-
 * generation fast path without repeating per-add staleness scans.
 */
int litenpu_range_sync_plan_add_slot_checked(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated);

/*
 * Hot-path variants for callers whose plan was initialized from an already
 * validated model/workspace binding in the same operation (no repeated
 * `workspace_get_model()` accessor calls). Public error semantics are otherwise
 * identical to the checked additions above.
 */
int litenpu_range_sync_plan_add_slot_prevalidated(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated);
int litenpu_range_sync_plan_add_resolved_prevalidated(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir);

/*
 * Add a range relative to a caller-supplied BO. If the plan is bound to a
 * model, a BO matching a model-owned immutable slot (or a subview of one) is
 * filtered as `skipped_immutable`.
 */
int litenpu_range_sync_plan_add_bo(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir);

/*
 * Canonically sort/coalesce the accumulated ranges and sync each merged range
 * with `litenpu_bo_sync_range()`. Writes deterministic metrics to
 * `metrics_out` when non-NULL. May be called again to retry syncing an
 * already-coalesced plan; never adds ranges.
 */
int litenpu_range_sync_plan_execute(
    litenpu_range_sync_plan_t        *plan,
    litenpu_range_sync_metrics_t     *metrics_out);

/* Coalesced/Raw Plan Inspection ----------------------------------------------------------------- */

const litenpu_range_sync_range_t *litenpu_range_sync_plan_get_range(
    const litenpu_range_sync_plan_t *plan,
    uint32_t                         index);

/* Per-Device Sync Capability Query & Instrumentation Snapshots (D2B.5a / D2B.5b) -------------- */

uint32_t litenpu_range_sync_query_backend_caps(
    const litenpu_device_t *dev,
    litenpu_sync_model_t   *model_out);

void litenpu_sync_inst_reset(const litenpu_device_t *dev);
void litenpu_sync_inst_snapshot(
    const litenpu_device_t    *dev,
    litenpu_sync_inst_stats_t *out);
void litenpu_sync_inst_record_io_run(
    const litenpu_device_t *dev,
    uint64_t                h2c_staging_bytes,
    uint64_t                c2h_staging_bytes);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RANGE_SYNC_H */
