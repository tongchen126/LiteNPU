/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Internal context ownership, lifetime, thread-safety, and descriptor ownership
 * contract header (`litenpu_device_t`, `litenpu_model_t`, `litenpu_session_t`,
 * `litenpu_context_t`, `litenpu_runner_t`, and scheduler job slots).
 *
 * This header declares opaque handles, the thin public Session/Context handle
 * layout (`{core, owns_heap_struct, static_slot}`), internal-mirror config/diag
 * types, and contract enums; it contains no implementation logic.
 *
 * Naming alignment (Phase 2 plan A-19 / ADR-0007):
 *   - Public execution context is `litenpu_context_t` (opaque handle, reserved in
 *     `driver/include/litenpu.h`; the full public context API lands in Phase 5).
 *     Public API names must not use the word `slot`.
 *   - `slot` (e.g. scheduler job slot, async slot) and `litenpu_runner_t` are
 *     internal implementation terms only.
 *   - `litenpu_session_t` is retained as stable public API sugar (a model plus one
 *     implicit execution context), not legacy. Phase 2 implements the existing
 *     session/runner path; Phase 5 exposes explicit executable contexts.
 *
 * Ownership hierarchy (current implementation and target contract):
 *
 *   litenpu_device_t
 *     - Owned by the caller that obtained it from `litenpu_open*()` and released by
 *       `litenpu_close()`. Must outlive every model, session, context, delegate, BO,
 *       and in-flight job created on it.
 *     - Owns backend context (`bctx` when acquired), scheduler job-slot pool,
 *       BO metadata pool, per-core CommandRing state, and platform hooks/mutex.
 *     - Thread safety: concurrent-safe at the device/backend boundary; scheduler,
 *       allocator, and BO metadata operations are serialized through the device lock
 *       (`platform_hooks` mutex when provided, otherwise the freestanding spinlock).
 *       Call `litenpu_close()` only after all child objects and asynchronous work
 *       have completed.
 *
 *   litenpu_model_t
 *     - Owned by caller from `litenpu_model_load_buffer/file()` and released by
 *       `litenpu_model_destroy()`; may be shared by multiple sessions/contexts.
 *     - Immutable after successful load: package metadata, IO bindings, weights,
 *       and epilogue descriptors are copied or pinned for the model lifetime.
 *       Model must outlive all sessions/contexts/delegates created from it.
 *     - `pkg_blob` lifetime contract (`litenpu_model_cfg_t.copy_pkg_blob`):
 *         * `copy_pkg_blob == true` (hosted copied path, e.g. default on Linux with a
 *           host allocator; requires `host_alloc`, else load returns
 *           `LITENPU_ERR_NO_MEM`): the model copies `pkg_blob` into model-owned storage
 *           during load. After successful load, the caller may release (or modify)
 *           `pkg_blob`; the model uses only its private copy.
 *         * `copy_pkg_blob == false` (borrowed read-only / bare-metal / no-host-allocator
 *           or caller-supplied zero-copy mode): the model and its runner(s) retain a
 *           non-owning reference to caller memory. The caller MUST keep `pkg_blob`
 *           immutable and live for the entire lifetime of the model and every
 *           session/context/delegate created from it (until the last such object is
 *           destroyed).
 *         * When `cfg == NULL`, the loader defaults `copy_pkg_blob` to
 *           `(dev->hooks.host_alloc != NULL)`. Explicit `cfg` values are honored.
 *     - Thread safety: concurrent read-only queries and creation of sessions/contexts
 *       are safe once load returns. Destroy only after all child objects are gone.
 *
 *   litenpu_context_t (public execution context, canonical execution path)
 *     - Thin public handle (`struct litenpu_context` = `{core, owns_heap_struct,
 *       static_slot}`) created from an immutable `litenpu_model_t`. Shared
 *       execution core owner states hold per-context workspace/arena, runner,
 *       shape cache, async slots, batch-item storage (`exec_async`), bound-IO
 *       storage (`exec_io`), error state (`exec_error`), and BO references.
 *     - Thread safety: NOT thread-safe; one context per caller/thread. Operations
 *       within one context are in-order; concurrent submission on the same context
 *       returns `LITENPU_ERR_BUSY` (no silent queueing and no implicit serialization
 *       lock). Distinct contexts on the same model may run concurrently. Destroying a
 *       context must resolve/retire its in-flight asynchronous work per Phase 5
 *       contract and happen before model/device destruction.
 *
 *   litenpu_session_t (stable public sugar / thin compatibility shell)
 *     - Thin public handle (`struct litenpu_session` = `{core, owns_heap_struct,
 *       static_slot}`) owned by caller from `litenpu_session_create()` and released
 *       by `litenpu_session_destroy()`; wraps one implicit shared execution core.
 *       `litenpu_session.c` keeps only explicit public forwarding wrappers, legacy
 *       default parameters, and handle/error adaptation.
 *     - Shared core owner modules hold the runner, workspace/arena, shape cache,
 *       staging/bound IO, async/batch slots, and error buffers; destruction waits
 *       for/retires in-flight async slots and releases owned resources. Session must
 *       be destroyed before its model/device.
 *     - Thread safety: the legacy `litenpu_session_cfg_t.thread_safe` flag (default
 *       true on hosted platforms with lock hooks) selects internal locking that
 *       serializes session entry points; without lock hooks the session is
 *       caller-serialized. This is compatibility behavior for the sugar API: new
 *       concurrent callers should use one execution context per worker. Independent
 *       sessions on the same immutable model may run concurrently subject to device
 *       locking and backend resource limits.
 *
 *   litenpu_runner_t
 *     - Internal plan executor owned exclusively by one `litenpu_session_t` (or
 *       future execution context / direct internal runner test harness). Owns copied
 *       model metadata, per-context weights/epilogue/arena/on-chip BOs, execution
 *       steps, and the baked graph table. Destroyed by the owning context/session.
 *     - Thread safety: protected by the owning session/context serialization; direct
 *       runner APIs are caller-serialized unless a higher layer serializes access.
 *
 *   litenpu_sched_job_slot_t (`struct litenpu_sched_job_slot`)
 *     - Internal scheduler slot owned by the device job-slot pool (static or heap),
 *       not by callers. In-flight slots are pinned from submit until fence
 *       completion/failure; callers must never mutate slot internals. `reserved[]`
 *       bytes are private scheduler bookkeeping.
 *
 * Thread-safety matrix (header contract only; behavior lands per phase plan A-19):
 *
 *   Object / API surface          Concurrency contract
 *   ---------------------------   ---------------------------------------------------------------
 *   device (`litenpu_device_t`)   Concurrent-safe; device/backend lock serializes scheduler,
 *                                 allocator and BO-metadata operations; `litenpu_close()` only
 *                                 after all children and in-flight work are drained.
 *   model (`litenpu_model_t`)     Concurrent read-only safe after successful load (immutable
 *                                 executable); destroy only after all children are destroyed.
 *   context (`litenpu_context_t`) NOT thread-safe; per-thread/per-caller; operations in-order;
 *                                 concurrent submit on same context returns `LITENPU_ERR_BUSY`.
 *                                 Distinct contexts on one model are concurrent-safe.
 *   BO (`litenpu_bo_t`)           `litenpu_bo_sync()` / `litenpu_bo_sync_range()` and metadata
 *                                 operations are concurrent-safe (device lock/backend); host
 *                                 content access concurrent with DMA or other host writes is NOT
 *                                 guaranteed and requires explicit sync/caller serialization.
 *   session (`litenpu_session_t`) Stable public sugar (1 model + 1 implicit context), not
 *                                 legacy; Phase 2 retains `thread_safe` serialization knob, while
 *                                 A-19 context concurrency rules apply to explicit contexts.
 *
 * Buffer Object ownership:
 *   - Device/model/session/context-allocated BOs are owned by that parent context and
 *     freed when the parent is destroyed. Caller-allocated BOs are freed by the
 *     caller via `litenpu_bo_free()`. Subview BOs share the root BO storage and
 *     reference-count the root until freed. Imported external BOs only own their
 *     metadata slot; backing memory remains caller-owned.
 *   - BO metadata/host touch points are caller-synchronized; device BO API calls
 *     are serialized by the device lock, while CPU access to mapped host memory
 *     concurrent with DMA execution requires explicit `litenpu_bo_sync*()` and
 *     caller synchronization.
 *
 * Descriptor ownership (baked vs stream):
 *   - Baked descriptors/graphs are built during runner creation/planning into the
 *     runner's baked descriptor storage (`desc_buf`: caller-supplied
 *     `static_desc_buf`, runner heap buffer, or static fallback pool). They remain
 *     immutable for repeated/async submissions and are referenced by
 *     `litenpu_cmd_graph_t` (`descriptors`, reloc table, kernel graph handle).
 *     The runner owns heap/static-pool storage and releases kernel graph handles;
 *     if the caller supplies `static_desc_buf`, caller owns that storage and must
 *     keep it valid for the runner lifetime. Callers must not retain descriptor
 *     pointers past runner destruction.
 *   - Stream descriptors are transient descriptors emitted layer-by-layer into a
 *     separate runner stream scratch buffer (`stream_desc_buf`, or dedicated
 *     `static_stream_descs` in static profile) and flushed/submitted immediately.
 *     They are valid only for the current flush/submission call and are never
 *     retained across public API calls or referenced by async/prepared graphs.
 *     Baked and stream storage are disjoint in all profiles; code must not alias
 *     them or release one via the other's owner.
 */

#ifndef LITENPU_DRV_CONTEXT_H
#define LITENPU_DRV_CONTEXT_H

#include "litenpu_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque Context Handles (canonical typedefs guarded for header composition) -------------------- */

struct litenpu_device;
struct litenpu_model;
struct litenpu_session;
struct litenpu_context;
struct litenpu_runner;
struct litenpu_sched_job_slot;

#ifndef LITENPU_DEVICE_T_DEFINED
#define LITENPU_DEVICE_T_DEFINED
typedef struct litenpu_device litenpu_device_t;
#endif
#ifndef LITENPU_MODEL_T_DEFINED
#define LITENPU_MODEL_T_DEFINED
typedef struct litenpu_model litenpu_model_t;
#endif
#ifndef LITENPU_SESSION_T_DEFINED
#define LITENPU_SESSION_T_DEFINED
typedef struct litenpu_session litenpu_session_t;
#endif
#ifndef LITENPU_CONTEXT_T_DEFINED
#define LITENPU_CONTEXT_T_DEFINED
typedef struct litenpu_context litenpu_context_t;
#endif

struct litenpu_exec_core;
#ifndef LITENPU_EXEC_CORE_T_DEFINED
#define LITENPU_EXEC_CORE_T_DEFINED
typedef struct litenpu_exec_core litenpu_exec_core_t;
#endif

/* Context public handle: shared execution core ownership + allocation bookkeeping only. */
struct litenpu_context {
    litenpu_exec_core_t *core;
    bool                 owns_heap_struct;
    int32_t              static_slot;
};
#ifndef LITENPU_RUNNER_T_DEFINED
#define LITENPU_RUNNER_T_DEFINED
typedef struct litenpu_runner litenpu_runner_t;
#endif
#ifndef LITENPU_SCHED_JOB_SLOT_T_DEFINED
#define LITENPU_SCHED_JOB_SLOT_T_DEFINED
typedef struct litenpu_sched_job_slot litenpu_sched_job_slot_t;
#endif

/* Context Role Identifiers (internal implementation terms; see contract above) ------------------ */

typedef enum {
    LITENPU_CTX_ROLE_DEVICE   = 0, /* Shared device/backend/scheduler/BO-pool owner */
    LITENPU_CTX_ROLE_MODEL    = 1, /* Immutable package/IO metadata owner (shareable) */
    LITENPU_CTX_ROLE_SESSION  = 2, /* Per-caller session/context execution state and async slots */
    LITENPU_CTX_ROLE_RUNNER   = 3, /* Per-session/context execution plan and baked graphs */
    LITENPU_CTX_ROLE_JOB_SLOT = 4  /* Device-owned scheduler job/fence tracking slot (internal) */
} litenpu_context_role_t;

/* Descriptor Storage Ownership Classes --------------------------------------------------------- */

typedef enum {
    LITENPU_DESC_OWNER_NONE          = 0, /* No descriptor storage */
    LITENPU_DESC_OWNER_RUNNER_BAKED  = 1, /* Runner-owned immutable baked graph descriptors */
    LITENPU_DESC_OWNER_RUNNER_STREAM = 2, /* Runner-owned transient stream scratch descriptors */
    LITENPU_DESC_OWNER_CALLER_STATIC = 3  /* Caller-provided static buffer, borrowed for runner lifetime */
} litenpu_desc_ownership_t;

/* Thread-Safety Classes for Contexts ----------------------------------------------------------- */

typedef enum {
    LITENPU_CTX_THREAD_CALLER_SERIALIZED = 0, /* Caller must not access concurrently */
    LITENPU_CTX_THREAD_INTERNAL_LOCKED   = 1, /* Internal device/session lock serializes access */
    LITENPU_CTX_THREAD_IMMUTABLE         = 2  /* Read-only after creation; safe to share */
} litenpu_context_thread_safety_t;

/* Context Configuration (Phase 5 ABI-compatible mirror of public definition) -------------------- */

#ifndef LITENPU_CONTEXT_DEFAULT_TIMEOUT_MS
#define LITENPU_CONTEXT_DEFAULT_TIMEOUT_MS 5000u
#endif
#ifndef LITENPU_CONTEXT_CFG_RESERVED_PTRS
#define LITENPU_CONTEXT_CFG_RESERVED_PTRS  4u
#endif
#ifndef LITENPU_CONTEXT_CFG_RESERVED_U64S
#define LITENPU_CONTEXT_CFG_RESERVED_U64S  4u
#endif

/*
 * Exact layout mirror of public `litenpu_context_cfg_t` (`driver/include/litenpu.h`).
 * The fallback field is `int` internally to keep this internal contract header
 * standalone; it has the same size/alignment as `litenpu_fallback_policy_t`.
 */
#ifndef LITENPU_CONTEXT_CFG_T_DEFINED
#define LITENPU_CONTEXT_CFG_T_DEFINED
typedef struct {
    int      fallback_policy;
    uint32_t preferred_core;
    uint32_t timeout_ms;
    bool     enable_hw_baking;
    bool     enable_shape_cache;
    void    *static_arena_buf;
    size_t   static_arena_bytes;
    void    *static_staging_buf;
    size_t   static_staging_bytes;
    void    *static_desc_buf;
    uint32_t static_desc_cap;
    uint32_t _reserved_u32;
    void    *_reserved_ptrs[LITENPU_CONTEXT_CFG_RESERVED_PTRS];
    uint64_t _reserved_u64s[LITENPU_CONTEXT_CFG_RESERVED_U64S];
} litenpu_context_cfg_t;
#endif

/* Load/Admission Diagnostic (internal mirror of public `litenpu_load_diag_t`) ------------------- */

#ifndef LITENPU_LOAD_DIAG_T_DEFINED
#define LITENPU_LOAD_DIAG_T_DEFINED
typedef enum {
    LITENPU_LOAD_DIAG_CAUSE_NONE = 0,
    LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT = 1,
    LITENPU_LOAD_DIAG_CAUSE_PACKAGE = 2,
    LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH = 3,
    LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM = 4,
    LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM = 5,
    LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED = 6,
    LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL = 7,
    LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC = 8,
    LITENPU_LOAD_DIAG_CAUSE_BACKEND = 9,
    LITENPU_LOAD_DIAG_CAUSE_OTHER = 10
} litenpu_load_diag_cause_t;

typedef struct {
    int32_t                   code;
    litenpu_load_diag_cause_t cause;
    uint16_t                  section_id;
    uint16_t                  reserved0;
    uint32_t                  step_index;
    uint32_t                  tile_index;
    uint32_t                  field_offset;
    uint64_t                  expected;
    uint64_t                  actual;
    uint64_t                  required_bytes;
    uint64_t                  available_bytes;
    uint32_t                  required_onchip_bytes;
    uint32_t                  available_onchip_bytes;
} litenpu_load_diag_t;
#endif

/* Execution Context Lifecycle & Configuration (internal/public declaration) -------------------- */

LITENPU_API void litenpu_context_cfg_init_default(litenpu_context_cfg_t *cfg);
LITENPU_API int  litenpu_model_create_context(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out);
LITENPU_API int  litenpu_model_create_context_ex(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out,
    litenpu_load_diag_t         *diag_out);
LITENPU_API void litenpu_context_destroy(litenpu_context_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_CONTEXT_H */
