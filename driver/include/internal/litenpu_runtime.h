/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 runtime model/workspace foundation.
 *
 * This internal header owns:
 *   - `litenpu_rt_model_t`: validated v6 package view (from the Phase 4
 *     zero-allocation loader), LCP2 constants metadata, IO metadata, selected
 *     core capabilities, structured load diagnostics, and immutable shared
 *     model-owned BOs for the canonical compiler buffer-slot convention:
 *       slot 0 owner INPUT    -> context workspace (INPUT space 3)
 *       slot 1 owner WEIGHTS  -> model BO (WEIGHTS space 1, CONSTANTS weights region)
 *       slot 2 owner CONSTANT -> model BO (LUT space 6, CONSTANTS epilogue region)
 *       slot 3 owner CONSTANT -> model BO (AUX_KV space 5, full CONSTANTS blob)
 *       slot 4 owner ARENA    -> context workspace (ARENA space 2, or ONCHIP space 7 when
 *                                plan tensor descriptors declare `layout_kind == ONCHIP`)
 *       slot 5 owner OUTPUT   -> context workspace (OUTPUT space 4)
 *       slot 6 owner ARENA    -> optional mixed-plan DDR arena sibling (ARENA space 2) when
 *                                slot 4 carries the single ONCHIP slot
 *   - `litenpu_rt_workspace_t`: per-context mutable BOs for non-model-owned
 *     slots, scratch/template host buffer, core affinity/on-chip admission,
 *     cumulative per-core on-chip reservation diagnostics, slot binding
 *     extraction, scheduler binding table construction (including ONCHIP space 7),
 *     and relocated template preparation (with ONCHIP operand-space binding).
 *     It links (never embeds) a runtime/workspace-owner-owned
 *     `litenpu_rt_sync_state_t` sidecar holding the executor sync schedule
 *     cache/binding snapshot; the executor is stateless and receives the
 *     sidecar pointer explicitly.
 *
 * Freestanding C99 discipline: no OS/libc allocation, no POSIX I/O, no dynamic
 * hooks, no mutable global state, and no 64-bit `/` or `%`.
 *
 * Slot-table capacity: the zero-allocation static path supports up to
 * `LITENPU_RT_MAX_SLOTS` (16) buffer slots, which includes the canonical 6-slot
 * compiler layout and the 7-slot mixed ONCHIP/DDR layout. Packages with more slots are supported only when the device
 * supplies `host_alloc`/`host_free`; otherwise initialization fails
 * deterministically with `LITENPU_ERR_POOL_EXHAUSTED` and a structured
 * diagnostic (`expected = LITENPU_RT_MAX_SLOTS`, `actual = buffer_count`).
 */

#ifndef LITENPU_DRV_RUNTIME_H
#define LITENPU_DRV_RUNTIME_H

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_plan_loader.h"
#include "litenpu_bo.h"
#include "litenpu_scheduler.h"
#include "litenpu_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Static Bounded Runtime Capacities ------------------------------------------------------------ */

#ifndef LITENPU_RT_MAX_SLOTS
#define LITENPU_RT_MAX_SLOTS 16u
#endif

#ifndef LITENPU_RT_MAX_STATIC_IO
#define LITENPU_RT_MAX_STATIC_IO 16u
#endif

/* Per-workspace precomputed exact-range sync schedule cache capacities. */
#ifndef LITENPU_SYNC_CACHE_ENTRIES
#define LITENPU_SYNC_CACHE_ENTRIES 24u
#endif

#ifndef LITENPU_SYNC_CACHE_RANGES
#define LITENPU_SYNC_CACHE_RANGES 96u
#endif

/*
 * One validated, accepted raw sync range captured from a static-binding
 * provenance pass. Replay reconstructs the identical `litenpu_range_sync_plan_t`
 * (same insertion order, chunk boundaries, coalescing and direction bytes).
 */
typedef struct {
    uint64_t offset_bytes;
    uint64_t size_bytes;
    uint32_t slot;
    uint32_t dir;
} litenpu_sync_cache_range_t;

/*
 * Cached exact-range sync schedule keyed by immutable plan + step range +
 * direction/input-presync + skip mask + workspace binding generation. Skip
 * counters are precomputed once when the cache entry is built; accepted range
 * count equals the replayed `range_count_before`.
 */
typedef struct {
    const struct litenpu_rt_model *model;
    const void                    *pkg;
    uint32_t                       bind_version;
    uint32_t                       skip_sync_mask;
    uint32_t                       step_begin;
    uint32_t                       step_end;
    uint32_t                       dir_flags;
    uint64_t                       override_sig;
    uint64_t                       range_count_before;
    uint32_t                       range_off;
    uint32_t                       range_count;
    uint32_t                       valid;
    uint64_t                       skipped_immutable;
    uint64_t                       skipped_onchip;
    uint64_t                       skipped_zero;
    uint64_t                       skipped_unused;
} litenpu_sync_cache_entry_t;

/*
 * Per-workspace sync cache sidecar (runtime/workspace-owner owned; no heap in
 * the static profile, no mutable global state). The workspace links one
 * sidecar by pointer; the stateless executor receives that pointer explicitly
 * and never stores it. The sidecar holds only the memoized slot-binding
 * snapshot and exact-range schedule cache/invalidation counters:
 *   - `bind_version` bumps only on workspace binding/generation changes;
 *   - `mutation_generation` is the workspace BO mutation generation used by
 *     runner caches (unchanged warm inference);
 *   - `cache`/`ranges` are rebuilt only when `cache_bind_version` differs from
 *     `bind_version` (or a cache entry is stale).
 */
typedef struct litenpu_rt_sync_state {
    uint32_t            bind_epoch_seen;
    uint32_t            bind_version;
    uint32_t            mutation_generation;
    uint32_t            bind_slot_count;
    bool                bind_valid;
    bool                bind_epoch_valid;
    litenpu_bo_t       *slot_bo[LITENPU_RT_MAX_SLOTS];
    uint32_t            slot_generation[LITENPU_RT_MAX_SLOTS];
    uint32_t            cache_bind_version;
    uint32_t            range_used;
    litenpu_sync_cache_entry_t cache[LITENPU_SYNC_CACHE_ENTRIES];
    litenpu_sync_cache_range_t ranges[LITENPU_SYNC_CACHE_RANGES];
} litenpu_rt_sync_state_t;

/*
 * Borrowed per-execution slot BO overrides (direct-IO zero-copy bindings).
 * `slot_bos[slot]` replaces the workspace/model BO lookup for that slot for the
 * duration of one execution; the caller owns/lifetime-pins the BO and keeps the
 * immutable workspace/model slot BOs untouched. Slots are only overridable for
 * non-model-owned, non-ONCHIP slots below `LITENPU_RT_MAX_SLOTS`.
 * `skip_sync_mask` bit `slot` suppresses range-sync plans for exact-boundary
 * caller BOs (for example a coherent shared-memory direct output).
 */
typedef struct {
    litenpu_bo_t *slot_bos[LITENPU_RT_MAX_SLOTS];
    /* Plan logical slot offset where the borrowed BO starts (caller BO maps
     * to `[slot_offsets[slot], slot_offsets[slot] + bo->size_bytes)`). */
    uint64_t      slot_offsets[LITENPU_RT_MAX_SLOTS];
    uint32_t      skip_sync_mask;
    /* Slots whose override BO is an internal/synthetic slice view (not a
     * device-pool-owned BO): binding tables use raw-address bindings without
     * scheduler BO pin refs. Caller-owned/device BO overrides keep pin refs. */
    uint32_t      no_pin_mask;
} litenpu_rt_slot_overrides_t;

/* Per-Slot Runtime Metadata & BO Ownership ----------------------------------------------------- */

#define LITENPU_RT_SLOT_FLAG_BORROWED_BO 0x0001u

typedef struct {
    uint8_t       owner_class;     /* `lp_buffer_owner_t` */
    uint8_t       space_id;        /* Resolved logical `AddrSpaceID` 0..7 (ONCHIP for layout_kind ONCHIP) */
    uint8_t       layout_onchip;   /* 1 when plan tensor descriptors map this slot to `SPACE_ONCHIP` */
    uint8_t       reserved1;       /* Workspace slot: 1 when planned ONCHIP mapped to DDR ARENA fallback */
    uint16_t      slot;            /* Canonical buffer slot index == array index */
    uint16_t      reserved2;       /* Model slot flags (`LITENPU_RT_SLOT_FLAG_*`) */
    uint32_t      copies;          /* Plan-declared workspace copies (>= 1) */
    uint32_t      bo_generation;   /* `bo->generation` captured for workspace-owned BO validity */
    uint64_t      plan_size_bytes; /* Raw `lp_buffer_slot_t.size` */
    uint64_t      size_bytes;      /* Effective per-copy size used for the BO */
    uint64_t      bo_size_bytes;   /* Effective total BO request (size * copies / expansion) */
    uint64_t      alloc_bytes;     /* 64B-aligned resident charge (`LITENPU_PAD64`) */
    litenpu_bo_t *bo;              /* Model-owned or workspace-owned BO, NULL if absent */
} litenpu_rt_slot_t;

/* Runtime Model Metadata (mirrors public `litenpu_model_info_t`) -------------------------------- */

typedef struct {
    uint32_t num_layers;
    uint32_t required_features;
    uint64_t total_arena_bytes;
    uint64_t onchip_arena_bytes;
    uint32_t num_inputs;
    uint32_t num_outputs;
} litenpu_rt_model_info_t;

/* Runtime Model Configuration ------------------------------------------------------------------ */

struct litenpu_rt_model;

/*
 * Cross-layer BO ownership & admission contract for `litenpu_rt_model_cfg_t`:
 *   - `omit_device_params_bo`: when true on a pure-HW plan with zero slot[3]
 *     relocations, v6 buffer slot[3] (CPU fallback params) is omitted from
 *     device VRAM allocation (`slot[3].bo == NULL`). Callers MUST NOT create a
 *     subsequent `LITENPU_FALLBACK_FORCE_CPU` runner/context on such a model
 *     (enforced by `litenpu_runner_init()`).
 *   - `shared_weights_donor`: non-owning pointer to an initialized donor on the
 *     same device whose byte-identical read-only `slot[1]`/`slot[2]` BOs may be
 *     borrowed (`LITENPU_RT_SLOT_FLAG_BORROWED_BO`). The model layer
 *     (`litenpu_model.c`) MUST pin the donor via `litenpu_model_attach_child()`
 *     BEFORE `litenpu_rt_model_init()`, retain the pin iff
 *     `litenpu_rt_model_has_borrowed_bos()` returns true, and call
 *     `litenpu_model_release_child()` only AFTER `litenpu_rt_model_fini()`.
 */
typedef struct {
    uint32_t                       preferred_core;        /* `LITENPU_CORE_ANY` or explicit core id */
    bool                           copy_pkg_blob;         /* true: copy blob via host_alloc; false: borrow caller blob */
    bool                           omit_device_params_bo; /* true: omit slot[3] device VRAM BO on pure-HW plans */
    const struct litenpu_rt_model *shared_weights_donor;  /* Non-owning donor pinned by model layer across lifetime */
} litenpu_rt_model_cfg_t;

/* Optional shared baked-template attach outcome (`shared_templates_state`). */
#define LITENPU_RT_SHARED_TEMPLATES_NONE          0u /* not eligible / empty template set */
#define LITENPU_RT_SHARED_TEMPLATES_ATTACHED      1u /* model-owned relocated copy attached */
#define LITENPU_RT_SHARED_TEMPLATES_POOL_FAILED   2u /* eligible, template pool claim failed */
#define LITENPU_RT_SHARED_TEMPLATES_RELOC_FAILED  3u /* eligible, relocation apply failed */

/*
 * Validated immutable runtime model. All resources are released by
 * `litenpu_rt_model_fini()`.
 *
 * The structure must be initialized in its final storage location (it stores
 * internal pointers into its own static IO/slot arrays).
 */
typedef struct litenpu_rt_model {
    litenpu_device_t              *dev;
    lp_loaded_package_t            loaded;
    litenpu_v6_constants_header_t  constants_meta;
    const uint8_t                 *pkg_blob;       /* Owned copy or borrowed caller blob */
    uint8_t                       *owned_blob;     /* Non-NULL only when copy_pkg_blob */
    size_t                         pkg_bytes;
    litenpu_core_caps_t            caps;           /* Selected matching core capabilities */
    uint32_t                       core_id;        /* Selected core index */
    uint32_t                       preferred_core;  /* Model-config preference (`CORE_ANY` allowed) */
    lp_load_diag_t                 load_diag;      /* Last load/admission diagnostic (success or failure) */
    uint32_t                       num_inputs;
    uint32_t                       num_outputs;
    litenpu_io_info_t             *inputs;
    litenpu_io_info_t             *outputs;
    litenpu_io_info_t              static_inputs[LITENPU_RT_MAX_STATIC_IO];
    litenpu_io_info_t              static_outputs[LITENPU_RT_MAX_STATIC_IO];
    bool                           io_heap_allocated;
    uint32_t                       slot_count;     /* All plan buffer slots (model + workspace) */
    uint64_t                       onchip_required_bytes;
    uint64_t                       model_bo_required_bytes; /* Sum of aligned model BOs */
    uint64_t                       load_available_bytes;    /* Device free bytes at admission snapshot */
    litenpu_rt_slot_t              slots_static[LITENPU_RT_MAX_SLOTS];
    litenpu_rt_slot_t             *slots_dyn;
    bool                           slots_heap_allocated;
    int32_t                        plan_cache_pool_slot;   /* Static plan-cache pool slot or -1 */
    bool                           plan_cache_heap_allocated; /* Plan cache via host hooks */
    /*
     * Optional model-owned shared baked templates for address-free width-32
     * plans without ONCHIP slots (static no-host profile). Read-only after
     * attach; all contexts of the model borrow the same relocated descriptor
     * bytes and supply per-context base addresses through scheduler bindings.
     */
    const uint8_t                 *shared_templates;
    uint32_t                       shared_templates_bytes;
    int32_t                        shared_templates_pool_slot;
    uint8_t                        shared_templates_state;
    bool                           initialized;
} litenpu_rt_model_t;

/* Runtime Workspace Configuration & Context-Owned Workspace ------------------------------------ */

typedef struct {
    uint32_t preferred_core;       /* `LITENPU_CORE_ANY` -> derive from model preference/selection */
    uint64_t scratch_bytes;        /* 0 -> model templates_bytes */
    void    *static_scratch_buf;   /* Optional caller-owned template/scratch storage */
    size_t   static_scratch_bytes; /* Capacity of `static_scratch_buf` */
    bool     allow_onchip_ddr_fallback; /* true: map planned ONCHIP workspace to DDR ARENA when per-core ONCHIP is full */
    bool     force_ddr_workspace;  /* true: map planned ONCHIP workspace to DDR ARENA even when per-core ONCHIP is free (host CPU / FORCE_CPU) */
    /*
     * Caller/owner-owned per-workspace sync sidecar storage (no heap allocation).
     * Required for `litenpu_rt_workspace_init()`/`reinit()`; `workspace_create()`
     * allocates the workspace and sidecar together in its single host block and
     * binds it automatically.
     */
    litenpu_rt_sync_state_t *sync_state;
    lp_load_diag_t *diag_out;      /* Optional diagnostic copy on create/init */
} litenpu_rt_workspace_cfg_t;

/*
 * Explicit workspace BO lifecycle states.  A workspace is normally `READY`;
 * if an owned slot/extra BO is released, reclaimed, reused or mismatched, the
 * workspace transitions to `INVALIDATED` (recoverable, never permanently
 * latched).  The next workspace use attempts a transactional recovery under
 * the device admission lock: still-live owned BOs are preserved, missing/dead
 * slots (and mixed-fallback subview pairs) are reallocated/rebuilt with fresh
 * generations (and a fresh ONCHIP owner token/epoch when an ONCHIP owner
 * incarnation is restored), and the lifecycle returns to `READY`.  Admission
 * or pin failures (NO_MEM/ARENA_TOO_SMALL/POOL_EXHAUSTED/BUSY) leave the
 * workspace in `INVALIDATED` with a structured diagnostic so a later call can
 * retry and recover without leaks or double-free.
 */
typedef enum {
    LITENPU_RT_WS_STATE_READY         = 0, /* Owned BOs validated; normal hot path */
    LITENPU_RT_WS_STATE_INVALIDATED   = 1, /* Recoverable invalidated state; retry recovery */
    LITENPU_RT_WS_STATE_UNINITIALIZED = 2  /* Accessor-only: storage not initialized */
} litenpu_rt_workspace_state_t;

typedef struct litenpu_rt_workspace {
    litenpu_device_t   *dev;
    litenpu_rt_model_t *model;
    uint32_t            preferred_core;
    uint32_t            core_id;            /* Affinity-bound selected core */
    litenpu_core_caps_t caps;               /* Selected core capabilities */
    uint32_t            slot_count;         /* Mirrors `model->slot_count` */
    uint32_t            bo_epoch_seen;      /* Device BO mutation epoch of last full stale scan */
    uint64_t            required_bytes;     /* Sum of aligned workspace-owned BOs (device + on-chip) */
    uint64_t            available_bytes;    /* Device `mem_free_bytes` at admission */
    uint64_t            onchip_required_bytes;  /* Per-context per-core ONCHIP requirement */
    uint64_t            onchip_available_bytes; /* Selected-core ONCHIP bytes free before admission */
    uint64_t            device_required_bytes;  /* Aligned non-ONCHIP workspace BO bytes charged to device */
    uint64_t            onchip_reserved_bytes;  /* Actual 64B-aligned ONCHIP bytes allocated on core */
    uint64_t            onchip_remaining_bytes; /* Selected-core ONCHIP bytes free after admission */
    uint64_t            onchip_fallback_bytes;  /* ONCHIP reservation bytes redirected to DDR fallback */
    uint64_t            onchip_fallback_slot_bytes; /* Per-slot DDR fallback/slice reservation base */
    uint32_t            onchip_fallback_mask;   /* Bitmask of workspace slots mapped to DDR fallback */
    uint8_t             onchip_ddr_fallback;    /* 1 when planned ONCHIP slot(s) fell back to DDR ARENA */
    uint8_t             onchip_extra_skipped;   /* 1 when unmapped ONCHIP reservation was skipped */
    uint8_t             allow_onchip_ddr_fallback; /* Workspace admitted with ONCHIP->DDR fallback permitted */
    litenpu_bo_t       *onchip_extra_bo;    /* Optional reservation BO when requirement has no mapped slot */
    uint32_t            onchip_extra_generation; /* `onchip_extra_bo->generation` captured at admission */
    uint8_t            *scratch;            /* Host template-copy/scratch buffer */
    size_t              scratch_bytes;      /* Scratch capacity */
    size_t              scratch_required_bytes;
    bool                scratch_heap_allocated;
    bool                bo_epoch_valid;     /* `bo_epoch_seen` holds a completed scan epoch */
    uint8_t             lifecycle_state;    /* `litenpu_rt_workspace_state_t` (READY / INVALIDATED) */
    uint8_t             lifecycle_reserved; /* Explicit padding preserved from former bool layout */
    uint32_t            onchip_owner_id;    /* Device-unique ONCHIP workspace owner token (`0` until claim) */
    lp_load_diag_t      diag;               /* Last admission/operation diagnostic */
    litenpu_rt_slot_t   slots_static[LITENPU_RT_MAX_SLOTS];
    litenpu_rt_slot_t  *slots_dyn;
    bool                slots_heap_allocated;
    bool                initialized;
    uint16_t            onchip_owner_epoch; /* Owner incarnation epoch captured on allocated ONCHIP BOs */
    /*
     * Per-workspace sync cache/binding sidecar (runtime/workspace-owner owned,
     * external to this struct). The executor receives this pointer explicitly.
     */
    litenpu_rt_sync_state_t *sync_state;
} litenpu_rt_workspace_t;

/* Model Load / Destroy / Metadata -------------------------------------------------------------- */

void litenpu_rt_model_cfg_init_default(litenpu_rt_model_cfg_t *cfg);

/*
 * Load/validate a v6 model into caller-owned `rt` storage:
 *   - validates package/geometry/features and selects a matching core
 *     (`litenpu_drv_v6_validate_for_device()`);
 *   - parses LCP2 CONSTANTS metadata and V6IoRecord IO arrays;
 *   - optionally copies the package blob;
 *   - under the per-device admission lock, re-checks immutable model memory
 *     admission, allocates/fills model-owned BOs for WEIGHTS/CONSTANT slots,
 *     and syncs them `LITENPU_SYNC_TO_DEV`;
 *   - atomically rolls back every partial allocation/BO on failure and keeps
 *     the last `lp_load_diag_t` available via `litenpu_rt_model_get_diag()`.
 * Concurrent model loads/workspace admissions on one device are serialized so
 * the admission check, all BO allocations, and failure rollback are atomic.
 * Host allocations/callbacks execute outside the admission lock.
 * `cfg == NULL` uses `preferred_core = LITENPU_CORE_ANY` and
 * `copy_pkg_blob = (dev->hooks.host_alloc != NULL)`.
 */
int  litenpu_rt_model_init(
    litenpu_rt_model_t             *rt,
    litenpu_device_t               *dev,
    const void                     *pkg_blob,
    size_t                          pkg_bytes,
    const litenpu_rt_model_cfg_t   *cfg);

/*
 * Optionally bake one immutable relocated template copy owned by the model
 * (shared by all its contexts/runners) when the plan uses only width-32
 * relocations and no ONCHIP slot. Static no-host profile claims a
 * `LITENPU_POOL_MODEL_TEMPLATES` slot; when unavailable/ineligible this is a
 * no-op and runners fall back to per-runner descriptor/stream buffers.
 */
int  litenpu_rt_model_attach_shared_templates(litenpu_rt_model_t *rt);

void litenpu_rt_model_fini(litenpu_rt_model_t *rt);

const lp_load_diag_t   *litenpu_rt_model_get_diag(const litenpu_rt_model_t *rt);
const lp_loaded_package_t *litenpu_rt_model_get_loaded(const litenpu_rt_model_t *rt);
int  litenpu_rt_model_get_header(const litenpu_rt_model_t *rt, lp_pkg_v6_header_t *hdr_out);
uint32_t litenpu_rt_model_num_inputs(const litenpu_rt_model_t *rt);
uint32_t litenpu_rt_model_num_outputs(const litenpu_rt_model_t *rt);
int  litenpu_rt_model_get_input_info(
    const litenpu_rt_model_t *rt,
    uint32_t                  idx,
    litenpu_io_info_t        *info_out);
int  litenpu_rt_model_get_output_info(
    const litenpu_rt_model_t *rt,
    uint32_t                  idx,
    litenpu_io_info_t        *info_out);
int  litenpu_rt_model_get_info(
    const litenpu_rt_model_t *rt,
    litenpu_rt_model_info_t  *info_out);

/*
 * Narrow read-only model accessors (P6.S2 ownership API). Non-owner code
 * must not dereference fields of `litenpu_rt_model_t` directly; these
 * accessors expose immutable views/copies with the same NULL-safe semantics
 * as the existing model metadata getters.
 */
bool     litenpu_rt_model_is_initialized(const litenpu_rt_model_t *rt);
litenpu_device_t *litenpu_rt_model_get_device(const litenpu_rt_model_t *rt);
const litenpu_v6_constants_header_t *litenpu_rt_model_get_constants_meta(
    const litenpu_rt_model_t *rt);
const uint8_t *litenpu_rt_model_get_pkg_blob(const litenpu_rt_model_t *rt);
size_t   litenpu_rt_model_get_pkg_bytes(const litenpu_rt_model_t *rt);
const litenpu_core_caps_t *litenpu_rt_model_get_caps(
    const litenpu_rt_model_t *rt);
uint32_t litenpu_rt_model_get_core_id(const litenpu_rt_model_t *rt);
uint32_t litenpu_rt_model_get_preferred_core(const litenpu_rt_model_t *rt);
const litenpu_io_info_t *litenpu_rt_model_get_inputs(
    const litenpu_rt_model_t *rt);
const litenpu_io_info_t *litenpu_rt_model_get_outputs(
    const litenpu_rt_model_t *rt);
uint64_t litenpu_rt_model_get_onchip_required_bytes(
    const litenpu_rt_model_t *rt);
uint64_t litenpu_rt_model_get_model_bo_required_bytes(
    const litenpu_rt_model_t *rt);
bool     litenpu_rt_model_has_borrowed_bos(
    const litenpu_rt_model_t *rt);
uint64_t litenpu_rt_model_get_load_available_bytes(
    const litenpu_rt_model_t *rt);
const uint8_t *litenpu_rt_model_get_shared_templates(
    const litenpu_rt_model_t *rt);
uint32_t litenpu_rt_model_get_shared_templates_bytes(
    const litenpu_rt_model_t *rt);
int32_t  litenpu_rt_model_get_shared_templates_pool_slot(
    const litenpu_rt_model_t *rt);
uint8_t  litenpu_rt_model_get_shared_templates_state(
    const litenpu_rt_model_t *rt);
const struct litenpu_plan_cache *litenpu_rt_model_get_plan_cache(
    const litenpu_rt_model_t *rt);
int32_t  litenpu_rt_model_get_plan_cache_pool_slot(
    const litenpu_rt_model_t *rt);
bool     litenpu_rt_model_get_plan_cache_heap_allocated(
    const litenpu_rt_model_t *rt);
/*
 * Narrow runtime-owned plan-cache attach/detach mutator used by the
 * plan-cache module (`litenpu_plan_cache.c`) to publish/clear the immutable
 * cache view and its allocation metadata atomically through one owner call.
 */
void     litenpu_rt_model_set_plan_cache(
    litenpu_rt_model_t              *rt,
    const struct litenpu_plan_cache *cache,
    int32_t                          pool_slot,
    bool                             heap_allocated);

/* Slot metadata / ownership helpers ------------------------------------------------------------- */

/* Canonical 6-slot space map; extra slots map deterministically by owner class. */
uint8_t litenpu_rt_slot_space_id(uint32_t slot, uint8_t owner_class);
/* Layout-aware slot mapping: ONCHIP-layout slots resolve to `SPACE_ONCHIP`, else canonical map. */
uint8_t litenpu_rt_slot_effective_space_id(
    uint32_t slot,
    uint8_t  owner_class,
    bool     layout_onchip);
bool    litenpu_rt_owner_is_model_owned(uint8_t owner_class);
uint32_t litenpu_rt_model_slot_count(const litenpu_rt_model_t *rt);
const litenpu_rt_slot_t *litenpu_rt_model_get_slot(
    const litenpu_rt_model_t *rt,
    uint32_t                  slot);

/* Workspace Init/Create/Destroy & Admission ----------------------------------------------------- */

void litenpu_rt_workspace_cfg_init_default(litenpu_rt_workspace_cfg_t *cfg);

/*
 * Initialize workspace in caller-owned storage. Selects/validates the context
 * core against model geometry/features and per-core cumulative ONCHIP budget
 * (explicit `preferred_core` is a hard affinity; `CORE_ANY` chooses a compatible
 * core deterministically with fallback across compatible cores for ONCHIP plans),
 * checks workspace device memory admission (`NO_MEM` with required/available) and
 * allocates non-model-owned slot BOs under the per-device admission lock (DDR via
 * `litenpu_bo_alloc`, ONCHIP layouts via per-core `litenpu_onchip_alloc`), plus host
 * scratch outside the lock (caller static buffer or `host_alloc`). ONCHIP failure
 * returns deterministic `ARENA_TOO_SMALL` with required/available on-chip bytes;
 * all partial allocations are rolled back. Diagnostic is stored in `ws->diag` /
 * optional `cfg->diag_out`. `cfg->sync_state` must point to caller/owner-owned
 * per-workspace sync sidecar storage for direct `init` calls (no heap);
 * `workspace_create()` allocates workspace + sidecar in one host block.
 */
int  litenpu_rt_workspace_init(
    litenpu_rt_workspace_t              *ws,
    litenpu_device_t                    *dev,
    litenpu_rt_model_t                  *model,
    const litenpu_rt_workspace_cfg_t    *cfg);

int  litenpu_rt_workspace_create(
    litenpu_device_t                    *dev,
    litenpu_rt_model_t                  *model,
    const litenpu_rt_workspace_cfg_t    *cfg,
    litenpu_rt_workspace_t             **ws_out);

int  litenpu_rt_workspace_create_ex(
    litenpu_device_t                    *dev,
    litenpu_rt_model_t                  *model,
    const litenpu_rt_workspace_cfg_t    *cfg,
    litenpu_rt_workspace_t             **ws_out,
    lp_load_diag_t                      *diag_out);

void litenpu_rt_workspace_fini(litenpu_rt_workspace_t *ws);
void litenpu_rt_workspace_destroy(litenpu_rt_workspace_t *ws);

/*
 * Grow every non-model-owned, non-ONCHIP workspace BO so that it contains
 * `slices` disjoint copies of its original per-slot logical region, each
 * aligned to `LITENPU_PAD64(base_slot_bytes)`:
 *   offset(item) = item * LITENPU_PAD64(plan_size_bytes * copies)
 * BO count is unchanged (existing workspace-owned BO metadata slots are
 * replaced; old roots are freed after all new allocations succeed). Admission
 * is serialized under the device admission lock and is transactional: if any
 * allocation or the memory-capacity check fails, all newly allocated BOs are
 * freed and the workspace is left unchanged. Calls for an already-sufficient
 * slice count are a no-op. Slot counts above `LITENPU_RT_MAX_SLOTS` or a
 * request of 0 return `INVALID_ARG`; `slices == 1` is a no-op.
 */
int litenpu_rt_workspace_grow_slices(litenpu_rt_workspace_t *ws, uint32_t slices);
uint32_t litenpu_rt_workspace_mutation_generation(
    const litenpu_rt_workspace_t *ws);
/* Linked per-workspace sync sidecar accessors (NULL for uninitialized/NULL). */
litenpu_rt_sync_state_t *litenpu_rt_workspace_sync_state(
    litenpu_rt_workspace_t *ws);
const litenpu_rt_sync_state_t *litenpu_rt_workspace_sync_state_const(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_sync_bind_version(
    const litenpu_rt_workspace_t *ws);

/*
 * Narrow sync sidecar accessors/mutators (P6.S2 ownership API; the workspace
 * links a caller-owned `litenpu_rt_sync_state_t` sidecar). Non-owner code
 * reads scalar state through the const accessors and mutates the memoized
 * cache/ranges only through the targeted mutators below.
 */
uint32_t litenpu_rt_sync_state_bind_version(
    const litenpu_rt_sync_state_t *sync);
uint32_t litenpu_rt_sync_state_mutation_generation(
    const litenpu_rt_sync_state_t *sync);
uint32_t litenpu_rt_sync_state_cache_bind_version(
    const litenpu_rt_sync_state_t *sync);
uint32_t litenpu_rt_sync_state_range_used(
    const litenpu_rt_sync_state_t *sync);
uint32_t litenpu_rt_sync_state_bind_slot_count(
    const litenpu_rt_sync_state_t *sync);
bool     litenpu_rt_sync_state_bind_valid(
    const litenpu_rt_sync_state_t *sync);
uint32_t litenpu_rt_sync_state_bind_epoch_seen(
    const litenpu_rt_sync_state_t *sync);
bool     litenpu_rt_sync_state_bind_epoch_valid(
    const litenpu_rt_sync_state_t *sync);
const litenpu_bo_t *litenpu_rt_sync_state_slot_bo(
    const litenpu_rt_sync_state_t *sync,
    uint32_t                       slot);
uint32_t litenpu_rt_sync_state_slot_generation(
    const litenpu_rt_sync_state_t *sync,
    uint32_t                       slot);
/* Const views of the bounded sync cache entry/range arrays (NULL-safe). */
const litenpu_sync_cache_entry_t *litenpu_rt_sync_state_cache_entries_const(
    const litenpu_rt_sync_state_t *sync);
const litenpu_sync_cache_range_t *litenpu_rt_sync_state_ranges_const(
    const litenpu_rt_sync_state_t *sync);
/*
 * Targeted cache/range mutators used by the stateless executor schedule
 * recorder/replay path (identical semantics to the previous inline field
 * updates: prepare resets the cache on a bind-version change; reserve
 * prepares, finds a free entry or resets the cache when full, clears the
 * selected entry and returns its index and current range start; entry store
 * copies one entry; entry invalidate clears its valid flag; range store
 * copies one range; set_range_used updates the append cursor; set_bind_valid
 * clears/restores the binding snapshot validity flag).
 */
void     litenpu_rt_sync_state_cache_prepare(litenpu_rt_sync_state_t *sync);
bool     litenpu_rt_sync_state_cache_reserve(
    litenpu_rt_sync_state_t *sync,
    uint32_t                *entry_index_out,
    uint32_t                *range_start_out);
void     litenpu_rt_sync_state_cache_entry_store(
    litenpu_rt_sync_state_t          *sync,
    uint32_t                          entry_index,
    const litenpu_sync_cache_entry_t *entry);
void     litenpu_rt_sync_state_cache_entry_invalidate(
    litenpu_rt_sync_state_t *sync,
    uint32_t                 entry_index);
void     litenpu_rt_sync_state_range_store(
    litenpu_rt_sync_state_t          *sync,
    uint32_t                          range_index,
    const litenpu_sync_cache_range_t *range);
void     litenpu_rt_sync_state_set_range_used(
    litenpu_rt_sync_state_t *sync,
    uint32_t                 range_used);
void     litenpu_rt_sync_state_set_bind_valid(
    litenpu_rt_sync_state_t *sync,
    bool                     bind_valid);

/*
 * Workspace BO lifecycle recovery / reinitialization (internal runtime API).
 *
 * `litenpu_rt_workspace_state()` reports `READY`, `INVALIDATED` (owned BOs
 * lost/reclaimed/mismatched; recovery pending/retryable) or `UNINITIALIZED`.
 * Normal workspace entry points (`sync_begin`, slot/binding/template lookup,
 * grow) automatically attempt recovery when they observe an invalidated BO;
 * recovery failure returns the structured diagnostic code (`NO_MEM`,
 * `ARENA_TOO_SMALL`, `POOL_EXHAUSTED`, `BUSY`, ...) and leaves the workspace
 * in `INVALIDATED` so the next call retries.
 *
 * `litenpu_rt_workspace_recover()` explicitly runs the same transactional
 * recovery even for a `READY` workspace (for example to replace a still-live
 * workspace ONCHIP BO explicitly detached to `RELEASED`/`ABANDONED`; returns
 * `LITENPU_ERR_BUSY` without mutation while any affected BO is pinned).
 *
 * `litenpu_rt_workspace_reinit()` releases the current workspace resources
 * (atomically refusing with `LITENPU_ERR_BUSY` if a BO is pinned/referenced)
 * and runs a fresh admission in the same storage.  On admission failure the
 * workspace is left cleanly uninitialized with its diagnostic (no leaked BOs
 * or host storage) and can be initialized/reinitialized again.
 */
litenpu_rt_workspace_state_t litenpu_rt_workspace_state(
    const litenpu_rt_workspace_t *ws);
int litenpu_rt_workspace_recover(litenpu_rt_workspace_t *ws);
int litenpu_rt_workspace_reinit(
    litenpu_rt_workspace_t           *ws,
    litenpu_device_t                 *dev,
    litenpu_rt_model_t               *model,
    const litenpu_rt_workspace_cfg_t *cfg);

const lp_load_diag_t *litenpu_rt_workspace_get_diag(const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_required_bytes(const litenpu_rt_workspace_t *ws);
const litenpu_rt_slot_t *litenpu_rt_workspace_get_slot(
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot);

/*
 * Narrow read-only workspace accessors (P6.S2 ownership API). Lifecycle state
 * is available as either the public enum (`litenpu_rt_workspace_state()`) or
 * the raw stored lifecycle byte (`get_lifecycle_state()`); the existing
 * `required_bytes()`, `get_diag()` and sync_state() accessors remain canonical.
 */
bool     litenpu_rt_workspace_is_initialized(const litenpu_rt_workspace_t *ws);
uint8_t  litenpu_rt_workspace_get_lifecycle_state(
    const litenpu_rt_workspace_t *ws);
litenpu_device_t *litenpu_rt_workspace_get_device(
    const litenpu_rt_workspace_t *ws);
litenpu_rt_model_t *litenpu_rt_workspace_get_model(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_preferred_core(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_core_id(
    const litenpu_rt_workspace_t *ws);
const litenpu_core_caps_t *litenpu_rt_workspace_get_caps(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_slot_count(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_available_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_onchip_required_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_onchip_available_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_device_required_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_onchip_reserved_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_onchip_remaining_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_onchip_fallback_bytes(
    const litenpu_rt_workspace_t *ws);
uint64_t litenpu_rt_workspace_get_onchip_fallback_slot_bytes(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_onchip_fallback_mask(
    const litenpu_rt_workspace_t *ws);
uint8_t  litenpu_rt_workspace_get_onchip_ddr_fallback(
    const litenpu_rt_workspace_t *ws);
uint8_t  litenpu_rt_workspace_get_onchip_extra_skipped(
    const litenpu_rt_workspace_t *ws);
uint8_t  litenpu_rt_workspace_get_allow_onchip_ddr_fallback(
    const litenpu_rt_workspace_t *ws);
const litenpu_bo_t *litenpu_rt_workspace_get_onchip_extra_bo(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_onchip_extra_generation(
    const litenpu_rt_workspace_t *ws);
uint8_t *litenpu_rt_workspace_get_scratch(
    const litenpu_rt_workspace_t *ws);
size_t   litenpu_rt_workspace_get_scratch_bytes(
    const litenpu_rt_workspace_t *ws);
size_t   litenpu_rt_workspace_get_scratch_required_bytes(
    const litenpu_rt_workspace_t *ws);
bool     litenpu_rt_workspace_get_scratch_heap_allocated(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_bo_epoch_seen(
    const litenpu_rt_workspace_t *ws);
bool     litenpu_rt_workspace_get_bo_epoch_valid(
    const litenpu_rt_workspace_t *ws);
uint32_t litenpu_rt_workspace_get_onchip_owner_id(
    const litenpu_rt_workspace_t *ws);
uint16_t litenpu_rt_workspace_get_onchip_owner_epoch(
    const litenpu_rt_workspace_t *ws);

void litenpu_rt_slot_overrides_init(litenpu_rt_slot_overrides_t *overrides);
bool litenpu_rt_slot_overrides_any(const litenpu_rt_slot_overrides_t *overrides);
uint64_t litenpu_rt_slot_override_offset(
    const litenpu_rt_slot_overrides_t *overrides,
    uint32_t                           slot);

/*
 * Operation-entry workspace lifecycle/generation check: performs the memoized
 * workspace BO validation once (attempting transactional lifecycle recovery
 * for invalidated/lost workspace-owned BOs), refreshes the non-model slot BO
 * binding snapshot when the device BO mutation epoch changed, and bumps
 * `sync_bind_version` whenever any slot binding/generation changed. Returns
 * true when the workspace is initialized, healthy (or just recovered) and safe
 * for unchecked per-slot lookups for the remainder of the operation; on
 * recoverable recovery failure (`BUSY`/`NO_MEM`/`ARENA_TOO_SMALL`/...) returns
 * false with `ws->diag` populated and the next call retrying recovery.
 */
bool litenpu_rt_workspace_sync_begin(const litenpu_rt_workspace_t *ws);

/* Checked-generation slot lookup for an already validated workspace (no stale scan). */
litenpu_bo_t *litenpu_rt_workspace_slot_bo_checked(
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot);

/* Unified slot BO/host/address lookup across model and workspace ownership. */
litenpu_bo_t *litenpu_rt_slot_bo(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot);

/* Override-aware slot BO lookup; NULL `overrides` is identical to `litenpu_rt_slot_bo`. */
litenpu_bo_t *litenpu_rt_slot_bo_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    uint32_t                              slot,
    const litenpu_rt_slot_overrides_t    *overrides);
/*
 * Fast override-aware lookup using an operation-entry `ws_ok` validation
 * result from `litenpu_rt_workspace_sync_begin()` (avoids per-lookup stale
 * scans while preserving stale-workspace NULL semantics).
 */
litenpu_bo_t *litenpu_rt_slot_bo_ex_checked(
    const litenpu_rt_model_t          *model,
    const litenpu_rt_workspace_t      *ws,
    uint32_t                           slot,
    const litenpu_rt_slot_overrides_t *overrides,
    bool                               ws_ok);

/* Slot Binding Extraction, Binding Table, Relocated Templates ----------------------------------- */

int litenpu_rt_workspace_get_slot_binding(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t                      slot,
    lp_slot_binding_t            *out);
int litenpu_rt_workspace_get_slot_binding_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    uint32_t                              slot,
    const litenpu_rt_slot_overrides_t    *overrides,
    lp_slot_binding_t                    *out);
/*
 * Checked-generation variant for operations that already validated the
 * workspace once (`litenpu_rt_workspace_sync_begin()`). Avoids repeating the
 * workspace stale scan and public test counter lookup for each slot.
 */
int litenpu_rt_workspace_get_slot_binding_ex_checked(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    uint32_t                              slot,
    const litenpu_rt_slot_overrides_t    *overrides,
    bool                                  ws_ok,
    lp_slot_binding_t                    *out);

/*
 * Build `model->slot_count` per-slot bindings in canonical slot order:
 *   valid = (slot BO != NULL), space_id = mapped slot space,
 *   base_addr64 = BO dev_addr, window_offset = 0.
 * Capacity must be >= `model->slot_count` (`LITENPU_ERR_BOUNDS` otherwise).
 */
int litenpu_rt_workspace_get_slot_bindings_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    lp_slot_binding_t                    *out_bindings,
    uint32_t                              binding_capacity,
    uint32_t                             *binding_count_out);

/*
 * Build scheduler `litenpu_binding_table_t` from valid slot BOs via
 * `litenpu_binding_set_bo()` (BO-backed binding) for each bindable space 0..6.
 */
int litenpu_rt_workspace_build_binding_table(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_binding_table_t      *bt_out);
int litenpu_rt_workspace_build_binding_table_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    litenpu_binding_table_t              *bt_out);

/*
 * Copy `model->loaded.templates_raw` into `out_bytes` (or workspace scratch when
 * `out_bytes == NULL`) and patch all relocations via `lp_binding_apply_relocs()`
 * using the per-slot bindings.
 *
 * `out_len`: when `out_bytes != NULL`, required non-NULL in/out pointer; on entry
 * a non-zero value is treated as buffer capacity (too small -> `LITENPU_ERR_BOUNDS`)
 * and zero is accepted as "caller buffer sized to model templates"; on return
 * `*out_len` is always the template byte length. When `out_bytes == NULL`,
 * `out_len` is optional and receives the template byte length.
 */
int litenpu_rt_workspace_prepare_templates(
    const litenpu_rt_model_t     *model,
    litenpu_rt_workspace_t       *ws,
    uint8_t                      *out_bytes,
    uint32_t                     *out_len);
int litenpu_rt_workspace_prepare_templates_ex(
    const litenpu_rt_model_t             *model,
    litenpu_rt_workspace_t               *ws,
    const litenpu_rt_slot_overrides_t    *overrides,
    uint8_t                              *out_bytes,
    uint32_t                             *out_len);

/* Coalesced Hot-Path Read-Only Snapshot Accessors ---------------------------------------------- */
/*
 * P6.S2 performance fast paths: non-owner hot code may read the frequently
 * combined binding fields through one runtime-owned read-only snapshot/predicate
 * call instead of many individual narrow accessors. All fields are by-value
 * copies into caller-owned stack storage; no mutable state is exposed and the
 * runtime owner remains the only module reading struct fields directly.
 */
typedef struct litenpu_rt_hot_view {
    const lp_loaded_package_t      *loaded;
    litenpu_device_t               *device;
    const litenpu_rt_model_t       *workspace_model;
    litenpu_rt_sync_state_t        *sync;
    uint32_t                        model_slot_count;
    uint32_t                        workspace_slot_count;
    uint32_t                        workspace_core_id;
    uint32_t                        sync_mutation_generation;
    uint32_t                        sync_bind_version;
    uint8_t                         model_initialized;
    uint8_t                         workspace_initialized;
} litenpu_rt_hot_view_t;

typedef struct litenpu_rt_batch_view {
    const litenpu_rt_model_t       *workspace_model;
    uint32_t                        slot_count;
    uint32_t                        workspace_slot_count;
    uint32_t                        mutation_generation;
    uint32_t                        onchip_fallback_mask;
    uint64_t                        onchip_fallback_slot_bytes;
    uint64_t                        onchip_fallback_bytes;
    uint8_t                         workspace_initialized;
    uint8_t                         onchip_ddr_fallback;
    uint8_t                         allow_onchip_ddr_fallback;
} litenpu_rt_batch_view_t;

typedef struct litenpu_rt_cache_ws_view {
    const litenpu_rt_model_t       *workspace_model;
    uint32_t                        workspace_slot_count;
    uint32_t                        model_slot_count;
    uint32_t                        sync_mutation_generation;
    uint8_t                         workspace_initialized;
} litenpu_rt_cache_ws_view_t;

typedef struct litenpu_rt_sync_cache_view {
    const litenpu_sync_cache_entry_t *entries;
    const litenpu_sync_cache_range_t *ranges;
    uint32_t                          bind_version;
} litenpu_rt_sync_cache_view_t;

/* Read-only model/workspace hot-path snapshot (NULL inputs leave fields zero). */
void litenpu_rt_hot_view_get(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_hot_view_t        *out);

/*
 * Combined hot-path snapshot + memoized binding-cache predicate: fills `out`
 * and returns true when `cache_valid` and the cached mutation/version/epoch
 * snapshot still match the live workspace/sidecar binding state.
 */
bool litenpu_rt_hot_view_get_bindings(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    bool                          cache_valid,
    uint32_t                      cached_mutation,
    uint32_t                      cached_version,
    uint32_t                      cached_bo_epoch,
    litenpu_rt_hot_view_t        *out);

/* Narrow initialized scratch view (replaces per-call scratch/bytes/initialized accessors). */
bool litenpu_rt_workspace_get_scratch_view(
    const litenpu_rt_workspace_t *ws,
    uint8_t                     **scratch_out,
    size_t                       *scratch_bytes_out);

/*
 * Combined workspace sync-begin + schedule-cache view preparation: performs the
 * exact `litenpu_rt_workspace_sync_begin()` validation and, when `out` is
 * non-NULL, fills the prepared sync cache view in one runtime-owned call.
 */
bool litenpu_rt_workspace_sync_begin_cache_view(
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_sync_state_t      *sync_state,
    litenpu_rt_sync_cache_view_t *out);

/* Combined workspace batch/slice signature and fallback-state snapshot. */
void litenpu_rt_workspace_batch_view_get(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_batch_view_t      *out);

/* Narrow workspace cache-key snapshot used by the runner hot-path cache sync. */
void litenpu_rt_cache_ws_view_get(
    const litenpu_rt_model_t     *model,
    const litenpu_rt_workspace_t *ws,
    litenpu_rt_cache_ws_view_t   *out);

/*
 * Fast-path cache binding predicate mirroring the runner's memoized
 * workspace-binding snapshot checks (composite of the individual accessors).
 */
bool litenpu_rt_workspace_bindings_cached_valid(
    const litenpu_rt_workspace_t *ws,
    uint32_t                      cached_mutation,
    uint32_t                      cached_version,
    uint32_t                      cached_bo_epoch);

/*
 * Perform the sync cache bind-version prepare step and return the cache entry
 * array, range array, and bind version snapshot in one call (exactly the
 * combined semantics of cache_prepare + cache_entries_const + ranges_const +
 * bind_version). `out` must be non-NULL; NULL sync leaves zeroed fields.
 */
void litenpu_rt_sync_state_cache_view(
    litenpu_rt_sync_state_t     *sync,
    litenpu_rt_sync_cache_view_t *out);

/* Session Bridge (defined in `litenpu_session.c`) ---------------------------------------------- */

struct litenpu_model;
litenpu_rt_model_t *litenpu_model_get_rt_model(const struct litenpu_model *model);

/* Optional test-only instrumentation counters (compiled out in production) --------------------- */

#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
extern uint32_t litenpu_test_runtime_workspace_sync_begin_calls;
extern uint32_t litenpu_test_runtime_stale_full_scans;
extern uint32_t litenpu_test_runtime_slot_bo_ex_calls;
#define LITENPU_TEST_RUNTIME_SYNC_INC(counter) \
    do { (counter) += 1u; } while (0)
#else
#define LITENPU_TEST_RUNTIME_SYNC_INC(counter) ((void)0)
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNTIME_H */
