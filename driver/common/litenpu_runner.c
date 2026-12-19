/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner (Phase 5 production path).
 * Built on the RT1 runtime model/workspace BO foundation (`litenpu_rt_model_t` /
 * `litenpu_rt_workspace_t`) and the mechanical serial execution-plan executor
 * (`litenpu_exec_run_sync`). Owns or borrows a validated runtime model, per-runner
 * workspace BOs, prepared relocated template copies (baked or per-run stream),
 * scheduler binding tables, sync execution, pure-HW single-segment async
 * submission, and static-offset batch BO execution.
 *
 * Zero OS/POSIX/libc headers, zero direct allocator calls, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runner_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_layout.h"
#include "litenpu_liveness.h"
#include "litenpu_range_sync.h"

/* IO Info Prepack / Storage Geometry Wrappers (approved `lp_layout_io_*` primitives) --------- */

bool litenpu_io_requires_prepack(const litenpu_io_info_t *info)
{
    return (info != NULL) &&
           (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE);
}

uint32_t litenpu_io_logical_channels(const litenpu_io_info_t *info)
{
    uint32_t ch = 0u;

    if (info == NULL ||
        lp_layout_io_logical_channels(info->ndim, info->shape,
                                       info->layout, &ch) != LITENPU_OK) {
        return 0u;
    }
    return ch;
}

int litenpu_io_logical_rows(const litenpu_io_info_t *info, uint32_t *rows_out)
{
    if (info == NULL || rows_out == NULL) {
        return -1;
    }
    if (lp_layout_io_logical_rows(info->ndim, info->shape, info->layout,
                                   rows_out) != LITENPU_OK) {
        return -1;
    }
    return 0;
}

int litenpu_io_storage_bytes(const litenpu_io_info_t *info, uint32_t *out_bytes)
{
    uint32_t storage = 0u;

    if (info == NULL || out_bytes == NULL) {
        return -1;
    }
    if (lp_layout_io_storage_bytes(info->prepack_kind, info->dtype,
                                    info->ndim, info->shape, info->layout,
                                    info->row_stride_bytes, info->byte_size,
                                    &storage) != LITENPU_OK) {
        return -1;
    }
    *out_bytes = storage;
    return 0;
}


/* Static Bare-Metal Pool Capacities ------------------------------------------------------------ */

#ifndef LITENPU_RUNNER_STATIC_MAX_IO
#define LITENPU_RUNNER_STATIC_MAX_IO     32u
#endif

#define LITENPU_RUNNER_DEFAULT_TIMEOUT_MS 5000u /* Device default timeout fallback */
#define LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS 20u /* Bounded destroy wait/poll slice */
#define LITENPU_RUNNER_GOPS_X100_MAX      LITENPU_RUNNER_U32_MAX
#define LITENPU_RUNNER_OUT_MASK_ONE       1u
#define LITENPU_RUNNER_OUT_MASK_ALL       UINT32_MAX
#define LITENPU_RUNNER_CRC32_INIT         0xFFFFFFFFu
#define LITENPU_RUNNER_CRC32_NIBBLE_MASK  0x0Fu
#define LITENPU_RUNNER_CRC32_NIBBLE_SHIFT 4u
#define LITENPU_RUNNER_SIG_SEED           14695981039346656037ULL
#define LITENPU_RUNNER_SIG_FNV_PRIME      1099511628211ULL
#define LITENPU_RUNNER_SIG_TAG_BAKED      1ULL
#define LITENPU_RUNNER_SIG_TAG_STREAM     2ULL
#define LITENPU_RUNNER_SLOT_INPUT         0u
#define LITENPU_RUNNER_SLOT_OUTPUT        5u
#define LITENPU_RUNNER_ROW_PAD_BYTE       0u
#define LITENPU_RUNNER_ASYNC_MAX_SLOTS    4u
#define LITENPU_RUNNER_ASYNC_MAGIC        0x4E504153u /* "NPAS" */
#define LITENPU_RUNNER_ASYNC_VERSION      1u

struct litenpu_runner {
    litenpu_device_t               *dev;
    litenpu_runner_cfg_t            cfg;
    litenpu_core_caps_t             caps;
    uint32_t                        effective_core;
    uint32_t                        num_cores;

    /* Runtime model: embedded owned storage (standalone) or borrowed model pointer. */
    litenpu_rt_model_t              rt_owned;
    litenpu_rt_model_t             *rt_model;
    bool                            owns_rt_model;
    bool                            rt_ready;

    /* Per-runner workspace: dynamically created on host/mock, embedded on static no-host. */
    litenpu_rt_workspace_t          ws_owned;
    /* Per-workspace sync sidecar owned alongside the static embedded workspace. */
    litenpu_rt_sync_state_t         ws_owned_sync;
    litenpu_rt_workspace_t         *ws;
    litenpu_rt_workspace_t         *ws_dyn;
    bool                            ws_dynamic;
    bool                            ws_ready;

    /* Scheduler binding table (BO-backed bindings for in-flight pinning). */
    litenpu_binding_table_t         bindings;
    litenpu_exec_plan_info_t        plan_info;

    /* Baked relocated template storage (`desc_buf`: caller static, heap, static pool,
     * or model-owned shared immutable templates). */
    litenpu_hw_tile_desc_t         *desc_buf;
    uint32_t                        desc_cap;
    bool                            desc_is_caller;
    bool                            desc_is_static;
    bool                            desc_is_model_shared; /* Borrowed read-only model template bytes */
    void                           *heap_descs;
    uint32_t                        baked_len;

    /* Per-run stream relocated template storage (distinct from desc_buf, no aliasing). */
    litenpu_hw_tile_desc_t         *stream_desc_buf;
    uint32_t                        stream_desc_cap;
    bool                            stream_is_static;
    void                           *heap_stream_descs;
    uint32_t                        stream_len;
    uint32_t                        stream_slice_stride; /* Descriptors per prepared-slot template slice */
    uint32_t                        stream_slice_count;  /* Number of disjoint template slices */

    /* Model/IO metadata (pointers into rt_model storage). */
    const litenpu_io_info_t        *inputs;
    const litenpu_io_info_t        *outputs;
    /* Per-IO immutable metadata caches (lazy first use, runner-owned). */
    ltr_io_cache_t                  io_cache_ins[LITENPU_RUNNER_STATIC_MAX_IO];
    ltr_io_cache_t                  io_cache_outs[LITENPU_RUNNER_STATIC_MAX_IO];
    uint32_t                        num_inputs;
    uint32_t                        num_outputs;
    uint32_t                        num_layers;
    uint32_t                        num_steps;
    uint32_t                        source_op_count;
    uint32_t                        hw_layers;
    uint32_t                        cpu_fallback_layers;
    uint32_t                        required_features;
    uint64_t                        total_arena_bytes;
    uint64_t                        total_onchip_bytes;
    uint64_t                        workspace_bytes;
    uint64_t                        model_resident_bytes;
    uint64_t                        onchip_required_bytes;
    lp_load_diag_t                  load_diag;
    const uint8_t                  *pkg_blob;

    /* Single active async request descriptors/destinations and BO pin bookkeeping. */
    litenpu_runner_in_t            *active_ins;
    litenpu_runner_out_t           *active_outs;
    litenpu_runner_in_t             static_active_ins[LITENPU_RUNNER_STATIC_MAX_IO];
    litenpu_runner_out_t            static_active_outs[LITENPU_RUNNER_STATIC_MAX_IO];
    void                           *heap_active_ins;
    void                           *heap_active_outs;
    uint32_t                        active_num_in;
    uint32_t                        active_num_out;
    uint32_t                        active_in_pinned;
    uint32_t                        active_out_pinned;

    bool                            async_active;
    bool                            async_submitted;
    bool                            active_sync_output_bo;
    litenpu_bo_t                   *active_direct_in_bo;
    litenpu_bo_t                   *active_direct_out_bo;
    litenpu_runner_io_copy_stats_t  io_stats;
    litenpu_cmd_graph_t             active_graph;
    /* Kernel-backend immutable per-segment graph handle cache (host-allocated via hooks). */
    litenpu_kernel_graph_entry_t   *kg_cache;
    litenpu_fence_t                 active_fence;
    uint32_t                        active_core_id;
    uint64_t                        active_t0_us;

    bool                            async_completed_valid;
    litenpu_fence_t                 async_completed_fence;
    litenpu_run_stats_t             async_completed_stats;
    int32_t                         async_completed_rc;

    int32_t                         static_slot;       /* Runner object pool slot */
    int32_t                         pool_desc_slot;    /* Baked descriptor pool block slot */
    int32_t                         pool_stream_slot;  /* Stream descriptor pool block slot */
    int32_t                         pool_scratch_slot; /* Static scratch pool block slot */
    bool                            owns_heap_runner;
    /* Non-kernel multi-slot async state in per-runner workspace scratch. */
    uint32_t                        async_slot_cap;
    uint32_t                        async_arena_slots;
    uint32_t                        batch_requested_slices;
    uint8_t                         async_state_ready;
    uint8_t                         has_width64_reloc;
    /* Immutable batch-layout admission result cached once at init (avoids
     * rescanning every relocation on each batch-state lookup). */
    size_t                          batch_state_bytes_cached;
    uint8_t                         batch_supported_cached;
    uint8_t                         batch_support_ready;
    /* Cached static workspace-binding template signature (invalidated by
     * workspace mutation generation / device BO epoch changes). */
    uint64_t                        baked_sig_cached;
    uint32_t                        baked_sig_mutation;
    uint32_t                        baked_sig_bo_epoch;
    /* Cached runner->bindings workspace snapshot tracker (recovery/grow/reinit
     * aware; grouped to keep the runner struct size unchanged). */
    uint32_t                        bindings_cache_mutation;
    uint32_t                        bindings_cache_version;
    uint32_t                        bindings_cache_bo_epoch;
    uint8_t                         bindings_cache_valid;
    uint8_t                         baked_sig_valid;
    /* Direct hot-path anchors into the runner workspace scratch. */
    void                           *cache_fast;
    void                           *batch_state_fast;
};

LITENPU_STATIC_ASSERT(sizeof(struct litenpu_runner) <= LITENPU_POOL_RUNNER_SLOT_BYTES,
                      runner_fits_pool_slot);

/* Kernel Batch Group-Submission State (stored in the kg_cache host allocation tail) ------------ */
/*
 * `struct litenpu_runner` is exactly sized to the static runner pool slot, so the
 * bounded batch-item state and per-item workspace slice views live directly after
 * the existing `kg_cache` entries in the same one-time host allocation. Item
 * workspace views are lightweight `litenpu_bo_t` descriptors embedded in this
 * state: they point into disjoint offsets of the existing (grown) workspace BOs
 * and never consume additional BO metadata slots.
 */
typedef struct {
    litenpu_runner_in_t          *ins;
    litenpu_runner_out_t         *outs;
    litenpu_rt_slot_overrides_t   overrides;
    litenpu_binding_table_t       bindings;
    litenpu_cmd_graph_t           graph;
    litenpu_bo_t                 *direct_in_bo;
    litenpu_bo_t                 *direct_out_bo;
    uint32_t                      num_in;
    uint32_t                      num_out;
    uint32_t                      in_pinned;
    uint32_t                      out_pinned;
    uint64_t                      t0_us;
    uint8_t                       active;
    uint8_t                       sync_direct_out;
    uint8_t                       kg_entry_new;
    uint32_t                      kg_entry_idx;
} litenpu_runner_batch_item_t;

/*
 * Snapshot of the workspace roots/windows a batch synthetic slice-view cache
 * was built from. Synthetic slice BOs embed raw root dev/host addresses,
 * generations and shared-root parent pointers; any workspace grow/demotion/
 * fallback change invalidates the snapshot so views are rebuilt before reuse.
 */
typedef struct {
    litenpu_bo_t *slot_bo;
    litenpu_bo_t *root;
    const void   *host_ptr;
    const void   *owner_dev;
    uint64_t      dev_addr;
    uint64_t      size_bytes;
    uint64_t      sub_offset;
    uint64_t      base;
    uint64_t      stride;
    uint64_t      item_off;
    uint64_t      wss_bo_size;
    uint64_t      wss_alloc;
    uint64_t      wss_plan_size;
    uint32_t      root_generation;
    uint32_t      wss_bo_generation;
    uint32_t      copies;
    uint8_t       ms_owner_class;
    uint8_t       ms_space_id;
    uint8_t       ms_layout_onchip;
    uint8_t       wss_space_id;
    uint8_t       wss_reserved1;
    uint8_t       wss_layout_onchip;
    uint8_t       root_space_id;
    uint8_t       root_partition;
    uint8_t       root_slot_index;
    uint8_t       shared_parent;
    uint8_t       slice_active;
    uint8_t       pad;
} runner_batch_slice_slot_sig_t;

typedef struct {
    const litenpu_rt_model_t     *model;
    const litenpu_rt_workspace_t *ws;
    uint32_t                      ws_mutation_generation;
    uint32_t                      slot_count;
    uint32_t                      onchip_fallback_mask;
    uint64_t                      onchip_fallback_slot_bytes;
    uint64_t                      onchip_fallback_bytes;
    uint8_t                       onchip_ddr_fallback;
    uint8_t                       allow_onchip_ddr_fallback;
    uint8_t                       valid;
    uint8_t                       pad;
    runner_batch_slice_slot_sig_t slots[LITENPU_RT_MAX_SLOTS];
} runner_batch_slice_sig_t;

typedef struct {
    uint32_t                   slices_ready;
    uint32_t                   slices_achieved;
    uint32_t                   active_count;
    uint8_t                    batch_active;
    uint8_t                   *desc_base;
    uint32_t                   in_stride;
    uint32_t                   out_stride;
    uint32_t                   slice_dev_epoch;
    uint8_t                    slice_epoch_valid;
    uint8_t                    slice_pad[3];
    runner_batch_slice_sig_t   slice_sig;
    litenpu_bo_t               slice_bos[LITENPU_RUNNER_BATCH_MAX_ITEMS][LITENPU_RT_MAX_SLOTS];
    litenpu_runner_batch_item_t items[LITENPU_RUNNER_BATCH_MAX_ITEMS];
} litenpu_runner_batch_state_t;

/* Non-Kernel Multi-Slot Async State (stored in per-runner workspace scratch) ------------------- */
/*
 * Kept out of `struct litenpu_runner` (fixed static pool slot) by using each
 * runner's workspace scratch after the Stage 1 IO/liveness cache. Relocated
 * templates are stored separately in model-shared or runner descriptor/stream
 * buffers and are never staged in scratch. Hosted runners size the scratch
 * allocation for the maximum slot count; static bare-metal runners use the
 * fixed 20,480 B scratch pool block and fit as many slots as it holds (clamped
 * down, with slot 0 always available via the existing root workspace BOs).
 * Slots 1..N-1 use synthetic 64B-aligned workspace slice BO views; those views
 * carry no scheduler BO pin refs (`no_pin_mask`) and are kept alive by the
 * runner-owned workspace roots.
 */
typedef struct {
    litenpu_rt_slot_overrides_t overrides;
    litenpu_binding_table_t     bindings;
    litenpu_cmd_graph_t         graph;
    litenpu_runner_in_t        *ins;
    litenpu_runner_out_t       *outs;
    litenpu_bo_t               *direct_in_bo;
    litenpu_bo_t               *direct_out_bo;
    litenpu_fence_t             fence;
    litenpu_fence_t             completed_fence;
    litenpu_run_stats_t         completed_stats;
    uint64_t                    t0_us;
    uint32_t                    num_in;
    uint32_t                    num_out;
    uint32_t                    in_pinned;
    uint32_t                    out_pinned;
    uint32_t                    core_id;
    int32_t                     completed_rc;
    uint8_t                     active;
    uint8_t                     submitted;
    uint8_t                     sync_direct_out;
    uint8_t                     completed_valid;
    uint8_t                     kg_entry_new;
    uint32_t                    kg_entry_idx;
} runner_async_slot_state_t;

typedef struct {
    uint32_t                     magic;
    uint32_t                     version;
    uint32_t                     slot_cap;
    uint32_t                     slot_stride;
    uint32_t                     slice_slot_count;
    uint32_t                     in_stride;
    uint32_t                     out_stride;
    uint32_t                     slice_ready;
    runner_async_slot_state_t   *slots;
    litenpu_bo_t                *slice_bos;
    uint8_t                     *desc_base;
    litenpu_bo_t                *slice_roots[LITENPU_RT_MAX_SLOTS];
} runner_async_hdr_t;

static uint32_t runner_kg_capacity(const litenpu_runner_t *r);
static bool     runner_has_multi_async(const litenpu_runner_t *r);
static void     runner_async_destroy_wait_multi(litenpu_runner_t *r);
static litenpu_runner_batch_state_t *runner_batch_state_get(litenpu_runner_t *r);
static bool     runner_batch_any_active(const litenpu_runner_t *r);
static void     runner_batch_invalidate_slices(litenpu_runner_t *r);

/* Inline Sidecar Accessors (hot-path wrappers over the linked sync state) ------------------------ */

static litenpu_rt_sync_state_t *runner_ws_sync_mut(
    litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->sync_state : NULL;
}

static const litenpu_rt_sync_state_t *runner_ws_sync_const(
    const litenpu_rt_workspace_t *ws)
{
    return (ws != NULL) ? ws->sync_state : NULL;
}

static uint32_t runner_ws_mutation_generation(
    const litenpu_rt_workspace_t *ws)
{
    const litenpu_rt_sync_state_t *sync = runner_ws_sync_const(ws);
    return (sync != NULL) ? sync->mutation_generation : 0u;
}

static uint32_t runner_ws_sync_bind_version(
    const litenpu_rt_workspace_t *ws)
{
    const litenpu_rt_sync_state_t *sync = runner_ws_sync_const(ws);
    return (sync != NULL) ? sync->bind_version : 0u;
}

/* Freestanding Host Allocation, String & Math Helpers ----------------------------------------- */

static void *runner_host_alloc(litenpu_device_t *dev, size_t size, size_t align)
{
    if (dev == NULL || dev->hooks.host_alloc == NULL || size == 0u) {
        return NULL;
    }
    return dev->hooks.host_alloc(dev->hooks.user_ctx, size, align);
}

static void runner_host_free(litenpu_device_t *dev, void *ptr)
{
    if (dev != NULL && dev->hooks.host_free != NULL && ptr != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ptr);
    }
}

static bool runner_has_host_alloc(const litenpu_device_t *dev)
{
    return (dev != NULL &&
            dev->hooks.host_alloc != NULL &&
            dev->hooks.host_free != NULL);
}

static bool runner_has_kernel_ops(const litenpu_device_t *dev)
{
    if (dev == NULL || dev->ops == NULL) {
        return false;
    }
    return litenpu_get_kernel_backend_ops(dev->ops) != NULL;
}

static uint64_t runner_now_us(const litenpu_device_t *dev)
{
    if (dev != NULL && dev->ops != NULL && dev->ops->now_us != NULL) {
        return dev->ops->now_us(dev->bctx);
    }
    return 0ULL;
}

static uint64_t runner_add_sat_u64(uint64_t a, uint64_t b)
{
    if (a > (UINT64_MAX - b)) {
        return UINT64_MAX;
    }
    return a + b;
}

static void runner_build_stats(
    const litenpu_runner_t *r,
    uint64_t                t0_us,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    uint64_t                logical_ops,
    uint64_t                padded_ops,
    litenpu_run_stats_t    *stats_out)
{
    uint64_t t1;
    uint64_t elapsed_us;
    uint64_t g100;

    if (stats_out == NULL) {
        return;
    }
    litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    t1 = runner_now_us(r->dev);
    elapsed_us = (t1 >= t0_us) ? (t1 - t0_us) : 0ULL;
    stats_out->elapsed_us          = elapsed_us;
    stats_out->hw_cycles           = hw_cyc;
    stats_out->stall_cycles        = stl_cyc;
    stats_out->logical_ops         = logical_ops;
    stats_out->padded_ops          = padded_ops;
    stats_out->total_layers        = r->plan_info.total_layers;
    stats_out->hw_layers           = r->plan_info.hw_layers;
    stats_out->cpu_fallback_layers = r->plan_info.cpu_fallback_layers;
    if (elapsed_us > 0ULL && logical_ops > 0ULL &&
        elapsed_us <= LITENPU_U64_DIV10_LIMIT) {
        g100 = ltr_udiv64(logical_ops, elapsed_us * 10ULL);
        stats_out->gops_x100 = (g100 > (uint64_t)LITENPU_RUNNER_GOPS_X100_MAX)
            ? LITENPU_RUNNER_GOPS_X100_MAX
            : (uint32_t)g100;
    }
}

static const uint32_t g_runner_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = LITENPU_RUNNER_CRC32_INIT;
    size_t   i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        uint8_t b = data[i];
        crc = (crc >> LITENPU_RUNNER_CRC32_NIBBLE_SHIFT) ^
              g_runner_crc32_nibble_tbl[(crc ^ b) & LITENPU_RUNNER_CRC32_NIBBLE_MASK];
        crc = (crc >> LITENPU_RUNNER_CRC32_NIBBLE_SHIFT) ^
              g_runner_crc32_nibble_tbl[(crc ^ (uint32_t)(b >> LITENPU_RUNNER_CRC32_NIBBLE_SHIFT)) &
                                        LITENPU_RUNNER_CRC32_NIBBLE_MASK];
    }
    return ~crc;
}

/* Template-Content Generation Signatures (for kernel graph key CRC caching) -------------------- */

static uint64_t runner_sig_mix(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= LITENPU_RUNNER_SIG_FNV_PRIME;
    return h;
}

/*
 * Hash the current per-slot bindings that can affect relocated template bytes:
 *   - `valid` / `space_id` / `window_offset` / `reloc_bias` always (ONCHIP
 *     uses raw offsets, mixed shared-root fallback uses window offsets, and
 *     direct-IO overrides rebase width-32 TILE offsets via `reloc_bias`);
 *   - `base_addr64` only when the plan contains width-64 OP_SET_BASE relocs.
 * Width-32 (default v6) templates are address-free: base addresses are passed
 * via the per-submit scheduler binding table, so changing a direct-BO subview
 * address must not invalidate the relocated template cache.
 */
static int runner_template_sig_bindings(
    const litenpu_runner_t             *r,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint64_t                            seed,
    uint64_t                           *sig_out)
{
    uint64_t h = seed;
    uint32_t i;

    if (r == NULL || r->rt_model == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    h = runner_sig_mix(h, (uint64_t)(uintptr_t)r->rt_model->loaded.templates_raw);
    h = runner_sig_mix(h, (uint64_t)r->rt_model->loaded.templates_bytes);
    h = runner_sig_mix(h, (uint64_t)r->rt_model->loaded.reloc_count);
    h = runner_sig_mix(h, (uint64_t)r->has_width64_reloc);
    if (!litenpu_rt_workspace_sync_begin(r->ws)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < r->rt_model->slot_count; ++i) {
        lp_slot_binding_t b;
        int rc;

        litenpu_drv_memzero(&b, sizeof(b));
        rc = litenpu_rt_workspace_get_slot_binding_ex_checked(
            r->rt_model, r->ws, i, overrides, true, &b);
        if (rc != LITENPU_OK) {
            return rc;
        }
        h = runner_sig_mix(h, (uint64_t)b.valid);
        h = runner_sig_mix(h, (uint64_t)b.space_id);
        h = runner_sig_mix(h, b.window_offset);
        h = runner_sig_mix(h, (uint64_t)b.reloc_bias);
        if (r->has_width64_reloc != 0u) {
            h = runner_sig_mix(h, b.base_addr64);
        }
    }
    *sig_out = h;
    return LITENPU_OK;
}

/*
 * Baked runner descriptor storage (`desc_buf` when runner-owned heap/static-pool
 * or model-shared immutable copy) depends on the workspace static bindings
 * (NULL overrides). Grow/demotion/shared-root window changes alter the
 * signature so stale baked descriptors are never reused. Caller-supplied
 * `static_desc_buf` is externally mutable, so its key is never cache-trusted.
 */
static int runner_template_sig_baked_compute(
    const litenpu_runner_t *r,
    uint64_t               *sig_out)
{
    uint64_t seed;

    if (r == NULL || r->rt_model == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    seed = LITENPU_RUNNER_SIG_SEED;
    seed = runner_sig_mix(seed, LITENPU_RUNNER_SIG_TAG_BAKED);
    seed = runner_sig_mix(seed, (uint64_t)(uintptr_t)r->desc_buf);
    seed = runner_sig_mix(seed, (uint64_t)r->rt_model->loaded.templates_bytes);
    return runner_template_sig_bindings(r, NULL, seed, sig_out);
}

static int runner_template_sig_baked(
    const litenpu_runner_t *r,
    uint64_t               *sig_out)
{
    uint32_t mutation;
    uint32_t bo_epoch;

    if (r == NULL || r->rt_model == NULL || r->ws == NULL ||
        r->dev == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    mutation = runner_ws_mutation_generation(r->ws);
    bo_epoch = litenpu_dev_bo_epoch_load(r->dev);
    if (r->baked_sig_valid != 0u &&
        r->baked_sig_mutation == mutation &&
        r->baked_sig_bo_epoch == bo_epoch &&
        litenpu_rt_workspace_sync_begin(r->ws)) {
        *sig_out = r->baked_sig_cached;
        return LITENPU_OK;
    }
    {
        litenpu_runner_t *mr = (litenpu_runner_t *)(uintptr_t)r;
        int rc = runner_template_sig_baked_compute(r, sig_out);
        if (rc != LITENPU_OK) {
            mr->baked_sig_valid = 0u;
            return rc;
        }
        mr->baked_sig_cached = *sig_out;
        mr->baked_sig_mutation = mutation;
        mr->baked_sig_bo_epoch = bo_epoch;
        mr->baked_sig_valid = 1u;
    }
    return LITENPU_OK;
}

static int runner_template_sig_stream(
    litenpu_runner_t                   *r,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint64_t                           *sig_out)
{
    uint64_t seed;

    if (r == NULL || r->rt_model == NULL || sig_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    seed = LITENPU_RUNNER_SIG_SEED;
    seed = runner_sig_mix(seed, LITENPU_RUNNER_SIG_TAG_STREAM);
    seed = runner_sig_mix(seed, (uint64_t)(uintptr_t)r->stream_desc_buf);
    return runner_template_sig_bindings(r, overrides, seed, sig_out);
}

/* Coalesced Exact-Range Sync Helpers ----------------------------------------------------------- */

static int runner_range_sync_flush(litenpu_range_sync_plan_t *plan)
{
    int rc;

    rc = litenpu_range_sync_plan_execute(plan, NULL);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_range_sync_plan_reset(plan);
    return LITENPU_OK;
}

static int runner_range_sync_add_slot(
    litenpu_range_sync_plan_t *plan,
    uint32_t                   slot,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir,
    bool                       ws_validated)
{
    int rc;

    rc = litenpu_range_sync_plan_add_slot_checked(plan, slot, offset_bytes,
                                                  size_bytes, dir,
                                                  ws_validated);
    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        rc = runner_range_sync_flush(plan);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = litenpu_range_sync_plan_add_slot_checked(plan, slot, offset_bytes,
                                                      size_bytes, dir,
                                                      ws_validated);
    }
    return rc;
}

static int runner_range_sync_add_bo(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir)
{
    int rc;

    rc = litenpu_range_sync_plan_add_bo(plan, bo, offset_bytes,
                                        size_bytes, dir);
    if (rc == LITENPU_ERR_POOL_EXHAUSTED) {
        rc = runner_range_sync_flush(plan);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = litenpu_range_sync_plan_add_bo(plan, bo, offset_bytes,
                                            size_bytes, dir);
    }
    return rc;
}

/* Range / Flags / IO Validation Helpers -------------------------------------------------------- */

static bool runner_range_ok(uint64_t off, uint64_t len, uint64_t cap)
{
    if (off > cap) {
        return false;
    }
    return len <= (cap - off);
}

static int runner_validate_flags(uint32_t flags)
{
    uint32_t allowed = (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
                       (uint32_t)LITENPU_BATCH_FLAG_SPREAD |
                       (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT;

    if ((flags & ~allowed) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    /* Reserved/removed SPREAD bit (UAPI v3): deterministic reject, never no-op. */
    if ((flags & (uint32_t)LITENPU_BATCH_FLAG_SPREAD) != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

static ltr_io_cache_t *runner_io_cache_in(litenpu_runner_t *runner, uint32_t idx)
{
    if (runner == NULL || idx >= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO) {
        return NULL;
    }
    return &runner->io_cache_ins[idx];
}

static ltr_io_cache_t *runner_io_cache_out(litenpu_runner_t *runner, uint32_t idx)
{
    if (runner == NULL || idx >= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO) {
        return NULL;
    }
    return &runner->io_cache_outs[idx];
}

static int runner_validate_io(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    const litenpu_runner_out_t               *outputs,
    uint32_t                                  num_outputs)
{
    uint32_t i;

    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_inputs != runner->num_inputs || num_outputs != runner->num_outputs) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((num_inputs > 0u && inputs == NULL) ||
        (num_outputs > 0u && outputs == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    for (i = 0u; i < num_inputs; ++i) {
        const litenpu_io_info_t *info = &runner->inputs[i];
        uint32_t logical_b = info->byte_size;
        uint32_t storage_b = logical_b;
        bool     prepack = false;

        if (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
            if (ltr_prepack_meta_cached(info, runner_io_cache_in(runner, i),
                                        &prepack, &storage_b, NULL, NULL) != 0) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        if (inputs[i].byte_size != logical_b &&
            !(prepack && inputs[i].byte_size == storage_b)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (prepack_bindings != NULL && prepack_bindings[i].flags != 0u) {
            const litenpu_runner_prepack_binding_t *pb = &prepack_bindings[i];
            if ((pb->flags & ~LITENPU_RUNNER_PREPACK_KNOWN_MASK) != 0u ||
                ((pb->flags & LITENPU_RUNNER_PREPACK_VIEW) != 0u &&
                 (pb->flags & LITENPU_RUNNER_PREPACK_STORAGE) != 0u) ||
                ((pb->flags & (LITENPU_RUNNER_PREPACK_VIEW |
                               LITENPU_RUNNER_PREPACK_STORAGE)) == 0u) ||
                !prepack || pb->storage_bytes != storage_b) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if ((pb->flags & LITENPU_RUNNER_PREPACK_VIEW) != 0u) {
                if (pb->view == NULL || pb->src == NULL ||
                    inputs[i].bo_opt != NULL ||
                    inputs[i].byte_size != logical_b) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            } else {
                if (pb->src == NULL || inputs[i].byte_size != storage_b) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        }
        if (inputs[i].bo_opt != NULL) {
            litenpu_bo_t *bo = inputs[i].bo_opt;
            if (bo->in_use == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if ((bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return LITENPU_ERR_ALIGNMENT;
            }
            if (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->size_bytes < (uint64_t)inputs[i].byte_size) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (inputs[i].data == NULL && logical_b > 0u &&
                   info->direction != (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return LITENPU_ERR_NULL_PTR;
        }
    }

    for (i = 0u; i < num_outputs; ++i) {
        const litenpu_io_info_t *info = &runner->outputs[i];
        uint32_t logical_b = info->byte_size;

        if (outputs[i].byte_size < logical_b) {
            return LITENPU_ERR_BOUNDS;
        }
        if (outputs[i].bo_opt != NULL) {
            litenpu_bo_t *bo = outputs[i].bo_opt;
            if (bo->in_use == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if ((bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return LITENPU_ERR_ALIGNMENT;
            }
            if (bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (bo->size_bytes < (uint64_t)logical_b) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (outputs[i].data == NULL && logical_b > 0u &&
                   info->direction != (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return LITENPU_ERR_NULL_PTR;
        }
    }
    return LITENPU_OK;
}

static int runner_ws_slot_view_ex(
    const litenpu_runner_t             *runner,
    uint32_t                            slot,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint8_t                           **host_out,
    uint64_t                           *size_out,
    litenpu_bo_t                      **bo_out)
{
    const litenpu_rt_slot_t *ms;
    litenpu_bo_t            *bo;

    if (host_out == NULL || size_out == NULL || bo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *host_out = NULL;
    *size_out = 0ULL;
    *bo_out   = NULL;
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (slot >= runner->rt_model->slot_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    ms = litenpu_rt_model_get_slot(runner->rt_model, slot);
    if (ms == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (!litenpu_rt_workspace_sync_begin(runner->ws)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    bo = litenpu_rt_slot_bo_ex_checked(runner->rt_model, runner->ws, slot,
                                       overrides, true);
    if (bo == NULL || bo->host_ptr == NULL ||
        bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *host_out = (uint8_t *)bo->host_ptr;
    *size_out = bo->size_bytes;
    *bo_out   = bo;
    return LITENPU_OK;
}

/* Direct-IO Eligibility & Override Planning Helpers -------------------------------------------- */

static const litenpu_bo_t *runner_bo_root(const litenpu_bo_t *bo)
{
    if (bo == NULL) {
        return NULL;
    }
    if (bo->is_subview != 0u && bo->parent != NULL) {
        return bo->parent;
    }
    return bo;
}

static bool runner_bo_root_is_imported(const litenpu_bo_t *bo)
{
    const litenpu_bo_t *root = runner_bo_root(bo);
    return (root != NULL && root->is_imported != 0u);
}


/* Persistent Per-Runner IO/Liveness/Template Cache --------------------------------------------- */
/*
 * The cache metadata block lives at the 64-byte aligned start of the runner's
 * workspace scratch allocation (relocated templates live in descriptor/stream
 * storage instead) so no per-context heap allocation is added and the
 * runner/workspace object pool sizes stay unchanged. It is strictly per
 * runner/context; there is no global mutable state. Every entry is keyed by
 * model/plan identity, workspace BO snapshot, BO incarnation/fields,
 * view/info/flags (session liveness) or request signature (runner direct
 * eligibility/template relocation).
 */
#define LITENPU_RUNNER_CACHE_MAGIC      0x4E505552u
#define LITENPU_RUNNER_CACHE_VERSION    3u
#define LITENPU_RUNNER_CACHE_SLACK      128u
#define LITENPU_RUNNER_PLAN_CACHE_SLOTS 4u
#define LITENPU_RUNNER_LIVE_CACHE_SLOTS 2u
#define LITENPU_RUNNER_DIRECT_CACHE_SLOTS 8u
#define LITENPU_RUNNER_BINDING_CACHE_SLOTS 4u

typedef struct {
    const litenpu_bo_t *bo;
    const litenpu_bo_t *root;
    const litenpu_bo_t *parent;
    uint64_t            dev_addr;
    uint64_t            size_bytes;
    uint64_t            sub_offset;
    uintptr_t           host_ptr;
    uint64_t            root_dev_addr;
    uint64_t            root_size_bytes;
    uint64_t            root_sub_offset;
    uintptr_t           root_host_ptr;
    uint32_t            generation;
    uint32_t            root_generation;
    uint32_t            slot_index;
    uint32_t            root_slot_index;
    uint8_t             in_use;
    uint8_t             space_id;
    uint8_t             partition;
    uint8_t             is_subview;
    uint8_t             is_imported;
    uint8_t             root_in_use;
    uint8_t             root_space_id;
    uint8_t             root_is_imported;
} runner_cache_bo_key_t;

typedef struct {
    const void     *data;
    const litenpu_bo_t *bo;
    uint64_t        phys_addr;
    uint64_t        bo_offset;
    int64_t         shape[LITENPU_TENSOR_MAX_DIMS];
    int64_t         byte_strides[LITENPU_TENSOR_MAX_DIMS];
    float           scale;
    int32_t         zero_point;
    uint8_t         dtype;
    uint8_t         layout;
    uint32_t        ndim;
} runner_cache_view_key_t;

typedef struct {
    uint8_t  view_dtype;
    uint8_t  info_dtype;
    uint8_t  view_layout;
    uint8_t  info_layout;
    uint8_t  layout_xform;
    uint8_t  dtype_matches_info;
    uint8_t  fp32_boundary_quant;
    uint8_t  needs_quant;
    uint8_t  packed4;
    uint8_t  is_contiguous;
    uint8_t  phys_addr_valid;
    uint8_t  has_bo;
    uint32_t elem_count;
    uint32_t elem_bytes;
    uint32_t model_byte_size;
    uint64_t bo_offset;
    uint64_t phys_addr;
    uint64_t view_span_bytes;
    uint32_t required_align_bytes;
    uint8_t  has_view_info;
    uint8_t  require_ext_phys;
    uint8_t  allow_padded_canonicalize;
    uint8_t  reserved;
} runner_cache_req_key_t;

typedef struct {
    uint8_t                   is_output;
    uint32_t                  io_idx;
    litenpu_liveness_result_t plan;
    int                       rc;
    uint8_t                   valid;
} runner_cache_plan_entry_t;

typedef struct {
    uint8_t                    is_output;
    uint32_t                   io_idx;
    runner_cache_req_key_t     req;
    runner_cache_view_key_t    view;
    litenpu_io_info_t          info;
    const litenpu_io_info_t   *info_ptr;
    runner_cache_bo_key_t      bo;
} runner_cache_live_key_t;

typedef struct {
    uint8_t                   valid;
    uint8_t                   ok;
    runner_cache_live_key_t   key;
    litenpu_liveness_result_t lv;
} runner_cache_live_entry_t;

typedef struct {
    uint64_t                 sig;
    litenpu_binding_table_t  bt;
} runner_cache_binding_entry_t;

typedef struct {
    uint8_t                  is_output;
    uint8_t                  native_prepack;
    uint32_t                 io_idx;
    const void              *desc_data;
    const litenpu_io_info_t *info_ptr;
    litenpu_io_info_t        info;
    runner_cache_bo_key_t    bo;
} runner_cache_direct_key_t;

typedef struct {
    uint8_t                   valid;
    uint8_t                   eligible;
    runner_cache_direct_key_t key;
} runner_cache_direct_entry_t;

typedef struct {
    const litenpu_rt_model_t *model;
    const uint8_t            *pkg;
    uint32_t                  pkg_bytes;
    const uint8_t            *templates_raw;
    uint32_t                  templates_bytes;
    const uint8_t            *relocs_raw;
    uint32_t                  reloc_count;
    const uint8_t            *steps_raw;
    uint32_t                  step_count;
    const uint8_t            *access_raw;
    uint32_t                  access_count;
    const uint8_t            *tensors_raw;
    uint32_t                  tensor_count;
    const uint8_t            *buffers_raw;
    uint32_t                  buffer_count;
    const uint8_t            *stage_raw;
    uint32_t                  stage_count;
    const uint8_t            *constants_raw;
    uint32_t                  constants_bytes;
    uint32_t                  io_records_size;
    uint32_t                  io_records_offset;
} runner_cache_model_key_t;

typedef struct {
    uint8_t               valid;
    uint8_t               direct_in;
    uint8_t               direct_out;
    uint8_t               reserved;
    uint32_t              input_flags;
    const void           *input_desc;
    const void           *output_desc;
    runner_cache_bo_key_t input_bo;
    runner_cache_bo_key_t output_bo;
} runner_cache_override_entry_t;

typedef struct {
    const litenpu_rt_model_t     *model;
    const litenpu_rt_workspace_t *ws;
    const litenpu_device_t       *dev;
    uint32_t                      slot_count;
    uint32_t                      num_cores;
    uint32_t                      ws_mutation_generation;
    uint32_t                      dev_bo_epoch;
    uint8_t                       initialized;
    uint8_t                       reserved[3];
    const litenpu_bo_t           *slot_bo[LITENPU_RT_MAX_SLOTS];
    uint64_t                      slot_dev_addr[LITENPU_RT_MAX_SLOTS];
    uint64_t                      slot_size_bytes[LITENPU_RT_MAX_SLOTS];
    uint32_t                      slot_generation[LITENPU_RT_MAX_SLOTS];
    uint8_t                       slot_space_id[LITENPU_RT_MAX_SLOTS];
    uint8_t                       slot_live[LITENPU_RT_MAX_SLOTS];
    uint8_t                       slot_ms_owner[LITENPU_RT_MAX_SLOTS];
    uint8_t                       slot_ms_space[LITENPU_RT_MAX_SLOTS];
    uint8_t                       slot_ms_onchip[LITENPU_RT_MAX_SLOTS];
    const litenpu_bo_t           *extra_bo;
    uint64_t                      extra_dev_addr;
    uint64_t                      extra_size_bytes;
    uint32_t                      extra_generation;
    uint8_t                       extra_space_id;
    uint8_t                       extra_live;
    uint8_t                       extra_reserved[2];
    uint64_t                      ring_dev_addr[LITENPU_MAX_CORES];
    uint64_t                      ring_alloc_bytes[LITENPU_MAX_CORES];
} runner_cache_ws_key_t;

typedef struct {
    uint32_t                magic;
    uint32_t                version;
    uint8_t                 model_key_valid;
    uint8_t                 ws_key_valid;
    uint8_t                 ws_usable;
    uint8_t                 baked_valid;
    uint8_t                 tpl_valid[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
    uint8_t                 reserved[3];
    uint32_t                plan_rr;
    uint32_t                live_rr;
    uint32_t                direct_rr;
    runner_cache_model_key_t model_key;
    runner_cache_ws_key_t   ws_key;
    runner_cache_override_entry_t override_cache;
    const uint8_t          *baked_dst;
    uint64_t                baked_sig;
    uint32_t                baked_len;
    uint32_t                reserved2;
    const uint8_t          *tpl_dst[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
    uint64_t                tpl_cap[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
    uint64_t                tpl_sig[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
    uint32_t                tpl_len[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
    uint32_t                    binding_rr;
    uint32_t                    reserved3;
    runner_cache_plan_entry_t   plan_cache[LITENPU_RUNNER_PLAN_CACHE_SLOTS];
    runner_cache_live_entry_t   live_cache[LITENPU_RUNNER_LIVE_CACHE_SLOTS];
    runner_cache_direct_entry_t direct_cache[LITENPU_RUNNER_DIRECT_CACHE_SLOTS];
    runner_cache_binding_entry_t binding_cache[LITENPU_RUNNER_BINDING_CACHE_SLOTS];
} runner_io_cache_t;

#define LITENPU_RUNNER_CEIL64(n) ((((size_t)(n)) + 63u) & ~((size_t)63u))
#define LITENPU_RUNNER_CEIL16(n) ((((size_t)(n)) + 15u) & ~((size_t)15u))
#define LITENPU_RUNNER_SCRATCH_PAD_BYTES 192u
/*
 * Worst-case `litenpu_runner_scratch_layout_calc()` `required_bytes` (32 static
 * IO per side, 16 model slots, 4 async slots). This mirrors the single layout
 * helper's base-independent region sum rather than a separate runtime offset
 * computation; the 192-byte slack also covers worst-case unaligned base
 * leading/header alignment (all region starts remain absolute-64B aligned).
 */
LITENPU_STATIC_ASSERT(
    (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES +
        sizeof(runner_io_cache_t) +
        LITENPU_RUNNER_CEIL64(sizeof(runner_async_hdr_t)) +
        (size_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS *
            LITENPU_RUNNER_CEIL64(sizeof(runner_async_slot_state_t)) +
        (size_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS *
            ((size_t)LITENPU_RT_MAX_SLOTS * sizeof(litenpu_bo_t) +
             LITENPU_RUNNER_CEIL16((size_t)LITENPU_RUNNER_STATIC_MAX_IO *
                                   sizeof(litenpu_runner_in_t)) +
             LITENPU_RUNNER_CEIL16((size_t)LITENPU_RUNNER_STATIC_MAX_IO *
                                   sizeof(litenpu_runner_out_t))) <=
        (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
    runner_static_scratch_fits_budget);

static void runner_cache_bo_key_build(
    const litenpu_bo_t      *bo,
    runner_cache_bo_key_t   *out)
{
    const litenpu_bo_t *root;

    litenpu_drv_memzero(out, sizeof(*out));
    if (bo == NULL) {
        return;
    }
    out->bo           = bo;
    out->parent       = bo->parent;
    out->dev_addr     = bo->dev_addr;
    out->size_bytes   = bo->size_bytes;
    out->sub_offset   = bo->sub_offset;
    out->host_ptr     = (uintptr_t)bo->host_ptr;
    out->generation   = bo->generation;
    out->slot_index   = (uint32_t)bo->slot_index;
    out->in_use       = bo->in_use;
    out->space_id     = bo->space_id;
    out->partition    = bo->partition;
    out->is_subview   = bo->is_subview;
    out->is_imported  = bo->is_imported;
    root = runner_bo_root(bo);
    out->root = root;
    if (root != NULL) {
        out->root_dev_addr    = root->dev_addr;
        out->root_size_bytes  = root->size_bytes;
        out->root_sub_offset  = root->sub_offset;
        out->root_host_ptr    = (uintptr_t)root->host_ptr;
        out->root_generation  = root->generation;
        out->root_slot_index  = (uint32_t)root->slot_index;
        out->root_in_use      = root->in_use;
        out->root_space_id    = root->space_id;
        out->root_is_imported = root->is_imported;
    }
}

static bool runner_cache_bo_key_matches(
    const runner_cache_bo_key_t *key,
    const litenpu_bo_t          *bo)
{
    const litenpu_bo_t *root;

    if (key == NULL || key->bo != bo) {
        return false;
    }
    if (bo == NULL) {
        return (key->root == NULL && key->parent == NULL &&
                key->dev_addr == 0ULL && key->size_bytes == 0ULL &&
                key->generation == 0u && key->in_use == 0u);
    }
    root = runner_bo_root(bo);
    if (key->parent != bo->parent ||
        key->dev_addr != bo->dev_addr ||
        key->size_bytes != bo->size_bytes ||
        key->sub_offset != bo->sub_offset ||
        key->host_ptr != (uintptr_t)bo->host_ptr ||
        key->generation != bo->generation ||
        key->slot_index != (uint32_t)bo->slot_index ||
        key->in_use != bo->in_use ||
        key->space_id != bo->space_id ||
        key->partition != bo->partition ||
        key->is_subview != bo->is_subview ||
        key->is_imported != bo->is_imported ||
        key->root != root) {
        return false;
    }
    if (root == NULL) {
        return true;
    }
    return (key->root_dev_addr == root->dev_addr &&
            key->root_size_bytes == root->size_bytes &&
            key->root_sub_offset == root->sub_offset &&
            key->root_host_ptr == (uintptr_t)root->host_ptr &&
            key->root_generation == root->generation &&
            key->root_slot_index == (uint32_t)root->slot_index &&
            key->root_in_use == root->in_use &&
            key->root_space_id == root->space_id &&
            key->root_is_imported == root->is_imported);
}

static bool runner_cache_view_matches(
    const litenpu_tensor_view_t  *view,
    const runner_cache_view_key_t *key)
{
    uint32_t i;

    if (view == NULL || key == NULL) {
        return false;
    }
    if (key->data != view->data || key->bo != view->bo ||
        key->phys_addr != view->phys_addr ||
        key->bo_offset != view->bo_offset ||
        key->scale != view->scale ||
        key->zero_point != view->zero_point ||
        key->dtype != view->dtype || key->layout != view->layout ||
        key->ndim != view->ndim) {
        return false;
    }
    for (i = 0u; i < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++i) {
        if (key->shape[i] != view->shape[i] ||
            key->byte_strides[i] != view->byte_strides[i]) {
            return false;
        }
    }
    return true;
}

static bool runner_cache_req_matches(
    const litenpu_liveness_view_req_t *req,
    const runner_cache_req_key_t      *key)
{
    return (key->view_dtype == req->view_info.view_dtype &&
            key->info_dtype == req->view_info.info_dtype &&
            key->view_layout == req->view_info.view_layout &&
            key->info_layout == req->view_info.info_layout &&
            key->layout_xform == req->view_info.layout_xform &&
            key->dtype_matches_info == (req->view_info.dtype_matches_info ? 1u : 0u) &&
            key->fp32_boundary_quant == (req->view_info.fp32_boundary_quant ? 1u : 0u) &&
            key->needs_quant == (req->view_info.needs_quant ? 1u : 0u) &&
            key->packed4 == (req->view_info.packed4 ? 1u : 0u) &&
            key->is_contiguous == (req->view_info.is_contiguous ? 1u : 0u) &&
            key->phys_addr_valid == (req->view_info.phys_addr_valid ? 1u : 0u) &&
            key->has_bo == (req->view_info.has_bo ? 1u : 0u) &&
            key->elem_count == req->view_info.elem_count &&
            key->elem_bytes == req->view_info.elem_bytes &&
            key->model_byte_size == req->view_info.model_byte_size &&
            key->bo_offset == req->view_info.bo_offset &&
            key->phys_addr == req->view_info.phys_addr &&
            key->view_span_bytes == req->view_info.view_span_bytes &&
            key->required_align_bytes == req->required_align_bytes &&
            key->has_view_info == (req->has_view_info ? 1u : 0u) &&
            key->require_ext_phys == (req->require_ext_phys ? 1u : 0u) &&
            key->allow_padded_canonicalize ==
                (req->allow_padded_canonicalize ? 1u : 0u));
}

static void runner_cache_view_key_build(
    const litenpu_tensor_view_t *view,
    runner_cache_view_key_t     *out)
{
    uint32_t i;

    litenpu_drv_memzero(out, sizeof(*out));
    if (view == NULL) {
        return;
    }
    out->data       = view->data;
    out->bo         = view->bo;
    out->phys_addr  = view->phys_addr;
    out->bo_offset  = view->bo_offset;
    out->scale      = view->scale;
    out->zero_point = view->zero_point;
    out->dtype      = view->dtype;
    out->layout     = view->layout;
    out->ndim       = view->ndim;
    for (i = 0u; i < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++i) {
        out->shape[i]        = view->shape[i];
        out->byte_strides[i] = view->byte_strides[i];
    }
}

static void runner_cache_req_key_build(
    const litenpu_liveness_view_req_t *req,
    runner_cache_req_key_t            *out)
{
    litenpu_drv_memzero(out, sizeof(*out));
    if (req == NULL) {
        return;
    }
    out->view_dtype        = req->view_info.view_dtype;
    out->info_dtype        = req->view_info.info_dtype;
    out->view_layout       = req->view_info.view_layout;
    out->info_layout       = req->view_info.info_layout;
    out->layout_xform      = req->view_info.layout_xform;
    out->dtype_matches_info = req->view_info.dtype_matches_info ? 1u : 0u;
    out->fp32_boundary_quant = req->view_info.fp32_boundary_quant ? 1u : 0u;
    out->needs_quant       = req->view_info.needs_quant ? 1u : 0u;
    out->packed4           = req->view_info.packed4 ? 1u : 0u;
    out->is_contiguous     = req->view_info.is_contiguous ? 1u : 0u;
    out->phys_addr_valid   = req->view_info.phys_addr_valid ? 1u : 0u;
    out->has_bo            = req->view_info.has_bo ? 1u : 0u;
    out->elem_count        = req->view_info.elem_count;
    out->elem_bytes        = req->view_info.elem_bytes;
    out->model_byte_size   = req->view_info.model_byte_size;
    out->bo_offset         = req->view_info.bo_offset;
    out->phys_addr         = req->view_info.phys_addr;
    out->view_span_bytes   = req->view_info.view_span_bytes;
    out->required_align_bytes = req->required_align_bytes;
    out->has_view_info     = req->has_view_info ? 1u : 0u;
    out->require_ext_phys  = req->require_ext_phys ? 1u : 0u;
    out->allow_padded_canonicalize = req->allow_padded_canonicalize ? 1u : 0u;
}

static bool runner_cache_info_eq(
    const litenpu_io_info_t *a,
    const litenpu_io_info_t *b)
{
    uint32_t i;

    if (a == NULL || b == NULL) {
        return false;
    }
    if (a->direction != b->direction || a->dtype != b->dtype ||
        a->zp != b->zp || a->ndim != b->ndim ||
        a->arena_offset != b->arena_offset ||
        a->byte_size != b->byte_size ||
        a->row_stride_bytes != b->row_stride_bytes ||
        a->scale != b->scale || a->layout != b->layout ||
        a->prepack_kind != b->prepack_kind ||
        a->prepack_pad_value != b->prepack_pad_value) {
        return false;
    }
    for (i = 0u; i < 4u; ++i) {
        if (a->shape[i] != b->shape[i]) {
            return false;
        }
    }
    for (i = 0u; i < 25u; ++i) {
        if (a->name[i] != b->name[i]) {
            return false;
        }
    }
    return true;
}

static void runner_cache_model_key_build(
    const litenpu_rt_model_t    *model,
    runner_cache_model_key_t    *out)
{
    const lp_loaded_package_t *loaded;

    litenpu_drv_memzero(out, sizeof(*out));
    if (model == NULL) {
        return;
    }
    loaded = &model->loaded;
    out->model             = model;
    out->pkg               = loaded->pkg;
    out->pkg_bytes         = loaded->pkg_bytes;
    out->templates_raw     = loaded->templates_raw;
    out->templates_bytes   = loaded->templates_bytes;
    out->relocs_raw        = loaded->relocs_raw;
    out->reloc_count       = loaded->reloc_count;
    out->steps_raw         = loaded->steps_raw;
    out->step_count        = loaded->step_count;
    out->access_raw        = loaded->access_raw;
    out->access_count      = loaded->access_count;
    out->tensors_raw       = loaded->tensors_raw;
    out->tensor_count      = loaded->tensor_count;
    out->buffers_raw       = loaded->buffers_raw;
    out->buffer_count      = loaded->buffer_count;
    out->stage_raw         = loaded->stage_raw;
    out->stage_count       = loaded->stage_count;
    out->constants_raw     = loaded->constants_raw;
    out->constants_bytes   = loaded->constants_bytes;
    out->io_records_size   = model->constants_meta.io_records_size;
    out->io_records_offset = model->constants_meta.io_records_offset;
}

static runner_io_cache_t *runner_cache_ptr(const litenpu_runner_t *runner)
{
    const litenpu_rt_workspace_t *ws;
    litenpu_runner_scratch_layout_t layout;

    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL) {
        return NULL;
    }
    if (runner->cache_fast != NULL) {
        return (runner_io_cache_t *)runner->cache_fast;
    }
    ws = runner->ws;
    if (ws->scratch == NULL || !ws->initialized) {
        return NULL;
    }
    /*
     * Runner scratch stores only mutable per-runner metadata/cache and
     * multi-slot async state; relocated templates live in descriptor buffers
     * (model-shared or runner-owned) and are no longer staged at scratch[0].
     * The single layout helper owns alignment/bounds for every region.
     */
    if (litenpu_runner_scratch_layout_calc(
            ws->scratch, ws->scratch_bytes, runner->num_inputs,
            runner->num_outputs, runner->rt_model->slot_count, 0u,
            &layout) != LITENPU_OK) {
        return NULL;
    }
    return (runner_io_cache_t *)(void *)(ws->scratch + layout.cache_off);
}

static void runner_cache_init(litenpu_runner_t *runner)
{
    runner_io_cache_t *c = runner_cache_ptr(runner);

    if (c == NULL) {
        return;
    }
    litenpu_drv_memzero(c, sizeof(*c));
    c->magic   = (uint32_t)LITENPU_RUNNER_CACHE_MAGIC;
    c->version = (uint32_t)LITENPU_RUNNER_CACHE_VERSION;
    runner_cache_model_key_build(runner->rt_model, &c->model_key);
    c->model_key_valid = 1u;
    runner->cache_fast = (void *)c;
}

/* Non-Kernel Multi-Slot Async State Layout in Scratch Tail ------------------------------- */

static bool runner_align_up_sz(size_t v, size_t align, size_t *out)
{
    size_t rem;
    if (out == NULL || align == 0u) {
        return false;
    }
    rem = v & (align - 1u);
    if (rem == 0u) {
        *out = v;
        return true;
    }
    if (v > ((size_t)(~(size_t)0u) - (align - 1u))) {
        return false;
    }
    *out = v + align - rem;
    return true;
}

static bool runner_mul_u64_to_size(uint64_t a, uint64_t b, size_t *out)
{
    uint64_t p;
    if (out == NULL) {
        return false;
    }
    if (a != 0ULL && b > (UINT64_MAX / a)) {
        return false;
    }
    p = a * b;
    if (p > (uint64_t)(~(size_t)0u)) {
        return false;
    }
    *out = (size_t)p;
    return true;
}

int litenpu_runner_scratch_layout_calc(
    const void                       *scratch_base,
    size_t                            scratch_bytes,
    uint32_t                          num_inputs,
    uint32_t                          num_outputs,
    uint32_t                          slot_count,
    uint32_t                          async_slot_cap,
    litenpu_runner_scratch_layout_t  *out)
{
    size_t    cache_off = 0u;
    size_t    cache_bytes = sizeof(runner_io_cache_t);
    size_t    cache_end;
    size_t    async_off;
    size_t    hdr_bytes = 0u;
    size_t    slot_stride = 0u;
    size_t    in_stride = 0u;
    size_t    out_stride = 0u;
    size_t    slots_bytes = 0u;
    size_t    slice_bytes = 0u;
    size_t    desc_bytes = 0u;
    size_t    slots_rel;
    size_t    slice_rel;
    size_t    desc_rel;
    size_t    off;
    size_t    one_slice;
    uint64_t  desc_stride_total;
    size_t    max_size = (size_t)(~(size_t)0u);

    if (out == NULL ||
        async_slot_cap > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (scratch_base != NULL) {
        uintptr_t base = (uintptr_t)scratch_base;
        uintptr_t aligned;
        if (base > ((uintptr_t)(~(uintptr_t)0u) - (uintptr_t)63u)) {
            return LITENPU_ERR_BOUNDS;
        }
        aligned = (base + (uintptr_t)63u) & ~(uintptr_t)63u;
        cache_off = (size_t)(aligned - base);
    }
    if (cache_off > (max_size - cache_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }
    cache_end = cache_off + cache_bytes;
    if (scratch_base != NULL && cache_end > scratch_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    if (cache_end > (max_size - 63u)) {
        return LITENPU_ERR_BOUNDS;
    }
    /*
     * All region starts are 64-byte aligned in absolute memory for any
     * caller-supplied scratch base (including unaligned bases): compute the
     * smallest async header offset `>= cache_end` such that
     * `(base_address + async_off) % 64 == 0`. For a 64-byte-aligned base
     * (or NULL scratch_base sizing) this reduces to align_up(cache_end, 64).
     */
    {
        size_t base_misalign = (scratch_base != NULL)
            ? (size_t)((uintptr_t)scratch_base & (uintptr_t)63u) : 0u;
        size_t desired_mod = (64u - base_misalign) & 63u;
        size_t align_add = (desired_mod - (cache_end & 63u)) & 63u;
        async_off = cache_end + align_add;
    }
    if (!runner_align_up_sz(sizeof(runner_async_hdr_t), 64u, &hdr_bytes) ||
        !runner_align_up_sz(sizeof(runner_async_slot_state_t), 64u, &slot_stride)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (!runner_mul_u64_to_size((uint64_t)num_inputs,
                                (uint64_t)sizeof(litenpu_runner_in_t),
                                &in_stride) ||
        !runner_mul_u64_to_size((uint64_t)num_outputs,
                                (uint64_t)sizeof(litenpu_runner_out_t),
                                &out_stride) ||
        !runner_align_up_sz(in_stride, 16u, &in_stride) ||
        !runner_align_up_sz(out_stride, 16u, &out_stride)) {
        return LITENPU_ERR_BOUNDS;
    }
    out->scratch_bytes = scratch_bytes;
    out->cache_off     = cache_off;
    out->cache_bytes   = cache_bytes;
    out->async_off     = async_off;
    out->slot_cap      = async_slot_cap;
    out->slot_stride   = slot_stride;
    out->in_stride     = in_stride;
    out->out_stride    = out_stride;
    out->header_bytes  = hdr_bytes;
    if (async_slot_cap == 0u) {
        out->total_bytes    = cache_end;
        out->required_bytes = cache_bytes +
                              (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES;
        out->slots_off      = async_off;
        out->slice_off      = async_off;
        out->desc_off       = async_off;
        return LITENPU_OK;
    }
    off = hdr_bytes;
    if (!runner_align_up_sz(off, 64u, &off)) {
        return LITENPU_ERR_BOUNDS;
    }
    slots_rel = off;
    if (!runner_mul_u64_to_size((uint64_t)async_slot_cap,
                                (uint64_t)slot_stride, &slots_bytes) ||
        slots_bytes > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    off += slots_bytes;
    if (!runner_align_up_sz(off, 64u, &off)) {
        return LITENPU_ERR_BOUNDS;
    }
    slice_rel = off;
    if (!runner_mul_u64_to_size((uint64_t)slot_count,
                                (uint64_t)sizeof(litenpu_bo_t), &one_slice) ||
        !runner_mul_u64_to_size((uint64_t)async_slot_cap,
                                (uint64_t)one_slice, &slice_bytes) ||
        slice_bytes > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    off += slice_bytes;
    if (!runner_align_up_sz(off, 64u, &off)) {
        return LITENPU_ERR_BOUNDS;
    }
    desc_rel = off;
    desc_stride_total = (uint64_t)in_stride + (uint64_t)out_stride;
    if (desc_stride_total < (uint64_t)in_stride ||
        !runner_mul_u64_to_size((uint64_t)async_slot_cap,
                                desc_stride_total, &desc_bytes) ||
        desc_bytes > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    off += desc_bytes;
    if (async_off > (max_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (scratch_base != NULL &&
        (async_off > scratch_bytes || off > (scratch_bytes - async_off))) {
        return LITENPU_ERR_BOUNDS;
    }
    /*
     * Canonical sizing adds cache_bytes + off + slack; guard all 32-bit
     * size_t wrap combinations before publishing required_bytes/total_bytes.
     */
    if (off > (max_size - cache_bytes) ||
        (max_size - cache_bytes - off) <
            (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES) {
        return LITENPU_ERR_BOUNDS;
    }
    out->async_bytes = off;
    out->slots_off   = async_off + slots_rel;
    out->slots_bytes = slots_bytes;
    out->slice_off   = async_off + slice_rel;
    out->slice_bytes = slice_bytes;
    out->desc_off    = async_off + desc_rel;
    out->desc_bytes  = desc_bytes;
    out->total_bytes = async_off + off;
    out->required_bytes = cache_bytes + off +
                          (size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES;
    return LITENPU_OK;
}

uint64_t litenpu_runner_required_scratch_bytes(const struct litenpu_rt_model *rt)
{
    litenpu_runner_scratch_layout_t layout;

    if (rt == NULL) {
        return 0ULL;
    }
    if (litenpu_runner_scratch_layout_calc(
            NULL, (size_t)(~(size_t)0u),
            rt->num_inputs, rt->num_outputs, rt->slot_count,
            (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS, &layout) != LITENPU_OK) {
        return 0ULL;
    }
    return (uint64_t)layout.required_bytes;
}

static void runner_async_state_init(litenpu_runner_t *r)
{
    const litenpu_rt_workspace_t *ws;
    runner_io_cache_t            *cache;
    litenpu_runner_scratch_layout_t layout;
    uint8_t                      *base;
    uint32_t                      cap = 0u;
    uint32_t                      n;
    runner_async_hdr_t           *hdr;
    uint32_t                      i;

    if (r != NULL) {
        r->async_slot_cap = 0u;
        r->async_arena_slots = 1u;
        r->async_state_ready = 0u;
    }
    if (r == NULL || r->rt_model == NULL || r->ws == NULL) {
        return;
    }
    ws = r->ws;
    if (ws->scratch == NULL || !ws->initialized) {
        return;
    }
    cache = runner_cache_ptr(r);
    if (cache == NULL) {
        return;
    }
    base = ws->scratch;
    for (n = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS; n >= 1u; --n) {
        if (litenpu_runner_scratch_layout_calc(
                base, ws->scratch_bytes, r->num_inputs, r->num_outputs,
                r->rt_model->slot_count, n, &layout) == LITENPU_OK) {
            cap = n;
            break;
        }
        if (n == 1u) {
            break;
        }
    }
    if (cap == 0u) {
        return;
    }
    litenpu_drv_memzero(base + layout.async_off, layout.async_bytes);
    hdr = (runner_async_hdr_t *)(void *)(base + layout.async_off);
    hdr->magic            = (uint32_t)LITENPU_RUNNER_ASYNC_MAGIC;
    hdr->version          = (uint32_t)LITENPU_RUNNER_ASYNC_VERSION;
    hdr->slot_cap         = layout.slot_cap;
    hdr->slot_stride      = (uint32_t)layout.slot_stride;
    hdr->slice_slot_count = r->rt_model->slot_count;
    hdr->in_stride        = (uint32_t)layout.in_stride;
    hdr->out_stride       = (uint32_t)layout.out_stride;
    hdr->slice_ready      = 0u;
    hdr->slots            = (runner_async_slot_state_t *)(void *)(base + layout.slots_off);
    hdr->slice_bos        = (litenpu_bo_t *)(void *)(base + layout.slice_off);
    hdr->desc_base        = (uint8_t *)(void *)(base + layout.desc_off);
    for (i = 0u; i < layout.slot_cap; ++i) {
        runner_async_slot_state_t *st =
            (runner_async_slot_state_t *)(void *)((uint8_t *)hdr->slots +
                                                  ((size_t)i * layout.slot_stride));
        uint8_t *d = hdr->desc_base +
                     ((size_t)i * (layout.in_stride + layout.out_stride));
        st->ins  = (litenpu_runner_in_t *)(void *)d;
        st->outs = (litenpu_runner_out_t *)(void *)(d + layout.in_stride);
    }
    r->async_slot_cap    = layout.slot_cap;
    r->async_arena_slots = 1u;
    r->async_state_ready = 1u;
}

static runner_async_hdr_t *runner_async_state_get(const litenpu_runner_t *r)
{
    const litenpu_rt_workspace_t *ws;
    runner_io_cache_t            *cache;
    uintptr_t                     base;
    uintptr_t                     cache_end;
    uintptr_t                     state_addr;
    runner_async_hdr_t           *hdr;

    if (r == NULL || r->async_state_ready == 0u || r->ws == NULL ||
        r->rt_model == NULL) {
        return NULL;
    }
    ws = r->ws;
    if (ws->scratch == NULL || !ws->initialized) {
        return NULL;
    }
    cache = runner_cache_ptr(r);
    if (cache == NULL) {
        return NULL;
    }
    /*
     * The async header begins at the 64-byte-aligned absolute end of the
     * runner IO cache, matching `litenpu_runner_scratch_layout_calc()`'s
     * `async_off` for aligned and unaligned scratch bases alike (the helper
     * computes `cache_off + ceil64(cache_bytes)` so `base + async_off` is
     * absolutely 64-byte aligned). This helper is on the async per-item hot
     * path, so compute the aligned address directly instead of evaluating the
     * full multi-region layout helper for every lookup.
     */
    base = (uintptr_t)ws->scratch;
    cache_end = (uintptr_t)cache + sizeof(runner_io_cache_t);
    if (cache_end < (uintptr_t)cache ||
        cache_end > ((uintptr_t)(~(uintptr_t)0u) - 63u)) {
        return NULL;
    }
    state_addr = cache_end;
    if ((state_addr & (uintptr_t)63u) != 0u) {
        state_addr += (uintptr_t)64u - (state_addr & (uintptr_t)63u);
    }
    if (state_addr < base ||
        (state_addr - base) > (uintptr_t)ws->scratch_bytes ||
        sizeof(runner_async_hdr_t) >
            ((uintptr_t)ws->scratch_bytes - (state_addr - base))) {
        return NULL;
    }
    hdr = (runner_async_hdr_t *)(void *)state_addr;
    if (hdr->magic != (uint32_t)LITENPU_RUNNER_ASYNC_MAGIC ||
        hdr->version != (uint32_t)LITENPU_RUNNER_ASYNC_VERSION ||
        hdr->slot_cap == 0u ||
        hdr->slot_cap > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS ||
        hdr->slots == NULL || hdr->slice_bos == NULL || hdr->desc_base == NULL) {
        return NULL;
    }
    return hdr;
}

static runner_async_slot_state_t *runner_async_slot_at(
    const runner_async_hdr_t *hdr,
    uint32_t                  slot_idx)
{
    if (hdr == NULL || slot_idx >= hdr->slot_cap) {
        return NULL;
    }
    return (runner_async_slot_state_t *)(void *)(
        (uint8_t *)hdr->slots + ((size_t)slot_idx * (size_t)hdr->slot_stride));
}

static litenpu_bo_t *runner_async_slice_at(
    const runner_async_hdr_t *hdr,
    uint32_t                  slot_idx,
    uint32_t                  model_slot)
{
    if (hdr == NULL || slot_idx >= hdr->slot_cap ||
        model_slot >= hdr->slice_slot_count) {
        return NULL;
    }
    return &hdr->slice_bos[
        ((size_t)slot_idx * (size_t)hdr->slice_slot_count) + (size_t)model_slot];
}

static bool runner_bo_is_synthetic(const litenpu_bo_t *bo)
{
    return (bo != NULL &&
            (bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE ||
             bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN ||
             bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT));
}

static bool runner_workspace_has_onchip_slots(const litenpu_rt_workspace_t *ws,
                                               const litenpu_rt_model_t *rt)
{
    uint32_t i;

    if (ws == NULL || rt == NULL) {
        return true;
    }
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        const litenpu_rt_slot_t *wss = litenpu_rt_workspace_get_slot(ws, i);
        if (ms == NULL || wss == NULL) {
            return true;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return true;
        }
    }
    return false;
}

static int runner_ws_slice_geometry(
    const litenpu_runner_t *r,
    uint32_t                slot,
    uint64_t               *base_out,
    uint64_t               *stride_out,
    uint64_t               *item_off_out,
    bool                   *shared_parent_out)
{
    const litenpu_rt_slot_t *ms;
    const litenpu_rt_slot_t *wss;
    int32_t                  pair_fb = -1;
    int32_t                  pair_sib = -1;
    uint32_t                 i;
    uint64_t                 base;
    uint64_t                 stride;
    uint64_t                 item_off = 0ULL;

    if (r == NULL || r->rt_model == NULL || r->ws == NULL ||
        base_out == NULL || stride_out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (item_off_out != NULL) {
        *item_off_out = 0ULL;
    }
    if (shared_parent_out != NULL) {
        *shared_parent_out = false;
    }
    /* Detect a mixed ONCHIP-fallback subview pair sharing one ARENA root. */
    for (i = 0u; i < r->rt_model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms_i = litenpu_rt_model_get_slot(r->rt_model, i);
        const litenpu_rt_slot_t *wss_i = litenpu_rt_workspace_get_slot(r->ws, i);
        uint32_t                 j;

        if (ms_i == NULL || wss_i == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (litenpu_rt_owner_is_model_owned(ms_i->owner_class)) {
            continue;
        }
        if (wss_i->reserved1 != 0u && wss_i->bo != NULL &&
            wss_i->bo->in_use != 0u && wss_i->bo->is_subview != 0u &&
            wss_i->bo->parent != NULL) {
            pair_fb = (int32_t)i;
            for (j = 0u; j < r->rt_model->slot_count; ++j) {
                const litenpu_rt_slot_t *wss_j =
                    litenpu_rt_workspace_get_slot(r->ws, j);
                if (wss_j != NULL && wss_j->bo == wss_i->bo->parent) {
                    pair_sib = (int32_t)j;
                    break;
                }
            }
            break;
        }
    }
    if (pair_fb >= 0 && pair_sib >= 0 &&
        (slot == (uint32_t)pair_fb || slot == (uint32_t)pair_sib)) {
        const litenpu_rt_slot_t *ms_s =
            litenpu_rt_model_get_slot(r->rt_model, (uint32_t)pair_sib);
        const litenpu_rt_slot_t *wss_f =
            litenpu_rt_workspace_get_slot(r->ws, (uint32_t)pair_fb);
        uint64_t base_s;
        uint64_t base_f;
        uint64_t pad_s;
        uint64_t pad_f;

        if (ms_s == NULL || wss_f == NULL ||
            ms_s->plan_size_bytes == 0ULL || ms_s->copies == 0u ||
            ms_s->plan_size_bytes > (UINT64_MAX / (uint64_t)ms_s->copies)) {
            return LITENPU_ERR_BAD_PLAN;
        }
        base_s = ms_s->plan_size_bytes * (uint64_t)ms_s->copies;
        base_f = r->ws->onchip_fallback_slot_bytes;
        if (base_f == 0ULL) {
            base_f = wss_f->bo_size_bytes;
        }
        if (base_f == 0ULL && wss_f->bo != NULL) {
            base_f = wss_f->bo->size_bytes;
        }
        if (base_s == 0ULL || base_f == 0ULL ||
            base_s > (UINT64_MAX - (uint64_t)LITENPU_ALIGN_BYTES + 1ULL) ||
            base_f > (UINT64_MAX - (uint64_t)LITENPU_ALIGN_BYTES + 1ULL)) {
            return (base_s == 0ULL || base_f == 0ULL)
                ? LITENPU_ERR_BAD_PLAN : LITENPU_ERR_BOUNDS;
        }
        pad_s = LITENPU_PAD64(base_s);
        pad_f = LITENPU_PAD64(base_f);
        if (pad_s > (UINT64_MAX - pad_f)) {
            return LITENPU_ERR_BOUNDS;
        }
        stride = pad_s + pad_f;
        if (stride == 0ULL) {
            return LITENPU_ERR_BOUNDS;
        }
        if (slot == (uint32_t)pair_fb) {
            base     = base_f;
            item_off = pad_s;
        } else {
            base     = base_s;
            item_off = 0ULL;
        }
        if (base_out != NULL) {
            *base_out = base;
        }
        if (stride_out != NULL) {
            *stride_out = stride;
        }
        if (item_off_out != NULL) {
            *item_off_out = item_off;
        }
        if (shared_parent_out != NULL) {
            *shared_parent_out = true;
        }
        return LITENPU_OK;
    }
    ms = litenpu_rt_model_get_slot(r->rt_model, slot);
    wss = litenpu_rt_workspace_get_slot(r->ws, slot);
    if (ms == NULL || wss == NULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (wss->reserved1 != 0u && r->ws->onchip_fallback_slot_bytes != 0ULL) {
        base = r->ws->onchip_fallback_slot_bytes;
    } else {
        if (ms->plan_size_bytes == 0ULL || ms->copies == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (ms->plan_size_bytes > (UINT64_MAX / (uint64_t)ms->copies)) {
            return LITENPU_ERR_BOUNDS;
        }
        base = ms->plan_size_bytes * (uint64_t)ms->copies;
    }
    if (base == 0ULL || base > (UINT64_MAX - (uint64_t)LITENPU_ALIGN_BYTES + 1ULL)) {
        return (base == 0ULL) ? LITENPU_ERR_BAD_PLAN : LITENPU_ERR_BOUNDS;
    }
    stride = LITENPU_PAD64(base);
    if (stride < base || stride == 0ULL) {
        return LITENPU_ERR_BOUNDS;
    }
    *base_out   = base;
    *stride_out = stride;
    return LITENPU_OK;
}

static int runner_async_refresh_slices(litenpu_runner_t *r,
                                       runner_async_hdr_t *hdr)
{
    litenpu_rt_model_t *rt;
    uint32_t            i;
    uint32_t            s;
    bool                changed = (hdr->slice_ready == 0u);

    if (r == NULL || hdr == NULL || r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rt = r->rt_model;
    if (hdr->slice_slot_count != rt->slot_count ||
        rt->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        litenpu_bo_t            *root;
        if (ms == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        root = litenpu_rt_owner_is_model_owned(ms->owner_class)
            ? NULL
            : litenpu_rt_slot_bo(rt, r->ws, i);
        if (hdr->slice_roots[i] != root) {
            changed = true;
        }
    }
    if (!changed) {
        return LITENPU_OK;
    }
    for (s = 0u; s < hdr->slot_cap; ++s) {
        for (i = 0u; i < rt->slot_count; ++i) {
            litenpu_bo_t *v = runner_async_slice_at(hdr, s, i);
            const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
            const litenpu_rt_slot_t *wss =
                litenpu_rt_workspace_get_slot(r->ws, i);
            if (v == NULL || ms == NULL || wss == NULL) {
                return LITENPU_ERR_BAD_PLAN;
            }
            litenpu_drv_memzero(v, sizeof(*v));
            if (s >= r->async_arena_slots ||
                litenpu_rt_owner_is_model_owned(ms->owner_class) ||
                wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
                wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
                continue;
            }
            {
                litenpu_bo_t *root = litenpu_rt_slot_bo(rt, r->ws, i);
                uint64_t base;
                uint64_t stride;
                uint64_t item_off = 0ULL;
                uint64_t off;
                bool shared_parent = false;
                int rc;

                if (root == NULL || root->in_use == 0u) {
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                rc = runner_ws_slice_geometry(r, i, &base, &stride,
                                              &item_off, &shared_parent);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (shared_parent && root->is_subview != 0u &&
                    root->parent != NULL) {
                    root = root->parent;
                }
                if (root->host_ptr == NULL) {
                    return LITENPU_ERR_UNSUPPORTED_OP;
                }
                if ((uint64_t)s > (UINT64_MAX / stride)) {
                    return LITENPU_ERR_BOUNDS;
                }
                off = (uint64_t)s * stride;
                if (off > (UINT64_MAX - item_off)) {
                    return LITENPU_ERR_BOUNDS;
                }
                off += item_off;
                if (off > root->size_bytes ||
                    base > (root->size_bytes - off)) {
                    return LITENPU_ERR_BOUNDS;
                }
                v->dev_addr    = root->dev_addr + off;
                v->size_bytes  = base;
                v->alloc_bytes = base;
                v->sub_offset  = root->sub_offset + off;
                v->host_ptr    = (void *)((uint8_t *)root->host_ptr + (size_t)off);
                v->parent      = shared_parent ? root : NULL;
                v->ref_count   = 1u;
                v->pin_count   = 0u;
                v->owner_core  = root->owner_core;
                v->generation  = root->generation;
                v->slot_index  = root->slot_index;
                v->partition   = root->partition;
                v->space_id    = root->space_id;
                v->is_subview  = shared_parent ? 1u : 0u;
                v->in_use      = 1u;
                v->is_imported = 0u;
                v->reserved    = (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE;
                v->owner_dev   = root->owner_dev;
            }
        }
    }
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        hdr->slice_roots[i] = (ms != NULL && !litenpu_rt_owner_is_model_owned(ms->owner_class))
            ? litenpu_rt_slot_bo(rt, r->ws, i) : NULL;
    }
    hdr->slice_ready = 1u;
    return LITENPU_OK;
}

static runner_io_cache_t *runner_cache_prepare(const litenpu_runner_t *runner)
{
    runner_io_cache_t       *c = runner_cache_ptr(runner);
    runner_cache_model_key_t mk;

    if (c == NULL) {
        return NULL;
    }
    /* The runner cache is bound to one immutable runtime model for its
     * lifetime; pointer-identity plus magic/version are sufficient once
     * initialized (no per-call full key rebuild). */
    if (c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
        c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION &&
        c->model_key_valid != 0u &&
        c->model_key.model == runner->rt_model) {
        return c;
    }
    runner_cache_model_key_build(runner->rt_model, &mk);
    litenpu_drv_memzero(c, sizeof(*c));
    c->magic   = (uint32_t)LITENPU_RUNNER_CACHE_MAGIC;
    c->version = (uint32_t)LITENPU_RUNNER_CACHE_VERSION;
    c->model_key = mk;
    c->model_key_valid = 1u;
    return c;
}

static uint64_t runner_binding_overrides_sig(
    const litenpu_runner_t            *runner,
    const litenpu_rt_slot_overrides_t *overrides)
{
    uint64_t h = LITENPU_RUNNER_SIG_SEED;
    uint32_t bo_epoch = 0u;
    uint32_t i;

    if (runner == NULL || runner->rt_model == NULL) {
        return 1ULL;
    }
    if (runner->dev != NULL) {
        bo_epoch = litenpu_dev_bo_epoch_load(runner->dev);
    }
    h = runner_sig_mix(h, (runner->ws != NULL)
        ? (uint64_t)runner_ws_mutation_generation(runner->ws)
        : 0ULL);
    h = runner_sig_mix(h, (runner->ws != NULL)
        ? (uint64_t)runner_ws_sync_bind_version(runner->ws)
        : 0ULL);
    h = runner_sig_mix(h, (uint64_t)bo_epoch);
    if (overrides == NULL) {
        h = runner_sig_mix(h, 0ULL);
    } else {
        for (i = 0u; i < runner->rt_model->slot_count &&
                     i < (uint32_t)LITENPU_RT_MAX_SLOTS; ++i) {
            const litenpu_bo_t *bo = overrides->slot_bos[i];
            h = runner_sig_mix(h, (uint64_t)i + 1ULL);
            h = runner_sig_mix(h, (uint64_t)((overrides->no_pin_mask >> i) & 1u));
            if (bo == NULL) {
                h = runner_sig_mix(h, 0ULL);
                continue;
            }
            h = runner_sig_mix(h, (uint64_t)(uintptr_t)bo);
            h = runner_sig_mix(h, (uint64_t)bo->generation);
            h = runner_sig_mix(h, (uint64_t)bo->in_use);
            h = runner_sig_mix(h, (uint64_t)bo->space_id);
            h = runner_sig_mix(h, (uint64_t)bo->is_subview);
            h = runner_sig_mix(h, (uint64_t)bo->reserved);
            h = runner_sig_mix(h, (uint64_t)(uintptr_t)bo->parent);
            h = runner_sig_mix(h, bo->dev_addr);
            h = runner_sig_mix(h, bo->size_bytes);
            h = runner_sig_mix(h, bo->sub_offset);
            h = runner_sig_mix(h, (uint64_t)bo->slot_index);
            h = runner_sig_mix(h, (uint64_t)bo->partition);
            h = runner_sig_mix(h, overrides->slot_offsets[i]);
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

static int runner_get_binding_table_cached(
    litenpu_runner_t                 *runner,
    const litenpu_rt_slot_overrides_t *overrides,
    litenpu_binding_table_t          *bt_out)
{
    runner_io_cache_t *c;
    uint64_t           sig;
    uint32_t           i;
    int                rc;

    if (runner == NULL || runner->rt_model == NULL || bt_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!litenpu_rt_workspace_sync_begin(runner->ws)) {
        return litenpu_rt_workspace_build_binding_table_ex(
            runner->rt_model, runner->ws, overrides, bt_out);
    }
    sig = runner_binding_overrides_sig(runner, overrides);
    c = runner_cache_prepare(runner);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BINDING_CACHE_SLOTS; ++i) {
            if (c->binding_cache[i].sig == sig) {
                *bt_out = c->binding_cache[i].bt;
                return LITENPU_OK;
            }
        }
    }
    rc = litenpu_rt_workspace_build_binding_table_ex(
        runner->rt_model, runner->ws, overrides, bt_out);
    if (rc == LITENPU_OK && c != NULL) {
        uint32_t use = c->binding_rr &
                       ((uint32_t)LITENPU_RUNNER_BINDING_CACHE_SLOTS - 1u);
        c->binding_rr = (use + 1u) &
                        ((uint32_t)LITENPU_RUNNER_BINDING_CACHE_SLOTS - 1u);
        c->binding_cache[use].sig = sig;
        c->binding_cache[use].bt  = *bt_out;
    }
    return rc;
}

static void runner_cache_invalidate_ws_dependent(runner_io_cache_t *c)
{
    if (c == NULL) {
        return;
    }
    c->baked_valid = 0u;
    litenpu_drv_memzero(c->tpl_valid, sizeof(c->tpl_valid));
    litenpu_drv_memzero(&c->override_cache, sizeof(c->override_cache));
    litenpu_drv_memzero(c->direct_cache, sizeof(c->direct_cache));
    litenpu_drv_memzero(c->binding_cache, sizeof(c->binding_cache));
    c->direct_rr = 0u;
    c->binding_rr = 0u;
}

static void runner_bindings_mark_synced(litenpu_runner_t *r)
{
    const litenpu_rt_sync_state_t *sync;

    if (r == NULL || r->ws == NULL) {
        return;
    }
    sync = r->ws->sync_state;
    if (sync == NULL) {
        return;
    }
    r->bindings_cache_mutation = sync->mutation_generation;
    r->bindings_cache_version = sync->bind_version;
    r->bindings_cache_bo_epoch = sync->bind_epoch_seen;
    r->bindings_cache_valid = 1u;
}

/*
 * Workspace lifecycle entry guard: validate/recover workspace-owned BOs and
 * refresh the runner-owned static scheduler binding table whenever workspace
 * BO recovery/grow changed any slot binding or generation.  The warm fast path
 * mirrors `litenpu_rt_workspace_sync_begin()`'s memoized checks directly and
 * returns without calling it when the cached binding snapshot and BO epoch are
 * still current, avoiding an extra per-entry/per-item sync_begin call that the
 * runtime probe counts and timing gates measure.  Any version/generation/epoch
 * change (including P4.S2 recovery/grow/reinit) falls through to sync_begin and
 * binding-table refresh.
 */
static int runner_sync_workspace_bindings(litenpu_runner_t *r)
{
    const litenpu_rt_workspace_t *ws;
    const litenpu_rt_sync_state_t *sync;
    uint32_t epoch;
    uint32_t mut;
    uint32_t ver;
    int      rc;

    if (r == NULL || r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    ws = r->ws;
    sync = ws->sync_state;
    if (sync != NULL && r->bindings_cache_valid != 0u &&
        ws->initialized && ws->dev != NULL &&
        ws->lifecycle_state == (uint8_t)LITENPU_RT_WS_STATE_READY &&
        r->bindings_cache_mutation == sync->mutation_generation &&
        r->bindings_cache_version == sync->bind_version) {
        epoch = litenpu_dev_bo_epoch_load(ws->dev);
        if (ws->bo_epoch_valid && sync->bind_epoch_valid &&
            sync->bind_valid &&
            sync->bind_slot_count == ws->slot_count &&
            ws->slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS &&
            ws->bo_epoch_seen == epoch &&
            sync->bind_epoch_seen == epoch &&
            r->bindings_cache_bo_epoch == epoch) {
            return LITENPU_OK;
        }
    }
    if (!litenpu_rt_workspace_sync_begin(ws)) {
        const lp_load_diag_t *d = litenpu_rt_workspace_get_diag(ws);
        return (d != NULL && d->code != LITENPU_OK)
            ? (int)d->code
            : LITENPU_ERR_BAD_PLAN;
    }
    sync = ws->sync_state;
    if (sync == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    mut = sync->mutation_generation;
    ver = sync->bind_version;
    if (r->bindings_cache_valid == 0u ||
        r->bindings_cache_mutation != mut ||
        r->bindings_cache_version != ver ||
        r->bindings_cache_bo_epoch != sync->bind_epoch_seen) {
        rc = litenpu_rt_workspace_build_binding_table(r->rt_model, ws,
                                                      &r->bindings);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    /* Always refresh the snapshot epoch after a full sync_begin validation
     * (including reinit/grow recovery where version/generation may replay). */
    runner_bindings_mark_synced(r);
    return LITENPU_OK;
}


#define RUNNER_CACHE_SET(dst, val) \
    do { \
        if ((dst) != (val)) { \
            (dst) = (val); \
            changed = true; \
        } \
    } while (0)

static bool runner_cache_ws_sync(
    const litenpu_runner_t *runner,
    runner_io_cache_t      *c)
{
    const litenpu_rt_model_t     *model;
    const litenpu_rt_workspace_t *ws;
    const litenpu_device_t       *dev;
    bool                          changed = false;
    bool                          stale   = false;
    bool                          usable;
    uint32_t                      bo_epoch = 0u;
    uint32_t                      num_cores = 0u;
    uint32_t                      i;

    if (runner == NULL || c == NULL || runner->rt_model == NULL ||
        runner->ws == NULL) {
        return false;
    }
    model = runner->rt_model;
    ws    = runner->ws;
    dev   = runner->dev;
    changed = (c->ws_key_valid == 0u);
    usable = (ws->model == model && ws->initialized &&
              ws->slot_count <= (uint32_t)LITENPU_RT_MAX_SLOTS &&
              ws->slot_count <= (uint32_t)model->slot_count);
    if (dev != NULL) {
        num_cores = dev->num_cores;
        if (num_cores > (uint32_t)LITENPU_MAX_CORES) {
            usable = false;
            num_cores = (uint32_t)LITENPU_MAX_CORES;
        }
    } else {
        usable = false;
    }
    if (!usable) {
        runner_cache_invalidate_ws_dependent(c);
        c->ws_usable = 0u;
        return false;
    }
    bo_epoch = litenpu_dev_bo_epoch_load(dev);
    if (c->ws_key_valid != 0u && c->ws_usable != 0u &&
        c->ws_key.model == model && c->ws_key.ws == ws &&
        c->ws_key.dev == dev &&
        c->ws_key.slot_count == ws->slot_count &&
        c->ws_key.num_cores == num_cores &&
        c->ws_key.initialized == (uint8_t)(ws->initialized ? 1u : 0u) &&
        c->ws_key.ws_mutation_generation ==
            runner_ws_mutation_generation(ws) &&
        c->ws_key.dev_bo_epoch == bo_epoch) {
        return true;
    }

    RUNNER_CACHE_SET(c->ws_key.model, model);
    RUNNER_CACHE_SET(c->ws_key.ws, ws);
    RUNNER_CACHE_SET(c->ws_key.dev, dev);
    RUNNER_CACHE_SET(c->ws_key.slot_count, ws->slot_count);
    RUNNER_CACHE_SET(c->ws_key.num_cores, num_cores);
    RUNNER_CACHE_SET(c->ws_key.ws_mutation_generation,
                     runner_ws_mutation_generation(ws));
    RUNNER_CACHE_SET(c->ws_key.dev_bo_epoch, bo_epoch);
    RUNNER_CACHE_SET(c->ws_key.initialized, (uint8_t)(ws->initialized ? 1u : 0u));
    RUNNER_CACHE_SET(c->ws_key.reserved[0], 0u);
    RUNNER_CACHE_SET(c->ws_key.reserved[1], 0u);
    RUNNER_CACHE_SET(c->ws_key.reserved[2], 0u);

    for (i = 0u; i < (uint32_t)LITENPU_RT_MAX_SLOTS; ++i) {
        const litenpu_rt_slot_t *ms = NULL;
        const litenpu_rt_slot_t *wss = NULL;
        const litenpu_bo_t      *bo = NULL;
        uint8_t                  live = 0u;
        uint8_t                  owner = 0u;
        uint8_t                  ms_space = 0u;
        uint8_t                  onchip = 0u;
        uint64_t                 dev_addr = 0ULL;
        uint64_t                 size_bytes = 0ULL;
        uint32_t                 gen = 0u;
        uint8_t                  space_id = 0u;

        if (i < ws->slot_count) {
            ms = litenpu_rt_model_get_slot(model, i);
            if (ms == NULL) {
                stale = true;
            } else {
                owner    = ms->owner_class;
                ms_space = ms->space_id;
                onchip   = ms->layout_onchip;
                if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
                    bo = ms->bo;
                    live = (bo == NULL || bo->in_use != 0u) ? 1u : 0u;
                } else {
                    wss = litenpu_rt_workspace_get_slot(ws, i);
                    if (wss == NULL) {
                        stale = true;
                    } else {
                        bo = wss->bo;
                        if (bo == NULL) {
                            live = 1u;
                        } else {
                            live = (bo->in_use != 0u &&
                                    wss->bo_generation != 0u &&
                                    bo->generation == wss->bo_generation &&
                                    bo->space_id == wss->space_id) ? 1u : 0u;
                            if (live == 0u) {
                                stale = true;
                            }
                        }
                    }
                }
            }
            if (bo != NULL) {
                dev_addr   = bo->dev_addr;
                size_bytes = bo->size_bytes;
                gen        = bo->generation;
                space_id   = bo->space_id;
            }
        }
        RUNNER_CACHE_SET(c->ws_key.slot_bo[i], bo);
        RUNNER_CACHE_SET(c->ws_key.slot_dev_addr[i], dev_addr);
        RUNNER_CACHE_SET(c->ws_key.slot_size_bytes[i], size_bytes);
        RUNNER_CACHE_SET(c->ws_key.slot_generation[i], gen);
        RUNNER_CACHE_SET(c->ws_key.slot_space_id[i], space_id);
        RUNNER_CACHE_SET(c->ws_key.slot_live[i], live);
        RUNNER_CACHE_SET(c->ws_key.slot_ms_owner[i], owner);
        RUNNER_CACHE_SET(c->ws_key.slot_ms_space[i], ms_space);
        RUNNER_CACHE_SET(c->ws_key.slot_ms_onchip[i], onchip);
    }

    {
        const litenpu_bo_t *ebo = ws->onchip_extra_bo;
        uint8_t             elive = 1u;
        uint64_t            edev = 0ULL;
        uint64_t            esize = 0ULL;
        uint32_t            egen = 0u;
        uint8_t             espace = 0u;

        if (ebo != NULL) {
            elive = (ebo->in_use != 0u &&
                     ws->onchip_extra_generation != 0u &&
                     ebo->generation == ws->onchip_extra_generation &&
                     ebo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) ? 1u : 0u;
            edev   = ebo->dev_addr;
            esize  = ebo->size_bytes;
            egen   = ebo->generation;
            espace = ebo->space_id;
            if (elive == 0u) {
                stale = true;
            }
        }
        RUNNER_CACHE_SET(c->ws_key.extra_bo, ebo);
        RUNNER_CACHE_SET(c->ws_key.extra_dev_addr, edev);
        RUNNER_CACHE_SET(c->ws_key.extra_size_bytes, esize);
        RUNNER_CACHE_SET(c->ws_key.extra_generation, egen);
        RUNNER_CACHE_SET(c->ws_key.extra_space_id, espace);
        RUNNER_CACHE_SET(c->ws_key.extra_live, elive);
        RUNNER_CACHE_SET(c->ws_key.extra_reserved[0], 0u);
        RUNNER_CACHE_SET(c->ws_key.extra_reserved[1], 0u);
    }

    for (i = 0u; i < (uint32_t)LITENPU_MAX_CORES; ++i) {
        uint64_t raddr = 0ULL;
        uint64_t rbytes = 0ULL;
        if (dev != NULL && i < dev->num_cores) {
            raddr  = dev->cores[i].ring_dev_addr;
            rbytes = dev->cores[i].ring_alloc_bytes;
        }
        RUNNER_CACHE_SET(c->ws_key.ring_dev_addr[i], raddr);
        RUNNER_CACHE_SET(c->ws_key.ring_alloc_bytes[i], rbytes);
    }
    /* The key already holds the pre-scan epoch snapshot; a bump during this scan
     * leaves it stale and forces the next caller to rebuild. */
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(dev, 3u);

    if (changed) {
        runner_cache_invalidate_ws_dependent(c);
        c->ws_key_valid = 1u;
    }
    c->ws_usable = (usable && !stale) ? 1u : 0u;
    return (c->ws_usable != 0u);
}

#undef RUNNER_CACHE_SET

static bool runner_baked_cache_lookup(
    const litenpu_runner_t *runner,
    const uint8_t          *dst,
    uint32_t                len,
    uint64_t                sig)
{
    runner_io_cache_t *c;

    if (runner == NULL || dst == NULL) {
        return false;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL || !runner_cache_ws_sync(runner, c)) {
        return false;
    }
    return (c->baked_valid != 0u &&
            c->baked_dst == dst &&
            c->baked_len == len &&
            c->baked_sig == sig);
}

static void runner_baked_cache_store(
    const litenpu_runner_t *runner,
    const uint8_t          *dst,
    uint32_t                len,
    uint64_t                sig)
{
    runner_io_cache_t *c;

    if (runner == NULL || dst == NULL) {
        return;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL) {
        return;
    }
    c->baked_valid = 0u;
    if (!runner_cache_ws_sync(runner, c)) {
        return;
    }
    c->baked_dst   = dst;
    c->baked_len   = len;
    c->baked_sig   = sig;
    c->baked_valid = 1u;
}

static void runner_baked_cache_invalidate(const litenpu_runner_t *runner)
{
    runner_io_cache_t *c = runner_cache_ptr(runner);

    if (c != NULL &&
        c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
        c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION) {
        c->baked_valid = 0u;
    }
}

static bool runner_async_slot_any_active(const litenpu_runner_t *r,
                                         const runner_async_hdr_t *hdr)
{
    uint32_t i;
    if (r == NULL || hdr == NULL) {
        return false;
    }
    for (i = 0u; i < hdr->slot_cap; ++i) {
        const runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
        if (st != NULL && st->active != 0u) {
            return true;
        }
    }
    return false;
}

static int runner_async_ensure_slices(litenpu_runner_t *r,
                                      uint32_t           want,
                                      uint32_t          *achieved_out)
{
    runner_async_hdr_t *hdr;
    uint32_t            target;
    uint32_t            n;
    int                 rc = LITENPU_OK;
    int                 grow_rc = LITENPU_ERR_NO_MEM;

    if (achieved_out != NULL) {
        *achieved_out = 0u;
    }
    if (r == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (achieved_out != NULL) {
        *achieved_out = r->async_arena_slots;
    }
    if (r->ws == NULL || r->rt_model == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    hdr = runner_async_state_get(r);
    if (hdr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (want <= r->async_arena_slots) {
        return runner_async_refresh_slices(r, hdr);
    }
    if (want > hdr->slot_cap) {
        want = hdr->slot_cap;
    }
    if (want <= r->async_arena_slots) {
        return runner_async_refresh_slices(r, hdr);
    }
    if (runner_async_slot_any_active(r, hdr) || runner_batch_any_active(r)) {
        return LITENPU_OK; /* Never grow workspace roots while DMA may use them. */
    }
    if (r->has_width64_reloc != 0u ||
        r->rt_model->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return LITENPU_OK;
    }
    if (runner_workspace_has_onchip_slots(r->ws, r->rt_model) &&
        r->ws->allow_onchip_ddr_fallback == 0u) {
        return LITENPU_OK;
    }
    /* Require host-visible workspace roots for synthetic slice views. Actual
     * ONCHIP slots are demoted to DDR fallback by grow_slices when allowed. */
    for (n = 0u; n < r->rt_model->slot_count; ++n) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(r->rt_model, n);
        const litenpu_rt_slot_t *wss = litenpu_rt_workspace_get_slot(r->ws, n);
        litenpu_bo_t            *root;
        if (ms == NULL || wss == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            continue;
        }
        root = litenpu_rt_slot_bo(r->rt_model, r->ws, n);
        if (root == NULL || root->host_ptr == NULL) {
            return LITENPU_OK;
        }
    }
    {
        uint32_t gen_before = runner_ws_mutation_generation(r->ws);
        target = want;
        while (target > r->async_arena_slots) {
            grow_rc = litenpu_rt_workspace_grow_slices(r->ws, target);
            if (grow_rc == LITENPU_OK) {
                break;
            }
            if (target > 2u && (target - 1u) > r->async_arena_slots) {
                target = 2u;
                continue;
            }
            target = r->async_arena_slots;
            break;
        }
        if (grow_rc != LITENPU_OK || target <= r->async_arena_slots) {
            if (achieved_out != NULL) {
                *achieved_out = r->async_arena_slots;
            }
            return LITENPU_OK;
        }
        if (runner_ws_mutation_generation(r->ws) != gen_before) {
            runner_batch_invalidate_slices(r);
        }
    }
    r->async_arena_slots = target;
    hdr->slice_ready = 0u;
    rc = litenpu_rt_workspace_build_binding_table(r->rt_model, r->ws,
                                                  &r->bindings);
    if (rc != LITENPU_OK) {
        if (achieved_out != NULL) {
            *achieved_out = r->async_arena_slots;
        }
        return rc;
    }
    runner_bindings_mark_synced(r);
    {
        runner_io_cache_t *c = runner_cache_prepare(r);
        if (c != NULL) {
            (void)runner_cache_ws_sync(r, c);
        }
    }
    rc = runner_async_refresh_slices(r, hdr);
    if (achieved_out != NULL) {
        *achieved_out = r->async_arena_slots;
    }
    return rc;
}

uint32_t litenpu_runner_ensure_arena_slots(litenpu_runner_t *runner,
                                           uint32_t          want)
{
    uint32_t achieved = 0u;
    if (runner == NULL) {
        return 0u;
    }
    if (want == 0u) {
        want = 1u;
    }
    if (runner_async_ensure_slices(runner, want, &achieved) != LITENPU_OK) {
        return runner->async_arena_slots;
    }
    return achieved;
}

static bool runner_has_multi_async(const litenpu_runner_t *r)
{
    return (r != NULL && runner_async_state_get(r) != NULL);
}

static void runner_refresh_async_active(litenpu_runner_t *r)
{
    runner_async_hdr_t *hdr;

    if (r == NULL) {
        return;
    }
    hdr = runner_async_state_get(r);
    r->async_active = (hdr != NULL && runner_async_slot_any_active(r, hdr));
}

static bool runner_cache_template_lookup(
    litenpu_runner_t                  *runner,
    uint32_t                           slice_idx,
    const litenpu_rt_slot_overrides_t *overrides,
    const uint8_t                     *dst,
    uint64_t                           cap,
    uint32_t                           len)
{
    runner_io_cache_t *c;
    uint64_t           sig = 0ULL;
    int                rc;

    if (runner == NULL || overrides == NULL || dst == NULL ||
        slice_idx >= (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return false;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL || !runner_cache_ws_sync(runner, c)) {
        return false;
    }
    if (c->tpl_valid[slice_idx] == 0u ||
        c->tpl_dst[slice_idx] != dst ||
        c->tpl_cap[slice_idx] != cap ||
        c->tpl_len[slice_idx] != len) {
        return false;
    }
    rc = runner_template_sig_stream(runner, overrides, &sig);
    if (rc != LITENPU_OK) {
        return false;
    }
    return c->tpl_sig[slice_idx] == sig;
}

static void runner_cache_template_invalidate_slice(
    const litenpu_runner_t *runner,
    uint32_t                slice_idx)
{
    runner_io_cache_t *c = runner_cache_ptr(runner);

    if (c != NULL &&
        c->magic == (uint32_t)LITENPU_RUNNER_CACHE_MAGIC &&
        c->version == (uint32_t)LITENPU_RUNNER_CACHE_VERSION &&
        slice_idx < (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        c->tpl_valid[slice_idx] = 0u;
    }
}

static void runner_cache_template_store(
    litenpu_runner_t                  *runner,
    uint32_t                           slice_idx,
    const litenpu_rt_slot_overrides_t *overrides,
    const uint8_t                     *dst,
    uint64_t                           cap,
    uint32_t                           len)
{
    runner_io_cache_t *c;
    uint64_t           sig = 0ULL;

    if (runner == NULL || overrides == NULL || dst == NULL ||
        slice_idx >= (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return;
    }
    c = runner_cache_prepare(runner);
    if (c == NULL) {
        return;
    }
    c->tpl_valid[slice_idx] = 0u;
    if (!runner_cache_ws_sync(runner, c)) {
        return;
    }
    if (runner_template_sig_stream(runner, overrides, &sig) != LITENPU_OK) {
        return;
    }
    c->tpl_dst[slice_idx]   = dst;
    c->tpl_cap[slice_idx]   = cap;
    c->tpl_len[slice_idx]   = len;
    c->tpl_sig[slice_idx]   = sig;
    c->tpl_valid[slice_idx] = 1u;
}

static int runner_liveness_plan_cached(
    const litenpu_runner_t    *runner,
    uint8_t                    is_output,
    uint32_t                   io_idx,
    litenpu_liveness_result_t *out)
{
    runner_io_cache_t *c = NULL;
    uint32_t           i;
    uint32_t           use = 0u;
    bool               have_free = false;
    int                rc;

    if (runner == NULL || runner->rt_model == NULL || out == NULL) {
        if (out != NULL) {
            litenpu_drv_memzero(out, sizeof(*out));
        }
        return LITENPU_ERR_NULL_PTR;
    }
    c = runner_cache_prepare(runner);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS; ++i) {
            const runner_cache_plan_entry_t *e = &c->plan_cache[i];
            if (e->valid != 0u && e->is_output == is_output &&
                e->io_idx == io_idx) {
                *out = e->plan;
                return e->rc;
            }
        }
    }
    rc = litenpu_liveness_eval_model_io_plan(runner->rt_model, is_output,
                                             io_idx, out);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS; ++i) {
            if (c->plan_cache[i].valid == 0u) {
                use = i;
                have_free = true;
                break;
            }
        }
        if (!have_free) {
            use = c->plan_rr &
                  ((uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS - 1u);
            c->plan_rr = (use + 1u) &
                         ((uint32_t)LITENPU_RUNNER_PLAN_CACHE_SLOTS - 1u);
        }
        {
            runner_cache_plan_entry_t *e = &c->plan_cache[use];
            e->valid     = 1u;
            e->is_output = is_output;
            e->io_idx    = io_idx;
            e->rc        = rc;
            e->plan      = *out;
        }
    }
    return rc;
}

static bool runner_cache_live_key_matches(
    const runner_cache_live_entry_t     *e,
    uint8_t                              is_output,
    uint32_t                             io_idx,
    const litenpu_tensor_view_t         *view,
    const litenpu_io_info_t             *info,
    const litenpu_liveness_view_req_t   *req)
{
    if (e->valid == 0u || e->key.is_output != is_output ||
        e->key.io_idx != io_idx) {
        return false;
    }
    if (e->key.info_ptr != info &&
        !runner_cache_info_eq(&e->key.info, info)) {
        return false;
    }
    if (e->key.view.bo != view->bo || e->key.view.data != view->data ||
        e->key.bo.bo != view->bo) {
        return false;
    }
    if (!runner_cache_view_matches(view, &e->key.view)) {
        return false;
    }
    if (!runner_cache_req_matches(req, &e->key.req)) {
        return false;
    }
    return runner_cache_bo_key_matches(&e->key.bo, view->bo);
}

static void runner_cache_live_store(
    runner_io_cache_t                 *c,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const litenpu_liveness_view_req_t *req,
    bool                               ok,
    const litenpu_liveness_result_t   *lv)
{
    uint32_t i;
    uint32_t use = 0u;
    bool     have_free = false;
    runner_cache_live_entry_t *e;

    if (c == NULL) {
        return;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS; ++i) {
        if (c->live_cache[i].valid == 0u) {
            use = i;
            have_free = true;
            break;
        }
    }
    if (!have_free) {
        use = c->live_rr & ((uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS - 1u);
        c->live_rr = (use + 1u) &
                     ((uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS - 1u);
    }
    e = &c->live_cache[use];
    litenpu_drv_memzero(e, sizeof(*e));
    e->valid          = 1u;
    e->ok             = ok ? 1u : 0u;
    e->key.is_output  = is_output;
    e->key.io_idx     = io_idx;
    e->key.info       = *info;
    e->key.info_ptr   = info;
    runner_cache_view_key_build(view, &e->key.view);
    runner_cache_req_key_build(req, &e->key.req);
    runner_cache_bo_key_build(view->bo, &e->key.bo);
    e->lv = *lv;
}

bool litenpu_runner_liveness_cached(
    const litenpu_runner_t            *runner,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const litenpu_liveness_view_req_t *req,
    litenpu_liveness_result_t         *lv_out)
{
    litenpu_liveness_result_t local;
    litenpu_liveness_result_t plan;
    runner_io_cache_t        *c = NULL;
    uint32_t                  i;
    bool                      ok;
    int                       rc;

    if (lv_out == NULL) {
        lv_out = &local;
    }
    litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    if (runner == NULL || runner->rt_model == NULL || view == NULL ||
        info == NULL || req == NULL) {
        return false;
    }
    c = runner_cache_prepare(runner);
    if (c != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_LIVE_CACHE_SLOTS; ++i) {
            const runner_cache_live_entry_t *e = &c->live_cache[i];
            if (runner_cache_live_key_matches(e, is_output, io_idx,
                                              view, info, req)) {
                *lv_out = e->lv;
                return (e->ok != 0u);
            }
        }
    }
    rc = runner_liveness_plan_cached(runner, is_output, io_idx, &plan);
    if (rc != LITENPU_OK) {
        *lv_out = plan;
        return false;
    }
    litenpu_liveness_apply_view_req(&plan, req, lv_out);
    ok = (lv_out->eligible != false);
    if (c != NULL) {
        runner_cache_live_store(c, is_output, io_idx, view, info, req,
                                ok, lv_out);
    }
    return ok;
}

static bool runner_cache_direct_key_matches(
    const runner_cache_direct_entry_t *e,
    uint8_t                            is_output,
    uint8_t                            native_prepack,
    uint32_t                           io_idx,
    const litenpu_io_info_t           *info,
    const litenpu_bo_t                *bo,
    const void                        *desc_data)
{
    if (e->valid == 0u || e->key.is_output != is_output ||
        e->key.native_prepack != native_prepack ||
        e->key.io_idx != io_idx || e->key.desc_data != desc_data) {
        return false;
    }
    if (e->key.bo.bo != bo) {
        return false;
    }
    if (e->key.info_ptr != info &&
        !runner_cache_info_eq(&e->key.info, info)) {
        return false;
    }
    return runner_cache_bo_key_matches(&e->key.bo, bo);
}

static void runner_cache_direct_store(
    runner_io_cache_t                 *c,
    uint8_t                            is_output,
    uint8_t                            native_prepack,
    uint32_t                           io_idx,
    const litenpu_io_info_t           *info,
    const litenpu_bo_t                *bo,
    const void                        *desc_data,
    bool                               eligible)
{
    uint32_t i;
    uint32_t use = 0u;
    bool     have_free = false;
    runner_cache_direct_entry_t *e;

    if (c == NULL) {
        return;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS; ++i) {
        if (c->direct_cache[i].valid == 0u) {
            use = i;
            have_free = true;
            break;
        }
    }
    if (!have_free) {
        use = c->direct_rr &
              ((uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS - 1u);
        c->direct_rr = (use + 1u) &
                       ((uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS - 1u);
    }
    e = &c->direct_cache[use];
    litenpu_drv_memzero(e, sizeof(*e));
    e->valid           = 1u;
    e->eligible        = eligible ? 1u : 0u;
    e->key.is_output   = is_output;
    e->key.native_prepack = native_prepack;
    e->key.io_idx      = io_idx;
    e->key.desc_data   = desc_data;
    e->key.info_ptr    = info;
    e->key.info        = *info;
    runner_cache_bo_key_build(bo, &e->key.bo);
}

static bool runner_cache_override_lookup(
    const runner_io_cache_t            *c,
    const litenpu_runner_in_t          *in,
    uint32_t                            in_flags,
    const litenpu_runner_out_t         *out,
    bool                               *direct_in_out,
    bool                               *direct_out_out)
{
    if (c == NULL || c->override_cache.valid == 0u || in == NULL ||
        out == NULL) {
        return false;
    }
    if (c->override_cache.input_desc != (const void *)in->data ||
        c->override_cache.output_desc != (const void *)out->data ||
        c->override_cache.input_flags != in_flags) {
        return false;
    }
    if (!runner_cache_bo_key_matches(&c->override_cache.input_bo,
                                     in->bo_opt)) {
        return false;
    }
    if (!runner_cache_bo_key_matches(&c->override_cache.output_bo,
                                     out->bo_opt)) {
        return false;
    }
    if (direct_in_out != NULL) {
        *direct_in_out = (c->override_cache.direct_in != 0u);
    }
    if (direct_out_out != NULL) {
        *direct_out_out = (c->override_cache.direct_out != 0u);
    }
    return true;
}

static void runner_cache_override_store(
    runner_io_cache_t          *c,
    const litenpu_runner_in_t  *in,
    uint32_t                    in_flags,
    const litenpu_runner_out_t *out,
    bool                        direct_in,
    bool                        direct_out)
{
    if (c == NULL || in == NULL || out == NULL) {
        return;
    }
    litenpu_drv_memzero(&c->override_cache, sizeof(c->override_cache));
    c->override_cache.valid       = 1u;
    c->override_cache.direct_in   = direct_in ? 1u : 0u;
    c->override_cache.direct_out  = direct_out ? 1u : 0u;
    c->override_cache.input_flags = in_flags;
    c->override_cache.input_desc  = (const void *)in->data;
    c->override_cache.output_desc = (const void *)out->data;
    runner_cache_bo_key_build(in->bo_opt, &c->override_cache.input_bo);
    runner_cache_bo_key_build(out->bo_opt, &c->override_cache.output_bo);
}

/*
 * Imported caller output BOs may not have a backend DMA slab mapping until a
 * sync operation primes them (mock/shared external registration); prime the
 * exact output range TO_DEV before hardware writes directly into the BO. This
 * is a sync (not a runner staging copy) and leaves caller guard bytes untouched.
 */
static int runner_prime_direct_output_bo(
    litenpu_runner_t *runner,
    litenpu_bo_t     *bo,
    uint32_t          bytes)
{
    if (runner == NULL || runner->dev == NULL || bo == NULL || bytes == 0u) {
        return LITENPU_OK;
    }
    if (!runner_bo_root_is_imported(bo)) {
        return LITENPU_OK;
    }
    return litenpu_bo_sync_range(runner->dev, bo, 0ULL, (uint64_t)bytes,
                                 (uint32_t)LITENPU_SYNC_TO_DEV);
}

/*
 * Unified coherent direct-input sync decision shared by sync/async-single/
 * async-multi/batch paths: a coherent shared direct input BO is already
 * device-visible (non-device-local coherent IO), so its external TO_DEV
 * boundary sync is redundant. Non-coherent and device-local direct inputs
 * still sync the validated effective storage byte span.
 */
static bool runner_direct_input_coherent_skip(
    const litenpu_runner_t *runner,
    bool                    coherent_io)
{
    return (runner != NULL && coherent_io &&
            runner->caps.mem_is_device_local == 0u);
}

static int runner_sync_direct_input(
    litenpu_runner_t                  *r,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_runner_in_t         *ins,
    uint32_t                           num_in,
    bool                               coherent_io)
{
    litenpu_bo_t *bo;
    uint64_t      sync_len;

    if (runner_direct_input_coherent_skip(r, coherent_io)) {
        return LITENPU_OK;
    }
    if (r == NULL || r->rt_model == NULL || r->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (ins != NULL && overrides != NULL && num_in == 1u &&
        overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] != NULL &&
        r->inputs != NULL && r->plan_info.pure_hw_single_seg &&
        r->plan_info.cpu_fallback_layers == 0u) {
        sync_len = (uint64_t)ins[0].byte_size;
        if (sync_len == 0ULL) {
            sync_len = (uint64_t)r->inputs[0].byte_size;
        }
        bo = overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT];
        if (bo->in_use == 0u ||
            bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (sync_len > bo->size_bytes) {
            return LITENPU_ERR_BOUNDS;
        }
        if (sync_len == 0ULL) {
            return LITENPU_OK;
        }
        return litenpu_bo_sync_range(r->dev, bo, 0ULL, sync_len,
                                     (uint32_t)LITENPU_SYNC_TO_DEV);
    }
    return litenpu_exec_sync_workspace_ex(
        r->rt_model, r->ws, runner_ws_sync_mut(r->ws),
        LITENPU_SYNC_TO_DEV, overrides);
}

static bool runner_bo_aliases_slot_pool(
    const litenpu_runner_t *runner,
    const litenpu_bo_t     *bo)
{
    const litenpu_bo_t *root;
    uint64_t            a0;
    uint64_t            a1;
    uint32_t            i;

    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        bo == NULL) {
        return true;
    }
    root = runner_bo_root(bo);
    if (bo->dev_addr > (UINT64_MAX - bo->size_bytes)) {
        return true;
    }
    a0 = bo->dev_addr;
    a1 = a0 + bo->size_bytes;
    for (i = 0u; i < runner->rt_model->slot_count; ++i) {
        litenpu_bo_t *slot_bo = litenpu_rt_slot_bo(runner->rt_model, runner->ws, i);
        uint64_t      b0;
        uint64_t      b1;
        if (slot_bo == NULL) {
            continue;
        }
        if (runner_bo_root(slot_bo) == root) {
            return true;
        }
        if (slot_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            continue;
        }
        if (slot_bo->dev_addr > (UINT64_MAX - slot_bo->size_bytes)) {
            return true;
        }
        b0 = slot_bo->dev_addr;
        b1 = b0 + slot_bo->size_bytes;
        if (a0 < b1 && b0 < a1) {
            return true;
        }
    }
    if (runner->dev != NULL) {
        uint32_t c;
        for (c = 0u; c < runner->dev->num_cores; ++c) {
            const litenpu_core_state_t *core = &runner->dev->cores[c];
            uint64_t                    b0;
            uint64_t                    b1;
            if (core->ring_alloc_bytes == 0ULL) {
                continue;
            }
            b0 = core->ring_dev_addr;
            if (b0 > (UINT64_MAX - core->ring_alloc_bytes)) {
                return true;
            }
            b1 = b0 + core->ring_alloc_bytes;
            if (a0 < b1 && b0 < a1) {
                return true;
            }
        }
    }
    return false;
}

static bool runner_direct_scan_access_list(
    const litenpu_rt_model_t *rt,
    uint32_t                  slot,
    uint32_t                  access_offset,
    uint32_t                  access_count,
    uint64_t                  a0,
    uint64_t                  a1,
    bool                      is_output,
    bool                     *seen_out)
{
    uint32_t i;

    if (access_count == 0u) {
        return true;
    }
    if (access_offset > rt->loaded.access_count ||
        access_count > (rt->loaded.access_count - access_offset)) {
        return false;
    }
    for (i = 0u; i < access_count; ++i) {
        lp_access_t access;
        uint64_t    start;
        uint64_t    end;
        int         rc;

        litenpu_drv_memzero(&access, sizeof(access));
        rc = lp_load_read_access(&rt->loaded, access_offset + i, &access);
        if (rc != LITENPU_OK || access.mode > (uint8_t)LP_ACCESS_RW) {
            return false;
        }
        if ((uint32_t)access.buffer_slot != slot) {
            continue;
        }
        if (!is_output &&
            (access.mode == (uint8_t)LP_ACCESS_WRITE ||
             access.mode == (uint8_t)LP_ACCESS_RW)) {
            return false;
        }
        start = (uint64_t)access.byte_offset;
        end = start + (uint64_t)access.byte_len;
        if (end < start || start < a0 || end > a1) {
            return false;
        }
        if (seen_out != NULL) {
            *seen_out = true;
        }
    }
    return true;
}

static bool runner_direct_slot_accesses_safe(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint32_t                  span_bytes,
    uint32_t                  slot,
    bool                      is_output)
{
    uint64_t a0;
    uint64_t a1;
    bool     seen = false;
    uint32_t i;

    if (rt == NULL || info == NULL) {
        return false;
    }
    a0 = (uint64_t)info->arena_offset;
    a1 = a0 + (uint64_t)span_bytes;
    if (a1 < a0) {
        return false;
    }
    for (i = 0u; i < rt->loaded.step_count; ++i) {
        lp_step_t step;
        uint32_t  s;
        int       rc;

        litenpu_drv_memzero(&step, sizeof(step));
        rc = lp_load_read_step(&rt->loaded, i, &step);
        if (rc != LITENPU_OK) {
            return false;
        }
        if (!runner_direct_scan_access_list(rt, slot, step.access_offset,
                                            step.access_count, a0, a1,
                                            is_output, &seen)) {
            return false;
        }
        if (step.tile_loop.stage_count == 0u) {
            continue;
        }
        if (step.tile_loop.stage_offset > rt->loaded.stage_count ||
            (uint32_t)step.tile_loop.stage_count >
                (rt->loaded.stage_count - (uint32_t)step.tile_loop.stage_offset)) {
            return false;
        }
        for (s = 0u; s < (uint32_t)step.tile_loop.stage_count; ++s) {
            lp_tile_stage_t stage;
            litenpu_drv_memzero(&stage, sizeof(stage));
            rc = lp_load_read_stage(&rt->loaded,
                                    (uint32_t)step.tile_loop.stage_offset + s,
                                    &stage);
            if (rc != LITENPU_OK) {
                return false;
            }
            if (!runner_direct_scan_access_list(rt, slot, stage.access_offset,
                                                stage.access_count, a0, a1,
                                                is_output, &seen)) {
                return false;
            }
        }
    }
    return seen;
}

static bool runner_direct_io_eligible_uncached(
    litenpu_runner_t        *runner,
    bool                     is_output,
    bool                     native_prepack,
    uint32_t                 io_idx,
    const litenpu_io_info_t *info,
    litenpu_bo_t            *bo,
    const void              *desc_data,
    litenpu_liveness_result_t *lv_out)
{
    litenpu_liveness_view_req_t req;
    litenpu_liveness_result_t   lv;
    litenpu_liveness_result_t   plan;
    const litenpu_rt_slot_t    *ms;
    uint32_t                    expected_slot;
    uint32_t                    eff_bytes;
    uint32_t                    storage_b = 0u;
    uint8_t                     expected_owner;
    int                         rc;

    if (lv_out != NULL) {
        litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    }
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        info == NULL || bo == NULL || info->byte_size == 0u) {
        return false;
    }
    if (native_prepack) {
        bool prepack_req = false;

        if (is_output ||
            info->direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
            info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE ||
            ltr_prepack_meta_cached(info,
                                    runner_io_cache_in(runner, io_idx),
                                    &prepack_req, &storage_b,
                                    NULL, NULL) != 0 ||
            !prepack_req || storage_b == 0u) {
            return false;
        }
        eff_bytes = storage_b;
    } else {
        eff_bytes = info->byte_size;
    }
    expected_slot  = is_output ? (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT
                               : (uint32_t)LITENPU_RUNNER_SLOT_INPUT;
    expected_owner = (uint8_t)(is_output ? LP_BUF_OWNER_OUTPUT
                                         : LP_BUF_OWNER_INPUT);
    if (expected_slot >= (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    if ((info->arena_offset & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return false;
    }
    if (is_output) {
        if (info->direction != (uint8_t)LITENPU_IO_DIR_OUTPUT) {
            return false;
        }
        if (desc_data != NULL && desc_data != (const void *)bo->host_ptr) {
            return false;
        }
    } else if (info->direction != (uint8_t)LITENPU_IO_DIR_INPUT) {
        return false;
    }
    if (bo->in_use == 0u || bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        bo->dev_addr == LITENPU_DEV_ADDR_INVALID) {
        return false;
    }
    if ((bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        bo->host_ptr == NULL || bo->size_bytes < (uint64_t)eff_bytes ||
        bo->dev_addr < (uint64_t)info->arena_offset ||
        (uintptr_t)bo->host_ptr < (uintptr_t)info->arena_offset) {
        return false;
    }
    if (runner_bo_aliases_slot_pool(runner, bo)) {
        return false;
    }
    if (runner_bo_root_is_imported(bo) &&
        (eff_bytes < (uint32_t)LITENPU_ALIGN_BYTES ||
         (eff_bytes & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u)) {
        return false;
    }
    ms = litenpu_rt_model_get_slot(runner->rt_model, expected_slot);
    if (ms == NULL || ms->owner_class != expected_owner ||
        litenpu_rt_owner_is_model_owned(ms->owner_class) ||
        ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        ms->layout_onchip != 0u) {
        return false;
    }
    if (!runner_direct_slot_accesses_safe(runner->rt_model, info, eff_bytes,
                                          expected_slot, is_output)) {
        return false;
    }

    if (native_prepack) {
        uint32_t allowed = (uint32_t)LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE |
                           (uint32_t)LITENPU_LIVENESS_FLAG_INPUT_READ |
                           (uint32_t)LITENPU_LIVENESS_FLAG_HAS_READS |
                           (uint32_t)LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT |
                           (uint32_t)LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE |
                           (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED |
                           (uint32_t)LITENPU_LIVENESS_FLAG_ARENA_REUSE_DISJOINT;

        litenpu_drv_memzero(&lv, sizeof(lv));
        litenpu_drv_memzero(&plan, sizeof(plan));
        rc = runner_liveness_plan_cached(runner, 0u, io_idx, &plan);
        if (rc != LITENPU_OK) {
            return false;
        }
        if (!plan.plan_eligible || plan.alias_conflict_count != 0u ||
            plan.direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
            (uint32_t)plan.buffer_slot != expected_slot ||
            plan.logical_offset != (uint64_t)info->arena_offset ||
            plan.logical_bytes != (uint64_t)info->byte_size ||
            (plan.reason_code != (int)LITENPU_LIVENESS_REASON_OK &&
             plan.reason_code != (int)LITENPU_LIVENESS_REASON_OK_PADDED_CANONICALIZED) ||
            (plan.flags & ~allowed) != 0u ||
            (plan.flags & (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED) == 0u ||
            (plan.flags & (uint32_t)LITENPU_LIVENESS_FLAG_INPUT_READ) == 0u) {
            return false;
        }
        lv = plan;
        lv.plan_eligible = true;
        lv.view_eligible = true;
        lv.eligible = true;
        lv.flags |= (uint32_t)LITENPU_LIVENESS_FLAG_PLAN_ELIGIBLE |
                    (uint32_t)LITENPU_LIVENESS_FLAG_VIEW_ELIGIBLE |
                    (uint32_t)LITENPU_LIVENESS_FLAG_ELIGIBLE;
        lv.reason_code = (int)LITENPU_LIVENESS_REASON_OK;
        lv.reason = litenpu_liveness_reason_str((int)LITENPU_LIVENESS_REASON_OK);
        if (lv_out != NULL) {
            *lv_out = lv;
        }
        return true;
    }

    litenpu_drv_memzero(&req, sizeof(req));
    req.has_view_info             = true;
    req.require_ext_phys          = true;
    req.allow_padded_canonicalize = false;
    req.required_align_bytes      = (uint32_t)LITENPU_ALIGN_BYTES;
    req.view_info.view_dtype      = info->dtype;
    req.view_info.info_dtype      = info->dtype;
    req.view_info.view_layout     = info->layout;
    req.view_info.info_layout     = info->layout;
    req.view_info.layout_xform    = 0u;
    req.view_info.dtype_matches_info = true;
    req.view_info.fp32_boundary_quant = false;
    req.view_info.needs_quant     = false;
    req.view_info.packed4         =
        (info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
         info->dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    req.view_info.is_contiguous   = true;
    req.view_info.phys_addr_valid = true;
    req.view_info.has_bo          = true;
    req.view_info.elem_count      = 0u;
    req.view_info.elem_bytes      = 1u;
    req.view_info.model_byte_size = info->byte_size;
    req.view_info.bo_offset       = 0ULL;
    req.view_info.phys_addr       = bo->dev_addr;
    req.view_info.view_span_bytes = (uint64_t)info->byte_size;

    litenpu_drv_memzero(&lv, sizeof(lv));
    litenpu_drv_memzero(&plan, sizeof(plan));
    rc = runner_liveness_plan_cached(runner,
                                     (uint8_t)(is_output ? 1u : 0u),
                                     io_idx, &plan);
    if (rc != LITENPU_OK) {
        return false;
    }
    litenpu_liveness_apply_view_req(&plan, &req, &lv);
    if (!lv.eligible || !lv.plan_eligible || !lv.view_eligible) {
        return false;
    }
    if (lv.reason_code != (int)LITENPU_LIVENESS_REASON_OK) {
        return false;
    }
    if ((lv.flags & ((uint32_t)LITENPU_LIVENESS_FLAG_RUNTIME_CANONICALIZE |
                     (uint32_t)LITENPU_LIVENESS_FLAG_PADDED_ROW_LAYOUT |
                     (uint32_t)LITENPU_LIVENESS_FLAG_PREPACK_REQUIRED |
                     (uint32_t)LITENPU_LIVENESS_FLAG_ALIAS_OVERLAP |
                     (uint32_t)LITENPU_LIVENESS_FLAG_STATE_INOUT)) != 0u) {
        return false;
    }
    if ((uint32_t)lv.buffer_slot != expected_slot ||
        lv.logical_bytes != (uint64_t)info->byte_size ||
        lv.row_stride_bytes != lv.row_bytes ||
        lv.logical_offset != (uint64_t)info->arena_offset) {
        return false;
    }
    if (lv_out != NULL) {
        *lv_out = lv;
    }
    return true;
}

static bool runner_direct_io_eligible(
    litenpu_runner_t        *runner,
    bool                     is_output,
    bool                     native_prepack,
    uint32_t                 io_idx,
    const litenpu_io_info_t *info,
    litenpu_bo_t            *bo,
    const void              *desc_data,
    litenpu_liveness_result_t *lv_out)
{
    runner_io_cache_t         *c = NULL;
    litenpu_liveness_result_t  lv;
    bool                       cache_usable = false;
    bool                       eligible;
    uint32_t                   i;
    uint8_t                    native_flag = native_prepack ? 1u : 0u;

    if (lv_out != NULL) {
        litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    }
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        info == NULL || bo == NULL || info->byte_size == 0u) {
        return false;
    }
    litenpu_drv_memzero(&lv, sizeof(lv));
    if (lv_out == NULL) {
        c = runner_cache_prepare(runner);
    }
    if (c != NULL) {
        cache_usable = runner_cache_ws_sync(runner, c);
        if (cache_usable) {
            for (i = 0u; i < (uint32_t)LITENPU_RUNNER_DIRECT_CACHE_SLOTS; ++i) {
                const runner_cache_direct_entry_t *e = &c->direct_cache[i];
                if (runner_cache_direct_key_matches(
                        e, (uint8_t)(is_output ? 1u : 0u), native_flag, io_idx,
                        info, bo, desc_data)) {
                    return (e->eligible != 0u);
                }
            }
        }
    }
    eligible = runner_direct_io_eligible_uncached(runner, is_output,
                                                  native_prepack, io_idx,
                                                  info, bo, desc_data, &lv);
    if (c != NULL && cache_usable) {
        runner_cache_direct_store(c, (uint8_t)(is_output ? 1u : 0u),
                                  native_flag, io_idx,
                                  info, bo, desc_data, eligible);
    }
    if (eligible && lv_out != NULL) {
        *lv_out = lv;
    }
    return eligible;
}

static bool runner_bo_ranges_overlap(
    const litenpu_bo_t *a,
    uint64_t            a_bytes,
    const litenpu_bo_t *b,
    uint64_t            b_bytes)
{
    uint64_t a0;
    uint64_t a1;
    uint64_t b0;
    uint64_t b1;

    if (a == NULL || b == NULL || a_bytes == 0ULL || b_bytes == 0ULL) {
        return false;
    }
    a0 = a->dev_addr;
    b0 = b->dev_addr;
    if (a0 > (UINT64_MAX - a_bytes) || b0 > (UINT64_MAX - b_bytes)) {
        return true;
    }
    a1 = a0 + a_bytes;
    b1 = b0 + b_bytes;
    return (a0 < b1) && (b0 < a1);
}

static void runner_plan_direct_overrides(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    const litenpu_runner_out_t               *outputs,
    uint32_t                                  num_outputs,
    bool                                      coherent_io,
    litenpu_rt_slot_overrides_t              *overrides,
    bool                                     *direct_in_out,
    bool                                     *direct_out_out)
{
    bool     direct_in  = false;
    bool     direct_out = false;
    uint32_t in_flags = 0u;
    bool     native_prepack = false;

    if (direct_in_out != NULL) {
        *direct_in_out = false;
    }
    if (direct_out_out != NULL) {
        *direct_out_out = false;
    }
    if (overrides == NULL) {
        return;
    }
    litenpu_rt_slot_overrides_init(overrides);
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL) {
        return;
    }
    if (prepack_bindings != NULL && num_inputs == 1u) {
        in_flags = prepack_bindings[0].flags;
        native_prepack =
            ((in_flags & LITENPU_RUNNER_PREPACK_STORAGE) != 0u &&
             (in_flags & LITENPU_RUNNER_PREPACK_VIEW) == 0u);
    }
    {
        bool tagged_in =
            (runner->num_inputs == 1u && num_inputs == 1u && inputs != NULL &&
             inputs[0].bo_opt != NULL &&
             inputs[0].bo_opt->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN);
        bool tagged_out =
            (runner->num_outputs == 1u && num_outputs == 1u && outputs != NULL &&
             outputs[0].bo_opt != NULL &&
             outputs[0].bo_opt->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT);
        if (tagged_in || tagged_out) {
            uint64_t in_overlap_bytes = (runner->inputs != NULL)
                ? (uint64_t)runner->inputs[0].byte_size : 0ULL;

            if (native_prepack && prepack_bindings != NULL &&
                (uint64_t)prepack_bindings[0].storage_bytes > in_overlap_bytes) {
                in_overlap_bytes = (uint64_t)prepack_bindings[0].storage_bytes;
            }
            if (tagged_in) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] = inputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                    (uint64_t)runner->inputs[0].arena_offset;
                overrides->no_pin_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
                direct_in = true;
            } else if (runner->num_inputs == 1u && num_inputs == 1u &&
                       inputs != NULL && runner->inputs != NULL &&
                       inputs[0].bo_opt != NULL) {
                if (runner_direct_io_eligible(runner, false, native_prepack, 0u,
                                              &runner->inputs[0],
                                              inputs[0].bo_opt,
                                              inputs[0].data, NULL)) {
                    overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] =
                        inputs[0].bo_opt;
                    overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                        (uint64_t)runner->inputs[0].arena_offset;
                    if (runner_bo_is_synthetic(inputs[0].bo_opt)) {
                        overrides->no_pin_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT);
                    }
                    direct_in = true;
                }
            }
            if (tagged_out) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = outputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                    (uint64_t)runner->outputs[0].arena_offset;
                overrides->no_pin_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
                direct_out = true;
            } else if (runner->num_outputs == 1u && num_outputs == 1u &&
                       outputs != NULL && runner->outputs != NULL &&
                       outputs[0].bo_opt != NULL) {
                if (runner_direct_io_eligible(runner, true, false, 0u,
                                              &runner->outputs[0],
                                              outputs[0].bo_opt,
                                              outputs[0].data, NULL)) {
                    overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] =
                        outputs[0].bo_opt;
                    overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                        (uint64_t)runner->outputs[0].arena_offset;
                    if (runner_bo_is_synthetic(outputs[0].bo_opt)) {
                        overrides->no_pin_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
                    }
                    direct_out = true;
                }
            }
            if (direct_in && direct_out &&
                runner_bo_ranges_overlap(overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT],
                                         in_overlap_bytes,
                                         overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT],
                                         (uint64_t)runner->outputs[0].byte_size)) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT]  = NULL;
                overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = NULL;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT]  = 0ULL;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] = 0ULL;
                overrides->no_pin_mask &= ~((1u << (uint32_t)LITENPU_RUNNER_SLOT_INPUT) |
                                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT));
                direct_in  = false;
                direct_out = false;
            }
            if (direct_out && coherent_io &&
                runner->caps.mem_is_device_local == 0u) {
                overrides->skip_sync_mask |=
                    (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
            }
            if (direct_in_out != NULL) {
                *direct_in_out = direct_in;
            }
            if (direct_out_out != NULL) {
                *direct_out_out = direct_out;
            }
            return;
        }
        runner_io_cache_t *c = NULL;
        bool               cache_usable = false;
        bool               can_cache =
            (runner->num_inputs == 1u && runner->num_outputs == 1u &&
             num_inputs == 1u && num_outputs == 1u &&
             inputs != NULL && outputs != NULL &&
             runner->inputs != NULL && runner->outputs != NULL);
        if (can_cache) {
            c = runner_cache_prepare(runner);
            if (c != NULL) {
                cache_usable = runner_cache_ws_sync(runner, c);
                if (cache_usable &&
                    runner_cache_override_lookup(c, &inputs[0], in_flags,
                                                 &outputs[0],
                                                 &direct_in, &direct_out)) {
                    if (direct_in) {
                        overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] =
                            inputs[0].bo_opt;
                        overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                            (uint64_t)runner->inputs[0].arena_offset;
                    }
                    if (direct_out) {
                        overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] =
                            outputs[0].bo_opt;
                        overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                            (uint64_t)runner->outputs[0].arena_offset;
                    }
                    if (direct_out && coherent_io &&
                        runner->caps.mem_is_device_local == 0u) {
                        overrides->skip_sync_mask |=
                            (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
                    }
                    if (direct_in_out != NULL) {
                        *direct_in_out = direct_in;
                    }
                    if (direct_out_out != NULL) {
                        *direct_out_out = direct_out;
                    }
                    return;
                }
            }
        }
        if (runner->num_inputs == 1u && num_inputs == 1u && inputs != NULL &&
            runner->inputs != NULL && inputs[0].bo_opt != NULL) {
            if (runner_direct_io_eligible(runner, false, native_prepack, 0u,
                                          &runner->inputs[0],
                                          inputs[0].bo_opt, inputs[0].data, NULL)) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT] = inputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
                    (uint64_t)runner->inputs[0].arena_offset;
                direct_in = true;
            }
        }
        if (runner->num_outputs == 1u && num_outputs == 1u && outputs != NULL &&
            runner->outputs != NULL && outputs[0].bo_opt != NULL) {
            if (runner_direct_io_eligible(runner, true, false, 0u,
                                          &runner->outputs[0],
                                          outputs[0].bo_opt, outputs[0].data, NULL)) {
                overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = outputs[0].bo_opt;
                overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
                    (uint64_t)runner->outputs[0].arena_offset;
                direct_out = true;
            }
        }
        if (direct_in && direct_out &&
            runner_bo_ranges_overlap(overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT],
                                     ((native_prepack && prepack_bindings != NULL &&
                                       prepack_bindings[0].storage_bytes >
                                           runner->inputs[0].byte_size)
                                          ? (uint64_t)prepack_bindings[0].storage_bytes
                                          : (uint64_t)runner->inputs[0].byte_size),
                                     overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT],
                                     (uint64_t)runner->outputs[0].byte_size)) {
            overrides->slot_bos[LITENPU_RUNNER_SLOT_INPUT]  = NULL;
            overrides->slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = NULL;
            overrides->slot_offsets[LITENPU_RUNNER_SLOT_INPUT]  = 0ULL;
            overrides->slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] = 0ULL;
            direct_in  = false;
            direct_out = false;
        }
        if (direct_out && coherent_io && runner->caps.mem_is_device_local == 0u) {
            overrides->skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
        }
        if (can_cache && cache_usable && c != NULL) {
            runner_cache_override_store(c, &inputs[0], in_flags, &outputs[0],
                                        direct_in, direct_out);
        }
    }
    if (direct_in_out != NULL) {
        *direct_in_out = direct_in;
    }
    if (direct_out_out != NULL) {
        *direct_out_out = direct_out;
    }
}

/* BO Pin Helpers ------------------------------------------------------------------------------- */

static int runner_pin_inputs(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   count,
    uint32_t                  *done_out)
{
    uint32_t i;
    int      rc;

    if (done_out != NULL) {
        *done_out = 0u;
    }
    if (inputs == NULL) {
        return (count == 0u) ? LITENPU_OK : LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        if (inputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(inputs[i].bo_opt)) {
            rc = litenpu_bo_pin(runner->dev, inputs[i].bo_opt);
            if (rc != LITENPU_OK) {
                if (done_out != NULL) {
                    *done_out = i;
                }
                return rc;
            }
        }
        if (done_out != NULL) {
            *done_out = i + 1u;
        }
    }
    return LITENPU_OK;
}

static void runner_unpin_inputs(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   count)
{
    uint32_t i;

    if (runner == NULL || runner->dev == NULL || inputs == NULL) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        if (inputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(inputs[i].bo_opt)) {
            (void)litenpu_bo_unpin(runner->dev, inputs[i].bo_opt);
        }
    }
}

static int runner_pin_outputs(
    litenpu_runner_t           *runner,
    const litenpu_runner_out_t *outputs,
    uint32_t                    count,
    uint32_t                   *done_out)
{
    uint32_t i;
    int      rc;

    if (done_out != NULL) {
        *done_out = 0u;
    }
    if (outputs == NULL) {
        return (count == 0u) ? LITENPU_OK : LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        if (outputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(outputs[i].bo_opt)) {
            rc = litenpu_bo_pin(runner->dev, outputs[i].bo_opt);
            if (rc != LITENPU_OK) {
                if (done_out != NULL) {
                    *done_out = i;
                }
                return rc;
            }
        }
        if (done_out != NULL) {
            *done_out = i + 1u;
        }
    }
    return LITENPU_OK;
}

static void runner_unpin_outputs(
    litenpu_runner_t           *runner,
    const litenpu_runner_out_t *outputs,
    uint32_t                    count)
{
    uint32_t i;

    if (runner == NULL || runner->dev == NULL || outputs == NULL) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        if (outputs[i].bo_opt != NULL &&
            !runner_bo_is_synthetic(outputs[i].bo_opt)) {
            (void)litenpu_bo_unpin(runner->dev, outputs[i].bo_opt);
        }
    }
}

/* Workspace Input / Output Copy Helpers -------------------------------------------------------- */

static int runner_copy_inputs_to_workspace(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    bool                                      sync_to_dev,
    bool                                      skip_direct_input,
    const litenpu_rt_slot_overrides_t        *overrides,
    bool                                     *input_pre_synced_out)
{
    uint8_t      *base = NULL;
    uint64_t      cap = 0ULL;
    litenpu_bo_t *slot_bo = NULL;
    litenpu_range_sync_plan_t sync_plan;
    bool          all_synced = (num_inputs > 0u);
    bool          ws_ok = false;
    uint32_t      i;
    int           rc;

    if (input_pre_synced_out != NULL) {
        *input_pre_synced_out = false;
    }
    if (num_inputs == 0u) {
        return LITENPU_OK;
    }
    if (skip_direct_input && num_inputs == 1u) {
        return LITENPU_OK;
    }
    rc = runner_ws_slot_view_ex(runner, LITENPU_RUNNER_SLOT_INPUT,
                                overrides, &base, &cap, &slot_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    (void)slot_bo;
    ws_ok = litenpu_rt_workspace_sync_begin(runner->ws);
    if (!ws_ok) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (sync_to_dev) {
        if (overrides != NULL) {
            litenpu_range_sync_plan_init_ex(&sync_plan, runner->dev,
                                            runner->rt_model, runner->ws,
                                            overrides,
                                            overrides->skip_sync_mask);
        } else {
            litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                         runner->rt_model, runner->ws);
        }
    }

    for (i = 0u; i < num_inputs; ++i) {
        const litenpu_io_info_t *info = &runner->inputs[i];
        uint32_t logical_b = info->byte_size;
        uint32_t storage_b = logical_b;
        uint32_t prepack_rows = 0u;
        uint32_t prepack_ch = 0u;
        uint32_t in_b = inputs[i].byte_size;
        bool     prepack = false;
        const uint8_t *src = NULL;
        uint64_t off;
        uint64_t written_bytes = 0ULL;
        uint8_t *dst;

        if (ltr_prepack_meta_cached(info, runner_io_cache_in(runner, i),
                                    &prepack, &storage_b,
                                    &prepack_rows, &prepack_ch) != 0) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (inputs[i].bo_opt != NULL && inputs[i].bo_opt->host_ptr != NULL) {
            src = (const uint8_t *)inputs[i].bo_opt->host_ptr;
        } else if (inputs[i].data != NULL) {
            src = (const uint8_t *)inputs[i].data;
        }
        if (logical_b == 0u) {
            continue;
        }
        if (src == NULL) {
            if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                all_synced = false;
                continue;
            }
            return LITENPU_ERR_NULL_PTR;
        }

        off = (uint64_t)info->arena_offset;
        dst = base + (size_t)off;
        if (prepack) {
            const litenpu_runner_prepack_binding_t *pb = NULL;
            bool prepack_view = false;

            if (prepack_bindings != NULL && prepack_bindings[i].flags != 0u) {
                pb = &prepack_bindings[i];
                prepack_view = ((pb->flags & LITENPU_RUNNER_PREPACK_VIEW) != 0u);
            }
            if (!runner_range_ok(off, (uint64_t)storage_b, cap)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (prepack_view) {
                const uint8_t *psrc = (pb != NULL) ? pb->src : NULL;
                if (prepack_rows == 0u || prepack_ch == 0u ||
                    pb == NULL || psrc == NULL) {
                    return LITENPU_ERR_BAD_PACKAGE;
                }
                rc = ltr_prepack_input_apply(pb, info, prepack_rows,
                                             prepack_ch, psrc, dst);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            } else if (in_b == storage_b) {
                if (src != dst) {
                    litenpu_drv_memcpy(dst, src, (size_t)storage_b);
                }
            } else {
                if (prepack_rows == 0u || prepack_ch == 0u) {
                    return LITENPU_ERR_BAD_PACKAGE;
                }
                litenpu_drv_prepack_rows_u8(src, dst, prepack_rows, prepack_ch,
                                            info->row_stride_bytes,
                                            info->prepack_pad_value);
            }
            written_bytes = (uint64_t)storage_b;
        } else {
            ltr_row_layout_t layout;
            uint64_t         span = 0ULL;
            rc = ltr_resolve_row_layout_cached(
                runner->rt_model,
                info,
                (uint8_t)LP_BUF_OWNER_INPUT,
                runner_io_cache_in(runner, i),
                &layout
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = ltr_row_span_bytes(
                &layout,
                layout.row_stride_bytes > layout.row_bytes,
                &span
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (!runner_range_ok(off, span, cap)) {
                return LITENPU_ERR_BOUNDS;
            }
            rc = ltr_copy_input_rows(
                &layout,
                src,
                dst,
                (uint8_t)LITENPU_RUNNER_ROW_PAD_BYTE,
                &written_bytes
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (runner != NULL) {
            runner->io_stats.input_copy_pass_count =
                runner_add_sat_u64(runner->io_stats.input_copy_pass_count, 1ULL);
            runner->io_stats.input_copy_bytes =
                runner_add_sat_u64(runner->io_stats.input_copy_bytes,
                                   (written_bytes > 0ULL)
                                       ? written_bytes
                                       : (uint64_t)logical_b);
        }
        if (written_bytes > 0ULL) {
            if (sync_to_dev) {
                rc = runner_range_sync_add_slot(&sync_plan,
                                                LITENPU_RUNNER_SLOT_INPUT,
                                                off, written_bytes,
                                                LITENPU_SYNC_TO_DEV, ws_ok);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        } else {
            all_synced = false;
        }
    }

    if (sync_to_dev) {
        rc = runner_range_sync_flush(&sync_plan);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (input_pre_synced_out != NULL) {
        *input_pre_synced_out = (sync_to_dev && all_synced);
    }
    return LITENPU_OK;
}

static int runner_copy_outputs_from_workspace(
    litenpu_runner_t                   *runner,
    litenpu_runner_out_t               *outputs,
    uint32_t                            num_outputs,
    bool                                sync_output_bo,
    bool                                skip_direct_output,
    const litenpu_rt_slot_overrides_t  *overrides)
{
    uint8_t      *base = NULL;
    uint64_t      cap = 0ULL;
    litenpu_bo_t *slot_bo = NULL;
    litenpu_range_sync_plan_t sync_plan;
    uint32_t      i;
    int           rc;

    if (num_outputs == 0u) {
        return LITENPU_OK;
    }
    if (skip_direct_output && num_outputs == 1u) {
        return LITENPU_OK;
    }
    rc = runner_ws_slot_view_ex(runner, LITENPU_RUNNER_SLOT_OUTPUT,
                                overrides, &base, &cap, &slot_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    (void)slot_bo;
    if (overrides != NULL) {
        litenpu_range_sync_plan_init_ex(&sync_plan, runner->dev,
                                        runner->rt_model, runner->ws,
                                        overrides,
                                        overrides->skip_sync_mask);
    } else {
        litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                     runner->rt_model, runner->ws);
    }

    for (i = 0u; i < num_outputs; ++i) {
        const litenpu_io_info_t *info = &runner->outputs[i];
        uint32_t bytes = info->byte_size;
        const uint8_t *src;
        ltr_row_layout_t layout;
        litenpu_runner_out_t *out = &outputs[i];

        if (bytes == 0u) {
            continue;
        }
        rc = ltr_resolve_row_layout_cached(
            runner->rt_model,
            info,
            (uint8_t)LP_BUF_OWNER_OUTPUT,
            runner_io_cache_out(runner, i),
            &layout
        );
        if (rc != LITENPU_OK) {
            return rc;
        }
        /* Output extraction is uniformly descriptor-driven for HW and CPU-step
         * execution: the validated plan tensor layout determines whether final
         * rows are compact (dense memcpy) or row-padded (row compaction). Never
         * override FORCE_CPU output rows to dense; mechanical CPU OpRecord
         * execution writes the same canonical descriptor physical stride. */
        {
            uint64_t need = 0ULL;
            rc = ltr_row_span_bytes(&layout, false, &need);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (!runner_range_ok((uint64_t)info->arena_offset, need, cap)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        src = base + (size_t)info->arena_offset;
        if (out->bo_opt != NULL) {
            litenpu_bo_t *bo = out->bo_opt;
            uint8_t      *dst_bo = (uint8_t *)bo->host_ptr;
            if (dst_bo != NULL) {
                rc = ltr_copy_output_logical(&layout, src, dst_bo);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (out->data != NULL && (uint8_t *)out->data != dst_bo) {
                    rc = ltr_copy_output_logical(
                        &layout, src, (uint8_t *)out->data);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
                if (sync_output_bo) {
                    rc = runner_range_sync_add_bo(&sync_plan, bo, 0ULL,
                                                  (uint64_t)bytes,
                                                  LITENPU_SYNC_TO_DEV);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            } else if (out->data != NULL) {
                rc = ltr_copy_output_logical(
                    &layout, src, (uint8_t *)out->data);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            } else if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                continue;
            } else {
                return LITENPU_ERR_NULL_PTR;
            }
        } else if (out->data != NULL) {
            rc = ltr_copy_output_logical(
                &layout, src, (uint8_t *)out->data);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else if (info->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            continue;
        } else {
            return LITENPU_ERR_NULL_PTR;
        }
        if (runner != NULL) {
            runner->io_stats.output_copy_pass_count =
                runner_add_sat_u64(runner->io_stats.output_copy_pass_count, 1ULL);
            runner->io_stats.output_copy_bytes =
                runner_add_sat_u64(runner->io_stats.output_copy_bytes,
                                   (uint64_t)bytes);
        }
    }
    return runner_range_sync_flush(&sync_plan);
}

/* Relocated Template Preparation Helpers ------------------------------------------------------- */

static int runner_relocate_templates_to(
    litenpu_runner_t                   *runner,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint8_t                            *dst,
    uint64_t                            cap_bytes,
    uint32_t                           *len_out)
{
    uint32_t tbytes = runner->rt_model->loaded.templates_bytes;
    uint32_t len = tbytes;
    int      rc;

    if (len_out != NULL) {
        *len_out = 0u;
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    if (dst == NULL) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    if (cap_bytes < (uint64_t)tbytes) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = litenpu_rt_workspace_prepare_templates_ex(runner->rt_model,
                                                   runner->ws,
                                                   overrides,
                                                   dst, &len);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (len != tbytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (len_out != NULL) {
        *len_out = len;
    }
    return LITENPU_OK;
}

static int runner_ensure_desc_buf(litenpu_runner_t *runner, uint32_t tbytes)
{
    uint32_t desc_need;
    int      rc;

    if (runner == NULL || runner->rt_model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    desc_need = tbytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
    if (runner->desc_buf == NULL) {
        if (runner_has_host_alloc(runner->dev)) {
            void *mem = runner_host_alloc(runner->dev, (size_t)tbytes,
                                          (size_t)LITENPU_ALIGN_BYTES);
            if (mem == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            runner->heap_descs = mem;
            runner->desc_buf   = (litenpu_hw_tile_desc_t *)mem;
            runner->desc_cap   = desc_need;
        } else {
            void *pool_block = NULL;
            if (desc_need > (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            rc = litenpu_pool_claim(
                runner->dev->pool, LITENPU_POOL_RUNNER_DESCS,
                (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
                &pool_block, &runner->pool_desc_slot);
            if (rc != LITENPU_OK) {
                return rc;
            }
            runner->desc_buf       = (litenpu_hw_tile_desc_t *)pool_block;
            runner->desc_cap       = (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP;
            runner->desc_is_static = true;
        }
    }
    if ((uint64_t)runner->desc_cap * (uint64_t)LP_HW_TILE_DESC_BYTES <
        (uint64_t)tbytes) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    return LITENPU_OK;
}

static int runner_ensure_stream_buf(litenpu_runner_t *runner, uint32_t tbytes)
{
    uint32_t desc_need;
    int      rc;

    if (runner == NULL || runner->rt_model == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    if ((tbytes % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    desc_need = tbytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
    if (desc_need == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (runner->stream_desc_buf != NULL) {
        if (runner->stream_slice_count != 0u &&
            runner->stream_slice_stride >= desc_need &&
            (uint64_t)runner->stream_slice_stride *
                (uint64_t)runner->stream_slice_count *
                (uint64_t)LP_HW_TILE_DESC_BYTES >= (uint64_t)tbytes) {
            return LITENPU_OK;
        }
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    if (runner_has_host_alloc(runner->dev)) {
        uint32_t slices = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        uint64_t total_desc = (uint64_t)desc_need * (uint64_t)slices;
        uint64_t total_bytes = (uint64_t)tbytes * (uint64_t)slices;
        void    *mem;

        if (total_desc > (uint64_t)UINT32_MAX ||
            total_bytes > (uint64_t)(~(size_t)0u)) {
            return LITENPU_ERR_NO_MEM;
        }
        mem = runner_host_alloc(runner->dev, (size_t)total_bytes,
                                (size_t)LITENPU_ALIGN_BYTES);
        if (mem == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        runner->heap_stream_descs = mem;
        runner->stream_desc_buf   = (litenpu_hw_tile_desc_t *)mem;
        runner->stream_desc_cap   = (uint32_t)total_desc;
        runner->stream_slice_stride = desc_need;
        runner->stream_slice_count  = slices;
        runner->stream_len          = 0u;
    } else {
        void    *pool_block = NULL;
        uint32_t cap_desc = (uint32_t)LITENPU_RUNNER_STATIC_STREAM_CAP;
        uint32_t slices = cap_desc / desc_need;

        if (slices > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
            slices = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        }
        if (slices == 0u) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        rc = litenpu_pool_claim(
            runner->dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS,
            (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t),
            &pool_block, &runner->pool_stream_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        runner->stream_desc_buf  = (litenpu_hw_tile_desc_t *)pool_block;
        runner->stream_desc_cap  = desc_need * slices;
        runner->stream_is_static = true;
        runner->stream_slice_stride = desc_need;
        runner->stream_slice_count  = slices;
        runner->stream_len          = 0u;
    }
    return LITENPU_OK;
}

static bool runner_overrides_template_compatible(
    const litenpu_runner_t            *runner,
    const litenpu_rt_slot_overrides_t *overrides)
{
    uint32_t i;

    if (overrides == NULL) {
        return true;
    }
    if (runner == NULL || runner->rt_model == NULL || runner->ws == NULL ||
        runner->has_width64_reloc != 0u) {
        return false;
    }
    if (!litenpu_rt_workspace_sync_begin(runner->ws)) {
        return false;
    }
    /* Width-32 relocated templates are address-free apart from per-slot space
     * ids and window offsets. Reuse the baked (NULL-override) template copy
     * whenever every overridden slot resolves to the same effective workspace
     * binding space/window; only genuinely shifted shared-root windows (mixed
     * slot4/6 fallback slices) need per-item stream templates. */
    for (i = 0u; i < runner->rt_model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms;
        const litenpu_rt_slot_t *wss;
        const litenpu_bo_t      *ws_bo;
        const litenpu_bo_t      *ov_bo;
        uint64_t                 static_win = 0ULL;
        uint64_t                 override_win = 0ULL;

        if (i >= (uint32_t)LITENPU_RT_MAX_SLOTS ||
            overrides->slot_bos[i] == NULL) {
            continue;
        }
        ms = litenpu_rt_model_get_slot(runner->rt_model, i);
        if (ms == NULL ||
            litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            return false;
        }
        wss = litenpu_rt_workspace_get_slot(runner->ws, i);
        if (wss == NULL ||
            wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
        ws_bo = litenpu_rt_workspace_slot_bo_checked(runner->ws, i);
        if (ws_bo == NULL || ws_bo->in_use == 0u ||
            ws_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
        ov_bo = overrides->slot_bos[i];
        if (ov_bo->in_use == 0u ||
            ov_bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
            return false;
        }
        if (wss->reserved1 != 0u && ws_bo->is_subview != 0u &&
            ws_bo->parent != NULL) {
            if (ws_bo->dev_addr < ws_bo->parent->dev_addr) {
                return false;
            }
            static_win = ws_bo->dev_addr - ws_bo->parent->dev_addr;
        }
        if (ov_bo->reserved == (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE &&
            ov_bo->is_subview != 0u && ov_bo->parent != NULL) {
            if (ov_bo->dev_addr < ov_bo->parent->dev_addr) {
                return false;
            }
            override_win = ov_bo->dev_addr - ov_bo->parent->dev_addr;
        } else {
            /* A non-zero logical slot offset rebases the slot's relocated
             * width-32 TILE offsets, so the direct override needs its own
             * stream template instead of the statically baked copy. */
            if (overrides->slot_offsets[i] != 0ULL) {
                return false;
            }
            override_win = 0ULL;
        }
        if (static_win != override_win) {
            return false;
        }
    }
    return true;
}

static bool runner_template_baked_referenced(const litenpu_runner_t *r)
{
    if (r == NULL) {
        return true;
    }
    /* Any active/prepared async or batch item may reference the current
     * descriptor buffer; rebake only while the runner is quiescent. */
    return (r->async_active || r->async_submitted);
}

static int runner_get_templates_slice(
    litenpu_runner_t                   *runner,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint32_t                            slice_idx,
    const uint8_t                     **ptr_out,
    uint32_t                           *len_out,
    litenpu_template_key_cache_t       *tkey_out)
{
    uint32_t tbytes = runner->rt_model->loaded.templates_bytes;
    bool     direct_active = litenpu_rt_slot_overrides_any(overrides);
    bool     baked_ok;
    int      rc;

    if (ptr_out == NULL || len_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ptr_out = NULL;
    *len_out = 0u;
    if (tkey_out != NULL) {
        litenpu_drv_memzero(tkey_out, sizeof(*tkey_out));
    }
    if (tbytes == 0u) {
        return LITENPU_OK;
    }
    if (slice_idx >= (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    baked_ok = runner->cfg.enable_hw_baking &&
               (!direct_active ||
                runner_overrides_template_compatible(runner, overrides));
    if (baked_ok) {
        uint64_t baked_sig = 0ULL;
        bool     valid = false;

        if (runner->desc_buf == NULL && !runner->desc_is_caller &&
            !runner->desc_is_model_shared) {
            rc = runner_ensure_desc_buf(runner, tbytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (runner->desc_buf != NULL) {
            rc = runner_template_sig_baked(runner, &baked_sig);
            if (rc != LITENPU_OK) {
                return rc;
            }
            valid = (runner->baked_len == tbytes &&
                     runner_baked_cache_lookup(runner,
                                               (const uint8_t *)runner->desc_buf,
                                               tbytes, baked_sig));
            if (!valid && !runner->desc_is_caller &&
                !runner->desc_is_model_shared &&
                !runner_template_baked_referenced(runner)) {
                uint32_t len = 0u;
                rc = runner_relocate_templates_to(
                    runner, NULL,
                    (uint8_t *)runner->desc_buf,
                    (uint64_t)runner->desc_cap *
                        (uint64_t)LP_HW_TILE_DESC_BYTES,
                    &len);
                if (rc != LITENPU_OK) {
                    runner->baked_len = 0u;
                    runner_baked_cache_invalidate(runner);
                    return rc;
                }
                if (len != tbytes) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                runner->baked_len = len;
                runner_baked_cache_store(runner,
                                         (const uint8_t *)runner->desc_buf,
                                         len, baked_sig);
                valid = true;
            }
        }
        if (valid) {
            *ptr_out = (const uint8_t *)runner->desc_buf;
            *len_out = runner->baked_len;
            if (tkey_out != NULL) {
                if (runner->desc_is_caller) {
                    /* Caller static descriptor storage may be mutated externally. */
                    tkey_out->cacheable = 0u;
                    tkey_out->signature = 0ULL;
                } else {
                    tkey_out->cacheable = 1u;
                    tkey_out->signature = baked_sig;
                }
            }
            return LITENPU_OK;
        }
    }
    rc = runner_ensure_stream_buf(runner, tbytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner->stream_desc_buf == NULL ||
        slice_idx >= runner->stream_slice_count ||
        runner->stream_slice_stride == 0u ||
        (uint64_t)runner->stream_slice_stride *
            (uint64_t)LP_HW_TILE_DESC_BYTES < (uint64_t)tbytes) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    {
        uint64_t stride_bytes =
            (uint64_t)runner->stream_slice_stride *
            (uint64_t)LP_HW_TILE_DESC_BYTES;
        uint64_t cap = stride_bytes;
        uint8_t *dst = (uint8_t *)runner->stream_desc_buf +
                       ((uint64_t)slice_idx * stride_bytes);

        if (runner_cache_template_lookup(runner, slice_idx, overrides,
                                         dst, cap, tbytes)) {
            runner->stream_len = tbytes;
        } else {
            runner_cache_template_invalidate_slice(runner, slice_idx);
            rc = runner_relocate_templates_to(runner, overrides,
                                              dst, cap,
                                              &runner->stream_len);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (runner->stream_len != tbytes) {
                return LITENPU_ERR_BAD_PLAN;
            }
            runner_cache_template_store(runner, slice_idx, overrides,
                                        dst, cap, tbytes);
        }
        *ptr_out = dst;
        *len_out = tbytes;
    }
    if (tkey_out != NULL) {
        uint64_t sig = 0ULL;
        rc = runner_template_sig_stream(runner, overrides, &sig);
        if (rc != LITENPU_OK) {
            return rc;
        }
        tkey_out->signature = sig;
        tkey_out->cacheable = 1u;
    }
    return LITENPU_OK;
}

/* Kernel Graph Handle Cache Helpers (kernel backend path only) -------------------------------- */

static bool runner_kernel_key_eq(
    const litenpu_kernel_graph_key_t *a,
    const litenpu_kernel_graph_key_t *b)
{
    return (a->template_offset == b->template_offset) &&
           (a->template_size == b->template_size) &&
           (a->num_descs == b->num_descs) &&
           (a->required_features == b->required_features) &&
           (a->used_space_mask == b->used_space_mask) &&
           (a->desc_crc32 == b->desc_crc32);
}

static int runner_kernel_key_build(
    const litenpu_runner_t              *r,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             seg_off,
    uint32_t                             seg_len,
    uint32_t                             used_space_mask,
    const litenpu_kernel_graph_entry_t  *cache_entry,
    const litenpu_template_key_cache_t  *template_cache,
    litenpu_kernel_graph_key_t          *out)
{
    if (r == NULL || r->rt_model == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (templates == NULL || seg_len == 0u ||
        (seg_len % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
        seg_off > templates_len ||
        seg_len > (templates_len - seg_off)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (cache_entry != NULL && template_cache != NULL &&
        template_cache->cacheable != 0u &&
        cache_entry->key_valid != 0u &&
        cache_entry->template_sig_valid != 0u &&
        cache_entry->template_sig == template_cache->signature &&
        cache_entry->key.template_offset == seg_off &&
        cache_entry->key.template_size == seg_len &&
        cache_entry->key.num_descs ==
            (seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES) &&
        cache_entry->key.required_features ==
            r->rt_model->loaded.header.required_features &&
        cache_entry->key.used_space_mask == used_space_mask) {
        *out = cache_entry->key;
        return LITENPU_OK;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    out->template_offset   = seg_off;
    out->template_size     = seg_len;
    out->num_descs         = seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES;
    out->required_features = r->rt_model->loaded.header.required_features;
    out->used_space_mask   = used_space_mask;
    out->desc_crc32        = litenpu_runner_crc32(templates + seg_off,
                                                   (size_t)seg_len);
    return LITENPU_OK;
}

static uint32_t runner_kg_prepared_base(const litenpu_runner_t *r)
{
    return (r != NULL) ? r->plan_info.hw_layers : 0u;
}

static uint32_t runner_kg_prepared_count(const litenpu_runner_t *r)
{
    if (r == NULL || !r->plan_info.pure_hw_single_seg) {
        return 0u;
    }
    return (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
}

static uint32_t runner_kg_capacity(const litenpu_runner_t *r)
{
    if (r == NULL || r->kg_cache == NULL) {
        return 0u;
    }
    return r->plan_info.hw_layers + runner_kg_prepared_count(r);
}

/* Kernel Batch State Layout / Eligibility Helpers ---------------------------------------------- */

static size_t runner_batch_align_up(size_t v, size_t align)
{
    return (v + (align - 1u)) & ~(align - 1u);
}

static bool runner_batch_supported_model_raw(const litenpu_runner_t *r)
{
    uint32_t i;

    if (r == NULL || r->dev == NULL || r->rt_model == NULL || !r->rt_ready ||
        !runner_has_host_alloc(r->dev) || !runner_has_kernel_ops(r->dev)) {
        return false;
    }
    if (!r->plan_info.pure_hw_single_seg || r->plan_info.hw_layers == 0u) {
        return false;
    }
    if (r->rt_model->loaded.pkg == NULL) {
        return false;
    }
    if (r->rt_model->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    if (r->rt_model->loaded.reloc_count > 0u &&
        r->rt_model->loaded.relocs_raw == NULL) {
        return false;
    }
    /* Each batch item relocates its own width-32/ONCHIP-window descriptor copy
     * into a disjoint prepared-slot template slice; width-64 OP_SET_BASE
     * relocations remain unsupported for repeatable batch items. */
    for (i = 0u; i < r->rt_model->loaded.reloc_count; ++i) {
        lp_reloc_t rel;
        litenpu_drv_memzero(&rel, sizeof(rel));
        if (lp_load_read_reloc(&r->rt_model->loaded, i, &rel) != LITENPU_OK) {
            return false;
        }
        if (rel.width != (uint8_t)LP_RELOC_WIDTH_32) {
            return false;
        }
    }
    for (i = 0u; i < r->rt_model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(r->rt_model, i);
        if (ms == NULL) {
            return false;
        }
    }
    return true;
}

static bool runner_batch_supported_model(const litenpu_runner_t *r)
{
    if (r == NULL) {
        return false;
    }
    if (r->batch_support_ready != 0u) {
        return r->batch_supported_cached != 0u;
    }
    return runner_batch_supported_model_raw(r);
}

static size_t runner_batch_state_bytes_raw(const litenpu_runner_t *r)
{
    size_t in_bytes;
    size_t out_bytes;
    size_t in_stride;
    size_t out_stride;
    size_t total;

    if (!runner_batch_supported_model_raw(r)) {
        return 0u;
    }
    if (r->num_inputs >
            (uint32_t)(UINT32_MAX / (uint32_t)sizeof(litenpu_runner_in_t)) ||
        r->num_outputs >
            (uint32_t)(UINT32_MAX / (uint32_t)sizeof(litenpu_runner_out_t))) {
        return 0u;
    }
    in_bytes  = (size_t)r->num_inputs * sizeof(litenpu_runner_in_t);
    out_bytes = (size_t)r->num_outputs * sizeof(litenpu_runner_out_t);
    if (in_bytes > (SIZE_MAX - 15u) || out_bytes > (SIZE_MAX - 15u)) {
        return 0u;
    }
    in_stride  = runner_batch_align_up(in_bytes, 16u);
    out_stride = runner_batch_align_up(out_bytes, 16u);
    if (in_stride > (SIZE_MAX - out_stride)) {
        return 0u;
    }
    if ((in_stride + out_stride) >
        ((SIZE_MAX - runner_batch_align_up(sizeof(litenpu_runner_batch_state_t), 64u) - 128u) /
         (size_t)LITENPU_RUNNER_BATCH_MAX_ITEMS)) {
        return 0u;
    }
    total = runner_batch_align_up(sizeof(litenpu_runner_batch_state_t), 64u);
    total += (size_t)LITENPU_RUNNER_BATCH_MAX_ITEMS * (in_stride + out_stride);
    total += 64u;
    return total;
}

static size_t runner_batch_state_bytes(const litenpu_runner_t *r)
{
    if (r == NULL) {
        return 0u;
    }
    if (r->batch_support_ready != 0u) {
        return r->batch_state_bytes_cached;
    }
    return runner_batch_state_bytes_raw(r);
}

static litenpu_runner_batch_state_t *runner_batch_state_get(litenpu_runner_t *r)
{
    uint8_t  *p;
    uintptr_t mis;
    size_t    off;

    if (r == NULL || r->kg_cache == NULL) {
        return NULL;
    }
    if (r->batch_state_fast != NULL) {
        return (litenpu_runner_batch_state_t *)r->batch_state_fast;
    }
    if (runner_batch_state_bytes(r) == 0u) {
        return NULL;
    }
    p = (uint8_t *)(void *)(r->kg_cache + runner_kg_capacity(r));
    mis = (uintptr_t)p & 63u;
    off = (mis == 0u) ? 0u : (size_t)(64u - mis);
    r->batch_state_fast = (void *)(p + off);
    return (litenpu_runner_batch_state_t *)r->batch_state_fast;
}

static int runner_batch_state_desc_init(
    litenpu_runner_t             *r,
    litenpu_runner_batch_state_t *bs)
{
    size_t   in_bytes;
    size_t   out_bytes;
    size_t   in_stride;
    size_t   out_stride;
    uint8_t *p;
    uintptr_t mis;

    if (r == NULL || bs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (bs->desc_base != NULL) {
        return LITENPU_OK;
    }
    in_bytes  = (size_t)r->num_inputs * sizeof(litenpu_runner_in_t);
    out_bytes = (size_t)r->num_outputs * sizeof(litenpu_runner_out_t);
    in_stride  = runner_batch_align_up(in_bytes, 16u);
    out_stride = runner_batch_align_up(out_bytes, 16u);
    if (in_stride > (size_t)UINT32_MAX || out_stride > (size_t)UINT32_MAX) {
        return LITENPU_ERR_NO_MEM;
    }
    p = (uint8_t *)(void *)(bs + 1);
    mis = (uintptr_t)p & 15u;
    if (mis != 0u) {
        p += (size_t)(16u - mis);
    }
    bs->in_stride  = (uint32_t)in_stride;
    bs->out_stride = (uint32_t)out_stride;
    bs->desc_base  = p;
    return LITENPU_OK;
}

static void runner_batch_item_desc_ptrs(
    const litenpu_runner_batch_state_t *bs,
    uint32_t                            idx,
    litenpu_runner_batch_item_t        *it)
{
    size_t   per = (size_t)bs->in_stride + (size_t)bs->out_stride;
    uint8_t *p   = bs->desc_base + ((size_t)idx * per);
    it->ins  = (litenpu_runner_in_t *)(void *)p;
    it->outs = (litenpu_runner_out_t *)(void *)(p + bs->in_stride);
}

static bool runner_batch_slice_slot_sig_eq(
    const runner_batch_slice_slot_sig_t *a,
    const runner_batch_slice_slot_sig_t *b)
{
    return (a->slot_bo == b->slot_bo &&
            a->root == b->root &&
            a->host_ptr == b->host_ptr &&
            a->owner_dev == b->owner_dev &&
            a->dev_addr == b->dev_addr &&
            a->size_bytes == b->size_bytes &&
            a->sub_offset == b->sub_offset &&
            a->base == b->base &&
            a->stride == b->stride &&
            a->item_off == b->item_off &&
            a->wss_bo_size == b->wss_bo_size &&
            a->wss_alloc == b->wss_alloc &&
            a->wss_plan_size == b->wss_plan_size &&
            a->root_generation == b->root_generation &&
            a->wss_bo_generation == b->wss_bo_generation &&
            a->copies == b->copies &&
            a->ms_owner_class == b->ms_owner_class &&
            a->ms_space_id == b->ms_space_id &&
            a->ms_layout_onchip == b->ms_layout_onchip &&
            a->wss_space_id == b->wss_space_id &&
            a->wss_reserved1 == b->wss_reserved1 &&
            a->wss_layout_onchip == b->wss_layout_onchip &&
            a->root_space_id == b->root_space_id &&
            a->root_partition == b->root_partition &&
            a->root_slot_index == b->root_slot_index &&
            a->shared_parent == b->shared_parent &&
            a->slice_active == b->slice_active);
}

static bool runner_batch_slice_sig_eq(
    const runner_batch_slice_sig_t *a,
    const runner_batch_slice_sig_t *b)
{
    uint32_t i;

    if (a == NULL || b == NULL || a->valid == 0u || b->valid == 0u ||
        a->model != b->model || a->ws != b->ws ||
        a->ws_mutation_generation != b->ws_mutation_generation ||
        a->slot_count != b->slot_count ||
        a->onchip_fallback_mask != b->onchip_fallback_mask ||
        a->onchip_fallback_slot_bytes != b->onchip_fallback_slot_bytes ||
        a->onchip_fallback_bytes != b->onchip_fallback_bytes ||
        a->onchip_ddr_fallback != b->onchip_ddr_fallback ||
        a->allow_onchip_ddr_fallback != b->allow_onchip_ddr_fallback ||
        a->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS) {
        return false;
    }
    for (i = 0u; i < a->slot_count; ++i) {
        if (!runner_batch_slice_slot_sig_eq(&a->slots[i], &b->slots[i])) {
            return false;
        }
    }
    return true;
}

static int runner_batch_slice_sig_build(
    const litenpu_runner_t *r,
    runner_batch_slice_sig_t *out)
{
    const litenpu_rt_model_t     *rt;
    const litenpu_rt_workspace_t *ws;
    uint32_t                      i;

    if (r == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rt = r->rt_model;
    ws = r->ws;
    if (rt == NULL || ws == NULL || ws->model != rt || !ws->initialized) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (rt->slot_count > (uint32_t)LITENPU_RT_MAX_SLOTS ||
        ws->slot_count < rt->slot_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    out->model                         = rt;
    out->ws                            = ws;
    out->ws_mutation_generation        =
        runner_ws_mutation_generation(ws);
    out->slot_count                    = rt->slot_count;
    out->onchip_fallback_mask          = ws->onchip_fallback_mask;
    out->onchip_fallback_slot_bytes    = ws->onchip_fallback_slot_bytes;
    out->onchip_fallback_bytes         = ws->onchip_fallback_bytes;
    out->onchip_ddr_fallback           = ws->onchip_ddr_fallback;
    out->allow_onchip_ddr_fallback     = ws->allow_onchip_ddr_fallback;
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t          *ms = litenpu_rt_model_get_slot(rt, i);
        const litenpu_rt_slot_t          *wss = litenpu_rt_workspace_get_slot(ws, i);
        runner_batch_slice_slot_sig_t    *s = &out->slots[i];
        litenpu_bo_t                     *root;
        uint64_t                          base = 0ULL;
        uint64_t                          stride = 0ULL;
        uint64_t                          item_off = 0ULL;
        bool                              shared_parent = false;
        int                               grc;

        if (ms == NULL || wss == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        s->ms_owner_class  = ms->owner_class;
        s->ms_space_id     = ms->space_id;
        s->ms_layout_onchip = ms->layout_onchip;
        s->wss_space_id    = wss->space_id;
        s->wss_reserved1   = wss->reserved1;
        s->wss_layout_onchip = wss->layout_onchip;
        s->wss_bo_generation = wss->bo_generation;
        s->wss_plan_size   = wss->plan_size_bytes;
        s->wss_bo_size     = wss->bo_size_bytes;
        s->wss_alloc       = wss->alloc_bytes;
        s->copies          = ms->copies;
        s->slot_bo         = wss->bo;
        if (litenpu_rt_owner_is_model_owned(ms->owner_class) ||
            wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
            wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
            s->slice_active = 0u;
            continue;
        }
        root = litenpu_rt_slot_bo(rt, ws, i);
        if (root == NULL || root->in_use == 0u || root->host_ptr == NULL) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        grc = runner_ws_slice_geometry(r, i, &base, &stride,
                                       &item_off, &shared_parent);
        if (grc != LITENPU_OK) {
            return grc;
        }
        if (shared_parent && root->is_subview != 0u && root->parent != NULL) {
            root = root->parent;
            if (root->in_use == 0u || root->host_ptr == NULL) {
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
        }
        s->root             = root;
        s->host_ptr         = root->host_ptr;
        s->owner_dev        = root->owner_dev;
        s->dev_addr         = root->dev_addr;
        s->size_bytes       = root->size_bytes;
        s->sub_offset       = root->sub_offset;
        s->root_generation  = root->generation;
        s->root_space_id    = root->space_id;
        s->root_partition   = root->partition;
        s->root_slot_index  = root->slot_index;
        s->base             = base;
        s->stride           = stride;
        s->item_off         = item_off;
        s->shared_parent    = shared_parent ? 1u : 0u;
        s->slice_active     = 1u;
    }
    out->valid = 1u;
    return LITENPU_OK;
}

static bool runner_batch_slices_signature_valid(
    const litenpu_runner_t             *r,
    const litenpu_runner_batch_state_t *bs)
{
    const litenpu_rt_workspace_t *ws;
    runner_batch_slice_sig_t      cur;
    uint32_t                      epoch_before = 0u;

    if (r == NULL || bs == NULL || bs->slices_ready == 0u ||
        bs->slices_achieved == 0u || bs->slice_sig.valid == 0u) {
        return false;
    }
    ws = r->ws;
    if (r->dev != NULL) {
        epoch_before = litenpu_dev_bo_epoch_load(r->dev);
    }
    /* Fast path: workspace roots/windows only change on slice growth/demotion
     * (mutation generation) or BO reincarnation (device bo_epoch). Avoid a
     * full per-slot geometry snapshot rebuild on every warm batch item. */
    if (r->dev != NULL && ws != NULL && r->rt_model != NULL &&
        bs->slice_epoch_valid != 0u &&
        bs->slice_dev_epoch == epoch_before &&
        bs->slice_sig.model == r->rt_model &&
        bs->slice_sig.ws == ws &&
        bs->slice_sig.ws_mutation_generation ==
            runner_ws_mutation_generation(ws) &&
        bs->slice_sig.slot_count == r->rt_model->slot_count &&
        bs->slice_sig.onchip_fallback_mask == ws->onchip_fallback_mask &&
        bs->slice_sig.onchip_fallback_slot_bytes == ws->onchip_fallback_slot_bytes &&
        bs->slice_sig.onchip_fallback_bytes == ws->onchip_fallback_bytes &&
        bs->slice_sig.onchip_ddr_fallback == ws->onchip_ddr_fallback &&
        bs->slice_sig.allow_onchip_ddr_fallback == ws->allow_onchip_ddr_fallback) {
        return true;
    }
    if (runner_batch_slice_sig_build(r, &cur) != LITENPU_OK) {
        return false;
    }
    if (!runner_batch_slice_sig_eq(&cur, &bs->slice_sig)) {
        return false;
    }
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(r->dev, 4u);
    {
        litenpu_runner_batch_state_t *mbs =
            (litenpu_runner_batch_state_t *)(uintptr_t)bs;
        /* Publish the pre-build snapshot: a bump during validation forces rescan. */
        mbs->slice_dev_epoch = epoch_before;
        mbs->slice_epoch_valid = (r->dev != NULL) ? 1u : 0u;
    }
    return true;
}

static void runner_batch_slice_state_reset(litenpu_runner_batch_state_t *bs)
{
    if (bs == NULL) {
        return;
    }
    bs->slices_ready    = 0u;
    bs->slices_achieved = 0u;
    bs->slice_dev_epoch = 0u;
    bs->slice_epoch_valid = 0u;
    litenpu_drv_memzero(&bs->slice_sig, sizeof(bs->slice_sig));
    litenpu_drv_memzero(bs->slice_bos, sizeof(bs->slice_bos));
}

static bool runner_batch_any_active(const litenpu_runner_t *r)
{
    litenpu_runner_batch_state_t *bs;

    if (r == NULL) {
        return false;
    }
    bs = runner_batch_state_get((litenpu_runner_t *)(uintptr_t)r);
    return (bs != NULL && (bs->batch_active != 0u || bs->active_count != 0u));
}

static void runner_batch_invalidate_slices(litenpu_runner_t *r)
{
    litenpu_runner_batch_state_t *bs;

    if (r == NULL) {
        return;
    }
    bs = runner_batch_state_get(r);
    if (bs == NULL || bs->batch_active != 0u || bs->active_count != 0u) {
        return;
    }
    runner_batch_slice_state_reset(bs);
}

static bool runner_batch_work_active(
    const litenpu_runner_t             *r,
    const litenpu_runner_batch_state_t *bs)
{
    runner_async_hdr_t *hdr;

    if (r == NULL) {
        return true;
    }
    if (bs != NULL && (bs->batch_active != 0u || bs->active_count != 0u)) {
        return true;
    }
    if (r->async_active || r->async_submitted) {
        return true;
    }
    hdr = runner_async_state_get(r);
    return (hdr != NULL && runner_async_slot_any_active(r, hdr));
}

static int runner_batch_build_slice_views(
    litenpu_runner_t             *r,
    litenpu_runner_batch_state_t *bs,
    uint32_t                      want_slices)
{
    uint32_t epoch_before = 0u;
    uint32_t i;
    uint32_t item;
    int      rc;

    if (r == NULL || bs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (want_slices == 0u) {
        want_slices = 1u;
    }
    if (want_slices > (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        want_slices = (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
    }
    if (r->ws == NULL || r->rt_model == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (bs->slices_ready != 0u && bs->slice_sig.valid != 0u &&
        bs->slices_achieved >= want_slices &&
        runner_batch_slices_signature_valid(r, bs)) {
        return LITENPU_OK;
    }
    if (runner_batch_work_active(r, bs)) {
        return LITENPU_ERR_BUSY;
    }
    runner_batch_slice_state_reset(bs);
    rc = litenpu_rt_workspace_grow_slices(r->ws, want_slices);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_rt_workspace_build_binding_table(r->rt_model, r->ws,
                                                  &r->bindings);
    if (rc != LITENPU_OK) {
        return rc;
    }
    runner_bindings_mark_synced(r);
    /* Grow/binding setup above is complete; snapshot before scanning roots/views. */
    if (r->dev != NULL) {
        epoch_before = litenpu_dev_bo_epoch_load(r->dev);
    }
    for (i = 0u; i < r->rt_model->slot_count; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(r->rt_model, i);
        const litenpu_rt_slot_t *wss = litenpu_rt_workspace_get_slot(r->ws, i);
        litenpu_bo_t            *root;
        uint64_t                 base;
        uint64_t                 stride;
        uint64_t                 item_off = 0ULL;
        bool                     shared_parent = false;
        int                      grc;

        if (ms == NULL || wss == NULL) {
            rc = LITENPU_ERR_BAD_PLAN;
            goto fail;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (wss->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP ||
            wss->plan_size_bytes == 0ULL || wss->copies == 0u) {
            continue;
        }
        grc = runner_ws_slice_geometry(r, i, &base, &stride,
                                       &item_off, &shared_parent);
        if (grc != LITENPU_OK) {
            rc = grc;
            goto fail;
        }
        root = litenpu_rt_slot_bo(r->rt_model, r->ws, i);
        if (root == NULL || root->in_use == 0u) {
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto fail;
        }
        if (shared_parent && root->is_subview != 0u &&
            root->parent != NULL) {
            root = root->parent;
            if (root->in_use == 0u) {
                rc = LITENPU_ERR_UNSUPPORTED_OP;
                goto fail;
            }
        }
        if (root->host_ptr == NULL) {
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto fail;
        }
        for (item = 0u; item < want_slices; ++item) {
            litenpu_bo_t *v = &bs->slice_bos[item][i];
            uint64_t      off;

            if ((uint64_t)item > (UINT64_MAX / stride)) {
                rc = LITENPU_ERR_BOUNDS;
                goto fail;
            }
            off = (uint64_t)item * stride;
            if (off > (UINT64_MAX - item_off)) {
                rc = LITENPU_ERR_BOUNDS;
                goto fail;
            }
            off += item_off;
            if (off > root->size_bytes ||
                base > (root->size_bytes - off)) {
                rc = LITENPU_ERR_BOUNDS;
                goto fail;
            }
            litenpu_drv_memzero(v, sizeof(*v));
            v->dev_addr    = root->dev_addr + off;
            v->size_bytes  = base;
            v->alloc_bytes = base;
            v->sub_offset  = root->sub_offset + off;
            v->host_ptr    = (void *)((uint8_t *)root->host_ptr + (size_t)off);
            v->parent      = shared_parent ? root : NULL;
            v->ref_count   = 1u;
            v->pin_count   = 0u;
            v->owner_core  = root->owner_core;
            v->generation  = root->generation;
            v->slot_index  = root->slot_index;
            v->partition   = root->partition;
            v->space_id    = root->space_id;
            v->is_subview  = shared_parent ? 1u : 0u;
            v->in_use      = 1u;
            v->is_imported = 0u;
            v->reserved    = (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE;
            v->owner_dev   = root->owner_dev;
        }
    }
    rc = runner_batch_slice_sig_build(r, &bs->slice_sig);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(r->dev, 5u);
    /* Publish the pre-scan snapshot: a bump during build forces validation next call. */
    bs->slice_dev_epoch = epoch_before;
    bs->slice_epoch_valid = (r->dev != NULL) ? 1u : 0u;
    bs->slices_achieved = want_slices;
    bs->slices_ready    = 1u;
    return LITENPU_OK;
fail:
    runner_batch_slice_state_reset(bs);
    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
}

void litenpu_runner_batch_request_slices(litenpu_runner_t *runner, uint32_t want)
{
    if (runner == NULL) {
        return;
    }
    if (want > (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        want = (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
    }
    runner->batch_requested_slices = want;
}

static litenpu_kernel_graph_entry_t *runner_kg_prepared_entry_at(
    litenpu_runner_t *runner,
    uint32_t          entry_idx)
{
    uint32_t base;
    uint32_t count;

    if (runner == NULL || runner->kg_cache == NULL) {
        return NULL;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    if (count == 0u || entry_idx < base || entry_idx >= (base + count)) {
        return NULL;
    }
    return &runner->kg_cache[entry_idx];
}

static bool runner_kg_handle_referenced(
    const litenpu_runner_t       *r,
    uint32_t                      handle,
    const litenpu_cmd_graph_t    *exclude_graph)
{
    const runner_async_hdr_t *hdr;
    runner_async_hdr_t       *hdr_mut;
    const litenpu_runner_batch_state_t *bs;
    uint32_t i;

    if (r == NULL || handle == 0u) {
        return false;
    }
    if (&r->active_graph != exclude_graph &&
        r->active_graph.kernel_graph_handle == handle) {
        return true;
    }
    hdr_mut = runner_async_state_get(r);
    hdr = hdr_mut;
    if (hdr != NULL) {
        for (i = 0u; i < hdr->slot_cap; ++i) {
            const runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
            if (st != NULL && st->active != 0u &&
                st->graph.kernel_graph_handle == handle &&
                &st->graph != exclude_graph) {
                return true;
            }
        }
    }
    bs = runner_batch_state_get((litenpu_runner_t *)(uintptr_t)r);
    if (bs != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS; ++i) {
            const litenpu_runner_batch_item_t *it = &bs->items[i];
            if (it->active != 0u &&
                it->graph.kernel_graph_handle == handle &&
                &it->graph != exclude_graph) {
                return true;
            }
        }
    }
    return false;
}

static void runner_kg_zero_graph_refs(
    litenpu_runner_t *r,
    uint32_t          handle)
{
    runner_async_hdr_t *hdr;
    litenpu_runner_batch_state_t *bs;
    uint32_t i;

    if (r == NULL || handle == 0u) {
        return;
    }
    if (r->active_graph.kernel_graph_handle == handle) {
        r->active_graph.kernel_graph_handle = 0u;
    }
    hdr = runner_async_state_get(r);
    if (hdr != NULL) {
        for (i = 0u; i < hdr->slot_cap; ++i) {
            runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
            if (st != NULL && st->graph.kernel_graph_handle == handle) {
                st->graph.kernel_graph_handle = 0u;
            }
        }
    }
    bs = runner_batch_state_get(r);
    if (bs != NULL) {
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS; ++i) {
            if (bs->items[i].graph.kernel_graph_handle == handle) {
                bs->items[i].graph.kernel_graph_handle = 0u;
            }
        }
    }
}

static bool runner_kg_try_release_entry_handle(
    litenpu_runner_t             *runner,
    litenpu_kernel_graph_entry_t *e)
{
    uint32_t h;

    if (e == NULL) {
        return true;
    }
    if (e->handle == 0u) {
        return true;
    }
    if (runner == NULL) {
        return false;
    }
    if (runner_kg_handle_referenced(runner, e->handle, NULL)) {
        return false;
    }
    h = e->handle;
    (void)litenpu_sched_kernel_graph_release_handle(runner->dev, &e->handle);
    runner_kg_zero_graph_refs(runner, h);
    litenpu_drv_memzero(e, sizeof(*e));
    return true;
}

static void runner_kg_drop_prepared_handle_no_destroy(
    litenpu_runner_t *runner,
    uint32_t          handle)
{
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (runner == NULL || runner->kg_cache == NULL || handle == 0u) {
        return;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->handle == handle) {
            e->handle             = 0u;
            e->key_valid          = 0u;
            e->template_sig       = 0ULL;
            e->template_sig_valid = 0u;
        }
    }
    runner_kg_zero_graph_refs(runner, handle);
}

static void runner_kg_clear_prepared_entry(
    litenpu_runner_t *runner,
    uint32_t          entry_idx)
{
    litenpu_kernel_graph_entry_t *e = runner_kg_prepared_entry_at(runner,
                                                                 entry_idx);
    if (e == NULL) {
        return;
    }
    litenpu_drv_memzero(e, sizeof(*e));
}

static const litenpu_kernel_graph_entry_t *runner_kg_prepared_find_handle(
    const litenpu_runner_t *runner,
    uint32_t                handle,
    uint32_t               *entry_idx_out)
{
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (entry_idx_out != NULL) {
        *entry_idx_out = 0u;
    }
    if (runner == NULL || runner->kg_cache == NULL || handle == 0u) {
        return NULL;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    for (i = 0u; i < count; ++i) {
        const litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->handle == handle) {
            if (entry_idx_out != NULL) {
                *entry_idx_out = base + i;
            }
            return e;
        }
    }
    return NULL;
}

static bool runner_kg_prepared_key_cached(
    const litenpu_runner_t             *runner,
    uint32_t                            seg_off,
    uint32_t                            seg_len,
    uint32_t                            used_space_mask,
    const litenpu_template_key_cache_t *template_cache,
    litenpu_kernel_graph_key_t         *key_out,
    uint32_t                           *entry_idx_out)
{
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (runner == NULL || runner->kg_cache == NULL || key_out == NULL ||
        template_cache == NULL || template_cache->cacheable == 0u) {
        return false;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    for (i = 0u; i < count; ++i) {
        const litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->key_valid == 0u || e->handle == 0u ||
            e->template_sig_valid == 0u ||
            e->template_sig != template_cache->signature) {
            continue;
        }
        if (e->key.template_offset != seg_off ||
            e->key.template_size != seg_len ||
            e->key.num_descs !=
                (seg_len / (uint32_t)LP_HW_TILE_DESC_BYTES) ||
            e->key.required_features !=
                runner->rt_model->loaded.header.required_features ||
            e->key.used_space_mask != used_space_mask) {
            continue;
        }
        *key_out = e->key;
        if (entry_idx_out != NULL) {
            *entry_idx_out = base + i;
        }
        return true;
    }
    return false;
}

static bool runner_kg_entry_key_matches(
    const litenpu_kernel_graph_entry_t *e,
    const litenpu_kernel_graph_key_t   *key,
    const litenpu_template_key_cache_t *template_cache)
{
    if (e == NULL || key == NULL || e->key_valid == 0u || e->handle == 0u) {
        return false;
    }
    if (!runner_kernel_key_eq(&e->key, key)) {
        return false;
    }
    if (template_cache != NULL && template_cache->cacheable != 0u &&
        e->template_sig_valid != 0u &&
        e->template_sig != template_cache->signature) {
        return false;
    }
    return true;
}

static int runner_kg_pick_prepared_slot(
    litenpu_runner_t *runner,
    uint32_t          base,
    uint32_t          count,
    uint32_t         *chosen_out)
{
    uint32_t i;

    if (runner == NULL || chosen_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->key_valid == 0u && e->handle == 0u) {
            *chosen_out = base + i;
            return LITENPU_OK;
        }
    }
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (e->handle == 0u) {
            *chosen_out = base + i;
            return LITENPU_OK;
        }
    }
    for (i = 0u; i < count; ++i) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[base + i];
        if (runner_kg_try_release_entry_handle(runner, e)) {
            *chosen_out = base + i;
            return LITENPU_OK;
        }
    }
    return LITENPU_ERR_POOL_EXHAUSTED;
}

static int runner_kg_prepare_prepared(
    litenpu_runner_t                    *runner,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             used_space_mask,
    const litenpu_template_key_cache_t  *template_cache,
    uint32_t                            *handle_out,
    uint32_t                            *entry_idx_out,
    uint8_t                             *entry_new_out)
{
    litenpu_kernel_graph_key_t key;
    uint32_t base;
    uint32_t count;
    uint32_t i;
    uint32_t chosen = 0u;
    uint32_t seg_off;
    uint32_t seg_len;
    int      rc;

    if (handle_out != NULL) {
        *handle_out = 0u;
    }
    if (entry_idx_out != NULL) {
        *entry_idx_out = 0u;
    }
    if (entry_new_out != NULL) {
        *entry_new_out = 0u;
    }
    if (runner == NULL || runner->kg_cache == NULL || templates == NULL ||
        handle_out == NULL || entry_idx_out == NULL || entry_new_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    base  = runner_kg_prepared_base(runner);
    count = runner_kg_prepared_count(runner);
    if (count == 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    seg_off = runner->plan_info.first_segment_offset_bytes;
    seg_len = runner->plan_info.first_segment_bytes;
    litenpu_drv_memzero(&key, sizeof(key));
    if (!runner_kg_prepared_key_cached(runner, seg_off, seg_len,
                                       used_space_mask, template_cache,
                                       &key, entry_idx_out)) {
        rc = runner_kernel_key_build(runner, templates, templates_len,
                                     seg_off, seg_len, used_space_mask,
                                     NULL, NULL, &key);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (i = 0u; i < count; ++i) {
            const litenpu_kernel_graph_entry_t *e =
                &runner->kg_cache[base + i];
            if (runner_kg_entry_key_matches(e, &key, template_cache)) {
                *entry_idx_out = base + i;
                break;
            }
        }
    }
    if (*entry_idx_out >= base && *entry_idx_out < (base + count) &&
        runner->kg_cache[*entry_idx_out].key_valid != 0u) {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[*entry_idx_out];
        if (template_cache != NULL && template_cache->cacheable != 0u) {
            e->template_sig       = template_cache->signature;
            e->template_sig_valid = 1u;
        } else {
            e->template_sig       = 0ULL;
            e->template_sig_valid = 0u;
        }
        *handle_out    = e->handle;
        *entry_new_out = 0u;
        return LITENPU_OK;
    }
    *entry_idx_out = 0u;
    rc = runner_kg_pick_prepared_slot(runner, base, count, &chosen);
    if (rc != LITENPU_OK) {
        return rc;
    }
    /* Move a matching sync-cache handle (kg_cache[0]) into the prepared slot
     * so batch/async and sync share one owner/handle without duplicating a
     * graph_create or leaving a dangling handle in the sync cache. */
    {
        litenpu_kernel_graph_entry_t *e0 = &runner->kg_cache[0];
        litenpu_kernel_graph_entry_t *e  = &runner->kg_cache[chosen];
        if (runner_kg_entry_key_matches(e0, &key, template_cache)) {
            uint32_t h = e0->handle;
            if (e->handle != 0u &&
                !runner_kg_try_release_entry_handle(runner, e)) {
                return LITENPU_ERR_BUSY;
            }
            litenpu_drv_memzero(e0, sizeof(*e0));
            litenpu_drv_memzero(e, sizeof(*e));
            e->key       = key;
            e->key_valid = 1u;
            e->handle    = h;
            if (template_cache != NULL && template_cache->cacheable != 0u) {
                e->template_sig       = template_cache->signature;
                e->template_sig_valid = 1u;
            }
            *handle_out    = h;
            *entry_idx_out = chosen;
            *entry_new_out = 0u;
            return LITENPU_OK;
        }
    }
    {
        litenpu_kernel_graph_entry_t *e = &runner->kg_cache[chosen];
        if (e->handle != 0u &&
            !runner_kg_try_release_entry_handle(runner, e)) {
            return LITENPU_ERR_BUSY;
        }
        litenpu_drv_memzero(e, sizeof(*e));
        e->key       = key;
        e->key_valid = 1u;
        e->handle    = 0u;
        if (template_cache != NULL && template_cache->cacheable != 0u) {
            e->template_sig       = template_cache->signature;
            e->template_sig_valid = 1u;
        }
        *handle_out    = 0u;
        *entry_idx_out = chosen;
        *entry_new_out = 1u;
    }
    return LITENPU_OK;
}

static int runner_kg_ensure_prepared_graph(
    litenpu_runner_t          *runner,
    litenpu_cmd_graph_t       *graph,
    uint32_t                   entry_idx)
{
    litenpu_kernel_graph_entry_t *e;
    uint32_t                      kh;
    int                           rc;

    if (runner == NULL || graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    e = runner_kg_prepared_entry_at(runner, entry_idx);
    if (e == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    kh = graph->kernel_graph_handle;
    if (kh == 0u) {
        rc = litenpu_sched_ensure_kernel_graph(runner->dev, graph, &kh);
        if (rc != LITENPU_OK) {
            runner_kg_clear_prepared_entry(runner, entry_idx);
            graph->kernel_graph_handle = 0u;
            return rc;
        }
        graph->kernel_graph_handle = kh;
    }
    if (kh == 0u) {
        runner_kg_clear_prepared_entry(runner, entry_idx);
        return LITENPU_ERR_BACKEND;
    }
    if (e->handle != 0u && e->handle != kh) {
        uint32_t old = e->handle;
        if (runner_kg_handle_referenced(runner, old, NULL)) {
            return LITENPU_ERR_BUSY;
        }
        (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                        &e->handle);
        runner_kg_zero_graph_refs(runner, old);
    }
    e->handle = kh;
    return LITENPU_OK;
}

static void runner_kg_release_new_entry_on_submit_fail(
    litenpu_runner_t          *runner,
    litenpu_cmd_graph_t       *graph,
    uint32_t                   entry_idx,
    uint8_t                    entry_new)
{
    litenpu_kernel_graph_entry_t *e;

    if (runner == NULL || graph == NULL || entry_new == 0u) {
        return;
    }
    e = runner_kg_prepared_entry_at(runner, entry_idx);
    if (e == NULL || e->handle == 0u) {
        return;
    }
    if (runner_kg_handle_referenced(runner, e->handle, graph)) {
        return;
    }
    {
        uint32_t h = e->handle;
        (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                        &e->handle);
        if (graph->kernel_graph_handle == h) {
            graph->kernel_graph_handle = 0u;
        }
        litenpu_drv_memzero(e, sizeof(*e));
    }
}

void litenpu_runner_kernel_graph_commit_prepared(
    litenpu_runner_t          *runner,
    const litenpu_cmd_graph_t *graph)
{
    litenpu_kernel_graph_entry_t *e;
    uint32_t                      h;
    uint32_t                      entry_idx = 0u;

    if (runner == NULL || graph == NULL || runner_kg_capacity(runner) == 0u) {
        return;
    }
    h = graph->kernel_graph_handle;
    if (h == 0u) {
        return;
    }
    if (runner_kg_prepared_find_handle(runner, h, &entry_idx) != NULL) {
        return;
    }
    if (graph == &runner->active_graph) {
        e = &runner->kg_cache[0];
        if (e->handle == h) {
            return;
        }
        if (e->handle != 0u) {
            (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                            &e->handle);
        }
        e->handle = h;
        if (runner->active_graph.kernel_graph_handle == h) {
            runner->active_graph.kernel_graph_handle = 0u;
        }
        return;
    }
    {
        uint32_t base = runner_kg_prepared_base(runner);
        uint32_t count = runner_kg_prepared_count(runner);
        uint32_t i;
        for (i = 0u; i < count; ++i) {
            litenpu_kernel_graph_entry_t *pe = &runner->kg_cache[base + i];
            if (pe->key_valid != 0u) {
                continue;
            }
            if (pe->handle == h) {
                return;
            }
            if (pe->handle == 0u) {
                pe->handle = h;
                return;
            }
            if (runner_kg_try_release_entry_handle(runner, pe)) {
                pe->handle = h;
                return;
            }
        }
    }
}

void litenpu_runner_kernel_graph_commit_active(litenpu_runner_t *runner)
{
    uint32_t                      h;
    litenpu_kernel_graph_entry_t *e;

    if (runner == NULL || runner_kg_capacity(runner) == 0u) {
        return;
    }
    h = runner->active_graph.kernel_graph_handle;
    if (h == 0u) {
        return;
    }
    e = &runner->kg_cache[0];
    if (e->handle == h) {
        return;
    }
    if (e->handle != 0u) {
        (void)litenpu_sched_kernel_graph_release_handle(runner->dev, &e->handle);
    }
    e->handle = h;
}

void litenpu_runner_kernel_graph_invalidate_active(litenpu_runner_t *runner)
{
    litenpu_kernel_graph_entry_t *e = NULL;
    uint32_t h_active;
    uint32_t base;
    uint32_t count;
    uint32_t i;

    if (runner == NULL) {
        return;
    }
    if (runner_kg_capacity(runner) > 0u) {
        base  = runner_kg_prepared_base(runner);
        count = runner_kg_prepared_count(runner);
        for (i = 0u; i < count; ++i) {
            litenpu_kernel_graph_entry_t *pe = &runner->kg_cache[base + i];
            if (pe->handle != 0u) {
                uint32_t h = pe->handle;
                (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                                &pe->handle);
                runner_kg_zero_graph_refs(runner, h);
            }
            litenpu_drv_memzero(pe, sizeof(*pe));
        }
        e = &runner->kg_cache[0];
    }
    h_active = runner->active_graph.kernel_graph_handle;
    if (h_active != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &runner->active_graph);
    }
    if (e != NULL) {
        if (e->handle == h_active) {
            e->handle = 0u;
        } else if (e->handle != 0u) {
            uint32_t old = e->handle;
            if (runner->active_graph.kernel_graph_handle == old) {
                runner->active_graph.kernel_graph_handle = 0u;
            }
            (void)litenpu_sched_kernel_graph_release_handle(runner->dev,
                                                             &e->handle);
        }
    } else if (runner->active_graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &runner->active_graph);
    }
}

static uint32_t runner_kg_prepare_active(
    litenpu_runner_t                    *r,
    const litenpu_kernel_graph_key_t    *key,
    const litenpu_template_key_cache_t  *template_cache)
{
    litenpu_kernel_graph_entry_t *e;

    if (r == NULL) {
        return 0u;
    }
    if (runner_kg_capacity(r) == 0u) {
        if (r->active_graph.kernel_graph_handle != 0u) {
            (void)litenpu_sched_kernel_graph_release(r->dev,
                                                     &r->active_graph);
        }
        return 0u;
    }
    if (key == NULL) {
        return 0u;
    }
    e = &r->kg_cache[0];
    if (e->key_valid != 0u && runner_kernel_key_eq(&e->key, key)) {
        if (template_cache != NULL && template_cache->cacheable != 0u) {
            e->template_sig       = template_cache->signature;
            e->template_sig_valid = 1u;
        } else {
            e->template_sig       = 0ULL;
            e->template_sig_valid = 0u;
        }
        return e->handle;
    }
    {
        uint32_t base  = runner_kg_prepared_base(r);
        uint32_t count = runner_kg_prepared_count(r);
        uint32_t i;

        for (i = 0u; i < count; ++i) {
            litenpu_kernel_graph_entry_t *pe = &r->kg_cache[base + i];
            if (!runner_kg_entry_key_matches(pe, key, template_cache)) {
                continue;
            }
            {
                uint32_t h = pe->handle;
                if (e->handle != 0u) {
                    uint32_t old = e->handle;
                    if (r->active_graph.kernel_graph_handle == old) {
                        r->active_graph.kernel_graph_handle = 0u;
                    }
                    (void)litenpu_sched_kernel_graph_release_handle(
                        r->dev, &e->handle);
                }
                litenpu_drv_memzero(e, sizeof(*e));
                e->key       = *key;
                e->key_valid = 1u;
                e->handle    = h;
                if (template_cache != NULL &&
                    template_cache->cacheable != 0u) {
                    e->template_sig       = template_cache->signature;
                    e->template_sig_valid = 1u;
                } else {
                    e->template_sig       = 0ULL;
                    e->template_sig_valid = 0u;
                }
                litenpu_drv_memzero(pe, sizeof(*pe));
                return h;
            }
        }
    }
    if (e->handle != 0u) {
        uint32_t old = e->handle;
        if (r->active_graph.kernel_graph_handle == old) {
            r->active_graph.kernel_graph_handle = 0u;
        }
        (void)litenpu_sched_kernel_graph_release_handle(r->dev, &e->handle);
    }
    e->key       = *key;
    e->key_valid = 1u;
    e->handle    = 0u;
    if (template_cache != NULL && template_cache->cacheable != 0u) {
        e->template_sig       = template_cache->signature;
        e->template_sig_valid = 1u;
    } else {
        e->template_sig       = 0ULL;
        e->template_sig_valid = 0u;
    }
    return 0u;
}

static void runner_kg_detach_active_mirror(litenpu_runner_t *r)
{
    if (r == NULL || runner_kg_capacity(r) == 0u) {
        return;
    }
    litenpu_runner_kernel_graph_commit_active(r);
    r->active_graph.kernel_graph_handle = 0u;
}

static void runner_kg_release_all(litenpu_runner_t *r)
{
    uint32_t cap;
    uint32_t i;

    if (r == NULL) {
        return;
    }
    cap = runner_kg_capacity(r);
    if (cap > 0u) {
        if (r->active_graph.kernel_graph_handle != 0u) {
            litenpu_runner_kernel_graph_commit_active(r);
        }
        for (i = 0u; i < cap; ++i) {
            if (r->kg_cache[i].handle != 0u) {
                uint32_t old = r->kg_cache[i].handle;
                if (r->active_graph.kernel_graph_handle == old) {
                    r->active_graph.kernel_graph_handle = 0u;
                }
                (void)litenpu_sched_kernel_graph_release_handle(
                    r->dev, &r->kg_cache[i].handle);
            }
            litenpu_drv_memzero(&r->kg_cache[i], sizeof(r->kg_cache[i]));
        }
    }
    if (r->active_graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(r->dev, &r->active_graph);
    }
}

/* Lifecycle Helpers ---------------------------------------------------------------------------- */

static int runner_alloc_struct(litenpu_device_t *dev, litenpu_runner_t **out)
{
    litenpu_runner_t *r = NULL;
    void             *pool_block = NULL;
    int32_t           slot = -1;
    int               rc;

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = NULL;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((dev->hooks.host_alloc == NULL) != (dev->hooks.host_free == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dev->hooks.host_alloc != NULL) {
        r = (litenpu_runner_t *)runner_host_alloc(dev, sizeof(struct litenpu_runner),
                                                  (size_t)LITENPU_ALIGN_BYTES);
        if (r == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r, sizeof(*r));
        r->owns_heap_runner = true;
        r->static_slot      = -1;
    } else {
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_RUNNER,
                                sizeof(struct litenpu_runner), &pool_block, &slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r = (litenpu_runner_t *)pool_block;
        litenpu_drv_memzero(r, sizeof(*r));
        r->owns_heap_runner = false;
        r->static_slot      = slot;
    }
    r->pool_desc_slot    = -1;
    r->pool_stream_slot  = -1;
    r->pool_scratch_slot = -1;
    r->dev = dev;
    *out = r;
    return LITENPU_OK;
}

static void runner_async_unpin_active(litenpu_runner_t *r)
{
    if (r == NULL) {
        return;
    }
    if (r->active_out_pinned > 0u && r->active_outs != NULL) {
        runner_unpin_outputs(r, r->active_outs, r->active_out_pinned);
    }
    if (r->active_in_pinned > 0u && r->active_ins != NULL) {
        runner_unpin_inputs(r, r->active_ins, r->active_in_pinned);
    }
    r->active_in_pinned  = 0u;
    r->active_out_pinned = 0u;
}

static void runner_async_clear_state(litenpu_runner_t *r)
{
    r->async_active         = false;
    r->async_submitted      = false;
    r->active_sync_output_bo = false;
    r->active_num_in        = 0u;
    r->active_num_out       = 0u;
    r->active_in_pinned      = 0u;
    r->active_out_pinned     = 0u;
    r->active_direct_in_bo   = NULL;
    r->active_direct_out_bo  = NULL;
}

static void runner_async_record_terminal(litenpu_runner_t *r, int32_t rc)
{
    if (r == NULL) {
        return;
    }
    r->async_completed_valid = true;
    r->async_completed_fence = r->active_fence;
    r->async_completed_rc    = rc;
    litenpu_drv_memzero(&r->async_completed_stats,
                        sizeof(r->async_completed_stats));
    runner_async_unpin_active(r);
    runner_async_clear_state(r);
}

static int runner_async_complete(
    litenpu_runner_t    *r,
    uint64_t             hw_cyc,
    uint64_t             stl_cyc,
    litenpu_run_stats_t *stats_out)
{
    litenpu_fence_t      fence = r->active_fence;
    uint32_t             num_out = r->active_num_out;
    litenpu_runner_out_t *outs = r->active_outs;
    bool                 sync_output_bo = r->active_sync_output_bo;
    bool                 direct_out_active = (r->active_direct_out_bo != NULL);
    litenpu_rt_slot_overrides_t overrides;
    litenpu_run_stats_t  local_stats;
    int                  rc;

    litenpu_rt_slot_overrides_init(&overrides);
    overrides.slot_bos[LITENPU_RUNNER_SLOT_INPUT]  = r->active_direct_in_bo;
    overrides.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] = r->active_direct_out_bo;
    if (r->active_direct_in_bo != NULL && r->inputs != NULL) {
        overrides.slot_offsets[LITENPU_RUNNER_SLOT_INPUT] =
            (uint64_t)r->inputs[0].arena_offset;
    }
    if (r->active_direct_out_bo != NULL && r->outputs != NULL) {
        overrides.slot_offsets[LITENPU_RUNNER_SLOT_OUTPUT] =
            (uint64_t)r->outputs[0].arena_offset;
    }
    if (direct_out_active && !sync_output_bo &&
        r->caps.mem_is_device_local == 0u) {
        overrides.skip_sync_mask |= (1u << (uint32_t)LITENPU_RUNNER_SLOT_OUTPUT);
    }
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));
    rc = litenpu_exec_sync_workspace_ex(
        r->rt_model, r->ws, runner_ws_sync_mut(r->ws),
        LITENPU_SYNC_FROM_DEV, &overrides);
    if (rc == LITENPU_OK) {
        rc = runner_copy_outputs_from_workspace(r, outs, num_out,
                                                sync_output_bo,
                                                direct_out_active,
                                                &overrides);
    }
    if (rc != LITENPU_OK) {
        runner_async_record_terminal(r, rc);
        return rc;
    }
    runner_build_stats(r, r->active_t0_us, hw_cyc, stl_cyc,
                       r->plan_info.logical_ops, r->plan_info.padded_ops,
                       &local_stats);
    r->async_completed_valid = true;
    r->async_completed_fence = fence;
    r->async_completed_stats = local_stats;
    r->async_completed_rc    = LITENPU_OK;
    if (stats_out != NULL) {
        *stats_out = local_stats;
    }
    runner_async_unpin_active(r);
    runner_async_clear_state(r);
    return LITENPU_OK;
}

static int runner_init_common(
    litenpu_runner_t              *r,
    litenpu_rt_model_t            *rt,
    bool                           owns_rt,
    const litenpu_runner_cfg_t    *cfg_in)
{
    litenpu_device_t            *dev;
    litenpu_runner_cfg_t         eff_cfg;
    litenpu_rt_workspace_cfg_t   wcfg;
    lp_loaded_package_t         *loaded;
    void                        *pool_block = NULL;
    bool                         has_host;
    bool                         shared_template;
    uint32_t                     tbytes;
    uint32_t                     desc_need;
    uint32_t                     i;
    int                          rc;

    if (r == NULL || rt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    dev = r->dev;
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (cfg_in != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg_in, sizeof(eff_cfg));
    } else {
        litenpu_runner_cfg_init_default(&eff_cfg);
    }
    if (eff_cfg.timeout_ms == 0u) {
        eff_cfg.timeout_ms = (dev->default_timeout_ms != 0u)
            ? dev->default_timeout_ms
            : (uint32_t)LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    }
    if (eff_cfg.fallback_policy != LITENPU_FALLBACK_AUTO_CPU &&
        eff_cfg.fallback_policy != LITENPU_FALLBACK_DISABLED &&
        eff_cfg.fallback_policy != LITENPU_FALLBACK_FORCE_CPU) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!rt->initialized || rt->dev != dev || rt->loaded.pkg == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    r->num_cores = litenpu_get_num_cores(dev);
    if (r->num_cores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (eff_cfg.preferred_core != LITENPU_CORE_ANY &&
        eff_cfg.preferred_core >= r->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((rt->num_inputs > 0u && rt->inputs == NULL) ||
        (rt->num_outputs > 0u && rt->outputs == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    r->cfg         = eff_cfg;
    r->rt_model    = rt;
    r->owns_rt_model = owns_rt;
    r->rt_ready    = true;
    r->load_diag   = rt->load_diag;
    r->pkg_blob    = rt->pkg_blob;
    r->inputs      = rt->inputs;
    r->outputs     = rt->outputs;
    r->num_inputs  = rt->num_inputs;
    r->num_outputs = rt->num_outputs;
    litenpu_drv_memzero(r->io_cache_ins, sizeof(r->io_cache_ins));
    litenpu_drv_memzero(r->io_cache_outs, sizeof(r->io_cache_outs));
    loaded = &rt->loaded;
    r->num_layers            = loaded->plan.step_count;
    r->num_steps             = loaded->plan.step_count;
    r->source_op_count       = loaded->plan.source_op_count;
    r->required_features     = loaded->header.required_features;
    r->total_arena_bytes     = loaded->plan.total_arena_bytes;
    r->total_onchip_bytes    = loaded->plan.total_onchip_bytes;
    r->workspace_bytes       = loaded->workspace_bytes;
    r->model_resident_bytes  = loaded->model_resident_bytes;
    r->onchip_required_bytes = loaded->onchip_required_bytes;

    if (loaded->plan_cache != NULL) {
        r->plan_info = loaded->plan_cache->plan_info;
    } else {
        rc = litenpu_exec_inspect_plan(rt, &r->plan_info);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    r->hw_layers           = r->plan_info.hw_layers;
    r->cpu_fallback_layers = r->plan_info.cpu_fallback_layers;
    /* DISABLED rejects genuine CPU operator fallback layers only. Frozen layout-only
     * mechanics (COPY_STRIDED/PAD_TAIL/TRANSPOSE/QUANTIZE/DEQUANTIZE/SYNC_RANGE)
     * execute in declared order on the host path but are not operator fallback. */
    if (r->cfg.fallback_policy == LITENPU_FALLBACK_DISABLED &&
        r->plan_info.cpu_fallback_layers > 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    tbytes = loaded->templates_bytes;
    if ((tbytes % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    desc_need = tbytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
    if (eff_cfg.static_desc_buf != NULL &&
        eff_cfg.static_desc_cap < desc_need) {
        return LITENPU_ERR_BOUNDS;
    }

    has_host = runner_has_host_alloc(dev);

    r->has_width64_reloc = 0u;
    if (loaded->plan_cache != NULL) {
        r->has_width64_reloc =
            ((loaded->plan_cache->flags & LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC) != 0u)
                ? 1u : 0u;
    } else {
        for (i = 0u; i < loaded->reloc_count; ++i) {
            lp_reloc_t rel;
            litenpu_drv_memzero(&rel, sizeof(rel));
            rc = lp_load_read_reloc(loaded, i, &rel);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (rel.width == (uint8_t)LP_RELOC_WIDTH_64) {
                r->has_width64_reloc = 1u;
                break;
            }
        }
    }
    shared_template = (!has_host &&
                       eff_cfg.enable_hw_baking &&
                       eff_cfg.static_desc_buf == NULL &&
                       tbytes > 0u &&
                       rt->shared_templates != NULL &&
                       rt->shared_templates_bytes == tbytes &&
                       tbytes <= (uint32_t)LITENPU_MODEL_TEMPLATE_SLOT_BYTES);

    r->batch_supported_cached =
        runner_batch_supported_model_raw(r) ? 1u : 0u;
    r->batch_state_bytes_cached = (r->batch_supported_cached != 0u)
        ? runner_batch_state_bytes_raw(r) : 0u;
    r->batch_support_ready = 1u;

    if (runner_has_kernel_ops(dev) && has_host && r->plan_info.hw_layers > 0u) {
        uint32_t prepared_cap = r->plan_info.pure_hw_single_seg
            ? (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS : 0u;
        uint32_t kg_cap = r->plan_info.hw_layers;
        size_t   kg_bytes;
        size_t   batch_bytes = runner_batch_state_bytes(r);
        void    *kg_mem;

        if (kg_cap > (UINT32_MAX - prepared_cap)) {
            return LITENPU_ERR_NO_MEM;
        }
        kg_cap += prepared_cap;
        kg_bytes = (size_t)kg_cap * sizeof(litenpu_kernel_graph_entry_t);

        if (batch_bytes != 0u) {
            if (kg_bytes > (SIZE_MAX - 128u - batch_bytes)) {
                return LITENPU_ERR_NO_MEM;
            }
            kg_bytes += 64u + batch_bytes;
        }
        kg_mem = runner_host_alloc(dev, kg_bytes, 64u);
        if (kg_mem == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(kg_mem, kg_bytes);
        r->kg_cache = (litenpu_kernel_graph_entry_t *)kg_mem;
    }

    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = eff_cfg.preferred_core;
    /* Public contexts/sessions/adapters transparently fall back the ONCHIP
     * workspace to DDR ARENA when all compatible cores lack per-core ONCHIP
     * capacity; direct runtime workspace init stays strict by default. */
    wcfg.allow_onchip_ddr_fallback = true;
    /* FORCE_CPU executes every declared step on the host CPU through slot host
     * pointers; map planned ONCHIP workspace slots to host-visible DDR ARENA
     * up front instead of allocating a host-pointer-less ONCHIP BO. */
    wcfg.force_ddr_workspace =
        (eff_cfg.fallback_policy == LITENPU_FALLBACK_FORCE_CPU);
    {
        litenpu_runner_scratch_layout_t layout;
        uint64_t need;
        rc = litenpu_runner_scratch_layout_calc(
            NULL, (size_t)(~(size_t)0u), r->num_inputs, r->num_outputs,
            r->rt_model->slot_count, (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS,
            &layout);
        if (rc != LITENPU_OK) {
            return rc;
        }
        need = (uint64_t)layout.required_bytes;
        if (!has_host && eff_cfg.static_arena_buf == NULL &&
            need > (uint64_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES) {
            /*
             * Static pool fallback: cap the async layout request to the pool
             * slot; `runner_async_state_init()` deterministically selects the
             * largest in-flight slot count that fits in the available scratch.
             */
            need = (uint64_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES;
        }
        wcfg.scratch_bytes = need;
    }
    if (has_host) {
        rc = litenpu_rt_workspace_create(dev, rt, &wcfg, &r->ws_dyn);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r->ws         = r->ws_dyn;
        r->ws_dynamic = true;
        r->ws_ready   = true;
    } else {
        if (eff_cfg.static_arena_buf != NULL) {
            wcfg.static_scratch_buf   = eff_cfg.static_arena_buf;
            wcfg.static_scratch_bytes = eff_cfg.static_arena_bytes;
        } else {
            pool_block = NULL;
            rc = litenpu_pool_claim(
                dev->pool, LITENPU_POOL_RUNNER_SCRATCH,
                (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
                &pool_block, &r->pool_scratch_slot);
            if (rc != LITENPU_OK) {
                return rc;
            }
            wcfg.static_scratch_buf   = pool_block;
            wcfg.static_scratch_bytes = (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES;
        }
        /*
         * Runner templates live in model-shared or runner descriptor/stream
         * buffers; workspace scratch only carries per-runner cache/async state,
         * sized above (capped to the static scratch pool slot). The static
         * embedded workspace links the runner-owned sync sidecar.
         */
        wcfg.sync_state = &r->ws_owned_sync;
        rc = litenpu_rt_workspace_init(&r->ws_owned, dev, rt, &wcfg);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r->ws         = &r->ws_owned;
        r->ws_dynamic = false;
        r->ws_ready   = true;
    }
    r->caps           = r->ws->caps;
    r->effective_core = r->ws->core_id;

    runner_cache_init(r);
    runner_async_state_init(r);
    rc = litenpu_rt_workspace_build_binding_table(rt, r->ws, &r->bindings);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (eff_cfg.static_desc_buf != NULL) {
        r->desc_buf       = eff_cfg.static_desc_buf;
        r->desc_cap       = eff_cfg.static_desc_cap;
        r->desc_is_caller = true;
    } else if (shared_template) {
        r->desc_buf              = (litenpu_hw_tile_desc_t *)(uintptr_t)rt->shared_templates;
        r->desc_cap              = desc_need;
        r->desc_is_model_shared  = true;
    } else if (has_host) {
        /*
         * Allocate the runner-owned baked descriptor buffer once at create so
         * the first inference performs no hidden template-buffer allocation;
         * template relocation/baking itself remains lazy on first use.
         */
        if (tbytes > 0u) {
            void *mem = runner_host_alloc(dev, (size_t)tbytes,
                                          (size_t)LITENPU_ALIGN_BYTES);
            if (mem == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            r->heap_descs = mem;
            r->desc_buf   = (litenpu_hw_tile_desc_t *)mem;
            r->desc_cap   = desc_need;
        }
    } else if (eff_cfg.enable_hw_baking) {
        if (desc_need > (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        pool_block = NULL;
        rc = litenpu_pool_claim(
            dev->pool, LITENPU_POOL_RUNNER_DESCS,
            (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t),
            &pool_block, &r->pool_desc_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        r->desc_buf       = (litenpu_hw_tile_desc_t *)pool_block;
        r->desc_cap       = (uint32_t)LITENPU_RUNNER_STATIC_DESC_CAP;
        r->desc_is_static = true;
    }

    if (has_host) {
        /* Stream relocation storage is allocated lazily only on non-baked paths. */
    } else if (!shared_template && !eff_cfg.enable_hw_baking && tbytes > 0u) {
        /* Non-baked runners always relocate through the stream buffer; claim now so
         * create reports static stream capacity/pool exhaustion deterministically. */
        if (desc_need > (uint32_t)LITENPU_RUNNER_STATIC_STREAM_CAP) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        pool_block = NULL;
        rc = litenpu_pool_claim(
            dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS,
            (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t),
            &pool_block, &r->pool_stream_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
        {
            uint32_t slices = (uint32_t)LITENPU_RUNNER_STATIC_STREAM_CAP /
                              desc_need;
            if (slices > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
                slices = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
            }
            if (slices == 0u) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            r->stream_desc_buf     = (litenpu_hw_tile_desc_t *)pool_block;
            r->stream_desc_cap     = desc_need * slices;
            r->stream_is_static    = true;
            r->stream_slice_stride = desc_need;
            r->stream_slice_count  = slices;
        }
    }
    /* Baking-enabled non-shared static runners use their runner descriptor slot for
     * baked templates and claim a stream slot lazily in `runner_ensure_stream_buf()`
     * only if a runtime override/fallback actually needs stream relocation. */

    /*
     * Model-owned shared templates are already baked at attach time; borrowed
     * read-only by every context. Caller-supplied static descriptor storage
     * keeps the legacy create-time populate contract. Runner-owned storage is
     * baked/relocated on first use so create/init does not pay for unused
     * baked/stream templates.
     */
    if (eff_cfg.enable_hw_baking && tbytes > 0u) {
        if (shared_template) {
            uint64_t bsig = 0ULL;
            r->baked_len = tbytes;
            if (runner_template_sig_baked(r, &bsig) == LITENPU_OK) {
                runner_baked_cache_store(r, (const uint8_t *)r->desc_buf,
                                         r->baked_len, bsig);
            }
        } else if (r->desc_is_caller) {
            uint64_t bsig = 0ULL;
            rc = runner_relocate_templates_to(
                r, NULL,
                (uint8_t *)r->desc_buf,
                (uint64_t)r->desc_cap * (uint64_t)LP_HW_TILE_DESC_BYTES,
                &r->baked_len);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (runner_template_sig_baked(r, &bsig) == LITENPU_OK) {
                runner_baked_cache_store(r, (const uint8_t *)r->desc_buf,
                                         r->baked_len, bsig);
            }
        }
    }

    /* Active async descriptor storage. */
    if (r->num_inputs <= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO &&
        r->num_outputs <= (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO) {
        r->active_ins  = r->static_active_ins;
        r->active_outs = r->static_active_outs;
    } else if (has_host) {
        size_t in_bytes  = (size_t)((r->num_inputs > 0u) ? r->num_inputs : 1u) *
                           sizeof(litenpu_runner_in_t);
        size_t out_bytes = (size_t)((r->num_outputs > 0u) ? r->num_outputs : 1u) *
                           sizeof(litenpu_runner_out_t);
        r->heap_active_ins = runner_host_alloc(dev, in_bytes, 16u);
        if (r->heap_active_ins == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        r->heap_active_outs = runner_host_alloc(dev, out_bytes, 16u);
        r->active_ins  = (litenpu_runner_in_t *)r->heap_active_ins;
        r->active_outs = (litenpu_runner_out_t *)r->heap_active_outs;
        if (r->heap_active_outs == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r->heap_active_ins, in_bytes);
        litenpu_drv_memzero(r->heap_active_outs, out_bytes);
    } else {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_STATIC_MAX_IO; ++i) {
        litenpu_drv_memzero(&r->static_active_ins[i], sizeof(r->static_active_ins[i]));
        litenpu_drv_memzero(&r->static_active_outs[i], sizeof(r->static_active_outs[i]));
    }
    return LITENPU_OK;
}

/* Public Default Config, Size & Package Runner Construction ------------------------------------ */

void litenpu_runner_cfg_init_default(litenpu_runner_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy  = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->timeout_ms       = LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    cfg->enable_hw_baking = true;
}

size_t litenpu_runner_struct_size(void)
{
    return sizeof(struct litenpu_runner);
}

int litenpu_runner_create(
    litenpu_device_t           *dev,
    const void                 *pkg_blob,
    size_t                      pkg_bytes,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out)
{
    litenpu_runner_t         *r = NULL;
    litenpu_rt_model_cfg_t    rt_cfg;
    int                       rc;

    if (dev == NULL || pkg_blob == NULL || runner_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *runner_out = NULL;
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)UINT32_MAX) {
        return LITENPU_ERR_BOUNDS;
    }
#endif
    rc = runner_alloc_struct(dev, &r);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_rt_model_cfg_init_default(&rt_cfg);
    rt_cfg.preferred_core = (cfg != NULL) ? cfg->preferred_core : LITENPU_CORE_ANY;
    rt_cfg.copy_pkg_blob  = runner_has_host_alloc(dev);
    r->owns_rt_model      = true;
    rc = litenpu_rt_model_init(&r->rt_owned, dev, pkg_blob, pkg_bytes, &rt_cfg);
    if (rc != LITENPU_OK) {
        litenpu_runner_destroy(r);
        return rc;
    }
    r->rt_model = &r->rt_owned;
    r->rt_ready = true;
    rc = runner_init_common(r, &r->rt_owned, true, cfg);
    if (rc != LITENPU_OK) {
        litenpu_runner_destroy(r);
        return rc;
    }
    *runner_out = r;
    return LITENPU_OK;
}

int litenpu_runner_create_from_model(
    litenpu_device_t           *dev,
    const struct litenpu_model *model,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out)
{
    litenpu_rt_model_t *rt;
    litenpu_runner_t   *r = NULL;
    int                 rc;

    if (dev == NULL || model == NULL || runner_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *runner_out = NULL;
    rt = litenpu_model_get_rt_model(model);
    if (rt == NULL || !rt->initialized || rt->dev != dev) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_alloc_struct(dev, &r);
    if (rc != LITENPU_OK) {
        return rc;
    }
    r->rt_model      = rt;
    r->owns_rt_model = false;
    r->rt_ready      = true;
    rc = runner_init_common(r, rt, false, cfg);
    if (rc != LITENPU_OK) {
        litenpu_runner_destroy(r);
        return rc;
    }
    *runner_out = r;
    return LITENPU_OK;
}

static void runner_async_destroy_wait(litenpu_runner_t *r)
{
    litenpu_fence_t fence;
    uint32_t        slice_ms;

    if (r == NULL || !r->async_active) {
        return;
    }
    if (!r->async_submitted || r->dev == NULL ||
        r->active_fence.job_id == 0ULL) {
        /* Prepared but never submitted: no DMA can reference BOs. */
        runner_async_unpin_active(r);
        runner_async_clear_state(r);
        return;
    }
    fence = r->active_fence;
    slice_ms = (r->cfg.timeout_ms != 0u &&
                r->cfg.timeout_ms < (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS)
        ? r->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS;

    /* Retire queued/deferred work deterministically without waiting for ring slots. */
    if (litenpu_sched_cancel(r->dev, fence) == LITENPU_OK) {
        int prc = litenpu_poll(r->dev, fence);
        if (prc == LITENPU_POLL_DONE) {
            (void)runner_async_complete(r, 0ULL, 0ULL, NULL);
            return;
        }
        if (prc != LITENPU_POLL_PENDING && prc < 0) {
            runner_async_record_terminal(r, prc);
            return;
        }
    }

    /*
     * Destroy must never release BO pins/workspace while DMA may still touch them.
     * Loop bounded wait/poll slices until the scheduler reports a terminal
     * completion/fault/cancel/reset; the scheduler watchdog automatically
     * soft-resets and drains a stalled core on timeout. Normal wait/poll callers
     * keep their timeout semantics (timeout retains pending state and pins).
     */
    for (;;) {
        uint64_t hw_cyc = 0ULL;
        uint64_t stl_cyc = 0ULL;
        int wrc = litenpu_wait_with_stats(r->dev, fence, slice_ms,
                                          &hw_cyc, &stl_cyc);
        int prc;

        if (wrc == LITENPU_OK) {
            (void)runner_async_complete(r, hw_cyc, stl_cyc, NULL);
            return;
        }
        prc = litenpu_poll(r->dev, fence);
        if (prc == LITENPU_POLL_PENDING) {
            continue;
        }
        if (prc == LITENPU_POLL_DONE) {
            (void)runner_async_complete(r, 0ULL, 0ULL, NULL);
            return;
        }
        runner_async_record_terminal(r, prc);
        return;
    }
}

void litenpu_runner_destroy(litenpu_runner_t *runner)
{
    litenpu_device_t *dev;
    litenpu_pool_t   *pool;
    bool              owns_heap;
    int32_t           slot;
    int32_t           desc_slot;
    int32_t           stream_slot;
    int32_t           scratch_slot;

    if (runner == NULL) {
        return;
    }
    dev          = runner->dev;
    pool         = (dev != NULL) ? dev->pool : NULL;
    owns_heap    = runner->owns_heap_runner;
    slot         = runner->static_slot;
    desc_slot    = runner->pool_desc_slot;
    stream_slot  = runner->pool_stream_slot;
    scratch_slot = runner->pool_scratch_slot;

    litenpu_runner_abort_batch_all(runner);
    if (runner->async_active) {
        if (runner_has_multi_async(runner)) {
            runner_async_destroy_wait_multi(runner);
        } else {
            runner_async_destroy_wait(runner);
        }
    }
    /* Release all cached/active kernel graph handles after async drain, exactly once. */
    runner_kg_release_all(runner);
    if (runner->ws_dynamic && runner->ws_dyn != NULL) {
        litenpu_rt_workspace_destroy(runner->ws_dyn);
    } else if (runner->ws_ready && runner->ws == &runner->ws_owned) {
        litenpu_rt_workspace_fini(&runner->ws_owned);
    }
    if (runner->owns_rt_model && runner->rt_ready &&
        runner->rt_model == &runner->rt_owned) {
        litenpu_rt_model_fini(&runner->rt_owned);
    }
    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (runner->heap_descs != NULL) {
            runner_host_free(dev, runner->heap_descs);
        }
        if (runner->heap_stream_descs != NULL) {
            runner_host_free(dev, runner->heap_stream_descs);
        }
        if (runner->heap_active_ins != NULL) {
            runner_host_free(dev, runner->heap_active_ins);
        }
        if (runner->heap_active_outs != NULL) {
            runner_host_free(dev, runner->heap_active_outs);
        }
        if (runner->kg_cache != NULL) {
            runner_host_free(dev, runner->kg_cache);
            runner->kg_cache = NULL;
        }
    } else {
        runner->kg_cache = NULL;
    }
    litenpu_pool_release(pool, LITENPU_POOL_RUNNER_DESCS, desc_slot);
    litenpu_pool_release(pool, LITENPU_POOL_RUNNER_STREAM_DESCS, stream_slot);
    litenpu_pool_release(pool, LITENPU_POOL_RUNNER_SCRATCH, scratch_slot);
    litenpu_drv_memzero(runner, sizeof(*runner));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        runner_host_free(dev, runner);
    } else if (slot >= 0) {
        litenpu_pool_release(pool, LITENPU_POOL_RUNNER, slot);
    }
}

/* Introspection -------------------------------------------------------------------------------- */

uint32_t litenpu_runner_num_inputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_inputs : 0u;
}

uint32_t litenpu_runner_num_outputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_outputs : 0u;
}

int litenpu_runner_get_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_inputs || runner->inputs == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(out, &runner->inputs[idx], sizeof(*out));
    return LITENPU_OK;
}

int litenpu_runner_get_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_outputs || runner->outputs == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(out, &runner->outputs[idx], sizeof(*out));
    return LITENPU_OK;
}

/* Internal Immutable IO Metadata & Cached Prepack Accessors ---------------------------------- */

const litenpu_io_info_t *ltr_runner_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx)
{
    if (runner == NULL || idx >= runner->num_inputs || runner->inputs == NULL) {
        return NULL;
    }
    return &runner->inputs[idx];
}

const litenpu_io_info_t *ltr_runner_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx)
{
    if (runner == NULL || idx >= runner->num_outputs || runner->outputs == NULL) {
        return NULL;
    }
    return &runner->outputs[idx];
}

int ltr_runner_input_prepack_meta(
    litenpu_runner_t *runner,
    uint32_t          idx,
    bool             *requires_out,
    uint32_t         *storage_bytes_out,
    uint32_t         *rows_out,
    uint32_t         *channels_out)
{
    const litenpu_io_info_t *info;

    if (runner == NULL || idx >= runner->num_inputs || runner->inputs == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    info = &runner->inputs[idx];
    if (ltr_prepack_meta_cached(info, runner_io_cache_in(runner, idx),
                                requires_out, storage_bytes_out,
                                rows_out, channels_out) != 0) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

int litenpu_runner_get_pkg_summary(
    const litenpu_runner_t *runner,
    uint32_t               *num_layers_out,
    uint32_t               *hw_layers_out,
    uint32_t               *cpu_layers_out,
    uint32_t               *arena_bytes_out)
{
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_layers_out != NULL) {
        *num_layers_out = runner->num_layers;
    }
    if (hw_layers_out != NULL) {
        *hw_layers_out = runner->hw_layers;
    }
    if (cpu_layers_out != NULL) {
        *cpu_layers_out = runner->cpu_fallback_layers;
    }
    if (arena_bytes_out != NULL) {
        *arena_bytes_out = (runner->total_arena_bytes > (uint64_t)LITENPU_RUNNER_U32_MAX)
            ? LITENPU_RUNNER_U32_MAX
            : (uint32_t)runner->total_arena_bytes;
    }
    return LITENPU_OK;
}

uint64_t litenpu_runner_workspace_available_bytes(const litenpu_runner_t *runner)
{
    if (runner == NULL || runner->ws == NULL || !runner->ws->initialized) {
        return 0ULL;
    }
    return runner->ws->available_bytes;
}

uint32_t litenpu_runner_num_arena_slots(const litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return 0u;
    }
    return (runner->async_arena_slots != 0u) ? runner->async_arena_slots : 1u;
}

bool litenpu_runner_is_pure_hw_single_seg(const litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return false;
    }
    return runner->plan_info.pure_hw_single_seg;
}

int litenpu_runner_get_io_copy_stats(
    const litenpu_runner_t         *runner,
    litenpu_runner_io_copy_stats_t *stats_out)
{
    if (runner == NULL || stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memcpy(stats_out, &runner->io_stats, sizeof(*stats_out));
    return LITENPU_OK;
}

void litenpu_runner_reset_io_copy_stats(litenpu_runner_t *runner)
{
    if (runner != NULL) {
        litenpu_drv_memzero(&runner->io_stats, sizeof(runner->io_stats));
    }
}

/* Synchronous Execution ------------------------------------------------------------------------ */

static int runner_run_multi_impl(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    bool                                      coherent_io,
    litenpu_run_stats_t                      *stats_out)
{
    const uint8_t      *templates = NULL;
    uint32_t            templates_len = 0u;
    litenpu_template_key_cache_t tkey;
    uint32_t            exec_flags;
    bool                sync_input_to_dev;
    bool                input_pre_synced = false;
    bool                direct_in = false;
    bool                direct_out = false;
    bool                direct_active = false;
    litenpu_rt_slot_overrides_t overrides;
    litenpu_binding_table_t run_bindings;
    const litenpu_binding_table_t *exec_bindings = NULL;
    uint32_t            pin_in_done = 0u;
    uint32_t            pin_out_done = 0u;
    litenpu_kernel_graph_entry_t *kg_cache = NULL;
    uint32_t            kg_cache_cap = 0u;
    uint64_t            t0;
    litenpu_run_stats_t local_stats;
    int                 rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_sync_workspace_bindings(runner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    exec_bindings = &runner->bindings;
    litenpu_rt_slot_overrides_init(&overrides);
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    runner_plan_direct_overrides(runner, inputs, prepack_bindings,
                                 num_inputs, outputs,
                                 num_outputs, coherent_io, &overrides,
                                 &direct_in, &direct_out);
    direct_active = litenpu_rt_slot_overrides_any(&overrides);
    rc = runner_get_templates_slice(runner, &overrides, 0u,
                                    &templates, &templates_len,
                                    (runner_kg_capacity(runner) > 0u) ? &tkey : NULL);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (direct_active) {
        rc = runner_get_binding_table_cached(runner, &overrides,
                                             &run_bindings);
        if (rc != LITENPU_OK) {
            return rc;
        }
        exec_bindings = &run_bindings;
    }
    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }
    exec_flags = (runner->cfg.fallback_policy == LITENPU_FALLBACK_FORCE_CPU)
        ? (uint32_t)LITENPU_EXEC_FLAG_FORCE_CPU
        : (uint32_t)LITENPU_EXEC_FLAG_NONE;
    sync_input_to_dev =
        ((exec_flags & (uint32_t)LITENPU_EXEC_FLAG_FORCE_CPU) == 0u) &&
        (runner->plan_info.hw_layers > 0u);
    t0 = runner_now_us(runner->dev);
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));

    rc = runner_pin_inputs(runner, inputs, num_inputs, &pin_in_done);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    rc = runner_pin_outputs(runner, outputs, num_outputs, &pin_out_done);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, outputs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }
    rc = runner_copy_inputs_to_workspace(runner, inputs, prepack_bindings,
                                         num_inputs,
                                         sync_input_to_dev, direct_in,
                                         &overrides, &input_pre_synced);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    if (direct_in && sync_input_to_dev &&
        runner_direct_input_coherent_skip(runner, coherent_io)) {
        /* Caller coherent shared input BO is directly visible to the device;
         * skip the redundant executor INPUT TO_DEV boundary sync while
         * keeping non-coherent and device-local direct inputs synced. */
        input_pre_synced = true;
    }
    if (input_pre_synced) {
        exec_flags |= (uint32_t)LITENPU_EXEC_FLAG_INPUT_PRE_SYNCED;
    }
    if (runner_kg_capacity(runner) > 0u) {
        /* Cache entries own handles; detach the async mirror before the executor
         * may replace/reuse entry 0 for synchronous segments. */
        runner_kg_detach_active_mirror(runner);
        if (runner_kg_prepared_count(runner) > 0u && exec_bindings != NULL) {
            litenpu_kernel_graph_key_t sync_key;
            rc = runner_kernel_key_build(runner, templates, templates_len,
                                         runner->plan_info.first_segment_offset_bytes,
                                         runner->plan_info.first_segment_bytes,
                                         (uint32_t)exec_bindings->valid_mask,
                                         &runner->kg_cache[0], &tkey,
                                         &sync_key);
            if (rc == LITENPU_OK) {
                (void)runner_kg_prepare_active(runner, &sync_key, &tkey);
            } else {
                goto cleanup;
            }
        }
        kg_cache     = runner->kg_cache;
        kg_cache_cap = runner_kg_capacity(runner);
    }
    rc = litenpu_exec_run_sync_cached_ex(runner->rt_model,
                                         runner->ws,
                                         runner_ws_sync_mut(runner->ws),
                                         templates,
                                         templates_len,
                                         exec_bindings,
                                         runner->cfg.preferred_core,
                                         exec_flags,
                                         runner->cfg.timeout_ms,
                                         &overrides,
                                         kg_cache,
                                         kg_cache_cap,
                                         &tkey,
                                         &local_stats);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    /* Coherent IO skips only external output publish sync; workspace
     * INPUT/OUTPUT boundary syncs above/below remain required by the plan. */
    rc = runner_copy_outputs_from_workspace(runner, outputs, num_outputs,
                                            !coherent_io, direct_out,
                                            &overrides);
    if (rc != LITENPU_OK) {
        goto cleanup;
    }
    if (stats_out != NULL) {
        runner_build_stats(runner, t0, local_stats.hw_cycles,
                           local_stats.stall_cycles,
                           runner->plan_info.logical_ops,
                           runner->plan_info.padded_ops,
                           stats_out);
    }

cleanup:
    runner_unpin_outputs(runner, outputs, pin_out_done);
    runner_unpin_inputs(runner, inputs, pin_in_done);
    return rc;
}

int litenpu_runner_run_multi(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    litenpu_run_stats_t       *stats_out)
{
    return runner_run_multi_impl(runner, inputs, NULL, num_inputs,
                                 outputs, num_outputs, false, stats_out);
}

int ltr_runner_run_multi_flags_ex(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_run_stats_t                      *stats_out)
{
    bool coherent_io;
    int  rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    return runner_run_multi_impl(runner, inputs, prepack_bindings, num_inputs,
                                 outputs, num_outputs, coherent_io, stats_out);
}

int litenpu_runner_run_multi_flags(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_run_stats_t       *stats_out)
{
    return ltr_runner_run_multi_flags_ex(runner, inputs, NULL, num_inputs,
                                         outputs, num_outputs, flags,
                                         stats_out);
}

int litenpu_runner_run(
    litenpu_runner_t    *runner,
    const void          *in_data,
    size_t               in_bytes,
    void                *out_data,
    size_t               out_bytes,
    litenpu_run_stats_t *stats_out)
{
    litenpu_runner_in_t  in_desc;
    litenpu_runner_out_t out_desc;

    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->num_inputs != 1u || runner->num_outputs != 1u) {
        return LITENPU_ERR_INVALID_ARG;
    }
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (in_bytes > (size_t)UINT32_MAX || out_bytes > (size_t)UINT32_MAX) {
        return LITENPU_ERR_INVALID_ARG;
    }
#endif
    litenpu_drv_memzero(&in_desc, sizeof(in_desc));
    litenpu_drv_memzero(&out_desc, sizeof(out_desc));
    in_desc.data        = in_data;
    in_desc.byte_size   = (uint32_t)in_bytes;
    out_desc.data       = out_data;
    out_desc.byte_size  = (uint32_t)out_bytes;
    return litenpu_runner_run_multi(runner, &in_desc, 1u, &out_desc, 1u, stats_out);
}

/* Async Execution (Pure-HW Single Segment) ----------------------------------------------------- */

static int runner_prepare_async_single(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    const uint8_t *templates = NULL;
    uint32_t       templates_len = 0u;
    litenpu_template_key_cache_t tkey;
    bool           coherent_io;
    bool           direct_in = false;
    bool           direct_out = false;
    bool           direct_active = false;
    litenpu_rt_slot_overrides_t overrides;
    litenpu_binding_table_t effective_bindings;
    uint64_t       t0;
    uint32_t       i;
    int            rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL ||
        runner->active_ins == NULL || runner->active_outs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_sync_workspace_bindings(runner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    litenpu_rt_slot_overrides_init(&overrides);
    runner_plan_direct_overrides(runner, inputs, prepack_bindings,
                                 num_inputs, outputs,
                                 num_outputs, coherent_io, &overrides,
                                 &direct_in, &direct_out);
    direct_active = litenpu_rt_slot_overrides_any(&overrides);
    (void)slot_idx; /* Single production workspace slot (num_arena_slots == 1). */
    t0 = runner_now_us(runner->dev);

    for (i = 0u; i < num_inputs; ++i) {
        runner->active_ins[i] = inputs[i];
    }
    for (i = 0u; i < num_outputs; ++i) {
        runner->active_outs[i] = outputs[i];
    }
    runner->active_num_in     = num_inputs;
    runner->active_num_out    = num_outputs;
    runner->active_in_pinned  = 0u;
    runner->active_out_pinned = 0u;
    runner->active_direct_in_bo  = NULL;
    runner->active_direct_out_bo = NULL;

    rc = runner_pin_inputs(runner, inputs, num_inputs,
                           &runner->active_in_pinned);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    rc = runner_pin_outputs(runner, outputs, num_outputs,
                            &runner->active_out_pinned);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, outputs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            runner_async_unpin_active(runner);
            runner->active_num_in  = 0u;
            runner->active_num_out = 0u;
            return rc;
        }
    }
    rc = runner_copy_inputs_to_workspace(runner, inputs, prepack_bindings,
                                         num_inputs,
                                         true, direct_in, &overrides, NULL);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_in) {
        rc = runner_sync_direct_input(runner, &overrides, inputs, num_inputs,
                                      coherent_io);
        if (rc != LITENPU_OK) {
            runner_async_unpin_active(runner);
            runner->active_num_in  = 0u;
            runner->active_num_out = 0u;
            return rc;
        }
    }
    rc = runner_get_templates_slice(runner, &overrides, 0u,
                                    &templates, &templates_len,
                                    (runner_kg_capacity(runner) > 0u) ? &tkey : NULL);
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_active) {
        rc = runner_get_binding_table_cached(runner, &overrides,
                                             &effective_bindings);
    } else {
        effective_bindings = runner->bindings;
        rc = LITENPU_OK;
    }
    if (rc == LITENPU_OK) {
        litenpu_kernel_graph_key_t key;
        uint32_t                   handle_in = 0u;

        if (runner_kg_capacity(runner) > 0u) {
            rc = runner_kernel_key_build(runner, templates, templates_len,
                                         runner->plan_info.first_segment_offset_bytes,
                                         runner->plan_info.first_segment_bytes,
                                         (uint32_t)effective_bindings.valid_mask,
                                         &runner->kg_cache[0], &tkey, &key);
            if (rc == LITENPU_OK) {
                handle_in = runner_kg_prepare_active(runner, &key, &tkey);
            }
        } else {
            /* No kernel graph cache: skip key/CRC; release any uncached handle. */
            handle_in = runner_kg_prepare_active(runner, NULL, NULL);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_exec_build_hw_graph_cached(runner->rt_model,
                                                    templates,
                                                    templates_len,
                                                    &effective_bindings,
                                                    handle_in,
                                                    &runner->active_graph);
        }
    }
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner->active_num_in  = 0u;
        runner->active_num_out = 0u;
        return rc;
    }
    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }

    req_out->slot_idx        = 0u;
    req_out->core_id         = runner->effective_core;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out =
        ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u);
    req_out->out_copy_mask   = (num_outputs == 1u)
        ? (uint32_t)LITENPU_RUNNER_OUT_MASK_ONE
        : (uint32_t)LITENPU_RUNNER_OUT_MASK_ALL;
    if (num_outputs > 0u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
    }
    req_out->prepared_graph    = &runner->active_graph;
    req_out->prepared_bindings = effective_bindings;

    runner->active_direct_in_bo  = overrides.slot_bos[LITENPU_RUNNER_SLOT_INPUT];
    runner->active_direct_out_bo = overrides.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT];
    runner->async_active           = true;
    runner->async_submitted        = false;
    runner->active_sync_output_bo  = req_out->sync_direct_out;
    runner->async_completed_valid  = false;
    runner->async_completed_rc     = LITENPU_OK;
    runner->active_core_id         = runner->effective_core;
    runner->active_t0_us           = t0;
    litenpu_drv_memzero(&runner->active_fence, sizeof(runner->active_fence));
    return LITENPU_OK;
}

static void runner_abort_prepared_async_single(litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return;
    }
    if (!runner->async_active || runner->async_submitted) {
        return;
    }
    runner_async_unpin_active(runner);
    runner_async_clear_state(runner);
}

/* Kernel Batch Item Preparation / Finish / Abort ----------------------------------------------- */

static void runner_batch_item_unpin(
    litenpu_runner_t            *r,
    litenpu_runner_batch_item_t *it)
{
    if (r == NULL || it == NULL) {
        return;
    }
    if (it->out_pinned > 0u && it->outs != NULL) {
        runner_unpin_outputs(r, it->outs, it->out_pinned);
    }
    if (it->in_pinned > 0u && it->ins != NULL) {
        runner_unpin_inputs(r, it->ins, it->in_pinned);
    }
    it->out_pinned = 0u;
    it->in_pinned  = 0u;
}

uint32_t litenpu_runner_batch_capacity(const litenpu_runner_t *runner)
{
    if (runner == NULL || runner->kg_cache == NULL ||
        !runner_batch_supported_model(runner) ||
        runner_batch_state_bytes(runner) == 0u) {
        return 1u;
    }
    {
        const litenpu_runner_batch_state_t *bs =
            runner_batch_state_get((litenpu_runner_t *)(uintptr_t)runner);
        if (bs != NULL && bs->slices_ready != 0u &&
            bs->slices_achieved > 0u) {
            if (runner_batch_slices_signature_valid(runner, bs)) {
                return bs->slices_achieved;
            }
            return (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
        }
    }
    return (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS;
}

int ltr_runner_prepare_batch_item_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    const uint8_t                *templates = NULL;
    uint32_t                      templates_len = 0u;
    litenpu_template_key_cache_t  tkey;
    bool                          coherent_io;
    bool                          direct_in = false;
    bool                          direct_out = false;
    litenpu_rt_slot_overrides_t   direct_ov;
    litenpu_rt_slot_overrides_t   merged;
    litenpu_runner_batch_state_t *bs;
    litenpu_runner_batch_item_t  *it;
    uint64_t                      t0;
    uint32_t                      i;
    uint32_t                      kg_entry_idx = 0u;
    uint8_t                       kg_entry_new = 0u;
    bool                          kg_entry_reserved = false;
    int                           rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    if (slot_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bs = runner_batch_state_get(runner);
    if (bs == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->async_active && bs->batch_active == 0u) {
        return LITENPU_ERR_BUSY;
    }
    it = &bs->items[slot_idx];
    if (it->active != 0u) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_sync_workspace_bindings(runner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_batch_state_desc_init(runner, bs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_drv_memzero(it, sizeof(*it));
    runner_batch_item_desc_ptrs(bs, slot_idx, it);

    {
        uint32_t want_slices = slot_idx + 1u;
        if (runner->batch_requested_slices > want_slices) {
            want_slices = runner->batch_requested_slices;
        }
        runner->batch_requested_slices = 0u;
        rc = runner_batch_build_slice_views(runner, bs, want_slices);
    }
    if (rc != LITENPU_OK) {
        litenpu_drv_memzero(it, sizeof(*it));
        return rc;
    }
    if (bs->slices_achieved == 0u || slot_idx >= bs->slices_achieved) {
        litenpu_drv_memzero(it, sizeof(*it));
        return LITENPU_ERR_NO_MEM;
    }

    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    litenpu_drv_memzero(&direct_ov, sizeof(direct_ov));
    litenpu_drv_memzero(&merged, sizeof(merged));
    runner_plan_direct_overrides(runner, inputs, prepack_bindings,
                                 num_inputs, outputs,
                                 num_outputs, coherent_io, &direct_ov,
                                 &direct_in, &direct_out);
    t0 = runner_now_us(runner->dev);

    for (i = 0u; i < num_inputs; ++i) {
        it->ins[i] = inputs[i];
    }
    for (i = 0u; i < num_outputs; ++i) {
        it->outs[i] = outputs[i];
    }
    it->num_in  = num_inputs;
    it->num_out = num_outputs;

    rc = runner_pin_inputs(runner, it->ins, num_inputs, &it->in_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    rc = runner_pin_outputs(runner, it->outs, num_outputs, &it->out_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, outputs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }

    merged = direct_ov;
    for (i = 0u; i < runner->rt_model->slot_count; ++i) {
        if (bs->slice_bos[slot_idx][i].in_use != 0u &&
            merged.slot_bos[i] == NULL) {
            merged.slot_bos[i]     = &bs->slice_bos[slot_idx][i];
            merged.slot_offsets[i] = 0ULL;
            if (i < 32u) {
                merged.no_pin_mask |= (1u << i);
            }
        }
    }
    it->overrides      = merged;
    it->direct_in_bo   = direct_in ? direct_ov.slot_bos[LITENPU_RUNNER_SLOT_INPUT] : NULL;
    it->direct_out_bo  = direct_out ? direct_ov.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] : NULL;

    rc = runner_copy_inputs_to_workspace(runner, inputs, prepack_bindings,
                                         num_inputs,
                                         true, direct_in, &it->overrides, NULL);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_in) {
        rc = runner_sync_direct_input(runner, &it->overrides, inputs,
                                      num_inputs, coherent_io);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }
    rc = runner_get_templates_slice(runner, &it->overrides, slot_idx,
                                    &templates, &templates_len,
                                    (runner_kg_capacity(runner) > 0u) ? &tkey : NULL);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    rc = runner_get_binding_table_cached(runner, &it->overrides,
                                         &it->bindings);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    {
        uint32_t handle_in = 0u;

        if (runner_kg_capacity(runner) > 0u) {
            rc = runner_kg_prepare_prepared(runner, templates, templates_len,
                                            (uint32_t)it->bindings.valid_mask,
                                            &tkey, &handle_in,
                                            &kg_entry_idx, &kg_entry_new);
            if (rc != LITENPU_OK) {
                goto fail;
            }
            kg_entry_reserved = true;
        } else {
            handle_in = runner_kg_prepare_active(runner, NULL, NULL);
        }
        rc = litenpu_exec_build_hw_graph_cached(runner->rt_model,
                                                templates, templates_len,
                                                &it->bindings,
                                                handle_in,
                                                &it->graph);
        if (rc != LITENPU_OK) {
            goto fail;
        }
        if (runner_kg_capacity(runner) > 0u &&
            runner_has_kernel_ops(runner->dev)) {
            rc = runner_kg_ensure_prepared_graph(runner, &it->graph,
                                                 kg_entry_idx);
            if (rc != LITENPU_OK) {
                kg_entry_reserved = false;
                goto fail;
            }
            it->kg_entry_idx   = kg_entry_idx;
            it->kg_entry_new   = kg_entry_new;
        }
    }

    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }

    it->t0_us           = t0;
    it->sync_direct_out = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u);
    it->active          = 1u;
    bs->batch_active    = 1u;
    bs->active_count   += 1u;
    runner->async_active      = true;
    runner->async_submitted   = false;
    runner->async_completed_valid = false;
    runner->async_completed_rc    = LITENPU_OK;

    req_out->slot_idx        = slot_idx;
    req_out->core_id         = runner->effective_core;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out = it->sync_direct_out;
    req_out->out_copy_mask   = (num_outputs == 1u)
        ? (uint32_t)LITENPU_RUNNER_OUT_MASK_ONE
        : (uint32_t)LITENPU_RUNNER_OUT_MASK_ALL;
    if (num_outputs > 0u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
    }
    req_out->prepared_graph    = &it->graph;
    req_out->prepared_bindings = it->bindings;
    litenpu_drv_memzero(&req_out->fence, sizeof(req_out->fence));
    return LITENPU_OK;

fail:
    if (kg_entry_reserved && kg_entry_new != 0u) {
        litenpu_kernel_graph_entry_t *ke =
            runner_kg_prepared_entry_at(runner, kg_entry_idx);
        if (ke != NULL && ke->handle == 0u) {
            runner_kg_clear_prepared_entry(runner, kg_entry_idx);
        }
    }
    runner_batch_item_unpin(runner, it);
    litenpu_drv_memzero(it, sizeof(*it));
    if (bs->batch_active == 0u) {
        runner->async_active = false;
    }
    return rc;
}

int litenpu_runner_prepare_batch_item(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    return ltr_runner_prepare_batch_item_ex(runner, slot_idx, inputs, NULL,
                                            num_inputs, outputs, num_outputs,
                                            flags, req_out);
}

int litenpu_runner_finish_batch_item(
    litenpu_runner_t    *runner,
    uint32_t             slot_idx,
    uint64_t             hw_cyc,
    uint64_t             stl_cyc,
    litenpu_run_stats_t *stats_out)
{
    litenpu_runner_batch_state_t *bs;
    litenpu_runner_batch_item_t  *it;
    litenpu_run_stats_t           local_stats;
    int                           rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (slot_idx >= (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bs = runner_batch_state_get(runner);
    if (bs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    it = &bs->items[slot_idx];
    if (it->active == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    rc = litenpu_exec_sync_workspace_ex(
        runner->rt_model, runner->ws,
        runner_ws_sync_mut(runner->ws),
        LITENPU_SYNC_FROM_DEV, &it->overrides);
    if (rc == LITENPU_OK) {
        rc = runner_copy_outputs_from_workspace(runner, it->outs, it->num_out,
                                                it->sync_direct_out,
                                                it->direct_out_bo != NULL,
                                                &it->overrides);
    }
    if (rc == LITENPU_OK) {
        litenpu_drv_memzero(&local_stats, sizeof(local_stats));
        runner_build_stats(runner, it->t0_us, hw_cyc, stl_cyc,
                           runner->plan_info.logical_ops,
                           runner->plan_info.padded_ops,
                           &local_stats);
        if (stats_out != NULL) {
            *stats_out = local_stats;
        }
    }
    runner_batch_item_unpin(runner, it);
    litenpu_drv_memzero(it, sizeof(*it));
    if (bs->active_count > 0u) {
        bs->active_count -= 1u;
    }
    if (bs->active_count == 0u) {
        bs->batch_active = 0u;
        runner->async_active    = false;
        runner->async_submitted = false;
    }
    return rc;
}

void litenpu_runner_abort_batch_all(litenpu_runner_t *runner)
{
    litenpu_runner_batch_state_t *bs;
    uint32_t                      i;

    if (runner == NULL) {
        return;
    }
    bs = runner_batch_state_get(runner);
    if (bs == NULL || bs->batch_active == 0u) {
        return;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_BATCH_MAX_ITEMS; ++i) {
        litenpu_runner_batch_item_t *it = &bs->items[i];
        if (it->active != 0u) {
            runner_batch_item_unpin(runner, it);
            litenpu_drv_memzero(it, sizeof(*it));
        }
    }
    bs->active_count  = 0u;
    bs->batch_active  = 0u;
    runner->batch_requested_slices = 0u;
    runner->async_active        = false;
    runner->async_submitted     = false;
    runner->active_num_in       = 0u;
    runner->active_num_out      = 0u;
    runner->active_in_pinned    = 0u;
    runner->active_out_pinned   = 0u;
    runner->active_direct_in_bo = NULL;
    runner->active_direct_out_bo = NULL;
    runner->active_sync_output_bo = false;
}

static int runner_submit_async_single(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    litenpu_submit_opts_t opts;
    litenpu_fence_t       fence;
    int                   rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_prepare_async_single(runner, slot_idx, inputs,
                                     prepack_bindings, num_inputs,
                                     outputs, num_outputs, flags, req_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = runner->effective_core;
    opts.flags          = (uint32_t)LITENPU_SUBMIT_FLAG_KEEP_BASES;
    litenpu_drv_memzero(&fence, sizeof(fence));
    rc = litenpu_submit_graph(runner->dev, &runner->active_graph,
                              &req_out->prepared_bindings, &opts, &fence);
    if (runner_kg_capacity(runner) > 0u) {
        if ((rc == LITENPU_ERR_NOT_FOUND || rc == LITENPU_ERR_INVALID_ARG) &&
            runner->active_graph.kernel_graph_handle == 0u) {
            /* Scheduler already destroyed the stale handle; clear cache only. */
            runner->kg_cache[0].handle = 0u;
        } else if (runner->active_graph.kernel_graph_handle != 0u) {
            litenpu_runner_kernel_graph_commit_active(runner);
        }
    } else if (rc != LITENPU_OK &&
               runner->active_graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &runner->active_graph);
    }
    if (rc != LITENPU_OK) {
        runner_async_unpin_active(runner);
        runner_async_clear_state(runner);
        req_out->active = false;
        return rc;
    }
    runner->active_fence     = fence;
    runner->async_submitted  = true;
    runner->active_core_id   = fence.core_id;
    req_out->fence           = fence;
    req_out->core_id         = fence.core_id;
    req_out->active          = true;
    return LITENPU_OK;
}

static int runner_poll_async_single(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    int rc;

    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner->async_active) {
        if (runner->async_completed_valid &&
            runner->async_completed_fence.job_id == req->fence.job_id) {
            if (runner->async_completed_rc != LITENPU_OK) {
                return runner->async_completed_rc;
            }
            return LITENPU_POLL_DONE;
        }
        if (!req->active) {
            return LITENPU_POLL_DONE;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!runner->async_submitted) {
        return LITENPU_POLL_PENDING;
    }
    rc = litenpu_poll(runner->dev, runner->active_fence);
    if (rc == LITENPU_POLL_PENDING) {
        return LITENPU_POLL_PENDING;
    }
    if (rc < 0) {
        runner_async_record_terminal(runner, rc);
        req->active = false;
        return rc;
    }
    {
        uint64_t hw_cyc = 0ULL;
        uint64_t stl_cyc = 0ULL;
        if (runner->dev != NULL && runner->dev->ops != NULL &&
            runner->dev->ops->reg_read32 != NULL) {
            hw_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, runner->active_core_id,
                LITENPU_REG_PERF_CYCLES);
            stl_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, runner->active_core_id,
                LITENPU_REG_PERF_STALL_CYCLES);
        }
        rc = runner_async_complete(runner, hw_cyc, stl_cyc, NULL);
        req->active = false;
        return (rc == LITENPU_OK) ? LITENPU_POLL_DONE : rc;
    }
}

static int runner_finish_async_single(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    int rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner->async_active) {
        if (runner->async_completed_valid &&
            runner->async_completed_fence.job_id == req->fence.job_id) {
            if (runner->async_completed_rc != LITENPU_OK) {
                return runner->async_completed_rc;
            }
            if (stats_out != NULL) {
                *stats_out = runner->async_completed_stats;
            }
            runner->async_completed_valid = false;
            return LITENPU_OK;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!req->active) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = runner_async_complete(runner, hw_cyc, stl_cyc, stats_out);
    req->active = false;
    return rc;
}

static int runner_wait_async_single(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    uint64_t hw_cyc = 0ULL;
    uint64_t stl_cyc = 0ULL;
    uint32_t timeout_ms;
    int      rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!runner->async_active) {
        if (runner->async_completed_valid &&
            runner->async_completed_fence.job_id == req->fence.job_id) {
            if (runner->async_completed_rc != LITENPU_OK) {
                return runner->async_completed_rc;
            }
            if (stats_out != NULL) {
                *stats_out = runner->async_completed_stats;
            }
            runner->async_completed_valid = false;
            return LITENPU_OK;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!req->active || !runner->async_submitted) {
        return LITENPU_ERR_INVALID_ARG;
    }
    timeout_ms = (runner->cfg.timeout_ms != 0u)
        ? runner->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    rc = litenpu_wait_with_stats(runner->dev, runner->active_fence,
                                 timeout_ms, &hw_cyc, &stl_cyc);
    if (rc == LITENPU_ERR_HAL_TIMEOUT) {
        /* Timeout keeps active request and BO pins; retry wait/poll remains valid. */
        return rc;
    }
    if (rc != LITENPU_OK) {
        runner_async_record_terminal(runner, rc);
        req->active = false;
        return rc;
    }
    rc = runner_async_complete(runner, hw_cyc, stl_cyc, stats_out);
    req->active = false;
    return rc;
}

/* Multi-Slot Async State Helpers (non-kernel / baremetal path) -------------------------------- */

static void runner_async_slot_unpin(litenpu_runner_t          *r,
                                    runner_async_slot_state_t *st)
{
    if (r == NULL || st == NULL) {
        return;
    }
    if (st->out_pinned > 0u && st->outs != NULL) {
        runner_unpin_outputs(r, st->outs, st->out_pinned);
    }
    if (st->in_pinned > 0u && st->ins != NULL) {
        runner_unpin_inputs(r, st->ins, st->in_pinned);
    }
    st->out_pinned = 0u;
    st->in_pinned  = 0u;
}

static void runner_async_slot_clear_active(litenpu_runner_t          *r,
                                           runner_async_slot_state_t *st)
{
    if (st == NULL) {
        return;
    }
    runner_async_slot_unpin(r, st);
    st->active           = 0u;
    st->submitted        = 0u;
    st->kg_entry_new     = 0u;
    st->kg_entry_idx     = 0u;
    st->num_in           = 0u;
    st->num_out          = 0u;
    st->direct_in_bo     = NULL;
    st->direct_out_bo    = NULL;
    st->sync_direct_out  = 0u;
    st->core_id          = 0u;
    st->t0_us            = 0ULL;
    litenpu_drv_memzero(&st->fence, sizeof(st->fence));
    litenpu_drv_memzero(&st->overrides, sizeof(st->overrides));
    litenpu_drv_memzero(&st->bindings, sizeof(st->bindings));
    litenpu_drv_memzero(&st->graph, sizeof(st->graph));
    if (r != NULL) {
        runner_refresh_async_active(r);
    }
}

static void runner_async_record_terminal_multi(
    litenpu_runner_t          *r,
    runner_async_slot_state_t *st,
    int32_t                    rc)
{
    litenpu_fence_t fence;

    if (st == NULL) {
        return;
    }
    fence                  = st->fence;
    st->completed_valid    = 1u;
    st->completed_fence    = fence;
    st->completed_rc       = rc;
    litenpu_drv_memzero(&st->completed_stats, sizeof(st->completed_stats));
    runner_async_slot_clear_active(r, st);
}

static int runner_async_sync_direct_input(
    litenpu_runner_t                  *r,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_runner_in_t         *ins,
    uint32_t                           num_in,
    bool                               coherent_io)
{
    return runner_sync_direct_input(r, overrides, ins, num_in, coherent_io);
}

static int runner_async_complete_multi(
    litenpu_runner_t          *r,
    runner_async_slot_state_t *st,
    uint64_t                   hw_cyc,
    uint64_t                   stl_cyc,
    litenpu_run_stats_t       *stats_out)
{
    litenpu_fence_t     fence;
    litenpu_run_stats_t local_stats;
    int                 rc;

    if (r == NULL || st == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fence = st->fence;
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));
    /* Coherent IO skips only the external output publish sync via
     * `skip_sync_mask`; internal workspace boundary syncs remain required. */
    rc = litenpu_exec_sync_workspace_ex(
        r->rt_model, r->ws, runner_ws_sync_mut(r->ws),
        LITENPU_SYNC_FROM_DEV, &st->overrides);
    if (rc == LITENPU_OK) {
        rc = runner_copy_outputs_from_workspace(r, st->outs, st->num_out,
                                                st->sync_direct_out != 0u,
                                                st->direct_out_bo != NULL,
                                                &st->overrides);
    }
    if (rc != LITENPU_OK) {
        runner_async_record_terminal_multi(r, st, rc);
        return rc;
    }
    runner_build_stats(r, st->t0_us, hw_cyc, stl_cyc,
                       r->plan_info.logical_ops, r->plan_info.padded_ops,
                       &local_stats);
    st->completed_valid = 1u;
    st->completed_fence = fence;
    st->completed_stats = local_stats;
    st->completed_rc    = LITENPU_OK;
    if (stats_out != NULL) {
        *stats_out = local_stats;
    }
    runner_async_slot_clear_active(r, st);
    return LITENPU_OK;
}

static runner_async_slot_state_t *runner_async_find_slot(
    litenpu_runner_t             *r,
    const litenpu_runner_async_t *req)
{
    runner_async_hdr_t       *hdr;
    runner_async_slot_state_t *st;
    uint32_t                  i;

    if (r == NULL || req == NULL) {
        return NULL;
    }
    hdr = runner_async_state_get(r);
    if (hdr == NULL) {
        return NULL;
    }
    st = runner_async_slot_at(hdr, req->slot_idx);
    if (st != NULL) {
        if (st->active != 0u) {
            if (st->submitted != 0u) {
                if (st->fence.job_id != 0ULL &&
                    (req->fence.job_id == 0ULL ||
                     req->fence.job_id == st->fence.job_id)) {
                    return st;
                }
            } else if (req->fence.job_id == 0ULL) {
                return st;
            }
        } else if (st->completed_valid != 0u && req->fence.job_id != 0ULL &&
                   st->completed_fence.job_id == req->fence.job_id) {
            return st;
        }
    }
    if (req->fence.job_id == 0ULL) {
        return NULL;
    }
    for (i = 0u; i < hdr->slot_cap; ++i) {
        st = runner_async_slot_at(hdr, i);
        if (st == NULL) {
            continue;
        }
        if (st->active != 0u && st->submitted != 0u &&
            st->fence.job_id == req->fence.job_id) {
            return st;
        }
        if (st->active == 0u && st->completed_valid != 0u &&
            st->completed_fence.job_id == req->fence.job_id) {
            return st;
        }
    }
    return NULL;
}

static int runner_prepare_async_multi(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    runner_async_hdr_t       *hdr;
    runner_async_slot_state_t *st;
    litenpu_rt_slot_overrides_t merged;
    litenpu_template_key_cache_t tkey;
    const uint8_t            *templates = NULL;
    uint32_t                  templates_len = 0u;
    bool                      coherent_io;
    bool                      direct_in = false;
    bool                      direct_out = false;
    uint64_t                  t0;
    uint32_t                  i;
    uint32_t                  kg_entry_idx = 0u;
    uint8_t                   kg_entry_new = 0u;
    bool                      kg_entry_reserved = false;
    int                       rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    litenpu_drv_memzero(&tkey, sizeof(tkey));
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (runner->rt_model == NULL || runner->ws == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    hdr = runner_async_state_get(runner);
    if (hdr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (slot_idx >= hdr->slot_cap) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (slot_idx >= runner->async_arena_slots) {
        uint32_t achieved = runner->async_arena_slots;
        int erc = runner_async_ensure_slices(runner, slot_idx + 1u, &achieved);
        if (erc != LITENPU_OK) {
            return erc;
        }
        if (achieved <= slot_idx) {
            return LITENPU_ERR_BUSY;
        }
    }
    if (slot_idx > 0u) {
        rc = runner_async_refresh_slices(runner, hdr);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    st = runner_async_slot_at(hdr, slot_idx);
    if (st == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active != 0u) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_io(runner, inputs, prepack_bindings, num_inputs,
                            outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = runner_sync_workspace_bindings(runner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    st->completed_valid = 0u;
    st->completed_rc    = LITENPU_OK;
    litenpu_drv_memzero(&st->completed_fence, sizeof(st->completed_fence));
    litenpu_drv_memzero(&st->completed_stats, sizeof(st->completed_stats));
    for (i = 0u; i < num_inputs; ++i) {
        st->ins[i] = inputs[i];
    }
    for (i = 0u; i < num_outputs; ++i) {
        st->outs[i] = outputs[i];
    }
    st->num_in        = num_inputs;
    st->num_out       = num_outputs;
    st->in_pinned     = 0u;
    st->out_pinned    = 0u;
    st->direct_in_bo  = NULL;
    st->direct_out_bo = NULL;

    coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    litenpu_rt_slot_overrides_init(&merged);
    runner_plan_direct_overrides(runner, st->ins, prepack_bindings,
                                 num_inputs, st->outs, num_outputs, coherent_io,
                                 &merged, &direct_in, &direct_out);
    if (slot_idx > 0u) {
        for (i = 0u; i < runner->rt_model->slot_count; ++i) {
            litenpu_bo_t *sv;
            if (merged.slot_bos[i] != NULL) {
                continue;
            }
            sv = runner_async_slice_at(hdr, slot_idx, i);
            if (sv != NULL && sv->in_use != 0u) {
                merged.slot_bos[i]     = sv;
                merged.slot_offsets[i] = 0ULL;
                if (i < 32u) {
                    merged.no_pin_mask |= (1u << i);
                }
            }
        }
    }
    st->overrides     = merged;
    st->direct_in_bo  = direct_in ? merged.slot_bos[LITENPU_RUNNER_SLOT_INPUT] : NULL;
    st->direct_out_bo = direct_out ? merged.slot_bos[LITENPU_RUNNER_SLOT_OUTPUT] : NULL;
    t0 = runner_now_us(runner->dev);
    st->t0_us = t0;

    rc = runner_pin_inputs(runner, st->ins, num_inputs, &st->in_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    rc = runner_pin_outputs(runner, st->outs, num_outputs, &st->out_pinned);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_out) {
        rc = runner_prime_direct_output_bo(runner, st->outs[0].bo_opt,
                                           runner->outputs[0].byte_size);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }
    rc = runner_copy_inputs_to_workspace(runner, st->ins, prepack_bindings,
                                         num_inputs, true, direct_in,
                                         &merged, NULL);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (direct_in) {
        rc = runner_async_sync_direct_input(runner, &merged, st->ins,
                                            num_inputs, coherent_io);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    }
    rc = runner_get_templates_slice(runner, &merged, slot_idx,
                                    &templates, &templates_len,
                                    (runner_kg_capacity(runner) > 0u) ? &tkey : NULL);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    if (litenpu_rt_slot_overrides_any(&merged)) {
        rc = runner_get_binding_table_cached(runner, &merged, &st->bindings);
        if (rc != LITENPU_OK) {
            goto fail;
        }
    } else {
        st->bindings = runner->bindings;
    }
    {
        uint32_t handle_in = 0u;

        if (runner_kg_capacity(runner) > 0u) {
            rc = runner_kg_prepare_prepared(runner, templates, templates_len,
                                            (uint32_t)st->bindings.valid_mask,
                                            &tkey, &handle_in,
                                            &kg_entry_idx, &kg_entry_new);
            if (rc != LITENPU_OK) {
                goto fail;
            }
            kg_entry_reserved = true;
        } else {
            handle_in = runner_kg_prepare_active(runner, NULL, NULL);
        }
        rc = litenpu_exec_build_hw_graph_cached(runner->rt_model,
                                                templates, templates_len,
                                                &st->bindings, handle_in,
                                                &st->graph);
        if (rc != LITENPU_OK) {
            goto fail;
        }
        if (runner_kg_capacity(runner) > 0u &&
            runner_has_kernel_ops(runner->dev)) {
            rc = runner_kg_ensure_prepared_graph(runner, &st->graph,
                                                 kg_entry_idx);
            if (rc != LITENPU_OK) {
                kg_entry_reserved = false;
                goto fail;
            }
            st->kg_entry_idx   = kg_entry_idx;
            st->kg_entry_new   = kg_entry_new;
        }
    }
    if (direct_in) {
        runner->io_stats.direct_input_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_input_binding_count, 1ULL);
    }
    if (direct_out) {
        runner->io_stats.direct_output_binding_count =
            runner_add_sat_u64(runner->io_stats.direct_output_binding_count, 1ULL);
    }
    st->sync_direct_out = (coherent_io ? 0u : 1u);
    st->submitted       = 0u;
    litenpu_drv_memzero(&st->fence, sizeof(st->fence));
    st->core_id         = runner->effective_core;
    litenpu_drv_memzero(&st->completed_fence, sizeof(st->completed_fence));
    st->completed_valid = 0u;
    st->completed_rc    = LITENPU_OK;
    st->active          = 1u;
    req_out->slot_idx        = slot_idx;
    req_out->core_id         = runner->effective_core;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out = (st->sync_direct_out != 0u);
    req_out->out_copy_mask   = (num_outputs == 1u)
        ? (uint32_t)LITENPU_RUNNER_OUT_MASK_ONE
        : (uint32_t)LITENPU_RUNNER_OUT_MASK_ALL;
    if (num_outputs > 0u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
    }
    req_out->prepared_graph    = &st->graph;
    req_out->prepared_bindings = st->bindings;
    litenpu_drv_memzero(&req_out->fence, sizeof(req_out->fence));
    runner_refresh_async_active(runner);
    return LITENPU_OK;

fail:
    if (kg_entry_reserved && kg_entry_new != 0u) {
        litenpu_kernel_graph_entry_t *ke =
            runner_kg_prepared_entry_at(runner, kg_entry_idx);
        if (ke != NULL && ke->handle == 0u) {
            runner_kg_clear_prepared_entry(runner, kg_entry_idx);
        }
    }
    runner_async_slot_clear_active(runner, st);
    return rc;
}

static int runner_submit_async_multi(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    runner_async_hdr_t       *hdr;
    runner_async_slot_state_t *st;
    litenpu_submit_opts_t     opts;
    litenpu_fence_t           fence;
    uint32_t                  h_before;
    bool                      kernel_mode;
    int                       rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    hdr = runner_async_state_get(runner);
    if (hdr == NULL) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    rc = runner_prepare_async_multi(runner, slot_idx, inputs,
                                    prepack_bindings, num_inputs,
                                    outputs, num_outputs, flags, req_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    st = runner_async_slot_at(hdr, req_out->slot_idx);
    if (st == NULL || st->active == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    kernel_mode = (runner_kg_capacity(runner) > 0u &&
                   runner_has_kernel_ops(runner->dev));
    h_before = st->graph.kernel_graph_handle;
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = runner->effective_core;
    opts.flags          = (uint32_t)LITENPU_SUBMIT_FLAG_KEEP_BASES;
    litenpu_drv_memzero(&fence, sizeof(fence));
    rc = litenpu_submit_graph(runner->dev, &st->graph, &st->bindings,
                              &opts, &fence);
    if (kernel_mode) {
        if (rc == LITENPU_OK) {
            if (st->graph.kernel_graph_handle != 0u) {
                litenpu_runner_kernel_graph_commit_prepared(runner,
                                                            &st->graph);
            }
        } else if (rc == LITENPU_ERR_NOT_FOUND ||
                   rc == LITENPU_ERR_INVALID_ARG) {
            if (st->graph.kernel_graph_handle == 0u) {
                /* Scheduler already destroyed/cleared the stale graph handle;
                 * clear cache ownership without issuing a second graph_destroy. */
                runner_kg_drop_prepared_handle_no_destroy(runner, h_before);
            } else {
                /* Validation failed before scheduler touched the handle: release
                 * only a newly created unreferenced handle; cached/shared owns it. */
                runner_kg_release_new_entry_on_submit_fail(
                    runner, &st->graph, st->kg_entry_idx, st->kg_entry_new);
            }
        } else {
            /* Non-stale failure: release a freshly created, unreferenced handle;
             * a shared/cached handle retains cache ownership. */
            runner_kg_release_new_entry_on_submit_fail(
                runner, &st->graph, st->kg_entry_idx, st->kg_entry_new);
        }
    } else if (rc != LITENPU_OK &&
               st->graph.kernel_graph_handle != 0u) {
        (void)litenpu_sched_kernel_graph_release(runner->dev,
                                                 &st->graph);
    }
    if (rc != LITENPU_OK) {
        runner_async_slot_clear_active(runner, st);
        req_out->active = false;
        return rc;
    }
    st->fence       = fence;
    st->submitted   = 1u;
    st->core_id     = fence.core_id;
    req_out->fence  = fence;
    req_out->core_id = fence.core_id;
    req_out->active = true;
    runner_refresh_async_active(runner);
    return LITENPU_OK;
}

static int runner_poll_async_multi(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    runner_async_slot_state_t *st;
    int                        rc;

    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = runner_async_find_slot(runner, req);
    if (st == NULL) {
        if (!req->active) {
            return LITENPU_POLL_DONE;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active == 0u) {
        if (st->completed_valid != 0u) {
            if (st->completed_rc != LITENPU_OK) {
                return st->completed_rc;
            }
            return LITENPU_POLL_DONE;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->submitted == 0u) {
        return LITENPU_POLL_PENDING;
    }
    rc = litenpu_poll(runner->dev, st->fence);
    if (rc == LITENPU_POLL_PENDING) {
        return LITENPU_POLL_PENDING;
    }
    if (rc < 0) {
        runner_async_record_terminal_multi(runner, st, rc);
        req->active = false;
        return rc;
    }
    {
        uint64_t hw_cyc = 0ULL;
        uint64_t stl_cyc = 0ULL;
        if (runner->dev != NULL && runner->dev->ops != NULL &&
            runner->dev->ops->reg_read32 != NULL) {
            hw_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, st->core_id, LITENPU_REG_PERF_CYCLES);
            stl_cyc = (uint64_t)runner->dev->ops->reg_read32(
                runner->dev->bctx, st->core_id, LITENPU_REG_PERF_STALL_CYCLES);
        }
        rc = runner_async_complete_multi(runner, st, hw_cyc, stl_cyc, NULL);
        req->active = false;
        return (rc == LITENPU_OK) ? LITENPU_POLL_DONE : rc;
    }
}

static int runner_finish_async_multi(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    runner_async_slot_state_t *st;
    int                        rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = runner_async_find_slot(runner, req);
    if (st == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active != 0u) {
        if (!req->active) {
            return LITENPU_ERR_INVALID_ARG;
        }
        rc = runner_async_complete_multi(runner, st, hw_cyc, stl_cyc, stats_out);
        req->active = false;
        return rc;
    }
    if (st->completed_valid != 0u) {
        rc = st->completed_rc;
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (stats_out != NULL) {
            *stats_out = st->completed_stats;
        }
        st->completed_valid = 0u;
        return LITENPU_OK;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static int runner_wait_async_multi(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    runner_async_slot_state_t *st;
    uint64_t                   hw_cyc = 0ULL;
    uint64_t                   stl_cyc = 0ULL;
    uint32_t                   timeout_ms;
    int                        rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    st = runner_async_find_slot(runner, req);
    if (st == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st->active == 0u) {
        if (st->completed_valid != 0u) {
            rc = st->completed_rc;
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (stats_out != NULL) {
                *stats_out = st->completed_stats;
            }
            st->completed_valid = 0u;
            return LITENPU_OK;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!req->active || st->submitted == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    timeout_ms = (runner->cfg.timeout_ms != 0u)
        ? runner->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    rc = litenpu_wait_with_stats(runner->dev, st->fence, timeout_ms,
                                 &hw_cyc, &stl_cyc);
    if (rc == LITENPU_ERR_HAL_TIMEOUT) {
        return rc;
    }
    if (rc != LITENPU_OK) {
        runner_async_record_terminal_multi(runner, st, rc);
        req->active = false;
        return rc;
    }
    rc = runner_async_complete_multi(runner, st, hw_cyc, stl_cyc, stats_out);
    req->active = false;
    return rc;
}

static void runner_abort_prepared_async_multi(litenpu_runner_t *runner)
{
    runner_async_hdr_t *hdr;
    uint32_t            i;

    if (runner == NULL) {
        return;
    }
    hdr = runner_async_state_get(runner);
    if (hdr == NULL) {
        return;
    }
    for (i = 0u; i < hdr->slot_cap; ++i) {
        runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
        if (st != NULL && st->active != 0u && st->submitted == 0u) {
            runner_async_slot_clear_active(runner, st);
        }
    }
}

static void runner_async_destroy_wait_multi(litenpu_runner_t *r)
{
    runner_async_hdr_t *hdr;
    uint32_t            slice_ms;

    if (r == NULL) {
        return;
    }
    hdr = runner_async_state_get(r);
    if (hdr == NULL) {
        return;
    }
    slice_ms = (r->cfg.timeout_ms != 0u &&
                r->cfg.timeout_ms < (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS)
        ? r->cfg.timeout_ms
        : (uint32_t)LITENPU_RUNNER_DESTROY_WAIT_SLICE_MS;
    for (;;) {
        uint32_t i;
        bool     found = false;
        for (i = 0u; i < hdr->slot_cap; ++i) {
            runner_async_slot_state_t *st = runner_async_slot_at(hdr, i);
            litenpu_fence_t            fence;
            bool                       finished = false;
            if (st == NULL || st->active == 0u) {
                continue;
            }
            found = true;
            if (st->submitted == 0u || r->dev == NULL ||
                st->fence.job_id == 0ULL) {
                runner_async_slot_clear_active(r, st);
                break;
            }
            fence = st->fence;
            if (litenpu_sched_cancel(r->dev, fence) == LITENPU_OK) {
                int prc = litenpu_poll(r->dev, fence);
                if (prc == LITENPU_POLL_DONE) {
                    (void)runner_async_complete_multi(r, st, 0ULL, 0ULL, NULL);
                    finished = true;
                } else if (prc != LITENPU_POLL_PENDING && prc < 0) {
                    runner_async_record_terminal_multi(r, st, prc);
                    finished = true;
                }
            }
            if (!finished) {
                for (;;) {
                    uint64_t hw_cyc = 0ULL;
                    uint64_t stl_cyc = 0ULL;
                    int      wrc;
                    int      prc;
                    wrc = litenpu_wait_with_stats(r->dev, fence, slice_ms,
                                                  &hw_cyc, &stl_cyc);
                    if (wrc == LITENPU_OK) {
                        (void)runner_async_complete_multi(r, st, hw_cyc,
                                                          stl_cyc, NULL);
                        break;
                    }
                    prc = litenpu_poll(r->dev, fence);
                    if (prc == LITENPU_POLL_PENDING) {
                        continue;
                    }
                    if (prc == LITENPU_POLL_DONE) {
                        (void)runner_async_complete_multi(r, st, 0ULL, 0ULL,
                                                          NULL);
                        break;
                    }
                    runner_async_record_terminal_multi(r, st, prc);
                    break;
                }
            }
            break;
        }
        if (!found) {
            break;
        }
        runner_refresh_async_active(r);
    }
    runner_refresh_async_active(r);
}

/* Public Async Wrappers (kernel/single fallback vs non-kernel multi-slot) ---------------------- */

int ltr_runner_prepare_async_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_prepare_async_multi(runner, slot_idx, inputs,
                                          prepack_bindings, num_inputs,
                                          outputs, num_outputs, flags, req_out);
    }
    return runner_prepare_async_single(runner, slot_idx, inputs,
                                       prepack_bindings, num_inputs,
                                       outputs, num_outputs, flags, req_out);
}

int litenpu_runner_prepare_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    return ltr_runner_prepare_async_ex(runner, slot_idx, inputs, NULL,
                                       num_inputs, outputs, num_outputs,
                                       flags, req_out);
}

void litenpu_runner_abort_prepared_async(litenpu_runner_t *runner)
{
    if (runner_has_multi_async(runner)) {
        runner_abort_prepared_async_multi(runner);
        return;
    }
    runner_abort_prepared_async_single(runner);
}

int ltr_runner_submit_async_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_submit_async_multi(runner, slot_idx, inputs,
                                         prepack_bindings, num_inputs,
                                         outputs, num_outputs, flags, req_out);
    }
    return runner_submit_async_single(runner, slot_idx, inputs,
                                      prepack_bindings, num_inputs,
                                      outputs, num_outputs, flags, req_out);
}

int litenpu_runner_submit_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    return ltr_runner_submit_async_ex(runner, slot_idx, inputs, NULL,
                                      num_inputs, outputs, num_outputs,
                                      flags, req_out);
}

int litenpu_runner_poll_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    if (runner_has_multi_async(runner)) {
        return runner_poll_async_multi(runner, req);
    }
    return runner_poll_async_single(runner, req);
}

int litenpu_runner_finish_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_finish_async_multi(runner, req, hw_cyc, stl_cyc,
                                         stats_out);
    }
    return runner_finish_async_single(runner, req, hw_cyc, stl_cyc, stats_out);
}

int litenpu_runner_wait_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    if (runner_has_multi_async(runner)) {
        return runner_wait_async_multi(runner, req, stats_out);
    }
    return runner_wait_async_single(runner, req, stats_out);
}

/* Batch BO Execution --------------------------------------------------------------------------- */

static void runner_batch_make_subview(litenpu_bo_t *v,
                                      litenpu_bo_t *parent,
                                      uint64_t      offset,
                                      uint64_t      size_bytes,
                                      uint8_t       tag)
{
    const litenpu_bo_t *root;
    size_t              off_sz = (size_t)offset;

    if (v == NULL || parent == NULL) {
        return;
    }
    root = (parent->is_subview != 0u && parent->parent != NULL)
        ? parent->parent : parent;
    litenpu_drv_memzero(v, sizeof(*v));
    v->dev_addr    = parent->dev_addr + offset;
    v->size_bytes  = size_bytes;
    v->alloc_bytes = size_bytes;
    v->sub_offset  = parent->sub_offset + offset;
    v->host_ptr    = (parent->host_ptr != NULL)
        ? (void *)((uint8_t *)parent->host_ptr + off_sz) : NULL;
    v->parent      = (litenpu_bo_t *)root;
    v->ref_count   = 1u;
    v->pin_count   = 0u;
    v->owner_core  = parent->owner_core;
    v->generation  = parent->generation;
    v->slot_index  = parent->slot_index;
    v->partition   = parent->partition;
    v->space_id    = parent->space_id;
    v->is_subview  = 1u;
    v->in_use      = 1u;
    v->is_imported = 0u;
    v->reserved    = tag;
    v->owner_dev   = root->owner_dev;
}

static bool runner_batch_direct_parent_eligible(
    litenpu_runner_t        *runner,
    bool                     is_output,
    const litenpu_io_info_t *info,
    litenpu_bo_t            *parent,
    uint32_t                 frame_stride,
    uint32_t                 batch_size,
    uint32_t                 frame_bytes)
{
    litenpu_bo_t view0;

    if (runner == NULL || info == NULL || parent == NULL ||
        frame_bytes == 0u || parent->in_use == 0u ||
        parent->host_ptr == NULL ||
        parent->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return false;
    }
    if ((parent->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return false;
    }
    if (batch_size > 1u &&
        (frame_stride & ((uint32_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return false;
    }
    if (runner_bo_aliases_slot_pool(runner, parent)) {
        return false;
    }
    runner_batch_make_subview(&view0, parent, 0ULL, (uint64_t)frame_bytes, 0u);
    return runner_direct_io_eligible(runner, is_output, false, 0u, info, &view0,
                                     NULL, NULL);
}

static int runner_batch_sync_staged_out(
    litenpu_runner_t *runner,
    litenpu_bo_t     *out_bo,
    uint32_t          out_frame_stride,
    uint32_t          out_bytes,
    uint32_t          batch_size)
{
    litenpu_range_sync_plan_t sync_plan;
    uint32_t                  fi;
    int                       rc = LITENPU_OK;

    litenpu_range_sync_plan_init(&sync_plan, runner->dev,
                                 runner->rt_model, runner->ws);
    if (out_bytes > 0u) {
        for (fi = 0u; fi < batch_size; ++fi) {
            rc = runner_range_sync_add_bo(
                &sync_plan, out_bo,
                (uint64_t)fi * (uint64_t)out_frame_stride,
                (uint64_t)out_bytes,
                LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                break;
            }
        }
    }
    if (rc == LITENPU_OK) {
        rc = runner_range_sync_flush(&sync_plan);
    }
    return rc;
}

int litenpu_runner_run_batch_bo(
    litenpu_runner_t    *runner,
    litenpu_bo_t        *in_bo,
    uint32_t             in_frame_stride,
    litenpu_bo_t        *out_bo,
    uint32_t             out_frame_stride,
    uint32_t             batch_size,
    uint32_t             flags,
    litenpu_run_stats_t *stats_out)
{
    const litenpu_io_info_t *in_info;
    const litenpu_io_info_t *out_info;
    uint32_t      in_bytes;
    uint32_t      out_bytes;
    uint64_t      in_need;
    uint64_t      out_need;
    uint8_t      *in_host;
    uint8_t      *out_host;
    uint64_t      t0;
    uint64_t      logical_ops = 0ULL;
    uint64_t      padded_ops = 0ULL;
    uint64_t      hw_cyc = 0ULL;
    uint64_t      stl_cyc = 0ULL;
    uint32_t      f;
    bool          coherent_io = ((flags & (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    bool          in_pinned = false;
    bool          out_pinned = false;
    int           rc;

    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
    if (runner == NULL || in_bo == NULL || out_bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->async_active) {
        return LITENPU_ERR_BUSY;
    }
    rc = runner_validate_flags(flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (batch_size == 0u || runner->num_inputs != 1u ||
        runner->num_outputs != 1u ||
        runner->inputs == NULL || runner->outputs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_bo->in_use == 0u || out_bo->in_use == 0u ||
        in_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        out_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((in_bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        (out_bo->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    in_info  = &runner->inputs[0];
    out_info = &runner->outputs[0];
    in_bytes = in_info->byte_size;
    out_bytes = out_info->byte_size;
    if (batch_size > 1u &&
        (in_frame_stride < in_bytes || out_frame_stride < out_bytes)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    in_need = ((uint64_t)(batch_size - 1u) * (uint64_t)in_frame_stride) +
              (uint64_t)in_bytes;
    out_need = ((uint64_t)(batch_size - 1u) * (uint64_t)out_frame_stride) +
               (uint64_t)out_bytes;
    if (in_need > in_bo->size_bytes || out_need > out_bo->size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    in_host  = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    if ((in_bytes > 0u && in_host == NULL) ||
        (out_bytes > 0u && out_host == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_bo_pin(runner->dev, in_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }
    in_pinned = true;
    rc = litenpu_bo_pin(runner->dev, out_bo);
    if (rc != LITENPU_OK) {
        (void)litenpu_bo_unpin(runner->dev, in_bo);
        return rc;
    }
    out_pinned = true;

    t0 = runner_now_us(runner->dev);
    if (litenpu_runner_is_pure_hw_single_seg(runner) &&
        runner_has_multi_async(runner) &&
        !runner_bo_ranges_overlap(in_bo, in_need, out_bo, out_need)) {
        litenpu_runner_async_t reqs[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
        litenpu_bo_t            in_views[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
        litenpu_bo_t            out_views[LITENPU_RUNNER_ASYNC_MAX_SLOTS];
        bool                    direct_in_ok;
        bool                    direct_out_ok;
        uint32_t                want;
        uint32_t                W;
        uint32_t                in_flight = 0u;
        uint32_t                head      = 0u;
        uint32_t                tail      = 0u;

        direct_in_ok = runner_batch_direct_parent_eligible(
            runner, false, in_info, in_bo, in_frame_stride, batch_size,
            in_bytes);
        direct_out_ok = runner_batch_direct_parent_eligible(
            runner, true, out_info, out_bo, out_frame_stride, batch_size,
            out_bytes);
        want = batch_size;
        if (want > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
            want = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        }
        if (!direct_in_ok && !direct_out_ok) {
            /* Fully staged fallback (e.g. unaligned/padded stride): keep the
             * single workspace slice and per-frame staged copies. */
            W = 1u;
        } else {
            W = litenpu_runner_ensure_arena_slots(runner, want);
        }
        if (W == 0u) {
            W = 1u;
        }
        if (W > (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS) {
            W = (uint32_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS;
        }
        litenpu_drv_memzero(reqs, sizeof(reqs));
        litenpu_drv_memzero(in_views, sizeof(in_views));
        litenpu_drv_memzero(out_views, sizeof(out_views));
        /* Submit in descending frame order so the final submitted frame is
         * frame 0 using slot 0's root bindings (keeps scheduler KEEP_BASES
         * state aligned with a subsequent single-frame root request). */
        for (f = batch_size; f > 0u; --f) {
            uint32_t             frame = f - 1u;
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;
            litenpu_run_stats_t  fs;
            uint32_t             slot;
            uint64_t             in_off;
            uint64_t             out_off;

            if (in_flight == W) {
                litenpu_drv_memzero(&fs, sizeof(fs));
                rc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto batch_fast_drain;
                }
                hw_cyc      = runner_add_sat_u64(hw_cyc, fs.hw_cycles);
                stl_cyc     = runner_add_sat_u64(stl_cyc, fs.stall_cycles);
                logical_ops = runner_add_sat_u64(logical_ops, fs.logical_ops);
                padded_ops  = runner_add_sat_u64(padded_ops, fs.padded_ops);
            }
            slot    = frame % W;
            in_off  = (uint64_t)frame * (uint64_t)in_frame_stride;
            out_off = (uint64_t)frame * (uint64_t)out_frame_stride;
            litenpu_drv_memzero(&in_d, sizeof(in_d));
            litenpu_drv_memzero(&out_d, sizeof(out_d));
            in_d.byte_size  = in_bytes;
            out_d.byte_size = out_bytes;
            if (direct_in_ok && (in_bytes == 0u || in_host != NULL)) {
                runner_batch_make_subview(
                    &in_views[slot], in_bo, in_off, (uint64_t)in_bytes,
                    (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_IN);
                in_d.bo_opt = &in_views[slot];
                in_d.data   = NULL;
            } else {
                in_d.bo_opt = NULL;
                in_d.data   = (in_bytes > 0u)
                    ? (const void *)(in_host + (size_t)in_off) : NULL;
            }
            if (direct_out_ok && (out_bytes == 0u || out_host != NULL)) {
                runner_batch_make_subview(
                    &out_views[slot], out_bo, out_off, (uint64_t)out_bytes,
                    (uint8_t)LITENPU_RUNNER_BO_TAG_DIRECT_OUT);
                out_d.bo_opt = &out_views[slot];
                out_d.data   = NULL;
            } else {
                out_d.bo_opt = NULL;
                out_d.data   = (out_bytes > 0u)
                    ? (void *)(out_host + (size_t)out_off) : NULL;
            }
            rc = litenpu_runner_submit_async(runner, slot, &in_d, 1u,
                                             &out_d, 1u, flags, &reqs[tail]);
            if (rc != LITENPU_OK) {
                goto batch_fast_drain;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }
    batch_fast_drain:
        while (in_flight > 0u) {
            litenpu_run_stats_t fs;
            int                 wrc;
            litenpu_drv_memzero(&fs, sizeof(fs));
            wrc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                hw_cyc      = runner_add_sat_u64(hw_cyc, fs.hw_cycles);
                stl_cyc     = runner_add_sat_u64(stl_cyc, fs.stall_cycles);
                logical_ops = runner_add_sat_u64(logical_ops, fs.logical_ops);
                padded_ops  = runner_add_sat_u64(padded_ops, fs.padded_ops);
            }
        }
        if (rc == LITENPU_OK && !direct_out_ok && !coherent_io) {
            rc = runner_batch_sync_staged_out(runner, out_bo,
                                              out_frame_stride, out_bytes,
                                              batch_size);
        }
    } else {
        for (f = 0u; f < batch_size; ++f) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;
            litenpu_run_stats_t  fs;

            litenpu_drv_memzero(&in_d, sizeof(in_d));
            litenpu_drv_memzero(&out_d, sizeof(out_d));
            litenpu_drv_memzero(&fs, sizeof(fs));
            in_d.data      = (in_bytes > 0u)
                ? (in_host + ((size_t)f * (size_t)in_frame_stride)) : NULL;
            in_d.byte_size = in_bytes;
            out_d.data      = (out_bytes > 0u)
                ? (out_host + ((size_t)f * (size_t)out_frame_stride)) : NULL;
            out_d.byte_size = out_bytes;
            rc = runner_run_multi_impl(runner, &in_d, NULL, 1u, &out_d, 1u,
                                       coherent_io, &fs);
            if (rc != LITENPU_OK) {
                break;
            }
            hw_cyc        = runner_add_sat_u64(hw_cyc, fs.hw_cycles);
            stl_cyc       = runner_add_sat_u64(stl_cyc, fs.stall_cycles);
            logical_ops   = runner_add_sat_u64(logical_ops, fs.logical_ops);
            padded_ops    = runner_add_sat_u64(padded_ops, fs.padded_ops);
        }
        if (rc == LITENPU_OK && !coherent_io) {
            rc = runner_batch_sync_staged_out(runner, out_bo,
                                              out_frame_stride, out_bytes,
                                              batch_size);
        }
    }
    if (rc == LITENPU_OK && stats_out != NULL) {
        runner_build_stats(runner, t0, hw_cyc, stl_cyc,
                           logical_ops, padded_ops, stats_out);
    }
    if (out_pinned) {
        (void)litenpu_bo_unpin(runner->dev, out_bo);
    }
    if (in_pinned) {
        (void)litenpu_bo_unpin(runner->dev, in_bo);
    }
    return rc;
}

/* Generic Op Capability Predicate (metadata-only helper; not a plan executor) ------------------ */

static bool runner_dtype_supported(const litenpu_core_caps_t *caps, uint8_t dt)
{
    if (dt >= 32u) {
        return false;
    }
    return (caps->dtype_mask & (1u << dt)) != 0u;
}

static uint32_t runner_align_up_u32(uint32_t val, uint32_t align)
{
    if (align <= 1u) {
        return val;
    }
    if ((align & (align - 1u)) == 0u) {
        return (val + align - 1u) & ~(align - 1u);
    }
    return val;
}

bool litenpu_can_accel_op(
    litenpu_device_t *dev,
    litenpu_op_type_t op_type,
    uint8_t           in_dtype,
    uint8_t           w_dtype,
    uint8_t           out_dtype,
    bool              asym_w_zp,
    bool              fused_lut,
    uint32_t          in_c,
    uint32_t          kh,
    uint32_t          kw,
    uint32_t          sh,
    uint32_t          sw)
{
    litenpu_core_caps_t caps;
    bool                needs_pw;
    bool                w_is_4b;

    if (dev == NULL) {
        return false;
    }
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) {
        return false;
    }

    if (!runner_dtype_supported(&caps, in_dtype) ||
        !runner_dtype_supported(&caps, out_dtype)) {
        return false;
    }

    w_is_4b  = (w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    needs_pw = fused_lut ||
               (in_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (out_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (w_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (!w_is_4b && asym_w_zp);
    if (needs_pw && (caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
        return false;
    }

    switch (op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D:
        if (in_c == 0u || !runner_dtype_supported(&caps, w_dtype)) {
            return false;
        }
        if (w_is_4b && ((caps.feature_mask & LITENPU_FEAT_LOWBIT) == 0u ||
                        (caps.tile_k % 2u) != 0u)) {
            return false;
        }
        if (op_type == LITENPU_OP_CONV2D) {
            if (kh == 0u || kw == 0u || kh > 31u || kw > 31u || sh > 31u || sw > 31u) {
                return false;
            }
        }
        return true;

    case LITENPU_OP_DEPTHWISE_CONV2D:
        if (in_c == 0u || (caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u ||
            !runner_dtype_supported(&caps, w_dtype)) {
            return false;
        }
        return (kh > 0u && kw > 0u && kh <= 31u && kw <= 31u && sh <= 31u && sw <= 31u);

    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
        if (in_c == 0u || (caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u) {
            return false;
        }
        if (op_type == LITENPU_OP_MAXPOOL2D || op_type == LITENPU_OP_AVGPOOL2D) {
            return (kh > 0u && kw > 0u && kh <= 31u && kw <= 31u && sh <= 31u && sw <= 31u);
        }
        return true;

    case LITENPU_OP_ELEMWISE_ADD:
    case LITENPU_OP_ELEMWISE_MUL:
    case LITENPU_OP_LUT_ACT:
    case LITENPU_OP_CONCAT:
    case LITENPU_OP_SLICE:
    case LITENPU_OP_PAD:
    case LITENPU_OP_RESIZE_NEAREST:
    case LITENPU_OP_GATHER:
        return (in_c > 0u) && ((caps.feature_mask & LITENPU_FEAT_POINTWISE) != 0u);

    case LITENPU_OP_BATCHED_MATMUL:
        return (in_c > 0u) &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) &&
               runner_dtype_supported(&caps, w_dtype);

    case LITENPU_OP_TRANSPOSE_2D:
        return (in_c > 0u) && !fused_lut &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u);

    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM:
    case LITENPU_OP_SOFTMAX: {
        uint32_t dma_b = (caps.dma_bytes > 0u) ? (uint32_t)caps.dma_bytes : 16u;
        return (in_c > 0u) && !fused_lut &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) &&
               (runner_align_up_u32(in_c, dma_b) <= LITENPU_DEFAULT_NORM_MAX_ROW_BYTES);
    }

    default:
        return false;
    }
}
