/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private runner split-module layout/state types and constants shared by the
 * runner translation units (`litenpu_runner.c`, `litenpu_runner_rows.c`,
 * `litenpu_runner_io.c`, `litenpu_runner_templates.c`, `litenpu_runner_kg.c`,
 * `litenpu_runner_async.c`). Declaration-only: no function bodies, static
 * inline logic, or mutable globals.
 */

#ifndef LITENPU_DRV_RUNNER_PRIVATE_H
#define LITENPU_DRV_RUNNER_PRIVATE_H

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runner_internal.h"
#include "litenpu_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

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
    /* Direct hot-path anchor into the runner workspace scratch (owned by layout helper). */
    void                           *cache_fast;
    /* Dedicated host allocation for kernel batch group-submission state (independent of kg_cache). */
    litenpu_runner_batch_state_t   *batch_state;
};

/* Kernel Batch Group-Submission State (dedicated host allocation, independent lifecycle) ------- */
/*
 * `struct litenpu_runner` is exactly sized to the static runner pool slot, so the
 * bounded batch-item state and per-item workspace slice views live in a dedicated
 * host allocation referenced by `litenpu_runner_t.batch_state` (independent from
 * `kg_cache`, initialized/finalized/recovered by the runner batch-state lifecycle
 * helpers). Item workspace views are lightweight `litenpu_bo_t` descriptors
 * embedded in this state: they point into disjoint offsets of the existing
 * (grown) workspace BOs and never consume additional BO metadata slots.
 */
struct litenpu_runner_batch_item {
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
};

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

struct litenpu_runner_batch_state {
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
};

/* Non-Kernel Multi-Slot Async State (stored in per-runner workspace scratch) ------------------- */
/*
 * Kept out of `struct litenpu_runner` (fixed static pool slot) by using each
 * runner's workspace scratch after the Stage 1 IO/liveness cache. Relocated
 * templates are stored separately in model-shared or runner descriptor/stream
 * buffers and are never staged in scratch. Hosted runners size the scratch
 * allocation for the maximum slot count; static bare-metal runners use the
 * fixed 20,480 B scratch pool block and require the canonical full max-slot
 * layout (deterministic `LITENPU_ERR_ARENA_TOO_SMALL` when oversized; no
 * silent capacity shrink).
 * Slots 1..N-1 use synthetic 64B-aligned workspace slice BO views; those views
 * carry no scheduler BO pin refs (`no_pin_mask`) and are kept alive by the
 * runner-owned workspace roots.
 */
struct runner_async_slot_state {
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
};

struct runner_async_hdr {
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
};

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

struct runner_io_cache {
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
    /* Reusable high-water-mark staging BOs for `litenpu_runner_run_batch_ext()`
     * host-pointer IO (freed in `litenpu_runner_destroy()` before workspace
     * scratch teardown; guarded by BO incarnation `generation`). */
    litenpu_bo_t               *batch_in_stage_bo;
    litenpu_bo_t               *batch_out_stage_bo;
    uint64_t                    batch_in_stage_bytes;
    uint64_t                    batch_out_stage_bytes;
    uint32_t                    batch_in_stage_gen;
    uint32_t                    batch_out_stage_gen;
};

/* Runner Scratch / Batch Layout Alignment & Capacity Constants ------------------------------- */
/*
 * Single compile-time source of layout alignment/capacity constants consumed by
 * `litenpu_runner_scratch_layout_calc()` (runtime offsets/capacities) and the
 * static budget assertions in `litenpu_runner_async.c`.
 */
#define LITENPU_RUNNER_SCRATCH_ALIGN        64u
#define LITENPU_RUNNER_DESC_ALIGN           16u
#define LITENPU_RUNNER_BATCH_ALIGN          64u
#define LITENPU_RUNNER_BATCH_DESC_ALIGN     16u
#define LITENPU_RUNNER_CEIL_ALIGN(n, a) \
    ((((size_t)(n)) + ((size_t)(a) - 1u)) & ~((size_t)(a) - 1u))
#define LITENPU_RUNNER_CEIL64(n) \
    LITENPU_RUNNER_CEIL_ALIGN((n), LITENPU_RUNNER_SCRATCH_ALIGN)
#define LITENPU_RUNNER_CEIL16(n) \
    LITENPU_RUNNER_CEIL_ALIGN((n), LITENPU_RUNNER_DESC_ALIGN)
#define LITENPU_RUNNER_SCRATCH_PAD_BYTES    192u
#define LITENPU_RUNNER_SCRATCH_HEADER_BYTES \
    LITENPU_RUNNER_CEIL64(sizeof(runner_async_hdr_t))
#define LITENPU_RUNNER_SCRATCH_SLOT_STRIDE \
    LITENPU_RUNNER_CEIL64(sizeof(runner_async_slot_state_t))
#define LITENPU_RUNNER_BATCH_STATE_HEADER_BYTES \
    LITENPU_RUNNER_CEIL64(sizeof(litenpu_runner_batch_state_t))
#define LITENPU_RUNNER_BATCH_STATE_SLACK_BYTES 64u
/*
 * Compile-time upper bound for `litenpu_runner_scratch_layout_calc()`
 * `required_bytes` (32 static IO/side, 16 model slots, 4 async slots, plus the
 * 192 B slack covering worst-case unaligned scratch base leading/header
 * alignment). Kept alongside the layout constants above so the static bare-metal
 * budget assertion in `litenpu_runner_async.c` cannot drift from the helper.
 */
#define LITENPU_RUNNER_SCRATCH_WORST_CASE_BYTES \
    ((size_t)LITENPU_RUNNER_SCRATCH_PAD_BYTES + \
     sizeof(runner_io_cache_t) + \
     LITENPU_RUNNER_SCRATCH_HEADER_BYTES + \
     (size_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS * \
         LITENPU_RUNNER_SCRATCH_SLOT_STRIDE + \
     (size_t)LITENPU_RUNNER_ASYNC_MAX_SLOTS * ( \
         (size_t)LITENPU_RT_MAX_SLOTS * sizeof(litenpu_bo_t) + \
         LITENPU_RUNNER_CEIL16((size_t)LITENPU_RUNNER_STATIC_MAX_IO * \
                               sizeof(litenpu_runner_in_t)) + \
         LITENPU_RUNNER_CEIL16((size_t)LITENPU_RUNNER_STATIC_MAX_IO * \
                               sizeof(litenpu_runner_out_t))))

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNNER_PRIVATE_H */
