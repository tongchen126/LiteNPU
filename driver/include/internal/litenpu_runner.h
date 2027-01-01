/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 L3 v6 package Runner metadata/introspection surface.
 *
 * Phase 5 production v6 plan runner built on the RT1 runtime model/workspace
 * (`litenpu_rt_model_t` / `litenpu_rt_workspace_t`) and the mechanical serial
 * execution-plan executor (`litenpu_exec_run_sync`). It owns/borrows validated
 * runtime models, per-runner workspace BOs, prepared relocated template copies
 * (baked or per-run stream), scheduler binding tables, synchronous execution,
 * pure-HW single-segment async submission, and static-offset batch BO execution.
 */

#ifndef LITENPU_DRV_RUNNER_H
#define LITENPU_DRV_RUNNER_H

#include "litenpu_types.h"

#include "litenpu_plan_loader.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Runner Fallback Policy, Configuration, I/O Metadata & Stats Types ---------------------------- */

typedef enum {
    LITENPU_FALLBACK_AUTO_CPU  = 0, /* Baremetal default: dynamically fall back to CPU per layer */
    LITENPU_FALLBACK_DISABLED  = 1, /* Linux EP/Delegate default: reject CPU operator fallback at init
                                     * (frozen layout-only steps are allowed) */
    LITENPU_FALLBACK_FORCE_CPU = 2  /* Diagnostic: execute every layer on CPU */
} litenpu_fallback_policy_t;

typedef struct {
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  preferred_core;     /* LITENPU_CORE_ANY or 0..num_cores-1 */
    uint32_t                  timeout_ms;         /* Default 5000 */
    bool                      enable_hw_baking;   /* Default true: emit reusable HW CommandGraphs */
    void                     *static_arena_buf;   /* Optional static host/DDR scratch */
    size_t                    static_arena_bytes;
    litenpu_hw_tile_desc_t   *static_desc_buf;    /* Optional static desc buffer for CmdBuilder */
    uint32_t                  static_desc_cap;
} litenpu_runner_cfg_t;

typedef struct {
    uint8_t  direction;         /* LITENPU_IO_DIR_INPUT / OUTPUT / STATE_INOUT */
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;
    uint32_t row_stride_bytes;
    float    scale;
    uint32_t shape[4];
    char     name[25];
    uint8_t  layout;            /* LITENPU_IO_LAYOUT_RAW / NCHW / NCL */
    uint8_t  prepack_kind;      /* LITENPU_IO_PREPACK_* (v6 V6IoRecord prepack metadata) */
    uint8_t  prepack_pad_value; /* Raw trailing-channel fill byte */
} litenpu_io_info_t;

LITENPU_STATIC_ASSERT(sizeof(litenpu_io_info_t) == 64u, io_info_must_be_64_bytes);

/* IO Info Prepack / Storage Geometry Helpers (declaration-only; implementation
 * delegates to approved pure `lp_layout_io_*` primitives). */
bool     litenpu_io_requires_prepack(const litenpu_io_info_t *info);
uint32_t litenpu_io_logical_channels(const litenpu_io_info_t *info);
int      litenpu_io_logical_rows(const litenpu_io_info_t *info, uint32_t *rows_out);

/* Return 0 on success and write internal storage bytes to `out_bytes`. */
int      litenpu_io_storage_bytes(const litenpu_io_info_t *info, uint32_t *out_bytes);

typedef struct {
    const void   *data;
    /* v6 V6IoRecord prepack input bindings accept either the logical external byte_size or the
     * internal storage_bytes (caller already prepacked rows). Phase 5 production execution
     * implements the prepack/zero-copy path; Phase 4 returns UNSUPPORTED_OP on execution. */
    uint32_t      byte_size;
    litenpu_bo_t *bo_opt; /* Optional zero-copy BO; if non-NULL & aligned, used directly */
} litenpu_runner_in_t;

/* Internal session -> runner prepack side-channel (kept out of public descriptor structs so
 * warm direct-IO callers pay zero layout growth and uninitialised legacy padding is harmless). */
#define LITENPU_RUNNER_PREPACK_VIEW          (1u << 0)
#define LITENPU_RUNNER_PREPACK_STORAGE       (1u << 1)
#define LITENPU_RUNNER_PREPACK_NEEDS_QUANT   (1u << 2)
#define LITENPU_RUNNER_PREPACK_CONTIG        (1u << 3)
#define LITENPU_RUNNER_PREPACK_XFORM_SHIFT   4u
#define LITENPU_RUNNER_PREPACK_XFORM_MASK    (3u << 4)
#define LITENPU_RUNNER_PREPACK_KNOWN_MASK    (LITENPU_RUNNER_PREPACK_VIEW | \
                                              LITENPU_RUNNER_PREPACK_STORAGE | \
                                              LITENPU_RUNNER_PREPACK_NEEDS_QUANT | \
                                              LITENPU_RUNNER_PREPACK_CONTIG | \
                                              LITENPU_RUNNER_PREPACK_XFORM_MASK)

typedef struct {
    const void    *view;           /* `const litenpu_tensor_view_t *` for PREPACK_VIEW */
    const uint8_t *src;            /* Resolved host source base for fused prepack */
    uint32_t       storage_bytes;  /* Internal padded storage bytes */
    uint32_t       flags;          /* LITENPU_RUNNER_PREPACK_* */
    uint32_t       src_elem_bytes; /* Logical source element bytes */
    float          scale;          /* Effective FP32->INT8/UINT8 scale */
    int32_t        zero_point;     /* Effective FP32->INT8/UINT8 zero point */
} litenpu_runner_prepack_binding_t;

typedef struct {
    void         *data;
    uint32_t      byte_size;
    litenpu_bo_t *bo_opt;
} litenpu_runner_out_t;

typedef struct {
    uint64_t elapsed_us;
    uint64_t hw_cycles;
    uint64_t stall_cycles;
    uint64_t logical_ops;
    uint64_t padded_ops;
    uint32_t total_layers;
    uint32_t hw_layers;
    uint32_t cpu_fallback_layers;
    uint32_t gops_x100;
} litenpu_run_stats_t;

/*
 * Runner IO-path instrumentation (internal introspection; not part of the
 * public litenpu.h ABI). Counts cumulative caller<->workspace staging copies
 * actually performed versus direct-IO caller-BO slot bindings installed.
 */
typedef struct {
    uint64_t input_copy_pass_count;
    uint64_t input_copy_bytes;
    uint64_t output_copy_pass_count;
    uint64_t output_copy_bytes;
    uint64_t direct_input_binding_count;
    uint64_t direct_output_binding_count;
} litenpu_runner_io_copy_stats_t;

#ifndef LITENPU_RUNNER_T_DEFINED
#define LITENPU_RUNNER_T_DEFINED
typedef struct litenpu_runner litenpu_runner_t;
#endif

typedef litenpu_op_t litenpu_op_type_t;

#define LITENPU_RUNNER_MAX_ARENA_SLOTS      8u
#define LITENPU_RUNNER_BATCH_MAX_ITEMS      4u
#define LITENPU_RUNNER_FLAG_DMA_COHERENT_IO (1u << 0)

/* Kernel-Backend Graph Handle Cache Key / Entry (runner-owned per-segment cache) ---------------- */

/*
 * Immutable cache key over the finalized relocated descriptor bytes plus segment
 * identity/features. Binding base addresses are resolved by the kernel per submit
 * (not embedded for current TILE/width32-reloc templates); if a future binding path
 * patches binding-dependent bytes into templates, those bytes are covered by
 * `desc_crc32` and invalidate on change. If kernel reloc metadata is later attached
 * outside the descriptor bytes, extend this key with that immutable metadata.
 */
typedef struct {
    uint32_t template_offset;   /* Segment byte offset in the relocated TEMPLATES section */
    uint32_t template_size;     /* Segment byte length (`num_descs * 64`) */
    uint32_t num_descs;         /* Number of 64B HWTileDesc templates in segment */
    uint32_t required_features; /* LITENPU_FEAT_* mask required from the selected core */
    uint32_t used_space_mask;   /* Binding spaces referenced by the finalized graph */
    uint32_t desc_crc32;        /* CRC32 over the exact relocated segment descriptor bytes */
} litenpu_kernel_graph_key_t;

typedef struct {
    litenpu_kernel_graph_key_t key;
    uint32_t                   handle;     /* Cached kernel graph handle (0 = empty/stale) */
    uint32_t                   key_valid;  /* 1 when `key` is populated */
    /*
     * Template-generation stamp captured when `key.desc_crc32` was computed.
     * A matching `template_sig` (with `template_sig_valid == 1` and
     * `cacheable != 0`) proves the relocated template bytes are unchanged so
     * warm-path callers can reuse `key` without recomputing the descriptor CRC.
     */
    uint64_t                   template_sig;
    uint32_t                   template_sig_valid;
    uint32_t                   reserved;
} litenpu_kernel_graph_entry_t;

/*
 * Template-content generation tag supplied by the runner for key caching.
 * `cacheable != 0` promises `signature` identifies the exact relocated template
 * byte generation (`relocated_templates` unchanged => identical signature).
 * `cacheable == 0` forces descriptor CRC recomputation (for example a
 * caller-owned static descriptor buffer that may be mutated externally).
 */
typedef struct {
    uint64_t signature;
    uint32_t cacheable;
    uint32_t reserved;
} litenpu_template_key_cache_t;

typedef struct {
    uint32_t        slot_idx;
    uint32_t        core_id;
    uint64_t        t0_us;
    litenpu_fence_t fence;
    bool            active;
    bool            sync_direct_out; /* !DMA_COHERENT_IO: sync external output-BO publish on completion */
    litenpu_bo_t   *direct_out_bo;
    void           *direct_out_data;
    uint32_t        direct_out_bytes;
    uint32_t        out_copy_mask;
    /*
     * Runner-owned prepared-request boundary: populated by runner prepare paths
     * for kernel graph binding / batch submission. Core, entry, session and
     * executor code never dereference these fields; test/diagnostic probes may
     * inspect them only at the runner request boundary.
     */
    litenpu_cmd_graph_t    *prepared_graph;
    litenpu_binding_table_t prepared_bindings;
} litenpu_runner_async_t;

/* Runner Lifecycle, Introspection, Execution & Hardware Feasibility APIs ----------------------- */

void     litenpu_runner_cfg_init_default(litenpu_runner_cfg_t *cfg);
uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len);

int      litenpu_runner_create(
    litenpu_device_t           *dev,
    const void                 *pkg_blob,
    size_t                      pkg_bytes,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out);

/*
 * Create a runner bound to an immutable model's shared runtime model
 * (`litenpu_model_get_rt_model(model)`), sharing model-owned weights/epilogue/
 * constants BOs without duplication. `model` must outlive the runner.
 */
struct litenpu_model;
int      litenpu_runner_create_from_model(
    litenpu_device_t           *dev,
    const struct litenpu_model *model,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out);

void     litenpu_runner_destroy(litenpu_runner_t *runner);

uint32_t litenpu_runner_num_inputs(const litenpu_runner_t *runner);
uint32_t litenpu_runner_num_outputs(const litenpu_runner_t *runner);

int      litenpu_runner_get_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out);

int      litenpu_runner_get_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out);

int      litenpu_runner_get_pkg_summary(
    const litenpu_runner_t *runner,
    uint32_t               *num_layers_out,
    uint32_t               *hw_layers_out,
    uint32_t               *cpu_layers_out,
    uint32_t               *arena_bytes_out);

int      litenpu_runner_run_multi(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    litenpu_run_stats_t       *stats_out);

/*
 * Internal flags variant of `litenpu_runner_run_multi()` used by session sync
 * and synchronous-fallback paths (`sess_run_locked`). Accepts
 * `LITENPU_RUNNER_FLAG_DMA_COHERENT_IO` (skip per-frame external output-BO
 * publish sync while preserving required internal workspace staging/boundary
 * sync) and `LITENPU_RUNNER_FLAG_GROUP_WAIT` (deterministic serial group wait
 * on direct/non-kernel paths); rejects the reserved/removed `SPREAD` bit with
 * `LITENPU_ERR_UNSUPPORTED_OP` and unknown bits with `LITENPU_ERR_INVALID_ARG`
 * before any mutation. `stats_out` is zeroed on entry/failure.
 */
int      litenpu_runner_run_multi_flags(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_run_stats_t       *stats_out);

int      ltr_runner_run_multi_flags_ex(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_run_stats_t                      *stats_out);

int      litenpu_runner_run(
    litenpu_runner_t    *runner,
    const void          *in_data,
    size_t               in_bytes,
    void                *out_data,
    size_t               out_bytes,
    litenpu_run_stats_t *stats_out);

uint32_t litenpu_runner_num_arena_slots(const litenpu_runner_t *runner);
/*
 * Lazily grow the runner's workspace slices so up to `want` asynchronous
 * arena slots can be in flight (bounded by internal max slots and device
 * memory admission; falls back to fewer slots on OOM/ONCHIP models). Returns
 * the achieved arena slot count (>= 1 on a valid runner).
 */
uint32_t litenpu_runner_ensure_arena_slots(litenpu_runner_t *runner,
                                           uint32_t          want);
bool     litenpu_runner_is_pure_hw_single_seg(const litenpu_runner_t *runner);
bool     litenpu_runner_forces_cpu(const litenpu_runner_t *runner);
uint64_t litenpu_runner_workspace_available_bytes(const litenpu_runner_t *runner);
struct litenpu_rt_model;
uint64_t litenpu_runner_required_scratch_bytes(const struct litenpu_rt_model *rt);

int      litenpu_runner_get_io_copy_stats(
    const litenpu_runner_t         *runner,
    litenpu_runner_io_copy_stats_t *stats_out);
void     litenpu_runner_reset_io_copy_stats(litenpu_runner_t *runner);

/* v6 V6IoRecord input-prepack row copy helper (`rows` logical rows -> padded `row_stride` rows). */
void     litenpu_drv_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value);

int      litenpu_runner_prepare_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out);

int      ltr_runner_prepare_async_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out);

/*
 * Single runner-owned kernel-graph handle lifecycle interface. The runner
 * (kg cache + per-request prepared graph entries) is the sole owner of kernel
 * graph handles; core/entry code never dereferences `prepared_graph` or
 * `kernel_graph_handle` directly. `bind_request` ensures the kernel graph for
 * a prepared async/batch request, commits prepared-cache ownership, and copies
 * the request bindings for batch submission. `commit_prepared` commits a
 * caller-held prepared graph handle (test/diagnostic path), and
 * `invalidate_active` retires active + prepared handles exactly once after a
 * stale-handle batch submit failure.
 */
int      litenpu_runner_kernel_graph_bind_request(
    litenpu_runner_t        *runner,
    litenpu_runner_async_t  *request,
    uint32_t                *handle_out,
    litenpu_binding_table_t *bindings_out);
void     litenpu_runner_kernel_graph_commit_prepared(
    litenpu_runner_t          *runner,
    const litenpu_cmd_graph_t *graph);
void     litenpu_runner_kernel_graph_invalidate_active(litenpu_runner_t *runner);

/*
 * Runner-owned synchronous segment graph cache helpers (used by the stateless
 * executor with `litenpu_exec_run_sync_cached*`). `runner == NULL` selects the
 * uncached one-shot path: the graph keeps a zero handle on prepare/commit and
 * any handle acquired by `litenpu_submit_graph` is released after submit/wait.
 * With a runner, cache entry `[segment_ordinal]` owns the handle lifecycle
 * keyed by segment bytes/features and binding-space mask.
 */
int      litenpu_runner_kernel_graph_cache_prepare(
    litenpu_device_t                    *dev,
    litenpu_runner_t                    *runner,
    uint32_t                             segment_ordinal,
    const uint8_t                       *relocated_templates,
    uint32_t                             templates_len,
    uint32_t                             seg_off,
    uint32_t                             seg_len,
    const litenpu_binding_table_t       *bindings,
    const litenpu_template_key_cache_t  *template_cache,
    const lp_loaded_package_t           *loaded,
    bool                                *cache_entry_present_out,
    bool                                *handle_reused_out,
    litenpu_cmd_graph_t                 *graph);
void     litenpu_runner_kernel_graph_cache_commit(
    litenpu_device_t        *dev,
    litenpu_runner_t        *runner,
    uint32_t                 segment_ordinal,
    litenpu_cmd_graph_t     *graph,
    int                      submit_rc);
void     litenpu_runner_kernel_graph_cache_release_uncached(
    litenpu_device_t        *dev,
    litenpu_runner_t        *runner,
    uint32_t                 segment_ordinal,
    litenpu_cmd_graph_t     *graph);

/*
 * Kernel-batch group submission helpers (pure-HW single-segment kernel runners).
 * Up to `litenpu_runner_batch_capacity()` items may be prepared into distinct
 * per-item workspace slices / binding tables sharing one cached kernel graph
 * handle, submitted together with one `submit_batch_ext` call and waited with
 * one group fence, then finished (per-item output extraction/unpin) in order.
 * Returns capacity 1 when batch preparation is not applicable.
 */
uint32_t litenpu_runner_batch_capacity(const litenpu_runner_t *runner);
/*
 * Record the batch chunk size (1..4, 0 clears) that the next batch-item
 * preparation should grow workspace slices for. Growth happens inside
 * `prepare_batch_item` only after session staging succeeds, so host-allocation
 * failures leave workspace BOs untouched.
 */
void     litenpu_runner_batch_request_slices(litenpu_runner_t *runner,
                                             uint32_t          want);
int      litenpu_runner_prepare_batch_item(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out);

int      ltr_runner_prepare_batch_item_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out);
int      litenpu_runner_finish_batch_item(
    litenpu_runner_t    *runner,
    uint32_t             slot_idx,
    uint64_t             hw_cyc,
    uint64_t             stl_cyc,
    litenpu_run_stats_t *stats_out);
void     litenpu_runner_abort_batch_all(litenpu_runner_t *runner);

/*
 * Abort a prepared-but-never-submitted async request (`prepare_only` batch path)
 * after an error before submission, releasing its BO pins and clearing active state.
 */
void     litenpu_runner_abort_prepared_async(litenpu_runner_t *runner);

int      litenpu_runner_finish_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out);

int      litenpu_runner_submit_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out);

int      ltr_runner_submit_async_ex(
    litenpu_runner_t                         *runner,
    uint32_t                                  slot_idx,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    uint32_t                                  flags,
    litenpu_runner_async_t                   *req_out);

int      litenpu_runner_poll_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req);

int      litenpu_runner_wait_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out);

int      litenpu_runner_run_batch_bo(
    litenpu_runner_t    *runner,
    litenpu_bo_t        *in_bo,
    uint32_t             in_frame_stride,
    litenpu_bo_t        *out_bo,
    uint32_t             out_frame_stride,
    uint32_t             batch_size,
    uint32_t             flags,
    litenpu_run_stats_t *stats_out);

/*
 * Single-fence extended batch item with optional per-item read-only WEIGHTS
 * (`const_bo + const_bo_offset`) and EPILOGUE (`epi_bo + epi_bo_offset`)
 * overrides for `OP_SET_BASE` dispatch.
 */
typedef struct {
    const litenpu_runner_in_t  *inputs;
    uint32_t                    num_inputs;
    litenpu_runner_out_t       *outputs;
    uint32_t                    num_outputs;
    litenpu_bo_t               *const_bo;
    uint64_t                    const_bo_offset;
    litenpu_bo_t               *epi_bo;
    uint64_t                    epi_bo_offset;
} litenpu_runner_batch_ext_item_t;

int      litenpu_runner_run_batch_ext(
    litenpu_runner_t                      *runner,
    const litenpu_runner_batch_ext_item_t *items,
    uint32_t                               num_items,
    uint32_t                               flags,
    litenpu_run_stats_t                   *stats_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNNER_H */
