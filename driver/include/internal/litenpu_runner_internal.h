/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-file helpers shared between the runner translation units
 * (`driver/common/litenpu_runner.c` and its split sibling modules
 * `litenpu_runner_rows.c`, `litenpu_runner_io.c`, `litenpu_runner_templates.c`,
 * `litenpu_runner_kg.c`, `litenpu_runner_async.c`). Declaration-only shared
 * declarations; not part of the public driver API.
 */

#ifndef LITENPU_DRV_RUNNER_INTERNAL_H
#define LITENPU_DRV_RUNNER_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_plan.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_liveness.h"
#include "litenpu_executor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITENPU_RUNNER_U32_MAX            ((uint32_t)UINT32_MAX)

/* Opaque forward typedefs for runner split-module private layouts (defined in
 * `litenpu_runner_private.h`, which only the runner translation units include). */
typedef struct runner_io_cache runner_io_cache_t;
typedef struct litenpu_runner_batch_item litenpu_runner_batch_item_t;
typedef struct litenpu_runner_batch_state litenpu_runner_batch_state_t;
typedef struct runner_async_slot_state runner_async_slot_state_t;
typedef struct runner_async_hdr runner_async_hdr_t;

typedef struct {
    uint32_t rows;
    uint32_t row_bytes;
    uint32_t row_stride_bytes;
    uint32_t span_bytes;
    uint8_t  layout_kind;
    uint8_t  dtype;
    bool     found;
    bool     resolved; /* Cached resolution completed (layout valid, including zero-size IO). */
} ltr_row_layout_t;

/*
 * Per-runner, model-immutable IO metadata cache entry. An input is either a
 * v6 channel-prepack input (using `prepack` geometry) or a row-layout input
 * (using `layout`); outputs always use `layout`. The union keeps the per-IO
 * cache footprint at 20 bytes.
 */
typedef union {
    ltr_row_layout_t layout;
    struct {
        uint32_t storage_bytes;
        uint32_t rows;
        uint32_t channels;
    } prepack;
} ltr_io_cache_t;

uint64_t ltr_udiv64(uint64_t num, uint64_t den);

/*
 * Per-runner cached session liveness/view evaluation. Builds the same result
 * as `litenpu_liveness_eval_model_io()` for the normalized `req`, but caches
 * plan and view results in the runner's per-context scratch-tail cache keyed
 * by model/templates, IO identity, view/info fields, BO incarnation and flags.
 */
bool litenpu_runner_liveness_cached(
    const litenpu_runner_t             *runner,
    uint8_t                             is_output,
    uint32_t                            io_idx,
    const litenpu_tensor_view_t        *view,
    const litenpu_io_info_t            *info,
    const litenpu_liveness_view_req_t  *req,
    litenpu_liveness_result_t          *lv_out);

/* Exact frozen-descriptor row-layout resolution for one runner IO binding. */
int ltr_resolve_row_layout(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint8_t                   owner_class,
    ltr_row_layout_t         *out);

/* Cached resolver: fills `cache` on first valid use; warm hits avoid the full
 * sequential tensor-descriptor scan. Model/plan metadata is immutable for the
 * runner/model lifetime, so entries are never invalidated after fill. */
int ltr_resolve_row_layout_cached(
    const litenpu_rt_model_t *rt,
    const litenpu_io_info_t  *info,
    uint8_t                   owner_class,
    ltr_io_cache_t           *cache,
    ltr_row_layout_t         *out);

/* Cached v6 input prepack metadata (requires/prepack_kind, storage bytes,
 * logical rows/channels). Returns 0 on success, -1 on invalid package metadata
 * (matching the `litenpu_io_*` wrapper convention). */
int ltr_prepack_meta_cached(
    const litenpu_io_info_t *info,
    ltr_io_cache_t          *cache,
    bool                    *requires_out,
    uint32_t                *storage_bytes_out,
    uint32_t                *rows_out,
    uint32_t                *channels_out);

/*
 * Unified per-runner workspace scratch layout (single source of truth for the
 * runner cache / async header / async slots / slice BO / IO descriptor regions
 * and their alignment/bounds). Implemented in `litenpu_runner_async.c` and
 * used by the runner/context scratch sizing and layout checks.
 *
 * Offsets are relative to the supplied scratch base. For any supplied base
 * (including unaligned caller buffers), `base + cache_off`, `base + async_off`,
 * and the async subregions `base + {slots_off,slice_off,desc_off}` are all
 * 64-byte aligned in absolute memory; with an aligned base (or NULL sizing)
 * `cache_off == 0` and `async_off = align_up(cache_bytes, 64)`. `required_bytes`
 * is base-independent (cache + async + slack) and covers the maximum unaligned
 * leading alignment as well. `async_slot_cap == 0` computes the
 * cache-only/header-offset view; larger capacities require the full async
 * regions to fit the supplied capacity.
 */
typedef struct {
    size_t   scratch_bytes;      /* Input scratch capacity */
    size_t   total_bytes;        /* Bytes used from scratch base through descriptor end */
    size_t   required_bytes;     /* Canonical sizing request: cache + async + slack */
    size_t   cache_off;          /* Offset of `runner_io_cache_t` (base+cache_off 64B-aligned) */
    size_t   cache_bytes;        /* Capacity of cache region */
    size_t   async_off;          /* Offset of async header (base+async_off absolute-64B-aligned) */
    size_t   async_bytes;        /* Total bytes of async header+slot+slice+IO descriptor regions */
    size_t   header_bytes;       /* Capacity of async header region (64B-aligned) */
    size_t   slots_off;          /* Offset of async slot-state array (absolute-64B-aligned) */
    size_t   slots_bytes;        /* Capacity of async slot-state array */
    size_t   slot_stride;        /* Stride between async slot states (64B-aligned) */
    uint32_t slot_cap;           /* Number of async slots laid out */
    size_t   slice_off;          /* Offset of slice BO-view array (absolute-64B-aligned) */
    size_t   slice_bytes;        /* Capacity of slice BO-view array */
    size_t   desc_off;           /* Offset of async IO descriptor area (absolute-64B-aligned) */
    size_t   desc_bytes;         /* Capacity of async IO descriptor area */
    size_t   in_stride;          /* Aligned per-slot input descriptor stride */
    size_t   out_stride;         /* Aligned per-slot output descriptor stride */
} litenpu_runner_scratch_layout_t;

int litenpu_runner_scratch_layout_calc(
    const void                       *scratch_base,
    size_t                            scratch_bytes,
    uint32_t                          num_inputs,
    uint32_t                          num_outputs,
    uint32_t                          slot_count,
    uint32_t                          async_slot_cap,
    litenpu_runner_scratch_layout_t  *out);

/* Internal immutable metadata / cached prepack accessors used by session IO. */
const litenpu_io_info_t *ltr_runner_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx);

const litenpu_io_info_t *ltr_runner_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx);

int ltr_runner_input_prepack_meta(
    litenpu_runner_t *runner,
    uint32_t          idx,
    bool             *requires_out,
    uint32_t         *storage_bytes_out,
    uint32_t         *rows_out,
    uint32_t         *channels_out);

/* Byte span of the resolved rows (full physical row-padded span when requested). */
int ltr_row_span_bytes(
    const ltr_row_layout_t *layout,
    bool                    full_physical,
    uint64_t               *span_out);

int ltr_copy_input_rows(
    const ltr_row_layout_t *layout,
    const uint8_t          *src,
    uint8_t                *dst,
    uint8_t                 pad_byte,
    uint64_t               *written_bytes_out);

int ltr_copy_output_logical(
    const ltr_row_layout_t *layout,
    const uint8_t          *src,
    uint8_t                *dst);

/* Fused session input prepack: apply the logical view descriptor directly
 * into the runner workspace destination using approved layout primitives. */
int ltr_prepack_input_apply(
    const litenpu_runner_prepack_binding_t *binding,
    const litenpu_io_info_t                *info,
    uint32_t                                rows,
    uint32_t                                channels,
    const uint8_t                          *src_base,
    uint8_t                                *dst);

/* Runner Split-Module Cross-File Helpers (internal linkage; hidden from public ABI) ------------- */

/* Runner lifecycle helpers (`litenpu_runner.c`). */
void *runner_host_alloc(litenpu_device_t *dev, size_t size, size_t align);
bool runner_has_host_alloc(const litenpu_device_t *dev);

/* Hot IO stats / workspace-sync helpers (`litenpu_runner_io.c`). */
uint64_t runner_add_sat_u64(uint64_t a, uint64_t b);

/* Hot execution helpers / validation (`litenpu_runner_async.c`). */
void runner_build_stats(
    const litenpu_runner_t *r,
    uint64_t                t0_us,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    uint64_t                logical_ops,
    uint64_t                padded_ops,
    litenpu_run_stats_t    *stats_out);

bool runner_has_kernel_ops(const litenpu_device_t *dev);
uint64_t runner_now_us(const litenpu_device_t *dev);
int runner_validate_flags(uint32_t flags);

int runner_run_multi_impl(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    litenpu_runner_out_t                     *outputs,
    uint32_t                                  num_outputs,
    bool                                      coherent_io,
    litenpu_run_stats_t                      *stats_out);

/* IO split module (`litenpu_runner_io.c`). */
int runner_range_sync_flush(litenpu_range_sync_plan_t *plan);
int runner_range_sync_add_bo(
    litenpu_range_sync_plan_t *plan,
    litenpu_bo_t              *bo,
    uint64_t                   offset_bytes,
    uint64_t                   size_bytes,
    uint32_t                   dir);

int runner_validate_io(
    litenpu_runner_t                         *runner,
    const litenpu_runner_in_t                *inputs,
    const litenpu_runner_prepack_binding_t   *prepack_bindings,
    uint32_t                                  num_inputs,
    const litenpu_runner_out_t               *outputs,
    uint32_t                                  num_outputs);

runner_io_cache_t *runner_cache_ptr(const litenpu_runner_t *runner);
void runner_cache_init(litenpu_runner_t *runner);
runner_io_cache_t *runner_cache_prepare(const litenpu_runner_t *runner);
bool runner_cache_ws_sync(
    const litenpu_runner_t      *runner,
    runner_io_cache_t           *c,
    const litenpu_rt_hot_view_t *view_hint);
int runner_prime_direct_output_bo(
    litenpu_runner_t *runner,
    litenpu_bo_t     *bo,
    uint32_t          bytes);
bool runner_direct_input_coherent_skip(
    const litenpu_runner_t *runner,
    bool                    coherent_io);
int runner_sync_direct_input(
    litenpu_runner_t                  *r,
    const litenpu_rt_slot_overrides_t *overrides,
    const litenpu_runner_in_t         *ins,
    uint32_t                           num_in,
    bool                               coherent_io);
bool runner_bo_aliases_slot_pool(
    const litenpu_runner_t *runner,
    const litenpu_bo_t     *bo);
bool runner_direct_io_eligible(
    litenpu_runner_t          *runner,
    bool                       is_output,
    bool                       native_prepack,
    uint32_t                   io_idx,
    const litenpu_io_info_t   *info,
    litenpu_bo_t              *bo,
    const void                *desc_data,
    litenpu_liveness_result_t *lv_out);
bool runner_bo_ranges_overlap(
    const litenpu_bo_t *a,
    uint64_t            a_bytes,
    const litenpu_bo_t *b,
    uint64_t            b_bytes);
void runner_plan_direct_overrides(
    litenpu_runner_t                       *runner,
    const litenpu_runner_in_t              *inputs,
    const litenpu_runner_prepack_binding_t *prepack_bindings,
    uint32_t                                num_inputs,
    const litenpu_runner_out_t             *outputs,
    uint32_t                                num_outputs,
    bool                                    coherent_io,
    litenpu_rt_slot_overrides_t            *overrides,
    bool                                   *direct_in_out,
    bool                                   *direct_out_out,
    const litenpu_rt_hot_view_t            *view_hint);
int runner_pin_inputs(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   count,
    uint32_t                  *done_out);
void runner_unpin_inputs(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   count);
int runner_pin_outputs(
    litenpu_runner_t           *runner,
    const litenpu_runner_out_t *outputs,
    uint32_t                    count,
    uint32_t                   *done_out);
void runner_unpin_outputs(
    litenpu_runner_t           *runner,
    const litenpu_runner_out_t *outputs,
    uint32_t                    count);
int runner_copy_inputs_to_workspace(
    litenpu_runner_t                       *runner,
    const litenpu_runner_in_t              *inputs,
    const litenpu_runner_prepack_binding_t *prepack_bindings,
    uint32_t                                num_inputs,
    bool                                    sync_to_dev,
    bool                                    skip_direct_input,
    const litenpu_rt_slot_overrides_t      *overrides,
    bool                                   *input_pre_synced_out);
int runner_copy_outputs_from_workspace(
    litenpu_runner_t                  *runner,
    litenpu_runner_out_t              *outputs,
    uint32_t                           num_outputs,
    bool                               sync_output_bo,
    bool                               skip_direct_output,
    const litenpu_rt_slot_overrides_t *overrides);

/* Templates split module (`litenpu_runner_templates.c`). */
void runner_baked_cache_store(
    const litenpu_runner_t *runner,
    const uint8_t          *dst,
    uint32_t                len,
    uint64_t                sig);
int runner_relocate_templates_to(
    litenpu_runner_t                  *runner,
    const litenpu_rt_slot_overrides_t *overrides,
    uint8_t                           *dst,
    uint64_t                           cap_bytes,
    uint32_t                          *len_out);
int runner_get_templates_slice(
    litenpu_runner_t                   *runner,
    const lp_loaded_package_t          *loaded,
    const litenpu_rt_slot_overrides_t  *overrides,
    uint32_t                            slice_idx,
    const uint8_t                     **ptr_out,
    uint32_t                           *len_out,
    litenpu_template_key_cache_t       *tkey_out,
    const litenpu_rt_hot_view_t        *view_hint);

/* Kernel-graph split module (`litenpu_runner_kg.c`). */
void runner_cache_invalidate_ws_dependent(runner_io_cache_t *c);
int runner_template_sig_baked(
    const litenpu_runner_t      *r,
    const litenpu_rt_hot_view_t *view_hint,
    uint64_t                    *sig_out);
int runner_template_sig_stream(
    litenpu_runner_t                  *r,
    const litenpu_rt_slot_overrides_t *overrides,
    uint64_t                          *sig_out);
int runner_get_binding_table_cached(
    litenpu_runner_t                  *runner,
    const litenpu_rt_slot_overrides_t *overrides,
    litenpu_binding_table_t           *bt_out,
    const litenpu_rt_hot_view_t       *view_hint);
void runner_bindings_mark_synced(litenpu_runner_t *r);
int runner_sync_workspace_bindings(litenpu_runner_t *r);
int runner_kernel_key_build(
    const litenpu_runner_t              *r,
    const lp_loaded_package_t           *loaded,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             seg_off,
    uint32_t                             seg_len,
    uint32_t                             used_space_mask,
    const litenpu_kernel_graph_entry_t  *cache_entry,
    const litenpu_template_key_cache_t  *template_cache,
    litenpu_kernel_graph_key_t          *out);
size_t runner_reloc_scratch_bytes(const litenpu_runner_t *r, uint32_t templates_bytes);
size_t runner_desc_alloc_bytes(const litenpu_runner_t *r, uint32_t templates_bytes);
lp_reloc_binding_reloc_t *runner_kernel_reloc_scratch(
    const litenpu_runner_t *r,
    uint32_t               *cap_out);
uint32_t runner_kg_capacity(const litenpu_runner_t *r);
uint32_t runner_kg_prepared_count(const litenpu_runner_t *r);
litenpu_kernel_graph_entry_t *runner_kg_prepared_entry_at(
    litenpu_runner_t *runner,
    uint32_t          entry_idx);
void runner_kg_clear_prepared_entry(
    litenpu_runner_t *runner,
    uint32_t          entry_idx);
int runner_kg_prepare_prepared(
    litenpu_runner_t                    *runner,
    const uint8_t                       *templates,
    uint32_t                             templates_len,
    uint32_t                             used_space_mask,
    const litenpu_template_key_cache_t  *template_cache,
    uint32_t                            *handle_out,
    uint32_t                            *entry_idx_out,
    uint8_t                             *entry_new_out);
int runner_kg_ensure_prepared_graph(
    litenpu_runner_t          *runner,
    litenpu_cmd_graph_t       *graph,
    uint32_t                   entry_idx);
uint32_t runner_kg_prepare_active(
    litenpu_runner_t                    *r,
    const litenpu_kernel_graph_key_t    *key,
    const litenpu_template_key_cache_t  *template_cache);
void runner_kg_detach_active_mirror(litenpu_runner_t *r);
void runner_kg_release_all(litenpu_runner_t *r);
void runner_kg_active_submit_result(litenpu_runner_t *runner, int submit_rc);
void runner_kg_prepared_submit_result(
    litenpu_runner_t    *runner,
    litenpu_cmd_graph_t *graph,
    uint32_t             handle_before_submit,
    uint32_t             entry_idx,
    uint8_t              entry_new,
    bool                 kernel_mode,
    int                  submit_rc);

/* Async/batch split module (`litenpu_runner_async.c`). */
int runner_async_state_init(litenpu_runner_t *r);
runner_async_hdr_t *runner_async_state_get(const litenpu_runner_t *r);
runner_async_slot_state_t *runner_async_slot_at(
    const runner_async_hdr_t *hdr,
    uint32_t                  slot_idx);
bool runner_has_multi_async(const litenpu_runner_t *r);
bool runner_batch_supported_model_raw(const litenpu_runner_t *r);
size_t runner_batch_state_bytes_raw(const litenpu_runner_t *r);
size_t runner_batch_state_bytes(const litenpu_runner_t *r);
int runner_batch_state_init(
    litenpu_runner_t *r,
    void             *storage,
    size_t            bytes);
void runner_batch_state_fini(litenpu_runner_t *r);
void runner_batch_state_recover(litenpu_runner_t *r);
litenpu_runner_batch_state_t *runner_batch_state_get(litenpu_runner_t *r);
void runner_async_destroy_wait(litenpu_runner_t *r);
void runner_async_destroy_wait_multi(litenpu_runner_t *r);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNNER_INTERNAL_H */
