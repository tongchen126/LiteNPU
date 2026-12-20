/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 mechanical serial ExecutionPlan executor.
 *
 * Executes the frozen v6 `steps[]` array strictly in declared array order on one
 * selected core/ring:
 *   - COMPUTE_HW steps submit their frozen relocated 64-byte `HWTileDesc`
 *     templates in declared order via `litenpu_submit_graph`; consecutive
 *     COMPUTE_HW steps with mechanically contiguous template ranges are
 *     coalesced into one HW segment submission;
 *   - non-HW steps execute on the host CPU mechanically through
 *     `litenpu_cpu_step_exec` over decoded `LOP1` OpRecords;
 *   - `LITENPU_EXEC_FLAG_FORCE_CPU` executes every step (including COMPUTE_HW)
 *     through the CPU path using the frozen OpRecord mapping.
 *
 * The executor never derives geometry/layout, never reorders/merges/splits
 * steps, never builds dynamic dependency waits, and never invokes hardware
 * queues/overlap. `engine_id` is classification metadata only.
 */

#ifndef LITENPU_DRV_EXECUTOR_H
#define LITENPU_DRV_EXECUTOR_H

#include "litenpu_types.h"

#include "litenpu_runtime.h"
#include "litenpu_plan_cache.h"
#include "litenpu_range_sync.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Shared Freestanding Arithmetic Limits -------------------------------------------------------- */

/* Highest bit index of a 64-bit unsigned integer (used by shift-subtract division). */
#ifndef LITENPU_U64_HIGH_BIT
#define LITENPU_U64_HIGH_BIT 63u
#endif

/* Maximum elapsed microseconds whose `* 10` scaling fits uint64_t (compile-time `UINT64_MAX / 10`). */
#ifndef LITENPU_U64_DIV10_LIMIT
#define LITENPU_U64_DIV10_LIMIT (UINT64_MAX / 10ULL)
#endif

/* Execution Flags ------------------------------------------------------------------------------ */

#define LITENPU_EXEC_FLAG_NONE             0u
#define LITENPU_EXEC_FLAG_FORCE_CPU        (1u << 0) /* Execute every step via mechanical CPU mapping */
#define LITENPU_EXEC_FLAG_INPUT_PRE_SYNCED (1u << 1) /* Internal runner contract: host INPUT staging was synced TO_DEV */

/* Deterministic Frozen-Plan Summary ------------------------------------------------------------ */

/* `litenpu_exec_plan_info_t` is defined in `litenpu_plan_cache.h`. */

/*
 * Validate all frozen steps/OpRecords/GEMM payloads and summarize the plan.
 * When the model owns a validated immutable plan cache, this returns the cached
 * summary without traversing/decoding steps; otherwise it performs the full
 * deterministic wire validation loop.
 */
int litenpu_exec_inspect_plan(
    const litenpu_rt_model_t *model,
    litenpu_exec_plan_info_t *info_out);

/*
 * Canonicalize kernel-visible relocated templates in place: for a kernel
 * backend, strip OP_SET_BASE `in_base`/`weight_base` address payload words to
 * address-free zero so the kernel graph-key CRC and graph-create call see the
 * same canonical descriptor bytes on every run (idempotent; caller static
 * buffers and runner-owned baked/stream buffers). Non-kernel devices and
 * already-canonical templates are unchanged; returns LITENPU_ERR_BAD_PLAN on a
 * template-length mismatch/misalignment.
 */
int litenpu_exec_canonicalize_kernel_templates(
    const litenpu_rt_model_t *model,
    uint8_t                  *templates,
    uint32_t                  templates_len);

/*
 * Build a finalized `litenpu_cmd_graph_t` for the single pure-HW coalesced
 * template segment of a pure-HW plan. `relocated_templates` must point at the
 * full relocated TEMPLATES section (`templates_len == loaded.templates_bytes`;
 * writable for kernel-backend width64 plans because the producer strips
 * `OP_SET_BASE` address payloads in place). Returns
 * `LITENPU_ERR_UNSUPPORTED_OP` when the plan is not pure-HW single segment.
 * The built graph starts with a zero handle (a fresh graph is created by the
 * scheduler at submit); the runner-owned graph cache applies any cached handle
 * before submit.
 *
 * Kernel-backend producer wiring: when the device exposes kernel backend ops,
 * every `OP_SET_BASE` template in the segment gets one canonical raw UAPI
 * width64 relocation in `uapi_reloc_buf` (capacity `uapi_reloc_cap`, 0 for
 * non-reloc/base-reg plans), with plan ABS_BASE / BASE_PLUS_OFFSET kind and
 * delta preserved; the template payload is address-free zero. Width32 TILE
 * fields remain as relocated by `lp_binding_apply_relocs` (never re-emitted,
 * so no double translation). Legacy scheduler `graph->relocs` remains empty.
 */
int litenpu_exec_build_hw_graph_cached(
    const litenpu_rt_model_t       *model,
    const uint8_t                  *relocated_templates,
    uint32_t                        templates_len,
    const litenpu_binding_table_t  *bindings,
    lp_reloc_binding_reloc_t       *uapi_reloc_buf,
    uint32_t                        uapi_reloc_cap,
    litenpu_cmd_graph_t            *graph_out);

/*
 * Synchronize host/device boundary workspace ranges derived from the frozen
 * plan's COMPUTE_HW steps in `[step_begin, step_end)` along `dir`
 * (`LITENPU_SYNC_TO_DEV` / `LITENPU_SYNC_FROM_DEV`, or both bits).
 * Range derivation is order/liveness aware across all plan steps, tracking
 * per-storage (root BO + offset, including subview aliases) host/device
 * provenance sequentially:
 *   - TO_DEV covers READ/RW subranges whose latest producer before the HW step
 *     is a non-HW (CPU/layout) WRITE/RW or, for initial INPUT staging when not
 *     pre-synced, the host input copy. A later HW WRITE overwrites/consumes
 *     the host copy and clears stale host-dirty state (no stale host TO_DEV
 *     overwrite after arena reuse); partial overlaps sync only exact host-dirty
 *     subranges. Pure WRITE spans are not pre-cleared and device-internal
 *     intermediate ARENA spans are not synced;
 *   - FROM_DEV covers WRITE/RW spans consumed at a host boundary: OUTPUT-owner
 *     writes and subranges whose latest HW write value is read by a following
 *     non-HW READ/RW before being overwritten by a later CPU or HW write.
 *     Device-internal intermediate ARENA spans never read by the host are not
 *     synced; partial overlaps sync exact needed subranges;
 *   - model-owned immutable slots (weights/epilogue/constants), ONCHIP slots,
 *     unused/zero-size slots are filtered by `litenpu_range_sync_plan_*`;
 *   - all access modes are validated deterministically; ranges are coalesced
 *     by the helper and executed with exact `litenpu_bo_sync_range()` calls
 *     (no whole-workspace or whole-weights sync).
 * COMPUTE_HW steps with an empty `access[]` list fall back conservatively to
 * full INPUT/OUTPUT-owner workspace slots plus prior CPU-written / following
 * CPU-read spans for compatibility with synthetic plans (prior CPU spans are
 * still filtered by current host-dirty provenance so stale host bytes are not
 * copied over newer device data; internal ARENA pre-clears remain avoided).
 * `metrics_out` (optional) receives coalesced/skip/sync metrics; on failure
 * the deterministic first error is propagated and recorded. `sync_state` is
 * the caller's workspace-linked `litenpu_rt_sync_state_t` sidecar pointer; the
 * executor owns no persistent sync cache state and rejects a sidecar that is
 * not linked to `ws`.
 */
int litenpu_exec_sync_workspace_steps(
    const litenpu_rt_model_t       *model,
    const litenpu_rt_workspace_t   *ws,
    litenpu_rt_sync_state_t        *sync_state,
    uint32_t                        step_begin,
    uint32_t                        step_end,
    uint32_t                        dir,
    litenpu_range_sync_metrics_t   *metrics_out);

/* Override-aware variant of the steps sync (direct-IO caller BO slot bindings). */
int litenpu_exec_sync_workspace_steps_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    litenpu_rt_sync_state_t              *sync_state,
    uint32_t                              step_begin,
    uint32_t                              step_end,
    uint32_t                              dir,
    const litenpu_rt_slot_overrides_t    *slot_overrides,
    litenpu_range_sync_metrics_t         *metrics_out);

int litenpu_exec_sync_workspace_ex(
    const litenpu_rt_model_t             *model,
    const litenpu_rt_workspace_t         *ws,
    litenpu_rt_sync_state_t              *sync_state,
    uint32_t                              dir,
    const litenpu_rt_slot_overrides_t    *slot_overrides);

/*
 * Execute the complete serial plan synchronously in declared step order.
 *
 * `relocated_templates` is the runner-prepared (baked or per-run stream)
 * writable copy of the TEMPLATES section patched via
 * `litenpu_rt_workspace_prepare_templates`; `templates_len` is its byte length.
 * `bindings` is the scheduler binding table built via
 * `litenpu_rt_workspace_build_binding_table` (BO refs used for scheduler
 * pinning). `preferred_core` selects the scheduler core (`LITENPU_CORE_ANY`
 * allowed). `timeout_ms == 0` uses the device/default timeout (`5000 ms`).
 *
 * Coherency boundaries:
 *   - before each HW segment submission, that segment's host-boundary workspace
 *     ranges (INPUT and latest host-dirty CPU-produced subranges) are synced
 *     TO_DEV via the coalesced range-sync plan;
 *   - after each HW segment wait, that segment's host-boundary workspace ranges
 *     (OUTPUT and latest device-produced subranges consumed by following CPU
 *     steps) are synced FROM_DEV via the coalesced range-sync plan;
 *   - `LITENPU_EXEC_FLAG_INPUT_PRE_SYNCED` suppresses the duplicate INPUT
 *     TO_DEV range after runner staging already synced the input bytes;
 *   - CPU-only / `FORCE_CPU` plans perform no device sync (host slot pointers
 *     only).
 *
 * `stats_out` (optional) is zeroed on entry and populated only on success.
 */
int litenpu_exec_run_sync(
    litenpu_rt_model_t               *model,
    litenpu_rt_workspace_t           *ws,
    litenpu_rt_sync_state_t          *sync_state,
    const uint8_t                    *relocated_templates,
    uint32_t                          templates_len,
    const litenpu_binding_table_t    *bindings,
    uint32_t                          preferred_core,
    uint32_t                          flags,
    uint32_t                          timeout_ms,
    litenpu_run_stats_t              *stats_out);

int litenpu_exec_run_sync_ex(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_run_stats_t                   *stats_out);

/*
 * Cache-aware synchronous executor used by the production runner. Each contiguous
 * HW segment delegates handle-cache lifecycle to the runner-owned graph cache
 * (`graph_cache_owner` may be NULL for public one-shot `litenpu_exec_run_sync`/
 * `_ex` callers, in which case any kernel graph handle acquired at submit is
 * released after its wait/error so no handle leaks).
 *
 * `_ex` accepts an optional `template_cache` generation tag: when cacheable, a
 * segment whose cached key stamp matches reuses `key` (including `desc_crc32`)
 * without recomputing the descriptor CRC; when `graph_cache_owner == NULL` no
 * key/CRC is computed at all. `litenpu_exec_run_sync_cached` retains the
 * uncached-key behavior (recomputes descriptor CRC when a runner cache is used).
 */
int litenpu_exec_run_sync_cached(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_runner_t                      *graph_cache_owner,
    litenpu_run_stats_t                   *stats_out);

int litenpu_exec_run_sync_cached_ex(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_runner_t                      *graph_cache_owner,
    const litenpu_template_key_cache_t    *template_cache,
    litenpu_run_stats_t                   *stats_out);

/*
 * Hot-path variant accepting a caller snapshot of the immutable model/workspace
 * binding fields (read-only `litenpu_rt_hot_view_t`); avoids redundant accessor
 * calls in the synchronous runner path. `view_hint == NULL` reads the snapshot
 * internally, matching `litenpu_exec_run_sync_cached_ex()`.
 */
int litenpu_exec_run_sync_cached_view(
    litenpu_rt_model_t                    *model,
    litenpu_rt_workspace_t                *ws,
    litenpu_rt_sync_state_t               *sync_state,
    const uint8_t                         *relocated_templates,
    uint32_t                               templates_len,
    const litenpu_binding_table_t         *bindings,
    uint32_t                               preferred_core,
    uint32_t                               flags,
    uint32_t                               timeout_ms,
    const litenpu_rt_slot_overrides_t     *slot_overrides,
    litenpu_runner_t                      *graph_cache_owner,
    const litenpu_template_key_cache_t    *template_cache,
    const litenpu_rt_hot_view_t           *view_hint,
    lp_reloc_binding_reloc_t              *uapi_reloc_buf,
    uint32_t                               uapi_reloc_cap,
    litenpu_run_stats_t                   *stats_out);

/* Optional test-only instrumentation counters (compiled out in production) --------------------- */

#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
extern uint32_t litenpu_test_exec_sync_workspace_steps_calls;
extern uint32_t litenpu_test_exec_sync_cache_hits;
extern uint32_t litenpu_test_exec_sync_cache_misses;
extern uint32_t litenpu_test_exec_sync_first_validation_calls;
extern uint32_t litenpu_test_exec_trk_resolve_access_calls;
extern uint32_t litenpu_test_exec_trk_to_range_calls;
extern uint32_t litenpu_test_exec_trk_from_range_calls;
extern uint32_t litenpu_test_exec_sync_plan_add_slot_calls;
extern uint32_t litenpu_test_runtime_workspace_sync_begin_calls;
extern uint32_t litenpu_test_runtime_stale_full_scans;
extern uint32_t litenpu_test_runtime_slot_bo_ex_calls;
#define LITENPU_TEST_EXEC_SYNC_INC(counter) \
    do { (counter) += 1u; } while (0)
#else
#define LITENPU_TEST_EXEC_SYNC_INC(counter) ((void)0)
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_EXECUTOR_H */
