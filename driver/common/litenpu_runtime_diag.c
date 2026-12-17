/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 MF-14 explicit runtime capability and diagnostic matrix.
 *
 * Pure freestanding C99: caller-owned descriptors/diagnostics, no file-scope
 * mutable state or global tables, no allocator/libc/POSIX calls, no hidden
 * hooks/callbacks, and no 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runtime_diag.h"

/* Named Implementation Constants --------------------------------------------------------------- */

#define RT_DIAG_ZERO                 0u
#define RT_DIAG_ONE                  1u
#define RT_DIAG_RESERVED_KIND_U32    0u
#define RT_DIAG_RESERVED_KIND_PTR    1u
#define RT_DIAG_RESERVED_KIND_U64    2u

/* Freestanding Diagnostic Helpers -------------------------------------------------------------- */

static void rt_diag_copy_str(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;
    size_t limit;

    if (dst == NULL || cap == RT_DIAG_ZERO) {
        return;
    }
    limit = cap - RT_DIAG_ONE;
    if (src != NULL) {
        while (i < limit && src[i] != '\0') {
            dst[i] = src[i];
            i += RT_DIAG_ONE;
        }
    }
    dst[i] = '\0';
}

static void rt_diag_write(
    litenpu_runtime_diag_t      *diag,
    int32_t                      code,
    litenpu_runtime_cap_id_t     capability,
    litenpu_runtime_diag_reason_t reason,
    litenpu_runtime_support_t    support,
    uint32_t                     detail0,
    uint32_t                     detail1,
    uint32_t                     detail2,
    uint32_t                     detail3,
    const char                  *message)
{
    if (diag == NULL) {
        return;
    }
    litenpu_drv_memzero(diag, sizeof(*diag));
    diag->code       = code;
    diag->capability = capability;
    diag->reason     = reason;
    diag->support    = support;
    diag->detail0    = detail0;
    diag->detail1    = detail1;
    diag->detail2    = detail2;
    diag->detail3    = detail3;
    rt_diag_copy_str(diag->message, sizeof(diag->message), message);
}

static void rt_diag_write_valid(
    litenpu_runtime_diag_t  *diag,
    litenpu_runtime_cap_id_t capability,
    litenpu_runtime_support_t support,
    uint32_t                 detail0,
    uint32_t                 detail1,
    uint32_t                 detail2,
    uint32_t                 detail3,
    const char              *message)
{
    rt_diag_write(diag, LITENPU_OK, capability,
                  LITENPU_RUNTIME_DIAG_REASON_VALID, support,
                  detail0, detail1, detail2, detail3, message);
}

/* Capability Descriptor Filling ----------------------------------------------------------------- */

static void rt_cap_set(
    litenpu_runtime_capability_t *out,
    litenpu_runtime_cap_id_t      id,
    litenpu_runtime_support_t     support,
    uint32_t                      flags,
    int32_t                       diagnostic_code,
    const char                   *name,
    const char                   *summary)
{
    litenpu_drv_memzero(out, sizeof(*out));
    out->id              = id;
    out->support         = support;
    out->flags           = flags;
    out->diagnostic_code = diagnostic_code;
    out->name            = name;
    out->summary         = summary;
}

static bool rt_capability_fill(
    litenpu_runtime_cap_id_t      id,
    litenpu_runtime_capability_t *out)
{
    switch (id) {
    case LITENPU_RUNTIME_CAP_BATCH_SYNC:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION |
                   LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT,
                   LITENPU_OK, "batch_sync",
                   "Synchronous multi-item batch executes items in order and aggregates stats; "
                   "kernel-backed pure-HW batches may use bounded W=4 workspace-sliced group "
                   "submission, with serial W=1 fallback otherwise (no parallel/overlap claim).");
        return true;
    case LITENPU_RUNTIME_CAP_BATCH_ASYNC_PURE_HW:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC |
                   LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT,
                   LITENPU_OK, "batch_async_pure_hw",
                   "Pure-HW single-segment batch items use scheduler-fenced async submission; "
                   "kernel paths may submit bounded W=4 workspace-sliced group batches when "
                   "submit_batch_ext/wait_fence_ext exist, with serial W=1 fallback otherwise.");
        return true;
    case LITENPU_RUNTIME_CAP_BATCH_ASYNC_SYNC_FALLBACK:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK |
                   LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM |
                   LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT,
                   LITENPU_OK, "batch_async_sync_fallback",
                   "Non-pure (multi-step/hybrid/layout/CPU-fallback) batch items use the async "
                   "API's synchronous serial fallback; submit completes before return and no "
                   "parallel or overlap behavior is claimed.");
        return true;
    case LITENPU_RUNTIME_CAP_BATCH_FLAG_DMA_COHERENT_IO:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   0u, LITENPU_OK, "batch_flag_dma_coherent_io",
                   "LITENPU_BATCH_FLAG_DMA_COHERENT_IO is accepted and forwarded on runner "
                   "async/BO-batch paths, which skip per-frame external output-BO publish sync "
                   "(TO_DEV) for caller-coherent buffers while preserving required internal "
                   "workspace staging and INPUT/OUTPUT boundary sync; kernel batch BO sync "
                   "remains kernel-managed from binding flags.");
        return true;
    case LITENPU_RUNTIME_CAP_BATCH_FLAG_GROUP_WAIT:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_OPTIONAL_KERNEL_GROUP_PATH |
                   LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION,
                   LITENPU_OK, "batch_flag_group_wait",
                   "LITENPU_BATCH_FLAG_GROUP_WAIT is accepted and mapped deterministically: the "
                   "kernel batch path requests NPU_BATCH_GROUP_FENCE via submit_batch_ext and "
                   "waits once on the returned group fence; the non-kernel/direct path waits "
                   "items serially as one group.");
        return true;
    case LITENPU_RUNTIME_CAP_BATCH_FLAG_SPREAD:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                   LITENPU_ERR_UNSUPPORTED_OP, "batch_flag_spread",
                   "LITENPU_BATCH_FLAG_SPREAD is a reserved/removed bit (UAPI ABI v3 removed "
                   "NPU_BATCH_SPREAD); non-zero SPREAD is rejected deterministically with "
                   "LITENPU_ERR_UNSUPPORTED_OP (kernel UAPI -EOPNOTSUPP), never a silent no-op.");
        return true;
    case LITENPU_RUNTIME_CAP_BATCH_UNKNOWN_FLAGS_REJECT:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                   LITENPU_ERR_INVALID_ARG, "batch_unknown_flags_reject",
                   "Unknown or reserved batch flag bits are rejected deterministically with "
                   "LITENPU_ERR_INVALID_ARG (kernel UAPI -EINVAL) before any execution mutation.");
        return true;
    case LITENPU_RUNTIME_CAP_ASYNC_PURE_HW_SINGLE_SEG:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC |
                   LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION |
                   LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM,
                   LITENPU_OK, "async_pure_hw_single_seg",
                   "Pure-HW single-segment plans submit real scheduler-fenced async jobs with "
                   "poll/wait; each core still executes one in-order CommandRing with no "
                   "intra-core overlap or preemption.");
        return true;
    case LITENPU_RUNTIME_CAP_ASYNC_MULTI_STEP_HYBRID_SYNC_FALLBACK:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK |
                   LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM,
                   LITENPU_OK, "async_multi_step_hybrid_sync_fallback",
                   "Multi-step, hybrid, layout-only, or CPU-fallback plans do not submit "
                   "hardware async work; run_async executes a synchronous completion fallback "
                   "and poll/wait report the saved result (no parallel/overlap claim).");
        return true;
    case LITENPU_RUNTIME_CAP_ASYNC_TIMEOUT_KEEPS_PENDING:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC,
                   LITENPU_ERR_HAL_TIMEOUT, "async_timeout_keeps_pending",
                   "A wait timeout returns LITENPU_ERR_HAL_TIMEOUT while keeping the pure-HW "
                   "async job pending, the context busy, and BO pins held until completion, "
                   "deferred cancellation, or reset.");
        return true;
    case LITENPU_RUNTIME_CAP_ASYNC_DEFERRED_CANCEL:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC,
                   LITENPU_OK, "async_deferred_cancel",
                   "Queued/deferred (not ring-committed) async jobs can be cancelled; cancel "
                   "removes them deterministically, retires non-success completion, and "
                   "releases BO pins.");
        return true;
    case LITENPU_RUNTIME_CAP_ASYNC_INFLIGHT_CANCEL_UNSUPPORTED:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_NO_PREEMPTION |
                   LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                   LITENPU_ERR_BUSY, "async_inflight_cancel_unsupported",
                   "In-flight/ring-committed async jobs cannot be selectively cancelled on "
                   "ABI v3; cancel returns LITENPU_ERR_BUSY deterministically (no silent success).");
        return true;
    case LITENPU_RUNTIME_CAP_MULTI_CONTEXT_CONCURRENT:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_PER_CONTEXT_WORKSPACE |
                   LITENPU_RUNTIME_CAP_FLAG_SHARED_MODEL_BOS,
                   LITENPU_OK, "multi_context_concurrent",
                   "Distinct litenpu_context_t instances on one immutable model may run "
                   "concurrently from separate callers/threads; each context is caller-serialized.");
        return true;
    case LITENPU_RUNTIME_CAP_MULTI_CONTEXT_SHARED_MODEL_BOS:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_SHARED_MODEL_BOS,
                   LITENPU_OK, "multi_context_shared_model_bos",
                   "Model-owned weight/epilogue/constant BOs are immutable and shared read-only "
                   "across contexts without per-context duplication.");
        return true;
    case LITENPU_RUNTIME_CAP_MULTI_CONTEXT_ISOLATED_WORKSPACE:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_PER_CONTEXT_WORKSPACE,
                   LITENPU_OK, "multi_context_isolated_workspace",
                   "Each context owns isolated input/arena/output workspace BOs plus staging "
                   "and admission state; concurrent contexts never alias executable workspace.");
        return true;
    case LITENPU_RUNTIME_CAP_MULTI_CONTEXT_SAME_CTX_BUSY:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                   LITENPU_ERR_BUSY, "multi_context_same_ctx_busy",
                   "A concurrent or overlapping submission on the same context is rejected "
                   "atomically with LITENPU_ERR_BUSY before mutation (no implicit queueing or "
                   "silent serialization).");
        return true;
    case LITENPU_RUNTIME_CAP_MULTI_CORE_PLACEMENT:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION |
                   LITENPU_RUNTIME_CAP_FLAG_NO_PREEMPTION |
                   LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY,
                   LITENPU_OK, "multi_core_placement",
                   "Independent replicated cores execute one in-order CommandRing each; real "
                   "parallelism is across cores only, with no intra-core overlap or preemption.");
        return true;
    case LITENPU_RUNTIME_CAP_PREFERRED_CORE_SELECTION:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY,
                   LITENPU_OK, "preferred_core_selection",
                   "An explicit preferred_core selects that compatible core at model/workspace "
                   "creation; out-of-range or incompatible selections are rejected deterministically.");
        return true;
    case LITENPU_RUNTIME_CAP_CORE_ANY_SELECTION:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY |
                   LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION,
                   LITENPU_OK, "core_any_selection",
                   "LITENPU_CORE_ANY selects deterministically: scheduler placement is "
                   "load-balanced with round-robin tie-break; context workspace inherits the "
                   "model-selected core and does not migrate per run.");
        return true;
    case LITENPU_RUNTIME_CAP_ONCHIP_CORE_AFFINITY:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY,
                   LITENPU_OK, "onchip_core_affinity",
                   "Model ONCHIP requirements are checked against core capacity; workspace "
                   "admission reserves slot/extra ONCHIP BOs cumulatively per core through "
                   "the BO on-chip allocator on the selected affine core with no migration. "
                   "Mixed ONCHIP/DDR slots and model-owned ONCHIP are deterministic rejects; "
                   "kernel space-7 binding is not implemented and is not claimed.");
        return true;
    case LITENPU_RUNTIME_CAP_FALLBACK_AUTO_CPU:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_GENUINE_CPU_OPERATOR_GATE,
                   LITENPU_OK, "fallback_auto_cpu",
                   "AUTO_CPU executes COMPUTE_HW steps on hardware and genuine COMPUTE_CPU "
                   "operator fallback steps on host CPU in declared order; layout steps run on "
                   "the host path.");
        return true;
    case LITENPU_RUNTIME_CAP_FALLBACK_FORCE_CPU:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                   LITENPU_RUNTIME_CAP_FLAG_DIAGNOSTIC_CPU_ONLY |
                   LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM,
                   LITENPU_OK, "fallback_force_cpu",
                   "FORCE_CPU is a diagnostic policy executing every declared step through the "
                   "host CPU OpRecord path with hw_cycles=0 (no hardware acceleration or overlap).");
        return true;
    case LITENPU_RUNTIME_CAP_FALLBACK_DISABLED_CPU_OPERATOR_REJECT:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_GENUINE_CPU_OPERATOR_GATE |
                   LITENPU_RUNTIME_CAP_FLAG_LAYOUT_ONLY_ALLOWED,
                   LITENPU_ERR_HW_CAPS_MISMATCH, "fallback_disabled_cpu_operator_reject",
                   "DISABLED rejects plans containing genuine COMPUTE_CPU operator fallback "
                   "layers with LITENPU_ERR_HW_CAPS_MISMATCH; plans with zero CPU operator "
                   "layers remain admissible.");
        return true;
    case LITENPU_RUNTIME_CAP_FALLBACK_LAYOUT_ONLY_STEPS_ALLOWED:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_LAYOUT_ONLY_ALLOWED,
                   LITENPU_OK, "fallback_layout_only_steps_allowed",
                   "Frozen layout-only steps (COPY_STRIDED/PAD_TAIL/TRANSPOSE/QUANTIZE/"
                   "DEQUANTIZE/SYNC_RANGE) are allowed under DISABLED and execute on the host "
                   "path in declared order; they still disqualify the pure-HW async fast path.");
        return true;
    case LITENPU_RUNTIME_CAP_EXTERNAL_FEEDER_STREAMING:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                   LITENPU_ERR_UNSUPPORTED_OP, "external_feeder_streaming",
                   "External feeder streaming is not implemented/provided by this runtime; an "
                   "explicit request is rejected/diagnosed with LITENPU_ERR_UNSUPPORTED_OP and "
                   "is never a silent no-op.");
        return true;
    case LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT:
        rt_cap_set(out, id,
                   LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                   LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                   LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                   LITENPU_ERR_INVALID_ARG, "reserved_config_reject",
                   "Non-zero reserved litenpu_context_cfg_t fields are unsupported and rejected "
                   "deterministically with LITENPU_ERR_INVALID_ARG before allocation.");
        return true;
    default:
        return false;
    }
}

/* Public Matrix Accessors ---------------------------------------------------------------------- */

uint32_t litenpu_runtime_capability_count(void)
{
    return (uint32_t)LITENPU_RUNTIME_CAP_COUNT;
}

int litenpu_runtime_capability_get(
    litenpu_runtime_cap_id_t      id,
    litenpu_runtime_capability_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (!rt_capability_fill(id, out)) {
        out->id = LITENPU_RUNTIME_CAP_NONE;
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

const char *litenpu_runtime_capability_id_name(litenpu_runtime_cap_id_t id)
{
    litenpu_runtime_capability_t cap;

    if (id == LITENPU_RUNTIME_CAP_NONE) {
        return "none";
    }
    if (id < (litenpu_runtime_cap_id_t)0 || id >= LITENPU_RUNTIME_CAP_COUNT) {
        return "invalid";
    }
    litenpu_drv_memzero(&cap, sizeof(cap));
    if (!rt_capability_fill(id, &cap) || cap.name == NULL) {
        return "invalid";
    }
    return cap.name;
}

const char *litenpu_runtime_support_name(litenpu_runtime_support_t support)
{
    switch (support) {
    case LITENPU_RUNTIME_SUPPORT_SUPPORTED:
        return "supported";
    case LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS:
        return "supported_with_limitations";
    case LITENPU_RUNTIME_SUPPORT_UNSUPPORTED:
        return "unsupported";
    case LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED:
        return "reserved_rejected";
    default:
        return "unknown";
    }
}

const char *litenpu_runtime_diag_reason_name(litenpu_runtime_diag_reason_t reason)
{
    switch (reason) {
    case LITENPU_RUNTIME_DIAG_REASON_NONE:
        return "none";
    case LITENPU_RUNTIME_DIAG_REASON_VALID:
        return "valid";
    case LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG:
        return "reserved_context_cfg";
    case LITENPU_RUNTIME_DIAG_REASON_INVALID_FALLBACK_POLICY:
        return "invalid_fallback_policy";
    case LITENPU_RUNTIME_DIAG_REASON_INVALID_PREFERRED_CORE:
        return "invalid_preferred_core";
    case LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_BATCH_FLAG:
        return "unknown_batch_flag";
    case LITENPU_RUNTIME_DIAG_REASON_BATCH_SPREAD_UNSUPPORTED:
        return "batch_spread_unsupported";
    case LITENPU_RUNTIME_DIAG_REASON_CPU_FALLBACK_DISABLED:
        return "cpu_fallback_disabled";
    case LITENPU_RUNTIME_DIAG_REASON_LAYOUT_ONLY_ALLOWED:
        return "layout_only_allowed";
    case LITENPU_RUNTIME_DIAG_REASON_ASYNC_PURE_HW:
        return "async_pure_hw";
    case LITENPU_RUNTIME_DIAG_REASON_ASYNC_SYNC_FALLBACK:
        return "async_sync_fallback";
    case LITENPU_RUNTIME_DIAG_REASON_EXTERNAL_FEEDER_UNSUPPORTED:
        return "external_feeder_unsupported";
    case LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_FEATURE_REQUEST:
        return "unknown_feature_request";
    case LITENPU_RUNTIME_DIAG_REASON_NULL_ARG:
        return "null_arg";
    default:
        return "unknown";
    }
}

/* Diagnostic Lifecycle ------------------------------------------------------------------------- */

int litenpu_runtime_diag_init(litenpu_runtime_diag_t *diag)
{
    if (diag == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rt_diag_write(diag, LITENPU_OK, LITENPU_RUNTIME_CAP_NONE,
                  LITENPU_RUNTIME_DIAG_REASON_NONE,
                  LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                  0u, 0u, 0u, 0u, "");
    return LITENPU_OK;
}

void litenpu_runtime_diag_clear(litenpu_runtime_diag_t *diag)
{
    if (diag == NULL) {
        return;
    }
    rt_diag_write(diag, LITENPU_OK, LITENPU_RUNTIME_CAP_NONE,
                  LITENPU_RUNTIME_DIAG_REASON_NONE,
                  LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                  0u, 0u, 0u, 0u, "");
}

/* Deterministic Validation --------------------------------------------------------------------- */

static bool rt_fallback_policy_valid(int fallback_policy)
{
    return fallback_policy == (int)LITENPU_FALLBACK_AUTO_CPU ||
           fallback_policy == (int)LITENPU_FALLBACK_DISABLED ||
           fallback_policy == (int)LITENPU_FALLBACK_FORCE_CPU;
}

int litenpu_runtime_validate_context_cfg(
    const litenpu_context_cfg_t *cfg,
    uint32_t                     num_cores,
    litenpu_runtime_diag_t      *diag)
{
    uint32_t i;

    if (cfg == NULL) {
        rt_diag_write_valid(diag, LITENPU_RUNTIME_CAP_NONE,
                            LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                            0u, num_cores, 0u, 0u,
                            "NULL context config selects valid defaults.");
        return LITENPU_OK;
    }
    if (cfg->_reserved_u32 != 0u) {
        rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                      LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                      LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
                      LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                      RT_DIAG_RESERVED_KIND_U32, 0u, cfg->_reserved_u32, 0u,
                      "Reserved context config field _reserved_u32 is unsupported and must be zero.");
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < (uint32_t)LITENPU_CONTEXT_CFG_RESERVED_PTRS; ++i) {
        if (cfg->_reserved_ptrs[i] != NULL) {
            rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                          LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                          LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
                          LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                          RT_DIAG_RESERVED_KIND_PTR, i, 0u, 0u,
                          "Reserved context config pointer slot is unsupported and must be NULL.");
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    for (i = 0u; i < (uint32_t)LITENPU_CONTEXT_CFG_RESERVED_U64S; ++i) {
        if (cfg->_reserved_u64s[i] != 0ULL) {
            rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                          LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                          LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
                          LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                          RT_DIAG_RESERVED_KIND_U64, i, 0u, 0u,
                          "Reserved context config u64 slot is unsupported and must be zero.");
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    if (!rt_fallback_policy_valid((int)cfg->fallback_policy)) {
        rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                      LITENPU_RUNTIME_CAP_NONE,
                      LITENPU_RUNTIME_DIAG_REASON_INVALID_FALLBACK_POLICY,
                      LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                      (uint32_t)(int)cfg->fallback_policy, 0u, 0u, 0u,
                      "Unsupported context fallback_policy value.");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg->preferred_core != (uint32_t)LITENPU_CORE_ANY &&
        (num_cores == 0u || cfg->preferred_core >= num_cores)) {
        rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                      LITENPU_RUNTIME_CAP_PREFERRED_CORE_SELECTION,
                      LITENPU_RUNTIME_DIAG_REASON_INVALID_PREFERRED_CORE,
                      LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                      cfg->preferred_core, num_cores, 0u, 0u,
                      "preferred_core is out of range for this device.");
        return LITENPU_ERR_INVALID_ARG;
    }
    rt_diag_write_valid(diag, LITENPU_RUNTIME_CAP_NONE,
                        LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                        cfg->preferred_core, num_cores, 0u, 0u,
                        "Context configuration is valid.");
    return LITENPU_OK;
}

int litenpu_runtime_validate_batch_flags(
    uint32_t                 flags,
    uint32_t                *accepted_flags_out,
    litenpu_runtime_diag_t  *diag)
{
    /* SPREAD bit is reserved/removed (UAPI v3) and explicitly rejected below. */
    const uint32_t known_mask =
        (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
        (uint32_t)LITENPU_BATCH_FLAG_SPREAD |
        (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT;
    const uint32_t accepted_mask =
        (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
        (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT;

    if (accepted_flags_out != NULL) {
        *accepted_flags_out = 0u;
    }
    if ((flags & ~known_mask) != 0u) {
        rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                      LITENPU_RUNTIME_CAP_BATCH_UNKNOWN_FLAGS_REJECT,
                      LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_BATCH_FLAG,
                      LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                      flags, flags & ~known_mask, 0u, 0u,
                      "Reserved or unknown batch flag bits are unsupported.");
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((flags & (uint32_t)LITENPU_BATCH_FLAG_SPREAD) != 0u) {
        rt_diag_write(diag, LITENPU_ERR_UNSUPPORTED_OP,
                      LITENPU_RUNTIME_CAP_BATCH_FLAG_SPREAD,
                      LITENPU_RUNTIME_DIAG_REASON_BATCH_SPREAD_UNSUPPORTED,
                      LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                      flags, (uint32_t)LITENPU_BATCH_FLAG_SPREAD, 0u, 0u,
                      "LITENPU_BATCH_FLAG_SPREAD is reserved/removed (UAPI v3); rejected.");
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (accepted_flags_out != NULL) {
        *accepted_flags_out = flags & accepted_mask;
    }
    rt_diag_write_valid(diag,
                        ((flags & (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT) != 0u)
                            ? LITENPU_RUNTIME_CAP_BATCH_FLAG_GROUP_WAIT
                            : (((flags & (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO) != 0u)
                                   ? LITENPU_RUNTIME_CAP_BATCH_FLAG_DMA_COHERENT_IO
                                   : LITENPU_RUNTIME_CAP_BATCH_SYNC),
                        LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                        flags, flags & accepted_mask, 0u, 0u,
                        "Batch flags are supported; DMA_COHERENT_IO skips external output-BO "
                        "publish sync on supported runner async/BO-batch paths while internal "
                        "workspace boundary sync remains required; GROUP_WAIT maps to the kernel "
                        "group fence wait or serial group wait on direct paths.");
    return LITENPU_OK;
}

int litenpu_runtime_validate_fallback_policy(
    int                            fallback_policy,
    const litenpu_exec_plan_info_t *plan,
    litenpu_runtime_diag_t        *diag)
{
    uint32_t hw_layers = (plan != NULL) ? plan->hw_layers : 0u;
    uint32_t cpu_layers = (plan != NULL) ? plan->cpu_fallback_layers : 0u;
    uint32_t layout_layers = (plan != NULL) ? plan->layout_layers : 0u;

    if (!rt_fallback_policy_valid(fallback_policy)) {
        rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                      LITENPU_RUNTIME_CAP_NONE,
                      LITENPU_RUNTIME_DIAG_REASON_INVALID_FALLBACK_POLICY,
                      LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                      (uint32_t)fallback_policy, hw_layers, cpu_layers, layout_layers,
                      "Unsupported fallback policy value.");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (fallback_policy == (int)LITENPU_FALLBACK_DISABLED) {
        if (plan != NULL && cpu_layers > 0u) {
            rt_diag_write(diag, LITENPU_ERR_HW_CAPS_MISMATCH,
                          LITENPU_RUNTIME_CAP_FALLBACK_DISABLED_CPU_OPERATOR_REJECT,
                          LITENPU_RUNTIME_DIAG_REASON_CPU_FALLBACK_DISABLED,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          hw_layers, cpu_layers, layout_layers, 0u,
                          "LITENPU_FALLBACK_DISABLED rejects genuine CPU operator fallback "
                          "layers (COMPUTE_CPU); layout-only steps remain allowed.");
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
        if (plan != NULL && layout_layers > 0u) {
            rt_diag_write(diag, LITENPU_OK,
                          LITENPU_RUNTIME_CAP_FALLBACK_LAYOUT_ONLY_STEPS_ALLOWED,
                          LITENPU_RUNTIME_DIAG_REASON_LAYOUT_ONLY_ALLOWED,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          hw_layers, cpu_layers, layout_layers, 0u,
                          "Layout-only plan steps are allowed under LITENPU_FALLBACK_DISABLED "
                          "(no genuine CPU operator fallback layers).");
            return LITENPU_OK;
        }
        rt_diag_write_valid(diag,
                            LITENPU_RUNTIME_CAP_FALLBACK_DISABLED_CPU_OPERATOR_REJECT,
                            LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                            hw_layers, cpu_layers, layout_layers, 0u,
                            "LITENPU_FALLBACK_DISABLED policy is admissible: no genuine CPU "
                            "operator fallback layers are present.");
        return LITENPU_OK;
    }
    if (fallback_policy == (int)LITENPU_FALLBACK_FORCE_CPU) {
        rt_diag_write_valid(diag, LITENPU_RUNTIME_CAP_FALLBACK_FORCE_CPU,
                            LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                            hw_layers, cpu_layers, layout_layers, 0u,
                            "FORCE_CPU executes every step on host CPU (hw_cycles=0); "
                            "diagnostic mode without hardware acceleration.");
        return LITENPU_OK;
    }
    rt_diag_write_valid(diag, LITENPU_RUNTIME_CAP_FALLBACK_AUTO_CPU,
                        LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                        hw_layers, cpu_layers, layout_layers, 0u,
                        "AUTO_CPU executes hardware steps on NPU and genuine CPU operator steps "
                        "on host CPU in declared order.");
    return LITENPU_OK;
}

int litenpu_runtime_diagnose_plan(
    const litenpu_exec_plan_info_t *plan,
    int                            fallback_policy,
    litenpu_runtime_diag_t        *diag)
{
    int rc;

    if (plan == NULL) {
        rt_diag_write(diag, LITENPU_ERR_NULL_PTR, LITENPU_RUNTIME_CAP_NONE,
                      LITENPU_RUNTIME_DIAG_REASON_NULL_ARG,
                      LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                      0u, 0u, 0u, 0u,
                      "NULL plan info in runtime plan diagnostic.");
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_runtime_validate_fallback_policy(fallback_policy, plan, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (plan->pure_hw_single_seg) {
        rt_diag_write(diag, LITENPU_OK,
                      LITENPU_RUNTIME_CAP_ASYNC_PURE_HW_SINGLE_SEG,
                      LITENPU_RUNTIME_DIAG_REASON_ASYNC_PURE_HW,
                      LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                      plan->hw_layers, plan->cpu_fallback_layers,
                      plan->layout_layers, plan->hw_segments,
                      "Plan is pure-HW single-segment: async handles use scheduler-fenced "
                      "hardware submission on one in-order CommandRing (no intra-core overlap).");
        return LITENPU_OK;
    }
    rt_diag_write(diag, LITENPU_OK,
                  LITENPU_RUNTIME_CAP_ASYNC_MULTI_STEP_HYBRID_SYNC_FALLBACK,
                  LITENPU_RUNTIME_DIAG_REASON_ASYNC_SYNC_FALLBACK,
                  LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                  plan->hw_layers, plan->cpu_fallback_layers,
                  plan->layout_layers, plan->hw_segments,
                  "Non-pure plan uses synchronized async fallback: run_async completes before "
                  "return, poll reports DONE, and no parallel or overlap behavior is claimed.");
    return LITENPU_OK;
}

int litenpu_runtime_feature_request_check(
    litenpu_runtime_feature_request_t request,
    litenpu_runtime_diag_t           *diag)
{
    if ((int)request < (int)LITENPU_RUNTIME_FEATURE_REQUEST_NONE ||
        (int)request >= (int)LITENPU_RUNTIME_FEATURE_REQUEST_COUNT) {
        rt_diag_write(diag, LITENPU_ERR_INVALID_ARG,
                      LITENPU_RUNTIME_CAP_NONE,
                      LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_FEATURE_REQUEST,
                      LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                      (uint32_t)(int)request, 0u, 0u, 0u,
                      "Unknown runtime extension feature request is rejected.");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (request == LITENPU_RUNTIME_FEATURE_REQUEST_NONE) {
        rt_diag_write_valid(diag, LITENPU_RUNTIME_CAP_NONE,
                            LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                            0u, 0u, 0u, 0u,
                            "No runtime extension feature requested.");
        return LITENPU_OK;
    }
    rt_diag_write(diag, LITENPU_ERR_UNSUPPORTED_OP,
                  LITENPU_RUNTIME_CAP_EXTERNAL_FEEDER_STREAMING,
                  LITENPU_RUNTIME_DIAG_REASON_EXTERNAL_FEEDER_UNSUPPORTED,
                  LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                  (uint32_t)(int)request, 0u, 0u, 0u,
                  "External feeder streaming is unsupported/not provided; explicit request is "
                  "rejected with LITENPU_ERR_UNSUPPORTED_OP (no silent no-op).");
    return LITENPU_ERR_UNSUPPORTED_OP;
}
