/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 MF-14 explicit runtime capability and diagnostic matrix.
 *
 * This module is a pure freestanding description and validation surface:
 *   - caller-owned descriptors/diagnostics, no mutable global state, no
 *     allocator/libc/POSIX calls, no weak hooks, no dynamic callbacks;
 *   - closed enums and named flag/diagnostic constants (no raw magic numbers);
 *   - truthful support/limitation descriptions for batch sync/async paths,
 *     async pure-HW fast path vs hybrid/multi-step synchronized fallback,
 *     timeout/cancel semantics, multi-context concurrency and same-context BUSY,
 *     multi-core placement/preferred_core/CORE_ANY/per-core on-chip affinity
 *     (cumulative workspace reservation via the BO on-chip allocator; mixed
 *     ONCHIP/DDR and model-owned ONCHIP are deterministic rejects; kernel
 *     space-7 binding is not implemented and is not claimed), host CPU
 *     fallback policies (AUTO/FORCE/DISABLED + layout-only steps), reserved
 *     configuration/flag rejection, and explicitly unsupported external feeder
 *     streaming requests (deterministic rejection, never a silent no-op).
 *
 * The public context API uses the validation helpers in this module for early
 * deterministic reserved-config and batch-flag diagnostics while preserving
 * the frozen public ABI and existing error/negative behavior.
 */

#ifndef LITENPU_DRV_RUNTIME_DIAG_H
#define LITENPU_DRV_RUNTIME_DIAG_H

#include "litenpu_types.h"

#include "litenpu_context.h"
#include "litenpu_executor.h"
#include "litenpu_hw_regs.h"
#include "litenpu_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Static Diagnostic Buffer Capacity ------------------------------------------------------------ */

#define LITENPU_RUNTIME_DIAG_MSG_CAP 160u

/* Runtime Capability Matrix Identifiers -------------------------------------------------------- */

typedef enum {
    LITENPU_RUNTIME_CAP_NONE = -1,
    LITENPU_RUNTIME_CAP_BATCH_SYNC = 0,
    LITENPU_RUNTIME_CAP_BATCH_ASYNC_PURE_HW,
    LITENPU_RUNTIME_CAP_BATCH_ASYNC_SYNC_FALLBACK,
    LITENPU_RUNTIME_CAP_BATCH_FLAG_DMA_COHERENT_IO,
    LITENPU_RUNTIME_CAP_BATCH_FLAG_GROUP_WAIT,
    LITENPU_RUNTIME_CAP_BATCH_FLAG_SPREAD,
    LITENPU_RUNTIME_CAP_BATCH_UNKNOWN_FLAGS_REJECT,
    LITENPU_RUNTIME_CAP_ASYNC_PURE_HW_SINGLE_SEG,
    LITENPU_RUNTIME_CAP_ASYNC_MULTI_STEP_HYBRID_SYNC_FALLBACK,
    LITENPU_RUNTIME_CAP_ASYNC_TIMEOUT_KEEPS_PENDING,
    LITENPU_RUNTIME_CAP_ASYNC_DEFERRED_CANCEL,
    LITENPU_RUNTIME_CAP_ASYNC_INFLIGHT_CANCEL_UNSUPPORTED,
    LITENPU_RUNTIME_CAP_MULTI_CONTEXT_CONCURRENT,
    LITENPU_RUNTIME_CAP_MULTI_CONTEXT_SHARED_MODEL_BOS,
    LITENPU_RUNTIME_CAP_MULTI_CONTEXT_ISOLATED_WORKSPACE,
    LITENPU_RUNTIME_CAP_MULTI_CONTEXT_SAME_CTX_BUSY,
    LITENPU_RUNTIME_CAP_MULTI_CORE_PLACEMENT,
    LITENPU_RUNTIME_CAP_PREFERRED_CORE_SELECTION,
    LITENPU_RUNTIME_CAP_CORE_ANY_SELECTION,
    LITENPU_RUNTIME_CAP_ONCHIP_CORE_AFFINITY,
    LITENPU_RUNTIME_CAP_FALLBACK_AUTO_CPU,
    LITENPU_RUNTIME_CAP_FALLBACK_FORCE_CPU,
    LITENPU_RUNTIME_CAP_FALLBACK_DISABLED_CPU_OPERATOR_REJECT,
    LITENPU_RUNTIME_CAP_FALLBACK_LAYOUT_ONLY_STEPS_ALLOWED,
    LITENPU_RUNTIME_CAP_EXTERNAL_FEEDER_STREAMING,
    LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
    LITENPU_RUNTIME_CAP_COUNT
} litenpu_runtime_cap_id_t;

/* Runtime Support Classification --------------------------------------------------------------- */

typedef enum {
    LITENPU_RUNTIME_SUPPORT_SUPPORTED = 0,
    LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS = 1,
    LITENPU_RUNTIME_SUPPORT_UNSUPPORTED = 2,
    LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED = 3,
    LITENPU_RUNTIME_SUPPORT_COUNT
} litenpu_runtime_support_t;

/* Capability Limitation / Guarantee Flags ------------------------------------------------------ */

#define LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK   (1u << 0)
#define LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM (1u << 1)
#define LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT    (1u << 2)
#define LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP          (1u << 3)
#define LITENPU_RUNTIME_CAP_FLAG_PER_CONTEXT_WORKSPACE   (1u << 4)
#define LITENPU_RUNTIME_CAP_FLAG_SHARED_MODEL_BOS        (1u << 5)
#define LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT   (1u << 6)
#define LITENPU_RUNTIME_CAP_FLAG_NO_PREEMPTION           (1u << 7)
#define LITENPU_RUNTIME_CAP_FLAG_LAYOUT_ONLY_ALLOWED     (1u << 8)
#define LITENPU_RUNTIME_CAP_FLAG_GENUINE_CPU_OPERATOR_GATE (1u << 9)
#define LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY       (1u << 10)
#define LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION   (1u << 11)
#define LITENPU_RUNTIME_CAP_FLAG_OPTIONAL_KERNEL_GROUP_PATH (1u << 12)
#define LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC   (1u << 13)
#define LITENPU_RUNTIME_CAP_FLAG_DIAGNOSTIC_CPU_ONLY     (1u << 14)

#define LITENPU_RUNTIME_CAP_FLAG_ALL ( \
    LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK | \
    LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM | \
    LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT | \
    LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP | \
    LITENPU_RUNTIME_CAP_FLAG_PER_CONTEXT_WORKSPACE | \
    LITENPU_RUNTIME_CAP_FLAG_SHARED_MODEL_BOS | \
    LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT | \
    LITENPU_RUNTIME_CAP_FLAG_NO_PREEMPTION | \
    LITENPU_RUNTIME_CAP_FLAG_LAYOUT_ONLY_ALLOWED | \
    LITENPU_RUNTIME_CAP_FLAG_GENUINE_CPU_OPERATOR_GATE | \
    LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY | \
    LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION | \
    LITENPU_RUNTIME_CAP_FLAG_OPTIONAL_KERNEL_GROUP_PATH | \
    LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC | \
    LITENPU_RUNTIME_CAP_FLAG_DIAGNOSTIC_CPU_ONLY)

/* Capability Descriptor (Caller-Owned Copy; Strings Are Read-Only Literals) -------------------- */

typedef struct {
    litenpu_runtime_cap_id_t  id;
    litenpu_runtime_support_t support;
    uint32_t                  flags;            /* LITENPU_RUNTIME_CAP_FLAG_* */
    int32_t                   diagnostic_code;  /* Expected/associated LITENPU_ERR_* or LITENPU_OK */
    const char               *name;             /* Stable diagnostic identifier */
    const char               *summary;          /* Truthful behavior/limitation description */
} litenpu_runtime_capability_t;

/* Structured Diagnostic Record ----------------------------------------------------------------- */

typedef enum {
    LITENPU_RUNTIME_DIAG_REASON_NONE = 0,
    LITENPU_RUNTIME_DIAG_REASON_VALID,
    LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
    LITENPU_RUNTIME_DIAG_REASON_INVALID_FALLBACK_POLICY,
    LITENPU_RUNTIME_DIAG_REASON_INVALID_PREFERRED_CORE,
    LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_BATCH_FLAG,
    LITENPU_RUNTIME_DIAG_REASON_BATCH_SPREAD_UNSUPPORTED,
    LITENPU_RUNTIME_DIAG_REASON_CPU_FALLBACK_DISABLED,
    LITENPU_RUNTIME_DIAG_REASON_LAYOUT_ONLY_ALLOWED,
    LITENPU_RUNTIME_DIAG_REASON_ASYNC_PURE_HW,
    LITENPU_RUNTIME_DIAG_REASON_ASYNC_SYNC_FALLBACK,
    LITENPU_RUNTIME_DIAG_REASON_EXTERNAL_FEEDER_UNSUPPORTED,
    LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_FEATURE_REQUEST,
    LITENPU_RUNTIME_DIAG_REASON_NULL_ARG,
    LITENPU_RUNTIME_DIAG_REASON_COUNT
} litenpu_runtime_diag_reason_t;

typedef struct {
    int32_t                            code;        /* LITENPU_OK or deterministic negative code */
    litenpu_runtime_cap_id_t           capability;  /* Related matrix entry or CAP_NONE */
    litenpu_runtime_diag_reason_t      reason;      /* Closed diagnostic reason */
    litenpu_runtime_support_t          support;     /* Matrix support classification */
    uint32_t                           detail0;     /* Reason-specific detail (e.g. layers/flags) */
    uint32_t                           detail1;     /* Reason-specific detail (e.g. counts) */
    uint32_t                           detail2;     /* Reason-specific detail */
    uint32_t                           detail3;     /* Reason-specific detail */
    char                               message[LITENPU_RUNTIME_DIAG_MSG_CAP];
} litenpu_runtime_diag_t;

/* Explicit Feature/Extension Request Matrix ---------------------------------------------------- */

typedef enum {
    LITENPU_RUNTIME_FEATURE_REQUEST_NONE = 0,
    LITENPU_RUNTIME_FEATURE_REQUEST_EXTERNAL_FEEDER_STREAMING = 1,
    LITENPU_RUNTIME_FEATURE_REQUEST_COUNT
} litenpu_runtime_feature_request_t;

/* Capability Matrix Query Helpers -------------------------------------------------------------- */

uint32_t litenpu_runtime_capability_count(void);
int      litenpu_runtime_capability_get(
    litenpu_runtime_cap_id_t      id,
    litenpu_runtime_capability_t *out);
const char *litenpu_runtime_capability_id_name(litenpu_runtime_cap_id_t id);
const char *litenpu_runtime_support_name(litenpu_runtime_support_t support);
const char *litenpu_runtime_diag_reason_name(litenpu_runtime_diag_reason_t reason);

static inline bool litenpu_runtime_support_is_available(
    litenpu_runtime_support_t support)
{
    return support == LITENPU_RUNTIME_SUPPORT_SUPPORTED ||
           support == LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS;
}

/* Diagnostic Lifecycle ------------------------------------------------------------------------- */

/* Initializes/clears a caller-owned diagnostic record. Returns NULL_PTR for NULL. */
int  litenpu_runtime_diag_init(litenpu_runtime_diag_t *diag);
void litenpu_runtime_diag_clear(litenpu_runtime_diag_t *diag);

/* Deterministic Validation / Diagnostics ------------------------------------------------------- */

/*
 * Validate `litenpu_context_cfg_t` before context allocation:
 *   - `cfg == NULL` is valid (defaults);
 *   - non-zero `_reserved_u32`, `_reserved_ptrs[]`, or `_reserved_u64s[]` ->
 *     LITENPU_ERR_INVALID_ARG + RESERVED_CONTEXT_CFG (no silent ignore);
 *   - invalid fallback policy enum -> INVALID_ARG + INVALID_FALLBACK_POLICY;
 *   - `preferred_core` != CORE_ANY and >= `num_cores` (or num_cores == 0) ->
 *     INVALID_ARG + INVALID_PREFERRED_CORE.
 * `diag` is optional and is always reinitialized on return.
 */
int litenpu_runtime_validate_context_cfg(
    const litenpu_context_cfg_t *cfg,
    uint32_t                     num_cores,
    litenpu_runtime_diag_t      *diag);

/*
 * Validate batch flags (`LITENPU_BATCH_FLAG_*`) deterministically:
 *   - unknown/reserved bits -> INVALID_ARG + UNKNOWN_BATCH_FLAG
 *     (precedence before SPREAD, matching the session and kernel UAPI order);
 *   - LITENPU_BATCH_FLAG_SPREAD (reserved/removed bit, UAPI v3 removed
 *     NPU_BATCH_SPREAD) -> UNSUPPORTED_OP + BATCH_SPREAD_UNSUPPORTED;
 *   - DMA_COHERENT_IO and GROUP_WAIT are accepted.
 * `accepted_flags_out` (optional) receives the accepted mask
 * (DMA_COHERENT_IO | GROUP_WAIT) on success.
 *
 * DMA_COHERENT_IO semantics: the flag is forwarded on runner async paths and on
 * synchronous/fallback paths through `litenpu_runner_run_multi_flags` (used by
 * context/session batch for pure-HW and non-pure layout-only/hybrid/CPU-fallback
 * plans), and by `litenpu_runner_run_batch_bo`. It skips only per-frame external
 * output-BO publish sync (`LITENPU_SYNC_TO_DEV`) for caller-coherent buffers;
 * staging copies and internal workspace INPUT/OUTPUT boundary sync remain
 * required because canonical descriptors bind workspace BOs.
 *
 * GROUP_WAIT semantics: on the kernel batch path it maps deterministically to a
 * `NPU_BATCH_GROUP_FENCE` request and a single wait on the returned group fence
 * (backend `submit_batch_ext` -> `NPU_IOC_SUBMIT_BATCH`); on the non-kernel/direct
 * path it keeps deterministic serial group waiting (items waited in order as one
 * group). The kernel batch path validates public flags via the kernel backend
 * before ioctl (`SPREAD` -> UNSUPPORTED_OP, unknown -> INVALID_ARG); kernel BO
 * sync remains kernel-managed from binding flags.
 */
int litenpu_runtime_validate_batch_flags(
    uint32_t                 flags,
    uint32_t                *accepted_flags_out,
    litenpu_runtime_diag_t  *diag);

/*
 * Validate fallback policy semantics. `plan` may be NULL for policy-enum-only
 * validation (context creation); when non-NULL, DISABLED rejects genuine
 * COMPUTE_CPU operator fallback layers (cpu_fallback_layers > 0) with
 * LITENPU_ERR_HW_CAPS_MISMATCH while allowing layout-only plans
 * (cpu_fallback_layers == 0, layout_layers > 0).
 */
int litenpu_runtime_validate_fallback_policy(
    int                            fallback_policy,
    const litenpu_exec_plan_info_t *plan,
    litenpu_runtime_diag_t        *diag);

/*
 * Combined plan + policy diagnostic:
 *   - validates fallback policy gating as above (returns its deterministic
 *     failure unchanged, e.g. DISABLED + genuine CPU fallback);
 *   - on admissible plans, classifies async behavior truthfully:
 *     pure-HW single-segment -> ASYNC_PURE_HW;
 *     multi-step/hybrid/layout/CPU-fallback -> ASYNC_SYNC_FALLBACK with the
 *     synchronized fallback flags (never claims hardware parallel/overlap).
 */
int litenpu_runtime_diagnose_plan(
    const litenpu_exec_plan_info_t *plan,
    int                            fallback_policy,
    litenpu_runtime_diag_t        *diag);

/*
 * Explicit extension request check. External feeder streaming is not provided
 * by this runtime: an explicit request returns LITENPU_ERR_UNSUPPORTED_OP with
 * EXTERNAL_FEEDER_UNSUPPORTED (deterministic reject/diagnostic, no silent
 * no-op). Unknown request ids return LITENPU_ERR_INVALID_ARG.
 */
int litenpu_runtime_feature_request_check(
    litenpu_runtime_feature_request_t request,
    litenpu_runtime_diag_t           *diag);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RUNTIME_DIAG_H */
