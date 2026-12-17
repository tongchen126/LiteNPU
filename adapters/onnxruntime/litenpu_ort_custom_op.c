/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime CustomOp plugin (`com.litenpu::LiteNPUSubgraph`) executing
 * compiled `.pkg.bin` subgraphs through the public `litenpu.h` API only:
 * one immutable shared `litenpu_model_t` plus a pool of `litenpu_context_t`
 * request contexts (one context per active infer request/thread).
 */

#include "litenpu_ort_custom_op.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LITENPU_ORT_STACK_IO 16u
#define LITENPU_ORT_ERR_CAP  256u
/* LITENPU_ORT_MAX_IDLE_SLOTS (4u) bounds idle pooled contexts retained per kernel;
 * excess slots are reclaimed on return (defined in the public adapter header). */

#if defined(__GNUC__) || defined(__clang__)
#define LITENPU_ORT_TLS __thread
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define LITENPU_ORT_TLS _Thread_local
#else
#define LITENPU_ORT_TLS
#endif

/* Per-thread snapshot returned by litenpu_ort_custom_op_last_error (no allocation). */
static LITENPU_ORT_TLS char g_ort_last_error_snapshot[LITENPU_ORT_ERR_CAP];

typedef struct litenpu_ort_out_shape {
    int64_t dims[4];
    uint8_t ndim;
} litenpu_ort_out_shape_t;

typedef struct litenpu_ort_ctx_slot {
    litenpu_context_t        *ctx;
    litenpu_tensor_view_t    *in_views;
    litenpu_tensor_view_t    *out_views;
    bool                      in_use;
    struct litenpu_ort_ctx_slot *next;
    struct litenpu_ort_ctx_slot *prev;
    struct litenpu_ort_ctx_slot *next_free;
} litenpu_ort_ctx_slot_t;

struct litenpu_ort_kernel {
    const OrtApi              *ort_api;
    litenpu_device_t          *dev;
    litenpu_model_t           *model;
    litenpu_fallback_policy_t  fallback_policy;
    uint32_t                   timeout_ms;
    bool                       enable_hw_baking;
    uint32_t                   num_inputs;
    uint32_t                   num_outputs;
    pthread_mutex_t            mu;
    pthread_cond_t             cond;
    bool                       mu_init;
    bool                       cond_init;
    bool                       shutting_down;
    uint32_t                   active_computes;
    uint32_t                   waiters;
    litenpu_ort_ctx_slot_t    *slots;
    litenpu_ort_ctx_slot_t    *free_slots;
    uint32_t                   idle_slots;
    uint32_t                   pending_cleanups;
    litenpu_ort_out_shape_t   *out_shapes;
    litenpu_io_info_t         *in_infos;
    litenpu_io_info_t         *out_infos;
    char                       last_error[LITENPU_ORT_ERR_CAP];
};

typedef struct ort_domain_entry {
    const OrtApi                   *api;
    OrtCustomOpDomain              *domain;
    void             (ORT_API_CALL *release_fn)(OrtCustomOpDomain *);
    char                            domain_name[64];
    struct ort_domain_entry        *next;
} ort_domain_entry_t;

static pthread_mutex_t    g_ort_domain_mu   = PTHREAD_MUTEX_INITIALIZER;
static ort_domain_entry_t *g_ort_domain_list = NULL;

/*
 * Plugin-owned bookkeeping teardown.
 *
 * The process-exit destructor must NEVER call into ONNX Runtime: hosts commonly `dlclose()` / unload
 * `libonnxruntime` before this plugin (or ORT's own static destructors have already run), so any call
 * through the saved `OrtApi::ReleaseCustomOpDomain` would jump into unmapped text. It therefore frees only
 * the plugin's own list nodes and intentionally leaks the (tiny) `OrtCustomOpDomain` objects.
 * Hosts that want the domains released cleanly call `litenpu_ort_custom_op_release_domains()` while ORT is
 * still loaded and no session / `OrtSessionOptions` that references the domain is alive.
 */
static ort_domain_entry_t *ort_detach_domain_list(void)
{
    ort_domain_entry_t *cur;

    pthread_mutex_lock(&g_ort_domain_mu);
    cur = g_ort_domain_list;
    g_ort_domain_list = NULL;
    pthread_mutex_unlock(&g_ort_domain_mu);
    return cur;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
#endif
static void ort_free_domain_bookkeeping(void)
{
    ort_domain_entry_t *cur = ort_detach_domain_list();

    while (cur != NULL) {
        ort_domain_entry_t *nxt = cur->next;
        free(cur);
        cur = nxt;
    }
}

void litenpu_ort_custom_op_release_domains(void)
{
    ort_domain_entry_t *cur = ort_detach_domain_list();

    while (cur != NULL) {
        ort_domain_entry_t *nxt = cur->next;
        if (cur->domain != NULL && cur->release_fn != NULL) {
            cur->release_fn(cur->domain);
        }
        free(cur);
        cur = nxt;
    }
}

static int open_ort_device(const char *device_uri, litenpu_device_t **dev_out)
{
    static const char *const k_hw_uris[] = {
        "npu://",
        "baremetal://"
    };
    const char *env_uri;
    const char *allow_mock;
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return litenpu_open_uri(device_uri, NULL, dev_out);
    }

    env_uri = getenv("LITENPU_DEVICE_URI");
    if (env_uri != NULL && env_uri[0] != '\0') {
        return litenpu_open_uri(env_uri, NULL, dev_out);
    }

    for (i = 0u; i < (sizeof(k_hw_uris) / sizeof(k_hw_uris[0])); ++i) {
        rc = litenpu_open_uri(k_hw_uris[i], NULL, dev_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }

    allow_mock = getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != NULL && strcmp(allow_mock, "1") == 0) {
        return litenpu_open_uri("mock://", NULL, dev_out);
    }

    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
}

static uint32_t ort_dtype_elem_bytes(uint8_t dtype)
{
    switch (dtype) {
    case (uint8_t)LITENPU_DTYPE_INT8:
    case (uint8_t)LITENPU_DTYPE_UINT8:
        return 1u;
    case (uint8_t)LITENPU_DTYPE_INT16:
    case (uint8_t)LITENPU_DTYPE_FP16:
    case (uint8_t)LITENPU_DTYPE_BF16:
        return 2u;
    case (uint8_t)LITENPU_DTYPE_INT32:
    case (uint8_t)LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}

/*
 * Derive the package RAW storage shape from public `litenpu_io_info_t` metadata
 * (never internal headers): NCHW `[N,C,H,W]` -> NHWC `[N,H,W,C]`, NCL
 * `[N,C,L]` -> NLC `[N,L,C]`, RAW row-major keeps its logical shape. Returns
 * false unless the resulting raw geometry is consistent with `byte_size`,
 * element dtype, and row stride/prepack metadata so callers never guess.
 */
static bool ort_io_raw_shape(
    const litenpu_io_info_t *info,
    uint32_t                 ndim,
    int64_t                 *raw_shape)
{
    uint32_t elem_bytes;
    uint32_t d;
    uint64_t count = 1ULL;
    uint64_t row_bytes;

    if (info == NULL || raw_shape == NULL || ndim == 0u || ndim > 4u ||
        ndim != (uint32_t)info->ndim) {
        return false;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim == 4u) {
        raw_shape[0] = (int64_t)info->shape[0];
        raw_shape[1] = (int64_t)info->shape[2];
        raw_shape[2] = (int64_t)info->shape[3];
        raw_shape[3] = (int64_t)info->shape[1];
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && ndim == 3u) {
        raw_shape[0] = (int64_t)info->shape[0];
        raw_shape[1] = (int64_t)info->shape[2];
        raw_shape[2] = (int64_t)info->shape[1];
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW) {
        for (d = 0u; d < ndim; ++d) {
            raw_shape[d] = (int64_t)info->shape[d];
        }
    } else {
        return false;
    }

    elem_bytes = ort_dtype_elem_bytes(info->dtype);
    if (elem_bytes == 0u) {
        return false;
    }
    for (d = 0u; d < ndim; ++d) {
        uint64_t dim;
        if (raw_shape[d] <= 0 || raw_shape[d] > 0x7FFFFFFFLL) {
            return false;
        }
        dim = (uint64_t)raw_shape[d];
        if (count > UINT64_MAX / dim) {
            return false;
        }
        count *= dim;
    }
    if (count > 0xFFFFFFFFULL ||
        count * (uint64_t)elem_bytes != (uint64_t)info->byte_size) {
        return false;
    }
    row_bytes = (uint64_t)raw_shape[ndim - 1u] * (uint64_t)elem_bytes;
    if (info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE) {
        if (info->row_stride_bytes != 0u &&
            (uint64_t)info->row_stride_bytes != row_bytes) {
            return false;
        }
    } else if (info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
        if (elem_bytes != 1u ||
            (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
             info->dtype != (uint8_t)LITENPU_DTYPE_UINT8) ||
            (uint64_t)info->row_stride_bytes < (uint64_t)raw_shape[ndim - 1u]) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

/*
 * Select RAW pass-through only when the framework tensor is contiguous (ORT C
 * API exposes no strides; builders always present dense tensors) and its shape
 * exactly matches the package RAW storage shape derived from public metadata.
 * Matching-dtype INT8/UINT8 (and any exact-dtype) raw-shaped tensors bypass
 * layout/quant staging. FP32 tensors needing boundary quantization/dequant use
 * RAW only for an explicitly raw-permuted shape such as NHWC/NLC; logical-shaped
 * FP32 tensors retain the existing LOGICAL quant/transpose path. Symmetric
 * NCHW/NCL shapes where logical == raw preserve the legacy LOGICAL behavior.
 */
static uint8_t ort_select_view_layout(
    const litenpu_io_info_t *info,
    uint8_t                  view_dtype,
    uint32_t                 view_ndim,
    const int64_t           *view_shape)
{
    int64_t raw_shape[LITENPU_TENSOR_MAX_DIMS];
    bool logical_match = true;
    bool raw_match = true;
    bool shape_differs = false;
    bool quantized_info;
    uint32_t d;

    if (info == NULL || view_shape == NULL) {
        return (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    }
    if (!ort_io_raw_shape(info, view_ndim, raw_shape)) {
        return (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    }
    for (d = 0u; d < view_ndim; ++d) {
        if (view_shape[d] != (int64_t)info->shape[d]) {
            logical_match = false;
        }
        if (view_shape[d] != raw_shape[d]) {
            raw_match = false;
        }
        if ((int64_t)info->shape[d] != raw_shape[d]) {
            shape_differs = true;
        }
    }
    if (!raw_match) {
        return (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    }
    quantized_info = (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                      info->dtype == (uint8_t)LITENPU_DTYPE_UINT8);
    if (view_dtype == info->dtype) {
        if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW) {
            return (uint8_t)LITENPU_IO_LAYOUT_RAW;
        }
        if (shape_differs) {
            return (uint8_t)LITENPU_IO_LAYOUT_RAW;
        }
        return (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    }
    if (view_dtype == (uint8_t)LITENPU_DTYPE_FP32 && quantized_info) {
        return (shape_differs && !logical_match)
                   ? (uint8_t)LITENPU_IO_LAYOUT_RAW
                   : (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    }
    return (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
}

static uint8_t map_onnx_elem_type(ONNXTensorElementDataType et)
{
    switch (et) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:     return (uint8_t)LITENPU_DTYPE_INT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:    return (uint8_t)LITENPU_DTYPE_UINT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:    return (uint8_t)LITENPU_DTYPE_INT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:    return (uint8_t)LITENPU_DTYPE_INT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:  return (uint8_t)LITENPU_DTYPE_FP16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return (uint8_t)LITENPU_DTYPE_BF16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:    return (uint8_t)LITENPU_DTYPE_FP32;
    default:                                     return 0u;
    }
}

static OrtStatus *ort_make_status(const OrtApi *api, OrtErrorCode code, const char *msg)
{
    if (api == NULL || api->CreateStatus == NULL) {
        return NULL;
    }
    return api->CreateStatus(code, (msg != NULL && msg[0] != '\0') ? msg : "LiteNPU ORT error");
}

static void ort_release_status(const OrtApi *api, OrtStatus *st)
{
    if (st != NULL && api != NULL && api->ReleaseStatus != NULL) {
        api->ReleaseStatus(st);
    }
}

/* Direct C Kernel API -------------------------------------------------------------------------- */

static const char *ort_rc_text(int rc)
{
    const char *s = litenpu_strerror(rc);
    return (s != NULL && s[0] != '\0') ? s : "LiteNPU runtime error";
}

static const char *ort_fallback_policy_name(litenpu_fallback_policy_t policy)
{
    switch (policy) {
    case LITENPU_FALLBACK_AUTO_CPU:  return "auto_cpu";
    case LITENPU_FALLBACK_DISABLED:  return "disabled";
    case LITENPU_FALLBACK_FORCE_CPU: return "force_cpu";
    default:                         return "invalid";
    }
}

static void ort_store_kernel_error_locked(litenpu_ort_kernel_t *kernel, const char *msg)
{
    snprintf(
        kernel->last_error,
        sizeof(kernel->last_error),
        "%s",
        (msg != NULL && msg[0] != '\0') ? msg : "LiteNPU ORT error"
    );
}

static void ort_write_kernel_error(litenpu_ort_kernel_t *kernel, const char *msg)
{
    pthread_mutex_lock(&kernel->mu);
    ort_store_kernel_error_locked(kernel, msg);
    pthread_mutex_unlock(&kernel->mu);
}

static int ort_create_context_for_kernel(
    litenpu_ort_kernel_t *kernel,
    litenpu_context_t   **ctx_out,
    char                 *err_buf,
    size_t                err_cap)
{
    litenpu_context_cfg_t ccfg;
    litenpu_load_diag_t   diag;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = kernel->fallback_policy;
    ccfg.timeout_ms      = kernel->timeout_ms;
    ccfg.enable_hw_baking = kernel->enable_hw_baking;

    rc = litenpu_model_create_context_ex(kernel->model, &ccfg, ctx_out, &diag);
    if (rc != LITENPU_OK && err_buf != NULL && err_cap > 0u) {
        const char *cause = litenpu_load_diag_cause_name(diag.cause);
        snprintf(
            err_buf,
            err_cap,
            "context create failed (rc=%d: %s; fallback_policy=%s, cause=%s, "
            "required=%llu, available=%llu, onchip_required=%u, onchip_available=%u)",
            rc,
            ort_rc_text(rc),
            ort_fallback_policy_name(kernel->fallback_policy),
            (cause != NULL && cause[0] != '\0') ? cause : "unknown",
            (unsigned long long)diag.required_bytes,
            (unsigned long long)diag.available_bytes,
            (unsigned)diag.required_onchip_bytes,
            (unsigned)diag.available_onchip_bytes
        );
    }
    return rc;
}

static int ort_alloc_slot(
    litenpu_ort_kernel_t       *kernel,
    litenpu_ort_ctx_slot_t    **slot_out,
    char                       *err_buf,
    size_t                      err_cap)
{
    litenpu_ort_ctx_slot_t *slot;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    slot = (litenpu_ort_ctx_slot_t *)calloc(1u, sizeof(*slot));
    if (slot == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Out of memory allocating ORT request context slot");
        }
        return LITENPU_ERR_NO_MEM;
    }

    rc = ort_create_context_for_kernel(kernel, &slot->ctx, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        free(slot);
        return rc;
    }

    if (kernel->num_inputs > LITENPU_ORT_STACK_IO) {
        slot->in_views = (litenpu_tensor_view_t *)calloc(
            (size_t)kernel->num_inputs, sizeof(*slot->in_views));
        if (slot->in_views == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_alloc;
        }
    }
    if (kernel->num_outputs > LITENPU_ORT_STACK_IO) {
        slot->out_views = (litenpu_tensor_view_t *)calloc(
            (size_t)kernel->num_outputs, sizeof(*slot->out_views));
        if (slot->out_views == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_alloc;
        }
    }

    *slot_out = slot;
    return LITENPU_OK;

fail_alloc:
    if (err_buf != NULL && err_cap > 0u) {
        snprintf(err_buf, err_cap, "Out of memory allocating ORT request tensor views");
    }
    litenpu_context_destroy(slot->ctx);
    free(slot->in_views);
    free(slot->out_views);
    free(slot);
    return rc;
}

static void ort_destroy_slot_chain(litenpu_ort_ctx_slot_t *slot)
{
    while (slot != NULL) {
        litenpu_ort_ctx_slot_t *nxt = slot->next_free;
        if (slot->ctx != NULL) {
            litenpu_context_destroy(slot->ctx);
        }
        free(slot->in_views);
        free(slot->out_views);
        free(slot);
        slot = nxt;
    }
}

static void ort_unlink_slot_locked(
    litenpu_ort_kernel_t   *kernel,
    litenpu_ort_ctx_slot_t *slot)
{
    if (slot->prev != NULL) {
        slot->prev->next = slot->next;
    } else if (kernel->slots == slot) {
        kernel->slots = slot->next;
    }
    if (slot->next != NULL) {
        slot->next->prev = slot->prev;
    }
    slot->next = NULL;
    slot->prev = NULL;
}

static litenpu_ort_ctx_slot_t *ort_checkout_slot(
    litenpu_ort_kernel_t *kernel,
    int                  *rc_out,
    char                 *err_buf,
    size_t                err_cap)
{
    litenpu_ort_ctx_slot_t *slot;
    int rc;

    *rc_out = LITENPU_OK;
    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }

    pthread_mutex_lock(&kernel->mu);
    if (kernel->shutting_down) {
        *rc_out = LITENPU_ERR_BUSY;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "ORT kernel is shutting down");
        }
        ort_store_kernel_error_locked(kernel, "ORT kernel is shutting down");
        pthread_mutex_unlock(&kernel->mu);
        return NULL;
    }

    if (kernel->free_slots != NULL) {
        slot = kernel->free_slots;
        kernel->free_slots = slot->next_free;
        slot->next_free = NULL;
        if (kernel->idle_slots > 0u) {
            kernel->idle_slots -= 1u;
        }
        slot->in_use = true;
        kernel->active_computes += 1u;
        pthread_mutex_unlock(&kernel->mu);
        return slot;
    }

    rc = ort_alloc_slot(kernel, &slot, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        *rc_out = rc;
        ort_store_kernel_error_locked(
            kernel,
            (err_buf != NULL && err_buf[0] != '\0') ? err_buf : ort_rc_text(rc)
        );
        pthread_mutex_unlock(&kernel->mu);
        return NULL;
    }
    slot->next = kernel->slots;
    slot->prev = NULL;
    if (kernel->slots != NULL) {
        kernel->slots->prev = slot;
    }
    kernel->slots = slot;
    slot->next_free = NULL;
    slot->in_use = true;
    kernel->active_computes += 1u;
    pthread_mutex_unlock(&kernel->mu);
    return slot;
}

static void ort_return_slot(
    litenpu_ort_kernel_t    *kernel,
    litenpu_ort_ctx_slot_t  *slot,
    const char              *err_msg)
{
    litenpu_ort_ctx_slot_t *victims = NULL;

    pthread_mutex_lock(&kernel->mu);
    slot->in_use = false;
    if (err_msg != NULL) {
        ort_store_kernel_error_locked(kernel, err_msg);
    } else {
        kernel->last_error[0] = '\0';
    }
    if (kernel->active_computes > 0u) {
        kernel->active_computes -= 1u;
    }
    /* Trim older idle slots before retaining this one; active computes are never
     * in the free list and never reclaimed. */
    while (kernel->idle_slots >= LITENPU_ORT_MAX_IDLE_SLOTS &&
           kernel->free_slots != NULL) {
        litenpu_ort_ctx_slot_t *victim = kernel->free_slots;
        kernel->free_slots = victim->next_free;
        if (kernel->idle_slots > 0u) {
            kernel->idle_slots -= 1u;
        }
        victim->next_free = NULL;
        ort_unlink_slot_locked(kernel, victim);
        victim->next_free = victims;
        victims = victim;
    }
    slot->next_free = kernel->free_slots;
    kernel->free_slots = slot;
    kernel->idle_slots += 1u;
    if (victims != NULL) {
        kernel->pending_cleanups += 1u;
    } else if (kernel->active_computes == 0u &&
               kernel->pending_cleanups == 0u &&
               kernel->waiters > 0u && kernel->cond_init) {
        pthread_cond_broadcast(&kernel->cond);
    }
    pthread_mutex_unlock(&kernel->mu);

    if (victims != NULL) {
        ort_destroy_slot_chain(victims);
        pthread_mutex_lock(&kernel->mu);
        if (kernel->pending_cleanups > 0u) {
            kernel->pending_cleanups -= 1u;
        }
        if (kernel->active_computes == 0u && kernel->pending_cleanups == 0u &&
            kernel->waiters > 0u && kernel->cond_init) {
            pthread_cond_broadcast(&kernel->cond);
        }
        pthread_mutex_unlock(&kernel->mu);
    }
}

static int ort_run_in_slot(
    litenpu_ort_ctx_slot_t      *slot,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    int rc;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }

    rc = litenpu_context_run(
        slot->ctx, inputs, num_in, outputs, num_out, stats_out);
    if (rc != LITENPU_OK && err_out != NULL && err_out_cap > 0u) {
        const char *err = litenpu_context_last_error(slot->ctx);
        snprintf(
            err_out,
            err_out_cap,
            "%s",
            (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc)
        );
    }
    return rc;
}

static int ort_run_batch_in_slot(
    litenpu_ort_ctx_slot_t     *slot,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out,
    char                       *err_out,
    size_t                      err_out_cap)
{
    int rc;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }

    rc = litenpu_context_run_batch(slot->ctx, items, num_items, flags, stats_out);
    if (rc != LITENPU_OK && err_out != NULL && err_out_cap > 0u) {
        const char *err = litenpu_context_last_error(slot->ctx);
        snprintf(
            err_out,
            err_out_cap,
            "%s",
            (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc)
        );
    }
    return rc;
}

static int ort_kernel_create_internal(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    litenpu_ort_kernel_t *k;
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t diag;
    litenpu_ort_ctx_slot_t *slot = NULL;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (pkg_blob == NULL || kernel_out == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "NULL package blob or kernel output pointer");
        }
        return LITENPU_ERR_NULL_PTR;
    }
    *kernel_out = NULL;

    k = (litenpu_ort_kernel_t *)calloc(1u, sizeof(*k));
    if (k == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Out of memory allocating ORT kernel");
        }
        return LITENPU_ERR_NO_MEM;
    }
    if (pthread_mutex_init(&k->mu, NULL) != 0) {
        free(k);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Failed to initialize ORT kernel mutex");
        }
        return LITENPU_ERR_NO_MEM;
    }
    k->mu_init = true;
    if (pthread_cond_init(&k->cond, NULL) != 0) {
        pthread_mutex_destroy(&k->mu);
        free(k);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Failed to initialize ORT kernel condition variable");
        }
        return LITENPU_ERR_NO_MEM;
    }
    k->cond_init = true;

    rc = open_ort_device(device_uri, &k->dev);
    if (rc != LITENPU_OK) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "device open failed (rc=%d: %s)", rc, ort_rc_text(rc));
        }
        goto fail;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = fallback_policy;
    mcfg.copy_pkg_blob   = true;

    litenpu_load_diag_init(&diag);
    rc = litenpu_model_load_buffer_ex(k->dev, pkg_blob, pkg_bytes, &mcfg, &k->model, &diag);
    if (rc != LITENPU_OK) {
        if (err_buf != NULL && err_cap > 0u) {
            const char *cause = litenpu_load_diag_cause_name(diag.cause);
            snprintf(
                err_buf,
                err_cap,
                "model load failed (rc=%d: %s; fallback_policy=%s, cause=%s, "
                "required=%llu, available=%llu)",
                rc,
                ort_rc_text(rc),
                ort_fallback_policy_name(fallback_policy),
                (cause != NULL && cause[0] != '\0') ? cause : "unknown",
                (unsigned long long)diag.required_bytes,
                (unsigned long long)diag.available_bytes
            );
        }
        goto fail;
    }

    k->fallback_policy  = fallback_policy;
    k->timeout_ms       = mcfg.timeout_ms;
    k->enable_hw_baking = mcfg.enable_hw_baking;
    k->num_inputs       = litenpu_model_num_inputs(k->model);
    k->num_outputs      = litenpu_model_num_outputs(k->model);

    /* Cache immutable public IO metadata once at kernel init (no per-call query/alloc). */
    if (k->num_inputs > 0u) {
        uint32_t ii;
        const uint64_t in_bytes = (uint64_t)k->num_inputs * (uint64_t)sizeof(*k->in_infos);
        if (in_bytes > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT input metadata cache");
            }
            goto fail;
        }
        k->in_infos = (litenpu_io_info_t *)calloc(
            (size_t)k->num_inputs, sizeof(*k->in_infos));
        if (k->in_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT input metadata cache");
            }
            goto fail;
        }
        for (ii = 0u; ii < k->num_inputs; ++ii) {
            rc = litenpu_model_get_input_info(k->model, ii, &k->in_infos[ii]);
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "Failed to query input metadata (rc=%d: %s)",
                             rc, ort_rc_text(rc));
                }
                goto fail;
            }
        }
    }

    if (k->num_outputs > 0u) {
        uint32_t oi;
        const uint64_t out_bytes = (uint64_t)k->num_outputs * (uint64_t)sizeof(*k->out_shapes);
        const uint64_t out_infos_bytes = (uint64_t)k->num_outputs * (uint64_t)sizeof(*k->out_infos);
        if (out_bytes > (uint64_t)SIZE_MAX || out_infos_bytes > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT output metadata cache");
            }
            goto fail;
        }
        k->out_shapes = (litenpu_ort_out_shape_t *)calloc(
            (size_t)k->num_outputs, sizeof(*k->out_shapes));
        k->out_infos = (litenpu_io_info_t *)calloc(
            (size_t)k->num_outputs, sizeof(*k->out_infos));
        if (k->out_shapes == NULL || k->out_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT output metadata cache");
            }
            goto fail;
        }
        for (oi = 0u; oi < k->num_outputs; ++oi) {
            size_t ndim;
            size_t d;
            rc = litenpu_model_get_output_info(k->model, oi, &k->out_infos[oi]);
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "Failed to query output metadata (rc=%d: %s)",
                             rc, ort_rc_text(rc));
                }
                goto fail;
            }
            ndim = (k->out_infos[oi].ndim >= 1u && k->out_infos[oi].ndim <= 4u)
                       ? (size_t)k->out_infos[oi].ndim : 1u;
            k->out_shapes[oi].ndim = (uint8_t)ndim;
            for (d = 0u; d < 4u; ++d) {
                k->out_shapes[oi].dims[d] =
                    (d < ndim) ? (int64_t)k->out_infos[oi].shape[d] : 1;
            }
        }
    }

    rc = ort_alloc_slot(k, &slot, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    slot->next = NULL;
    slot->prev = NULL;
    slot->next_free = NULL;
    slot->in_use = false;
    k->slots = slot;
    k->free_slots = slot;
    k->idle_slots = 1u;
    *kernel_out = k;
    return LITENPU_OK;

fail:
    free(k->out_shapes);
    k->out_shapes = NULL;
    free(k->in_infos);
    k->in_infos = NULL;
    free(k->out_infos);
    k->out_infos = NULL;
    if (k->model != NULL) {
        litenpu_model_destroy(k->model);
        k->model = NULL;
    }
    if (k->dev != NULL) {
        litenpu_close(k->dev);
        k->dev = NULL;
    }
    if (k->cond_init) {
        pthread_cond_destroy(&k->cond);
        k->cond_init = false;
    }
    if (k->mu_init) {
        pthread_mutex_destroy(&k->mu);
        k->mu_init = false;
    }
    free(k);
    return rc;
}

int litenpu_ort_custom_op_create(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out)
{
    return ort_kernel_create_internal(
        device_uri, pkg_blob, pkg_bytes, fallback_policy, kernel_out, NULL, 0u);
}

int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    litenpu_ort_ctx_slot_t *slot;
    char detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    int rc;

    if (kernel == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    slot = ort_checkout_slot(kernel, &rc, detail, sizeof(detail));
    if (slot == NULL) {
        return rc;
    }
    rc = ort_run_in_slot(
        slot, inputs, num_in, outputs, num_out, stats_out, err_msg, sizeof(err_msg));
    ort_return_slot(kernel, slot, (rc != LITENPU_OK) ? err_msg : NULL);
    return rc;
}

int litenpu_ort_custom_op_compute_batch(
    litenpu_ort_kernel_t       *kernel,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    litenpu_ort_ctx_slot_t *slot;
    char detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    int rc;

    if (kernel == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    slot = ort_checkout_slot(kernel, &rc, detail, sizeof(detail));
    if (slot == NULL) {
        return rc;
    }
    rc = ort_run_batch_in_slot(
        slot, items, num_items, flags, stats_out, err_msg, sizeof(err_msg));
    ort_return_slot(kernel, slot, (rc != LITENPU_OK) ? err_msg : NULL);
    return rc;
}

void litenpu_ort_custom_op_destroy(litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_ctx_slot_t *slot;

    if (kernel == NULL) {
        return;
    }
    if (kernel->mu_init) {
        pthread_mutex_lock(&kernel->mu);
        kernel->shutting_down = true;
        if (kernel->cond_init &&
            (kernel->active_computes > 0u || kernel->pending_cleanups > 0u)) {
            kernel->waiters += 1u;
            while (kernel->active_computes > 0u ||
                   kernel->pending_cleanups > 0u) {
                (void)pthread_cond_wait(&kernel->cond, &kernel->mu);
            }
            kernel->waiters -= 1u;
        }
        slot = kernel->slots;
        kernel->slots = NULL;
        kernel->free_slots = NULL;
        kernel->idle_slots = 0u;
        pthread_mutex_unlock(&kernel->mu);
    } else {
        slot = kernel->slots;
        kernel->slots = NULL;
        kernel->free_slots = NULL;
        kernel->idle_slots = 0u;
    }
    while (slot != NULL) {
        litenpu_ort_ctx_slot_t *nxt = slot->next;
        if (slot->ctx != NULL) {
            litenpu_context_destroy(slot->ctx);
        }
        free(slot->in_views);
        free(slot->out_views);
        free(slot);
        slot = nxt;
    }
    free(kernel->out_shapes);
    kernel->out_shapes = NULL;
    free(kernel->in_infos);
    kernel->in_infos = NULL;
    free(kernel->out_infos);
    kernel->out_infos = NULL;
    if (kernel->model != NULL) {
        litenpu_model_destroy(kernel->model);
        kernel->model = NULL;
    }
    if (kernel->dev != NULL) {
        litenpu_close(kernel->dev);
        kernel->dev = NULL;
    }
    if (kernel->cond_init) {
        pthread_cond_destroy(&kernel->cond);
        kernel->cond_init = false;
    }
    if (kernel->mu_init) {
        pthread_mutex_destroy(&kernel->mu);
        kernel->mu_init = false;
    }
    free(kernel);
}

const char *litenpu_ort_custom_op_last_error(const litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)(uintptr_t)kernel;

    if (kernel == NULL) {
        return "NULL ORT kernel";
    }
    if (k->mu_init) {
        pthread_mutex_lock(&k->mu);
        memcpy(g_ort_last_error_snapshot, k->last_error, sizeof(g_ort_last_error_snapshot));
        g_ort_last_error_snapshot[sizeof(g_ort_last_error_snapshot) - 1u] = '\0';
        pthread_mutex_unlock(&k->mu);
    } else {
        memcpy(g_ort_last_error_snapshot, k->last_error, sizeof(g_ort_last_error_snapshot));
        g_ort_last_error_snapshot[sizeof(g_ort_last_error_snapshot) - 1u] = '\0';
    }
    return g_ort_last_error_snapshot;
}

uint32_t litenpu_ort_custom_op_num_inputs(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_inputs : 0u;
}

uint32_t litenpu_ort_custom_op_num_outputs(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_outputs : 0u;
}

uint32_t litenpu_ort_custom_op_idle_slots(const litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)(uintptr_t)kernel;
    uint32_t idle;

    if (kernel == NULL || !k->mu_init) {
        return 0u;
    }
    pthread_mutex_lock(&k->mu);
    idle = k->idle_slots;
    pthread_mutex_unlock(&k->mu);
    return idle;
}

/* ORT C API CustomOp Descriptor & Registration ------------------------------------------------- */

static char *ort_read_attr_bytes(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    size_t              *len_out)
{
    size_t len = 0u;
    OrtStatus *st;
    char *buf;

    *len_out = 0u;
    if (api == NULL || api->KernelInfoGetAttribute_string == NULL || info == NULL) {
        return NULL;
    }
    st = api->KernelInfoGetAttribute_string(info, attr_name, NULL, &len);
    if (st != NULL) {
        ort_release_status(api, st);
        return NULL;
    }
    if (len == 0u) {
        return NULL;
    }
    buf = (char *)malloc(len + 1u);
    if (buf == NULL) {
        return NULL;
    }
    st = api->KernelInfoGetAttribute_string(info, attr_name, buf, &len);
    if (st != NULL) {
        ort_release_status(api, st);
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    *len_out = len;
    return buf;
}

static char *ort_read_attr_cstr(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name)
{
    size_t len = 0u;
    char *s = ort_read_attr_bytes(api, info, attr_name, &len);

    if (s == NULL) {
        return NULL;
    }
    while (len > 0u && s[len - 1u] == '\0') {
        len -= 1u;
    }
    s[len] = '\0';
    if (len == 0u) {
        free(s);
        return NULL;
    }
    return s;
}

static int ort_parse_fallback_policy(
    const char                *val,
    litenpu_fallback_policy_t *policy_out)
{
    if (val == NULL || val[0] == '\0' ||
        strcmp(val, "disabled") == 0 || strcmp(val, "DISABLED") == 0) {
        *policy_out = LITENPU_FALLBACK_DISABLED;
        return 0;
    }
    if (strcmp(val, "auto_cpu") == 0 || strcmp(val, "auto") == 0 ||
        strcmp(val, "AUTO_CPU") == 0) {
        *policy_out = LITENPU_FALLBACK_AUTO_CPU;
        return 0;
    }
    if (strcmp(val, "force_cpu") == 0 || strcmp(val, "FORCE_CPU") == 0) {
        *policy_out = LITENPU_FALLBACK_FORCE_CPU;
        return 0;
    }
    return -1;
}

static OrtStatus *ort_try_create_from_tensor_attr(
    const OrtApi              *api,
    const OrtKernelInfo       *info,
    const char                *uri,
    litenpu_fallback_policy_t  policy,
    litenpu_ort_kernel_t     **kernel_out,
    bool                      *attr_found_out)
{
    OrtAllocator *alloc = NULL;
    OrtValue *tval = NULL;
    OrtTensorTypeAndShapeInfo *tsi = NULL;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t elem_count = 0u;
    void *data_ptr = NULL;
    OrtStatus *st;
    int rc;

    *attr_found_out = false;
    if (api->GetAllocatorWithDefaultOptions == NULL ||
        api->KernelInfoGetAttribute_tensor == NULL ||
        api->GetTensorTypeAndShape == NULL ||
        api->GetTensorElementType == NULL ||
        api->GetTensorShapeElementCount == NULL ||
        api->GetTensorMutableData == NULL ||
        api->ReleaseTensorTypeAndShapeInfo == NULL ||
        api->ReleaseValue == NULL) {
        return NULL;
    }

    st = api->GetAllocatorWithDefaultOptions(&alloc);
    if (st != NULL) {
        return st;
    }
    if (alloc == NULL) {
        return NULL;
    }

    st = api->KernelInfoGetAttribute_tensor(info, "litenpu_pkg_tensor", alloc, &tval);
    if (st != NULL) {
        ort_release_status(api, st);
        return NULL;
    }
    if (tval == NULL) {
        return NULL;
    }

    *attr_found_out = true;
    st = api->GetTensorTypeAndShape(tval, &tsi);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }

    st = api->GetTensorElementType(tsi, &et);
    if (st == NULL) {
        st = api->GetTensorShapeElementCount(tsi, &elem_count);
    }
    api->ReleaseTensorTypeAndShapeInfo(tsi);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }

    if (et != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 || elem_count == 0u) {
        api->ReleaseValue(tval);
        return ort_make_status(
            api,
            ORT_INVALID_ARGUMENT,
            "LiteNPUSubgraph litenpu_pkg_tensor must be a non-empty UINT8 tensor"
        );
    }

    st = api->GetTensorMutableData(tval, &data_ptr);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }
    if (data_ptr == NULL) {
        api->ReleaseValue(tval);
        return ort_make_status(api, ORT_FAIL, "LiteNPUSubgraph litenpu_pkg_tensor data is NULL");
    }

    {
        char detail[192];
        rc = ort_kernel_create_internal(
            uri, data_ptr, elem_count, policy, kernel_out, detail, sizeof(detail));
        api->ReleaseValue(tval);
        if (rc != LITENPU_OK) {
            char msg[512];
            if (detail[0] != '\0') {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc),
                    detail
                );
            } else {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc)
                );
            }
            return ort_make_status(api, ORT_FAIL, msg);
        }
    }
    return NULL;
}

static OrtStatus *ORT_API_CALL ort_create_kernel_v2(
    const OrtCustomOp   *op,
    const OrtApi        *api,
    const OrtKernelInfo *info,
    void               **kernel_out)
{
    char *uri = NULL;
    char *policy_str = NULL;
    char *blob = NULL;
    size_t blob_len = 0u;
    litenpu_fallback_policy_t policy = LITENPU_FALLBACK_DISABLED;
    litenpu_ort_kernel_t *k = NULL;
    bool tensor_attr_found = false;
    OrtStatus *st = NULL;
    int rc;

    (void)op;
    if (api == NULL || info == NULL || kernel_out == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid ORT kernel creation arguments");
    }
    *kernel_out = NULL;

    uri = ort_read_attr_cstr(api, info, "device_uri");
    policy_str = ort_read_attr_cstr(api, info, "fallback_policy");
    if (ort_parse_fallback_policy(policy_str, &policy) != 0) {
        char msg[160];
        snprintf(msg, sizeof(msg), "Unsupported LiteNPUSubgraph fallback_policy: '%s'", policy_str);
        free(policy_str);
        free(uri);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    free(policy_str);

    st = ort_try_create_from_tensor_attr(
        api, info, uri, policy, &k, &tensor_attr_found);
    if (st != NULL) {
        free(uri);
        return st;
    }
    if (tensor_attr_found) {
        free(uri);
        if (k == NULL) {
            return ort_make_status(api, ORT_FAIL, "LiteNPUSubgraph kernel init failed");
        }
        k->ort_api = api;
        *kernel_out = k;
        return NULL;
    }

    blob = ort_read_attr_bytes(api, info, "litenpu_pkg_blob", &blob_len);
    if (blob == NULL || blob_len == 0u) {
        free(blob);
        free(uri);
        return ort_make_status(
            api,
            ORT_FAIL,
            "Missing LiteNPUSubgraph package attribute (litenpu_pkg_tensor / litenpu_pkg_blob)"
        );
    }

    /* Real ORT KernelInfoGetAttribute_string appends a trailing NUL byte to size. */
    {
        char detail[192];
        detail[0] = '\0';
        if (blob_len > 1u && blob[blob_len - 1u] == '\0') {
            rc = ort_kernel_create_internal(
                uri, blob, blob_len - 1u, policy, &k, detail, sizeof(detail));
            if (rc == LITENPU_ERR_PKG_TRUNCATED) {
                detail[0] = '\0';
                rc = ort_kernel_create_internal(
                    uri, blob, blob_len, policy, &k, detail, sizeof(detail));
            }
        } else {
            rc = ort_kernel_create_internal(
                uri, blob, blob_len, policy, &k, detail, sizeof(detail));
        }

        free(blob);
        if (rc != LITENPU_OK) {
            char msg[512];
            if (detail[0] != '\0') {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc),
                    detail
                );
            } else {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc)
                );
            }
            free(uri);
            return ort_make_status(api, ORT_FAIL, msg);
        }
    }

    free(uri);
    if (k == NULL) {
        return ort_make_status(api, ORT_FAIL, "LiteNPUSubgraph kernel init failed");
    }
    k->ort_api = api;
    *kernel_out = k;
    return NULL;
}

static const char *ORT_API_CALL ort_get_name(const OrtCustomOp *op)
{
    (void)op;
    return LITENPU_ORT_OP_NAME;
}

static const char *ORT_API_CALL ort_get_ep_type(const OrtCustomOp *op)
{
    (void)op;
    return "CPUExecutionProvider";
}

static ONNXTensorElementDataType ORT_API_CALL ort_get_input_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static size_t ORT_API_CALL ort_get_input_type_count(const OrtCustomOp *op)
{
    (void)op;
    return 1u;
}

static ONNXTensorElementDataType ORT_API_CALL ort_get_output_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static size_t ORT_API_CALL ort_get_output_type_count(const OrtCustomOp *op)
{
    (void)op;
    return 1u;
}

static OrtCustomOpInputOutputCharacteristic ORT_API_CALL ort_get_io_characteristic(
    const OrtCustomOp *op,
    size_t             index)
{
    (void)op;
    (void)index;
    return INPUT_OUTPUT_VARIADIC;
}

static OrtMemType ORT_API_CALL ort_get_input_mem_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return OrtMemTypeDefault;
}

static int ORT_API_CALL ort_get_variadic_min_arity(const OrtCustomOp *op)
{
    (void)op;
    return 1;
}

static int ORT_API_CALL ort_get_variadic_homogeneity(const OrtCustomOp *op)
{
    (void)op;
    return 0; /* Heterogeneous dtypes allowed across inputs and outputs */
}

static OrtStatus *ort_fill_tensor_view(
    const OrtApi            *api,
    const OrtValue          *val,
    const litenpu_io_info_t *info,
    litenpu_tensor_view_t   *view)
{
    OrtTensorTypeAndShapeInfo *tsi = NULL;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t ndim = 0u;
    void *data_ptr = NULL;
    OrtStatus *st;
    uint8_t mapped;

    litenpu_tensor_view_init(view);
    st = api->GetTensorTypeAndShape(val, &tsi);
    if (st != NULL) {
        return st;
    }

    st = api->GetTensorElementType(tsi, &et);
    if (st != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return st;
    }
    mapped = map_onnx_elem_type(et);
    if (mapped == 0u) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return ort_make_status(
            api,
            ORT_INVALID_ARGUMENT,
            "Unsupported ORT tensor element type for LiteNPUSubgraph"
        );
    }

    st = api->GetDimensionsCount(tsi, &ndim);
    if (st != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return st;
    }
    if (ndim == 0u || ndim > LITENPU_TENSOR_MAX_DIMS) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return ort_make_status(
            api,
            ORT_INVALID_ARGUMENT,
            "LiteNPUSubgraph tensor rank must be between 1 and 6"
        );
    }

    st = api->GetDimensions(tsi, view->shape, ndim);
    api->ReleaseTensorTypeAndShapeInfo(tsi);
    if (st != NULL) {
        return st;
    }

    st = api->GetTensorMutableData((OrtValue *)(uintptr_t)val, &data_ptr);
    if (st != NULL) {
        return st;
    }

    view->data   = data_ptr;
    view->dtype  = mapped;
    view->layout = ort_select_view_layout(info, mapped, (uint32_t)ndim, view->shape);
    view->ndim   = (uint32_t)ndim;
    return NULL;
}

static OrtStatus *ORT_API_CALL ort_kernel_compute_v2(
    void             *op_kernel,
    OrtKernelContext *context)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)op_kernel;
    const OrtApi *api;
    size_t num_in = 0u;
    size_t num_out = 0u;
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t stack_out[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *in_views = stack_in;
    litenpu_tensor_view_t *out_views = stack_out;
    litenpu_ort_ctx_slot_t *slot = NULL;
    char pool_detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    OrtStatus *st = NULL;
    size_t i;
    int rc;

    if (k == NULL || k->ort_api == NULL) {
        return NULL;
    }
    api = k->ort_api;
    if (context == NULL) {
        ort_write_kernel_error(k, "NULL OrtKernelContext");
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "NULL OrtKernelContext");
    }
    err_msg[0] = '\0';

    st = api->KernelContext_GetInputCount(context, &num_in);
    if (st != NULL) {
        const char *api_msg = (api->GetErrorMessage != NULL) ? api->GetErrorMessage(st) : NULL;
        ort_write_kernel_error(
            k,
            (api_msg != NULL && api_msg[0] != '\0')
                ? api_msg
                : "KernelContext_GetInputCount failed");
        return st;
    }
    if (api->KernelContext_GetOutputCount != NULL) {
        st = api->KernelContext_GetOutputCount(context, &num_out);
        if (st != NULL) {
            const char *api_msg = (api->GetErrorMessage != NULL) ? api->GetErrorMessage(st) : NULL;
            ort_write_kernel_error(
                k,
                (api_msg != NULL && api_msg[0] != '\0')
                    ? api_msg
                    : "KernelContext_GetOutputCount failed");
            return st;
        }
    } else {
        num_out = k->num_outputs;
    }

    if (num_in != k->num_inputs || num_out != k->num_outputs) {
        char msg[256];
        snprintf(
            msg,
            sizeof(msg),
            "ORT kernel IO count mismatch: got (%zu, %zu), expected (%u, %u)",
            num_in,
            num_out,
            k->num_inputs,
            k->num_outputs
        );
        ort_write_kernel_error(k, msg);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }

    slot = ort_checkout_slot(k, &rc, pool_detail, sizeof(pool_detail));
    if (slot == NULL) {
        const char *msg = (pool_detail[0] != '\0') ? pool_detail : ort_rc_text(rc);
        return ort_make_status(api, ORT_FAIL, msg);
    }

    if (num_in > LITENPU_ORT_STACK_IO) {
        if (slot->in_views == NULL) {
            st = ort_make_status(api, ORT_FAIL, "Missing ORT input view buffer");
            goto cleanup;
        }
        in_views = slot->in_views;
    }
    if (num_out > LITENPU_ORT_STACK_IO) {
        if (slot->out_views == NULL) {
            st = ort_make_status(api, ORT_FAIL, "Missing ORT output view buffer");
            goto cleanup;
        }
        out_views = slot->out_views;
    }

    for (i = 0u; i < num_in; ++i) {
        const OrtValue *in_val = NULL;
        st = api->KernelContext_GetInput(context, i, &in_val);
        if (st != NULL) {
            goto cleanup;
        }
        if (in_val == NULL) {
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Missing required input tensor");
            goto cleanup;
        }
        st = ort_fill_tensor_view(
            api,
            in_val,
            (k->in_infos != NULL) ? &k->in_infos[i] : NULL,
            &in_views[i]);
        if (st != NULL) {
            goto cleanup;
        }
    }

    if (num_out > 0u && k->out_shapes == NULL) {
        st = ort_make_status(api, ORT_FAIL, "Missing ORT output metadata cache");
        goto cleanup;
    }
    for (i = 0u; i < num_out; ++i) {
        const litenpu_ort_out_shape_t *shape = &k->out_shapes[i];
        OrtValue *out_val = NULL;

        st = api->KernelContext_GetOutput(
            context, i, shape->dims, (size_t)shape->ndim, &out_val);
        if (st != NULL) {
            goto cleanup;
        }
        if (out_val == NULL) {
            st = ort_make_status(api, ORT_FAIL, "KernelContext_GetOutput returned NULL");
            goto cleanup;
        }
        st = ort_fill_tensor_view(
            api,
            out_val,
            (k->out_infos != NULL) ? &k->out_infos[i] : NULL,
            &out_views[i]);
        if (st != NULL) {
            goto cleanup;
        }
    }

    rc = ort_run_in_slot(
        slot,
        in_views,
        (uint32_t)num_in,
        out_views,
        (uint32_t)num_out,
        NULL,
        err_msg,
        sizeof(err_msg)
    );
    if (rc != LITENPU_OK) {
        st = ort_make_status(
            api,
            ORT_FAIL,
            (err_msg[0] != '\0') ? err_msg : ort_rc_text(rc)
        );
    }

cleanup:
    if (st != NULL && err_msg[0] == '\0') {
        const char *api_msg = (api->GetErrorMessage != NULL) ? api->GetErrorMessage(st) : NULL;
        snprintf(
            err_msg,
            sizeof(err_msg),
            "%s",
            (api_msg != NULL && api_msg[0] != '\0')
                ? api_msg
                : "ORT kernel compute failed"
        );
    }
    ort_return_slot(k, slot, (st != NULL) ? err_msg : NULL);
    return st;
}

static void ORT_API_CALL ort_kernel_destroy(void *op_kernel)
{
    litenpu_ort_custom_op_destroy((litenpu_ort_kernel_t *)op_kernel);
}

static const OrtCustomOp g_litenpu_ort_custom_op = {
    .version                      = LITENPU_ORT_API_VERSION,
    .CreateKernel                 = NULL,
    .GetName                      = ort_get_name,
    .GetExecutionProviderType     = ort_get_ep_type,
    .GetInputType                 = ort_get_input_type,
    .GetInputTypeCount            = ort_get_input_type_count,
    .GetOutputType                = ort_get_output_type,
    .GetOutputTypeCount           = ort_get_output_type_count,
    .KernelCompute                = NULL,
    .KernelDestroy                = ort_kernel_destroy,
    .GetInputCharacteristic       = ort_get_io_characteristic,
    .GetOutputCharacteristic      = ort_get_io_characteristic,
    .GetInputMemoryType           = ort_get_input_mem_type,
    .GetVariadicInputMinArity     = ort_get_variadic_min_arity,
    .GetVariadicInputHomogeneity  = ort_get_variadic_homogeneity,
    .GetVariadicOutputMinArity    = ort_get_variadic_min_arity,
    .GetVariadicOutputHomogeneity = ort_get_variadic_homogeneity,
    .CreateKernelV2               = ort_create_kernel_v2,
    .KernelComputeV2              = ort_kernel_compute_v2,
    .InferOutputShapeFn           = NULL,
    .GetStartVersion              = NULL,
    .GetEndVersion                = NULL,
    .GetMayInplace                = NULL,
    .ReleaseMayInplace            = NULL,
    .GetAliasMap                  = NULL,
    .ReleaseAliasMap              = NULL
};

const OrtCustomOp *litenpu_ort_get_custom_op_descriptor(void)
{
    return &g_litenpu_ort_custom_op;
}

OrtStatus *ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions *options,
    const OrtApiBase  *api_base)
{
    const OrtApi *api;
    OrtCustomOpDomain *domain = NULL;
    OrtStatus *st = NULL;
    ort_domain_entry_t *entry;

    if (api_base == NULL || api_base->GetApi == NULL) {
        return NULL;
    }
    api = api_base->GetApi(LITENPU_ORT_API_VERSION);
    if (api == NULL) {
        api = api_base->GetApi(ORT_API_VERSION);
    }
    if (api == NULL) {
        api = api_base->GetApi(1u);
        if (api != NULL) {
            return ort_make_status(api, ORT_FAIL, "Unsupported ONNX Runtime C API version");
        }
        return NULL;
    }
    if (options == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "NULL OrtSessionOptions in RegisterCustomOps");
    }
    if (api->CreateCustomOpDomain == NULL ||
        api->CustomOpDomain_Add == NULL ||
        api->AddCustomOpDomain == NULL) {
        return ort_make_status(api, ORT_FAIL, "Required ORT CustomOp domain APIs are missing");
    }

    pthread_mutex_lock(&g_ort_domain_mu);
    for (entry = g_ort_domain_list; entry != NULL; entry = entry->next) {
        if (entry->api == api &&
            entry->release_fn == api->ReleaseCustomOpDomain &&
            strcmp(entry->domain_name, LITENPU_ORT_OP_DOMAIN) == 0) {
            domain = entry->domain;
            break;
        }
    }
    if (domain == NULL) {
        st = api->CreateCustomOpDomain(LITENPU_ORT_OP_DOMAIN, &domain);
        if (st != NULL) {
            pthread_mutex_unlock(&g_ort_domain_mu);
            return st;
        }
        if (domain == NULL) {
            pthread_mutex_unlock(&g_ort_domain_mu);
            return ort_make_status(api, ORT_FAIL, "CreateCustomOpDomain returned NULL");
        }

        st = api->CustomOpDomain_Add(domain, &g_litenpu_ort_custom_op);
        if (st != NULL) {
            if (api->ReleaseCustomOpDomain != NULL) {
                api->ReleaseCustomOpDomain(domain);
            }
            pthread_mutex_unlock(&g_ort_domain_mu);
            return st;
        }

        st = api->AddCustomOpDomain(options, domain);
        if (st != NULL) {
            if (api->ReleaseCustomOpDomain != NULL) {
                api->ReleaseCustomOpDomain(domain);
            }
            pthread_mutex_unlock(&g_ort_domain_mu);
            return st;
        }

        entry = (ort_domain_entry_t *)calloc(1u, sizeof(*entry));
        if (entry != NULL) {
            entry->api        = api;
            entry->domain     = domain;
            entry->release_fn = api->ReleaseCustomOpDomain;
            snprintf(entry->domain_name, sizeof(entry->domain_name), "%s", LITENPU_ORT_OP_DOMAIN);
            entry->next       = g_ort_domain_list;
            g_ort_domain_list = entry;
        }
        pthread_mutex_unlock(&g_ort_domain_mu);
        return NULL;
    }
    pthread_mutex_unlock(&g_ort_domain_mu);

    return api->AddCustomOpDomain(options, domain);
}
