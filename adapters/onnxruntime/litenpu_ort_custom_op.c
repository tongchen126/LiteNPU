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
#include "../common/litenpu_adapter_io.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LITENPU_ORT_STACK_IO           16u
#define LITENPU_ORT_ERR_CAP            256u
/* LITENPU_ORT_MAX_SHARDS, LITENPU_ORT_MAX_BATCH_ITEMS, LITENPU_ORT_OUT_MAP_* and
 * LITENPU_ORT_MAX_IDLE_SLOTS are defined in `litenpu_ort_custom_op.h`. */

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

typedef struct ort_dev_entry {
    char                  uri[256];
    litenpu_device_t     *dev;
    uint32_t              refcount;
    struct ort_dev_entry *next;
} ort_dev_entry_t;

typedef struct ort_shard_out_binding {
    uint32_t node_out_idx;
    int32_t  map_mode;
    int32_t  axis;
    int64_t  slice_offset;
    int64_t  slice_extent;
} ort_shard_out_binding_t;

typedef struct ort_shard_desc {
    litenpu_model_t         *model;
    litenpu_model_t         *prefill_model;
    uint32_t                 num_inputs;
    uint32_t                 num_outputs;
    uint32_t                 prefill_rows;
    litenpu_io_info_t       *in_infos;
    litenpu_io_info_t       *out_infos;
    litenpu_io_info_t       *prefill_in_infos;
    litenpu_io_info_t       *prefill_out_infos;
    uint32_t                *in_node_indices;
    ort_shard_out_binding_t *out_bindings;
} ort_shard_desc_t;

typedef struct litenpu_ort_ctx_slot {
    litenpu_context_t        *ctx;
    litenpu_context_t        *prefill_ctx;
    litenpu_context_t        *shard_ctxs[LITENPU_ORT_MAX_SHARDS];
    litenpu_context_t        *shard_prefill_ctxs[LITENPU_ORT_MAX_SHARDS];
    uint32_t                  core_base;
    litenpu_tensor_view_t    *in_views;
    litenpu_tensor_view_t    *out_views;
    uint8_t                  *tail_in_buf;
    size_t                    tail_in_cap;
    uint8_t                  *tail_out_buf;
    size_t                    tail_out_cap;
    uint8_t                  *shard_scratch_buf;
    size_t                    shard_scratch_cap;
    bool                      in_use;
    struct litenpu_ort_ctx_slot *next;
    struct litenpu_ort_ctx_slot *prev;
    struct litenpu_ort_ctx_slot *next_free;
} litenpu_ort_ctx_slot_t;

struct litenpu_ort_kernel {
    const OrtApi              *ort_api;
    ort_dev_entry_t           *dev_entry;
    litenpu_device_t          *dev;
    litenpu_model_t           *model;
    litenpu_model_t           *prefill_model;
    litenpu_fallback_policy_t  fallback_policy;
    uint32_t                   timeout_ms;
    bool                       enable_hw_baking;
    uint32_t                   num_inputs;
    uint32_t                   num_outputs;
    uint32_t                   prefill_rows;
    bool                       dynamic_row_eligible;
    bool                       batch_split_enable;
    uint32_t                   batch_split_max_chunk;
    bool                       strip_batch_enable;
    uint32_t                   num_shards;
    uint32_t                   next_core_cursor;
    ort_shard_desc_t           shards[LITENPU_ORT_MAX_SHARDS];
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
    litenpu_io_info_t         *prefill_in_infos;
    litenpu_io_info_t         *prefill_out_infos;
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
static pthread_mutex_t    g_ort_dev_mu      = PTHREAD_MUTEX_INITIALIZER;
static ort_dev_entry_t   *g_ort_dev_list    = NULL;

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

static int ort_acquire_device_by_uri(
    const char        *uri,
    litenpu_device_t **dev_out,
    ort_dev_entry_t  **entry_out)
{
    ort_dev_entry_t *cur;
    litenpu_device_t *opened = NULL;
    ort_dev_entry_t *entry;
    int rc;

    if (uri == NULL || uri[0] == '\0' || dev_out == NULL || entry_out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    *dev_out = NULL;
    *entry_out = NULL;

    if (strlen(uri) >= sizeof(entry->uri)) {
        return litenpu_open_uri(uri, NULL, dev_out);
    }

    pthread_mutex_lock(&g_ort_dev_mu);
    for (cur = g_ort_dev_list; cur != NULL; cur = cur->next) {
        if (strcmp(cur->uri, uri) == 0 && cur->dev != NULL) {
            cur->refcount += 1u;
            *dev_out = cur->dev;
            *entry_out = cur;
            pthread_mutex_unlock(&g_ort_dev_mu);
            return LITENPU_OK;
        }
    }

    rc = litenpu_open_uri(uri, NULL, &opened);
    if (rc != LITENPU_OK || opened == NULL) {
        pthread_mutex_unlock(&g_ort_dev_mu);
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
    }

    entry = (ort_dev_entry_t *)calloc(1u, sizeof(*entry));
    if (entry == NULL) {
        pthread_mutex_unlock(&g_ort_dev_mu);
        litenpu_close(opened);
        return LITENPU_ERR_NO_MEM;
    }
    snprintf(entry->uri, sizeof(entry->uri), "%s", uri);
    entry->dev = opened;
    entry->refcount = 1u;
    entry->next = g_ort_dev_list;
    g_ort_dev_list = entry;
    *dev_out = opened;
    *entry_out = entry;
    pthread_mutex_unlock(&g_ort_dev_mu);
    return LITENPU_OK;
}

static int ort_acquire_device(
    const char        *device_uri,
    litenpu_device_t **dev_out,
    ort_dev_entry_t  **entry_out)
{
    const char *env_uri;
    const char *allow_mock;
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return ort_acquire_device_by_uri(device_uri, dev_out, entry_out);
    }

    env_uri = getenv("LITENPU_DEVICE_URI");
    if (env_uri != NULL && env_uri[0] != '\0') {
        return ort_acquire_device_by_uri(env_uri, dev_out, entry_out);
    }

    /* Reuse an already-open hardware device before probing fresh URIs. */
    pthread_mutex_lock(&g_ort_dev_mu);
    for (i = 0u; i < litenpu_adapter_hw_uri_count(); ++i) {
        const char *uri = litenpu_adapter_hw_uri(i);
        ort_dev_entry_t *cur;
        if (uri == NULL) {
            continue;
        }
        for (cur = g_ort_dev_list; cur != NULL; cur = cur->next) {
            if (strcmp(cur->uri, uri) == 0 && cur->dev != NULL) {
                cur->refcount += 1u;
                *dev_out = cur->dev;
                *entry_out = cur;
                pthread_mutex_unlock(&g_ort_dev_mu);
                return LITENPU_OK;
            }
        }
    }
    pthread_mutex_unlock(&g_ort_dev_mu);

    for (i = 0u; i < litenpu_adapter_hw_uri_count(); ++i) {
        const char *uri = litenpu_adapter_hw_uri(i);
        if (uri == NULL) {
            continue;
        }
        rc = ort_acquire_device_by_uri(uri, dev_out, entry_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }

    allow_mock = getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != NULL && strcmp(allow_mock, "1") == 0) {
        return ort_acquire_device_by_uri("mock://", dev_out, entry_out);
    }

    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
}

static void ort_release_device(litenpu_device_t *dev, ort_dev_entry_t *entry)
{
    litenpu_device_t *to_close = NULL;

    if (entry == NULL) {
        if (dev != NULL) {
            litenpu_close(dev);
        }
        return;
    }

    pthread_mutex_lock(&g_ort_dev_mu);
    if (entry->refcount > 0u) {
        entry->refcount -= 1u;
    }
    if (entry->refcount == 0u) {
        ort_dev_entry_t **pp = &g_ort_dev_list;
        while (*pp != NULL) {
            if (*pp == entry) {
                *pp = entry->next;
                break;
            }
            pp = &(*pp)->next;
        }
        to_close = entry->dev;
        entry->dev = NULL;
    } else {
        entry = NULL;
    }
    if (to_close != NULL) {
        litenpu_close(to_close);
    }
    pthread_mutex_unlock(&g_ort_dev_mu);

    free(entry);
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

static int ort_create_context_for_model_on_core(
    litenpu_ort_kernel_t  *kernel,
    const litenpu_model_t *model,
    uint32_t               preferred_core,
    litenpu_context_t    **ctx_out,
    char                  *err_buf,
    size_t                 err_cap)
{
    litenpu_context_cfg_t ccfg;
    litenpu_load_diag_t   diag;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy  = kernel->fallback_policy;
    ccfg.preferred_core   = preferred_core;
    ccfg.timeout_ms       = kernel->timeout_ms;
    ccfg.enable_hw_baking = kernel->enable_hw_baking;

    rc = litenpu_model_create_context_ex(model, &ccfg, ctx_out, &diag);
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

static int ort_create_context_for_model(
    litenpu_ort_kernel_t  *kernel,
    const litenpu_model_t *model,
    litenpu_context_t    **ctx_out,
    char                  *err_buf,
    size_t                 err_cap)
{
    return ort_create_context_for_model_on_core(
        kernel, model, LITENPU_CORE_ANY, ctx_out, err_buf, err_cap);
}

static uint32_t ort_shard_preferred_core(
    const litenpu_ort_kernel_t   *kernel,
    const litenpu_ort_ctx_slot_t *slot,
    uint32_t                      shard_idx)
{
    uint32_t ncores = (kernel != NULL && kernel->dev != NULL)
                          ? litenpu_get_num_cores(kernel->dev) : 1u;
    if (ncores > 1u && kernel != NULL && kernel->num_shards > 1u) {
        uint32_t base = (slot != NULL) ? slot->core_base : 0u;
        return (base + shard_idx) % ncores;
    }
    return LITENPU_CORE_ANY;
}

static int ort_create_context_for_kernel(
    litenpu_ort_kernel_t *kernel,
    litenpu_context_t   **ctx_out,
    char                 *err_buf,
    size_t                err_cap)
{
    return ort_create_context_for_model(kernel, kernel->model, ctx_out, err_buf, err_cap);
}

static void ort_destroy_single_slot(litenpu_ort_ctx_slot_t *slot)
{
    uint32_t s;
    if (slot == NULL) {
        return;
    }
    for (s = 0u; s < LITENPU_ORT_MAX_SHARDS; ++s) {
        if (slot->shard_prefill_ctxs[s] != NULL) {
            litenpu_context_destroy(slot->shard_prefill_ctxs[s]);
            slot->shard_prefill_ctxs[s] = NULL;
        }
        if (slot->shard_ctxs[s] != NULL) {
            litenpu_context_destroy(slot->shard_ctxs[s]);
            slot->shard_ctxs[s] = NULL;
        }
    }
    if (slot->prefill_ctx != NULL) {
        litenpu_context_destroy(slot->prefill_ctx);
        slot->prefill_ctx = NULL;
    }
    if (slot->ctx != NULL) {
        litenpu_context_destroy(slot->ctx);
        slot->ctx = NULL;
    }
    free(slot->tail_in_buf);
    free(slot->tail_out_buf);
    free(slot->shard_scratch_buf);
    free(slot->in_views);
    free(slot->out_views);
    free(slot);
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

    if (kernel->num_shards >= 2u) {
        uint32_t s;
        uint32_t ncores = (kernel->dev != NULL) ? litenpu_get_num_cores(kernel->dev) : 1u;
        uint32_t step = (ncores > 1u && (kernel->num_shards % ncores) != 0u)
                            ? kernel->num_shards : 1u;
#if defined(__GNUC__) || defined(__clang__)
        slot->core_base = __atomic_fetch_add(&kernel->next_core_cursor, step, __ATOMIC_RELAXED);
#else
        slot->core_base = kernel->next_core_cursor;
        kernel->next_core_cursor += step;
#endif
        for (s = 0u; s < kernel->num_shards; ++s) {
            uint32_t pref_core = ort_shard_preferred_core(kernel, slot, s);
            rc = ort_create_context_for_model_on_core(
                kernel, kernel->shards[s].model, pref_core,
                &slot->shard_ctxs[s], err_buf, err_cap);
            if (rc != LITENPU_OK) {
                ort_destroy_single_slot(slot);
                return rc;
            }
        }
    } else {
        rc = ort_create_context_for_kernel(kernel, &slot->ctx, err_buf, err_cap);
        if (rc != LITENPU_OK) {
            free(slot);
            return rc;
        }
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
    ort_destroy_single_slot(slot);
    return rc;
}

static void ort_destroy_slot_chain(litenpu_ort_ctx_slot_t *slot)
{
    while (slot != NULL) {
        litenpu_ort_ctx_slot_t *nxt = slot->next_free;
        ort_destroy_single_slot(slot);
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

static bool ort_io_row_geom(
    const litenpu_io_info_t *info,
    uint64_t                *rows_out,
    uint64_t                *cols_out)
{
    uint32_t elem_bytes;
    uint64_t rows = 1ULL;
    uint64_t cols;
    uint32_t d;

    if (info == NULL || rows_out == NULL || cols_out == NULL) {
        return false;
    }
    if (info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        info->ndim < 2u || info->ndim > 4u) {
        return false;
    }
    elem_bytes = litenpu_adapter_dtype_elem_bytes(info->dtype);
    if (elem_bytes == 0u) {
        return false;
    }
    cols = (uint64_t)info->shape[info->ndim - 1u];
    if (cols == 0ULL) {
        return false;
    }
    for (d = 0u; d + 1u < (uint32_t)info->ndim; ++d) {
        uint64_t dim = (uint64_t)info->shape[d];
        if (dim == 0ULL || rows > UINT64_MAX / dim) {
            return false;
        }
        rows *= dim;
    }
    if (rows > UINT64_MAX / cols ||
        (rows * cols) > UINT64_MAX / (uint64_t)elem_bytes ||
        rows * cols * (uint64_t)elem_bytes != (uint64_t)info->byte_size) {
        return false;
    }
    *rows_out = rows;
    *cols_out = cols;
    return true;
}

static bool ort_io_quant_compatible(
    const litenpu_io_info_t *base,
    const litenpu_io_info_t *pre)
{
    float diff;
    float base_abs;

    if (base == NULL || pre == NULL) {
        return false;
    }
    if (base->dtype != pre->dtype || base->zp != pre->zp ||
        base->prepack_kind != pre->prepack_kind) {
        return false;
    }
    diff = base->scale - pre->scale;
    if (diff < 0.0f) {
        diff = -diff;
    }
    base_abs = (base->scale >= 0.0f) ? base->scale : -base->scale;
    return diff <= 1e-6f * (1.0f + base_abs);
}

static size_t ort_align64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static void ort_fill_out_shape(
    litenpu_ort_out_shape_t *dst,
    const litenpu_io_info_t *info)
{
    size_t nd = (info->ndim >= 1u && info->ndim <= 4u) ? (size_t)info->ndim : 1u;
    size_t d;

    dst->ndim = (uint8_t)nd;
    for (d = 0u; d < 4u; ++d) {
        dst->dims[d] = (d < nd) ? (int64_t)info->shape[d] : 1;
    }
}

static void ort_copy_and_repeat_row0(
    uint8_t       *dst,
    const uint8_t *src,
    size_t         row_bytes,
    int64_t        valid_rows,
    int64_t        chunk_rows)
{
    int64_t r;

    memcpy(dst, src, (size_t)valid_rows * row_bytes);
    /* Repeat row 0 into padded tail slots to avoid degenerate all-zero RMSNorm rows. */
    for (r = valid_rows; r < chunk_rows; ++r) {
        memcpy(dst + (size_t)r * row_bytes, dst, row_bytes);
    }
}

typedef struct ort_model_pair_bundle {
    litenpu_model_t   *model;
    litenpu_model_t   *prefill_model;
    uint32_t           num_inputs;
    uint32_t           num_outputs;
    uint32_t           prefill_rows;
    bool               dynamic_row_eligible;
    litenpu_io_info_t *in_infos;
    litenpu_io_info_t *out_infos;
    litenpu_io_info_t *prefill_in_infos;
    litenpu_io_info_t *prefill_out_infos;
} ort_model_pair_bundle_t;

static void ort_model_pair_bundle_free(ort_model_pair_bundle_t *b)
{
    if (b == NULL) {
        return;
    }
    free(b->prefill_in_infos);
    free(b->prefill_out_infos);
    free(b->in_infos);
    free(b->out_infos);
    if (b->prefill_model != NULL) {
        litenpu_model_destroy(b->prefill_model);
    }
    if (b->model != NULL) {
        litenpu_model_destroy(b->model);
    }
    memset(b, 0, sizeof(*b));
}

/* Shared loader/validator for single-model and per-shard base (+ optional shared-weights
 * prefill sibling) packages. Enforces identical rank/geometry/quantization checks on both paths. */
static int ort_load_and_validate_model_pair(
    litenpu_device_t          *dev,
    const litenpu_model_cfg_t *mcfg,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const void                *prefill_blob,
    size_t                     prefill_bytes,
    bool                       require_non_empty_io,
    ort_model_pair_bundle_t   *out,
    char                      *err_buf,
    size_t                     err_cap)
{
    litenpu_load_diag_t diag;
    uint32_t idx;
    int rc;

    memset(out, 0, sizeof(*out));
    litenpu_load_diag_init(&diag);
    rc = litenpu_model_load_buffer_ex(dev, pkg_blob, pkg_bytes, mcfg, &out->model, &diag);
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
                ort_fallback_policy_name(mcfg->fallback_policy),
                (cause != NULL && cause[0] != '\0') ? cause : "unknown",
                (unsigned long long)diag.required_bytes,
                (unsigned long long)diag.available_bytes
            );
        }
        goto fail;
    }

    out->num_inputs           = litenpu_model_num_inputs(out->model);
    out->num_outputs          = litenpu_model_num_outputs(out->model);
    out->dynamic_row_eligible = (out->num_inputs > 0u && out->num_outputs > 0u);
    if (require_non_empty_io && !out->dynamic_row_eligible) {
        rc = LITENPU_ERR_INVALID_ARG;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Model has zero inputs or outputs");
        }
        goto fail;
    }

    if (out->num_inputs > 0u) {
        if ((uint64_t)out->num_inputs * (uint64_t)sizeof(*out->in_infos) > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        out->in_infos = (litenpu_io_info_t *)calloc(
            (size_t)out->num_inputs, sizeof(*out->in_infos));
        if (out->in_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        for (idx = 0u; idx < out->num_inputs; ++idx) {
            uint64_t rows = 0ULL, cols = 0ULL;
            rc = litenpu_model_get_input_info(out->model, idx, &out->in_infos[idx]);
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "Failed to query input metadata (rc=%d: %s)",
                             rc, ort_rc_text(rc));
                }
                goto fail;
            }
            if (!ort_io_row_geom(&out->in_infos[idx], &rows, &cols) || rows != 1ULL) {
                out->dynamic_row_eligible = false;
            }
        }
    }

    if (out->num_outputs > 0u) {
        if ((uint64_t)out->num_outputs * (uint64_t)sizeof(*out->out_infos) > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        out->out_infos = (litenpu_io_info_t *)calloc(
            (size_t)out->num_outputs, sizeof(*out->out_infos));
        if (out->out_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        for (idx = 0u; idx < out->num_outputs; ++idx) {
            uint64_t rows = 0ULL, cols = 0ULL;
            rc = litenpu_model_get_output_info(out->model, idx, &out->out_infos[idx]);
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "Failed to query output metadata (rc=%d: %s)",
                             rc, ort_rc_text(rc));
                }
                goto fail;
            }
            if (!ort_io_row_geom(&out->out_infos[idx], &rows, &cols) || rows != 1ULL) {
                out->dynamic_row_eligible = false;
            }
        }
    }

    if (prefill_blob != NULL && prefill_bytes > 0u) {
        uint64_t pre_rows = 0ULL;
        if (!out->dynamic_row_eligible) {
            rc = LITENPU_ERR_INVALID_ARG;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "prefill sibling package requires row-independent M=1 base package");
            }
            goto fail;
        }
        litenpu_load_diag_init(&diag);
        rc = litenpu_model_load_buffer_shared(
            dev, prefill_blob, prefill_bytes, mcfg, out->model, &out->prefill_model, &diag);
        if (rc != LITENPU_OK) {
            if (err_buf != NULL && err_cap > 0u) {
                const char *cause = litenpu_load_diag_cause_name(diag.cause);
                snprintf(
                    err_buf,
                    err_cap,
                    "prefill model load failed (rc=%d: %s; cause=%s, required=%llu, available=%llu)",
                    rc,
                    ort_rc_text(rc),
                    (cause != NULL && cause[0] != '\0') ? cause : "unknown",
                    (unsigned long long)diag.required_bytes,
                    (unsigned long long)diag.available_bytes
                );
            }
            goto fail;
        }
        if (litenpu_model_num_inputs(out->prefill_model) != out->num_inputs ||
            litenpu_model_num_outputs(out->prefill_model) != out->num_outputs) {
            rc = LITENPU_ERR_INVALID_ARG;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "prefill package IO count does not match base package");
            }
            goto fail;
        }
        out->prefill_in_infos = (litenpu_io_info_t *)calloc(
            (size_t)out->num_inputs, sizeof(*out->prefill_in_infos));
        out->prefill_out_infos = (litenpu_io_info_t *)calloc(
            (size_t)out->num_outputs, sizeof(*out->prefill_out_infos));
        if (out->prefill_in_infos == NULL || out->prefill_out_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        for (idx = 0u; idx < out->num_inputs; ++idx) {
            uint64_t b_rows = 0ULL, b_cols = 0ULL, p_rows = 0ULL, p_cols = 0ULL;
            rc = litenpu_model_get_input_info(out->prefill_model, idx, &out->prefill_in_infos[idx]);
            if (rc != LITENPU_OK ||
                out->prefill_in_infos[idx].ndim != out->in_infos[idx].ndim ||
                !ort_io_row_geom(&out->in_infos[idx], &b_rows, &b_cols) ||
                !ort_io_row_geom(&out->prefill_in_infos[idx], &p_rows, &p_cols) ||
                !ort_io_quant_compatible(&out->in_infos[idx], &out->prefill_in_infos[idx]) ||
                p_cols != b_cols || p_rows < 2ULL || p_rows > 0xFFFFFFFFULL) {
                rc = (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "prefill package input %u geometry/rank/quant incompatible", idx);
                }
                goto fail;
            }
            if (idx == 0u) {
                pre_rows = p_rows;
            } else if (p_rows != pre_rows) {
                rc = LITENPU_ERR_INVALID_ARG;
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "prefill package input %u row count mismatch", idx);
                }
                goto fail;
            }
        }
        for (idx = 0u; idx < out->num_outputs; ++idx) {
            uint64_t b_rows = 0ULL, b_cols = 0ULL, p_rows = 0ULL, p_cols = 0ULL;
            rc = litenpu_model_get_output_info(out->prefill_model, idx, &out->prefill_out_infos[idx]);
            if (rc != LITENPU_OK ||
                out->prefill_out_infos[idx].ndim != out->out_infos[idx].ndim ||
                !ort_io_row_geom(&out->out_infos[idx], &b_rows, &b_cols) ||
                !ort_io_row_geom(&out->prefill_out_infos[idx], &p_rows, &p_cols) ||
                !ort_io_quant_compatible(&out->out_infos[idx], &out->prefill_out_infos[idx]) ||
                p_cols != b_cols || p_rows != pre_rows) {
                rc = (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "prefill package output %u geometry/rank/quant incompatible", idx);
                }
                goto fail;
            }
        }
        out->prefill_rows = (uint32_t)pre_rows;
    }
    return LITENPU_OK;

fail_oom:
    if (err_buf != NULL && err_cap > 0u) {
        snprintf(err_buf, err_cap, "Out of memory allocating ORT model IO metadata");
    }
fail:
    ort_model_pair_bundle_free(out);
    return rc;
}

static int ort_kernel_create_with_prefill(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const void                *prefill_blob,
    size_t                     prefill_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    litenpu_ort_kernel_t *k;
    litenpu_model_cfg_t mcfg;
    ort_model_pair_bundle_t pair;
    litenpu_ort_ctx_slot_t *slot = NULL;
    uint32_t oi;
    int rc;

    memset(&pair, 0, sizeof(pair));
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

    rc = ort_acquire_device(device_uri, &k->dev, &k->dev_entry);
    if (rc != LITENPU_OK) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "device open failed (rc=%d: %s)", rc, ort_rc_text(rc));
        }
        goto fail;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = fallback_policy;
    mcfg.copy_pkg_blob   = true;

    rc = ort_load_and_validate_model_pair(
        k->dev, &mcfg, pkg_blob, pkg_bytes, prefill_blob, prefill_bytes,
        false, &pair, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        goto fail;
    }

    k->fallback_policy       = fallback_policy;
    k->timeout_ms            = mcfg.timeout_ms;
    k->enable_hw_baking      = mcfg.enable_hw_baking;
    k->batch_split_enable    = true;
    k->batch_split_max_chunk = LITENPU_ORT_MAX_BATCH_ITEMS;
    k->strip_batch_enable    = true;
    k->model                 = pair.model;
    k->prefill_model         = pair.prefill_model;
    k->num_inputs            = pair.num_inputs;
    k->num_outputs           = pair.num_outputs;
    k->prefill_rows          = pair.prefill_rows;
    k->dynamic_row_eligible  = pair.dynamic_row_eligible;
    k->in_infos              = pair.in_infos;
    k->out_infos             = pair.out_infos;
    k->prefill_in_infos      = pair.prefill_in_infos;
    k->prefill_out_infos     = pair.prefill_out_infos;
    memset(&pair, 0, sizeof(pair));

    if (k->num_outputs > 0u) {
        if ((uint64_t)k->num_outputs * (uint64_t)sizeof(*k->out_shapes) > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT output shape cache");
            }
            goto fail;
        }
        k->out_shapes = (litenpu_ort_out_shape_t *)calloc(
            (size_t)k->num_outputs, sizeof(*k->out_shapes));
        if (k->out_shapes == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT output shape cache");
            }
            goto fail;
        }
        for (oi = 0u; oi < k->num_outputs; ++oi) {
            ort_fill_out_shape(&k->out_shapes[oi], &k->out_infos[oi]);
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
    ort_model_pair_bundle_free(&pair);
    free(k->prefill_in_infos);
    k->prefill_in_infos = NULL;
    free(k->prefill_out_infos);
    k->prefill_out_infos = NULL;
    free(k->out_shapes);
    k->out_shapes = NULL;
    free(k->in_infos);
    k->in_infos = NULL;
    free(k->out_infos);
    k->out_infos = NULL;
    if (k->prefill_model != NULL) {
        litenpu_model_destroy(k->prefill_model);
        k->prefill_model = NULL;
    }
    if (k->model != NULL) {
        litenpu_model_destroy(k->model);
        k->model = NULL;
    }
    if (k->dev != NULL || k->dev_entry != NULL) {
        ort_release_device(k->dev, k->dev_entry);
        k->dev = NULL;
        k->dev_entry = NULL;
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

static int ort_kernel_create_internal(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    return ort_kernel_create_with_prefill(
        device_uri, pkg_blob, pkg_bytes, NULL, 0u, fallback_policy,
        kernel_out, err_buf, err_cap);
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
        ort_destroy_single_slot(slot);
        slot = nxt;
    }
    {
        uint32_t s;
        for (s = 0u; s < LITENPU_ORT_MAX_SHARDS; ++s) {
            free(kernel->shards[s].in_infos);
            free(kernel->shards[s].out_infos);
            free(kernel->shards[s].prefill_in_infos);
            free(kernel->shards[s].prefill_out_infos);
            free(kernel->shards[s].in_node_indices);
            free(kernel->shards[s].out_bindings);
            if (kernel->shards[s].prefill_model != NULL) {
                litenpu_model_destroy(kernel->shards[s].prefill_model);
                kernel->shards[s].prefill_model = NULL;
            }
            if (kernel->shards[s].model != NULL) {
                litenpu_model_destroy(kernel->shards[s].model);
                kernel->shards[s].model = NULL;
            }
        }
    }
    free(kernel->prefill_in_infos);
    kernel->prefill_in_infos = NULL;
    free(kernel->prefill_out_infos);
    kernel->prefill_out_infos = NULL;
    free(kernel->out_shapes);
    kernel->out_shapes = NULL;
    free(kernel->in_infos);
    kernel->in_infos = NULL;
    free(kernel->out_infos);
    kernel->out_infos = NULL;
    if (kernel->prefill_model != NULL) {
        litenpu_model_destroy(kernel->prefill_model);
        kernel->prefill_model = NULL;
    }
    if (kernel->model != NULL) {
        litenpu_model_destroy(kernel->model);
        kernel->model = NULL;
    }
    if (kernel->dev != NULL || kernel->dev_entry != NULL) {
        ort_release_device(kernel->dev, kernel->dev_entry);
        kernel->dev = NULL;
        kernel->dev_entry = NULL;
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

static bool ort_read_attr_i64(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    int64_t             *val_out)
{
    int64_t v = 0;
    OrtStatus *st;

    if (api == NULL || api->KernelInfoGetAttribute_int64 == NULL ||
        info == NULL || val_out == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttribute_int64(info, attr_name, &v);
    if (st != NULL) {
        ort_release_status(api, st);
        return false;
    }
    *val_out = v;
    return true;
}

static bool ort_read_attr_i64_array(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    int64_t            **vals_out,
    size_t              *count_out)
{
    size_t cnt = 0u;
    int64_t *buf;
    OrtStatus *st;

    *vals_out = NULL;
    *count_out = 0u;
    if (api == NULL || api->KernelInfoGetAttributeArray_int64 == NULL || info == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttributeArray_int64(info, attr_name, NULL, &cnt);
    if (st != NULL) {
        ort_release_status(api, st);
        return false;
    }
    if (cnt == 0u) {
        return true;
    }
    buf = (int64_t *)malloc(cnt * sizeof(int64_t));
    if (buf == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttributeArray_int64(info, attr_name, buf, &cnt);
    if (st != NULL) {
        ort_release_status(api, st);
        free(buf);
        return false;
    }
    *vals_out = buf;
    *count_out = cnt;
    return true;
}

static OrtStatus *ort_read_attr_tensor_bytes(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    uint8_t            **buf_out,
    size_t              *len_out,
    bool                *found_out)
{
    OrtAllocator *alloc = NULL;
    OrtValue *tval = NULL;
    OrtTensorTypeAndShapeInfo *tsi = NULL;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t elem_count = 0u;
    void *data_ptr = NULL;
    uint8_t *copy = NULL;
    OrtStatus *st;

    *buf_out = NULL;
    *len_out = 0u;
    *found_out = false;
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
    if (st != NULL || alloc == NULL) {
        return st;
    }
    st = api->KernelInfoGetAttribute_tensor(info, attr_name, alloc, &tval);
    if (st != NULL) {
        ort_release_status(api, st);
        return NULL;
    }
    if (tval == NULL) {
        return NULL;
    }
    *found_out = true;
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
            api, ORT_INVALID_ARGUMENT,
            "LiteNPUSubgraph tensor package attribute must be a non-empty UINT8 tensor");
    }
    st = api->GetTensorMutableData(tval, &data_ptr);
    if (st != NULL || data_ptr == NULL) {
        api->ReleaseValue(tval);
        return (st != NULL) ? st : ort_make_status(api, ORT_FAIL, "Package tensor data is NULL");
    }
    copy = (uint8_t *)malloc(elem_count);
    if (copy == NULL) {
        api->ReleaseValue(tval);
        return ort_make_status(api, ORT_FAIL, "Out of memory copying package tensor");
    }
    memcpy(copy, data_ptr, elem_count);
    api->ReleaseValue(tval);
    *buf_out = copy;
    *len_out = elem_count;
    return NULL;
}

static OrtStatus *ort_try_create_from_tensor_attr(
    const OrtApi              *api,
    const OrtKernelInfo       *info,
    const char                *uri,
    litenpu_fallback_policy_t  policy,
    litenpu_ort_kernel_t     **kernel_out,
    bool                      *attr_found_out)
{
    uint8_t *base_buf = NULL;
    size_t base_len = 0u;
    uint8_t *pre_buf = NULL;
    size_t pre_len = 0u;
    bool pre_found = false;
    OrtStatus *st;
    int rc;

    *attr_found_out = false;
    st = ort_read_attr_tensor_bytes(
        api, info, "litenpu_pkg_tensor", &base_buf, &base_len, attr_found_out);
    if (st != NULL || !(*attr_found_out)) {
        free(base_buf);
        return st;
    }
    st = ort_read_attr_tensor_bytes(
        api, info, "litenpu_pkg_prefill_tensor", &pre_buf, &pre_len, &pre_found);
    if (st != NULL) {
        free(base_buf);
        free(pre_buf);
        return st;
    }
    {
        char detail[256];
        detail[0] = '\0';
        rc = ort_kernel_create_with_prefill(
            uri, base_buf, base_len, pre_found ? pre_buf : NULL, pre_found ? pre_len : 0u,
            policy, kernel_out, detail, sizeof(detail));
        free(pre_buf);
        free(base_buf);
        if (rc != LITENPU_OK) {
            char msg[512];
            if (detail[0] != '\0') {
                snprintf(
                    msg, sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc, ort_rc_text(rc), detail);
            } else {
                snprintf(
                    msg, sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc, ort_rc_text(rc));
            }
            return ort_make_status(api, ORT_FAIL, msg);
        }
    }
    return NULL;
}

static uint8_t *ort_read_pkg_file(
    const char *raw_path,
    size_t     *len_out,
    char       *err_buf,
    size_t      err_cap)
{
    char resolved[1024];
    const char *open_path = raw_path;
    const char *pkg_dir;
    FILE *f;
    long sz;
    uint8_t *buf;

    *len_out = 0u;
    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (raw_path == NULL || raw_path[0] == '\0') {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "empty package file path");
        }
        return NULL;
    }
    pkg_dir = getenv("LITENPU_ORT_PKG_DIR");
    if (raw_path[0] != '/' && pkg_dir != NULL && pkg_dir[0] != '\0') {
        int n = snprintf(resolved, sizeof(resolved), "%s/%s", pkg_dir, raw_path);
        if (n <= 0 || (size_t)n >= sizeof(resolved)) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "resolved package path too long");
            }
            return NULL;
        }
        open_path = resolved;
    }

    f = fopen(open_path, "rb");
    if (f == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "failed to open package file '%.180s'", open_path);
        }
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "failed to seek package file '%.180s'", open_path);
        }
        return NULL;
    }
    sz = ftell(f);
    if (sz <= 0 || (uint64_t)sz > 0xFFFFFFFFULL) {
        fclose(f);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "invalid package file size (%ld) for '%.160s'", sz, open_path);
        }
        return NULL;
    }
    rewind(f);
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "out of memory reading package file '%.180s'", open_path);
        }
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "short read on package file '%.180s'", open_path);
        }
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static OrtStatus *ort_create_sharded_kernel_v2(
    const OrtApi              *api,
    const OrtKernelInfo       *info,
    const char                *uri,
    litenpu_fallback_policy_t  policy,
    uint32_t                   num_shards,
    bool                       batch_split_enable,
    uint32_t                   batch_split_max_chunk,
    bool                       strip_batch_enable,
    litenpu_ort_kernel_t     **kernel_out)
{
    int64_t *in_offsets = NULL;
    int64_t *in_indices = NULL;
    int64_t *out_offsets = NULL;
    int64_t *out_map = NULL;
    size_t in_off_cnt = 0u, in_idx_cnt = 0u, out_off_cnt = 0u, out_map_cnt = 0u;
    litenpu_ort_kernel_t *k = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_ort_ctx_slot_t *slot = NULL;
    uint32_t max_node_in = 0u;
    uint32_t max_node_out = 0u;
    uint32_t s;
    bool has_any_prefill = false;
    uint32_t common_pre_rows = 0u;
    char detail[256];
    OrtStatus *st = NULL;
    int rc = LITENPU_OK;

    *kernel_out = NULL;
    detail[0] = '\0';

    if (num_shards < 2u || num_shards > LITENPU_ORT_MAX_SHARDS) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "num_shards out of range [2, 8]");
    }
    if (!ort_read_attr_i64_array(api, info, "shard_in_offsets", &in_offsets, &in_off_cnt) ||
        !ort_read_attr_i64_array(api, info, "shard_in_indices", &in_indices, &in_idx_cnt) ||
        !ort_read_attr_i64_array(api, info, "shard_out_offsets", &out_offsets, &out_off_cnt) ||
        !ort_read_attr_i64_array(api, info, "shard_out_map", &out_map, &out_map_cnt)) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Missing shard IO map attributes");
        goto fail;
    }
    if (in_off_cnt != (size_t)num_shards + 1u ||
        out_off_cnt != (size_t)num_shards + 1u ||
        in_offsets[0] != 0 || out_offsets[0] != 0 ||
        in_offsets[num_shards] < 0 || out_offsets[num_shards] < 0 ||
        (out_map_cnt % (size_t)LITENPU_ORT_OUT_MAP_TUPLE_LEN) != 0u ||
        (size_t)in_offsets[num_shards] != in_idx_cnt ||
        (size_t)out_offsets[num_shards] != (out_map_cnt / (size_t)LITENPU_ORT_OUT_MAP_TUPLE_LEN)) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Malformed shard IO offset arrays");
        goto fail;
    }

    k = (litenpu_ort_kernel_t *)calloc(1u, sizeof(*k));
    if (k == NULL) {
        st = ort_make_status(api, ORT_FAIL, "Out of memory allocating sharded ORT kernel");
        goto fail;
    }
    if (pthread_mutex_init(&k->mu, NULL) != 0) {
        st = ort_make_status(api, ORT_FAIL, "Failed to initialize ORT kernel mutex");
        goto fail;
    }
    k->mu_init = true;
    if (pthread_cond_init(&k->cond, NULL) != 0) {
        st = ort_make_status(api, ORT_FAIL, "Failed to initialize ORT kernel condvar");
        goto fail;
    }
    k->cond_init = true;

    rc = ort_acquire_device(uri, &k->dev, &k->dev_entry);
    if (rc != LITENPU_OK) {
        char msg[256];
        snprintf(msg, sizeof(msg), "sharded device open failed (rc=%d: %s)", rc, ort_rc_text(rc));
        st = ort_make_status(api, ORT_FAIL, msg);
        goto fail;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy     = policy;
    mcfg.copy_pkg_blob       = true;
    k->fallback_policy       = policy;
    k->timeout_ms            = mcfg.timeout_ms;
    k->enable_hw_baking      = mcfg.enable_hw_baking;
    k->batch_split_enable    = batch_split_enable;
    k->batch_split_max_chunk = batch_split_max_chunk;
    k->strip_batch_enable    = strip_batch_enable;
    k->num_shards            = num_shards;
    k->dynamic_row_eligible  = true;

    for (s = 0u; s < num_shards; ++s) {
        ort_shard_desc_t *sd = &k->shards[s];
        ort_model_pair_bundle_t pair;
        char attr_t[64], attr_p[64], attr_pt[64], attr_pp[64];
        uint8_t *pkg_buf = NULL, *pre_buf = NULL;
        size_t pkg_len = 0u, pre_len = 0u;
        bool pkg_found = false, pre_found = false;
        int64_t in_b = in_offsets[s], in_e = in_offsets[s + 1u];
        int64_t out_b = out_offsets[s], out_e = out_offsets[s + 1u];
        uint32_t j;

        if (in_b < 0 || in_e < in_b || out_b < 0 || out_e < out_b) {
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid monotonic shard IO offsets");
            goto fail;
        }
        snprintf(attr_t,  sizeof(attr_t),  "shard_%u_pkg_tensor", s);
        snprintf(attr_p,  sizeof(attr_p),  "shard_%u_pkg_path", s);
        snprintf(attr_pt, sizeof(attr_pt), "shard_%u_prefill_tensor", s);
        snprintf(attr_pp, sizeof(attr_pp), "shard_%u_prefill_path", s);

        st = ort_read_attr_tensor_bytes(api, info, attr_t, &pkg_buf, &pkg_len, &pkg_found);
        if (st != NULL) {
            free(pkg_buf);
            goto fail;
        }
        if (!pkg_found) {
            char *pstr = ort_read_attr_cstr(api, info, attr_p);
            char io_err[256];
            if (pstr == NULL) {
                char msg[160];
                snprintf(msg, sizeof(msg), "Missing shard %u package attribute", s);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            pkg_buf = ort_read_pkg_file(pstr, &pkg_len, io_err, sizeof(io_err));
            free(pstr);
            if (pkg_buf == NULL) {
                char msg[512];
                snprintf(msg, sizeof(msg), "shard %u pkg load failed: %s", s, io_err);
                st = ort_make_status(api, ORT_FAIL, msg);
                goto fail;
            }
        }
        st = ort_read_attr_tensor_bytes(api, info, attr_pt, &pre_buf, &pre_len, &pre_found);
        if (st != NULL) {
            free(pkg_buf);
            free(pre_buf);
            goto fail;
        }
        if (!pre_found) {
            char *ppstr = ort_read_attr_cstr(api, info, attr_pp);
            if (ppstr != NULL) {
                char io_err[256];
                pre_buf = ort_read_pkg_file(ppstr, &pre_len, io_err, sizeof(io_err));
                free(ppstr);
                if (pre_buf == NULL) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "shard %u prefill load failed: %s", s, io_err);
                    free(pkg_buf);
                    st = ort_make_status(api, ORT_FAIL, msg);
                    goto fail;
                }
                pre_found = true;
            }
        }

        if (s == 0u) {
            has_any_prefill = pre_found;
        } else if (pre_found != has_any_prefill) {
            free(pkg_buf);
            free(pre_buf);
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "All shards must match prefill presence");
            goto fail;
        }

        detail[0] = '\0';
        rc = ort_load_and_validate_model_pair(
            k->dev, &mcfg, pkg_buf, pkg_len,
            pre_found ? pre_buf : NULL, pre_found ? pre_len : 0u,
            true, &pair, detail, sizeof(detail));
        free(pkg_buf);
        free(pre_buf);
        if (rc != LITENPU_OK) {
            char msg[384];
            OrtErrorCode code = (rc == LITENPU_ERR_INVALID_ARG) ? ORT_INVALID_ARGUMENT : ORT_FAIL;
            snprintf(msg, sizeof(msg), "shard %u load failed: %s",
                     s, (detail[0] != '\0') ? detail : ort_rc_text(rc));
            st = ort_make_status(api, code, msg);
            goto fail;
        }

        sd->model             = pair.model;
        sd->prefill_model     = pair.prefill_model;
        sd->num_inputs        = pair.num_inputs;
        sd->num_outputs       = pair.num_outputs;
        sd->prefill_rows      = pair.prefill_rows;
        sd->in_infos          = pair.in_infos;
        sd->out_infos         = pair.out_infos;
        sd->prefill_in_infos  = pair.prefill_in_infos;
        sd->prefill_out_infos = pair.prefill_out_infos;
        if (!pair.dynamic_row_eligible) {
            k->dynamic_row_eligible = false;
        }

        if ((int64_t)sd->num_inputs != (in_e - in_b) ||
            (int64_t)sd->num_outputs != (out_e - out_b)) {
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Shard model IO count mismatches shard map");
            goto fail;
        }
        sd->in_node_indices = (uint32_t *)calloc(sd->num_inputs, sizeof(*sd->in_node_indices));
        sd->out_bindings    = (ort_shard_out_binding_t *)calloc(sd->num_outputs, sizeof(*sd->out_bindings));
        if (!sd->in_node_indices || !sd->out_bindings) {
            st = ort_make_status(api, ORT_FAIL, "Out of memory allocating shard IO bindings");
            goto fail;
        }
        for (j = 0u; j < sd->num_inputs; ++j) {
            int64_t ni = in_indices[(size_t)in_b + j];
            if (ni < 0 || ni > 1024) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid shard input index");
                goto fail;
            }
            sd->in_node_indices[j] = (uint32_t)ni;
            if ((uint32_t)ni + 1u > max_node_in) {
                max_node_in = (uint32_t)ni + 1u;
            }
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            size_t base_m = ((size_t)out_b + j) * (size_t)LITENPU_ORT_OUT_MAP_TUPLE_LEN;
            ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            if (out_map[base_m + 0u] < 0 || out_map[base_m + 0u] > 1024) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid shard node_out_idx");
                goto fail;
            }
            ob->node_out_idx = (uint32_t)out_map[base_m + 0u];
            ob->map_mode     = (int32_t)out_map[base_m + 1u];
            ob->axis         = (int32_t)out_map[base_m + 2u];
            ob->slice_offset = out_map[base_m + 3u];
            ob->slice_extent = out_map[base_m + 4u];
            if (ob->map_mode != LITENPU_ORT_OUT_MAP_WHOLE &&
                ob->map_mode != LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Unsupported shard map_mode");
                goto fail;
            }
            if (ob->node_out_idx + 1u > max_node_out) {
                max_node_out = ob->node_out_idx + 1u;
            }
            if (ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                int32_t ax = (ob->axis < 0) ? ((int32_t)sd->out_infos[j].ndim + ob->axis) : ob->axis;
                if (ax < 0 || ax >= (int32_t)sd->out_infos[j].ndim ||
                    ax != (int32_t)sd->out_infos[j].ndim - 1) {
                    k->dynamic_row_eligible = false;
                }
            }
        }
        if (pre_found) {
            if (s == 0u) {
                common_pre_rows = sd->prefill_rows;
            } else if (sd->prefill_rows != common_pre_rows) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "shard prefill_rows mismatch across shards");
                goto fail;
            }
        }
    }

    if (max_node_in == 0u || max_node_out == 0u) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sharded kernel has zero inputs or outputs");
        goto fail;
    }
    if (has_any_prefill && !k->dynamic_row_eligible) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sharded prefill requires M=1 row-independent shards");
        goto fail;
    }
    k->num_inputs   = max_node_in;
    k->num_outputs  = max_node_out;
    k->prefill_rows = common_pre_rows;
    k->in_infos     = (litenpu_io_info_t *)calloc(k->num_inputs, sizeof(*k->in_infos));
    k->out_infos    = (litenpu_io_info_t *)calloc(k->num_outputs, sizeof(*k->out_infos));
    k->out_shapes   = (litenpu_ort_out_shape_t *)calloc(k->num_outputs, sizeof(*k->out_shapes));
    if (!k->in_infos || !k->out_infos || !k->out_shapes) {
        st = ort_make_status(api, ORT_FAIL, "Out of memory allocating sharded node IO metadata");
        goto fail;
    }

    /* Populate node-level input infos and validate shared inputs are geometry/quant compatible. */
    {
        uint32_t ni;
        for (ni = 0u; ni < k->num_inputs; ++ni) {
            bool seen = false;
            for (s = 0u; s < num_shards; ++s) {
                const ort_shard_desc_t *sd = &k->shards[s];
                uint32_t j;
                for (j = 0u; j < sd->num_inputs; ++j) {
                    if (sd->in_node_indices[j] != ni) {
                        continue;
                    }
                    if (!seen) {
                        k->in_infos[ni] = sd->in_infos[j];
                        seen = true;
                    } else if (sd->in_infos[j].ndim != k->in_infos[ni].ndim ||
                               sd->in_infos[j].byte_size != k->in_infos[ni].byte_size) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Shared shard input shape mismatch");
                        goto fail;
                    }
                }
            }
            if (!seen) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Unmapped node input in shard_in_indices");
                goto fail;
            }
        }
    }

    /* Populate node-level output infos/shapes and verify exact contiguous slice coverage. */
    {
        uint32_t oi;
        for (oi = 0u; oi < k->num_outputs; ++oi) {
            bool have_any = false;
            int32_t oi_mode = -1;
            int32_t oi_axis = -1;
            uint32_t whole_cnt = 0u;
            int64_t iv_off[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
            int64_t iv_end[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
            uint32_t iv_cnt = 0u;

            for (s = 0u; s < num_shards; ++s) {
                const ort_shard_desc_t *sd = &k->shards[s];
                uint32_t j;
                for (j = 0u; j < sd->num_outputs; ++j) {
                    const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
                    const litenpu_io_info_t *info_j = &sd->out_infos[j];
                    if (ob->node_out_idx != oi) {
                        continue;
                    }
                    if (!have_any) {
                        k->out_infos[oi] = *info_j;
                        oi_mode = ob->map_mode;
                        have_any = true;
                    } else if (ob->map_mode != oi_mode) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Mixed WHOLE and SLICE_AXIS on same output");
                        goto fail;
                    }
                    if (ob->map_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                        whole_cnt += 1u;
                    } else {
                        int32_t ax = (ob->axis < 0) ? ((int32_t)info_j->ndim + ob->axis) : ob->axis;
                        uint32_t d;
                        if (ax < 0 || ax >= (int32_t)info_j->ndim ||
                            ob->slice_offset < 0 || ob->slice_extent <= 0 ||
                            ob->slice_offset > (INT64_MAX - ob->slice_extent) ||
                            (int64_t)info_j->shape[ax] != ob->slice_extent ||
                            iv_cnt >= (uint32_t)(LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO)) {
                            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid shard output slice bounds");
                            goto fail;
                        }
                        if (oi_axis < 0) {
                            oi_axis = ax;
                        } else if (ax != oi_axis || info_j->ndim != k->out_infos[oi].ndim ||
                                   !ort_io_quant_compatible(&k->out_infos[oi], info_j)) {
                            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Incompatible sliced shard outputs");
                            goto fail;
                        }
                        for (d = 0u; d < info_j->ndim; ++d) {
                            if ((int32_t)d != ax && info_j->shape[d] != k->out_infos[oi].shape[d]) {
                                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sliced output non-axis dim mismatch");
                                goto fail;
                            }
                        }
                        iv_off[iv_cnt] = ob->slice_offset;
                        iv_end[iv_cnt] = ob->slice_offset + ob->slice_extent;
                        iv_cnt += 1u;
                    }
                }
            }
            if (!have_any) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Unmapped node output in shard_out_map");
                goto fail;
            }
            if (oi_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                if (whole_cnt != 1u) {
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, "WHOLE output mapped by != 1 shard");
                    goto fail;
                }
            } else {
                uint32_t eb = litenpu_adapter_dtype_elem_bytes(k->out_infos[oi].dtype);
                uint64_t elems = 1ULL;
                int64_t cursor = 0;
                uint32_t a, b, d;
                /* Sort slice intervals and verify exact [0 .. total) partition (no gap/overlap). */
                for (a = 0u; a < iv_cnt; ++a) {
                    for (b = a + 1u; b < iv_cnt; ++b) {
                        if (iv_off[b] < iv_off[a]) {
                            int64_t to = iv_off[a], te = iv_end[a];
                            iv_off[a] = iv_off[b]; iv_end[a] = iv_end[b];
                            iv_off[b] = to;        iv_end[b] = te;
                        }
                    }
                }
                for (a = 0u; a < iv_cnt; ++a) {
                    if (iv_off[a] != cursor || iv_end[a] <= cursor) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Output slices have gap or overlap");
                        goto fail;
                    }
                    cursor = iv_end[a];
                }
                if (eb == 0u || cursor <= 0 || cursor > 0xFFFFFFFFLL) {
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid sliced output extent");
                    goto fail;
                }
                k->out_infos[oi].shape[oi_axis] = (uint32_t)cursor;
                for (d = 0u; d < k->out_infos[oi].ndim; ++d) {
                    uint64_t dim_v = (uint64_t)k->out_infos[oi].shape[d];
                    if (dim_v == 0ULL || elems > (0xFFFFFFFFULL / dim_v)) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sliced output element count overflow");
                        goto fail;
                    }
                    elems *= dim_v;
                }
                if (elems > (0xFFFFFFFFULL / (uint64_t)eb)) {
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sliced output byte_size overflow");
                    goto fail;
                }
                k->out_infos[oi].byte_size = (uint32_t)(elems * (uint64_t)eb);
            }
            ort_fill_out_shape(&k->out_shapes[oi], &k->out_infos[oi]);
        }
    }

    rc = ort_alloc_slot(k, &slot, detail, sizeof(detail));
    if (rc != LITENPU_OK) {
        char msg[384];
        snprintf(msg, sizeof(msg), "sharded slot alloc failed: %s",
                 (detail[0] != '\0') ? detail : ort_rc_text(rc));
        st = ort_make_status(api, ORT_FAIL, msg);
        goto fail;
    }
    k->slots = slot;
    k->free_slots = slot;
    k->idle_slots = 1u;
    k->ort_api = api;
    *kernel_out = k;
    free(in_offsets);
    free(in_indices);
    free(out_offsets);
    free(out_map);
    return NULL;

fail:
    free(in_offsets);
    free(in_indices);
    free(out_offsets);
    free(out_map);
    if (k != NULL) {
        litenpu_ort_custom_op_destroy(k);
    }
    return st;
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
    char *pkg_path = NULL;
    char *prefill_path = NULL;
    size_t blob_len = 0u;
    litenpu_fallback_policy_t policy = LITENPU_FALLBACK_DISABLED;
    litenpu_ort_kernel_t *k = NULL;
    bool tensor_attr_found = false;
    bool batch_split_enable = true;
    uint32_t batch_split_max_chunk = LITENPU_ORT_MAX_BATCH_ITEMS;
    bool strip_batch_enable = true;
    int64_t attr_i64 = 0;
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

    if (ort_read_attr_i64(api, info, "batch_split_enable", &attr_i64)) {
        batch_split_enable = (attr_i64 != 0);
    }
    if (ort_read_attr_i64(api, info, "batch_split_max_chunk", &attr_i64)) {
        if (attr_i64 <= 0) {
            free(uri);
            return ort_make_status(api, ORT_INVALID_ARGUMENT,
                                   "batch_split_max_chunk must be >= 1");
        }
        batch_split_max_chunk = (attr_i64 > (int64_t)LITENPU_ORT_MAX_BATCH_ITEMS)
                                    ? (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS
                                    : (uint32_t)attr_i64;
    }
    if (ort_read_attr_i64(api, info, "strip_batch_enable", &attr_i64)) {
        strip_batch_enable = (attr_i64 != 0);
    }
    if (ort_read_attr_i64(api, info, "num_shards", &attr_i64) && attr_i64 >= 2) {
        if (attr_i64 > (int64_t)LITENPU_ORT_MAX_SHARDS) {
            free(uri);
            return ort_make_status(api, ORT_INVALID_ARGUMENT, "num_shards exceeds LITENPU_ORT_MAX_SHARDS");
        }
        st = ort_create_sharded_kernel_v2(
            api, info, uri, policy, (uint32_t)attr_i64,
            batch_split_enable, batch_split_max_chunk, strip_batch_enable, &k);
        free(uri);
        if (st != NULL) {
            return st;
        }
        *kernel_out = k;
        return NULL;
    }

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
        k->batch_split_enable = batch_split_enable;
        k->batch_split_max_chunk = batch_split_max_chunk;
        k->strip_batch_enable = strip_batch_enable;
        k->ort_api = api;
        *kernel_out = k;
        return NULL;
    }

    blob = ort_read_attr_bytes(api, info, "litenpu_pkg_blob", &blob_len);
    if (blob != NULL && blob_len > 0u) {
        /* Real ORT KernelInfoGetAttribute_string appends a trailing NUL byte to size. */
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
        free(uri);
        if (k == NULL) {
            return ort_make_status(api, ORT_FAIL, "LiteNPUSubgraph kernel init failed");
        }
        k->batch_split_enable = batch_split_enable;
        k->batch_split_max_chunk = batch_split_max_chunk;
        k->strip_batch_enable = strip_batch_enable;
        k->ort_api = api;
        *kernel_out = k;
        return NULL;
    }
    free(blob);

    /* External .pkg.bin path (+ optional shared-weights sibling prefill package). */
    pkg_path = ort_read_attr_cstr(api, info, "litenpu_pkg_path");
    if (pkg_path == NULL) {
        free(uri);
        return ort_make_status(
            api,
            ORT_FAIL,
            "Missing LiteNPUSubgraph package attribute (litenpu_pkg_tensor / litenpu_pkg_blob / litenpu_pkg_path)"
        );
    }
    prefill_path = ort_read_attr_cstr(api, info, "litenpu_pkg_prefill_path");
    {
        char io_err[256];
        char detail[256];
        size_t pkg_len = 0u;
        size_t prefill_len = 0u;
        uint8_t *pkg_buf = ort_read_pkg_file(pkg_path, &pkg_len, io_err, sizeof(io_err));
        uint8_t *prefill_buf = NULL;

        if (pkg_buf == NULL) {
            char msg[512];
            snprintf(msg, sizeof(msg), "LiteNPUSubgraph litenpu_pkg_path load failed: %s", io_err);
            free(prefill_path);
            free(pkg_path);
            free(uri);
            return ort_make_status(api, ORT_FAIL, msg);
        }
        if (prefill_path != NULL) {
            prefill_buf = ort_read_pkg_file(prefill_path, &prefill_len, io_err, sizeof(io_err));
            if (prefill_buf == NULL) {
                char msg[512];
                snprintf(msg, sizeof(msg),
                         "LiteNPUSubgraph litenpu_pkg_prefill_path load failed: %s", io_err);
                free(pkg_buf);
                free(prefill_path);
                free(pkg_path);
                free(uri);
                return ort_make_status(api, ORT_FAIL, msg);
            }
        }
        detail[0] = '\0';
        rc = ort_kernel_create_with_prefill(
            uri, pkg_buf, pkg_len, prefill_buf, prefill_len, policy, &k, detail, sizeof(detail));
        free(prefill_buf);
        free(pkg_buf);
        free(prefill_path);
        free(pkg_path);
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
    k->batch_split_enable = batch_split_enable;
    k->batch_split_max_chunk = batch_split_max_chunk;
    k->strip_batch_enable = strip_batch_enable;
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
    /* ORT C API exposes no strides; NULL selects the framework-dense shared path. */
    {
        const litenpu_adapter_view_layout_t choice = litenpu_adapter_select_view_layout(
            info, mapped, (uint32_t)ndim, view->shape, NULL, NULL);
        view->layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                           ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                           : (uint8_t)LITENPU_IO_LAYOUT_RAW;
    }
    view->ndim   = (uint32_t)ndim;
    return NULL;
}

static void ort_configure_strip_view(
    litenpu_tensor_view_t   *dst,
    const litenpu_io_info_t *info,
    uint8_t                  dtype,
    void                    *data_ptr)
{
    uint32_t d;
    litenpu_adapter_view_layout_t choice;

    litenpu_tensor_view_init(dst);
    dst->data  = data_ptr;
    dst->dtype = dtype;
    dst->ndim  = (uint32_t)info->ndim;
    for (d = 0u; d < dst->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        dst->shape[d] = (int64_t)info->shape[d];
    }
    choice = litenpu_adapter_select_view_layout(
        info, dtype, dst->ndim, dst->shape, NULL, NULL);
    dst->layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                      ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                      : (uint8_t)LITENPU_IO_LAYOUT_RAW;
}

static bool ort_ensure_tail_buf(uint8_t **buf, size_t *cap, size_t need)
{
    uint8_t *p;

    if (need == 0u || (*buf != NULL && *cap >= need)) {
        return true;
    }
    p = (uint8_t *)realloc(*buf, need);
    if (p == NULL) {
        return false;
    }
    *buf = p;
    *cap = need;
    return true;
}

static int ort_run_dynamic_rows_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      total_rows,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t stack_out[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *strip_in = stack_in;
    litenpu_tensor_view_t *strip_out = stack_out;
    litenpu_tensor_view_t *heap_views = NULL;
    litenpu_context_t *run_ctx;
    const litenpu_io_info_t *target_in;
    const litenpu_io_info_t *target_out;
    int64_t chunk_rows;
    int64_t row0;
    size_t in_row_bytes_stack[LITENPU_ORT_STACK_IO];
    size_t out_row_bytes_stack[LITENPU_ORT_STACK_IO];
    size_t *in_row_bytes = in_row_bytes_stack;
    size_t *out_row_bytes = out_row_bytes_stack;
    size_t *heap_row_bytes = NULL;
    uint32_t i;
    int rc = LITENPU_OK;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }
    if (total_rows == 1 || k->prefill_model == NULL || k->prefill_rows < 2u) {
        run_ctx = slot->ctx;
        target_in = k->in_infos;
        target_out = k->out_infos;
        chunk_rows = 1;
    } else {
        if (slot->prefill_ctx == NULL) {
            rc = ort_create_context_for_model(
                k, k->prefill_model, &slot->prefill_ctx, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        run_ctx = slot->prefill_ctx;
        target_in = k->prefill_in_infos;
        target_out = k->prefill_out_infos;
        chunk_rows = (int64_t)k->prefill_rows;
    }

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        heap_views = (litenpu_tensor_view_t *)calloc(
            (size_t)num_in + (size_t)num_out, sizeof(*heap_views));
        heap_row_bytes = (size_t *)calloc(
            (size_t)num_in + (size_t)num_out, sizeof(*heap_row_bytes));
        if (heap_views == NULL || heap_row_bytes == NULL) {
            free(heap_views);
            free(heap_row_bytes);
            if (err_out != NULL && err_out_cap > 0u) {
                snprintf(err_out, err_out_cap, "Out of memory allocating strip views");
            }
            return LITENPU_ERR_NO_MEM;
        }
        strip_in = heap_views;
        strip_out = heap_views + num_in;
        in_row_bytes = heap_row_bytes;
        out_row_bytes = heap_row_bytes + num_in;
    }

    for (i = 0u; i < num_in; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(in_views[i].dtype);
        if (!ort_io_row_geom(&k->in_infos[i], &r, &cols) || eb == 0u) {
            rc = LITENPU_ERR_INVALID_ARG;
            goto done;
        }
        in_row_bytes[i] = (size_t)(cols * (uint64_t)eb);
    }
    for (i = 0u; i < num_out; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(out_views[i].dtype);
        if (!ort_io_row_geom(&k->out_infos[i], &r, &cols) || eb == 0u) {
            rc = LITENPU_ERR_INVALID_ARG;
            goto done;
        }
        out_row_bytes[i] = (size_t)(cols * (uint64_t)eb);
    }

    for (row0 = 0; row0 < total_rows; ) {
        const int64_t rem = total_rows - row0;
        const uint32_t max_chunk = (k->batch_split_max_chunk >= 1u &&
                                    k->batch_split_max_chunk <= LITENPU_ORT_MAX_BATCH_ITEMS)
                                       ? k->batch_split_max_chunk
                                       : (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS;
        if (rem >= chunk_rows && chunk_rows >= 2 && k->strip_batch_enable &&
            max_chunk >= 2u &&
            num_in <= LITENPU_ORT_STACK_IO && num_out <= LITENPU_ORT_STACK_IO) {
            int64_t full_strips = rem / chunk_rows;
            int64_t rem_after_full = rem - full_strips * chunk_rows;
            bool fold_tail = (full_strips < (int64_t)max_chunk) &&
                             (rem_after_full > 1);
            if (full_strips >= 2 || (full_strips == 1 && fold_tail)) {
                /* ROW_STRIP multi-core batch dispatch: submit up to `max_chunk` strips
                 * (including a padded >1-row tail strip when it fits) in ONE multi-core ioctl! */
                uint32_t batch_full = (uint32_t)((full_strips > (int64_t)max_chunk)
                                                     ? (int64_t)max_chunk
                                                     : full_strips);
                uint32_t batch_total = batch_full + (fold_tail ? 1u : 0u);
                litenpu_tensor_view_t b_in[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
                litenpu_tensor_view_t b_out[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
                litenpu_batch_item_t b_items[LITENPU_ORT_MAX_BATCH_ITEMS];
                uint32_t bi;

                for (bi = 0u; bi < batch_full; ++bi) {
                    int64_t r_off = row0 + (int64_t)bi * chunk_rows;
                    for (i = 0u; i < num_in; ++i) {
                        uint8_t *src = (uint8_t *)in_views[i].data + (size_t)r_off * in_row_bytes[i];
                        ort_configure_strip_view(&b_in[bi][i], &target_in[i], in_views[i].dtype, src);
                    }
                    for (i = 0u; i < num_out; ++i) {
                        uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)r_off * out_row_bytes[i];
                        ort_configure_strip_view(&b_out[bi][i], &target_out[i], out_views[i].dtype, dst);
                    }
                    b_items[bi].inputs  = b_in[bi];
                    b_items[bi].num_in  = num_in;
                    b_items[bi].outputs = b_out[bi];
                    b_items[bi].num_out = num_out;
                }
                if (fold_tail) {
                    int64_t tail_row0 = row0 + (int64_t)batch_full * chunk_rows;
                    size_t need_in = 0u, need_out = 0u, off_in = 0u, off_out = 0u;
                    for (i = 0u; i < num_in; ++i) {
                        need_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
                    }
                    for (i = 0u; i < num_out; ++i) {
                        need_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
                    }
                    if (!ort_ensure_tail_buf(&slot->tail_in_buf, &slot->tail_in_cap, need_in) ||
                        !ort_ensure_tail_buf(&slot->tail_out_buf, &slot->tail_out_cap, need_out)) {
                        rc = LITENPU_ERR_NO_MEM;
                        if (err_out != NULL && err_out_cap > 0u) {
                            snprintf(err_out, err_out_cap, "Out of memory allocating tail strip scratch");
                        }
                        goto done;
                    }
                    for (i = 0u; i < num_in; ++i) {
                        uint8_t *dst = slot->tail_in_buf + off_in;
                        const uint8_t *src = (const uint8_t *)in_views[i].data +
                                             (size_t)tail_row0 * in_row_bytes[i];
                        ort_copy_and_repeat_row0(dst, src, in_row_bytes[i], rem_after_full, chunk_rows);
                        ort_configure_strip_view(&b_in[batch_full][i], &target_in[i], in_views[i].dtype, dst);
                        off_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
                    }
                    for (i = 0u; i < num_out; ++i) {
                        uint8_t *dst = slot->tail_out_buf + off_out;
                        ort_configure_strip_view(&b_out[batch_full][i], &target_out[i], out_views[i].dtype, dst);
                        off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
                    }
                    b_items[batch_full].inputs  = b_in[batch_full];
                    b_items[batch_full].num_in  = num_in;
                    b_items[batch_full].outputs = b_out[batch_full];
                    b_items[batch_full].num_out = num_out;
                }
                rc = litenpu_context_run_batch(run_ctx, b_items, batch_total, 0u, NULL);
                if (rc != LITENPU_OK) {
                    const char *err = litenpu_context_last_error(run_ctx);
                    if (err_out != NULL && err_out_cap > 0u) {
                        snprintf(err_out, err_out_cap, "%s",
                                 (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                    }
                    goto done;
                }
                if (fold_tail) {
                    int64_t tail_row0 = row0 + (int64_t)batch_full * chunk_rows;
                    size_t off_out = 0u;
                    for (i = 0u; i < num_out; ++i) {
                        const uint8_t *src = slot->tail_out_buf + off_out;
                        uint8_t *dst = (uint8_t *)out_views[i].data +
                                       (size_t)tail_row0 * out_row_bytes[i];
                        memcpy(dst, src, (size_t)rem_after_full * out_row_bytes[i]);
                        off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
                    }
                    row0 += (int64_t)batch_full * chunk_rows + rem_after_full;
                } else {
                    row0 += (int64_t)batch_full * chunk_rows;
                }
                continue;
            }
        }
        if (rem >= chunk_rows) {
            for (i = 0u; i < num_in; ++i) {
                uint8_t *src = (uint8_t *)in_views[i].data + (size_t)row0 * in_row_bytes[i];
                ort_configure_strip_view(&strip_in[i], &target_in[i], in_views[i].dtype, src);
            }
            for (i = 0u; i < num_out; ++i) {
                uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)row0 * out_row_bytes[i];
                ort_configure_strip_view(&strip_out[i], &target_out[i], out_views[i].dtype, dst);
            }
            rc = litenpu_context_run(run_ctx, strip_in, num_in, strip_out, num_out, NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(run_ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                goto done;
            }
            row0 += chunk_rows;
        } else if (rem == 1) {
            /* Avoid padding chunk_rows-1 dummy rows when a strip-mined tail has exactly 1 row. */
            for (i = 0u; i < num_in; ++i) {
                uint8_t *src = (uint8_t *)in_views[i].data + (size_t)row0 * in_row_bytes[i];
                ort_configure_strip_view(&strip_in[i], &k->in_infos[i], in_views[i].dtype, src);
            }
            for (i = 0u; i < num_out; ++i) {
                uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)row0 * out_row_bytes[i];
                ort_configure_strip_view(&strip_out[i], &k->out_infos[i], out_views[i].dtype, dst);
            }
            rc = litenpu_context_run(slot->ctx, strip_in, num_in, strip_out, num_out, NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(slot->ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                goto done;
            }
            row0 += 1;
        } else {
            size_t need_in = 0u;
            size_t need_out = 0u;
            size_t off_in = 0u;
            size_t off_out = 0u;
            for (i = 0u; i < num_in; ++i) {
                need_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
            }
            for (i = 0u; i < num_out; ++i) {
                need_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
            }
            if (!ort_ensure_tail_buf(&slot->tail_in_buf, &slot->tail_in_cap, need_in) ||
                !ort_ensure_tail_buf(&slot->tail_out_buf, &slot->tail_out_cap, need_out)) {
                rc = LITENPU_ERR_NO_MEM;
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "Out of memory allocating tail strip scratch");
                }
                goto done;
            }
            for (i = 0u; i < num_in; ++i) {
                uint8_t *dst = slot->tail_in_buf + off_in;
                const uint8_t *src = (const uint8_t *)in_views[i].data +
                                     (size_t)row0 * in_row_bytes[i];
                ort_copy_and_repeat_row0(dst, src, in_row_bytes[i], rem, chunk_rows);
                ort_configure_strip_view(&strip_in[i], &target_in[i], in_views[i].dtype, dst);
                off_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
            }
            for (i = 0u; i < num_out; ++i) {
                uint8_t *dst = slot->tail_out_buf + off_out;
                ort_configure_strip_view(&strip_out[i], &target_out[i], out_views[i].dtype, dst);
                off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
            }
            rc = litenpu_context_run(run_ctx, strip_in, num_in, strip_out, num_out, NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(run_ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                goto done;
            }
            off_out = 0u;
            for (i = 0u; i < num_out; ++i) {
                const uint8_t *src = slot->tail_out_buf + off_out;
                uint8_t *dst = (uint8_t *)out_views[i].data +
                               (size_t)row0 * out_row_bytes[i];
                memcpy(dst, src, (size_t)rem * out_row_bytes[i]);
                off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
            }
            row0 += rem;
        }
    }

done:
    free(heap_views);
    free(heap_row_bytes);
    return rc;
}

static size_t ort_view_sample_bytes(const litenpu_io_info_t *info, uint8_t view_dtype)
{
    uint32_t eb = litenpu_adapter_dtype_elem_bytes(view_dtype);
    uint64_t elems = 1ULL;
    uint32_t d;

    if (info == NULL || eb == 0u) {
        return 0u;
    }
    for (d = 0u; d < info->ndim; ++d) {
        elems *= (uint64_t)info->shape[d];
    }
    return (size_t)(elems * (uint64_t)eb);
}

static int ort_run_batch_split_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      batch_b,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    int64_t b0;
    size_t in_sb[LITENPU_ORT_STACK_IO];
    size_t out_sb[LITENPU_ORT_STACK_IO];
    uint32_t i;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }
    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < num_in; ++i) {
        in_sb[i] = ort_view_sample_bytes(&k->in_infos[i], in_views[i].dtype);
    }
    for (i = 0u; i < num_out; ++i) {
        out_sb[i] = ort_view_sample_bytes(&k->out_infos[i], out_views[i].dtype);
    }

    {
        uint32_t max_chunk = (k->batch_split_max_chunk >= 1u &&
                              k->batch_split_max_chunk <= LITENPU_ORT_MAX_BATCH_ITEMS)
                                 ? k->batch_split_max_chunk
                                 : (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS;
        for (b0 = 0; b0 < batch_b; ) {
            litenpu_tensor_view_t b_in[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
            litenpu_tensor_view_t b_out[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
            litenpu_batch_item_t b_items[LITENPU_ORT_MAX_BATCH_ITEMS];
            uint32_t chunk = (uint32_t)((batch_b - b0 > (int64_t)max_chunk)
                                            ? (int64_t)max_chunk
                                            : (batch_b - b0));
            uint32_t bi;
            int rc;

            for (bi = 0u; bi < chunk; ++bi) {
                int64_t idx = b0 + (int64_t)bi;
                for (i = 0u; i < num_in; ++i) {
                    uint8_t *src = (uint8_t *)in_views[i].data + (size_t)idx * in_sb[i];
                    ort_configure_strip_view(&b_in[bi][i], &k->in_infos[i], in_views[i].dtype, src);
                }
                for (i = 0u; i < num_out; ++i) {
                    uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)idx * out_sb[i];
                    ort_configure_strip_view(&b_out[bi][i], &k->out_infos[i], out_views[i].dtype, dst);
                }
                b_items[bi].inputs  = b_in[bi];
                b_items[bi].num_in  = num_in;
                b_items[bi].outputs = b_out[bi];
                b_items[bi].num_out = num_out;
            }
            rc = litenpu_context_run_batch(slot->ctx, b_items, chunk, 0u, NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(slot->ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                return rc;
            }
            b0 += (int64_t)chunk;
        }
    }
    return LITENPU_OK;
}

typedef struct ort_shard_scatter_op {
    uint8_t *dst_base;
    const uint8_t *src_base;
    size_t   outer_rows;
    size_t   copy_rows;
    size_t   full_row_bytes;
    size_t   slice_off_bytes;
    size_t   slice_row_bytes;
} ort_shard_scatter_op_t;

static int ort_run_sharded_group_once(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    bool                         use_prefill,
    int64_t                      active_rows,
    int64_t                      copy_rows,
    uint8_t *const              *node_in_ptrs,
    const uint8_t               *node_in_dtypes,
    uint8_t *const              *node_out_ptrs,
    const uint8_t               *node_out_dtypes,
    char                        *err_out,
    size_t                       err_out_cap)
{
    litenpu_tensor_view_t s_in[LITENPU_ORT_MAX_SHARDS][LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t s_out[LITENPU_ORT_MAX_SHARDS][LITENPU_ORT_STACK_IO];
    litenpu_parallel_item_t p_items[LITENPU_ORT_MAX_SHARDS];
    ort_shard_scatter_op_t scatters[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
    uint32_t num_scatters = 0u;
    size_t need_scratch = 0u;
    size_t scratch_off = 0u;
    uint32_t s, j;
    int rc;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }
    if (use_prefill) {
        for (s = 0u; s < k->num_shards; ++s) {
            if (slot->shard_prefill_ctxs[s] == NULL) {
                uint32_t pref_core = ort_shard_preferred_core(k, slot, s);
                rc = ort_create_context_for_model_on_core(
                    k, k->shards[s].prefill_model, pref_core,
                    &slot->shard_prefill_ctxs[s], err_out, err_out_cap);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }

    /* Pass 1: measure required scratch bytes for multi-row sliced or padded outputs. */
    for (s = 0u; s < k->num_shards; ++s) {
        const ort_shard_desc_t *sd = &k->shards[s];
        const litenpu_io_info_t *out_infos = use_prefill ? sd->prefill_out_infos : sd->out_infos;
        if (sd->num_inputs > LITENPU_ORT_STACK_IO || sd->num_outputs > LITENPU_ORT_STACK_IO) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            uint32_t noi = ob->node_out_idx;
            uint32_t eb = litenpu_adapter_dtype_elem_bytes(node_out_dtypes[noi]);
            const litenpu_io_info_t *oinfo = &out_infos[j];
            bool need_buf = (copy_rows < active_rows);
            if (!need_buf && ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                int32_t ax = (ob->axis < 0) ? ((int32_t)oinfo->ndim + ob->axis) : ob->axis;
                uint64_t outer = 1ULL;
                int32_t d;
                for (d = 0; d < ax; ++d) {
                    outer *= (uint64_t)oinfo->shape[d];
                }
                if (outer > 1ULL) {
                    need_buf = true;
                }
            }
            if (need_buf) {
                uint64_t elems = 1ULL;
                uint32_t d;
                for (d = 0u; d < oinfo->ndim; ++d) {
                    elems *= (uint64_t)oinfo->shape[d];
                }
                need_scratch += ort_align64((size_t)(elems * (uint64_t)eb));
            }
        }
    }
    if (need_scratch > 0u &&
        !ort_ensure_tail_buf(&slot->shard_scratch_buf, &slot->shard_scratch_cap, need_scratch)) {
        if (err_out != NULL && err_out_cap > 0u) {
            snprintf(err_out, err_out_cap, "Out of memory allocating shard output scratch");
        }
        return LITENPU_ERR_NO_MEM;
    }

    /* Pass 2: configure per-shard input/output views (zero-copy whenever outer_rows == 1). */
    for (s = 0u; s < k->num_shards; ++s) {
        const ort_shard_desc_t *sd = &k->shards[s];
        const litenpu_io_info_t *in_infos  = use_prefill ? sd->prefill_in_infos  : sd->in_infos;
        const litenpu_io_info_t *out_infos = use_prefill ? sd->prefill_out_infos : sd->out_infos;

        for (j = 0u; j < sd->num_inputs; ++j) {
            uint32_t nii = sd->in_node_indices[j];
            ort_configure_strip_view(
                &s_in[s][j], &in_infos[j], node_in_dtypes[nii], node_in_ptrs[nii]);
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            uint32_t noi = ob->node_out_idx;
            uint32_t eb = litenpu_adapter_dtype_elem_bytes(node_out_dtypes[noi]);
            const litenpu_io_info_t *oinfo = &out_infos[j];

            if (ob->map_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                if (copy_rows == active_rows) {
                    ort_configure_strip_view(
                        &s_out[s][j], oinfo, node_out_dtypes[noi], node_out_ptrs[noi]);
                } else {
                    uint64_t elems = 1ULL;
                    uint32_t d;
                    uint8_t *sbuf = slot->shard_scratch_buf + scratch_off;
                    size_t row_bytes = (size_t)((uint64_t)oinfo->shape[oinfo->ndim - 1u] * (uint64_t)eb);
                    for (d = 0u; d < oinfo->ndim; ++d) {
                        elems *= (uint64_t)oinfo->shape[d];
                    }
                    ort_configure_strip_view(&s_out[s][j], oinfo, node_out_dtypes[noi], sbuf);
                    scatters[num_scatters].dst_base        = node_out_ptrs[noi];
                    scatters[num_scatters].src_base        = sbuf;
                    scatters[num_scatters].outer_rows      = (size_t)active_rows;
                    scatters[num_scatters].copy_rows       = (size_t)copy_rows;
                    scatters[num_scatters].full_row_bytes  = row_bytes;
                    scatters[num_scatters].slice_off_bytes = 0u;
                    scatters[num_scatters].slice_row_bytes = row_bytes;
                    num_scatters += 1u;
                    scratch_off += ort_align64((size_t)(elems * (uint64_t)eb));
                }
            } else {
                int32_t ax = (ob->axis < 0) ? ((int32_t)oinfo->ndim + ob->axis) : ob->axis;
                uint64_t outer = 1ULL;
                uint64_t inner = 1ULL;
                uint32_t d;
                size_t slice_off_bytes;
                size_t slice_row_bytes;
                size_t full_row_bytes;

                for (d = 0u; d < (uint32_t)ax; ++d) {
                    outer *= (uint64_t)oinfo->shape[d];
                }
                for (d = (uint32_t)ax + 1u; d < oinfo->ndim; ++d) {
                    inner *= (uint64_t)oinfo->shape[d];
                }
                slice_off_bytes = (size_t)((uint64_t)ob->slice_offset * inner * (uint64_t)eb);
                slice_row_bytes = (size_t)((uint64_t)ob->slice_extent * inner * (uint64_t)eb);
                full_row_bytes  = (size_t)((uint64_t)k->out_infos[noi].shape[ax] * inner * (uint64_t)eb);

                if (outer == 1ULL && copy_rows == active_rows) {
                    /* ZERO-COPY fast path: M=1 LLM Decode [1,1,N] and B=1 NCHW CNN [1,C,H,W]! */
                    uint8_t *dst = node_out_ptrs[noi] + slice_off_bytes;
                    ort_configure_strip_view(&s_out[s][j], oinfo, node_out_dtypes[noi], dst);
                } else {
                    uint8_t *sbuf = slot->shard_scratch_buf + scratch_off;
                    size_t total_b = (size_t)(outer * (uint64_t)slice_row_bytes);
                    ort_configure_strip_view(&s_out[s][j], oinfo, node_out_dtypes[noi], sbuf);
                    scatters[num_scatters].dst_base        = node_out_ptrs[noi];
                    scatters[num_scatters].src_base        = sbuf;
                    scatters[num_scatters].outer_rows      = (size_t)outer;
                    scatters[num_scatters].copy_rows       = (copy_rows < active_rows)
                                                                 ? (size_t)copy_rows : (size_t)outer;
                    scatters[num_scatters].full_row_bytes  = full_row_bytes;
                    scatters[num_scatters].slice_off_bytes = slice_off_bytes;
                    scatters[num_scatters].slice_row_bytes = slice_row_bytes;
                    num_scatters += 1u;
                    scratch_off += ort_align64(total_b);
                }
            }
        }
        p_items[s].ctx     = use_prefill ? slot->shard_prefill_ctxs[s] : slot->shard_ctxs[s];
        p_items[s].inputs  = s_in[s];
        p_items[s].num_in  = sd->num_inputs;
        p_items[s].outputs = s_out[s];
        p_items[s].num_out = sd->num_outputs;
    }

    {
        uint32_t ncores = (k->dev != NULL) ? litenpu_get_num_cores(k->dev) : 1u;
        uint32_t wave_cap = (ncores >= 2u) ? ncores : 1u;
        uint32_t w0 = 0u;

        rc = LITENPU_OK;
        while (w0 < k->num_shards) {
            uint32_t wave_n = k->num_shards - w0;
            if (wave_n > wave_cap) {
                wave_n = wave_cap;
            }
            if (wave_n >= 2u) {
                rc = litenpu_run_parallel_group(&p_items[w0], wave_n, 0u, NULL);
            } else {
                rc = litenpu_context_run(
                    p_items[w0].ctx,
                    p_items[w0].inputs, p_items[w0].num_in,
                    p_items[w0].outputs, p_items[w0].num_out,
                    NULL);
            }
            if (rc != LITENPU_OK) {
                if (err_out != NULL && err_out_cap > 0u) {
                    const char *err = NULL;
                    for (s = w0; s < w0 + wave_n; ++s) {
                        const char *cand = litenpu_context_last_error(p_items[s].ctx);
                        if (cand != NULL && cand[0] != '\0') {
                            err = cand;
                            break;
                        }
                    }
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                return rc;
            }
            w0 += wave_n;
        }
    }

    for (j = 0u; j < num_scatters; ++j) {
        const ort_shard_scatter_op_t *op = &scatters[j];
        size_t r;
        for (r = 0u; r < op->copy_rows; ++r) {
            memcpy(op->dst_base + r * op->full_row_bytes + op->slice_off_bytes,
                   op->src_base + r * op->slice_row_bytes,
                   op->slice_row_bytes);
        }
    }
    return LITENPU_OK;
}

static int ort_run_sharded_dynamic_rows_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      total_rows,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    size_t in_rb[LITENPU_ORT_STACK_IO];
    size_t out_rb[LITENPU_ORT_STACK_IO];
    uint8_t in_dt[LITENPU_ORT_STACK_IO];
    uint8_t out_dt[LITENPU_ORT_STACK_IO];
    uint8_t *in_ptrs[LITENPU_ORT_STACK_IO];
    uint8_t *out_ptrs[LITENPU_ORT_STACK_IO];
    bool has_pre = (k->shards[0].prefill_model != NULL && k->prefill_rows >= 2u);
    int64_t chunk_rows = (total_rows > 1 && has_pre) ? (int64_t)k->prefill_rows : 1;
    int64_t row0;
    uint32_t i;

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < num_in; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(in_views[i].dtype);
        if (!ort_io_row_geom(&k->in_infos[i], &r, &cols) || eb == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        in_rb[i] = (size_t)(cols * (uint64_t)eb);
        in_dt[i] = in_views[i].dtype;
    }
    for (i = 0u; i < num_out; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(out_views[i].dtype);
        if (!ort_io_row_geom(&k->out_infos[i], &r, &cols) || eb == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        out_rb[i] = (size_t)(cols * (uint64_t)eb);
        out_dt[i] = out_views[i].dtype;
    }

    for (row0 = 0; row0 < total_rows; ) {
        int64_t rem = total_rows - row0;
        int rc;
        if (rem >= chunk_rows) {
            for (i = 0u; i < num_in; ++i) {
                in_ptrs[i] = (uint8_t *)in_views[i].data + (size_t)row0 * in_rb[i];
            }
            for (i = 0u; i < num_out; ++i) {
                out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)row0 * out_rb[i];
            }
            rc = ort_run_sharded_group_once(
                k, slot, (chunk_rows > 1), chunk_rows, chunk_rows,
                in_ptrs, in_dt, out_ptrs, out_dt, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row0 += chunk_rows;
        } else if (rem == 1) {
            for (i = 0u; i < num_in; ++i) {
                in_ptrs[i] = (uint8_t *)in_views[i].data + (size_t)row0 * in_rb[i];
            }
            for (i = 0u; i < num_out; ++i) {
                out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)row0 * out_rb[i];
            }
            rc = ort_run_sharded_group_once(
                k, slot, false, 1, 1,
                in_ptrs, in_dt, out_ptrs, out_dt, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row0 += 1;
        } else {
            size_t need_in = 0u;
            size_t off_in = 0u;
            for (i = 0u; i < num_in; ++i) {
                need_in += ort_align64((size_t)chunk_rows * in_rb[i]);
            }
            if (!ort_ensure_tail_buf(&slot->tail_in_buf, &slot->tail_in_cap, need_in)) {
                return LITENPU_ERR_NO_MEM;
            }
            for (i = 0u; i < num_in; ++i) {
                uint8_t *dst = slot->tail_in_buf + off_in;
                const uint8_t *src = (const uint8_t *)in_views[i].data + (size_t)row0 * in_rb[i];
                ort_copy_and_repeat_row0(dst, src, in_rb[i], rem, chunk_rows);
                in_ptrs[i] = dst;
                off_in += ort_align64((size_t)chunk_rows * in_rb[i]);
            }
            for (i = 0u; i < num_out; ++i) {
                out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)row0 * out_rb[i];
            }
            rc = ort_run_sharded_group_once(
                k, slot, true, chunk_rows, rem,
                in_ptrs, in_dt, out_ptrs, out_dt, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row0 += rem;
        }
    }
    return LITENPU_OK;
}

static int ort_run_sharded_batch_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      batch_b,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    size_t in_sb[LITENPU_ORT_STACK_IO];
    size_t out_sb[LITENPU_ORT_STACK_IO];
    uint8_t in_dt[LITENPU_ORT_STACK_IO];
    uint8_t out_dt[LITENPU_ORT_STACK_IO];
    uint8_t *in_ptrs[LITENPU_ORT_STACK_IO];
    uint8_t *out_ptrs[LITENPU_ORT_STACK_IO];
    int64_t b;
    uint32_t i;

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < num_in; ++i) {
        in_sb[i] = ort_view_sample_bytes(&k->in_infos[i], in_views[i].dtype);
        in_dt[i] = in_views[i].dtype;
    }
    for (i = 0u; i < num_out; ++i) {
        out_sb[i] = ort_view_sample_bytes(&k->out_infos[i], out_views[i].dtype);
        out_dt[i] = out_views[i].dtype;
    }
    for (b = 0; b < batch_b; ++b) {
        int rc;
        for (i = 0u; i < num_in; ++i) {
            in_ptrs[i] = (uint8_t *)in_views[i].data + (size_t)b * in_sb[i];
        }
        for (i = 0u; i < num_out; ++i) {
            out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)b * out_sb[i];
        }
        rc = ort_run_sharded_group_once(
            k, slot, false, 1, 1,
            in_ptrs, in_dt, out_ptrs, out_dt, err_out, err_out_cap);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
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
    bool use_dynamic_rows = false;
    bool use_batch_split = false;
    int64_t dyn_rows = 0;
    int64_t batch_b = 1;
    uint32_t dyn_lead_ndim = 0u;
    int64_t dyn_lead_dims[LITENPU_TENSOR_MAX_DIMS];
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

    /* Detect dynamic-M row-independent execution ([M, D] / [B, S, D]) when either
     * a prefill package is attached or runtime token rows/rank differ from static M=1. */
    if (k->dynamic_row_eligible && num_in > 0u && in_views[0].ndim >= 2u) {
        uint64_t r0 = 0ULL, c0 = 0ULL;
        bool exact_static = (in_views[0].ndim == (uint32_t)k->in_infos[0].ndim);
        if (exact_static) {
            uint32_t d;
            for (d = 0u; d < in_views[0].ndim; ++d) {
                if (in_views[0].shape[d] != (int64_t)k->in_infos[0].shape[d]) {
                    exact_static = false;
                    break;
                }
            }
        }
        if ((!exact_static || k->prefill_model != NULL || k->prefill_rows >= 2u) &&
            ort_io_row_geom(&k->in_infos[0], &r0, &c0) &&
            (uint64_t)in_views[0].shape[in_views[0].ndim - 1u] == c0) {
            int64_t m_rows = 1;
            bool ok = true;
            uint32_t d;
            dyn_lead_ndim = in_views[0].ndim - 1u;
            for (d = 0u; d < dyn_lead_ndim; ++d) {
                if (in_views[0].shape[d] <= 0 ||
                    m_rows > INT64_MAX / in_views[0].shape[d]) {
                    ok = false;
                    break;
                }
                dyn_lead_dims[d] = in_views[0].shape[d];
                m_rows *= dyn_lead_dims[d];
            }
            if (ok && m_rows >= 1) {
                for (i = 1u; i < num_in && ok; ++i) {
                    uint64_t ri = 0ULL, ci = 0ULL;
                    if (!ort_io_row_geom(&k->in_infos[i], &ri, &ci) ||
                        in_views[i].ndim != in_views[0].ndim ||
                        (uint64_t)in_views[i].shape[in_views[i].ndim - 1u] != ci) {
                        ok = false;
                        break;
                    }
                    for (d = 0u; d < dyn_lead_ndim; ++d) {
                        if (in_views[i].shape[d] != dyn_lead_dims[d]) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    use_dynamic_rows = true;
                    dyn_rows = m_rows;
                }
            }
        }
    }

    /* Detect BATCH_SPLIT on B=1 static packages (e.g. 4D CNN [B, C, H, W] with B > 1). */
    if (!use_dynamic_rows && k->batch_split_enable &&
        num_in > 0u && num_out > 0u &&
        num_in <= LITENPU_ORT_STACK_IO && num_out <= LITENPU_ORT_STACK_IO &&
        in_views[0].ndim >= 2u && in_views[0].shape[0] > 1) {
        int64_t cand_b = in_views[0].shape[0];
        bool ok = true;
        for (i = 0u; i < num_in && ok; ++i) {
            uint32_t d;
            if (k->in_infos[i].ndim < 2u || k->in_infos[i].shape[0] != 1u ||
                in_views[i].ndim != (uint32_t)k->in_infos[i].ndim ||
                in_views[i].shape[0] != cand_b) {
                ok = false;
                break;
            }
            for (d = 1u; d < in_views[i].ndim; ++d) {
                if (in_views[i].shape[d] != (int64_t)k->in_infos[i].shape[d]) {
                    ok = false;
                    break;
                }
            }
        }
        for (i = 0u; i < num_out && ok; ++i) {
            if (k->out_shapes[i].ndim < 2u || k->out_shapes[i].dims[0] != 1) {
                ok = false;
                break;
            }
        }
        if (ok) {
            use_batch_split = true;
            batch_b = cand_b;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        OrtValue *out_val = NULL;
        if (use_dynamic_rows) {
            int64_t out_dims[LITENPU_TENSOR_MAX_DIMS];
            uint64_t ro = 0ULL, co = 0ULL;
            uint32_t d;
            if (!ort_io_row_geom(&k->out_infos[i], &ro, &co)) {
                st = ort_make_status(api, ORT_FAIL, "Invalid dynamic output metadata");
                goto cleanup;
            }
            for (d = 0u; d < dyn_lead_ndim; ++d) {
                out_dims[d] = dyn_lead_dims[d];
            }
            out_dims[dyn_lead_ndim] = (int64_t)co;
            st = api->KernelContext_GetOutput(
                context, i, out_dims, (size_t)(dyn_lead_ndim + 1u), &out_val);
        } else if (use_batch_split) {
            int64_t out_dims[4];
            size_t d;
            const litenpu_ort_out_shape_t *shape = &k->out_shapes[i];
            out_dims[0] = batch_b;
            for (d = 1u; d < (size_t)shape->ndim && d < 4u; ++d) {
                out_dims[d] = shape->dims[d];
            }
            st = api->KernelContext_GetOutput(
                context, i, out_dims, (size_t)shape->ndim, &out_val);
        } else {
            const litenpu_ort_out_shape_t *shape = &k->out_shapes[i];
            st = api->KernelContext_GetOutput(
                context, i, shape->dims, (size_t)shape->ndim, &out_val);
        }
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

    if (k->num_shards >= 2u) {
        if (use_dynamic_rows) {
            rc = ort_run_sharded_dynamic_rows_in_slot(
                k, slot, dyn_rows, in_views, (uint32_t)num_in,
                out_views, (uint32_t)num_out, err_msg, sizeof(err_msg));
        } else {
            rc = ort_run_sharded_batch_in_slot(
                k, slot, use_batch_split ? batch_b : 1,
                in_views, (uint32_t)num_in,
                out_views, (uint32_t)num_out, err_msg, sizeof(err_msg));
        }
    } else if (use_dynamic_rows) {
        rc = ort_run_dynamic_rows_in_slot(
            k,
            slot,
            dyn_rows,
            in_views,
            (uint32_t)num_in,
            out_views,
            (uint32_t)num_out,
            err_msg,
            sizeof(err_msg));
    } else if (use_batch_split) {
        rc = ort_run_batch_split_in_slot(
            k,
            slot,
            batch_b,
            in_views,
            (uint32_t)num_in,
            out_views,
            (uint32_t)num_out,
            err_msg,
            sizeof(err_msg));
    } else {
        rc = ort_run_in_slot(
            slot,
            in_views,
            (uint32_t)num_in,
            out_views,
            (uint32_t)num_out,
            NULL,
            err_msg,
            sizeof(err_msg));
    }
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
