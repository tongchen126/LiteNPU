/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime CustomOp plugin (`com.litenpu::LiteNPUSubgraph`) executing
 * compiled `.pkg.bin` subgraphs through `litenpu_model_t` + `litenpu_session_t`.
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

struct litenpu_ort_kernel {
    const OrtApi      *ort_api;
    litenpu_device_t  *dev;
    litenpu_model_t   *model;
    litenpu_session_t *sess;
    uint32_t           num_inputs;
    uint32_t           num_outputs;
    pthread_mutex_t    mu;
    bool               mu_init;
    char               last_error[256];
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
        "uio://",
        "pcie://",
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

int litenpu_ort_custom_op_create(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out)
{
    litenpu_ort_kernel_t *k;
    litenpu_model_cfg_t mcfg;
    int rc;

    if (pkg_blob == NULL || kernel_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *kernel_out = NULL;

    k = (litenpu_ort_kernel_t *)calloc(1u, sizeof(*k));
    if (k == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    if (pthread_mutex_init(&k->mu, NULL) != 0) {
        free(k);
        return LITENPU_ERR_NO_MEM;
    }
    k->mu_init = true;

    rc = open_ort_device(device_uri, &k->dev);
    if (rc != LITENPU_OK) {
        pthread_mutex_destroy(&k->mu);
        free(k);
        return rc;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = fallback_policy;
    mcfg.copy_pkg_blob   = true;

    rc = litenpu_model_load_buffer(k->dev, pkg_blob, pkg_bytes, &mcfg, &k->model);
    if (rc != LITENPU_OK) {
        litenpu_close(k->dev);
        pthread_mutex_destroy(&k->mu);
        free(k);
        return rc;
    }

    rc = litenpu_session_create(k->model, NULL, &k->sess);
    if (rc != LITENPU_OK) {
        litenpu_model_destroy(k->model);
        litenpu_close(k->dev);
        pthread_mutex_destroy(&k->mu);
        free(k);
        return rc;
    }

    k->num_inputs  = litenpu_model_num_inputs(k->model);
    k->num_outputs = litenpu_model_num_outputs(k->model);
    *kernel_out = k;
    return LITENPU_OK;
}

static int ort_compute_locked(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out,
    char                        *err_copy,
    size_t                       err_copy_cap)
{
    int rc;

    if (err_copy != NULL && err_copy_cap > 0u) {
        err_copy[0] = '\0';
    }
    if (kernel == NULL || kernel->sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    pthread_mutex_lock(&kernel->mu);
    rc = litenpu_session_run(kernel->sess, inputs, num_in, outputs, num_out, stats_out);
    if (rc != LITENPU_OK) {
        const char *err = litenpu_session_last_error(kernel->sess);
        snprintf(
            kernel->last_error,
            sizeof(kernel->last_error),
            "%s",
            (err != NULL && err[0] != '\0') ? err : litenpu_strerror(rc)
        );
        if (err_copy != NULL && err_copy_cap > 0u) {
            snprintf(err_copy, err_copy_cap, "%s", kernel->last_error);
        }
    } else {
        kernel->last_error[0] = '\0';
    }
    pthread_mutex_unlock(&kernel->mu);
    return rc;
}

int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    return ort_compute_locked(kernel, inputs, num_in, outputs, num_out, stats_out, NULL, 0u);
}

void litenpu_ort_custom_op_destroy(litenpu_ort_kernel_t *kernel)
{
    if (kernel == NULL) {
        return;
    }
    if (kernel->sess != NULL) {
        litenpu_session_destroy(kernel->sess);
        kernel->sess = NULL;
    }
    if (kernel->model != NULL) {
        litenpu_model_destroy(kernel->model);
        kernel->model = NULL;
    }
    if (kernel->dev != NULL) {
        litenpu_close(kernel->dev);
        kernel->dev = NULL;
    }
    if (kernel->mu_init) {
        pthread_mutex_destroy(&kernel->mu);
        kernel->mu_init = false;
    }
    free(kernel);
}

const char *litenpu_ort_custom_op_last_error(const litenpu_ort_kernel_t *kernel)
{
    if (kernel == NULL) {
        return "NULL ORT kernel";
    }
    return kernel->last_error;
}

uint32_t litenpu_ort_custom_op_num_inputs(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_inputs : 0u;
}

uint32_t litenpu_ort_custom_op_num_outputs(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_outputs : 0u;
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

    rc = litenpu_ort_custom_op_create(uri, data_ptr, elem_count, policy, kernel_out);
    api->ReleaseValue(tval);
    if (rc != LITENPU_OK) {
        char msg[256];
        snprintf(
            msg,
            sizeof(msg),
            "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
            (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
            rc,
            litenpu_strerror(rc)
        );
        return ort_make_status(api, ORT_FAIL, msg);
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
    if (blob_len > 1u && blob[blob_len - 1u] == '\0') {
        rc = litenpu_ort_custom_op_create(uri, blob, blob_len - 1u, policy, &k);
        if (rc == LITENPU_ERR_PKG_TRUNCATED) {
            rc = litenpu_ort_custom_op_create(uri, blob, blob_len, policy, &k);
        }
    } else {
        rc = litenpu_ort_custom_op_create(uri, blob, blob_len, policy, &k);
    }

    free(blob);
    if (rc != LITENPU_OK) {
        char msg[256];
        snprintf(
            msg,
            sizeof(msg),
            "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
            (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
            rc,
            litenpu_strerror(rc)
        );
        free(uri);
        return ort_make_status(api, ORT_FAIL, msg);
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
    const OrtApi          *api,
    const OrtValue        *val,
    litenpu_tensor_view_t *view)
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
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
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
    bool heap_io = false;
    OrtStatus *st = NULL;
    size_t i;
    int rc;

    if (k == NULL || k->ort_api == NULL) {
        return NULL;
    }
    api = k->ort_api;
    if (context == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "NULL OrtKernelContext");
    }

    st = api->KernelContext_GetInputCount(context, &num_in);
    if (st != NULL) {
        return st;
    }
    if (api->KernelContext_GetOutputCount != NULL) {
        st = api->KernelContext_GetOutputCount(context, &num_out);
        if (st != NULL) {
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
        pthread_mutex_lock(&k->mu);
        snprintf(k->last_error, sizeof(k->last_error), "%s", msg);
        pthread_mutex_unlock(&k->mu);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        in_views  = (litenpu_tensor_view_t *)calloc(num_in > 0u ? num_in : 1u, sizeof(*in_views));
        out_views = (litenpu_tensor_view_t *)calloc(num_out > 0u ? num_out : 1u, sizeof(*out_views));
        if (in_views == NULL || out_views == NULL) {
            free(in_views);
            free(out_views);
            return ort_make_status(api, ORT_FAIL, "Out of memory allocating ORT tensor views");
        }
        heap_io = true;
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
        st = ort_fill_tensor_view(api, in_val, &in_views[i]);
        if (st != NULL) {
            goto cleanup;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        litenpu_io_info_t info;
        int64_t dims[4] = {1, 1, 1, 1};
        size_t ndim;
        size_t d;
        OrtValue *out_val = NULL;

        rc = litenpu_model_get_output_info(k->model, (uint32_t)i, &info);
        if (rc != LITENPU_OK) {
            st = ort_make_status(api, ORT_FAIL, litenpu_strerror(rc));
            goto cleanup;
        }
        ndim = (info.ndim >= 1u && info.ndim <= 4u) ? (size_t)info.ndim : 1u;
        for (d = 0u; d < ndim; ++d) {
            dims[d] = (int64_t)info.shape[d];
        }
        st = api->KernelContext_GetOutput(context, i, dims, ndim, &out_val);
        if (st != NULL) {
            goto cleanup;
        }
        if (out_val == NULL) {
            st = ort_make_status(api, ORT_FAIL, "KernelContext_GetOutput returned NULL");
            goto cleanup;
        }
        st = ort_fill_tensor_view(api, out_val, &out_views[i]);
        if (st != NULL) {
            goto cleanup;
        }
    }

    {
        char err_msg[256];
        rc = ort_compute_locked(
            k,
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
                (err_msg[0] != '\0') ? err_msg : litenpu_strerror(rc)
            );
        }
    }

cleanup:
    if (heap_io) {
        free(in_views);
        free(out_views);
    }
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
