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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct litenpu_ort_kernel {
    const OrtApi      *ort_api;
    litenpu_device_t  *dev;
    litenpu_model_t   *model;
    litenpu_session_t *sess;
    uint32_t           num_inputs;
    uint32_t           num_outputs;
    char               last_error[LITENPU_SESSION_ERR_CAP];
};

static int open_ort_device(const char *device_uri, litenpu_device_t **dev_out)
{
    static const char *const k_auto_uris[] = {
        "uio://",
        "pcie://",
        "baremetal://",
        "mock://"
    };
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return litenpu_open_uri(device_uri, NULL, dev_out);
    }
    for (i = 0u; i < (sizeof(k_auto_uris) / sizeof(k_auto_uris[0])); ++i) {
        rc = litenpu_open_uri(k_auto_uris[i], NULL, dev_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }
    return rc;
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

    rc = open_ort_device(device_uri, &k->dev);
    if (rc != LITENPU_OK) {
        free(k);
        return rc;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = fallback_policy;
    mcfg.copy_pkg_blob   = true;

    rc = litenpu_model_load_buffer(k->dev, pkg_blob, pkg_bytes, &mcfg, &k->model);
    if (rc != LITENPU_OK) {
        litenpu_close(k->dev);
        free(k);
        return rc;
    }

    rc = litenpu_session_create(k->model, NULL, &k->sess);
    if (rc != LITENPU_OK) {
        litenpu_model_destroy(k->model);
        litenpu_close(k->dev);
        free(k);
        return rc;
    }

    k->num_inputs  = litenpu_model_num_inputs(k->model);
    k->num_outputs = litenpu_model_num_outputs(k->model);
    *kernel_out = k;
    return LITENPU_OK;
}

int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    int rc;
    if (kernel == NULL || kernel->sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_session_run(kernel->sess, inputs, num_in, outputs, num_out, stats_out);
    if (rc != LITENPU_OK) {
        const char *err = litenpu_session_last_error(kernel->sess);
        snprintf(
            kernel->last_error,
            sizeof(kernel->last_error),
            "%s",
            (err != NULL && err[0] != '\0') ? err : litenpu_strerror(rc)
        );
    } else {
        kernel->last_error[0] = '\0';
    }
    return rc;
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
        if (api->ReleaseStatus != NULL) {
            api->ReleaseStatus(st);
        }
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
        if (api->ReleaseStatus != NULL) {
            api->ReleaseStatus(st);
        }
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    *len_out = len;
    return buf;
}

static void *ort_create_kernel(
    const OrtCustomOp   *op,
    const OrtApi        *api,
    const OrtKernelInfo *info)
{
    size_t blob_len = 0u;
    size_t uri_len = 0u;
    char *blob = NULL;
    char *uri = NULL;
    litenpu_ort_kernel_t *k = NULL;
    int rc;

    (void)op;
    if (api == NULL || info == NULL) {
        return NULL;
    }

    uri = ort_read_attr_bytes(api, info, "device_uri", &uri_len);
    blob = ort_read_attr_bytes(api, info, "litenpu_pkg_blob", &blob_len);
    if (blob != NULL && blob_len >= sizeof(litenpu_pkg_header_t)) {
        rc = litenpu_ort_custom_op_create(
            uri,
            blob,
            blob_len,
            LITENPU_FALLBACK_DISABLED,
            &k
        );
        free(blob);
        free(uri);
        if (rc != LITENPU_OK) {
            return NULL;
        }
        k->ort_api = api;
        return k;
    }
    free(blob);
    free(uri);
    return NULL;
}

static const char *ort_get_name(const OrtCustomOp *op)
{
    (void)op;
    return LITENPU_ORT_OP_NAME;
}

static const char *ort_get_ep_type(const OrtCustomOp *op)
{
    (void)op;
    return "CPUExecutionProvider";
}

static ONNXTensorElementDataType ort_get_input_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static size_t ort_get_input_type_count(const OrtCustomOp *op)
{
    (void)op;
    return 1u;
}

static ONNXTensorElementDataType ort_get_output_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static size_t ort_get_output_type_count(const OrtCustomOp *op)
{
    (void)op;
    return 1u;
}

static OrtCustomOpInputOutputCharacteristic ort_get_io_characteristic(
    const OrtCustomOp *op,
    size_t             index)
{
    (void)op;
    (void)index;
    return INPUT_OUTPUT_VARIADIC;
}

static OrtMemType ort_get_input_mem_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return OrtMemTypeDefault;
}

static int ort_get_variadic_min_arity(const OrtCustomOp *op)
{
    (void)op;
    return 1;
}

static int ort_get_variadic_homogeneity(const OrtCustomOp *op)
{
    (void)op;
    return 0; /* Heterogeneous dtypes allowed across inputs and outputs */
}

static int ort_fill_tensor_view(
    const OrtApi          *api,
    OrtValue              *val,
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
        api->ReleaseStatus(st);
        return LITENPU_ERR_BACKEND;
    }

    st = api->GetTensorElementType(tsi, &et);
    if (st != NULL) {
        api->ReleaseStatus(st);
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return LITENPU_ERR_BACKEND;
    }
    mapped = map_onnx_elem_type(et);
    if (mapped == 0u) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    st = api->GetDimensionsCount(tsi, &ndim);
    if (st != NULL || ndim == 0u || ndim > LITENPU_TENSOR_MAX_DIMS) {
        if (st != NULL) {
            api->ReleaseStatus(st);
        }
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return LITENPU_ERR_INVALID_ARG;
    }

    st = api->GetDimensions(tsi, view->shape, ndim);
    api->ReleaseTensorTypeAndShapeInfo(tsi);
    if (st != NULL) {
        api->ReleaseStatus(st);
        return LITENPU_ERR_BACKEND;
    }

    st = api->GetTensorMutableData(val, &data_ptr);
    if (st != NULL) {
        api->ReleaseStatus(st);
        return LITENPU_ERR_BACKEND;
    }

    view->data      = data_ptr;
    view->phys_addr = LITENPU_DEV_ADDR_INVALID;
    view->dtype     = mapped;
    view->ndim      = (uint32_t)ndim;
    return LITENPU_OK;
}

static void ort_kernel_compute(void *op_kernel, OrtKernelContext *context)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)op_kernel;
    const OrtApi *api;
    size_t num_in = 0u;
    size_t num_out = 0u;
    litenpu_tensor_view_t *in_views = NULL;
    litenpu_tensor_view_t *out_views = NULL;
    OrtStatus *st;
    size_t i;

    if (k == NULL || k->ort_api == NULL || context == NULL) {
        return;
    }
    api = k->ort_api;

    st = api->KernelContext_GetInputCount(context, &num_in);
    if (st != NULL) {
        api->ReleaseStatus(st);
        return;
    }
    if (api->KernelContext_GetOutputCount != NULL) {
        st = api->KernelContext_GetOutputCount(context, &num_out);
        if (st != NULL) {
            api->ReleaseStatus(st);
            return;
        }
    } else {
        num_out = k->num_outputs;
    }

    if (num_in != k->num_inputs || num_out != k->num_outputs) {
        snprintf(k->last_error, sizeof(k->last_error), "ORT kernel input/output count mismatch");
        return;
    }

    in_views  = (litenpu_tensor_view_t *)calloc(num_in > 0u ? num_in : 1u, sizeof(*in_views));
    out_views = (litenpu_tensor_view_t *)calloc(num_out > 0u ? num_out : 1u, sizeof(*out_views));
    if (in_views == NULL || out_views == NULL) {
        free(in_views);
        free(out_views);
        return;
    }

    for (i = 0u; i < num_in; ++i) {
        const OrtValue *in_val = NULL;
        st = api->KernelContext_GetInput(context, i, &in_val);
        if (st != NULL || in_val == NULL) {
            if (st != NULL) {
                api->ReleaseStatus(st);
            }
            goto cleanup;
        }
        if (ort_fill_tensor_view(api, (OrtValue *)(uintptr_t)in_val, &in_views[i]) != LITENPU_OK) {
            goto cleanup;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        litenpu_io_info_t info;
        int64_t dims[4] = {1, 1, 1, 1};
        size_t ndim;
        size_t d;
        OrtValue *out_val = NULL;

        if (litenpu_model_get_output_info(k->model, (uint32_t)i, &info) != LITENPU_OK) {
            goto cleanup;
        }
        ndim = (info.ndim >= 1u && info.ndim <= 4u) ? (size_t)info.ndim : 1u;
        for (d = 0u; d < ndim; ++d) {
            dims[d] = (int64_t)info.shape[d];
        }
        st = api->KernelContext_GetOutput(context, i, dims, ndim, &out_val);
        if (st != NULL || out_val == NULL) {
            if (st != NULL) {
                api->ReleaseStatus(st);
            }
            goto cleanup;
        }
        if (ort_fill_tensor_view(api, out_val, &out_views[i]) != LITENPU_OK) {
            goto cleanup;
        }
    }

    (void)litenpu_ort_custom_op_compute(
        k,
        in_views,
        (uint32_t)num_in,
        out_views,
        (uint32_t)num_out,
        NULL
    );

cleanup:
    free(in_views);
    free(out_views);
}

static void ort_kernel_destroy(void *op_kernel)
{
    litenpu_ort_custom_op_destroy((litenpu_ort_kernel_t *)op_kernel);
}

static const OrtCustomOp g_litenpu_ort_custom_op = {
    ORT_API_VERSION,
    ort_create_kernel,
    ort_get_name,
    ort_get_ep_type,
    ort_get_input_type,
    ort_get_input_type_count,
    ort_get_output_type,
    ort_get_output_type_count,
    ort_kernel_compute,
    ort_kernel_destroy,
    ort_get_io_characteristic,
    ort_get_io_characteristic,
    ort_get_input_mem_type,
    ort_get_variadic_min_arity,
    ort_get_variadic_homogeneity,
    ort_get_variadic_min_arity,
    ort_get_variadic_homogeneity
};

const OrtCustomOp *litenpu_ort_get_custom_op_descriptor(void)
{
    return &g_litenpu_ort_custom_op;
}

OrtStatus *RegisterCustomOps(OrtSessionOptions *options, const OrtApiBase *api_base)
{
    const OrtApi *api;
    OrtCustomOpDomain *domain = NULL;
    OrtStatus *st;

    if (options == NULL || api_base == NULL || api_base->GetApi == NULL) {
        return NULL;
    }
    api = api_base->GetApi(ORT_API_VERSION);
    if (api == NULL) {
        return NULL;
    }

    st = api->CreateCustomOpDomain(LITENPU_ORT_OP_DOMAIN, &domain);
    if (st != NULL) {
        return st;
    }

    st = api->CustomOpDomain_Add(domain, &g_litenpu_ort_custom_op);
    if (st != NULL) {
        if (api->ReleaseCustomOpDomain != NULL) {
            api->ReleaseCustomOpDomain(domain);
        }
        return st;
    }

    st = api->AddCustomOpDomain(options, domain);
    return st;
}
