/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pure C99 ONNX Runtime CustomOp plugin runner (`dlopen`s `liblitenpu_ort.so`,
 * calls `RegisterCustomOps` with a real-ABI `OrtApiBase`/`OrtApi` table,
 * executes `CreateKernelV2` -> `KernelComputeV2` -> `KernelDestroy` on FP32
 * NCHW/logical tensors, and verifies 0-ULP). Works on both x86_64 and RV32IMA musl.
 */

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_custom_op.h"

#define RUNNER_MAX_IO    16u
#define RUNNER_MAX_DIMS  6u

/* Minimal Real-ABI ORT Runtime Objects Backing `OrtApiBase` / `OrtApi` ------------------------- */

struct OrtStatus {
    OrtErrorCode code;
    char         msg[512];
};

struct OrtSessionOptions {
    OrtCustomOpDomain *domains[8];
    size_t             num_domains;
};

struct OrtCustomOpDomain {
    char               name[64];
    const OrtCustomOp *ops[8];
    size_t             num_ops;
};

struct OrtTensorTypeAndShapeInfo {
    ONNXTensorElementDataType dtype;
    size_t                    ndim;
    int64_t                   dims[RUNNER_MAX_DIMS];
};

struct OrtValue {
    struct OrtTensorTypeAndShapeInfo tsi;
    void                            *data;
    size_t                           byte_size;
    bool                             owns_data;
};

typedef enum {
    ATTR_MODE_BOTH   = 0,
    ATTR_MODE_TENSOR = 1,
    ATTR_MODE_BLOB   = 2
} runner_attr_mode_t;

struct OrtKernelInfo {
    const uint8_t     *pkg_bytes;
    size_t             pkg_len;
    const char        *device_uri;
    const char        *fallback_policy;
    runner_attr_mode_t attr_mode;
};

struct OrtKernelContext {
    size_t                    num_in;
    size_t                    num_out;
    OrtValue                 *ins[RUNNER_MAX_IO];
    OrtValue                 *outs[RUNNER_MAX_IO];
    ONNXTensorElementDataType out_dtypes[RUNNER_MAX_IO];
};

static void *ORT_API_CALL mock_alloc(OrtAllocator *this_, size_t size)
{
    (void)this_;
    return malloc(size > 0u ? size : 1u);
}

static void ORT_API_CALL mock_free(OrtAllocator *this_, void *p)
{
    (void)this_;
    free(p);
}

static OrtAllocator g_mock_allocator = {
    .version = LITENPU_ORT_API_VERSION,
    .Alloc   = mock_alloc,
    .Free    = mock_free,
    .Info    = NULL,
    .Reserve = mock_alloc
};

static size_t dtype_byte_width(ONNXTensorElementDataType et)
{
    switch (et) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        return 4u;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        return 2u;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        return 1u;
    default:
        return 0u;
    }
}

static OrtStatus *ORT_API_CALL mock_create_status(OrtErrorCode code, const char *msg)
{
    OrtStatus *st = (OrtStatus *)calloc(1u, sizeof(*st));
    if (st != NULL) {
        st->code = code;
        snprintf(st->msg, sizeof(st->msg), "%s", (msg != NULL) ? msg : "");
    }
    return st;
}

static OrtErrorCode ORT_API_CALL mock_get_error_code(const OrtStatus *status)
{
    return (status != NULL) ? status->code : ORT_OK;
}

static const char *ORT_API_CALL mock_get_error_message(const OrtStatus *status)
{
    return (status != NULL) ? status->msg : "";
}

static void ORT_API_CALL mock_release_status(OrtStatus *status)
{
    free(status);
}

static OrtStatus *ORT_API_CALL mock_create_custom_op_domain(
    const char         *domain,
    OrtCustomOpDomain **out)
{
    OrtCustomOpDomain *d;
    if (domain == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL domain arg");
    }
    d = (OrtCustomOpDomain *)calloc(1u, sizeof(*d));
    if (d == NULL) {
        return mock_create_status(ORT_FAIL, "OOM OrtCustomOpDomain");
    }
    snprintf(d->name, sizeof(d->name), "%s", domain);
    *out = d;
    return NULL;
}

static void ORT_API_CALL mock_release_custom_op_domain(OrtCustomOpDomain *domain)
{
    free(domain);
}

static OrtStatus *ORT_API_CALL mock_custom_op_domain_add(
    OrtCustomOpDomain *domain,
    const OrtCustomOp *op)
{
    if (domain == NULL || op == NULL || domain->num_ops >= 8u) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Cannot add CustomOp to domain");
    }
    domain->ops[domain->num_ops++] = op;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_add_custom_op_domain(
    OrtSessionOptions *options,
    OrtCustomOpDomain *domain)
{
    if (options == NULL || domain == NULL || options->num_domains >= 8u) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Cannot add domain to SessionOptions");
    }
    options->domains[options->num_domains++] = domain;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_allocator(OrtAllocator **out)
{
    if (out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL allocator out");
    }
    *out = &g_mock_allocator;
    return NULL;
}

static void ORT_API_CALL mock_release_value(OrtValue *value)
{
    if (value == NULL) {
        return;
    }
    if (value->owns_data) {
        free(value->data);
    }
    free(value);
}

static OrtStatus *ORT_API_CALL mock_get_attr_string(
    const OrtKernelInfo *info,
    const char          *name,
    char                *out,
    size_t              *size)
{
    const char *src = NULL;
    size_t raw_len = 0u;
    bool is_binary_blob = false;

    if (info == NULL || name == NULL || size == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Invalid attr_string args");
    }

    if (strcmp(name, "litenpu_pkg_blob") == 0 && info->attr_mode != ATTR_MODE_TENSOR) {
        src = (const char *)info->pkg_bytes;
        raw_len = info->pkg_len;
        is_binary_blob = true;
    } else if (strcmp(name, "device_uri") == 0 && info->device_uri != NULL && info->device_uri[0] != '\0') {
        src = info->device_uri;
        raw_len = strlen(src);
    } else if (strcmp(name, "fallback_policy") == 0 && info->fallback_policy != NULL && info->fallback_policy[0] != '\0') {
        src = info->fallback_policy;
        raw_len = strlen(src);
    } else {
        return mock_create_status(ORT_FAIL, "Attribute not found");
    }

    /* Match real ORT behavior: include trailing NUL byte in size and copy full bytes. */
    (void)is_binary_blob;
    if (out == NULL) {
        *size = raw_len + 1u;
        return NULL;
    }
    if (*size < raw_len + 1u) {
        *size = raw_len + 1u;
        return mock_create_status(ORT_FAIL, "Buffer too small");
    }
    if (raw_len > 0u) {
        memcpy(out, src, raw_len);
    }
    out[raw_len] = '\0';
    *size = raw_len + 1u;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_attr_tensor(
    const OrtKernelInfo  *info,
    const char           *name,
    OrtAllocator         *allocator,
    OrtValue            **out)
{
    OrtValue *v;

    (void)allocator;
    if (info == NULL || name == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Invalid attr_tensor args");
    }
    if (strcmp(name, "litenpu_pkg_tensor") != 0 || info->attr_mode == ATTR_MODE_BLOB ||
        info->pkg_bytes == NULL || info->pkg_len == 0u) {
        return mock_create_status(ORT_FAIL, "Tensor attribute not found");
    }
    v = (OrtValue *)calloc(1u, sizeof(*v));
    if (v == NULL) {
        return mock_create_status(ORT_FAIL, "OOM OrtValue");
    }
    v->data = malloc(info->pkg_len);
    if (v->data == NULL) {
        free(v);
        return mock_create_status(ORT_FAIL, "OOM tensor attr data");
    }
    memcpy(v->data, info->pkg_bytes, info->pkg_len);
    v->byte_size   = info->pkg_len;
    v->owns_data   = true;
    v->tsi.dtype   = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    v->tsi.ndim    = 1u;
    v->tsi.dims[0] = (int64_t)info->pkg_len;
    *out = v;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_ctx_get_input_count(
    const OrtKernelContext *context,
    size_t                 *out)
{
    if (context == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL context");
    }
    *out = context->num_in;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_ctx_get_output_count(
    const OrtKernelContext *context,
    size_t                 *out)
{
    if (context == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL context");
    }
    *out = context->num_out;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_ctx_get_input(
    const OrtKernelContext  *context,
    size_t                   index,
    const OrtValue         **out)
{
    if (context == NULL || out == NULL || index >= context->num_in) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Input index out of bounds");
    }
    *out = context->ins[index];
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_ctx_get_output(
    OrtKernelContext *context,
    size_t            index,
    const int64_t    *dim_values,
    size_t            dim_count,
    OrtValue        **out)
{
    OrtValue *v;
    size_t elems = 1u;
    size_t esz;
    size_t d;

    if (context == NULL || dim_values == NULL || out == NULL ||
        index >= context->num_out || dim_count == 0u || dim_count > RUNNER_MAX_DIMS) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Invalid GetOutput args");
    }
    esz = dtype_byte_width(context->out_dtypes[index]);
    if (esz == 0u) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Unsupported output dtype");
    }

    v = (OrtValue *)calloc(1u, sizeof(*v));
    if (v == NULL) {
        return mock_create_status(ORT_FAIL, "OOM output OrtValue");
    }
    v->tsi.dtype = context->out_dtypes[index];
    v->tsi.ndim  = dim_count;
    for (d = 0u; d < dim_count; ++d) {
        v->tsi.dims[d] = dim_values[d];
        elems *= (size_t)dim_values[d];
    }
    v->byte_size = elems * esz;
    v->data = calloc(v->byte_size > 0u ? v->byte_size : 1u, 1u);
    if (v->data == NULL) {
        free(v);
        return mock_create_status(ORT_FAIL, "OOM output buffer");
    }
    v->owns_data = true;
    if (context->outs[index] != NULL) {
        mock_release_value(context->outs[index]);
    }
    context->outs[index] = v;
    *out = v;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_tensor_type_and_shape(
    const OrtValue             *value,
    OrtTensorTypeAndShapeInfo **out)
{
    OrtTensorTypeAndShapeInfo *tsi;
    if (value == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL value");
    }
    tsi = (OrtTensorTypeAndShapeInfo *)malloc(sizeof(*tsi));
    if (tsi == NULL) {
        return mock_create_status(ORT_FAIL, "OOM tsi");
    }
    *tsi = value->tsi;
    *out = tsi;
    return NULL;
}

static void ORT_API_CALL mock_release_tsi(OrtTensorTypeAndShapeInfo *info)
{
    free(info);
}

static OrtStatus *ORT_API_CALL mock_get_tensor_elem_type(
    const OrtTensorTypeAndShapeInfo *info,
    ONNXTensorElementDataType       *out)
{
    if (info == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL tsi");
    }
    *out = info->dtype;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_dims_count(
    const OrtTensorTypeAndShapeInfo *info,
    size_t                          *out)
{
    if (info == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL tsi");
    }
    *out = info->ndim;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_dims(
    const OrtTensorTypeAndShapeInfo *info,
    int64_t                         *dim_values,
    size_t                           dim_values_length)
{
    size_t i;
    if (info == NULL || dim_values == NULL || dim_values_length < info->ndim) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "Invalid GetDimensions");
    }
    for (i = 0u; i < info->ndim; ++i) {
        dim_values[i] = info->dims[i];
    }
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_shape_elem_count(
    const OrtTensorTypeAndShapeInfo *info,
    size_t                          *out)
{
    size_t i;
    size_t total = 1u;
    if (info == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL tsi");
    }
    for (i = 0u; i < info->ndim; ++i) {
        total *= (size_t)info->dims[i];
    }
    *out = total;
    return NULL;
}

static OrtStatus *ORT_API_CALL mock_get_tensor_mutable_data(OrtValue *value, void **out)
{
    if (value == NULL || out == NULL) {
        return mock_create_status(ORT_INVALID_ARGUMENT, "NULL OrtValue");
    }
    *out = value->data;
    return NULL;
}

static const OrtApi g_mock_ort_api = {
    .CreateStatus                   = mock_create_status,
    .GetErrorCode                   = mock_get_error_code,
    .GetErrorMessage                = mock_get_error_message,
    .ReleaseStatus                  = mock_release_status,
    .CreateCustomOpDomain           = mock_create_custom_op_domain,
    .ReleaseCustomOpDomain          = mock_release_custom_op_domain,
    .CustomOpDomain_Add             = mock_custom_op_domain_add,
    .AddCustomOpDomain              = mock_add_custom_op_domain,
    .GetAllocatorWithDefaultOptions = mock_get_allocator,
    .ReleaseValue                   = mock_release_value,
    .KernelInfoGetAttribute_string  = mock_get_attr_string,
    .KernelInfoGetAttribute_tensor  = mock_get_attr_tensor,
    .KernelContext_GetInputCount    = mock_ctx_get_input_count,
    .KernelContext_GetOutputCount   = mock_ctx_get_output_count,
    .KernelContext_GetInput         = mock_ctx_get_input,
    .KernelContext_GetOutput        = mock_ctx_get_output,
    .GetTensorTypeAndShape          = mock_get_tensor_type_and_shape,
    .ReleaseTensorTypeAndShapeInfo  = mock_release_tsi,
    .GetTensorElementType           = mock_get_tensor_elem_type,
    .GetDimensionsCount             = mock_get_dims_count,
    .GetDimensions                  = mock_get_dims,
    .GetTensorShapeElementCount     = mock_get_shape_elem_count,
    .GetTensorMutableData           = mock_get_tensor_mutable_data
};

static const OrtApi *ORT_API_CALL mock_get_api(uint32_t version)
{
    if (version >= 14u && version <= 32u) {
        return &g_mock_ort_api;
    }
    return NULL;
}

static const char *ORT_API_CALL mock_get_version_string(void)
{
    return "1.21.0-litenpu-c-harness";
}

static const OrtApiBase g_mock_api_base = {
    .GetApi           = mock_get_api,
    .GetVersionString = mock_get_version_string
};

/* File & `.pkg.bin` IO Shape Helpers ------------------------------------------------------------ */

static uint32_t read_le32(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) |
           (((uint32_t)p[3]) << 24);
}

static uint8_t *read_entire_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;

    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int write_entire_file(const char *path, const void *buf, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return -1;
    }
    if (len > 0u && fwrite(buf, 1u, len, fp) != len) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}

static bool parse_pkg_primary_input_shape(
    const uint8_t *pkg,
    size_t         pkg_len,
    int64_t       *dims_out,
    size_t        *ndim_out)
{
    uint32_t num_layers;
    uint32_t io_cnt;
    uint32_t w_off, w_bytes, e_off, e_bytes;
    uint64_t layers_end, w_end, e_end, base_end, trailer_off, total_bytes;
    uint32_t i;

    if (pkg == NULL || pkg_len < 64u) {
        return false;
    }
    if (read_le32(pkg + 0u) != 0x4E4E584Cu) { /* "LXNN" */
        return false;
    }
    num_layers = read_le32(pkg + 12u);
    io_cnt     = (uint32_t)pkg[39];
    w_off      = read_le32(pkg + 44u);
    w_bytes    = read_le32(pkg + 48u);
    e_off      = read_le32(pkg + 52u);
    e_bytes    = read_le32(pkg + 56u);

    layers_end = 64ULL + ((uint64_t)num_layers * 64ULL);
    if ((w_bytes != 0u && (uint64_t)w_off < layers_end) ||
        (e_bytes != 0u && (uint64_t)e_off < layers_end)) {
        return false;
    }
    w_end    = (uint64_t)w_off + (uint64_t)w_bytes;
    e_end    = (uint64_t)e_off + (uint64_t)e_bytes;
    base_end = layers_end;
    if (w_end > base_end) {
        base_end = w_end;
    }
    if (e_end > base_end) {
        base_end = e_end;
    }
    trailer_off = (base_end + 63ULL) & ~63ULL;
    if (io_cnt == 0u || io_cnt > 127u) {
        return false;
    }
    total_bytes = trailer_off + ((uint64_t)io_cnt * 64ULL);
    if (total_bytes > 0xFFFFFFFFULL || total_bytes > (uint64_t)pkg_len) {
        return false;
    }
    for (i = 0u; i < io_cnt; ++i) {
        const uint8_t *rec = pkg + (size_t)trailer_off + (size_t)i * 64u;
        if (rec[0] == 0u) { /* IO_DIR_INPUT */
            uint32_t nd = rec[3];
            uint32_t d;
            if (nd == 0u || nd > 4u) {
                return false;
            }
            for (d = 0u; d < nd; ++d) {
                uint32_t dim_u = read_le32(rec + 20u + d * 4u);
                if (dim_u == 0u) {
                    return false;
                }
                dims_out[d] = (int64_t)dim_u;
            }
            *ndim_out = (size_t)nd;
            return true;
        }
    }
    return false;
}

static bool parse_shape_csv(const char *s, int64_t *dims_out, size_t *ndim_out)
{
    size_t n = 0u;
    const char *p = s;

    if (s == NULL || s[0] == '\0') {
        return false;
    }
    while (*p != '\0') {
        char *end = NULL;
        long long v;
        if (n >= RUNNER_MAX_DIMS) {
            return false;
        }
        v = strtoll(p, &end, 10);
        if (end == p || v <= 0) {
            return false;
        }
        dims_out[n++] = (int64_t)v;
        if (*end == ',') {
            p = end + 1;
            if (*p == '\0') {
                return false;
            }
        } else if (*end == '\0') {
            break;
        } else {
            return false;
        }
    }
    *ndim_out = n;
    return (n > 0u);
}

static ONNXTensorElementDataType parse_dtype_flag(const char *s)
{
    if (strcmp(s, "fp32") == 0 || strcmp(s, "float") == 0) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    if (strcmp(s, "int8") == 0) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    }
    if (strcmp(s, "uint8") == 0) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    }
    if (strcmp(s, "int16") == 0) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
    }
    if (strcmp(s, "uint16") == 0) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
    }
    if (strcmp(s, "int32") == 0) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    }
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static void resolve_default_plugin(const char *argv0, char *out, size_t cap)
{
    const char *slash = (argv0 != NULL) ? strrchr(argv0, '/') : NULL;
    if (slash != NULL) {
        size_t dir_len = (size_t)(slash - argv0);
        if (dir_len + 18u < cap) {
            memcpy(out, argv0, dir_len);
            snprintf(out + dir_len, cap - dir_len, "/liblitenpu_ort.so");
            return;
        }
    }
    snprintf(out, cap, "./liblitenpu_ort.so");
}

static const char *safe_prog(const char *p)
{
    return (p != NULL) ? p : "ort_plugin_runner_c";
}

static void print_usage(const char *prog)
{
    printf(
        "Usage: %s --pkg <model.pkg.bin> --in <in.bin> [options]\n"
        "\n"
        "Options:\n"
        "  --plugin <path.so>             Path to liblitenpu_ort.so (default: <exe_dir>/liblitenpu_ort.so)\n"
        "  --pkg <model.pkg.bin>          Compiled LiteNPU package binary\n"
        "  --in <in.bin>                  Input tensor binary (default FP32 NCHW/logical)\n"
        "  --ref <ref.bin>                Reference output binary for 0-ULP verification\n"
        "  --out <out.bin>                Write output 0 bytes to file\n"
        "  --uri <device_uri>             LiteNPU device URI attribute\n"
        "  --policy <disabled|auto_cpu|force_cpu>  Fallback policy attribute (default: disabled)\n"
        "  --in-dtype <fp32|int8|uint8|int16|uint16|int32>   Input dtype (default: fp32)\n"
        "  --out-dtype <fp32|int8|uint8|int16|uint16|int32>  Output dtype (default: fp32)\n"
        "  --in-shape <d0,d1,...>         Override input shape (auto-detected from .pkg.bin if omitted)\n"
        "  --attr-mode <both|tensor|blob> Package attribute mode (default: both)\n"
        "  --tol <float>                  Max allowed abs diff vs --ref (default: 0.0)\n",
        safe_prog(prog));
}

int main(int argc, char **argv)
{
    char default_plugin[512];
    const char *plugin_path = NULL;
    const char *pkg_path = NULL;
    const char *in_path = NULL;
    const char *ref_path = NULL;
    const char *out_path = NULL;
    const char *uri = NULL;
    const char *policy = "disabled";
    const char *in_shape_str = NULL;
    ONNXTensorElementDataType in_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    ONNXTensorElementDataType out_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    runner_attr_mode_t attr_mode = ATTR_MODE_BOTH;
    double tol = 0.0;

    uint8_t *pkg_buf = NULL;
    size_t pkg_len = 0u;
    uint8_t *in_buf = NULL;
    size_t in_len = 0u;
    uint8_t *ref_buf = NULL;
    size_t ref_len = 0u;

    void *dl_handle = NULL;
    OrtStatus *(ORT_API_CALL *reg_fn)(OrtSessionOptions *, const OrtApiBase *) = NULL;
    OrtSessionOptions sess_opts;
    const OrtCustomOp *op = NULL;
    void *kernel = NULL;
    OrtStatus *st = NULL;
    struct OrtKernelInfo kinfo;
    struct OrtValue in_val;
    struct OrtKernelContext kctx;
    int64_t in_dims[RUNNER_MAX_DIMS] = {1, 1, 1, 1, 1, 1};
    size_t in_ndim = 0u;
    size_t expected_in_bytes = 1u;
    size_t d;
    int i;
    int exit_code = 1;

    /* Zero-initialize stack ORT structs before any error path can jump to `cleanup:`. */
    memset(&sess_opts, 0, sizeof(sess_opts));
    memset(&kinfo, 0, sizeof(kinfo));
    memset(&in_val, 0, sizeof(in_val));
    memset(&kctx, 0, sizeof(kctx));

    resolve_default_plugin((argc > 0) ? argv[0] : NULL, default_plugin, sizeof(default_plugin));
    plugin_path = default_plugin;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage((argc > 0) ? argv[0] : NULL);
            return 0;
        } else if (strcmp(argv[i], "--plugin") == 0 && i + 1 < argc) {
            plugin_path = argv[++i];
        } else if (strcmp(argv[i], "--pkg") == 0 && i + 1 < argc) {
            pkg_path = argv[++i];
        } else if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) {
            ref_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--uri") == 0 && i + 1 < argc) {
            uri = argv[++i];
        } else if (strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
            policy = argv[++i];
        } else if (strcmp(argv[i], "--in-dtype") == 0 && i + 1 < argc) {
            in_dtype = parse_dtype_flag(argv[++i]);
        } else if (strcmp(argv[i], "--out-dtype") == 0 && i + 1 < argc) {
            out_dtype = parse_dtype_flag(argv[++i]);
        } else if (strcmp(argv[i], "--in-shape") == 0 && i + 1 < argc) {
            in_shape_str = argv[++i];
        } else if (strcmp(argv[i], "--attr-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "tensor") == 0) {
                attr_mode = ATTR_MODE_TENSOR;
            } else if (strcmp(m, "blob") == 0) {
                attr_mode = ATTR_MODE_BLOB;
            } else {
                attr_mode = ATTR_MODE_BOTH;
            }
        } else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) {
            char *tol_end = NULL;
            tol = strtod(argv[++i], &tol_end);
            if (tol_end == argv[i] || *tol_end != '\0' || isnan(tol) || tol < 0.0) {
                fprintf(stderr, "Error: invalid --tol value '%s'\n", argv[i]);
                return 2;
            }
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", argv[i]);
            return 2;
        }
    }

    if (pkg_path == NULL || in_path == NULL ||
        in_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED ||
        out_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
        fprintf(stderr, "Error: --pkg and --in (with valid dtypes) are required.\n");
        return 2;
    }

    pkg_buf = read_entire_file(pkg_path, &pkg_len);
    in_buf  = read_entire_file(in_path, &in_len);
    if (pkg_buf == NULL || in_buf == NULL) {
        fprintf(stderr, "FAIL: cannot read --pkg or --in file\n");
        goto cleanup;
    }

    if (in_shape_str != NULL) {
        if (!parse_shape_csv(in_shape_str, in_dims, &in_ndim)) {
            fprintf(stderr, "FAIL: invalid --in-shape '%s'\n", in_shape_str);
            goto cleanup;
        }
    } else if (!parse_pkg_primary_input_shape(pkg_buf, pkg_len, in_dims, &in_ndim)) {
        size_t esz = dtype_byte_width(in_dtype);
        in_ndim = 1u;
        in_dims[0] = (int64_t)(in_len / (esz > 0u ? esz : 1u));
    }

    expected_in_bytes = dtype_byte_width(in_dtype);
    for (d = 0u; d < in_ndim; ++d) {
        size_t dim_sz = (in_dims[d] > 0) ? (size_t)in_dims[d] : 0u;
        if (dim_sz == 0u || expected_in_bytes > (SIZE_MAX / dim_sz)) {
            fprintf(stderr, "FAIL: input shape element count overflow or zero\n");
            goto cleanup;
        }
        expected_in_bytes *= dim_sz;
    }
    if (expected_in_bytes != in_len) {
        fprintf(
            stderr,
            "FAIL: input file size %zu != expected %zu bytes\n",
            in_len,
            expected_in_bytes
        );
        goto cleanup;
    }

    dl_handle = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (dl_handle == NULL) {
        fprintf(stderr, "FAIL: dlopen(%s): %s\n", plugin_path, dlerror());
        goto cleanup;
    }

    *(void **)(&reg_fn) = dlsym(dl_handle, "RegisterCustomOps");
    if (reg_fn == NULL) {
        fprintf(stderr, "FAIL: dlsym(RegisterCustomOps): %s\n", dlerror());
        goto cleanup;
    }

    memset(&sess_opts, 0, sizeof(sess_opts));
    st = reg_fn(&sess_opts, &g_mock_api_base);
    if (st != NULL) {
        fprintf(stderr, "FAIL: RegisterCustomOps: %s\n", mock_get_error_message(st));
        mock_release_status(st);
        goto cleanup;
    }

    for (d = 0u; d < sess_opts.num_domains && op == NULL; ++d) {
        OrtCustomOpDomain *dom = sess_opts.domains[d];
        size_t j;
        if (dom != NULL && strcmp(dom->name, LITENPU_ORT_OP_DOMAIN) == 0) {
            for (j = 0u; j < dom->num_ops; ++j) {
                if (dom->ops[j] != NULL &&
                    dom->ops[j]->GetName != NULL &&
                    strcmp(dom->ops[j]->GetName(dom->ops[j]), LITENPU_ORT_OP_NAME) == 0) {
                    op = dom->ops[j];
                    break;
                }
            }
        }
    }
    if (op == NULL || op->CreateKernelV2 == NULL || op->KernelComputeV2 == NULL ||
        op->KernelDestroy == NULL) {
        fprintf(stderr, "FAIL: LiteNPUSubgraph OrtCustomOp V2 callbacks missing\n");
        goto cleanup;
    }

    memset(&kinfo, 0, sizeof(kinfo));
    kinfo.pkg_bytes       = pkg_buf;
    kinfo.pkg_len         = pkg_len;
    kinfo.device_uri      = uri;
    kinfo.fallback_policy = policy;
    kinfo.attr_mode       = attr_mode;

    st = op->CreateKernelV2(op, &g_mock_ort_api, &kinfo, &kernel);
    if (st != NULL || kernel == NULL) {
        fprintf(
            stderr,
            "FAIL: CreateKernelV2: %s\n",
            (st != NULL) ? mock_get_error_message(st) : "NULL kernel"
        );
        mock_release_status(st);
        goto cleanup;
    }

    memset(&in_val, 0, sizeof(in_val));
    in_val.tsi.dtype = in_dtype;
    in_val.tsi.ndim  = in_ndim;
    for (d = 0u; d < in_ndim; ++d) {
        in_val.tsi.dims[d] = in_dims[d];
    }
    in_val.data      = in_buf;
    in_val.byte_size = in_len;
    in_val.owns_data = false;

    memset(&kctx, 0, sizeof(kctx));
    kctx.num_in        = 1u;
    kctx.num_out       = 1u;
    kctx.ins[0]        = &in_val;
    kctx.out_dtypes[0] = out_dtype;

    st = op->KernelComputeV2(kernel, &kctx);
    if (st != NULL || kctx.outs[0] == NULL) {
        fprintf(
            stderr,
            "FAIL: KernelComputeV2: %s\n",
            (st != NULL) ? mock_get_error_message(st) : "missing output"
        );
        mock_release_status(st);
        goto cleanup;
    }

    if (out_path != NULL &&
        write_entire_file(out_path, kctx.outs[0]->data, kctx.outs[0]->byte_size) != 0) {
        fprintf(stderr, "FAIL: cannot write --out %s\n", out_path);
        goto cleanup;
    }

    if (ref_path != NULL) {
        double max_abs_diff = 0.0;
        ref_buf = read_entire_file(ref_path, &ref_len);
        if (ref_buf == NULL || ref_len != kctx.outs[0]->byte_size) {
            fprintf(
                stderr,
                "FAIL: ref mismatch (ref_len=%zu out_len=%zu)\n",
                ref_len,
                kctx.outs[0]->byte_size
            );
            goto cleanup;
        }
        if (out_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            const float *got_fp = (const float *)kctx.outs[0]->data;
            const float *ref_fp = (const float *)ref_buf;
            size_t elems = ref_len / sizeof(float);
            size_t idx;
            for (idx = 0u; idx < elems; ++idx) {
                if (isnan(got_fp[idx]) || isnan(ref_fp[idx])) {
                    fprintf(stderr, "FAIL: NaN detected at output element %zu\n", idx);
                    goto cleanup;
                }
                double diff = fabs((double)got_fp[idx] - (double)ref_fp[idx]);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
            }
        } else if (out_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
            const int8_t *got_i8 = (const int8_t *)kctx.outs[0]->data;
            const int8_t *ref_i8 = (const int8_t *)ref_buf;
            size_t idx;
            for (idx = 0u; idx < ref_len; ++idx) {
                double diff = fabs((double)got_i8[idx] - (double)ref_i8[idx]);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
            }
        } else if (out_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16) {
            const int16_t *got_i16 = (const int16_t *)kctx.outs[0]->data;
            const int16_t *ref_i16 = (const int16_t *)ref_buf;
            size_t elems = ref_len / sizeof(int16_t);
            size_t idx;
            for (idx = 0u; idx < elems; ++idx) {
                double diff = fabs((double)got_i16[idx] - (double)ref_i16[idx]);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
            }
        } else if (out_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
            const uint16_t *got_u16 = (const uint16_t *)kctx.outs[0]->data;
            const uint16_t *ref_u16 = (const uint16_t *)ref_buf;
            size_t elems = ref_len / sizeof(uint16_t);
            size_t idx;
            for (idx = 0u; idx < elems; ++idx) {
                double diff = fabs((double)got_u16[idx] - (double)ref_u16[idx]);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
            }
        } else if (out_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
            const int32_t *got_i32 = (const int32_t *)kctx.outs[0]->data;
            const int32_t *ref_i32 = (const int32_t *)ref_buf;
            size_t elems = ref_len / sizeof(int32_t);
            size_t idx;
            for (idx = 0u; idx < elems; ++idx) {
                double diff = fabs((double)got_i32[idx] - (double)ref_i32[idx]);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
            }
        } else {
            const uint8_t *got_u8 = (const uint8_t *)kctx.outs[0]->data;
            size_t idx;
            for (idx = 0u; idx < ref_len; ++idx) {
                double diff = fabs((double)got_u8[idx] - (double)ref_buf[idx]);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
            }
        }
        if (!(max_abs_diff <= tol)) {
            fprintf(
                stderr,
                "FAIL: 0-ULP mismatch max_abs_diff=%.9g > tol=%.9g\n",
                max_abs_diff,
                tol
            );
            goto cleanup;
        }
        if (tol == 0.0 && memcmp(kctx.outs[0]->data, ref_buf, ref_len) != 0) {
            /* Catch -0.0f vs +0.0f or NaN if any */
            fprintf(stderr, "FAIL: byte-exact memcmp mismatch at tol=0\n");
            goto cleanup;
        }
        printf(
            "PASS ORT_PLUGIN_RUNNER_C bytes=%zu max_abs_diff=%.9g 0-ULP\n",
            ref_len,
            max_abs_diff
        );
    } else {
        printf("PASS ORT_PLUGIN_RUNNER_C bytes=%zu\n", kctx.outs[0]->byte_size);
    }

    exit_code = 0;

cleanup:
    for (d = 0u; d < RUNNER_MAX_IO; ++d) {
        if (kctx.outs[d] != NULL) {
            mock_release_value(kctx.outs[d]);
        }
    }
    if (kernel != NULL && op != NULL && op->KernelDestroy != NULL) {
        op->KernelDestroy(kernel);
    }
    if (dl_handle != NULL) {
        /* The plugin destructor never calls back into ORT; release cached mock domains while the mock API is alive. */
        void (*release_domains_fn)(void) = NULL;
        *(void **)(&release_domains_fn) = dlsym(dl_handle, "litenpu_ort_custom_op_release_domains");
        if (release_domains_fn != NULL) {
            release_domains_fn();
        }
        dlclose(dl_handle);
    }
    free(ref_buf);
    free(in_buf);
    free(pkg_buf);
    return exit_code;
}
