/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Zero-ORT-source-rebuild ONNX Runtime CustomOp plugin & C API for
 * `com.litenpu::LiteNPUSubgraph` built on `litenpu_model_t` + `litenpu_session_t`.
 */

#ifndef LITENPU_ADAPTERS_ORT_CUSTOM_OP_H
#define LITENPU_ADAPTERS_ORT_CUSTOM_OP_H

#include <stddef.h>
#include <stdint.h>

#include "litenpu_session.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITENPU_ORT_OP_DOMAIN "com.litenpu"
#define LITENPU_ORT_OP_NAME   "LiteNPUSubgraph"

/* Minimal ABI-Compatible ORT C Declarations (Guarded When Real ORT Headers Are Present) --------- */

#ifndef ORT_API_VERSION
#define ORT_API_VERSION 14

typedef enum {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED = 0,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT     = 1,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8     = 2,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8      = 3,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16    = 4,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16     = 5,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32     = 6,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64     = 7,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16   = 10,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16  = 16
} ONNXTensorElementDataType;

typedef enum {
    INPUT_OUTPUT_REQUIRED = 0,
    INPUT_OUTPUT_OPTIONAL = 1,
    INPUT_OUTPUT_VARIADIC = 2
} OrtCustomOpInputOutputCharacteristic;

typedef enum {
    OrtMemTypeCPUInput  = -2,
    OrtMemTypeCPUOutput = -1,
    OrtMemTypeDefault   = 0
} OrtMemType;

typedef enum {
    ORT_OK           = 0,
    ORT_FAIL         = 1,
    ORT_INVALID_ARG  = 2,
    ORT_RUNTIME_EXCEPTION = 6
} OrtErrorCode;

typedef struct OrtStatus                 OrtStatus;
typedef struct OrtSessionOptions         OrtSessionOptions;
typedef struct OrtCustomOpDomain         OrtCustomOpDomain;
typedef struct OrtKernelInfo             OrtKernelInfo;
typedef struct OrtKernelContext          OrtKernelContext;
typedef struct OrtValue                  OrtValue;
typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef struct OrtAllocator              OrtAllocator;
typedef struct OrtApi                    OrtApi;
typedef struct OrtApiBase                OrtApiBase;
typedef struct OrtCustomOp               OrtCustomOp;

struct OrtApiBase {
    const OrtApi *(*GetApi)(uint32_t version);
    const char   *(*GetVersionString)(void);
};

struct OrtApi {
    OrtStatus *(*CreateStatus)(OrtErrorCode code, const char *msg);
    void       (*ReleaseStatus)(OrtStatus *status);
    OrtStatus *(*CreateCustomOpDomain)(const char *domain, OrtCustomOpDomain **out);
    void       (*ReleaseCustomOpDomain)(OrtCustomOpDomain *domain);
    OrtStatus *(*CustomOpDomain_Add)(OrtCustomOpDomain *domain, const OrtCustomOp *op);
    OrtStatus *(*AddCustomOpDomain)(OrtSessionOptions *options, OrtCustomOpDomain *domain);
    OrtStatus *(*KernelInfoGetAttribute_string)(
        const OrtKernelInfo *info, const char *name, char *out, size_t *size);
    OrtStatus *(*KernelContext_GetInputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus *(*KernelContext_GetOutputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus *(*KernelContext_GetInput)(
        const OrtKernelContext *context, size_t index, const OrtValue **out);
    OrtStatus *(*KernelContext_GetOutput)(
        OrtKernelContext *context, size_t index, const int64_t *dim_values, size_t dim_count, OrtValue **out);
    OrtStatus *(*GetTensorTypeAndShape)(const OrtValue *value, OrtTensorTypeAndShapeInfo **out);
    void       (*ReleaseTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo *info);
    OrtStatus *(*GetTensorElementType)(
        const OrtTensorTypeAndShapeInfo *info, ONNXTensorElementDataType *out);
    OrtStatus *(*GetDimensionsCount)(const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus *(*GetDimensions)(
        const OrtTensorTypeAndShapeInfo *info, int64_t *dim_values, size_t dim_values_length);
    OrtStatus *(*GetTensorMutableData)(OrtValue *value, void **out);
};

struct OrtCustomOp {
    uint32_t version;
    void *(*CreateKernel)(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info);
    const char *(*GetName)(const OrtCustomOp *op);
    const char *(*GetExecutionProviderType)(const OrtCustomOp *op);
    ONNXTensorElementDataType (*GetInputType)(const OrtCustomOp *op, size_t index);
    size_t (*GetInputTypeCount)(const OrtCustomOp *op);
    ONNXTensorElementDataType (*GetOutputType)(const OrtCustomOp *op, size_t index);
    size_t (*GetOutputTypeCount)(const OrtCustomOp *op);
    void (*KernelCompute)(void *op_kernel, OrtKernelContext *context);
    void (*KernelDestroy)(void *op_kernel);
    OrtCustomOpInputOutputCharacteristic (*GetInputCharacteristic)(const OrtCustomOp *op, size_t index);
    OrtCustomOpInputOutputCharacteristic (*GetOutputCharacteristic)(const OrtCustomOp *op, size_t index);
    OrtMemType (*GetInputMemoryType)(const OrtCustomOp *op, size_t index);
    int (*GetVariadicInputMinArity)(const OrtCustomOp *op);
    int (*GetVariadicInputHomogeneity)(const OrtCustomOp *op);
    int (*GetVariadicOutputMinArity)(const OrtCustomOp *op);
    int (*GetVariadicOutputHomogeneity)(const OrtCustomOp *op);
};

#endif /* !ORT_API_VERSION */

/* Direct C Kernel API & ORT CustomOp Plugin Entrypoints --------------------------------------- */

typedef struct litenpu_ort_kernel litenpu_ort_kernel_t;

int litenpu_ort_custom_op_create(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out);

int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);

void litenpu_ort_custom_op_destroy(litenpu_ort_kernel_t *kernel);

const char *litenpu_ort_custom_op_last_error(const litenpu_ort_kernel_t *kernel);
uint32_t    litenpu_ort_custom_op_num_inputs(const litenpu_ort_kernel_t *kernel);
uint32_t    litenpu_ort_custom_op_num_outputs(const litenpu_ort_kernel_t *kernel);

const OrtCustomOp *litenpu_ort_get_custom_op_descriptor(void);

OrtStatus *RegisterCustomOps(OrtSessionOptions *options, const OrtApiBase *api_base);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_CUSTOM_OP_H */
