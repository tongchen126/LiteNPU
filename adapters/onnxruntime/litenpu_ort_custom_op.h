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

#include "litenpu.h"

#if !defined(ORT_API_VERSION) && defined(__has_include)
#  if __has_include(<onnxruntime_c_api.h>)
#    include <onnxruntime_c_api.h>
#  elif __has_include(<onnxruntime/onnxruntime_c_api.h>)
#    include <onnxruntime/onnxruntime_c_api.h>
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LITENPU_ORT_OP_DOMAIN "com.litenpu"
#define LITENPU_ORT_OP_NAME   "LiteNPUSubgraph"

/* Minimal ABI-Compatible ORT C Declarations (Guarded When Real ORT Headers Are Present) --------- */

#ifndef ORT_API_VERSION
#define ORT_API_VERSION 17

#ifndef ORT_API_CALL
#define ORT_API_CALL
#endif

typedef enum ONNXTensorElementDataType {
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

typedef enum OrtCustomOpInputOutputCharacteristic {
    INPUT_OUTPUT_REQUIRED = 0,
    INPUT_OUTPUT_OPTIONAL = 1,
    INPUT_OUTPUT_VARIADIC = 2
} OrtCustomOpInputOutputCharacteristic;

typedef enum OrtMemType {
    OrtMemTypeCPUInput  = -2,
    OrtMemTypeCPUOutput = -1,
    OrtMemTypeDefault   = 0
} OrtMemType;

typedef enum OrtErrorCode {
    ORT_OK                = 0,
    ORT_FAIL              = 1,
    ORT_INVALID_ARGUMENT  = 2,
    ORT_RUNTIME_EXCEPTION = 6
} OrtErrorCode;

typedef struct OrtStatus                 OrtStatus;
typedef struct OrtSessionOptions         OrtSessionOptions;
typedef struct OrtCustomOpDomain         OrtCustomOpDomain;
typedef struct OrtKernelInfo             OrtKernelInfo;
typedef struct OrtKernelContext          OrtKernelContext;
typedef struct OrtValue                  OrtValue;
typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef struct OrtMemoryInfo             OrtMemoryInfo;
typedef struct OrtShapeInferContext      OrtShapeInferContext;
typedef struct OrtApi                    OrtApi;
typedef struct OrtApiBase                OrtApiBase;
typedef struct OrtCustomOp               OrtCustomOp;

typedef struct OrtAllocator {
    uint32_t version;
    void *(ORT_API_CALL *Alloc)(struct OrtAllocator *this_, size_t size);
    void  (ORT_API_CALL *Free)(struct OrtAllocator *this_, void *p);
    const OrtMemoryInfo *(ORT_API_CALL *Info)(const struct OrtAllocator *this_);
    void *(ORT_API_CALL *Reserve)(struct OrtAllocator *this_, size_t size);
} OrtAllocator;

struct OrtApiBase {
    const OrtApi *(ORT_API_CALL *GetApi)(uint32_t version);
    const char   *(ORT_API_CALL *GetVersionString)(void);
};

struct OrtApi {
    OrtStatus   *(ORT_API_CALL *CreateStatus)(OrtErrorCode code, const char *msg);
    OrtErrorCode (ORT_API_CALL *GetErrorCode)(const OrtStatus *status);
    const char  *(ORT_API_CALL *GetErrorMessage)(const OrtStatus *status);
    void         (ORT_API_CALL *ReleaseStatus)(OrtStatus *status);
    OrtStatus   *(ORT_API_CALL *CreateCustomOpDomain)(const char *domain, OrtCustomOpDomain **out);
    void         (ORT_API_CALL *ReleaseCustomOpDomain)(OrtCustomOpDomain *domain);
    OrtStatus   *(ORT_API_CALL *CustomOpDomain_Add)(OrtCustomOpDomain *domain, const OrtCustomOp *op);
    OrtStatus   *(ORT_API_CALL *AddCustomOpDomain)(OrtSessionOptions *options, OrtCustomOpDomain *domain);
    OrtStatus   *(ORT_API_CALL *GetAllocatorWithDefaultOptions)(OrtAllocator **out);
    void         (ORT_API_CALL *ReleaseValue)(OrtValue *value);
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_string)(
        const OrtKernelInfo *info, const char *name, char *out, size_t *size);
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_tensor)(
        const OrtKernelInfo *info, const char *name, OrtAllocator *allocator, OrtValue **out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetInputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetOutputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetInput)(
        const OrtKernelContext *context, size_t index, const OrtValue **out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetOutput)(
        OrtKernelContext *context, size_t index, const int64_t *dim_values, size_t dim_count, OrtValue **out);
    OrtStatus   *(ORT_API_CALL *GetTensorTypeAndShape)(const OrtValue *value, OrtTensorTypeAndShapeInfo **out);
    void         (ORT_API_CALL *ReleaseTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo *info);
    OrtStatus   *(ORT_API_CALL *GetTensorElementType)(
        const OrtTensorTypeAndShapeInfo *info, ONNXTensorElementDataType *out);
    OrtStatus   *(ORT_API_CALL *GetDimensionsCount)(const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus   *(ORT_API_CALL *GetDimensions)(
        const OrtTensorTypeAndShapeInfo *info, int64_t *dim_values, size_t dim_values_length);
    OrtStatus   *(ORT_API_CALL *GetTensorShapeElementCount)(
        const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus   *(ORT_API_CALL *GetTensorMutableData)(OrtValue *value, void **out);
};

struct OrtCustomOp {
    uint32_t version;
    void *(ORT_API_CALL *CreateKernel)(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info);
    const char *(ORT_API_CALL *GetName)(const OrtCustomOp *op);
    const char *(ORT_API_CALL *GetExecutionProviderType)(const OrtCustomOp *op);
    ONNXTensorElementDataType (ORT_API_CALL *GetInputType)(const OrtCustomOp *op, size_t index);
    size_t (ORT_API_CALL *GetInputTypeCount)(const OrtCustomOp *op);
    ONNXTensorElementDataType (ORT_API_CALL *GetOutputType)(const OrtCustomOp *op, size_t index);
    size_t (ORT_API_CALL *GetOutputTypeCount)(const OrtCustomOp *op);
    void (ORT_API_CALL *KernelCompute)(void *op_kernel, OrtKernelContext *context);
    void (ORT_API_CALL *KernelDestroy)(void *op_kernel);
    OrtCustomOpInputOutputCharacteristic (ORT_API_CALL *GetInputCharacteristic)(const OrtCustomOp *op, size_t index);
    OrtCustomOpInputOutputCharacteristic (ORT_API_CALL *GetOutputCharacteristic)(const OrtCustomOp *op, size_t index);
    OrtMemType (ORT_API_CALL *GetInputMemoryType)(const OrtCustomOp *op, size_t index);
    int (ORT_API_CALL *GetVariadicInputMinArity)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetVariadicInputHomogeneity)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetVariadicOutputMinArity)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetVariadicOutputHomogeneity)(const OrtCustomOp *op);
    OrtStatus *(ORT_API_CALL *CreateKernelV2)(
        const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel);
    OrtStatus *(ORT_API_CALL *KernelComputeV2)(void *op_kernel, OrtKernelContext *context);
    OrtStatus *(ORT_API_CALL *InferOutputShapeFn)(const OrtCustomOp *op, OrtShapeInferContext *ctx);
    int (ORT_API_CALL *GetStartVersion)(const OrtCustomOp *op);
    int (ORT_API_CALL *GetEndVersion)(const OrtCustomOp *op);
    size_t (ORT_API_CALL *GetMayInplace)(int **input_index, int **output_index);
    void (ORT_API_CALL *ReleaseMayInplace)(int *input_index, int *output_index);
    size_t (ORT_API_CALL *GetAliasMap)(int **input_index, int **output_index);
    void (ORT_API_CALL *ReleaseAliasMap)(int *input_index, int *output_index);
};

#endif /* !ORT_API_VERSION */

#ifndef ORT_API_CALL
#define ORT_API_CALL
#endif

/* Portable ORT C API version supported across ORT 1.17..1.32+ */
#ifndef LITENPU_ORT_API_VERSION
#  if defined(ORT_API_VERSION) && (ORT_API_VERSION < 17)
#    define LITENPU_ORT_API_VERSION ((uint32_t)ORT_API_VERSION)
#  else
#    define LITENPU_ORT_API_VERSION 17u
#  endif
#endif

/* Direct C Kernel API & ORT CustomOp Plugin Entrypoints --------------------------------------- */

typedef struct litenpu_ort_kernel litenpu_ort_kernel_t;

LITENPU_API int litenpu_ort_custom_op_create(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out);

LITENPU_API int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);

LITENPU_API void litenpu_ort_custom_op_destroy(litenpu_ort_kernel_t *kernel);

LITENPU_API const char *litenpu_ort_custom_op_last_error(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint32_t    litenpu_ort_custom_op_num_inputs(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint32_t    litenpu_ort_custom_op_num_outputs(const litenpu_ort_kernel_t *kernel);

LITENPU_API const OrtCustomOp *litenpu_ort_get_custom_op_descriptor(void);

LITENPU_API OrtStatus *ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions *options,
    const OrtApiBase  *api_base);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_CUSTOM_OP_H */
