/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Zero-ORT-source-rebuild ONNX Runtime CustomOp plugin & C API for
 * `com.litenpu::LiteNPUSubgraph` built only on the public `litenpu.h` runtime API.
 *
 * Threading/ownership contract:
 *   - Each kernel owns one immutable shared `litenpu_model_t` and a pool of
 *     `litenpu_context_t` request contexts. The concurrency unit is the context:
 *     concurrent `KernelComputeV2`/direct-C calls are dispatched to distinct
 *     pooled contexts (one per active infer request/thread), while sequential
 *     calls reuse a context. A context is never submitted concurrently; its
 *     `LITENPU_ERR_BUSY` ordering rule is preserved by exclusive checkout.
 *   - Per-request tensor views use stack storage for normal IO arities and live
 *     in the owning request context slot for large arities, so there is no
 *     per-execute `O(items)` heap allocation. Contexts/views are created during
 *     kernel setup/lazy pool growth and destroyed deterministically with the
 *     kernel (already-admitted in-flight computes and pending trims are drained
 *     first). Callers must quiesce new compute submissions before destroy; do not
 *     race new `KernelComputeV2`/direct-C calls against `litenpu_ort_custom_op_destroy`.
 *   - Direct C `litenpu_tensor_view_t` arguments (single and batch) pass through
 *     unchanged to the runtime: BO-backed views (`bo`/`bo_offset`), `RAW`
 *     quantized views, `INT32`/mixed-dtype tensors, scales/zero-points and
 *     strides are interpreted by the runtime's canonical session/context IO
 *     boundary rather than re-laid out by the adapter.
 *   - `fallback_policy` is passed unchanged to model/context creation. `disabled`
 *     rejects packages requiring genuine CPU operator fallback layers with a
 *     deterministic error; `auto_cpu`/`force_cpu` enable the runtime's explicit
 *     fallback policy. The adapter never silently re-runs a failed subgraph on
 *     CPU.
 */

#ifndef LITENPU_ADAPTERS_ORT_CUSTOM_OP_H
#define LITENPU_ADAPTERS_ORT_CUSTOM_OP_H

#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"

#if !defined(LITENPU_ORT_FORCE_FALLBACK_ABI)
#  if !defined(ORT_API_VERSION) && defined(__has_include)
#    if __has_include(<onnxruntime_c_api.h>)
#      include <onnxruntime_c_api.h>
#    elif __has_include(<onnxruntime/onnxruntime_c_api.h>)
#      include <onnxruntime/onnxruntime_c_api.h>
#    endif
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LITENPU_ORT_OP_DOMAIN "com.litenpu"
#define LITENPU_ORT_OP_NAME   "LiteNPUSubgraph"

/* Canonical `LiteNPUSubgraph` parallel/sharded wire-protocol limits & enum codes. */
#define LITENPU_ORT_MAX_SHARDS         8u
#define LITENPU_ORT_MAX_BATCH_ITEMS    16u
#define LITENPU_ORT_OUT_MAP_WHOLE      0
#define LITENPU_ORT_OUT_MAP_SLICE_AXIS 1
#define LITENPU_ORT_OUT_MAP_TUPLE_LEN  5u

/* Canonical `LiteNPUSubgraph` multi-M tier limits (G-04 contract). */
#define LITENPU_ORT_DEFAULT_MAX_M_TIERS 4u /* Default cap including M=1 base */
#define LITENPU_ORT_HARD_MAX_M_TIERS    8u /* Hard cap including M=1 base */
#define LITENPU_ORT_MAX_PREFILL_TIERS   (LITENPU_ORT_HARD_MAX_M_TIERS - 1u)

/* Bound on idle pooled request contexts retained per kernel (excess slots are trimmed on return). */
#ifndef LITENPU_ORT_MAX_IDLE_SLOTS
#define LITENPU_ORT_MAX_IDLE_SLOTS 4u
#endif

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

/*
 * Fallback `struct OrtApi` matching ONNX Runtime C API v17+ ABI slot offsets
 * (0..236) when `<onnxruntime_c_api.h>` is absent at compile time.
 */
#define LITENPU_ORT_PAD(n) void (ORT_API_CALL *_ort_reserved_##n)(void)

struct OrtApi {
    /* Slot 0..2: Status accessors */
    OrtStatus   *(ORT_API_CALL *CreateStatus)(OrtErrorCode code, const char *msg);
    OrtErrorCode (ORT_API_CALL *GetErrorCode)(const OrtStatus *status);
    const char  *(ORT_API_CALL *GetErrorMessage)(const OrtStatus *status);
    /* Slots 3..25 */
    LITENPU_ORT_PAD(003); LITENPU_ORT_PAD(004); LITENPU_ORT_PAD(005); LITENPU_ORT_PAD(006);
    LITENPU_ORT_PAD(007); LITENPU_ORT_PAD(008); LITENPU_ORT_PAD(009); LITENPU_ORT_PAD(010);
    LITENPU_ORT_PAD(011); LITENPU_ORT_PAD(012); LITENPU_ORT_PAD(013); LITENPU_ORT_PAD(014);
    LITENPU_ORT_PAD(015); LITENPU_ORT_PAD(016); LITENPU_ORT_PAD(017); LITENPU_ORT_PAD(018);
    LITENPU_ORT_PAD(019); LITENPU_ORT_PAD(020); LITENPU_ORT_PAD(021); LITENPU_ORT_PAD(022);
    LITENPU_ORT_PAD(023); LITENPU_ORT_PAD(024); LITENPU_ORT_PAD(025);
    /* Slots 26..28: CustomOpDomain registration */
    OrtStatus   *(ORT_API_CALL *CreateCustomOpDomain)(const char *domain, OrtCustomOpDomain **out);
    OrtStatus   *(ORT_API_CALL *CustomOpDomain_Add)(OrtCustomOpDomain *domain, const OrtCustomOp *op);
    OrtStatus   *(ORT_API_CALL *AddCustomOpDomain)(OrtSessionOptions *options, OrtCustomOpDomain *domain);
    /* Slots 29..50 */
    LITENPU_ORT_PAD(029); LITENPU_ORT_PAD(030); LITENPU_ORT_PAD(031); LITENPU_ORT_PAD(032);
    LITENPU_ORT_PAD(033); LITENPU_ORT_PAD(034); LITENPU_ORT_PAD(035); LITENPU_ORT_PAD(036);
    LITENPU_ORT_PAD(037); LITENPU_ORT_PAD(038); LITENPU_ORT_PAD(039); LITENPU_ORT_PAD(040);
    LITENPU_ORT_PAD(041); LITENPU_ORT_PAD(042); LITENPU_ORT_PAD(043); LITENPU_ORT_PAD(044);
    LITENPU_ORT_PAD(045); LITENPU_ORT_PAD(046); LITENPU_ORT_PAD(047); LITENPU_ORT_PAD(048);
    LITENPU_ORT_PAD(049); LITENPU_ORT_PAD(050);
    /* Slot 51 */
    OrtStatus   *(ORT_API_CALL *GetTensorMutableData)(OrtValue *value, void **out);
    /* Slots 52..59 */
    LITENPU_ORT_PAD(052); LITENPU_ORT_PAD(053); LITENPU_ORT_PAD(054); LITENPU_ORT_PAD(055);
    LITENPU_ORT_PAD(056); LITENPU_ORT_PAD(057); LITENPU_ORT_PAD(058); LITENPU_ORT_PAD(059);
    /* Slots 60..65: TensorTypeAndShapeInfo queries */
    OrtStatus   *(ORT_API_CALL *GetTensorElementType)(
        const OrtTensorTypeAndShapeInfo *info, ONNXTensorElementDataType *out);
    OrtStatus   *(ORT_API_CALL *GetDimensionsCount)(const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus   *(ORT_API_CALL *GetDimensions)(
        const OrtTensorTypeAndShapeInfo *info, int64_t *dim_values, size_t dim_values_length);
    LITENPU_ORT_PAD(063);
    OrtStatus   *(ORT_API_CALL *GetTensorShapeElementCount)(
        const OrtTensorTypeAndShapeInfo *info, size_t *out);
    OrtStatus   *(ORT_API_CALL *GetTensorTypeAndShape)(const OrtValue *value, OrtTensorTypeAndShapeInfo **out);
    /* Slots 66..77 */
    LITENPU_ORT_PAD(066); LITENPU_ORT_PAD(067); LITENPU_ORT_PAD(068); LITENPU_ORT_PAD(069);
    LITENPU_ORT_PAD(070); LITENPU_ORT_PAD(071); LITENPU_ORT_PAD(072); LITENPU_ORT_PAD(073);
    LITENPU_ORT_PAD(074); LITENPU_ORT_PAD(075); LITENPU_ORT_PAD(076); LITENPU_ORT_PAD(077);
    /* Slot 78 */
    OrtStatus   *(ORT_API_CALL *GetAllocatorWithDefaultOptions)(OrtAllocator **out);
    /* Slots 79..84 */
    LITENPU_ORT_PAD(079); LITENPU_ORT_PAD(080); LITENPU_ORT_PAD(081); LITENPU_ORT_PAD(082);
    LITENPU_ORT_PAD(083); LITENPU_ORT_PAD(084);
    /* Slot 85: KernelInfo float attr */
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_float)(
        const OrtKernelInfo *info, const char *name, float *out);
    /* Slot 86: KernelInfo int64 attr */
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_int64)(
        const OrtKernelInfo *info, const char *name, int64_t *out);
    /* Slots 87..91: KernelInfo string attr & KernelContext I/O */
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_string)(
        const OrtKernelInfo *info, const char *name, char *out, size_t *size);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetInputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetOutputCount)(const OrtKernelContext *context, size_t *out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetInput)(
        const OrtKernelContext *context, size_t index, const OrtValue **out);
    OrtStatus   *(ORT_API_CALL *KernelContext_GetOutput)(
        OrtKernelContext *context, size_t index, const int64_t *dim_values, size_t dim_count, OrtValue **out);
    /* Slot 92 */
    LITENPU_ORT_PAD(092);
    /* Slot 93 */
    void         (ORT_API_CALL *ReleaseStatus)(OrtStatus *status);
    /* Slots 94..95 */
    LITENPU_ORT_PAD(094); LITENPU_ORT_PAD(095);
    /* Slot 96 */
    void         (ORT_API_CALL *ReleaseValue)(OrtValue *value);
    /* Slots 97..98 */
    LITENPU_ORT_PAD(097); LITENPU_ORT_PAD(098);
    /* Slot 99 */
    void         (ORT_API_CALL *ReleaseTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo *info);
    /* Slot 100 */
    LITENPU_ORT_PAD(100);
    /* Slot 101 */
    void         (ORT_API_CALL *ReleaseCustomOpDomain)(OrtCustomOpDomain *domain);
    /* Slots 102..235 */
    LITENPU_ORT_PAD(102); LITENPU_ORT_PAD(103); LITENPU_ORT_PAD(104); LITENPU_ORT_PAD(105);
    LITENPU_ORT_PAD(106); LITENPU_ORT_PAD(107); LITENPU_ORT_PAD(108); LITENPU_ORT_PAD(109);
    LITENPU_ORT_PAD(110); LITENPU_ORT_PAD(111); LITENPU_ORT_PAD(112); LITENPU_ORT_PAD(113);
    LITENPU_ORT_PAD(114); LITENPU_ORT_PAD(115); LITENPU_ORT_PAD(116); LITENPU_ORT_PAD(117);
    LITENPU_ORT_PAD(118); LITENPU_ORT_PAD(119); LITENPU_ORT_PAD(120); LITENPU_ORT_PAD(121);
    LITENPU_ORT_PAD(122); LITENPU_ORT_PAD(123); LITENPU_ORT_PAD(124); LITENPU_ORT_PAD(125);
    LITENPU_ORT_PAD(126); LITENPU_ORT_PAD(127); LITENPU_ORT_PAD(128); LITENPU_ORT_PAD(129);
    LITENPU_ORT_PAD(130); LITENPU_ORT_PAD(131); LITENPU_ORT_PAD(132); LITENPU_ORT_PAD(133);
    LITENPU_ORT_PAD(134); LITENPU_ORT_PAD(135); LITENPU_ORT_PAD(136); LITENPU_ORT_PAD(137);
    LITENPU_ORT_PAD(138); LITENPU_ORT_PAD(139); LITENPU_ORT_PAD(140); LITENPU_ORT_PAD(141);
    LITENPU_ORT_PAD(142); LITENPU_ORT_PAD(143); LITENPU_ORT_PAD(144); LITENPU_ORT_PAD(145);
    LITENPU_ORT_PAD(146); LITENPU_ORT_PAD(147); LITENPU_ORT_PAD(148); LITENPU_ORT_PAD(149);
    LITENPU_ORT_PAD(150); LITENPU_ORT_PAD(151); LITENPU_ORT_PAD(152); LITENPU_ORT_PAD(153);
    LITENPU_ORT_PAD(154); LITENPU_ORT_PAD(155); LITENPU_ORT_PAD(156); LITENPU_ORT_PAD(157);
    LITENPU_ORT_PAD(158); LITENPU_ORT_PAD(159); LITENPU_ORT_PAD(160); LITENPU_ORT_PAD(161);
    /* Slot 162: KernelInfo float array attr */
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttributeArray_float)(
        const OrtKernelInfo *info, const char *name, float *out, size_t *size);
    /* Slot 163: KernelInfo int64 array attr */
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttributeArray_int64)(
        const OrtKernelInfo *info, const char *name, int64_t *out, size_t *size);
    LITENPU_ORT_PAD(164); LITENPU_ORT_PAD(165);
    LITENPU_ORT_PAD(166); LITENPU_ORT_PAD(167); LITENPU_ORT_PAD(168); LITENPU_ORT_PAD(169);
    LITENPU_ORT_PAD(170); LITENPU_ORT_PAD(171); LITENPU_ORT_PAD(172); LITENPU_ORT_PAD(173);
    LITENPU_ORT_PAD(174); LITENPU_ORT_PAD(175); LITENPU_ORT_PAD(176); LITENPU_ORT_PAD(177);
    LITENPU_ORT_PAD(178); LITENPU_ORT_PAD(179); LITENPU_ORT_PAD(180); LITENPU_ORT_PAD(181);
    LITENPU_ORT_PAD(182); LITENPU_ORT_PAD(183); LITENPU_ORT_PAD(184); LITENPU_ORT_PAD(185);
    LITENPU_ORT_PAD(186); LITENPU_ORT_PAD(187); LITENPU_ORT_PAD(188); LITENPU_ORT_PAD(189);
    LITENPU_ORT_PAD(190); LITENPU_ORT_PAD(191); LITENPU_ORT_PAD(192); LITENPU_ORT_PAD(193);
    LITENPU_ORT_PAD(194); LITENPU_ORT_PAD(195); LITENPU_ORT_PAD(196); LITENPU_ORT_PAD(197);
    LITENPU_ORT_PAD(198); LITENPU_ORT_PAD(199); LITENPU_ORT_PAD(200); LITENPU_ORT_PAD(201);
    LITENPU_ORT_PAD(202); LITENPU_ORT_PAD(203); LITENPU_ORT_PAD(204); LITENPU_ORT_PAD(205);
    LITENPU_ORT_PAD(206); LITENPU_ORT_PAD(207); LITENPU_ORT_PAD(208); LITENPU_ORT_PAD(209);
    LITENPU_ORT_PAD(210); LITENPU_ORT_PAD(211); LITENPU_ORT_PAD(212); LITENPU_ORT_PAD(213);
    LITENPU_ORT_PAD(214); LITENPU_ORT_PAD(215); LITENPU_ORT_PAD(216); LITENPU_ORT_PAD(217);
    LITENPU_ORT_PAD(218); LITENPU_ORT_PAD(219); LITENPU_ORT_PAD(220); LITENPU_ORT_PAD(221);
    LITENPU_ORT_PAD(222); LITENPU_ORT_PAD(223); LITENPU_ORT_PAD(224); LITENPU_ORT_PAD(225);
    LITENPU_ORT_PAD(226); LITENPU_ORT_PAD(227); LITENPU_ORT_PAD(228); LITENPU_ORT_PAD(229);
    LITENPU_ORT_PAD(230); LITENPU_ORT_PAD(231); LITENPU_ORT_PAD(232); LITENPU_ORT_PAD(233);
    LITENPU_ORT_PAD(234); LITENPU_ORT_PAD(235);
    /* Slot 236 */
    OrtStatus   *(ORT_API_CALL *KernelInfoGetAttribute_tensor)(
        const OrtKernelInfo *info, const char *name, OrtAllocator *allocator, OrtValue **out);
};

#undef LITENPU_ORT_PAD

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

/*
 * File-backed (`mmap`, `copy_pkg_blob = false`) direct C kernel creation with
 * optional shared-weights donor (`litenpu_model_load_buffer_shared`). When
 * `donor_kernel` is non-NULL, the borrower retains a reference on the donor's
 * refcounted read-only file mapping so donor and borrower may be destroyed in
 * arbitrary order without UAF or leaks.
 */
LITENPU_API int litenpu_ort_custom_op_create_from_file_shared(
    const char                 *device_uri,
    const char                 *pkg_path,
    litenpu_fallback_policy_t   fallback_policy,
    const litenpu_ort_kernel_t *donor_kernel,
    litenpu_ort_kernel_t      **kernel_out);

/*
 * File-backed (`mmap`, `copy_pkg_blob = false`) multi-M tier kernel creation
 * with lazy on-demand tier loading and shared-weights BO borrowing from the
 * base M=1 decode package. `prefill_tier_rows` must be strictly ascending
 * integers >= 2 (`num_prefill_tiers <= LITENPU_ORT_MAX_PREFILL_TIERS`); each
 * `prefill_tier_paths[t]` must be a valid relative path resolved under
 * `pkg_dir` (or `LITENPU_ORT_PKG_DIR` when `pkg_dir` is NULL/empty).
 */
LITENPU_API int litenpu_ort_custom_op_create_mtier_files(
    const char                *device_uri,
    const char                *pkg_dir,
    const char                *base_pkg_path,
    const int64_t             *prefill_tier_rows,
    const char *const         *prefill_tier_paths,
    uint32_t                   num_prefill_tiers,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out);

LITENPU_API int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);

/*
 * Batch compute through one checked-out request context (`litenpu_context_run_batch`).
 * `items` follow the public `litenpu_batch_item_t`/`litenpu_tensor_view_t` contract
 * (host or BO-backed views, RAW quantized/INT32 passthrough, runtime batch flags).
 * The context is returned to the kernel pool after the call; no per-item heap
 * allocation is performed by the adapter.
 */
LITENPU_API int litenpu_ort_custom_op_compute_batch(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_batch_item_t  *items,
    uint32_t                     num_items,
    uint32_t                     flags,
    litenpu_run_stats_t         *stats_out);

LITENPU_API void litenpu_ort_custom_op_destroy(litenpu_ort_kernel_t *kernel);

/* Returns a per-thread snapshot copied under the kernel lock; the pointer stays valid
 * until the next call on the same thread (preserves the const char * API). */
LITENPU_API const char *litenpu_ort_custom_op_last_error(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint32_t    litenpu_ort_custom_op_num_inputs(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint32_t    litenpu_ort_custom_op_num_outputs(const litenpu_ort_kernel_t *kernel);
/* Diagnostic accessor: current retained idle slot count (always <= LITENPU_ORT_MAX_IDLE_SLOTS). */
LITENPU_API uint32_t    litenpu_ort_custom_op_idle_slots(const litenpu_ort_kernel_t *kernel);
/* Diagnostic accessors for multi-M tier lazy loading and model BO accounting. */
LITENPU_API uint32_t    litenpu_ort_custom_op_num_prefill_tiers(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint32_t    litenpu_ort_custom_op_loaded_tiers_mask(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint32_t    litenpu_ort_custom_op_tier_rows(
    const litenpu_ort_kernel_t *kernel,
    uint32_t                    tier_idx);
LITENPU_API uint64_t    litenpu_ort_custom_op_model_bo_bytes(const litenpu_ort_kernel_t *kernel);
LITENPU_API uint64_t    litenpu_ort_custom_op_tier_model_bo_bytes(
    const litenpu_ort_kernel_t *kernel,
    uint32_t                    tier_idx);
LITENPU_API int         litenpu_ort_custom_op_get_device_info(
    const litenpu_ort_kernel_t *kernel,
    litenpu_device_info_t      *info_out);

LITENPU_API const OrtCustomOp *litenpu_ort_get_custom_op_descriptor(void);

LITENPU_API OrtStatus *ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions *options,
    const OrtApiBase  *api_base);

/*
 * Explicitly release the `OrtCustomOpDomain` objects cached by `RegisterCustomOps()`.
 *
 * The plugin's unload / process-exit destructor deliberately does NOT call back into ONNX Runtime
 * (the host may already have unloaded `libonnxruntime`), so the cached domains are leaked unless the host
 * calls this function. Call it only while ONNX Runtime is still loaded and after every `OrtSession` /
 * `OrtSessionOptions` that registered the plugin has been released. A later `RegisterCustomOps()` simply
 * creates a fresh domain. Safe to call multiple times and when nothing was registered.
 */
LITENPU_API void litenpu_ort_custom_op_release_domains(void);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_CUSTOM_OP_H */
