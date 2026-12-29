/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime Plugin EP `OrtDataTransferImpl` implementation
 * (Stage 3B — A6.2c / L4.3c-3).
 *
 * Supported directions:
 *   - CPU -> LiteNPU (H2D) via public `litenpu_bo_write()`
 *   - LiteNPU -> CPU (D2H) via public `litenpu_bo_read()`
 *   - LiteNPU -> LiteNPU on the same `device_id` (D2D, non-zero-copy) via
 *     bounded `LITENPU_ORT_EP_D2D_CHUNK_BYTES` (64 KiB) staging using public
 *     `litenpu_bo_read()` + `litenpu_bo_write()` with exact `memmove` overlap
 *     handling when source and destination reference the same BO.
 *
 * Safety invariants:
 *   - Never dereferences any device tensor data pointer; confirms LiteNPU device
 *     provenance via `OrtEpApi::Value_GetMemoryDevice` + `MemoryDevice_GetDeviceType`
 *     + `MemoryDevice_GetVendorId`, then resolves the synthetic handle (including
 *     sub-allocated `MemoryPatternPlanner` offsets `base + byte_offset`) through
 *     `litenpu_ort_ep_bo_resolve()`, followed by `litenpu_ort_bo_token_is_valid()`
 *     and overflow-safe bounds checks against both the token and `litenpu_bo_size()`.
 *   - Rejects `CPU -> CPU`, foreign vendors, non-NPU accelerators, and cross-
 *     device-ID transfers cleanly.
 *   - Never links `libonnxruntime.so` and exports zero public DSO symbols.
 */

#include "litenpu_ort_ep_transfer.h"
#include "litenpu_ort_ep_alloc.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LITENPU_ORT_EP_TRANSFER_MAGIC  UINT64_C(0x4C4E505558464552) /* "LNPUXFER" */
#define LITENPU_ORT_EP_STACK_STAGE_MAX 4096u
#define LITENPU_ORT_EP_ERR_BUF_BYTES   384u

typedef struct litenpu_ort_ep_data_transfer {
    OrtDataTransferImpl              base; /* Must remain the first member. */
    uint64_t                         magic;
    const OrtApi                    *ort_api;
    const OrtEpApi                  *ep_api;
    uint32_t                         vendor_id;
    pthread_mutex_t                  stats_mu;
    litenpu_ort_ep_transfer_stats_t  stats;
} litenpu_ort_ep_data_transfer_t;

typedef char litenpu_ort_ep_transfer_base_at_zero_assert[
    (offsetof(litenpu_ort_ep_data_transfer_t, base) == 0u) ? 1 : -1];

/* Internal Formatting & Error Mapping Helpers -------------------------------------------------- */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static OrtStatus *make_status(
    const OrtApi *ort_api,
    OrtErrorCode  code,
    const char   *fmt,
    ...)
{
    char buf[LITENPU_ORT_EP_ERR_BUF_BYTES];
    va_list ap;

    if (ort_api == NULL || ort_api->CreateStatus == NULL) {
        return NULL;
    }
    va_start(ap, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    buf[sizeof(buf) - 1u] = '\0';
    return ort_api->CreateStatus(code, buf);
}

static OrtErrorCode litenpu_rc_to_ort_code(int rc)
{
    switch (rc) {
    case LITENPU_ERR_NULL_PTR:
    case LITENPU_ERR_ALIGNMENT:
    case LITENPU_ERR_BOUNDS:
    case LITENPU_ERR_INVALID_ARG:
        return ORT_INVALID_ARGUMENT;
    case LITENPU_ERR_UNSUPPORTED_OP:
    case LITENPU_ERR_UNSUPPORTED_DTYPE:
        return ORT_NOT_IMPLEMENTED;
    case LITENPU_ERR_CORE_RESET:
        return ORT_DEVICE_RESET;
    case LITENPU_ERR_HAL_DMA:
    case LITENPU_ERR_HAL_CFG:
    case LITENPU_ERR_HAL_TIMEOUT:
    case LITENPU_ERR_IO:
    case LITENPU_ERR_BACKEND:
        return ORT_ENGINE_ERROR;
    default:
        return ORT_EP_FAIL;
    }
}

static OrtStatus *make_bo_rw_error_status(
    const OrtApi *ort_api,
    int           rc,
    const char   *dir_label,
    const char   *op_label,
    size_t        tensor_idx,
    uint64_t      offset_bytes,
    uint64_t      size_bytes)
{
    const char *msg = litenpu_strerror(rc);
    return make_status(
        ort_api,
        litenpu_rc_to_ort_code(rc),
        "LiteNPU EP %s transfer failed at tensor[%zu] (%s offset=%" PRIu64
        " bytes=%" PRIu64 "): %s (rc=%d)",
        dir_label,
        tensor_idx,
        op_label,
        offset_bytes,
        size_bytes,
        (msg != NULL) ? msg : "unknown error",
        rc);
}

/* Memory Device Classification Helpers --------------------------------------------------------- */

static bool is_cpu_device(const OrtEpApi *ep_api, const OrtMemoryDevice *dev)
{
    if (ep_api == NULL || dev == NULL) {
        return false;
    }
    return ep_api->MemoryDevice_GetDeviceType(dev) == OrtMemoryInfoDeviceType_CPU;
}

static bool is_litenpu_device(
    const OrtEpApi        *ep_api,
    const OrtMemoryDevice *dev,
    uint32_t               vendor_id)
{
    if (ep_api == NULL || dev == NULL || vendor_id == 0u) {
        return false;
    }
    return ep_api->MemoryDevice_GetDeviceType(dev) == OrtMemoryInfoDeviceType_NPU &&
           ep_api->MemoryDevice_GetVendorId(dev) == vendor_id;
}

/* Tensor Size, Element-Type & Overflow Cross-Checks -------------------------------------------- */

static bool ort_dtype_calc_bytes(
    enum ONNXTensorElementDataType dtype,
    size_t                         elem_count,
    size_t                        *out_bytes)
{
    size_t elem_size = 0u;

    if (out_bytes == NULL) {
        return false;
    }
    *out_bytes = 0u;

    switch (dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT6E2M3:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT6E3M2:
        elem_size = 1u;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        elem_size = 2u;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
        elem_size = 4u;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64:
        elem_size = 8u;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128:
        elem_size = 16u;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1:
        *out_bytes = (elem_count / 2u) + (elem_count & 1u);
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2:
        *out_bytes = (elem_count / 4u) + (((elem_count & 3u) != 0u) ? 1u : 0u);
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
    default:
        return false;
    }

    if (elem_count > (SIZE_MAX / elem_size)) {
        return false;
    }
    *out_bytes = elem_count * elem_size;
    return true;
}

static OrtStatus *validate_tensor_pair_bytes(
    const OrtApi   *ort_api,
    const OrtValue *src_tensor,
    const OrtValue *dst_tensor,
    size_t          tensor_idx,
    size_t         *out_copy_bytes)
{
    size_t src_bytes = 0u;
    size_t dst_bytes = 0u;
    size_t src_elems = 0u;
    size_t dst_elems = 0u;
    size_t expected_bytes = 0u;
    enum ONNXTensorElementDataType src_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    enum ONNXTensorElementDataType dst_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    OrtTensorTypeAndShapeInfo *src_info = NULL;
    OrtTensorTypeAndShapeInfo *dst_info = NULL;
    OrtStatus *status = NULL;

    *out_copy_bytes = 0u;

    status = ort_api->GetTensorSizeInBytes(src_tensor, &src_bytes);
    if (status != NULL) {
        return status;
    }
    status = ort_api->GetTensorSizeInBytes(dst_tensor, &dst_bytes);
    if (status != NULL) {
        return status;
    }
    if (src_bytes != dst_bytes) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu]: byte size mismatch (src=%zu, dst=%zu)",
            tensor_idx,
            src_bytes,
            dst_bytes);
    }

    status = ort_api->GetTensorTypeAndShape(src_tensor, &src_info);
    if (status != NULL) {
        return status;
    }
    status = ort_api->GetTensorTypeAndShape(dst_tensor, &dst_info);
    if (status != NULL) {
        ort_api->ReleaseTensorTypeAndShapeInfo(src_info);
        return status;
    }

    status = ort_api->GetTensorElementType(src_info, &src_dtype);
    if (status == NULL) {
        status = ort_api->GetTensorElementType(dst_info, &dst_dtype);
    }
    if (status == NULL) {
        status = ort_api->GetTensorShapeElementCount(src_info, &src_elems);
    }
    if (status == NULL) {
        status = ort_api->GetTensorShapeElementCount(dst_info, &dst_elems);
    }

    ort_api->ReleaseTensorTypeAndShapeInfo(dst_info);
    ort_api->ReleaseTensorTypeAndShapeInfo(src_info);

    if (status != NULL) {
        return status;
    }

    if (src_dtype != dst_dtype) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu]: element dtype mismatch (src=%d, dst=%d)",
            tensor_idx,
            (int)src_dtype,
            (int)dst_dtype);
    }
    if (src_elems == SIZE_MAX || dst_elems == SIZE_MAX) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu]: negative/symbolic tensor shape is invalid",
            tensor_idx);
    }
    if (src_elems != dst_elems) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu]: element count mismatch (src=%zu, dst=%zu)",
            tensor_idx,
            src_elems,
            dst_elems);
    }
    if (!ort_dtype_calc_bytes(src_dtype, src_elems, &expected_bytes)) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu]: unsupported element dtype (%d) or byte-size overflow (elems=%zu)",
            tensor_idx,
            (int)src_dtype,
            src_elems);
    }
    if (expected_bytes != src_bytes) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu]: GetTensorSizeInBytes (%zu) disagrees with dtype/shape size (%zu)",
            tensor_idx,
            src_bytes,
            expected_bytes);
    }

    *out_copy_bytes = src_bytes;
    return NULL;
}

/* BO Token Validation (Only Called After Device Provenance Check) ------------------------------ */

static OrtStatus *validate_bo_token_range(
    const OrtApi                 *ort_api,
    const litenpu_ort_bo_token_t *tok,
    uint64_t                      copy_bytes,
    const char                   *role_label,
    size_t                        tensor_idx)
{
    uint64_t bo_bytes;

    if (!litenpu_ort_bo_token_is_valid(tok)) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (%s): invalid or corrupt LiteNPU BO token",
            tensor_idx,
            role_label);
    }

    if (tok->byte_offset > tok->size_bytes ||
        copy_bytes > (tok->size_bytes - tok->byte_offset)) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (%s): transfer range exceeds token bounds "
            "(offset=%" PRIu64 ", copy=%" PRIu64 ", token_size=%" PRIu64 ")",
            tensor_idx,
            role_label,
            tok->byte_offset,
            copy_bytes,
            tok->size_bytes);
    }

    bo_bytes = litenpu_bo_size(tok->bo);
    if (bo_bytes == 0u ||
        tok->byte_offset > bo_bytes ||
        copy_bytes > (bo_bytes - tok->byte_offset)) {
        return make_status(
            ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (%s): transfer range exceeds BO size "
            "(offset=%" PRIu64 ", copy=%" PRIu64 ", bo_size=%" PRIu64 ")",
            tensor_idx,
            role_label,
            tok->byte_offset,
            copy_bytes,
            bo_bytes);
    }

    return NULL;
}

/* Direction-Specific Transfer Implementations -------------------------------------------------- */

static OrtStatus *copy_tensor_h2d(
    litenpu_ort_ep_data_transfer_t *impl,
    const OrtValue                 *src_tensor,
    OrtValue                       *dst_tensor,
    uint64_t                        copy_bytes,
    size_t                          tensor_idx)
{
    const void *src_host = NULL;
    void *dst_raw = NULL;
    litenpu_ort_bo_token_t dst_tok;
    OrtStatus *status;
    int rc;

    status = impl->ort_api->GetTensorData(src_tensor, &src_host);
    if (status != NULL) {
        return status;
    }
    if (src_host == NULL) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP H2D tensor[%zu]: source CPU tensor data pointer is NULL",
            tensor_idx);
    }

    status = impl->ort_api->GetTensorMutableData(dst_tensor, &dst_raw);
    if (status != NULL) {
        return status;
    }

    if (!litenpu_ort_ep_bo_resolve(dst_raw, &dst_tok)) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (H2D dst): unregistered or invalid LiteNPU BO handle",
            tensor_idx);
    }
    status = validate_bo_token_range(impl->ort_api, &dst_tok, copy_bytes, "H2D dst", tensor_idx);
    if (status != NULL) {
        return status;
    }

    rc = litenpu_bo_write(
        dst_tok.device,
        dst_tok.bo,
        dst_tok.byte_offset,
        src_host,
        copy_bytes);
    if (rc != LITENPU_OK) {
        return make_bo_rw_error_status(
            impl->ort_api, rc, "H2D", "litenpu_bo_write", tensor_idx, dst_tok.byte_offset, copy_bytes);
    }

    (void)pthread_mutex_lock(&impl->stats_mu);
    impl->stats.h2d_calls += 1u;
    impl->stats.h2d_bytes += copy_bytes;
    (void)pthread_mutex_unlock(&impl->stats_mu);
    return NULL;
}

static OrtStatus *copy_tensor_d2h(
    litenpu_ort_ep_data_transfer_t *impl,
    const OrtValue                 *src_tensor,
    OrtValue                       *dst_tensor,
    uint64_t                        copy_bytes,
    size_t                          tensor_idx)
{
    const void *src_raw = NULL;
    void *dst_host = NULL;
    litenpu_ort_bo_token_t src_tok;
    OrtStatus *status;
    int rc;

    status = impl->ort_api->GetTensorData(src_tensor, &src_raw);
    if (status != NULL) {
        return status;
    }

    if (!litenpu_ort_ep_bo_resolve(src_raw, &src_tok)) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (D2H src): unregistered or invalid LiteNPU BO handle",
            tensor_idx);
    }
    status = validate_bo_token_range(impl->ort_api, &src_tok, copy_bytes, "D2H src", tensor_idx);
    if (status != NULL) {
        return status;
    }

    status = impl->ort_api->GetTensorMutableData(dst_tensor, &dst_host);
    if (status != NULL) {
        return status;
    }
    if (dst_host == NULL) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP D2H tensor[%zu]: destination CPU tensor data pointer is NULL",
            tensor_idx);
    }

    rc = litenpu_bo_read(
        src_tok.device,
        src_tok.bo,
        src_tok.byte_offset,
        dst_host,
        copy_bytes);
    if (rc != LITENPU_OK) {
        return make_bo_rw_error_status(
            impl->ort_api, rc, "D2H", "litenpu_bo_read", tensor_idx, src_tok.byte_offset, copy_bytes);
    }

    (void)pthread_mutex_lock(&impl->stats_mu);
    impl->stats.d2h_calls += 1u;
    impl->stats.d2h_bytes += copy_bytes;
    (void)pthread_mutex_unlock(&impl->stats_mu);
    return NULL;
}

/*
 * Same-device LiteNPU -> LiteNPU copy via bounded host staging (`<= 64 KiB`).
 * Explicitly non-zero-copy: uses only existing public `litenpu_bo_read` and
 * `litenpu_bo_write` without inventing a private BO-copy API. Preserves exact
 * `memmove` semantics when `src` and `dst` alias overlapping ranges of one BO.
 */
static OrtStatus *copy_tensor_d2d(
    litenpu_ort_ep_data_transfer_t *impl,
    const OrtValue                 *src_tensor,
    OrtValue                       *dst_tensor,
    uint64_t                        copy_bytes,
    size_t                          tensor_idx)
{
    const void *src_raw = NULL;
    void *dst_raw = NULL;
    litenpu_ort_bo_token_t src_tok;
    litenpu_ort_bo_token_t dst_tok;
    uint8_t stack_stage[LITENPU_ORT_EP_STACK_STAGE_MAX];
    uint8_t *heap_stage = NULL;
    uint8_t *stage_buf = stack_stage;
    size_t stage_cap = sizeof(stack_stage);
    bool copy_backward;
    OrtStatus *status;

    status = impl->ort_api->GetTensorData(src_tensor, &src_raw);
    if (status != NULL) {
        return status;
    }
    status = impl->ort_api->GetTensorMutableData(dst_tensor, &dst_raw);
    if (status != NULL) {
        return status;
    }

    if (!litenpu_ort_ep_bo_resolve(src_raw, &src_tok)) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (D2D src): unregistered or invalid LiteNPU BO handle",
            tensor_idx);
    }
    if (!litenpu_ort_ep_bo_resolve(dst_raw, &dst_tok)) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors tensor[%zu] (D2D dst): unregistered or invalid LiteNPU BO handle",
            tensor_idx);
    }

    status = validate_bo_token_range(impl->ort_api, &src_tok, copy_bytes, "D2D src", tensor_idx);
    if (status != NULL) {
        return status;
    }
    status = validate_bo_token_range(impl->ort_api, &dst_tok, copy_bytes, "D2D dst", tensor_idx);
    if (status != NULL) {
        return status;
    }

    if (src_tok.device != dst_tok.device) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP D2D tensor[%zu]: source and destination BO tokens belong to different device handles",
            tensor_idx);
    }

    if (src_tok.bo == dst_tok.bo && src_tok.byte_offset == dst_tok.byte_offset) {
        return NULL; /* Identity copy no-op. */
    }

    if (copy_bytes > (uint64_t)sizeof(stack_stage)) {
        size_t want_cap = (copy_bytes < (uint64_t)LITENPU_ORT_EP_D2D_CHUNK_BYTES)
                              ? (size_t)copy_bytes
                              : (size_t)LITENPU_ORT_EP_D2D_CHUNK_BYTES;
        heap_stage = (uint8_t *)malloc(want_cap);
        if (heap_stage != NULL) {
            stage_buf = heap_stage;
            stage_cap = want_cap;
        }
        /* If malloc fails under memory pressure, gracefully stay bounded on stack_stage. */
    }

    copy_backward = (src_tok.bo == dst_tok.bo) &&
                    (dst_tok.byte_offset > src_tok.byte_offset) &&
                    ((dst_tok.byte_offset - src_tok.byte_offset) < copy_bytes);

    if (copy_backward) {
        uint64_t remaining = copy_bytes;
        while (remaining > 0u) {
            uint64_t chunk = (remaining > (uint64_t)stage_cap) ? (uint64_t)stage_cap : remaining;
            uint64_t rel_off = remaining - chunk;
            uint64_t src_off = src_tok.byte_offset + rel_off;
            uint64_t dst_off = dst_tok.byte_offset + rel_off;
            int rc;

            rc = litenpu_bo_read(src_tok.device, src_tok.bo, src_off, stage_buf, chunk);
            if (rc != LITENPU_OK) {
                free(heap_stage);
                return make_bo_rw_error_status(
                    impl->ort_api, rc, "D2D", "litenpu_bo_read", tensor_idx, src_off, chunk);
            }
            rc = litenpu_bo_write(dst_tok.device, dst_tok.bo, dst_off, stage_buf, chunk);
            if (rc != LITENPU_OK) {
                free(heap_stage);
                return make_bo_rw_error_status(
                    impl->ort_api, rc, "D2D", "litenpu_bo_write", tensor_idx, dst_off, chunk);
            }
            remaining = rel_off;
        }
    } else {
        uint64_t copied = 0u;
        while (copied < copy_bytes) {
            uint64_t rem = copy_bytes - copied;
            uint64_t chunk = (rem > (uint64_t)stage_cap) ? (uint64_t)stage_cap : rem;
            uint64_t src_off = src_tok.byte_offset + copied;
            uint64_t dst_off = dst_tok.byte_offset + copied;
            int rc;

            rc = litenpu_bo_read(src_tok.device, src_tok.bo, src_off, stage_buf, chunk);
            if (rc != LITENPU_OK) {
                free(heap_stage);
                return make_bo_rw_error_status(
                    impl->ort_api, rc, "D2D", "litenpu_bo_read", tensor_idx, src_off, chunk);
            }
            rc = litenpu_bo_write(dst_tok.device, dst_tok.bo, dst_off, stage_buf, chunk);
            if (rc != LITENPU_OK) {
                free(heap_stage);
                return make_bo_rw_error_status(
                    impl->ort_api, rc, "D2D", "litenpu_bo_write", tensor_idx, dst_off, chunk);
            }
            copied += chunk;
        }
    }

    free(heap_stage);

    (void)pthread_mutex_lock(&impl->stats_mu);
    impl->stats.d2d_calls += 1u;
    impl->stats.d2d_bytes += copy_bytes;
    (void)pthread_mutex_unlock(&impl->stats_mu);
    return NULL;
}

/* OrtDataTransferImpl Vtable Callbacks --------------------------------------------------------- */

static void ORT_API_CALL litenpu_ort_ep_transfer_release(OrtDataTransferImpl *this_ptr)
{
    litenpu_ort_ep_data_transfer_t *impl;

    if (this_ptr == NULL) {
        return;
    }
    impl = (litenpu_ort_ep_data_transfer_t *)this_ptr;
    if (impl->magic != LITENPU_ORT_EP_TRANSFER_MAGIC) {
        return;
    }
    impl->magic = 0u;
    (void)pthread_mutex_destroy(&impl->stats_mu);
    free(impl);
}

static bool ORT_API_CALL litenpu_ort_ep_transfer_can_copy(
    const OrtDataTransferImpl *this_ptr,
    const OrtMemoryDevice     *src_memory_device,
    const OrtMemoryDevice     *dst_memory_device)
{
    const litenpu_ort_ep_data_transfer_t *impl;
    bool src_cpu;
    bool dst_cpu;
    bool src_npu;
    bool dst_npu;

    if (this_ptr == NULL || src_memory_device == NULL || dst_memory_device == NULL) {
        return false;
    }
    impl = (const litenpu_ort_ep_data_transfer_t *)this_ptr;
    if (impl->magic != LITENPU_ORT_EP_TRANSFER_MAGIC || impl->ep_api == NULL) {
        return false;
    }

    src_cpu = is_cpu_device(impl->ep_api, src_memory_device);
    dst_cpu = is_cpu_device(impl->ep_api, dst_memory_device);
    src_npu = is_litenpu_device(impl->ep_api, src_memory_device, impl->vendor_id);
    dst_npu = is_litenpu_device(impl->ep_api, dst_memory_device, impl->vendor_id);

    if (src_cpu && dst_npu) {
        return true; /* H2D */
    }
    if (src_npu && dst_cpu) {
        return true; /* D2H */
    }
    if (src_npu && dst_npu) {
        return impl->ep_api->MemoryDevice_GetDeviceId(src_memory_device) ==
               impl->ep_api->MemoryDevice_GetDeviceId(dst_memory_device);
    }
    return false;
}

static OrtStatus *ORT_API_CALL litenpu_ort_ep_transfer_copy_tensors(
    OrtDataTransferImpl *this_ptr,
    const OrtValue     **src_tensors,
    OrtValue           **dst_tensors,
    OrtSyncStream      **streams,
    size_t               num_tensors)
{
    litenpu_ort_ep_data_transfer_t *impl;
    size_t i;

    /* Synchronous public BO read/write is stream-safe regardless of streams[]. */
    (void)streams;

    if (this_ptr == NULL) {
        return NULL;
    }
    impl = (litenpu_ort_ep_data_transfer_t *)this_ptr;
    if (impl->magic != LITENPU_ORT_EP_TRANSFER_MAGIC ||
        impl->ort_api == NULL ||
        impl->ep_api == NULL) {
        return NULL;
    }

    if (num_tensors == 0u) {
        return NULL;
    }
    if (src_tensors == NULL || dst_tensors == NULL) {
        return make_status(
            impl->ort_api,
            ORT_INVALID_ARGUMENT,
            "LiteNPU EP CopyTensors: src_tensors or dst_tensors is NULL (num_tensors=%zu)",
            num_tensors);
    }

    for (i = 0u; i < num_tensors; ++i) {
        const OrtValue *src_val = src_tensors[i];
        OrtValue *dst_val = dst_tensors[i];
        const OrtMemoryDevice *src_dev;
        const OrtMemoryDevice *dst_dev;
        bool src_npu;
        bool dst_npu;
        size_t copy_bytes = 0u;
        OrtStatus *status;

        if (src_val == NULL || dst_val == NULL) {
            return make_status(
                impl->ort_api,
                ORT_INVALID_ARGUMENT,
                "LiteNPU EP CopyTensors: NULL tensor entry at index %zu",
                i);
        }

        src_dev = impl->ep_api->Value_GetMemoryDevice(src_val);
        dst_dev = impl->ep_api->Value_GetMemoryDevice(dst_val);
        if (src_dev == NULL || dst_dev == NULL) {
            return make_status(
                impl->ort_api,
                ORT_INVALID_ARGUMENT,
                "LiteNPU EP CopyTensors tensor[%zu]: missing OrtMemoryDevice (non-tensor OrtValue)",
                i);
        }

        if (!litenpu_ort_ep_transfer_can_copy(this_ptr, src_dev, dst_dev)) {
            return make_status(
                impl->ort_api,
                ORT_INVALID_ARGUMENT,
                "LiteNPU EP CopyTensors tensor[%zu]: unsupported device pair "
                "(src type=%d vendor=0x%" PRIx32 " dev=%" PRIu32
                ", dst type=%d vendor=0x%" PRIx32 " dev=%" PRIu32 ")",
                i,
                (int)impl->ep_api->MemoryDevice_GetDeviceType(src_dev),
                impl->ep_api->MemoryDevice_GetVendorId(src_dev),
                impl->ep_api->MemoryDevice_GetDeviceId(src_dev),
                (int)impl->ep_api->MemoryDevice_GetDeviceType(dst_dev),
                impl->ep_api->MemoryDevice_GetVendorId(dst_dev),
                impl->ep_api->MemoryDevice_GetDeviceId(dst_dev));
        }

        status = validate_tensor_pair_bytes(impl->ort_api, src_val, dst_val, i, &copy_bytes);
        if (status != NULL) {
            return status;
        }
        if (copy_bytes == 0u) {
            continue; /* Zero-byte tensor no-op. */
        }

        src_npu = is_litenpu_device(impl->ep_api, src_dev, impl->vendor_id);
        dst_npu = is_litenpu_device(impl->ep_api, dst_dev, impl->vendor_id);

        if (!src_npu && dst_npu) {
            status = copy_tensor_h2d(impl, src_val, dst_val, (uint64_t)copy_bytes, i);
        } else if (src_npu && !dst_npu) {
            status = copy_tensor_d2h(impl, src_val, dst_val, (uint64_t)copy_bytes, i);
        } else {
            status = copy_tensor_d2d(impl, src_val, dst_val, (uint64_t)copy_bytes, i);
        }
        if (status != NULL) {
            return status;
        }
    }

    return NULL;
}

/* Public-Within-Plugin Factory & Telemetry Helpers --------------------------------------------- */

LITENPU_ORT_CORE_INTERNAL OrtStatus *litenpu_ort_ep_data_transfer_create(
    const OrtApi         *ort_api,
    const OrtEpApi       *ep_api,
    uint32_t              vendor_id,
    OrtDataTransferImpl **out_transfer)
{
    litenpu_ort_ep_data_transfer_t *impl;

    if (out_transfer != NULL) {
        *out_transfer = NULL;
    }
    if (ort_api == NULL || ort_api->CreateStatus == NULL) {
        return NULL;
    }
    if (out_transfer == NULL) {
        return make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPU EP data transfer create: out_transfer is NULL");
    }
    if (ep_api == NULL) {
        return make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPU EP data transfer create: ep_api is NULL");
    }
    if (ort_api->GetTensorData == NULL ||
        ort_api->GetTensorMutableData == NULL ||
        ort_api->GetTensorSizeInBytes == NULL ||
        ort_api->GetTensorTypeAndShape == NULL ||
        ort_api->GetTensorElementType == NULL ||
        ort_api->GetTensorShapeElementCount == NULL ||
        ort_api->ReleaseTensorTypeAndShapeInfo == NULL) {
        return make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPU EP data transfer create: required OrtApi tensor function pointer is NULL");
    }
    if (ep_api->Value_GetMemoryDevice == NULL ||
        ep_api->MemoryDevice_GetDeviceType == NULL ||
        ep_api->MemoryDevice_GetVendorId == NULL ||
        ep_api->MemoryDevice_GetDeviceId == NULL) {
        return make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPU EP data transfer create: required OrtEpApi MemoryDevice function pointer is NULL");
    }

    impl = (litenpu_ort_ep_data_transfer_t *)calloc(1u, sizeof(*impl));
    if (impl == NULL) {
        return make_status(
            ort_api, ORT_EP_FAIL,
            "LiteNPU EP data transfer create: out of host memory");
    }

    if (pthread_mutex_init(&impl->stats_mu, NULL) != 0) {
        free(impl);
        return make_status(
            ort_api, ORT_EP_FAIL,
            "LiteNPU EP data transfer create: pthread_mutex_init failed");
    }

    impl->base.ort_version_supported = ORT_API_VERSION;
    impl->base.Release               = litenpu_ort_ep_transfer_release;
    impl->base.CanCopy               = litenpu_ort_ep_transfer_can_copy;
    impl->base.CopyTensors           = litenpu_ort_ep_transfer_copy_tensors;
    impl->magic                      = LITENPU_ORT_EP_TRANSFER_MAGIC;
    impl->ort_api                    = ort_api;
    impl->ep_api                     = ep_api;
    impl->vendor_id                  = (vendor_id != 0u) ? vendor_id : LITENPU_ORT_EP_VENDOR_ID;

    *out_transfer = &impl->base;
    return NULL;
}

LITENPU_ORT_CORE_INTERNAL void litenpu_ort_ep_data_transfer_get_stats(
    const OrtDataTransferImpl       *transfer,
    litenpu_ort_ep_transfer_stats_t *out_stats)
{
    litenpu_ort_ep_data_transfer_t *impl;

    if (out_stats == NULL) {
        return;
    }
    memset(out_stats, 0, sizeof(*out_stats));
    if (transfer == NULL) {
        return;
    }

    impl = (litenpu_ort_ep_data_transfer_t *)(uintptr_t)transfer;
    if (impl->magic != LITENPU_ORT_EP_TRANSFER_MAGIC) {
        return;
    }

    (void)pthread_mutex_lock(&impl->stats_mu);
    *out_stats = impl->stats;
    (void)pthread_mutex_unlock(&impl->stats_mu);
}

LITENPU_ORT_CORE_INTERNAL void litenpu_ort_ep_data_transfer_reset_stats(
    OrtDataTransferImpl *transfer)
{
    litenpu_ort_ep_data_transfer_t *impl;

    if (transfer == NULL) {
        return;
    }
    impl = (litenpu_ort_ep_data_transfer_t *)transfer;
    if (impl->magic != LITENPU_ORT_EP_TRANSFER_MAGIC) {
        return;
    }

    (void)pthread_mutex_lock(&impl->stats_mu);
    memset(&impl->stats, 0, sizeof(impl->stats));
    (void)pthread_mutex_unlock(&impl->stats_mu);
}
