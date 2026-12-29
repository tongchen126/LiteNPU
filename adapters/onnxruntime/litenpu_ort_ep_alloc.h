/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime Plugin EP device BO allocator interface (Stage 3B — A6.2b / L4.3c-2).
 *
 * Boundary contract:
 *   - Includes ONLY public `litenpu.h`, adapter-local `litenpu_ort_shared_core.h`,
 *     standard C99 headers, and `<onnxruntime_c_api.h>` (which pulls in
 *     `onnxruntime_ep_c_api.h` after defining SAL macros).
 *   - ZERO `driver/include/internal/` headers and ZERO cross-dependency with
 *     `litenpu_ort_ep_transfer.h`.
 *   - Every non-zero allocation allocates a real `LITENPU_BO_FLAG_DEVICE_ONLY` BO
 *     via `litenpu_bo_alloc_ex()`, registers its synthetic 64-byte-aligned
 *     non-dereferenceable handle range `[handle_base, handle_base + logical_size)`
 *     in a process-global mutex-protected slab registry (with a 64-byte guard gap
 *     between allocations), and returns `(void *)handle_base` so ORT's
 *     `MemoryPatternPlanner` sub-allocations `(uint8_t *)base + byte_offset`
 *     resolve cleanly without ever dereferencing device handles or substituting
 *     host `malloc()`.
 *   - All helpers carry hidden visibility (`LITENPU_ORT_CORE_INTERNAL`) so
 *     `liblitenpu_ort_ep.so` exports ONLY canonical ORT entrypoints.
 */

#ifndef LITENPU_ADAPTERS_ORT_EP_ALLOC_H
#define LITENPU_ADAPTERS_ORT_EP_ALLOC_H

#include <stddef.h>
#include <stdint.h>

#include <onnxruntime_c_api.h>

#include "litenpu.h"
#include "litenpu_ort_shared_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_ORT_EP_VENDOR_ID
#define LITENPU_ORT_EP_VENDOR_ID 0x4C4E5055u
#endif

#ifndef LITENPU_ORT_EP_MEM_NAME
#define LITENPU_ORT_EP_MEM_NAME "LiteNPU"
#endif

#ifndef LITENPU_ORT_EP_HANDLE_BASE
#  if UINTPTR_MAX > 0xFFFFFFFFULL
#    define LITENPU_ORT_EP_HANDLE_BASE  ((uintptr_t)UINT64_C(0x4C4E000000000040))
#    define LITENPU_ORT_EP_HANDLE_LIMIT ((uintptr_t)UINT64_C(0x4C4FFFFFFFFF0000))
#  else
#    define LITENPU_ORT_EP_HANDLE_BASE  ((uintptr_t)UINT32_C(0x4C4E0040))
#    define LITENPU_ORT_EP_HANDLE_LIMIT ((uintptr_t)UINT32_C(0x7FFF0000))
#  endif
#endif

#ifndef LITENPU_ORT_EP_HANDLE_GUARD
#define LITENPU_ORT_EP_HANDLE_GUARD ((size_t)64u)
#endif

/*
 * Create an `OrtAllocator` backed by real `LITENPU_BO_FLAG_DEVICE_ONLY` buffer
 * objects on the shared process-wide LiteNPU device acquired for `(device_uri,
 * engine_mask)`. Clones `mem_info` (or creates a canonical LiteNPU NPU
 * `OrtMemoryInfo` when `mem_info == NULL`) so `OrtAllocator::Info()` remains
 * valid for the entire allocator lifetime regardless of caller teardown.
 *
 * Returns `NULL` on success or an `OrtStatus*` on error.
 */
LITENPU_ORT_CORE_INTERNAL OrtStatus *litenpu_ort_ep_allocator_create(
    const OrtApi        *ort_api,
    const OrtEpApi      *ep_api,
    const OrtMemoryInfo *mem_info,
    const char          *device_uri,
    uint32_t             engine_mask,
    OrtAllocator       **out_allocator);

/*
 * Callback used by `litenpu_ort_ep_allocator_create_deferred()` to resolve the
 * active `(device_uri, engine_mask)` on first allocation (e.g., when ORT creates
 * a factory shared allocator during `register_execution_provider_library()` before
 * any session has configured `device_uri`).
 */
typedef void (*litenpu_ort_ep_resolve_dev_fn)(
    void     *ctx,
    char     *uri_out,
    size_t    uri_cap,
    uint32_t *engine_mask_out);

/*
 * Create a deferred-binding LiteNPU `OrtAllocator` that clones `mem_info` eagerly
 * and acquires the shared `litenpu_device_t*` lazily on first `Alloc()`/`Reserve()`,
 * releasing the device reference when live allocations return to zero. Every
 * allocation still creates a real `LITENPU_BO_FLAG_DEVICE_ONLY` BO (never host
 * `malloc()`).
 */
LITENPU_ORT_CORE_INTERNAL OrtStatus *litenpu_ort_ep_allocator_create_deferred(
    const OrtApi                  *ort_api,
    const OrtEpApi                *ep_api,
    const OrtMemoryInfo           *mem_info,
    litenpu_ort_ep_resolve_dev_fn  resolve_fn,
    void                          *resolve_ctx,
    OrtAllocator                 **out_allocator);

/*
 * Destroy an `OrtAllocator` created by `litenpu_ort_ep_allocator_create()`,
 * releasing its owned `OrtMemoryInfo*` and shared device reference. Safe to
 * call with `NULL`.
 */
LITENPU_ORT_CORE_INTERNAL void litenpu_ort_ep_allocator_destroy(
    OrtAllocator *allocator);

/*
 * Return 1 if `mem_info` describes a LiteNPU device memory location
 * (`OrtMemoryInfoDeviceType_NPU` with matching `vendor_id`; `vendor_id == 0`
 * defaults to `LITENPU_ORT_EP_VENDOR_ID`), else 0.
 */
LITENPU_ORT_CORE_INTERNAL int litenpu_ort_ep_mem_info_is_litenpu_device(
    const OrtApi        *ort_api,
    const OrtMemoryInfo *mem_info,
    uint32_t             vendor_id);

/*
 * Return 1 if `mem_dev` describes a LiteNPU memory device
 * (`OrtMemoryInfoDeviceType_NPU` with matching `vendor_id`; `vendor_id == 0`
 * defaults to `LITENPU_ORT_EP_VENDOR_ID`), else 0.
 */
LITENPU_ORT_CORE_INTERNAL int litenpu_ort_ep_mem_device_is_litenpu(
    const OrtEpApi        *ep_api,
    const OrtMemoryDevice *mem_dev,
    uint32_t               vendor_id);

/*
 * Return the underlying `litenpu_device_t*` owned/referenced by a LiteNPU
 * Plugin EP allocator, or `NULL` if `allocator` is NULL or not a LiteNPU EP
 * allocator instance.
 */
LITENPU_ORT_CORE_INTERNAL litenpu_device_t *litenpu_ort_ep_allocator_get_device(
    const OrtAllocator *allocator);

/*
 * Resolve a synthetic LiteNPU device handle (including interior sub-allocated
 * pointers `(uint8_t *)base + byte_offset` produced by ORT's
 * `MemoryPatternPlanner`) via the process-global BO handle range registry
 * without ever dereferencing `ptr`.
 *
 * When `ptr` falls inside an active slab `[handle_base, handle_base + logical_size)`
 * with `byte_offset <= bo_size`, populates `*out_token` with the slab's validated
 * `litenpu_ort_bo_token_t` and `byte_offset = (uintptr_t)ptr - handle_base` and
 * returns 1. Otherwise zeroes `*out_token` (if non-NULL) and returns 0.
 */
LITENPU_ORT_CORE_INTERNAL int litenpu_ort_ep_bo_resolve(
    const void             *ptr,
    litenpu_ort_bo_token_t *out_token);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_EP_ALLOC_H */
