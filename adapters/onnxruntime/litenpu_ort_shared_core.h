/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly framework-agnostic shared execution core between the portable
 * CustomOp plugin and the Plugin EP runtime (Stage 3B — A6.1 / L4.3b).
 *
 * Boundary contract:
 *   - ZERO framework C/C++ headers and ZERO framework API identifiers.
 *   - ZERO internal driver headers (public `litenpu.h` and adapter-local
 *     `litenpu_ort_ep_context.h` only).
 *   - Compiles standalone under strict C99 (`-std=c99 -Wall -Wextra -Werror`).
 *   - All shared core symbols carry hidden DSO visibility so the portable
 *     `liblitenpu_ort.so` exports zero internal or Plugin EP symbols.
 */

#ifndef LITENPU_ADAPTERS_ORT_SHARED_CORE_H
#define LITENPU_ADAPTERS_ORT_SHARED_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"
#include "litenpu_ort_ep_context.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_ORT_CORE_INTERNAL
#  if defined(__GNUC__) || defined(__clang__)
#    define LITENPU_ORT_CORE_INTERNAL __attribute__((visibility("hidden")))
#  else
#    define LITENPU_ORT_CORE_INTERNAL
#  endif
#endif

#ifndef LITENPU_STATUS_T_DEFINED
#define LITENPU_STATUS_T_DEFINED
typedef int litenpu_status_t;
#endif

struct litenpu_ort_kernel;
typedef struct litenpu_ort_kernel litenpu_ort_custom_op_t;

/* Opaque Device Buffer Object Token Contract --------------------------------------------------- */

#define LITENPU_ORT_BO_TOKEN_MAGIC   UINT64_C(0x4C4E5055424F544B) /* "LNPUBOTK" */
#define LITENPU_ORT_BO_TOKEN_VERSION 1u

#define LITENPU_ORT_BO_TOKEN_FLAG_DEVICE_ONLY  (1u << 0)
#define LITENPU_ORT_BO_TOKEN_FLAG_HOST_VISIBLE (1u << 1)

typedef struct litenpu_ort_bo_token {
    uint64_t          magic;
    uint32_t          version;
    uint32_t          flags;
    litenpu_device_t *device;
    litenpu_bo_t     *bo;
    uint64_t          size_bytes;
    uint64_t          byte_offset;
    uint32_t          owns_device_ref;
    uint32_t          reserved;
} litenpu_ort_bo_token_t;

static inline bool litenpu_ort_bo_token_is_valid(const litenpu_ort_bo_token_t *tok)
{
    return tok != NULL &&
           tok->magic == LITENPU_ORT_BO_TOKEN_MAGIC &&
           tok->version == LITENPU_ORT_BO_TOKEN_VERSION &&
           tok->device != NULL &&
           tok->bo != NULL &&
           tok->size_bytes > 0u &&
           tok->reserved == 0u;
}

/* Framework-Agnostic Tensor IO Binding (Host Pointer or Device BO) ----------------------------- */

typedef struct litenpu_ort_core_io_view {
    void         *data;
    litenpu_bo_t *bo;
    uint64_t      bo_offset;
    uint64_t      bo_size_bytes;
    int64_t       dims[LITENPU_TENSOR_MAX_DIMS];
    uint32_t      ndim;
    uint8_t       dtype;
    uint8_t       layout;
    uint8_t       is_device_bo;
    uint8_t       reserved;
} litenpu_ort_core_io_view_t;

static inline void litenpu_ort_core_io_view_init(litenpu_ort_core_io_view_t *view)
{
    uint32_t d;
    if (view == NULL) {
        return;
    }
    view->data          = NULL;
    view->bo            = NULL;
    view->bo_offset     = 0u;
    view->bo_size_bytes = 0u;
    for (d = 0u; d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->dims[d] = 0;
    }
    view->ndim         = 0u;
    view->dtype        = (uint8_t)LITENPU_DTYPE_INT8;
    view->layout       = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->is_device_bo = 0u;
    view->reserved     = 0u;
}

/* Shared Process-Wide Device Singleton Pool ---------------------------------------------------- */

LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_device_acquire(
    const char        *uri,
    uint32_t           engine_mask,
    litenpu_device_t **out_dev,
    char              *err_buf,
    size_t             err_cap);

LITENPU_ORT_CORE_INTERNAL void litenpu_ort_core_device_release(
    litenpu_device_t *dev);

LITENPU_ORT_CORE_INTERNAL size_t litenpu_ort_core_device_open_count(void);

/* Shared Kernel Execution, Introspection & Lifecycle ------------------------------------------- */

LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_compute_ext(
    litenpu_ort_custom_op_t          *kernel,
    const litenpu_ort_core_io_view_t *inputs,
    size_t                            num_inputs,
    const litenpu_ort_core_io_view_t *outputs,
    size_t                            num_outputs,
    char                             *err_buf,
    size_t                            err_cap);

LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_get_io_counts(
    const litenpu_ort_custom_op_t *kernel,
    size_t                        *out_num_inputs,
    size_t                        *out_num_outputs);

LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_get_io_info(
    const litenpu_ort_custom_op_t *kernel,
    bool                           is_output,
    size_t                         index,
    litenpu_io_info_t             *info_out);

typedef struct litenpu_ort_core_shape_info {
    int64_t  dims[LITENPU_TENSOR_MAX_DIMS];
    uint32_t ndim;
    uint8_t  dtype;
    uint8_t  reserved[3];
} litenpu_ort_core_shape_info_t;

LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_infer_output_shape(
    const litenpu_ort_custom_op_t    *kernel,
    const litenpu_ort_core_io_view_t *inputs,
    size_t                            num_inputs,
    size_t                            output_index,
    int64_t                           dims_out[LITENPU_TENSOR_MAX_DIMS],
    uint32_t                         *ndim_out,
    uint8_t                          *dtype_out);

LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_infer_output_shapes(
    const litenpu_ort_custom_op_t    *kernel,
    const litenpu_ort_core_io_view_t *inputs,
    size_t                            num_inputs,
    litenpu_ort_core_shape_info_t    *outputs_out,
    size_t                            num_outputs);

LITENPU_ORT_CORE_INTERNAL litenpu_device_t *litenpu_ort_core_kernel_device(
    const litenpu_ort_custom_op_t *kernel);

LITENPU_ORT_CORE_INTERNAL void litenpu_ort_core_destroy(
    litenpu_ort_custom_op_t *kernel);

#ifdef LITENPU_ORT_BUILD_PLUGIN_EP
/*
 * Construct an execution kernel directly from a validated binary EPContext
 * envelope (`litenpu_epc_parsed_t`), supporting embedded v6 blobs (`embed_mode=1`),
 * relative sidecars (`embed_mode=0`) resolved under `base_dir`, multi-M tiers,
 * multi-shard TP2, `STATE_INOUT`, and optional G-04 wrapper fusion.
 *
 * Pass `fallback_policy < 0` to inherit the policy recorded in the EPContext
 * variant table, or a valid `litenpu_fallback_policy_t` (`0`, `1`, `2`) to override.
 */
LITENPU_ORT_CORE_INTERNAL litenpu_status_t litenpu_ort_core_create_from_epc(
    const litenpu_epc_parsed_t *epc,
    const char                 *base_dir,
    const char                 *device_uri_override,
    uint32_t                    engine_mask_override,
    int                         has_engine_mask_override,
    int                         fallback_policy,
    litenpu_ort_custom_op_t   **out_kernel,
    char                       *err_buf,
    size_t                      err_cap);
#endif /* LITENPU_ORT_BUILD_PLUGIN_EP */

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_SHARED_CORE_H */
