/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Shared pure C/C++ adapter IO helpers (single definition for the ONNX Runtime
 * and ExecuTorch adapters):
 *   - public-dtype element byte widths;
 *   - package RAW storage shape derivation and geometry/stride/prepack checks;
 *   - byte-stride contiguity and RAW-physical stride checks;
 *   - unified view-layout selection (framework-dense ORT path with no explicit
 *     strides, and ExecuTorch explicit byte-stride path);
 *   - canonical hardware URI probe list and public-API URI availability probe.
 *
 * Header-only, allocation-free, pure functions over immutable inputs (no global
 * mutable state) and compatible with strict C99 and C++17. Only the public
 * `litenpu.h` runtime API and standard C headers are included.
 */

#ifndef LITENPU_ADAPTERS_COMMON_LITENPU_ADAPTER_IO_H
#define LITENPU_ADAPTERS_COMMON_LITENPU_ADAPTER_IO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"

/* Hardware URI Probe List ---------------------------------------------------------------------- */

/* Ordered auto-probe hardware URIs (single definition shared by ORT and ExecuTorch). */
#define LITENPU_ADAPTER_HW_URI_COUNT 2u

static inline size_t litenpu_adapter_hw_uri_count(void)
{
    return (size_t)LITENPU_ADAPTER_HW_URI_COUNT;
}

static inline const char *litenpu_adapter_hw_uri(size_t index)
{
    switch (index) {
    case 0u:
        return "npu://";
    case 1u:
        return "baremetal://";
    default:
        return NULL;
    }
}

/* Probe a hardware URI through the public runtime API (open -> core count -> close). */
static inline bool litenpu_adapter_probe_uri_available(const char *uri)
{
    litenpu_device_t *dev = NULL;

    if (uri == NULL || uri[0] == '\0') {
        return false;
    }
    if (litenpu_open_uri(uri, NULL, &dev) == LITENPU_OK && dev != NULL) {
        const uint32_t ncores = litenpu_get_num_cores(dev);
        litenpu_close(dev);
        return ncores > 0u;
    }
    return false;
}

/* DType Element Widths ------------------------------------------------------------------------- */

static inline uint32_t litenpu_adapter_dtype_elem_bytes(uint8_t dtype)
{
    switch (dtype) {
    case (uint8_t)LITENPU_DTYPE_INT8:
    case (uint8_t)LITENPU_DTYPE_UINT8:
        return 1u;
    case (uint8_t)LITENPU_DTYPE_INT16:
    case (uint8_t)LITENPU_DTYPE_FP16:
    case (uint8_t)LITENPU_DTYPE_BF16:
        return 2u;
    case (uint8_t)LITENPU_DTYPE_INT32:
    case (uint8_t)LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}

/* RAW Storage Shape & Geometry/Stride/Prepack Validation --------------------------------------- */

/*
 * Derive the package RAW storage shape from public `litenpu_io_info_t` metadata
 * (never internal headers): NCHW `[N,C,H,W]` -> NHWC `[N,H,W,C]`, NCL
 * `[N,C,L]` -> NLC `[N,L,C]`, RAW row-major keeps its logical shape. Returns
 * false unless the resulting raw geometry is consistent with `byte_size`,
 * element dtype, and row stride/prepack metadata so callers never guess.
 */
static inline bool litenpu_adapter_io_raw_shape(
    const litenpu_io_info_t *info,
    uint32_t                 ndim,
    int64_t                 *raw_shape)
{
    uint32_t elem_bytes;
    uint32_t d;
    uint64_t count = 1ULL;
    uint64_t row_bytes;

    if (info == NULL || raw_shape == NULL || ndim == 0u || ndim > 4u ||
        ndim != (uint32_t)info->ndim) {
        return false;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim == 4u) {
        raw_shape[0] = (int64_t)info->shape[0];
        raw_shape[1] = (int64_t)info->shape[2];
        raw_shape[2] = (int64_t)info->shape[3];
        raw_shape[3] = (int64_t)info->shape[1];
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && ndim == 3u) {
        raw_shape[0] = (int64_t)info->shape[0];
        raw_shape[1] = (int64_t)info->shape[2];
        raw_shape[2] = (int64_t)info->shape[1];
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW) {
        for (d = 0u; d < ndim; ++d) {
            raw_shape[d] = (int64_t)info->shape[d];
        }
    } else {
        return false;
    }

    elem_bytes = litenpu_adapter_dtype_elem_bytes(info->dtype);
    if (elem_bytes == 0u) {
        return false;
    }
    for (d = 0u; d < ndim; ++d) {
        uint64_t dim;
        if (raw_shape[d] <= 0 || raw_shape[d] > 0x7FFFFFFFLL) {
            return false;
        }
        dim = (uint64_t)raw_shape[d];
        if (count > UINT64_MAX / dim) {
            return false;
        }
        count *= dim;
    }
    if (count > 0xFFFFFFFFULL ||
        count * (uint64_t)elem_bytes != (uint64_t)info->byte_size) {
        return false;
    }
    row_bytes = (uint64_t)raw_shape[ndim - 1u] * (uint64_t)elem_bytes;
    if (info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE) {
        if (info->row_stride_bytes != 0u &&
            (uint64_t)info->row_stride_bytes != row_bytes) {
            return false;
        }
    } else if (info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
        if (elem_bytes != 1u ||
            (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
             info->dtype != (uint8_t)LITENPU_DTYPE_UINT8) ||
            (uint64_t)info->row_stride_bytes < (uint64_t)raw_shape[ndim - 1u]) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

/* Byte-Stride Contiguity & RAW-Physical Checks ------------------------------------------------ */

static inline bool litenpu_adapter_view_is_contiguous(
    uint32_t       ndim,
    const int64_t *shape,
    const int64_t *byte_strides,
    uint32_t       elem_bytes)
{
    bool all_zero = true;
    uint64_t expected = (uint64_t)elem_bytes;

    if (shape == NULL || byte_strides == NULL || ndim == 0u || elem_bytes == 0u) {
        return false;
    }
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (byte_strides[d] != 0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        return true;
    }
    for (uint32_t d = ndim; d > 0u; --d) {
        const uint32_t ax = d - 1u;
        if (shape[ax] <= 0 || byte_strides[ax] < 0) {
            return false;
        }
        if (shape[ax] > 1) {
            if ((uint64_t)byte_strides[ax] != expected) {
                return false;
            }
            if (expected > UINT64_MAX / (uint64_t)shape[ax]) {
                return false;
            }
            expected *= (uint64_t)shape[ax];
        }
    }
    return true;
}

/*
 * True when a logical-shaped framework tensor's explicit byte strides already
 * describe the dense package RAW physical order (e.g. channels-last NCHW
 * `[N,C,H,W]` stored as NHWC bytes, or channels-last NCL stored as NLC). Only
 * explicit (non-zero) strides matching the mapped raw dense strides qualify.
 */
static inline bool litenpu_adapter_strides_match_raw_physical(
    const litenpu_io_info_t *info,
    uint32_t                 ndim,
    const int64_t           *shape,
    const int64_t           *byte_strides,
    uint32_t                 elem_bytes,
    const int64_t           *raw_shape)
{
    uint32_t axis_map[4];
    uint64_t raw_stride[4];
    uint64_t expected;
    bool any_nonzero = false;

    if (info == NULL || shape == NULL || byte_strides == NULL ||
        raw_shape == NULL || elem_bytes == 0u) {
        return false;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim == 4u) {
        axis_map[0] = 0u; /* N -> raw N */
        axis_map[1] = 3u; /* C -> raw C */
        axis_map[2] = 1u; /* H -> raw H */
        axis_map[3] = 2u; /* W -> raw W */
    } else if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && ndim == 3u) {
        axis_map[0] = 0u; /* N -> raw N */
        axis_map[1] = 2u; /* C -> raw C */
        axis_map[2] = 1u; /* L -> raw L */
    } else {
        return false;
    }

    expected = (uint64_t)elem_bytes;
    for (uint32_t d = ndim; d > 0u; --d) {
        const uint32_t ax = d - 1u;
        raw_stride[ax] = expected;
        if (raw_shape[ax] <= 0 ||
            expected > UINT64_MAX / (uint64_t)raw_shape[ax]) {
            return false;
        }
        expected *= (uint64_t)raw_shape[ax];
    }
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (byte_strides[d] != 0) {
            any_nonzero = true;
        }
        if (shape[d] <= 1) {
            continue;
        }
        if (byte_strides[d] < 0 ||
            (uint64_t)byte_strides[d] != raw_stride[axis_map[d]]) {
            return false;
        }
    }
    return any_nonzero;
}

/* Unified View-Layout Selection ---------------------------------------------------------------- */

typedef enum {
    LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL  = 0,
    LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME = 1,
    LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP = 2
} litenpu_adapter_view_layout_t;

/*
 * Select RAW vs LOGICAL adapter view layout from public IO metadata.
 *
 * `byte_strides == NULL` selects the framework-dense path used by ONNX Runtime
 * (its C API exposes no strides; builders present contiguous tensors), matching
 * the legacy ORT selection exactly. A non-NULL `byte_strides` selects the
 * ExecuTorch explicit-stride path, including contiguous checks and detection of
 * logical-shaped channels-last tensors whose strides already match dense RAW
 * physical order (RAW_REMAP). RAW is chosen for contiguous row-major framework
 * tensors whose shape exactly matches the package RAW storage shape (RAW_SAME),
 * for RAW-layout bindings, and for matching stride-compatible logical layouts;
 * FP32 boundary tensors use RAW only for an explicitly raw-shaped/remapped tensor
 * and otherwise keep the LOGICAL quant/dequant path. `raw_shape_out` is optional
 * (filled with the package RAW shape only for RAW_SAME/RAW_REMAP results).
 */
static inline litenpu_adapter_view_layout_t litenpu_adapter_select_view_layout(
    const litenpu_io_info_t *info,
    uint8_t                  view_dtype,
    uint32_t                 ndim,
    const int64_t           *shape,
    const int64_t           *byte_strides,
    int64_t                 *raw_shape_out)
{
    int64_t raw_shape[LITENPU_TENSOR_MAX_DIMS];
    uint32_t d;
    uint32_t view_elem_bytes;
    bool logical_match = true;
    bool raw_match = true;
    bool shape_differs = false;
    bool quantized_info;
    bool dtype_allowed;

    if (info == NULL || shape == NULL) {
        return LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL;
    }
    if (!litenpu_adapter_io_raw_shape(info, ndim, raw_shape)) {
        return LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL;
    }
    view_elem_bytes = litenpu_adapter_dtype_elem_bytes(view_dtype);
    if (view_elem_bytes == 0u) {
        return LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL;
    }
    for (d = 0u; d < ndim; ++d) {
        if (shape[d] != (int64_t)info->shape[d]) {
            logical_match = false;
        }
        if (shape[d] != raw_shape[d]) {
            raw_match = false;
        }
        if ((int64_t)info->shape[d] != raw_shape[d]) {
            shape_differs = true;
        }
    }
    quantized_info = (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                      info->dtype == (uint8_t)LITENPU_DTYPE_UINT8);
    dtype_allowed = (view_dtype == info->dtype) ||
                    (view_dtype == (uint8_t)LITENPU_DTYPE_FP32 && quantized_info);

    if (byte_strides != NULL && logical_match && dtype_allowed &&
        litenpu_adapter_strides_match_raw_physical(
            info, ndim, shape, byte_strides, view_elem_bytes, raw_shape)) {
        if (raw_shape_out != NULL) {
            for (d = 0u; d < ndim; ++d) {
                raw_shape_out[d] = raw_shape[d];
            }
        }
        return LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP;
    }
    if (!raw_match ||
        (byte_strides != NULL &&
         !litenpu_adapter_view_is_contiguous(
             ndim, shape, byte_strides, view_elem_bytes))) {
        return LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL;
    }
    if (view_dtype == info->dtype) {
        if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW || shape_differs) {
            if (raw_shape_out != NULL) {
                for (d = 0u; d < ndim; ++d) {
                    raw_shape_out[d] = raw_shape[d];
                }
            }
            return LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME;
        }
        return LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL;
    }
    if (view_dtype == (uint8_t)LITENPU_DTYPE_FP32 && quantized_info) {
        if (shape_differs && !logical_match) {
            if (raw_shape_out != NULL) {
                for (d = 0u; d < ndim; ++d) {
                    raw_shape_out[d] = raw_shape[d];
                }
            }
            return LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME;
        }
    }
    return LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL;
}

#endif /* LITENPU_ADAPTERS_COMMON_LITENPU_ADAPTER_IO_H */
