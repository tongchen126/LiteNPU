/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Minimal C ABI bridge around the ExecuTorch standalone backend adapter
 * (`litenpu::executorch::LiteNPUBackend`, compiled without ExecuTorch runtime
 * headers). It lets the Python inference demos execute the exact ETLT delegate
 * payload and `LiteNPUBackend::init` / `LiteNPUBackend::execute` path used by
 * the ExecuTorch `BackendInterface` implementation.
 *
 * All model execution and IO metadata access goes through the ExecuTorch
 * adapter (`LiteNPUBackend::execute` and the `input_info`/`output_info`
 * accessors); this bridge does not call the lower-level C runtime API directly.
 */

#include "litenpu_et_backend.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>

namespace {

using litenpu::executorch::BackendHandle;
using litenpu::executorch::EValueSpan;
using litenpu::executorch::LiteNPUBackend;
using litenpu::executorch::ScalarType;
using litenpu::executorch::TensorView;

struct BridgeHandle {
    LiteNPUBackend impl;
    BackendHandle *handle{nullptr};
    std::string    bridge_error;
};

thread_local std::string g_last_open_error;
thread_local int         g_last_open_rc = LITENPU_OK;

void set_open_error(int rc, const char *msg) noexcept
{
    g_last_open_rc = rc;
    try {
        g_last_open_error = (msg != nullptr) ? msg : "";
    } catch (...) {
        g_last_open_error.clear();
    }
}

bool shape_product(const int64_t *shape, uint32_t ndim, size_t *out) noexcept
{
    if (shape == nullptr || out == nullptr || ndim == 0u ||
        ndim > static_cast<uint32_t>(LITENPU_TENSOR_MAX_DIMS)) {
        return false;
    }
    uint64_t count = 1u;
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (shape[d] <= 0) {
            return false;
        }
        const uint64_t dim = static_cast<uint64_t>(shape[d]);
        if (count > UINT64_MAX / dim) {
            return false;
        }
        count *= dim;
    }
    if (count > static_cast<uint64_t>(SIZE_MAX)) {
        return false;
    }
    *out = static_cast<size_t>(count);
    return true;
}

bool fill_logical_view(
    TensorView  *view,
    void        *data,
    ScalarType   dtype,
    const int64_t *shape,
    uint32_t     ndim) noexcept
{
    if (view == nullptr || data == nullptr || shape == nullptr || ndim == 0u ||
        ndim > static_cast<uint32_t>(LITENPU_TENSOR_MAX_DIMS)) {
        return false;
    }
    *view = TensorView{};
    view->data       = data;
    view->dtype      = dtype;
    view->layout     = static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL);
    view->ndim       = ndim;
    view->scale      = 0.0f;
    view->zero_point = 0;
    view->bo         = nullptr;
    view->bo_offset  = 0u;
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (shape[d] <= 0) {
            return false;
        }
        view->shape[d]        = shape[d];
        view->byte_strides[d] = 0u;
    }
    for (uint32_t d = ndim; d < static_cast<uint32_t>(LITENPU_TENSOR_MAX_DIMS); ++d) {
        view->shape[d]        = 0;
        view->byte_strides[d] = 0;
    }
    return true;
}

int fetch_io_info(BridgeHandle *bridge, bool is_output, uint32_t idx,
                  litenpu_io_info_t *out) noexcept
{
    if (bridge == nullptr || bridge->handle == nullptr || out == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    return is_output
               ? bridge->impl.output_info(bridge->handle, idx, out)
               : bridge->impl.input_info(bridge->handle, idx, out);
}

void clear_bridge_error(BridgeHandle *bridge) noexcept
{
    if (bridge != nullptr) {
        bridge->bridge_error.clear();
    }
}

const char *bridge_error_snapshot(BridgeHandle *bridge) noexcept
{
    if (bridge == nullptr) {
        return "NULL bridge handle";
    }
    const char *err = LiteNPUBackend::last_error(bridge->handle);
    if (err != nullptr && err[0] != '\0') {
        return err;
    }
    return bridge->bridge_error.c_str();
}

void store_bridge_error(BridgeHandle *bridge, const char *msg) noexcept
{
    if (bridge == nullptr) {
        return;
    }
    try {
        bridge->bridge_error = (msg != nullptr) ? msg : "LiteNPU bridge execution error";
    } catch (...) {
        bridge->bridge_error.clear();
    }
}

int run_typed(
    void           *opaque,
    const void     *in_data,
    size_t          in_elems,
    ScalarType      in_dtype,
    const int64_t  *in_shape,
    uint32_t        in_ndim,
    float          *out_data,
    size_t          out_cap_elems,
    const int64_t  *out_shape,
    uint32_t        out_ndim,
    size_t         *out_elems_out) noexcept
{
    auto *bridge = static_cast<BridgeHandle *>(opaque);
    if (bridge == nullptr || bridge->handle == nullptr) {
        if (out_elems_out != nullptr) {
            *out_elems_out = 0u;
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (out_elems_out != nullptr) {
        *out_elems_out = 0u;
    }
    clear_bridge_error(bridge);
    if (in_data == nullptr || out_data == nullptr || out_elems_out == nullptr ||
        in_shape == nullptr || out_shape == nullptr) {
        store_bridge_error(bridge, "LiteNPU bridge: NULL input/output data or shape pointer");
        return LITENPU_ERR_NULL_PTR;
    }
    if (in_ndim == 0u || in_ndim > static_cast<uint32_t>(LITENPU_TENSOR_MAX_DIMS) ||
        out_ndim == 0u || out_ndim > static_cast<uint32_t>(LITENPU_TENSOR_MAX_DIMS)) {
        store_bridge_error(bridge, "LiteNPU bridge: tensor ndim out of range");
        return LITENPU_ERR_INVALID_ARG;
    }
    size_t in_product = 0u;
    size_t out_elems = 0u;
    if (!shape_product(in_shape, in_ndim, &in_product) ||
        !shape_product(out_shape, out_ndim, &out_elems)) {
        store_bridge_error(bridge, "LiteNPU bridge: invalid tensor shape dimension");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_product != in_elems) {
        store_bridge_error(bridge, "LiteNPU bridge: input element count does not match shape");
        return LITENPU_ERR_BOUNDS;
    }
    if (out_cap_elems < out_elems) {
        store_bridge_error(bridge, "LiteNPU bridge: output buffer too small for requested shape");
        return LITENPU_ERR_BOUNDS;
    }

    TensorView vin;
    TensorView vout;
    if (!fill_logical_view(&vin, const_cast<void *>(in_data), in_dtype, in_shape, in_ndim) ||
        !fill_logical_view(&vout, static_cast<void *>(out_data), ScalarType::Float,
                           out_shape, out_ndim)) {
        store_bridge_error(bridge, "LiteNPU bridge: unsupported tensor rank/dtype view");
        return LITENPU_ERR_INVALID_ARG;
    }

    EValueSpan inputs{&vin, 1u};
    EValueSpan outputs{&vout, 1u};
    const int rc = bridge->impl.execute(bridge->handle, inputs, outputs, nullptr);
    if (rc != LITENPU_OK) {
        if (bridge->bridge_error.empty()) {
            const char *err = LiteNPUBackend::last_error(bridge->handle);
            if (err == nullptr || err[0] == '\0') {
                store_bridge_error(bridge, "LiteNPUBackend::execute failed without detail");
            }
        }
        return rc;
    }
    clear_bridge_error(bridge);
    *out_elems_out = out_elems;
    return LITENPU_OK;
}

} // namespace

extern "C" {

void *litenpu_et_bridge_open(
    const void *blob,
    size_t      blob_bytes,
    const char *device_uri,
    int         fallback_policy)
{
    set_open_error(LITENPU_OK, "");
    if (blob == nullptr || blob_bytes == 0u) {
        set_open_error(LITENPU_ERR_BAD_PACKAGE, "LiteNPUBackend::init: empty delegate blob");
        return nullptr;
    }
    if (fallback_policy != static_cast<int>(LITENPU_FALLBACK_AUTO_CPU) &&
        fallback_policy != static_cast<int>(LITENPU_FALLBACK_DISABLED) &&
        fallback_policy != static_cast<int>(LITENPU_FALLBACK_FORCE_CPU)) {
        set_open_error(LITENPU_ERR_INVALID_ARG, "LiteNPUBackend::init: invalid fallback policy");
        return nullptr;
    }

    auto *bridge = new (std::nothrow) BridgeHandle();
    if (bridge == nullptr) {
        set_open_error(LITENPU_ERR_NO_MEM, "LiteNPUBackend::init: out of memory");
        return nullptr;
    }
    BackendHandle *handle = nullptr;
    int rc = LITENPU_ERR_BACKEND;
    try {
        rc = bridge->impl.init(
            blob,
            blob_bytes,
            device_uri,
            static_cast<litenpu_fallback_policy_t>(fallback_policy),
            &handle);
    } catch (const std::bad_alloc &) {
        rc = LITENPU_ERR_NO_MEM;
    } catch (...) {
        rc = LITENPU_ERR_BACKEND;
    }
    if (rc != LITENPU_OK || handle == nullptr) {
        if (rc == LITENPU_OK) {
            rc = LITENPU_ERR_NO_MEM;
        }
        set_open_error(rc, "LiteNPUBackend::init failed (see rc; check device URI, "
                           "hardware features/geometry, fallback policy and blob validity)");
        delete bridge;
        return nullptr;
    }
    bridge->handle = handle;
    return static_cast<void *>(bridge);
}

void litenpu_et_bridge_close(void *opaque)
{
    auto *bridge = static_cast<BridgeHandle *>(opaque);
    if (bridge == nullptr) {
        return;
    }
    if (bridge->handle != nullptr) {
        bridge->impl.destroy(bridge->handle);
        bridge->handle = nullptr;
    }
    delete bridge;
}

const char *litenpu_et_bridge_last_error(void *opaque)
{
    auto *bridge = static_cast<BridgeHandle *>(opaque);
    if (bridge == nullptr || bridge->handle == nullptr) {
        return "NULL bridge handle";
    }
    return bridge_error_snapshot(bridge);
}

const char *litenpu_et_bridge_last_open_error(void)
{
    return g_last_open_error.c_str();
}

int litenpu_et_bridge_last_open_rc(void)
{
    return g_last_open_rc;
}

int litenpu_et_bridge_io_info(
    void     *opaque,
    uint32_t *num_in,
    uint32_t *num_out,
    uint32_t *in_dtype,
    uint32_t *out_dtype,
    int64_t  *in_shape,
    uint32_t *in_ndim,
    int64_t  *out_shape,
    uint32_t *out_ndim)
{
    auto *bridge = static_cast<BridgeHandle *>(opaque);
    if (bridge == nullptr || bridge->handle == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    BackendHandle *bh = bridge->handle;
    const uint32_t n_in  = LiteNPUBackend::num_inputs(bh);
    const uint32_t n_out = LiteNPUBackend::num_outputs(bh);
    if (num_in != nullptr) {
        *num_in = n_in;
    }
    if (num_out != nullptr) {
        *num_out = n_out;
    }
    if (in_ndim != nullptr) {
        *in_ndim = 0u;
    }
    if (out_ndim != nullptr) {
        *out_ndim = 0u;
    }
    if (in_shape != nullptr) {
        std::memset(in_shape, 0, sizeof(int64_t) * static_cast<size_t>(LITENPU_TENSOR_MAX_DIMS));
    }
    if (out_shape != nullptr) {
        std::memset(out_shape, 0, sizeof(int64_t) * static_cast<size_t>(LITENPU_TENSOR_MAX_DIMS));
    }
    if (n_in < 1u || n_out < 1u) {
        return LITENPU_ERR_NOT_FOUND;
    }

    litenpu_io_info_t in_info{};
    litenpu_io_info_t out_info{};
    int rc = fetch_io_info(bridge, false, 0u, &in_info);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = fetch_io_info(bridge, true, 0u, &out_info);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (in_dtype != nullptr) {
        *in_dtype = static_cast<uint32_t>(in_info.dtype);
    }
    if (out_dtype != nullptr) {
        *out_dtype = static_cast<uint32_t>(out_info.dtype);
    }
    if (in_ndim != nullptr) {
        *in_ndim = static_cast<uint32_t>(in_info.ndim);
    }
    if (out_ndim != nullptr) {
        *out_ndim = static_cast<uint32_t>(out_info.ndim);
    }
    if (in_shape != nullptr) {
        const uint32_t n = (in_info.ndim <= 4u) ? static_cast<uint32_t>(in_info.ndim) : 4u;
        for (uint32_t d = 0u; d < n; ++d) {
            in_shape[d] = static_cast<int64_t>(in_info.shape[d]);
        }
    }
    if (out_shape != nullptr) {
        const uint32_t n = (out_info.ndim <= 4u) ? static_cast<uint32_t>(out_info.ndim) : 4u;
        for (uint32_t d = 0u; d < n; ++d) {
            out_shape[d] = static_cast<int64_t>(out_info.shape[d]);
        }
    }
    return LITENPU_OK;
}

int litenpu_et_bridge_run_f32(
    void          *opaque,
    const float   *in_data,
    size_t         in_elems,
    const int64_t *in_shape,
    uint32_t       in_ndim,
    float         *out_data,
    size_t         out_cap_elems,
    const int64_t *out_shape,
    uint32_t       out_ndim,
    size_t        *out_elems_out)
{
    return run_typed(
        opaque,
        static_cast<const void *>(in_data),
        in_elems,
        ScalarType::Float,
        in_shape,
        in_ndim,
        out_data,
        out_cap_elems,
        out_shape,
        out_ndim,
        out_elems_out);
}

int litenpu_et_bridge_run_i32(
    void          *opaque,
    const int32_t *in_data,
    size_t         in_elems,
    const int64_t *in_shape,
    uint32_t       in_ndim,
    float         *out_data,
    size_t         out_cap_elems,
    const int64_t *out_shape,
    uint32_t       out_ndim,
    size_t        *out_elems_out)
{
    return run_typed(
        opaque,
        static_cast<const void *>(in_data),
        in_elems,
        ScalarType::Int,
        in_shape,
        in_ndim,
        out_data,
        out_cap_elems,
        out_shape,
        out_ndim,
        out_elems_out);
}

} // extern "C"
