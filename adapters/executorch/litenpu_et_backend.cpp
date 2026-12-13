/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * C++17 ExecuTorch BackendInterface adapter (`litenpu::executorch::LiteNPUBackend`).
 */

#include "litenpu_et_backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace litenpu {
namespace executorch {

namespace {

constexpr uint32_t kEtltMagic       = 0x544C5445u; /* "ETLT" */
constexpr size_t   kEtltHeaderBytes = 16u;

uint32_t read_le32(const uint8_t *p) noexcept
{
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint8_t map_scalar_type(ScalarType st) noexcept
{
    switch (st) {
    case ScalarType::Byte:     return static_cast<uint8_t>(LITENPU_DTYPE_UINT8);
    case ScalarType::Char:     return static_cast<uint8_t>(LITENPU_DTYPE_INT8);
    case ScalarType::Short:    return static_cast<uint8_t>(LITENPU_DTYPE_INT16);
    case ScalarType::Int:      return static_cast<uint8_t>(LITENPU_DTYPE_INT32);
    case ScalarType::Half:     return static_cast<uint8_t>(LITENPU_DTYPE_FP16);
    case ScalarType::BFloat16: return static_cast<uint8_t>(LITENPU_DTYPE_BF16);
    case ScalarType::Float:    return static_cast<uint8_t>(LITENPU_DTYPE_FP32);
    default:                   return 0u;
    }
}

bool to_c_tensor_view(const TensorView &src, litenpu_tensor_view_t *dst) noexcept
{
    if (dst == nullptr) {
        return false;
    }
    litenpu_tensor_view_init(dst);
    const uint8_t mapped_dt = map_scalar_type(src.dtype);
    if (mapped_dt == 0u) {
        return false;
    }
    if (src.ndim > LITENPU_TENSOR_MAX_DIMS) {
        return false;
    }
    dst->data       = src.data;
    dst->dtype      = mapped_dt;
    dst->layout     = src.layout;
    dst->ndim       = src.ndim;
    dst->scale      = src.scale;
    dst->zero_point = src.zero_point;
    for (uint32_t i = 0; i < src.ndim; ++i) {
        dst->shape[i]        = src.shape[i];
        dst->byte_strides[i] = src.byte_strides[i];
    }
    return true;
}

litenpu_fallback_policy_t parse_fallback_policy(const std::string &val) noexcept
{
    if (val == "auto" || val == "AUTO" || val == "auto_cpu" || val == "AUTO_CPU") {
        return LITENPU_FALLBACK_AUTO_CPU;
    }
    if (val == "force_cpu" || val == "FORCE_CPU") {
        return LITENPU_FALLBACK_FORCE_CPU;
    }
    return LITENPU_FALLBACK_DISABLED;
}

class MutexGuard {
public:
    explicit MutexGuard(pthread_mutex_t &mu) noexcept : mu_(&mu)
    {
        pthread_mutex_lock(mu_);
    }
    ~MutexGuard() noexcept
    {
        pthread_mutex_unlock(mu_);
    }
    MutexGuard(const MutexGuard &) = delete;
    MutexGuard &operator=(const MutexGuard &) = delete;

private:
    pthread_mutex_t *mu_;
};

bool probe_uri_available(const char *uri) noexcept
{
    if (uri == nullptr || uri[0] == '\0') {
        return false;
    }
    litenpu_device_t *dev = nullptr;
    if (litenpu_open_uri(uri, nullptr, &dev) == LITENPU_OK && dev != nullptr) {
        const uint32_t ncores = litenpu_get_num_cores(dev);
        litenpu_close(dev);
        return ncores > 0u;
    }
    return false;
}

} // namespace

bool LiteNPUBackend::is_available() const noexcept
{
    const char *env_uri = std::getenv("LITENPU_DEVICE_URI");
    if (env_uri != nullptr && env_uri[0] != '\0') {
        return probe_uri_available(env_uri);
    }

    static const char *const kHwUris[] = {
        "npu://",
        "uio://",
        "pcie://",
        "baremetal://",
    };
    for (const char *uri : kHwUris) {
        if (probe_uri_available(uri)) {
            return true;
        }
    }

    const char *allow_mock = std::getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != nullptr && std::strcmp(allow_mock, "1") == 0) {
        return probe_uri_available("mock://");
    }
    return false;
}

int LiteNPUBackend::init(
    const ProcessedBlob            &processed,
    const std::vector<CompileSpec> &compile_specs,
    BackendHandle                 **handle_out) const
{
    if (handle_out == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = nullptr;

    if (processed.data == nullptr || processed.size == 0u) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    const char *device_uri = nullptr;
    std::string device_uri_storage;
    litenpu_model_cfg_t cfg;
    litenpu_model_cfg_init_default(&cfg);
    cfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    /* Retain a private copy so ExecuTorch may free `processed` immediately after init(). */
    cfg.copy_pkg_blob   = true;
    bool has_explicit_policy = false;

    for (const CompileSpec &spec : compile_specs) {
        if (spec.key == "device_uri") {
            device_uri_storage = spec.value;
            device_uri = device_uri_storage.empty() ? nullptr : device_uri_storage.c_str();
        } else if (spec.key == "fallback_policy") {
            cfg.fallback_policy = parse_fallback_policy(spec.value);
            has_explicit_policy = true;
        } else if (spec.key == "preferred_core") {
            static bool s_warned_preferred_core = false;
            if (!s_warned_preferred_core) {
                s_warned_preferred_core = true;
                std::fprintf(stderr,
                             "[LiteNPU ExecuTorch] Warning: CompileSpec 'preferred_core' is deprecated and ignored.\n");
            }
        } else if (spec.key == "timeout_ms") {
            cfg.timeout_ms = static_cast<uint32_t>(std::strtoul(spec.value.c_str(), nullptr, 0));
        } else if (spec.key == "enable_hw_baking") {
            cfg.enable_hw_baking = (spec.value != "0" && spec.value != "false");
        }
    }

    /* Check optional 16-byte ETLT delegate header for embedded fallback policy */
    if (!has_explicit_policy && processed.size >= kEtltHeaderBytes) {
        const auto *b = static_cast<const uint8_t *>(processed.data);
        if (read_le32(b) == kEtltMagic) {
            const uint32_t et_flags = read_le32(b + 12u);
            const uint32_t pol      = (et_flags >> 16) & 0xFFu;
            if (pol <= static_cast<uint32_t>(LITENPU_FALLBACK_FORCE_CPU)) {
                cfg.fallback_policy = static_cast<litenpu_fallback_policy_t>(pol);
            }
        }
    }

    litenpu_delegate_t *dlg = nullptr;
    const int rc = litenpu_delegate_init(device_uri, processed.data, processed.size, &cfg, &dlg);
    if (rc != LITENPU_OK) {
        return rc;
    }

    auto *handle = new (std::nothrow) BackendHandle();
    if (handle == nullptr) {
        litenpu_delegate_destroy(dlg);
        return LITENPU_ERR_NO_MEM;
    }
    handle->delegate    = dlg;
    handle->num_inputs  = litenpu_delegate_num_inputs(dlg);
    handle->num_outputs = litenpu_delegate_num_outputs(dlg);
    *handle_out = handle;
    return LITENPU_OK;
}

int LiteNPUBackend::init(
    const void                *blob,
    size_t                     blob_bytes,
    const char                *device_uri,
    litenpu_fallback_policy_t  fallback_policy,
    BackendHandle            **handle_out) const
{
    ProcessedBlob processed{blob, blob_bytes};
    std::vector<CompileSpec> specs;
    if (device_uri != nullptr) {
        specs.push_back(CompileSpec{"device_uri", device_uri});
    }
    const char *pol_str = "disabled";
    if (fallback_policy == LITENPU_FALLBACK_AUTO_CPU) {
        pol_str = "auto_cpu";
    } else if (fallback_policy == LITENPU_FALLBACK_FORCE_CPU) {
        pol_str = "force_cpu";
    }
    specs.push_back(CompileSpec{"fallback_policy", pol_str});
    return init(processed, specs, handle_out);
}

int LiteNPUBackend::execute(
    BackendHandle       *handle,
    const EValueSpan    &args,
    litenpu_run_stats_t *stats_out) const
{
    if (handle == nullptr || handle->delegate == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    const size_t expected = static_cast<size_t>(handle->num_inputs) +
                            static_cast<size_t>(handle->num_outputs);
    if (args.size() != expected) {
        MutexGuard lock(handle->mu);
        handle->last_error = "ExecuTorch args span length mismatch";
        return LITENPU_ERR_INVALID_ARG;
    }
    EValueSpan inputs{args.data, handle->num_inputs};
    EValueSpan outputs{args.data + handle->num_inputs, handle->num_outputs};
    return execute(handle, inputs, outputs, stats_out);
}

int LiteNPUBackend::execute(
    BackendHandle       *handle,
    const EValueSpan    &inputs,
    const EValueSpan    &outputs,
    litenpu_run_stats_t *stats_out) const
{
    if (handle == nullptr || handle->delegate == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    MutexGuard lock(handle->mu);
    if (inputs.size() != handle->num_inputs || outputs.size() != handle->num_outputs) {
        handle->last_error = "Input/output tensor count mismatch";
        return LITENPU_ERR_INVALID_ARG;
    }

    std::vector<litenpu_tensor_view_t> c_ins(inputs.size());
    std::vector<litenpu_tensor_view_t> c_outs(outputs.size());

    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!to_c_tensor_view(inputs[i], &c_ins[i])) {
            handle->last_error = "Unsupported input tensor dtype or ndim";
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (!to_c_tensor_view(outputs[i], &c_outs[i])) {
            handle->last_error = "Unsupported output tensor dtype or ndim";
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
    }

    litenpu_run_stats_t stats{};
    const int rc = litenpu_delegate_execute(
        handle->delegate,
        c_ins.empty() ? nullptr : c_ins.data(),
        static_cast<uint32_t>(c_ins.size()),
        c_outs.empty() ? nullptr : c_outs.data(),
        static_cast<uint32_t>(c_outs.size()),
        &stats
    );
    if (rc != LITENPU_OK) {
        const char *err = litenpu_delegate_last_error(handle->delegate);
        handle->last_error = (err != nullptr && err[0] != '\0') ? err : litenpu_strerror(rc);
        return rc;
    }

    handle->last_stats = stats;
    handle->last_error.clear();
    if (stats_out != nullptr) {
        *stats_out = stats;
    }
    return LITENPU_OK;
}

void LiteNPUBackend::destroy(BackendHandle *handle) const noexcept
{
    if (handle == nullptr) {
        return;
    }
    if (handle->delegate != nullptr) {
        litenpu_delegate_destroy(handle->delegate);
        handle->delegate = nullptr;
    }
    delete handle;
}

const char *LiteNPUBackend::last_error(const BackendHandle *handle) noexcept
{
    if (handle == nullptr) {
        return "NULL BackendHandle";
    }
    MutexGuard lock(handle->mu);
    return handle->last_error.c_str();
}

uint32_t LiteNPUBackend::num_inputs(const BackendHandle *handle) noexcept
{
    return (handle != nullptr) ? handle->num_inputs : 0u;
}

uint32_t LiteNPUBackend::num_outputs(const BackendHandle *handle) noexcept
{
    return (handle != nullptr) ? handle->num_outputs : 0u;
}

#ifdef EXECUTORCH_HEADER_AVAILABLE
namespace {
ScalarType map_et_scalar_type(::executorch::aten::ScalarType st) noexcept
{
    switch (st) {
    case ::executorch::aten::ScalarType::Byte:     return ScalarType::Byte;
    case ::executorch::aten::ScalarType::Char:     return ScalarType::Char;
    case ::executorch::aten::ScalarType::Short:    return ScalarType::Short;
    case ::executorch::aten::ScalarType::Int:      return ScalarType::Int;
    case ::executorch::aten::ScalarType::Half:     return ScalarType::Half;
    case ::executorch::aten::ScalarType::BFloat16: return ScalarType::BFloat16;
    case ::executorch::aten::ScalarType::Float:    return ScalarType::Float;
    default:                                       return ScalarType::Unknown;
    }
}

LiteNPUETBackend g_litenpu_et_backend;
} // namespace

namespace detail {
int register_litenpu_et_backend_once() noexcept
{
    static bool s_done = false;
    static int  s_rc   = 0;
    if (!s_done) {
        s_done = true;
        if (::executorch::runtime::get_backend_class("LiteNPUBackend") == nullptr) {
            const auto err = ::executorch::runtime::register_backend(
                ::executorch::runtime::Backend{"LiteNPUBackend", &g_litenpu_et_backend});
            if (err != ::executorch::runtime::Error::Ok &&
                err != ::executorch::runtime::Error::InvalidArgument) {
                s_rc = -1;
            }
        }
        if (::executorch::runtime::get_backend_class("LiteNPUBackend") == nullptr) {
            s_rc = -1;
        }
    }
    return s_rc;
}

[[maybe_unused]] const int g_litenpu_et_auto_reg = register_litenpu_et_backend_once();
} // namespace detail

bool LiteNPUETBackend::is_available() const
{
    return impl_.is_available();
}

::executorch::runtime::Result<::executorch::runtime::DelegateHandle *> LiteNPUETBackend::init(
    ::executorch::runtime::BackendInitContext &context,
    ::executorch::runtime::FreeableBuffer *processed,
    ::executorch::runtime::ArrayRef<::executorch::runtime::CompileSpec> compile_specs) const
{
    (void)context;
    if (processed == nullptr) {
        return ::executorch::runtime::Error::InvalidArgument;
    }

    std::vector<CompileSpec> specs;
    specs.reserve(compile_specs.size());
    for (const auto &cs : compile_specs) {
        if (cs.key == nullptr) {
            continue;
        }
        std::string val;
        if (cs.value.buffer != nullptr && cs.value.nbytes > 0u) {
            const auto *raw = static_cast<const char *>(cs.value.buffer);
            size_t len = cs.value.nbytes;
            while (len > 0u && raw[len - 1u] == '\0') {
                --len;
            }
            val.assign(raw, len);
        }
        specs.push_back(CompileSpec{cs.key, std::move(val)});
    }

    ProcessedBlob pb{processed->data(), processed->size()};
    BackendHandle *handle = nullptr;
    const int rc = impl_.init(pb, specs, &handle);
    processed->Free();
    if (rc != LITENPU_OK) {
        if (rc == LITENPU_ERR_HW_CAPS_MISMATCH ||
            rc == LITENPU_ERR_BAD_ABI ||
            rc == LITENPU_ERR_BAD_MAGIC) {
            return ::executorch::runtime::Error::DelegateInvalidCompatibility;
        }
        return ::executorch::runtime::Error::InvalidProgram;
    }
    return static_cast<::executorch::runtime::DelegateHandle *>(handle);
}

::executorch::runtime::Error LiteNPUETBackend::execute(
    ::executorch::runtime::BackendExecutionContext &context,
    ::executorch::runtime::DelegateHandle *handle,
    ::executorch::runtime::Span<::executorch::runtime::EValue *> args) const
{
    (void)context;
    auto *bh = static_cast<BackendHandle *>(handle);
    if (bh == nullptr) {
        return ::executorch::runtime::Error::InvalidArgument;
    }
    const size_t total = static_cast<size_t>(bh->num_inputs) +
                         static_cast<size_t>(bh->num_outputs);
    if (args.size() != total) {
        return ::executorch::runtime::Error::InvalidArgument;
    }

    std::vector<TensorView> views(total);
    for (size_t i = 0; i < total; ++i) {
        if (args[i] == nullptr || !args[i]->isTensor()) {
            return ::executorch::runtime::Error::InvalidArgument;
        }
        const auto &t = args[i]->toTensor();
        views[i].data = (i < static_cast<size_t>(bh->num_inputs))
                            ? const_cast<void *>(t.const_data_ptr())
                            : t.mutable_data_ptr();
        views[i].dtype  = map_et_scalar_type(t.scalar_type());
        views[i].layout = LITENPU_IO_LAYOUT_LOGICAL;
        const ssize_t ndim = t.dim();
        if (ndim < 0 || static_cast<uint32_t>(ndim) > LITENPU_TENSOR_MAX_DIMS) {
            return ::executorch::runtime::Error::InvalidArgument;
        }
        views[i].ndim = static_cast<uint32_t>(ndim);
        const int64_t elem_b = static_cast<int64_t>(t.element_size());
        const auto sizes = t.sizes();
        if (views[i].ndim > 0u && sizes.data() == nullptr) {
            return ::executorch::runtime::Error::InvalidArgument;
        }
        for (uint32_t d = 0u; d < views[i].ndim; ++d) {
            views[i].shape[d] = (d < sizes.size()) ? static_cast<int64_t>(sizes[d]) : 0;
        }
#ifndef USE_ATEN_LIB
        /* Guard ArrayRef::ET_DCHECK(Data != nullptr) when TensorImpl omits layout metadata. */
        const bool can_read_strides =
            (t.unsafeGetTensorImpl() != nullptr) && t.unsafeGetTensorImpl()->has_layout_metadata();
#else
        const bool can_read_strides = true;
#endif
        if (can_read_strides) {
            const auto strides = t.strides();
            if (strides.data() != nullptr) {
                for (uint32_t d = 0u; d < views[i].ndim && d < strides.size(); ++d) {
                    views[i].byte_strides[d] = static_cast<int64_t>(strides[d]) * elem_b;
                }
            }
        }
    }
    EValueSpan span{views.data(), views.size()};
    return (impl_.execute(bh, span) == LITENPU_OK)
               ? ::executorch::runtime::Error::Ok
               : ::executorch::runtime::Error::Internal;
}

void LiteNPUETBackend::destroy(::executorch::runtime::DelegateHandle *handle) const
{
    impl_.destroy(static_cast<BackendHandle *>(handle));
}
#endif

} // namespace executorch
} // namespace litenpu

#ifdef EXECUTORCH_HEADER_AVAILABLE
extern "C" int litenpu_et_register_backend(void)
{
    return litenpu::executorch::detail::register_litenpu_et_backend_once();
}
#endif
