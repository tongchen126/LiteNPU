/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * C++17 ExecuTorch BackendInterface adapter (`litenpu::executorch::LiteNPUBackend`)
 * built on the L4 `litenpu_delegate_*` / `litenpu_session_*` C API.
 * Compiles cleanly standalone or against upstream ExecuTorch headers when
 * `EXECUTORCH_HEADER_AVAILABLE` is defined.
 */

#ifndef LITENPU_ADAPTERS_ET_BACKEND_H
#define LITENPU_ADAPTERS_ET_BACKEND_H

#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <string>
#include <vector>

#include "litenpu.h"

#ifdef EXECUTORCH_HEADER_AVAILABLE
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/span.h>
#endif

namespace litenpu {
namespace executorch {

enum class ScalarType : uint8_t {
    Byte     = 0,  /* uint8 */
    Char     = 1,  /* int8 */
    Short    = 2,  /* int16 */
    Int      = 3,  /* int32 */
    Float    = 6,  /* float32 */
    Half     = 5,  /* float16 */
    BFloat16 = 15, /* bfloat16 */
    Unknown  = 255
};

struct TensorView {
    void              *data{nullptr};
    ScalarType         dtype{ScalarType::Char};
    uint8_t            layout{LITENPU_IO_LAYOUT_RAW};
    uint32_t           ndim{0};
    int64_t            shape[LITENPU_TENSOR_MAX_DIMS]{0};
    int64_t            byte_strides[LITENPU_TENSOR_MAX_DIMS]{0};
    float              scale{0.0f};
    int32_t            zero_point{0};
};

struct CompileSpec {
    std::string key;
    std::string value;
};

struct ProcessedBlob {
    const void *data{nullptr};
    size_t      size{0};
};

struct EValueSpan {
    TensorView *data{nullptr};
    size_t      count{0};

    TensorView       *begin() noexcept { return data; }
    TensorView       *end() noexcept { return data + count; }
    const TensorView *begin() const noexcept { return data; }
    const TensorView *end() const noexcept { return data + count; }
    TensorView       &operator[](size_t i) noexcept { return data[i]; }
    const TensorView &operator[](size_t i) const noexcept { return data[i]; }
    size_t            size() const noexcept { return count; }
    bool              empty() const noexcept { return count == 0; }
};

struct BackendHandle {
    litenpu_delegate_t *delegate{nullptr};
    uint32_t            num_inputs{0};
    uint32_t            num_outputs{0};
    litenpu_run_stats_t last_stats{};
    std::string         last_error;
    /* Use pthread_mutex_t directly so RV32IMA musl builds stay libstdc++-free. */
    mutable pthread_mutex_t mu{};

    BackendHandle() noexcept
    {
        pthread_mutex_init(&mu, nullptr);
        last_error.reserve(256u);
    }

    ~BackendHandle() noexcept
    {
        pthread_mutex_destroy(&mu);
    }

    BackendHandle(const BackendHandle &) = delete;
    BackendHandle &operator=(const BackendHandle &) = delete;
    BackendHandle(BackendHandle &&) = delete;
    BackendHandle &operator=(BackendHandle &&) = delete;
};

class LiteNPUBackend {
public:
    LiteNPUBackend() = default;
    ~LiteNPUBackend() = default;

    bool is_available() const noexcept;

    int init(
        const ProcessedBlob            &processed,
        const std::vector<CompileSpec> &compile_specs,
        BackendHandle                 **handle_out) const;

    int init(
        const void                *blob,
        size_t                     blob_bytes,
        const char                *device_uri,
        litenpu_fallback_policy_t  fallback_policy,
        BackendHandle            **handle_out) const;

    int execute(
        BackendHandle       *handle,
        const EValueSpan    &args,
        litenpu_run_stats_t *stats_out = nullptr) const;

    int execute(
        BackendHandle       *handle,
        const EValueSpan    &inputs,
        const EValueSpan    &outputs,
        litenpu_run_stats_t *stats_out = nullptr) const;

    void destroy(BackendHandle *handle) const noexcept;

    static const char *last_error(const BackendHandle *handle) noexcept;
    static uint32_t    num_inputs(const BackendHandle *handle) noexcept;
    static uint32_t    num_outputs(const BackendHandle *handle) noexcept;
};

#ifdef EXECUTORCH_HEADER_AVAILABLE
class LiteNPUETBackend final : public ::executorch::runtime::BackendInterface {
public:
    bool is_available() const override;

    ::executorch::runtime::Result<::executorch::runtime::DelegateHandle *> init(
        ::executorch::runtime::BackendInitContext &context,
        ::executorch::runtime::FreeableBuffer *processed,
        ::executorch::runtime::ArrayRef<::executorch::runtime::CompileSpec> compile_specs) const override;

    ::executorch::runtime::Error execute(
        ::executorch::runtime::BackendExecutionContext &context,
        ::executorch::runtime::DelegateHandle *handle,
        ::executorch::runtime::Span<::executorch::runtime::EValue *> args) const override;

    void destroy(::executorch::runtime::DelegateHandle *handle) const override;

private:
    LiteNPUBackend impl_;
};
#endif

} // namespace executorch
} // namespace litenpu

#ifdef EXECUTORCH_HEADER_AVAILABLE
extern "C" int litenpu_et_register_backend(void);
#endif

#endif /* LITENPU_ADAPTERS_ET_BACKEND_H */
