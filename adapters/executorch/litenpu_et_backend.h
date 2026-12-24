/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * C++17 ExecuTorch BackendInterface adapter (`litenpu::executorch::LiteNPUBackend`)
 * built only on the public `litenpu.h` immutable-model / `litenpu_context_t` C API.
 *
 * Concurrency model (ADR-0007 / ADR-0013):
 *   - one immutable `litenpu_model_t` (and its `litenpu_device_t`) is shared by the
 *     backend handle;
 *   - each calling thread lazily owns one private `litenpu_context_t` for this handle
 *     (created once per thread/handle and reused across requests; no context is shared
 *     concurrently and no framework session is created per execute);
 *   - `litenpu_context_t` remains caller-serialized with deterministic same-context
 *     `LITENPU_ERR_BUSY` semantics for in-flight async submissions.
 *
 * The handle mutex only protects last_error and the context registry; it is never held
 * across an inference execution. Successful calls clear an already-empty last_error
 * without taking the mutex (an atomic pending flag is checked first). Tensor views use
 * fixed stack buffers (bounded by `kMaxIoViews`) for the common arity; models with more
 * inputs/outputs get per-context, handle-owned view buffers sized from model IO metadata
 * when the context is created (at init for the primary context, lazily per calling
 * thread thereafter) and reused across executes, so no per-request O(IO) heap allocation
 * occurs.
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

/* Inline stack view capacity for the common per-side arity. Models with more inputs or
 * outputs on a side use per-context handle-owned buffers allocated once at context
 * creation from model IO metadata (never per execute). */
constexpr uint32_t kMaxIoViews = 16u;
/* Hard bound on retained per-handle execution contexts. Idle contexts are
 * reused across calling threads; excess thread churn cannot accumulate
 * unbounded contexts or per-context view buffers. */
constexpr uint32_t kMaxRetainedContexts = 8u;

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

/*
 * Adapter tensor view. Fields map 1:1 to the public `litenpu_tensor_view_t`:
 * `data` or (`bo`, `bo_offset`) backing storage, `layout` RAW/LOGICAL pass-through,
 * and `scale`/`zero_point` preserved for RAW quantized / INT32 views. The additive
 * `bo`/`bo_offset` fields are appended to preserve existing positional initialization.
 * Standalone callers control `layout` directly; the ExecuTorch framework wrapper
 * selects RAW for contiguous raw-shaped tensors matching the package RAW storage
 * geometry and for INT8/UINT8 logical-shaped channels-last tensors whose explicit
 * strides already match dense RAW physical order. FP32 channels-last remaps keep
 * that remapped raw shape with zero strides but emit `LITENPU_IO_LAYOUT_NHWC` so the
 * runtime suppresses legacy logical-shape auto-transpose while still linearly
 * quantizing/dequantizing. Dense logical/strided tensors keep LOGICAL.
 */
struct TensorView {
    void              *data{nullptr};
    ScalarType         dtype{ScalarType::Char};
    uint8_t            layout{LITENPU_IO_LAYOUT_RAW};
    uint32_t           ndim{0};
    int64_t            shape[LITENPU_TENSOR_MAX_DIMS]{0};
    int64_t            byte_strides[LITENPU_TENSOR_MAX_DIMS]{0};
    float              scale{0.0f};
    int32_t            zero_point{0};
    litenpu_bo_t      *bo{nullptr};
    uint64_t           bo_offset{0};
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

/* Per-context handle-owned conversion buffers. `in_views`/`out_views` are created only
 * when a side exceeds `kMaxIoViews`. Both are allocated once when the context is
 * created and freed with this record on handle destroy/context failure cleanup. */
struct ContextRecord {
    litenpu_context_t     *ctx{nullptr};
    litenpu_tensor_view_t *in_views{nullptr};
    litenpu_tensor_view_t *out_views{nullptr};
    /* Packed ownership/lease state: [31:8] owner token, [7:1] active call
     * lease count, [0] async request in flight. Fast-path execute acquires a
     * lease lock-free with a single 32-bit CAS so a record can never be
     * evicted/reused while a request is active. */
    uint32_t               state{0};
    /* Active async request handle id matching the record async bit. Set before
     * publishing the async bit on execute_async and cleared only when the matching
     * handle reaches a terminal outcome; mismatched/stale poll/wait/cancel calls
     * never release async eviction protection. Accessed with atomic builtins. */
    uint64_t               active_async_handle_id{0};
    uintptr_t              owner_thread_tag{0};

    ContextRecord() noexcept = default;
    ~ContextRecord() noexcept
    {
        delete[] in_views;
        delete[] out_views;
    }

    ContextRecord(const ContextRecord &) = delete;
    ContextRecord &operator=(const ContextRecord &) = delete;
};

struct BackendHandle {
    litenpu_device_t *device{nullptr};
    litenpu_model_t  *model{nullptr};
    litenpu_fallback_policy_t fallback_policy{LITENPU_FALLBACK_DISABLED};
    litenpu_context_cfg_t context_cfg{};
    uint32_t            num_inputs{0};
    uint32_t            num_outputs{0};
    /* Immutable public model IO metadata cached once at init so the framework
     * wrapper can choose RAW vs LOGICAL tensor views without per-call queries. */
    litenpu_io_info_t  *in_infos{nullptr};
    litenpu_io_info_t  *out_infos{nullptr};
    /* Unique handle generation used by the per-thread context cache so a recycled
     * handle address can never alias a stale thread-cached context pointer. */
    uint32_t            handle_id{0};
    /* Monotonic per-handle 24-bit context token generator used by ThreadContextEntry. */
    uint32_t            next_context_token{1};
    /* Handle-owned registry of all execution contexts (and their view buffers) created
     * for this model. Destroyed only by LiteNPUBackend::destroy() after caller threads
     * have joined. */
    ContextRecord     **contexts{nullptr};
    uint32_t            num_contexts{0};
    uint32_t            context_cap{0};
    /* Retained for source/ABI compatibility; stats are returned to the caller and not
     * cached on the hot path. */
    litenpu_run_stats_t last_stats{};
    std::string         last_error;
    /* Word-sized atomic flag mirroring whether `last_error` is non-empty, allowing the
     * common success path to skip the handle mutex when no error is pending. */
    uint32_t            last_error_active{0};
    bool                auto_cpu_fallback_reported{false};
    /* Use pthread_mutex_t directly so RV32IMA musl builds stay libstdc++-free. */
    mutable pthread_mutex_t mu{};

    BackendHandle() noexcept
    {
        pthread_mutex_init(&mu, nullptr);
        last_error.reserve(256u);
    }

    ~BackendHandle() noexcept
    {
        delete[] in_infos;
        delete[] out_infos;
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

    /* Optional pure-HW async / batch entry points on the per-thread context. The async
     * handle is owned by the calling thread's context; poll/wait/cancel must be issued
     * from that same caller-serialized context (or callers use distinct contexts).
     * The record tracks the active async handle id and keeps eviction protection until
     * that matching request reaches a terminal outcome (completion/error/cancel/timeout
     * semantics preserved); wrong/stale handles return JOB_NOT_FOUND/BUSY without
     * clearing the in-flight protection. */
    int execute_async(
        BackendHandle          *handle,
        const EValueSpan       &args,
        litenpu_async_handle_t *async_handle_out) const;

    int execute_async(
        BackendHandle          *handle,
        const EValueSpan       &inputs,
        const EValueSpan       &outputs,
        litenpu_async_handle_t *async_handle_out) const;

    int poll(
        BackendHandle                *handle,
        litenpu_async_handle_t        async_handle) const;

    int wait(
        BackendHandle                *handle,
        litenpu_async_handle_t        async_handle,
        uint32_t                      timeout_ms,
        litenpu_run_stats_t          *stats_out = nullptr) const;

    int cancel(
        BackendHandle                *handle,
        litenpu_async_handle_t        async_handle) const;

    int execute_batch(
        BackendHandle               *handle,
        const litenpu_batch_item_t  *items,
        uint32_t                     num_items,
        uint32_t                     flags,
        litenpu_run_stats_t         *stats_out = nullptr) const;

    void destroy(BackendHandle *handle) const noexcept;

    /* Returns a per-thread snapshot copied under the handle mutex; the pointer stays
     * valid until the next call on the same thread (preserves the const char * API). */
    static const char *last_error(const BackendHandle *handle) noexcept;
    static uint32_t    num_inputs(const BackendHandle *handle) noexcept;
    static uint32_t    num_outputs(const BackendHandle *handle) noexcept;
    /* Read immutable model IO metadata through the adapter (uses cached handle
     * info when available, otherwise queries the immutable model). */
    int input_info(const BackendHandle *handle, uint32_t idx,
                   litenpu_io_info_t *out) const noexcept;
    int output_info(const BackendHandle *handle, uint32_t idx,
                    litenpu_io_info_t *out) const noexcept;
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
