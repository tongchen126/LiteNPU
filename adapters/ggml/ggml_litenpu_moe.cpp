/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Stage 6 WP6B: Per-device Host-Backed `LiteNPU<i>_MoE` BufferType,
 * `GGML_OP_MUL_MAT_ID` Heterogeneous Decode/Prefill Engine, and WP6A
 * MoE Slab Cache Integration.
 *
 * Architectural & Coupling Invariants:
 *   - Includes ONLY public `litenpu.h` (via `ggml_litenpu_internal.h`),
 *     `adapters/common/{litenpu_w4_repack,litenpu_ggml_quant_simd,litenpu_moe_cache}.h`,
 *     upstream `ggml` headers, and standard C++17 / POSIX headers.
 *   - ZERO global mutable singleton state: every `LiteNPU<i>` owns an
 *     independent `ggml_litenpu_moe_ctx` instance encapsulating its Host-backed
 *     `LiteNPU<i>_MoE` buffer type, companion `ACCEL` carrier device (for native
 *     upstream `llama.cpp -ot "exps=LiteNPU<i>_MoE"` discovery), WP6A
 *     `litenpu_moe_cache_t*`, external-weight M-tier templates, and telemetry.
 *   - Dynamic VRAM sizing (`256 MiB` -> `64 GiB+`, zero hardcoded capacities)
 *     via WP6A `litenpu_moe_cache_create()` (`litenpu_get_hw_info()` /
 *     `litenpu_get_device_info()` / `litenpu_bo_alloc_caps()`).
 *   - Strictly 0 bytes of cold expert weights transferred over PCIe on the
 *     `M = 1` Decode hot path; Router `k_idx` output order is strictly preserved.
 */

#include "ggml_litenpu_internal.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <unordered_set>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif
#if defined(__linux__)
#include <link.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    if (a <= 1ULL) {
        return v;
    }
    const uint64_t rem = v % a;
    return (rem == 0ULL) ? v : (v + (a - rem));
}

static void write_le32(uint8_t *p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static uint8_t ceil_log2_u64(uint64_t v) noexcept {
    if (v <= 1ULL) {
        return 0u;
    }
    uint8_t bits = 0u;
    uint64_t x = v - 1ULL;
    while (x > 0ULL) {
        x >>= 1;
        ++bits;
    }
    return bits;
}

static uint8_t compute_int8_fallback_rshift(uint32_t k, uint8_t w_dtype) noexcept {
    uint64_t max_acc = 1ULL;
    if (w_dtype == LITENPU_DTYPE_INT4 || w_dtype == LITENPU_DTYPE_UINT4) {
        const uint32_t gcap = litenpu_repack_w4_gmult_cap_worstcase(k, 8u);
        max_acc = static_cast<uint64_t>(k) * 127ULL * 8ULL * std::max<uint32_t>(1u, gcap);
    } else {
        max_acc = static_cast<uint64_t>(k) * 127ULL * 127ULL;
    }
    const uint64_t ratio = (max_acc + 63ULL) / 64ULL;
    const uint8_t sh = ceil_log2_u64(ratio);
    return (sh > 31u) ? 31u : sh;
}

static bool env_double(const char *name, double *out) noexcept {
    const char *s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    char *endp = nullptr;
    const double v = std::strtod(s, &endp);
    if (endp == s || !std::isfinite(v) || v < 0.0) {
        return false;
    }
    *out = v;
    return true;
}

static bool env_u64(const char *name, uint64_t *out) noexcept {
    const char *s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    char *endp = nullptr;
    const unsigned long long v = std::strtoull(s, &endp, 10);
    if (endp == s) {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

static bool env_bool(const char *name, bool default_val) noexcept {
    const char *s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return default_val;
    }
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0) {
        return false;
    }
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0) {
        return true;
    }
    return default_val;
}

static float dot_f32_simd(const float *a, const float *b, uint32_t k) noexcept {
    uint32_t i = 0u;
    float sum = 0.0f;

#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= k; i += 16u) {
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u)));
#endif
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= k; i += 8u) {
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
#endif
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    sum = _mm_cvtss_f32(s1);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4u <= k; i += 4u) {
        s0 += a[i + 0u] * b[i + 0u];
        s1 += a[i + 1u] * b[i + 1u];
        s2 += a[i + 2u] * b[i + 2u];
        s3 += a[i + 3u] * b[i + 3u];
    }
    sum = (s0 + s1) + (s2 + s3);
#endif
    for (; i < k; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline ggml_backend_buffer_t resolve_tensor_buffer(
    const struct ggml_tensor *t) noexcept
{
    if (t == nullptr) {
        return nullptr;
    }
    if (t->buffer != nullptr) {
        return t->buffer;
    }
    const struct ggml_tensor *base = t;
    while (base->view_src != nullptr) {
        base = base->view_src;
    }
    return base->buffer;
}

static void fill_tensor_view_from_io(
    litenpu_tensor_view_t   *view,
    void                    *data,
    const litenpu_io_info_t &info)
{
    litenpu_tensor_view_init(view);
    view->data   = data;
    view->dtype  = info.dtype;
    view->layout = info.layout;
    view->ndim   = info.ndim;
    for (uint32_t d = 0u; d < info.ndim && d < 4u; ++d) {
        view->shape[d] = static_cast<int64_t>(info.shape[d]);
    }
}

/* Persistent Per-Device Lightweight Thread Pools (Zero Global Mutable State) ------------------- */

using get_type_traits_cpu_fn_t = const struct ggml_type_traits_cpu * (*)(enum ggml_type);

/* Leaf parallel-for pool exclusively for CPU expert jobs (never nests into itself). */
class moe_parallel_pool {
public:
    moe_parallel_pool() = default;
    ~moe_parallel_pool() { shutdown(); }

    moe_parallel_pool(const moe_parallel_pool &) = delete;
    moe_parallel_pool & operator=(const moe_parallel_pool &) = delete;

    template <typename Fn>
    void parallel_for(size_t count, uint32_t max_threads, Fn && fn) {
        if (count == 0u) {
            return;
        }
        const uint32_t target_threads = static_cast<uint32_t>(
            std::min<size_t>(std::max<uint32_t>(1u, max_threads), count));
        if (target_threads <= 1u) {
            for (size_t i = 0u; i < count; ++i) {
                fn(i);
            }
            return;
        }

        const uint32_t want_workers = target_threads - 1u;
        ensure_workers(want_workers);

        auto dispatch = [&](size_t idx) { fn(idx); };
        using FnType = decltype(dispatch);
        auto thunk = [](void *ctx, size_t idx) {
            (*static_cast<FnType *>(ctx))(idx);
        };

        const uint32_t use_workers = static_cast<uint32_t>(
            std::min<size_t>(want_workers, workers_.size()));
        if (use_workers == 0u) {
            for (size_t i = 0u; i < count; ++i) {
                dispatch(i);
            }
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_      = thunk;
            task_ctx_     = &dispatch;
            task_count_   = count;
            next_idx_.store(0u, std::memory_order_relaxed);
            active_limit_ = use_workers;
            remaining_    = use_workers;
            ++gen_;
        }
        cv_work_.notify_all();

        /* Caller participates immediately alongside persistent pool workers. */
        while (true) {
            const size_t idx = next_idx_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) {
                break;
            }
            dispatch(idx);
        }

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_ == 0u; });
        task_fn_  = nullptr;
        task_ctx_ = nullptr;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ && workers_.empty()) {
                return;
            }
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
        workers_.clear();
    }

private:
    void ensure_workers(uint32_t want_workers) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || workers_.size() >= want_workers) {
            return;
        }
        const uint64_t start_gen = gen_;
        while (workers_.size() < want_workers) {
            const uint32_t wid = static_cast<uint32_t>(workers_.size());
            workers_.emplace_back([this, wid, start_gen]() { worker_loop(wid, start_gen); });
        }
    }

    void worker_loop(uint32_t wid, uint64_t my_gen) {
        while (true) {
            void (*fn)(void *, size_t) = nullptr;
            void *ctx = nullptr;
            size_t count = 0u;
            bool participated = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) {
                    return;
                }
                my_gen = gen_;
                if (wid < active_limit_) {
                    fn = task_fn_;
                    ctx = task_ctx_;
                    count = task_count_;
                    participated = true;
                }
            }
            if (participated && fn != nullptr) {
                while (true) {
                    const size_t idx = next_idx_.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= count) {
                        break;
                    }
                    fn(ctx, idx);
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0u) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex               mu_;
    std::condition_variable  cv_work_;
    std::condition_variable  cv_done_;
    std::vector<std::thread> workers_;
    bool                     stop_ = false;
    uint64_t                 gen_ = 0u;
    uint32_t                 active_limit_ = 0u;
    uint32_t                 remaining_ = 0u;
    void                   (*task_fn_)(void *, size_t) = nullptr;
    void                    *task_ctx_ = nullptr;
    size_t                   task_count_ = 0u;
    std::atomic<size_t>      next_idx_{ 0u };
};

/* Stack-allocated waiter for `moe_async_pool` (zero heap allocs per submission). */
struct moe_async_task {
    void                  (*fn)(void *) = nullptr;
    void                   *ctx = nullptr;
    /* 0 = running, 1 = waiter sleeping on cv, 2 = done (worker finished touching task). */
    std::atomic<uint32_t>   state{ 2u };
    std::mutex              done_mu;
    std::condition_variable done_cv;
    bool                    notified = false;
    bool                    submitted = false;

    void signal_done() {
        const uint32_t prev = state.exchange(2u, std::memory_order_acq_rel);
        if (prev == 1u) {
            std::lock_guard<std::mutex> dlk(done_mu);
            notified = true;
            done_cv.notify_one();
        }
    }

    void wait() {
        if (!submitted) {
            return;
        }
        for (uint32_t spin = 0u; spin < 4096u; ++spin) {
            if (state.load(std::memory_order_acquire) == 2u) {
                submitted = false;
                return;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
            __asm__ volatile("yield" ::: "memory");
#endif
        }
        std::unique_lock<std::mutex> lk(done_mu);
        uint32_t expected = 0u;
        if (state.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
            done_cv.wait(lk, [&]() { return notified; });
        }
        submitted = false;
    }

    ~moe_async_task() {
        wait();
    }
};

/* Dedicated async task pool for NPU shard dispatch, NPU||CPU overlap, and Ping-Pong staging.
 * Sized to `>= num_shards + 1` workers so outer overlap + inner shard dispatch + Ping-Pong
 * staging can never exhaust workers or deadlock. Uses brief spin-then-sleep to avoid
 * ~45 us kernel futex wakeup latency between consecutive decode projections. */
class moe_async_pool {
public:
    moe_async_pool() = default;
    ~moe_async_pool() { shutdown(); }

    moe_async_pool(const moe_async_pool &) = delete;
    moe_async_pool & operator=(const moe_async_pool &) = delete;

    void ensure_workers(uint32_t min_workers) {
        if (worker_count_.load(std::memory_order_acquire) >= min_workers) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || workers_.size() >= min_workers) {
            return;
        }
        while (workers_.size() < min_workers) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
        worker_count_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    }

    template <typename Fn>
    void submit(moe_async_task & task, Fn & fn) {
        task.fn = [](void *p) { (*static_cast<Fn *>(p))(); };
        task.ctx = &fn;
        task.notified = false;
        task.state.store(0u, std::memory_order_relaxed);
        task.submitted = true;
        bool run_inline = false;
        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ || workers_.empty()) {
                run_inline = true;
            } else {
                queue_.push_back(&task);
                pending_count_.fetch_add(1u, std::memory_order_release);
                need_notify = (sleeping_workers_ > 0u);
            }
        }
        if (run_inline) {
            fn();
            task.submitted = false;
            task.state.store(2u, std::memory_order_release);
            return;
        }
        if (need_notify) {
            cv_.notify_one();
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ && workers_.empty()) {
                return;
            }
            stop_ = true;
            stop_flag_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
        workers_.clear();
        queue_.clear();
        worker_count_.store(0u, std::memory_order_release);
    }

private:
    void worker_loop() {
        while (true) {
            moe_async_task *task = nullptr;
            for (uint32_t spin = 0u; spin < 32768u; ++spin) {
                if (pending_count_.load(std::memory_order_acquire) > 0u ||
                    stop_flag_.load(std::memory_order_acquire)) {
                    break;
                }
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
                __asm__ volatile("yield" ::: "memory");
#endif
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (!stop_ && queue_.empty()) {
                    ++sleeping_workers_;
                    cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                    --sleeping_workers_;
                }
                if (stop_ && queue_.empty()) {
                    return;
                }
                task = queue_.front();
                queue_.pop_front();
                pending_count_.fetch_sub(1u, std::memory_order_relaxed);
            }
            if (task != nullptr) {
                if (task->fn != nullptr) {
                    task->fn(task->ctx);
                }
                task->signal_done();
            }
        }
    }

    std::mutex                   mu_;
    std::condition_variable      cv_;
    std::deque<moe_async_task *> queue_;
    std::vector<std::thread>     workers_;
    std::atomic<uint32_t>        worker_count_{ 0u };
    std::atomic<uint32_t>        pending_count_{ 0u };
    std::atomic<bool>            stop_flag_{ false };
    uint32_t                     sleeping_workers_ = 0u;
    bool                         stop_ = false;
};

#if defined(__linux__)
struct ggml_cpu_dl_search {
    void                     *handle = nullptr;
    get_type_traits_cpu_fn_t  fn = nullptr;
};

static int ggml_cpu_phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    auto *st = static_cast<ggml_cpu_dl_search *>(data);
    if (st->fn != nullptr || info == nullptr || info->dlpi_name == nullptr || info->dlpi_name[0] == '\0') {
        return 0;
    }
    const char *slash = std::strrchr(info->dlpi_name, '/');
    const char *base = (slash != nullptr) ? (slash + 1) : info->dlpi_name;
    if (std::strncmp(base, "libggml-cpu", 11u) != 0) {
        return 0;
    }
    void *h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    if (h == nullptr) {
        return 0;
    }
    void *sym = dlsym(h, "ggml_get_type_traits_cpu");
    if (sym != nullptr) {
        st->handle = h;
        st->fn = reinterpret_cast<get_type_traits_cpu_fn_t>(sym);
        return 1;
    }
    dlclose(h);
    return 0;
}
#endif

/* Registered 3D MoE Expert Tensor Metadata ----------------------------------------------------- */

struct moe_tensor_desc {
    const void                 *host_data = nullptr;
    ggml_backend_buffer_t       owner_buffer = nullptr;
    uint32_t                    layer_id = 0u;
    enum ggml_type              ggml_wtype = GGML_TYPE_Q4_0;
    litenpu_gguf_qtype_t        qtype = LITENPU_GGUF_QTYPE_Q4_0;
    uint32_t                    k = 0u;
    uint32_t                    n = 0u;
    uint32_t                    n_experts = 0u;
    size_t                      nb1 = 0u; /* row stride in bytes */
    size_t                      nb2 = 0u; /* expert slice stride in bytes */
    uint32_t                    group_size = 0u;
    uint32_t                    num_groups = 0u;
    uint8_t                     w_dtype = 0u;
    uint8_t                     out_dtype = 0u;
    bool                        needs_subblock_bias = false;
    uint32_t                    num_shards = 1u;
    litenpu_repack_geom_t       geom{};
    litenpu_repack_shard_info_t shards[GGML_LITENPU_MAX_SHARDS]{};
    uint64_t                    shard_offsets[GGML_LITENPU_MAX_SHARDS]{};
    uint64_t                    slot_bytes = 0ULL;
};

/* External-Weight M-Tier Template Cache Entry -------------------------------------------------- */

struct moe_template_key {
    uint32_t k;
    uint32_t n_shard;
    uint8_t  w_dtype;
    uint16_t group_size;
    uint8_t  out_dtype;
    uint32_t tier_m;
    uint32_t preferred_core;

    bool operator==(const moe_template_key & o) const noexcept {
        return k == o.k &&
               n_shard == o.n_shard &&
               w_dtype == o.w_dtype &&
               group_size == o.group_size &&
               out_dtype == o.out_dtype &&
               tier_m == o.tier_m &&
               preferred_core == o.preferred_core;
    }
};

struct moe_template_key_hash {
    size_t operator()(const moe_template_key & k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.k);
        mix(k.n_shard);
        mix(k.w_dtype);
        mix(k.group_size);
        mix(k.out_dtype);
        mix(k.tier_m);
        mix(k.preferred_core);
        return static_cast<size_t>(h);
    }
};

struct moe_template_donor_key {
    uint32_t k;
    uint32_t n_shard;
    uint8_t  w_dtype;
    uint16_t group_size;
    uint8_t  out_dtype;

    bool operator==(const moe_template_donor_key & o) const noexcept {
        return k == o.k &&
               n_shard == o.n_shard &&
               w_dtype == o.w_dtype &&
               group_size == o.group_size &&
               out_dtype == o.out_dtype;
    }
};

struct moe_template_donor_key_hash {
    size_t operator()(const moe_template_donor_key & k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.k);
        mix(k.n_shard);
        mix(k.w_dtype);
        mix(k.group_size);
        mix(k.out_dtype);
        return static_cast<size_t>(h);
    }
};

struct moe_template_entry {
    litenpu_model_t   *model = nullptr;
    litenpu_context_t *ctx = nullptr;
    litenpu_io_info_t  in_info{};
    litenpu_io_info_t  out_info{};
    uint8_t            int8_fallback_rshift = 0u;
    bool               is_donor = false;

    ~moe_template_entry() {
        if (ctx != nullptr) {
            litenpu_context_destroy(ctx);
            ctx = nullptr;
        }
        if (model != nullptr) {
            litenpu_model_destroy(model);
            model = nullptr;
        }
    }
};

/* Per-Buffer Context for `LiteNPU<i>_MoE` Host-Backed Buffer ----------------------------------- */

struct ggml_litenpu_moe_buffer_ctx {
    ggml_litenpu_device_ctx *dev_ctx = nullptr;
    void                    *base_ptr = nullptr;
    size_t                   size = 0u;
};

} /* namespace */

/* Per-Device MoE Context (Strictly Instance-Isolated Inside `ggml_litenpu_device_ctx`) --------- */

struct ggml_litenpu_moe_ctx {
    ggml_litenpu_device_ctx *dev_ctx = nullptr;

    /* Registered 3D expert tensors owned by `LiteNPU<i>_MoE` buffers. */
    mutable std::mutex                                      tensors_mutex;
    std::vector<moe_tensor_desc>                            tensors;
    std::unordered_map<const void *, uint32_t>              data_to_layer;
    bool                                                    cache_dirty = true;
    bool                                                    cache_disabled_zero_budget = false;

    /* WP6A MoE Slab Cache (lazily created once expert tensors are registered). */
    litenpu_moe_cache_t                                    *cache = nullptr;
    litenpu_moe_cache_info_t                                cache_info{};
    bool                                                    has_saved_cache_snapshot = false;
    litenpu_moe_cache_info_t                                saved_cache_info{};
    litenpu_moe_cache_stats_t                               saved_cache_stats{};

    /* External-weight (`has_external_weights=1`) M-tier GEMM templates.
     * Slot-1 dummy weight BO is shared across M-tiers & equal-sized shards via
     * `litenpu_model_load_buffer_shared()` using `donor_models`. */
    std::mutex                                              tmpl_mutex;
    std::unordered_map<moe_template_key,
                       std::unique_ptr<moe_template_entry>,
                       moe_template_key_hash>               templates;
    std::unordered_map<moe_template_donor_key,
                       litenpu_model_t *,
                       moe_template_donor_key_hash>         donor_models;

    /* Per-device execution config & telemetry (zero global state). */
    double                                                  bw_npu_gbps = 5.0;
    double                                                  bw_cpu_gbps = 30.0;
    uint32_t                                                cpu_threads = 4u;
    bool                                                    print_stats_on_destroy = false;

    /* Persistent per-device thread pools & dynamic `ggml-cpu` vec_dot resolver (zero globals). */
    moe_parallel_pool                                       cpu_pool;
    moe_async_pool                                          async_pool;
    std::mutex                                              cpu_traits_mutex;
    void                                                   *ggml_cpu_dl_handle = nullptr;
    get_type_traits_cpu_fn_t                                get_type_traits_cpu_fn = nullptr;
    bool                                                    ggml_cpu_probed = false;

    /* Reusable per-device scratch buffers (serialized by `dev_ctx->exec_mutex`). */
    std::vector<uint8_t>                                    cpu_qx_scratch;
    std::vector<int32_t>                                    batch_y_i32[GGML_LITENPU_MAX_SHARDS];
    std::vector<int8_t>                                     batch_y_i8[GGML_LITENPU_MAX_SHARDS];
    std::vector<litenpu_tensor_view_t>                      batch_in_views[GGML_LITENPU_MAX_SHARDS];
    std::vector<litenpu_tensor_view_t>                      batch_out_views[GGML_LITENPU_MAX_SHARDS];
    std::vector<litenpu_batch_item_ext_t>                   batch_ext_items[GGML_LITENPU_MAX_SHARDS];

    mutable std::mutex                                      stats_mutex;
    uint64_t                                                vram_peak_bytes = 0ULL;
    uint64_t                                                decode_npu_experts = 0ULL;
    uint64_t                                                decode_cpu_experts = 0ULL;
    uint64_t                                                decode_pcie_weight_bytes = 0ULL;
    uint32_t                                                last_k_npu_cap = 0u;

    explicit ggml_litenpu_moe_ctx(ggml_litenpu_device_ctx *d)
        : dev_ctx(d)
    {
        /* Dynamically estimate aggregate NPU memory bandwidth from hardware capabilities. */
        double est_npu_bw = 5.0;
        if (d != nullptr) {
            const uint64_t dma_b = (d->hw_info.dma_bytes > 0u) ? d->hw_info.dma_bytes : 16u;
            const uint64_t cores = (d->hw_info.num_cores > 0u) ? d->hw_info.num_cores : 1u;
            const uint64_t clk = (d->hw_info.npu_clk_hz > 0u)
                                     ? d->hw_info.npu_clk_hz
                                     : ((d->hw_info.sys_clk_hz > 0u) ? d->hw_info.sys_clk_hz : 200000000ULL);
            const double raw_gbps =
                (static_cast<double>(dma_b) * static_cast<double>(clk) * static_cast<double>(cores)) / 1.0e9;
            if (raw_gbps > 0.5) {
                est_npu_bw = raw_gbps * 0.75; /* conservative effective DRAM efficiency */
            }
        }
        bw_npu_gbps = est_npu_bw;
        bw_cpu_gbps = 30.0;

        double ov = 0.0;
        if (env_double("LITENPU_MOE_BW_NPU_GBPS", &ov) && ov > 0.0) {
            bw_npu_gbps = ov;
        }
        if (env_double("LITENPU_MOE_BW_CPU_GBPS", &ov) && ov > 0.0) {
            bw_cpu_gbps = ov;
        }

        const unsigned hw_t = std::thread::hardware_concurrency();
        cpu_threads = std::max<uint32_t>(1u, std::min<uint32_t>(hw_t > 0u ? hw_t : 4u, 8u));
        uint64_t ct = 0ULL;
        if (env_u64("LITENPU_MOE_CPU_THREADS", &ct) && ct > 0ULL) {
            cpu_threads = static_cast<uint32_t>(std::min<uint64_t>(ct, 32ULL));
        }

        print_stats_on_destroy = env_bool("LITENPU_MOE_STATS", false);
    }

    ~ggml_litenpu_moe_ctx() {
        if (print_stats_on_destroy && dev_ctx != nullptr) {
            ggml_litenpu_moe_telemetry tel{};
            fill_telemetry(&tel);
            const double hit_rate = (tel.decode_lookups > 0ULL)
                                        ? (100.0 * static_cast<double>(tel.decode_hits) /
                                           static_cast<double>(tel.decode_lookups))
                                        : 0.0;
            std::fprintf(stderr,
                         "[ggml-litenpu] %s MoE stats: slots=%u (per_layer=%u, pp=%u) "
                         "decode_hits=%llu/%llu (%.1f%%) npu_exp=%llu cpu_exp=%llu "
                         "decode_pcie_bytes=%llu prefill_hits=%llu/%llu pp_loads=%llu "
                         "vram_peak=%.2f/%.2f MiB failed_jobs=%llu\n",
                         dev_ctx->moe_name.c_str(),
                         tel.total_slots,
                         tel.decode_slots_per_layer,
                         tel.ping_pong_slots,
                         static_cast<unsigned long long>(tel.decode_hits),
                         static_cast<unsigned long long>(tel.decode_lookups),
                         hit_rate,
                         static_cast<unsigned long long>(tel.decode_npu_experts),
                         static_cast<unsigned long long>(tel.decode_cpu_experts),
                         static_cast<unsigned long long>(tel.decode_pcie_weight_bytes),
                         static_cast<unsigned long long>(tel.prefill_hits),
                         static_cast<unsigned long long>(tel.prefill_lookups),
                         static_cast<unsigned long long>(tel.ping_pong_loads),
                         static_cast<double>(tel.vram_peak_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(tel.vram_total_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(tel.failed_jobs));
        }
        async_pool.shutdown();
        cpu_pool.shutdown();
        destroy_cache();
        /* Destroy borrower templates before donor templates for deterministic teardown. */
        for (auto it = templates.begin(); it != templates.end(); ) {
            if (it->second != nullptr && !it->second->is_donor) {
                it = templates.erase(it);
            } else {
                ++it;
            }
        }
        donor_models.clear();
        templates.clear();
#if defined(__unix__) || defined(__APPLE__)
        if (ggml_cpu_dl_handle != nullptr) {
            dlclose(ggml_cpu_dl_handle);
            ggml_cpu_dl_handle = nullptr;
        }
#endif
        get_type_traits_cpu_fn = nullptr;
    }

    /* Lazily resolve `ggml_get_type_traits_cpu` from an already-loaded `libggml-cpu` in-process
     * (zero link-time dependency on `libggml-cpu.so`; falls back cleanly if unavailable). */
    const struct ggml_type_traits_cpu *resolve_cpu_type_traits(enum ggml_type type) {
        get_type_traits_cpu_fn_t fn = nullptr;
        {
            std::lock_guard<std::mutex> lk(cpu_traits_mutex);
            if (!ggml_cpu_probed) {
                ggml_cpu_probed = true;
#if defined(__unix__) || defined(__APPLE__)
                void *sym = dlsym(RTLD_DEFAULT, "ggml_get_type_traits_cpu");
                if (sym != nullptr) {
                    get_type_traits_cpu_fn = reinterpret_cast<get_type_traits_cpu_fn_t>(sym);
                }
#if defined(__linux__)
                if (get_type_traits_cpu_fn == nullptr) {
                    ggml_cpu_dl_search search{};
                    (void)dl_iterate_phdr(ggml_cpu_phdr_cb, &search);
                    if (search.fn != nullptr) {
                        ggml_cpu_dl_handle     = search.handle;
                        get_type_traits_cpu_fn = search.fn;
                    }
                }
#endif
#endif
            }
            fn = get_type_traits_cpu_fn;
        }
        return (fn != nullptr) ? fn(type) : nullptr;
    }

    void destroy_cache() {
        if (cache != nullptr) {
            litenpu_moe_cache_info_t ci{};
            litenpu_moe_cache_stats_t cs{};
            const bool got_ci = (litenpu_moe_cache_get_info(cache, &ci) == LITENPU_OK);
            const bool got_cs = (litenpu_moe_cache_get_stats(cache, &cs) == LITENPU_OK);
            if (got_ci || got_cs) {
                std::lock_guard<std::mutex> lk(stats_mutex);
                if (got_ci) {
                    saved_cache_info = ci;
                }
                if (got_cs) {
                    saved_cache_stats.decode_lookups          += cs.decode_lookups;
                    saved_cache_stats.decode_hits             += cs.decode_hits;
                    saved_cache_stats.decode_misses           += cs.decode_misses;
                    saved_cache_stats.prefill_lookups         += cs.prefill_lookups;
                    saved_cache_stats.prefill_hits            += cs.prefill_hits;
                    saved_cache_stats.prefill_loads           += cs.prefill_loads;
                    saved_cache_stats.ping_pong_loads         += cs.ping_pong_loads;
                    saved_cache_stats.bg_promotions_enqueued  += cs.bg_promotions_enqueued;
                    saved_cache_stats.bg_promotions_completed += cs.bg_promotions_completed;
                    saved_cache_stats.evictions               += cs.evictions;
                }
                has_saved_cache_snapshot = true;
            }
            litenpu_moe_cache_destroy(cache);
            cache = nullptr;
        }
        std::memset(&cache_info, 0, sizeof(cache_info));
        cache_dirty = true;
        cache_disabled_zero_budget = false;
    }

    void sample_vram_peak() {
        if (dev_ctx == nullptr || dev_ctx->dev == nullptr) {
            return;
        }
        litenpu_device_info_t dinfo{};
        if (litenpu_get_device_info(dev_ctx->dev, &dinfo) == LITENPU_OK) {
            const uint64_t total = (dinfo.mem_total_bytes > 0ULL)
                                       ? dinfo.mem_total_bytes
                                       : dev_ctx->hw_info.vram_bytes;
            const uint64_t used = (total >= dinfo.mem_free_bytes)
                                      ? (total - dinfo.mem_free_bytes)
                                      : 0ULL;
            std::lock_guard<std::mutex> lk(stats_mutex);
            if (used > vram_peak_bytes) {
                vram_peak_bytes = used;
            }
        }
    }

    void fill_telemetry(ggml_litenpu_moe_telemetry *out) const {
        if (out == nullptr) {
            return;
        }
        std::memset(out, 0, sizeof(*out));
        out->struct_size = sizeof(*out);

        if (dev_ctx != nullptr && dev_ctx->dev != nullptr) {
            out->vram_total_bytes = (dev_ctx->hw_info.mem_total_bytes > 0ULL)
                                        ? dev_ctx->hw_info.mem_total_bytes
                                        : dev_ctx->hw_info.vram_bytes;
            litenpu_device_stats_t dstats{};
            if (litenpu_get_device_stats(dev_ctx->dev, &dstats) == LITENPU_OK) {
                out->failed_jobs = dstats.failed_jobs;
            }
            litenpu_device_info_t dinfo{};
            if (litenpu_get_device_info(dev_ctx->dev, &dinfo) == LITENPU_OK) {
                if (dinfo.mem_total_bytes > 0ULL) {
                    out->vram_total_bytes = dinfo.mem_total_bytes;
                }
                const uint64_t used = (out->vram_total_bytes >= dinfo.mem_free_bytes)
                                          ? (out->vram_total_bytes - dinfo.mem_free_bytes)
                                          : 0ULL;
                if (used > out->vram_peak_bytes) {
                    out->vram_peak_bytes = used;
                }
            }
        }

        bool snap_valid = false;
        litenpu_moe_cache_info_t snap_info{};
        litenpu_moe_cache_stats_t snap_stats{};
        {
            std::lock_guard<std::mutex> lk(stats_mutex);
            if (vram_peak_bytes > out->vram_peak_bytes) {
                out->vram_peak_bytes = vram_peak_bytes;
            }
            out->decode_npu_experts       = decode_npu_experts;
            out->decode_cpu_experts       = decode_cpu_experts;
            out->decode_pcie_weight_bytes = decode_pcie_weight_bytes;
            out->last_k_npu_cap           = last_k_npu_cap;
            snap_valid                    = has_saved_cache_snapshot;
            snap_info                     = saved_cache_info;
            snap_stats                    = saved_cache_stats;
        }

        if (cache != nullptr) {
            litenpu_moe_cache_info_t ci{};
            litenpu_moe_cache_stats_t cs{};
            if (litenpu_moe_cache_get_info(cache, &ci) == LITENPU_OK) {
                out->sched_mode             = static_cast<uint32_t>(ci.sched_mode);
                out->total_slots            = ci.total_slots;
                out->decode_slots_per_layer = ci.decode_slots_per_layer;
                out->ping_pong_slots        = ci.ping_pong_slots;
                out->allocated_slab_bytes   = ci.allocated_slab_bytes;
                out->ping_pong_bytes        = ci.ping_pong_bytes;
                if (ci.vram_total_bytes > 0ULL) {
                    out->vram_total_bytes = ci.vram_total_bytes;
                }
            }
            if (litenpu_moe_cache_get_stats(cache, &cs) == LITENPU_OK) {
                out->decode_lookups          = snap_stats.decode_lookups + cs.decode_lookups;
                out->decode_hits             = snap_stats.decode_hits + cs.decode_hits;
                out->decode_misses           = snap_stats.decode_misses + cs.decode_misses;
                out->prefill_lookups         = snap_stats.prefill_lookups + cs.prefill_lookups;
                out->prefill_hits            = snap_stats.prefill_hits + cs.prefill_hits;
                out->prefill_loads           = snap_stats.prefill_loads + cs.prefill_loads;
                out->ping_pong_loads         = snap_stats.ping_pong_loads + cs.ping_pong_loads;
                out->bg_promotions_enqueued  = snap_stats.bg_promotions_enqueued + cs.bg_promotions_enqueued;
                out->bg_promotions_completed = snap_stats.bg_promotions_completed + cs.bg_promotions_completed;
                out->evictions               = snap_stats.evictions + cs.evictions;
            }
        } else if (snap_valid) {
            out->sched_mode              = static_cast<uint32_t>(snap_info.sched_mode);
            out->total_slots             = snap_info.total_slots;
            out->decode_slots_per_layer  = snap_info.decode_slots_per_layer;
            out->ping_pong_slots         = snap_info.ping_pong_slots;
            out->allocated_slab_bytes    = snap_info.allocated_slab_bytes;
            out->ping_pong_bytes         = snap_info.ping_pong_bytes;
            if (snap_info.vram_total_bytes > 0ULL) {
                out->vram_total_bytes = snap_info.vram_total_bytes;
            }
            out->decode_lookups          = snap_stats.decode_lookups;
            out->decode_hits             = snap_stats.decode_hits;
            out->decode_misses           = snap_stats.decode_misses;
            out->prefill_lookups         = snap_stats.prefill_lookups;
            out->prefill_hits            = snap_stats.prefill_hits;
            out->prefill_loads           = snap_stats.prefill_loads;
            out->ping_pong_loads         = snap_stats.ping_pong_loads;
            out->bg_promotions_enqueued  = snap_stats.bg_promotions_enqueued;
            out->bg_promotions_completed = snap_stats.bg_promotions_completed;
            out->evictions               = snap_stats.evictions;
        }
    }

    /* Register (or look up) a 3D MoE expert weight tensor on `LiteNPU<i>_MoE`. */
    bool register_tensor(const struct ggml_tensor *tensor, uint32_t *layer_id_out) {
        if (dev_ctx == nullptr || tensor == nullptr || tensor->data == nullptr) {
            return false;
        }
        litenpu_gguf_qtype_t qtype = LITENPU_GGUF_QTYPE_Q4_0;
        if (!ggml_litenpu_is_supported_moe_weight_tensor(dev_ctx, tensor, &qtype)) {
            return false;
        }

        std::lock_guard<std::mutex> lk(tensors_mutex);
        auto it = data_to_layer.find(tensor->data);
        if (it != data_to_layer.end()) {
            const auto & existing = tensors[it->second];
            if (existing.k == static_cast<uint32_t>(tensor->ne[0]) &&
                existing.n == static_cast<uint32_t>(tensor->ne[1]) &&
                existing.n_experts == static_cast<uint32_t>(tensor->ne[2]) &&
                existing.qtype == qtype) {
                if (layer_id_out != nullptr) {
                    *layer_id_out = it->second;
                }
                return true;
            }
        }

        moe_tensor_desc desc{};
        desc.host_data           = tensor->data;
        desc.owner_buffer        = (tensor->view_src != nullptr) ? tensor->view_src->buffer : tensor->buffer;
        desc.ggml_wtype          = tensor->type;
        desc.qtype               = qtype;
        desc.k                   = static_cast<uint32_t>(tensor->ne[0]);
        desc.n                   = static_cast<uint32_t>(tensor->ne[1]);
        desc.n_experts           = static_cast<uint32_t>(tensor->ne[2]);
        desc.nb1                 = tensor->nb[1];
        desc.nb2                 = tensor->nb[2];
        desc.w_dtype             = litenpu_repack_target_w_dtype(qtype);
        desc.out_dtype           = dev_ctx->supports_int32_out
                                       ? static_cast<uint8_t>(LITENPU_DTYPE_INT32)
                                       : static_cast<uint8_t>(LITENPU_DTYPE_INT8);
        desc.needs_subblock_bias = litenpu_repack_needs_subblock_bias(qtype);

        litenpu_repack_geom_from_hw_info(&dev_ctx->hw_info, 0u, &desc.geom);
        desc.group_size = litenpu_repack_effective_group_size(qtype, &desc.geom);

        const uint32_t tile_n = (desc.geom.tile_n > 0u) ? desc.geom.tile_n : 16u;
        const uint32_t n_tiles = (desc.n + tile_n - 1u) / tile_n;
        const uint32_t num_cores = std::max<uint32_t>(1u, dev_ctx->hw_info.num_cores);
        desc.num_shards = 1u;
        if (num_cores >= 2u && n_tiles >= 2u) {
            desc.num_shards = std::min<uint32_t>(std::min<uint32_t>(num_cores, n_tiles), GGML_LITENPU_MAX_SHARDS);
        }

        if (litenpu_repack_plan_n_shards(
                qtype, desc.n, desc.k, &desc.geom, desc.num_shards, desc.shards) != LITENPU_OK) {
            return false;
        }
        desc.num_groups = desc.shards[0].num_groups;

        uint64_t off = 0ULL;
        const uint64_t align = std::max<uint64_t>(
            LITENPU_MOE_CACHE_ALIGN_BYTES, dev_ctx->bo_caps.min_align_bytes);
        for (uint32_t s = 0u; s < desc.num_shards; ++s) {
            desc.shard_offsets[s] = off;
            off = align_up_u64(off + static_cast<uint64_t>(desc.shards[s].packed_bytes), align);
        }
        desc.slot_bytes = off;

        uint32_t lid = 0u;
        if (it != data_to_layer.end()) {
            lid = it->second;
            desc.layer_id = lid;
            tensors[lid] = desc;
        } else {
            lid = static_cast<uint32_t>(tensors.size());
            desc.layer_id = lid;
            tensors.push_back(desc);
            data_to_layer[tensor->data] = lid;
        }
        cache_dirty = true;
        if (layer_id_out != nullptr) {
            *layer_id_out = lid;
        }
        return true;
    }

    void unregister_buffer(ggml_backend_buffer_t buffer) {
        if (buffer == nullptr) {
            return;
        }
        /* Stop background worker & destroy cache BEFORE the buffer's Host RAM is freed. */
        destroy_cache();
        std::lock_guard<std::mutex> lk(tensors_mutex);
        std::vector<moe_tensor_desc> kept;
        kept.reserve(tensors.size());
        data_to_layer.clear();
        for (auto & t : tensors) {
            if (t.owner_buffer != buffer) {
                t.layer_id = static_cast<uint32_t>(kept.size());
                data_to_layer[t.host_data] = t.layer_id;
                kept.push_back(t);
            }
        }
        tensors.swap(kept);
        cache_dirty = true;
    }

    bool copy_tensor_desc(uint32_t layer_id, moe_tensor_desc *out) const {
        std::lock_guard<std::mutex> lk(tensors_mutex);
        if (layer_id >= tensors.size()) {
            return false;
        }
        *out = tensors[layer_id];
        return true;
    }

    /* WP6A Repack Callback: converts `(layer_id, expert_id)` from Host GGUF -> sharded tile-packed. */
    static int repack_callback(
        void                    *user_ctx,
        uint32_t                 layer_id,
        uint32_t                 expert_id,
        void                    *dst_host_buf,
        uint64_t                 slot_stride,
        litenpu_moe_slot_meta_t *meta_inout)
    {
        auto *self = static_cast<ggml_litenpu_moe_ctx *>(user_ctx);
        if (self == nullptr || dst_host_buf == nullptr || meta_inout == nullptr) {
            return LITENPU_ERR_NULL_PTR;
        }
        moe_tensor_desc desc{};
        if (!self->copy_tensor_desc(layer_id, &desc)) {
            return LITENPU_ERR_NOT_FOUND;
        }
        if (expert_id >= desc.n_experts || desc.host_data == nullptr) {
            return LITENPU_ERR_BOUNDS;
        }
        if (desc.slot_bytes > slot_stride) {
            return LITENPU_ERR_BOUNDS;
        }
        if (meta_inout->super_scale == nullptr || meta_inout->super_scale_cap < desc.n) {
            return LITENPU_ERR_BOUNDS;
        }
        const size_t sub_len = desc.needs_subblock_bias
                                   ? (static_cast<size_t>(desc.n) * desc.num_groups)
                                   : 0u;
        if (sub_len > 0u &&
            (meta_inout->subblock_bias == nullptr || meta_inout->subblock_bias_cap < sub_len)) {
            return LITENPU_ERR_BOUNDS;
        }

        const uint8_t *exp_src =
            static_cast<const uint8_t *>(desc.host_data) + static_cast<size_t>(expert_id) * desc.nb2;

        void  *dst_ptrs[GGML_LITENPU_MAX_SHARDS]{};
        size_t dst_sizes[GGML_LITENPU_MAX_SHARDS]{};
        uint8_t *dst_u8 = static_cast<uint8_t *>(dst_host_buf);
        for (uint32_t s = 0u; s < desc.num_shards; ++s) {
            dst_ptrs[s]                = dst_u8 + desc.shard_offsets[s];
            dst_sizes[s]               = desc.shards[s].packed_bytes;
            meta_inout->shard_offsets[s] = desc.shard_offsets[s];
            meta_inout->shard_bytes[s]   = desc.shards[s].packed_bytes;
        }

        const int rc = litenpu_repack_gguf_sharded(
            desc.qtype,
            exp_src,
            desc.n,
            desc.k,
            &desc.geom,
            desc.num_shards,
            dst_ptrs,
            dst_sizes,
            meta_inout->super_scale,
            (sub_len > 0u) ? meta_inout->subblock_bias : nullptr,
            sub_len,
            nullptr);
        if (rc != LITENPU_OK) {
            return rc;
        }

        meta_inout->num_shards        = desc.num_shards;
        meta_inout->super_scale_len   = desc.n;
        meta_inout->subblock_bias_len = sub_len;
        meta_inout->gate_up_offset    = 0ULL;
        meta_inout->gate_up_bytes     = desc.slot_bytes;
        meta_inout->down_offset       = 0ULL;
        meta_inout->down_bytes        = 0ULL;
        return LITENPU_OK;
    }

    /* Lazily initialize or rebuild the WP6A MoE slab cache (caller holds `dev_ctx->exec_mutex`). */
    bool ensure_cache_ready() {
        if (!cache_dirty && (cache != nullptr || cache_disabled_zero_budget)) {
            return true;
        }

        destroy_cache();

        uint32_t num_layers = 0u;
        uint32_t max_experts = 0u;
        uint64_t max_slot_bytes = 0ULL;
        size_t   max_scale_floats = 0u;
        size_t   max_sub_floats = 0u;
        uint64_t est_template_vram_bytes = 0ULL;
        {
            std::lock_guard<std::mutex> lk(tensors_mutex);
            std::lock_guard<std::mutex> tlk(tmpl_mutex);
            num_layers = static_cast<uint32_t>(tensors.size());

            const uint64_t align = std::max<uint64_t>(
                LITENPU_MOE_CACHE_ALIGN_BYTES, dev_ctx->bo_caps.min_align_bytes);
            const uint32_t tile_m = std::max<uint32_t>(1u, dev_ctx->hw_info.tile_m);
            const uint32_t tile_n = std::max<uint32_t>(1u, dev_ctx->hw_info.tile_n);
            const uint32_t tile_k = std::max<uint32_t>(1u, dev_ctx->hw_info.tile_k);
            const uint32_t num_cores = std::max<uint32_t>(1u, dev_ctx->hw_info.num_cores);

            std::unordered_set<moe_template_donor_key, moe_template_donor_key_hash> seen_donors;
            std::unordered_set<moe_template_key, moe_template_key_hash> seen_tmpls;

            for (const auto & t : tensors) {
                max_experts      = std::max(max_experts, t.n_experts);
                max_slot_bytes   = std::max(max_slot_bytes, t.slot_bytes);
                max_scale_floats = std::max<size_t>(max_scale_floats, t.n);
                if (t.needs_subblock_bias) {
                    max_sub_floats = std::max<size_t>(
                        max_sub_floats, static_cast<size_t>(t.n) * t.num_groups);
                }

                for (uint32_t s = 0u; s < t.num_shards; ++s) {
                    const uint32_t n_sh = t.shards[s].n_count;
                    moe_template_donor_key dkey{};
                    dkey.k          = t.k;
                    dkey.n_shard    = n_sh;
                    dkey.w_dtype    = t.w_dtype;
                    dkey.group_size = static_cast<uint16_t>(t.group_size);
                    dkey.out_dtype  = t.out_dtype;

                    if (donor_models.find(dkey) == donor_models.end() &&
                        seen_donors.insert(dkey).second) {
                        /* 1x shared dummy slot-1 weight BO (+ optional epilogue BO) per donor shape. */
                        est_template_vram_bytes += align_up_u64(
                            static_cast<uint64_t>(t.shards[s].packed_bytes), align);
                        if (t.out_dtype != LITENPU_DTYPE_INT32) {
                            est_template_vram_bytes += align_up_u64(
                                static_cast<uint64_t>(tile_n) * 12ULL, align);
                        }
                    }

                    const uint32_t pref_core = (t.num_shards > 1u && num_cores > 1u)
                                                   ? (s % num_cores)
                                                   : LITENPU_CORE_ANY;
                    const uint64_t k_unit = std::max<uint64_t>(tile_k, t.group_size);
                    const uint64_t k_pad  = align_up_u64(t.k, k_unit);
                    const uint64_t n_pad  = align_up_u64(n_sh, tile_n);
                    const uint64_t out_elem = (t.out_dtype == LITENPU_DTYPE_INT32) ? 4ULL : 1ULL;

                    const uint64_t total_vram_est =
                        (dev_ctx->hw_info.mem_total_bytes != 0ULL)
                            ? dev_ctx->hw_info.mem_total_bytes
                            : dev_ctx->hw_info.vram_bytes;
                    const uint32_t moe_max_tier_m =
                        (total_vram_est >= 512ULL * 1024ULL * 1024ULL) ? 64u : 32u;

                    for (uint32_t ti = 0u; ti < GGML_LITENPU_NUM_M_TIERS; ++ti) {
                        const uint32_t tier_m = GGML_LITENPU_M_TIERS[ti];
                        if (tier_m > moe_max_tier_m) {
                            break;
                        }
                        moe_template_key tkey{};
                        tkey.k              = t.k;
                        tkey.n_shard        = n_sh;
                        tkey.w_dtype        = t.w_dtype;
                        tkey.group_size     = static_cast<uint16_t>(t.group_size);
                        tkey.out_dtype      = t.out_dtype;
                        tkey.tier_m         = tier_m;
                        tkey.preferred_core = pref_core;

                        if (templates.find(tkey) == templates.end() &&
                            seen_tmpls.insert(tkey).second) {
                            const uint64_t m_pad = align_up_u64(tier_m, tile_m);
                            const uint64_t in_b  = align_up_u64(m_pad * k_pad, align);
                            const uint64_t out_b = align_up_u64(m_pad * n_pad * out_elem, align);
                            est_template_vram_bytes += in_b + out_b + 65536ULL;
                        }
                    }
                }
            }
        }
        if (num_layers == 0u || max_experts == 0u || max_slot_bytes == 0ULL) {
            cache_dirty = false;
            return true;
        }

        /* Optional VRAM budget overrides for capacity ablation (NEVER hardcode 2 GiB!). */
        bool has_budget_override = false;
        uint64_t budget_bytes = 0ULL;
        uint64_t exact_b = 0ULL;
        double mb_val = 0.0;
        if (env_u64("LITENPU_MOE_VRAM_BUDGET_BYTES", &exact_b)) {
            has_budget_override = true;
            budget_bytes = exact_b;
        } else if (env_double("LITENPU_MOE_VRAM_BUDGET_MB", &mb_val)) {
            has_budget_override = true;
            budget_bytes = static_cast<uint64_t>(mb_val * 1024.0 * 1024.0);
        }

        if (has_budget_override && budget_bytes == 0ULL) {
            cache_disabled_zero_budget = true;
            cache_dirty = false;
            sample_vram_peak();
            return true;
        }

        litenpu_moe_cache_cfg_t cfg;
        litenpu_moe_cache_cfg_init_default(&cfg);
        cfg.num_layers                = num_layers;
        cfg.experts_per_layer         = max_experts;
        cfg.slot_stride               = max_slot_bytes;
        cfg.vram_budget_bytes         = has_budget_override ? budget_bytes : 0ULL;
        cfg.reserved_vram_bytes       = est_template_vram_bytes;
        cfg.meta_super_scale_floats   = max_scale_floats;
        cfg.meta_subblock_bias_floats = max_sub_floats;
        cfg.enable_bg_worker          = env_bool("LITENPU_MOE_BG_PROMOTE", true);
        cfg.reserve_ping_pong         = true;
        cfg.repack_fn                 = repack_callback;
        cfg.repack_user_ctx           = this;

        uint64_t promo_iv = 0ULL;
        if (env_u64("LITENPU_MOE_PROMOTE_INTERVAL", &promo_iv)) {
            if (promo_iv == 0ULL) {
                cfg.no_promote_throttle = true;
            } else {
                cfg.promote_interval_tokens = static_cast<uint32_t>(promo_iv);
            }
        }

        int rc = litenpu_moe_cache_create(dev_ctx->dev, &cfg, &cache);
        if (rc == LITENPU_ERR_ARENA_TOO_SMALL) {
            /* Graceful degradation to pure CPU fallback if VRAM budget < 1 slot. */
            cache = nullptr;
            cache_disabled_zero_budget = true;
            cache_dirty = false;
            sample_vram_peak();
            return true;
        }
        if (rc != LITENPU_OK || cache == nullptr) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: litenpu_moe_cache_create failed: %s\n",
                         dev_ctx->moe_name.c_str(), litenpu_strerror(rc));
            return false;
        }

        (void)litenpu_moe_cache_get_info(cache, &cache_info);
        cache_dirty = false;
        sample_vram_peak();
        return true;
    }

    /* Acquire external-weight (`has_external_weights=1`) GEMM template model+context (0 weight VRAM). */
    moe_template_entry *acquire_template(
        const moe_tensor_desc & desc,
        uint32_t                shard_idx,
        uint32_t                tier_m)
    {
        if (dev_ctx == nullptr || dev_ctx->dev == nullptr || shard_idx >= desc.num_shards) {
            return nullptr;
        }
        const uint32_t num_cores = std::max<uint32_t>(1u, dev_ctx->hw_info.num_cores);
        const uint32_t pref_core = (desc.num_shards > 1u && num_cores > 1u)
                                       ? (shard_idx % num_cores)
                                       : LITENPU_CORE_ANY;

        moe_template_key key{};
        key.k              = desc.k;
        key.n_shard        = desc.shards[shard_idx].n_count;
        key.w_dtype        = desc.w_dtype;
        key.group_size     = static_cast<uint16_t>(desc.group_size);
        key.out_dtype      = desc.out_dtype;
        key.tier_m         = tier_m;
        key.preferred_core = pref_core;

        moe_template_entry *ret = nullptr;
        {
            std::lock_guard<std::mutex> lk(tmpl_mutex);
            auto it = templates.find(key);
            if (it != templates.end()) {
                return it->second.get();
            }

            litenpu_gemm_pkg_spec_t spec;
            litenpu_gemm_pkg_spec_init_default(&spec);
            spec.m                    = tier_m;
            spec.k                    = key.k;
            spec.n                    = key.n_shard;
            spec.in_dtype             = LITENPU_DTYPE_INT8;
            spec.w_dtype              = key.w_dtype;
            spec.out_dtype            = key.out_dtype;
            spec.use_onchip_in        = 1u;
            spec.group_size           = key.group_size;
            spec.tile_blocked_out     = 0u;
            spec.asym_w_zp            = 0u;
            spec.has_external_weights = 1u;
            spec.flags                = LITENPU_GEMM_PKG_FLAG_NONE;
            spec.weights_data         = nullptr;
            spec.weights_bytes        = desc.shards[shard_idx].packed_bytes;
            spec.hw_info              = &dev_ctx->hw_info;

            uint8_t rshift = 0u;
            std::vector<uint8_t> epi_buf;
            if (key.out_dtype != LITENPU_DTYPE_INT32) {
                rshift = compute_int8_fallback_rshift(key.k, key.w_dtype);
                const uint32_t tn = std::max<uint32_t>(1u, dev_ctx->hw_info.tile_n);
                epi_buf.assign(static_cast<size_t>(tn) * 12u, 0u);
                for (uint32_t r = 0u; r < tn; ++r) {
                    uint8_t *ep = epi_buf.data() + static_cast<size_t>(r) * 12u;
                    write_le32(ep + 0u, 0u);
                    write_le32(ep + 4u, 1u);
                    ep[8u] = rshift;
                    ep[9u] = 0u;
                }
                spec.out_zp    = 0;
                spec.clamp_min = -128;
                spec.clamp_max = 127;
                spec.epi_data  = epi_buf.data();
                spec.epi_bytes = epi_buf.size();
            }

            size_t req_bytes = 0u;
            int rc = litenpu_gemm_build_pkg(&spec, nullptr, 0u, &req_bytes);
            if (rc != LITENPU_OK || req_bytes == 0u) {
                return nullptr;
            }
            std::vector<uint8_t> pkg(req_bytes);
            size_t written = 0u;
            rc = litenpu_gemm_build_pkg(&spec, pkg.data(), pkg.size(), &written);
            if (rc != LITENPU_OK || written != req_bytes) {
                return nullptr;
            }

            litenpu_model_cfg_t mcfg;
            litenpu_model_cfg_init_default(&mcfg);
            mcfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
            mcfg.enable_hw_baking = true;
            mcfg.copy_pkg_blob    = true;

            litenpu_load_diag_t diag;
            litenpu_load_diag_init(&diag);

            moe_template_donor_key dkey{};
            dkey.k          = key.k;
            dkey.n_shard    = key.n_shard;
            dkey.w_dtype    = key.w_dtype;
            dkey.group_size = key.group_size;
            dkey.out_dtype  = key.out_dtype;

            auto dit = donor_models.find(dkey);
            litenpu_model_t *donor = (dit != donor_models.end()) ? dit->second : nullptr;

            auto ent = std::make_unique<moe_template_entry>();
            ent->int8_fallback_rshift = rshift;
            if (donor != nullptr) {
                ent->is_donor = false;
                rc = litenpu_model_load_buffer_shared(
                    dev_ctx->dev, pkg.data(), pkg.size(), &mcfg, donor, &ent->model, &diag);
            } else {
                ent->is_donor = true;
                rc = litenpu_model_load_buffer_ex(
                    dev_ctx->dev, pkg.data(), pkg.size(), &mcfg, &ent->model, &diag);
            }
            if (rc != LITENPU_OK || ent->model == nullptr) {
                std::fprintf(stderr,
                             "[ggml-litenpu] %s: MoE template load failed (M=%u, K=%u, N=%u, rc=%d cause=%s)\n",
                             dev_ctx->moe_name.c_str(), tier_m, key.k, key.n_shard,
                             rc, litenpu_load_diag_cause_name(diag.cause));
                return nullptr;
            }

            rc = litenpu_model_get_input_info(ent->model, 0u, &ent->in_info);
            if (rc == LITENPU_OK) {
                rc = litenpu_model_get_output_info(ent->model, 0u, &ent->out_info);
            }
            if (rc != LITENPU_OK) {
                return nullptr;
            }

            litenpu_context_cfg_t ccfg;
            litenpu_context_cfg_init_default(&ccfg);
            ccfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
            ccfg.preferred_core   = pref_core;
            ccfg.enable_hw_baking = true;

            rc = litenpu_model_create_context(ent->model, &ccfg, &ent->ctx);
            if (rc != LITENPU_OK || ent->ctx == nullptr) {
                return nullptr;
            }

            if (ent->is_donor) {
                donor_models.emplace(dkey, ent->model);
            }
            ret = ent.get();
            templates.emplace(key, std::move(ent));
        }
        sample_vram_peak();
        return ret;
    }
};

/* Host CPU Native GGUF Expert Compute Helper --------------------------------------------------- */

namespace {

struct cpu_expert_job {
    uint32_t                 expert_id = 0u;
    std::vector<const float *> x_ptrs;
    std::vector<float *>       y_ptrs;
};

static bool run_cpu_expert_jobs(
    ggml_litenpu_moe_ctx              * moe,
    const moe_tensor_desc             & desc,
    const std::vector<cpu_expert_job> & jobs)
{
    if (jobs.empty()) {
        return true;
    }
    const uint32_t k = desc.k;
    const uint32_t n = desc.n;
    const uint32_t max_threads = (moe != nullptr) ? moe->cpu_threads : 1u;
    const uint8_t *base = static_cast<const uint8_t *>(desc.host_data);

    /* Fast path: dynamically resolved `ggml-cpu` quantized `vec_dot` (zero link dependency on
     * `libggml-cpu.so`), quantizing each unique activation row ONCE per call. Falls back
     * automatically to AVX2/FMA row-dequant + F32 dot if `ggml-cpu` traits are unavailable. */
    const struct ggml_type_traits_cpu *w_traits =
        (moe != nullptr) ? moe->resolve_cpu_type_traits(desc.ggml_wtype) : nullptr;
    ggml_vec_dot_t    vec_dot      = (w_traits != nullptr) ? w_traits->vec_dot : nullptr;
    enum ggml_type    vec_dot_type = (w_traits != nullptr) ? w_traits->vec_dot_type : GGML_TYPE_F32;
    ggml_from_float_t x_from_float = nullptr;
    size_t            qx_row_bytes = 0u;
    bool              use_vec_dot  = false;

    if (vec_dot != nullptr) {
        if (vec_dot_type == GGML_TYPE_F32) {
            use_vec_dot = true;
        } else {
            const struct ggml_type_traits_cpu *x_traits =
                moe->resolve_cpu_type_traits(vec_dot_type);
            if (x_traits != nullptr && x_traits->from_float != nullptr) {
                qx_row_bytes = ggml_row_size(vec_dot_type, static_cast<int64_t>(k));
                if (qx_row_bytes > 0u) {
                    x_from_float = x_traits->from_float;
                    use_vec_dot  = true;
                }
            }
        }
    }

    /* Deduplicate and quantize unique activation rows ONCE across all CPU expert jobs. */
    std::vector<const float *>       unique_x_ptrs;
    std::vector<std::vector<size_t>> job_qx_indices;
    if (use_vec_dot && vec_dot_type != GGML_TYPE_F32) {
        job_qx_indices.resize(jobs.size());
        for (size_t ji = 0u; ji < jobs.size(); ++ji) {
            const auto & xps = jobs[ji].x_ptrs;
            job_qx_indices[ji].resize(xps.size());
            for (size_t b = 0u; b < xps.size(); ++b) {
                const float *xp = xps[b];
                size_t uid = unique_x_ptrs.size();
                for (size_t u = 0u; u < unique_x_ptrs.size(); ++u) {
                    if (unique_x_ptrs[u] == xp) {
                        uid = u;
                        break;
                    }
                }
                if (uid == unique_x_ptrs.size()) {
                    unique_x_ptrs.push_back(xp);
                }
                job_qx_indices[ji][b] = uid;
            }
        }
        moe->cpu_qx_scratch.resize(unique_x_ptrs.size() * qx_row_bytes);
        for (size_t u = 0u; u < unique_x_ptrs.size(); ++u) {
            x_from_float(
                unique_x_ptrs[u],
                moe->cpu_qx_scratch.data() + u * qx_row_bytes,
                static_cast<int64_t>(k));
        }
    }

    auto run_job_row_range = [&](size_t job_idx, uint32_t n0, uint32_t n1) -> bool {
        const cpu_expert_job & job = jobs[job_idx];
        const uint8_t *exp_base = base + static_cast<size_t>(job.expert_id) * desc.nb2;
        const size_t batch = job.x_ptrs.size();

        if (use_vec_dot) {
            if (vec_dot_type == GGML_TYPE_F32) {
                for (uint32_t r = n0; r < n1; ++r) {
                    const uint8_t *row_ptr = exp_base + static_cast<size_t>(r) * desc.nb1;
                    for (size_t b = 0u; b < batch; ++b) {
                        float acc = 0.0f;
                        vec_dot(static_cast<int>(k), &acc, 0u, row_ptr, 0u, job.x_ptrs[b], 0u, 1);
                        job.y_ptrs[b][r] = acc;
                    }
                }
            } else {
                const uint8_t *qx_base = moe->cpu_qx_scratch.data();
                const auto & qx_ids = job_qx_indices[job_idx];
                for (uint32_t r = n0; r < n1; ++r) {
                    const uint8_t *row_ptr = exp_base + static_cast<size_t>(r) * desc.nb1;
                    for (size_t b = 0u; b < batch; ++b) {
                        const void *qx_ptr = qx_base + qx_ids[b] * qx_row_bytes;
                        float acc = 0.0f;
                        vec_dot(static_cast<int>(k), &acc, 0u, row_ptr, 0u, qx_ptr, 0u, 1);
                        job.y_ptrs[b][r] = acc;
                    }
                }
            }
            return true;
        }

        std::vector<float> w_row(k, 0.0f);
        for (uint32_t r = n0; r < n1; ++r) {
            const uint8_t *row_ptr = exp_base + static_cast<size_t>(r) * desc.nb1;
            if (litenpu_gguf_dequant_row_f32(desc.qtype, row_ptr, k, w_row.data()) != LITENPU_OK) {
                return false;
            }
            for (size_t b = 0u; b < batch; ++b) {
                job.y_ptrs[b][r] = dot_f32_simd(w_row.data(), job.x_ptrs[b], k);
            }
        }
        return true;
    };

    uint64_t total_work = 0ULL;
    for (const auto & j : jobs) {
        total_work += static_cast<uint64_t>(n) * static_cast<uint64_t>(k) * j.x_ptrs.size();
    }

    if (moe == nullptr || max_threads <= 1u || total_work < 262144ULL) {
        for (size_t ji = 0u; ji < jobs.size(); ++ji) {
            if (!run_job_row_range(ji, 0u, n)) {
                return false;
            }
        }
        return true;
    }

    /* Parallelize across experts when multiple jobs exist, or across N rows for single large job,
     * using the persistent per-device `cpu_pool` (zero per-call `std::thread` spawn). */
    if (jobs.size() >= 2u) {
        std::atomic<bool> ok{ true };
        moe->cpu_pool.parallel_for(jobs.size(), max_threads, [&](size_t idx) {
            if (!run_job_row_range(idx, 0u, n)) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    }

    const uint32_t nchunks = std::min<uint32_t>(max_threads, std::max<uint32_t>(1u, n / 32u));
    if (nchunks <= 1u) {
        return run_job_row_range(0u, 0u, n);
    }
    std::atomic<bool> ok{ true };
    const uint32_t rows_per = (n + nchunks - 1u) / nchunks;
    moe->cpu_pool.parallel_for(nchunks, max_threads, [&](size_t t) {
        const uint32_t r0 = std::min<uint32_t>(n, static_cast<uint32_t>(t) * rows_per);
        const uint32_t r1 = std::min<uint32_t>(n, r0 + rows_per);
        if (r0 < r1 && !run_job_row_range(0u, r0, r1)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_relaxed);
}

/* Batch NPU Execution Helper (`litenpu_context_run_batch_ext` per shard across cores) ---------- */

struct npu_batch_chunk {
    litenpu_moe_slot_pin_t    pin{};
    uint32_t                  chunk_m = 1u;
    uint32_t                  tier_m = 1u;
    const int8_t             *x_i8 = nullptr;       /* [tier_m, K] */
    const float              *alpha_x = nullptr;    /* [chunk_m] */
    const int32_t            *x_sub_sum = nullptr;  /* [chunk_m, num_groups] or nullptr */
    std::vector<float *>      dst_rows;             /* length chunk_m, each length N */
};

static bool execute_npu_tier_batch(
    ggml_litenpu_moe_ctx               *moe,
    const moe_tensor_desc              &desc,
    uint32_t                            tier_m,
    const std::vector<npu_batch_chunk> &chunks)
{
    if (chunks.empty()) {
        return true;
    }
    static constexpr size_t k_max_batch_ext_items = 1024u;

    const uint32_t num_shards = desc.num_shards;
    const size_t   total_items = chunks.size();
    const uint32_t max_slice = static_cast<uint32_t>(
        std::min<size_t>(total_items, k_max_batch_ext_items));

    /* Acquire templates for all shards up front (serializes template map access). */
    moe_template_entry *tmpls[GGML_LITENPU_MAX_SHARDS]{};
    for (uint32_t s = 0u; s < num_shards; ++s) {
        tmpls[s] = moe->acquire_template(desc, s, tier_m);
        if (tmpls[s] == nullptr) {
            return false;
        }
    }

    /* Per-shard reusable output buffers + batch items (sized once to <= 1024 items; zero per-call alloc). */
    for (uint32_t s = 0u; s < num_shards; ++s) {
        const size_t item_elems = static_cast<size_t>(tier_m) * desc.shards[s].n_count;
        moe->batch_y_i32[s].resize(static_cast<size_t>(max_slice) * item_elems);
        if (desc.out_dtype != LITENPU_DTYPE_INT32) {
            moe->batch_y_i8[s].resize(static_cast<size_t>(max_slice) * item_elems);
        }
        moe->batch_in_views[s].resize(max_slice);
        moe->batch_out_views[s].resize(max_slice);
        moe->batch_ext_items[s].resize(max_slice);
    }

    if (num_shards > 1u) {
        moe->async_pool.ensure_workers(std::max<uint32_t>(2u, num_shards + 1u));
    }

    const bool has_sub = (desc.needs_subblock_bias && desc.num_groups > 0u);

    for (size_t base = 0u; base < total_items; base += k_max_batch_ext_items) {
        const uint32_t num_items = static_cast<uint32_t>(
            std::min<size_t>(total_items - base, k_max_batch_ext_items));

        for (uint32_t s = 0u; s < num_shards; ++s) {
            const size_t item_elems = static_cast<size_t>(tier_m) * desc.shards[s].n_count;
            auto & in_views  = moe->batch_in_views[s];
            auto & out_views = moe->batch_out_views[s];
            auto & ext_items = moe->batch_ext_items[s];
            for (uint32_t i = 0u; i < num_items; ++i) {
                const auto & ch = chunks[base + i];
                if (ch.pin.slab_bo == nullptr || ch.pin.meta == nullptr || s >= ch.pin.meta->num_shards) {
                    return false;
                }
                fill_tensor_view_from_io(
                    &in_views[i], const_cast<int8_t *>(ch.x_i8), tmpls[s]->in_info);
                if (desc.out_dtype == LITENPU_DTYPE_INT32) {
                    fill_tensor_view_from_io(
                        &out_views[i],
                        moe->batch_y_i32[s].data() + static_cast<size_t>(i) * item_elems,
                        tmpls[s]->out_info);
                } else {
                    fill_tensor_view_from_io(
                        &out_views[i],
                        moe->batch_y_i8[s].data() + static_cast<size_t>(i) * item_elems,
                        tmpls[s]->out_info);
                }

                litenpu_batch_item_ext_init_default(&ext_items[i]);
                ext_items[i].base.inputs     = &in_views[i];
                ext_items[i].base.num_in     = 1u;
                ext_items[i].base.outputs    = &out_views[i];
                ext_items[i].base.num_out    = 1u;
                ext_items[i].const_bo        = ch.pin.slab_bo;
                ext_items[i].const_bo_offset = ch.pin.slot_offset + ch.pin.meta->shard_offsets[s];
                ext_items[i].flags           = static_cast<uint32_t>(LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST);
            }
        }

        /* Submit all shards concurrently (1 single-fence `litenpu_context_run_batch_ext` per core)
         * via the persistent per-device `async_pool` (zero per-call `std::thread` spawn). */
        std::atomic<int> first_err{ LITENPU_OK };
        auto run_shard = [&](uint32_t s) {
            const int rc = litenpu_context_run_batch_ext(
                tmpls[s]->ctx, moe->batch_ext_items[s].data(), num_items, nullptr);
            if (rc != LITENPU_OK) {
                int expected = LITENPU_OK;
                first_err.compare_exchange_strong(expected, rc);
            }
        };

        if (num_shards == 1u) {
            run_shard(0u);
        } else {
            struct shard_call {
                decltype(run_shard) *fn;
                uint32_t             s;
                void operator()() const { (*fn)(s); }
            };
            shard_call     shard_calls[GGML_LITENPU_MAX_SHARDS]{};
            moe_async_task shard_tasks[GGML_LITENPU_MAX_SHARDS]{};
            for (uint32_t s = 1u; s < num_shards; ++s) {
                shard_calls[s] = shard_call{ &run_shard, s };
                moe->async_pool.submit(shard_tasks[s], shard_calls[s]);
            }
            run_shard(0u);
            for (uint32_t s = 1u; s < num_shards; ++s) {
                shard_tasks[s].wait();
            }
        }

        if (first_err.load() != LITENPU_OK) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: run_batch_ext failed (tier_m=%u, items=%u): %s\n",
                         moe->dev_ctx->moe_name.c_str(), tier_m, num_items,
                         litenpu_strerror(first_err.load()));
            return false;
        }

        /* Dequantize each chunk's shards into its exact Router destination rows `dst[:, k_idx, tok_idx]`. */
        for (uint32_t i = 0u; i < num_items; ++i) {
            const auto & ch = chunks[base + i];
            const litenpu_moe_slot_meta_t *meta = ch.pin.meta;
            for (uint32_t s = 0u; s < num_shards; ++s) {
                const uint32_t n_start = desc.shards[s].n_start;
                const uint32_t n_count = desc.shards[s].n_count;
                const size_t item_elems = static_cast<size_t>(tier_m) * n_count;
                int32_t *src_i32 = moe->batch_y_i32[s].data() + static_cast<size_t>(i) * item_elems;

                if (desc.out_dtype != LITENPU_DTYPE_INT32) {
                    const int8_t *src_i8 = moe->batch_y_i8[s].data() + static_cast<size_t>(i) * item_elems;
                    const size_t cnt = static_cast<size_t>(ch.chunk_m) * n_count;
                    const uint8_t rsh = tmpls[s]->int8_fallback_rshift;
                    for (size_t e = 0u; e < cnt; ++e) {
                        src_i32[e] = ggml_litenpu_widen_i8_lshift_i32(src_i8[e], rsh);
                    }
                }

                const float *sub_ptr = (has_sub && meta->subblock_bias != nullptr && meta->subblock_bias_len > 0u)
                                           ? (meta->subblock_bias + static_cast<size_t>(n_start) * desc.num_groups)
                                           : nullptr;
                for (uint32_t r = 0u; r < ch.chunk_m; ++r) {
                    litenpu_ggml_dequant_i32_to_f32_mat(
                        src_i32 + static_cast<size_t>(r) * n_count,
                        1u,
                        n_count,
                        n_count,
                        ch.alpha_x + r,
                        meta->super_scale + n_start,
                        sub_ptr,
                        (sub_ptr != nullptr && ch.x_sub_sum != nullptr)
                            ? (ch.x_sub_sum + static_cast<size_t>(r) * desc.num_groups)
                            : nullptr,
                        (sub_ptr != nullptr) ? desc.num_groups : 0u,
                        nullptr,
                        nullptr,
                        false,
                        ch.dst_rows[r] + n_start,
                        n_count);
                }
            }
        }
    }
    return true;
}

/* `LiteNPU<i>_MoE` Host-Backed Buffer & BufferType Callbacks ----------------------------------- */

static void ggml_litenpu_moe_buffer_free(ggml_backend_buffer_t buffer) {
    auto *bctx = static_cast<ggml_litenpu_moe_buffer_ctx *>(buffer->context);
    if (bctx == nullptr) {
        return;
    }
    if (bctx->dev_ctx != nullptr && bctx->dev_ctx->moe_ctx != nullptr) {
        bctx->dev_ctx->moe_ctx->unregister_buffer(buffer);
    }
    if (bctx->base_ptr != nullptr) {
        std::free(bctx->base_ptr);
        bctx->base_ptr = nullptr;
    }
    delete bctx;
    buffer->context = nullptr;
}

static void *ggml_litenpu_moe_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto *bctx = static_cast<ggml_litenpu_moe_buffer_ctx *>(buffer->context);
    return (bctx != nullptr) ? bctx->base_ptr : nullptr;
}

static enum ggml_status ggml_litenpu_moe_buffer_init_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor)
{
    auto *bctx = static_cast<ggml_litenpu_moe_buffer_ctx *>(buffer->context);
    if (bctx != nullptr && bctx->dev_ctx != nullptr && bctx->dev_ctx->moe_ctx != nullptr &&
        tensor != nullptr && tensor->data != nullptr && bctx->size > 0u) {
        (void)bctx->dev_ctx->moe_ctx->register_tensor(tensor, nullptr);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_litenpu_moe_buffer_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor,
    uint8_t               value,
    size_t                offset,
    size_t                size)
{
    GGML_UNUSED(buffer);
    if (tensor == nullptr || tensor->data == nullptr || size == 0u) {
        return;
    }
    std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
}

static void ggml_litenpu_moe_buffer_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor,
    const void           *data,
    size_t                offset,
    size_t                size)
{
    auto *bctx = static_cast<ggml_litenpu_moe_buffer_ctx *>(buffer->context);
    if (tensor == nullptr || tensor->data == nullptr || data == nullptr || size == 0u) {
        return;
    }
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    if (bctx != nullptr && bctx->dev_ctx != nullptr && bctx->dev_ctx->moe_ctx != nullptr &&
        bctx->size > 0u) {
        (void)bctx->dev_ctx->moe_ctx->register_tensor(tensor, nullptr);
    }
}

static void ggml_litenpu_moe_buffer_get_tensor(
    ggml_backend_buffer_t     buffer,
    const struct ggml_tensor *tensor,
    void                     *data,
    size_t                    offset,
    size_t                    size)
{
    GGML_UNUSED(buffer);
    if (tensor == nullptr || tensor->data == nullptr || data == nullptr || size == 0u) {
        return;
    }
    std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}

static bool ggml_litenpu_moe_buffer_cpy_tensor(
    ggml_backend_buffer_t     buffer,
    const struct ggml_tensor *src,
    struct ggml_tensor       *dst)
{
    if (buffer == nullptr || src == nullptr || dst == nullptr ||
        src->buffer == nullptr || dst->buffer != buffer || dst->data == nullptr) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes != ggml_nbytes(dst)) {
        return false;
    }
    if (ggml_backend_buffer_is_host(src->buffer)) {
        if (src->data == nullptr) {
            return false;
        }
        ggml_litenpu_moe_buffer_set_tensor(buffer, dst, src->data, 0u, nbytes);
        return true;
    }
    if (ggml_litenpu_buft_is_litenpu(src->buffer->buft)) {
        if (!ggml_litenpu_buffer_read_raw_tensor(src, dst->data, nbytes)) {
            return false;
        }
        auto *bctx = static_cast<ggml_litenpu_moe_buffer_ctx *>(buffer->context);
        if (bctx != nullptr && bctx->dev_ctx != nullptr && bctx->dev_ctx->moe_ctx != nullptr) {
            (void)bctx->dev_ctx->moe_ctx->register_tensor(dst, nullptr);
        }
        return true;
    }
    return false;
}

static void ggml_litenpu_moe_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto *bctx = static_cast<ggml_litenpu_moe_buffer_ctx *>(buffer->context);
    if (bctx != nullptr && bctx->base_ptr != nullptr && bctx->size > 0u) {
        std::memset(bctx->base_ptr, value, bctx->size);
    }
}

static const struct ggml_backend_buffer_i g_litenpu_moe_buffer_i = {
    /* .free_buffer   = */ ggml_litenpu_moe_buffer_free,
    /* .get_base      = */ ggml_litenpu_moe_buffer_get_base,
    /* .init_tensor   = */ ggml_litenpu_moe_buffer_init_tensor,
    /* .memset_tensor = */ ggml_litenpu_moe_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_litenpu_moe_buffer_set_tensor,
    /* .get_tensor    = */ ggml_litenpu_moe_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ ggml_litenpu_moe_buffer_cpy_tensor,
    /* .clear         = */ ggml_litenpu_moe_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const char *ggml_litenpu_moe_buft_get_name(ggml_backend_buffer_type_t buft) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    return (dev_ctx != nullptr) ? dev_ctx->moe_name.c_str() : "LiteNPU_MoE";
}

static ggml_backend_buffer_t ggml_litenpu_moe_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft,
    size_t                     size)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    if (dev_ctx == nullptr) {
        return nullptr;
    }
    const size_t alloc_sz = std::max<size_t>(size, 64u);
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 64u, alloc_sz) != 0 || ptr == nullptr) {
        return nullptr;
    }
    if (size == 0u) {
        std::memset(ptr, 0, alloc_sz);
    }
    auto *bctx = new (std::nothrow) ggml_litenpu_moe_buffer_ctx();
    if (bctx == nullptr) {
        std::free(ptr);
        return nullptr;
    }
    bctx->dev_ctx  = dev_ctx;
    bctx->base_ptr = ptr;
    bctx->size     = size;
    return ggml_backend_buffer_init(buft, g_litenpu_moe_buffer_i, bctx, size);
}

static size_t ggml_litenpu_moe_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 64u;
}

static size_t ggml_litenpu_moe_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return SIZE_MAX;
}

static bool ggml_litenpu_moe_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const struct ggml_backend_buffer_type_i g_litenpu_moe_buft_i = {
    /* .get_name         = */ ggml_litenpu_moe_buft_get_name,
    /* .alloc_buffer     = */ ggml_litenpu_moe_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_litenpu_moe_buft_get_alignment,
    /* .get_max_size     = */ ggml_litenpu_moe_buft_get_max_size,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_litenpu_moe_buft_is_host,
};

/* Companion ACCEL Carrier Device for Upstream `llama.cpp -ot "exps=LiteNPU<i>_MoE"` ------------ */

static const char *moe_carrier_backend_get_name(ggml_backend_t backend) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(backend->context);
    return (dev_ctx != nullptr) ? dev_ctx->moe_name.c_str() : "LiteNPU_MoE";
}

static void moe_carrier_backend_free(ggml_backend_t backend) {
    delete backend;
}

static enum ggml_status moe_carrier_backend_graph_compute(
    ggml_backend_t      backend,
    struct ggml_cgraph *cgraph)
{
    GGML_UNUSED(backend);
    GGML_UNUSED(cgraph);
    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i g_moe_carrier_backend_i = {
    /* .get_name           = */ moe_carrier_backend_get_name,
    /* .free               = */ moe_carrier_backend_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async   = */ nullptr,
    /* .synchronize        = */ nullptr,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ moe_carrier_backend_graph_compute,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

static ggml_guid_t moe_carrier_guid(void) {
    static const ggml_guid k_guid = {
        0x4c, 0x69, 0x74, 0x65, 0x4e, 0x50, 0x55, 0x02,
        0xb8, 0x5d, 0xa2, 0x4c, 0x6f, 0x31, 0x99, 0xe5
    };
    return const_cast<ggml_guid_t>(&k_guid);
}

static const char *moe_dev_get_name(ggml_backend_dev_t dev) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return (dev_ctx != nullptr) ? dev_ctx->moe_name.c_str() : "LiteNPU_MoE";
}

static const char *moe_dev_get_description(ggml_backend_dev_t dev) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return (dev_ctx != nullptr) ? dev_ctx->moe_description.c_str() : "LiteNPU Host-Backed MoE";
}

static void moe_dev_get_memory(ggml_backend_dev_t dev, size_t *free_out, size_t *total_out) {
    GGML_UNUSED(dev);
    if (free_out != nullptr) {
        *free_out = 0u;
    }
    if (total_out != nullptr) {
        *total_out = 0u;
    }
}

static enum ggml_backend_dev_type moe_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void moe_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props *props) {
    props->name        = moe_dev_get_name(dev);
    props->description = moe_dev_get_description(dev);
    props->type        = GGML_BACKEND_DEVICE_TYPE_ACCEL;
    props->memory_free = 0u;
    props->memory_total = 0u;
    props->device_id   = nullptr;
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t moe_dev_init_backend(ggml_backend_dev_t dev, const char *params) {
    GGML_UNUSED(params);
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    if (dev_ctx == nullptr) {
        return nullptr;
    }
    return new (std::nothrow) ggml_backend{
        /* .guid    = */ moe_carrier_guid(),
        /* .iface   = */ g_moe_carrier_backend_i,
        /* .device  = */ dev,
        /* .context = */ dev_ctx,
    };
}

static ggml_backend_buffer_type_t moe_dev_get_buffer_type(ggml_backend_dev_t dev) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return (dev_ctx != nullptr) ? &dev_ctx->moe_buft : nullptr;
}

static bool moe_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor *op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    /* Execution belongs strictly to the parent `LiteNPU<i>` GPU device (never steals `--cpu-moe`). */
    return false;
}

static bool moe_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return dev_ctx != nullptr && buft == &dev_ctx->moe_buft;
}

static const struct ggml_backend_device_i g_litenpu_moe_device_i = {
    /* .get_name             = */ moe_dev_get_name,
    /* .get_description      = */ moe_dev_get_description,
    /* .get_memory           = */ moe_dev_get_memory,
    /* .get_type             = */ moe_dev_get_type,
    /* .get_props            = */ moe_dev_get_props,
    /* .init_backend         = */ moe_dev_init_backend,
    /* .get_buffer_type      = */ moe_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ moe_dev_supports_op,
    /* .supports_buft        = */ moe_dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

/* Decode (`M = 1`) and Prefill (`M > 1`) Fast Paths -------------------------------------------- */

static bool compute_mul_mat_id_decode(
    ggml_litenpu_moe_ctx *moe,
    const moe_tensor_desc &desc,
    const uint8_t        *src1_bytes,
    size_t                src1_nb1,
    int64_t               src1_ne1,
    const int32_t        *ids_row0,
    size_t                ids_nb0,
    uint8_t              *dst_bytes,
    size_t                dst_nb1,
    uint32_t              top_k)
{
    const uint32_t k = desc.k;
    const uint32_t n = desc.n;
    const bool has_sub = (desc.needs_subblock_bias && desc.num_groups > 0u);

    /* Pre-validate all top_k router IDs before mutating dst rows or pinning any cache slots. */
    for (uint32_t ki = 0u; ki < top_k; ++ki) {
        const int32_t eid = *reinterpret_cast<const int32_t *>(
            reinterpret_cast<const uint8_t *>(ids_row0) + static_cast<size_t>(ki) * ids_nb0);
        if (eid != -1 && (eid < 0 || static_cast<uint32_t>(eid) >= desc.n_experts)) {
            return false;
        }
    }

    litenpu_moe_cache_t *cache = moe->cache;
    if (cache != nullptr) {
        (void)litenpu_moe_cache_step_token(cache);
    }

    struct active_entry {
        uint32_t               k_idx = 0u;
        uint32_t               expert_id = 0u;
        uint32_t               b_row = 0u;
        bool                   hit = false;
        litenpu_moe_slot_pin_t pin{};
    };

    std::vector<active_entry> entries;
    entries.reserve(top_k);
    /* RAII guard guarantees every pinned slot is unpinned on ALL exit paths. */
    struct decode_pin_guard {
        litenpu_moe_cache_t       *cache_ptr = nullptr;
        std::vector<active_entry> *entries_ptr = nullptr;
        ~decode_pin_guard() {
            if (cache_ptr == nullptr || entries_ptr == nullptr) {
                return;
            }
            for (auto & e : *entries_ptr) {
                if (e.hit) {
                    (void)litenpu_moe_cache_unpin(cache_ptr, &e.pin);
                    e.hit = false;
                }
            }
        }
    } pin_guard{ cache, &entries };

    uint32_t hit_count = 0u;

    for (uint32_t ki = 0u; ki < top_k; ++ki) {
        const int32_t eid = *reinterpret_cast<const int32_t *>(
            reinterpret_cast<const uint8_t *>(ids_row0) + static_cast<size_t>(ki) * ids_nb0);
        float *dst_row = reinterpret_cast<float *>(dst_bytes + static_cast<size_t>(ki) * dst_nb1);
        if (eid == -1) {
            std::memset(dst_row, 0, static_cast<size_t>(n) * sizeof(float));
            continue;
        }

        active_entry e{};
        e.k_idx     = ki;
        e.expert_id = static_cast<uint32_t>(eid);
        e.b_row     = (src1_ne1 == 1) ? 0u : ki;

        if (cache != nullptr) {
            bool is_hit = false;
            litenpu_moe_slot_pin_t pin{};
            const int rc = litenpu_moe_cache_lookup_pin(
                cache, desc.layer_id, e.expert_id, &is_hit, &pin);
            if (rc == LITENPU_OK && is_hit) {
                e.hit = true;
                e.pin = pin;
                ++hit_count;
            }
        }
        entries.push_back(e);
    }

    if (entries.empty()) {
        return true;
    }

    const uint32_t active_k = static_cast<uint32_t>(entries.size());
    uint32_t k_npu_cap = 0u;
    if (cache != nullptr && hit_count > 0u) {
        k_npu_cap = litenpu_moe_cache_compute_npu_cap(
            cache, active_k, moe->bw_npu_gbps, moe->bw_cpu_gbps, hit_count);
    }

    /* Partition into R (NPU pinned hits <= k_npu_cap) and H (CPU misses + overflow hits). */
    std::vector<size_t> npu_indices;
    std::vector<cpu_expert_job> cpu_jobs;
    npu_indices.reserve(k_npu_cap);
    cpu_jobs.reserve(active_k);

    for (size_t idx = 0u; idx < entries.size(); ++idx) {
        auto & e = entries[idx];
        if (e.hit && npu_indices.size() < k_npu_cap) {
            npu_indices.push_back(idx);
        } else {
            if (e.hit && cache != nullptr) {
                (void)litenpu_moe_cache_unpin(cache, &e.pin);
                e.hit = false;
            }
            const float *x_ptr = reinterpret_cast<const float *>(
                src1_bytes + static_cast<size_t>(e.b_row) * src1_nb1);
            float *y_ptr = reinterpret_cast<float *>(
                dst_bytes + static_cast<size_t>(e.k_idx) * dst_nb1);
            cpu_expert_job job{};
            job.expert_id = e.expert_id;
            job.x_ptrs.push_back(x_ptr);
            job.y_ptrs.push_back(y_ptr);
            cpu_jobs.push_back(std::move(job));
        }
    }

    {
        std::lock_guard<std::mutex> lk(moe->stats_mutex);
        moe->last_k_npu_cap     = k_npu_cap;
        moe->decode_npu_experts += npu_indices.size();
        moe->decode_cpu_experts += cpu_jobs.size();
        /* Strictly 0 bytes of foreground PCIe weight upload on Decode hot path. */
    }

    if (npu_indices.empty()) {
        return run_cpu_expert_jobs(moe, desc, cpu_jobs);
    }

    /* Dynamic FP32 -> INT8 quantization of unique input rows used by R (once if src1_ne1 == 1). */
    const uint32_t unique_rows = (src1_ne1 == 1) ? 1u : static_cast<uint32_t>(npu_indices.size());
    std::vector<int8_t>  x_i8(static_cast<size_t>(unique_rows) * k, 0);
    std::vector<float>   alpha_x(unique_rows, 0.0f);
    std::vector<int32_t> x_sub_sum(
        has_sub ? (static_cast<size_t>(unique_rows) * desc.num_groups) : 0u, 0);

    if (src1_ne1 == 1) {
        const float *x0 = reinterpret_cast<const float *>(src1_bytes);
        litenpu_ggml_quant_f32_to_i8_row(
            x0, k, k,
            x_i8.data(),
            &alpha_x[0],
            nullptr,
            has_sub ? desc.group_size : 0u,
            has_sub ? x_sub_sum.data() : nullptr);
    } else {
        for (size_t i = 0u; i < npu_indices.size(); ++i) {
            const auto & e = entries[npu_indices[i]];
            const float *xi = reinterpret_cast<const float *>(
                src1_bytes + static_cast<size_t>(e.b_row) * src1_nb1);
            litenpu_ggml_quant_f32_to_i8_row(
                xi, k, k,
                x_i8.data() + i * k,
                &alpha_x[i],
                nullptr,
                has_sub ? desc.group_size : 0u,
                has_sub ? (x_sub_sum.data() + i * desc.num_groups) : nullptr);
        }
    }

    std::vector<npu_batch_chunk> chunks;
    chunks.reserve(npu_indices.size());
    for (size_t i = 0u; i < npu_indices.size(); ++i) {
        const auto & e = entries[npu_indices[i]];
        const size_t q_idx = (src1_ne1 == 1) ? 0u : i;
        npu_batch_chunk ch{};
        ch.pin       = e.pin;
        ch.chunk_m   = 1u;
        ch.tier_m    = 1u;
        ch.x_i8      = x_i8.data() + q_idx * k;
        ch.alpha_x   = alpha_x.data() + q_idx;
        ch.x_sub_sum = has_sub ? (x_sub_sum.data() + q_idx * desc.num_groups) : nullptr;
        ch.dst_rows.push_back(reinterpret_cast<float *>(
            dst_bytes + static_cast<size_t>(e.k_idx) * dst_nb1));
        chunks.push_back(std::move(ch));
    }

    /* Overlap NPU batch R concurrently with Host CPU cold/overflow experts H via `async_pool`! */
    bool npu_ok = true;
    bool cpu_ok = true;
    if (!cpu_jobs.empty()) {
        moe->async_pool.ensure_workers(std::max<uint32_t>(2u, desc.num_shards + 1u));
        auto npu_fn = [&]() {
            npu_ok = execute_npu_tier_batch(moe, desc, 1u, chunks);
        };
        moe_async_task npu_task{};
        moe->async_pool.submit(npu_task, npu_fn);
        cpu_ok = run_cpu_expert_jobs(moe, desc, cpu_jobs);
        npu_task.wait();
    } else {
        npu_ok = execute_npu_tier_batch(moe, desc, 1u, chunks);
    }

    return npu_ok && cpu_ok;
}

static constexpr uint32_t GGML_LITENPU_MOE_BATCHED_DECODE_MAX_TOKENS = 16u;

/* Batched Decode Cache fast path (`1 < n_tokens <= 16`, e.g. `llama-server -np 2..16`):
 * Stays strictly in persistent Decode Cache mode (ZERO foreground cold-expert PCIe loads,
 * NO `begin_prefill()` slab eviction thrashing), runs pinned cache-hit buckets on NPU grouped
 * by M-tier concurrently with cold/overflow buckets on Host CPU, and triggers at most one
 * throttled background promotion per projection (for the hottest cold bucket). */
static bool compute_mul_mat_id_batched_decode(
    ggml_litenpu_moe_ctx  *moe,
    const moe_tensor_desc &desc,
    const uint8_t         *src1_bytes,
    size_t                 src1_nb1,
    size_t                 src1_nb2,
    int64_t                src1_ne1,
    const uint8_t         *ids_bytes,
    size_t                 ids_nb0,
    size_t                 ids_nb1,
    uint8_t               *dst_bytes,
    size_t                 dst_nb1,
    size_t                 dst_nb2,
    uint32_t               top_k,
    uint32_t               n_tokens)
{
    const uint32_t k = desc.k;
    const uint32_t n = desc.n;
    const bool has_sub = (desc.needs_subblock_bias && desc.num_groups > 0u);

    /* Pre-validate all router IDs before mutating dst rows or pinning any cache slots. */
    for (uint32_t tok = 0u; tok < n_tokens; ++tok) {
        for (uint32_t ki = 0u; ki < top_k; ++ki) {
            const int32_t eid = *reinterpret_cast<const int32_t *>(
                ids_bytes + static_cast<size_t>(tok) * ids_nb1 + static_cast<size_t>(ki) * ids_nb0);
            if (eid != -1 && (eid < 0 || static_cast<uint32_t>(eid) >= desc.n_experts)) {
                return false;
            }
        }
    }

    struct bucket_item {
        uint32_t tok_idx;
        uint32_t k_idx;
    };
    struct expert_bucket {
        uint32_t                 expert_id = 0u;
        std::vector<bucket_item> items;
    };

    std::vector<expert_bucket> all_buckets(desc.n_experts);
    for (uint32_t e = 0u; e < desc.n_experts; ++e) {
        all_buckets[e].expert_id = e;
    }

    for (uint32_t tok = 0u; tok < n_tokens; ++tok) {
        for (uint32_t ki = 0u; ki < top_k; ++ki) {
            const int32_t eid = *reinterpret_cast<const int32_t *>(
                ids_bytes + static_cast<size_t>(tok) * ids_nb1 + static_cast<size_t>(ki) * ids_nb0);
            if (eid == -1) {
                float *dst_row = reinterpret_cast<float *>(
                    dst_bytes + static_cast<size_t>(tok) * dst_nb2 + static_cast<size_t>(ki) * dst_nb1);
                std::memset(dst_row, 0, static_cast<size_t>(n) * sizeof(float));
                continue;
            }
            all_buckets[static_cast<uint32_t>(eid)].items.push_back(bucket_item{ tok, ki });
        }
    }

    std::vector<const expert_bucket *> active_buckets;
    active_buckets.reserve(desc.n_experts);
    size_t total_rows = 0u;
    for (const auto & b : all_buckets) {
        if (!b.items.empty()) {
            active_buckets.push_back(&b);
            total_rows += b.items.size();
        }
    }
    if (active_buckets.empty()) {
        return true;
    }

    /* Sort by bucket size descending so the hottest experts get lookup/promotion/NPU priority. */
    std::sort(active_buckets.begin(), active_buckets.end(),
              [](const expert_bucket *a, const expert_bucket *b) {
                  if (a->items.size() != b->items.size()) {
                      return a->items.size() > b->items.size();
                  }
                  return a->expert_id < b->expert_id;
              });

    auto bucket_to_cpu_job = [&](const expert_bucket *b) -> cpu_expert_job {
        cpu_expert_job job{};
        job.expert_id = b->expert_id;
        job.x_ptrs.reserve(b->items.size());
        job.y_ptrs.reserve(b->items.size());
        for (const auto & it : b->items) {
            const uint32_t b_row = (src1_ne1 == 1) ? 0u : it.k_idx;
            job.x_ptrs.push_back(reinterpret_cast<const float *>(
                src1_bytes + static_cast<size_t>(it.tok_idx) * src1_nb2 +
                static_cast<size_t>(b_row) * src1_nb1));
            job.y_ptrs.push_back(reinterpret_cast<float *>(
                dst_bytes + static_cast<size_t>(it.tok_idx) * dst_nb2 +
                static_cast<size_t>(it.k_idx) * dst_nb1));
        }
        return job;
    };

    litenpu_moe_cache_t *cache = moe->cache;
    if (cache == nullptr) {
        std::vector<cpu_expert_job> cpu_jobs;
        cpu_jobs.reserve(active_buckets.size());
        for (const auto *b : active_buckets) {
            cpu_jobs.push_back(bucket_to_cpu_job(b));
        }
        {
            std::lock_guard<std::mutex> lk(moe->stats_mutex);
            moe->last_k_npu_cap = 0u;
            moe->decode_cpu_experts += total_rows;
        }
        return run_cpu_expert_jobs(moe, desc, cpu_jobs);
    }

    (void)litenpu_moe_cache_step_token(cache);

    struct bucket_lookup {
        const expert_bucket   *bucket = nullptr;
        bool                   hit    = false;
        litenpu_moe_slot_pin_t pin{};
    };

    std::vector<bucket_lookup> lookups;
    lookups.reserve(active_buckets.size());

    /* RAII guard guarantees every pinned slot is unpinned on ALL exit paths. */
    struct batched_pin_guard {
        litenpu_moe_cache_t        *cache_ptr = nullptr;
        std::vector<bucket_lookup> *lookups_ptr = nullptr;
        ~batched_pin_guard() {
            if (cache_ptr == nullptr || lookups_ptr == nullptr) {
                return;
            }
            for (auto & lk : *lookups_ptr) {
                if (lk.hit) {
                    (void)litenpu_moe_cache_unpin(cache_ptr, &lk.pin);
                    lk.hit = false;
                }
            }
        }
    } pin_guard{ cache, &lookups };

    for (const auto *b : active_buckets) {
        bucket_lookup lk{};
        lk.bucket = b;
        bool is_hit = false;
        litenpu_moe_slot_pin_t pin{};
        const int rc = litenpu_moe_cache_lookup_pin(
            cache, desc.layer_id, b->expert_id, &is_hit, &pin);
        if (rc == LITENPU_OK && is_hit) {
            lk.hit = true;
            lk.pin = pin;
        }
        lookups.push_back(lk);
    }

    litenpu_moe_cache_info_t cinfo{};
    (void)litenpu_moe_cache_get_info(cache, &cinfo);

    litenpu_moe_sched_mode_t eff_mode = cinfo.sched_mode;
    if (eff_mode == LITENPU_MOE_SCHED_AUTO) {
        eff_mode = (moe->bw_npu_gbps > 2.0 * moe->bw_cpu_gbps)
                       ? LITENPU_MOE_SCHED_NPU_FIRST
                       : LITENPU_MOE_SCHED_ADDITIVE;
    }

    std::vector<size_t>         npu_lookup_indices;
    std::vector<cpu_expert_job> cpu_jobs;
    npu_lookup_indices.reserve(lookups.size());
    cpu_jobs.reserve(lookups.size());

    size_t npu_rows = 0u;
    size_t cpu_rows = 0u;

    if (cinfo.has_npu_cap_override && cinfo.npu_cap_override == 0u) {
        for (auto & lk : lookups) {
            if (lk.hit) {
                (void)litenpu_moe_cache_unpin(cache, &lk.pin);
                lk.hit = false;
            }
            cpu_rows += lk.bucket->items.size();
            cpu_jobs.push_back(bucket_to_cpu_job(lk.bucket));
        }
    } else if (!cinfo.has_npu_cap_override && eff_mode == LITENPU_MOE_SCHED_NPU_FIRST) {
        for (size_t idx = 0u; idx < lookups.size(); ++idx) {
            const auto & lk = lookups[idx];
            if (lk.hit) {
                npu_lookup_indices.push_back(idx);
                npu_rows += lk.bucket->items.size();
            } else {
                cpu_rows += lk.bucket->items.size();
                cpu_jobs.push_back(bucket_to_cpu_job(lk.bucket));
            }
        }
    } else {
        size_t target_npu_rows = 0u;
        if (cinfo.has_npu_cap_override) {
            target_npu_rows = static_cast<size_t>(cinfo.npu_cap_override) *
                              static_cast<size_t>(n_tokens);
        } else {
            const double share = moe->bw_npu_gbps / std::max(1e-6, moe->bw_npu_gbps + moe->bw_cpu_gbps);
            target_npu_rows = std::max<size_t>(
                1u, static_cast<size_t>(std::llround(share * static_cast<double>(total_rows))));
        }

        for (size_t idx = 0u; idx < lookups.size(); ++idx) {
            auto & lk = lookups[idx];
            const size_t b_rows = lk.bucket->items.size();
            const bool take_on_npu =
                lk.hit &&
                (cinfo.has_npu_cap_override
                     ? (npu_rows + b_rows <= target_npu_rows ||
                        (npu_lookup_indices.empty() && target_npu_rows > 0u))
                     : (npu_lookup_indices.empty() || npu_rows < target_npu_rows));
            if (take_on_npu) {
                npu_lookup_indices.push_back(idx);
                npu_rows += b_rows;
            } else {
                if (lk.hit) {
                    (void)litenpu_moe_cache_unpin(cache, &lk.pin);
                    lk.hit = false;
                }
                cpu_rows += b_rows;
                cpu_jobs.push_back(bucket_to_cpu_job(lk.bucket));
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(moe->stats_mutex);
        moe->last_k_npu_cap     = static_cast<uint32_t>(npu_lookup_indices.size());
        moe->decode_npu_experts += npu_rows;
        moe->decode_cpu_experts += cpu_rows;
        /* Strictly 0 bytes of foreground PCIe weight upload on Batched Decode hot path. */
    }

    if (npu_lookup_indices.empty()) {
        return run_cpu_expert_jobs(moe, desc, cpu_jobs);
    }

    /* When `src1_ne1 == 1` (gate/up projections), pre-quantize each token row ONCE instead of
     * repeating quantization for every expert sharing that token. */
    std::vector<int8_t>  shared_tok_i8;
    std::vector<float>   shared_tok_alpha;
    std::vector<int32_t> shared_tok_sub;
    if (src1_ne1 == 1) {
        shared_tok_i8.assign(static_cast<size_t>(n_tokens) * k, 0);
        shared_tok_alpha.assign(n_tokens, 0.0f);
        if (has_sub) {
            shared_tok_sub.assign(static_cast<size_t>(n_tokens) * desc.num_groups, 0);
        }
        for (uint32_t tok = 0u; tok < n_tokens; ++tok) {
            const float *x_ptr = reinterpret_cast<const float *>(
                src1_bytes + static_cast<size_t>(tok) * src1_nb2);
            litenpu_ggml_quant_f32_to_i8_row(
                x_ptr, k, k,
                shared_tok_i8.data() + static_cast<size_t>(tok) * k,
                shared_tok_alpha.data() + tok,
                nullptr,
                has_sub ? desc.group_size : 0u,
                has_sub ? (shared_tok_sub.data() + static_cast<size_t>(tok) * desc.num_groups) : nullptr);
        }
    }

    struct quantized_bucket {
        std::vector<int8_t>  x_i8;
        std::vector<float>   alpha_x;
        std::vector<int32_t> x_sub_sum;
        struct piece {
            uint32_t             tier_idx;
            uint32_t             tier_m;
            uint32_t             chunk_m;
            size_t               x_i8_off;
            size_t               alpha_off;
            size_t               sub_off;
            std::vector<float *> dst_rows;
        };
        std::vector<piece> pieces;
    };

    std::vector<quantized_bucket> qbuckets;
    qbuckets.reserve(npu_lookup_indices.size());
    for (size_t li : npu_lookup_indices) {
        const expert_bucket *b = lookups[li].bucket;
        quantized_bucket qb{};
        const uint32_t total_m = static_cast<uint32_t>(b->items.size());
        uint32_t m_pos = 0u;
        while (m_pos < total_m) {
            uint32_t tier_m = 1u;
            uint32_t chunk_m = 1u;
            const uint32_t tier_idx = ggml_litenpu_plan_cache::select_m_tier_capped(
                total_m - m_pos, GGML_LITENPU_MOE_BATCHED_DECODE_MAX_TOKENS, &tier_m, &chunk_m);

            quantized_bucket::piece pc{};
            pc.tier_idx  = tier_idx;
            pc.tier_m    = tier_m;
            pc.chunk_m   = chunk_m;
            pc.x_i8_off  = qb.x_i8.size();
            pc.alpha_off = qb.alpha_x.size();
            pc.sub_off   = qb.x_sub_sum.size();

            qb.x_i8.resize(pc.x_i8_off + static_cast<size_t>(tier_m) * k, 0);
            qb.alpha_x.resize(pc.alpha_off + chunk_m, 0.0f);
            if (has_sub) {
                qb.x_sub_sum.resize(pc.sub_off + static_cast<size_t>(chunk_m) * desc.num_groups, 0);
            }
            pc.dst_rows.reserve(chunk_m);

            for (uint32_t r = 0u; r < chunk_m; ++r) {
                const auto & it = b->items[m_pos + r];
                if (src1_ne1 == 1) {
                    std::memcpy(
                        qb.x_i8.data() + pc.x_i8_off + static_cast<size_t>(r) * k,
                        shared_tok_i8.data() + static_cast<size_t>(it.tok_idx) * k,
                        k);
                    qb.alpha_x[pc.alpha_off + r] = shared_tok_alpha[it.tok_idx];
                    if (has_sub) {
                        std::memcpy(
                            qb.x_sub_sum.data() + pc.sub_off + static_cast<size_t>(r) * desc.num_groups,
                            shared_tok_sub.data() + static_cast<size_t>(it.tok_idx) * desc.num_groups,
                            static_cast<size_t>(desc.num_groups) * sizeof(int32_t));
                    }
                } else {
                    const float *x_ptr = reinterpret_cast<const float *>(
                        src1_bytes + static_cast<size_t>(it.tok_idx) * src1_nb2 +
                        static_cast<size_t>(it.k_idx) * src1_nb1);
                    litenpu_ggml_quant_f32_to_i8_row(
                        x_ptr, k, k,
                        qb.x_i8.data() + pc.x_i8_off + static_cast<size_t>(r) * k,
                        qb.alpha_x.data() + pc.alpha_off + r,
                        nullptr,
                        has_sub ? desc.group_size : 0u,
                        has_sub ? (qb.x_sub_sum.data() + pc.sub_off + static_cast<size_t>(r) * desc.num_groups)
                                : nullptr);
                }
                pc.dst_rows.push_back(reinterpret_cast<float *>(
                    dst_bytes + static_cast<size_t>(it.tok_idx) * dst_nb2 +
                    static_cast<size_t>(it.k_idx) * dst_nb1));
            }
            qb.pieces.push_back(std::move(pc));
            m_pos += chunk_m;
        }
        qbuckets.push_back(std::move(qb));
    }

    std::vector<npu_batch_chunk> tier_batches[GGML_LITENPU_NUM_M_TIERS];
    for (size_t bi = 0u; bi < qbuckets.size(); ++bi) {
        const auto & qb = qbuckets[bi];
        const auto & pin = lookups[npu_lookup_indices[bi]].pin;
        for (const auto & pc : qb.pieces) {
            npu_batch_chunk ch{};
            ch.pin       = pin;
            ch.chunk_m   = pc.chunk_m;
            ch.tier_m    = pc.tier_m;
            ch.x_i8      = qb.x_i8.data() + pc.x_i8_off;
            ch.alpha_x   = qb.alpha_x.data() + pc.alpha_off;
            ch.x_sub_sum = has_sub ? (qb.x_sub_sum.data() + pc.sub_off) : nullptr;
            ch.dst_rows  = pc.dst_rows;
            tier_batches[pc.tier_idx].push_back(std::move(ch));
        }
    }

    auto run_all_npu_tiers = [&]() -> bool {
        for (uint32_t t = 0u; t < GGML_LITENPU_NUM_M_TIERS; ++t) {
            if (!tier_batches[t].empty()) {
                if (!execute_npu_tier_batch(
                        moe, desc, GGML_LITENPU_M_TIERS[t], tier_batches[t])) {
                    return false;
                }
            }
        }
        return true;
    };

    /* Overlap NPU tier batches concurrently with Host CPU cold/overflow buckets. */
    bool npu_ok = true;
    bool cpu_ok = true;
    if (!cpu_jobs.empty()) {
        moe->async_pool.ensure_workers(std::max<uint32_t>(2u, desc.num_shards + 1u));
        auto npu_fn = [&]() {
            npu_ok = run_all_npu_tiers();
        };
        moe_async_task npu_task{};
        moe->async_pool.submit(npu_task, npu_fn);
        cpu_ok = run_cpu_expert_jobs(moe, desc, cpu_jobs);
        npu_task.wait();
    } else {
        npu_ok = run_all_npu_tiers();
    }

    return npu_ok && cpu_ok;
}

static bool compute_mul_mat_id_prefill(
    ggml_litenpu_moe_ctx *moe,
    const moe_tensor_desc &desc,
    const uint8_t        *src1_bytes,
    size_t                src1_nb1,
    size_t                src1_nb2,
    int64_t               src1_ne1,
    const uint8_t        *ids_bytes,
    size_t                ids_nb0,
    size_t                ids_nb1,
    uint8_t              *dst_bytes,
    size_t                dst_nb1,
    size_t                dst_nb2,
    uint32_t              top_k,
    uint32_t              n_tokens)
{
    const uint32_t k = desc.k;
    const uint32_t n = desc.n;
    const bool has_sub = (desc.needs_subblock_bias && desc.num_groups > 0u);

    struct bucket_item {
        uint32_t tok_idx;
        uint32_t k_idx;
    };
    struct expert_bucket {
        uint32_t                 expert_id = 0u;
        std::vector<bucket_item> items;
    };

    std::vector<expert_bucket> all_buckets(desc.n_experts);
    for (uint32_t e = 0u; e < desc.n_experts; ++e) {
        all_buckets[e].expert_id = e;
    }

    for (uint32_t tok = 0u; tok < n_tokens; ++tok) {
        for (uint32_t ki = 0u; ki < top_k; ++ki) {
            const int32_t eid = *reinterpret_cast<const int32_t *>(
                ids_bytes + static_cast<size_t>(tok) * ids_nb1 + static_cast<size_t>(ki) * ids_nb0);
            if (eid == -1) {
                float *dst_row = reinterpret_cast<float *>(
                    dst_bytes + static_cast<size_t>(tok) * dst_nb2 + static_cast<size_t>(ki) * dst_nb1);
                std::memset(dst_row, 0, static_cast<size_t>(n) * sizeof(float));
                continue;
            }
            if (eid < 0 || static_cast<uint32_t>(eid) >= desc.n_experts) {
                return false;
            }
            all_buckets[static_cast<uint32_t>(eid)].items.push_back(bucket_item{ tok, ki });
        }
    }

    std::vector<const expert_bucket *> active_buckets;
    active_buckets.reserve(desc.n_experts);
    size_t total_rows = 0u;
    for (const auto & b : all_buckets) {
        if (!b.items.empty()) {
            active_buckets.push_back(&b);
            total_rows += b.items.size();
        }
    }
    if (active_buckets.empty()) {
        return true;
    }

    /* Sort active buckets by bucket size B_e descending (largest buckets prefer NPU). */
    std::sort(active_buckets.begin(), active_buckets.end(),
              [](const expert_bucket *a, const expert_bucket *b) {
                  if (a->items.size() != b->items.size()) {
                      return a->items.size() > b->items.size();
                  }
                  return a->expert_id < b->expert_id;
              });

    auto bucket_to_cpu_job = [&](const expert_bucket *b) -> cpu_expert_job {
        cpu_expert_job job{};
        job.expert_id = b->expert_id;
        job.x_ptrs.reserve(b->items.size());
        job.y_ptrs.reserve(b->items.size());
        for (const auto & it : b->items) {
            const uint32_t b_row = (src1_ne1 == 1) ? 0u : it.k_idx;
            job.x_ptrs.push_back(reinterpret_cast<const float *>(
                src1_bytes + static_cast<size_t>(it.tok_idx) * src1_nb2 + static_cast<size_t>(b_row) * src1_nb1));
            job.y_ptrs.push_back(reinterpret_cast<float *>(
                dst_bytes + static_cast<size_t>(it.tok_idx) * dst_nb2 + static_cast<size_t>(it.k_idx) * dst_nb1));
        }
        return job;
    };

    litenpu_moe_cache_t *cache = moe->cache;
    if (cache == nullptr) {
        std::vector<cpu_expert_job> cpu_jobs;
        cpu_jobs.reserve(active_buckets.size());
        for (const auto *b : active_buckets) {
            cpu_jobs.push_back(bucket_to_cpu_job(b));
        }
        return run_cpu_expert_jobs(moe, desc, cpu_jobs);
    }

    /* Determine NPU vs CPU bucket split using the device's Fiddler mode / cap. */
    litenpu_moe_cache_info_t cinfo{};
    (void)litenpu_moe_cache_get_info(cache, &cinfo);

    std::vector<const expert_bucket *> npu_buckets;
    std::vector<cpu_expert_job>        cpu_jobs;
    if (cinfo.has_npu_cap_override && cinfo.npu_cap_override == 0u) {
        for (const auto *b : active_buckets) {
            cpu_jobs.push_back(bucket_to_cpu_job(b));
        }
        return run_cpu_expert_jobs(moe, desc, cpu_jobs);
    }

    litenpu_moe_sched_mode_t eff_mode = cinfo.sched_mode;
    if (eff_mode == LITENPU_MOE_SCHED_AUTO) {
        eff_mode = (moe->bw_npu_gbps > 2.0 * moe->bw_cpu_gbps)
                       ? LITENPU_MOE_SCHED_NPU_FIRST
                       : LITENPU_MOE_SCHED_ADDITIVE;
    }

    if (eff_mode == LITENPU_MOE_SCHED_NPU_FIRST) {
        npu_buckets = active_buckets;
    } else {
        /* ADDITIVE: assign largest buckets up to Fiddler bandwidth ratio to NPU, rest to CPU. */
        const double share = moe->bw_npu_gbps / std::max(1e-6, moe->bw_npu_gbps + moe->bw_cpu_gbps);
        const size_t target_npu_rows = std::max<size_t>(
            1u, static_cast<size_t>(std::llround(share * static_cast<double>(total_rows))));
        size_t assigned_rows = 0u;
        for (const auto *b : active_buckets) {
            if (npu_buckets.empty() || assigned_rows < target_npu_rows) {
                npu_buckets.push_back(b);
                assigned_rows += b->items.size();
            } else {
                cpu_jobs.push_back(bucket_to_cpu_job(b));
            }
        }
    }

    /* Enter Prefill whole-card pooling mode (RAII guard guarantees `end_prefill`). */
    bool fits_whole_layer = false;
    const int bp_rc = litenpu_moe_cache_begin_prefill(cache, desc.layer_id, &fits_whole_layer);
    if (bp_rc != LITENPU_OK) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: begin_prefill failed: %s\n",
                     moe->dev_ctx->moe_name.c_str(), litenpu_strerror(bp_rc));
        return false;
    }
    struct prefill_guard {
        litenpu_moe_cache_t *c;
        ~prefill_guard() {
            if (c != nullptr) {
                (void)litenpu_moe_cache_end_prefill(c);
            }
        }
    } guard{ cache };

    /* Helper to quantize and chunk a single bucket into M-tier pieces. */
    struct quantized_bucket {
        std::vector<int8_t>  x_i8;
        std::vector<float>   alpha_x;
        std::vector<int32_t> x_sub_sum;
        struct piece {
            uint32_t             tier_idx;
            uint32_t             tier_m;
            uint32_t             chunk_m;
            size_t               x_i8_off;
            size_t               alpha_off;
            size_t               sub_off;
            std::vector<float *> dst_rows;
        };
        std::vector<piece> pieces;
    };

    const uint64_t dev_vram_total =
        (moe->dev_ctx->hw_info.mem_total_bytes != 0ULL)
            ? moe->dev_ctx->hw_info.mem_total_bytes
            : moe->dev_ctx->hw_info.vram_bytes;
    const uint32_t moe_max_tier_m =
        (dev_vram_total >= 512ULL * 1024ULL * 1024ULL) ? 64u : 32u;

    auto quantize_bucket = [&](const expert_bucket *b) -> quantized_bucket {
        quantized_bucket qb{};
        const uint32_t total_m = static_cast<uint32_t>(b->items.size());
        uint32_t m_pos = 0u;
        while (m_pos < total_m) {
            uint32_t tier_m = 1u;
            uint32_t chunk_m = 1u;
            const uint32_t tier_idx = ggml_litenpu_plan_cache::select_m_tier_capped(
                total_m - m_pos, moe_max_tier_m, &tier_m, &chunk_m);

            quantized_bucket::piece pc{};
            pc.tier_idx  = tier_idx;
            pc.tier_m    = tier_m;
            pc.chunk_m   = chunk_m;
            pc.x_i8_off  = qb.x_i8.size();
            pc.alpha_off = qb.alpha_x.size();
            pc.sub_off   = qb.x_sub_sum.size();

            qb.x_i8.resize(pc.x_i8_off + static_cast<size_t>(tier_m) * k, 0);
            qb.alpha_x.resize(pc.alpha_off + chunk_m, 0.0f);
            if (has_sub) {
                qb.x_sub_sum.resize(pc.sub_off + static_cast<size_t>(chunk_m) * desc.num_groups, 0);
            }
            pc.dst_rows.reserve(chunk_m);

            for (uint32_t r = 0u; r < chunk_m; ++r) {
                const auto & it = b->items[m_pos + r];
                const uint32_t b_row = (src1_ne1 == 1) ? 0u : it.k_idx;
                const float *x_ptr = reinterpret_cast<const float *>(
                    src1_bytes + static_cast<size_t>(it.tok_idx) * src1_nb2 +
                    static_cast<size_t>(b_row) * src1_nb1);
                litenpu_ggml_quant_f32_to_i8_row(
                    x_ptr, k, k,
                    qb.x_i8.data() + pc.x_i8_off + static_cast<size_t>(r) * k,
                    qb.alpha_x.data() + pc.alpha_off + r,
                    nullptr,
                    has_sub ? desc.group_size : 0u,
                    has_sub ? (qb.x_sub_sum.data() + pc.sub_off + static_cast<size_t>(r) * desc.num_groups)
                            : nullptr);
                pc.dst_rows.push_back(reinterpret_cast<float *>(
                    dst_bytes + static_cast<size_t>(it.tok_idx) * dst_nb2 +
                    static_cast<size_t>(it.k_idx) * dst_nb1));
            }
            qb.pieces.push_back(std::move(pc));
            m_pos += chunk_m;
        }
        return qb;
    };

    const bool use_whole_layer_pool = fits_whole_layer && (cinfo.total_slots >= npu_buckets.size());
    const bool use_ping_pong =
        !use_whole_layer_pool && (cinfo.ping_pong_slots >= LITENPU_MOE_PING_PONG_SLOTS);
    if (!use_whole_layer_pool && !use_ping_pong) {
        /* Neither slab pool nor Ping-Pong available: compute all buckets on CPU cleanly. */
        for (const auto *b : npu_buckets) {
            cpu_jobs.push_back(bucket_to_cpu_job(b));
        }
        return run_cpu_expert_jobs(moe, desc, cpu_jobs);
    }

    /* Launch CPU buckets concurrently via `async_pool` while NPU processes `npu_buckets`. */
    bool cpu_ok = true;
    auto cpu_fn = [&]() {
        cpu_ok = run_cpu_expert_jobs(moe, desc, cpu_jobs);
    };
    moe_async_task cpu_task{};
    if (!cpu_jobs.empty()) {
        moe->async_pool.ensure_workers(std::max<uint32_t>(2u, desc.num_shards + 1u));
        moe->async_pool.submit(cpu_task, cpu_fn);
    }

    bool npu_ok = true;

    if (use_whole_layer_pool) {
        /* Whole-layer pooled Prefill: pin all active NPU experts in card slab pool and batch by M-tier. */
        std::vector<litenpu_moe_slot_pin_t> pins;
        pins.reserve(npu_buckets.size());
        std::vector<quantized_bucket> qbuckets;
        qbuckets.reserve(npu_buckets.size());

        for (const auto *b : npu_buckets) {
            litenpu_moe_slot_pin_t pin{};
            const int rc = litenpu_moe_cache_prefill_acquire(
                cache, b->expert_id, nullptr, 0ULL, nullptr, &pin);
            if (rc != LITENPU_OK) {
                npu_ok = false;
                break;
            }
            pins.push_back(pin);
            qbuckets.push_back(quantize_bucket(b));
        }

        if (npu_ok) {
            std::vector<npu_batch_chunk> tier_batches[GGML_LITENPU_NUM_M_TIERS];
            for (size_t bi = 0u; bi < qbuckets.size(); ++bi) {
                const auto & qb = qbuckets[bi];
                for (const auto & pc : qb.pieces) {
                    npu_batch_chunk ch{};
                    ch.pin       = pins[bi];
                    ch.chunk_m   = pc.chunk_m;
                    ch.tier_m    = pc.tier_m;
                    ch.x_i8      = qb.x_i8.data() + pc.x_i8_off;
                    ch.alpha_x   = qb.alpha_x.data() + pc.alpha_off;
                    ch.x_sub_sum = has_sub ? (qb.x_sub_sum.data() + pc.sub_off) : nullptr;
                    ch.dst_rows  = pc.dst_rows;
                    tier_batches[pc.tier_idx].push_back(std::move(ch));
                }
            }
            for (uint32_t t = 0u; t < GGML_LITENPU_NUM_M_TIERS && npu_ok; ++t) {
                if (!tier_batches[t].empty()) {
                    npu_ok = execute_npu_tier_batch(
                        moe, desc, GGML_LITENPU_M_TIERS[t], tier_batches[t]);
                }
            }
        }

        for (const auto & p : pins) {
            (void)litenpu_moe_cache_unpin(cache, &p);
        }
    } else {
        /* Overflow Prefill: 2-slot Ping-Pong double-buffering overlapping repack+DMA with NPU exec! */
        moe->async_pool.ensure_workers(std::max<uint32_t>(2u, desc.num_shards + 1u));
        litenpu_moe_slot_pin_t cur_pin{};
        bool has_cur = false;
        if (!npu_buckets.empty()) {
            const int rc = litenpu_moe_cache_ping_pong_acquire(
                cache, 0u, desc.layer_id, npu_buckets[0]->expert_id,
                nullptr, 0ULL, nullptr, &cur_pin);
            if (rc == LITENPU_OK) {
                has_cur = true;
            } else {
                npu_ok = false;
            }
        }

        for (size_t bi = 0u; bi < npu_buckets.size() && npu_ok && has_cur; ++bi) {
            const auto qb = quantize_bucket(npu_buckets[bi]);

            /* Pre-stage next bucket into the opposite parity Ping-Pong BO concurrently! */
            litenpu_moe_slot_pin_t next_pin{};
            bool has_next = false;
            int next_rc = LITENPU_OK;
            uint32_t next_parity = 0u;
            uint32_t next_eid = 0u;
            auto stage_fn = [&]() {
                next_rc = litenpu_moe_cache_ping_pong_acquire(
                    cache, next_parity, desc.layer_id, next_eid,
                    nullptr, 0ULL, nullptr, &next_pin);
                if (next_rc == LITENPU_OK) {
                    has_next = true;
                }
            };
            moe_async_task stage_task{};
            const bool launched_next = (bi + 1u < npu_buckets.size());
            if (launched_next) {
                next_parity = static_cast<uint32_t>((bi + 1u) & 1u);
                next_eid    = npu_buckets[bi + 1u]->expert_id;
                moe->async_pool.submit(stage_task, stage_fn);
            }

            std::vector<npu_batch_chunk> tier_batches[GGML_LITENPU_NUM_M_TIERS];
            for (const auto & pc : qb.pieces) {
                npu_batch_chunk ch{};
                ch.pin       = cur_pin;
                ch.chunk_m   = pc.chunk_m;
                ch.tier_m    = pc.tier_m;
                ch.x_i8      = qb.x_i8.data() + pc.x_i8_off;
                ch.alpha_x   = qb.alpha_x.data() + pc.alpha_off;
                ch.x_sub_sum = has_sub ? (qb.x_sub_sum.data() + pc.sub_off) : nullptr;
                ch.dst_rows  = pc.dst_rows;
                tier_batches[pc.tier_idx].push_back(std::move(ch));
            }
            for (uint32_t t = 0u; t < GGML_LITENPU_NUM_M_TIERS && npu_ok; ++t) {
                if (!tier_batches[t].empty()) {
                    npu_ok = execute_npu_tier_batch(
                        moe, desc, GGML_LITENPU_M_TIERS[t], tier_batches[t]);
                }
            }

            (void)litenpu_moe_cache_unpin(cache, &cur_pin);
            has_cur = false;

            if (launched_next) {
                stage_task.wait();
                if (next_rc != LITENPU_OK) {
                    npu_ok = false;
                } else if (has_next) {
                    cur_pin = next_pin;
                    has_cur = true;
                }
            }
        }
        if (has_cur) {
            (void)litenpu_moe_cache_unpin(cache, &cur_pin);
        }
    }

    cpu_task.wait();
    return npu_ok && cpu_ok;
}

} /* namespace */

/* Public Cross-Module Hooks Declared in `ggml_litenpu_internal.h` ------------------------------ */

void ggml_litenpu_init_moe(ggml_litenpu_device_ctx *dev_ctx, ggml_backend_reg_t owner_reg) {
    if (dev_ctx == nullptr) {
        return;
    }
    dev_ctx->moe_name        = dev_ctx->name + "_MoE";
    dev_ctx->moe_description = dev_ctx->name + " Host-Backed MoE Expert Buffer";

    dev_ctx->moe_buft.iface   = g_litenpu_moe_buft_i;
    dev_ctx->moe_buft.device  = &dev_ctx->ggml_dev;
    dev_ctx->moe_buft.context = dev_ctx;

    dev_ctx->moe_extra_bufts[0] = &dev_ctx->moe_buft;
    dev_ctx->moe_extra_bufts[1] = nullptr;

    dev_ctx->moe_ggml_dev.iface   = g_litenpu_moe_device_i;
    dev_ctx->moe_ggml_dev.reg     = owner_reg;
    dev_ctx->moe_ggml_dev.context = dev_ctx;

    dev_ctx->moe_ctx = new ggml_litenpu_moe_ctx(dev_ctx);
}

void ggml_litenpu_destroy_moe(ggml_litenpu_device_ctx *dev_ctx) {
    if (dev_ctx == nullptr) {
        return;
    }
    delete dev_ctx->moe_ctx;
    dev_ctx->moe_ctx = nullptr;
}

bool ggml_litenpu_buft_is_litenpu_moe(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_litenpu_moe_buft_get_name;
}

bool ggml_litenpu_is_supported_moe_weight_tensor(
    const ggml_litenpu_device_ctx *dev_ctx,
    const struct ggml_tensor      *tensor,
    litenpu_gguf_qtype_t          *qtype_out)
{
    if (dev_ctx == nullptr || tensor == nullptr) {
        return false;
    }
    litenpu_gguf_qtype_t qtype = LITENPU_GGUF_QTYPE_Q4_0;
    if (!ggml_litenpu_map_ggml_qtype(tensor->type, &qtype)) {
        return false;
    }
    const uint8_t target_w_dt = litenpu_repack_target_w_dtype(qtype);
    if ((target_w_dt == LITENPU_DTYPE_UINT4 || target_w_dt == LITENPU_DTYPE_INT4) &&
        !dev_ctx->supports_lowbit) {
        return false;
    }
    if (tensor->ne[3] != 1 || tensor->ne[2] < 1) {
        return false;
    }
    if (tensor->ne[0] < 32 || tensor->ne[1] < 1) {
        return false;
    }
    if (tensor->ne[0] > 65535 || tensor->ne[1] > 65535 || tensor->ne[2] > 65535) {
        return false;
    }
    const uint32_t k = static_cast<uint32_t>(tensor->ne[0]);
    const uint32_t n = static_cast<uint32_t>(tensor->ne[1]);
    const uint32_t block_elems = litenpu_repack_gguf_block_elems(qtype);
    if (block_elems == 0u || (k % block_elems) != 0u) {
        return false;
    }
    if (!ggml_is_contiguous(tensor)) {
        return false;
    }

    litenpu_repack_geom_t geom{};
    litenpu_repack_geom_from_hw_info(&dev_ctx->hw_info, 0u, &geom);
    size_t packed_bytes = 0u;
    uint32_t n_pad = 0u;
    uint32_t k_pad = 0u;
    uint32_t num_groups = 0u;
    if (litenpu_repack_packed_bytes(
            qtype, n, k, &geom, &packed_bytes, &n_pad, &k_pad, &num_groups) != LITENPU_OK) {
        return false;
    }
    if (n_pad > 65535u || k_pad > 65535u || packed_bytes == 0u) {
        return false;
    }
    if (qtype_out != nullptr) {
        *qtype_out = qtype;
    }
    return true;
}

bool ggml_litenpu_moe_supports_op(
    const ggml_litenpu_device_ctx *dev_ctx,
    const struct ggml_tensor      *op)
{
    if (dev_ctx == nullptr || op == nullptr || op->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const struct ggml_tensor *src0 = op->src[0]; /* [K, N, n_experts] */
    const struct ggml_tensor *src1 = op->src[1]; /* [K, top_k or 1, n_tokens] */
    const struct ggml_tensor *ids  = op->src[2]; /* [top_k, n_tokens] */
    if (src0 == nullptr || src1 == nullptr || ids == nullptr) {
        return false;
    }
    /* Reject external scale tensor (`src[3]`) and Hadamard hint. */
    if (op->src[3] != nullptr || op->op_params[1] == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] ||
        (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) ||
        src1->ne[2] != ids->ne[1] ||
        ids->ne[0] < 1 || ids->ne[1] < 1) {
        return false;
    }
    if (op->ne[0] != src0->ne[1] || op->ne[1] != ids->ne[0] || op->ne[2] != ids->ne[1]) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) || op->nb[0] != sizeof(float)) {
        return false;
    }
    /* Allow strided `ids` (e.g. `ggml_argsort_top_k` view where `nb[1] >= top_k * sizeof(int32_t)`),
     * strided `src1`, and strided `dst` on both Host CPU buffers and Host-RAM-backed `LiteNPU<i>`
     * raw buffers, while rejecting malformed/overlapping strides or foreign non-host buffers. */
    if (ids->ne[1] > 1 && ids->nb[1] < static_cast<size_t>(ids->ne[0]) * sizeof(int32_t)) {
        return false;
    }
    if ((src1->ne[1] > 1 && src1->nb[1] < static_cast<size_t>(src1->ne[0]) * sizeof(float)) ||
        (src1->ne[2] > 1 && src1->nb[2] < static_cast<size_t>(src1->ne[1]) * src1->nb[1])) {
        return false;
    }
    if ((op->ne[1] > 1 && op->nb[1] < static_cast<size_t>(op->ne[0]) * sizeof(float)) ||
        (op->ne[2] > 1 && op->nb[2] < static_cast<size_t>(op->ne[1]) * op->nb[1])) {
        return false;
    }
    auto is_foreign_non_host_buf = [](const struct ggml_tensor *t) -> bool {
        ggml_backend_buffer_t buf = resolve_tensor_buffer(t);
        if (buf == nullptr || ggml_backend_buffer_is_host(buf)) {
            return false;
        }
        return !ggml_litenpu_buft_is_litenpu(buf->buft);
    };
    if (is_foreign_non_host_buf(src1) || is_foreign_non_host_buf(ids) || is_foreign_non_host_buf(op)) {
        return false;
    }
    if (!ggml_litenpu_is_supported_moe_weight_tensor(dev_ctx, src0, nullptr)) {
        return false;
    }

    /* Strictly require 3D expert weights to live in THIS device's `LiteNPU<i>_MoE` host buffer
     * (rejects `LiteNPU<i>` VRAM buft so experts never flood VRAM, rejects CPU buft so `--cpu-moe`
     * runs on `ggml-cpu`, and rejects other cards' `LiteNPU<j>_MoE` for multi-card isolation). */
    ggml_backend_buffer_t src0_buf = resolve_tensor_buffer(src0);
    if (src0_buf != nullptr && src0_buf->buft != &dev_ctx->moe_buft) {
        return false;
    }
    return true;
}

static inline size_t tensor_nd_span_bytes(const struct ggml_tensor *t) noexcept {
    if (t == nullptr || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) {
        return 0u;
    }
    const size_t elem_b = ggml_type_size(t->type);
    const size_t last_off =
        static_cast<size_t>(t->ne[0] - 1) * t->nb[0] +
        static_cast<size_t>(t->ne[1] - 1) * t->nb[1] +
        static_cast<size_t>(t->ne[2] - 1) * t->nb[2] +
        static_cast<size_t>(t->ne[3] - 1) * t->nb[3];
    return last_off + elem_b;
}

bool ggml_litenpu_compute_mul_mat_id(
    ggml_litenpu_backend_ctx *bctx,
    struct ggml_tensor       *dst)
{
    if (bctx == nullptr || bctx->dev_ctx == nullptr || bctx->dev_ctx->moe_ctx == nullptr ||
        dst == nullptr) {
        return false;
    }
    ggml_litenpu_device_ctx *dev_ctx = bctx->dev_ctx;
    ggml_litenpu_moe_ctx    *moe     = dev_ctx->moe_ctx;

    const struct ggml_tensor *src0 = dst->src[0];
    const struct ggml_tensor *src1 = dst->src[1];
    const struct ggml_tensor *ids  = dst->src[2];
    if (!ggml_litenpu_moe_supports_op(dev_ctx, dst)) {
        return false;
    }
    if (src0->data == nullptr) {
        return false;
    }

    uint32_t layer_id = 0u;
    if (!moe->register_tensor(src0, &layer_id)) {
        return false;
    }
    moe_tensor_desc desc{};
    if (!moe->copy_tensor_desc(layer_id, &desc)) {
        return false;
    }

    const uint32_t top_k    = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
    const int64_t  src1_ne1 = src1->ne[1];

    /* Resolve `src1` (activations F32) directly in Host RAM, preserving exact `nb[1]` / `nb[2]`. */
    const uint8_t *src1_bytes = nullptr;
    const size_t src1_nb1 = src1->nb[1];
    const size_t src1_nb2 = src1->nb[2];
    ggml_backend_buffer_t src1_buf = resolve_tensor_buffer(src1);
    if (src1_buf == nullptr || ggml_backend_buffer_is_host(src1_buf)) {
        src1_bytes = static_cast<const uint8_t *>(src1->data);
    } else if (ggml_litenpu_buft_is_litenpu(src1_buf->buft)) {
        src1_bytes = static_cast<const uint8_t *>(
            ggml_litenpu_buffer_get_raw_host_ptr(src1, tensor_nd_span_bytes(src1), true));
    } else {
        return false;
    }
    if (src1_bytes == nullptr) {
        return false;
    }

    /* Resolve `ids` (router indices I32) directly in Host RAM, preserving exact `nb[0]` / `nb[1]`. */
    const uint8_t *ids_bytes = nullptr;
    const size_t ids_nb0 = ids->nb[0];
    const size_t ids_nb1 = ids->nb[1];
    ggml_backend_buffer_t ids_buf = resolve_tensor_buffer(ids);
    if (ids_buf == nullptr || ggml_backend_buffer_is_host(ids_buf)) {
        ids_bytes = static_cast<const uint8_t *>(ids->data);
    } else if (ggml_litenpu_buft_is_litenpu(ids_buf->buft)) {
        ids_bytes = static_cast<const uint8_t *>(
            ggml_litenpu_buffer_get_raw_host_ptr(ids, tensor_nd_span_bytes(ids), true));
    } else {
        return false;
    }
    if (ids_bytes == nullptr) {
        return false;
    }

    /* Resolve `dst` (output F32) directly in Host RAM, preserving exact `nb[1]` / `nb[2]`. */
    uint8_t *dst_bytes = nullptr;
    const size_t dst_nb1 = dst->nb[1];
    const size_t dst_nb2 = dst->nb[2];
    ggml_backend_buffer_t dst_buf = resolve_tensor_buffer(dst);
    if (dst_buf == nullptr || ggml_backend_buffer_is_host(dst_buf)) {
        dst_bytes = static_cast<uint8_t *>(dst->data);
    } else if (ggml_litenpu_buft_is_litenpu(dst_buf->buft)) {
        dst_bytes = static_cast<uint8_t *>(
            ggml_litenpu_buffer_get_raw_host_ptr(dst, tensor_nd_span_bytes(dst), true));
    } else {
        return false;
    }
    if (dst_bytes == nullptr) {
        return false;
    }

    std::lock_guard<std::mutex> dev_lock(dev_ctx->exec_mutex);

    if (!moe->ensure_cache_ready()) {
        return false;
    }

    bool ok = false;
    if (n_tokens == 1u) {
        ok = compute_mul_mat_id_decode(
            moe, desc,
            src1_bytes, src1_nb1, src1_ne1,
            reinterpret_cast<const int32_t *>(ids_bytes), ids_nb0,
            dst_bytes, dst_nb1,
            top_k);
    } else if (n_tokens <= GGML_LITENPU_MOE_BATCHED_DECODE_MAX_TOKENS) {
        ok = compute_mul_mat_id_batched_decode(
            moe, desc,
            src1_bytes, src1_nb1, src1_nb2, src1_ne1,
            ids_bytes, ids_nb0, ids_nb1,
            dst_bytes, dst_nb1, dst_nb2,
            top_k, n_tokens);
    } else {
        ok = compute_mul_mat_id_prefill(
            moe, desc,
            src1_bytes, src1_nb1, src1_nb2, src1_ne1,
            ids_bytes, ids_nb0, ids_nb1,
            dst_bytes, dst_nb1, dst_nb2,
            top_k, n_tokens);
    }

    moe->sample_vram_peak();
    return ok;
}

static ggml_litenpu_device_ctx *resolve_dev_ctx_from_ggml_dev(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->context == nullptr) {
        return nullptr;
    }
    if (dev->iface.get_buffer_type == moe_dev_get_buffer_type) {
        return static_cast<ggml_litenpu_device_ctx *>(dev->context);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (ggml_litenpu_buft_is_litenpu(buft)) {
        return static_cast<ggml_litenpu_device_ctx *>(dev->context);
    }
    return nullptr;
}

bool ggml_litenpu_get_moe_telemetry(
    ggml_backend_dev_t dev,
    void              *out,
    size_t             out_bytes)
{
    if (out == nullptr || out_bytes != sizeof(ggml_litenpu_moe_telemetry)) {
        return false;
    }
    ggml_litenpu_device_ctx *dev_ctx = resolve_dev_ctx_from_ggml_dev(dev);
    if (dev_ctx == nullptr || dev_ctx->moe_ctx == nullptr) {
        return false;
    }
    dev_ctx->moe_ctx->fill_telemetry(static_cast<ggml_litenpu_moe_telemetry *>(out));
    return true;
}

bool ggml_litenpu_moe_flush_bg(ggml_backend_dev_t dev) {
    ggml_litenpu_device_ctx *dev_ctx = resolve_dev_ctx_from_ggml_dev(dev);
    if (dev_ctx == nullptr || dev_ctx->moe_ctx == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> dev_lock(dev_ctx->exec_mutex);
    if (dev_ctx->moe_ctx->cache != nullptr) {
        return litenpu_moe_cache_flush_bg(dev_ctx->moe_ctx->cache) == LITENPU_OK;
    }
    return true;
}
