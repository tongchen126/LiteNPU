/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Adapter-local shared internal declarations for the external `llama.cpp`
 * `libggml-litenpu.so` plugin backend (Stage 4 / WP4C; extensible for Stage 6
 * WP6B `LiteNPU<i>_MoE` + `GGML_OP_MUL_MAT_ID`).
 *
 * Coupling invariants:
 *   - Includes ONLY public `litenpu.h` (never `litenpu_monitor.h` directly and
 *     never `driver/include/internal`, `driver/kernel`, `compiler/`, or
 *     `core/`), `adapters/common/` public headers, upstream `ggml` headers,
 *     and standard C++17 headers.
 *   - Zero global mutable singleton state: every `LiteNPU<i>` device owns an
 *     independent `ggml_litenpu_device_ctx` instance.
 */

#ifndef LITENPU_ADAPTERS_GGML_GGML_LITENPU_INTERNAL_H
#define LITENPU_ADAPTERS_GGML_GGML_LITENPU_INTERNAL_H

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include "litenpu.h"
#include "litenpu_w4_repack.h"
#include "litenpu_ggml_quant_simd.h"
#include "litenpu_moe_cache.h"

/* Constants ------------------------------------------------------------------------------------ */

static constexpr uint32_t GGML_LITENPU_MAX_DEVICES           = LITENPU_MONITOR_MAX_DEVICES;
static constexpr uint32_t GGML_LITENPU_MAX_SHARDS            = LITENPU_MAX_CORES;
static constexpr uint32_t GGML_LITENPU_NUM_M_TIERS           = 9u;
static constexpr uint32_t GGML_LITENPU_M_TIERS[GGML_LITENPU_NUM_M_TIERS] = {
    1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u
};
static constexpr uint64_t GGML_LITENPU_BO_IO_CHUNK_BYTES     = 256ULL * 1024ULL * 1024ULL; /* <= 256 MiB */
static constexpr size_t   GGML_LITENPU_DEFAULT_LRU_TEMPLATES = 48u;

/* Persistent Per-Device Lightweight Thread Pools (Zero Global Mutable State) ------------------- */

/* Leaf parallel-for pool (caller participates alongside persistent workers; never nests). */
class ggml_litenpu_parallel_pool {
public:
    ggml_litenpu_parallel_pool() = default;
    ~ggml_litenpu_parallel_pool() { shutdown(); }

    ggml_litenpu_parallel_pool(const ggml_litenpu_parallel_pool &) = delete;
    ggml_litenpu_parallel_pool & operator=(const ggml_litenpu_parallel_pool &) = delete;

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
    bool                     stop_         = false;
    uint64_t                 gen_          = 0ULL;
    void                   (*task_fn_)(void *, size_t) = nullptr;
    void                    *task_ctx_     = nullptr;
    size_t                   task_count_   = 0u;
    std::atomic<size_t>      next_idx_{ 0u };
    uint32_t                 active_limit_ = 0u;
    uint32_t                 remaining_    = 0u;
};

struct ggml_litenpu_async_task {
    void (*fn)(void *) = nullptr;
    void  *ctx         = nullptr;
    /* State machine for lock-free fast-path completion without UAF:
     *   0 = running, 1 = waiter asleep on cv, 2 = done (worker finished touching task). */
    std::atomic<uint32_t>   state{ 2u };
    std::mutex              mu;
    std::condition_variable cv;
    bool                    notified = false;

    void signal_done() {
        const uint32_t prev = state.exchange(2u, std::memory_order_acq_rel);
        if (prev == 1u) {
            std::lock_guard<std::mutex> lk(mu);
            notified = true;
            cv.notify_one();
        }
    }

    void wait() {
        for (uint32_t spin = 0u; spin < 4096u; ++spin) {
            if (state.load(std::memory_order_acquire) == 2u) {
                return;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
            __asm__ volatile("yield" ::: "memory");
#endif
        }
        std::unique_lock<std::mutex> lk(mu);
        uint32_t expected = 0u;
        if (state.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
            cv.wait(lk, [&]() { return notified; });
        }
    }
};

class ggml_litenpu_async_pool {
public:
    ggml_litenpu_async_pool() = default;
    ~ggml_litenpu_async_pool() { shutdown(); }

    ggml_litenpu_async_pool(const ggml_litenpu_async_pool &) = delete;
    ggml_litenpu_async_pool & operator=(const ggml_litenpu_async_pool &) = delete;

    void ensure_workers(uint32_t want_workers) {
        if (worker_count_.load(std::memory_order_acquire) >= want_workers) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || workers_.size() >= want_workers) {
            return;
        }
        while (workers_.size() < want_workers) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
        worker_count_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    }

    template <typename Fn>
    void submit(ggml_litenpu_async_task & task, Fn & fn) {
        task.fn = [](void *p) { (*static_cast<Fn *>(p))(); };
        task.ctx = &fn;
        task.notified = false;
        task.state.store(0u, std::memory_order_relaxed);
        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ || workers_.empty()) {
                /* Fallback inline execution if stopped or no workers exist. */
                fn();
                task.state.store(2u, std::memory_order_release);
                return;
            }
            queue_.push_back(&task);
            pending_count_.fetch_add(1u, std::memory_order_release);
            need_notify = (sleeping_workers_ > 0u);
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
        worker_count_.store(0u, std::memory_order_release);
    }

private:
    void worker_loop() {
        while (true) {
            ggml_litenpu_async_task *task = nullptr;
            /* Brief spin between closely-spaced decode ops to avoid ~45 us futex wakeup. */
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

    std::mutex                             mu_;
    std::condition_variable                cv_;
    std::deque<ggml_litenpu_async_task *>  queue_;
    std::vector<std::thread>               workers_;
    std::atomic<uint32_t>                  worker_count_{ 0u };
    std::atomic<uint32_t>                  pending_count_{ 0u };
    std::atomic<bool>                      stop_flag_{ false };
    uint32_t                               sleeping_workers_ = 0u;
    bool                                   stop_ = false;
};

/* Forward Declarations ------------------------------------------------------------------------- */

struct ggml_litenpu_device_ctx;
struct ggml_litenpu_buffer_ctx;
struct ggml_litenpu_weight_tensor;
struct ggml_litenpu_weight_shard;
struct ggml_litenpu_moe_ctx;
class  ggml_litenpu_plan_cache;

/* Per-Device MoE Telemetry Snapshot (C-ABI POD, Queryable via `get_proc_address`) -------------- */

struct ggml_litenpu_moe_telemetry {
    uint32_t struct_size;
    uint32_t sched_mode;
    uint32_t last_k_npu_cap;
    uint32_t total_slots;
    uint32_t decode_slots_per_layer;
    uint32_t ping_pong_slots;
    uint64_t vram_total_bytes;
    uint64_t vram_peak_bytes;
    uint64_t allocated_slab_bytes;
    uint64_t ping_pong_bytes;
    uint64_t decode_lookups;
    uint64_t decode_hits;
    uint64_t decode_misses;
    uint64_t decode_npu_experts;
    uint64_t decode_cpu_experts;
    uint64_t decode_pcie_weight_bytes;
    uint64_t prefill_lookups;
    uint64_t prefill_hits;
    uint64_t prefill_loads;
    uint64_t ping_pong_loads;
    uint64_t bg_promotions_enqueued;
    uint64_t bg_promotions_completed;
    uint64_t evictions;
    uint64_t failed_jobs;
};

/* Plan Cache Key & Geometry Descriptor --------------------------------------------------------- */

struct ggml_litenpu_plan_key {
    uint32_t k;
    uint32_t n_shard;
    uint8_t  w_dtype;
    uint16_t group_size;
    uint8_t  out_dtype;

    bool operator==(const ggml_litenpu_plan_key & o) const noexcept {
        return k == o.k &&
               n_shard == o.n_shard &&
               w_dtype == o.w_dtype &&
               group_size == o.group_size &&
               out_dtype == o.out_dtype;
    }
};

struct ggml_litenpu_plan_key_hash {
    size_t operator()(const ggml_litenpu_plan_key & k) const noexcept {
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

struct ggml_litenpu_template_key {
    uint32_t k;
    uint32_t n_shard;
    uint8_t  w_dtype;
    uint16_t group_size;
    uint8_t  out_dtype;
    uint32_t tier_m;
    uint32_t preferred_core;

    bool operator==(const ggml_litenpu_template_key & o) const noexcept {
        return k == o.k &&
               n_shard == o.n_shard &&
               w_dtype == o.w_dtype &&
               group_size == o.group_size &&
               out_dtype == o.out_dtype &&
               tier_m == o.tier_m &&
               preferred_core == o.preferred_core;
    }
};

struct ggml_litenpu_template_key_hash {
    size_t operator()(const ggml_litenpu_template_key & k) const noexcept {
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

/* Per-Shard & Per-Weight-Tensor State ---------------------------------------------------------- */

struct ggml_litenpu_weight_shard {
    ggml_litenpu_device_ctx     *dev_ctx = nullptr;
    litenpu_repack_shard_info_t  info{};
    ggml_litenpu_plan_key        plan_key{};
    uint32_t                     shard_idx = 0u;
    uint32_t                     preferred_core = LITENPU_CORE_ANY;
    uint8_t                      int8_fallback_rshift = 0u;

    /* Exact 1x packed weight BO in device VRAM (DEVICE_ONLY when supported, else HOST_VISIBLE).
     * Executed across ALL M-tiers {1..512} via shape-keyed external-weight templates with zero
     * weight duplication and zero persistent host weight copy. */
    litenpu_bo_t                *weight_bo = nullptr;
    uint64_t                     weight_bo_bytes = 0ULL;
};

struct ggml_litenpu_weight_tensor {
    litenpu_gguf_qtype_t qtype = LITENPU_GGUF_QTYPE_Q4_0;
    uint32_t             k = 0u;
    uint32_t             n = 0u;
    uint32_t             group_size = 0u;
    uint32_t             num_groups = 0u;
    uint8_t              w_dtype = 0u;
    uint8_t              out_dtype = 0u;
    bool                 needs_subblock_bias = false;
    uint32_t             num_shards = 0u;
    std::vector<float>   super_scale;    /* length N */
    std::vector<float>   subblock_bias;  /* length N * num_groups (Q4_1 / Q4_K) or empty */
    std::vector<std::unique_ptr<ggml_litenpu_weight_shard>> shards;
};

/* Per-Device Shape-Keyed External-Weight Template Cache ---------------------------------------- */

class ggml_litenpu_plan_cache {
public:
    explicit ggml_litenpu_plan_cache(
        ggml_litenpu_device_ctx *dev_ctx,
        size_t                   max_templates = GGML_LITENPU_DEFAULT_LRU_TEMPLATES);
    ~ggml_litenpu_plan_cache();

    ggml_litenpu_plan_cache(const ggml_litenpu_plan_cache &) = delete;
    ggml_litenpu_plan_cache & operator=(const ggml_litenpu_plan_cache &) = delete;

    /* Select tier index in [0..GGML_LITENPU_NUM_M_TIERS-1] for remaining row count `rem_m`,
     * outputting `tier_m` (1..512) and `chunk_m = min(rem_m, tier_m)`. */
    static uint32_t select_m_tier(uint32_t rem_m, uint32_t *tier_m_out, uint32_t *chunk_m_out);

    /* Same as `select_m_tier`, capped at `max_tier_m` (used for MoE and tight-VRAM step-down). */
    static uint32_t select_m_tier_capped(
        uint32_t  rem_m,
        uint32_t  max_tier_m,
        uint32_t *tier_m_out,
        uint32_t *chunk_m_out);

    static uint8_t compute_int8_fallback_rshift(const ggml_litenpu_plan_key & key);

    /* Acquire a shape-keyed external-weight (`has_external_weights=1`) GEMM template context.
     * Each unique `(K, N_shard, w_dtype, group_size, out_dtype)` owns ONE pinned M=1 donor
     * dummy weight BO shared across all cores and M-tiers; all non-donor templates are LRU-capped. */
    int acquire_template(
        const ggml_litenpu_plan_key     & key,
        uint32_t                          tier_m,
        uint32_t                          preferred_core,
        size_t                            packed_weights_bytes,
        const ggml_litenpu_template_key * protect_keys,
        size_t                            num_protect,
        litenpu_context_t              ** ctx_out,
        litenpu_io_info_t               * in_info_out,
        litenpu_io_info_t               * out_info_out,
        uint8_t                         * int8_rshift_out);

    /* Evict all non-donor (borrower) templates not in `protect_keys` to reclaim VRAM on OOM. */
    void evict_non_donor_templates(
        const ggml_litenpu_template_key * protect_keys,
        size_t                            num_protect);

    /* Per-shape learned maximum feasible `tier_m` (avoids retrying failing large tiers). */
    uint32_t get_shape_max_tier_m(const ggml_litenpu_plan_key & key) const;
    void     set_shape_max_tier_m(const ggml_litenpu_plan_key & key, uint32_t max_tier_m);

    /* Diagnostics for tests/inspection. */
    size_t template_count() const;
    size_t donor_count() const;

private:
    struct template_entry {
        litenpu_model_t   *model = nullptr;
        litenpu_context_t *ctx = nullptr;
        litenpu_io_info_t  in_info{};
        litenpu_io_info_t  out_info{};
        uint8_t            int8_fallback_rshift = 0u;
        bool               is_donor = false;

        ~template_entry() {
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

    int build_ext_gemm_pkg_locked(
        const ggml_litenpu_plan_key & key,
        uint32_t                      tier_m,
        size_t                        packed_weights_bytes,
        uint8_t                       int8_rshift,
        std::vector<uint8_t>         &pkg_out);

    int create_template_locked(
        const ggml_litenpu_template_key & tkey,
        const ggml_litenpu_plan_key     & dkey,
        size_t                            packed_weights_bytes,
        litenpu_model_t                 * donor_model,
        bool                              is_donor,
        template_entry                 ** out_entry);

    void touch_lru_locked(const ggml_litenpu_template_key & tkey);
    void evict_if_needed_locked(
        const ggml_litenpu_template_key * protect_keys,
        size_t                            num_protect);
    size_t evict_unprotected_non_donors_locked(
        const ggml_litenpu_template_key * protect_keys,
        size_t                            num_protect);
    static bool is_protected_key(
        const ggml_litenpu_template_key & key,
        const ggml_litenpu_template_key * protect_keys,
        size_t                            num_protect);

    ggml_litenpu_device_ctx *dev_ctx_ = nullptr;
    size_t                   max_templates_ = GGML_LITENPU_DEFAULT_LRU_TEMPLATES;
    mutable std::mutex       mutex_;

    std::unordered_map<ggml_litenpu_template_key,
                       std::unique_ptr<template_entry>,
                       ggml_litenpu_template_key_hash> templates_;
    std::unordered_map<ggml_litenpu_plan_key,
                       litenpu_model_t *,
                       ggml_litenpu_plan_key_hash>     donor_models_;
    std::unordered_map<ggml_litenpu_plan_key,
                       uint32_t,
                       ggml_litenpu_plan_key_hash>     shape_max_tier_m_;
    std::list<ggml_litenpu_template_key>               lru_list_;
};

/* Per-Device Context (100% Instance-Isolated, Zero Global Mutable State) ----------------------- */

struct ggml_litenpu_device_ctx {
    int                     dev_idx = 0;
    std::string             name;        /* "LiteNPU0", "LiteNPU1", ... */
    std::string             uri;         /* Canonical URI opened */
    std::string             description; /* Dynamic HW summary */
    std::string             pci_bdf;     /* Empty if unknown / mock */

    litenpu_device_t       *dev = nullptr;
    litenpu_hw_info_t       hw_info{};
    litenpu_device_info_t   dev_info{};
    litenpu_bo_alloc_caps_t bo_caps{};

    bool                    supports_int32_out = false;
    bool                    supports_lowbit = false;
    bool                    can_direct_in_bo = false;
    bool                    offload_lm_head = false;
    uint32_t                cpu_threads = 4u;

    ggml_backend_buffer_type buft{};
    ggml_backend_device      ggml_dev{};

    std::unique_ptr<ggml_litenpu_plan_cache> plan_cache;
    std::atomic<uint64_t>   next_virt_addr{ 0x10000000ULL };
    std::mutex              exec_mutex; /* Serializes per-device execution / LRU safety */

    /* Persistent per-device thread pools for dense `MUL_MAT` multi-core shard dispatch
     * and parallel Prefill FP32<->INT8/INT32 quant/dequant (zero global mutable state). */
    ggml_litenpu_parallel_pool dense_cpu_pool;
    ggml_litenpu_async_pool    dense_async_pool;

    /* Reusable per-device shared direct-IO BOs for dense `MUL_MAT` (protected by `exec_mutex`):
     *   - `shared_in_bo`: single `DEVICE_ONLY` BO uploaded ONCE and shared across all shards
     *     (halves PCIe H2C `x_i8` traffic on 2-core devices and avoids per-template in_stage_bo).
     *   - `shared_out_bo[s]`: reusable `HOST_VISIBLE` per-shard output BOs avoiding per-template
     *     `batch_out_stage_bo` VRAM and host output `memcpy`. */
    litenpu_bo_t           *shared_in_bo = nullptr;
    uint64_t                shared_in_bo_bytes = 0ULL;
    litenpu_bo_t           *shared_out_bo[GGML_LITENPU_MAX_SHARDS]{};
    uint64_t                shared_out_bo_bytes[GGML_LITENPU_MAX_SHARDS]{};

    /* Stage 6 WP6B: Host-backed `LiteNPU<i>_MoE` buffer type, companion ACCEL
     * carrier for upstream `llama.cpp -ot` discovery, and per-device MoE cache. */
    std::string                moe_name;             /* "LiteNPU0_MoE", "LiteNPU1_MoE", ... */
    std::string                moe_description;
    ggml_backend_buffer_type   moe_buft{};           /* is_host() == true, device = &ggml_dev */
    ggml_backend_buffer_type_t moe_extra_bufts[2] = { nullptr, nullptr };
    ggml_backend_device        moe_ggml_dev{};       /* ACCEL carrier for `-ot` lookup */
    ggml_litenpu_moe_ctx      *moe_ctx = nullptr;

    ~ggml_litenpu_device_ctx();
};

/* Per-Backend Stream Context ------------------------------------------------------------------- */

struct ggml_litenpu_backend_ctx {
    ggml_litenpu_device_ctx *dev_ctx = nullptr;

    /* Reusable host scratch buffers owned exclusively by this backend instance. */
    std::vector<float>   x_f32_scratch;
    std::vector<float>   y_f32_scratch;
    std::vector<int8_t>  x_i8_scratch;
    std::vector<float>   alpha_x_scratch;
    std::vector<int32_t> x_subblock_sum_scratch;
    std::vector<int32_t> y_i32_shards[GGML_LITENPU_MAX_SHARDS];
    std::vector<int8_t>  y_i8_shards[GGML_LITENPU_MAX_SHARDS];
};

/* Shared Helpers Across `adapters/ggml/` ------------------------------------------------------- */

/* Map `ggml_type` to `litenpu_gguf_qtype_t` (returns false for unsupported types). */
bool ggml_litenpu_map_ggml_qtype(enum ggml_type type, litenpu_gguf_qtype_t *qtype_out);

/* Resident boundary policy: true for `token_embd`, `output`/`lm_head` (unless override),
 * and router/gate tensors (`ffn_gate_inp`) that must stay on Host. */
bool ggml_litenpu_is_host_pinned_weight_name(const char *name, bool offload_lm_head);

/* True when `tensor` is a supported 2D quantized weight compatible with `dev_ctx`. */
bool ggml_litenpu_is_supported_weight_tensor(
    const ggml_litenpu_device_ctx *dev_ctx,
    const struct ggml_tensor      *tensor,
    litenpu_gguf_qtype_t          *qtype_out);

/* Initialize per-device `LiteNPU<i>` buffer type struct inside `dev_ctx->buft`. */
void ggml_litenpu_init_buffer_type(ggml_litenpu_device_ctx *dev_ctx);

/* True if `buft` belongs to any `LiteNPU<i>` device (VRAM buffer type). */
bool ggml_litenpu_buft_is_litenpu(ggml_backend_buffer_type_t buft);

/* Stage 6 WP6B MoE Host-Backed BufferType & `GGML_OP_MUL_MAT_ID` Hooks ------------------------- */

/* Initialize `LiteNPU<i>_MoE` host-backed buffer type, companion ACCEL device,
 * and per-device MoE cache context owned strictly by `dev_ctx`. */
void ggml_litenpu_init_moe(ggml_litenpu_device_ctx *dev_ctx, ggml_backend_reg_t owner_reg);

/* Destroy `dev_ctx->moe_ctx` cleanly before closing `dev_ctx->dev`. */
void ggml_litenpu_destroy_moe(ggml_litenpu_device_ctx *dev_ctx);

/* True if `buft` is a `LiteNPU<i>_MoE` host-backed buffer type. */
bool ggml_litenpu_buft_is_litenpu_moe(ggml_backend_buffer_type_t buft);

/* True when `tensor` is a supported 3D quantized MoE expert weight for `dev_ctx`. */
bool ggml_litenpu_is_supported_moe_weight_tensor(
    const ggml_litenpu_device_ctx *dev_ctx,
    const struct ggml_tensor      *tensor,
    litenpu_gguf_qtype_t          *qtype_out);

/* `supports_op()` predicate for `GGML_OP_MUL_MAT_ID` on `LiteNPU<i>`. */
bool ggml_litenpu_moe_supports_op(
    const ggml_litenpu_device_ctx *dev_ctx,
    const struct ggml_tensor      *op);

/* Execute `GGML_OP_MUL_MAT_ID` (M=1 Decode & M>1 Prefill heterogeneous fast paths). */
bool ggml_litenpu_compute_mul_mat_id(
    ggml_litenpu_backend_ctx *bctx,
    struct ggml_tensor       *dst);

/* Query per-device MoE telemetry snapshot (`out_bytes == sizeof(ggml_litenpu_moe_telemetry)`). */
bool ggml_litenpu_get_moe_telemetry(
    ggml_backend_dev_t dev,
    void              *out,
    size_t             out_bytes);

/* Wait for any queued/in-flight background MoE expert promotions on `dev`. */
bool ggml_litenpu_moe_flush_bg(ggml_backend_dev_t dev);

/* Chunked `<= 256 MiB` BO I/O wrappers safe for 8 GiB - 64 GiB+ VRAM boards. */
int ggml_litenpu_bo_write_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes);

int ggml_litenpu_bo_read_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes);

/* Look up repacked weight metadata for `tensor` stored in a `LiteNPU<i>` buffer. */
ggml_litenpu_weight_tensor *ggml_litenpu_buffer_find_weight(
    const struct ggml_tensor *tensor);

/* True when a previous `set_tensor()` weight repack/VRAM upload failed on `tensor`'s buffer. */
bool ggml_litenpu_buffer_has_weight_load_failed(
    const struct ggml_tensor *tensor);

/* Direct pointer into the lazy Host RAM backing of a non-weight `LiteNPU<i>` buffer (zero PCIe).
 * Preserves exact tensor strides (`nb[0..2]`). Returns nullptr if out-of-bounds or unavailable. */
void *ggml_litenpu_buffer_get_raw_host_ptr(
    const struct ggml_tensor *tensor,
    size_t                    span_bytes,
    bool                      create_if_missing);

/* Read/write raw tensor bytes from/to a `LiteNPU<i>` buffer (Host RAM backed, zero PCIe). */
bool ggml_litenpu_buffer_read_raw_tensor(
    const struct ggml_tensor *tensor,
    void                     *dst_host,
    size_t                    nbytes);

bool ggml_litenpu_buffer_write_raw_tensor(
    struct ggml_tensor *tensor,
    const void         *src_host,
    size_t              nbytes);

/* UB-safe widening left-shift for legacy INT8-output bitstream fallback (`rsh` clamped to <= 31). */
static inline int32_t ggml_litenpu_widen_i8_lshift_i32(int8_t v, uint8_t rsh) noexcept {
    const uint32_t sh = (rsh < 31u) ? static_cast<uint32_t>(rsh) : 31u;
    const int64_t scaled = static_cast<int64_t>(v) * (static_cast<int64_t>(1) << sh);
    if (scaled > static_cast<int64_t>(INT32_MAX)) {
        return INT32_MAX;
    }
    if (scaled < static_cast<int64_t>(INT32_MIN)) {
        return INT32_MIN;
    }
    return static_cast<int32_t>(scaled);
}

#endif /* LITENPU_ADAPTERS_GGML_GGML_LITENPU_INTERNAL_H */
