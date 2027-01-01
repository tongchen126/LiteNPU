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
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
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

static constexpr uint32_t GGML_LITENPU_MAX_DEVICES         = LITENPU_MONITOR_MAX_DEVICES;
static constexpr uint32_t GGML_LITENPU_MAX_SHARDS          = LITENPU_MAX_CORES;
static constexpr uint32_t GGML_LITENPU_NUM_M_TIERS         = 5u;
static constexpr uint32_t GGML_LITENPU_M_TIERS[GGML_LITENPU_NUM_M_TIERS] = { 1u, 4u, 8u, 16u, 32u };
static constexpr uint64_t GGML_LITENPU_BO_IO_CHUNK_BYTES   = 256ULL * 1024ULL * 1024ULL; /* <= 256 MiB */
static constexpr size_t   GGML_LITENPU_DEFAULT_LRU_TIERS   = 512u;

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

struct ggml_litenpu_plan_geom_entry {
    ggml_litenpu_plan_key key;
    size_t                tier_pkg_bytes[GGML_LITENPU_NUM_M_TIERS]{};
    uint8_t               int8_fallback_rshift = 0u;
    uint64_t              hit_count = 0u;
};

/* Per-Shard & Per-Weight-Tensor State ---------------------------------------------------------- */

struct ggml_litenpu_weight_shard {
    ggml_litenpu_device_ctx     *dev_ctx = nullptr;
    litenpu_repack_shard_info_t  info{};
    ggml_litenpu_plan_key        plan_key{};
    uint32_t                     shard_idx = 0u;
    uint32_t                     preferred_core = LITENPU_CORE_ANY;
    uint8_t                      int8_fallback_rshift = 0u;

    /* Host copy of tile-packed shard weights retained to synthesize sibling
     * M in {4, 8, 16, 32} shared-weight models on demand (0 extra VRAM). */
    std::vector<uint8_t>         packed_weights_host;

    /* Tier 0 (M=1) is the VRAM weight BO donor; Tiers 1..4 (M=4,8,16,32) borrow
     * Tier 0's weight BO via `litenpu_model_load_buffer_shared()` (0 extra VRAM). */
    litenpu_model_t             *tier_models[GGML_LITENPU_NUM_M_TIERS]{};
    litenpu_context_t           *tier_ctxs[GGML_LITENPU_NUM_M_TIERS]{};
    litenpu_io_info_t            tier_in_info[GGML_LITENPU_NUM_M_TIERS]{};
    litenpu_io_info_t            tier_out_info[GGML_LITENPU_NUM_M_TIERS]{};
    bool                         tier_ready[GGML_LITENPU_NUM_M_TIERS]{};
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

/* Per-Device Plan Cache ------------------------------------------------------------------------ */

class ggml_litenpu_plan_cache {
public:
    explicit ggml_litenpu_plan_cache(ggml_litenpu_device_ctx *dev_ctx,
                                     size_t max_sibling_tiers = GGML_LITENPU_DEFAULT_LRU_TIERS);
    ~ggml_litenpu_plan_cache();

    ggml_litenpu_plan_cache(const ggml_litenpu_plan_cache &) = delete;
    ggml_litenpu_plan_cache & operator=(const ggml_litenpu_plan_cache &) = delete;

    /* Select tier index in [0..4] for remaining row count `rem_m`, outputting
     * `tier_m` (1/4/8/16/32) and `chunk_m = min(rem_m, tier_m)`. */
    static uint32_t select_m_tier(uint32_t rem_m, uint32_t *tier_m_out, uint32_t *chunk_m_out);

    /* Build and load the M=1 donor model for a repacked weight shard (1x VRAM). */
    int register_shard_donor(ggml_litenpu_weight_shard *shard);

    /* Ensure tier `tier_idx` model & context are materialized for `shard`
     * (borrowing donor's VRAM weight BO with 0 extra VRAM for tier_idx > 0).
     * Caller must hold device execution serialization or not race eviction. */
    int acquire_tier_context(
        ggml_litenpu_weight_shard *shard,
        uint32_t                   tier_idx,
        litenpu_context_t        **ctx_out,
        litenpu_io_info_t         *in_info_out,
        litenpu_io_info_t         *out_info_out);

    /* Destroy all cached models/contexts belonging to `shard` and purge LRU refs. */
    void release_shard(ggml_litenpu_weight_shard *shard);

    /* Diagnostics for tests/inspection. */
    size_t geom_entry_count() const;
    size_t active_sibling_tier_count() const;

private:
    struct sibling_lru_item {
        ggml_litenpu_weight_shard *shard;
        uint32_t                   tier_idx;
    };

    int build_gemm_pkg_locked(
        const ggml_litenpu_plan_key & key,
        uint32_t                      tier_m,
        const uint8_t                *packed_weights,
        size_t                        packed_weights_bytes,
        uint8_t                       int8_rshift,
        std::vector<uint8_t>         &pkg_out);

    void touch_lru_locked(ggml_litenpu_weight_shard *shard, uint32_t tier_idx);
    void evict_if_needed_locked(const ggml_litenpu_weight_shard *protect_shard);
    void destroy_tier_locked(ggml_litenpu_weight_shard *shard, uint32_t tier_idx);
    static uint8_t compute_int8_fallback_rshift(const ggml_litenpu_plan_key & key);

    ggml_litenpu_device_ctx *dev_ctx_ = nullptr;
    size_t                   max_sibling_tiers_ = GGML_LITENPU_DEFAULT_LRU_TIERS;
    mutable std::mutex       mutex_;

    std::unordered_map<ggml_litenpu_plan_key,
                       ggml_litenpu_plan_geom_entry,
                       ggml_litenpu_plan_key_hash> geom_cache_;

    std::list<sibling_lru_item> lru_list_;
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
    bool                    offload_lm_head = false;

    ggml_backend_buffer_type buft{};
    ggml_backend_device      ggml_dev{};

    std::unique_ptr<ggml_litenpu_plan_cache> plan_cache;
    std::atomic<uint64_t>   next_virt_addr{ 0x10000000ULL };
    std::mutex              exec_mutex; /* Serializes per-device execution / LRU safety */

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

/* Read/write raw tensor bytes from/to a `LiteNPU<i>` buffer (handles both raw
 * `DEVICE_ONLY` BOs and host fallback cleanly via chunked I/O). */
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
