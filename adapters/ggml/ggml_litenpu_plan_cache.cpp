/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Per-device M-tier shared-weight GEMM plan cache (Stage 4 / WP4C).
 *
 * Keyed by `(K, N_shard, w_dtype, group_size, out_dtype)` per `LiteNPU<i>`
 * device (zero global mutable state). Calls WP4A `litenpu_gemm_build_pkg()`
 * on demand for `M in {1, 4, 8, 16, 32}` templates:
 *   - Tier 0 (`M=1`) loads the donor model via `litenpu_model_load_buffer_ex()`
 *     (allocates exact 1x packed weight BO in device VRAM).
 *   - Tiers 1..4 (`M in {4, 8, 16, 32}`) are materialized lazily on first use via
 *     `litenpu_model_load_buffer_shared()` borrowing the donor's weight BO
 *     with 0 extra VRAM, governed by a per-device LRU budget.
 *   - Prefers Stage 2 Top 1 `LITENPU_DTYPE_INT32` direct-out whenever
 *     `dtype_mask & (1 << LITENPU_DTYPE_INT32)` is advertised, with automatic
 *     `LITENPU_DTYPE_INT8` fallback on legacy bitstreams.
 */

#include "ggml_litenpu_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace {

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

} /* namespace */

ggml_litenpu_plan_cache::ggml_litenpu_plan_cache(
    ggml_litenpu_device_ctx *dev_ctx,
    size_t                   max_sibling_tiers)
    : dev_ctx_(dev_ctx),
      max_sibling_tiers_(std::max<size_t>(16u, max_sibling_tiers))
{
}

ggml_litenpu_plan_cache::~ggml_litenpu_plan_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    while (!lru_list_.empty()) {
        sibling_lru_item item = lru_list_.back();
        lru_list_.pop_back();
        if (item.shard != nullptr && item.tier_idx > 0u && item.tier_idx < GGML_LITENPU_NUM_M_TIERS) {
            destroy_tier_locked(item.shard, item.tier_idx);
        }
    }
    geom_cache_.clear();
}

uint32_t ggml_litenpu_plan_cache::select_m_tier(
    uint32_t  rem_m,
    uint32_t *tier_m_out,
    uint32_t *chunk_m_out)
{
    uint32_t tier_idx = 0u;
    if (rem_m >= 17u) {
        tier_idx = 4u; /* M = 32 */
    } else if (rem_m >= 9u) {
        tier_idx = 3u; /* M = 16 */
    } else if (rem_m >= 5u) {
        tier_idx = 2u; /* M = 8 */
    } else if (rem_m >= 2u) {
        tier_idx = 1u; /* M = 4 */
    } else {
        tier_idx = 0u; /* M = 1 */
    }
    const uint32_t tm = GGML_LITENPU_M_TIERS[tier_idx];
    if (tier_m_out != nullptr) {
        *tier_m_out = tm;
    }
    if (chunk_m_out != nullptr) {
        *chunk_m_out = std::min(rem_m, tm);
    }
    return tier_idx;
}

uint8_t ggml_litenpu_plan_cache::compute_int8_fallback_rshift(
    const ggml_litenpu_plan_key & key)
{
    /* Conservative shift keeping worst-case INT32 dot product within [-127, 127]. */
    uint64_t max_acc = 1ULL;
    if (key.w_dtype == LITENPU_DTYPE_INT4 || key.w_dtype == LITENPU_DTYPE_UINT4) {
        const uint32_t gcap = litenpu_repack_w4_gmult_cap_worstcase(key.k, 8u);
        max_acc = static_cast<uint64_t>(key.k) * 127ULL * 8ULL * std::max<uint32_t>(1u, gcap);
    } else {
        max_acc = static_cast<uint64_t>(key.k) * 127ULL * 127ULL;
    }
    const uint64_t ratio = (max_acc + 63ULL) / 64ULL;
    const uint8_t sh = ceil_log2_u64(ratio);
    return (sh > 31u) ? 31u : sh;
}

int ggml_litenpu_plan_cache::build_gemm_pkg_locked(
    const ggml_litenpu_plan_key & key,
    uint32_t                      tier_m,
    const uint8_t                *packed_weights,
    size_t                        packed_weights_bytes,
    uint8_t                       int8_rshift,
    std::vector<uint8_t>         &pkg_out)
{
    if (dev_ctx_ == nullptr || packed_weights == nullptr || packed_weights_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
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
    spec.has_external_weights = 0u;
    spec.flags                = LITENPU_GEMM_PKG_FLAG_NONE;
    spec.weights_data         = packed_weights;
    spec.weights_bytes        = packed_weights_bytes;
    spec.hw_info              = &dev_ctx_->hw_info;

    /* For legacy bitstreams without INT32 output, supply a per-tensor 12B epilogue. */
    std::vector<uint8_t> epi_buf;
    if (key.out_dtype != LITENPU_DTYPE_INT32) {
        const uint32_t tn = std::max<uint32_t>(1u, dev_ctx_->hw_info.tile_n);
        epi_buf.assign(static_cast<size_t>(tn) * 12u, 0u);
        for (uint32_t r = 0u; r < tn; ++r) {
            uint8_t *ep = epi_buf.data() + static_cast<size_t>(r) * 12u;
            write_le32(ep + 0u, 0u); /* effective_bias = 0 */
            write_le32(ep + 4u, 1u); /* mult = 1 */
            ep[8u] = int8_rshift;    /* rshift */
            ep[9u] = 0u;             /* w_zp = 0 */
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
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
    }

    pkg_out.resize(req_bytes);
    size_t written = 0u;
    rc = litenpu_gemm_build_pkg(&spec, pkg_out.data(), pkg_out.size(), &written);
    if (rc != LITENPU_OK || written != req_bytes) {
        pkg_out.clear();
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

int ggml_litenpu_plan_cache::register_shard_donor(ggml_litenpu_weight_shard *shard) {
    if (dev_ctx_ == nullptr || dev_ctx_->dev == nullptr || shard == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    auto & geom_entry = geom_cache_[shard->plan_key];
    geom_entry.key = shard->plan_key;
    geom_entry.hit_count += 1u;
    if (shard->plan_key.out_dtype != LITENPU_DTYPE_INT32 && geom_entry.int8_fallback_rshift == 0u) {
        geom_entry.int8_fallback_rshift = compute_int8_fallback_rshift(shard->plan_key);
    }
    shard->int8_fallback_rshift = geom_entry.int8_fallback_rshift;

    std::vector<uint8_t> pkg_m1;
    int rc = build_gemm_pkg_locked(
        shard->plan_key,
        GGML_LITENPU_M_TIERS[0],
        shard->packed_weights_host.data(),
        shard->packed_weights_host.size(),
        shard->int8_fallback_rshift,
        pkg_m1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    geom_entry.tier_pkg_bytes[0] = pkg_m1.size();

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
    mcfg.enable_hw_baking = true;
    mcfg.copy_pkg_blob    = true;

    litenpu_load_diag_t diag;
    litenpu_load_diag_init(&diag);

    litenpu_model_t *donor = nullptr;
    rc = litenpu_model_load_buffer_ex(
        dev_ctx_->dev, pkg_m1.data(), pkg_m1.size(), &mcfg, &donor, &diag);
    if (rc != LITENPU_OK || donor == nullptr) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: donor load failed (K=%u, N=%u, rc=%d cause=%s)\n",
                     dev_ctx_->name.c_str(), shard->plan_key.k, shard->plan_key.n_shard,
                     rc, litenpu_load_diag_cause_name(diag.cause));
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
    }

    std::memset(&shard->tier_in_info[0], 0, sizeof(shard->tier_in_info[0]));
    std::memset(&shard->tier_out_info[0], 0, sizeof(shard->tier_out_info[0]));
    rc = litenpu_model_get_input_info(donor, 0u, &shard->tier_in_info[0]);
    if (rc == LITENPU_OK) {
        rc = litenpu_model_get_output_info(donor, 0u, &shard->tier_out_info[0]);
    }
    if (rc != LITENPU_OK) {
        litenpu_model_destroy(donor);
        return rc;
    }

    shard->tier_models[0] = donor;
    shard->tier_ctxs[0]   = nullptr;
    shard->tier_ready[0]  = true;
    return LITENPU_OK;
}

void ggml_litenpu_plan_cache::touch_lru_locked(
    ggml_litenpu_weight_shard *shard,
    uint32_t                   tier_idx)
{
    for (auto it = lru_list_.begin(); it != lru_list_.end(); ++it) {
        if (it->shard == shard && it->tier_idx == tier_idx) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it);
            return;
        }
    }
    lru_list_.push_front(sibling_lru_item{ shard, tier_idx });
}

void ggml_litenpu_plan_cache::destroy_tier_locked(
    ggml_litenpu_weight_shard *shard,
    uint32_t                   tier_idx)
{
    if (shard == nullptr || tier_idx >= GGML_LITENPU_NUM_M_TIERS) {
        return;
    }
    if (shard->tier_ctxs[tier_idx] != nullptr) {
        litenpu_context_destroy(shard->tier_ctxs[tier_idx]);
        shard->tier_ctxs[tier_idx] = nullptr;
    }
    if (shard->tier_models[tier_idx] != nullptr) {
        litenpu_model_destroy(shard->tier_models[tier_idx]);
        shard->tier_models[tier_idx] = nullptr;
    }
    shard->tier_ready[tier_idx] = false;
}

void ggml_litenpu_plan_cache::evict_if_needed_locked(
    const ggml_litenpu_weight_shard *protect_shard)
{
    while (lru_list_.size() > max_sibling_tiers_) {
        bool evicted = false;
        for (auto rit = lru_list_.rbegin(); rit != lru_list_.rend(); ++rit) {
            if (rit->shard != protect_shard) {
                sibling_lru_item victim = *rit;
                lru_list_.erase(std::next(rit).base());
                destroy_tier_locked(victim.shard, victim.tier_idx);
                evicted = true;
                break;
            }
        }
        if (!evicted) {
            break;
        }
    }
}

int ggml_litenpu_plan_cache::acquire_tier_context(
    ggml_litenpu_weight_shard *shard,
    uint32_t                   tier_idx,
    litenpu_context_t        **ctx_out,
    litenpu_io_info_t         *in_info_out,
    litenpu_io_info_t         *out_info_out)
{
    if (dev_ctx_ == nullptr || dev_ctx_->dev == nullptr || shard == nullptr ||
        tier_idx >= GGML_LITENPU_NUM_M_TIERS || ctx_out == nullptr) {
        return LITENPU_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    if (shard->tier_models[0] == nullptr) {
        return LITENPU_ERR_NOT_FOUND;
    }

    /* Lazily materialize sibling M-tier model sharing donor's VRAM weight BO. */
    if (tier_idx > 0u && shard->tier_models[tier_idx] == nullptr) {
        std::vector<uint8_t> pkg_mt;
        int rc = build_gemm_pkg_locked(
            shard->plan_key,
            GGML_LITENPU_M_TIERS[tier_idx],
            shard->packed_weights_host.data(),
            shard->packed_weights_host.size(),
            shard->int8_fallback_rshift,
            pkg_mt);
        if (rc != LITENPU_OK) {
            return rc;
        }

        auto & geom_entry = geom_cache_[shard->plan_key];
        geom_entry.key = shard->plan_key;
        geom_entry.tier_pkg_bytes[tier_idx] = pkg_mt.size();
        geom_entry.hit_count += 1u;

        litenpu_model_cfg_t mcfg;
        litenpu_model_cfg_init_default(&mcfg);
        mcfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
        mcfg.enable_hw_baking = true;
        mcfg.copy_pkg_blob    = true;

        litenpu_load_diag_t diag;
        litenpu_load_diag_init(&diag);

        litenpu_model_t *shared_m = nullptr;
        rc = litenpu_model_load_buffer_shared(
            dev_ctx_->dev,
            pkg_mt.data(),
            pkg_mt.size(),
            &mcfg,
            shard->tier_models[0], /* Donor M=1 model -> 0 extra VRAM */
            &shared_m,
            &diag);
        if (rc != LITENPU_OK || shared_m == nullptr) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: shared M=%u load failed (rc=%d cause=%s)\n",
                         dev_ctx_->name.c_str(), GGML_LITENPU_M_TIERS[tier_idx],
                         rc, litenpu_load_diag_cause_name(diag.cause));
            return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
        }

        std::memset(&shard->tier_in_info[tier_idx], 0, sizeof(shard->tier_in_info[tier_idx]));
        std::memset(&shard->tier_out_info[tier_idx], 0, sizeof(shard->tier_out_info[tier_idx]));
        rc = litenpu_model_get_input_info(shared_m, 0u, &shard->tier_in_info[tier_idx]);
        if (rc == LITENPU_OK) {
            rc = litenpu_model_get_output_info(shared_m, 0u, &shard->tier_out_info[tier_idx]);
        }
        if (rc != LITENPU_OK) {
            litenpu_model_destroy(shared_m);
            return rc;
        }

        shard->tier_models[tier_idx] = shared_m;
        shard->tier_ready[tier_idx]  = true;
    }

    /* Lazily create execution context bound to shard's preferred core. */
    if (shard->tier_ctxs[tier_idx] == nullptr) {
        litenpu_context_cfg_t ccfg;
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
        ccfg.preferred_core   = shard->preferred_core;
        ccfg.enable_hw_baking = true;

        litenpu_context_t *ctx = nullptr;
        const int rc = litenpu_model_create_context(
            shard->tier_models[tier_idx], &ccfg, &ctx);
        if (rc != LITENPU_OK || ctx == nullptr) {
            return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
        }
        shard->tier_ctxs[tier_idx] = ctx;
    }

    if (tier_idx > 0u) {
        touch_lru_locked(shard, tier_idx);
        evict_if_needed_locked(shard);
    }

    *ctx_out = shard->tier_ctxs[tier_idx];
    if (in_info_out != nullptr) {
        *in_info_out = shard->tier_in_info[tier_idx];
    }
    if (out_info_out != nullptr) {
        *out_info_out = shard->tier_out_info[tier_idx];
    }
    return LITENPU_OK;
}

void ggml_litenpu_plan_cache::release_shard(ggml_litenpu_weight_shard *shard) {
    if (shard == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);

    for (auto it = lru_list_.begin(); it != lru_list_.end();) {
        if (it->shard == shard) {
            it = lru_list_.erase(it);
        } else {
            ++it;
        }
    }

    /* Destroy sibling borrower models before donor (tier 0) for clean teardown. */
    for (uint32_t t = GGML_LITENPU_NUM_M_TIERS; t > 0u; --t) {
        destroy_tier_locked(shard, t - 1u);
    }
    shard->packed_weights_host.clear();
    shard->packed_weights_host.shrink_to_fit();
}

size_t ggml_litenpu_plan_cache::geom_entry_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return geom_cache_.size();
}

size_t ggml_litenpu_plan_cache::active_sibling_tier_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lru_list_.size();
}
