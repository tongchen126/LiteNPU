/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Per-device shape-keyed external-weight M-tier GEMM template cache.
 *
 * Keyed by `(K, N_shard, w_dtype, group_size, out_dtype, tier_m, preferred_core)`
 * per `LiteNPU<i>` device (zero global mutable state). Uses `has_external_weights=1`
 * packages built via `litenpu_gemm_build_pkg()` for `M in {1, 4, 8, 16, 32, 64, 128, 256, 512}`:
 *   - Every dense weight shard owns its exact 1x packed weight BO in VRAM (never duplicated).
 *   - Each unique `(K, N_shard, w_dtype, group_size, out_dtype)` shape owns ONE pinned M=1
 *     donor model holding a single dummy slot-1 weight BO shared via
 *     `litenpu_model_load_buffer_shared()` across all cores and M-tiers.
 *   - All non-donor templates (other cores and M > 1 tiers) are LRU-capped and can be evicted
 *     on demand (`evict_non_donor_templates()`) if VRAM becomes tight.
 *   - Prefers `LITENPU_DTYPE_INT32` direct-out whenever `dtype_mask & (1 << LITENPU_DTYPE_INT32)`
 *     is advertised, with automatic `LITENPU_DTYPE_INT8` fallback on legacy bitstreams.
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
    size_t                   max_templates)
    : dev_ctx_(dev_ctx),
      max_templates_(std::max<size_t>(16u, max_templates))
{
}

ggml_litenpu_plan_cache::~ggml_litenpu_plan_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    /* Destroy borrower templates BEFORE donor templates so shared dummy weight BOs stay valid. */
    for (auto it = templates_.begin(); it != templates_.end(); ) {
        if (it->second != nullptr && !it->second->is_donor) {
            it = templates_.erase(it);
        } else {
            ++it;
        }
    }
    lru_list_.clear();
    donor_models_.clear();
    templates_.clear();
}

uint32_t ggml_litenpu_plan_cache::select_m_tier(
    uint32_t  rem_m,
    uint32_t *tier_m_out,
    uint32_t *chunk_m_out)
{
    return select_m_tier_capped(
        rem_m,
        GGML_LITENPU_M_TIERS[GGML_LITENPU_NUM_M_TIERS - 1u],
        tier_m_out,
        chunk_m_out);
}

uint32_t ggml_litenpu_plan_cache::select_m_tier_capped(
    uint32_t  rem_m,
    uint32_t  max_tier_m,
    uint32_t *tier_m_out,
    uint32_t *chunk_m_out)
{
    uint32_t max_idx = 0u;
    for (uint32_t i = 0u; i < GGML_LITENPU_NUM_M_TIERS; ++i) {
        if (GGML_LITENPU_M_TIERS[i] <= max_tier_m) {
            max_idx = i;
        } else {
            break;
        }
    }

    uint32_t tier_idx = max_idx;
    for (uint32_t i = 0u; i <= max_idx; ++i) {
        if (rem_m <= GGML_LITENPU_M_TIERS[i]) {
            tier_idx = i;
            break;
        }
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

int ggml_litenpu_plan_cache::build_ext_gemm_pkg_locked(
    const ggml_litenpu_plan_key & key,
    uint32_t                      tier_m,
    size_t                        packed_weights_bytes,
    uint8_t                       int8_rshift,
    std::vector<uint8_t>         &pkg_out)
{
    if (dev_ctx_ == nullptr || packed_weights_bytes == 0u) {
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
    spec.has_external_weights = 1u;
    spec.flags                = LITENPU_GEMM_PKG_FLAG_NONE;
    spec.weights_data         = nullptr;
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

int ggml_litenpu_plan_cache::create_template_locked(
    const ggml_litenpu_template_key & tkey,
    const ggml_litenpu_plan_key     & dkey,
    size_t                            packed_weights_bytes,
    litenpu_model_t                 * donor_model,
    bool                              is_donor,
    template_entry                 ** out_entry)
{
    const uint8_t rshift = (dkey.out_dtype != LITENPU_DTYPE_INT32)
                               ? compute_int8_fallback_rshift(dkey)
                               : 0u;

    std::vector<uint8_t> pkg;
    int rc = build_ext_gemm_pkg_locked(dkey, tkey.tier_m, packed_weights_bytes, rshift, pkg);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
    mcfg.enable_hw_baking = true;
    mcfg.copy_pkg_blob    = true;

    litenpu_load_diag_t diag;
    litenpu_load_diag_init(&diag);

    auto ent = std::make_unique<template_entry>();
    ent->int8_fallback_rshift = rshift;
    ent->is_donor             = is_donor;

    if (!is_donor && donor_model != nullptr) {
        rc = litenpu_model_load_buffer_shared(
            dev_ctx_->dev, pkg.data(), pkg.size(), &mcfg, donor_model, &ent->model, &diag);
    } else {
        rc = litenpu_model_load_buffer_ex(
            dev_ctx_->dev, pkg.data(), pkg.size(), &mcfg, &ent->model, &diag);
    }
    if (rc != LITENPU_OK || ent->model == nullptr) {
        const bool stepdown_recoverable =
            tkey.tier_m > 1u &&
            (rc == LITENPU_ERR_NO_MEM ||
             rc == LITENPU_ERR_BOUNDS ||
             rc == LITENPU_ERR_ARENA_TOO_SMALL ||
             rc == LITENPU_ERR_BAD_PLAN ||
             rc == LITENPU_ERR_PLAN_COUNT);
        if (!stepdown_recoverable) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: template load failed (M=%u, K=%u, N=%u, core=%u, rc=%d cause=%s)\n",
                         dev_ctx_->name.c_str(), tkey.tier_m, tkey.k, tkey.n_shard, tkey.preferred_core,
                         rc, litenpu_load_diag_cause_name(diag.cause));
        }
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
    }

    rc = litenpu_model_get_input_info(ent->model, 0u, &ent->in_info);
    if (rc == LITENPU_OK) {
        rc = litenpu_model_get_output_info(ent->model, 0u, &ent->out_info);
    }
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy  = LITENPU_FALLBACK_DISABLED;
    ccfg.preferred_core   = tkey.preferred_core;
    ccfg.enable_hw_baking = true;

    rc = litenpu_model_create_context(ent->model, &ccfg, &ent->ctx);
    if (rc != LITENPU_OK || ent->ctx == nullptr) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
    }

    template_entry *raw = ent.get();
    if (is_donor) {
        donor_models_[dkey] = raw->model;
    }
    templates_.emplace(tkey, std::move(ent));
    if (out_entry != nullptr) {
        *out_entry = raw;
    }
    return LITENPU_OK;
}

bool ggml_litenpu_plan_cache::is_protected_key(
    const ggml_litenpu_template_key & key,
    const ggml_litenpu_template_key * protect_keys,
    size_t                            num_protect)
{
    if (protect_keys == nullptr) {
        return false;
    }
    for (size_t i = 0u; i < num_protect; ++i) {
        if (protect_keys[i] == key) {
            return true;
        }
    }
    return false;
}

void ggml_litenpu_plan_cache::touch_lru_locked(const ggml_litenpu_template_key & tkey) {
    for (auto it = lru_list_.begin(); it != lru_list_.end(); ++it) {
        if (*it == tkey) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it);
            return;
        }
    }
    lru_list_.push_front(tkey);
}

void ggml_litenpu_plan_cache::evict_if_needed_locked(
    const ggml_litenpu_template_key * protect_keys,
    size_t                            num_protect)
{
    while (lru_list_.size() > max_templates_) {
        bool evicted = false;
        for (auto rit = lru_list_.rbegin(); rit != lru_list_.rend(); ++rit) {
            const ggml_litenpu_template_key cand = *rit;
            if (!is_protected_key(cand, protect_keys, num_protect)) {
                lru_list_.erase(std::next(rit).base());
                auto tit = templates_.find(cand);
                if (tit != templates_.end() && tit->second != nullptr && !tit->second->is_donor) {
                    templates_.erase(tit);
                }
                evicted = true;
                break;
            }
        }
        if (!evicted) {
            break;
        }
    }
}

size_t ggml_litenpu_plan_cache::evict_unprotected_non_donors_locked(
    const ggml_litenpu_template_key * protect_keys,
    size_t                            num_protect)
{
    size_t evicted = 0u;
    for (auto it = lru_list_.begin(); it != lru_list_.end(); ) {
        const ggml_litenpu_template_key cand = *it;
        if (!is_protected_key(cand, protect_keys, num_protect)) {
            auto tit = templates_.find(cand);
            if (tit != templates_.end() && tit->second != nullptr && !tit->second->is_donor) {
                templates_.erase(tit);
                ++evicted;
            }
            it = lru_list_.erase(it);
        } else {
            ++it;
        }
    }
    return evicted;
}

void ggml_litenpu_plan_cache::evict_non_donor_templates(
    const ggml_litenpu_template_key * protect_keys,
    size_t                            num_protect)
{
    std::lock_guard<std::mutex> lock(mutex_);
    (void)evict_unprotected_non_donors_locked(protect_keys, num_protect);
}

int ggml_litenpu_plan_cache::acquire_template(
    const ggml_litenpu_plan_key     & key,
    uint32_t                          tier_m,
    uint32_t                          preferred_core,
    size_t                            packed_weights_bytes,
    const ggml_litenpu_template_key * protect_keys,
    size_t                            num_protect,
    litenpu_context_t              ** ctx_out,
    litenpu_io_info_t               * in_info_out,
    litenpu_io_info_t               * out_info_out,
    uint8_t                         * int8_rshift_out)
{
    if (dev_ctx_ == nullptr || dev_ctx_->dev == nullptr || ctx_out == nullptr ||
        tier_m == 0u || packed_weights_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    ggml_litenpu_template_key tkey{};
    tkey.k              = key.k;
    tkey.n_shard        = key.n_shard;
    tkey.w_dtype        = key.w_dtype;
    tkey.group_size     = key.group_size;
    tkey.out_dtype      = key.out_dtype;
    tkey.tier_m         = tier_m;
    tkey.preferred_core = preferred_core;

    std::lock_guard<std::mutex> lock(mutex_);

    auto it = templates_.find(tkey);
    if (it != templates_.end() && it->second != nullptr) {
        if (!it->second->is_donor) {
            touch_lru_locked(tkey);
        }
        *ctx_out = it->second->ctx;
        if (in_info_out != nullptr) {
            *in_info_out = it->second->in_info;
        }
        if (out_info_out != nullptr) {
            *out_info_out = it->second->out_info;
        }
        if (int8_rshift_out != nullptr) {
            *int8_rshift_out = it->second->int8_fallback_rshift;
        }
        return LITENPU_OK;
    }

    /* Ensure the pinned M=1 donor exists for this shape so high-M templates are always
     * evictable borrowers with a tiny M=1 donor arena and 1x shared dummy slot-1 weight BO. */
    auto dit = donor_models_.find(key);
    litenpu_model_t *donor = (dit != donor_models_.end()) ? dit->second : nullptr;
    if (donor == nullptr) {
        ggml_litenpu_template_key donor_tkey = tkey;
        donor_tkey.tier_m = GGML_LITENPU_M_TIERS[0]; /* M = 1 */
        template_entry *donor_ent = nullptr;
        int drc = create_template_locked(
            donor_tkey, key, packed_weights_bytes, nullptr, true, &donor_ent);
        if (drc == LITENPU_ERR_NO_MEM &&
            evict_unprotected_non_donors_locked(protect_keys, num_protect) > 0u) {
            /* Retry once after reclaiming VRAM from unprotected non-donor templates. */
            drc = create_template_locked(
                donor_tkey, key, packed_weights_bytes, nullptr, true, &donor_ent);
        }
        if (drc != LITENPU_OK || donor_ent == nullptr) {
            return (drc != LITENPU_OK) ? drc : LITENPU_ERR_BACKEND;
        }
        donor = donor_ent->model;
        if (donor_tkey == tkey) {
            *ctx_out = donor_ent->ctx;
            if (in_info_out != nullptr) {
                *in_info_out = donor_ent->in_info;
            }
            if (out_info_out != nullptr) {
                *out_info_out = donor_ent->out_info;
            }
            if (int8_rshift_out != nullptr) {
                *int8_rshift_out = donor_ent->int8_fallback_rshift;
            }
            return LITENPU_OK;
        }
    }

    template_entry *ent = nullptr;
    int rc = create_template_locked(tkey, key, packed_weights_bytes, donor, false, &ent);
    if (rc == LITENPU_ERR_NO_MEM &&
        evict_unprotected_non_donors_locked(protect_keys, num_protect) > 0u) {
        /* Evict unused non-donor templates and retry once before returning NO_MEM. */
        rc = create_template_locked(tkey, key, packed_weights_bytes, donor, false, &ent);
    }
    if (rc != LITENPU_OK || ent == nullptr) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
    }

    touch_lru_locked(tkey);
    evict_if_needed_locked(protect_keys, num_protect);

    *ctx_out = ent->ctx;
    if (in_info_out != nullptr) {
        *in_info_out = ent->in_info;
    }
    if (out_info_out != nullptr) {
        *out_info_out = ent->out_info;
    }
    if (int8_rshift_out != nullptr) {
        *int8_rshift_out = ent->int8_fallback_rshift;
    }
    return LITENPU_OK;
}

uint32_t ggml_litenpu_plan_cache::get_shape_max_tier_m(
    const ggml_litenpu_plan_key & key) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shape_max_tier_m_.find(key);
    if (it != shape_max_tier_m_.end()) {
        return it->second;
    }
    return GGML_LITENPU_M_TIERS[GGML_LITENPU_NUM_M_TIERS - 1u];
}

void ggml_litenpu_plan_cache::set_shape_max_tier_m(
    const ggml_litenpu_plan_key & key,
    uint32_t                      max_tier_m)
{
    const uint32_t clamped = std::max<uint32_t>(1u, max_tier_m);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shape_max_tier_m_.find(key);
    if (it == shape_max_tier_m_.end() || clamped < it->second) {
        shape_max_tier_m_[key] = clamped;
    }
}

size_t ggml_litenpu_plan_cache::template_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return templates_.size();
}

size_t ggml_litenpu_plan_cache::donor_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return donor_models_.size();
}
