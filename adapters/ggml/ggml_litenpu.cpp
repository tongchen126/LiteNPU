/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * External `llama.cpp` ggml backend plugin (`libggml-litenpu.so`, Stage 4 / WP4C).
 *
 * Features:
 *   - Standard `GGML_BACKEND_DL_IMPL` dynamic plugin entry point (ggml API v3).
 *   - Multi-NPU device enumeration (`LITENPU_HW_URI` -> `LITENPU_DEVICE_URI` ->
 *     `litenpu_monitor_list_devices()`) registering independent `LiteNPU0`,
 *     `LiteNPU1`, ... devices and `LiteNPU<i>` buffer types for native
 *     `llama.cpp -sm layer -ts ... --cpu-moe` support.
 *   - Zero global mutable singleton state: every device encapsulates its own
 *     `litenpu_device_t*`, `litenpu_hw_info_t`, `litenpu_bo_alloc_caps_t`,
 *     `ggml_litenpu_plan_cache`, and synchronization mutexes.
 *   - Resident boundary policy keeping `token_embd`, `output`/`lm_head`
 *     (unless `LITENPU_GGML_OFFLOAD_LM_HEAD=1`), and `ffn_gate_inp` on Host.
 *   - `GGML_OP_MUL_MAT` execution with WP4B dynamic FP32->INT8 quantization,
 *     M-tier (`{1, 8, 16, 32}`) shared-weight execution, multi-core
 *     `TENSOR_SHARD` concurrency via `litenpu_run_parallel_group()`, and
 *     WP4B fused INT32->FP32 dequantization + subblock bias correction.
 */

#include "ggml_litenpu_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* Per-Device Context Destructor ---------------------------------------------------------------- */

ggml_litenpu_device_ctx::~ggml_litenpu_device_ctx() {
    dense_async_pool.shutdown();
    dense_cpu_pool.shutdown();
    ggml_litenpu_destroy_moe(this);
    plan_cache.reset();
    if (dev != nullptr) {
        if (shared_in_bo != nullptr) {
            (void)litenpu_bo_free(dev, shared_in_bo);
            shared_in_bo = nullptr;
            shared_in_bo_bytes = 0ULL;
        }
        for (uint32_t s = 0u; s < GGML_LITENPU_MAX_SHARDS; ++s) {
            if (shared_out_bo[s] != nullptr) {
                (void)litenpu_bo_free(dev, shared_out_bo[s]);
                shared_out_bo[s] = nullptr;
                shared_out_bo_bytes[s] = 0ULL;
            }
        }
        litenpu_close(dev);
        dev = nullptr;
    }
}

/* Backend Stream Execution (`GGML_OP_MUL_MAT`) ------------------------------------------------- */

namespace {

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    if (a <= 1ULL) {
        return v;
    }
    const uint64_t rem = v % a;
    return (rem == 0ULL) ? v : (v + (a - rem));
}

static inline ggml_backend_buffer_t resolve_tensor_buf(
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

static inline size_t tensor_2d_span_bytes(const struct ggml_tensor *t) noexcept {
    if (t == nullptr || t->ne[0] <= 0 || t->ne[1] <= 0) {
        return 0u;
    }
    const size_t elem_b = ggml_type_size(t->type);
    const size_t last_off =
        static_cast<size_t>(t->ne[0] - 1) * t->nb[0] +
        static_cast<size_t>(t->ne[1] - 1) * t->nb[1];
    return last_off + elem_b;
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

static litenpu_bo_t *ensure_shared_in_bo_locked(
    ggml_litenpu_device_ctx *dev_ctx,
    uint64_t                 req_bytes)
{
    if (dev_ctx == nullptr || dev_ctx->dev == nullptr || !dev_ctx->can_direct_in_bo ||
        req_bytes == 0ULL) {
        return nullptr;
    }
    if (dev_ctx->shared_in_bo != nullptr && dev_ctx->shared_in_bo_bytes >= req_bytes) {
        return dev_ctx->shared_in_bo;
    }
    if (dev_ctx->shared_in_bo != nullptr) {
        (void)litenpu_bo_free(dev_ctx->dev, dev_ctx->shared_in_bo);
        dev_ctx->shared_in_bo = nullptr;
        dev_ctx->shared_in_bo_bytes = 0ULL;
    }
    const uint64_t align = std::max<uint64_t>(64ULL, dev_ctx->bo_caps.min_align_bytes);
    const uint64_t alloc_sz = align_up_u64(req_bytes, align);
    litenpu_bo_t *bo = nullptr;
    const int rc = litenpu_bo_alloc_ex(
        dev_ctx->dev, LITENPU_BO_INPUT, alloc_sz, align, LITENPU_BO_FLAG_DEVICE_ONLY, &bo);
    if (rc != LITENPU_OK || bo == nullptr) {
        return nullptr;
    }
    dev_ctx->shared_in_bo = bo;
    dev_ctx->shared_in_bo_bytes = alloc_sz;
    return bo;
}

static litenpu_bo_t *ensure_shared_out_bo_locked(
    ggml_litenpu_device_ctx *dev_ctx,
    uint32_t                 shard_idx,
    uint64_t                 req_bytes)
{
    if (dev_ctx == nullptr || dev_ctx->dev == nullptr ||
        shard_idx >= GGML_LITENPU_MAX_SHARDS || req_bytes == 0ULL) {
        return nullptr;
    }
    if (dev_ctx->shared_out_bo[shard_idx] != nullptr &&
        dev_ctx->shared_out_bo_bytes[shard_idx] >= req_bytes) {
        return dev_ctx->shared_out_bo[shard_idx];
    }
    if (dev_ctx->shared_out_bo[shard_idx] != nullptr) {
        (void)litenpu_bo_free(dev_ctx->dev, dev_ctx->shared_out_bo[shard_idx]);
        dev_ctx->shared_out_bo[shard_idx] = nullptr;
        dev_ctx->shared_out_bo_bytes[shard_idx] = 0ULL;
    }
    const uint64_t align = std::max<uint64_t>(64ULL, dev_ctx->bo_caps.min_align_bytes);
    const uint64_t alloc_sz = align_up_u64(req_bytes, align);
    litenpu_bo_t *bo = nullptr;
    const int rc = litenpu_bo_alloc_ex(
        dev_ctx->dev, LITENPU_BO_OUTPUT, alloc_sz, align, 0u, &bo);
    if (rc != LITENPU_OK || bo == nullptr) {
        return nullptr;
    }
    if (litenpu_bo_host_ptr(bo) == nullptr) {
        (void)litenpu_bo_free(dev_ctx->dev, bo);
        return nullptr;
    }
    dev_ctx->shared_out_bo[shard_idx] = bo;
    dev_ctx->shared_out_bo_bytes[shard_idx] = alloc_sz;
    return bo;
}

static inline bool is_tier_stepdown_error(int rc) noexcept {
    return rc == LITENPU_ERR_NO_MEM ||
           rc == LITENPU_ERR_BOUNDS ||
           rc == LITENPU_ERR_ARENA_TOO_SMALL ||
           rc == LITENPU_ERR_BAD_PLAN ||
           rc == LITENPU_ERR_PLAN_COUNT;
}

/* Fast M=1 subblock-bias dequant using pre-converted `xsum_f32` and 4-row AVX2 FMA. */
static void dequant_shard_m1_subblock(
    const int32_t *srow,
    uint32_t       n_count,
    float          ax,
    const float   *super_scale,
    const float   *subblock_bias,
    const float   *xsum_f32,
    uint32_t       num_groups,
    float         *drow) noexcept
{
    uint32_t n = 0u;
#if defined(__AVX2__)
    auto hsum256 = [](__m256 v) noexcept -> float {
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        return _mm_cvtss_f32(s1);
    };
    const size_t ng = static_cast<size_t>(num_groups);
    for (; n + 4u <= n_count; n += 4u) {
        const float *b0 = subblock_bias + static_cast<size_t>(n + 0u) * ng;
        const float *b1 = b0 + ng;
        const float *b2 = b1 + ng;
        const float *b3 = b2 + ng;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        uint32_t g = 0u;
        for (; g + 8u <= num_groups; g += 8u) {
            const __m256 vx = _mm256_loadu_ps(xsum_f32 + g);
#if defined(__FMA__)
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(b0 + g), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(b1 + g), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(b2 + g), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(b3 + g), vx, a3);
#else
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(b0 + g), vx));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(b1 + g), vx));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(b2 + g), vx));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(b3 + g), vx));
#endif
        }
        float c0 = hsum256(a0);
        float c1 = hsum256(a1);
        float c2 = hsum256(a2);
        float c3 = hsum256(a3);
        for (; g < num_groups; ++g) {
            const float xv = xsum_f32[g];
            c0 += b0[g] * xv;
            c1 += b1[g] * xv;
            c2 += b2[g] * xv;
            c3 += b3[g] * xv;
        }
        drow[n + 0u] = ((static_cast<float>(srow[n + 0u]) * super_scale[n + 0u]) + c0) * ax;
        drow[n + 1u] = ((static_cast<float>(srow[n + 1u]) * super_scale[n + 1u]) + c1) * ax;
        drow[n + 2u] = ((static_cast<float>(srow[n + 2u]) * super_scale[n + 2u]) + c2) * ax;
        drow[n + 3u] = ((static_cast<float>(srow[n + 3u]) * super_scale[n + 3u]) + c3) * ax;
    }
#endif
    for (; n < n_count; ++n) {
        const float *bn = subblock_bias + static_cast<size_t>(n) * num_groups;
        float corr = 0.0f;
        for (uint32_t g = 0u; g < num_groups; ++g) {
            corr += bn[g] * xsum_f32[g];
        }
        drow[n] = ((static_cast<float>(srow[n]) * super_scale[n]) + corr) * ax;
    }
}

static enum ggml_status compute_mul_mat(
    ggml_litenpu_backend_ctx *bctx,
    struct ggml_tensor       *dst)
{
    if (bctx == nullptr || bctx->dev_ctx == nullptr || dst == nullptr) {
        return GGML_STATUS_FAILED;
    }
    ggml_litenpu_device_ctx *dev_ctx = bctx->dev_ctx;
    const struct ggml_tensor *src0 = dst->src[0];
    const struct ggml_tensor *src1 = dst->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return GGML_STATUS_FAILED;
    }

    if (ggml_litenpu_buffer_has_weight_load_failed(src0)) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: weight buffer for '%s' failed VRAM load during set_tensor\n",
                     dev_ctx->name.c_str(), src0->name);
        return GGML_STATUS_ALLOC_FAILED;
    }

    ggml_litenpu_weight_tensor *wt = ggml_litenpu_buffer_find_weight(src0);
    if (wt == nullptr || wt->num_shards == 0u || wt->shards.size() != wt->num_shards) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: missing repacked weight metadata for '%s'\n",
                     dev_ctx->name.c_str(), src0->name);
        return GGML_STATUS_FAILED;
    }

    const uint32_t k = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t n = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t m = static_cast<uint32_t>(src1->ne[1]);
    if (k != wt->k || n != wt->n ||
        static_cast<uint32_t>(src1->ne[0]) != k ||
        static_cast<uint32_t>(dst->ne[0]) != n ||
        static_cast<uint32_t>(dst->ne[1]) != m) {
        return GGML_STATUS_FAILED;
    }

    /* Resolve activation `X` (src1) directly in Host RAM (zero PCIe FP32 transfers). */
    const float *x_f32 = nullptr;
    ggml_backend_buffer_t src1_buf = resolve_tensor_buf(src1);
    if (src1_buf == nullptr || ggml_backend_buffer_is_host(src1_buf)) {
        x_f32 = static_cast<const float *>(src1->data);
    } else if (ggml_litenpu_buft_is_litenpu(src1_buf->buft)) {
        x_f32 = static_cast<const float *>(
            ggml_litenpu_buffer_get_raw_host_ptr(src1, tensor_2d_span_bytes(src1), true));
    } else {
        return GGML_STATUS_FAILED;
    }
    if (x_f32 == nullptr) {
        return GGML_STATUS_FAILED;
    }

    /* Resolve output `Y` (dst) directly in Host RAM (zero PCIe FP32 transfers). */
    float *y_f32 = nullptr;
    ggml_backend_buffer_t dst_buf = resolve_tensor_buf(dst);
    if (dst_buf == nullptr || ggml_backend_buffer_is_host(dst_buf)) {
        y_f32 = static_cast<float *>(dst->data);
    } else if (ggml_litenpu_buft_is_litenpu(dst_buf->buft)) {
        y_f32 = static_cast<float *>(
            ggml_litenpu_buffer_get_raw_host_ptr(dst, tensor_2d_span_bytes(dst), true));
    } else {
        return GGML_STATUS_FAILED;
    }
    if (y_f32 == nullptr) {
        return GGML_STATUS_FAILED;
    }

    const uint32_t x_row_stride_elems = static_cast<uint32_t>(src1->nb[1] / sizeof(float));
    const uint32_t y_row_stride_elems = static_cast<uint32_t>(dst->nb[1] / sizeof(float));

    const bool has_sub = (wt->needs_subblock_bias &&
                          !wt->subblock_bias.empty() &&
                          wt->num_groups > 0u &&
                          wt->group_size > 0u);
    const uint32_t num_shards = wt->num_shards;

    std::lock_guard<std::mutex> dev_lock(dev_ctx->exec_mutex);

    uint32_t max_tier_m_cap = GGML_LITENPU_M_TIERS[GGML_LITENPU_NUM_M_TIERS - 1u];
    for (uint32_t s = 0u; s < num_shards; ++s) {
        const uint32_t learned = dev_ctx->plan_cache->get_shape_max_tier_m(wt->shards[s]->plan_key);
        if (learned < max_tier_m_cap) {
            max_tier_m_cap = learned;
        }
    }
    uint32_t m_pos = 0u;
    while (m_pos < m) {
        uint32_t tier_m = 1u;
        uint32_t chunk_m = 1u;
        litenpu_context_t *ctxs[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_io_info_t  in_infos[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_io_info_t  out_infos[GGML_LITENPU_MAX_SHARDS]{};

        /* Acquire shape-keyed external-weight templates for all shards, stepping down `tier_m`
         * cleanly on VRAM/bounds/plan-limit errors and caching the per-shape max feasible tier. */
        while (true) {
            (void)ggml_litenpu_plan_cache::select_m_tier_capped(
                m - m_pos, max_tier_m_cap, &tier_m, &chunk_m);

            ggml_litenpu_template_key protect_keys[GGML_LITENPU_MAX_SHARDS]{};
            for (uint32_t s = 0u; s < num_shards; ++s) {
                const ggml_litenpu_weight_shard *sh = wt->shards[s].get();
                protect_keys[s].k              = sh->plan_key.k;
                protect_keys[s].n_shard        = sh->plan_key.n_shard;
                protect_keys[s].w_dtype        = sh->plan_key.w_dtype;
                protect_keys[s].group_size     = sh->plan_key.group_size;
                protect_keys[s].out_dtype      = sh->plan_key.out_dtype;
                protect_keys[s].tier_m         = tier_m;
                protect_keys[s].preferred_core = sh->preferred_core;
            }

            int acq_rc = LITENPU_OK;
            for (uint32_t s = 0u; s < num_shards; ++s) {
                ggml_litenpu_weight_shard *sh = wt->shards[s].get();
                if (sh->weight_bo == nullptr) {
                    return GGML_STATUS_ALLOC_FAILED;
                }
                acq_rc = dev_ctx->plan_cache->acquire_template(
                    sh->plan_key,
                    tier_m,
                    sh->preferred_core,
                    sh->info.packed_bytes,
                    protect_keys,
                    num_shards,
                    &ctxs[s],
                    &in_infos[s],
                    &out_infos[s],
                    &sh->int8_fallback_rshift);
                if (acq_rc != LITENPU_OK || ctxs[s] == nullptr) {
                    break;
                }
            }
            if (acq_rc == LITENPU_OK) {
                break;
            }
            if (is_tier_stepdown_error(acq_rc) && tier_m > 1u) {
                if (acq_rc == LITENPU_ERR_NO_MEM) {
                    dev_ctx->plan_cache->evict_non_donor_templates(nullptr, 0u);
                }
                max_tier_m_cap = tier_m / 2u;
                if (max_tier_m_cap < 1u) {
                    max_tier_m_cap = 1u;
                }
                for (uint32_t s = 0u; s < num_shards; ++s) {
                    dev_ctx->plan_cache->set_shape_max_tier_m(
                        wt->shards[s]->plan_key, max_tier_m_cap);
                }
                continue;
            }
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: acquire_template(M=%u, K=%u, N=%u) failed: %s\n",
                         dev_ctx->name.c_str(), tier_m, k, n, litenpu_strerror(acq_rc));
            return (acq_rc == LITENPU_ERR_NO_MEM) ? GGML_STATUS_ALLOC_FAILED : GGML_STATUS_FAILED;
        }

        /* Dynamic FP32 -> INT8 quantization of `chunk_m` rows + zero-pad tail rows to `tier_m`.
         * Parallelize across rows on `dense_cpu_pool` for Prefill (`chunk_m >= 16`); keep
         * `chunk_m < 16` inline on caller thread with zero wakeup overhead. */
        const size_t x_i8_bytes = static_cast<size_t>(tier_m) * k;
        bctx->x_i8_scratch.resize(x_i8_bytes);
        bctx->alpha_x_scratch.resize(chunk_m);
        if (has_sub) {
            bctx->x_subblock_sum_scratch.resize(static_cast<size_t>(chunk_m) * wt->num_groups);
        }

        const float *x_chunk_base = x_f32 + static_cast<size_t>(m_pos) * x_row_stride_elems;
        if (chunk_m >= 16u && dev_ctx->cpu_threads > 1u) {
            const uint32_t n_parts = std::min<uint32_t>(
                dev_ctx->cpu_threads, std::max<uint32_t>(1u, chunk_m / 4u));
            const uint32_t rows_per = (chunk_m + n_parts - 1u) / n_parts;
            dev_ctx->dense_cpu_pool.parallel_for(n_parts, n_parts, [&](size_t part) {
                const uint32_t r0 = static_cast<uint32_t>(part) * rows_per;
                if (r0 >= chunk_m) {
                    return;
                }
                const uint32_t r_cnt = std::min<uint32_t>(rows_per, chunk_m - r0);
                litenpu_ggml_quant_f32_to_i8_mat(
                    x_chunk_base + static_cast<size_t>(r0) * x_row_stride_elems,
                    r_cnt,
                    k,
                    x_row_stride_elems,
                    k,
                    bctx->x_i8_scratch.data() + static_cast<size_t>(r0) * k,
                    bctx->alpha_x_scratch.data() + r0,
                    nullptr,
                    has_sub ? wt->group_size : 0u,
                    has_sub ? (bctx->x_subblock_sum_scratch.data() + static_cast<size_t>(r0) * wt->num_groups)
                            : nullptr);
            });
        } else {
            litenpu_ggml_quant_f32_to_i8_mat(
                x_chunk_base,
                chunk_m,
                k,
                x_row_stride_elems,
                k,
                bctx->x_i8_scratch.data(),
                bctx->alpha_x_scratch.data(),
                nullptr,
                has_sub ? wt->group_size : 0u,
                has_sub ? bctx->x_subblock_sum_scratch.data() : nullptr);
        }

        if (tier_m > chunk_m) {
            std::memset(
                bctx->x_i8_scratch.data() + static_cast<size_t>(chunk_m) * k,
                0,
                static_cast<size_t>(tier_m - chunk_m) * k);
        }

        /* Upload `x_i8` ONCE into reusable `DEVICE_ONLY` `shared_in_bo` when direct-IO eligible
         * (halves H2C PCIe traffic across 2 cores and avoids per-template `batch_in_stage_bo`). */
        litenpu_bo_t *direct_in_bo = nullptr;
        if (dev_ctx->can_direct_in_bo) {
            bool all_raw_in = true;
            for (uint32_t s = 0u; s < num_shards; ++s) {
                if (in_infos[s].layout != LITENPU_IO_LAYOUT_RAW ||
                    in_infos[s].byte_size != static_cast<uint64_t>(x_i8_bytes)) {
                    all_raw_in = false;
                    break;
                }
            }
            if (all_raw_in) {
                litenpu_bo_t *cand_in = ensure_shared_in_bo_locked(
                    dev_ctx, static_cast<uint64_t>(x_i8_bytes));
                if (cand_in != nullptr &&
                    ggml_litenpu_bo_write_chunked(
                        dev_ctx->dev, cand_in, 0ULL,
                        bctx->x_i8_scratch.data(),
                        static_cast<uint64_t>(x_i8_bytes)) == LITENPU_OK) {
                    direct_in_bo = cand_in;
                }
            }
        }

        /* Prepare per-shard external-weight batch items + direct-IO output BOs. */
        litenpu_tensor_view_t    in_views[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_tensor_view_t    out_views[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_batch_item_ext_t ext_items[GGML_LITENPU_MAX_SHARDS]{};
        const void              *shard_out_ptr[GGML_LITENPU_MAX_SHARDS]{};

        for (uint32_t s = 0u; s < num_shards; ++s) {
            const ggml_litenpu_weight_shard *sh = wt->shards[s].get();
            const size_t shard_out_elems = static_cast<size_t>(tier_m) * sh->info.n_count;
            const size_t elem_bytes = (wt->out_dtype == LITENPU_DTYPE_INT32)
                                          ? sizeof(int32_t)
                                          : sizeof(int8_t);
            const uint64_t shard_out_bytes = static_cast<uint64_t>(shard_out_elems) * elem_bytes;

            if (direct_in_bo != nullptr) {
                fill_tensor_view_from_io(&in_views[s], nullptr, in_infos[s]);
                in_views[s].bo        = direct_in_bo;
                in_views[s].bo_offset = 0ULL;
            } else {
                fill_tensor_view_from_io(&in_views[s], bctx->x_i8_scratch.data(), in_infos[s]);
            }

            litenpu_bo_t *direct_out_bo = nullptr;
            if (out_infos[s].layout == LITENPU_IO_LAYOUT_RAW &&
                out_infos[s].byte_size == shard_out_bytes) {
                direct_out_bo = ensure_shared_out_bo_locked(dev_ctx, s, shard_out_bytes);
            }

            if (direct_out_bo != nullptr) {
                void *hptr = litenpu_bo_host_ptr(direct_out_bo);
                fill_tensor_view_from_io(&out_views[s], hptr, out_infos[s]);
                out_views[s].bo        = direct_out_bo;
                out_views[s].bo_offset = 0ULL;
                shard_out_ptr[s]       = hptr;
                if (wt->out_dtype != LITENPU_DTYPE_INT32) {
                    bctx->y_i32_shards[s].resize(shard_out_elems);
                }
            } else if (wt->out_dtype == LITENPU_DTYPE_INT32) {
                bctx->y_i32_shards[s].resize(shard_out_elems);
                fill_tensor_view_from_io(&out_views[s], bctx->y_i32_shards[s].data(), out_infos[s]);
                shard_out_ptr[s] = bctx->y_i32_shards[s].data();
            } else {
                bctx->y_i8_shards[s].resize(shard_out_elems);
                bctx->y_i32_shards[s].resize(shard_out_elems);
                fill_tensor_view_from_io(&out_views[s], bctx->y_i8_shards[s].data(), out_infos[s]);
                shard_out_ptr[s] = bctx->y_i8_shards[s].data();
            }

            litenpu_batch_item_ext_init_default(&ext_items[s]);
            ext_items[s].base.inputs     = &in_views[s];
            ext_items[s].base.num_in     = 1u;
            ext_items[s].base.outputs    = &out_views[s];
            ext_items[s].base.num_out    = 1u;
            ext_items[s].const_bo        = sh->weight_bo;
            ext_items[s].const_bo_offset = 0ULL;
            ext_items[s].flags           = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
        }

        /* Pre-convert M=1 `x_subblock_sum` once from INT32 to FP32 for fast AVX2 FMA dequant. */
        float *y_chunk_base = y_f32 + static_cast<size_t>(m_pos) * y_row_stride_elems;
        std::vector<float> xsum_f32_m1;
        if (has_sub && chunk_m == 1u) {
            xsum_f32_m1.resize(wt->num_groups);
            const int32_t *xsum = bctx->x_subblock_sum_scratch.data();
            for (uint32_t g = 0u; g < wt->num_groups; ++g) {
                xsum_f32_m1[g] = static_cast<float>(xsum[g]);
            }
        }

        auto dequant_single_shard = [&](uint32_t s) {
            const ggml_litenpu_weight_shard *sh = wt->shards[s].get();
            const uint32_t n_start = sh->info.n_start;
            const uint32_t n_count = sh->info.n_count;
            const int32_t *s_i32 = nullptr;
            if (wt->out_dtype == LITENPU_DTYPE_INT32) {
                s_i32 = static_cast<const int32_t *>(shard_out_ptr[s]);
            } else {
                const int8_t *src_i8 = static_cast<const int8_t *>(shard_out_ptr[s]);
                const size_t cnt = static_cast<size_t>(chunk_m) * n_count;
                const uint8_t rsh = sh->int8_fallback_rshift;
                for (size_t idx = 0u; idx < cnt; ++idx) {
                    bctx->y_i32_shards[s][idx] = ggml_litenpu_widen_i8_lshift_i32(src_i8[idx], rsh);
                }
                s_i32 = bctx->y_i32_shards[s].data();
            }
            if (has_sub && chunk_m == 1u) {
                dequant_shard_m1_subblock(
                    s_i32,
                    n_count,
                    bctx->alpha_x_scratch[0],
                    wt->super_scale.data() + n_start,
                    wt->subblock_bias.data() + static_cast<size_t>(n_start) * wt->num_groups,
                    xsum_f32_m1.data(),
                    wt->num_groups,
                    y_chunk_base + n_start);
            } else {
                litenpu_ggml_dequant_i32_to_f32_mat(
                    s_i32,
                    chunk_m,
                    n_count,
                    n_count,
                    bctx->alpha_x_scratch.data(),
                    wt->super_scale.data() + n_start,
                    has_sub ? (wt->subblock_bias.data() + static_cast<size_t>(n_start) * wt->num_groups)
                            : nullptr,
                    has_sub ? bctx->x_subblock_sum_scratch.data() : nullptr,
                    has_sub ? wt->num_groups : 0u,
                    nullptr,
                    nullptr,
                    false,
                    y_chunk_base + n_start,
                    y_row_stride_elems);
            }
        };

        /* Execute: single-core direct call or concurrent multi-core dispatch via persistent
         * `dense_async_pool`. For decode (`chunk_m < 16`), fuse per-shard dequant into each
         * shard's own thread so all shards dequantize in parallel with zero extra sync! */
        const bool fuse_shard_dequant = (chunk_m < 16u);
        int run_rc = LITENPU_OK;
        if (num_shards == 1u) {
            run_rc = litenpu_context_run_batch_ext(ctxs[0], &ext_items[0], 1u, nullptr);
            if (run_rc == LITENPU_OK && fuse_shard_dequant) {
                dequant_single_shard(0u);
            }
        } else {
            dev_ctx->dense_async_pool.ensure_workers(num_shards - 1u);
            int shard_rc[GGML_LITENPU_MAX_SHARDS]{};
            ggml_litenpu_async_task tasks[GGML_LITENPU_MAX_SHARDS];
            auto run_one_shard = [&](uint32_t s) {
                const int rc = litenpu_context_run_batch_ext(ctxs[s], &ext_items[s], 1u, nullptr);
                shard_rc[s] = rc;
                if (rc == LITENPU_OK && fuse_shard_dequant) {
                    dequant_single_shard(s);
                }
            };
            struct shard_job {
                decltype(&run_one_shard) fn_ptr;
                uint32_t                 shard_idx;
                void operator()() const {
                    (*fn_ptr)(shard_idx);
                }
            };
            shard_job jobs[GGML_LITENPU_MAX_SHARDS]{};
            for (uint32_t s = 1u; s < num_shards; ++s) {
                jobs[s] = shard_job{ &run_one_shard, s };
                dev_ctx->dense_async_pool.submit(tasks[s], jobs[s]);
            }
            run_one_shard(0u);
            for (uint32_t s = 1u; s < num_shards; ++s) {
                tasks[s].wait();
            }
            for (uint32_t s = 0u; s < num_shards; ++s) {
                if (shard_rc[s] != LITENPU_OK) {
                    run_rc = shard_rc[s];
                    break;
                }
            }
        }
        if (run_rc != LITENPU_OK) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: GEMM execution failed (M=%u, K=%u, N=%u, shards=%u): %s\n",
                         dev_ctx->name.c_str(), tier_m, k, n, num_shards, litenpu_strerror(run_rc));
            return (run_rc == LITENPU_ERR_NO_MEM) ? GGML_STATUS_ALLOC_FAILED : GGML_STATUS_FAILED;
        }

        if (!fuse_shard_dequant) {
            /* Prepare INT32 pointers (widening legacy INT8 fallback if needed). */
            const int32_t *shard_i32_ptrs[GGML_LITENPU_MAX_SHARDS]{};
            for (uint32_t s = 0u; s < num_shards; ++s) {
                const ggml_litenpu_weight_shard *sh = wt->shards[s].get();
                if (wt->out_dtype == LITENPU_DTYPE_INT32) {
                    shard_i32_ptrs[s] = static_cast<const int32_t *>(shard_out_ptr[s]);
                } else {
                    const int8_t *src_i8 = static_cast<const int8_t *>(shard_out_ptr[s]);
                    const size_t cnt = static_cast<size_t>(chunk_m) * sh->info.n_count;
                    const uint8_t rsh = sh->int8_fallback_rshift;
                    for (size_t idx = 0u; idx < cnt; ++idx) {
                        bctx->y_i32_shards[s][idx] = ggml_litenpu_widen_i8_lshift_i32(src_i8[idx], rsh);
                    }
                    shard_i32_ptrs[s] = bctx->y_i32_shards[s].data();
                }
            }

            /* Parallelized Prefill (`chunk_m >= 16`) INT32 -> FP32 dequant across `dense_cpu_pool`. */
            if (dev_ctx->cpu_threads > 1u) {
                const uint32_t n_parts = std::min<uint32_t>(
                    dev_ctx->cpu_threads, std::max<uint32_t>(1u, chunk_m / 4u));
                const uint32_t rows_per = (chunk_m + n_parts - 1u) / n_parts;
                dev_ctx->dense_cpu_pool.parallel_for(n_parts, n_parts, [&](size_t part) {
                    const uint32_t r0 = static_cast<uint32_t>(part) * rows_per;
                    if (r0 >= chunk_m) {
                        return;
                    }
                    const uint32_t r_cnt = std::min<uint32_t>(rows_per, chunk_m - r0);
                    for (uint32_t s = 0u; s < num_shards; ++s) {
                        const ggml_litenpu_weight_shard *sh = wt->shards[s].get();
                        const uint32_t n_start = sh->info.n_start;
                        const uint32_t n_count = sh->info.n_count;
                        litenpu_ggml_dequant_i32_to_f32_mat(
                            shard_i32_ptrs[s] + static_cast<size_t>(r0) * n_count,
                            r_cnt,
                            n_count,
                            n_count,
                            bctx->alpha_x_scratch.data() + r0,
                            wt->super_scale.data() + n_start,
                            has_sub ? (wt->subblock_bias.data() + static_cast<size_t>(n_start) * wt->num_groups)
                                    : nullptr,
                            has_sub ? (bctx->x_subblock_sum_scratch.data() + static_cast<size_t>(r0) * wt->num_groups)
                                    : nullptr,
                            has_sub ? wt->num_groups : 0u,
                            nullptr,
                            nullptr,
                            false,
                            y_chunk_base + static_cast<size_t>(r0) * y_row_stride_elems + n_start,
                            y_row_stride_elems);
                    }
                });
            } else {
                for (uint32_t s = 0u; s < num_shards; ++s) {
                    dequant_single_shard(s);
                }
            }
        }

        m_pos += chunk_m;
    }

    return GGML_STATUS_SUCCESS;
}

/* `ggml_backend_i` Callbacks ------------------------------------------------------------------- */

static const char *ggml_litenpu_backend_get_name(ggml_backend_t backend) {
    auto *bctx = static_cast<ggml_litenpu_backend_ctx *>(backend->context);
    return (bctx != nullptr && bctx->dev_ctx != nullptr)
               ? bctx->dev_ctx->name.c_str()
               : "LiteNPU";
}

static void ggml_litenpu_backend_free(ggml_backend_t backend) {
    if (backend == nullptr) {
        return;
    }
    auto *bctx = static_cast<ggml_litenpu_backend_ctx *>(backend->context);
    delete bctx;
    delete backend;
}

static enum ggml_status ggml_litenpu_backend_graph_compute(
    ggml_backend_t       backend,
    struct ggml_cgraph  *cgraph)
{
    auto *bctx = static_cast<ggml_litenpu_backend_ctx *>(backend->context);
    if (bctx == nullptr || cgraph == nullptr) {
        return GGML_STATUS_FAILED;
    }

    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor *node = ggml_graph_node(cgraph, i);
        if (node == nullptr || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            case GGML_OP_MUL_MAT: {
                const enum ggml_status mm_st = compute_mul_mat(bctx, node);
                if (mm_st != GGML_STATUS_SUCCESS) {
                    return mm_st;
                }
                break;
            }

            case GGML_OP_MUL_MAT_ID:
                if (!ggml_litenpu_compute_mul_mat_id(bctx, node)) {
                    return GGML_STATUS_FAILED;
                }
                break;

            default:
                std::fprintf(stderr, "[ggml-litenpu] unsupported op in graph_compute: %s\n",
                             ggml_op_name(node->op));
                return GGML_STATUS_FAILED;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i g_litenpu_backend_i = {
    /* .get_name           = */ ggml_litenpu_backend_get_name,
    /* .free               = */ ggml_litenpu_backend_free,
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
    /* .graph_compute      = */ ggml_litenpu_backend_graph_compute,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

static ggml_guid_t ggml_litenpu_guid(void) {
    static const ggml_guid k_guid = {
        0x4c, 0x69, 0x74, 0x65, 0x4e, 0x50, 0x55, 0x01,
        0xa7, 0x4c, 0x91, 0x3b, 0x5e, 0x20, 0x88, 0xd4
    };
    return const_cast<ggml_guid_t>(&k_guid);
}

/* `ggml_backend_device_i` Callbacks ------------------------------------------------------------ */

static const char *ggml_litenpu_dev_get_name(ggml_backend_dev_t dev) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return (dev_ctx != nullptr) ? dev_ctx->name.c_str() : "LiteNPU";
}

static const char *ggml_litenpu_dev_get_description(ggml_backend_dev_t dev) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return (dev_ctx != nullptr) ? dev_ctx->description.c_str() : "LiteNPU Accelerator";
}

static void ggml_litenpu_dev_get_memory(
    ggml_backend_dev_t dev,
    size_t            *free_out,
    size_t            *total_out)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    uint64_t total_b = 0ULL;
    uint64_t free_b  = 0ULL;

    if (dev_ctx != nullptr && dev_ctx->dev != nullptr) {
        bool got_live_info = false;
        litenpu_device_info_t dinfo{};
        if (litenpu_get_device_info(dev_ctx->dev, &dinfo) == LITENPU_OK) {
            total_b       = dinfo.mem_total_bytes;
            free_b        = dinfo.mem_free_bytes;
            got_live_info = true;
        }
        if (total_b == 0ULL) {
            total_b = (dev_ctx->hw_info.mem_total_bytes != 0ULL)
                          ? dev_ctx->hw_info.mem_total_bytes
                          : dev_ctx->hw_info.vram_bytes;
        }
        if (!got_live_info && free_b == 0ULL && total_b > 0ULL) {
            free_b = dev_ctx->dev_info.mem_free_bytes;
        }
    }
    if (free_out != nullptr) {
        *free_out = static_cast<size_t>(free_b);
    }
    if (total_out != nullptr) {
        *total_out = static_cast<size_t>(total_b);
    }
}

static enum ggml_backend_dev_type ggml_litenpu_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_litenpu_dev_get_props(
    ggml_backend_dev_t             dev,
    struct ggml_backend_dev_props *props)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    props->name        = ggml_litenpu_dev_get_name(dev);
    props->description = ggml_litenpu_dev_get_description(dev);
    props->type        = ggml_litenpu_dev_get_type(dev);
    ggml_litenpu_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->device_id   = (dev_ctx != nullptr && !dev_ctx->pci_bdf.empty())
                             ? dev_ctx->pci_bdf.c_str()
                             : nullptr;
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_litenpu_dev_init_backend(
    ggml_backend_dev_t dev,
    const char        *params)
{
    GGML_UNUSED(params);
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    if (dev_ctx == nullptr) {
        return nullptr;
    }
    auto *bctx = new (std::nothrow) ggml_litenpu_backend_ctx();
    if (bctx == nullptr) {
        return nullptr;
    }
    bctx->dev_ctx = dev_ctx;

    auto *backend = new (std::nothrow) ggml_backend{
        /* .guid    = */ ggml_litenpu_guid(),
        /* .iface   = */ g_litenpu_backend_i,
        /* .device  = */ dev,
        /* .context = */ bctx,
    };
    if (backend == nullptr) {
        delete bctx;
        return nullptr;
    }
    return backend;
}

static ggml_backend_buffer_type_t ggml_litenpu_dev_get_buffer_type(ggml_backend_dev_t dev) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    return (dev_ctx != nullptr) ? &dev_ctx->buft : nullptr;
}

static bool ggml_litenpu_dev_supports_buft(
    ggml_backend_dev_t         dev,
    ggml_backend_buffer_type_t buft)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    if (dev_ctx == nullptr || buft == nullptr) {
        return false;
    }
    if (buft == &dev_ctx->buft || buft == &dev_ctx->moe_buft) {
        return true;
    }
    /* Preserve strict multi-card isolation: reject other cards' LiteNPU / LiteNPU_MoE bufts. */
    if (ggml_litenpu_buft_is_litenpu(buft) || ggml_litenpu_buft_is_litenpu_moe(buft)) {
        return false;
    }
    /* Accept Host CPU buffers directly so ggml_backend_sched keeps FP32 activations and MoE
     * router IDs in Host RAM with ZERO PCIe copies (while LiteNPU<i> keeps is_host() == false). */
    return ggml_backend_buft_is_host(buft);
}

static bool ggml_litenpu_dev_supports_op(
    ggml_backend_dev_t        dev,
    const struct ggml_tensor *op)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    if (dev_ctx == nullptr || op == nullptr) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            /* Zero-copy metadata / pre-allocated leaf tensors required by ggml_backend_sched. */
            return true;
        case GGML_OP_MUL_MAT:
            break;
        case GGML_OP_MUL_MAT_ID:
            return ggml_litenpu_moe_supports_op(dev_ctx, op);
        default:
            return false;
    }

    const struct ggml_tensor *src0 = op->src[0];
    const struct ggml_tensor *src1 = op->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }

    /* Reject external scale tensors (FP8/NVFP4) and Hadamard-hinted projections. */
    if (op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    if (op->op_params[1] == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    /* Output and activation must be contiguous 2D F32 (reject batched 3D/4D attention). */
    if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src1->ne[1] < 1) {
        return false;
    }

    /* Unwrap view_src to check both host-pinned naming and backing buffer ownership. */
    const struct ggml_tensor *src0_base = src0;
    while (src0_base->view_src != nullptr) {
        src0_base = src0_base->view_src;
    }

    /* Resident boundary policy: keep embeddings, lm_head (default), and MoE routers on Host. */
    if (ggml_litenpu_is_host_pinned_weight_name(src0->name, dev_ctx->offload_lm_head) ||
        (src0_base != src0 &&
         ggml_litenpu_is_host_pinned_weight_name(src0_base->name, dev_ctx->offload_lm_head))) {
        return false;
    }

    /* Verify supported quantized weight format & hardware capability / alignment. */
    if (!ggml_litenpu_is_supported_weight_tensor(dev_ctx, src0, nullptr)) {
        return false;
    }

    /* If src0 (or its view_src root) already has a buffer assigned, it must reside on THIS
     * device's `LiteNPU<i>` buft. During scheduler planning queries (`buffer == nullptr`),
     * shape/dtype validation passes. */
    ggml_backend_buffer_t src0_buf =
        (src0->buffer != nullptr) ? src0->buffer : src0_base->buffer;
    if (src0_buf != nullptr && src0_buf->buft != &dev_ctx->buft) {
        return false;
    }

    return true;
}

static bool ggml_litenpu_dev_offload_op(
    ggml_backend_dev_t        dev,
    const struct ggml_tensor *op)
{
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    /* Never pull Host-resident weights (embeddings, routers, --cpu-moe experts) over PCIe. */
    return false;
}

static const struct ggml_backend_device_i g_litenpu_device_i = {
    /* .get_name             = */ ggml_litenpu_dev_get_name,
    /* .get_description      = */ ggml_litenpu_dev_get_description,
    /* .get_memory           = */ ggml_litenpu_dev_get_memory,
    /* .get_type             = */ ggml_litenpu_dev_get_type,
    /* .get_props            = */ ggml_litenpu_dev_get_props,
    /* .init_backend         = */ ggml_litenpu_dev_init_backend,
    /* .get_buffer_type      = */ ggml_litenpu_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_litenpu_dev_supports_op,
    /* .supports_buft        = */ ggml_litenpu_dev_supports_buft,
    /* .offload_op           = */ ggml_litenpu_dev_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

/* Multi-Device Registry Enumeration ------------------------------------------------------------ */

struct discovered_uri {
    std::string uri;
    std::string pci_bdf;
};

static std::string trim_whitespace(const std::string & s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) {
        --e;
    }
    return s.substr(b, e - b);
}

static std::vector<discovered_uri> enumerate_target_uris() {
    std::vector<discovered_uri> out;

    const char *env_uri = std::getenv("LITENPU_HW_URI");
    if (env_uri == nullptr || env_uri[0] == '\0') {
        env_uri = std::getenv("LITENPU_DEVICE_URI");
    }

    if (env_uri != nullptr && env_uri[0] != '\0') {
        std::string list_str(env_uri);
        size_t pos = 0u;
        while (pos < list_str.size() && out.size() < GGML_LITENPU_MAX_DEVICES) {
            size_t comma = list_str.find(',', pos);
            std::string tok = (comma == std::string::npos)
                                  ? list_str.substr(pos)
                                  : list_str.substr(pos, comma - pos);
            tok = trim_whitespace(tok);
            if (!tok.empty()) {
                out.push_back(discovered_uri{ tok, "" });
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1u;
        }
        return out;
    }

    litenpu_monitor_device_desc_t descs[GGML_LITENPU_MAX_DEVICES]{};
    uint32_t count = 0u;
    const int rc = litenpu_monitor_list_devices(descs, GGML_LITENPU_MAX_DEVICES, &count);
    if (rc == LITENPU_OK && count > 0u) {
        const uint32_t limit = std::min<uint32_t>(count, GGML_LITENPU_MAX_DEVICES);
        for (uint32_t i = 0u; i < limit; ++i) {
            if (descs[i].uri[0] != '\0') {
                out.push_back(discovered_uri{ descs[i].uri, descs[i].pci_bdf });
            }
        }
    }
    return out;
}

static bool env_flag_enabled(const char *env_name) {
    const char *val = std::getenv(env_name);
    if (val == nullptr) {
        return false;
    }
    return std::strcmp(val, "1") == 0 ||
           std::strcmp(val, "true") == 0 ||
           std::strcmp(val, "TRUE") == 0;
}

struct ggml_litenpu_registry_ctx {
    std::vector<std::unique_ptr<ggml_litenpu_device_ctx>> devices;

    explicit ggml_litenpu_registry_ctx(ggml_backend_reg_t owner_reg) {
        const bool offload_lm_head = env_flag_enabled("LITENPU_GGML_OFFLOAD_LM_HEAD");
        const auto uris = enumerate_target_uris();

        int assigned_idx = 0;
        for (const auto & item : uris) {
            litenpu_device_t *dev = nullptr;
            const int open_rc = litenpu_open_uri(item.uri.c_str(), nullptr, &dev);
            if (open_rc != LITENPU_OK || dev == nullptr) {
                std::fprintf(stderr,
                             "[ggml-litenpu] skipping URI '%s': open failed (%s)\n",
                             item.uri.c_str(), litenpu_strerror(open_rc));
                continue;
            }

            litenpu_hw_info_t hw{};
            litenpu_device_info_t dinfo{};
            litenpu_bo_alloc_caps_t caps{};
            if (litenpu_get_hw_info(dev, &hw) != LITENPU_OK ||
                litenpu_get_device_info(dev, &dinfo) != LITENPU_OK) {
                std::fprintf(stderr,
                             "[ggml-litenpu] skipping URI '%s': hardware query failed\n",
                             item.uri.c_str());
                litenpu_close(dev);
                continue;
            }
            (void)litenpu_bo_alloc_caps(dev, &caps);

            auto ctx = std::make_unique<ggml_litenpu_device_ctx>();
            ctx->dev_idx            = assigned_idx;
            ctx->name               = "LiteNPU" + std::to_string(assigned_idx);
            ctx->uri                = item.uri;
            ctx->pci_bdf            = item.pci_bdf;
            ctx->dev                = dev;
            ctx->hw_info            = hw;
            ctx->dev_info           = dinfo;
            ctx->bo_caps            = caps;
            ctx->supports_int32_out = (hw.dtype_mask == 0u) ||
                                      ((hw.dtype_mask & (1u << LITENPU_DTYPE_INT32)) != 0u);
            ctx->supports_lowbit    = (hw.feature_mask & LITENPU_FEAT_LOWBIT) != 0u;
            ctx->can_direct_in_bo   = ((caps.caps & LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) != 0u) &&
                                      ((caps.supported_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u);
            ctx->offload_lm_head    = offload_lm_head;
            {
                const unsigned hw_t = std::thread::hardware_concurrency();
                ctx->cpu_threads = std::max<uint32_t>(1u, std::min<uint32_t>(hw_t > 0u ? hw_t : 4u, 8u));
                const char *ct_env = std::getenv("LITENPU_GGML_CPU_THREADS");
                if (ct_env != nullptr && ct_env[0] != '\0') {
                    char *endp = nullptr;
                    const unsigned long v = std::strtoul(ct_env, &endp, 10);
                    if (endp != ct_env && v > 0UL) {
                        ctx->cpu_threads = static_cast<uint32_t>(std::min<unsigned long>(v, 32UL));
                    }
                }
            }

            const uint64_t total_vram = (hw.mem_total_bytes != 0ULL)
                                            ? hw.mem_total_bytes
                                            : hw.vram_bytes;
            char desc_buf[160];
            std::snprintf(desc_buf, sizeof(desc_buf),
                          "LiteNPU (%s, %u core%s, %ux%ux%u, %llu MiB)",
                          dinfo.name[0] ? dinfo.name : item.uri.c_str(),
                          hw.num_cores,
                          hw.num_cores == 1u ? "" : "s",
                          hw.tile_m, hw.tile_n, hw.tile_k,
                          static_cast<unsigned long long>(total_vram / (1024ULL * 1024ULL)));
            ctx->description = desc_buf;

            ctx->ggml_dev.iface   = g_litenpu_device_i;
            ctx->ggml_dev.reg     = owner_reg;
            ctx->ggml_dev.context = ctx.get();

            ggml_litenpu_init_buffer_type(ctx.get());
            ctx->plan_cache = std::make_unique<ggml_litenpu_plan_cache>(ctx.get());
            ggml_litenpu_init_moe(ctx.get(), owner_reg);

            devices.push_back(std::move(ctx));
            ++assigned_idx;
        }
    }
};

/* `ggml_backend_reg_i` Callbacks --------------------------------------------------------------- */

static const char *ggml_litenpu_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "LiteNPU";
}

static size_t ggml_litenpu_reg_get_device_count(ggml_backend_reg_t reg) {
    auto *rctx = static_cast<ggml_litenpu_registry_ctx *>(reg->context);
    return (rctx != nullptr) ? rctx->devices.size() : 0u;
}

static ggml_backend_dev_t ggml_litenpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto *rctx = static_cast<ggml_litenpu_registry_ctx *>(reg->context);
    if (rctx == nullptr || index >= rctx->devices.size()) {
        return nullptr;
    }
    return &rctx->devices[index]->ggml_dev;
}

static ggml_backend_buffer_type_t *ggml_litenpu_dev_get_extra_bufts(ggml_backend_dev_t dev) {
    if (dev == nullptr || dev->iface.get_name != ggml_litenpu_dev_get_name) {
        return nullptr;
    }
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(dev->context);
    if (dev_ctx == nullptr) {
        return nullptr;
    }
    return dev_ctx->moe_extra_bufts;
}

static void *ggml_litenpu_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    GGML_UNUSED(reg);
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return reinterpret_cast<void *>(ggml_litenpu_dev_get_extra_bufts);
    }
    if (std::strcmp(name, "ggml_litenpu_get_moe_telemetry") == 0) {
        return reinterpret_cast<void *>(ggml_litenpu_get_moe_telemetry);
    }
    if (std::strcmp(name, "ggml_litenpu_moe_flush_bg") == 0) {
        return reinterpret_cast<void *>(ggml_litenpu_moe_flush_bg);
    }
    return nullptr;
}

static const struct ggml_backend_reg_i g_litenpu_reg_i = {
    /* .get_name         = */ ggml_litenpu_reg_get_name,
    /* .get_device_count = */ ggml_litenpu_reg_get_device_count,
    /* .get_device       = */ ggml_litenpu_reg_get_device,
    /* .get_proc_address = */ ggml_litenpu_reg_get_proc_address,
};

} /* namespace */

/* Public Registry Entry Point & Dynamic Plugin Export ------------------------------------------ */

extern "C" {
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_litenpu_reg(void);
}

ggml_backend_reg_t ggml_backend_litenpu_reg(void) {
    struct reg_holder {
        ggml_backend_reg                 reg{};
        ggml_litenpu_registry_ctx        rctx;

        reg_holder()
            : reg{ GGML_BACKEND_API_VERSION, g_litenpu_reg_i, nullptr },
              rctx(&reg)
        {
            reg.context = &rctx;
        }
    };
    static reg_holder holder;
    for (auto & d : holder.rctx.devices) {
        ggml_backend_device_register(&d->moe_ggml_dev);
    }
    return &holder.reg;
}

static int ggml_backend_litenpu_score(void) {
    return 1;
}

GGML_BACKEND_DL_IMPL(ggml_backend_litenpu_reg)
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_litenpu_score)
