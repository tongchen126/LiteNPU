/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Per-device `LiteNPU<i>` ggml buffer type & buffer implementation:
 *   - Dynamic VRAM sizing via `litenpu_get_device_info()` + `litenpu_bo_alloc_caps()`.
 *   - Weight tensors (`Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `Q8_0`) are repacked in
 *     `set_tensor()` via `litenpu_w4_repack` with N-sharding across per-device
 *     `num_cores`, uploaded 1x directly into `DEVICE_ONLY` VRAM `weight_bo`s
 *     (chunked `<= 256 MiB` I/O safe on 256 MiB - 64 GiB+ boards), and the
 *     temporary host repack buffer is immediately freed (zero host duplication).
 *   - Non-weight / compute / activation tensors are backed lazily by 64B-aligned
 *     Host RAM (`raw_host_buf`), performing ZERO FP32 PCIe DMA and consuming
 *     ZERO device VRAM.
 *   - OOM-safe allocation and `weight_load_failed` error propagation so
 *     `llama.cpp` `--fit` / `-ngl` never silently continues with missing weights.
 */

#include "ggml_litenpu_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* Helper Utilities ----------------------------------------------------------------------------- */

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    if (a <= 1ULL) {
        return v;
    }
    const uint64_t rem = v % a;
    return (rem == 0ULL) ? v : (v + (a - rem));
}

bool ggml_litenpu_map_ggml_qtype(enum ggml_type type, litenpu_gguf_qtype_t *qtype_out) {
    litenpu_gguf_qtype_t q;
    switch (type) {
        case GGML_TYPE_Q4_0: q = LITENPU_GGUF_QTYPE_Q4_0; break;
        case GGML_TYPE_Q4_1: q = LITENPU_GGUF_QTYPE_Q4_1; break;
        case GGML_TYPE_Q4_K: q = LITENPU_GGUF_QTYPE_Q4_K; break;
        case GGML_TYPE_Q6_K: q = LITENPU_GGUF_QTYPE_Q6_K; break;
        case GGML_TYPE_Q8_0: q = LITENPU_GGUF_QTYPE_Q8_0; break;
        default:
            return false;
    }
    if (qtype_out != nullptr) {
        *qtype_out = q;
    }
    return true;
}

bool ggml_litenpu_is_host_pinned_weight_name(const char *name, bool offload_lm_head) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    if (std::strstr(name, "token_embd") != nullptr ||
        std::strstr(name, "embed_tokens") != nullptr ||
        std::strstr(name, "tok_embeddings") != nullptr) {
        return true;
    }
    if (std::strstr(name, "ffn_gate_inp") != nullptr) {
        return true;
    }
    if (!offload_lm_head) {
        if (std::strcmp(name, "output.weight") == 0 ||
            std::strcmp(name, "output") == 0 ||
            std::strstr(name, "lm_head") != nullptr) {
            return true;
        }
    }
    return false;
}

bool ggml_litenpu_is_supported_weight_tensor(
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
    if (tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    if (tensor->ne[0] < 32 || tensor->ne[1] < 1) {
        return false;
    }
    if (tensor->ne[0] > 65535 || tensor->ne[1] > 65535) {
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
    if (litenpu_repack_packed_bytes(qtype, n, k, &geom, &packed_bytes, &n_pad, &k_pad, &num_groups) != LITENPU_OK) {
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

/* Chunked `<= 256 MiB` BO I/O ------------------------------------------------------------------ */

int ggml_litenpu_bo_write_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes)
{
    if (size_bytes == 0ULL) {
        return LITENPU_OK;
    }
    if (dev == nullptr || bo == nullptr || src_host == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    const uint8_t *src = static_cast<const uint8_t *>(src_host);
    uint64_t done = 0ULL;
    while (done < size_bytes) {
        const uint64_t rem = size_bytes - done;
        const uint64_t chunk = (rem > GGML_LITENPU_BO_IO_CHUNK_BYTES)
                                   ? GGML_LITENPU_BO_IO_CHUNK_BYTES
                                   : rem;
        const int rc = litenpu_bo_write(dev, bo, dst_offset + done, src + done, chunk);
        if (rc != LITENPU_OK) {
            return rc;
        }
        done += chunk;
    }
    return LITENPU_OK;
}

int ggml_litenpu_bo_read_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes)
{
    if (size_bytes == 0ULL) {
        return LITENPU_OK;
    }
    if (dev == nullptr || bo == nullptr || dst_host == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint8_t *dst = static_cast<uint8_t *>(dst_host);
    uint64_t done = 0ULL;
    while (done < size_bytes) {
        const uint64_t rem = size_bytes - done;
        const uint64_t chunk = (rem > GGML_LITENPU_BO_IO_CHUNK_BYTES)
                                   ? GGML_LITENPU_BO_IO_CHUNK_BYTES
                                   : rem;
        const int rc = litenpu_bo_read(dev, bo, src_offset + done, dst + done, chunk);
        if (rc != LITENPU_OK) {
            return rc;
        }
        done += chunk;
    }
    return LITENPU_OK;
}

/* Per-Buffer Context --------------------------------------------------------------------------- */

struct ggml_litenpu_weight_staging {
    std::vector<uint8_t> raw_gguf;
    size_t               bytes_written = 0u;
};

struct ggml_litenpu_buffer_ctx {
    ggml_litenpu_device_ctx *dev_ctx = nullptr;
    size_t                   size = 0u;
    void                    *base_addr = nullptr;

    /* Lazily allocated 64B-aligned Host RAM backing for non-weight / compute / raw tensors.
     * Allocated once for `size` and never resized until `free_buffer()`, so pointers into
     * `raw_host_buf + rel` remain stable with ZERO VRAM usage and ZERO FP32 PCIe DMA. */
    uint8_t                 *raw_host_buf = nullptr;
    size_t                   raw_host_bytes = 0u;

    /* Latched if any weight repack/VRAM upload failed in `set_tensor()` so inference
     * cleanly returns `GGML_STATUS_ALLOC_FAILED` instead of proceeding with missing weights. */
    std::atomic<bool>        weight_load_failed{ false };

    std::mutex               mutex;
    /* Keyed by byte offset relative to `base_addr` inside this buffer. */
    std::unordered_map<size_t, std::unique_ptr<ggml_litenpu_weight_tensor>> weights;
    std::unordered_map<size_t, ggml_litenpu_weight_staging>                 stagings;
};

static bool ensure_raw_host_buf_locked(ggml_litenpu_buffer_ctx *bctx) {
    if (bctx->raw_host_buf != nullptr) {
        return true;
    }
    if (bctx->size == 0u) {
        return false;
    }
    const size_t alloc_sz = static_cast<size_t>(align_up_u64(static_cast<uint64_t>(bctx->size), 64ULL));
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 64u, alloc_sz) != 0 || ptr == nullptr) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: failed to allocate %zu B host raw buffer\n",
                     (bctx->dev_ctx != nullptr) ? bctx->dev_ctx->name.c_str() : "LiteNPU",
                     alloc_sz);
        return false;
    }
    std::memset(ptr, 0, alloc_sz);
    bctx->raw_host_buf   = static_cast<uint8_t *>(ptr);
    bctx->raw_host_bytes = alloc_sz;
    return true;
}

static void release_weight_tensor_bos(
    ggml_litenpu_device_ctx    *dev_ctx,
    ggml_litenpu_weight_tensor *wt)
{
    if (dev_ctx == nullptr || dev_ctx->dev == nullptr || wt == nullptr) {
        return;
    }
    for (auto & sh : wt->shards) {
        if (sh != nullptr && sh->weight_bo != nullptr) {
            (void)litenpu_bo_free(dev_ctx->dev, sh->weight_bo);
            sh->weight_bo = nullptr;
            sh->weight_bo_bytes = 0ULL;
        }
    }
}

static bool get_tensor_rel_offset(
    const ggml_litenpu_buffer_ctx *bctx,
    const struct ggml_tensor      *tensor,
    size_t                        *rel_out)
{
    if (bctx == nullptr || tensor == nullptr || tensor->data == nullptr || bctx->base_addr == nullptr) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(bctx->base_addr);
    const uintptr_t ptr  = reinterpret_cast<uintptr_t>(tensor->data);
    if (ptr < base) {
        return false;
    }
    const size_t rel = static_cast<size_t>(ptr - base);
    if (rel > bctx->size) {
        return false;
    }
    *rel_out = rel;
    return true;
}

static bool repack_and_register_weight_locked(
    ggml_litenpu_buffer_ctx  *bctx,
    size_t                    rel_off,
    const struct ggml_tensor *tensor,
    litenpu_gguf_qtype_t      qtype,
    const void               *raw_gguf)
{
    ggml_litenpu_device_ctx *dev_ctx = bctx->dev_ctx;
    if (dev_ctx == nullptr || dev_ctx->dev == nullptr) {
        return false;
    }
    const uint32_t k = static_cast<uint32_t>(tensor->ne[0]);
    const uint32_t n = static_cast<uint32_t>(tensor->ne[1]);

    litenpu_repack_geom_t geom{};
    litenpu_repack_geom_from_hw_info(&dev_ctx->hw_info, 0u, &geom);

    const uint32_t tile_n = (geom.tile_n > 0u) ? geom.tile_n : 16u;
    const uint32_t n_tiles = (n + tile_n - 1u) / tile_n;
    const uint32_t num_cores = std::max<uint32_t>(1u, dev_ctx->hw_info.num_cores);
    uint32_t num_shards = 1u;
    if (num_cores >= 2u && n_tiles >= 2u) {
        num_shards = std::min<uint32_t>(std::min<uint32_t>(num_cores, n_tiles), GGML_LITENPU_MAX_SHARDS);
    }

    litenpu_repack_shard_info_t shard_infos[GGML_LITENPU_MAX_SHARDS]{};
    int rc = litenpu_repack_plan_n_shards(qtype, n, k, &geom, num_shards, shard_infos);
    if (rc != LITENPU_OK) {
        std::fprintf(stderr, "[ggml-litenpu] %s: plan_n_shards failed for %s: %s\n",
                     dev_ctx->name.c_str(), tensor->name, litenpu_strerror(rc));
        return false;
    }

    auto wt = std::make_unique<ggml_litenpu_weight_tensor>();
    wt->qtype               = qtype;
    wt->k                   = k;
    wt->n                   = n;
    wt->group_size          = litenpu_repack_effective_group_size(qtype, &geom);
    wt->num_groups          = shard_infos[0].num_groups;
    wt->w_dtype             = litenpu_repack_target_w_dtype(qtype);
    wt->out_dtype           = dev_ctx->supports_int32_out
                                  ? static_cast<uint8_t>(LITENPU_DTYPE_INT32)
                                  : static_cast<uint8_t>(LITENPU_DTYPE_INT8);
    wt->needs_subblock_bias = litenpu_repack_needs_subblock_bias(qtype);
    wt->num_shards          = num_shards;
    wt->super_scale.assign(n, 0.0f);
    if (wt->needs_subblock_bias && wt->num_groups > 0u) {
        wt->subblock_bias.assign(static_cast<size_t>(n) * wt->num_groups, 0.0f);
    }

    std::vector<uint8_t> packed_tmp[GGML_LITENPU_MAX_SHARDS];
    void  *dst_ptrs[GGML_LITENPU_MAX_SHARDS]{};
    size_t dst_sizes[GGML_LITENPU_MAX_SHARDS]{};
    wt->shards.reserve(num_shards);
    for (uint32_t s = 0u; s < num_shards; ++s) {
        auto sh = std::make_unique<ggml_litenpu_weight_shard>();
        sh->dev_ctx        = dev_ctx;
        sh->info           = shard_infos[s];
        sh->shard_idx      = s;
        sh->preferred_core = (num_shards > 1u && num_cores > 1u)
                                 ? (s % num_cores)
                                 : LITENPU_CORE_ANY;
        sh->plan_key.k          = k;
        sh->plan_key.n_shard    = shard_infos[s].n_count;
        sh->plan_key.w_dtype    = wt->w_dtype;
        sh->plan_key.group_size = static_cast<uint16_t>(wt->group_size);
        sh->plan_key.out_dtype  = wt->out_dtype;
        sh->int8_fallback_rshift =
            (wt->out_dtype != LITENPU_DTYPE_INT32)
                ? ggml_litenpu_plan_cache::compute_int8_fallback_rshift(sh->plan_key)
                : 0u;

        packed_tmp[s].resize(shard_infos[s].packed_bytes, 0u);
        dst_ptrs[s]  = packed_tmp[s].data();
        dst_sizes[s] = packed_tmp[s].size();
        wt->shards.push_back(std::move(sh));
    }

    rc = litenpu_repack_gguf_sharded(
        qtype,
        raw_gguf,
        n,
        k,
        &geom,
        num_shards,
        dst_ptrs,
        dst_sizes,
        wt->super_scale.data(),
        wt->subblock_bias.empty() ? nullptr : wt->subblock_bias.data(),
        wt->subblock_bias.size(),
        nullptr);
    if (rc != LITENPU_OK) {
        std::fprintf(stderr, "[ggml-litenpu] %s: repack_gguf_sharded failed for %s: %s\n",
                     dev_ctx->name.c_str(), tensor->name, litenpu_strerror(rc));
        return false;
    }

    /* Release any previous weight registered at the same offset first. */
    auto prev_it = bctx->weights.find(rel_off);
    if (prev_it != bctx->weights.end()) {
        release_weight_tensor_bos(dev_ctx, prev_it->second.get());
        bctx->weights.erase(prev_it);
    }

    /* Upload exact 1x packed shard weights directly into VRAM BOs (zero host copy retained). */
    const uint64_t align = std::max<uint64_t>(64ULL, dev_ctx->bo_caps.min_align_bytes);
    uint32_t pref_flags = 0u;
    if ((dev_ctx->bo_caps.supported_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u) {
        pref_flags = LITENPU_BO_FLAG_DEVICE_ONLY;
    }

    for (uint32_t s = 0u; s < num_shards; ++s) {
        const uint64_t alloc_sz = align_up_u64(static_cast<uint64_t>(packed_tmp[s].size()), align);
        litenpu_bo_t *wbo = nullptr;
        rc = litenpu_bo_alloc_ex(
            dev_ctx->dev, LITENPU_BO_WEIGHTS, alloc_sz, align, pref_flags, &wbo);
        if (rc != LITENPU_OK && pref_flags != 0u) {
            rc = litenpu_bo_alloc_ex(
                dev_ctx->dev, LITENPU_BO_WEIGHTS, alloc_sz, align, 0u, &wbo);
        }
        if (rc != LITENPU_OK || wbo == nullptr) {
            litenpu_device_info_t dinfo{};
            (void)litenpu_get_device_info(dev_ctx->dev, &dinfo);
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: VRAM weight BO alloc failed for '%s' shard %u/%u "
                         "(%llu B, free=%llu/%llu B): %s\n",
                         dev_ctx->name.c_str(), tensor->name, s, num_shards,
                         static_cast<unsigned long long>(alloc_sz),
                         static_cast<unsigned long long>(dinfo.mem_free_bytes),
                         static_cast<unsigned long long>(dinfo.mem_total_bytes),
                         litenpu_strerror(rc));
            release_weight_tensor_bos(dev_ctx, wt.get());
            return false;
        }

        rc = ggml_litenpu_bo_write_chunked(
            dev_ctx->dev, wbo, 0ULL, packed_tmp[s].data(), static_cast<uint64_t>(packed_tmp[s].size()));
        if (rc != LITENPU_OK) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: VRAM weight BO upload failed for '%s' shard %u/%u (%zu B): %s\n",
                         dev_ctx->name.c_str(), tensor->name, s, num_shards,
                         packed_tmp[s].size(), litenpu_strerror(rc));
            (void)litenpu_bo_free(dev_ctx->dev, wbo);
            release_weight_tensor_bos(dev_ctx, wt.get());
            return false;
        }

        wt->shards[s]->weight_bo       = wbo;
        wt->shards[s]->weight_bo_bytes = alloc_sz;
        /* Immediately release temporary host repack storage for this shard. */
        packed_tmp[s].clear();
        packed_tmp[s].shrink_to_fit();
    }

    bctx->weights[rel_off] = std::move(wt);
    return true;
}

/* `ggml_backend_buffer_i` Callbacks ------------------------------------------------------------ */

static void ggml_litenpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr) {
        return;
    }
    if (bctx->dev_ctx != nullptr) {
        for (auto & kv : bctx->weights) {
            release_weight_tensor_bos(bctx->dev_ctx, kv.second.get());
        }
    }
    bctx->weights.clear();
    bctx->stagings.clear();
    if (bctx->raw_host_buf != nullptr) {
        std::free(bctx->raw_host_buf);
        bctx->raw_host_buf = nullptr;
        bctx->raw_host_bytes = 0u;
    }
    delete bctx;
    buffer->context = nullptr;
}

static void *ggml_litenpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    return (bctx != nullptr) ? bctx->base_addr : nullptr;
}

static enum ggml_status ggml_litenpu_buffer_init_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor)
{
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    return GGML_STATUS_SUCCESS;
}

static void ggml_litenpu_buffer_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor,
    uint8_t               value,
    size_t                offset,
    size_t                size)
{
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr || tensor == nullptr || size == 0u) {
        return;
    }
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (rel + offset + size > bctx->size) {
        return;
    }
    if (value == 0u && bctx->raw_host_buf == nullptr) {
        return;
    }
    if (!ensure_raw_host_buf_locked(bctx)) {
        return;
    }
    std::memset(bctx->raw_host_buf + rel + offset, value, size);
}

static void ggml_litenpu_buffer_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor,
    const void           *data,
    size_t                offset,
    size_t                size)
{
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr || tensor == nullptr || data == nullptr || size == 0u) {
        return;
    }
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);

    litenpu_gguf_qtype_t qtype = LITENPU_GGUF_QTYPE_Q4_0;
    if (ggml_litenpu_is_supported_weight_tensor(bctx->dev_ctx, tensor, &qtype) &&
        !ggml_litenpu_is_host_pinned_weight_name(tensor->name, bctx->dev_ctx->offload_lm_head)) {
        const size_t total_nbytes = ggml_nbytes(tensor);
        if (offset == 0u && size == total_nbytes) {
            bctx->stagings.erase(rel);
            if (!repack_and_register_weight_locked(bctx, rel, tensor, qtype, data)) {
                bctx->weight_load_failed.store(true, std::memory_order_release);
            }
            return;
        }
        if (offset + size <= total_nbytes) {
            auto & st = bctx->stagings[rel];
            if (st.raw_gguf.size() != total_nbytes) {
                st.raw_gguf.assign(total_nbytes, 0u);
                st.bytes_written = 0u;
            }
            std::memcpy(st.raw_gguf.data() + offset, data, size);
            st.bytes_written += size;
            if (st.bytes_written >= total_nbytes) {
                if (!repack_and_register_weight_locked(
                        bctx, rel, tensor, qtype, st.raw_gguf.data())) {
                    bctx->weight_load_failed.store(true, std::memory_order_release);
                }
                bctx->stagings.erase(rel);
            }
            return;
        }
    }

    if (rel + offset + size > bctx->size) {
        return;
    }
    if (!ensure_raw_host_buf_locked(bctx)) {
        return;
    }
    std::memcpy(bctx->raw_host_buf + rel + offset, data, size);
}

static void ggml_litenpu_buffer_get_tensor(
    ggml_backend_buffer_t     buffer,
    const struct ggml_tensor *tensor,
    void                     *data,
    size_t                    offset,
    size_t                    size)
{
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr || tensor == nullptr || data == nullptr || size == 0u) {
        return;
    }
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (rel + offset + size > bctx->size) {
        return;
    }
    if (bctx->raw_host_buf == nullptr) {
        std::memset(data, 0, size);
        return;
    }
    std::memcpy(data, bctx->raw_host_buf + rel + offset, size);
}

static bool ggml_litenpu_buffer_cpy_tensor(
    ggml_backend_buffer_t     buffer,
    const struct ggml_tensor *src,
    struct ggml_tensor       *dst)
{
    if (buffer == nullptr || src == nullptr || dst == nullptr ||
        src->buffer == nullptr || dst->buffer != buffer) {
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
        ggml_litenpu_buffer_set_tensor(buffer, dst, src->data, 0u, nbytes);
        return true;
    }
    if (ggml_litenpu_buft_is_litenpu(src->buffer->buft)) {
        const void *src_ptr = ggml_litenpu_buffer_get_raw_host_ptr(src, nbytes, false);
        if (src_ptr == nullptr) {
            ggml_litenpu_buffer_memset_tensor(buffer, dst, 0u, 0u, nbytes);
            return true;
        }
        ggml_litenpu_buffer_set_tensor(buffer, dst, src_ptr, 0u, nbytes);
        return true;
    }
    return false;
}

static void ggml_litenpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr || bctx->size == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && bctx->raw_host_buf == nullptr) {
        return;
    }
    if (value == 0u && bctx->raw_host_buf == nullptr) {
        return;
    }
    if (!ensure_raw_host_buf_locked(bctx)) {
        return;
    }
    std::memset(bctx->raw_host_buf, value, bctx->size);
}

static void ggml_litenpu_buffer_reset(ggml_backend_buffer_t buffer) {
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (bctx->dev_ctx != nullptr) {
        for (auto & kv : bctx->weights) {
            release_weight_tensor_bos(bctx->dev_ctx, kv.second.get());
        }
    }
    bctx->weights.clear();
    bctx->stagings.clear();
    bctx->weight_load_failed.store(false, std::memory_order_release);
}

static const struct ggml_backend_buffer_i g_litenpu_buffer_i = {
    /* .free_buffer   = */ ggml_litenpu_buffer_free_buffer,
    /* .get_base      = */ ggml_litenpu_buffer_get_base,
    /* .init_tensor   = */ ggml_litenpu_buffer_init_tensor,
    /* .memset_tensor = */ ggml_litenpu_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_litenpu_buffer_set_tensor,
    /* .get_tensor    = */ ggml_litenpu_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ ggml_litenpu_buffer_cpy_tensor,
    /* .clear         = */ ggml_litenpu_buffer_clear,
    /* .reset         = */ ggml_litenpu_buffer_reset,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

/* `ggml_backend_buffer_type_i` Callbacks ------------------------------------------------------- */

static const char *ggml_litenpu_buft_get_name(ggml_backend_buffer_type_t buft) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    return (dev_ctx != nullptr) ? dev_ctx->name.c_str() : "LiteNPU";
}

static size_t ggml_litenpu_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    if (dev_ctx == nullptr) {
        return SIZE_MAX;
    }
    const uint64_t total_vram = (dev_ctx->hw_info.mem_total_bytes != 0ULL)
                                    ? dev_ctx->hw_info.mem_total_bytes
                                    : dev_ctx->hw_info.vram_bytes;
    uint64_t cap = dev_ctx->bo_caps.max_alloc_bytes;
    if (cap == 0ULL) {
        cap = total_vram;
    } else if (total_vram > 0ULL && cap > total_vram) {
        cap = total_vram;
    }
    return (cap > 0ULL) ? static_cast<size_t>(cap) : SIZE_MAX;
}

static ggml_backend_buffer_t ggml_litenpu_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft,
    size_t                     size)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    if (dev_ctx == nullptr) {
        return nullptr;
    }

    if (size > 0u) {
        const size_t max_sz = ggml_litenpu_buft_get_max_size(buft);
        if (max_sz > 0u && size > max_sz) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: buffer alloc rejected (%zu B > max %zu B)\n",
                         dev_ctx->name.c_str(), size, max_sz);
            return nullptr;
        }

        /* Query live VRAM so llama.cpp `--fit` / `-ngl` sees real OOM for oversized weight
         * buffers while still permitting host-RAM-backed compute buffers when VRAM is full. */
        if (dev_ctx->dev != nullptr) {
            litenpu_device_info_t dinfo{};
            if (litenpu_get_device_info(dev_ctx->dev, &dinfo) == LITENPU_OK) {
                const uint64_t total_vram = (dinfo.mem_total_bytes != 0ULL)
                                                ? dinfo.mem_total_bytes
                                                : ((dev_ctx->hw_info.mem_total_bytes != 0ULL)
                                                       ? dev_ctx->hw_info.mem_total_bytes
                                                       : dev_ctx->hw_info.vram_bytes);
                const uint64_t free_vram = dinfo.mem_free_bytes;
                const uint64_t compute_grace =
                    std::min<uint64_t>(total_vram / 8ULL, 128ULL * 1024ULL * 1024ULL);
                if (total_vram > 0ULL &&
                    static_cast<uint64_t>(size) > free_vram &&
                    static_cast<uint64_t>(size) > compute_grace) {
                    std::fprintf(stderr,
                                 "[ggml-litenpu] %s: buffer alloc rejected (%zu B > live free VRAM %llu/%llu B)\n",
                                 dev_ctx->name.c_str(), size,
                                 static_cast<unsigned long long>(free_vram),
                                 static_cast<unsigned long long>(total_vram));
                    return nullptr;
                }
            }
        }
    }

    auto *bctx = new (std::nothrow) ggml_litenpu_buffer_ctx();
    if (bctx == nullptr) {
        return nullptr;
    }
    bctx->dev_ctx = dev_ctx;
    bctx->size    = size;
    const uint64_t span = align_up_u64(std::max<uint64_t>(size, 4096ULL), 4096ULL);
    const uint64_t vaddr = dev_ctx->next_virt_addr.fetch_add(span, std::memory_order_relaxed);
    bctx->base_addr = reinterpret_cast<void *>(static_cast<uintptr_t>(vaddr));
    return ggml_backend_buffer_init(buft, g_litenpu_buffer_i, bctx, size);
}

static size_t ggml_litenpu_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    if (dev_ctx == nullptr) {
        return 64u;
    }
    return std::max<size_t>(64u, static_cast<size_t>(dev_ctx->bo_caps.min_align_bytes));
}

static bool ggml_litenpu_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i g_litenpu_buft_i = {
    /* .get_name         = */ ggml_litenpu_buft_get_name,
    /* .alloc_buffer     = */ ggml_litenpu_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_litenpu_buft_get_alignment,
    /* .get_max_size     = */ ggml_litenpu_buft_get_max_size,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_litenpu_buft_is_host,
};

void ggml_litenpu_init_buffer_type(ggml_litenpu_device_ctx *dev_ctx) {
    dev_ctx->buft.iface   = g_litenpu_buft_i;
    dev_ctx->buft.device  = &dev_ctx->ggml_dev;
    dev_ctx->buft.context = dev_ctx;
}

bool ggml_litenpu_buft_is_litenpu(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_litenpu_buft_get_name;
}

/* Cross-Module Buffer Lookup Helpers ----------------------------------------------------------- */

ggml_litenpu_weight_tensor *ggml_litenpu_buffer_find_weight(
    const struct ggml_tensor *tensor)
{
    if (tensor == nullptr) {
        return nullptr;
    }
    const struct ggml_tensor *base_t = tensor;
    while (base_t->view_src != nullptr) {
        base_t = base_t->view_src;
    }
    ggml_backend_buffer_t buf = (tensor->buffer != nullptr) ? tensor->buffer : base_t->buffer;
    if (buf == nullptr || !ggml_litenpu_buft_is_litenpu(buf->buft)) {
        return nullptr;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buf->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    auto it = bctx->weights.find(rel);
    return (it != bctx->weights.end()) ? it->second.get() : nullptr;
}

bool ggml_litenpu_buffer_has_weight_load_failed(
    const struct ggml_tensor *tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    const struct ggml_tensor *base_t = tensor;
    while (base_t->view_src != nullptr) {
        base_t = base_t->view_src;
    }
    ggml_backend_buffer_t buf = (tensor->buffer != nullptr) ? tensor->buffer : base_t->buffer;
    if (buf == nullptr || !ggml_litenpu_buft_is_litenpu(buf->buft)) {
        return false;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buf->context);
    return (bctx != nullptr) && bctx->weight_load_failed.load(std::memory_order_acquire);
}

void *ggml_litenpu_buffer_get_raw_host_ptr(
    const struct ggml_tensor *tensor,
    size_t                    span_bytes,
    bool                      create_if_missing)
{
    if (tensor == nullptr || span_bytes == 0u) {
        return nullptr;
    }
    const struct ggml_tensor *base_t = tensor;
    while (base_t->view_src != nullptr) {
        base_t = base_t->view_src;
    }
    ggml_backend_buffer_t buf = (tensor->buffer != nullptr) ? tensor->buffer : base_t->buffer;
    if (buf == nullptr || !ggml_litenpu_buft_is_litenpu(buf->buft)) {
        return nullptr;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buf->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (rel + span_bytes > bctx->size) {
        return nullptr;
    }
    if (bctx->raw_host_buf == nullptr) {
        if (!create_if_missing) {
            return nullptr;
        }
        if (!ensure_raw_host_buf_locked(bctx)) {
            return nullptr;
        }
    }
    return bctx->raw_host_buf + rel;
}

bool ggml_litenpu_buffer_read_raw_tensor(
    const struct ggml_tensor *tensor,
    void                     *dst_host,
    size_t                    nbytes)
{
    if (tensor == nullptr || dst_host == nullptr || nbytes == 0u) {
        return false;
    }
    const struct ggml_tensor *base_t = tensor;
    while (base_t->view_src != nullptr) {
        base_t = base_t->view_src;
    }
    ggml_backend_buffer_t buf = (tensor->buffer != nullptr) ? tensor->buffer : base_t->buffer;
    if (buf == nullptr || !ggml_litenpu_buft_is_litenpu(buf->buft)) {
        return false;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buf->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (rel + nbytes > bctx->size) {
        return false;
    }
    if (bctx->raw_host_buf == nullptr) {
        std::memset(dst_host, 0, nbytes);
        return true;
    }
    std::memcpy(dst_host, bctx->raw_host_buf + rel, nbytes);
    return true;
}

bool ggml_litenpu_buffer_write_raw_tensor(
    struct ggml_tensor *tensor,
    const void         *src_host,
    size_t              nbytes)
{
    if (tensor == nullptr || src_host == nullptr || nbytes == 0u) {
        return false;
    }
    const struct ggml_tensor *base_t = tensor;
    while (base_t->view_src != nullptr) {
        base_t = base_t->view_src;
    }
    ggml_backend_buffer_t buf = (tensor->buffer != nullptr) ? tensor->buffer : base_t->buffer;
    if (buf == nullptr || !ggml_litenpu_buft_is_litenpu(buf->buft)) {
        return false;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buf->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (rel + nbytes > bctx->size) {
        return false;
    }
    if (!ensure_raw_host_buf_locked(bctx)) {
        return false;
    }
    std::memcpy(bctx->raw_host_buf + rel, src_host, nbytes);
    return true;
}
