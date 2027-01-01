/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Per-device `LiteNPU<i>` ggml buffer type & buffer implementation (WP4C):
 *   - Dynamic VRAM sizing via `litenpu_bo_alloc_caps()` + `litenpu_get_hw_info()`.
 *   - `DEVICE_ONLY` VRAM BO backing for raw/compute buffers with chunked
 *     `<= 256 MiB` `litenpu_bo_write()` / `litenpu_bo_read()` I/O (safe under
 *     Linux kernel `NPU_USER_PIN_MAX_PAGES = 1 GiB` on 8 GiB - 64 GiB+ boards).
 *   - `set_tensor()` repacking of GGUF quantized weights (`Q4_0`, `Q4_1`,
 *     `Q4_K`, `Q6_K`, `Q8_0`) via WP4B `litenpu_w4_repack` with N-sharding
 *     across per-device `num_cores` and zero-duplication donor registration.
 *   - `get_tensor()` / `cpy_tensor()` / `clear()` / `memset_tensor()`.
 */

#include "ggml_litenpu_internal.h"

#include <algorithm>
#include <cstdio>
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

    /* Lazily allocated `DEVICE_ONLY` VRAM BO for non-weight / compute / raw tensors. */
    litenpu_bo_t            *raw_bo = nullptr;
    uint64_t                 raw_bo_size = 0ULL;

    std::mutex               mutex;
    /* Keyed by byte offset relative to `base_addr` inside this buffer. */
    std::unordered_map<size_t, std::unique_ptr<ggml_litenpu_weight_tensor>> weights;
    std::unordered_map<size_t, ggml_litenpu_weight_staging>                 stagings;
};

static bool ensure_raw_bo_locked(ggml_litenpu_buffer_ctx *bctx) {
    if (bctx->raw_bo != nullptr) {
        return true;
    }
    if (bctx->size == 0u || bctx->dev_ctx == nullptr || bctx->dev_ctx->dev == nullptr) {
        return false;
    }
    const uint64_t align = std::max<uint64_t>(64ULL, bctx->dev_ctx->bo_caps.min_align_bytes);
    const uint64_t alloc_sz = align_up_u64(static_cast<uint64_t>(bctx->size), align);
    uint32_t flags = 0u;
    if ((bctx->dev_ctx->bo_caps.supported_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u) {
        flags = LITENPU_BO_FLAG_DEVICE_ONLY;
    }
    litenpu_bo_t *bo = nullptr;
    int rc = litenpu_bo_alloc_ex(
        bctx->dev_ctx->dev, LITENPU_BO_RAW, alloc_sz, align, flags, &bo);
    if (rc != LITENPU_OK && flags != 0u) {
        rc = litenpu_bo_alloc_ex(
            bctx->dev_ctx->dev, LITENPU_BO_RAW, alloc_sz, align, 0u, &bo);
    }
    if (rc != LITENPU_OK || bo == nullptr) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: failed to allocate raw BO (%llu B): %s\n",
                     bctx->dev_ctx->name.c_str(),
                     static_cast<unsigned long long>(alloc_sz),
                     litenpu_strerror(rc));
        return false;
    }
    bctx->raw_bo = bo;
    bctx->raw_bo_size = alloc_sz;
    return true;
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
        sh->packed_weights_host.resize(shard_infos[s].packed_bytes, 0u);
        dst_ptrs[s]  = sh->packed_weights_host.data();
        dst_sizes[s] = sh->packed_weights_host.size();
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
        for (auto & old_sh : prev_it->second->shards) {
            dev_ctx->plan_cache->release_shard(old_sh.get());
        }
        bctx->weights.erase(prev_it);
    }

    /* Register M=1 donor model per shard (uploads 1x packed weights into VRAM). */
    for (uint32_t s = 0u; s < num_shards; ++s) {
        rc = dev_ctx->plan_cache->register_shard_donor(wt->shards[s].get());
        if (rc != LITENPU_OK) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: failed to load M=1 donor for %s shard %u/%u (K=%u, N=%u): %s\n",
                         dev_ctx->name.c_str(), tensor->name, s, num_shards,
                         k, wt->shards[s]->info.n_count, litenpu_strerror(rc));
            for (uint32_t j = 0u; j <= s; ++j) {
                dev_ctx->plan_cache->release_shard(wt->shards[j].get());
            }
            return false;
        }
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
    if (bctx->dev_ctx != nullptr && bctx->dev_ctx->plan_cache != nullptr) {
        for (auto & kv : bctx->weights) {
            if (kv.second != nullptr) {
                for (auto & sh : kv.second->shards) {
                    bctx->dev_ctx->plan_cache->release_shard(sh.get());
                }
            }
        }
    }
    bctx->weights.clear();
    bctx->stagings.clear();
    if (bctx->raw_bo != nullptr && bctx->dev_ctx != nullptr && bctx->dev_ctx->dev != nullptr) {
        (void)litenpu_bo_free(bctx->dev_ctx->dev, bctx->raw_bo);
        bctx->raw_bo = nullptr;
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
    if (!ensure_raw_bo_locked(bctx)) {
        return;
    }
    constexpr size_t kFillBufBytes = 4u * 1024u * 1024u;
    std::vector<uint8_t> fill_buf(std::min(size, kFillBufBytes), value);
    size_t done = 0u;
    while (done < size) {
        const size_t chunk = std::min(size - done, fill_buf.size());
        const int rc = ggml_litenpu_bo_write_chunked(
            bctx->dev_ctx->dev, bctx->raw_bo,
            static_cast<uint64_t>(rel + offset + done), fill_buf.data(), chunk);
        if (rc != LITENPU_OK) {
            break;
        }
        done += chunk;
    }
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
            (void)repack_and_register_weight_locked(bctx, rel, tensor, qtype, data);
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
                (void)repack_and_register_weight_locked(
                    bctx, rel, tensor, qtype, st.raw_gguf.data());
                bctx->stagings.erase(rel);
            }
            return;
        }
    }

    if (rel + offset + size > bctx->size) {
        return;
    }
    if (!ensure_raw_bo_locked(bctx)) {
        return;
    }
    const int rc = ggml_litenpu_bo_write_chunked(
        bctx->dev_ctx->dev, bctx->raw_bo,
        static_cast<uint64_t>(rel + offset), data, static_cast<uint64_t>(size));
    if (rc != LITENPU_OK) {
        std::fprintf(stderr, "[ggml-litenpu] %s: bo_write_chunked failed (%zu B): %s\n",
                     bctx->dev_ctx->name.c_str(), size, litenpu_strerror(rc));
    }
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
    if (bctx->raw_bo == nullptr) {
        std::memset(data, 0, size);
        return;
    }
    if (rel + offset + size > bctx->raw_bo_size) {
        return;
    }
    const int rc = ggml_litenpu_bo_read_chunked(
        bctx->dev_ctx->dev, bctx->raw_bo,
        static_cast<uint64_t>(rel + offset), data, static_cast<uint64_t>(size));
    if (rc != LITENPU_OK) {
        std::fprintf(stderr, "[ggml-litenpu] %s: bo_read_chunked failed (%zu B): %s\n",
                     bctx->dev_ctx->name.c_str(), size, litenpu_strerror(rc));
    }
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
        std::vector<uint8_t> tmp(nbytes);
        if (!ggml_litenpu_buffer_read_raw_tensor(src, tmp.data(), nbytes)) {
            return false;
        }
        ggml_litenpu_buffer_set_tensor(buffer, dst, tmp.data(), 0u, nbytes);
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
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && bctx->raw_bo == nullptr) {
        return;
    }
    if (value == 0u && bctx->raw_bo == nullptr) {
        return;
    }
    if (!ensure_raw_bo_locked(bctx)) {
        return;
    }
    constexpr size_t kFillBufBytes = 4u * 1024u * 1024u;
    std::vector<uint8_t> fill_buf(std::min(bctx->size, kFillBufBytes), value);
    size_t done = 0u;
    while (done < bctx->size) {
        const size_t chunk = std::min(bctx->size - done, fill_buf.size());
        const int rc = ggml_litenpu_bo_write_chunked(
            bctx->dev_ctx->dev, bctx->raw_bo,
            static_cast<uint64_t>(done), fill_buf.data(), chunk);
        if (rc != LITENPU_OK) {
            break;
        }
        done += chunk;
    }
}

static void ggml_litenpu_buffer_reset(ggml_backend_buffer_t buffer) {
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(buffer->context);
    if (bctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (bctx->dev_ctx != nullptr && bctx->dev_ctx->plan_cache != nullptr) {
        for (auto & kv : bctx->weights) {
            if (kv.second != nullptr) {
                for (auto & sh : kv.second->shards) {
                    bctx->dev_ctx->plan_cache->release_shard(sh.get());
                }
            }
        }
    }
    bctx->weights.clear();
    bctx->stagings.clear();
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

static ggml_backend_buffer_t ggml_litenpu_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft,
    size_t                     size)
{
    auto *dev_ctx = static_cast<ggml_litenpu_device_ctx *>(buft->context);
    if (dev_ctx == nullptr) {
        return nullptr;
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
    const struct ggml_tensor *base_t = (tensor->view_src != nullptr) ? tensor->view_src : tensor;
    if (base_t->buffer == nullptr || !ggml_litenpu_buft_is_litenpu(base_t->buffer->buft)) {
        return nullptr;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(base_t->buffer->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    auto it = bctx->weights.find(rel);
    return (it != bctx->weights.end()) ? it->second.get() : nullptr;
}

bool ggml_litenpu_buffer_read_raw_tensor(
    const struct ggml_tensor *tensor,
    void                     *dst_host,
    size_t                    nbytes)
{
    if (tensor == nullptr || dst_host == nullptr || nbytes == 0u) {
        return false;
    }
    const struct ggml_tensor *base_t = (tensor->view_src != nullptr) ? tensor->view_src : tensor;
    if (base_t->buffer == nullptr || !ggml_litenpu_buft_is_litenpu(base_t->buffer->buft)) {
        return false;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(base_t->buffer->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (bctx->raw_bo == nullptr) {
        std::memset(dst_host, 0, nbytes);
        return true;
    }
    if (rel + nbytes > bctx->raw_bo_size) {
        return false;
    }
    return ggml_litenpu_bo_read_chunked(
               bctx->dev_ctx->dev, bctx->raw_bo,
               static_cast<uint64_t>(rel), dst_host, static_cast<uint64_t>(nbytes)) == LITENPU_OK;
}

bool ggml_litenpu_buffer_write_raw_tensor(
    struct ggml_tensor *tensor,
    const void         *src_host,
    size_t              nbytes)
{
    if (tensor == nullptr || src_host == nullptr || nbytes == 0u) {
        return false;
    }
    const struct ggml_tensor *base_t = (tensor->view_src != nullptr) ? tensor->view_src : tensor;
    if (base_t->buffer == nullptr || !ggml_litenpu_buft_is_litenpu(base_t->buffer->buft)) {
        return false;
    }
    auto *bctx = static_cast<ggml_litenpu_buffer_ctx *>(base_t->buffer->context);
    size_t rel = 0u;
    if (!get_tensor_rel_offset(bctx, tensor, &rel)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(bctx->mutex);
    if (rel + nbytes > bctx->size) {
        return false;
    }
    if (!ensure_raw_bo_locked(bctx)) {
        return false;
    }
    return ggml_litenpu_bo_write_chunked(
               bctx->dev_ctx->dev, bctx->raw_bo,
               static_cast<uint64_t>(rel), src_host, static_cast<uint64_t>(nbytes)) == LITENPU_OK;
}
