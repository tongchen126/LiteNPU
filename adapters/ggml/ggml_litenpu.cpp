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

/* Per-Device Context Destructor ---------------------------------------------------------------- */

ggml_litenpu_device_ctx::~ggml_litenpu_device_ctx() {
    ggml_litenpu_destroy_moe(this);
    plan_cache.reset();
    if (dev != nullptr) {
        litenpu_close(dev);
        dev = nullptr;
    }
}

/* Backend Stream Execution (`GGML_OP_MUL_MAT`) ------------------------------------------------- */

namespace {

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

static bool compute_mul_mat(
    ggml_litenpu_backend_ctx *bctx,
    struct ggml_tensor       *dst)
{
    if (bctx == nullptr || bctx->dev_ctx == nullptr || dst == nullptr) {
        return false;
    }
    ggml_litenpu_device_ctx *dev_ctx = bctx->dev_ctx;
    const struct ggml_tensor *src0 = dst->src[0];
    const struct ggml_tensor *src1 = dst->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }

    ggml_litenpu_weight_tensor *wt = ggml_litenpu_buffer_find_weight(src0);
    if (wt == nullptr || wt->num_shards == 0u || wt->shards.size() != wt->num_shards) {
        std::fprintf(stderr,
                     "[ggml-litenpu] %s: missing repacked weight metadata for '%s'\n",
                     dev_ctx->name.c_str(), src0->name);
        return false;
    }

    const uint32_t k = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t n = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t m = static_cast<uint32_t>(src1->ne[1]);
    if (k != wt->k || n != wt->n ||
        static_cast<uint32_t>(src1->ne[0]) != k ||
        static_cast<uint32_t>(dst->ne[0]) != n ||
        static_cast<uint32_t>(dst->ne[1]) != m) {
        return false;
    }

    /* Resolve activation `X` (src1) pointer: direct if host, chunked BO read if device raw BO. */
    const float *x_f32 = nullptr;
    const size_t x_elems = static_cast<size_t>(m) * static_cast<size_t>(k);
    if (src1->buffer == nullptr || ggml_backend_buffer_is_host(src1->buffer)) {
        x_f32 = static_cast<const float *>(src1->data);
    } else if (ggml_litenpu_buft_is_litenpu(src1->buffer->buft)) {
        bctx->x_f32_scratch.resize(x_elems);
        if (!ggml_litenpu_buffer_read_raw_tensor(
                src1, bctx->x_f32_scratch.data(), x_elems * sizeof(float))) {
            return false;
        }
        x_f32 = bctx->x_f32_scratch.data();
    } else {
        return false;
    }
    if (x_f32 == nullptr) {
        return false;
    }

    /* Resolve output `Y` (dst) pointer: direct if host, scratch + chunked BO write if device raw BO. */
    float *y_f32 = nullptr;
    bool dst_is_device_raw = false;
    const size_t y_elems = static_cast<size_t>(m) * static_cast<size_t>(n);
    if (dst->buffer == nullptr || ggml_backend_buffer_is_host(dst->buffer)) {
        y_f32 = static_cast<float *>(dst->data);
    } else if (ggml_litenpu_buft_is_litenpu(dst->buffer->buft)) {
        bctx->y_f32_scratch.resize(y_elems);
        y_f32 = bctx->y_f32_scratch.data();
        dst_is_device_raw = true;
    } else {
        return false;
    }
    if (y_f32 == nullptr) {
        return false;
    }

    const uint32_t x_row_stride_elems =
        (src1->buffer == nullptr || ggml_backend_buffer_is_host(src1->buffer))
            ? static_cast<uint32_t>(src1->nb[1] / sizeof(float))
            : k;
    const uint32_t y_row_stride_elems =
        (!dst_is_device_raw)
            ? static_cast<uint32_t>(dst->nb[1] / sizeof(float))
            : n;

    const bool has_sub = (wt->needs_subblock_bias &&
                          !wt->subblock_bias.empty() &&
                          wt->num_groups > 0u &&
                          wt->group_size > 0u);
    const uint32_t num_shards = wt->num_shards;

    std::lock_guard<std::mutex> dev_lock(dev_ctx->exec_mutex);

    uint32_t m_pos = 0u;
    while (m_pos < m) {
        uint32_t tier_m = 1u;
        uint32_t chunk_m = 1u;
        const uint32_t tier_idx =
            ggml_litenpu_plan_cache::select_m_tier(m - m_pos, &tier_m, &chunk_m);

        /* Dynamic FP32 -> INT8 quantization of `chunk_m` rows + zero-pad tail rows to `tier_m`. */
        bctx->x_i8_scratch.resize(static_cast<size_t>(tier_m) * k);
        bctx->alpha_x_scratch.resize(chunk_m);
        if (has_sub) {
            bctx->x_subblock_sum_scratch.resize(static_cast<size_t>(chunk_m) * wt->num_groups);
        }

        litenpu_ggml_quant_f32_to_i8_mat(
            x_f32 + static_cast<size_t>(m_pos) * x_row_stride_elems,
            chunk_m,
            k,
            x_row_stride_elems,
            k,
            bctx->x_i8_scratch.data(),
            bctx->alpha_x_scratch.data(),
            nullptr,
            has_sub ? wt->group_size : 0u,
            has_sub ? bctx->x_subblock_sum_scratch.data() : nullptr);

        if (tier_m > chunk_m) {
            std::memset(
                bctx->x_i8_scratch.data() + static_cast<size_t>(chunk_m) * k,
                0,
                static_cast<size_t>(tier_m - chunk_m) * k);
        }

        /* Acquire per-shard M-tier execution contexts (borrowing 1x VRAM weight BO). */
        litenpu_context_t     *ctxs[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_io_info_t      in_infos[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_io_info_t      out_infos[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_tensor_view_t  in_views[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_tensor_view_t  out_views[GGML_LITENPU_MAX_SHARDS]{};
        litenpu_parallel_item_t pitems[GGML_LITENPU_MAX_SHARDS]{};

        for (uint32_t s = 0u; s < num_shards; ++s) {
            ggml_litenpu_weight_shard *sh = wt->shards[s].get();
            const int rc = dev_ctx->plan_cache->acquire_tier_context(
                sh, tier_idx, &ctxs[s], &in_infos[s], &out_infos[s]);
            if (rc != LITENPU_OK || ctxs[s] == nullptr) {
                std::fprintf(stderr,
                             "[ggml-litenpu] %s: acquire_tier_context(M=%u, shard=%u) failed: %s\n",
                             dev_ctx->name.c_str(), tier_m, s, litenpu_strerror(rc));
                return false;
            }

            const size_t shard_out_elems = static_cast<size_t>(tier_m) * sh->info.n_count;
            fill_tensor_view_from_io(&in_views[s], bctx->x_i8_scratch.data(), in_infos[s]);

            if (wt->out_dtype == LITENPU_DTYPE_INT32) {
                bctx->y_i32_shards[s].resize(shard_out_elems);
                fill_tensor_view_from_io(&out_views[s], bctx->y_i32_shards[s].data(), out_infos[s]);
            } else {
                bctx->y_i8_shards[s].resize(shard_out_elems);
                bctx->y_i32_shards[s].resize(shard_out_elems);
                fill_tensor_view_from_io(&out_views[s], bctx->y_i8_shards[s].data(), out_infos[s]);
            }

            pitems[s].ctx     = ctxs[s];
            pitems[s].inputs  = &in_views[s];
            pitems[s].num_in  = 1u;
            pitems[s].outputs = &out_views[s];
            pitems[s].num_out = 1u;
        }

        /* Execute: single-core direct run or multi-core concurrent parallel group. */
        int run_rc = LITENPU_OK;
        if (num_shards == 1u) {
            run_rc = litenpu_context_run(
                ctxs[0], &in_views[0], 1u, &out_views[0], 1u, nullptr);
        } else {
            run_rc = litenpu_run_parallel_group(
                pitems, num_shards, LITENPU_BATCH_FLAG_GROUP_WAIT, nullptr);
        }
        if (run_rc != LITENPU_OK) {
            std::fprintf(stderr,
                         "[ggml-litenpu] %s: GEMM execution failed (M=%u, K=%u, N=%u, shards=%u): %s\n",
                         dev_ctx->name.c_str(), tier_m, k, n, num_shards, litenpu_strerror(run_rc));
            return false;
        }

        /* Dequantize each shard's INT32 (or widened INT8) output into row-major FP32 `dst`. */
        for (uint32_t s = 0u; s < num_shards; ++s) {
            const ggml_litenpu_weight_shard *sh = wt->shards[s].get();
            const uint32_t n_start = sh->info.n_start;
            const uint32_t n_count = sh->info.n_count;

            if (wt->out_dtype != LITENPU_DTYPE_INT32) {
                const size_t cnt = static_cast<size_t>(chunk_m) * n_count;
                const uint8_t rsh = sh->int8_fallback_rshift;
                for (size_t idx = 0u; idx < cnt; ++idx) {
                    bctx->y_i32_shards[s][idx] =
                        ggml_litenpu_widen_i8_lshift_i32(bctx->y_i8_shards[s][idx], rsh);
                }
            }

            litenpu_ggml_dequant_i32_to_f32_mat(
                bctx->y_i32_shards[s].data(),
                chunk_m,
                n_count,
                n_count,
                bctx->alpha_x_scratch.data(),
                wt->super_scale.data() + n_start,
                has_sub ? (wt->subblock_bias.data() + static_cast<size_t>(n_start) * wt->num_groups) : nullptr,
                has_sub ? bctx->x_subblock_sum_scratch.data() : nullptr,
                has_sub ? wt->num_groups : 0u,
                nullptr,
                nullptr,
                false,
                y_f32 + static_cast<size_t>(m_pos) * y_row_stride_elems + n_start,
                y_row_stride_elems);
        }

        m_pos += chunk_m;
    }

    if (dst_is_device_raw) {
        if (!ggml_litenpu_buffer_write_raw_tensor(
                dst, y_f32, y_elems * sizeof(float))) {
            return false;
        }
    }
    return true;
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

            case GGML_OP_MUL_MAT:
                if (!compute_mul_mat(bctx, node)) {
                    return GGML_STATUS_FAILED;
                }
                break;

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
        litenpu_device_info_t dinfo{};
        if (litenpu_get_device_info(dev_ctx->dev, &dinfo) == LITENPU_OK) {
            total_b = dinfo.mem_total_bytes;
            free_b  = dinfo.mem_free_bytes;
        }
        if (total_b == 0ULL) {
            total_b = (dev_ctx->hw_info.mem_total_bytes != 0ULL)
                          ? dev_ctx->hw_info.mem_total_bytes
                          : dev_ctx->hw_info.vram_bytes;
        }
        if (free_b == 0ULL && total_b > 0ULL) {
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
    return dev_ctx != nullptr && (buft == &dev_ctx->buft || buft == &dev_ctx->moe_buft);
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
            ctx->offload_lm_head    = offload_lm_head;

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
