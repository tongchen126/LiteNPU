"""Stage 6 WP6B verification tests for ``LiteNPU<i>_MoE`` + ``GGML_OP_MUL_MAT_ID``.

Covers:
  1. Building ``libggml-litenpu.so`` against ``driver_mock`` and ``driver_prod``
     (zero warnings under ``-Wall -Wextra -Werror``) plus ``readelf -d`` DSO
     hygiene and exported symbol checks.
  2. Source hygiene: zero hardcoded absolute paths and zero forbidden includes
     across ``adapters/ggml/`` and ``bench/bench_llamacpp_moe.py``.
  3. Multi-device ``LiteNPU0_MoE`` & ``LiteNPU1_MoE`` registration
     (``LITENPU_HW_URI=mock://2,mock://2``), upstream ``llama.cpp -ot`` buffer
     type discovery, ``ggml_backend_dev_get_extra_bufts`` exposure, cross-device
     isolation, ``--cpu-moe`` non-interference, and concurrent multi-NPU
     ``GGML_OP_MUL_MAT_ID`` execution.
  4. ``GGML_OP_MUL_MAT_ID`` numerical accuracy across ``Q4_0``, ``Q4_1``,
     ``Q4_K``, ``Q6_K``, and ``Q8_0`` for both ``M=1`` Decode (``b->ne[1]==1``
     AND ``b->ne[1]==top_k``, non-sorted Router order, masked ``-1`` IDs) and
     ``M=16`` Prefill on ``mock://2`` and ``mock://1``, plus ``ggml_backend_sched``
     hybrid CPU+NPU execution (``cos > 0.9995`` vs ``ggml-cpu``).
  5. Capacity & mode ablation on ``mock://2``:
     - ``0%`` hit (zero VRAM budget, pure CPU)
     - ``~50%`` partial hit (``additive``)
     - ``100%`` hit (``npu_first``)
     verifying ``decode_pcie_weight_bytes == 0``, strict Router ``k_idx`` order
     preservation, tight cross-mode output consistency, and Overflow Prefill
     2-slot Ping-Pong streaming fallback (``ping_pong_loads > 0``).
  6. Live RK-XCKU5P ``npu://`` verification on ``Q4_K`` and ``Q8_0``
     (``E=16, top_k=4, K=1024, N=512``), ``M=1`` Decode + ``M=16`` Prefill +
     Ping-Pong overflow, asserting ``cos > 0.9995``, ``decode_pcie_weight_bytes == 0``,
     dynamic VRAM peak ``< 92%`` of queried ``vram_bytes``, and ``failed_jobs == 0``.
"""

from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path

from litenpu.common import get_build_dir


REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = get_build_dir()
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR") or str(BUILD_DIR / "llama.cpp"))
LLAMA_BIN_DIR = LLAMA_CPP_DIR / "build" / "bin"
DRIVER_MOCK_DIR = BUILD_DIR / "driver_mock"
DRIVER_PROD_DIR = BUILD_DIR / "driver_prod"
PLUGIN_MOCK_DIR = BUILD_DIR / "ggml_litenpu_mock"
PLUGIN_PROD_DIR = BUILD_DIR / "ggml_litenpu_prod"
HARNESS_DIR = BUILD_DIR / "test_tmp" / "ggml_litenpu_stage2_moe"


HARNESS_CPP = r'''
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct moe_telemetry_t {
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

using get_moe_tel_fn_t = bool (*)(ggml_backend_dev_t, void *, size_t);
using moe_flush_bg_fn_t = bool (*)(ggml_backend_dev_t);

static void die(const std::string & msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
}

static void check(bool cond, const std::string & msg) {
    if (!cond) {
        die(msg);
    }
}

static std::vector<float> make_f32(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint64_t s = static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t v = static_cast<int32_t>((s >> 33) & 0x7fffffffU);
        const float u = (static_cast<float>(v) / 1073741824.0f) - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

static std::vector<uint8_t> quantize_experts(
        enum ggml_type qtype,
        const std::vector<float> & w_f32,
        int64_t K,
        int64_t N,
        int64_t E) {
    const int64_t total_rows = N * E;
    const size_t row_bytes = ggml_row_size(qtype, K);
    std::vector<uint8_t> qbuf(row_bytes * static_cast<size_t>(total_rows), 0u);
    const size_t written = ggml_quantize_chunk(
        qtype, w_f32.data(), qbuf.data(), 0, total_rows, K, nullptr);
    check(written == qbuf.size(), "ggml_quantize_chunk size mismatch");
    return qbuf;
}

struct Metrics {
    double cosine = 0.0;
    double rel_rmse = 0.0;
    double max_abs = 0.0;
};

static Metrics compare_f32(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size() && !a.empty(), "compare_f32 size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        check(std::isfinite(va) && std::isfinite(vb), "non-finite output");
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::fabs(va - vb);
        err2 += d * d;
        if (d > max_abs) {
            max_abs = d;
        }
    }
    Metrics m;
    const double denom = std::sqrt(na) * std::sqrt(nb);
    m.cosine = (denom > 1e-12) ? (dot / denom) : 1.0;
    m.rel_rmse = (nb > 1e-12) ? std::sqrt(err2 / nb) : std::sqrt(err2);
    m.max_abs = max_abs;
    return m;
}

static ggml_backend_buffer_type_t find_buft_like_llama_ot(const std::string & name) {
    std::map<std::string, ggml_backend_buffer_type_t> buft_list;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        auto * buft = ggml_backend_dev_buffer_type(dev);
        if (buft) {
            buft_list[ggml_backend_buft_name(buft)] = buft;
        }
    }
    auto it = buft_list.find(name);
    return (it != buft_list.end()) ? it->second : nullptr;
}

static std::vector<float> run_cpu_mmid(
        ggml_backend_t cpu_backend,
        enum ggml_type qtype,
        int64_t K, int64_t N, int64_t E,
        int64_t top_k, int64_t b_ne1, int64_t n_tokens,
        const std::vector<uint8_t> & w_q,
        const std::vector<float> & x_f32,
        const std::vector<int32_t> & ids_i32) {
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true
    };
    struct ggml_context * ctx = ggml_init(params);
    check(ctx != nullptr, "cpu ggml_init failed");

    struct ggml_tensor * as  = ggml_new_tensor_3d(ctx, qtype, K, N, E);
    struct ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, b_ne1, n_tokens);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    struct ggml_tensor * dst = ggml_mul_mat_id(ctx, as, b, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
    check(buf != nullptr, "cpu alloc failed");
    ggml_backend_tensor_set(as, w_q.data(), 0, w_q.size());
    ggml_backend_tensor_set(b, x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(ids, ids_i32.data(), 0, ids_i32.size() * sizeof(int32_t));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    check(ggml_backend_graph_compute(cpu_backend, gf) == GGML_STATUS_SUCCESS, "cpu mmid failed");

    std::vector<float> out(static_cast<size_t>(N * top_k * n_tokens), 0.0f);
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

struct PersistentMoeWeight {
    struct ggml_context * w_ctx = nullptr;
    struct ggml_tensor  * as    = nullptr;
    ggml_backend_buffer_t w_buf = nullptr;

    PersistentMoeWeight(
            ggml_backend_buffer_type_t moe_buft,
            enum ggml_type qtype,
            int64_t K, int64_t N, int64_t E,
            const char * name,
            const std::vector<uint8_t> & w_q) {
        struct ggml_init_params p = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        w_ctx = ggml_init(p);
        check(w_ctx != nullptr, "w_ctx init failed");
        as = ggml_new_tensor_3d(w_ctx, qtype, K, N, E);
        ggml_set_name(as, name);
        w_buf = ggml_backend_alloc_ctx_tensors_from_buft(w_ctx, moe_buft);
        check(w_buf != nullptr, "moe weight alloc failed");
        check(ggml_backend_buffer_is_host(w_buf), "moe weight buffer must be host-backed");
        ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(as, w_q.data(), 0, w_q.size());
    }

    ~PersistentMoeWeight() {
        if (w_buf != nullptr) ggml_backend_buffer_free(w_buf);
        if (w_ctx != nullptr) ggml_free(w_ctx);
    }
};

static std::vector<float> run_npu_mmid(
        ggml_backend_dev_t npu_dev,
        ggml_backend_t npu_backend,
        ggml_backend_t cpu_backend,
        struct ggml_tensor * as,
        int64_t top_k, int64_t b_ne1, int64_t n_tokens,
        const std::vector<float> & x_f32,
        const std::vector<int32_t> & ids_i32,
        bool place_io_on_npu) {
    const int64_t K = as->ne[0];
    const int64_t N = as->ne[1];
    struct ggml_init_params p = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true
    };
    struct ggml_context * io_ctx = ggml_init(p);
    check(io_ctx != nullptr, "io_ctx init failed");
    struct ggml_tensor * b   = ggml_new_tensor_3d(io_ctx, GGML_TYPE_F32, K, b_ne1, n_tokens);
    struct ggml_tensor * ids = ggml_new_tensor_2d(io_ctx, GGML_TYPE_I32, top_k, n_tokens);
    struct ggml_tensor * dst = ggml_mul_mat_id(io_ctx, as, b, ids);

    check(ggml_backend_dev_supports_op(npu_dev, dst), "npu_dev must support MUL_MAT_ID");

    ggml_backend_buffer_t io_buf = place_io_on_npu
        ? ggml_backend_alloc_ctx_tensors_from_buft(io_ctx, ggml_backend_dev_buffer_type(npu_dev))
        : ggml_backend_alloc_ctx_tensors(io_ctx, cpu_backend);
    check(io_buf != nullptr, "io_buf alloc failed");
    ggml_backend_tensor_set(b, x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(ids, ids_i32.data(), 0, ids_i32.size() * sizeof(int32_t));

    struct ggml_cgraph * gf = ggml_new_graph(io_ctx);
    ggml_build_forward_expand(gf, dst);
    check(ggml_backend_graph_compute(npu_backend, gf) == GGML_STATUS_SUCCESS, "npu mmid failed");

    std::vector<float> out(static_cast<size_t>(N * top_k * n_tokens), 0.0f);
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(io_buf);
    ggml_free(io_ctx);
    return out;
}

static void mode_multi_device_moe(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    check(ggml_backend_reg_dev_count(npu_reg) == 2u, "expected 2 LiteNPU GPU devices");
    ggml_backend_dev_t dev0 = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_dev_t dev1 = ggml_backend_reg_dev_get(npu_reg, 1);

    /* 1. Verify upstream llama.cpp -ot discovery path finds LiteNPU0_MoE and LiteNPU1_MoE. */
    ggml_backend_buffer_type_t moe0 = find_buft_like_llama_ot("LiteNPU0_MoE");
    ggml_backend_buffer_type_t moe1 = find_buft_like_llama_ot("LiteNPU1_MoE");
    check(moe0 != nullptr, "LiteNPU0_MoE not discovered via -ot scan");
    check(moe1 != nullptr, "LiteNPU1_MoE not discovered via -ot scan");
    check(moe0 != moe1, "LiteNPU0_MoE and LiteNPU1_MoE must be distinct");
    check(ggml_backend_buft_is_host(moe0), "LiteNPU0_MoE must be host-backed");
    check(ggml_backend_buft_is_host(moe1), "LiteNPU1_MoE must be host-backed");
    check(ggml_backend_buft_get_device(moe0) == dev0, "LiteNPU0_MoE device must be LiteNPU0");
    check(ggml_backend_buft_get_device(moe1) == dev1, "LiteNPU1_MoE device must be LiteNPU1");

    /* 2. Verify ggml_backend_dev_get_extra_bufts proc address also exposes LiteNPU<i>_MoE. */
    auto get_extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(npu_reg, "ggml_backend_dev_get_extra_bufts"));
    check(get_extra != nullptr, "get_extra_bufts proc missing");
    ggml_backend_buffer_type_t * ex0 = get_extra(dev0);
    ggml_backend_buffer_type_t * ex1 = get_extra(dev1);
    check(ex0 != nullptr && ex0[0] == moe0 && ex0[1] == nullptr, "dev0 extra buft mismatch");
    check(ex1 != nullptr && ex1[0] == moe1 && ex1[1] == nullptr, "dev1 extra buft mismatch");

    /* 3. Cross-device & --cpu-moe isolation checks. */
    check(ggml_backend_dev_supports_buft(dev0, moe0), "dev0 must support LiteNPU0_MoE");
    check(!ggml_backend_dev_supports_buft(dev0, moe1), "dev0 must NOT support LiteNPU1_MoE");
    check(ggml_backend_dev_supports_buft(dev1, moe1), "dev1 must support LiteNPU1_MoE");
    check(!ggml_backend_dev_supports_buft(dev1, moe0), "dev1 must NOT support LiteNPU0_MoE");

    ggml_backend_dev_t moe0_dev = ggml_backend_dev_by_name("LiteNPU0_MoE");
    check(moe0_dev != nullptr && ggml_backend_dev_type(moe0_dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL,
          "LiteNPU0_MoE carrier dev must be ACCEL");

    {
        struct ggml_init_params p = { ggml_tensor_overhead() * 16 + 1024, nullptr, true };
        struct ggml_context * c = ggml_init(p);
        struct ggml_tensor * as  = ggml_new_tensor_3d(c, GGML_TYPE_Q4_K, 256, 128, 8);
        struct ggml_tensor * b   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, 1);
        struct ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 1);
        struct ggml_tensor * op  = ggml_mul_mat_id(c, as, b, ids);

        /* Reject VRAM buft for 3D MoE experts so experts never flood VRAM. */
        ggml_backend_buffer_t d_vram = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev0), 0);
        as->buffer = d_vram;
        check(!ggml_backend_dev_supports_op(dev0, op), "dev0 must reject MUL_MAT_ID on VRAM buft");
        ggml_backend_buffer_free(d_vram);

        /* Reject CPU buft so --cpu-moe stays 100% on ggml-cpu. */
        ggml_backend_buffer_t d_cpu = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 0);
        as->buffer = d_cpu;
        check(!ggml_backend_dev_supports_op(dev0, op), "dev0 must reject MUL_MAT_ID on CPU buft");
        ggml_backend_buffer_free(d_cpu);

        /* Reject foreign card's LiteNPU1_MoE on dev0. */
        ggml_backend_buffer_t d_moe1 = ggml_backend_buft_alloc_buffer(moe1, 0);
        as->buffer = d_moe1;
        check(!ggml_backend_dev_supports_op(dev0, op), "dev0 must reject LiteNPU1_MoE");
        ggml_backend_buffer_free(d_moe1);

        /* Accept own LiteNPU0_MoE on dev0, while ACCEL carrier returns false. */
        ggml_backend_buffer_t d_moe0 = ggml_backend_buft_alloc_buffer(moe0, 0);
        as->buffer = d_moe0;
        check(ggml_backend_dev_supports_op(dev0, op), "dev0 must accept LiteNPU0_MoE");
        check(!ggml_backend_dev_supports_op(moe0_dev, op), "ACCEL carrier must return supports_op=false");
        ggml_backend_buffer_free(d_moe0);
        as->buffer = nullptr;
        ggml_free(c);
    }

    /* 4. Concurrent multi-NPU MUL_MAT_ID execution on LiteNPU0 and LiteNPU1. */
    ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    check(b0 != nullptr && b1 != nullptr, "failed to init LiteNPU0/1");

    const int64_t K = 256, N = 128, E = 8, top_k = 2, n_tok = 8;
    const auto w0_f = make_f32(static_cast<size_t>(K * N * E), 101u, 0.35f);
    const auto w1_f = make_f32(static_cast<size_t>(K * N * E), 202u, 0.35f);
    const auto w0_q = quantize_experts(GGML_TYPE_Q4_K, w0_f, K, N, E);
    const auto w1_q = quantize_experts(GGML_TYPE_Q8_0, w1_f, K, N, E);
    const auto x0_f = make_f32(static_cast<size_t>(K * n_tok), 303u, 1.0f);
    const auto x1_f = make_f32(static_cast<size_t>(K * top_k * n_tok), 404u, 1.0f);
    std::vector<int32_t> ids0(static_cast<size_t>(top_k * n_tok));
    std::vector<int32_t> ids1(static_cast<size_t>(top_k * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        ids0[t * top_k + 0] = static_cast<int32_t>((t * 3 + 5) % E);
        ids0[t * top_k + 1] = static_cast<int32_t>((t * 3 + 1) % E);
        ids1[t * top_k + 0] = static_cast<int32_t>((t * 5 + 7) % E);
        ids1[t * top_k + 1] = static_cast<int32_t>((t * 5 + 2) % E);
    }

    const auto ref0 = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, n_tok, w0_q, x0_f, ids0);
    const auto ref1 = run_cpu_mmid(cpu_backend, GGML_TYPE_Q8_0, K, N, E, top_k, top_k, n_tok, w1_q, x1_f, ids1);

    PersistentMoeWeight pw0(moe0, GGML_TYPE_Q4_K, K, N, E, "blk.0.ffn_gate_exps.weight", w0_q);
    PersistentMoeWeight pw1(moe1, GGML_TYPE_Q8_0, K, N, E, "blk.1.ffn_down_exps.weight", w1_q);

    std::vector<float> out0, out1;
    std::thread t0([&]() {
        out0 = run_npu_mmid(dev0, b0, cpu_backend, pw0.as, top_k, 1, n_tok, x0_f, ids0, false);
    });
    std::thread t1([&]() {
        out1 = run_npu_mmid(dev1, b1, cpu_backend, pw1.as, top_k, top_k, n_tok, x1_f, ids1, true);
    });
    t0.join();
    t1.join();

    const auto m0 = compare_f32(out0, ref0);
    const auto m1 = compare_f32(out1, ref1);
    std::printf("MULTI_MOE dev0 Q4_K cos=%.6f | dev1 Q8_0 cos=%.6f\n", m0.cosine, m1.cosine);
    check(m0.cosine > 0.9995, "dev0 Q4_K cosine too low");
    check(m1.cosine > 0.9995, "dev1 Q8_0 cosine too low");

    ggml_backend_free(b0);
    ggml_backend_free(b1);
}

static void mode_accuracy_moe(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_buffer_type_t moe_buft = find_buft_like_llama_ot("LiteNPU0_MoE");
    check(dev != nullptr && moe_buft != nullptr, "LiteNPU0_MoE missing");
    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "failed to init LiteNPU0");

    const int64_t K = 256, N = 128, E = 8, top_k = 4;
    const enum ggml_type types[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0
    };
    const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 777u, 0.35f);

    for (enum ggml_type qtype : types) {
        const auto w_q = quantize_experts(qtype, w_f32, K, N, E);
        PersistentMoeWeight pw(moe_buft, qtype, K, N, E, "blk.0.ffn_up_exps.weight", w_q);

        /* Prefill M=16 (warms slab cache + exercises whole-layer pooling), both b_ne1=1 and b_ne1=top_k. */
        for (int64_t b_ne1 : { int64_t(1), top_k }) {
            const int64_t n_tok = 16;
            const auto x_f = make_f32(static_cast<size_t>(K * b_ne1 * n_tok),
                                      1000u + static_cast<uint32_t>(qtype) * 17u + static_cast<uint32_t>(b_ne1), 1.0f);
            std::vector<int32_t> ids(static_cast<size_t>(top_k * n_tok));
            for (int64_t t = 0; t < n_tok; ++t) {
                ids[t * top_k + 0] = static_cast<int32_t>((t * 5 + 7) % E);
                ids[t * top_k + 1] = static_cast<int32_t>((t * 3 + 2) % E);
                ids[t * top_k + 2] = static_cast<int32_t>((t * 7 + 5) % E);
                ids[t * top_k + 3] = (t == 5) ? -1 : static_cast<int32_t>((t + 1) % E);
            }
            const auto ref = run_cpu_mmid(cpu_backend, qtype, K, N, E, top_k, b_ne1, n_tok, w_q, x_f, ids);
            const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, b_ne1, n_tok, x_f, ids, false);
            const auto met = compare_f32(got, ref);
            std::printf("ACC_PREFILL type=%-4s b_ne1=%lld M=%lld cos=%.6f rel_rmse=%.5f\n",
                        ggml_type_name(qtype), static_cast<long long>(b_ne1), static_cast<long long>(n_tok),
                        met.cosine, met.rel_rmse);
            check(met.cosine > 0.9995, std::string("prefill cos <= 0.9995 for ") + ggml_type_name(qtype));
        }

        /* Decode M=1 (exercises hot cache hits via run_batch_ext), both b_ne1=1 and b_ne1=top_k. */
        for (int64_t b_ne1 : { int64_t(1), top_k }) {
            const auto x_f = make_f32(static_cast<size_t>(K * b_ne1),
                                      2000u + static_cast<uint32_t>(qtype) * 19u + static_cast<uint32_t>(b_ne1), 1.0f);
            std::vector<int32_t> ids = { 6, 1, 4, 2 }; /* Unsorted Router order */
            const auto ref = run_cpu_mmid(cpu_backend, qtype, K, N, E, top_k, b_ne1, 1, w_q, x_f, ids);
            const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, b_ne1, 1, x_f, ids, (b_ne1 == top_k));
            const auto met = compare_f32(got, ref);
            std::printf("ACC_DECODE  type=%-4s b_ne1=%lld M=1  cos=%.6f rel_rmse=%.5f\n",
                        ggml_type_name(qtype), static_cast<long long>(b_ne1), met.cosine, met.rel_rmse);
            check(met.cosine > 0.9995, std::string("decode cos <= 0.9995 for ") + ggml_type_name(qtype));
        }
    }

    /* Hybrid ggml_backend_sched test: MUL_MAT_ID (LiteNPU0) -> SCALE (CPU). */
    {
        const auto w_q = quantize_experts(GGML_TYPE_Q4_K, w_f32, K, N, E);
        PersistentMoeWeight pw(moe_buft, GGML_TYPE_Q4_K, K, N, E, "blk.0.ffn_gate_exps.weight", w_q);

        ggml_backend_t backends[2] = { npu_backend, cpu_backend };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        check(sched != nullptr, "sched_new failed");

        struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true };
        struct ggml_context * gc = ggml_init(gp);
        struct ggml_tensor * b   = ggml_new_tensor_3d(gc, GGML_TYPE_F32, K, 1, 4);
        struct ggml_tensor * ids = ggml_new_tensor_2d(gc, GGML_TYPE_I32, top_k, 4);
        struct ggml_tensor * mm  = ggml_mul_mat_id(gc, pw.as, b, ids);
        struct ggml_tensor * out = ggml_scale(gc, mm, 0.25f);

        struct ggml_cgraph * gf = ggml_new_graph(gc);
        ggml_build_forward_expand(gf, out);
        check(ggml_backend_sched_alloc_graph(sched, gf), "sched_alloc_graph failed");
        check(ggml_backend_sched_get_tensor_backend(sched, mm) == npu_backend,
              "sched must assign MUL_MAT_ID to LiteNPU0");
        check(ggml_backend_sched_get_tensor_backend(sched, out) == cpu_backend,
              "sched must assign SCALE to CPU");

        const auto x_f = make_f32(static_cast<size_t>(K * 4), 5555u, 1.0f);
        std::vector<int32_t> ids_v = { 7, 2, 5, 0,  3, 1, 6, 4,  0, 7, 1, 2,  5, 4, 3, 6 };
        ggml_backend_tensor_set(b, x_f.data(), 0, x_f.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_v.data(), 0, ids_v.size() * sizeof(int32_t));
        check(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "sched compute failed");

        std::vector<float> got(static_cast<size_t>(N * top_k * 4), 0.0f);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        auto ref = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, 4, w_q, x_f, ids_v);
        for (float & v : ref) v *= 0.25f;
        const auto met = compare_f32(got, ref);
        std::printf("SCHED_MOE hybrid cos=%.6f rel_rmse=%.5f\n", met.cosine, met.rel_rmse);
        check(met.cosine > 0.9995, "hybrid sched MoE cosine too low");

        ggml_backend_sched_free(sched);
        ggml_free(gc);
    }

    ggml_backend_free(npu_backend);
}

static void mode_ablation_case(
        ggml_backend_reg_t npu_reg,
        ggml_backend_t cpu_backend,
        const std::string & subcase) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_buffer_type_t moe_buft = find_buft_like_llama_ot("LiteNPU0_MoE");
    auto get_tel = reinterpret_cast<get_moe_tel_fn_t>(
        ggml_backend_reg_get_proc_address(npu_reg, "ggml_litenpu_get_moe_telemetry"));
    auto flush_bg = reinterpret_cast<moe_flush_bg_fn_t>(
        ggml_backend_reg_get_proc_address(npu_reg, "ggml_litenpu_moe_flush_bg"));
    check(dev != nullptr && moe_buft != nullptr && get_tel != nullptr && flush_bg != nullptr,
          "missing device/buft/telemetry procs");

    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "failed to init LiteNPU0");

    const int64_t K = 256, N = 128, E = 16, top_k = 4;
    const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 31415u, 0.35f);
    const auto w_q = quantize_experts(GGML_TYPE_Q4_K, w_f32, K, N, E);
    PersistentMoeWeight pw(moe_buft, GGML_TYPE_Q4_K, K, N, E, "blk.0.ffn_gate_exps.weight", w_q);

    const auto x_dec = make_f32(static_cast<size_t>(K), 9999u, 1.0f);
    const std::vector<int32_t> ids_dec = { 11, 3, 14, 1 }; /* Unsorted Router order */
    const auto ref_dec = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, 1, w_q, x_dec, ids_dec);

    if (subcase == "zero_hit") {
        const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, 1, x_dec, ids_dec, false);
        const auto met = compare_f32(got, ref_dec);
        moe_telemetry_t tel{};
        check(get_tel(dev, &tel, sizeof(tel)), "get_tel failed");
        std::printf("ABL_ZERO cos=%.6f hits=%llu npu_exp=%llu cpu_exp=%llu pcie_b=%llu failed=%llu\n",
                    met.cosine,
                    static_cast<unsigned long long>(tel.decode_hits),
                    static_cast<unsigned long long>(tel.decode_npu_experts),
                    static_cast<unsigned long long>(tel.decode_cpu_experts),
                    static_cast<unsigned long long>(tel.decode_pcie_weight_bytes),
                    static_cast<unsigned long long>(tel.failed_jobs));
        check(met.cosine > 0.9999, "zero_hit must match ggml-cpu tightly");
        check(tel.decode_hits == 0u, "zero_hit must have 0 hits");
        check(tel.decode_npu_experts == 0u && tel.decode_cpu_experts == 4u, "zero_hit must run 4 experts on CPU");
        check(tel.decode_pcie_weight_bytes == 0u, "decode_pcie_weight_bytes must be 0");
        check(tel.failed_jobs == 0u, "failed_jobs must be 0");
    } else if (subcase == "partial_additive") {
        /* Warm ONLY experts {1, 3} via Decode misses + bg promotion flush, leaving {11, 14} cold! */
        const auto x_warm = make_f32(static_cast<size_t>(K), 1234u, 1.0f);
        std::vector<int32_t> warm_ids = { 3, 1, 3, 1 };
        (void)run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, 1, x_warm, warm_ids, false);
        check(flush_bg(dev), "flush_bg failed");
        (void)run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, 1, x_warm, warm_ids, false);
        check(flush_bg(dev), "flush_bg 2 failed");

        moe_telemetry_t before{};
        check(get_tel(dev, &before, sizeof(before)), "get_tel before failed");

        const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, 1, x_dec, ids_dec, false);
        const auto met = compare_f32(got, ref_dec);
        moe_telemetry_t after{};
        check(get_tel(dev, &after, sizeof(after)), "get_tel after failed");

        const uint64_t d_hits = after.decode_hits - before.decode_hits;
        const uint64_t d_miss = after.decode_misses - before.decode_misses;
        const uint64_t d_npu  = after.decode_npu_experts - before.decode_npu_experts;
        const uint64_t d_cpu  = after.decode_cpu_experts - before.decode_cpu_experts;
        std::printf("ABL_PARTIAL cos=%.6f d_hits=%llu d_miss=%llu d_npu=%llu d_cpu=%llu pcie_b=%llu failed=%llu\n",
                    met.cosine,
                    static_cast<unsigned long long>(d_hits),
                    static_cast<unsigned long long>(d_miss),
                    static_cast<unsigned long long>(d_npu),
                    static_cast<unsigned long long>(d_cpu),
                    static_cast<unsigned long long>(after.decode_pcie_weight_bytes),
                    static_cast<unsigned long long>(after.failed_jobs));
        check(met.cosine > 0.9995, "partial_additive cosine too low");
        check(d_hits == 2u && d_miss == 2u, "expected 2 hits (1,3) and 2 misses (11,14)");
        check(d_npu >= 1u && d_cpu >= 2u, "expected both NPU and CPU experts active");
        check(after.decode_pcie_weight_bytes == 0u, "decode_pcie_weight_bytes must be 0");
        check(after.failed_jobs == 0u, "failed_jobs must be 0");
    } else if (subcase == "full_npu_first") {
        /* Warm all 16 experts via Prefill chunk, then run Decode with 100% hit rate. */
        const int64_t n_tok = 16;
        const auto x_pf = make_f32(static_cast<size_t>(K * n_tok), 4321u, 1.0f);
        std::vector<int32_t> ids_pf(static_cast<size_t>(top_k * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t ki = 0; ki < top_k; ++ki) {
                ids_pf[t * top_k + ki] = static_cast<int32_t>((t + ki * 4) % E);
            }
        }
        (void)run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_tok, x_pf, ids_pf, false);

        moe_telemetry_t before{};
        check(get_tel(dev, &before, sizeof(before)), "get_tel before failed");
        const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, 1, x_dec, ids_dec, false);
        const auto met = compare_f32(got, ref_dec);
        moe_telemetry_t after{};
        check(get_tel(dev, &after, sizeof(after)), "get_tel after failed");

        const uint64_t d_hits = after.decode_hits - before.decode_hits;
        const uint64_t d_npu  = after.decode_npu_experts - before.decode_npu_experts;
        const uint64_t d_cpu  = after.decode_cpu_experts - before.decode_cpu_experts;
        std::printf("ABL_FULL cos=%.6f d_hits=%llu d_npu=%llu d_cpu=%llu pcie_b=%llu failed=%llu\n",
                    met.cosine,
                    static_cast<unsigned long long>(d_hits),
                    static_cast<unsigned long long>(d_npu),
                    static_cast<unsigned long long>(d_cpu),
                    static_cast<unsigned long long>(after.decode_pcie_weight_bytes),
                    static_cast<unsigned long long>(after.failed_jobs));
        check(met.cosine > 0.9995, "full_npu_first cosine too low");
        check(d_hits == 4u && d_npu == 4u && d_cpu == 0u, "full_npu_first must hit 4/4 on NPU");
        check(after.decode_pcie_weight_bytes == 0u, "decode_pcie_weight_bytes must be 0");
        check(after.failed_jobs == 0u, "failed_jobs must be 0");
    } else if (subcase == "overflow_ping_pong") {
        const int64_t n_tok = 16;
        const auto x_pf = make_f32(static_cast<size_t>(K * n_tok), 8888u, 1.0f);
        std::vector<int32_t> ids_pf(static_cast<size_t>(top_k * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t ki = 0; ki < top_k; ++ki) {
                ids_pf[t * top_k + ki] = static_cast<int32_t>((t * 3 + ki * 5) % E);
            }
        }
        const auto ref_pf = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, n_tok, w_q, x_pf, ids_pf);
        const auto got_pf = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_tok, x_pf, ids_pf, false);
        const auto met = compare_f32(got_pf, ref_pf);
        moe_telemetry_t tel{};
        check(get_tel(dev, &tel, sizeof(tel)), "get_tel failed");
        std::printf("ABL_PINGPONG cos=%.6f slots=%u pp_slots=%u pp_loads=%llu failed=%llu\n",
                    met.cosine, tel.total_slots, tel.ping_pong_slots,
                    static_cast<unsigned long long>(tel.ping_pong_loads),
                    static_cast<unsigned long long>(tel.failed_jobs));
        check(met.cosine > 0.9995, "overflow ping_pong cosine too low");
        check(tel.total_slots < static_cast<uint32_t>(E), "expected total_slots < E for overflow test");
        check(tel.ping_pong_slots == 2u, "expected 2 ping_pong slots");
        check(tel.ping_pong_loads > 0u, "expected ping_pong_loads > 0 on overflow Prefill");
        check(tel.failed_jobs == 0u, "failed_jobs must be 0");
    } else {
        die("unknown ablation subcase: " + subcase);
    }

    ggml_backend_free(npu_backend);
}

static void mode_live_npu_moe(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    check(ggml_backend_reg_dev_count(npu_reg) >= 1u, "live_npu_moe expected >= 1 LiteNPU device");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_buffer_type_t moe_buft = find_buft_like_llama_ot("LiteNPU0_MoE");
    auto get_tel = reinterpret_cast<get_moe_tel_fn_t>(
        ggml_backend_reg_get_proc_address(npu_reg, "ggml_litenpu_get_moe_telemetry"));
    check(dev != nullptr && moe_buft != nullptr && get_tel != nullptr, "live LiteNPU0_MoE setup failed");

    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "failed to init live LiteNPU0");

    const int64_t K = 1024, N = 512, E = 16, top_k = 4;
    const enum ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 2027u, 0.30f);

    for (enum ggml_type qtype : types) {
        const auto w_q = quantize_experts(qtype, w_f32, K, N, E);
        PersistentMoeWeight pw(moe_buft, qtype, K, N, E, "blk.0.ffn_gate_exps.weight", w_q);

        /* M=16 Prefill (warms all 16 experts on live FPGA). */
        const int64_t n_tok = 16;
        const auto x_pf = make_f32(static_cast<size_t>(K * n_tok), 5000u + static_cast<uint32_t>(qtype), 1.0f);
        std::vector<int32_t> ids_pf(static_cast<size_t>(top_k * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t ki = 0; ki < top_k; ++ki) {
                ids_pf[t * top_k + ki] = static_cast<int32_t>((t + ki * 4) % E);
            }
        }
        const auto ref_pf = run_cpu_mmid(cpu_backend, qtype, K, N, E, top_k, 1, n_tok, w_q, x_pf, ids_pf);
        const auto got_pf = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_tok, x_pf, ids_pf, false);
        const auto met_pf = compare_f32(got_pf, ref_pf);
        std::printf("LIVE_PREFILL type=%-4s E=%lld topk=%lld K=%lld N=%lld M=%lld cos=%.6f rel_rmse=%.5f\n",
                    ggml_type_name(qtype), static_cast<long long>(E), static_cast<long long>(top_k),
                    static_cast<long long>(K), static_cast<long long>(N), static_cast<long long>(n_tok),
                    met_pf.cosine, met_pf.rel_rmse);
        check(met_pf.cosine > 0.9995, std::string("live prefill cos <= 0.9995 for ") + ggml_type_name(qtype));

        /* M=1 Decode (both b_ne1=1 and b_ne1=top_k). */
        for (int64_t b_ne1 : { int64_t(1), top_k }) {
            const auto x_d = make_f32(static_cast<size_t>(K * b_ne1), 6000u + static_cast<uint32_t>(b_ne1), 1.0f);
            std::vector<int32_t> ids_d = { 13, 2, 9, 4 };
            const auto ref_d = run_cpu_mmid(cpu_backend, qtype, K, N, E, top_k, b_ne1, 1, w_q, x_d, ids_d);
            const auto got_d = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, b_ne1, 1, x_d, ids_d, false);
            const auto met_d = compare_f32(got_d, ref_d);
            std::printf("LIVE_DECODE  type=%-4s b_ne1=%lld M=1  cos=%.6f rel_rmse=%.5f\n",
                        ggml_type_name(qtype), static_cast<long long>(b_ne1), met_d.cosine, met_d.rel_rmse);
            check(met_d.cosine > 0.9995, std::string("live decode cos <= 0.9995 for ") + ggml_type_name(qtype));
        }

        moe_telemetry_t tel{};
        check(get_tel(dev, &tel, sizeof(tel)), "live get_tel failed");
        const double vram_pct = (tel.vram_total_bytes > 0u)
            ? (100.0 * static_cast<double>(tel.vram_peak_bytes) / static_cast<double>(tel.vram_total_bytes))
            : 0.0;
        std::printf("LIVE_TEL type=%-4s hits=%llu/%llu pcie_b=%llu vram_peak=%.2f/%.2f MiB (%.1f%%) failed=%llu\n",
                    ggml_type_name(qtype),
                    static_cast<unsigned long long>(tel.decode_hits),
                    static_cast<unsigned long long>(tel.decode_lookups),
                    static_cast<unsigned long long>(tel.decode_pcie_weight_bytes),
                    static_cast<double>(tel.vram_peak_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(tel.vram_total_bytes) / (1024.0 * 1024.0),
                    vram_pct,
                    static_cast<unsigned long long>(tel.failed_jobs));
        check(tel.decode_pcie_weight_bytes == 0u, "live decode_pcie_weight_bytes must be 0");
        check(tel.vram_total_bytes > 0u, "live vram_total_bytes must be > 0");
        check(vram_pct < 92.0, "live VRAM peak exceeded 92% of queried vram_bytes");
        check(tel.failed_jobs == 0u, "live failed_jobs must be 0");
    }

    ggml_backend_free(npu_backend);
}

static void mode_bug_regressions(
        ggml_backend_reg_t npu_reg,
        ggml_backend_t cpu_backend,
        const std::string & subcase) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_buffer_type_t moe_buft = find_buft_like_llama_ot("LiteNPU0_MoE");
    auto get_tel = reinterpret_cast<get_moe_tel_fn_t>(
        ggml_backend_reg_get_proc_address(npu_reg, "ggml_litenpu_get_moe_telemetry"));
    check(dev != nullptr && moe_buft != nullptr && get_tel != nullptr, "missing device/buft/telemetry");

    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "failed to init LiteNPU0");

    if (subcase == "bug1_invalid_eid") {
        /* BUG-1 regression: invalid eid after a cached Decode hit must NOT leak decode pins
         * or deadlock the next Prefill call (`litenpu_moe_cache_begin_prefill`). */
        const int64_t K = 256, N = 128, E = 8, top_k = 4;
        const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 1101u, 0.35f);
        const auto w_q = quantize_experts(GGML_TYPE_Q4_K, w_f32, K, N, E);
        PersistentMoeWeight pw(moe_buft, GGML_TYPE_Q4_K, K, N, E, "blk.0.ffn_gate_exps.weight", w_q);

        /* Step 1: Warm experts in slab cache via Prefill so expert 2 is guaranteed a Decode hit. */
        const int64_t n_warm = 8;
        const auto x_warm = make_f32(static_cast<size_t>(K * n_warm), 1102u, 1.0f);
        std::vector<int32_t> ids_warm(static_cast<size_t>(top_k * n_warm));
        for (int64_t t = 0; t < n_warm; ++t) {
            for (int64_t ki = 0; ki < top_k; ++ki) {
                ids_warm[t * top_k + ki] = static_cast<int32_t>((t + ki * 2) % E);
            }
        }
        (void)run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_warm, x_warm, ids_warm, false);

        /* Step 2: Run Decode with cached hit expert 2 at ki=0 followed by invalid eid at ki=1. */
        for (int32_t bad_eid : { int32_t(999), int32_t(-2) }) {
            struct ggml_init_params p = {
                ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true
            };
            struct ggml_context * io_ctx = ggml_init(p);
            struct ggml_tensor * b   = ggml_new_tensor_3d(io_ctx, GGML_TYPE_F32, K, 1, 1);
            struct ggml_tensor * ids = ggml_new_tensor_2d(io_ctx, GGML_TYPE_I32, top_k, 1);
            struct ggml_tensor * dst = ggml_mul_mat_id(io_ctx, pw.as, b, ids);
            ggml_backend_buffer_t io_buf = ggml_backend_alloc_ctx_tensors(io_ctx, cpu_backend);
            const auto x_d = make_f32(static_cast<size_t>(K), 1103u, 1.0f);
            std::vector<int32_t> bad_ids = { 2, bad_eid, 1, 0 };
            ggml_backend_tensor_set(b, x_d.data(), 0, x_d.size() * sizeof(float));
            ggml_backend_tensor_set(ids, bad_ids.data(), 0, bad_ids.size() * sizeof(int32_t));

            struct ggml_cgraph * gf = ggml_new_graph(io_ctx);
            ggml_build_forward_expand(gf, dst);
            const enum ggml_status st = ggml_backend_graph_compute(npu_backend, gf);
            check(st == GGML_STATUS_FAILED, "BUG-1: invalid eid must fail cleanly");
            ggml_backend_buffer_free(io_buf);
            ggml_free(io_ctx);
        }

        /* Step 3: Immediately run a Prefill; if decode pins leaked, begin_prefill() would deadlock! */
        const auto ref_pf = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, n_warm, w_q, x_warm, ids_warm);
        const auto got_pf = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_warm, x_warm, ids_warm, false);
        const auto met = compare_f32(got_pf, ref_pf);
        std::printf("BUG1_OK cos=%.6f\n", met.cosine);
        check(met.cosine > 0.9995, "BUG-1: post-error Prefill cosine too low");
    } else if (subcase == "bug5_batch_gt_1024") {
        /* BUG-5 regression: > 1024 chunks in a single M-tier batch must chunk cleanly into <= 1024
         * items per `litenpu_context_run_batch_ext()` call instead of failing with INVALID_ARG. */
        const int64_t K = 32, N = 16, E = 1100, top_k = 1, n_tok = 1100;
        const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 5501u, 0.35f);
        const auto w_q = quantize_experts(GGML_TYPE_Q4_0, w_f32, K, N, E);
        PersistentMoeWeight pw(moe_buft, GGML_TYPE_Q4_0, K, N, E, "blk.0.ffn_up_exps.weight", w_q);

        const auto x_pf = make_f32(static_cast<size_t>(K * n_tok), 5502u, 1.0f);
        std::vector<int32_t> ids_pf(static_cast<size_t>(n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            ids_pf[static_cast<size_t>(t)] = static_cast<int32_t>(t); /* 1100 distinct M=1 chunks */
        }

        const auto ref = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_0, K, N, E, top_k, 1, n_tok, w_q, x_pf, ids_pf);
        const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_tok, x_pf, ids_pf, false);
        const auto met = compare_f32(got, ref);
        moe_telemetry_t tel{};
        check(get_tel(dev, &tel, sizeof(tel)), "BUG-5: get_tel failed");
        std::printf("BUG5_OK chunks=%lld cos=%.6f failed=%llu\n",
                    static_cast<long long>(n_tok), met.cosine,
                    static_cast<unsigned long long>(tel.failed_jobs));
        check(met.cosine > 0.999, "BUG-5: >1024 chunk Prefill cosine too low");
        check(tel.failed_jobs == 0u, "BUG-5: failed_jobs must be 0");
    } else if (subcase == "bug6_non_contig_dev") {
        /* BUG-6 regression: non-contiguous device-resident src1/ids/dst must be rejected by
         * supports_op(), while contiguous device tensors and non-contiguous host tensors pass. */
        ggml_backend_buffer_t d_moe = ggml_backend_buft_alloc_buffer(moe_buft, 0);
        ggml_backend_buffer_t d_dev = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 0);
        ggml_backend_buffer_t d_cpu = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 0);
        check(d_moe != nullptr && d_dev != nullptr && d_cpu != nullptr, "BUG-6: dummy buffer alloc failed");

        struct ggml_init_params p = { ggml_tensor_overhead() * 48 + 4096, nullptr, true };
        struct ggml_context * c = ggml_init(p);

        struct ggml_tensor * as = ggml_new_tensor_3d(c, GGML_TYPE_Q4_K, 256, 128, 8);
        as->buffer = d_moe;

        /* Positive control: contiguous device src1, ids, dst accepted. */
        {
            struct ggml_tensor * b   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 2, 4);
            struct ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 4);
            b->buffer   = d_dev;
            ids->buffer = d_dev;
            struct ggml_tensor * op = ggml_mul_mat_id(c, as, b, ids);
            op->buffer = d_dev;
            check(ggml_backend_dev_supports_op(dev, op),
                  "BUG-6: contiguous device src1/ids/dst should be supported");
        }

        /* Negative 1: non-contiguous device src1 (direct buffer) rejected. */
        {
            struct ggml_tensor * b_base = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 4, 4);
            b_base->buffer = d_dev;
            struct ggml_tensor * b_view = ggml_view_3d(c, b_base, 256, 2, 4,
                                                       b_base->nb[1], b_base->nb[2], 0);
            b_view->buffer = d_dev;
            struct ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 4);
            ids->buffer = d_cpu;
            struct ggml_tensor * op = ggml_mul_mat_id(c, as, b_view, ids);
            check(!ggml_backend_dev_supports_op(dev, op),
                  "BUG-6: non-contiguous device src1 must be rejected");
        }

        /* Negative 2: non-contiguous device src1 view with view->buffer==nullptr rejected. */
        {
            struct ggml_tensor * b_base = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 4, 4);
            b_base->buffer = d_dev;
            struct ggml_tensor * b_view = ggml_view_3d(c, b_base, 256, 2, 4,
                                                       b_base->nb[1], b_base->nb[2], 0);
            b_view->buffer = nullptr;
            struct ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 4);
            ids->buffer = d_cpu;
            struct ggml_tensor * op = ggml_mul_mat_id(c, as, b_view, ids);
            check(!ggml_backend_dev_supports_op(dev, op),
                  "BUG-6: non-contiguous device src1 view (buffer==nullptr) must be rejected");
        }

        /* Negative 3: non-contiguous device ids rejected. */
        {
            struct ggml_tensor * b = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, 4);
            b->buffer = d_cpu;
            struct ggml_tensor * ids_base = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, 4);
            ids_base->buffer = d_dev;
            struct ggml_tensor * ids_view = ggml_view_2d(c, ids_base, 2, 4, ids_base->nb[1], 0);
            ids_view->buffer = d_dev;
            struct ggml_tensor * op = ggml_mul_mat_id(c, as, b, ids_view);
            check(!ggml_backend_dev_supports_op(dev, op),
                  "BUG-6: non-contiguous device ids must be rejected");
        }

        /* Negative 4: non-contiguous device dst rejected. */
        {
            struct ggml_tensor * b   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, 4);
            struct ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 4);
            b->buffer   = d_cpu;
            ids->buffer = d_cpu;
            struct ggml_tensor * op = ggml_mul_mat_id(c, as, b, ids);
            op->buffer = d_dev;
            op->nb[1] += 64;
            op->nb[2]  = op->nb[1] * op->ne[1];
            check(!ggml_backend_dev_supports_op(dev, op),
                  "BUG-6: non-contiguous device dst must be rejected");
        }

        /* Positive control: non-contiguous HOST src1/ids/dst remain supported. */
        {
            struct ggml_tensor * b_base = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 4, 4);
            b_base->buffer = d_cpu;
            struct ggml_tensor * b_view = ggml_view_3d(c, b_base, 256, 2, 4,
                                                       b_base->nb[1], b_base->nb[2], 0);
            b_view->buffer = d_cpu;
            struct ggml_tensor * ids_base = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, 4);
            ids_base->buffer = d_cpu;
            struct ggml_tensor * ids_view = ggml_view_2d(c, ids_base, 2, 4, ids_base->nb[1], 0);
            ids_view->buffer = d_cpu;
            struct ggml_tensor * op = ggml_mul_mat_id(c, as, b_view, ids_view);
            op->buffer = d_cpu;
            op->nb[1] += 64;
            op->nb[2]  = op->nb[1] * op->ne[1];
            check(ggml_backend_dev_supports_op(dev, op),
                  "BUG-6: non-contiguous host src1/ids/dst should remain supported");
        }

        ggml_free(c);
        ggml_backend_buffer_free(d_cpu);
        ggml_backend_buffer_free(d_dev);
        ggml_backend_buffer_free(d_moe);
        std::printf("BUG6_OK\n");
    } else if (subcase == "bug9_legacy_int8") {
        /* BUG-9 regression: legacy INT8-output bitstream (no INT32 dtype bit) executes MoE
         * Prefill + Decode with negative signed outputs and zero C++17 left-shift UB. */
        const int64_t K = 256, N = 128, E = 8, top_k = 4, n_tok = 16;
        const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 9901u, 0.35f);
        const auto w_q = quantize_experts(GGML_TYPE_Q4_K, w_f32, K, N, E);
        PersistentMoeWeight pw(moe_buft, GGML_TYPE_Q4_K, K, N, E, "blk.0.ffn_up_exps.weight", w_q);

        const auto x_pf = make_f32(static_cast<size_t>(K * n_tok), 9902u, 1.0f);
        std::vector<int32_t> ids_pf(static_cast<size_t>(top_k * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t ki = 0; ki < top_k; ++ki) {
                ids_pf[static_cast<size_t>(t * top_k + ki)] = static_cast<int32_t>((t + ki * 2) % E);
            }
        }
        const auto ref_pf = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, n_tok, w_q, x_pf, ids_pf);
        const auto got_pf = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_tok, x_pf, ids_pf, false);
        const auto met_pf = compare_f32(got_pf, ref_pf);

        const auto x_d = make_f32(static_cast<size_t>(K), 9903u, 1.0f);
        const std::vector<int32_t> ids_d = { 6, 1, 4, 2 };
        const auto ref_d = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, 1, w_q, x_d, ids_d);
        const auto got_d = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, 1, x_d, ids_d, false);
        const auto met_d = compare_f32(got_d, ref_d);

        bool has_neg = false, has_pos = false;
        for (float v : got_d) {
            if (v < -0.1f) has_neg = true;
            if (v > 0.1f)  has_pos = true;
        }
        std::printf("BUG9_OK prefill_cos=%.6f decode_cos=%.6f neg=%d pos=%d\n",
                    met_pf.cosine, met_d.cosine, has_neg ? 1 : 0, has_pos ? 1 : 0);
        check(has_neg && has_pos, "BUG-9: MoE legacy INT8 fallback must produce finite signed outputs");
        check(met_pf.cosine > 0.95 && met_d.cosine > 0.95, "BUG-9: MoE legacy INT8 cosine too low");
    } else if (subcase == "bug11_small_vram_sharing") {
        /* BUG-11 regression:
         * 1. Small VRAM device (24 MiB) with two shapes (gate/up + down) across ALL 4 M-tiers
         *    must reserve template VRAM before creating the slab cache -> zero NO_MEM & peak < 92%.
         * 2. Slot-1 dummy weight BO is shared across M-tiers {1,8,16,32} and equal-sized shards
         *    via `litenpu_model_load_buffer_shared()`. */
        const int64_t K1 = 2048, N1 = 1024, E = 12, top_k = 2;
        const int64_t K2 = 1024, N2 = 2048;
        const auto w1_f = make_f32(static_cast<size_t>(K1 * N1 * E), 11101u, 0.25f);
        const auto w2_f = make_f32(static_cast<size_t>(K2 * N2 * E), 11102u, 0.25f);
        const auto w1_q = quantize_experts(GGML_TYPE_Q4_K, w1_f, K1, N1, E);
        const auto w2_q = quantize_experts(GGML_TYPE_Q4_K, w2_f, K2, N2, E);
        PersistentMoeWeight pw1(moe_buft, GGML_TYPE_Q4_K, K1, N1, E, "blk.0.ffn_gate_exps.weight", w1_q);
        PersistentMoeWeight pw2(moe_buft, GGML_TYPE_Q4_K, K2, N2, E, "blk.0.ffn_down_exps.weight", w2_q);

        auto run_shape_m = [&](PersistentMoeWeight & pw, const std::vector<uint8_t> & wq,
                               int64_t K, int64_t N, int64_t n_tok, uint32_t seed) {
            const auto x = make_f32(static_cast<size_t>(K * n_tok), seed, 1.0f);
            std::vector<int32_t> ids(static_cast<size_t>(top_k * n_tok));
            for (int64_t t = 0; t < n_tok; ++t) {
                /* Route all tokens to experts 0 and 1 so bucket size hits exact tier M = n_tok! */
                ids[static_cast<size_t>(t * top_k + 0)] = 0;
                ids[static_cast<size_t>(t * top_k + 1)] = 1;
            }
            const auto ref = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K, N, E, top_k, 1, n_tok, wq, x, ids);
            const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw.as, top_k, 1, n_tok, x, ids, false);
            const auto met = compare_f32(got, ref);
            check(met.cosine > 0.999, "BUG-11: cosine too low for M=" + std::to_string(n_tok));
        };

        /* Trigger M=1 template donor first via 2-token Prefill with 1 token per expert
         * (creates slab cache + loads M=1 donor template for pw1, warming experts 0..3). */
        {
            const int64_t n_tok = 2;
            const auto x = make_f32(static_cast<size_t>(K1 * n_tok), 11200u, 1.0f);
            const std::vector<int32_t> ids = { 0, 1, 2, 3 };
            const auto ref = run_cpu_mmid(cpu_backend, GGML_TYPE_Q4_K, K1, N1, E, top_k, 1, n_tok, w1_q, x, ids);
            const auto got = run_npu_mmid(dev, npu_backend, cpu_backend, pw1.as, top_k, 1, n_tok, x, ids, false);
            check(compare_f32(got, ref).cosine > 0.999, "BUG-11: M=1 donor warmup cosine too low");
        }
        /* Also run M=1 Decode hit using the already-loaded M=1 template. */
        run_shape_m(pw1, w1_q, K1, N1, 1, 11201u);
        size_t free_after_m1 = 0, total_vram = 0;
        ggml_backend_dev_memory(dev, &free_after_m1, &total_vram);

        /* Trigger sibling M-tiers M=8, M=16, M=32 on pw1: must share donor weight BO! */
        run_shape_m(pw1, w1_q, K1, N1, 8,  11208u);
        run_shape_m(pw1, w1_q, K1, N1, 16, 11216u);
        run_shape_m(pw1, w1_q, K1, N1, 32, 11232u);
        size_t free_after_m32 = 0, total_vram2 = 0;
        ggml_backend_dev_memory(dev, &free_after_m32, &total_vram2);

        const size_t delta_tiers = (free_after_m1 >= free_after_m32) ? (free_after_m1 - free_after_m32) : 0u;
        /* Full unshared weight BO for 2 shards x 3 extra M-tiers on K=2048,N=1024 Q4_K would be > 3.1 MiB;
         * shared weight BO allocates 0 weight bytes and only tiny activation I/O scratchpads (< 1.5 MiB). */
        const size_t single_expert_w4_bytes = static_cast<size_t>(K1 * N1 / 2);
        check(delta_tiers < single_expert_w4_bytes * 2u,
              "BUG-11: sibling M-tier templates appear to duplicate dummy weight BO VRAM");

        /* Also exercise second distinct shape pw2 across M=1,8,16,32 under the same tight 24 MiB budget. */
        run_shape_m(pw2, w2_q, K2, N2, 1,  11301u);
        run_shape_m(pw2, w2_q, K2, N2, 8,  11308u);
        run_shape_m(pw2, w2_q, K2, N2, 16, 11316u);
        run_shape_m(pw2, w2_q, K2, N2, 32, 11332u);

        moe_telemetry_t tel{};
        check(get_tel(dev, &tel, sizeof(tel)), "BUG-11: get_tel failed");
        const double vram_pct = (tel.vram_total_bytes > 0u)
            ? (100.0 * static_cast<double>(tel.vram_peak_bytes) / static_cast<double>(tel.vram_total_bytes))
            : 0.0;
        std::printf("BUG11_OK delta_tiers=%zu vram_peak=%.2f/%.2f MiB (%.1f%%) failed=%llu\n",
                    delta_tiers,
                    static_cast<double>(tel.vram_peak_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(tel.vram_total_bytes) / (1024.0 * 1024.0),
                    vram_pct,
                    static_cast<unsigned long long>(tel.failed_jobs));
        check(tel.vram_total_bytes > 0u, "BUG-11: vram_total_bytes must be > 0");
        check(vram_pct < 92.0, "BUG-11: small-VRAM peak exceeded 92% budget");
        check(tel.failed_jobs == 0u, "BUG-11: failed_jobs must be 0");
    } else {
        die("unknown bug_regressions subcase: " + subcase);
    }

    ggml_backend_free(npu_backend);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <mode> <cpu_so> <litenpu_so> [subcase]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const char * cpu_so = argv[2];
    const char * npu_so = argv[3];
    const std::string subcase = (argc >= 5) ? argv[4] : "";

    ggml_backend_reg_t cpu_reg = ggml_backend_load(cpu_so);
    check(cpu_reg != nullptr, "failed to load cpu_so");
    ggml_backend_reg_t npu_reg = ggml_backend_load(npu_so);
    check(npu_reg != nullptr, "failed to load npu_so");

    ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu_backend != nullptr, "failed to init CPU backend");

    if (mode == "multi_device_moe") {
        mode_multi_device_moe(npu_reg, cpu_backend);
    } else if (mode == "accuracy_moe") {
        mode_accuracy_moe(npu_reg, cpu_backend);
    } else if (mode == "ablation") {
        mode_ablation_case(npu_reg, cpu_backend, subcase);
    } else if (mode == "live_npu_moe") {
        mode_live_npu_moe(npu_reg, cpu_backend);
    } else if (mode == "bug_regressions") {
        mode_bug_regressions(npu_reg, cpu_backend, subcase);
    } else {
        die("unknown mode: " + mode);
    }

    ggml_backend_free(cpu_backend);
    ggml_backend_unload(npu_reg);
    ggml_backend_unload(cpu_reg);
    return 0;
}
'''


def _run(
    cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _ensure_prerequisites() -> None:
    if not (LLAMA_CPP_DIR / "ggml" / "include" / "ggml-backend.h").is_file():
        raise unittest.SkipTest(f"LLAMA_CPP_DIR headers not found at {LLAMA_CPP_DIR}")
    if not (LLAMA_BIN_DIR / "libggml.so").is_file():
        raise unittest.SkipTest(f"Prebuilt libggml.so not found at {LLAMA_BIN_DIR}")
    if not (DRIVER_MOCK_DIR / "liblitenpu.so").is_file():
        raise unittest.SkipTest(f"driver_mock/liblitenpu.so not found at {DRIVER_MOCK_DIR}")
    if not (DRIVER_PROD_DIR / "liblitenpu.so").is_file():
        raise unittest.SkipTest(f"driver_prod/liblitenpu.so not found at {DRIVER_PROD_DIR}")


def _build_plugin(driver_dir: Path, out_dir: Path) -> Path:
    _run([
        "make", "-C", str(REPO_ROOT / "adapters" / "ggml"),
        f"LLAMA_CPP_DIR={LLAMA_CPP_DIR}",
        f"DRIVER_DIR={driver_dir}",
        f"OUT_DIR={out_dir}",
    ])
    so_path = out_dir / "libggml-litenpu.so"
    if not so_path.is_file():
        raise AssertionError(f"Expected plugin not found: {so_path}")
    return so_path


def _build_harness() -> Path:
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    src = HARNESS_DIR / "harness_stage2_moe.cpp"
    exe = HARNESS_DIR / "harness_stage2_moe"
    if not src.is_file() or src.read_text(encoding="utf-8") != HARNESS_CPP:
        src.write_text(HARNESS_CPP, encoding="utf-8")
    _run([
        os.environ.get("CXX", "g++"),
        "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        f"-I{LLAMA_CPP_DIR / 'ggml' / 'include'}",
        str(src),
        f"-L{LLAMA_BIN_DIR}",
        "-lggml", "-lggml-base", "-ldl", "-pthread", "-lm",
        "-o", str(exe),
    ])
    return exe


def _run_harness(
    exe: Path,
    mode: str,
    driver_dir: Path,
    plugin_so: Path,
    extra_env: dict[str, str | None],
    subcase: str = "",
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    ld_paths = [str(LLAMA_BIN_DIR), str(driver_dir), str(plugin_so.parent)]
    if env.get("LD_LIBRARY_PATH"):
        ld_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
    for k, v in extra_env.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    cmd = [
        str(exe),
        mode,
        str(LLAMA_BIN_DIR / "libggml-cpu.so"),
        str(plugin_so),
    ]
    if subcase:
        cmd.append(subcase)
    return _run(cmd, env=env)


def _live_npu_available() -> bool:
    return any(Path("/dev").glob("npu*"))


class TestGgmlLiteNPUStage2MoE(unittest.TestCase):
    mock_so: Path
    prod_so: Path
    harness_exe: Path

    @classmethod
    def setUpClass(cls) -> None:
        _ensure_prerequisites()
        cls.mock_so = _build_plugin(DRIVER_MOCK_DIR, PLUGIN_MOCK_DIR)
        cls.prod_so = _build_plugin(DRIVER_PROD_DIR, PLUGIN_PROD_DIR)
        cls.harness_exe = _build_harness()

    def test_dso_hygiene_and_exports(self) -> None:
        allowed_prefixes = (
            "liblitenpu.so",
            "libggml-base.so",
            "libstdc++.so",
            "libm.so",
            "libc.so",
            "libgcc_s.so",
            "libpthread.so",
            "ld-linux",
        )
        for so_path in (self.mock_so, self.prod_so):
            out = _run(["readelf", "-d", str(so_path)]).stdout
            needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
            self.assertIn("liblitenpu.so", needed)
            for lib in needed:
                self.assertNotIn("onnxruntime", lib.lower())
                self.assertTrue(
                    any(lib.startswith(p) for p in allowed_prefixes),
                    f"Unexpected NEEDED library in {so_path}: {lib}",
                )
            for tag in ("RPATH", "RUNPATH"):
                for m in re.findall(rf"\({tag}\)\s+Library \w+path:\s+\[([^\]]+)\]", out):
                    for entry in m.split(":"):
                        self.assertFalse(
                            entry.startswith("/"),
                            f"Forbidden absolute {tag} in {so_path}: {entry}",
                        )

    def test_source_hygiene(self) -> None:
        abs_path_re = re.compile(r"/(?:root|home|Users)/[A-Za-z0-9_./-]+")
        forbidden_inc_re = re.compile(
            r'^\s*#\s*include\s*[<"](?:[^">]*(?:litenpu_monitor\.h|driver/include/internal/|driver/kernel/|compiler/|core/))',
            re.MULTILINE,
        )
        targets = list((REPO_ROOT / "adapters" / "ggml").iterdir())
        bench_py = REPO_ROOT / "bench" / "bench_llamacpp_moe.py"
        if bench_py.is_file():
            targets.append(bench_py)
        for path in targets:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(abs_path_re.search(text), f"Hardcoded absolute path in {path}")
            if path.parent == REPO_ROOT / "adapters" / "ggml":
                self.assertIsNone(forbidden_inc_re.search(text), f"Forbidden #include in {path}")

    def test_multi_device_moe_discovery_and_isolation_mock(self) -> None:
        proc = _run_harness(
            self.harness_exe,
            "multi_device_moe",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2,mock://2",
                "LITENPU_DEVICE_URI": None,
                "LITENPU_MOE_SCHED_MODE": "npu_first",
            },
        )
        self.assertIn("MULTI_MOE dev0 Q4_K", proc.stdout)

    def test_mul_mat_id_accuracy_all_qtypes_mock(self) -> None:
        for uri in ("mock://2", "mock://1"):
            with self.subTest(uri=uri):
                proc = _run_harness(
                    self.harness_exe,
                    "accuracy_moe",
                    DRIVER_MOCK_DIR,
                    self.mock_so,
                    {
                        "LITENPU_HW_URI": uri,
                        "LITENPU_DEVICE_URI": None,
                        "LITENPU_MOE_SCHED_MODE": "npu_first",
                        "LITENPU_MOE_VRAM_BUDGET_MB": None,
                        "LITENPU_MOE_VRAM_BUDGET_BYTES": None,
                    },
                )
                self.assertIn("ACC_PREFILL type=q4_K", proc.stdout)
                self.assertIn("ACC_DECODE  type=q8_0", proc.stdout)
                self.assertIn("SCHED_MOE hybrid", proc.stdout)

    def test_ablation_zero_partial_full_and_ping_pong_mock(self) -> None:
        base_env: dict[str, str | None] = {
            "LITENPU_HW_URI": "mock://2",
            "LITENPU_DEVICE_URI": None,
            "LITENPU_MOE_VRAM_BUDGET_MB": None,
            "LITENPU_MOE_VRAM_BUDGET_BYTES": None,
            "LITENPU_MOE_NPU_CAP": None,
        }

        # (a) 0% hit (zero VRAM budget)
        p0 = _run_harness(
            self.harness_exe, "ablation", DRIVER_MOCK_DIR, self.mock_so,
            {**base_env, "LITENPU_MOE_VRAM_BUDGET_MB": "0", "LITENPU_MOE_SCHED_MODE": "additive"},
            subcase="zero_hit",
        )
        self.assertIn("ABL_ZERO", p0.stdout)

        # (b) ~50% hit (additive, 2 warm + 2 cold experts)
        p1 = _run_harness(
            self.harness_exe, "ablation", DRIVER_MOCK_DIR, self.mock_so,
            {
                **base_env,
                "LITENPU_MOE_SCHED_MODE": "additive",
                "LITENPU_MOE_BG_PROMOTE": "1",
                "LITENPU_MOE_PROMOTE_INTERVAL": "0",
                "LITENPU_MOE_BW_NPU_GBPS": "15.0",
                "LITENPU_MOE_BW_CPU_GBPS": "15.0",
            },
            subcase="partial_additive",
        )
        self.assertIn("ABL_PARTIAL", p1.stdout)

        # (c) 100% hit (npu_first)
        p2 = _run_harness(
            self.harness_exe, "ablation", DRIVER_MOCK_DIR, self.mock_so,
            {**base_env, "LITENPU_MOE_SCHED_MODE": "npu_first"},
            subcase="full_npu_first",
        )
        self.assertIn("ABL_FULL", p2.stdout)

        # (d) Overflow Prefill -> 2-slot Ping-Pong fallback (slot_stride ~ 19 KiB -> 96 KiB fits 2 PP + ~3 slab < 16)
        p3 = _run_harness(
            self.harness_exe, "ablation", DRIVER_MOCK_DIR, self.mock_so,
            {
                **base_env,
                "LITENPU_MOE_SCHED_MODE": "npu_first",
                "LITENPU_MOE_VRAM_BUDGET_BYTES": "98304",
            },
            subcase="overflow_ping_pong",
        )
        self.assertIn("ABL_PINGPONG", p3.stdout)

    def test_bug_regressions_mock(self) -> None:
        base_env: dict[str, str | None] = {
            "LITENPU_HW_URI": "mock://2",
            "LITENPU_DEVICE_URI": None,
            "LITENPU_MOE_SCHED_MODE": "npu_first",
            "LITENPU_MOE_VRAM_BUDGET_MB": None,
            "LITENPU_MOE_VRAM_BUDGET_BYTES": None,
            "LITENPU_MOE_NPU_CAP": None,
        }

        # BUG-1: invalid router eid after cached hit must not leak decode pins or deadlock Prefill
        p1 = _run_harness(
            self.harness_exe, "bug_regressions", DRIVER_MOCK_DIR, self.mock_so,
            base_env, subcase="bug1_invalid_eid",
        )
        self.assertIn("BUG1_OK", p1.stdout)

        # BUG-5: > 1024 chunks in one M-tier batch must slice cleanly to <= 1024 per batch_ext call
        p5 = _run_harness(
            self.harness_exe, "bug_regressions", DRIVER_MOCK_DIR, self.mock_so,
            base_env, subcase="bug5_batch_gt_1024",
        )
        self.assertIn("BUG5_OK chunks=1100", p5.stdout)

        # BUG-6: non-contiguous device src1/ids/dst rejected cleanly by supports_op()
        p6 = _run_harness(
            self.harness_exe, "bug_regressions", DRIVER_MOCK_DIR, self.mock_so,
            base_env, subcase="bug6_non_contig_dev",
        )
        self.assertIn("BUG6_OK", p6.stdout)

        # BUG-9: legacy INT8-output bitstream fallback (no INT32 dtype bit) executes UB-free
        p9 = _run_harness(
            self.harness_exe, "bug_regressions", DRIVER_MOCK_DIR, self.mock_so,
            {**base_env, "LITENPU_HW_URI": "mock://2?dtypes=102"},
            subcase="bug9_legacy_int8",
        )
        self.assertIn("BUG9_OK", p9.stdout)

        # BUG-11: shared donor slot-1 BO across M-tiers + template VRAM reservation on tight 24 MiB VRAM
        p11 = _run_harness(
            self.harness_exe, "bug_regressions", DRIVER_MOCK_DIR, self.mock_so,
            {**base_env, "LITENPU_HW_URI": "mock://2?vram=25165824"},
            subcase="bug11_small_vram_sharing",
        )
        self.assertIn("BUG11_OK", p11.stdout)

    def test_live_rk_xcku5p_npu_moe(self) -> None:
        if not _live_npu_available():
            self.skipTest("No live NPU FPGA device present")

        # 1. Standard live RK-XCKU5P Q4_K & Q8_0 (E=16, top_k=4, K=1024, N=512), Prefill + Decode
        proc = _run_harness(
            self.harness_exe,
            "live_npu_moe",
            DRIVER_PROD_DIR,
            self.prod_so,
            {
                "LITENPU_HW_URI": os.environ.get("LITENPU_HW_URI", "npu://"),
                "LITENPU_DEVICE_URI": None,
                "LITENPU_MOE_SCHED_MODE": "npu_first",
                "LITENPU_MOE_VRAM_BUDGET_MB": None,
                "LITENPU_MOE_VRAM_BUDGET_BYTES": None,
                "LITENPU_MOE_NPU_CAP": None,
            },
        )
        self.assertIn("LIVE_PREFILL type=q4_K", proc.stdout)
        self.assertIn("LIVE_DECODE  type=q8_0", proc.stdout)
        self.assertIn("LIVE_TEL type=q8_0", proc.stdout)

        # 2. Live RK-XCKU5P Ping-Pong overflow Prefill verification
        proc_pp = _run_harness(
            self.harness_exe,
            "ablation",
            DRIVER_PROD_DIR,
            self.prod_so,
            {
                "LITENPU_HW_URI": os.environ.get("LITENPU_HW_URI", "npu://"),
                "LITENPU_DEVICE_URI": None,
                "LITENPU_MOE_SCHED_MODE": "npu_first",
                "LITENPU_MOE_VRAM_BUDGET_BYTES": "98304",
            },
            subcase="overflow_ping_pong",
        )
        self.assertIn("ABL_PINGPONG", proc_pp.stdout)


if __name__ == "__main__":
    unittest.main()
