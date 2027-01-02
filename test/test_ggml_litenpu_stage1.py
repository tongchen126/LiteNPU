"""WP4C Stage 1 verification tests for ``adapters/ggml/`` (``libggml-litenpu.so``).

Covers:
  1. Building ``libggml-litenpu.so`` against ``driver_mock`` and ``driver_prod``
     plus ``readelf -d`` DSO hygiene and exported symbol checks.
  2. Source hygiene: no forbidden internal/monitor includes and no hardcoded
     absolute paths.
  3. Dynamic plugin loading via ``ggml_backend_load()`` with multi-device
     enumeration (``LITENPU_HW_URI=mock://2,mock://2``), independent
     ``LiteNPU0`` / ``LiteNPU1`` buffer types, dynamic ``get_memory()``,
     cross-device isolation, concurrent execution, raw buffer round-trip, and
     zero-extra-VRAM M-tier weight sharing.
  4. ``GGML_OP_MUL_MAT`` numerical accuracy across all 5 quantized types
     (``Q4_0``, ``Q4_1``, ``Q4_K``, ``Q6_K``, ``Q8_0``) and ``M in {1, 4, 8, 17, 32}``
     on both ``mock://2`` (2-core ``TENSOR_SHARD``) and ``mock://1``, plus
     ``ggml_backend_sched`` CPU+NPU hybrid execution.
  5. Resident boundary and negative-op checks (rare types, 3D batched matmul,
     ``token_embd``, ``ffn_gate_inp``, ``output`` / ``LITENPU_GGML_OFFLOAD_LM_HEAD``).
  6. Live ``npu://`` auto-discovery + ``Q4_K``/``Q8_0`` ``M=1,16`` smoke test
     (skipped cleanly when no live FPGA device is accessible).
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
HARNESS_DIR = BUILD_DIR / "test_tmp" / "ggml_litenpu_stage1"


HARNESS_CPP = r'''
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static void die(const std::string & msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
}

static void check(bool cond, const std::string & msg) {
    if (!cond) {
        die(msg);
    }
}

static std::vector<float> make_deterministic_f32(size_t n, uint32_t seed, float scale) {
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

static std::vector<uint8_t> quantize_weights(
        enum ggml_type qtype,
        const std::vector<float> & w_f32,
        int64_t nrows,
        int64_t n_per_row) {
    const size_t row_bytes = ggml_row_size(qtype, n_per_row);
    std::vector<uint8_t> qbuf(row_bytes * static_cast<size_t>(nrows), 0u);
    const size_t written = ggml_quantize_chunk(
        qtype, w_f32.data(), qbuf.data(), 0, nrows, n_per_row, nullptr);
    check(written == qbuf.size(), "ggml_quantize_chunk size mismatch");
    return qbuf;
}

struct AccuracyMetrics {
    double cosine = 0.0;
    double rel_rmse = 0.0;
    double max_abs = 0.0;
};

static AccuracyMetrics compare_f32(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size() && !a.empty(), "compare_f32 size mismatch");
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double err2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        check(std::isfinite(va) && std::isfinite(vb), "non-finite output encountered");
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::fabs(va - vb);
        err2 += d * d;
        if (d > max_abs) {
            max_abs = d;
        }
    }
    AccuracyMetrics m;
    const double denom = std::sqrt(na) * std::sqrt(nb);
    m.cosine = (denom > 1e-12) ? (dot / denom) : 1.0;
    m.rel_rmse = (nb > 1e-12) ? std::sqrt(err2 / nb) : std::sqrt(err2);
    m.max_abs = max_abs;
    return m;
}

static std::vector<float> run_cpu_mul_mat(
        ggml_backend_t cpu_backend,
        enum ggml_type qtype,
        int64_t K,
        int64_t N,
        int64_t M,
        const std::vector<uint8_t> & w_bytes,
        const std::vector<float> & x_f32) {
    struct ggml_init_params params = {
        /*mem_size=*/   ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096,
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/   true,
    };
    struct ggml_context * ctx = ggml_init(params);
    check(ctx != nullptr, "cpu ggml_init failed");

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, qtype, K, N);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
    check(buf != nullptr, "cpu alloc_ctx_tensors failed");

    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    const enum ggml_status st = ggml_backend_graph_compute(cpu_backend, gf);
    check(st == GGML_STATUS_SUCCESS, "cpu graph_compute failed");

    std::vector<float> out(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static std::vector<float> run_npu_mul_mat(
        ggml_backend_dev_t npu_dev,
        ggml_backend_t npu_backend,
        ggml_backend_t cpu_backend,
        enum ggml_type qtype,
        int64_t K,
        int64_t N,
        int64_t M,
        const std::vector<uint8_t> & w_bytes,
        const std::vector<float> & x_f32,
        bool place_io_on_device) {
    struct ggml_init_params w_params = {
        /*mem_size=*/   ggml_tensor_overhead() * 8 + 1024,
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/   true,
    };
    struct ggml_context * w_ctx = ggml_init(w_params);
    check(w_ctx != nullptr, "npu w_ctx init failed");
    struct ggml_tensor * w = ggml_new_tensor_2d(w_ctx, qtype, K, N);
    ggml_set_name(w, "blk.0.attn_q.weight");

    ggml_backend_buffer_type_t npu_buft = ggml_backend_dev_buffer_type(npu_dev);
    ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors_from_buft(w_ctx, npu_buft);
    check(w_buf != nullptr, "npu weight buffer alloc failed");
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());

    struct ggml_init_params io_params = {
        /*mem_size=*/   ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096,
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/   true,
    };
    struct ggml_context * io_ctx = ggml_init(io_params);
    check(io_ctx != nullptr, "npu io_ctx init failed");
    struct ggml_tensor * x = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * y = ggml_mul_mat(io_ctx, w, x);

    check(ggml_backend_dev_supports_op(npu_dev, y), "npu dev should support valid MUL_MAT op");

    ggml_backend_buffer_t io_buf = place_io_on_device
        ? ggml_backend_alloc_ctx_tensors_from_buft(io_ctx, npu_buft)
        : ggml_backend_alloc_ctx_tensors(io_ctx, cpu_backend);
    check(io_buf != nullptr, "npu io buffer alloc failed");
    ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(io_ctx);
    ggml_build_forward_expand(gf, y);

    const enum ggml_status st = ggml_backend_graph_compute(npu_backend, gf);
    check(st == GGML_STATUS_SUCCESS, "npu graph_compute failed");

    std::vector<float> out(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(io_buf);
    ggml_free(io_ctx);
    ggml_backend_buffer_free(w_buf);
    ggml_free(w_ctx);
    return out;
}

static void mode_multi_device(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    const size_t n_dev = ggml_backend_reg_dev_count(npu_reg);
    check(n_dev == 2u, "expected 2 LiteNPU devices, got " + std::to_string(n_dev));

    ggml_backend_dev_t dev0 = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_dev_t dev1 = ggml_backend_reg_dev_get(npu_reg, 1);
    check(dev0 != nullptr && dev1 != nullptr && dev0 != dev1, "distinct device handles expected");

    check(std::strcmp(ggml_backend_dev_name(dev0), "LiteNPU0") == 0, "dev0 name mismatch");
    check(std::strcmp(ggml_backend_dev_name(dev1), "LiteNPU1") == 0, "dev1 name mismatch");
    check(ggml_backend_dev_type(dev0) == GGML_BACKEND_DEVICE_TYPE_GPU, "dev0 type must be GPU");
    check(ggml_backend_dev_type(dev1) == GGML_BACKEND_DEVICE_TYPE_GPU, "dev1 type must be GPU");

    ggml_backend_buffer_type_t buft0 = ggml_backend_dev_buffer_type(dev0);
    ggml_backend_buffer_type_t buft1 = ggml_backend_dev_buffer_type(dev1);
    check(std::strcmp(ggml_backend_buft_name(buft0), "LiteNPU0") == 0, "buft0 name mismatch");
    check(std::strcmp(ggml_backend_buft_name(buft1), "LiteNPU1") == 0, "buft1 name mismatch");
    check(buft0 != buft1, "buft0 and buft1 must be distinct");

    /* Cross-device buffer ownership isolation + Host CPU buffer support (zero FP32 PCIe copies). */
    check(ggml_backend_dev_supports_buft(dev0, buft0), "dev0 must support buft0");
    check(!ggml_backend_dev_supports_buft(dev0, buft1), "dev0 must NOT support buft1");
    check(ggml_backend_dev_supports_buft(dev1, buft1), "dev1 must support buft1");
    check(!ggml_backend_dev_supports_buft(dev1, buft0), "dev1 must NOT support buft0");
    check(ggml_backend_dev_supports_buft(dev0, ggml_backend_cpu_buffer_type()),
          "dev0 must support Host CPU buft for zero-copy FP32 activations");
    check(!ggml_backend_buft_is_host(buft0), "LiteNPU0 buft must keep is_host()==false for -ngl");

    /* Dynamic memory query. */
    size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
    ggml_backend_dev_memory(dev0, &free0, &total0);
    ggml_backend_dev_memory(dev1, &free1, &total1);
    check(total0 > 0 && free0 > 0 && free0 <= total0, "invalid dev0 memory");
    check(total1 > 0 && free1 > 0 && free1 <= total1, "invalid dev1 memory");

    /* Raw Host-RAM-backed buffer set_tensor / get_tensor / cpy_tensor round-trip on LiteNPU0
     * must consume ZERO bytes of device VRAM! */
    {
        size_t vram_free_before = 0, vram_total_before = 0;
        ggml_backend_dev_memory(dev0, &vram_free_before, &vram_total_before);

        struct ggml_init_params p = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        struct ggml_context * c = ggml_init(p);
        struct ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_F32, 262144); /* 1 MiB */
        struct ggml_tensor * b = ggml_new_tensor_1d(c, GGML_TYPE_F32, 262144); /* 1 MiB */
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c, buft0);
        check(buf != nullptr, "raw buffer alloc failed");
        const auto src_vals = make_deterministic_f32(262144, 99u, 2.0f);
        ggml_backend_tensor_set(a, src_vals.data(), 0, src_vals.size() * sizeof(float));
        ggml_backend_tensor_copy(a, b);
        std::vector<float> dst_vals(262144, 0.0f);
        ggml_backend_tensor_get(b, dst_vals.data(), 0, dst_vals.size() * sizeof(float));
        for (size_t i = 0; i < src_vals.size(); ++i) {
            check(src_vals[i] == dst_vals[i], "raw buffer cpy/get mismatch");
        }

        size_t vram_free_after = 0, vram_total_after = 0;
        ggml_backend_dev_memory(dev0, &vram_free_after, &vram_total_after);
        check(vram_free_after == vram_free_before,
              "raw FP32 buffer on LiteNPU0 must consume 0 bytes of device VRAM");

        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }

    ggml_backend_t b0 = ggml_backend_dev_init(dev0, nullptr);
    ggml_backend_t b1 = ggml_backend_dev_init(dev1, nullptr);
    check(b0 != nullptr && b1 != nullptr, "failed to init LiteNPU0/LiteNPU1 backends");

    /* Concurrent execution on LiteNPU0 and LiteNPU1 with distinct weights/inputs. */
    const int64_t K = 256;
    const int64_t N = 128;
    const int64_t M = 8;
    const auto w0_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 101u, 0.5f);
    const auto w1_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 202u, 0.5f);
    const auto x0_f32 = make_deterministic_f32(static_cast<size_t>(K * M), 303u, 1.0f);
    const auto x1_f32 = make_deterministic_f32(static_cast<size_t>(K * M), 404u, 1.0f);
    const auto w0_q = quantize_weights(GGML_TYPE_Q4_K, w0_f32, N, K);
    const auto w1_q = quantize_weights(GGML_TYPE_Q8_0, w1_f32, N, K);

    const auto ref0 = run_cpu_mul_mat(cpu_backend, GGML_TYPE_Q4_K, K, N, M, w0_q, x0_f32);
    const auto ref1 = run_cpu_mul_mat(cpu_backend, GGML_TYPE_Q8_0, K, N, M, w1_q, x1_f32);

    std::vector<float> out0;
    std::vector<float> out1;
    std::thread t0([&]() {
        out0 = run_npu_mul_mat(dev0, b0, cpu_backend, GGML_TYPE_Q4_K, K, N, M, w0_q, x0_f32, false);
    });
    std::thread t1([&]() {
        out1 = run_npu_mul_mat(dev1, b1, cpu_backend, GGML_TYPE_Q8_0, K, N, M, w1_q, x1_f32, true);
    });
    t0.join();
    t1.join();

    const auto m0 = compare_f32(out0, ref0);
    const auto m1 = compare_f32(out1, ref1);
    std::printf("MULTI dev0 Q4_K cos=%.6f rel_rmse=%.5f | dev1 Q8_0 cos=%.6f rel_rmse=%.5f\n",
                m0.cosine, m0.rel_rmse, m1.cosine, m1.rel_rmse);
    check(m0.cosine > 0.999, "dev0 Q4_K cosine too low");
    check(m1.cosine > 0.999, "dev1 Q8_0 cosine too low");

    /* Zero-extra-weight-VRAM M-tier shared-weight verification on LiteNPU0.
     * Use a 1 MiB W4 weight (K=2048, N=1024): 3 unshared sibling tiers (M=8,16,32)
     * would consume >= 3 MiB extra VRAM, whereas shared-weight borrowing allocates
     * 0 bytes of extra weight VRAM (only tiny activation I/O scratchpad). */
    {
        const int64_t SK = 2048;
        const int64_t SN = 1024;
        const auto sw_f32 = make_deterministic_f32(static_cast<size_t>(SK * SN), 606u, 0.25f);
        const auto sw_q = quantize_weights(GGML_TYPE_Q4_K, sw_f32, SN, SK);
        const size_t packed_w4_bytes = static_cast<size_t>(SK * SN / 2);

        struct ggml_init_params wp = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        struct ggml_context * wc = ggml_init(wp);
        struct ggml_tensor * w = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, SK, SN);
        ggml_set_name(w, "blk.1.ffn_gate.weight");
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft0);
        check(wb != nullptr, "shared-tier weight alloc failed");
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, sw_q.data(), 0, sw_q.size());

        auto run_tier = [&](int64_t m_cur) {
            struct ggml_init_params ip = {
                ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true
            };
            struct ggml_context * ic = ggml_init(ip);
            struct ggml_tensor * x = ggml_new_tensor_2d(ic, GGML_TYPE_F32, SK, m_cur);
            struct ggml_tensor * y = ggml_mul_mat(ic, w, x);
            ggml_backend_buffer_t ib = ggml_backend_alloc_ctx_tensors(ic, cpu_backend);
            const auto xm = make_deterministic_f32(static_cast<size_t>(SK * m_cur), 500u + static_cast<uint32_t>(m_cur), 1.0f);
            ggml_backend_tensor_set(x, xm.data(), 0, xm.size() * sizeof(float));
            struct ggml_cgraph * gf = ggml_new_graph(ic);
            ggml_build_forward_expand(gf, y);
            check(ggml_backend_graph_compute(b0, gf) == GGML_STATUS_SUCCESS, "shared-tier compute failed");
            std::vector<float> ym(static_cast<size_t>(m_cur * SN), 0.0f);
            ggml_backend_tensor_get(y, ym.data(), 0, ym.size() * sizeof(float));
            const auto rm = run_cpu_mul_mat(cpu_backend, GGML_TYPE_Q4_K, SK, SN, m_cur, sw_q, xm);
            const auto mm = compare_f32(ym, rm);
            check(mm.cosine > 0.999, "shared-tier cosine too low for M=" + std::to_string(m_cur));
            ggml_backend_buffer_free(ib);
            ggml_free(ic);
        };

        run_tier(1);
        size_t free_m1 = 0, total_m1 = 0;
        ggml_backend_dev_memory(dev0, &free_m1, &total_m1);

        run_tier(8);
        run_tier(16);
        run_tier(32);
        size_t free_m32 = 0, total_m32 = 0;
        ggml_backend_dev_memory(dev0, &free_m32, &total_m32);

        const size_t delta_bytes = (free_m1 >= free_m32) ? (free_m1 - free_m32) : 0u;
        std::printf("SHARED_TIERS packed_w4=%zu delta_m8_m16_m32=%zu free_m1=%zu free_m32=%zu total=%zu\n",
                    packed_w4_bytes, delta_bytes, free_m1, free_m32, total_m32);
        /* 3 sibling tiers only add activation I/O scratchpads (~344 KiB), strictly < 1x weight BO (1 MiB). */
        check(delta_bytes < packed_w4_bytes,
              "M-tier sibling plans appear to duplicate weight BO VRAM");

        ggml_backend_buffer_free(wb);
        ggml_free(wc);
    }

    ggml_backend_free(b0);
    ggml_backend_free(b1);
}

static void mode_accuracy(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    check(ggml_backend_reg_dev_count(npu_reg) >= 1u, "expected >= 1 LiteNPU device");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "failed to init LiteNPU0 backend");

    const int64_t K = 256;
    const int64_t N = 128;
    const enum ggml_type types[] = {
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
    };
    const int64_t ms[] = { 1, 4, 8, 17, 32, 128, 256 };

    const auto w_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 1337u, 0.4f);

    for (enum ggml_type qtype : types) {
        const auto w_q = quantize_weights(qtype, w_f32, N, K);
        for (int64_t M : ms) {
            const auto x_f32 = make_deterministic_f32(
                static_cast<size_t>(K * M), 7000u + static_cast<uint32_t>(M) * 31u + static_cast<uint32_t>(qtype), 1.0f);
            const auto ref = run_cpu_mul_mat(cpu_backend, qtype, K, N, M, w_q, x_f32);
            const auto got = run_npu_mul_mat(dev, npu_backend, cpu_backend, qtype, K, N, M, w_q, x_f32, (M == 8));
            const auto met = compare_f32(got, ref);
            std::printf("ACC type=%-4s M=%2lld cos=%.6f rel_rmse=%.5f max_abs=%.5f\n",
                        ggml_type_name(qtype), static_cast<long long>(M), met.cosine, met.rel_rmse, met.max_abs);
            check(met.cosine > 0.999, std::string("cosine < 0.999 for ") + ggml_type_name(qtype) + " M=" + std::to_string(M));
            check(met.rel_rmse < 0.05, std::string("rel_rmse >= 0.05 for ") + ggml_type_name(qtype) + " M=" + std::to_string(M));
        }
    }

    /* Hybrid ggml_backend_sched test: MUL_MAT on LiteNPU0 followed by SCALE on CPU. */
    {
        struct ggml_init_params wp = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        struct ggml_context * wc = ggml_init(wp);
        struct ggml_tensor * w = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, K, N);
        ggml_set_name(w, "blk.0.ffn_up.weight");
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, ggml_backend_dev_buffer_type(dev));
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const auto w_q = quantize_weights(GGML_TYPE_Q4_K, w_f32, N, K);
        ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());

        ggml_backend_t backends[2] = { npu_backend, cpu_backend };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        check(sched != nullptr, "ggml_backend_sched_new failed");

        const int64_t M = 4;
        struct ggml_init_params gp = { ggml_tensor_overhead() * 24 + ggml_graph_overhead() + 4096, nullptr, true };
        struct ggml_context * gc = ggml_init(gp);
        struct ggml_tensor * x_in = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K, M);
        /* Mirror Transformer flow: CPU activation op -> NPU MUL_MAT -> CPU op.
         * Because dev_supports_buft(CPU) == true, x_act stays on Host CPU with zero copy! */
        struct ggml_tensor * x_act = ggml_scale(gc, x_in, 1.0f);
        struct ggml_tensor * mm = ggml_mul_mat(gc, w, x_act);
        struct ggml_tensor * out = ggml_scale(gc, mm, 0.5f);

        struct ggml_cgraph * gf = ggml_new_graph(gc);
        ggml_build_forward_expand(gf, out);
        check(ggml_backend_sched_alloc_graph(sched, gf), "sched_alloc_graph failed");
        check(ggml_backend_sched_get_tensor_backend(sched, x_act) == cpu_backend,
              "sched should assign upstream SCALE to CPU");
        check(ggml_backend_sched_get_tensor_backend(sched, mm) == npu_backend,
              "sched should assign MUL_MAT to LiteNPU0");
        check(ggml_backend_sched_get_tensor_backend(sched, out) == cpu_backend,
              "sched should assign downstream SCALE to CPU");
        check(x_act->buffer != nullptr && ggml_backend_buffer_is_host(x_act->buffer),
              "sched should keep CPU-produced activation x_act directly in Host CPU buffer");

        const auto x_f32 = make_deterministic_f32(static_cast<size_t>(K * M), 9001u, 1.0f);
        ggml_backend_tensor_set(x_in, x_f32.data(), 0, x_f32.size() * sizeof(float));
        check(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
              "sched_graph_compute failed");

        std::vector<float> got(static_cast<size_t>(M * N), 0.0f);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        auto ref = run_cpu_mul_mat(cpu_backend, GGML_TYPE_Q4_K, K, N, M, w_q, x_f32);
        for (float & v : ref) {
            v *= 0.5f;
        }
        const auto met = compare_f32(got, ref);
        std::printf("SCHED hybrid MUL_MAT(NPU)+SCALE(CPU) cos=%.6f rel_rmse=%.5f\n",
                    met.cosine, met.rel_rmse);
        check(met.cosine > 0.999, "hybrid sched cosine too low");

        ggml_backend_sched_free(sched);
        ggml_free(gc);
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
    }

    ggml_backend_free(npu_backend);
}

static void mode_boundary(ggml_backend_reg_t npu_reg) {
    check(ggml_backend_reg_dev_count(npu_reg) >= 2u, "boundary mode expects 2 devices");
    ggml_backend_dev_t dev0 = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_dev_t dev1 = ggml_backend_reg_dev_get(npu_reg, 1);
    ggml_backend_buffer_type_t buft0 = ggml_backend_dev_buffer_type(dev0);
    ggml_backend_buffer_type_t buft1 = ggml_backend_dev_buffer_type(dev1);

    /* Size-0 dummy buffer matches llama-model-loader.cpp::weight_buft_supported(). */
    ggml_backend_buffer_t dummy0 = ggml_backend_buft_alloc_buffer(buft0, 0);
    ggml_backend_buffer_t dummy1 = ggml_backend_buft_alloc_buffer(buft1, 0);
    check(dummy0 != nullptr && dummy1 != nullptr, "size-0 dummy buffer alloc failed");

    auto check_support = [&](enum ggml_type wtype, const char * wname, int64_t K, int64_t N, int64_t ne2,
                             ggml_backend_buffer_t wbuf) -> bool {
        struct ggml_init_params p = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        struct ggml_context * c = ggml_init(p);
        struct ggml_tensor * w = ggml_new_tensor_3d(c, wtype, K, N, ne2);
        if (wname != nullptr) {
            ggml_set_name(w, wname);
        }
        w->buffer = wbuf;
        struct ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, 1, ne2);
        struct ggml_tensor * y = ggml_mul_mat(c, w, x);
        const bool ok = ggml_backend_dev_supports_op(dev0, y);
        ggml_free(c);
        return ok;
    };

    /* Valid normal weight. */
    check(check_support(GGML_TYPE_Q4_K, "blk.0.attn_q.weight", 256, 128, 1, dummy0),
          "normal Q4_K weight should be supported");
    /* Cross-device weight must be rejected by dev0. */
    check(!check_support(GGML_TYPE_Q4_K, "blk.0.attn_q.weight", 256, 128, 1, dummy1),
          "dev1 weight must NOT be supported by dev0");
    /* Rare/unsupported weight types. */
    check(!check_support(GGML_TYPE_F16, "blk.0.attn_q.weight", 256, 128, 1, dummy0), "F16 must return false");
    check(!check_support(GGML_TYPE_F32, "blk.0.attn_q.weight", 256, 128, 1, dummy0), "F32 must return false");
    check(!check_support(GGML_TYPE_BF16, "blk.0.attn_q.weight", 256, 128, 1, dummy0), "BF16 must return false");
    check(!check_support(GGML_TYPE_Q5_K, "blk.0.attn_q.weight", 256, 128, 1, dummy0), "Q5_K must return false");
    /* 3D batched matmul must return false. */
    check(!check_support(GGML_TYPE_Q4_K, "blk.0.attn_q.weight", 256, 128, 2, dummy0), "3D BMM must return false");
    /* Host-pinned resident boundary names. */
    check(!check_support(GGML_TYPE_Q4_K, "token_embd.weight", 256, 128, 1, dummy0),
          "token_embd must stay on host");
    check(!check_support(GGML_TYPE_Q4_K, "blk.0.ffn_gate_inp.weight", 256, 128, 1, dummy0),
          "ffn_gate_inp router must stay on host");

    const char * lm_override = std::getenv("LITENPU_GGML_OFFLOAD_LM_HEAD");
    const bool expect_lm_head = (lm_override != nullptr && lm_override[0] == '1');
    check(check_support(GGML_TYPE_Q4_K, "output.weight", 256, 128, 1, dummy0) == expect_lm_head,
          "output.weight offload policy mismatch");

    /* BUG-7 regression: ggml_view_tensor() of a CPU / foreign-device / host-pinned weight
     * with view->buffer == nullptr must unwrap view_src before deciding support. */
    {
        ggml_backend_buffer_t dummy_cpu = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 0);
        check(dummy_cpu != nullptr, "cpu dummy buffer alloc failed");

        struct ggml_init_params p = { ggml_tensor_overhead() * 32 + 2048, nullptr, true };
        struct ggml_context * c = ggml_init(p);
        struct ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 1);

        /* View of CPU weight with view->buffer == nullptr must be REJECTED. */
        struct ggml_tensor * w_cpu = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, 256, 128);
        ggml_set_name(w_cpu, "blk.0.attn_q.weight");
        w_cpu->buffer = dummy_cpu;
        struct ggml_tensor * v_cpu = ggml_view_2d(c, w_cpu, 256, 128, w_cpu->nb[1], 0);
        v_cpu->buffer = nullptr;
        check(!ggml_backend_dev_supports_op(dev0, ggml_mul_mat(c, v_cpu, x)),
              "BUG-7: view of CPU weight (view->buffer==nullptr) must be rejected");

        /* View of dev1 weight with view->buffer == nullptr must be REJECTED by dev0. */
        struct ggml_tensor * w_dev1 = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, 256, 128);
        ggml_set_name(w_dev1, "blk.0.attn_k.weight");
        w_dev1->buffer = dummy1;
        struct ggml_tensor * v_dev1 = ggml_view_2d(c, w_dev1, 256, 128, w_dev1->nb[1], 0);
        v_dev1->buffer = nullptr;
        check(!ggml_backend_dev_supports_op(dev0, ggml_mul_mat(c, v_dev1, x)),
              "BUG-7: view of dev1 weight (view->buffer==nullptr) must be rejected by dev0");

        /* View of dev0 weight with view->buffer == nullptr must be ACCEPTED by dev0. */
        struct ggml_tensor * w_dev0 = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, 256, 128);
        ggml_set_name(w_dev0, "blk.0.attn_v.weight");
        w_dev0->buffer = dummy0;
        struct ggml_tensor * v_dev0 = ggml_view_2d(c, w_dev0, 256, 128, w_dev0->nb[1], 0);
        v_dev0->buffer = nullptr;
        check(ggml_backend_dev_supports_op(dev0, ggml_mul_mat(c, v_dev0, x)),
              "BUG-7: view of dev0 weight should be accepted by dev0");

        /* View of host-pinned token_embd.weight must be REJECTED even if view name is cleared. */
        struct ggml_tensor * w_emb = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, 256, 128);
        ggml_set_name(w_emb, "token_embd.weight");
        w_emb->buffer = dummy0;
        struct ggml_tensor * v_emb = ggml_view_2d(c, w_emb, 256, 128, w_emb->nb[1], 0);
        v_emb->buffer = nullptr;
        ggml_set_name(v_emb, "");
        check(!ggml_backend_dev_supports_op(dev0, ggml_mul_mat(c, v_emb, x)),
              "BUG-7: view of host-pinned token_embd.weight must be rejected");

        ggml_free(c);
        ggml_backend_buffer_free(dummy_cpu);
    }

    ggml_backend_buffer_free(dummy0);
    ggml_backend_buffer_free(dummy1);
    std::printf("BOUNDARY OK (lm_head_override=%d)\n", expect_lm_head ? 1 : 0);
}

static void mode_live_smoke(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    const size_t n_dev = ggml_backend_reg_dev_count(npu_reg);
    check(n_dev >= 1u, "live_smoke expected >= 1 LiteNPU device from auto-discovery");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    check(std::strcmp(ggml_backend_dev_name(dev), "LiteNPU0") == 0, "live dev0 name mismatch");

    size_t mem_free = 0, mem_total = 0;
    ggml_backend_dev_memory(dev, &mem_free, &mem_total);
    std::printf("LIVE dev=%s desc=\"%s\" mem_free=%zu mem_total=%zu\n",
                ggml_backend_dev_name(dev),
                ggml_backend_dev_description(dev),
                mem_free, mem_total);
    check(mem_total > 0 && mem_free > 0, "live device memory must be > 0");

    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "failed to init live LiteNPU0 backend");

    const int64_t K = 256;
    const int64_t N = 128;
    const enum ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    const int64_t ms[] = { 1, 16 };
    const auto w_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 4242u, 0.4f);

    for (enum ggml_type qtype : types) {
        const auto w_q = quantize_weights(qtype, w_f32, N, K);
        for (int64_t M : ms) {
            const auto x_f32 = make_deterministic_f32(
                static_cast<size_t>(K * M), 8800u + static_cast<uint32_t>(M), 1.0f);
            const auto ref = run_cpu_mul_mat(cpu_backend, qtype, K, N, M, w_q, x_f32);
            const auto got = run_npu_mul_mat(dev, npu_backend, cpu_backend, qtype, K, N, M, w_q, x_f32, false);
            const auto met = compare_f32(got, ref);
            std::printf("LIVE type=%-4s M=%2lld cos=%.6f rel_rmse=%.5f max_abs=%.5f\n",
                        ggml_type_name(qtype), static_cast<long long>(M), met.cosine, met.rel_rmse, met.max_abs);
            check(met.cosine > 0.999, std::string("live cosine < 0.999 for ") + ggml_type_name(qtype));
            check(met.rel_rmse < 0.05, std::string("live rel_rmse >= 0.05 for ") + ggml_type_name(qtype));
        }
    }

    ggml_backend_free(npu_backend);
}

static void mode_oom_safety(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    check(ggml_backend_reg_dev_count(npu_reg) >= 1u, "oom_safety expected >= 1 LiteNPU device");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "oom_safety failed to init backend");

    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    check(total_b > 0 && free_b <= total_b, "oom_safety invalid memory info");

    /* 1. Oversized buffer (> total VRAM) must be cleanly rejected with nullptr. */
    ggml_backend_buffer_t huge_buf = ggml_backend_buft_alloc_buffer(buft, total_b + 4096u);
    check(huge_buf == nullptr, "oom_safety: alloc_buffer(> total VRAM) must return nullptr");

    /* 2. Small-VRAM overflow during set_tensor() must latch weight_load_failed and cause
     * graph_compute() to return GGML_STATUS_ALLOC_FAILED cleanly. */
    const int64_t K = 2048, N = 2048; /* ~2.25 MiB Q4_K each -> 2 tensors > 4 MiB VRAM */
    const auto w_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 707u, 0.25f);
    const auto w_q = quantize_weights(GGML_TYPE_Q4_K, w_f32, N, K);

    struct ggml_init_params wp = { ggml_tensor_overhead() * 16 + 2048, nullptr, true };
    struct ggml_context * wc = ggml_init(wp);
    struct ggml_tensor * w0 = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, K, N);
    struct ggml_tensor * w1 = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, K, N);
    ggml_set_name(w0, "blk.0.ffn_gate.weight");
    ggml_set_name(w1, "blk.1.ffn_gate.weight");
    /* Put each weight in its own buffer so alloc_buffer succeeds for w0, and w1 tests OOM. */
    ggml_backend_buffer_t wb0 = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(w0) + 4096u);
    check(wb0 != nullptr, "oom_safety: first 2 MiB weight buffer should allocate");
    w0->buffer = wb0;
    w0->data   = ggml_backend_buffer_get_base(wb0);
    ggml_backend_buffer_set_usage(wb0, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w0, w_q.data(), 0, w_q.size());

    /* Second weight buffer either fails at alloc_buffer (free < size) OR at set_tensor -> ALLOC_FAILED. */
    ggml_backend_buffer_t wb1 = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(w1) + 4096u);
    if (wb1 != nullptr) {
        w1->buffer = wb1;
        w1->data   = ggml_backend_buffer_get_base(wb1);
        ggml_backend_buffer_set_usage(wb1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w1, w_q.data(), 0, w_q.size());

        struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true };
        struct ggml_context * gc = ggml_init(gp);
        struct ggml_tensor * x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K, 1);
        struct ggml_tensor * y = ggml_mul_mat(gc, w1, x);
        ggml_backend_buffer_t ib = ggml_backend_alloc_ctx_tensors(gc, cpu_backend);
        struct ggml_cgraph * gf = ggml_new_graph(gc);
        ggml_build_forward_expand(gf, y);
        const enum ggml_status st = ggml_backend_graph_compute(npu_backend, gf);
        check(st == GGML_STATUS_ALLOC_FAILED,
              "oom_safety: graph_compute must return GGML_STATUS_ALLOC_FAILED after weight OOM");
        ggml_backend_buffer_free(ib);
        ggml_free(gc);
        ggml_backend_buffer_free(wb1);
    }

    ggml_backend_buffer_free(wb0);
    ggml_free(wc);
    ggml_backend_free(npu_backend);
    std::printf("OOM_SAFETY OK\n");
}

static void mode_donor_oom_evict(ggml_backend_reg_t npu_reg, ggml_backend_t cpu_backend) {
    /* Tight-VRAM donor creation OOM eviction retry regression:
     * Populate LRU with high-M borrower templates for shape A so remaining free VRAM is
     * strictly smaller than shape B's M=1 donor dummy weight BO, then run shape B at M=1
     * (decode). acquire_template() must evict shape A's non-donor templates and retry once. */
    check(ggml_backend_reg_dev_count(npu_reg) >= 1u, "donor_oom_evict expected >= 1 LiteNPU device");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
    check(npu_backend != nullptr, "donor_oom_evict failed to init backend");

    const int64_t KA = 256,  NA = 1024;
    const int64_t KB = 1024, NB = 2048;
    const auto wa_f32 = make_deterministic_f32(static_cast<size_t>(KA * NA), 6101u, 0.3f);
    const auto wb_f32 = make_deterministic_f32(static_cast<size_t>(KB * NB), 6102u, 0.3f);
    const auto wa_q = quantize_weights(GGML_TYPE_Q4_K, wa_f32, NA, KA);
    const auto wb_q = quantize_weights(GGML_TYPE_Q4_K, wb_f32, NB, KB);

    struct ggml_init_params wp = { ggml_tensor_overhead() * 16 + 2048, nullptr, true };
    struct ggml_context * wc = ggml_init(wp);
    struct ggml_tensor * wa = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, KA, NA);
    struct ggml_tensor * wb = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, KB, NB);
    ggml_set_name(wa, "blk.0.attn_q.weight");
    ggml_set_name(wb, "blk.0.ffn_gate.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft);
    check(wbuf != nullptr, "donor_oom_evict weight alloc failed");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(wa, wa_q.data(), 0, wa_q.size());
    ggml_backend_tensor_set(wb, wb_q.data(), 0, wb_q.size());

    /* Populate shape A's non-donor borrower templates across high M-tiers until free VRAM
     * drops below shape B's packed weight size (~576 KiB). */
    const int64_t prefill_ms[] = { 64, 128, 256 };
    for (int64_t m_cur : prefill_ms) {
        struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true };
        struct ggml_context * gc = ggml_init(gp);
        struct ggml_tensor * x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, KA, m_cur);
        struct ggml_tensor * y = ggml_mul_mat(gc, wa, x);
        ggml_backend_buffer_t ib = ggml_backend_alloc_ctx_tensors(gc, cpu_backend);
        const auto xm = make_deterministic_f32(static_cast<size_t>(KA * m_cur), 6200u + static_cast<uint32_t>(m_cur), 1.0f);
        ggml_backend_tensor_set(x, xm.data(), 0, xm.size() * sizeof(float));
        struct ggml_cgraph * gf = ggml_new_graph(gc);
        ggml_build_forward_expand(gf, y);
        check(ggml_backend_graph_compute(npu_backend, gf) == GGML_STATUS_SUCCESS,
              "donor_oom_evict shape A prefill compute failed");
        ggml_backend_buffer_free(ib);
        ggml_free(gc);
    }

    size_t free_before = 0, total_before = 0;
    ggml_backend_dev_memory(dev, &free_before, &total_before);
    const size_t wb_min_packed = static_cast<size_t>(KB * NB / 2);
    std::printf("DONOR_OOM_EVICT before_wb free=%zu total=%zu wb_min_packed=%zu\n",
                free_before, total_before, wb_min_packed);
    check(free_before < wb_min_packed,
          "donor_oom_evict setup must leave free VRAM < shape B donor weight size");

    /* Now run brand-new shape B at M=1 (decode): must evict shape A borrowers & succeed. */
    {
        struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true };
        struct ggml_context * gc = ggml_init(gp);
        struct ggml_tensor * x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, KB, 1);
        struct ggml_tensor * y = ggml_mul_mat(gc, wb, x);
        ggml_backend_buffer_t ib = ggml_backend_alloc_ctx_tensors(gc, cpu_backend);
        const auto xb = make_deterministic_f32(static_cast<size_t>(KB), 6301u, 1.0f);
        ggml_backend_tensor_set(x, xb.data(), 0, xb.size() * sizeof(float));
        struct ggml_cgraph * gf = ggml_new_graph(gc);
        ggml_build_forward_expand(gf, y);
        check(ggml_backend_graph_compute(npu_backend, gf) == GGML_STATUS_SUCCESS,
              "donor_oom_evict shape B M=1 decode must succeed after evicting stale borrowers");
        std::vector<float> got(static_cast<size_t>(NB), 0.0f);
        ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
        const auto ref = run_cpu_mul_mat(cpu_backend, GGML_TYPE_Q4_K, KB, NB, 1, wb_q, xb);
        const auto met = compare_f32(got, ref);
        std::printf("DONOR_OOM_EVICT wb M=1 cos=%.6f rel_rmse=%.5f\n", met.cosine, met.rel_rmse);
        check(met.cosine > 0.999, "donor_oom_evict shape B cosine < 0.999");
        ggml_backend_buffer_free(ib);
        ggml_free(gc);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wc);
    ggml_backend_free(npu_backend);
    std::printf("DONOR_OOM_EVICT OK\n");
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <mode> <cpu_so> <litenpu_so>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const char * cpu_so = argv[2];
    const char * npu_so = argv[3];

    ggml_backend_reg_t cpu_reg = ggml_backend_load(cpu_so);
    check(cpu_reg != nullptr, std::string("ggml_backend_load failed for ") + cpu_so);
    ggml_backend_reg_t npu_reg = ggml_backend_load(npu_so);
    check(npu_reg != nullptr, std::string("ggml_backend_load failed for ") + npu_so);
    check(std::strcmp(ggml_backend_reg_name(npu_reg), "LiteNPU") == 0, "reg name must be LiteNPU");

    ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu_backend != nullptr, "failed to init CPU reference backend");

    if (mode == "multi_device") {
        mode_multi_device(npu_reg, cpu_backend);
    } else if (mode == "accuracy") {
        mode_accuracy(npu_reg, cpu_backend);
    } else if (mode == "boundary") {
        mode_boundary(npu_reg);
    } else if (mode == "live_smoke") {
        mode_live_smoke(npu_reg, cpu_backend);
    } else if (mode == "oom_safety") {
        mode_oom_safety(npu_reg, cpu_backend);
    } else if (mode == "donor_oom_evict") {
        mode_donor_oom_evict(npu_reg, cpu_backend);
    } else if (mode == "legacy_int8") {
        check(ggml_backend_reg_dev_count(npu_reg) >= 1u, "legacy_int8 expected >= 1 LiteNPU device");
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
        ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
        check(npu_backend != nullptr, "failed to init LiteNPU0 for legacy_int8");
        const int64_t K = 256, N = 128, M = 8;
        const auto w_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 9091u, 0.4f);
        const auto x_f32 = make_deterministic_f32(static_cast<size_t>(K * M), 9092u, 1.0f);
        for (enum ggml_type qtype : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
            const auto w_q = quantize_weights(qtype, w_f32, N, K);
            const auto ref = run_cpu_mul_mat(cpu_backend, qtype, K, N, M, w_q, x_f32);
            const auto got = run_npu_mul_mat(dev, npu_backend, cpu_backend, qtype, K, N, M, w_q, x_f32, false);
            const auto met = compare_f32(got, ref);
            bool has_neg = false, has_pos = false;
            for (float v : got) {
                if (v < -0.1f) has_neg = true;
                if (v > 0.1f)  has_pos = true;
            }
            std::printf("LEGACY_INT8 type=%-4s cos=%.6f neg=%d pos=%d\n",
                        ggml_type_name(qtype), met.cosine, has_neg ? 1 : 0, has_pos ? 1 : 0);
            check(has_neg && has_pos, "BUG-9: legacy INT8 fallback must produce finite signed outputs");
            check(met.cosine > 0.95, "BUG-9: legacy INT8 fallback cosine too low");
        }
        ggml_backend_free(npu_backend);
    } else if (mode == "tier_stepdown") {
        /* P0 regression: large M=512 x N=8192 shape exceeds LP_MAX_TEMPLATE_BYTES (1024 descs)
         * at M=512 on 2 cores (N_shard=4096) and must cleanly step down tier_m and cache the
         * per-shape cap without failing with LITENPU_ERR_BOUNDS. */
        check(ggml_backend_reg_dev_count(npu_reg) >= 1u, "tier_stepdown expected >= 1 LiteNPU device");
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(npu_reg, 0);
        ggml_backend_t npu_backend = ggml_backend_dev_init(dev, nullptr);
        check(npu_backend != nullptr, "failed to init LiteNPU0 for tier_stepdown");

        const int64_t K = 256, N = 8192, M = 512;
        const auto w_f32 = make_deterministic_f32(static_cast<size_t>(K * N), 51201u, 0.25f);
        const auto w_q = quantize_weights(GGML_TYPE_Q4_K, w_f32, N, K);

        struct ggml_init_params wp = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        struct ggml_context * wc = ggml_init(wp);
        struct ggml_tensor * w = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, K, N);
        ggml_set_name(w, "blk.0.ffn_gate.weight");
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, ggml_backend_dev_buffer_type(dev));
        check(wb != nullptr, "tier_stepdown weight buffer alloc failed");
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());

        /* Run twice on the same weight: first call learns per-shape max_tier_m cap,
         * second call reuses the cached cap directly. */
        for (int iter = 0; iter < 2; ++iter) {
            const auto x_f32 = make_deterministic_f32(
                static_cast<size_t>(K * M), 51210u + static_cast<uint32_t>(iter), 1.0f);
            struct ggml_init_params gp = {
                ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true
            };
            struct ggml_context * gc = ggml_init(gp);
            struct ggml_tensor * x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K, M);
            struct ggml_tensor * y = ggml_mul_mat(gc, w, x);
            ggml_backend_buffer_t ib = ggml_backend_alloc_ctx_tensors(gc, cpu_backend);
            check(ib != nullptr, "tier_stepdown io buffer alloc failed");
            ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));

            struct ggml_cgraph * gf = ggml_new_graph(gc);
            ggml_build_forward_expand(gf, y);
            check(ggml_backend_graph_compute(npu_backend, gf) == GGML_STATUS_SUCCESS,
                  "tier_stepdown graph_compute failed");

            std::vector<float> got(static_cast<size_t>(M * N), 0.0f);
            ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));

            if (iter == 0) {
                const auto ref = run_cpu_mul_mat(cpu_backend, GGML_TYPE_Q4_K, K, N, M, w_q, x_f32);
                const auto met = compare_f32(got, ref);
                std::printf("TIER_STEPDOWN iter=%d M=%lld K=%lld N=%lld cos=%.6f rel_rmse=%.5f\n",
                            iter, static_cast<long long>(M), static_cast<long long>(K),
                            static_cast<long long>(N), met.cosine, met.rel_rmse);
                check(met.cosine > 0.999, "tier_stepdown cosine < 0.999");
                check(met.rel_rmse < 0.05, "tier_stepdown rel_rmse >= 0.05");
            } else {
                std::printf("TIER_STEPDOWN iter=%d OK\n", iter);
            }

            ggml_backend_buffer_free(ib);
            ggml_free(gc);
        }

        ggml_backend_buffer_free(wb);
        ggml_free(wc);
        ggml_backend_free(npu_backend);
    } else {
        die("unknown mode: " + mode);
    }

    ggml_backend_free(cpu_backend);
    ggml_backend_unload(npu_reg);
    ggml_backend_unload(cpu_reg);
    return 0;
}
'''


def _run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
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
    src = HARNESS_DIR / "harness.cpp"
    exe = HARNESS_DIR / "harness"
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
    return _run([
        str(exe),
        mode,
        str(LLAMA_BIN_DIR / "libggml-cpu.so"),
        str(plugin_so),
    ], env=env)


class TestGgmlLiteNPUStage1(unittest.TestCase):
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
            self.assertIn("liblitenpu.so", needed, f"liblitenpu.so missing from NEEDED of {so_path}")
            for lib in needed:
                self.assertNotIn("onnxruntime", lib.lower(), f"Forbidden ORT dependency in {so_path}: {lib}")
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
            nm_out = _run(["nm", "-D", "--defined-only", str(so_path)]).stdout
            self.assertIn("ggml_backend_init", nm_out)
            self.assertIn("ggml_backend_litenpu_reg", nm_out)

    def test_source_hygiene(self) -> None:
        ggml_dir = REPO_ROOT / "adapters" / "ggml"
        files = sorted(p for p in ggml_dir.iterdir() if p.is_file())
        self.assertGreaterEqual(len(files), 7)
        abs_path_re = re.compile(r"/(?:root|home|Users)/[A-Za-z0-9_./-]+")
        forbidden_inc_re = re.compile(
            r'^\s*#\s*include\s*[<"](?:[^">]*(?:litenpu_monitor\.h|driver/include/internal/|driver/kernel/|compiler/|core/))',
            re.MULTILINE,
        )
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                abs_path_re.search(text),
                f"Hardcoded absolute path found in {path.name}",
            )
            self.assertIsNone(
                forbidden_inc_re.search(text),
                f"Forbidden #include found in {path.name}",
            )

    def test_multi_device_enumeration_and_isolation_mock(self) -> None:
        proc = _run_harness(
            self.harness_exe,
            "multi_device",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2,mock://2",
                "LITENPU_DEVICE_URI": None,
            },
        )
        self.assertIn("MULTI dev0 Q4_K", proc.stdout)
        self.assertIn("SHARED_TIERS", proc.stdout)

    def test_mul_mat_accuracy_mock_2core_and_1core(self) -> None:
        for uri in ("mock://2", "mock://1"):
            with self.subTest(uri=uri):
                proc = _run_harness(
                    self.harness_exe,
                    "accuracy",
                    DRIVER_MOCK_DIR,
                    self.mock_so,
                    {
                        "LITENPU_HW_URI": uri,
                        "LITENPU_DEVICE_URI": None,
                    },
                )
                self.assertIn("ACC type=q4_K M=32", proc.stdout)
                self.assertIn("ACC type=q4_K M=128", proc.stdout)
                self.assertIn("ACC type=q4_K M=256", proc.stdout)
                self.assertIn("ACC type=q8_0 M=256", proc.stdout)
                self.assertIn("SCHED hybrid MUL_MAT(NPU)+SCALE(CPU)", proc.stdout)

    def test_oom_safety_and_error_propagation_mock(self) -> None:
        proc = _run_harness(
            self.harness_exe,
            "oom_safety",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2?vram=4194304",
                "LITENPU_DEVICE_URI": None,
            },
        )
        self.assertIn("OOM_SAFETY OK", proc.stdout)

    def test_donor_oom_eviction_retry_mock(self) -> None:
        proc = _run_harness(
            self.harness_exe,
            "donor_oom_evict",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://1?vram=5505024",
                "LITENPU_DEVICE_URI": None,
            },
        )
        self.assertIn("DONOR_OOM_EVICT OK", proc.stdout)

    def test_boundary_and_negative_ops_mock(self) -> None:
        proc_default = _run_harness(
            self.harness_exe,
            "boundary",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2,mock://2",
                "LITENPU_DEVICE_URI": None,
                "LITENPU_GGML_OFFLOAD_LM_HEAD": None,
            },
        )
        self.assertIn("BOUNDARY OK (lm_head_override=0)", proc_default.stdout)

        proc_override = _run_harness(
            self.harness_exe,
            "boundary",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2,mock://2",
                "LITENPU_DEVICE_URI": None,
                "LITENPU_GGML_OFFLOAD_LM_HEAD": "1",
            },
        )
        self.assertIn("BOUNDARY OK (lm_head_override=1)", proc_override.stdout)

    def test_legacy_int8_fallback_mock(self) -> None:
        # BUG-9 regression: legacy bitstream without INT32 output (dtypes = INT8|UINT8|INT4|UINT4 = 0x66)
        # exercises signed negative widening without C++17 left-shift UB.
        proc = _run_harness(
            self.harness_exe,
            "legacy_int8",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2?dtypes=102",
                "LITENPU_DEVICE_URI": None,
            },
        )
        self.assertIn("LEGACY_INT8 type=q4_K", proc.stdout)
        self.assertIn("LEGACY_INT8 type=q8_0", proc.stdout)

    def test_tier_m_bounds_stepdown_and_shape_cap_mock(self) -> None:
        # P0 regression: M=512, N=8192 exceeds LP_MAX_TEMPLATE_BYTES at M=512 and must
        # step down tier_m cleanly and cache the learned per-shape cap.
        proc = _run_harness(
            self.harness_exe,
            "tier_stepdown",
            DRIVER_MOCK_DIR,
            self.mock_so,
            {
                "LITENPU_HW_URI": "mock://2",
                "LITENPU_DEVICE_URI": None,
            },
        )
        self.assertIn("TIER_STEPDOWN iter=0 M=512 K=256 N=8192", proc.stdout)
        self.assertIn("TIER_STEPDOWN iter=1 OK", proc.stdout)

    def test_live_npu_smoke(self) -> None:
        diag_bin = DRIVER_PROD_DIR / "litenpu_diag"
        if not diag_bin.is_file():
            self.skipTest("driver_prod/litenpu_diag not available to probe live npu:// device")

        diag_env = os.environ.copy()
        diag_env["LD_LIBRARY_PATH"] = str(DRIVER_PROD_DIR)
        probe = subprocess.run(
            [str(diag_bin)],
            cwd=str(REPO_ROOT),
            env=diag_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            self.skipTest("Live npu:// hardware device not present or not accessible")

        proc = _run_harness(
            self.harness_exe,
            "live_smoke",
            DRIVER_PROD_DIR,
            self.prod_so,
            {
                "LITENPU_HW_URI": None,
                "LITENPU_DEVICE_URI": None,
            },
        )
        self.assertIn("LIVE type=q4_K M= 1", proc.stdout)
        self.assertIn("LIVE type=q4_K M=16", proc.stdout)
        self.assertIn("LIVE type=q8_0 M= 1", proc.stdout)
        self.assertIn("LIVE type=q8_0 M=16", proc.stdout)

        diag_out = _run([str(diag_bin)], env=diag_env).stdout
        m = re.search(r"failed=(\d+)", diag_out)
        if m:
            self.assertEqual(int(m.group(1)), 0, f"Live FPGA reported failed jobs:\n{diag_out}")


if __name__ == "__main__":
    unittest.main()
