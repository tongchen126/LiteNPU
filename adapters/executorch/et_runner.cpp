/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Standalone C++17 ExecuTorch `.pte` runner using `LiteNPUBackend` + portable CPU kernels.
 * Safe under `-fno-exceptions -fno-rtti` and RV32IMA musl freestanding C++ ABI.
 */

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/dim_order_util.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/core/span.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/method_meta.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>

#include "litenpu_et_backend.h"

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using executorch::extension::FileDataLoader;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::HierarchicalAllocator;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::MemoryManager;
using executorch::runtime::Method;
using executorch::runtime::MethodMeta;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::Tag;

namespace {

alignas(64) uint8_t g_method_pool[4u * 1024u * 1024u];
alignas(64) uint8_t g_temp_pool[1024u * 1024u];

bool read_file_bytes(const char *path, std::vector<uint8_t> *out)
{
    if (path == nullptr || out == nullptr) {
        return false;
    }
    std::FILE *fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        return false;
    }
    if (std::fseek(fp, 0L, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    const long sz = std::ftell(fp);
    if (sz < 0L || std::fseek(fp, 0L, SEEK_SET) != 0) {
        std::fclose(fp);
        return false;
    }
    out->assign(static_cast<size_t>(sz), 0u);
    if (sz > 0L) {
        const size_t nread = std::fread(out->data(), 1u, static_cast<size_t>(sz), fp);
        if (nread != static_cast<size_t>(sz)) {
            std::fclose(fp);
            return false;
        }
    }
    std::fclose(fp);
    return true;
}

bool write_file_bytes(const char *path, const void *data, size_t nbytes)
{
    if (path == nullptr) {
        return false;
    }
    std::FILE *fp = std::fopen(path, "wb");
    if (fp == nullptr) {
        return false;
    }
    if (nbytes > 0u && std::fwrite(data, 1u, nbytes, fp) != nbytes) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    return true;
}

void split_comma_paths(const char *arg, std::vector<std::string> *out)
{
    if (arg == nullptr || arg[0] == '\0' || out == nullptr) {
        return;
    }
    const char *cur = arg;
    while (*cur != '\0') {
        const char *comma = std::strchr(cur, ',');
        if (comma == nullptr) {
            out->emplace_back(cur);
            break;
        }
        out->emplace_back(cur, static_cast<size_t>(comma - cur));
        cur = comma + 1;
    }
}

void print_usage(const char *prog)
{
    std::fprintf(
        stderr,
        "Usage: %s --pte <model.pte> [--in <in0.bin[,in1.bin]>] [--out <out.bin>] "
        "[--ref <ref.bin>] [--tol <float>] [--method <name>] [--repeat <N>]\n",
        prog);
}

template <typename T>
void compare_int_elements(
    const void *got_ptr,
    const uint8_t *ref_ptr,
    size_t nbytes,
    double *max_abs_diff_out,
    uint64_t *mismatches_out)
{
    const size_t elem_sz = sizeof(T);
    const size_t n_elem  = nbytes / elem_sz;
    const auto *got_b    = static_cast<const uint8_t *>(got_ptr);
    for (size_t i = 0u; i < n_elem; ++i) {
        T g_val{};
        T r_val{};
        std::memcpy(&g_val, got_b + i * elem_sz, elem_sz);
        std::memcpy(&r_val, ref_ptr + i * elem_sz, elem_sz);
        if (g_val != r_val) {
            ++(*mismatches_out);
        }
        const double diff = std::fabs(static_cast<double>(g_val) - static_cast<double>(r_val));
        if (diff > *max_abs_diff_out) {
            *max_abs_diff_out = diff;
        }
    }
}

struct InputTensorStorage {
    std::vector<uint8_t>                  bytes;
    std::vector<TensorImpl::SizesType>    sizes;
    std::vector<TensorImpl::DimOrderType> dim_order;
    std::vector<TensorImpl::StridesType>  strides;
    std::unique_ptr<TensorImpl>           impl;
};

} // namespace

int main(int argc, char **argv)
{
    const char *pte_path    = nullptr;
    const char *in_arg      = nullptr;
    const char *out_path    = nullptr;
    const char *ref_path    = nullptr;
    const char *method_arg  = nullptr;
    double      tol         = 0.0;
    int         repeat      = 1;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--pte") == 0 || std::strcmp(argv[i], "--model") == 0) &&
            i + 1 < argc) {
            pte_path = argv[++i];
        } else if (std::strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_arg = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref") == 0 && i + 1 < argc) {
            ref_path = argv[++i];
        } else if (std::strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
            method_arg = argv[++i];
        } else if (std::strcmp(argv[i], "--tol") == 0 && i + 1 < argc) {
            tol = std::strtod(argv[++i], nullptr);
        } else if ((std::strcmp(argv[i], "--repeat") == 0 || std::strcmp(argv[i], "--iters") == 0) &&
                   i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
            if (repeat < 1) {
                repeat = 1;
            }
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-' && pte_path == nullptr) {
            pte_path = argv[i];
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (pte_path == nullptr) {
        print_usage(argv[0]);
        return 2;
    }

    executorch::runtime::runtime_init();
    if (litenpu_et_register_backend() != 0) {
        std::fprintf(stderr, "FAIL: litenpu_et_register_backend() failed\n");
        return 3;
    }

    Result<FileDataLoader> loader_res = FileDataLoader::from(pte_path);
    if (!loader_res.ok()) {
        std::fprintf(stderr, "FAIL: FileDataLoader::from(%s) err=0x%x\n",
                     pte_path, static_cast<unsigned>(loader_res.error()));
        return 4;
    }

    Result<Program> prog_res = Program::load(&loader_res.get());
    if (!prog_res.ok()) {
        std::fprintf(stderr, "FAIL: Program::load(%s) err=0x%x\n",
                     pte_path, static_cast<unsigned>(prog_res.error()));
        return 5;
    }
    Program program = std::move(prog_res.get());

    const char *method_name = method_arg;
    if (method_name == nullptr || method_name[0] == '\0') {
        auto mname_res = program.get_method_name(0u);
        if (!mname_res.ok()) {
            std::fprintf(stderr, "FAIL: program has no methods\n");
            return 6;
        }
        method_name = mname_res.get();
    }

    Result<MethodMeta> meta_res = program.method_meta(method_name);
    if (!meta_res.ok()) {
        std::fprintf(stderr, "FAIL: method_meta(%s) err=0x%x\n",
                     method_name, static_cast<unsigned>(meta_res.error()));
        return 7;
    }
    MethodMeta meta = meta_res.get();

    const size_t num_planned = meta.num_memory_planned_buffers();
    std::vector<std::unique_ptr<uint8_t[]>> planned_storage;
    std::vector<Span<uint8_t>> planned_spans;
    planned_storage.reserve(num_planned);
    planned_spans.reserve(num_planned);
    for (size_t id = 0; id < num_planned; ++id) {
        const auto bsz_res = meta.memory_planned_buffer_size(id);
        if (!bsz_res.ok()) {
            std::fprintf(stderr, "FAIL: memory_planned_buffer_size(%zu) err=0x%x\n",
                         id, static_cast<unsigned>(bsz_res.error()));
            return 8;
        }
        const int64_t bsz_raw = bsz_res.get();
        const size_t  bsz     = (bsz_raw > 0) ? static_cast<size_t>(bsz_raw) : 1u;
        planned_storage.emplace_back(new (std::nothrow) uint8_t[bsz]());
        if (!planned_storage.back()) {
            std::fprintf(stderr, "FAIL: OOM allocating planned buffer %zu (%zu bytes)\n", id, bsz);
            return 8;
        }
        planned_spans.emplace_back(planned_storage.back().get(), static_cast<size_t>(bsz_raw > 0 ? bsz_raw : 0));
    }

    MemoryAllocator method_allocator(sizeof(g_method_pool), g_method_pool);
    MemoryAllocator temp_allocator(sizeof(g_temp_pool), g_temp_pool);
    HierarchicalAllocator planned_memory({planned_spans.data(), planned_spans.size()});
    MemoryManager memory_manager(&method_allocator, &planned_memory, &temp_allocator);

    Result<Method> method_res = program.load_method(method_name, &memory_manager);
    if (!method_res.ok()) {
        std::fprintf(stderr, "FAIL: load_method(%s) err=0x%x\n",
                     method_name, static_cast<unsigned>(method_res.error()));
        return 9;
    }
    Method method = std::move(method_res.get());

    std::vector<std::string> in_paths;
    split_comma_paths(in_arg, &in_paths);
    const size_t num_inputs = method.inputs_size();
    std::vector<InputTensorStorage> input_storages(num_inputs);

    for (size_t i = 0; i < num_inputs; ++i) {
        auto tag_res = meta.input_tag(i);
        if (!tag_res.ok() || tag_res.get() != Tag::Tensor) {
            std::fprintf(stderr, "FAIL: non-tensor input %zu unsupported\n", i);
            return 10;
        }
        auto info_res = meta.input_tensor_meta(i);
        if (!info_res.ok()) {
            std::fprintf(stderr, "FAIL: input_tensor_meta(%zu) failed\n", i);
            return 10;
        }
        const auto info = info_res.get();
        const size_t expected_bytes = info.nbytes();

        InputTensorStorage &st = input_storages[i];
        if (i < in_paths.size() && !in_paths[i].empty()) {
            if (!read_file_bytes(in_paths[i].c_str(), &st.bytes)) {
                std::fprintf(stderr, "FAIL: cannot read input file %s\n", in_paths[i].c_str());
                return 11;
            }
            if (st.bytes.size() != expected_bytes) {
                std::fprintf(stderr, "FAIL: input %zu byte mismatch (%zu != %zu)\n",
                             i, st.bytes.size(), expected_bytes);
                return 11;
            }
        } else {
            st.bytes.assign(expected_bytes, 0u);
        }

        const auto sz_span = info.sizes();
        const auto do_span = info.dim_order();
        st.sizes.assign(sz_span.begin(), sz_span.end());
        st.dim_order.assign(do_span.begin(), do_span.end());
        if (!st.sizes.empty() && st.dim_order.size() != st.sizes.size()) {
            st.dim_order.resize(st.sizes.size());
            for (size_t d = 0u; d < st.sizes.size(); ++d) {
                st.dim_order[d] = static_cast<TensorImpl::DimOrderType>(d);
            }
        }
        st.strides.resize(st.sizes.size(), 1);
        if (!st.sizes.empty()) {
            const Error str_rc = executorch::runtime::dim_order_to_stride(
                st.sizes.data(), st.dim_order.data(), st.sizes.size(), st.strides.data());
            if (str_rc != Error::Ok) {
                std::fprintf(stderr, "FAIL: dim_order_to_stride(%zu) err=0x%x\n",
                             i, static_cast<unsigned>(str_rc));
                return 12;
            }
        }
        st.impl.reset(new (std::nothrow) TensorImpl(
            info.scalar_type(),
            static_cast<ssize_t>(st.sizes.size()),
            st.sizes.empty() ? nullptr : st.sizes.data(),
            st.bytes.empty() ? nullptr : st.bytes.data(),
            st.dim_order.empty() ? nullptr : st.dim_order.data(),
            st.strides.empty() ? nullptr : st.strides.data()));
        if (!st.impl) {
            std::fprintf(stderr, "FAIL: OOM creating input TensorImpl %zu\n", i);
            return 12;
        }
        Tensor t(st.impl.get());
        const Error set_rc = method.set_input(EValue(t), i);
        if (set_rc != Error::Ok) {
            std::fprintf(stderr, "FAIL: set_input(%zu) err=0x%x\n",
                         i, static_cast<unsigned>(set_rc));
            return 12;
        }
    }

    uint64_t total_us = 0u;
    for (int it = 0; it < repeat; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        const Error exec_rc = method.execute();
        const auto t1 = std::chrono::steady_clock::now();
        if (exec_rc != Error::Ok) {
            std::fprintf(stderr, "FAIL: method.execute() iter=%d err=0x%x\n",
                         it, static_cast<unsigned>(exec_rc));
            return 13;
        }
        total_us += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    }

    if (method.outputs_size() == 0u || !method.get_output(0u).isTensor()) {
        std::fprintf(stderr, "FAIL: output 0 is missing or not a tensor\n");
        return 14;
    }
    const Tensor out_t = method.get_output(0u).toTensor();
    const size_t out_nbytes = out_t.nbytes();
    const void *out_ptr = out_t.const_data_ptr();

    if (out_path != nullptr && !write_file_bytes(out_path, out_ptr, out_nbytes)) {
        std::fprintf(stderr, "FAIL: cannot write output file %s\n", out_path);
        return 15;
    }

    double   max_abs_diff   = 0.0;
    uint64_t ulp_mismatches = 0u;
    if (ref_path != nullptr) {
        std::vector<uint8_t> ref_bytes;
        if (!read_file_bytes(ref_path, &ref_bytes)) {
            std::fprintf(stderr, "FAIL: cannot read ref file %s\n", ref_path);
            return 16;
        }
        if (ref_bytes.size() != out_nbytes) {
            std::fprintf(stderr, "FAIL: ref size mismatch (%zu != %zu)\n",
                         ref_bytes.size(), out_nbytes);
            return 16;
        }

        if (out_t.scalar_type() == ScalarType::Float) {
            const size_t n_elem = out_nbytes / sizeof(float);
            const auto *got_f = static_cast<const float *>(out_ptr);
            const auto *ref_f = reinterpret_cast<const float *>(ref_bytes.data());
            for (size_t i = 0u; i < n_elem; ++i) {
                if (std::isnan(got_f[i]) || std::isnan(ref_f[i])) {
                    std::fprintf(stderr, "FAIL: NaN at output[%zu]\n", i);
                    return 17;
                }
                const double diff = std::fabs(static_cast<double>(got_f[i]) -
                                              static_cast<double>(ref_f[i]));
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
                uint32_t g_bits = 0u;
                uint32_t r_bits = 0u;
                std::memcpy(&g_bits, &got_f[i], sizeof(g_bits));
                std::memcpy(&r_bits, &ref_f[i], sizeof(r_bits));
                if (got_f[i] == 0.0f && ref_f[i] == 0.0f) {
                    continue;
                }
                if (g_bits != r_bits) {
                    ++ulp_mismatches;
                }
            }
            if (max_abs_diff > tol) {
                std::fprintf(stderr,
                             "FAIL: FP32 mismatch max_abs_diff=%.9g > tol=%.9g (ulp_mismatches=%llu)\n",
                             max_abs_diff, tol, static_cast<unsigned long long>(ulp_mismatches));
                return 17;
            }
        } else {
            const ScalarType out_st = out_t.scalar_type();
            if (out_st == ScalarType::Char && (out_nbytes % sizeof(int8_t)) == 0u) {
                compare_int_elements<int8_t>(out_ptr, ref_bytes.data(), out_nbytes, &max_abs_diff, &ulp_mismatches);
            } else if (out_st == ScalarType::Byte && (out_nbytes % sizeof(uint8_t)) == 0u) {
                compare_int_elements<uint8_t>(out_ptr, ref_bytes.data(), out_nbytes, &max_abs_diff, &ulp_mismatches);
            } else if (out_st == ScalarType::Short && (out_nbytes % sizeof(int16_t)) == 0u) {
                compare_int_elements<int16_t>(out_ptr, ref_bytes.data(), out_nbytes, &max_abs_diff, &ulp_mismatches);
            } else if (out_st == ScalarType::Int && (out_nbytes % sizeof(int32_t)) == 0u) {
                compare_int_elements<int32_t>(out_ptr, ref_bytes.data(), out_nbytes, &max_abs_diff, &ulp_mismatches);
            } else if (out_st == ScalarType::Long && (out_nbytes % sizeof(int64_t)) == 0u) {
                compare_int_elements<int64_t>(out_ptr, ref_bytes.data(), out_nbytes, &max_abs_diff, &ulp_mismatches);
            } else {
                const auto *got_b = static_cast<const uint8_t *>(out_ptr);
                for (size_t i = 0u; i < out_nbytes; ++i) {
                    const int d = std::abs(static_cast<int>(got_b[i]) - static_cast<int>(ref_bytes[i]));
                    if (static_cast<double>(d) > max_abs_diff) {
                        max_abs_diff = static_cast<double>(d);
                    }
                    if (got_b[i] != ref_bytes[i]) {
                        ++ulp_mismatches;
                    }
                }
            }
            if (max_abs_diff > tol) {
                std::fprintf(stderr,
                             "FAIL: raw mismatch max_abs_diff=%.9g > tol=%.9g (element_mismatches=%llu)\n",
                             max_abs_diff, tol, static_cast<unsigned long long>(ulp_mismatches));
                return 17;
            }
        }
    }

    const int delegated = meta.uses_backend("LiteNPUBackend") ? 1 : 0;
    std::printf(
        "PASS ET_RUNNER pte=%s method=%s delegated=%d out_bytes=%zu "
        "max_abs_diff=%.9g ulp_mismatches=%llu avg_us=%.2f %s\n",
        pte_path,
        method_name,
        delegated,
        out_nbytes,
        max_abs_diff,
        static_cast<unsigned long long>(ulp_mismatches),
        static_cast<double>(total_us) / static_cast<double>(repeat),
        (ulp_mismatches == 0u) ? "0-ULP" : "WITHIN-TOL");
    return 0;
}
