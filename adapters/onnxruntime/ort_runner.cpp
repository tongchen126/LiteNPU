/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Standalone C++17 ONNX Runtime runner registering `liblitenpu_ort.so` and
 * executing partitioned ONNX graphs containing `com.litenpu::LiteNPUSubgraph`.
 */

#if defined(__has_include)
#  if __has_include(<onnxruntime_cxx_api.h>)
#    include <onnxruntime_cxx_api.h>
#  elif __has_include(<onnxruntime/onnxruntime_cxx_api.h>)
#    include <onnxruntime/onnxruntime_cxx_api.h>
#  else
#    error "onnxruntime_cxx_api.h not found"
#  endif
#else
#  include <onnxruntime_cxx_api.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

void print_usage(const char *prog)
{
    std::printf(
        "Usage: %s --model <model.onnx> [options]\n"
        "\n"
        "Options:\n"
        "  --model <path.onnx>      Partitioned ONNX model path (required)\n"
        "  --plugin <path.so>       Path to liblitenpu_ort.so (default: <exe_dir>/liblitenpu_ort.so)\n"
        "  --input <path.bin>       Raw tensor binary input (repeatable per input; zeros if omitted)\n"
        "  --ref <path.bin>         Raw FP32 reference output binary for verification\n"
        "  --output <path.bin>      Dump output 0 raw bytes to file\n"
        "  --tol <float>            Max allowed FP32 abs diff vs --ref (default: 0.0)\n"
        "  --uri <device_uri>       Set LITENPU_DEVICE_URI before session creation\n"
        "  --iters <N>              Timed inference iterations (default: 1)\n"
        "  --warmup <N>             Warmup iterations before timing (default: 0)\n"
        "  --disable-fusion         Use ORT_DISABLE_ALL graph optimization level\n"
        "  -h, --help               Show this help and exit\n",
        (prog != nullptr) ? prog : "ort_runner");
}

std::string dirname_of(const std::string &path)
{
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    return path.substr(0, pos);
}

bool file_exists(const std::string &path)
{
    std::ifstream ifs(path, std::ios::binary);
    return static_cast<bool>(ifs);
}

std::string resolve_default_plugin(const char *argv0)
{
    if (argv0 != nullptr) {
        const std::string dir = dirname_of(argv0);
        const std::string cand = dir + "/liblitenpu_ort.so";
        if (file_exists(cand)) {
            return cand;
        }
    }
    return "liblitenpu_ort.so";
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> *out)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out->resize(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char *>(out->data()), sz)) {
        return false;
    }
    return true;
}

bool write_file_bytes(const std::string &path, const void *data, size_t nbytes)
{
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        return false;
    }
    if (nbytes > 0) {
        ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
    }
    return static_cast<bool>(ofs);
}

size_t elem_size_for_onnx_type(ONNXTensorElementDataType dt)
{
    switch (dt) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
        return 4u;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return 1u;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        return 2u;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        return 8u;
    default:
        return 0u;
    }
}

template <typename T>
double max_abs_diff_int(const void *got_raw, const void *ref_raw, size_t elems)
{
    const auto *got = static_cast<const T *>(got_raw);
    const auto *ref = static_cast<const T *>(ref_raw);
    double max_d = 0.0;
    for (size_t j = 0; j < elems; ++j) {
        const double d = std::fabs(static_cast<double>(got[j]) - static_cast<double>(ref[j]));
        if (d > max_d) {
            max_d = d;
        }
    }
    return max_d;
}

template <typename T>
bool max_abs_diff_float(
    const void *got_raw,
    const void *ref_raw,
    size_t elems,
    double *max_d_out,
    size_t *nan_idx_out)
{
    const auto *got = static_cast<const T *>(got_raw);
    const auto *ref = static_cast<const T *>(ref_raw);
    double max_d = 0.0;
    for (size_t j = 0; j < elems; ++j) {
        if (std::isnan(got[j]) || std::isnan(ref[j])) {
            *nan_idx_out = j;
            return false;
        }
        const double d = std::fabs(static_cast<double>(got[j]) - static_cast<double>(ref[j]));
        if (d > max_d) {
            max_d = d;
        }
    }
    *max_d_out = max_d;
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    std::string model_path;
    std::string plugin_path = resolve_default_plugin((argc > 0) ? argv[0] : nullptr);
    std::vector<std::string> input_paths;
    std::string ref_path;
    std::string out_path;
    std::string device_uri;
    double tol = 0.0;
    int iters = 1;
    int warmup = 0;
    bool disable_fusion = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--plugin" && i + 1 < argc) {
            plugin_path = argv[++i];
        } else if (arg == "--input" && i + 1 < argc) {
            input_paths.push_back(argv[++i]);
        } else if (arg == "--ref" && i + 1 < argc) {
            ref_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--tol" && i + 1 < argc) {
            char *tol_end = nullptr;
            tol = std::strtod(argv[++i], &tol_end);
            if (tol_end == argv[i] || *tol_end != '\0' || std::isnan(tol) || tol < 0.0) {
                std::fprintf(stderr, "Error: invalid --tol value '%s'\n", argv[i]);
                return 2;
            }
        } else if (arg == "--uri" && i + 1 < argc) {
            device_uri = argv[++i];
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--disable-fusion") {
            disable_fusion = true;
        } else {
            std::fprintf(stderr, "Error: unknown or incomplete argument '%s'\n", argv[i]);
            return 2;
        }
    }

    if (model_path.empty() || iters <= 0 || warmup < 0) {
        print_usage(argv[0]);
        return 2;
    }

    if (!device_uri.empty()) {
        setenv("LITENPU_DEVICE_URI", device_uri.c_str(), 1);
    }

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "litenpu_ort_runner");
        Ort::SessionOptions sess_opts;
        if (disable_fusion) {
            sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        }
        sess_opts.RegisterCustomOpsLibrary(plugin_path.c_str());

        Ort::Session session(env, model_path.c_str(), sess_opts);
        Ort::AllocatorWithDefaultOptions allocator;

        const size_t num_in = session.GetInputCount();
        const size_t num_out = session.GetOutputCount();
        if (num_in == 0 || num_out == 0) {
            std::fprintf(stderr, "FAIL: model has 0 inputs or 0 outputs\n");
            return 3;
        }

        std::vector<Ort::AllocatedStringPtr> in_name_ptrs;
        std::vector<const char *> in_names;
        std::vector<std::vector<uint8_t>> in_buffers(num_in);
        std::vector<Ort::Value> in_tensors;
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        for (size_t i = 0; i < num_in; ++i) {
            in_name_ptrs.push_back(session.GetInputNameAllocated(i, allocator));
            in_names.push_back(in_name_ptrs.back().get());

            Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
            auto tinfo = type_info.GetTensorTypeAndShapeInfo();
            auto shape = tinfo.GetShape();
            for (auto &dim : shape) {
                if (dim <= 0) {
                    dim = 1;
                }
            }
            const ONNXTensorElementDataType et = tinfo.GetElementType();
            const size_t esz = elem_size_for_onnx_type(et);
            if (esz == 0u) {
                std::fprintf(stderr, "FAIL: unsupported input[%zu] element type %d\n", i, static_cast<int>(et));
                return 4;
            }
            size_t elems = 1u;
            for (int64_t d : shape) {
                const auto ud = static_cast<size_t>(d);
                if (ud > std::numeric_limits<size_t>::max() / elems) {
                    std::fprintf(stderr, "FAIL: input[%zu] element count overflow\n", i);
                    return 4;
                }
                elems *= ud;
            }
            if (elems > std::numeric_limits<size_t>::max() / esz) {
                std::fprintf(stderr, "FAIL: input[%zu] byte size overflow\n", i);
                return 4;
            }
            const size_t need_bytes = elems * esz;
            if (i < input_paths.size()) {
                if (!read_file_bytes(input_paths[i], &in_buffers[i])) {
                    std::fprintf(stderr, "FAIL: cannot read input file %s\n", input_paths[i].c_str());
                    return 5;
                }
                if (in_buffers[i].size() != need_bytes) {
                    std::fprintf(
                        stderr,
                        "FAIL: input[%zu] byte mismatch: file=%zu expected=%zu\n",
                        i,
                        in_buffers[i].size(),
                        need_bytes
                    );
                    return 5;
                }
            } else {
                in_buffers[i].assign(need_bytes, 0u);
            }
            in_tensors.push_back(Ort::Value::CreateTensor(
                mem_info,
                in_buffers[i].data(),
                in_buffers[i].size(),
                shape.data(),
                shape.size(),
                et
            ));
        }

        std::vector<Ort::AllocatedStringPtr> out_name_ptrs;
        std::vector<const char *> out_names;
        for (size_t i = 0; i < num_out; ++i) {
            out_name_ptrs.push_back(session.GetOutputNameAllocated(i, allocator));
            out_names.push_back(out_name_ptrs.back().get());
        }

        for (int w = 0; w < warmup; ++w) {
            (void)session.Run(
                Ort::RunOptions{nullptr},
                in_names.data(),
                in_tensors.data(),
                in_tensors.size(),
                out_names.data(),
                out_names.size()
            );
        }

        std::vector<Ort::Value> outputs;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            outputs = session.Run(
                Ort::RunOptions{nullptr},
                in_names.data(),
                in_tensors.data(),
                in_tensors.size(),
                out_names.data(),
                out_names.size()
            );
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double avg_ms = total_ms / static_cast<double>(iters);

        if (outputs.empty()) {
            std::fprintf(stderr, "FAIL: ORT Run returned 0 outputs\n");
            return 6;
        }
        auto out_tsi = outputs[0].GetTensorTypeAndShapeInfo();
        const size_t out_elems = out_tsi.GetElementCount();
        const ONNXTensorElementDataType out_et = out_tsi.GetElementType();
        const size_t out_esz = elem_size_for_onnx_type(out_et);
        if (out_esz == 0u) {
            std::fprintf(stderr, "FAIL: unsupported output[0] element type %d\n", static_cast<int>(out_et));
            return 4;
        }
        if (out_elems > std::numeric_limits<size_t>::max() / out_esz) {
            std::fprintf(stderr, "FAIL: output[0] byte size overflow\n");
            return 6;
        }
        const size_t out_bytes = out_elems * out_esz;
        const void *out_raw = outputs[0].GetTensorRawData();

        if (!out_path.empty()) {
            if (!write_file_bytes(out_path, out_raw, out_bytes)) {
                std::fprintf(stderr, "FAIL: cannot write output %s\n", out_path.c_str());
                return 6;
            }
        }

        int argmax = -1;
        if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && out_elems > 0u) {
            const auto *fp = static_cast<const float *>(out_raw);
            argmax = 0;
            for (size_t j = 1; j < out_elems; ++j) {
                if (fp[j] > fp[static_cast<size_t>(argmax)]) {
                    argmax = static_cast<int>(j);
                }
            }
        }

        double max_abs_diff = 0.0;
        if (!ref_path.empty()) {
            std::vector<uint8_t> ref_bytes;
            if (!read_file_bytes(ref_path, &ref_bytes)) {
                std::fprintf(stderr, "FAIL: cannot read ref file %s\n", ref_path.c_str());
                return 7;
            }
            if (ref_bytes.size() != out_bytes) {
                std::fprintf(
                    stderr,
                    "FAIL: ref byte size %zu != output byte size %zu\n",
                    ref_bytes.size(),
                    out_bytes
                );
                return 7;
            }
            if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                size_t nan_idx = 0u;
                if (!max_abs_diff_float<float>(out_raw, ref_bytes.data(), out_elems, &max_abs_diff, &nan_idx)) {
                    std::fprintf(stderr, "FAIL: NaN detected at output element %zu\n", nan_idx);
                    return 8;
                }
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
                size_t nan_idx = 0u;
                if (!max_abs_diff_float<double>(out_raw, ref_bytes.data(), out_elems, &max_abs_diff, &nan_idx)) {
                    std::fprintf(stderr, "FAIL: NaN detected at output element %zu\n", nan_idx);
                    return 8;
                }
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
                max_abs_diff = max_abs_diff_int<int8_t>(out_raw, ref_bytes.data(), out_elems);
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16) {
                max_abs_diff = max_abs_diff_int<int16_t>(out_raw, ref_bytes.data(), out_elems);
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
                max_abs_diff = max_abs_diff_int<uint16_t>(out_raw, ref_bytes.data(), out_elems);
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
                max_abs_diff = max_abs_diff_int<int32_t>(out_raw, ref_bytes.data(), out_elems);
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32) {
                max_abs_diff = max_abs_diff_int<uint32_t>(out_raw, ref_bytes.data(), out_elems);
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                max_abs_diff = max_abs_diff_int<int64_t>(out_raw, ref_bytes.data(), out_elems);
            } else if (out_et == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64) {
                max_abs_diff = max_abs_diff_int<uint64_t>(out_raw, ref_bytes.data(), out_elems);
            } else {
                max_abs_diff = max_abs_diff_int<uint8_t>(out_raw, ref_bytes.data(), out_bytes);
            }
            if (!(max_abs_diff <= tol)) {
                std::fprintf(
                    stderr,
                    "FAIL: output mismatch max_abs_diff=%.9g > tol=%.9g\n",
                    max_abs_diff,
                    tol
                );
                return 8;
            }
        }

        std::printf(
            "[ort_runner] model=%s elems=%zu argmax=%d iters=%d avg_ms=%.3f max_abs_diff=%.9g\n",
            model_path.c_str(),
            out_elems,
            argmax,
            iters,
            avg_ms,
            max_abs_diff
        );
        if (!ref_path.empty()) {
            std::printf("PASS ORT_RUNNER elems=%zu max_abs_diff=%.9g\n", out_elems, max_abs_diff);
        }
    } catch (const Ort::Exception &ex) {
        std::fprintf(stderr, "FAIL: ORT exception: %s\n", ex.what());
        return 9;
    }

    return 0;
}
