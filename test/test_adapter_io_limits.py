#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Focused adapter IO-arity regression tests (>16 inputs/outputs).

Covers:
  * ExecuTorch standalone adapter (`LiteNPUBackend`) on a 17-input / 17-output model:
    compile/delegate/execute 0-ULP, RAW/BO passthrough, async, per-thread context
    reuse, deterministic error mapping, and handle error/destroy cleanup;
  * ExecuTorch adapter allocation probe: per-context view buffers are allocated at
    handle/context setup (init primary context, lazy per-thread context) and no heap
    allocation occurs per execute;
  * ExecuTorch `BackendInterface` wrapper (`LiteNPUETBackend`) with 34 total IO args
    (uses the context-owned wrapper view buffer beyond the 32-entry inline stack path);
  * ONNX Runtime adapter (`litenpu_ort_custom_op.c`) with 17-input / 17-output model:
    direct C API and kernel-pool `KernelComputeV2` slot-owned view buffer path 0-ULP,
    with no per-execute allocations in the pool path.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.common import DType, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import get_driver_include_dir
from adapters.executorch.aot_partitioner import compile_subgraph_to_delegate_blob
from test.harness import OnnxQDQGraphBuilder

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ADAPTERS_COMMON_DIR = _REPO_ROOT / "adapters" / "common"
_IO_COUNT = 17
_IO_ELEMS = 16
_MOCK_URI = "mock://?features=0x3&onchip_kb=64"


def _shot(work: Path, name: str, source: str) -> Path:
    path = work / name
    path.write_text(source, encoding="utf-8")
    return path


def _run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        env=env if env is not None else get_tool_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


_ET_STANDALONE_PROBE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

#include "litenpu_et_backend.h"

#define IO_COUNT 17
#define IO_ELEMS 16
#define MOCK_URI "mock://?features=0x3&onchip_kb=64"

using litenpu::executorch::BackendHandle;
using litenpu::executorch::CompileSpec;
using litenpu::executorch::EValueSpan;
using litenpu::executorch::LiteNPUBackend;
using litenpu::executorch::ProcessedBlob;
using litenpu::executorch::ScalarType;
using litenpu::executorch::TensorView;

namespace {

bool read_file(const char *path, std::vector<uint8_t> *out)
{
    if (path == nullptr || out == nullptr) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto end = ifs.tellg();
    if (end < 0) return false;
    const size_t sz = static_cast<size_t>(end);
    ifs.seekg(0, std::ios::beg);
    out->resize(sz);
    if (sz > 0u) {
        ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(sz));
    }
    return static_cast<bool>(ifs) || ifs.eof();
}

void fill_view(TensorView *v, void *data)
{
    *v = TensorView{};
    v->data = data;
    v->dtype = ScalarType::Char;
    v->layout = LITENPU_IO_LAYOUT_RAW;
    v->ndim = 2u;
    v->shape[0] = 1;
    v->shape[1] = IO_ELEMS;
    v->byte_strides[0] = IO_ELEMS;
    v->byte_strides[1] = 1;
}

bool outputs_match(const uint8_t outs[IO_COUNT][IO_ELEMS], const std::vector<uint8_t> &expected)
{
    for (int i = 0; i < IO_COUNT; ++i) {
        if (std::memcmp(outs[i], expected.data() + static_cast<size_t>(i) * IO_ELEMS, IO_ELEMS) != 0) {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    std::vector<uint8_t> blob, input, expected;
    if (!read_file(argv[1], &blob) || blob.empty() ||
        !read_file(argv[2], &input) || input.size() != IO_COUNT * IO_ELEMS ||
        !read_file(argv[3], &expected) || expected.size() != IO_COUNT * IO_ELEMS) {
        return 3;
    }

    LiteNPUBackend backend;
    BackendHandle *handle = nullptr;
    ProcessedBlob pb{blob.data(), blob.size()};
    std::vector<CompileSpec> specs{
        {"device_uri", MOCK_URI},
        {"fallback_policy", "disabled"},
    };
    if (backend.init(pb, specs, &handle) != LITENPU_OK || handle == nullptr) return 4;
    if (LiteNPUBackend::num_inputs(handle) != IO_COUNT ||
        LiteNPUBackend::num_outputs(handle) != IO_COUNT) return 5;
    if (handle->num_contexts != 1u || handle->contexts == nullptr ||
        handle->contexts[0] == nullptr || handle->contexts[0]->ctx == nullptr ||
        handle->contexts[0]->in_views == nullptr || handle->contexts[0]->out_views == nullptr) {
        backend.destroy(handle);
        return 6;
    }

    TensorView ins[IO_COUNT];
    TensorView outs[IO_COUNT];
    uint8_t out_buf[IO_COUNT][IO_ELEMS];
    for (int i = 0; i < IO_COUNT; ++i) {
        fill_view(&ins[i], input.data() + static_cast<size_t>(i) * IO_ELEMS);
        fill_view(&outs[i], out_buf[i]);
    }
    EValueSpan in_sp{ins, IO_COUNT};
    EValueSpan out_sp{outs, IO_COUNT};

    for (int it = 0; it < 4; ++it) {
        std::memset(out_buf, 0, sizeof(out_buf));
        litenpu_run_stats_t stats{};
        if (backend.execute(handle, in_sp, out_sp, &stats) != LITENPU_OK) return 7;
        if (stats.total_layers != IO_COUNT || stats.hw_layers != IO_COUNT ||
            stats.cpu_fallback_layers != 0u) return 8;
        if (!outputs_match(out_buf, expected)) return 9;
        if (handle->num_contexts != 1u) return 10;
        if (LiteNPUBackend::last_error(handle)[0] != '\0') return 11;
    }

    /* Combined args-span overload (inputs followed by outputs). */
    TensorView combined[IO_COUNT * 2u];
    for (int i = 0; i < IO_COUNT; ++i) {
        combined[i] = ins[i];
        combined[IO_COUNT + i] = outs[i];
    }
    {
        std::memset(out_buf, 0, sizeof(out_buf));
        EValueSpan args_sp{combined, IO_COUNT * 2u};
        if (backend.execute(handle, args_sp) != LITENPU_OK) return 12;
        if (!outputs_match(out_buf, expected)) return 13;
    }

    /* Async submission through the same per-thread context. */
    {
        litenpu_async_handle_t ah{};
        std::memset(out_buf, 0, sizeof(out_buf));
        if (backend.execute_async(handle, in_sp, out_sp, &ah) != LITENPU_OK ||
            ah.handle_id == 0u) return 14;
        litenpu_run_stats_t stats{};
        if (backend.wait(handle, ah, 5000u, &stats) != LITENPU_OK) return 15;
        if (!outputs_match(out_buf, expected)) return 16;
        if (handle->num_contexts != 1u) return 17;
    }

    /* Mixed BO-backed input[0] and output[16] passthrough (data == nullptr). */
    {
        litenpu_bo_t *in_bo = nullptr;
        litenpu_bo_t *out_bo = nullptr;
        if (litenpu_bo_alloc(handle->device, LITENPU_BO_INPUT, IO_ELEMS, &in_bo) != LITENPU_OK ||
            litenpu_bo_alloc(handle->device, LITENPU_BO_OUTPUT, IO_ELEMS, &out_bo) != LITENPU_OK ||
            in_bo == nullptr || out_bo == nullptr) return 18;
        std::memcpy(litenpu_bo_host_ptr(in_bo), input.data(), IO_ELEMS);
        std::memset(litenpu_bo_host_ptr(out_bo), 0, IO_ELEMS);
        if (litenpu_bo_sync(handle->device, in_bo, LITENPU_SYNC_TO_DEV) != LITENPU_OK) return 19;
        ins[0].data = nullptr;
        ins[0].bo = in_bo;
        ins[0].bo_offset = 0u;
        outs[IO_COUNT - 1].data = nullptr;
        outs[IO_COUNT - 1].bo = out_bo;
        outs[IO_COUNT - 1].bo_offset = 0u;
        std::memset(out_buf, 0, sizeof(out_buf));
        if (backend.execute(handle, in_sp, out_sp) != LITENPU_OK) return 20;
        if (litenpu_bo_sync(handle->device, out_bo, LITENPU_SYNC_FROM_DEV) != LITENPU_OK) return 21;
        std::memcpy(out_buf[IO_COUNT - 1], litenpu_bo_host_ptr(out_bo), IO_ELEMS);
        if (!outputs_match(out_buf, expected)) return 22;
        if (std::memcmp(litenpu_bo_host_ptr(out_bo),
                        expected.data() + static_cast<size_t>(IO_COUNT - 1) * IO_ELEMS,
                        IO_ELEMS) != 0) return 23;
        litenpu_bo_free(handle->device, in_bo);
        litenpu_bo_free(handle->device, out_bo);
        fill_view(&ins[0], input.data());
        fill_view(&outs[IO_COUNT - 1], out_buf[IO_COUNT - 1]);
    }

    /* Error mapping: mismatch counts, unsupported dtype, and last_error preservation. */
    {
        EValueSpan bad_args{combined, IO_COUNT * 2u - 1u};
        if (backend.execute(handle, bad_args) != LITENPU_ERR_INVALID_ARG) return 24;
        const char *err = LiteNPUBackend::last_error(handle);
        if (err == nullptr || std::strstr(err, "mismatch") == nullptr) return 25;

        EValueSpan bad_in{ins, IO_COUNT - 1u};
        if (backend.execute(handle, bad_in, out_sp) != LITENPU_ERR_INVALID_ARG) return 26;
        err = LiteNPUBackend::last_error(handle);
        if (err == nullptr || std::strstr(err, "Input/output tensor count mismatch") == nullptr) return 27;

        ins[0].dtype = ScalarType::Unknown;
        if (backend.execute(handle, in_sp, out_sp) != LITENPU_ERR_UNSUPPORTED_DTYPE) return 28;
        err = LiteNPUBackend::last_error(handle);
        if (err == nullptr || err[0] == '\0') return 29;
        fill_view(&ins[0], input.data());
        std::memset(out_buf, 0, sizeof(out_buf));
        if (backend.execute(handle, in_sp, out_sp) != LITENPU_OK) return 30;
        if (LiteNPUBackend::last_error(handle)[0] != '\0') return 31;
        if (!outputs_match(out_buf, expected)) return 32;
    }

    /* A second calling thread lazily creates its own context + view buffers and executes 0-ULP. */
    {
        bool thread_ok = false;
        std::thread th([&]() {
            TensorView tins[IO_COUNT];
            TensorView touts[IO_COUNT];
            uint8_t tb[IO_COUNT][IO_ELEMS];
            for (int i = 0; i < IO_COUNT; ++i) {
                fill_view(&tins[i], input.data() + static_cast<size_t>(i) * IO_ELEMS);
                fill_view(&touts[i], tb[i]);
            }
            EValueSpan ti{tins, IO_COUNT};
            EValueSpan to{touts, IO_COUNT};
            bool ok = true;
            for (int it = 0; it < 4; ++it) {
                std::memset(tb, 0, sizeof(tb));
                if (backend.execute(handle, ti, to) != LITENPU_OK ||
                    !outputs_match(tb, expected)) {
                    ok = false;
                    break;
                }
            }
            thread_ok = ok;
        });
        th.join();
        if (!thread_ok) return 33;
        if (handle->num_contexts != 2u) return 34;
        if (handle->contexts[1] == nullptr || handle->contexts[1]->in_views == nullptr ||
            handle->contexts[1]->out_views == nullptr) {
            return 35;
        }
    }

    /* Negative init with mismatched mock geometry must fail cleanly and not leak. */
    {
        BackendHandle *bad_handle = nullptr;
        ProcessedBlob bpb{blob.data(), blob.size()};
        std::vector<CompileSpec> bad_specs{
            {"device_uri", "mock://?features=0x3&onchip_kb=32"},
            {"fallback_policy", "disabled"},
        };
        if (backend.init(bpb, bad_specs, &bad_handle) != LITENPU_ERR_HW_CAPS_MISMATCH ||
            bad_handle != nullptr) return 36;
    }

    /* Multiple handles on one thread keep one TLS context each (hash lookup), and a
     * destroyed handle address reused by a new generation must not hit a stale TLS slot. */
    {
        BackendHandle *handle2 = nullptr;
        ProcessedBlob pb2{blob.data(), blob.size()};
        if (backend.init(pb2, specs, &handle2) != LITENPU_OK || handle2 == nullptr) return 37;
        for (int it = 0; it < 6; ++it) {
            BackendHandle *h = (it & 1) ? handle2 : handle;
            std::memset(out_buf, 0, sizeof(out_buf));
            if (backend.execute(h, in_sp, out_sp) != LITENPU_OK ||
                !outputs_match(out_buf, expected)) return 38;
        }
        if (handle->num_contexts != 2u || handle2->num_contexts != 1u) return 39;
        backend.destroy(handle2);

        backend.destroy(handle);
        handle = nullptr;
        BackendHandle *handle3 = nullptr;
        ProcessedBlob pb3{blob.data(), blob.size()};
        if (backend.init(pb3, specs, &handle3) != LITENPU_OK || handle3 == nullptr) return 40;
        std::memset(out_buf, 0, sizeof(out_buf));
        if (backend.execute(handle3, in_sp, out_sp) != LITENPU_OK ||
            !outputs_match(out_buf, expected)) return 41;
        if (handle3->num_contexts != 1u) return 42;
        backend.destroy(handle3);
    }
    std::printf("PASS ET_GT16_IO_0ULP\n");
    return 0;
}
"""


_ET_ALLOC_PROBE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <thread>
#include <vector>

#include "litenpu_et_backend.h"

#define IO_COUNT 17
#define IO_ELEMS 16
#define MOCK_URI "mock://?features=0x3&onchip_kb=64"

static int    g_on = 0;
static size_t g_new_count = 0u;
static size_t g_new_bytes = 0u;
static size_t g_pm_count = 0u;
static size_t g_pm_bytes = 0u;
static size_t g_heap_count = 0u;
static size_t g_heap_bytes = 0u;

extern "C" void *__real_malloc(size_t size);
extern "C" void *__real_calloc(size_t nmemb, size_t size);
extern "C" void *__real_realloc(void *ptr, size_t size);
extern "C" int   __real_posix_memalign(void **memptr, size_t alignment, size_t size);

static void record_new(size_t size)
{
    if (!g_on) return;
    g_new_count += 1u;
    g_new_bytes += size;
}
static void record_heap(size_t size)
{
    if (!g_on) return;
    g_heap_count += 1u;
    g_heap_bytes += size;
}
static void record_pm(size_t size)
{
    if (!g_on) return;
    g_pm_count += 1u;
    g_pm_bytes += size;
}

void *operator new(std::size_t n)
{
    record_new(n);
    void *p = __real_malloc(n == 0u ? 1u : n);
    if (p == nullptr) std::abort();
    return p;
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

extern "C" void *__wrap_malloc(size_t size)
{
    record_heap(size);
    return __real_malloc(size);
}
extern "C" void *__wrap_calloc(size_t nmemb, size_t size)
{
    record_heap(nmemb * size);
    return __real_calloc(nmemb, size);
}
extern "C" void *__wrap_realloc(void *ptr, size_t size)
{
    record_heap(size);
    return __real_realloc(ptr, size);
}
extern "C" int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size)
{
    record_pm(size);
    return __real_posix_memalign(memptr, alignment, size);
}

static void count_reset()
{
    g_new_count = 0u; g_new_bytes = 0u;
    g_pm_count = 0u; g_pm_bytes = 0u;
    g_heap_count = 0u; g_heap_bytes = 0u;
}
static void count_on() { g_on = 1; }
static void count_off() { g_on = 0; }

using litenpu::executorch::BackendHandle;
using litenpu::executorch::CompileSpec;
using litenpu::executorch::EValueSpan;
using litenpu::executorch::LiteNPUBackend;
using litenpu::executorch::ProcessedBlob;
using litenpu::executorch::ScalarType;
using litenpu::executorch::TensorView;

namespace {
bool read_file(const char *path, std::vector<uint8_t> *out)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto end = ifs.tellg();
    if (end < 0) return false;
    out->resize(static_cast<size_t>(end));
    ifs.seekg(0, std::ios::beg);
    if (!out->empty()) {
        ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(out->size()));
    }
    return static_cast<bool>(ifs) || ifs.eof();
}
void fill_view(TensorView *v, void *data)
{
    *v = TensorView{};
    v->data = data;
    v->dtype = ScalarType::Char;
    v->layout = LITENPU_IO_LAYOUT_RAW;
    v->ndim = 2u;
    v->shape[0] = 1;
    v->shape[1] = IO_ELEMS;
    v->byte_strides[0] = IO_ELEMS;
    v->byte_strides[1] = 1;
}
bool outputs_match(const uint8_t outs[IO_COUNT][IO_ELEMS], const std::vector<uint8_t> &expected)
{
    for (int i = 0; i < IO_COUNT; ++i) {
        if (std::memcmp(outs[i], expected.data() + static_cast<size_t>(i) * IO_ELEMS, IO_ELEMS) != 0) {
            return false;
        }
    }
    return true;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    std::vector<uint8_t> blob, input, expected;
    if (!read_file(argv[1], &blob) || blob.empty() ||
        !read_file(argv[2], &input) || input.size() != IO_COUNT * IO_ELEMS ||
        !read_file(argv[3], &expected) || expected.size() != IO_COUNT * IO_ELEMS) return 3;

    LiteNPUBackend backend;
    BackendHandle *handle = nullptr;
    ProcessedBlob pb{blob.data(), blob.size()};
    std::vector<CompileSpec> specs{{"device_uri", MOCK_URI}, {"fallback_policy", "disabled"}};
    if (backend.init(pb, specs, &handle) != LITENPU_OK || handle == nullptr) return 4;
    if (handle->contexts == nullptr || handle->contexts[0] == nullptr ||
        handle->contexts[0]->in_views == nullptr || handle->contexts[0]->out_views == nullptr) return 5;

    TensorView ins[IO_COUNT];
    TensorView outs[IO_COUNT];
    uint8_t out_buf[IO_COUNT][IO_ELEMS];
    for (int i = 0; i < IO_COUNT; ++i) {
        fill_view(&ins[i], input.data() + static_cast<size_t>(i) * IO_ELEMS);
        fill_view(&outs[i], out_buf[i]);
    }
    EValueSpan in_sp{ins, IO_COUNT};
    EValueSpan out_sp{outs, IO_COUNT};

    count_reset(); count_on();
    std::memset(out_buf, 0, sizeof(out_buf));
    const int first_rc = backend.execute(handle, in_sp, out_sp);
    count_off();
    const size_t first_new = g_new_count;
    const size_t first_pm = g_pm_count;
    std::printf("ET_ALLOC first_execute new_count=%zu new_bytes=%zu heap_count=%zu pm_count=%zu pm_bytes=%zu\n",
                g_new_count, g_new_bytes, g_heap_count, g_pm_count, g_pm_bytes);
    if (first_rc != LITENPU_OK || !outputs_match(out_buf, expected)) return 6;
    if (first_new != 0u || g_heap_count != 0u) return 8;
    if (first_pm > 2u) return 8;

    count_reset(); count_on();
    int rc = LITENPU_OK;
    for (int it = 0; it < 32; ++it) {
        std::memset(out_buf, 0, sizeof(out_buf));
        rc = backend.execute(handle, in_sp, out_sp);
        if (rc != LITENPU_OK) break;
    }
    count_off();
    const size_t repeat_new = g_new_count;
    const size_t repeat_new_bytes = g_new_bytes;
    const size_t repeat_heap = g_heap_count;
    const size_t repeat_pm = g_pm_count;
    std::printf("ET_ALLOC steady_repeat new_count=%zu new_bytes=%zu heap_count=%zu pm_count=%zu pm_bytes=%zu\n",
                g_new_count, g_new_bytes, g_heap_count, g_pm_count, g_pm_bytes);
    if (rc != LITENPU_OK || !outputs_match(out_buf, expected)) return 7;
    /* No adapter C++ new allocations per execute; the only remaining C posix_memalign calls
     * are the driver session's >16 IO tracking-list pairs (outside the adapter). */
    if (repeat_new != 0u || repeat_new_bytes != 0u || repeat_heap != 0u) return 8;
    if (repeat_pm > 64u) return 8;

    size_t thread_first_new = 0u;
    size_t thread_first_pm = 0u;
    size_t thread_repeat_new = 0u;
    size_t thread_repeat_new_bytes = 0u;
    size_t thread_repeat_heap = 0u;
    size_t thread_repeat_pm = 0u;
    bool thread_ok = false;
    std::thread th([&]() {
        TensorView tins[IO_COUNT];
        TensorView touts[IO_COUNT];
        uint8_t tb[IO_COUNT][IO_ELEMS];
        for (int i = 0; i < IO_COUNT; ++i) {
            fill_view(&tins[i], input.data() + static_cast<size_t>(i) * IO_ELEMS);
            fill_view(&touts[i], tb[i]);
        }
        EValueSpan ti{tins, IO_COUNT};
        EValueSpan to{touts, IO_COUNT};
        count_reset(); count_on();
        std::memset(tb, 0, sizeof(tb));
        const int trc = backend.execute(handle, ti, to);
        count_off();
        thread_first_new = g_new_count;
        thread_first_pm = g_pm_count;
        if (trc != LITENPU_OK || !outputs_match(tb, expected)) return;
        count_reset(); count_on();
        int trc2 = LITENPU_OK;
        for (int it = 0; it < 32; ++it) {
            std::memset(tb, 0, sizeof(tb));
            trc2 = backend.execute(handle, ti, to);
            if (trc2 != LITENPU_OK) break;
        }
        count_off();
        thread_repeat_new = g_new_count;
        thread_repeat_new_bytes = g_new_bytes;
        thread_repeat_heap = g_heap_count;
        thread_repeat_pm = g_pm_count;
        thread_ok = (trc2 == LITENPU_OK && outputs_match(tb, expected));
    });
    th.join();
    std::printf("ET_ALLOC thread_first_ctx_setup new_count=%zu pm_count=%zu thread_steady_repeat new_count=%zu new_bytes=%zu heap_count=%zu pm_count=%zu pm_bytes=%zu\n",
                thread_first_new, thread_first_pm, thread_repeat_new, thread_repeat_new_bytes,
                thread_repeat_heap, thread_repeat_pm, g_pm_bytes);
    if (!thread_ok || handle->num_contexts != 2u) return 9;
    if (thread_first_new == 0u) return 10;
    if (thread_repeat_new != 0u || thread_repeat_new_bytes != 0u || thread_repeat_heap != 0u) return 11;
    if (thread_repeat_pm > 64u) return 11;
    if (handle->contexts[1] == nullptr || handle->contexts[1]->in_views == nullptr ||
        handle->contexts[1]->out_views == nullptr) return 12;

    count_reset(); count_on();
    std::memset(out_buf, 0, sizeof(out_buf));
    rc = backend.execute(handle, in_sp, out_sp);
    count_off();
    std::printf("ET_ALLOC main_after_thread new_count=%zu new_bytes=%zu heap_count=%zu pm_count=%zu pm_bytes=%zu\n",
                g_new_count, g_new_bytes, g_heap_count, g_pm_count, g_pm_bytes);
    if (rc != LITENPU_OK || !outputs_match(out_buf, expected)) return 13;
    if (g_new_count != 0u || g_new_bytes != 0u || g_heap_count != 0u || g_pm_count > 2u) return 14;

    backend.destroy(handle);
    std::printf("PASS ET_GT16_IO_ALLOC\n");
    return 0;
}
"""


_ET_WRAPPER_PROBE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>
#include "litenpu_et_backend.h"

#define IO_COUNT 17
#define IO_ELEMS 16
#define MOCK_URI "mock://?features=0x3&onchip_kb=64"

namespace {
bool read_file(const char *path, std::vector<uint8_t> *out)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto end = ifs.tellg();
    if (end < 0) return false;
    out->resize(static_cast<size_t>(end));
    ifs.seekg(0, std::ios::beg);
    if (!out->empty()) {
        ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(out->size()));
    }
    return static_cast<bool>(ifs) || ifs.eof();
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    executorch::runtime::runtime_init();
    std::vector<uint8_t> blob, input, expected;
    if (!read_file(argv[1], &blob) || blob.empty() ||
        !read_file(argv[2], &input) || input.size() != IO_COUNT * IO_ELEMS ||
        !read_file(argv[3], &expected) || expected.size() != IO_COUNT * IO_ELEMS) return 3;

    uint8_t arena[8192];
    executorch::runtime::MemoryAllocator alloc(sizeof(arena), arena);
    executorch::runtime::BackendInitContext init_ctx(&alloc);
    auto free_cb = [](void *ctx, void *data, size_t) {
        auto *vec = static_cast<std::vector<uint8_t> *>(ctx);
        if (data != nullptr) std::memset(data, 0x55u, 16u);
        if (vec != nullptr) vec->clear();
    };
    executorch::runtime::FreeableBuffer fb(blob.data(), blob.size(), free_cb, &blob);
    const char *uri = MOCK_URI;
    const char *pol = "disabled";
    executorch::runtime::CompileSpec specs[2] = {
        {"device_uri", {const_cast<char *>(uri), std::strlen(uri)}},
        {"fallback_policy", {const_cast<char *>(pol), std::strlen(pol)}},
    };
    litenpu::executorch::LiteNPUETBackend et_be;
    auto res = et_be.init(init_ctx, &fb, {specs, 2});
    if (!res.ok()) return 4;

    using executorch::aten::ScalarType;
    using executorch::aten::Tensor;
    using executorch::aten::TensorImpl;
    std::unique_ptr<TensorImpl> in_impl[IO_COUNT];
    std::unique_ptr<TensorImpl> out_impl[IO_COUNT];
    std::unique_ptr<Tensor> in_tensor[IO_COUNT];
    std::unique_ptr<Tensor> out_tensor[IO_COUNT];
    executorch::runtime::EValue *args[IO_COUNT * 2u];
    uint8_t out_buf[IO_COUNT][IO_ELEMS];
    executorch::aten::TensorImpl::SizesType sizes[2] = {1, IO_ELEMS};
    for (int i = 0; i < IO_COUNT; ++i) {
        in_impl[i].reset(new TensorImpl(
            ScalarType::Char, 2, sizes,
            const_cast<uint8_t *>(input.data() + static_cast<size_t>(i) * IO_ELEMS),
            nullptr, nullptr));
        out_impl[i].reset(new TensorImpl(
            ScalarType::Char, 2, sizes, out_buf[i], nullptr, nullptr));
        in_tensor[i].reset(new Tensor(in_impl[i].get()));
        out_tensor[i].reset(new Tensor(out_impl[i].get()));
        args[i] = new executorch::runtime::EValue(*in_tensor[i]);
        args[IO_COUNT + i] = new executorch::runtime::EValue(*out_tensor[i]);
    }

    executorch::runtime::BackendExecutionContext exec_ctx;
    std::memset(out_buf, 0, sizeof(out_buf));
    auto rc = et_be.execute(exec_ctx, res.get(), {args, IO_COUNT * 2u});
    if (rc != executorch::runtime::Error::Ok) return 5;
    for (int i = 0; i < IO_COUNT; ++i) {
        if (std::memcmp(out_buf[i], expected.data() + static_cast<size_t>(i) * IO_ELEMS,
                        IO_ELEMS) != 0) return 6;
    }
    auto bad_rc = et_be.execute(exec_ctx, res.get(), {args, IO_COUNT * 2u - 1u});
    if (bad_rc != executorch::runtime::Error::InvalidArgument) return 7;
    {
        auto *bh = static_cast<litenpu::executorch::BackendHandle *>(res.get());
        const char *err = litenpu::executorch::LiteNPUBackend::last_error(bh);
        if (err == nullptr || std::strstr(err, "mismatch") == nullptr) return 7;
    }
    std::memset(out_buf, 0, sizeof(out_buf));
    if (et_be.execute(exec_ctx, res.get(), {args, IO_COUNT * 2u}) != executorch::runtime::Error::Ok) return 7;
    for (int i = 0; i < IO_COUNT; ++i) {
        if (std::memcmp(out_buf[i], expected.data() + static_cast<size_t>(i) * IO_ELEMS,
                        IO_ELEMS) != 0) return 7;
    }
    {
        auto *bh = static_cast<litenpu::executorch::BackendHandle *>(res.get());
        if (litenpu::executorch::LiteNPUBackend::last_error(bh)[0] != '\0') return 7;
    }
    for (int i = 0; i < IO_COUNT * 2; ++i) delete args[i];
    et_be.destroy(res.get());
    std::printf("PASS ET_BACKEND_INTERFACE_GT16_IO\n");
    return 0;
}
"""


_ORT_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_custom_op.h"

#define IO_COUNT 17
#define IO_ELEMS 16

struct OrtStatus {
    OrtErrorCode code;
    char msg[256];
};
struct OrtTensorTypeAndShapeInfo {
    ONNXTensorElementDataType dtype;
    size_t ndim;
    int64_t dims[4];
};
struct OrtValue {
    struct OrtTensorTypeAndShapeInfo tsi;
    void *data;
};
struct OrtKernelInfo {
    const uint8_t *pkg;
    size_t pkg_len;
};
struct OrtKernelContext {
    size_t num_in;
    size_t num_out;
    struct OrtValue *in_vals[IO_COUNT];
    struct OrtValue *out_vals[IO_COUNT];
};

#ifdef PROBE_WRAP_ALLOC
static int    g_on = 0;
static size_t g_heap_count = 0u;
static size_t g_heap_bytes = 0u;
static size_t g_pm_count = 0u;
static size_t g_pm_bytes = 0u;
extern void *__real_malloc(size_t size);
extern void *__real_calloc(size_t nmemb, size_t size);
extern void *__real_realloc(void *ptr, size_t size);
extern int   __real_posix_memalign(void **memptr, size_t alignment, size_t size);
static void record_heap(size_t size)
{
    if (!g_on) return;
    g_heap_count += 1u;
    g_heap_bytes += size;
}
static void record_pm(size_t size)
{
    if (!g_on) return;
    g_pm_count += 1u;
    g_pm_bytes += size;
}
void *__wrap_malloc(size_t size) { record_heap(size); return __real_malloc(size); }
void *__wrap_calloc(size_t nmemb, size_t size)
{
    record_heap(nmemb * size);
    return __real_calloc(nmemb, size);
}
void *__wrap_realloc(void *ptr, size_t size) { record_heap(size); return __real_realloc(ptr, size); }
int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size)
{
    record_pm(size);
    return __real_posix_memalign(memptr, alignment, size);
}
static void count_reset(void)
{
    g_heap_count = 0u; g_heap_bytes = 0u;
    g_pm_count = 0u; g_pm_bytes = 0u;
}
static void count_on(void) { g_on = 1; }
static void count_off(void) { g_on = 0; }
#else
static void count_reset(void) {}
static void count_on(void) {}
static void count_off(void) {}
static size_t g_heap_count = 0u;
static size_t g_heap_bytes = 0u;
#endif

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    fseek(fp, 0L, SEEK_END);
    sz = ftell(fp);
    rewind(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static OrtStatus *ORT_API_CALL fake_create_status(OrtErrorCode code, const char *msg)
{
    OrtStatus *s = (OrtStatus *)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->code = code;
    snprintf(s->msg, sizeof(s->msg), "%s", msg != NULL ? msg : "");
    return s;
}
static OrtErrorCode ORT_API_CALL fake_err_code(const OrtStatus *s) { return s != NULL ? s->code : ORT_OK; }
static const char *ORT_API_CALL fake_err_msg(const OrtStatus *s) { return s != NULL ? s->msg : ""; }
static void ORT_API_CALL fake_rel_status(OrtStatus *s) { free(s); }

static OrtStatus *ORT_API_CALL fake_attr_string(
    const OrtKernelInfo *info, const char *name, char *out, size_t *sz)
{
    if (strcmp(name, "device_uri") == 0) {
        const char *u = "mock://?features=0x3&onchip_kb=64";
        size_t n = strlen(u) + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, u, n);
        *sz = n;
        return NULL;
    }
    if (strcmp(name, "fallback_policy") == 0) {
        const char *p = "disabled";
        size_t n = strlen(p) + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, p, n);
        *sz = n;
        return NULL;
    }
    if (strcmp(name, "litenpu_pkg_blob") == 0) {
        size_t n = info->pkg_len + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, info->pkg, info->pkg_len);
        out[info->pkg_len] = '\0';
        *sz = n;
        return NULL;
    }
    return fake_create_status(ORT_FAIL, "missing attr");
}

static OrtStatus *ORT_API_CALL fake_get_tsi(const OrtValue *v, OrtTensorTypeAndShapeInfo **out)
{
    *out = (OrtTensorTypeAndShapeInfo *)(void *)&v->tsi;
    return NULL;
}
static void ORT_API_CALL fake_rel_tsi(OrtTensorTypeAndShapeInfo *t) { (void)t; }
static OrtStatus *ORT_API_CALL fake_get_et(
    const OrtTensorTypeAndShapeInfo *t, ONNXTensorElementDataType *out)
{
    *out = t->dtype;
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_get_dc(const OrtTensorTypeAndShapeInfo *t, size_t *out)
{
    *out = t->ndim;
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_get_dims(
    const OrtTensorTypeAndShapeInfo *t, int64_t *dims, size_t ndim)
{
    size_t i;
    for (i = 0u; i < ndim && i < 4u; ++i) dims[i] = t->dims[i];
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_get_count(const OrtTensorTypeAndShapeInfo *t, size_t *out)
{
    size_t i, total = 1u;
    for (i = 0u; i < t->ndim && i < 4u; ++i) total *= (size_t)t->dims[i];
    *out = total;
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_get_data(OrtValue *v, void **out)
{
    *out = v->data;
    return NULL;
}
static int g_fail_in_count = 0;
static int g_fail_out_count = 0;
static OrtStatus *ORT_API_CALL fake_in_count(const OrtKernelContext *c, size_t *out)
{
    if (g_fail_in_count) {
        return fake_create_status(ORT_FAIL, "fake input count failure");
    }
    *out = c->num_in;
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_out_count(const OrtKernelContext *c, size_t *out)
{
    if (g_fail_out_count) {
        return fake_create_status(ORT_FAIL, "fake output count failure");
    }
    *out = c->num_out;
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_get_in(const OrtKernelContext *c, size_t i, const OrtValue **out)
{
    if (i >= c->num_in) return fake_create_status(ORT_INVALID_ARGUMENT, "bad input index");
    *out = c->in_vals[i];
    return NULL;
}
static OrtStatus *ORT_API_CALL fake_get_out(
    OrtKernelContext *c, size_t i, const int64_t *dims, size_t ndim, OrtValue **out)
{
    OrtValue *v;
    size_t d;
    if (i >= c->num_out) return fake_create_status(ORT_INVALID_ARGUMENT, "bad output index");
    v = c->out_vals[i];
    v->tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    v->tsi.ndim = ndim;
    for (d = 0u; d < ndim && d < 4u; ++d) v->tsi.dims[d] = dims[d];
    *out = v;
    return NULL;
}

static const OrtApi g_fake_api = {
    .CreateStatus                  = fake_create_status,
    .GetErrorCode                  = fake_err_code,
    .GetErrorMessage               = fake_err_msg,
    .ReleaseStatus                 = fake_rel_status,
    .GetTensorMutableData          = fake_get_data,
    .GetTensorElementType          = fake_get_et,
    .GetDimensionsCount            = fake_get_dc,
    .GetDimensions                 = fake_get_dims,
    .GetTensorShapeElementCount    = fake_get_count,
    .GetTensorTypeAndShape         = fake_get_tsi,
    .KernelInfoGetAttribute_string = fake_attr_string,
    .KernelContext_GetInputCount   = fake_in_count,
    .KernelContext_GetOutputCount  = fake_out_count,
    .KernelContext_GetInput        = fake_get_in,
    .KernelContext_GetOutput       = fake_get_out,
    .ReleaseTensorTypeAndShapeInfo = fake_rel_tsi,
};

static void fill_view(litenpu_tensor_view_t *v, void *data)
{
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = LITENPU_DTYPE_INT8;
    v->layout = LITENPU_IO_LAYOUT_RAW;
    v->ndim = 2u;
    v->shape[0] = 1;
    v->shape[1] = IO_ELEMS;
    v->byte_strides[0] = IO_ELEMS;
    v->byte_strides[1] = 1;
}

static int outputs_match(const uint8_t outs[IO_COUNT][IO_ELEMS], const uint8_t *expected)
{
    int i;
    for (i = 0; i < IO_COUNT; ++i) {
        if (memcmp(outs[i], expected + (size_t)i * IO_ELEMS, IO_ELEMS) != 0) return 0;
    }
    return 1;
}

int main(int argc, char **argv)
{
    uint8_t *pkg = NULL, *input = NULL, *expected = NULL;
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    litenpu_tensor_view_t inv[IO_COUNT], outv[IO_COUNT];
    uint8_t out_buf[IO_COUNT][IO_ELEMS];
    litenpu_run_stats_t stats;
    litenpu_ort_kernel_t *kern = NULL;
    int rc, i, it;

    if (argc != 4) return 2;
    pkg = read_file(argv[1], &pkg_len);
    input = read_file(argv[2], &in_len);
    expected = read_file(argv[3], &exp_len);
    if (pkg == NULL || input == NULL || expected == NULL ||
        pkg_len == 0u || in_len != (size_t)IO_COUNT * IO_ELEMS ||
        exp_len != (size_t)IO_COUNT * IO_ELEMS) return 3;

    for (i = 0; i < IO_COUNT; ++i) {
        fill_view(&inv[i], input + (size_t)i * IO_ELEMS);
        fill_view(&outv[i], out_buf[i]);
    }

    /* Direct C kernel API path (caller-owned views). */
    rc = litenpu_ort_custom_op_create(
        "mock://?features=0x3&onchip_kb=64", pkg, pkg_len,
        LITENPU_FALLBACK_DISABLED, &kern);
    if (rc != LITENPU_OK || kern == NULL) return 4;
    if (litenpu_ort_custom_op_num_inputs(kern) != IO_COUNT ||
        litenpu_ort_custom_op_num_outputs(kern) != IO_COUNT) return 5;

    for (it = 0; it < 4; ++it) {
        memset(out_buf, 0, sizeof(out_buf));
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_ort_custom_op_compute(kern, inv, IO_COUNT, outv, IO_COUNT, &stats);
        if (rc != LITENPU_OK || stats.total_layers != IO_COUNT ||
            stats.hw_layers != IO_COUNT || stats.cpu_fallback_layers != 0u ||
            !outputs_match(out_buf, expected)) return 6;
        if (litenpu_ort_custom_op_last_error(kern)[0] != '\0') return 7;
    }
    {
        litenpu_batch_item_t item;
        item.inputs = inv;
        item.num_in = IO_COUNT;
        item.outputs = outv;
        item.num_out = IO_COUNT;
        memset(out_buf, 0, sizeof(out_buf));
        rc = litenpu_ort_custom_op_compute_batch(kern, &item, 1u, 0u, &stats);
        if (rc != LITENPU_OK || !outputs_match(out_buf, expected)) return 8;
    }
    /* Direct-C error preservation: failed compute records error, next success clears it. */
    {
        litenpu_tensor_view_t bad_inv = inv[0];
        bad_inv.data = NULL;
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_ort_custom_op_compute(kern, &bad_inv, 1u, &outv[0], 1u, &stats);
        if (rc == LITENPU_OK) return 17;
        if (litenpu_ort_custom_op_last_error(kern)[0] == '\0') return 17;
        memset(out_buf, 0, sizeof(out_buf));
        rc = litenpu_ort_custom_op_compute(kern, inv, IO_COUNT, outv, IO_COUNT, &stats);
        if (rc != LITENPU_OK || !outputs_match(out_buf, expected)) return 17;
        if (litenpu_ort_custom_op_last_error(kern)[0] != '\0') return 17;
    }
    litenpu_ort_custom_op_destroy(kern);
    kern = NULL;

    /* Kernel-pool KernelComputeV2 path with >16 IO slot-owned view buffers. */
    {
        const OrtCustomOp *op = litenpu_ort_get_custom_op_descriptor();
        struct OrtKernelInfo kinfo;
        struct OrtValue in_vals[IO_COUNT];
        struct OrtValue out_vals[IO_COUNT];
        struct OrtKernelContext kctx;
        uint8_t pool_out[IO_COUNT][IO_ELEMS];
        void *kernel = NULL;
        OrtStatus *st = NULL;
        size_t first_count, first_bytes;

        kinfo.pkg = pkg;
        kinfo.pkg_len = pkg_len;
        st = op->CreateKernelV2(op, &g_fake_api, &kinfo, &kernel);
        if (st != NULL) { fake_rel_status(st); return 9; }
        if (kernel == NULL) return 10;

        memset(&kctx, 0, sizeof(kctx));
        kctx.num_in = IO_COUNT;
        kctx.num_out = IO_COUNT;
        for (i = 0; i < IO_COUNT; ++i) {
            memset(&in_vals[i], 0, sizeof(in_vals[i]));
            in_vals[i].tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
            in_vals[i].tsi.ndim = 2u;
            in_vals[i].tsi.dims[0] = 1;
            in_vals[i].tsi.dims[1] = IO_ELEMS;
            in_vals[i].data = input + (size_t)i * IO_ELEMS;
            memset(&out_vals[i], 0, sizeof(out_vals[i]));
            out_vals[i].tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
            out_vals[i].tsi.ndim = 2u;
            out_vals[i].tsi.dims[0] = 1;
            out_vals[i].tsi.dims[1] = IO_ELEMS;
            out_vals[i].data = pool_out[i];
            kctx.in_vals[i] = &in_vals[i];
            kctx.out_vals[i] = &out_vals[i];
        }

        count_reset();
        count_on();
        memset(pool_out, 0, sizeof(pool_out));
        st = op->KernelComputeV2(kernel, &kctx);
        count_off();
        first_count = g_heap_count;
        first_bytes = g_heap_bytes;
#ifdef PROBE_WRAP_ALLOC
        printf("ORT_ALLOC first_pool_compute heap_count=%zu heap_bytes=%zu pm_count=%zu pm_bytes=%zu\n",
               g_heap_count, g_heap_bytes, g_pm_count, g_pm_bytes);
#else
        (void)first_count;
        (void)first_bytes;
#endif
        if (st != NULL) { fake_rel_status(st); return 11; }
        if (!outputs_match(pool_out, expected)) return 12;

        count_reset();
        count_on();
        for (it = 0; it < 8; ++it) {
            memset(pool_out, 0, sizeof(pool_out));
            st = op->KernelComputeV2(kernel, &kctx);
            if (st != NULL) break;
        }
        count_off();
#ifdef PROBE_WRAP_ALLOC
        printf("ORT_ALLOC steady_pool_compute heap_count=%zu heap_bytes=%zu pm_count=%zu pm_bytes=%zu\n",
               g_heap_count, g_heap_bytes, g_pm_count, g_pm_bytes);
        /* The ORT adapter itself performs no malloc/calloc/realloc in KernelComputeV2;
         * remaining posix_memalign calls are the driver session's >16 IO tracking lists. */
        if (first_count != 0u || first_bytes != 0u || g_heap_count != 0u || g_heap_bytes != 0u) {
            if (st != NULL) fake_rel_status(st);
            return 13;
        }
        if (g_pm_count > 16u) {
            if (st != NULL) fake_rel_status(st);
            return 13;
        }
#else
        if (g_heap_count != 0u || g_heap_bytes != 0u) return 13;
        (void)first_count;
        (void)first_bytes;
#endif
        if (st != NULL) { fake_rel_status(st); return 14; }
        if (!outputs_match(pool_out, expected)) return 15;

        /* Wrong input count must fail deterministically through the kernel status API. */
        kctx.num_in = IO_COUNT - 1u;
        st = op->KernelComputeV2(kernel, &kctx);
        if (st == NULL || fake_err_code(st) == ORT_OK) return 16;
        if (strstr(litenpu_ort_custom_op_last_error(kernel), "IO count mismatch") == NULL) return 16;
        fake_rel_status(st);
        kctx.num_in = IO_COUNT;

        /* Early ORT-context API failures and NULL context must record last_error too. */
        g_fail_in_count = 1;
        st = op->KernelComputeV2(kernel, &kctx);
        g_fail_in_count = 0;
        if (st == NULL || fake_err_code(st) == ORT_OK) return 17;
        if (strstr(litenpu_ort_custom_op_last_error(kernel), "fake input count failure") == NULL) {
            return 17;
        }
        fake_rel_status(st);
        g_fail_out_count = 1;
        st = op->KernelComputeV2(kernel, &kctx);
        g_fail_out_count = 0;
        if (st == NULL || fake_err_code(st) == ORT_OK) return 17;
        if (strstr(litenpu_ort_custom_op_last_error(kernel), "fake output count failure") == NULL) {
            return 17;
        }
        fake_rel_status(st);
        st = op->KernelComputeV2(kernel, NULL);
        if (st == NULL || fake_err_code(st) == ORT_OK) return 17;
        if (strstr(litenpu_ort_custom_op_last_error(kernel), "NULL OrtKernelContext") == NULL) {
            return 17;
        }
        fake_rel_status(st);
        memset(pool_out, 0, sizeof(pool_out));
        st = op->KernelComputeV2(kernel, &kctx);
        if (st != NULL) { fake_rel_status(st); return 17; }
        if (!outputs_match(pool_out, expected)) return 17;
        if (litenpu_ort_custom_op_last_error(kernel)[0] != '\0') return 17;

        op->KernelDestroy(kernel);
    }

    free(pkg);
    free(input);
    free(expected);
    printf("PASS ORT_GT16_IO_DIRECT_POOL_0ULP\n");
    return 0;
}
"""


class TestAdapterIoLimits(unittest.TestCase):
    """Focused >16 IO adapter tests for ExecuTorch and ONNX Runtime."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._work = get_build_dir("refactor", "P6", "ADP_ET_FOLLOWUP", "work")
        cls._work.mkdir(parents=True, exist_ok=True)
        cls._driver = cls._build_mock_driver()
        cls._build_fixture()

    @classmethod
    def _build_mock_driver(cls) -> Path:
        drv_dir = cls._work / "driver_mock"
        mk = _run(
            ["make", "-C", str(_REPO_ROOT / "driver"), "all",
             f"OUT_DIR={drv_dir}", "LITENPU_ENABLE_MOCK_BACKEND=1",
             f"-j{os.cpu_count() or 4}"],
            timeout=120,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"mock driver build failed:\n{mk.stdout}\n{mk.stderr}")
        lib = drv_dir / "liblitenpu.a"
        if not lib.is_file():
            raise RuntimeError(f"mock driver archive missing: {lib}")
        return lib

    @classmethod
    def _build_fixture(cls) -> None:
        cfg = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
        builder = OnnxQDQGraphBuilder("adapter_io17", act_dtype=DType.INT8)
        in_vis = []
        out_vis = []
        for i in range(_IO_COUNT):
            xin = f"X{i}"
            x_dq = builder.qdq(xin, f"in{i}", 0.04, -3)
            y = builder.apply_act_qdq(x_dq, f"relu{i}", 0.05 + 0.001 * i, 0, "relu")
            in_vis.append(helper.make_tensor_value_info(xin, TensorProto.FLOAT, [1, _IO_ELEMS]))
            out_vis.append(helper.make_tensor_value_info(y, TensorProto.FLOAT, [1, _IO_ELEMS]))
        graph = helper.make_graph(builder.nodes, "adapter_io17", in_vis, out_vis, initializer=builder.inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        model.ir_version = 10
        onnx.checker.check_model(model)

        compiled = compile_onnx_to_package(model, hw_config=cfg)
        if len(compiled.graph_ir.input_names) != _IO_COUNT or len(compiled.graph_ir.output_names) != _IO_COUNT:
            raise RuntimeError("17-in/17-out compile did not preserve IO arity")
        if compiled.header.num_io_bindings != 2 * _IO_COUNT:
            raise RuntimeError(f"unexpected IO binding count {compiled.header.num_io_bindings}")

        cls._cfg = cfg
        cls._compiled = compiled
        cls._etlt_blob = compile_subgraph_to_delegate_blob(model, hw_config=cfg, fallback_policy="disabled")
        cls._pkg_path = cls._work / "io17.pkg.bin"
        cls._etlt_path = cls._work / "io17.etlt.bin"
        cls._in_path = cls._work / "io17_in_q.bin"
        cls._ref_path = cls._work / "io17_expected_q.bin"
        cls._pkg_path.write_bytes(compiled.pkg_bytes)
        cls._etlt_path.write_bytes(cls._etlt_blob)

        q_in = np.zeros((_IO_COUNT, _IO_ELEMS), dtype=np.int8)
        for i in range(_IO_COUNT):
            for j in range(_IO_ELEMS):
                q_in[i, j] = ((i * 5 + j * 3) % 31) - 15
        q_inputs = {
            compiled.graph_ir.input_names[i]: q_in[i].reshape(1, _IO_ELEMS)
            for i in range(_IO_COUNT)
        }
        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
        emu_outs = emu.run_multi(q_inputs)
        out_bindings = [bd for bd in compiled.io_bindings if int(bd.direction) == 1]
        if len(out_bindings) != _IO_COUNT:
            raise RuntimeError("expected 17 output bindings")
        ref_chunks = []
        for idx, bd in enumerate(out_bindings):
            key = bd.name if bd.name in emu_outs else compiled.graph_ir.output_names[idx]
            ref_chunks.append(np.asarray(emu_outs[key], dtype=np.int8).reshape(-1).tobytes())
        ref_bytes = b"".join(ref_chunks)
        if len(ref_bytes) != _IO_COUNT * _IO_ELEMS:
            raise RuntimeError(f"unexpected reference size {len(ref_bytes)}")
        cls._in_path.write_bytes(q_in.tobytes())
        cls._ref_path.write_bytes(ref_bytes)

    def _tools(self) -> tuple[str, str, str]:
        cc = shutil.which(os.environ.get("CC", "gcc") or "gcc")
        cxx = shutil.which(os.environ.get("CXX", "g++") or "g++")
        self.assertIsNotNone(cc, "host C compiler required")
        self.assertIsNotNone(cxx, "host C++ compiler required")
        return cc, cxx, str(get_driver_include_dir())

    def test_01_et_adapter_gt16_io_0ulp_errors_and_threads(self) -> None:
        """ExecuTorch standalone adapter executes 17-in/17-out model 0-ULP with ASAN+UBSAN."""
        _, cxx, inc_dir = self._tools()
        work = self._work / "et_standalone"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_et_io17.cpp", _ET_STANDALONE_PROBE_CPP)
        adapter_obj = work / "litenpu_et_backend.o"
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        comp_adapter = _run([
            cxx, "-std=c++17", "-O1", "-g",
            "-fsanitize=address,undefined", "-fno-exceptions", "-fno-rtti",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-c", str(et_dir / "litenpu_et_backend.cpp"),
            "-o", str(adapter_obj),
        ])
        self.assertEqual(comp_adapter.returncode, 0, f"ET adapter compile failed:\n{comp_adapter.stderr}")
        bin_path = work / "probe_et_io17"
        comp = _run([
            cxx, "-std=c++17", "-O1", "-g",
            "-fsanitize=address,undefined",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            str(src), str(adapter_obj),
            "-Wl,--whole-archive", str(self._driver), "-Wl,--no-whole-archive",
            "-pthread", "-lm", "-o", str(bin_path),
        ])
        self.assertEqual(comp.returncode, 0, f"ET standalone probe compile failed:\n{comp.stderr}")
        run = _run(
            [str(bin_path), str(self._etlt_path), str(self._in_path), str(self._ref_path)],
            env={**get_tool_env(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"},
            timeout=60,
        )
        self.assertEqual(run.returncode, 0, f"ET standalone probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS ET_GT16_IO_0ULP", run.stdout)

    def test_02_et_adapter_gt16_io_no_per_execute_alloc(self) -> None:
        """Per-context ET view buffers are setup-allocated and reused with zero per-execute heap alloc."""
        _, cxx, inc_dir = self._tools()
        work = self._work / "et_alloc"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_et_io17_alloc.cpp", _ET_ALLOC_PROBE_CPP)
        adapter_obj = work / "litenpu_et_backend.o"
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        comp_adapter = _run([
            cxx, "-std=c++17", "-O1", "-g", "-fno-exceptions", "-fno-rtti",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-c", str(et_dir / "litenpu_et_backend.cpp"),
            "-o", str(adapter_obj),
        ])
        self.assertEqual(comp_adapter.returncode, 0, f"ET alloc adapter compile failed:\n{comp_adapter.stderr}")
        bin_path = work / "probe_et_io17_alloc"
        comp = _run([
            cxx, "-std=c++17", "-O1", "-g",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            str(src), str(adapter_obj),
            "-Wl,--whole-archive", str(self._driver), "-Wl,--no-whole-archive",
            "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign",
            "-pthread", "-lm", "-o", str(bin_path),
        ])
        self.assertEqual(comp.returncode, 0, f"ET alloc probe compile failed:\n{comp.stderr}")
        run = _run(
            [str(bin_path), str(self._etlt_path), str(self._in_path), str(self._ref_path)],
            timeout=60,
        )
        self.assertEqual(run.returncode, 0, f"ET alloc probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS ET_GT16_IO_ALLOC", run.stdout)
        self.assertIn("ET_ALLOC steady_repeat new_count=0 new_bytes=0 heap_count=0", run.stdout)
        self.assertIn("thread_steady_repeat new_count=0 new_bytes=0 heap_count=0", run.stdout)

    def test_03_et_backend_interface_wrapper_gt16_io_0ulp(self) -> None:
        """LiteNPUETBackend wrapper handles 34 total IO args (context-owned wrapper view buffer)."""
        _, cxx, inc_dir = self._tools()
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        et_src = get_build_dir("executorch_src")
        et_x86 = get_build_dir("verify_p4_et_x86")
        if not et_x86.is_dir():
            et_x86 = _REPO_ROOT / "build" / "verify_p4_et_x86"
        if not et_src.is_dir():
            et_src = _REPO_ROOT / "build" / "executorch_src"
        et_src_link = et_x86 / "_et_src_link"
        et_exec_lib = et_x86 / "cmake_build" / "libexecutorch.a"
        et_core_lib = et_x86 / "cmake_build" / "libexecutorch_core.a"
        et_cmake_include = et_x86 / "cmake_build" / "include"
        self.assertTrue(
            et_src_link.is_dir() and et_exec_lib.is_file() and
            et_core_lib.is_file() and et_cmake_include.is_dir(),
            "ExecuTorch x86 runtime artifacts are required for wrapper >16 IO test",
        )
        work = self._work / "et_wrapper"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_et_wrapper_io17.cpp", _ET_WRAPPER_PROBE_CPP)
        bin_path = work / "probe_et_wrapper_io17"
        comp = _run([
            cxx, "-std=c++17", "-O2", "-fno-exceptions", "-fno-rtti",
            "-DEXECUTORCH_HEADER_AVAILABLE",
            "-DC10_USING_CUSTOM_GENERATED_MACROS",
            "-DET_LOG_ENABLED=0",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-isystem", str(et_src_link),
            "-isystem", str(et_src / "runtime" / "core" / "portable_type" / "c10"),
            "-isystem", str(et_cmake_include),
            str(src), str(et_dir / "litenpu_et_backend.cpp"),
            "-Wl,--whole-archive",
            str(et_exec_lib), str(self._driver),
            "-Wl,--no-whole-archive",
            str(et_core_lib),
            "-pthread", "-lm", "-o", str(bin_path),
        ], timeout=180)
        self.assertEqual(comp.returncode, 0, f"ET wrapper probe compile failed:\n{comp.stderr}")
        run = _run(
            [str(bin_path), str(self._etlt_path), str(self._in_path), str(self._ref_path)],
            timeout=60,
        )
        self.assertEqual(run.returncode, 0, f"ET wrapper probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS ET_BACKEND_INTERFACE_GT16_IO", run.stdout)

    def test_04_ort_custom_op_gt16_io_direct_and_pool_0ulp(self) -> None:
        """ORT adapter handles 17-in/17-out direct C and pool KernelComputeV2 paths 0-ULP."""
        cc, _, inc_dir = self._tools()
        ort_dir = _REPO_ROOT / "adapters" / "onnxruntime"
        work = self._work / "ort_io17"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_ort_io17.c", _ORT_PROBE_C)

        common_srcs = [
            str(src), str(ort_dir / "litenpu_ort_custom_op.c"),
            "-Wl,--whole-archive", str(self._driver), "-Wl,--no-whole-archive",
            "-pthread", "-lm",
        ]
        base_flags = [
            cc, "-std=c99", "-O1", "-g",
            "-DLITENPU_ORT_FORCE_FALLBACK_ABI=1",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{ort_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
        ]

        # ASAN+UBSAN run for 0-ULP + clean create/destroy lifecycle.
        asan_bin = work / "probe_ort_io17_asan"
        comp_asan = _run(base_flags + [
            "-fsanitize=address,undefined",
            *common_srcs, "-o", str(asan_bin),
        ])
        self.assertEqual(comp_asan.returncode, 0, f"ORT ASAN probe compile failed:\n{comp_asan.stderr}")
        run_asan = _run(
            [str(asan_bin), str(self._pkg_path), str(self._in_path), str(self._ref_path)],
            env={**get_tool_env(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"},
            timeout=60,
        )
        self.assertEqual(run_asan.returncode, 0, f"ORT ASAN probe failed:\n{run_asan.stdout}\n{run_asan.stderr}")
        self.assertIn("PASS ORT_GT16_IO_DIRECT_POOL_0ULP", run_asan.stdout)

        # Allocation-wrapper run for pool slot-owned view buffer reuse.
        alloc_bin = work / "probe_ort_io17_alloc"
        comp_alloc = _run(base_flags + [
            "-DPROBE_WRAP_ALLOC=1",
            *common_srcs,
            "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign",
            "-o", str(alloc_bin),
        ])
        self.assertEqual(comp_alloc.returncode, 0, f"ORT alloc probe compile failed:\n{comp_alloc.stderr}")
        run_alloc = _run(
            [str(alloc_bin), str(self._pkg_path), str(self._in_path), str(self._ref_path)],
            timeout=60,
        )
        self.assertEqual(run_alloc.returncode, 0, f"ORT alloc probe failed:\n{run_alloc.stdout}\n{run_alloc.stderr}")
        self.assertIn("PASS ORT_GT16_IO_DIRECT_POOL_0ULP", run_alloc.stdout)
        self.assertIn("ORT_ALLOC steady_pool_compute heap_count=0 heap_bytes=0", run_alloc.stdout)

    def test_05_shared_adapter_io_header_strict_c99_cpp17(self) -> None:
        """Shared adapter IO header compiles strict C99/C++17 and replaces ORT/ET duplicates."""
        cc, cxx, inc_dir = self._tools()
        work = self._work / "adapter_io_common"
        work.mkdir(parents=True, exist_ok=True)
        unit_source = (
            '#include <stdint.h>\n'
            '#include "litenpu.h"\n'
            '#include "litenpu_adapter_io.h"\n'
            'int litenpu_adapter_header_only_probe(void)\n'
            '{\n'
            '    return (int)litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_INT8) +\n'
            '           (int)litenpu_adapter_hw_uri_count();\n'
            '}\n'
        )
        for lang, tool, std, ext in (
            ("c99", cc, "-std=c99", "c"),
            ("cpp17", cxx, "-std=c++17", "cpp"),
        ):
            with self.subTest(lang=lang):
                unit = work / f"adapter_io_only.{ext}"
                obj = work / f"adapter_io_only_{lang}.o"
                unit.write_text(unit_source, encoding="utf-8")
                comp = _run([
                    tool, std, "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    f"-I{inc_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
                    "-c", str(unit), "-o", str(obj),
                ])
                self.assertEqual(
                    comp.returncode, 0,
                    f"shared adapter IO header strict {lang} compile failed:\n{comp.stderr}",
                )

        ort_src = (_REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c").read_text(
            encoding="utf-8"
        )
        et_src = (_REPO_ROOT / "adapters" / "executorch" / "litenpu_et_backend.cpp").read_text(
            encoding="utf-8"
        )
        self.assertIn('#include "../common/litenpu_adapter_io.h"', ort_src)
        self.assertIn('#include "../common/litenpu_adapter_io.h"', et_src)
        for token in ("k_hw_uris", "ort_dtype_elem_bytes", "ort_io_raw_shape", "ort_select_view_layout"):
            self.assertNotIn(token, ort_src)
        for token in (
            "kHwUris", "EtViewLayoutChoice", "select_et_view_layout",
            "uint32_t dtype_elem_bytes", "bool view_is_contiguous",
            "bool io_raw_shape", "bool strides_match_raw_physical",
            "bool probe_uri_available",
        ):
            self.assertNotIn(token, et_src)
        self.assertIn("litenpu_adapter_select_view_layout(", ort_src)
        self.assertIn("litenpu_adapter_select_view_layout(", et_src)
        self.assertIn("litenpu_adapter_hw_uri_count()", ort_src)
        self.assertIn("litenpu_adapter_hw_uri_count()", et_src)


if __name__ == "__main__":
    unittest.main()
