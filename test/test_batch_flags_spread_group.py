#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 7 P7-W4 batch flag semantics regression suite.

Covers the UAPI ABI v3 batch flag contract end-to-end:

* ``backend_npu_dev.c`` ``submit_batch_ext``:
  - rejects public ``LITENPU_BATCH_FLAG_SPREAD`` (reserved/removed) with
    ``LITENPU_ERR_UNSUPPORTED_OP`` and unknown flag bits with
    ``LITENPU_ERR_INVALID_ARG`` (unknown precedence) before any allocation or
    ``NPU_IOC_SUBMIT_BATCH`` ioctl;
  - maps ``LITENPU_BATCH_FLAG_GROUP_WAIT`` deterministically to UAPI
    ``NPU_BATCH_GROUP_FENCE`` and returns the kernel group fence handle;
  - maps kernel errno ``EOPNOTSUPP`` to ``LITENPU_ERR_UNSUPPORTED_OP`` and
    other errno values deterministically.
* session/context/runner kernel batch path against a fake kernel backend:
  - public ``GROUP_WAIT`` reaches ``submit_batch_ext`` unchanged and each
    kernel batch chunk waits exactly once on the returned group fence;
  - without ``GROUP_WAIT`` the kernel batch path still deterministically waits
    once on the returned group fence (sole handle when no per-submit array);
  - ``SPREAD``/unknown flags are rejected before any backend submission/wait
    with no output mutation and stable diagnostics;
  - runner ``run_multi_flags`` / ``run_batch_bo`` reject ``SPREAD`` and accept
    ``GROUP_WAIT``.
* kernel ``npu_queue.c`` UAPI v3 flag rejection is additionally exercised by
  ``test_v4_kernel_graph_and_uapi.py`` / ``test_kernel_profile_consistency.py``.

All artifacts stay under the repository ``build/refactor/P7/W4`` directory.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = get_build_dir("refactor", "P7", "W4")


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if not argv or shutil.which(argv[0]) is None:
            raise unittest.SkipTest(f"configured CC {argv[0] if argv else cc!r} not found")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise unittest.SkipTest("host gcc is required for P7-W4 batch flag harnesses")
    return gcc


def _sanitizer_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, **kw)


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("w4_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _write_fixture() -> Path:
    fix_dir = _WORK_DIR / "fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)
    cfg = HardwareConfig(
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=0, features=HWFeature.FULL,
    )
    pure = compile_onnx_to_package(_make_pure_model(), hw_config=cfg)
    hw_steps = sum(1 for s in pure.parsed.steps if int(s.kind) == 0)
    cpu_steps = sum(1 for s in pure.parsed.steps if int(s.kind) != 0)
    if hw_steps == 0 or cpu_steps != 0:
        raise AssertionError(
            f"expected pure-HW fixture, got hw_steps={hw_steps} cpu_steps={cpu_steps}"
        )
    pkg_path = fix_dir / "pure.pkg.bin"
    pkg_path.write_bytes(pure.pkg_bytes)
    return pkg_path


_BACKEND_HARNESS_C = r"""
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

static uint32_t g_next_bo_handle = 1u;
static uint32_t g_batch_calls;
static uint32_t g_last_batch_flags;
static uint32_t g_last_batch_num_submits;
static int      g_force_ioctl_errno;

static int mock_open(const char *path, int flags, ...)
{
    (void)path;
    (void)flags;
    return 700;
}

static int mock_close(int fd)
{
    (void)fd;
    return 0;
}

static int mock_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    void *arg;
    (void)fd;
    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);

    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *info = (struct npu_ioc_device_info *)arg;
        memset(info, 0, sizeof(*info));
        info->abi_version         = NPU_UAPI_ABI_VERSION;
        info->drv_version         = 0x00040000u;
        info->hw_abi_version      = 3u;
        info->num_cores           = 1u;
        info->tile_m              = 16u;
        info->tile_n              = 16u;
        info->tile_k              = 16u;
        info->simd_k              = 8u;
        info->lanes_n             = 8u;
        info->dma_bytes           = 16u;
        info->feature_mask        = 0xFu;
        info->feature_mask_any    = 0xFu;
        info->dtype_mask          = 0x76u;
        info->mem_is_device_local = 0u;
        info->phys_addr_bits      = 48u;
        info->mem_total_bytes     = 0x1000000ULL;
        info->mem_free_bytes      = 0x1000000ULL;
        info->onchip_total_bytes  = 65536ULL;
        snprintf(info->name, sizeof(info->name), "mock-npu-w4");
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        errno = ENOTTY;
        return -1;
    }
    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *c = (struct npu_ioc_bo_create *)arg;
        c->handle = g_next_bo_handle++;
        return 0;
    }
    if (req == NPU_IOC_BO_DESTROY) {
        return 0;
    }
    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        m->mmap_offset = ((uint64_t)m->handle) << 12;
        m->size        = 4096ULL;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_CREATE_V2) {
        struct npu_ioc_graph_create_v2 *g = (struct npu_ioc_graph_create_v2 *)arg;
        assert(g->abi_version == NPU_UAPI_ABI_VERSION);
        assert(g->struct_size == sizeof(*g));
        assert(g->flags == 0u && g->reserved0 == 0u && g->reserved1 == 0u);
        assert(g->num_descs > 0u);
        assert((g->num_relocs == 0u) == (g->relocs_ptr == 0ULL));
        g->graph_handle = 1u;
        g->used_space_mask = 0u;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_DESTROY) {
        return 0;
    }
    if (req == NPU_IOC_SUBMIT_BATCH) {
        struct npu_ioc_submit_batch *b = (struct npu_ioc_submit_batch *)arg;
        g_batch_calls += 1u;
        g_last_batch_flags = b->flags;
        g_last_batch_num_submits = b->num_submits;
        if (g_force_ioctl_errno != 0) {
            errno = g_force_ioctl_errno;
            return -1;
        }
        assert(b->num_submits > 0u);
        assert((b->flags & ~NPU_BATCH_FLAG_MASK) == 0u);
        b->group_fence = 42u;
        return 0;
    }
    errno = EINVAL;
    return -1;
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    return calloc(1u, length ? length : 1u);
}

static int mock_munmap(void *addr, size_t length)
{
    (void)length;
    free(addr);
    return 0;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
    (void)fds; (void)nfds; (void)timeout;
    return 0;
}

#define open   mock_open
#define close  mock_close
#define ioctl  mock_ioctl
#define mmap   mock_mmap
#define munmap mock_munmap
#define poll   mock_poll

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef poll

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_kernel_backend_ops_t *kops = litenpu_npu_dev_match_kernel_ops(ops);
    void *bctx = NULL;
    litenpu_dev_addr_t da_out = 0u;
    void *hp_out = NULL;
    litenpu_binding_table_t bt;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t cg;
    litenpu_fence_t fence;
    uint32_t gh = 0u;
    uint32_t gh_arr[1];
    const void *bt_arr[1];
    uint32_t calls_before;

    assert(NPU_UAPI_ABI_VERSION == 4u);
    assert(NPU_BATCH_FLAG_MASK == NPU_BATCH_GROUP_FENCE);
    assert((NPU_BATCH_FLAG_MASK & NPU_BATCH_SPREAD_REMOVED) == 0u);
    assert(ops != NULL && kops != NULL);
    assert(ops->open("npu://0", NULL, &bctx) == LITENPU_OK && bctx != NULL);

    assert(ops->mem_alloc64(bctx, 4096ULL, 64ULL, &da_out, &hp_out) == LITENPU_OK);
    memset(&desc, 0, sizeof(desc));
    memset(&cg, 0, sizeof(cg));
    cg.descs = &desc;
    cg.num_descs = 1u;
    assert(kops->graph_create(bctx, &cg, &gh) == LITENPU_OK && gh != 0u);
    litenpu_binding_init(&bt);
    litenpu_binding_set_addr(&bt, NPU_SPACE_OUTPUT, da_out);
    gh_arr[0] = gh;
    bt_arr[0] = &bt;

    /* flags=0: no UAPI group fence flag; group fence handle still returned. */
    g_batch_calls = 0u;
    memset(&fence, 0xAA, sizeof(fence));
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) == LITENPU_OK);
    assert(g_batch_calls == 1u && g_last_batch_flags == 0u && g_last_batch_num_submits == 1u);
    assert(fence.core_id == 0u && fence.target_seq == 42u && fence.job_id == 42ULL);

    /* GROUP_WAIT maps deterministically to UAPI NPU_BATCH_GROUP_FENCE. */
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u, LITENPU_BATCH_FLAG_GROUP_WAIT, &fence) == LITENPU_OK);
    assert(g_last_batch_flags == NPU_BATCH_GROUP_FENCE);
    assert(fence.target_seq == 42u && fence.job_id == 42ULL);

    /* DMA_COHERENT_IO alone is accepted without setting the group fence flag. */
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u, LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &fence) == LITENPU_OK);
    assert(g_last_batch_flags == 0u);

    /* DMA_COHERENT_IO | GROUP_WAIT maps GROUP_WAIT -> NPU_BATCH_GROUP_FENCE. */
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u,
               LITENPU_BATCH_FLAG_DMA_COHERENT_IO | LITENPU_BATCH_FLAG_GROUP_WAIT,
               &fence) == LITENPU_OK);
    assert(g_last_batch_flags == NPU_BATCH_GROUP_FENCE);

    /* Removed SPREAD bit (alone/combined) rejected before ioctl, fence untouched. */
    calls_before = g_batch_calls;
    memset(&fence, 0x5A, sizeof(fence));
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u, LITENPU_BATCH_FLAG_SPREAD, &fence) ==
           LITENPU_ERR_UNSUPPORTED_OP);
    assert(g_batch_calls == calls_before);
    assert(fence.job_id == 0x5A5A5A5A5A5A5A5AULL && fence.target_seq == 0x5A5A5A5Au);
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u,
               LITENPU_BATCH_FLAG_SPREAD | LITENPU_BATCH_FLAG_GROUP_WAIT,
               &fence) == LITENPU_ERR_UNSUPPORTED_OP);
    assert(g_batch_calls == calls_before);

    /* Unknown bits rejected with INVALID_ARG and take precedence over SPREAD. */
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u, (1u << 5), &fence) == LITENPU_ERR_INVALID_ARG);
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u,
               (1u << 5) | LITENPU_BATCH_FLAG_SPREAD, &fence) == LITENPU_ERR_INVALID_ARG);
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u, 0x80000000u, &fence) == LITENPU_ERR_INVALID_ARG);
    assert(g_batch_calls == calls_before);

    /* Kernel ioctl errno mapping incl. EOPNOTSUPP -> LITENPU_ERR_UNSUPPORTED_OP. */
    g_force_ioctl_errno = EOPNOTSUPP;
    memset(&fence, 0x33, sizeof(fence));
    assert(kops->submit_batch_ext(
               bctx, gh_arr, bt_arr, 1u, LITENPU_BATCH_FLAG_GROUP_WAIT, &fence) ==
           LITENPU_ERR_UNSUPPORTED_OP);
    assert(g_batch_calls == calls_before + 1u);
    assert(fence.job_id == 0x3333333333333333ULL);
    g_force_ioctl_errno = EINVAL;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_INVALID_ARG);
    g_force_ioctl_errno = EBUSY;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_BUSY);
    g_force_ioctl_errno = ENOMEM;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_NO_MEM);
    g_force_ioctl_errno = ETIMEDOUT;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_HAL_TIMEOUT);
    g_force_ioctl_errno = EPROTO;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_BAD_ABI);
    g_force_ioctl_errno = ENOENT;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_JOB_NOT_FOUND);
    g_force_ioctl_errno = EIO;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) == LITENPU_ERR_IO);
    g_force_ioctl_errno = 0;

    /* Argument validation before ioctl. */
    calls_before = g_batch_calls;
    assert(kops->submit_batch_ext(NULL, gh_arr, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_NULL_PTR);
    assert(kops->submit_batch_ext(bctx, NULL, bt_arr, 1u, 0u, &fence) ==
           LITENPU_ERR_NULL_PTR);
    assert(kops->submit_batch_ext(bctx, gh_arr, NULL, 1u, 0u, &fence) ==
           LITENPU_ERR_NULL_PTR);
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, NULL) ==
           LITENPU_ERR_NULL_PTR);
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 0u, 0u, &fence) ==
           LITENPU_ERR_INVALID_ARG);
    assert(g_batch_calls == calls_before);

    kops->graph_destroy(bctx, gh);
    ops->mem_free64(bctx, da_out, hp_out, 4096ULL);
    ops->close(bctx);
    printf("BACKEND_BATCH_FLAGS_PASS\n");
    return 0;
}
"""


_SESSION_KERNEL_HARNESS_C = r"""
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_backend.h"
#include "litenpu_bo.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_context.h"
#include "litenpu_driver.h"
#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runtime_diag.h"
#include "litenpu_scheduler.h"
#include "litenpu_session.h"

#define W4_MAX_BOS      512u
#define W4_MAX_GRAPHS   512u
#define W4_MAX_FENCES   256u
#define W4_FEATURE_MASK ((uint32_t)LITENPU_FEAT_FULL)
#define W4_TILE_M       16u
#define W4_TILE_N       16u
#define W4_TILE_K       16u
#define W4_SIMD_K       8u
#define W4_LANES_N      8u
#define W4_DMA_BYTES    16u
#define W4_MEM_BYTES    (64ULL * 1024ULL * 1024ULL)

#define W4_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return 1; \
        } \
    } while (0)

typedef struct {
    bool used;
    uint32_t handle;
    void *ptr;
    uint64_t size;
} fake_bo_t;

typedef struct {
    bool used;
    uint32_t handle;
} fake_graph_t;

typedef struct {
    uint32_t graph_create;
    uint32_t graph_destroy;
    uint32_t graph_live;
    uint32_t graph_live_at_close;
    uint32_t submit_graph;
    uint32_t submit_batch;
    uint32_t wait_fence;
    uint32_t poll_fence;
    uint32_t batch_items_total;
    uint32_t batch_flags_last;
    uint32_t expected_batch_flags;
    uint32_t batch_flag_mismatch;
    uint32_t next_fence;
    uint32_t submitted_group_fences[W4_MAX_FENCES];
    uint32_t submitted_head;
    uint32_t submitted_tail;
    uint32_t wait_group_fence_matches;
    uint32_t wait_group_fence_mismatch;
    uint32_t last_graph_fence_id;
    uint32_t next_bo_handle;
    uint32_t next_graph_handle;
    uint64_t bo_bytes_live;
    bool closed;
    fake_bo_t bos[W4_MAX_BOS];
    fake_graph_t graphs[W4_MAX_GRAPHS];
} fake_ctx_t;

static void *harness_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void *p = NULL;
    (void)user_ctx;
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if (size == 0u) {
        size = 1u;
    }
    if (posix_memalign(&p, align, size) != 0) {
        return NULL;
    }
    memset(p, 0, size);
    return p;
}

static void harness_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

static uint64_t harness_now_us(void *bctx)
{
    struct timespec ts;
    (void)bctx;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint32_t harness_num_cores(void *bctx)
{
    (void)bctx;
    return 1u;
}

static int harness_core_caps(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    (void)bctx;
    if (core_id != 0u || out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->core_id = 0u;
    out->abi_version = (uint8_t)LITENPU_HW_ABI_VERSION;
    out->simd_k = (uint8_t)W4_SIMD_K;
    out->lanes_n = (uint8_t)W4_LANES_N;
    out->dma_bytes = (uint8_t)W4_DMA_BYTES;
    out->tile_m = (uint8_t)W4_TILE_M;
    out->tile_n = (uint8_t)W4_TILE_N;
    out->tile_k = (uint8_t)W4_TILE_K;
    out->num_engines = 1u;
    out->dtype_mask = 0xFFFFFFFFu;
    out->feature_mask = W4_FEATURE_MASK;
    out->mem_is_device_local = 0u;
    out->phys_addr_bits = 48u;
    out->cmdq_fifo_depth = 32u;
    out->max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->onchip_kb = 0u;
    out->onchip_bytes = 0ULL;
    out->vram_bytes = W4_MEM_BYTES;
    out->dma_phys_offset = 0ULL;
    return LITENPU_OK;
}

static int harness_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                               litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t i;
    void *p = NULL;
    (void)align;
    if (fc == NULL || dev_addr_out == NULL || host_ptr_out == NULL || size == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < W4_MAX_BOS; ++i) {
        if (!fc->bos[i].used) {
            break;
        }
    }
    if (i == W4_MAX_BOS) {
        return LITENPU_ERR_NO_MEM;
    }
    if (posix_memalign(&p, 64u, (size_t)size) != 0) {
        return LITENPU_ERR_NO_MEM;
    }
    memset(p, 0, (size_t)size);
    fc->bos[i].used = true;
    fc->bos[i].handle = ++fc->next_bo_handle;
    fc->bos[i].ptr = p;
    fc->bos[i].size = size;
    *dev_addr_out = ((uint64_t)fc->bos[i].handle << 36);
    *host_ptr_out = p;
    fc->bo_bytes_live += size;
    return LITENPU_OK;
}

static void harness_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr,
                               void *host_ptr, uint64_t size)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t h = (uint32_t)(dev_addr >> 36);
    uint32_t i;
    (void)host_ptr;
    (void)size;
    if (fc == NULL) {
        return;
    }
    for (i = 0u; i < W4_MAX_BOS; ++i) {
        if (fc->bos[i].used && fc->bos[i].handle == h) {
            free(fc->bos[i].ptr);
            if (fc->bo_bytes_live >= fc->bos[i].size) {
                fc->bo_bytes_live -= fc->bos[i].size;
            }
            memset(&fc->bos[i], 0, sizeof(fc->bos[i]));
            return;
        }
    }
}

static int harness_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
                              void *host_ptr, uint64_t size, uint32_t dir)
{
    (void)bctx; (void)dev_addr; (void)host_ptr; (void)size; (void)dir;
    return LITENPU_OK;
}

static int harness_query_device_info(void *bctx, void *info_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    litenpu_device_info_t *info = (litenpu_device_info_t *)info_out;
    if (fc == NULL || info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(info, 0, sizeof(*info));
    info->abi_version = LITENPU_HW_ABI_VERSION;
    info->drv_version = LITENPU_DRV_VERSION;
    info->num_cores = 1u;
    info->tile_m = W4_TILE_M;
    info->tile_n = W4_TILE_N;
    info->tile_k = W4_TILE_K;
    info->simd_k = W4_SIMD_K;
    info->lanes_n = W4_LANES_N;
    info->dma_bytes = W4_DMA_BYTES;
    info->feature_mask = W4_FEATURE_MASK;
    info->feature_mask_any = W4_FEATURE_MASK;
    info->dtype_mask = 0xFFFFFFFFu;
    info->mem_is_device_local = 0u;
    info->phys_addr_bits = 48u;
    info->mem_total_bytes = W4_MEM_BYTES;
    info->mem_free_bytes = (fc->bo_bytes_live <= W4_MEM_BYTES)
        ? (W4_MEM_BYTES - fc->bo_bytes_live) : 0ULL;
    info->onchip_total_bytes = 0ULL;
    snprintf(info->name, sizeof(info->name), "%s", "fake-kernel-w4");
    return LITENPU_OK;
}

static int harness_graph_create(void *bctx, const void *cmd_graph_ptr, uint32_t *handle_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    const litenpu_cmd_graph_t *cg = (const litenpu_cmd_graph_t *)cmd_graph_ptr;
    uint32_t i;
    if (fc == NULL || cg == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = 0u;
    if (cg->descs == NULL || cg->num_descs == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cg->num_relocs != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    for (i = 0u; i < W4_MAX_GRAPHS; ++i) {
        if (!fc->graphs[i].used) {
            break;
        }
    }
    if (i == W4_MAX_GRAPHS) {
        return LITENPU_ERR_NO_MEM;
    }
    fc->graphs[i].used = true;
    fc->graphs[i].handle = ++fc->next_graph_handle;
    fc->graph_create += 1u;
    fc->graph_live += 1u;
    *handle_out = fc->graphs[i].handle;
    return LITENPU_OK;
}

static void harness_graph_destroy(void *bctx, uint32_t handle)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t i;
    if (fc == NULL || handle == 0u) {
        return;
    }
    fc->graph_destroy += 1u;
    for (i = 0u; i < W4_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            memset(&fc->graphs[i], 0, sizeof(fc->graphs[i]));
            if (fc->graph_live > 0u) {
                fc->graph_live -= 1u;
            }
            return;
        }
    }
}

static int harness_submit_graph_ext(void *bctx, uint32_t graph_handle,
                                    const void *bindings_ptr, const void *opts_ptr,
                                    void *fence_out_ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    litenpu_fence_t *fence = (litenpu_fence_t *)fence_out_ptr;
    (void)bindings_ptr; (void)opts_ptr;
    if (fc == NULL || fence == NULL || graph_handle == 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    fc->submit_graph += 1u;
    memset(fence, 0, sizeof(*fence));
    fence->core_id = 0u;
    fence->target_seq = ++fc->next_fence;
    fence->job_id = (uint64_t)fence->target_seq;
    fc->last_graph_fence_id = fence->target_seq;
    return LITENPU_OK;
}

static int harness_submit_batch_ext(void *bctx, const uint32_t *graph_handles,
                                    const void *const *bindings_arr, uint32_t num_items,
                                    uint32_t flags, void *group_fence_out_ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    litenpu_fence_t *fence = (litenpu_fence_t *)group_fence_out_ptr;
    if (fc == NULL || graph_handles == NULL || bindings_arr == NULL ||
        fence == NULL || num_items == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->submit_batch += 1u;
    fc->batch_items_total += num_items;
    fc->batch_flags_last = flags;
    if (flags != fc->expected_batch_flags) {
        fc->batch_flag_mismatch += 1u;
    }
    memset(fence, 0, sizeof(*fence));
    fence->core_id = 0u;
    fence->target_seq = ++fc->next_fence;
    fence->job_id = (uint64_t)fence->target_seq;
    if (fc->submitted_tail < W4_MAX_FENCES) {
        fc->submitted_group_fences[fc->submitted_tail++] = fence->target_seq;
    }
    return LITENPU_OK;
}

static int harness_poll_fence_ext(void *bctx, const void *fence_ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    (void)fence_ptr;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->poll_fence += 1u;
    return LITENPU_POLL_DONE;
}

static int harness_wait_fence_ext(void *bctx, const void *fence_ptr, uint32_t timeout_ms,
                                  uint64_t *hw_cycles_out, uint64_t *stall_cycles_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    const litenpu_fence_t *fence = (const litenpu_fence_t *)fence_ptr;
    (void)timeout_ms;
    if (fc == NULL || fence == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->wait_fence += 1u;
    if (fc->submitted_head < fc->submitted_tail &&
        fence->job_id == (uint64_t)fc->submitted_group_fences[fc->submitted_head]) {
        fc->submitted_head += 1u;
        fc->wait_group_fence_matches += 1u;
    } else if (fence->job_id == (uint64_t)fc->last_graph_fence_id) {
        /* Per-submit sync graph fence wait (not a group fence). */
    } else {
        fc->wait_group_fence_mismatch += 1u;
    }
    if (hw_cycles_out != NULL) {
        *hw_cycles_out = 100ULL;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 10ULL;
    }
    return LITENPU_OK;
}

static void harness_close(void *bctx)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t i;
    if (fc == NULL) {
        return;
    }
    fc->graph_live_at_close = fc->graph_live;
    for (i = 0u; i < W4_MAX_BOS; ++i) {
        if (fc->bos[i].used) {
            free(fc->bos[i].ptr);
            memset(&fc->bos[i], 0, sizeof(fc->bos[i]));
        }
    }
    fc->bo_bytes_live = 0ULL;
    fc->closed = true;
}

static const litenpu_backend_ops_t g_fake_ops = {
    "fake-npu-w4",
    NULL,
    harness_close,
    harness_num_cores,
    harness_core_caps,
    NULL,
    NULL,
    harness_mem_alloc64,
    harness_mem_free64,
    harness_mem_sync64,
    NULL,
    harness_now_us
};

static const litenpu_kernel_backend_ops_t g_fake_kops = {
    harness_query_device_info,
    NULL,
    harness_graph_create,
    harness_graph_destroy,
    harness_submit_graph_ext,
    harness_submit_batch_ext,
    harness_poll_fence_ext,
    harness_wait_fence_ext
};

static const litenpu_backend_ops_t *fake_backend_ops_get(void)
{
    return &g_fake_ops;
}

static const litenpu_kernel_backend_ops_t *fake_match_kernel_ops(
    const litenpu_backend_ops_t *ops)
{
    return (ops == &g_fake_ops) ? &g_fake_kops : NULL;
}

static const litenpu_backend_registration_t g_fake_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "fake-w4",
        fake_backend_ops_get,
        fake_match_kernel_ops
    };

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void make_view(const litenpu_io_info_t *info, void *data, litenpu_tensor_view_t *v)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = info->dtype;
    v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim = info->ndim;
    for (d = 0u; d < info->ndim && d < 6u; ++d) {
        v->shape[d] = (int64_t)((d < 4u) ? info->shape[d] : 1u);
    }
    v->scale = 0.0f;
    v->zero_point = 0;
}

static int is_untouched(const uint8_t *buf, size_t len, uint8_t sentinel)
{
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (buf[i] != sentinel) {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    fake_ctx_t fc;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_tensor_view_t iv[2], ov[2];
    litenpu_tensor_view_t ctx_iv, ctx_ov;
    litenpu_batch_item_t items[2];
    litenpu_run_stats_t stats;
    litenpu_runtime_diag_t diag;
    uint32_t accepted = 0u;
    uint8_t *in_buf[2] = { NULL, NULL };
    uint8_t *out_buf[2] = { NULL, NULL };
    uint8_t *ctx_out = NULL;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint8_t *rin = NULL;
    uint8_t *rout = NULL;
    litenpu_runner_in_t r_in;
    litenpu_runner_out_t r_out;
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *out_bo = NULL;
    uint32_t sb0, wf0, gm0, wm0;
    uint32_t bi0;
    uint32_t i;
    int rc;

    W4_CHECK(argc == 2, "usage: harness <pure.pkg.bin>");
    pkg = read_file(argv[1], &pkg_len);
    W4_CHECK(pkg != NULL && pkg_len > 0u, "read package fixture");
    memset(&fc, 0, sizeof(fc));
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = harness_host_alloc;
    dcfg.platform_hooks.host_free = harness_host_free;
    dcfg.platform_hooks.user_ctx = &fc;
    dcfg.default_timeout_ms = 1000u;
    rc = litenpu_open_with_backend(&g_fake_ops, &fc, true, &dcfg, &dev);
    W4_CHECK(rc == LITENPU_OK && dev != NULL, "open fake kernel backend");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    W4_CHECK(rc == LITENPU_OK && model != NULL, "load pure model");
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    W4_CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK,
             "input info");
    W4_CHECK(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK,
             "output info");

    for (i = 0u; i < 2u; ++i) {
        in_buf[i] = (uint8_t *)calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
        out_buf[i] = (uint8_t *)calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
        W4_CHECK(in_buf[i] != NULL && out_buf[i] != NULL, "alloc batch buffers");
        make_view(&in_info, in_buf[i], &iv[i]);
        make_view(&out_info, out_buf[i], &ov[i]);
        memset(&items[i], 0, sizeof(items[i]));
        items[i].inputs = &iv[i];
        items[i].num_in = 1u;
        items[i].outputs = &ov[i];
        items[i].num_out = 1u;
    }

    litenpu_session_cfg_init_default(&scfg);
    scfg.override_runner_cfg = true;
    scfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    scfg.enable_hw_baking = true;
    scfg.timeout_ms = 1000u;
    scfg.thread_safe = false;
    rc = litenpu_session_create(model, &scfg, &sess);
    W4_CHECK(rc == LITENPU_OK && sess != NULL, "create session");

    /* 1. Session kernel batch chunk (W=4): GROUP_WAIT reaches submit_batch_ext;
     * a 2-item batch fits one chunk => one submit_batch call carrying 2 items
     * and one group-fence wait (not per-item submit/wait). */
    fc.expected_batch_flags = LITENPU_BATCH_FLAG_GROUP_WAIT;
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run_batch(
        sess, items, 2u, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_OK, "session GROUP_WAIT batch ok");
    W4_CHECK(fc.submit_batch == 1u && fc.batch_items_total == 2u &&
             fc.wait_fence == 1u &&
             fc.wait_group_fence_matches == 1u && fc.wait_group_fence_mismatch == 0u,
             "session GROUP_WAIT single submit_batch/group wait per chunk");
    W4_CHECK(fc.batch_flag_mismatch == 0u && fc.batch_flags_last == LITENPU_BATCH_FLAG_GROUP_WAIT,
             "session GROUP_WAIT flag forwarded to submit_batch_ext");

    /* 2. Without GROUP_WAIT: flags=0 forwarded and returned group fence waited once. */
    fc.expected_batch_flags = 0u;
    sb0 = fc.submit_batch;
    wf0 = fc.wait_fence;
    gm0 = fc.wait_group_fence_matches;
    wm0 = fc.wait_group_fence_mismatch;
    bi0 = fc.batch_items_total;
    rc = litenpu_session_run_batch(sess, items, 2u, 0u, &stats);
    W4_CHECK(rc == LITENPU_OK, "session zero-flag batch ok");
    W4_CHECK(fc.submit_batch == sb0 + 1u && fc.batch_items_total == bi0 + 2u &&
             fc.wait_fence == wf0 + 1u &&
             fc.wait_group_fence_matches == gm0 + 1u &&
             fc.wait_group_fence_mismatch == wm0 &&
             fc.batch_flag_mismatch == 0u,
             "session zero-flag batch single submit_batch/group fence wait");

    /* 3. Context kernel batch (bound IO) with GROUP_WAIT / SPREAD / unknown. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    ccfg.timeout_ms = 1000u;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    W4_CHECK(rc == LITENPU_OK && ctx != NULL, "create context");
    ctx_out = (uint8_t *)malloc(out_info.byte_size ? out_info.byte_size : 1u);
    W4_CHECK(ctx_out != NULL, "alloc context output");
    memset(ctx_out, 0, out_info.byte_size ? out_info.byte_size : 1u);
    make_view(&in_info, in_buf[0], &ctx_iv);
    make_view(&out_info, ctx_out, &ctx_ov);
    W4_CHECK(litenpu_context_bind_io(ctx, in_info.name, &ctx_iv) == LITENPU_OK,
             "bind context input");
    W4_CHECK(litenpu_context_bind_io(ctx, out_info.name, &ctx_ov) == LITENPU_OK,
             "bind context output");
    fc.expected_batch_flags = LITENPU_BATCH_FLAG_GROUP_WAIT;
    sb0 = fc.submit_batch;
    wf0 = fc.wait_fence;
    gm0 = fc.wait_group_fence_matches;
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run_batch(
        ctx, NULL, 0u, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_OK, "context GROUP_WAIT bound batch ok");
    W4_CHECK(fc.submit_batch == sb0 + 1u && fc.wait_fence == wf0 + 1u &&
             fc.wait_group_fence_matches == gm0 + 1u &&
             fc.wait_group_fence_mismatch == 0u && fc.batch_flag_mismatch == 0u,
             "context GROUP_WAIT maps to group fence wait once");

    /* Context SPREAD/unknown rejected before any backend call/output mutation. */
    memset(ctx_out, 0xA5, out_info.byte_size ? out_info.byte_size : 1u);
    sb0 = fc.submit_batch;
    wf0 = fc.wait_fence;
    rc = litenpu_context_run_batch(ctx, NULL, 0u, LITENPU_BATCH_FLAG_SPREAD, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "context SPREAD rejected");
    W4_CHECK(strstr(litenpu_context_last_error(ctx), "SPREAD") != NULL,
             "context SPREAD diagnostic mentions SPREAD");
    rc = litenpu_context_run_batch(
        ctx, NULL, 0u, LITENPU_BATCH_FLAG_SPREAD | LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "context SPREAD+GROUP_WAIT rejected");
    rc = litenpu_context_run_batch(ctx, NULL, 0u, (1u << 6), &stats);
    W4_CHECK(rc == LITENPU_ERR_INVALID_ARG, "context unknown flag rejected");
    rc = litenpu_context_run_batch(
        ctx, NULL, 0u, (1u << 6) | LITENPU_BATCH_FLAG_SPREAD, &stats);
    W4_CHECK(rc == LITENPU_ERR_INVALID_ARG, "context unknown precedence rejected");
    W4_CHECK(fc.submit_batch == sb0 && fc.wait_fence == wf0,
             "context rejected flags cause no backend submit/wait");
    W4_CHECK(is_untouched(ctx_out, out_info.byte_size, 0xA5u),
             "context rejected flags mutate no output");

    /* 4. Session SPREAD/unknown rejection unchanged/deterministic, no submission. */
    memset(out_buf[0], 0x5A, out_info.byte_size ? out_info.byte_size : 1u);
    memset(out_buf[1], 0x5A, out_info.byte_size ? out_info.byte_size : 1u);
    sb0 = fc.submit_batch;
    wf0 = fc.wait_fence;
    rc = litenpu_session_run_batch(sess, items, 2u, LITENPU_BATCH_FLAG_SPREAD, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "session SPREAD rejected");
    W4_CHECK(strstr(litenpu_session_last_error(sess), "SPREAD") != NULL,
             "session SPREAD diagnostic mentions SPREAD");
    rc = litenpu_session_run_batch(
        sess, items, 2u, LITENPU_BATCH_FLAG_SPREAD | LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "session SPREAD+GROUP_WAIT rejected");
    rc = litenpu_session_run_batch(sess, items, 2u, (1u << 6), &stats);
    W4_CHECK(rc == LITENPU_ERR_INVALID_ARG, "session unknown flag rejected");
    rc = litenpu_session_run_batch(
        sess, items, 2u, (1u << 6) | LITENPU_BATCH_FLAG_SPREAD, &stats);
    W4_CHECK(rc == LITENPU_ERR_INVALID_ARG, "session unknown precedence rejected");
    W4_CHECK(fc.submit_batch == sb0 && fc.wait_fence == wf0,
             "session rejected flags cause no backend submit/wait");
    W4_CHECK(is_untouched(out_buf[0], out_info.byte_size, 0x5Au) &&
             is_untouched(out_buf[1], out_info.byte_size, 0x5Au),
             "session rejected flags mutate no output");

    /* 5. Public validator diagnostics consistency. */
    W4_CHECK(litenpu_runtime_validate_batch_flags(
                 LITENPU_BATCH_FLAG_GROUP_WAIT, &accepted, &diag) == LITENPU_OK &&
             accepted == LITENPU_BATCH_FLAG_GROUP_WAIT,
             "runtime validate GROUP_WAIT accepted");
    W4_CHECK(litenpu_runtime_validate_batch_flags(
                 LITENPU_BATCH_FLAG_SPREAD, &accepted, &diag) ==
             LITENPU_ERR_UNSUPPORTED_OP,
             "runtime validate SPREAD unsupported");
    W4_CHECK(litenpu_runtime_validate_batch_flags(
                 (1u << 6) | LITENPU_BATCH_FLAG_SPREAD, &accepted, &diag) ==
             LITENPU_ERR_INVALID_ARG,
             "runtime validate unknown precedence");

    /* 6. Runner flags: SPREAD rejected, GROUP_WAIT accepted deterministically. */
    rin = (uint8_t *)calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
    rout = (uint8_t *)calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
    W4_CHECK(rin != NULL && rout != NULL, "alloc runner buffers");
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    W4_CHECK(rc == LITENPU_OK && runner != NULL, "create runner from model");
    memset(&r_in, 0, sizeof(r_in));
    memset(&r_out, 0, sizeof(r_out));
    r_in.data = rin;
    r_in.byte_size = in_info.byte_size;
    r_out.data = rout;
    r_out.byte_size = out_info.byte_size;

    sb0 = fc.submit_batch;
    wf0 = fc.wait_fence;
    memset(&stats, 0x77, sizeof(stats));
    rc = litenpu_runner_run_multi_flags(
        runner, &r_in, 1u, &r_out, 1u, LITENPU_BATCH_FLAG_SPREAD, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && stats.logical_ops == 0ULL,
             "runner run_multi_flags SPREAD rejected");
    rc = litenpu_runner_run_multi_flags(
        runner, &r_in, 1u, &r_out, 1u,
        LITENPU_BATCH_FLAG_SPREAD | LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "runner SPREAD+GROUP_WAIT rejected");
    rc = litenpu_runner_run_multi_flags(
        runner, &r_in, 1u, &r_out, 1u, (1u << 6), &stats);
    W4_CHECK(rc == LITENPU_ERR_INVALID_ARG, "runner unknown flag rejected");
    W4_CHECK(fc.submit_batch == sb0 && fc.wait_fence == wf0,
             "runner rejected flags cause no batch submit/wait");

    memset(&stats, 0, sizeof(stats));
    rc = litenpu_runner_run_multi_flags(
        runner, &r_in, 1u, &r_out, 1u, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_OK, "runner GROUP_WAIT accepted");

    W4_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_info.byte_size, &in_bo) == LITENPU_OK &&
             litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_info.byte_size, &out_bo) == LITENPU_OK,
             "alloc batch BOs");
    sb0 = fc.submit_batch;
    wf0 = fc.wait_fence;
    rc = litenpu_runner_run_batch_bo(
        runner, in_bo, in_info.byte_size, out_bo, out_info.byte_size, 1u,
        LITENPU_BATCH_FLAG_SPREAD, &stats);
    W4_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "runner run_batch_bo SPREAD rejected");
    W4_CHECK(fc.submit_batch == sb0 && fc.wait_fence == wf0,
             "runner run_batch_bo SPREAD causes no batch submit/wait");
    rc = litenpu_runner_run_batch_bo(
        runner, in_bo, in_info.byte_size, out_bo, out_info.byte_size, 1u,
        LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    W4_CHECK(rc == LITENPU_OK, "runner run_batch_bo GROUP_WAIT accepted");
    W4_CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free output BO");
    W4_CHECK(litenpu_bo_free(dev, in_bo) == LITENPU_OK, "free input BO");

    litenpu_runner_destroy(runner);
    runner = NULL;
    litenpu_context_destroy(ctx);
    ctx = NULL;
    litenpu_session_destroy(sess);
    sess = NULL;
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    W4_CHECK(fc.graph_live == 0u && fc.graph_live_at_close == 0u,
             "all kernel graph handles destroyed before close");
    W4_CHECK(fc.bo_bytes_live == 0ULL, "all fake BO allocations freed");
    W4_CHECK(fc.wait_group_fence_mismatch == 0u && fc.batch_flag_mismatch == 0u,
             "no group fence/flag mismatches");

    free(rin);
    free(rout);
    free(ctx_out);
    for (i = 0u; i < 2u; ++i) {
        free(in_buf[i]);
        free(out_buf[i]);
    }
    free(pkg);
    printf("SESSION_KERNEL_BATCH_FLAGS_PASS\n");
    return 0;
}
"""


class TestBatchFlagsSpreadGroup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _find_cc()
        cls.env = _sanitizer_env()
        _WORK_DIR.mkdir(parents=True, exist_ok=True)

    def test_01_backend_npu_dev_batch_flag_mapping_and_errors(self) -> None:
        work = _WORK_DIR / "backend_flags"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "backend_batch_flags.c"
        exe = work / "backend_batch_flags"
        src.write_text(_BACKEND_HARNESS_C, encoding="utf-8")
        drv_dir = _REPO_ROOT / "driver"
        proc = _run(
            [
                self.cc, "-std=gnu99", "-O1", "-g", "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
                f"-I{drv_dir / 'include'}",
                f"-I{drv_dir / 'include' / 'internal'}",
                f"-I{drv_dir / 'common'}",
                f"-I{drv_dir / 'backends'}",
                f"-I{drv_dir / 'kernel' / 'include'}",
                str(src), str(drv_dir / "common" / "litenpu_reloc_binding.c"),
                "-pthread", "-o", str(exe),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
        )
        self.assertEqual(proc.returncode, 0, f"compile failed:\n{proc.stderr}")
        run = _run([str(exe)], cwd=str(_REPO_ROOT), env=self.env)
        self.assertEqual(
            run.returncode, 0,
            f"backend batch flag harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("BACKEND_BATCH_FLAGS_PASS", run.stdout)

    def test_01b_backend_forwards_raw_relocs_without_flag_synthesis(self) -> None:
        backend = (
            _REPO_ROOT / "driver" / "backends" / "backend_npu_dev.c"
        ).read_text(encoding="utf-8")
        self.assertIn('#include "litenpu_reloc_binding.h"', backend)
        self.assertIn("lp_reloc_binding_bounds_check(", backend)
        self.assertIn("cg->uapi_relocs", backend)
        self.assertIn("ioc.relocs_ptr", backend)
        self.assertIn("ioc.num_relocs", backend)
        self.assertNotIn("cg->relocs", backend)
        for token in ("NPU_BIND_READ", "NPU_BIND_WRITE", "NPU_BIND_NO_SYNC"):
            self.assertNotIn(token, backend)
        self.assertIn("out_binds[count].flags     = 0u;", backend)
        helpers = (
            _REPO_ROOT / "driver" / "include" / "internal"
            / "litenpu_reloc_binding.h"
        ).read_text(encoding="utf-8")
        for symbol in (
            "lp_reloc_binding_validate_fields",
            "lp_reloc_binding_resolve_target",
            "lp_reloc_binding_note_descriptor_access",
            "lp_reloc_binding_binding_flags_for_space",
        ):
            self.assertIn(symbol, helpers)

    def test_02_session_context_runner_kernel_batch_flags(self) -> None:
        pkg_path = _write_fixture()
        work = _WORK_DIR / "session_kernel_flags"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "session_kernel_batch_flags.c"
        exe = work / "session_kernel_batch_flags"
        src.write_text(_SESSION_KERNEL_HARNESS_C, encoding="utf-8")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        common_srcs = sorted(com_dir.glob("*.c"))
        self.assertGreater(len(common_srcs), 0)

        obj_dir = work / "objs"
        obj_dir.mkdir(parents=True, exist_ok=True)
        base_flags = [
            "-D_FILE_OFFSET_BITS=64",
            "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L",
            "-O1", "-g", "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
            f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include'}",
        ]
        all_srcs = [src, *common_srcs]
        for s in all_srcs:
            is_harness = s == src
            flags = [
                self.cc,
                "-std=gnu99" if is_harness else "-std=c99",
                *base_flags,
                "-Wall", "-Wextra", "-Werror",
            ]
            if is_harness:
                flags += ["-Wno-unused-function", "-Wno-unused-parameter"]
            else:
                flags += ["-Wno-format"]
            obj = obj_dir / f"{s.parent.name}_{s.stem}.o"
            cproc = _run(
                [*flags, "-c", str(s), "-o", str(obj)],
                cwd=str(_REPO_ROOT), env=self.env,
            )
            self.assertEqual(
                cproc.returncode, 0,
                f"compile {s.name} failed:\nSTDOUT:\n{cproc.stdout}\nSTDERR:\n{cproc.stderr}",
            )
        lproc = _run(
            [
                self.cc, "-fsanitize=address,undefined",
                *[str(obj_dir / f"{s.parent.name}_{s.stem}.o") for s in all_srcs],
                "-pthread", "-lm", "-o", str(exe),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
        )
        self.assertEqual(lproc.returncode, 0, f"link failed:\n{lproc.stderr}")
        run = _run(
            [str(exe), str(pkg_path)],
            cwd=str(_REPO_ROOT), env=self.env,
        )
        self.assertEqual(
            run.returncode, 0,
            f"session kernel batch flag harness failed:\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("SESSION_KERNEL_BATCH_FLAGS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
