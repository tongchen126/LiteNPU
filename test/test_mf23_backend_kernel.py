#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 7 P7-W5b-I (MF-23) backend/kernel BO/ioctl/alloc/binding tests.

Host harnesses compile real ``driver/backends/backend_npu_dev.c`` against a
mock UAPI ioctl/mmap/syscall shim and real ``driver/kernel/core/npu_queue.c``
+ ``npu_mem.c`` against the kernel API shim under ASAN+UBSAN:

  * ``npu_dev_submit_batch_ext``:
    - W4 flags rejected before any allocation/ioctl side effects;
    - cold scratch allocation once, warm 3-item / 64-item / 1024-item batches
      have zero per-call heap alloc/free and exactly one ``SUBMIT_BATCH`` ioctl;
    - growth/allocation failure returns ``NO_MEM`` with old scratch retained,
      no ioctl, no leak; binding/ioctl errors unwind with scratch reusable;
  * BO registry:
    - O(1)-bounded indexed lookup probes (no linear scan growth with many BOs);
    - alloc/free/reuse correctness, handle reuse with new size, rehash;
  * ``mem_sync64``:
    - exact range ``BO_SYNC`` offset/length/direction, zero-size no-op (never
      full-BO sentinel), bounds/direction errors, NO_SYNC binding flags;
  * kernel queue + real BO lifecycle:
    - exact range transport syncs, range coalescing/group fence single wait,
      real BO pin/free ordering, W5a-I single-allocation group-only 3-item
      batch preserved, error propagation/no leaks;
  * metrics scenarios with real driver/common + real backend against the
    mock UAPI shim (pure 3 runs, hybrid 3 runs, 3-item batch; model/workspace
    BO counts across contexts) compared to A-08 §5.7 targets.

Artifacts stay under the repository build directory; no absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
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
from test.harness.models import build_parametric_deconv_onnx
from test import test_v4_kernel_graph_and_uapi as kgu

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = get_build_dir("refactor", "P7", "W5b_I")
_FIXTURE_DIR = _WORK_DIR / "fixtures"

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if not argv or shutil.which(argv[0]) is None:
            raise unittest.SkipTest(f"configured CC {cc!r} not found")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise unittest.SkipTest("host gcc required for MF-23 harnesses")
    return gcc


def _env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, **kw)


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("mf23_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _write_fixtures() -> None:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = HardwareConfig(
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=0, features=HWFeature.FULL,
    )
    pure = compile_onnx_to_package(_make_pure_model(), hw_config=cfg)
    hybrid = compile_onnx_to_package(build_parametric_deconv_onnx(), hw_config=cfg)
    (_FIXTURE_DIR / "pure.pkg.bin").write_bytes(pure.pkg_bytes)
    (_FIXTURE_DIR / "hybrid.pkg.bin").write_bytes(hybrid.pkg_bytes)


# ---------------------------------------------------------------------------
# Host backend harness: real backend_npu_dev.c + mock UAPI ioctl/mmap shim
# ---------------------------------------------------------------------------
_BACKEND_HARNESS_C = r"""
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

/* ---------------- Backend heap allocation wrappers/counters ---------------- */
typedef struct {
    size_t   size;
    uint64_t magic;
} test_hdr_t;
#define TEST_HDR_MAGIC 0x4d46323348454150ULL

static unsigned long g_alloc_ops;
static unsigned long g_free_ops;
static unsigned long g_realloc_grow_ops;
static unsigned long g_alloc_attempts;
static unsigned long g_live_blocks;
static unsigned long long g_live_bytes;
static unsigned long g_fail_at;

static void *t_alloc(size_t n, bool zero)
{
    test_hdr_t *h;
    g_alloc_attempts++;
    if (g_fail_at > 0UL && g_alloc_attempts == g_fail_at) {
        return NULL;
    }
    if (n == 0u) {
        n = 1u;
    }
    h = zero ? calloc(1u, sizeof(*h) + n) : malloc(sizeof(*h) + n);
    if (h == NULL) {
        return NULL;
    }
    h->size = n;
    h->magic = TEST_HDR_MAGIC;
    g_alloc_ops++;
    g_live_blocks++;
    g_live_bytes += n;
    return (void *)(h + 1);
}

static void *t_malloc(size_t n)
{
    return t_alloc(n, false);
}

static void *t_calloc(size_t n, size_t s)
{
    if (s != 0u && n > SIZE_MAX / s) {
        return NULL;
    }
    return t_alloc(n * s, true);
}

static void *t_realloc(void *p, size_t n)
{
    test_hdr_t *h;
    test_hdr_t *nh;
    size_t old;

    if (p == NULL) {
        return t_malloc(n);
    }
    g_alloc_attempts++;
    if (g_fail_at > 0UL && g_alloc_attempts == g_fail_at) {
        return NULL;
    }
    h = ((test_hdr_t *)p) - 1;
    assert(h->magic == TEST_HDR_MAGIC);
    old = h->size;
    if (n == 0u) {
        n = 1u;
    }
    nh = (test_hdr_t *)realloc(h, sizeof(*nh) + n);
    if (nh == NULL) {
        return NULL;
    }
    nh->size = n;
    nh->magic = TEST_HDR_MAGIC;
    g_live_bytes = (g_live_bytes - old) + n;
    g_alloc_ops++;
    g_realloc_grow_ops++;
    return (void *)(nh + 1);
}

static void t_free(void *p)
{
    test_hdr_t *h;
    if (p == NULL) {
        return;
    }
    h = ((test_hdr_t *)p) - 1;
    assert(h->magic == TEST_HDR_MAGIC);
    h->magic = 0ULL;
    g_free_ops++;
    g_live_blocks--;
    g_live_bytes -= h->size;
    free(h);
}

static void heap_reset_ops(void)
{
    g_alloc_ops = 0UL;
    g_free_ops = 0UL;
    g_realloc_grow_ops = 0UL;
    g_alloc_attempts = 0UL;
    g_fail_at = 0UL;
}

/* ---------------- Mock UAPI device / ioctl / mmap / poll ---------------- */
#define MOCK_MAX_BOS     4096u
#define MOCK_MAX_GRAPHS  256u

typedef struct {
    bool     live;
    uint64_t size;
    uint64_t alloc_size;
    uint32_t flags;
} mock_bo_t;

typedef struct {
    unsigned long total;
    unsigned long query_device;
    unsigned long query_stats;
    unsigned long bo_create;
    unsigned long bo_map;
    unsigned long bo_destroy;
    unsigned long bo_sync;
    unsigned long bo_sync_zero_size;
    unsigned long bo_sync_full_range;
    unsigned long graph_create_v2;
    unsigned long graph_destroy;
    unsigned long submit;
    unsigned long submit_batch;
    unsigned long wait;
    unsigned long other;
    unsigned long mmap_calls;
    unsigned long munmap_calls;
    unsigned long mmap_live;
    unsigned long bo_live;
    unsigned long graph_live;
    unsigned long batch_submits_last;
    unsigned long batch_flags_last;
    unsigned long batch_total_binds_last;
    unsigned long submit_binds_last;
    unsigned long batch_calls;
} mock_counters_t;

static mock_counters_t g_mc;
static mock_bo_t g_mock_bos[MOCK_MAX_BOS + 1u];
static bool g_mock_graphs[MOCK_MAX_GRAPHS + 1u];
static uint32_t g_next_graph_handle = 1u;
static uint32_t g_next_fence_id = 100u;
static uint8_t g_mock_device_local;
static unsigned long g_force_req;
static int g_force_errno;
static struct npu_space_binding g_last_submit_binds[NPU_UAPI_MAX_BINDINGS];
static uint32_t g_last_submit_nbinds;
static struct npu_ioc_graph_create_v2 g_last_graph_ioc;
static uint8_t g_last_graph_descs[4u * 64u];
static struct npu_graph_reloc_v2 g_last_graph_relocs[8u];
static uint32_t g_last_graph_ndescs;
static uint32_t g_last_graph_nrelocs;

struct mock_sync_rec {
    bool     valid;
    uint32_t handle;
    uint64_t offset;
    uint64_t size;
    uint32_t dir;
};
static struct mock_sync_rec g_last_sync;

static void mc_reset_ops(void)
{
    unsigned long bo_live = g_mc.bo_live;
    unsigned long graph_live = g_mc.graph_live;
    unsigned long mmap_live = g_mc.mmap_live;
    memset(&g_mc, 0, sizeof(g_mc));
    g_mc.bo_live = bo_live;
    g_mc.graph_live = graph_live;
    g_mc.mmap_live = mmap_live;
    memset(&g_last_sync, 0, sizeof(g_last_sync));
}

static int mock_fail(int err)
{
    errno = err;
    return -1;
}

static int mock_find_free_bo_handle(void)
{
    uint32_t h;
    for (h = 1u; h <= MOCK_MAX_BOS; ++h) {
        if (!g_mock_bos[h].live) {
            return (int)h;
        }
    }
    return -1;
}

static int mock_check_bindings(const struct npu_space_binding *b, uint32_t n)
{
    uint32_t i;
    uint32_t seen = 0u;

    if (n > NPU_UAPI_MAX_BINDINGS) {
        return mock_fail(EINVAL);
    }
    for (i = 0u; i < n; ++i) {
        uint32_t sp = b[i].space_id;
        uint32_t h = b[i].bo_handle;
        if (sp == 0u || sp >= 7u) {
            return mock_fail(EINVAL);
        }
        if ((b[i].flags & ~NPU_BIND_FLAG_MASK) != 0u) {
            return mock_fail(EINVAL);
        }
        if ((seen & (1u << sp)) != 0u) {
            return mock_fail(EINVAL);
        }
        seen |= (1u << sp);
        if (h == 0u || h > MOCK_MAX_BOS || !g_mock_bos[h].live) {
            return mock_fail(EINVAL);
        }
        if (b[i].offset >= g_mock_bos[h].size) {
            return mock_fail(EACCES);
        }
    }
    return 0;
}

static int mock_open(const char *path, int flags, ...)
{
    (void)flags;
    if (path != NULL && strstr(path, "npu") != NULL) {
        return 700;
    }
    return mock_fail(ENOENT);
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

    g_mc.total++;
    if (g_force_req != 0UL && req == g_force_req) {
        int e = g_force_errno;
        g_force_req = 0UL;
        g_force_errno = 0;
        return mock_fail(e);
    }

    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *info = (struct npu_ioc_device_info *)arg;
        g_mc.query_device++;
        memset(info, 0, sizeof(*info));
        info->abi_version         = NPU_UAPI_ABI_VERSION;
        info->drv_version         = 0x00070000u;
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
        info->mem_is_device_local = g_mock_device_local;
        info->phys_addr_bits      = 48u;
        info->mem_total_bytes     = 64ULL * 1024ULL * 1024ULL;
        info->mem_free_bytes      = 64ULL * 1024ULL * 1024ULL;
        info->onchip_total_bytes  = 0ULL;
        snprintf(info->name, sizeof(info->name), "mock-npu-mf23");
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        errno = ENOTTY;
        return -1;
    }
    if (req == NPU_IOC_QUERY_STATS) {
        struct npu_ioc_device_stats *st = (struct npu_ioc_device_stats *)arg;
        g_mc.query_stats++;
        memset(st, 0, sizeof(*st));
        st->num_cores = 1u;
        return 0;
    }
    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *c = (struct npu_ioc_bo_create *)arg;
        int h;
        uint64_t alloc_sz;
        g_mc.bo_create++;
        if (c->size == 0u || (c->flags & ~NPU_BO_FLAG_MASK) != 0u) {
            return mock_fail(EINVAL);
        }
        h = mock_find_free_bo_handle();
        if (h < 0) {
            return mock_fail(ENOMEM);
        }
        alloc_sz = (c->size + 4095ULL) & ~4095ULL;
        if (alloc_sz < c->size) {
            return mock_fail(EINVAL);
        }
        g_mock_bos[h].live = true;
        g_mock_bos[h].size = c->size;
        g_mock_bos[h].alloc_size = alloc_sz;
        g_mock_bos[h].flags = c->flags;
        c->handle = (uint32_t)h;
        g_mc.bo_live++;
        return 0;
    }
    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        g_mc.bo_map++;
        if (m->handle == 0u || m->handle > MOCK_MAX_BOS || !g_mock_bos[m->handle].live) {
            return mock_fail(EINVAL);
        }
        if ((g_mock_bos[m->handle].flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u) {
            return mock_fail(EINVAL);
        }
        m->mmap_offset = ((uint64_t)m->handle) << 12;
        m->size = g_mock_bos[m->handle].alloc_size;
        return 0;
    }
    if (req == NPU_IOC_BO_DESTROY) {
        struct npu_ioc_bo_destroy *d = (struct npu_ioc_bo_destroy *)arg;
        g_mc.bo_destroy++;
        if (d->handle != 0u && d->handle <= MOCK_MAX_BOS && g_mock_bos[d->handle].live) {
            g_mock_bos[d->handle].live = false;
            g_mc.bo_live--;
        }
        return 0;
    }
    if (req == NPU_IOC_BO_SYNC) {
        struct npu_ioc_bo_sync *s = (struct npu_ioc_bo_sync *)arg;
        g_mc.bo_sync++;
        if (s->handle == 0u || s->handle > MOCK_MAX_BOS || !g_mock_bos[s->handle].live) {
            return mock_fail(EINVAL);
        }
        if (s->dir == 0u || (s->dir & ~(NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE)) != 0u) {
            return mock_fail(EINVAL);
        }
        if (s->offset > g_mock_bos[s->handle].size) {
            return mock_fail(EINVAL);
        }
        if (s->size == 0u) {
            g_mc.bo_sync_zero_size++;
            return mock_fail(EINVAL);
        }
        if (s->size > (g_mock_bos[s->handle].size - s->offset)) {
            return mock_fail(EINVAL);
        }
        if (s->offset == 0u && s->size == g_mock_bos[s->handle].size) {
            g_mc.bo_sync_full_range++;
        }
        g_last_sync.valid = true;
        g_last_sync.handle = s->handle;
        g_last_sync.offset = s->offset;
        g_last_sync.size = s->size;
        g_last_sync.dir = s->dir;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_CREATE_V2) {
        struct npu_ioc_graph_create_v2 *g = (struct npu_ioc_graph_create_v2 *)arg;
        uint32_t h;
        g_mc.graph_create_v2++;
        if (g->abi_version != NPU_UAPI_ABI_VERSION ||
            g->struct_size != (uint32_t)sizeof(*g) ||
            g->flags != 0u || g->reserved0 != 0u || g->reserved1 != 0u ||
            g->num_descs == 0u || g->descs_ptr == 0ULL ||
            ((g->num_relocs == 0u) != (g->relocs_ptr == 0ULL))) {
            return mock_fail(EINVAL);
        }
        memset(&g_last_graph_ioc, 0, sizeof(g_last_graph_ioc));
        g_last_graph_ioc = *g;
        g_last_graph_ndescs = g->num_descs;
        g_last_graph_nrelocs = g->num_relocs;
        memset(g_last_graph_descs, 0, sizeof(g_last_graph_descs));
        memset(g_last_graph_relocs, 0, sizeof(g_last_graph_relocs));
        if (g->num_descs <= 4u) {
            memcpy(g_last_graph_descs, (const void *)(uintptr_t)g->descs_ptr,
                   (size_t)g->num_descs * 64u);
        }
        if (g->num_relocs > 0u && g->num_relocs <= 8u) {
            memcpy(g_last_graph_relocs, (const void *)(uintptr_t)g->relocs_ptr,
                   (size_t)g->num_relocs * sizeof(g_last_graph_relocs[0]));
        }
        for (h = 1u; h <= MOCK_MAX_GRAPHS; ++h) {
            if (!g_mock_graphs[h]) {
                break;
            }
        }
        if (h > MOCK_MAX_GRAPHS) {
            return mock_fail(ENOMEM);
        }
        g_mock_graphs[h] = true;
        g_mc.graph_live++;
        g->graph_handle = h;
        g->used_space_mask = 0x7Eu;
        (void)g_next_graph_handle;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_DESTROY) {
        struct npu_ioc_graph_destroy *d = (struct npu_ioc_graph_destroy *)arg;
        g_mc.graph_destroy++;
        if (d->graph_handle != 0u && d->graph_handle <= MOCK_MAX_GRAPHS &&
            g_mock_graphs[d->graph_handle]) {
            g_mock_graphs[d->graph_handle] = false;
            g_mc.graph_live--;
        }
        return 0;
    }
    if (req == NPU_IOC_SUBMIT) {
        struct npu_ioc_submit *s = (struct npu_ioc_submit *)arg;
        int rc;
        g_mc.submit++;
        if (s->graph_handle == 0u || s->graph_handle > MOCK_MAX_GRAPHS ||
            !g_mock_graphs[s->graph_handle]) {
            return mock_fail(EINVAL);
        }
        if (s->num_bindings > 0u && s->bindings_ptr == 0ULL) {
            return mock_fail(EINVAL);
        }
        rc = mock_check_bindings((const struct npu_space_binding *)(uintptr_t)s->bindings_ptr,
                                 s->num_bindings);
        if (rc != 0) {
            return rc;
        }
        g_mc.submit_binds_last = s->num_bindings;
        g_last_submit_nbinds = s->num_bindings;
        memset(g_last_submit_binds, 0, sizeof(g_last_submit_binds));
        if (s->num_bindings > 0u) {
            memcpy(g_last_submit_binds,
                   (const void *)(uintptr_t)s->bindings_ptr,
                   (size_t)s->num_bindings * sizeof(g_last_submit_binds[0]));
        }
        s->fence_id = g_next_fence_id++;
        return 0;
    }
    if (req == NPU_IOC_SUBMIT_BATCH) {
        struct npu_ioc_submit_batch *b = (struct npu_ioc_submit_batch *)arg;
        const struct npu_ioc_submit *subs =
            (const struct npu_ioc_submit *)(uintptr_t)b->submits_ptr;
        uint32_t i;
        unsigned long total_binds = 0UL;
        g_mc.submit_batch++;
        g_mc.batch_calls++;
        if (b->num_submits == 0u || b->num_submits > NPU_UAPI_MAX_BATCH ||
            b->submits_ptr == 0ULL || b->fences_out_ptr != 0ULL) {
            return mock_fail(EINVAL);
        }
        if ((b->flags & ~NPU_BATCH_FLAG_MASK) != 0u) {
            return mock_fail(EINVAL);
        }
        for (i = 0u; i < b->num_submits; ++i) {
            int rc;
            if (subs[i].graph_handle == 0u ||
                subs[i].graph_handle > MOCK_MAX_GRAPHS ||
                !g_mock_graphs[subs[i].graph_handle]) {
                return mock_fail(EINVAL);
            }
            if (subs[i].num_bindings > 0u && subs[i].bindings_ptr == 0ULL) {
                return mock_fail(EINVAL);
            }
            rc = mock_check_bindings(
                (const struct npu_space_binding *)(uintptr_t)subs[i].bindings_ptr,
                subs[i].num_bindings);
            if (rc != 0) {
                return rc;
            }
            total_binds += subs[i].num_bindings;
        }
        g_mc.batch_submits_last = b->num_submits;
        g_mc.batch_flags_last = b->flags;
        g_mc.batch_total_binds_last = total_binds;
        b->group_fence = g_next_fence_id++;
        return 0;
    }
    if (req == NPU_IOC_WAIT) {
        struct npu_ioc_wait *w = (struct npu_ioc_wait *)arg;
        g_mc.wait++;
        if (w->fence_id == 0u) {
            return mock_fail(EINVAL);
        }
        w->status = 0;
        w->core_mask = 1u;
        w->hw_cycles = 123ULL;
        w->stall_cycles = 45ULL;
        return 0;
    }
    g_mc.other++;
    return mock_fail(EINVAL);
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags,
                       int fd, off_t offset)
{
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    g_mc.mmap_calls++;
    if (length == 0u) {
        length = 1u;
    }
    {
        void *p = calloc(1u, length);
        if (p != NULL) {
            g_mc.mmap_live++;
        }
        return p;
    }
}

static int mock_munmap(void *addr, size_t length)
{
    (void)length;
    if (addr != NULL) {
        g_mc.munmap_calls++;
        if (g_mc.mmap_live > 0UL) {
            g_mc.mmap_live--;
        }
        free(addr);
    }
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
#define malloc t_malloc
#define calloc t_calloc
#define realloc t_realloc
#define free   t_free

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef poll
#undef malloc
#undef calloc
#undef realloc
#undef free

static void make_bt(litenpu_binding_table_t *bt,
                    litenpu_dev_addr_t w, litenpu_dev_addr_t arena,
                    litenpu_dev_addr_t in, litenpu_dev_addr_t out)
{
    litenpu_binding_init(bt);
    litenpu_binding_set_addr(bt, NPU_SPACE_WEIGHTS, w);
    litenpu_binding_set_addr(bt, NPU_SPACE_ARENA, arena);
    litenpu_binding_set_addr(bt, NPU_SPACE_INPUT, in);
    litenpu_binding_set_addr(bt, NPU_SPACE_OUTPUT, out);
}

static bool find_bind(const struct npu_space_binding *b, uint32_t n,
                      uint32_t space, struct npu_space_binding *out)
{
    uint32_t i;
    for (i = 0u; i < n; ++i) {
        if (b[i].space_id == space) {
            if (out != NULL) {
                *out = b[i];
            }
            return true;
        }
    }
    return false;
}

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_kernel_backend_ops_t *kops = litenpu_npu_dev_match_kernel_ops(ops);
    void *bctx = NULL;
    litenpu_dev_addr_t da[8];
    void *hp[8];
    litenpu_binding_table_t bt0, bt1;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t cg;
    uint32_t gh = 0u;
    uint32_t gh_arr[3];
    const void *bt_arr[3];
    litenpu_fence_t fence;
    unsigned long a0, f0, i0, r0;
    int rc;
    uint32_t i;

    CHECK("backend_ops_present", ops != NULL && kops != NULL);
    mc_reset_ops();
    heap_reset_ops();
    rc = ops->open("npu://0", NULL, &bctx);
    CHECK("ctx_open_ok", rc == LITENPU_OK && bctx != NULL);

    /* Create BOs through real backend mem_alloc64. */
    mc_reset_ops();
    for (i = 0u; i < 6u; ++i) {
        uint64_t sz = (i == 2u) ? (4096ULL + 64ULL) : 4096ULL;
        rc = ops->mem_alloc64(bctx, sz, 64ULL, &da[i], &hp[i]);
        CHECK("bo_alloc_ok", rc == LITENPU_OK && da[i] != 0ULL && hp[i] != NULL);
    }
    CHECK("bo_ioctl_per_bo_counts",
          g_mc.bo_create == 6UL && g_mc.bo_map == 6UL &&
          g_mc.mmap_calls == 6UL && g_mc.bo_destroy == 0UL &&
          g_mc.mmap_live == 6UL && g_mc.bo_live == 6UL);

    /* Address-free Graph Create v2 (zero reloc TILE-only). */
    memset(&desc, 0, sizeof(desc));
    memset(&cg, 0, sizeof(cg));
    cg.descs = &desc;
    cg.num_descs = 1u;
    mc_reset_ops();
    rc = kops->graph_create(bctx, &cg, &gh);
    CHECK("graph_create_v2_zero_reloc_ok",
          rc == LITENPU_OK && gh != 0u && g_mc.graph_create_v2 == 1UL &&
          g_mc.graph_create_v2 == 1UL && g_last_graph_nrelocs == 0u &&
          g_last_graph_ioc.relocs_ptr == 0ULL &&
          g_last_graph_ioc.abi_version == NPU_UAPI_ABI_VERSION &&
          g_last_graph_ioc.struct_size == sizeof(g_last_graph_ioc));
    kops->graph_destroy(bctx, gh);

    /* P7.S1: canonical raw UAPI reloc + zero-payload OP_SET_BASE template is
     * forwarded verbatim after shared-helper validation; legacy runtime reloc
     * dialect and non-zero OP_SET_BASE payload are rejected locally. */
    {
        uint32_t words[16];
        lp_reloc_binding_reloc_t uapi_rel;
        lp_reloc_binding_reloc_t bad_rel;
        memset(&desc, 0, sizeof(desc));
        lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_ARENA, 0ULL, 0u);
        memcpy(&desc, words, sizeof(words));
        memset(&uapi_rel, 0, sizeof(uapi_rel));
        uapi_rel.template_index = 0u;
        uapi_rel.field_offset = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
        uapi_rel.offset = 0x1000ULL;
        uapi_rel.width = (uint8_t)LP_RELOC_WIDTH_64;
        uapi_rel.kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
        uapi_rel.space_id = (uint8_t)NPU_SPACE_ARENA;
        memset(&cg, 0, sizeof(cg));
        cg.descs = &desc;
        cg.num_descs = 1u;
        cg.uapi_relocs = &uapi_rel;
        cg.num_uapi_relocs = 1u;
        gh = 0u;
        mc_reset_ops();
        rc = kops->graph_create(bctx, &cg, &gh);
        CHECK("graph_create_v2_setbase_ok",
              rc == LITENPU_OK && gh != 0u && g_last_graph_nrelocs == 1u &&
              g_last_graph_ioc.relocs_ptr != 0ULL);
        {
            uint32_t ow[16];
            lp_hwd_desc_unpack(g_last_graph_descs, ow);
            CHECK("graph_create_v2_setbase_strips_token",
                  lp_hwd_get_field_word(ow, LP_HWD_FIELD_IN_BASE_WORD) == 0u &&
                  lp_hwd_get_field_word(ow, LP_HWD_FIELD_WEIGHT_BASE_WORD) == 0u &&
                  g_last_graph_relocs[0].template_index == 0u &&
                  g_last_graph_relocs[0].field_offset ==
                      LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET &&
                  g_last_graph_relocs[0].offset == 0x1000ULL &&
                  g_last_graph_relocs[0].width == (uint8_t)LP_RELOC_WIDTH_64 &&
                  g_last_graph_relocs[0].kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET &&
                  g_last_graph_relocs[0].space_id == NPU_SPACE_ARENA);
        }
        kops->graph_destroy(bctx, gh);
        gh = 0u;

        /* Legacy runtime fixup dialect rejected without translation. */
        {
            litenpu_graph_reloc_t legacy;
            memset(&legacy, 0, sizeof(legacy));
            legacy.desc_index = 0u;
            legacy.space_id = (uint8_t)NPU_SPACE_ARENA;
            legacy.base_delta = 0x1000ULL;
            memset(&cg, 0, sizeof(cg));
            cg.descs = &desc;
            cg.num_descs = 1u;
            cg.relocs = &legacy;
            cg.num_relocs = 1u;
            CHECK("graph_create_v2_legacy_reloc_rejected",
                  kops->graph_create(bctx, &cg, &gh) ==
                      LITENPU_ERR_INVALID_ARG);
        }
        /* Non-zero OP_SET_BASE payload rejected by shared helper validation. */
        lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_ARENA,
                                  (0x1234ULL << 36) | 0x40ULL, 0u);
        memcpy(&desc, words, sizeof(words));
        memset(&cg, 0, sizeof(cg));
        cg.descs = &desc;
        cg.num_descs = 1u;
        cg.uapi_relocs = &uapi_rel;
        cg.num_uapi_relocs = 1u;
        CHECK("graph_create_v2_nonzero_setbase_rejected",
              kops->graph_create(bctx, &cg, &gh) == LITENPU_ERR_INVALID_ARG);
        /* Non-zero reloc flags rejected locally. */
        lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_ARENA, 0ULL, 0u);
        memcpy(&desc, words, sizeof(words));
        bad_rel = uapi_rel;
        bad_rel.flags = 1u;
        cg.uapi_relocs = &bad_rel;
        CHECK("graph_create_v2_bad_reloc_flags_rejected",
              kops->graph_create(bctx, &cg, &gh) == LITENPU_ERR_INVALID_ARG);
    }

    /* Create persistent graph for submit tests. */
    memset(&desc, 0, sizeof(desc));
    memset(&cg, 0, sizeof(cg));
    cg.descs = &desc;
    cg.num_descs = 1u;
    gh = 0u;
    rc = kops->graph_create(bctx, &cg, &gh);
    CHECK("graph_create_persistent_ok", rc == LITENPU_OK && gh != 0u);
    gh_arr[0] = gh;
    gh_arr[1] = gh;
    gh_arr[2] = gh;
    make_bt(&bt0, da[0], da[1], da[2], da[3]);
    make_bt(&bt1, da[0], da[1], da[4], da[5]);
    bt_arr[0] = &bt0;
    bt_arr[1] = &bt1;
    bt_arr[2] = &bt0;

    /* ---- 1. W4 batch flags rejected before any allocation/ioctl ---- */
    {
        unsigned long long live0 = g_live_bytes;
        unsigned long blocks0 = g_live_blocks;
        heap_reset_ops();
        mc_reset_ops();
        memset(&fence, 0x5A, sizeof(fence));
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u, 0x80000000u, &fence);
        CHECK("flag_unknown_rejected",
              rc == LITENPU_ERR_INVALID_ARG && g_alloc_ops == 0UL &&
              g_free_ops == 0UL && g_mc.total == 0UL);
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u,
                                    (uint32_t)LITENPU_BATCH_FLAG_SPREAD, &fence);
        CHECK("flag_spread_rejected",
              rc == LITENPU_ERR_UNSUPPORTED_OP && g_alloc_ops == 0UL &&
              g_mc.total == 0UL &&
              fence.job_id == 0x5A5A5A5A5A5A5A5AULL);
        rc = kops->submit_batch_ext(
            bctx, gh_arr, bt_arr, 3u,
            (uint32_t)LITENPU_BATCH_FLAG_SPREAD | (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT,
            &fence);
        CHECK("flag_spread_group_rejected",
              rc == LITENPU_ERR_UNSUPPORTED_OP && g_alloc_ops == 0UL &&
              g_mc.total == 0UL);
        rc = kops->submit_batch_ext(
            bctx, gh_arr, bt_arr, 3u,
            (uint32_t)LITENPU_BATCH_FLAG_SPREAD | (1u << 5), &fence);
        CHECK("flag_unknown_precedence",
              rc == LITENPU_ERR_INVALID_ARG && g_alloc_ops == 0UL &&
              g_mc.total == 0UL);
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 0u, 0u, &fence);
        CHECK("flag_zero_items_rejected",
              rc == LITENPU_ERR_INVALID_ARG && g_alloc_ops == 0UL &&
              g_mc.total == 0UL);
        CHECK("flag_no_scratch_side_effect",
              ((npu_dev_ctx_t *)bctx)->batch_scratch == NULL &&
              ((npu_dev_ctx_t *)bctx)->batch_scratch_cap == 0u &&
              g_live_bytes == live0 && g_live_blocks == blocks0);
    }

    /* ---- 2. Cold/warm 3-item batch: 0 warm heap alloc/free, 1 ioctl ---- */
    {
        void *scratch0;
        uint32_t cap0;
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u,
                                    (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT, &fence);
        a0 = g_alloc_ops;
        f0 = g_free_ops;
        i0 = g_mc.total;
        scratch0 = ((npu_dev_ctx_t *)bctx)->batch_scratch;
        cap0 = ((npu_dev_ctx_t *)bctx)->batch_scratch_cap;
        CHECK("batch3_cold_ok",
              rc == LITENPU_OK && fence.target_seq != 0u &&
              fence.job_id == (uint64_t)fence.target_seq);
        CHECK("batch3_cold_one_alloc", a0 == 1UL && f0 == 0UL && g_realloc_grow_ops == 0UL);
        CHECK("batch3_cold_one_ioctl",
              i0 == 1UL && g_mc.submit_batch == 1UL &&
              g_mc.batch_submits_last == 3UL &&
              g_mc.batch_flags_last == NPU_BATCH_GROUP_FENCE &&
              g_mc.batch_total_binds_last == 12UL);
        CHECK("batch3_scratch_stored",
              scratch0 != NULL && cap0 >= 3u &&
              ((npu_dev_ctx_t *)bctx)->bos_active == 6u);
        for (i = 0u; i < 5u; ++i) {
            uint32_t fl = (i == 0u) ? 0u :
                          (i == 1u) ? (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO :
                          (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT;
            uint64_t want_uapi_flags = (fl & (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT) ?
                                       NPU_BATCH_GROUP_FENCE : 0u;
            heap_reset_ops();
            mc_reset_ops();
            rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u, fl, &fence);
            CHECK("batch3_warm_ok",
                  rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
                  g_mc.total == 1UL && g_mc.submit_batch == 1UL &&
                  g_mc.batch_flags_last == (unsigned long)want_uapi_flags &&
                  g_mc.batch_submits_last == 3UL &&
                  g_mc.batch_total_binds_last == 12UL);
            CHECK("batch3_warm_scratch_stable",
                  ((npu_dev_ctx_t *)bctx)->batch_scratch == scratch0 &&
                  ((npu_dev_ctx_t *)bctx)->batch_scratch_cap == cap0);
        }
    }

    /* ---- 3. Large 64-item and max 1024-item batches (0 warm alloc) ---- */
    {
        uint32_t ghs[1024];
        const void *bts[1024];
        for (i = 0u; i < 1024u; ++i) {
            ghs[i] = gh;
            bts[i] = (i & 1u) ? (const void *)&bt1 : (const void *)&bt0;
        }
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, ghs, bts, 64u, 0u, &fence);
        CHECK("batch64_grow_ok",
              rc == LITENPU_OK && g_alloc_ops == 1UL && g_realloc_grow_ops == 1UL &&
              g_free_ops == 0UL && g_mc.total == 1UL &&
              g_mc.batch_submits_last == 64UL);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, ghs, bts, 64u,
                                    (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT, &fence);
        CHECK("batch64_warm_zero_alloc_one_ioctl",
              rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
              g_mc.total == 1UL && g_mc.submit_batch == 1UL &&
              g_mc.batch_submits_last == 64UL &&
              g_mc.batch_flags_last == NPU_BATCH_GROUP_FENCE);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, ghs, bts, 1024u, 0u, &fence);
        CHECK("batch1024_grow_ok",
              rc == LITENPU_OK && g_alloc_ops == 1UL && g_free_ops == 0UL &&
              g_mc.total == 1UL && g_mc.batch_submits_last == 1024UL);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, ghs, bts, 1024u, 0u, &fence);
        CHECK("batch1024_warm_zero_alloc_one_ioctl",
              rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
              g_mc.total == 1UL && g_mc.submit_batch == 1UL);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u, 0u, &fence);
        CHECK("batch3_after_large_zero_alloc",
              rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
              g_mc.total == 1UL);
    }

    /* ---- 4. Scratch allocate/grow failures keep old scratch/no ioctl ---- */
    {
        void *bctx2 = NULL;
        litenpu_dev_addr_t da_w = 0u;
        void *hp_w = NULL;
        litenpu_binding_table_t btx;
        uint32_t ghx = 0u;
        const void *btx_arr[1];
        uint32_t ghx_arr[1];

        rc = ops->open("npu://0", NULL, &bctx2);
        CHECK("ctx2_open_ok", rc == LITENPU_OK && bctx2 != NULL);
        rc = ops->mem_alloc64(bctx2, 4096ULL, 64ULL, &da_w, &hp_w);
        CHECK("ctx2_bo_ok", rc == LITENPU_OK);
        memset(&desc, 0, sizeof(desc));
        memset(&cg, 0, sizeof(cg));
        cg.descs = &desc;
        cg.num_descs = 1u;
        rc = kops->graph_create(bctx2, &cg, &ghx);
        CHECK("ctx2_graph_ok", rc == LITENPU_OK && ghx != 0u);
        litenpu_binding_init(&btx);
        litenpu_binding_set_addr(&btx, NPU_SPACE_INPUT, da_w);
        ghx_arr[0] = ghx;
        btx_arr[0] = &btx;

        /* Cold allocation failure: no scratch stored, no ioctl, no free. */
        heap_reset_ops();
        mc_reset_ops();
        g_fail_at = g_alloc_attempts + 1UL;
        rc = kops->submit_batch_ext(bctx2, ghx_arr, btx_arr, 1u, 0u, &fence);
        CHECK("cold_scratch_enomem",
              rc == LITENPU_ERR_NO_MEM && g_alloc_ops == 0UL &&
              g_free_ops == 0UL && g_mc.total == 0UL &&
              ((npu_dev_ctx_t *)bctx2)->batch_scratch == NULL);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx2, ghx_arr, btx_arr, 1u, 0u, &fence);
        CHECK("cold_scratch_retry_ok",
              rc == LITENPU_OK && g_alloc_ops == 1UL && g_free_ops == 0UL &&
              g_mc.total == 1UL);

        /* Grow failure retains previous scratch/capacity and leaks nothing. */
        {
            uint32_t ghs3[32];
            const void *bts3[32];
            void *ptr_before = ((npu_dev_ctx_t *)bctx2)->batch_scratch;
            uint32_t cap_before = ((npu_dev_ctx_t *)bctx2)->batch_scratch_cap;
            for (i = 0u; i < 32u; ++i) {
                ghs3[i] = ghx;
                bts3[i] = (const void *)&btx;
            }
            heap_reset_ops();
            mc_reset_ops();
            g_fail_at = g_alloc_attempts + 1UL;
            rc = kops->submit_batch_ext(bctx2, ghs3, bts3, 32u, 0u, &fence);
            CHECK("grow_scratch_enomem",
                  rc == LITENPU_ERR_NO_MEM && g_alloc_ops == 0UL &&
                  g_free_ops == 0UL && g_mc.total == 0UL &&
                  ((npu_dev_ctx_t *)bctx2)->batch_scratch == ptr_before &&
                  ((npu_dev_ctx_t *)bctx2)->batch_scratch_cap == cap_before);
            heap_reset_ops();
            mc_reset_ops();
            rc = kops->submit_batch_ext(bctx2, ghx_arr, btx_arr, 1u, 0u, &fence);
            CHECK("old_scratch_usable_after_fail",
                  rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
                  g_mc.total == 1UL);
            heap_reset_ops();
            mc_reset_ops();
            rc = kops->submit_batch_ext(bctx2, ghs3, bts3, 32u, 0u, &fence);
            CHECK("grow_scratch_retry_ok",
                  rc == LITENPU_OK && g_alloc_ops == 1UL && g_free_ops == 0UL &&
                  g_mc.total == 1UL);
            heap_reset_ops();
            mc_reset_ops();
            rc = kops->submit_batch_ext(bctx2, ghs3, bts3, 32u, 0u, &fence);
            CHECK("grow_scratch_warm_zero_alloc",
                  rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
                  g_mc.total == 1UL);
        }
        ops->mem_free64(bctx2, da_w, hp_w, 4096ULL);
        kops->graph_destroy(bctx2, ghx);
        ops->close(bctx2);
    }

    /* ---- 5. Binding/ioctl errors unwind, scratch reusable, no leaks ---- */
    {
        litenpu_binding_table_t bad_bt;
        const void *bad_arr[3];
        unsigned long long live0 = g_live_bytes;

        litenpu_binding_init(&bad_bt);
        litenpu_binding_set_addr(&bad_bt, NPU_SPACE_INPUT,
                                 npu_dev_encode_token(9999u, 0ULL));
        bad_arr[0] = &bt0;
        bad_arr[1] = &bad_bt;
        bad_arr[2] = &bt0;
        heap_reset_ops();
        mc_reset_ops();
        memset(&fence, 0x33, sizeof(fence));
        rc = kops->submit_batch_ext(bctx, gh_arr, bad_arr, 3u, 0u, &fence);
        CHECK("batch_bad_handle_error",
              rc == LITENPU_ERR_INVALID_ARG && g_alloc_ops == 0UL &&
              g_free_ops == 0UL && g_mc.total == 0UL &&
              fence.job_id == 0x3333333333333333ULL);

        litenpu_binding_init(&bad_bt);
        litenpu_binding_set_addr(&bad_bt, NPU_SPACE_INPUT,
                                 da[4] + 4096ULL);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, gh_arr, bad_arr, 3u, 0u, &fence);
        CHECK("batch_bad_offset_bounds",
              rc == LITENPU_ERR_BOUNDS && g_alloc_ops == 0UL &&
              g_mc.total == 0UL);

        heap_reset_ops();
        mc_reset_ops();
        g_force_req = NPU_IOC_SUBMIT_BATCH;
        g_force_errno = EOPNOTSUPP;
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u,
                                    (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT, &fence);
        CHECK("batch_ioctl_errno_mapping",
              rc == LITENPU_ERR_UNSUPPORTED_OP && g_alloc_ops == 0UL &&
              g_free_ops == 0UL && g_mc.total == 1UL &&
              fence.job_id == 0x3333333333333333ULL);
        heap_reset_ops();
        mc_reset_ops();
        rc = kops->submit_batch_ext(bctx, gh_arr, bt_arr, 3u, 0u, &fence);
        CHECK("batch_reusable_after_error",
              rc == LITENPU_OK && g_alloc_ops == 0UL && g_free_ops == 0UL &&
              g_mc.total == 1UL);
        CHECK("batch_error_no_leak", g_live_bytes == live0);
    }

    /* ---- 6. BO_SYNC exact range/direction/zero/no-sentinel ---- */
    {
        uint32_t h0 = npu_dev_token_handle(da[2]);
        unsigned long long live0 = g_live_bytes;

        mc_reset_ops();
        rc = ops->mem_sync64(bctx, da[2] + 64ULL, (uint8_t *)hp[2] + 64,
                             256ULL, LITENPU_SYNC_TO_DEV);
        CHECK("sync_to_dev_exact",
              rc == LITENPU_OK && g_mc.total == 1UL && g_mc.bo_sync == 1UL &&
              g_mc.bo_sync_zero_size == 0UL &&
              g_last_sync.valid && g_last_sync.handle == h0 &&
              g_last_sync.offset == 64ULL && g_last_sync.size == 256ULL &&
              g_last_sync.dir == NPU_BO_SYNC_TO_DEVICE);

        mc_reset_ops();
        rc = ops->mem_sync64(bctx, da[2] + 128ULL, (uint8_t *)hp[2] + 128,
                             512ULL, LITENPU_SYNC_FROM_DEV);
        CHECK("sync_from_dev_exact",
              rc == LITENPU_OK && g_mc.bo_sync == 1UL &&
              g_last_sync.offset == 128ULL && g_last_sync.size == 512ULL &&
              g_last_sync.dir == NPU_BO_SYNC_FROM_DEVICE);

        mc_reset_ops();
        rc = ops->mem_sync64(bctx, da[2] + 96ULL, (uint8_t *)hp[2] + 96,
                             128ULL,
                             LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV);
        CHECK("sync_both_dirs_exact",
              rc == LITENPU_OK && g_mc.bo_sync == 1UL &&
              g_last_sync.offset == 96ULL && g_last_sync.size == 128ULL &&
              g_last_sync.dir == (NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE));

        mc_reset_ops();
        rc = ops->mem_sync64(bctx, da[0], hp[0], 0ULL, LITENPU_SYNC_TO_DEV);
        CHECK("sync_zero_size_skip_no_ioctl",
              rc == LITENPU_OK && g_mc.total == 0UL && g_mc.bo_sync == 0UL &&
              g_mc.bo_sync_zero_size == 0UL);
        rc = ops->mem_sync64(bctx, da[0] + 4096ULL, hp[0], 0ULL,
                             LITENPU_SYNC_FROM_DEV);
        CHECK("sync_zero_size_at_end_skip",
              rc == LITENPU_OK && g_mc.total == 0UL);
        rc = ops->mem_sync64(bctx, da[0], hp[0], 0ULL, 0u);
        CHECK("sync_zero_size_bad_dir",
              rc == LITENPU_ERR_INVALID_ARG && g_mc.total == 0UL);
        rc = ops->mem_sync64(bctx, da[0], hp[0], 64ULL, 0u);
        CHECK("sync_bad_dir", rc == LITENPU_ERR_INVALID_ARG && g_mc.total == 0UL);
        rc = ops->mem_sync64(bctx, da[0] + 4096ULL, hp[0], 1ULL,
                             LITENPU_SYNC_TO_DEV);
        CHECK("sync_off_oob_bounds",
              rc == LITENPU_ERR_BOUNDS && g_mc.total == 0UL);
        rc = ops->mem_sync64(bctx, da[0] + 4000ULL, hp[0], 97ULL,
                             LITENPU_SYNC_TO_DEV);
        CHECK("sync_len_oob_bounds",
              rc == LITENPU_ERR_BOUNDS && g_mc.total == 0UL);
        rc = ops->mem_sync64(bctx, npu_dev_encode_token(3500u, 0ULL), hp[0],
                             64ULL, LITENPU_SYNC_TO_DEV);
        CHECK("sync_unknown_handle",
              rc == LITENPU_ERR_INVALID_ARG && g_mc.total == 0UL);
        CHECK("sync_error_no_leak", g_live_bytes == live0);
    }

    /* ---- 7. Indexed BO lookup: O(1) probes with many BOs, reuse correctness ---- */
    {
        void *bctx3 = NULL;
        const uint32_t N = 2048u;
        litenpu_dev_addr_t *da3 = (litenpu_dev_addr_t *)calloc(N, sizeof(*da3));
        void **hp3 = (void **)calloc(N, sizeof(*hp3));
        uint32_t ok_alloc = 1u;
        unsigned long long probes;
        unsigned long calls;
        unsigned long base_bo_live = g_mc.bo_live;
        unsigned long base_mmap_live = g_mc.mmap_live;

        CHECK("hash_arrays_alloc", da3 != NULL && hp3 != NULL);
        rc = ops->open("npu://0", NULL, &bctx3);
        CHECK("hash_ctx_open_ok", rc == LITENPU_OK && bctx3 != NULL);
        mc_reset_ops();
        for (i = 0u; i < N; ++i) {
            rc = ops->mem_alloc64(bctx3, 64ULL, 64ULL, &da3[i], &hp3[i]);
            if (rc != LITENPU_OK) {
                ok_alloc = 0u;
                break;
            }
        }
        CHECK("hash_2048_bo_alloc_ok",
              ok_alloc == 1u && g_mc.bo_live == base_bo_live + N &&
              ((npu_dev_ctx_t *)bctx3)->bos_active == N);

        /* Bind all 6 bindable spaces to distinct high-index BOs and submit. */
        {
            litenpu_binding_table_t hbt;
            uint32_t hgh = 0u;
            litenpu_hw_tile_desc_t hdesc;
            litenpu_cmd_graph_t hcg;
            litenpu_fence_t hf;
            uint32_t picks[6] = { 1u, 500u, 1000u, 1500u, 1800u, 2047u };
            memset(&hdesc, 0, sizeof(hdesc));
            memset(&hcg, 0, sizeof(hcg));
            hcg.descs = &hdesc;
            hcg.num_descs = 1u;
            rc = kops->graph_create(bctx3, &hcg, &hgh);
            CHECK("hash_graph_create_ok", rc == LITENPU_OK && hgh != 0u);
            litenpu_binding_init(&hbt);
            for (i = 0u; i < 6u; ++i) {
                litenpu_binding_set_addr(&hbt, (uint8_t)(i + 1u), da3[picks[i]]);
            }
            ((npu_dev_ctx_t *)bctx3)->bo_lookup_calls = 0u;
            ((npu_dev_ctx_t *)bctx3)->bo_lookup_probes = 0u;
            mc_reset_ops();
            rc = kops->submit_graph_ext(bctx3, hgh, &hbt, NULL, &hf);
            calls = (unsigned long)((npu_dev_ctx_t *)bctx3)->bo_lookup_calls;
            probes = (unsigned long long)((npu_dev_ctx_t *)bctx3)->bo_lookup_probes;
            CHECK("hash_submit_6_bindings_ok",
                  rc == LITENPU_OK && g_mc.submit == 1UL &&
                  g_mc.submit_binds_last == 6UL && calls == 6UL);
            CHECK("hash_lookup_probes_bounded",
                  probes > 0ULL && probes <= 6ULL * 8ULL);
            printf("METRIC hash_lookup bo_count=%u bindings=%lu calls=%lu probes=%llu avg_x100=%llu\n",
                   N, calls, calls, probes,
                   calls ? (probes * 100ULL) / (unsigned long long)calls : 0ULL);
            kops->graph_destroy(bctx3, hgh);
        }

        /* Verify every live handle resolves to the right size via internal lookup. */
        ((npu_dev_ctx_t *)bctx3)->bo_lookup_calls = 0u;
        ((npu_dev_ctx_t *)bctx3)->bo_lookup_probes = 0u;
        {
            uint32_t mismatch = 0u;
            for (i = 0u; i < N; ++i) {
                uint64_t sz = 0ULL;
                uint32_t h = npu_dev_token_handle(da3[i]);
                pthread_mutex_lock(&((npu_dev_ctx_t *)bctx3)->lock);
                if (!npu_dev_lookup_bo_size_locked((npu_dev_ctx_t *)bctx3, h, &sz) ||
                    sz != 64ULL) {
                    mismatch++;
                }
                pthread_mutex_unlock(&((npu_dev_ctx_t *)bctx3)->lock);
            }
            calls = (unsigned long)((npu_dev_ctx_t *)bctx3)->bo_lookup_calls;
            probes = (unsigned long long)((npu_dev_ctx_t *)bctx3)->bo_lookup_probes;
            CHECK("hash_all_handles_resolve_after_rehash",
                  mismatch == 0u && calls == N);
            CHECK("hash_all_probes_bounded",
                  probes > 0ULL && probes <= (unsigned long long)N * 4ULL);
            printf("METRIC hash_lookup_all bo_count=%u calls=%lu probes=%llu avg_x100=%llu\n",
                   N, calls, probes,
                   calls ? (probes * 100ULL) / (unsigned long long)calls : 0ULL);
        }

        /* Free then reuse a lowest handle with a different size. */
        {
            uint32_t hf = npu_dev_token_handle(da3[0]);
            litenpu_dev_addr_t nda = 0ULL;
            void *nhp = NULL;
            uint64_t sz = 0ULL;
            ops->mem_free64(bctx3, da3[0], hp3[0], 64ULL);
            da3[0] = 0ULL;
            hp3[0] = NULL;
            mc_reset_ops();
            rc = ops->mem_sync64(bctx3, npu_dev_encode_token(hf, 0ULL), NULL,
                                 64ULL, LITENPU_SYNC_TO_DEV);
            CHECK("hash_freed_handle_rejected",
                  rc == LITENPU_ERR_INVALID_ARG && g_mc.total == 0UL);
            rc = ops->mem_alloc64(bctx3, 8192ULL, 64ULL, &nda, &nhp);
            CHECK("hash_reuse_alloc_ok", rc == LITENPU_OK && nda != 0ULL &&
                  npu_dev_token_handle(nda) == hf);
            da3[0] = nda;
            hp3[0] = nhp;
            pthread_mutex_lock(&((npu_dev_ctx_t *)bctx3)->lock);
            CHECK("hash_reuse_size_updated",
                  npu_dev_lookup_bo_size_locked((npu_dev_ctx_t *)bctx3, hf, &sz) &&
                  sz == 8192ULL);
            pthread_mutex_unlock(&((npu_dev_ctx_t *)bctx3)->lock);
            mc_reset_ops();
            rc = ops->mem_sync64(bctx3, da3[0], hp3[0], 8193ULL,
                                 LITENPU_SYNC_TO_DEV);
            CHECK("hash_reuse_old_size_bounds",
                  rc == LITENPU_ERR_BOUNDS && g_mc.total == 0UL);
            rc = ops->mem_sync64(bctx3, da3[0], hp3[0], 8192ULL,
                                 LITENPU_SYNC_FROM_DEV);
            CHECK("hash_reuse_new_size_sync_ok",
                  rc == LITENPU_OK && g_mc.bo_sync == 1UL &&
                  g_last_sync.handle == hf && g_last_sync.size == 8192ULL);
        }

        /* Free all; lookup of freed handles fails; registry counters balance. */
        for (i = 0u; i < N; ++i) {
            if (da3[i] != 0ULL) {
                ops->mem_free64(bctx3, da3[i], hp3[i], 0ULL);
            }
        }
        CHECK("hash_all_freed",
              ((npu_dev_ctx_t *)bctx3)->bos_active == 0u &&
              g_mc.bo_live == base_bo_live &&
              g_mc.mmap_live == base_mmap_live);
        rc = ops->mem_sync64(bctx3, npu_dev_encode_token(77u, 0ULL), NULL,
                             64ULL, LITENPU_SYNC_TO_DEV);
        CHECK("hash_freed_all_lookup_fails", rc == LITENPU_ERR_INVALID_ARG);
        ops->close(bctx3);
        free(da3);
        free(hp3);
    }

    /* ---- 8. NO_SYNC coherence semantics on bindings ---- */
    {
        void *bctx_loc = NULL;
        litenpu_dev_addr_t lda_w = 0u, lda_a = 0u, lda_i = 0u, lda_o = 0u;
        void *lhp_w = NULL, *lhp_a = NULL, *lhp_i = NULL, *lhp_o = NULL;
        litenpu_binding_table_t lbt;
        litenpu_hw_tile_desc_t ld;
        litenpu_cmd_graph_t lcg;
        litenpu_fence_t lf;
        uint32_t lgh = 0u;
        struct npu_space_binding b;
        g_mock_device_local = 1u;
        rc = ops->open("npu://0", NULL, &bctx_loc);
        CHECK("local_ctx_open_ok", rc == LITENPU_OK && bctx_loc != NULL);
        rc = ops->mem_alloc64(bctx_loc, 4096ULL, 64ULL, &lda_w, &lhp_w);
        rc |= ops->mem_alloc64(bctx_loc, 4096ULL, 64ULL, &lda_a, &lhp_a);
        rc |= ops->mem_alloc64(bctx_loc, 4096ULL, 64ULL, &lda_i, &lhp_i);
        rc |= ops->mem_alloc64(bctx_loc, 4096ULL, 64ULL, &lda_o, &lhp_o);
        CHECK("local_bos_alloc_ok", rc == LITENPU_OK);
        memset(&ld, 0, sizeof(ld));
        memset(&lcg, 0, sizeof(lcg));
        lcg.descs = &ld;
        lcg.num_descs = 1u;
        rc = kops->graph_create(bctx_loc, &lcg, &lgh);
        CHECK("local_graph_ok", rc == LITENPU_OK && lgh != 0u);
        make_bt(&lbt, lda_w, lda_a, lda_i, lda_o);
        mc_reset_ops();
        rc = kops->submit_graph_ext(bctx_loc, lgh, &lbt, NULL, &lf);
        CHECK("local_submit_ok",
              rc == LITENPU_OK && g_last_submit_nbinds == 4u);
        CHECK("local_binds_nosync_flags",
              find_bind(g_last_submit_binds, 4u, NPU_SPACE_INPUT, &b) &&
              b.flags == 0u &&
              find_bind(g_last_submit_binds, 4u, NPU_SPACE_OUTPUT, &b) &&
              b.flags == 0u &&
              find_bind(g_last_submit_binds, 4u, NPU_SPACE_ARENA, &b) &&
              b.flags == 0u);
        /* Explicit exact sync still works on device-local memory. */
        mc_reset_ops();
        rc = ops->mem_sync64(bctx_loc, lda_i + 32ULL, (uint8_t *)lhp_i + 32,
                             64ULL, LITENPU_SYNC_TO_DEV);
        CHECK("local_explicit_sync_exact",
              rc == LITENPU_OK && g_mc.bo_sync == 1UL &&
              g_last_sync.offset == 32ULL && g_last_sync.size == 64ULL);
        kops->graph_destroy(bctx_loc, lgh);
        ops->mem_free64(bctx_loc, lda_w, lhp_w, 4096ULL);
        ops->mem_free64(bctx_loc, lda_a, lhp_a, 4096ULL);
        ops->mem_free64(bctx_loc, lda_i, lhp_i, 4096ULL);
        ops->mem_free64(bctx_loc, lda_o, lhp_o, 4096ULL);
        ops->close(bctx_loc);
        g_mock_device_local = 0u;
    }

    /* ---- 9. Per-BO ioctl counts (create/map/mmap/destroy) exact ---- */
    {
        litenpu_dev_addr_t tda = 0u;
        void *thp = NULL;
        mc_reset_ops();
        rc = ops->mem_alloc64(bctx, 4096ULL, 64ULL, &tda, &thp);
        CHECK("bo_alloc_three_ops",
              rc == LITENPU_OK && g_mc.bo_create == 1UL && g_mc.bo_map == 1UL &&
              g_mc.mmap_calls == 1UL && g_mc.bo_destroy == 0UL &&
              g_mc.total == 2UL);
        mc_reset_ops();
        ops->mem_free64(bctx, tda, thp, 4096ULL);
        CHECK("bo_free_destroy_unmap",
              g_mc.bo_destroy == 1UL && g_mc.munmap_calls == 1UL &&
              g_mc.total == 1UL);
        printf("METRIC bo_ops_per_lifecycle create=1 map=1 mmap=1 destroy=1 ioctl_alloc=2 ioctl_lifecycle=3\n");
    }

    /* Close primary ctx; destroy tracked BOs + graph; no leaks. */
    for (i = 0u; i < 6u; ++i) {
        if (da[i] != 0ULL) {
            ops->mem_free64(bctx, da[i], hp[i], 4096ULL);
            da[i] = 0ULL;
        }
    }
    kops->graph_destroy(bctx, gh);
    ops->close(bctx);
    bctx = NULL;

    CHECK("backend_final_no_heap_blocks", g_live_blocks == 0UL && g_live_bytes == 0ULL);
    CHECK("backend_final_no_mock_leaks",
          g_mc.bo_live == 0UL && g_mc.graph_live == 0UL && g_mc.mmap_live == 0UL);
    (void)a0; (void)f0; (void)i0; (void)r0;
    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
"""


# ---------------------------------------------------------------------------
# Runtime + real backend scenario harness (driver/common/*.c + backend)
# ---------------------------------------------------------------------------
_RUNTIME_HARNESS_C = r"""
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "litenpu_backend.h"
#include "litenpu_bo.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_context.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_internal.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "litenpu_session.h"
#include "uapi/litenpu.h"

static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

/* Backend heap allocation wrappers/counters. */
typedef struct { size_t size; uint64_t magic; } rtest_hdr_t;
#define RTEST_HDR_MAGIC 0x4d46323352554e54ULL
static unsigned long g_alloc_ops, g_free_ops, g_alloc_attempts;
static unsigned long long g_live_bytes;
static unsigned long g_live_blocks;

static void *rt_alloc(size_t n, bool zero)
{
    rtest_hdr_t *h;
    g_alloc_attempts++;
    if (n == 0u) n = 1u;
    h = zero ? calloc(1u, sizeof(*h) + n) : malloc(sizeof(*h) + n);
    if (h == NULL) return NULL;
    h->size = n;
    h->magic = RTEST_HDR_MAGIC;
    g_alloc_ops++;
    g_live_blocks++;
    g_live_bytes += n;
    return (void *)(h + 1);
}
static void *rt_malloc(size_t n) { return rt_alloc(n, false); }
static void *rt_calloc(size_t n, size_t s)
{
    if (s != 0u && n > SIZE_MAX / s) return NULL;
    return rt_alloc(n * s, true);
}
static void *rt_realloc(void *p, size_t n)
{
    rtest_hdr_t *h, *nh;
    size_t old;
    if (p == NULL) return rt_malloc(n);
    g_alloc_attempts++;
    h = ((rtest_hdr_t *)p) - 1;
    if (h->magic != RTEST_HDR_MAGIC) abort();
    old = h->size;
    if (n == 0u) n = 1u;
    nh = (rtest_hdr_t *)realloc(h, sizeof(*nh) + n);
    if (nh == NULL) return NULL;
    nh->size = n;
    nh->magic = RTEST_HDR_MAGIC;
    g_live_bytes = (g_live_bytes - old) + n;
    g_alloc_ops++;
    return (void *)(nh + 1);
}
static void rt_free(void *p)
{
    rtest_hdr_t *h;
    if (p == NULL) return;
    h = ((rtest_hdr_t *)p) - 1;
    if (h->magic != RTEST_HDR_MAGIC) abort();
    h->magic = 0ULL;
    g_free_ops++;
    g_live_blocks--;
    g_live_bytes -= h->size;
    free(h);
}
static void heap_reset_ops(void)
{
    g_alloc_ops = 0UL;
    g_free_ops = 0UL;
    g_alloc_attempts = 0UL;
}

/* Mock UAPI device/ioctl/mmap/poll. */
#define RT_MAX_BOS     256u
#define RT_MAX_GRAPHS  256u
typedef struct { bool live; uint64_t size; uint64_t alloc_size; uint32_t flags; } rt_bo_t;
typedef struct {
    unsigned long total;
    unsigned long query_device;
    unsigned long query_stats;
    unsigned long bo_create;
    unsigned long bo_map;
    unsigned long bo_destroy;
    unsigned long bo_sync;
    unsigned long bo_sync_zero_size;
    unsigned long bo_sync_full_range;
    unsigned long graph_create_v2;
    unsigned long graph_destroy;
    unsigned long submit;
    unsigned long submit_batch;
    unsigned long batch_items_last;
    unsigned long batch_max_items;
    unsigned long batch_flags_last;
    unsigned long wait;
    unsigned long other;
    unsigned long mmap_calls;
    unsigned long munmap_calls;
    unsigned long mmap_live;
    unsigned long bo_live;
    unsigned long graph_live;
} rt_counters_t;

static rt_counters_t g_rc;
static rt_bo_t g_rt_bos[RT_MAX_BOS + 1u];
static bool g_rt_graphs[RT_MAX_GRAPHS + 1u];
static uint32_t g_next_fence = 500u;
static struct npu_ioc_bo_sync g_last_sync;

static void rt_reset_ops(void)
{
    unsigned long bo_live = g_rc.bo_live;
    unsigned long graph_live = g_rc.graph_live;
    unsigned long mmap_live = g_rc.mmap_live;
    memset(&g_rc, 0, sizeof(g_rc));
    g_rc.bo_live = bo_live;
    g_rc.graph_live = graph_live;
    g_rc.mmap_live = mmap_live;
    memset(&g_last_sync, 0, sizeof(g_last_sync));
}

static int rt_fail(int err) { errno = err; return -1; }

static int rt_find_free_bo(void)
{
    uint32_t h;
    for (h = 1u; h <= RT_MAX_BOS; ++h) {
        if (!g_rt_bos[h].live) return (int)h;
    }
    return -1;
}

static int rt_check_binds(const struct npu_space_binding *b, uint32_t n)
{
    uint32_t i, seen = 0u;
    if (n > NPU_UAPI_MAX_BINDINGS) return rt_fail(EINVAL);
    for (i = 0u; i < n; ++i) {
        uint32_t sp = b[i].space_id, h = b[i].bo_handle;
        if (sp == 0u || sp >= 7u || (seen & (1u << sp)) != 0u) return rt_fail(EINVAL);
        seen |= (1u << sp);
        if (h == 0u || h > RT_MAX_BOS || !g_rt_bos[h].live) return rt_fail(EINVAL);
        if (b[i].offset >= g_rt_bos[h].size) return rt_fail(EACCES);
    }
    return 0;
}

static int mock_open(const char *path, int flags, ...)
{
    (void)flags;
    if (path != NULL && strstr(path, "npu") != NULL) return 700;
    return rt_fail(ENOENT);
}
static int mock_close(int fd) { (void)fd; return 0; }

static int mock_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    void *arg;
    (void)fd;
    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);
    g_rc.total++;

    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *info = (struct npu_ioc_device_info *)arg;
        g_rc.query_device++;
        memset(info, 0, sizeof(*info));
        info->abi_version = NPU_UAPI_ABI_VERSION;
        info->drv_version = 0x00070000u;
        info->hw_abi_version = 3u;
        info->num_cores = 1u;
        info->tile_m = 16u;
        info->tile_n = 16u;
        info->tile_k = 16u;
        info->simd_k = 8u;
        info->lanes_n = 8u;
        info->dma_bytes = 16u;
        info->feature_mask = 0xFu;
        info->feature_mask_any = 0xFu;
        info->dtype_mask = 0xFFFFFFFFu;
        info->mem_is_device_local = 0u;
        info->phys_addr_bits = 48u;
        info->mem_total_bytes = 64ULL * 1024ULL * 1024ULL;
        info->mem_free_bytes = 64ULL * 1024ULL * 1024ULL;
        info->onchip_total_bytes = 0ULL;
        snprintf(info->name, sizeof(info->name), "mock-npu-mf23-rt");
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        errno = ENOTTY;
        return -1;
    }
    if (req == NPU_IOC_QUERY_STATS) {
        struct npu_ioc_device_stats *st = (struct npu_ioc_device_stats *)arg;
        g_rc.query_stats++;
        memset(st, 0, sizeof(*st));
        st->num_cores = 1u;
        return 0;
    }
    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *c = (struct npu_ioc_bo_create *)arg;
        int h;
        uint64_t alloc_sz;
        g_rc.bo_create++;
        if (c->size == 0u) return rt_fail(EINVAL);
        h = rt_find_free_bo();
        if (h < 0) return rt_fail(ENOMEM);
        alloc_sz = (c->size + 4095ULL) & ~4095ULL;
        if (alloc_sz < c->size) return rt_fail(EINVAL);
        g_rt_bos[h].live = true;
        g_rt_bos[h].size = c->size;
        g_rt_bos[h].alloc_size = alloc_sz;
        g_rt_bos[h].flags = c->flags;
        c->handle = (uint32_t)h;
        g_rc.bo_live++;
        return 0;
    }
    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        g_rc.bo_map++;
        if (m->handle == 0u || m->handle > RT_MAX_BOS || !g_rt_bos[m->handle].live)
            return rt_fail(EINVAL);
        m->mmap_offset = ((uint64_t)m->handle) << 12;
        m->size = g_rt_bos[m->handle].alloc_size;
        return 0;
    }
    if (req == NPU_IOC_BO_DESTROY) {
        struct npu_ioc_bo_destroy *d = (struct npu_ioc_bo_destroy *)arg;
        g_rc.bo_destroy++;
        if (d->handle != 0u && d->handle <= RT_MAX_BOS && g_rt_bos[d->handle].live) {
            g_rt_bos[d->handle].live = false;
            g_rc.bo_live--;
        }
        return 0;
    }
    if (req == NPU_IOC_BO_SYNC) {
        struct npu_ioc_bo_sync *s = (struct npu_ioc_bo_sync *)arg;
        g_rc.bo_sync++;
        if (s->handle == 0u || s->handle > RT_MAX_BOS || !g_rt_bos[s->handle].live)
            return rt_fail(EINVAL);
        if (s->dir == 0u || (s->dir & ~(NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE)) != 0u)
            return rt_fail(EINVAL);
        if (s->size == 0u) {
            g_rc.bo_sync_zero_size++;
            return rt_fail(EINVAL);
        }
        if (s->offset > g_rt_bos[s->handle].size ||
            s->size > g_rt_bos[s->handle].size - s->offset) {
            return rt_fail(EINVAL);
        }
        if (s->offset == 0u && s->size == g_rt_bos[s->handle].size) {
            g_rc.bo_sync_full_range++;
        }
        g_last_sync = *s;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_CREATE_V2) {
        struct npu_ioc_graph_create_v2 *g = (struct npu_ioc_graph_create_v2 *)arg;
        uint32_t h;
        g_rc.graph_create_v2++;
        if (g->abi_version != NPU_UAPI_ABI_VERSION ||
            g->struct_size != (uint32_t)sizeof(*g) ||
            g->flags != 0u || g->reserved0 != 0u || g->reserved1 != 0u ||
            g->num_descs == 0u || g->descs_ptr == 0ULL ||
            ((g->num_relocs == 0u) != (g->relocs_ptr == 0ULL))) {
            return rt_fail(EINVAL);
        }
        for (h = 1u; h <= RT_MAX_GRAPHS; ++h) if (!g_rt_graphs[h]) break;
        if (h > RT_MAX_GRAPHS) return rt_fail(ENOMEM);
        g_rt_graphs[h] = true;
        g_rc.graph_live++;
        g->graph_handle = h;
        g->used_space_mask = 0x7Eu;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_DESTROY) {
        struct npu_ioc_graph_destroy *d = (struct npu_ioc_graph_destroy *)arg;
        g_rc.graph_destroy++;
        if (d->graph_handle != 0u && d->graph_handle <= RT_MAX_GRAPHS &&
            g_rt_graphs[d->graph_handle]) {
            g_rt_graphs[d->graph_handle] = false;
            g_rc.graph_live--;
        }
        return 0;
    }
    if (req == NPU_IOC_SUBMIT) {
        struct npu_ioc_submit *s = (struct npu_ioc_submit *)arg;
        int rc;
        g_rc.submit++;
        if (s->graph_handle == 0u || s->graph_handle > RT_MAX_GRAPHS ||
            !g_rt_graphs[s->graph_handle]) return rt_fail(EINVAL);
        rc = rt_check_binds((const struct npu_space_binding *)(uintptr_t)s->bindings_ptr,
                            s->num_bindings);
        if (rc != 0) return rc;
        s->fence_id = g_next_fence++;
        return 0;
    }
    if (req == NPU_IOC_SUBMIT_BATCH) {
        struct npu_ioc_submit_batch *b = (struct npu_ioc_submit_batch *)arg;
        const struct npu_ioc_submit *subs =
            (const struct npu_ioc_submit *)(uintptr_t)b->submits_ptr;
        uint32_t i;
        g_rc.submit_batch++;
        if (b->num_submits == 0u || b->num_submits > NPU_UAPI_MAX_BATCH ||
            b->submits_ptr == 0ULL || b->fences_out_ptr != 0ULL ||
            (b->flags & ~NPU_BATCH_FLAG_MASK) != 0u) {
            return rt_fail(EINVAL);
        }
        for (i = 0u; i < b->num_submits; ++i) {
            int rc;
            if (subs[i].graph_handle == 0u ||
                subs[i].graph_handle > RT_MAX_GRAPHS ||
                !g_rt_graphs[subs[i].graph_handle]) return rt_fail(EINVAL);
            rc = rt_check_binds(
                (const struct npu_space_binding *)(uintptr_t)subs[i].bindings_ptr,
                subs[i].num_bindings);
            if (rc != 0) return rc;
        }
        g_rc.batch_items_last = b->num_submits;
        if (b->num_submits > g_rc.batch_max_items) g_rc.batch_max_items = b->num_submits;
        g_rc.batch_flags_last = b->flags;
        b->group_fence = g_next_fence++;
        return 0;
    }
    if (req == NPU_IOC_WAIT) {
        struct npu_ioc_wait *w = (struct npu_ioc_wait *)arg;
        g_rc.wait++;
        if (w->fence_id == 0u) return rt_fail(EINVAL);
        w->status = 0;
        w->core_mask = 1u;
        w->hw_cycles = 10ULL;
        w->stall_cycles = 2ULL;
        return 0;
    }
    g_rc.other++;
    return rt_fail(EINVAL);
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    g_rc.mmap_calls++;
    if (length == 0u) length = 1u;
    {
        void *p = calloc(1u, length);
        if (p != NULL) g_rc.mmap_live++;
        return p;
    }
}
static int mock_munmap(void *addr, size_t length)
{
    (void)length;
    if (addr != NULL) {
        g_rc.munmap_calls++;
        if (g_rc.mmap_live > 0UL) g_rc.mmap_live--;
        free(addr);
    }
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
#define malloc rt_malloc
#define calloc rt_calloc
#define realloc rt_realloc
#define free   rt_free

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef poll
#undef malloc
#undef calloc
#undef realloc
#undef free

/* Runtime host allocator hooks (not counted in backend heap counters). */
static void *rt_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void *p = NULL;
    (void)user_ctx;
    if (align < sizeof(void *)) align = sizeof(void *);
    if (size == 0u) size = 1u;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    memset(p, 0, size);
    return p;
}
static void rt_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

typedef struct {
    litenpu_device_t *dev;
    litenpu_model_t *model;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    uint8_t *in_buf;
    uint8_t *out_buf;
    litenpu_tensor_view_t iv;
    litenpu_tensor_view_t ov;
    unsigned long model_bos;
} env_t;

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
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

static int env_setup(env_t *e, const char *pkg_path, bool need_ctx)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    litenpu_device_cfg_t dcfg;
    litenpu_model_cfg_t mcfg;
    void *bctx = NULL;
    size_t pkg_len = 0u;
    uint8_t *pkg;
    int rc;

    memset(e, 0, sizeof(*e));
    rc = ops->open("npu://0", NULL, &bctx);
    if (rc != LITENPU_OK) return rc;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = rt_host_alloc;
    dcfg.platform_hooks.host_free = rt_host_free;
    dcfg.platform_hooks.user_ctx = NULL;
    dcfg.default_timeout_ms = 1000u;
    rc = litenpu_open_with_backend(ops, bctx, true, &dcfg, &e->dev);
    if (rc != LITENPU_OK) return rc;
    pkg = read_file(pkg_path, &pkg_len);
    if (pkg == NULL) return LITENPU_ERR_NOT_FOUND;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(e->dev, pkg, pkg_len, &mcfg, &e->model);
    free(pkg);
    if (rc != LITENPU_OK) return rc;
    rc = litenpu_model_get_input_info(e->model, 0u, &e->in_info);
    if (rc != LITENPU_OK) return rc;
    rc = litenpu_model_get_output_info(e->model, 0u, &e->out_info);
    if (rc != LITENPU_OK) return rc;
    e->in_buf = (uint8_t *)calloc(1u, e->in_info.byte_size ? e->in_info.byte_size : 1u);
    e->out_buf = (uint8_t *)calloc(1u, e->out_info.byte_size ? e->out_info.byte_size : 1u);
    if (e->in_buf == NULL || e->out_buf == NULL) return LITENPU_ERR_NO_MEM;
    make_view(&e->in_info, e->in_buf, &e->iv);
    make_view(&e->out_info, e->out_buf, &e->ov);
    e->model_bos = g_rc.bo_live;
    (void)need_ctx;
    return LITENPU_OK;
}

static void env_destroy_io(env_t *e)
{
    free(e->in_buf);
    free(e->out_buf);
    e->in_buf = NULL;
    e->out_buf = NULL;
}

static void env_close(env_t *e)
{
    if (e->model != NULL) {
        litenpu_model_destroy(e->model);
        e->model = NULL;
    }
    if (e->dev != NULL) {
        litenpu_close(e->dev);
        e->dev = NULL;
    }
    env_destroy_io(e);
}

/* Scenario 1: pure sync 3 runs via context; metrics + §5.7 assertions. */
static void scenario_pure_sync(const char *pkg_path)
{
    env_t e;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    int rc;
    uint32_t i;
    unsigned long total_expected;
    unsigned long base_graphs;
    unsigned long base_bo_live;
    unsigned long base_mmap_live;

    CHECK("pure_env_setup", env_setup(&e, pkg_path, true) == LITENPU_OK);
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = (int)LITENPU_FALLBACK_AUTO_CPU;
    ccfg.timeout_ms = 1000u;
    rc = litenpu_model_create_context(e.model, &ccfg, &ctx);
    CHECK("pure_ctx_create", rc == LITENPU_OK && ctx != NULL);
    base_graphs = g_rc.graph_live;
    base_bo_live = g_rc.bo_live;
    base_mmap_live = g_rc.mmap_live;
    rt_reset_ops();
    heap_reset_ops();
    for (i = 0u; i < 3u; ++i) {
        rc = litenpu_context_run(ctx, &e.iv, 1u, &e.ov, 1u, NULL);
        CHECK("pure_run_ok", rc == LITENPU_OK);
    }
    total_expected = g_rc.graph_create_v2 + g_rc.submit + g_rc.submit_batch +
                     g_rc.wait + g_rc.bo_sync;
    printf("METRIC pure_sync_3runs runs=3 graph_create=%lu submit=%lu submit_batch=%lu "
           "wait=%lu bo_sync=%lu total_ioctl=%lu sync_zero=%lu sync_span_eq_bo=%lu "
           "bo_create=%lu bo_destroy=%lu mmap=%lu\n",
           g_rc.graph_create_v2, g_rc.submit, g_rc.submit_batch, g_rc.wait,
           g_rc.bo_sync, g_rc.total, g_rc.bo_sync_zero_size,
           g_rc.bo_sync_full_range, g_rc.bo_create, g_rc.bo_destroy, g_rc.mmap_calls);
    CHECK("pure_no_extra_ioctls", g_rc.total == total_expected);
    CHECK("pure_graph_create_once", g_rc.graph_create_v2 == 1UL &&
          g_rc.graph_live == base_graphs + 1UL);
    CHECK("pure_submit_wait_per_run", g_rc.submit == 3UL && g_rc.wait == 3UL &&
          g_rc.submit_batch == 0UL);
    CHECK("pure_bo_sync_range_cap",
          g_rc.bo_sync > 0UL && g_rc.bo_sync <= 6UL &&
          g_rc.bo_sync_zero_size == 0UL);
    CHECK("pure_ioctl_total_target_le13",
          g_rc.total <= 13UL &&
          g_rc.bo_create == 0UL && g_rc.bo_destroy == 0UL && g_rc.mmap_calls == 0UL);
    CHECK("pure_warm_no_bo_alloc", g_rc.bo_live == base_bo_live &&
          g_rc.mmap_live == base_mmap_live);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    CHECK("pure_graph_destroy_matches", g_rc.graph_destroy == g_rc.graph_create_v2 &&
          g_rc.graph_live == base_graphs);
    CHECK("pure_ctx_destroy_frees_workspace", g_rc.bo_live == e.model_bos &&
          g_rc.mmap_live == 3UL);
    env_close(&e);
    CHECK("pure_close_no_leaks", g_rc.bo_live == 0UL && g_rc.graph_live == 0UL &&
          g_rc.mmap_live == 0UL && g_live_blocks == 0UL && g_live_bytes == 0ULL);
}

/* Scenario 2: hybrid 3-segment sync 3 runs via context. */
static void scenario_hybrid_sync(const char *pkg_path)
{
    env_t e;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    int rc;
    uint32_t i;
    unsigned long total_expected;
    unsigned long base_graphs;

    CHECK("hybrid_env_setup", env_setup(&e, pkg_path, true) == LITENPU_OK);
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = (int)LITENPU_FALLBACK_AUTO_CPU;
    ccfg.timeout_ms = 1000u;
    rc = litenpu_model_create_context(e.model, &ccfg, &ctx);
    CHECK("hybrid_ctx_create", rc == LITENPU_OK && ctx != NULL);
    base_graphs = g_rc.graph_live;
    rt_reset_ops();
    heap_reset_ops();
    for (i = 0u; i < 3u; ++i) {
        rc = litenpu_context_run(ctx, &e.iv, 1u, &e.ov, 1u, NULL);
        CHECK("hybrid_run_ok", rc == LITENPU_OK);
    }
    total_expected = g_rc.graph_create_v2 + g_rc.submit + g_rc.submit_batch +
                     g_rc.wait + g_rc.bo_sync;
    printf("METRIC hybrid_sync_3runs runs=3 graph_create=%lu submit=%lu submit_batch=%lu "
           "wait=%lu bo_sync=%lu total_ioctl=%lu sync_zero=%lu sync_span_eq_bo=%lu "
           "bo_create=%lu bo_destroy=%lu mmap=%lu\n",
           g_rc.graph_create_v2, g_rc.submit, g_rc.submit_batch, g_rc.wait,
           g_rc.bo_sync, g_rc.total, g_rc.bo_sync_zero_size,
           g_rc.bo_sync_full_range, g_rc.bo_create, g_rc.bo_destroy, g_rc.mmap_calls);
    CHECK("hybrid_no_extra_ioctls", g_rc.total == total_expected);
    CHECK("hybrid_graph_create_once_per_segment",
          g_rc.graph_create_v2 == 3UL && g_rc.graph_live == base_graphs + 3UL);
    CHECK("hybrid_submit_wait_per_segment",
          g_rc.submit == 9UL && g_rc.wait == 9UL && g_rc.submit_batch == 0UL);
    CHECK("hybrid_bo_sync_range_cap",
          g_rc.bo_sync > 0UL && g_rc.bo_sync <= 18UL &&
          g_rc.bo_sync_zero_size == 0UL);
    CHECK("hybrid_ioctl_total_target_le39",
          g_rc.total <= 39UL &&
          g_rc.bo_create == 0UL && g_rc.bo_destroy == 0UL && g_rc.mmap_calls == 0UL);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    CHECK("hybrid_graph_destroy_matches", g_rc.graph_destroy == g_rc.graph_create_v2 &&
          g_rc.graph_live == base_graphs);
    env_close(&e);
    CHECK("hybrid_close_no_leaks", g_rc.bo_live == 0UL && g_rc.graph_live == 0UL &&
          g_rc.mmap_live == 0UL && g_live_blocks == 0UL && g_live_bytes == 0ULL);
}

/* Scenario 3: pure 3-item kernel batch via session (cold + warm). */
static void scenario_batch3(const char *pkg_path)
{
    env_t e;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv[3], ov[3];
    litenpu_batch_item_t items[3];
    uint8_t *in_buf[3], *out_buf[3];
    uint32_t b;
    unsigned long total_expected;
    int rc;

    CHECK("batch_env_setup", env_setup(&e, pkg_path, true) == LITENPU_OK);
    memset(items, 0, sizeof(items));
    memset(iv, 0, sizeof(iv));
    memset(ov, 0, sizeof(ov));
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        CHECK("batch_buf_alloc", in_buf[b] != NULL && out_buf[b] != NULL);
        make_view(&e.in_info, in_buf[b], &iv[b]);
        make_view(&e.out_info, out_buf[b], &ov[b]);
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    litenpu_session_cfg_init_default(&scfg);
    scfg.override_runner_cfg = true;
    scfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    scfg.enable_hw_baking = true;
    scfg.timeout_ms = 1000u;
    scfg.thread_safe = false;
    rc = litenpu_session_create(e.model, &scfg, &sess);
    CHECK("batch_sess_create", rc == LITENPU_OK && sess != NULL);
    CHECK("batch_workspace_preallocated", g_rc.bo_live == e.model_bos + 3UL);
    rt_reset_ops();
    heap_reset_ops();
    rc = litenpu_session_run_batch(sess, items, 3u,
                                   (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT, NULL);
    total_expected = g_rc.graph_create_v2 + g_rc.submit + g_rc.submit_batch +
                     g_rc.wait + g_rc.bo_sync;
    printf("METRIC batch3_cold runs=1 graph_create=%lu submit_graph=%lu submit_batch=%lu "
           "batch_items=%lu batch_max=%lu batch_flags=%lu wait=%lu bo_sync=%lu "
           "batch_ioctl_core=%lu total_ioctl=%lu sync_zero=%lu sync_span_eq_bo=%lu "
           "bo_create=%lu bo_map=%lu bo_destroy=%lu query_device=%lu mmap=%lu "
           "backend_heap_alloc=%lu bo_live=%lu\n",
           g_rc.graph_create_v2, g_rc.submit, g_rc.submit_batch,
           g_rc.batch_items_last, g_rc.batch_max_items, g_rc.batch_flags_last,
           g_rc.wait, g_rc.bo_sync, total_expected, g_rc.total,
           g_rc.bo_sync_zero_size, g_rc.bo_sync_full_range,
           g_rc.bo_create, g_rc.bo_map, g_rc.bo_destroy, g_rc.query_device,
           g_rc.mmap_calls, g_alloc_ops, g_rc.bo_live);
    CHECK("batch_cold_run_ok", rc == LITENPU_OK);
    CHECK("batch_cold_no_extra_core_ioctls", total_expected == 9UL &&
          g_rc.total == total_expected + g_rc.bo_create + g_rc.bo_map +
          g_rc.bo_destroy + g_rc.query_device + g_rc.query_stats);
    CHECK("batch_cold_workspace_slice_grow_once",
          g_rc.bo_create == 3UL && g_rc.bo_map == 3UL &&
          g_rc.bo_destroy == 3UL && g_rc.mmap_calls == 3UL);
    CHECK("batch_single_submit_batch_3items",
          g_rc.submit_batch == 1UL && g_rc.batch_items_last == 3UL &&
          g_rc.batch_max_items == 3UL && g_rc.submit == 0UL &&
          g_rc.batch_flags_last == NPU_BATCH_GROUP_FENCE);
    CHECK("batch_single_group_wait", g_rc.wait == 1UL);
    CHECK("batch_graph_create_once", g_rc.graph_create_v2 == 1UL);
    CHECK("batch_bo_sync_range_cap",
          g_rc.bo_sync > 0UL && g_rc.bo_sync <= 6UL &&
          g_rc.bo_sync_zero_size == 0UL);
    CHECK("batch_cold_core_ioctl_target_le9", total_expected <= 9UL);

    /* Warm repeated batch: zero backend heap alloc/free, no graph create. */
    rt_reset_ops();
    heap_reset_ops();
    rc = litenpu_session_run_batch(sess, items, 3u,
                                   (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT, NULL);
    printf("METRIC batch3_warm runs=1 graph_create=%lu submit_graph=%lu submit_batch=%lu "
           "batch_items=%lu batch_max=%lu batch_flags=%lu wait=%lu bo_sync=%lu "
           "total_ioctl=%lu sync_zero=%lu bo_create=%lu bo_destroy=%lu mmap=%lu "
           "backend_heap_alloc=%lu backend_heap_free=%lu\n",
           g_rc.graph_create_v2, g_rc.submit, g_rc.submit_batch,
           g_rc.batch_items_last, g_rc.batch_max_items, g_rc.batch_flags_last,
           g_rc.wait, g_rc.bo_sync, g_rc.total, g_rc.bo_sync_zero_size,
           g_rc.bo_create, g_rc.bo_destroy, g_rc.mmap_calls,
           g_alloc_ops, g_free_ops);
    CHECK("batch_warm_run_ok", rc == LITENPU_OK);
    CHECK("batch_warm_zero_backend_heap_alloc",
          g_alloc_ops == 0UL && g_free_ops == 0UL);
    CHECK("batch_warm_one_submit_batch_one_wait",
          g_rc.graph_create_v2 == 0UL && g_rc.submit_batch == 1UL &&
          g_rc.batch_items_last == 3UL && g_rc.wait == 1UL &&
          g_rc.submit == 0UL);
    CHECK("batch_warm_no_bo_churn",
          g_rc.bo_create == 0UL && g_rc.bo_destroy == 0UL &&
          g_rc.mmap_calls == 0UL && g_rc.query_device == 0UL);
    CHECK("batch_warm_ioctl_total_target_le9",
          g_rc.total == 1UL + 1UL + g_rc.bo_sync && g_rc.total <= 9UL);

    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    litenpu_session_destroy(sess);
    CHECK("batch_graph_destroy_matches", g_rc.graph_destroy == 1UL &&
          g_rc.graph_live == 0UL);
    env_close(&e);
    CHECK("batch_close_no_leaks", g_rc.bo_live == 0UL && g_rc.graph_live == 0UL &&
          g_rc.mmap_live == 0UL && g_live_blocks == 0UL && g_live_bytes == 0ULL);
}

/* Scenario 4: model BO shared across 4 contexts; workspace <=3/context, 0 leaked. */
static void scenario_bo_residency(const char *pkg_path)
{
    env_t e;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx[4] = { NULL, NULL, NULL, NULL };
    uint32_t i;
    unsigned long model_bos;
    unsigned long workspace_bos = 0UL;
    int rc;

    CHECK("res_env_setup", env_setup(&e, pkg_path, false) == LITENPU_OK);
    model_bos = g_rc.bo_live;
    printf("METRIC bo_residency model_bos=%lu\n", model_bos);
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = (int)LITENPU_FALLBACK_AUTO_CPU;
    ccfg.timeout_ms = 1000u;
    for (i = 0u; i < 4u; ++i) {
        unsigned long before = g_rc.bo_live;
        rc = litenpu_model_create_context(e.model, &ccfg, &ctx[i]);
        CHECK("res_ctx_create_ok", rc == LITENPU_OK && ctx[i] != NULL);
        if (i == 0u) {
            workspace_bos = g_rc.bo_live - before;
        }
        printf("METRIC bo_residency ctx=%u total_active=%lu delta=%lu\n",
               i + 1u, g_rc.bo_live, g_rc.bo_live - before);
        CHECK("res_model_bo_shared_delta0",
              g_rc.bo_live == model_bos + (i + 1u) * workspace_bos);
        CHECK("res_workspace_bo_le3",
              workspace_bos > 0UL && workspace_bos <= 3UL);
    }
    for (i = 0u; i < 4u; ++i) {
        litenpu_context_destroy(ctx[i]);
        ctx[i] = NULL;
    }
    CHECK("res_ctx_destroy_keeps_only_model_bos", g_rc.bo_live == model_bos);
    litenpu_model_destroy(e.model);
    e.model = NULL;
    CHECK("res_model_destroy_zero_bos", g_rc.bo_live == 0UL && g_rc.mmap_live == 0UL);
    litenpu_close(e.dev);
    e.dev = NULL;
    env_destroy_io(&e);
    CHECK("res_close_no_leaks", g_rc.bo_live == 0UL && g_rc.graph_live == 0UL &&
          g_rc.mmap_live == 0UL && g_live_blocks == 0UL && g_live_bytes == 0ULL);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s pure.pkg.bin hybrid.pkg.bin\n", argv[0]);
        return 2;
    }
    scenario_pure_sync(argv[1]);
    scenario_hybrid_sync(argv[2]);
    scenario_batch3(argv[1]);
    scenario_bo_residency(argv[1]);
    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
"""


# ---------------------------------------------------------------------------
# Kernel harness: real npu_mem.c + npu_queue.c on kernel API shim
# ---------------------------------------------------------------------------
_KERNEL_HARNESS_C = r"""
#define KSHIM_ALLOC_COUNTERS 1
#include "npu_mem.c"
#include "npu_queue.c"
#include "litenpu_internal.h"

unsigned long jiffies;

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

static int g_files_released;
static void file_release(struct kref *r) { (void)r; g_files_released++; }
void npu_file_put(struct npu_file *nf) { if (nf) kref_put(&nf->refcount, file_release); }

/* Graph stubs. */
static struct npu_graph g_graph;
static int g_graph_puts;
void npu_graph_put(struct npu_graph *g) { if (g) g_graph_puts++; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *e)
{
	(void)nf;
	if (h == 0u) { *e = -EINVAL; return NULL; }
	*e = 0;
	return &g_graph;
}

static void reset_graph(u32 used_mask, u64 in_min, u64 in_delta, u64 out_min)
{
	memset(&g_graph, 0, sizeof(g_graph));
	g_graph.used_space_mask = used_mask;
	g_graph.min_space_bytes[NPU_SPACE_INPUT]  = in_min;
	g_graph.max_reloc_delta[NPU_SPACE_INPUT]  = in_delta;
	g_graph.min_space_bytes[NPU_SPACE_OUTPUT] = out_min;
	g_graph.max_reloc_delta[NPU_SPACE_OUTPUT] = 0ULL;
}

/* Transport: real BO bookkeeping + sync/alloc logs. */
struct sync_rec { u64 dev; u64 off; u64 len; u32 dir; };
static struct sync_rec g_sync[64];
static int g_nsync;
static int g_prep_calls;
static int g_finish_calls;
static int g_prep_fail_at;
static int g_finish_fail_at;
static int g_bo_alloc_calls;
static int g_bo_free_calls;
static u64 g_last_freed_addr;
static u8 g_bo_mem[64][4096];

static void reset_sync(void)
{
	g_nsync = 0;
	g_prep_calls = 0;
	g_finish_calls = 0;
	g_prep_fail_at = 0;
	g_finish_fail_at = 0;
}
static void record_sync(struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	if (g_nsync < 64) {
		g_sync[g_nsync].dev = bo ? bo->dev_addr : 0ULL;
		g_sync[g_nsync].off = off;
		g_sync[g_nsync].len = len;
		g_sync[g_nsync].dir = dir;
		g_nsync++;
	}
}
static int mock_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	if (bo == NULL || g_bo_alloc_calls >= 64)
		return -ENOMEM;
	bo->dev_addr   = 0x10000ULL + (u64)g_bo_alloc_calls * 0x1000ULL;
	bo->phys_addr  = bo->dev_addr;
	bo->kvaddr     = g_bo_mem[g_bo_alloc_calls];
	bo->dma_handle = (dma_addr_t)bo->dev_addr;
	bo->is_dma_alloc = true;
	g_bo_alloc_calls++;
	return 0;
}
static void mock_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	if (bo != NULL) {
		g_last_freed_addr = bo->dev_addr;
		g_bo_free_calls++;
	}
}
static int mock_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	record_sync(bo, off, len, dir);
	g_prep_calls++;
	if (g_prep_fail_at > 0 && g_prep_calls == g_prep_fail_at)
		return -EIO;
	return 0;
}
static int mock_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	record_sync(bo, off, len, dir);
	g_finish_calls++;
	if (g_finish_fail_at > 0 && g_finish_calls == g_finish_fail_at)
		return -EIO;
	return 0;
}
static int sync_is(int idx, u64 dev, u64 off, u64 len, u32 dir)
{
	if (idx < 0 || idx >= g_nsync)
		return 0;
	return g_sync[idx].dev == dev && g_sync[idx].off == off &&
	       g_sync[idx].len == len && g_sync[idx].dir == dir;
}

/* Submit/poll/wait stubs. */
static int g_submit_budget = 100000;
static int g_submit_calls;
static u64 g_next_job = 1;
static int g_poll_done = 1;
static int g_poll_rc = LITENPU_POLL_DONE;
static int g_poll_calls;
static int g_wait_calls;

int litenpu_submit_graph(litenpu_device_t *d, const litenpu_cmd_graph_t *g,
			 const litenpu_binding_table_t *bt,
			 const litenpu_submit_opts_t *o, litenpu_fence_t *out)
{
	(void)d; (void)g; (void)bt; (void)o;
	if (g_submit_budget-- <= 0)
		return LITENPU_ERR_BUSY;
	memset(out, 0, sizeof(*out));
	out->core_id = 0u;
	out->job_id = g_next_job++;
	out->target_seq = (u32)out->job_id;
	g_submit_calls++;
	return LITENPU_OK;
}
int litenpu_poll(litenpu_device_t *d, litenpu_fence_t f)
{
	(void)d; (void)f;
	g_poll_calls++;
	if (!g_poll_done)
		return LITENPU_POLL_PENDING;
	return g_poll_rc;
}
int litenpu_wait(litenpu_device_t *d, litenpu_fence_t f, uint32_t t)
{
	(void)d; (void)f; (void)t;
	g_wait_calls++;
	return LITENPU_OK;
}

/* Remaining kernel/scheduler stubs. */
void npu_init_backend_ops(struct npu_dev *nd) { (void)nd; }
void npu_init_platform_hooks(litenpu_platform_hooks_t *h) { (void)h; }
void litenpu_device_cfg_init_default(litenpu_device_cfg_t *c) { memset(c, 0, sizeof(*c)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *o, void *b, bool t,
			      const litenpu_device_cfg_t *c, litenpu_device_t **d)
{ (void)o; (void)b; (void)t; (void)c; (void)d; return LITENPU_ERR_BACKEND; }
void litenpu_close(litenpu_device_t *d) { (void)d; }
int litenpu_get_device_info(litenpu_device_t *d, litenpu_device_info_t *i)
{ (void)d; (void)i; return LITENPU_ERR_BACKEND; }
int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *o)
{ (void)d; (void)o; return LITENPU_ERR_BACKEND; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s)
{ (void)d; (void)s; return LITENPU_ERR_BACKEND; }
int litenpu_sched_reset_core_locked(litenpu_device_t *d, uint32_t c, bool w,
				    int32_t e, uint32_t f, bool h)
{ (void)d; (void)c; (void)w; (void)e; (void)f; (void)h; return 0; }

/* P7.S2 narrow scheduler lifecycle API stubs (harness has no scheduler job slots/backend ops). */
uint32_t litenpu_get_num_cores(const litenpu_device_t *d) { return d ? d->num_cores : 0u; }
int litenpu_get_core_caps(const litenpu_device_t *d, uint32_t c, litenpu_core_caps_t *o)
{
	if (!d || !o || c >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	*o = d->cores[c].caps;
	return LITENPU_OK;
}
uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *d)
{
	return d ? d->default_timeout_ms : 0u;
}
int litenpu_sched_watchdog_poll(litenpu_device_t *d, uint32_t cid, bool *reset_out)
{
	litenpu_core_state_t *core;
	u64 now_us;
	u64 stall_thresh_us;
	u32 cur_rptr;
	u32 cur_perf;

	if (!d || !reset_out)
		return LITENPU_ERR_NULL_PTR;
	*reset_out = false;
	if (cid >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	if (!d->ops || !d->ops->reg_read32 || !d->ops->now_us)
		return LITENPU_ERR_BACKEND;
	litenpu_dev_lock(d);
	core = &d->cores[cid];
	if (core->active_jobs == 0u) {
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	cur_rptr = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_CMDQ_RPTR);
	cur_perf = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_PERF_CYCLES);
	now_us = d->ops->now_us(d->bctx);
	if (cur_rptr != core->wd_last_rptr || cur_perf != core->wd_last_perf_cyc) {
		core->wd_last_rptr = cur_rptr;
		core->wd_last_perf_cyc = cur_perf;
		core->wd_last_progress_us = now_us;
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	stall_thresh_us = (d->watchdog_stall_ms > 0u) ?
		((u64)d->watchdog_stall_ms * 1000ULL) :
		((u64)d->default_timeout_ms * 1000ULL);
	if (stall_thresh_us == 0ULL)
		stall_thresh_us = 5000000ULL;
	if (now_us > core->wd_last_progress_us &&
	    (now_us - core->wd_last_progress_us) >= stall_thresh_us) {
		core->stats.dma_timeout_count += 1u;
		core->stats.last_err_idx = cur_rptr;
		core->stats.last_cmdq_status = d->ops->reg_read32(
			d->bctx, cid, LITENPU_REG_CMDQ_STATUS);
		(void)litenpu_sched_reset_core_locked(
			d, cid, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true);
		*reset_out = true;
	}
	litenpu_dev_unlock(d);
	return LITENPU_OK;
}
int litenpu_sched_release_begin(litenpu_device_t *d)
{
	if (!d)
		return LITENPU_ERR_NULL_PTR;
	litenpu_dev_lock(d);
	return LITENPU_OK;
}
void litenpu_sched_release_fence_locked(litenpu_device_t *d, const litenpu_fence_t *f,
					uint32_t *dirty_mask)
{
	(void)d; (void)f; (void)dirty_mask;
	/* No scheduler job slots exist in this harness: unknown pending fences are ignored. */
}
void litenpu_sched_release_finish(litenpu_device_t *d, uint32_t dirty_mask)
{
	u32 c;

	if (!d)
		return;
	for (c = 0u; c < d->num_cores; ++c) {
		if (dirty_mask & (1u << c))
			(void)litenpu_sched_reset_core_locked(
				d, c, false, LITENPU_ERR_CORE_RESET, 0u, false);
	}
	litenpu_dev_unlock(d);
}
static u32 reg_read(struct npu_dev *nd, u32 c, u32 o)
{ (void)nd; (void)c; (void)o; return 0u; }
static void reg_write(struct npu_dev *nd, u32 c, u32 o, u32 v)
{ (void)nd; (void)c; (void)o; (void)v; }

static const struct npu_transport_ops g_tr = {
	.name            = "mf23-k",
	.reg_read32      = reg_read,
	.reg_write32     = reg_write,
	.bo_alloc        = mock_bo_alloc,
	.bo_free         = mock_bo_free,
	.prep_for_device = mock_prep,
	.finish_for_cpu  = mock_finish,
};

static struct npu_file *mk_env(struct npu_dev **nd_out)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	struct npu_file *nf = calloc(1, sizeof(*nf));
	litenpu_device_t *ldev = calloc(1, sizeof(*ldev));

	nd->transport = &g_tr;
	nd->num_cores = 1u;
	nd->ldev = ldev;
	ldev->default_timeout_ms = 100u;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	*nd_out = nd;
	return nf;
}

static long bo_create(struct npu_file *nf, u64 size, u32 *handle_out)
{
	struct npu_ioc_bo_create ioc;
	long rc;
	memset(&ioc, 0, sizeof(ioc));
	ioc.size = size;
	ioc.align = 64ULL;
	ioc.flags = NPU_BO_FLAG_HOST_RW;
	rc = npu_ioctl_bo_create(nf, (unsigned long)&ioc);
	if (rc == 0 && handle_out != NULL)
		*handle_out = ioc.handle;
	return rc;
}
static long bo_destroy(struct npu_file *nf, u32 handle)
{
	struct npu_ioc_bo_destroy ioc;
	memset(&ioc, 0, sizeof(ioc));
	ioc.handle = handle;
	return npu_ioctl_bo_destroy(nf, (unsigned long)&ioc);
}
static long bo_sync(struct npu_file *nf, u32 handle, u64 off, u64 size, u32 dir)
{
	struct npu_ioc_bo_sync ioc;
	memset(&ioc, 0, sizeof(ioc));
	ioc.handle = handle;
	ioc.offset = off;
	ioc.size = size;
	ioc.dir = dir;
	return npu_ioctl_bo_sync(nf, (unsigned long)&ioc);
}
static void fill_binding(struct npu_space_binding *b, u32 space, u32 handle,
			 u64 off, u32 flags)
{
	memset(b, 0, sizeof(*b));
	b->space_id = space;
	b->bo_handle = handle;
	b->offset = off;
	b->flags = flags;
}
static void alloc_balance(const char *name)
{
	if (kshim_alloc_calls != kshim_free_calls) {
		printf("FAIL alloc_balance_%s calls=%lu frees=%lu\n", name,
		       kshim_alloc_calls, kshim_free_calls);
		g_fail++;
	} else {
		printf("PASS alloc_balance_%s\n", name);
	}
}
static int idr_count(struct npu_dev *nd, struct idr *idr)
{
	int i, n = 0;
	(void)nd;
	for (i = 0; i < 64; i++)
		if (idr->slots[i])
			n++;
	return n;
}
static int ks_off_valid(u64 off, u64 phys, u64 dev, void *kv)
{
	(void)phys; (void)dev;
	return off == 0ULL && kv != NULL;
}

int main(void)
{
	struct npu_dev *nd;
	struct npu_file *nf = mk_env(&nd);
	struct npu_bo *bo0, *bo1;
	u32 h0 = 0u, h1 = 0u;
	long rc;

	/* ---- 1. BO create/destroy/quota + exact range BO_SYNC ---- */
	rc = bo_create(nf, 4096ULL, &h0);
	CHECK("bo0_create_ok", rc == 0 && h0 != 0u &&
	      nf->mem_bytes == 4096ULL && g_bo_alloc_calls == 1);
	rc = bo_create(nf, 1024ULL, &h1);
	CHECK("bo1_create_ok", rc == 0 && h1 != 0u &&
	      nf->mem_bytes == 8192ULL && g_bo_alloc_calls == 2);
	bo0 = idr_find(&nd->bo_idr, h0);
	bo1 = idr_find(&nd->bo_idr, h1);
	CHECK("bo_lookup_ok", bo0 != NULL && bo1 != NULL &&
	      bo0->size == 4096ULL && bo1->size == 1024ULL);

	reset_sync();
	rc = bo_sync(nf, h0, 64ULL, 256ULL, NPU_BO_SYNC_TO_DEVICE);
	CHECK("kernel_sync_to_dev_exact",
	      rc == 0 && g_prep_calls == 1 && g_finish_calls == 0 &&
	      sync_is(0, bo0->dev_addr, 64ULL, 256ULL, LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = bo_sync(nf, h0, 128ULL, 64ULL, NPU_BO_SYNC_FROM_DEVICE);
	CHECK("kernel_sync_from_dev_exact",
	      rc == 0 && g_prep_calls == 0 && g_finish_calls == 1 &&
	      sync_is(0, bo0->dev_addr, 128ULL, 64ULL, LITENPU_SYNC_FROM_DEV));
	reset_sync();
	rc = bo_sync(nf, h0, 32ULL, 96ULL,
		     NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE);
	CHECK("kernel_sync_both_dirs_exact",
	      rc == 0 && g_prep_calls == 1 && g_finish_calls == 1 &&
	      sync_is(0, bo0->dev_addr, 32ULL, 96ULL, LITENPU_SYNC_TO_DEV) &&
	      sync_is(1, bo0->dev_addr, 32ULL, 96ULL, LITENPU_SYNC_FROM_DEV));
	reset_sync();
	rc = bo_sync(nf, h0, 64ULL, 0ULL, NPU_BO_SYNC_TO_DEVICE);
	CHECK("kernel_sync_zero_size_uapi_full_remaining",
	      rc == 0 && g_prep_calls == 1 &&
	      sync_is(0, bo0->dev_addr, 64ULL, 4096ULL - 64ULL,
		      LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = bo_sync(nf, h0, 0ULL, 64ULL, 0u);
	CHECK("kernel_sync_bad_dir_rejected", rc == -EINVAL && g_nsync == 0);
	rc = bo_sync(nf, h0, 4097ULL, 1ULL, NPU_BO_SYNC_TO_DEVICE);
	CHECK("kernel_sync_oob_offset_rejected", rc == -EINVAL && g_nsync == 0);
	rc = bo_sync(nf, h0, 4000ULL, 97ULL, NPU_BO_SYNC_TO_DEVICE);
	CHECK("kernel_sync_oob_len_rejected", rc == -EINVAL && g_nsync == 0);
	rc = bo_sync(nf, 999u, 0ULL, 64ULL, NPU_BO_SYNC_TO_DEVICE);
	CHECK("kernel_sync_unknown_bo_enoent", rc == -ENOENT && g_nsync == 0);
	reset_sync();
	g_prep_fail_at = 1;
	rc = bo_sync(nf, h0, 0ULL, 64ULL,
		     NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE);
	CHECK("kernel_sync_prep_error_stops_finish",
	      rc == -EIO && g_prep_calls == 1 && g_finish_calls == 0);
	reset_sync();
	g_finish_fail_at = 1;
	rc = bo_sync(nf, h0, 0ULL, 64ULL, NPU_BO_SYNC_FROM_DEVICE);
	CHECK("kernel_sync_finish_error_propagated",
	      rc == -EIO && g_finish_calls == 1);
	reset_sync();

	/* ---- 2. Group-only 3-item batch: real BO pins, coalesced range syncs ---- */
	{
		u32 hi = 0u, ho = 0u;
		struct npu_bo *bo_in, *bo_out;
		struct npu_space_binding b_in[3], b_out[3];
		struct npu_ioc_submit subs[3];
		struct npu_ioc_submit_batch bioc;
		struct npu_ioc_wait wioc;
		struct npu_fence_entry *fe;
		int ref_in0, ref_out0;
		int nf_ref_before;
		u64 dev_in, dev_out;
		u32 i;

		nf_ref_before = nf->refcount.refcount;
		rc = bo_create(nf, 4096ULL, &hi);
		CHECK("batch_in_bo_ok", rc == 0 && hi != 0u);
		rc = bo_create(nf, 4096ULL, &ho);
		CHECK("batch_out_bo_ok", rc == 0 && ho != 0u);
		bo_in  = idr_find(&nd->bo_idr, hi);
		bo_out = idr_find(&nd->bo_idr, ho);
		CHECK("batch_bo_ptrs", bo_in != NULL && bo_out != NULL);
		ref_in0  = bo_in->refcount.refcount;
		ref_out0 = bo_out->refcount.refcount;
		dev_in   = bo_in->dev_addr;
		dev_out  = bo_out->dev_addr;

		reset_graph((1u << NPU_SPACE_INPUT) | (1u << NPU_SPACE_OUTPUT),
			    0x80ULL, 0x20ULL, 0x40ULL);
		for (i = 0u; i < 3u; i++) {
			fill_binding(&b_in[i], NPU_SPACE_INPUT, hi, 0ULL, NPU_BIND_READ);
			fill_binding(&b_out[i], NPU_SPACE_OUTPUT, ho, 0x40ULL,
				     NPU_BIND_WRITE);
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 2u;
			subs[i].bindings_ptr = (uintptr_t)&b_in[i];
			/* Per-item contiguous bindings: input+output copied into one temp array. */
			{
				static struct npu_space_binding item_binds[3][2];
				item_binds[i][0] = b_in[i];
				item_binds[i][1] = b_out[i];
				subs[i].bindings_ptr = (uintptr_t)&item_binds[i][0];
			}
			subs[i].priority = NPU_PRIO_NORMAL;
			subs[i].repeat = 1u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 3u;
		bioc.flags = NPU_BATCH_GROUP_FENCE;
		bioc.fences_out_ptr = 0ULL;

		reset_sync();
		kshim_alloc_reset();
		g_submit_calls = 0;
		g_next_job = 1;
		g_poll_done = 1;
		g_poll_rc = LITENPU_POLL_DONE;
		jiffies = 0u;
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		CHECK("kernel_batch3_group_ok",
		      rc == 0 && bioc.group_fence != 0u && g_submit_calls == 3);
		CHECK("kernel_batch3_group_one_alloc_zero_per_item",
		      kshim_alloc_calls == 1u && kshim_alloc_attempts == 1u &&
		      kshim_free_calls == 0u);
		fe = idr_find(&nd->fence_idr, bioc.group_fence);
		CHECK("kernel_batch3_group_inline_storage",
		      fe != NULL && fe->bo_refs == fe->inline_bo_refs &&
		      fe->num_bo_refs == 6u && fe->hw_fences == fe->inline_hw_fences &&
		      fe->num_hw_fences == 3u);
		CHECK("kernel_batch3_real_bo_pins",
		      bo_in->refcount.refcount == ref_in0 + 3 &&
		      bo_out->refcount.refcount == ref_out0 + 3);
		CHECK("kernel_batch3_range_sync_coalesced",
		      g_prep_calls == 1 && g_nsync == 1 &&
		      sync_is(0, dev_in, 0ULL, 0xA0ULL,
			      LITENPU_SYNC_TO_DEV));
		{
			/* Tested inline binding temp lifetime: static item_binds valid. */
		}

		/* Destroy BO handles while group fence live: BO stays pinned until wait. */
		rc = bo_destroy(nf, hi);
		CHECK("kernel_batch3_destroy_in_bo_ok", rc == 0);
		rc = bo_destroy(nf, ho);
		CHECK("kernel_batch3_destroy_out_bo_ok", rc == 0);
		CHECK("kernel_batch3_bo_free_deferred",
		      g_bo_free_calls == 0 && idr_find(&nd->bo_idr, hi) == NULL &&
		      idr_find(&nd->bo_idr, ho) == NULL);

		reset_sync();
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = bioc.group_fence;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(nf, (unsigned long)&wioc);
		CHECK("kernel_batch3_group_wait_once_ok",
		      rc == 0 && wioc.status == 0 && g_poll_calls >= 1);
		CHECK("kernel_batch3_group_finish_coalesced",
		      g_finish_calls == 1 && g_prep_calls == 0 && g_nsync == 1 &&
		      sync_is(0, dev_out, 0x40ULL, 0x40ULL,
			      LITENPU_SYNC_FROM_DEV));
		CHECK("kernel_batch3_bo_released_after_wait",
		      g_bo_free_calls == 2 && g_last_freed_addr == dev_out);
		CHECK("kernel_batch3_fence_cleanup",
		      idr_count(nd, &nd->fence_idr) == 0 &&
		      nf->refcount.refcount == nf_ref_before);
		/*
		 * One allocation (group fence) during submit; wait frees the fence
		 * plus the two pre-existing BO objects released by their final refs.
		 */
		CHECK("kernel_batch3_freed_one_fence_alloc",
		      kshim_alloc_calls == 1u && kshim_free_calls == 3u);
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = bioc.group_fence;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(nf, (unsigned long)&wioc);
		CHECK("kernel_batch3_second_wait_enoent", rc == -ENOENT);
	}

	/* ---- 3. Submit error path + single submit/wait + release cleanup ---- */
	{
		u32 hs = 0u;
		struct npu_bo *bo_s;
		struct npu_space_binding bind;
		struct npu_ioc_submit sioc;
		struct npu_ioc_wait wioc;

		rc = bo_create(nf, 64ULL, &hs);
		CHECK("small_bo_create_ok", rc == 0 && hs != 0u);
		bo_s = idr_find(&nd->bo_idr, hs);
		reset_graph(1u << NPU_SPACE_INPUT, 128ULL, 0ULL, 0ULL);
		fill_binding(&bind, NPU_SPACE_INPUT, hs, 0ULL, NPU_BIND_READ);
		memset(&sioc, 0, sizeof(sioc));
		sioc.graph_handle = 1u;
		sioc.num_bindings = 1u;
		sioc.bindings_ptr = (uintptr_t)&bind;
		sioc.priority = NPU_PRIO_NORMAL;
		sioc.repeat = 1u;
		reset_sync();
		kshim_alloc_reset();
		g_submit_calls = 0;
		rc = npu_ioctl_submit(nf, (unsigned long)&sioc);
		CHECK("single_submit_small_bo_eacces",
		      rc == -EACCES && g_submit_calls == 0 &&
		      bo_s->refcount.refcount == 1 &&
		      kshim_alloc_calls == 1u && kshim_free_calls == 1u);
		CHECK("single_submit_error_no_leak",
		      idr_count(nd, &nd->fence_idr) == 0);
		alloc_balance("single_submit_err");

		/* Valid single submit pins BO, exact range sync; wait releases pin. */
		reset_graph(1u << NPU_SPACE_INPUT, 64ULL, 0ULL, 0ULL);
		reset_sync();
		kshim_alloc_reset();
		g_submit_calls = 0;
		rc = npu_ioctl_submit(nf, (unsigned long)&sioc);
		CHECK("single_submit_valid_ok",
		      rc == 0 && sioc.fence_id != 0u && g_submit_calls == 1 &&
		      kshim_alloc_calls == 1u &&
		      bo_s->refcount.refcount == 2);
		CHECK("single_submit_exact_prep",
		      g_prep_calls == 1 && g_nsync == 1 &&
		      sync_is(0, bo_s->dev_addr, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV));
		reset_sync();
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sioc.fence_id;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(nf, (unsigned long)&wioc);
		CHECK("single_wait_ok_pin_released",
		      rc == 0 && wioc.status == 0 && g_finish_calls == 0 &&
		      bo_s->refcount.refcount == 1 &&
		      kshim_alloc_calls == 1u && kshim_free_calls == 1u);

		/* Submit then release file without wait: fence/BO pin cleanup balanced. */
		reset_sync();
		kshim_alloc_reset();
		rc = npu_ioctl_submit(nf, (unsigned long)&sioc);
		CHECK("release_cleanup_submit_ok", rc == 0 && sioc.fence_id != 0u);
		npu_queue_release_file(nf);
		CHECK("release_cleanup_pin_balanced",
		      bo_s->refcount.refcount == 1 &&
		      idr_count(nd, &nd->fence_idr) == 0 &&
		      kshim_alloc_calls == 1u && kshim_free_calls == 1u);
		alloc_balance("release_cleanup");

		rc = bo_destroy(nf, hs);
		CHECK("small_bo_destroy_ok", rc == 0 && g_bo_free_calls == 3);
	}

	/* ---- 4. Reserved-pool scrub error propagates and rolls back ---- */
	{
		struct npu_dev *pnd = calloc(1, sizeof(*pnd));
		static u8 pool_mem[4096];
		u64 off = 0ULL, phys = 0ULL, dev = 0ULL;
		void *kv = NULL;
		int prc;
		pnd->transport = &g_tr;
		npu_mem_backend_init_kind(pnd, NPU_MEM_KIND_CARVEOUT, false, false, NULL);
		pnd->pool_size = (u64)sizeof(pool_mem);
		pnd->pool_vaddr = pool_mem;
		pnd->pool_phys_base = 0x20000000ULL;
		prc = npu_pool_init(pnd);
		CHECK("pool_init_ok", prc == 0 && pnd->mem_free_bytes == 0x1000ULL);
		reset_sync();
		g_prep_fail_at = 1;
		prc = npu_pool_alloc_region(pnd, 1024ULL, 64ULL, &off, &phys, &dev, &kv);
		CHECK("pool_scrub_error_propagated",
		      prc == -EIO && pnd->mem_free_bytes == 0x1000ULL);
		CHECK("pool_scrub_error_rollback_block",
		      !list_empty(&pnd->pool_blocks) &&
		      list_first_entry_or_null(&pnd->pool_blocks, struct npu_mem_block, list)
			      ->size == 0x1000ULL &&
		      list_first_entry_or_null(&pnd->pool_blocks, struct npu_mem_block, list)
			      ->used == false);
		reset_sync();
		prc = npu_pool_alloc_region(pnd, 1024ULL, 64ULL, &off, &phys, &dev, &kv);
		CHECK("pool_alloc_after_scrub_error_ok",
		      prc == 0 && ks_off_valid(off, phys, dev, kv));
		npu_pool_free_region(pnd, off);
		CHECK("pool_free_restores_bytes", pnd->mem_free_bytes == 0x1000ULL);
		npu_pool_destroy(pnd);
		free(pnd);
	}

	rc = bo_destroy(nf, h0);
	CHECK("bo0_destroy_ok", rc == 0);
	rc = bo_destroy(nf, h1);
	CHECK("bo1_destroy_ok", rc == 0);
	CHECK("kernel_final_bo_idr_empty", idr_count(nd, &nd->bo_idr) == 0);
	CHECK("kernel_final_fence_idr_empty", idr_count(nd, &nd->fence_idr) == 0);
	CHECK("kernel_final_nf_ref", nf->refcount.refcount == 1 &&
	      g_files_released == 0);
	CHECK("kernel_final_bo_frees", g_bo_free_calls == 5);

	free(nd->ldev); free(nd); free(nf);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
"""


def _parse_metrics(stdout: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for line in stdout.splitlines():
        if not line.startswith("METRIC "):
            continue
        parts = line.split()
        rec: dict[str, str] = {"_name": parts[1]}
        for tok in parts[2:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                rec[k] = v
        out.append(rec)
    return out


class TestMf23BackendKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = kgu._cc_argv()
        if not cls.cc:
            raise unittest.SkipTest("host C compiler unavailable")
        cls.work = _WORK_DIR
        cls.work.mkdir(parents=True, exist_ok=True)
        _write_fixtures()
        drv = _REPO_ROOT / "driver"
        cls.inc = [
            f"-I{drv / 'include'}",
            f"-I{drv / 'include' / 'internal'}",
            f"-I{drv / 'common'}",
            f"-I{drv / 'backends'}",
            f"-I{drv / 'kernel' / 'include'}",
        ]
        cls.env = _env()
        cls.san = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
        cls.backend_bin = cls._build_backend()
        cls.runtime_bin = cls._build_runtime()
        cls.kernel_bin = cls._build_kernel()

    @classmethod
    def _compile(cls, argv: list[str]) -> None:
        r = _run(argv, cwd=str(_REPO_ROOT), env=cls.env)
        if r.returncode != 0:
            raise AssertionError(f"compile failed: {' '.join(argv)}\n{r.stdout}\n{r.stderr}")

    @classmethod
    def _build_backend(cls) -> Path:
        src = cls.work / "mf23_backend_harness.c"
        exe = cls.work / "mf23_backend_harness"
        src.write_text(_BACKEND_HARNESS_C, encoding="utf-8")
        cls._compile(
            cls.cc + [
                "-std=gnu99", "-O1", "-g", "-fno-omit-frame-pointer",
                "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-function", "-Wno-unused-parameter",
                *cls.san, *cls.inc,
                str(src), str(_REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
                "-pthread", "-o", str(exe),
            ]
        )
        return exe

    @classmethod
    def _build_kernel(cls) -> Path:
        shim = cls.work / "kshim"
        (shim / "linux").mkdir(parents=True, exist_ok=True)
        (shim / "kshim.h").write_text(kgu.KSHIM_H, encoding="utf-8")
        for name in kgu.SHIM_HEADERS:
            (shim / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n')
        for name in ("errno", "limits"):
            (shim / "linux" / f"{name}.h").write_text(
                f'#include_next <linux/{name}.h>\n#include "../kshim.h"\n')
        kdir = _REPO_ROOT / "driver" / "kernel"
        src = cls.work / "mf23_kernel_harness.c"
        exe = cls.work / "mf23_kernel_harness"
        src.write_text(_KERNEL_HARNESS_C, encoding="utf-8")
        kflags = [
            "-D__KERNEL__", "-DLITENPU_FREESTANDING=1",
            "-DLITENPU_DEFAULT_MAX_DEVICES=1",
            f"-I{shim}", f"-I{kdir}", f"-I{kdir / 'include'}", f"-I{kdir / 'core'}",
            f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
            f"-I{_REPO_ROOT / 'driver' / 'common'}",
        ]
        cls._compile(
            cls.cc + [
                "-std=gnu99", "-O1", "-g", "-fno-omit-frame-pointer",
                "-Wall", "-Wextra", "-Wno-unused-function",
                "-Wno-unused-parameter", "-Wno-format",
                *cls.san, *kflags, str(src), "-o", str(exe),
            ]
        )
        return exe

    @classmethod
    def _build_runtime(cls) -> Path:
        src = cls.work / "mf23_runtime_harness.c"
        exe = cls.work / "mf23_runtime_harness"
        src.write_text(_RUNTIME_HARNESS_C, encoding="utf-8")
        objdir = cls.work / "objs_runtime"
        objdir.mkdir(parents=True, exist_ok=True)
        drv = _REPO_ROOT / "driver"
        common = sorted((drv / "common").glob("*.c"))
        flags = [
            "-O1", "-g", "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Werror",
            *cls.san, "-D_FILE_OFFSET_BITS=64", "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L", *cls.inc,
        ]

        def compile_one(item):
            std, path = item
            obj = objdir / f"{path.parent.name}_{path.stem}.o"
            cmd = cls.cc + [f"-std={std}", *flags, "-c", str(path), "-o", str(obj)]
            r = _run(cmd, cwd=str(_REPO_ROOT), env=cls.env)
            return path, obj, r

        items = [("gnu99", src)] + [("c99", p) for p in common]
        objs: list[Path] = []
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            for path, obj, r in pool.map(compile_one, items):
                if r.returncode != 0:
                    raise AssertionError(f"compile failed {path.name}:\n{r.stdout}\n{r.stderr}")
                objs.append(obj)
        link = cls.cc + [*cls.san, *[str(o) for o in objs], "-pthread", "-lm", "-o", str(exe)]
        r = _run(link, cwd=str(_REPO_ROOT), env=cls.env)
        if r.returncode != 0:
            raise AssertionError(f"runtime link failed:\n{r.stdout}\n{r.stderr}")
        return exe

    def _run_bin(self, exe: Path, args: list[str]) -> str:
        r = _run([str(exe), *args], cwd=str(_REPO_ROOT), env=self.env)
        self.assertEqual(r.returncode, 0, f"{exe.name} failed:\n{r.stdout}\n{r.stderr}")
        lines = r.stdout.splitlines()
        self.assertNotIn(True, [ln.startswith("FAIL ") or ln.startswith("FAIL\t") for ln in lines],
                         f"{exe.name} reported FAIL:\n{r.stdout}")
        self.assertIn("RESULT OK", r.stdout)
        return r.stdout

    def test_01_backend_scratch_lookup_bo_sync_alloc_metrics(self) -> None:
        out = self._run_bin(self.backend_bin, [])
        for name in (
            "backend_ops_present",
            "ctx_open_ok",
            "bo_ioctl_per_bo_counts",
            "graph_create_v2_zero_reloc_ok",
            "graph_create_v2_setbase_strips_token",
            "graph_create_v2_legacy_reloc_rejected",
            "graph_create_v2_nonzero_setbase_rejected",
            "graph_create_v2_bad_reloc_flags_rejected",
            "flag_unknown_rejected",
            "flag_spread_rejected",
            "flag_spread_group_rejected",
            "flag_unknown_precedence",
            "flag_no_scratch_side_effect",
            "batch3_cold_one_alloc",
            "batch3_cold_one_ioctl",
            "batch3_warm_ok",
            "batch64_grow_ok",
            "batch64_warm_zero_alloc_one_ioctl",
            "batch1024_grow_ok",
            "batch1024_warm_zero_alloc_one_ioctl",
            "batch3_after_large_zero_alloc",
            "cold_scratch_enomem",
            "cold_scratch_retry_ok",
            "grow_scratch_enomem",
            "old_scratch_usable_after_fail",
            "grow_scratch_retry_ok",
            "grow_scratch_warm_zero_alloc",
            "batch_bad_handle_error",
            "batch_bad_offset_bounds",
            "batch_ioctl_errno_mapping",
            "batch_reusable_after_error",
            "batch_error_no_leak",
            "sync_to_dev_exact",
            "sync_from_dev_exact",
            "sync_both_dirs_exact",
            "sync_zero_size_skip_no_ioctl",
            "sync_zero_size_at_end_skip",
            "sync_zero_size_bad_dir",
            "sync_bad_dir",
            "sync_off_oob_bounds",
            "sync_len_oob_bounds",
            "sync_unknown_handle",
            "sync_error_no_leak",
            "hash_2048_bo_alloc_ok",
            "hash_submit_6_bindings_ok",
            "hash_lookup_probes_bounded",
            "hash_all_handles_resolve_after_rehash",
            "hash_all_probes_bounded",
            "hash_freed_handle_rejected",
            "hash_reuse_alloc_ok",
            "hash_reuse_size_updated",
            "hash_reuse_old_size_bounds",
            "hash_reuse_new_size_sync_ok",
            "hash_all_freed",
            "hash_freed_all_lookup_fails",
            "local_binds_nosync_flags",
            "local_explicit_sync_exact",
            "bo_alloc_three_ops",
            "bo_free_destroy_unmap",
            "backend_final_no_heap_blocks",
            "backend_final_no_mock_leaks",
        ):
            self.assertIn(f"PASS {name}", out)
        metrics = _parse_metrics(out)
        h = next(m for m in metrics if m["_name"] == "hash_lookup")
        hall = next(m for m in metrics if m["_name"] == "hash_lookup_all")
        self.assertEqual(int(h["bo_count"]), 2048)
        self.assertEqual(int(h["calls"]), 6)
        self.assertLessEqual(int(h["avg_x100"]), 400)
        self.assertEqual(int(hall["bo_count"]), 2048)
        self.assertEqual(int(hall["calls"]), 2048)
        self.assertLessEqual(int(hall["avg_x100"]), 400)
        bo = next(m for m in metrics if m["_name"] == "bo_ops_per_lifecycle")
        self.assertEqual(bo["create"], "1")
        self.assertEqual(bo["map"], "1")
        self.assertEqual(bo["mmap"], "1")
        self.assertEqual(bo["destroy"], "1")
        self.assertEqual(bo["ioctl_alloc"], "2")
        self.assertEqual(bo["ioctl_lifecycle"], "3")

    def test_02_runtime_backend_section57_metrics(self) -> None:
        pure = _FIXTURE_DIR / "pure.pkg.bin"
        hybrid = _FIXTURE_DIR / "hybrid.pkg.bin"
        out = self._run_bin(self.runtime_bin, [str(pure), str(hybrid)])
        for name in (
            "pure_env_setup",
            "pure_ctx_create",
            "pure_run_ok",
            "pure_no_extra_ioctls",
            "pure_graph_create_once",
            "pure_submit_wait_per_run",
            "pure_bo_sync_range_cap",
            "pure_ioctl_total_target_le13",
            "pure_graph_destroy_matches",
            "pure_warm_no_bo_alloc",
            "pure_close_no_leaks",
            "hybrid_no_extra_ioctls",
            "hybrid_graph_create_once_per_segment",
            "hybrid_submit_wait_per_segment",
            "hybrid_bo_sync_range_cap",
            "hybrid_ioctl_total_target_le39",
            "hybrid_graph_destroy_matches",
            "hybrid_close_no_leaks",
            "batch_single_submit_batch_3items",
            "batch_single_group_wait",
            "batch_graph_create_once",
            "batch_cold_core_ioctl_target_le9",
            "batch_warm_zero_backend_heap_alloc",
            "batch_warm_one_submit_batch_one_wait",
            "batch_warm_no_bo_churn",
            "batch_warm_ioctl_total_target_le9",
            "batch_graph_destroy_matches",
            "batch_close_no_leaks",
            "res_model_bo_shared_delta0",
            "res_workspace_bo_le3",
            "res_ctx_destroy_keeps_only_model_bos",
            "res_model_destroy_zero_bos",
            "res_close_no_leaks",
        ):
            self.assertIn(f"PASS {name}", out)
        metrics = _parse_metrics(out)
        pure_m = next(m for m in metrics if m["_name"] == "pure_sync_3runs")
        self.assertEqual(pure_m["graph_create"], "1")
        self.assertEqual(pure_m["submit"], "3")
        self.assertEqual(pure_m["wait"], "3")
        self.assertEqual(pure_m["bo_sync"], "6")
        self.assertEqual(pure_m["total_ioctl"], "13")
        self.assertEqual(pure_m["sync_zero"], "0")
        self.assertEqual(pure_m["bo_create"], "0")
        self.assertEqual(pure_m["mmap"], "0")
        hybrid_m = next(m for m in metrics if m["_name"] == "hybrid_sync_3runs")
        self.assertEqual(hybrid_m["graph_create"], "3")
        self.assertEqual(hybrid_m["submit"], "9")
        self.assertEqual(hybrid_m["wait"], "9")
        self.assertEqual(hybrid_m["bo_sync"], "18")
        self.assertEqual(hybrid_m["total_ioctl"], "39")
        self.assertEqual(hybrid_m["sync_zero"], "0")
        cold = next(m for m in metrics if m["_name"] == "batch3_cold")
        self.assertEqual(cold["graph_create"], "1")
        self.assertEqual(cold["submit_batch"], "1")
        self.assertEqual(cold["batch_items"], "3")
        self.assertEqual(cold["batch_max"], "3")
        self.assertEqual(cold["batch_flags"], str(2))
        self.assertEqual(cold["wait"], "1")
        self.assertEqual(cold["bo_sync"], "6")
        self.assertEqual(cold["batch_ioctl_core"], "9")
        self.assertEqual(cold["sync_zero"], "0")
        warm = next(m for m in metrics if m["_name"] == "batch3_warm")
        self.assertEqual(warm["graph_create"], "0")
        self.assertEqual(warm["submit_batch"], "1")
        self.assertEqual(warm["batch_items"], "3")
        self.assertEqual(warm["wait"], "1")
        self.assertEqual(warm["backend_heap_alloc"], "0")
        self.assertEqual(warm["backend_heap_free"], "0")
        self.assertLessEqual(int(warm["total_ioctl"]), 9)
        res_model = [m for m in metrics if m["_name"] == "bo_residency"]
        model_m = next(m for m in res_model if "model_bos" in m)
        self.assertEqual(model_m["model_bos"], "3")
        ctx_m = [m for m in res_model if "ctx" in m]
        self.assertEqual(len(ctx_m), 4)
        deltas = {m["delta"] for m in ctx_m}
        self.assertEqual(len(deltas), 1, ctx_m)
        self.assertLessEqual(int(next(iter(deltas))), 3)
        self.assertEqual(ctx_m[-1]["total_active"], "15")

    def test_03_kernel_queue_mem_real_bo_group_batch(self) -> None:
        out = self._run_bin(self.kernel_bin, [])
        for name in (
            "bo0_create_ok",
            "bo1_create_ok",
            "bo_lookup_ok",
            "kernel_sync_to_dev_exact",
            "kernel_sync_from_dev_exact",
            "kernel_sync_both_dirs_exact",
            "kernel_sync_zero_size_uapi_full_remaining",
            "kernel_sync_bad_dir_rejected",
            "kernel_sync_oob_offset_rejected",
            "kernel_sync_oob_len_rejected",
            "kernel_sync_unknown_bo_enoent",
            "kernel_sync_prep_error_stops_finish",
            "kernel_sync_finish_error_propagated",
            "kernel_batch3_group_ok",
            "kernel_batch3_group_one_alloc_zero_per_item",
            "kernel_batch3_group_inline_storage",
            "kernel_batch3_real_bo_pins",
            "kernel_batch3_range_sync_coalesced",
            "kernel_batch3_destroy_in_bo_ok",
            "kernel_batch3_destroy_out_bo_ok",
            "kernel_batch3_bo_free_deferred",
            "kernel_batch3_group_wait_once_ok",
            "kernel_batch3_group_finish_coalesced",
            "kernel_batch3_bo_released_after_wait",
            "kernel_batch3_fence_cleanup",
            "kernel_batch3_freed_one_fence_alloc",
            "kernel_batch3_second_wait_enoent",
            "single_submit_small_bo_eacces",
            "single_submit_error_no_leak",
            "single_submit_valid_ok",
            "single_submit_exact_prep",
            "single_wait_ok_pin_released",
            "release_cleanup_submit_ok",
            "release_cleanup_pin_balanced",
            "small_bo_destroy_ok",
            "pool_init_ok",
            "pool_scrub_error_propagated",
            "pool_scrub_error_rollback_block",
            "pool_alloc_after_scrub_error_ok",
            "pool_free_restores_bytes",
            "kernel_final_bo_idr_empty",
            "kernel_final_fence_idr_empty",
            "kernel_final_nf_ref",
            "kernel_final_bo_frees",
            "alloc_balance_single_submit_err",
            "alloc_balance_release_cleanup",
        ):
            self.assertIn(f"PASS {name}", out)


if __name__ == "__main__":
    unittest.main()
