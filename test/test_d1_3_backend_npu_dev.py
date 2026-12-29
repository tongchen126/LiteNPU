#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.3 tests: `backend_npu_dev.c` flag mapping, `DEVICE_ONLY`, UAPI v4, and `mem_ext`.

Host-only ASAN+UBSAN verification harnesses (no board or kernel-module access):
  1. Mock `ioctl`/`mmap` C99 shim compiling real `driver/backends/backend_npu_dev.c`:
     - Frozen `litenpu_backend_ops_t` v1 layout (`ABI_VERSION == 1`, 12 pointers) untouched.
     - UAPI v4 acceptance (`NPU_UAPI_ABI_VERSION == 4u`): rejects v3 (`LITENPU_ERR_BAD_ABI`)
       and maps `ENOTTY`/`EOPNOTSUPP`/`ENOSYS` cleanly to `LITENPU_ERR_UNSUPPORTED_OP`.
     - `litenpu_backend_mem_ext_ops_t` link-time section discovery & validation, plus honest
       64B `get_alloc_caps` (`IMPORT_USERPTR` advertised on shared-memory platforms with
       `LITENPU_BO_IMPORT_FLAG_WRITE` and 64B alignment; clear on discrete PCIe VRAM).
     - Single explicit flag mapper `npu_dev_map_bo_flags()`: `0 -> NPU_BO_FLAG_HOST_RW`,
       `LITENPU_BO_FLAG_DEVICE_ONLY -> NPU_BO_FLAG_DEVICE_ONLY`, unknown/raw-UAPI/mixed
       bits rejected with `LITENPU_ERR_INVALID_ARG` and 0 ioctls.
     - Positive `DEVICE_ONLY`: `NPU_IOC_BO_CREATE` with `NPU_BO_FLAG_DEVICE_ONLY`, 0 `BO_MAP`,
       0 `mmap`, `host_ptr == NULL`, exact 48B `NPU_IOC_BO_WRITE`/`NPU_IOC_BO_READ` roundtrip,
       `mem_free_ex` issues `BO_DESTROY` with 0 `munmap`, stale handle safe after handle reuse.
     - Positive `HOST_VISIBLE` and `IMPORTED_USERPTR` (`0x19` + 64B `0x18 BO_QUERY` + rollback +
       0 `munmap` on `mem_free_ex` and `close()`), plus rehash stress (>80 BOs).
     - Negative matrix: `mem_sync64` on `DEVICE_ONLY` (incl. `size == 0`) ->
       `LITENPU_ERR_UNSUPPORTED_OP`; `mem_write`/`mem_read` validation & full errno mapping;
       `ENOTTY` mapped cleanly.
     - Monitor / telemetry / `hw_info` (`0x04` OK + documented legacy `ENOTTY` fallback) and
       canonical graph/reloc/binding (`out_binds[].flags == 0`) regression checks preserved.
  2. Non-section mode (`LITENPU_BACKEND_MEM_EXT_USE_SECTION == 0`):
     - Real `backend_npu_dev.c` emits zero `__start_litenpu_reg_backend_mem_ext` / `__stop_*`
       symbols and registers explicitly via `litenpu_backend_npu_dev_ops()` / `open()`.
  3. Real kernel `driver/kernel/core/npu_ops.c` + `npu_mem.c` against the host kernel shim:
     - Verifies `BO_CREATE` strict mutual exclusion (`HOST_RW | DEVICE_ONLY -> -EINVAL`,
       `0 -> -EINVAL`, raw public `1<<8 -> -EINVAL`), `BO_MAP` on `DEVICE_ONLY -> -EINVAL`,
       `BO_SYNC` on `DEVICE_ONLY -> -EOPNOTSUPP`, `BO_QUERY` metadata, and 48B
       `BO_WRITE`/`BO_READ` roundtrip + NULL-hook `-EOPNOTSUPP`.

All generated artifacts stay under the repository build directory; no absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test import test_v4_kernel_graph_and_uapi as kgu  # noqa: E402


def _find_cc_argv(env: dict[str, str]) -> list[str]:
    tool_path = env.get("PATH")
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc", path=tool_path) or shutil.which("cc", path=tool_path)
        argv = [gcc] if gcc else []
    if argv and shutil.which(argv[0], path=tool_path) is None:
        return []
    return argv


_BACKEND_D13_HARNESS_C = r"""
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
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_monitor.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

/* Frozen backend_ops v1 layout must remain completely untouched. */
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_OPS_ABI_VERSION == 1u, d13_v1_abi);
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_OPS_PTR_FIELDS == 12u, d13_v1_ptrs);
LITENPU_STATIC_ASSERT(sizeof(litenpu_backend_ops_t) == (12u * sizeof(void *)), d13_v1_size);

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) { printf("PASS %s\n", name); } \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } \
} while (0)

/* ---------------- Tracked heap wrappers (leak detection) ---------------- */
typedef struct {
    size_t   size;
    uint64_t magic;
} test_hdr_t;
#define TEST_HDR_MAGIC 0x4431334845415055ULL

static unsigned long g_live_blocks;
static unsigned long long g_live_bytes;

static void *t_alloc(size_t n, bool zero)
{
    test_hdr_t *h;
    if (n == 0u) {
        n = 1u;
    }
    h = zero ? calloc(1u, sizeof(*h) + n) : malloc(sizeof(*h) + n);
    if (h == NULL) {
        return NULL;
    }
    h->size = n;
    h->magic = TEST_HDR_MAGIC;
    g_live_blocks++;
    g_live_bytes += n;
    return (void *)(h + 1);
}

static void *t_malloc(size_t n) { return t_alloc(n, false); }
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
    g_live_blocks--;
    g_live_bytes -= h->size;
    free(h);
}

/* ---------------- Mock UAPI v4 device / ioctl / mmap shim ---------------- */
#define MOCK_MAX_BOS 512u
#define MOCK_MAX_GRAPHS 64u

typedef struct {
    bool     live;
    uint64_t size;
    uint64_t alloc_size;
    uint64_t align;
    uint32_t flags;
    uint32_t space_hint;
    uint32_t memory_kind;
    uint8_t *backing;
    bool     owns_backing;
} mock_bo_t;

typedef struct {
    unsigned long total;
    unsigned long query_device;
    unsigned long query_hw_info;
    unsigned long query_telemetry;
    unsigned long bo_create;
    unsigned long bo_map;
    unsigned long bo_destroy;
    unsigned long bo_sync;
    unsigned long bo_write;
    unsigned long bo_read;
    unsigned long bo_query;
    unsigned long bo_import_userptr;
    unsigned long graph_create_v2;
    unsigned long graph_destroy;
    unsigned long submit;
    unsigned long mmap_calls;
    unsigned long munmap_calls;
    unsigned long mmap_live;
    unsigned long bo_live;
    unsigned long graph_live;
} mock_cnt_t;

static mock_cnt_t g_mc;
static mock_bo_t g_bos[MOCK_MAX_BOS + 1u];
static bool g_graphs[MOCK_MAX_GRAPHS + 1u];
static uint32_t g_next_fence = 500u;

static uint32_t g_mock_abi_version = NPU_UAPI_ABI_VERSION;
static uint8_t  g_mock_device_local = 1u;
static bool     g_mock_hw_info_legacy_enotty = false;
static bool     g_mock_userptr_supported = false;
static int      g_mock_query_corrupt_mode = 0; /* 0=ok, 1=bad_abi, 2=can_mmap1, 3=bad_kind */
static unsigned long g_force_req = 0UL;
static int      g_force_errno = 0;

static struct npu_ioc_bo_create g_last_create;
static struct npu_ioc_bo_rw g_last_rw;
static struct npu_ioc_bo_query g_last_query_in;
static struct npu_ioc_bo_import_userptr g_last_imp;
static struct npu_space_binding g_last_submit_binds[NPU_UAPI_MAX_BINDINGS];
static uint32_t g_last_submit_nbinds;
static struct npu_ioc_graph_create_v2 g_last_graph_ioc;

static void mc_reset(void)
{
    unsigned long bo_live = g_mc.bo_live;
    unsigned long mmap_live = g_mc.mmap_live;
    unsigned long graph_live = g_mc.graph_live;
    memset(&g_mc, 0, sizeof(g_mc));
    g_mc.bo_live = bo_live;
    g_mc.mmap_live = mmap_live;
    g_mc.graph_live = graph_live;
}

static int mock_fail(int err)
{
    errno = err;
    return -1;
}

static int mock_alloc_handle(void)
{
    uint32_t h;
    for (h = 1u; h <= MOCK_MAX_BOS; ++h) {
        if (!g_bos[h].live) {
            return (int)h;
        }
    }
    return -1;
}

static int mock_open(const char *path, int flags, ...)
{
    (void)flags;
    if (path != NULL && strstr(path, "npu") != NULL) {
        return 710;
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
        struct npu_ioc_device_info *di = (struct npu_ioc_device_info *)arg;
        g_mc.query_device++;
        memset(di, 0, sizeof(*di));
        di->abi_version         = g_mock_abi_version;
        di->drv_version         = LITENPU_DRV_VERSION;
        di->hw_abi_version      = 3u;
        di->num_cores           = 2u;
        di->tile_m              = 16u;
        di->tile_n              = 16u;
        di->tile_k              = 16u;
        di->simd_k              = 8u;
        di->lanes_n             = 8u;
        di->dma_bytes           = 16u;
        di->feature_mask        = 0xFu;
        di->feature_mask_any    = 0xFu;
        di->dtype_mask          = 0x76u;
        di->mem_is_device_local = g_mock_device_local;
        di->phys_addr_bits      = 48u;
        di->mem_total_bytes     = 128ULL * 1024ULL * 1024ULL;
        di->mem_free_bytes      = 120ULL * 1024ULL * 1024ULL;
        di->onchip_total_bytes  = 256ULL * 1024ULL;
        snprintf(di->name, sizeof(di->name), "mock-npu-v4");
        return 0;
    }

    if (req == NPU_IOC_QUERY_HW_INFO) {
        struct npu_ioc_hw_info *hi = (struct npu_ioc_hw_info *)arg;
        g_mc.query_hw_info++;
        if (g_mock_hw_info_legacy_enotty) {
            return mock_fail(ENOTTY);
        }
        if (hi->abi_version != NPU_UAPI_ABI_VERSION ||
            hi->struct_size != (uint32_t)sizeof(*hi)) {
            return mock_fail(EINVAL);
        }
        memset(hi, 0, sizeof(*hi));
        hi->abi_version           = NPU_UAPI_ABI_VERSION;
        hi->struct_size           = (uint32_t)sizeof(*hi);
        hi->info_flags            = NPU_HW_INFO_FLAG_CLOCKS_VALID |
                                    NPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY |
                                    NPU_HW_INFO_FLAG_CONFIG_ID_VALID;
        hi->num_cores             = 2u;
        hi->hw_abi_version        = 3u;
        hi->drv_version           = LITENPU_DRV_VERSION;
        hi->tile_m                = 16u;
        hi->tile_n                = 16u;
        hi->tile_k                = 16u;
        hi->simd_k                = 8u;
        hi->lanes_n               = 8u;
        hi->dma_bytes             = 16u;
        hi->feature_mask          = 0xFu;
        hi->feature_mask_any      = 0xFu;
        hi->dtype_mask            = 0x76u;
        hi->cmdq_fifo_depth       = 64u;
        hi->max_ring_order        = 12u;
        hi->mem_is_device_local   = g_mock_device_local;
        hi->phys_addr_bits        = 48u;
        hi->hw_config_id          = 0x13572468u;
        hi->sys_clk_hz            = 100000000ULL;
        hi->npu_clk_hz            = 200000000ULL;
        hi->vram_bytes            = 256ULL * 1024ULL * 1024ULL;
        hi->onchip_per_core_bytes = 128ULL * 1024ULL;
        hi->onchip_total_bytes    = 256ULL * 1024ULL;
        hi->mem_total_bytes       = 128ULL * 1024ULL * 1024ULL;
        return 0;
    }

    if (req == NPU_IOC_QUERY_TELEMETRY) {
        struct npu_ioc_telemetry *tel = (struct npu_ioc_telemetry *)arg;
        g_mc.query_telemetry++;
        if (tel->abi_version != NPU_UAPI_ABI_VERSION ||
            tel->struct_size != (uint32_t)sizeof(*tel)) {
            return mock_fail(EINVAL);
        }
        tel->timestamp_ns     = 987654321ULL;
        tel->num_cores        = 2u;
        tel->bus_type         = g_mock_device_local ? NPU_BUS_TYPE_PCI : NPU_BUS_TYPE_PLATFORM;
        tel->mem_total_bytes  = 128ULL * 1024ULL * 1024ULL;
        tel->mem_free_bytes   = 100ULL * 1024ULL * 1024ULL;
        tel->h2c_bytes        = 4096ULL;
        tel->c2h_bytes        = 2048ULL;
        tel->submitted_jobs   = 7ULL;
        tel->completed_jobs   = 7ULL;
        tel->cores[0].busy_cycles = 1111ULL;
        tel->cores[1].busy_cycles = 2222ULL;
        return 0;
    }

    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *c = (struct npu_ioc_bo_create *)arg;
        uint32_t access = c->flags & NPU_BO_FLAG_ACCESS_MASK;
        int h;
        uint64_t alloc_sz;
        g_mc.bo_create++;
        g_last_create = *c;
        if (c->size == 0ULL || c->reserved != 0u || (c->flags & ~NPU_BO_FLAG_MASK) != 0u) {
            return mock_fail(EINVAL);
        }
        if (access != NPU_BO_FLAG_HOST_RW && access != NPU_BO_FLAG_DEVICE_ONLY) {
            return mock_fail(EINVAL);
        }
        h = mock_alloc_handle();
        if (h < 0) {
            return mock_fail(ENOMEM);
        }
        alloc_sz = (access == NPU_BO_FLAG_DEVICE_ONLY)
            ? ((c->size + 63ULL) & ~63ULL)
            : ((c->size + 4095ULL) & ~4095ULL);
        g_bos[h].backing = (uint8_t *)calloc(1u, (size_t)alloc_sz);
        if (g_bos[h].backing == NULL) {
            return mock_fail(ENOMEM);
        }
        g_bos[h].live = true;
        g_bos[h].owns_backing = true;
        g_bos[h].size = c->size;
        g_bos[h].alloc_size = alloc_sz;
        g_bos[h].align = c->align ? c->align : ((access == NPU_BO_FLAG_DEVICE_ONLY) ? 64ULL : 4096ULL);
        g_bos[h].flags = c->flags;
        g_bos[h].space_hint = c->space_hint;
        g_bos[h].memory_kind = (access == NPU_BO_FLAG_DEVICE_ONLY)
            ? NPU_BO_MEM_KIND_DEVICE_ONLY : NPU_BO_MEM_KIND_HOST_VISIBLE;
        c->handle = (uint32_t)h;
        g_mc.bo_live++;
        return 0;
    }

    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        g_mc.bo_map++;
        if (m->handle == 0u || m->handle > MOCK_MAX_BOS || !g_bos[m->handle].live) {
            return mock_fail(EINVAL);
        }
        if (g_bos[m->handle].memory_kind != NPU_BO_MEM_KIND_HOST_VISIBLE) {
            return mock_fail(EINVAL);
        }
        m->mmap_offset = ((uint64_t)m->handle) << 12;
        m->size = g_bos[m->handle].alloc_size;
        return 0;
    }

    if (req == NPU_IOC_BO_DESTROY) {
        struct npu_ioc_bo_destroy *d = (struct npu_ioc_bo_destroy *)arg;
        g_mc.bo_destroy++;
        if (d->handle != 0u && d->handle <= MOCK_MAX_BOS && g_bos[d->handle].live) {
            if (g_bos[d->handle].owns_backing) {
                free(g_bos[d->handle].backing);
            }
            memset(&g_bos[d->handle], 0, sizeof(g_bos[d->handle]));
            g_mc.bo_live--;
        }
        return 0;
    }

    if (req == NPU_IOC_BO_SYNC) {
        struct npu_ioc_bo_sync *s = (struct npu_ioc_bo_sync *)arg;
        g_mc.bo_sync++;
        if (s->handle == 0u || s->handle > MOCK_MAX_BOS || !g_bos[s->handle].live) {
            return mock_fail(ENOENT);
        }
        if (g_bos[s->handle].memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY) {
            return mock_fail(EOPNOTSUPP);
        }
        if (s->dir == 0u || (s->dir & ~(NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE)) != 0u) {
            return mock_fail(EINVAL);
        }
        if (s->offset > g_bos[s->handle].size || s->size > (g_bos[s->handle].size - s->offset)) {
            return mock_fail(EINVAL);
        }
        return 0;
    }

    if (req == NPU_IOC_BO_WRITE || req == NPU_IOC_BO_READ) {
        struct npu_ioc_bo_rw *rw = (struct npu_ioc_bo_rw *)arg;
        mock_bo_t *bo;
        if (req == NPU_IOC_BO_WRITE) {
            g_mc.bo_write++;
        } else {
            g_mc.bo_read++;
        }
        g_last_rw = *rw;
        if (rw->abi_version != NPU_UAPI_ABI_VERSION ||
            rw->struct_size != (uint32_t)sizeof(*rw) ||
            rw->flags != 0u ||
            rw->reserved[0] != 0u || rw->reserved[1] != 0u ||
            rw->user_ptr == 0ULL || rw->size == 0ULL) {
            return mock_fail(EINVAL);
        }
        if (rw->bo_handle == 0u || rw->bo_handle > MOCK_MAX_BOS || !g_bos[rw->bo_handle].live) {
            return mock_fail(ENOENT);
        }
        bo = &g_bos[rw->bo_handle];
        if (rw->bo_offset > bo->size || rw->size > (bo->size - rw->bo_offset)) {
            return mock_fail(EINVAL);
        }
        if (req == NPU_IOC_BO_WRITE) {
            memcpy(bo->backing + (size_t)rw->bo_offset,
                   (const void *)(uintptr_t)rw->user_ptr,
                   (size_t)rw->size);
        } else {
            memcpy((void *)(uintptr_t)rw->user_ptr,
                   bo->backing + (size_t)rw->bo_offset,
                   (size_t)rw->size);
        }
        return 0;
    }

    if (req == NPU_IOC_BO_QUERY) {
        struct npu_ioc_bo_query *q = (struct npu_ioc_bo_query *)arg;
        mock_bo_t *bo;
        g_mc.bo_query++;
        g_last_query_in = *q;
        if (q->abi_version != NPU_UAPI_ABI_VERSION ||
            q->struct_size != (uint32_t)sizeof(*q) ||
            q->flags != 0u ||
            q->reserved[0] != 0u || q->reserved[1] != 0u) {
            return mock_fail(EINVAL);
        }
        if (q->bo_handle == 0u || q->bo_handle > MOCK_MAX_BOS || !g_bos[q->bo_handle].live) {
            return mock_fail(ENOENT);
        }
        bo = &g_bos[q->bo_handle];
        memset(q, 0, sizeof(*q));
        q->abi_version = (g_mock_query_corrupt_mode == 1) ? 3u : NPU_UAPI_ABI_VERSION;
        q->struct_size = (uint32_t)sizeof(*q);
        q->bo_handle   = (uint32_t)(bo - g_bos);
        q->flags       = bo->flags;
        q->size        = bo->size;
        q->alloc_size  = bo->alloc_size;
        q->align       = bo->align;
        q->memory_kind = (g_mock_query_corrupt_mode == 3)
            ? NPU_BO_MEM_KIND_HOST_VISIBLE : bo->memory_kind;
        q->usage       = bo->space_hint;
        q->can_mmap    = (g_mock_query_corrupt_mode == 2) ? 1u
            : ((bo->memory_kind == NPU_BO_MEM_KIND_HOST_VISIBLE) ? 1u : 0u);
        q->can_sync    = (bo->memory_kind != NPU_BO_MEM_KIND_DEVICE_ONLY) ? 1u : 0u;
        return 0;
    }

    if (req == NPU_IOC_BO_IMPORT_USERPTR) {
        struct npu_ioc_bo_import_userptr *imp = (struct npu_ioc_bo_import_userptr *)arg;
        int h;
        g_mc.bo_import_userptr++;
        g_last_imp = *imp;
        if (imp->abi_version != NPU_UAPI_ABI_VERSION ||
            imp->struct_size != (uint32_t)sizeof(*imp) ||
            imp->reserved != 0u ||
            (imp->flags & ~NPU_BO_USERPTR_FLAG_MASK) != 0u ||
            imp->user_ptr == 0ULL || imp->size == 0ULL ||
            (imp->user_ptr & 63ULL) != 0ULL) {
            return mock_fail(EINVAL);
        }
        if (g_mock_device_local != 0u || !g_mock_userptr_supported) {
            return mock_fail(EOPNOTSUPP);
        }
        h = mock_alloc_handle();
        if (h < 0) {
            return mock_fail(ENOMEM);
        }
        g_bos[h].live = true;
        g_bos[h].owns_backing = false;
        g_bos[h].backing = (uint8_t *)(uintptr_t)imp->user_ptr;
        g_bos[h].size = imp->size;
        g_bos[h].alloc_size = (imp->size + 63ULL) & ~63ULL;
        g_bos[h].align = 64ULL;
        g_bos[h].flags = imp->flags;
        g_bos[h].space_hint = imp->usage;
        g_bos[h].memory_kind = NPU_BO_MEM_KIND_IMPORTED_USERPTR;
        imp->bo_handle = (uint32_t)h;
        imp->reserved = 0u;
        g_mc.bo_live++;
        return 0;
    }

    if (req == NPU_IOC_GRAPH_CREATE_V2) {
        struct npu_ioc_graph_create_v2 *g = (struct npu_ioc_graph_create_v2 *)arg;
        uint32_t h;
        g_mc.graph_create_v2++;
        g_last_graph_ioc = *g;
        if (g->abi_version != NPU_UAPI_ABI_VERSION ||
            g->struct_size != (uint32_t)sizeof(*g) ||
            g->flags != 0u || g->reserved0 != 0u || g->reserved1 != 0u ||
            g->num_descs == 0u || g->descs_ptr == 0ULL) {
            return mock_fail(EINVAL);
        }
        for (h = 1u; h <= MOCK_MAX_GRAPHS; ++h) {
            if (!g_graphs[h]) {
                g_graphs[h] = true;
                g_mc.graph_live++;
                g->graph_handle = h;
                g->used_space_mask = 0x1Eu;
                return 0;
            }
        }
        return mock_fail(ENOMEM);
    }

    if (req == NPU_IOC_GRAPH_DESTROY) {
        struct npu_ioc_graph_destroy *d = (struct npu_ioc_graph_destroy *)arg;
        g_mc.graph_destroy++;
        if (d->graph_handle != 0u && d->graph_handle <= MOCK_MAX_GRAPHS &&
            g_graphs[d->graph_handle]) {
            g_graphs[d->graph_handle] = false;
            g_mc.graph_live--;
        }
        return 0;
    }

    if (req == NPU_IOC_SUBMIT) {
        struct npu_ioc_submit *s = (struct npu_ioc_submit *)arg;
        g_mc.submit++;
        if (s->graph_handle == 0u || s->graph_handle > MOCK_MAX_GRAPHS ||
            !g_graphs[s->graph_handle]) {
            return mock_fail(EINVAL);
        }
        g_last_submit_nbinds = s->num_bindings;
        memset(g_last_submit_binds, 0, sizeof(g_last_submit_binds));
        if (s->num_bindings > 0u && s->num_bindings <= NPU_UAPI_MAX_BINDINGS) {
            memcpy(g_last_submit_binds,
                   (const void *)(uintptr_t)s->bindings_ptr,
                   (size_t)s->num_bindings * sizeof(g_last_submit_binds[0]));
        }
        s->fence_id = g_next_fence++;
        return 0;
    }

    return mock_fail(ENOTTY);
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags,
                       int fd, off_t offset)
{
    void *p;
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    g_mc.mmap_calls++;
    if (length == 0u) {
        length = 1u;
    }
    p = calloc(1u, length);
    if (p != NULL) {
        g_mc.mmap_live++;
    }
    return p;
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

#define open    mock_open
#define close   mock_close
#define ioctl   mock_ioctl
#define mmap    mock_mmap
#define munmap  mock_munmap
#define poll    mock_poll
#define malloc  t_malloc
#define calloc  t_calloc
#define realloc t_realloc
#define free    t_free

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

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_kernel_backend_ops_t *kops = litenpu_npu_dev_match_kernel_ops(ops);
    const litenpu_backend_mem_ext_ops_t *ext = litenpu_backend_mem_ext_lookup(ops);
    const uint32_t expected_local_caps =
        LITENPU_BO_CAP_HOST_VISIBLE |
        LITENPU_BO_CAP_DEVICE_ONLY |
        LITENPU_BO_CAP_SUBVIEW |
        LITENPU_BO_CAP_BO_RW |
        LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO;
    const uint32_t expected_ext_caps =
        expected_local_caps | LITENPU_BO_CAP_IMPORT_USERPTR;
    void *bctx_local = NULL;
    void *bctx_shared = NULL;
    litenpu_bo_alloc_caps_t caps;
    int rc;

    /* 1. Frozen v1 ops + link-time section discovery of mem_ext */
    CHECK("ops_and_kops_v1_present",
          ops != NULL && kops != NULL &&
          ops->reg_read32 == NULL && ops->reg_write32 == NULL && ops->wait_irq == NULL &&
          ops->mem_alloc64 != NULL && ops->mem_free64 != NULL && ops->mem_sync64 != NULL);
    CHECK("mem_ext_section_discovered",
          ext != NULL &&
          ext == litenpu_backend_npu_dev_mem_ext_ops() &&
          litenpu_backend_mem_ext_validate(ext) == ext &&
          ext->abi_version == LITENPU_BACKEND_MEM_EXT_ABI_VERSION &&
          ext->struct_size == sizeof(litenpu_backend_mem_ext_ops_t) &&
          ext->caps == expected_ext_caps &&
          (ext->caps & LITENPU_BO_CAP_IMPORT_USERPTR) != 0u &&
          ext->reserved0 == 0u &&
          ext->get_alloc_caps != NULL &&
          ext->mem_alloc_ex != NULL &&
          ext->mem_free_ex != NULL &&
          ext->mem_write != NULL &&
          ext->mem_read != NULL &&
          ext->mem_import_userptr != NULL &&
          ext->mem_import_dmabuf != NULL &&
          ext->mem_export_dmabuf != NULL);

    /* 2. UAPI v4 acceptance + legacy v3 rejection + ENOTTY mapping */
    {
        void *tmp_ctx = NULL;
        litenpu_monitor_t *mon = NULL;

        g_mock_abi_version = 3u;
        CHECK("open_rejects_uapi_v3_bad_abi",
              ops->open("npu://0", NULL, &tmp_ctx) == LITENPU_ERR_BAD_ABI && tmp_ctx == NULL);
        CHECK("monitor_open_rejects_uapi_v3_bad_abi",
              litenpu_monitor_open("npu://0", &mon) == LITENPU_ERR_BAD_ABI && mon == NULL);

        g_mock_abi_version = NPU_UAPI_ABI_VERSION;
        g_force_req = NPU_IOC_QUERY_DEVICE;
        g_force_errno = ENOTTY;
        CHECK("open_query_device_enotty_unsupported",
              ops->open("npu://0", NULL, &tmp_ctx) == LITENPU_ERR_UNSUPPORTED_OP && tmp_ctx == NULL);
    }

    /* 3. Single explicit flag mapper `npu_dev_map_bo_flags()` unit tests */
    {
        uint32_t uf = 0xDEADBEEFu;
        CHECK("map_flags_null_out", npu_dev_map_bo_flags(0u, NULL) == LITENPU_ERR_NULL_PTR);
        CHECK("map_flags_zero_to_host_rw",
              npu_dev_map_bo_flags(0u, &uf) == LITENPU_OK && uf == NPU_BO_FLAG_HOST_RW);
        CHECK("map_flags_device_only_exact",
              npu_dev_map_bo_flags(LITENPU_BO_FLAG_DEVICE_ONLY, &uf) == LITENPU_OK &&
              uf == NPU_BO_FLAG_DEVICE_ONLY && uf != NPU_BO_FLAG_HOST_RW &&
              uf != LITENPU_BO_FLAG_DEVICE_ONLY);
        CHECK("map_flags_reject_raw_uapi_host_rw",
              npu_dev_map_bo_flags(NPU_BO_FLAG_HOST_RW, &uf) == LITENPU_ERR_INVALID_ARG && uf == 0u);
        CHECK("map_flags_reject_raw_uapi_dev_only",
              npu_dev_map_bo_flags(NPU_BO_FLAG_DEVICE_ONLY, &uf) == LITENPU_ERR_INVALID_ARG && uf == 0u);
        CHECK("map_flags_reject_raw_uapi_ring_hint",
              npu_dev_map_bo_flags(NPU_BO_FLAG_RING_HINT, &uf) == LITENPU_ERR_INVALID_ARG && uf == 0u);
        CHECK("map_flags_reject_import_flag",
              npu_dev_map_bo_flags(LITENPU_BO_IMPORT_FLAG_WRITE, &uf) == LITENPU_ERR_INVALID_ARG);
        CHECK("map_flags_reject_mixed_bits",
              npu_dev_map_bo_flags(LITENPU_BO_FLAG_DEVICE_ONLY | 1u, &uf) == LITENPU_ERR_INVALID_ARG);
        CHECK("map_flags_reject_unknown_high_bit",
              npu_dev_map_bo_flags(1u << 9, &uf) == LITENPU_ERR_INVALID_ARG);
    }

    /* 4. Open discrete PCIe VRAM (`device_local=1`) and shared (`device_local=0`) contexts */
    g_mock_device_local = 1u;
    g_mock_hw_info_legacy_enotty = false;
    CHECK("open_v4_discrete_ok", ops->open("npu://0", NULL, &bctx_local) == LITENPU_OK && bctx_local != NULL);

    g_mock_device_local = 0u;
    g_mock_hw_info_legacy_enotty = true; /* Also test documented legacy 0x04 fallback */
    CHECK("open_v4_shared_legacy_hwinfo_ok",
          ops->open("npu://0", NULL, &bctx_shared) == LITENPU_OK && bctx_shared != NULL);
    g_mock_hw_info_legacy_enotty = false;

    /* 5. `get_alloc_caps` checks (64B struct; IMPORT_USERPTR shared-only per D1.9) */
    CHECK("get_alloc_caps_null_ctx", ext->get_alloc_caps(NULL, &caps) == LITENPU_ERR_NULL_PTR);
    CHECK("get_alloc_caps_null_out", ext->get_alloc_caps(bctx_local, NULL) == LITENPU_ERR_NULL_PTR);

    memset(&caps, 0xCC, sizeof(caps));
    CHECK("get_alloc_caps_discrete_ok",
          ext->get_alloc_caps(bctx_local, &caps) == LITENPU_OK &&
          caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION &&
          caps.struct_size == 64u &&
          caps.caps == expected_local_caps &&
          (caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) == 0u &&
          caps.supported_alloc_flags == LITENPU_BO_FLAG_DEVICE_ONLY &&
          caps.supported_import_flags == 0u &&
          caps.min_align_bytes == 64u &&
          caps.userptr_align_bytes == 0u &&
          caps.mem_is_device_local == 1u &&
          caps.max_alloc_bytes == (256ULL * 1024ULL * 1024ULL) &&
          caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL);

    memset(&caps, 0xCC, sizeof(caps));
    CHECK("get_alloc_caps_shared_ok",
          ext->get_alloc_caps(bctx_shared, &caps) == LITENPU_OK &&
          caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION &&
          caps.struct_size == 64u &&
          caps.caps == expected_ext_caps &&
          (caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) != 0u &&
          caps.supported_alloc_flags == LITENPU_BO_FLAG_DEVICE_ONLY &&
          caps.supported_import_flags == LITENPU_BO_IMPORT_FLAG_WRITE &&
          caps.min_align_bytes == 64u &&
          caps.userptr_align_bytes == 64u &&
          caps.mem_is_device_local == 0u &&
          caps.max_alloc_bytes == (128ULL * 1024ULL * 1024ULL) &&
          caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL);

    /* 6. DEVICE_ONLY alloc (0 BO_MAP, 0 mmap, host_ptr==NULL), 48B BO_WRITE/READ, 0 munmap */
    {
        litenpu_mem_kind_t kind = LITENPU_MEM_KIND_ONCHIP;
        litenpu_dev_addr_t dev_do = LITENPU_DEV_ADDR_INVALID;
        void *host_do = (void *)(uintptr_t)0x1234u;
        void *hdl_do = NULL;
        uint32_t bo_h;
        uint8_t src[192], dst[192], patch[19], expected[192];
        size_t i;

        /* Argument & unknown-flag rejections before any ioctl */
        mc_reset();
        CHECK("alloc_ex_reject_unknown_flag",
              ext->mem_alloc_ex(bctx_local, 128u, 64u, LITENPU_BO_INPUT, 1u,
                                &kind, &dev_do, &host_do, &hdl_do) == LITENPU_ERR_INVALID_ARG &&
              g_mc.total == 0UL && host_do == NULL && hdl_do == NULL);
        CHECK("alloc_ex_reject_mixed_flags",
              ext->mem_alloc_ex(bctx_local, 128u, 64u, LITENPU_BO_INPUT,
                                LITENPU_BO_FLAG_DEVICE_ONLY | 2u,
                                &kind, &dev_do, &host_do, &hdl_do) == LITENPU_ERR_INVALID_ARG &&
              g_mc.total == 0UL);
        CHECK("alloc_ex_reject_zero_size",
              ext->mem_alloc_ex(bctx_local, 0u, 64u, LITENPU_BO_INPUT, LITENPU_BO_FLAG_DEVICE_ONLY,
                                &kind, &dev_do, &host_do, &hdl_do) == LITENPU_ERR_INVALID_ARG &&
              g_mc.total == 0UL);
        CHECK("alloc_ex_reject_nonpow2_align",
              ext->mem_alloc_ex(bctx_local, 128u, 96u, LITENPU_BO_INPUT, LITENPU_BO_FLAG_DEVICE_ONLY,
                                &kind, &dev_do, &host_do, &hdl_do) == LITENPU_ERR_ALIGNMENT &&
              g_mc.total == 0UL);
        CHECK("alloc_ex_reject_onchip_usage",
              ext->mem_alloc_ex(bctx_local, 128u, 64u, LITENPU_BO_ONCHIP, LITENPU_BO_FLAG_DEVICE_ONLY,
                                &kind, &dev_do, &host_do, &hdl_do) == LITENPU_ERR_INVALID_ARG &&
              g_mc.total == 0UL);

        /* Positive DEVICE_ONLY allocation */
        host_do = (void *)(uintptr_t)0x5678u;
        mc_reset();
        rc = ext->mem_alloc_ex(bctx_local, sizeof(src), 64u, LITENPU_BO_WEIGHTS,
                               LITENPU_BO_FLAG_DEVICE_ONLY,
                               &kind, &dev_do, &host_do, &hdl_do);
        bo_h = npu_dev_token_handle(dev_do);
        CHECK("device_only_alloc_ok_no_map_no_mmap",
              rc == LITENPU_OK &&
              kind == LITENPU_MEM_KIND_DEVICE_ONLY &&
              host_do == NULL &&
              hdl_do != NULL &&
              bo_h != 0u &&
              npu_dev_token_offset(dev_do) == 0ULL &&
              g_mc.bo_create == 1UL &&
              g_mc.bo_map == 0UL &&
              g_mc.mmap_calls == 0UL &&
              g_mc.mmap_live == 0UL &&
              g_last_create.flags == NPU_BO_FLAG_DEVICE_ONLY &&
              g_last_create.space_hint == NPU_SPACE_WEIGHTS &&
              g_last_create.size == sizeof(src));

        /* mem_sync64 on DEVICE_ONLY MUST return UNSUPPORTED_OP (even size == 0, 0 ioctls) */
        mc_reset();
        CHECK("device_only_sync_to_dev_unsupported",
              ops->mem_sync64(bctx_local, dev_do, NULL, sizeof(src), LITENPU_SYNC_TO_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP && g_mc.total == 0UL);
        CHECK("device_only_sync_from_dev_unsupported",
              ops->mem_sync64(bctx_local, dev_do, src, 64u, LITENPU_SYNC_FROM_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP && g_mc.total == 0UL);
        CHECK("device_only_sync_zero_size_unsupported",
              ops->mem_sync64(bctx_local, dev_do, NULL, 0u, LITENPU_SYNC_TO_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP && g_mc.total == 0UL);

        /* Exact 48B NPU_IOC_BO_WRITE & NPU_IOC_BO_READ roundtrip (full, unaligned, tail byte) */
        for (i = 0u; i < sizeof(src); ++i) {
            src[i] = (uint8_t)((i * 11u + 5u) & 0xFFu);
        }
        mc_reset();
        rc = ext->mem_write(bctx_local, hdl_do, 0u, src, sizeof(src));
        CHECK("device_only_bo_write_exact_48b",
              rc == LITENPU_OK &&
              g_mc.bo_write == 1UL && g_mc.total == 1UL &&
              g_last_rw.abi_version == NPU_UAPI_ABI_VERSION &&
              g_last_rw.struct_size == 48u &&
              g_last_rw.bo_handle == bo_h &&
              g_last_rw.flags == 0u &&
              g_last_rw.bo_offset == 0ULL &&
              g_last_rw.user_ptr == (uint64_t)(uintptr_t)src &&
              g_last_rw.size == sizeof(src) &&
              g_last_rw.reserved[0] == 0u && g_last_rw.reserved[1] == 0u);

        memset(dst, 0, sizeof(dst));
        mc_reset();
        rc = ext->mem_read(bctx_local, hdl_do, 0u, dst, sizeof(dst));
        CHECK("device_only_bo_read_exact_48b_roundtrip",
              rc == LITENPU_OK &&
              g_mc.bo_read == 1UL && g_mc.total == 1UL &&
              g_last_rw.abi_version == NPU_UAPI_ABI_VERSION &&
              g_last_rw.struct_size == 48u &&
              g_last_rw.bo_handle == bo_h &&
              g_last_rw.flags == 0u &&
              g_last_rw.bo_offset == 0ULL &&
              g_last_rw.user_ptr == (uint64_t)(uintptr_t)dst &&
              g_last_rw.size == sizeof(dst) &&
              g_last_rw.reserved[0] == 0u && g_last_rw.reserved[1] == 0u &&
              memcmp(src, dst, sizeof(src)) == 0);

        for (i = 0u; i < sizeof(patch); ++i) {
            patch[i] = (uint8_t)(0xA0u + i);
        }
        CHECK("device_only_bo_write_unaligned_partial",
              ext->mem_write(bctx_local, hdl_do, 7u, patch, sizeof(patch)) == LITENPU_OK &&
              g_last_rw.bo_offset == 7ULL && g_last_rw.size == sizeof(patch));
        memcpy(expected, src, sizeof(expected));
        memcpy(expected + 7u, patch, sizeof(patch));
        memset(dst, 0, sizeof(dst));
        CHECK("device_only_bo_read_unaligned_verify",
              ext->mem_read(bctx_local, hdl_do, 0u, dst, sizeof(dst)) == LITENPU_OK &&
              memcmp(expected, dst, sizeof(expected)) == 0);

        patch[0] = 0x3Cu;
        dst[0] = 0u;
        CHECK("device_only_bo_rw_single_tail_byte",
              ext->mem_write(bctx_local, hdl_do, sizeof(src) - 1u, patch, 1u) == LITENPU_OK &&
              ext->mem_read(bctx_local, hdl_do, sizeof(src) - 1u, dst, 1u) == LITENPU_OK &&
              dst[0] == 0x3Cu);

        /* Validation negatives (0 ioctls) */
        mc_reset();
        CHECK("bo_rw_null_args",
              ext->mem_write(NULL, hdl_do, 0u, src, 8u) == LITENPU_ERR_NULL_PTR &&
              ext->mem_write(bctx_local, NULL, 0u, src, 8u) == LITENPU_ERR_NULL_PTR &&
              ext->mem_write(bctx_local, hdl_do, 0u, NULL, 8u) == LITENPU_ERR_NULL_PTR &&
              ext->mem_read(NULL, hdl_do, 0u, dst, 8u) == LITENPU_ERR_NULL_PTR &&
              ext->mem_read(bctx_local, NULL, 0u, dst, 8u) == LITENPU_ERR_NULL_PTR &&
              ext->mem_read(bctx_local, hdl_do, 0u, NULL, 8u) == LITENPU_ERR_NULL_PTR &&
              g_mc.total == 0UL);
        CHECK("bo_rw_zero_size",
              ext->mem_write(bctx_local, hdl_do, 0u, src, 0u) == LITENPU_ERR_INVALID_ARG &&
              ext->mem_read(bctx_local, hdl_do, 0u, dst, 0u) == LITENPU_ERR_INVALID_ARG &&
              g_mc.total == 0UL);
        CHECK("bo_rw_bounds_and_overflow",
              ext->mem_write(bctx_local, hdl_do, sizeof(src), src, 1u) == LITENPU_ERR_BOUNDS &&
              ext->mem_write(bctx_local, hdl_do, sizeof(src) - 4u, src, 5u) == LITENPU_ERR_BOUNDS &&
              ext->mem_write(bctx_local, hdl_do, UINT64_MAX - 3ULL, src, 8u) == LITENPU_ERR_BOUNDS &&
              ext->mem_read(bctx_local, hdl_do, sizeof(src), dst, 1u) == LITENPU_ERR_BOUNDS &&
              ext->mem_read(bctx_local, hdl_do, UINT64_MAX, dst, 1u) == LITENPU_ERR_BOUNDS &&
              g_mc.total == 0UL);

        /* Kernel negative errno mapping on BO_WRITE and BO_READ */
        {
            static const struct {
                int err;
                int want;
            } cases[] = {
                { EOPNOTSUPP, LITENPU_ERR_UNSUPPORTED_OP },
                { ENOTTY,     LITENPU_ERR_UNSUPPORTED_OP },
                { ENOSYS,     LITENPU_ERR_UNSUPPORTED_OP },
                { EINVAL,     LITENPU_ERR_INVALID_ARG },
                { EFAULT,     LITENPU_ERR_INVALID_ARG },
                { EPERM,      LITENPU_ERR_INVALID_ARG },
                { EBUSY,      LITENPU_ERR_BUSY },
                { EAGAIN,     LITENPU_ERR_BUSY },
                { ENOMEM,     LITENPU_ERR_NO_MEM },
                { ENOSPC,     LITENPU_ERR_NO_MEM },
                { ENOENT,     LITENPU_ERR_NOT_FOUND },
                { EOVERFLOW,  LITENPU_ERR_BOUNDS },
                { ETIMEDOUT,  LITENPU_ERR_HAL_TIMEOUT },
                { EPROTO,     LITENPU_ERR_BAD_ABI },
                { EIO,        LITENPU_ERR_IO },
            };
            bool all_ok = true;
            for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i) {
                g_force_req = NPU_IOC_BO_WRITE;
                g_force_errno = cases[i].err;
                if (ext->mem_write(bctx_local, hdl_do, 0u, src, 16u) != cases[i].want) {
                    all_ok = false;
                }
                g_force_req = NPU_IOC_BO_READ;
                g_force_errno = cases[i].err;
                if (ext->mem_read(bctx_local, hdl_do, 0u, dst, 16u) != cases[i].want) {
                    all_ok = false;
                }
            }
            CHECK("bo_rw_errno_mapping_complete", all_ok);
        }

        /* mem_free_ex on DEVICE_ONLY: BO_DESTROY with 0 munmap */
        mc_reset();
        ext->mem_free_ex(bctx_local, hdl_do, LITENPU_MEM_KIND_DEVICE_ONLY);
        CHECK("device_only_free_destroy_zero_munmap",
              g_mc.bo_destroy == 1UL && g_mc.munmap_calls == 0UL &&
              g_mc.bo_live == 0UL && g_mc.mmap_live == 0UL);

        /* Allocate a NEW BO that reuses the same kernel handle; stale hdl_do MUST fail NOT_FOUND */
        {
            litenpu_mem_kind_t k2;
            litenpu_dev_addr_t d2;
            void *h2p = NULL;
            void *hdl2 = NULL;
            rc = ext->mem_alloc_ex(bctx_local, 64u, 64u, LITENPU_BO_INPUT,
                                   LITENPU_BO_FLAG_DEVICE_ONLY, &k2, &d2, &h2p, &hdl2);
            CHECK("stale_handle_rejected_even_after_kernel_handle_reuse",
                  rc == LITENPU_OK &&
                  npu_dev_token_handle(d2) == bo_h &&
                  hdl2 != hdl_do &&
                  ext->mem_read(bctx_local, hdl_do, 0u, dst, 8u) == LITENPU_ERR_NOT_FOUND &&
                  ext->mem_write(bctx_local, hdl_do, 0u, src, 8u) == LITENPU_ERR_NOT_FOUND);
            ext->mem_free_ex(bctx_local, hdl2, LITENPU_MEM_KIND_DEVICE_ONLY);
        }
    }

    /* 7. HOST_VISIBLE via mem_alloc_ex (BO_CREATE + BO_MAP + mmap + munmap + BO_DESTROY) */
    {
        litenpu_mem_kind_t kind = LITENPU_MEM_KIND_DEVICE_ONLY;
        litenpu_dev_addr_t dev_hv = LITENPU_DEV_ADDR_INVALID;
        void *host_hv = NULL;
        void *hdl_hv = NULL;
        uint8_t buf[64];

        mc_reset();
        rc = ext->mem_alloc_ex(bctx_local, 4096u, 64u, LITENPU_BO_INPUT, 0u,
                               &kind, &dev_hv, &host_hv, &hdl_hv);
        CHECK("host_visible_alloc_ex_ok",
              rc == LITENPU_OK &&
              kind == LITENPU_MEM_KIND_HOST_VISIBLE &&
              host_hv != NULL && hdl_hv != NULL &&
              g_mc.bo_create == 1UL && g_mc.bo_map == 1UL && g_mc.mmap_calls == 1UL &&
              g_last_create.flags == NPU_BO_FLAG_HOST_RW &&
              g_last_create.space_hint == NPU_SPACE_INPUT);

        /* BO_SYNC on HOST_VISIBLE works; kernel EOPNOTSUPP / ENOTTY maps to UNSUPPORTED_OP */
        CHECK("host_visible_sync_ok",
              ops->mem_sync64(bctx_local, dev_hv, host_hv, 256u, LITENPU_SYNC_TO_DEV) == LITENPU_OK);
        g_force_req = NPU_IOC_BO_SYNC;
        g_force_errno = EOPNOTSUPP;
        CHECK("host_visible_sync_kernel_eopnotsupp",
              ops->mem_sync64(bctx_local, dev_hv, host_hv, 256u, LITENPU_SYNC_TO_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP);
        g_force_req = NPU_IOC_BO_SYNC;
        g_force_errno = ENOTTY;
        CHECK("host_visible_sync_kernel_enotty",
              ops->mem_sync64(bctx_local, dev_hv, host_hv, 256u, LITENPU_SYNC_TO_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP);

        memset(buf, 0x5Au, sizeof(buf));
        CHECK("host_visible_bo_rw_ok",
              ext->mem_write(bctx_local, hdl_hv, 0u, buf, sizeof(buf)) == LITENPU_OK &&
              ext->mem_read(bctx_local, hdl_hv, 0u, buf, sizeof(buf)) == LITENPU_OK);

        mc_reset();
        ext->mem_free_ex(bctx_local, hdl_hv, LITENPU_MEM_KIND_HOST_VISIBLE);
        CHECK("host_visible_free_ex_unmaps_and_destroys",
              g_mc.munmap_calls == 1UL && g_mc.bo_destroy == 1UL &&
              g_mc.mmap_live == 0UL && g_mc.bo_live == 0UL);
    }

    /* 8. mem_import_userptr + NPU_IOC_BO_QUERY (0x18) + rollback + 0 munmap on free */
    {
        uint8_t user_buf[256] __attribute__((aligned(64)));
        litenpu_dev_addr_t dev_up = LITENPU_DEV_ADDR_INVALID;
        void *hdl_up = NULL;
        uint8_t rd[64];
        size_t i;

        for (i = 0u; i < sizeof(user_buf); ++i) {
            user_buf[i] = (uint8_t)(i ^ 0x5Au);
        }

        /* Discrete VRAM rejects with 0 ioctls */
        mc_reset();
        CHECK("userptr_discrete_vram_rejected_zero_ioctls",
              ext->mem_import_userptr(bctx_local, LITENPU_BO_INPUT, user_buf, 128u, 0u,
                                      &dev_up, &hdl_up) == LITENPU_ERR_UNSUPPORTED_OP &&
              g_mc.total == 0UL);

        /* Validation errors (0 ioctls) */
        CHECK("userptr_reject_unaligned",
              ext->mem_import_userptr(bctx_shared, LITENPU_BO_INPUT, user_buf + 8u, 128u, 0u,
                                      &dev_up, &hdl_up) == LITENPU_ERR_ALIGNMENT &&
              g_mc.total == 0UL);
        CHECK("userptr_reject_bad_flags",
              ext->mem_import_userptr(bctx_shared, LITENPU_BO_INPUT, user_buf, 128u, 1u,
                                      &dev_up, &hdl_up) == LITENPU_ERR_INVALID_ARG &&
              g_mc.total == 0UL);

        /* Shared memory with current kernel (no bo_import_userptr hook -> -EOPNOTSUPP) */
        g_mock_device_local = 0u;
        g_mock_userptr_supported = false;
        mc_reset();
        CHECK("userptr_shared_kernel_eopnotsupp",
              ext->mem_import_userptr(bctx_shared, LITENPU_BO_INPUT, user_buf, 128u, 0u,
                                      &dev_up, &hdl_up) == LITENPU_ERR_UNSUPPORTED_OP &&
              g_mc.bo_import_userptr == 1UL);

        /* Shared memory with older v3 kernel returning ENOTTY */
        g_force_req = NPU_IOC_BO_IMPORT_USERPTR;
        g_force_errno = ENOTTY;
        CHECK("userptr_shared_kernel_enotty",
              ext->mem_import_userptr(bctx_shared, LITENPU_BO_INPUT, user_buf, 128u, 0u,
                                      &dev_up, &hdl_up) == LITENPU_ERR_UNSUPPORTED_OP);

        /* Shared memory with D1.9-ready mock kernel: 0x19 + 0x18 BO_QUERY + 0 munmap on free */
        g_mock_userptr_supported = true;
        mc_reset();
        rc = ext->mem_import_userptr(bctx_shared, LITENPU_BO_OUTPUT, user_buf, 128u,
                                     LITENPU_BO_IMPORT_FLAG_WRITE, &dev_up, &hdl_up);
        CHECK("userptr_import_and_bo_query_ok",
              rc == LITENPU_OK &&
              hdl_up != NULL &&
              npu_dev_token_handle(dev_up) != 0u &&
              g_mc.bo_import_userptr == 1UL &&
              g_mc.bo_query == 1UL &&
              g_mc.mmap_calls == 0UL &&
              g_last_imp.abi_version == NPU_UAPI_ABI_VERSION &&
              g_last_imp.struct_size == 40u &&
              g_last_imp.flags == NPU_BO_USERPTR_FLAG_WRITE &&
              g_last_imp.usage == NPU_SPACE_OUTPUT &&
              g_last_query_in.abi_version == NPU_UAPI_ABI_VERSION &&
              g_last_query_in.struct_size == 64u &&
              g_last_query_in.flags == 0u);

        memset(rd, 0, sizeof(rd));
        CHECK("userptr_bo_read_ok",
              ext->mem_read(bctx_shared, hdl_up, 0u, rd, sizeof(rd)) == LITENPU_OK &&
              memcmp(rd, user_buf, sizeof(rd)) == 0);

        mc_reset();
        ext->mem_free_ex(bctx_shared, hdl_up, LITENPU_MEM_KIND_IMPORTED_USERPTR);
        CHECK("userptr_free_ex_destroy_zero_munmap",
              g_mc.bo_destroy == 1UL && g_mc.munmap_calls == 0UL &&
              g_mc.bo_live == 0UL && g_mc.mmap_live == 0UL);

        /* BO_QUERY failure / corruption rolls back via BO_DESTROY */
        g_force_req = NPU_IOC_BO_QUERY;
        g_force_errno = ENOTTY;
        mc_reset();
        CHECK("userptr_bo_query_enotty_rolls_back",
              ext->mem_import_userptr(bctx_shared, LITENPU_BO_INPUT, user_buf, 128u, 0u,
                                      &dev_up, &hdl_up) == LITENPU_ERR_UNSUPPORTED_OP &&
              g_mc.bo_destroy == 1UL && g_mc.bo_live == 0UL);

        for (i = 1u; i <= 3u; ++i) {
            g_mock_query_corrupt_mode = (int)i;
            mc_reset();
            rc = ext->mem_import_userptr(bctx_shared, LITENPU_BO_INPUT, user_buf, 128u, 0u,
                                         &dev_up, &hdl_up);
            CHECK("userptr_bo_query_corrupt_rolls_back",
                  rc == LITENPU_ERR_BAD_ABI && g_mc.bo_destroy == 1UL && g_mc.bo_live == 0UL);
        }
        g_mock_query_corrupt_mode = 0;
        g_mock_userptr_supported = false;
    }

    /* 9. Graph + canonical reloc/binding with DEVICE_ONLY + HOST_VISIBLE + rehash stress */
    {
        litenpu_hw_tile_desc_t desc;
        litenpu_cmd_graph_t cg;
        uint32_t gh = 0u;
        litenpu_mem_kind_t k_do, k_hv;
        litenpu_dev_addr_t d_do, d_hv;
        void *p_do = NULL, *p_hv = NULL, *h_do = NULL, *h_hv = NULL;
        litenpu_binding_table_t bt;
        litenpu_fence_t fence;
        void *many_hdls[80];
        size_t i;

        CHECK("alloc_do_for_graph",
              ext->mem_alloc_ex(bctx_local, 256u, 64u, LITENPU_BO_INPUT,
                                LITENPU_BO_FLAG_DEVICE_ONLY, &k_do, &d_do, &p_do, &h_do) == LITENPU_OK);
        CHECK("alloc_hv_for_graph",
              ext->mem_alloc_ex(bctx_local, 256u, 64u, LITENPU_BO_OUTPUT,
                                0u, &k_hv, &d_hv, &p_hv, &h_hv) == LITENPU_OK);

        memset(&desc, 0, sizeof(desc));
        memset(&cg, 0, sizeof(cg));
        cg.descs = &desc;
        cg.num_descs = 1u;
        CHECK("graph_create_v2_uapi_v4_ok",
              kops->graph_create(bctx_local, &cg, &gh) == LITENPU_OK &&
              gh != 0u && g_last_graph_ioc.abi_version == NPU_UAPI_ABI_VERSION);

        litenpu_binding_init(&bt);
        litenpu_binding_set_addr(&bt, NPU_SPACE_INPUT, d_do);
        litenpu_binding_set_addr(&bt, NPU_SPACE_OUTPUT, d_hv);
        CHECK("submit_binds_device_only_and_host_visible_zero_flags",
              kops->submit_graph_ext(bctx_local, gh, &bt, NULL, &fence) == LITENPU_OK &&
              g_last_submit_nbinds == 2u &&
              g_last_submit_binds[0].bo_handle == npu_dev_token_handle(d_do) &&
              g_last_submit_binds[0].flags == 0u &&
              g_last_submit_binds[1].bo_handle == npu_dev_token_handle(d_hv) &&
              g_last_submit_binds[1].flags == 0u);
        kops->graph_destroy(bctx_local, gh);

        /* Rehash stress (>64 slots) preserves h_do lookup */
        for (i = 0u; i < 80u; ++i) {
            litenpu_mem_kind_t kk;
            litenpu_dev_addr_t dd;
            void *pp = NULL;
            rc = ext->mem_alloc_ex(bctx_local, 64u, 64u, LITENPU_BO_ARENA,
                                   LITENPU_BO_FLAG_DEVICE_ONLY, &kk, &dd, &pp, &many_hdls[i]);
            assert(rc == LITENPU_OK && pp == NULL && many_hdls[i] != NULL);
        }
        {
            uint8_t pat[16];
            uint8_t got[16];
            memset(pat, 0x6Bu, sizeof(pat));
            memset(got, 0, sizeof(got));
            CHECK("rehash_preserves_early_mem_handle",
                  ext->mem_write(bctx_local, h_do, 0u, pat, sizeof(pat)) == LITENPU_OK &&
                  ext->mem_read(bctx_local, h_do, 0u, got, sizeof(got)) == LITENPU_OK &&
                  memcmp(pat, got, sizeof(pat)) == 0);
        }
        for (i = 0u; i < 80u; ++i) {
            ext->mem_free_ex(bctx_local, many_hdls[i], LITENPU_MEM_KIND_DEVICE_ONLY);
        }
        /* Keep h_do & h_hv live into close() to verify close() unmaps ONLY HOST_VISIBLE */
    }

    /* 10. Monitor / telemetry / hw_info (0x04) regression check */
    {
        litenpu_monitor_t *mon = NULL;
        litenpu_hw_info_t hwi;
        litenpu_monitor_snapshot_t snap;
        litenpu_core_caps_t ccaps;

        g_mock_device_local = 1u;
        g_mock_hw_info_legacy_enotty = false;
        CHECK("monitor_open_v4_ok", litenpu_monitor_open("npu://0", &mon) == LITENPU_OK && mon != NULL);
        CHECK("monitor_hw_info_v4_ok",
              litenpu_monitor_get_hw_info(mon, &hwi) == LITENPU_OK &&
              hwi.abi_version == LITENPU_HW_INFO_ABI_VERSION &&
              hwi.struct_size == 176u &&
              hwi.hw_config_id == 0x13572468u &&
              hwi.npu_clk_hz == 200000000ULL &&
              hwi.sys_clk_hz == 100000000ULL &&
              hwi.vram_bytes == (256ULL * 1024ULL * 1024ULL));
        CHECK("monitor_telemetry_v4_ok",
              litenpu_monitor_query(mon, &snap) == LITENPU_OK &&
              snap.num_cores == 2u &&
              snap.bus_type == LITENPU_MONITOR_BUS_PCI &&
              snap.h2c_bytes == 4096ULL &&
              snap.c2h_bytes == 2048ULL &&
              snap.cores[1].busy_cycles == 2222ULL);
        litenpu_monitor_close(mon);
        mon = NULL;

        /* Documented legacy 0x04 ENOTTY fallback still works for monitor */
        g_mock_hw_info_legacy_enotty = true;
        CHECK("monitor_open_legacy_0x04_fallback_ok",
              litenpu_monitor_open("npu://0", &mon) == LITENPU_OK && mon != NULL &&
              litenpu_monitor_get_hw_info(mon, &hwi) == LITENPU_OK &&
              hwi.info_flags == 0u && hwi.num_cores == 2u &&
              hwi.vram_bytes == (128ULL * 1024ULL * 1024ULL));
        litenpu_monitor_close(mon);
        g_mock_hw_info_legacy_enotty = false;

        CHECK("core_topology_hw_info_preserved",
              ops->get_core_topology(bctx_local, 0u, &ccaps) == LITENPU_OK &&
              ccaps.hw_config_id == 0x13572468u &&
              ccaps.npu_clk_hz == 200000000ULL &&
              ccaps.vram_bytes == (256ULL * 1024ULL * 1024ULL));
    }

    /* 11. Close both contexts: unmaps ONLY HOST_VISIBLE, destroys remaining BOs, 0 leaks */
    mc_reset();
    ops->close(bctx_local);
    CHECK("close_unmaps_only_host_visible_destroys_all",
          g_mc.munmap_calls == 1UL && g_mc.bo_destroy == 2UL &&
          g_mc.mmap_live == 0UL && g_mc.bo_live == 0UL);
    ops->close(bctx_shared);
    CHECK("final_zero_heap_leaks", g_live_blocks == 0UL && g_live_bytes == 0ULL);

    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
"""

_NON_SECTION_TU_BACKEND_C = r"""
#include "litenpu_runtime_config.h"
#undef LITENPU_CFG_USE_LINK_TIME_REGISTRY
#define LITENPU_CFG_USE_LINK_TIME_REGISTRY 0

#include "backend_npu_dev.c"
"""

_NON_SECTION_TU_MAIN_C = r"""
#include <stdio.h>

#include "litenpu_runtime_config.h"
#undef LITENPU_CFG_USE_LINK_TIME_REGISTRY
#define LITENPU_CFG_USE_LINK_TIME_REGISTRY 0

#include "litenpu_backend.h"
#include "litenpu_linux.h"

extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_npu_dev_mem_ext_ops(void);

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

LITENPU_STATIC_ASSERT(LITENPU_BACKEND_MEM_EXT_USE_SECTION == 0, d13_nosec_mode);

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_backend_mem_ext_ops_t *ext;

    if (ops == NULL) {
        return 1;
    }
    ext = litenpu_backend_mem_ext_lookup(ops);
    if (ext == NULL || ext != litenpu_backend_npu_dev_mem_ext_ops()) {
        return 2;
    }
    if (litenpu_backend_mem_ext_validate(ext) != ext) {
        return 3;
    }
    if (litenpu_backend_mem_ext_unregister_explicit(ops) != LITENPU_OK) {
        return 4;
    }
    if (litenpu_backend_mem_ext_lookup(ops) != NULL) {
        return 5;
    }
    if (litenpu_backend_mem_ext_register_explicit(ops, ext) != LITENPU_OK) {
        return 6;
    }
    if (litenpu_backend_mem_ext_lookup(ops) != ext) {
        return 7;
    }
    printf("PASS d13_non_section_explicit\n");
    return 0;
}
"""

_KERNEL_NPU_OPS_HARNESS_C = r"""
/* Host harness compiling REAL driver/kernel/core/npu_mem.c + npu_ops.c under ASAN+UBSAN. */
#include "npu_mem.c"
#include "npu_ops.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) { printf("PASS %s\n", name); } \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } \
} while (0)

int remap_pfn_range(struct vm_area_struct *v, unsigned long a, unsigned long p,
                    unsigned long s, unsigned long prot)
{
    (void)v; (void)a; (void)p; (void)s; (void)prot;
    return 0;
}
void npu_file_put(struct npu_file *nf)
{
    if (nf && --nf->refcount.refcount == 0) {
        free(nf);
    }
}
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{
    (void)nd; (void)core_id; (void)offset; (void)val;
    return false;
}

static int g_prep_calls;
static int g_finish_calls;

static int k_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
    (void)nd;
    bo->kvaddr = calloc(1, (size_t)bo->alloc_size);
    return bo->kvaddr ? 0 : -ENOMEM;
}

static void k_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
    (void)nd;
    free(bo->kvaddr);
    bo->kvaddr = NULL;
}

static int k_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
    (void)nd; (void)bo; (void)off; (void)len; (void)dir;
    g_prep_calls++;
    return 0;
}

static int k_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
    (void)nd; (void)bo; (void)off; (void)len; (void)dir;
    g_finish_calls++;
    return 0;
}

static int k_bo_write_from_user(struct npu_dev *nd, struct npu_bo *bo,
                                u64 bo_offset, const void __user *user_ptr, u64 size)
{
    (void)nd;
    memcpy((u8 *)bo->kvaddr + (size_t)bo_offset, user_ptr, (size_t)size);
    return 0;
}

static int k_bo_read_to_user(struct npu_dev *nd, struct npu_bo *bo,
                             u64 bo_offset, void __user *user_ptr, u64 size)
{
    (void)nd;
    memcpy(user_ptr, (const u8 *)bo->kvaddr + (size_t)bo_offset, (size_t)size);
    return 0;
}

static const struct npu_transport_ops g_tr_null = {
    .name            = "ktest-null",
    .bo_alloc        = k_bo_alloc,
    .bo_free         = k_bo_free,
    .prep_for_device = k_prep,
    .finish_for_cpu  = k_finish,
};

static const struct npu_transport_ops g_tr_rw = {
    .name               = "ktest-rw",
    .bo_alloc           = k_bo_alloc,
    .bo_free            = k_bo_free,
    .prep_for_device    = k_prep,
    .finish_for_cpu     = k_finish,
    .bo_write_from_user = k_bo_write_from_user,
    .bo_read_to_user    = k_bo_read_to_user,
};

int main(void)
{
    struct npu_dev nd;
    struct npu_file *nf;
    struct npu_ioc_bo_create c;
    struct npu_ioc_bo_map m;
    struct npu_ioc_bo_sync s;
    struct npu_ioc_bo_query q;
    struct npu_ioc_bo_rw rw;
    struct npu_ioc_bo_destroy d;
    u32 h_dev = 0u, h_host = 0u;
    u8 src[128], dst[128];
    size_t i;

    memset(&nd, 0, sizeof(nd));
    kref_init(&nd.refcount);
    mutex_init(&nd.obj_lock);
    mutex_init(&nd.pool_lock);
    INIT_LIST_HEAD(&nd.pool_blocks);
    INIT_LIST_HEAD(&nd.kmem_allocs);
    INIT_LIST_HEAD(&nd.file_list);
    idr_init(&nd.bo_idr);
    nd.transport = &g_tr_null;
    nd.mem_is_device_local = 1u;

    nf = (struct npu_file *)calloc(1, sizeof(*nf));
    kref_init(&nf->refcount);
    nf->nd = &nd;
    INIT_LIST_HEAD(&nf->file_node);
    INIT_LIST_HEAD(&nf->bo_list);
    INIT_LIST_HEAD(&nf->graph_list);
    INIT_LIST_HEAD(&nf->fence_list);

    /* 1. BO_CREATE strict mutual exclusion HOST_RW XOR DEVICE_ONLY */
    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY;
    CHECK("npu_ops_bo_create_both_flags_einval",
          npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY | NPU_BO_FLAG_RING_HINT;
    CHECK("npu_ops_bo_create_both_plus_ring_einval",
          npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = 0u;
    CHECK("npu_ops_bo_create_zero_flags_einval",
          npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = LITENPU_BO_FLAG_DEVICE_ONLY; /* raw public flag bit (1<<8) must be rejected */
    CHECK("npu_ops_bo_create_raw_public_flag_einval",
          npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    /* Valid DEVICE_ONLY and HOST_RW creations */
    memset(&c, 0, sizeof(c));
    c.size = sizeof(src);
    c.flags = NPU_BO_FLAG_DEVICE_ONLY;
    c.space_hint = NPU_SPACE_WEIGHTS;
    CHECK("npu_ops_bo_create_device_only_ok",
          npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == 0 && c.handle != 0u);
    h_dev = c.handle;

    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = NPU_BO_FLAG_HOST_RW;
    c.space_hint = NPU_SPACE_INPUT;
    CHECK("npu_ops_bo_create_host_rw_ok",
          npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == 0 && c.handle != 0u);
    h_host = c.handle;

    /* 2. BO_MAP rejects DEVICE_ONLY, accepts HOST_RW */
    memset(&m, 0, sizeof(m));
    m.handle = h_dev;
    CHECK("npu_ops_bo_map_device_only_einval",
          npu_ioctl_bo_map(nf, (unsigned long)&m) == -EINVAL);

    memset(&m, 0, sizeof(m));
    m.handle = h_host;
    CHECK("npu_ops_bo_map_host_rw_ok",
          npu_ioctl_bo_map(nf, (unsigned long)&m) == 0 && m.size == 4096u);

    /* 3. BO_SYNC on DEVICE_ONLY returns explicit -EOPNOTSUPP (no silent no-op!) */
    g_prep_calls = 0;
    g_finish_calls = 0;
    memset(&s, 0, sizeof(s));
    s.handle = h_dev;
    s.size = 64u;
    s.dir = NPU_BO_SYNC_TO_DEVICE;
    CHECK("npu_ops_bo_sync_device_only_to_eopnotsupp",
          npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == -EOPNOTSUPP && g_prep_calls == 0);

    s.dir = NPU_BO_SYNC_FROM_DEVICE;
    CHECK("npu_ops_bo_sync_device_only_from_eopnotsupp",
          npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == -EOPNOTSUPP && g_finish_calls == 0);

    s.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
    CHECK("npu_ops_bo_sync_device_only_both_eopnotsupp",
          npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == -EOPNOTSUPP);

    /* HOST_RW BO_SYNC still invokes prep/finish */
    memset(&s, 0, sizeof(s));
    s.handle = h_host;
    s.size = 128u;
    s.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
    CHECK("npu_ops_bo_sync_host_rw_ok",
          npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == 0 &&
          g_prep_calls == 1 && g_finish_calls == 1);

    /* 4. BO_QUERY reflects DEVICE_ONLY vs HOST_VISIBLE metadata */
    memset(&q, 0, sizeof(q));
    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.struct_size = (u32)sizeof(q);
    q.bo_handle = h_dev;
    CHECK("npu_ops_bo_query_device_only_ok",
          npu_ioctl_bo_query(nf, (unsigned long)&q) == 0 &&
          q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
          q.can_mmap == 0u && q.can_sync == 0u && q.size == sizeof(src));

    /* 5. BO_WRITE / BO_READ: NULL transport hooks -> -EOPNOTSUPP, wired hooks -> exact copy */
    for (i = 0u; i < sizeof(src); ++i) {
        src[i] = (u8)((i * 5u + 9u) & 0xFFu);
    }
    memset(&rw, 0, sizeof(rw));
    rw.abi_version = NPU_UAPI_ABI_VERSION;
    rw.struct_size = (u32)sizeof(rw);
    rw.bo_handle = h_dev;
    rw.bo_offset = 0u;
    rw.user_ptr = (u64)(uintptr_t)src;
    rw.size = sizeof(src);
    CHECK("npu_ops_bo_write_null_hook_eopnotsupp",
          npu_ioctl_bo_write(nf, (unsigned long)&rw) == -EOPNOTSUPP);
    CHECK("npu_ops_bo_read_null_hook_eopnotsupp",
          npu_ioctl_bo_read(nf, (unsigned long)&rw) == -EOPNOTSUPP);

    nd.transport = &g_tr_rw;
    CHECK("npu_ops_bo_write_wired_ok",
          npu_ioctl_bo_write(nf, (unsigned long)&rw) == 0);
    memset(dst, 0, sizeof(dst));
    rw.user_ptr = (u64)(uintptr_t)dst;
    CHECK("npu_ops_bo_read_wired_roundtrip_ok",
          npu_ioctl_bo_read(nf, (unsigned long)&rw) == 0 &&
          memcmp(src, dst, sizeof(src)) == 0);

    /* Cleanup */
    memset(&d, 0, sizeof(d));
    d.handle = h_dev;
    CHECK("npu_ops_bo_destroy_dev_ok", npu_ioctl_bo_destroy(nf, (unsigned long)&d) == 0);
    d.handle = h_host;
    CHECK("npu_ops_bo_destroy_host_ok", npu_ioctl_bo_destroy(nf, (unsigned long)&d) == 0);
    npu_mem_release_file(nf);
    npu_file_put(nf);
    idr_destroy(&nd.bo_idr);

    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
"""


class D13BackendNpuDevTest(unittest.TestCase):
    """Verify WP D1.3 `backend_npu_dev.c` flag mapping, `DEVICE_ONLY`, UAPI v4, and `mem_ext`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env(include_vivado=False)
        cls.env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        cls.env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        cls.cc = _find_cc_argv(cls.env)
        if not cls.cc:
            raise unittest.SkipTest("host C compiler ($CC / gcc) unavailable")
        cls.nm = shutil.which(os.environ.get("NM", "nm"), path=cls.env.get("PATH"))

        cls.work = get_build_dir("verify", "test_d1_3_backend_npu_dev")
        shutil.rmtree(cls.work, ignore_errors=True)
        cls.work.mkdir(parents=True, exist_ok=True)

        cls.inc_dir = Path(get_driver_include_dir())
        cls.int_dir = Path(get_driver_internal_include_dir())
        cls.com_dir = Path(get_driver_common_dir())
        cls.bak_dir = Path(get_driver_backends_dir())
        cls.kdir = _REPO_ROOT / "driver" / "kernel"

        cls.inc_flags = [
            f"-I{cls.inc_dir}",
            f"-I{cls.int_dir}",
            f"-I{cls.kdir / 'include'}",
            f"-I{cls.com_dir}",
            f"-I{cls.bak_dir}",
        ]

    def _run(self, cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _sanitizer_flags(self) -> list[str]:
        probe = self.work / "san_probe.c"
        exe = self.work / "san_probe"
        probe.write_text("int main(void){return 0;}\n", encoding="utf-8")
        flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
        r = self._run(self.cc + flags + [str(probe), "-o", str(exe)])
        if r.returncode != 0:
            self.skipTest("compiler lacks -fsanitize=address,undefined")
        return flags

    def test_01_backend_npu_dev_mem_ext_flag_map_device_only_rw_query_asan(self) -> None:
        probe_dir = self.work / "backend_shim"
        probe_dir.mkdir(parents=True, exist_ok=True)
        harness_c = probe_dir / "d13_backend_harness.c"
        harness_bin = probe_dir / "d13_backend_harness"
        harness_c.write_text(_BACKEND_D13_HARNESS_C, encoding="utf-8")

        san = self._sanitizer_flags()
        comp = self._run(
            self.cc
            + [
                "-std=gnu99",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                *san,
                "-pthread",
                *self.inc_flags,
                str(harness_c),
                str(self.com_dir / "litenpu_reloc_binding.c"),
                "-o",
                str(harness_bin),
            ]
        )
        self.assertEqual(comp.returncode, 0, f"backend harness compile failed:\n{comp.stderr}")

        run = self._run([str(harness_bin)])
        self.assertEqual(
            run.returncode,
            0,
            f"backend harness failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("RESULT OK", run.stdout)
        self.assertNotIn("FAIL ", run.stdout)
        for check in (
            "ops_and_kops_v1_present",
            "mem_ext_section_discovered",
            "open_rejects_uapi_v3_bad_abi",
            "monitor_open_rejects_uapi_v3_bad_abi",
            "open_query_device_enotty_unsupported",
            "map_flags_zero_to_host_rw",
            "map_flags_device_only_exact",
            "map_flags_reject_raw_uapi_host_rw",
            "map_flags_reject_raw_uapi_dev_only",
            "get_alloc_caps_discrete_ok",
            "get_alloc_caps_shared_ok",
            "device_only_alloc_ok_no_map_no_mmap",
            "device_only_sync_to_dev_unsupported",
            "device_only_sync_from_dev_unsupported",
            "device_only_sync_zero_size_unsupported",
            "device_only_bo_write_exact_48b",
            "device_only_bo_read_exact_48b_roundtrip",
            "device_only_bo_write_unaligned_partial",
            "device_only_bo_read_unaligned_verify",
            "device_only_bo_rw_single_tail_byte",
            "bo_rw_errno_mapping_complete",
            "device_only_free_destroy_zero_munmap",
            "stale_handle_rejected_even_after_kernel_handle_reuse",
            "host_visible_alloc_ex_ok",
            "host_visible_sync_kernel_eopnotsupp",
            "host_visible_sync_kernel_enotty",
            "host_visible_free_ex_unmaps_and_destroys",
            "userptr_discrete_vram_rejected_zero_ioctls",
            "userptr_shared_kernel_eopnotsupp",
            "userptr_shared_kernel_enotty",
            "userptr_import_and_bo_query_ok",
            "userptr_free_ex_destroy_zero_munmap",
            "userptr_bo_query_enotty_rolls_back",
            "userptr_bo_query_corrupt_rolls_back",
            "submit_binds_device_only_and_host_visible_zero_flags",
            "rehash_preserves_early_mem_handle",
            "monitor_open_v4_ok",
            "monitor_hw_info_v4_ok",
            "monitor_telemetry_v4_ok",
            "monitor_open_legacy_0x04_fallback_ok",
            "core_topology_hw_info_preserved",
            "close_unmaps_only_host_visible_destroys_all",
            "final_zero_heap_leaks",
        ):
            with self.subTest(check=check):
                self.assertIn(f"PASS {check}", run.stdout)

    def test_02_non_section_explicit_registration_zero_section_symbols(self) -> None:
        probe_dir = self.work / "non_section"
        probe_dir.mkdir(parents=True, exist_ok=True)
        tu_backend = probe_dir / "tu_backend_nosec.c"
        tu_main = probe_dir / "tu_main_nosec.c"
        obj_backend = probe_dir / "tu_backend_nosec.o"
        obj_main = probe_dir / "tu_main_nosec.o"
        obj_reloc = probe_dir / "litenpu_reloc_binding.o"
        bin_path = probe_dir / "d13_nosec_probe"

        tu_backend.write_text(_NON_SECTION_TU_BACKEND_C, encoding="utf-8")
        tu_main.write_text(_NON_SECTION_TU_MAIN_C, encoding="utf-8")

        for src, obj in (
            (tu_backend, obj_backend),
            (tu_main, obj_main),
            (self.com_dir / "litenpu_reloc_binding.c", obj_reloc),
        ):
            comp = self._run(
                self.cc
                + [
                    "-std=gnu99",
                    "-O1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    *self.inc_flags,
                    "-c",
                    str(src),
                    "-o",
                    str(obj),
                ]
            )
            self.assertEqual(comp.returncode, 0, f"non-section compile failed ({src.name}):\n{comp.stderr}")

        if self.nm is not None:
            nm_proc = self._run([self.nm, str(obj_backend)])
            self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
            self.assertNotIn("__start_litenpu_reg_backend_mem_ext", nm_proc.stdout)
            self.assertNotIn("__stop_litenpu_reg_backend_mem_ext", nm_proc.stdout)
            self.assertNotIn("g_litenpu_npu_dev_mem_ext_registration", nm_proc.stdout)

        link = self._run(
            self.cc + ["-pthread", str(obj_backend), str(obj_main), str(obj_reloc), "-o", str(bin_path)]
        )
        self.assertEqual(link.returncode, 0, f"non-section link failed:\n{link.stderr}")

        run = self._run([str(bin_path)])
        self.assertEqual(run.returncode, 0, f"non-section run failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS d13_non_section_explicit", run.stdout)

    def test_03_real_kernel_npu_ops_bo_create_xor_and_sync_eopnotsupp_asan(self) -> None:
        probe_dir = self.work / "kernel_ops"
        shim = probe_dir / "shim"
        (shim / "linux").mkdir(parents=True, exist_ok=True)
        (shim / "kshim.h").write_text(kgu.KSHIM_H, encoding="utf-8")
        for name in kgu.SHIM_HEADERS:
            (shim / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n', encoding="utf-8")
        for name in ("errno", "limits"):
            (shim / "linux" / f"{name}.h").write_text(
                f'#include_next <linux/{name}.h>\n#include "../kshim.h"\n',
                encoding="utf-8",
            )

        harness_c = probe_dir / "d13_npu_ops_harness.c"
        harness_bin = probe_dir / "d13_npu_ops_harness"
        harness_c.write_text(_KERNEL_NPU_OPS_HARNESS_C, encoding="utf-8")

        san = self._sanitizer_flags()
        kflags = [
            "-D__KERNEL__",
            "-DLITENPU_FREESTANDING=1",
            "-DLITENPU_DEFAULT_MAX_DEVICES=1",
            f"-I{shim}",
            f"-I{self.kdir}",
            f"-I{self.kdir / 'include'}",
            f"-I{self.kdir / 'core'}",
            f"-I{self.int_dir}",
            f"-I{self.com_dir}",
        ]
        comp = self._run(
            self.cc
            + [
                "-g",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Wno-unused-parameter",
                "-Wno-format",
                *san,
                *kflags,
                str(harness_c),
                "-o",
                str(harness_bin),
            ]
        )
        self.assertEqual(comp.returncode, 0, f"kernel npu_ops compile failed:\n{comp.stderr}")

        run = self._run([str(harness_bin)])
        self.assertEqual(
            run.returncode,
            0,
            f"kernel npu_ops harness failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("RESULT OK", run.stdout)
        self.assertNotIn("FAIL ", run.stdout)
        for check in (
            "npu_ops_bo_create_both_flags_einval",
            "npu_ops_bo_create_both_plus_ring_einval",
            "npu_ops_bo_create_zero_flags_einval",
            "npu_ops_bo_create_raw_public_flag_einval",
            "npu_ops_bo_create_device_only_ok",
            "npu_ops_bo_create_host_rw_ok",
            "npu_ops_bo_map_device_only_einval",
            "npu_ops_bo_map_host_rw_ok",
            "npu_ops_bo_sync_device_only_to_eopnotsupp",
            "npu_ops_bo_sync_device_only_from_eopnotsupp",
            "npu_ops_bo_sync_device_only_both_eopnotsupp",
            "npu_ops_bo_sync_host_rw_ok",
            "npu_ops_bo_query_device_only_ok",
            "npu_ops_bo_write_null_hook_eopnotsupp",
            "npu_ops_bo_read_null_hook_eopnotsupp",
            "npu_ops_bo_write_wired_ok",
            "npu_ops_bo_read_wired_roundtrip_ok",
        ):
            with self.subTest(check=check):
                self.assertIn(f"PASS {check}", run.stdout)


if __name__ == "__main__":
    unittest.main()
