#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2 monitor public API tests.

Host-only verification (no board or kernel-module access):
  * strict C99 / C++17 self-contained compile of `litenpu_monitor.h` and
    include-via-`litenpu.h`, constant/layout static asserts, RV32 compile check;
  * public `LITENPU_API` declarations, export version script entries, and
    built `liblitenpu.so` dynamic symbol visibility;
  * real `driver/backends/backend_npu_dev.c` compiled against a mocked
    open/close/ioctl/fstat/realpath shim and a temporary sysfs fixture under
    the repository build directory, exercising device enumeration, URI/open
    fallback, sysfs rdev/BDF/link enrichment, telemetry translation and error
    mapping, and per-TGID client aggregation/sorting/short-write/allocation
    failure paths under ASAN+UBSAN.

All generated artifacts stay under the repository build directory.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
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

_MONITOR_SYMBOLS = (
    "litenpu_monitor_list_devices",
    "litenpu_monitor_open",
    "litenpu_monitor_close",
    "litenpu_monitor_get_info",
    "litenpu_monitor_get_hw_info",
    "litenpu_monitor_query",
    "litenpu_monitor_query_clients",
)

# Layout contract asserted for both C99/C++17 and RV32 (pointer-free public structs).
_MONITOR_SIZES = {
    "litenpu_monitor_device_desc_t": 80,
    "litenpu_monitor_info_t": 168,
    "litenpu_monitor_core_t": 56,
    "litenpu_monitor_snapshot_t": 544,
    "litenpu_monitor_client_t": 200,
    "litenpu_hw_info_t": 176,
}

_MONITOR_OFFSETS = {
    "litenpu_monitor_device_desc_t": {
        "uri": 0, "sysfs_name": 32, "pci_bdf": 48,
        "dev_index": 64, "bus_type": 68, "reserved": 72,
    },
    "litenpu_monitor_info_t": {
        "uri": 0, "name": 32, "pci_bdf": 64, "bus_type": 80,
        "dev_index": 84, "num_cores": 88, "tile_m": 92, "tile_n": 96,
        "tile_k": 100, "simd_k": 104, "lanes_n": 108, "dma_bytes": 112,
        "feature_mask": 116, "feature_mask_any": 120, "dtype_mask": 124,
        "mem_is_device_local": 128, "pci_link_speed_mts": 132,
        "pci_link_width": 136, "pci_max_link_speed_mts": 140,
        "pci_max_link_width": 144, "mem_total_bytes": 152,
        "onchip_total_bytes": 160,
    },
    "litenpu_monitor_core_t": {
        "busy_cycles": 0, "stall_cycles": 8, "completed_jobs": 16,
        "active_jobs": 24, "in_flight_descs": 28, "queued_descs": 32,
        "watchdog_resets": 36, "reset_epoch": 40, "reserved": 44,
    },
    "litenpu_monitor_snapshot_t": {
        "timestamp_ns": 0, "num_cores": 8, "bus_type": 12,
        "mem_total_bytes": 16, "mem_free_bytes": 24, "mem_used_bytes": 32,
        "h2c_bytes": 40, "c2h_bytes": 48, "submitted_jobs": 56,
        "completed_jobs": 64, "failed_jobs": 72, "active_jobs": 80,
        "peak_qdepth": 84, "watchdog_resets": 88, "reserved": 92,
        "cores": 96,
    },
    "litenpu_monitor_client_t": {
        "pid": 0, "open_fds": 4, "comm": 8, "active_jobs": 24,
        "reserved0": 28, "memory_bytes": 32, "bo_count": 40,
        "submitted_jobs": 48, "completed_jobs": 56, "failed_jobs": 64,
        "per_core_busy_cycles": 72, "per_core_active_jobs": 136,
        "reserved1": 168,
    },
    "litenpu_hw_info_t": {
        "abi_version": 0, "struct_size": 4, "info_flags": 8,
        "num_cores": 12, "hw_abi_version": 16, "drv_version": 20,
        "tile_m": 24, "tile_n": 28, "tile_k": 32, "simd_k": 36,
        "lanes_n": 40, "dma_bytes": 44, "feature_mask": 48,
        "feature_mask_any": 52, "dtype_mask": 56, "cmdq_fifo_depth": 60,
        "max_ring_order": 64, "mem_is_device_local": 68,
        "phys_addr_bits": 72, "hw_config_id": 76, "reserved0": 80,
        "sys_clk_hz": 88, "npu_clk_hz": 96, "vram_bytes": 104,
        "onchip_per_core_bytes": 112, "onchip_total_bytes": 120,
        "mem_total_bytes": 128, "reserved": 136,
    },
}


def _find_tool(env_var: str, *names: str) -> str | None:
    candidate = os.environ.get(env_var, "").strip()
    if candidate:
        resolved = shutil.which(candidate)
        return resolved or candidate
    for name in names:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def _tool_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


def _find_gcc() -> str | None:
    return _find_tool("CC", "gcc", "cc", "clang")


def _find_cxx() -> str | None:
    return _find_tool("CXX", "g++", "c++", "clang++")


def _header_assert_lines(*, include_via_public: bool) -> str:
    lines = []
    if include_via_public:
        lines.append('#include "litenpu.h"')
    else:
        lines.append('#include "litenpu_monitor.h"')
    lines.append("#include <stddef.h>")
    asserts = [
        "LITENPU_MONITOR_MAX_DEVICES == 16u",
        "LITENPU_MONITOR_MAX_CORES == 8u",
        "(int)LITENPU_MONITOR_BUS_UNKNOWN == 0",
        "(int)LITENPU_MONITOR_BUS_PCI == 1",
        "(int)LITENPU_MONITOR_BUS_PLATFORM == 2",
        "LITENPU_HW_INFO_ABI_VERSION == 1u",
        "LITENPU_HW_INFO_FLAG_CLOCKS_VALID == (1u << 0)",
        "LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY == (1u << 1)",
        "LITENPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC == (1u << 2)",
        "LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID == (1u << 3)",
    ]
    if include_via_public:
        asserts.append("LITENPU_MONITOR_MAX_CORES == LITENPU_MAX_CORES")
    for name, size in sorted(_MONITOR_SIZES.items()):
        asserts.append(f"sizeof({name}) == {size}u")
    for name, fields in sorted(_MONITOR_OFFSETS.items()):
        for field, off in fields.items():
            asserts.append(f"offsetof({name}, {field}) == {off}u")
    for idx, cond in enumerate(asserts):
        lines.append(f"typedef char litenpu_mon_assert_{idx}[({cond}) ? 1 : -1];")
    lines.append(
        "int litenpu_monitor_header_probe(void)\n"
        "{\n"
        "    int (*list_fn)(litenpu_monitor_device_desc_t *, uint32_t, uint32_t *) =\n"
        "        litenpu_monitor_list_devices;\n"
        "    int (*open_fn)(const char *, litenpu_monitor_t **) = litenpu_monitor_open;\n"
        "    void (*close_fn)(litenpu_monitor_t *) = litenpu_monitor_close;\n"
        "    int (*info_fn)(litenpu_monitor_t *, litenpu_monitor_info_t *) =\n"
        "        litenpu_monitor_get_info;\n"
        "    int (*hw_info_fn)(litenpu_monitor_t *, litenpu_hw_info_t *) =\n"
        "        litenpu_monitor_get_hw_info;\n"
        "    int (*query_fn)(litenpu_monitor_t *, litenpu_monitor_snapshot_t *) =\n"
        "        litenpu_monitor_query;\n"
        "    int (*clients_fn)(litenpu_monitor_t *, litenpu_monitor_client_t *,\n"
        "                      uint32_t, uint32_t *) = litenpu_monitor_query_clients;\n"
        "    return (list_fn != NULL && open_fn != NULL && close_fn != NULL &&\n"
        "            info_fn != NULL && hw_info_fn != NULL && query_fn != NULL &&\n"
        "            clients_fn != NULL) ? 0 : 1;\n"
        "}\n"
    )
    return "\n".join(lines) + "\n"


MONITOR_HOST_HARNESS_C = r'''/* Host harness: real backend_npu_dev.c monitor API against mocked syscalls/sysfs. */
#include <assert.h>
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
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_monitor.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) { printf("PASS %s\n", name); } \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } \
} while (0)

/* ---------------- Backend allocation tracking (injection + leak checks) ---------------- */
typedef struct {
    size_t   size;
    uint64_t magic;
} test_hdr_t;
#define TEST_HDR_MAGIC 0x4d4f4e4850414745ULL

static unsigned long g_alloc_attempts;
static unsigned long g_alloc_calls;
static unsigned long g_free_calls;
static unsigned long g_live_blocks;
static unsigned long long g_live_bytes;
static unsigned long g_fail_at;

static void *h_alloc(size_t n, bool zero)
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
    g_alloc_calls++;
    g_live_blocks++;
    g_live_bytes += n;
    return (void *)(h + 1);
}

static void *h_malloc(size_t n)
{
    return h_alloc(n, false);
}

static void *h_calloc(size_t n, size_t s)
{
    if (s != 0u && n > SIZE_MAX / s) {
        return NULL;
    }
    return h_alloc(n * s, true);
}

static void *h_realloc(void *p, size_t n)
{
    test_hdr_t *h;
    test_hdr_t *nh;
    size_t old;

    if (p == NULL) {
        return h_malloc(n);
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
    g_alloc_calls++;
    return (void *)(nh + 1);
}

static void h_free(void *p)
{
    test_hdr_t *h;
    if (p == NULL) {
        return;
    }
    h = ((test_hdr_t *)p) - 1;
    assert(h->magic == TEST_HDR_MAGIC);
    h->magic = 0ULL;
    g_free_calls++;
    g_live_blocks--;
    g_live_bytes -= h->size;
    free(h);
}

static void alloc_reset_ops(void)
{
    g_alloc_attempts = 0UL;
    g_alloc_calls = 0UL;
    g_free_calls = 0UL;
    g_fail_at = 0UL;
}

static char *mock_realpath(const char *path, char *resolved)
{
    char buf[4096];
    char *r;
    char *out;
    size_t len;

    if (resolved != NULL) {
        return realpath(path, resolved);
    }
    r = realpath(path, buf);
    if (r == NULL) {
        return NULL;
    }
    len = strlen(r) + 1u;
    out = (char *)h_malloc(len);
    if (out == NULL) {
        errno = ENOMEM;
        return NULL;
    }
    memcpy(out, r, len);
    return out;
}

/* ---------------- Mock syscalls: open/close/ioctl/fstat ---------------- */
#define MOCK_FD_BASE 700
#define MOCK_FD_COUNT 32
#define MOCK_OPEN_HISTORY 16
#define MOCK_MAX_CLIENT_RECS 1025u

static bool path_is_rel(const char *path, const char *rel)
{
    return path != NULL && path[0] == '/' && strcmp(path + 1, rel) == 0;
}

static char g_open_history[MOCK_OPEN_HISTORY][64];
static int g_open_history_n;
static unsigned long g_open_calls;
static unsigned long g_close_calls;
static int g_open_force_errno;
static int g_open_fail_npu_errno;
static int g_open_fail_npu0_errno;
static int g_open_fail_npu1_errno;
static bool g_fstat_fail;
static dev_t g_rdev_by_fd[MOCK_FD_COUNT];
static bool g_rdev_valid[MOCK_FD_COUNT];
static bool g_npu_rdev_override_set;
static dev_t g_npu_rdev_override;

static int mock_open(const char *path, int flags, ...)
{
    int idx = -1;
    int fail_err = 0;
    dev_t rdev = 0;

    (void)flags;
    g_open_calls++;
    if (g_open_history_n < MOCK_OPEN_HISTORY) {
        snprintf(g_open_history[g_open_history_n++], sizeof(g_open_history[0]),
                 "%s", path != NULL ? path : "");
    }
    if (g_open_force_errno != 0) {
        int e = g_open_force_errno;
        g_open_force_errno = 0;
        errno = e;
        return -1;
    }
    if (path_is_rel(path, "dev/npu")) {
        idx = 0;
        fail_err = g_open_fail_npu_errno;
        rdev = g_npu_rdev_override_set ? g_npu_rdev_override : makedev(242, 0);
    } else if (path_is_rel(path, "dev/npu0")) {
        idx = 1;
        fail_err = g_open_fail_npu0_errno;
        rdev = makedev(242, 0);
    } else if (path_is_rel(path, "dev/npu1")) {
        idx = 2;
        fail_err = g_open_fail_npu1_errno;
        rdev = makedev(244, 1);
    } else if (path_is_rel(path, "dev/npu2")) {
        idx = 3;
        rdev = makedev(243, 1);
    } else if (path_is_rel(path, "dev/monnode")) {
        idx = 4;
        rdev = makedev(250, 1);
    } else {
        errno = ENOENT;
        return -1;
    }
    if (fail_err != 0) {
        errno = fail_err;
        return -1;
    }
    g_rdev_by_fd[idx] = rdev;
    g_rdev_valid[idx] = true;
    return MOCK_FD_BASE + idx;
}

static int mock_close(int fd)
{
    int idx = fd - MOCK_FD_BASE;
    g_close_calls++;
    if (idx >= 0 && idx < MOCK_FD_COUNT) {
        g_rdev_valid[idx] = false;
    }
    return 0;
}

static int mock_fstat(int fd, struct stat *st)
{
    int idx;
    if (g_fstat_fail) {
        errno = EIO;
        return -1;
    }
    idx = fd - MOCK_FD_BASE;
    if (st == NULL || idx < 0 || idx >= MOCK_FD_COUNT || !g_rdev_valid[idx]) {
        errno = EBADF;
        return -1;
    }
    memset(st, 0, sizeof(*st));
    st->st_mode = (mode_t)S_IFCHR;
    st->st_rdev = g_rdev_by_fd[idx];
    return 0;
}

/* Mock device / telemetry / hw-info / clients state. */
static struct npu_ioc_device_info g_dev_info;
static int g_dev_info_force_errno;
static unsigned long g_query_device_calls;

static struct npu_ioc_hw_info g_hw_info;
static int g_hw_info_force_errno;
static unsigned long g_query_hw_info_calls;

static struct npu_ioc_telemetry g_telem;
static int g_telem_force_errno;
static unsigned long g_telem_calls;
static uint32_t g_telem_in_abi;
static uint32_t g_telem_in_size;

static struct npu_ioc_client_telemetry g_client_recs[MOCK_MAX_CLIENT_RECS];
static uint32_t g_client_rec_count;
static uint32_t g_client_total;
static uint32_t g_client_second_total;
static int g_client_force_errno;
static int g_client_force_errno2;
static unsigned long g_client_calls;
static uint32_t g_last_clients_max;
static uint64_t g_last_clients_ptr;
static uint32_t g_last_clients_abi;
static uint32_t g_last_clients_size;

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
        g_query_device_calls++;
        if (g_dev_info_force_errno != 0) {
            int e = g_dev_info_force_errno;
            g_dev_info_force_errno = 0;
            errno = e;
            return -1;
        }
        *info = g_dev_info;
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        struct npu_ioc_hw_info *hi = (struct npu_ioc_hw_info *)arg;
        g_query_hw_info_calls++;
        if (hi->abi_version != NPU_UAPI_ABI_VERSION ||
            hi->struct_size != (uint32_t)sizeof(*hi)) {
            errno = EINVAL;
            return -1;
        }
        if (g_hw_info_force_errno != 0) {
            int e = g_hw_info_force_errno;
            g_hw_info_force_errno = 0;
            errno = e;
            return -1;
        }
        *hi = g_hw_info;
        return 0;
    }
    if (req == NPU_IOC_QUERY_TELEMETRY) {
        struct npu_ioc_telemetry *t = (struct npu_ioc_telemetry *)arg;
        g_telem_calls++;
        g_telem_in_abi = t->abi_version;
        g_telem_in_size = t->struct_size;
        if (g_telem_force_errno != 0) {
            int e = g_telem_force_errno;
            g_telem_force_errno = 0;
            errno = e;
            return -1;
        }
        *t = g_telem;
        return 0;
    }
    if (req == NPU_IOC_QUERY_CLIENTS) {
        struct npu_ioc_clients_query *q = (struct npu_ioc_clients_query *)arg;
        g_client_calls++;
        g_last_clients_max = q->max_clients;
        g_last_clients_ptr = q->clients_ptr;
        g_last_clients_abi = q->abi_version;
        g_last_clients_size = q->struct_size;
        if (q->abi_version != NPU_UAPI_ABI_VERSION ||
            q->struct_size != (uint32_t)sizeof(*q) ||
            q->max_clients > NPU_UAPI_MAX_CLIENTS) {
            errno = EINVAL;
            return -1;
        }
        if (q->max_clients == 0u) {
            if (q->clients_ptr != 0ULL) {
                errno = EINVAL;
                return -1;
            }
            if (g_client_force_errno != 0) {
                int e = g_client_force_errno;
                g_client_force_errno = 0;
                errno = e;
                return -1;
            }
            q->num_clients = g_client_total;
            return 0;
        }
        if (q->clients_ptr == 0ULL) {
            errno = EINVAL;
            return -1;
        }
        if (g_client_force_errno2 != 0) {
            int e = g_client_force_errno2;
            g_client_force_errno2 = 0;
            errno = e;
            return -1;
        }
        {
            uint32_t ncopy = q->max_clients < g_client_rec_count
                ? q->max_clients : g_client_rec_count;
            if (ncopy > 0u) {
                memcpy((void *)(uintptr_t)q->clients_ptr, g_client_recs,
                       (size_t)ncopy * sizeof(g_client_recs[0]));
            }
            q->num_clients = (g_client_second_total != 0u)
                ? g_client_second_total : g_client_total;
        }
        return 0;
    }
    errno = EINVAL;
    return -1;
}

#define open     mock_open
#define close    mock_close
#define ioctl    mock_ioctl
#define fstat    mock_fstat
#define realpath mock_realpath
#define malloc   h_malloc
#define calloc   h_calloc
#define realloc  h_realloc
#define free     h_free

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef fstat
#undef realpath
#undef malloc
#undef calloc
#undef realloc
#undef free

/* ---------------- Fixture setup / test helpers ---------------- */
static void init_dev_info(void)
{
    memset(&g_dev_info, 0, sizeof(g_dev_info));
    g_dev_info.abi_version = NPU_UAPI_ABI_VERSION;
    g_dev_info.drv_version = 0x00040000u;
    g_dev_info.hw_abi_version = 3u;
    g_dev_info.num_cores = 2u;
    g_dev_info.tile_m = 32u;
    g_dev_info.tile_n = 32u;
    g_dev_info.tile_k = 32u;
    g_dev_info.simd_k = 16u;
    g_dev_info.lanes_n = 16u;
    g_dev_info.dma_bytes = 32u;
    g_dev_info.feature_mask = 0xFu;
    g_dev_info.feature_mask_any = 0xFu;
    g_dev_info.dtype_mask = 0x66u;
    g_dev_info.mem_is_device_local = 1u;
    g_dev_info.phys_addr_bits = 48u;
    g_dev_info.mem_total_bytes = 2147483648ULL;
    g_dev_info.mem_free_bytes = 1073741824ULL;
    g_dev_info.onchip_total_bytes = 262144ULL;
    snprintf(g_dev_info.name, sizeof(g_dev_info.name), "%s", "mock-npu-mon");

    memset(&g_hw_info, 0, sizeof(g_hw_info));
    g_hw_info.abi_version = NPU_UAPI_ABI_VERSION;
    g_hw_info.struct_size = (uint32_t)sizeof(g_hw_info);
    g_hw_info.info_flags = NPU_HW_INFO_FLAG_CLOCKS_VALID |
                           NPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY |
                           NPU_HW_INFO_FLAG_CONFIG_ID_VALID;
    g_hw_info.num_cores = 2u;
    g_hw_info.hw_abi_version = 3u;
    g_hw_info.drv_version = 0x00040000u;
    g_hw_info.tile_m = 32u;
    g_hw_info.tile_n = 32u;
    g_hw_info.tile_k = 32u;
    g_hw_info.simd_k = 16u;
    g_hw_info.lanes_n = 16u;
    g_hw_info.dma_bytes = 32u;
    g_hw_info.feature_mask = 0xFu;
    g_hw_info.feature_mask_any = 0xFu;
    g_hw_info.dtype_mask = 0x66u;
    g_hw_info.cmdq_fifo_depth = 48u;
    g_hw_info.max_ring_order = 14u;
    g_hw_info.mem_is_device_local = 1u;
    g_hw_info.phys_addr_bits = 48u;
    g_hw_info.hw_config_id = 0x5A5A1234u;
    g_hw_info.sys_clk_hz = 100000000ULL;
    g_hw_info.npu_clk_hz = 150000000ULL;
    g_hw_info.vram_bytes = 2147483648ULL;
    g_hw_info.onchip_per_core_bytes = 131072ULL;
    g_hw_info.onchip_total_bytes = 262144ULL;
    g_hw_info.mem_total_bytes = 2147483648ULL;
}

static void init_telem(uint32_t variant)
{
    memset(&g_telem, 0, sizeof(g_telem));
    g_telem.abi_version = NPU_UAPI_ABI_VERSION;
    g_telem.struct_size = (uint32_t)sizeof(g_telem);
    g_telem.timestamp_ns = 123456789ULL + variant;
    g_telem.num_cores = 2u;
    g_telem.bus_type = NPU_BUS_TYPE_PCI;
    g_telem.mem_total_bytes = 1000ULL;
    g_telem.mem_free_bytes = 400ULL;
    g_telem.h2c_bytes = 11ULL;
    g_telem.c2h_bytes = 22ULL;
    g_telem.submitted_jobs = 33ULL;
    g_telem.completed_jobs = 30ULL;
    g_telem.failed_jobs = 3ULL;
    g_telem.active_jobs = 2u;
    g_telem.peak_qdepth = 7u;
    g_telem.watchdog_resets = 1u;
    g_telem.cores[0].busy_cycles = 100ULL;
    g_telem.cores[0].stall_cycles = 20ULL;
    g_telem.cores[0].completed_jobs = 50ULL;
    g_telem.cores[0].active_jobs = 1u;
    g_telem.cores[0].in_flight_descs = 4u;
    g_telem.cores[0].queued_descs = 5u;
    g_telem.cores[0].watchdog_resets = 6u;
    g_telem.cores[0].reset_epoch = 7u;
    g_telem.cores[1].busy_cycles = 200ULL;
    g_telem.cores[1].stall_cycles = 40ULL;
    g_telem.cores[1].completed_jobs = 60ULL;
    g_telem.cores[1].active_jobs = 2u;
    g_telem.cores[1].in_flight_descs = 14u;
    g_telem.cores[1].queued_descs = 15u;
    g_telem.cores[1].watchdog_resets = 16u;
    g_telem.cores[1].reset_epoch = 17u;
    g_telem.cores[2].busy_cycles = 0xDEADBEEFULL;
}

static void reset_mocks(void)
{
    memset(g_open_history, 0, sizeof(g_open_history));
    g_open_history_n = 0;
    g_open_calls = 0UL;
    g_close_calls = 0UL;
    g_open_force_errno = 0;
    g_open_fail_npu_errno = 0;
    g_open_fail_npu0_errno = 0;
    g_open_fail_npu1_errno = 0;
    g_fstat_fail = false;
    memset(g_rdev_by_fd, 0, sizeof(g_rdev_by_fd));
    memset(g_rdev_valid, 0, sizeof(g_rdev_valid));
    g_npu_rdev_override_set = false;
    g_npu_rdev_override = 0;
    g_dev_info_force_errno = 0;
    g_query_device_calls = 0UL;
    g_hw_info_force_errno = 0;
    g_query_hw_info_calls = 0UL;
    g_telem_force_errno = 0;
    g_telem_calls = 0UL;
    g_telem_in_abi = 0u;
    g_telem_in_size = 0u;
    g_client_rec_count = 0u;
    g_client_total = 0u;
    g_client_second_total = 0u;
    g_client_force_errno = 0;
    g_client_force_errno2 = 0;
    g_client_calls = 0UL;
    g_last_clients_max = 0u;
    g_last_clients_ptr = 0ULL;
    g_last_clients_abi = 0u;
    g_last_clients_size = 0u;
    memset(g_client_recs, 0, sizeof(g_client_recs));
    alloc_reset_ops();
}

static void init_client_rec(uint32_t idx, uint32_t tgid, const char *comm,
                            uint64_t mem, uint64_t bo, uint64_t sub,
                            uint64_t comp, uint64_t fail, uint32_t active,
                            uint64_t busy0, uint64_t busy1,
                            uint32_t active0, uint32_t active1)
{
    struct npu_ioc_client_telemetry *r = &g_client_recs[idx];
    memset(r, 0, sizeof(*r));
    r->tgid = tgid;
    r->pid = tgid + 1u;
    if (comm != NULL) {
        snprintf(r->comm, sizeof(r->comm), "%s", comm);
    }
    r->memory_bytes = mem;
    r->bo_count = bo;
    r->submitted_jobs = sub;
    r->completed_jobs = comp;
    r->failed_jobs = fail;
    r->active_jobs = active;
    r->per_core_busy_cycles[0] = busy0;
    r->per_core_busy_cycles[1] = busy1;
    r->per_core_active_jobs[0] = active0;
    r->per_core_active_jobs[1] = active1;
}

static void test_open_and_info(void)
{
    litenpu_monitor_t *mon = NULL;
    litenpu_monitor_info_t info;
    int rc;

    reset_mocks();
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_npu0_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_npu0_syscall",
          g_open_calls == 1UL && g_open_history_n == 1 &&
          path_is_rel(g_open_history[0], "dev/npu") &&
          g_query_device_calls == 1UL);
    memset(&info, 0xAA, sizeof(info));
    rc = litenpu_monitor_get_info(mon, &info);
    CHECK("open_npu0_info_ok", rc == LITENPU_OK);
    CHECK("open_npu0_info_uri_name",
          strcmp(info.uri, "npu://0") == 0 &&
          strcmp(info.name, "mock-npu-mon") == 0);
    CHECK("open_npu0_info_geometry",
          info.num_cores == 2u && info.tile_m == 32u && info.tile_n == 32u &&
          info.tile_k == 32u && info.simd_k == 16u && info.lanes_n == 16u &&
          info.dma_bytes == 32u && info.feature_mask == 0xFu &&
          info.feature_mask_any == 0xFu && info.dtype_mask == 0x66u &&
          info.mem_is_device_local == 1u &&
          info.mem_total_bytes == 2147483648ULL &&
          info.onchip_total_bytes == 262144ULL);
    CHECK("open_npu0_info_sysfs_pci",
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PCI &&
          strcmp(info.pci_bdf, "0000:1f:00.0") == 0 &&
          info.dev_index == 0u);
    CHECK("open_npu0_info_link",
          info.pci_link_speed_mts == 8000u && info.pci_link_width == 1u &&
          info.pci_max_link_speed_mts == 8000u &&
          info.pci_max_link_width == 4u);
    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("open_npu0_close", g_close_calls == 1UL && g_live_blocks == 0UL);
    litenpu_monitor_close(NULL);

    /* Device index 2: PCI BDF + 2.5 GT/s x4 / max 16 GT/s x16. */
    reset_mocks();
    rc = litenpu_monitor_open("npu://2", &mon);
    CHECK("open_npu2_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_npu2_path",
          g_open_history_n == 1 && path_is_rel(g_open_history[0], "dev/npu2"));
    memset(&info, 0xAA, sizeof(info));
    CHECK("open_npu2_info_ok", litenpu_monitor_get_info(mon, &info) == LITENPU_OK);
    CHECK("open_npu2_sysfs",
          info.dev_index == 2u &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PCI &&
          strcmp(info.pci_bdf, "0000:20:00.0") == 0 &&
          info.pci_link_speed_mts == 2500u && info.pci_link_width == 4u &&
          info.pci_max_link_speed_mts == 16000u &&
          info.pci_max_link_width == 16u);
    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("open_npu2_close_clean", g_live_blocks == 0UL);

    /* Bare npu:// fallback walks npu -> npu0 -> npu1. */
    reset_mocks();
    g_open_fail_npu_errno = ENOENT;
    g_open_fail_npu0_errno = ENOENT;
    rc = litenpu_monitor_open("npu://", &mon);
    CHECK("open_bare_fallback_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_bare_fallback_history",
          g_open_history_n == 3 &&
          path_is_rel(g_open_history[0], "dev/npu") &&
          path_is_rel(g_open_history[1], "dev/npu0") &&
          path_is_rel(g_open_history[2], "dev/npu1"));
    CHECK("open_bare_fallback_info",
          litenpu_monitor_get_info(mon, &info) == LITENPU_OK &&
          info.dev_index == 1u &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PLATFORM &&
          info.pci_bdf[0] == '\0' &&
          info.pci_link_speed_mts == 0u && info.pci_max_link_width == 0u);
    litenpu_monitor_close(mon);
    mon = NULL;

    /* Basename fallback when fstat cannot identify the class entry. */
    reset_mocks();
    g_fstat_fail = true;
    rc = litenpu_monitor_open("npu://1", &mon);
    CHECK("open_basename_fallback_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_basename_fallback_path",
          g_open_history_n == 1 && path_is_rel(g_open_history[0], "dev/npu1"));
    CHECK("open_basename_fallback_info",
          litenpu_monitor_get_info(mon, &info) == LITENPU_OK &&
          info.dev_index == 1u &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PLATFORM &&
          info.pci_bdf[0] == '\0' && info.pci_link_speed_mts == 0u);
    litenpu_monitor_close(mon);
    mon = NULL;

    /* rdev matching selects npu2 even when the opened node is dev/npu. */
    reset_mocks();
    g_npu_rdev_override_set = true;
    g_npu_rdev_override = makedev(243, 1);
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_rdev_match_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_rdev_match_info",
          litenpu_monitor_get_info(mon, &info) == LITENPU_OK &&
          info.dev_index == 2u &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PCI &&
          strcmp(info.pci_bdf, "0000:20:00.0") == 0 &&
          info.pci_link_speed_mts == 2500u &&
          info.pci_max_link_speed_mts == 16000u);
    litenpu_monitor_close(mon);
    mon = NULL;

    /* No sysfs enrichment: unknown bus/index/BDF/link all stay zero. */
    reset_mocks();
    rc = litenpu_monitor_open("npu:///dev/monnode", &mon);
    CHECK("open_no_sysfs_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_no_sysfs_path",
          g_open_history_n == 1 && path_is_rel(g_open_history[0], "dev/monnode"));
    memset(&info, 0xAA, sizeof(info));
    CHECK("open_no_sysfs_info",
          litenpu_monitor_get_info(mon, &info) == LITENPU_OK &&
          info.dev_index == 0u &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN &&
          info.pci_bdf[0] == '\0' &&
          info.pci_link_speed_mts == 0u && info.pci_link_width == 0u &&
          info.pci_max_link_speed_mts == 0u && info.pci_max_link_width == 0u &&
          strcmp(info.uri, "npu:///dev/monnode") == 0);
    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("open_no_sysfs_close_clean", g_live_blocks == 0UL);

    /* BDF URI resolution reuses the existing class directory scan. */
    reset_mocks();
    rc = litenpu_monitor_open("npu://1f:00.0", &mon);
    CHECK("open_bdf_uri_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("open_bdf_uri_path",
          g_open_history_n == 1 && path_is_rel(g_open_history[0], "dev/npu"));
    litenpu_monitor_close(mon);
    mon = NULL;

    /* Error mapping / validation. */
    reset_mocks();
    rc = litenpu_monitor_open(NULL, &mon);
    CHECK("open_null_uri", rc == LITENPU_ERR_NULL_PTR && mon == NULL);
    rc = litenpu_monitor_open("npu://0", NULL);
    CHECK("open_null_out", rc == LITENPU_ERR_NULL_PTR);
    reset_mocks();
    rc = litenpu_monitor_open("", &mon);
    CHECK("open_empty_uri", rc == LITENPU_ERR_INVALID_ARG && mon == NULL);
    reset_mocks();
    rc = litenpu_monitor_open("bogus://0", &mon);
    CHECK("open_bad_uri_scheme", rc == LITENPU_ERR_NOT_FOUND && mon == NULL);
    reset_mocks();
    rc = litenpu_monitor_open("npu://not-a-bdf", &mon);
    CHECK("open_bad_uri_bdf", rc == LITENPU_ERR_INVALID_ARG && mon == NULL);

    reset_mocks();
    g_open_force_errno = EACCES;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_errno_eacces", rc == LITENPU_ERR_INVALID_ARG && mon == NULL);
    reset_mocks();
    g_open_force_errno = EIO;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_errno_eio", rc == LITENPU_ERR_IO && mon == NULL);
    reset_mocks();
    g_open_force_errno = ENOTTY;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_errno_enotty", rc == LITENPU_ERR_UNSUPPORTED_OP && mon == NULL);
    reset_mocks();
    g_open_force_errno = ENOENT;
    rc = litenpu_monitor_open("npu://1", &mon);
    CHECK("open_errno_enoent", rc == LITENPU_ERR_NOT_FOUND && mon == NULL);
    reset_mocks();
    g_open_force_errno = EBUSY;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_errno_default", rc == LITENPU_ERR_BACKEND && mon == NULL);

    reset_mocks();
    g_dev_info_force_errno = ENOTTY;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_query_device_errno",
          rc == LITENPU_ERR_UNSUPPORTED_OP && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);

    reset_mocks();
    g_dev_info.abi_version = 99u;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_query_device_bad_abi",
          rc == LITENPU_ERR_BAD_ABI && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);
    init_dev_info();
    reset_mocks();
    g_dev_info.num_cores = 0u;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_query_device_zero_cores",
          rc == LITENPU_ERR_BAD_ABI && mon == NULL && g_close_calls == 1UL);
    init_dev_info();
    reset_mocks();
    g_dev_info.num_cores = LITENPU_MAX_CORES + 1u;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_query_device_too_many_cores",
          rc == LITENPU_ERR_BAD_ABI && mon == NULL && g_close_calls == 1UL);
    init_dev_info();

    reset_mocks();
    g_fail_at = g_alloc_attempts + 1UL;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_handle_alloc_fail",
          rc == LITENPU_ERR_NO_MEM && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);

    reset_mocks();
    memset(&info, 0xAA, sizeof(info));
    CHECK("get_info_null_mon",
          litenpu_monitor_get_info(NULL, &info) == LITENPU_ERR_NULL_PTR);
    mon = NULL;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("open_for_get_info_null", rc == LITENPU_OK && mon != NULL);
    CHECK("get_info_null_out",
          litenpu_monitor_get_info(mon, NULL) == LITENPU_ERR_NULL_PTR);
    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("open_error_paths_no_leak", g_live_blocks == 0UL);
}

static void test_hw_info(void)
{
    static const int unsupported[] = { ENOTTY, EOPNOTSUPP, ENOSYS };
    litenpu_monitor_t *mon = NULL;
    litenpu_hw_info_t hi;
    int rc;
    size_t i;

    init_dev_info();
    reset_mocks();
    CHECK("hw_info_get_null_mon",
          litenpu_monitor_get_hw_info(NULL, &hi) == LITENPU_ERR_NULL_PTR);
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("hw_info_open_ok", rc == LITENPU_OK && mon != NULL);
    CHECK("hw_info_open_ioctl_count",
          g_query_device_calls == 1UL && g_query_hw_info_calls == 1UL);
    CHECK("hw_info_get_null_out",
          litenpu_monitor_get_hw_info(mon, NULL) == LITENPU_ERR_NULL_PTR);
    memset(&hi, 0xAA, sizeof(hi));
    rc = litenpu_monitor_get_hw_info(mon, &hi);
    CHECK("hw_info_get_ok", rc == LITENPU_OK);
    CHECK("hw_info_cached_fields",
          hi.abi_version == LITENPU_HW_INFO_ABI_VERSION &&
          hi.struct_size == (uint32_t)sizeof(hi) &&
          hi.info_flags == (LITENPU_HW_INFO_FLAG_CLOCKS_VALID |
                            LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY |
                            LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID) &&
          hi.num_cores == 2u && hi.hw_abi_version == 3u &&
          hi.drv_version == 0x00040000u &&
          hi.tile_m == 32u && hi.tile_n == 32u && hi.tile_k == 32u &&
          hi.simd_k == 16u && hi.lanes_n == 16u && hi.dma_bytes == 32u &&
          hi.feature_mask == 0xFu && hi.feature_mask_any == 0xFu &&
          hi.dtype_mask == 0x66u && hi.cmdq_fifo_depth == 48u &&
          hi.max_ring_order == 14u && hi.mem_is_device_local == 1u &&
          hi.phys_addr_bits == 48u && hi.hw_config_id == 0x5A5A1234u &&
          hi.sys_clk_hz == 100000000ULL &&
          hi.npu_clk_hz == 150000000ULL &&
          hi.vram_bytes == 2147483648ULL &&
          hi.onchip_per_core_bytes == 131072ULL &&
          hi.onchip_total_bytes == 262144ULL &&
          hi.mem_total_bytes == 2147483648ULL);
    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("hw_info_close_clean", g_live_blocks == 0UL);

    for (i = 0u; i < sizeof(unsupported) / sizeof(unsupported[0]); ++i) {
        init_dev_info();
        reset_mocks();
        g_hw_info_force_errno = unsupported[i];
        mon = NULL;
        rc = litenpu_monitor_open("npu://0", &mon);
        CHECK("hw_info_fallback_open", rc == LITENPU_OK && mon != NULL);
        memset(&hi, 0xAA, sizeof(hi));
        rc = litenpu_monitor_get_hw_info(mon, &hi);
        CHECK("hw_info_fallback_fields",
              rc == LITENPU_OK &&
              hi.abi_version == LITENPU_HW_INFO_ABI_VERSION &&
              hi.struct_size == (uint32_t)sizeof(hi) &&
              hi.info_flags == 0u &&
              hi.sys_clk_hz == 0ULL && hi.npu_clk_hz == 0ULL &&
              hi.hw_config_id == 0u &&
              hi.num_cores == 2u && hi.tile_m == 32u &&
              hi.cmdq_fifo_depth == 32u && hi.max_ring_order == 16u &&
              hi.onchip_per_core_bytes == 131072ULL &&
              hi.onchip_total_bytes == 262144ULL &&
              hi.vram_bytes == 2147483648ULL &&
              hi.mem_total_bytes == 2147483648ULL);
        litenpu_monitor_close(mon);
        mon = NULL;
        CHECK("hw_info_fallback_close_clean", g_live_blocks == 0UL);
    }

    init_dev_info();
    reset_mocks();
    g_hw_info.abi_version = 99u;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("hw_info_bad_abi_open",
          rc == LITENPU_ERR_BAD_ABI && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);

    init_dev_info();
    reset_mocks();
    g_hw_info.struct_size = (uint32_t)sizeof(g_hw_info) - 4u;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("hw_info_bad_size_open",
          rc == LITENPU_ERR_BAD_ABI && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);

    init_dev_info();
    reset_mocks();
    g_hw_info_force_errno = EINVAL;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("hw_info_ioctl_einval_bad_abi",
          rc == LITENPU_ERR_BAD_ABI && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);

    init_dev_info();
    reset_mocks();
    g_hw_info_force_errno = EIO;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("hw_info_ioctl_eio",
          rc == LITENPU_ERR_IO && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);

    init_dev_info();
    reset_mocks();
    g_hw_info_force_errno = ENOMEM;
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("hw_info_ioctl_enomem",
          rc == LITENPU_ERR_NO_MEM && mon == NULL &&
          g_close_calls == 1UL && g_live_blocks == 0UL);
    init_dev_info();
    reset_mocks();
}

static void test_query(void)
{
    litenpu_monitor_t *mon = NULL;
    litenpu_monitor_snapshot_t snap;
    litenpu_monitor_info_t info;
    int rc;
    uint32_t i;

    reset_mocks();
    init_telem(0u);
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("query_open_ok", rc == LITENPU_OK && mon != NULL);

    memset(&snap, 0xAA, sizeof(snap));
    rc = litenpu_monitor_query(mon, &snap);
    CHECK("query_ok", rc == LITENPU_OK);
    CHECK("query_ioctl_input",
          g_telem_calls == 1UL &&
          g_telem_in_abi == NPU_UAPI_ABI_VERSION &&
          g_telem_in_size == (uint32_t)sizeof(struct npu_ioc_telemetry));
    CHECK("query_header_fields",
          snap.timestamp_ns == 123456789ULL && snap.num_cores == 2u &&
          snap.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PCI);
    CHECK("query_mem_fields",
          snap.mem_total_bytes == 1000ULL && snap.mem_free_bytes == 400ULL &&
          snap.mem_used_bytes == 600ULL);
    CHECK("query_dma_job_fields",
          snap.h2c_bytes == 11ULL && snap.c2h_bytes == 22ULL &&
          snap.submitted_jobs == 33ULL && snap.completed_jobs == 30ULL &&
          snap.failed_jobs == 3ULL && snap.active_jobs == 2u &&
          snap.peak_qdepth == 7u && snap.watchdog_resets == 1u &&
          snap.reserved == 0u);
    CHECK("query_core0",
          snap.cores[0].busy_cycles == 100ULL &&
          snap.cores[0].stall_cycles == 20ULL &&
          snap.cores[0].completed_jobs == 50ULL &&
          snap.cores[0].active_jobs == 1u &&
          snap.cores[0].in_flight_descs == 4u &&
          snap.cores[0].queued_descs == 5u &&
          snap.cores[0].watchdog_resets == 6u &&
          snap.cores[0].reset_epoch == 7u);
    CHECK("query_core1",
          snap.cores[1].busy_cycles == 200ULL &&
          snap.cores[1].stall_cycles == 40ULL &&
          snap.cores[1].completed_jobs == 60ULL &&
          snap.cores[1].active_jobs == 2u &&
          snap.cores[1].in_flight_descs == 14u &&
          snap.cores[1].queued_descs == 15u &&
          snap.cores[1].watchdog_resets == 16u &&
          snap.cores[1].reset_epoch == 17u);
    for (i = 2u; i < LITENPU_MONITOR_MAX_CORES; ++i) {
        CHECK("query_unused_core_zero", snap.cores[i].busy_cycles == 0ULL &&
              snap.cores[i].active_jobs == 0u);
    }

    /* mem_free > mem_total clamps used bytes to zero. */
    init_telem(1u);
    g_telem.mem_free_bytes = 2000ULL;
    rc = litenpu_monitor_query(mon, &snap);
    CHECK("query_mem_used_clamp", rc == LITENPU_OK &&
          snap.mem_used_bytes == 0ULL && snap.mem_total_bytes == 1000ULL &&
          snap.mem_free_bytes == 2000ULL);

    /* Bad returned ABI / size / core count. */
    init_telem(2u);
    g_telem.abi_version = 99u;
    CHECK("query_bad_abi", litenpu_monitor_query(mon, &snap) == LITENPU_ERR_BAD_ABI);
    init_telem(3u);
    g_telem.struct_size = (uint32_t)sizeof(g_telem) - 4u;
    CHECK("query_bad_size", litenpu_monitor_query(mon, &snap) == LITENPU_ERR_BAD_ABI);
    init_telem(4u);
    g_telem.num_cores = 0u;
    CHECK("query_zero_cores", litenpu_monitor_query(mon, &snap) == LITENPU_ERR_BAD_ABI);
    init_telem(5u);
    g_telem.num_cores = LITENPU_MONITOR_MAX_CORES + 1u;
    CHECK("query_too_many_cores",
          litenpu_monitor_query(mon, &snap) == LITENPU_ERR_BAD_ABI);

    /* Errno mapping matrix. */
    {
        static const struct { int err; int expect; } cases[] = {
            { ENOTTY, LITENPU_ERR_UNSUPPORTED_OP },
            { EOPNOTSUPP, LITENPU_ERR_UNSUPPORTED_OP },
            { ENOENT, LITENPU_ERR_NOT_FOUND },
            { ENODEV, LITENPU_ERR_NOT_FOUND },
            { ENOMEM, LITENPU_ERR_NO_MEM },
            { ENOSPC, LITENPU_ERR_NO_MEM },
            { EINVAL, LITENPU_ERR_INVALID_ARG },
            { EBADF, LITENPU_ERR_INVALID_ARG },
            { EFAULT, LITENPU_ERR_INVALID_ARG },
            { EPERM, LITENPU_ERR_INVALID_ARG },
            { EACCES, LITENPU_ERR_INVALID_ARG },
            { EIO, LITENPU_ERR_IO },
            { EAGAIN, LITENPU_ERR_BACKEND },
            { EBUSY, LITENPU_ERR_BACKEND },
        };
        size_t ci;
        for (ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            init_telem(10u);
            g_telem_force_errno = cases[ci].err;
            CHECK("query_errno_map",
                  litenpu_monitor_query(mon, &snap) == cases[ci].expect);
        }
    }

    CHECK("query_null_mon",
          litenpu_monitor_query(NULL, &snap) == LITENPU_ERR_NULL_PTR);
    CHECK("query_null_snapshot",
          litenpu_monitor_query(mon, NULL) == LITENPU_ERR_NULL_PTR);

    /* Unknown stored bus type gets updated from a known snapshot bus type. */
    litenpu_monitor_close(mon);
    mon = NULL;
    reset_mocks();
    init_telem(20u);
    rc = litenpu_monitor_open("npu:///dev/monnode", &mon);
    CHECK("query_unknown_open_ok", rc == LITENPU_OK && mon != NULL);
    memset(&info, 0xAA, sizeof(info));
    CHECK("query_unknown_info_pre",
          litenpu_monitor_get_info(mon, &info) == LITENPU_OK &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN);
    g_telem.bus_type = NPU_BUS_TYPE_PLATFORM;
    rc = litenpu_monitor_query(mon, &snap);
    CHECK("query_bus_update_snapshot",
          rc == LITENPU_OK &&
          snap.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PLATFORM);
    memset(&info, 0xAA, sizeof(info));
    CHECK("query_bus_update_info",
          litenpu_monitor_get_info(mon, &info) == LITENPU_OK &&
          info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_PLATFORM);

    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("query_close_clean", g_live_blocks == 0UL);
}

static void test_query_clients(void)
{
    litenpu_monitor_t *mon = NULL;
    litenpu_monitor_client_t rows[8];
    uint32_t count = 99u;
    uint32_t i;
    int rc;
    unsigned long live_base;

    init_telem(0u);
    reset_mocks();
    rc = litenpu_monitor_open("npu://0", &mon);
    CHECK("clients_open_ok", rc == LITENPU_OK && mon != NULL);
    live_base = g_live_blocks;

    /* Empty list: count-only ioctl returns 0, no allocation/second ioctl. */
    reset_mocks();
    rc = litenpu_monitor_query_clients(mon, NULL, 0u, &count);
    CHECK("clients_empty_ok", rc == LITENPU_OK && count == 0u);
    CHECK("clients_empty_ioctl",
          g_client_calls == 1UL &&
          g_last_clients_max == 0u && g_last_clients_ptr == 0ULL &&
          g_last_clients_abi == NPU_UAPI_ABI_VERSION &&
          g_last_clients_size == (uint32_t)sizeof(struct npu_ioc_clients_query));
    CHECK("clients_empty_no_alloc",
          g_alloc_calls == 0UL && g_live_blocks == live_base);

    /* Aggregation across fds/TGIDs, comm fallback/truncation, sorting. */
    reset_mocks();
    memset(g_client_recs, 0, sizeof(g_client_recs));
    init_client_rec(0u, 300u, "workerA", 100ULL, 1ULL, 2ULL, 1ULL, 1ULL,
                    1u, 10ULL, 20ULL, 1u, 0u);
    init_client_rec(1u, 120u, "", 70ULL, 2ULL, 4ULL, 3ULL, 0ULL,
                    1u, 3ULL, 5ULL, 0u, 1u);
    init_client_rec(2u, 300u, "second", 50ULL, 2ULL, 3ULL, 2ULL, 0ULL,
                    0u, 5ULL, 7ULL, 0u, 1u);
    init_client_rec(3u, 250u, NULL, 1ULL, 1ULL, 1ULL, 1ULL, 0ULL,
                    0u, 1ULL, 0ULL, 1u, 0u);
    memset(g_client_recs[3].comm, 'B', sizeof(g_client_recs[3].comm));
    g_client_rec_count = 4u;
    g_client_total = 4u;

    memset(rows, 0xAA, sizeof(rows));
    count = 0u;
    rc = litenpu_monitor_query_clients(mon, NULL, 0u, &count);
    CHECK("clients_count_only", rc == LITENPU_OK && count == 3u);
    CHECK("clients_count_only_ioctl",
          g_client_calls == 2UL && g_last_clients_max == 4u &&
          g_last_clients_ptr != 0ULL &&
          g_last_clients_abi == NPU_UAPI_ABI_VERSION &&
          g_last_clients_size == (uint32_t)sizeof(struct npu_ioc_clients_query));
    CHECK("clients_count_only_no_caller_write",
          rows[0].pid == 0xAAAAAAAAu && g_live_blocks == live_base);

    reset_mocks();
    g_client_rec_count = 4u;
    g_client_total = 4u;
    init_client_rec(0u, 300u, "workerA", 100ULL, 1ULL, 2ULL, 1ULL, 1ULL,
                    1u, 10ULL, 20ULL, 1u, 0u);
    init_client_rec(1u, 120u, "", 70ULL, 2ULL, 4ULL, 3ULL, 0ULL,
                    1u, 3ULL, 5ULL, 0u, 1u);
    init_client_rec(2u, 300u, "second", 50ULL, 2ULL, 3ULL, 2ULL, 0ULL,
                    0u, 5ULL, 7ULL, 0u, 1u);
    init_client_rec(3u, 250u, NULL, 1ULL, 1ULL, 1ULL, 1ULL, 0ULL,
                    0u, 1ULL, 0ULL, 1u, 0u);
    memset(g_client_recs[3].comm, 'B', sizeof(g_client_recs[3].comm));
    memset(rows, 0xAA, sizeof(rows));
    count = 0u;
    rc = litenpu_monitor_query_clients(mon, rows, 8u, &count);
    CHECK("clients_full_ok", rc == LITENPU_OK && count == 3u);
    CHECK("clients_second_ioctl",
          g_client_calls == 2UL && g_last_clients_max == 4u &&
          g_last_clients_ptr != 0ULL);
    CHECK("clients_sorted_pids",
          rows[0].pid == 120u && rows[1].pid == 250u && rows[2].pid == 300u);
    CHECK("clients_tgid120_fallback",
          rows[0].open_fds == 1u && strcmp(rows[0].comm, "?") == 0 &&
          rows[0].memory_bytes == 70ULL && rows[0].bo_count == 2ULL &&
          rows[0].submitted_jobs == 4ULL && rows[0].completed_jobs == 3ULL &&
          rows[0].failed_jobs == 0ULL && rows[0].active_jobs == 1u &&
          rows[0].per_core_busy_cycles[0] == 3ULL &&
          rows[0].per_core_busy_cycles[1] == 5ULL &&
          rows[0].per_core_active_jobs[0] == 0u &&
          rows[0].per_core_active_jobs[1] == 1u);
    CHECK("clients_tgid250_truncated_comm",
          rows[1].open_fds == 1u &&
          memcmp(rows[1].comm, "BBBBBBBBBBBBBBB", 15u) == 0 &&
          rows[1].comm[15] == '\0');
    CHECK("clients_tgid300_aggregate",
          rows[2].open_fds == 2u && strcmp(rows[2].comm, "workerA") == 0 &&
          rows[2].active_jobs == 1u &&
          rows[2].memory_bytes == 150ULL && rows[2].bo_count == 3ULL &&
          rows[2].submitted_jobs == 5ULL && rows[2].completed_jobs == 3ULL &&
          rows[2].failed_jobs == 1ULL &&
          rows[2].per_core_busy_cycles[0] == 15ULL &&
          rows[2].per_core_busy_cycles[1] == 27ULL &&
          rows[2].per_core_active_jobs[0] == 1u &&
          rows[2].per_core_active_jobs[1] == 1u);
    CHECK("clients_reserved_zero",
          rows[0].reserved0 == 0u && rows[0].reserved1[0] == 0u &&
          rows[2].reserved0 == 0u && rows[2].reserved1[7] == 0u);

    /* Short-write to caller array when max_clients < process count. */
    reset_mocks();
    g_client_rec_count = 4u;
    g_client_total = 4u;
    init_client_rec(0u, 300u, "workerA", 100ULL, 1ULL, 2ULL, 1ULL, 1ULL,
                    1u, 10ULL, 20ULL, 1u, 0u);
    init_client_rec(1u, 120u, "", 70ULL, 2ULL, 4ULL, 3ULL, 0ULL,
                    1u, 3ULL, 5ULL, 0u, 1u);
    init_client_rec(2u, 300u, "second", 50ULL, 2ULL, 3ULL, 2ULL, 0ULL,
                    0u, 5ULL, 7ULL, 0u, 1u);
    init_client_rec(3u, 250u, NULL, 1ULL, 1ULL, 1ULL, 1ULL, 0ULL,
                    0u, 1ULL, 0ULL, 1u, 0u);
    memset(rows, 0xAA, sizeof(rows));
    count = 0u;
    rc = litenpu_monitor_query_clients(mon, rows, 2u, &count);
    CHECK("clients_short_write_ok",
          rc == LITENPU_OK && count == 3u &&
          rows[0].pid == 120u && rows[1].pid == 250u &&
          rows[2].pid == 0xAAAAAAAAu);
    CHECK("clients_short_write_ioctl",
          g_client_calls == 2UL && g_last_clients_max == 4u);

    /* max_clients == 0 with non-NULL pointer is count-only and does not write. */
    memset(rows, 0xAA, sizeof(rows));
    count = 0u;
    rc = litenpu_monitor_query_clients(mon, rows, 0u, &count);
    CHECK("clients_count_only_nonnull_out",
          rc == LITENPU_OK && count == 3u && rows[0].pid == 0xAAAAAAAAu);

    /* Null argument validation. */
    CHECK("clients_null_mon",
          litenpu_monitor_query_clients(NULL, rows, 8u, &count) ==
          LITENPU_ERR_NULL_PTR);
    CHECK("clients_null_count",
          litenpu_monitor_query_clients(mon, rows, 8u, NULL) ==
          LITENPU_ERR_NULL_PTR);
    count = 77u;
    CHECK("clients_null_out_with_cap",
          litenpu_monitor_query_clients(mon, NULL, 1u, &count) ==
          LITENPU_ERR_NULL_PTR && count == 0u);

    /* Error mapping at count step and data step. */
    reset_mocks();
    g_client_total = 1u;
    g_client_force_errno = ENOTTY;
    CHECK("clients_count_enotty",
          litenpu_monitor_query_clients(mon, rows, 4u, &count) ==
          LITENPU_ERR_UNSUPPORTED_OP && g_client_calls == 1UL);
    reset_mocks();
    g_client_total = 1u;
    g_client_force_errno = EINVAL;
    CHECK("clients_count_einval",
          litenpu_monitor_query_clients(mon, rows, 4u, &count) ==
          LITENPU_ERR_INVALID_ARG && g_client_calls == 1UL);
    reset_mocks();
    g_client_rec_count = 1u;
    g_client_total = 1u;
    init_client_rec(0u, 500u, "x", 1ULL, 0ULL, 0ULL, 0ULL, 0ULL,
                    0u, 0ULL, 0ULL, 0u, 0u);
    g_client_force_errno2 = EFAULT;
    CHECK("clients_data_efault",
          litenpu_monitor_query_clients(mon, rows, 4u, &count) ==
          LITENPU_ERR_INVALID_ARG && g_client_calls == 2UL &&
          g_live_blocks == live_base);
    reset_mocks();
    g_client_rec_count = 1u;
    g_client_total = 1u;
    g_client_force_errno2 = ENOMEM;
    CHECK("clients_data_enomem",
          litenpu_monitor_query_clients(mon, rows, 4u, &count) ==
          LITENPU_ERR_NO_MEM && g_client_calls == 2UL &&
          g_live_blocks == live_base);

    /* Allocation failures: raw array then aggregate array. */
    reset_mocks();
    g_client_rec_count = 1u;
    g_client_total = 1u;
    g_fail_at = g_alloc_attempts + 1UL;
    CHECK("clients_alloc_raw_fail",
          litenpu_monitor_query_clients(mon, rows, 4u, &count) ==
          LITENPU_ERR_NO_MEM && g_client_calls == 1UL &&
          g_live_blocks == live_base);
    reset_mocks();
    g_client_rec_count = 1u;
    g_client_total = 1u;
    g_fail_at = g_alloc_attempts + 2UL;
    CHECK("clients_alloc_agg_fail",
          litenpu_monitor_query_clients(mon, rows, 4u, &count) ==
          LITENPU_ERR_NO_MEM && g_client_calls == 2UL &&
          g_live_blocks == live_base);

    /* Count grew past first-call cap: filled = min(second_total, cap). */
    reset_mocks();
    g_client_rec_count = 2u;
    g_client_total = 2u;
    g_client_second_total = 5u;
    init_client_rec(0u, 400u, "grow", 10ULL, 1ULL, 1ULL, 1ULL, 0ULL,
                    0u, 1ULL, 1ULL, 0u, 0u);
    init_client_rec(1u, 400u, "grow", 20ULL, 2ULL, 2ULL, 1ULL, 1ULL,
                    1u, 2ULL, 3ULL, 1u, 0u);
    memset(rows, 0xAA, sizeof(rows));
    count = 0u;
    rc = litenpu_monitor_query_clients(mon, rows, 4u, &count);
    CHECK("clients_count_grew_ok",
          rc == LITENPU_OK && count == 1u &&
          rows[0].pid == 400u && rows[0].open_fds == 2u &&
          rows[0].memory_bytes == 30ULL && rows[0].bo_count == 3ULL &&
          rows[0].active_jobs == 1u && g_last_clients_max == 2u);

    /* Raw client count > NPU_UAPI_MAX_CLIENTS caps allocation at 1024. */
    reset_mocks();
    for (i = 0u; i < NPU_UAPI_MAX_CLIENTS; ++i) {
        char comm[16];
        snprintf(comm, sizeof(comm), "p%u", i);
        init_client_rec(i, 1000u + i, comm, (uint64_t)i, 1ULL, 1ULL,
                        1ULL, 0ULL, 0u, i, i, 0u, 0u);
    }
    g_client_rec_count = NPU_UAPI_MAX_CLIENTS;
    g_client_total = NPU_UAPI_MAX_CLIENTS + 1u;
    count = 0u;
    rc = litenpu_monitor_query_clients(mon, NULL, 0u, &count);
    CHECK("clients_raw_over_max_ok",
          rc == LITENPU_OK && count == NPU_UAPI_MAX_CLIENTS &&
          g_client_calls == 2UL &&
          g_last_clients_max == NPU_UAPI_MAX_CLIENTS &&
          g_last_clients_ptr != 0ULL &&
          g_live_blocks == live_base);

    litenpu_monitor_close(mon);
    mon = NULL;
    CHECK("clients_close_clean", g_live_blocks == 0UL && g_live_bytes == 0ULL);
}

static void test_list_devices_and_dir_edges(void)
{
    litenpu_monitor_device_desc_t devs[8];
    uint32_t count = 0u;
    int rc;
    char saved[1024];

    reset_mocks();
    memset(devs, 0xAA, sizeof(devs));
    rc = litenpu_monitor_list_devices(NULL, 0u, NULL);
    CHECK("list_null_count", rc == LITENPU_ERR_NULL_PTR);
    count = 123u;
    rc = litenpu_monitor_list_devices(NULL, 1u, &count);
    CHECK("list_null_devices", rc == LITENPU_ERR_NULL_PTR && count == 0u);

    memset(devs, 0xAA, sizeof(devs));
    count = 0u;
    rc = litenpu_monitor_list_devices(devs, 8u, &count);
    CHECK("list_full_ok", rc == LITENPU_OK && count == 4u);
    CHECK("list_full_sorted",
          devs[0].dev_index == 0u && devs[1].dev_index == 1u &&
          devs[2].dev_index == 2u && devs[3].dev_index == 3u);
    CHECK("list_full_uri_name",
          strcmp(devs[0].uri, "npu://0") == 0 &&
          strcmp(devs[0].sysfs_name, "npu") == 0 &&
          strcmp(devs[1].uri, "npu://1") == 0 &&
          strcmp(devs[1].sysfs_name, "npu1") == 0 &&
          strcmp(devs[2].uri, "npu://2") == 0 &&
          strcmp(devs[2].sysfs_name, "npu2") == 0 &&
          strcmp(devs[3].uri, "npu://3") == 0 &&
          strcmp(devs[3].sysfs_name, "npu3") == 0);
    CHECK("list_full_pci_platform_unknown",
          devs[0].bus_type == (uint32_t)LITENPU_MONITOR_BUS_PCI &&
          strcmp(devs[0].pci_bdf, "0000:1f:00.0") == 0 &&
          devs[1].bus_type == (uint32_t)LITENPU_MONITOR_BUS_PLATFORM &&
          devs[1].pci_bdf[0] == '\0' &&
          devs[2].bus_type == (uint32_t)LITENPU_MONITOR_BUS_PCI &&
          strcmp(devs[2].pci_bdf, "0000:20:00.0") == 0 &&
          devs[3].bus_type == (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN &&
          devs[3].pci_bdf[0] == '\0');
    CHECK("list_full_reserved",
          devs[0].reserved[0] == 0u && devs[0].reserved[1] == 0u);

    count = 0u;
    rc = litenpu_monitor_list_devices(NULL, 0u, &count);
    CHECK("list_count_only", rc == LITENPU_OK && count == 4u);

    memset(devs, 0xAA, sizeof(devs));
    count = 0u;
    rc = litenpu_monitor_list_devices(devs, 2u, &count);
    CHECK("list_short_write",
          rc == LITENPU_OK && count == 4u &&
          devs[0].dev_index == 0u && devs[1].dev_index == 1u &&
          devs[2].dev_index == 0xAAAAAAAAu);

    memset(devs, 0xAA, sizeof(devs));
    count = 0u;
    rc = litenpu_monitor_list_devices(devs, 0u, &count);
    CHECK("list_zero_max_nonnull_out",
          rc == LITENPU_OK && count == 4u && devs[0].dev_index == 0xAAAAAAAAu);

    /* Empty class directory -> count 0 OK; missing class directory -> NOT_FOUND. */
    snprintf(saved, sizeof(saved), "%s.saved", NPU_DEV_SYS_CLASS_DIR);
    if (rename(NPU_DEV_SYS_CLASS_DIR, saved) == 0) {
        if (mkdir(NPU_DEV_SYS_CLASS_DIR, 0755) == 0) {
            count = 9u;
            rc = litenpu_monitor_list_devices(NULL, 0u, &count);
            CHECK("list_empty_dir_ok", rc == LITENPU_OK && count == 0u);
            rmdir(NPU_DEV_SYS_CLASS_DIR);
            count = 9u;
            rc = litenpu_monitor_list_devices(NULL, 0u, &count);
            CHECK("list_missing_dir_not_found",
                  rc == LITENPU_ERR_NOT_FOUND && count == 0u);
        } else {
            CHECK("list_empty_mkdir", false);
        }
        rename(saved, NPU_DEV_SYS_CLASS_DIR);
    } else {
        CHECK("list_fixture_rename", false);
    }
}

int main(void)
{
    init_dev_info();
    init_telem(0u);

    CHECK("speed_parse_gt_s",
          npu_monitor_parse_link_speed("8.0 GT/s PCIe") == 8000u &&
          npu_monitor_parse_link_speed("2.5 GT/s") == 2500u &&
          npu_monitor_parse_link_speed("16.0 GT/s") == 16000u &&
          npu_monitor_parse_link_speed(" 8.0 GT/s \n") == 8000u);
    CHECK("speed_parse_mt_s_and_invalid",
          npu_monitor_parse_link_speed("2500 MT/s") == 2500u &&
          npu_monitor_parse_link_speed("8 MT/s") == 8u &&
          npu_monitor_parse_link_speed("Unknown") == 0u &&
          npu_monitor_parse_link_speed("12.0") == 0u &&
          npu_monitor_parse_link_speed("") == 0u &&
          npu_monitor_parse_link_speed(NULL) == 0u);

    test_list_devices_and_dir_edges();
    test_open_and_info();
    test_hw_info();
    test_query();
    test_query_clients();

    CHECK("harness_alloc_balanced",
          g_live_blocks == 0UL && g_live_bytes == 0ULL);
    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
'''


class TestMonitorAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("monitor", "phase2", "test_monitor_api")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.env = _tool_env()
        cls.drv_inc = Path(get_driver_include_dir())
        cls.int_inc = Path(get_driver_internal_include_dir())
        cls.com_inc = Path(get_driver_common_dir())
        cls.bak_inc = Path(get_driver_backends_dir())
        cls.kernel_inc = cls.com_inc.parent / "kernel" / "include"

    def _compile_obj(
        self,
        compiler: str,
        std: str,
        src: Path,
        obj: Path,
        include_flags: list[str],
        extra_flags: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                compiler, f"-std={std}", "-Wall", "-Wextra", "-Werror", "-pedantic",
                *include_flags, *(extra_flags or []), "-c", str(src), "-o", str(obj),
            ],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=120, check=False,
        )

    def test_public_header_self_contained_c99_cpp17_and_layout(self) -> None:
        cc = _find_gcc()
        cxx = _find_cxx()
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")
        inc = [f"-I{self.drv_inc}"]
        direct_src_text = _header_assert_lines(include_via_public=False)
        public_src_text = _header_assert_lines(include_via_public=True)
        variants = [
            ("monitor_c99", "c99", "c", direct_src_text),
            ("monitor_cpp17", "c++17", "c++", direct_src_text),
            ("public_c99", "c99", "c", public_src_text),
            ("public_cpp17", "c++17", "c++", public_src_text),
        ]
        for name, std, lang, text in variants:
            compiler = cc if lang == "c" else cxx
            if compiler is None:
                continue
            suffix = "c" if lang == "c" else "cpp"
            src = self.work / f"{name}.{suffix}"
            obj = self.work / f"{name}.o"
            src.write_text(text, encoding="utf-8")
            proc = self._compile_obj(compiler, std, src, obj, inc)
            self.assertEqual(
                proc.returncode, 0,
                f"{name} ({std}) compile failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertTrue(obj.is_file(), name)

    def test_public_header_rv32_compile(self) -> None:
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        if rv_cc is None:
            self.skipTest("riscv64-unknown-elf-gcc unavailable")
        rv_inc = self.work / "rv32_inc"
        rv_inc.mkdir(parents=True, exist_ok=True)
        (rv_inc / "stdint.h").write_text(
            "#ifndef _RV32_STDINT_H\n#define _RV32_STDINT_H\n"
            "typedef __INT8_TYPE__ int8_t; typedef __UINT8_TYPE__ uint8_t;\n"
            "typedef __INT16_TYPE__ int16_t; typedef __UINT16_TYPE__ uint16_t;\n"
            "typedef __INT32_TYPE__ int32_t; typedef __UINT32_TYPE__ uint32_t;\n"
            "typedef __INT64_TYPE__ int64_t; typedef __UINT64_TYPE__ uint64_t;\n"
            "#endif\n",
            encoding="utf-8",
        )
        (rv_inc / "stddef.h").write_text(
            "#ifndef _RV32_STDDEF_H\n#define _RV32_STDDEF_H\n"
            "typedef __SIZE_TYPE__ size_t;\n"
            "#define NULL ((void *)0)\n"
            "#define offsetof(t, m) __builtin_offsetof(t, m)\n"
            "#endif\n",
            encoding="utf-8",
        )
        (rv_inc / "stdbool.h").write_text(
            "#ifndef _RV32_STDBOOL_H\n#define _RV32_STDBOOL_H\n"
            "#define bool _Bool\n#define true 1\n#define false 0\n"
            "#endif\n",
            encoding="utf-8",
        )
        src = self.work / "monitor_rv32.c"
        src.write_text(_header_assert_lines(include_via_public=True), encoding="utf-8")
        obj = self.work / "monitor_rv32.o"
        proc = subprocess.run(
            [
                rv_cc, "-march=rv32im", "-mabi=ilp32", "-ffreestanding",
                "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                f"-I{rv_inc}", f"-I{self.drv_inc}", "-c", str(src), "-o", str(obj),
            ],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=120, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"RV32 public header compile failed:\n{proc.stdout}\n{proc.stderr}",
        )
        self.assertTrue(obj.is_file())

    def test_public_symbol_map_and_built_shared_library(self) -> None:
        monitor_text = (_REPO_ROOT / "driver" / "include" / "litenpu_monitor.h").read_text(
            encoding="utf-8"
        )
        public_text = (_REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(
            encoding="utf-8"
        )
        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        monitor_header_rel = (self.drv_inc / "litenpu_monitor.h").read_text(encoding="utf-8")
        self.assertEqual(monitor_text, monitor_header_rel)
        self.assertIn('#include "litenpu_monitor.h"', public_text)
        self.assertRegex(monitor_text, r"#ifndef\s+LITENPU_API")
        for sym in _MONITOR_SYMBOLS:
            self.assertRegex(
                monitor_text,
                rf"LITENPU_API\s+[^;]*\b{re.escape(sym)}\s*\(",
                f"public litenpu_monitor.h missing LITENPU_API declaration for {sym}",
            )
            self.assertRegex(
                map_text,
                rf"(?m)^\s*{re.escape(sym)};\s*$",
                f"missing {sym} in driver/liblitenpu.map",
            )

        cc = _find_gcc()
        nm = shutil.which("nm")
        make = shutil.which("make")
        if cc is None or nm is None or make is None:
            self.skipTest("compiler/make/nm unavailable for built library symbol check")
        out_dir = self.work / "driver_build"
        out_dir.mkdir(parents=True, exist_ok=True)
        build = subprocess.run(
            [make, "-C", "driver", f"OUT_DIR={out_dir}", "-j4"],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=600, check=False,
        )
        self.assertEqual(
            build.returncode, 0,
            f"driver library build failed:\n{build.stdout}\n{build.stderr}",
        )
        lib_so = out_dir / "liblitenpu.so"
        self.assertTrue(lib_so.is_file(), f"missing built shared library {lib_so}")
        nm_proc = subprocess.run(
            [nm, "-D", "--defined-only", str(lib_so)],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=60, check=False,
        )
        self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
        for sym in _MONITOR_SYMBOLS:
            self.assertRegex(
                nm_proc.stdout,
                rf"\b{re.escape(sym)}(?:@@|@|\b)",
                f"{sym} not exported from liblitenpu.so",
            )

    def _build_fixture(self) -> Path:
        fixture = self.work / "fixture"
        shutil.rmtree(fixture, ignore_errors=True)
        class_dir = fixture / "class_npu"
        class_dir.mkdir(parents=True, exist_ok=True)
        pci0 = fixture / "devices" / "0000:1f:00.0"
        pci2 = fixture / "devices" / "0000:20:00.0"
        platform1 = fixture / "devices" / "platform-npu"
        for d in (pci0, pci2, platform1):
            d.mkdir(parents=True, exist_ok=True)
        (pci0 / "current_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
        (pci0 / "current_link_width").write_text("1\n", encoding="utf-8")
        (pci0 / "max_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
        (pci0 / "max_link_width").write_text("4\n", encoding="utf-8")
        (pci2 / "current_link_speed").write_text("2.5 GT/s\n", encoding="utf-8")
        (pci2 / "current_link_width").write_text("4\n", encoding="utf-8")
        (pci2 / "max_link_speed").write_text("16.0 GT/s\n", encoding="utf-8")
        (pci2 / "max_link_width").write_text("16\n", encoding="utf-8")

        entries = {
            "npu": (pci0, "242:0\n"),
            "npu1": (platform1, "244:1\n"),
            "npu2": (pci2, "243:1\n"),
            "npu3": (None, "245:1\n"),
        }
        for name, (target, dev_text) in entries.items():
            entry_dir = class_dir / name
            entry_dir.mkdir(parents=True, exist_ok=True)
            (entry_dir / "dev").write_text(dev_text, encoding="utf-8")
            if target is not None:
                (entry_dir / "device").symlink_to(target)
        (class_dir / "junk").mkdir(parents=True, exist_ok=True)
        (class_dir / "npuX").mkdir(parents=True, exist_ok=True)
        return class_dir

    def test_host_backend_monitor_harness_asan_ubsan(self) -> None:
        cc = _find_gcc()
        if cc is None:
            self.skipTest("host C compiler unavailable")
        class_dir = self._build_fixture()
        src = self.work / "monitor_host_harness.c"
        src.write_text(MONITOR_HOST_HARNESS_C, encoding="utf-8")
        bin_path = self.work / "monitor_host_harness"
        reloc_src = self.com_inc / "litenpu_reloc_binding.c"
        cmd = [
            cc, "-std=gnu99", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64", "-O1", "-g", "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
            f'-DNPU_DEV_SYS_CLASS_DIR="{class_dir}"',
            f"-I{self.drv_inc}", f"-I{self.int_inc}",
            f"-I{self.com_inc}", f"-I{self.bak_inc}", f"-I{self.kernel_inc}",
            str(src), str(reloc_src), "-pthread", "-o", str(bin_path),
        ]
        comp = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=180, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"monitor host harness compile failed:\n{comp.stdout}\n{comp.stderr}",
        )
        proc = subprocess.run(
            [str(bin_path)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=180, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"monitor host harness failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("RESULT OK", proc.stdout)
        self.assertNotIn("FAIL ", proc.stdout)
        for name in (
            "list_full_ok", "list_full_sorted", "list_full_pci_platform_unknown",
            "list_count_only", "list_short_write", "list_empty_dir_ok",
            "list_missing_dir_not_found",
            "open_npu0_ok", "open_npu0_info_sysfs_pci", "open_npu0_info_link",
            "open_bare_fallback_ok", "open_basename_fallback_ok",
            "open_rdev_match_ok", "open_no_sysfs_ok", "open_bdf_uri_ok",
            "open_query_device_bad_abi", "open_handle_alloc_fail",
            "query_ok", "query_bad_abi", "query_mem_used_clamp",
            "query_errno_map", "query_bus_update_info",
            "clients_count_only", "clients_full_ok", "clients_sorted_pids",
            "clients_tgid300_aggregate", "clients_short_write_ok",
            "clients_alloc_raw_fail", "clients_alloc_agg_fail",
            "clients_count_grew_ok", "clients_raw_over_max_ok",
            "harness_alloc_balanced",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", proc.stdout)


if __name__ == "__main__":
    unittest.main()
