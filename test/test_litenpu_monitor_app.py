#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3 `litenpu_monitor` application tests.

Compiles the single-source monitor app against a deterministic fake public
monitor API (seven `litenpu_monitor_*` symbols only), then exercises CLI parsing,
headless text/JSON output, error paths, sorting, env handling, PTY TUI smoke
(alternate screen/keys/restore/resize), and static source/Makefile integration.
All generated artifacts stay under the repository build directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from tools import check_layers as cl  # noqa: E402

_APP_REL = Path("demo") / "app_common" / "monitor" / "litenpu_monitor_main.c"

_FAKE_MONITOR_C = r'''/* Deterministic fake implementation of the seven public monitor API functions. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "litenpu.h"

#define FAKE_MAX_CORES 8u

struct litenpu_monitor {
    int idx;
};

typedef struct {
    uint64_t ts_ns;
    uint64_t h2c;
    uint64_t c2h;
    uint64_t busy[FAKE_MAX_CORES];
    uint64_t submitted;
    uint64_t completed;
    uint64_t failed;
    uint32_t active;
    uint32_t peak_qdepth;
    uint32_t watchdog;
    uint32_t qcount;
    uint32_t reset_epoch_bump;
    uint32_t watchdog_bump;
    uint64_t cli_busy[3][FAKE_MAX_CORES];
} fake_dev_t;

static fake_dev_t g_dev[2];
static int g_inited = 0;

static void fake_init(void)
{
    if (g_inited != 0) {
        return;
    }
    g_inited = 1;
    memset(g_dev, 0, sizeof(g_dev));

    g_dev[0].ts_ns = 1000000000ULL;
    g_dev[0].h2c = 1000000ULL;
    g_dev[0].c2h = 100000ULL;
    g_dev[0].busy[0] = 5000000ULL;
    g_dev[0].busy[1] = 20000000ULL;
    g_dev[0].submitted = 10ULL;
    g_dev[0].completed = 8ULL;
    g_dev[0].failed = 1ULL;
    g_dev[0].active = 2u;
    g_dev[0].peak_qdepth = 4u;
    g_dev[0].watchdog = 0u;
    g_dev[0].cli_busy[0][0] = 1000000ULL;
    g_dev[0].cli_busy[0][1] = 0ULL;
    g_dev[0].cli_busy[1][0] = 0ULL;
    g_dev[0].cli_busy[1][1] = 0ULL;

    g_dev[1].ts_ns = 1000000000ULL;
    g_dev[1].h2c = 5000ULL;
    g_dev[1].c2h = 0ULL;
    g_dev[1].busy[0] = 1000000ULL;
    g_dev[1].busy[1] = 1000000ULL;
    g_dev[1].busy[2] = 1000000ULL;
    g_dev[1].busy[3] = 1000000ULL;
    g_dev[1].submitted = 4ULL;
    g_dev[1].completed = 4ULL;
    g_dev[1].failed = 0ULL;
    g_dev[1].active = 0u;
    g_dev[1].peak_qdepth = 1u;
    g_dev[1].watchdog = 2u;
}

static uint32_t fake_cores_for(int idx)
{
    const char *e = (idx == 0) ? getenv("FAKE_MONITOR_DEV0_CORES")
                               : getenv("FAKE_MONITOR_DEV1_CORES");
    if (e != NULL && e[0] != '\0') {
        int v = atoi(e);
        if (v >= 1 && v <= (int)FAKE_MAX_CORES) {
            return (uint32_t)v;
        }
    }
    return (idx == 0) ? 2u : 4u;
}

static int fake_err_code(void)
{
    const char *e = getenv("FAKE_MONITOR_ERR_CODE");
    if (e != NULL && strcmp(e, "UNSUPPORTED_OP") == 0) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (e != NULL && strcmp(e, "IO") == 0) {
        return LITENPU_ERR_IO;
    }
    return LITENPU_ERR_NOT_FOUND;
}

static bool fake_fail_match(const char *env_name, int idx)
{
    const char *e = getenv(env_name);
    if (e == NULL || e[0] == '\0') {
        return false;
    }
    if (strcmp(e, "all") == 0) {
        return true;
    }
    if (strcmp(e, "0") == 0) {
        return idx == 0;
    }
    if (strcmp(e, "1") == 0) {
        return idx == 1;
    }
    return false;
}

static void fake_fill_desc(litenpu_monitor_device_desc_t *d, uint32_t idx)
{
    memset(d, 0, sizeof(*d));
    if (idx == 0u) {
        strcpy(d->uri, "npu://0");
        strcpy(d->sysfs_name, "npu");
        strcpy(d->pci_bdf, "0000:1f:00.0");
        d->dev_index = 0u;
        d->bus_type = (uint32_t)LITENPU_MONITOR_BUS_PCI;
    } else {
        strcpy(d->uri, "npu://1");
        strcpy(d->sysfs_name, "npu1");
        d->dev_index = 1u;
        d->bus_type = (uint32_t)LITENPU_MONITOR_BUS_PLATFORM;
    }
}

int litenpu_monitor_list_devices(litenpu_monitor_device_desc_t *devices_out,
                                 uint32_t max_devices, uint32_t *count_out)
{
    const char *list_err = getenv("FAKE_MONITOR_LIST_ERROR");
    if (count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *count_out = 0u;
    if (max_devices > 0u && devices_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (list_err != NULL && list_err[0] != '\0') {
        return fake_err_code();
    }
    if (getenv("FAKE_MONITOR_LIST_EMPTY") != NULL) {
        return LITENPU_OK;
    }
    fake_init();
    *count_out = 2u;
    if (devices_out != NULL && max_devices > 0u) {
        uint32_t n = (max_devices < 2u) ? max_devices : 2u;
        for (uint32_t i = 0u; i < n; ++i) {
            fake_fill_desc(&devices_out[i], i);
        }
    }
    return LITENPU_OK;
}

int litenpu_monitor_open(const char *uri, litenpu_monitor_t **mon_out)
{
    struct litenpu_monitor *h;
    int idx = -1;

    if (uri == NULL || mon_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *mon_out = NULL;
    fake_init();
    if (strcmp(uri, "npu://0") == 0) {
        idx = 0;
    } else if (strcmp(uri, "npu://1") == 0) {
        idx = 1;
    } else {
        return LITENPU_ERR_NOT_FOUND;
    }
    if (fake_fail_match("FAKE_MONITOR_FAIL_OPEN", idx)) {
        return fake_err_code();
    }
    h = (struct litenpu_monitor *)calloc(1u, sizeof(*h));
    if (h == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    h->idx = idx;
    *mon_out = h;
    return LITENPU_OK;
}

void litenpu_monitor_close(litenpu_monitor_t *mon)
{
    free(mon);
}

int litenpu_monitor_get_info(litenpu_monitor_t *mon, litenpu_monitor_info_t *info_out)
{
    if (mon == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(info_out, 0, sizeof(*info_out));
    if (mon->idx == 0) {
        strcpy(info_out->uri, "npu://0");
        strcpy(info_out->name, "fake-npu-pci");
        strcpy(info_out->pci_bdf, "0000:1f:00.0");
        info_out->bus_type = (uint32_t)LITENPU_MONITOR_BUS_PCI;
        info_out->dev_index = 0u;
        info_out->num_cores = fake_cores_for(0);
        info_out->tile_m = 32u;
        info_out->tile_n = 32u;
        info_out->tile_k = 32u;
        info_out->simd_k = 16u;
        info_out->lanes_n = 16u;
        info_out->dma_bytes = 32u;
        info_out->feature_mask = 0x0fu;
        info_out->feature_mask_any = 0x0fu;
        info_out->dtype_mask = 0x66u;
        info_out->mem_is_device_local = 1u;
        info_out->pci_link_speed_mts = 8000u;
        info_out->pci_link_width = 1u;
        info_out->pci_max_link_speed_mts = 8000u;
        info_out->pci_max_link_width = 4u;
        info_out->mem_total_bytes = 4294967296ULL;
        info_out->onchip_total_bytes = 262144ULL;
    } else {
        strcpy(info_out->uri, "npu://1");
        strcpy(info_out->name, "fake-npu-plat");
        info_out->bus_type = (uint32_t)LITENPU_MONITOR_BUS_PLATFORM;
        info_out->dev_index = 1u;
        info_out->num_cores = fake_cores_for(1);
        info_out->tile_m = 16u;
        info_out->tile_n = 16u;
        info_out->tile_k = 16u;
        info_out->simd_k = 8u;
        info_out->lanes_n = 8u;
        info_out->dma_bytes = 32u;
        info_out->feature_mask = 0x07u;
        info_out->feature_mask_any = 0x07u;
        info_out->dtype_mask = 0x66u;
        info_out->mem_is_device_local = 0u;
        info_out->mem_total_bytes = 2147483648ULL;
        info_out->onchip_total_bytes = 65536ULL;
    }
    return LITENPU_OK;
}

static uint64_t fake_env_u64(const char *env_name)
{
    const char *e = getenv(env_name);
    char *end = NULL;
    unsigned long long v;

    if (e == NULL || e[0] == '\0') {
        return 0ULL;
    }
    v = strtoull(e, &end, 0);
    if (end == e || *end != '\0') {
        return 0ULL;
    }
    return (uint64_t)v;
}

int litenpu_monitor_get_hw_info(litenpu_monitor_t *mon, litenpu_hw_info_t *out)
{
    char name[64];
    const char *flags_env;
    uint64_t clk;
    uint64_t sys_clk;
    uint32_t flags;

    if (mon == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fake_init();
    if (fake_fail_match("FAKE_MONITOR_FAIL_HW_INFO", mon->idx)) {
        return fake_err_code();
    }
    memset(out, 0, sizeof(*out));
    out->abi_version = LITENPU_HW_INFO_ABI_VERSION;
    out->struct_size = (uint32_t)sizeof(*out);
    out->num_cores = fake_cores_for(mon->idx);

    (void)snprintf(name, sizeof(name), "FAKE_MONITOR_DEV%d_CLK_HZ", mon->idx);
    clk = fake_env_u64(name);
    (void)snprintf(name, sizeof(name), "FAKE_MONITOR_DEV%d_SYS_CLK_HZ", mon->idx);
    sys_clk = fake_env_u64(name);
    (void)snprintf(name, sizeof(name), "FAKE_MONITOR_DEV%d_HW_FLAGS", mon->idx);
    flags_env = getenv(name);
    flags = (clk > 0ULL) ? (uint32_t)LITENPU_HW_INFO_FLAG_CLOCKS_VALID : 0u;
    if (flags_env != NULL && flags_env[0] != '\0') {
        flags = (uint32_t)strtoul(flags_env, NULL, 0);
    }
    out->info_flags = flags;
    out->npu_clk_hz = clk;
    out->sys_clk_hz = sys_clk;
    if (mon->idx == 0) {
        out->tile_m = 32u;
        out->tile_n = 32u;
        out->tile_k = 32u;
    } else {
        out->tile_m = 16u;
        out->tile_n = 16u;
        out->tile_k = 16u;
    }
    return LITENPU_OK;
}

int litenpu_monitor_query(litenpu_monitor_t *mon, litenpu_monitor_snapshot_t *snapshot_out)
{
    fake_dev_t *s;
    uint32_t nc;
    uint64_t total;
    uint64_t freeb;

    if (mon == NULL || snapshot_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fake_init();
    if (fake_fail_match("FAKE_MONITOR_FAIL_QUERY", mon->idx)) {
        return fake_err_code();
    }
    s = &g_dev[mon->idx];
    memset(snapshot_out, 0, sizeof(*snapshot_out));
    nc = fake_cores_for(mon->idx);
    snapshot_out->timestamp_ns = s->ts_ns;
    snapshot_out->num_cores = nc;
    snapshot_out->bus_type = (mon->idx == 0)
        ? (uint32_t)LITENPU_MONITOR_BUS_PCI
        : (uint32_t)LITENPU_MONITOR_BUS_PLATFORM;
    total = (mon->idx == 0) ? 4294967296ULL : 2147483648ULL;
    freeb = (mon->idx == 0) ? 3221225472ULL : 1610612736ULL;
    snapshot_out->mem_total_bytes = total;
    snapshot_out->mem_free_bytes = freeb;
    snapshot_out->mem_used_bytes = total - freeb;
    snapshot_out->h2c_bytes = s->h2c;
    snapshot_out->c2h_bytes = s->c2h;
    snapshot_out->submitted_jobs = s->submitted;
    snapshot_out->completed_jobs = s->completed;
    snapshot_out->failed_jobs = s->failed;
    snapshot_out->active_jobs = s->active;
    snapshot_out->peak_qdepth = s->peak_qdepth;
    snapshot_out->watchdog_resets = s->watchdog;
    for (uint32_t c = 0u; c < nc; ++c) {
        snapshot_out->cores[c].busy_cycles = s->busy[c];
        snapshot_out->cores[c].completed_jobs = s->completed + (uint64_t)c;
        snapshot_out->cores[c].active_jobs = (c == 0u) ? 1u : 2u;
        snapshot_out->cores[c].in_flight_descs = (mon->idx == 0) ? (4u + c) : (2u + c);
        snapshot_out->cores[c].queued_descs = c;
        snapshot_out->cores[c].watchdog_resets = (c == 1u) ? 1u : 0u;
        snapshot_out->cores[c].reset_epoch = 0u;
    }
    if (s->qcount == 1u) {
        if (getenv("FAKE_MONITOR_RESET_EPOCH_ON_SAMPLE2") != NULL) {
            s->reset_epoch_bump = 1u;
        }
        if (getenv("FAKE_MONITOR_WATCHDOG_ON_SAMPLE2") != NULL) {
            s->watchdog_bump = 1u;
        }
    }
    if (s->reset_epoch_bump != 0u) {
        snapshot_out->cores[0].reset_epoch = s->reset_epoch_bump;
    }
    if (s->watchdog_bump != 0u) {
        snapshot_out->watchdog_resets = s->watchdog + s->watchdog_bump;
        snapshot_out->cores[0].watchdog_resets += s->watchdog_bump;
    }
    if (mon->idx == 0u && s->qcount == 1u) {
        if (getenv("FAKE_MONITOR_DROP_H2C_ON_SAMPLE2") != NULL) {
            snapshot_out->h2c_bytes = 500000ULL;
        }
        if (getenv("FAKE_MONITOR_DROP_CORE_BUSY_ON_SAMPLE2") != NULL) {
            snapshot_out->cores[0].busy_cycles = 4000000ULL;
        }
        if (getenv("FAKE_MONITOR_BUSY_SPIKE_SAMPLE2") != NULL) {
            s->busy[0] += 20000000ULL;
            snapshot_out->cores[0].busy_cycles = s->busy[0];
        }
        if (getenv("FAKE_MONITOR_PCIE_OVER_CAP_SAMPLE2") != NULL) {
            s->h2c += 200000000ULL;
            snapshot_out->h2c_bytes = s->h2c;
        }
    }
    s->qcount += 1u;

    if (mon->idx == 0) {
        s->ts_ns += 100000000ULL;
        s->h2c += 125000ULL;
        s->c2h += 25000ULL;
        s->busy[0] += 1000000ULL;
        s->busy[1] += 5000000ULL;
        s->submitted += 3ULL;
        s->completed += 2ULL;
        s->active = (s->active + 1u) % 3u;
    } else {
        s->ts_ns += 100000000ULL;
        s->h2c += 12500ULL;
        s->c2h += 2500ULL;
        s->busy[0] += 1000000ULL;
        s->busy[1] += 2000000ULL;
        s->busy[2] += 3000000ULL;
        s->busy[3] += 4000000ULL;
        s->submitted += 1ULL;
        s->completed += 1ULL;
    }
    return LITENPU_OK;
}

int litenpu_monitor_query_clients(litenpu_monitor_t *mon, litenpu_monitor_client_t *clients_out,
                                  uint32_t max_clients, uint32_t *count_out)
{
    fake_dev_t *s;
    litenpu_monitor_client_t rows[3];
    uint32_t ncopy;
    uint32_t nrows = 3u;
    bool hide_proc_b;

    if (mon == NULL || count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *count_out = 0u;
    if (max_clients > 0u && clients_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (fake_fail_match("FAKE_MONITOR_FAIL_QUERY", mon->idx)) {
        return fake_err_code();
    }
    if (mon->idx == 1) {
        return LITENPU_OK;
    }
    fake_init();
    s = &g_dev[0];
    if (getenv("FAKE_MONITOR_FAIL_CLIENTS_SAMPLE2") != NULL && s->qcount >= 2u) {
        return LITENPU_ERR_IO;
    }
    if (max_clients == 0u || clients_out == NULL) {
        hide_proc_b = (getenv("FAKE_MONITOR_HIDE_PROC_B_SAMPLE1") != NULL &&
                       s->qcount == 1u);
        *count_out = hide_proc_b ? 2u : 3u;
        return LITENPU_OK;
    }
    memset(rows, 0, sizeof(rows));

    rows[0].pid = 1001u;
    rows[0].open_fds = 1u;
    strcpy(rows[0].comm, "proc_a");
    rows[0].active_jobs = 1u;
    rows[0].memory_bytes = 268435456ULL;
    rows[0].bo_count = 3ULL;
    rows[0].submitted_jobs = 20ULL;
    rows[0].completed_jobs = 18ULL;
    rows[0].failed_jobs = 0ULL;
    rows[0].per_core_busy_cycles[0] = s->cli_busy[0][0];
    rows[0].per_core_busy_cycles[1] = s->cli_busy[0][1];
    rows[0].per_core_active_jobs[0] = 1u;

    rows[1].pid = 2002u;
    rows[1].open_fds = 2u;
    strcpy(rows[1].comm, "proc_b");
    rows[1].active_jobs = 2u;
    rows[1].memory_bytes = 536870912ULL;
    rows[1].bo_count = 5ULL;
    rows[1].submitted_jobs = 40ULL;
    rows[1].completed_jobs = 38ULL;
    rows[1].failed_jobs = 0ULL;
    rows[1].per_core_busy_cycles[0] = s->cli_busy[1][0];
    rows[1].per_core_busy_cycles[1] = s->cli_busy[1][1];
    rows[1].per_core_active_jobs[0] = 1u;
    rows[1].per_core_active_jobs[1] = 1u;

    rows[2].pid = (uint32_t)getpid();
    rows[2].open_fds = 1u;
    strcpy(rows[2].comm, "litenpu_monitor");
    rows[2].active_jobs = 0u;
    rows[2].memory_bytes = 12345ULL;
    rows[2].bo_count = 1ULL;
    rows[2].per_core_busy_cycles[0] = s->cli_busy[2][0];
    rows[2].per_core_busy_cycles[1] = s->cli_busy[2][1];

    hide_proc_b = (getenv("FAKE_MONITOR_HIDE_PROC_B_SAMPLE1") != NULL &&
                   s->qcount == 1u);
    if (hide_proc_b) {
        rows[1] = rows[2];
        nrows = 2u;
    }
    *count_out = nrows;
    ncopy = (max_clients < nrows) ? max_clients : nrows;
    for (uint32_t i = 0u; i < ncopy; ++i) {
        clients_out[i] = rows[i];
    }

    s->cli_busy[0][0] += 5000000ULL;
    s->cli_busy[1][0] += 2000000ULL;
    s->cli_busy[1][1] += 4000000ULL;
    s->cli_busy[2][0] += 1000000ULL;
    s->cli_busy[2][1] += 1000000ULL;
    return LITENPU_OK;
}
'''

_TOP_KEYS = {
    "schema_version", "interval_ms", "samples", "npu_hz", "npu_hz_estimated",
    "timestamp_ns", "devices",
}
_DEVICE_KEYS = {
    "uri", "name", "pci_bdf", "bus_type", "dev_index", "num_cores",
    "npu_hz", "npu_hz_estimated", "npu_hz_source",
    "tile_m", "tile_n", "tile_k", "mem_is_device_local",
    "pci_link_speed_mts", "pci_link_width", "pci_max_link_speed_mts", "pci_max_link_width",
    "memory_total_bytes", "memory_used_bytes", "memory_free_bytes", "memory_used_pct",
    "h2c_bytes_per_s", "c2h_bytes_per_s", "pcie_bytes_per_s",
    "pcie_link_capacity_bytes_per_s", "pcie_link_util_pct",
    "h2c_link_util_pct", "c2h_link_util_pct",
    "h2c_total_bytes", "c2h_total_bytes", "utilization_valid", "overall_util_pct",
    "aggregate_util_pct", "clock_warning", "jobs", "cores", "processes", "error",
}
_JOB_KEYS = {
    "submitted", "completed", "failed", "active", "peak_qdepth", "watchdog_resets",
}
_CORE_KEYS = {
    "index", "busy_pct", "active_jobs", "in_flight_descs", "queued_descs",
    "completed_jobs", "watchdog_resets",
}
_PROC_KEYS = {
    "pid", "comm", "open_fds", "memory_bytes", "memory_pct", "bo_count",
    "active_jobs", "util_pct", "per_core_util_pct",
    "submitted_jobs", "completed_jobs", "failed_jobs", "per_core_busy_cycles",
}


def _find_cc() -> str | None:
    cand = os.environ.get("CC", "").strip()
    if cand:
        return shutil.which(cand) or cand
    for name in ("gcc", "cc", "clang"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


class TestMonitorApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("monitor", "phase3", "test_litenpu_monitor_app")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.env = get_tool_env(include_vivado=False)
        cls.env.pop("LITENPU_DEVICE_URI", None)
        cls.env.pop("LITENPU_NPU_HZ", None)
        cls.env.setdefault("LC_ALL", "C")
        cls.cc = _find_cc()
        cls.bin = cls.work / "litenpu_monitor_fake"
        cls.asan_bin = cls.work / "litenpu_monitor_fake_asan"
        cls.compile_proc = None
        cls.asan_compile_proc = None
        if cls.cc is not None:
            fake_c = cls.work / "fake_monitor_api.c"
            fake_c.write_text(_FAKE_MONITOR_C, encoding="utf-8")
            inc = _REPO_ROOT / "driver" / "include"
            app_src = _REPO_ROOT / _APP_REL
            cls.compile_proc = subprocess.run(
                [
                    cls.cc, "-std=c11", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
                    "-D_FILE_OFFSET_BITS=64", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{inc}", str(app_src), str(fake_c), "-lm", "-o", str(cls.bin),
                ],
                cwd=str(_REPO_ROOT), env=cls.env, capture_output=True, text=True,
                timeout=120, check=False,
            )
            cls.asan_compile_proc = subprocess.run(
                [
                    cls.cc, "-std=c11", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
                    "-D_FILE_OFFSET_BITS=64", "-O1", "-g", "-fno-omit-frame-pointer",
                    "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
                    f"-I{inc}", str(app_src), str(fake_c), "-lm", "-o", str(cls.asan_bin),
                ],
                cwd=str(_REPO_ROOT), env=cls.env, capture_output=True, text=True,
                timeout=180, check=False,
            )

    def _require_bin(self) -> Path:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        assert self.compile_proc is not None
        self.assertEqual(
            self.compile_proc.returncode, 0,
            f"litenpu_monitor compile failed:\n{self.compile_proc.stdout}\n"
            f"{self.compile_proc.stderr}",
        )
        self.assertTrue(self.bin.is_file())
        return self.bin

    def _require_asan_bin(self) -> Path:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        assert self.asan_compile_proc is not None
        self.assertEqual(
            self.asan_compile_proc.returncode, 0,
            f"litenpu_monitor ASAN compile failed:\n{self.asan_compile_proc.stdout}\n"
            f"{self.asan_compile_proc.stderr}",
        )
        self.assertTrue(self.asan_bin.is_file())
        return self.asan_bin

    def _run(self, args: list[str], extra_env: dict[str, str] | None = None,
             timeout: int = 15) -> subprocess.CompletedProcess[str]:
        bin_path = self._require_bin()
        env = dict(self.env)
        env.pop("FAKE_MONITOR_LIST_ERROR", None)
        env.pop("FAKE_MONITOR_LIST_EMPTY", None)
        env.pop("FAKE_MONITOR_FAIL_OPEN", None)
        env.pop("FAKE_MONITOR_FAIL_QUERY", None)
        env.pop("FAKE_MONITOR_FAIL_HW_INFO", None)
        env.pop("FAKE_MONITOR_ERR_CODE", None)
        env.pop("FAKE_MONITOR_FAIL_CLIENTS_SAMPLE2", None)
        env.pop("FAKE_MONITOR_RESET_EPOCH_ON_SAMPLE2", None)
        env.pop("FAKE_MONITOR_WATCHDOG_ON_SAMPLE2", None)
        env.pop("FAKE_MONITOR_DROP_H2C_ON_SAMPLE2", None)
        env.pop("FAKE_MONITOR_DROP_CORE_BUSY_ON_SAMPLE2", None)
        env.pop("FAKE_MONITOR_BUSY_SPIKE_SAMPLE2", None)
        env.pop("FAKE_MONITOR_PCIE_OVER_CAP_SAMPLE2", None)
        env.pop("FAKE_MONITOR_HIDE_PROC_B_SAMPLE1", None)
        env.pop("FAKE_MONITOR_DEV0_CORES", None)
        env.pop("FAKE_MONITOR_DEV1_CORES", None)
        for idx in (0, 1):
            for suffix in ("_CLK_HZ", "_SYS_CLK_HZ", "_HW_FLAGS"):
                env.pop(f"FAKE_MONITOR_DEV{idx}{suffix}", None)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [str(bin_path), *args],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=timeout, check=False,
        )

    # ------------------------------------------------------------------ compile/static tests
    def test_01_compile_and_static_contract(self) -> None:
        self._require_bin()
        src_path = _REPO_ROOT / _APP_REL
        text = src_path.read_text(encoding="utf-8")
        # Only public litenpu.h project include; no kernel/UAPI/backend/internal headers.
        includes = re.findall(r'^\s*#\s*include\s+"([^"]+)"', text, flags=re.MULTILINE)
        self.assertEqual(includes, ["litenpu.h"])
        forbidden_tokens = (
            "uapi/", "litenpu_backend", "backend_", "litenpu_linux.h",
            "litenpu_internal.h", "litenpu_driver.h", "litenpu_scheduler",
            "/" + "dev", "/" + "sys",
        )
        for forbidden in forbidden_tokens:
            self.assertNotIn(forbidden, text)
        # App depends only on the seven public monitor functions from litenpu.h.
        allowed_monitor_api = {
            "litenpu_monitor_list_devices", "litenpu_monitor_open",
            "litenpu_monitor_close", "litenpu_monitor_get_info",
            "litenpu_monitor_get_hw_info", "litenpu_monitor_query",
            "litenpu_monitor_query_clients",
        }
        for sym in sorted(allowed_monitor_api):
            self.assertIn(sym, text)
        called_monitor_api = set(
            re.findall(r"\b(litenpu_monitor_[a-z0-9_]+)\s*\(", text))
        self.assertEqual(called_monitor_api, allowed_monitor_api)
        non_monitor_calls = set(
            re.findall(r"\b(litenpu_(?!monitor_)[a-z0-9_]+)\s*\(", text))
        self.assertEqual(non_monitor_calls, set())
        self.assertNotIn("litenpu_get_device_info", text)
        self.assertNotIn("litenpu_get_hw_info", text)
        self.assertEqual(cl.find_absolute_paths_in_text(text, _APP_REL.as_posix()), [])

        pcie_mk = (_REPO_ROOT / "demo" / "pcie_linux" / "Makefile").read_text(encoding="utf-8")
        rv_mk = (_REPO_ROOT / "demo" / "riscv_linux" / "Makefile").read_text(encoding="utf-8")
        self.assertIn("APP_MONITOR", pcie_mk)
        self.assertIn("litenpu_monitor", pcie_mk)
        self.assertIn("TARGET_MONITOR", rv_mk)
        self.assertIn("litenpu_monitor", rv_mk)

        make = shutil.which("make")
        if make is None:
            self.skipTest("make unavailable")
        out_dir = self.work / "make_dry_run"
        pcie_dry = subprocess.run(
            [make, "-n", "-C", str(_REPO_ROOT / "demo" / "pcie_linux"),
             f"OUT_DIR={out_dir}", "apps"],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=60, check=False,
        )
        self.assertEqual(pcie_dry.returncode, 0, pcie_dry.stderr)
        self.assertIn("litenpu_monitor", pcie_dry.stdout)
        self.assertIn("litenpu_monitor_main.c", pcie_dry.stdout)
        rv_dry = subprocess.run(
            [make, "-n", "-C", str(_REPO_ROOT / "demo" / "riscv_linux"),
             f"DRIVER_DIR={out_dir / 'driver'}", f"OUT_DIR={out_dir / 'rv'}", "all"],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=60, check=False,
        )
        self.assertEqual(rv_dry.returncode, 0, rv_dry.stderr)
        self.assertIn("litenpu_monitor", rv_dry.stdout)
        self.assertIn("litenpu_monitor_main.c", rv_dry.stdout)

    # ------------------------------------------------------------------ CLI/help/version
    def test_02_help_version_and_usage_errors(self) -> None:
        p = self._run(["--help"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("\x1b", p.stdout)
        for token in (
            "--uri", "--interval-ms", "--npu-hz", "--once", "--json", "--samples",
            "--list", "--sort", "--no-color", "--ascii", "--version", "-h", "--help",
            "LITENPU_DEVICE_URI", "LITENPU_NPU_HZ", "1..60000", "util|mem|pid|name",
            "100000000", "Tab", "Shift-Tab", "Left / Right", "Esc",
            "q", "s", "p", "r", "a", "h", "?",
            "schema_version 2", "aggregate_util_pct", "npu_hz_estimated",
            "npu_hz_source", "hardware info", "hw-info", "cli|env|hw-info|assumed",
            "overall_util_pct", "pcie_link_capacity_bytes_per_s",
            "pcie_link_util_pct", "h2c_link_util_pct", "c2h_link_util_pct",
            "per-direction", "(assumed)",
            "Overall(avg/core)", "Aggregate(sum)",
        ):
            self.assertIn(token, p.stdout, f"help missing {token!r}")
        p = self._run(["--version"])
        self.assertEqual(p.returncode, 0)
        self.assertRegex(p.stdout.strip(), r"^litenpu_monitor \d+\.\d+\.\d+$")

        bad_cases = [
            ["--bogus"],
            ["positional"],
            ["--interval-ms", "0"],
            ["--interval-ms", "60001"],
            ["--interval-ms", "abc"],
            ["--interval-ms=0"],
            ["--interval-ms"],
            ["--samples", "0"],
            ["--samples", "x"],
            ["--npu-hz", "0"],
            ["--npu-hz", "-5"],
            ["--npu-hz", "abc"],
            ["--sort", "bogus"],
            ["--uri"],
            ["--uri", ""],
            ["--uri", "--json"],
            ["--sort", "--ascii"],
            ["--interval-ms", "--once"],
            ["--uri"] + sum((["--uri", "npu://0"] for _ in range(17)), []),
        ]
        for args in bad_cases:
            with self.subTest(args=args[:2]):
                p = self._run(args)
                self.assertEqual(p.returncode, 2, f"args={args} stdout={p.stdout!r} stderr={p.stderr!r}")
                self.assertIn("Usage:", p.stderr)

    # ------------------------------------------------------------------ list
    def test_03_list_and_enumeration_errors(self) -> None:
        p = self._run(["--list", "--no-color"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("\x1b", p.stdout)
        lines = [line for line in p.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2, p.stdout)
        self.assertIn("npu://0", lines[0])
        self.assertIn("npu", lines[0])
        self.assertIn("pci", lines[0])
        self.assertIn("0000:1f:00.0", lines[0])
        self.assertIn("npu://1", lines[1])
        self.assertIn("platform", lines[1])

        p = self._run(["--list"], {"FAKE_MONITOR_LIST_ERROR": "1",
                                   "FAKE_MONITOR_ERR_CODE": "NOT_FOUND"})
        self.assertEqual(p.returncode, 1)
        self.assertIn("NOT_FOUND", p.stderr)
        self.assertIn("enumeration failed", p.stderr)
        self.assertEqual(p.stdout, "")

        p = self._run(["--list"], {"FAKE_MONITOR_LIST_ERROR": "1",
                                   "FAKE_MONITOR_ERR_CODE": "UNSUPPORTED_OP"})
        self.assertEqual(p.returncode, 1)
        self.assertIn("UNSUPPORTED_OP", p.stderr)
        self.assertIn("rebuild and load", p.stderr)
        self.assertIn("kernel module", p.stderr)
        self.assertEqual(p.stdout, "")

        p = self._run(["--list"], {"FAKE_MONITOR_LIST_EMPTY": "1"})
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")
        self.assertIn("no LiteNPU devices", p.stderr)

    # ------------------------------------------------------------------ JSON schema/math
    def test_04_json_schema_rates_util_and_processes(self) -> None:
        bin_path = self._require_bin()
        env = dict(self.env)
        proc = subprocess.Popen(
            [str(bin_path), "--json", "--samples", "3", "--interval-ms", "20",
             "--npu-hz", "100000000"],
            cwd=str(_REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        out, err = proc.communicate(timeout=15)
        self.assertEqual(proc.returncode, 0, err)
        self.assertEqual(err, "")
        self.assertNotIn("\x1b", out)
        data = json.loads(out)
        self.assertEqual(set(data.keys()), _TOP_KEYS)
        self.assertEqual(data["schema_version"], 2)
        self.assertEqual(data["interval_ms"], 20)
        self.assertEqual(data["samples"], 3)
        self.assertAlmostEqual(float(data["npu_hz"]), 100000000.0)
        self.assertIs(data["npu_hz_estimated"], False)
        self.assertGreater(int(data["timestamp_ns"]), 0)
        self.assertEqual(len(data["devices"]), 2)

        d0 = data["devices"][0]
        self.assertEqual(set(d0.keys()), _DEVICE_KEYS)
        self.assertEqual(d0["uri"], "npu://0")
        self.assertEqual(d0["name"], "fake-npu-pci")
        self.assertEqual(d0["pci_bdf"], "0000:1f:00.0")
        self.assertEqual(d0["bus_type"], "pci")
        self.assertEqual(d0["dev_index"], 0)
        self.assertEqual(d0["num_cores"], 2)
        self.assertEqual(d0["npu_hz"], 100000000)
        self.assertIs(d0["npu_hz_estimated"], False)
        self.assertEqual(d0["npu_hz_source"], "cli")
        self.assertEqual((d0["tile_m"], d0["tile_n"], d0["tile_k"]), (32, 32, 32))
        self.assertEqual(d0["mem_is_device_local"], 1)
        self.assertEqual(d0["pci_link_speed_mts"], 8000)
        self.assertEqual(d0["pci_link_width"], 1)
        self.assertEqual(d0["pci_max_link_speed_mts"], 8000)
        self.assertEqual(d0["pci_max_link_width"], 4)
        self.assertEqual(d0["memory_total_bytes"], 4294967296)
        self.assertEqual(d0["memory_used_bytes"], 1073741824)
        self.assertEqual(d0["memory_free_bytes"], 3221225472)
        self.assertAlmostEqual(d0["memory_used_pct"], 25.0, places=4)
        self.assertAlmostEqual(d0["h2c_bytes_per_s"], 1250000.0, delta=1.0)
        self.assertAlmostEqual(d0["c2h_bytes_per_s"], 250000.0, delta=1.0)
        self.assertAlmostEqual(d0["pcie_bytes_per_s"], 1500000.0, delta=1.0)
        expected_capacity = (8000.0 * 1.0e6 / 8.0) * 1.0
        self.assertAlmostEqual(d0["pcie_link_capacity_bytes_per_s"],
                               expected_capacity, delta=1.0)
        expected_h2c_util = 1250000.0 / expected_capacity * 100.0
        expected_c2h_util = 250000.0 / expected_capacity * 100.0
        expected_link_util = max(expected_h2c_util, expected_c2h_util)
        self.assertAlmostEqual(d0["h2c_link_util_pct"], expected_h2c_util, places=4)
        self.assertAlmostEqual(d0["c2h_link_util_pct"], expected_c2h_util, places=4)
        self.assertAlmostEqual(d0["pcie_link_util_pct"], expected_link_util, places=4)
        self.assertGreater(d0["h2c_total_bytes"], 0)
        self.assertGreater(d0["c2h_total_bytes"], 0)
        self.assertIs(d0["utilization_valid"], True)
        self.assertAlmostEqual(d0["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(d0["aggregate_util_pct"], 60.0, places=4)
        self.assertIs(d0["clock_warning"], False)
        self.assertEqual(set(d0["jobs"].keys()), _JOB_KEYS)
        self.assertIsInstance(d0["jobs"]["submitted"], int)
        self.assertGreater(d0["jobs"]["submitted"], 0)
        self.assertEqual(len(d0["cores"]), 2)
        for idx, expected in ((0, 10.0), (1, 50.0)):
            core = d0["cores"][idx]
            self.assertEqual(set(core.keys()), _CORE_KEYS)
            self.assertEqual(core["index"], idx)
            self.assertAlmostEqual(core["busy_pct"], expected, places=4)
            self.assertEqual(core["in_flight_descs"], 4 + idx)
            self.assertEqual(core["queued_descs"], idx)
            self.assertEqual(core["watchdog_resets"], 1 if idx == 1 else 0)
        self.assertIsNone(d0["error"])

        self.assertEqual(len(d0["processes"]), 2)
        comms = [p["comm"] for p in d0["processes"]]
        pids = [p["pid"] for p in d0["processes"]]
        self.assertEqual(comms, ["proc_b", "proc_a"])
        self.assertEqual(pids, [2002, 1001])
        self.assertNotIn(proc.pid, pids)
        self.assertNotIn("litenpu_monitor", comms)
        pb, pa = d0["processes"]
        for row in d0["processes"]:
            self.assertEqual(set(row.keys()), _PROC_KEYS)
            self.assertEqual(len(row["per_core_util_pct"]), 2)
            self.assertEqual(len(row["per_core_busy_cycles"]), 2)
        self.assertAlmostEqual(pb["util_pct"], 30.0, places=4)
        self.assertAlmostEqual(pb["per_core_util_pct"][0], 20.0, places=4)
        self.assertAlmostEqual(pb["per_core_util_pct"][1], 40.0, places=4)
        self.assertEqual(pb["memory_bytes"], 536870912)
        self.assertAlmostEqual(pb["memory_pct"], 12.5, places=4)
        self.assertEqual(pb["bo_count"], 5)
        self.assertEqual(pb["active_jobs"], 2)
        self.assertEqual(pb["open_fds"], 2)
        self.assertEqual(pb["submitted_jobs"], 40)
        self.assertEqual(pb["completed_jobs"], 38)
        self.assertEqual(pb["failed_jobs"], 0)
        self.assertGreater(pb["per_core_busy_cycles"][0], 0)
        self.assertAlmostEqual(pa["util_pct"], 25.0, places=4)
        self.assertAlmostEqual(pa["per_core_util_pct"][0], 50.0, places=4)
        self.assertAlmostEqual(pa["per_core_util_pct"][1], 0.0, places=4)
        self.assertEqual(pa["memory_bytes"], 268435456)
        self.assertAlmostEqual(pa["memory_pct"], 6.25, places=4)

        d1 = data["devices"][1]
        self.assertEqual(set(d1.keys()), _DEVICE_KEYS)
        self.assertEqual(d1["uri"], "npu://1")
        self.assertEqual(d1["name"], "fake-npu-plat")
        self.assertEqual(d1["bus_type"], "platform")
        self.assertEqual(d1["num_cores"], 4)
        self.assertEqual(d1["npu_hz"], 100000000)
        self.assertIs(d1["npu_hz_estimated"], False)
        self.assertEqual(d1["npu_hz_source"], "cli")
        self.assertIsNone(d1["pcie_link_capacity_bytes_per_s"])
        self.assertIsNone(d1["h2c_link_util_pct"])
        self.assertIsNone(d1["c2h_link_util_pct"])
        self.assertIsNone(d1["pcie_link_util_pct"])
        self.assertIs(d1["utilization_valid"], True)
        self.assertAlmostEqual(d1["overall_util_pct"], 25.0, places=4)
        self.assertAlmostEqual(d1["aggregate_util_pct"], 100.0, places=4)
        self.assertEqual([round(c["busy_pct"], 1) for c in d1["cores"]],
                         [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(d1["processes"], [])
        self.assertIsNone(d1["error"])

    def test_05_single_sample_and_sorting(self) -> None:
        p = self._run(["--json", "--samples", "1", "--npu-hz", "100000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(data["samples"], 1)
        self.assertEqual(len(data["devices"]), 2)
        for dev in data["devices"]:
            self.assertIs(dev["utilization_valid"], False)
            self.assertAlmostEqual(dev["overall_util_pct"], 0.0)
            self.assertAlmostEqual(dev["aggregate_util_pct"], 0.0)
            self.assertAlmostEqual(dev["h2c_bytes_per_s"], 0.0)
            self.assertAlmostEqual(dev["c2h_bytes_per_s"], 0.0)
            self.assertAlmostEqual(dev["pcie_bytes_per_s"], 0.0)
            self.assertIsNone(dev["pcie_link_util_pct"])
            self.assertIsNone(dev["h2c_link_util_pct"])
            self.assertIsNone(dev["c2h_link_util_pct"])
            self.assertEqual(dev["memory_total_bytes"] > 0, True)
            self.assertTrue(all(c["busy_pct"] == 0.0 for c in dev["cores"]))
            for row in dev["processes"]:
                self.assertEqual(row["util_pct"], 0.0)
                self.assertTrue(all(v == 0.0 for v in row["per_core_util_pct"]))
        # Capacity stays available on warmup when link info is valid; non-PCI is null.
        self.assertAlmostEqual(data["devices"][0]["pcie_link_capacity_bytes_per_s"],
                               1.0e9, delta=1.0)
        self.assertIsNone(data["devices"][1]["pcie_link_capacity_bytes_per_s"])
        # Memory/process raw data is still populated on the warmup sample.
        self.assertEqual(len(data["devices"][0]["processes"]), 2)
        self.assertEqual(data["devices"][0]["processes"][0]["memory_bytes"],
                         536870912)

        for sort_key, expected_pids in (
            ("pid", [1001, 2002]),
            ("mem", [2002, 1001]),
            ("name", [1001, 2002]),
            ("util", [2002, 1001]),
        ):
            with self.subTest(sort=sort_key):
                p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                               "--npu-hz", "100000000", "--sort", sort_key])
                self.assertEqual(p.returncode, 0, p.stderr)
                data = json.loads(p.stdout)
                got = [row["pid"] for row in data["devices"][0]["processes"]]
                self.assertEqual(got, expected_pids)

    # ------------------------------------------------------------------ text --once
    def test_06_once_text_ascii_no_ansi(self) -> None:
        p = self._run(["--once", "--ascii", "--no-color", "--samples", "2",
                       "--interval-ms", "15", "--npu-hz", "100000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        self.assertNotIn("\x1b", p.stdout)
        self.assertTrue(all(ord(ch) < 128 for ch in p.stdout),
                        "ASCII mode emitted non-ASCII characters")
        for token in (
            "LiteNPU Monitor", "Device [1/2] npu://0", "Device [2/2] npu://1",
            "fake-npu-pci", "fake-npu-plat", "0000:1f:00.0",
            "Memory", "PCIe", "NPU Utilization", "Overall(avg/core)",
            "Aggregate(sum)", "Tile 0", "Tile 1",
            "Processes (2)", "proc_a", "proc_b", "No active processes",
            "H2C", "C2H", "Total", "30.0%", "60.0%", "10.0%", "50.0%",
            "Capacity", "per direction (raw line rate)",
            "N/A (platform bus)",
        ):
            self.assertIn(token, p.stdout, f"once output missing {token!r}")
        # Wide ASCII bars: memory 48, overall 60, tile 36 cells.
        mem_line = next(line for line in p.stdout.splitlines() if "Memory:" in line)
        self.assertRegex(mem_line, r"Memory: \[[#-]{46}\]")
        overall_line = next(line for line in p.stdout.splitlines()
                            if "Overall(avg/core)" in line)
        self.assertRegex(overall_line, r"Overall\(avg/core\) \[[#-]{58}\]")
        self.assertIn("Aggregate(sum)  60.0%", overall_line)
        tile_line = next(line for line in p.stdout.splitlines() if "Tile 0" in line)
        self.assertRegex(tile_line, r"Tile 0 \[[#-]{34}\]")
        pcie_line = next(line for line in p.stdout.splitlines() if "  PCIe:" in line)
        self.assertIn("Capacity 954 MiB/s per direction (raw line rate)", pcie_line)
        # Profiling/monitor self row must be filtered from text too.
        self.assertNotIn("litenpu_monitor", p.stdout)

        p = self._run(["--once", "--npu-hz", "100000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("\x1b", p.stdout)
        self.assertIn("warming up", p.stdout)

        # Unicode-wide bars still fit their buffers and preserve widths.
        p = self._run(["--once", "--no-color", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        uni_mem = next(line for line in p.stdout.splitlines() if "Memory:" in line)
        white = "\u2588"
        light = "\u2591"
        self.assertIn("Memory: [", uni_mem)
        self.assertEqual(uni_mem.count(white) + uni_mem.count(light), 46)
        uni_overall = next(line for line in p.stdout.splitlines()
                           if "Overall(avg/core)" in line)
        self.assertEqual(uni_overall.count(white) + uni_overall.count(light), 58)
        uni_tile = next(line for line in p.stdout.splitlines() if "Tile 0" in line)
        self.assertEqual(uni_tile.count(white) + uni_tile.count(light), 34)

    # ------------------------------------------------------------------ env & fallback
    def test_07_env_uri_hz_and_enumeration_fallback(self) -> None:
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"],
                      {"LITENPU_DEVICE_URI": "npu://1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual([d["uri"] for d in data["devices"]], ["npu://1"])

        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"],
                      {"LITENPU_NPU_HZ": "100000000"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertAlmostEqual(float(data["npu_hz"]), 100000000.0)
        self.assertIs(data["npu_hz_estimated"], False)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "env")
        self.assertIs(data["devices"][0]["npu_hz_estimated"], False)
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)

        p = self._run(["--json", "--samples", "1"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        self.assertIn("100 MHz", p.stderr)
        data = json.loads(p.stdout)
        self.assertAlmostEqual(float(data["npu_hz"]), 100000000.0)
        self.assertIs(data["npu_hz_estimated"], True)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "assumed")
        self.assertIs(data["devices"][0]["npu_hz_estimated"], True)

        # Estimated clock alone must not emit !clk or clock_warning.
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("!clk", p.stderr)
        data = json.loads(p.stdout)
        self.assertIs(data["npu_hz_estimated"], True)
        self.assertIs(data["devices"][0]["clock_warning"], False)
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)
        p = self._run(["--once", "--samples", "2", "--interval-ms", "10"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("(assumed)", p.stdout)
        self.assertNotIn("!clk", p.stdout)
        self.assertNotIn("!clk", p.stderr)

        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000", "--uri", "npu://0", "--uri", "npu://1"])
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual([d["uri"] for d in data["devices"]], ["npu://0", "npu://1"])

        # Enumeration failure falls back to opening npu://0.
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"],
                      {"FAKE_MONITOR_LIST_ERROR": "1", "FAKE_MONITOR_ERR_CODE": "NOT_FOUND"})
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual([d["uri"] for d in data["devices"]], ["npu://0"])

    # ------------------------------------------------------------------ error paths
    def test_08_error_paths_open_and_query(self) -> None:
        p = self._run(["--once", "--npu-hz", "100000000"],
                      {"FAKE_MONITOR_FAIL_OPEN": "all",
                       "FAKE_MONITOR_ERR_CODE": "NOT_FOUND"})
        self.assertEqual(p.returncode, 1)
        self.assertIn("LITENPU_ERR_NOT_FOUND", p.stderr)
        self.assertIn("could be opened", p.stderr)

        p = self._run(["--once", "--npu-hz", "100000000"],
                      {"FAKE_MONITOR_FAIL_OPEN": "all",
                       "FAKE_MONITOR_ERR_CODE": "UNSUPPORTED_OP"})
        self.assertEqual(p.returncode, 1)
        self.assertIn("LITENPU_ERR_UNSUPPORTED_OP", p.stderr)
        self.assertIn("kernel module", p.stderr)

        p = self._run(["--json", "--samples", "1", "--npu-hz", "100000000"],
                      {"FAKE_MONITOR_FAIL_QUERY": "all",
                       "FAKE_MONITOR_ERR_CODE": "UNSUPPORTED_OP"})
        self.assertEqual(p.returncode, 1)
        self.assertIn("UNSUPPORTED_OP", p.stderr)
        self.assertIn("rebuild and load", p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(len(data["devices"]), 2)
        for dev in data["devices"]:
            self.assertIsNotNone(dev["error"])
            self.assertIn("UNSUPPORTED_OP", dev["error"])
            self.assertIs(dev["utilization_valid"], False)
            self.assertIsNone(dev["pcie_link_util_pct"])
            self.assertEqual(dev["processes"], [])
            self.assertAlmostEqual(dev["pcie_bytes_per_s"], 0.0)

        # Partial multi-device open failure continues with a warning.
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"],
                      {"FAKE_MONITOR_FAIL_OPEN": "1", "FAKE_MONITOR_ERR_CODE": "IO"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        self.assertIn("npu://1", p.stderr)
        self.assertIn("LITENPU_ERR_IO", p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual([d["uri"] for d in data["devices"]], ["npu://0"])
        self.assertIs(data["devices"][0]["utilization_valid"], True)

    # ------------------------------------------------------------------ PTY TUI smoke
    def _run_pty(self, args: list[str], cols: int, rows: int,
                 keys: list[tuple[bytes, float]], resize: tuple[int, int] | None = None,
                 marker: bytes = b"Processes", bin_path: Path | None = None,
                 extra_env: dict[str, str] | None = None,
                 settle: float = 0.0) -> bytes:
        try:
            import fcntl
            import pty
            import select
            import termios
        except ImportError:
            self.skipTest("pty module unavailable")
        if bin_path is None:
            bin_path = self._require_bin()
        try:
            master, slave = pty.openpty()
        except OSError as exc:
            self.skipTest(f"pty unavailable: {exc}")
        try:
            ws = struct.pack("HHHH", rows, cols, 0, 0)
            fcntl.ioctl(slave, termios.TIOCSWINSZ, ws)
            env = dict(self.env)
            if extra_env:
                env.update(extra_env)
            env["TERM"] = "xterm-256color"
            proc = subprocess.Popen(
                [str(bin_path), *args],
                cwd=str(_REPO_ROOT), env=env, stdin=slave, stdout=slave, stderr=slave,
                close_fds=True,
            )
            os.close(slave)
            slave = -1
            os.set_blocking(master, False)
            out = bytearray()

            def drain(duration: float) -> None:
                end = time.monotonic() + duration
                while True:
                    left = end - time.monotonic()
                    if left <= 0:
                        break
                    rlist, _, _ = select.select([master], [], [], min(left, 0.05))
                    if not rlist:
                        continue
                    try:
                        chunk = os.read(master, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    out.extend(chunk)

            def wait_for(needle: bytes, timeout: float) -> bool:
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    drain(0.05)
                    if needle in out:
                        return True
                    if proc.poll() is not None:
                        break
                return needle in out

            found = wait_for(marker, 4.0)
            self.assertTrue(found, f"marker {marker!r} not seen in TUI output")
            self.assertIn(b"LiteNPU", out)
            self.assertIn(b"\x1b[?1049h", out)
            self.assertIn(b"\x1b[?25l", out)
            if settle > 0.0:
                drain(settle)
            if resize is not None:
                fcntl.ioctl(master, termios.TIOCSWINSZ,
                            struct.pack("HHHH", resize[1], resize[0], 0, 0))
                os.kill(proc.pid, signal.SIGWINCH)
            for payload, pause in keys:
                if proc.poll() is not None:
                    break
                try:
                    os.write(master, payload)
                except OSError:
                    break
                drain(pause)
            deadline = time.monotonic() + 5.0
            while proc.poll() is None and time.monotonic() < deadline:
                drain(0.05)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            drain(0.1)
            self.assertEqual(proc.returncode, 0, f"TUI exited rc={proc.returncode}")
            out_bytes = bytes(out)
            self.assertIn(b"\x1b[?25h", out_bytes)
            self.assertIn(b"\x1b[?1049l", out_bytes)
            return out_bytes
        finally:
            if slave >= 0:
                os.close(slave)
            try:
                os.close(master)
            except OSError:
                pass

    @staticmethod
    def _tui_ascii_frames(out: bytes, cols: int, rows: int) -> list[list[str]]:
        frames: list[list[str]] = []
        for raw in out.split(b"\x1b[H")[1:]:
            clean = re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"", raw)
            text = clean.decode("utf-8", errors="replace")
            lines = [line.rstrip("\r") for line in text.split("\n")]
            while lines and lines[-1] == "":
                lines.pop()
            if len(lines) != rows:
                continue
            if not lines or "LiteNPU" not in lines[0]:
                continue
            if not all(len(line) == cols for line in lines):
                continue
            frames.append(lines)
        return frames

    @staticmethod
    def _bar_width(line: str) -> int | None:
        match = re.search(r"\[([#-]+)\]", line)
        if match is None:
            return None
        return len(match.group(1)) + 2

    def test_09_pty_tui_ascii_no_color_keys_and_restore(self) -> None:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        out = self._run_pty(
            ["--interval-ms", "30", "--ascii", "--no-color", "--npu-hz", "100000000"],
            100, 30,
            keys=[(b"\t", 0.15), (b"s", 0.15), (b"h", 0.25), (b"q", 0.2)],
        )
        self.assertIn(b"NPU Utilization", out)
        self.assertIn(b"Memory", out)
        self.assertIn(b"PCIe", out)
        self.assertIn(b"fake-npu-pci", out)
        self.assertIn(b"Help", out)
        # --no-color must not emit SGR color codes.
        color_sgr = re.compile(rb"\x1b\[[0-9;]*(?:3[0-7]|9[0-7]|38|48)m")
        self.assertIsNone(color_sgr.search(out),
                          "SGR color sequence emitted despite --no-color")
        # ASCII-only frame content (strip CSI sequences first).
        stripped = re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"", out)
        self.assertIsNone(re.search(rb"[\x80-\xff]", stripped),
                          "non-ASCII glyph escaped in --ascii mode")

    def test_10_pty_tui_unicode_color_resize(self) -> None:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        out = self._run_pty(
            ["--interval-ms", "30", "--npu-hz", "100000000"],
            60, 18,
            keys=[(b"\t", 0.2), (b"q", 0.2)],
            resize=(80, 24),
            marker=b"NPU Utilization",
        )
        self.assertIn(b"\x1b[36m", out)  # color SGR present
        self.assertNotIn(b"Terminal too small", out)
        self.assertTrue(any(g in out for g in ("\u2502".encode(), "\u2500".encode(),
                                               "\u2588".encode())),
                        "Unicode box/gauge glyphs not found in default mode")


    def test_11_clock_warning_and_default_non_tty_snapshot(self) -> None:
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "10000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        d0 = data["devices"][0]
        self.assertIs(d0["utilization_valid"], True)
        self.assertIs(d0["clock_warning"], True)
        self.assertAlmostEqual(d0["overall_util_pct"], 100.0, places=4)
        self.assertEqual([round(c["busy_pct"], 1) for c in d0["cores"]], [100.0, 100.0])

        # Non-TTY stdout with no explicit mode defaults to one headless text snapshot.
        p = self._run(["--npu-hz", "100000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("\x1b", p.stdout)
        for token in ("LiteNPU Monitor", "Memory", "PCIe", "NPU Utilization", "Processes"):
            self.assertIn(token, p.stdout)

    def test_12_clients_failure_clears_stale_processes(self) -> None:
        env = {"FAKE_MONITOR_FAIL_CLIENTS_SAMPLE2": "1"}
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        self.assertIn("client query failed", p.stderr)
        data = json.loads(p.stdout)
        d0 = data["devices"][0]
        # Snapshot-derived telemetry is still current/valid; stale process rows are gone.
        self.assertIs(d0["utilization_valid"], True)
        self.assertAlmostEqual(d0["overall_util_pct"], 30.0, places=4)
        self.assertGreater(d0["h2c_bytes_per_s"], 0.0)
        self.assertGreater(d0["memory_used_bytes"], 0)
        self.assertIsNotNone(d0["error"])
        self.assertIn("client query failed", d0["error"])
        self.assertIn("LITENPU_ERR_IO", d0["error"])
        self.assertEqual(d0["processes"], [])
        d1 = data["devices"][1]
        self.assertIsNone(d1["error"])
        self.assertIs(d1["utilization_valid"], True)

        # Single-device case: all devices errored -> exit 1 with error wording.
        p = self._run(["--json", "--uri", "npu://0", "--samples", "2",
                       "--interval-ms", "10", "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 1)
        self.assertIn("error:", p.stderr)
        self.assertIn("client query failed", p.stderr)
        d0 = json.loads(p.stdout)["devices"][0]
        self.assertEqual(d0["processes"], [])
        self.assertIsNotNone(d0["error"])
        self.assertGreater(d0["memory_used_bytes"], 0)
        self.assertAlmostEqual(d0["overall_util_pct"], 30.0, places=4)

    def test_13_reset_epoch_and_watchdog_diagnostics_do_not_reset(self) -> None:
        for env_key in ("FAKE_MONITOR_RESET_EPOCH_ON_SAMPLE2",
                        "FAKE_MONITOR_WATCHDOG_ON_SAMPLE2"):
            with self.subTest(trigger=env_key):
                p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                               "--npu-hz", "100000000"], {env_key: "1"})
                self.assertEqual(p.returncode, 0, p.stderr)
                d0 = json.loads(p.stdout)["devices"][0]
                # Monotonic counters did not decrease: diagnostics changes alone
                # must not reset baselines or zero utilization/rates.
                self.assertIs(d0["utilization_valid"], True)
                self.assertAlmostEqual(d0["overall_util_pct"], 30.0, places=4)
                self.assertAlmostEqual(d0["aggregate_util_pct"], 60.0, places=4)
                self.assertAlmostEqual(d0["h2c_bytes_per_s"], 1250000.0, delta=1.0)
                self.assertAlmostEqual(d0["c2h_bytes_per_s"], 250000.0, delta=1.0)
                self.assertAlmostEqual(d0["pcie_link_capacity_bytes_per_s"],
                                       1.0e9, delta=1.0)
                self.assertAlmostEqual(d0["h2c_link_util_pct"], 0.125, places=4)
                self.assertAlmostEqual(d0["c2h_link_util_pct"], 0.025, places=4)
                self.assertAlmostEqual(d0["pcie_link_util_pct"], 0.125, places=4)
                self.assertEqual([round(c["busy_pct"], 1) for c in d0["cores"]],
                                 [10.0, 50.0])
                self.assertEqual(len(d0["processes"]), 2)
                for row in d0["processes"]:
                    self.assertGreater(row["util_pct"], 0.0)
                if env_key == "FAKE_MONITOR_WATCHDOG_ON_SAMPLE2":
                    self.assertEqual(d0["jobs"]["watchdog_resets"], 1)
                    self.assertEqual(d0["cores"][0]["watchdog_resets"], 1)

                # Sample 3 also remains valid with unchanged deltas.
                p = self._run(["--json", "--samples", "3", "--interval-ms", "10",
                               "--npu-hz", "100000000"], {env_key: "1"})
                self.assertEqual(p.returncode, 0, p.stderr)
                d3 = json.loads(p.stdout)["devices"][0]
                self.assertIs(d3["utilization_valid"], True)
                self.assertAlmostEqual(d3["overall_util_pct"], 30.0, places=4)
                self.assertAlmostEqual(d3["h2c_bytes_per_s"], 1250000.0, delta=1.0)
                self.assertAlmostEqual(d3["pcie_link_util_pct"], 0.125, places=4)

        for env_key in ("FAKE_MONITOR_DROP_H2C_ON_SAMPLE2",
                        "FAKE_MONITOR_DROP_CORE_BUSY_ON_SAMPLE2"):
            with self.subTest(trigger=env_key):
                p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                               "--npu-hz", "100000000"], {env_key: "1"})
                self.assertEqual(p.returncode, 0, p.stderr)
                d0 = json.loads(p.stdout)["devices"][0]
                self.assertIs(d0["utilization_valid"], False)
                self.assertAlmostEqual(d0["overall_util_pct"], 0.0)
                self.assertAlmostEqual(d0["aggregate_util_pct"], 0.0)
                self.assertAlmostEqual(d0["h2c_bytes_per_s"], 0.0)
                self.assertAlmostEqual(d0["c2h_bytes_per_s"], 0.0)
                self.assertAlmostEqual(d0["pcie_bytes_per_s"], 0.0)
                self.assertIsNone(d0["pcie_link_util_pct"])
                self.assertIsNone(d0["h2c_link_util_pct"])
                self.assertIsNone(d0["c2h_link_util_pct"])
                # Static link capacity remains known across a baseline reset.
                self.assertAlmostEqual(d0["pcie_link_capacity_bytes_per_s"],
                                       1.0e9, delta=1.0)
                self.assertTrue(all(c["busy_pct"] == 0.0 for c in d0["cores"]))
                self.assertEqual(len(d0["processes"]), 2)
                for row in d0["processes"]:
                    self.assertEqual(row["util_pct"], 0.0)
                    self.assertTrue(all(v == 0.0 for v in row["per_core_util_pct"]))

    def test_15_first_seen_process_has_zero_util_then_diffs_baseline(self) -> None:
        env = {"FAKE_MONITOR_HIDE_PROC_B_SAMPLE1": "1"}
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        d0 = json.loads(p.stdout)["devices"][0]
        by_comm = {row["comm"]: row for row in d0["processes"]}
        self.assertEqual(set(by_comm.keys()), {"proc_a", "proc_b"})
        self.assertAlmostEqual(by_comm["proc_a"]["util_pct"], 25.0, places=4)
        # First-seen process stores raw counters but reports zero util.
        self.assertEqual(by_comm["proc_b"]["util_pct"], 0.0)
        self.assertTrue(all(v == 0.0 for v in by_comm["proc_b"]["per_core_util_pct"]))
        self.assertEqual(by_comm["proc_b"]["per_core_busy_cycles"],
                         [2000000, 4000000])

        # Sample 3 diffs from the raw baseline stored on sample 2.
        p = self._run(["--json", "--samples", "3", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        d3 = json.loads(p.stdout)["devices"][0]
        by_comm3 = {row["comm"]: row for row in d3["processes"]}
        self.assertAlmostEqual(by_comm3["proc_b"]["util_pct"], 30.0, places=4)
        self.assertAlmostEqual(by_comm3["proc_b"]["per_core_util_pct"][0], 20.0, places=4)
        self.assertAlmostEqual(by_comm3["proc_b"]["per_core_util_pct"][1], 40.0, places=4)

    def test_16_clock_warning_is_non_sticky_busy_spike(self) -> None:
        env = {"FAKE_MONITOR_BUSY_SPIKE_SAMPLE2": "1"}
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        d2 = json.loads(p.stdout)["devices"][0]
        self.assertIs(d2["utilization_valid"], True)
        self.assertIs(d2["clock_warning"], True)
        self.assertEqual([round(c["busy_pct"], 1) for c in d2["cores"]],
                         [100.0, 50.0])
        self.assertAlmostEqual(d2["overall_util_pct"], 75.0, places=4)
        self.assertAlmostEqual(d2["aggregate_util_pct"], 150.0, places=4)

        p = self._run(["--json", "--samples", "3", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        d3 = json.loads(p.stdout)["devices"][0]
        self.assertIs(d3["utilization_valid"], True)
        self.assertIs(d3["clock_warning"], False)
        self.assertEqual([round(c["busy_pct"], 1) for c in d3["cores"]],
                         [10.0, 50.0])
        self.assertAlmostEqual(d3["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(d3["aggregate_util_pct"], 60.0, places=4)

        p = self._run(["--once", "--ascii", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("!clk", p.stdout)
        self.assertIn("Aggregate(sum) 150.0%", p.stdout)
        p = self._run(["--once", "--ascii", "--samples", "3", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("!clk", p.stdout)

    def test_17_pcie_over_cap_clamped_json_headless_tui(self) -> None:
        env = {"FAKE_MONITOR_PCIE_OVER_CAP_SAMPLE2": "1"}
        cap = 8000.0 * 1.0e6 / 8.0 * 1.0
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        d0 = json.loads(p.stdout)["devices"][0]
        self.assertAlmostEqual(d0["pcie_link_capacity_bytes_per_s"], cap, delta=1.0)
        self.assertAlmostEqual(d0["h2c_bytes_per_s"], 2001250000.0, delta=10.0)
        self.assertAlmostEqual(d0["c2h_bytes_per_s"], 250000.0, delta=1.0)
        self.assertAlmostEqual(d0["pcie_bytes_per_s"],
                               d0["h2c_bytes_per_s"] + d0["c2h_bytes_per_s"], delta=1.0)
        self.assertEqual(d0["h2c_link_util_pct"], 100.0)
        self.assertAlmostEqual(d0["c2h_link_util_pct"], 0.025, places=4)
        self.assertEqual(d0["pcie_link_util_pct"], 100.0)
        self.assertEqual([round(c["busy_pct"], 1) for c in d0["cores"]],
                         [10.0, 50.0])
        self.assertAlmostEqual(d0["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(d0["aggregate_util_pct"], 60.0, places=4)

        p = self._run(["--once", "--ascii", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("\x1b", p.stdout)
        self.assertIn("Link util 100.00%", p.stdout)
        self.assertIn("H2C 1.86 GiB/s (100.00%)", p.stdout)
        self.assertIn("Capacity 954 MiB/s per direction (raw line rate)", p.stdout)

        out = self._run_pty(
            ["--interval-ms", "150", "--ascii", "--no-color", "--npu-hz", "100000000"],
            100, 30,
            keys=[(b"q", 0.15)],
            marker=b"100.00%",
            extra_env=env,
        )
        self.assertIn(b"100.00%", out)
        frames = self._tui_ascii_frames(out, 100, 30)
        self.assertTrue(frames, "no complete over-cap ASCII TUI frame captured")
        overcap = next(
            (f for f in reversed(frames) if "100.00%" in "\n".join(f)),
            frames[-1],
        )
        overcap_text = "\n".join(overcap)
        self.assertIn("100.00%", overcap_text)
        self.assertIn("sum 60.0%", overcap_text)
        pcie_idx = next(i for i, line in enumerate(overcap)
                        if line.startswith("+ PCIe "))
        h2c_trend = overcap[pcie_idx + 3][1:-1]
        c2h_trend = overcap[pcie_idx + 5][1:-1]
        allowed = set("_.:-=+*# ")
        self.assertTrue(set(h2c_trend) <= allowed, repr(h2c_trend))
        self.assertTrue(set(c2h_trend) <= allowed, repr(c2h_trend))
        self.assertIn("#", h2c_trend)
        self.assertNotIn("#", c2h_trend)

    def test_18_pty_100x30_wide_stacked_layout_bars_and_trends(self) -> None:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        out = self._run_pty(
            ["--interval-ms", "20", "--ascii", "--no-color", "--npu-hz", "100000000"],
            100, 30,
            keys=[(b"q", 0.15)],
            settle=0.25,
        )
        frames = self._tui_ascii_frames(out, 100, 30)
        self.assertTrue(frames, "no complete 100x30 ASCII TUI frame captured")
        frame = frames[-1]
        text = "\n".join(frame)
        self.assertNotIn("Terminal too small", text)
        for row in frame:
            self.assertEqual(len(row), 100, row)

        # Memory and PCIe are stacked full-width panels (no side-by-side split).
        mem_idx = next(i for i, line in enumerate(frame)
                       if line.startswith("+ Memory ") and line.endswith("+"))
        pcie_idx = next(i for i, line in enumerate(frame)
                        if line.startswith("+ PCIe ") and line.endswith("+"))
        self.assertLess(mem_idx, pcie_idx)
        self.assertNotIn("PCIe", frame[mem_idx])
        self.assertNotIn("Memory", frame[pcie_idx])

        # Memory full-width bar plus Used/Free/Total details.
        mem_bar_line = frame[mem_idx + 1]
        self.assertIn("25.0%", mem_bar_line)
        mem_barw = self._bar_width(mem_bar_line)
        self.assertIsNotNone(mem_barw)
        self.assertGreaterEqual(mem_barw, 72)
        mem_meta_line = frame[mem_idx + 2]
        for tok in ("Used", "Free", "Total", "Hist"):
            self.assertIn(tok, mem_meta_line)

        # Wide Overall label, aggregate sum, wide bar and sparkline.
        overall_line = next(line for line in frame if "Overall avg" in line)
        self.assertIn("30.0%", overall_line)
        self.assertIn("sum 60.0%", overall_line)
        overall_barw = self._bar_width(overall_line)
        self.assertIsNotNone(overall_barw)
        self.assertGreaterEqual(overall_barw, 56)
        self.assertLessEqual(overall_barw, 64)
        self.assertRegex(overall_line, r"sum 60\.0%  [_\.:\-=+*#]+\|$")

        # Tile bars up to 48 cells with metadata where width permits.
        tile0_line = next(line for line in frame
                          if "Tile 0 " in line and "[" in line)
        tile0_barw = self._bar_width(tile0_line)
        self.assertIsNotNone(tile0_barw)
        self.assertGreaterEqual(tile0_barw, 36)
        self.assertLessEqual(tile0_barw, 48)
        self.assertIn("10.0%", tile0_line)
        for tok in ("act", "fl", "rst"):
            self.assertIn(tok, tile0_line)
        tile1_line = next(line for line in frame
                          if "Tile 1 " in line and "[" in line)
        self.assertIn("50.0%", tile1_line)

        # PCIe: capacity row, directional info rows and full-width trends.
        cap_line = frame[pcie_idx + 1]
        self.assertIn("8.0 GT/s x1", cap_line)
        self.assertIn("Capacity", cap_line)
        self.assertIn("(raw line rate)", cap_line)
        h2c_info = frame[pcie_idx + 2]
        self.assertIn("H2C", h2c_info)
        self.assertIn("MiB/s", h2c_info)
        self.assertIn("% of raw link", h2c_info)
        c2h_info = frame[pcie_idx + 4]
        self.assertIn("C2H", c2h_info)
        self.assertIn("KiB/s", c2h_info)
        self.assertIn("% of raw link", c2h_info)
        allowed = set("_.:-=+*#")
        for trend_line in (frame[pcie_idx + 3], frame[pcie_idx + 5]):
            interior = trend_line[1:-1]
            self.assertTrue(interior.strip(), "trend chart row is empty")
            self.assertTrue(set(interior) <= allowed | {" "}, repr(interior))

        for tok in ("proc_b", "proc_a", "Processes (2)", "NPU Utilization"):
            self.assertIn(tok, text)

    def test_19_pty_responsive_80x24_56x18_2core_and_8core(self) -> None:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        cases = [
            (80, 24, None),
            (80, 24, "8"),
            (56, 18, None),
            (56, 18, "8"),
        ]
        for cols, rows, cores in cases:
            with self.subTest(cols=cols, rows=rows, cores=cores):
                extra_env = {"FAKE_MONITOR_DEV0_CORES": cores} if cores else {}
                out = self._run_pty(
                    ["--interval-ms", "20", "--ascii", "--no-color",
                     "--npu-hz", "100000000", "--uri", "npu://0"],
                    cols, rows,
                    keys=[(b"q", 0.15)],
                    settle=0.15,
                    extra_env=extra_env,
                )
                frames = self._tui_ascii_frames(out, cols, rows)
                self.assertTrue(frames, f"no complete {cols}x{rows} frame")
                frame = frames[-1]
                text = "\n".join(frame)
                self.assertNotIn("Terminal too small", text)
                self.assertEqual(len(frame), rows)
                for row in frame:
                    self.assertEqual(len(row), cols, row)
                for tok in ("Memory", "PCIe", "NPU Utilization",
                            "Processes (2)", "proc_b"):
                    self.assertIn(tok, text)
                if cores == "8":
                    self.assertTrue(("T7" in text) or ("Tile 7" in text),
                                    f"8-core tile 7 missing at {cols}x{rows}")
                else:
                    self.assertIn("Tile 0", text)

    def test_20_pty_56x18_8core_banner_and_process_compact_summary(self) -> None:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        out = self._run_pty(
            ["--interval-ms", "20", "--ascii", "--no-color",
             "--npu-hz", "5000000", "--uri", "npu://0"],
            56, 18,
            keys=[(b"q", 0.15)],
            settle=0.25,
            extra_env={"FAKE_MONITOR_DEV0_CORES": "8"},
        )
        frames = self._tui_ascii_frames(out, 56, 18)
        self.assertTrue(frames, "no complete 56x18 warning frame captured")
        warn_frame = next(
            (f for f in reversed(frames) if "!clk" in "\n".join(f)), None)
        self.assertIsNotNone(warn_frame, "clock-warning banner frame missing")
        assert warn_frame is not None
        text = "\n".join(warn_frame)
        self.assertNotIn("Terminal too small", text)
        for row in warn_frame:
            self.assertEqual(len(row), 56, row)
        self.assertIn("! !clk", warn_frame[1])
        proc_idx = next(i for i, line in enumerate(warn_frame)
                        if line.startswith("+ Processes"))
        summary_line = warn_frame[proc_idx + 1]
        self.assertIn("Procs 2", summary_line)
        self.assertIn("proc_b", summary_line)
        self.assertNotIn("PID", summary_line)

    def test_21_hw_info_clock_auto_detection_multi_device(self) -> None:
        env = {
            "FAKE_MONITOR_DEV0_CLK_HZ": "200000000",
            "FAKE_MONITOR_DEV1_CLK_HZ": "50000000",
        }
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(set(data.keys()), _TOP_KEYS)
        self.assertEqual(data["schema_version"], 2)
        # Top-level compatibility fields mirror the first device.
        self.assertEqual(data["npu_hz"], 200000000)
        self.assertIs(data["npu_hz_estimated"], False)
        d0, d1 = data["devices"]
        for dev, hz in ((d0, 200000000), (d1, 50000000)):
            self.assertEqual(set(dev.keys()), _DEVICE_KEYS)
            self.assertEqual(dev["npu_hz"], hz)
            self.assertIs(dev["npu_hz_estimated"], False)
            self.assertEqual(dev["npu_hz_source"], "hw-info")
        self.assertAlmostEqual(d0["overall_util_pct"], 15.0, places=4)
        self.assertAlmostEqual(d0["aggregate_util_pct"], 30.0, places=4)
        self.assertEqual([round(c["busy_pct"], 1) for c in d0["cores"]], [5.0, 25.0])
        self.assertIs(d0["clock_warning"], False)
        by_comm = {row["comm"]: row for row in d0["processes"]}
        self.assertAlmostEqual(by_comm["proc_b"]["util_pct"], 15.0, places=4)
        self.assertAlmostEqual(by_comm["proc_b"]["per_core_util_pct"][0], 10.0, places=4)
        self.assertAlmostEqual(by_comm["proc_b"]["per_core_util_pct"][1], 20.0, places=4)
        self.assertAlmostEqual(by_comm["proc_a"]["util_pct"], 12.5, places=4)
        self.assertAlmostEqual(d1["overall_util_pct"], 50.0, places=4)
        self.assertAlmostEqual(d1["aggregate_util_pct"], 200.0, places=4)
        self.assertEqual([round(c["busy_pct"], 1) for c in d1["cores"]],
                         [20.0, 40.0, 60.0, 80.0])

        p = self._run(["--once", "--ascii", "--no-color", "--samples", "2",
                       "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        self.assertNotIn("\x1b", p.stdout)
        self.assertIn("per-device", p.stdout)
        self.assertIn("NPU clock: 200 MHz (hw-info)", p.stdout)
        self.assertIn("NPU clock: 50 MHz (hw-info)", p.stdout)
        self.assertNotIn("(assumed)", p.stdout)
        self.assertNotIn("warning", p.stderr)

        # One device without a hardware-info clock only warns for that device.
        env_partial = {"FAKE_MONITOR_DEV0_CLK_HZ": "200000000"}
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env_partial)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        self.assertIn("npu://1", p.stderr)
        self.assertIn("assuming 100 MHz", p.stderr)
        self.assertNotIn("npu://0: NPU clock unavailable", p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz"], 200000000)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "hw-info")
        self.assertEqual(data["devices"][1]["npu_hz"], 100000000)
        self.assertIs(data["devices"][1]["npu_hz_estimated"], True)
        self.assertEqual(data["devices"][1]["npu_hz_source"], "assumed")
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 15.0, places=4)
        self.assertAlmostEqual(data["devices"][1]["overall_util_pct"], 25.0, places=4)
        self.assertEqual(data["npu_hz"], 200000000)
        self.assertIs(data["npu_hz_estimated"], False)

        # TUI header follows the selected device's clock/source.
        out = self._run_pty(
            ["--interval-ms", "20", "--ascii", "--no-color"],
            100, 30,
            keys=[(b"\t", 0.25), (b"q", 0.15)],
            settle=0.25,
            extra_env=env,
        )
        self.assertNotIn(b"(assumed)", out)
        frames = self._tui_ascii_frames(out, 100, 30)
        self.assertTrue(frames, "no complete multi-clock TUI frame captured")
        headers = [f[0] for f in frames]
        self.assertTrue(any("NPU 200 MHz (hw-info)" in h for h in headers), headers)
        self.assertTrue(any("NPU 50 MHz (hw-info)" in h for h in headers), headers)

    def test_22_hw_info_invalid_flags_error_fallback(self) -> None:
        # Clock present but CLOCKS_VALID flag clear -> legacy fallback assumed.
        env = {
            "FAKE_MONITOR_DEV0_CLK_HZ": "200000000",
            "FAKE_MONITOR_DEV0_HW_FLAGS": "0",
        }
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        self.assertIn("npu://0", p.stderr)
        self.assertIn("assuming 100 MHz", p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz"], 100000000)
        self.assertIs(data["devices"][0]["npu_hz_estimated"], True)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "assumed")
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(data["devices"][0]["aggregate_util_pct"], 60.0, places=4)

        # Valid flag with zero clock -> assumed; the other device's API clock is used.
        env = {
            "FAKE_MONITOR_DEV0_HW_FLAGS": "1",
            "FAKE_MONITOR_DEV1_CLK_HZ": "200000000",
        }
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("npu://0: NPU clock unavailable", p.stderr)
        self.assertNotIn("npu://1: NPU clock unavailable", p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "assumed")
        self.assertEqual(data["devices"][1]["npu_hz_source"], "hw-info")
        self.assertEqual(data["devices"][1]["npu_hz"], 200000000)
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(data["devices"][1]["overall_util_pct"], 12.5, places=4)
        self.assertAlmostEqual(data["devices"][1]["aggregate_util_pct"], 50.0, places=4)
        self.assertEqual(data["npu_hz"], 100000000)
        self.assertIs(data["npu_hz_estimated"], True)

        # get_hw_info error (unsupported/legacy) is tolerated and falls back.
        env = {
            "FAKE_MONITOR_FAIL_HW_INFO": "all",
            "FAKE_MONITOR_ERR_CODE": "UNSUPPORTED_OP",
        }
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        data = json.loads(p.stdout)
        for dev in data["devices"]:
            self.assertEqual(dev["npu_hz_source"], "assumed")
            self.assertEqual(dev["npu_hz"], 100000000)
            self.assertIs(dev["npu_hz_estimated"], True)
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)

        # CLI override still works when get_hw_info fails (and suppresses warnings).
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "200000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "cli")
        self.assertEqual(data["devices"][0]["npu_hz"], 200000000)
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 15.0, places=4)

        # Invalid env warns, but valid hardware-info clocks still win without assumed warning.
        env = {
            "LITENPU_NPU_HZ": "bogus",
            "FAKE_MONITOR_DEV0_CLK_HZ": "200000000",
            "FAKE_MONITOR_DEV1_CLK_HZ": "50000000",
        }
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("invalid LITENPU_NPU_HZ", p.stderr)
        self.assertIn("bogus", p.stderr)
        self.assertNotIn("NPU clock unavailable", p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "hw-info")
        self.assertEqual(data["devices"][0]["npu_hz"], 200000000)
        self.assertEqual(data["devices"][1]["npu_hz_source"], "hw-info")
        self.assertEqual(data["devices"][1]["npu_hz"], 50000000)
        self.assertIs(data["devices"][0]["npu_hz_estimated"], False)

    def test_23_clock_override_precedence_cli_env_over_hw_info(self) -> None:
        api_env = {
            "FAKE_MONITOR_DEV0_CLK_HZ": "200000000",
            "FAKE_MONITOR_DEV1_CLK_HZ": "50000000",
        }
        # CLI override beats hardware-info for all devices.
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], api_env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(data["npu_hz"], 100000000)
        self.assertIs(data["npu_hz_estimated"], False)
        for dev in data["devices"]:
            self.assertEqual(dev["npu_hz"], 100000000)
            self.assertIs(dev["npu_hz_estimated"], False)
            self.assertEqual(dev["npu_hz_source"], "cli")
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(data["devices"][0]["aggregate_util_pct"], 60.0, places=4)
        self.assertAlmostEqual(data["devices"][1]["overall_util_pct"], 25.0, places=4)
        self.assertAlmostEqual(data["devices"][1]["aggregate_util_pct"], 100.0, places=4)

        # Valid env override beats hardware-info for all devices.
        env = dict(api_env)
        env["LITENPU_NPU_HZ"] = "100000000"
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(data["npu_hz"], 100000000)
        self.assertIs(data["npu_hz_estimated"], False)
        for dev in data["devices"]:
            self.assertEqual(dev["npu_hz"], 100000000)
            self.assertIs(dev["npu_hz_estimated"], False)
            self.assertEqual(dev["npu_hz_source"], "env")
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)
        self.assertAlmostEqual(data["devices"][1]["overall_util_pct"], 25.0, places=4)

        # CLI beats valid env (and emits no env warning).
        env = dict(api_env)
        env["LITENPU_NPU_HZ"] = "50000000"
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "cli")
        self.assertEqual(data["devices"][0]["npu_hz"], 100000000)
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)

        # CLI beats invalid env (env is not consulted, so no invalid-env warning).
        env = dict(api_env)
        env["LITENPU_NPU_HZ"] = "not-a-number"
        p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                       "--npu-hz", "100000000"], env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        data = json.loads(p.stdout)
        self.assertEqual(data["devices"][0]["npu_hz_source"], "cli")
        self.assertEqual(data["devices"][0]["npu_hz"], 100000000)

    def test_14_pty_paste_bursts_no_overflow_asan(self) -> None:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        asan_bin = self._require_asan_bin()
        # First ESC alone followed by >32 bytes exercises the try_read_more() path.
        try_read_burst = b"[C" + b"demo_keys" * 6
        self.assertGreater(len(try_read_burst), 32)
        paste_48 = (b"\t\x1b[C\x1b[D\x1b[Zas12h?\x1b[1;2Z" + b"demo_keys" * 3)
        self.assertGreater(len(paste_48), 32)
        self.assertNotIn(b"q", paste_48.lower())
        paste_140 = (b"\x1b[1;2Z\t\x1b[C\x1b[D\x1b[?1;2c" + b"as12h?demo_keys" * 8)
        self.assertGreaterEqual(len(paste_140), 128)
        self.assertNotIn(b"q", paste_140.lower())
        env = {
            "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1:halt_on_error=1",
            "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        }
        out = self._run_pty(
            ["--interval-ms", "500", "--ascii", "--no-color", "--npu-hz", "100000000"],
            100, 30,
            keys=[
                (b"\x1b", 0.005),
                (try_read_burst, 0.15),
                (paste_48, 0.15),
                (paste_140, 0.25),
                (b"q", 0.2),
            ],
            bin_path=asan_bin,
            extra_env=env,
        )
        self.assertIn(b"\x1b[?1049h", out)
        self.assertIn(b"\x1b[?1049l", out)
        self.assertNotIn(b"AddressSanitizer", out)
        self.assertNotIn(b"UndefinedBehaviorSanitizer", out)
        self.assertNotIn(b"runtime error:", out)


if __name__ == "__main__":
    unittest.main()
