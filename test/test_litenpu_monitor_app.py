#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3 `litenpu_monitor` application tests.

Compiles the single-source monitor app against a deterministic fake public
monitor API (six `litenpu_monitor_*` symbols only), then exercises CLI parsing,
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

_FAKE_MONITOR_C = r'''/* Deterministic fake implementation of the six public monitor API functions. */
#include <stdbool.h>
#include <stdint.h>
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
        info_out->num_cores = 2u;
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
        info_out->num_cores = 4u;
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
    nc = (mon->idx == 0) ? 2u : 4u;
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
    *count_out = 3u;
    if (max_clients == 0u || clients_out == NULL) {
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

    ncopy = (max_clients < 3u) ? max_clients : 3u;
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
    "schema_version", "interval_ms", "samples", "npu_hz", "timestamp_ns", "devices",
}
_DEVICE_KEYS = {
    "uri", "name", "pci_bdf", "bus_type", "dev_index", "num_cores",
    "tile_m", "tile_n", "tile_k", "mem_is_device_local",
    "pci_link_speed_mts", "pci_link_width", "pci_max_link_speed_mts", "pci_max_link_width",
    "memory_total_bytes", "memory_used_bytes", "memory_free_bytes", "memory_used_pct",
    "h2c_bytes_per_s", "c2h_bytes_per_s", "pcie_bytes_per_s", "pcie_link_util_pct",
    "h2c_total_bytes", "c2h_total_bytes", "utilization_valid", "overall_util_pct",
    "clock_warning", "jobs", "cores", "processes", "error",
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
        env.pop("FAKE_MONITOR_ERR_CODE", None)
        env.pop("FAKE_MONITOR_FAIL_CLIENTS_SAMPLE2", None)
        env.pop("FAKE_MONITOR_RESET_EPOCH_ON_SAMPLE2", None)
        env.pop("FAKE_MONITOR_WATCHDOG_ON_SAMPLE2", None)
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
        # App depends only on the six public monitor functions from litenpu.h.
        for sym in (
            "litenpu_monitor_list_devices", "litenpu_monitor_open",
            "litenpu_monitor_close", "litenpu_monitor_get_info",
            "litenpu_monitor_query", "litenpu_monitor_query_clients",
        ):
            self.assertIn(sym, text)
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
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["interval_ms"], 20)
        self.assertEqual(data["samples"], 3)
        self.assertAlmostEqual(float(data["npu_hz"]), 100000000.0)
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
        expected_link_util = 1500000.0 / ((8000.0 * 1.0e6 / 8.0) * 1.0) * 100.0
        self.assertAlmostEqual(d0["pcie_link_util_pct"], expected_link_util, places=4)
        self.assertGreater(d0["h2c_total_bytes"], 0)
        self.assertGreater(d0["c2h_total_bytes"], 0)
        self.assertIs(d0["utilization_valid"], True)
        self.assertAlmostEqual(d0["overall_util_pct"], 30.0, places=4)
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
        self.assertIsNone(d1["pcie_link_util_pct"])
        self.assertIs(d1["utilization_valid"], True)
        self.assertAlmostEqual(d1["overall_util_pct"], 25.0, places=4)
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
            self.assertAlmostEqual(dev["h2c_bytes_per_s"], 0.0)
            self.assertAlmostEqual(dev["c2h_bytes_per_s"], 0.0)
            self.assertAlmostEqual(dev["pcie_bytes_per_s"], 0.0)
            self.assertIsNone(dev["pcie_link_util_pct"])
            self.assertEqual(dev["memory_total_bytes"] > 0, True)
            self.assertTrue(all(c["busy_pct"] == 0.0 for c in dev["cores"]))
            for row in dev["processes"]:
                self.assertEqual(row["util_pct"], 0.0)
                self.assertTrue(all(v == 0.0 for v in row["per_core_util_pct"]))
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
            "Memory", "PCIe", "NPU Utilization", "Overall", "Tile 0", "Tile 1",
            "Processes (2)", "proc_a", "proc_b", "No active processes",
            "H2C", "C2H", "Total", "30.0%", "10.0%", "50.0%",
            "N/A (platform bus)",
        ):
            self.assertIn(token, p.stdout, f"once output missing {token!r}")
        # Profiling/monitor self row must be filtered from text too.
        self.assertNotIn("litenpu_monitor", p.stdout)

        p = self._run(["--once", "--npu-hz", "100000000"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("\x1b", p.stdout)
        self.assertIn("warming up", p.stdout)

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
        self.assertAlmostEqual(data["devices"][0]["overall_util_pct"], 30.0, places=4)

        p = self._run(["--json", "--samples", "1"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("warning", p.stderr)
        self.assertIn("100 MHz", p.stderr)
        data = json.loads(p.stdout)
        self.assertAlmostEqual(float(data["npu_hz"]), 100000000.0)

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
                 extra_env: dict[str, str] | None = None) -> bytes:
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

    def test_13_snapshot_reset_epoch_and_watchdog_resets(self) -> None:
        for env_key in ("FAKE_MONITOR_RESET_EPOCH_ON_SAMPLE2",
                        "FAKE_MONITOR_WATCHDOG_ON_SAMPLE2"):
            with self.subTest(trigger=env_key):
                p = self._run(["--json", "--samples", "2", "--interval-ms", "10",
                               "--npu-hz", "100000000"], {env_key: "1"})
                self.assertEqual(p.returncode, 0, p.stderr)
                d0 = json.loads(p.stdout)["devices"][0]
                self.assertIs(d0["utilization_valid"], False)
                self.assertAlmostEqual(d0["overall_util_pct"], 0.0)
                self.assertAlmostEqual(d0["h2c_bytes_per_s"], 0.0)
                self.assertAlmostEqual(d0["c2h_bytes_per_s"], 0.0)
                self.assertAlmostEqual(d0["pcie_bytes_per_s"], 0.0)
                self.assertIsNone(d0["pcie_link_util_pct"])
                self.assertTrue(all(c["busy_pct"] == 0.0 for c in d0["cores"]))
                self.assertEqual(len(d0["processes"]), 2)
                for row in d0["processes"]:
                    self.assertEqual(row["util_pct"], 0.0)
                    self.assertTrue(all(v == 0.0 for v in row["per_core_util_pct"]))

                # Sample 3 recovers from the re-baselined counters.
                p = self._run(["--json", "--samples", "3", "--interval-ms", "10",
                               "--npu-hz", "100000000"], {env_key: "1"})
                self.assertEqual(p.returncode, 0, p.stderr)
                d3 = json.loads(p.stdout)["devices"][0]
                self.assertIs(d3["utilization_valid"], True)
                self.assertAlmostEqual(d3["overall_util_pct"], 30.0, places=4)
                self.assertAlmostEqual(d3["h2c_bytes_per_s"], 1250000.0, delta=1.0)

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
