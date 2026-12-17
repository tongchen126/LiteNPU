#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 8 host counter probes: whole-cache range-plan coalescing & baremetal timer fast path."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from litenpu.common import get_build_dir
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_BACKEND_SRC = Path(get_driver_backends_dir()) / "backend_baremetal.c"
_BO_SRC = Path(get_driver_common_dir()) / "litenpu_bo.c"
_RANGE_SYNC_SRC = Path(get_driver_common_dir()) / "litenpu_range_sync.c"

_GENERATED_MEM_H = """\
#ifndef __GENERATED_MEM_H
#define __GENERATED_MEM_H
#define MAIN_RAM_BASE 0x40000000UL
#define MAIN_RAM_SIZE 0x10000000UL
#endif
"""

_RANGE_DECLS = """\
void flush_cpu_dcache(void);
void clean_cpu_dcache_range(void *start_addr, size_t size);
void flush_cpu_dcache_range(void *start_addr, size_t size);
void invd_cpu_dcache_range(void *start_addr, size_t size);
#define HAS_CLEAN_CPU_DCACHE_RANGE 1
#define HAS_FLUSH_CPU_DCACHE_RANGE 1
#define HAS_INVD_CPU_DCACHE_RANGE 1
"""

_L2_FULL_DECLS = """\
void flush_l2_cache(void);
"""

_RANGE_PLAN_PROFILES = {
    "fallback_l2_off": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0\n",
        "system": "void flush_cpu_dcache(void);\n",
    },
    "fallback_l2_on": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": "void flush_cpu_dcache(void);\n" + _L2_FULL_DECLS,
    },
    "range_l2_on": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": _RANGE_DECLS + _L2_FULL_DECLS,
    },
}

_PLAN_PRE_H = """\
#ifndef __BM_PLAN_PRE_H
#define __BM_PLAN_PRE_H
void test_record_fence(void);
#endif
"""

_PLAN_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_baremetal.h"
#include "litenpu_range_sync.h"

static uint32_t g_flush_dcache;
static uint32_t g_clean_range;
static uint32_t g_flush_range;
static uint32_t g_invd_range;
static uint32_t g_l2_flush;
static uint32_t g_l2_range;
static uint32_t g_fence;

void flush_cpu_dcache(void) { g_flush_dcache += 1u; }
void clean_cpu_dcache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_clean_range += 1u;
}
void flush_cpu_dcache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_flush_range += 1u;
}
void invd_cpu_dcache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_invd_range += 1u;
}
void flush_l2_cache(void) { g_l2_flush += 1u; }
void flush_l2_cache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_l2_range += 1u;
}
void test_record_fence(void) { g_fence += 1u; }

/* Unused runtime linkage stubs; the probe only drives `plan_execute` on direct BOs. */
const litenpu_rt_slot_t *litenpu_rt_model_get_slot(const litenpu_rt_model_t *rt, uint32_t slot)
{
    (void)rt;
    (void)slot;
    return NULL;
}
litenpu_bo_t *litenpu_rt_slot_bo_ex(
    const litenpu_rt_model_t *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t slot,
    const litenpu_rt_slot_overrides_t *overrides)
{
    (void)model;
    (void)ws;
    (void)slot;
    (void)overrides;
    return NULL;
}

static void reset_counts(void)
{
    g_flush_dcache = g_clean_range = g_flush_range = g_invd_range = 0u;
    g_l2_flush = g_l2_range = g_fence = 0u;
}

int main(void)
{
    static uint8_t host_a[256];
    static uint8_t host_b[256];
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    litenpu_device_t dev;
    litenpu_bo_t bo_a;
    litenpu_bo_t bo_b;
    litenpu_range_sync_plan_t plan;
    litenpu_range_sync_metrics_t metrics;
    uint32_t caps;
    int rc;

    if (ops == NULL || ops->mem_sync64 == NULL) {
        printf("FAIL ops\n");
        return 1;
    }
    caps = litenpu_drv_backend_sync_caps(ops);
    printf("CAPS %u\n", (unsigned)caps);

    memset(&dev, 0, sizeof(dev));
    dev.ops = (litenpu_backend_ops_t *)ops;
    memset(&bo_a, 0, sizeof(bo_a));
    memset(&bo_b, 0, sizeof(bo_b));
    bo_a.in_use = 1u;
    bo_a.space_id = (uint8_t)LITENPU_SPACE_ARENA;
    bo_a.dev_addr = 0x1000ULL;
    bo_a.host_ptr = host_a;
    bo_a.size_bytes = 256ULL;
    bo_a.owner_dev = &dev;
    bo_b.in_use = 1u;
    bo_b.space_id = (uint8_t)LITENPU_SPACE_ARENA;
    bo_b.dev_addr = 0x2000ULL;
    bo_b.host_ptr = host_b;
    bo_b.size_bytes = 256ULL;
    bo_b.owner_dev = &dev;

    litenpu_range_sync_plan_init(&plan, &dev, NULL, NULL);
    plan.ranges[0].bo = &bo_a;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_b;
    plan.ranges[1].offset_bytes = 0ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;

    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("TO rc=%d calls=%llu bytes=%llu ranges=%llu dcache=%u clean=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned long long)metrics.bytes_synced,
           (unsigned long long)metrics.range_count_after,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || metrics.bo_sync_calls == 0ULL ||
        metrics.bytes_synced != 192ULL || metrics.range_count_after != 2ULL ||
        g_fence == 0u) {
        printf("FAIL TO\n");
        return 1;
    }

    /* Mixed directions must preserve two directional maintenance barriers. */
    litenpu_range_sync_plan_reset(&plan);
    plan.ranges[0].bo = &bo_a;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_b;
    plan.ranges[1].offset_bytes = 0ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_FROM_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;
    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("BOTH rc=%d calls=%llu dcache=%u clean=%u invd=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_invd_range, (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || g_fence < 2u) {
        printf("FAIL BOTH\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
"""

_TIMER_SOC_H = """\
#ifndef __GENERATED_SOC_H
#define __GENERATED_SOC_H
#define CONFIG_CLOCK_FREQUENCY 100000000u
#endif
"""

_TIMER_CSR_H = """\
#ifndef __GENERATED_CSR_H
#define __GENERATED_CSR_H
#include <stdint.h>
#define CSR_LITENPU_BASE 0xf0008000UL
#define CSR_TIMER0_BASE 0xf0008800UL
uint32_t timer0_en_read(void);
void timer0_en_write(uint32_t v);
uint32_t timer0_reload_read(void);
void timer0_reload_write(uint32_t v);
void timer0_load_write(uint32_t v);
void timer0_update_value_write(uint32_t v);
uint32_t timer0_value_read(void);
#endif
"""

_TIMER_SYSTEM_H = """\
#ifndef __SYSTEM_H
#define __SYSTEM_H
#include <stddef.h>
#endif
"""

_TIMER_PRE_H = """\
#ifndef __BM_TIMER_PRE_H
#define __BM_TIMER_PRE_H
void test_record_fence(void);
#endif
"""

_TIMER_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_baremetal.h"

static uint32_t g_en_reads;
static uint32_t g_en_writes;
static uint32_t g_reload_reads;
static uint32_t g_reload_writes;
static uint32_t g_load_writes;
static uint32_t g_update_writes;
static uint32_t g_value_reads;
static uint32_t g_down_value = 0xFFFFFFFFu;
static uint32_t g_fences;

void test_record_fence(void) { g_fences += 1u; }

uint32_t timer0_en_read(void) { g_en_reads += 1u; return 1u; }
void timer0_en_write(uint32_t v) { (void)v; g_en_writes += 1u; }
uint32_t timer0_reload_read(void) { g_reload_reads += 1u; return 0xFFFFFFFFu; }
void timer0_reload_write(uint32_t v) { (void)v; g_reload_writes += 1u; }
void timer0_load_write(uint32_t v) { (void)v; g_load_writes += 1u; }
void timer0_update_value_write(uint32_t v) { (void)v; g_update_writes += 1u; }
uint32_t timer0_value_read(void) { g_value_reads += 1u; return g_down_value; }

int main(void)
{
    static uint8_t arena[4096] __attribute__((aligned(64)));
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    litenpu_baremetal_cfg_t cfg;
    void *bctx = NULL;
    uint64_t us1;
    uint64_t us2;
    int rc;

    memset(&cfg, 0, sizeof(cfg));
    cfg.arena_base = arena;
    cfg.arena_bytes = sizeof(arena);
    cfg.num_cores = 1u;
    cfg.csr_bases[0] = 0xf0008000UL;
    cfg.clock_hz = 100000000u;
    rc = ops->open("baremetal://0", &cfg, &bctx);
    if (rc != LITENPU_OK || bctx == NULL) {
        printf("FAIL open rc=%d\n", rc);
        return 1;
    }

    g_down_value = 0xFFFFFFFFu - 10000u;
    us1 = ops->now_us(bctx);
    if (g_en_reads != 0u || g_reload_reads != 0u ||
        g_en_writes != 2u || g_reload_writes != 1u || g_load_writes != 1u ||
        g_update_writes != 1u || g_value_reads != 1u) {
        printf("FAIL cfg counts en_r=%u rel_r=%u en_w=%u rel_w=%u load=%u upd=%u val=%u\n",
               (unsigned)g_en_reads, (unsigned)g_reload_reads,
               (unsigned)g_en_writes, (unsigned)g_reload_writes,
               (unsigned)g_load_writes, (unsigned)g_update_writes,
               (unsigned)g_value_reads);
        ops->close(bctx);
        return 1;
    }

    g_down_value = 0xFFFFFFFFu - 25000u;
    us2 = ops->now_us(bctx);
    if (g_en_reads != 0u || g_reload_reads != 0u ||
        g_en_writes != 2u || g_reload_writes != 1u || g_load_writes != 1u ||
        g_update_writes != 2u || g_value_reads != 2u) {
        printf("FAIL fast counts en_r=%u rel_r=%u en_w=%u rel_w=%u load=%u upd=%u val=%u\n",
               (unsigned)g_en_reads, (unsigned)g_reload_reads,
               (unsigned)g_en_writes, (unsigned)g_reload_writes,
               (unsigned)g_load_writes, (unsigned)g_update_writes,
               (unsigned)g_value_reads);
        ops->close(bctx);
        return 1;
    }
    printf("US %llu %llu\n", (unsigned long long)us1, (unsigned long long)us2);
    if (us1 != 100ULL || us2 != 250ULL || g_fences != 0u) {
        printf("FAIL us\n");
        ops->close(bctx);
        return 1;
    }
    ops->close(bctx);
    printf("PASS\n");
    return 0;
}
"""


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        return shutil.which(cc) or cc
    found = shutil.which("gcc")
    if found is None:
        raise AssertionError("host gcc is required (no silent skip)")
    return found


class TestBaremetalPerfFastpath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base = get_build_dir("test_baremetal_perf_fastpath")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=str(base), prefix="run_")
        cls._root = Path(cls._tmp.name)
        cls._cc = _find_cc()
        cls._inc = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _run_plan_profile(self, name: str, profile: dict) -> tuple[int, dict[str, list[str]]]:
        root = self._root / f"plan_{name}"
        shim = root / "shim"
        gen = shim / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "soc.h").write_text(profile["soc"], encoding="utf-8")
        (gen / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
        (gen / "csr.h").write_text(
            "#ifndef __GENERATED_CSR_H\n#define __GENERATED_CSR_H\n"
            "#include <stdint.h>\n#define CSR_LITENPU_BASE 0xf0008000UL\n#endif\n",
            encoding="utf-8",
        )
        (shim / "system.h").write_text(
            "#ifndef __SYSTEM_H\n#define __SYSTEM_H\n#include <stddef.h>\n"
            + profile["system"]
            + "#endif\n",
            encoding="utf-8",
        )
        pre = shim / "pre.h"
        pre.write_text(_PLAN_PRE_H, encoding="utf-8")
        probe = root / "probe.c"
        probe.write_text(_PLAN_PROBE_C, encoding="utf-8")
        objs = []
        jobs = [
            (
                _BACKEND_SRC,
                root / "backend.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    f"-include{pre}",
                    "-DLITENPU_BM_MEMORY_FENCE()=test_record_fence()",
                    "-fsanitize=address,undefined",
                ],
            ),
            (
                _BO_SRC,
                root / "bo.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    "-fsanitize=address,undefined",
                ],
            ),
            (
                _RANGE_SYNC_SRC,
                root / "range_sync.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    "-fsanitize=address,undefined",
                ],
            ),
            (
                probe,
                root / "probe.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    "-fsanitize=address,undefined",
                ],
            ),
        ]
        for src, obj, flags in jobs:
            proc = subprocess.run(
                [self._cc, *flags, "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            self.assertEqual(
                proc.returncode, 0,
                f"compile failed {src.name} ({name}):\n{proc.stdout}\n{proc.stderr}",
            )
            objs.append(str(obj))
        binary = root / "probe"
        link = subprocess.run(
            [
                self._cc, "-fsanitize=address,undefined",
                "-Wl,--gc-sections", *objs, "-o", str(binary),
            ],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(
            link.returncode, 0,
            f"link failed ({name}):\n{link.stdout}\n{link.stderr}",
        )
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        run = subprocess.run(
            [str(binary)], env=env, capture_output=True, text=True,
            timeout=20, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"probe failed ({name}):\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS", run.stdout)
        parsed: dict[str, list[str]] = {}
        for line in run.stdout.splitlines():
            parts = line.split()
            if not parts:
                continue
            parsed[parts[0]] = parts[1:]
        return int(parsed["CAPS"][0]), parsed

    def test_range_plan_whole_cache_coalescing_matrix(self) -> None:
        caps, lines = self._run_plan_profile("fallback_l2_off", _RANGE_PLAN_PROFILES["fallback_l2_off"])
        self.assertEqual(caps, 0x3)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["rc"], "0")
        self.assertEqual(to["calls"], "1")
        self.assertEqual(to["bytes"], "192")
        self.assertEqual(to["ranges"], "2")
        self.assertEqual(to["dcache"], "1")
        self.assertEqual(to["l2"], "0")
        self.assertEqual(to["fence"], "1")
        both = dict(x.split("=", 1) for x in lines["BOTH"])
        self.assertEqual(both["calls"], "2")
        self.assertEqual(both["dcache"], "2")
        self.assertEqual(both["fence"], "2")

        caps, lines = self._run_plan_profile("fallback_l2_on", _RANGE_PLAN_PROFILES["fallback_l2_on"])
        self.assertEqual(caps, 0x3)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["calls"], "1")
        self.assertEqual(to["dcache"], "1")
        self.assertEqual(to["l2"], "1")
        self.assertEqual(to["fence"], "1")

        caps, lines = self._run_plan_profile("range_l2_on", _RANGE_PLAN_PROFILES["range_l2_on"])
        self.assertEqual(caps, 0x0)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["calls"], "2")
        self.assertEqual(to["clean"], "2")
        self.assertEqual(to["l2"], "2")
        self.assertEqual(to["fence"], "2")

    def test_baremetal_timer_fast_path_csr_counts(self) -> None:
        root = self._root / "timer"
        shim = root / "shim"
        gen = shim / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "soc.h").write_text(_TIMER_SOC_H, encoding="utf-8")
        (gen / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
        (gen / "csr.h").write_text(_TIMER_CSR_H, encoding="utf-8")
        (shim / "system.h").write_text(_TIMER_SYSTEM_H, encoding="utf-8")
        pre = shim / "pre.h"
        pre.write_text(_TIMER_PRE_H, encoding="utf-8")
        probe = root / "probe.c"
        probe.write_text(_TIMER_PROBE_C, encoding="utf-8")
        objs = []
        for src, obj, extra in (
            (_BACKEND_SRC, root / "backend.o", [f"-I{shim}", f"-include{pre}",
                                                "-DLITENPU_BM_MEMORY_FENCE()=test_record_fence()"]),
            (probe, root / "probe.o", [f"-I{shim}"]),
        ):
            cmd = [
                self._cc, "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                *self._inc, *extra,
                "-c", str(src), "-o", str(obj),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            self.assertEqual(
                proc.returncode, 0,
                f"timer compile failed:\n{proc.stdout}\n{proc.stderr}",
            )
            objs.append(str(obj))
        binary = root / "probe"
        link = subprocess.run(
            [self._cc, *objs, "-o", str(binary)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(link.returncode, 0, f"timer link failed:\n{link.stdout}\n{link.stderr}")
        run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20, check=False)
        self.assertEqual(
            run.returncode, 0,
            f"timer probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("US 100 250", run.stdout)
        self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
