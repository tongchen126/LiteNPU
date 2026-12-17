#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-24 bare-metal backend range-aware D-cache/L2 maintenance host tests."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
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

_TO_DEV = 1
_FROM_DEV = 2
_BOTH = _TO_DEV | _FROM_DEV

_GENERATED_CSR_H = """\
#ifndef __GENERATED_CSR_H
#define __GENERATED_CSR_H
#include <stdint.h>
#define CSR_LITENPU_BASE 0xf0008000UL
#endif
"""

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

_L2_RANGE_DECLS = """\
void flush_l2_cache(void);
void flush_l2_cache_range(void *start_addr, size_t size);
#define HAS_FLUSH_L2_CACHE_RANGE 1
"""

_L2_FULL_DECLS = """\
void flush_l2_cache(void);
"""

_PROFILES = {
    "range_l2_off": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE\n#define CONFIG_L2_SIZE 0\n",
        "system": _RANGE_DECLS,
        "dcache": "range",
        "l2": "none",
    },
    "range_l2_on": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": _RANGE_DECLS + _L2_FULL_DECLS,
        "dcache": "range",
        "l2": "full",
    },
    "range_l2_range": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": _RANGE_DECLS + _L2_RANGE_DECLS,
        "dcache": "range",
        "l2": "range",
    },
    "fallback_l2_off": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0\n",
        "system": "void flush_cpu_dcache(void);\n",
        "dcache": "flush_fallback",
        "l2": "none",
    },
    "fallback_l2_on": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": "void flush_cpu_dcache(void);\nvoid flush_l2_cache(void);\n",
        "dcache": "flush_fallback",
        "l2": "full",
    },
    "nocache_absent": {
        "soc": "",
        "system": "void flush_cpu_dcache(void);\nvoid flush_l2_cache(void);\n",
        "dcache": "none",
        "l2": "none",
    },
    "nocache_zero": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 0\n#define CONFIG_L2_SIZE 0\n",
        "system": _RANGE_DECLS + _L2_RANGE_DECLS,
        "dcache": "none",
        "l2": "none",
    },
}

_SCENARIOS = (
    ("to_dev_aligned", 0, 256, _TO_DEV),
    ("from_dev_odd", 7, 37, _FROM_DEV),
    ("both_odd", 16, 65, _BOTH),
    ("overflow_to", 13, (1 << 64) - 1, _TO_DEV),
    ("overflow_from", 13, (1 << 64) - 1, _FROM_DEV),
    ("null_to", None, 64, _TO_DEV),
    ("zero_from", 0, 0, _FROM_DEV),
)

_TEST_HARNESS_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_baremetal.h"

enum {
    EV_FLUSH_DCACHE = 1,
    EV_CLEAN_RANGE,
    EV_FLUSH_RANGE,
    EV_INVD_RANGE,
    EV_L2_FLUSH,
    EV_L2_FLUSH_RANGE,
    EV_FENCE
};

typedef struct {
    uint32_t  op;
    uintptr_t addr;
    size_t    size;
} bm_test_event_t;

#define BM_TEST_MAX_EVENTS 64u
static bm_test_event_t g_events[BM_TEST_MAX_EVENTS];
static uint32_t g_event_count;

static void bm_test_record(uint32_t op, const void *addr, size_t size)
{
    if (g_event_count < BM_TEST_MAX_EVENTS) {
        g_events[g_event_count].op   = op;
        g_events[g_event_count].addr = (uintptr_t)addr;
        g_events[g_event_count].size = size;
        g_event_count += 1u;
    }
}

void flush_cpu_dcache(void)
{
    bm_test_record(EV_FLUSH_DCACHE, NULL, 0u);
}

void clean_cpu_dcache_range(void *start_addr, size_t size)
{
    bm_test_record(EV_CLEAN_RANGE, start_addr, size);
}

void flush_cpu_dcache_range(void *start_addr, size_t size)
{
    bm_test_record(EV_FLUSH_RANGE, start_addr, size);
}

void invd_cpu_dcache_range(void *start_addr, size_t size)
{
    bm_test_record(EV_INVD_RANGE, start_addr, size);
}

void flush_l2_cache(void)
{
    bm_test_record(EV_L2_FLUSH, NULL, 0u);
}

void flush_l2_cache_range(void *start_addr, size_t size)
{
    bm_test_record(EV_L2_FLUSH_RANGE, start_addr, size);
}

void test_record_fence(void)
{
    bm_test_record(EV_FENCE, NULL, 0u);
}

static const char *bm_event_name(uint32_t op)
{
    switch (op) {
    case EV_FLUSH_DCACHE:   return "flush_dcache";
    case EV_CLEAN_RANGE:    return "clean_range";
    case EV_FLUSH_RANGE:    return "flush_range";
    case EV_INVD_RANGE:     return "invd_range";
    case EV_L2_FLUSH:       return "l2_flush";
    case EV_L2_FLUSH_RANGE: return "l2_flush_range";
    case EV_FENCE:          return "fence";
    default:                return "unknown";
    }
}

static void begin_scenario(const char *name)
{
    g_event_count = 0u;
    printf("SCENARIO %s\n", name);
}

static void end_scenario(void)
{
    uint32_t i;
    for (i = 0u; i < g_event_count; ++i) {
        printf("EVENT %s 0x%llx 0x%llx\n",
               bm_event_name(g_events[i].op),
               (unsigned long long)g_events[i].addr,
               (unsigned long long)g_events[i].size);
    }
}

static int run_sync(const litenpu_backend_ops_t *ops, void *bctx,
                    litenpu_dev_addr_t dev_addr, void *host_ptr,
                    uint64_t size, uint32_t dir, const char *name)
{
    int rc;
    begin_scenario(name);
    rc = ops->mem_sync64(bctx, dev_addr, host_ptr, size, dir);
    end_scenario();
    if (rc != LITENPU_OK) {
        printf("FAIL sync %s rc=%d\n", name, rc);
        return 1;
    }
    return 0;
}

int main(void)
{
    static uint8_t arena[4096] __attribute__((aligned(64)));
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    litenpu_baremetal_cfg_t cfg;
    void *bctx = NULL;
    litenpu_dev_addr_t dev_addr = 0ULL;
    void *host_ptr = NULL;
    uintptr_t arena_lo;
    uintptr_t arena_hi;
    uint64_t custom_offset;
    int rc;
    int failures = 0;

    if (ops == NULL || ops->name == NULL || strcmp(ops->name, "baremetal") != 0 ||
        ops->open == NULL || ops->close == NULL || ops->mem_alloc64 == NULL ||
        ops->mem_free64 == NULL || ops->mem_sync64 == NULL) {
        printf("FAIL backend ops table\n");
        return 1;
    }

    memset(&cfg, 0, sizeof(cfg));
    custom_offset = ((uintptr_t)arena > 0x40000000ULL) ? 0x40000000ULL : 0x1000ULL;
    cfg.arena_base          = (void *)(arena + 17);
    cfg.arena_bytes         = sizeof(arena) - 17u;
    cfg.num_cores           = 1u;
    cfg.csr_bases[0]        = (uintptr_t)0xf0008000UL;
    cfg.use_custom_dma_offset = 1u;
    cfg.dma_phys_offset     = (litenpu_dev_addr_t)custom_offset;
    cfg.clock_hz            = 50000000u;

    rc = ops->open("baremetal://0", &cfg, &bctx);
    if (rc != LITENPU_OK || bctx == NULL) {
        printf("FAIL open rc=%d\n", rc);
        return 1;
    }

    rc = ops->open("baremetal://0", &cfg, &bctx);
    if (rc != LITENPU_ERR_BUSY) {
        printf("FAIL double-open rc=%d\n", rc);
        return 1;
    }

    rc = ops->mem_alloc64(bctx, 256ULL, 64ULL, &dev_addr, &host_ptr);
    if (rc != LITENPU_OK || host_ptr == NULL) {
        printf("FAIL alloc rc=%d\n", rc);
        ops->close(bctx);
        return 1;
    }
    arena_lo = ((uintptr_t)(arena + 17) + 63u) & ~(uintptr_t)63u;
    arena_hi = (uintptr_t)arena + sizeof(arena);
    if ((uintptr_t)host_ptr < arena_lo || (uintptr_t)host_ptr + 256u > arena_hi ||
        (((uintptr_t)host_ptr) & 63u) != 0u ||
        dev_addr != (uint64_t)(uintptr_t)host_ptr - custom_offset) {
        printf("FAIL custom arena/address placement\n");
        ops->mem_free64(bctx, dev_addr, host_ptr, 256ULL);
        ops->close(bctx);
        return 1;
    }

    printf("METRIC host_ptr 0x%llx\n", (unsigned long long)(uintptr_t)host_ptr);
    printf("METRIC dev_addr 0x%llx\n", (unsigned long long)dev_addr);

    failures += run_sync(ops, bctx, dev_addr, host_ptr, 256ULL, 1u, "to_dev_aligned");
    failures += run_sync(ops, bctx, dev_addr, (uint8_t *)host_ptr + 7, 37ULL, 2u, "from_dev_odd");
    failures += run_sync(ops, bctx, dev_addr, (uint8_t *)host_ptr + 16, 65ULL, 3u, "both_odd");
    failures += run_sync(ops, bctx, dev_addr, (uint8_t *)host_ptr + 13, UINT64_MAX, 1u, "overflow_to");
    failures += run_sync(ops, bctx, dev_addr, (uint8_t *)host_ptr + 13, UINT64_MAX, 2u, "overflow_from");
    failures += run_sync(ops, bctx, dev_addr, NULL, 64ULL, 1u, "null_to");
    failures += run_sync(ops, bctx, dev_addr, host_ptr, 0ULL, 2u, "zero_from");

    ops->mem_free64(bctx, dev_addr, host_ptr, 256ULL);
    ops->close(bctx);

    if (failures != 0) {
        printf("FAIL count=%d\n", failures);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
"""

_PRE_INCLUDE_H = """\
#ifndef __BM_TEST_PRE_H
#define __BM_TEST_PRE_H
void test_record_fence(void);
#endif
"""


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


class TestBaremetalRangeCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("test_baremetal_range_cache")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls._host_cc = _find_compiler("CC", "gcc")
        if cls._host_cc is None:
            raise AssertionError("host C compiler (CC / gcc) is required")

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def _write_shim(self, root: Path, profile: dict) -> Path:
        shim_dir = root / "shim"
        gen_dir = shim_dir / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "soc.h").write_text(
            "#ifndef __GENERATED_SOC_H\n"
            "#define __GENERATED_SOC_H\n"
            f"{profile['soc']}"
            "#endif\n",
            encoding="utf-8",
        )
        (gen_dir / "csr.h").write_text(_GENERATED_CSR_H, encoding="utf-8")
        (gen_dir / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
        (shim_dir / "system.h").write_text(
            "#ifndef __SYSTEM_H\n"
            "#define __SYSTEM_H\n"
            "#include <stddef.h>\n"
            f"{profile['system']}"
            "#endif\n",
            encoding="utf-8",
        )
        (shim_dir / "pre.h").write_text(_PRE_INCLUDE_H, encoding="utf-8")
        return shim_dir

    def _build_and_run_profile(self, name: str, profile: dict) -> dict:
        root = self._work_root / name
        root.mkdir(parents=True, exist_ok=True)
        shim_dir = self._write_shim(root, profile)
        harness_c = root / "harness.c"
        harness_c.write_text(_TEST_HARNESS_C, encoding="utf-8")
        backend_obj = root / "backend_baremetal.o"
        harness_obj = root / "harness.o"
        binary = root / "probe"

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())

        backend_cmd = [
            self._host_cc,
            "-std=c99",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            f"-I{shim_dir}",
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            f"-include{shim_dir / 'pre.h'}",
            "-DLITENPU_BM_MEMORY_FENCE()=test_record_fence()",
            "-c",
            str(_BACKEND_SRC),
            "-o",
            str(backend_obj),
        ]
        proc = subprocess.run(backend_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"backend compile failed for profile {name}:\n{proc.stdout}\n{proc.stderr}",
        )

        harness_cmd = [
            self._host_cc,
            "-std=c99",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            f"-I{int_dir}",
            f"-I{inc_dir}",
            f"-I{com_dir}",
            "-c",
            str(harness_c),
            "-o",
            str(harness_obj),
        ]
        proc = subprocess.run(harness_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"harness compile failed for profile {name}:\n{proc.stdout}\n{proc.stderr}",
        )

        link_cmd = [
            self._host_cc,
            "-fsanitize=address,undefined",
            str(backend_obj),
            str(harness_obj),
            "-o",
            str(binary),
        ]
        proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"probe link failed for profile {name}:\n{proc.stdout}\n{proc.stderr}",
        )

        run_env = os.environ.copy()
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        proc = subprocess.run([str(binary)], env=run_env, capture_output=True, text=True,
                              timeout=15, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"probe run failed for profile {name} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS", proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)

        metrics: dict[str, int] = {}
        scenarios: dict[str, list[tuple[str, int, int]]] = {}
        current: str | None = None
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == "METRIC":
                metrics[parts[1]] = int(parts[2], 16)
            elif len(parts) == 2 and parts[0] == "SCENARIO":
                current = parts[1]
                scenarios[current] = []
            elif len(parts) == 4 and parts[0] == "EVENT":
                self.assertIsNotNone(current, f"EVENT outside scenario: {line}")
                scenarios[current].append(
                    (parts[1], int(parts[2], 16), int(parts[3], 16))
                )
        self.assertIn("host_ptr", metrics)
        self.assertIn("dev_addr", metrics)
        return {"metrics": metrics, "scenarios": scenarios}

    def _expected_events(
        self,
        profile: dict,
        host_ptr: int,
        offset: int | None,
        size: int,
        dir_bits: int,
    ) -> list[tuple[str, int, int]]:
        dcache = profile["dcache"]
        l2 = profile["l2"]
        ptr_bits = struct.calcsize("P") * 8
        if offset is None or size == 0:
            have_range = False
            addr = 0
            eff = 0
        else:
            have_range = True
            addr = host_ptr + offset
            max_len = (1 << ptr_bits) - addr
            eff = size if size <= max_len else max_len
            if eff > (1 << ptr_bits) - 1:
                eff = (1 << ptr_bits) - 1

        def to_dev() -> list[tuple[str, int, int]]:
            events: list[tuple[str, int, int]] = []
            if have_range:
                if dcache == "range":
                    events.append(("clean_range", addr, eff))
                elif dcache == "flush_fallback":
                    events.append(("flush_dcache", 0, 0))
                if l2 == "full":
                    events.append(("l2_flush", 0, 0))
                elif l2 == "range":
                    events.append(("l2_flush_range", addr, eff))
            events.append(("fence", 0, 0))
            return events

        def from_dev() -> list[tuple[str, int, int]]:
            events: list[tuple[str, int, int]] = []
            if have_range:
                if l2 == "full":
                    events.append(("l2_flush", 0, 0))
                elif l2 == "range":
                    events.append(("l2_flush_range", addr, eff))
                if dcache == "range":
                    events.append(("invd_range", addr, eff))
                elif dcache == "flush_fallback":
                    events.append(("flush_dcache", 0, 0))
            events.append(("fence", 0, 0))
            return events

        events = []
        if (dir_bits & _TO_DEV) != 0:
            events.extend(to_dev())
        if (dir_bits & _FROM_DEV) != 0:
            events.extend(from_dev())
        return events

    def test_range_cache_behavior_matrix(self) -> None:
        for name, profile in _PROFILES.items():
            with self.subTest(profile=name):
                result = self._build_and_run_profile(name, profile)
                host_ptr = result["metrics"]["host_ptr"]
                dev_addr = result["metrics"]["dev_addr"]
                self.assertGreater(host_ptr, 0)
                self.assertNotEqual(dev_addr, host_ptr)

                for scenario, offset, size, dir_bits in _SCENARIOS:
                    expected = self._expected_events(profile, host_ptr, offset, size, dir_bits)
                    self.assertEqual(
                        result["scenarios"].get(scenario),
                        expected,
                        f"profile={name} scenario={scenario}",
                    )

                # Range API profiles must never fall back to whole-cache D-cache flushes
                # for valid ranges, and all cache operations must carry exact spans.
                if profile["dcache"] == "range" or profile["l2"] == "range":
                    for scenario, events in result["scenarios"].items():
                        self.assertNotIn(
                            "flush_dcache",
                            [ev[0] for ev in events],
                            f"profile={name} scenario={scenario} used full dcache flush",
                        )
                # No-cache profiles must execute fence-only paths (no cache helpers at all).
                if profile["dcache"] == "none" and profile["l2"] == "none":
                    for scenario, events in result["scenarios"].items():
                        for op, _addr, _size in events:
                            self.assertEqual(op, "fence", f"profile={name} scenario={scenario}")

    def test_custom_arena_open_and_sync_path(self) -> None:
        # `range_l2_off` exercises canonical backend open/alloc/sync/free/close with a custom
        # unaligned arena base + custom DMA offset; `range_l2_on` covers the L2>0 lifecycle too.
        for name in ("range_l2_off", "range_l2_on"):
            with self.subTest(profile=name):
                result = self._build_and_run_profile(name, _PROFILES[name])
                host_ptr = result["metrics"]["host_ptr"]
                dev_addr = result["metrics"]["dev_addr"]
                self.assertEqual((host_ptr & 63), 0)
                self.assertNotEqual(dev_addr, host_ptr)
                trace = result["scenarios"]["to_dev_aligned"]
                self.assertEqual(trace[0][0], "clean_range")
                self.assertEqual(trace[0][1:], (host_ptr, 256))
                self.assertEqual(trace[-1][0], "fence")

    def test_nocache_profile_compiles_without_range_apis(self) -> None:
        # fallback_l2_off/on omit all range declarations/macros from system.h; compilation and
        # exact full-flush fallback behavior are covered by the matrix, keep explicit assertion.
        for name in ("fallback_l2_off", "fallback_l2_on"):
            with self.subTest(profile=name):
                result = self._build_and_run_profile(name, _PROFILES[name])
                events = result["scenarios"]["to_dev_aligned"]
                self.assertEqual(events[0], ("flush_dcache", 0, 0))
                self.assertEqual(events[-1], ("fence", 0, 0))

    def test_rv32_freestanding_compile_with_litex_shims(self) -> None:
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")
        self.assertIsNotNone(rv_nm, "riscv64-unknown-elf-nm is required (no silent skip)")
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        forbidden = {
            "malloc", "free", "calloc", "realloc", "__udivdi3", "__umoddi3",
            "__divdi3", "__moddi3",
        }
        for name in ("range_l2_on", "range_l2_range", "fallback_l2_on", "nocache_absent"):
            with self.subTest(profile=name):
                root = self._work_root / f"rv32_{name}"
                root.mkdir(parents=True, exist_ok=True)
                shim_dir = self._write_shim(root, _PROFILES[name])
                obj = root / "backend_baremetal.o"
                cmd = [
                    rv_gcc,
                    "-std=c99",
                    "-ffreestanding",
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-O1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{shim_dir}",
                    f"-I{inc_dir}",
                    f"-I{int_dir}",
                    f"-I{com_dir}",
                    "-c",
                    str(_BACKEND_SRC),
                    "-o",
                    str(obj),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"RV32 compile failed for profile {name}:\n{proc.stdout}\n{proc.stderr}",
                )
                nm_proc = subprocess.run(
                    [rv_nm, "-u", str(obj)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                undef = set()
                for line in nm_proc.stdout.splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[0] == "U":
                        undef.add(parts[1])
                self.assertEqual(sorted(undef & forbidden), [])


if __name__ == "__main__":
    unittest.main()
