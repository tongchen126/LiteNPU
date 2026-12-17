#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 1b precomputed exact-range sync schedule cache regressions.

Builds two deterministic v6 packages (a pure-HW single-segment synthetic GEMM
and the compiler's hybrid parametric deconv model), compiles a host C probe
against the canonical driver common sources + mock backend with test-only
executor/runtime counters enabled, and verifies:

* cold static-binding sync computes the exact-range schedule once and caches it;
* warm sync calls hit the schedule cache with zero tracker resolve / provenance
  range / first-validation-loop / per-slot stale-lookup calls, while syncing
  bit-identical BO_SYNC ranges (metrics calls/bytes/range/skip counters equal);
* pure-HW single-segment plans use the direct input/output fast path with zero
  tracker provenance scans even on the cold first use;
* workspace `grow_slices` binding-generation changes invalidate and rebuild the
  cache without changing synced bytes;
* direct-IO slot overrides participate in the static schedule cache keyed by an
  override binding signature: the first use builds an override schedule, warm
  repeats hit with zero tracker resolves and identical BO_SYNC metrics, and an
  override BO/offset change deterministically misses and rebuilds;
* repeated runner runs (per-segment TO/FROM phases) produce identical outputs
  on warm cache hits with zero tracker calls.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.mock_plan_runtime import build_synthetic_gemm_package
from test.harness.models import build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir("fix_p1b", "test_exec_sync_cache")
_PURE_PKG = _WORK_DIR / "pure_gemm.pkg.bin"
_HYBRID_PKG = _WORK_DIR / "hybrid_deconv.pkg.bin"
_PROBE_SRC = _WORK_DIR / "exec_sync_cache_probe.c"
_PROBE_BIN = _WORK_DIR / "exec_sync_cache_probe"

_HW_CFG = HardwareConfig(
    tile_m=16,
    tile_n=16,
    tile_k=16,
    simd_k=8,
    lanes_n=8,
    dma_bus_width=128,
    onchip_arena_bytes=0,
    features=HWFeature.FULL,
)


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if argv and shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {argv[0]!r} not found")
        return cc
    for name in ("gcc", "cc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    raise AssertionError("host C compiler required for sync schedule cache probe")


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C source in canonical driver/sources.mk")
    return [manifest_path.parent / rel for rel in rels]


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_PROBE_C, encoding="utf-8")
    env = get_tool_env(include_vivado=False)
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"
    manifest = _REPO_ROOT / "driver" / "sources.mk"
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    all_srcs = [_PROBE_SRC, *common_srcs, *backend_srcs]
    obj_dir = _WORK_DIR / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_TEST_EXEC_SYNC_COUNTERS",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent.resolve() == bak_dir.resolve()
        std = "-std=gnu99" if is_backend else "-std=c99"
        proc = subprocess.run(
            [cc, std, *base_flags, "-c", str(src), "-o", str(obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        return obj, proc

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"sync cache probe compile failed for {src.name}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            objs.append(obj)
    link = subprocess.run(
        [cc, "-pthread", *[str(o) for o in objs], "-lm", "-o", str(_PROBE_BIN)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if link.returncode != 0:
        raise AssertionError(
            f"sync cache probe link failed:\nSTDOUT:\n{link.stdout}\nSTDERR:\n{link.stderr}"
        )
    return _PROBE_BIN


def _build_fixtures() -> None:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    syn = build_synthetic_gemm_package(
        num_steps=2, m=8, n=16, k=16, tile_m=16, tile_n=16, tile_k=16,
        simd_k=8, seed=20261217,
    )
    _PURE_PKG.write_bytes(syn.pkg_bytes)
    comp = pb.compile_onnx_to_v6_package(build_parametric_deconv_onnx(), hw_config=_HW_CFG)
    _HYBRID_PKG.write_bytes(bytes(comp.pkg_bytes))


def _run_probe(*args: str) -> dict[str, int]:
    proc = subprocess.run(
        [str(_PROBE_BIN), *args],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"sync cache probe failed rc={proc.returncode} args={args}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    fields: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        for token in line.split():
            if "=" in token:
                key, value = token.split("=", 1)
                try:
                    fields[key] = int(value, 0)
                except ValueError:
                    pass
    return fields


class TestExecSyncScheduleCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _build_fixtures()
        _compile_probe()

    def test_01_hybrid_static_cache_warm_counters_and_metrics(self) -> None:
        f = _run_probe("hybrid", str(_HYBRID_PKG))
        self.assertEqual(f.get("pure"), 0, f)
        self.assertEqual(f.get("to_rc1"), 0, f)
        self.assertEqual(f.get("to_rc2"), 0, f)
        self.assertEqual(f.get("to_metrics_equal"), 1, f)
        self.assertEqual(f.get("to_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("to_warm_cache_misses"), 0, f)
        self.assertEqual(f.get("to_warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("to_warm_trk_to"), 0, f)
        self.assertEqual(f.get("to_warm_trk_from"), 0, f)
        self.assertEqual(f.get("to_warm_first_validation"), 0, f)
        self.assertEqual(f.get("to_warm_plan_add_slot"), 0, f)
        self.assertEqual(f.get("to_warm_steps_calls"), 1, f)
        self.assertEqual(f.get("to_warm_sync_begin"), 1, f)
        self.assertEqual(f.get("to_warm_slot_bo_ex"), 0, f)
        self.assertGreater(f.get("to_bytes", 0), 0, f)

        self.assertEqual(f.get("from_rc1"), 0, f)
        self.assertEqual(f.get("from_rc2"), 0, f)
        self.assertEqual(f.get("from_metrics_equal"), 1, f)
        self.assertEqual(f.get("from_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("from_warm_cache_misses"), 0, f)
        self.assertEqual(f.get("from_warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("from_warm_trk_to"), 0, f)
        self.assertEqual(f.get("from_warm_trk_from"), 0, f)
        self.assertEqual(f.get("from_warm_first_validation"), 0, f)
        self.assertEqual(f.get("from_warm_plan_add_slot"), 0, f)
        self.assertEqual(f.get("from_warm_steps_calls"), 1, f)
        self.assertEqual(f.get("from_warm_sync_begin"), 1, f)
        self.assertEqual(f.get("from_warm_slot_bo_ex"), 0, f)
        self.assertGreater(f.get("from_bytes", 0), 0, f)

    def test_02_grow_slices_invalidates_and_direct_override_cache(self) -> None:
        f = _run_probe("hybrid", str(_HYBRID_PKG))
        self.assertEqual(f.get("grow_rc"), 0, f)
        self.assertEqual(f.get("grow_rc_sync"), 0, f)
        self.assertEqual(f.get("grow_cache_hits"), 0, f)
        self.assertEqual(f.get("grow_cache_misses"), 1, f)
        self.assertEqual(f.get("grow_bytes_equal"), 1, f)
        self.assertEqual(f.get("grow_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("grow_warm_metrics_equal"), 1, f)
        self.assertEqual(f.get("grow_warm_trk_resolve"), 0, f)

        self.assertEqual(f.get("ov_rc1"), 0, f)
        self.assertEqual(f.get("ov1_cache_hits"), 0, f)
        self.assertEqual(f.get("ov1_cache_misses"), 1, f)
        self.assertGreater(f.get("ov1_trk_resolve"), 0, f)
        self.assertGreater(f.get("ov1_bytes"), 0, f)

        self.assertEqual(f.get("ov_rc2"), 0, f)
        self.assertEqual(f.get("ov2_cache_hits"), 1, f)
        self.assertEqual(f.get("ov2_cache_misses"), 0, f)
        self.assertEqual(f.get("ov2_trk_resolve"), 0, f)
        self.assertEqual(f.get("ov2_trk_to"), 0, f)
        self.assertEqual(f.get("ov2_trk_from"), 0, f)
        self.assertEqual(f.get("ov2_first_validation"), 0, f)
        self.assertEqual(f.get("ov2_plan_add_slot"), 0, f)
        self.assertEqual(f.get("ov2_metrics_equal"), 1, f)
        self.assertEqual(f.get("ov2_bytes"), f.get("ov1_bytes"), f)
        self.assertEqual(f.get("ov2_calls"), f.get("ov1_calls"), f)

        # Changed override BO (new incarnation/size) invalidates the cached
        # override schedule and rebuilds exact ranges.
        self.assertEqual(f.get("ov3_rc"), 0, f)
        self.assertEqual(f.get("ov3_cache_hits"), 0, f)
        self.assertEqual(f.get("ov3_cache_misses"), 1, f)
        self.assertGreater(f.get("ov3_trk_resolve"), 0, f)

        # Changing only the override slot offset also invalidates and
        # rebuilds exact ranges (step 0 accesses slot 4 at logical offset
        # 1024, so base offset 64 maps cleanly to BO offset 960).
        self.assertEqual(f.get("ov4_base_rc"), 0, f)
        self.assertEqual(f.get("ov4_base_hits"), 0, f)
        self.assertEqual(f.get("ov4_base_misses"), 1, f)
        self.assertEqual(f.get("ov4_warm_rc"), 0, f)
        self.assertEqual(f.get("ov4_warm_hits"), 1, f)
        self.assertEqual(f.get("ov4_warm_misses"), 0, f)
        self.assertEqual(f.get("ov4_rc"), 0, f)
        self.assertEqual(f.get("ov4_cache_hits"), 0, f)
        self.assertEqual(f.get("ov4_cache_misses"), 1, f)
        self.assertGreater(f.get("ov4_trk_resolve"), 0, f)
        self.assertEqual(f.get("ov4_bytes_equal"), 1, f)

    def test_03_pure_hw_single_segment_fast_path(self) -> None:
        f = _run_probe("pure", str(_PURE_PKG))
        self.assertEqual(f.get("pure"), 1, f)
        self.assertEqual(f.get("to_rc1"), 0, f)
        self.assertEqual(f.get("to_rc2"), 0, f)
        self.assertEqual(f.get("to_cold_trk_resolve"), 0, f)
        self.assertEqual(f.get("to_cold_trk_to"), 0, f)
        self.assertEqual(f.get("to_cold_trk_from"), 0, f)
        self.assertEqual(f.get("to_cold_first_validation"), 1, f)
        self.assertEqual(f.get("to_cold_cache_misses"), 1, f)
        self.assertEqual(f.get("to_metrics_equal"), 1, f)
        self.assertEqual(f.get("to_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("to_warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("to_warm_first_validation"), 0, f)
        self.assertGreater(f.get("to_bytes", 0), 0, f)

        self.assertEqual(f.get("from_rc1"), 0, f)
        self.assertEqual(f.get("from_rc2"), 0, f)
        self.assertEqual(f.get("from_cold_trk_resolve"), 0, f)
        self.assertEqual(f.get("from_cold_trk_from"), 0, f)
        self.assertEqual(f.get("from_metrics_equal"), 1, f)
        self.assertEqual(f.get("from_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("from_warm_trk_resolve"), 0, f)
        self.assertGreater(f.get("from_bytes", 0), 0, f)

    def test_04_runner_warm_segment_phases_zero_tracker_and_0ulp(self) -> None:
        f = _run_probe("runner", str(_HYBRID_PKG))
        self.assertEqual(f.get("open_rc"), 0, f)
        self.assertEqual(f.get("create_rc"), 0, f)
        self.assertEqual(f.get("run_rc0"), 0, f)
        self.assertEqual(f.get("run_rc1"), 0, f)
        self.assertEqual(f.get("mismatch"), 0, f)
        self.assertGreater(f.get("warm_cache_hits"), 0, f)
        self.assertEqual(f.get("warm_cache_misses"), 0, f)
        self.assertEqual(f.get("warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("warm_trk_to"), 0, f)
        self.assertEqual(f.get("warm_trk_from"), 0, f)
        self.assertEqual(f.get("warm_first_validation"), 0, f)


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_bo.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_range_sync.h"

static uint8_t g_scratch[262144];

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    fp = fopen(path, "rb");
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static litenpu_device_t *probe_open_mock(uint8_t device_local)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    int rc;

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = 1u;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = 0xFu;
    mcfg.tile_m = 16u;
    mcfg.tile_n = 16u;
    mcfg.tile_k = 16u;
    mcfg.simd_k = 8u;
    mcfg.lanes_n = 8u;
    mcfg.dma_bytes = 16u;
    mcfg.use_zero_onchip = true;
    mcfg.onchip_kb = 0u;
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = device_local;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri("mock://", &dcfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) return NULL;
    return dev;
}

static void reset_counters(void)
{
#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
    litenpu_test_exec_sync_workspace_steps_calls = 0u;
    litenpu_test_exec_sync_cache_hits = 0u;
    litenpu_test_exec_sync_cache_misses = 0u;
    litenpu_test_exec_sync_first_validation_calls = 0u;
    litenpu_test_exec_trk_resolve_access_calls = 0u;
    litenpu_test_exec_trk_to_range_calls = 0u;
    litenpu_test_exec_trk_from_range_calls = 0u;
    litenpu_test_exec_sync_plan_add_slot_calls = 0u;
    litenpu_test_runtime_workspace_sync_begin_calls = 0u;
    litenpu_test_runtime_stale_full_scans = 0u;
    litenpu_test_runtime_slot_bo_ex_calls = 0u;
#endif
}

static int metrics_equal(const litenpu_range_sync_metrics_t *a,
                         const litenpu_range_sync_metrics_t *b)
{
    return a->range_count_before == b->range_count_before &&
           a->range_count_after == b->range_count_after &&
           a->bytes_synced == b->bytes_synced &&
           a->bo_sync_calls == b->bo_sync_calls &&
           a->skipped_immutable == b->skipped_immutable &&
           a->skipped_onchip == b->skipped_onchip &&
           a->skipped_zero == b->skipped_zero &&
           a->skipped_unused == b->skipped_unused &&
           a->first_error == b->first_error;
}

static int probe_load_rt(const char *path,
                         litenpu_device_t **dev_out,
                         uint8_t **pkg_out,
                         litenpu_rt_model_t *rt,
                         litenpu_rt_workspace_t *ws)
{
    size_t pkg_len = 0u;
    uint8_t *pkg;
    litenpu_rt_model_cfg_t mcfg;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_device_t *dev;
    int rc;

    *pkg_out = NULL;
    *dev_out = NULL;
    pkg = probe_read_file(path, &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        free(pkg);
        return -1;
    }
    dev = probe_open_mock(1u);
    if (dev == NULL) {
        free(pkg);
        return -1;
    }
    litenpu_drv_memzero(rt, sizeof(*rt));
    litenpu_drv_memzero(ws, sizeof(*ws));
    litenpu_rt_model_cfg_init_default(&mcfg);
    mcfg.preferred_core = 0u;
    mcfg.copy_pkg_blob = false;
    rc = litenpu_rt_model_init(rt, dev, pkg, pkg_len, &mcfg);
    if (rc != LITENPU_OK) {
        litenpu_close(dev);
        free(pkg);
        return rc;
    }
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = 0u;
    wcfg.static_scratch_buf = g_scratch;
    wcfg.static_scratch_bytes = sizeof(g_scratch);
    rc = litenpu_rt_workspace_init(ws, dev, rt, &wcfg);
    if (rc != LITENPU_OK) {
        litenpu_rt_model_fini(rt);
        litenpu_close(dev);
        free(pkg);
        return rc;
    }
    *dev_out = dev;
    *pkg_out = pkg;
    return LITENPU_OK;
}

static void probe_unload_rt(litenpu_device_t *dev, uint8_t *pkg,
                            litenpu_rt_model_t *rt, litenpu_rt_workspace_t *ws)
{
    litenpu_rt_workspace_fini(ws);
    litenpu_rt_model_fini(rt);
    if (dev != NULL) litenpu_close(dev);
    free(pkg);
}

static int probe_case_hybrid(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_range_sync_metrics_t m1, m2, m3, m4, mo;
    uint32_t steps;
    int rc_load;
    int rc;
    uint32_t pure = 0u;
    litenpu_rt_slot_overrides_t ov;
    litenpu_bo_t *slot0;
    litenpu_bo_t *ovbo = NULL;
    uint64_t bytes_from;

    rc_load = probe_load_rt(pkg_path, &dev, &pkg, &rt, &ws);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d\n", rc_load);
        return 1;
    }
    steps = rt.loaded.step_count;
    if (rt.loaded.plan_cache != NULL) {
        pure = rt.loaded.plan_cache->plan_info.pure_hw_single_seg ? 1u : 0u;
    }

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m1);
    printf("to_rc1=%d\n", rc);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    printf("to_rc2=%d to_metrics_equal=%d to_bytes=%llu to_calls=%llu\n",
           rc, metrics_equal(&m1, &m2),
           (unsigned long long)m2.bytes_synced,
           (unsigned long long)m2.bo_sync_calls);
    printf("to_warm_cache_hits=%u to_warm_cache_misses=%u "
           "to_warm_trk_resolve=%u to_warm_trk_to=%u to_warm_trk_from=%u "
           "to_warm_first_validation=%u to_warm_plan_add_slot=%u "
           "to_warm_steps_calls=%u to_warm_sync_begin=%u to_warm_slot_bo_ex=%u\n",
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           litenpu_test_exec_sync_workspace_steps_calls,
           litenpu_test_runtime_workspace_sync_begin_calls,
           litenpu_test_runtime_slot_bo_ex_calls);

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m1);
    printf("from_rc1=%d\n", rc);
    bytes_from = m1.bytes_synced;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m2);
    printf("from_rc2=%d from_metrics_equal=%d from_bytes=%llu from_calls=%llu\n",
           rc, metrics_equal(&m1, &m2),
           (unsigned long long)m2.bytes_synced,
           (unsigned long long)m2.bo_sync_calls);
    printf("from_warm_cache_hits=%u from_warm_cache_misses=%u "
           "from_warm_trk_resolve=%u from_warm_trk_to=%u from_warm_trk_from=%u "
           "from_warm_first_validation=%u from_warm_plan_add_slot=%u "
           "from_warm_steps_calls=%u from_warm_sync_begin=%u from_warm_slot_bo_ex=%u\n",
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           litenpu_test_exec_sync_workspace_steps_calls,
           litenpu_test_runtime_workspace_sync_begin_calls,
           litenpu_test_runtime_slot_bo_ex_calls);

    rc = litenpu_rt_workspace_grow_slices(&ws, 2u);
    printf("grow_rc=%d\n", rc);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m3);
    printf("grow_rc_sync=%d grow_cache_hits=%u grow_cache_misses=%u "
           "grow_bytes_equal=%d\n",
           rc, litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           (m3.bytes_synced == bytes_from && m3.bo_sync_calls == m2.bo_sync_calls)
               ? 1 : 0);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m4);
    printf("grow_warm_rc=%d grow_warm_cache_hits=%u grow_warm_metrics_equal=%d "
           "grow_warm_trk_resolve=%u\n",
           rc, litenpu_test_exec_sync_cache_hits,
           metrics_equal(&m3, &m4),
           litenpu_test_exec_trk_resolve_access_calls);

    slot0 = litenpu_rt_slot_bo(&rt, &ws, 0u);
    litenpu_rt_slot_overrides_init(&ov);
    if (slot0 != NULL &&
        litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                         (size_t)slot0->size_bytes + 64u, &ovbo) == LITENPU_OK &&
        ovbo != NULL) {
        ov.slot_bos[0] = ovbo;
        ov.slot_offsets[0] = 0ULL;
    }
    reset_counters();
    litenpu_drv_memzero(&mo, sizeof(mo));
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, 0u, steps,
                                              (uint32_t)LITENPU_SYNC_TO_DEV,
                                              &ov, &mo);
    printf("ov_rc1=%d ov1_cache_hits=%u ov1_cache_misses=%u "
           "ov1_trk_resolve=%u ov1_bytes=%llu ov1_calls=%llu\n",
           rc, litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           (unsigned long long)mo.bytes_synced,
           (unsigned long long)mo.bo_sync_calls);
    {
        litenpu_range_sync_metrics_t mo1 = mo;
        reset_counters();
        litenpu_drv_memzero(&mo, sizeof(mo));
        rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, 0u, steps,
                                                  (uint32_t)LITENPU_SYNC_TO_DEV,
                                                  &ov, &mo);
        printf("ov_rc2=%d ov2_cache_hits=%u ov2_cache_misses=%u "
               "ov2_trk_resolve=%u ov2_trk_to=%u ov2_trk_from=%u "
               "ov2_first_validation=%u ov2_plan_add_slot=%u "
               "ov2_metrics_equal=%d ov2_bytes=%llu ov2_calls=%llu\n",
               rc, litenpu_test_exec_sync_cache_hits,
               litenpu_test_exec_sync_cache_misses,
               litenpu_test_exec_trk_resolve_access_calls,
               litenpu_test_exec_trk_to_range_calls,
               litenpu_test_exec_trk_from_range_calls,
               litenpu_test_exec_sync_first_validation_calls,
               litenpu_test_exec_sync_plan_add_slot_calls,
               metrics_equal(&mo1, &mo),
               (unsigned long long)mo.bytes_synced,
               (unsigned long long)mo.bo_sync_calls);
    }
    if (slot0 != NULL) {
        litenpu_bo_t *ovbo2 = NULL;
        litenpu_rt_slot_overrides_t ov2;
        if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                             (size_t)slot0->size_bytes + 64u,
                             &ovbo2) == LITENPU_OK && ovbo2 != NULL) {
            litenpu_rt_slot_overrides_init(&ov2);
            ov2.slot_bos[0] = ovbo2;
            ov2.slot_offsets[0] = 0ULL;
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, 0u, steps,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov2, &mo);
            printf("ov3_rc=%d ov3_cache_hits=%u ov3_cache_misses=%u "
                   "ov3_trk_resolve=%u\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses,
                   litenpu_test_exec_trk_resolve_access_calls);
            (void)litenpu_bo_free(dev, ovbo2);
        }
    }
    {
        litenpu_rt_slot_overrides_t ov4;
        litenpu_bo_t *slot4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
        litenpu_bo_t *ovbo4 = NULL;
        uint64_t ov4_bytes = 0ULL;

        litenpu_rt_slot_overrides_init(&ov4);
        if (slot4 != NULL &&
            litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                             (size_t)slot4->size_bytes + 64u,
                             &ovbo4) == LITENPU_OK && ovbo4 != NULL) {
            ov4.slot_bos[4] = ovbo4;
            ov4.slot_offsets[4] = 0ULL;
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, 0u, 1u,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov4, &mo);
            ov4_bytes = mo.bytes_synced;
            printf("ov4_base_rc=%d ov4_base_hits=%u ov4_base_misses=%u\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses);
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, 0u, 1u,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov4, &mo);
            printf("ov4_warm_rc=%d ov4_warm_hits=%u ov4_warm_misses=%u\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses);
            ov4.slot_offsets[4] = 64ULL;
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, 0u, 1u,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov4, &mo);
            printf("ov4_rc=%d ov4_cache_hits=%u ov4_cache_misses=%u "
                   "ov4_trk_resolve=%u ov4_bytes_equal=%d\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses,
                   litenpu_test_exec_trk_resolve_access_calls,
                   (mo.bytes_synced == ov4_bytes) ? 1 : 0);
        }
        if (ovbo4 != NULL) {
            (void)litenpu_bo_free(dev, ovbo4);
        }
    }
    if (ovbo != NULL) {
        (void)litenpu_bo_free(dev, ovbo);
    }

    printf("pure=%u\n", pure);
    probe_unload_rt(dev, pkg, &rt, &ws);
    return 0;
}

static int probe_case_pure(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_range_sync_metrics_t m1, m2;
    uint32_t steps;
    uint32_t pure = 0u;
    int rc_load;
    int rc;

    rc_load = probe_load_rt(pkg_path, &dev, &pkg, &rt, &ws);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d\n", rc_load);
        return 1;
    }
    steps = rt.loaded.step_count;
    if (rt.loaded.plan_cache != NULL) {
        pure = rt.loaded.plan_cache->plan_info.pure_hw_single_seg ? 1u : 0u;
    }

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m1);
    printf("to_rc1=%d to_cold_trk_resolve=%u to_cold_trk_to=%u "
           "to_cold_trk_from=%u to_cold_first_validation=%u "
           "to_cold_cache_misses=%u to_cold_cache_hits=%u\n",
           rc, litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_sync_cache_hits);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    printf("to_rc2=%d to_metrics_equal=%d to_warm_cache_hits=%u "
           "to_warm_trk_resolve=%u to_warm_first_validation=%u "
           "to_warm_plan_add_slot=%u to_bytes=%llu\n",
           rc, metrics_equal(&m1, &m2),
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           (unsigned long long)m2.bytes_synced);

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m1);
    printf("from_rc1=%d from_cold_trk_resolve=%u from_cold_trk_from=%u\n",
           rc, litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_from_range_calls);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m2);
    printf("from_rc2=%d from_metrics_equal=%d from_warm_cache_hits=%u "
           "from_warm_trk_resolve=%u from_bytes=%llu\n",
           rc, metrics_equal(&m1, &m2),
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_trk_resolve_access_calls,
           (unsigned long long)m2.bytes_synced);

    printf("pure=%u\n", pure);
    probe_unload_rt(dev, pkg, &rt, &ws);
    return 0;
}

static int probe_case_runner(const char *pkg_path)
{
    size_t pkg_len = 0u;
    uint8_t *pkg = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_runner_in_t in_d;
    litenpu_runner_out_t out_d;
    uint8_t *in_buf = NULL;
    uint8_t *out0 = NULL;
    uint8_t *out1 = NULL;
    int rc_open = 1, rc_create = -1, rc0 = -1, rc1 = -1;
    uint32_t mismatch = 0u;
    uint32_t i;

    pkg = probe_read_file(pkg_path, &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        free(pkg);
        printf("open_rc=1\n");
        return 0;
    }
    dev = probe_open_mock(1u);
    if (dev == NULL) {
        free(pkg);
        printf("open_rc=1\n");
        return 0;
    }
    rc_open = 0;
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.preferred_core = LITENPU_CORE_ANY;
    rc_create = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (rc_create == LITENPU_OK && runner != NULL) {
        if (litenpu_runner_get_input_info(runner, 0u, &in_info) != LITENPU_OK ||
            litenpu_runner_get_output_info(runner, 0u, &out_info) != LITENPU_OK) {
            rc_create = -1;
        }
    }
    if (rc_create == LITENPU_OK && runner != NULL) {
        in_buf = (uint8_t *)calloc(1u, (size_t)in_info.byte_size);
        out0 = (uint8_t *)calloc(1u, (size_t)out_info.byte_size);
        out1 = (uint8_t *)calloc(1u, (size_t)out_info.byte_size);
        if (in_buf == NULL || out0 == NULL || out1 == NULL) {
            rc_create = -1;
        } else {
            for (i = 0u; i < in_info.byte_size; ++i) {
                in_buf[i] = (uint8_t)((i * 13u + 7u) & 0xFFu);
            }
            litenpu_drv_memzero(&in_d, sizeof(in_d));
            litenpu_drv_memzero(&out_d, sizeof(out_d));
            in_d.data = in_buf;
            in_d.byte_size = in_info.byte_size;
            out_d.data = out0;
            out_d.byte_size = out_info.byte_size;
            rc0 = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, NULL);
            out_d.data = out1;
            reset_counters();
            rc1 = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, NULL);
            for (i = 0u; i < out_info.byte_size; ++i) {
                if (out0[i] != out1[i]) mismatch += 1u;
            }
        }
    }
    printf("open_rc=%d create_rc=%d run_rc0=%d run_rc1=%d mismatch=%u "
           "warm_cache_hits=%u warm_cache_misses=%u warm_trk_resolve=%u "
           "warm_trk_to=%u warm_trk_from=%u warm_first_validation=%u\n",
           rc_open, rc_create, rc0, rc1, mismatch,
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls);
    if (runner != NULL) litenpu_runner_destroy(runner);
    if (dev != NULL) litenpu_close(dev);
    free(in_buf);
    free(out0);
    free(out1);
    free(pkg);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s hybrid|pure|runner <pkg>\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "hybrid") == 0) return probe_case_hybrid(argv[2]);
    if (strcmp(argv[1], "pure") == 0) return probe_case_pure(argv[2]);
    if (strcmp(argv[1], "runner") == 0) return probe_case_runner(argv[2]);
    return 2;
}
"""


if __name__ == "__main__":
    unittest.main()
