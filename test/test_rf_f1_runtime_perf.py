#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""RF-F1 runtime capacity/performance regression suite.

Covers four blocking runtime fixes on deterministic v6 packages:

1. Bare-metal static-pool gpt2-proxy batch4: 171 descriptor templates per
   slice would exceed the 512-descriptor runner pool with four per-slice
   copies; demoted ONCHIP batch slices must reuse the single shared baked
   descriptor buffer (no stream descriptor slot claim), stay within the
   production caps/budget, and produce 0-ULP output without POOL_EXHAUSTED.
2. Library sync/batch/async hot-path caches: warm sync must hit the static
   sync schedule cache with zero tracker resolves and zero per-slot
   ``slot_bo_ex`` scans; batch4 and depth-4 async must keep Stage-2-level
   per-inference BO sync call/byte budgets instead of per-slice expansion.
3. Low-microsecond raw_host/raw_bo sync/adapter root cause: the direct-IO
   runner path must not regress to repeated override/liveness lookups
   (``slot_bo_ex == 0``) and must remain zero host allocation per inference.
4. FORCE_CPU on ONCHIP workspace slots: FORCE_CPU must map plan-declared
   ONCHIP slots to host-visible DDR ARENA up front (0-ULP), while AUTO keeps
   the ONCHIP mapping untouched.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from litenpu.common import DType, HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from litenpu.compiler import plan_schema as ps
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder
from test.model_matrix.builders import build_gpt2_proxy

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir("fix_logs", "rf_f1_runtime_perf")
_BM_SRC = _WORK_DIR / "rf_f1_bm_probe.c"
_LIB_SRC = _WORK_DIR / "rf_f1_lib_probe.c"
_BM_BIN = _WORK_DIR / "rf_f1_bm_probe"
_LIB_BIN = _WORK_DIR / "rf_f1_lib_probe"

_HW = HardwareConfig(
    tile_m=16,
    tile_n=16,
    tile_k=16,
    simd_k=8,
    lanes_n=8,
    dma_bus_width=128,
    onchip_arena_bytes=65536,
    features=HWFeature.FULL,
)


def _cc_cmd() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        for candidate in ("gcc", "cc", "clang"):
            found = shutil.which(candidate)
            if found:
                return [found]
        raise AssertionError("host C compiler unavailable (no silent skip)")
    if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _compile_jobs(
    cc: list[str],
    jobs: list[tuple[Path, Path, list[str]]],
    env: dict[str, str],
) -> list[Path]:
    def _one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        return obj, proc

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        for job, (obj, proc) in zip(jobs, pool.map(_one, jobs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"compile failed for {job[0].name}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            objs.append(obj)
    return objs


def _link(cc: list[str], objs: list[Path], out: Path, env: dict[str, str]) -> Path:
    proc = subprocess.run(
        [*cc, "-O1", "-pthread", *[str(o) for o in objs], "-lm", "-o", str(out)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"link failed for {out.name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return out


def _write_fixtures() -> dict[str, object]:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    gpt = compile_onnx_to_package(build_gpt2_proxy(), hw_config=_HW)
    gpt_pkg = _WORK_DIR / "gpt2.pkg.bin"
    gpt_pkg.write_bytes(gpt.pkg_bytes)
    parsed = ps.parse_v6_package(gpt.pkg_bytes)
    template_count = int(parsed.plan_header.template_count)
    in_bytes = int(gpt.header.input_bytes)
    out_bytes = int(gpt.header.output_bytes)
    in_stride = (in_bytes + 63) // 64 * 64
    out_stride = (out_bytes + 63) // 64 * 64
    emu = GoldenTileEmulator(gpt.pkg_bytes, hw_config=_HW)
    rng = np.random.default_rng(20261218)
    inputs = np.zeros((4, in_stride), dtype=np.uint8)
    golden = np.zeros((4, out_stride), dtype=np.uint8)
    for idx in range(4):
        arr = rng.integers(-128, 128, size=in_bytes, dtype=np.int8)
        inputs[idx, :in_bytes] = np.frombuffer(arr.tobytes(), dtype=np.uint8)
        out = np.asarray(emu.run(arr), dtype=np.int8).reshape(-1)
        if out.size != out_bytes:
            raise AssertionError(f"gpt2 oracle output {out.size} != {out_bytes}")
        golden[idx, :out_bytes] = np.frombuffer(out.tobytes(), dtype=np.uint8)
    gpt_in = _WORK_DIR / "gpt2_in4.bin"
    gpt_gold = _WORK_DIR / "gpt2_gold4.bin"
    gpt_in.write_bytes(inputs.tobytes())
    gpt_gold.write_bytes(golden.tobytes())

    rng2 = np.random.default_rng(2027)
    builder = OnnxQDQGraphBuilder("rf_f1_onchip", act_dtype=DType.INT8)
    x = builder.qdq("X", "in", 0.04, -3)
    h = builder.linear(rng2, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = builder.linear(rng2, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    onchip_model = builder.finalize("X", (8, 16), y, (8, 16))
    onchip = compile_onnx_to_package(onchip_model, hw_config=_HW)
    onchip_parsed = ps.parse_v6_package(onchip.pkg_bytes)
    onchip_req = int(onchip_parsed.plan_header.total_onchip_bytes)
    if onchip_req <= 0:
        raise AssertionError("ONCHIP fixture has zero total_onchip_bytes")
    onchip_pkg = _WORK_DIR / "onchip.pkg.bin"
    onchip_pkg.write_bytes(onchip.pkg_bytes)
    onchip_in_bytes = int(onchip.header.input_bytes)
    onchip_out_bytes = int(onchip.header.output_bytes)
    if onchip_in_bytes > 256 or onchip_out_bytes > 256:
        raise AssertionError("ONCHIP fixture exceeds static probe buffers")
    emu2 = GoldenTileEmulator(onchip.pkg_bytes, hw_config=_HW)
    arr2 = rng2.integers(-128, 128, size=onchip_in_bytes, dtype=np.int8)
    y2 = np.asarray(emu2.run(arr2), dtype=np.int8).reshape(-1)
    if y2.size != onchip_out_bytes:
        raise AssertionError("ONCHIP oracle shape mismatch")
    onchip_in = _WORK_DIR / "onchip_in.bin"
    onchip_gold = _WORK_DIR / "onchip_gold.bin"
    onchip_in.write_bytes(arr2.tobytes())
    onchip_gold.write_bytes(y2.tobytes())
    return {
        "gpt_pkg": gpt_pkg,
        "gpt_in": gpt_in,
        "gpt_gold": gpt_gold,
        "gpt_in_bytes": in_bytes,
        "gpt_out_bytes": out_bytes,
        "gpt_in_stride": in_stride,
        "gpt_out_stride": out_stride,
        "template_count": template_count,
        "onchip_pkg": onchip_pkg,
        "onchip_in": onchip_in,
        "onchip_gold": onchip_gold,
        "onchip_req": onchip_req,
    }


def _manifest_source_paths(var_name: str) -> list[Path]:
    manifest = _REPO_ROOT / "driver" / "sources.mk"
    text = manifest.read_text(encoding="utf-8").replace("\\\n", " ")
    in_var = False
    found: list[Path] = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if in_var:
            if not raw_line.rstrip().endswith("\\"):
                in_var = False
            tokens = line.replace("\\", " ").split()
            for tok in tokens:
                tok = tok.replace("$(LITENPU_DRIVER_DIR)", "driver")
                if tok.startswith("driver/"):
                    found.append(_REPO_ROOT / tok)
            continue
        if line.startswith(var_name) and (":=" in line or "=" in line):
            in_var = raw_line.rstrip().endswith("\\")
            rhs = line.split(":=", 1)[-1] if ":=" in line else line.split("=", 1)[-1]
            for tok in rhs.replace("\\", " ").split():
                tok = tok.replace("$(LITENPU_DRIVER_DIR)", "driver")
                if tok.startswith("driver/"):
                    found.append(_REPO_ROOT / tok)
    if not found:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    return found


def _compile_baremetal_probe(cc: list[str], env: dict[str, str]) -> Path:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _BM_SRC.write_text(_BM_PROBE_C, encoding="utf-8")
    inc = [
        Path(get_driver_include_dir()),
        Path(get_driver_internal_include_dir()),
        Path(get_driver_common_dir()),
        Path(get_driver_backends_dir()),
    ]
    common_srcs = sorted(Path(get_driver_common_dir()).glob("*.c"))
    backend_srcs = _manifest_source_paths("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    common_flags = [
        "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        *[f"-I{d}" for d in inc],
    ]
    probe_flags = [
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-pthread",
        *[f"-I{d}" for d in inc],
    ]
    obj_dir = _WORK_DIR / "objs_bm"
    jobs: list[tuple[Path, Path, list[str]]] = []
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", common_flags))
    for src in backend_srcs:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", probe_flags))
    jobs.append((_BM_SRC, obj_dir / "probe.o", probe_flags))
    objs = _compile_jobs(cc, jobs, env)
    return _link(cc, objs, _BM_BIN, env)


def _compile_library_probe(cc: list[str], env: dict[str, str]) -> Path:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _LIB_SRC.write_text(_LIB_PROBE_C, encoding="utf-8")
    inc = [
        Path(get_driver_include_dir()),
        Path(get_driver_internal_include_dir()),
        Path(get_driver_common_dir()),
        Path(get_driver_backends_dir()),
    ]
    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-function",
        "-Wno-unused-parameter",
        "-DLITENPU_TEST_EXEC_SYNC_COUNTERS",
        *[f"-I{d}" for d in inc],
    ]
    common_srcs = sorted(Path(get_driver_common_dir()).glob("*.c"))
    obj_dir = _WORK_DIR / "objs_lib"
    jobs: list[tuple[Path, Path, list[str]]] = []
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", ["-std=c99", *base_flags]))
    jobs.append((_LIB_SRC, obj_dir / "probe.o", ["-std=gnu99", *base_flags, "-pthread"]))
    objs = _compile_jobs(cc, jobs, env)
    return _link(cc, objs, _LIB_BIN, env)


class TestRfF1RuntimePerf(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _cc_cmd()
        cls.env = get_tool_env(include_vivado=False)
        cls.fixtures = _write_fixtures()
        cls.bm_probe = _compile_baremetal_probe(cls.cc, cls.env)
        cls.lib_probe = _compile_library_probe(cls.cc, cls.env)

    def _run(self, binary: Path, *args: object, timeout: int = 90) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [str(binary), *[str(a) for a in args]],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc

    def _run_lib(self, exec_mode: str, io_mode: str, iters: int) -> dict[str, object]:
        proc = self._run(self.lib_probe, exec_mode, io_mode, self.fixtures["gpt_pkg"], iters)
        self.assertEqual(
            proc.returncode, 0,
            f"lib probe {exec_mode}/{io_mode} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, f"lib probe produced no output: {proc.stderr}")
        data = json.loads(lines[-1])
        self.assertEqual(data["exec"], exec_mode)
        self.assertEqual(data["io"], io_mode)
        return data

    def _assert_common_warm_counters(self, data: dict[str, object]) -> None:
        self.assertEqual(data["graph_create"], 0)
        self.assertEqual(data["graph_destroy"], 0)
        self.assertEqual(data["host_alloc_calls"], 0)
        self.assertEqual(data["mem_alloc"], 0)
        self.assertEqual(data["stale_scans"], 0)
        self.assertEqual(data["slot_bo_ex"], 0)
        self.assertEqual(data["first_valid"], 0)
        self.assertEqual(data["resolve"], 0)
        self.assertEqual(data["to_range"], 0)
        self.assertEqual(data["from_range"], 0)
        self.assertEqual(data["add_slot"], 0)
        self.assertEqual(data["misses"], 0)
        self.assertEqual(data["hits"], data["ws_steps"])
        self.assertGreaterEqual(int(data["ws_steps"]), int(data["total_infs"]))

    def test_01_baremetal_gpt2_batch4_shared_templates_no_pool_exhaustion(self) -> None:
        tc = int(self.fixtures["template_count"])
        self.assertGreaterEqual(tc, 129, f"gpt2 proxy template_count={tc} too small")
        self.assertLessEqual(tc, 512, f"gpt2 proxy template_count={tc} exceeds desc cap")
        self.assertGreater(tc * 4, 512, "expected 4x per-slice template copies to overflow 512 cap")
        proc = self._run(
            self.bm_probe, "batch",
            self.fixtures["gpt_pkg"], self.fixtures["gpt_in"], self.fixtures["gpt_gold"],
        )
        self.assertEqual(
            proc.returncode, 0,
            f"baremetal batch4 probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("batch_rc=0", proc.stdout)
        self.assertIn("batch_mismatch=0", proc.stdout)
        self.assertIn("PASS batch", proc.stdout)

    def test_02_force_cpu_onchip_workspace_maps_to_host_ddr_zero_ulp(self) -> None:
        self.assertGreater(int(self.fixtures["onchip_req"]), 0)
        proc = self._run(
            self.bm_probe, "force",
            self.fixtures["onchip_pkg"], self.fixtures["onchip_in"], self.fixtures["onchip_gold"],
        )
        self.assertEqual(
            proc.returncode, 0,
            f"FORCE_CPU ONCHIP probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("auto_ws_rc=0", proc.stdout)
        self.assertIn("force_ws_rc=0", proc.stdout)
        self.assertIn("force_rc=0", proc.stdout)
        self.assertIn("PASS force", proc.stdout)

    def test_03_library_sync_schedule_and_direct_io_cache_zero_slot_bo_ex(self) -> None:
        iters = 20
        expected = {
            "raw_host": (2, 1888),
            "raw_bo": (3, 2816),
        }
        for io_mode, (sync_calls, sync_bytes) in expected.items():
            with self.subTest(io_mode=io_mode):
                data = self._run_lib("sync", io_mode, iters)
                total = int(data["total_infs"])
                self.assertEqual(total, iters)
                self._assert_common_warm_counters(data)
                self.assertEqual(data["ws_steps"], 2 * total)
                self.assertEqual(data["hits"], 2 * total)
                self.assertEqual(data["mem_sync"], sync_calls * total)
                self.assertEqual(data["mem_sync_bytes"], sync_bytes * total)
                self.assertEqual(data["submit_graph"], total)
                self.assertEqual(data["submit_batch"], 0)
                self.assertEqual(data["wait_fence"], total)

    def test_04_library_batch_async_multi_slot_sync_budget(self) -> None:
        iters = 8
        expected = {
            "raw_host": (2, 1888),
            "raw_bo": (3, 2816),
        }
        for exec_mode in ("batch", "async"):
            for io_mode, (sync_calls, sync_bytes) in expected.items():
                with self.subTest(exec_mode=exec_mode, io_mode=io_mode):
                    data = self._run_lib(exec_mode, io_mode, iters)
                    total = int(data["total_infs"])
                    self.assertEqual(total, iters * 4)
                    self._assert_common_warm_counters(data)
                    self.assertLessEqual(data["ws_steps"], 2 * total)
                    self.assertEqual(data["mem_sync"], sync_calls * total)
                    self.assertEqual(data["mem_sync_bytes"], sync_bytes * total)
                    self.assertEqual(data["submit_batch"] if exec_mode == "batch" else 0,
                                     iters if exec_mode == "batch" else 0)
                    if exec_mode == "batch":
                        self.assertEqual(data["submit_graph"], 0)
                        self.assertEqual(data["batch_items"], total)
                        self.assertEqual(data["wait_fence"], iters)
                    else:
                        self.assertEqual(data["async_depth"], 4)
                        self.assertFalse(data["async_fallback"])
                        self.assertEqual(data["submit_graph"], total)
                        self.assertEqual(data["submit_batch"], 0)
                        self.assertEqual(data["wait_fence"], total)


_BM_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_pool.h"
#include "litenpu_session.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

#define BM_URI "mock://?cores=1&features=0x1f&base=0x200000000&device_local=0&onchip_kb=64"

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int open_static_mock(litenpu_device_t **dev_out)
{
    litenpu_device_cfg_t dcfg;
    int rc;
    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_uri(BM_URI, &dcfg, dev_out);
    if (rc != LITENPU_OK) return rc;
    if ((*dev_out)->pool != litenpu_pool_default()) return LITENPU_ERR_INVALID_ARG;
    if ((*dev_out)->hooks.host_alloc != NULL) return LITENPU_ERR_INVALID_ARG;
    return LITENPU_OK;
}

static int load_model(litenpu_device_t *dev, const char *pkg_path,
                      litenpu_model_t **model_out, uint8_t **pkg_out)
{
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t diag;
    size_t len = 0u;
    uint8_t *pkg = read_file(pkg_path, &len);
    int rc;
    if (pkg == NULL || len == 0u) return LITENPU_ERR_BAD_PACKAGE;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = false;
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.enable_hw_baking = true;
    mcfg.timeout_ms = 5000u;
    litenpu_load_diag_init(&diag);
    rc = litenpu_model_load_buffer_ex(dev, pkg, len, &mcfg, model_out, &diag);
    if (rc != LITENPU_OK) { free(pkg); return rc; }
    *pkg_out = pkg;
    return LITENPU_OK;
}

static int scenario_batch4(const char *pkg_path, const char *in_path,
                           const char *gold_path, const char *mode)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_io_info_t in_info, out_info;
    litenpu_bo_t *in_bo = NULL, *out_bo = NULL;
    litenpu_run_stats_t stats;
    litenpu_runner_in_t ins[1];
    litenpu_runner_out_t outs[1];
    uint8_t *pkg = NULL, *in_blob = NULL, *gold_blob = NULL;
    size_t in_len = 0u, gold_len = 0u;
    uint32_t in_bytes, out_bytes, in_stride, out_stride;
    uint32_t cap = 0u, used = 0u;
    uint32_t i;
    int rc;
    int force = (strcmp(mode, "force") == 0);

    CHECK(LITENPU_RUNNER_STATIC_DESC_CAP == 512u, "desc cap 512");
    CHECK(LITENPU_RUNNER_STATIC_STREAM_CAP == 512u, "stream cap 512");
    CHECK(LITENPU_POOL_STATIC_BUDGET_BYTES == 655360u, "pool budget 640 KiB");
    CHECK(LITENPU_POOL_RUNNER_SLOT_BYTES <= 13824u, "runner slot budget");

    rc = open_static_mock(&dev);
    CHECK(rc == LITENPU_OK && dev != NULL, "open static mock");
    CHECK(dev->pool == litenpu_pool_default(), "default static pool");
    CHECK(dev->hooks.host_alloc == NULL, "no host alloc static");

    rc = load_model(dev, pkg_path, &model, &pkg);
    CHECK(rc == LITENPU_OK && model != NULL, "load model");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK, "in info");
    CHECK(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK, "out info");
    in_bytes = in_info.byte_size;
    out_bytes = out_info.byte_size;
    in_stride = (in_bytes + 63u) & ~63u;
    out_stride = (out_bytes + 63u) & ~63u;

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.enable_hw_baking = true;
    rcfg.fallback_policy = force ? LITENPU_FALLBACK_FORCE_CPU : LITENPU_FALLBACK_AUTO_CPU;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    CHECK(rc == LITENPU_OK && runner != NULL, "runner create");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner slot claimed");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner desc slot claimed");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) == LITENPU_OK &&
          used == 0u, "stream desc slot lazy/unclaimed");

    if (force) {
        litenpu_rt_model_t *rt = litenpu_model_get_rt_model(model);
        litenpu_rt_workspace_cfg_t wcfg;
        litenpu_rt_workspace_t ws;
        litenpu_rt_sync_state_t ws_sync;
        uint32_t slot4 = 0u, found4 = 0u;
        CHECK(rt != NULL && litenpu_rt_model_get_onchip_required_bytes(rt) > 0ULL,
              "onchip model req");
        for (i = 0u; i < litenpu_rt_model_slot_count(rt); ++i) {
            const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
            if (ms != NULL && !litenpu_rt_owner_is_model_owned(ms->owner_class) &&
                ms->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                slot4 = i; found4 = 1u; break;
            }
        }
        CHECK(found4 != 0u, "onchip plan slot");
        memset(&ws, 0, sizeof(ws));
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        {
            static uint8_t scratch2[4096] __attribute__((aligned(64)));
            wcfg.static_scratch_buf = scratch2;
            wcfg.static_scratch_bytes = sizeof(scratch2);
        }
        wcfg.allow_onchip_ddr_fallback = true;
        wcfg.sync_state = &ws_sync;
        rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
        printf("auto_ws_rc=%d code=%d\n", rc, (int)litenpu_rt_workspace_get_diag(&ws)->code);
        CHECK(rc == LITENPU_OK, "auto ws init");
        CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws) == 0u &&
              litenpu_rt_workspace_get_onchip_reserved_bytes(&ws) > 0u,
              "auto workspace keeps ONCHIP");
        {
            litenpu_bo_t *sbo = litenpu_rt_slot_bo(rt, &ws, slot4);
            lp_slot_binding_t sb;
            CHECK(sbo != NULL && sbo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                  sbo->host_ptr == NULL, "auto ONCHIP slot host-unmapped");
            CHECK(litenpu_rt_workspace_get_slot_binding_ex(rt, &ws, slot4, NULL, &sb) == LITENPU_OK &&
                  sb.valid == 1u && sb.space_id == (uint8_t)LITENPU_SPACE_ONCHIP,
                  "auto ONCHIP binding space");
        }
        litenpu_rt_workspace_fini(&ws);

        memset(&ws, 0, sizeof(ws));
        wcfg.allow_onchip_ddr_fallback = true;
        wcfg.force_ddr_workspace = true;
        wcfg.sync_state = &ws_sync;
        rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
        printf("force_ws_rc=%d code=%d\n", rc,
               (int)litenpu_rt_workspace_get_diag(&ws)->code);
        CHECK(rc == LITENPU_OK, "force_ddr ws init");
        CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws) == 1u &&
              litenpu_rt_workspace_get_onchip_reserved_bytes(&ws) == 0ULL &&
              litenpu_rt_workspace_get_onchip_fallback_mask(&ws) != 0u,
              "force_ddr maps ONCHIP to DDR");
        CHECK(litenpu_rt_workspace_required_bytes(&ws) ==
              litenpu_rt_workspace_get_device_required_bytes(&ws),
              "force_ddr device bytes");
        {
            litenpu_bo_t *sbo = litenpu_rt_slot_bo(rt, &ws, slot4);
            lp_slot_binding_t sb;
            CHECK(sbo != NULL && sbo->space_id == (uint8_t)LITENPU_SPACE_ARENA &&
                  sbo->host_ptr != NULL, "force_ddr slot host-visible DDR");
            CHECK(litenpu_rt_workspace_get_slot_binding_ex(rt, &ws, slot4, NULL, &sb) == LITENPU_OK &&
                  sb.valid == 1u && sb.space_id == (uint8_t)LITENPU_SPACE_ARENA,
                  "force_ddr binding space");
        }
        litenpu_rt_workspace_fini(&ws);
    }

    if (!force) {
        in_blob = read_file(in_path, &in_len);
        gold_blob = read_file(gold_path, &gold_len);
        CHECK(in_blob != NULL && gold_blob != NULL, "read batch fixtures");
        CHECK(in_len == (size_t)4u * in_stride && gold_len == (size_t)4u * out_stride,
              "batch fixture sizes");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)4u * in_stride, &in_bo) == LITENPU_OK &&
              in_bo != NULL, "alloc batch in BO");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)4u * out_stride, &out_bo) == LITENPU_OK &&
              out_bo != NULL, "alloc batch out BO");
        memcpy(litenpu_bo_host_ptr(in_bo), in_blob, in_len);
        memset(litenpu_bo_host_ptr(out_bo), 0xA5, (size_t)4u * out_stride);
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_run_batch_bo(runner, in_bo, in_stride, out_bo, out_stride,
                                         4u, LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &stats);
        printf("batch_rc=%d\n", rc);
        CHECK(rc == LITENPU_OK, "batch4 must not pool-exhaust");
        CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
              used == 1u, "single shared descriptor slot");
        CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) == LITENPU_OK &&
              used == 0u, "no stream descriptor slot claimed");
        {
            const uint8_t *out_host = (const uint8_t *)litenpu_bo_host_ptr(out_bo);
            uint32_t mism = 0u;
            for (i = 0u; i < 4u; ++i) {
                const uint8_t *got = out_host + (size_t)i * out_stride;
                const uint8_t *exp = gold_blob + (size_t)i * out_stride;
                uint32_t j;
                for (j = 0u; j < out_bytes; ++j) {
                    if (got[j] != exp[j]) mism++;
                }
            }
            printf("batch_mismatch=%u\n", mism);
            CHECK(mism == 0u, "batch4 0-ULP");
        }
        /* Reuse batch4 a second time to exercise cached slices/counters. */
        memset(litenpu_bo_host_ptr(out_bo), 0x5A, (size_t)4u * out_stride);
        rc = litenpu_runner_run_batch_bo(runner, in_bo, in_stride, out_bo, out_stride,
                                         4u, LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, NULL);
        CHECK(rc == LITENPU_OK, "batch4 reuse");
        CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) == LITENPU_OK &&
              used == 0u, "stream slot still unclaimed on reuse");
        if (in_bo != NULL) (void)litenpu_bo_free(dev, in_bo);
        if (out_bo != NULL) (void)litenpu_bo_free(dev, out_bo);
    } else {
        uint8_t in_buf[256];
        uint8_t out_buf[256];
        size_t in_len2 = 0u, gold_len2 = 0u;
        uint8_t *in2 = read_file(in_path, &in_len2);
        uint8_t *g2 = read_file(gold_path, &gold_len2);
        CHECK(in2 != NULL && g2 != NULL && in_len2 == in_bytes && gold_len2 == out_bytes,
              "force_cpu fixture sizes");
        memcpy(in_buf, in2, in_len2);
        memset(out_buf, 0xA5, sizeof(out_buf));
        memset(&ins, 0, sizeof(ins));
        memset(&outs, 0, sizeof(outs));
        ins[0].data = in_buf; ins[0].byte_size = in_bytes;
        outs[0].data = out_buf; outs[0].byte_size = out_bytes;
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_run_multi(runner, ins, 1u, outs, 1u, &stats);
        printf("force_rc=%d\n", rc);
        CHECK(rc == LITENPU_OK, "force_cpu run succeeds");
        CHECK(memcmp(out_buf, g2, out_bytes) == 0, "force_cpu 0-ULP");
        free(in2); free(g2);
    }

    litenpu_runner_destroy(runner);
    runner = NULL;
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER, &cap, &used) == LITENPU_OK &&
          used == 0u, "runner slot released");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
          used == 0u, "desc slot released");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) == LITENPU_OK &&
          used == 0u, "stream slot released");
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    free(pkg);
    free(in_blob);
    free(gold_blob);
    printf("PASS %s\n", mode);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s batch|force pkg [in gold] | force pkg in gold\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "batch") == 0 && argc == 5) {
        return scenario_batch4(argv[2], argv[3], argv[4], "batch");
    }
    if (strcmp(argv[1], "force") == 0 && argc == 5) {
        return scenario_batch4(argv[2], argv[3], argv[4], "force");
    }
    fprintf(stderr, "bad args\n");
    return 2;
}
"""

_LIB_PROBE_C = r"""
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
#include "litenpu_scheduler.h"
#include "litenpu_session.h"
#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
#include "litenpu_executor.h"
#include "litenpu_runtime.h"
#endif

#define MAX_BOS 4096u
#define MAX_GRAPHS 1024u
#define MAX_IO 8u
#define MAX_BATCH 8u
#define MEM_BYTES (128ULL * 1024ULL * 1024ULL)
#define TOKEN_MASK ((1ULL << 36) - 1ULL)

typedef struct {
    uint64_t graph_create, graph_destroy, submit_graph, submit_batch;
    uint64_t batch_items, wait_fence, poll_fence, mem_sync, mem_sync_bytes;
    uint64_t mem_alloc, mem_free, bo_bytes_live, bo_live_count, host_alloc_calls;
    uint64_t host_free_calls, host_live_count;
} bcnt_t;

typedef struct { bool used; uint32_t handle; void *ptr; uint64_t size; } bbo_t;
typedef struct { bool used; uint32_t handle; } bgraph_t;

typedef struct {
    bcnt_t c;
    bbo_t bos[MAX_BOS];
    bgraph_t graphs[MAX_GRAPHS];
    uint32_t next_bo_handle;
    uint32_t next_fence_id;
    uint32_t onchip_kb;
    uint64_t host_live_bytes;
} bctx_t;

static uint64_t b_now_us(void *bctx)
{
    struct timespec ts;
    (void)bctx;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

static void *b_host_alloc(void *user_ctx, size_t size, size_t align)
{
    bctx_t *bc = (bctx_t *)user_ctx;
    void *p = NULL;
    if (align < sizeof(void *)) align = sizeof(void *);
    if (size == 0u) size = 1u;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    memset(p, 0, size);
    if (bc != NULL) {
        bc->c.host_alloc_calls++;
        bc->host_live_bytes += size;
        bc->c.host_live_count++;
    }
    return p;
}

static void b_host_free(void *user_ctx, void *ptr)
{
    bctx_t *bc = (bctx_t *)user_ctx;
    if (ptr == NULL) return;
    if (bc != NULL) {
        bc->c.host_free_calls++;
        if (bc->c.host_live_count > 0u) bc->c.host_live_count--;
    }
    free(ptr);
}

static uint32_t b_num_cores(void *bctx) { (void)bctx; return 1u; }

static int b_core_caps(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    bctx_t *bc = (bctx_t *)bctx;
    if (core_id != 0u || out == NULL) return LITENPU_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    out->core_id = 0u;
    out->abi_version = (uint8_t)LITENPU_HW_ABI_VERSION;
    out->simd_k = 8u; out->lanes_n = 8u; out->dma_bytes = 16u;
    out->tile_m = 16u; out->tile_n = 16u; out->tile_k = 16u;
    out->num_engines = 1u;
    out->dtype_mask = 0xFFFFFFFFu;
    out->feature_mask = 0x0Fu;
    out->mem_is_device_local = 0u;
    out->phys_addr_bits = 48u;
    out->cmdq_fifo_depth = 32u;
    out->max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->onchip_kb = bc ? bc->onchip_kb : 0u;
    out->onchip_bytes = (uint64_t)(bc ? bc->onchip_kb : 0u) * 1024ULL;
    out->vram_bytes = MEM_BYTES;
    out->dma_phys_offset = 0ULL;
    return LITENPU_OK;
}

static int b_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                         litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    bctx_t *bc = (bctx_t *)bctx;
    uint32_t i;
    void *p = NULL;
    if (bc == NULL || dev_addr_out == NULL || host_ptr_out == NULL || size == 0u)
        return LITENPU_ERR_INVALID_ARG;
    bc->c.mem_alloc++;
    for (i = 0u; i < MAX_BOS; ++i) if (!bc->bos[i].used) break;
    if (i == MAX_BOS) return LITENPU_ERR_NO_MEM;
    (void)align;
    if (posix_memalign(&p, 64u, (size_t)size) != 0) return LITENPU_ERR_NO_MEM;
    memset(p, 0, (size_t)size);
    bc->bos[i].used = true;
    bc->bos[i].handle = ++bc->next_bo_handle;
    bc->bos[i].ptr = p;
    bc->bos[i].size = size;
    *dev_addr_out = ((uint64_t)bc->bos[i].handle << 36);
    *host_ptr_out = p;
    bc->c.bo_bytes_live += size;
    bc->c.bo_live_count++;
    return LITENPU_OK;
}

static void b_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    bctx_t *bc = (bctx_t *)bctx;
    uint32_t h = (uint32_t)(dev_addr >> 36);
    uint32_t i;
    (void)host_ptr;
    if (bc == NULL) return;
    bc->c.mem_free++;
    for (i = 0u; i < MAX_BOS; ++i) {
        if (bc->bos[i].used && bc->bos[i].handle == h) {
            free(bc->bos[i].ptr);
            if (bc->c.bo_bytes_live >= bc->bos[i].size) bc->c.bo_bytes_live -= bc->bos[i].size;
            else bc->c.bo_bytes_live = 0u;
            if (bc->c.bo_live_count > 0u) bc->c.bo_live_count--;
            memset(&bc->bos[i], 0, sizeof(bc->bos[i]));
            return;
        }
    }
    (void)size;
}

static int b_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr,
                        uint64_t size, uint32_t dir)
{
    bctx_t *bc = (bctx_t *)bctx;
    (void)dev_addr; (void)host_ptr; (void)dir;
    if (bc == NULL) return LITENPU_ERR_INVALID_ARG;
    if (size == 0u) return LITENPU_ERR_INVALID_ARG;
    bc->c.mem_sync++;
    bc->c.mem_sync_bytes += size;
    return LITENPU_OK;
}

static int b_query_device_info(void *bctx, void *info_out)
{
    bctx_t *bc = (bctx_t *)bctx;
    litenpu_device_info_t *info = (litenpu_device_info_t *)info_out;
    if (bc == NULL || info == NULL) return LITENPU_ERR_NULL_PTR;
    memset(info, 0, sizeof(*info));
    info->num_cores = 1u;
    info->abi_version = (uint8_t)LITENPU_HW_ABI_VERSION;
    info->tile_m = 16u; info->tile_n = 16u; info->tile_k = 16u;
    info->simd_k = 8u; info->lanes_n = 8u; info->dma_bytes = 16u;
    info->feature_mask = 0x0Fu; info->feature_mask_any = 0x0Fu;
    info->dtype_mask = 0xFFFFFFFFu;
    info->mem_is_device_local = 0u;
    info->phys_addr_bits = 48u;
    info->mem_total_bytes = MEM_BYTES;
    info->mem_free_bytes = (bc->c.bo_bytes_live <= MEM_BYTES) ? (MEM_BYTES - bc->c.bo_bytes_live) : 0ULL;
    info->onchip_total_bytes = (uint64_t)bc->onchip_kb * 1024ULL;
    snprintf(info->name, sizeof(info->name), "%s", "rf-f1-fake");
    return LITENPU_OK;
}

static bool b_graph_used(const bctx_t *bc, uint32_t h)
{
    uint32_t i;
    for (i = 0u; i < MAX_GRAPHS; ++i)
        if (bc->graphs[i].used && bc->graphs[i].handle == h) return true;
    return false;
}

static int b_graph_create(void *bctx, const void *cg_ptr, uint32_t *handle_out)
{
    bctx_t *bc = (bctx_t *)bctx;
    const litenpu_cmd_graph_t *cg = (const litenpu_cmd_graph_t *)cg_ptr;
    uint32_t i, h = 1u;
    if (bc == NULL || cg == NULL || handle_out == NULL) return LITENPU_ERR_NULL_PTR;
    *handle_out = 0u;
    if (cg->descs == NULL || cg->num_descs == 0u) return LITENPU_ERR_INVALID_ARG;
    for (i = 0u; i < MAX_GRAPHS; ++i) if (!bc->graphs[i].used) break;
    if (i == MAX_GRAPHS) return LITENPU_ERR_NO_MEM;
    while (h <= MAX_GRAPHS && b_graph_used(bc, h)) h++;
    if (h > MAX_GRAPHS) return LITENPU_ERR_NO_MEM;
    bc->c.graph_create++;
    bc->graphs[i].used = true;
    bc->graphs[i].handle = h;
    *handle_out = h;
    return LITENPU_OK;
}

static void b_graph_destroy(void *bctx, uint32_t handle)
{
    bctx_t *bc = (bctx_t *)bctx;
    uint32_t i;
    if (bc == NULL || handle == 0u) return;
    bc->c.graph_destroy++;
    for (i = 0u; i < MAX_GRAPHS; ++i) {
        if (bc->graphs[i].used && bc->graphs[i].handle == handle) {
            memset(&bc->graphs[i], 0, sizeof(bc->graphs[i]));
            return;
        }
    }
}

static int b_submit_graph_ext(void *bctx, uint32_t graph_handle, const void *bindings_ptr,
                              const void *opts_ptr, void *fence_out_ptr)
{
    bctx_t *bc = (bctx_t *)bctx;
    litenpu_fence_t *fence = (litenpu_fence_t *)fence_out_ptr;
    (void)bindings_ptr; (void)opts_ptr;
    if (bc == NULL || fence == NULL || graph_handle == 0u ||
        !b_graph_used(bc, graph_handle)) return LITENPU_ERR_NOT_FOUND;
    bc->c.submit_graph++;
    memset(fence, 0, sizeof(*fence));
    fence->target_seq = ++bc->next_fence_id;
    fence->job_id = bc->next_fence_id;
    return LITENPU_OK;
}

static int b_submit_batch_ext(void *bctx, const uint32_t *graph_handles,
                              const void *const *bindings_arr, uint32_t num_items,
                              uint32_t flags, void *group_fence_out_ptr)
{
    bctx_t *bc = (bctx_t *)bctx;
    litenpu_fence_t *fence = (litenpu_fence_t *)group_fence_out_ptr;
    uint32_t i;
    (void)bindings_arr; (void)flags;
    if (bc == NULL || graph_handles == NULL || fence == NULL || num_items == 0u)
        return LITENPU_ERR_INVALID_ARG;
    for (i = 0u; i < num_items; ++i)
        if (graph_handles[i] == 0u || !b_graph_used(bc, graph_handles[i]))
            return LITENPU_ERR_NOT_FOUND;
    bc->c.submit_batch++;
    bc->c.batch_items += num_items;
    memset(fence, 0, sizeof(*fence));
    fence->target_seq = ++bc->next_fence_id;
    fence->job_id = bc->next_fence_id;
    return LITENPU_OK;
}

static int b_poll_fence_ext(void *bctx, const void *fence_ptr)
{
    bctx_t *bc = (bctx_t *)bctx;
    (void)fence_ptr;
    if (bc == NULL) return LITENPU_ERR_INVALID_ARG;
    bc->c.poll_fence++;
    return LITENPU_POLL_DONE;
}

static int b_wait_fence_ext(void *bctx, const void *fence_ptr, uint32_t timeout_ms,
                            uint64_t *hw_cycles_out, uint64_t *stall_cycles_out)
{
    bctx_t *bc = (bctx_t *)bctx;
    (void)fence_ptr; (void)timeout_ms;
    if (bc == NULL) return LITENPU_ERR_INVALID_ARG;
    bc->c.wait_fence++;
    if (hw_cycles_out != NULL) *hw_cycles_out = 100ULL;
    if (stall_cycles_out != NULL) *stall_cycles_out = 10ULL;
    return LITENPU_OK;
}

static void b_close(void *bctx)
{
    bctx_t *bc = (bctx_t *)bctx;
    uint32_t i;
    if (bc == NULL) return;
    for (i = 0u; i < MAX_BOS; ++i) {
        if (bc->bos[i].used) { free(bc->bos[i].ptr); memset(&bc->bos[i], 0, sizeof(bc->bos[i])); }
    }
    bc->c.bo_bytes_live = 0u;
    bc->c.bo_live_count = 0u;
}

static const litenpu_backend_ops_t g_fake_ops = {
    "rf-f1-fake", NULL, b_close, b_num_cores, b_core_caps,
    NULL, NULL, b_mem_alloc64, b_mem_free64, b_mem_sync64, NULL, b_now_us
};

static const litenpu_kernel_backend_ops_t g_fake_kops = {
    b_query_device_info, NULL, b_graph_create, b_graph_destroy,
    b_submit_graph_ext, b_submit_batch_ext, b_poll_fence_ext, b_wait_fence_ext
};

const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops)
{
    return (ops == &g_fake_ops) ? &g_fake_kops : NULL;
}

static const litenpu_backend_ops_t *b_ops_get(void) { return &g_fake_ops; }
static const litenpu_backend_registration_t g_reg
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "rf_f1_fake", b_ops_get, litenpu_npu_dev_match_kernel_ops
    };

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void reset_counts(bctx_t *bc)
{
    uint64_t bo_bytes = bc->c.bo_bytes_live;
    uint64_t bo_live = bc->c.bo_live_count;
    uint64_t host_live = bc->c.host_live_count;
    memset(&bc->c, 0, sizeof(bc->c));
    bc->c.bo_bytes_live = bo_bytes;
    bc->c.bo_live_count = bo_live;
    bc->c.host_live_count = host_live;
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

static void make_view(litenpu_tensor_view_t *v, void *data,
                      const litenpu_io_info_t *info)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = info->dtype;
    v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim = info->ndim;
    for (d = 0u; d < info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        v->shape[d] = (int64_t)info->shape[d];
    }
}

int main(int argc, char **argv)
{
    bctx_t bc;
    litenpu_device_t *dev = NULL;
    litenpu_device_cfg_t dcfg;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t in_views[MAX_BATCH], out_views[MAX_BATCH];
    litenpu_bo_t *in_bos[MAX_BATCH], *out_bos[MAX_BATCH];
    void *in_bufs[MAX_BATCH], *out_bufs[MAX_BATCH];
    const char *exec_mode, *io_mode;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint32_t iters, bi, it, batch = 1u, total_infs;
    uint32_t async_depth_used = 0u;
    bool async_fallback = false;
    int rc;

    if (argc != 5) {
        fprintf(stderr, "usage: %s sync|batch|async raw_host|raw_bo pkg iters\n", argv[0]);
        return 2;
    }
    exec_mode = argv[1];
    io_mode = argv[2];
    iters = (uint32_t)strtoul(argv[4], NULL, 0);
    if (iters == 0u) return 2;
    if (strcmp(exec_mode, "sync") != 0) batch = 4u;
    memset(&bc, 0, sizeof(bc));
    bc.onchip_kb = 64u;
    memset(in_bos, 0, sizeof(in_bos));
    memset(out_bos, 0, sizeof(out_bos));
    memset(in_bufs, 0, sizeof(in_bufs));
    memset(out_bufs, 0, sizeof(out_bufs));

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = b_host_alloc;
    dcfg.platform_hooks.host_free = b_host_free;
    dcfg.platform_hooks.user_ctx = &bc;
    dcfg.default_timeout_ms = 1000u;
    rc = litenpu_open_with_backend(&g_fake_ops, &bc, true, &dcfg, &dev);
    if (rc != LITENPU_OK) { fprintf(stderr, "open rc=%d\n", rc); return 4; }

    pkg = read_file(argv[3], &pkg_len);
    if (pkg == NULL || pkg_len == 0u) { fprintf(stderr, "read pkg failed\n"); return 3; }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    if (rc != LITENPU_OK) { fprintf(stderr, "load rc=%d\n", rc); return 5; }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) return 7;
    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(model, &scfg, &sess);
    if (rc != LITENPU_OK) { fprintf(stderr, "sess rc=%d\n", rc); return 9; }

    for (bi = 0u; bi < batch; ++bi) {
        if (strcmp(io_mode, "raw_bo") == 0) {
            if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_info.byte_size, &in_bos[bi]) != LITENPU_OK ||
                litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_info.byte_size, &out_bos[bi]) != LITENPU_OK)
                return 10;
            in_bufs[bi] = litenpu_bo_host_ptr(in_bos[bi]);
            out_bufs[bi] = litenpu_bo_host_ptr(out_bos[bi]);
        } else {
            in_bufs[bi] = calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
            out_bufs[bi] = calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
            if (in_bufs[bi] == NULL || out_bufs[bi] == NULL) return 10;
        }
        memset(in_bufs[bi], 0x11, in_info.byte_size);
        memset(out_bufs[bi], 0, out_info.byte_size);
        make_view(&in_views[bi], in_bufs[bi], &in_info);
        make_view(&out_views[bi], out_bufs[bi], &out_info);
        if (in_bos[bi] != NULL) {
            in_views[bi].bo = in_bos[bi];
            in_views[bi].phys_addr = in_bos[bi]->dev_addr;
        }
        if (out_bos[bi] != NULL) {
            out_views[bi].bo = out_bos[bi];
            out_views[bi].phys_addr = out_bos[bi]->dev_addr;
        }
    }

    {
        litenpu_run_stats_t stats;
        litenpu_batch_item_t items[MAX_BATCH];
        for (bi = 0u; bi < batch; ++bi) {
            items[bi].inputs = &in_views[bi];
            items[bi].num_in = 1u;
            items[bi].outputs = &out_views[bi];
            items[bi].num_out = 1u;
        }
        /* Warmup: same execution path; async warms all 4 slices/slots. */
        for (it = 0u; it < 3u; ++it) {
            if (strcmp(exec_mode, "sync") == 0) {
                memset(&stats, 0, sizeof(stats));
                rc = litenpu_session_run(sess, &in_views[0], 1u, &out_views[0], 1u, &stats);
                if (rc != LITENPU_OK) { fprintf(stderr, "warm sync rc=%d\n", rc); return 12; }
            } else if (strcmp(exec_mode, "batch") == 0) {
                memset(&stats, 0, sizeof(stats));
                rc = litenpu_session_run_batch(sess, items, batch, 0u, &stats);
                if (rc != LITENPU_OK) { fprintf(stderr, "warm batch rc=%d err=%s\n", rc, litenpu_session_last_error(sess)); return 13; }
            } else {
                litenpu_async_handle_t hs[MAX_BATCH];
                uint32_t i;
                memset(&stats, 0, sizeof(stats));
                for (i = 0u; i < batch; ++i) {
                    rc = litenpu_session_run_async(sess, &in_views[i], 1u, &out_views[i], 1u, &hs[i]);
                    if (rc != LITENPU_OK) { fprintf(stderr, "warm async sub rc=%d err=%s\n", rc, litenpu_session_last_error(sess)); return 14; }
                }
                for (i = 0u; i < batch; ++i) {
                    memset(&stats, 0, sizeof(stats));
                    rc = litenpu_session_wait(sess, hs[i], 1000u, &stats);
                    if (rc != LITENPU_OK) { fprintf(stderr, "warm async wait rc=%d\n", rc); return 15; }
                }
            }
        }
        reset_counts(&bc);

        if (strcmp(exec_mode, "sync") == 0) {
            total_infs = iters;
            for (it = 0u; it < iters; ++it) {
                memset(&stats, 0, sizeof(stats));
                rc = litenpu_session_run(sess, &in_views[0], 1u, &out_views[0], 1u, &stats);
                if (rc != LITENPU_OK) { fprintf(stderr, "sync rc=%d\n", rc); return 16; }
            }
        } else if (strcmp(exec_mode, "batch") == 0) {
            total_infs = iters * batch;
            for (it = 0u; it < iters; ++it) {
                memset(&stats, 0, sizeof(stats));
                rc = litenpu_session_run_batch(sess, items, batch, 0u, &stats);
                if (rc != LITENPU_OK) { fprintf(stderr, "batch rc=%d err=%s\n", rc, litenpu_session_last_error(sess)); return 17; }
            }
        } else {
            uint32_t max_depth = batch;
            total_infs = iters * batch;
            for (it = 0u; it < iters; ++it) {
                litenpu_async_handle_t handles[MAX_BATCH];
                uint32_t head = 0u, tail = 0u, inflight = 0u;
                for (bi = 0u; bi < batch; ++bi) {
                    int retries = 0;
                    for (;;) {
                        if (inflight >= max_depth) {
                            memset(&stats, 0, sizeof(stats));
                            rc = litenpu_session_wait(sess, handles[head % MAX_BATCH], 1000u, &stats);
                            if (rc != LITENPU_OK) { fprintf(stderr, "async wait rc=%d\n", rc); return 18; }
                            head++; inflight--;
                        }
                        memset(&stats, 0, sizeof(stats));
                        rc = litenpu_session_run_async(sess, &in_views[bi], 1u, &out_views[bi], 1u, &handles[tail % MAX_BATCH]);
                        if (rc == LITENPU_OK) { tail++; inflight++; break; }
                        if (rc == LITENPU_ERR_BUSY && inflight > 0u) {
                            if (!async_fallback) { async_fallback = true; async_depth_used = inflight; }
                            if (max_depth > inflight) max_depth = inflight;
                            memset(&stats, 0, sizeof(stats));
                            rc = litenpu_session_wait(sess, handles[head % MAX_BATCH], 1000u, &stats);
                            if (rc != LITENPU_OK) { fprintf(stderr, "async busy wait rc=%d\n", rc); return 18; }
                            head++; inflight--;
                            if (++retries > (int)batch + 8) { fprintf(stderr, "async stuck\n"); return 19; }
                            continue;
                        }
                        fprintf(stderr, "async sub rc=%d err=%s\n", rc, litenpu_session_last_error(sess));
                        return 20;
                    }
                }
                while (inflight > 0u) {
                    memset(&stats, 0, sizeof(stats));
                    rc = litenpu_session_wait(sess, handles[head % MAX_BATCH], 1000u, &stats);
                    if (rc != LITENPU_OK) { fprintf(stderr, "async drain rc=%d\n", rc); return 18; }
                    head++; inflight--;
                }
            }
            if (async_depth_used == 0u) async_depth_used = max_depth;
        }
    }

    printf("{\"exec\":\"%s\",\"io\":\"%s\",\"iters\":%u,\"batch\":%u,\"total_infs\":%u,"
           "\"mem_sync\":%llu,\"mem_sync_bytes\":%llu,\"submit_graph\":%llu,"
           "\"submit_batch\":%llu,\"batch_items\":%llu,\"wait_fence\":%llu,"
           "\"graph_create\":%llu,\"graph_destroy\":%llu,\"host_alloc_calls\":%llu,"
           "\"host_free_calls\":%llu,\"mem_alloc\":%llu,\"mem_free\":%llu,"
           "\"async_fallback\":%s,\"async_depth\":%u",
           exec_mode, io_mode, iters, batch, total_infs,
           (unsigned long long)bc.c.mem_sync, (unsigned long long)bc.c.mem_sync_bytes,
           (unsigned long long)bc.c.submit_graph, (unsigned long long)bc.c.submit_batch,
           (unsigned long long)bc.c.batch_items, (unsigned long long)bc.c.wait_fence,
           (unsigned long long)bc.c.graph_create, (unsigned long long)bc.c.graph_destroy,
           (unsigned long long)bc.c.host_alloc_calls, (unsigned long long)bc.c.host_free_calls,
           (unsigned long long)bc.c.mem_alloc, (unsigned long long)bc.c.mem_free,
           async_fallback ? "true" : "false", async_depth_used);
#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
    printf(",\"ws_steps\":%u,\"hits\":%u,\"misses\":%u,\"first_valid\":%u,"
           "\"resolve\":%u,\"to_range\":%u,\"from_range\":%u,\"add_slot\":%u,"
           "\"ws_begin\":%u,\"stale_scans\":%u,\"slot_bo_ex\":%u",
           litenpu_test_exec_sync_workspace_steps_calls,
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           litenpu_test_runtime_workspace_sync_begin_calls,
           litenpu_test_runtime_stale_full_scans,
           litenpu_test_runtime_slot_bo_ex_calls);
#endif
    printf("}\n");

    for (bi = 0u; bi < batch; ++bi) {
        if (in_bos[bi] != NULL) (void)litenpu_bo_free(dev, in_bos[bi]);
        if (out_bos[bi] != NULL) (void)litenpu_bo_free(dev, out_bos[bi]);
        if (strcmp(io_mode, "raw_host") == 0) {
            free(in_bufs[bi]);
            free(out_bufs[bi]);
        }
    }
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    return 0;
}
"""


if __name__ == "__main__":
    unittest.main()
