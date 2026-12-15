#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""MF-01 regression: production ``enable_hw_baking=true`` repeated-run/batch 0-ULP.

Verifies hybrid models (baked pure-HW segment + hybrid/stream layer) and zero-hybrid
pure-HW models on both the static bare-metal profile (no host allocator) and the
heap/Linux path (host allocator + mock backend). Baked descriptors and streaming
scratch must remain disjoint so repeated runs and batch frames never execute
corrupted CommandGraph descriptors.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from litenpu.common import DType, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder, quantize_for_graph
from test.harness.distributions import generate_distribution_sample
from test.profiling.baremetal_analysis import baremetal_static_audit
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe
from test.profiling.structural import profile_structure


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip() if os.environ.get(env_var) else ""
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


def _sanitizer_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


_RUNNER_BAKING_HARNESS_C = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (path == NULL) {
        return NULL;
    }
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

static void count_diff(const uint8_t *got, const uint8_t *ref, size_t n,
                       uint32_t *mismatches, uint32_t *max_diff)
{
    size_t i;
    uint32_t mm = 0u;
    uint32_t md = 0u;
    for (i = 0u; i < n; ++i) {
        uint32_t d = (got[i] > ref[i]) ? (uint32_t)(got[i] - ref[i]) : (uint32_t)(ref[i] - got[i]);
        if (d != 0u) {
            ++mm;
            if (d > md) md = d;
        }
    }
    *mismatches = mm;
    *max_diff = md;
}

int main(int argc, char **argv)
{
    const char *pkg_path;
    const char *in_path;
    const char *gold_path;
    const char *mode;
    uint32_t expect_pure;
    static litenpu_hw_tile_desc_t caller_descs[64] __attribute__((aligned(64)));
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u;
    uint8_t *pkg = NULL, *in_raw = NULL, *gold = NULL;
    litenpu_mock_cfg_t mock_cfg;
    litenpu_device_cfg_t dev_cfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_device_t *dev = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_bo_t *in_bo = NULL, *out_bo = NULL;
    litenpu_bo_t *batch_in_bo = NULL, *batch_out_bo = NULL;
    litenpu_run_stats_t stats;
    uint32_t in_bytes, out_bytes, in_stride, out_stride;
    uint32_t run1_mm = 0u, run2_mm = 0u, run_md = 0u;
    uint32_t batch_mm = 0u, batch_md = 0u;
    uint32_t batch_size = 3u;
    uint32_t batch_flags = 0u;
    int rc;
    int status = 1;

    if (argc != 5 && argc != 6) {
        fprintf(stderr, "Usage: %s <pkg> <in_raw> <gold_raw> <expect_pure 0|1> [default|static_desc|no_bake]\n", argv[0]);
        return 2;
    }
    pkg_path   = argv[1];
    in_path    = argv[2];
    gold_path  = argv[3];
    expect_pure = (uint32_t)strtoul(argv[4], NULL, 10);
    mode        = (argc == 6) ? argv[5] : "default";
    if (strcmp(mode, "default") != 0 && strcmp(mode, "static_desc") != 0 &&
        strcmp(mode, "no_bake") != 0) {
        fprintf(stderr, "FAIL unknown mode %s\n", mode);
        return 2;
    }

    pkg  = read_file_bytes(pkg_path, &pkg_len);
    in_raw = read_file_bytes(in_path, &in_len);
    gold = read_file_bytes(gold_path, &gold_len);
    if (pkg == NULL || in_raw == NULL || gold == NULL) {
        fprintf(stderr, "FAIL read files\n");
        goto cleanup;
    }
    memset(caller_descs, 0, sizeof(caller_descs));

    litenpu_mock_cfg_init_default(&mock_cfg);
    mock_cfg.num_cores        = 1u;
    mock_cfg.feature_mask     = 0xFu;
    mock_cfg.has_feature_mask = true;
    mock_cfg.tile_m           = 16u;
    mock_cfg.tile_n           = 16u;
    mock_cfg.tile_k           = 16u;
    mock_cfg.simd_k           = 8u;
    mock_cfg.lanes_n          = 8u;
    mock_cfg.dma_bytes        = 16u;
    mock_cfg.use_zero_onchip  = true;
    mock_cfg.mem_is_device_local = 0u;
    mock_cfg.has_mem_local    = true;

    litenpu_device_cfg_init_default(&dev_cfg);
    dev_cfg.enable_irqs = false;
    dev_cfg.backend_cfg = &mock_cfg;

    rc = litenpu_open_uri("mock://", &dev_cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL open_uri rc=%d\n", rc);
        goto cleanup;
    }

    litenpu_runner_cfg_init_default(&rcfg);
    if (!rcfg.enable_hw_baking) {
        fprintf(stderr, "FAIL production default enable_hw_baking is false\n");
        goto cleanup;
    }
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.preferred_core  = LITENPU_CORE_ANY;
    if (strcmp(mode, "no_bake") == 0) {
        rcfg.enable_hw_baking = false;
    } else if (strcmp(mode, "static_desc") == 0) {
        rcfg.static_desc_buf = caller_descs;
        rcfg.static_desc_cap = 64u;
    }
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL runner_create rc=%d\n", rc);
        goto cleanup;
    }
    if (strcmp(mode, "static_desc") == 0) {
        uint32_t i;
        bool any_desc = false;
        for (i = 0u; i < (uint32_t)(sizeof(caller_descs) / sizeof(caller_descs[0])); ++i) {
            const uint8_t *db = (const uint8_t *)&caller_descs[i];
            uint32_t b;
            for (b = 0u; b < (uint32_t)sizeof(caller_descs[i]); ++b) {
                if (db[b] != 0u) {
                    any_desc = true;
                    break;
                }
            }
            if (any_desc) break;
        }
        if (!any_desc) {
            fprintf(stderr, "FAIL static_desc mode did not populate caller descriptor buffer\n");
            goto cleanup;
        }
    }
    if ((uint32_t)(litenpu_runner_is_pure_hw_single_seg(runner) ? 1u : 0u) != expect_pure) {
        fprintf(stderr, "FAIL pure_hw_single_seg=%d expected=%u\n",
                (int)litenpu_runner_is_pure_hw_single_seg(runner), expect_pure);
        goto cleanup;
    }
    if (litenpu_runner_num_inputs(runner) != 1u || litenpu_runner_num_outputs(runner) != 1u) {
        fprintf(stderr, "FAIL expected single-IO package\n");
        goto cleanup;
    }
    if (litenpu_runner_get_input_info(runner, 0u, &in_info) != LITENPU_OK ||
        litenpu_runner_get_output_info(runner, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL IO info\n");
        goto cleanup;
    }
    in_bytes  = in_info.byte_size;
    out_bytes = out_info.byte_size;
    if (in_len < (size_t)in_bytes || gold_len < (size_t)out_bytes) {
        fprintf(stderr, "FAIL input/gold size mismatch\n");
        goto cleanup;
    }

    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)((in_bytes + 63u) & ~63u), &in_bo);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)((out_bytes + 63u) & ~63u), &out_bo);
    }
    if (rc != LITENPU_OK || in_bo == NULL || out_bo == NULL ||
        litenpu_bo_host_ptr(in_bo) == NULL || litenpu_bo_host_ptr(out_bo) == NULL) {
        fprintf(stderr, "FAIL BO alloc rc=%d\n", rc);
        goto cleanup;
    }

    /* Run 1: first execution of baked graph followed by hybrid/stream layer. */
    litenpu_drv_memcpy(litenpu_bo_host_ptr(in_bo), in_raw, (size_t)in_bytes);
    litenpu_drv_memzero(litenpu_bo_host_ptr(out_bo), (size_t)out_bytes);
    rc = litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_TO_DEV);
    if (rc == LITENPU_OK) {
        rc = litenpu_runner_run(runner, litenpu_bo_host_ptr(in_bo), (size_t)in_bytes,
                                litenpu_bo_host_ptr(out_bo), (size_t)out_bytes, &stats);
    }
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run #1 rc=%d\n", rc);
        goto cleanup;
    }
    count_diff((const uint8_t *)litenpu_bo_host_ptr(out_bo), gold, (size_t)out_bytes,
               &run1_mm, &run_md);

    /* Run 2: must re-execute intact baked descriptors after hybrid/stream emission. */
    litenpu_drv_memzero(litenpu_bo_host_ptr(out_bo), (size_t)out_bytes);
    rc = litenpu_runner_run(runner, litenpu_bo_host_ptr(in_bo), (size_t)in_bytes,
                            litenpu_bo_host_ptr(out_bo), (size_t)out_bytes, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run #2 rc=%d\n", rc);
        goto cleanup;
    }
    count_diff((const uint8_t *)litenpu_bo_host_ptr(out_bo), gold, (size_t)out_bytes,
               &run2_mm, &run_md);

    /* Batch BO path: multiple repeated frames must all match 0-ULP. */
    in_stride  = (in_bytes + 63u) & ~63u;
    out_stride = (out_bytes + 63u) & ~63u;
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_size * in_stride, &batch_in_bo);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_size * out_stride, &batch_out_bo);
    }
    if (rc != LITENPU_OK || batch_in_bo == NULL || batch_out_bo == NULL ||
        litenpu_bo_host_ptr(batch_in_bo) == NULL || litenpu_bo_host_ptr(batch_out_bo) == NULL) {
        fprintf(stderr, "FAIL batch BO alloc rc=%d\n", rc);
        goto cleanup;
    }
    {
        uint32_t f;
        for (f = 0u; f < batch_size; ++f) {
            litenpu_drv_memcpy((uint8_t *)litenpu_bo_host_ptr(batch_in_bo) + (size_t)f * in_stride,
                               in_raw, (size_t)in_bytes);
        }
    }
    litenpu_drv_memzero(litenpu_bo_host_ptr(batch_out_bo), (size_t)batch_size * out_stride);
    batch_flags = (expect_pure != 0u) ? (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : 0u;
    rc = litenpu_runner_run_batch_bo(runner, batch_in_bo, in_stride, batch_out_bo, out_stride,
                                     batch_size, batch_flags, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run_batch_bo rc=%d\n", rc);
        goto cleanup;
    }
    {
        uint32_t f;
        for (f = 0u; f < batch_size; ++f) {
            uint32_t mm = 0u, md = 0u;
            count_diff((const uint8_t *)litenpu_bo_host_ptr(batch_out_bo) + (size_t)f * out_stride,
                       gold, (size_t)out_bytes, &mm, &md);
            batch_mm += mm;
            if (md > batch_md) batch_md = md;
        }
    }

    if (run1_mm != 0u || run2_mm != 0u || batch_mm != 0u) {
        fprintf(stderr, "FAIL mismatch run1=%u run2=%u batch=%u max_diff=%u\n",
                run1_mm, run2_mm, batch_mm,
                (run_md > batch_md) ? run_md : batch_md);
        goto cleanup;
    }
    printf("PASS mode=%s pure=%u run1_mm=%u run2_mm=%u batch_size=%u batch_mm=%u\n",
           mode, expect_pure, run1_mm, run2_mm, batch_size, batch_mm);
    status = 0;

cleanup:
    if (dev != NULL) {
        if (batch_in_bo != NULL)  litenpu_bo_free(dev, batch_in_bo);
        if (batch_out_bo != NULL) litenpu_bo_free(dev, batch_out_bo);
        if (in_bo != NULL)        litenpu_bo_free(dev, in_bo);
        if (out_bo != NULL)       litenpu_bo_free(dev, out_bo);
    }
    if (runner != NULL) litenpu_runner_destroy(runner);
    if (dev != NULL)    litenpu_close(dev);
    free(pkg);
    free(in_raw);
    free(gold);
    return status;
}
"""


def _compile_host_runner_binary(
    work_dir: Path,
    bin_name: str,
    *,
    static_profile: bool,
) -> Path:
    cc = _find_compiler("CC", "gcc")
    if cc is None:
        raise RuntimeError("Host C compiler not found on PATH (CC / gcc)")

    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    obj_dir = work_dir / f"objs_{bin_name}"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / bin_name
    src_path = work_dir / f"{bin_name}.c"
    src_path.write_text(_RUNNER_BAKING_HARNESS_C, encoding="utf-8")

    sources = [src_path] + sorted(com_dir.glob("*.c")) + [
        bak_dir / "backend_mock.c",
        bak_dir / "mock_tile_exec.c",
    ]
    if not static_profile:
        sources.append(bak_dir / "linux_platform.c")

    extra_flags = ["-DLITENPU_PROFILE_BAREMETAL=1"] if static_profile else []
    common_cflags = [
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-pthread",
        *extra_flags,
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        std = "-std=gnu99" if src.parent == bak_dir else "-std=c99"
        cmd = [cc, std, *common_cflags, "-c", str(src), "-o", str(obj)]
        return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(sources))) as pool:
        for src, (obj, proc) in zip(sources, pool.map(_compile_one, sources)):
            if proc.returncode != 0:
                raise RuntimeError(f"Compile failed for {src.name}:\n{proc.stderr}")
            objs.append(obj)

    link_cmd = [
        cc,
        "-fsanitize=address,undefined",
        "-pthread",
        *[str(o) for o in objs],
        "-lm",
        "-o",
        str(bin_path),
    ]
    link_proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if link_proc.returncode != 0:
        raise RuntimeError(f"Link failed for {bin_name}:\n{link_proc.stderr}")
    return bin_path


def _make_hybrid_model():
    rng = np.random.default_rng(2026)
    b = OnnxQDQGraphBuilder("mf01_hybrid", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 10, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 10))


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("mf01_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _compile_and_golden(model, hw_config: HardwareConfig):
    compiled = compile_onnx_to_package(model, hw_config=hw_config)
    gir = compiled.graph_ir
    sample = generate_distribution_sample(
        "uniform",
        tuple(int(v) for v in gir.input_nchw_shape),
        float(gir.input_scale),
        int(gir.input_zp),
        gir.input_dtype,
        seed=2026,
    )
    q_in = np.ascontiguousarray(quantize_for_graph(gir, sample.x_fp32, sample.q_override))
    expected = np.ascontiguousarray(
        GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_config).run(q_in)
    ).reshape(-1)
    return compiled, q_in, expected


class TestV4Mf01RunnerBaking(unittest.TestCase):
    """Repeated-run/batch 0-ULP with production baking on static and heap paths."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("mf01_runner_baking")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls._static_bin = _compile_host_runner_binary(
            cls._work_root, "runner_baking_static", static_profile=True
        )
        cls._heap_bin = _compile_host_runner_binary(
            cls._work_root, "runner_baking_heap", static_profile=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def _run_case(
        self,
        bin_path: Path,
        tag: str,
        compiled,
        q_in,
        expected,
        expect_pure: int,
        mode: str = "default",
    ) -> None:
        case_dir = self._work_root / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        pkg_p = case_dir / "model.pkg.bin"
        in_p = case_dir / "in.bin"
        gold_p = case_dir / "gold.bin"
        pkg_p.write_bytes(compiled.pkg_bytes)
        in_p.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).tobytes())
        gold_p.write_bytes(np.ascontiguousarray(expected).view(np.uint8).tobytes())
        proc = subprocess.run(
            [str(bin_path), str(pkg_p), str(in_p), str(gold_p), str(expect_pure), mode],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"{tag} runner baking harness failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(
            f"PASS mode={mode} pure={expect_pure} run1_mm=0 run2_mm=0 batch_size=3 batch_mm=0",
            proc.stdout,
            f"{tag} unexpected harness output:\n{proc.stdout}\n{proc.stderr}",
        )

    def test_01_hybrid_repeated_run_and_batch_0ulp_static_and_heap(self) -> None:
        hw_config = HardwareConfig(features="FULL")
        compiled, q_in, expected = _compile_and_golden(_make_hybrid_model(), hw_config)
        comp = profile_structure(compiled, hw_config)["compile"]
        self.assertGreaterEqual(int(comp.get("hybrid_layers") or 0), 1)
        self.assertFalse(bool(comp.get("pure_hw_single_seg")))
        self._run_case(self._static_bin, "hybrid_static", compiled, q_in, expected, 0)
        self._run_case(self._heap_bin, "hybrid_heap", compiled, q_in, expected, 0)
        self._run_case(self._static_bin, "hybrid_static_caller_desc", compiled, q_in, expected, 0, "static_desc")
        self._run_case(self._heap_bin, "hybrid_heap_caller_desc", compiled, q_in, expected, 0, "static_desc")
        self._run_case(self._static_bin, "hybrid_static_no_bake", compiled, q_in, expected, 0, "no_bake")
        self._run_case(self._heap_bin, "hybrid_heap_no_bake", compiled, q_in, expected, 0, "no_bake")

    def test_02_zero_hybrid_pure_baked_repeated_run_and_batch_0ulp(self) -> None:
        hw_config = HardwareConfig(features="FULL")
        compiled, q_in, expected = _compile_and_golden(_make_pure_model(), hw_config)
        comp = profile_structure(compiled, hw_config)["compile"]
        self.assertEqual(int(comp.get("hybrid_layers") or 0), 0)
        self.assertEqual(int(comp.get("cpu_fallback_layers") or 0), 0)
        self.assertTrue(bool(comp.get("pure_hw_single_seg")))
        self._run_case(self._static_bin, "pure_static", compiled, q_in, expected, 1)
        self._run_case(self._heap_bin, "pure_heap", compiled, q_in, expected, 1)
        self._run_case(self._static_bin, "pure_static_caller_desc", compiled, q_in, expected, 1, "static_desc")
        self._run_case(self._heap_bin, "pure_heap_caller_desc", compiled, q_in, expected, 1, "static_desc")
        self._run_case(self._static_bin, "pure_static_no_bake", compiled, q_in, expected, 0, "no_bake")
        self._run_case(self._heap_bin, "pure_heap_no_bake", compiled, q_in, expected, 0, "no_bake")

    def test_03_profiling_probe_exercises_production_baked_path(self) -> None:
        hw_config = HardwareConfig(features="FULL")

        hybrid_compiled, hybrid_in, hybrid_gold = _compile_and_golden(_make_hybrid_model(), hw_config)
        h_probe = run_baremetal_runner_probe(
            hybrid_compiled,
            hw_config,
            hybrid_in,
            hybrid_gold,
            cache_dir=self._work_root / "probe_hybrid",
        )
        self.assertTrue(h_probe.get("available"), h_probe)
        self.assertIs(h_probe.get("enable_hw_baking"), True)
        self.assertFalse(bool((h_probe.get("model") or {}).get("pure_hw_single_seg")))
        self.assertTrue(((h_probe.get("runner_run") or {}).get("gold_check") or {}).get("match"))
        self.assertTrue(((h_probe.get("batch") or {}).get("gold_check") or {}).get("match"))

        pure_compiled, pure_in, pure_gold = _compile_and_golden(_make_pure_model(), hw_config)
        p_probe = run_baremetal_runner_probe(
            pure_compiled,
            hw_config,
            pure_in,
            pure_gold,
            cache_dir=self._work_root / "probe_pure",
        )
        self.assertTrue(p_probe.get("available"), p_probe)
        self.assertIs(p_probe.get("enable_hw_baking"), True)
        self.assertTrue(bool((p_probe.get("model") or {}).get("pure_hw_single_seg")))
        self.assertTrue(((p_probe.get("runner_run") or {}).get("gold_check") or {}).get("match"))
        self.assertTrue(((p_probe.get("batch") or {}).get("gold_check") or {}).get("match"))

        shared = baremetal_static_audit(force=True)["shared_driver_common_static"]
        self.assertEqual(
            shared.get("descriptor_buf_baked_paths"),
            {
                "static_baremetal": True,
                "heap_linux_host": True,
                "caller_static_desc": True,
            },
        )
        self.assertFalse(bool(shared.get("descriptor_buffer_aliasing_risk")))
        self.assertFalse(bool(shared.get("static_profile_descriptor_buffer_aliasing_risk")))
        self.assertFalse(bool(shared.get("heap_path_descriptor_buffer_aliasing_risk")))
        self.assertEqual(
            shared.get("descriptor_buffer_aliasing_paths"),
            {
                "static_baremetal": False,
                "heap_linux_host": False,
                "caller_static_desc": False,
            },
        )
        self.assertTrue(bool(shared.get("descriptor_buf_stream_uses_runner_stream_buf")))
        self.assertFalse(bool(shared.get("descriptor_buf_stream_uses_runner_desc_buf")))


if __name__ == "__main__":
    unittest.main()
