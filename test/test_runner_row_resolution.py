#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Runner frozen-descriptor row-layout resolution regression gate (B-05).

Covers:
  * static source guard: no heuristic candidate priority/need/stride ranking or
    hand row-geometry derivation in `litenpu_runner_rows.c` / runner runtime;
  * exact descriptor/IO metadata resolution across dense, padded-row compact,
    single-row padded, non-aligned UINT8/INT8, INT32, prepack input, multi-input
    and aliased multi-output models (Models A/B/C/D, AUTO_CPU + FORCE_CPU);
  * deterministic `BAD_PLAN` rejection of conflicting aliased descriptors that
    match the same frozen IO metadata but disagree on frozen layout/stride.

No test is skipped; artifacts live under `build/refactor/P5/FIX_B05_ROWS/`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
)
from litenpu.compiler import plan_schema as ps
from test.test_multi_output_e2e import (
    _build_fp_inputs_for_compiled,
    _build_model_a_1in_2out,
    _build_model_b_1in_3out_shared_argmax,
    _build_model_c_2in_2out_aliased_long_names,
    _build_model_d_1in_9out_wide,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DRIVER_DIR = _REPO_ROOT / "driver"
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_B05_ROWS", "test_probe"))
_PROBE_SRC = _WORK_DIR / "runner_rows_probe.c"
_PROBE_BIN = _WORK_DIR / "runner_rows_probe"

_HW_CFG = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
_GEOM_FIELDS = (16, 16, 16, 8, 8, 128, 65536)
_FEATURE_MASK = int(_HW_CFG.feature_mask)
_PROBE_MODES = ("auto", "force_cpu")


def _find_cc() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        for candidate in ("gcc", "cc", "clang"):
            resolved = shutil.which(candidate)
            if resolved is not None:
                return [resolved]
        raise AssertionError(
            "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH"
        )
    if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


_RUNNER_ROWS_PROBE_C = r"""/*
 * Generated host probe for runner frozen-descriptor row resolution tests.
 * Opens mock://, creates a production runner, executes multi-input/multi-output
 * runs and reports deterministic run rc + 0-ULP expected-byte comparison.
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_plan.h"

#define P_OK                0
#define P_FAIL              1
#define P_USAGE             2
#define P_MAX_IO            32u
#define P_GEOM_FIELDS       7u
#define P_TRUE              1
#define P_FALSE             0
#define P_KB_BYTES          1024u
#define P_BITS_PER_BYTE     8u
#define P_U8_MAX            255u
#define P_U32_MAX           0xFFFFFFFFu
#define P_INT32_MAX         2147483647L
#define P_INT32_MIN         (-P_INT32_MAX - 1L)
#define P_OUT_FILL          0xA5u

typedef struct {
    const char      *pkg_path;
    const char      *inputs_path;
    const char      *expected_path;
    const char      *fallback;
    lp_hw_geometry_t geom;
    uint32_t         features;
    uint32_t         runs;
    int              expect_run_rc;
    int              have_expect_run_rc;
} p_args_t;

static uint8_t *p_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    size_t n;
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
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L || fseek(fp, 0L, SEEK_SET) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    n = (size_t)sz;
    buf = (uint8_t *)malloc((n > 0u) ? n : 1u);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (n > 0u && fread(buf, 1u, n, fp) != n) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = n;
    return buf;
}

static int p_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v;

    if (s == NULL || s[0] == '\0' || s[0] == '-') {
        return P_FALSE;
    }
    errno = 0;
    v = strtoull(s, &end, 0);
    if (errno != 0 || end == s || end == NULL || *end != '\0') {
        return P_FALSE;
    }
    *out = (uint64_t)v;
    return P_TRUE;
}

static int p_parse_i32(const char *s, int *out)
{
    char *end = NULL;
    long v;

    if (s == NULL || s[0] == '\0') {
        return P_FALSE;
    }
    errno = 0;
    v = strtol(s, &end, 0);
    if (errno != 0 || end == s || end == NULL || *end != '\0' ||
        v < P_INT32_MIN || v > P_INT32_MAX) {
        return P_FALSE;
    }
    *out = (int)v;
    return P_TRUE;
}

static int p_parse_geom(const char *s, lp_hw_geometry_t *geom)
{
    char     buf[256];
    char    *p = buf;
    uint32_t vals[P_GEOM_FIELDS];
    size_t   len = strlen(s);
    uint32_t i;

    if (len == 0u || len >= sizeof(buf)) {
        return P_FALSE;
    }
    memcpy(buf, s, len + 1u);
    memset(geom, 0, sizeof(*geom));
    for (i = 0u; i < P_GEOM_FIELDS; ++i) {
        char *comma = strchr(p, ',');
        uint64_t v = 0u;
        if (i + 1u < P_GEOM_FIELDS) {
            if (comma == NULL) {
                return P_FALSE;
            }
            *comma = '\0';
        } else if (comma != NULL) {
            return P_FALSE;
        }
        if (!p_parse_u64(p, &v) || v > (uint64_t)P_U32_MAX) {
            return P_FALSE;
        }
        vals[i] = (uint32_t)v;
        p = (comma != NULL) ? (comma + 1) : p;
    }
    geom->tile_m = vals[0];
    geom->tile_n = vals[1];
    geom->tile_k = vals[2];
    geom->simd_k = vals[3];
    geom->lanes_n = vals[4];
    geom->dma_bus_width = vals[5];
    geom->onchip_arena_bytes = vals[6];
    geom->reserved = 0u;
    geom->hash = lp_hw_geometry_compute_hash(geom);
    return P_TRUE;
}

static int p_parse_args(int argc, char **argv, p_args_t *a)
{
    int i;

    memset(a, 0, sizeof(*a));
    a->fallback = "auto";
    a->features = LITENPU_FEAT_FULL;
    a->runs = 1u;
    for (i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *val = NULL;
#define P_NEED_VAL() do { \
            if (i + 1 >= argc) { return P_FALSE; } \
            val = argv[++i]; \
        } while (0)
        if (strcmp(arg, "--pkg") == 0) {
            P_NEED_VAL();
            a->pkg_path = val;
        } else if (strcmp(arg, "--inputs") == 0) {
            P_NEED_VAL();
            a->inputs_path = val;
        } else if (strcmp(arg, "--expected") == 0) {
            P_NEED_VAL();
            a->expected_path = val;
        } else if (strcmp(arg, "--geom") == 0) {
            P_NEED_VAL();
            if (!p_parse_geom(val, &a->geom)) {
                return P_FALSE;
            }
        } else if (strcmp(arg, "--features") == 0) {
            uint64_t u = 0u;
            P_NEED_VAL();
            if (!p_parse_u64(val, &u) || u > (uint64_t)P_U32_MAX) {
                return P_FALSE;
            }
            a->features = (uint32_t)u;
        } else if (strcmp(arg, "--fallback") == 0) {
            P_NEED_VAL();
            if (strcmp(val, "auto") != 0 && strcmp(val, "force_cpu") != 0) {
                return P_FALSE;
            }
            a->fallback = val;
        } else if (strcmp(arg, "--runs") == 0) {
            uint64_t u = 0u;
            P_NEED_VAL();
            if (!p_parse_u64(val, &u) || u == 0u || u > 4u) {
                return P_FALSE;
            }
            a->runs = (uint32_t)u;
        } else if (strcmp(arg, "--expect-run-rc") == 0) {
            P_NEED_VAL();
            if (!p_parse_i32(val, &a->expect_run_rc)) {
                return P_FALSE;
            }
            a->have_expect_run_rc = P_TRUE;
        } else {
            return P_FALSE;
        }
#undef P_NEED_VAL
    }
    if (a->pkg_path == NULL || a->have_expect_run_rc == 0 ||
        a->geom.tile_m == 0u || a->geom.tile_n == 0u ||
        a->geom.tile_k == 0u || a->geom.simd_k == 0u ||
        a->geom.lanes_n == 0u || a->geom.dma_bus_width == 0u ||
        (a->geom.onchip_arena_bytes % P_KB_BYTES) != 0u) {
        return P_FALSE;
    }
    return P_TRUE;
}

static int p_open_mock(const p_args_t *a, litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t  mcfg;
    litenpu_device_cfg_t dcfg;
    uint32_t onchip_kb;
    int rc;

    onchip_kb = a->geom.onchip_arena_bytes / P_KB_BYTES;
    if (a->geom.tile_m > P_U8_MAX || a->geom.tile_n > P_U8_MAX ||
        a->geom.tile_k > P_U8_MAX || a->geom.simd_k > P_U8_MAX ||
        a->geom.lanes_n > P_U8_MAX || a->geom.dma_bus_width > P_U8_MAX * P_BITS_PER_BYTE ||
        onchip_kb > LITENPU_TOPOLOGY_ONCHIP_KB_MASK) {
        return P_FAIL;
    }
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = 1u;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = a->features;
    mcfg.tile_m = (uint8_t)a->geom.tile_m;
    mcfg.tile_n = (uint8_t)a->geom.tile_n;
    mcfg.tile_k = (uint8_t)a->geom.tile_k;
    mcfg.simd_k = (uint8_t)a->geom.simd_k;
    mcfg.lanes_n = (uint8_t)a->geom.lanes_n;
    mcfg.dma_bytes = (uint8_t)(a->geom.dma_bus_width / P_BITS_PER_BYTE);
    if (onchip_kb == 0u) {
        mcfg.use_zero_onchip = true;
        mcfg.onchip_kb = 0u;
    } else {
        mcfg.use_zero_onchip = false;
        mcfg.onchip_kb = onchip_kb;
    }
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri("mock://", &dcfg, dev_out);
    if (rc != LITENPU_OK || *dev_out == NULL) {
        return P_FAIL;
    }
    return P_OK;
}

int main(int argc, char **argv)
{
    p_args_t             args;
    uint8_t             *pkg = NULL;
    size_t               pkg_len = 0u;
    uint8_t             *in_blob = NULL;
    size_t               in_blob_len = 0u;
    uint8_t             *exp_blob = NULL;
    size_t               exp_blob_len = 0u;
    uint8_t             *out_blob = NULL;
    litenpu_device_t    *dev = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t    *runner = NULL;
    litenpu_io_info_t    in_info[P_MAX_IO];
    litenpu_io_info_t    out_info[P_MAX_IO];
    litenpu_runner_in_t  ins[P_MAX_IO];
    litenpu_runner_out_t outs[P_MAX_IO];
    uint32_t             num_in;
    uint32_t             num_out;
    uint32_t             i;
    uint32_t             r;
    uint64_t             in_total = 0u;
    uint64_t             out_total = 0u;
    uint64_t             off = 0u;
    uint32_t             mism_total = 0u;
    int                  failures = 0;
    int                  rc;

    if (!p_parse_args(argc, argv, &args)) {
        fprintf(stderr, "usage error\n");
        return P_USAGE;
    }
    pkg = p_read_file(args.pkg_path, &pkg_len);
    if (pkg == NULL) {
        printf("error=pkg_read\nresult=FAIL\n");
        return P_FAIL;
    }
    if (p_open_mock(&args, &dev) != P_OK) {
        printf("error=mock_open\nresult=FAIL\n");
        free(pkg);
        return P_FAIL;
    }
    litenpu_runner_cfg_init_default(&rcfg);
    if (strcmp(args.fallback, "force_cpu") == 0) {
        rcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
    } else {
        rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    }
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    printf("runner_create_rc=%d\n", rc);
    if (rc != LITENPU_OK || runner == NULL) {
        printf("runner_null=%d\nresult=FAIL\n", P_TRUE);
        litenpu_close(dev);
        free(pkg);
        return P_FAIL;
    }
    num_in = litenpu_runner_num_inputs(runner);
    num_out = litenpu_runner_num_outputs(runner);
    printf("num_inputs=%u\n", num_in);
    printf("num_outputs=%u\n", num_out);
    if (num_in > P_MAX_IO || num_out > P_MAX_IO) {
        printf("error=io_count_range\nresult=FAIL\n");
        failures += 1;
    }
    if (failures == 0) {
        for (i = 0u; i < num_in; ++i) {
            memset(&in_info[i], 0, sizeof(in_info[i]));
            rc = litenpu_runner_get_input_info(runner, i, &in_info[i]);
            if (rc != LITENPU_OK) {
                printf("error=input_info_%u\n", i);
                failures += 1;
            }
            in_total += (uint64_t)in_info[i].byte_size;
            memset(&ins[i], 0, sizeof(ins[i]));
        }
        for (i = 0u; i < num_out; ++i) {
            memset(&out_info[i], 0, sizeof(out_info[i]));
            rc = litenpu_runner_get_output_info(runner, i, &out_info[i]);
            if (rc != LITENPU_OK) {
                printf("error=output_info_%u\n", i);
                failures += 1;
            }
            out_total += (uint64_t)out_info[i].byte_size;
            memset(&outs[i], 0, sizeof(outs[i]));
        }
        if (in_total > (uint64_t)P_U32_MAX || out_total > (uint64_t)P_U32_MAX) {
            printf("error=io_total_range\n");
            failures += 1;
        }
    }
    if (failures == 0 && num_in > 0u) {
        in_blob = p_read_file(args.inputs_path, &in_blob_len);
        if (in_blob == NULL) {
            printf("error=inputs_read\n");
            failures += 1;
        } else if ((uint64_t)in_blob_len == in_total) {
            off = 0u;
            for (i = 0u; i < num_in; ++i) {
                ins[i].data = in_blob + (size_t)off;
                ins[i].byte_size = in_info[i].byte_size;
                ins[i].bo_opt = NULL;
                off += (uint64_t)in_info[i].byte_size;
            }
        } else if (num_in == 1u) {
            uint32_t storage_b = 0u;
            if (litenpu_io_storage_bytes(&in_info[0], &storage_b) != 0 ||
                storage_b <= in_info[0].byte_size ||
                (uint64_t)in_blob_len != (uint64_t)storage_b) {
                printf("error=inputs_read\n");
                failures += 1;
            } else {
                ins[0].data = in_blob;
                ins[0].byte_size = storage_b;
                ins[0].bo_opt = NULL;
            }
        } else {
            printf("error=inputs_read\n");
            failures += 1;
        }
    }
    if (failures == 0 && num_out > 0u && args.expected_path != NULL) {
        exp_blob = p_read_file(args.expected_path, &exp_blob_len);
        if (exp_blob == NULL || (uint64_t)exp_blob_len != out_total) {
            printf("error=expected_read\n");
            failures += 1;
        }
    }
    if (failures == 0 && out_total > 0u) {
        out_blob = (uint8_t *)calloc((size_t)out_total, 1u);
        if (out_blob == NULL) {
            printf("error=output_alloc\n");
            failures += 1;
        } else {
            off = 0u;
            for (i = 0u; i < num_out; ++i) {
                outs[i].data = out_blob + (size_t)off;
                outs[i].byte_size = out_info[i].byte_size;
                outs[i].bo_opt = NULL;
                off += (uint64_t)out_info[i].byte_size;
            }
        }
    }
    if (failures == 0) {
        for (r = 0u; r < args.runs; ++r) {
            litenpu_run_stats_t stats;
            uint64_t k;
            uint32_t mism = 0u;

            if (out_blob != NULL && out_total > 0u) {
                memset(out_blob, P_OUT_FILL, (size_t)out_total);
            }
            memset(&stats, 0, sizeof(stats));
            rc = litenpu_runner_run_multi(
                runner,
                (num_in > 0u) ? ins : NULL,
                num_in,
                (num_out > 0u) ? outs : NULL,
                num_out,
                &stats
            );
            printf("run_rc_%u=%d\n", r, rc);
            if (rc != args.expect_run_rc) {
                failures += 1;
                break;
            }
            if (rc == LITENPU_OK && exp_blob != NULL && out_blob != NULL) {
                for (k = 0u; k < out_total; ++k) {
                    if (out_blob[k] != exp_blob[k]) {
                        mism += 1u;
                    }
                }
                printf("run_mismatch_%u=%u\n", r, mism);
                mism_total += mism;
                if (mism != 0u) {
                    failures += 1;
                    break;
                }
            }
        }
    }
    printf("checked_bytes=%llu\n", (unsigned long long)((exp_blob != NULL) ? out_total : 0u));
    printf("mismatch_count=%u\n", mism_total);
    printf("result=%s\n", (failures == 0) ? "PASS" : "FAIL");
    if (out_blob != NULL) {
        free(out_blob);
    }
    if (exp_blob != NULL) {
        free(exp_blob);
    }
    if (in_blob != NULL) {
        free(in_blob);
    }
    litenpu_runner_destroy(runner);
    litenpu_close(dev);
    free(pkg);
    return (failures == 0) ? P_OK : P_FAIL;
}
"""


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_RUNNER_ROWS_PROBE_C, encoding="utf-8")
    common_srcs = sorted((_DRIVER_DIR / "common").glob("*.c"))
    backend_srcs = sorted((_DRIVER_DIR / "backends").glob("*mock*.c"))
    deps = [
        _PROBE_SRC,
        *common_srcs,
        *backend_srcs,
        *sorted((_DRIVER_DIR / "include").glob("*.h")),
        *sorted((_DRIVER_DIR / "include" / "internal").glob("*.h")),
        *sorted((_DRIVER_DIR / "common").glob("*.h")),
    ]
    newest = max(p.stat().st_mtime for p in deps if p.exists())
    if _PROBE_BIN.exists() and _PROBE_BIN.stat().st_mtime >= newest:
        return _PROBE_BIN
    include_flags = [
        "-I", str(_DRIVER_DIR / "include"),
        "-I", str(_DRIVER_DIR / "include" / "internal"),
        "-I", str(_DRIVER_DIR / "common"),
        "-I", str(_DRIVER_DIR / "backends"),
    ]
    common_flags = [
        "-Wall", "-Wextra", "-Werror", "-O1",
        "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
    ]
    probe_flags = [*common_flags, "-std=c99", *include_flags]
    common_src_flags = [
        "-Wall", "-Wextra", "-Werror", "-O1", "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-I", str(_DRIVER_DIR / "include"),
        "-I", str(_DRIVER_DIR / "include" / "internal"),
        "-I", str(_DRIVER_DIR / "common"),
    ]
    backend_flags = [
        *common_flags, "-std=gnu99", "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        *include_flags,
    ]
    obj_dir = _WORK_DIR / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, Path, list[str]]] = [
        (_PROBE_SRC, obj_dir / "runner_rows_probe.o", probe_flags)
    ]
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", common_src_flags))
    for src in backend_srcs:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", backend_flags))

    def _compile_one(job: tuple[Path, Path, list[str]]):
        src, obj, flags = job
        return src, obj, subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        results = list(pool.map(_compile_one, jobs))
    objs: list[Path] = []
    for src, obj, proc in results:
        if proc.returncode != 0:
            raise AssertionError(
                f"strict probe compile failed for {src.name}:\n"
                f"{proc.stdout}{proc.stderr}"
            )
        objs.append(obj)
    link = [*cc, *[str(o) for o in objs], "-pthread", "-lm", "-o", str(_PROBE_BIN)]
    proc = subprocess.run(link, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"probe link failed:\n{proc.stdout}{proc.stderr}")
    return _PROBE_BIN


def _build_model_frames(compiled, *, seed: int) -> tuple[bytes, bytes]:
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=_HW_CFG)
    rng = np.random.default_rng(seed)
    _fp_map, q_map = _build_fp_inputs_for_compiled(rng, compiled)
    out_map = emu.run_multi(q_map)
    in_blob = b"".join(
        np.ascontiguousarray(q_map[b.name]).tobytes()
        for b in emu.io_bindings
        if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
    )
    out_blob = b"".join(
        np.ascontiguousarray(out_map[b.name]).tobytes()
        for b in emu.io_bindings
        if int(b.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
    )
    return in_blob, out_blob


def _run_probe(
    probe: Path,
    pkg_bytes: bytes,
    *,
    inputs: bytes,
    expected: bytes,
    fallback: str = "auto",
    runs: int = 1,
    expect_run_rc: int = 0,
) -> dict[str, str]:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="case_", dir=str(_WORK_DIR)) as td:
        work = Path(td)
        pkg_path = work / "pkg.bin"
        pkg_path.write_bytes(pkg_bytes)
        in_path = work / "inputs.bin"
        in_path.write_bytes(inputs)
        exp_path = work / "expected.bin"
        exp_path.write_bytes(expected)
        cmd = [
            str(probe),
            "--pkg", str(pkg_path),
            "--inputs", str(in_path),
            "--expected", str(exp_path),
            "--geom", ",".join(str(x) for x in _GEOM_FIELDS),
            "--features", str(_FEATURE_MASK),
            "--fallback", fallback,
            "--runs", str(int(runs)),
            "--expect-run-rc", str(int(expect_run_rc)),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env=get_tool_env(include_vivado=False),
            check=False,
        )
        fields: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, val = line.split("=", 1)
                fields[key] = val
        if proc.returncode != 0 or fields.get("result") != "PASS":
            raise AssertionError(
                "runner_rows_probe failed "
                f"(rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
    return fields




def _strip_c_source(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)
    src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
    src = re.sub(r"'(?:\\.|[^'\\])*'", "''", src)
    return src


def _c_function_body(src: str, name: str) -> str:
    match = re.search(r"\b" + re.escape(name) + r"\s*\([^;{]*\)\s*\{", src)
    if match is None:
        raise AssertionError(f"function {name!r} definition not found")
    start = match.end() - 1
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[match.start():idx + 1]
    raise AssertionError(f"unterminated function {name!r}")

class TestRunnerRowResolution(unittest.TestCase):
    """Mechanical runner descriptor layout resolution and conflict rejection."""

    comp_a: object
    comp_b: object
    comp_c: object
    comp_d: object
    frames: dict[str, tuple[bytes, bytes]]
    probe: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.comp_a = compile_onnx_to_package(
            _build_model_a_1in_2out(), hw_config=_HW_CFG
        )
        cls.comp_b = compile_onnx_to_package(
            _build_model_b_1in_3out_shared_argmax(), hw_config=_HW_CFG
        )
        cls.comp_c = compile_onnx_to_package(
            _build_model_c_2in_2out_aliased_long_names(), hw_config=_HW_CFG
        )
        cls.comp_d = compile_onnx_to_package(
            _build_model_d_1in_9out_wide(), hw_config=_HW_CFG
        )
        cls.frames = {
            "model_a": _build_model_frames(cls.comp_a, seed=0xB05A),
            "model_b": _build_model_frames(cls.comp_b, seed=0xB05B),
            "model_c": _build_model_frames(cls.comp_c, seed=0xB05C),
            "model_d": _build_model_frames(cls.comp_d, seed=0xB05D),
        }
        cls.probe = _compile_probe()

    def test_00_static_no_heuristic_ranking_or_hand_geometry(self) -> None:
        """B-05 guard: runner resolution uses frozen descriptors + layout helpers only."""
        common_dir = _REPO_ROOT / "driver" / "common"
        internal_dir = _REPO_ROOT / "driver" / "include" / "internal"
        internal_header = internal_dir / "litenpu_runner_internal.h"
        private_header = internal_dir / "litenpu_runner_private.h"
        runner_header = internal_dir / "litenpu_runner.h"
        runner_src_paths = sorted(common_dir.glob("litenpu_runner*.c"))
        runner_sources = {
            path.name: path.read_text(encoding="utf-8") for path in runner_src_paths
        }
        rows_src = runner_sources["litenpu_runner_rows.c"]
        io_src = runner_sources["litenpu_runner_io.c"]
        runner_src = runner_sources["litenpu_runner.c"]
        runtime_src = (common_dir / "litenpu_runtime.c").read_text(encoding="utf-8")
        header_txt = internal_header.read_text(encoding="utf-8")
        private_hdr_txt = private_header.read_text(encoding="utf-8")
        public_hdr_txt = runner_header.read_text(encoding="utf-8")
        rows_stripped = _strip_c_source(rows_src)
        io_stripped = _strip_c_source(io_src)
        runner_stripped = _strip_c_source(runner_src)
        public_hdr_stripped = _strip_c_source(public_hdr_txt)
        internal_hdr_stripped = _strip_c_source(header_txt)
        private_hdr_stripped = _strip_c_source(private_hdr_txt)
        forbidden = (
            "ltr_row_candidate_better",
            "ltr_row_layout_priority",
            "LITENPU_RUNNER_ROW_PRIO",
            "cand_priority",
            "best_priority",
            "chosen_prio",
            "chosen_need",
            "ltr_desc_row_geometry",
            "ltr_info_row_geometry",
        )
        scan_targets = [
            (path.name, _strip_c_source(text))
            for path, text in sorted(
                (common_dir / name, text)
                for name, text in runner_sources.items()
            )
        ]
        scan_targets.extend((
            ("litenpu_runtime.c", _strip_c_source(runtime_src)),
            ("litenpu_runner_internal.h", internal_hdr_stripped),
            ("litenpu_runner_private.h", private_hdr_stripped),
            ("litenpu_runner.h", public_hdr_stripped),
        ))
        for label, text in scan_targets:
            for token in forbidden:
                self.assertNotIn(
                    token, text,
                    f"{label} must not contain heuristic ranking/derivation token {token!r}",
                )
        # Module headers must remain declaration-only (no layout logic bodies).
        for hdr_stripped, hdr_label in (
            (public_hdr_stripped, "litenpu_runner.h"),
            (internal_hdr_stripped, "litenpu_runner_internal.h"),
            (private_hdr_stripped, "litenpu_runner_private.h"),
        ):
            self.assertNotIn("static inline", hdr_stripped, hdr_label)
        for bad_hdr in ("info->shape[", "info->row_stride", "rows %", ">> 1",
                        "info->layout ==", "info->prepack_kind !="):
            self.assertNotIn(bad_hdr, public_hdr_stripped,
                             f"litenpu_runner.h must not contain layout logic {bad_hdr!r}")
        for required_decl in (
            "litenpu_io_requires_prepack",
            "litenpu_io_logical_channels",
            "litenpu_io_logical_rows",
            "litenpu_io_storage_bytes",
            "litenpu_drv_prepack_rows_u8",
        ):
            self.assertIn(required_decl, public_hdr_stripped)
        # Runner IO wrappers delegate geometry to approved lp_layout_io_* primitives.
        for fn, helper in (
            ("litenpu_io_logical_channels", "lp_layout_io_logical_channels"),
            ("litenpu_io_logical_rows", "lp_layout_io_logical_rows"),
            ("litenpu_io_storage_bytes", "lp_layout_io_storage_bytes"),
        ):
            body = _strip_c_source(_c_function_body(io_src, fn))
            self.assertIn(helper, body)
            for bad in ("shape[", "%", "/", ">>", "info->layout =="):
                self.assertNotIn(bad, body,
                                 f"{fn} must not hand-derive IO layout geometry via {bad!r}")
        for name, text in runner_sources.items():
            if name == "litenpu_runner_rows.c":
                continue
            self.assertIsNone(
                re.search(
                    r"\bvoid\s+litenpu_drv_prepack_rows_u8\s*\(",
                    _strip_c_source(text),
                ),
                f"prepack row copy implementation must remain in litenpu_runner_rows.c, not {name}",
            )
        self.assertIn("litenpu_drv_prepack_rows_u8", io_stripped)
        # Prepack row copy helper is a thin wrapper over approved layout primitive.
        prep_body = _strip_c_source(
            _c_function_body(rows_src, "litenpu_drv_prepack_rows_u8")
        )
        self.assertIn("lp_layout_prepack_rows_u8", prep_body)
        for bad in ("for (", "dst[", "src[", "logical_ch;", "row_stride :"):
            self.assertNotIn(bad, prep_body)
        self.assertIsNone(re.search(r"\bfor\s*\(", prep_body))
        self.assertIsNone(re.search(r"\bdst\s*\[|\bsrc\s*\[", prep_body))
        # Row-layout view construction consumes approved layout helpers only.
        view_body = _strip_c_source(_c_function_body(rows_src, "ltr_desc_row_layout"))
        self.assertIn("lp_layout_desc_row_view", view_body)
        for bad in ("lp_view_build", "byte_strides", "row_padding_logical_bytes",
                    "view."):
            self.assertNotIn(bad, view_body)
        for bad in ("lp_view_build", "view.byte_strides", "view.row_stride_bytes",
                    "view.row_padding_logical_bytes", "view.packed4"):
            self.assertNotIn(bad, rows_stripped)
        self.assertIsNone(
            re.search(r"\(\s*view\.count\s*\+\s*1ULL\s*\)\s*>>\s*1", rows_stripped)
        )
        self.assertIn("lp_layout_desc_row_view", rows_stripped)
        self.assertNotIn(">> 1", view_body)
        self.assertIn("lp_layout_prepack_rows_u8", rows_stripped)
        self.assertIn("lp_layout_rows_span_bytes", rows_stripped)
        self.assertIn("lp_layout_copy_rows_pad", rows_stripped)
        self.assertIn("lp_layout_copy_rows_compact", rows_stripped)
        self.assertIn("ltr_resolve_row_layout", rows_stripped)
        self.assertIn("ltr_row_span_bytes", io_stripped)
        self.assertIn("ltr_copy_input_rows", io_stripped)

    def test_01_exact_descriptor_resolution_models_and_aliases(self) -> None:
        """Models A/B/C/D (padded, compact, INT32, aliased, multi-IO) 0-ULP."""
        expected_io = {
            "model_a": ("1", "2"),
            "model_b": ("1", "3"),
            "model_c": ("2", "2"),
            "model_d": ("1", "9"),
        }
        # Frozen descriptor shapes exercised by this test.
        parsed_a = self.comp_a.parsed_package
        out_a_descs = [
            t for t in parsed_a.plan.tensors
            if any(int(sp.buffer_slot) == 5 and int(sp.byte_offset) == 64
                   for sp in t.spans)
        ]
        self.assertIn(
            (16, int(ps.LayoutKind.PADDED_ROW)),
            {(int(t.row_stride_bytes), int(t.layout_kind)) for t in out_a_descs},
        )
        parsed_b = self.comp_b.parsed_package
        int32_out_descs = [
            t for t in parsed_b.plan.tensors
            if int(t.dtype) == 4 and any(int(sp.buffer_slot) == 5 for sp in t.spans)
        ]
        self.assertGreaterEqual(len(int32_out_descs), 1)
        self.assertEqual(
            {(int(t.row_stride_bytes), tuple(int(d) for d in t.dims[:2])) for t in int32_out_descs},
            {(4, (16, 1))},
        )
        parsed_c = self.comp_c.parsed_package
        alias_c_descs = [
            t for t in parsed_c.plan.tensors
            if int(t.ndim) == 2
            and (int(t.dims[0]), int(t.dims[1])) == (16, 8)
            and any(int(sp.buffer_slot) == 5 and int(sp.byte_offset) == 0
                    for sp in t.spans)
        ]
        self.assertGreaterEqual(len(alias_c_descs), 2)
        self.assertEqual(
            {(int(t.row_stride_bytes), int(t.layout_kind)) for t in alias_c_descs},
            {(16, int(ps.LayoutKind.PADDED_ROW))},
        )

        for name, comp in (
            ("model_a", self.comp_a),
            ("model_b", self.comp_b),
            ("model_c", self.comp_c),
            ("model_d", self.comp_d),
        ):
            inputs, expected = self.frames[name]
            want_in, want_out = expected_io[name]
            for fallback in _PROBE_MODES:
                with self.subTest(model=name, fallback=fallback):
                    fields = _run_probe(
                        self.probe,
                        comp.pkg_bytes,
                        inputs=inputs,
                        expected=expected,
                        fallback=fallback,
                        runs=2,
                    )
                    self.assertEqual(fields["runner_create_rc"], "0")
                    self.assertEqual(fields["num_inputs"], want_in)
                    self.assertEqual(fields["num_outputs"], want_out)
                    self.assertEqual(fields["run_rc_0"], "0")
                    self.assertEqual(fields["run_rc_1"], "0")
                    self.assertEqual(fields["mismatch_count"], "0")

    def test_02_conflicting_alias_descriptors_reject_deterministically(self) -> None:
        """Conflicting exact-match aliased output descriptors -> deterministic BAD_PLAN."""
        parsed = self.comp_c.parsed_package
        plan = parsed.plan
        alias_idxs = [
            idx for idx, t in enumerate(plan.tensors)
            if int(t.dtype) == 1
            and int(t.ndim) == 2
            and (int(t.dims[0]), int(t.dims[1])) == (16, 8)
            and any(int(sp.buffer_slot) == 5 and int(sp.byte_offset) == 0
                    for sp in t.spans)
        ]
        self.assertGreaterEqual(len(alias_idxs), 2)

        def _with_layout(td, *, layout_kind: int, stride: int):
            bs = list(td.byte_strides)
            bs[0] = int(stride)
            bs[1] = 1
            return replace(
                td,
                layout_kind=int(layout_kind),
                row_stride_bytes=int(stride),
                byte_strides=tuple(bs),
            )

        layout_conflict = list(plan.tensors)
        layout_conflict[alias_idxs[1]] = _with_layout(
            layout_conflict[alias_idxs[1]],
            layout_kind=int(ps.LayoutKind.RAW),
            stride=8,
        )
        stride_conflict = list(plan.tensors)
        stride_conflict[alias_idxs[1]] = _with_layout(
            stride_conflict[alias_idxs[1]],
            layout_kind=int(ps.LayoutKind.PADDED_ROW),
            stride=12,
        )
        inputs, expected = self.frames["model_c"]
        bad_plan_rc = int(ps.LP_ERR_BAD_PLAN)
        for label, tensors in (
            ("layout_conflict", tuple(layout_conflict)),
            ("stride_conflict", tuple(stride_conflict)),
        ):
            pkg = ps.build_v6_package(
                replace(plan, tensors=tensors),
                constants=parsed.constants,
            )
            with self.subTest(case=label):
                fields = _run_probe(
                    self.probe,
                    pkg,
                    inputs=inputs,
                    expected=expected,
                    runs=2,
                    expect_run_rc=bad_plan_rc,
                )
                self.assertEqual(fields["runner_create_rc"], "0")
                self.assertEqual(fields["run_rc_0"], str(bad_plan_rc))
                self.assertEqual(fields["run_rc_1"], str(bad_plan_rc))


if __name__ == "__main__":
    unittest.main()
