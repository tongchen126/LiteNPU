#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 1a plan-cache regression: immutable model cache + warm-path counters.

Builds a deterministic multi-step v6 synthetic GEMM package, compiles a small
host probe against the real ``driver/common`` sources with the mock backend and
test-only decode/unpack counters enabled (``LITENPU_TEST_PLAN_CACHE_COUNTERS``;
production builds compile the counters out), and verifies:

* model load builds the immutable decoded plan cache once (constants header
  decode/OpRecord decode/unpack counts are load-time work, not warm work);
* ``litenpu_exec_inspect_plan`` on a cached model returns the cached summary
  without traversing/unpacking steps or decoding OpRecords/constants;
* repeated warm ``litenpu_session_run`` calls perform zero wire step/access
  unpack, zero constants-header/OpRecord decode, and zero ``inspect_plan``
  traversals.

This probe covers only the valid cached-package warm path; malformed-package
rejection is exercised by the loader/validator suites, not here.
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

from litenpu.common import get_build_dir, get_tool_env
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.mock_plan_runtime import build_synthetic_gemm_package

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = get_build_dir("fix_p1a", "test_plan_cache_warm")
_PROBE_SRC = _WORK_DIR / "plan_cache_warm_probe.c"
_PROBE_BIN = _WORK_DIR / "plan_cache_warm_probe"


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {cc!r} not found (no silent skip)")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise AssertionError("host gcc is required for plan cache test (no silent skip)")
    return gcc


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C sources")
    return [manifest_path.parent / rel for rel in rels]


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_executor.h"
#include "litenpu_plan_cache.h"
#include "litenpu_runtime.h"

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long  sz;
    uint8_t *buf;

    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void reset_counters(void)
{
#ifdef LITENPU_TEST_PLAN_CACHE_COUNTERS
    litenpu_test_plan_wire_unpack_step_calls = 0u;
    litenpu_test_plan_wire_unpack_access_calls = 0u;
    litenpu_test_plan_decode_constants_calls = 0u;
    litenpu_test_plan_decode_op_record_calls = 0u;
    litenpu_test_plan_inspect_plan_calls = 0u;
#endif
}

static void make_view_from_info(
    litenpu_tensor_view_t   *view,
    const litenpu_io_info_t *info,
    void                    *data)
{
    uint32_t d;

    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = info->ndim;
    for (d = 0u; d < info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
}

int main(int argc, char **argv)
{
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    litenpu_exec_plan_info_t pinfo;
    litenpu_rt_model_t *rt = NULL;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    int rc;
    int failures = 0;
    int cache_attached = 0;
    int run_idx;
    int last_run_rc = -9999;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <pkg>\n", argv[0]);
        return 2;
    }
    pkg = read_file(argv[1], &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        fprintf(stderr, "read pkg failed\n");
        return 3;
    }
    rc = litenpu_open_uri("mock://?cores=1&features=0xf&onchip_kb=0", NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "open mock failed rc=%d\n", rc);
        free(pkg);
        return 4;
    }

    reset_counters();
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = false;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    printf("load_rc=%d\n", rc);
    if (rc != LITENPU_OK || model == NULL) {
        failures += 1;
        goto done;
    }
    printf("load_unpack_step=%u\n", litenpu_test_plan_wire_unpack_step_calls);
    printf("load_unpack_access=%u\n", litenpu_test_plan_wire_unpack_access_calls);
    printf("load_decode_constants=%u\n", litenpu_test_plan_decode_constants_calls);
    printf("load_decode_op_record=%u\n", litenpu_test_plan_decode_op_record_calls);
    printf("load_inspect_calls=%u\n", litenpu_test_plan_inspect_plan_calls);

    rt = litenpu_model_get_rt_model(model);
    cache_attached = (rt != NULL && litenpu_rt_model_get_plan_cache(rt) != NULL) ? 1 : 0;
    printf("cache_attached=%d\n", cache_attached);
    if (!cache_attached ||
        litenpu_test_plan_decode_constants_calls != 1u ||
        litenpu_test_plan_wire_unpack_step_calls == 0u) {
        failures += 1;
    }

    reset_counters();
    memset(&pinfo, 0, sizeof(pinfo));
    rc = litenpu_exec_inspect_plan(rt, &pinfo);
    printf("inspect_rc=%d\n", rc);
    printf("inspect_unpack_step=%u\n", litenpu_test_plan_wire_unpack_step_calls);
    printf("inspect_unpack_access=%u\n", litenpu_test_plan_wire_unpack_access_calls);
    printf("inspect_decode_constants=%u\n", litenpu_test_plan_decode_constants_calls);
    printf("inspect_decode_op_record=%u\n", litenpu_test_plan_decode_op_record_calls);
    printf("inspect_calls=%u\n", litenpu_test_plan_inspect_plan_calls);
    printf("inspect_total=%u\n", pinfo.total_layers);
    if (rc != LITENPU_OK ||
        litenpu_test_plan_inspect_plan_calls != 1u ||
        litenpu_test_plan_wire_unpack_step_calls != 0u ||
        litenpu_test_plan_wire_unpack_access_calls != 0u ||
        litenpu_test_plan_decode_constants_calls != 0u ||
        litenpu_test_plan_decode_op_record_calls != 0u) {
        failures += 1;
    }

    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(model, &scfg, &sess);
    printf("session_create_rc=%d\n", rc);
    if (rc != LITENPU_OK || sess == NULL) {
        failures += 1;
        goto done;
    }
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) {
        failures += 1;
        goto done;
    }
    in_buf = (uint8_t *)calloc(1u, (size_t)in_info.byte_size);
    out_buf = (uint8_t *)calloc(1u, (size_t)out_info.byte_size);
    if (in_buf == NULL || out_buf == NULL) {
        failures += 1;
        goto done;
    }
    make_view_from_info(&in_v, &in_info, in_buf);
    make_view_from_info(&out_v, &out_info, out_buf);

    reset_counters();
    for (run_idx = 0; run_idx < 3; ++run_idx) {
        memset(&stats, 0, sizeof(stats));
        last_run_rc = litenpu_session_run(sess, &in_v, 1u, &out_v, 1u, &stats);
        if (last_run_rc != LITENPU_OK) {
            break;
        }
    }
    printf("warm_rc=%d\n", last_run_rc);
    printf("warm_unpack_step=%u\n", litenpu_test_plan_wire_unpack_step_calls);
    printf("warm_unpack_access=%u\n", litenpu_test_plan_wire_unpack_access_calls);
    printf("warm_decode_constants=%u\n", litenpu_test_plan_decode_constants_calls);
    printf("warm_decode_op_record=%u\n", litenpu_test_plan_decode_op_record_calls);
    printf("warm_inspect_calls=%u\n", litenpu_test_plan_inspect_plan_calls);
    if (last_run_rc != LITENPU_OK ||
        litenpu_test_plan_wire_unpack_step_calls != 0u ||
        litenpu_test_plan_wire_unpack_access_calls != 0u ||
        litenpu_test_plan_decode_constants_calls != 0u ||
        litenpu_test_plan_decode_op_record_calls != 0u ||
        litenpu_test_plan_inspect_plan_calls != 0u) {
        failures += 1;
    }

done:
    printf("failures=%d\n", failures);
    if (out_buf != NULL) {
        free(out_buf);
    }
    if (in_buf != NULL) {
        free(in_buf);
    }
    if (sess != NULL) {
        litenpu_session_destroy(sess);
    }
    if (model != NULL) {
        litenpu_model_destroy(model);
    }
    if (dev != NULL) {
        litenpu_close(dev);
    }
    free(pkg);
    return (failures == 0) ? 0 : 1;
}
"""


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_PROBE_C, encoding="utf-8")
    common_dir = Path(get_driver_common_dir())
    backends_dir = Path(get_driver_backends_dir())
    manifest = _REPO_ROOT / "driver" / "sources.mk"
    common_srcs = sorted(common_dir.glob("*.c"))
    mock_srcs = _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    all_srcs = [_PROBE_SRC, *common_srcs, *mock_srcs]
    obj_dir = _WORK_DIR / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    env = get_tool_env(include_vivado=False)
    base = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        "-DLITENPU_TEST_PLAN_CACHE_COUNTERS",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{get_driver_include_dir()}",
        f"-I{get_driver_internal_include_dir()}",
        f"-I{common_dir}",
        f"-I{backends_dir}",
    ]

    def _compile_one(src: Path):
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent.resolve() == backends_dir.resolve()
        cmd = [cc, "-std=gnu99" if is_backend else "-std=c99", *base,
               "-c", str(src), "-o", str(obj)]
        return obj, subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=120, check=False,
        )

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"strict plan-cache probe compile failed for {src.name}:\n"
                    f"{proc.stdout}{proc.stderr}"
                )
            objs.append(obj)
    link = [cc, *[str(o) for o in objs], "-pthread", "-lm", "-o", str(_PROBE_BIN)]
    proc = subprocess.run(link, cwd=str(_REPO_ROOT), env=env, capture_output=True,
                          text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"plan-cache probe link failed:\n{proc.stdout}{proc.stderr}")
    return _PROBE_BIN


class TestPlanCacheWarm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.pkg = build_synthetic_gemm_package(
            num_steps=3, m=8, n=16, k=16, tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, seed=20261217,
        )
        cls.pkg_path = _WORK_DIR / "plan_cache_warm.pkg.bin"
        cls.pkg_path.write_bytes(cls.pkg.pkg_bytes)
        cls.probe = _compile_probe()

    def test_warm_plan_cache_counters(self) -> None:
        proc = subprocess.run(
            [str(self.probe), str(self.pkg_path)],
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"plan cache probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        fields: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, val = line.split("=", 1)
                fields[key] = val
        self.assertEqual(fields.get("load_rc"), "0")
        self.assertEqual(fields.get("cache_attached"), "1")
        self.assertEqual(fields.get("load_decode_constants"), "1")
        self.assertEqual(fields.get("inspect_rc"), "0")
        self.assertEqual(fields.get("inspect_calls"), "1")
        self.assertEqual(fields.get("inspect_unpack_step"), "0")
        self.assertEqual(fields.get("inspect_unpack_access"), "0")
        self.assertEqual(fields.get("inspect_decode_constants"), "0")
        self.assertEqual(fields.get("inspect_decode_op_record"), "0")
        self.assertEqual(fields.get("warm_rc"), "0")
        self.assertEqual(fields.get("warm_unpack_step"), "0")
        self.assertEqual(fields.get("warm_unpack_access"), "0")
        self.assertEqual(fields.get("warm_decode_constants"), "0")
        self.assertEqual(fields.get("warm_decode_op_record"), "0")
        self.assertEqual(fields.get("warm_inspect_calls"), "0")
        self.assertEqual(fields.get("failures"), "0")


if __name__ == "__main__":
    unittest.main()
