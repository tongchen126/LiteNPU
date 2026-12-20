#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 7a Stage 1 row-layout / prepack metadata / view-analysis cache tests.

Targets the low-risk metadata caches added for warm inference calls:
  * per-runner frozen-descriptor row-layout cache and v6 prepack metadata cache
    (model-immutable entries; cached hits avoid the full tensor scan and
    prepack geometry recomputation);
  * session shape-cache warm-path lookup before full view analysis, with dynamic
    BO/host-pointer binding re-validation and invalidation on view shape/dtype/
    layout/BO changes;
  * 0-ULP warm session outputs across repeated calls, different data pointers
    with identical geometry, and a layout-changed view creating a new key.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from litenpu.compiler.onnx_frontend.utils import quantize_input_nchw_to_nhwc
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = Path(get_build_dir("fix_logs", "test_row_prepack_cache"))
_HW = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=0)


def _build_model():
    rng = np.random.default_rng(7701)
    b = OnnxQDQGraphBuilder("p7a_cache_conv", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.025, -4)
    y = b.conv2d(rng, x, "c0", 3, 3, kh=3, kw=3, stride=1, pad=1, act=None)
    return b.finalize("X", (1, 3, 4, 4), y, (1, 3, 4, 4))


def _find_cc() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if argv:
        if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
            raise RuntimeError(f"configured CC {argv[0]!r} not found (no silent skip)")
        return argv
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("Host C compiler (CC / gcc) required (no silent skip)")
    return [gcc]


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise RuntimeError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise RuntimeError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    return [manifest_path.parent / rel for rel in rels]


def _compile_driver_harness(work: Path, src_text: str) -> Path:
    cc_argv = _find_cc()
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = Path(get_driver_dir()) / "kernel" / "include"
    manifest_path = Path(get_driver_dir()) / "sources.mk"
    env = get_tool_env(include_vivado=False)
    src = work / "p7a_cache_probe.c"
    src.write_text(src_text, encoding="utf-8")
    obj_dir = work / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = (
        _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    srcs = [src, *common_srcs, *backend_srcs]
    objs = []
    strict_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread",
        f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]
    for s in srcs:
        obj = obj_dir / (s.parent.name + "_" + s.stem + ".o")
        is_backend = s.parent.resolve() == bak_dir.resolve()
        cmd = [
            *cc_argv,
            "-std=gnu99" if is_backend else "-std=c99",
            *strict_flags,
            "-c", str(s), "-o", str(obj),
        ]
        proc = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Compile failed for {s.name}:\n{proc.stdout}{proc.stderr}")
        objs.append(obj)
    out = work / "p7a_cache_probe"
    proc = subprocess.run(
        [*cc_argv, "-O1", "-pthread", *[str(o) for o in objs], "-lm", "-o", str(out)],
        cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed:\n{proc.stdout}{proc.stderr}")
    return out


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"
#include "litenpu_exec_core.h"
#include "litenpu_runner_internal.h"
#include "litenpu_runtime.h"

#define P_OK        0
#define P_FAIL      1
#define P_ZERO      0u
#define P_ONE       1u
#define P_TWO       2u
#define P_FOUR      4u
#define P_GUARD     64u
#define P_U32_ZERO  0u
#define P_U64_ZERO  0ULL
#define P_MOCK_URI  "mock://?features=0xf&onchip_kb=0"
#define P_TRUE      1
#define P_FALSE     0

#define P_CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return P_FAIL; \
    } \
} while (0)

static uint8_t *p_read(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    *len_out = (size_t)P_ZERO;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L || fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    *len_out = (size_t)sz;
    buf = (uint8_t *)malloc((size_t)sz > (size_t)P_ZERO ? (size_t)sz : (size_t)P_ONE);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (*len_out > (size_t)P_ZERO && fread(buf, 1u, *len_out, fp) != *len_out) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    return buf;
}

static int p_bytes_eq(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t i;
    for (i = (size_t)P_ZERO; i < n; ++i) {
        if (a[i] != b[i]) {
            return P_FALSE;
        }
    }
    return P_TRUE;
}

static void p_view_4d(litenpu_tensor_view_t *v, void *data, uint8_t dtype,
                      uint8_t layout, uint32_t c, uint32_t h, uint32_t w)
{
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = dtype;
    v->layout = layout;
    v->ndim = P_FOUR;
    v->shape[0] = 1;
    v->shape[1] = (int64_t)c;
    v->shape[2] = (int64_t)h;
    v->shape[3] = (int64_t)w;
}

static uint32_t p_count_valid_cache(const litenpu_session_t *sess)
{
    return litenpu_exec_core_shape_cache_valid_count(
        litenpu_exec_session_core(sess));
}

static int p_all_cache_unpinned(const litenpu_session_t *sess)
{
    return litenpu_exec_core_shape_cache_all_unpinned(
        litenpu_exec_session_core(sess)) ? P_TRUE : P_FALSE;
}

static int p_find_cache(litenpu_session_t *sess,
                        uint8_t is_output,
                        uint8_t dtype,
                        uint8_t layout,
                        litenpu_exec_core_shape_cache_view_t *out)
{
    const litenpu_exec_core_t *core = litenpu_exec_session_core(sess);
    uint32_t i;
    if (core == NULL || out == NULL) {
        return P_FALSE;
    }
    for (i = P_ZERO; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        litenpu_exec_core_shape_cache_view_t e;
        if (!litenpu_exec_core_shape_cache_peek(core, i, &e)) {
            continue;
        }
        if (e.valid && e.is_output == is_output && e.io_idx == P_ZERO &&
            e.dtype == dtype && e.layout == layout) {
            *out = e;
            return P_TRUE;
        }
    }
    return P_FALSE;
}

static int p_run_cache_probe(int argc, char **argv)
{
    const char *pkg_path = argv[2];
    const char *fp32_a_path = argv[3];
    const char *fp32_b_path = argv[4];
    const char *exp_a_path = argv[5];
    const char *exp_b_path = argv[6];
    uint32_t exp_in_storage = (uint32_t)strtoul(argv[7], NULL, 10);
    uint32_t exp_in_rows = (uint32_t)strtoul(argv[8], NULL, 10);
    uint32_t exp_in_ch = (uint32_t)strtoul(argv[9], NULL, 10);
    size_t pkg_len = (size_t)P_ZERO;
    size_t fp32_a_len = (size_t)P_ZERO;
    size_t fp32_b_len = (size_t)P_ZERO;
    size_t exp_a_len = (size_t)P_ZERO;
    size_t exp_b_len = (size_t)P_ZERO;
    uint8_t *pkg = NULL;
    uint8_t *fp32_a = NULL;
    uint8_t *fp32_b = NULL;
    uint8_t *exp_a = NULL;
    uint8_t *exp_b = NULL;
    uint8_t *out_buf = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_t *sess = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_rt_model_t *rt = NULL;
    ltr_io_cache_t io_cache;
    ltr_io_cache_t layout_cache;
    ltr_row_layout_t layout_cached;
    ltr_row_layout_t layout_raw;
    ltr_row_layout_t layout_sentinel;
    bool requires = false;
    uint32_t storage_b = P_ZERO;
    uint32_t rows = P_ZERO;
    uint32_t ch = P_ZERO;
    litenpu_tensor_view_t in_view;
    litenpu_tensor_view_t out_view;
    litenpu_run_stats_t stats;
    litenpu_exec_core_shape_cache_view_t cin;
    litenpu_exec_core_shape_cache_view_t cout;
    bool in_has_staging = false;
    uint64_t out_staging_id = 0ULL;
    uint64_t seq = P_U64_ZERO;
    litenpu_bo_t *bo = NULL;
    uint32_t c, h, w, oc, oh, ow;

    P_CHECK(argc == 10, "argc");
    pkg = p_read(pkg_path, &pkg_len);
    fp32_a = p_read(fp32_a_path, &fp32_a_len);
    fp32_b = p_read(fp32_b_path, &fp32_b_len);
    exp_a = p_read(exp_a_path, &exp_a_len);
    exp_b = p_read(exp_b_path, &exp_b_len);
    P_CHECK(pkg != NULL && fp32_a != NULL && fp32_b != NULL &&
            exp_a != NULL && exp_b != NULL, "read fixtures");
    out_buf = (uint8_t *)malloc(exp_a_len + (size_t)P_GUARD);
    P_CHECK(out_buf != NULL, "alloc out buf");

    P_CHECK(litenpu_open_uri(P_MOCK_URI, NULL, &dev) == LITENPU_OK && dev != NULL,
            "open mock");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    P_CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) == LITENPU_OK &&
            model != NULL, "load model");
    P_CHECK(litenpu_model_num_inputs(model) == P_ONE &&
            litenpu_model_num_outputs(model) == P_ONE, "io counts");
    P_CHECK(litenpu_model_get_input_info(model, P_ZERO, &in_info) == LITENPU_OK,
            "input info");
    P_CHECK(litenpu_model_get_output_info(model, P_ZERO, &out_info) == LITENPU_OK,
            "output info");
    P_CHECK(in_info.prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE,
            "prepack fixture expected");
    rt = litenpu_model_get_rt_model(model);
    P_CHECK(rt != NULL, "rt model");

    /* Cached prepack metadata matches approved geometry helper values. */
    memset(&io_cache, 0, sizeof(io_cache));
    P_CHECK(ltr_prepack_meta_cached(&in_info, &io_cache, &requires, &storage_b,
                                    &rows, &ch) == 0, "prepack meta cached call 1");
    P_CHECK(requires == true && storage_b == exp_in_storage &&
            rows == exp_in_rows && ch == exp_in_ch, "prepack meta values");
    P_CHECK(io_cache.prepack.storage_bytes == exp_in_storage &&
            io_cache.prepack.rows == exp_in_rows &&
            io_cache.prepack.channels == exp_in_ch, "prepack cache populated");
    storage_b = P_ZERO; rows = P_ZERO; ch = P_ZERO; requires = false;
    P_CHECK(ltr_prepack_meta_cached(&in_info, &io_cache, &requires, &storage_b,
                                    &rows, &ch) == 0, "prepack meta cached call 2");
    P_CHECK(requires == true && storage_b == exp_in_storage &&
            rows == exp_in_rows && ch == exp_in_ch, "prepack meta cache hit");
    {
        bool out_req = true;
        uint32_t out_storage = P_ZERO;
        P_CHECK(ltr_prepack_meta_cached(&out_info, &io_cache, &out_req,
                                        &out_storage, NULL, NULL) == 0 &&
                out_req == false && out_storage == out_info.byte_size,
                "non-prepack meta");
    }

    /* Cached row-layout resolver matches raw resolution and honors cache hits. */
    memset(&layout_cache, 0, sizeof(layout_cache));
    memset(&layout_cached, 0, sizeof(layout_cached));
    memset(&layout_raw, 0, sizeof(layout_raw));
    P_CHECK(ltr_resolve_row_layout_cached(rt, &out_info,
                                          (uint8_t)LP_BUF_OWNER_OUTPUT,
                                          &layout_cache, &layout_cached) == LITENPU_OK,
            "cached row layout call 1");
    P_CHECK(layout_cache.layout.resolved && layout_cached.resolved &&
            layout_cached.found, "row layout cache populated");
    P_CHECK(ltr_resolve_row_layout(rt, &out_info,
                                   (uint8_t)LP_BUF_OWNER_OUTPUT,
                                   &layout_raw) == LITENPU_OK,
            "raw row layout");
    P_CHECK(layout_cached.rows == layout_raw.rows &&
            layout_cached.row_bytes == layout_raw.row_bytes &&
            layout_cached.row_stride_bytes == layout_raw.row_stride_bytes &&
            layout_cached.layout_kind == layout_raw.layout_kind &&
            layout_cached.dtype == layout_raw.dtype, "row layout cache parity");
    memset(&layout_sentinel, 0, sizeof(layout_sentinel));
    layout_sentinel.rows = 7u;
    layout_sentinel.row_bytes = 5u;
    layout_sentinel.row_stride_bytes = 9u;
    layout_sentinel.layout_kind = 2u;
    layout_sentinel.dtype = 3u;
    layout_sentinel.found = true;
    layout_sentinel.resolved = true;
    layout_cache.layout = layout_sentinel;
    memset(&layout_cached, 0, sizeof(layout_cached));
    P_CHECK(ltr_resolve_row_layout_cached(rt, &out_info,
                                          (uint8_t)LP_BUF_OWNER_OUTPUT,
                                          &layout_cache, &layout_cached) == LITENPU_OK &&
            layout_cached.rows == 7u && layout_cached.row_bytes == 5u &&
            layout_cached.row_stride_bytes == 9u &&
            layout_cached.layout_kind == 2u && layout_cached.dtype == 3u,
            "row layout warm hit bypasses descriptor scan");

    /* Warm session path: repeated view geometry hits before full analysis. */
    litenpu_session_cfg_init_default(&scfg);
    scfg.enable_shape_cache = true;
    P_CHECK(litenpu_session_create(model, &scfg, &sess) == LITENPU_OK &&
            sess != NULL, "session create");
    P_CHECK(litenpu_exec_session_core(sess) != NULL, "session core handle");
    c = (uint32_t)in_info.shape[1];
    h = (uint32_t)in_info.shape[2];
    w = (uint32_t)in_info.shape[3];
    oc = (uint32_t)out_info.shape[1];
    oh = (uint32_t)out_info.shape[2];
    ow = (uint32_t)out_info.shape[3];
    p_view_4d(&in_view, fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, c, h, w);
    p_view_4d(&out_view, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, oc, oh, ow);
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_OK, "run A");
    P_CHECK(p_bytes_eq(out_buf, exp_a, exp_a_len) == P_TRUE, "run A exact");
    P_CHECK(p_count_valid_cache(sess) == P_TWO, "cache entries A");
    P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)LITENPU_DTYPE_FP32,
                         (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, &cin) == P_TRUE &&
            p_find_cache(sess, P_ONE, (uint8_t)LITENPU_DTYPE_FP32,
                         (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, &cout) == P_TRUE,
            "find cache entries");
    P_CHECK(cin.info_dtype == in_info.dtype &&
            cin.info_layout == in_info.layout &&
            cin.prepack_kind == in_info.prepack_kind &&
            cout.info_dtype == out_info.dtype &&
            cout.info_layout == out_info.layout &&
            cout.prepack_kind == out_info.prepack_kind,
            "cache prepack/info key fields");
    P_CHECK(cin.view_span_bytes > P_U64_ZERO &&
            cout.view_span_bytes > P_U64_ZERO, "cache view span");
    P_CHECK(p_all_cache_unpinned(sess) == P_TRUE, "unpinned after A");
    in_has_staging = cin.has_staging;
    out_staging_id = cout.staging_id;
    P_CHECK(!in_has_staging && cout.has_staging && out_staging_id != 0ULL,
            "fused prepack input needs no staging; output staging cached");
    seq = litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess));

    /* Same geometry, new data bindings: warm early cache hit, exact 0-ULP. */
    p_view_4d(&in_view, fp32_b, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, c, h, w);
    p_view_4d(&out_view, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, oc, oh, ow);
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_OK, "run B");
    P_CHECK(p_bytes_eq(out_buf, exp_b, exp_b_len) == P_TRUE, "run B exact");
    P_CHECK(p_count_valid_cache(sess) == P_TWO, "cache reuse B");
    P_CHECK(litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess)) == seq + (uint64_t)P_TWO,
            "warm cache seq increments");
    P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)LITENPU_DTYPE_FP32,
                         (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, &cin) == P_TRUE &&
            p_find_cache(sess, P_ONE, (uint8_t)LITENPU_DTYPE_FP32,
                         (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, &cout) == P_TRUE &&
            !cin.has_staging &&
            cout.has_staging && cout.staging_id == out_staging_id,
            "warm staging reuse");
    P_CHECK(p_all_cache_unpinned(sess) == P_TRUE, "unpinned after B");

    /* Dynamic BO binding changes are re-validated without full analysis. */
    seq = litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess));
    P_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 64u, &bo) == LITENPU_OK &&
            bo != NULL, "alloc probe BO");
    p_view_4d(&in_view, NULL, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, c, h, w);
    in_view.bo = bo;
    in_view.bo_offset = 1ULL;
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_ERR_ALIGNMENT,
            "cached binding alignment reject");
    in_view.bo_offset = 64ULL;
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_ERR_BOUNDS,
            "cached binding bounds reject");
    P_CHECK(litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess)) == seq && p_all_cache_unpinned(sess) == P_TRUE &&
            p_count_valid_cache(sess) == P_TWO,
            "binding rejects leave cache unpinned/unmodified");
    P_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free probe BO");
    bo = NULL;

    /* Shape/dtype/layout key invalidation: geometry change reuses cache. */
    p_view_4d(&in_view, fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, c, h, w);
    p_view_4d(&out_view, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, oc, oh, ow);
    in_view.shape[3] = (int64_t)w + 1;
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_ERR_BOUNDS,
            "changed shape miss rejects");
    P_CHECK(p_count_valid_cache(sess) == P_TWO &&
            p_all_cache_unpinned(sess) == P_TRUE, "shape reject cache state");

    seq = litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess));
    p_view_4d(&in_view, fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_NCHW, c, h, w);
    p_view_4d(&out_view, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, oc, oh, ow);
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_OK, "run layout change");
    P_CHECK(p_bytes_eq(out_buf, exp_a, exp_a_len) == P_TRUE, "layout run exact");
    P_CHECK(p_count_valid_cache(sess) == 3u, "layout change new entry");
    P_CHECK(litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess)) == seq + (uint64_t)P_TWO,
            "layout change seq");
    P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)LITENPU_DTYPE_FP32,
                         (uint8_t)LITENPU_IO_LAYOUT_NCHW, &cin) == P_TRUE,
            "new NCHW input entry");
    P_CHECK(p_all_cache_unpinned(sess) == P_TRUE, "unpinned after layout run");

    /* Returning to original LOGICAL view reuses original entry (no new slot). */
    p_view_4d(&in_view, fp32_b, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, c, h, w);
    p_view_4d(&out_view, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, oc, oh, ow);
    P_CHECK(litenpu_session_run(sess, &in_view, P_ONE, &out_view, P_ONE,
                                &stats) == LITENPU_OK, "run back logical");
    P_CHECK(p_bytes_eq(out_buf, exp_b, exp_b_len) == P_TRUE, "logical B exact");
    P_CHECK(p_count_valid_cache(sess) == 3u, "original entry reused");
    P_CHECK(p_all_cache_unpinned(sess) == P_TRUE, "unpinned final");

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(out_buf);
    free(pkg);
    free(fp32_a);
    free(fp32_b);
    free(exp_a);
    free(exp_b);
    printf("PASS P7A_ROW_PREPACK_CACHE\n");
    return P_OK;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        return P_FAIL;
    }
    if (strcmp(argv[1], "cache") == 0) {
        return p_run_cache_probe(argc, argv);
    }
    return P_FAIL;
}
"""


class TestRowPrepackMetadataCache(unittest.TestCase):
    probe: Path
    fixtures: dict

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        model = _build_model()
        comp = compile_onnx_to_package(model, hw_config=_HW)
        in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
        out_b = next(r for r in comp.io_bindings if int(r.direction) == 1)
        if int(in_b.prepack_kind) == 0:
            raise AssertionError("targeted cache fixture must exercise input prepack")
        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=_HW)
        rng = np.random.default_rng(7711)
        shape = (1, 3, 4, 4)
        outputs = []
        inputs = []
        for tag, seed in (("a", 0.0), ("b", 0.25)):
            fp32 = rng.uniform(-0.55, 0.55, size=shape).astype(np.float32)
            if tag == "b":
                fp32 = (fp32 * 0.75 + seed).astype(np.float32)
            q_nhwc = quantize_input_nchw_to_nhwc(
                fp32, float(in_b.scale), int(in_b.zp), int(in_b.dtype),
                nchw=True, ncl_3d=False,
            )
            raw = np.asarray(emu.run(q_nhwc.reshape(-1)), dtype=np.int8)
            out_c, out_h, out_w = int(out_b.shape1), int(out_b.shape2), int(out_b.shape3)
            q_nchw = raw.reshape(out_h, out_w, out_c).transpose(2, 0, 1).astype(np.int32)
            deq = ((q_nchw - int(out_b.zp)).astype(np.float32) *
                   np.float32(float(out_b.scale))).astype(np.float32)
            inputs.append(fp32)
            outputs.append(deq)
        pkg_path = _WORK_DIR / "model.pkg.bin"
        pkg_path.write_bytes(comp.pkg_bytes)
        files = {}
        for name, arr in (
            ("fp32_a", inputs[0]), ("fp32_b", inputs[1]),
            ("exp_a", outputs[0]), ("exp_b", outputs[1]),
        ):
            p = _WORK_DIR / f"{name}.bin"
            p.write_bytes(np.ascontiguousarray(arr).tobytes())
            files[name] = p
        rows = int(in_b.shape0) * int(in_b.shape2) * int(in_b.shape3)
        cls.fixtures = {
            "pkg": pkg_path,
            "in_storage": int(in_b.row_stride_bytes) * rows,
            "in_rows": rows,
            "in_ch": int(in_b.shape1),
            **files,
        }
        cls.probe = _compile_driver_harness(_WORK_DIR, _PROBE_C)

    def test_01_static_hot_paths_use_cached_metadata_helpers(self) -> None:
        runner_paths = sorted(
            (_REPO_ROOT / "driver" / "common").glob("litenpu_runner*.c")
        )
        runner_src = "\n".join(path.read_text(encoding="utf-8") for path in runner_paths)
        runner_hot_call_src = "\n".join(
            path.read_text(encoding="utf-8")
            for path in runner_paths
            if path.name != "litenpu_runner_rows.c"
        )
        exec_io_src = (
            _REPO_ROOT / "driver" / "common" / "litenpu_exec_io.c"
        ).read_text(encoding="utf-8")
        shape_cache_src = (
            _REPO_ROOT / "driver" / "common" / "litenpu_exec_shape_cache.c"
        ).read_text(encoding="utf-8")
        self.assertIn("ltr_resolve_row_layout_cached", runner_src)
        self.assertIn("ltr_prepack_meta_cached", runner_src)
        self.assertNotIn("ltr_resolve_row_layout(\n", runner_hot_call_src)
        self.assertIn("ltr_runner_input_info", exec_io_src)
        self.assertIn("ltr_runner_input_prepack_meta", exec_io_src)
        self.assertIn("sess_cache_key_matches(", shape_cache_src)
        acquire_fwd = exec_io_src.index("static int sess_acquire_io_spec(")
        acquire_start = exec_io_src.index("static int sess_acquire_io_spec(", acquire_fwd + 1)
        acquire = exec_io_src[acquire_start:]
        self.assertLess(
            acquire.index("litenpu_exec_shape_cache_try_lookup("),
            acquire.index("sess_analyze_view("),
            "warm shape-cache lookup must precede full view analysis",
        )

    def test_02_cached_row_prepack_and_view_analysis_metadata(self) -> None:
        f = self.fixtures
        args = [
            "cache",
            str(f["pkg"]),
            str(f["fp32_a"]),
            str(f["fp32_b"]),
            str(f["exp_a"]),
            str(f["exp_b"]),
            str(f["in_storage"]),
            str(f["in_rows"]),
            str(f["in_ch"]),
        ]
        proc = subprocess.run(
            [str(self.probe), *args],
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"cache probe failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("PASS P7A_ROW_PREPACK_CACHE", proc.stdout)


if __name__ == "__main__":
    unittest.main()
