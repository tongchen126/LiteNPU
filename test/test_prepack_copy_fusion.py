#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 7b host prepack/copy fusion and bulk copy regression tests.

Covers:
  * freestanding aligned word/chunk `litenpu_drv_memcpy`/`memzero`/`memset`
    helpers across odd offsets/sizes and in-place overlap directions;
  * odd-alignment row prepack overlap parity for `litenpu_drv_prepack_rows_u8`
    and `lp_layout_prepack_rows_u8`;
  * `lp_layout_prepack_view_u8` logical NCHW->NHWC + FP32 quantization + pad
    byte fill parity against the Python prepack contract, including odd
    source/destination alignment;
  * session v6 input-prepack fusion into workspace (staging buffer remains
    untouched, one single workspace placement copy pass, 0-ULP for FP32
    LOGICAL sync/warm/async/batch and RAW logical paths);
  * native prepacked-storage caller BO direct path (RAW storage-sized BO
    view validated against V6IoRecord metadata, 0-ULP, zero input copy passes
    and one direct input binding; bo_offset subview; warm/async repeats);
  * negative native/RAW-BO shape/dtype/stride/alignment/size rejects and
    explicit LOGICAL/RAW logical behavior preservation.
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
    io_binding_storage_bytes,
    prepack_io_bytes,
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
_WORK_DIR = Path(get_build_dir("fix_logs", "test_prepack_copy_fusion"))
_HW = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=0)
_SHAPE = (1, 3, 4, 4)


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
    src = work / "prepack_copy_probe.c"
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
    out = work / "prepack_copy_probe"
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
#include "litenpu_layout.h"
#include "litenpu_internal.h"

#define P_OK      0
#define P_FAIL    1
#define P_TRUE    1
#define P_FALSE   0
#define P_ZERO    0u
#define P_ONE     1u
#define P_TWO     2u
#define P_THREE   3u
#define P_FOUR    4u
#define P_GUARD   64u
#define P_PAD_SENTINEL 0xA5u
#define P_ARGC    22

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

static void p_view_flat(litenpu_tensor_view_t *v, void *data, uint8_t dtype,
                        uint8_t layout, uint32_t bytes)
{
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = dtype;
    v->layout = layout;
    v->ndim = P_ONE;
    v->shape[0] = (int64_t)bytes;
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
        if (e.valid && e.is_output == is_output &&
            e.dtype == dtype && e.layout == layout) {
            *out = e;
            return P_TRUE;
        }
    }
    return P_FALSE;
}

static int p_all_bytes(const uint8_t *buf, size_t n, uint8_t value)
{
    size_t i;
    for (i = (size_t)P_ZERO; i < n; ++i) {
        if (buf[i] != value) {
            return P_FALSE;
        }
    }
    return P_TRUE;
}

/* Instrumented Mock Backend Wrapper: Records mem_sync64 Ranges -------------------------------- */

extern const litenpu_backend_ops_t *litenpu_backend_mock_ops(void);

#define P_SYNC_EV_CAP 128u

typedef struct {
    void    *host;
    uint64_t size;
    uint32_t dir;
} p_sync_ev_t;

typedef struct {
    void *inner_bctx;
    uint32_t sync_calls;
    uint32_t ev_count;
    p_sync_ev_t ev[P_SYNC_EV_CAP];
} p_swrap_t;

static const litenpu_backend_ops_t *g_swrap_inner = NULL;

static uint32_t p_swrap_num_cores(void *bctx)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    return g_swrap_inner->get_num_cores(w->inner_bctx);
}

static int p_swrap_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    return g_swrap_inner->get_core_topology(w->inner_bctx, core_id, out);
}

static uint32_t p_swrap_reg_read(void *bctx, uint32_t core_id, uint32_t reg)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    return g_swrap_inner->reg_read32(w->inner_bctx, core_id, reg);
}

static void p_swrap_reg_write(void *bctx, uint32_t core_id, uint32_t reg, uint32_t val)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    g_swrap_inner->reg_write32(w->inner_bctx, core_id, reg, val);
}

static int p_swrap_alloc64(void *bctx, uint64_t size, uint64_t align,
                           litenpu_dev_addr_t *addr_out, void **host_out)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    return g_swrap_inner->mem_alloc64(w->inner_bctx, size, align, addr_out, host_out);
}

static void p_swrap_free64(void *bctx, litenpu_dev_addr_t addr, void *host, uint64_t size)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    g_swrap_inner->mem_free64(w->inner_bctx, addr, host, size);
}

static int p_swrap_sync(void *bctx, litenpu_dev_addr_t addr, void *host,
                        uint64_t size, uint32_t dir)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    w->sync_calls += 1u;
    if (w->ev_count < P_SYNC_EV_CAP) {
        w->ev[w->ev_count].host = host;
        w->ev[w->ev_count].size = size;
        w->ev[w->ev_count].dir  = dir;
        w->ev_count += 1u;
    }
    return g_swrap_inner->mem_sync64(w->inner_bctx, addr, host, size, dir);
}

static uint64_t p_swrap_now_us(void *bctx)
{
    p_swrap_t *w = (p_swrap_t *)bctx;
    return g_swrap_inner->now_us(w->inner_bctx);
}

static const litenpu_backend_ops_t g_swrap_ops = {
    "p7b_sync_wrap_mock",
    NULL,
    NULL,
    p_swrap_num_cores,
    p_swrap_topology,
    p_swrap_reg_read,
    p_swrap_reg_write,
    p_swrap_alloc64,
    p_swrap_free64,
    p_swrap_sync,
    NULL,
    p_swrap_now_us
};

static int p_open_swrap_dev(litenpu_device_t **dev_out, p_swrap_t *w,
                            const char *uri)
{
    litenpu_device_cfg_t cfg;
    void *inner = NULL;
    int rc;

    memset(w, P_ZERO, sizeof(*w));
    *dev_out = NULL;
    g_swrap_inner = litenpu_backend_mock_ops();
    rc = g_swrap_inner->open(uri, NULL, &inner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    w->inner_bctx = inner;
    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = false;
    rc = litenpu_open_with_backend(&g_swrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_swrap_inner->close(inner);
    }
    return rc;
}

static void p_close_swrap_dev(litenpu_device_t *dev, p_swrap_t *w)
{
    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (w->inner_bctx != NULL) {
        g_swrap_inner->close(w->inner_bctx);
        w->inner_bctx = NULL;
    }
}

static uint32_t p_swrap_host_to_dev_events(const p_swrap_t *w, void *host,
                                           uint64_t expect_size,
                                           uint32_t *bad_size)
{
    uint32_t i;
    uint32_t hits = P_ZERO;

    if (bad_size != NULL) {
        *bad_size = P_ZERO;
    }
    for (i = P_ZERO; i < w->ev_count; ++i) {
        if (w->ev[i].host != host || (w->ev[i].dir & LITENPU_SYNC_TO_DEV) == 0u) {
            continue;
        }
        if (w->ev[i].size == expect_size) {
            hits += 1u;
        } else if (bad_size != NULL) {
            *bad_size += 1u;
        }
    }
    return hits;
}

static int p_helpers_cases(void)
{
    uint8_t src[160];
    uint8_t dst[160];
    uint8_t ref[160];
    uint32_t off;
    uint32_t len;

    for (off = P_ZERO; off < P_FOUR * P_FOUR; ++off) {
        for (len = P_ZERO; len < (uint32_t)(sizeof(src) - off - P_GUARD); ++len) {
            size_t i;
            for (i = (size_t)P_ZERO; i < sizeof(src); ++i) {
                src[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
            }
            memset(dst, 0x5Au, sizeof(dst));
            memset(ref, 0x5Au, sizeof(ref));
            if (len > (uint32_t)P_ZERO) {
                memcpy(ref + off, src + 11u, (size_t)len);
            }
            litenpu_drv_memcpy(dst + off, src + 11u, (size_t)len);
            if (!p_bytes_eq(dst, ref, sizeof(dst))) {
                fprintf(stderr, "FAIL memcpy off=%u len=%u\n",
                        (unsigned)off, (unsigned)len);
                return P_FAIL;
            }
        }
    }
    memset(dst, 0xFF, sizeof(dst));
    litenpu_drv_memzero(dst + 3u, sizeof(dst) - 3u);
    if (!p_bytes_eq(dst, dst, sizeof(dst)) ||
        !p_all_bytes(dst + 3u, sizeof(dst) - 3u, 0u) ||
        dst[2] != 0xFFu) {
        return P_FAIL;
    }
    memset(dst, 0xFF, sizeof(dst));
    litenpu_drv_memset(dst + 5u, 0x3Cu, 101u);
    {
        uint32_t k;
        if (dst[4] != 0xFFu || dst[5u + 101u] != 0xFFu) {
            return P_FAIL;
        }
        for (k = P_ZERO; k < 101u; ++k) {
            if (dst[5u + k] != 0x3Cu) {
                return P_FAIL;
            }
        }
    }
    /* Overlap directions preserve memmove semantics. */
    for (off = P_ZERO; off < sizeof(src); ++off) {
        src[off] = (uint8_t)((off * 17u + 3u) & 0xFFu);
    }
    memcpy(ref, src, sizeof(src));
    memmove(ref + 7u, ref + 2u, 70u);
    litenpu_drv_memcpy(src + 7u, src + 2u, 70u);
    if (!p_bytes_eq(src, ref, sizeof(src))) {
        return P_FAIL;
    }
    for (off = P_ZERO; off < sizeof(src); ++off) {
        src[off] = (uint8_t)((off * 13u + 11u) & 0xFFu);
    }
    memcpy(ref, src, sizeof(src));
    memmove(ref + 1u, ref + 9u, 80u);
    litenpu_drv_memcpy(src + 1u, src + 9u, 80u);
    if (!p_bytes_eq(src, ref, sizeof(src))) {
        return P_FAIL;
    }
    return P_OK;
}

static int p_prepack_overlap_cases(void)
{
    static const struct {
        uint32_t rows;
        uint32_t lc;
        uint32_t rs;
    } cases[] = {
        { 4u, 3u, 16u },
        { 7u, 5u, 12u },
        { 5u, 1u, 8u },
        { 3u, 7u, 9u },
    };
    static const int shifts[] = { -33, -17, -5, -1, 0, 1, 5, 17, 33 };
    uint8_t buf[512];
    uint8_t ref[512];
    const uint32_t dst_off = 9u;
    uint32_t ci;
    uint32_t si;

    for (ci = P_ZERO; ci < (uint32_t)(sizeof(cases) / sizeof(cases[P_ZERO])); ++ci) {
        uint32_t rows = cases[ci].rows;
        uint32_t lc = cases[ci].lc;
        uint32_t rs = cases[ci].rs;
        for (si = P_ZERO; si < (uint32_t)(sizeof(shifts) / sizeof(shifts[P_ZERO])); ++si) {
            int src_off = (int)dst_off + shifts[si];
            uint32_t i, r, k;
            if (src_off < 0) {
                continue;
            }
            memset(buf, 0x77, sizeof(buf));
            for (i = P_ZERO; i < rows * lc; ++i) {
                buf[(size_t)src_off + i] = (uint8_t)((i * 23u + 5u) & 0xFFu);
            }
            memcpy(ref, buf + (size_t)src_off, (size_t)(rows * lc));
            litenpu_drv_prepack_rows_u8(buf + (size_t)src_off, buf + dst_off,
                                        rows, lc, rs, (uint8_t)0xFC);
            for (r = P_ZERO; r < rows; ++r) {
                for (k = P_ZERO; k < lc; ++k) {
                    if (buf[dst_off + (size_t)r * rs + k] != ref[(size_t)r * lc + k]) {
                        fprintf(stderr, "FAIL prepack overlap case=%u shift=%d\n",
                                (unsigned)ci, shifts[si]);
                        return P_FAIL;
                    }
                }
                for (k = lc; k < rs; ++k) {
                    if (buf[dst_off + (size_t)r * rs + k] != 0xFCu) {
                        return P_FAIL;
                    }
                }
            }
        }
    }
    return P_OK;
}

static int p_run_case(int argc, char **argv)
{
    const char *pkg_path;
    const char *fp32_a_path;
    const char *fp32_b_path;
    const char *qlog_a_path;
    const char *qlog_b_path;
    const char *pre_a_path;
    const char *pre_b_path;
    const char *exp_f32_a_path;
    const char *exp_f32_b_path;
    const char *exp_qnchw_a_path;
    const char *exp_qnchw_b_path;
    uint32_t exp_storage_b;
    uint32_t exp_rows;
    uint32_t exp_ch;
    uint32_t exp_in_c, exp_in_h, exp_in_w;
    uint32_t exp_out_c, exp_out_h, exp_out_w;
    uint32_t exp_out_b;
    uint32_t exp_dtype;
    size_t pkg_len, fp32_a_len, fp32_b_len, qlog_a_len, qlog_b_len;
    size_t pre_a_len, pre_b_len, exp_f32_a_len, exp_f32_b_len;
    size_t exp_qnchw_a_len, exp_qnchw_b_len;
    uint8_t *pkg, *fp32_a, *fp32_b, *qlog_a, *qlog_b;
    uint8_t *pre_a, *pre_b, *exp_f32_a, *exp_f32_b, *exp_qnchw_a, *exp_qnchw_b;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t cs;
    litenpu_exec_core_shape_cache_view_t cin;
    litenpu_runner_t *runner = NULL;
    uint8_t *out_buf = NULL;
    uint32_t logical_b;
    int rc;

    (void)argc;
    pkg_path = argv[1];
    fp32_a_path = argv[2];
    fp32_b_path = argv[3];
    qlog_a_path = argv[4];
    qlog_b_path = argv[5];
    pre_a_path = argv[6];
    pre_b_path = argv[7];
    exp_f32_a_path = argv[8];
    exp_f32_b_path = argv[9];
    exp_qnchw_a_path = argv[10];
    exp_qnchw_b_path = argv[11];
    exp_storage_b = (uint32_t)strtoul(argv[12], NULL, 10);
    exp_rows = (uint32_t)strtoul(argv[13], NULL, 10);
    exp_ch = (uint32_t)strtoul(argv[14], NULL, 10);
    exp_in_c = (uint32_t)strtoul(argv[15], NULL, 10);
    exp_in_h = (uint32_t)strtoul(argv[16], NULL, 10);
    exp_in_w = (uint32_t)strtoul(argv[17], NULL, 10);
    exp_out_c = (uint32_t)strtoul(argv[18], NULL, 10);
    exp_out_h = (uint32_t)strtoul(argv[19], NULL, 10);
    exp_out_w = (uint32_t)strtoul(argv[20], NULL, 10);
    exp_out_b = (uint32_t)strtoul(argv[21], NULL, 10);

    pkg = p_read(pkg_path, &pkg_len);
    fp32_a = p_read(fp32_a_path, &fp32_a_len);
    fp32_b = p_read(fp32_b_path, &fp32_b_len);
    qlog_a = p_read(qlog_a_path, &qlog_a_len);
    qlog_b = p_read(qlog_b_path, &qlog_b_len);
    pre_a = p_read(pre_a_path, &pre_a_len);
    pre_b = p_read(pre_b_path, &pre_b_len);
    exp_f32_a = p_read(exp_f32_a_path, &exp_f32_a_len);
    exp_f32_b = p_read(exp_f32_b_path, &exp_f32_b_len);
    exp_qnchw_a = p_read(exp_qnchw_a_path, &exp_qnchw_a_len);
    exp_qnchw_b = p_read(exp_qnchw_b_path, &exp_qnchw_b_len);
    P_CHECK(pkg && fp32_a && fp32_b && qlog_a && qlog_b && pre_a && pre_b &&
            exp_f32_a && exp_f32_b && exp_qnchw_a && exp_qnchw_b, "read fixtures");
    P_CHECK(pre_a_len == (size_t)exp_storage_b &&
            pre_b_len == (size_t)exp_storage_b, "prepacked fixture length");

    P_CHECK(p_helpers_cases() == P_OK, "bulk helper cases");
    P_CHECK(p_prepack_overlap_cases() == P_OK, "prepack overlap cases");

    P_CHECK(litenpu_open_uri("mock://?features=0xf&onchip_kb=0", NULL, &dev) == LITENPU_OK &&
            dev != NULL, "open mock");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    P_CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) == LITENPU_OK &&
            model != NULL, "load model");
    P_CHECK(litenpu_model_get_input_info(model, P_ZERO, &in_info) == LITENPU_OK &&
            litenpu_model_get_output_info(model, P_ZERO, &out_info) == LITENPU_OK,
            "model io info");
    P_CHECK(in_info.prepack_kind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC &&
            in_info.row_stride_bytes == exp_storage_b / exp_rows &&
            in_info.byte_size == exp_rows * exp_ch, "prepack metadata");
    logical_b = in_info.byte_size;
    exp_dtype = in_info.dtype;
    P_CHECK((uint32_t)in_info.shape[1] == exp_in_c &&
            (uint32_t)in_info.shape[2] == exp_in_h &&
            (uint32_t)in_info.shape[3] == exp_in_w, "input shape metadata");
    P_CHECK((uint32_t)out_info.shape[1] == exp_out_c &&
            (uint32_t)out_info.shape[2] == exp_out_h &&
            (uint32_t)out_info.shape[3] == exp_out_w &&
            out_info.byte_size == exp_out_b, "output shape metadata");

    /* Direct primitive parity: INT8 logical NONE + pad fill, odd alignment. */
    {
        uint8_t *dst = (uint8_t *)malloc(pre_a_len + (size_t)P_GUARD);
        lp_prepack_view_t pv;
        P_CHECK(dst != NULL, "alloc primitive dst");
        memset(dst, 0x5Au, pre_a_len + (size_t)P_GUARD);
        memset(&pv, 0, sizeof(pv));
        pv.shape = NULL;
        pv.byte_strides = NULL;
        pv.rows = exp_rows;
        pv.channels = exp_ch;
        pv.row_stride_bytes = in_info.row_stride_bytes;
        pv.src_elem_bytes = 1u;
        pv.ndim = P_ONE;
        pv.prepack_kind = in_info.prepack_kind;
        pv.dst_dtype = in_info.dtype;
        pv.pad_value = in_info.prepack_pad_value;
        pv.layout_xform = (uint8_t)LP_LAYOUT_XFORM_NONE;
        pv.needs_quant = 0u;
        pv.is_contiguous = 1u;
        P_CHECK(lp_layout_prepack_view_u8(&pv, qlog_a, dst + 1u,
                                          (uint64_t)(pre_a_len + 1u)) == LITENPU_OK,
                "prepack view NONE");
        P_CHECK(p_bytes_eq(dst + 1u, pre_a, pre_a_len), "prepack view NONE parity");
        P_CHECK(dst[0] == 0x5Au && dst[1u + pre_a_len] == 0x5Au, "prepack view guards");
        free(dst);
    }
    {
        uint8_t *dst = (uint8_t *)malloc(pre_a_len + (size_t)P_GUARD);
        lp_prepack_view_t pv;
        int64_t shape[4] = { 1, (int64_t)exp_in_c, (int64_t)exp_in_h, (int64_t)exp_in_w };
        int64_t strides[4] = { 0, 0, 0, 0 };
        float scale = in_info.scale;
        int32_t zp = (int32_t)in_info.zp;
        P_CHECK(dst != NULL, "alloc xform dst");
        memset(dst, 0x5Au, pre_a_len + (size_t)P_GUARD);
        memset(&pv, 0, sizeof(pv));
        pv.shape = shape;
        pv.byte_strides = strides;
        pv.rows = exp_rows;
        pv.channels = exp_ch;
        pv.row_stride_bytes = in_info.row_stride_bytes;
        pv.src_elem_bytes = 4u;
        pv.ndim = P_FOUR;
        pv.prepack_kind = in_info.prepack_kind;
        pv.dst_dtype = in_info.dtype;
        pv.pad_value = in_info.prepack_pad_value;
        pv.layout_xform = (uint8_t)LP_LAYOUT_XFORM_NCHW_NHWC;
        pv.needs_quant = 1u;
        pv.is_contiguous = 0u;
        pv.scale = scale;
        pv.zero_point = zp;
        P_CHECK(lp_layout_prepack_view_u8(&pv, fp32_a, dst + 3u,
                                          (uint64_t)(pre_a_len + 3u)) == LITENPU_OK,
                "prepack view xform+quant");
        P_CHECK(p_bytes_eq(dst + 3u, pre_a, pre_a_len),
                "prepack view xform+quant parity");
        P_CHECK(dst[2] == 0x5Au && dst[3u + pre_a_len] == 0x5Au,
                "prepack view xform guards");
        pv.ndim = P_THREE;
        P_CHECK(lp_layout_prepack_view_u8(&pv, fp32_a, dst + 3u,
                                          (uint64_t)(pre_a_len + 3u)) ==
                LITENPU_ERR_INVALID_ARG, "prepack NCHW rank reject");
        pv.layout_xform = (uint8_t)LP_LAYOUT_XFORM_NCL_NLC;
        pv.ndim = P_TWO;
        shape[0] = 1;
        shape[1] = (int64_t)exp_ch;
        shape[2] = (int64_t)exp_rows;
        P_CHECK(lp_layout_prepack_view_u8(&pv, fp32_a, dst + 3u,
                                          (uint64_t)(pre_a_len + 3u)) ==
                LITENPU_ERR_INVALID_ARG, "prepack NCL rank reject");
        free(dst);
    }

    litenpu_session_cfg_init_default(&scfg);
    scfg.enable_shape_cache = true;
    P_CHECK(litenpu_session_create(model, &scfg, &sess) == LITENPU_OK && sess != NULL,
            "session create");
    runner = litenpu_exec_core_runner(litenpu_exec_session_core(sess));
    P_CHECK(runner != NULL, "session core runner");
    out_buf = (uint8_t *)malloc((size_t)exp_f32_a_len + (size_t)P_GUARD);
    P_CHECK(out_buf != NULL, "alloc output");

    /* 1. Session FP32 LOGICAL sync fused prepack: staging untouched, one workspace pass. */
    p_view_4d(&inv, fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_in_c, exp_in_h, exp_in_w);
    p_view_4d(&outv, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_out_c, exp_out_h, exp_out_w);
    memset(out_buf, 0x5Au, (size_t)exp_f32_a_len + (size_t)P_GUARD);
    rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
    P_CHECK(rc == LITENPU_OK, "sync fp32 logical run");
    P_CHECK(p_bytes_eq(out_buf, exp_f32_a, exp_f32_a_len), "sync fp32 logical 0-ULP");
    P_CHECK(p_all_bytes(out_buf + exp_f32_a_len, (size_t)P_GUARD, 0x5Au),
            "sync fp32 logical guard");
    P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)LITENPU_DTYPE_FP32,
                         (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, &cin) &&
            !cin.has_staging && cin.staging_bytes ==
            (size_t)P_ZERO, "fused prepack acquires no staging buffer");
    litenpu_runner_reset_io_copy_stats(runner);
    p_view_4d(&inv, fp32_b, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_in_c, exp_in_h, exp_in_w);
    memset(out_buf, 0x5Au, (size_t)exp_f32_b_len + (size_t)P_GUARD);
    rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
    P_CHECK(rc == LITENPU_OK, "sync fp32 logical warm");
    P_CHECK(p_bytes_eq(out_buf, exp_f32_b, exp_f32_b_len), "sync fp32 logical B 0-ULP");
    litenpu_runner_get_io_copy_stats(runner, &cs);
    P_CHECK(cs.input_copy_pass_count == 1ULL &&
            cs.input_copy_bytes == (uint64_t)exp_storage_b &&
            cs.direct_input_binding_count == 0ULL, "sync fused copy counters");

    /* Legacy non-fused prepack path still allocates/uses staging when fusion is ineligible. */
    {
        litenpu_exec_core_test_legacy_prepare_result_t legacy;
        uint8_t *legacy_copy = (uint8_t *)malloc(pre_a_len);
        P_CHECK(legacy_copy != NULL, "alloc legacy staging copy");
        p_view_4d(&inv, fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_in_c, exp_in_h, exp_in_w);
        memset(&legacy, 0, sizeof(legacy));
        rc = litenpu_exec_core_test_prepare_legacy_input(
            sess, P_ZERO, &inv, legacy_copy, pre_a_len, &legacy);
        P_CHECK(rc == LITENPU_OK, "legacy non-fused prepack prepare");
        P_CHECK(legacy.has_staging && legacy.staging_id != 0ULL &&
                legacy.staging_bytes >= (size_t)exp_storage_b &&
                legacy.prepack_flags == P_ZERO &&
                legacy.run_uses_staging &&
                legacy.run_byte_size == exp_storage_b &&
                legacy.copied_bytes == pre_a_len &&
                !legacy.copy_truncated,
                "legacy prepack retains staging fallback");
        P_CHECK(p_bytes_eq(legacy_copy, pre_a, pre_a_len),
                "legacy prepack staging contents");
        P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)LITENPU_DTYPE_FP32,
                             (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, &cin) &&
                cin.has_staging &&
                cin.staging_id == legacy.staging_id &&
                cin.staging_bytes >= (size_t)exp_storage_b,
                "legacy prepack staging cached in entry");
        free(legacy_copy);
    }

    /* 2. Session RAW logical sync fused prepack, INT8 output NCHW. */
    p_view_flat(&inv, qlog_a, (uint8_t)exp_dtype,
                (uint8_t)LITENPU_IO_LAYOUT_RAW, logical_b);
    p_view_4d(&outv, out_buf, (uint8_t)exp_dtype,
              (uint8_t)LITENPU_IO_LAYOUT_NCHW, exp_out_c, exp_out_h, exp_out_w);
    memset(out_buf, 0x5Au, (size_t)exp_qnchw_a_len + (size_t)P_GUARD);
    litenpu_runner_reset_io_copy_stats(runner);
    rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
    P_CHECK(rc == LITENPU_OK, "sync raw logical run");
    P_CHECK(p_bytes_eq(out_buf, exp_qnchw_a, exp_qnchw_a_len),
            "sync raw logical 0-ULP");
    litenpu_runner_get_io_copy_stats(runner, &cs);
    P_CHECK(cs.input_copy_pass_count == 1ULL &&
            cs.input_copy_bytes == (uint64_t)exp_storage_b,
            "sync raw logical fused counters");
    P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)exp_dtype,
                         (uint8_t)LITENPU_IO_LAYOUT_RAW, &cin) &&
            !cin.has_staging &&
            cin.staging_bytes == (size_t)P_ZERO,
            "raw logical fused path acquires no staging");
    p_view_flat(&inv, qlog_b, (uint8_t)exp_dtype,
                (uint8_t)LITENPU_IO_LAYOUT_RAW, logical_b);
    memset(out_buf, 0x5Au, (size_t)exp_qnchw_b_len + (size_t)P_GUARD);
    litenpu_runner_reset_io_copy_stats(runner);
    rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
    P_CHECK(rc == LITENPU_OK, "sync raw logical warm run");
    P_CHECK(p_bytes_eq(out_buf, exp_qnchw_b, exp_qnchw_b_len),
            "sync raw logical warm 0-ULP");
    litenpu_runner_get_io_copy_stats(runner, &cs);
    P_CHECK(cs.input_copy_pass_count == 1ULL &&
            cs.input_copy_bytes == (uint64_t)exp_storage_b,
            "sync raw logical warm fused counters");

    /* 3. Async FP32 LOGICAL fused prepack. */
    {
        litenpu_async_handle_t ah;
        p_view_4d(&inv, fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_in_c, exp_in_h, exp_in_w);
        p_view_4d(&outv, out_buf, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_out_c, exp_out_h, exp_out_w);
        memset(out_buf, 0x5Au, (size_t)exp_f32_a_len + (size_t)P_GUARD);
        litenpu_runner_reset_io_copy_stats(runner);
        rc = litenpu_session_run_async(sess, &inv, P_ONE, &outv, P_ONE, &ah);
        if (rc == LITENPU_OK) {
            rc = litenpu_session_wait(sess, ah, 5000u, &stats);
        }
        P_CHECK(rc == LITENPU_OK, "async fp32 logical");
        P_CHECK(p_bytes_eq(out_buf, exp_f32_a, exp_f32_a_len), "async fp32 0-ULP");
        litenpu_runner_get_io_copy_stats(runner, &cs);
        P_CHECK(cs.input_copy_pass_count == 1ULL &&
                cs.input_copy_bytes == (uint64_t)exp_storage_b,
                "async fused copy counters");
        P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)exp_dtype,
                             (uint8_t)LITENPU_IO_LAYOUT_RAW, &cin) &&
                !cin.has_staging && cin.staging_bytes == (size_t)P_ZERO,
                "async fused acquires no staging");
    }

    /* 4. Batch (2 items) FP32 LOGICAL fused prepack. */
    {
        litenpu_tensor_view_t ins[2];
        litenpu_tensor_view_t outs[2];
        litenpu_batch_item_t items[2];
        uint8_t *out2 = (uint8_t *)malloc(exp_f32_a_len + (size_t)P_GUARD);
        P_CHECK(out2 != NULL, "alloc batch out");
        p_view_4d(&ins[0], fp32_a, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_in_c, exp_in_h, exp_in_w);
        p_view_4d(&ins[1], fp32_b, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_in_c, exp_in_h, exp_in_w);
        p_view_4d(&outs[0], out_buf, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_out_c, exp_out_h, exp_out_w);
        p_view_4d(&outs[1], out2, (uint8_t)LITENPU_DTYPE_FP32,
                  (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_out_c, exp_out_h, exp_out_w);
        memset(out_buf, 0x5Au, exp_f32_a_len + (size_t)P_GUARD);
        memset(out2, 0x5Au, exp_f32_a_len + (size_t)P_GUARD);
        items[0].inputs = &ins[0]; items[0].num_in = P_ONE;
        items[0].outputs = &outs[0]; items[0].num_out = P_ONE;
        items[1].inputs = &ins[1]; items[1].num_in = P_ONE;
        items[1].outputs = &outs[1]; items[1].num_out = P_ONE;
        litenpu_runner_reset_io_copy_stats(runner);
        rc = litenpu_session_run_batch(sess, items, P_TWO, P_ZERO, &stats);
        P_CHECK(rc == LITENPU_OK, "batch fp32 logical");
        P_CHECK(p_bytes_eq(out_buf, exp_f32_a, exp_f32_a_len) &&
                p_bytes_eq(out2, exp_f32_b, exp_f32_b_len), "batch fp32 0-ULP");
        litenpu_runner_get_io_copy_stats(runner, &cs);
        P_CHECK(cs.input_copy_pass_count == 2ULL &&
                cs.input_copy_bytes == 2ULL * (uint64_t)exp_storage_b,
                "batch fused copy counters");
        P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)exp_dtype,
                             (uint8_t)LITENPU_IO_LAYOUT_RAW, &cin) &&
                !cin.has_staging && cin.staging_bytes == (size_t)P_ZERO,
                "batch fused acquires no staging");
        free(out2);
    }

    /* 5. Native prepacked caller BO direct path (zero copy, 0-ULP). */
    {
        uint32_t bo_sz = exp_storage_b + 128u;
        litenpu_bo_t *bo = NULL;
        uint8_t *bo_host;
        p_view_4d(&outv, out_buf, (uint8_t)exp_dtype,
                  (uint8_t)LITENPU_IO_LAYOUT_NCHW, exp_out_c, exp_out_h, exp_out_w);

        P_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)bo_sz, &bo) ==
                LITENPU_OK && bo != NULL, "alloc native BO");
        bo_host = (uint8_t *)litenpu_bo_host_ptr(bo);
        P_CHECK(bo_host != NULL, "native BO host ptr");
        memcpy(bo_host, pre_a, pre_a_len);
        p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                    (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
        inv.bo = bo;
        inv.bo_offset = 0ULL;
        memset(out_buf, 0x5Au, (size_t)exp_qnchw_a_len + (size_t)P_GUARD);
        litenpu_runner_reset_io_copy_stats(runner);
        rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
        P_CHECK(rc == LITENPU_OK, "native BO sync run");
        P_CHECK(p_bytes_eq(out_buf, exp_qnchw_a, exp_qnchw_a_len),
                "native BO sync 0-ULP");
        litenpu_runner_get_io_copy_stats(runner, &cs);
        P_CHECK(cs.direct_input_binding_count == 1ULL &&
                cs.input_copy_pass_count == 0ULL &&
                cs.input_copy_bytes == 0ULL, "native BO direct zero-copy counters");
        P_CHECK(litenpu_bo_pin_count(bo) == 0u, "native BO sync unpinned");

        /* Warm repeat with variant B stays direct and exact. */
        memcpy(bo_host, pre_b, pre_b_len);
        memset(out_buf, 0x5Au, (size_t)exp_qnchw_b_len + (size_t)P_GUARD);
        litenpu_runner_reset_io_copy_stats(runner);
        rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
        P_CHECK(rc == LITENPU_OK, "native BO sync warm");
        P_CHECK(p_bytes_eq(out_buf, exp_qnchw_b, exp_qnchw_b_len),
                "native BO warm 0-ULP");
        litenpu_runner_get_io_copy_stats(runner, &cs);
        P_CHECK(cs.direct_input_binding_count == 1ULL &&
                cs.input_copy_pass_count == 0ULL &&
                cs.input_copy_bytes == 0ULL, "native BO warm zero-copy counters");
        {
            const litenpu_exec_core_t *core = litenpu_exec_session_core(sess);
            int found = P_FALSE;
            uint32_t ci;
            memset(&cin, 0, sizeof(cin));
            for (ci = P_ZERO; ci < LITENPU_SESSION_SHAPE_CACHE; ++ci) {
                litenpu_exec_core_shape_cache_view_t ce;
                if (!litenpu_exec_core_shape_cache_peek(core, ci, &ce)) {
                    continue;
                }
                if (ce.valid && ce.is_output == P_ZERO &&
                    ce.dtype == (uint8_t)exp_dtype &&
                    ce.layout == (uint8_t)LITENPU_IO_LAYOUT_RAW &&
                    ce.view_span_bytes == (uint64_t)exp_storage_b) {
                    cin = ce;
                    found = P_TRUE;
                    break;
                }
            }
            P_CHECK(found == P_TRUE, "native BO cache entry found");
        }
        P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)exp_dtype,
                             (uint8_t)LITENPU_IO_LAYOUT_RAW, &cin) &&
                !cin.has_staging &&
                cin.staging_bytes == (size_t)P_ZERO,
                "native BO path needs no input staging");
        P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)exp_dtype,
                             (uint8_t)LITENPU_IO_LAYOUT_RAW, &cin),
                "native BO cache find");
        /* Async native BO direct. */
        {
            litenpu_async_handle_t ah;
            memcpy(bo_host, pre_a, pre_a_len);
            memset(out_buf, 0x5Au, (size_t)exp_qnchw_a_len + (size_t)P_GUARD);
            litenpu_runner_reset_io_copy_stats(runner);
            rc = litenpu_session_run_async(sess, &inv, P_ONE, &outv, P_ONE, &ah);
            if (rc == LITENPU_OK) {
                rc = litenpu_session_wait(sess, ah, 5000u, &stats);
            }
            P_CHECK(rc == LITENPU_OK, "native BO async");
            P_CHECK(p_bytes_eq(out_buf, exp_qnchw_a, exp_qnchw_a_len),
                    "native BO async 0-ULP");
            litenpu_runner_get_io_copy_stats(runner, &cs);
            P_CHECK(cs.direct_input_binding_count == 1ULL &&
                    cs.input_copy_pass_count == 0ULL &&
                    cs.input_copy_bytes == 0ULL,
                    "native BO async zero-copy counters");
        }
        P_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free native BO");

        /* Subview BO offset path. */
        {
            litenpu_bo_t *parent = NULL;
            litenpu_bo_t *sub = NULL;
            uint32_t parent_sz = 64u + exp_storage_b + 64u;
            uint8_t *ph;
            P_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)parent_sz,
                                     &parent) == LITENPU_OK && parent != NULL,
                    "alloc parent BO");
            ph = (uint8_t *)litenpu_bo_host_ptr(parent);
            memcpy(ph + 64u, pre_a, pre_a_len);
            P_CHECK(litenpu_bo_subview(dev, parent, 64ULL, (uint64_t)exp_storage_b,
                                       &sub) == LITENPU_OK && sub != NULL,
                    "native subview BO create");
            p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
            inv.bo = parent;
            inv.bo_offset = 64ULL;
            memset(out_buf, 0x5Au, (size_t)exp_qnchw_a_len + (size_t)P_GUARD);
            litenpu_runner_reset_io_copy_stats(runner);
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_OK, "native subview BO run");
            P_CHECK(p_bytes_eq(out_buf, exp_qnchw_a, exp_qnchw_a_len),
                    "native subview BO 0-ULP");
            litenpu_runner_get_io_copy_stats(runner, &cs);
            P_CHECK(cs.direct_input_binding_count == 1ULL &&
                    cs.input_copy_pass_count == 0ULL &&
                    cs.input_copy_bytes == 0ULL,
                    "native subview BO zero-copy counters");
            P_CHECK(litenpu_bo_free(dev, sub) == LITENPU_OK &&
                    litenpu_bo_free(dev, parent) == LITENPU_OK,
                    "free parent/subview BO");
        }

        /* 6. Negative validation cases. */
        {
            litenpu_bo_t *small = NULL;
            litenpu_bo_t *mid = NULL;
            uint32_t small_sz = exp_storage_b - 64u;
            /* Wrong dtype. */
            P_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)bo_sz, &mid) ==
                    LITENPU_OK && mid != NULL, "alloc negative BO");
            p_view_flat(&inv, NULL, (uint8_t)LITENPU_DTYPE_UINT8,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
            inv.bo = mid;
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_ERR_UNSUPPORTED_DTYPE, "native wrong dtype reject");
            /* Wrong storage count (shape mismatch). */
            p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b - 1u);
            inv.bo = mid;
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_ERR_BOUNDS, "native wrong count reject");
            /* Non-contiguous storage strides. */
            litenpu_tensor_view_init(&inv);
            inv.dtype = (uint8_t)exp_dtype;
            inv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
            inv.ndim = 2u;
            inv.shape[0] = (int64_t)exp_rows;
            inv.shape[1] = (int64_t)(in_info.row_stride_bytes);
            inv.byte_strides[0] = (int64_t)(in_info.row_stride_bytes + 1u);
            inv.byte_strides[1] = 1;
            inv.bo = mid;
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_ERR_INVALID_ARG, "native noncontig reject");
            /* Misaligned bo_offset. */
            p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
            inv.bo = mid;
            inv.bo_offset = 1ULL;
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_ERR_ALIGNMENT, "native misaligned offset reject");
            /* Explicit LOGICAL layout with storage-sized shape stays rejected. */
            p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, exp_storage_b);
            inv.bo = mid;
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc != LITENPU_OK, "explicit LOGICAL storage-shape reject");
            /* RAW data pointer with storage-sized shape keeps explicit RAW semantics. */
            p_view_flat(&inv, pre_a, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_ERR_BOUNDS, "RAW data storage-shape reject");
            /* RAW BO too small. */
            P_CHECK(small_sz > 64u, "small BO size sanity");
            P_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)small_sz,
                                     &small) == LITENPU_OK && small != NULL,
                    "alloc small BO");
            p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
            inv.bo = small;
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_ERR_BOUNDS, "native undersized BO reject");
            P_CHECK(litenpu_bo_free(dev, small) == LITENPU_OK &&
                    litenpu_bo_free(dev, mid) == LITENPU_OK,
                    "free negative BOs");
        }

        /* Explicit RAW logical BO view continues to prepack (not native). */
        {
            litenpu_bo_t *lbo = NULL;
            uint8_t *lh;
            P_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)logical_b + 64u,
                                     &lbo) == LITENPU_OK && lbo != NULL,
                    "alloc logical BO");
            lh = (uint8_t *)litenpu_bo_host_ptr(lbo);
            memcpy(lh, qlog_a, qlog_a_len);
            p_view_flat(&inv, NULL, (uint8_t)exp_dtype,
                        (uint8_t)LITENPU_IO_LAYOUT_RAW, logical_b);
            inv.bo = lbo;
            memset(out_buf, 0x5Au, (size_t)exp_qnchw_a_len + (size_t)P_GUARD);
            litenpu_runner_reset_io_copy_stats(runner);
            rc = litenpu_session_run(sess, &inv, P_ONE, &outv, P_ONE, &stats);
            P_CHECK(rc == LITENPU_OK, "explicit RAW logical BO run");
            P_CHECK(p_bytes_eq(out_buf, exp_qnchw_a, exp_qnchw_a_len),
                    "explicit RAW logical BO 0-ULP");
            litenpu_runner_get_io_copy_stats(runner, &cs);
            P_CHECK(cs.input_copy_pass_count == 1ULL &&
                    cs.input_copy_bytes == (uint64_t)exp_storage_b &&
                    cs.direct_input_binding_count == 0ULL,
                    "explicit RAW logical BO fused counters");
            P_CHECK(p_find_cache(sess, P_ZERO, (uint8_t)exp_dtype,
                                 (uint8_t)LITENPU_IO_LAYOUT_RAW, &cin) &&
                    !cin.has_staging && cin.staging_bytes == (size_t)P_ZERO,
                    "explicit RAW logical BO fused path acquires no staging");
            P_CHECK(litenpu_bo_free(dev, lbo) == LITENPU_OK, "free logical BO");
        }
    }

    /* 7. Non-coherent native prepacked BO async sync range (slot0 + slot1 subview). */
    {
        p_swrap_t w1;
        litenpu_device_t *wdev = NULL;
        litenpu_model_t *wmodel = NULL;
        litenpu_model_cfg_t wmcfg;
        litenpu_session_cfg_t wscfg;
        litenpu_session_t *wsess = NULL;
        litenpu_core_caps_t wcaps;
        litenpu_bo_t *nbo0 = NULL;
        litenpu_bo_t *parent1 = NULL;
        uint8_t *out0 = NULL;
        uint8_t *out1 = NULL;
        litenpu_tensor_view_t winv0, winv1, woutv0, woutv1;
        litenpu_async_handle_t wh0, wh1;
        litenpu_run_stats_t wst;
        uint32_t bad0 = P_ZERO, bad1 = P_ZERO;
        uint32_t hits0, hits1;
        void *h0;
        void *h1;

        P_CHECK(p_open_swrap_dev(&wdev, &w1,
                   "mock://?features=0xf&onchip_kb=0&device_local=1") == LITENPU_OK &&
                wdev != NULL, "open noncoherent wrapper dev");
        litenpu_drv_memzero(&wcaps, sizeof(wcaps));
        P_CHECK(litenpu_get_core_caps(wdev, P_ZERO, &wcaps) == LITENPU_OK &&
                wcaps.mem_is_device_local != 0u, "wrapper device is device-local");
        litenpu_model_cfg_init_default(&wmcfg);
        P_CHECK(litenpu_model_load_buffer(wdev, pkg, pkg_len, &wmcfg, &wmodel) ==
                LITENPU_OK && wmodel != NULL, "load native sync model");
        litenpu_session_cfg_init_default(&wscfg);
        wscfg.enable_shape_cache = true;
        P_CHECK(litenpu_session_create(wmodel, &wscfg, &wsess) == LITENPU_OK &&
                wsess != NULL, "create native sync session");
        P_CHECK(litenpu_bo_alloc(wdev, LITENPU_BO_INPUT,
                                 (uint64_t)exp_storage_b + 64u, &nbo0) == LITENPU_OK &&
                nbo0 != NULL, "alloc native noncoherent BO0");
        P_CHECK(litenpu_bo_alloc(wdev, LITENPU_BO_INPUT,
                                 64u + (uint64_t)exp_storage_b + 64u, &parent1) ==
                LITENPU_OK && parent1 != NULL, "alloc native noncoherent parent1");
        memcpy(litenpu_bo_host_ptr(nbo0), pre_a, pre_a_len);
        memset((uint8_t *)litenpu_bo_host_ptr(nbo0) + exp_storage_b, 0x5A, 64u);
        memcpy((uint8_t *)litenpu_bo_host_ptr(parent1) + 64u, pre_b, pre_b_len);
        memset((uint8_t *)litenpu_bo_host_ptr(parent1) + 64u + exp_storage_b,
               0x5A, 64u);
        out0 = (uint8_t *)malloc((size_t)exp_qnchw_a_len + (size_t)P_GUARD);
        out1 = (uint8_t *)malloc((size_t)exp_qnchw_b_len + (size_t)P_GUARD);
        P_CHECK(out0 != NULL && out1 != NULL, "alloc native async outputs");
        memset(out0, 0x5A, (size_t)exp_qnchw_a_len + (size_t)P_GUARD);
        memset(out1, 0x5A, (size_t)exp_qnchw_b_len + (size_t)P_GUARD);

        p_view_flat(&winv0, NULL, (uint8_t)exp_dtype,
                    (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
        winv0.bo = nbo0;
        p_view_4d(&woutv0, out0, (uint8_t)exp_dtype,
                  (uint8_t)LITENPU_IO_LAYOUT_NCHW, exp_out_c, exp_out_h, exp_out_w);
        p_view_flat(&winv1, NULL, (uint8_t)exp_dtype,
                    (uint8_t)LITENPU_IO_LAYOUT_RAW, exp_storage_b);
        winv1.bo = parent1;
        winv1.bo_offset = 64ULL;
        p_view_4d(&woutv1, out1, (uint8_t)exp_dtype,
                  (uint8_t)LITENPU_IO_LAYOUT_NCHW, exp_out_c, exp_out_h, exp_out_w);

        w1.sync_calls = P_ZERO;
        w1.ev_count = P_ZERO;
        P_CHECK(litenpu_session_run_async(wsess, &winv0, P_ONE, &woutv0, P_ONE,
                                          &wh0) == LITENPU_OK, "native async slot0 submit");
        P_CHECK(litenpu_session_run_async(wsess, &winv1, P_ONE, &woutv1, P_ONE,
                                          &wh1) == LITENPU_OK, "native async slot1 submit");
        memset(&wst, 0, sizeof(wst));
        P_CHECK(litenpu_session_wait(wsess, wh0, 5000u, &wst) == LITENPU_OK,
                "native async slot0 wait");
        P_CHECK(litenpu_session_wait(wsess, wh1, 5000u, &wst) == LITENPU_OK,
                "native async slot1 wait");
        P_CHECK(p_bytes_eq(out0, exp_qnchw_a, exp_qnchw_a_len) &&
                p_bytes_eq(out1, exp_qnchw_b, exp_qnchw_b_len),
                "native async noncoherent 0-ULP");
        P_CHECK(p_all_bytes(out0 + exp_qnchw_a_len, (size_t)P_GUARD, 0x5Au) &&
                p_all_bytes(out1 + exp_qnchw_b_len, (size_t)P_GUARD, 0x5Au),
                "native async output guards");
        h0 = litenpu_bo_host_ptr(nbo0);
        h1 = (uint8_t *)litenpu_bo_host_ptr(parent1) + 64u;
        hits0 = p_swrap_host_to_dev_events(&w1, h0, (uint64_t)exp_storage_b, &bad0);
        hits1 = p_swrap_host_to_dev_events(&w1, h1, (uint64_t)exp_storage_b, &bad1);
        P_CHECK(hits0 >= P_ONE && bad0 == P_ZERO,
                "native async slot0 sync length == storage bytes");
        P_CHECK(hits1 >= P_ONE && bad1 == P_ZERO,
                "native async subview sync length == storage bytes");
        P_CHECK(litenpu_bo_free(wdev, nbo0) == LITENPU_OK &&
                litenpu_bo_free(wdev, parent1) == LITENPU_OK,
                "free native noncoherent BOs");
        litenpu_session_destroy(wsess);
        litenpu_model_destroy(wmodel);
        p_close_swrap_dev(wdev, &w1);
        free(out0);
        free(out1);
    }

    /* 8. Coherent direct-input async skips external TO_DEV but keeps internal sync. */
    {
        p_swrap_t w2;
        litenpu_device_t *wdev = NULL;
        litenpu_model_t *wmodel = NULL;
        litenpu_model_cfg_t wmcfg;
        litenpu_core_caps_t wcaps;
        litenpu_runner_cfg_t wrcfg;
        litenpu_runner_t *wrunner = NULL;
        litenpu_bo_t *cbo = NULL;
        uint8_t *cout = NULL;
        litenpu_runner_in_t cin;
        litenpu_runner_out_t coutd;
        litenpu_runner_prepack_binding_t cpb;
        litenpu_runner_async_t creq;
        litenpu_run_stats_t cstats;
        uint32_t bad = P_ZERO;
        uint32_t hits;
        void *ch;

        P_CHECK(p_open_swrap_dev(&wdev, &w2,
                   "mock://?features=0xf&onchip_kb=0&device_local=0") == LITENPU_OK &&
                wdev != NULL, "open coherent wrapper dev");
        litenpu_drv_memzero(&wcaps, sizeof(wcaps));
        P_CHECK(litenpu_get_core_caps(wdev, P_ZERO, &wcaps) == LITENPU_OK &&
                wcaps.mem_is_device_local == 0u, "wrapper device is coherent shared");
        litenpu_model_cfg_init_default(&wmcfg);
        P_CHECK(litenpu_model_load_buffer(wdev, pkg, pkg_len, &wmcfg, &wmodel) ==
                LITENPU_OK && wmodel != NULL, "load coherent model");
        litenpu_runner_cfg_init_default(&wrcfg);
        wrcfg.timeout_ms = 5000u;
        P_CHECK(litenpu_runner_create_from_model(wdev, wmodel, &wrcfg, &wrunner) ==
                LITENPU_OK && wrunner != NULL, "create coherent runner");
        P_CHECK(litenpu_bo_alloc(wdev, LITENPU_BO_INPUT,
                                 (uint64_t)exp_storage_b + 64u, &cbo) == LITENPU_OK &&
                cbo != NULL, "alloc coherent native BO");
        memcpy(litenpu_bo_host_ptr(cbo), pre_a, pre_a_len);
        cout = (uint8_t *)malloc((size_t)exp_qnchw_a_len + (size_t)P_GUARD);
        P_CHECK(cout != NULL, "alloc coherent output");
        memset(&cin, 0, sizeof(cin));
        memset(&coutd, 0, sizeof(coutd));
        memset(&cpb, 0, sizeof(cpb));
        cin.data = litenpu_bo_host_ptr(cbo);
        cin.byte_size = exp_storage_b;
        cin.bo_opt = cbo;
        coutd.data = cout;
        coutd.byte_size = exp_qnchw_a_len;
        cpb.flags = LITENPU_RUNNER_PREPACK_STORAGE;
        cpb.src = (const uint8_t *)litenpu_bo_host_ptr(cbo);
        cpb.storage_bytes = exp_storage_b;
        cpb.src_elem_bytes = 1u;
        ch = litenpu_bo_host_ptr(cbo);

        w2.sync_calls = P_ZERO;
        w2.ev_count = P_ZERO;
        memset(&creq, 0, sizeof(creq));
        memset(&cstats, 0, sizeof(cstats));
        P_CHECK(ltr_runner_submit_async_ex(
                    wrunner, P_ZERO, &cin, &cpb, P_ONE, &coutd, P_ONE,
                    LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &creq) == LITENPU_OK,
                "coherent direct async submit");
        P_CHECK(litenpu_runner_wait_async(wrunner, &creq, &cstats) == LITENPU_OK,
                "coherent direct async wait");
        P_CHECK(w2.sync_calls > P_ZERO,
                "coherent direct async retains internal workspace sync");
        hits = p_swrap_host_to_dev_events(&w2, ch, (uint64_t)exp_storage_b, &bad);
        P_CHECK(hits == P_ZERO && bad == P_ZERO,
                "coherent direct async skips external input TO_DEV");

        w2.sync_calls = P_ZERO;
        w2.ev_count = P_ZERO;
        memset(&creq, 0, sizeof(creq));
        P_CHECK(ltr_runner_submit_async_ex(
                    wrunner, P_ZERO, &cin, &cpb, P_ONE, &coutd, P_ONE,
                    P_ZERO, &creq) == LITENPU_OK,
                "noncoherent direct async submit");
        P_CHECK(litenpu_runner_wait_async(wrunner, &creq, &cstats) == LITENPU_OK,
                "noncoherent direct async wait");
        hits = p_swrap_host_to_dev_events(&w2, ch, (uint64_t)exp_storage_b, &bad);
        P_CHECK(hits >= P_ONE && bad == P_ZERO,
                "noncoherent direct async syncs full storage bytes");

        P_CHECK(litenpu_bo_free(wdev, cbo) == LITENPU_OK, "free coherent BO");
        litenpu_runner_destroy(wrunner);
        litenpu_model_destroy(wmodel);
        p_close_swrap_dev(wdev, &w2);
        free(cout);
    }

    free(out_buf);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(exp_qnchw_b);
    free(exp_qnchw_a);
    free(exp_f32_b);
    free(exp_f32_a);
    free(pre_b);
    free(pre_a);
    free(qlog_b);
    free(qlog_a);
    free(fp32_b);
    free(fp32_a);
    free(pkg);
    printf("PASS PREPACK_COPY_FUSION\n");
    return P_OK;
}

int main(int argc, char **argv)
{
    if (argc != P_ARGC) {
        fprintf(stderr, "usage: %s <fixtures...>\n", argv[0]);
        return 2;
    }
    (void)p_helpers_cases;
    (void)p_prepack_overlap_cases;
    return p_run_case(argc, argv);
}
"""


_STATIC_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_context.h"
#include "litenpu_runtime.h"
#include "litenpu_pool.h"

#define S_CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static uint8_t *s_read(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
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

static void s_view_4d(litenpu_tensor_view_t *v, void *data, uint8_t dtype,
                      uint8_t layout, uint32_t n, uint32_t c, uint32_t h, uint32_t w)
{
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = dtype;
    v->layout = layout;
    v->ndim = 4u;
    v->shape[0] = (int64_t)n;
    v->shape[1] = (int64_t)c;
    v->shape[2] = (int64_t)h;
    v->shape[3] = (int64_t)w;
}

int main(int argc, char **argv)
{
    uint8_t *pkg = NULL;
    uint8_t *fp32_in = NULL;
    uint8_t *exp_nhwc = NULL;
    uint8_t *out_buf = NULL;
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t stats;
    uint32_t in_c, in_h, in_w, out_c, out_h, out_w;
    int rc;

    if (argc != 10) return 2;
    pkg = s_read(argv[1], &pkg_len);
    fp32_in = s_read(argv[2], &in_len);
    exp_nhwc = s_read(argv[3], &exp_len);
    in_c = (uint32_t)strtoul(argv[4], NULL, 10);
    in_h = (uint32_t)strtoul(argv[5], NULL, 10);
    in_w = (uint32_t)strtoul(argv[6], NULL, 10);
    out_c = (uint32_t)strtoul(argv[7], NULL, 10);
    out_h = (uint32_t)strtoul(argv[8], NULL, 10);
    out_w = (uint32_t)strtoul(argv[9], NULL, 10);
    S_CHECK(pkg != NULL && fp32_in != NULL && exp_nhwc != NULL, "read fixtures");

    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_uri("mock://?features=0xf&onchip_kb=0", &dcfg, &dev);
    S_CHECK(rc == LITENPU_OK && dev != NULL, "open static mock");
    S_CHECK(dev->hooks.host_alloc == NULL && dev->hooks.host_free == NULL,
            "static no-host profile");

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = false;
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    S_CHECK(rc == LITENPU_OK && model != NULL, "load static model");
    S_CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK &&
            litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK,
            "static io info");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.timeout_ms = 5000u;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    S_CHECK(rc == LITENPU_OK && ctx != NULL, "create static context");
    out_buf = (uint8_t *)malloc(exp_len + 64u);
    S_CHECK(out_buf != NULL, "alloc static output");
    memset(out_buf, 0x5A, exp_len + 64u);

    /* FP32 LOGICAL NCHW input requires fused prepack+quant with no staging. */
    s_view_4d(&inv, fp32_in, (uint8_t)LITENPU_DTYPE_FP32,
              (uint8_t)LITENPU_IO_LAYOUT_LOGICAL, 1u, in_c, in_h, in_w);
    /* RAW NHWC output matches canonical workspace layout: no staging/unpack. */
    s_view_4d(&outv, out_buf, out_info.dtype,
              (uint8_t)LITENPU_IO_LAYOUT_RAW, 1u, out_h, out_w, out_c);
    rc = litenpu_context_run(ctx, &inv, 1u, &outv, 1u, &stats);
    S_CHECK(rc == LITENPU_OK, "static fused prepack context run");
    S_CHECK(stats.logical_ops > 0ULL && stats.hw_layers > 0u, "static run stats");
    S_CHECK(memcmp(out_buf, exp_nhwc, exp_len) == 0, "static fused prepack 0-ULP");
    S_CHECK(out_buf[exp_len] == 0x5A && out_buf[exp_len + 63u] == 0x5A,
            "static output guard untouched");

    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(out_buf);
    free(pkg);
    free(fp32_in);
    free(exp_nhwc);
    printf("PASS STATIC_PREPACK_NO_STAGING\n");
    return 0;
}
"""


def _compile_static_prepack_probe(work: Path) -> Path:
    cc_argv = list(_find_cc())
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = Path(get_driver_dir()) / "kernel" / "include"
    manifest_path = Path(get_driver_dir()) / "sources.mk"
    env = get_tool_env(include_vivado=False)
    src = work / "static_prepack_probe.c"
    src.write_text(_STATIC_PROBE_C, encoding="utf-8")
    obj_dir = work / "objs_static_prepack"
    obj_dir.mkdir(parents=True, exist_ok=True)
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    common_flags = [
        "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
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
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]
    jobs = [(src, obj_dir / "static_prepack_probe.o", probe_flags)]
    for s in common_srcs:
        jobs.append((s, obj_dir / f"common_{s.stem}.o", common_flags))
    for s in backend_srcs:
        jobs.append((s, obj_dir / f"backend_{s.stem}.o", probe_flags))
    objs = []
    for s, obj, flags in jobs:
        proc = subprocess.run(
            [*cc_argv, *flags, "-c", str(s), "-o", str(obj)],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=180, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"static prepack compile failed for {s.name}:\n{proc.stdout}{proc.stderr}")
        objs.append(obj)
    out = work / "static_prepack_probe"
    proc = subprocess.run(
        [*cc_argv, "-O1", "-pthread", *[str(o) for o in objs], "-lm", "-o", str(out)],
        cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=180, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"static prepack link failed:\n{proc.stdout}{proc.stderr}")
    return out


class TestPrepackCopyFusion(unittest.TestCase):
    probe: Path
    fixtures: dict

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7702)
        b = OnnxQDQGraphBuilder("p7b_prepack_copy", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.025, -4)
        y = b.conv2d(rng, x, "c0", 3, 3, kh=3, kw=3, stride=1, pad=1, act=None)
        model = b.finalize("X", _SHAPE, y, _SHAPE)
        comp = compile_onnx_to_package(model, hw_config=_HW)
        in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
        out_b = next(r for r in comp.io_bindings if int(r.direction) == 1)
        if int(in_b.prepack_kind) == 0:
            raise AssertionError("targeted fusion fixture must exercise input prepack")
        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=_HW)
        storage_b = int(io_binding_storage_bytes(in_b))
        rows = int(in_b.shape0) * int(in_b.shape2) * int(in_b.shape3)
        ch = int(in_b.shape1)
        out_c, out_h, out_w = int(out_b.shape1), int(out_b.shape2), int(out_b.shape3)
        out_zp = int(out_b.zp)
        out_scale = np.float32(float(out_b.scale))

        variants = []
        for seed in (0.0, 1.0):
            fp32 = rng.uniform(-0.55, 0.55, size=_SHAPE).astype(np.float32)
            if seed != 0.0:
                fp32 = (fp32 * 0.8 + 0.07).astype(np.float32)
            q_nhwc = quantize_input_nchw_to_nhwc(
                fp32, float(in_b.scale), int(in_b.zp), int(in_b.dtype),
                nchw=True, ncl_3d=False,
            ).astype(np.int8).reshape(-1)
            raw_out = np.asarray(emu.run(q_nhwc), dtype=np.int8).reshape(-1)
            q_nchw = raw_out.reshape(out_h, out_w, out_c).transpose(2, 0, 1).astype(np.int8)
            deq = ((q_nchw.astype(np.int32) - np.int32(out_zp)).astype(np.float32) *
                   out_scale).astype(np.float32)
            prepacked = prepack_io_bytes(in_b, q_nhwc)
            if len(prepacked) != storage_b:
                raise AssertionError("prepacked fixture storage size mismatch")
            pad_byte = int(in_b.prepack_pad_value) & 0xFF
            pad_cols = int(in_b.row_stride_bytes) - ch
            if pad_cols > 0:
                pad_view = np.frombuffer(prepacked, dtype=np.uint8).reshape(rows, int(in_b.row_stride_bytes))
                if not np.all(pad_view[:, ch:] == pad_byte):
                    raise AssertionError("prepacked fixture padding mismatch")
            variants.append({
                "fp32": np.ascontiguousarray(fp32).tobytes(),
                "qlog": np.ascontiguousarray(q_nhwc).tobytes(),
                "prepacked": prepacked,
                "exp_f32": np.ascontiguousarray(deq).tobytes(),
                "exp_qnchw": np.ascontiguousarray(q_nchw).tobytes(),
                "exp_nhwc": np.ascontiguousarray(raw_out).tobytes(),
            })

        pkg_path = _WORK_DIR / "model.pkg.bin"
        pkg_path.write_bytes(comp.pkg_bytes)
        files = {}
        for name, payload in (
            ("fp32_a", variants[0]["fp32"]),
            ("fp32_b", variants[1]["fp32"]),
            ("qlog_a", variants[0]["qlog"]),
            ("qlog_b", variants[1]["qlog"]),
            ("pre_a", variants[0]["prepacked"]),
            ("pre_b", variants[1]["prepacked"]),
            ("exp_f32_a", variants[0]["exp_f32"]),
            ("exp_f32_b", variants[1]["exp_f32"]),
            ("exp_qnchw_a", variants[0]["exp_qnchw"]),
            ("exp_qnchw_b", variants[1]["exp_qnchw"]),
            ("exp_nhwc_a", variants[0]["exp_nhwc"]),
        ):
            p = _WORK_DIR / f"{name}.bin"
            p.write_bytes(payload)
            files[name] = p
        cls.fixtures = {
            "pkg": pkg_path,
            "storage_b": storage_b,
            "rows": rows,
            "ch": ch,
            "in_c": int(in_b.shape1),
            "in_h": int(in_b.shape2),
            "in_w": int(in_b.shape3),
            "out_c": out_c,
            "out_h": out_h,
            "out_w": out_w,
            "out_b": int(comp.header.output_bytes),
            **files,
        }
        cls.probe = _compile_driver_harness(_WORK_DIR, _PROBE_C)

    def test_01_bulk_copy_prepack_fusion_and_native_bo(self) -> None:
        f = self.fixtures
        args = [
            str(self.probe),
            str(f["pkg"]),
            str(f["fp32_a"]),
            str(f["fp32_b"]),
            str(f["qlog_a"]),
            str(f["qlog_b"]),
            str(f["pre_a"]),
            str(f["pre_b"]),
            str(f["exp_f32_a"]),
            str(f["exp_f32_b"]),
            str(f["exp_qnchw_a"]),
            str(f["exp_qnchw_b"]),
            str(f["storage_b"]),
            str(f["rows"]),
            str(f["ch"]),
            str(f["in_c"]),
            str(f["in_h"]),
            str(f["in_w"]),
            str(f["out_c"]),
            str(f["out_h"]),
            str(f["out_w"]),
            str(f["out_b"]),
        ]
        proc = subprocess.run(
            args,
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"prepack copy fusion probe failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("PASS PREPACK_COPY_FUSION", proc.stdout)

    def test_02_static_no_bytewise_copy_loop_regressions(self) -> None:
        internal = (_REPO_ROOT / "driver" / "common" / "litenpu_internal.h").read_text(
            encoding="utf-8"
        )
        self.assertIn("litenpu_drv_memset", internal)
        self.assertIn("litenpu_drv_memcpy_fwd", internal)
        self.assertIn("litenpu_drv_memcpy_bwd", internal)
        session_io = (_REPO_ROOT / "driver" / "common" / "litenpu_exec_io.c").read_text(
            encoding="utf-8"
        )
        self.assertIn("litenpu_runner_prepack_binding_t", session_io)
        self.assertIn("sess_view_native_prepack_check", session_io)
        self.assertIn("lp_layout_prepack_view_u8", session_io)
        self.assertNotIn("sess_prepack_write_elem", session_io)
        runtime = (_REPO_ROOT / "driver" / "common" / "litenpu_layout_runtime.c").read_text(
            encoding="utf-8"
        )
        self.assertIn("lp_layout_prepack_view_u8", runtime)
        self.assertIn("lrt_bulk_fill_u8", runtime)
        runner = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted(
                (_REPO_ROOT / "driver" / "common").glob("litenpu_runner*.c")
            )
        )
        self.assertIn("ltr_runner_run_multi_flags_ex", runner)
        self.assertIn("ltr_runner_prepare_async_ex", runner)
        self.assertIn("ltr_runner_prepare_batch_item_ex", runner)
        self.assertIn("LITENPU_RUNNER_PREPACK_STORAGE", runner)

    def test_03_static_no_host_fused_prepack_without_staging_buffer(self) -> None:
        f = self.fixtures
        probe = _compile_static_prepack_probe(_WORK_DIR)
        proc = subprocess.run(
            [
                str(probe),
                str(f["pkg"]),
                str(f["fp32_a"]),
                str(f["exp_nhwc_a"]),
                str(f["in_c"]),
                str(f["in_h"]),
                str(f["in_w"]),
                str(f["out_c"]),
                str(f["out_h"]),
                str(f["out_w"]),
            ],
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"static prepack probe failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("PASS STATIC_PREPACK_NO_STAGING", proc.stdout)


if __name__ == "__main__":
    unittest.main()
