#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P6 runtime allocation-reuse verification (staged sync/async/batch + >16 batch).

Compiles a host C probe under ``build/refactor/P6/ALLOC_FIX/test_runtime_alloc_reuse``
against the canonical driver common sources and mock backend, using freshly compiled
v6 NCHW Conv2D fixtures + clean-room numpy oracle golden vectors. Device host
allocator hooks (``litenpu_platform_hooks_t.host_alloc``) count driver heap
allocations inside measured call windows. The probe verifies:

* staged FP32 LOGICAL output sync warm-up allocates one aligned staging buffer, and
  repeated sync calls allocate zero bytes;
* repeated staged async requests reuse staging (zero allocations once warm, and one
  bounded staging allocation on a cold context followed by zero repeats);
* staged batch N=4 shares one cached staging buffer (zero allocations when warm; one
  bounded staging allocation when cold, not one per item) while preserving independent
  0-ULP output per frame;
* batch N>16 (17 and 24) allocates the context-owned resolved-item buffer at most once
  per capacity/growth window (exact ``N * sizeof(litenpu_batch_item_t)`` bytes), then
  performs zero allocations on repeated calls, with all frame outputs 0-ULP;
* cache-disabled staged async requests reuse one session-owned staging buffer across
  repeated requests (one allocation once warm, zero repeats);
* a 17-in/17-out RAW INT8 model executes repeated sync requests with zero tracking-list
  allocations (session-owned in/out tracking storage), and repeated async requests reuse
  slot-owned tracking lists with zero allocations after the one-time per-slot setup;
* all host-hook allocations are released on context/model/device destroy.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.onnx_frontend.utils import quantize_input_nchw_to_nhwc
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir("refactor", "P6", "ALLOC_FIX", "test_runtime_alloc_reuse")
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_NUM_VARIANTS = 4
_MODEL_SHAPE = (1, 16, 3, 5)

_HW = HardwareConfig(
    tile_m=16,
    tile_n=16,
    tile_k=16,
    simd_k=8,
    lanes_n=8,
    dma_bus_width=128,
    onchip_arena_bytes=0,
    features=HWFeature.FULL,
)


def _build_staged_fixture(fix_dir: Path) -> dict:
    rng = np.random.default_rng(6061)
    builder = OnnxQDQGraphBuilder("p6_alloc_reuse_nchw", act_dtype=DType.INT8)
    x = builder.qdq("X", "in", 0.03, -4)
    y = builder.conv2d(
        rng, x, "c0", 16, 16, kh=3, kw=3, stride=1, pad=1,
        out_scale=0.035, out_zp=0, act=None,
    )
    model = builder.finalize("X", _MODEL_SHAPE, y, _MODEL_SHAPE)
    comp = compile_onnx_to_package(model, hw_config=_HW)
    in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
    out_b = next(r for r in comp.io_bindings if int(r.direction) == 1)
    assert int(in_b.layout) == 1 and int(out_b.layout) == 1
    assert int(out_b.dtype) == int(DType.INT8)
    emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=_HW)

    fix_dir.mkdir(parents=True, exist_ok=True)
    (fix_dir / "pkg.bin").write_bytes(comp.pkg_bytes)
    meta = {
        "shape": list(_MODEL_SHAPE),
        "in_dtype": int(in_b.dtype),
        "out_dtype": int(out_b.dtype),
        "num_variants": _NUM_VARIANTS,
        "variants": [],
    }
    for idx in range(_NUM_VARIANTS):
        fp32 = rng.uniform(-0.75, 0.75, size=_MODEL_SHAPE).astype(np.float32)
        q_in = quantize_input_nchw_to_nhwc(
            fp32, float(in_b.scale), int(in_b.zp), int(in_b.dtype),
            nchw=True, ncl_3d=False,
        ).reshape(-1)
        q_out = np.asarray(emu.run(q_in))
        q_out_nhwc = q_out.reshape(1, 3, 5, 16).astype(np.int8, copy=False)
        q_out_nchw = np.transpose(q_out_nhwc, (0, 3, 1, 2))
        q_i32 = q_out_nchw.astype(np.int32)
        dense = ((q_i32 - np.int32(int(out_b.zp))).astype(np.float32) *
                 np.float32(float(out_b.scale))).astype(np.float32)
        (fix_dir / f"input_{idx}.bin").write_bytes(np.ascontiguousarray(q_in).tobytes())
        (fix_dir / f"expected_f32_{idx}.bin").write_bytes(
            np.ascontiguousarray(dense).tobytes()
        )
        meta["variants"].append({
            "idx": idx,
            "input_bytes": int(q_in.size),
            "expected_f32_bytes": int(dense.nbytes),
        })
    (fix_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _build_gt16_fixture(fix_dir: Path) -> dict:
    io_count = 17
    io_elems = 16
    cfg = HardwareConfig(features="CNN", onchip_arena_bytes=0)
    builder = OnnxQDQGraphBuilder("p6_alloc_gt16", act_dtype=DType.INT8)
    in_vis = []
    out_vis = []
    for i in range(io_count):
        xin = f"X{i}"
        x_dq = builder.qdq(xin, f"in{i}", 0.04, -3)
        y = builder.apply_act_qdq(x_dq, f"relu{i}", 0.05 + 0.001 * i, 0, "relu")
        in_vis.append(helper.make_tensor_value_info(xin, TensorProto.FLOAT, [1, io_elems]))
        out_vis.append(helper.make_tensor_value_info(y, TensorProto.FLOAT, [1, io_elems]))
    graph = helper.make_graph(builder.nodes, "p6_alloc_gt16", in_vis, out_vis,
                              initializer=builder.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    compiled = compile_onnx_to_package(model, hw_config=cfg)
    if len(compiled.graph_ir.input_names) != io_count or \
       len(compiled.graph_ir.output_names) != io_count:
        raise AssertionError("17-in/17-out compile did not preserve IO arity")
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
    q_in = np.zeros((io_count, io_elems), dtype=np.int8)
    for i in range(io_count):
        for j in range(io_elems):
            q_in[i, j] = ((i * 5 + j * 3) % 31) - 15
    q_inputs = {
        compiled.graph_ir.input_names[i]: q_in[i].reshape(1, io_elems)
        for i in range(io_count)
    }
    emu_outs = emu.run_multi(q_inputs)
    out_bindings = [bd for bd in compiled.io_bindings if int(bd.direction) == 1]
    if len(out_bindings) != io_count:
        raise AssertionError("expected 17 output bindings")
    ref_chunks = []
    for idx, bd in enumerate(out_bindings):
        key = bd.name if bd.name in emu_outs else compiled.graph_ir.output_names[idx]
        ref_chunks.append(np.asarray(emu_outs[key], dtype=np.int8).reshape(-1).tobytes())
    ref_bytes = b"".join(ref_chunks)
    if len(ref_bytes) != io_count * io_elems:
        raise AssertionError(f"unexpected reference size {len(ref_bytes)}")
    fix_dir.mkdir(parents=True, exist_ok=True)
    (fix_dir / "pkg.bin").write_bytes(compiled.pkg_bytes)
    (fix_dir / "in.bin").write_bytes(q_in.tobytes())
    (fix_dir / "exp.bin").write_bytes(ref_bytes)
    meta = {"io_count": io_count, "io_elems": io_elems,
            "in_bytes": int(q_in.nbytes), "exp_bytes": len(ref_bytes)}
    (fix_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _find_c_compiler() -> str:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if argv:
        if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
            raise AssertionError(
                f"configured CC {argv[0]!r} not found (host C compiler required, no skip)"
            )
        return argv[0]
    for candidate in ("gcc", "cc", "clang"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    raise AssertionError(
        "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH "
        "(this suite must fail, not skip, without a compiler)"
    )


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    if not manifest_path.is_file():
        raise AssertionError(f"canonical source manifest missing: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    return [manifest_path.parent / rel for rel in rels]


def _compile_probe(cc: str, work_dir: Path, probe_src: Path) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"
    manifest_path = _REPO_ROOT / "driver" / "sources.mk"

    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = (
        _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    all_srcs = [probe_src, *common_srcs, *backend_srcs]
    obj_dir = work_dir / "objs_alloc_reuse_probe"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / "alloc_reuse_probe"
    env = get_tool_env(include_vivado=False)
    common_base = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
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
        cmd = [cc, std, *common_base, "-c", str(src), "-o", str(obj)]
        return obj, subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=120, check=False,
        )

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"alloc reuse probe compile failed for {src.name}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            objs.append(obj)

    link = subprocess.run(
        [cc, "-pthread", *[str(o) for o in objs], "-lm", "-o", str(bin_path)],
        cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=120, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(
            f"alloc reuse probe link failed:\nSTDOUT:\n{link.stdout}\nSTDERR:\n{link.stderr}"
        )
    return bin_path


_PROBE_C = r"""
/* Host P6 allocation-reuse probe using counting device host_alloc/free hooks. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_exec_core.h"
#include "litenpu_runtime.h"
#include "litenpu_context.h"

#define PROBE_ARG_COUNT              3
#define PROBE_GT16_IO                17u
#define PROBE_GT16_ELEMS             16u
#define PROBE_RESULT_OK              0
#define PROBE_RESULT_FAIL            1
#define PROBE_ZERO                   0u
#define PROBE_ONE                    1u
#define PROBE_TWO                    2u
#define PROBE_THREE                  3u
#define PROBE_FOUR                   4u
#define PROBE_EIGHT                  8u
#define PROBE_BATCH_WARM             4u
#define PROBE_BATCH_N17              17u
#define PROBE_BATCH_N24              24u
#define PROBE_MAX_VARIANTS           4u
#define PROBE_MAX_BATCH              24u
#define PROBE_GUARD_BYTES            32u
#define PROBE_SENTINEL               0xA5u
#define PROBE_MOCK_URI               "mock://"
#define PROBE_CORE_COUNT             1u
#define PROBE_FEATURE_MASK           0xFu
#define PROBE_PATH_CAP               512u
#define PROBE_REL_CAP                128u
#define PROBE_WAIT_TIMEOUT_MS        5000u

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)
#define CHECK(cond, msg) PROBE_CHECK(cond, msg)

/* Counting Device Host Hooks ------------------------------------------------------------------ */

static int    g_count_enabled = 0;
static size_t g_alloc_count = 0u;
static size_t g_alloc_bytes = 0u;
static size_t g_live_count = 0u;

static void probe_count_reset(void)
{
    g_alloc_count = 0u;
    g_alloc_bytes = 0u;
}

static void probe_count_enable(void)
{
    g_count_enabled = 1;
}

static void probe_count_disable(void)
{
    g_count_enabled = 0;
}

static void *probe_host_alloc(void *user_ctx, size_t size, size_t align)
{
    size_t eff_align = sizeof(void *);
    void *ptr = NULL;

    (void)user_ctx;
    if (size == (size_t)PROBE_ZERO) {
        return NULL;
    }
    if (align > eff_align) {
        while (eff_align < align && eff_align <= ((size_t)1u << 20)) {
            eff_align <<= 1u;
        }
        if (eff_align < align) {
            return NULL;
        }
    }
    if (posix_memalign(&ptr, eff_align, size) != 0) {
        return NULL;
    }
    g_live_count += (size_t)PROBE_ONE;
    if (g_count_enabled) {
        g_alloc_count += (size_t)PROBE_ONE;
        g_alloc_bytes += size;
    }
    return ptr;
}

static void probe_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    if (ptr == NULL) {
        return;
    }
    if (g_live_count > (size_t)PROBE_ZERO) {
        g_live_count -= (size_t)PROBE_ONE;
    }
    free(ptr);
}

/* File / Output Helpers ----------------------------------------------------------------------- */

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    *len_out = (size_t)PROBE_ZERO;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        (void)fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > (size_t)PROBE_ZERO
                            ? (size_t)sz : (size_t)PROBE_ONE);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, (size_t)PROBE_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int probe_join(char *dst, size_t cap, const char *dir, const char *rel)
{
    int n;
    if (dst == NULL || cap == (size_t)PROBE_ZERO || dir == NULL || rel == NULL) {
        return PROBE_RESULT_FAIL;
    }
    n = snprintf(dst, cap, "%s/%s", dir, rel);
    return (n > 0 && (size_t)n < cap) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static uint8_t *probe_alloc_out(size_t out_len)
{
    uint8_t *buf = (uint8_t *)malloc(out_len + (size_t)PROBE_GUARD_BYTES);
    if (buf != NULL) {
        memset(buf, (int)PROBE_SENTINEL, out_len + (size_t)PROBE_GUARD_BYTES);
    }
    return buf;
}

static void probe_reset_out(uint8_t *buf, size_t out_len)
{
    memset(buf, (int)PROBE_SENTINEL, out_len + (size_t)PROBE_GUARD_BYTES);
}

static int probe_check_out(const uint8_t *buf, const uint8_t *exp, size_t out_len)
{
    size_t i;
    for (i = (size_t)PROBE_ZERO; i < out_len; ++i) {
        if (buf[i] != exp[i]) {
            return PROBE_RESULT_FAIL;
        }
    }
    for (i = (size_t)PROBE_ZERO; i < (size_t)PROBE_GUARD_BYTES; ++i) {
        if (buf[out_len + i] != (uint8_t)PROBE_SENTINEL) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static size_t probe_align_up(size_t val, size_t align)
{
    return (val + (align - (size_t)PROBE_ONE)) & ~(align - (size_t)PROBE_ONE);
}

/* Fixture / View / Device Helpers ------------------------------------------------------------- */

typedef struct {
    uint8_t *in;
    size_t   in_len;
    uint8_t *exp;
    size_t   exp_len;
} probe_variant_t;

typedef struct {
    uint8_t *pkg;
    size_t   pkg_len;
    probe_variant_t variants[PROBE_MAX_VARIANTS];
    uint8_t *out_bufs[PROBE_MAX_BATCH];
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
} probe_assets_t;

static void probe_free_assets(probe_assets_t *a)
{
    uint32_t i;
    free(a->pkg);
    a->pkg = NULL;
    for (i = PROBE_ZERO; i < PROBE_MAX_VARIANTS; ++i) {
        free(a->variants[i].in);
        free(a->variants[i].exp);
        a->variants[i].in = NULL;
        a->variants[i].exp = NULL;
    }
    for (i = PROBE_ZERO; i < PROBE_MAX_BATCH; ++i) {
        free(a->out_bufs[i]);
        a->out_bufs[i] = NULL;
    }
}

static int probe_load_assets(const char *fixdir, probe_assets_t *a)
{
    char path[PROBE_PATH_CAP];
    char rel[PROBE_REL_CAP];
    uint32_t i;

    memset(a, 0, sizeof(*a));
    if (probe_join(path, sizeof(path), fixdir, "pkg.bin") != PROBE_RESULT_OK) {
        return PROBE_RESULT_FAIL;
    }
    a->pkg = probe_read_file(path, &a->pkg_len);
    if (a->pkg == NULL || a->pkg_len == (size_t)PROBE_ZERO) {
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < PROBE_MAX_VARIANTS; ++i) {
        int n = snprintf(rel, sizeof(rel), "input_%u.bin", i);
        if (n <= 0 || (size_t)n >= sizeof(rel) ||
            probe_join(path, sizeof(path), fixdir, rel) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
        a->variants[i].in = probe_read_file(path, &a->variants[i].in_len);
        n = snprintf(rel, sizeof(rel), "expected_f32_%u.bin", i);
        if (n <= 0 || (size_t)n >= sizeof(rel) ||
            probe_join(path, sizeof(path), fixdir, rel) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
        a->variants[i].exp = probe_read_file(path, &a->variants[i].exp_len);
        if (a->variants[i].in == NULL || a->variants[i].exp == NULL ||
            a->variants[i].exp_len == (size_t)PROBE_ZERO) {
            return PROBE_RESULT_FAIL;
        }
    }
    for (i = PROBE_ZERO; i < PROBE_MAX_BATCH; ++i) {
        a->out_bufs[i] = probe_alloc_out(a->variants[0].exp_len);
        if (a->out_bufs[i] == NULL) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_open_device(litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    int rc;

    *dev_out = NULL;
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = PROBE_CORE_COUNT;
    mcfg.use_zero_onchip = true;
    mcfg.onchip_kb = PROBE_ZERO;
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = 0u;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = PROBE_FEATURE_MASK;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    dcfg.platform_hooks.host_alloc = probe_host_alloc;
    dcfg.platform_hooks.host_free = probe_host_free;
    dcfg.platform_hooks.user_ctx = NULL;
    rc = litenpu_open_uri(PROBE_MOCK_URI, &dcfg, dev_out);
    return rc;
}

static int probe_load_model(
    litenpu_device_t *dev,
    probe_assets_t   *a,
    litenpu_model_t **model_out)
{
    litenpu_model_cfg_t mcfg;
    int rc;

    *model_out = NULL;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(dev, a->pkg, a->pkg_len, &mcfg, model_out);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (litenpu_model_num_inputs(*model_out) != PROBE_ONE ||
        litenpu_model_num_outputs(*model_out) != PROBE_ONE) {
        return PROBE_RESULT_FAIL;
    }
    if (litenpu_model_get_input_info(*model_out, PROBE_ZERO, &a->in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(*model_out, PROBE_ZERO, &a->out_info) != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (a->in_info.byte_size == PROBE_ZERO || a->out_info.byte_size == PROBE_ZERO) {
        return PROBE_RESULT_FAIL;
    }
    if (a->variants[0].exp_len != (size_t)a->out_info.byte_size * sizeof(float)) {
        return PROBE_RESULT_FAIL;
    }
    if (a->variants[0].in_len != (size_t)a->in_info.byte_size) {
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

static int probe_create_ctx(
    const litenpu_model_t *model,
    bool                   enable_cache,
    litenpu_context_t    **ctx_out)
{
    litenpu_context_cfg_t ccfg;
    int rc;

    *ctx_out = NULL;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = (int)LITENPU_FALLBACK_AUTO_CPU;
    ccfg.enable_shape_cache = enable_cache;
    rc = litenpu_model_create_context(model, &ccfg, ctx_out);
    return (rc == LITENPU_OK) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static void probe_make_views(
    const probe_assets_t *a,
    const uint8_t        *in_data,
    uint8_t              *out_data,
    litenpu_tensor_view_t *in_v,
    litenpu_tensor_view_t *out_v)
{
    uint32_t d;

    litenpu_tensor_view_init(in_v);
    in_v->data = (void *)(uintptr_t)in_data;
    in_v->dtype = a->in_info.dtype;
    in_v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    in_v->ndim = a->in_info.ndim;
    for (d = PROBE_ZERO; d < a->in_info.ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        in_v->shape[d] = (int64_t)a->in_info.shape[d];
    }

    litenpu_tensor_view_init(out_v);
    out_v->data = out_data;
    out_v->dtype = (uint8_t)LITENPU_DTYPE_FP32;
    out_v->layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    out_v->ndim = a->out_info.ndim;
    for (d = PROBE_ZERO; d < a->out_info.ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        out_v->shape[d] = (int64_t)a->out_info.shape[d];
    }
}

static int probe_run_async_wait(
    litenpu_context_t     *ctx,
    const probe_assets_t  *a,
    uint32_t               variant_idx,
    uint8_t               *out_buf,
    size_t                 out_len)
{
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_async_handle_t h;
    int rc;

    probe_reset_out(out_buf, out_len);
    memset(&h, 0, sizeof(h));
    probe_make_views(a, a->variants[variant_idx].in, out_buf, &in_v, &out_v);
    rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    rc = litenpu_context_wait(ctx, h, PROBE_WAIT_TIMEOUT_MS, NULL);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    return (probe_check_out(out_buf, a->variants[variant_idx].exp, out_len) == PROBE_RESULT_OK)
        ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static int probe_run_gt16(const char *fixdir)
{
    char path[PROBE_PATH_CAP];
    uint8_t *pkg = NULL;
    uint8_t *in_bytes = NULL;
    uint8_t *exp_bytes = NULL;
    size_t pkg_len = 0u;
    size_t in_len = 0u;
    size_t exp_len = 0u;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_tensor_view_t in_views[PROBE_GT16_IO];
    litenpu_tensor_view_t out_views[PROBE_GT16_IO];
    uint8_t out_buf[PROBE_GT16_IO][PROBE_GT16_ELEMS];
    litenpu_async_handle_t h;
    size_t sync_count = 0u;
    size_t sync_bytes = 0u;
    size_t async_first_count = 0u;
    size_t async_first_bytes = 0u;
    uint32_t i;
    int rc;

    if (probe_join(path, sizeof(path), fixdir, "pkg.bin") != PROBE_RESULT_OK ||
        (pkg = probe_read_file(path, &pkg_len)) == NULL ||
        probe_join(path, sizeof(path), fixdir, "in.bin") != PROBE_RESULT_OK ||
        (in_bytes = probe_read_file(path, &in_len)) == NULL ||
        probe_join(path, sizeof(path), fixdir, "exp.bin") != PROBE_RESULT_OK ||
        (exp_bytes = probe_read_file(path, &exp_len)) == NULL) {
        fprintf(stderr, "FAIL: read gt16 fixtures\n");
        return PROBE_RESULT_FAIL;
    }
    if (in_len != (size_t)PROBE_GT16_IO * (size_t)PROBE_GT16_ELEMS ||
        exp_len != in_len) {
        fprintf(stderr, "FAIL: gt16 fixture sizes\n");
        return PROBE_RESULT_FAIL;
    }
    if (probe_open_device(&dev) != PROBE_RESULT_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open gt16 device\n");
        return PROBE_RESULT_FAIL;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    if (litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) != LITENPU_OK ||
        model == NULL) {
        fprintf(stderr, "FAIL: load gt16 model\n");
        return PROBE_RESULT_FAIL;
    }
    if (litenpu_model_num_inputs(model) != PROBE_GT16_IO ||
        litenpu_model_num_outputs(model) != PROBE_GT16_IO) {
        fprintf(stderr, "FAIL: gt16 model IO count\n");
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < PROBE_GT16_IO; ++i) {
        litenpu_io_info_t in_info;
        litenpu_io_info_t out_info;
        uint32_t d;
        memset(&in_info, 0, sizeof(in_info));
        memset(&out_info, 0, sizeof(out_info));
        if (litenpu_model_get_input_info(model, i, &in_info) != LITENPU_OK ||
            litenpu_model_get_output_info(model, i, &out_info) != LITENPU_OK ||
            in_info.byte_size != PROBE_GT16_ELEMS ||
            out_info.byte_size != PROBE_GT16_ELEMS) {
            fprintf(stderr, "FAIL: gt16 IO info %u\n", i);
            return PROBE_RESULT_FAIL;
        }
        litenpu_tensor_view_init(&in_views[i]);
        in_views[i].data = in_bytes + (size_t)i * (size_t)PROBE_GT16_ELEMS;
        in_views[i].dtype = in_info.dtype;
        in_views[i].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        in_views[i].ndim = in_info.ndim;
        for (d = PROBE_ZERO; d < in_info.ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
            in_views[i].shape[d] = (int64_t)in_info.shape[d];
        }
        litenpu_tensor_view_init(&out_views[i]);
        out_views[i].data = &out_buf[i][0];
        out_views[i].dtype = out_info.dtype;
        out_views[i].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        out_views[i].ndim = out_info.ndim;
        for (d = PROBE_ZERO; d < out_info.ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
            out_views[i].shape[d] = (int64_t)out_info.shape[d];
        }
    }
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = (int)LITENPU_FALLBACK_AUTO_CPU;
    ccfg.enable_shape_cache = true;
    if (litenpu_model_create_context(model, &ccfg, &ctx) != LITENPU_OK ||
        ctx == NULL) {
        fprintf(stderr, "FAIL: create gt16 context\n");
        return PROBE_RESULT_FAIL;
    }

    /* Sync >16 IO executes: zero per-call tracking-list allocations. */
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run(ctx, in_views, PROBE_GT16_IO,
                             out_views, PROBE_GT16_IO, NULL);
    probe_count_disable();
    sync_count = g_alloc_count;
    sync_bytes = g_alloc_bytes;
    CHECK(rc == LITENPU_OK, "gt16 sync rc");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "gt16 sync 0-ULP");
    CHECK(sync_count == (size_t)PROBE_ZERO && sync_bytes == (size_t)PROBE_ZERO,
          "gt16 sync zero per-call alloc");
    probe_count_reset();
    probe_count_enable();
    for (i = PROBE_ZERO; i < PROBE_FOUR; ++i) {
        memset(out_buf, 0, sizeof(out_buf));
        rc = litenpu_context_run(ctx, in_views, PROBE_GT16_IO,
                                 out_views, PROBE_GT16_IO, NULL);
        if (rc != LITENPU_OK ||
            memcmp(out_buf, exp_bytes, exp_len) != 0) {
            rc = PROBE_RESULT_FAIL;
            break;
        }
    }
    probe_count_disable();
    CHECK(rc == PROBE_RESULT_OK, "gt16 sync repeats 0-ULP");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "gt16 sync repeats zero alloc");

    /* Async >16 IO: one-time per-slot tracking lists retained, repeats zero alloc. */
    memset(out_buf, 0, sizeof(out_buf));
    memset(&h, 0, sizeof(h));
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run_async(ctx, in_views, PROBE_GT16_IO,
                                   out_views, PROBE_GT16_IO, &h);
    if (rc == LITENPU_OK) {
        rc = litenpu_context_wait(ctx, h, PROBE_WAIT_TIMEOUT_MS, NULL);
    }
    probe_count_disable();
    async_first_count = g_alloc_count;
    async_first_bytes = g_alloc_bytes;
    CHECK(rc == LITENPU_OK, "gt16 async first rc");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "gt16 async first 0-ULP");
    CHECK(async_first_count == PROBE_TWO &&
          async_first_bytes ==
              (size_t)PROBE_TWO * (size_t)PROBE_GT16_IO * litenpu_exec_core_io_res_size(),
          "gt16 cold async allocates one tracking pair per slot");
    probe_count_reset();
    probe_count_enable();
    for (i = PROBE_ZERO; i < PROBE_FOUR; ++i) {
        memset(out_buf, 0, sizeof(out_buf));
        memset(&h, 0, sizeof(h));
        rc = litenpu_context_run_async(ctx, in_views, PROBE_GT16_IO,
                                       out_views, PROBE_GT16_IO, &h);
        if (rc == LITENPU_OK) {
            rc = litenpu_context_wait(ctx, h, PROBE_WAIT_TIMEOUT_MS, NULL);
        }
        if (rc != LITENPU_OK ||
            memcmp(out_buf, exp_bytes, exp_len) != 0) {
            rc = PROBE_RESULT_FAIL;
            break;
        }
    }
    probe_count_disable();
    CHECK(rc == PROBE_RESULT_OK, "gt16 async repeats 0-ULP");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "gt16 async repeats zero alloc");

    litenpu_context_destroy(ctx);
    ctx = NULL;
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    free(pkg);
    free(in_bytes);
    free(exp_bytes);
    CHECK(g_live_count == (size_t)PROBE_ZERO,
          "gt16 host-hook allocations released on destroy/close");
    printf("PASS P6_ALLOC_REUSE_GT16 sync=%zu/%zu async_first=%zu/%zu 0-ULP\n",
           sync_count, sync_bytes, async_first_count, async_first_bytes);
    return PROBE_RESULT_OK;
}

int main(int argc, char **argv)
{
    probe_assets_t a;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_context_t *ctx_cold = NULL;
    litenpu_context_t *ctx_batch = NULL;
    litenpu_context_t *ctx_nocache = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_tensor_view_t batch_ins[PROBE_MAX_BATCH];
    litenpu_tensor_view_t batch_outs[PROBE_MAX_BATCH];
    litenpu_batch_item_t items[PROBE_MAX_BATCH];
    size_t exp_len;
    size_t staging_need;
    size_t first_count = 0u;
    size_t first_bytes = 0u;
    size_t cold_async_count = 0u;
    size_t cold_async_bytes = 0u;
    size_t cold_batch_count = 0u;
    size_t cold_batch_bytes = 0u;
    size_t batch17_count = 0u;
    size_t batch17_bytes = 0u;
    size_t batch24_count = 0u;
    size_t batch24_bytes = 0u;
    uint32_t i;
    uint32_t n;
    int rc;

    if (argc != PROBE_ARG_COUNT) {
        fprintf(stderr, "usage: %s <fixture_dir>\n", argv[0]);
        return PROBE_RESULT_FAIL;
    }
    if (probe_load_assets(argv[1], &a) != PROBE_RESULT_OK) {
        fprintf(stderr, "FAIL: load fixtures\n");
        return PROBE_RESULT_FAIL;
    }
    exp_len = a.variants[0].exp_len;
    if (probe_open_device(&dev) != PROBE_RESULT_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open mock device\n");
        return PROBE_RESULT_FAIL;
    }
    if (probe_load_model(dev, &a, &model) != PROBE_RESULT_OK || model == NULL) {
        fprintf(stderr, "FAIL: load model\n");
        return PROBE_RESULT_FAIL;
    }
    if (probe_create_ctx(model, true, &ctx) != PROBE_RESULT_OK || ctx == NULL) {
        fprintf(stderr, "FAIL: create context\n");
        return PROBE_RESULT_FAIL;
    }
    staging_need = probe_align_up((size_t)a.out_info.byte_size,
                                  (size_t)LITENPU_ALIGN_BYTES);

    /* 1. Sync staged first call allocates exactly one aligned staging buffer. */
    probe_make_views(&a, a.variants[0].in, a.out_bufs[0], &in_v, &out_v);
    probe_reset_out(a.out_bufs[0], exp_len);
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, NULL);
    probe_count_disable();
    CHECK(rc == LITENPU_OK, "staged sync first rc");
    CHECK(g_alloc_count == (size_t)PROBE_ONE && g_alloc_bytes == staging_need,
          "staged sync first call allocates one aligned staging buffer");
    CHECK(probe_check_out(a.out_bufs[0], a.variants[0].exp, exp_len) == PROBE_RESULT_OK,
          "staged sync first 0-ULP");
    first_count = g_alloc_count;
    first_bytes = g_alloc_bytes;

    /* 2. Repeated sync calls reuse cached staging: zero allocations. */
    probe_count_reset();
    probe_count_enable();
    for (i = PROBE_ZERO; i < PROBE_EIGHT; ++i) {
        uint32_t v = i % PROBE_MAX_VARIANTS;
        probe_reset_out(a.out_bufs[0], exp_len);
        probe_make_views(&a, a.variants[v].in, a.out_bufs[0], &in_v, &out_v);
        rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, NULL);
        if (rc != LITENPU_OK ||
            probe_check_out(a.out_bufs[0], a.variants[v].exp, exp_len) != PROBE_RESULT_OK) {
            break;
        }
    }
    probe_count_disable();
    CHECK(rc == LITENPU_OK, "staged sync repeats rc");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "staged sync repeats zero alloc");
    CHECK(probe_check_out(a.out_bufs[0], a.variants[PROBE_THREE].exp, exp_len) ==
          PROBE_RESULT_OK, "staged sync repeats 0-ULP");

    /* 3. Repeated async requests on warm context reuse staging: zero allocations. */
    probe_count_reset();
    probe_count_enable();
    for (i = PROBE_ZERO; i < PROBE_MAX_VARIANTS; ++i) {
        if (probe_run_async_wait(ctx, &a, i, a.out_bufs[0], exp_len) != PROBE_RESULT_OK) {
            rc = PROBE_RESULT_FAIL;
            break;
        }
        rc = LITENPU_OK;
    }
    probe_count_disable();
    CHECK(rc == LITENPU_OK, "staged async warm repeats 0-ULP");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "staged async warm repeats zero alloc");

    /* 4. Cold-context async allocates one bounded staging buffer, repeats zero. */
    CHECK(probe_create_ctx(model, true, &ctx_cold) == PROBE_RESULT_OK && ctx_cold != NULL,
          "create cold async context");
    probe_count_reset();
    probe_count_enable();
    rc = probe_run_async_wait(ctx_cold, &a, PROBE_ZERO, a.out_bufs[0], exp_len);
    probe_count_disable();
    cold_async_count = g_alloc_count;
    cold_async_bytes = g_alloc_bytes;
    CHECK(rc == PROBE_RESULT_OK, "cold async warm 0-ULP");
    CHECK(cold_async_count == (size_t)PROBE_ONE && cold_async_bytes == staging_need,
          "cold async first call allocates one staging buffer");
    probe_count_reset();
    probe_count_enable();
    for (i = PROBE_ZERO; i < PROBE_MAX_VARIANTS; ++i) {
        if (probe_run_async_wait(ctx_cold, &a, i, a.out_bufs[0], exp_len) != PROBE_RESULT_OK) {
            rc = PROBE_RESULT_FAIL;
            break;
        }
        rc = LITENPU_OK;
    }
    probe_count_disable();
    CHECK(rc == PROBE_RESULT_OK, "cold async repeats 0-ULP");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "cold async repeats zero alloc");
    litenpu_context_destroy(ctx_cold);
    ctx_cold = NULL;

    /* 5. Warm staged batch N=4 reuses cached staging: zero allocations. */
    for (i = PROBE_ZERO; i < PROBE_BATCH_WARM; ++i) {
        probe_reset_out(a.out_bufs[i], exp_len);
        probe_make_views(&a, a.variants[i % PROBE_MAX_VARIANTS].in,
                         a.out_bufs[i], &batch_ins[i], &batch_outs[i]);
        items[i].inputs = &batch_ins[i];
        items[i].num_in = PROBE_ONE;
        items[i].outputs = &batch_outs[i];
        items[i].num_out = PROBE_ONE;
    }
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run_batch(ctx, items, PROBE_BATCH_WARM, PROBE_ZERO, NULL);
    probe_count_disable();
    CHECK(rc == LITENPU_OK, "staged batch N=4 warm rc");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "staged batch N=4 warm zero alloc");
    for (i = PROBE_ZERO; i < PROBE_BATCH_WARM; ++i) {
        CHECK(probe_check_out(a.out_bufs[i],
                              a.variants[i % PROBE_MAX_VARIANTS].exp,
                              exp_len) == PROBE_RESULT_OK, "staged batch N=4 0-ULP");
    }

    /* 6. Cold-context staged batch N=4 allocates one shared staging buffer total. */
    CHECK(probe_create_ctx(model, true, &ctx_batch) == PROBE_RESULT_OK && ctx_batch != NULL,
          "create cold batch context");
    for (i = PROBE_ZERO; i < PROBE_BATCH_WARM; ++i) {
        probe_reset_out(a.out_bufs[i], exp_len);
    }
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run_batch(ctx_batch, items, PROBE_BATCH_WARM, PROBE_ZERO, NULL);
    probe_count_disable();
    cold_batch_count = g_alloc_count;
    cold_batch_bytes = g_alloc_bytes;
    CHECK(rc == LITENPU_OK, "staged cold batch N=4 rc");
    CHECK(cold_batch_count == (size_t)PROBE_ONE && cold_batch_bytes == staging_need,
          "cold staged batch N=4 allocates one shared staging buffer");
    for (i = PROBE_ZERO; i < PROBE_BATCH_WARM; ++i) {
        CHECK(probe_check_out(a.out_bufs[i],
                              a.variants[i % PROBE_MAX_VARIANTS].exp,
                              exp_len) == PROBE_RESULT_OK, "cold staged batch N=4 0-ULP");
    }
    for (i = PROBE_ZERO; i < PROBE_BATCH_WARM; ++i) {
        probe_reset_out(a.out_bufs[i], exp_len);
    }
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run_batch(ctx_batch, items, PROBE_BATCH_WARM, PROBE_ZERO, NULL);
    probe_count_disable();
    CHECK(rc == LITENPU_OK, "staged cold batch N=4 repeat rc");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "cold staged batch N=4 repeat zero alloc");
    for (i = PROBE_ZERO; i < PROBE_BATCH_WARM; ++i) {
        CHECK(probe_check_out(a.out_bufs[i],
                              a.variants[i % PROBE_MAX_VARIANTS].exp,
                              exp_len) == PROBE_RESULT_OK, "cold staged batch repeat 0-ULP");
    }
    litenpu_context_destroy(ctx_batch);
    ctx_batch = NULL;

    /* 7. Batch N>16: context-owned resolved-item buffer allocated once, repeats zero. */
    {
        const uint32_t batch_counts[PROBE_TWO] = { PROBE_BATCH_N17, PROBE_BATCH_N24 };
        uint32_t bi;
        for (bi = PROBE_ZERO; bi < PROBE_TWO; ++bi) {
            n = batch_counts[bi];
            {
        size_t want_bytes = (size_t)n * sizeof(litenpu_batch_item_t);
        for (i = PROBE_ZERO; i < n; ++i) {
            probe_reset_out(a.out_bufs[i], exp_len);
            probe_make_views(&a, a.variants[i % PROBE_MAX_VARIANTS].in,
                             a.out_bufs[i], &batch_ins[i], &batch_outs[i]);
            items[i].inputs = &batch_ins[i];
            items[i].num_in = PROBE_ONE;
            items[i].outputs = &batch_outs[i];
            items[i].num_out = PROBE_ONE;
        }
        probe_count_reset();
        probe_count_enable();
        rc = litenpu_context_run_batch(ctx, items, n, PROBE_ZERO, NULL);
        probe_count_disable();
        if (n == PROBE_BATCH_N17) {
            batch17_count = g_alloc_count;
            batch17_bytes = g_alloc_bytes;
        } else {
            batch24_count = g_alloc_count;
            batch24_bytes = g_alloc_bytes;
        }
        CHECK(rc == LITENPU_OK, "batch >16 first rc");
        CHECK(g_alloc_count == (size_t)PROBE_ONE && g_alloc_bytes == want_bytes,
              "batch >16 first call allocates exact context buffer once");
        for (i = PROBE_ZERO; i < n; ++i) {
            CHECK(probe_check_out(a.out_bufs[i],
                                  a.variants[i % PROBE_MAX_VARIANTS].exp,
                                  exp_len) == PROBE_RESULT_OK, "batch >16 first 0-ULP");
        }
        for (i = PROBE_ZERO; i < n; ++i) {
            probe_reset_out(a.out_bufs[i], exp_len);
        }
        probe_count_reset();
        probe_count_enable();
        rc = litenpu_context_run_batch(ctx, items, n, PROBE_ZERO, NULL);
        probe_count_disable();
        CHECK(rc == LITENPU_OK, "batch >16 repeat rc");
        CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
              "batch >16 repeat zero alloc");
        for (i = PROBE_ZERO; i < n; ++i) {
            CHECK(probe_check_out(a.out_bufs[i],
                                  a.variants[i % PROBE_MAX_VARIANTS].exp,
                                  exp_len) == PROBE_RESULT_OK, "batch >16 repeat 0-ULP");
        }
            }
        }
    }
    /* Smaller >16 batch after 24 reuses the larger context buffer with zero alloc. */
    for (i = PROBE_ZERO; i < PROBE_BATCH_N17; ++i) {
        probe_reset_out(a.out_bufs[i], exp_len);
        probe_make_views(&a, a.variants[i % PROBE_MAX_VARIANTS].in,
                         a.out_bufs[i], &batch_ins[i], &batch_outs[i]);
        items[i].inputs = &batch_ins[i];
        items[i].num_in = PROBE_ONE;
        items[i].outputs = &batch_outs[i];
        items[i].num_out = PROBE_ONE;
    }
    probe_count_reset();
    probe_count_enable();
    rc = litenpu_context_run_batch(ctx, items, PROBE_BATCH_N17, PROBE_ZERO, NULL);
    probe_count_disable();
    CHECK(rc == LITENPU_OK, "batch 17 after 24 rc");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "batch 17 after 24 reuses larger context buffer");

    /* 8. Cache-disabled staged async uses session reusable staging: one alloc then 0. */
    CHECK(probe_create_ctx(model, false, &ctx_nocache) == PROBE_RESULT_OK &&
          ctx_nocache != NULL, "create nocache context");
    probe_count_reset();
    probe_count_enable();
    rc = probe_run_async_wait(ctx_nocache, &a, PROBE_ZERO, a.out_bufs[0], exp_len);
    probe_count_disable();
    CHECK(rc == PROBE_RESULT_OK, "nocache async warm 0-ULP");
    CHECK(g_alloc_count == (size_t)PROBE_ONE && g_alloc_bytes == staging_need,
          "nocache async first call allocates one reusable staging buffer");
    probe_count_reset();
    probe_count_enable();
    for (i = PROBE_ZERO; i < PROBE_MAX_VARIANTS; ++i) {
        if (probe_run_async_wait(ctx_nocache, &a, i, a.out_bufs[0], exp_len) !=
            PROBE_RESULT_OK) {
            rc = PROBE_RESULT_FAIL;
            break;
        }
        rc = LITENPU_OK;
    }
    probe_count_disable();
    CHECK(rc == PROBE_RESULT_OK, "nocache async repeats 0-ULP");
    CHECK(g_alloc_count == (size_t)PROBE_ZERO && g_alloc_bytes == (size_t)PROBE_ZERO,
          "nocache async repeats zero alloc");
    litenpu_context_destroy(ctx_nocache);
    ctx_nocache = NULL;

    litenpu_context_destroy(ctx);
    ctx = NULL;
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    probe_free_assets(&a);
    CHECK(g_live_count == (size_t)PROBE_ZERO,
          "all device host-hook allocations released on destroy/close");

    printf("PASS P6_ALLOC_REUSE sync_first=%zu/%zu cold_async=%zu/%zu "
           "cold_batch4=%zu/%zu batch17=%zu/%zu batch24=%zu/%zu 0-ULP\n",
           first_count, first_bytes, cold_async_count, cold_async_bytes,
           cold_batch_count, cold_batch_bytes, batch17_count, batch17_bytes,
           batch24_count, batch24_bytes);
    return probe_run_gt16(argv[2]);
}
"""


class TestRuntimeAllocReuse(unittest.TestCase):
    """P6 staged/batch heap-allocation reuse verification (host C probe)."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.fixture_meta = _build_staged_fixture(_FIXTURE_DIR)
        cls.gt16_meta = _build_gt16_fixture(_FIXTURE_DIR / "gt16")
        cls.cc = _find_c_compiler()
        cls.probe_src = _WORK_DIR / "alloc_reuse_probe.c"
        cls.probe_src.write_text(_PROBE_C, encoding="utf-8")
        cls.probe = _compile_probe(cls.cc, _WORK_DIR, cls.probe_src)

    def test_01_staged_sync_async_batch_and_gt16_zero_alloc_0ulp(self) -> None:
        self.assertEqual(self.fixture_meta["num_variants"], _NUM_VARIANTS)
        self.assertEqual(self.gt16_meta["io_count"], 17)
        proc = subprocess.run(
            [str(self.probe), str(_FIXTURE_DIR), str(_FIXTURE_DIR / "gt16")],
            capture_output=True,
            text=True,
            timeout=120,
            env=get_tool_env(include_vivado=False),
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"alloc reuse probe failed\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("PASS P6_ALLOC_REUSE", proc.stdout)
        self.assertIn("PASS P6_ALLOC_REUSE_GT16", proc.stdout)


if __name__ == "__main__":
    unittest.main()
