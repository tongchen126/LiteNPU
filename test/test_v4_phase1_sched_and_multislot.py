#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 1 comprehensive verification: static baremetal pools, O(1) slots, watchdog, multi-slot async/batch/BO-view."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
)
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder

def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


def _sanitizer_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


def _compile_c_binary(
    work_dir: Path,
    bin_name: str,
    harness_c: Path,
    include_linux_platform: bool,
    extra_c_flags: list[str] | None = None,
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

    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = [
        bak_dir / "backend_mock.c",
        bak_dir / "mock_tile_exec.c",
    ]
    if include_linux_platform:
        backend_srcs.extend([
            bak_dir / "linux_platform.c",
            bak_dir / "linux_file_io.c",
        ])

    all_srcs = [harness_c] + common_srcs + backend_srcs

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent == bak_dir
        cmd = [
            cc,
            "-std=gnu99" if is_backend else "-std=c99",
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
            *(extra_c_flags or []),
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            f"-I{bak_dir}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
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


def _build_gemm_model(
    rng: np.random.Generator,
    name: str,
    m_rows: int,
    k_dim: int,
    n_out: int,
    hidden_dim: int | None = None,
) -> onnx.ModelProto:
    b = OnnxQDQGraphBuilder(name, act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.04, -3)

    def _add_gemm(inp: str, tag: str, k_in: int, n_cols: int, out_scale: float, out_zp: int) -> str:
        w_fp = (rng.standard_normal((k_in, n_cols)) * 0.15).astype(np.float32)
        sc_w = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp_w = np.zeros((n_cols,), dtype=np.int8)
        w_q = np.clip(np.rint(w_fp / sc_w[None, :]), -127, 127).astype(np.int8)
        b.nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [b.const(f"{tag}_wq", w_q), b.const(f"{tag}_ws", sc_w), b.const(f"{tag}_wz", zp_w)],
                [f"{tag}_wdq"],
                axis=1,
            )
        )
        bias = b.const(f"{tag}_bias", (rng.standard_normal((n_cols,)) * 0.05).astype(np.float32))
        b.nodes.append(
            helper.make_node("Gemm", [inp, f"{tag}_wdq", bias], [f"{tag}_mm"])
        )
        return b.qdq(f"{tag}_mm", tag, out_scale, out_zp)

    if hidden_dim is None:
        out_name = _add_gemm(x_dq, "g0", k_dim, n_out, 0.05, 0)
    else:
        h_name = _add_gemm(x_dq, "g0", k_dim, hidden_dim, 0.045, -2)
        out_name = _add_gemm(h_name, "g1", hidden_dim, n_out, 0.05, 0)

    g = helper.make_graph(
        b.nodes,
        name,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, k_dim])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [m_rows, n_out])],
        initializer=b.inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(m)
    return m


def _compile_gemm_and_vectors(
    out_dir: Path,
    tag: str,
    model: onnx.ModelProto,
    rng: np.random.Generator,
    m_rows: int,
    k_dim: int,
    batch_count: int,
) -> tuple[Path, Path, Path, Path, float, int, float, int]:
    hw = HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        features=HWFeature.FULL,
        onchip_arena_bytes=0,
    )
    compiled = compile_onnx_to_package(model, hw_config=hw)
    pkg_path = out_dir / f"{tag}.pkg.bin"
    pkg_path.write_bytes(compiled.pkg_bytes)

    in_scale = float(compiled.graph_ir.input_scale)
    in_zp = int(compiled.graph_ir.input_zp)
    out_scale = float(compiled.graph_ir.output_scale)
    out_zp = int(compiled.graph_ir.output_zp)
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw)

    in_frames: list[np.ndarray] = []
    out_frames: list[np.ndarray] = []
    fp32_in_frames: list[np.ndarray] = []
    for _ in range(batch_count):
        x_q = rng.integers(-64, 64, size=(m_rows, k_dim), dtype=np.int8)
        in_frames.append(x_q)
        fp32_in_frames.append((x_q.astype(np.float32) - float(in_zp)) * in_scale)
        y_q = np.ascontiguousarray(emu.run(x_q)).view(np.uint8).reshape(-1).copy()
        out_frames.append(y_q)

    in_bin = out_dir / f"{tag}_in.bin"
    out_bin = out_dir / f"{tag}_golden.bin"
    fp32_in_bin = out_dir / f"{tag}_fp32_in.bin"
    in_bin.write_bytes(np.stack(in_frames, axis=0).tobytes())
    out_bin.write_bytes(np.stack(out_frames, axis=0).tobytes())
    fp32_in_bin.write_bytes(np.stack(fp32_in_frames, axis=0).astype(np.float32).tobytes())
    return pkg_path, in_bin, out_bin, fp32_in_bin, in_scale, in_zp, out_scale, out_zp


_BAREMETAL_STATIC_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"
#include "litenpu_internal.h"

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

int main(int argc, char **argv)
{
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u;
    uint8_t *pkg = NULL, *in_buf = NULL, *gold_buf = NULL;
    uint8_t out_buf[4096];
    uint8_t batch_in[4096];
    uint8_t batch_out[4096];
    size_t sched_pool_bytes;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *m1 = NULL, *m2 = NULL, *m3 = NULL;
    litenpu_runner_t *r1 = NULL, *r2 = NULL;
    litenpu_session_t *s1 = NULL, *s2 = NULL, *s3 = NULL;
    litenpu_delegate_t *d1 = NULL, *d2 = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t in_v, out_v;
    litenpu_async_handle_t ah;
    litenpu_batch_item_t b_items[4];
    litenpu_tensor_view_t b_ins[4], b_outs[4];
    litenpu_run_stats_t stats;
    uint32_t i;
    int rc;

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <pkg> <in> <gold>\n", argv[0]);
        return 2;
    }

    if (LITENPU_DEFAULT_MAX_DEVICES != 1u ||
        LITENPU_DEFAULT_BO_SLOTS != 64u ||
        LITENPU_DEFAULT_JOB_SLOTS != 32u ||
        LITENPU_DEFERRED_QUEUE_CAP != 4u ||
        LITENPU_DEFERRED_DESC_CAP != 0u) {
        fprintf(stderr, "FAIL: baremetal scheduler pool macros mismatch\n");
        return 10;
    }

    sched_pool_bytes = sizeof(struct litenpu_device) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t)) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t));
    if (sched_pool_bytes > 16384u) {
        fprintf(stderr, "FAIL: sizeof(device)+static pools=%zu > 16384\n", sched_pool_bytes);
        return 11;
    }

    pkg = read_file_bytes(argv[1], &pkg_len);
    in_buf = read_file_bytes(argv[2], &in_len);
    gold_buf = read_file_bytes(argv[3], &gold_len);
    if (pkg == NULL || in_buf == NULL || gold_buf == NULL) {
        free(pkg); free(in_buf); free(gold_buf);
        return 12;
    }

    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_uri("mock://?cores=1&features=0x1f&onchip_kb=0", &dcfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open_uri rc=%d\n", rc);
        free(pkg); free(in_buf); free(gold_buf);
        return 13;
    }

    /* Check static runner slot cap == 1u under LITENPU_PROFILE_BAREMETAL=1 */
    rc = litenpu_runner_create(dev, pkg, pkg_len, NULL, &r1);
    if (rc != LITENPU_OK || r1 == NULL) {
        fprintf(stderr, "FAIL: runner_create r1 rc=%d\n", rc);
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        return 14;
    }
    rc = litenpu_runner_create(dev, pkg, pkg_len, NULL, &r2);
    if (rc != LITENPU_ERR_POOL_EXHAUSTED) {
        fprintf(stderr, "FAIL: expected POOL_EXHAUSTED for 2nd baremetal runner, got rc=%d\n", rc);
        if (r2 != NULL) litenpu_runner_destroy(r2);
        litenpu_runner_destroy(r1);
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        return 15;
    }
    litenpu_runner_destroy(r1);
    r1 = NULL;

    /* Check static model slot cap == 2u */
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &m1);
    rc |= litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &m2);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: load 2 static models rc=%d\n", rc);
        return 16;
    }
    if (litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &m3) != LITENPU_ERR_POOL_EXHAUSTED) {
        fprintf(stderr, "FAIL: expected 3rd static model to fail POOL_EXHAUSTED\n");
        return 17;
    }

    /* Create session s1 (claims the 1 static runner slot) */
    rc = litenpu_session_create(m1, NULL, &s1);
    if (rc != LITENPU_OK || s1 == NULL) {
        fprintf(stderr, "FAIL: session_create s1 rc=%d\n", rc);
        return 18;
    }
    if (litenpu_session_create(m2, NULL, &s2) != LITENPU_ERR_POOL_EXHAUSTED) {
        fprintf(stderr, "FAIL: expected 2nd static session to fail on runner slot cap=1\n");
        return 19;
    }
    (void)s3;

    (void)litenpu_model_get_input_info(m1, 0u, &in_info);
    (void)litenpu_model_get_output_info(m1, 0u, &out_info);

    /* Zero-malloc session_run */
    memset(out_buf, 0, sizeof(out_buf));
    litenpu_tensor_view_init(&in_v);
    in_v.data = in_buf;
    in_v.dtype = in_info.dtype;
    in_v.ndim = 2u;
    in_v.shape[0] = 16;
    in_v.shape[1] = 32;

    litenpu_tensor_view_init(&out_v);
    out_v.data = out_buf;
    out_v.dtype = out_info.dtype;
    out_v.ndim = 2u;
    out_v.shape[0] = 16;
    out_v.shape[1] = 16;

    rc = litenpu_session_run(s1, &in_v, 1u, &out_v, 1u, &stats);
    if (rc != LITENPU_OK || memcmp(out_buf, gold_buf, out_info.byte_size) != 0) {
        fprintf(stderr, "FAIL: baremetal static session_run rc=%d or 0-ULP mismatch\n", rc);
        return 20;
    }

    /* Zero-malloc session_run_async + poll + wait */
    memset(out_buf, 0, sizeof(out_buf));
    rc = litenpu_session_run_async(s1, &in_v, 1u, &out_v, 1u, &ah);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: baremetal session_run_async rc=%d\n", rc);
        return 21;
    }
    rc = litenpu_session_poll(s1, ah);
    if (rc < 0) {
        fprintf(stderr, "FAIL: baremetal session_poll rc=%d\n", rc);
        return 22;
    }
    rc = litenpu_session_wait(s1, ah, 0u, &stats);
    if (rc != LITENPU_OK || memcmp(out_buf, gold_buf, out_info.byte_size) != 0) {
        fprintf(stderr, "FAIL: baremetal session_wait rc=%d or 0-ULP mismatch\n", rc);
        return 23;
    }

    /* Zero-malloc session_run_batch & bm_model_run_batch */
    for (i = 0u; i < 4u; ++i) {
        memcpy(batch_in + (i * in_info.byte_size), in_buf + (i * in_info.byte_size), in_info.byte_size);
        b_ins[i] = in_v;
        b_ins[i].data = batch_in + (i * in_info.byte_size);
        b_outs[i] = out_v;
        b_outs[i].data = batch_out + (i * out_info.byte_size);
        b_items[i].inputs = &b_ins[i];
        b_items[i].num_in = 1u;
        b_items[i].outputs = &b_outs[i];
        b_items[i].num_out = 1u;
    }
    memset(batch_out, 0, sizeof(batch_out));
    rc = litenpu_session_run_batch(s1, b_items, 4u, 0u, &stats);
    if (rc != LITENPU_OK || memcmp(batch_out, gold_buf, 4u * out_info.byte_size) != 0) {
        fprintf(stderr, "FAIL: baremetal session_run_batch rc=%d or 0-ULP mismatch\n", rc);
        return 24;
    }

    memset(batch_out, 0, sizeof(batch_out));
    rc = litenpu_bm_model_run_batch(s1, batch_in, 4u, in_info.byte_size, batch_out, out_info.byte_size, &stats);
    if (rc != LITENPU_OK || memcmp(batch_out, gold_buf, 4u * out_info.byte_size) != 0) {
        fprintf(stderr, "FAIL: baremetal bm_model_run_batch rc=%d or 0-ULP mismatch\n", rc);
        return 25;
    }

    litenpu_session_destroy(s1);
    litenpu_model_destroy(m2);
    litenpu_model_destroy(m1);
    litenpu_close(dev);

    /* Check static delegate slot cap == 1u */
    rc = litenpu_delegate_init("mock://?cores=1&features=0x1f&onchip_kb=0", pkg, pkg_len, NULL, &d1);
    if (rc != LITENPU_OK || d1 == NULL) {
        fprintf(stderr, "FAIL: delegate_init d1 rc=%d\n", rc);
        return 26;
    }
    if (litenpu_delegate_init("mock://?cores=1&features=0x1f&onchip_kb=0", pkg, pkg_len, NULL, &d2) == LITENPU_OK) {
        fprintf(stderr, "FAIL: expected 2nd baremetal delegate to fail\n");
        litenpu_delegate_destroy(d2);
        return 27;
    }
    litenpu_delegate_destroy(d1);

    free(pkg);
    free(in_buf);
    free(gold_buf);
    printf("PASS baremetal_static_all sched_pool_bytes=%zu\n", sched_pool_bytes);
    return 0;
}
"""

_WRAP_SCHED_WATCHDOG_C = r"""
#include <stdio.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

typedef struct {
    void     *inner_bctx;
    uint64_t  fake_now_us;
    uint32_t  hold_mask;
    uint32_t  hold_rptr[LITENPU_MAX_CORES];
    uint32_t  hold_seq[LITENPU_MAX_CORES];
    uint32_t  held_wptr[LITENPU_MAX_CORES];
    uint8_t   has_held_wptr[LITENPU_MAX_CORES];
    uint32_t  prog_perf_mask;
    uint32_t  fake_perf[LITENPU_MAX_CORES];
} wrap_ctx_t;

static const litenpu_backend_ops_t *g_inner_ops = NULL;

static uint32_t wrap_get_num_cores(void *bctx)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->get_num_cores(w->inner_bctx);
}

static int wrap_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->get_core_topology(w->inner_bctx, core_id, out);
}

static uint32_t wrap_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    if ((w->hold_mask & (1u << core_id)) != 0u) {
        if (reg_offset == LITENPU_REG_CMDQ_RPTR) {
            return w->hold_rptr[core_id];
        }
        if (reg_offset == LITENPU_REG_CMDQ_COMPLETED_SEQ) {
            return w->hold_seq[core_id];
        }
        if (reg_offset == LITENPU_REG_PERF_CYCLES) {
            if ((w->prog_perf_mask & (1u << core_id)) != 0u) {
                w->fake_perf[core_id] += 10u;
            }
            return w->fake_perf[core_id];
        }
        if (reg_offset == LITENPU_REG_STATUS) {
            return LITENPU_STATUS_BUSY;
        }
        if (reg_offset == LITENPU_REG_CMDQ_STATUS) {
            return LITENPU_CMDQ_STATUS_BUSY;
        }
    }
    return g_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    if ((reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_SOFT_RESET) != 0u) ||
        (reg_offset == LITENPU_REG_CMDQ_CTRL && val != 0u)) {
        w->hold_mask             &= ~(1u << core_id);
        w->prog_perf_mask        &= ~(1u << core_id);
        w->has_held_wptr[core_id] = 0u;
    }
    if ((w->hold_mask & (1u << core_id)) != 0u && reg_offset == LITENPU_REG_CMDQ_WPTR) {
        w->held_wptr[core_id]     = val;
        w->has_held_wptr[core_id] = 1u;
        return;
    }
    g_inner_ops->reg_write32(w->inner_bctx, core_id, reg_offset, val);
}

static int wrap_mem_alloc64(void *bctx, uint64_t size, uint64_t align, litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->mem_alloc64(w->inner_bctx, size, align, dev_addr_out, host_ptr_out);
}

static void wrap_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    g_inner_ops->mem_free64(w->inner_bctx, dev_addr, host_ptr, size);
}

static int wrap_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size, uint32_t dir)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static uint64_t wrap_now_us(void *bctx)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    w->fake_now_us += 1000ULL;
    return w->fake_now_us;
}

static const litenpu_backend_ops_t g_wrap_ops = {
    "wrap_mock",
    NULL,
    NULL,
    wrap_get_num_cores,
    wrap_get_core_topology,
    wrap_reg_read32,
    wrap_reg_write32,
    wrap_mem_alloc64,
    wrap_mem_free64,
    wrap_mem_sync64,
    NULL,
    wrap_now_us
};

static void wrap_hold_core(wrap_ctx_t *w, uint32_t core_id, bool progressing)
{
    w->hold_rptr[core_id]     = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    w->hold_seq[core_id]      = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    w->has_held_wptr[core_id] = 0u;
    w->hold_mask             |= (1u << core_id);
    if (progressing) {
        w->prog_perf_mask |= (1u << core_id);
    } else {
        w->prog_perf_mask &= ~(1u << core_id);
    }
}

static void wrap_release_core(wrap_ctx_t *w, uint32_t core_id)
{
    w->hold_mask      &= ~(1u << core_id);
    w->prog_perf_mask &= ~(1u << core_id);
    if (w->has_held_wptr[core_id]) {
        w->has_held_wptr[core_id] = 0u;
        g_inner_ops->reg_write32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_WPTR, w->held_wptr[core_id]);
    }
}

int main(void)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_t *dev = NULL;
    litenpu_device_stats_t dstats;
    litenpu_sched_stats_t sstats;
    litenpu_hw_tile_desc_t descs[4];
    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t bld;
    litenpu_core_caps_t caps0;
    litenpu_submit_opts_t opts;
    litenpu_fence_t inflight[8];
    litenpu_fence_t first_fence;
    litenpu_fence_t wf;
    wrap_ctx_t wctx;
    void *inner_bctx = NULL;
    uint32_t i;
    int rc;

    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open("mock://?cores=2&features=0x1f&onchip_kb=0", NULL, &inner_bctx);
    if (rc != LITENPU_OK) {
        return 2;
    }
    memset(&wctx, 0, sizeof(wctx));
    wctx.inner_bctx = inner_bctx;

    litenpu_device_cfg_init_default(&cfg);
    cfg.watchdog_stall_ms = 20u;
    rc = litenpu_open_with_backend(&g_wrap_ops, &wctx, false, &cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        g_inner_ops->close(inner_bctx);
        return 3;
    }

    (void)litenpu_get_core_caps(dev, 0u, &caps0);
    (void)litenpu_cmd_graph_init(&graph, descs, 4u, NULL, 0u);
    (void)litenpu_cmd_builder_init_graph(&bld, &caps0, &graph);
    (void)litenpu_emit_nop_fence(&bld, true);
    (void)litenpu_cmd_graph_finalize(&graph, true);

    /* 1. Concurrent in-flight active_jobs & peak_qdepth >= 2 check */
    wrap_hold_core(&wctx, 0u, true);
    wrap_hold_core(&wctx, 1u, true);
    litenpu_submit_opts_init_default(&opts);
    for (i = 0u; i < 8u; ++i) {
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &inflight[i]);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: concurrent submit %u rc=%d\n", i, rc);
            return 10;
        }
    }
    (void)litenpu_get_device_stats(dev, &dstats);
    (void)litenpu_get_sched_stats(dev, &sstats);
    if (dstats.active_jobs != 8u || dstats.peak_qdepth < 2u ||
        sstats.cores[0].peak_in_flight_descs < 2u || sstats.cores[1].peak_in_flight_descs < 2u) {
        fprintf(stderr, "FAIL: active_jobs=%u peak_qdepth=%u c0=%u c1=%u\n",
                dstats.active_jobs, dstats.peak_qdepth,
                sstats.cores[0].peak_in_flight_descs, sstats.cores[1].peak_in_flight_descs);
        return 11;
    }
    wrap_release_core(&wctx, 0u);
    wrap_release_core(&wctx, 1u);
    for (i = 0u; i < 8u; ++i) {
        rc = litenpu_wait(dev, inflight[i], 50u);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: concurrent wait %u rc=%d\n", i, rc);
            return 12;
        }
    }

    /* 2. 5000 submit/retire stress test on 32 job slots (window of 8 in-flight) */
    memset(&first_fence, 0, sizeof(first_fence));
    for (i = 0u; i < 5000u; ++i) {
        uint32_t slot = i & 7u;
        if (i >= 8u) {
            rc = litenpu_wait(dev, inflight[slot], 50u);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL: stress wait %u rc=%d\n", i, rc);
                return 13;
            }
        }
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &inflight[slot]);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: stress submit %u rc=%d\n", i, rc);
            return 14;
        }
        if (i == 0u) {
            first_fence = inflight[slot];
        }
    }
    for (i = 0u; i < 8u; ++i) {
        rc = litenpu_wait(dev, inflight[i], 50u);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: stress drain %u rc=%d\n", i, rc);
            return 15;
        }
    }

    /* Retired old fence poll after 5000 slot recyclings must still return POLL_DONE */
    if (litenpu_poll(dev, first_fence) != LITENPU_POLL_DONE) {
        fprintf(stderr, "FAIL: retired old fence mis-routed!\n");
        return 16;
    }
    (void)litenpu_get_device_stats(dev, &dstats);
    if (dstats.completed_jobs != 5008ULL || dstats.active_jobs != 0u || dstats.peak_qdepth < 2u) {
        fprintf(stderr, "FAIL: stress stats comp=%llu active=%u pq=%u\n",
                (unsigned long long)dstats.completed_jobs, dstats.active_jobs, dstats.peak_qdepth);
        return 17;
    }

    /* 3a. Progress-based watchdog: slow-progressing core -> TIMEOUT with 0 resets, then recovers to OK */
    wrap_hold_core(&wctx, 0u, true);
    opts.preferred_core = 0u;
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &wf);
    if (rc != LITENPU_OK) {
        return 18;
    }
    rc = litenpu_wait(dev, wf, 10u);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_ERR_HAL_TIMEOUT || dstats.watchdog_resets != 0u) {
        fprintf(stderr, "FAIL: slow-progress expected TIMEOUT + 0 resets, got rc=%d resets=%u\n",
                rc, dstats.watchdog_resets);
        return 19;
    }
    wrap_release_core(&wctx, 0u);
    rc = litenpu_wait(dev, wf, 50u);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_OK || dstats.watchdog_resets != 0u) {
        fprintf(stderr, "FAIL: slow-progress follow-up wait expected OK + 0 resets, got rc=%d resets=%u\n",
                rc, dstats.watchdog_resets);
        return 20;
    }

    /* 3b. Progress-based watchdog: truly stalled core -> isolated single-core soft_reset + recovery */
    wrap_hold_core(&wctx, 0u, false);
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &wf);
    if (rc != LITENPU_OK) {
        return 21;
    }
    rc = litenpu_wait(dev, wf, 30u);
    (void)litenpu_get_device_stats(dev, &dstats);
    (void)litenpu_get_sched_stats(dev, &sstats);
    if (rc != LITENPU_ERR_HAL_TIMEOUT ||
        dstats.watchdog_resets != 1u ||
        sstats.cores[0].watchdog_resets != 1u ||
        sstats.cores[1].watchdog_resets != 0u ||
        sstats.cores[0].reset_epoch != 1u ||
        sstats.cores[1].reset_epoch != 0u) {
        fprintf(stderr, "FAIL: stalled watchdog isolation mismatch rc=%d tot=%u c0=%u c1=%u e0=%u e1=%u\n",
                rc, dstats.watchdog_resets,
                sstats.cores[0].watchdog_resets, sstats.cores[1].watchdog_resets,
                sstats.cores[0].reset_epoch, sstats.cores[1].reset_epoch);
        return 22;
    }
    wrap_release_core(&wctx, 0u);
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &wf);
    if (rc == LITENPU_OK) {
        rc = litenpu_wait(dev, wf, 50u);
    }
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: post-watchdog recovery run rc=%d\n", rc);
        return 23;
    }

    litenpu_close(dev);
    g_inner_ops->close(inner_bctx);
    printf("PASS sched_and_watchdog_all\n");
    return 0;
}
"""

_MULTISLOT_RUN_C = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int run_suite_for_uri(
    const char *uri,
    uint32_t    expected_cores,
    uint32_t    expected_slots,
    uint32_t    is_device_local,
    const char *pkg_path,
    const char *in_path,
    const char *gold_path,
    const char *fp32_in_path,
    float       in_scale,
    int32_t     in_zp,
    float       out_scale,
    int32_t     out_zp,
    uint32_t    batch_cnt,
    uint32_t    expect_min_qdepth)
{
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u, fp32_len = 0u;
    uint8_t *pkg = read_file_bytes(pkg_path, &pkg_len);
    uint8_t *in_buf = read_file_bytes(in_path, &in_len);
    uint8_t *gold_buf = read_file_bytes(gold_path, &gold_len);
    uint8_t *fp32_buf = read_file_bytes(fp32_in_path, &fp32_len);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_bo_t *user_in_bo = NULL, *user_out_bo = NULL;
    litenpu_bo_t *batch_in_bo = NULL, *batch_out_bo = NULL;
    litenpu_bo_t *pad_in_bo = NULL, *pad_out_bo = NULL;
    litenpu_device_stats_t dstats;
    litenpu_run_stats_t stats;
    uint32_t b, c;
    int rc;

    if (pkg == NULL || in_buf == NULL || gold_buf == NULL || fp32_buf == NULL) {
        free(pkg); free(in_buf); free(gold_buf); free(fp32_buf);
        return 100;
    }

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL(%s): open_uri rc=%d\n", uri, rc);
        return 101;
    }

    /* Direct runner multi-slot & run_batch_bo checks */
    rc = litenpu_runner_create(dev, pkg, pkg_len, NULL, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL(%s): runner_create rc=%d\n", uri, rc);
        return 102;
    }
    if (litenpu_runner_num_arena_slots(runner) != expected_slots ||
        !litenpu_runner_is_pure_hw_single_seg(runner)) {
        fprintf(stderr, "FAIL(%s): slots=%u (exp %u) pure_hw=%d\n",
                uri, litenpu_runner_num_arena_slots(runner), expected_slots,
                (int)litenpu_runner_is_pure_hw_single_seg(runner));
        return 103;
    }
    (void)litenpu_runner_get_input_info(runner, 0u, &in_info);
    (void)litenpu_runner_get_output_info(runner, 0u, &out_info);

    /* Padded 64B stride batch BO test */
    {
        uint32_t in_stride = in_info.byte_size + 64u;
        uint32_t out_stride = out_info.byte_size + 64u;
        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * in_stride, &pad_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * out_stride, &pad_out_bo);
        if (rc != LITENPU_OK) return 104;

        for (b = 0u; b < batch_cnt; ++b) {
            memcpy((uint8_t *)litenpu_bo_host_ptr(pad_in_bo) + (size_t)b * in_stride,
                   in_buf + (size_t)b * in_info.byte_size, in_info.byte_size);
        }
        memset(litenpu_bo_host_ptr(pad_out_bo), 0, (size_t)batch_cnt * out_stride);
        rc = litenpu_runner_run_batch_bo(runner, pad_in_bo, in_stride, pad_out_bo, out_stride,
                                         batch_cnt, 0u, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo(padded) rc=%d\n", uri, rc);
            return 105;
        }
        for (b = 0u; b < batch_cnt; ++b) {
            const uint8_t *got = (const uint8_t *)litenpu_bo_host_ptr(pad_out_bo) + (size_t)b * out_stride;
            const uint8_t *exp = gold_buf + (size_t)b * out_info.byte_size;
            if (memcmp(got, exp, out_info.byte_size) != 0) {
                fprintf(stderr, "FAIL(%s): runner_run_batch_bo(padded) 0-ULP mismatch frame %u\n", uri, b);
                return 106;
            }
        }
        litenpu_bo_free(dev, pad_in_bo);
        litenpu_bo_free(dev, pad_out_bo);
    }

    /* Packed stride batch BO test (also tests DMA_COHERENT_IO when !device_local) */
    {
        uint32_t bflags = (is_device_local == 0u) ? LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : 0u;
        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * in_info.byte_size, &batch_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * out_info.byte_size, &batch_out_bo);
        if (rc != LITENPU_OK) return 107;
        memcpy(litenpu_bo_host_ptr(batch_in_bo), in_buf, (size_t)batch_cnt * in_info.byte_size);
        memset(litenpu_bo_host_ptr(batch_out_bo), 0, (size_t)batch_cnt * out_info.byte_size);

        rc = litenpu_runner_run_batch_bo(runner, batch_in_bo, in_info.byte_size,
                                         batch_out_bo, out_info.byte_size, batch_cnt, bflags, &stats);
        if (rc != LITENPU_OK ||
            memcmp(litenpu_bo_host_ptr(batch_out_bo), gold_buf, (size_t)batch_cnt * out_info.byte_size) != 0) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo(packed) rc=%d or 0-ULP mismatch\n", uri, rc);
            return 108;
        }
        litenpu_bo_free(dev, batch_in_bo);
        litenpu_bo_free(dev, batch_out_bo);
    }
    litenpu_runner_destroy(runner);
    runner = NULL;

    /* Session tests: tensor_view.bo (offset 0 & >0), run_async/poll/wait, run_batch, bm_run_batch */
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model);
    if (rc != LITENPU_OK) return 109;
    rc = litenpu_session_create(model, NULL, &sess);
    if (rc != LITENPU_OK) return 110;

    /* A. tensor_view.bo with bo_offset == 0 and bo_offset == 128 (> 0, data == NULL!) */
    rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 128u + in_info.byte_size, &user_in_bo);
    rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 128u + out_info.byte_size, &user_out_bo);
    if (rc != LITENPU_OK) return 111;

    {
        uint64_t offs[2] = { 0ULL, 128ULL };
        uint32_t oi;
        for (oi = 0u; oi < 2u; ++oi) {
            litenpu_tensor_view_t inv, outv;
            memcpy((uint8_t *)litenpu_bo_host_ptr(user_in_bo) + offs[oi], in_buf, in_info.byte_size);
            memset((uint8_t *)litenpu_bo_host_ptr(user_out_bo) + offs[oi], 0, out_info.byte_size);

            litenpu_tensor_view_init(&inv);
            inv.bo        = user_in_bo;
            inv.bo_offset = offs[oi];
            inv.dtype     = in_info.dtype;
            inv.ndim      = 2u;
            inv.shape[0]  = 16;
            inv.shape[1]  = 32;

            litenpu_tensor_view_init(&outv);
            outv.bo        = user_out_bo;
            outv.bo_offset = offs[oi];
            outv.dtype     = out_info.dtype;
            outv.ndim      = 2u;
            outv.shape[0]  = 16;
            outv.shape[1]  = 16;

            rc = litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats);
            if (rc != LITENPU_OK ||
                memcmp((const uint8_t *)litenpu_bo_host_ptr(user_out_bo) + offs[oi],
                       gold_buf, out_info.byte_size) != 0) {
                fprintf(stderr, "FAIL(%s): session_run(bo_offset=%llu) rc=%d or 0-ULP mismatch\n",
                        uri, (unsigned long long)offs[oi], rc);
                return 112;
            }
        }
    }
    /* Must free cleanly with zero subview refcount leaks before session_destroy! */
    if (litenpu_bo_free(dev, user_in_bo) != LITENPU_OK ||
        litenpu_bo_free(dev, user_out_bo) != LITENPU_OK) {
        fprintf(stderr, "FAIL(%s): bo_free after session_run(bo_offset) failed (refcount leak!)\n", uri);
        return 113;
    }

    /* B. Concurrent session_run_async + poll + wait (BO with bo_offset > 0 + FP32 host views) */
    {
        uint32_t W = expected_slots;
        litenpu_bo_t *async_in_bo = NULL, *async_out_bo = NULL;
        litenpu_tensor_view_t a_ins[8], a_outs[8];
        litenpu_async_handle_t a_handles[8];
        uint32_t stride_in = in_info.byte_size + 64u;
        uint32_t stride_out = out_info.byte_size + 64u;
        float fp32_out[8][256];

        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)W * stride_in, &async_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)W * stride_out, &async_out_bo);
        if (rc != LITENPU_OK) return 114;

        for (b = 0u; b < W; ++b) {
            memcpy((uint8_t *)litenpu_bo_host_ptr(async_in_bo) + (size_t)b * stride_in,
                   in_buf + (size_t)b * in_info.byte_size, in_info.byte_size);
            memset((uint8_t *)litenpu_bo_host_ptr(async_out_bo) + (size_t)b * stride_out,
                   0, out_info.byte_size);

            litenpu_tensor_view_init(&a_ins[b]);
            a_ins[b].bo        = async_in_bo;
            a_ins[b].bo_offset = (uint64_t)b * stride_in;
            a_ins[b].dtype     = in_info.dtype;
            a_ins[b].ndim      = 2u;
            a_ins[b].shape[0]  = 16;
            a_ins[b].shape[1]  = 32;

            litenpu_tensor_view_init(&a_outs[b]);
            a_outs[b].bo        = async_out_bo;
            a_outs[b].bo_offset = (uint64_t)b * stride_out;
            a_outs[b].dtype     = out_info.dtype;
            a_outs[b].ndim      = 2u;
            a_outs[b].shape[0]  = 16;
            a_outs[b].shape[1]  = 16;

            rc = litenpu_session_run_async(sess, &a_ins[b], 1u, &a_outs[b], 1u, &a_handles[b]);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL(%s): session_run_async(bo) b=%u rc=%d\n", uri, b, rc);
                return 115;
            }
        }
        for (b = 0u; b < W; ++b) {
            if (litenpu_session_poll(sess, a_handles[b]) < 0) return 116;
            rc = litenpu_session_wait(sess, a_handles[b], 0u, &stats);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL(%s): session_wait(bo) b=%u rc=%d\n", uri, b, rc);
                return 117;
            }
            if (memcmp((const uint8_t *)litenpu_bo_host_ptr(async_out_bo) + (size_t)b * stride_out,
                       gold_buf + (size_t)b * out_info.byte_size, out_info.byte_size) != 0) {
                fprintf(stderr, "FAIL(%s): session_run_async(bo) 0-ULP mismatch b=%u\n", uri, b);
                return 118;
            }
        }
        if (litenpu_bo_free(dev, async_in_bo) != LITENPU_OK ||
            litenpu_bo_free(dev, async_out_bo) != LITENPU_OK) {
            return 119;
        }

        /* Also test concurrent session_run_async with FP32 quant/dequant host buffers */
        for (b = 0u; b < W; ++b) {
            litenpu_tensor_view_init(&a_ins[b]);
            a_ins[b].data       = fp32_buf + ((size_t)b * 512u * sizeof(float));
            a_ins[b].dtype      = (uint8_t)LITENPU_DTYPE_FP32;
            a_ins[b].ndim       = 2u;
            a_ins[b].shape[0]   = 16;
            a_ins[b].shape[1]   = 32;
            a_ins[b].scale      = in_scale;
            a_ins[b].zero_point = in_zp;

            litenpu_tensor_view_init(&a_outs[b]);
            a_outs[b].data       = fp32_out[b];
            a_outs[b].dtype      = (uint8_t)LITENPU_DTYPE_FP32;
            a_outs[b].ndim       = 2u;
            a_outs[b].shape[0]   = 16;
            a_outs[b].shape[1]   = 16;
            a_outs[b].scale      = out_scale;
            a_outs[b].zero_point = out_zp;

            rc = litenpu_session_run_async(sess, &a_ins[b], 1u, &a_outs[b], 1u, &a_handles[b]);
            if (rc != LITENPU_OK) return 120;
        }
        for (b = 0u; b < W; ++b) {
            const int8_t *g = (const int8_t *)(gold_buf + (size_t)b * out_info.byte_size);
            uint32_t j;
            rc = litenpu_session_wait(sess, a_handles[b], 50u, &stats);
            if (rc != LITENPU_OK) return 121;
            for (j = 0u; j < out_info.byte_size; ++j) {
                float exp_f = ((float)g[j] - (float)out_zp) * out_scale;
                if (fabsf(fp32_out[b][j] - exp_f) > (out_scale * 0.6f)) {
                    fprintf(stderr, "FAIL(%s): async FP32 mismatch b=%u j=%u got=%f exp=%f\n",
                            uri, b, j, fp32_out[b][j], exp_f);
                    return 122;
                }
            }
        }
    }

    /* C. litenpu_session_run_batch with mixed BO + host items */
    {
        litenpu_bo_t *mix_in_bo = NULL, *mix_out_bo = NULL;
        litenpu_tensor_view_t *b_ins = (litenpu_tensor_view_t *)calloc(batch_cnt, sizeof(litenpu_tensor_view_t));
        litenpu_tensor_view_t *b_outs = (litenpu_tensor_view_t *)calloc(batch_cnt, sizeof(litenpu_tensor_view_t));
        litenpu_batch_item_t *items = (litenpu_batch_item_t *)calloc(batch_cnt, sizeof(litenpu_batch_item_t));
        uint8_t *host_out_buf = (uint8_t *)calloc(batch_cnt, out_info.byte_size);
        uint32_t sflags = (is_device_local == 0u) ? LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : 0u;

        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * (in_info.byte_size + 64u), &mix_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * (out_info.byte_size + 64u), &mix_out_bo);
        if (rc != LITENPU_OK || b_ins == NULL || b_outs == NULL || items == NULL || host_out_buf == NULL) {
            return 123;
        }

        for (b = 0u; b < batch_cnt; ++b) {
            litenpu_tensor_view_init(&b_ins[b]);
            litenpu_tensor_view_init(&b_outs[b]);
            b_ins[b].dtype     = in_info.dtype;
            b_ins[b].ndim      = 2u;
            b_ins[b].shape[0]  = 16;
            b_ins[b].shape[1]  = 32;
            b_outs[b].dtype    = out_info.dtype;
            b_outs[b].ndim     = 2u;
            b_outs[b].shape[0] = 16;
            b_outs[b].shape[1] = 16;

            if ((b & 1u) == 0u) {
                uint64_t off_i = (uint64_t)b * (in_info.byte_size + 64u);
                uint64_t off_o = (uint64_t)b * (out_info.byte_size + 64u);
                memcpy((uint8_t *)litenpu_bo_host_ptr(mix_in_bo) + off_i,
                       in_buf + (size_t)b * in_info.byte_size, in_info.byte_size);
                b_ins[b].bo        = mix_in_bo;
                b_ins[b].bo_offset = off_i;
                b_outs[b].bo        = mix_out_bo;
                b_outs[b].bo_offset = off_o;
            } else {
                b_ins[b].data  = in_buf + (size_t)b * in_info.byte_size;
                b_outs[b].data = host_out_buf + (size_t)b * out_info.byte_size;
            }
            items[b].inputs  = &b_ins[b];
            items[b].num_in  = 1u;
            items[b].outputs = &b_outs[b];
            items[b].num_out = 1u;
        }

        rc = litenpu_session_run_batch(sess, items, batch_cnt, sflags, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): session_run_batch rc=%d\n", uri, rc);
            return 124;
        }
        for (b = 0u; b < batch_cnt; ++b) {
            const uint8_t *got = ((b & 1u) == 0u)
                ? ((const uint8_t *)litenpu_bo_host_ptr(mix_out_bo) + (size_t)b * (out_info.byte_size + 64u))
                : (host_out_buf + (size_t)b * out_info.byte_size);
            const uint8_t *exp = gold_buf + (size_t)b * out_info.byte_size;
            if (memcmp(got, exp, out_info.byte_size) != 0) {
                fprintf(stderr, "FAIL(%s): session_run_batch 0-ULP mismatch b=%u\n", uri, b);
                return 125;
            }
        }
        litenpu_bo_free(dev, mix_in_bo);
        litenpu_bo_free(dev, mix_out_bo);
        free(b_ins);
        free(b_outs);
        free(items);
        free(host_out_buf);
    }

    /* D. litenpu_bm_model_run_batch (BO-backed + plain host buffer) */
    {
        litenpu_bo_t *bm_in_bo = NULL, *bm_out_bo = NULL;
        uint8_t *plain_out = (uint8_t *)calloc(batch_cnt, out_info.byte_size);
        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * in_info.byte_size, &bm_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * out_info.byte_size, &bm_out_bo);
        if (rc != LITENPU_OK || plain_out == NULL) return 126;

        memcpy(litenpu_bo_host_ptr(bm_in_bo), in_buf, (size_t)batch_cnt * in_info.byte_size);
        memset(litenpu_bo_host_ptr(bm_out_bo), 0, (size_t)batch_cnt * out_info.byte_size);

        rc = litenpu_bm_model_run_batch(sess, litenpu_bo_host_ptr(bm_in_bo), batch_cnt, in_info.byte_size,
                                        litenpu_bo_host_ptr(bm_out_bo), out_info.byte_size, &stats);
        if (rc != LITENPU_OK ||
            memcmp(litenpu_bo_host_ptr(bm_out_bo), gold_buf, (size_t)batch_cnt * out_info.byte_size) != 0) {
            fprintf(stderr, "FAIL(%s): bm_model_run_batch(BO) rc=%d or 0-ULP mismatch\n", uri, rc);
            return 127;
        }

        rc = litenpu_bm_model_run_batch(sess, in_buf, batch_cnt, in_info.byte_size,
                                        plain_out, out_info.byte_size, &stats);
        if (rc != LITENPU_OK ||
            memcmp(plain_out, gold_buf, (size_t)batch_cnt * out_info.byte_size) != 0) {
            fprintf(stderr, "FAIL(%s): bm_model_run_batch(host) rc=%d or 0-ULP mismatch\n", uri, rc);
            return 128;
        }
        litenpu_bo_free(dev, bm_in_bo);
        litenpu_bo_free(dev, bm_out_bo);
        free(plain_out);
    }

    /* Check device telemetry: qdepth >= 2 & per_core_completed distributed across all cores */
    rc = litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_OK || dstats.num_cores != expected_cores || dstats.peak_qdepth < expect_min_qdepth) {
        fprintf(stderr, "FAIL(%s): stats cores=%u peak_qdepth=%u (exp >= %u)\n",
                uri, dstats.num_cores, dstats.peak_qdepth, expect_min_qdepth);
        return 129;
    }
    for (c = 0u; c < expected_cores; ++c) {
        if (dstats.per_core_completed[c] == 0ULL) {
            fprintf(stderr, "FAIL(%s): core %u completed 0 jobs!\n", uri, c);
            return 130;
        }
    }

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    free(in_buf);
    free(gold_buf);
    free(fp32_buf);
    return 0;
}

int main(int argc, char **argv)
{
    float in_scale1, out_scale1, in_scale2, out_scale2;
    int32_t in_zp1, out_zp1, in_zp2, out_zp2;
    uint32_t batch_cnt;
    int rc;

    if (argc != 18) {
        fprintf(stderr, "Usage: %s <pkg1> <in1> <gold1> <fp32_1> <isc1> <izp1> <osc1> <ozp1> <pkg2> <in2> <gold2> <fp32_2> <isc2> <izp2> <osc2> <ozp2> <batch>\n", argv[0]);
        return 2;
    }
    in_scale1  = (float)atof(argv[5]);
    in_zp1     = atoi(argv[6]);
    out_scale1 = (float)atof(argv[7]);
    out_zp1    = atoi(argv[8]);
    in_scale2  = (float)atof(argv[13]);
    in_zp2     = atoi(argv[14]);
    out_scale2 = (float)atof(argv[15]);
    out_zp2    = atoi(argv[16]);
    batch_cnt  = (uint32_t)strtoul(argv[17], NULL, 10);

    /* Test 1-core, 2-core, 4-core shared DRAM + 2-core device_local=1 on both 1-layer & 2-layer models */
    struct {
        const char *uri;
        uint32_t    cores;
        uint32_t    slots;
        uint32_t    dev_local;
    } cfgs[4] = {
        { "mock://?cores=1&features=0x1f&onchip_kb=0",                1u, 2u, 0u },
        { "mock://?cores=2&features=0x1f&onchip_kb=0",                2u, 2u, 0u },
        { "mock://?cores=4&features=0x1f&onchip_kb=0",                4u, 4u, 0u },
        { "mock://?cores=2&device_local=1&features=0x1f&onchip_kb=0", 2u, 2u, 1u }
    };
    uint32_t ci;
    for (ci = 0u; ci < 4u; ++ci) {
        rc = run_suite_for_uri(cfgs[ci].uri, cfgs[ci].cores, cfgs[ci].slots, cfgs[ci].dev_local,
                               argv[1], argv[2], argv[3], argv[4],
                               in_scale1, in_zp1, out_scale1, out_zp1, batch_cnt, 2u);
        if (rc != 0) return rc;
        rc = run_suite_for_uri(cfgs[ci].uri, cfgs[ci].cores, cfgs[ci].slots, cfgs[ci].dev_local,
                               argv[9], argv[10], argv[11], argv[12],
                               in_scale2, in_zp2, out_scale2, out_zp2, batch_cnt, 2u);
        if (rc != 0) return rc;
    }

    printf("PASS multislot_session_batch_bo_1_2_4_cores\n");
    return 0;
}
"""


class TestV4Phase1SchedAndMultislot(unittest.TestCase):
    """Phase 1 comprehensive tests for baremetal static pools, O(1) slots, watchdog & multi-slot."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("verify_phase1")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)

        rng = np.random.default_rng(20261212)
        cls.batch_cnt = 16
        cls.m1 = _build_gemm_model(rng, "phase1_gemm1", 16, 32, 16, hidden_dim=None)
        cls.m2 = _build_gemm_model(rng, "phase1_gemm2", 16, 32, 16, hidden_dim=32)
        cls.v1 = _compile_gemm_and_vectors(cls._work_root, "gemm1", cls.m1, rng, 16, 32, cls.batch_cnt)
        cls.v2 = _compile_gemm_and_vectors(cls._work_root, "gemm2", cls.m2, rng, 16, 32, cls.batch_cnt)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_baremetal_profile_static_pools_and_zero_malloc_session(self) -> None:
        sub = self._work_root / "t1_baremetal_static"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "bm_static.c"
        src.write_text(_BAREMETAL_STATIC_C, encoding="utf-8")
        bin_path = _compile_c_binary(
            sub,
            "bm_static",
            src,
            include_linux_platform=False,
            extra_c_flags=["-DLITENPU_PROFILE_BAREMETAL=1"],
        )
        pkg1, in1, gold1, _, _, _, _, _ = self.v1
        proc = subprocess.run(
            [str(bin_path), str(pkg1), str(in1), str(gold1)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Baremetal static test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS baremetal_static_all", proc.stdout)

    def test_02_o1_job_slot_stress_and_progress_watchdog(self) -> None:
        sub = self._work_root / "t2_sched_watchdog"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "sched_watchdog.c"
        src.write_text(_WRAP_SCHED_WATCHDOG_C, encoding="utf-8")
        bin_path = _compile_c_binary(
            sub,
            "sched_watchdog",
            src,
            include_linux_platform=False,
            extra_c_flags=["-DLITENPU_PROFILE_BAREMETAL=1"],
        )
        proc = subprocess.run(
            [str(bin_path)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Sched & watchdog test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS sched_and_watchdog_all", proc.stdout)

    def test_03_multislot_session_async_batch_bo_1_2_4_cores(self) -> None:
        sub = self._work_root / "t3_multislot"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "multislot.c"
        src.write_text(_MULTISLOT_RUN_C, encoding="utf-8")
        bin_path = _compile_c_binary(
            sub,
            "multislot",
            src,
            include_linux_platform=True,
            extra_c_flags=None,
        )
        pkg1, in1, gold1, fp32_1, isc1, izp1, osc1, ozp1 = self.v1
        pkg2, in2, gold2, fp32_2, isc2, izp2, osc2, ozp2 = self.v2
        proc = subprocess.run(
            [
                str(bin_path),
                str(pkg1),
                str(in1),
                str(gold1),
                str(fp32_1),
                f"{isc1:.9g}",
                str(izp1),
                f"{osc1:.9g}",
                str(ozp1),
                str(pkg2),
                str(in2),
                str(gold2),
                str(fp32_2),
                f"{isc2:.9g}",
                str(izp2),
                f"{osc2:.9g}",
                str(ozp2),
                str(self.batch_cnt),
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Multi-slot session/batch/BO test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS multislot_session_batch_bo_1_2_4_cores", proc.stdout)


if __name__ == "__main__":
    unittest.main()
