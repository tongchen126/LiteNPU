#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 1/5 verification: static baremetal pools, O(1) slots, watchdog, multi-slot async/batch/BO-view.

Phase 5 migration: the C probe paths now execute the compiled v6 models through
the production serial executor/runner/session/delegate APIs on the mock backend
and compare generated outputs byte-for-byte against the clean-room numpy oracle
(`GoldenTileEmulator`) golden fixtures (INT8 and FP32 boundary views).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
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


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    """Resolve C source paths listed under ``var_name`` in ``driver/sources.mk``."""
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
    kernel_inc = com_dir.parent / "kernel" / "include"
    manifest_path = com_dir.parent / "sources.mk"

    obj_dir = work_dir / f"objs_{bin_name}"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / bin_name

    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    if include_linux_platform:
        backend_srcs.extend(_manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS"))

    all_srcs = [harness_c] + common_srcs + backend_srcs
    for src in all_srcs:
        if not src.is_file():
            raise RuntimeError(f"required C source missing: {src}")

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent == bak_dir
        cmd = [
            cc,
            "-std=gnu99" if is_backend else "-std=c99",
            "-D_FILE_OFFSET_BITS=64",
            "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L",
            "-DLITENPU_ENABLE_MOCK_BACKEND=1",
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
            f"-I{kernel_inc}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        return obj, subprocess.run(
            cmd,
            cwd=str(com_dir.parent.parent),
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def _compile_all() -> tuple[list[Path], list[str]]:
        objs_local: list[Path] = []
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
            for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
                if proc.returncode != 0:
                    failures.append(f"Compile failed for {src.name}:\n{proc.stderr}")
                else:
                    objs_local.append(obj)
        return objs_local, failures

    objs, failures = _compile_all()
    if failures:
        # Other work packages may be editing shared driver files concurrently:
        # retry the compile once before reporting a failure.
        objs, failures = _compile_all()
    if failures:
        raise RuntimeError("\n".join(failures))

    link_cmd = [
        cc,
        "-fsanitize=address,undefined",
        "-pthread",
        *[str(o) for o in objs],
        "-lm",
        "-o",
        str(bin_path),
    ]
    link_proc = subprocess.run(
        link_cmd,
        cwd=str(com_dir.parent.parent),
        env=_sanitizer_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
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
) -> tuple[Path, Path, Path, Path, Path, float, int, float, int]:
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
    fp32_out_frames: list[np.ndarray] = []
    for _ in range(batch_count):
        x_q = rng.integers(-64, 64, size=(m_rows, k_dim), dtype=np.int8)
        in_frames.append(x_q)
        fp32_in_frames.append(
            (x_q.astype(np.float32) - np.float32(in_zp)) * np.float32(in_scale)
        )
        y_q = np.asarray(emu.run(x_q)).astype(np.int8)
        y_u8 = np.ascontiguousarray(y_q).view(np.uint8).reshape(-1).copy()
        out_frames.append(y_u8)
        fp32_out_frames.append(
            ((y_q.astype(np.int32) - np.int32(out_zp)).astype(np.float32) * np.float32(out_scale)).reshape(-1)
        )

    in_bin = out_dir / f"{tag}_in.bin"
    out_bin = out_dir / f"{tag}_golden.bin"
    fp32_in_bin = out_dir / f"{tag}_fp32_in.bin"
    fp32_out_bin = out_dir / f"{tag}_fp32_golden.bin"
    in_bin.write_bytes(np.stack(in_frames, axis=0).tobytes())
    out_bin.write_bytes(np.stack(out_frames, axis=0).tobytes())
    fp32_in_bin.write_bytes(np.stack(fp32_in_frames, axis=0).astype(np.float32).tobytes())
    fp32_out_bin.write_bytes(np.stack(fp32_out_frames, axis=0).astype(np.float32).tobytes())
    return pkg_path, in_bin, out_bin, fp32_in_bin, fp32_out_bin, in_scale, in_zp, out_scale, out_zp


_BAREMETAL_STATIC_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"
#include "litenpu_internal.h"

#define BM_ARGC_EXPECTED             4
#define BM_RC_OK                     0
#define BM_RC_USAGE                  2
#define BM_RC_POOL_MACROS            10
#define BM_RC_POOL_BUDGET            11
#define BM_RC_READ_FILES             12
#define BM_RC_OPEN                   13
#define BM_RC_RUNNER_CREATE          14
#define BM_RC_RUNNER_POOL            15
#define BM_RC_RUNNER_META            16
#define BM_RC_MODEL_LOAD_1           17
#define BM_RC_MODEL_LOAD_2           18
#define BM_RC_MODEL_POOL             19
#define BM_RC_SESSION_CREATE         20
#define BM_RC_SESSION_POOL           21
#define BM_RC_MODEL_INFO             22
#define BM_RC_MODEL_IO               23
#define BM_RC_SESSION_VALIDATE       24
#define BM_RC_SESSION_RUN            25
#define BM_RC_SESSION_ASYNC          26
#define BM_RC_SESSION_ASYNC_WAIT     27
#define BM_RC_SESSION_BATCH          28
#define BM_RC_SESSION_BATCH_OUT      29
#define BM_RC_SESSION_BATCH_META     30
#define BM_RC_SESSION_BATCH_VALIDATE 31
#define BM_RC_BM_BATCH               32
#define BM_RC_BM_BATCH_OUT           33
#define BM_RC_BM_BATCH_META          34
#define BM_RC_BM_BATCH_VALIDATE      35
#define BM_RC_DELEGATE_INIT          36
#define BM_RC_DELEGATE_META          37
#define BM_RC_DELEGATE_POOL          38
#define BM_RC_DELEGATE_EXEC          39
#define BM_RC_DELEGATE_OUT           40

#define BM_ZERO                      0u
#define BM_ONE                       1u
#define BM_TWO                       2u
#define BM_FOUR                      4u
#define BM_SENTINEL_BYTE             0xAAu
#define BM_U64_ZERO                  0ULL
#define BM_FIXTURE_FRAMES            16u
#define BM_IN_ROWS                   16u
#define BM_IN_COLS                   32u
#define BM_OUT_ROWS                  16u
#define BM_OUT_COLS                  16u
#define BM_IN_BYTES                  (BM_IN_ROWS * BM_IN_COLS)
#define BM_OUT_BYTES                 (BM_OUT_ROWS * BM_OUT_COLS)
#define BM_BATCH_ITEMS               4u
#define BM_OUT_GUARD_BYTES           4096u
#define BM_EXPECT_MAX_DEVICES        1u
#define BM_EXPECT_BO_SLOTS           64u
#define BM_EXPECT_JOB_SLOTS          32u
#define BM_EXPECT_DEF_QUEUE_CAP      4u
#define BM_EXPECT_DEF_DESC_CAP       0u
/* 16384u -> 20480u covers +1,248 B (17,632 B actual) Stage 1/2A/2B resident-BO mem_ext_ops, subview, and CommandRing v2 baremetal device fields while preserving a strict 20 KiB static pool ceiling. */
#define BM_POOL_BUDGET_BYTES         20480u
#define BM_WAIT_TIMEOUT_MS           1000u
#define BM_POLL_SPIN_LIMIT           1000000u
#define BM_MOCK_URI                  "mock://?cores=1&features=0xf&onchip_kb=0"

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

static int bytes_equal(const void *a, const void *b, size_t len)
{
    return (memcmp(a, b, len) == 0) ? 1 : 0;
}

static int stats_single_ok(const litenpu_run_stats_t *st)
{
    return (st->logical_ops > BM_U64_ZERO &&
            st->padded_ops >= st->logical_ops &&
            st->total_layers == BM_ONE &&
            st->hw_layers == BM_ONE &&
            st->cpu_fallback_layers == BM_ZERO) ? 1 : 0;
}

static int stats_batch_ok(
    const litenpu_run_stats_t *batch_st,
    const litenpu_run_stats_t *single_st,
    uint32_t                   count)
{
    return (batch_st->logical_ops == (uint64_t)count * single_st->logical_ops &&
            batch_st->padded_ops == (uint64_t)count * single_st->padded_ops &&
            batch_st->total_layers == single_st->total_layers &&
            batch_st->hw_layers == single_st->hw_layers &&
            batch_st->cpu_fallback_layers == single_st->cpu_fallback_layers) ? 1 : 0;
}

static int poll_session_done(litenpu_session_t *sess, litenpu_async_handle_t handle)
{
    uint32_t spins = BM_ZERO;
    int rc;
    for (;;) {
        rc = litenpu_session_poll(sess, handle);
        if (rc != LITENPU_POLL_PENDING) {
            return rc;
        }
        spins += BM_ONE;
        if (spins >= BM_POLL_SPIN_LIMIT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
    }
}

int main(int argc, char **argv)
{
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u;
    uint8_t *pkg = NULL, *in_buf = NULL, *gold_buf = NULL;
    uint8_t batch_out[BM_OUT_GUARD_BYTES];
    size_t sched_pool_bytes;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *m1 = NULL, *m2 = NULL, *m3 = NULL;
    litenpu_runner_t *r1 = NULL, *r2 = NULL;
    litenpu_runner_t *r_extra[LITENPU_RUNNER_STATIC_MAX_SLOTS];
    litenpu_session_t *s1 = NULL, *s2 = NULL, *s3 = NULL, *s4 = NULL, *s5 = NULL;
    litenpu_delegate_t *d1 = NULL, *d2 = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t in_v, out_v;
    litenpu_async_handle_t ah;
    litenpu_batch_item_t b_items[BM_BATCH_ITEMS];
    litenpu_tensor_view_t b_ins[BM_BATCH_ITEMS], b_outs[BM_BATCH_ITEMS];
    litenpu_run_stats_t stats, sync_stats;
    uint32_t i;
    int rc;

    if (argc != BM_ARGC_EXPECTED) {
        fprintf(stderr, "Usage: %s <pkg> <in> <gold>\n", argv[0]);
        return BM_RC_USAGE;
    }

    if (LITENPU_DEFAULT_MAX_DEVICES != BM_EXPECT_MAX_DEVICES ||
        LITENPU_DEFAULT_BO_SLOTS != BM_EXPECT_BO_SLOTS ||
        LITENPU_DEFAULT_JOB_SLOTS != BM_EXPECT_JOB_SLOTS ||
        LITENPU_DEFERRED_QUEUE_CAP != BM_EXPECT_DEF_QUEUE_CAP ||
        LITENPU_DEFERRED_DESC_CAP != BM_EXPECT_DEF_DESC_CAP) {
        fprintf(stderr, "FAIL: baremetal scheduler pool macros mismatch\n");
        return BM_RC_POOL_MACROS;
    }

    sched_pool_bytes = sizeof(struct litenpu_device) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t)) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t));
    if (sched_pool_bytes > BM_POOL_BUDGET_BYTES) {
        fprintf(stderr, "FAIL: sizeof(device)+static pools=%zu > %u\n",
                sched_pool_bytes, (unsigned)BM_POOL_BUDGET_BYTES);
        return BM_RC_POOL_BUDGET;
    }

    pkg = read_file_bytes(argv[1], &pkg_len);
    in_buf = read_file_bytes(argv[2], &in_len);
    gold_buf = read_file_bytes(argv[3], &gold_len);
    if (pkg == NULL || in_buf == NULL || gold_buf == NULL) {
        free(pkg); free(in_buf); free(gold_buf);
        return BM_RC_READ_FILES;
    }
    memset(batch_out, 0, sizeof(batch_out));

    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_uri(BM_MOCK_URI, &dcfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open_uri rc=%d\n", rc);
        free(pkg); free(in_buf); free(gold_buf);
        return BM_RC_OPEN;
    }

    /* Static runner pool supports LITENPU_RUNNER_STATIC_MAX_SLOTS concurrent objects. */
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS; ++i) {
        r_extra[i] = NULL;
        rc = litenpu_runner_create(dev, pkg, pkg_len, NULL, &r_extra[i]);
        if (rc != LITENPU_OK || r_extra[i] == NULL) {
            fprintf(stderr, "FAIL: runner_create[%u] rc=%d\n", i, rc);
            while (i > 0u) {
                --i;
                litenpu_runner_destroy(r_extra[i]);
            }
            litenpu_close(dev);
            free(pkg); free(in_buf); free(gold_buf);
            return BM_RC_RUNNER_CREATE;
        }
    }
    r1 = r_extra[0];
    rc = litenpu_runner_create(dev, pkg, pkg_len, NULL, &r2);
    if (rc != LITENPU_ERR_POOL_EXHAUSTED || r2 != NULL) {
        fprintf(stderr, "FAIL: expected POOL_EXHAUSTED for (N+1)th baremetal runner, got rc=%d\n", rc);
        if (r2 != NULL) litenpu_runner_destroy(r2);
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS; ++i) {
            litenpu_runner_destroy(r_extra[i]);
        }
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        return BM_RC_RUNNER_POOL;
    }
    if (litenpu_runner_num_inputs(r1) != BM_ONE || litenpu_runner_num_outputs(r1) != BM_ONE ||
        litenpu_runner_num_arena_slots(r1) != BM_ONE ||
        !litenpu_runner_is_pure_hw_single_seg(r1)) {
        fprintf(stderr, "FAIL: Phase 5 runner metadata/API shape mismatch\n");
        for (i = 0u; i < (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS; ++i) {
            litenpu_runner_destroy(r_extra[i]);
        }
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        return BM_RC_RUNNER_META;
    }
    for (i = 0u; i < (uint32_t)LITENPU_RUNNER_STATIC_MAX_SLOTS; ++i) {
        litenpu_runner_destroy(r_extra[i]);
        r_extra[i] = NULL;
    }
    r1 = NULL;

    /* Check static model slot cap == 2u */
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &m1);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: load m1 rc=%d\n", rc);
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        return BM_RC_MODEL_LOAD_1;
    }
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &m2);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: load m2 rc=%d\n", rc);
        return BM_RC_MODEL_LOAD_2;
    }
    if (litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &m3) != LITENPU_ERR_POOL_EXHAUSTED) {
        fprintf(stderr, "FAIL: expected 3rd static model to fail POOL_EXHAUSTED\n");
        if (m3 != NULL) litenpu_model_destroy(m3);
        return BM_RC_MODEL_POOL;
    }

    /* Four static sessions/contexts are supported; the fifth fails POOL_EXHAUSTED. */
    rc = litenpu_session_create(m1, NULL, &s1);
    if (rc != LITENPU_OK || s1 == NULL) {
        fprintf(stderr, "FAIL: session_create s1 rc=%d\n", rc);
        return BM_RC_SESSION_CREATE;
    }
    if (litenpu_session_create(m2, NULL, &s2) != LITENPU_OK || s2 == NULL ||
        litenpu_session_create(m1, NULL, &s3) != LITENPU_OK || s3 == NULL ||
        litenpu_session_create(m2, NULL, &s4) != LITENPU_OK || s4 == NULL) {
        fprintf(stderr, "FAIL: static profile must allow four concurrent sessions\n");
        if (s2 != NULL) litenpu_session_destroy(s2);
        if (s3 != NULL) litenpu_session_destroy(s3);
        if (s4 != NULL) litenpu_session_destroy(s4);
        return BM_RC_SESSION_POOL;
    }
    rc = litenpu_session_create(m1, NULL, &s5);
    if (rc != LITENPU_ERR_POOL_EXHAUSTED || s5 != NULL) {
        fprintf(stderr, "FAIL: expected 5th static session to fail POOL_EXHAUSTED, got rc=%d\n", rc);
        if (s5 != NULL) litenpu_session_destroy(s5);
        return BM_RC_SESSION_POOL;
    }
    litenpu_session_destroy(s2);
    litenpu_session_destroy(s3);
    litenpu_session_destroy(s4);
    s2 = s3 = s4 = NULL;

    if (litenpu_model_get_info(m1, &minfo) != LITENPU_OK ||
        minfo.num_inputs != BM_ONE || minfo.num_outputs != BM_ONE ||
        minfo.num_layers < BM_ONE || minfo.total_arena_bytes == BM_U64_ZERO) {
        fprintf(stderr, "FAIL: v6 model info mismatch\n");
        return BM_RC_MODEL_INFO;
    }
    if (litenpu_model_get_input_info(m1, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(m1, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL: get_input/output_info\n");
        return BM_RC_MODEL_IO;
    }
    if (in_info.direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
        out_info.direction != (uint8_t)LITENPU_IO_DIR_OUTPUT ||
        in_info.dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        out_info.dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        in_info.ndim != BM_TWO || out_info.ndim != BM_TWO ||
        in_info.shape[0] != BM_IN_ROWS || in_info.shape[1] != BM_IN_COLS ||
        out_info.shape[0] != BM_OUT_ROWS || out_info.shape[1] != BM_OUT_COLS ||
        in_info.byte_size != BM_IN_BYTES || out_info.byte_size != BM_OUT_BYTES ||
        in_len != BM_FIXTURE_FRAMES * (size_t)in_info.byte_size ||
        gold_len != BM_FIXTURE_FRAMES * (size_t)out_info.byte_size) {
        fprintf(stderr, "FAIL: v6 IO metadata / vector sizing mismatch\n");
        return BM_RC_MODEL_IO;
    }

    /* Phase 5 real execution: count validation + 0-ULP INT8 outputs vs golden. */
    litenpu_tensor_view_init(&in_v);
    in_v.data = in_buf;
    in_v.dtype = in_info.dtype;
    in_v.ndim = BM_TWO;
    in_v.shape[0] = BM_IN_ROWS;
    in_v.shape[1] = BM_IN_COLS;

    litenpu_tensor_view_init(&out_v);
    out_v.data = batch_out;
    out_v.dtype = out_info.dtype;
    out_v.ndim = BM_TWO;
    out_v.shape[0] = BM_OUT_ROWS;
    out_v.shape[1] = BM_OUT_COLS;

    rc = litenpu_session_run(s1, &in_v, BM_ZERO, &out_v, BM_ONE, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG || strlen(litenpu_session_last_error(s1)) == 0u) {
        fprintf(stderr, "FAIL: expected INVALID_ARG on input count mismatch, got rc=%d\n", rc);
        return BM_RC_SESSION_VALIDATE;
    }
    rc = litenpu_session_run(s1, &in_v, BM_ONE, &out_v, BM_TWO, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: expected INVALID_ARG on output count mismatch, got rc=%d\n", rc);
        return BM_RC_SESSION_VALIDATE;
    }
    memset(batch_out, 0, sizeof(batch_out));
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(s1, &in_v, BM_ONE, &out_v, BM_ONE, &stats);
    if (rc != LITENPU_OK ||
        !bytes_equal(batch_out, gold_buf, out_info.byte_size) ||
        strlen(litenpu_session_last_error(s1)) != 0u ||
        !stats_single_ok(&stats)) {
        fprintf(stderr, "FAIL: baremetal static session_run rc=%d\n", rc);
        return BM_RC_SESSION_RUN;
    }
    sync_stats = stats;

    memset(batch_out, 0, sizeof(batch_out));
    memset(&ah, BM_SENTINEL_BYTE, sizeof(ah));
    rc = litenpu_session_run_async(s1, &in_v, BM_ONE, &out_v, BM_ONE, &ah);
    if (rc != LITENPU_OK || ah.handle_id == BM_U64_ZERO ||
        ah.reserved[0] != BM_U64_ZERO || ah.reserved[1] != BM_U64_ZERO ||
        ah.reserved[2] != BM_U64_ZERO) {
        fprintf(stderr, "FAIL: baremetal session_run_async rc=%d\n", rc);
        return BM_RC_SESSION_ASYNC;
    }
    rc = poll_session_done(s1, ah);
    if (rc != LITENPU_POLL_DONE) {
        fprintf(stderr, "FAIL: baremetal session_run_async poll rc=%d\n", rc);
        return BM_RC_SESSION_ASYNC;
    }
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_wait(s1, ah, BM_WAIT_TIMEOUT_MS, &stats);
    if (rc != LITENPU_OK ||
        !bytes_equal(batch_out, gold_buf, out_info.byte_size) ||
        !stats_single_ok(&stats) ||
        strlen(litenpu_session_last_error(s1)) != 0u) {
        fprintf(stderr, "FAIL: baremetal session_run_async wait rc=%d\n", rc);
        return BM_RC_SESSION_ASYNC_WAIT;
    }

    for (i = 0u; i < BM_BATCH_ITEMS; ++i) {
        b_ins[i] = in_v;
        b_ins[i].data = in_buf + ((size_t)i * in_info.byte_size);
        b_outs[i] = out_v;
        b_outs[i].data = batch_out + ((size_t)i * out_info.byte_size);
        b_items[i].inputs = &b_ins[i];
        b_items[i].num_in = BM_ONE;
        b_items[i].outputs = &b_outs[i];
        b_items[i].num_out = BM_ONE;
    }
    memset(batch_out, 0, sizeof(batch_out));
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run_batch(s1, b_items, BM_BATCH_ITEMS, BM_ZERO, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: baremetal session_run_batch rc=%d\n", rc);
        return BM_RC_SESSION_BATCH;
    }
    for (i = 0u; i < BM_BATCH_ITEMS; ++i) {
        if (!bytes_equal(batch_out + ((size_t)i * out_info.byte_size),
                         gold_buf + ((size_t)i * out_info.byte_size),
                         out_info.byte_size)) {
            fprintf(stderr, "FAIL: baremetal session_run_batch frame %u mismatch\n", i);
            return BM_RC_SESSION_BATCH_OUT;
        }
    }
    if (!stats_batch_ok(&stats, &sync_stats, BM_BATCH_ITEMS)) {
        fprintf(stderr, "FAIL: baremetal session_run_batch stats mismatch\n");
        return BM_RC_SESSION_BATCH_META;
    }
    if (litenpu_session_run_batch(s1, b_items, BM_ZERO, BM_ZERO, &stats) != LITENPU_ERR_INVALID_ARG ||
        litenpu_session_run_batch(s1, NULL, BM_ONE, BM_ZERO, &stats) != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: baremetal session_run_batch arg validation\n");
        return BM_RC_SESSION_BATCH_VALIDATE;
    }

    memset(batch_out, 0, sizeof(batch_out));
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_bm_model_run_batch(s1, in_buf, BM_BATCH_ITEMS, in_info.byte_size,
                                    batch_out, out_info.byte_size, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: baremetal bm_model_run_batch rc=%d\n", rc);
        return BM_RC_BM_BATCH;
    }
    for (i = 0u; i < BM_BATCH_ITEMS; ++i) {
        if (!bytes_equal(batch_out + ((size_t)i * out_info.byte_size),
                         gold_buf + ((size_t)i * out_info.byte_size),
                         out_info.byte_size)) {
            fprintf(stderr, "FAIL: baremetal bm_model_run_batch frame %u mismatch\n", i);
            return BM_RC_BM_BATCH_OUT;
        }
    }
    if (!stats_batch_ok(&stats, &sync_stats, BM_BATCH_ITEMS)) {
        fprintf(stderr, "FAIL: baremetal bm_model_run_batch stats mismatch\n");
        return BM_RC_BM_BATCH_META;
    }
    if (litenpu_bm_model_run_batch(s1, in_buf, BM_ZERO, in_info.byte_size, batch_out, out_info.byte_size, &stats)
            != LITENPU_ERR_INVALID_ARG ||
        litenpu_bm_model_run_batch(s1, NULL, BM_BATCH_ITEMS, in_info.byte_size, batch_out, out_info.byte_size, &stats)
            != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: baremetal bm_model_run_batch arg validation\n");
        return BM_RC_BM_BATCH_VALIDATE;
    }

    litenpu_session_destroy(s1);
    litenpu_model_destroy(m2);
    litenpu_model_destroy(m1);
    litenpu_close(dev);

    /* Check static delegate slot cap == 1u */
    rc = litenpu_delegate_init(BM_MOCK_URI, pkg, pkg_len, NULL, &d1);
    if (rc != LITENPU_OK || d1 == NULL) {
        fprintf(stderr, "FAIL: delegate_init d1 rc=%d\n", rc);
        return BM_RC_DELEGATE_INIT;
    }
    if (litenpu_delegate_num_inputs(d1) != BM_ONE || litenpu_delegate_num_outputs(d1) != BM_ONE) {
        fprintf(stderr, "FAIL: delegate counts mismatch\n");
        return BM_RC_DELEGATE_META;
    }
    rc = litenpu_delegate_init(BM_MOCK_URI, pkg, pkg_len, NULL, &d2);
    if (rc != LITENPU_ERR_POOL_EXHAUSTED || d2 != NULL) {
        fprintf(stderr, "FAIL: expected 2nd baremetal delegate to fail POOL_EXHAUSTED (rc=%d)\n", rc);
        if (d2 != NULL) litenpu_delegate_destroy(d2);
        return BM_RC_DELEGATE_POOL;
    }
    litenpu_tensor_view_init(&in_v);
    in_v.data = in_buf;
    in_v.dtype = in_info.dtype;
    in_v.ndim = BM_TWO;
    in_v.shape[0] = BM_IN_ROWS;
    in_v.shape[1] = BM_IN_COLS;
    litenpu_tensor_view_init(&out_v);
    out_v.data = batch_out;
    out_v.dtype = out_info.dtype;
    out_v.ndim = BM_TWO;
    out_v.shape[0] = BM_OUT_ROWS;
    out_v.shape[1] = BM_OUT_COLS;
    memset(batch_out, 0, sizeof(batch_out));
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_delegate_execute(d1, &in_v, BM_ONE, &out_v, BM_ONE, &stats);
    if (rc != LITENPU_OK ||
        !bytes_equal(batch_out, gold_buf, out_info.byte_size) ||
        !stats_single_ok(&stats) ||
        strlen(litenpu_delegate_last_error(d1)) != 0u) {
        fprintf(stderr, "FAIL: delegate_execute rc=%d\n", rc);
        return BM_RC_DELEGATE_EXEC;
    }
    litenpu_delegate_destroy(d1);

    free(pkg);
    free(in_buf);
    free(gold_buf);
    printf("PASS baremetal_static_all sched_pool_bytes=%zu\n", sched_pool_bytes);
    return BM_RC_OK;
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

#define SW_RC_OK                    0
#define SW_RC_OPEN_INNER            2
#define SW_RC_OPEN_DEV              3
#define SW_RC_CONC_SUBMIT           10
#define SW_RC_CONC_STATS            11
#define SW_RC_CONC_WAIT             12
#define SW_RC_STRESS_WAIT           13
#define SW_RC_STRESS_SUBMIT         14
#define SW_RC_STRESS_DRAIN          15
#define SW_RC_RETIRED_FENCE         16
#define SW_RC_STRESS_STATS          17
#define SW_RC_SUBMIT_WF1            18
#define SW_RC_SLOW_WATCHDOG         19
#define SW_RC_SLOW_RECOVER          20
#define SW_RC_SUBMIT_WF2            21
#define SW_RC_STALLED_WATCHDOG      22
#define SW_RC_POST_RECOVER          23

#define SW_ZERO                     0u
#define SW_ONE                      1u
#define SW_TWO                      2u
#define SW_FOUR                     4u
#define SW_INFLIGHT_WINDOW          8u
#define SW_SLOT_MASK                (SW_INFLIGHT_WINDOW - SW_ONE)
#define SW_STRESS_ITERS             5000u
#define SW_EXPECT_COMPLETED         ((uint64_t)SW_STRESS_ITERS + (uint64_t)SW_INFLIGHT_WINDOW)
#define SW_DESC_CAP                 4u
#define SW_WATCHDOG_STALL_MS        20u
#define SW_WAIT_TIMEOUT_MS          50u
#define SW_SLOW_TIMEOUT_MS          10u
#define SW_STALL_TIMEOUT_MS         30u
#define SW_CORE_ZERO                0u
#define SW_CORE_ONE                 1u
#define SW_FAKE_US_STEP             1000ULL
#define SW_FAKE_PERF_STEP           10u
#define SW_MOCK_URI                 "mock://?cores=2&features=0x1f&onchip_kb=0"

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
    if ((w->hold_mask & (SW_ONE << core_id)) != SW_ZERO) {
        if (reg_offset == LITENPU_REG_CMDQ_RPTR) {
            return w->hold_rptr[core_id];
        }
        if (reg_offset == LITENPU_REG_CMDQ_COMPLETED_SEQ) {
            return w->hold_seq[core_id];
        }
        if (reg_offset == LITENPU_REG_PERF_CYCLES) {
            if ((w->prog_perf_mask & (SW_ONE << core_id)) != SW_ZERO) {
                w->fake_perf[core_id] += SW_FAKE_PERF_STEP;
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
    if ((reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_SOFT_RESET) != SW_ZERO) ||
        (reg_offset == LITENPU_REG_CMDQ_CTRL && val != SW_ZERO)) {
        w->hold_mask             &= ~(SW_ONE << core_id);
        w->prog_perf_mask        &= ~(SW_ONE << core_id);
        w->has_held_wptr[core_id] = 0u;
    }
    if ((w->hold_mask & (SW_ONE << core_id)) != SW_ZERO && reg_offset == LITENPU_REG_CMDQ_WPTR) {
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
    w->fake_now_us += SW_FAKE_US_STEP;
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
    w->hold_mask             |= (SW_ONE << core_id);
    if (progressing) {
        w->prog_perf_mask |= (SW_ONE << core_id);
    } else {
        w->prog_perf_mask &= ~(SW_ONE << core_id);
    }
}

static void wrap_release_core(wrap_ctx_t *w, uint32_t core_id)
{
    w->hold_mask      &= ~(SW_ONE << core_id);
    w->prog_perf_mask &= ~(SW_ONE << core_id);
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
    litenpu_hw_tile_desc_t descs[SW_DESC_CAP];
    litenpu_cmd_graph_t graph;
    litenpu_submit_opts_t opts;
    litenpu_fence_t inflight[SW_INFLIGHT_WINDOW];
    litenpu_fence_t first_fence;
    litenpu_fence_t wf;
    wrap_ctx_t wctx;
    void *inner_bctx = NULL;
    uint32_t i;
    int rc;

    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open(SW_MOCK_URI, NULL, &inner_bctx);
    if (rc != LITENPU_OK) {
        return SW_RC_OPEN_INNER;
    }
    memset(&wctx, 0, sizeof(wctx));
    wctx.inner_bctx = inner_bctx;

    litenpu_device_cfg_init_default(&cfg);
    cfg.watchdog_stall_ms = SW_WATCHDOG_STALL_MS;
    rc = litenpu_open_with_backend(&g_wrap_ops, &wctx, false, &cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        g_inner_ops->close(inner_bctx);
        return SW_RC_OPEN_DEV;
    }

    /* Minimal NOP_FENCE graph via graph-container finalize (no C emitter). */
    memset(&graph, 0, sizeof(graph));
    (void)litenpu_cmd_graph_init(&graph, descs, SW_DESC_CAP, NULL, 0u);
    (void)litenpu_cmd_graph_finalize(&graph, true);

    /* 1. Concurrent in-flight active_jobs & peak_qdepth >= 2 check */
    wrap_hold_core(&wctx, SW_CORE_ZERO, true);
    wrap_hold_core(&wctx, SW_CORE_ONE, true);
    litenpu_submit_opts_init_default(&opts);
    for (i = 0u; i < SW_INFLIGHT_WINDOW; ++i) {
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &inflight[i]);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: concurrent submit %u rc=%d\n", i, rc);
            return SW_RC_CONC_SUBMIT;
        }
    }
    (void)litenpu_get_device_stats(dev, &dstats);
    (void)litenpu_get_sched_stats(dev, &sstats);
    if (dstats.active_jobs != SW_INFLIGHT_WINDOW || dstats.peak_qdepth < SW_TWO ||
        sstats.cores[SW_CORE_ZERO].peak_in_flight_descs < SW_TWO ||
        sstats.cores[SW_CORE_ONE].peak_in_flight_descs < SW_TWO) {
        fprintf(stderr, "FAIL: active_jobs=%u peak_qdepth=%u c0=%u c1=%u\n",
                dstats.active_jobs, dstats.peak_qdepth,
                sstats.cores[SW_CORE_ZERO].peak_in_flight_descs,
                sstats.cores[SW_CORE_ONE].peak_in_flight_descs);
        return SW_RC_CONC_STATS;
    }
    wrap_release_core(&wctx, SW_CORE_ZERO);
    wrap_release_core(&wctx, SW_CORE_ONE);
    for (i = 0u; i < SW_INFLIGHT_WINDOW; ++i) {
        rc = litenpu_wait(dev, inflight[i], SW_WAIT_TIMEOUT_MS);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: concurrent wait %u rc=%d\n", i, rc);
            return SW_RC_CONC_WAIT;
        }
    }

    /* 2. 5000 submit/retire stress test on 32 job slots (window of 8 in-flight) */
    memset(&first_fence, 0, sizeof(first_fence));
    for (i = 0u; i < SW_STRESS_ITERS; ++i) {
        uint32_t slot = i & SW_SLOT_MASK;
        if (i >= SW_INFLIGHT_WINDOW) {
            rc = litenpu_wait(dev, inflight[slot], SW_WAIT_TIMEOUT_MS);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL: stress wait %u rc=%d\n", i, rc);
                return SW_RC_STRESS_WAIT;
            }
        }
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &inflight[slot]);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: stress submit %u rc=%d\n", i, rc);
            return SW_RC_STRESS_SUBMIT;
        }
        if (i == SW_ZERO) {
            first_fence = inflight[slot];
        }
    }
    for (i = 0u; i < SW_INFLIGHT_WINDOW; ++i) {
        rc = litenpu_wait(dev, inflight[i], SW_WAIT_TIMEOUT_MS);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: stress drain %u rc=%d\n", i, rc);
            return SW_RC_STRESS_DRAIN;
        }
    }

    /* B-08 fixed contract: after 5000 slot recyclings, the old fence's slot has been reused;
     * stale/recycled fences deterministically return JOB_NOT_FOUND, never stale DONE/OK. */
    if (litenpu_poll(dev, first_fence) != LITENPU_ERR_JOB_NOT_FOUND) {
        fprintf(stderr, "FAIL: stale old fence poll must return JOB_NOT_FOUND!\n");
        return SW_RC_RETIRED_FENCE;
    }
    if (litenpu_wait(dev, first_fence, SW_WAIT_TIMEOUT_MS) != LITENPU_ERR_JOB_NOT_FOUND) {
        fprintf(stderr, "FAIL: stale old fence wait must return JOB_NOT_FOUND!\n");
        return SW_RC_RETIRED_FENCE;
    }
    (void)litenpu_get_device_stats(dev, &dstats);
    if (dstats.completed_jobs != SW_EXPECT_COMPLETED || dstats.active_jobs != SW_ZERO ||
        dstats.peak_qdepth < SW_TWO) {
        fprintf(stderr, "FAIL: stress stats comp=%llu active=%u pq=%u\n",
                (unsigned long long)dstats.completed_jobs, dstats.active_jobs, dstats.peak_qdepth);
        return SW_RC_STRESS_STATS;
    }

    /* 3a. Progress-based watchdog: slow-progressing core -> TIMEOUT with 0 resets, then recovers to OK */
    wrap_hold_core(&wctx, SW_CORE_ZERO, true);
    opts.preferred_core = SW_CORE_ZERO;
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &wf);
    if (rc != LITENPU_OK) {
        return SW_RC_SUBMIT_WF1;
    }
    rc = litenpu_wait(dev, wf, SW_SLOW_TIMEOUT_MS);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_ERR_HAL_TIMEOUT || dstats.watchdog_resets != SW_ZERO) {
        fprintf(stderr, "FAIL: slow-progress expected TIMEOUT + 0 resets, got rc=%d resets=%u\n",
                rc, dstats.watchdog_resets);
        return SW_RC_SLOW_WATCHDOG;
    }
    wrap_release_core(&wctx, SW_CORE_ZERO);
    rc = litenpu_wait(dev, wf, SW_WAIT_TIMEOUT_MS);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_OK || dstats.watchdog_resets != SW_ZERO) {
        fprintf(stderr, "FAIL: slow-progress follow-up wait expected OK + 0 resets, got rc=%d resets=%u\n",
                rc, dstats.watchdog_resets);
        return SW_RC_SLOW_RECOVER;
    }

    /* 3b. Progress-based watchdog: truly stalled core -> isolated single-core soft_reset + recovery */
    wrap_hold_core(&wctx, SW_CORE_ZERO, false);
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &wf);
    if (rc != LITENPU_OK) {
        return SW_RC_SUBMIT_WF2;
    }
    rc = litenpu_wait(dev, wf, SW_STALL_TIMEOUT_MS);
    (void)litenpu_get_device_stats(dev, &dstats);
    (void)litenpu_get_sched_stats(dev, &sstats);
    if (rc != LITENPU_ERR_HAL_TIMEOUT ||
        dstats.watchdog_resets != SW_ONE ||
        sstats.cores[SW_CORE_ZERO].watchdog_resets != SW_ONE ||
        sstats.cores[SW_CORE_ONE].watchdog_resets != SW_ZERO ||
        sstats.cores[SW_CORE_ZERO].reset_epoch != SW_ONE ||
        sstats.cores[SW_CORE_ONE].reset_epoch != SW_ZERO) {
        fprintf(stderr, "FAIL: stalled watchdog isolation mismatch rc=%d tot=%u c0=%u c1=%u e0=%u e1=%u\n",
                rc, dstats.watchdog_resets,
                sstats.cores[SW_CORE_ZERO].watchdog_resets,
                sstats.cores[SW_CORE_ONE].watchdog_resets,
                sstats.cores[SW_CORE_ZERO].reset_epoch,
                sstats.cores[SW_CORE_ONE].reset_epoch);
        return SW_RC_STALLED_WATCHDOG;
    }
    wrap_release_core(&wctx, SW_CORE_ZERO);
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &wf);
    if (rc == LITENPU_OK) {
        rc = litenpu_wait(dev, wf, SW_WAIT_TIMEOUT_MS);
    }
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: post-watchdog recovery run rc=%d\n", rc);
        return SW_RC_POST_RECOVER;
    }

    litenpu_close(dev);
    g_inner_ops->close(inner_bctx);
    printf("PASS sched_and_watchdog_all\n");
    return SW_RC_OK;
}
"""

_MULTISLOT_RUN_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"
#include "litenpu_internal.h"

#define MS_ARGC_EXPECTED            12
#define MS_ARG_PKG1                 1
#define MS_ARG_IN1                  2
#define MS_ARG_GOLD1                3
#define MS_ARG_FP32_IN1             4
#define MS_ARG_FP32_OUT1            5
#define MS_ARG_PKG2                 6
#define MS_ARG_IN2                  7
#define MS_ARG_GOLD2                8
#define MS_ARG_FP32_IN2             9
#define MS_ARG_FP32_OUT2            10
#define MS_ARG_BATCH                11
#define MS_NUM_URIS                 4u
#define MS_RC_OK                    0
#define MS_RC_USAGE                 2
#define MS_RC_READ_FILES            100
#define MS_RC_ALLOC                 101
#define MS_RC_OPEN                  102
#define MS_RC_CORE_COUNT            103
#define MS_RC_DEVICE_STATS          104
#define MS_RC_RUNNER_CREATE         105
#define MS_RC_RUNNER_META           106
#define MS_RC_RUNNER_SUMMARY        107
#define MS_RC_RUNNER_NULL           108
#define MS_RC_RUNNER_RUN            109
#define MS_RC_RUNNER_MULTI          110
#define MS_RC_RUNNER_ASYNC_SUBMIT   111
#define MS_RC_RUNNER_ASYNC_POLL     112
#define MS_RC_RUNNER_ASYNC_WAIT     113
#define MS_RC_RUNNER_ASYNC_OUT      114
#define MS_RC_RUNNER_ASYNC_STATS    115
#define MS_RC_RUNNER_PREPARE        116
#define MS_RC_RUNNER_PREPARE_POLL   117
#define MS_RC_RUNNER_PREPARE_BUSY   118
#define MS_RC_RUNNER_BO_ALLOC       119
#define MS_RC_RUNNER_BATCH_BO       120
#define MS_RC_RUNNER_BATCH_OUT      121
#define MS_RC_RUNNER_BATCH_STATS    122
#define MS_RC_RUNNER_STATIC_CREATE  123
#define MS_RC_RUNNER_STATIC_RUN     124
#define MS_RC_RUNNER_STATIC_OUT     125
#define MS_RC_RUNNER_STATIC_STATS   126
#define MS_RC_RUNNER_STATIC_POP     127
#define MS_RC_BO_FREE               128
#define MS_RC_MODEL_LOAD            129
#define MS_RC_MODEL_INFO            130
#define MS_RC_SESSION_CREATE        131
#define MS_RC_SESSION_VALIDATE      132
#define MS_RC_SESSION_RUN           133
#define MS_RC_SESSION_OUT           134
#define MS_RC_SESSION_STATS         135
#define MS_RC_BO_OFFSET_RUN         136
#define MS_RC_BO_OFFSET_OUT         137
#define MS_RC_ASYNC_BO_SUBMIT       138
#define MS_RC_ASYNC_BO_POLL         139
#define MS_RC_ASYNC_BO_WAIT         140
#define MS_RC_ASYNC_BO_OUT          141
#define MS_RC_ASYNC_BO_STATS        142
#define MS_RC_ASYNC_FP32_SUBMIT     143
#define MS_RC_ASYNC_FP32_WAIT       144
#define MS_RC_ASYNC_FP32_OUT        145
#define MS_RC_ASYNC_FP32_STATS      146
#define MS_RC_BATCH_ALLOC           147
#define MS_RC_BATCH_RUN             148
#define MS_RC_BATCH_OUT             149
#define MS_RC_BATCH_STATS           150
#define MS_RC_BATCH_VALIDATE        151
#define MS_RC_BM_BATCH              152
#define MS_RC_BM_BATCH_OUT          153
#define MS_RC_BM_BATCH_STATS        154
#define MS_RC_BM_BATCH_VALIDATE     155

#define MS_ZERO                     0u
#define MS_ONE                      1u
#define MS_TWO                      2u
#define MS_FOUR                     4u
#define MS_DECIMAL_RADIX            10u
#define MS_SENTINEL_BYTE            0xAAu
#define MS_U64_ZERO                 0ULL
#define MS_FIXTURE_FRAMES           16u
#define MS_IN_ROWS                  16u
#define MS_IN_COLS                  32u
#define MS_OUT_ROWS                 16u
#define MS_OUT_COLS                 16u
#define MS_IN_BYTES                 (MS_IN_ROWS * MS_IN_COLS)
#define MS_OUT_BYTES                (MS_OUT_ROWS * MS_OUT_COLS)
#define MS_FP32_BYTES               4u
#define MS_FP32_IN_BYTES            (MS_IN_BYTES * MS_FP32_BYTES)
#define MS_FP32_OUT_BYTES           (MS_OUT_BYTES * MS_FP32_BYTES)
#define MS_PAD_BYTES                64u
#define MS_IN_STRIDE                (MS_IN_BYTES + MS_PAD_BYTES)
#define MS_OUT_STRIDE               (MS_OUT_BYTES + MS_PAD_BYTES)
#define MS_BO_OFFSET_ZERO           (uint64_t)0
#define MS_BO_OFFSET_ONE            (uint64_t)128
#define MS_OFFSET_COUNT             2u
#define MS_BO_ALLOC_IN              (MS_BO_OFFSET_ONE + MS_IN_BYTES)
#define MS_BO_ALLOC_OUT             (MS_BO_OFFSET_ONE + MS_OUT_BYTES)
#define MS_ASYNC_W                  2u
#define MS_POLL_SPIN_LIMIT          1000000u
#define MS_WAIT_TIMEOUT_MS          1000u
#define MS_STATIC_DESC_CAP          8u
#define MS_ALIGN_BYTES              64
#define MS_URI_1C                   "mock://?cores=1&features=0xf&onchip_kb=0"
#define MS_URI_2C_SHARED            "mock://?cores=2&features=0xf&onchip_kb=0"
#define MS_URI_4C_SHARED            "mock://?cores=4&features=0xf&onchip_kb=0"
#define MS_URI_2C_LOCAL             "mock://?cores=2&device_local=1&features=0xf&onchip_kb=0"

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

static int bytes_equal(const void *a, const void *b, size_t len)
{
    return (memcmp(a, b, len) == 0) ? 1 : 0;
}

static int all_bytes_equal(const void *p, size_t len, uint8_t value)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (b[i] != value) {
            return 0;
        }
    }
    return 1;
}

static int any_nonzero_byte(const void *p, size_t len)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (b[i] != 0u) {
            return 1;
        }
    }
    return 0;
}

static int check_io_info(const litenpu_io_info_t *in_info, const litenpu_io_info_t *out_info)
{
    if (in_info->direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
        out_info->direction != (uint8_t)LITENPU_IO_DIR_OUTPUT ||
        in_info->dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        out_info->dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        in_info->ndim != MS_TWO || out_info->ndim != MS_TWO ||
        in_info->shape[0] != MS_IN_ROWS || in_info->shape[1] != MS_IN_COLS ||
        out_info->shape[0] != MS_OUT_ROWS || out_info->shape[1] != MS_OUT_COLS ||
        in_info->byte_size != MS_IN_BYTES || out_info->byte_size != MS_OUT_BYTES) {
        return -1;
    }
    return 0;
}

static int stats_match_summary(
    const litenpu_run_stats_t *st,
    uint32_t                   num_layers,
    uint32_t                   hw_layers,
    uint32_t                   cpu_layers)
{
    return (st->logical_ops > MS_U64_ZERO &&
            st->padded_ops >= st->logical_ops &&
            st->total_layers == num_layers &&
            st->hw_layers == hw_layers &&
            st->cpu_fallback_layers == cpu_layers) ? 1 : 0;
}

static int stats_core_equal(const litenpu_run_stats_t *a, const litenpu_run_stats_t *b)
{
    return (a->logical_ops == b->logical_ops &&
            a->padded_ops == b->padded_ops &&
            a->total_layers == b->total_layers &&
            a->hw_layers == b->hw_layers &&
            a->cpu_fallback_layers == b->cpu_fallback_layers) ? 1 : 0;
}

static int stats_match_batch(
    const litenpu_run_stats_t *batch_st,
    const litenpu_run_stats_t *single_st,
    uint32_t                   count)
{
    return (batch_st->logical_ops == (uint64_t)count * single_st->logical_ops &&
            batch_st->padded_ops == (uint64_t)count * single_st->padded_ops &&
            batch_st->total_layers == single_st->total_layers &&
            batch_st->hw_layers == single_st->hw_layers &&
            batch_st->cpu_fallback_layers == single_st->cpu_fallback_layers) ? 1 : 0;
}

static int poll_session_done(litenpu_session_t *sess, litenpu_async_handle_t handle)
{
    uint32_t spins = MS_ZERO;
    int rc;
    for (;;) {
        rc = litenpu_session_poll(sess, handle);
        if (rc != LITENPU_POLL_PENDING) {
            return rc;
        }
        spins += MS_ONE;
        if (spins >= MS_POLL_SPIN_LIMIT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
    }
}

static int poll_runner_done(litenpu_runner_t *runner, litenpu_runner_async_t *req)
{
    uint32_t spins = MS_ZERO;
    int rc;
    for (;;) {
        rc = litenpu_runner_poll_async(runner, req);
        if (rc != LITENPU_POLL_PENDING) {
            return rc;
        }
        spins += MS_ONE;
        if (spins >= MS_POLL_SPIN_LIMIT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
    }
}

static int handle_is_fresh(const litenpu_async_handle_t *h)
{
    return (h != NULL && h->handle_id != MS_U64_ZERO &&
            h->reserved[0] == MS_U64_ZERO &&
            h->reserved[1] == MS_U64_ZERO &&
            h->reserved[2] == MS_U64_ZERO) ? 1 : 0;
}

static int run_suite_for_uri(
    const char *uri,
    uint32_t    expected_cores,
    uint32_t    is_device_local,
    const char *pkg_path,
    const char *in_path,
    const char *gold_path,
    const char *fp32_in_path,
    const char *fp32_out_path,
    uint32_t    batch_cnt)
{
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u;
    size_t fp32_in_len = 0u, fp32_out_len = 0u;
    uint8_t *pkg = read_file_bytes(pkg_path, &pkg_len);
    uint8_t *in_buf = read_file_bytes(in_path, &in_len);
    uint8_t *gold_buf = read_file_bytes(gold_path, &gold_len);
    uint8_t *fp32_in_buf = read_file_bytes(fp32_in_path, &fp32_in_len);
    uint8_t *fp32_out_buf = read_file_bytes(fp32_out_path, &fp32_out_len);
    uint8_t *out_buf = (uint8_t *)calloc(1u, (size_t)batch_cnt * MS_OUT_BYTES);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_t *static_runner = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_info, r_in_info, r_out_info;
    litenpu_bo_t *user_in_bo = NULL, *user_out_bo = NULL;
    litenpu_bo_t *batch_in_bo = NULL, *batch_out_bo = NULL;
    litenpu_bo_t *pad_in_bo = NULL, *pad_out_bo = NULL;
    litenpu_device_stats_t dstats;
    litenpu_run_stats_t stats, sync_stats;
    uint32_t num_layers = 0u, hw_layers = 0u, cpu_layers = 0u, arena_bytes = 0u;
    uint32_t b, oi;
    int rc;

    if (pkg == NULL || in_buf == NULL || gold_buf == NULL ||
        fp32_in_buf == NULL || fp32_out_buf == NULL || out_buf == NULL) {
        fprintf(stderr, "FAIL(%s): read/alloc fixtures\n", uri);
        free(pkg); free(in_buf); free(gold_buf);
        free(fp32_in_buf); free(fp32_out_buf); free(out_buf);
        return MS_RC_READ_FILES;
    }
    if (batch_cnt == 0u ||
        in_len != (size_t)batch_cnt * MS_IN_BYTES ||
        gold_len != (size_t)batch_cnt * MS_OUT_BYTES ||
        fp32_in_len != (size_t)batch_cnt * MS_FP32_IN_BYTES ||
        fp32_out_len != (size_t)batch_cnt * MS_FP32_OUT_BYTES) {
        fprintf(stderr, "FAIL(%s): fixture sizing mismatch batch=%u\n", uri, batch_cnt);
        free(pkg); free(in_buf); free(gold_buf);
        free(fp32_in_buf); free(fp32_out_buf); free(out_buf);
        return MS_RC_READ_FILES;
    }

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL(%s): open_uri rc=%d\n", uri, rc);
        free(pkg); free(in_buf); free(gold_buf);
        free(fp32_in_buf); free(fp32_out_buf); free(out_buf);
        return MS_RC_OPEN;
    }
    if (litenpu_get_num_cores(dev) != expected_cores) {
        fprintf(stderr, "FAIL(%s): num_cores mismatch\n", uri);
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        free(fp32_in_buf); free(fp32_out_buf); free(out_buf);
        return MS_RC_CORE_COUNT;
    }
    if (litenpu_get_device_stats(dev, &dstats) != LITENPU_OK ||
        dstats.num_cores != expected_cores) {
        fprintf(stderr, "FAIL(%s): device stats num_cores mismatch\n", uri);
        litenpu_close(dev);
        free(pkg); free(in_buf); free(gold_buf);
        free(fp32_in_buf); free(fp32_out_buf); free(out_buf);
        return MS_RC_DEVICE_STATS;
    }

    /* Direct runner v6 metadata + Phase 5 pure-HW execution checks. */
    rc = litenpu_runner_create(dev, pkg, pkg_len, NULL, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL(%s): runner_create rc=%d\n", uri, rc);
        return MS_RC_RUNNER_CREATE;
    }
    if (litenpu_runner_num_inputs(runner) != MS_ONE ||
        litenpu_runner_num_outputs(runner) != MS_ONE ||
        litenpu_runner_num_arena_slots(runner) != MS_ONE ||
        !litenpu_runner_is_pure_hw_single_seg(runner) ||
        litenpu_runner_get_input_info(runner, 0u, &r_in_info) != LITENPU_OK ||
        litenpu_runner_get_output_info(runner, 0u, &r_out_info) != LITENPU_OK ||
        check_io_info(&r_in_info, &r_out_info) != 0) {
        fprintf(stderr, "FAIL(%s): runner metadata/API shape mismatch\n", uri);
        return MS_RC_RUNNER_META;
    }
    if (litenpu_runner_get_pkg_summary(runner, &num_layers, &hw_layers, &cpu_layers, &arena_bytes) != LITENPU_OK ||
        num_layers < MS_ONE || hw_layers != num_layers || cpu_layers != MS_ZERO ||
        arena_bytes == MS_ZERO) {
        fprintf(stderr, "FAIL(%s): runner summary mismatch layers=%u hw=%u cpu=%u\n",
                uri, num_layers, hw_layers, cpu_layers);
        return MS_RC_RUNNER_SUMMARY;
    }
    {
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        litenpu_runner_async_t req;
        rin.data = in_buf; rin.byte_size = MS_IN_BYTES; rin.bo_opt = NULL;
        rout.data = out_buf; rout.byte_size = MS_OUT_BYTES; rout.bo_opt = NULL;
        if (litenpu_runner_run_multi(NULL, &rin, MS_ONE, &rout, MS_ONE, &stats) != LITENPU_ERR_NULL_PTR ||
            litenpu_runner_run(NULL, in_buf, MS_IN_BYTES, out_buf, MS_OUT_BYTES, &stats) != LITENPU_ERR_NULL_PTR) {
            fprintf(stderr, "FAIL(%s): runner null checks\n", uri);
            return MS_RC_RUNNER_NULL;
        }

        memset(out_buf, 0, MS_OUT_BYTES);
        memset(&sync_stats, 0, sizeof(sync_stats));
        rc = litenpu_runner_run(runner, in_buf, MS_IN_BYTES, out_buf, MS_OUT_BYTES, &sync_stats);
        if (rc != LITENPU_OK ||
            !bytes_equal(out_buf, gold_buf, MS_OUT_BYTES) ||
            !stats_match_summary(&sync_stats, num_layers, hw_layers, cpu_layers)) {
            fprintf(stderr, "FAIL(%s): runner_run rc=%d\n", uri, rc);
            return MS_RC_RUNNER_RUN;
        }
        memset(out_buf, 0, MS_OUT_BYTES);
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_run_multi(runner, &rin, MS_ONE, &rout, MS_ONE, &stats);
        if (rc != LITENPU_OK ||
            !bytes_equal(out_buf, gold_buf, MS_OUT_BYTES) ||
            !stats_core_equal(&stats, &sync_stats)) {
            fprintf(stderr, "FAIL(%s): runner_run_multi rc=%d\n", uri, rc);
            return MS_RC_RUNNER_MULTI;
        }

        /* submit -> poll -> wait async path. */
        memset(out_buf, 0, MS_OUT_BYTES);
        memset(&req, 0, sizeof(req));
        rc = litenpu_runner_submit_async(runner, 0u, &rin, MS_ONE, &rout, MS_ONE, 0u, &req);
        if (rc != LITENPU_OK || !req.active || req.fence.job_id == MS_U64_ZERO ||
            req.prepared_graph == NULL || req.core_id >= expected_cores) {
            fprintf(stderr, "FAIL(%s): runner_submit_async rc=%d active=%d\n",
                    uri, rc, (int)req.active);
            return MS_RC_RUNNER_ASYNC_SUBMIT;
        }
        if (litenpu_runner_run_multi(runner, &rin, MS_ONE, &rout, MS_ONE, &stats) != LITENPU_ERR_BUSY) {
            fprintf(stderr, "FAIL(%s): runner sync while async active expected BUSY\n", uri);
            return MS_RC_RUNNER_ASYNC_SUBMIT;
        }
        rc = poll_runner_done(runner, &req);
        if (rc != LITENPU_POLL_DONE) {
            fprintf(stderr, "FAIL(%s): runner_poll_async rc=%d\n", uri, rc);
            return MS_RC_RUNNER_ASYNC_POLL;
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_wait_async(runner, &req, &stats);
        if (rc != LITENPU_OK || req.active ||
            !bytes_equal(out_buf, gold_buf, MS_OUT_BYTES)) {
            fprintf(stderr, "FAIL(%s): runner async poll+wait rc=%d\n", uri, rc);
            return MS_RC_RUNNER_ASYNC_WAIT;
        }
        if (!stats_match_summary(&stats, num_layers, hw_layers, cpu_layers) ||
            !stats_core_equal(&stats, &sync_stats)) {
            fprintf(stderr, "FAIL(%s): runner async poll+wait stats mismatch\n", uri);
            return MS_RC_RUNNER_ASYNC_STATS;
        }

        /* submit (DMA_COHERENT_IO) -> direct wait async path. */
        memset(out_buf, 0, MS_OUT_BYTES);
        memset(&req, 0, sizeof(req));
        rc = litenpu_runner_submit_async(runner, 0u, &rin, MS_ONE, &rout, MS_ONE,
                                         LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &req);
        if (rc != LITENPU_OK || !req.active) {
            fprintf(stderr, "FAIL(%s): runner_submit_async coherent rc=%d\n", uri, rc);
            return MS_RC_RUNNER_ASYNC_SUBMIT;
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_wait_async(runner, &req, &stats);
        if (rc != LITENPU_OK || req.active ||
            !bytes_equal(out_buf, gold_buf, MS_OUT_BYTES)) {
            fprintf(stderr, "FAIL(%s): runner async direct wait rc=%d\n", uri, rc);
            return MS_RC_RUNNER_ASYNC_WAIT;
        }
        if (!stats_core_equal(&stats, &sync_stats)) {
            fprintf(stderr, "FAIL(%s): runner async direct wait stats mismatch\n", uri);
            return MS_RC_RUNNER_ASYNC_STATS;
        }
    }

    /* Caller-owned static descriptor buffer baking + execution. */
    {
        litenpu_runner_cfg_t rcfg;
        litenpu_hw_tile_desc_t static_descs[MS_STATIC_DESC_CAP] __attribute__((aligned(MS_ALIGN_BYTES)));
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        memset(static_descs, 0, sizeof(static_descs));
        litenpu_runner_cfg_init_default(&rcfg);
        rcfg.static_desc_buf = static_descs;
        rcfg.static_desc_cap = MS_STATIC_DESC_CAP;
        rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &static_runner);
        if (rc != LITENPU_OK || static_runner == NULL ||
            !litenpu_runner_is_pure_hw_single_seg(static_runner) ||
            !any_nonzero_byte(static_descs, sizeof(static_descs))) {
            fprintf(stderr, "FAIL(%s): runner static_desc create/bake rc=%d\n", uri, rc);
            return MS_RC_RUNNER_STATIC_CREATE;
        }
        memset(out_buf, 0, MS_OUT_BYTES);
        rin.data = in_buf; rin.byte_size = MS_IN_BYTES; rin.bo_opt = NULL;
        rout.data = out_buf; rout.byte_size = MS_OUT_BYTES; rout.bo_opt = NULL;
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_run_multi(static_runner, &rin, MS_ONE, &rout, MS_ONE, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): runner static_desc run rc=%d\n", uri, rc);
            return MS_RC_RUNNER_STATIC_RUN;
        }
        if (!bytes_equal(out_buf, gold_buf, MS_OUT_BYTES)) {
            fprintf(stderr, "FAIL(%s): runner static_desc output mismatch\n", uri);
            return MS_RC_RUNNER_STATIC_OUT;
        }
        if (!stats_match_summary(&stats, num_layers, hw_layers, cpu_layers)) {
            fprintf(stderr, "FAIL(%s): runner static_desc stats mismatch\n", uri);
            return MS_RC_RUNNER_STATIC_STATS;
        }
        litenpu_runner_destroy(static_runner);
        static_runner = NULL;
    }

    /* BO allocation + run_batch_bo padded stride & packed stride. */
    {
        uint32_t in_stride = MS_IN_STRIDE;
        uint32_t out_stride = MS_OUT_STRIDE;
        uint32_t bflags = (is_device_local == 0u) ? LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : 0u;
        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * in_stride, &pad_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * out_stride, &pad_out_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * MS_IN_BYTES, &batch_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * MS_OUT_BYTES, &batch_out_bo);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): BO alloc rc=%d\n", uri, rc);
            return MS_RC_RUNNER_BO_ALLOC;
        }
        memset(litenpu_bo_host_ptr(pad_out_bo), MS_SENTINEL_BYTE,
               (size_t)batch_cnt * out_stride);
        memset(litenpu_bo_host_ptr(batch_out_bo), 0,
               (size_t)batch_cnt * MS_OUT_BYTES);
        for (b = 0u; b < batch_cnt; ++b) {
            memcpy((uint8_t *)litenpu_bo_host_ptr(pad_in_bo) + (size_t)b * in_stride,
                   in_buf + (size_t)b * MS_IN_BYTES, MS_IN_BYTES);
            memcpy((uint8_t *)litenpu_bo_host_ptr(batch_in_bo) + (size_t)b * MS_IN_BYTES,
                   in_buf + (size_t)b * MS_IN_BYTES, MS_IN_BYTES);
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_run_batch_bo(runner, pad_in_bo, in_stride, pad_out_bo, out_stride,
                                         batch_cnt, bflags, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo padded rc=%d\n", uri, rc);
            return MS_RC_RUNNER_BATCH_BO;
        }
        for (b = 0u; b < batch_cnt; ++b) {
            const uint8_t *got = (const uint8_t *)litenpu_bo_host_ptr(pad_out_bo) +
                                 (size_t)b * out_stride;
            if (!bytes_equal(got, gold_buf + (size_t)b * MS_OUT_BYTES, MS_OUT_BYTES) ||
                !all_bytes_equal(got + MS_OUT_BYTES, MS_PAD_BYTES,
                                 (uint8_t)MS_SENTINEL_BYTE)) {
                fprintf(stderr, "FAIL(%s): runner_run_batch_bo padded frame %u mismatch\n", uri, b);
                return MS_RC_RUNNER_BATCH_OUT;
            }
        }
        if (!stats_match_batch(&stats, &sync_stats, batch_cnt)) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo padded stats mismatch\n", uri);
            return MS_RC_RUNNER_BATCH_STATS;
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_run_batch_bo(runner, batch_in_bo, MS_IN_BYTES,
                                         batch_out_bo, MS_OUT_BYTES,
                                         batch_cnt, bflags, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo packed rc=%d\n", uri, rc);
            return MS_RC_RUNNER_BATCH_BO;
        }
        if (!bytes_equal(litenpu_bo_host_ptr(batch_out_bo), gold_buf,
                         (size_t)batch_cnt * MS_OUT_BYTES)) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo packed output mismatch\n", uri);
            return MS_RC_RUNNER_BATCH_OUT;
        }
        if (!stats_match_batch(&stats, &sync_stats, batch_cnt)) {
            fprintf(stderr, "FAIL(%s): runner_run_batch_bo packed stats mismatch\n", uri);
            return MS_RC_RUNNER_BATCH_STATS;
        }
        if (litenpu_bo_free(dev, pad_in_bo) != LITENPU_OK ||
            litenpu_bo_free(dev, pad_out_bo) != LITENPU_OK ||
            litenpu_bo_free(dev, batch_in_bo) != LITENPU_OK ||
            litenpu_bo_free(dev, batch_out_bo) != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): BO free failed\n", uri);
            return MS_RC_BO_FREE;
        }
        pad_in_bo = NULL; pad_out_bo = NULL; batch_in_bo = NULL; batch_out_bo = NULL;
    }

    /* prepare_async preamble: active request + PENDING poll + sync BUSY, cleaned on destroy. */
    {
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        litenpu_runner_async_t req;
        litenpu_run_stats_t dummy_stats;
        rin.data = in_buf; rin.byte_size = MS_IN_BYTES; rin.bo_opt = NULL;
        rout.data = out_buf; rout.byte_size = MS_OUT_BYTES; rout.bo_opt = NULL;
        memset(out_buf, 0, MS_OUT_BYTES);
        memset(&req, 0, sizeof(req));
        rc = litenpu_runner_prepare_async(runner, 0u, &rin, MS_ONE, &rout, MS_ONE, 0u, &req);
        if (rc != LITENPU_OK || !req.active || req.prepared_graph == NULL) {
            fprintf(stderr, "FAIL(%s): runner_prepare_async rc=%d\n", uri, rc);
            return MS_RC_RUNNER_PREPARE;
        }
        rc = litenpu_runner_poll_async(runner, &req);
        if (rc != LITENPU_POLL_PENDING) {
            fprintf(stderr, "FAIL(%s): runner prepared poll rc=%d\n", uri, rc);
            return MS_RC_RUNNER_PREPARE_POLL;
        }
        if (litenpu_runner_run_multi(runner, &rin, MS_ONE, &rout, MS_ONE, &dummy_stats) != LITENPU_ERR_BUSY) {
            fprintf(stderr, "FAIL(%s): runner sync while prepared expected BUSY\n", uri);
            return MS_RC_RUNNER_PREPARE_BUSY;
        }
    }
    litenpu_runner_destroy(runner);
    runner = NULL;

    /* Model + session execution: v6 IO metadata, count validation, sync/async/batch/BO views. */
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model);
    if (rc != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL(%s): model_load rc=%d\n", uri, rc);
        return MS_RC_MODEL_LOAD;
    }
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_inputs != MS_ONE || minfo.num_outputs != MS_ONE ||
        minfo.num_layers < MS_ONE || minfo.total_arena_bytes == MS_U64_ZERO ||
        litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK ||
        check_io_info(&in_info, &out_info) != 0) {
        fprintf(stderr, "FAIL(%s): model info/IO mismatch\n", uri);
        return MS_RC_MODEL_INFO;
    }
    rc = litenpu_session_create(model, NULL, &sess);
    if (rc != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "FAIL(%s): session_create rc=%d\n", uri, rc);
        return MS_RC_SESSION_CREATE;
    }

    {
        litenpu_tensor_view_t inv, outv;
        litenpu_tensor_view_init(&inv);
        inv.data = in_buf; inv.dtype = in_info.dtype; inv.ndim = MS_TWO;
        inv.shape[0] = MS_IN_ROWS; inv.shape[1] = MS_IN_COLS;
        litenpu_tensor_view_init(&outv);
        outv.data = out_buf; outv.dtype = out_info.dtype; outv.ndim = MS_TWO;
        outv.shape[0] = MS_OUT_ROWS; outv.shape[1] = MS_OUT_COLS;
        if (litenpu_session_run(sess, &inv, MS_ZERO, &outv, MS_ONE, &stats) != LITENPU_ERR_INVALID_ARG ||
            litenpu_session_run(sess, &inv, MS_ONE, &outv, MS_TWO, &stats) != LITENPU_ERR_INVALID_ARG) {
            fprintf(stderr, "FAIL(%s): session_run count validation\n", uri);
            return MS_RC_SESSION_VALIDATE;
        }
        memset(out_buf, 0, MS_OUT_BYTES);
        memset(&sync_stats, 0, sizeof(sync_stats));
        rc = litenpu_session_run(sess, &inv, MS_ONE, &outv, MS_ONE, &sync_stats);
        if (rc != LITENPU_OK ||
            strlen(litenpu_session_last_error(sess)) != 0u) {
            fprintf(stderr, "FAIL(%s): session_run rc=%d err=%s\n",
                    uri, rc, litenpu_session_last_error(sess));
            return MS_RC_SESSION_RUN;
        }
        if (!bytes_equal(out_buf, gold_buf, MS_OUT_BYTES)) {
            fprintf(stderr, "FAIL(%s): session_run output mismatch\n", uri);
            return MS_RC_SESSION_OUT;
        }
        if (!stats_match_summary(&sync_stats, num_layers, hw_layers, cpu_layers)) {
            fprintf(stderr, "FAIL(%s): session_run stats mismatch\n", uri);
            return MS_RC_SESSION_STATS;
        }
    }

    /* tensor_view.bo at bo_offset 0 and 128 (data == NULL) + clean BO refcount free. */
    rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, MS_BO_ALLOC_IN, &user_in_bo);
    rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, MS_BO_ALLOC_OUT, &user_out_bo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL(%s): BO offset alloc rc=%d\n", uri, rc);
        return MS_RC_RUNNER_BO_ALLOC;
    }
    {
        uint64_t offs[MS_OFFSET_COUNT] = { MS_BO_OFFSET_ZERO, MS_BO_OFFSET_ONE };
        for (oi = 0u; oi < MS_OFFSET_COUNT; ++oi) {
            litenpu_tensor_view_t inv, outv;
            uint8_t *in_host = (uint8_t *)litenpu_bo_host_ptr(user_in_bo);
            uint8_t *out_host = (uint8_t *)litenpu_bo_host_ptr(user_out_bo);
            memcpy(in_host + offs[oi], in_buf, MS_IN_BYTES);
            memset(out_host + offs[oi], 0, MS_OUT_BYTES);
            litenpu_tensor_view_init(&inv);
            inv.bo = user_in_bo; inv.bo_offset = offs[oi];
            inv.dtype = in_info.dtype; inv.ndim = MS_TWO;
            inv.shape[0] = MS_IN_ROWS; inv.shape[1] = MS_IN_COLS;
            litenpu_tensor_view_init(&outv);
            outv.bo = user_out_bo; outv.bo_offset = offs[oi];
            outv.dtype = out_info.dtype; outv.ndim = MS_TWO;
            outv.shape[0] = MS_OUT_ROWS; outv.shape[1] = MS_OUT_COLS;
            memset(&stats, 0, sizeof(stats));
            rc = litenpu_session_run(sess, &inv, MS_ONE, &outv, MS_ONE, &stats);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL(%s): session_run(bo_offset=%llu) rc=%d\n",
                        uri, (unsigned long long)offs[oi], rc);
                return MS_RC_BO_OFFSET_RUN;
            }
            if (!bytes_equal(out_host + offs[oi], gold_buf, MS_OUT_BYTES) ||
                !stats_match_summary(&stats, num_layers, hw_layers, cpu_layers)) {
                fprintf(stderr, "FAIL(%s): session_run(bo_offset=%llu) output/stats mismatch\n",
                        uri, (unsigned long long)offs[oi]);
                return MS_RC_BO_OFFSET_OUT;
            }
        }
    }
    if (litenpu_bo_free(dev, user_in_bo) != LITENPU_OK ||
        litenpu_bo_free(dev, user_out_bo) != LITENPU_OK) {
        fprintf(stderr, "FAIL(%s): bo_free after session_run(bo_offset) failed\n", uri);
        return MS_RC_BO_FREE;
    }
    user_in_bo = NULL; user_out_bo = NULL;

    /* Async BO views + FP32 host views: real 0-ULP execution, poll/wait lifecycle. */
    {
        uint32_t W = MS_ASYNC_W;
        litenpu_bo_t *async_in_bo = NULL, *async_out_bo = NULL;
        litenpu_tensor_view_t a_ins[MS_ASYNC_W], a_outs[MS_ASYNC_W];
        litenpu_async_handle_t a_handles[MS_ASYNC_W];
        float fp32_out[MS_ASYNC_W][MS_OUT_ROWS * MS_OUT_COLS];
        uint32_t stride_in = MS_IN_STRIDE;
        uint32_t stride_out = MS_OUT_STRIDE;
        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)W * stride_in, &async_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)W * stride_out, &async_out_bo);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): async BO alloc rc=%d\n", uri, rc);
            return MS_RC_ASYNC_BO_SUBMIT;
        }
        memset(&stats, 0, sizeof(stats));
        for (b = 0u; b < W; ++b) {
            memcpy((uint8_t *)litenpu_bo_host_ptr(async_in_bo) + (size_t)b * stride_in,
                   in_buf + (size_t)b * MS_IN_BYTES, MS_IN_BYTES);
            memset((uint8_t *)litenpu_bo_host_ptr(async_out_bo) + (size_t)b * stride_out,
                   0, MS_OUT_BYTES);
            litenpu_tensor_view_init(&a_ins[b]);
            a_ins[b].bo = async_in_bo; a_ins[b].bo_offset = (uint64_t)b * stride_in;
            a_ins[b].dtype = in_info.dtype; a_ins[b].ndim = MS_TWO;
            a_ins[b].shape[0] = MS_IN_ROWS; a_ins[b].shape[1] = MS_IN_COLS;
            litenpu_tensor_view_init(&a_outs[b]);
            a_outs[b].bo = async_out_bo; a_outs[b].bo_offset = (uint64_t)b * stride_out;
            a_outs[b].dtype = out_info.dtype; a_outs[b].ndim = MS_TWO;
            a_outs[b].shape[0] = MS_OUT_ROWS; a_outs[b].shape[1] = MS_OUT_COLS;
            memset(&a_handles[b], MS_SENTINEL_BYTE, sizeof(a_handles[b]));
            rc = litenpu_session_run_async(sess, &a_ins[b], MS_ONE, &a_outs[b], MS_ONE, &a_handles[b]);
            if (rc != LITENPU_OK || !handle_is_fresh(&a_handles[b]) ||
                (b > 0u && a_handles[b].handle_id == a_handles[b - 1u].handle_id)) {
                fprintf(stderr, "FAIL(%s): session_run_async(bo) b=%u rc=%d\n", uri, b, rc);
                return MS_RC_ASYNC_BO_SUBMIT;
            }
            rc = poll_session_done(sess, a_handles[b]);
            if (rc != LITENPU_POLL_DONE) {
                fprintf(stderr, "FAIL(%s): session async(bo) poll b=%u rc=%d\n", uri, b, rc);
                return MS_RC_ASYNC_BO_POLL;
            }
            memset(&stats, 0, sizeof(stats));
            rc = litenpu_session_wait(sess, a_handles[b], MS_WAIT_TIMEOUT_MS, &stats);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL(%s): session async(bo) wait b=%u rc=%d\n", uri, b, rc);
                return MS_RC_ASYNC_BO_WAIT;
            }
            if (!bytes_equal((const uint8_t *)litenpu_bo_host_ptr(async_out_bo) +
                             (size_t)b * stride_out,
                             gold_buf + (size_t)b * MS_OUT_BYTES, MS_OUT_BYTES)) {
                fprintf(stderr, "FAIL(%s): session async(bo) output b=%u mismatch\n", uri, b);
                return MS_RC_ASYNC_BO_OUT;
            }
            if (!stats_match_summary(&stats, num_layers, hw_layers, cpu_layers)) {
                fprintf(stderr, "FAIL(%s): session async(bo) stats b=%u mismatch\n", uri, b);
                return MS_RC_ASYNC_BO_STATS;
            }
        }

        /* FP32 boundary views (host input/output): quantize/dequantize 0-ULP vs fixture. */
        for (b = 0u; b < W; ++b) {
            memset(fp32_out[b], 0, sizeof(fp32_out[b]));
            litenpu_tensor_view_init(&a_ins[b]);
            a_ins[b].data = fp32_in_buf + (size_t)b * MS_FP32_IN_BYTES;
            a_ins[b].dtype = (uint8_t)LITENPU_DTYPE_FP32;
            a_ins[b].ndim = MS_TWO;
            a_ins[b].shape[0] = MS_IN_ROWS; a_ins[b].shape[1] = MS_IN_COLS;
            litenpu_tensor_view_init(&a_outs[b]);
            a_outs[b].data = fp32_out[b];
            a_outs[b].dtype = (uint8_t)LITENPU_DTYPE_FP32;
            a_outs[b].ndim = MS_TWO;
            a_outs[b].shape[0] = MS_OUT_ROWS; a_outs[b].shape[1] = MS_OUT_COLS;
            memset(&a_handles[b], MS_SENTINEL_BYTE, sizeof(a_handles[b]));
            rc = litenpu_session_run_async(sess, &a_ins[b], MS_ONE, &a_outs[b], MS_ONE, &a_handles[b]);
            if (rc != LITENPU_OK || !handle_is_fresh(&a_handles[b])) {
                fprintf(stderr, "FAIL(%s): session_run_async(fp32) b=%u rc=%d\n", uri, b, rc);
                return MS_RC_ASYNC_FP32_SUBMIT;
            }
            if (b == 0u) {
                rc = poll_session_done(sess, a_handles[b]);
                if (rc != LITENPU_POLL_DONE) {
                    fprintf(stderr, "FAIL(%s): session async(fp32) poll b=%u rc=%d\n", uri, b, rc);
                    return MS_RC_ASYNC_FP32_SUBMIT;
                }
            }
            memset(&stats, 0, sizeof(stats));
            rc = litenpu_session_wait(sess, a_handles[b], MS_WAIT_TIMEOUT_MS, &stats);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL(%s): session async(fp32) wait b=%u rc=%d\n", uri, b, rc);
                return MS_RC_ASYNC_FP32_WAIT;
            }
            if (!bytes_equal((const uint8_t *)fp32_out[b],
                             fp32_out_buf + (size_t)b * MS_FP32_OUT_BYTES,
                             MS_FP32_OUT_BYTES)) {
                fprintf(stderr, "FAIL(%s): session async(fp32) output b=%u mismatch\n", uri, b);
                return MS_RC_ASYNC_FP32_OUT;
            }
            if (!stats_match_summary(&stats, num_layers, hw_layers, cpu_layers) ||
                !stats_core_equal(&stats, &sync_stats)) {
                fprintf(stderr, "FAIL(%s): session async(fp32) stats b=%u mismatch\n", uri, b);
                return MS_RC_ASYNC_FP32_STATS;
            }
        }
        if (litenpu_bo_free(dev, async_in_bo) != LITENPU_OK ||
            litenpu_bo_free(dev, async_out_bo) != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): async BO free failed\n", uri);
            return MS_RC_BO_FREE;
        }
    }

    /* Session batch mixed BO + host outputs + negative validation. */
    {
        litenpu_bo_t *mix_in_bo = NULL, *mix_out_bo = NULL;
        litenpu_tensor_view_t *b_ins = (litenpu_tensor_view_t *)calloc(batch_cnt, sizeof(litenpu_tensor_view_t));
        litenpu_tensor_view_t *b_outs = (litenpu_tensor_view_t *)calloc(batch_cnt, sizeof(litenpu_tensor_view_t));
        litenpu_batch_item_t *items = (litenpu_batch_item_t *)calloc(batch_cnt, sizeof(litenpu_batch_item_t));
        uint32_t sflags = (is_device_local == 0u) ? LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : 0u;
        rc  = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_cnt * MS_IN_STRIDE, &mix_in_bo);
        rc |= litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_cnt * MS_OUT_STRIDE, &mix_out_bo);
        if (rc != LITENPU_OK || b_ins == NULL || b_outs == NULL || items == NULL) {
            fprintf(stderr, "FAIL(%s): batch alloc rc=%d\n", uri, rc);
            return MS_RC_BATCH_ALLOC;
        }
        memset(litenpu_bo_host_ptr(mix_out_bo), 0, (size_t)batch_cnt * MS_OUT_STRIDE);
        memset(out_buf, 0, (size_t)batch_cnt * MS_OUT_BYTES);
        for (b = 0u; b < batch_cnt; ++b) {
            litenpu_tensor_view_init(&b_ins[b]);
            litenpu_tensor_view_init(&b_outs[b]);
            b_ins[b].dtype = in_info.dtype; b_ins[b].ndim = MS_TWO;
            b_ins[b].shape[0] = MS_IN_ROWS; b_ins[b].shape[1] = MS_IN_COLS;
            b_outs[b].dtype = out_info.dtype; b_outs[b].ndim = MS_TWO;
            b_outs[b].shape[0] = MS_OUT_ROWS; b_outs[b].shape[1] = MS_OUT_COLS;
            if ((b & 1u) == 0u) {
                memcpy((uint8_t *)litenpu_bo_host_ptr(mix_in_bo) + (size_t)b * MS_IN_STRIDE,
                       in_buf + (size_t)b * MS_IN_BYTES, MS_IN_BYTES);
                b_ins[b].bo = mix_in_bo;
                b_ins[b].bo_offset = (uint64_t)b * MS_IN_STRIDE;
                b_outs[b].bo = mix_out_bo;
                b_outs[b].bo_offset = (uint64_t)b * MS_OUT_STRIDE;
            } else {
                b_ins[b].data = in_buf + (size_t)b * MS_IN_BYTES;
                b_outs[b].data = out_buf + (size_t)b * MS_OUT_BYTES;
            }
            items[b].inputs = &b_ins[b];
            items[b].num_in = MS_ONE;
            items[b].outputs = &b_outs[b];
            items[b].num_out = MS_ONE;
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_run_batch(sess, items, batch_cnt, sflags, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): session_run_batch rc=%d err=%s\n",
                    uri, rc, litenpu_session_last_error(sess));
            return MS_RC_BATCH_RUN;
        }
        for (b = 0u; b < batch_cnt; ++b) {
            const uint8_t *got = ((b & 1u) == 0u)
                ? ((const uint8_t *)litenpu_bo_host_ptr(mix_out_bo) + (size_t)b * MS_OUT_STRIDE)
                : (out_buf + (size_t)b * MS_OUT_BYTES);
            if (!bytes_equal(got, gold_buf + (size_t)b * MS_OUT_BYTES, MS_OUT_BYTES)) {
                fprintf(stderr, "FAIL(%s): session_run_batch frame %u mismatch\n", uri, b);
                return MS_RC_BATCH_OUT;
            }
        }
        if (!stats_match_batch(&stats, &sync_stats, batch_cnt)) {
            fprintf(stderr, "FAIL(%s): session_run_batch stats mismatch\n", uri);
            return MS_RC_BATCH_STATS;
        }
        if (litenpu_session_run_batch(sess, items, batch_cnt, LITENPU_BATCH_FLAG_SPREAD, &stats) !=
                LITENPU_ERR_UNSUPPORTED_OP ||
            litenpu_session_run_batch(sess, items, MS_ZERO, MS_ZERO, &stats) != LITENPU_ERR_INVALID_ARG ||
            litenpu_session_run_batch(sess, NULL, MS_ONE, MS_ZERO, &stats) != LITENPU_ERR_NULL_PTR) {
            fprintf(stderr, "FAIL(%s): session_run_batch API shape/validation\n", uri);
            return MS_RC_BATCH_VALIDATE;
        }
        if (litenpu_bo_free(dev, mix_in_bo) != LITENPU_OK ||
            litenpu_bo_free(dev, mix_out_bo) != LITENPU_OK) {
            fprintf(stderr, "FAIL(%s): batch BO free failed\n", uri);
            return MS_RC_BO_FREE;
        }
        free(b_ins);
        free(b_outs);
        free(items);
    }

    /* bm_model_run_batch real execution + negative validation. */
    memset(out_buf, 0, (size_t)batch_cnt * MS_OUT_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_bm_model_run_batch(sess, in_buf, batch_cnt, MS_IN_BYTES,
                                    out_buf, MS_OUT_BYTES, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL(%s): bm_model_run_batch rc=%d err=%s\n",
                uri, rc, litenpu_session_last_error(sess));
        return MS_RC_BM_BATCH;
    }
    for (b = 0u; b < batch_cnt; ++b) {
        if (!bytes_equal(out_buf + (size_t)b * MS_OUT_BYTES,
                         gold_buf + (size_t)b * MS_OUT_BYTES, MS_OUT_BYTES)) {
            fprintf(stderr, "FAIL(%s): bm_model_run_batch frame %u mismatch\n", uri, b);
            return MS_RC_BM_BATCH_OUT;
        }
    }
    if (!stats_match_batch(&stats, &sync_stats, batch_cnt)) {
        fprintf(stderr, "FAIL(%s): bm_model_run_batch stats mismatch\n", uri);
        return MS_RC_BM_BATCH_STATS;
    }
    if (litenpu_bm_model_run_batch(sess, in_buf, MS_ZERO, MS_IN_BYTES, out_buf, MS_OUT_BYTES, &stats)
            != LITENPU_ERR_INVALID_ARG ||
        litenpu_bm_model_run_batch(sess, NULL, batch_cnt, MS_IN_BYTES, out_buf, MS_OUT_BYTES, &stats)
            != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL(%s): bm_model_run_batch API shape/validation\n", uri);
        return MS_RC_BM_BATCH_VALIDATE;
    }

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    free(in_buf);
    free(gold_buf);
    free(fp32_in_buf);
    free(fp32_out_buf);
    free(out_buf);
    return MS_RC_OK;
}

int main(int argc, char **argv)
{
    uint32_t batch_cnt;
    int rc;

    if (argc != MS_ARGC_EXPECTED) {
        fprintf(stderr,
                "Usage: %s <pkg1> <in1> <gold1> <fp32_in1> <fp32_out1> "
                "<pkg2> <in2> <gold2> <fp32_in2> <fp32_out2> <batch>\n",
                argv[0]);
        return MS_RC_USAGE;
    }
    batch_cnt = (uint32_t)strtoul(argv[MS_ARG_BATCH], NULL, MS_DECIMAL_RADIX);

    /* Test 1-core, 2-core, 4-core shared DRAM + 2-core device_local=1 on both models. */
    struct {
        const char *uri;
        uint32_t    cores;
        uint32_t    dev_local;
    } cfgs[MS_NUM_URIS] = {
        { MS_URI_1C,        MS_ONE,  MS_ZERO },
        { MS_URI_2C_SHARED, MS_TWO,  MS_ZERO },
        { MS_URI_4C_SHARED, MS_FOUR, MS_ZERO },
        { MS_URI_2C_LOCAL,  MS_TWO,  MS_ONE }
    };
    uint32_t ci;
    for (ci = 0u; ci < MS_NUM_URIS; ++ci) {
        rc = run_suite_for_uri(
            cfgs[ci].uri, cfgs[ci].cores, cfgs[ci].dev_local,
            argv[MS_ARG_PKG1], argv[MS_ARG_IN1], argv[MS_ARG_GOLD1],
            argv[MS_ARG_FP32_IN1], argv[MS_ARG_FP32_OUT1], batch_cnt);
        if (rc != 0) return rc;
        rc = run_suite_for_uri(
            cfgs[ci].uri, cfgs[ci].cores, cfgs[ci].dev_local,
            argv[MS_ARG_PKG2], argv[MS_ARG_IN2], argv[MS_ARG_GOLD2],
            argv[MS_ARG_FP32_IN2], argv[MS_ARG_FP32_OUT2], batch_cnt);
        if (rc != 0) return rc;
    }

    printf("PASS multislot_session_batch_bo_1_2_4_cores\n");
    return MS_RC_OK;
}
"""


class TestV4Phase1SchedAndMultislot(unittest.TestCase):
    """Phase 1/5 comprehensive tests for baremetal static pools, O(1) slots, watchdog & multi-slot."""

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
        pkg1, in1, gold1 = self.v1[:3]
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
        pkg1, in1, gold1, fp32_in1, fp32_out1 = self.v1[:5]
        pkg2, in2, gold2, fp32_in2, fp32_out2 = self.v2[:5]
        proc = subprocess.run(
            [
                str(bin_path),
                str(pkg1),
                str(in1),
                str(gold1),
                str(fp32_in1),
                str(fp32_out1),
                str(pkg2),
                str(in2),
                str(gold2),
                str(fp32_in2),
                str(fp32_out2),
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
