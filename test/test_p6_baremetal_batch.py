#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P6 Stage 2: multi-slot async + zero-copy BO batch fast-path verification.

Host C probe compiled against the canonical driver common sources and the mock
backend (wrapped with mem_sync64 counters), using a freshly compiled v6 pure-HW
single-segment 1-IO package fixture and clean-room numpy oracle golden frames:

* lazy multi-slot workspace growth: initial ``litenpu_runner_num_arena_slots()==1``,
  ``ensure_arena_slots(4)`` grows slices and reports 4 slots;
* four simultaneous ``litenpu_runner_submit_async()`` requests on slots 0..3
  (async slot rotation / multiple in-flight), sync submit while active -> BUSY;
* direct BO submit path performs zero staging input/output copy passes
  (``input_copy_pass_count==0`` / ``output_copy_pass_count==0``), direct binding
  counters == 4, per-slot output 0-ULP with guard bytes untouched, pins released;
* ``litenpu_runner_run_batch_bo()`` coherent 0-ULP batch 4 with zero copy passes,
  zero direct-output publish syncs and zero redundant coherent direct-input
  TO_DEV syncs, i.e. 2*batch_size fewer ``mem_sync64`` calls than the
  non-coherent run (input TO_DEV + output publish syncs removed);
* staged pure-HW batch (non-64B stride / direct-ineligible) remains 0-ULP with
  bounded multi-slot workspace slices and output guard bytes untouched;
* serial vs direct batch timing is recorded for the yolov8n-like 4-frame case.

All artifacts stay under the repository ``build/fix_logs`` directory.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir("fix_logs", "p6_baremetal_batch")
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_INPUT_BYTES = 24
_OUTPUT_BYTES = 64
_NUM_VARIANTS = 4


def _build_micro_gemm_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(102)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        s = const(f"{tag}_s", np.float32(scale))
        z = const(f"{tag}_z", np.asarray(zp, dtype=np.int8))
        q = f"{tag}_q"
        dq = f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, s, z], [q], name=f"{tag}_ql"))
        nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [dq], name=f"{tag}_dql"))
        return dq

    def linear(src: str, tag: str, k: int, n: int, *, act: str | None) -> str:
        w_fp = (rng.standard_normal((k, n)) * 0.16).astype(np.float32)
        sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp = np.zeros((n,), dtype=np.int8)
        wq = np.clip(np.rint(w_fp / sc[None, :]) + zp[None, :], -127, 127).astype(np.int8)
        wqn = const(f"{tag}_wq", np.ascontiguousarray(wq.T))
        wsn = const(f"{tag}_ws", sc)
        wzn = const(f"{tag}_wz", zp)
        wdq = f"{tag}_wdq"
        nodes.append(
            helper.make_node("DequantizeLinear", [wqn, wsn, wzn], [wdq], axis=0, name=f"{tag}_dq")
        )
        b_i32 = rng.integers(-60, 61, size=(n,), dtype=np.int32)
        bs = (np.float64(0.035) * np.asarray(sc, dtype=np.float64)).astype(np.float32)
        bq = const(f"{tag}_bq", b_i32)
        bsn = const(f"{tag}_bs", bs)
        bzn = const(f"{tag}_bz", np.zeros((n,), dtype=np.int32))
        bdq = f"{tag}_bdq"
        nodes.append(
            helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], name=f"{tag}_bdql", axis=0)
        )
        raw = f"{tag}_raw"
        nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        if act == "relu":
            r = f"{tag}_relu"
            nodes.append(helper.make_node("Relu", [raw], [r], name=r))
            return qdq(r, tag, 0.045, -128)
        return qdq(raw, tag, 0.045, 0)

    x = qdq("X", "in", 0.03, -6)
    h = linear(x, "fc0", 24, 24, act="relu")
    y = linear(h, "fc_out", 24, 64, act=None)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="param_gemm_out_id"))
    graph = helper.make_graph(
        nodes,
        "param_gemm_m1_k24_n12",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _write_fixture() -> None:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    hw = HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=0,
        features=HWFeature.FULL,
    )
    result = pb.compile_onnx_to_v6_package(_build_micro_gemm_onnx(), hw_config=hw)
    (_FIXTURE_DIR / "pkg.bin").write_bytes(result.pkg_bytes)
    emu = GoldenTileEmulator(result.pkg_bytes, hw_config=hw)
    for idx in range(_NUM_VARIANTS):
        rng = np.random.default_rng(6200 + idx)
        raw = rng.integers(-128, 128, size=_INPUT_BYTES, dtype=np.int8).tobytes()
        arr = np.frombuffer(raw, dtype=np.int8).copy()
        out = np.asarray(emu.run(arr), dtype=np.uint8).reshape(-1).tobytes()
        if len(out) != _OUTPUT_BYTES:
            raise AssertionError(f"oracle output length {len(out)} != {_OUTPUT_BYTES}")
        (_FIXTURE_DIR / f"input_{idx}.bin").write_bytes(raw)
        (_FIXTURE_DIR / f"expected_{idx}.bin").write_bytes(out)


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"

#define POK                  0
#define PFAIL                1
#define PZERO                0u
#define PONE                 1u
#define PTWO                 2u
#define PTHREE               3u
#define PFOUR                4u
#define PINT8_MIN            (-128)
#define PINT8_MAX            127
#define PIN_BYTES            24u
#define POUT_BYTES           64u
#define PBO_GUARD_BYTES      128u
#define PFRAME_STRIDE        128u
#define PSTAGED_STRIDE       96u
#define POUT_SENTINEL        0xA5u
#define PBATCH               4u
#define PMOCK_URI            "mock://?cores=1&features=0xf&onchip_kb=0"
#define PWAIT_TIMEOUT_MS     1000u
#define PTIMING_REPS         200u

#define PCHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PFAIL; \
        } \
    } while (0)

static uint8_t *p_read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int p_read_named(const char *dir, const char *name, uint8_t **buf, size_t *len)
{
    char path[512];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return PFAIL;
    *buf = p_read_file(path, len);
    return (*buf != NULL) ? POK : PFAIL;
}

static int p_all_val(const uint8_t *buf, size_t len, uint8_t val)
{
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (buf[i] != val) return 0;
    }
    return 1;
}

static uint64_t p_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

/* Wrapper Mock Backend: Count mem_sync64 Calls ------------------------------------------------ */

typedef struct {
    void *inner_bctx;
    uint32_t sync_calls;
} p_wrap_t;

static const litenpu_backend_ops_t *g_inner_ops = NULL;

static uint32_t wrap_get_num_cores(void *bctx)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    return g_inner_ops->get_num_cores(w->inner_bctx);
}

static int wrap_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    return g_inner_ops->get_core_topology(w->inner_bctx, core_id, out);
}

static uint32_t wrap_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    return g_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    g_inner_ops->reg_write32(w->inner_bctx, core_id, reg_offset, val);
}

static int wrap_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                            litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    return g_inner_ops->mem_alloc64(w->inner_bctx, size, align, dev_addr_out, host_ptr_out);
}

static void wrap_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    g_inner_ops->mem_free64(w->inner_bctx, dev_addr, host_ptr, size);
}

static int wrap_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr,
                           uint64_t size, uint32_t dir)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    w->sync_calls += 1u;
    return g_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static uint64_t wrap_now_us(void *bctx)
{
    p_wrap_t *w = (p_wrap_t *)bctx;
    return g_inner_ops->now_us(w->inner_bctx);
}

static const litenpu_backend_ops_t g_wrap_ops = {
    "p6_wrap_mock",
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

static int p_open_wrap_dev(litenpu_device_t **dev_out, p_wrap_t *w)
{
    litenpu_device_cfg_t cfg;
    void *inner = NULL;
    int rc;

    memset(w, 0, sizeof(*w));
    *dev_out = NULL;
    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open(PMOCK_URI, NULL, &inner);
    if (rc != LITENPU_OK) return rc;
    w->inner_bctx = inner;
    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = false;
    rc = litenpu_open_with_backend(&g_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_inner_ops->close(inner);
    }
    return rc;
}

static void p_close_wrap_dev(litenpu_device_t *dev, p_wrap_t *w)
{
    if (dev != NULL) litenpu_close(dev);
    if (w->inner_bctx != NULL) {
        g_inner_ops->close(w->inner_bctx);
        w->inner_bctx = NULL;
    }
}

static uint32_t p_count_pinned_bos(const litenpu_device_t *dev)
{
    uint32_t pinned = PZERO;
    uint32_t i;
    if (dev == NULL) return PZERO;
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = PZERO; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != PZERO && chunk->slots[i].pin_count > PZERO) {
                    pinned += PONE;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = PZERO; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != PZERO && dev->bo_slots[i].pin_count > PZERO) {
                pinned += PONE;
            }
        }
    }
    return pinned;
}

int main(int argc, char **argv)
{
    const char *fixdir;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint8_t *inputs[PBATCH];
    uint8_t *expected[PBATCH];
    size_t in_len[PBATCH];
    size_t exp_len[PBATCH];
    p_wrap_t w;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_bo_t *async_in[PBATCH];
    litenpu_bo_t *async_out[PBATCH];
    litenpu_runner_async_t reqs[PBATCH];
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t cs;
    litenpu_bo_t *batch_in = NULL;
    litenpu_bo_t *batch_out = NULL;
    litenpu_bo_t *staged_in = NULL;
    litenpu_bo_t *staged_out = NULL;
    uint8_t *batch_in_host;
    uint8_t *batch_out_host;
    uint8_t *staged_in_host;
    uint8_t *staged_out_host;
    uint32_t s;
    uint32_t f;
    uint32_t coh_sync;
    uint32_t non_sync;
    int rc;

    if (argc != 2) return PFAIL;
    fixdir = argv[1];
    if (p_read_named(fixdir, "pkg.bin", &pkg, &pkg_len) != POK) return PFAIL;
    for (s = PZERO; s < PBATCH; ++s) {
        char name[32];
        snprintf(name, sizeof(name), "input_%u.bin", s);
        if (p_read_named(fixdir, name, &inputs[s], &in_len[s]) != POK) return PFAIL;
        snprintf(name, sizeof(name), "expected_%u.bin", s);
        if (p_read_named(fixdir, name, &expected[s], &exp_len[s]) != POK) return PFAIL;
        if (in_len[s] != PIN_BYTES || exp_len[s] != POUT_BYTES) return PFAIL;
    }
    PCHECK(p_open_wrap_dev(&dev, &w) == LITENPU_OK && dev != NULL, "open wrapped mock dev");
    PCHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model) == LITENPU_OK &&
           model != NULL, "load fixture model");
    PCHECK(litenpu_model_get_input_info(model, PZERO, &in_info) == LITENPU_OK &&
           litenpu_model_get_output_info(model, PZERO, &out_info) == LITENPU_OK &&
           in_info.byte_size == PIN_BYTES && out_info.byte_size == POUT_BYTES,
           "fixture IO metadata");
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.timeout_ms = PWAIT_TIMEOUT_MS;
    PCHECK(litenpu_runner_create_from_model(dev, model, &rcfg, &runner) == LITENPU_OK &&
           runner != NULL, "runner create");
    PCHECK(litenpu_runner_is_pure_hw_single_seg(runner), "fixture must be pure-HW single-seg");
    PCHECK(litenpu_runner_num_arena_slots(runner) == PONE, "initial arena slots must be 1");
    PCHECK(litenpu_runner_ensure_arena_slots(runner, PFOUR) == PFOUR,
           "ensure_arena_slots grows to 4");
    PCHECK(litenpu_runner_num_arena_slots(runner) == PFOUR, "arena slots report 4");

    /* A: Four simultaneous in-flight async requests across slots 0..3, direct BOs. */
    for (s = PZERO; s < PBATCH; ++s) {
        async_in[s] = NULL;
        async_out[s] = NULL;
        PCHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PBO_GUARD_BYTES, &async_in[s]) == LITENPU_OK &&
               async_in[s] != NULL, "alloc async in BO");
        PCHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PBO_GUARD_BYTES, &async_out[s]) == LITENPU_OK &&
               async_out[s] != NULL, "alloc async out BO");
        memcpy(litenpu_bo_host_ptr(async_in[s]), inputs[s], PIN_BYTES);
        memset(litenpu_bo_host_ptr(async_out[s]), POUT_SENTINEL, PBO_GUARD_BYTES);
    }
    litenpu_runner_reset_io_copy_stats(runner);
    memset(reqs, 0, sizeof(reqs));
    for (s = PZERO; s < PBATCH; ++s) {
        litenpu_runner_in_t in_d;
        litenpu_runner_out_t out_d;
        memset(&in_d, 0, sizeof(in_d));
        memset(&out_d, 0, sizeof(out_d));
        in_d.data = litenpu_bo_host_ptr(async_in[s]);
        in_d.byte_size = PIN_BYTES;
        in_d.bo_opt = async_in[s];
        out_d.data = litenpu_bo_host_ptr(async_out[s]);
        out_d.byte_size = POUT_BYTES;
        out_d.bo_opt = async_out[s];
        rc = litenpu_runner_submit_async(runner, s, &in_d, PONE, &out_d, PONE, PZERO, &reqs[s]);
        PCHECK(rc == LITENPU_OK && reqs[s].active && reqs[s].slot_idx == s &&
               reqs[s].fence.job_id != 0ULL, "multi-slot async submit");
    }
    {
        litenpu_runner_in_t in_d;
        litenpu_runner_out_t out_d;
        memset(&in_d, 0, sizeof(in_d));
        memset(&out_d, 0, sizeof(out_d));
        in_d.data = litenpu_bo_host_ptr(async_in[PZERO]);
        in_d.byte_size = PIN_BYTES;
        out_d.data = litenpu_bo_host_ptr(async_out[PZERO]);
        out_d.byte_size = POUT_BYTES;
        PCHECK(litenpu_runner_run_multi(runner, &in_d, PONE, &out_d, PONE, &stats) ==
               LITENPU_ERR_BUSY, "sync run rejected while async slots in flight");
    }
    PCHECK(litenpu_runner_get_io_copy_stats(runner, &cs) == LITENPU_OK &&
           cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
           cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL &&
           cs.direct_input_binding_count == (uint64_t)PBATCH &&
           cs.direct_output_binding_count == (uint64_t)PBATCH,
           "direct async zero-copy counters");
    for (s = PBATCH; s > PZERO; --s) {
        uint32_t idx = s - 1u;
        const uint8_t *out_host = (const uint8_t *)litenpu_bo_host_ptr(async_out[idx]);
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_runner_wait_async(runner, &reqs[idx], &stats);
        PCHECK(rc == LITENPU_OK && !reqs[idx].active && stats.logical_ops > 0ULL,
               "multi-slot async wait");
        PCHECK(memcmp(out_host, expected[idx], POUT_BYTES) == 0,
               "multi-slot async output 0-ULP");
        PCHECK(p_all_val(out_host + POUT_BYTES, PBO_GUARD_BYTES - POUT_BYTES, POUT_SENTINEL),
               "multi-slot async output guard untouched");
    }
    PCHECK(p_count_pinned_bos(dev) == PZERO, "multi-slot async releases BO pins");
    for (s = PZERO; s < PBATCH; ++s) {
        PCHECK(litenpu_bo_free(dev, async_in[s]) == LITENPU_OK &&
               litenpu_bo_free(dev, async_out[s]) == LITENPU_OK, "free async BOs");
    }

    /* B: Coherent vs non-coherent direct BO batch, zero copy passes, sync delta == batch. */
    PCHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                (uint64_t)PBATCH * PFRAME_STRIDE, &batch_in) == LITENPU_OK &&
           litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT,
                (uint64_t)PBATCH * PFRAME_STRIDE, &batch_out) == LITENPU_OK,
           "alloc batch parent BOs");
    batch_in_host = (uint8_t *)litenpu_bo_host_ptr(batch_in);
    batch_out_host = (uint8_t *)litenpu_bo_host_ptr(batch_out);
    for (f = PZERO; f < PBATCH; ++f) {
        memcpy(batch_in_host + (size_t)f * PFRAME_STRIDE, inputs[f], PIN_BYTES);
    }
    memset(batch_out_host, POUT_SENTINEL, (size_t)PBATCH * PFRAME_STRIDE);
    litenpu_runner_reset_io_copy_stats(runner);
    w.sync_calls = PZERO;
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_runner_run_batch_bo(runner, batch_in, PFRAME_STRIDE,
                                     batch_out, PFRAME_STRIDE, PBATCH,
                                     LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &stats);
    PCHECK(rc == LITENPU_OK, "coherent batch run_batch_bo");
    coh_sync = w.sync_calls;
    PCHECK(coh_sync > PZERO, "coherent batch records internal syncs");
    PCHECK(stats.logical_ops > 0ULL && stats.hw_layers > PZERO &&
           stats.cpu_fallback_layers == PZERO, "coherent batch stats");
    PCHECK(litenpu_runner_get_io_copy_stats(runner, &cs) == LITENPU_OK &&
           cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
           cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL &&
           cs.direct_input_binding_count == (uint64_t)PBATCH &&
           cs.direct_output_binding_count == (uint64_t)PBATCH,
           "direct batch zero-copy counters");
    for (f = PZERO; f < PBATCH; ++f) {
        const uint8_t *got = batch_out_host + (size_t)f * PFRAME_STRIDE;
        PCHECK(memcmp(got, expected[f], POUT_BYTES) == 0, "coherent batch frame 0-ULP");
        PCHECK(p_all_val(got + POUT_BYTES, PFRAME_STRIDE - POUT_BYTES, POUT_SENTINEL),
               "coherent batch frame guard untouched");
    }
    memset(batch_out_host, POUT_SENTINEL, (size_t)PBATCH * PFRAME_STRIDE);
    litenpu_runner_reset_io_copy_stats(runner);
    w.sync_calls = PZERO;
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_runner_run_batch_bo(runner, batch_in, PFRAME_STRIDE,
                                     batch_out, PFRAME_STRIDE, PBATCH, PZERO, &stats);
    PCHECK(rc == LITENPU_OK, "non-coherent batch run_batch_bo");
    non_sync = w.sync_calls;
    PCHECK(non_sync == coh_sync + (PBATCH * 2u),
           "non-coherent batch adds output syncs and input TO_DEV syncs");
    PCHECK(litenpu_runner_get_io_copy_stats(runner, &cs) == LITENPU_OK &&
           cs.input_copy_pass_count == 0ULL && cs.output_copy_pass_count == 0ULL &&
           cs.direct_input_binding_count == (uint64_t)PBATCH &&
           cs.direct_output_binding_count == (uint64_t)PBATCH,
           "non-coherent direct batch zero-copy counters");
    for (f = PZERO; f < PBATCH; ++f) {
        const uint8_t *got = batch_out_host + (size_t)f * PFRAME_STRIDE;
        PCHECK(memcmp(got, expected[f], POUT_BYTES) == 0, "non-coherent batch frame 0-ULP");
    }
    PCHECK(p_count_pinned_bos(dev) == PZERO, "batch releases BO pins");

    /* C: Staged pure-HW batch (non-64B stride => direct path ineligible). */
    PCHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                (uint64_t)PBATCH * PSTAGED_STRIDE, &staged_in) == LITENPU_OK &&
           litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT,
                (uint64_t)PBATCH * PSTAGED_STRIDE, &staged_out) == LITENPU_OK,
           "alloc staged BOs");
    staged_in_host = (uint8_t *)litenpu_bo_host_ptr(staged_in);
    staged_out_host = (uint8_t *)litenpu_bo_host_ptr(staged_out);
    memset(staged_in_host, PZERO, (size_t)PBATCH * PSTAGED_STRIDE);
    memset(staged_out_host, POUT_SENTINEL, (size_t)PBATCH * PSTAGED_STRIDE);
    for (f = PZERO; f < PBATCH; ++f) {
        memcpy(staged_in_host + (size_t)f * PSTAGED_STRIDE, inputs[f], PIN_BYTES);
    }
    litenpu_runner_reset_io_copy_stats(runner);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_runner_run_batch_bo(runner, staged_in, PSTAGED_STRIDE,
                                     staged_out, PSTAGED_STRIDE, PBATCH, PZERO, &stats);
    PCHECK(rc == LITENPU_OK && stats.logical_ops > 0ULL, "staged batch run");
    PCHECK(litenpu_runner_get_io_copy_stats(runner, &cs) == LITENPU_OK &&
           cs.input_copy_pass_count == (uint64_t)PBATCH &&
           cs.output_copy_pass_count == (uint64_t)PBATCH,
           "staged batch performs per-frame copies");
    for (f = PZERO; f < PBATCH; ++f) {
        const uint8_t *got = staged_out_host + (size_t)f * PSTAGED_STRIDE;
        PCHECK(memcmp(got, expected[f], POUT_BYTES) == 0, "staged batch frame 0-ULP");
        PCHECK(p_all_val(got + POUT_BYTES, PSTAGED_STRIDE - POUT_BYTES, POUT_SENTINEL),
               "staged batch frame guard untouched");
    }
    PCHECK(p_count_pinned_bos(dev) == PZERO, "staged batch releases BO pins");

    /* D: yolov8n-like 4-frame serial sync vs direct zero-copy batch host timing. */
    {
        uint64_t serial_ns;
        uint64_t batch_ns;
        uint64_t t0;
        uint32_t rep;
        uint8_t tmp_out[POUT_BYTES];
        for (rep = PZERO; rep < PTWO; ++rep) {
            for (f = PZERO; f < PBATCH; ++f) {
                (void)litenpu_runner_run(runner,
                    (const uint8_t *)litenpu_bo_host_ptr(batch_in) +
                        (size_t)f * PFRAME_STRIDE,
                    PIN_BYTES, tmp_out, POUT_BYTES, NULL);
            }
            (void)litenpu_runner_run_batch_bo(runner, batch_in, PFRAME_STRIDE,
                                              batch_out, PFRAME_STRIDE, PBATCH,
                                              LITENPU_RUNNER_FLAG_DMA_COHERENT_IO,
                                              NULL);
        }
        /* Deterministic baseline: four serial sync frames each pay input+output staging copy. */
        litenpu_runner_reset_io_copy_stats(runner);
        for (f = PZERO; f < PBATCH; ++f) {
            PCHECK(litenpu_runner_run(runner,
                       (const uint8_t *)litenpu_bo_host_ptr(batch_in) +
                           (size_t)f * PFRAME_STRIDE,
                       PIN_BYTES, tmp_out, POUT_BYTES, NULL) == LITENPU_OK,
                   "serial baseline frame");
        }
        PCHECK(litenpu_runner_get_io_copy_stats(runner, &cs) == LITENPU_OK &&
               cs.input_copy_pass_count == (uint64_t)PBATCH &&
               cs.output_copy_pass_count == (uint64_t)PBATCH,
               "serial baseline pays staging copies");
        t0 = p_now_ns();
        for (rep = PZERO; rep < PTIMING_REPS; ++rep) {
            for (f = PZERO; f < PBATCH; ++f) {
                rc = litenpu_runner_run(runner,
                    (const uint8_t *)litenpu_bo_host_ptr(batch_in) +
                        (size_t)f * PFRAME_STRIDE,
                    PIN_BYTES, tmp_out, POUT_BYTES, NULL);
                if (rc != LITENPU_OK) break;
            }
            if (rc != LITENPU_OK) break;
        }
        serial_ns = p_now_ns() - t0;
        PCHECK(rc == LITENPU_OK, "serial timing runs");
        litenpu_runner_reset_io_copy_stats(runner);
        t0 = p_now_ns();
        for (rep = PZERO; rep < PTIMING_REPS; ++rep) {
            rc = litenpu_runner_run_batch_bo(runner, batch_in, PFRAME_STRIDE,
                                             batch_out, PFRAME_STRIDE, PBATCH,
                                             LITENPU_RUNNER_FLAG_DMA_COHERENT_IO,
                                             NULL);
            if (rc != LITENPU_OK) break;
        }
        batch_ns = p_now_ns() - t0;
        PCHECK(rc == LITENPU_OK, "batch timing runs");
        PCHECK(litenpu_runner_get_io_copy_stats(runner, &cs) == LITENPU_OK &&
               cs.input_copy_pass_count == 0ULL &&
               cs.output_copy_pass_count == 0ULL &&
               cs.direct_input_binding_count == (uint64_t)(PBATCH * PTIMING_REPS) &&
               cs.direct_output_binding_count == (uint64_t)(PBATCH * PTIMING_REPS),
               "direct batch wall loop zero-copy counters");
        printf("PERF p6_yolo_like serial4_ns=%llu batch4_ns=%llu reps=%u\n",
               (unsigned long long)(serial_ns / PTIMING_REPS),
               (unsigned long long)(batch_ns / PTIMING_REPS),
               (unsigned)PTIMING_REPS);
    }

    PCHECK(litenpu_bo_free(dev, batch_in) == LITENPU_OK &&
           litenpu_bo_free(dev, batch_out) == LITENPU_OK &&
           litenpu_bo_free(dev, staged_in) == LITENPU_OK &&
           litenpu_bo_free(dev, staged_out) == LITENPU_OK, "free batch BOs");
    litenpu_runner_destroy(runner);
    litenpu_model_destroy(model);
    p_close_wrap_dev(dev, &w);
    for (s = PZERO; s < PBATCH; ++s) {
        free(inputs[s]);
        free(expected[s]);
    }
    free(pkg);
    printf("PASS P6_BAREMETAL_BATCH_MULTISLOT_ZEROCOPY_0ULP coh_sync=%u non_sync=%u\n",
           coh_sync, non_sync);
    return POK;
}
"""


def _find_cc() -> str:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if argv:
        if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
            raise AssertionError(f"configured CC {argv[0]!r} not found")
        return argv[0]
    for candidate in ("gcc", "cc", "clang"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    raise AssertionError("host C compiler unavailable")


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C sources")
    return [manifest_path.parent / rel for rel in rels]


def _compile_probe(cc: str) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"
    manifest = _REPO_ROOT / "driver" / "sources.mk"
    env = get_tool_env(include_vivado=False)
    src = _WORK_DIR / "p6_batch_probe.c"
    src.write_text(_PROBE_C, encoding="utf-8")
    obj_dir = _WORK_DIR / "objs_p6_batch"
    obj_dir.mkdir(parents=True, exist_ok=True)
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = (
        _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    all_srcs = [src, *common_srcs, *backend_srcs]
    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_LINK_LINUX_BACKENDS",
        "-O2",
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

    def _compile_one(item: tuple[Path, int]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        path, idx = item
        is_backend = path.parent.resolve() == bak_dir.resolve()
        std = "-std=gnu99" if is_backend else "-std=c99"
        obj = obj_dir / f"{idx}_{path.parent.name}_{path.stem}.o"
        cmd = [cc, std, *base_flags, "-c", str(path), "-o", str(obj)]
        return obj, subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=120, check=False,
        )

    items = list(zip(all_srcs, range(len(all_srcs))))
    objs: list[Path] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
        for path, (obj, proc) in zip(
            all_srcs, pool.map(lambda it: _compile_one(it), items)
        ):
            if proc.returncode != 0:
                failures.append(f"compile {path.name}:\n{proc.stdout}{proc.stderr}")
            else:
                objs.append(obj)
    if failures:
        raise AssertionError("\n".join(failures))
    bin_path = _WORK_DIR / "p6_batch_probe"
    link = subprocess.run(
        [cc, "-O2", "-pthread", *[str(o) for o in objs], "-lm", "-o", str(bin_path)],
        cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=120, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(f"link failed:\n{link.stdout}{link.stderr}")
    return bin_path


class TestP6BaremetalBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.cc = _find_cc()
        _write_fixture()
        cls.probe_bin = _compile_probe(cls.cc)
        cls.env = get_tool_env(include_vivado=False)

    def test_01_multislot_async_and_zero_copy_batch(self) -> None:
        proc = subprocess.run(
            [str(self.probe_bin), str(_FIXTURE_DIR)],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"P6 batch probe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS P6_BAREMETAL_BATCH_MULTISLOT_ZEROCOPY_0ULP", proc.stdout)
        self.assertIn("PERF p6_yolo_like", proc.stdout)


if __name__ == "__main__":
    unittest.main()
