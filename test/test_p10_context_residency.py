#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 10 context-workspace residency + adapter context reclaim regression tests.

Covers:
  * 64 KiB ONCHIP workspace fallback: public contexts and direct runtime
    workspaces reserve ONCHIP while per-core capacity is available, then
    transparently map the planned ONCHIP slot to a DDR ARENA BO once all
    compatible cores are exhausted (including mixed slot-4 ONCHIP / slot-6 DDR
    plans merged into one shared ARENA root with a subview); concurrent
    multi-context execution stays 0-ULP and frees all BOs/reservations on
    destroy; explicit-core hard-affinity ONCHIP diagnostics remain strict;
  * ExecuTorch adapter bounded context pool: concurrent shared-handle execute
    across threads (>2) with 64 KiB ONCHIP fallback, sequential thread churn
    bounded by kMaxRetainedContexts, >16 alternating handles on one thread
    keeping one context per handle, async lease safety, 0-ULP;
  * ONNX Runtime adapter slot-pool burst/thread churn: concurrent computes
    across >4 threads on a 64 KiB ONCHIP model (fallback works), idle-slot
    trim on return, sequential churn reuse, 0-ULP, clean destroy;
  * sync-bake -> lazy grow ONCHIP demotion / mixed slot-4 pair_from_onchip
    shared-root merge -> async/batch/sync 0-ULP with rebaked descriptors, plus
    forced mixed fallback batch/async lifecycle and explicit pair_from_onchip
    runtime accounting/binding-window assertions.

All generated artifacts stay under the repository ``build/`` directory; no skips.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, IO_DIR_INPUT, IO_DIR_OUTPUT, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import get_driver_include_dir

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK = Path(get_build_dir("p10", "context_residency"))
_FIX = _WORK / "fixtures"
_ONCHIP_ARENA_BYTES = 64 * 1024
_ONCHIP_CTX_REQUIRED_BYTES = 32 * 1024


def _run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        env=env if env is not None else get_tool_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _build_micro_gemm_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(310)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr) -> str:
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
        nodes.append(helper.make_node("DequantizeLinear", [wqn, wsn, wzn], [wdq], axis=0, name=f"{tag}_dq"))
        b_i32 = rng.integers(-60, 61, size=(n,), dtype=np.int32)
        bs = (np.float64(0.035) * np.asarray(sc, dtype=np.float64)).astype(np.float32)
        bq = const(f"{tag}_bq", b_i32)
        bsn = const(f"{tag}_bs", bs)
        bzn = const(f"{tag}_bz", np.zeros((n,), dtype=np.int32))
        bdq = f"{tag}_bdq"
        nodes.append(helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], name=f"{tag}_bdql", axis=0))
        raw = f"{tag}_raw"
        nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        if act == "relu":
            r = f"{tag}_relu"
            nodes.append(helper.make_node("Relu", [raw], [r], name=r))
            return qdq(r, tag, 0.045, -128)
        return qdq(raw, tag, 0.045, 0)

    x = qdq("X", "in", 0.03, -6)
    h = linear(x, "fc0", 24, 24, act="relu")
    y = linear(h, "fc_out", 24, 12, act=None)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="param_gemm_out_id"))
    graph = helper.make_graph(
        nodes,
        "p10_onchip_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _load_prepare_model_bundle():
    spec = importlib.util.spec_from_file_location(
        "prepare_model_bundle_p10_mod",
        _REPO_ROOT / "deploy" / "riscv_linux" / "prepare_model_bundle.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _emu_io(emu: GoldenTileEmulator) -> tuple[bytes, bytes]:
    rng = np.random.default_rng(10101)
    in_b = next(r for r in emu.io_bindings if int(r.direction) == int(IO_DIR_INPUT))
    out_b = next(r for r in emu.io_bindings if int(r.direction) == int(IO_DIR_OUTPUT))
    q_in = rng.integers(-128, 128, size=int(in_b.byte_size), dtype=np.int8)
    expected = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)
    assert expected.size == int(out_b.byte_size)
    return np.ascontiguousarray(q_in).tobytes(), np.ascontiguousarray(expected).tobytes()


def _emu_vectors(emu: GoldenTileEmulator, count: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    in_b = next(r for r in emu.io_bindings if int(r.direction) == int(IO_DIR_INPUT))
    out_b = next(r for r in emu.io_bindings if int(r.direction) == int(IO_DIR_OUTPUT))
    out = bytearray()
    for _ in range(count):
        q_in = rng.integers(-128, 128, size=int(in_b.byte_size), dtype=np.int8)
        expected = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)
        assert expected.size == int(out_b.byte_size)
        out.extend(np.ascontiguousarray(q_in).tobytes())
        out.extend(np.ascontiguousarray(expected).tobytes())
    return bytes(out)


def _swap_mixed_slots_4_6(pkg: bytes) -> bytes:
    """Craft a non-canonical mixed package (ONCHIP slot 6, DDR sibling slot 4).

    Canonical mixed plans keep ONCHIP layout in slot 4 and the DDR arena sibling in
    slot 6; the runtime rejects this swapped layout deterministically (`UNSUPPORTED_OP`).
    """
    parsed = ps.parse_v6_package(pkg)

    def sw(slot: int) -> int:
        return 6 if slot == 4 else (4 if slot == 6 else slot)

    def swap_access(a):
        return dataclasses.replace(a, buffer_slot=sw(int(a.buffer_slot)))

    tensors = tuple(
        dataclasses.replace(
            t,
            spans=tuple(
                dataclasses.replace(sp, buffer_slot=sw(int(sp.buffer_slot)))
                for sp in t.spans
            ),
        )
        for t in parsed.tensors
    )
    steps = []
    for st in parsed.steps:
        tl = st.tile_loop
        stages = tuple(
            dataclasses.replace(
                sg,
                access=tuple(swap_access(a) for a in sg.access),
            )
            for sg in tl.stages
        )
        steps.append(
            dataclasses.replace(
                st,
                access=tuple(swap_access(a) for a in st.access),
                tile_loop=dataclasses.replace(tl, stages=stages),
            )
        )
    buffers = list(parsed.buffers)
    buffers[4] = dataclasses.replace(parsed.buffers[6], slot=4)
    buffers[6] = dataclasses.replace(parsed.buffers[4], slot=6)
    relocs = tuple(
        dataclasses.replace(r, bo_slot=sw(int(r.bo_slot)))
        for r in parsed.relocs
    )
    out = ps.build_v6_package(
        parsed.plan,
        tensors=tensors,
        steps=tuple(steps),
        buffers=tuple(buffers),
        relocs=relocs,
    )
    ps.parse_v6_package(out)
    return out


def _write_fixtures() -> dict[str, Path | int]:
    _FIX.mkdir(parents=True, exist_ok=True)
    pure_cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=_ONCHIP_ARENA_BYTES)
    pure_model = _build_micro_gemm_onnx()
    pure_res = pb.compile_onnx_to_v6_package(pure_model, hw_config=pure_cfg)
    pure_parsed = ps.parse_v6_package(pure_res.pkg_bytes)
    assert int(ps.LayoutKind.ONCHIP) in [int(t.layout_kind) for t in pure_parsed.plan.tensors]
    assert 0 < int(pure_parsed.plan_header.total_onchip_bytes) <= _ONCHIP_CTX_REQUIRED_BYTES
    pure_pkg = ps.build_v6_package(pure_parsed.plan, total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES)
    ps.parse_v6_package(pure_pkg)
    pure_emu = GoldenTileEmulator(pure_res.pkg_bytes, hw_config=pure_cfg)
    pure_in, pure_exp = _emu_io(pure_emu)

    prep = _load_prepare_model_bundle()
    mixed_onnx = _FIX / "mixed_cnn.onnx"
    prep.build_representative_cnn_onnx(mixed_onnx)
    mixed_cfg = HardwareConfig(
        features=HWFeature.CORE_BASE,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=_ONCHIP_ARENA_BYTES,
    )
    mixed_res = pb.compile_onnx_to_v6_package(onnx.load(str(mixed_onnx)), hw_config=mixed_cfg)
    mixed_parsed = ps.parse_v6_package(mixed_res.pkg_bytes)
    assert len(mixed_parsed.plan.buffers) == 7
    assert 0 < int(mixed_parsed.plan_header.total_onchip_bytes) <= _ONCHIP_CTX_REQUIRED_BYTES
    mixed_pkg = ps.build_v6_package(mixed_parsed.plan, total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES)
    ps.parse_v6_package(mixed_pkg)
    mixed_reorder_pkg = _swap_mixed_slots_4_6(mixed_pkg)
    mixed_emu = GoldenTileEmulator(mixed_res.pkg_bytes, hw_config=mixed_cfg)
    mixed_in, mixed_exp = _emu_io(mixed_emu)
    pure_emu_vectors = GoldenTileEmulator(pure_res.pkg_bytes, hw_config=pure_cfg)
    pure_vectors = _emu_vectors(pure_emu_vectors, 4, 10202)
    mixed_vectors = _emu_vectors(mixed_emu, 4, 10203)

    mixed_vit_cfg = HardwareConfig(
        features=HWFeature.VIT,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=1024,
    )
    mixed_vit_res = pb.compile_onnx_to_v6_package(
        onnx.load(str(mixed_onnx)), hw_config=mixed_vit_cfg
    )
    mixed_vit_parsed = ps.parse_v6_package(mixed_vit_res.pkg_bytes)
    assert len(mixed_vit_parsed.plan.buffers) == 7
    assert int(mixed_vit_parsed.plan_header.total_onchip_bytes) == 1024
    assert all(int(st.kind) == 0 for st in mixed_vit_parsed.plan.steps)
    mixed_vit_emu = GoldenTileEmulator(mixed_vit_res.pkg_bytes,
                                       hw_config=mixed_vit_cfg)
    mixed_vit_vectors = _emu_vectors(mixed_vit_emu, 4, 10204)

    paths: dict[str, Path | int] = {
        "pure_pkg": _FIX / "pkg_pure_onchip32k.bin",
        "pure_in": _FIX / "pure_in.bin",
        "pure_exp": _FIX / "pure_exp.bin",
        "mixed_pkg": _FIX / "pkg_mixed_onchip32k.bin",
        "mixed_reorder_pkg": _FIX / "pkg_mixed_reorder_onchip32k.bin",
        "mixed_in": _FIX / "mixed_in.bin",
        "mixed_exp": _FIX / "mixed_exp.bin",
        "pure_vectors": _FIX / "pure_vectors.bin",
        "mixed_vit_pkg": _FIX / "pkg_mixed_vit_pure.bin",
        "mixed_vit_vectors": _FIX / "mixed_vit_vectors.bin",
        "req": _ONCHIP_CTX_REQUIRED_BYTES,
    }
    paths["pure_pkg"].write_bytes(pure_pkg)
    paths["pure_in"].write_bytes(pure_in)
    paths["pure_exp"].write_bytes(pure_exp)
    paths["mixed_pkg"].write_bytes(mixed_pkg)
    paths["mixed_reorder_pkg"].write_bytes(mixed_reorder_pkg)
    paths["mixed_in"].write_bytes(mixed_in)
    paths["mixed_exp"].write_bytes(mixed_exp)
    paths["pure_vectors"].write_bytes(pure_vectors)
    paths["mixed_vit_pkg"].write_bytes(mixed_vit_res.pkg_bytes)
    paths["mixed_vit_vectors"].write_bytes(mixed_vit_vectors)
    return paths


_RUNTIME_PROBE_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_context.h"

#define PROBE_OK 0
#define PROBE_FAIL 1
#define PROBE_ONCHIP_KB 64u
#define PROBE_ONCHIP_BYTES (64ULL * 1024ULL)
#define PROBE_NUM_CTX 5u
#define PROBE_THREADS 5u

#define CHECK(cond, msg) \
    do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); return PROBE_FAIL; } } while (0)

static uint8_t *probe_read_file(const char *path, size_t *len_out)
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
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int probe_open_mock_kb(litenpu_device_t **dev, uint32_t cores,
                              uint32_t onchip_kb)
{
    char uri[96];
    snprintf(uri, sizeof(uri), "mock://?cores=%u&features=0xf&onchip_kb=%u",
             (unsigned)cores, (unsigned)onchip_kb);
    return litenpu_open_uri(uri, NULL, dev);
}

static int probe_open_mock(litenpu_device_t **dev, uint32_t cores)
{
    return probe_open_mock_kb(dev, cores, PROBE_ONCHIP_KB);
}

static int probe_load(litenpu_device_t *dev, const char *path, litenpu_model_t **model)
{
    litenpu_model_cfg_t cfg;
    litenpu_model_cfg_init_default(&cfg);
    cfg.copy_pkg_blob = true;
    return litenpu_model_load_file(dev, path, &cfg, model);
}

static void probe_make_view(litenpu_tensor_view_t *v, const litenpu_io_info_t *info, void *data)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = info->dtype;
    v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim = info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++d) {
        v->shape[d] = (int64_t)info->shape[d];
    }
}

static uint32_t probe_active_bos(const litenpu_device_t *dev, int space_filter)
{
    uint32_t n = 0u;
    uint32_t i;
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use && (space_filter < 0 || bo->space_id == (uint8_t)space_filter)) ++n;
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use && (space_filter < 0 || bo->space_id == (uint8_t)space_filter)) ++n;
        }
    }
    return n;
}

typedef struct {
    litenpu_context_t *ctx;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    uint8_t *out_buf;
    size_t out_len;
    const uint8_t *exp;
    int rc;
} thread_run_t;

static void *probe_ctx_thread(void *arg)
{
    thread_run_t *t = (thread_run_t *)arg;
    litenpu_run_stats_t st;
    memset(&st, 0, sizeof(st));
    memset(t->out_buf, 0x5a, t->out_len);
    t->rc = litenpu_context_run(t->ctx, &t->in_v, 1u, &t->out_v, 1u, &st);
    return NULL;
}

static litenpu_context_t *probe_make_context(litenpu_model_t *model, uint32_t preferred_core,
                                             litenpu_load_diag_t *diag)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    int rc;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = preferred_core;
    rc = litenpu_model_create_context_ex(model, &ccfg, &ctx, diag);
    if (rc != LITENPU_OK) return NULL;
    return ctx;
}

static int probe_public_case(const char *pkg_path, const char *in_path,
                             const char *exp_path, uint64_t req, int num_ctx)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_context_t *ctx[PROBE_NUM_CTX];
    pthread_t th[PROBE_NUM_CTX];
    thread_run_t tr[PROBE_NUM_CTX];
    litenpu_io_info_t in_info, out_info;
    litenpu_device_info_t info_base, info_model, info_all;
    uint8_t *in_bytes = NULL, *exp_bytes = NULL;
    size_t in_len = 0u, exp_len = 0u;
    uint32_t bo_model;
    int i;
    int rc;

    memset(ctx, 0, sizeof(ctx));
    memset(tr, 0, sizeof(tr));
    in_bytes = probe_read_file(in_path, &in_len);
    exp_bytes = probe_read_file(exp_path, &exp_len);
    CHECK(in_bytes != NULL && exp_bytes != NULL && in_len > 0u && exp_len > 0u, "read public fixtures");
    CHECK(probe_open_mock(&dev, 1u) == LITENPU_OK && dev != NULL, "open public mock");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "public info base");
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_OK && model != NULL, "load public model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "public info model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt) && litenpu_rt_model_get_onchip_required_bytes(rt) == req, "public onchip req");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK, "public in info");
    CHECK(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK, "public out info");
    CHECK((size_t)in_info.byte_size == in_len && (size_t)out_info.byte_size == exp_len, "public fixture sizes");
    bo_model = probe_active_bos(dev, -1);
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == PROBE_ONCHIP_BYTES, "public onchip initial");

    for (i = 0; i < num_ctx; ++i) {
        litenpu_load_diag_t diag;
        litenpu_load_diag_init(&diag);
        ctx[i] = probe_make_context(model, LITENPU_CORE_ANY, &diag);
        CHECK(ctx[i] != NULL, "public context create fallback");
        CHECK(diag.code == LITENPU_OK && diag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE, "public ctx diag");
        if (i < 2) {
            CHECK(litenpu_onchip_avail_bytes(dev, 0u) ==
                  (uint64_t)(2 - (i + 1)) * req, "public onchip reservation progress");
        } else {
            CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 0ULL, "public fallback keeps onchip full");
        }
    }
    CHECK(probe_active_bos(dev, (int)LITENPU_SPACE_ONCHIP) == 2u,
          "exactly two ONCHIP workspace BOs retained");
    CHECK(litenpu_get_device_info(dev, &info_all) == LITENPU_OK && info_all.mem_free_bytes < info_base.mem_free_bytes,
          "public contexts charged device memory");

    for (i = 0; i < num_ctx; ++i) {
        tr[i].ctx = ctx[i];
        tr[i].out_buf = (uint8_t *)malloc(exp_len);
        CHECK(tr[i].out_buf != NULL, "public out alloc");
        tr[i].out_len = exp_len;
        tr[i].exp = exp_bytes;
        probe_make_view(&tr[i].in_v, &in_info, in_bytes);
        probe_make_view(&tr[i].out_v, &out_info, tr[i].out_buf);
        CHECK(pthread_create(&th[i], NULL, probe_ctx_thread, &tr[i]) == 0, "create ctx thread");
    }
    for (i = 0; i < num_ctx; ++i) {
        CHECK(pthread_join(th[i], NULL) == 0, "join ctx thread");
        CHECK(tr[i].rc == LITENPU_OK, "public ctx run");
        CHECK(memcmp(tr[i].out_buf, exp_bytes, exp_len) == 0, "public ctx 0-ULP");
        free(tr[i].out_buf);
    }
    CHECK(probe_active_bos(dev, (int)LITENPU_SPACE_ONCHIP) == 2u,
          "concurrent runs preserve ONCHIP mapping");
    for (i = 0; i < num_ctx; ++i) litenpu_context_destroy(ctx[i]);
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == PROBE_ONCHIP_BYTES, "destroy restores onchip");
    CHECK(probe_active_bos(dev, -1) == bo_model, "destroy restores BOs");
    CHECK(litenpu_get_device_info(dev, &info_all) == LITENPU_OK &&
          info_all.mem_free_bytes == info_model.mem_free_bytes, "destroy restores device free");
    litenpu_model_destroy(model);
    CHECK(probe_active_bos(dev, -1) == 0u, "model destroy frees BOs");
    CHECK(litenpu_get_device_info(dev, &info_all) == LITENPU_OK &&
          info_all.mem_free_bytes == info_base.mem_free_bytes, "model destroy restores device free");
    litenpu_close(dev);
    free(in_bytes);
    free(exp_bytes);
    (void)rc;
    return PROBE_OK;
}

static int probe_runtime_fallback(const char *pkg_path, uint64_t req, int mixed)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t ws0, ws1, ws3;
    litenpu_rt_sync_state_t sync0, sync1, sync3;
    litenpu_binding_table_t bt;
    const litenpu_rt_slot_t *fb_slot = NULL;
    const litenpu_rt_slot_t *sib_slot = NULL;
    const litenpu_rt_slot_t *s;
    lp_slot_binding_t sb;
    unsigned char tmp[4096];
    uint32_t len = 0u;
    uint32_t i;
    uint32_t bo_model;

    CHECK(probe_open_mock(&dev, 1u) == LITENPU_OK && dev != NULL, "open runtime mock");
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_OK && model != NULL, "load runtime model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_get_onchip_required_bytes(rt) == req, "runtime req");
    bo_model = probe_active_bos(dev, -1);
    memset(&ws0, 0, sizeof(ws0));
    memset(&ws1, 0, sizeof(ws1));
    memset(&ws3, 0, sizeof(ws3));

    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.allow_onchip_ddr_fallback = true;
    wcfg.sync_state = &sync0;
    CHECK(litenpu_rt_workspace_init(&ws0, dev, rt, &wcfg) == LITENPU_OK, "ws0 init");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws0) == 0u && litenpu_rt_workspace_get_onchip_reserved_bytes(&ws0) == req, "ws0 onchip");
    wcfg.sync_state = &sync1;
    CHECK(litenpu_rt_workspace_init(&ws1, dev, rt, &wcfg) == LITENPU_OK, "ws1 init");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws1) == 0u && litenpu_rt_workspace_get_onchip_reserved_bytes(&ws1) == req, "ws1 onchip");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 0ULL, "onchip full");
    wcfg.sync_state = &sync3;
    CHECK(litenpu_rt_workspace_init(&ws3, dev, rt, &wcfg) == LITENPU_OK, "ws3 fallback init");
    CHECK(litenpu_rt_workspace_is_initialized(&ws3), "ws3 initialized");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws3) == 1u, "ws3 fallback flag");
    CHECK(litenpu_rt_workspace_get_onchip_reserved_bytes(&ws3) == 0ULL, "ws3 onchip reserved zero");
    CHECK(litenpu_rt_workspace_get_onchip_fallback_bytes(&ws3) == req, "ws3 fallback bytes");
    CHECK(litenpu_rt_workspace_get_onchip_fallback_mask(&ws3) != 0u, "ws3 fallback mask");
    CHECK(litenpu_rt_workspace_required_bytes(&ws3) == litenpu_rt_workspace_get_device_required_bytes(&ws3), "ws3 device required");
    for (i = 0u; i < litenpu_rt_workspace_get_slot_count(&ws3); ++i) {
        s = litenpu_rt_workspace_get_slot(&ws3, i);
        CHECK(s != NULL, "ws3 slot");
        if (s->space_id == (uint8_t)LITENPU_SPACE_ARENA) {
            if (s->reserved1 != 0u) fb_slot = s;
            else if (s->bo != NULL && s->plan_size_bytes > 0ULL) sib_slot = s;
        }
    }
    CHECK(fb_slot != NULL && fb_slot->bo != NULL, "fallback slot mapped");
    CHECK(fb_slot->space_id == (uint8_t)LITENPU_SPACE_ARENA &&
          fb_slot->layout_onchip == 0u && fb_slot->reserved1 == 1u, "fallback slot fields");
    CHECK(fb_slot->bo->space_id == (uint8_t)LITENPU_SPACE_ARENA &&
          fb_slot->bo->partition == (uint8_t)LITENPU_BO_ARENA &&
          fb_slot->bo->host_ptr != NULL, "fallback BO DDR arena");
    if (mixed) {
        CHECK(sib_slot != NULL && sib_slot->bo != NULL, "mixed ddr sibling slot");
        CHECK(fb_slot->bo->is_subview != 0u && fb_slot->bo->parent == sib_slot->bo,
              "mixed fallback subview parent");
        CHECK(fb_slot->bo->dev_addr ==
              sib_slot->bo->dev_addr + fb_slot->bo->sub_offset, "subview address");
    } else {
        CHECK(fb_slot->bo->is_subview == 0u && sib_slot == NULL, "pure fallback root BO");
    }
    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws3, &bt) == LITENPU_OK,
          "fallback binding table");
    CHECK((bt.valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_ARENA)) != 0u,
          "arena binding present");
    CHECK(litenpu_rt_workspace_get_slot_binding(rt, &ws3, fb_slot->slot, &sb) == LITENPU_OK,
          "fallback slot binding");
    CHECK(sb.valid == 1u && sb.space_id == (uint8_t)LITENPU_SPACE_ARENA, "fallback binding fields");
    if (mixed) {
        CHECK(sb.base_addr64 == sib_slot->bo->dev_addr &&
              sb.window_offset == fb_slot->bo->sub_offset, "mixed fallback binding window");
    } else {
        CHECK(sb.base_addr64 == fb_slot->bo->dev_addr && sb.window_offset == 0ULL,
              "pure fallback binding base");
    }
    {
        uint32_t tlen = (uint32_t)(sizeof(tmp) < litenpu_rt_model_get_loaded(rt)->templates_bytes ? sizeof(tmp) : litenpu_rt_model_get_loaded(rt)->templates_bytes);
        if (tlen == litenpu_rt_model_get_loaded(rt)->templates_bytes) {
            CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws3, tmp, &len) == LITENPU_OK,
                  "fallback prepare templates");
            CHECK(len == litenpu_rt_model_get_loaded(rt)->templates_bytes, "fallback template length");
        }
    }
    CHECK(litenpu_rt_workspace_grow_slices(&ws3, 2u) == LITENPU_OK,
          "fallback grow slices 2");
    CHECK(litenpu_rt_workspace_required_bytes(&ws3) == litenpu_rt_workspace_get_device_required_bytes(&ws3),
          "fallback grow required bytes");
    CHECK(litenpu_rt_workspace_get_onchip_fallback_bytes(&ws3) == req, "fallback grow preserves reservation bytes");
    CHECK(litenpu_rt_workspace_get_onchip_reserved_bytes(&ws3) == 0ULL, "fallback grow keeps onchip reserved zero");
    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws3, &bt) == LITENPU_OK,
          "fallback grow binding table");
    if (mixed) {
        CHECK(fb_slot != NULL && fb_slot->bo != NULL && fb_slot->bo->is_subview != 0u &&
              fb_slot->bo->parent == sib_slot->bo && sib_slot->bo->ref_count == 2u,
              "mixed fallback grow preserves shared root subview");
    } else {
        CHECK(fb_slot != NULL && fb_slot->bo != NULL && fb_slot->bo->is_subview == 0u,
              "pure fallback grow root");
    }
    {
        uint32_t tlen = (uint32_t)(sizeof(tmp) < litenpu_rt_model_get_loaded(rt)->templates_bytes ? sizeof(tmp) : litenpu_rt_model_get_loaded(rt)->templates_bytes);
        if (tlen == litenpu_rt_model_get_loaded(rt)->templates_bytes) {
            CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws3, tmp, &len) == LITENPU_OK,
                  "fallback grow prepare templates");
            CHECK(len == litenpu_rt_model_get_loaded(rt)->templates_bytes, "fallback grow template length");
        }
    }
    litenpu_rt_workspace_fini(&ws3);
    litenpu_rt_workspace_fini(&ws1);
    litenpu_rt_workspace_fini(&ws0);
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == PROBE_ONCHIP_BYTES, "runtime destroy onchip");
    CHECK(probe_active_bos(dev, -1) == bo_model, "runtime destroy BOs");
    litenpu_model_destroy(model);
    CHECK(probe_active_bos(dev, -1) == 0u, "runtime model destroy");
    litenpu_close(dev);
    return PROBE_OK;
}

#define PROBE_PAD64(v) ((((uint64_t)(v)) + 63ULL) & ~63ULL)

/* Grow/rollback/teardown accounting on the canonical mixed package (ONCHIP slot 4
 * fallback subview, DDR sibling slot 6 shared-root parent). Non-canonical reordered
 * packages are rejected by probe_runtime_reorder_reject. */
static int probe_runtime_mixed_grow(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t ws0, ws1, ws3;
    litenpu_rt_sync_state_t sync0, sync1, sync3;
    litenpu_binding_table_t bt;
    litenpu_rt_slot_overrides_t ov;
    const litenpu_rt_slot_t *fb_slot = NULL;
    const litenpu_rt_slot_t *sib_slot = NULL;
    const litenpu_rt_slot_t *ms_s;
    litenpu_bo_t *old_fb = NULL;
    litenpu_bo_t *old_sib = NULL;
    litenpu_bo_t *dummy = NULL;
    litenpu_bo_t slice_s, slice_f;
    lp_slot_binding_t sb_s, sb_f;
    litenpu_device_info_t dinfo;
    uint64_t base_s, base_f, pad_s, pad_f, stride, target;
    uint64_t old_sib_size, old_sib_alloc, old_sib_bsize, old_sib_abytes;
    uint64_t old_fb_size, old_fb_alloc, old_fb_bsize, old_fb_abytes;
    uint64_t old_dev_req, old_req, old_fb_bytes, old_res_avail;
    uint32_t old_mask;
    uint32_t bo_model, bo_before_ws3, bo_after_init;
    uint32_t i;
    uint32_t attempt;
    uint8_t *tbuf = NULL;
    uint32_t tlen = 0u;
    int rc;

    CHECK(probe_open_mock(&dev, 1u) == LITENPU_OK && dev != NULL, "open reorder mock");
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_OK && model != NULL, "load reorder model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_get_onchip_required_bytes(rt) == req, "reorder runtime req");
    bo_model = probe_active_bos(dev, -1);
    memset(&ws0, 0, sizeof(ws0));
    memset(&ws1, 0, sizeof(ws1));
    memset(&ws3, 0, sizeof(ws3));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.allow_onchip_ddr_fallback = true;
    wcfg.sync_state = &sync0;
    CHECK(litenpu_rt_workspace_init(&ws0, dev, rt, &wcfg) == LITENPU_OK, "reorder ws0 init");
    wcfg.sync_state = &sync1;
    CHECK(litenpu_rt_workspace_init(&ws1, dev, rt, &wcfg) == LITENPU_OK, "reorder ws1 init");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 0ULL, "reorder onchip full");
    bo_before_ws3 = probe_active_bos(dev, -1);
    wcfg.sync_state = &sync3;
    CHECK(litenpu_rt_workspace_init(&ws3, dev, rt, &wcfg) == LITENPU_OK, "reorder ws3 fallback init");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws3) == 1u && litenpu_rt_workspace_get_onchip_reserved_bytes(&ws3) == 0ULL,
          "reorder fallback flags");
    CHECK(litenpu_rt_workspace_get_onchip_fallback_bytes(&ws3) == req, "reorder fallback bytes");
    CHECK((litenpu_rt_workspace_get_onchip_fallback_mask(&ws3) & (1u << 4)) != 0u, "reorder fallback mask slot4");
    for (i = 0u; i < litenpu_rt_workspace_get_slot_count(&ws3); ++i) {
        const litenpu_rt_slot_t *sl = litenpu_rt_workspace_get_slot(&ws3, i);
        CHECK(sl != NULL, "reorder slot");
        if (sl->space_id == (uint8_t)LITENPU_SPACE_ARENA) {
            if (sl->reserved1 != 0u) {
                fb_slot = sl;
            } else if (sl->bo != NULL && sl->plan_size_bytes > 0ULL) {
                sib_slot = sl;
            }
        }
    }
    CHECK(fb_slot != NULL && sib_slot != NULL, "reorder fallback/sibling found");
    CHECK(fb_slot->slot == 4u && sib_slot->slot == 6u,
          "reorder fallback slot4 and DDR sibling slot6");
    CHECK(fb_slot->bo != NULL && sib_slot->bo != NULL &&
          fb_slot->bo->is_subview != 0u && fb_slot->bo->parent == sib_slot->bo,
          "reorder fallback subview parent");
    CHECK(sib_slot->bo->ref_count == 2u, "reorder initial root refcount 2");
    old_fb = fb_slot->bo;
    old_sib = sib_slot->bo;
    old_fb_size = old_fb->size_bytes;
    old_fb_alloc = old_fb->alloc_bytes;
    old_fb_bsize = fb_slot->bo_size_bytes;
    old_fb_abytes = fb_slot->alloc_bytes;
    old_sib_size = old_sib->size_bytes;
    old_sib_alloc = old_sib->alloc_bytes;
    old_sib_bsize = sib_slot->bo_size_bytes;
    old_sib_abytes = sib_slot->alloc_bytes;
    old_dev_req = litenpu_rt_workspace_get_device_required_bytes(&ws3);
    old_req = litenpu_rt_workspace_required_bytes(&ws3);
    old_fb_bytes = litenpu_rt_workspace_get_onchip_fallback_bytes(&ws3);
    old_res_avail = litenpu_rt_workspace_get_onchip_remaining_bytes(&ws3);
    old_mask = litenpu_rt_workspace_get_onchip_fallback_mask(&ws3);
    bo_after_init = probe_active_bos(dev, -1);

    /* Grow rollback under memory shortage: state and accounting stay untouched. */
    CHECK(litenpu_get_device_info(dev, &dinfo) == LITENPU_OK, "reorder info before fill");
    for (attempt = 0u; attempt < 16u && dummy == NULL; ++attempt) {
        uint64_t cut = (uint64_t)attempt * 64ULL;
        if (dinfo.mem_free_bytes <= cut) {
            break;
        }
        if (litenpu_bo_alloc(dev, LITENPU_BO_ARENA,
                             dinfo.mem_free_bytes - cut, &dummy) != LITENPU_OK) {
            dummy = NULL;
        }
    }
    CHECK(dummy != NULL, "reorder fill memory dummy BO");
    CHECK(litenpu_get_device_info(dev, &dinfo) == LITENPU_OK, "reorder info after fill");
    CHECK(dinfo.mem_free_bytes < 1024ULL, "reorder memory filled below grow need");
    rc = litenpu_rt_workspace_grow_slices(&ws3, 2u);
    CHECK(rc == LITENPU_ERR_NO_MEM, "reorder grow admission rejects NO_MEM");
    CHECK(litenpu_rt_workspace_get_diag(&ws3)->code == LITENPU_ERR_NO_MEM, "reorder grow NO_MEM diagnostic");
    CHECK(fb_slot->bo == old_fb && sib_slot->bo == old_sib,
          "reorder rollback preserves BO pointers");
    CHECK(old_fb->size_bytes == old_fb_size && old_fb->alloc_bytes == old_fb_alloc &&
          fb_slot->bo_size_bytes == old_fb_bsize && fb_slot->alloc_bytes == old_fb_abytes &&
          old_sib->size_bytes == old_sib_size && old_sib->alloc_bytes == old_sib_alloc &&
          sib_slot->bo_size_bytes == old_sib_bsize && sib_slot->alloc_bytes == old_sib_abytes,
          "reorder rollback preserves BO sizes");
    CHECK(litenpu_rt_workspace_get_device_required_bytes(&ws3) == old_dev_req && litenpu_rt_workspace_required_bytes(&ws3) == old_req &&
          litenpu_rt_workspace_get_onchip_fallback_bytes(&ws3) == old_fb_bytes &&
          litenpu_rt_workspace_get_onchip_reserved_bytes(&ws3) == 0ULL &&
          litenpu_rt_workspace_get_onchip_remaining_bytes(&ws3) == old_res_avail &&
          litenpu_rt_workspace_get_onchip_fallback_mask(&ws3) == old_mask,
          "reorder rollback preserves accounting");
    CHECK(probe_active_bos(dev, -1) == bo_after_init + 1u,
          "reorder rollback leaks no BOs beyond dummy");
    CHECK(litenpu_bo_free(dev, dummy) == LITENPU_OK, "free reorder dummy BO");
    dummy = NULL;
    CHECK(probe_active_bos(dev, -1) == bo_after_init, "reorder rollback BO count restored");

    /* Successful mixed grow keeps one shared root plus fallback subview. */
    ms_s = litenpu_rt_model_get_slot(rt, 6u);
    CHECK(ms_s != NULL && ms_s->plan_size_bytes > 0ULL && ms_s->copies > 0u,
          "reorder sibling plan geometry");
    rc = litenpu_rt_workspace_grow_slices(&ws3, 2u);
    CHECK(rc == LITENPU_OK, "reorder grow slices 2");
    CHECK(litenpu_rt_workspace_get_diag(&ws3)->code == LITENPU_OK, "reorder grow clears diagnostic");
    base_s = ms_s->plan_size_bytes * (uint64_t)ms_s->copies;
    base_f = litenpu_rt_workspace_get_onchip_fallback_slot_bytes(&ws3);
    CHECK(base_f == req, "reorder grow fallback base bytes");
    pad_s = PROBE_PAD64(base_s);
    pad_f = PROBE_PAD64(base_f);
    stride = pad_s + pad_f;
    target = 2ULL * stride;
    CHECK(fb_slot->bo != NULL && sib_slot->bo != NULL, "reorder grow new BOs");
    CHECK(sib_slot->bo != old_sib && fb_slot->bo != old_fb, "reorder grow replaces BOs");
    CHECK(old_sib->in_use == 0u && old_fb->in_use == 0u, "reorder old BOs freed");
    CHECK(fb_slot->bo->is_subview != 0u && fb_slot->bo->parent == sib_slot->bo,
          "reorder grow subview parent");
    CHECK(sib_slot->bo->ref_count == 2u, "reorder grow root refcount 2");
    CHECK(sib_slot->bo->size_bytes >= target && sib_slot->bo->alloc_bytes == target,
          "reorder grow root size");
    CHECK(fb_slot->bo->size_bytes == base_f && fb_slot->bo->sub_offset == pad_s,
          "reorder grow subview size/offset");
    CHECK(fb_slot->bo->dev_addr == sib_slot->bo->dev_addr + pad_s &&
          fb_slot->bo->host_ptr ==
              (void *)((uint8_t *)sib_slot->bo->host_ptr + (size_t)pad_s),
          "reorder grow subview addresses");
    {
        uint64_t sum_roots = 0ULL;
        for (i = 0u; i < litenpu_rt_workspace_get_slot_count(&ws3); ++i) {
            const litenpu_rt_slot_t *sl = litenpu_rt_workspace_get_slot(&ws3, i);
            const litenpu_rt_slot_t *ms_i = litenpu_rt_model_get_slot(rt, i);
            CHECK(sl != NULL && ms_i != NULL, "reorder sum slot");
            if (litenpu_rt_owner_is_model_owned(ms_i->owner_class) ||
                sl->bo == NULL || sl->bo->is_subview != 0u ||
                sl->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
                continue;
            }
            CHECK(sum_roots <= UINT64_MAX - sl->bo->alloc_bytes, "reorder sum overflow");
            sum_roots += sl->bo->alloc_bytes;
        }
        CHECK(litenpu_rt_workspace_get_device_required_bytes(&ws3) == sum_roots,
              "reorder grow device accounting equals live root allocations");
    }
    CHECK(litenpu_rt_workspace_get_device_required_bytes(&ws3) >= old_dev_req + (target - old_sib_alloc),
          "reorder grow includes mixed root delta");
    CHECK(litenpu_rt_workspace_required_bytes(&ws3) == litenpu_rt_workspace_get_device_required_bytes(&ws3), "reorder grow required mirror");
    CHECK(litenpu_rt_workspace_get_onchip_fallback_bytes(&ws3) == old_fb_bytes &&
          litenpu_rt_workspace_get_onchip_reserved_bytes(&ws3) == 0ULL &&
          litenpu_rt_workspace_get_onchip_fallback_mask(&ws3) == old_mask,
          "reorder grow onchip accounting preserved");
    CHECK(probe_active_bos(dev, -1) == bo_after_init, "reorder grow BO count stable");

    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws3, &bt) == LITENPU_OK,
          "reorder grown binding table");
    CHECK((bt.valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_ARENA)) != 0u,
          "reorder grown arena binding");
    CHECK(litenpu_rt_workspace_get_slot_binding(rt, &ws3, 6u, &sb_s) == LITENPU_OK &&
          litenpu_rt_workspace_get_slot_binding(rt, &ws3, 4u, &sb_f) == LITENPU_OK,
          "reorder grown slot bindings");
    CHECK(sb_s.base_addr64 == sib_slot->bo->dev_addr && sb_s.window_offset == 0ULL &&
          sb_f.base_addr64 == sib_slot->bo->dev_addr && sb_f.window_offset == pad_s,
          "reorder grown shared arena windows");

    /* Synthetic per-item shared-space slice binding table (B-2 shape). */
    memset(&slice_s, 0, sizeof(slice_s));
    memset(&slice_f, 0, sizeof(slice_f));
    slice_s.dev_addr = sib_slot->bo->dev_addr + stride;
    slice_s.size_bytes = base_s;
    slice_s.alloc_bytes = base_s;
    slice_s.sub_offset = stride;
    slice_s.host_ptr = (void *)((uint8_t *)sib_slot->bo->host_ptr + (size_t)stride);
    slice_s.parent = sib_slot->bo;
    slice_s.ref_count = 1u;
    slice_s.owner_core = sib_slot->bo->owner_core;
    slice_s.generation = sib_slot->bo->generation;
    slice_s.slot_index = sib_slot->bo->slot_index;
    slice_s.partition = sib_slot->bo->partition;
    slice_s.space_id = sib_slot->bo->space_id;
    slice_s.is_subview = 1u;
    slice_s.in_use = 1u;
    slice_s.reserved = (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE;
    slice_s.owner_dev = dev;
    slice_f.dev_addr = sib_slot->bo->dev_addr + stride + pad_s;
    slice_f.size_bytes = base_f;
    slice_f.alloc_bytes = base_f;
    slice_f.sub_offset = stride + pad_s;
    slice_f.host_ptr = (void *)((uint8_t *)sib_slot->bo->host_ptr +
                                (size_t)(stride + pad_s));
    slice_f.parent = sib_slot->bo;
    slice_f.ref_count = 1u;
    slice_f.owner_core = sib_slot->bo->owner_core;
    slice_f.generation = sib_slot->bo->generation;
    slice_f.slot_index = sib_slot->bo->slot_index;
    slice_f.partition = sib_slot->bo->partition;
    slice_f.space_id = sib_slot->bo->space_id;
    slice_f.is_subview = 1u;
    slice_f.in_use = 1u;
    slice_f.reserved = (uint8_t)LITENPU_RUNNER_BO_TAG_SLICE;
    slice_f.owner_dev = dev;
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[6] = &slice_s;
    ov.slot_bos[4] = &slice_f;
    ov.no_pin_mask = (1u << 4) | (1u << 6);
    CHECK(litenpu_rt_workspace_build_binding_table_ex(rt, &ws3, &ov, &bt) == LITENPU_OK,
          "reorder shared slice binding table");
    CHECK(bt.base_addrs[LITENPU_SPACE_ARENA] == sib_slot->bo->dev_addr &&
          bt.bo_refs[LITENPU_SPACE_ARENA] == NULL,
          "reorder shared slice no_pin arena base");
    CHECK(litenpu_rt_workspace_get_slot_binding_ex(rt, &ws3, 6u, &ov, &sb_s) == LITENPU_OK &&
          litenpu_rt_workspace_get_slot_binding_ex(rt, &ws3, 4u, &ov, &sb_f) == LITENPU_OK,
          "reorder shared slice slot bindings");
    CHECK(sb_s.base_addr64 == sib_slot->bo->dev_addr && sb_s.window_offset == stride &&
          sb_f.base_addr64 == sib_slot->bo->dev_addr &&
          sb_f.window_offset == stride + pad_s,
          "reorder shared slice relocation windows");
    if (litenpu_rt_model_get_loaded(rt)->templates_bytes > 0u) {
        tbuf = (uint8_t *)malloc((size_t)litenpu_rt_model_get_loaded(rt)->templates_bytes);
        CHECK(tbuf != NULL, "reorder templates buffer");
        tlen = litenpu_rt_model_get_loaded(rt)->templates_bytes;
        CHECK(litenpu_rt_workspace_prepare_templates_ex(rt, &ws3, &ov, tbuf, &tlen) ==
              LITENPU_OK && tlen == litenpu_rt_model_get_loaded(rt)->templates_bytes,
              "reorder shared slice prepare templates");
        free(tbuf);
        tbuf = NULL;
    }

    /* Pinned shared root blocks teardown without dropping handles/metadata; retry succeeds. */
    CHECK(litenpu_bo_pin(dev, sib_slot->bo) == LITENPU_OK, "reorder pin shared root");
    litenpu_rt_workspace_fini(&ws3);
    CHECK(litenpu_rt_workspace_is_initialized(&ws3) != 0u && litenpu_rt_workspace_get_diag(&ws3)->code == LITENPU_ERR_BUSY,
          "reorder pinned fini reports BUSY and keeps workspace");
    CHECK(probe_active_bos(dev, -1) == bo_after_init,
          "reorder pinned fini leaks nothing");
    CHECK(litenpu_bo_unpin(dev, sib_slot->bo) == LITENPU_OK, "reorder unpin shared root");

    /* Teardown frees subview (slot4) before root (slot6) regardless of order. */
    litenpu_rt_workspace_fini(&ws3);
    CHECK(litenpu_rt_workspace_is_initialized(&ws3) == 0u, "reorder ws3 fini complete");
    CHECK(probe_active_bos(dev, -1) == bo_before_ws3, "reorder ws3 fini frees all BOs");
    litenpu_rt_workspace_fini(&ws1);
    litenpu_rt_workspace_fini(&ws0);
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == PROBE_ONCHIP_BYTES,
          "reorder fini restores onchip");
    CHECK(probe_active_bos(dev, -1) == bo_model, "reorder workspace BO cleanup");
    litenpu_model_destroy(model);
    CHECK(probe_active_bos(dev, -1) == 0u, "reorder model destroy cleanup");
    litenpu_close(dev);
    return PROBE_OK;
}

static int probe_runtime_reorder_reject(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    uint32_t bo_before;

    CHECK(probe_open_mock(&dev, 1u) == LITENPU_OK && dev != NULL,
          "open reorder reject mock");
    bo_before = probe_active_bos(dev, -1);
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_ERR_UNSUPPORTED_OP &&
          model == NULL, "reorder ONCHIP slot6 rejected deterministically");
    CHECK(probe_active_bos(dev, -1) == bo_before, "reorder reject no BO leak");
    litenpu_close(dev);
    return PROBE_OK;
}

static int probe_strict_explicit(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_context_t *ctx1 = NULL, *ctx2 = NULL, *ctx3 = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_load_diag_t diag;
    int rc;

    CHECK(probe_open_mock(&dev, 2u) == LITENPU_OK && dev != NULL, "open 2-core strict mock");
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_OK && model != NULL, "load strict model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_get_onchip_required_bytes(rt) == req, "strict req");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = 0u;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx1) == LITENPU_OK && ctx1 != NULL, "ctx1 core0");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx2) == LITENPU_OK && ctx2 != NULL, "ctx2 core0");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 0ULL, "core0 full");
    CHECK(litenpu_onchip_avail_bytes(dev, 1u) == PROBE_ONCHIP_BYTES, "core1 free");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = 0u;
    litenpu_load_diag_init(&diag);
    rc = litenpu_model_create_context_ex(model, &ccfg, &ctx3, &diag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && ctx3 == NULL, "explicit core affinity strict ARENA_TOO_SMALL");
    CHECK(diag.code == LITENPU_ERR_ARENA_TOO_SMALL &&
          diag.cause == LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM, "explicit strict ONCHIP_OOM diag");
    CHECK(diag.required_onchip_bytes == (uint32_t)req &&
          diag.available_onchip_bytes == 0u, "explicit strict onchip fields");
    litenpu_context_destroy(ctx1);
    litenpu_context_destroy(ctx2);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return PROBE_OK;
}

static int probe_pair_from_onchip(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_binding_table_t bt;
    const litenpu_rt_slot_t *ms4, *ms6, *s4, *s6;
    lp_slot_binding_t sb4, sb6;
    uint64_t base_s, base_f, pad_s, pad_f, stride, target, target_alloc;
    uint32_t bo_model;
    uint8_t *tbuf = NULL;
    uint32_t tlen = 0u;
    int rc;

    CHECK(probe_open_mock_kb(&dev, 1u, 1u) == LITENPU_OK && dev != NULL,
          "pair_from_onchip open mock");
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_OK && model != NULL,
          "pair_from_onchip load model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt) && litenpu_rt_model_get_onchip_required_bytes(rt) == req,
          "pair_from_onchip runtime req");
    bo_model = probe_active_bos(dev, -1);
    memset(&ws, 0, sizeof(ws));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.allow_onchip_ddr_fallback = true;
    wcfg.sync_state = &ws_sync;
    CHECK(litenpu_rt_workspace_init(&ws, dev, rt, &wcfg) == LITENPU_OK,
          "pair_from_onchip ws init");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws) == 0u && litenpu_rt_workspace_get_onchip_reserved_bytes(&ws) == req,
          "pair_from_onchip initial ONCHIP reservation");
    ms4 = litenpu_rt_model_get_slot(rt, 4u);
    ms6 = litenpu_rt_model_get_slot(rt, 6u);
    s4 = litenpu_rt_workspace_get_slot(&ws, 4u);
    s6 = litenpu_rt_workspace_get_slot(&ws, 6u);
    CHECK(ms4 != NULL && ms6 != NULL && s4 != NULL && s6 != NULL,
          "pair_from_onchip slot lookups");
    CHECK(s4->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
          s4->layout_onchip != 0u && s4->bo != NULL && s4->bo->in_use != 0u,
          "pair_from_onchip slot4 initially ONCHIP");
    CHECK(s6->space_id == (uint8_t)LITENPU_SPACE_ARENA &&
          s6->bo != NULL && s6->bo->in_use != 0u,
          "pair_from_onchip slot6 initially ARENA");
    CHECK(ms6->plan_size_bytes > 0ULL && ms6->copies > 0u &&
          ms6->plan_size_bytes <= (UINT64_MAX / (uint64_t)ms6->copies),
          "pair_from_onchip sibling geometry");
    base_s = ms6->plan_size_bytes * (uint64_t)ms6->copies;
    base_f = s4->bo_size_bytes;
    CHECK(base_s > 0ULL && base_f > 0ULL, "pair_from_onchip base sizes");
    pad_s = PROBE_PAD64(base_s);
    pad_f = PROBE_PAD64(base_f);
    stride = pad_s + pad_f;
    target = 2ULL * stride;
    target_alloc = PROBE_PAD64(target);
    rc = litenpu_rt_workspace_grow_slices(&ws, 2u);
    CHECK(rc == LITENPU_OK, "pair_from_onchip grow slices 2");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_OK, "pair_from_onchip grow clears diag");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws) == 1u, "pair_from_onchip sets fallback flag");
    CHECK(litenpu_rt_workspace_get_onchip_reserved_bytes(&ws) == 0ULL, "pair_from_onchip releases reservation");
    CHECK(litenpu_rt_workspace_get_onchip_fallback_bytes(&ws) == req, "pair_from_onchip fallback bytes");
    CHECK((litenpu_rt_workspace_get_onchip_fallback_mask(&ws) & (1u << 4)) != 0u,
          "pair_from_onchip fallback mask slot4");
    CHECK(s4->space_id == (uint8_t)LITENPU_SPACE_ARENA &&
          s4->layout_onchip == 0u && s4->reserved1 == 1u,
          "pair_from_onchip slot4 demoted");
    CHECK(s4->bo != NULL && s6->bo != NULL && s4->bo->in_use != 0u &&
          s6->bo->in_use != 0u, "pair_from_onchip live BOs");
    CHECK(s4->bo->is_subview != 0u && s4->bo->parent == s6->bo &&
          s6->bo->ref_count == 2u, "pair_from_onchip shared root subview");
    CHECK(s4->bo->size_bytes == base_f && s4->bo->sub_offset == pad_s,
          "pair_from_onchip subview size/offset");
    CHECK(s6->bo->size_bytes >= target && s6->bo->alloc_bytes == target_alloc,
          "pair_from_onchip root size");
    CHECK(s4->bo->dev_addr == s6->bo->dev_addr + pad_s &&
          s4->bo->host_ptr ==
              (void *)((uint8_t *)s6->bo->host_ptr + (size_t)pad_s),
          "pair_from_onchip subview address");
    CHECK(litenpu_rt_workspace_required_bytes(&ws) == litenpu_rt_workspace_get_device_required_bytes(&ws),
          "pair_from_onchip accounting mirror");
    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws, &bt) == LITENPU_OK,
          "pair_from_onchip binding table");
    CHECK((bt.valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_ARENA)) != 0u,
          "pair_from_onchip arena binding");
    CHECK(litenpu_rt_workspace_get_slot_binding(rt, &ws, 6u, &sb6) == LITENPU_OK &&
          litenpu_rt_workspace_get_slot_binding(rt, &ws, 4u, &sb4) == LITENPU_OK,
          "pair_from_onchip slot bindings");
    CHECK(sb6.base_addr64 == s6->bo->dev_addr && sb6.window_offset == 0ULL &&
          sb4.base_addr64 == s6->bo->dev_addr && sb4.window_offset == pad_s,
          "pair_from_onchip binding windows");
    if (litenpu_rt_model_get_loaded(rt)->templates_bytes > 0u) {
        tbuf = (uint8_t *)malloc((size_t)litenpu_rt_model_get_loaded(rt)->templates_bytes);
        CHECK(tbuf != NULL, "pair_from_onchip template buffer");
        tlen = litenpu_rt_model_get_loaded(rt)->templates_bytes;
        CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws, tbuf, &tlen) ==
              LITENPU_OK && tlen == litenpu_rt_model_get_loaded(rt)->templates_bytes,
              "pair_from_onchip prepare templates");
        free(tbuf);
        tbuf = NULL;
    }
    litenpu_rt_workspace_fini(&ws);
    CHECK(litenpu_rt_workspace_is_initialized(&ws) == 0u, "pair_from_onchip fini");
    CHECK(probe_active_bos(dev, -1) == bo_model,
          "pair_from_onchip fini restores BOs");
    litenpu_model_destroy(model);
    CHECK(probe_active_bos(dev, -1) == 0u, "pair_from_onchip model destroy");
    litenpu_close(dev);
    return PROBE_OK;
}

static int probe_grow_lifecycle(const char *pkg_path, const char *vec_path,
                                uint32_t onchip_kb, const char *tag,
                                int hold_onchip)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *hold_ctx = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t in_v[4], out_v[4];
    litenpu_batch_item_t items[4];
    litenpu_async_handle_t ah;
    litenpu_run_stats_t ast, bst, sst;
    uint8_t *vec = NULL;
    uint8_t *out_buf[4];
    size_t vec_len = 0u;
    size_t rec_len;
    uint32_t bo_model;
    uint32_t i;
    int rc;

    (void)tag;
    CHECK(probe_open_mock_kb(&dev, 1u, onchip_kb) == LITENPU_OK && dev != NULL,
          "open lifecycle mock");
    CHECK(probe_load(dev, pkg_path, &model) == LITENPU_OK && model != NULL,
          "load lifecycle model");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK &&
          litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK,
          "lifecycle IO info");
    CHECK(in_info.byte_size > 0u && out_info.byte_size > 0u, "lifecycle IO sizes");
    rec_len = (size_t)in_info.byte_size + (size_t)out_info.byte_size;
    vec = probe_read_file(vec_path, &vec_len);
    CHECK(vec != NULL && vec_len == 4u * rec_len, "lifecycle vectors");
    bo_model = probe_active_bos(dev, -1);
    for (i = 0u; i < 4u; ++i) {
        out_buf[i] = (uint8_t *)calloc(1u, (size_t)out_info.byte_size);
        CHECK(out_buf[i] != NULL, "alloc lifecycle out");
        probe_make_view(&in_v[i], &in_info,
                        vec + (size_t)i * rec_len);
        probe_make_view(&out_v[i], &out_info, out_buf[i]);
        memset(&items[i], 0, sizeof(items[i]));
        items[i].inputs = &in_v[i];
        items[i].num_in = 1u;
        items[i].outputs = &out_v[i];
        items[i].num_out = 1u;
    }
    if (hold_onchip) {
        litenpu_context_cfg_t ccfg;
        litenpu_context_cfg_init_default(&ccfg);
        CHECK(litenpu_model_create_context(model, &ccfg, &hold_ctx) == LITENPU_OK &&
              hold_ctx != NULL, "lifecycle hold ONCHIP context");
        CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 0ULL,
              "lifecycle ONCHIP consumed by holder");
    }
    litenpu_session_cfg_init_default(&scfg);
    CHECK(litenpu_session_create(model, &scfg, &sess) == LITENPU_OK && sess != NULL,
          "lifecycle session create");

    /* 1. Sync run bakes space-7 ONCHIP descriptors before any grow. */
    memset(out_buf[0], 0x5A, (size_t)out_info.byte_size);
    memset(&sst, 0, sizeof(sst));
    CHECK(litenpu_session_run(sess, &in_v[0], 1u, &out_v[0], 1u, &sst) == LITENPU_OK,
          "lifecycle pre-grow sync");
    CHECK(memcmp(out_buf[0], vec + (size_t)in_info.byte_size,
                 (size_t)out_info.byte_size) == 0,
          "lifecycle pre-grow sync 0-ULP");

    /* 2. Public session async lazily grows/demotes ONCHIP and rebakes. */
    memset(out_buf[1], 0x5A, (size_t)out_info.byte_size);
    memset(&ah, 0, sizeof(ah));
    rc = litenpu_session_run_async(sess, &in_v[1], 1u, &out_v[1], 1u, &ah);
    CHECK(rc == LITENPU_OK && ah.handle_id != 0ULL, "lifecycle post-grow async submit");
    memset(&ast, 0, sizeof(ast));
    CHECK(litenpu_session_wait(sess, ah, 5000u, &ast) == LITENPU_OK,
          "lifecycle post-grow async wait");
    CHECK(memcmp(out_buf[1], vec + rec_len + (size_t)in_info.byte_size,
                 (size_t)out_info.byte_size) == 0,
          "lifecycle post-grow async 0-ULP");

    /* 3. Four-item batch uses per-slot shared-root/fallback slice windows. */
    for (i = 0u; i < 4u; ++i) {
        memset(out_buf[i], 0x5A, (size_t)out_info.byte_size);
    }
    memset(&bst, 0, sizeof(bst));
    rc = litenpu_session_run_batch(sess, items, 4u, 0u, &bst);
    CHECK(rc == LITENPU_OK, "lifecycle post-grow batch4");
    for (i = 0u; i < 4u; ++i) {
        const uint8_t *exp = vec + (size_t)i * rec_len + (size_t)in_info.byte_size;
        CHECK(memcmp(out_buf[i], exp, (size_t)out_info.byte_size) == 0,
              "lifecycle post-grow batch item 0-ULP");
    }

    /* 4. Final sync after grow/batch uses rebaked ARENA descriptors. */
    memset(out_buf[2], 0x5A, (size_t)out_info.byte_size);
    memset(&sst, 0, sizeof(sst));
    CHECK(litenpu_session_run(sess, &in_v[2], 1u, &out_v[2], 1u, &sst) == LITENPU_OK,
          "lifecycle post-grow sync");
    CHECK(memcmp(out_buf[2], vec + 2u * rec_len + (size_t)in_info.byte_size,
                 (size_t)out_info.byte_size) == 0,
          "lifecycle post-grow sync 0-ULP");

    litenpu_session_destroy(sess);
    if (!hold_onchip) {
        CHECK(probe_active_bos(dev, -1) == bo_model, "lifecycle session BO cleanup");
    }
    if (hold_ctx != NULL) {
        litenpu_context_destroy(hold_ctx);
        hold_ctx = NULL;
        CHECK(probe_active_bos(dev, -1) == bo_model, "lifecycle holder BO cleanup");
    }
    litenpu_model_destroy(model);
    CHECK(probe_active_bos(dev, -1) == 0u, "lifecycle model cleanup");
    litenpu_close(dev);
    for (i = 0u; i < 4u; ++i) {
        free(out_buf[i]);
    }
    free(vec);
    return PROBE_OK;
}

int main(int argc, char **argv)
{
    uint64_t req;
    if (argc != 13) return 2;
    req = strtoull(argv[8], NULL, 0);
    if (strcmp(argv[1], "pure_public") == 0) {
        return probe_public_case(argv[2], argv[3], argv[4], req, 5);
    }
    if (strcmp(argv[1], "mixed_public") == 0) {
        return probe_public_case(argv[5], argv[6], argv[7], req, 3);
    }
    if (strcmp(argv[1], "pure_runtime") == 0) {
        return probe_runtime_fallback(argv[2], req, 0);
    }
    if (strcmp(argv[1], "mixed_runtime") == 0) {
        return probe_runtime_fallback(argv[5], req, 1);
    }
    if (strcmp(argv[1], "strict_explicit") == 0) {
        return probe_strict_explicit(argv[2], req);
    }
    if (strcmp(argv[1], "mixed_grow") == 0) {
        return probe_runtime_mixed_grow(argv[5], req);
    }
    if (strcmp(argv[1], "mixed_reorder_reject") == 0) {
        return probe_runtime_reorder_reject(argv[9]);
    }
    if (strcmp(argv[1], "pure_grow") == 0) {
        return probe_grow_lifecycle(argv[2], argv[10], PROBE_ONCHIP_KB, "pure", 0);
    }
    if (strcmp(argv[1], "mixed_vit_grow") == 0) {
        return probe_grow_lifecycle(argv[11], argv[12], 1u, "mixed_vit", 0);
    }
    if (strcmp(argv[1], "mixed_vit_fallback") == 0) {
        return probe_grow_lifecycle(argv[11], argv[12], 1u, "mixed_vit_fb", 1);
    }
    if (strcmp(argv[1], "mixed_vit_pair_from_onchip") == 0) {
        return probe_pair_from_onchip(argv[11], 1024ULL);
    }
    return 3;
}
"""


_ET_PROBE_CPP = r"""
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

#include "litenpu_et_backend.h"

using litenpu::executorch::BackendHandle;
using litenpu::executorch::CompileSpec;
using litenpu::executorch::EValueSpan;
using litenpu::executorch::LiteNPUBackend;
using litenpu::executorch::ProcessedBlob;
using litenpu::executorch::ScalarType;
using litenpu::executorch::TensorView;
using litenpu::executorch::kMaxRetainedContexts;

namespace {
bool read_file(const char *path, std::vector<uint8_t> *out)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto end = ifs.tellg();
    if (end < 0) return false;
    out->resize(static_cast<size_t>(end));
    ifs.seekg(0, std::ios::beg);
    if (!out->empty()) ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(out->size()));
    return static_cast<bool>(ifs) || ifs.eof();
}
void fill_view(TensorView *v, void *data, size_t len)
{
    *v = TensorView{};
    v->data = data;
    v->dtype = ScalarType::Char;
    v->layout = LITENPU_IO_LAYOUT_RAW;
    v->ndim = 2u;
    v->shape[0] = 1;
    v->shape[1] = static_cast<int64_t>(len);
    v->byte_strides[0] = static_cast<int64_t>(len);
    v->byte_strides[1] = 1;
}
bool outputs_match(const uint8_t *out, const std::vector<uint8_t> &exp)
{
    return std::memcmp(out, exp.data(), exp.size()) == 0;
}
struct ExecArgs {
    BackendHandle *handle;
    const std::vector<uint8_t> *in;
    const std::vector<uint8_t> *exp;
    int iters;
    bool ok;
};
void worker_exec(ExecArgs *a)
{
    std::vector<uint8_t> out(a->exp->size());
    TensorView tin, tout;
    fill_view(&tin, const_cast<uint8_t *>(a->in->data()), a->in->size());
    fill_view(&tout, out.data(), out.size());
    EValueSpan ins{&tin, 1u};
    EValueSpan outs{&tout, 1u};
    bool ok = true;
    for (int i = 0; i < a->iters; ++i) {
        std::memset(out.data(), 0x33, out.size());
        LiteNPUBackend backend;
        const int rc = backend.execute(a->handle, ins, outs);
        if (rc != LITENPU_OK || !outputs_match(out.data(), *a->exp)) {
            ok = false;
            break;
        }
    }
    a->ok = ok;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 5) return 2;
    std::vector<uint8_t> blob, input, expected;
    if (!read_file(argv[1], &blob) || !read_file(argv[2], &input) || !read_file(argv[3], &expected)) return 3;
    const int expected_ctx = std::atoi(argv[4]);
    (void)expected_ctx;
    LiteNPUBackend backend;
    const char *uri = "mock://?cores=1&features=0xf&onchip_kb=64";
    const char *pol = "disabled";

    auto init_handle = [&](BackendHandle **hout) -> bool {
        std::vector<CompileSpec> specs{{"device_uri", uri}, {"fallback_policy", pol}};
        ProcessedBlob pb{blob.data(), blob.size()};
        return backend.init(pb, specs, hout) == LITENPU_OK && *hout != nullptr;
    };

    BackendHandle *handle = nullptr;
    if (!init_handle(&handle)) return 4;
    if (handle->num_contexts != 1u) return 5;

    /* Concurrent 6 worker threads + main thread => 7 contexts (within bounded pool 8),
     * exercising ONCHIP capacity fallback on the shared handle. */
    {
        std::vector<std::thread> threads;
        ExecArgs args[6];
        for (int i = 0; i < 6; ++i) {
            args[i] = ExecArgs{handle, &input, &expected, 3, false};
            threads.emplace_back(worker_exec, &args[i]);
        }
        for (auto &t : threads) t.join();
        for (int i = 0; i < 6; ++i) if (!args[i].ok) return 6;
    }
    if (handle->num_contexts > kMaxRetainedContexts || handle->num_contexts < 2u) return 7;

    /* Sequential thread churn must stay bounded and not accumulate contexts. */
    for (int round = 0; round < 24; ++round) {
        ExecArgs a{handle, &input, &expected, 2, false};
        std::thread t(worker_exec, &a);
        t.join();
        if (!a.ok) return 8;
        if (handle->num_contexts > kMaxRetainedContexts) return 9;
    }
    if (handle->num_contexts > kMaxRetainedContexts) return 10;

    /* Async submit/wait keeps the leased context alive across poll/wait. */
    {
        std::vector<uint8_t> out(expected.size());
        TensorView tin, tout;
        fill_view(&tin, const_cast<uint8_t *>(input.data()), input.size());
        fill_view(&tout, out.data(), out.size());
        EValueSpan ins{&tin, 1u};
        EValueSpan outs{&tout, 1u};
        litenpu_async_handle_t ah{};
        std::memset(out.data(), 0, out.size());
        if (backend.execute_async(handle, ins, outs, &ah) != LITENPU_OK || ah.handle_id == 0u) return 11;
        if (backend.wait(handle, ah, 5000u, nullptr) != LITENPU_OK) return 12;
        if (!outputs_match(out.data(), expected)) return 13;
        if (handle->num_contexts > kMaxRetainedContexts) return 14;
    }

    /* >16 alternating handles on one thread: same-thread context reuse keeps each
     * handle at one retained context even after TLS cache slot eviction. */
    {
        const int num_handles = 18;
        std::vector<BackendHandle *> handles(num_handles, nullptr);
        for (int h = 0; h < num_handles; ++h) {
            if (!init_handle(&handles[h])) return 15;
        }
        std::vector<uint8_t> out(expected.size());
        TensorView tin, tout;
        fill_view(&tin, const_cast<uint8_t *>(input.data()), input.size());
        fill_view(&tout, out.data(), out.size());
        EValueSpan ins{&tin, 1u};
        EValueSpan outs{&tout, 1u};
        for (int round = 0; round < 4; ++round) {
            for (int h = 0; h < num_handles; ++h) {
                std::memset(out.data(), 0, out.size());
                if (backend.execute(handles[h], ins, outs) != LITENPU_OK) return 16;
                if (!outputs_match(out.data(), expected)) return 17;
            }
        }
        for (int h = 0; h < num_handles; ++h) {
            if (handles[h]->num_contexts != 1u) return 18;
            backend.destroy(handles[h]);
        }
    }

    /* Async protection: wrong/stale handle poll/wait/cancel must never clear the
     * in-flight protection, and an extra caller under pool pressure must reclaim
     * an idle record instead of the protected in-flight record. */
    {
        BackendHandle *ah_handle = nullptr;
        if (!init_handle(&ah_handle)) return 41;
        std::vector<uint8_t> out(expected.size(), 0u);
        TensorView tin, tout;
        fill_view(&tin, const_cast<uint8_t *>(input.data()), input.size());
        fill_view(&tout, out.data(), out.size());
        EValueSpan ins{&tin, 1u};
        EValueSpan outs{&tout, 1u};
        litenpu_async_handle_t ah{};
        if (backend.execute_async(ah_handle, ins, outs, &ah) != LITENPU_OK ||
            ah.handle_id == 0u) return 42;
        litenpu::executorch::ContextRecord *main_rec = nullptr;
        for (uint32_t i = 0u; i < ah_handle->num_contexts; ++i) {
            auto *r = ah_handle->contexts[i];
            if (r != nullptr && r->active_async_handle_id == ah.handle_id &&
                (r->state & 1u) != 0u) {
                main_rec = r;
                break;
            }
        }
        if (main_rec == nullptr) return 43;
        const uintptr_t main_owner = main_rec->owner_thread_tag;
        litenpu_async_handle_t wrong = ah;
        wrong.handle_id = ah.handle_id + 0x1000ULL;
        if (backend.poll(ah_handle, wrong) != LITENPU_ERR_JOB_NOT_FOUND) return 44;
        if ((main_rec->state & 1u) == 0u ||
            main_rec->active_async_handle_id != ah.handle_id) return 45;
        if (backend.wait(ah_handle, wrong, 10u, nullptr) != LITENPU_ERR_JOB_NOT_FOUND) return 46;
        if ((main_rec->state & 1u) == 0u) return 47;
        if (backend.cancel(ah_handle, wrong) != LITENPU_ERR_JOB_NOT_FOUND) return 48;
        if ((main_rec->state & 1u) == 0u) return 49;

        std::atomic<int> wt_ok{0};
        std::atomic<int> wt_done{0};
        std::atomic<int> wt_release{0};
        std::thread wt([&]() {
            const int r1 = backend.poll(ah_handle, ah);
            const int r2 = backend.wait(ah_handle, ah, 10u, nullptr);
            const int r3 = backend.cancel(ah_handle, ah);
            if (r1 == LITENPU_ERR_JOB_NOT_FOUND &&
                r2 == LITENPU_ERR_JOB_NOT_FOUND &&
                r3 == LITENPU_ERR_JOB_NOT_FOUND) {
                wt_ok.store(1);
            }
            wt_done.store(1);
            while (wt_release.load() == 0) std::this_thread::yield();
        });
        while (wt_done.load() == 0) std::this_thread::yield();
        if (wt_ok.load() != 1) {
            wt_release.store(1);
            wt.join();
            return 50;
        }
        if ((main_rec->state & 1u) == 0u ||
            main_rec->active_async_handle_id != ah.handle_id) return 51;

        const int kHoldWorkers = 6;
        struct HoldState {
            std::atomic<int> submitted{0};
            std::atomic<int> release{0};
            std::atomic<int> ok{0};
        };
        std::vector<HoldState> hs(kHoldWorkers);
        std::vector<std::thread> wths;
        for (int i = 0; i < kHoldWorkers; ++i) {
            wths.emplace_back([&, i]() {
                std::vector<uint8_t> wout(expected.size(), 0u);
                TensorView wi, wo;
                fill_view(&wi, const_cast<uint8_t *>(input.data()), input.size());
                fill_view(&wo, wout.data(), wout.size());
                EValueSpan win{&wi, 1u};
                EValueSpan wout_sp{&wo, 1u};
                litenpu_async_handle_t wh{};
                const int rc = backend.execute_async(ah_handle, win, wout_sp, &wh);
                if (rc != LITENPU_OK || wh.handle_id == 0u) {
                    hs[i].submitted.store(-1);
                    return;
                }
                hs[i].submitted.store(1);
                while (hs[i].release.load() == 0) std::this_thread::yield();
                const int wrc = backend.wait(ah_handle, wh, 5000u, nullptr);
                hs[i].ok.store((wrc == LITENPU_OK &&
                                outputs_match(wout.data(), expected)) ? 1 : 0);
            });
            while (hs[i].submitted.load() == 0) std::this_thread::yield();
            if (hs[i].submitted.load() != 1) return 52;
        }
        if (ah_handle->num_contexts != kMaxRetainedContexts) return 53;
        std::atomic<int> extra_ok{0};
        std::thread extra([&]() {
            std::vector<uint8_t> eout(expected.size(), 0u);
            TensorView ei, eo;
            fill_view(&ei, const_cast<uint8_t *>(input.data()), input.size());
            fill_view(&eo, eout.data(), eout.size());
            EValueSpan ein{&ei, 1u};
            EValueSpan eout_sp{&eo, 1u};
            const int rc = backend.execute(ah_handle, ein, eout_sp);
            extra_ok.store((rc == LITENPU_OK &&
                            outputs_match(eout.data(), expected)) ? 1 : 0);
        });
        extra.join();
        wt_release.store(1);
        wt.join();
        if (extra_ok.load() != 1) return 54;
        if ((main_rec->state & 1u) == 0u ||
            main_rec->active_async_handle_id != ah.handle_id ||
            main_rec->owner_thread_tag != main_owner) return 55;
        for (int i = 0; i < kHoldWorkers; ++i) hs[i].release.store(1);
        for (auto &t : wths) t.join();
        for (int i = 0; i < kHoldWorkers; ++i) {
            if (hs[i].ok.load() != 1) return 56;
        }
        if (ah_handle->num_contexts > kMaxRetainedContexts) return 57;
        std::memset(out.data(), 0, out.size());
        if (backend.wait(ah_handle, ah, 5000u, nullptr) != LITENPU_OK) return 58;
        if (!outputs_match(out.data(), expected)) return 59;
        if ((main_rec->state & 1u) != 0u ||
            main_rec->active_async_handle_id != 0u) return 60;
        if (LiteNPUBackend::last_error(ah_handle)[0] != '\0') return 61;

        /* Stale completed handle against a new in-flight async request. */
        std::memset(out.data(), 0, out.size());
        litenpu_async_handle_t ah2{};
        if (backend.execute_async(ah_handle, ins, outs, &ah2) != LITENPU_OK ||
            ah2.handle_id == 0u) return 62;
        if (backend.poll(ah_handle, ah) != LITENPU_ERR_JOB_NOT_FOUND) return 63;
        if (backend.wait(ah_handle, ah, 10u, nullptr) != LITENPU_ERR_JOB_NOT_FOUND) return 64;
        if ((main_rec->state & 1u) == 0u ||
            main_rec->active_async_handle_id != ah2.handle_id) return 65;
        if (backend.wait(ah_handle, ah2, 5000u, nullptr) != LITENPU_OK) return 66;
        if (!outputs_match(out.data(), expected)) return 67;
        if ((main_rec->state & 1u) != 0u ||
            main_rec->active_async_handle_id != 0u) return 68;
        backend.destroy(ah_handle);
    }

    /* Deterministic saturation: 8 async-protected contexts block a 9th active
     * caller with POOL_EXHAUSTED, then release/reclaim keeps the pool bounded. */
    {
        BackendHandle *sat = nullptr;
        if (!init_handle(&sat)) return 70;
        std::vector<uint8_t> out(expected.size(), 0u);
        TensorView tin, tout;
        fill_view(&tin, const_cast<uint8_t *>(input.data()), input.size());
        fill_view(&tout, out.data(), out.size());
        EValueSpan ins{&tin, 1u};
        EValueSpan outs{&tout, 1u};
        litenpu_async_handle_t mah{};
        if (backend.execute_async(sat, ins, outs, &mah) != LITENPU_OK ||
            mah.handle_id == 0u) return 71;
        const int kSatWorkers = static_cast<int>(kMaxRetainedContexts) - 1;
        struct SatState {
            std::atomic<int> submitted{0};
            std::atomic<int> release{0};
            std::atomic<int> ok{0};
        };
        std::vector<SatState> ss(kSatWorkers);
        std::vector<std::thread> swths;
        for (int i = 0; i < kSatWorkers; ++i) {
            swths.emplace_back([&, i]() {
                std::vector<uint8_t> wout(expected.size(), 0u);
                TensorView wi, wo;
                fill_view(&wi, const_cast<uint8_t *>(input.data()), input.size());
                fill_view(&wo, wout.data(), wout.size());
                EValueSpan win{&wi, 1u};
                EValueSpan wout_sp{&wo, 1u};
                litenpu_async_handle_t wh{};
                const int rc = backend.execute_async(sat, win, wout_sp, &wh);
                if (rc != LITENPU_OK || wh.handle_id == 0u) {
                    ss[i].submitted.store(-1);
                    return;
                }
                ss[i].submitted.store(1);
                while (ss[i].release.load() == 0) std::this_thread::yield();
                const int wrc = backend.wait(sat, wh, 5000u, nullptr);
                ss[i].ok.store((wrc == LITENPU_OK &&
                                outputs_match(wout.data(), expected)) ? 1 : 0);
            });
            while (ss[i].submitted.load() == 0) std::this_thread::yield();
            if (ss[i].submitted.load() != 1) return 72;
        }
        if (sat->num_contexts != kMaxRetainedContexts) return 73;
        std::atomic<int> sat_rc{LITENPU_OK};
        std::thread sat_extra([&]() {
            std::vector<uint8_t> sout(expected.size(), 0u);
            TensorView si, so;
            fill_view(&si, const_cast<uint8_t *>(input.data()), input.size());
            fill_view(&so, sout.data(), sout.size());
            EValueSpan sin{&si, 1u};
            EValueSpan sout_sp{&so, 1u};
            sat_rc.store(backend.execute(sat, sin, sout_sp));
        });
        sat_extra.join();
        if (sat_rc.load() != LITENPU_ERR_POOL_EXHAUSTED) return 74;
        if (sat->num_contexts > kMaxRetainedContexts) return 75;
        for (int i = 0; i < kSatWorkers; ++i) ss[i].release.store(1);
        for (auto &t : swths) t.join();
        for (int i = 0; i < kSatWorkers; ++i) {
            if (ss[i].ok.load() != 1) return 76;
        }
        std::memset(out.data(), 0, out.size());
        if (backend.wait(sat, mah, 5000u, nullptr) != LITENPU_OK) return 77;
        if (!outputs_match(out.data(), expected)) return 78;
        std::atomic<int> retry_ok{0};
        std::thread retry([&]() {
            std::vector<uint8_t> rout(expected.size(), 0u);
            TensorView ri, ro;
            fill_view(&ri, const_cast<uint8_t *>(input.data()), input.size());
            fill_view(&ro, rout.data(), rout.size());
            EValueSpan rin{&ri, 1u};
            EValueSpan rout_sp{&ro, 1u};
            const int rc = backend.execute(sat, rin, rout_sp);
            retry_ok.store((rc == LITENPU_OK &&
                            outputs_match(rout.data(), expected)) ? 1 : 0);
        });
        retry.join();
        if (retry_ok.load() != 1) return 79;
        if (sat->num_contexts > kMaxRetainedContexts) return 80;
        backend.destroy(sat);
    }

    backend.destroy(handle);
    std::printf("PASS P10_ET_CONTEXT_RECLAIM\n");
    return 0;
}
"""


_ORT_PROBE_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_ort_custom_op.h"

#define ORT_PROBE_IO 1u

extern int __real_litenpu_context_run(
    litenpu_context_t *, const litenpu_tensor_view_t *, uint32_t,
    litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *);
extern void __real_litenpu_context_destroy(litenpu_context_t *ctx);

static pthread_mutex_t g_gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_gate_cv = PTHREAD_COND_INITIALIZER;
static int g_gate_enabled = 0;
static int g_gate_active = 0;
static int g_gate_release = 0;

int __wrap_litenpu_context_run(
    litenpu_context_t *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    litenpu_run_stats_t *stats)
{
    pthread_mutex_lock(&g_gate_mu);
    if (g_gate_enabled) {
        g_gate_active += 1;
        pthread_cond_broadcast(&g_gate_cv);
        while (!g_gate_release) {
            pthread_cond_wait(&g_gate_cv, &g_gate_mu);
        }
    }
    pthread_mutex_unlock(&g_gate_mu);
    return __real_litenpu_context_run(ctx, inputs, num_in, outputs, num_out, stats);
}

static pthread_mutex_t g_slow_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_slow_destroy_once = 0;

void __wrap_litenpu_context_destroy(litenpu_context_t *ctx)
{
    int slow = 0;
    pthread_mutex_lock(&g_slow_mu);
    if (g_slow_destroy_once) {
        g_slow_destroy_once = 0;
        slow = 1;
    }
    pthread_mutex_unlock(&g_slow_mu);
    if (slow) {
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 150000000L;
        (void)nanosleep(&ts, NULL);
    }
    __real_litenpu_context_destroy(ctx);
}

static int g_destroy_done = 0;

typedef struct {
    litenpu_ort_kernel_t *kern;
} destroy_arg_t;

static void *destroy_worker(void *p)
{
    destroy_arg_t *a = (destroy_arg_t *)p;
    litenpu_ort_custom_op_destroy(a->kern);
    __atomic_store_n(&g_destroy_done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static size_t bounded_strlen(const char *s, size_t cap)
{
    size_t i;
    for (i = 0u; i < cap; ++i) {
        if (s[i] == '\0') return i;
    }
    return cap;
}

typedef struct {
    const litenpu_ort_kernel_t *kern;
    int ok;
} reader_arg_t;

static void *last_error_reader(void *p)
{
    reader_arg_t *a = (reader_arg_t *)p;
    int i;
    a->ok = 1;
    for (i = 0; i < 20000; ++i) {
        const char *s = litenpu_ort_custom_op_last_error(a->kern);
        if (s == NULL || bounded_strlen(s, 256u) >= 256u) {
            a->ok = 0;
            return NULL;
        }
    }
    return NULL;
}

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
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void fill_view(litenpu_tensor_view_t *v, void *data, size_t len)
{
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = LITENPU_DTYPE_INT8;
    v->layout = LITENPU_IO_LAYOUT_RAW;
    v->ndim = 2u;
    v->shape[0] = 1;
    v->shape[1] = (int64_t)len;
    v->byte_strides[0] = (int64_t)len;
    v->byte_strides[1] = 1;
}

typedef struct {
    litenpu_ort_kernel_t *kern;
    const uint8_t *in;
    size_t in_len;
    const uint8_t *exp;
    size_t exp_len;
    int ok;
} ort_arg_t;

static void *ort_worker(void *p)
{
    ort_arg_t *a = (ort_arg_t *)p;
    uint8_t *out = (uint8_t *)malloc(a->exp_len);
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t st;
    if (out == NULL) { a->ok = 0; return NULL; }
    fill_view(&inv, (void *)a->in, a->in_len);
    fill_view(&outv, out, a->exp_len);
    memset(&st, 0, sizeof(st));
    a->ok = (out != NULL);
    if (a->ok) {
        memset(out, 0, a->exp_len);
        if (litenpu_ort_custom_op_compute(a->kern, &inv, 1u, &outv, 1u, &st) != LITENPU_OK) a->ok = 0;
        else if (memcmp(out, a->exp, a->exp_len) != 0) a->ok = 0;
    }
    free(out);
    return NULL;
}

int main(int argc, char **argv)
{
    uint8_t *pkg = NULL, *inb = NULL, *expb = NULL;
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    litenpu_ort_kernel_t *kern = NULL;
    litenpu_tensor_view_t inv, outv;
    uint8_t *out;
    litenpu_run_stats_t st;
    int rc, i;
    if (argc != 4) return 2;
    pkg = read_file(argv[1], &pkg_len);
    inb = read_file(argv[2], &in_len);
    expb = read_file(argv[3], &exp_len);
    if (pkg == NULL || inb == NULL || expb == NULL || pkg_len == 0u || in_len == 0u || exp_len == 0u) return 3;
    rc = litenpu_ort_custom_op_create(
        "mock://?cores=1&features=0xf&onchip_kb=64", pkg, pkg_len,
        LITENPU_FALLBACK_DISABLED, &kern);
    if (rc != LITENPU_OK || kern == NULL) return 4;
    if (litenpu_ort_custom_op_idle_slots(kern) != 1u) return 20;
    out = (uint8_t *)malloc(exp_len);
    if (out == NULL) return 5;
    fill_view(&inv, inb, in_len);
    fill_view(&outv, out, exp_len);
    memset(&st, 0, sizeof(st));

    /* Burst of 8 concurrent computes -> ONCHIP fallback for contexts beyond 2;
     * returns trim idle slot pool back to the retained bound (<= 4). */
    {
        pthread_t th[8];
        ort_arg_t args[8];
        for (i = 0; i < 8; ++i) {
            args[i].kern = kern;
            args[i].in = inb;
            args[i].in_len = in_len;
            args[i].exp = expb;
            args[i].exp_len = exp_len;
            args[i].ok = 0;
            if (pthread_create(&th[i], NULL, ort_worker, &args[i]) != 0) return 6;
        }
        for (i = 0; i < 8; ++i) {
            pthread_join(th[i], NULL);
            if (!args[i].ok) return 7;
        }
    }
    if (litenpu_ort_custom_op_idle_slots(kern) > LITENPU_ORT_MAX_IDLE_SLOTS ||
        litenpu_ort_custom_op_idle_slots(kern) == 0u) return 20;
    /* Sequential thread churn mixed with direct API calls. */
    for (i = 0; i < 12; ++i) {
        pthread_t th;
        ort_arg_t a = {kern, inb, in_len, expb, exp_len, 0};
        if (pthread_create(&th, NULL, ort_worker, &a) != 0) return 8;
        pthread_join(th, NULL);
        if (!a.ok) return 9;
        memset(out, 0, exp_len);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &st) != LITENPU_OK) return 10;
        if (memcmp(out, expb, exp_len) != 0) return 11;
    }
    if (litenpu_ort_custom_op_idle_slots(kern) > LITENPU_ORT_MAX_IDLE_SLOTS ||
        litenpu_ort_custom_op_idle_slots(kern) == 0u) return 20;

    /* Error preservation + concurrent last_error snapshot reads under lock. */
    {
        litenpu_tensor_view_t bad_out = outv;
        pthread_t readers[2];
        reader_arg_t ra[2];
        int it;
        bad_out.data = NULL;
        rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &bad_out, 1u, &st);
        if (rc == LITENPU_OK) return 21;
        if (litenpu_ort_custom_op_last_error(kern)[0] == '\0') return 21;
        memset(out, 0, exp_len);
        rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &st);
        if (rc != LITENPU_OK || memcmp(out, expb, exp_len) != 0 ||
            litenpu_ort_custom_op_last_error(kern)[0] != '\0') return 21;
        for (i = 0; i < 2; ++i) {
            ra[i].kern = kern;
            ra[i].ok = 0;
            if (pthread_create(&readers[i], NULL, last_error_reader, &ra[i]) != 0) return 22;
        }
        for (it = 0; it < 200; ++it) {
            memset(out, 0, exp_len);
            rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &st);
            if (rc != LITENPU_OK || memcmp(out, expb, exp_len) != 0) return 22;
            bad_out.data = NULL;
            rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &bad_out, 1u, &st);
            if (rc == LITENPU_OK) return 22;
        }
        memset(out, 0, exp_len);
        rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &st);
        if (rc != LITENPU_OK || memcmp(out, expb, exp_len) != 0 ||
            litenpu_ort_custom_op_last_error(kern)[0] != '\0') return 22;
        for (i = 0; i < 2; ++i) {
            if (pthread_join(readers[i], NULL) != 0 || !ra[i].ok) return 22;
        }
    }

    /* Destroy while 6 computes are active and 2 idle trims are pending: exercises
     * waiter cond broadcast for active_computes and pending_cleanups drains. */
    {
        pthread_t hth[6];
        pthread_t dth;
        ort_arg_t hargs[6];
        destroy_arg_t darg;
        for (i = 0; i < 6; ++i) {
            hargs[i].kern = kern;
            hargs[i].in = inb;
            hargs[i].in_len = in_len;
            hargs[i].exp = expb;
            hargs[i].exp_len = exp_len;
            hargs[i].ok = 0;
        }
        pthread_mutex_lock(&g_gate_mu);
        g_gate_enabled = 1;
        g_gate_release = 0;
        g_gate_active = 0;
        pthread_mutex_unlock(&g_gate_mu);
        for (i = 0; i < 6; ++i) {
            if (pthread_create(&hth[i], NULL, ort_worker, &hargs[i]) != 0) return 23;
        }
        pthread_mutex_lock(&g_gate_mu);
        while (g_gate_active < 6) {
            pthread_cond_wait(&g_gate_cv, &g_gate_mu);
        }
        pthread_mutex_unlock(&g_gate_mu);
        pthread_mutex_lock(&g_slow_mu);
        g_slow_destroy_once = 1;
        pthread_mutex_unlock(&g_slow_mu);
        __atomic_store_n(&g_destroy_done, 0, __ATOMIC_RELEASE);
        darg.kern = kern;
        if (pthread_create(&dth, NULL, destroy_worker, &darg) != 0) return 23;
        {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 50000000L;
            (void)nanosleep(&ts, NULL);
        }
        if (__atomic_load_n(&g_destroy_done, __ATOMIC_ACQUIRE) != 0) return 23;
        pthread_mutex_lock(&g_gate_mu);
        g_gate_enabled = 0;
        g_gate_release = 1;
        pthread_cond_broadcast(&g_gate_cv);
        pthread_mutex_unlock(&g_gate_mu);
        for (i = 0; i < 6; ++i) {
            if (pthread_join(hth[i], NULL) != 0 || !hargs[i].ok) return 24;
        }
        if (pthread_join(dth, NULL) != 0 ||
            __atomic_load_n(&g_destroy_done, __ATOMIC_ACQUIRE) != 1) return 25;
        kern = NULL;
    }
    free(out);
    free(pkg);
    free(inb);
    free(expb);
    printf("PASS P10_ORT_SLOT_RECLAIM\n");
    return 0;
}
"""


class TestP10ContextResidency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK.mkdir(parents=True, exist_ok=True)
        cls.fx = _write_fixtures()
        cls.cc = shutil.which(os.environ.get("CC", "gcc") or "gcc")
        cls.cxx = shutil.which(os.environ.get("CXX", "g++") or "g++")
        assert cls.cc is not None and cls.cxx is not None, "host C/C++ compiler required"
        cls.inc_dir = str(get_driver_include_dir())
        drv_dir = _WORK / "driver_mock"
        mk = _run(
            ["make", "-C", "driver", "all",
             f"OUT_DIR={drv_dir}", "LITENPU_ENABLE_MOCK_BACKEND=1", f"-j{os.cpu_count() or 4}"],
            timeout=240,
        )
        assert mk.returncode == 0, f"mock driver build failed:\n{mk.stdout}\n{mk.stderr}"
        cls.lib = drv_dir / "liblitenpu.a"
        assert cls.lib.is_file()

    def _compile_runtime_probe(self) -> Path:
        src = _WORK / "runtime_probe.c"
        exe = _WORK / "runtime_probe"
        src.write_text(_RUNTIME_PROBE_C, encoding="utf-8")
        cmd = [
            self.cc, "-std=gnu99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-DLITENPU_ENABLE_MOCK_BACKEND=1",
            f"-I{self.inc_dir}",
            f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
            f"-I{_REPO_ROOT / 'driver' / 'common'}",
            f"-I{_REPO_ROOT / 'driver' / 'backends'}",
            str(src), str(self.lib), "-pthread", "-lm", "-o", str(exe),
        ]
        comp = _run(cmd)
        self.assertEqual(comp.returncode, 0, f"runtime probe compile failed:\n{comp.stderr}")
        return exe

    def _run_runtime_case(self, exe: Path, case: str) -> None:
        cmd = [
            str(exe), case,
            str(self.fx["pure_pkg"]), str(self.fx["pure_in"]), str(self.fx["pure_exp"]),
            str(self.fx["mixed_pkg"]), str(self.fx["mixed_in"]), str(self.fx["mixed_exp"]),
            str(self.fx["req"]), str(self.fx["mixed_reorder_pkg"]),
            str(self.fx["pure_vectors"]), str(self.fx["mixed_vit_pkg"]),
            str(self.fx["mixed_vit_vectors"]),
        ]
        run = _run(cmd, env={**get_tool_env(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"}, timeout=120)
        self.assertEqual(run.returncode, 0, f"runtime case {case} failed:\n{run.stdout}\n{run.stderr}")

    def test_01_public_multi_context_onchip_fallback_0ulp(self) -> None:
        exe = self._compile_runtime_probe()
        self._run_runtime_case(exe, "pure_public")
        self._run_runtime_case(exe, "mixed_public")
        self._run_runtime_case(exe, "strict_explicit")

    def test_02_runtime_workspace_fallback_fields_and_bindings(self) -> None:
        exe = self._compile_runtime_probe()
        self._run_runtime_case(exe, "pure_runtime")
        self._run_runtime_case(exe, "mixed_runtime")
        self._run_runtime_case(exe, "mixed_reorder_reject")
        self._run_runtime_case(exe, "mixed_grow")

    def test_02b_sync_bake_grow_demotion_async_batch_sync_0ulp(self) -> None:
        exe = self._compile_runtime_probe()
        self._run_runtime_case(exe, "pure_grow")
        self._run_runtime_case(exe, "mixed_vit_grow")
        self._run_runtime_case(exe, "mixed_vit_fallback")
        self._run_runtime_case(exe, "mixed_vit_pair_from_onchip")

    def test_03_et_context_pool_bound_and_churn_0ulp(self) -> None:
        work = _WORK / "et_probe"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "probe_et_context.cpp"
        src.write_text(_ET_PROBE_CPP, encoding="utf-8")
        exe = work / "probe_et_context"
        adapter_obj = work / "litenpu_et_backend.o"
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        comp_a = _run([
            self.cxx, "-std=c++17", "-O1", "-g",
            "-fsanitize=address,undefined", "-fno-exceptions", "-fno-rtti",
            "-Wall", "-Wextra", "-Werror",
            f"-I{self.inc_dir}", f"-I{et_dir}",
            "-c", str(et_dir / "litenpu_et_backend.cpp"), "-o", str(adapter_obj),
        ])
        self.assertEqual(comp_a.returncode, 0, f"ET adapter compile failed:\n{comp_a.stderr}")
        comp = _run([
            self.cxx, "-std=c++17", "-O1", "-g",
            "-fsanitize=address,undefined",
            "-Wall", "-Wextra", "-Werror",
            f"-I{self.inc_dir}", f"-I{et_dir}",
            str(src), str(adapter_obj),
            "-Wl,--whole-archive", str(self.lib), "-Wl,--no-whole-archive",
            "-pthread", "-lm", "-o", str(exe),
        ])
        self.assertEqual(comp.returncode, 0, f"ET probe compile failed:\n{comp.stderr}")
        run = _run(
            [str(exe), str(self.fx["pure_pkg"]), str(self.fx["pure_in"]), str(self.fx["pure_exp"]), "7"],
            env={**get_tool_env(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"},
            timeout=180,
        )
        self.assertEqual(run.returncode, 0, f"ET probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS P10_ET_CONTEXT_RECLAIM", run.stdout)

    def test_04_ort_slot_pool_burst_churn_trim_0ulp(self) -> None:
        work = _WORK / "ort_probe"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "probe_ort_slot.c"
        src.write_text(_ORT_PROBE_C, encoding="utf-8")
        exe = work / "probe_ort_slot"
        adapter = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"
        comp = _run([
            self.cc, "-std=gnu99", "-O1", "-g",
            "-fsanitize=address,undefined",
            "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-Wall", "-Wextra", "-Werror",
            f"-I{self.inc_dir}", f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
            str(src), str(adapter), str(self.lib),
            "-Wl,--wrap=litenpu_context_run",
            "-Wl,--wrap=litenpu_context_destroy",
            "-pthread", "-lm", "-o", str(exe),
        ])
        self.assertEqual(comp.returncode, 0, f"ORT probe compile failed:\n{comp.stderr}")
        run = _run(
            [str(exe), str(self.fx["pure_pkg"]), str(self.fx["pure_in"]), str(self.fx["pure_exp"])],
            env={**get_tool_env(), "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1"},
            timeout=180,
        )
        self.assertEqual(run.returncode, 0, f"ORT probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS P10_ORT_SLOT_RECLAIM", run.stdout)


if __name__ == "__main__":
    unittest.main()
