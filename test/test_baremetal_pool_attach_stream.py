#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Static-pool shared-template attach and lazy stream-claim hardening probes.

Covers two previously untested success/error paths of the static bare-metal
pool integration on the opt-in `mock://` backend (host-mocked device, custom
caller pool, no host allocator hooks):

* shared-template attach `RELOC_FAILED`: an eligible width-32 model whose
  template-pool claim succeeds but relocation apply fails releases the claimed
  pool slot, records `LITENPU_RT_SHARED_TEMPLATES_RELOC_FAILED`, returns the
  relocation error, and can recover on a later attach once the relocations are
  valid again;
* lazy per-runner stream descriptor slot claim: a baking-enabled static runner
  claims its baked descriptor slot at create with `RUNNER_STREAM_DESCS` used=0;
  a direct caller-BO override on a width-64 (`OP_SET_BASE`) plan with a
  non-zero output arena offset forces the stream-relocation fallback, claiming
  the runner stream slot exactly once (0 -> 1) while producing 0-ULP output vs
  the baked path (regression for double-applied direct-override relocation
  bias across width-64 OP_SET_BASE + width-32 TILE relocations), and destroy
  releases the slot back to 0.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = Path(get_build_dir("test_baremetal_pool_attach_stream"))


def _find_cc() -> str:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise AssertionError("host C compiler unavailable (no silent skip)")
        return cc
    if shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv[0]


def _build_minimal_package(binding_mode: str) -> bytes:
    """Compile the deterministic tiny INT8 QDQ GEMM used by the static probes."""
    rng = np.random.default_rng(303)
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

    x = qdq("X", "in", 0.03, -6)
    w_fp = (rng.standard_normal((16, 8)) * 0.16).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
    w_zp = np.zeros((8,), dtype=np.int8)
    w_q = np.clip(np.rint(w_fp / w_sc[None, :]) + w_zp[None, :], -127, 127).astype(np.int8)
    wqn = const("Wq", np.ascontiguousarray(w_q.T))
    wsn = const("Ws", w_sc)
    wzn = const("Wz", w_zp)
    b_i32 = rng.integers(-60, 61, size=(8,), dtype=np.int32)
    bsn = (np.float64(0.035) * np.asarray(w_sc, dtype=np.float64)).astype(np.float32)
    bq = const("Bq", b_i32)
    bs = const("Bs", bsn)
    bz = const("Bz", np.zeros((8,), dtype=np.int32))
    nodes.append(
        helper.make_node("DequantizeLinear", [wqn, wsn, wzn], ["W_dq"], axis=0, name="W_dql")
    )
    nodes.append(
        helper.make_node("DequantizeLinear", [bq, bs, bz], ["B_dq"], axis=0, name="B_dql")
    )
    nodes.append(helper.make_node("Gemm", [x, "W_dq", "B_dq"], ["Y_raw"], transB=1, name="fc"))
    nodes.append(helper.make_node("Relu", ["Y_raw"], ["Y_relu"], name="relu"))
    y = qdq("Y_relu", "out", 0.045, -128)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="out_id"))
    graph = helper.make_graph(
        nodes,
        "pool_stream_min_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 8])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
    return compile_onnx_to_package(model, hw_config=cfg, binding_mode=binding_mode).pkg_bytes


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

#define POOL_WORDS(bytes) ((((size_t)(bytes)) + 7u) / 8u)

static struct litenpu_device custom_devices[2];
static litenpu_bo_t custom_bo_pools[2][LITENPU_DEFAULT_BO_SLOTS];
static litenpu_sched_job_slot_t custom_job_pools[2][LITENPU_DEFAULT_JOB_SLOTS];
static uint64_t custom_models[2][POOL_WORDS(LITENPU_POOL_MODEL_SLOT_BYTES)];
static uint64_t custom_model_templates[1][POOL_WORDS(LITENPU_MODEL_TEMPLATE_SLOT_BYTES)];
static uint64_t custom_runners[1][POOL_WORDS(LITENPU_POOL_RUNNER_SLOT_BYTES)];
static litenpu_hw_tile_desc_t custom_runner_descs[1][LITENPU_RUNNER_STATIC_DESC_CAP];
static litenpu_hw_tile_desc_t custom_runner_stream_descs[1][LITENPU_RUNNER_STATIC_STREAM_CAP];
static uint64_t custom_runner_scratch[1][POOL_WORDS(LITENPU_RUNNER_STATIC_SCRATCH_BYTES)];

static void configure_pool(litenpu_pool_policy_t *policy)
{
    litenpu_pool_policy_init(policy);
    policy->regions[LITENPU_POOL_DEVICE].storage = (void *)custom_devices;
    policy->regions[LITENPU_POOL_DEVICE].slot_bytes = sizeof(custom_devices[0]);
    policy->regions[LITENPU_POOL_DEVICE].capacity = 2u;
    policy->regions[LITENPU_POOL_BO_POOLS].storage = (void *)custom_bo_pools;
    policy->regions[LITENPU_POOL_BO_POOLS].slot_bytes = sizeof(custom_bo_pools[0]);
    policy->regions[LITENPU_POOL_BO_POOLS].capacity = 2u;
    policy->regions[LITENPU_POOL_JOB_POOLS].storage = (void *)custom_job_pools;
    policy->regions[LITENPU_POOL_JOB_POOLS].slot_bytes = sizeof(custom_job_pools[0]);
    policy->regions[LITENPU_POOL_JOB_POOLS].capacity = 2u;
    policy->regions[LITENPU_POOL_MODEL].storage = (void *)custom_models;
    policy->regions[LITENPU_POOL_MODEL].slot_bytes = LITENPU_POOL_MODEL_SLOT_BYTES;
    policy->regions[LITENPU_POOL_MODEL].capacity = 2u;
    policy->regions[LITENPU_POOL_MODEL_TEMPLATES].storage = (void *)custom_model_templates;
    policy->regions[LITENPU_POOL_MODEL_TEMPLATES].slot_bytes =
        (size_t)LITENPU_MODEL_TEMPLATE_SLOT_BYTES;
    policy->regions[LITENPU_POOL_MODEL_TEMPLATES].capacity = 1u;
    policy->regions[LITENPU_POOL_RUNNER].storage = (void *)custom_runners;
    policy->regions[LITENPU_POOL_RUNNER].slot_bytes = LITENPU_POOL_RUNNER_SLOT_BYTES;
    policy->regions[LITENPU_POOL_RUNNER].capacity = 1u;
    policy->regions[LITENPU_POOL_RUNNER_DESCS].storage = (void *)custom_runner_descs;
    policy->regions[LITENPU_POOL_RUNNER_DESCS].slot_bytes =
        (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t);
    policy->regions[LITENPU_POOL_RUNNER_DESCS].capacity = 1u;
    policy->regions[LITENPU_POOL_RUNNER_STREAM_DESCS].storage =
        (void *)custom_runner_stream_descs;
    policy->regions[LITENPU_POOL_RUNNER_STREAM_DESCS].slot_bytes =
        (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t);
    policy->regions[LITENPU_POOL_RUNNER_STREAM_DESCS].capacity = 1u;
    policy->regions[LITENPU_POOL_RUNNER_SCRATCH].storage = (void *)custom_runner_scratch;
    policy->regions[LITENPU_POOL_RUNNER_SCRATCH].slot_bytes =
        (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES;
    policy->regions[LITENPU_POOL_RUNNER_SCRATCH].capacity = 1u;
}

static int open_pool_device(litenpu_pool_t *pool, litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    int rc;

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.onchip_kb = 0u;
    mcfg.use_zero_onchip = true;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri_pool("mock://", &dcfg, pool, dev_out);
    return rc;
}

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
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

static int test_attach_reloc_failed(const char *pkg_path)
{
    litenpu_pool_policy_t policy;
    litenpu_pool_t pool;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg_model;
    litenpu_load_diag_t load_diag;
    litenpu_model_t *holder = NULL;
    litenpu_model_t *target = NULL;
    litenpu_rt_model_t *hrt;
    litenpu_rt_model_t *trt;
    const lp_loaded_package_t *loaded;
    uint8_t *pkg;
    size_t pkg_len = 0u;
    uint32_t cap = 0u, used = 0u;
    uint8_t saved_byte;
    uint8_t *relocs_raw;
    int rc;

    pkg = read_file(pkg_path, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read base_reg pkg");
    configure_pool(&policy);
    CHECK(litenpu_pool_init(&pool, &policy) == LITENPU_OK, "pool init");
    CHECK(open_pool_device(&pool, &dev) == LITENPU_OK && dev != NULL, "open pool device");

    litenpu_model_cfg_init_default(&mcfg_model);
    mcfg_model.copy_pkg_blob = false;
    litenpu_load_diag_init(&load_diag);
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg_model, &holder, &load_diag);
    CHECK(rc == LITENPU_OK && holder != NULL, "load holder model");
    hrt = litenpu_model_get_rt_model(holder);
    CHECK(hrt != NULL && litenpu_rt_model_get_shared_templates(hrt) != NULL &&
          litenpu_rt_model_get_shared_templates_state(hrt) ==
              LITENPU_RT_SHARED_TEMPLATES_ATTACHED,
          "holder shared templates attached");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 1u, "holder claimed template slot");

    litenpu_load_diag_init(&load_diag);
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg_model, &target, &load_diag);
    CHECK(rc == LITENPU_OK && target != NULL, "load target model with fallback");
    trt = litenpu_model_get_rt_model(target);
    CHECK(trt != NULL && litenpu_rt_model_get_shared_templates(trt) == NULL &&
          litenpu_rt_model_get_shared_templates_state(trt) ==
              LITENPU_RT_SHARED_TEMPLATES_POOL_FAILED,
          "target shared attach pool failure recorded");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 1u, "template slot still held by holder");

    litenpu_model_destroy(holder);
    holder = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 0u, "destroyed holder released template slot");

    loaded = litenpu_rt_model_get_loaded(trt);
    CHECK(loaded != NULL && loaded->relocs_raw != NULL && loaded->reloc_count > 0u,
          "target has relocations");
    relocs_raw = (uint8_t *)(uintptr_t)loaded->relocs_raw;
    saved_byte = relocs_raw[6];
    relocs_raw[6] = 1u; /* reserved byte must be zero -> apply_relocs BAD_PACKAGE */

    rc = litenpu_rt_model_attach_shared_templates(trt);
    CHECK(rc == LITENPU_ERR_BAD_PACKAGE, "corrupt reloc attach fails BAD_PACKAGE");
    CHECK(litenpu_rt_model_get_shared_templates(trt) == NULL &&
          litenpu_rt_model_get_shared_templates_state(trt) ==
              LITENPU_RT_SHARED_TEMPLATES_RELOC_FAILED,
          "RELOC_FAILED state recorded");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 0u, "failed relocation released claimed template slot");

    relocs_raw[6] = saved_byte;
    rc = litenpu_rt_model_attach_shared_templates(trt);
    CHECK(rc == LITENPU_OK && litenpu_rt_model_get_shared_templates(trt) != NULL &&
          litenpu_rt_model_get_shared_templates_state(trt) ==
              LITENPU_RT_SHARED_TEMPLATES_ATTACHED,
          "subsequent valid attach succeeds");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 1u, "recovered attach claimed template slot");

    litenpu_model_destroy(target);
    target = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 0u, "destroyed target released template slot");
    litenpu_close(dev);
    dev = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_DEVICE, &cap, &used) == LITENPU_OK &&
          used == 0u, "device released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_BO_POOLS, &cap, &used) == LITENPU_OK &&
          used == 0u, "bo pool released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_JOB_POOLS, &cap, &used) == LITENPU_OK &&
          used == 0u, "job pool released");
    free(pkg);
    printf("PASS attach_reloc_failed\n");
    return 0;
}

static int test_lazy_stream_claim(const char *pkg_path)
{
    litenpu_pool_policy_t policy;
    litenpu_pool_t pool;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg_model;
    litenpu_load_diag_t load_diag;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_in_t in_d;
    litenpu_runner_out_t out_d;
    litenpu_runner_in_t bin_d;
    litenpu_runner_out_t bout_d;
    litenpu_runner_io_copy_stats_t cs;
    litenpu_run_stats_t st;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *out_bo = NULL;
    uint8_t *pkg;
    size_t pkg_len = 0u;
    uint32_t in_bytes, out_bytes;
    uint8_t *in_buf = NULL;
    uint8_t *base_out = NULL;
    uint8_t *bo_in_host;
    uint8_t *bo_out_host;
    uint32_t cap = 0u, used = 0u;
    uint32_t i;
    int rc;

    pkg = read_file(pkg_path, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read op_set_base pkg");
    configure_pool(&policy);
    CHECK(litenpu_pool_init(&pool, &policy) == LITENPU_OK, "pool init");
    CHECK(open_pool_device(&pool, &dev) == LITENPU_OK && dev != NULL, "open pool device");

    litenpu_model_cfg_init_default(&mcfg_model);
    mcfg_model.copy_pkg_blob = false;
    litenpu_load_diag_init(&load_diag);
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg_model, &model, &load_diag);
    CHECK(rc == LITENPU_OK && model != NULL, "load width64 model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_get_shared_templates(rt) == NULL,
          "width64 relocations are not shared-template eligible");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) == LITENPU_OK &&
          used == 0u, "no shared template slot claimed for width64 model");

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.enable_hw_baking = true;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    CHECK(rc == LITENPU_OK && runner != NULL, "create static baking runner");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner slot claimed");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner baked descriptor slot claimed at create");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 0u, "runner stream descriptor slot lazy at create");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner scratch slot claimed");

    CHECK(litenpu_runner_get_input_info(runner, 0u, &in_info) == LITENPU_OK,
          "input info");
    CHECK(litenpu_runner_get_output_info(runner, 0u, &out_info) == LITENPU_OK,
          "output info");
    CHECK(out_info.arena_offset != 0u,
          "direct override fixture requires non-zero output arena_offset");
    in_bytes = in_info.byte_size;
    out_bytes = out_info.byte_size;
    CHECK(in_bytes > 0u && out_bytes > 0u, "non-zero io bytes");
    in_buf = (uint8_t *)malloc((size_t)in_bytes);
    base_out = (uint8_t *)calloc(1u, (size_t)out_bytes);
    CHECK(in_buf != NULL && base_out != NULL, "alloc io buffers");
    for (i = 0u; i < in_bytes; ++i) {
        in_buf[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
    }

    /* Baked (no direct overrides) sync path must not touch the stream slot. */
    memset(&in_d, 0, sizeof(in_d));
    memset(&out_d, 0, sizeof(out_d));
    in_d.data = in_buf;
    in_d.byte_size = in_bytes;
    out_d.data = base_out;
    out_d.byte_size = out_bytes;
    memset(&st, 0, sizeof(st));
    rc = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, &st);
    CHECK(rc == LITENPU_OK, "baked sync run");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 0u, "baked path still leaves stream slot unclaimed");

    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_bytes, &in_bo) == LITENPU_OK &&
          in_bo != NULL, "alloc input BO");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_bytes, &out_bo) == LITENPU_OK &&
          out_bo != NULL, "alloc output BO");
    bo_in_host = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    bo_out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    CHECK(bo_in_host != NULL && bo_out_host != NULL, "BO host pointers");
    memcpy(bo_in_host, in_buf, (size_t)in_bytes);
    memset(bo_out_host, 0, (size_t)out_bytes);

    memset(&bin_d, 0, sizeof(bin_d));
    memset(&bout_d, 0, sizeof(bout_d));
    bin_d.data = bo_in_host;
    bin_d.byte_size = in_bytes;
    bin_d.bo_opt = in_bo;
    bout_d.data = bo_out_host;
    bout_d.byte_size = out_bytes;
    bout_d.bo_opt = out_bo;
    litenpu_runner_reset_io_copy_stats(runner);
    memset(&st, 0, sizeof(st));
    rc = litenpu_runner_run_multi(runner, &bin_d, 1u, &bout_d, 1u, &st);
    CHECK(rc == LITENPU_OK, "direct BO stream fallback run");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 1u, "stream slot claimed lazily on direct override");
    CHECK(memcmp(bo_out_host, base_out, (size_t)out_bytes) == 0,
          "direct BO stream fallback 0-ULP vs baked path");
    litenpu_runner_get_io_copy_stats(runner, &cs);
    if (cs.direct_input_binding_count + cs.direct_output_binding_count < 1ULL) {
        fprintf(stderr, "direct override counters in=%llu out=%llu\n",
                (unsigned long long)cs.direct_input_binding_count,
                (unsigned long long)cs.direct_output_binding_count);
        return 1;
    }

    /* Reuse keeps the single stream slot and remains 0-ULP. */
    memset(bo_out_host, 0, (size_t)out_bytes);
    memset(&st, 0, sizeof(st));
    rc = litenpu_runner_run_multi(runner, &bin_d, 1u, &bout_d, 1u, &st);
    CHECK(rc == LITENPU_OK, "second direct BO run");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 1u, "stream slot reused without double claim");
    CHECK(memcmp(bo_out_host, base_out, (size_t)out_bytes) == 0,
          "second direct BO run 0-ULP");

    CHECK(litenpu_bo_free(dev, in_bo) == LITENPU_OK, "free input BO");
    in_bo = NULL;
    CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free output BO");
    out_bo = NULL;
    litenpu_runner_destroy(runner);
    runner = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER, &cap, &used) == LITENPU_OK &&
          used == 0u, "runner slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
          used == 0u, "baked descriptor slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 0u, "lazy stream descriptor slot released on destroy");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) == LITENPU_OK &&
          used == 0u, "runner scratch slot released");

    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL, &cap, &used) == LITENPU_OK &&
          used == 0u, "model slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_DEVICE, &cap, &used) == LITENPU_OK &&
          used == 0u, "device released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_BO_POOLS, &cap, &used) == LITENPU_OK &&
          used == 0u, "bo pool released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_JOB_POOLS, &cap, &used) == LITENPU_OK &&
          used == 0u, "job pool released");
    free(in_buf);
    free(base_out);
    free(pkg);
    printf("PASS lazy_stream_claim\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: %s <base_reg_pkg> <op_set_base_pkg> <reloc|lazy>\n",
                argv[0]);
        return 2;
    }
    if (strcmp(argv[3], "reloc") == 0) {
        return test_attach_reloc_failed(argv[1]);
    }
    if (strcmp(argv[3], "lazy") == 0) {
        return test_lazy_stream_claim(argv[2]);
    }
    fprintf(stderr, "Unknown mode: %s\n", argv[3]);
    return 2;
}
"""


class TestBaremetalPoolAttachStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.cc = _find_cc()
        cls.env = get_tool_env(include_vivado=False)
        cls.base_pkg = _WORK_DIR / "base_reg.pkg.bin"
        cls.op_set_base_pkg = _WORK_DIR / "op_set_base.pkg.bin"
        cls.base_pkg.write_bytes(_build_minimal_package("base_reg"))
        cls.op_set_base_pkg.write_bytes(_build_minimal_package("op_set_base"))
        cls._probe_bin: Path | None = None

    @classmethod
    def _ensure_probe(cls) -> Path:
        if cls._probe_bin is not None:
            return cls._probe_bin
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        backend_stems = ("backend_mock", "mock_tile_exec")
        backend_srcs = [bak_dir / (stem + ".c") for stem in backend_stems]
        common_srcs = sorted(com_dir.glob("*.c"))
        probe_src = _WORK_DIR / "pool_attach_stream_probe.c"
        probe_src.write_text(_PROBE_C, encoding="utf-8")
        obj_dir = _WORK_DIR / "objs"
        obj_dir.mkdir(parents=True, exist_ok=True)
        common_flags = [
            "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        ]
        backend_flags = [
            "-std=gnu99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        ]
        probe_flags = [
            "-std=gnu99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        ]
        jobs = [(probe_src, obj_dir / "probe.o", probe_flags)]
        for src in common_srcs:
            jobs.append((src, obj_dir / f"common_{src.stem}.o", common_flags))
        for src in backend_srcs:
            jobs.append((src, obj_dir / f"backend_{src.stem}.o", backend_flags))
        objs: list[str] = []
        for src, obj, flags in jobs:
            proc = subprocess.run(
                [cls.cc, *flags, "-c", str(src), "-o", str(obj)],
                cwd=str(_REPO_ROOT), env=cls.env,
                capture_output=True, text=True, timeout=120, check=False,
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"compile failed for {src.name}:\n{proc.stdout}\n{proc.stderr}"
                )
            objs.append(str(obj))
        binary = _WORK_DIR / "pool_attach_stream_probe"
        link = subprocess.run(
            [cls.cc, "-O1", "-pthread", "-o", str(binary), *objs, "-lm"],
            cwd=str(_REPO_ROOT), env=cls.env,
            capture_output=True, text=True, timeout=120, check=False,
        )
        if link.returncode != 0:
            raise AssertionError(f"probe link failed:\n{link.stdout}\n{link.stderr}")
        cls._probe_bin = binary
        return binary

    def _run_probe(self, mode: str, expected: str) -> None:
        binary = self._ensure_probe()
        run = subprocess.run(
            [str(binary), str(self.base_pkg), str(self.op_set_base_pkg), mode],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"probe {mode} failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn(expected, run.stdout)

    def test_01_shared_template_attach_reloc_failed_state_and_release(self) -> None:
        self._run_probe("reloc", "PASS attach_reloc_failed")

    def test_02_lazy_stream_slot_claim_success_and_release(self) -> None:
        self._run_probe("lazy", "PASS lazy_stream_claim")


if __name__ == "__main__":
    unittest.main()
