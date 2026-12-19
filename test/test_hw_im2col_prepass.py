#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 6 P6-HW-IM2COL-PREPASS runtime prepass regression tests.

Covers the hardware `IM2COL_NEEDED` activation prepass materialized by the
serial plan executor before submitting a HW segment:
  * single-layer CORE_BASE INT8 Conv3x3+Relu (shared mock + device_local=1);
  * multi-layer Conv3x3 -> Conv1x1 -> Conv3x3 chains with split HW segments and
    prior-HW-output FROM_DEV input sync before a later prepass;
  * consecutive Conv3x3 -> Conv3x3 -> Conv3x3 all-IM2COL_NEEDED chains;
  * UINT8-input IM2COL_NEEDED and ASYM_WEIGHT_ZP IM2COL_NEEDED cases;
  * GEMM M=4 K=20 IM2COL_NEEDED padded activation scratch case;
  * FORCE_CPU path remains 0-ULP;
  * inspect_plan pure_hw_single_seg=false on prepass plans (while stats remain
    unchanged), direct `litenpu_runner_prepare_async` returns UNSUPPORTED_OP,
    session async falls back to the sync executor, and malformed
    IM2COL_NEEDED|SPATIAL_IM2COL HW records reject deterministically;
  * direct-IO caller BO views (sync, shared and device_local=1) remain 0-ULP;
  * non-prepass Conv1x1 plan remains pure-HW single-segment.

All artifacts are written under the configured relative build directory. Mock
backend only (no board/heavy simulation).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
from onnx import helper

from litenpu.common import (
    DType,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    LayerFlags,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.driver import get_driver_include_dir
from litenpu.driver import get_driver_common_dir
from litenpu.driver import get_driver_internal_include_dir
from test.harness import OnnxQDQGraphBuilder
from test.harness.distributions import quantize_for_graph


_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = Path(get_build_dir("refactor", "P6", "HW_IM2COL_PREPASS", "test_artifacts"))
_CFG_CORE = HardwareConfig(features="CORE_BASE", onchip_arena_bytes=65536)
_CFG_CNN = HardwareConfig(features="CNN", onchip_arena_bytes=65536)


# Model builders -----------------------------------------------------------------------------------

def _build_conv3x3_relu_core(seed: int = 11):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("conv3x3_relu_core", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    wdq, w_sc = b.weight_conv_4d(rng, "conv_w", 16, 16, 3, 3)
    bdq = b.bias_dq(rng, "conv_b", 16, 0.03, w_sc)
    b.nodes.append(helper.make_node(
        "Conv", [x, wdq, bdq], ["conv_raw"],
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
        dilations=[1, 1], group=1, name="conv0",
    ))
    b.nodes.append(helper.make_node("Relu", ["conv_raw"], ["act_raw"], name="act0"))
    y = b.qdq("act_raw", "out", 0.035, -2)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_conv1x1_relu_core(seed: int = 12):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("conv1x1_relu_core", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    wdq, w_sc = b.weight_conv_4d(rng, "conv_w", 16, 16, 1, 1)
    bdq = b.bias_dq(rng, "conv_b", 16, 0.03, w_sc)
    b.nodes.append(helper.make_node(
        "Conv", [x, wdq, bdq], ["conv_raw"],
        kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0],
        dilations=[1, 1], group=1, name="conv0",
    ))
    b.nodes.append(helper.make_node("Relu", ["conv_raw"], ["act_raw"], name="act0"))
    y = b.qdq("act_raw", "out", 0.035, -2)
    return b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))


def _build_chain_3x3_1x1_3x3(seed: int = 21):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("chain_3x3_1x1_3x3", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    c1 = b.conv2d(rng, c0, "conv1", 16, 16, kh=1, kw=1, pad=0, act="relu")
    c2 = b.conv2d(rng, c1, "conv2", 16, 16, kh=3, kw=3, pad=1, act=None)
    return b.finalize("X", (1, 16, 4, 4), c2, (1, 16, 4, 4))


def _build_chain_3x3_3x3_3x3(seed: int = 55):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("chain_3x3_3x3_3x3", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    c1 = b.conv2d(rng, c0, "conv1", 16, 16, kh=3, kw=3, pad=1, act="relu")
    c2 = b.conv2d(rng, c1, "conv2", 16, 16, kh=3, kw=3, pad=1, act=None)
    return b.finalize("X", (1, 16, 4, 4), c2, (1, 16, 4, 4))


def _build_u8_1x1_cnn(seed: int = 41):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("u8_1x1_cnn", act_dtype=DType.UINT8)
    x = b.qdq("X", "in", 0.03, 128)
    c0 = b.conv2d(rng, x, "c0", 12, 16, kh=1, kw=1, pad=0, act="relu")
    return b.finalize("X", (1, 12, 4, 4), c0, (1, 16, 4, 4))


def _build_asym_1x1_cnn(seed: int = 42):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("asym_1x1_cnn", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "c0", 12, 16, kh=1, kw=1, pad=0, asym_w_zp=True, act="relu")
    return b.finalize("X", (1, 12, 4, 4), c0, (1, 16, 4, 4))


def _build_gemm_m4_k20(seed: int = 45):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("gemm_m4_k20", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    out = b.linear(rng, x, "fc", 20, 16)
    return b.finalize("X", (4, 20), out, (4, 16))


def _build_grouped_conv3x3_core(seed: int = 31):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("grouped_conv3x3_core", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "gconv", 16, 16, kh=3, kw=3, pad=1, groups=2, act="relu")
    return b.finalize("X", (1, 16, 4, 4), c0, (1, 16, 4, 4))


def _build_grouped_u8_1x1_cnn(seed: int = 41):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("grouped_u8_1x1_cnn", act_dtype=DType.UINT8)
    x = b.qdq("X", "in", 0.03, 128)
    c0 = b.conv2d(rng, x, "gconv", 12, 16, kh=1, kw=1, pad=0, groups=2, act="relu")
    return b.finalize("X", (1, 12, 4, 4), c0, (1, 16, 4, 4))


def _build_grouped_asym_1x1_cnn(seed: int = 42):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("grouped_asym_1x1_cnn", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(
        rng, x, "gconv", 12, 16, kh=1, kw=1, pad=0, groups=2,
        asym_w_zp=True, act="relu",
    )
    return b.finalize("X", (1, 12, 4, 4), c0, (1, 16, 4, 4))


def _build_grouped_chain_2x3x3_core(seed: int = 51):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("grouped_chain_2x3x3", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x, "g0", 16, 16, kh=3, kw=3, pad=1, groups=2, act="relu")
    c1 = b.conv2d(rng, c0, "g1", 16, 16, kh=3, kw=3, pad=1, groups=2, act="relu")
    return b.finalize("X", (1, 16, 4, 4), c1, (1, 16, 4, 4))


def _mock_uri(cfg: HardwareConfig, onchip_kb: int = 64, local: bool = False) -> str:
    uri = f"mock://?features=0x{int(cfg.feature_mask):x}&onchip_kb={int(onchip_kb)}"
    if local:
        uri += "&device_local=1"
    return uri


def _mutate_first_op_flags(pkg_bytes: bytes, *, add_flag: int) -> bytes:
    parsed = ps.parse_v6_package(pkg_bytes)
    chdr = pp.unpack_constants_header(parsed.constants)
    recs = list(pp.unpack_op_records(
        parsed.constants[chdr.op_records_offset:
                         chdr.op_records_offset + chdr.op_records_size],
        chdr.record_count,
    ))
    recs[0] = type(recs[0])(
        **{**recs[0].__dict__, "layer_flags": int(recs[0].layer_flags) | int(add_flag)}
    )
    consts = bytearray(parsed.constants)
    consts[chdr.op_records_offset:chdr.op_records_offset + chdr.op_records_size] = (
        pp.pack_op_records(recs)
    )
    return ps.build_v6_package(parsed.plan, constants=bytes(consts))


_RUNTIME_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_layout.h"
#include "litenpu_executor.h"
#include "litenpu_exec_core.h"
#include "litenpu_runner.h"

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

static void make_view(
    litenpu_tensor_view_t   *view,
    const litenpu_io_info_t *info,
    void                    *data,
    litenpu_bo_t            *bo)
{
    uint32_t d;

    litenpu_tensor_view_init(view);
    view->data = data;
    view->bo = bo;
    view->bo_offset = 0ULL;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (uint32_t)info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
    view->scale = 0.0f;
    view->zero_point = 0;
}

static int check_plan_info(
    litenpu_model_t *model,
    uint32_t exp_total,
    uint32_t exp_hw,
    uint32_t exp_cpu,
    int      exp_pure)
{
    litenpu_rt_model_t *rt = litenpu_model_get_rt_model(model);
    litenpu_exec_plan_info_t info;
    int rc;

    if (rt == NULL) {
        fprintf(stderr, "rt model NULL\n");
        return 0;
    }
    memset(&info, 0, sizeof(info));
    rc = litenpu_exec_inspect_plan(rt, &info);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "inspect_plan rc=%d\n", rc);
        return 0;
    }
    if (info.total_layers != exp_total ||
        info.hw_layers != exp_hw ||
        info.cpu_fallback_layers != exp_cpu ||
        info.logical_ops == 0ULL ||
        info.padded_ops == 0ULL ||
        (info.pure_hw_single_seg ? 1 : 0) != exp_pure) {
        fprintf(stderr,
                "inspect_plan mismatch total=%u/%u hw=%u/%u cpu=%u/%u pure=%d/%d logical=%llu padded=%llu\n",
                info.total_layers, exp_total, info.hw_layers, exp_hw,
                info.cpu_fallback_layers, exp_cpu,
                info.pure_hw_single_seg ? 1 : 0, exp_pure,
                (unsigned long long)info.logical_ops,
                (unsigned long long)info.padded_ops);
        return 0;
    }
    return 1;
}

static int cmd_run(char **tok, int nt)
{
    const char *uri = tok[1];
    const char *pkgp = tok[2];
    const char *inp = tok[3];
    const char *refp = tok[4];
    const char *tag = tok[5];
    int pol = atoi(tok[6]);
    uint32_t exp_req = (uint32_t)strtoul(tok[7], NULL, 0);
    uint32_t exp_total = (uint32_t)strtoul(tok[8], NULL, 0);
    uint32_t exp_hw = (uint32_t)strtoul(tok[9], NULL, 0);
    uint32_t exp_cpu = (uint32_t)strtoul(tok[10], NULL, 0);
    int exp_pure = atoi(tok[11]);
    size_t plen = 0u, ilen = 0u, rlen = 0u;
    uint8_t *pkg = read_file(pkgp, &plen);
    uint8_t *in_data = read_file(inp, &ilen);
    uint8_t *ref = read_file(refp, &rlen);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_model_info_t minfo;
    litenpu_io_info_t iinfo, oinfo;
    litenpu_tensor_view_t iv, ov;
    litenpu_run_stats_t stats;
    uint8_t *out = NULL;
    int rc;
    int ok = 1;
    (void)nt;

    if (pkg == NULL || in_data == NULL || ref == NULL) {
        fprintf(stderr, "FAIL %s read\n", tag);
        free(pkg); free(in_data); free(ref);
        return 1;
    }
    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL %s open rc=%d\n", tag, rc);
        ok = 0;
    }
    if (ok) {
        litenpu_model_cfg_init_default(&mcfg);
        mcfg.fallback_policy = (litenpu_fallback_policy_t)pol;
        rc = litenpu_model_load_buffer(dev, pkg, plen, &mcfg, &model);
        if (rc != LITENPU_OK || model == NULL) {
            fprintf(stderr, "FAIL %s load rc=%d\n", tag, rc);
            ok = 0;
        }
    }
    if (ok) {
        memset(&minfo, 0, sizeof(minfo));
        rc = litenpu_model_get_info(model, &minfo);
        if (rc != LITENPU_OK ||
            minfo.required_features != exp_req ||
            minfo.num_layers != exp_total ||
            minfo.num_inputs != 1u ||
            minfo.num_outputs != 1u) {
            fprintf(stderr, "FAIL %s model_info rc=%d req=%u/%u layers=%u/%u\n",
                    tag, rc, minfo.required_features, exp_req,
                    minfo.num_layers, exp_total);
            ok = 0;
        }
    }
    if (ok) {
        if (!check_plan_info(model, exp_total, exp_hw, exp_cpu, exp_pure)) {
            fprintf(stderr, "FAIL %s inspect_plan\n", tag);
            ok = 0;
        }
    }
    if (ok) {
        litenpu_session_cfg_init_default(&scfg);
        rc = litenpu_session_create(model, &scfg, &sess);
        if (rc != LITENPU_OK || sess == NULL) {
            fprintf(stderr, "FAIL %s session_create rc=%d\n", tag, rc);
            ok = 0;
        }
    }
    if (ok) {
        int is_pure = litenpu_runner_is_pure_hw_single_seg(litenpu_exec_core_runner(litenpu_exec_session_core(sess))) ? 1 : 0;
        if (is_pure != exp_pure) {
            fprintf(stderr, "FAIL %s runner pure=%d exp=%d\n", tag, is_pure, exp_pure);
            ok = 0;
        } else if (!exp_pure) {
            litenpu_runner_async_t req;
            memset(&req, 0, sizeof(req));
            rc = litenpu_runner_prepare_async(litenpu_exec_core_runner(litenpu_exec_session_core(sess)), 0u, NULL, 0u,
                                              NULL, 0u, 0u, &req);
            if (rc != LITENPU_ERR_UNSUPPORTED_OP) {
                fprintf(stderr, "FAIL %s prepare_async rc=%d exp=%d\n",
                        tag, rc, (int)LITENPU_ERR_UNSUPPORTED_OP);
                ok = 0;
            }
        }
    }
    if (ok) {
        rc = litenpu_model_get_input_info(model, 0u, &iinfo);
        if (rc == LITENPU_OK) {
            rc = litenpu_model_get_output_info(model, 0u, &oinfo);
        }
        if (rc != LITENPU_OK ||
            (size_t)iinfo.byte_size != ilen ||
            (size_t)oinfo.byte_size != rlen) {
            fprintf(stderr, "FAIL %s io info rc=%d in=%u/%zu out=%u/%zu\n",
                    tag, rc, iinfo.byte_size, ilen, oinfo.byte_size, rlen);
            ok = 0;
        }
    }
    if (ok) {
        out = (uint8_t *)malloc(rlen > 0u ? rlen : 1u);
        if (out == NULL) {
            ok = 0;
        } else {
            memset(out, 0xA5, rlen);
            make_view(&iv, &iinfo, in_data, NULL);
            make_view(&ov, &oinfo, out, NULL);
            memset(&stats, 0, sizeof(stats));
            rc = litenpu_session_run(sess, &iv, 1u, &ov, 1u, &stats);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL %s run rc=%d err=%s\n",
                        tag, rc, litenpu_session_last_error(sess));
                ok = 0;
            } else if (stats.total_layers != exp_total ||
                       stats.hw_layers != exp_hw ||
                       stats.cpu_fallback_layers != exp_cpu ||
                       stats.logical_ops == 0ULL) {
                fprintf(stderr,
                        "FAIL %s stats total=%u/%u hw=%u/%u cpu=%u/%u logical=%llu\n",
                        tag, stats.total_layers, exp_total, stats.hw_layers, exp_hw,
                        stats.cpu_fallback_layers, exp_cpu,
                        (unsigned long long)stats.logical_ops);
                ok = 0;
            } else if (memcmp(out, ref, rlen) != 0) {
                fprintf(stderr, "FAIL %s sync 0-ULP mismatch\n", tag);
                ok = 0;
            }
        }
    }
    if (ok && !exp_pure) {
        litenpu_async_handle_t ah;
        litenpu_run_stats_t ast;
        memset(out, 0xA5, rlen);
        memset(&ah, 0, sizeof(ah));
        memset(&ast, 0, sizeof(ast));
        rc = litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL %s async rc=%d\n", tag, rc);
            ok = 0;
        } else {
            rc = litenpu_session_wait(sess, ah, 5000u, &ast);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL %s async wait rc=%d\n", tag, rc);
                ok = 0;
            } else if (ast.total_layers != exp_total ||
                       ast.hw_layers != exp_hw ||
                       ast.cpu_fallback_layers != exp_cpu ||
                       memcmp(out, ref, rlen) != 0) {
                fprintf(stderr, "FAIL %s async fallback 0-ULP/stats mismatch\n", tag);
                ok = 0;
            }
        }
    }
    if (ok) {
        printf("PASS RUN tag=%s\n", tag);
    }
    free(out);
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
    free(in_data);
    free(ref);
    return ok ? 0 : 1;
}

static int cmd_direct(char **tok, int nt)
{
    const char *uri = tok[1];
    const char *pkgp = tok[2];
    const char *inp = tok[3];
    const char *refp = tok[4];
    const char *tag = tok[5];
    int pol = atoi(tok[6]);
    int exp_local = atoi(tok[7]);
    size_t plen = 0u, ilen = 0u, rlen = 0u;
    uint8_t *pkg = read_file(pkgp, &plen);
    uint8_t *in_data = read_file(inp, &ilen);
    uint8_t *ref = read_file(refp, &rlen);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *out_bo = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_io_info_t iinfo, oinfo;
    litenpu_tensor_view_t iv, ov;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t cs;
    uint8_t *in_host = NULL;
    uint8_t *out_host = NULL;
    int rc;
    int ok = 1;
    (void)nt;
    (void)exp_local;

    if (pkg == NULL || in_data == NULL || ref == NULL) {
        fprintf(stderr, "FAIL %s read\n", tag);
        free(pkg); free(in_data); free(ref);
        return 1;
    }
    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL %s open rc=%d\n", tag, rc);
        ok = 0;
    }
    if (ok) {
        litenpu_model_cfg_init_default(&mcfg);
        mcfg.fallback_policy = (litenpu_fallback_policy_t)pol;
        rc = litenpu_model_load_buffer(dev, pkg, plen, &mcfg, &model);
        if (rc != LITENPU_OK || model == NULL) {
            fprintf(stderr, "FAIL %s load rc=%d\n", tag, rc);
            ok = 0;
        }
    }
    if (ok) {
        litenpu_session_cfg_init_default(&scfg);
        rc = litenpu_session_create(model, &scfg, &sess);
        if (rc != LITENPU_OK || sess == NULL) {
            fprintf(stderr, "FAIL %s session_create rc=%d\n", tag, rc);
            ok = 0;
        }
    }
    if (ok) {
        rc = litenpu_model_get_input_info(model, 0u, &iinfo);
        if (rc == LITENPU_OK) {
            rc = litenpu_model_get_output_info(model, 0u, &oinfo);
        }
        if (rc != LITENPU_OK ||
            (size_t)iinfo.byte_size != ilen ||
            (size_t)oinfo.byte_size != rlen) {
            fprintf(stderr, "FAIL %s io info\n", tag);
            ok = 0;
        }
    }
    if (ok) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)ilen, &in_bo);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)rlen, &out_bo);
        }
        if (rc != LITENPU_OK || in_bo == NULL || out_bo == NULL) {
            fprintf(stderr, "FAIL %s bo alloc rc=%d\n", tag, rc);
            ok = 0;
        } else {
            in_host = (uint8_t *)litenpu_bo_host_ptr(in_bo);
            out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
            if (in_host == NULL || out_host == NULL) {
                fprintf(stderr, "FAIL %s bo host ptr\n", tag);
                ok = 0;
            } else {
                memcpy(in_host, in_data, ilen);
                memset(out_host, 0xA5, rlen);
            }
        }
    }
    if (ok) {
        make_view(&iv, &iinfo, in_host, in_bo);
        make_view(&ov, &oinfo, out_host, out_bo);
        litenpu_runner_reset_io_copy_stats(litenpu_exec_core_runner(litenpu_exec_session_core(sess)));
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_run(sess, &iv, 1u, &ov, 1u, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL %s direct run rc=%d err=%s\n",
                    tag, rc, litenpu_session_last_error(sess));
            ok = 0;
        } else if (memcmp(out_host, ref, rlen) != 0) {
            fprintf(stderr, "FAIL %s direct 0-ULP mismatch\n", tag);
            ok = 0;
        }
    }
    if (ok) {
        memset(&cs, 0, sizeof(cs));
        if (litenpu_runner_get_io_copy_stats(litenpu_exec_core_runner(litenpu_exec_session_core(sess)), &cs) == LITENPU_OK) {
            printf("INFO DIRECT tag=%s in_copy=%llu out_copy=%llu direct_in=%llu direct_out=%llu\n",
                   tag,
                   (unsigned long long)cs.input_copy_pass_count,
                   (unsigned long long)cs.output_copy_pass_count,
                   (unsigned long long)cs.direct_input_binding_count,
                   (unsigned long long)cs.direct_output_binding_count);
        }
        printf("PASS DIRECT tag=%s\n", tag);
    }
    if (in_bo != NULL) {
        (void)litenpu_bo_free(dev, in_bo);
    }
    if (out_bo != NULL) {
        (void)litenpu_bo_free(dev, out_bo);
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
    free(in_data);
    free(ref);
    return ok ? 0 : 1;
}

static int cmd_reject(char **tok, int nt)
{
    const char *uri = tok[1];
    const char *pkgp = tok[2];
    int pol = atoi(tok[3]);
    int exp_rc = atoi(tok[4]);
    const char *tag = tok[5];
    size_t plen = 0u;
    uint8_t *pkg = read_file(pkgp, &plen);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    int rc;
    int ok = 1;
    (void)nt;

    if (pkg == NULL) {
        fprintf(stderr, "FAIL %s read\n", tag);
        return 1;
    }
    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL %s open rc=%d\n", tag, rc);
        ok = 0;
    }
    if (ok) {
        litenpu_model_cfg_init_default(&mcfg);
        mcfg.fallback_policy = (litenpu_fallback_policy_t)pol;
        rc = litenpu_model_load_buffer(dev, pkg, plen, &mcfg, &model);
        if (rc == LITENPU_OK && model != NULL) {
            litenpu_session_cfg_init_default(&scfg);
            rc = litenpu_session_create(model, &scfg, &sess);
        }
        if (rc != exp_rc) {
            fprintf(stderr, "FAIL %s reject rc=%d exp=%d\n", tag, rc, exp_rc);
            ok = 0;
        }
    }
    if (ok) {
        printf("PASS REJECT tag=%s rc=%d\n", tag, exp_rc);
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
    return ok ? 0 : 1;
}

static int cmd_layout_helper(char **tok, int nt)
{
    const char *tag = tok[1];
    lp_layout_hw_scratch_geom_t g;
    uint64_t off = 0ULL;
    int ok = 1;
    (void)nt;

    memset(&g, 0, sizeof(g));
    if (lp_layout_hw_scratch_geom(0u, 80u, 2u, &g) != LITENPU_ERR_BOUNDS ||
        lp_layout_hw_scratch_geom(16u, 0u, 2u, &g) != LITENPU_ERR_BOUNDS ||
        lp_layout_hw_scratch_geom(16u, 80u, 0u, &g) != LITENPU_ERR_BOUNDS ||
        lp_layout_hw_scratch_geom(0xFFFFFFFFu, 0xFFFFFFFFu, 2u, &g) !=
            LITENPU_ERR_BOUNDS) {
        fprintf(stderr, "FAIL %s scratch geom rejects\n", tag);
        ok = 0;
    }
    if (ok) {
        if (lp_layout_hw_scratch_geom(16u, 80u, 2u, &g) != LITENPU_OK ||
            g.groups != 2u || g.group_stride_bytes != 1280ULL ||
            g.total_bytes != 2560ULL) {
            fprintf(stderr, "FAIL %s scratch geom values\n", tag);
            ok = 0;
        }
    }
    if (ok) {
        if (lp_layout_hw_scratch_group_offset(768ULL, &g, 0u, &off) !=
                LITENPU_OK || off != 768ULL ||
            lp_layout_hw_scratch_group_offset(768ULL, &g, 1u, &off) !=
                LITENPU_OK || off != 2048ULL ||
            lp_layout_hw_scratch_group_offset(768ULL, &g, 2u, &off) !=
                LITENPU_ERR_BOUNDS ||
            lp_layout_hw_scratch_group_offset(UINT64_MAX - 100ULL, &g, 0u,
                                              &off) != LITENPU_ERR_BOUNDS ||
            lp_layout_hw_scratch_group_offset(768ULL, NULL, 0u, &off) !=
                LITENPU_ERR_NULL_PTR) {
            fprintf(stderr, "FAIL %s scratch offset/bounds\n", tag);
            ok = 0;
        }
    }
    if (ok) {
        printf("PASS LAYOUT tag=%s\n", tag);
    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
    FILE *mf;
    char line[4096];
    int failures = 0;
    int cases = 0;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <manifest.txt>\n", argv[0]);
        return 2;
    }
    mf = fopen(argv[1], "r");
    if (mf == NULL) {
        return 3;
    }
    while (fgets(line, sizeof(line), mf) != NULL) {
        char *tok[20];
        int nt = 0;
        char *p = line;
        size_t len = strlen(line);
        int rc = 0;

        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0u || line[0] == '#') {
            continue;
        }
        while (*p != '\0' && nt < 20) {
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p == '\0') {
                break;
            }
            tok[nt++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') {
                ++p;
            }
            if (*p != '\0') {
                *p++ = '\0';
            }
        }
        if (nt == 0) {
            continue;
        }
        if (strcmp(tok[0], "RUN") == 0) {
            rc = cmd_run(tok, nt);
        } else if (strcmp(tok[0], "DIRECT") == 0) {
            rc = cmd_direct(tok, nt);
        } else if (strcmp(tok[0], "REJECT") == 0) {
            rc = cmd_reject(tok, nt);
        } else if (strcmp(tok[0], "LAYOUT") == 0) {
            rc = cmd_layout_helper(tok, nt);
        } else {
            fprintf(stderr, "FAIL unknown command %s\n", tok[0]);
            rc = 1;
        }
        if (rc != 0) {
            failures++;
        }
        cases++;
    }
    fclose(mf);
    if (failures != 0) {
        fprintf(stderr, "FAIL total=%d failures=%d\n", cases, failures);
        return 1;
    }
    printf("PASS total=%d\n", cases);
    return 0;
}
"""


class TestHwIm2colPrepass(unittest.TestCase):
    _probe: Path | None = None
    _build_note: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cc = shutil.which(os.environ.get("CC", "").strip() or "gcc")
        if cc is None or shutil.which("make") is None:
            cls._build_note = "host C compiler / make unavailable"
            return
        work = _WORK_DIR / "runtime_mock"
        work.mkdir(parents=True, exist_ok=True)
        driver_dir = work / "driver_mock"
        env = get_tool_env(include_vivado=False)
        proc = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"), "all",
                f"CC={cc}",
                f"OUT_DIR={driver_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        lib = driver_dir / "liblitenpu.a"
        if proc.returncode != 0 or not lib.is_file():
            cls._build_note = f"mock driver build failed:\n{proc.stdout}\n{proc.stderr}"
            return
        probe_src = work / "hw_im2col_prepass_probe.c"
        probe_bin = work / "hw_im2col_prepass_probe"
        probe_src.write_text(_RUNTIME_PROBE_C, encoding="utf-8")
        comp = subprocess.run(
            [
                cc, "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{get_driver_common_dir()}",
                str(probe_src), str(lib),
                "-pthread", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if comp.returncode != 0 or not probe_bin.is_file():
            cls._build_note = f"prepass probe compile failed:\n{comp.stdout}\n{comp.stderr}"
            return
        cls._probe = probe_bin

    def _probe_or_fail(self) -> Path:
        if self._probe is None:
            if self._build_note and not self._build_note.startswith("host C compiler"):
                self.fail(self._build_note)
            self.skipTest(self._build_note or "runtime mock probe unavailable")
        return self._probe

    def _write_fixture(self, name: str, model, cfg: HardwareConfig, seed: int):
        comp = compile_onnx_to_package(model, hw_config=cfg)
        case_dir = _WORK_DIR / "runtime_mock" / "fixtures" / name
        case_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        shape = tuple(int(x) for x in (
            comp.graph_ir.input_nchw_shape or comp.graph_ir.input_tensor.shape
        ))
        x_fp = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        q_in = quantize_for_graph(comp.graph_ir, x_fp)
        in_rec = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_INPUT)
        out_rec = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_OUTPUT)
        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg)
        ref = np.ascontiguousarray(emu.run(q_in)).view(np.uint8).reshape(-1)
        self.assertEqual(int(ref.size), int(out_rec.byte_size))
        pkg_path = case_dir / "pkg.bin"
        in_path = case_dir / "in.bin"
        ref_path = case_dir / "ref.bin"
        pkg_path.write_bytes(comp.pkg_bytes)
        in_path.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).reshape(-1).tobytes())
        ref_path.write_bytes(ref.tobytes())
        hw_layers = sum(
            1 for s in comp.parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
        )
        cpu_layers = sum(
            1 for s in comp.parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_CPU)
        )
        return (
            pkg_path, in_path, ref_path, int(comp.required_features),
            len(comp.parsed.steps), hw_layers, cpu_layers, comp.pkg_bytes,
        )

    def test_01_prepass_execution_inspect_async_reject_and_force_cpu(self) -> None:
        probe = self._probe_or_fail()
        fixtures: dict[str, tuple] = {}

        def fixture(name: str, build, cfg: HardwareConfig, seed: int):
            if name not in fixtures:
                fixtures[name] = self._write_fixture(name, build(), cfg, seed)
            return fixtures[name]

        lines: list[str] = []
        pass_run_tags: list[str] = []
        pass_direct_tags: list[str] = []
        pass_reject_tags: list[str] = []

        def add_run(tag, name, build, cfg, seed, uri, policy, exp_pure):
            pkg, inp, refp, req, total, hw, cpu, _pkg_bytes = fixture(
                name, build, cfg, seed
            )
            lines.append(
                f"RUN {uri} {pkg} {inp} {refp} {tag} {policy} "
                f"{req} {total} {hw} {cpu} {exp_pure}"
            )
            pass_run_tags.append(tag)

        def add_direct(tag, name, build, cfg, seed, uri, policy):
            pkg, inp, refp, *_rest = fixture(name, build, cfg, seed)
            lines.append(f"DIRECT {uri} {pkg} {inp} {refp} {tag} {policy} 0")
            pass_direct_tags.append(tag)

        # Positive control: 1x1 conv has no prepass and remains pure-HW single-seg.
        for local in (False, True):
            add_run(
                f"conv1x1_core_pure_{'local' if local else 'shared'}",
                "conv1x1_relu_core", _build_conv1x1_relu_core, _CFG_CORE, 202,
                _mock_uri(_CFG_CORE, 64, local), 1, 1,
            )
        # Single-layer defect case (shared + device_local=1) and FORCE_CPU.
        for local in (False, True):
            add_run(
                f"conv3x3_core_prepass_{'local' if local else 'shared'}",
                "conv3x3_relu_core", _build_conv3x3_relu_core, _CFG_CORE, 201,
                _mock_uri(_CFG_CORE, 64, local), 1, 0,
            )
        add_run(
            "conv3x3_core_prepass_force_cpu",
            "conv3x3_relu_core", _build_conv3x3_relu_core, _CFG_CORE, 201,
            _mock_uri(_CFG_CORE, 64, False), 2, 0,
        )
        # Multi-layer segments: IM2COL -> plain HW -> IM2COL (split + prior HW sync).
        for local in (False, True):
            add_run(
                f"chain_3x3_1x1_3x3_{'local' if local else 'shared'}",
                "chain_3x3_1x1_3x3", _build_chain_3x3_1x1_3x3, _CFG_CORE, 203,
                _mock_uri(_CFG_CORE, 64, local), 1, 0,
            )
        # Consecutive all-IM2COL_NEEDED chain (split before every next prepass step).
        for local in (False, True):
            add_run(
                f"chain_3x3_3x3_3x3_{'local' if local else 'shared'}",
                "chain_3x3_3x3_3x3", _build_chain_3x3_3x3_3x3, _CFG_CORE, 204,
                _mock_uri(_CFG_CORE, 64, local), 1, 0,
            )
        # UINT8-input IM2COL_NEEDED (1x1 K-tail) and ASYM_WEIGHT_ZP IM2COL_NEEDED.
        for local in (False, True):
            add_run(
                f"u8_1x1_cnn_prepass_{'local' if local else 'shared'}",
                "u8_1x1_cnn", _build_u8_1x1_cnn, _CFG_CNN, 205,
                _mock_uri(_CFG_CNN, 64, local), 1, 0,
            )
            add_run(
                f"asym_1x1_cnn_prepass_{'local' if local else 'shared'}",
                "asym_1x1_cnn", _build_asym_1x1_cnn, _CFG_CNN, 206,
                _mock_uri(_CFG_CNN, 64, local), 1, 0,
            )
        # GEMM M=4 K=20 IM2COL_NEEDED padded scratch.
        for local in (False, True):
            add_run(
                f"gemm_m4_k20_prepass_{'local' if local else 'shared'}",
                "gemm_m4_k20", _build_gemm_m4_k20, _CFG_CORE, 207,
                _mock_uri(_CFG_CORE, 64, local), 1, 0,
            )
        # Grouped CONV2D per-group dense scratch materialization + full-range sync.
        for local in (False, True):
            add_run(
                f"grouped_conv3x3_core_{'local' if local else 'shared'}",
                "grouped_conv3x3_core", _build_grouped_conv3x3_core, _CFG_CORE, 208,
                _mock_uri(_CFG_CORE, 64, local), 1, 0,
            )
            add_run(
                f"grouped_u8_1x1_cnn_{'local' if local else 'shared'}",
                "grouped_u8_1x1_cnn", _build_grouped_u8_1x1_cnn, _CFG_CNN, 209,
                _mock_uri(_CFG_CNN, 64, local), 1, 0,
            )
            add_run(
                f"grouped_asym_1x1_cnn_{'local' if local else 'shared'}",
                "grouped_asym_1x1_cnn", _build_grouped_asym_1x1_cnn, _CFG_CNN, 210,
                _mock_uri(_CFG_CNN, 64, local), 1, 0,
            )
            add_run(
                f"grouped_chain_2x3x3_core_{'local' if local else 'shared'}",
                "grouped_chain_2x3x3_core", _build_grouped_chain_2x3x3_core,
                _CFG_CORE, 211, _mock_uri(_CFG_CORE, 64, local), 1, 0,
            )
        lines.append("LAYOUT grouped_scratch_helpers")
        pass_layout_tags = ["grouped_scratch_helpers"]
        # Direct-IO caller BO views (shared and local).
        for local in (False, True):
            add_direct(
                f"conv3x3_core_direct_bo_{'local' if local else 'shared'}",
                "conv3x3_relu_core", _build_conv3x3_relu_core, _CFG_CORE, 201,
                _mock_uri(_CFG_CORE, 64, local), 1,
            )
        # Invalid combo: IM2COL_NEEDED | SPATIAL_IM2COL must reject deterministically.
        pkg, *_ = fixture(
            "conv3x3_relu_core", _build_conv3x3_relu_core, _CFG_CORE, 201
        )
        bad_pkg = _mutate_first_op_flags(
            pkg.read_bytes(), add_flag=int(LayerFlags.SPATIAL_IM2COL)
        )
        bad_path = _WORK_DIR / "runtime_mock" / "fixtures" / "conv3x3_relu_core" / "bad_pkg.bin"
        bad_path.write_bytes(bad_pkg)
        lines.append(
            f"REJECT {_mock_uri(_CFG_CORE, 64, False)} {bad_path} 1 "
            f"{int(ps.LP_ERR_BAD_PLAN)} conv3x3_im2col_spatial_invalid"
        )
        pass_reject_tags.append("conv3x3_im2col_spatial_invalid")

        manifest_path = _WORK_DIR / "runtime_mock" / "manifest.txt"
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(probe), str(manifest_path)],
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"HW IM2COL prepass probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"PASS total={len(lines)}", proc.stdout)
        for tag in pass_run_tags:
            self.assertIn(f"PASS RUN tag={tag}", proc.stdout)
        for tag in pass_direct_tags:
            self.assertIn(
                f"INFO DIRECT tag={tag} in_copy=0 out_copy=0 direct_in=1 direct_out=1",
                proc.stdout,
            )
            self.assertIn(f"PASS DIRECT tag={tag}", proc.stdout)
        for tag in pass_reject_tags:
            self.assertIn(f"PASS REJECT tag={tag}", proc.stdout)
        for tag in pass_layout_tags:
            self.assertIn(f"PASS LAYOUT tag={tag}", proc.stdout)
        self.assertIn("PASS REJECT tag=conv3x3_im2col_spatial_invalid rc=-27", proc.stdout)

    def test_02_grouped_plan_scratch_contract_and_bounds(self) -> None:
        cases = (
            ("grouped_conv3x3_core", _build_grouped_conv3x3_core, _CFG_CORE, 2),
            ("grouped_u8_1x1_cnn", _build_grouped_u8_1x1_cnn, _CFG_CNN, 2),
            ("grouped_asym_1x1_cnn", _build_grouped_asym_1x1_cnn, _CFG_CNN, 2),
        )
        for name, build, cfg, exp_groups in cases:
            with self.subTest(case=name):
                comp = compile_onnx_to_package(build(), hw_config=cfg)
                desc = comp.lowered.layer_descs[0]
                self.assertEqual(int(desc.aux_u16), exp_groups)
                self.assertTrue(int(desc.flags) & int(LayerFlags.IM2COL_NEEDED))
                stride = int(desc.m_padded) * int(desc.k_padded)
                total = exp_groups * stride
                self.assertGreater(stride, 0)
                self.assertGreaterEqual(
                    int(comp.parsed.buffers[4].size),
                    int(desc.in2_arena_off) + total,
                )
                in_base_offsets = {
                    int(r.bo_byte_offset)
                    for r in comp.parsed.relocs
                    if int(r.bo_slot) == 4 and int(r.template_byte_offset) % 64 == 4
                }
                for g in range(exp_groups):
                    self.assertIn(int(desc.in2_arena_off) + g * stride, in_base_offsets)


if __name__ == "__main__":
    unittest.main()
