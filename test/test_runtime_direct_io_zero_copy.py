#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 6 P6-DIRECT-IO zero-copy runtime direct-IO verification.

Exercises the runner's true direct-IO slot binding path with caller BOs:
  * direct contiguous RAW caller BO input/output => runner staging copy
    passes == 0 and copy bytes == 0 (measured via internal runner
    instrumentation counters) with 0-ULP outputs;
  * sync, async submit/wait, async poll/finish, BO subviews (`bo_offset`
    modeled through `litenpu_bo_subview`), shared DRAM (`device_local=0`)
    and discrete/local device memory (`device_local=1`);
  * session view pass-through with BO-backed input/output views and
    session batch (direct BO views, 0-ULP, 0 copy passes/bytes);
  * fallback paths (plain data pointers, aliased input/output caller BO,
    padded-row output requiring canonicalization) still copy and remain
    0-ULP with output guard bytes untouched.

All artifacts are written under the configured relative build directory.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import unittest

import numpy as np

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from test.harness import OnnxQDQGraphBuilder
from test.test_runtime_direct_io import _compile_probe


WORK_ROOT = get_build_dir("refactor", "P6", "DIRECT_IO", "test_artifacts")
FIXTURE_ROOT = WORK_ROOT / "fixtures"

_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_exec_core.h"
#include "litenpu_runtime.h"
#include "litenpu_runner.h"

#define P_OK                0
#define P_ONE               1u
#define P_TWO               2u
#define P_ZERO              0u
#define P_SENTINEL          0xA5u
#define P_MOCK_SHARED       "mock://?features=0xf&onchip_kb=0"
#define P_MOCK_LOCAL        "mock://?features=0xf&onchip_kb=0&device_local=1"
#define P_BO_PARENT_BYTES   256u
#define P_SUB_OFFSET        64u

#define P_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return 1; \
        } \
    } while (0)

static uint8_t *p_read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long  sz;
    uint8_t *buf;

    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) {
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void p_guard_fill(uint8_t *buf, size_t len, uint8_t val)
{
    memset(buf, (int)val, len);
}

static int p_all_val(const uint8_t *buf, size_t len, uint8_t val)
{
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (buf[i] != val) {
            return 0;
        }
    }
    return 1;
}

typedef struct {
    litenpu_device_t *dev;
    litenpu_model_t  *model;
    litenpu_runner_t *runner;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
} p_ctx_t;

static int p_open_ctx(const char *uri, const uint8_t *pkg, size_t pkg_len,
                      p_ctx_t *c)
{
    litenpu_model_cfg_t mcfg;
    litenpu_runner_cfg_t rcfg;
    int rc;

    memset(c, 0, sizeof(*c));
    rc = litenpu_open_uri(uri, NULL, &c->dev);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(c->dev, pkg, pkg_len, &mcfg, &c->model);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_runner_cfg_init_default(&rcfg);
    rc = litenpu_runner_create_from_model(c->dev, c->model, &rcfg, &c->runner);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_runner_get_input_info(c->runner, 0u, &c->in_info);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return litenpu_runner_get_output_info(c->runner, 0u, &c->out_info);
}

static void p_close_ctx(p_ctx_t *c)
{
    if (c->runner != NULL) {
        litenpu_runner_destroy(c->runner);
        c->runner = NULL;
    }
    if (c->model != NULL) {
        litenpu_model_destroy(c->model);
        c->model = NULL;
    }
    if (c->dev != NULL) {
        litenpu_close(c->dev);
        c->dev = NULL;
    }
}

static void p_print_metrics(const char *tag, const litenpu_runner_io_copy_stats_t *s)
{
    printf("METRIC %s in_passes=%llu in_bytes=%llu out_passes=%llu out_bytes=%llu "
           "direct_in=%llu direct_out=%llu\n",
           tag,
           (unsigned long long)s->input_copy_pass_count,
           (unsigned long long)s->input_copy_bytes,
           (unsigned long long)s->output_copy_pass_count,
           (unsigned long long)s->output_copy_bytes,
           (unsigned long long)s->direct_input_binding_count,
           (unsigned long long)s->direct_output_binding_count);
}

static void p_make_view(litenpu_tensor_view_t *v,
                        const litenpu_io_info_t *info,
                        litenpu_bo_t *bo,
                        void *data)
{
    uint32_t i;
    litenpu_tensor_view_init(v);
    v->data      = data;
    v->phys_addr = (bo != NULL) ? bo->dev_addr : LITENPU_DEV_ADDR_INVALID;
    v->bo        = bo;
    v->bo_offset = 0ULL;
    v->dtype     = info->dtype;
    v->layout    = info->layout;
    v->ndim      = info->ndim;
    for (i = 0u; i < info->ndim && i < LITENPU_TENSOR_MAX_DIMS; ++i) {
        v->shape[i] = (int64_t)info->shape[i];
    }
}

static int p_run_case(const char *uri, const char *tag,
                      const uint8_t *pkg, size_t pkg_len,
                      const uint8_t *in_buf, size_t in_len,
                      const uint8_t *exp_buf, size_t exp_len)
{
    p_ctx_t c;
    litenpu_bo_t *pin = NULL, *pout = NULL, *isub = NULL, *osub = NULL;
    litenpu_bo_t *alias_bo = NULL;
    litenpu_runner_in_t in_d;
    litenpu_runner_out_t out_d;
    litenpu_runner_async_t req;
    litenpu_runner_io_copy_stats_t cs;
    litenpu_run_stats_t st;
    uint8_t *in_host, *out_host;
    int rc;

    P_CHECK(p_open_ctx(uri, pkg, pkg_len, &c) == LITENPU_OK, "open ctx");
    P_CHECK(c.in_info.byte_size == (uint32_t)in_len &&
            c.out_info.byte_size == (uint32_t)exp_len, "fixture sizes");

    P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_INPUT, P_BO_PARENT_BYTES, &pin) ==
            LITENPU_OK && pin != NULL, "alloc in parent BO");
    P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_OUTPUT, P_BO_PARENT_BYTES, &pout) ==
            LITENPU_OK && pout != NULL, "alloc out parent BO");
    P_CHECK(litenpu_bo_subview(c.dev, pin, P_SUB_OFFSET, in_len, &isub) ==
            LITENPU_OK && isub != NULL, "in subview");
    P_CHECK(litenpu_bo_subview(c.dev, pout, P_SUB_OFFSET, exp_len, &osub) ==
            LITENPU_OK && osub != NULL, "out subview");

    in_host  = (uint8_t *)litenpu_bo_host_ptr(isub);
    out_host = (uint8_t *)litenpu_bo_host_ptr(osub);
    P_CHECK(in_host != NULL && out_host != NULL, "subview host ptrs");
    memcpy(in_host, in_buf, in_len);
    p_guard_fill((uint8_t *)litenpu_bo_host_ptr(pout),
                 P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);

    memset(&in_d, 0, sizeof(in_d));
    memset(&out_d, 0, sizeof(out_d));
    in_d.data      = in_host;
    in_d.byte_size = (uint32_t)in_len;
    in_d.bo_opt    = isub;
    out_d.data      = out_host;
    out_d.byte_size = (uint32_t)exp_len;
    out_d.bo_opt    = osub;

    /* Sync direct BO (subview, output arena offset canonicalized). */
    litenpu_runner_reset_io_copy_stats(c.runner);
    memset(&st, 0, sizeof(st));
    rc = litenpu_runner_run_multi(c.runner, &in_d, 1u, &out_d, 1u, &st);
    litenpu_runner_get_io_copy_stats(c.runner, &cs);
    p_print_metrics(tag, &cs);
    P_CHECK(rc == LITENPU_OK, "sync direct rc");
    P_CHECK(memcmp(out_host, exp_buf, exp_len) == 0, "sync direct 0-ULP");
    P_CHECK(cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
            cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL,
            "sync direct zero copy metrics");
    P_CHECK(cs.direct_input_binding_count == 1ULL &&
            cs.direct_output_binding_count == 1ULL,
            "sync direct binding counters");
    P_CHECK(p_all_val((uint8_t *)litenpu_bo_host_ptr(pout), P_SUB_OFFSET,
                      (uint8_t)P_SENTINEL), "sync out prefix guard");
    P_CHECK(p_all_val(out_host + exp_len,
                      P_BO_PARENT_BYTES - P_SUB_OFFSET - exp_len,
                      (uint8_t)P_SENTINEL), "sync out suffix guard");

    /* Async submit/wait direct BO. */
    p_guard_fill((uint8_t *)litenpu_bo_host_ptr(pout),
                 P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
    litenpu_runner_reset_io_copy_stats(c.runner);
    memset(&req, 0, sizeof(req));
    rc = litenpu_runner_submit_async(c.runner, 0u, &in_d, 1u,
                                     &out_d, 1u, 0u, &req);
    if (rc == LITENPU_OK) {
        rc = litenpu_runner_wait_async(c.runner, &req, &st);
    }
    litenpu_runner_get_io_copy_stats(c.runner, &cs);
    P_CHECK(rc == LITENPU_OK, "async direct rc");
    P_CHECK(memcmp(out_host, exp_buf, exp_len) == 0, "async direct 0-ULP");
    P_CHECK(cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
            cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL,
            "async direct zero copy");
    P_CHECK(cs.direct_input_binding_count == 1ULL &&
            cs.direct_output_binding_count == 1ULL,
            "async direct binding counters");

    /* Async poll/finish path direct BO. */
    p_guard_fill((uint8_t *)litenpu_bo_host_ptr(pout),
                 P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
    litenpu_runner_reset_io_copy_stats(c.runner);
    memset(&req, 0, sizeof(req));
    rc = litenpu_runner_submit_async(c.runner, 0u, &in_d, 1u,
                                     &out_d, 1u, 0u, &req);
    if (rc == LITENPU_OK) {
        rc = litenpu_runner_poll_async(c.runner, &req);
        if (rc == LITENPU_POLL_DONE) {
            rc = litenpu_runner_finish_async(c.runner, &req, 0ULL, 0ULL, &st);
        }
    }
    litenpu_runner_get_io_copy_stats(c.runner, &cs);
    P_CHECK(rc == LITENPU_OK, "poll/finish direct rc");
    P_CHECK(memcmp(out_host, exp_buf, exp_len) == 0, "poll/finish direct 0-ULP");
    P_CHECK(cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
            cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL,
            "poll/finish direct zero copy");
    P_CHECK(litenpu_bo_pin_count(isub) == 0u && litenpu_bo_pin_count(osub) == 0u &&
            litenpu_bo_pin_count(pin) == 0u && litenpu_bo_pin_count(pout) == 0u,
            "direct IO BO pins released");

    /* Fallback data-pointer path still copies and remains 0-ULP. */
    p_guard_fill(out_host, exp_len, (uint8_t)P_SENTINEL);
    memset(&out_d, 0, sizeof(out_d));
    out_d.data      = out_host;
    out_d.byte_size = (uint32_t)exp_len;
    out_d.bo_opt    = NULL;
    in_d.bo_opt     = NULL;
    litenpu_runner_reset_io_copy_stats(c.runner);
    rc = litenpu_runner_run_multi(c.runner, &in_d, 1u, &out_d, 1u, &st);
    litenpu_runner_get_io_copy_stats(c.runner, &cs);
    P_CHECK(rc == LITENPU_OK, "data fallback rc");
    P_CHECK(memcmp(out_host, exp_buf, exp_len) == 0, "data fallback 0-ULP");
    P_CHECK(cs.input_copy_pass_count == 1ULL && cs.input_copy_bytes == (uint64_t)in_len &&
            cs.output_copy_pass_count == 1ULL && cs.output_copy_bytes == (uint64_t)exp_len,
            "data fallback copy metrics");
    P_CHECK(cs.direct_input_binding_count == 0ULL &&
            cs.direct_output_binding_count == 0ULL,
            "data fallback direct counters");

    /* Aliased input/output caller BO: overlap disables direct and copies. */
    P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_RAW, P_BO_PARENT_BYTES, &alias_bo) ==
            LITENPU_OK && alias_bo != NULL, "alloc alias BO");
    in_host = (uint8_t *)litenpu_bo_host_ptr(alias_bo);
    memcpy(in_host, in_buf, in_len);
    memset(&in_d, 0, sizeof(in_d));
    memset(&out_d, 0, sizeof(out_d));
    in_d.data = in_host;
    in_d.byte_size = (uint32_t)in_len;
    in_d.bo_opt = alias_bo;
    out_d.data = in_host;
    out_d.byte_size = (uint32_t)exp_len;
    out_d.bo_opt = alias_bo;
    litenpu_runner_reset_io_copy_stats(c.runner);
    rc = litenpu_runner_run_multi(c.runner, &in_d, 1u, &out_d, 1u, &st);
    litenpu_runner_get_io_copy_stats(c.runner, &cs);
    P_CHECK(rc == LITENPU_OK, "alias fallback rc");
    P_CHECK(memcmp(in_host, exp_buf, exp_len) == 0, "alias fallback 0-ULP");
    P_CHECK(cs.input_copy_pass_count == 1ULL && cs.input_copy_bytes == (uint64_t)in_len &&
            cs.output_copy_pass_count == 1ULL && cs.output_copy_bytes == (uint64_t)exp_len &&
            cs.direct_input_binding_count == 0ULL &&
            cs.direct_output_binding_count == 0ULL,
            "alias fallback copies");
    P_CHECK(litenpu_bo_free(c.dev, alias_bo) == LITENPU_OK, "free alias BO");

    /* Session direct BO views (sync + async) zero copy. */
    {
        litenpu_session_t *sess = NULL;
        litenpu_session_cfg_t scfg;
        litenpu_tensor_view_t iv, ov;
        litenpu_async_handle_t ah;
        litenpu_bo_t *s_in = NULL, *s_out = NULL;
        uint8_t *sih, *soh;

        P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_INPUT, P_BO_PARENT_BYTES, &s_in) ==
                LITENPU_OK && s_in != NULL, "session in BO");
        P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_OUTPUT, P_BO_PARENT_BYTES, &s_out) ==
                LITENPU_OK && s_out != NULL, "session out BO");
        sih = (uint8_t *)litenpu_bo_host_ptr(s_in);
        soh = (uint8_t *)litenpu_bo_host_ptr(s_out);
        memcpy(sih, in_buf, in_len);
        p_guard_fill(soh, P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
        litenpu_session_cfg_init_default(&scfg);
        P_CHECK(litenpu_session_create(c.model, &scfg, &sess) == LITENPU_OK &&
                sess != NULL, "session create");
        litenpu_runner_t *sess_runner = litenpu_exec_core_runner(
            litenpu_exec_session_core(sess));
        P_CHECK(sess_runner != NULL, "session runner accessor");
        p_make_view(&iv, &c.in_info, s_in, sih);
        p_make_view(&ov, &c.out_info, s_out, soh);

        litenpu_runner_reset_io_copy_stats(sess_runner);
        memset(&st, 0, sizeof(st));
        rc = litenpu_session_run(sess, &iv, 1u, &ov, 1u, &st);
        litenpu_runner_get_io_copy_stats(sess_runner, &cs);
        P_CHECK(rc == LITENPU_OK, "session sync direct rc");
        P_CHECK(memcmp(soh, exp_buf, exp_len) == 0, "session sync direct 0-ULP");
        P_CHECK(p_all_val(soh + exp_len, P_BO_PARENT_BYTES - exp_len,
                          (uint8_t)P_SENTINEL), "session sync guard");
        P_CHECK(cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
                cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL &&
                cs.direct_input_binding_count == 1ULL &&
                cs.direct_output_binding_count == 1ULL,
                "session sync direct zero copy");

        p_guard_fill(soh, P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
        litenpu_runner_reset_io_copy_stats(sess_runner);
        memset(&ah, 0, sizeof(ah));
        rc = litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah);
        if (rc == LITENPU_OK) {
            rc = litenpu_session_wait(sess, ah, 5000u, &st);
        }
        litenpu_runner_get_io_copy_stats(sess_runner, &cs);
        P_CHECK(rc == LITENPU_OK, "session async direct rc");
        P_CHECK(memcmp(soh, exp_buf, exp_len) == 0, "session async direct 0-ULP");
        P_CHECK(cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
                cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL,
                "session async direct zero copy");

        /* Session batch with direct BO views and two distinct outputs. */
        {
            litenpu_bo_t *s_out_b = NULL;
            uint8_t *soh_b;
            litenpu_tensor_view_t ov_b;
            litenpu_batch_item_t items[2];
            P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_OUTPUT, P_BO_PARENT_BYTES,
                                     &s_out_b) == LITENPU_OK && s_out_b != NULL,
                    "session out BO B");
            soh_b = (uint8_t *)litenpu_bo_host_ptr(s_out_b);
            p_guard_fill(soh, P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
            p_guard_fill(soh_b, P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
            p_make_view(&ov, &c.out_info, s_out, soh);
            p_make_view(&ov_b, &c.out_info, s_out_b, soh_b);
            memset(items, 0, sizeof(items));
            items[0].inputs = &iv;
            items[0].num_in = 1u;
            items[0].outputs = &ov;
            items[0].num_out = 1u;
            items[1].inputs = &iv;
            items[1].num_in = 1u;
            items[1].outputs = &ov_b;
            items[1].num_out = 1u;
            litenpu_runner_reset_io_copy_stats(sess_runner);
            memset(&st, 0, sizeof(st));
            rc = litenpu_session_run_batch(sess, items, 2u, 0u, &st);
            litenpu_runner_get_io_copy_stats(sess_runner, &cs);
            P_CHECK(rc == LITENPU_OK, "session batch direct rc");
            P_CHECK(memcmp(soh, exp_buf, exp_len) == 0 &&
                    memcmp(soh_b, exp_buf, exp_len) == 0,
                    "session batch direct 0-ULP");
            P_CHECK(cs.input_copy_pass_count == 0ULL && cs.input_copy_bytes == 0ULL &&
                    cs.output_copy_pass_count == 0ULL && cs.output_copy_bytes == 0ULL,
                    "session batch direct zero copy");
            P_CHECK(cs.direct_input_binding_count == 2ULL &&
                    cs.direct_output_binding_count == 2ULL,
                    "session batch direct binding counters");
            P_CHECK(litenpu_bo_free(c.dev, s_out_b) == LITENPU_OK,
                    "free session out BO B");
        }
        litenpu_session_destroy(sess);
        P_CHECK(litenpu_bo_free(c.dev, s_in) == LITENPU_OK &&
                litenpu_bo_free(c.dev, s_out) == LITENPU_OK, "free session BOs");
    }

    P_CHECK(litenpu_bo_free(c.dev, isub) == LITENPU_OK &&
            litenpu_bo_free(c.dev, osub) == LITENPU_OK, "free subviews");
    P_CHECK(litenpu_bo_free(c.dev, pin) == LITENPU_OK &&
            litenpu_bo_free(c.dev, pout) == LITENPU_OK, "free parents");
    p_close_ctx(&c);
    return P_OK;
}

static uint32_t p_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int p_check_token_override_binding(const uint8_t *pkg, size_t pkg_len)
{
    p_ctx_t c;
    litenpu_rt_model_t *rt;
    const lp_loaded_package_t *loaded;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t *ws = NULL;
    litenpu_rt_slot_overrides_t ov;
    litenpu_io_info_t out_info;
    lp_slot_binding_t sb;
    litenpu_binding_table_t bt;
    litenpu_bo_t ovbo;
    uint8_t *base_t = NULL, *ov_t = NULL;
    uint32_t tsize, tlen, i;
    uint64_t token;
    uint64_t off;
    int rc;

    P_CHECK(p_open_ctx(P_MOCK_SHARED, pkg, pkg_len, &c) == LITENPU_OK,
            "open token override ctx");
    rt = litenpu_model_get_rt_model(c.model);
    P_CHECK(rt != NULL, "token override rt model");
    loaded = litenpu_rt_model_get_loaded(rt);
    P_CHECK(loaded != NULL, "token override loaded view");
    rc = litenpu_rt_model_get_output_info(rt, 0u, &out_info);
    P_CHECK(rc == LITENPU_OK && out_info.arena_offset != 0u,
            "fixture needs nonzero output arena_offset");

    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.allow_onchip_ddr_fallback = true;
    rc = litenpu_rt_workspace_create(c.dev, rt, &wcfg, &ws);
    P_CHECK(rc == LITENPU_OK && ws != NULL, "token override workspace");

    /* Simulate a backend-encoded `(handle << 36) | subview_offset` BO token. */
    token = (0x12ULL << 36) | 0x40ULL;
    memset(&ovbo, 0, sizeof(ovbo));
    ovbo.in_use     = 1u;
    ovbo.generation = 1u;
    ovbo.ref_count  = 1u;
    ovbo.space_id   = (uint8_t)LITENPU_SPACE_OUTPUT;
    ovbo.partition  = (uint8_t)LITENPU_BO_OUTPUT;
    ovbo.dev_addr   = token;
    ovbo.size_bytes = (uint64_t)out_info.byte_size;
    ovbo.alloc_bytes = ovbo.size_bytes;

    off = (uint64_t)out_info.arena_offset;
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[5]     = &ovbo;
    ov.slot_offsets[5] = off;
    ov.no_pin_mask     = (1u << 5u);

    memset(&sb, 0, sizeof(sb));
    rc = litenpu_rt_workspace_get_slot_binding_ex(rt, ws, 5u, &ov, &sb);
    P_CHECK(rc == LITENPU_OK, "token override slot binding rc");
    P_CHECK(sb.valid == 1u &&
            sb.space_id == (uint8_t)LITENPU_SPACE_OUTPUT &&
            sb.base_addr64 == token &&
            sb.window_offset == 0ULL &&
            sb.reloc_bias == -(int64_t)off,
            "token override preserves encoded base and applies signed bias");

    memset(&bt, 0, sizeof(bt));
    rc = litenpu_rt_workspace_build_binding_table_ex(rt, ws, &ov, &bt);
    P_CHECK(rc == LITENPU_OK, "token override binding table rc");
    P_CHECK((bt.valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_OUTPUT)) != 0u &&
            bt.base_addrs[LITENPU_SPACE_OUTPUT] == token,
            "token override binding table preserves encoded base");

    tsize = loaded->templates_bytes;
    P_CHECK(tsize > 0u && loaded->reloc_count > 0u,
            "token override fixture templates/relocs");
    base_t = (uint8_t *)malloc((size_t)tsize);
    ov_t   = (uint8_t *)malloc((size_t)tsize);
    P_CHECK(base_t != NULL && ov_t != NULL, "token override template buffers");
    tlen = tsize;
    rc = litenpu_rt_workspace_prepare_templates(rt, ws, base_t, &tlen);
    P_CHECK(rc == LITENPU_OK && tlen == tsize, "token override baseline templates");
    tlen = tsize;
    rc = litenpu_rt_workspace_prepare_templates_ex(rt, ws, &ov, ov_t, &tlen);
    P_CHECK(rc == LITENPU_OK && tlen == tsize, "token override templates");
    {
        uint32_t found = 0u;
        for (i = 0u; i < loaded->reloc_count; ++i) {
            lp_reloc_t rel;
            int rrc;
            uint32_t base_val;
            uint32_t ov_val;

            memset(&rel, 0, sizeof(rel));
            rrc = lp_load_read_reloc(loaded, i, &rel);
            P_CHECK(rrc == LITENPU_OK, "token override read reloc");
            if (rel.width != 32u || rel.bo_slot != 5u) {
                continue;
            }
            P_CHECK(rel.kind == 1u && (uint64_t)rel.bo_byte_offset >= off,
                    "token override output reloc shape");
            base_val = p_rd32(base_t + rel.template_byte_offset);
            ov_val   = p_rd32(ov_t + rel.template_byte_offset);
            P_CHECK(base_val == (uint32_t)rel.bo_byte_offset,
                    "token override baseline output offset");
            P_CHECK(ov_val == (uint32_t)((uint64_t)rel.bo_byte_offset - off),
                    "token override rebases descriptor offset by slot offset");
            found += 1u;
        }
        P_CHECK(found > 0u, "token override found output relocs");
    }

    /* Rebased offset underflow must fail deterministically, not wrap. */
    ov.slot_offsets[5] = off + 0x100ULL;
    tlen = tsize;
    rc = litenpu_rt_workspace_prepare_templates_ex(rt, ws, &ov, ov_t, &tlen);
    P_CHECK(rc == LITENPU_ERR_BAD_PACKAGE,
            "token override negative rebase rejected");

    free(base_t);
    free(ov_t);
    litenpu_rt_workspace_destroy(ws);
    p_close_ctx(&c);
    return P_OK;
}

static int p_run_padded_fallback(const uint8_t *pkg, size_t pkg_len,
                                 const uint8_t *in_buf, size_t in_len,
                                 const uint8_t *exp_buf, size_t exp_len)
{
    p_ctx_t c;
    litenpu_bo_t *in_bo = NULL, *out_bo = NULL;
    litenpu_runner_in_t in_d;
    litenpu_runner_out_t out_d;
    litenpu_runner_io_copy_stats_t cs;
    litenpu_run_stats_t st;
    uint8_t *ih, *oh;
    int rc;

    P_CHECK(p_open_ctx(P_MOCK_SHARED, pkg, pkg_len, &c) == LITENPU_OK,
            "open padded ctx");
    P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_INPUT, P_BO_PARENT_BYTES, &in_bo) ==
            LITENPU_OK && in_bo != NULL, "alloc padded in BO");
    P_CHECK(litenpu_bo_alloc(c.dev, LITENPU_BO_OUTPUT, P_BO_PARENT_BYTES, &out_bo) ==
            LITENPU_OK && out_bo != NULL, "alloc padded out BO");
    ih = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    oh = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    memcpy(ih, in_buf, in_len);
    p_guard_fill(oh, P_BO_PARENT_BYTES, (uint8_t)P_SENTINEL);
    memset(&in_d, 0, sizeof(in_d));
    memset(&out_d, 0, sizeof(out_d));
    in_d.data = ih;
    in_d.byte_size = (uint32_t)in_len;
    in_d.bo_opt = in_bo;
    out_d.data = oh;
    out_d.byte_size = (uint32_t)exp_len;
    out_d.bo_opt = out_bo;
    litenpu_runner_reset_io_copy_stats(c.runner);
    rc = litenpu_runner_run_multi(c.runner, &in_d, 1u, &out_d, 1u, &st);
    litenpu_runner_get_io_copy_stats(c.runner, &cs);
    p_print_metrics("padded_fallback", &cs);
    P_CHECK(rc == LITENPU_OK, "padded fallback rc");
    P_CHECK(memcmp(oh, exp_buf, exp_len) == 0, "padded fallback 0-ULP");
    P_CHECK(cs.input_copy_pass_count == 0ULL && cs.direct_input_binding_count == 1ULL,
            "padded fallback direct input");
    P_CHECK(cs.output_copy_pass_count == 1ULL &&
            cs.output_copy_bytes == (uint64_t)exp_len &&
            cs.direct_output_binding_count == 0ULL,
            "padded fallback output copy");
    P_CHECK(p_all_val(oh + exp_len, P_BO_PARENT_BYTES - exp_len,
                      (uint8_t)P_SENTINEL), "padded fallback guard");
    P_CHECK(litenpu_bo_free(c.dev, in_bo) == LITENPU_OK &&
            litenpu_bo_free(c.dev, out_bo) == LITENPU_OK, "free padded BOs");
    p_close_ctx(&c);
    return P_OK;
}

int main(int argc, char **argv)
{
    uint8_t *dpkg, *din, *dexp, *ppkg, *pin, *pexp, *spkg;
    size_t dpn, din_n, dexp_n, ppn, pin_n, pexp_n, spn;
    int rc;

    if (argc != 8) {
        return 2;
    }
    dpkg = p_read_file(argv[1], &dpn);
    din  = p_read_file(argv[2], &din_n);
    dexp = p_read_file(argv[3], &dexp_n);
    ppkg = p_read_file(argv[4], &ppn);
    pin  = p_read_file(argv[5], &pin_n);
    pexp = p_read_file(argv[6], &pexp_n);
    spkg = p_read_file(argv[7], &spn);
    if (dpkg == NULL || din == NULL || dexp == NULL ||
        ppkg == NULL || pin == NULL || pexp == NULL || spkg == NULL) {
        return 3;
    }
    rc = p_run_case(P_MOCK_SHARED, "direct_shared",
                    dpkg, dpn, din, din_n, dexp, dexp_n);
    P_CHECK(rc == P_OK, "shared case");
    rc = p_run_case(P_MOCK_LOCAL, "direct_device_local",
                    dpkg, dpn, din, din_n, dexp, dexp_n);
    P_CHECK(rc == P_OK, "device_local case");
    rc = p_run_case(P_MOCK_SHARED, "opsb_direct_shared",
                    spkg, spn, din, din_n, dexp, dexp_n);
    P_CHECK(rc == P_OK, "op_set_base direct shared case");
    rc = p_run_padded_fallback(ppkg, ppn, pin, pin_n, pexp, pexp_n);
    P_CHECK(rc == P_OK, "padded fallback case");
    rc = p_check_token_override_binding(dpkg, dpn);
    P_CHECK(rc == P_OK, "token override binding case");
    printf("DIRECT_IO_ZERO_COPY_OK\n");
    free(dpkg);
    free(din);
    free(dexp);
    free(ppkg);
    free(pin);
    free(pexp);
    free(spkg);
    return 0;
}
"""


def _compile_fixture(
    root: Path,
    model,
    hw: HardwareConfig,
    in_arr,
    seed: int,
    *,
    binding_mode: str = "base_reg",
):
    root.mkdir(parents=True, exist_ok=True)
    comp = compile_onnx_to_package(model, hw_config=hw, binding_mode=binding_mode)
    exp = np.asarray(
        GoldenTileEmulator(comp.pkg_bytes, hw_config=hw).run(in_arr)
    ).reshape(-1).astype(np.int8)
    pkg_p = root / "pkg.bin"
    in_p = root / "in.bin"
    exp_p = root / "exp.bin"
    pkg_p.write_bytes(comp.pkg_bytes)
    in_p.write_bytes(in_arr.tobytes())
    exp_p.write_bytes(exp.tobytes())
    return pkg_p, in_p, exp_p


def _write_fixtures(root: Path):
    cfg = HardwareConfig(features=HWFeature.FULL)
    rng = np.random.default_rng(20261216)
    b = OnnxQDQGraphBuilder("p6_direct_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    in_arr = rng.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
    direct = _compile_fixture(root / "direct", m, cfg, in_arr, 1)
    direct_sb = _compile_fixture(
        root / "direct_sb", m, cfg, in_arr, 1, binding_mode="op_set_base"
    )
    if direct_sb[2].read_bytes() != direct[2].read_bytes():
        raise AssertionError("op_set_base reference output diverged from base_reg fixture")

    rng2 = np.random.default_rng(20261217)
    b2 = OnnxQDQGraphBuilder("p6_direct_padded_out", act_dtype=DType.INT8)
    x2 = b2.qdq("X", "in", 0.03, 0)
    y2 = b2.linear(rng2, x2, "fc", 16, 10, act="relu")
    m2 = b2.finalize("X", (1, 2, 16), y2, (1, 2, 10))
    in2 = rng2.integers(-128, 127, size=32, dtype=np.int16).astype(np.int8)
    padded = _compile_fixture(root / "padded", m2, cfg, in2, 2)
    return direct, direct_sb, padded


class TestRuntimeDirectIoZeroCopy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        (WORK_ROOT / "probe").mkdir(parents=True, exist_ok=True)
        cls.direct, cls.direct_sb, cls.padded = _write_fixtures(FIXTURE_ROOT)
        cls.probe = _compile_probe(WORK_ROOT / "probe", _PROBE_C)

    def _run_probe(self):
        proc = subprocess.run(
            [
                str(self.probe),
                str(self.direct[0]),
                str(self.direct[1]),
                str(self.direct[2]),
                str(self.padded[0]),
                str(self.padded[1]),
                str(self.padded[2]),
                str(self.direct_sb[0]),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env=get_tool_env(include_vivado=False),
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"probe failed\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("DIRECT_IO_ZERO_COPY_OK", proc.stdout)
        return proc

    def _metrics(self, stdout: str) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for line in stdout.splitlines():
            if not line.startswith("METRIC "):
                continue
            tokens = line.split()
            tag = tokens[1]
            vals = {}
            for tok in tokens[2:]:
                k, _, v = tok.partition("=")
                vals[k] = int(v)
            out[tag] = vals
        return out

    def test_01_direct_io_zero_copy_metrics_and_fallbacks(self) -> None:
        proc = self._run_probe()
        metrics = self._metrics(proc.stdout)
        # Direct-IO 0-copy path: both shared DRAM and device-local memory,
        # including width-64 OP_SET_BASE + width-32 TILE plans with a non-zero
        # output arena offset (rebased exactly once).
        for tag in ("direct_shared", "direct_device_local", "opsb_direct_shared"):
            m = metrics[tag]
            self.assertEqual(m["in_passes"], 0, msg=(tag, m))
            self.assertEqual(m["in_bytes"], 0, msg=(tag, m))
            self.assertEqual(m["out_passes"], 0, msg=(tag, m))
            self.assertEqual(m["out_bytes"], 0, msg=(tag, m))
        # Padded-row output requires canonicalization: input direct, output staged copy.
        pm = metrics["padded_fallback"]
        self.assertEqual(pm["in_passes"], 0, msg=pm)
        self.assertEqual(pm["in_bytes"], 0, msg=pm)
        self.assertEqual(pm["direct_in"], 1, msg=pm)
        self.assertEqual(pm["out_passes"], 1, msg=pm)
        self.assertEqual(pm["out_bytes"], 20, msg=pm)
        self.assertEqual(pm["direct_out"], 0, msg=pm)


if __name__ == "__main__":
    unittest.main()
