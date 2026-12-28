#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-25 bare-metal demo main bridge fixes: 64B stride/BO sizing, POST gate, multi-IO ranges, CRC."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from litenpu.common import get_build_dir, get_tool_env
from tools import check_layers as cl

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAIN_C = _REPO_ROOT / "demo" / "baremetal" / "main.c"
_BUILD_SH = _REPO_ROOT / "demo" / "baremetal" / "build.sh"
_SUITE_C = _REPO_ROOT / "demo" / "app_common" / "litenpu_demo_suite.c"

_STUB_CSR_H = r"""#ifndef STUB_CSR_H
#define STUB_CSR_H
#include <stdint.h>
#ifndef STUB_NO_BRIDGE
#define CSR_NPU_BRIDGE_BASE 0x82000000u
#define CSR_NPU_BRIDGE_EV_PENDING_ADDR 0x82000014u
#define CSR_NPU_BRIDGE_EV_ENABLE_ADDR 0x82000018u
#define CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR 0x8200000Cu
static inline uint32_t npu_bridge_ev_pending_read(void) { return 0u; }
static inline void npu_bridge_ev_pending_write(uint32_t v) { (void)v; }
static inline void npu_bridge_ev_enable_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_batch_size_read(void) { return 0u; }
static inline void npu_bridge_batch_size_write(uint32_t v) { (void)v; }
static inline void npu_bridge_svc_ctrl_write(uint32_t v) { (void)v; }
static inline void npu_bridge_done_seq_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_doorbell_seq_read(void) { return 0u; }
static inline void npu_bridge_doorbell_seq_write(uint32_t v) { (void)v; }
static inline void npu_bridge_in_buf_addr_write(uint32_t v) { (void)v; }
static inline void npu_bridge_out_buf_addr_write(uint32_t v) { (void)v; }
static inline void npu_bridge_doorbell_wb_addr_write(uint32_t v) { (void)v; }
static inline void npu_bridge_sample_in_bytes_write(uint32_t v) { (void)v; }
static inline void npu_bridge_sample_out_bytes_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_period_cycles_read(void) { return 0u; }
static inline uint32_t npu_bridge_batches_completed_read(void) { return 0u; }
static inline uint32_t npu_bridge_last_result_checksum_read(void) { return 0u; }
static inline uint32_t npu_bridge_last_batch_lat_cycles_read(void) { return 0u; }
#ifdef STUB_PINGPONG
#define CSR_NPU_BRIDGE_IN_BUF_ADDR1_ADDR 0x8200003Cu
#define CSR_NPU_BRIDGE_OUT_BUF_ADDR1_ADDR 0x82000040u
#define CSR_NPU_BRIDGE_FEEDER_STATE_ADDR 0x82000028u
static inline void npu_bridge_in_buf_addr1_write(uint32_t v) { (void)v; }
static inline void npu_bridge_out_buf_addr1_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_feeder_state_read(void) { return 0u; }
#endif
#endif
#endif
"""

_STUB_MEM_H = r"""#ifndef STUB_MEM_H
#define STUB_MEM_H
#define MAIN_RAM_BASE 0x40000000u
#define MAIN_RAM_SIZE 0x10000000u
#endif
"""

_STUB_SOC_H = r"""#ifndef STUB_SOC_H
#define STUB_SOC_H
#define CONFIG_CLOCK_FREQUENCY 100000000u
#endif
"""

_STUB_DEFAULT_PKG_H = r"""#ifndef GENERATED_DEFAULT_PKG_H
#define GENERATED_DEFAULT_PKG_H
#include <stdint.h>
#define DEMO_DEFAULT_MODEL_NAME "stub_model"
#define DEMO_DEFAULT_PKG_BYTES 64u
#define DEMO_DEFAULT_GOLDEN_IN_BYTES 4u
#define DEMO_DEFAULT_GOLDEN_OUT_BYTES 4u
#define DEMO_DEFAULT_NUM_INPUTS 1u
#define DEMO_DEFAULT_NUM_OUTPUTS 1u
static const uint32_t g_demo_model_num_inputs = 1u;
static const uint32_t g_demo_model_num_outputs = 1u;
static const uint32_t g_demo_model_in_offsets[] = {0u};
static const uint32_t g_demo_model_in_sizes[] = {4u};
static const uint32_t g_demo_model_out_offsets[] = {0u};
static const uint32_t g_demo_model_out_sizes[] = {4u};
static const uint8_t g_default_model_pkg[64] = {0u};
static const uint8_t g_default_golden_in[4] = {0u};
static const uint8_t g_default_golden_out[4] = {0u};
#endif
"""

_PROBE_TAIL = r"""
#undef main
#include <stdio.h>
#include <string.h>

char _ebss[64];

static int g_fail = 0;

static void expect_bool(const char *tag, int got, int exp)
{
    printf("%s=%d\n", tag, got);
    if (got != exp) {
        printf("FAIL %s got=%d exp=%d\n", tag, got, exp);
        g_fail += 1;
    }
}

static void expect_u32(const char *tag, uint32_t got, uint32_t exp)
{
    printf("%s=%u\n", tag, got);
    if (got != exp) {
        printf("FAIL %s got=%u exp=%u\n", tag, got, exp);
        g_fail += 1;
    }
}

int main(void)
{
    demo_bridge_batch_plan_t p;
    uint32_t off[16];
    uint32_t sz[16];
    uint8_t buf[3u * 64u];
    uint8_t buf2[3u * 64u];
    uint32_t f;
    uint32_t j;
    uint32_t up;

    printf("DEMO_ENABLE_POST=%u\n", (unsigned)DEMO_ENABLE_POST);

    /* 64B-aligned stride / BO sizing / total output words. */
    expect_bool("plan_928x4_ok", demo_bridge_batch_plan_compute(4u, 928u, 928u, &p), 1);
    expect_u32("plan_928x4_in_stride", p.in_frame_stride, 960u);
    expect_u32("plan_928x4_out_stride", p.out_frame_stride, 960u);
    expect_u32("plan_928x4_in_total", p.in_total_bytes, 3840u);
    expect_u32("plan_928x4_out_total", p.out_total_bytes, 3840u);
    expect_u32("plan_928x4_in_bo", p.in_bo_bytes, 3840u);
    expect_u32("plan_928x4_out_bo", p.out_bo_bytes, 3840u);
    expect_u32("plan_928x4_out_words", p.total_out_words, 960u);

    expect_bool("plan_28_168_ok", demo_bridge_batch_plan_compute(4u, 28u, 168u, &p), 1);
    expect_u32("plan_28_in_stride", p.in_frame_stride, 64u);
    expect_u32("plan_168_out_stride", p.out_frame_stride, 192u);
    expect_u32("plan_168_out_total", p.out_total_bytes, 768u);
    expect_u32("plan_168_out_words", p.total_out_words, 192u);

    expect_bool("plan_1x1_ok", demo_bridge_batch_plan_compute(1u, 1u, 1u, &p), 1);
    expect_u32("plan_1x1_in_bo", p.in_bo_bytes, 64u);
    expect_u32("plan_1x1_out_bo", p.out_bo_bytes, 64u);
    expect_u32("plan_1x1_out_words", p.total_out_words, 16u);

    expect_bool("plan_64_exact_ok", demo_bridge_batch_plan_compute(2u, 64u, 128u, &p), 1);
    expect_u32("plan_64_in_stride", p.in_frame_stride, 64u);
    expect_u32("plan_128_out_stride", p.out_frame_stride, 128u);

    /* Negative / overflow checks. */
    expect_bool("plan_zero_batch", demo_bridge_batch_plan_compute(0u, 64u, 64u, &p), 0);
    expect_bool("plan_batch_gt_u16", demo_bridge_batch_plan_compute(0x10000u, 64u, 64u, &p), 0);
    expect_bool("plan_zero_in", demo_bridge_batch_plan_compute(1u, 0u, 64u, &p), 0);
    expect_bool("plan_zero_out", demo_bridge_batch_plan_compute(1u, 64u, 0u, &p), 0);
    expect_bool("plan_null_out", demo_bridge_batch_plan_compute(1u, 64u, 64u, NULL), 0);
    expect_bool("plan_sample_24b_overflow",
                demo_bridge_batch_plan_compute(1u, 0xFFFFFFu, 64u, &p), 0);
    expect_bool("plan_product_u32_overflow",
                demo_bridge_batch_plan_compute(300u, 0xFFFFC0u, 64u, &p), 0);
    expect_bool("plan_out_product_u32_overflow",
                demo_bridge_batch_plan_compute(300u, 64u, 0xFFFFC0u, &p), 0);

    /* Multi-IO metadata range bounds / overlap validation. */
    memset(off, 0, sizeof(off));
    memset(sz, 0, sizeof(sz));
    off[0] = 0u;   sz[0] = 16u;
    off[1] = 16u;  sz[1] = 32u;
    expect_bool("io_valid_2in", demo_io_ranges_valid(2u, off, sz, 48u), 1);
    off[0] = 0u;   sz[0] = 64u;
    off[1] = 64u;  sz[1] = 16u;
    expect_bool("io_valid_2out", demo_io_ranges_valid(2u, off, sz, 80u), 1);
    off[1] = 40u;  sz[1] = 16u;
    expect_bool("io_oob_tail", demo_io_ranges_valid(2u, off, sz, 48u), 0);
    off[1] = 49u;  sz[1] = 1u;
    expect_bool("io_oob_offset", demo_io_ranges_valid(2u, off, sz, 48u), 0);
    off[0] = 0u;   sz[0] = 16u;
    off[1] = 8u;   sz[1] = 16u;
    expect_bool("io_overlap", demo_io_ranges_valid(2u, off, sz, 32u), 0);
    off[0] = 0xFFFFFFF0u; sz[0] = 32u;
    off[1] = 0u;          sz[1] = 0u;
    expect_bool("io_u32_overflow_bounds",
                demo_io_ranges_valid(2u, off, sz, 0xFFFFFFFFu), 0);
    off[0] = 0u; sz[0] = 16u; off[1] = 16u; sz[1] = 16u;
    expect_bool("io_count_over_max",
                demo_io_ranges_valid(17u, off, sz, 32u), 0);
    expect_bool("io_null_offsets", demo_io_ranges_valid(1u, NULL, sz, 32u), 0);
    expect_bool("io_zero_count", demo_io_ranges_valid(0u, NULL, NULL, 0u), 1);

    /* CRC protocol: padded stride output frames (logical 10B payload + zero padding). */
    memset(buf, 0, sizeof(buf));
    for (f = 0u; f < 3u; ++f) {
        for (j = 0u; j < 10u; ++j) {
            buf[f * 64u + j] = (uint8_t)(f * 37u + j * 11u + 1u);
        }
    }
    memcpy(buf2, buf, sizeof(buf));
    buf2[63] = 0x5Au; /* non-zero frame-0 padding must change the stride checksum */
    expect_u32("crc_words", (3u * 64u + 3u) >> 2, 48u);
    up = demo_compute_wb_checksum(buf, 48u);
    printf("crc_padded=%08x\n", up);
    printf("crc_nonzero_pad=%08x\n", demo_compute_wb_checksum(buf2, 48u));
    expect_bool("crc_padding_sensitive",
                demo_compute_wb_checksum(buf, 48u) != demo_compute_wb_checksum(buf2, 48u), 1);

    printf("PROBE_RESULT=%s\n", (g_fail == 0) ? "PASS" : "FAIL");
    return (g_fail == 0) ? 0 : 1;
}
"""


_FAKE_DEMO_PKGS_H = r"""#ifndef LITENPU_GENERATED_DEMO_PKGS_H
#define LITENPU_GENERATED_DEMO_PKGS_H

#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#  define LITENPU_DEMO_ALIGN64 __attribute__((aligned(64)))
#else
#  define LITENPU_DEMO_ALIGN64
#endif

#define DEMO_MLP_PKG_BYTES        4u
#define DEMO_MLP_NUM_INPUTS       1u
#define DEMO_MLP_NUM_OUTPUTS      1u
#define DEMO_MLP_NUM_SAMPLES      1u
#define DEMO_MLP_IN_STRIDE        4u
#define DEMO_MLP_OUT_STRIDE       4u
#define DEMO_MLP_TEMPLATE_COUNT   1u

#define DEMO_MC_PKG_BYTES         4u
#define DEMO_MC_NUM_INPUTS        1u
#define DEMO_MC_NUM_OUTPUTS       1u
#define DEMO_MC_NUM_SAMPLES       4u
#define DEMO_MC_IN_STRIDE         4u
#define DEMO_MC_OUT_STRIDE        4u
#define DEMO_MC_TEMPLATE_COUNT    1u

#define DEMO_CNN_PKG_BYTES        4u
#define DEMO_CNN_NUM_INPUTS       1u
#define DEMO_CNN_NUM_OUTPUTS      1u
#define DEMO_CNN_NUM_SAMPLES      1u
#define DEMO_CNN_IN_STRIDE        4u
#define DEMO_CNN_OUT_STRIDE       4u
#define DEMO_CNN_TEMPLATE_COUNT   1u
#define DEMO_CNN_CHANNELS         16u

#define DEMO_VIT_PKG_BYTES        4u
#define DEMO_VIT_NUM_INPUTS       1u
#define DEMO_VIT_NUM_OUTPUTS      1u
#define DEMO_VIT_NUM_SAMPLES      1u
#define DEMO_VIT_IN_STRIDE        4u
#define DEMO_VIT_OUT_STRIDE       4u
#define DEMO_VIT_TEMPLATE_COUNT   1u
#define DEMO_VIT_HEADS            4u
#define DEMO_VIT_GQA              2u

#define DEMO_POST_GEMM_PKG_BYTES       4u
#define DEMO_POST_GEMM_NUM_INPUTS      1u
#define DEMO_POST_GEMM_NUM_OUTPUTS     1u
#define DEMO_POST_GEMM_NUM_SAMPLES     1u
#define DEMO_POST_GEMM_IN_STRIDE       4u
#define DEMO_POST_GEMM_OUT_STRIDE      4u
#define DEMO_POST_GEMM_TEMPLATE_COUNT  1u
#define DEMO_POST_GEMM_M               32u
#define DEMO_POST_GEMM_N               128u
#define DEMO_POST_GEMM_K               64u
#define DEMO_POST_GEMM_REPEATS         4u

#define DEMO_POST_W4_PKG_BYTES         4u
#define DEMO_POST_W4_NUM_INPUTS        1u
#define DEMO_POST_W4_NUM_OUTPUTS       1u
#define DEMO_POST_W4_NUM_SAMPLES       1u
#define DEMO_POST_W4_IN_STRIDE         4u
#define DEMO_POST_W4_OUT_STRIDE        4u
#define DEMO_POST_W4_TEMPLATE_COUNT    1u
#define DEMO_POST_W4_M                 16u
#define DEMO_POST_W4_N                 32u
#define DEMO_POST_W4_K                 64u

static const uint8_t g_demo_mlp_pkg[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_mlp_inputs[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_mlp_golden[4] = {0x5Au, 0x5Au, 0x5Au, 0x5Au};
static const uint32_t g_demo_mlp_in_sizes[1] = {4u};
static const uint32_t g_demo_mlp_out_sizes[1] = {4u};

static const uint8_t g_demo_mc_pkg[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_mc_inputs[16] = {0u};
static const uint8_t g_demo_mc_golden[16] = {
    0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au,
    0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au, 0x5Au
};
static const uint32_t g_demo_mc_in_sizes[1] = {4u};
static const uint32_t g_demo_mc_out_sizes[1] = {4u};

static const uint8_t g_demo_cnn_pkg[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_cnn_inputs[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_cnn_golden[4] = {0x5Au, 0x5Au, 0x5Au, 0x5Au};
static const uint32_t g_demo_cnn_in_sizes[1] = {4u};
static const uint32_t g_demo_cnn_out_sizes[1] = {4u};

static const uint8_t g_demo_vit_pkg[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_vit_inputs[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_vit_golden[4] = {0x5Au, 0x5Au, 0x5Au, 0x5Au};
static const uint32_t g_demo_vit_in_sizes[1] = {4u};
static const uint32_t g_demo_vit_out_sizes[1] = {4u};

static const uint8_t g_demo_post_gemm_pkg[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_post_gemm_inputs[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_post_gemm_golden[4] = {0x5Au, 0x5Au, 0x5Au, 0x5Au};
static const uint32_t g_demo_post_gemm_in_sizes[1] = {4u};
static const uint32_t g_demo_post_gemm_out_sizes[1] = {4u};

static const uint8_t g_demo_post_w4_pkg[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_post_w4_inputs[4] = {0u, 0u, 0u, 0u};
static const uint8_t g_demo_post_w4_golden[4] = {0x5Au, 0x5Au, 0x5Au, 0x5Au};
static const uint32_t g_demo_post_w4_in_sizes[1] = {4u};
static const uint32_t g_demo_post_w4_out_sizes[1] = {4u};

#endif /* LITENPU_GENERATED_DEMO_PKGS_H */
"""

_FAKE_RUNTIME_STUB_C = r"""#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "litenpu_demo_suite.h"
#include "litenpu_internal.h"
#include "litenpu_session.h"

#ifndef FAKE_RUNNER_POOL_LIMIT
#define FAKE_RUNNER_POOL_LIMIT 8u
#endif
#ifndef FAKE_WRONG_OUTPUT
#define FAKE_WRONG_OUTPUT 0
#endif

#define FAKE_TENSOR_BYTES        4u
#define FAKE_COST_MODEL_LOAD     5000u
#define FAKE_COST_MODEL_QUERY    100u
#define FAKE_COST_CTX_CREATE     3000u
#define FAKE_COST_CTX_DESTROY    4000u
#define FAKE_COST_BIND_IO        700u
#define FAKE_COST_SYNC_RUN       37u
#define FAKE_COST_ASYNC_SUBMIT   20u
#define FAKE_COST_ASYNC_WAIT     17u
#define FAKE_COST_MODEL_DESTROY  9000u
#define FAKE_MAX_CTX             16u
#define FAKE_MAX_MODELS          8u

struct litenpu_model {
    uint32_t id;
    uint32_t active;
};

struct fake_context {
    uint32_t id;
    uint32_t active;
    litenpu_model_t *model;
    bool busy;
    litenpu_tensor_view_t in_views[4];
    litenpu_tensor_view_t out_views[4];
    litenpu_tensor_view_t async_out_view;
    uint32_t in_bound_count;
    uint32_t out_bound_count;
};

static uint64_t g_clock_us;
static uint32_t g_active_contexts;
static uint32_t g_next_ctx_id = 1u;
static uint32_t g_next_model_id = 1u;
static uint32_t g_log_lines;
static bool g_log_timing_scope;
static bool g_log_concurrent;
static bool g_log_fallback;
static struct litenpu_model g_models[FAKE_MAX_MODELS];
static struct fake_context g_contexts[FAKE_MAX_CTX];

static void fake_advance(uint64_t us)
{
    g_clock_us += us;
}

static uint64_t fake_now_us(void *bctx)
{
    (void)bctx;
    return g_clock_us;
}

static bool fake_contains(const char *haystack, const char *needle)
{
    const char *h;
    const char *n;
    const char *p;
    if (haystack == NULL || needle == NULL) {
        return false;
    }
    for (h = haystack; *h != '\0'; ++h) {
        n = needle;
        p = h;
        while (*n != '\0' && *p == *n) {
            ++n;
            ++p;
        }
        if (*n == '\0') {
            return true;
        }
    }
    return false;
}

static void fake_log_fn(void *ctx, const char *msg)
{
    (void)ctx;
    if (msg == NULL) {
        return;
    }
    g_log_lines += 1u;
    if (fake_contains(msg, "timing_scope=inference_only")) {
        g_log_timing_scope = true;
    }
    if (fake_contains(msg, "mode=concurrent")) {
        g_log_concurrent = true;
    }
    if (fake_contains(msg, "mode=sequential_fallback")) {
        g_log_fallback = true;
    }
}

static void fake_fill_output(const litenpu_tensor_view_t *view)
{
    uint8_t *p;
    uint8_t value = (FAKE_WRONG_OUTPUT != 0) ? 0x5Bu : 0x5Au;
    uint32_t i;
    if (view == NULL || view->data == NULL) {
        return;
    }
    p = (uint8_t *)view->data;
    for (i = 0u; i < FAKE_TENSOR_BYTES; ++i) {
        p[i] = value;
    }
}

static void fake_fill_stats(litenpu_run_stats_t *stats)
{
    if (stats == NULL) {
        return;
    }
    litenpu_drv_memzero(stats, sizeof(*stats));
    stats->logical_ops = 1000000ULL;
    stats->padded_ops  = 2000000ULL;
    stats->hw_cycles   = 1000ULL;
    stats->stall_cycles = 10ULL;
    stats->total_layers = 1u;
    stats->hw_layers = 1u;
}

static bool fake_io_names_equal(const char *a, const char *b)
{
    size_t i = 0u;
    if (a == NULL || b == NULL) {
        return false;
    }
    while (a[i] != '\0' && b[i] != '\0') {
        if (a[i] != b[i]) {
            return false;
        }
        ++i;
    }
    return a[i] == b[i];
}

void litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    cfg->timeout_ms = 0u;
    cfg->enable_hw_baking = true;
    cfg->copy_pkg_blob = false;
}

void litenpu_context_cfg_init_default(litenpu_context_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core = LITENPU_CORE_ANY;
    cfg->timeout_ms = 5000u;
    cfg->enable_hw_baking = true;
    cfg->enable_shape_cache = true;
}

int litenpu_model_load_buffer(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out)
{
    struct litenpu_model *m = NULL;
    uint32_t i;
    (void)dev;
    (void)cfg;
    if (pkg_blob == NULL || pkg_bytes == 0u || model_out == NULL) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (i = 0u; i < FAKE_MAX_MODELS; ++i) {
        if (!g_models[i].active) {
            m = &g_models[i];
            break;
        }
    }
    if (m == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    fake_advance(FAKE_COST_MODEL_LOAD);
    litenpu_drv_memzero(m, sizeof(*m));
    m->id = g_next_model_id++;
    m->active = 1u;
    *model_out = (litenpu_model_t *)m;
    return LITENPU_OK;
}

void litenpu_model_destroy(litenpu_model_t *model)
{
    uint32_t i;
    if (model == NULL) {
        return;
    }
    fake_advance(FAKE_COST_MODEL_DESTROY);
    for (i = 0u; i < FAKE_MAX_MODELS; ++i) {
        if ((litenpu_model_t *)&g_models[i] == model) {
            g_models[i].active = 0u;
            return;
        }
    }
}

uint32_t litenpu_model_num_inputs(const litenpu_model_t *model)
{
    return (model != NULL) ? 1u : 0u;
}

uint32_t litenpu_model_num_outputs(const litenpu_model_t *model)
{
    return (model != NULL) ? 1u : 0u;
}

static void fake_fill_io_info(litenpu_io_info_t *info, char name_ch)
{
    litenpu_drv_memzero(info, sizeof(*info));
    info->dtype = (uint8_t)LITENPU_DTYPE_INT8;
    info->ndim = 1u;
    info->byte_size = FAKE_TENSOR_BYTES;
    info->row_stride_bytes = FAKE_TENSOR_BYTES;
    info->shape[0] = FAKE_TENSOR_BYTES;
    info->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    info->prepack_kind = (uint8_t)LITENPU_IO_PREPACK_NONE;
    info->name[0] = name_ch;
    info->name[1] = '\0';
}

int litenpu_model_get_input_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out)
{
    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx != 0u) {
        return LITENPU_ERR_NOT_FOUND;
    }
    fake_advance(FAKE_COST_MODEL_QUERY);
    fake_fill_io_info(info_out, 'X');
    info_out->direction = 0u;
    return LITENPU_OK;
}

int litenpu_model_get_output_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out)
{
    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx != 0u) {
        return LITENPU_ERR_NOT_FOUND;
    }
    fake_advance(FAKE_COST_MODEL_QUERY);
    fake_fill_io_info(info_out, 'Y');
    info_out->direction = 1u;
    return LITENPU_OK;
}

int litenpu_model_get_info(
    const litenpu_model_t *model,
    litenpu_model_info_t  *info_out)
{
    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    info_out->num_layers = 1u;
    info_out->num_inputs = 1u;
    info_out->num_outputs = 1u;
    return LITENPU_OK;
}

int litenpu_model_create_context(
    const litenpu_model_t       *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t          **ctx_out)
{
    struct fake_context *ctx = NULL;
    uint32_t i;
    (void)cfg;
    if (model == NULL || ctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (g_active_contexts >= FAKE_RUNNER_POOL_LIMIT) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    for (i = 0u; i < FAKE_MAX_CTX; ++i) {
        if (!g_contexts[i].active) {
            ctx = &g_contexts[i];
            break;
        }
    }
    if (ctx == NULL) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    fake_advance(FAKE_COST_CTX_CREATE);
    litenpu_drv_memzero(ctx, sizeof(*ctx));
    ctx->id = g_next_ctx_id++;
    ctx->active = 1u;
    ctx->model = (litenpu_model_t *)model;
    g_active_contexts += 1u;
    *ctx_out = (litenpu_context_t *)ctx;
    return LITENPU_OK;
}

void litenpu_context_destroy(litenpu_context_t *ctx)
{
    struct fake_context *c = (struct fake_context *)ctx;
    if (c == NULL || !c->active) {
        return;
    }
    fake_advance(FAKE_COST_CTX_DESTROY);
    c->active = 0u;
    c->busy = false;
    if (g_active_contexts > 0u) {
        g_active_contexts -= 1u;
    }
}

int litenpu_context_bind_io(
    litenpu_context_t           *ctx,
    const char                  *name,
    const litenpu_tensor_view_t *view)
{
    struct fake_context *c = (struct fake_context *)ctx;
    if (c == NULL || name == NULL || view == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fake_advance(FAKE_COST_BIND_IO);
    if (fake_io_names_equal(name, "X")) {
        c->in_views[0] = *view;
        c->in_bound_count = 1u;
        return LITENPU_OK;
    }
    if (fake_io_names_equal(name, "Y")) {
        c->out_views[0] = *view;
        c->out_bound_count = 1u;
        return LITENPU_OK;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static int fake_resolve_io(
    struct fake_context *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    const litenpu_tensor_view_t **in_view_out,
    litenpu_tensor_view_t **out_view_out)
{
    if (inputs == NULL && num_in == 0u) {
        if (ctx->in_bound_count != 1u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        *in_view_out = &ctx->in_views[0];
    } else {
        if (inputs == NULL || num_in != 1u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        *in_view_out = &inputs[0];
    }
    if (outputs == NULL && num_out == 0u) {
        if (ctx->out_bound_count != 1u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        *out_view_out = &ctx->out_views[0];
    } else {
        if (outputs == NULL || num_out != 1u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        *out_view_out = &outputs[0];
    }
    return LITENPU_OK;
}

int litenpu_context_run(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    struct fake_context *c = (struct fake_context *)ctx;
    const litenpu_tensor_view_t *in_v = NULL;
    litenpu_tensor_view_t *out_v = NULL;
    int rc;
    if (c == NULL || !c->active) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = fake_resolve_io(c, inputs, num_in, outputs, num_out, &in_v, &out_v);
    if (rc != LITENPU_OK) {
        return rc;
    }
    (void)in_v;
    fake_advance(FAKE_COST_SYNC_RUN);
    fake_fill_output(out_v);
    fake_fill_stats(stats_out);
    return LITENPU_OK;
}

int litenpu_context_run_async(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    struct fake_context *c = (struct fake_context *)ctx;
    const litenpu_tensor_view_t *in_v = NULL;
    litenpu_tensor_view_t *out_v = NULL;
    int rc;
    if (c == NULL || !c->active || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (c->busy) {
        return LITENPU_ERR_BUSY;
    }
    rc = fake_resolve_io(c, inputs, num_in, outputs, num_out, &in_v, &out_v);
    if (rc != LITENPU_OK) {
        return rc;
    }
    (void)in_v;
    fake_advance(FAKE_COST_ASYNC_SUBMIT);
    c->async_out_view = *out_v;
    c->busy = true;
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    handle_out->handle_id = (uint64_t)c->id;
    return LITENPU_OK;
}

int litenpu_context_wait(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out)
{
    struct fake_context *c = (struct fake_context *)ctx;
    (void)timeout_ms;
    if (c == NULL || !c->active || !c->busy || handle.handle_id != (uint64_t)c->id) {
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    fake_advance(FAKE_COST_ASYNC_WAIT);
    fake_fill_output(&c->async_out_view);
    fake_fill_stats(stats_out);
    c->busy = false;
    return LITENPU_OK;
}

#ifndef FAKE_HW_INFO_FLAGS
#define FAKE_HW_INFO_FLAGS LITENPU_HW_INFO_FLAG_CLOCKS_VALID
#endif
#ifndef FAKE_HW_INFO_NPU_CLK_HZ
#define FAKE_HW_INFO_NPU_CLK_HZ 125000000ULL
#endif
#ifndef FAKE_HW_INFO_SYS_CLK_HZ
#define FAKE_HW_INFO_SYS_CLK_HZ 100000000ULL
#endif

uint32_t litenpu_get_num_cores(const litenpu_device_t *dev)
{
    (void)dev;
    return 1u;
}

int litenpu_get_hw_info(litenpu_device_t *dev, litenpu_hw_info_t *out)
{
    (void)dev;
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    out->abi_version = LITENPU_HW_INFO_ABI_VERSION;
    out->struct_size = (uint32_t)sizeof(*out);
    out->info_flags = (uint32_t)(FAKE_HW_INFO_FLAGS);
    out->npu_clk_hz = (uint64_t)(FAKE_HW_INFO_NPU_CLK_HZ);
    out->sys_clk_hz = (uint64_t)(FAKE_HW_INFO_SYS_CLK_HZ);
    return LITENPU_OK;
}

int litenpu_get_core_caps(
    const litenpu_device_t *dev,
    uint32_t                core_id,
    litenpu_core_caps_t    *caps_out)
{
    (void)dev;
    (void)core_id;
    if (caps_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(caps_out, sizeof(*caps_out));
    caps_out->abi_version = 3u;
    caps_out->simd_k = 8u;
    caps_out->lanes_n = 8u;
    caps_out->dma_bytes = 16u;
    caps_out->tile_m = 16u;
    caps_out->tile_n = 16u;
    caps_out->tile_k = 16u;
    caps_out->num_engines = 1u;
    caps_out->dtype_mask = 0xFFu;
    caps_out->feature_mask = 0x0Fu;
    caps_out->phys_addr_bits = 32u;
    caps_out->cmdq_fifo_depth = 4u;
    caps_out->max_ring_order = 8u;
    caps_out->onchip_kb = 64u;
    caps_out->onchip_bytes = 65536ULL;
    return LITENPU_OK;
}

int litenpu_diag_core_snapshot(
    litenpu_device_t        *dev,
    uint32_t                 core_id,
    litenpu_core_snapshot_t *snap_out)
{
    (void)dev;
    (void)core_id;
    if (snap_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(snap_out, sizeof(*snap_out));
    snap_out->cmdq_ring_order = 8u;
    return LITENPU_OK;
}

int litenpu_get_sched_stats(litenpu_device_t *dev, litenpu_sched_stats_t *stats_out)
{
    (void)dev;
    if (stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    stats_out->num_cores = 1u;
    return LITENPU_OK;
}

int litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats_out)
{
    (void)dev;
    if (stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    return LITENPU_OK;
}

int main(void)
{
    static struct litenpu_device fake_dev;
    static litenpu_backend_ops_t fake_ops;
    litenpu_demo_summary_t summary;
    int rc;

    litenpu_drv_memzero(&fake_dev, sizeof(fake_dev));
    litenpu_drv_memzero(&fake_ops, sizeof(fake_ops));
    fake_ops.now_us = fake_now_us;
    fake_dev.ops = &fake_ops;
    fake_dev.bctx = NULL;
    fake_dev.num_cores = 1u;

    litenpu_drv_memzero(&summary, sizeof(summary));
    rc = litenpu_demo_run_all(&fake_dev, fake_log_fn, NULL, &summary);
    printf("RESULT rc=%d elapsed_us=%llu passed=%u failed=%u skipped=%u "
           "checked_bytes=%llu max_ulp=%u jobs=%llu logical_ops=%llu padded_ops=%llu "
           "hw_cycles=%llu stall_cycles=%llu logs=%u timing_scope=%u concurrent=%u fallback=%u\n",
           rc,
           (unsigned long long)summary.elapsed_us,
           summary.workloads_hw_passed,
           summary.workloads_failed,
           summary.workloads_skipped,
           (unsigned long long)summary.checked_bytes,
           summary.max_ulp_diff,
           (unsigned long long)summary.total_jobs_submitted,
           (unsigned long long)summary.total_logical_ops,
           (unsigned long long)summary.total_padded_ops,
           (unsigned long long)summary.total_hw_cycles,
           (unsigned long long)summary.total_stall_cycles,
           g_log_lines,
           g_log_timing_scope ? 1u : 0u,
           g_log_concurrent ? 1u : 0u,
           g_log_fallback ? 1u : 0u);
    return 0;
}
"""


def _rtl_batch_checksum(words: list[int]) -> int:
    h = 0x811C9DC5
    for w in words:
        rot = ((h << 5) | (h >> 27)) & 0xFFFFFFFF
        h = ((rot ^ (w & 0xFFFFFFFF)) + 0x9E3779B9) & 0xFFFFFFFF
    return h


def _write_stub_headers(root: Path) -> None:
    (root / "generated").mkdir(parents=True, exist_ok=True)
    (root / "libbase").mkdir(parents=True, exist_ok=True)
    (root / "generated" / "csr.h").write_text(_STUB_CSR_H, encoding="utf-8")
    (root / "generated" / "mem.h").write_text(_STUB_MEM_H, encoding="utf-8")
    (root / "generated" / "soc.h").write_text(_STUB_SOC_H, encoding="utf-8")
    (root / "generated_default_pkg.h").write_text(_STUB_DEFAULT_PKG_H, encoding="utf-8")
    (root / "irq.h").write_text("#ifndef STUB_IRQ_H\n#define STUB_IRQ_H\n#endif\n", encoding="utf-8")
    (root / "libbase" / "uart.h").write_text(
        "#ifndef STUB_UART_H\n#define STUB_UART_H\n#endif\n", encoding="utf-8"
    )


def _include_flags(stub_dir: Path) -> list[str]:
    return [
        "-I", str(stub_dir),
        "-I", str(_REPO_ROOT),
        "-I", str(_REPO_ROOT / "driver" / "include"),
        "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
        "-I", str(_REPO_ROOT / "driver" / "common"),
        "-I", str(_REPO_ROOT / "demo" / "app_common"),
    ]


def _c_function_body(stripped: str, name: str) -> str:
    m = re.search(rf"\b{re.escape(name)}\s*\([^;{{}}]*\)\s*\{{", stripped)
    if m is None:
        raise AssertionError(f"C function definition `{name}` not found")
    start = m.end() - 1
    depth = 0
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start + 1:idx]
    raise AssertionError(f"Unbalanced braces while extracting `{name}`")


_RESULT_RE = re.compile(
    r"RESULT rc=(-?\d+) elapsed_us=(\d+) passed=(\d+) failed=(\d+) skipped=(\d+) "
    r"checked_bytes=(\d+) max_ulp=(\d+) jobs=(\d+) logical_ops=(\d+) padded_ops=(\d+) "
    r"hw_cycles=(\d+) stall_cycles=(\d+) logs=(\d+) timing_scope=(\d+) "
    r"concurrent=(\d+) fallback=(\d+)"
)


class TestBaremetalDemoMf25(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env = get_tool_env(include_vivado=False)
        cls._cc = shutil.which("gcc", path=cls._env.get("PATH")) or shutil.which(
            "cc", path=cls._env.get("PATH")
        )
        if cls._cc is None:
            raise AssertionError("Host C compiler (gcc/cc) is required for MF-25 tests")
        base = get_build_dir("refactor", "P7", "W5d", "test_baremetal_demo_mf25")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=str(base), prefix="run_")
        cls._work = Path(cls._tmp.name)
        cls._stub_dir = cls._work / "stubs"
        _write_stub_headers(cls._stub_dir)
        cls._main_text = _MAIN_C.read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _compile_probe(self, name: str, extra_defs: list[str] | None = None) -> subprocess.CompletedProcess:
        probe_c = self._work / f"{name}.c"
        probe_bin = self._work / name
        probe_c.write_text(
            '#define main demo_firmware_main\n#include "demo/baremetal/main.c"\n'
            + _PROBE_TAIL,
            encoding="utf-8",
        )
        cmd = [
            self._cc,
            "-std=gnu99",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffunction-sections",
            "-fdata-sections",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            *(_include_flags(self._stub_dir)),
            *(extra_defs or []),
            str(probe_c),
            "-Wl,--gc-sections",
            "-o",
            str(probe_bin),
        ]
        return subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def _run_probe(self, name: str, extra_defs: list[str] | None = None) -> subprocess.CompletedProcess:
        comp = self._compile_probe(name, extra_defs)
        self.assertEqual(
            comp.returncode,
            0,
            f"Host probe compile failed ({name}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(self._work / name)],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return run

    def test_01_post_gate_default_and_configurable_override(self) -> None:
        default_run = self._run_probe("probe_post_default")
        self.assertEqual(
            default_run.returncode,
            0,
            f"Probe failed (default):\nSTDOUT:\n{default_run.stdout}\nSTDERR:\n{default_run.stderr}",
        )
        self.assertIn("DEMO_ENABLE_POST=1", default_run.stdout)
        self.assertIn("PROBE_RESULT=PASS", default_run.stdout)

        skip_run = self._run_probe("probe_post_skip", ["-DDEMO_ENABLE_POST=0"])
        self.assertEqual(
            skip_run.returncode,
            0,
            f"Probe failed (DEMO_ENABLE_POST=0):\nSTDOUT:\n{skip_run.stdout}\nSTDERR:\n{skip_run.stderr}",
        )
        self.assertIn("DEMO_ENABLE_POST=0", skip_run.stdout)
        self.assertIn("PROBE_RESULT=PASS", skip_run.stdout)

        text = self._main_text
        self.assertRegex(text, r"#ifndef DEMO_ENABLE_POST\s*\n#define DEMO_ENABLE_POST 1u")
        m = re.search(
            r"#if DEMO_ENABLE_POST(?P<on>.*?)#else(?P<off>.*?)#endif",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "Main must guard Phase 1 POST with `#if DEMO_ENABLE_POST`/`#else`")
        assert m is not None
        self.assertIn("litenpu_demo_run_all", m.group("on"))
        self.assertNotIn("litenpu_demo_run_all", m.group("off"))
        self.assertIn("Phase 1 POST skipped", m.group("off"))
        self.assertIn("MODEL-SELFTEST", text)
        self.assertIn("[WB-BRIDGE] ready", text)

        build_text = _BUILD_SH.read_text(encoding="utf-8")
        self.assertIn("--without-post", build_text)
        self.assertIn("ENABLE_POST=0", build_text)
        self.assertIn("-DDEMO_ENABLE_POST=0", build_text)
        syntax = subprocess.run(
            ["bash", "-n", str(_BUILD_SH)],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, f"bash -n build.sh failed:\n{syntax.stderr}")

    def test_02_stride_alignment_bo_sizing_and_wiring(self) -> None:
        run = self._run_probe("probe_plan")
        self.assertEqual(
            run.returncode,
            0,
            f"Probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PROBE_RESULT=PASS", run.stdout)

        text = self._main_text
        self.assertIn("demo_bridge_batch_plan_compute(batch_size, sample_in_bytes", text)
        self.assertRegex(text, r"npu_bridge_sample_in_bytes_write\(\s*in_frame_stride\s*\)\s*;")
        self.assertRegex(text, r"npu_bridge_sample_out_bytes_write\(\s*out_frame_stride\s*\)\s*;")

        batch_calls = re.findall(
            r"litenpu_runner_run_batch_bo\((.*?)\);", text, re.DOTALL
        )
        self.assertEqual(len(batch_calls), 2, "Expected zero-copy and staged batch call sites")
        for call in batch_calls:
            self.assertIn("in_frame_stride", call)
            self.assertIn("out_frame_stride", call)
            self.assertNotIn("sample_in_bytes", call)
            self.assertNotIn("sample_out_bytes", call)

        self.assertRegex(
            text,
            r"npu_bridge_sample_in_bytes_write\(\s*in_frame_stride\s*\)\s*;\s*"
            r"npu_bridge_sample_out_bytes_write\(\s*out_frame_stride\s*\)\s*;",
        )

    def test_03_multi_io_ranges_validation_and_bridge_scope(self) -> None:
        run = self._run_probe("probe_ranges")
        self.assertEqual(
            run.returncode,
            0,
            f"Probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("io_valid_2in=1", run.stdout)
        self.assertIn("io_valid_2out=1", run.stdout)
        self.assertIn("io_oob_tail=0", run.stdout)
        self.assertIn("io_oob_offset=0", run.stdout)
        self.assertIn("io_overlap=0", run.stdout)
        self.assertIn("io_u32_overflow_bounds=0", run.stdout)
        self.assertIn("io_count_over_max=0", run.stdout)
        self.assertIn("io_null_offsets=0", run.stdout)
        self.assertIn("PROBE_RESULT=PASS", run.stdout)

        text = self._main_text
        self.assertGreaterEqual(
            len(re.findall(r"demo_io_ranges_valid\(", text)),
            4,
            "Main must validate computed and default-model multi-IO ranges",
        )
        self.assertRegex(
            text,
            r"if \(model_io_meta_ok &&\s*n_in == 1u && n_out == 1u",
        )
        self.assertIn("multi-IO uses self-test path", text)
        self.assertIn("meta_ok=", text)

    def test_04_crc_padded_stride_protocol_parity(self) -> None:
        run = self._run_probe("probe_crc")
        self.assertEqual(
            run.returncode,
            0,
            f"Probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PROBE_RESULT=PASS", run.stdout)
        m = re.search(r"crc_padded=([0-9a-f]{8})", run.stdout)
        self.assertIsNotNone(m, run.stdout)
        assert m is not None
        got = int(m.group(1), 16)

        buf = bytearray(3 * 64)
        for f in range(3):
            for j in range(10):
                buf[f * 64 + j] = (f * 37 + j * 11 + 1) & 0xFF
        words = [
            int.from_bytes(buf[o:o + 4], "little") for o in range(0, len(buf), 4)
        ]
        self.assertEqual(len(words), 48)
        self.assertEqual(got, _rtl_batch_checksum(words))
        self.assertIn("crc_padding_sensitive=1", run.stdout)

        text = self._main_text
        self.assertIn("demo_compute_wb_checksum(out_base, total_out_words)", text)
        self.assertIn("total_out_words  = (out_total + 3u) >> 2;", text)

    def test_05_zero_copy_l2_policy_and_range_sync(self) -> None:
        text = self._main_text
        self.assertNotRegex(
            text,
            r"#\s*if\s+defined\(CONFIG_L2_SIZE\).*?zero_copy_coherent\s*=\s*false",
        )
        m = re.search(
            r"zero_copy_coherent\s*=\s*litenpu_runner_is_pure_hw_single_seg\(runner\)(.*?);",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "Missing zero_copy_coherent eligibility expression")
        assert m is not None
        expr = m.group(1)
        self.assertIn("litenpu_io_requires_prepack(&in_info)", expr)
        self.assertIn("in_frame_stride & 63u", expr)
        self.assertIn("out_frame_stride & 63u", expr)

        self.assertNotRegex(text, r"\blitenpu_bo_sync\s*\(")
        sync_ranges = re.findall(r"litenpu_bo_sync_range\s*\(", text)
        self.assertGreaterEqual(len(sync_ranges), 8)
        self.assertIn("LITENPU_SYNC_FROM_DEV", text)
        self.assertIn("LITENPU_SYNC_TO_DEV", text)

        # L2-enabled build must compile cleanly with stubbed generated headers.
        obj = self._work / "main_l2.o"
        comp = subprocess.run(
            [
                self._cc,
                "-std=gnu99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-DCONFIG_L2_SIZE=65536",
                *(_include_flags(self._stub_dir)),
                "-c",
                str(_MAIN_C),
                "-o",
                str(obj),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"L2 main.c compile failed:\n{comp.stderr}")

        # No-bridge SoC configuration (`--without-wb-feeder`) must also compile warning-free.
        obj_nb = self._work / "main_nobridge.o"
        comp_nb = subprocess.run(
            [
                self._cc,
                "-std=gnu99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-DSTUB_NO_BRIDGE=1",
                *(_include_flags(self._stub_dir)),
                "-c",
                str(_MAIN_C),
                "-o",
                str(obj_nb),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            comp_nb.returncode, 0, f"No-bridge main.c compile failed:\n{comp_nb.stderr}"
        )

        # L2 + ping-pong (Slot 0/1) bridge configuration compile check.
        obj_pp = self._work / "main_l2_pingpong.o"
        comp_pp = subprocess.run(
            [
                self._cc,
                "-std=gnu99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-DCONFIG_L2_SIZE=65536",
                "-DSTUB_PINGPONG=1",
                *(_include_flags(self._stub_dir)),
                "-c",
                str(_MAIN_C),
                "-o",
                str(obj_pp),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            comp_pp.returncode, 0,
            f"L2+pingpong main.c compile failed:\n{comp_pp.stderr}",
        )

    def test_06_freestanding_and_rv32_compile(self) -> None:
        text = self._main_text
        for header in ("stdlib.h", "stdio.h", "unistd.h", "pthread.h", "fcntl.h"):
            self.assertNotIn(f"#include <{header}>", text)
        self.assertNotRegex(
            text,
            r"\b(?:malloc|calloc|realloc|free|printf|fprintf|sprintf|snprintf)\s*\(",
        )
        self.assertNotIn("LXSL", text)

        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=self._env.get("PATH"))
        if rv_gcc is None:
            self.skipTest("riscv64-unknown-elf-gcc unavailable for RV32 compile check")
        for tag, extra in (("default", []), ("nopost", ["-DDEMO_ENABLE_POST=0"])):
            obj = self._work / f"main_rv32_{tag}.o"
            comp = subprocess.run(
                [
                    rv_gcc,
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-ffreestanding",
                    "-fno-builtin",
                    "-std=gnu99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    *(_include_flags(self._stub_dir)),
                    *extra,
                    "-c",
                    str(_MAIN_C),
                    "-o",
                    str(obj),
                ],
                cwd=str(_REPO_ROOT),
                env=self._env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"RV32 main.c compile failed ({tag}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )

    def test_07_post_timing_scope_source_contract(self) -> None:
        text = _SUITE_C.read_text(encoding="utf-8")
        stripped = cl._strip_c_comments_and_strings(text)
        begins = [
            m.start()
            for m in re.finditer(r"\bdemo_perf_begin\s*\(\s*dev\s*,", stripped)
        ]
        ends = [
            m.start()
            for m in re.finditer(r"\bdemo_perf_end\s*\(\s*dev\s*,", stripped)
        ]
        self.assertEqual(
            len(begins),
            3,
            "Expected exactly three timed inference regions (sync helper, multicore, post_gemm)",
        )
        self.assertEqual(len(ends), len(begins))
        banned_in_timed_region = (
            "litenpu_context_destroy(",
            "litenpu_model_create_context(",
            "demo_create_ctx(",
            "demo_bind_job_views(",
            "litenpu_context_bind_io(",
            "demo_build_views(",
            "demo_verify_outputs(",
            "demo_add_run_stats(",
            "demo_load_fixture_model(",
            "litenpu_model_destroy(",
            "demo_zero_bytes(",
            "demo_log_rc(",
            "total_jobs_submitted",
        )
        for start, end in zip(begins, ends):
            self.assertLess(start, end)
            region = stripped[start:end]
            self.assertTrue(
                any(
                    token in region
                    for token in (
                        "litenpu_context_run(",
                        "litenpu_context_run_async(",
                        "litenpu_context_wait(",
                    )
                ),
                f"Timed region lacks inference call:\n{region}",
            )
            for token in banned_in_timed_region:
                self.assertNotIn(
                    token,
                    region,
                    f"Non-inference work `{token}` must stay outside timed region:\n{region}",
                )

        sync_body = _c_function_body(stripped, "demo_run_sync_job")
        begin_idx = sync_body.find("demo_perf_begin(")
        run_idx = sync_body.find("litenpu_context_run(")
        end_idx = sync_body.find("demo_perf_end(")
        self.assertGreaterEqual(begin_idx, 0)
        self.assertGreater(run_idx, begin_idx)
        self.assertGreater(end_idx, run_idx)
        before_begin = sync_body[:begin_idx]
        after_end = sync_body[end_idx:]
        self.assertIn("demo_create_ctx(", before_begin)
        self.assertIn("demo_bind_job_views(", before_begin)
        self.assertIn("demo_verify_outputs(", after_end)
        self.assertIn("demo_add_run_stats(", after_end)
        self.assertIn("litenpu_context_destroy(", after_end)

        for fn_name in (
            "demo_run_mlp_gemm_chain",
            "demo_run_cnn_block",
            "demo_run_vit_attention_block",
            "demo_run_post_w4a8_gemm",
        ):
            body = _c_function_body(stripped, fn_name)
            self.assertNotIn("demo_perf_begin(", body, f"{fn_name} must delegate timing")
            self.assertNotIn("demo_perf_end(", body, f"{fn_name} must delegate timing")
            self.assertIn("demo_run_sync_job(", body)

        self.assertIn("timing_scope=inference_only", text)
        self.assertIn('"concurrent"', text)
        self.assertIn('"sequential_fallback"', text)
        self.assertIn('" mode="', text)
        self.assertNotRegex(text, r"#include\s*<(?:stdio|stdlib|string)\.h>")
        self.assertNotRegex(
            text,
            r"\b(?:malloc|calloc|realloc|free|printf|fprintf|sprintf|snprintf)\s*\(",
        )

    def _run_fake_suite_probe(
        self, tag: str, extra_defs: list[str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, int]]:
        work = self._work / f"fake_suite_{tag}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "generated_demo_pkgs.h").write_text(_FAKE_DEMO_PKGS_H, encoding="utf-8")
        stub_c = work / "fake_stub.c"
        stub_c.write_text(_FAKE_RUNTIME_STUB_C, encoding="utf-8")
        suite_o = work / "litenpu_demo_suite.o"
        stub_o = work / "fake_stub.o"
        probe_bin = work / f"probe_{tag}"
        base_cmd = [
            self._cc,
            "-std=c99",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            *(_include_flags(work)),
            *(extra_defs or []),
        ]
        for src, obj in ((_SUITE_C, suite_o), (stub_c, stub_o)):
            comp = subprocess.run(
                [*base_cmd, "-c", str(src), "-o", str(obj)],
                cwd=str(_REPO_ROOT),
                env=self._env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"Fake suite compile failed ({tag}, {src.name}):\n"
                f"STDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
        link = subprocess.run(
            [self._cc, str(suite_o), str(stub_o), "-o", str(probe_bin)],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            link.returncode,
            0,
            f"Fake suite link failed ({tag}):\nSTDOUT:\n{link.stdout}\nSTDERR:\n{link.stderr}",
        )
        run = subprocess.run(
            [str(probe_bin)],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"Fake suite probe failed ({tag}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        match = _RESULT_RE.search(run.stdout)
        self.assertIsNotNone(match, f"Missing RESULT line ({tag}):\n{run.stdout}")
        assert match is not None
        keys = (
            "rc",
            "elapsed_us",
            "passed",
            "failed",
            "skipped",
            "checked_bytes",
            "max_ulp",
            "jobs",
            "logical_ops",
            "padded_ops",
            "hw_cycles",
            "stall_cycles",
            "logs",
            "timing_scope",
            "concurrent",
            "fallback",
        )
        return run, {key: int(val) for key, val in zip(keys, match.groups())}

    def _assert_inference_only_timing(self, result: dict[str, int]) -> None:
        # 10 inference calls x 37 us; lifecycle/load/bind/verify costs must not appear.
        self.assertEqual(result["rc"], 0)
        self.assertEqual(result["elapsed_us"], 370)
        self.assertEqual(result["passed"], 4)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["skipped"], 0)
        self.assertEqual(result["checked_bytes"], 40)
        self.assertEqual(result["max_ulp"], 0)
        self.assertEqual(result["jobs"], 10)
        self.assertEqual(result["logical_ops"], 10_000_000)
        self.assertEqual(result["padded_ops"], 20_000_000)
        self.assertEqual(result["hw_cycles"], 10_000)
        self.assertEqual(result["stall_cycles"], 100)
        self.assertGreater(result["logs"], 0)
        self.assertEqual(result["timing_scope"], 1)

    def test_08_post_timing_excludes_lifecycle_verify_and_keeps_0ulp_check(self) -> None:
        _, concurrent = self._run_fake_suite_probe("concurrent")
        self._assert_inference_only_timing(concurrent)
        self.assertEqual(concurrent["concurrent"], 1)
        self.assertEqual(concurrent["fallback"], 0)

        _, fallback = self._run_fake_suite_probe(
            "pool_limit_1", ["-DFAKE_RUNNER_POOL_LIMIT=1u"]
        )
        self._assert_inference_only_timing(fallback)
        self.assertEqual(fallback["concurrent"], 0)
        self.assertEqual(fallback["fallback"], 1)

        _, mismatch = self._run_fake_suite_probe(
            "wrong_output", ["-DFAKE_WRONG_OUTPUT=1"]
        )
        self.assertEqual(mismatch["rc"], -15)
        self.assertEqual(mismatch["elapsed_us"], 370)
        self.assertEqual(mismatch["passed"], 0)
        self.assertEqual(mismatch["failed"], 6)
        self.assertEqual(mismatch["checked_bytes"], 40)
        self.assertEqual(mismatch["max_ulp"], 1)
        # Failed sync verify paths do not count as submitted jobs; concurrent submits do.
        self.assertEqual(mismatch["jobs"], 6)
        self.assertEqual(mismatch["timing_scope"], 1)

    def test_09_demo_suite_rv32_freestanding_compile(self) -> None:
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=self._env.get("PATH"))
        if rv_gcc is None:
            self.skipTest("riscv64-unknown-elf-gcc unavailable for RV32 demo_suite compile check")
        work = self._work / "rv32_suite"
        work.mkdir(parents=True, exist_ok=True)
        (work / "generated_demo_pkgs.h").write_text(_FAKE_DEMO_PKGS_H, encoding="utf-8")
        obj = work / "litenpu_demo_suite.o"
        comp = subprocess.run(
            [
                rv_gcc,
                "-march=rv32im",
                "-mabi=ilp32",
                "-ffreestanding",
                "-fno-builtin",
                "-std=gnu99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                *(_include_flags(work)),
                "-c",
                str(_SUITE_C),
                "-o",
                str(obj),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            comp.returncode,
            0,
            f"RV32 demo_suite.c compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
