#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical v4 Step 2 unit tests: freestanding C99 driver, >4GB multi-core mock & bare-metal demos."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from litenpu.common import get_build_dir, get_tool_env
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


def _has_boards_repo() -> bool:
    parent_dir = str(_REPO_ROOT.parent)
    added = False
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
        added = True
    try:
        return importlib.util.find_spec("boards") is not None
    finally:
        if added:
            try:
                sys.path.remove(parent_dir)
            except ValueError:
                pass

_ALLOWED_FREESTANDING_SYSTEM_HEADERS = frozenset({
    "float.h",
    "iso646.h",
    "limits.h",
    "stdalign.h",
    "stdarg.h",
    "stdatomic.h",
    "stdbool.h",
    "stddef.h",
    "stdint.h",
})

_FORBIDDEN_HEAP_IDENT_RE = re.compile(
    r"\b(?:malloc|free|calloc|realloc|aligned_alloc|posix_memalign|valloc|pvalloc|sbrk|_sbrk)\b"
)

_FORBIDDEN_NM_SYMBOLS = frozenset({
    "malloc",
    "free",
    "calloc",
    "realloc",
    "aligned_alloc",
    "posix_memalign",
    "sbrk",
    "_sbrk",
    "_malloc_r",
    "_free_r",
    "_calloc_r",
    "_realloc_r",
    "_sbrk_r",
    "printf",
    "fprintf",
    "snprintf",
    "vsnprintf",
    "fopen",
    "fclose",
    "open",
    "close",
    "read",
    "write",
    "mmap",
    "munmap",
    "ioctl",
    "pthread_create",
    "pthread_mutex_lock",
})


def _strip_c_comments_and_strings(src: str) -> str:
    """Replace C block/line comments and string/char literals with spaces."""
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL | re.MULTILINE,
    )
    return pattern.sub(" ", src)


def _tool_env() -> dict[str, str]:
    return get_tool_env(include_vivado=False)


_MOCK_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"
#include "litenpu_demo_suite.h"

static void harness_log(void *ctx, const char *msg)
{
    uint32_t *line_count = (uint32_t *)ctx;
    if (line_count != NULL && msg != NULL) {
        *line_count += 1u;
    }
}

int main(void)
{
    const char *uri = "mock://?cores=2&base=0x200000000&device_local=1&features=0x1f";
    litenpu_device_t *dev = NULL;
    litenpu_bo_t *probe_bo = NULL;
    litenpu_bo_t *fault_bo = NULL;
    litenpu_demo_summary_t summary;
    litenpu_sched_stats_t stats_before;
    litenpu_sched_stats_t stats_after;
    litenpu_hw_tile_desc_t descs[64] __attribute__((aligned(64)));
    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t bld;
    litenpu_core_caps_t caps0;
    litenpu_dma_2d_params_t copy_p;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    uint32_t log_lines = 0u;
    int rc;

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: litenpu_open_uri rc=%d\n", rc);
        return 10;
    }

    if (litenpu_get_num_cores(dev) != 2u) {
        fprintf(stderr, "FAIL: expected 2 cores, got %u\n", litenpu_get_num_cores(dev));
        litenpu_close(dev);
        return 11;
    }

    /* Verify >4GB device-local allocation (`base >= 0x200000000`) requiring 64-bit OP_SET_BASE. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, 4096u, &probe_bo);
    if (rc != LITENPU_OK || probe_bo == NULL) {
        fprintf(stderr, "FAIL: litenpu_bo_alloc rc=%d\n", rc);
        litenpu_close(dev);
        return 12;
    }
    if (litenpu_bo_dev_addr(probe_bo) < 0x200000000ULL) {
        fprintf(stderr, "FAIL: expected >4GB dev_addr, got 0x%llx\n",
                (unsigned long long)litenpu_bo_dev_addr(probe_bo));
        litenpu_bo_free(dev, probe_bo);
        litenpu_close(dev);
        return 13;
    }
    rc = litenpu_bo_free(dev, probe_bo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_bo_free rc=%d\n", rc);
        litenpu_close(dev);
        return 14;
    }

    /* Execute all 4 cross-platform workloads at >4GB base across 2 parallel cores. */
    memset(&summary, 0, sizeof(summary));
    rc = litenpu_demo_run_all(dev, harness_log, &log_lines, &summary);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_demo_run_all rc=%d failed=%u\n", rc, summary.workloads_failed);
        litenpu_close(dev);
        return 20;
    }
    if (summary.num_cores != 2u ||
        summary.workloads_hw_passed != 4u ||
        summary.workloads_failed != 0u ||
        summary.max_ulp_diff != 0u ||
        summary.checked_bytes == 0ULL ||
        log_lines == 0u) {
        fprintf(stderr,
                "FAIL: summary mismatch cores=%u passed=%u failed=%u ulp=%u bytes=%llu logs=%u\n",
                summary.num_cores, summary.workloads_hw_passed, summary.workloads_failed,
                summary.max_ulp_diff, (unsigned long long)summary.checked_bytes, log_lines);
        litenpu_close(dev);
        return 21;
    }
    if (summary.per_core_completed[0] == 0ULL || summary.per_core_completed[1] == 0ULL) {
        fprintf(stderr, "FAIL: expected 2-core load distribution, got core0=%llu core1=%llu\n",
                (unsigned long long)summary.per_core_completed[0],
                (unsigned long long)summary.per_core_completed[1]);
        litenpu_close(dev);
        return 22;
    }

    /* Fault-inject DMA watchdog timeout on Core 1 and verify isolated soft_reset recovery. */
    rc = litenpu_get_core_caps(dev, 0u, &caps0);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_get_core_caps rc=%d\n", rc);
        litenpu_close(dev);
        return 29;
    }
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 4096u, &fault_bo);
    if (rc != LITENPU_OK || fault_bo == NULL) {
        fprintf(stderr, "FAIL: fault_bo alloc rc=%d\n", rc);
        litenpu_close(dev);
        return 29;
    }
    rc = litenpu_cmd_graph_init(&graph, descs, 64u, NULL, 0u);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_cmd_graph_init rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 29;
    }
    rc = litenpu_cmd_builder_init_graph(&bld, &caps0, &graph);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_cmd_builder_init_graph rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 29;
    }
    memset(&copy_p, 0, sizeof(copy_p));
    copy_p.submode        = LITENPU_DMA_OP_COPY_2D;
    copy_p.src            = litenpu_ptr_bo(fault_bo, 0u);
    copy_p.dst            = litenpu_ptr_bo(fault_bo, 256u);
    copy_p.num_rows       = 4u;
    copy_p.row_bytes      = 16u;
    copy_p.src_row_stride = 16u;
    copy_p.dst_row_stride = 16u;
    rc = litenpu_emit_dma_2d(&bld, &copy_p);
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: build dma_2d graph rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 29;
    }
    litenpu_binding_init(&bt);
    litenpu_binding_set_bo(&bt, LITENPU_SPACE_ARENA, fault_bo);

    rc = litenpu_get_sched_stats(dev, &stats_before);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_get_sched_stats before rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 30;
    }

    rc = litenpu_mock_inject_error(dev, 1u, LITENPU_STATUS_DMA_TIMEOUT, 0u);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_mock_inject_error rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 31;
    }

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 1u;
    rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
    if (rc == LITENPU_OK) {
        rc = litenpu_wait(dev, fence, 500u);
    }
    if (rc != LITENPU_ERR_HAL_TIMEOUT) {
        fprintf(stderr, "FAIL: expected LITENPU_ERR_HAL_TIMEOUT (%d), got %d\n",
                LITENPU_ERR_HAL_TIMEOUT, rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 32;
    }

    rc = litenpu_get_sched_stats(dev, &stats_after);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_get_sched_stats after rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 33;
    }
    if (stats_after.cores[1].watchdog_resets <= stats_before.cores[1].watchdog_resets ||
        stats_after.cores[0].watchdog_resets != stats_before.cores[0].watchdog_resets) {
        fprintf(stderr, "FAIL: watchdog isolation mismatch c0=%u->%u c1=%u->%u\n",
                stats_before.cores[0].watchdog_resets, stats_after.cores[0].watchdog_resets,
                stats_before.cores[1].watchdog_resets, stats_after.cores[1].watchdog_resets);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 34;
    }

    /* Post-recovery dispatch on Core 1 + full 0-ULP re-verification. */
    rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: post-reset submit on core 1 rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 35;
    }
    rc = litenpu_wait(dev, fence, 500u);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: post-reset wait on core 1 rc=%d\n", rc);
        litenpu_bo_free(dev, fault_bo);
        litenpu_close(dev);
        return 36;
    }
    litenpu_bo_free(dev, fault_bo);

    memset(&summary, 0, sizeof(summary));
    rc = litenpu_demo_run_all(dev, NULL, NULL, &summary);
    if (rc != LITENPU_OK || summary.workloads_hw_passed != 4u || summary.max_ulp_diff != 0u) {
        fprintf(stderr, "FAIL: post-reset demo suite rc=%d passed=%u ulp=%u\n",
                rc, summary.workloads_hw_passed, summary.max_ulp_diff);
        litenpu_close(dev);
        return 37;
    }

    printf("PASS cores=%u passed=%u bytes=%llu c0=%llu c1=%llu resets=%u\n",
           summary.num_cores,
           summary.workloads_hw_passed,
           (unsigned long long)summary.checked_bytes,
           (unsigned long long)summary.per_core_completed[0],
           (unsigned long long)summary.per_core_completed[1],
           stats_after.cores[1].watchdog_resets);

    litenpu_close(dev);
    return 0;
}
"""

_BOUNDS_NEGATIVE_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_runner.h"

typedef struct {
    litenpu_pkg_header_t hdr;
    litenpu_layer_desc_t layer;
    uint8_t              weights[256];
    uint8_t              epilogue[256];
} test_pkg_t;

static void init_valid_gemm_pkg(test_pkg_t *pkg)
{
    litenpu_channel_epilogue_t epi;
    memset(pkg, 0, sizeof(*pkg));
    pkg->hdr.magic           = LITENPU_PKG_MAGIC;
    pkg->hdr.abi_version     = LITENPU_PKG_ABI_VERSION;
    pkg->hdr.flags           = LITENPU_FEAT_POINTWISE | (8u << LITENPU_PKG_FLAGS_SIMD_K_SHIFT);
    pkg->hdr.num_layers      = 1u;
    pkg->hdr.arena_bytes     = 512u;
    pkg->hdr.input_offset    = 0u;
    pkg->hdr.input_bytes     = 256u;
    pkg->hdr.output_offset   = 256u;
    pkg->hdr.output_bytes    = 256u;
    pkg->hdr.tile_m          = 16;
    pkg->hdr.tile_n          = 16;
    pkg->hdr.tile_k          = 16;
    pkg->hdr.input_dtype     = (uint8_t)LITENPU_DTYPE_INT8;
    pkg->hdr.output_dtype    = (uint8_t)LITENPU_DTYPE_INT8;
    pkg->hdr.weights_offset  = (uint32_t)offsetof(test_pkg_t, weights);
    pkg->hdr.weights_bytes   = sizeof(pkg->weights);
    pkg->hdr.epilogue_offset = (uint32_t)offsetof(test_pkg_t, epilogue);
    pkg->hdr.epilogue_bytes  = 64u;

    pkg->layer.op_type          = (uint8_t)LITENPU_OP_GEMM;
    pkg->layer.act_type         = (uint8_t)LITENPU_ACT_NONE;
    pkg->layer.in_dtype         = (uint8_t)LITENPU_DTYPE_INT8;
    pkg->layer.w_dtype          = (uint8_t)LITENPU_DTYPE_INT8;
    pkg->layer.out_dtype        = (uint16_t)LITENPU_DTYPE_INT8;
    pkg->layer.flags            = LITENPU_LAYER_FLAG_HW_ACCEL;
    pkg->layer.in_h             = 16u;
    pkg->layer.in_w             = 1u;
    pkg->layer.in_c             = 16u;
    pkg->layer.out_h            = 16u;
    pkg->layer.out_w            = 1u;
    pkg->layer.out_c            = 16u;
    pkg->layer.m_padded         = 16u;
    pkg->layer.n_padded         = 16u;
    pkg->layer.k_padded         = 16u;
    pkg->layer.in_arena_off     = 0u;
    pkg->layer.out_arena_off    = 256u;
    pkg->layer.weight_pkg_off   = 0u;
    pkg->layer.epilogue_pkg_off = 0u;
    pkg->layer.clamp_min        = -128;
    pkg->layer.clamp_max        = 127;

    memset(&epi, 0, sizeof(epi));
    epi.mult = 1;
    memcpy(pkg->epilogue, &epi, sizeof(epi));
}

static void seal_pkg_crc(test_pkg_t *pkg)
{
    const uint8_t *u8 = (const uint8_t *)pkg;
    uint64_t       trailer_off = 0u;
    uint64_t       total       = 0u;
    uint32_t       io_cnt      = 0u;

    /* Canonical rule: CRC covers [64, trailer_off + io_cnt*64). */
    if (litenpu_pkg_layout64(&pkg->hdr, &trailer_off, &io_cnt, &total) != LITENPU_PKG_LAYOUT_OK ||
        total > sizeof(*pkg)) {
        total = sizeof(*pkg);
    }
    pkg->hdr.payload_crc32 = litenpu_runner_crc32(
        u8 + sizeof(litenpu_pkg_header_t),
        (size_t)total - sizeof(litenpu_pkg_header_t)
    );
}

static int expect_bounds_err(
    litenpu_device_t         *dev,
    const test_pkg_t         *pkg,
    litenpu_fallback_policy_t policy,
    const char               *label)
{
    litenpu_runner_cfg_t cfg;
    litenpu_runner_t    *runner = NULL;
    int                  rc;

    litenpu_runner_cfg_init_default(&cfg);
    cfg.fallback_policy = policy;
    rc = litenpu_runner_create(dev, pkg, sizeof(*pkg), &cfg, &runner);
    if (rc != LITENPU_ERR_BOUNDS || runner != NULL) {
        fprintf(stderr, "FAIL[%s] policy=%d: expected LITENPU_ERR_BOUNDS (%d), got rc=%d runner=%p\n",
                label, (int)policy, LITENPU_ERR_BOUNDS, rc, (void *)runner);
        if (runner != NULL) {
            litenpu_runner_destroy(runner);
        }
        return 1;
    }
    return 0;
}

int main(void)
{
    litenpu_device_t *dev = NULL;
    test_pkg_t        pkg;
    litenpu_runner_t *runner = NULL;
    uint8_t           in_buf[256];
    uint8_t           out_buf[256];
    int               rc;

    rc = litenpu_open_uri("mock://?cores=1&features=0x1f&onchip_kb=64", NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open mock device rc=%d\n", rc);
        return 1;
    }

    /* 1. Valid baseline GEMM succeeds */
    init_valid_gemm_pkg(&pkg);
    seal_pkg_crc(&pkg);
    rc = litenpu_runner_create(dev, &pkg, sizeof(pkg), NULL, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL: valid baseline create rc=%d\n", rc);
        litenpu_close(dev);
        return 2;
    }
    memset(in_buf, 0, sizeof(in_buf));
    memset(out_buf, 0, sizeof(out_buf));
    rc = litenpu_runner_run(runner, in_buf, sizeof(in_buf), out_buf, sizeof(out_buf), NULL);
    litenpu_runner_destroy(runner);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: valid baseline run rc=%d\n", rc);
        litenpu_close(dev);
        return 3;
    }

    /* 2. OOB out_arena_off (> hdr.arena_bytes and partial span overflow) */
    init_valid_gemm_pkg(&pkg);
    pkg.layer.out_arena_off = 1024u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "out_gt_arena_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "out_gt_arena_cpu")) {
        litenpu_close(dev);
        return 4;
    }

    init_valid_gemm_pkg(&pkg);
    pkg.layer.out_arena_off = 448u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "out_span_oob_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "out_span_oob_cpu")) {
        litenpu_close(dev);
        return 5;
    }

    /* 3. OOB in_arena_off (> hdr.arena_bytes and partial span overflow) */
    init_valid_gemm_pkg(&pkg);
    pkg.layer.in_arena_off = 2048u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "in_gt_arena_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "in_gt_arena_cpu")) {
        litenpu_close(dev);
        return 6;
    }

    init_valid_gemm_pkg(&pkg);
    pkg.layer.in_arena_off = 320u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "in_span_oob_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "in_span_oob_cpu")) {
        litenpu_close(dev);
        return 7;
    }

    /* 4. OOB weight_pkg_off */
    init_valid_gemm_pkg(&pkg);
    pkg.layer.weight_pkg_off = 512u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "w_gt_bytes_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "w_gt_bytes_cpu")) {
        litenpu_close(dev);
        return 8;
    }

    init_valid_gemm_pkg(&pkg);
    pkg.layer.weight_pkg_off = 64u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "w_span_oob_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "w_span_oob_cpu")) {
        litenpu_close(dev);
        return 9;
    }

    /* 5. OOB epilogue_pkg_off (direct and FUSED_LUT +256B tail) */
    init_valid_gemm_pkg(&pkg);
    pkg.layer.epilogue_pkg_off = 128u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "epi_gt_bytes_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "epi_gt_bytes_cpu")) {
        litenpu_close(dev);
        return 10;
    }

    init_valid_gemm_pkg(&pkg);
    pkg.hdr.epilogue_bytes = sizeof(pkg.epilogue); /* 256B: 64B aligned epi + 256B LUT = 320B > 256B */
    pkg.layer.flags       |= LITENPU_LAYER_FLAG_FUSED_LUT;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "epi_lut_oob_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "epi_lut_oob_cpu")) {
        litenpu_close(dev);
        return 11;
    }

    /* 6. OOB in2_arena_off on ELEMWISE_ADD */
    init_valid_gemm_pkg(&pkg);
    pkg.layer.op_type        = (uint8_t)LITENPU_OP_ELEMWISE_ADD;
    pkg.layer.in2_arena_off  = 384u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "in2_oob_auto") ||
        expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_FORCE_CPU, "in2_oob_cpu")) {
        litenpu_close(dev);
        return 12;
    }

    /* 7. OOB pads_packed on WHERE_SELECT (`(reserved0 & 2u) == 0u` -> y tensor in arena) */
    init_valid_gemm_pkg(&pkg);
    pkg.layer.op_type       = (uint8_t)LITENPU_OP_WHERE_SELECT;
    pkg.layer.flags         = 0u;
    pkg.layer.in2_arena_off = 0u;
    pkg.layer.pads_packed   = 384u;
    pkg.layer.reserved0     = 0u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "where_y_oob")) {
        litenpu_close(dev);
        return 13;
    }

    /* 8. OOB ONCHIP space offset */
    init_valid_gemm_pkg(&pkg);
    pkg.hdr.flags          |= (64u << 16);
    pkg.layer.out_dtype    |= (uint16_t)LITENPU_LAYER_SPACE_OUT_ONCHIP;
    pkg.layer.out_arena_off = 65536u;
    seal_pkg_crc(&pkg);
    if (expect_bounds_err(dev, &pkg, LITENPU_FALLBACK_AUTO_CPU, "onchip_out_oob")) {
        litenpu_close(dev);
        return 14;
    }

    /* 9. Package ABI / simd_k / trailer gates. */
    init_valid_gemm_pkg(&pkg);
    pkg.hdr.abi_version = 3u; /* legacy v3 package (reserved_u8 meaning differs) */
    seal_pkg_crc(&pkg);
    rc = litenpu_runner_create(dev, &pkg, sizeof(pkg), NULL, &runner);
    if (rc != LITENPU_ERR_BAD_ABI || runner != NULL) {
        fprintf(stderr, "FAIL: legacy v3 package expected BAD_ABI, got rc=%d\n", rc);
        litenpu_close(dev);
        return 15;
    }

    init_valid_gemm_pkg(&pkg);
    pkg.hdr.flags = (pkg.hdr.flags & ~(0xFFu << LITENPU_PKG_FLAGS_SIMD_K_SHIFT)) | (4u << LITENPU_PKG_FLAGS_SIMD_K_SHIFT);
    seal_pkg_crc(&pkg);
    rc = litenpu_runner_create(dev, &pkg, sizeof(pkg), NULL, &runner);
    if (rc != LITENPU_ERR_HW_CAPS_MISMATCH || runner != NULL) {
        fprintf(stderr, "FAIL: simd_k mismatch expected HW_CAPS_MISMATCH, got rc=%d\n", rc);
        litenpu_close(dev);
        return 16;
    }

    init_valid_gemm_pkg(&pkg);
    pkg.hdr.flags &= ~(0xFFu << LITENPU_PKG_FLAGS_SIMD_K_SHIFT); /* simd_k = 0: wildcard accepted */
    seal_pkg_crc(&pkg);
    rc = litenpu_runner_create(dev, &pkg, sizeof(pkg), NULL, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL: simd_k wildcard expected OK, got rc=%d\n", rc);
        litenpu_close(dev);
        return 17;
    }
    litenpu_runner_destroy(runner);
    runner = NULL;

    /* Truncated trailer: 3 declared bindings but buffer ends before the trailer -> PKG_TRUNCATED (never 1-in/1-out). */
    init_valid_gemm_pkg(&pkg);
    pkg.hdr.reserved_u8 = 3u;
    seal_pkg_crc(&pkg);
    rc = litenpu_runner_create(dev, &pkg, sizeof(pkg) - 64u, NULL, &runner);
    if (rc != LITENPU_ERR_PKG_TRUNCATED || runner != NULL) {
        fprintf(stderr, "FAIL: truncated trailer expected PKG_TRUNCATED, got rc=%d\n", rc);
        litenpu_close(dev);
        return 18;
    }

    /* reserved_u8 >= 128 (previously sign-extended) is rejected as PKG_TRUNCATED. */
    init_valid_gemm_pkg(&pkg);
    pkg.hdr.reserved_u8 = 128u;
    seal_pkg_crc(&pkg);
    rc = litenpu_runner_create(dev, &pkg, sizeof(pkg), NULL, &runner);
    if (rc != LITENPU_ERR_PKG_TRUNCATED || runner != NULL) {
        fprintf(stderr, "FAIL: reserved_u8=128 expected PKG_TRUNCATED, got rc=%d\n", rc);
        litenpu_close(dev);
        return 19;
    }

    printf("PASS bounds_negative_all\n");
    litenpu_close(dev);
    return 0;
}
"""


class TestV4Step2DriverBaremetal(unittest.TestCase):
    """Fast (< 15s) canonical Step 2 verification for freestanding C99 driver & bare-metal demos."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("test_step2_unit")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_freestanding_headers_and_zero_malloc_rv32_audit(self) -> None:
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())

        scan_files = (
            sorted(inc_dir.glob("*.h"))
            + sorted(int_dir.glob("*.h"))
            + sorted(com_dir.glob("*.h"))
            + sorted(com_dir.glob("*.c"))
        )
        self.assertGreaterEqual(len(scan_files), 10)

        sys_inc_re = re.compile(r"^\s*#\s*include\s*<([^>]+)>", re.MULTILINE)
        loc_inc_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)

        for path in scan_files:
            raw = path.read_text(encoding="utf-8")
            stripped = _strip_c_comments_and_strings(raw)
            if path.name == "litenpu_types.h":
                stripped = re.sub(
                    r"#\s*ifdef\s+__KERNEL__.*?#\s*else\b",
                    "#else",
                    stripped,
                    flags=re.DOTALL,
                )

            for hdr in sys_inc_re.findall(stripped):
                self.assertIn(
                    hdr.strip(),
                    _ALLOWED_FREESTANDING_SYSTEM_HEADERS,
                    f"Non-freestanding system header <{hdr}> found in {path}",
                )

            for loc in loc_inc_re.findall(stripped):
                self.assertTrue(
                    loc.startswith("litenpu_"),
                    f"Unexpected local #include \"{loc}\" in {path}",
                )

            heap_hits = _FORBIDDEN_HEAP_IDENT_RE.findall(stripped)
            self.assertEqual(
                heap_hits,
                [],
                f"Forbidden heap allocator symbol(s) {heap_hits} found in {path}",
            )

        rv_gcc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        if rv_gcc is None or rv_nm is None:
            self.skipTest("riscv64-unknown-elf-gcc / riscv64-unknown-elf-nm not found on PATH")

        obj_dir = self._work_root / "rv32_audit_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        c_sources = sorted(com_dir.glob("*.c")) + [bak_dir / "backend_baremetal.c"]

        def _compile_rv32(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = obj_dir / f"{src.stem}.o"
            cmd = [
                rv_gcc,
                "-std=c99",
                "-ffreestanding",
                "-march=rv32im",
                "-mabi=ilp32",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{int_dir}",
                f"-I{com_dir}",
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

        obj_files: list[Path] = []
        with ThreadPoolExecutor(max_workers=len(c_sources)) as pool:
            for src, (obj, proc) in zip(c_sources, pool.map(_compile_rv32, c_sources)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"RV32 freestanding compile failed for {src.name}:\n{proc.stderr}",
                )
                obj_files.append(obj)

        nm_proc = subprocess.run(
            [rv_nm, "-u", *[str(o) for o in obj_files]],
            capture_output=True,
            text=True,
            check=True,
        )
        undef_syms: set[str] = set()
        for line in nm_proc.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "U":
                undef_syms.add(parts[1])

        bad_syms = sorted(undef_syms & _FORBIDDEN_NM_SYMBOLS)
        self.assertEqual(
            bad_syms,
            [],
            f"Forbidden heap/libc/64-bit-div undefined symbols in RV32 freestanding objects: {bad_syms}",
        )

    def test_baremetal_high_dram_arena_rv32_signed_litex_main_ram_no_overflow(self) -> None:
        """LiteX `generated/mem.h` emits `MAIN_RAM_BASE 0x40000000L` / `MAIN_RAM_SIZE 0x40000000` (signed).

        On RV32 the high-DRAM arena address must not be computed in signed `long` arithmetic
        (`0x40000000L + 0x40000000` overflows and trips GCC `-Werror=overflow`).
        """
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc")
        if rv_gcc is None:
            self.skipTest("riscv64-unknown-elf-gcc not found on PATH")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        src = Path(get_driver_backends_dir()) / "backend_baremetal.c"

        obj_dir = self._work_root / "rv32_signed_main_ram_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        # `MAIN_RAM_BASE` / `MAIN_RAM_SIZE` spelled exactly like LiteX-generated `mem.h` (signed `long` / `int`).
        for ram_size in ("0x40000000", "0x20000000"):
            with self.subTest(main_ram_size=ram_size):
                obj = obj_dir / f"backend_baremetal_{ram_size}.o"
                cmd = [
                    rv_gcc,
                    "-std=c99",
                    "-ffreestanding",
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-O1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DMAIN_RAM_BASE=0x40000000L",
                    f"-DMAIN_RAM_SIZE={ram_size}",
                    f"-I{inc_dir}",
                    f"-I{int_dir}",
                    f"-I{com_dir}",
                    "-c",
                    str(src),
                    "-o",
                    str(obj),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"RV32 compile with signed LiteX MAIN_RAM_SIZE={ram_size} failed:\n{proc.stderr}",
                )

    def test_mock_multicore_4gb_and_demo_suite_0ulp(self) -> None:
        host_gcc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(host_gcc, "Host C compiler (CC / gcc) must be installed")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        suite_dir = _REPO_ROOT / "demo" / "app_common"

        mock_dir = self._work_root / "mock_harness"
        mock_dir.mkdir(parents=True, exist_ok=True)
        harness_c = mock_dir / "harness_main.c"
        harness_bin = mock_dir / "harness_main"
        harness_c.write_text(_MOCK_HARNESS_C, encoding="utf-8")

        sources = (
            [harness_c]
            + sorted(com_dir.glob("*.c"))
            + [
                bak_dir / "mock_tile_exec.c",
                bak_dir / "backend_mock.c",
                suite_dir / "litenpu_demo_suite.c",
            ]
        )

        def _compile_host(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = mock_dir / f"{src.stem}.o"
            is_backend = src.parent == bak_dir
            cmd = [
                host_gcc,
                "-std=gnu99" if is_backend else "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-pthread",
                f"-I{inc_dir}",
                f"-I{int_dir}",
                f"-I{com_dir}",
                f"-I{bak_dir}",
                f"-I{suite_dir}",
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

        host_objs: list[Path] = []
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            for src, (obj, proc) in zip(sources, pool.map(_compile_host, sources)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Host mock harness compile failed for {src.name}:\n{proc.stderr}",
                )
                host_objs.append(obj)

        comp = subprocess.run(
            [
                host_gcc,
                "-fsanitize=address,undefined",
                "-pthread",
                *[str(o) for o in host_objs],
                "-o",
                str(harness_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"Host mock harness link failed:\n{comp.stderr}")

        run_env = _tool_env()
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        run = subprocess.run([str(harness_bin)], env=run_env, capture_output=True, text=True, timeout=15, check=False)
        self.assertEqual(
            run.returncode,
            0,
            f"Mock 2-core >4GB + fault-recovery harness failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS cores=2 passed=4", run.stdout)

    def test_baremetal_demo_build_and_cpuless_wishbone_doorbell(self) -> None:
        if not _has_boards_repo():
            self.skipTest("Sibling 'boards' repository is not available")
        env = _tool_env()
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=env.get("PATH"))
        if rv_gcc is None or rv_nm is None:
            self.skipTest("riscv64-unknown-elf-gcc / riscv64-unknown-elf-nm not found on PATH")

        # 1) Run Mode 3b CPU-less Wishbone Master doorbell --sim (< 600 cycles, 0-ULP)
        # and bare-metal 2-core demo bundle build concurrently.
        doorbell_py = _REPO_ROOT / "demo" / "baremetal" / "hw_wishbone_doorbell_demo.py"
        soc_dir = self._work_root / "soc_2c"
        target_py = _REPO_ROOT / "targets" / "xc7k70t_litenpu_baremetal.py"
        elab_proc = subprocess.run(
            [
                sys.executable,
                str(target_py),
                "--build",
                "--no-compile-gateware",
                "--num-cores",
                "2",
                "--features",
                "CORE_BASE",
                "--output-dir",
                str(soc_dir),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            elab_proc.returncode,
            0,
            f"Fast 2-core bare-metal SoC elaboration failed:\n{elab_proc.stdout}\n{elab_proc.stderr}",
        )

        bundle_dir = self._work_root / "bm_bundle"
        build_sh = _REPO_ROOT / "demo" / "baremetal" / "build.sh"
        bm_env = dict(env)
        bm_env.setdefault("MAKEFLAGS", f"-j{os.cpu_count() or 4}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            sim_fut = pool.submit(
                subprocess.run,
                [sys.executable, str(doorbell_py), "--sim", "--max-cycles", "600"],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            bm_fut = pool.submit(
                subprocess.run,
                [
                    "bash",
                    str(build_sh),
                    "--reuse-soc-dir",
                    str(soc_dir),
                    "--output-dir",
                    str(bundle_dir),
                ],
                cwd=str(_REPO_ROOT),
                env=bm_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            sim_proc = sim_fut.result()
            bm_proc = bm_fut.result()

        self.assertEqual(
            sim_proc.returncode,
            0,
            f"hw_wishbone_doorbell_demo.py --sim failed:\nSTDOUT:\n{sim_proc.stdout}\nSTDERR:\n{sim_proc.stderr}",
        )
        cyc_match = re.search(r"cycles=(\d+)|(\d+)\s*cycles", sim_proc.stdout, re.IGNORECASE)
        self.assertIsNotNone(cyc_match, f"Missing cycle count in output:\n{sim_proc.stdout}")
        sim_cycles = int(cyc_match.group(1) or cyc_match.group(2))
        self.assertLess(sim_cycles, 600)
        self.assertIn("0-ULP", sim_proc.stdout)

        self.assertEqual(
            bm_proc.returncode,
            0,
            f"demo/baremetal/build.sh failed:\nSTDOUT:\n{bm_proc.stdout}\nSTDERR:\n{bm_proc.stderr}",
        )

        demo_bin = bundle_dir / "demo_baremetal.bin"
        demo_elf = bundle_dir / "demo_baremetal.elf"
        boot_json = bundle_dir / "boot.json"

        self.assertTrue(demo_bin.is_file() and demo_bin.stat().st_size > 0, "demo_baremetal.bin missing/empty")
        self.assertTrue(demo_elf.is_file() and demo_elf.stat().st_size > 0, "demo_baremetal.elf missing/empty")
        self.assertTrue(boot_json.is_file() and boot_json.stat().st_size > 0, "boot.json missing/empty")

        boot_map = json.loads(boot_json.read_text(encoding="utf-8"))
        self.assertIsInstance(boot_map, dict)
        self.assertGreaterEqual(len(boot_map), 1)

        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=env.get("PATH"))
        self.assertIsNotNone(rv_nm)
        elf_nm = subprocess.run([rv_nm, str(demo_elf)], capture_output=True, text=True, check=True)
        elf_syms = {
            line.strip().split()[-1]
            for line in elf_nm.stdout.splitlines()
            if line.strip()
        }
        forbidden_elf_heap = {"malloc", "free", "calloc", "realloc", "sbrk", "_sbrk", "_malloc_r", "_sbrk_r"}
        leaked_heap = sorted(elf_syms & forbidden_elf_heap)
        self.assertEqual(
            leaked_heap,
            [],
            f"demo_baremetal.elf must contain 0 malloc/sbrk symbols, found: {leaked_heap}",
        )

    def test_runner_bounds_validation_negative_asan_ubsan(self) -> None:
        host_gcc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(host_gcc, "Host C compiler (CC / gcc) must be installed")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())

        neg_dir = self._work_root / "bounds_neg_harness"
        neg_dir.mkdir(parents=True, exist_ok=True)
        harness_c = neg_dir / "bounds_neg_main.c"
        harness_bin = neg_dir / "bounds_neg_main"
        harness_c.write_text(_BOUNDS_NEGATIVE_HARNESS_C, encoding="utf-8")

        sources = (
            [harness_c]
            + sorted(com_dir.glob("*.c"))
            + [
                bak_dir / "mock_tile_exec.c",
                bak_dir / "backend_mock.c",
            ]
        )

        def _compile_host(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = neg_dir / f"{src.stem}.o"
            is_backend = src.parent == bak_dir
            cmd = [
                host_gcc,
                "-std=gnu99" if is_backend else "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-pthread",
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

        host_objs: list[Path] = []
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            for src, (obj, proc) in zip(sources, pool.map(_compile_host, sources)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Bounds negative harness compile failed for {src.name}:\n{proc.stderr}",
                )
                host_objs.append(obj)

        comp = subprocess.run(
            [
                host_gcc,
                "-fsanitize=address,undefined",
                "-pthread",
                *[str(o) for o in host_objs],
                "-o",
                str(harness_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"Bounds negative harness link failed:\n{comp.stderr}")

        run_env = dict(os.environ)
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        run = subprocess.run(
            [str(harness_bin)],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"Runner negative bounds test failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS bounds_negative_all", run.stdout)

    def test_stage1a_device_info_stats_watchdog_bw_cap_and_baremetal_profile(self) -> None:
        host_gcc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(host_gcc, "Host C compiler (CC / gcc) must be installed")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())

        s1a_dir = self._work_root / "stage1a_harness"
        s1a_dir.mkdir(parents=True, exist_ok=True)
        harness_c = s1a_dir / "stage1a_main.c"
        harness_bin = s1a_dir / "stage1a_main"

        harness_src = r"""
#include <stdio.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

/* Ensure sizeof(litenpu_sched_job_slot_t) == 48 and sizeof(litenpu_pkg_io_binding_t) == 64 */
LITENPU_STATIC_ASSERT(sizeof(litenpu_sched_job_slot_t) == 48u, job_slot_48);
LITENPU_STATIC_ASSERT(sizeof(litenpu_pkg_io_binding_t) == 64u, io_binding_64);

/* Custom wrapper backend over mock to test async in-flight jobs, bw cap & progress watchdog. */
typedef struct {
    void     *inner_bctx;
    uint64_t  fake_now_us;
    uint32_t  hold_mask;          /* Bit c = 1: core c holds rptr/completed_seq (simulates in-flight) */
    uint32_t  hold_rptr[LITENPU_MAX_CORES];
    uint32_t  hold_seq[LITENPU_MAX_CORES];
    uint32_t  prog_perf_mask;     /* Bit c = 1: core c advances PERF_CYCLES on read (progressing) */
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
    if ((w->hold_mask & (1u << core_id)) != 0u && reg_offset == LITENPU_REG_CMDQ_WPTR) {
        /* Suppress mock synchronous stepping while core is held in-flight. */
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
    w->fake_now_us += 1000ULL; /* Advance 1ms per check so waits bound deterministically */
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

int main(void)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_t *dev = NULL;
    litenpu_device_info_t info;
    litenpu_device_stats_t dstats;
    litenpu_sched_stats_t sstats;
    litenpu_bo_t *bo = NULL;
    litenpu_hw_tile_desc_t descs[4];
    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t bld;
    litenpu_core_caps_t caps0;
    litenpu_submit_opts_t opts;
    litenpu_fence_t f1, f2;
    wrap_ctx_t wctx;
    void *inner_bctx = NULL;
    uint32_t i;
    int rc;

    /* Verify LITENPU_PROFILE_BAREMETAL defaults */
    if (LITENPU_DEFAULT_MAX_DEVICES != 1u || LITENPU_DEFAULT_BO_SLOTS != 64u ||
        LITENPU_DEFAULT_JOB_SLOTS != 32u || LITENPU_DEFERRED_QUEUE_CAP != 4u ||
        LITENPU_DEFERRED_DESC_CAP != 0u) {
        fprintf(stderr, "FAIL: baremetal profile constants mismatch\n");
        return 1;
    }

    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open("mock://?cores=2&features=0x1f&onchip_kb=64", NULL, &inner_bctx);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: mock open rc=%d\n", rc);
        return 2;
    }
    memset(&wctx, 0, sizeof(wctx));
    wctx.inner_bctx = inner_bctx;

    litenpu_device_cfg_init_default(&cfg);
    if (cfg.watchdog_stall_ms != 0u || cfg.max_inflight_dma_cores != 0u) {
        fprintf(stderr, "FAIL: cfg defaults non-zero\n");
        g_inner_ops->close(inner_bctx);
        return 3;
    }
    cfg.watchdog_stall_ms      = 25u;
    cfg.max_inflight_dma_cores = 1u;

    rc = litenpu_open_with_backend(&g_wrap_ops, &wctx, false, &cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open_with_backend rc=%d\n", rc);
        g_inner_ops->close(inner_bctx);
        return 4;
    }

    /* 1. Test litenpu_get_device_info & mem_free_bytes tracking */
    rc = litenpu_get_device_info(dev, &info);
    if (rc != LITENPU_OK || info.abi_version != LITENPU_HW_ABI_VERSION || info.drv_version == 0u ||
        info.num_cores != 2u || info.tile_m != 16u || info.onchip_total_bytes != 131072ULL ||
        strcmp(info.name, "wrap_mock") != 0) {
        fprintf(stderr, "FAIL: get_device_info mismatch rc=%d name=%s\n", rc, info.name);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 5;
    }
    {
        uint64_t free_before = info.mem_free_bytes;
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 4096u, &bo);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: bo_alloc rc=%d\n", rc);
            litenpu_close(dev);
            g_inner_ops->close(inner_bctx);
            return 6;
        }
        (void)litenpu_get_device_info(dev, &info);
        if (info.mem_free_bytes + 4096ULL != free_before) {
            fprintf(stderr, "FAIL: mem_free_bytes did not decrease\n");
            litenpu_bo_free(dev, bo);
            litenpu_close(dev);
            g_inner_ops->close(inner_bctx);
            return 7;
        }
        litenpu_bo_free(dev, bo);
        (void)litenpu_get_device_info(dev, &info);
        if (info.mem_free_bytes != free_before) {
            fprintf(stderr, "FAIL: mem_free_bytes did not restore\n");
            litenpu_close(dev);
            g_inner_ops->close(inner_bctx);
            return 8;
        }
    }

    /* Build a minimal valid NOP_FENCE graph */
    (void)litenpu_get_core_caps(dev, 0u, &caps0);
    (void)litenpu_cmd_graph_init(&graph, descs, 4u, NULL, 0u);
    (void)litenpu_cmd_builder_init_graph(&bld, &caps0, &graph);
    (void)litenpu_emit_nop_fence(&bld, true);
    (void)litenpu_cmd_graph_finalize(&graph, true);

    /* 2. Test O(1) free-list + retired FIFO recycling (>32 jobs on 32-slot pool) */
    litenpu_submit_opts_init_default(&opts);
    for (i = 0u; i < 80u; ++i) {
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &f1);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: submit %u rc=%d\n", i, rc);
            litenpu_close(dev);
            g_inner_ops->close(inner_bctx);
            return 9;
        }
        rc = litenpu_wait(dev, f1, 50u);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: wait %u rc=%d\n", i, rc);
            litenpu_close(dev);
            g_inner_ops->close(inner_bctx);
            return 10;
        }
    }

    (void)litenpu_get_device_stats(dev, &dstats);
    (void)litenpu_get_sched_stats(dev, &sstats);
    if (dstats.completed_jobs != 80ULL || dstats.active_jobs != 0u ||
        dstats.peak_qdepth == 0u || sstats.cores[0].peak_active_jobs == 0u) {
        fprintf(stderr, "FAIL: stats mismatch comp=%llu active=%u pq=%u paj=%u\n",
                (unsigned long long)dstats.completed_jobs, dstats.active_jobs,
                dstats.peak_qdepth, sstats.cores[0].peak_active_jobs);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 11;
    }

    /* 3. Test max_inflight_dma_cores=1: hold both cores at current rptr/seq, submit 2 jobs -> both go to same core! */
    for (i = 0u; i < 2u; ++i) {
        wctx.hold_rptr[i] = g_inner_ops->reg_read32(inner_bctx, i, LITENPU_REG_CMDQ_RPTR);
        wctx.hold_seq[i]  = g_inner_ops->reg_read32(inner_bctx, i, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    }
    wctx.hold_mask      = 0x3u;
    wctx.prog_perf_mask = 0x3u; /* Making progress so wait doesn't reset */
    litenpu_submit_opts_init_default(&opts);
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &f1);
    rc |= litenpu_submit_graph(dev, &graph, NULL, &opts, &f2);
    if (rc != LITENPU_OK || f1.core_id != f2.core_id) {
        fprintf(stderr, "FAIL: bw cap failed rc=%d c1=%u c2=%u\n", rc, f1.core_id, f2.core_id);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 12;
    }

    /* 4a. Progress-based watchdog: wait expires while PERF_CYCLES advances -> TIMEOUT, 0 resets! */
    rc = litenpu_wait(dev, f1, 10u);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_ERR_HAL_TIMEOUT || dstats.watchdog_resets != 0u) {
        fprintf(stderr, "FAIL: progress wait expected TIMEOUT & 0 resets, got rc=%d resets=%u\n",
                rc, dstats.watchdog_resets);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 13;
    }

    /* 4b. Progress-based watchdog: stop progress, wait past watchdog_stall_ms (25ms) -> resets core! */
    wctx.prog_perf_mask = 0u;
    rc = litenpu_wait(dev, f1, 30u);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_ERR_HAL_TIMEOUT || dstats.watchdog_resets != 1u) {
        fprintf(stderr, "FAIL: stalled wait expected TIMEOUT & 1 reset, got rc=%d resets=%u\n",
                rc, dstats.watchdog_resets);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 14;
    }

    /* 5. Test litenpu_device_reset (clears all cores cleanly without incrementing watchdog_resets) */
    wctx.hold_mask = 0u;
    rc = litenpu_device_reset(dev);
    (void)litenpu_get_device_stats(dev, &dstats);
    if (rc != LITENPU_OK || dstats.watchdog_resets != 1u || dstats.active_jobs != 0u) {
        fprintf(stderr, "FAIL: device_reset rc=%d resets=%u active=%u\n",
                rc, dstats.watchdog_resets, dstats.active_jobs);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 15;
    }

    /* Post-reset job executes cleanly */
    rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &f1);
    if (rc == LITENPU_OK) {
        rc = litenpu_wait(dev, f1, 50u);
    }
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: post device_reset run rc=%d\n", rc);
        litenpu_close(dev);
        g_inner_ops->close(inner_bctx);
        return 16;
    }

    printf("PASS stage1a_all\n");
    litenpu_close(dev);
    g_inner_ops->close(inner_bctx);
    return 0;
}
"""
        harness_c.write_text(harness_src, encoding="utf-8")

        sources = (
            [harness_c]
            + sorted(com_dir.glob("*.c"))
            + [
                bak_dir / "mock_tile_exec.c",
                bak_dir / "backend_mock.c",
            ]
        )

        def _compile_host(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = s1a_dir / f"{src.stem}.o"
            is_backend = src.parent == bak_dir
            cmd = [
                host_gcc,
                "-std=gnu99" if is_backend else "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-pthread",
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

        host_objs: list[Path] = []
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            for src, (obj, proc) in zip(sources, pool.map(_compile_host, sources)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Stage1A harness compile failed for {src.name}:\n{proc.stderr}",
                )
                host_objs.append(obj)

        comp = subprocess.run(
            [
                host_gcc,
                "-fsanitize=address,undefined",
                "-pthread",
                *[str(o) for o in host_objs],
                "-o",
                str(harness_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"Stage1A harness link failed:\n{comp.stderr}")

        run_env = dict(os.environ)
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        run = subprocess.run(
            [str(harness_bin)],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"Stage1A harness failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS stage1a_all", run.stdout)


if __name__ == "__main__":
    unittest.main()
