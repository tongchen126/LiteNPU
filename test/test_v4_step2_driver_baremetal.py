#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical v4 Step 2 unit tests: freestanding C99 driver, >4GB multi-core mock & bare-metal demos."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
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

import numpy as np
from onnx import helper
import struct

from litenpu.common import (
    DType,
    HardwareConfig,
    HWFeature,
    compute_crc32,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    compute_layer_ops,
    parse_package,
    quantize_input_nchw_to_nhwc,
    plan_payload as pp,
    plan_schema as ps,
)
from test.harness import OnnxQDQGraphBuilder
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"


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


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve a make source variable from canonical ``driver/sources.mk``.

    The driver's source manifest is the single source of truth for split modules (for example
    ``litenpu_exec_{core,io,shape_cache,async,error}.c`` and the mock/baremetal backends), so
    probes compiled here track it without duplicating hardcoded C source lists.
    """
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"canonical driver source manifest missing: {_SOURCES_MK}")
    clean_lines: list[str] = []
    for raw in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            clean_lines.append("")
        else:
            clean_lines.append(raw.split("#", 1)[0])
    text = "\n".join(clean_lines).replace("\\\n", " ")
    match = re.search(
        rf"(?m)^\s*{re.escape(var_name)}\s*(?::=|\+=|=)\s*(.*)$",
        text,
    )
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    expr = match.group(1).strip().replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))

    def _expand_wildcard(m: re.Match[str]) -> str:
        pattern = m.group(1)
        expanded = sorted(glob.glob(pattern))
        if not expanded:
            raise AssertionError(f"{var_name} wildcard matched no sources: {pattern}")
        return " ".join(expanded)

    expr = re.sub(r"\$\(wildcard\s+([^()]+)\)", _expand_wildcard, expr)
    expr = re.sub(
        r"\$\(sort\s+([^()]*)\)",
        lambda m: " ".join(sorted(m.group(1).split())),
        expr,
    )
    sources: list[Path] = []
    for token in expr.split():
        path = Path(token)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {path}")
        if path not in sources:
            sources.append(path)
    if not sources:
        raise AssertionError(f"{_SOURCES_MK} missing non-empty {var_name}")
    return sources


def _driver_common_c_sources() -> list[Path]:
    return _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")


def _driver_mock_backend_c_sources() -> list[Path]:
    return _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")


def _driver_baremetal_backend_sources() -> list[Path]:
    return _manifest_sources("LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS")


_MOCK_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"
#include "litenpu_demo_suite.h"
#include "dma_pkg.h"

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
    litenpu_runner_t *dma_runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_demo_summary_t summary;
    litenpu_sched_stats_t stats_before;
    litenpu_sched_stats_t stats_after;
    uint8_t dma_in[G_DMA_PKG_IN_BYTES];
    uint8_t dma_out[G_DMA_PKG_OUT_BYTES];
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

    /* Fault-inject DMA watchdog timeout on Core 1 and verify isolated soft_reset recovery
     * using a compiler-generated v6 DMA2D Slice package executed via the public runner. */
    memset(dma_in, 0x3Cu, sizeof(dma_in));
    memset(dma_out, 0, sizeof(dma_out));
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.preferred_core = 1u;
    rc = litenpu_runner_create(dev, g_dma_pkg, sizeof(g_dma_pkg), &rcfg, &dma_runner);
    if (rc != LITENPU_OK || dma_runner == NULL) {
        fprintf(stderr, "FAIL: dma runner create rc=%d\n", rc);
        litenpu_close(dev);
        return 29;
    }
    if (litenpu_runner_num_inputs(dma_runner) != 1u ||
        litenpu_runner_num_outputs(dma_runner) != 1u ||
        !litenpu_runner_is_pure_hw_single_seg(dma_runner)) {
        fprintf(stderr, "FAIL: dma runner metadata mismatch\n");
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 29;
    }

    rc = litenpu_get_sched_stats(dev, &stats_before);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_get_sched_stats before rc=%d\n", rc);
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 30;
    }

    rc = litenpu_mock_inject_error(dev, 1u, LITENPU_STATUS_DMA_TIMEOUT, 0u);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_mock_inject_error rc=%d\n", rc);
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 31;
    }

    rc = litenpu_runner_run(dma_runner, dma_in, sizeof(dma_in), dma_out, sizeof(dma_out), NULL);
    if (rc != LITENPU_ERR_HAL_TIMEOUT) {
        fprintf(stderr, "FAIL: expected LITENPU_ERR_HAL_TIMEOUT (%d), got %d\n",
                LITENPU_ERR_HAL_TIMEOUT, rc);
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 32;
    }

    rc = litenpu_get_sched_stats(dev, &stats_after);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_get_sched_stats after rc=%d\n", rc);
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 33;
    }
    if (stats_after.cores[1].watchdog_resets <= stats_before.cores[1].watchdog_resets ||
        stats_after.cores[0].watchdog_resets != stats_before.cores[0].watchdog_resets) {
        fprintf(stderr, "FAIL: watchdog isolation mismatch c0=%u->%u c1=%u->%u\n",
                stats_before.cores[0].watchdog_resets, stats_after.cores[0].watchdog_resets,
                stats_before.cores[1].watchdog_resets, stats_after.cores[1].watchdog_resets);
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 34;
    }

    /* Post-recovery dispatch on Core 1 + full 0-ULP re-verification. */
    memset(dma_out, 0, sizeof(dma_out));
    rc = litenpu_runner_run(dma_runner, dma_in, sizeof(dma_in), dma_out, sizeof(dma_out), NULL);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: post-reset runner run on core 1 rc=%d\n", rc);
        litenpu_runner_destroy(dma_runner);
        litenpu_close(dev);
        return 35;
    }
    litenpu_runner_destroy(dma_runner);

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
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

#define HARNESS_MAX_LINE             4096
#define HARNESS_MAX_TOKENS           16
#define HARNESS_STATIC_STAGING_BYTES 4096u
#define HARNESS_STATIC_STAGING_ALIGN 64u
#define HARNESS_GUARD_BYTES          64u
#define HARNESS_GUARD_BYTE           0xA5u
#define HARNESS_SENTINEL_BYTE        0xAAu
#define HARNESS_WAIT_TIMEOUT_MS      1000u
#define HARNESS_POLL_SPIN_LIMIT      1000u
#define HARNESS_VALID_MIN_TOKENS     12
#define HARNESS_REJECT_MIN_TOKENS    5
#define HARNESS_EXIT_OK              0
#define HARNESS_EXIT_FAIL            1
#define HARNESS_EXIT_USAGE           2
#define HARNESS_EXIT_MANIFEST        3

static uint8_t g_harness_static_staging[HARNESS_STATIC_STAGING_BYTES]
    __attribute__((aligned(HARNESS_STATIC_STAGING_ALIGN)));

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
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

static void fill_bytes(void *dst, uint8_t value, size_t len)
{
    uint8_t *p = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < len; ++i) {
        p[i] = value;
    }
}

static int all_byte(const void *src, uint8_t value, size_t len)
{
    const uint8_t *p = (const uint8_t *)src;
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (p[i] != value) {
            return 0;
        }
    }
    return 1;
}

static int compare_output(const char *label, const uint8_t *got,
                          const uint8_t *exp, size_t len)
{
    size_t i;
    size_t mismatches = 0u;
    size_t first = len;
    for (i = 0u; i < len; ++i) {
        if (got[i] != exp[i]) {
            if (first == len) {
                first = i;
            }
            ++mismatches;
        }
    }
    if (mismatches != 0u) {
        fprintf(stderr,
                "FAIL[%s]: output mismatch count=%zu first=%zu got=0x%02x exp=0x%02x\n",
                label, mismatches, first, (unsigned)got[first], (unsigned)exp[first]);
        return 0;
    }
    return 1;
}

static int check_stats(const char *label, const litenpu_run_stats_t *st,
                       uint32_t exp_layers, uint32_t exp_hw_layers,
                       uint32_t exp_cpu_layers, uint64_t exp_logical_ops,
                       uint64_t exp_padded_ops)
{
    if (st->total_layers != exp_layers ||
        st->hw_layers != exp_hw_layers ||
        st->cpu_fallback_layers != exp_cpu_layers ||
        st->logical_ops != exp_logical_ops ||
        st->padded_ops != exp_padded_ops ||
        st->hw_cycles == 0ULL) {
        fprintf(stderr,
                "FAIL[%s]: stats layers=%u/%u hw=%u/%u cpu=%u/%u "
                "logical=%llu/%llu padded=%llu/%llu hw_cycles=%llu\n",
                label, st->total_layers, exp_layers,
                st->hw_layers, exp_hw_layers,
                st->cpu_fallback_layers, exp_cpu_layers,
                (unsigned long long)st->logical_ops,
                (unsigned long long)exp_logical_ops,
                (unsigned long long)st->padded_ops,
                (unsigned long long)exp_padded_ops,
                (unsigned long long)st->hw_cycles);
        return 0;
    }
    return 1;
}

static int check_guard(const char *label, const uint8_t *out_buf, uint32_t out_bytes)
{
    if (!all_byte(out_buf + out_bytes, HARNESS_GUARD_BYTE, (size_t)HARNESS_GUARD_BYTES)) {
        fprintf(stderr, "FAIL[%s]: output guard bytes overwritten\n", label);
        return 0;
    }
    return 1;
}

static int poll_session_until_done(litenpu_session_t *sess, litenpu_async_handle_t handle)
{
    uint32_t spins;
    int rc = LITENPU_POLL_PENDING;
    for (spins = 0u; spins < HARNESS_POLL_SPIN_LIMIT; ++spins) {
        rc = litenpu_session_poll(sess, handle);
        if (rc != LITENPU_POLL_PENDING) {
            break;
        }
    }
    return rc;
}

static int run_valid_case(const char *uri, const char *pkg_path,
                          const char *in_fp32_path, const char *in_q_path,
                          const char *sess_expected_path, const char *runner_expected_path,
                          uint32_t exp_layers, uint32_t exp_hw_layers,
                          uint32_t exp_cpu_layers, uint64_t exp_logical_ops,
                          uint64_t exp_padded_ops, int failures)
{
    size_t pkg_len = 0u;
    size_t in_fp32_len = 0u;
    size_t in_q_len = 0u;
    size_t sess_exp_len = 0u;
    size_t runner_exp_len = 0u;
    uint8_t *pkg = NULL;
    uint8_t *in_fp32 = NULL;
    uint8_t *in_q = NULL;
    uint8_t *sess_exp = NULL;
    uint8_t *runner_exp = NULL;
    uint8_t *out_buf = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_info;
    litenpu_io_info_t runner_in_info, runner_out_info;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t inv, outv;
    litenpu_async_handle_t ah;
    litenpu_run_stats_t stats;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    uint32_t num_layers = 0u;
    uint32_t hw_layers = 0u;
    uint32_t cpu_layers = 0u;
    uint32_t arena_bytes = 0u;
    int rc;
    int ok = 0;

    pkg = read_file_bytes(pkg_path, &pkg_len);
    in_fp32 = read_file_bytes(in_fp32_path, &in_fp32_len);
    in_q = read_file_bytes(in_q_path, &in_q_len);
    sess_exp = read_file_bytes(sess_expected_path, &sess_exp_len);
    runner_exp = read_file_bytes(runner_expected_path, &runner_exp_len);
    if (pkg == NULL || in_fp32 == NULL || in_q == NULL ||
        sess_exp == NULL || runner_exp == NULL) {
        fprintf(stderr, "FAIL: valid fixture read\n");
        goto cleanup_valid;
    }
    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: valid open %s rc=%d\n", uri, rc);
        goto cleanup_valid;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = false; /* host-less static profile: borrow fixture blob */
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    if (rc != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL: valid model load rc=%d\n", rc);
        goto cleanup_valid;
    }
    memset(&minfo, 0, sizeof(minfo));
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_layers == 0u || minfo.num_inputs != 1u || minfo.num_outputs != 1u ||
        minfo.total_arena_bytes == 0ULL) {
        fprintf(stderr, "FAIL: model info layers=%u in=%u out=%u arena=%llu\n",
                minfo.num_layers, minfo.num_inputs, minfo.num_outputs,
                (unsigned long long)minfo.total_arena_bytes);
        goto cleanup_valid;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK ||
        in_info.byte_size == 0u || out_info.byte_size == 0u ||
        in_info.ndim != 4u || in_info.layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
        in_info.name[0] == '\0') {
        fprintf(stderr, "FAIL: model v6 IO metadata\n");
        goto cleanup_valid;
    }
    if (in_info.dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        out_info.dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        in_fp32_len != (size_t)in_info.byte_size * sizeof(float) ||
        in_q_len != (size_t)in_info.byte_size ||
        sess_exp_len != (size_t)out_info.byte_size ||
        runner_exp_len != (size_t)out_info.byte_size) {
        fprintf(stderr,
                "FAIL: valid fixture sizes/dtypes in_fp32=%zu in_q=%zu sess=%zu runner=%zu\n",
                in_fp32_len, in_q_len, sess_exp_len, runner_exp_len);
        goto cleanup_valid;
    }
    litenpu_session_cfg_init_default(&scfg);
    /* Host-less static profile: callers provide the session staging buffer. */
    scfg.static_staging_buf = g_harness_static_staging;
    scfg.static_staging_bytes = sizeof(g_harness_static_staging);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "FAIL: session create\n");
        goto cleanup_valid;
    }
    out_buf = (uint8_t *)calloc((size_t)out_info.byte_size + (size_t)HARNESS_GUARD_BYTES, 1u);
    if (out_buf == NULL) {
        fprintf(stderr, "FAIL: fixture calloc\n");
        goto cleanup_valid;
    }
    fill_bytes(out_buf + out_info.byte_size, HARNESS_GUARD_BYTE, (size_t)HARNESS_GUARD_BYTES);

    litenpu_tensor_view_init(&inv);
    inv.data = in_fp32;
    inv.dtype = (uint8_t)LITENPU_DTYPE_FP32;
    inv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    inv.ndim = 4u;
    inv.shape[0] = in_info.shape[0];
    inv.shape[1] = in_info.shape[1];
    inv.shape[2] = in_info.shape[2];
    inv.shape[3] = in_info.shape[3];
    litenpu_tensor_view_init(&outv);
    outv.data = out_buf;
    outv.dtype = out_info.dtype;
    outv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    outv.ndim = 4u;
    outv.shape[0] = out_info.shape[0];
    outv.shape[1] = out_info.shape[1];
    outv.shape[2] = out_info.shape[2];
    outv.shape[3] = out_info.shape[3];

    /* Preserve argument/count negatives before real execution. */
    fill_bytes(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size);
    memset(&stats, (int)HARNESS_SENTINEL_BYTE, sizeof(stats));
    rc = litenpu_session_run(sess, NULL, 1u, &outv, 1u, &stats);
    if (rc != LITENPU_ERR_NULL_PTR ||
        strstr(litenpu_session_last_error(sess), "NULL") == NULL ||
        !all_byte(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size)) {
        fprintf(stderr, "FAIL: session_run NULL inputs expected NULL_PTR got rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess));
        goto cleanup_valid;
    }
    rc = litenpu_session_run(sess, &inv, 0u, &outv, 1u, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG ||
        strstr(litenpu_session_last_error(sess), "count mismatch") == NULL ||
        !all_byte(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size)) {
        fprintf(stderr, "FAIL: session_run input count mismatch expected INVALID_ARG got rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess));
        goto cleanup_valid;
    }
    rc = litenpu_session_run(sess, &inv, 1u, &outv, 2u, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG ||
        !all_byte(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size)) {
        fprintf(stderr, "FAIL: session_run output count mismatch expected INVALID_ARG got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rc = litenpu_session_run(NULL, &inv, 1u, &outv, 1u, &stats);
    if (rc != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: session_run NULL session expected NULL_PTR got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rc = litenpu_session_run_async(sess, &inv, 1u, &outv, 1u, NULL);
    if (rc != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: session_run_async NULL handle expected NULL_PTR got rc=%d\n", rc);
        goto cleanup_valid;
    }

    /* Real sync execution: 0-ULP against the clean-room emulator fixture. */
    fill_bytes(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size);
    memset(&stats, (int)HARNESS_SENTINEL_BYTE, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL[session_sync]: rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess));
        goto cleanup_valid;
    }
    if (litenpu_session_last_error(sess)[0] != '\0' ||
        !check_stats("session_sync", &stats, exp_layers, exp_hw_layers,
                     exp_cpu_layers, exp_logical_ops, exp_padded_ops) ||
        !compare_output("session_sync", out_buf, sess_exp, (size_t)out_info.byte_size) ||
        !check_guard("session_sync", out_buf, out_info.byte_size)) {
        goto cleanup_valid;
    }

    /* Real async execution: submit, poll to done, wait/unpack, 0-ULP. */
    fill_bytes(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size);
    memset(&ah, (int)HARNESS_SENTINEL_BYTE, sizeof(ah));
    memset(&stats, (int)HARNESS_SENTINEL_BYTE, sizeof(stats));
    rc = litenpu_session_run_async(sess, &inv, 1u, &outv, 1u, &ah);
    if (rc != LITENPU_OK || ah.handle_id == 0ULL) {
        fprintf(stderr, "FAIL[session_async]: submit rc=%d handle=%llu (%s)\n",
                rc, (unsigned long long)ah.handle_id, litenpu_session_last_error(sess));
        goto cleanup_valid;
    }
    rc = poll_session_until_done(sess, ah);
    if (rc != LITENPU_POLL_DONE) {
        fprintf(stderr, "FAIL[session_async]: poll expected DONE got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rc = litenpu_session_wait(sess, ah, HARNESS_WAIT_TIMEOUT_MS, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL[session_async]: wait rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess));
        goto cleanup_valid;
    }
    if (litenpu_session_last_error(sess)[0] != '\0' ||
        !check_stats("session_async", &stats, exp_layers, exp_hw_layers,
                     exp_cpu_layers, exp_logical_ops, exp_padded_ops) ||
        !compare_output("session_async", out_buf, sess_exp, (size_t)out_info.byte_size) ||
        !check_guard("session_async", out_buf, out_info.byte_size)) {
        goto cleanup_valid;
    }

    /* Runner metadata parity + real sync execution (raw NHWC quantized IO). */
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner) != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL: runner create\n");
        goto cleanup_valid;
    }
    if (litenpu_runner_num_inputs(runner) != 1u ||
        litenpu_runner_num_outputs(runner) != 1u ||
        litenpu_runner_get_input_info(runner, 0u, &runner_in_info) != LITENPU_OK ||
        litenpu_runner_get_output_info(runner, 0u, &runner_out_info) != LITENPU_OK ||
        memcmp(&in_info, &runner_in_info, sizeof(in_info)) != 0 ||
        memcmp(&out_info, &runner_out_info, sizeof(out_info)) != 0 ||
        litenpu_runner_get_pkg_summary(runner, &num_layers, &hw_layers,
                                       &cpu_layers, &arena_bytes) != LITENPU_OK ||
        num_layers != exp_layers || hw_layers != exp_hw_layers ||
        cpu_layers != exp_cpu_layers || arena_bytes == 0u ||
        !litenpu_runner_is_pure_hw_single_seg(runner) ||
        litenpu_runner_num_arena_slots(runner) != 1u) {
        fprintf(stderr,
                "FAIL: runner metadata summary layers=%u/%u hw=%u/%u cpu=%u/%u arena=%u pure=%u slots=%u\n",
                num_layers, exp_layers, hw_layers, exp_hw_layers,
                cpu_layers, exp_cpu_layers, arena_bytes,
                litenpu_runner_is_pure_hw_single_seg(runner) ? 1u : 0u,
                litenpu_runner_num_arena_slots(runner));
        goto cleanup_valid;
    }

    /* Preserve runner count/argument/byte-size negatives. */
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    fill_bytes(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size);
    rc = litenpu_runner_run_multi(runner, &rin, 0u, &rout, 1u, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: runner_run_multi input count 0 expected INVALID_ARG got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rin.data = in_q;
    rin.byte_size = (uint32_t)in_q_len;
    rout.data = out_buf;
    rout.byte_size = out_info.byte_size;
    rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 0u, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: runner_run_multi output count 0 expected INVALID_ARG got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rin.byte_size = in_info.byte_size - 1u;
    rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
    if (rc != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: runner_run input byte count expected INVALID_ARG got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rin.byte_size = in_info.byte_size;
    rout.byte_size = out_info.byte_size - 1u;
    rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
    if (rc != LITENPU_ERR_BOUNDS) {
        fprintf(stderr, "FAIL: runner_run output byte count expected BOUNDS got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rin.data = NULL;
    rout.byte_size = out_info.byte_size;
    rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
    if (rc != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: runner_run NULL input data expected NULL_PTR got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rout.data = NULL;
    rin.data = in_q;
    rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
    if (rc != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: runner_run NULL output data expected NULL_PTR got rc=%d\n", rc);
        goto cleanup_valid;
    }
    rc = litenpu_runner_run(NULL, in_q, in_q_len, out_buf, out_info.byte_size, &stats);
    if (rc != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "FAIL: runner_run NULL runner expected NULL_PTR got rc=%d\n", rc);
        goto cleanup_valid;
    }
    if (!all_byte(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size)) {
        fprintf(stderr, "FAIL: runner negative wrote output buffer\n");
        goto cleanup_valid;
    }

    fill_bytes(out_buf, HARNESS_SENTINEL_BYTE, (size_t)out_info.byte_size);
    memset(&stats, (int)HARNESS_SENTINEL_BYTE, sizeof(stats));
    rc = litenpu_runner_run(runner, in_q, in_q_len, out_buf, out_info.byte_size, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL[runner_run]: rc=%d\n", rc);
        goto cleanup_valid;
    }
    if (!check_stats("runner_run", &stats, exp_layers, exp_hw_layers,
                     exp_cpu_layers, exp_logical_ops, exp_padded_ops) ||
        !compare_output("runner_run", out_buf, runner_exp, (size_t)out_info.byte_size) ||
        !check_guard("runner_run", out_buf, out_info.byte_size)) {
        goto cleanup_valid;
    }

    printf("PASS VALID layers=%u in_bytes=%u out_bytes=%u logical_ops=%llu padded_ops=%llu\n",
           minfo.num_layers, in_info.byte_size, out_info.byte_size,
           (unsigned long long)exp_logical_ops, (unsigned long long)exp_padded_ops);
    ok = 1;

cleanup_valid:
    free(out_buf);
    free(in_fp32);
    free(in_q);
    free(sess_exp);
    free(runner_exp);
    if (runner != NULL) litenpu_runner_destroy(runner);
    if (sess != NULL) litenpu_session_destroy(sess);
    if (model != NULL) litenpu_model_destroy(model);
    if (dev != NULL) litenpu_close(dev);
    free(pkg);
    return failures + (ok ? 0 : 1);
}

static int run_reject_case(const char *uri, const char *pkg_path, int expect_rc,
                           const char *label, int failures)
{
    size_t pkg_len = 0u;
    uint8_t *pkg = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_runner_cfg_t rcfg;
    int orc = 0, mrc, rrc;

    pkg = read_file_bytes(pkg_path, &pkg_len);
    if (pkg == NULL) {
        fprintf(stderr, "FAIL[%s]: fixture read %s\n", label, pkg_path);
        return failures + 1;
    }
    orc = litenpu_open_uri(uri, NULL, &dev);
    if (orc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL[%s]: open %s rc=%d\n", label, uri, orc);
        free(pkg);
        return failures + 1;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = false; /* host-less static profile: borrow fixture blob */
    mrc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rrc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (mrc != expect_rc || rrc != expect_rc || model != NULL || runner != NULL) {
        fprintf(stderr,
                "FAIL[%s]: expected %d got model_rc=%d runner_rc=%d model=%p runner=%p\n",
                label, expect_rc, mrc, rrc, (void *)model, (void *)runner);
        failures += 1;
    } else {
        printf("PASS REJECT %s rc=%d\n", label, expect_rc);
    }
    if (runner != NULL) litenpu_runner_destroy(runner);
    if (model != NULL) litenpu_model_destroy(model);
    if (dev != NULL) litenpu_close(dev);
    free(pkg);
    return failures;
}

int main(int argc, char **argv)
{
    FILE *mf;
    char line[HARNESS_MAX_LINE];
    int failures = 0;
    int case_idx = 0;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s <manifest.txt>\n", argv[0]);
        return HARNESS_EXIT_USAGE;
    }
    mf = fopen(argv[1], "r");
    if (mf == NULL) {
        fprintf(stderr, "FAIL: cannot open manifest %s\n", argv[1]);
        return HARNESS_EXIT_MANIFEST;
    }
    while (fgets(line, sizeof(line), mf) != NULL) {
        char *toks[HARNESS_MAX_TOKENS];
        int ntok = 0;
        char *p = line;
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0u || line[0] == '#') {
            continue;
        }
        while (*p != '\0' && ntok < HARNESS_MAX_TOKENS) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            toks[ntok++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') ++p;
            if (*p != '\0') *p++ = '\0';
        }
        if (ntok >= HARNESS_VALID_MIN_TOKENS && strcmp(toks[0], "VALID") == 0) {
            uint32_t exp_layers = (uint32_t)strtoul(toks[7], NULL, 0);
            uint32_t exp_hw_layers = (uint32_t)strtoul(toks[8], NULL, 0);
            uint32_t exp_cpu_layers = (uint32_t)strtoul(toks[9], NULL, 0);
            uint64_t exp_logical_ops = (uint64_t)strtoull(toks[10], NULL, 0);
            uint64_t exp_padded_ops = (uint64_t)strtoull(toks[11], NULL, 0);
            failures = run_valid_case(toks[1], toks[2], toks[3], toks[4],
                                      toks[5], toks[6], exp_layers, exp_hw_layers,
                                      exp_cpu_layers, exp_logical_ops, exp_padded_ops,
                                      failures);
        } else if (ntok >= HARNESS_REJECT_MIN_TOKENS && strcmp(toks[0], "REJECT") == 0) {
            failures = run_reject_case(toks[1], toks[2], (int)strtol(toks[3], NULL, 0),
                                       toks[4], failures);
        } else {
            fprintf(stderr, "FAIL: malformed manifest line %d\n", case_idx);
            failures += 1;
        }
        case_idx += 1;
    }
    fclose(mf);
    if (failures != 0) {
        fprintf(stderr, "FAIL: manifest cases=%d failures=%d\n", case_idx, failures);
        return HARNESS_EXIT_FAIL;
    }
    printf("PASS bounds_negative_all cases=%d\n", case_idx);
    return HARNESS_EXIT_OK;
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
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")
        self.assertIsNotNone(rv_nm, "riscv64-unknown-elf-nm is required (no silent skip)")

        obj_dir = self._work_root / "rv32_audit_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        c_sources = _driver_common_c_sources() + _driver_baremetal_backend_sources()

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
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        baremetal_sources = _driver_baremetal_backend_sources()
        if len(baremetal_sources) != 1:
            raise AssertionError(
                f"expected one baremetal backend source in sources.mk, got {baremetal_sources}"
            )
        src = baremetal_sources[0]

        obj_dir = self._work_root / "rv32_signed_main_ram_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        # `MAIN_RAM_BASE` / `MAIN_RAM_SIZE` spelled exactly like LiteX-generated `mem.h` (signed `long` / `int`).
        for ram_size in ("0x40000000", "0x20000000"):
            with self.subTest(main_ram_size=ram_size):
                obj = obj_dir / f"{src.stem}_{ram_size}.o"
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

        # Deterministic v6 DMA2D package fixture (pure-HW single-step Slice) for fault recovery.
        b = OnnxQDQGraphBuilder("step2_fault_dma_slice", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -2)
        b.nodes.append(helper.make_node(
            "Slice",
            [
                x,
                b.const("sl_st", np.array([0], dtype=np.int64)),
                b.const("sl_en", np.array([4], dtype=np.int64)),
                b.const("sl_ax", np.array([3], dtype=np.int64)),
            ],
            ["sl_r"],
            name="slice_w",
        ))
        y = b.qdq("sl_r", "out", 0.03, -2)
        dma_model = b.finalize("X", (1, 16, 4, 8), y, (1, 16, 4, 4))
        dma_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            features=HWFeature.FULL,
            onchip_arena_bytes=65536,
        )
        dma_comp = compile_onnx_to_package(dma_model, hw_config=dma_cfg)
        dma_parsed = parse_package(dma_comp.pkg_bytes, hw_config=dma_cfg)
        self.assertEqual([int(st.kind) for st in dma_parsed.steps], [int(ps.StepKind.COMPUTE_HW)])
        self.assertEqual([int(st.engine_id) for st in dma_parsed.steps], [int(ps.EngineId.DMA2D)])
        self.assertEqual(int(dma_parsed.plan_header.template_count), 1)
        in_rec = next(r for r in dma_comp.io_bindings if int(r.direction) == 0)
        out_rec = next(r for r in dma_comp.io_bindings if int(r.direction) == 1)
        dma_pkg = bytes(dma_comp.pkg_bytes)
        hex_rows = [
            "    " + ", ".join(f"0x{v:02x}" for v in dma_pkg[i:i + 16]) + ","
            for i in range(0, len(dma_pkg), 16)
        ]
        header = "\n".join([
            "/* Generated from a deterministic ONNX Slice model by test_v4_step2_driver_baremetal.py. */",
            "#ifndef STEP2_DMA_PKG_H",
            "#define STEP2_DMA_PKG_H",
            f"#define G_DMA_PKG_IN_BYTES {int(in_rec.byte_size)}u",
            f"#define G_DMA_PKG_OUT_BYTES {int(out_rec.byte_size)}u",
            "static const uint8_t g_dma_pkg[] = {",
            *hex_rows,
            "};",
            "#endif",
            "",
        ])
        (mock_dir / "dma_pkg.h").write_text(header, encoding="utf-8")
        harness_c.write_text(_MOCK_HARNESS_C, encoding="utf-8")

        # Generate deterministic v6 demo POST package/golden fixtures matching the mock hardware.
        fixture_header = mock_dir / "generated_demo_pkgs.h"
        fixture_proc = subprocess.run(
            [
                sys.executable,
                str(suite_dir / "gen_demo_models.py"),
                "--out-header", str(fixture_header),
                "--tile-m", "16",
                "--tile-n", "16",
                "--tile-k", "16",
                "--simd-k", "8",
                "--lanes-n", "8",
                "--dma-bus-width", "128",
                "--features", "0x0f",
                "--onchip-arena-bytes", "65536",
            ],
            cwd=str(_REPO_ROOT),
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            fixture_proc.returncode,
            0,
            f"Demo fixture generation failed:\nSTDOUT:\n{fixture_proc.stdout}\nSTDERR:\n{fixture_proc.stderr}",
        )
        self.assertTrue(fixture_header.is_file(), "generated_demo_pkgs.h missing")

        sources = (
            [harness_c]
            + _driver_common_c_sources()
            + _driver_mock_backend_c_sources()
            + [suite_dir / "litenpu_demo_suite.c"]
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
                f"-I{mock_dir}",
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
        self.assertTrue(_has_boards_repo(), "Sibling 'boards' repository is required (no silent skip)")
        env = _tool_env()
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=env.get("PATH"))
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")
        self.assertIsNotNone(rv_nm, "riscv64-unknown-elf-nm is required (no silent skip)")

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

    def test_baremetal_linker_data_lma_and_crt0_copy_integrity(self) -> None:
        """Linker must keep .data VMA==LMA/_fdata even with unaligned orphan sections."""
        env = _tool_env()
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=env.get("PATH"))
        rv_objcopy = shutil.which("riscv64-unknown-elf-objcopy", path=env.get("PATH"))
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")
        self.assertIsNotNone(rv_nm, "riscv64-unknown-elf-nm is required (no silent skip)")
        self.assertIsNotNone(rv_objcopy, "riscv64-unknown-elf-objcopy is required (no silent skip)")

        probe_dir = self._work_root / "linker_data_lma_probe"
        gen_dir = probe_dir / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "output_format.ld").write_text(
            'OUTPUT_FORMAT("elf32-littleriscv")\n', encoding="utf-8"
        )
        (gen_dir / "regions.ld").write_text(
            "MEMORY {\n"
            "\trom : ORIGIN = 0x00000000, LENGTH = 0x00020000\n"
            "\tsram : ORIGIN = 0x10000000, LENGTH = 0x00002000\n"
            "\tmain_ram : ORIGIN = 0x40000000, LENGTH = 0x40000000\n"
            "\tcsr : ORIGIN = 0xf0000000, LENGTH = 0x00010000\n"
            "}\n",
            encoding="utf-8",
        )
        magic = [
            0x11111111, 0x22222222, 0x33333333, 0x44444444,
            0x55555555, 0x66666666, 0x77777777, 0x88888888,
            0x99999999, 0xAAAAAAAA, 0xBBBBBBBB, 0xCCCCCCCC,
            0xDDDDDDDD, 0xEEEEEEEE, 0xFFFFFFFF, 0x12345678,
        ]
        probe_c = probe_dir / "probe.c"
        probe_c.write_text(
            "#include <stdint.h>\n"
            "volatile uint32_t probe_data_magic[16] = {\n"
            + "".join(f"    0x{v:08x}u,\n" for v in magic)
            + "};\n"
            '__attribute__((used, section("litenpu_reg_backend_sync_caps")))\n'
            "const uint8_t reg_sync_caps[4] = {1u, 2u, 3u, 4u};\n"
            '__attribute__((used, section("litenpu_reg_platform_hooks")))\n'
            "const uint8_t reg_platform_hooks[4] = {5u, 6u, 7u, 8u};\n"
            '__attribute__((used, section("litenpu_reg_platform_policies")))\n'
            "const uint8_t reg_platform_policies[8] = {9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u};\n"
            '__attribute__((used, section("litenpu_reg_backends")))\n'
            "const uint8_t reg_backends[4] = {17u, 18u, 19u, 20u};\n"
            '__attribute__((used, section("some_future_orphan_ro")))\n'
            "const uint8_t future_orphan_ro[12] = "
            "{21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u, 32u};\n",
            encoding="utf-8",
        )
        probe_s = probe_dir / "probe_start.S"
        probe_s.write_text(
            ".section .text\n"
            ".global _start\n"
            "_start:\n"
            "  la a0, _fdata\n"
            "  la a1, _edata\n"
            "  la a2, _fdata_rom\n"
            "data_loop:\n"
            "  beq a0, a1, data_done\n"
            "  lw a3, 0(a2)\n"
            "  sw a3, 0(a0)\n"
            "  addi a0, a0, 4\n"
            "  addi a2, a2, 4\n"
            "  j data_loop\n"
            "data_done:\n"
            "  la t0, probe_data_magic\n"
            "  la t1, future_orphan_ro\n"
            "  la t2, reg_backends\n"
            "  la t3, __start_litenpu_reg_backends\n"
            "  la t3, __stop_litenpu_reg_backends\n"
            "  la t3, __start_litenpu_reg_backend_sync_caps\n"
            "  la t3, __stop_litenpu_reg_backend_sync_caps\n"
            "  la t3, __start_litenpu_reg_platform_hooks\n"
            "  la t3, __stop_litenpu_reg_platform_hooks\n"
            "  la t3, __start_litenpu_reg_platform_policies\n"
            "  la t3, __stop_litenpu_reg_platform_policies\n"
            "  la t3, _fstack\n"
            "  j data_done\n",
            encoding="utf-8",
        )
        common = ["-march=rv32i2p0_m", "-mabi=ilp32", "-mno-relax"]
        probe_o = probe_dir / "probe.o"
        start_o = probe_dir / "probe_start.o"
        comp_c = subprocess.run(
            [
                rv_gcc, *common, "-O2", "-Wall", "-Wextra", "-Werror",
                "-ffunction-sections", "-fdata-sections",
                "-c", str(probe_c), "-o", str(probe_o),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(comp_c.returncode, 0, f"probe.c compile failed:\n{comp_c.stderr}")
        comp_s = subprocess.run(
            [rv_gcc, *common, "-c", str(probe_s), "-o", str(start_o)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(comp_s.returncode, 0, f"probe_start.S compile failed:\n{comp_s.stderr}")
        elf_path = probe_dir / "probe.elf"
        linker_ld = _REPO_ROOT / "demo" / "baremetal" / "linker.ld"
        link = subprocess.run(
            [
                rv_gcc, *common, "-nostdlib", "-nodefaultlibs", "-no-pie",
                "-T", str(linker_ld), "-N", "-L", str(probe_dir),
                "-Wl,--build-id=none", "-Wl,--gc-sections",
                "-Wl,-Map," + str(elf_path) + ".map",
                "-o", str(elf_path), str(start_o), str(probe_o),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            link.returncode, 0, f"linker probe link failed:\n{link.stdout}\n{link.stderr}"
        )
        bin_path = probe_dir / "probe.bin"
        objcopy = subprocess.run(
            [rv_objcopy, "-O", "binary", str(elf_path), str(bin_path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(objcopy.returncode, 0, f"objcopy failed:\n{objcopy.stderr}")

        nm = subprocess.run(
            [rv_nm, "-n", str(elf_path)], capture_output=True, text=True, timeout=30, check=False
        )
        self.assertEqual(nm.returncode, 0, f"nm failed:\n{nm.stderr}")
        syms: dict[str, int] = {}
        for line in nm.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3:
                syms[parts[2]] = int(parts[0], 16)
        for name in (
            "_fdata", "_edata", "_fdata_rom", "_ebss", "_fstack",
            "__start_litenpu_reg_backends", "__stop_litenpu_reg_backends",
            "__start_litenpu_reg_backend_sync_caps", "__stop_litenpu_reg_backend_sync_caps",
            "__start_litenpu_reg_platform_hooks", "__stop_litenpu_reg_platform_hooks",
            "__start_litenpu_reg_platform_policies", "__stop_litenpu_reg_platform_policies",
        ):
            self.assertIn(name, syms, f"missing linker symbol {name}")
        self.assertEqual(syms["_fdata"], syms["_fdata_rom"])
        self.assertEqual(syms["_fdata"] % 64, 0)
        self.assertEqual(syms["_edata"] % 64, 0)
        self.assertGreater(syms["_edata"], syms["_fdata"])
        # CPU stack lives at the top of the 2 MiB DDR firmware reservation and grows
        # down, disjoint from both the minimum and high-DRAM DDR BO arena floors.
        main_ram_base = 0x40000000
        min_arena_floor = main_ram_base + 0x00200000
        high_dram_arena_floor = main_ram_base + 0x01000000
        self.assertEqual(syms["_fstack"], min_arena_floor)
        self.assertLessEqual(syms["_ebss"], min_arena_floor)
        self.assertGreaterEqual(syms["_fstack"] - syms["_ebss"], 0x00010000)
        self.assertLessEqual(syms["_fstack"], min_arena_floor)
        self.assertLessEqual(syms["_fstack"], high_dram_arena_floor)
        for reg in (
            "litenpu_reg_backends",
            "litenpu_reg_backend_sync_caps",
            "litenpu_reg_platform_hooks",
            "litenpu_reg_platform_policies",
        ):
            self.assertLess(syms[f"__start_{reg}"], syms[f"__stop_{reg}"])

        elf_bytes = elf_path.read_bytes()
        e_phoff = struct.unpack_from("<I", elf_bytes, 0x1C)[0]
        e_shoff = struct.unpack_from("<I", elf_bytes, 0x20)[0]
        e_phentsize = struct.unpack_from("<H", elf_bytes, 0x2A)[0]
        e_phnum = struct.unpack_from("<H", elf_bytes, 0x2C)[0]
        e_shentsize = struct.unpack_from("<H", elf_bytes, 0x2E)[0]
        e_shnum = struct.unpack_from("<H", elf_bytes, 0x30)[0]
        e_shstrndx = struct.unpack_from("<H", elf_bytes, 0x32)[0]
        sec_raw = []
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            fields = struct.unpack_from("<IIIIIIIIII", elf_bytes, off)
            sec_raw.append(fields)
        str_off = sec_raw[e_shstrndx][4]
        sections: dict[str, dict[str, int]] = {}
        for fields in sec_raw:
            name_off = fields[0]
            end = elf_bytes.index(b"\0", str_off + name_off)
            name = elf_bytes[str_off + name_off:end].decode("ascii", "replace")
            sections[name] = {
                "addr": fields[3], "offset": fields[4], "size": fields[5],
                "align": fields[8],
            }
        self.assertIn("some_future_orphan_ro", sections)
        data_sec = sections[".data"]
        self.assertEqual(data_sec["addr"], syms["_fdata"])
        self.assertEqual(data_sec["align"], 64)
        self.assertEqual(data_sec["size"], syms["_edata"] - syms["_fdata"])
        self.assertLess(sections["some_future_orphan_ro"]["addr"], data_sec["addr"])
        loads = []
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, _, _ = (
                struct.unpack_from("<IIIIIIII", elf_bytes, off)
            )
            if p_type == 1 and p_vaddr <= data_sec["addr"] < p_vaddr + p_memsz:
                loads.append((p_offset, p_vaddr, p_paddr, p_filesz, p_memsz))
        self.assertEqual(len(loads), 1, f"expected one LOAD covering .data, got {loads}")
        p_offset, p_vaddr, p_paddr, p_filesz, _ = loads[0]
        self.assertEqual(p_vaddr, p_paddr)
        self.assertEqual(p_paddr + (data_sec["addr"] - p_vaddr), syms["_fdata_rom"])
        self.assertEqual(p_offset + (data_sec["addr"] - p_vaddr), data_sec["offset"])

        expected_data = struct.pack("<16I", *magic)
        elf_data = elf_bytes[data_sec["offset"]:data_sec["offset"] + data_sec["size"]]
        self.assertEqual(elf_data, expected_data)
        bin_bytes = bin_path.read_bytes()
        base = 0x40000000
        data_bin_off = syms["_fdata_rom"] - base
        self.assertEqual(bin_bytes[data_bin_off:data_bin_off + len(expected_data)], expected_data)

        mem = bytearray(bin_bytes)
        a0, a1, a2 = syms["_fdata"], syms["_edata"], syms["_fdata_rom"]
        while a0 < a1:
            src_off = a2 - base
            dst_off = a0 - base
            struct.pack_into("<I", mem, dst_off, struct.unpack_from("<I", mem, src_off)[0])
            a0 += 4
            a2 += 4
        copied = bytes(mem[syms["_fdata"] - base:syms["_edata"] - base])
        self.assertEqual(copied, expected_data)

    def test_baremetal_linker_rejects_insufficient_ddr_stack_window(self) -> None:
        """Link-time guard must reject firmware leaving <64 KiB of DDR stack headroom."""
        env = _tool_env()
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")

        probe_dir = self._work_root / "linker_stack_guard_probe"
        gen_dir = probe_dir / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "output_format.ld").write_text(
            'OUTPUT_FORMAT("elf32-littleriscv")\n', encoding="utf-8"
        )
        (gen_dir / "regions.ld").write_text(
            "MEMORY {\n"
            "\trom : ORIGIN = 0x00000000, LENGTH = 0x00020000\n"
            "\tsram : ORIGIN = 0x10000000, LENGTH = 0x00002000\n"
            "\tmain_ram : ORIGIN = 0x40000000, LENGTH = 0x40000000\n"
            "\tcsr : ORIGIN = 0xf0000000, LENGTH = 0x00010000\n"
            "}\n",
            encoding="utf-8",
        )
        probe_c = probe_dir / "guard_bss.c"
        probe_c.write_text(
            "/* Ends above _fstack - 64 KiB while staying below the 2 MiB cap. */\n"
            "volatile unsigned char stack_guard_bss[0x001F1000u];\n"
            "void *stack_guard_touch(void) { return (void *)stack_guard_bss; }\n",
            encoding="utf-8",
        )
        probe_s = probe_dir / "guard_start.S"
        probe_s.write_text(
            ".section .text\n"
            ".global _start\n"
            "_start:\n"
            "  la t0, stack_guard_touch\n"
            "  jalr ra, t0, 0\n"
            "1:\n"
            "  j 1b\n",
            encoding="utf-8",
        )
        common = ["-march=rv32i2p0_m", "-mabi=ilp32", "-mno-relax"]
        probe_o = probe_dir / "guard_bss.o"
        start_o = probe_dir / "guard_start.o"
        comp_c = subprocess.run(
            [
                rv_gcc, *common, "-O2", "-Wall", "-Wextra", "-Werror",
                "-ffunction-sections", "-fdata-sections",
                "-c", str(probe_c), "-o", str(probe_o),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(comp_c.returncode, 0, f"guard_bss.c compile failed:\n{comp_c.stderr}")
        comp_s = subprocess.run(
            [rv_gcc, *common, "-c", str(probe_s), "-o", str(start_o)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(comp_s.returncode, 0, f"guard_start.S compile failed:\n{comp_s.stderr}")
        elf_path = probe_dir / "guard_probe.elf"
        linker_ld = _REPO_ROOT / "demo" / "baremetal" / "linker.ld"
        link = subprocess.run(
            [
                rv_gcc, *common, "-nostdlib", "-nodefaultlibs", "-no-pie",
                "-T", str(linker_ld), "-N", "-L", str(probe_dir),
                "-Wl,--build-id=none", "-Wl,--gc-sections",
                "-o", str(elf_path), str(start_o), str(probe_o),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(link.returncode, 0, "linker accepted <64 KiB DDR stack headroom")
        self.assertIn(
            "DDR stack window", link.stderr + link.stdout,
            f"unexpected linker failure:\n{link.stdout}\n{link.stderr}",
        )

    def _write_pkg(self, directory: Path, name: str, data: bytes) -> Path:
        path = directory / f"{name}.pkg.bin"
        path.write_bytes(bytes(data))
        return path

    def _v6_section_entries(self, raw: bytes | bytearray) -> list[dict[str, int]]:
        count = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT))[0]
        dir_off = int(ps.PKG_V6_DIRECTORY_OFFSET)
        out = []
        for idx in range(int(count)):
            pos = dir_off + idx * int(ps.SECTION_ENTRY_BYTES)
            sid, flags, offset, size, alignment, crc32, reserved, h = struct.unpack_from(
                "<HHIIIIIQ", raw, pos
            )
            out.append({
                "pos": pos, "section_id": int(sid), "offset": int(offset),
                "size": int(size), "crc32": int(crc32), "hash": int(h),
            })
        return out

    def _v6_entry(self, raw: bytes | bytearray, section_id: int) -> dict[str, int]:
        for entry in self._v6_section_entries(raw):
            if entry["section_id"] == int(section_id):
                return entry
        raise AssertionError(f"section {section_id} not found")

    @staticmethod
    def _v6_fnv1a64(data: bytes) -> int:
        h = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
        prime = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
        for byte in data:
            h ^= int(byte)
            h = (h * prime) & 0xFFFFFFFFFFFFFFFF
        return h

    def _v6_repair(self, raw: bytearray, section_id: int) -> None:
        entry = self._v6_entry(raw, section_id)
        payload = bytes(raw[entry["offset"]:entry["offset"] + entry["size"]])
        struct.pack_into(
            "<I", raw, entry["pos"] + int(ps.LP_SECTION_ENTRY_OFFSET_CRC32),
            int(compute_crc32(payload)),
        )
        struct.pack_into(
            "<Q", raw, entry["pos"] + int(ps.LP_SECTION_ENTRY_OFFSET_HASH),
            self._v6_fnv1a64(payload),
        )
        total = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE))[0]
        hdr_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE))[0]
        body = bytes(raw[int(hdr_size):int(total)])
        struct.pack_into(
            "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
            int(compute_crc32(body)),
        )

    def _v6_mutate_section(self, pkg: bytes, section_id: int, rel_off: int,
                           new_bytes: bytes) -> bytes:
        raw = bytearray(pkg)
        entry = self._v6_entry(raw, section_id)
        start = entry["offset"] + int(rel_off)
        raw[start:start + len(new_bytes)] = new_bytes
        self._v6_repair(raw, section_id)
        return bytes(raw)

    def _v6_mutate_io_record(self, pkg: bytes, index: int, field_off: int,
                             new_bytes: bytes) -> bytes:
        raw = bytearray(pkg)
        entry = self._v6_entry(raw, int(ps.SECTION_ID_CONSTANTS))
        constants = bytes(raw[entry["offset"]:entry["offset"] + entry["size"]])
        chdr = pp.unpack_constants_header(constants)
        rec_off = int(chdr.io_records_offset) + index * int(pp.V6_IO_RECORD_BYTES) + field_off
        return self._v6_mutate_section(pkg, int(ps.SECTION_ID_CONSTANTS), rec_off, new_bytes)

    def test_runner_bounds_validation_negative_asan_ubsan(self) -> None:
        host_gcc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(host_gcc, "Host C compiler (CC / gcc) must be installed")

        # Generate a real v6 package fixture via the v6 compiler (no hand-built v4/v5 structs).
        rng = np.random.default_rng(321)
        b = OnnxQDQGraphBuilder("step2_v6_conv", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -4)
        y = b.conv2d(rng, x, "c0", 16, 16, kh=3, kw=3, pad=1, act="relu")
        model = b.finalize("X", (1, 16, 4, 4), y, (1, 16, 4, 4))
        cfg = HardwareConfig(features=HWFeature.CNN)
        compiled = compile_onnx_to_package(model, hw_config=cfg)
        valid_pkg = bytes(compiled.pkg_bytes)
        parsed = parse_package(valid_pkg, hw_config=cfg)
        self.assertEqual(parsed.header.abi_version, 6)
        self.assertGreater(int(compiled.required_features), 0)
        self.assertEqual(len(compiled.io_bindings), 2)

        # Generate clean-room v6 emulator golden fixtures for real static-profile execution (0-ULP).
        in_binding, out_binding = compiled.io_bindings
        self.assertEqual(int(in_binding.direction), 0)
        self.assertEqual(int(out_binding.direction), 1)
        self.assertEqual(int(in_binding.dtype), int(DType.INT8))
        self.assertEqual(int(out_binding.dtype), int(DType.INT8))
        in_shape = (
            int(in_binding.shape0),
            int(in_binding.shape1),
            int(in_binding.shape2),
            int(in_binding.shape3),
        )
        in_fp32 = np.random.default_rng(7321).uniform(
            -4.0, 4.0, size=in_shape
        ).astype(np.float32)
        in_q_nhwc = quantize_input_nchw_to_nhwc(
            in_fp32,
            float(in_binding.scale),
            int(in_binding.zp),
            DType(int(in_binding.dtype)),
            nchw=True,
        )
        emu = GoldenTileEmulator(valid_pkg, hw_config=cfg)
        out_arr = np.asarray(emu.run(in_q_nhwc.reshape(-1)), dtype=np.uint8)
        self.assertEqual(int(out_arr.size), int(out_binding.byte_size))
        out_shape_nhwc = (
            int(out_binding.shape2),
            int(out_binding.shape3),
            int(out_binding.shape1),
        )
        out_nhwc_bytes = np.ascontiguousarray(out_arr).reshape(-1)
        out_nchw_bytes = np.ascontiguousarray(
            out_arr.reshape(out_shape_nhwc).transpose(2, 0, 1)
        ).reshape(-1)
        self.assertEqual(int(out_nchw_bytes.size), int(out_binding.byte_size))

        op_stats = compute_layer_ops(parsed, tile_m=cfg.tile_m)
        step_kinds = [int(step.kind) for step in parsed.steps]
        exp_layers = len(step_kinds)
        exp_hw_layers = sum(
            1 for kind in step_kinds if kind == int(ps.StepKind.COMPUTE_HW)
        )
        exp_cpu_layers = exp_layers - exp_hw_layers
        exp_logical_ops = int(op_stats["logical_ops_per_inf"])
        exp_padded_ops = int(op_stats["padded_ops_per_inf"])
        self.assertGreater(exp_layers, 0)
        self.assertGreater(exp_hw_layers, 0)
        self.assertEqual(exp_cpu_layers, 0)

        neg_dir = self._work_root / "bounds_neg_harness"
        neg_dir.mkdir(parents=True, exist_ok=True)
        valid_path = neg_dir / "valid_v6.pkg.bin"
        valid_path.write_bytes(valid_pkg)
        in_fp32_path = neg_dir / "valid_in_fp32_nchw.bin"
        in_q_path = neg_dir / "valid_in_q_nhwc.bin"
        sess_exp_path = neg_dir / "valid_expected_session_nchw.bin"
        runner_exp_path = neg_dir / "valid_expected_runner_nhwc.bin"
        in_fp32_path.write_bytes(in_fp32.tobytes())
        in_q_path.write_bytes(in_q_nhwc.reshape(-1).tobytes())
        sess_exp_path.write_bytes(out_nchw_bytes.tobytes())
        runner_exp_path.write_bytes(out_nhwc_bytes.tobytes())

        # Geometry mismatch package (different onchip_arena_bytes vs mock default 0).
        geom_cfg = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536)
        geom_pkg = bytes(compile_onnx_to_package(model, hw_config=geom_cfg).pkg_bytes)
        geom_path = neg_dir / "geom_mismatch_v6.pkg.bin"
        geom_path.write_bytes(geom_pkg)

        # Plan on-chip requirement > device capacity (keep header geometry matching mock onchip=0).
        onchip_pkg = self._v6_mutate_section(
            valid_pkg, int(ps.SECTION_ID_EXEC_PLAN), 80, struct.pack("<Q", 4096)
        )
        parse_package(onchip_pkg, hw_config=cfg)
        onchip_path = neg_dir / "onchip_too_small_v6.pkg.bin"
        onchip_path.write_bytes(onchip_pkg)

        def _abi_pkg(abi: int) -> bytes:
            raw = bytearray(valid_pkg)
            struct.pack_into("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi)
            return bytes(raw)

        def _magic_pkg(magic: int) -> bytes:
            raw = bytearray(valid_pkg)
            struct.pack_into("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_MAGIC), magic)
            return bytes(raw)

        crc_pkg = bytearray(valid_pkg)
        crc_pkg[-1] ^= 0x5A
        trunc_pkg = valid_pkg[:-64]
        lcp2_pkg = bytearray(valid_pkg)
        entry_const = self._v6_entry(lcp2_pkg, int(ps.SECTION_ID_CONSTANTS))
        lcp2_pkg[entry_const["offset"]] ^= 0x01
        self._v6_repair(lcp2_pkg, int(ps.SECTION_ID_CONSTANTS))
        lcp2_bad = bytes(lcp2_pkg)

        neg_pkgs = {
            "abi_v3": _abi_pkg(3),
            "abi_v4": _abi_pkg(4),
            "abi_v5": _abi_pkg(5),
            "abi_unknown": _abi_pkg(99),
            "bad_magic": _magic_pkg(0x12345678),
            "truncated": trunc_pkg,
            "crc_mismatch": bytes(crc_pkg),
            "lcp2_magic": lcp2_bad,
            "io_dtype": self._v6_mutate_io_record(valid_pkg, 0, 1, bytes([0])),
            "io_dir": self._v6_mutate_io_record(valid_pkg, 0, 0, bytes([7])),
            "io_oob": self._v6_mutate_io_record(valid_pkg, 0, 4, struct.pack("<I", 0x7FFFFFFF)),
        }
        neg_paths = {
            name: self._write_pkg(neg_dir, name, data) for name, data in neg_pkgs.items()
        }
        rejects = [
            ("mock://?features=0x1&onchip_kb=0", valid_path, -8, "features_mismatch"),
            ("mock://?features=0xf&onchip_kb=0", geom_path, -8, "geometry_mismatch"),
            ("mock://?features=0xf&onchip_kb=0&vram=65552", valid_path, -20, "admission_no_mem"),
            ("mock://?features=0xf&onchip_kb=0", onchip_path, -7, "admission_arena_too_small"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["abi_v3"], -4, "abi_v3"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["abi_v4"], -4, "abi_v4"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["abi_v5"], -4, "abi_v5"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["abi_unknown"], -4, "abi_unknown"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["bad_magic"], -3, "bad_magic"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["truncated"], -5, "truncated"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["crc_mismatch"], -6, "crc_mismatch"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["lcp2_magic"], -26, "lcp2_magic"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["io_dtype"], -26, "io_dtype_invalid"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["io_dir"], -26, "io_direction_invalid"),
            ("mock://?features=0xf&onchip_kb=0", neg_paths["io_oob"], -14, "io_arena_oob"),
        ]
        manifest_lines = [
            " ".join([
                "VALID",
                "mock://?features=0xf&onchip_kb=0",
                str(valid_path),
                str(in_fp32_path),
                str(in_q_path),
                str(sess_exp_path),
                str(runner_exp_path),
                str(exp_layers),
                str(exp_hw_layers),
                str(exp_cpu_layers),
                str(exp_logical_ops),
                str(exp_padded_ops),
            ])
        ]
        for uri, pkg_path, expect_rc, label in rejects:
            manifest_lines.append(f"REJECT {uri} {pkg_path} {expect_rc} {label}")
        manifest_path = neg_dir / "bounds_manifest.txt"
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())

        harness_c = neg_dir / "bounds_neg_main.c"
        harness_bin = neg_dir / "bounds_neg_main"
        harness_c.write_text(_BOUNDS_NEGATIVE_HARNESS_C, encoding="utf-8")

        sources = (
            [harness_c]
            + _driver_common_c_sources()
            + _driver_mock_backend_c_sources()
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
        with ThreadPoolExecutor(max_workers=min(8, len(sources))) as pool:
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
            [str(harness_bin), str(manifest_path)],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"Runner negative bounds test failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS bounds_negative_all", run.stdout)
        self.assertIn(
            f"PASS VALID layers={exp_layers} in_bytes={int(in_binding.byte_size)} "
            f"out_bytes={int(out_binding.byte_size)} logical_ops={exp_logical_ops} "
            f"padded_ops={exp_padded_ops}",
            run.stdout,
        )
        self.assertIn("PASS REJECT geometry_mismatch", run.stdout)
        self.assertIn("PASS REJECT features_mismatch", run.stdout)
        self.assertIn("PASS REJECT admission_no_mem", run.stdout)
        self.assertIn("PASS REJECT admission_arena_too_small", run.stdout)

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
#include "litenpu_runner.h"
#include "litenpu_internal.h"

/* Ensure sizeof(litenpu_sched_job_slot_t) == 48 and v6 IO records/public IO info == 64 */
LITENPU_STATIC_ASSERT(sizeof(litenpu_sched_job_slot_t) == 48u, job_slot_48);
LITENPU_STATIC_ASSERT(sizeof(litenpu_v6_io_record_t) == 64u, v6_io_record_64);
LITENPU_STATIC_ASSERT(sizeof(litenpu_io_info_t) == 64u, io_info_64);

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

    /* Build a minimal valid NOP_FENCE graph via graph-container finalize (no C emitter). */
    memset(&graph, 0, sizeof(graph));
    (void)litenpu_cmd_graph_init(&graph, descs, 4u, NULL, 0u);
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
            + _driver_common_c_sources()
            + _driver_mock_backend_c_sources()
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
