#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""MF-01 Phase 5 regression: v6 runner baking config / metadata / execution.

The v6 runner now owns production descriptor baking (`enable_hw_baking` default
true, caller `static_desc_buf` accepted and populated when baking, per-run
stream relocation in disjoint storage when baking is disabled), workspace BO
management, pin/unpin lifecycle, synchronous execution, pure-HW single-segment
metadata, and static-offset batch BO execution.

This suite verifies, against the host ``mock://`` backend and the ``FULL``
hardware geometry:

  * ``litenpu_runner_create`` succeeds on v6 packages, fills model/IO metadata,
    rejects v4/v5/unknown ABI packages with ``LITENPU_ERR_BAD_ABI`` (-4)/bad
    magic with ``LITENPU_ERR_BAD_MAGIC`` (-3), and rejects an undersized caller
    ``static_desc_buf`` with ``LITENPU_ERR_BOUNDS`` (-14);
  * ``litenpu_runner_num_arena_slots()`` is 1 and
    ``litenpu_runner_is_pure_hw_single_seg()`` matches the compiled execution
    plan;
  * ``litenpu_runner_run`` (repeated), ``litenpu_runner_run_multi`` with
    pinned BO bindings (including a repeated direct-BO run after the one-time
    binding-setup ``OP_SET_BASE`` descriptor cycles), and
    ``litenpu_runner_run_batch_bo`` execute bit-exactly (0-ULP vs
    `GoldenTileEmulator`), report truthful deterministic stats, and leave BO
    pin counts at zero; unsupported/unknown batch flags and pinned BO free are
    rejected cleanly;
  * caller static-descriptor baking is populated and stable across runs when
    baking is enabled, while ``no_bake`` stream execution leaves the caller
    descriptor buffer untouched;
  * the static bare-metal profile probe executes the production baked path with
    bit-exact output and truthful static-pool / descriptor-aliasing metrics.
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

from litenpu.common import DType, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from litenpu.compiler import plan_schema as ps
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder, quantize_for_graph
from test.harness.distributions import generate_distribution_sample
from test.profiling.baremetal_analysis import baremetal_static_audit
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe
from test.profiling.structural import profile_structure

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ERR_POOL_EXHAUSTED = -21


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip() if os.environ.get(env_var) else ""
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


_RUNNER_BAKING_HARNESS_C = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

/* Named harness constants (no raw magic numbers in probe logic). */
#define MF01_USAGE_ARGC             11
#define MF01_STATUS_OK              0
#define MF01_STATUS_FAIL            1
#define MF01_STATUS_USAGE           2

#define MF01_ZERO                   0u
#define MF01_ONE                    1u
#define MF01_TWO                    2u
#define MF01_THREE                  3u
#define MF01_FOUR                   4u
#define MF01_BYTE_MASK              0xFFu
#define MF01_SHIFT_8                8u
#define MF01_SHIFT_16               16u
#define MF01_SHIFT_24               24u

#define MF01_PKG_MAGIC              0x4E4E584Cu
#define MF01_ABI_V4                 4u
#define MF01_ABI_V5                 5u
#define MF01_ABI_V6                 6u
#define MF01_BAD_MAGIC              0x12345678u
#define MF01_HEADER_MAGIC_OFFSET    0u
#define MF01_HEADER_ABI_OFFSET      4u

#define MF01_MOCK_CORES             1u
#define MF01_MOCK_FEATURE_MASK      0xFu
#define MF01_TILE_M                 16u
#define MF01_TILE_N                 16u
#define MF01_TILE_K                 16u
#define MF01_SIMD_K                 8u
#define MF01_LANES_N                8u
#define MF01_DMA_BYTES              16u

#define MF01_ALIGN_BYTES            64u
#define MF01_ALIGN_MASK             (MF01_ALIGN_BYTES - MF01_ONE)
#define MF01_MIN_BO_BYTES           MF01_ALIGN_BYTES
#define MF01_CALLER_DESC_COUNT      64u
#define MF01_CALLER_DESC_SMALL_CAP  1u
#define MF01_BATCH_SIZE             3u
#define MF01_STATS_POISON           0xAAu
#define MF01_OUTPUT_POISON          0xA5u
#define MF01_EXPECTED_ARENA_SLOTS   1u
#define MF01_EXPECTED_IO_COUNT      1u
#define MF01_BAD_BATCH_FLAG         (MF01_ONE << 31)
#define MF01_GOPS_DIVISOR           10ULL
#define MF01_MAX_OP_SET_BASE_CYCLES 2u
#define MF01_STRING_NUL             '\0'

#define MF01_MODE_DEFAULT           "default"
#define MF01_MODE_STATIC_DESC       "static_desc"
#define MF01_MODE_NO_BAKE           "no_bake"
#define MF01_MODE_STATIC_DESC_NO_BAKE "static_desc_no_bake"

static uint32_t align_up_u32(uint32_t value)
{
    return (value + MF01_ALIGN_MASK) & ~MF01_ALIGN_MASK;
}

static int parse_u32(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long v;
    if (s == NULL || out == NULL || *s == '\0') {
        return 0;
    }
    v = strtoul(s, &end, 10);
    if (end == s || end == NULL || *end != MF01_STRING_NUL ||
        v > (unsigned long)UINT32_MAX) {
        return 0;
    }
    *out = (uint32_t)v;
    return 1;
}

static int parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v;
    if (s == NULL || out == NULL || *s == '\0') {
        return 0;
    }
    v = strtoull(s, &end, 10);
    if (end == s || end == NULL || *end != MF01_STRING_NUL) {
        return 0;
    }
    *out = (uint64_t)v;
    return 1;
}

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = (size_t)MF01_ZERO;
    if (path == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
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
    buf = (uint8_t *)malloc((size_t)sz > (size_t)MF01_ZERO ? (size_t)sz : (size_t)MF01_ONE);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, (size_t)MF01_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & MF01_BYTE_MASK);
    p[1] = (uint8_t)((v >> MF01_SHIFT_8) & MF01_BYTE_MASK);
    p[2] = (uint8_t)((v >> MF01_SHIFT_16) & MF01_BYTE_MASK);
    p[3] = (uint8_t)((v >> MF01_SHIFT_24) & MF01_BYTE_MASK);
}

static int all_zero(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = (size_t)MF01_ZERO; i < n; ++i) {
        if (b[i] != (uint8_t)MF01_ZERO) {
            return 0;
        }
    }
    return 1;
}

static int all_byte(const void *p, size_t n, uint8_t value)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = (size_t)MF01_ZERO; i < n; ++i) {
        if (b[i] != value) {
            return 0;
        }
    }
    return 1;
}

static uint32_t count_mismatches(const uint8_t *got, const uint8_t *gold,
                                 size_t n, size_t *first_out)
{
    size_t i;
    uint32_t mismatches = (uint32_t)MF01_ZERO;
    *first_out = (size_t)-1;
    for (i = (size_t)MF01_ZERO; i < n; ++i) {
        if (got[i] != gold[i]) {
            if (*first_out == (size_t)-1) {
                *first_out = i;
            }
            ++mismatches;
        }
    }
    return mismatches;
}

static int check_stats(const char *label, const litenpu_run_stats_t *s,
                       uint32_t exp_layers, uint32_t exp_hw, uint32_t exp_cpu,
                       uint64_t exp_logical, uint64_t exp_padded)
{
    uint64_t exp_g100 = 0ULL;
    if (s->total_layers != exp_layers ||
        s->hw_layers != exp_hw ||
        s->cpu_fallback_layers != exp_cpu ||
        s->logical_ops != exp_logical ||
        s->padded_ops != exp_padded) {
        fprintf(stderr,
                "FAIL %s stats layers=%u/%u hw=%u/%u cpu=%u/%u ops=%llu/%llu padded=%llu/%llu\n",
                label, s->total_layers, exp_layers, s->hw_layers, exp_hw,
                s->cpu_fallback_layers, exp_cpu,
                (unsigned long long)s->logical_ops,
                (unsigned long long)exp_logical,
                (unsigned long long)s->padded_ops,
                (unsigned long long)exp_padded);
        return MF01_STATUS_FAIL;
    }
    if (exp_logical == 0ULL || exp_padded < exp_logical) {
        fprintf(stderr, "FAIL %s expected non-zero logical ops or padded < logical\n", label);
        return MF01_STATUS_FAIL;
    }
    if (exp_hw > MF01_ZERO) {
        if (s->hw_cycles == 0ULL) {
            fprintf(stderr, "FAIL %s hw_cycles==0 with %u hw layers\n", label, exp_hw);
            return MF01_STATUS_FAIL;
        }
    } else if (s->hw_cycles != 0ULL) {
        fprintf(stderr, "FAIL %s hw_cycles=%llu with zero hw layers\n",
                label, (unsigned long long)s->hw_cycles);
        return MF01_STATUS_FAIL;
    }
    if (s->stall_cycles > s->hw_cycles) {
        fprintf(stderr, "FAIL %s stall_cycles=%llu > hw_cycles=%llu\n",
                label, (unsigned long long)s->stall_cycles,
                (unsigned long long)s->hw_cycles);
        return MF01_STATUS_FAIL;
    }
    if (s->elapsed_us > 0ULL && s->logical_ops > 0ULL &&
        s->elapsed_us <= (UINT64_MAX / MF01_GOPS_DIVISOR)) {
        exp_g100 = s->logical_ops / (s->elapsed_us * MF01_GOPS_DIVISOR);
        if (exp_g100 > (uint64_t)UINT32_MAX) {
            exp_g100 = (uint64_t)UINT32_MAX;
        }
    }
    if ((uint64_t)s->gops_x100 != exp_g100) {
        fprintf(stderr, "FAIL %s gops_x100=%u expected=%llu (elapsed=%llu ops=%llu)\n",
                label, s->gops_x100, (unsigned long long)exp_g100,
                (unsigned long long)s->elapsed_us,
                (unsigned long long)s->logical_ops);
        return MF01_STATUS_FAIL;
    }
    return MF01_STATUS_OK;
}

static int same_deterministic_stats(const litenpu_run_stats_t *a,
                                    const litenpu_run_stats_t *b)
{
    /* Hardware cycles can include one-time address-space base setup on the first
     * run; steady-state cycles are compared separately across repeated runs. */
    return (a->stall_cycles == b->stall_cycles &&
            a->logical_ops == b->logical_ops &&
            a->padded_ops == b->padded_ops &&
            a->total_layers == b->total_layers &&
            a->hw_layers == b->hw_layers &&
            a->cpu_fallback_layers == b->cpu_fallback_layers) ? 1 : 0;
}

int main(int argc, char **argv)
{
    const char *pkg_path;
    const char *in_path;
    const char *gold_path;
    const char *mode;
    uint32_t expect_runtime_pure = MF01_ZERO;
    uint32_t expect_layers = MF01_ZERO;
    uint32_t expect_hw = MF01_ZERO;
    uint32_t expect_cpu = MF01_ZERO;
    uint64_t expect_logical = 0ULL;
    uint64_t expect_padded = 0ULL;
    bool mode_static_desc;
    bool mode_no_bake;
    static litenpu_hw_tile_desc_t caller_descs[MF01_CALLER_DESC_COUNT] __attribute__((aligned(64)));
    size_t pkg_len = (size_t)MF01_ZERO;
    size_t in_len = (size_t)MF01_ZERO;
    size_t gold_len = (size_t)MF01_ZERO;
    uint8_t *pkg = NULL;
    uint8_t *in_raw = NULL;
    uint8_t *gold = NULL;
    uint8_t *mut = NULL;
    litenpu_mock_cfg_t mock_cfg;
    litenpu_device_cfg_t dev_cfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_cfg_t bad_rcfg;
    litenpu_device_t *dev = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_t *bad_runner = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_t *bad_model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_io_info_t model_in_info;
    litenpu_io_info_t model_out_info;
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *out_bo = NULL;
    litenpu_bo_t *batch_in_bo = NULL;
    litenpu_bo_t *batch_out_bo = NULL;
    litenpu_run_stats_t stats;
    litenpu_run_stats_t run1_stats;
    uint32_t in_bytes = MF01_ZERO;
    uint32_t out_bytes = MF01_ZERO;
    uint32_t in_alloc = MF01_ZERO;
    uint32_t out_alloc = MF01_ZERO;
    uint32_t in_stride = MF01_ZERO;
    uint32_t out_stride = MF01_ZERO;
    uint32_t num_layers = MF01_ZERO;
    uint32_t hw_layers = MF01_ZERO;
    uint32_t cpu_layers = MF01_ZERO;
    uint32_t arena_bytes = MF01_ZERO;
    uint32_t static_desc_untouched = MF01_ONE;
    uint32_t static_desc_untouched_after = MF01_ONE;
    uint32_t static_desc_crc_before = MF01_ZERO;
    uint32_t static_desc_crc_after = MF01_ZERO;
    uint32_t static_desc_crc_stable = MF01_ZERO;
    uint32_t runner_pure = MF01_ZERO;
    uint32_t runner_arena_slots = MF01_ZERO;
    uint32_t batch_flags = MF01_ZERO;
    uint32_t run1_mism = MF01_ZERO;
    uint32_t run2_mism = MF01_ZERO;
    uint32_t multi_mism = MF01_ZERO;
    uint32_t multi2_mism = MF01_ZERO;
    uint32_t batch_mism = MF01_ZERO;
    uint32_t pin_checks = MF01_ZERO;
    uint64_t run1_cycles = 0ULL;
    uint64_t run2_cycles = 0ULL;
    uint64_t multi_cycles = 0ULL;
    uint64_t multi2_cycles = 0ULL;
    uint64_t batch_cycles = 0ULL;
    uint8_t *in_host = NULL;
    uint8_t *out_host = NULL;
    int rc;
    int run1_rc = LITENPU_ERR_INVALID_ARG;
    int run2_rc = LITENPU_ERR_INVALID_ARG;
    int multi_rc = LITENPU_ERR_INVALID_ARG;
    int multi2_rc = LITENPU_ERR_INVALID_ARG;
    int batch_rc = LITENPU_ERR_INVALID_ARG;
    int status = MF01_STATUS_FAIL;

    if (argc != MF01_USAGE_ARGC) {
        fprintf(stderr,
                "Usage: %s <pkg> <in_raw> <gold_raw> <expect_runtime_pure> "
                "<layers> <hw_layers> <cpu_layers> <logical_ops> <padded_ops> <mode>\n",
                argv[0]);
        return MF01_STATUS_USAGE;
    }
    pkg_path  = argv[1];
    in_path   = argv[2];
    gold_path = argv[3];
    mode      = argv[10];
    if (!parse_u32(argv[4], &expect_runtime_pure) ||
        !parse_u32(argv[5], &expect_layers) ||
        !parse_u32(argv[6], &expect_hw) ||
        !parse_u32(argv[7], &expect_cpu) ||
        !parse_u64(argv[8], &expect_logical) ||
        !parse_u64(argv[9], &expect_padded)) {
        fprintf(stderr, "FAIL invalid numeric argument\n");
        return MF01_STATUS_USAGE;
    }
    mode_static_desc = (strcmp(mode, MF01_MODE_STATIC_DESC) == 0 ||
                        strcmp(mode, MF01_MODE_STATIC_DESC_NO_BAKE) == 0);
    mode_no_bake = (strcmp(mode, MF01_MODE_NO_BAKE) == 0 ||
                    strcmp(mode, MF01_MODE_STATIC_DESC_NO_BAKE) == 0);
    if (!mode_static_desc && !mode_no_bake &&
        strcmp(mode, MF01_MODE_DEFAULT) != 0) {
        fprintf(stderr, "FAIL unknown mode %s\n", mode);
        return MF01_STATUS_USAGE;
    }
    if (expect_runtime_pure > MF01_ONE || expect_layers == MF01_ZERO ||
        (expect_hw + expect_cpu) != expect_layers) {
        fprintf(stderr, "FAIL invalid expected plan values\n");
        return MF01_STATUS_USAGE;
    }

    pkg  = read_file_bytes(pkg_path, &pkg_len);
    in_raw = read_file_bytes(in_path, &in_len);
    gold = read_file_bytes(gold_path, &gold_len);
    if (pkg == NULL || in_raw == NULL || gold == NULL) {
        fprintf(stderr, "FAIL read files\n");
        goto cleanup;
    }
    memset(caller_descs, 0, sizeof(caller_descs));

    litenpu_mock_cfg_init_default(&mock_cfg);
    mock_cfg.num_cores          = MF01_MOCK_CORES;
    mock_cfg.feature_mask       = MF01_MOCK_FEATURE_MASK;
    mock_cfg.has_feature_mask   = true;
    mock_cfg.tile_m             = MF01_TILE_M;
    mock_cfg.tile_n             = MF01_TILE_N;
    mock_cfg.tile_k             = MF01_TILE_K;
    mock_cfg.simd_k             = MF01_SIMD_K;
    mock_cfg.lanes_n            = MF01_LANES_N;
    mock_cfg.dma_bytes          = MF01_DMA_BYTES;
    mock_cfg.use_zero_onchip    = true;
    mock_cfg.mem_is_device_local = 0u;
    mock_cfg.has_mem_local      = true;

    litenpu_device_cfg_init_default(&dev_cfg);
    dev_cfg.enable_irqs = false;
    dev_cfg.backend_cfg = &mock_cfg;

    rc = litenpu_open_uri("mock://", &dev_cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL open_uri rc=%d\n", rc);
        goto cleanup;
    }

    /* Public default enable_hw_baking remains true. */
    litenpu_runner_cfg_init_default(&rcfg);
    if (!rcfg.enable_hw_baking) {
        fprintf(stderr, "FAIL production default enable_hw_baking is false\n");
        goto cleanup;
    }
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.preferred_core  = LITENPU_CORE_ANY;
    if (mode_static_desc) {
        rcfg.static_desc_buf = caller_descs;
        rcfg.static_desc_cap = MF01_CALLER_DESC_COUNT;
    }
    if (mode_no_bake) {
        rcfg.enable_hw_baking = false;
    }

    /* Undersized caller static descriptor buffer is rejected before any write. */
    bad_rcfg = rcfg;
    bad_rcfg.static_desc_buf = caller_descs;
    bad_rcfg.static_desc_cap = MF01_CALLER_DESC_SMALL_CAP;
    rc = litenpu_runner_create(dev, pkg, pkg_len, &bad_rcfg, &bad_runner);
    if (rc != LITENPU_ERR_BOUNDS || bad_runner != NULL) {
        fprintf(stderr, "FAIL small static_desc expected BOUNDS got rc=%d runner=%p\n",
                rc, (void *)bad_runner);
        goto cleanup;
    }
    if (!all_zero(caller_descs, sizeof(caller_descs))) {
        fprintf(stderr, "FAIL rejected static_desc create wrote caller buffer\n");
        goto cleanup;
    }

    /* v4/v5/unknown ABI and bad magic clean rejection through both public loaders.
     * Run before the main runner claims the single static-profile runner slot. */
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = false; /* borrow caller/static blob on host-less static profile */
    mut = (uint8_t *)malloc(pkg_len);
    if (mut == NULL) {
        fprintf(stderr, "FAIL malloc\n");
        goto cleanup;
    }
    memcpy(mut, pkg, pkg_len);
    put_le32(mut + MF01_HEADER_MAGIC_OFFSET, MF01_PKG_MAGIC);
    put_le32(mut + MF01_HEADER_ABI_OFFSET, MF01_ABI_V4);
    rc = litenpu_runner_create(dev, mut, pkg_len, &rcfg, &bad_runner);
    if (rc != LITENPU_ERR_BAD_ABI || bad_runner != NULL) {
        fprintf(stderr, "FAIL v4 ABI runner_create expected BAD_ABI got rc=%d\n", rc);
        goto cleanup;
    }
    rc = litenpu_model_load_buffer(dev, mut, pkg_len, &mcfg, &bad_model);
    if (rc != LITENPU_ERR_BAD_ABI || bad_model != NULL) {
        fprintf(stderr, "FAIL v4 ABI model_load expected BAD_ABI got rc=%d\n", rc);
        goto cleanup;
    }
    put_le32(mut + MF01_HEADER_ABI_OFFSET, MF01_ABI_V5);
    rc = litenpu_runner_create(dev, mut, pkg_len, &rcfg, &bad_runner);
    if (rc != LITENPU_ERR_BAD_ABI || bad_runner != NULL) {
        fprintf(stderr, "FAIL v5 ABI runner_create expected BAD_ABI got rc=%d\n", rc);
        goto cleanup;
    }
    put_le32(mut + MF01_HEADER_MAGIC_OFFSET, MF01_BAD_MAGIC);
    put_le32(mut + MF01_HEADER_ABI_OFFSET, MF01_ABI_V6);
    rc = litenpu_runner_create(dev, mut, pkg_len, &rcfg, &bad_runner);
    if (rc != LITENPU_ERR_BAD_MAGIC || bad_runner != NULL) {
        fprintf(stderr, "FAIL bad magic expected BAD_MAGIC got rc=%d\n", rc);
        goto cleanup;
    }
    free(mut);
    mut = NULL;

    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL runner_create rc=%d\n", rc);
        goto cleanup;
    }

    /* Phase 5 metadata: workspace slot present, pure-HW flag matches compiled plan. */
    runner_arena_slots = litenpu_runner_num_arena_slots(runner);
    if (runner_arena_slots != MF01_EXPECTED_ARENA_SLOTS) {
        fprintf(stderr, "FAIL runner_num_arena_slots=%u expected=%u\n",
                runner_arena_slots, MF01_EXPECTED_ARENA_SLOTS);
        goto cleanup;
    }
    runner_pure = litenpu_runner_is_pure_hw_single_seg(runner) ? MF01_ONE : MF01_ZERO;
    if (runner_pure != expect_runtime_pure) {
        fprintf(stderr, "FAIL runner_is_pure_hw_single_seg=%u expected=%u\n",
                runner_pure, expect_runtime_pure);
        goto cleanup;
    }

    /* Baked caller static descriptor buffer is populated and stable; stream/no_bake stays untouched. */
    static_desc_untouched = all_zero(caller_descs, sizeof(caller_descs)) ? MF01_ONE : MF01_ZERO;
    static_desc_crc_before = litenpu_runner_crc32(
        (const uint8_t *)caller_descs, sizeof(caller_descs));
    if (mode_static_desc && !mode_no_bake && static_desc_untouched != MF01_ZERO) {
        fprintf(stderr, "FAIL Phase 5 baked static_desc_buf was not populated\n");
        goto cleanup;
    }
    if (mode_static_desc && mode_no_bake && static_desc_untouched != MF01_ONE) {
        fprintf(stderr, "FAIL static_desc_no_bake must not populate caller desc buffer\n");
        goto cleanup;
    }
    if (!mode_static_desc && static_desc_untouched != MF01_ONE) {
        fprintf(stderr, "FAIL unconfigured caller descriptor buffer was modified\n");
        goto cleanup;
    }

    if (litenpu_runner_get_pkg_summary(runner, &num_layers, &hw_layers, &cpu_layers,
                                       &arena_bytes) != LITENPU_OK ||
        num_layers != expect_layers || hw_layers != expect_hw ||
        cpu_layers != expect_cpu || (hw_layers + cpu_layers) != num_layers) {
        fprintf(stderr, "FAIL runner pkg summary layers=%u/%u hw=%u/%u cpu=%u/%u\n",
                num_layers, expect_layers, hw_layers, expect_hw,
                cpu_layers, expect_cpu);
        goto cleanup;
    }
    if (litenpu_runner_num_inputs(runner) != MF01_EXPECTED_IO_COUNT ||
        litenpu_runner_num_outputs(runner) != MF01_EXPECTED_IO_COUNT) {
        fprintf(stderr, "FAIL expected single-IO package\n");
        goto cleanup;
    }
    if (litenpu_runner_get_input_info(runner, 0u, &in_info) != LITENPU_OK ||
        litenpu_runner_get_output_info(runner, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL IO info\n");
        goto cleanup;
    }
    in_bytes  = in_info.byte_size;
    out_bytes = out_info.byte_size;
    if (in_len != (size_t)in_bytes || gold_len != (size_t)out_bytes) {
        fprintf(stderr, "FAIL input/gold size mismatch in=%zu/%u gold=%zu/%u\n",
                in_len, in_bytes, gold_len, out_bytes);
        goto cleanup;
    }

    /* Public model load/metadata path must observe the same v6 package. */
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    if (rc != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL model_load_buffer rc=%d\n", rc);
        goto cleanup;
    }
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_layers != num_layers ||
        minfo.num_inputs != MF01_EXPECTED_IO_COUNT ||
        minfo.num_outputs != MF01_EXPECTED_IO_COUNT) {
        fprintf(stderr, "FAIL model_get_info mismatch\n");
        goto cleanup;
    }
    if (litenpu_model_get_input_info(model, 0u, &model_in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &model_out_info) != LITENPU_OK ||
        memcmp(&model_in_info, &in_info, sizeof(in_info)) != 0 ||
        memcmp(&model_out_info, &out_info, sizeof(out_info)) != 0) {
        fprintf(stderr, "FAIL model/runner IO metadata mismatch\n");
        goto cleanup;
    }
    litenpu_model_destroy(model);
    model = NULL;

    in_alloc  = align_up_u32(in_bytes);
    out_alloc = align_up_u32(out_bytes);
    if (in_alloc < MF01_MIN_BO_BYTES) {
        in_alloc = MF01_MIN_BO_BYTES;
    }
    if (out_alloc < MF01_MIN_BO_BYTES) {
        out_alloc = MF01_MIN_BO_BYTES;
    }
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_alloc, &in_bo);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_alloc, &out_bo);
    }
    if (rc != LITENPU_OK || in_bo == NULL || out_bo == NULL ||
        litenpu_bo_host_ptr(in_bo) == NULL || litenpu_bo_host_ptr(out_bo) == NULL) {
        fprintf(stderr, "FAIL BO alloc rc=%d\n", rc);
        goto cleanup;
    }
    if (litenpu_bo_pin_count(in_bo) != MF01_ZERO ||
        litenpu_bo_pin_count(out_bo) != MF01_ZERO) {
        fprintf(stderr, "FAIL fresh BO pin counts not zero\n");
        goto cleanup;
    }
    in_host  = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);

    litenpu_drv_memcpy(in_host, in_raw, (size_t)in_bytes);
    memset(out_host, (int)MF01_OUTPUT_POISON, (size_t)out_bytes);
    rc = litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_TO_DEV);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL bo_sync rc=%d\n", rc);
        goto cleanup;
    }

    /* Phase 5 real execution: repeated synchronous run, 0-ULP vs golden. */
    memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
    run1_rc = litenpu_runner_run(runner, in_host, (size_t)in_bytes,
                                 out_host, (size_t)out_bytes, &stats);
    if (run1_rc != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run #1 rc=%d\n", run1_rc);
        goto cleanup;
    }
    run1_cycles = stats.hw_cycles;
    run1_stats = stats;
    {
        size_t first = (size_t)MF01_ZERO;
        run1_mism = count_mismatches(out_host, gold, (size_t)out_bytes, &first);
        if (run1_mism != MF01_ZERO) {
            fprintf(stderr, "FAIL runner_run #1 mismatches=%u first=%zu\n",
                    run1_mism, first);
            goto cleanup;
        }
    }
    if (check_stats("run1", &stats, expect_layers, expect_hw, expect_cpu,
                    expect_logical, expect_padded) != MF01_STATUS_OK) {
        goto cleanup;
    }
    if (litenpu_bo_pin_count(in_bo) != MF01_ZERO ||
        litenpu_bo_pin_count(out_bo) != MF01_ZERO) {
        fprintf(stderr, "FAIL run1 BO pin counts not zero\n");
        goto cleanup;
    }

    memset(out_host, (int)MF01_OUTPUT_POISON, (size_t)out_bytes);
    memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
    run2_rc = litenpu_runner_run(runner, in_host, (size_t)in_bytes,
                                 out_host, (size_t)out_bytes, &stats);
    if (run2_rc != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run #2 rc=%d\n", run2_rc);
        goto cleanup;
    }
    run2_cycles = stats.hw_cycles;
    {
        size_t first = (size_t)MF01_ZERO;
        run2_mism = count_mismatches(out_host, gold, (size_t)out_bytes, &first);
        if (run2_mism != MF01_ZERO) {
            fprintf(stderr, "FAIL runner_run #2 mismatches=%u first=%zu\n",
                    run2_mism, first);
            goto cleanup;
        }
    }
    if (check_stats("run2", &stats, expect_layers, expect_hw, expect_cpu,
                    expect_logical, expect_padded) != MF01_STATUS_OK) {
        goto cleanup;
    }
    if (!same_deterministic_stats(&stats, &run1_stats) ||
        (expect_hw > MF01_ZERO && run2_cycles > run1_cycles)) {
        fprintf(stderr,
                "FAIL repeated runner_run deterministic stats differ "
                "run1(cyc=%llu stall=%llu ops=%llu pad=%llu layers=%u/%u/%u) "
                "run2(cyc=%llu stall=%llu ops=%llu pad=%llu layers=%u/%u/%u)\n",
                (unsigned long long)run1_stats.hw_cycles,
                (unsigned long long)run1_stats.stall_cycles,
                (unsigned long long)run1_stats.logical_ops,
                (unsigned long long)run1_stats.padded_ops,
                run1_stats.total_layers, run1_stats.hw_layers,
                run1_stats.cpu_fallback_layers,
                (unsigned long long)stats.hw_cycles,
                (unsigned long long)stats.stall_cycles,
                (unsigned long long)stats.logical_ops,
                (unsigned long long)stats.padded_ops,
                stats.total_layers, stats.hw_layers,
                stats.cpu_fallback_layers);
        goto cleanup;
    }
    if (litenpu_bo_pin_count(in_bo) != MF01_ZERO ||
        litenpu_bo_pin_count(out_bo) != MF01_ZERO) {
        fprintf(stderr, "FAIL run2 BO pin counts not zero\n");
        goto cleanup;
    }

    {
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        litenpu_drv_memzero(&rin, sizeof(rin));
        litenpu_drv_memzero(&rout, sizeof(rout));
        memset(out_host, (int)MF01_OUTPUT_POISON, (size_t)out_bytes);
        rin.data = in_host;
        rin.byte_size = in_bytes;
        rin.bo_opt = in_bo;
        rout.data = out_host;
        rout.byte_size = out_bytes;
        rout.bo_opt = out_bo;
        memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
        multi_rc = litenpu_runner_run_multi(runner, &rin, MF01_ONE, &rout, MF01_ONE, &stats);
        if (multi_rc != LITENPU_OK) {
            fprintf(stderr, "FAIL runner_run_multi rc=%d\n", multi_rc);
            goto cleanup;
        }
        multi_cycles = stats.hw_cycles;
        {
            size_t first = (size_t)MF01_ZERO;
            multi_mism = count_mismatches(out_host, gold, (size_t)out_bytes, &first);
            if (multi_mism != MF01_ZERO) {
                fprintf(stderr, "FAIL runner_run_multi mismatches=%u first=%zu\n",
                        multi_mism, first);
                goto cleanup;
            }
        }
        if (check_stats("multi", &stats, expect_layers, expect_hw, expect_cpu,
                        expect_logical, expect_padded) != MF01_STATUS_OK) {
            goto cleanup;
        }
        /*
         * Direct-BO override bindings legitimately differ from the workspace
         * bindings used by runner_run, so the first direct-BO call may emit
         * binding-setup OP_SET_BASE descriptors counted by mock perf_cycles
         * (at most one per overridden input/output space). Assert steady-state
         * stats equality, allow only those bounded setup cycles, and compare a
         * repeated direct-BO call for deterministic steady-state cycles.
         */
        if (!same_deterministic_stats(&stats, &run1_stats) ||
            (expect_hw > MF01_ZERO &&
             (multi_cycles < run2_cycles ||
              (multi_cycles - run2_cycles) > (uint64_t)MF01_MAX_OP_SET_BASE_CYCLES))) {
            fprintf(stderr,
                    "FAIL runner_run_multi deterministic stats differ "
                    "run2(cyc=%llu stall=%llu ops=%llu pad=%llu layers=%u/%u/%u) "
                    "multi(cyc=%llu stall=%llu ops=%llu pad=%llu layers=%u/%u/%u)\n",
                    (unsigned long long)run2_cycles,
                    (unsigned long long)run1_stats.stall_cycles,
                    (unsigned long long)run1_stats.logical_ops,
                    (unsigned long long)run1_stats.padded_ops,
                    run1_stats.total_layers, run1_stats.hw_layers,
                    run1_stats.cpu_fallback_layers,
                    (unsigned long long)stats.hw_cycles,
                    (unsigned long long)stats.stall_cycles,
                    (unsigned long long)stats.logical_ops,
                    (unsigned long long)stats.padded_ops,
                    stats.total_layers, stats.hw_layers,
                    stats.cpu_fallback_layers);
            goto cleanup;
        }
        if (litenpu_bo_pin_count(in_bo) != MF01_ZERO ||
            litenpu_bo_pin_count(out_bo) != MF01_ZERO) {
            fprintf(stderr, "FAIL run_multi BO pin counts not zero\n");
            goto cleanup;
        }

        /* Repeated direct-BO call: same bindings, no setup cycles, same stats. */
        memset(out_host, (int)MF01_OUTPUT_POISON, (size_t)out_bytes);
        memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
        multi2_rc = litenpu_runner_run_multi(runner, &rin, MF01_ONE, &rout, MF01_ONE, &stats);
        if (multi2_rc != LITENPU_OK) {
            fprintf(stderr, "FAIL runner_run_multi #2 rc=%d\n", multi2_rc);
            goto cleanup;
        }
        multi2_cycles = stats.hw_cycles;
        {
            size_t first = (size_t)MF01_ZERO;
            multi2_mism = count_mismatches(out_host, gold, (size_t)out_bytes, &first);
            if (multi2_mism != MF01_ZERO) {
                fprintf(stderr, "FAIL runner_run_multi #2 mismatches=%u first=%zu\n",
                        multi2_mism, first);
                goto cleanup;
            }
        }
        if (check_stats("multi2", &stats, expect_layers, expect_hw, expect_cpu,
                        expect_logical, expect_padded) != MF01_STATUS_OK) {
            goto cleanup;
        }
        if (!same_deterministic_stats(&stats, &run1_stats) ||
            multi2_cycles != run2_cycles || multi2_cycles > multi_cycles) {
            fprintf(stderr,
                    "FAIL runner_run_multi #2 steady-state stats differ "
                    "run2_cycles=%llu multi_cycles=%llu multi2_cycles=%llu\n",
                    (unsigned long long)run2_cycles,
                    (unsigned long long)multi_cycles,
                    (unsigned long long)multi2_cycles);
            goto cleanup;
        }
        if (litenpu_bo_pin_count(in_bo) != MF01_ZERO ||
            litenpu_bo_pin_count(out_bo) != MF01_ZERO) {
            fprintf(stderr, "FAIL run_multi #2 BO pin counts not zero\n");
            goto cleanup;
        }
    }

    in_stride  = align_up_u32(in_bytes);
    out_stride = align_up_u32(out_bytes);
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                          (uint64_t)MF01_BATCH_SIZE * (uint64_t)in_stride, &batch_in_bo);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT,
                              (uint64_t)MF01_BATCH_SIZE * (uint64_t)out_stride, &batch_out_bo);
    }
    if (rc != LITENPU_OK || batch_in_bo == NULL || batch_out_bo == NULL ||
        litenpu_bo_host_ptr(batch_in_bo) == NULL ||
        litenpu_bo_host_ptr(batch_out_bo) == NULL) {
        fprintf(stderr, "FAIL batch BO alloc rc=%d\n", rc);
        goto cleanup;
    }
    {
        uint32_t f;
        uint8_t *batch_in_host = (uint8_t *)litenpu_bo_host_ptr(batch_in_bo);
        uint8_t *batch_out_host = (uint8_t *)litenpu_bo_host_ptr(batch_out_bo);
        for (f = MF01_ZERO; f < MF01_BATCH_SIZE; ++f) {
            memset(batch_in_host + (size_t)f * (size_t)in_stride, 0, (size_t)in_stride);
            litenpu_drv_memcpy(batch_in_host + (size_t)f * (size_t)in_stride,
                               in_raw, (size_t)in_bytes);
        }
        memset(batch_out_host, (int)MF01_OUTPUT_POISON,
               (size_t)MF01_BATCH_SIZE * (size_t)out_stride);

        /* Unsupported/unknown batch flags reject deterministically without output mutation. */
        memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
        rc = litenpu_runner_run_batch_bo(runner, batch_in_bo, in_stride,
                                         batch_out_bo, out_stride, MF01_BATCH_SIZE,
                                         (uint32_t)LITENPU_BATCH_FLAG_SPREAD, &stats);
        if (rc != LITENPU_ERR_UNSUPPORTED_OP || !all_zero(&stats, sizeof(stats))) {
            fprintf(stderr, "FAIL batch SPREAD reject rc=%d stats_zero=%d\n",
                    rc, all_zero(&stats, sizeof(stats)));
            goto cleanup;
        }
        if (!all_byte(batch_out_host, (size_t)MF01_BATCH_SIZE * (size_t)out_stride,
                      MF01_OUTPUT_POISON)) {
            fprintf(stderr, "FAIL rejected SPREAD batch mutated output\n");
            goto cleanup;
        }
        memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
        rc = litenpu_runner_run_batch_bo(runner, batch_in_bo, in_stride,
                                         batch_out_bo, out_stride, MF01_BATCH_SIZE,
                                         MF01_BAD_BATCH_FLAG, &stats);
        if (rc != LITENPU_ERR_INVALID_ARG || !all_zero(&stats, sizeof(stats))) {
            fprintf(stderr, "FAIL batch unknown flag reject rc=%d stats_zero=%d\n",
                    rc, all_zero(&stats, sizeof(stats)));
            goto cleanup;
        }
        if (!all_byte(batch_out_host, (size_t)MF01_BATCH_SIZE * (size_t)out_stride,
                      MF01_OUTPUT_POISON)) {
            fprintf(stderr, "FAIL rejected unknown-flag batch mutated output\n");
            goto cleanup;
        }
        if (litenpu_bo_pin_count(batch_in_bo) != MF01_ZERO ||
            litenpu_bo_pin_count(batch_out_bo) != MF01_ZERO) {
            fprintf(stderr, "FAIL rejected batch BO pin counts not zero\n");
            goto cleanup;
        }

        batch_flags = (expect_runtime_pure != MF01_ZERO)
            ? (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : (uint32_t)MF01_ZERO;
        memset(&stats, (int)MF01_STATS_POISON, sizeof(stats));
        batch_rc = litenpu_runner_run_batch_bo(runner, batch_in_bo, in_stride,
                                               batch_out_bo, out_stride, MF01_BATCH_SIZE,
                                               batch_flags, &stats);
        if (batch_rc != LITENPU_OK) {
            fprintf(stderr, "FAIL runner_run_batch_bo rc=%d\n", batch_rc);
            goto cleanup;
        }
        batch_cycles = stats.hw_cycles;
        for (f = MF01_ZERO; f < MF01_BATCH_SIZE; ++f) {
            size_t first = (size_t)MF01_ZERO;
            uint32_t mm = count_mismatches(
                batch_out_host + (size_t)f * (size_t)out_stride,
                gold, (size_t)out_bytes, &first);
            batch_mism += mm;
        }
        if (batch_mism != MF01_ZERO) {
            fprintf(stderr, "FAIL batch mismatches=%u\n", batch_mism);
            goto cleanup;
        }
        if (check_stats("batch", &stats, expect_layers, expect_hw, expect_cpu,
                        expect_logical * (uint64_t)MF01_BATCH_SIZE,
                        expect_padded * (uint64_t)MF01_BATCH_SIZE) != MF01_STATUS_OK) {
            goto cleanup;
        }
        if (litenpu_bo_pin_count(batch_in_bo) != MF01_ZERO ||
            litenpu_bo_pin_count(batch_out_bo) != MF01_ZERO) {
            fprintf(stderr, "FAIL batch BO pin counts not zero\n");
            goto cleanup;
        }
    }

    /* BO pin/free lifecycle: pinned BO cannot be freed until unpinned. */
    rc = litenpu_bo_pin(dev, in_bo);
    if (rc != LITENPU_OK || litenpu_bo_pin_count(in_bo) != MF01_ONE) {
        fprintf(stderr, "FAIL bo_pin rc=%d pin_count=%u\n",
                rc, litenpu_bo_pin_count(in_bo));
        goto cleanup;
    }
    rc = litenpu_bo_free(dev, in_bo);
    if (rc != LITENPU_ERR_BUSY || litenpu_bo_pin_count(in_bo) != MF01_ONE) {
        fprintf(stderr, "FAIL pinned bo_free expected BUSY got rc=%d pin_count=%u\n",
                rc, litenpu_bo_pin_count(in_bo));
        goto cleanup;
    }
    rc = litenpu_bo_unpin(dev, in_bo);
    if (rc != LITENPU_OK || litenpu_bo_pin_count(in_bo) != MF01_ZERO) {
        fprintf(stderr, "FAIL bo_unpin rc=%d pin_count=%u\n",
                rc, litenpu_bo_pin_count(in_bo));
        goto cleanup;
    }
    pin_checks = MF01_ONE;

    static_desc_untouched_after = all_zero(caller_descs, sizeof(caller_descs))
        ? MF01_ONE : MF01_ZERO;
    static_desc_crc_after = litenpu_runner_crc32(
        (const uint8_t *)caller_descs, sizeof(caller_descs));
    static_desc_crc_stable = (static_desc_crc_after == static_desc_crc_before)
        ? MF01_ONE : MF01_ZERO;
    if (static_desc_untouched_after != static_desc_untouched ||
        static_desc_crc_stable != MF01_ONE) {
        fprintf(stderr, "FAIL caller static_desc buffer changed across runs\n");
        goto cleanup;
    }

    printf("PASS mode=%s runtime_pure=%u arena_slots=%u layers=%u hw=%u cpu=%u "
           "logical_ops=%llu padded_ops=%llu "
           "run1_rc=%d run2_rc=%d multi_rc=%d multi2_rc=%d batch_rc=%d "
           "run1_cycles=%llu run2_cycles=%llu multi_cycles=%llu multi2_cycles=%llu "
           "batch_cycles=%llu "
           "run1_mism=%u run2_mism=%u multi_mism=%u multi2_mism=%u batch_mism=%u "
           "static_desc_untouched=%u static_desc_crc_stable=%u pin_checks=%u\n",
           mode, runner_pure, runner_arena_slots, num_layers, hw_layers, cpu_layers,
           (unsigned long long)expect_logical, (unsigned long long)expect_padded,
           run1_rc, run2_rc, multi_rc, multi2_rc, batch_rc,
           (unsigned long long)run1_cycles, (unsigned long long)run2_cycles,
           (unsigned long long)multi_cycles, (unsigned long long)multi2_cycles,
           (unsigned long long)batch_cycles,
           run1_mism, run2_mism, multi_mism, multi2_mism, batch_mism,
           static_desc_untouched, static_desc_crc_stable, pin_checks);
    status = MF01_STATUS_OK;

cleanup:
    if (mut != NULL) {
        free(mut);
    }
    if (bad_model != NULL) {
        litenpu_model_destroy(bad_model);
    }
    if (bad_runner != NULL) {
        litenpu_runner_destroy(bad_runner);
    }
    if (dev != NULL) {
        if (batch_in_bo != NULL) {
            if (litenpu_bo_free(dev, batch_in_bo) != LITENPU_OK) {
                status = MF01_STATUS_FAIL;
            }
            batch_in_bo = NULL;
        }
        if (batch_out_bo != NULL) {
            if (litenpu_bo_free(dev, batch_out_bo) != LITENPU_OK) {
                status = MF01_STATUS_FAIL;
            }
            batch_out_bo = NULL;
        }
        if (in_bo != NULL) {
            if (litenpu_bo_free(dev, in_bo) != LITENPU_OK) {
                status = MF01_STATUS_FAIL;
            }
            in_bo = NULL;
        }
        if (out_bo != NULL) {
            if (litenpu_bo_free(dev, out_bo) != LITENPU_OK) {
                status = MF01_STATUS_FAIL;
            }
            out_bo = NULL;
        }
    }
    if (model != NULL) {
        litenpu_model_destroy(model);
    }
    if (runner != NULL) {
        litenpu_runner_destroy(runner);
    }
    if (dev != NULL) {
        litenpu_close(dev);
    }
    free(pkg);
    free(in_raw);
    free(gold);
    return status;
}
"""


def _compile_host_runner_binary(
    work_dir: Path,
    bin_name: str,
    *,
    static_profile: bool,
) -> Path:
    cc = _find_compiler("CC", "gcc")
    if cc is None:
        raise RuntimeError("Host C compiler not found on PATH (CC / gcc)")

    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    manifest_path = _REPO_ROOT / "driver" / "sources.mk"
    obj_dir = work_dir / f"objs_{bin_name}"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / bin_name
    src_path = work_dir / f"{bin_name}.c"
    src_path.write_text(_RUNNER_BAKING_HARNESS_C, encoding="utf-8")

    common_sources = sorted(com_dir.glob("*.c"))
    backend_sources = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    if not static_profile:
        prod_sources = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        linux_platform = [p for p in prod_sources if p.name == "linux_platform.c"]
        if len(linux_platform) != 1:
            raise AssertionError("linux_platform.c missing from canonical driver/sources.mk")
        backend_sources.extend(linux_platform)
    sources = [src_path, *common_sources, *backend_sources]
    for source in sources:
        if not source.is_file():
            raise AssertionError(f"required C source missing: {source}")

    extra_flags = ["-DLITENPU_PROFILE_BAREMETAL=1"] if static_profile else []
    common_cflags = [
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
        *extra_flags,
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        std = "-std=gnu99" if src.parent == bak_dir else "-std=c99"
        cmd = [cc, std, *common_cflags, "-c", str(src), "-o", str(obj)]
        return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(sources))) as pool:
        for src, (obj, proc) in zip(sources, pool.map(_compile_one, sources)):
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


def _make_hybrid_model():
    rng = np.random.default_rng(2026)
    b = OnnxQDQGraphBuilder("mf01_hybrid", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 10, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 10))


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("mf01_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _compile_and_golden(model, hw_config: HardwareConfig):
    compiled = compile_onnx_to_package(model, hw_config=hw_config)
    gir = compiled.graph_ir
    sample = generate_distribution_sample(
        "uniform",
        tuple(int(v) for v in gir.input_nchw_shape),
        float(gir.input_scale),
        int(gir.input_zp),
        gir.input_dtype,
        seed=2026,
    )
    q_in = np.ascontiguousarray(quantize_for_graph(gir, sample.x_fp32, sample.q_override))
    expected = np.ascontiguousarray(
        GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_config).run(q_in)
    ).reshape(-1)
    return compiled, q_in, expected


def _expected_runtime_plan(compiled, comp: dict) -> dict[str, int]:
    """Derive truthful C runner plan metadata/stats expectations from the v6 plan."""
    steps = list(compiled.parsed.steps)
    compute_hw = int(ps.StepKind.COMPUTE_HW)
    hw_layers = 0
    cpu_layers = 0
    segments = 0
    cur_end: int | None = None
    for step in steps:
        if int(step.kind) == compute_hw:
            start = int(step.template_offset)
            end = start + int(step.template_size)
            if cur_end is None or start != cur_end:
                segments += 1
            cur_end = end
            hw_layers += 1
        else:
            cur_end = None
            cpu_layers += 1
    pure = hw_layers > 0 and cpu_layers == 0 and segments == 1
    logical_ops = int(comp["logical_ops_per_inf"])
    padded_ops = int(comp["padded_ops_per_inf"])
    if logical_ops <= 0 or padded_ops < logical_ops:
        raise AssertionError(
            f"invalid expected ops logical={logical_ops} padded={padded_ops}"
        )
    return {
        "total_layers": len(steps),
        "hw_layers": hw_layers,
        "cpu_layers": cpu_layers,
        "pure": 1 if pure else 0,
        "logical_ops": logical_ops,
        "padded_ops": padded_ops,
    }


def _assert_stats_truthful(
    tc: unittest.TestCase,
    stats: dict,
    *,
    total_layers: int,
    hw_layers: int,
    cpu_layers: int,
    logical_ops: int,
    padded_ops: int,
    context: str,
) -> None:
    tc.assertEqual(int(stats.get("total_layers", -1)), total_layers, f"{context}: total_layers")
    tc.assertEqual(int(stats.get("hw_layers", -1)), hw_layers, f"{context}: hw_layers")
    tc.assertEqual(
        int(stats.get("cpu_fallback_layers", -1)), cpu_layers, f"{context}: cpu_fallback_layers"
    )
    tc.assertEqual(int(stats.get("logical_ops", -1)), logical_ops, f"{context}: logical_ops")
    tc.assertEqual(int(stats.get("padded_ops", -1)), padded_ops, f"{context}: padded_ops")
    tc.assertGreater(logical_ops, 0, f"{context}: logical_ops nonzero")
    tc.assertGreaterEqual(padded_ops, logical_ops, f"{context}: padded_ops >= logical_ops")
    hw_cycles = int(stats.get("hw_cycles", -1))
    if hw_layers > 0:
        tc.assertGreater(hw_cycles, 0, f"{context}: hw_cycles nonzero")
    else:
        tc.assertEqual(hw_cycles, 0, f"{context}: hw_cycles zero without HW layers")
    stall_cycles = int(stats.get("stall_cycles", -1))
    tc.assertGreaterEqual(stall_cycles, 0, f"{context}: stall_cycles non-negative")
    tc.assertLessEqual(stall_cycles, hw_cycles, f"{context}: stall_cycles <= hw_cycles")
    elapsed_us = int(stats.get("elapsed_us", -1))
    tc.assertGreaterEqual(elapsed_us, 0, f"{context}: elapsed_us non-negative")
    expected_g100 = 0
    if elapsed_us > 0 and logical_ops > 0 and elapsed_us <= ((1 << 64) - 1) // 10:
        expected_g100 = logical_ops // (elapsed_us * 10)
        if expected_g100 > 0xFFFFFFFF:
            expected_g100 = 0xFFFFFFFF
    tc.assertEqual(int(stats.get("gops_x100", -1)), expected_g100, f"{context}: gops_x100")


class TestV4Mf01RunnerBaking(unittest.TestCase):
    """Phase 5 v6 runner baking config/metadata, real execution and clean rejects."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("refactor", "P5", "MIGRATE_MF01", "work")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls._static_bin = _compile_host_runner_binary(
            cls._work_root, "runner_baking_static", static_profile=True
        )
        cls._heap_bin = _compile_host_runner_binary(
            cls._work_root, "runner_baking_heap", static_profile=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def _run_case(
        self,
        bin_path: Path,
        tag: str,
        compiled,
        q_in,
        expected,
        plan: dict[str, int],
        mode: str = "default",
    ) -> None:
        case_dir = self._work_root / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        pkg_p = case_dir / "model.pkg.bin"
        in_p = case_dir / "in.bin"
        gold_p = case_dir / "gold.bin"
        pkg_p.write_bytes(compiled.pkg_bytes)
        in_p.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).tobytes())
        gold_p.write_bytes(np.ascontiguousarray(expected).view(np.uint8).tobytes())
        args = [
            str(bin_path),
            str(pkg_p),
            str(in_p),
            str(gold_p),
            str(plan["pure"]),
            str(plan["total_layers"]),
            str(plan["hw_layers"]),
            str(plan["cpu_layers"]),
            str(plan["logical_ops"]),
            str(plan["padded_ops"]),
            mode,
        ]
        proc = subprocess.run(
            args,
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"{tag} runner baking harness failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        pass_lines = [
            line for line in proc.stdout.splitlines() if line.startswith("PASS ")
        ]
        self.assertEqual(
            len(pass_lines),
            1,
            f"{tag} expected one PASS line:\n{proc.stdout}\n{proc.stderr}",
        )
        fields: dict[str, str] = {}
        for token in pass_lines[0].split()[1:]:
            key, sep, value = token.partition("=")
            self.assertTrue(sep, f"{tag} malformed PASS token {token!r}")
            fields[key] = value
        self.assertEqual(fields.get("mode"), mode, f"{tag} PASS mode mismatch")
        self.assertEqual(int(fields.get("runtime_pure", -1)), plan["pure"], f"{tag} runtime_pure")
        self.assertEqual(int(fields.get("arena_slots", -1)), 1, f"{tag} arena_slots")
        self.assertEqual(int(fields.get("layers", -1)), plan["total_layers"], f"{tag} layers")
        self.assertEqual(int(fields.get("hw", -1)), plan["hw_layers"], f"{tag} hw_layers")
        self.assertEqual(int(fields.get("cpu", -1)), plan["cpu_layers"], f"{tag} cpu_layers")
        self.assertEqual(
            int(fields.get("logical_ops", -1)), plan["logical_ops"], f"{tag} logical_ops"
        )
        self.assertEqual(
            int(fields.get("padded_ops", -1)), plan["padded_ops"], f"{tag} padded_ops"
        )
        for key in ("run1_rc", "run2_rc", "multi_rc", "multi2_rc", "batch_rc"):
            self.assertEqual(int(fields.get(key, 1)), 0, f"{tag} {key}")
        for key in ("run1_mism", "run2_mism", "multi_mism", "multi2_mism", "batch_mism"):
            self.assertEqual(int(fields.get(key, -1)), 0, f"{tag} {key}")
        run1_cycles = int(fields.get("run1_cycles", -1))
        run2_cycles = int(fields.get("run2_cycles", -1))
        multi_cycles = int(fields.get("multi_cycles", -1))
        multi2_cycles = int(fields.get("multi2_cycles", -1))
        batch_cycles = int(fields.get("batch_cycles", -1))
        if plan["hw_layers"] > 0:
            self.assertGreater(run1_cycles, 0, f"{tag} run1 cycles")
            self.assertGreaterEqual(run1_cycles, run2_cycles, f"{tag} first run >= steady cycles")
            self.assertGreaterEqual(
                multi_cycles, run2_cycles, f"{tag} direct-BO multi >= steady workspace cycles"
            )
            self.assertLessEqual(
                multi_cycles - run2_cycles,
                2,
                f"{tag} direct-BO binding setup cycles bounded (<=2 OP_SET_BASE)",
            )
            self.assertEqual(
                multi2_cycles,
                run2_cycles,
                f"{tag} repeated direct-BO steady cycles after binding setup",
            )
            self.assertLessEqual(
                multi2_cycles, multi_cycles, f"{tag} repeated direct-BO cycles non-increasing"
            )
            self.assertGreater(batch_cycles, 0, f"{tag} batch cycles")
        expected_untouched = 1 if mode != "static_desc" else 0
        self.assertEqual(
            int(fields.get("static_desc_untouched", -1)),
            expected_untouched,
            f"{tag} static_desc_untouched",
        )
        self.assertEqual(int(fields.get("static_desc_crc_stable", -1)), 1, f"{tag} desc crc stable")
        self.assertEqual(int(fields.get("pin_checks", -1)), 1, f"{tag} BO pin/free checks")

    def test_01_hybrid_repeated_run_and_batch_0ulp_static_and_heap(self) -> None:
        hw_config = HardwareConfig(features="FULL")
        compiled, q_in, expected = _compile_and_golden(_make_hybrid_model(), hw_config)
        comp = profile_structure(compiled, hw_config)["compile"]
        self.assertGreaterEqual(int(comp.get("hybrid_layers") or 0), 1)
        self.assertFalse(bool(comp.get("pure_hw_single_seg")))
        # v6 package remains positive for the Python oracle and executes through Phase 5 runtime.
        self.assertGreaterEqual(len(compiled.parsed.steps), 2)
        self.assertEqual(len(compiled.io_bindings), 2)
        plan = _expected_runtime_plan(compiled, comp)
        self._run_case(self._static_bin, "hybrid_static", compiled, q_in, expected, plan)
        self._run_case(self._heap_bin, "hybrid_heap", compiled, q_in, expected, plan)
        self._run_case(
            self._static_bin, "hybrid_static_caller_desc", compiled, q_in, expected, plan, "static_desc"
        )
        self._run_case(
            self._heap_bin, "hybrid_heap_caller_desc", compiled, q_in, expected, plan, "static_desc"
        )
        self._run_case(
            self._static_bin, "hybrid_static_no_bake", compiled, q_in, expected, plan, "no_bake"
        )
        self._run_case(
            self._heap_bin, "hybrid_heap_no_bake", compiled, q_in, expected, plan, "no_bake"
        )
        self._run_case(
            self._static_bin,
            "hybrid_static_caller_desc_no_bake",
            compiled,
            q_in,
            expected,
            plan,
            "static_desc_no_bake",
        )
        self._run_case(
            self._heap_bin,
            "hybrid_heap_caller_desc_no_bake",
            compiled,
            q_in,
            expected,
            plan,
            "static_desc_no_bake",
        )

    def test_02_zero_hybrid_pure_baked_repeated_run_and_batch_0ulp(self) -> None:
        hw_config = HardwareConfig(features="FULL")
        compiled, q_in, expected = _compile_and_golden(_make_pure_model(), hw_config)
        comp = profile_structure(compiled, hw_config)["compile"]
        self.assertEqual(int(comp.get("hybrid_layers") or 0), 0)
        self.assertEqual(int(comp.get("cpu_fallback_layers") or 0), 0)
        self.assertTrue(bool(comp.get("pure_hw_single_seg")))
        self.assertGreaterEqual(len(compiled.parsed.steps), 2)
        self.assertEqual(len(compiled.io_bindings), 2)
        plan = _expected_runtime_plan(compiled, comp)
        self.assertEqual(plan["pure"], 1)
        self._run_case(self._static_bin, "pure_static", compiled, q_in, expected, plan)
        self._run_case(self._heap_bin, "pure_heap", compiled, q_in, expected, plan)
        self._run_case(
            self._static_bin, "pure_static_caller_desc", compiled, q_in, expected, plan, "static_desc"
        )
        self._run_case(
            self._heap_bin, "pure_heap_caller_desc", compiled, q_in, expected, plan, "static_desc"
        )
        self._run_case(
            self._static_bin, "pure_static_no_bake", compiled, q_in, expected, plan, "no_bake"
        )
        self._run_case(
            self._heap_bin, "pure_heap_no_bake", compiled, q_in, expected, plan, "no_bake"
        )
        self._run_case(
            self._static_bin,
            "pure_static_caller_desc_no_bake",
            compiled,
            q_in,
            expected,
            plan,
            "static_desc_no_bake",
        )
        self._run_case(
            self._heap_bin,
            "pure_heap_caller_desc_no_bake",
            compiled,
            q_in,
            expected,
            plan,
            "static_desc_no_bake",
        )

    def _assert_probe_execution(
        self,
        probe: dict,
        plan: dict[str, int],
        *,
        input_bytes: int,
        output_bytes: int,
        batch_size: int,
    ) -> None:
        self.assertTrue(probe.get("available"), probe)
        self.assertEqual(int(probe.get("probe_process_rc", 1)), 0, probe)
        self.assertEqual(int(probe.get("rc", 1)), 0, probe)
        self.assertIs(probe.get("enable_hw_baking"), True, probe)
        model_load = probe.get("shared_model_buffer_load") or {}
        self.assertEqual(int(model_load.get("rc", 1)), 0, probe)
        self.assertTrue(model_load.get("ok"), probe)

        static_profile = probe.get("static_profile") or {}
        self.assertEqual(int(static_profile.get("macro_LITENPU_PROFILE_BAREMETAL", 0)), 1)
        self.assertEqual(int(static_profile.get("runner_static_max_slots", 0)), 4)
        self.assertEqual(int(static_profile.get("second_runner_create_rc", -1)), 0)
        self.assertEqual(
            int(static_profile.get("runner_create_ok_count", 0)),
            int(static_profile.get("runner_static_max_slots", 0)),
        )
        self.assertEqual(
            int(static_profile.get("runner_create_exhausted_rc", 0)), _ERR_POOL_EXHAUSTED
        )
        self.assertTrue(static_profile.get("static_slots_enforced"), static_profile)
        self.assertTrue(static_profile.get("scheduler_pool_macros_ok"), static_profile)
        self.assertTrue(static_profile.get("scheduler_pool_within_16k"), static_profile)
        self.assertLessEqual(
            int(static_profile.get("scheduler_pool_bytes", 1 << 30)),
            int(static_profile.get("scheduler_pool_budget_bytes", 18432)),
            static_profile,
        )

        model = probe.get("model") or {}
        self.assertEqual(int(model.get("num_layers", -1)), plan["total_layers"])
        self.assertEqual(int(model.get("hw_layers", -1)), plan["hw_layers"])
        self.assertEqual(int(model.get("cpu_fallback_layers", -1)), plan["cpu_layers"])
        self.assertEqual(int(model.get("input_bytes", -1)), input_bytes)
        self.assertEqual(int(model.get("output_bytes", -1)), output_bytes)
        self.assertIs(
            model.get("pure_hw_single_seg"), bool(plan["pure"]), f"probe model: {model}"
        )

        run = probe.get("runner_run") or {}
        self.assertEqual(int(run.get("rc", 1)), 0, run)
        self.assertEqual(int(run.get("bo_rc", 1)), 0, run)
        self.assertEqual(int(run.get("bo_sync_rc", 1)), 0, run)
        _assert_stats_truthful(
            self,
            run.get("stats") or {},
            total_layers=plan["total_layers"],
            hw_layers=plan["hw_layers"],
            cpu_layers=plan["cpu_layers"],
            logical_ops=plan["logical_ops"],
            padded_ops=plan["padded_ops"],
            context="probe run",
        )
        gold_check = run.get("gold_check") or {}
        self.assertTrue(gold_check.get("match"), run)
        self.assertEqual(int(gold_check.get("mismatches", -1)), 0, run)
        self.assertEqual(int(gold_check.get("max_abs_diff", -1)), 0, run)
        self.assertEqual(int(gold_check.get("checked_bytes", -1)), output_bytes, run)

        batch = probe.get("batch") or {}
        self.assertEqual(int(batch.get("rc", 1)), 0, batch)
        self.assertEqual(int(batch.get("batch_size", -1)), batch_size, batch)
        expected_dma_flag = bool(plan["pure"])
        self.assertIs(bool(batch.get("dma_coherent_flag")), expected_dma_flag, batch)
        _assert_stats_truthful(
            self,
            batch.get("stats") or {},
            total_layers=plan["total_layers"],
            hw_layers=plan["hw_layers"],
            cpu_layers=plan["cpu_layers"],
            logical_ops=plan["logical_ops"] * batch_size,
            padded_ops=plan["padded_ops"] * batch_size,
            context="probe batch",
        )
        batch_gold = batch.get("gold_check") or {}
        self.assertTrue(batch_gold.get("match"), batch)
        self.assertEqual(int(batch_gold.get("mismatches", -1)), 0, batch)
        self.assertEqual(int(batch_gold.get("max_abs_diff", -1)), 0, batch)
        self.assertEqual(
            int(batch_gold.get("checked_bytes", -1)), output_bytes * batch_size, batch
        )

    def test_03_profiling_probe_exercises_production_baked_path(self) -> None:
        hw_config = HardwareConfig(features="FULL")

        hybrid_compiled, hybrid_in, hybrid_gold = _compile_and_golden(
            _make_hybrid_model(), hw_config
        )
        hybrid_comp = profile_structure(hybrid_compiled, hw_config)["compile"]
        hybrid_plan = _expected_runtime_plan(hybrid_compiled, hybrid_comp)
        h_probe = run_baremetal_runner_probe(
            hybrid_compiled,
            hw_config,
            hybrid_in,
            hybrid_gold,
            cache_dir=self._work_root / "probe_hybrid",
        )
        self._assert_probe_execution(
            h_probe,
            hybrid_plan,
            input_bytes=int(np.ascontiguousarray(hybrid_in).nbytes),
            output_bytes=int(np.ascontiguousarray(hybrid_gold).nbytes),
            batch_size=2,
        )

        pure_compiled, pure_in, pure_gold = _compile_and_golden(
            _make_pure_model(), hw_config
        )
        pure_comp = profile_structure(pure_compiled, hw_config)["compile"]
        pure_plan = _expected_runtime_plan(pure_compiled, pure_comp)
        self.assertEqual(pure_plan["pure"], 1)
        p_probe = run_baremetal_runner_probe(
            pure_compiled,
            hw_config,
            pure_in,
            pure_gold,
            cache_dir=self._work_root / "probe_pure",
        )
        self._assert_probe_execution(
            p_probe,
            pure_plan,
            input_bytes=int(np.ascontiguousarray(pure_in).nbytes),
            output_bytes=int(np.ascontiguousarray(pure_gold).nbytes),
            batch_size=2,
        )

        audit = baremetal_static_audit(force=True)
        shared = audit["shared_driver_common_static"]
        self.assertTrue(bool(shared.get("shared_zero_malloc_scan_ok")))
        self.assertEqual(int(shared.get("runner_static_max_slots_baremetal_profile") or 0), 4)
        self.assertEqual(int(shared.get("runner_static_max_slots_host") or 0), 4)
        self.assertEqual(int(shared.get("context_static_contexts_baremetal_profile") or 0), 4)
        self.assertEqual(int(shared.get("session_static_sessions_baremetal_profile") or 0), 4)
        self.assertEqual(int(shared.get("session_static_models_baremetal_profile") or 0), 2)
        self.assertEqual(int(shared.get("session_async_slots") or 0), 2)
        self.assertEqual(int(shared.get("model_template_slot_bytes") or 0), 32768)
        note = str(shared.get("static_pool_limits_note") or "")
        for token in ("4 runner slots", "4 contexts", "2 model slots", "4 session slots",
                      "16384 B plan-cache slot", "32768 B shared-template slot",
                      "22528 B runner scratch", "655360 B total static pool budget"):
            self.assertIn(token, note)
        self.assertEqual(
            audit["baremetal_backend_static"].get("timer_source"),
            "timer0 > rdcycle > sw_tick",
        )
        baked_paths = shared.get("descriptor_buf_baked_paths")
        self.assertIsInstance(baked_paths, dict)
        self.assertEqual(
            set(baked_paths), {"static_baremetal", "heap_linux_host", "caller_static_desc"}
        )
        self.assertTrue(all(isinstance(v, bool) for v in baked_paths.values()), baked_paths)
        self.assertIs(baked_paths.get("static_baremetal"), True, baked_paths)
        self.assertIs(baked_paths.get("caller_static_desc"), True, baked_paths)
        self.assertIsInstance(baked_paths.get("heap_linux_host"), bool, baked_paths)
        self.assertFalse(bool(shared.get("descriptor_buffer_aliasing_risk")))
        self.assertFalse(bool(shared.get("static_profile_descriptor_buffer_aliasing_risk")))
        self.assertFalse(bool(shared.get("heap_path_descriptor_buffer_aliasing_risk")))
        self.assertEqual(
            shared.get("descriptor_buffer_aliasing_paths"),
            {
                "static_baremetal": False,
                "heap_linux_host": False,
                "caller_static_desc": False,
            },
        )
        # Streaming relocation stays in the disjoint stream descriptor buffer.
        self.assertFalse(bool(shared.get("descriptor_buf_stream_uses_runner_desc_buf")))


if __name__ == "__main__":
    unittest.main()
