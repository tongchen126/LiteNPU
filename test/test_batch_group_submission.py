#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 7 P7-W5a-II kernel batch/group submission regression suite.

Compiles a host C harness with ASAN/UBSAN against the real ``driver/common``
sources and a fake kernel backend that:
  * records per-item binding tables and validates distinct, non-overlapping
    per-item input/output/arena bindings for a single ``submit_batch_ext`` call;
  * copies/transforms staged input workspace bytes into output workspace bytes
    to validate runner/workspace staging, session quant/strided staging, and
    output unpack propagation (0-ULP differential against single-run baseline).

Verifies:
  * 3-item pure-HW kernel batch (session and context): one ``submit_batch_ext``
    call with 3 items, one group wait, one ``GRAPH_CREATE``/descriptor copy across
    all items, same cached graph handle repeated per item, distinct per-item
    bindings, warm per-batch heap/BO alloc = 0, no BO pin leaks, bounded BO count;
  * staged FP32 quant/dequant + strided view layouts per item (distinct staging
    buffers, bounded single staging allocation, warm allocations = 0, 0-ULP);
  * NCHW logical-output layout staging differential 0-ULP;
  * per-step submit/wait/fence counts: pure 1/1 per run, hybrid 3/3 per run,
    no duplicate waits;
  * 5-item batch chunking by bounded batch capacity (4+1), deterministic item
    total/max/wait counts and 0-ULP;
  * NULL item / partial prepare / submit error / stale handle / wait error /
    workspace growth admission failure + mid-allocation rollback, direct caller
    BO pin/leak cleanup, and destroy cleanup;
  * compiler-emitted mixed slot-4 ONCHIP / slot-6 DDR shared-root fallback
    package through kernel batch and multi-slot async: distinct per-item/per-slot
    template windows, independent graph handles/descriptors, 0-ULP, warm handle
    reuse, no BO pins, and fresh-handle release on non-stale async submit failure;
  * ONCHIP sync bake -> lazy async grow demotion -> batch -> sync 0-ULP with
    rebaked ARENA descriptors, memory-tight 2-item batch achieved 2-slice growth,
    and bounded slot-4 slice BO ``owner_dev`` metadata;
  * P6.S2 dedicated batch-state host allocation (separate from ``kg_cache``) with
    independent init/fini lifecycle and clean rollback on every initial host-allocation
    failure offset (no host/BO/graph leaks).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from litenpu.driver import (
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder
from test.harness.models import build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = get_build_dir("refactor", "P7", "W5a_II")
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_PROBE_SRC = _WORK_DIR / "batch_group_probe.c"
_PROBE_BIN = _WORK_DIR / "batch_group_probe"

_HW = HardwareConfig(
    tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
    dma_bus_width=128, onchip_arena_bytes=0, features=HWFeature.FULL,
)
_HW_ONCHIP = HardwareConfig(
    tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
    dma_bus_width=128, onchip_arena_bytes=65536, features=HWFeature.FULL,
)
_HW_MIXED_VIT = HardwareConfig(
    tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
    dma_bus_width=128, onchip_arena_bytes=1024, features=HWFeature.VIT,
)


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise AssertionError("host gcc is required for batch group probe (no silent skip)")
    return gcc


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("bgs_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _make_nchw_model():
    rng = np.random.default_rng(6061)
    builder = OnnxQDQGraphBuilder("bgs_nchw", act_dtype=DType.INT8)
    x = builder.qdq("X", "in", 0.03, -4)
    y = builder.conv2d(
        rng, x, "c0", 16, 16, kh=3, kw=3, stride=1, pad=1,
        out_scale=0.035, out_zp=0, act=None,
    )
    return builder.finalize("X", (1, 16, 3, 5), y, (1, 16, 3, 5))


def _load_prepare_model_bundle():
    spec = importlib.util.spec_from_file_location(
        "prepare_model_bundle_bgs_mod",
        _REPO_ROOT / "deploy" / "riscv_linux" / "prepare_model_bundle.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hw_segments(parsed) -> tuple[int, int, int]:
    segments = 0
    descs = 0
    cur_end: int | None = None
    for s in parsed.steps:
        if int(s.kind) == 0:
            off, sz = int(s.template_offset), int(s.template_size)
            if cur_end is None or off != cur_end:
                segments += 1
            cur_end = off + sz
            descs += sz // 64
        else:
            cur_end = None
    return segments, descs, descs * 64


def _write_fixtures() -> dict[str, int]:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    pure = compile_onnx_to_package(_make_pure_model(), hw_config=_HW)
    onchip = compile_onnx_to_package(_make_pure_model(), hw_config=_HW_ONCHIP)
    hybrid = compile_onnx_to_package(build_parametric_deconv_onnx(), hw_config=_HW)
    nchw = compile_onnx_to_package(_make_nchw_model(), hw_config=_HW)
    mixed_onnx = _FIXTURE_DIR / "mixed_vit_cnn.onnx"
    _load_prepare_model_bundle().build_representative_cnn_onnx(mixed_onnx)
    mixed_res = pb.compile_onnx_to_v6_package(
        onnx.load(str(mixed_onnx)), hw_config=_HW_MIXED_VIT
    )
    mixed_parsed = ps.parse_v6_package(mixed_res.pkg_bytes)
    if len(mixed_parsed.plan.buffers) != 7:
        raise AssertionError(f"mixed VIT fixture buffers={len(mixed_parsed.plan.buffers)}")
    mseg, mdescs, mbytes = _hw_segments(mixed_parsed)
    pseg, pdescs, pbytes = _hw_segments(pure.parsed)
    oseg, odescs, obytes = _hw_segments(onchip.parsed)
    hseg, hdescs, hbytes = _hw_segments(hybrid.parsed)
    nseg, ndescs, nbytes = _hw_segments(nchw.parsed)
    if pseg != 1 or pdescs == 0:
        raise AssertionError(f"pure fixture unexpected seg={pseg} descs={pdescs}")
    if oseg != 1 or odescs == 0 or int(onchip.parsed.plan_header.total_onchip_bytes) == 0:
        raise AssertionError(f"onchip fixture unexpected seg={oseg} descs={odescs}")
    if hseg != 3:
        raise AssertionError(f"hybrid fixture unexpected segments={hseg}")
    if nseg != 1 or ndescs == 0:
        raise AssertionError(f"nchw fixture unexpected seg={nseg} descs={ndescs}")
    if mseg != 1 or mdescs == 0 or not all(int(st.kind) == 0 for st in mixed_parsed.plan.steps):
        raise AssertionError(f"mixed VIT fixture unexpected seg={mseg} descs={mdescs}")
    pure_path = _FIXTURE_DIR / "pure.pkg.bin"
    onchip_path = _FIXTURE_DIR / "onchip.pkg.bin"
    hybrid_path = _FIXTURE_DIR / "hybrid.pkg.bin"
    nchw_path = _FIXTURE_DIR / "nchw.pkg.bin"
    mixed_vit_path = _FIXTURE_DIR / "mixed_vit.pkg.bin"
    pure_path.write_bytes(pure.pkg_bytes)
    onchip_path.write_bytes(onchip.pkg_bytes)
    hybrid_path.write_bytes(hybrid.pkg_bytes)
    nchw_path.write_bytes(nchw.pkg_bytes)
    mixed_vit_path.write_bytes(mixed_res.pkg_bytes)
    return {
        "pure_bytes": pbytes,
        "pure_descs": pdescs,
        "onchip_path": str(onchip_path),
        "onchip_bytes": obytes,
        "onchip_descs": odescs,
        "mixed_vit_path": str(mixed_vit_path),
        "mixed_vit_bytes": mbytes,
        "mixed_vit_descs": mdescs,
        "hybrid_segments": hseg,
        "hybrid_bytes": hbytes,
        "hybrid_descs": hdescs,
        "nchw_bytes": nbytes,
        "nchw_descs": ndescs,
    }


_BATCH_GROUP_HARNESS_C = r"""
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_backend.h"
#include "litenpu_bo.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_context.h"
#include "litenpu_driver.h"
#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_scheduler.h"
#include "litenpu_session.h"

#define HARNESS_MAX_BOS       2048u
#define HARNESS_MAX_GRAPHS    2048u
#define HARNESS_MAX_BATCH_OBS 8u
#define HARNESS_FEATURE_MASK  ((uint32_t)LITENPU_FEAT_FULL)
#define HARNESS_TILE_M        16u
#define HARNESS_TILE_N        16u
#define HARNESS_TILE_K        16u
#define HARNESS_SIMD_K        8u
#define HARNESS_LANES_N       8u
#define HARNESS_DMA_BYTES     16u
#define HARNESS_MEM_BYTES     (64ULL * 1024ULL * 1024ULL)
#define HARNESS_OK            0
#define HARNESS_FAIL          1

#define HARNESS_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return HARNESS_FAIL; \
        } \
    } while (0)

typedef struct {
    uint64_t graph_create;
    uint64_t graph_destroy;
    uint64_t graph_destroy_missing;
    uint64_t graph_live;
    uint64_t graph_live_at_close;
    uint64_t desc_bytes_copied;
    uint64_t desc_validated;
    uint64_t submit_graph;
    uint64_t submit_batch;
    uint64_t batch_items_total;
    uint64_t batch_max_items;
    uint64_t wait_fence;
    uint64_t poll_fence;
    uint64_t mem_sync;
    uint64_t mem_alloc;
    uint64_t mem_free;
    uint64_t binding_spaces;
} fake_counters_t;

typedef struct {
    bool used;
    uint32_t handle;
    void *ptr;
    uint64_t size;
} fake_bo_t;

typedef struct {
    bool used;
    uint32_t handle;
    uint8_t *descs_copy;
    uint32_t num_descs;
    uint32_t desc_crc32;
} fake_graph_t;

typedef struct {
    fake_counters_t c;
    fake_bo_t bos[HARNESS_MAX_BOS];
    fake_graph_t graphs[HARNESS_MAX_GRAPHS];
    uint32_t next_bo_handle;
    uint32_t next_fence_id;
    uint64_t bo_bytes_live;
    uint64_t mem_total_bytes;
    uint64_t onchip_bytes;
    bool closed;
    /* host alloc / leak tracking */
    uint32_t host_alloc_calls;
    uint32_t host_free_calls;
    uint64_t host_alloc_bytes;
    int64_t  host_live;
    /* fault knobs */
    uint32_t host_alloc_fail_at;
    uint32_t mem_alloc_fail_at;
    int submit_graph_fail_next_rc;
    int submit_batch_fail_next_rc;
    int wait_fail_next_rc;
    int poll_rc;
    /* transform configuration */
    int transform_enabled;
    uint32_t in_off;
    uint32_t in_bytes;
    uint32_t out_off;
    uint32_t out_bytes;
    /* latest batch observations */
    uint32_t last_batch_n;
    uint32_t last_batch_handles[HARNESS_MAX_BATCH_OBS];
    uint64_t last_in_token[HARNESS_MAX_BATCH_OBS];
    uint64_t last_out_token[HARNESS_MAX_BATCH_OBS];
    uint64_t last_arena_token[HARNESS_MAX_BATCH_OBS];
    uint32_t last_in_hash[HARNESS_MAX_BATCH_OBS];
    uint32_t last_in_handle[HARNESS_MAX_BATCH_OBS];
    uint64_t last_in_off[HARNESS_MAX_BATCH_OBS];
    uint32_t last_out_handle[HARNESS_MAX_BATCH_OBS];
    uint64_t last_out_off[HARNESS_MAX_BATCH_OBS];
    uint32_t last_submit_handle;
    uint32_t last_submit_crc;
} fake_ctx_t;

#define TOKEN_SPACE_MASK ((1ULL << 36) - 1ULL)

static void *harness_host_alloc(void *user_ctx, size_t size, size_t align)
{
    fake_ctx_t *fc = (fake_ctx_t *)user_ctx;
    void *p = NULL;
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if (size == 0u) {
        size = 1u;
    }
    if (fc != NULL) {
        fc->host_alloc_calls += 1u;
        fc->host_alloc_bytes += (uint64_t)size;
        if (fc->host_alloc_fail_at != 0u &&
            fc->host_alloc_calls == fc->host_alloc_fail_at) {
            return NULL;
        }
    }
    if (posix_memalign(&p, align, size) != 0) {
        return NULL;
    }
    memset(p, 0, size);
    if (fc != NULL) {
        fc->host_live += 1;
    }
    return p;
}

static void harness_host_free(void *user_ctx, void *ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)user_ctx;
    if (fc != NULL) {
        fc->host_free_calls += 1u;
        if (fc->host_live > 0) {
            fc->host_live -= 1;
        }
    }
    free(ptr);
}

static uint64_t harness_now_us(void *bctx)
{
    struct timespec ts;
    (void)bctx;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint32_t harness_num_cores(void *bctx)
{
    (void)bctx;
    return 1u;
}

static int harness_core_caps(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    if (core_id != 0u || out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->core_id = 0u;
    out->abi_version = (uint8_t)LITENPU_HW_ABI_VERSION;
    out->simd_k = (uint8_t)HARNESS_SIMD_K;
    out->lanes_n = (uint8_t)HARNESS_LANES_N;
    out->dma_bytes = (uint8_t)HARNESS_DMA_BYTES;
    out->tile_m = (uint8_t)HARNESS_TILE_M;
    out->tile_n = (uint8_t)HARNESS_TILE_N;
    out->tile_k = (uint8_t)HARNESS_TILE_K;
    out->num_engines = 1u;
    out->dtype_mask = 0xFFFFFFFFu;
    out->feature_mask = HARNESS_FEATURE_MASK;
    out->mem_is_device_local = 0u;
    out->phys_addr_bits = 48u;
    out->cmdq_fifo_depth = 32u;
    out->max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->onchip_kb = (fc != NULL && fc->onchip_bytes >= 1024ULL)
        ? (uint8_t)(fc->onchip_bytes / 1024ULL) : 0u;
    out->onchip_bytes = (fc != NULL) ? fc->onchip_bytes : 0ULL;
    out->vram_bytes = HARNESS_MEM_BYTES;
    out->dma_phys_offset = 0ULL;
    return LITENPU_OK;
}

static int harness_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                               litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t i;
    void *p = NULL;
    (void)align;
    if (fc == NULL || dev_addr_out == NULL || host_ptr_out == NULL || size == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->c.mem_alloc += 1u;
    if (fc->mem_alloc_fail_at != 0u &&
        fc->c.mem_alloc == fc->mem_alloc_fail_at) {
        fc->mem_alloc_fail_at = 0u;
        return LITENPU_ERR_NO_MEM;
    }
    if (fc->mem_total_bytes != 0ULL &&
        (size > fc->mem_total_bytes ||
         fc->bo_bytes_live > (fc->mem_total_bytes - size))) {
        return LITENPU_ERR_NO_MEM;
    }
    for (i = 0u; i < HARNESS_MAX_BOS; ++i) {
        if (!fc->bos[i].used) {
            break;
        }
    }
    if (i == HARNESS_MAX_BOS) {
        return LITENPU_ERR_NO_MEM;
    }
    if (posix_memalign(&p, 64u, (size_t)size) != 0) {
        return LITENPU_ERR_NO_MEM;
    }
    memset(p, 0, (size_t)size);
    fc->bos[i].used = true;
    fc->bos[i].handle = ++fc->next_bo_handle;
    fc->bos[i].ptr = p;
    fc->bos[i].size = size;
    *dev_addr_out = ((uint64_t)fc->bos[i].handle << 36);
    *host_ptr_out = p;
    fc->bo_bytes_live += size;
    return LITENPU_OK;
}

static void harness_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr,
                               void *host_ptr, uint64_t size)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t h = (uint32_t)(dev_addr >> 36);
    uint32_t i;
    (void)host_ptr;
    if (fc == NULL) {
        return;
    }
    fc->c.mem_free += 1u;
    for (i = 0u; i < HARNESS_MAX_BOS; ++i) {
        if (fc->bos[i].used && fc->bos[i].handle == h) {
            free(fc->bos[i].ptr);
            if (fc->bo_bytes_live >= fc->bos[i].size) {
                fc->bo_bytes_live -= fc->bos[i].size;
            }
            memset(&fc->bos[i], 0, sizeof(fc->bos[i]));
            return;
        }
    }
    (void)size;
}

static bool fake_resolve_token(const fake_ctx_t *fc, uint64_t token,
                               uint8_t **ptr_out, uint64_t *avail_out,
                               uint32_t *handle_out, uint64_t *off_out)
{
    uint32_t h = (uint32_t)(token >> 36);
    uint64_t off = token & TOKEN_SPACE_MASK;
    uint32_t i;

    if (fc == NULL || h == 0u || ptr_out == NULL || avail_out == NULL) {
        return false;
    }
    for (i = 0u; i < HARNESS_MAX_BOS; ++i) {
        if (fc->bos[i].used && fc->bos[i].handle == h) {
            if (off > fc->bos[i].size) {
                return false;
            }
            *ptr_out = (uint8_t *)fc->bos[i].ptr + (size_t)off;
            *avail_out = fc->bos[i].size - off;
            if (handle_out != NULL) {
                *handle_out = h;
            }
            if (off_out != NULL) {
                *off_out = off;
            }
            return true;
        }
    }
    return false;
}

static int harness_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
                              void *host_ptr, uint64_t size, uint32_t dir)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint8_t *ptr = NULL;
    uint64_t avail = 0ULL;
    (void)host_ptr;
    (void)dir;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!fake_resolve_token(fc, dev_addr, &ptr, &avail, NULL, NULL) ||
        size > avail) {
        fprintf(stderr, "FAIL mem_sync invalid token=0x%llx size=%llu avail=%llu\n",
                (unsigned long long)dev_addr, (unsigned long long)size,
                (unsigned long long)avail);
        return LITENPU_ERR_BOUNDS;
    }
    fc->c.mem_sync += 1u;
    return LITENPU_OK;
}

static int harness_query_device_info(void *bctx, void *info_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    litenpu_device_info_t *info = (litenpu_device_info_t *)info_out;
    if (fc == NULL || info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(info, 0, sizeof(*info));
    info->abi_version = LITENPU_HW_ABI_VERSION;
    info->drv_version = LITENPU_DRV_VERSION;
    info->num_cores = 1u;
    info->tile_m = HARNESS_TILE_M;
    info->tile_n = HARNESS_TILE_N;
    info->tile_k = HARNESS_TILE_K;
    info->simd_k = HARNESS_SIMD_K;
    info->lanes_n = HARNESS_LANES_N;
    info->dma_bytes = HARNESS_DMA_BYTES;
    info->feature_mask = HARNESS_FEATURE_MASK;
    info->feature_mask_any = HARNESS_FEATURE_MASK;
    info->dtype_mask = 0xFFFFFFFFu;
    info->mem_is_device_local = 0u;
    info->phys_addr_bits = 48u;
    info->mem_total_bytes = fc->mem_total_bytes;
    info->mem_free_bytes = (fc->bo_bytes_live <= fc->mem_total_bytes)
        ? (fc->mem_total_bytes - fc->bo_bytes_live) : 0ULL;
    info->onchip_total_bytes = fc->onchip_bytes;
    snprintf(info->name, sizeof(info->name), "%s", "fake-kernel-batch");
    return LITENPU_OK;
}

static bool fake_graph_handle_used(const fake_ctx_t *fc, uint32_t handle)
{
    uint32_t i;
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            return true;
        }
    }
    return false;
}

static int harness_graph_create(void *bctx, const void *cmd_graph_ptr, uint32_t *handle_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    const litenpu_cmd_graph_t *cg = (const litenpu_cmd_graph_t *)cmd_graph_ptr;
    uint32_t i;
    int slot = -1;
    uint32_t h = 1u;

    if (fc == NULL || cg == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = 0u;
    if (cg->descs == NULL || cg->num_descs == 0u || cg->num_relocs != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (!fc->graphs[i].used) {
            slot = (int)i;
            break;
        }
    }
    if (slot < 0) {
        return LITENPU_ERR_NO_MEM;
    }
    while (h <= HARNESS_MAX_GRAPHS && fake_graph_handle_used(fc, h)) {
        h += 1u;
    }
    if (h > HARNESS_MAX_GRAPHS) {
        return LITENPU_ERR_NO_MEM;
    }
    fc->c.graph_create += 1u;
    fc->c.desc_bytes_copied += (uint64_t)cg->num_descs * 64ULL;
    for (i = 0u; i < cg->num_descs; ++i) {
        uint32_t w15 = cg->descs[i].addr_space_cfg;
        uint32_t opcode = (w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK;
        fc->c.desc_validated += 1u;
        if (opcode != LITENPU_DESC_OP_TILE) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    fc->graphs[slot].used = true;
    fc->graphs[slot].handle = h;
    fc->graphs[slot].descs_copy = (uint8_t *)malloc((size_t)cg->num_descs * 64u);
    if (fc->graphs[slot].descs_copy == NULL) {
        memset(&fc->graphs[slot], 0, sizeof(fc->graphs[slot]));
        return LITENPU_ERR_NO_MEM;
    }
    memcpy(fc->graphs[slot].descs_copy, cg->descs, (size_t)cg->num_descs * 64u);
    fc->graphs[slot].num_descs = cg->num_descs;
    fc->graphs[slot].desc_crc32 = litenpu_runner_crc32(
        fc->graphs[slot].descs_copy, (size_t)cg->num_descs * 64u);
    fc->c.graph_live += 1u;
    *handle_out = h;
    return LITENPU_OK;
}

static void harness_graph_destroy(void *bctx, uint32_t handle)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t i;
    if (fc == NULL || handle == 0u) {
        return;
    }
    fc->c.graph_destroy += 1u;
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            free(fc->graphs[i].descs_copy);
            memset(&fc->graphs[i], 0, sizeof(fc->graphs[i]));
            if (fc->c.graph_live > 0u) {
                fc->c.graph_live -= 1u;
            }
            return;
        }
    }
    fc->c.graph_destroy_missing += 1u;
}

static const fake_graph_t *fake_find_graph(const fake_ctx_t *fc, uint32_t handle)
{
    uint32_t i;
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            return &fc->graphs[i];
        }
    }
    return NULL;
}

static uint32_t fake_first_live_handle(const fake_ctx_t *fc)
{
    uint32_t i;
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used) {
            return fc->graphs[i].handle;
        }
    }
    return 0u;
}

static int fake_transform(fake_ctx_t *fc, const litenpu_binding_table_t *bt,
                          uint32_t item_idx, bool record)
{
    uint8_t *in_ptr = NULL;
    uint8_t *out_ptr = NULL;
    uint64_t in_avail = 0ULL;
    uint64_t out_avail = 0ULL;
    uint64_t in_tok;
    uint64_t out_tok;
    uint32_t in_h = 0u;
    uint32_t out_h = 0u;
    uint64_t in_o = 0ULL;
    uint64_t out_o = 0ULL;
    uint32_t j;
    uint32_t h = 2166136261u;

    if (!fc->transform_enabled) {
        return LITENPU_OK;
    }
    if (bt == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((bt->valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_INPUT)) == 0u ||
        (bt->valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_OUTPUT)) == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    in_tok  = bt->base_addrs[LITENPU_SPACE_INPUT] + (uint64_t)fc->in_off;
    out_tok = bt->base_addrs[LITENPU_SPACE_OUTPUT] + (uint64_t)fc->out_off;
    if (!fake_resolve_token(fc, in_tok, &in_ptr, &in_avail, &in_h, &in_o) ||
        fc->in_bytes > in_avail) {
        return LITENPU_ERR_BOUNDS;
    }
    if (!fake_resolve_token(fc, out_tok, &out_ptr, &out_avail, &out_h, &out_o) ||
        fc->out_bytes > out_avail) {
        return LITENPU_ERR_BOUNDS;
    }
    for (j = 0u; j < fc->in_bytes; ++j) {
        h = (h ^ in_ptr[j]) * 16777619u;
    }
    for (j = 0u; j < fc->out_bytes; ++j) {
        uint8_t v = 0u;
        if (fc->in_bytes > 0u) {
            v = (uint8_t)(in_ptr[j % fc->in_bytes] ^
                          (uint8_t)(0x5Au + (uint8_t)((j * 3u) & 0xFFu)));
        }
        out_ptr[j] = v;
    }
    if (record && item_idx < HARNESS_MAX_BATCH_OBS) {
        fc->last_in_token[item_idx]    = in_tok;
        fc->last_out_token[item_idx]   = out_tok;
        fc->last_in_handle[item_idx]   = in_h;
        fc->last_in_off[item_idx]      = in_o;
        fc->last_out_handle[item_idx]  = out_h;
        fc->last_out_off[item_idx]     = out_o;
        fc->last_in_hash[item_idx]     = h;
        if ((bt->valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_ARENA)) != 0u) {
            fc->last_arena_token[item_idx] = bt->base_addrs[LITENPU_SPACE_ARENA];
        } else {
            fc->last_arena_token[item_idx] = 0ULL;
        }
    }
    return LITENPU_OK;
}

static int harness_submit_graph_ext(void *bctx, uint32_t graph_handle,
                                    const void *bindings_ptr, const void *opts_ptr,
                                    void *fence_out_ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    const litenpu_binding_table_t *bt = (const litenpu_binding_table_t *)bindings_ptr;
    litenpu_fence_t *fence = (litenpu_fence_t *)fence_out_ptr;
    const fake_graph_t *g;
    uint32_t sp;
    int trc;
    (void)opts_ptr;
    if (fc == NULL || fence == NULL || graph_handle == 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (fc->submit_graph_fail_next_rc != 0) {
        int r = fc->submit_graph_fail_next_rc;
        fc->submit_graph_fail_next_rc = 0;
        return r;
    }
    g = fake_find_graph(fc, graph_handle);
    if (g == NULL) {
        return LITENPU_ERR_NOT_FOUND;
    }
    trc = fake_transform(fc, bt, 0u, false);
    if (trc != LITENPU_OK) {
        return trc;
    }
    fc->c.submit_graph += 1u;
    if (bt != NULL) {
        for (sp = 0u; sp < LITENPU_NUM_BINDABLE_SPACES; ++sp) {
            if ((bt->valid_mask & (1u << sp)) != 0u) {
                fc->c.binding_spaces += 1u;
            }
        }
    }
    fc->last_submit_handle = graph_handle;
    fc->last_submit_crc = g->desc_crc32;
    memset(fence, 0, sizeof(*fence));
    fence->target_seq = ++fc->next_fence_id;
    fence->job_id = (uint64_t)fc->next_fence_id;
    return LITENPU_OK;
}

static int harness_submit_batch_ext(void *bctx, const uint32_t *graph_handles,
                                    const void *const *bindings_arr, uint32_t num_items,
                                    uint32_t flags, void *group_fence_out_ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    litenpu_fence_t *fence = (litenpu_fence_t *)group_fence_out_ptr;
    uint32_t i;
    int trc;
    (void)flags;
    if (fc == NULL || graph_handles == NULL || bindings_arr == NULL ||
        fence == NULL || num_items == 0u || num_items > HARNESS_MAX_BATCH_OBS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (fc->submit_batch_fail_next_rc != 0) {
        int r = fc->submit_batch_fail_next_rc;
        fc->submit_batch_fail_next_rc = 0;
        return r;
    }
    for (i = 0u; i < num_items; ++i) {
        const fake_graph_t *g = fake_find_graph(fc, graph_handles[i]);
        const litenpu_binding_table_t *bt =
            (const litenpu_binding_table_t *)bindings_arr[i];
        if (g == NULL) {
            return LITENPU_ERR_NOT_FOUND;
        }
        if (bt == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        trc = fake_transform(fc, bt, i, true);
        if (trc != LITENPU_OK) {
            return trc;
        }
        fc->last_batch_handles[i] = graph_handles[i];
        fc->last_submit_handle = graph_handles[i];
        fc->last_submit_crc = g->desc_crc32;
    }
    fc->c.submit_batch += 1u;
    fc->c.batch_items_total += num_items;
    if (num_items > fc->c.batch_max_items) {
        fc->c.batch_max_items = num_items;
    }
    fc->last_batch_n = num_items;
    memset(fence, 0, sizeof(*fence));
    fence->target_seq = ++fc->next_fence_id;
    fence->job_id = (uint64_t)fc->next_fence_id;
    return LITENPU_OK;
}

static int harness_poll_fence_ext(void *bctx, const void *fence_ptr)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    (void)fence_ptr;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->c.poll_fence += 1u;
    return fc->poll_rc;
}

static int harness_wait_fence_ext(void *bctx, const void *fence_ptr, uint32_t timeout_ms,
                                  uint64_t *hw_cycles_out, uint64_t *stall_cycles_out)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    (void)fence_ptr;
    (void)timeout_ms;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->c.wait_fence += 1u;
    if (fc->wait_fail_next_rc != 0) {
        int r = fc->wait_fail_next_rc;
        fc->wait_fail_next_rc = 0;
        return r;
    }
    if (hw_cycles_out != NULL) {
        *hw_cycles_out = 100ULL;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 10ULL;
    }
    return LITENPU_OK;
}

static void harness_close(void *bctx)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    uint32_t i;
    if (fc == NULL) {
        return;
    }
    fc->c.graph_live_at_close = fc->c.graph_live;
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used) {
            free(fc->graphs[i].descs_copy);
            memset(&fc->graphs[i], 0, sizeof(fc->graphs[i]));
        }
    }
    fc->c.graph_live = 0u;
    for (i = 0u; i < HARNESS_MAX_BOS; ++i) {
        if (fc->bos[i].used) {
            free(fc->bos[i].ptr);
            memset(&fc->bos[i], 0, sizeof(fc->bos[i]));
        }
    }
    fc->bo_bytes_live = 0ULL;
    fc->closed = true;
}

static const litenpu_backend_ops_t g_fake_ops = {
    "fake-npu-batch",
    NULL,
    harness_close,
    harness_num_cores,
    harness_core_caps,
    NULL,
    NULL,
    harness_mem_alloc64,
    harness_mem_free64,
    harness_mem_sync64,
    NULL,
    harness_now_us
};

static const litenpu_kernel_backend_ops_t g_fake_kops = {
    harness_query_device_info,
    NULL,
    harness_graph_create,
    harness_graph_destroy,
    harness_submit_graph_ext,
    harness_submit_batch_ext,
    harness_poll_fence_ext,
    harness_wait_fence_ext
};

const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops)
{
    return (ops == &g_fake_ops) ? &g_fake_kops : NULL;
}

static const litenpu_backend_ops_t *fake_backend_ops_get(void)
{
    return &g_fake_ops;
}

static const litenpu_backend_registration_t g_fake_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "fake_batch",
        fake_backend_ops_get,
        litenpu_npu_dev_match_kernel_ops
    };

/* Environment & Helpers ------------------------------------------------------------------------ */

static uint8_t *harness_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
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

typedef struct {
    fake_ctx_t fc;
    litenpu_device_t *dev;
    litenpu_model_t *model;
    uint8_t *pkg;
    size_t pkg_len;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
} env_t;

static void env_teardown(env_t *e);

static void metrics_reset(fake_ctx_t *fc)
{
    memset(&fc->c, 0, sizeof(fc->c));
    fc->host_alloc_calls = 0u;
    fc->host_free_calls = 0u;
    fc->host_alloc_bytes = 0ULL;
}

static int env_setup_mode(env_t *e, const char *pkg_path, uint64_t onchip_bytes)
{
    litenpu_device_cfg_t dcfg;
    litenpu_model_cfg_t mcfg;
    int rc;

    memset(e, 0, sizeof(*e));
    e->fc.poll_rc = LITENPU_POLL_DONE;
    e->fc.mem_total_bytes = HARNESS_MEM_BYTES;
    e->fc.onchip_bytes = onchip_bytes;
    e->pkg = harness_read_file(pkg_path, &e->pkg_len);
    if (e->pkg == NULL) {
        return LITENPU_ERR_IO;
    }
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = harness_host_alloc;
    dcfg.platform_hooks.host_free = harness_host_free;
    dcfg.platform_hooks.user_ctx = &e->fc;
    dcfg.default_timeout_ms = 1000u;
    rc = litenpu_open_with_backend(&g_fake_ops, &e->fc, true, &dcfg, &e->dev);
    if (rc != LITENPU_OK) {
        free(e->pkg);
        e->pkg = NULL;
        return LITENPU_ERR_BACKEND;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(e->dev, e->pkg, e->pkg_len, &mcfg, &e->model);
    if (rc != LITENPU_OK) {
        litenpu_close(e->dev);
        e->dev = NULL;
        free(e->pkg);
        e->pkg = NULL;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    memset(&e->in_info, 0, sizeof(e->in_info));
    memset(&e->out_info, 0, sizeof(e->out_info));
    if (litenpu_model_get_input_info(e->model, 0u, &e->in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(e->model, 0u, &e->out_info) != LITENPU_OK) {
        env_teardown(e);
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

static int env_setup(env_t *e, const char *pkg_path)
{
    return env_setup_mode(e, pkg_path, 0ULL);
}

static void env_teardown(env_t *e)
{
    if (e->model != NULL) {
        litenpu_model_destroy(e->model);
        e->model = NULL;
    }
    if (e->dev != NULL) {
        litenpu_close(e->dev);
        e->dev = NULL;
    }
    free(e->pkg);
    e->pkg = NULL;
}

static void env_enable_transform(env_t *e)
{
    e->fc.transform_enabled = 1;
    e->fc.in_off = e->in_info.arena_offset;
    e->fc.in_bytes = e->in_info.byte_size;
    e->fc.out_off = e->out_info.arena_offset;
    e->fc.out_bytes = e->out_info.byte_size;
}

static void make_raw_view(const litenpu_io_info_t *info, void *data,
                          litenpu_tensor_view_t *v)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->data = data;
    v->dtype = info->dtype;
    v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim = info->ndim;
    for (d = 0u; d < info->ndim && d < 6u; ++d) {
        v->shape[d] = (int64_t)((d < 4u) ? info->shape[d] : 1u);
    }
    v->scale = 0.0f;
    v->zero_point = 0;
}

static uint32_t count_active_bos(const fake_ctx_t *fc)
{
    uint32_t i;
    uint32_t n = 0u;
    for (i = 0u; i < HARNESS_MAX_BOS; ++i) {
        if (fc->bos[i].used) {
            n += 1u;
        }
    }
    return n;
}

static uint32_t count_pinned_bos(const litenpu_device_t *dev);

static void print_metrics(const char *name, const fake_ctx_t *fc,
                          const litenpu_device_t *dev)
{
    printf("METRIC %s graph_create=%llu graph_destroy=%llu desc_bytes=%llu "
           "submit_graph=%llu submit_batch=%llu batch_items=%llu batch_max=%llu "
           "wait=%llu mem_sync=%llu mem_alloc=%llu mem_free=%llu "
           "host_alloc_calls=%u host_alloc_bytes=%llu active_bos=%u pinned_bos=%u\n",
           name,
           (unsigned long long)fc->c.graph_create,
           (unsigned long long)fc->c.graph_destroy,
           (unsigned long long)fc->c.desc_bytes_copied,
           (unsigned long long)fc->c.submit_graph,
           (unsigned long long)fc->c.submit_batch,
           (unsigned long long)fc->c.batch_items_total,
           (unsigned long long)fc->c.batch_max_items,
           (unsigned long long)fc->c.wait_fence,
           (unsigned long long)fc->c.mem_sync,
           (unsigned long long)fc->c.mem_alloc,
           (unsigned long long)fc->c.mem_free,
           fc->host_alloc_calls,
           (unsigned long long)fc->host_alloc_bytes,
           count_active_bos(fc),
           count_pinned_bos(dev));
}

static uint32_t count_pinned_bos(const litenpu_device_t *dev)
{
    uint32_t pinned = 0u;
    uint32_t i;
    if (dev == NULL) {
        return 0u;
    }
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u && chunk->slots[i].pin_count > 0u) {
                    pinned += 1u;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u && dev->bo_slots[i].pin_count > 0u) {
                pinned += 1u;
            }
        }
    }
    return pinned;
}

static void compute_expected_transform(const uint8_t *in, uint32_t in_bytes,
                                       uint8_t *out, uint32_t out_bytes)
{
    uint32_t j;
    for (j = 0u; j < out_bytes; ++j) {
        uint8_t v = 0u;
        if (in_bytes > 0u) {
            v = (uint8_t)(in[j % in_bytes] ^
                          (uint8_t)(0x5Au + (uint8_t)((j * 3u) & 0xFFu)));
        }
        out[j] = v;
    }
}

static int sess_create(env_t *e, litenpu_session_t **sess_out)
{
    litenpu_session_cfg_t scfg;
    litenpu_session_cfg_init_default(&scfg);
    scfg.override_runner_cfg = true;
    scfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    scfg.enable_hw_baking = true;
    scfg.timeout_ms = 1000u;
    scfg.thread_safe = false;
    return litenpu_session_create(e->model, &scfg, sess_out);
}

static int ctx_create(env_t *e, litenpu_context_t **ctx_out)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.enable_hw_baking = true;
    ccfg.timeout_ms = 1000u;
    return litenpu_model_create_context(e->model, &ccfg, ctx_out);
}

static int check_distinct_item_bindings(const fake_ctx_t *fc, uint32_t n,
                                        uint32_t in_span, uint32_t out_span)
{
    uint32_t i;
    uint32_t j;
    if (fc->last_batch_n != n) {
        return 0;
    }
    for (i = 0u; i < n; ++i) {
        for (j = i + 1u; j < n; ++j) {
            if (fc->last_in_handle[i] == fc->last_in_handle[j]) {
                uint64_t a = fc->last_in_off[i];
                uint64_t b = fc->last_in_off[j];
                uint64_t lo = (a < b) ? a : b;
                uint64_t hi = (a < b) ? b : a;
                if (hi - lo < (uint64_t)in_span) {
                    return 0;
                }
            }
            if (fc->last_out_handle[i] == fc->last_out_handle[j]) {
                uint64_t a = fc->last_out_off[i];
                uint64_t b = fc->last_out_off[j];
                uint64_t lo = (a < b) ? a : b;
                uint64_t hi = (a < b) ? b : a;
                if (hi - lo < (uint64_t)out_span) {
                    return 0;
                }
            }
            if (fc->last_arena_token[i] != 0ULL &&
                fc->last_arena_token[j] != 0ULL &&
                fc->last_arena_token[i] == fc->last_arena_token[j]) {
                return 0;
            }
        }
    }
    return 1;
}

/* 1. Pure 3-item kernel batch: session and context --------------------------------------------- */

static int scenario_pure_batch3(const char *pure_path, uint64_t pure_bytes,
                                uint64_t pure_descs, uint64_t onchip_bytes,
                                int onchip_case)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv[3], ov[3];
    litenpu_batch_item_t items[3];
    uint8_t *in_buf[3];
    uint8_t *out_buf[3];
    uint8_t *exp_buf;
    uint32_t b;
    uint32_t active_before;
    uint64_t mem_alloc_before;
    uint64_t mem_free_before;
    uint64_t bo_bytes_before;
    uint64_t host_alloc_before;
    uint64_t host_bytes_before;
    uint32_t i;

    HARNESS_CHECK(env_setup_mode(&e, pure_path, onchip_bytes) == LITENPU_OK, "env pure batch3");
    env_enable_transform(&e);
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "alloc expected");
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL, "session create pure batch3");
    active_before = count_active_bos(&e.fc);
    HARNESS_CHECK(active_before == (onchip_case ? 5u : 6u),
                  "model + workspace active BOs before batch");
    metrics_reset(&e.fc);
    for (b = 0u; b < 3u; ++b) {
        uint32_t j;
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] && out_buf[b], "alloc batch3 io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 37u + j * 11u + 5u) & 0xFFu);
        }
        memset(out_buf[b], 0xEE, (size_t)(e.out_info.byte_size ? e.out_info.byte_size : 1u));
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }

    /* Cold 3-item batch: one submit_batch_ext, one group wait, one graph create. */
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
                  "pure batch3 cold run");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "pure batch3 single graph create");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == pure_bytes &&
                  e.fc.c.desc_validated == pure_descs,
                  "pure batch3 descriptor bytes copied/validated once");
    HARNESS_CHECK(e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 3u &&
                  e.fc.c.batch_max_items == 3u, "pure batch3 submit_batch shape");
    HARNESS_CHECK(e.fc.c.wait_fence == 1u && e.fc.c.submit_graph == 0u,
                  "pure batch3 single group wait");
    HARNESS_CHECK(e.fc.c.mem_sync > 0u && e.fc.c.mem_sync <= 12u,
                  "pure batch3 bounded range sync");
    HARNESS_CHECK(e.fc.last_batch_n == 3u, "pure batch3 observed items");
    for (i = 0u; i < 3u; ++i) {
        HARNESS_CHECK(e.fc.last_batch_handles[i] == e.fc.last_batch_handles[0],
                      "pure batch3 shared graph handle repeated");
    }
    HARNESS_CHECK(check_distinct_item_bindings(&e.fc, 3u, e.in_info.byte_size,
                                               e.out_info.byte_size),
                  "pure batch3 distinct per-item bindings/slices");
    compute_expected_transform(in_buf[0], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[0], exp_buf, e.out_info.byte_size) == 0,
                  "pure batch3 item0 0-ULP");
    for (b = 1u; b < 3u; ++b) {
        uint32_t k;
        uint32_t diff = 0u;
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "pure batch3 itemN 0-ULP");
        for (k = 0u; k < e.out_info.byte_size; ++k) {
            if (out_buf[b][k] != out_buf[0][k]) {
                diff = 1u;
                break;
            }
        }
        HARNESS_CHECK(diff == 1u, "pure batch3 distinct per-item output data");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "pure batch3 no pins after run");
    print_metrics("pure_batch3_cold", &e.fc, e.dev);
    HARNESS_CHECK(count_active_bos(&e.fc) == (onchip_case ? 6u : active_before),
                  "pure batch3 active BO count bounded (3 workspace roots)");
    HARNESS_CHECK(e.fc.c.graph_destroy == 0u, "pure batch3 no destroy while live");

    /* Warm run: zero heap alloc, zero BO alloc/free, same graph handle. */
    mem_alloc_before = e.fc.c.mem_alloc;
    mem_free_before = e.fc.c.mem_free;
    bo_bytes_before = e.fc.bo_bytes_live;
    host_alloc_before = e.fc.host_alloc_calls;
    host_bytes_before = e.fc.host_alloc_bytes;
    for (b = 0u; b < 3u; ++b) {
        memset(out_buf[b], 0xAA, e.out_info.byte_size);
    }
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u,
                                            LITENPU_BATCH_FLAG_GROUP_WAIT, NULL) == LITENPU_OK,
                  "pure batch3 warm run with GROUP_WAIT");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.desc_bytes_copied == pure_bytes,
                  "pure batch3 warm reuses cached graph");
    HARNESS_CHECK(e.fc.c.submit_batch == 2u && e.fc.c.batch_items_total == 6u &&
                  e.fc.c.batch_max_items == 3u && e.fc.c.wait_fence == 2u,
                  "pure batch3 warm submit/wait totals");
    HARNESS_CHECK(e.fc.host_alloc_calls == host_alloc_before &&
                  e.fc.host_alloc_bytes == host_bytes_before,
                  "pure batch3 warm heap alloc 0");
    HARNESS_CHECK(e.fc.c.mem_alloc == mem_alloc_before &&
                  e.fc.c.mem_free == mem_free_before &&
                  e.fc.bo_bytes_live == bo_bytes_before,
                  "pure batch3 warm BO alloc/free 0");
    for (b = 0u; b < 3u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "pure batch3 warm 0-ULP");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "pure batch3 warm no pins");
    print_metrics("pure_batch3_warm", &e.fc, e.dev);

    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u, "pure batch3 destroy cleanup");
    HARNESS_CHECK(count_active_bos(&e.fc) == 3u && count_pinned_bos(e.dev) == 0u,
                  "pure batch3 destroy leaves model BOs only");

    /* Context batch path on a fresh config shares the same behavior. */
    HARNESS_CHECK(ctx_create(&e, &ctx) == LITENPU_OK && ctx != NULL, "ctx create pure batch3");
    metrics_reset(&e.fc);
    for (b = 0u; b < 3u; ++b) {
        memset(out_buf[b], 0xBB, e.out_info.byte_size);
    }
    HARNESS_CHECK(litenpu_context_run_batch(ctx, items, 3u,
                                            LITENPU_BATCH_FLAG_GROUP_WAIT, NULL) == LITENPU_OK,
                  "context pure batch3 run");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
                  e.fc.c.batch_items_total == 3u && e.fc.c.batch_max_items == 3u &&
                  e.fc.c.wait_fence == 1u, "context pure batch3 counts");
    HARNESS_CHECK(check_distinct_item_bindings(&e.fc, 3u, e.in_info.byte_size,
                                               e.out_info.byte_size),
                  "context pure batch3 distinct bindings");
    for (b = 0u; b < 3u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "context pure batch3 0-ULP");
    }
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u && count_pinned_bos(e.dev) == 0u,
                  "context pure batch3 destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "pure batch3 close cleanup");
    free(exp_buf);
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

/* 2. Staged FP32 quant/dequant + strided views, 3-item batch, differential 0-ULP -------------- */

static int scenario_staged_batch3(const char *pure_path)
{
    env_t e;
    env_t e2;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx_base = NULL;
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    float *fin[3];
    float *fout[3];
    float *bout[3];
    size_t in_row;
    size_t out_row;
    uint32_t b;
    uint32_t host_alloc_before;
    uint64_t host_bytes_before;
    uint64_t bo_bytes_before;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env staged batch3");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL, "sess staged batch3");
    HARNESS_CHECK(e.in_info.ndim == 2u && e.out_info.ndim == 2u,
                  "staged fixture expects 2D IO");
    in_row = (size_t)e.in_info.shape[1];
    out_row = (size_t)e.out_info.shape[1];
    HARNESS_CHECK(in_row > 0u && out_row > 0u &&
                  in_row * (size_t)e.in_info.shape[0] == (size_t)e.in_info.byte_size &&
                  out_row * (size_t)e.out_info.shape[0] == (size_t)e.out_info.byte_size,
                  "staged fixture shape sanity");

    /* Baseline single sync outputs via a separate env/context for differential 0-ULP. */
    HARNESS_CHECK(env_setup(&e2, pure_path) == LITENPU_OK, "env staged baseline");
    env_enable_transform(&e2);
    HARNESS_CHECK(ctx_create(&e2, &ctx_base) == LITENPU_OK && ctx_base != NULL,
                  "ctx staged baseline");

    for (b = 0u; b < 3u; ++b) {
        size_t r;
        size_t c;
        litenpu_tensor_view_t biv;
        litenpu_tensor_view_t bov;
        fin[b] = (float *)calloc((in_row + 4u) * (size_t)e.in_info.shape[0], sizeof(float));
        fout[b] = (float *)calloc((out_row + 4u) * (size_t)e.out_info.shape[0], sizeof(float));
        bout[b] = (float *)calloc((out_row + 4u) * (size_t)e.out_info.shape[0], sizeof(float));
        HARNESS_CHECK(fin[b] && fout[b] && bout[b], "alloc staged fp32 buffers");
        for (r = 0u; r < (size_t)e.in_info.shape[0]; ++r) {
            for (c = 0u; c < in_row; ++c) {
                fin[b][r * (in_row + 4u) + c] =
                    (float)(((int)(b * 13u + r * 7u + c * 3u) % 17) - 8) * 0.125f;
            }
        }
        for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
            for (c = 0u; c < (out_row + 4u); ++c) {
                fout[b][r * (out_row + 4u) + c] = -1234.5f;
                bout[b][r * (out_row + 4u) + c] = -4321.0f;
            }
        }
        litenpu_tensor_view_init(&iv[b]);
        iv[b].data = fin[b];
        iv[b].dtype = (uint8_t)LITENPU_DTYPE_FP32;
        iv[b].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        iv[b].ndim = e.in_info.ndim;
        iv[b].shape[0] = (int64_t)e.in_info.shape[0];
        iv[b].shape[1] = (int64_t)e.in_info.shape[1];
        iv[b].byte_strides[0] = (int64_t)((in_row + 4u) * sizeof(float));
        iv[b].byte_strides[1] = (int64_t)sizeof(float);
        iv[b].scale = e.in_info.scale;
        iv[b].zero_point = e.in_info.zp;

        litenpu_tensor_view_init(&ov[b]);
        ov[b].data = fout[b];
        ov[b].dtype = (uint8_t)LITENPU_DTYPE_FP32;
        ov[b].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        ov[b].ndim = e.out_info.ndim;
        ov[b].shape[0] = (int64_t)e.out_info.shape[0];
        ov[b].shape[1] = (int64_t)e.out_info.shape[1];
        ov[b].byte_strides[0] = (int64_t)((out_row + 4u) * sizeof(float));
        ov[b].byte_strides[1] = (int64_t)sizeof(float);
        ov[b].scale = e.out_info.scale;
        ov[b].zero_point = e.out_info.zp;

        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;

        biv = iv[b];
        bov = ov[b];
        bov.data = bout[b];
        HARNESS_CHECK(litenpu_context_run(ctx_base, &biv, 1u, &bov, 1u, NULL) == LITENPU_OK,
                      "staged baseline single run");
        for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
            for (c = out_row; c < out_row + 4u; ++c) {
                HARNESS_CHECK(bout[b][r * (out_row + 4u) + c] == -4321.0f,
                              "staged baseline output padding untouched");
            }
        }
    }

    metrics_reset(&e.fc);
    /* Cold batch: bounded single staging block allocation, one submit_batch/wait. */
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u,
                                            LITENPU_BATCH_FLAG_GROUP_WAIT, NULL) == LITENPU_OK,
                  "staged batch3 cold run");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
                  e.fc.c.batch_items_total == 3u && e.fc.c.batch_max_items == 3u &&
                  e.fc.c.wait_fence == 1u, "staged batch3 cold counts");
    HARNESS_CHECK(e.fc.host_alloc_calls >= 1u && e.fc.host_alloc_calls <= 4u &&
                  e.fc.host_alloc_bytes > 0ULL,
                  "staged batch3 cold allocates bounded staging buffers (not per item)");
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "staged batch3 cold no pins");
    for (b = 0u; b < 3u; ++b) {
        size_t r;
        size_t c;
        for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
            for (c = 0u; c < out_row; ++c) {
                HARNESS_CHECK(memcmp(&fout[b][r * (out_row + 4u) + c],
                                     &bout[b][r * (out_row + 4u) + c],
                                     sizeof(float)) == 0,
                              "staged batch3 cold differential 0-ULP");
            }
            for (c = out_row; c < out_row + 4u; ++c) {
                HARNESS_CHECK(fout[b][r * (out_row + 4u) + c] == -1234.5f,
                              "staged batch3 cold padding untouched");
            }
        }
    }

    /* Warm run: zero heap/BO allocations and 0-ULP. */
    host_alloc_before = e.fc.host_alloc_calls;
    host_bytes_before = e.fc.host_alloc_bytes;
    bo_bytes_before = e.fc.bo_bytes_live;
    {
        uint64_t mem_alloc_before = e.fc.c.mem_alloc;
        uint64_t mem_free_before = e.fc.c.mem_free;
        uint32_t bb;
        for (bb = 0u; bb < 3u; ++bb) {
            size_t r;
            size_t c;
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < (out_row + 4u); ++c) {
                    fout[bb][r * (out_row + 4u) + c] = -777.0f;
                }
            }
        }
        HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
                      "staged batch3 warm run");
        HARNESS_CHECK(e.fc.host_alloc_calls == host_alloc_before &&
                      e.fc.host_alloc_bytes == host_bytes_before,
                      "staged batch3 warm heap alloc 0");
        HARNESS_CHECK(e.fc.c.mem_alloc == mem_alloc_before &&
                      e.fc.c.mem_free == mem_free_before &&
                      e.fc.bo_bytes_live == bo_bytes_before,
                      "staged batch3 warm BO alloc/free 0");
        HARNESS_CHECK(e.fc.c.submit_batch == 2u && e.fc.c.wait_fence == 2u,
                      "staged batch3 warm submit/wait totals");
        print_metrics("staged_batch3_cold_plus_warm", &e.fc, e.dev);
        for (bb = 0u; bb < 3u; ++bb) {
            size_t r;
            size_t c;
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < out_row; ++c) {
                    HARNESS_CHECK(memcmp(&fout[bb][r * (out_row + 4u) + c],
                                         &bout[bb][r * (out_row + 4u) + c],
                                         sizeof(float)) == 0,
                                  "staged batch3 warm differential 0-ULP");
                }
                for (c = out_row; c < out_row + 4u; ++c) {
                    HARNESS_CHECK(fout[bb][r * (out_row + 4u) + c] == -777.0f,
                                  "staged batch3 warm padding untouched");
                }
            }
        }
    }

    HARNESS_CHECK(check_distinct_item_bindings(&e.fc, 3u, e.in_info.byte_size,
                                               e.out_info.byte_size),
                  "staged batch3 distinct bindings");
    litenpu_context_destroy(ctx_base);
    ctx_base = NULL;
    env_teardown(&e2);
    HARNESS_CHECK(e2.fc.c.graph_live_at_close == 0u && e2.fc.host_live == 0,
                  "staged baseline close cleanup");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u && count_pinned_bos(e.dev) == 0u,
                  "staged batch3 destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "staged batch3 close cleanup");
    for (b = 0u; b < 3u; ++b) {
        free(fin[b]);
        free(fout[b]);
        free(bout[b]);
    }
    return HARNESS_OK;
}

/* 3. NCHW logical-output layout staging differential --------------------------- */

static int scenario_nchw_layout_batch(const char *nchw_path)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx_base = NULL;
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    uint8_t *in_buf[3];
    uint32_t *out_buf[3];
    uint32_t *base_buf[3];
    uint32_t nin;
    uint32_t nout;
    uint32_t b;
    uint32_t d;

    HARNESS_CHECK(env_setup(&e, nchw_path) == LITENPU_OK, "env nchw batch");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL, "sess nchw batch");
    HARNESS_CHECK(litenpu_model_create_context(e.model, NULL, &ctx_base) == LITENPU_OK &&
                  ctx_base != NULL, "ctx nchw baseline");
    nin = e.in_info.byte_size;
    nout = e.out_info.byte_size;
    for (b = 0u; b < 3u; ++b) {
        uint32_t j;
        in_buf[b] = (uint8_t *)calloc(1u, nin ? nin : 1u);
        out_buf[b] = (uint32_t *)calloc(1u, e.out_info.byte_size * sizeof(float));
        base_buf[b] = (uint32_t *)calloc(1u, e.out_info.byte_size * sizeof(float));
        HARNESS_CHECK(in_buf[b] && out_buf[b] && base_buf[b], "alloc nchw buffers");
        for (j = 0u; j < nin; ++j) {
            in_buf[b][j] = (uint8_t)((b * 53u + j * 7u + 9u) & 0xFFu);
        }
        litenpu_tensor_view_init(&iv[b]);
        iv[b].data = in_buf[b];
        iv[b].dtype = e.in_info.dtype;
        iv[b].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        iv[b].ndim = e.in_info.ndim;
        for (d = 0u; d < e.in_info.ndim && d < 6u; ++d) {
            iv[b].shape[d] = (int64_t)e.in_info.shape[d];
        }
        litenpu_tensor_view_init(&ov[b]);
        ov[b].data = out_buf[b];
        ov[b].dtype = (uint8_t)LITENPU_DTYPE_FP32;
        ov[b].layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        ov[b].ndim = e.out_info.ndim;
        for (d = 0u; d < e.out_info.ndim && d < 6u; ++d) {
            ov[b].shape[d] = (int64_t)e.out_info.shape[d];
        }
        ov[b].scale = e.out_info.scale;
        ov[b].zero_point = e.out_info.zp;
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }

    metrics_reset(&e.fc);
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
                  "nchw batch3 run");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
                  e.fc.c.batch_items_total == 3u && e.fc.c.batch_max_items == 3u &&
                  e.fc.c.wait_fence == 1u, "nchw batch3 counts");
    HARNESS_CHECK(e.fc.host_alloc_calls >= 1u && e.fc.host_alloc_calls <= 4u,
                  "nchw batch3 bounded staging alloc (not per item)");
    HARNESS_CHECK(check_distinct_item_bindings(&e.fc, 3u, nin, nout),
                  "nchw batch3 distinct bindings");

    /* Single-run baseline on same model/fake transform into separate buffer. */
    for (b = 0u; b < 3u; ++b) {
        litenpu_tensor_view_t bov = ov[b];
        bov.data = base_buf[b];
        HARNESS_CHECK(litenpu_context_run(ctx_base, &iv[b], 1u, &bov, 1u, NULL) == LITENPU_OK,
                      "nchw baseline single run");
        HARNESS_CHECK(memcmp(out_buf[b], base_buf[b],
                             e.out_info.byte_size * sizeof(float)) == 0,
                      "nchw batch3 differential 0-ULP");
    }
    (void)nout;
    litenpu_context_destroy(ctx_base);
    ctx_base = NULL;
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u && count_pinned_bos(e.dev) == 0u,
                  "nchw batch3 destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "nchw batch3 close cleanup");
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
        free(base_buf[b]);
    }
    return HARNESS_OK;
}

/* 4. Per-step submit/wait counts pure and hybrid ---------------------------------------------- */

static int scenario_per_step_counts(const char *pure_path, const char *hybrid_path,
                                    uint64_t hybrid_segments)
{
    env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    uint32_t r;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env per-step pure");
    HARNESS_CHECK(ctx_create(&e, &ctx) == LITENPU_OK && ctx != NULL, "ctx per-step pure");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc per-step pure io");
    make_raw_view(&e.in_info, in_buf, &iv);
    make_raw_view(&e.out_info, out_buf, &ov);
    metrics_reset(&e.fc);
    for (r = 0u; r < 3u; ++r) {
        HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                      "pure per-step run");
    }
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_graph == 3u &&
                  e.fc.c.wait_fence == 3u && e.fc.c.submit_batch == 0u,
                  "pure per-step 1 submit + 1 wait per run");
    HARNESS_CHECK(e.fc.c.mem_sync <= 6u, "pure per-step range sync <=2/run");
    print_metrics("pure_sync_3runs", &e.fc, e.dev);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u,
                  "pure per-step destroy");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "pure per-step close");
    free(in_buf);
    free(out_buf);

    HARNESS_CHECK(env_setup(&e, hybrid_path) == LITENPU_OK, "env per-step hybrid");
    HARNESS_CHECK(ctx_create(&e, &ctx) == LITENPU_OK && ctx != NULL, "ctx per-step hybrid");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc per-step hybrid io");
    make_raw_view(&e.in_info, in_buf, &iv);
    make_raw_view(&e.out_info, out_buf, &ov);
    metrics_reset(&e.fc);
    for (r = 0u; r < 3u; ++r) {
        HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                      "hybrid per-step run");
    }
    HARNESS_CHECK(e.fc.c.graph_create == hybrid_segments &&
                  e.fc.c.graph_live == hybrid_segments &&
                  e.fc.c.submit_graph == 3u * hybrid_segments &&
                  e.fc.c.wait_fence == 3u * hybrid_segments &&
                  e.fc.c.submit_batch == 0u,
                  "hybrid per-step 3 submit + 3 wait per run");
    HARNESS_CHECK(e.fc.c.mem_sync <= 18u, "hybrid per-step range sync <=6/run");
    print_metrics("hybrid_sync_3runs", &e.fc, e.dev);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == hybrid_segments &&
                  e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "hybrid per-step destroy");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "hybrid per-step close");
    (void)rc;
    free(in_buf);
    free(out_buf);
    return HARNESS_OK;
}

/* 5. Chunking (5 items -> 4+1) and error/rollback paths ---------------------------------------- */

static int make_items3(env_t *e, litenpu_batch_item_t items[3],
                       litenpu_tensor_view_t iv[3], litenpu_tensor_view_t ov[3],
                       uint8_t *in_buf[3], uint8_t *out_buf[3])
{
    uint32_t b;
    uint32_t j;
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e->in_info.byte_size ? e->in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e->out_info.byte_size ? e->out_info.byte_size : 1u);
        if (in_buf[b] == NULL || out_buf[b] == NULL) {
            return HARNESS_FAIL;
        }
        for (j = 0u; j < e->in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 29u + j * 5u + 3u) & 0xFFu);
        }
        make_raw_view(&e->in_info, in_buf[b], &iv[b]);
        make_raw_view(&e->out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    return HARNESS_OK;
}

static int verify_items3_outputs(env_t *e, litenpu_batch_item_t items[3],
                                 uint8_t *in_buf[3], uint8_t *out_buf[3])
{
    uint8_t *exp = (uint8_t *)calloc(1u, e->out_info.byte_size ? e->out_info.byte_size : 1u);
    uint32_t b;
    if (exp == NULL) {
        return HARNESS_FAIL;
    }
    for (b = 0u; b < 3u; ++b) {
        compute_expected_transform(in_buf[b], e->in_info.byte_size,
                                   exp, e->out_info.byte_size);
        if (memcmp(out_buf[b], exp, e->out_info.byte_size) != 0) {
            free(exp);
            return HARNESS_FAIL;
        }
    }
    free(exp);
    (void)items;
    return HARNESS_OK;
}

static int scenario_chunk_and_errors(const char *pure_path, uint64_t pure_descs)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items5[5];
    litenpu_tensor_view_t iv5[5], ov5[5];
    uint8_t *in5[5];
    uint8_t *out5[5];
    litenpu_batch_item_t items3[3];
    litenpu_tensor_view_t iv3[3], ov3[3];
    uint8_t *in3[3];
    uint8_t *out3[3];
    uint8_t *exp;
    uint32_t b;
    uint32_t j;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env chunk/errors");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL, "sess chunk/errors");
    exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp != NULL, "alloc exp chunk");

    /* 5 items: bounded cap 4 -> chunks 4+1 deterministic; second run repeats. */
    for (b = 0u; b < 5u; ++b) {
        in5[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out5[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in5[b] && out5[b], "alloc chunk5 io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in5[b][j] = (uint8_t)((b * 41u + j * 9u + 1u) & 0xFFu);
        }
        make_raw_view(&e.in_info, in5[b], &iv5[b]);
        make_raw_view(&e.out_info, out5[b], &ov5[b]);
        memset(&items5[b], 0, sizeof(items5[b]));
        items5[b].inputs = &iv5[b];
        items5[b].num_in = 1u;
        items5[b].outputs = &ov5[b];
        items5[b].num_out = 1u;
    }
    metrics_reset(&e.fc);
    HARNESS_CHECK(litenpu_session_run_batch(sess, items5, 5u, 0u, NULL) == LITENPU_OK,
                  "chunk5 run1");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u &&
                  e.fc.c.submit_batch == 2u && e.fc.c.batch_items_total == 5u &&
                  e.fc.c.batch_max_items == 4u && e.fc.c.wait_fence == 2u,
                  "chunk5 counts 4+1");
    for (b = 0u; b < 5u; ++b) {
        compute_expected_transform(in5[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out5[b], exp, e.out_info.byte_size) == 0,
                      "chunk5 run1 0-ULP");
    }
    HARNESS_CHECK(litenpu_session_run_batch(sess, items5, 5u, 0u, NULL) == LITENPU_OK,
                  "chunk5 run2");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 4u &&
                  e.fc.c.batch_items_total == 10u && e.fc.c.batch_max_items == 4u &&
                  e.fc.c.wait_fence == 4u, "chunk5 run2 deterministic counts");
    print_metrics("chunk5_two_runs", &e.fc, e.dev);
    for (b = 0u; b < 5u; ++b) {
        compute_expected_transform(in5[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out5[b], exp, e.out_info.byte_size) == 0,
                      "chunk5 run2 0-ULP");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "chunk5 no pins");
    for (b = 0u; b < 5u; ++b) {
        free(in5[b]);
        free(out5[b]);
    }

    /* Partial prepare failure (NULL item in 3-item chunk): no output mutation,
     * clean abort/unpin, handle retained for retry. */
    HARNESS_CHECK(make_items3(&e, items3, iv3, ov3, in3, out3) == HARNESS_OK,
                  "alloc items3");
    for (b = 0u; b < 3u; ++b) {
        memset(out3[b], 0xCC, e.out_info.byte_size);
    }
    items3[1].inputs = NULL;
    rc = litenpu_session_run_batch(sess, items3, 3u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_NULL_PTR, "partial NULL item returns NULL_PTR");
    for (b = 0u; b < 3u; ++b) {
        uint32_t k;
        uint32_t bad = 0u;
        for (k = 0u; k < e.out_info.byte_size; ++k) {
            if (out3[b][k] != 0xCCu) {
                bad = 1u;
                break;
            }
        }
        HARNESS_CHECK(bad == 0u, "partial NULL item mutated no output");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "partial NULL item no pins");
    HARNESS_CHECK(e.fc.c.graph_live == 1u && e.fc.c.graph_destroy == 0u,
                  "partial NULL retains cached handle");
    items3[1].inputs = &iv3[1];

    /* Submit error with 3 items: abort/unpin, handle retained, retry reuses. */
    for (b = 0u; b < 3u; ++b) {
        memset(out3[b], 0xDD, e.out_info.byte_size);
    }
    e.fc.submit_batch_fail_next_rc = LITENPU_ERR_BACKEND;
    rc = litenpu_session_run_batch(sess, items3, 3u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_BACKEND, "batch3 submit error propagated");
    for (b = 0u; b < 3u; ++b) {
        uint32_t k;
        uint32_t bad = 0u;
        for (k = 0u; k < e.out_info.byte_size; ++k) {
            if (out3[b][k] != 0xDDu) {
                bad = 1u;
                break;
            }
        }
        HARNESS_CHECK(bad == 0u, "submit error mutated no output");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "submit error no pins");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_destroy == 0u &&
                  e.fc.c.graph_live == 1u, "submit error retains cached handle");
    for (b = 0u; b < 3u; ++b) {
        memset(out3[b], 0xAB, e.out_info.byte_size);
    }
    HARNESS_CHECK(litenpu_session_run_batch(sess, items3, 3u, 0u, NULL) == LITENPU_OK,
                  "batch3 retry after submit error");
    HARNESS_CHECK(e.fc.c.graph_create == 1u, "batch3 retry reuses handle");
    HARNESS_CHECK(verify_items3_outputs(&e, items3, in3, out3) == HARNESS_OK,
                  "batch3 retry 0-ULP");
    HARNESS_CHECK(e.fc.c.submit_batch == 5u && e.fc.c.batch_items_total == 13u &&
                  e.fc.c.wait_fence == 5u, "batch3 retry single submit call");

    /* Stale batch handle: NOT_FOUND invalidates exactly once; next batch recreates. */
    HARNESS_CHECK(fake_first_live_handle(&e.fc) != 0u, "batch3 stale handle exists");
    e.fc.submit_batch_fail_next_rc = LITENPU_ERR_NOT_FOUND;
    rc = litenpu_session_run_batch(sess, items3, 3u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_NOT_FOUND, "batch3 stale NOT_FOUND propagated");
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_destroy_missing == 0u &&
                  e.fc.c.graph_live == 0u, "batch3 stale invalidates cached handle once");
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "batch3 stale no pins");
    HARNESS_CHECK(litenpu_session_run_batch(sess, items3, 3u, 0u, NULL) == LITENPU_OK,
                  "batch3 after stale recovery");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u &&
                  e.fc.c.desc_bytes_copied == 2ULL * (uint64_t)pure_descs * 64ULL,
                  "batch3 stale recovery creates once");
    HARNESS_CHECK(verify_items3_outputs(&e, items3, in3, out3) == HARNESS_OK,
                  "batch3 stale recovery 0-ULP");

    /* Wait error: abort/unpin, handle retained, next batch succeeds. */
    e.fc.wait_fail_next_rc = LITENPU_ERR_HAL_TIMEOUT;
    rc = litenpu_session_run_batch(sess, items3, 3u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "batch3 wait error propagated");
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "batch3 wait error no pins");
    HARNESS_CHECK(e.fc.c.graph_live == 1u && e.fc.c.graph_destroy == 1u,
                  "batch3 wait error retains handle");
    HARNESS_CHECK(litenpu_session_run_batch(sess, items3, 3u, 0u, NULL) == LITENPU_OK,
                  "batch3 after wait error");
    HARNESS_CHECK(verify_items3_outputs(&e, items3, in3, out3) == HARNESS_OK,
                  "batch3 after wait error 0-ULP");

    /* Flags: SPREAD rejected before mutation; unknown invalid. */
    for (b = 0u; b < 3u; ++b) {
        memset(out3[b], 0xEE, e.out_info.byte_size);
    }
    HARNESS_CHECK(litenpu_session_run_batch(sess, items3, 3u,
                                            LITENPU_BATCH_FLAG_SPREAD, NULL) ==
                  LITENPU_ERR_UNSUPPORTED_OP, "batch3 SPREAD rejected");
    HARNESS_CHECK(litenpu_session_run_batch(sess, items3, 3u, 0x80u, NULL) ==
                  LITENPU_ERR_INVALID_ARG, "batch3 unknown flag rejected");
    for (b = 0u; b < 3u; ++b) {
        uint32_t k;
        uint32_t bad = 0u;
        for (k = 0u; k < e.out_info.byte_size; ++k) {
            if (out3[b][k] != 0xEEu) {
                bad = 1u;
                break;
            }
        }
        HARNESS_CHECK(bad == 0u, "rejected flags mutated no output");
    }

    /* Workspace growth admission failure: fresh context whose workspace has not
     * been grown yet; lower device total below free+delta so grow returns NO_MEM
     * with no BO leak, then restore and verify normal sync path still works. */
    {
        litenpu_context_t *ctx_adm = NULL;
        uint64_t saved_total;
        uint64_t live_before;
        uint32_t active_before;
        uint64_t alloc_calls_before;
        uint64_t free_calls_before;
        HARNESS_CHECK(ctx_create(&e, &ctx_adm) == LITENPU_OK && ctx_adm != NULL,
                      "ctx admission create");
        saved_total = e.fc.mem_total_bytes;
        live_before = e.fc.bo_bytes_live;
        active_before = count_active_bos(&e.fc);
        alloc_calls_before = e.fc.c.mem_alloc;
        free_calls_before = e.fc.c.mem_free;
        e.fc.mem_total_bytes = live_before + 1ULL;
        rc = litenpu_context_run_batch(ctx_adm, items3, 3u, 0u, NULL);
        HARNESS_CHECK(rc == LITENPU_ERR_NO_MEM, "workspace growth admission NO_MEM");
        HARNESS_CHECK(e.fc.bo_bytes_live == live_before &&
                      count_active_bos(&e.fc) == active_before &&
                      e.fc.c.mem_alloc == alloc_calls_before &&
                      e.fc.c.mem_free == free_calls_before &&
                      count_pinned_bos(e.dev) == 0u,
                      "workspace growth admission failure rollback clean");
        e.fc.mem_total_bytes = saved_total;
        {
            litenpu_tensor_view_t ivs = iv3[0];
            litenpu_tensor_view_t ovs = ov3[0];
            HARNESS_CHECK(litenpu_context_run(ctx_adm, &ivs, 1u, &ovs, 1u, NULL) ==
                          LITENPU_OK, "context sync after admission failure");
            compute_expected_transform(in3[0], e.in_info.byte_size,
                                       exp, e.out_info.byte_size);
            HARNESS_CHECK(memcmp(out3[0], exp, e.out_info.byte_size) == 0,
                          "context sync after admission failure 0-ULP");
        }
        litenpu_context_destroy(ctx_adm);
        ctx_adm = NULL;
        HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "admission ctx destroy no pins");
    }

    /* Workspace growth mid-allocation failure rollback (fresh context so grow not
     * yet done). Fail the 2nd mem_alloc during first batch; verify BO count/memory
     * unchanged and normal sync/batch still works after rollback. */
    {
        litenpu_context_t *ctx2 = NULL;
        uint8_t in_one[256];
        uint8_t out_one[256];
        litenpu_tensor_view_t iva, ova;
        uint64_t live_before;
        uint32_t active_before;
        uint64_t alloc_call_before;
        HARNESS_CHECK(ctx_create(&e, &ctx2) == LITENPU_OK && ctx2 != NULL,
                      "ctx rollback create");
        for (j = 0u; j < e.in_info.byte_size && j < sizeof(in_one); ++j) {
            in_one[j] = (uint8_t)(j * 13u + 7u);
        }
        memset(out_one, 0x99, sizeof(out_one));
        make_raw_view(&e.in_info, in_one, &iva);
        make_raw_view(&e.out_info, out_one, &ova);
        items3[0].inputs = &iva;
        items3[0].outputs = &ova;
        for (b = 0u; b < 3u; ++b) {
            memset(out3[b], 0x99, e.out_info.byte_size);
        }
        live_before = e.fc.bo_bytes_live;
        active_before = count_active_bos(&e.fc);
        alloc_call_before = e.fc.c.mem_alloc;
        e.fc.mem_alloc_fail_at = (uint32_t)(alloc_call_before + 2u);
        rc = litenpu_context_run_batch(ctx2, items3, 3u, 0u, NULL);
        HARNESS_CHECK(rc == LITENPU_ERR_NO_MEM, "batch grow mid-alloc rollback NO_MEM");
        HARNESS_CHECK(e.fc.bo_bytes_live == live_before &&
                      count_active_bos(&e.fc) == active_before,
                      "batch grow mid-alloc rollback clean");
        HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "grow rollback no pins");
        /* Rollback leaves workspace usable for single sync run. */
        {
            litenpu_tensor_view_t ivb = iva;
            litenpu_tensor_view_t ovb = ova;
            ivb.data = in_one;
            ovb.data = out_one;
            HARNESS_CHECK(litenpu_context_run(ctx2, &ivb, 1u, &ovb, 1u, NULL) == LITENPU_OK,
                          "context sync after grow rollback");
            compute_expected_transform(in_one, e.in_info.byte_size,
                                       exp, e.out_info.byte_size);
            HARNESS_CHECK(memcmp(out_one, exp, e.out_info.byte_size) == 0,
                          "context sync after grow rollback 0-ULP");
        }
        items3[0].inputs = &iv3[0];
        items3[0].outputs = &ov3[0];
        litenpu_context_destroy(ctx2);
        ctx2 = NULL;
        HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "ctx rollback destroy no pins");
    }

    for (b = 0u; b < 3u; ++b) {
        free(in3[b]);
        free(out3[b]);
    }
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_destroy_missing == 0u &&
                  count_pinned_bos(e.dev) == 0u, "chunk/errors destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "chunk/errors close cleanup");
    free(exp);
    return HARNESS_OK;
}

/* 6. Direct caller BO bindings: distinct per-item BOs/pins -------------------------- */

static int scenario_direct_bo_batch(const char *pure_path)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    litenpu_bo_t *in_bo[3];
    litenpu_bo_t *out_bo[3];
    uint8_t *in_map[3];
    uint8_t *out_map[3];
    uint8_t *in_buf[3];
    uint32_t b;
    uint32_t j;
    uint32_t active_before;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env direct BO");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL, "sess direct BO");
    active_before = count_active_bos(&e.fc);
    for (b = 0u; b < 3u; ++b) {
        HARNESS_CHECK(litenpu_bo_alloc(e.dev, LITENPU_BO_INPUT,
                                       (uint64_t)e.in_info.byte_size, &in_bo[b]) == LITENPU_OK &&
                      in_bo[b] != NULL, "alloc direct input BO");
        HARNESS_CHECK(litenpu_bo_alloc(e.dev, LITENPU_BO_OUTPUT,
                                       (uint64_t)e.out_info.byte_size, &out_bo[b]) == LITENPU_OK &&
                      out_bo[b] != NULL, "alloc direct output BO");
        in_map[b] = (uint8_t *)litenpu_bo_host_ptr(in_bo[b]);
        out_map[b] = (uint8_t *)litenpu_bo_host_ptr(out_bo[b]);
        HARNESS_CHECK(in_map[b] && out_map[b], "direct BO host ptr");
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL, "alloc direct input mirror");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_map[b][j] = (uint8_t)((b * 61u + j * 17u + 8u) & 0xFFu);
        }
        memcpy(in_buf[b], in_map[b], e.in_info.byte_size);
        memset(out_map[b], 0xEE, e.out_info.byte_size);
        litenpu_tensor_view_init(&iv[b]);
        iv[b].data = in_map[b];
        iv[b].bo = in_bo[b];
        iv[b].bo_offset = 0ULL;
        iv[b].dtype = e.in_info.dtype;
        iv[b].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        iv[b].ndim = e.in_info.ndim;
        for (j = 0u; j < e.in_info.ndim && j < 6u; ++j) {
            iv[b].shape[j] = (int64_t)e.in_info.shape[j];
        }
        litenpu_tensor_view_init(&ov[b]);
        ov[b].data = out_map[b];
        ov[b].bo = out_bo[b];
        ov[b].bo_offset = 0ULL;
        ov[b].dtype = e.out_info.dtype;
        ov[b].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        ov[b].ndim = e.out_info.ndim;
        for (j = 0u; j < e.out_info.ndim && j < 6u; ++j) {
            ov[b].shape[j] = (int64_t)e.out_info.shape[j];
        }
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    metrics_reset(&e.fc);
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
                  "direct BO batch run");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
                  e.fc.c.batch_items_total == 3u && e.fc.c.batch_max_items == 3u &&
                  e.fc.c.wait_fence == 1u, "direct BO batch counts");
    HARNESS_CHECK(check_distinct_item_bindings(&e.fc, 3u, e.in_info.byte_size,
                                               e.out_info.byte_size),
                  "direct BO batch distinct bindings");
    for (b = 0u; b < 3u; ++b) {
        uint8_t *exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(exp != NULL, "alloc direct exp");
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_map[b], exp, e.out_info.byte_size) == 0,
                      "direct BO batch 0-ULP");
        free(exp);
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "direct BO batch no pins");
    /* Error path also releases direct caller BO pins. */
    e.fc.submit_batch_fail_next_rc = LITENPU_ERR_BACKEND;
    rc = litenpu_session_run_batch(sess, items, 3u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_BACKEND, "direct BO submit error");
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "direct BO error no pins");
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
                  "direct BO retry");
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "direct BO retry no pins");
    litenpu_session_destroy(sess);
    sess = NULL;
    for (b = 0u; b < 3u; ++b) {
        HARNESS_CHECK(litenpu_bo_free(e.dev, in_bo[b]) == LITENPU_OK,
                      "free direct input BO");
        HARNESS_CHECK(litenpu_bo_free(e.dev, out_bo[b]) == LITENPU_OK,
                      "free direct output BO");
        free(in_buf[b]);
    }
    HARNESS_CHECK(active_before == 6u && count_active_bos(&e.fc) == 3u,
                  "direct BO count restored to model BOs only");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "direct BO close cleanup");
    return HARNESS_OK;
}

static int scenario_kernel_async_multi(const char *pure_path)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv[3], ov[3];
    litenpu_async_handle_t handles[3];
    uint8_t *in_buf[3];
    uint8_t *out_buf[3];
    uint8_t *exp_buf;
    uint32_t b;
    uint32_t j;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env kernel async multi");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                  "sess kernel async multi");
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "alloc async exp");
    metrics_reset(&e.fc);
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL, "alloc async io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 53u + j * 19u + 3u) & 0xFFu);
        }
        memset(out_buf[b], 0xCC, (size_t)(e.out_info.byte_size ? e.out_info.byte_size : 1u));
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&handles[b], 0, sizeof(handles[b]));
        rc = litenpu_session_run_async(sess, &iv[b], 1u, &ov[b], 1u, &handles[b]);
        HARNESS_CHECK(rc == LITENPU_OK && handles[b].handle_id != 0ULL,
                      "kernel async multi submit");
    }
    HARNESS_CHECK(handles[0].handle_id != handles[1].handle_id &&
                  handles[1].handle_id != handles[2].handle_id &&
                  handles[0].handle_id != handles[2].handle_id,
                  "kernel async multi distinct handles");
    for (b = 0u; b < 3u; ++b) {
        litenpu_run_stats_t stats;
        memset(&stats, 0, sizeof(stats));
        HARNESS_CHECK(litenpu_session_wait(sess, handles[b], 1000u, &stats) == LITENPU_OK,
                      "kernel async multi wait");
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "kernel async multi 0-ULP");
        HARNESS_CHECK(stats.total_layers > 0u, "kernel async multi stats");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "kernel async multi no pins");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_destroy_missing == 0u,
                  "kernel async multi destroy graphs");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "kernel async multi close cleanup");
    free(exp_buf);
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

static int scenario_batch_binding_validation(const char *pure_path)
{
    env_t e;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    litenpu_binding_table_t bad;
    litenpu_bo_t dummy_bo;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    const litenpu_binding_table_t *bt;
    uint32_t active_before;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env binding validation");
    active_before = count_active_bos(&e.fc);
    litenpu_runner_cfg_init_default(&rcfg);
    HARNESS_CHECK(litenpu_runner_create_from_model(e.dev, e.model, &rcfg, &runner) == LITENPU_OK &&
                  runner != NULL, "binding validation runner");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf != NULL && out_buf != NULL, "binding validation io");
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    rin.data = in_buf;
    rin.byte_size = e.in_info.byte_size;
    rin.bo_opt = NULL;
    rout.data = out_buf;
    rout.byte_size = e.out_info.byte_size;
    rout.bo_opt = NULL;
    memset(&req, 0, sizeof(req));
    rc = litenpu_runner_prepare_batch_item(runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
    HARNESS_CHECK(rc == LITENPU_OK && req.active, "prepare batch item bindings");
    bt = &req.prepared_bindings;
    HARNESS_CHECK((bt->valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_INPUT)) != 0u &&
                  (bt->valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_ARENA)) != 0u &&
                  (bt->valid_mask & (uint8_t)(1u << (uint32_t)LITENPU_SPACE_OUTPUT)) != 0u,
                  "batch binding workspace spaces valid");
    HARNESS_CHECK(bt->bo_refs[LITENPU_SPACE_INPUT] == NULL &&
                  bt->bo_refs[LITENPU_SPACE_ARENA] == NULL &&
                  bt->bo_refs[LITENPU_SPACE_OUTPUT] == NULL,
                  "batch slice bindings use no_pin raw addresses");
    HARNESS_CHECK(litenpu_sched_validate_binding_table(e.dev, bt) == LITENPU_OK,
                  "batch slice binding table passes scheduler validation");
    memset(&dummy_bo, 0, sizeof(dummy_bo));
    dummy_bo.in_use = 1u;
    dummy_bo.owner_dev = NULL;
    litenpu_binding_init(&bad);
    bad.valid_mask = (uint8_t)(1u << (uint32_t)LITENPU_SPACE_INPUT);
    bad.bo_refs[LITENPU_SPACE_INPUT] = &dummy_bo;
    HARNESS_CHECK(litenpu_sched_validate_binding_table(e.dev, &bad) == LITENPU_ERR_INVALID_ARG,
                  "scheduler validation rejects foreign BO ownership");
    dummy_bo.owner_dev = e.dev;
    HARNESS_CHECK(litenpu_sched_validate_binding_table(e.dev, &bad) == LITENPU_OK,
                  "scheduler validation accepts owned BO");
    litenpu_runner_abort_batch_all(runner);
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "binding validation no pins");
    HARNESS_CHECK(count_active_bos(&e.fc) == active_before,
                  "binding validation runner destroy frees workspace BOs");
    HARNESS_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_destroy_missing == 0u,
                  "binding validation destroy graphs");
    free(in_buf);
    free(out_buf);
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "binding validation close cleanup");
    return HARNESS_OK;
}

static uint32_t fake_used_graph_count(const fake_ctx_t *fc)
{
    uint32_t i;
    uint32_t n = 0u;
    if (fc == NULL) {
        return 0u;
    }
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used) {
            n += 1u;
        }
    }
    return n;
}

static bool fake_graph_crc_for_handle(const fake_ctx_t *fc, uint32_t handle,
                                      uint32_t *crc_out)
{
    uint32_t i;
    if (fc == NULL || crc_out == NULL || handle == 0u) {
        return false;
    }
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            *crc_out = fc->graphs[i].desc_crc32;
            return true;
        }
    }
    return false;
}

static int scenario_mixed_slot46_kernel(const char *mixed_path,
                                        uint64_t mixed_bytes,
                                        uint64_t mixed_descs)
{
    env_t e;
    litenpu_runner_cfg_t hcfg;
    litenpu_runner_t *hold = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_session_t *sess2 = NULL;
    litenpu_batch_item_t items[4];
    litenpu_tensor_view_t iv[4], ov[4];
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    litenpu_async_handle_t ah[4];
    uint8_t *in_buf[4];
    uint8_t *out_buf[4];
    uint8_t *exp_buf = NULL;
    uint32_t cold_handles[4];
    uint32_t cold_crcs[4];
    uint32_t b;
    uint32_t j;
    uint32_t live;
    int rc;

    (void)mixed_descs;
    HARNESS_CHECK(env_setup_mode(&e, mixed_path, 1024ULL) == LITENPU_OK,
                  "env mixed slot4/6 kernel");
    env_enable_transform(&e);
    HARNESS_CHECK(litenpu_onchip_avail_bytes(e.dev, 0u) == 1024ULL,
                  "mixed onchip initial capacity");
    litenpu_runner_cfg_init_default(&hcfg);
    hcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    hcfg.timeout_ms = 1000u;
    HARNESS_CHECK(litenpu_runner_create_from_model(e.dev, e.model, &hcfg, &hold) ==
                  LITENPU_OK && hold != NULL, "mixed onchip holder runner");
    HARNESS_CHECK(litenpu_onchip_avail_bytes(e.dev, 0u) == 0ULL,
                  "mixed onchip consumed by holder");
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                  "mixed fallback session create");
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "mixed alloc exp");
    for (b = 0u; b < 4u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL, "mixed alloc io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 67u + j * 29u + 11u) & 0xFFu);
        }
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }

    /* 1. Cold 4-item kernel batch on fallback mixed shared root: distinct
     * per-item template windows/handles; all items 0-ULP. */
    metrics_reset(&e.fc);
    for (b = 0u; b < 4u; ++b) {
        memset(out_buf[b], 0xA5, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 4u,
                                   LITENPU_BATCH_FLAG_GROUP_WAIT, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "mixed batch4 run");
    HARNESS_CHECK(e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 4u &&
                  e.fc.c.batch_max_items == 4u && e.fc.c.wait_fence == 1u,
                  "mixed batch4 group counts");
    HARNESS_CHECK(e.fc.c.graph_create == 4u && fake_used_graph_count(&e.fc) == 4u,
                  "mixed batch4 distinct per-window graph handles");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == 4ULL * mixed_bytes,
                  "mixed batch4 per-window descriptor copies");
    for (b = 0u; b < 4u; ++b) {
        cold_handles[b] = e.fc.last_batch_handles[b];
        HARNESS_CHECK(cold_handles[b] != 0u &&
                      fake_graph_crc_for_handle(&e.fc, cold_handles[b],
                                                &cold_crcs[b]),
                      "mixed batch4 live handle");
        for (j = 0u; j < b; ++j) {
            HARNESS_CHECK(cold_handles[j] != cold_handles[b],
                          "mixed batch4 distinct handles");
            HARNESS_CHECK(cold_crcs[j] != cold_crcs[b],
                          "mixed batch4 distinct template windows");
        }
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "mixed batch4 item 0-ULP");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "mixed batch4 no pins");

    /* 2. Warm batch reuses all 4 handles with zero graph creates/copies. */
    metrics_reset(&e.fc);
    for (b = 0u; b < 4u; ++b) {
        memset(out_buf[b], 0x5A, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 4u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "mixed batch4 warm run");
    HARNESS_CHECK(e.fc.c.graph_create == 0u && e.fc.c.desc_bytes_copied == 0ULL &&
                  e.fc.c.submit_batch == 1u && fake_used_graph_count(&e.fc) == 4u,
                  "mixed batch4 warm graph handle reuse");
    for (b = 0u; b < 4u; ++b) {
        HARNESS_CHECK(e.fc.last_batch_handles[b] == cold_handles[b],
                      "mixed batch4 warm same handles");
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "mixed batch4 warm 0-ULP");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "mixed batch4 warm no pins");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "mixed batch4 destroy releases all handles");

    /* 3. Four simultaneous kernel async requests with differing slice
     * windows: 4 distinct live handles, all wait 0-ULP. */
    HARNESS_CHECK(sess_create(&e, &sess2) == LITENPU_OK && sess2 != NULL,
                  "mixed async session2 create");
    metrics_reset(&e.fc);
    for (b = 0u; b < 4u; ++b) {
        memset(out_buf[b], 0xC3, e.out_info.byte_size);
        memset(&ah[b], 0, sizeof(ah[b]));
        rc = litenpu_session_run_async(sess2, &iv[b], 1u, &ov[b], 1u, &ah[b]);
        HARNESS_CHECK(rc == LITENPU_OK && ah[b].handle_id != 0ULL,
                      "mixed async submit");
    }
    HARNESS_CHECK(e.fc.c.graph_create == 4u && e.fc.c.submit_graph == 4u &&
                  fake_used_graph_count(&e.fc) == 4u,
                  "mixed async distinct per-slot graph handles");
    live = fake_used_graph_count(&e.fc);
    HARNESS_CHECK(live == 4u, "mixed async live handles");
    for (b = 0u; b < 4u; ++b) {
        HARNESS_CHECK(ah[b].handle_id != ah[(b + 1u) % 4u].handle_id ||
                      b == 3u, "mixed async distinct session handles");
        HARNESS_CHECK(litenpu_session_wait(sess2, ah[b], 1000u, NULL) == LITENPU_OK,
                      "mixed async wait");
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "mixed async item 0-ULP");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "mixed async no pins");
    litenpu_session_destroy(sess2);
    sess2 = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "mixed async destroy releases all handles");

    /* 4. NEW-3: non-stale submit failure on a fresh async multi preparation
     * must release the newly created graph handle before slot clear. */
    HARNESS_CHECK(litenpu_runner_create_from_model(e.dev, e.model, &hcfg, &runner) ==
                  LITENPU_OK && runner != NULL, "mixed fault runner create");
    metrics_reset(&e.fc);
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    memset(&req, 0, sizeof(req));
    memset(out_buf[0], 0xEE, e.out_info.byte_size);
    rin.data = in_buf[0];
    rin.byte_size = e.in_info.byte_size;
    rout.data = out_buf[0];
    rout.byte_size = e.out_info.byte_size;
    e.fc.submit_graph_fail_next_rc = LITENPU_ERR_BACKEND;
    rc = litenpu_runner_submit_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
    HARNESS_CHECK(rc == LITENPU_ERR_BACKEND, "fresh async submit failure rc");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_destroy == 1u &&
                  e.fc.c.graph_destroy_missing == 0u &&
                  fake_used_graph_count(&e.fc) == 0u,
                  "fresh async submit failure releases handle");
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "fresh async failure no pins");
    memset(&req, 0, sizeof(req));
    rc = litenpu_runner_submit_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
    HARNESS_CHECK(rc == LITENPU_OK, "fresh async retry submit");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && fake_used_graph_count(&e.fc) == 1u,
                  "fresh async retry creates live handle");
    HARNESS_CHECK(litenpu_runner_wait_async(runner, &req, NULL) == LITENPU_OK,
                  "fresh async retry wait");
    compute_expected_transform(in_buf[0], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[0], exp_buf, e.out_info.byte_size) == 0,
                  "fresh async retry 0-ULP");
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "fault runner destroy no leak");

    litenpu_runner_destroy(hold);
    hold = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u, "holder destroy clean");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "mixed kernel close cleanup");
    free(exp_buf);
    for (b = 0u; b < 4u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

static int scenario_onchip_sync_grow_kernel(const char *onchip_path,
                                           uint64_t onchip_bytes,
                                           uint64_t onchip_descs)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv[2], ov[2];
    litenpu_batch_item_t items[2];
    litenpu_async_handle_t ah;
    litenpu_run_stats_t stats;
    uint8_t *in_buf[2];
    uint8_t *out_buf[2];
    uint8_t *exp_buf = NULL;
    uint32_t sync_crc = 0u;
    uint32_t async_crc = 0u;
    uint32_t sync_handle = 0u;
    uint32_t b;
    uint32_t j;
    int rc;

    (void)onchip_descs;
    HARNESS_CHECK(env_setup_mode(&e, onchip_path, 65536ULL) == LITENPU_OK,
                  "env onchip sync grow");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                  "onchip sync grow session");
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "onchip sync grow exp");
    for (b = 0u; b < 2u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL, "onchip sync grow io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 41u + j * 13u + 7u) & 0xFFu);
        }
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    metrics_reset(&e.fc);
    memset(out_buf[0], 0x5A, e.out_info.byte_size);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &iv[0], 1u, &ov[0], 1u, &stats);
    HARNESS_CHECK(rc == LITENPU_OK, "onchip pre-grow sync");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && fake_used_graph_count(&e.fc) == 1u &&
                  e.fc.c.desc_bytes_copied == onchip_bytes,
                  "onchip pre-grow sync baked graph");
    sync_handle = e.fc.last_submit_handle;
    HARNESS_CHECK(fake_graph_crc_for_handle(&e.fc, sync_handle, &sync_crc),
                  "onchip pre-grow sync crc");
    compute_expected_transform(in_buf[0], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[0], exp_buf, e.out_info.byte_size) == 0,
                  "onchip pre-grow sync 0-ULP");

    /* Lazy async grow demotes ONCHIP slot4 -> ARENA and invalidates baked
     * space-7 descriptors; the async graph must be rebuilt from ARENA bytes. */
    memset(out_buf[1], 0x5A, e.out_info.byte_size);
    memset(&ah, 0, sizeof(ah));
    rc = litenpu_session_run_async(sess, &iv[1], 1u, &ov[1], 1u, &ah);
    HARNESS_CHECK(rc == LITENPU_OK && ah.handle_id != 0ULL,
                  "onchip post-grow async submit");
    HARNESS_CHECK(litenpu_session_wait(sess, ah, 1000u, NULL) == LITENPU_OK,
                  "onchip post-grow async wait");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && fake_used_graph_count(&e.fc) == 2u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "onchip post-grow async rebaked graph");
    HARNESS_CHECK(e.fc.last_submit_handle != sync_handle &&
                  fake_graph_crc_for_handle(&e.fc, e.fc.last_submit_handle, &async_crc) &&
                  async_crc != sync_crc,
                  "onchip post-grow async descriptors rebaked from ARENA");
    compute_expected_transform(in_buf[1], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[1], exp_buf, e.out_info.byte_size) == 0,
                  "onchip post-grow async 0-ULP");

    /* Batch after demotion uses ARENA slice descriptors for both items. */
    memset(out_buf[0], 0xA5, e.out_info.byte_size);
    memset(out_buf[1], 0xA5, e.out_info.byte_size);
    rc = litenpu_session_run_batch(sess, items, 2u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "onchip post-grow batch2");
    for (b = 0u; b < 2u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "onchip post-grow batch 0-ULP");
    }

    /* Final sync must rebake/use ARENA descriptors, not stale ONCHIP space-7. */
    memset(out_buf[0], 0x5A, e.out_info.byte_size);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &iv[0], 1u, &ov[0], 1u, &stats);
    HARNESS_CHECK(rc == LITENPU_OK, "onchip post-grow sync");
    compute_expected_transform(in_buf[0], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[0], exp_buf, e.out_info.byte_size) == 0,
                  "onchip post-grow sync 0-ULP");
    HARNESS_CHECK(e.fc.c.graph_destroy_missing == 0u, "onchip grow graph destroys exact");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "onchip sync grow destroy handles");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "onchip sync grow close cleanup");
    free(exp_buf);
    for (b = 0u; b < 2u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

static uint64_t estimate_pure_grow_need(const env_t *e, uint32_t slices)
{
    const litenpu_rt_model_t *rt;
    uint64_t peak = 0ULL;
    uint32_t n;
    uint32_t i;

    if (e == NULL || e->model == NULL || slices == 0u) {
        return 0ULL;
    }
    rt = litenpu_model_get_rt_model(e->model);
    if (rt == NULL || !litenpu_rt_model_is_initialized(rt)) {
        return 0ULL;
    }
    n = litenpu_rt_model_slot_count(rt);
    for (i = 0u; i < n; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        uint64_t base, stride, target, alloc;
        if (ms == NULL) {
            return 0ULL;
        }
        if (litenpu_rt_owner_is_model_owned(ms->owner_class)) {
            continue;
        }
        if (ms->plan_size_bytes == 0ULL || ms->copies == 0u ||
            ms->plan_size_bytes > (UINT64_MAX / (uint64_t)ms->copies)) {
            return 0ULL;
        }
        base = ms->plan_size_bytes * (uint64_t)ms->copies;
        stride = LITENPU_PAD64(base);
        if ((uint64_t)(slices - 1u) > ((UINT64_MAX - base) / stride)) {
            return 0ULL;
        }
        target = (uint64_t)(slices - 1u) * stride + base;
        alloc = LITENPU_PAD64(target);
        if (peak > UINT64_MAX - alloc) {
            return 0ULL;
        }
        peak += alloc;
    }
    return peak;
}

static int scenario_achieved_batch_fallback(const char *pure_path)
{
    env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[2];
    litenpu_tensor_view_t iv[2], ov[2];
    litenpu_bo_t *dummy = NULL;
    litenpu_device_info_t dinfo;
    uint8_t *in_buf[2];
    uint8_t *out_buf[2];
    uint8_t *exp_buf = NULL;
    uint64_t need2, need4, spare;
    uint32_t b;
    uint32_t j;
    int rc;

    HARNESS_CHECK(env_setup_mode(&e, pure_path, 0ULL) == LITENPU_OK,
                  "env achieved fallback");
    env_enable_transform(&e);
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                  "achieved fallback session create");
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "achieved fallback exp");
    for (b = 0u; b < 2u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL,
                      "achieved fallback io alloc");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 53u + j * 17u + 9u) & 0xFFu);
        }
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    need2 = estimate_pure_grow_need(&e, 2u);
    need4 = estimate_pure_grow_need(&e, 4u);
    HARNESS_CHECK(need2 > 0ULL && need4 > need2 + 1024ULL,
                  "achieved fallback grow need estimates");
    HARNESS_CHECK(litenpu_get_device_info(e.dev, &dinfo) == LITENPU_OK,
                  "achieved fallback info before fill");
    HARNESS_CHECK(dinfo.mem_free_bytes > need2 + 1024ULL,
                  "achieved fallback initial free room");
    spare = dinfo.mem_free_bytes - need2 - 512ULL;
    HARNESS_CHECK(litenpu_bo_alloc(e.dev, LITENPU_BO_ARENA, spare, &dummy) ==
                  LITENPU_OK && dummy != NULL, "achieved fallback filler alloc");
    HARNESS_CHECK(litenpu_get_device_info(e.dev, &dinfo) == LITENPU_OK,
                  "achieved fallback info after fill");
    HARNESS_CHECK(dinfo.mem_free_bytes >= need2 &&
                  dinfo.mem_free_bytes < need4,
                  "achieved fallback memory window between 2 and 4 slices");

    /* Memory-tight window: only 2 slices fit (grow-to-4 would NO_MEM). The
     * 2-item batch requests/grows exactly 2 achieved slices and completes
     * 0-ULP; subsequent capacity reflects the achieved 2-slice workspace. */
    metrics_reset(&e.fc);
    for (b = 0u; b < 2u; ++b) {
        memset(out_buf[b], 0x5A, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 2u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "achieved fallback batch2 run");
    HARNESS_CHECK(e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 2u &&
                  e.fc.c.batch_max_items == 2u && e.fc.c.graph_create == 1u &&
                  e.fc.c.graph_live == 1u,
                  "achieved fallback batch2 counts");
    for (b = 0u; b < 2u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "achieved fallback item 0-ULP");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "achieved fallback no pins");

    /* Warm second batch reuses configured 2-slice workspace/handle. */
    metrics_reset(&e.fc);
    for (b = 0u; b < 2u; ++b) {
        memset(out_buf[b], 0xA5, e.out_info.byte_size);
    }
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 2u, 0u, NULL) == LITENPU_OK,
                  "achieved fallback warm batch2");
    HARNESS_CHECK(e.fc.c.graph_create == 0u && e.fc.c.graph_destroy == 0u &&
                  fake_used_graph_count(&e.fc) == 1u &&
                  e.fc.c.submit_batch == 1u,
                  "achieved fallback warm reuse");
    for (b = 0u; b < 2u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "achieved fallback warm 0-ULP");
    }
    HARNESS_CHECK(litenpu_bo_free(e.dev, dummy) == LITENPU_OK,
                  "achieved fallback free filler");
    dummy = NULL;
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "achieved fallback graph cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "achieved fallback close cleanup");
    free(exp_buf);
    for (b = 0u; b < 2u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

static int scenario_batch_grow_invalidation(const char *path,
                                            uint64_t onchip_bytes,
                                            int consume_onchip)
{
    env_t e;
    litenpu_runner_cfg_t hcfg;
    litenpu_runner_t *hold = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[2];
    litenpu_tensor_view_t iv[2], ov[2];
    litenpu_async_handle_t ah;
    uint8_t *in_buf[2] = { NULL, NULL };
    uint8_t *out_buf[2] = { NULL, NULL };
    uint8_t *exp_buf = NULL;
    uint64_t pre_in_tok[2] = { 0ULL, 0ULL };
    uint64_t pre_out_tok[2] = { 0ULL, 0ULL };
    uint32_t pre_in_h[2] = { 0u, 0u };
    uint32_t active_before;
    uint32_t b;
    uint32_t j;
    int rc;

    HARNESS_CHECK(env_setup_mode(&e, path, onchip_bytes) == LITENPU_OK,
                  "env batch grow invalidation");
    env_enable_transform(&e);
    active_before = count_active_bos(&e.fc);
    if (consume_onchip) {
        litenpu_runner_cfg_init_default(&hcfg);
        hcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        hcfg.timeout_ms = 1000u;
        HARNESS_CHECK(litenpu_runner_create_from_model(e.dev, e.model, &hcfg,
                                                       &hold) == LITENPU_OK &&
                      hold != NULL, "batch grow onchip holder create");
        HARNESS_CHECK(litenpu_onchip_avail_bytes(e.dev, 0u) == 0ULL,
                      "batch grow onchip consumed by holder");
    }
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "batch grow exp alloc");
    for (b = 0u; b < 2u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL,
                      "batch grow io alloc");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 71u + j * 19u + 5u) & 0xFFu);
        }
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                  "batch grow session create");
    metrics_reset(&e.fc);

    /* 1. Initial batch2 grows workspace slices 1 -> 2 and caches slice views. */
    for (b = 0u; b < 2u; ++b) {
        memset(out_buf[b], 0xA5, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 2u,
                                   LITENPU_BATCH_FLAG_GROUP_WAIT, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "batch grow initial batch2");
    HARNESS_CHECK(e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 2u &&
                  e.fc.c.batch_max_items == 2u,
                  "batch grow initial batch2 counts");
    for (b = 0u; b < 2u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "batch grow initial item 0-ULP");
        pre_in_tok[b] = e.fc.last_in_token[b];
        pre_out_tok[b] = e.fc.last_out_token[b];
        pre_in_h[b] = e.fc.last_in_handle[b];
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "batch grow initial no pins");

    /* 2. Public async run requests 4 slices: workspace roots 2 -> 4 grow and
     * old roots are freed. */
    memset(out_buf[0], 0x5A, e.out_info.byte_size);
    memset(&ah, 0, sizeof(ah));
    rc = litenpu_session_run_async(sess, &iv[0], 1u, &ov[0], 1u, &ah);
    HARNESS_CHECK(rc == LITENPU_OK && ah.handle_id != 0ULL,
                  "batch grow async submit");
    HARNESS_CHECK(litenpu_session_wait(sess, ah, 1000u, NULL) == LITENPU_OK,
                  "batch grow async wait");
    compute_expected_transform(in_buf[0], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[0], exp_buf, e.out_info.byte_size) == 0,
                  "batch grow async 0-ULP");

    /* 3. Second batch2 must invalidate/rebuild synthetic slice views from the
     * new roots; stale views point at freed BO handles/windows (UAF/wrong). */
    for (b = 0u; b < 2u; ++b) {
        memset(out_buf[b], 0xC3, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 2u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "batch grow post-async batch2");
    HARNESS_CHECK(e.fc.c.submit_batch == 2u && e.fc.c.batch_items_total == 4u &&
                  e.fc.c.batch_max_items == 2u,
                  "batch grow post-async batch2 counts");
    for (b = 0u; b < 2u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "batch grow post-async item 0-ULP");
        HARNESS_CHECK(e.fc.last_in_token[b] != pre_in_tok[b] &&
                      e.fc.last_out_token[b] != pre_out_tok[b],
                      "batch grow slice tokens refreshed after root grow");
        HARNESS_CHECK(e.fc.last_in_handle[b] != 0u &&
                      e.fc.last_in_handle[b] != pre_in_h[b],
                      "batch grow slice root handle refreshed");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "batch grow post-async no pins");
    HARNESS_CHECK(e.fc.c.graph_destroy_missing == 0u,
                  "batch grow exact graph destroys");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy == e.fc.c.graph_create,
                  "batch grow session destroy graph cleanup");
    if (hold != NULL) {
        litenpu_runner_destroy(hold);
        hold = NULL;
    }
    HARNESS_CHECK(count_active_bos(&e.fc) == active_before &&
                  count_pinned_bos(e.dev) == 0u,
                  "batch grow destroy frees workspace BOs");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "batch grow close cleanup");
    free(exp_buf);
    for (b = 0u; b < 2u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

static int scenario_batch4_noop_async_grow_batch2(const char *path,
                                                  uint64_t onchip_bytes,
                                                  int consume_onchip)
{
    env_t e;
    litenpu_runner_cfg_t hcfg;
    litenpu_runner_t *hold = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[4];
    litenpu_tensor_view_t iv[4], ov[4];
    litenpu_async_handle_t ah;
    uint8_t *in_buf[4];
    uint8_t *out_buf[4];
    uint8_t *exp_buf = NULL;
    uint64_t pre_in_tok[4];
    uint64_t pre_out_tok[4];
    uint32_t pre_handles[4];
    uint32_t active_before;
    uint32_t b;
    uint32_t j;
    int rc;

    HARNESS_CHECK(env_setup_mode(&e, path, onchip_bytes) == LITENPU_OK,
                  "env batch4 noop async grow");
    env_enable_transform(&e);
    active_before = count_active_bos(&e.fc);
    if (consume_onchip) {
        litenpu_runner_cfg_init_default(&hcfg);
        hcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        hcfg.timeout_ms = 1000u;
        HARNESS_CHECK(litenpu_runner_create_from_model(e.dev, e.model, &hcfg,
                                                       &hold) == LITENPU_OK &&
                      hold != NULL, "batch4 noop onchip holder create");
        HARNESS_CHECK(litenpu_onchip_avail_bytes(e.dev, 0u) == 0ULL,
                      "batch4 noop onchip consumed by holder");
    }
    exp_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(exp_buf != NULL, "batch4 noop exp alloc");
    for (b = 0u; b < 4u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL,
                      "batch4 noop io alloc");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 43u + j * 23u + 3u) & 0xFFu);
        }
        make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    HARNESS_CHECK(sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                  "batch4 noop session create");
    metrics_reset(&e.fc);

    for (b = 0u; b < 4u; ++b) {
        memset(out_buf[b], 0x5A, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 4u,
                                   LITENPU_BATCH_FLAG_GROUP_WAIT, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "batch4 noop initial batch4");
    HARNESS_CHECK(e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 4u &&
                  e.fc.c.batch_max_items == 4u,
                  "batch4 noop initial batch4 counts");
    for (b = 0u; b < 4u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "batch4 noop initial item 0-ULP");
        pre_in_tok[b] = e.fc.last_in_token[b];
        pre_out_tok[b] = e.fc.last_out_token[b];
        pre_handles[b] = e.fc.last_batch_handles[b];
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "batch4 noop initial no pins");

    /* Async requests 4 slices while the workspace already holds 4 slices: no
     * actual grow/root replacement occurs, but async slice refresh runs. */
    memset(out_buf[0], 0xA5, e.out_info.byte_size);
    memset(&ah, 0, sizeof(ah));
    rc = litenpu_session_run_async(sess, &iv[0], 1u, &ov[0], 1u, &ah);
    HARNESS_CHECK(rc == LITENPU_OK && ah.handle_id != 0ULL,
                  "batch4 noop async submit");
    HARNESS_CHECK(litenpu_session_wait(sess, ah, 1000u, NULL) == LITENPU_OK,
                  "batch4 noop async wait");
    compute_expected_transform(in_buf[0], e.in_info.byte_size,
                               exp_buf, e.out_info.byte_size);
    HARNESS_CHECK(memcmp(out_buf[0], exp_buf, e.out_info.byte_size) == 0,
                  "batch4 noop async 0-ULP");

    /* Smaller follow-up batch2 reuses the still-valid 4-slice view cache. */
    for (b = 0u; b < 2u; ++b) {
        memset(out_buf[b], 0xC3, e.out_info.byte_size);
    }
    rc = litenpu_session_run_batch(sess, items, 2u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "batch4 noop follow-up batch2");
    HARNESS_CHECK(e.fc.c.submit_batch == 2u && e.fc.c.batch_items_total == 6u &&
                  e.fc.c.batch_max_items == 4u,
                  "batch4 noop follow-up batch2 counts");
    for (b = 0u; b < 2u; ++b) {
        compute_expected_transform(in_buf[b], e.in_info.byte_size,
                                   exp_buf, e.out_info.byte_size);
        HARNESS_CHECK(memcmp(out_buf[b], exp_buf, e.out_info.byte_size) == 0,
                      "batch4 noop follow-up item 0-ULP");
        HARNESS_CHECK(e.fc.last_in_token[b] == pre_in_tok[b] &&
                      e.fc.last_out_token[b] == pre_out_tok[b],
                      "batch4 noop follow-up slice views reused");
        HARNESS_CHECK(e.fc.last_batch_handles[b] == pre_handles[b],
                      "batch4 noop follow-up graph handles reused");
    }
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u, "batch4 noop follow-up no pins");
    HARNESS_CHECK(e.fc.c.graph_destroy_missing == 0u,
                  "batch4 noop exact graph destroys");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(fake_used_graph_count(&e.fc) == 0u &&
                  e.fc.c.graph_destroy == e.fc.c.graph_create,
                  "batch4 noop session destroy graph cleanup");
    if (hold != NULL) {
        litenpu_runner_destroy(hold);
        hold = NULL;
    }
    HARNESS_CHECK(count_active_bos(&e.fc) == active_before &&
                  count_pinned_bos(e.dev) == 0u,
                  "batch4 noop destroy frees workspace BOs");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "batch4 noop close cleanup");
    free(exp_buf);
    for (b = 0u; b < 4u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

static int scenario_direct_batch_grow_guard(const char *pure_path)
{
    env_t e;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_in_t rin[2];
    litenpu_runner_out_t rout[2];
    litenpu_runner_async_t req0;
    litenpu_runner_async_t req1;
    uint8_t *in_buf[2];
    uint8_t *out_buf[2];
    uint64_t tok_slot0;
    uint64_t tok_slot1;
    uint64_t tok_after_req;
    uint64_t tok_after_grow;
    uint32_t active_before;
    uint32_t b;
    uint32_t j;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK,
                  "env direct batch grow guard");
    active_before = count_active_bos(&e.fc);
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    HARNESS_CHECK(litenpu_runner_create_from_model(e.dev, e.model, &rcfg,
                                                   &runner) == LITENPU_OK &&
                  runner != NULL, "direct batch grow runner create");
    for (b = 0u; b < 2u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] != NULL && out_buf[b] != NULL,
                      "direct batch grow io alloc");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 37u + j * 11u + 2u) & 0xFFu);
        }
        memset(&rin[b], 0, sizeof(rin[b]));
        memset(&rout[b], 0, sizeof(rout[b]));
        rin[b].data = in_buf[b];
        rin[b].byte_size = e.in_info.byte_size;
        rout[b].data = out_buf[b];
        rout[b].byte_size = e.out_info.byte_size;
    }

    /* 1. Direct prepare slot 0 grows/uses 1 slice; preparing slot 1 would need
     * to grow roots while slot 0 is active: reject BUSY without corruption. */
    memset(&req0, 0, sizeof(req0));
    rc = litenpu_runner_prepare_batch_item(runner, 0u, &rin[0], 1u,
                                           &rout[0], 1u, 0u, &req0);
    HARNESS_CHECK(rc == LITENPU_OK && req0.active,
                  "direct batch prepare slot0");
    HARNESS_CHECK(litenpu_sched_validate_binding_table(
                      e.dev, &req0.prepared_bindings) == LITENPU_OK,
                  "direct batch slot0 binding valid");
    tok_slot0 = req0.prepared_bindings.base_addrs[LITENPU_SPACE_INPUT];
    memset(&req1, 0, sizeof(req1));
    rc = litenpu_runner_prepare_batch_item(runner, 1u, &rin[1], 1u,
                                           &rout[1], 1u, 0u, &req1);
    HARNESS_CHECK(rc == LITENPU_ERR_BUSY && !req1.active,
                  "direct batch slot1 growth rejected while slot0 active");
    HARNESS_CHECK(litenpu_runner_ensure_arena_slots(runner, 4u) == 1u,
                  "direct batch active slot blocks async workspace grow");
    rc = litenpu_runner_prepare_batch_item(runner, 0u, &rin[0], 1u,
                                           &rout[0], 1u, 0u, &req1);
    HARNESS_CHECK(rc == LITENPU_ERR_BUSY && !req1.active,
                  "direct batch slot0 still active after rejected grows");
    HARNESS_CHECK(req0.prepared_bindings.base_addrs[LITENPU_SPACE_INPUT] ==
                  tok_slot0, "direct batch active slot0 bindings undisturbed");
    litenpu_runner_abort_batch_all(runner);
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u,
                  "direct batch abort slot0 no pins");

    /* 2. Slot 1 preparation is allowed once no item is active: sequential
     * 0 -> 1 slice grow must rebuild views and bind slot 1 to a distinct offset. */
    memset(&req1, 0, sizeof(req1));
    rc = litenpu_runner_prepare_batch_item(runner, 1u, &rin[1], 1u,
                                           &rout[1], 1u, 0u, &req1);
    HARNESS_CHECK(rc == LITENPU_OK && req1.active,
                  "direct batch slot1 prepare after abort grows safely");
    HARNESS_CHECK(litenpu_sched_validate_binding_table(
                      e.dev, &req1.prepared_bindings) == LITENPU_OK,
                  "direct batch slot1 grown binding valid");
    tok_slot1 = req1.prepared_bindings.base_addrs[LITENPU_SPACE_INPUT];
    HARNESS_CHECK(tok_slot1 != tok_slot0,
                  "direct batch slot1 distinct grown slice binding");
    litenpu_runner_abort_batch_all(runner);
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u,
                  "direct batch abort slot1 no pins");

    /* 3. Session hardening: pre-requesting 2 slices grows on item 0 while idle,
     * so item 1 preparation needs no growth while item 0 is active. */
    litenpu_runner_batch_request_slices(runner, 2u);
    memset(&req0, 0, sizeof(req0));
    rc = litenpu_runner_prepare_batch_item(runner, 0u, &rin[0], 1u,
                                           &rout[0], 1u, 0u, &req0);
    HARNESS_CHECK(rc == LITENPU_OK && req0.active,
                  "direct batch pre-requested slices slot0");
    memset(&req1, 0, sizeof(req1));
    rc = litenpu_runner_prepare_batch_item(runner, 1u, &rin[1], 1u,
                                           &rout[1], 1u, 0u, &req1);
    HARNESS_CHECK(rc == LITENPU_OK && req1.active,
                  "direct batch pre-requested slices slot1 while slot0 active");
    HARNESS_CHECK(litenpu_sched_validate_binding_table(
                      e.dev, &req0.prepared_bindings) == LITENPU_OK &&
                  litenpu_sched_validate_binding_table(
                      e.dev, &req1.prepared_bindings) == LITENPU_OK,
                  "direct batch pre-requested bindings valid");
    tok_after_req = req0.prepared_bindings.base_addrs[LITENPU_SPACE_INPUT];
    litenpu_runner_abort_batch_all(runner);
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u,
                  "direct batch pre-requested no pins");

    /* 4. Runner-side workspace grow invalidates cached slice views; next direct
     * prepare rebuilds them against the new roots. */
    HARNESS_CHECK(litenpu_runner_ensure_arena_slots(runner, 4u) == 4u,
                  "direct batch idle async grow to 4");
    memset(&req0, 0, sizeof(req0));
    rc = litenpu_runner_prepare_batch_item(runner, 0u, &rin[0], 1u,
                                           &rout[0], 1u, 0u, &req0);
    HARNESS_CHECK(rc == LITENPU_OK && req0.active,
                  "direct batch prepare after runner grow");
    HARNESS_CHECK(litenpu_sched_validate_binding_table(
                      e.dev, &req0.prepared_bindings) == LITENPU_OK,
                  "direct batch post-grow binding valid");
    tok_after_grow = req0.prepared_bindings.base_addrs[LITENPU_SPACE_INPUT];
    HARNESS_CHECK(tok_after_grow != tok_after_req,
                  "direct batch slice binding refreshed after runner grow");
    litenpu_runner_abort_batch_all(runner);
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(count_pinned_bos(e.dev) == 0u &&
                  count_active_bos(&e.fc) == active_before,
                  "direct batch runner destroy frees workspace BOs");
    HARNESS_CHECK(e.fc.c.graph_destroy_missing == 0u,
                  "direct batch graph destroy exact");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "direct batch close cleanup");
    for (b = 0u; b < 2u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

/* 16. Dedicated batch-state allocation/lifecycle (independent of kg_cache tail) ----------------- */

static int scenario_batch_state_independent_lifecycle(const char *pure_path)
{
    env_t e;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    uint32_t base_calls;
    uint32_t create_allocs;
    uint32_t active_before;
    uint32_t pinned_before;
    int64_t  base_live;
    uint32_t fail_offset;
    bool saw_fail = false;
    bool saw_success = false;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK,
                  "env batch-state lifecycle");
    active_before = count_active_bos(&e.fc);
    pinned_before = count_pinned_bos(e.dev);
    base_live = e.fc.host_live;
    base_calls = e.fc.host_alloc_calls;

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rc = litenpu_runner_create_from_model(e.dev, e.model, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL,
                  "dedicated batch-state runner create");
    create_allocs = e.fc.host_alloc_calls - base_calls;
    /* Runner struct + kg_cache + dedicated batch_state + workspace host block;
     * the batch state must not share the kg_cache allocation. */
    HARNESS_CHECK(create_allocs >= 4u && create_allocs <= 6u,
                  "runner create allocates dedicated batch state block");
    HARNESS_CHECK(litenpu_runner_is_pure_hw_single_seg(runner) &&
                  litenpu_runner_batch_capacity(runner) == 4u,
                  "pure-hw runner exposes dedicated batch state capacity");
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(e.fc.host_live == base_live,
                  "runner destroy frees dedicated batch state host block");
    HARNESS_CHECK(count_active_bos(&e.fc) == active_before &&
                  count_pinned_bos(e.dev) == pinned_before,
                  "runner destroy frees workspace BOs/pins");
    HARNESS_CHECK(e.fc.c.graph_live == 0u,
                  "runner destroy leaks no graph handles");

    /* Every host-allocation failure offset during runner create (including the
     * dedicated batch-state block) must roll back cleanly with no host/BO/graph leak. */
    for (fail_offset = 1u; fail_offset <= 12u; ++fail_offset) {
        e.fc.host_alloc_calls = base_calls;
        e.fc.host_alloc_fail_at = base_calls + fail_offset;
        rc = litenpu_runner_create_from_model(e.dev, e.model, &rcfg, &runner);
        if (rc == LITENPU_OK && runner != NULL) {
            e.fc.host_alloc_fail_at = 0u;
            saw_success = true;
            HARNESS_CHECK(litenpu_runner_batch_capacity(runner) == 4u,
                          "batch-state capacity after create retry");
            litenpu_runner_destroy(runner);
            runner = NULL;
            break;
        }
        saw_fail = true;
        HARNESS_CHECK(runner == NULL, "failed runner create returns NULL");
        e.fc.host_alloc_fail_at = 0u;
        HARNESS_CHECK(e.fc.host_live == base_live,
                      "failed batch-state init leaks no host blocks");
        HARNESS_CHECK(count_active_bos(&e.fc) == active_before &&
                      count_pinned_bos(e.dev) == pinned_before,
                      "failed batch-state init leaks no BOs/pins");
        HARNESS_CHECK(e.fc.c.graph_live == 0u,
                      "failed batch-state init leaks no graph handles");
    }
    HARNESS_CHECK(saw_fail && saw_success,
                  "batch-state allocation failure sweep hit failures then success");
    HARNESS_CHECK(e.fc.host_live == base_live,
                  "batch-state sweep leaves host allocation count unchanged");

    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0,
                  "batch-state lifecycle close cleanup");
    return HARNESS_OK;
}

static uint64_t parse_u64_arg(const char *s)
{
    char *end = NULL;
    unsigned long long v;
    if (s == NULL || *s == '\0') {
        return 0ULL;
    }
    v = strtoull(s, &end, 10);
    if (end == s || end == NULL || *end != '\0') {
        return 0ULL;
    }
    return (uint64_t)v;
}

int main(int argc, char **argv)
{
    const char *pure_path;
    const char *onchip_path;
    const char *hybrid_path;
    const char *nchw_path;
    const char *mixed_vit_path;
    uint64_t pure_bytes;
    uint64_t pure_descs;
    uint64_t onchip_bytes;
    uint64_t onchip_descs;
    uint64_t hybrid_segments;
    uint64_t mixed_vit_bytes;
    uint64_t mixed_vit_descs;
    int failures = 0;

    if (argc != 13) {
        fprintf(stderr, "Usage: %s <pure.pkg> <onchip.pkg> <hybrid.pkg> <nchw.pkg> "
                        "<mixed_vit.pkg> <pure_bytes> <pure_descs> <onchip_bytes> "
                        "<onchip_descs> <hybrid_segments> <mixed_bytes> "
                        "<mixed_descs>\n", argv[0]);
        return 2;
    }
    pure_path = argv[1];
    onchip_path = argv[2];
    hybrid_path = argv[3];
    nchw_path = argv[4];
    mixed_vit_path = argv[5];
    pure_bytes = parse_u64_arg(argv[6]);
    pure_descs = parse_u64_arg(argv[7]);
    onchip_bytes = parse_u64_arg(argv[8]);
    onchip_descs = parse_u64_arg(argv[9]);
    hybrid_segments = parse_u64_arg(argv[10]);
    mixed_vit_bytes = parse_u64_arg(argv[11]);
    mixed_vit_descs = parse_u64_arg(argv[12]);
    if (pure_bytes == 0ULL || pure_descs == 0ULL || onchip_bytes == 0ULL ||
        onchip_descs == 0ULL || hybrid_segments == 0ULL ||
        mixed_vit_bytes == 0ULL || mixed_vit_descs == 0ULL) {
        fprintf(stderr, "FAIL invalid expected metadata\n");
        return 2;
    }

    failures += scenario_pure_batch3(pure_path, pure_bytes, pure_descs, 0ULL, 0);
    failures += scenario_pure_batch3(onchip_path, onchip_bytes, onchip_descs, 65536ULL, 1);
    failures += scenario_staged_batch3(pure_path);
    failures += scenario_nchw_layout_batch(nchw_path);
    failures += scenario_per_step_counts(pure_path, hybrid_path, hybrid_segments);
    failures += scenario_chunk_and_errors(pure_path, pure_descs);
    failures += scenario_direct_bo_batch(pure_path);
    failures += scenario_kernel_async_multi(pure_path);
    failures += scenario_batch_binding_validation(pure_path);
    failures += scenario_mixed_slot46_kernel(mixed_vit_path, mixed_vit_bytes,
                                              mixed_vit_descs);
    failures += scenario_onchip_sync_grow_kernel(onchip_path, onchip_bytes,
                                                 onchip_descs);
    failures += scenario_achieved_batch_fallback(pure_path);
    failures += scenario_batch_grow_invalidation(pure_path, 0ULL, 0);
    failures += scenario_batch_grow_invalidation(onchip_path, 65536ULL, 0);
    failures += scenario_batch_grow_invalidation(mixed_vit_path, 1024ULL, 1);
    failures += scenario_batch4_noop_async_grow_batch2(pure_path, 0ULL, 0);
    failures += scenario_batch4_noop_async_grow_batch2(onchip_path, 65536ULL, 0);
    failures += scenario_batch4_noop_async_grow_batch2(mixed_vit_path, 1024ULL, 1);
    failures += scenario_direct_batch_grow_guard(pure_path);
    failures += scenario_batch_state_independent_lifecycle(pure_path);
    if (failures != 0) {
        fprintf(stderr, "FAILURES %d\n", failures);
        return HARNESS_FAIL;
    }
    printf("ALL SCENARIOS PASS\n");
    return HARNESS_OK;
}
"""


def _compile_probe(work_dir: Path) -> Path:
    cc = _find_cc()
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

    work_dir.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_BATCH_GROUP_HARNESS_C, encoding="utf-8")
    common_srcs = sorted(com_dir.glob("*.c"))
    srcs = [_PROBE_SRC, *common_srcs]
    obj_dir = work_dir / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
    ]

    def _compile_one(src: Path):
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        cmd = [*shlex.split(cc), "-std=gnu99" if src == _PROBE_SRC else "-std=c99",
               *base_flags, "-c", str(src), "-o", str(obj)]
        return obj, subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=120, check=False,
        )

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(srcs))) as pool:
        for src, (obj, proc) in zip(srcs, pool.map(_compile_one, srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"batch group probe compile failed for {src.name}:\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )
            objs.append(obj)
    link_cmd = [*shlex.split(cc), "-fsanitize=address,undefined",
                *[str(o) for o in objs], "-lm", "-o", str(_PROBE_BIN)]
    link = subprocess.run(
        link_cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=120, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(
            f"batch group probe link failed:\n{link.stdout}\n{link.stderr}"
        )
    return _PROBE_BIN


class TestBatchGroupSubmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = _write_fixtures()
        cls.probe_bin = _compile_probe(_WORK_DIR)
        cls.env = get_tool_env(include_vivado=False)
        cls.env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        cls.env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

    def test_01_batch_group_submission_scenarios(self) -> None:
        pure = _FIXTURE_DIR / "pure.pkg.bin"
        hybrid = _FIXTURE_DIR / "hybrid.pkg.bin"
        nchw = _FIXTURE_DIR / "nchw.pkg.bin"
        argv = [
            str(self.probe_bin), str(pure), str(self.meta["onchip_path"]),
            str(hybrid), str(nchw), str(self.meta["mixed_vit_path"]),
            str(self.meta["pure_bytes"]), str(self.meta["pure_descs"]),
            str(self.meta["onchip_bytes"]), str(self.meta["onchip_descs"]),
            str(self.meta["hybrid_segments"]), str(self.meta["mixed_vit_bytes"]),
            str(self.meta["mixed_vit_descs"]),
        ]
        proc = subprocess.run(
            argv, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=180, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"batch group probe failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ALL SCENARIOS PASS", proc.stdout)
        self.assertNotIn("FAIL", proc.stderr)


if __name__ == "__main__":
    unittest.main()
