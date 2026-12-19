#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 7 P7-W5b-II MF-23 runtime/session residual regression suite.

Host C harness over the real ``driver/common`` runtime/session/runner/context/
executor sources and a fake kernel backend (no backend_npu_dev.c duplication).
It asserts the final §5.7 runtime/session targets and rollback/leak guarantees:

  * pure 1-segment 3 sync runs: 1 graph create, 3 submit + 3 wait,
    <=2 exact-range BO_SYNC/run (0 zero-size/full-BO sentinel), <=13 total
    ioctl-class ops, 0 heap/BO alloc during runs, destroy restores model BOs;
  * hybrid 3-segment 3 runs: 3 graph creates, 9 submit + 9 wait,
    <=6 exact-range BO_SYNC/run, <=39 total ioctl-class ops;
  * 3-item pure kernel batch (cold + warm): cold grows workspace roots in
    place (root BO count unchanged, bounded one-time alloc/free), 1
    submit_batch (3 items), 1 group wait, <=6 exact-range BO_SYNC/batch,
    core ioctl-class <=9; warm host/BO alloc = 0, active BO count bounded,
    0 pin leaks; post-grow single sync run still 0-ULP;
  * 4-context BO residency: model BO count delta 0 across contexts, <=3
    workspace BO roots/context, grow on context batch keeps root count
    unchanged, destroy leaves model BOs only and 0 leaked at close;
  * staging allocation failure injection at each cold allocation point:
    NO_MEM with no pins/no BO churn/no output mutation, bounded retained
    context-owned buffers, retry succeeds 0-ULP, warm alloc=0, session
    destroy frees staging bank + shape-cache buffers + grown workspace BOs
    exactly;
  * workspace growth admission failure and mid-allocation rollback: BO
    count/bytes/memory unchanged, session still runs sync 0-ULP, retry grows
    once and destroys cleanly;
  * session/context create partial host-allocation failure sweep: no host/BO/
    graph/pin leak at any allocation failure point;
  * kernel backend with optional submit_batch_ext absent: 2-item batch falls
    back to deterministic serial submit_graph per item (no BUSY/overlap
    regression) with 0-ULP outputs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.driver import (
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder
from test.harness.models import build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = get_build_dir("refactor", "P7", "W5b_II")
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_HARNESS_SRC = _WORK_DIR / "mf23_runtime_session_harness.c"
_HARNESS_BIN = _WORK_DIR / "mf23_runtime_session_harness"

_HW = HardwareConfig(
    tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
    dma_bus_width=128, onchip_arena_bytes=0, features=HWFeature.FULL,
)


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if not argv or shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {cc!r} not found (no silent skip)")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise AssertionError("host gcc is required for MF-23 runtime harness")
    return gcc


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("mf23rs_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _hw_segments(parsed) -> int:
    segments = 0
    cur_end: int | None = None
    for s in parsed.steps:
        if int(s.kind) == 0:
            off, sz = int(s.template_offset), int(s.template_size)
            if cur_end is None or off != cur_end:
                segments += 1
            cur_end = off + sz
        else:
            cur_end = None
    return segments


def _write_fixtures() -> dict[str, int]:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    pure = compile_onnx_to_package(_make_pure_model(), hw_config=_HW)
    hybrid = compile_onnx_to_package(build_parametric_deconv_onnx(), hw_config=_HW)
    pseg = _hw_segments(pure.parsed)
    hseg = _hw_segments(hybrid.parsed)
    if pseg != 1:
        raise AssertionError(f"pure fixture unexpected segments={pseg}")
    if hseg != 3:
        raise AssertionError(f"hybrid fixture unexpected segments={hseg}")
    (_FIXTURE_DIR / "pure.pkg.bin").write_bytes(pure.pkg_bytes)
    (_FIXTURE_DIR / "hybrid.pkg.bin").write_bytes(hybrid.pkg_bytes)
    return {"hybrid_segments": hseg}


_HARNESS_C = r"""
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
#include "litenpu_scheduler.h"
#include "litenpu_session.h"

#define MF_MAX_BOS       2048u
#define MF_MAX_GRAPHS    2048u
#define MF_MAX_BATCH_OBS 8u
#define MF_MAX_SYNCS     512u
#define MF_FEATURE_MASK  ((uint32_t)LITENPU_FEAT_FULL)
#define MF_TILE_M        16u
#define MF_TILE_N        16u
#define MF_TILE_K        16u
#define MF_SIMD_K        8u
#define MF_LANES_N       8u
#define MF_DMA_BYTES     16u
#define MF_MEM_BYTES     (64ULL * 1024ULL * 1024ULL)
#define MF_OK            0
#define MF_FAIL          1

#define MF_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return MF_FAIL; \
        } \
    } while (0)

typedef struct {
    uint64_t graph_create;
    uint64_t graph_destroy;
    uint64_t graph_destroy_missing;
    uint64_t graph_live;
    uint64_t graph_live_at_close;
    uint64_t submit_graph;
    uint64_t submit_batch;
    uint64_t batch_items_total;
    uint64_t batch_max_items;
    uint64_t wait_fence;
    uint64_t poll_fence;
    uint64_t mem_sync;
    uint64_t mem_sync_zero_size;
    uint64_t mem_alloc;
    uint64_t mem_free;
} mf_counters_t;

typedef struct {
    bool used;
    uint32_t handle;
    void *ptr;
    uint64_t size;
} mf_bo_t;

typedef struct {
    bool used;
    uint32_t handle;
    uint8_t *descs_copy;
    uint32_t num_descs;
} mf_graph_t;

typedef struct {
    uint32_t handle;
    uint64_t offset;
    uint64_t size;
    uint32_t dir;
} mf_sync_rec_t;

typedef struct {
    mf_counters_t c;
    mf_bo_t bos[MF_MAX_BOS];
    mf_graph_t graphs[MF_MAX_GRAPHS];
    mf_sync_rec_t syncs[MF_MAX_SYNCS];
    uint32_t sync_count;
    uint32_t next_bo_handle;
    uint32_t next_fence_id;
    uint64_t bo_bytes_live;
    uint64_t mem_total_bytes;
    bool closed;
    /* host alloc / live-block tracking */
    uint32_t host_alloc_calls;
    uint32_t host_free_calls;
    uint64_t host_alloc_bytes;
    int64_t  host_live;
    uint64_t host_live_bytes;
    /* fault knobs (absolute call indices; nonzero triggers once) */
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
    uint32_t last_batch_handles[MF_MAX_BATCH_OBS];
    uint64_t last_in_token[MF_MAX_BATCH_OBS];
    uint64_t last_out_token[MF_MAX_BATCH_OBS];
    uint32_t last_in_handle[MF_MAX_BATCH_OBS];
    uint64_t last_in_off[MF_MAX_BATCH_OBS];
    uint32_t last_out_handle[MF_MAX_BATCH_OBS];
    uint64_t last_out_off[MF_MAX_BATCH_OBS];
} mf_ctx_t;

#define MF_TOKEN_MASK ((1ULL << 36) - 1ULL)

static void *mf_host_alloc(void *user_ctx, size_t size, size_t align)
{
    mf_ctx_t *fc = (mf_ctx_t *)user_ctx;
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
            fc->host_alloc_fail_at = 0u;
            return NULL;
        }
    }
    if (posix_memalign(&p, align, size) != 0) {
        return NULL;
    }
    memset(p, 0, size);
    if (fc != NULL) {
        fc->host_live += 1;
        fc->host_live_bytes += (uint64_t)size;
    }
    return p;
}

static void mf_host_free(void *user_ctx, void *ptr)
{
    mf_ctx_t *fc = (mf_ctx_t *)user_ctx;
    if (ptr == NULL) {
        return;
    }
    if (fc != NULL) {
        fc->host_free_calls += 1u;
        if (fc->host_live > 0) {
            fc->host_live -= 1;
        }
    }
    free(ptr);
}

static uint64_t mf_now_us(void *bctx)
{
    struct timespec ts;
    (void)bctx;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint32_t mf_num_cores(void *bctx)
{
    (void)bctx;
    return 1u;
}

static int mf_core_caps(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    (void)bctx;
    if (core_id != 0u || out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->core_id = 0u;
    out->abi_version = (uint8_t)LITENPU_HW_ABI_VERSION;
    out->simd_k = (uint8_t)MF_SIMD_K;
    out->lanes_n = (uint8_t)MF_LANES_N;
    out->dma_bytes = (uint8_t)MF_DMA_BYTES;
    out->tile_m = (uint8_t)MF_TILE_M;
    out->tile_n = (uint8_t)MF_TILE_N;
    out->tile_k = (uint8_t)MF_TILE_K;
    out->num_engines = 1u;
    out->dtype_mask = 0xFFFFFFFFu;
    out->feature_mask = MF_FEATURE_MASK;
    out->mem_is_device_local = 0u;
    out->phys_addr_bits = 48u;
    out->cmdq_fifo_depth = 32u;
    out->max_ring_order = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->onchip_kb = 0u;
    out->onchip_bytes = 0ULL;
    out->vram_bytes = MF_MEM_BYTES;
    out->dma_phys_offset = 0ULL;
    return LITENPU_OK;
}

static int mf_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                          litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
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
    for (i = 0u; i < MF_MAX_BOS; ++i) {
        if (!fc->bos[i].used) {
            break;
        }
    }
    if (i == MF_MAX_BOS) {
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

static void mf_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr,
                          void *host_ptr, uint64_t size)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    uint32_t h = (uint32_t)(dev_addr >> 36);
    uint32_t i;
    (void)host_ptr;
    (void)size;
    if (fc == NULL) {
        return;
    }
    fc->c.mem_free += 1u;
    for (i = 0u; i < MF_MAX_BOS; ++i) {
        if (fc->bos[i].used && fc->bos[i].handle == h) {
            free(fc->bos[i].ptr);
            if (fc->bo_bytes_live >= fc->bos[i].size) {
                fc->bo_bytes_live -= fc->bos[i].size;
            }
            memset(&fc->bos[i], 0, sizeof(fc->bos[i]));
            return;
        }
    }
}

static bool mf_resolve_token(const mf_ctx_t *fc, uint64_t token,
                             uint8_t **ptr_out, uint64_t *avail_out,
                             uint32_t *handle_out, uint64_t *off_out)
{
    uint32_t h = (uint32_t)(token >> 36);
    uint64_t off = token & MF_TOKEN_MASK;
    uint32_t i;
    if (fc == NULL || h == 0u || ptr_out == NULL || avail_out == NULL) {
        return false;
    }
    for (i = 0u; i < MF_MAX_BOS; ++i) {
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

static int mf_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
                         void *host_ptr, uint64_t size, uint32_t dir)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    uint8_t *ptr = NULL;
    uint64_t avail = 0ULL;
    uint32_t handle = 0u;
    uint64_t off = 0ULL;
    (void)host_ptr;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->c.mem_sync += 1u;
    if (size == 0ULL) {
        fc->c.mem_sync_zero_size += 1u;
        fprintf(stderr, "FAIL zero-size BO_SYNC\n");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (dir == 0u ||
        (dir & ~(uint32_t)(LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!mf_resolve_token(fc, dev_addr, &ptr, &avail, &handle, &off) ||
        size > avail) {
        fprintf(stderr, "FAIL invalid BO_SYNC range token=0x%llx size=%llu avail=%llu\n",
                (unsigned long long)dev_addr, (unsigned long long)size,
                (unsigned long long)avail);
        return LITENPU_ERR_BOUNDS;
    }
    if (fc->sync_count < MF_MAX_SYNCS) {
        fc->syncs[fc->sync_count].handle = handle;
        fc->syncs[fc->sync_count].offset = off;
        fc->syncs[fc->sync_count].size = size;
        fc->syncs[fc->sync_count].dir = dir;
        fc->sync_count += 1u;
    }
    return LITENPU_OK;
}

static int mf_query_device_info(void *bctx, void *info_out)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    litenpu_device_info_t *info = (litenpu_device_info_t *)info_out;
    if (fc == NULL || info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(info, 0, sizeof(*info));
    info->abi_version = LITENPU_HW_ABI_VERSION;
    info->drv_version = LITENPU_DRV_VERSION;
    info->num_cores = 1u;
    info->tile_m = MF_TILE_M;
    info->tile_n = MF_TILE_N;
    info->tile_k = MF_TILE_K;
    info->simd_k = MF_SIMD_K;
    info->lanes_n = MF_LANES_N;
    info->dma_bytes = MF_DMA_BYTES;
    info->feature_mask = MF_FEATURE_MASK;
    info->feature_mask_any = MF_FEATURE_MASK;
    info->dtype_mask = 0xFFFFFFFFu;
    info->mem_is_device_local = 0u;
    info->phys_addr_bits = 48u;
    info->mem_total_bytes = fc->mem_total_bytes;
    info->mem_free_bytes = (fc->bo_bytes_live <= fc->mem_total_bytes)
        ? (fc->mem_total_bytes - fc->bo_bytes_live) : 0ULL;
    info->onchip_total_bytes = 0ULL;
    snprintf(info->name, sizeof(info->name), "%s", "fake-kernel-mf23rs");
    return LITENPU_OK;
}

static bool mf_graph_handle_used(const mf_ctx_t *fc, uint32_t handle)
{
    uint32_t i;
    for (i = 0u; i < MF_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            return true;
        }
    }
    return false;
}

static int mf_graph_create(void *bctx, const void *cmd_graph_ptr, uint32_t *handle_out)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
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
    for (i = 0u; i < MF_MAX_GRAPHS; ++i) {
        if (!fc->graphs[i].used) {
            slot = (int)i;
            break;
        }
    }
    if (slot < 0) {
        return LITENPU_ERR_NO_MEM;
    }
    while (h <= MF_MAX_GRAPHS && mf_graph_handle_used(fc, h)) {
        h += 1u;
    }
    if (h > MF_MAX_GRAPHS) {
        return LITENPU_ERR_NO_MEM;
    }
    fc->c.graph_create += 1u;
    fc->graphs[slot].used = true;
    fc->graphs[slot].handle = h;
    fc->graphs[slot].descs_copy = (uint8_t *)malloc((size_t)cg->num_descs * 64u);
    if (fc->graphs[slot].descs_copy == NULL) {
        memset(&fc->graphs[slot], 0, sizeof(fc->graphs[slot]));
        return LITENPU_ERR_NO_MEM;
    }
    memcpy(fc->graphs[slot].descs_copy, cg->descs, (size_t)cg->num_descs * 64u);
    fc->graphs[slot].num_descs = cg->num_descs;
    fc->c.graph_live += 1u;
    *handle_out = h;
    return LITENPU_OK;
}

static void mf_graph_destroy(void *bctx, uint32_t handle)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    uint32_t i;
    if (fc == NULL || handle == 0u) {
        return;
    }
    fc->c.graph_destroy += 1u;
    for (i = 0u; i < MF_MAX_GRAPHS; ++i) {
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

static const mf_graph_t *mf_find_graph(const mf_ctx_t *fc, uint32_t handle)
{
    uint32_t i;
    for (i = 0u; i < MF_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            return &fc->graphs[i];
        }
    }
    return NULL;
}

static uint32_t mf_first_live_handle(const mf_ctx_t *fc)
{
    uint32_t i;
    for (i = 0u; i < MF_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used) {
            return fc->graphs[i].handle;
        }
    }
    return 0u;
}

static int mf_transform(mf_ctx_t *fc, const litenpu_binding_table_t *bt,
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
    if (!mf_resolve_token(fc, in_tok, &in_ptr, &in_avail, &in_h, &in_o) ||
        fc->in_bytes > in_avail) {
        return LITENPU_ERR_BOUNDS;
    }
    if (!mf_resolve_token(fc, out_tok, &out_ptr, &out_avail, &out_h, &out_o) ||
        fc->out_bytes > out_avail) {
        return LITENPU_ERR_BOUNDS;
    }
    for (j = 0u; j < fc->out_bytes; ++j) {
        uint8_t v = 0u;
        if (fc->in_bytes > 0u) {
            v = (uint8_t)(in_ptr[j % fc->in_bytes] ^
                          (uint8_t)(0x5Au + (uint8_t)((j * 3u) & 0xFFu)));
        }
        out_ptr[j] = v;
    }
    if (record && item_idx < MF_MAX_BATCH_OBS) {
        fc->last_in_token[item_idx] = in_tok;
        fc->last_out_token[item_idx] = out_tok;
        fc->last_in_handle[item_idx] = in_h;
        fc->last_in_off[item_idx] = in_o;
        fc->last_out_handle[item_idx] = out_h;
        fc->last_out_off[item_idx] = out_o;
    }
    return LITENPU_OK;
}

static int mf_submit_graph_ext(void *bctx, uint32_t graph_handle,
                               const void *bindings_ptr, const void *opts_ptr,
                               void *fence_out_ptr)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    const litenpu_binding_table_t *bt = (const litenpu_binding_table_t *)bindings_ptr;
    litenpu_fence_t *fence = (litenpu_fence_t *)fence_out_ptr;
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
    if (mf_find_graph(fc, graph_handle) == NULL) {
        return LITENPU_ERR_NOT_FOUND;
    }
    trc = mf_transform(fc, bt, 0u, false);
    if (trc != LITENPU_OK) {
        return trc;
    }
    fc->c.submit_graph += 1u;
    memset(fence, 0, sizeof(*fence));
    fence->target_seq = ++fc->next_fence_id;
    fence->job_id = (uint64_t)fc->next_fence_id;
    return LITENPU_OK;
}

static int mf_submit_batch_ext(void *bctx, const uint32_t *graph_handles,
                               const void *const *bindings_arr, uint32_t num_items,
                               uint32_t flags, void *group_fence_out_ptr)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    litenpu_fence_t *fence = (litenpu_fence_t *)group_fence_out_ptr;
    uint32_t i;
    int trc;
    (void)flags;
    if (fc == NULL || graph_handles == NULL || bindings_arr == NULL ||
        fence == NULL || num_items == 0u || num_items > MF_MAX_BATCH_OBS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (fc->submit_batch_fail_next_rc != 0) {
        int r = fc->submit_batch_fail_next_rc;
        fc->submit_batch_fail_next_rc = 0;
        return r;
    }
    for (i = 0u; i < num_items; ++i) {
        const litenpu_binding_table_t *bt =
            (const litenpu_binding_table_t *)bindings_arr[i];
        if (mf_find_graph(fc, graph_handles[i]) == NULL) {
            return LITENPU_ERR_NOT_FOUND;
        }
        if (bt == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        trc = mf_transform(fc, bt, i, true);
        if (trc != LITENPU_OK) {
            return trc;
        }
        fc->last_batch_handles[i] = graph_handles[i];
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

static int mf_poll_fence_ext(void *bctx, const void *fence_ptr)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    (void)fence_ptr;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->c.poll_fence += 1u;
    return fc->poll_rc;
}

static int mf_wait_fence_ext(void *bctx, const void *fence_ptr, uint32_t timeout_ms,
                             uint64_t *hw_cycles_out, uint64_t *stall_cycles_out)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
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

static void mf_close(void *bctx)
{
    mf_ctx_t *fc = (mf_ctx_t *)bctx;
    uint32_t i;
    if (fc == NULL) {
        return;
    }
    fc->c.graph_live_at_close = fc->c.graph_live;
    for (i = 0u; i < MF_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used) {
            free(fc->graphs[i].descs_copy);
            memset(&fc->graphs[i], 0, sizeof(fc->graphs[i]));
        }
    }
    fc->c.graph_live = 0u;
    for (i = 0u; i < MF_MAX_BOS; ++i) {
        if (fc->bos[i].used) {
            free(fc->bos[i].ptr);
            memset(&fc->bos[i], 0, sizeof(fc->bos[i]));
        }
    }
    fc->bo_bytes_live = 0ULL;
    fc->closed = true;
}

static const litenpu_backend_ops_t g_fake_ops = {
    "fake-mf23rs",
    NULL,
    mf_close,
    mf_num_cores,
    mf_core_caps,
    NULL,
    NULL,
    mf_mem_alloc64,
    mf_mem_free64,
    mf_mem_sync64,
    NULL,
    mf_now_us
};

static const litenpu_kernel_backend_ops_t g_fake_kops = {
    mf_query_device_info,
    NULL,
    mf_graph_create,
    mf_graph_destroy,
    mf_submit_graph_ext,
    mf_submit_batch_ext,
    mf_poll_fence_ext,
    mf_wait_fence_ext
};

static const litenpu_kernel_backend_ops_t g_fake_kops_no_batch_ext = {
    mf_query_device_info,
    NULL,
    mf_graph_create,
    mf_graph_destroy,
    mf_submit_graph_ext,
    NULL,
    mf_poll_fence_ext,
    mf_wait_fence_ext
};

static int g_use_no_batch_ext;

const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops)
{
    if (ops != &g_fake_ops) {
        return NULL;
    }
    return g_use_no_batch_ext ? &g_fake_kops_no_batch_ext : &g_fake_kops;
}

static const litenpu_backend_ops_t *mf_backend_ops_get(void)
{
    return &g_fake_ops;
}

static const litenpu_backend_registration_t g_mf_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "fake_mf23rs",
        mf_backend_ops_get,
        litenpu_npu_dev_match_kernel_ops
    };

/* Environment & Helpers ------------------------------------------------------------------------ */

static uint8_t *mf_read_file(const char *path, size_t *len_out)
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
    mf_ctx_t fc;
    litenpu_device_t *dev;
    litenpu_model_t *model;
    uint8_t *pkg;
    size_t pkg_len;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
} mf_env_t;

static void mf_env_teardown(mf_env_t *e)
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

static int mf_env_setup(mf_env_t *e, const char *pkg_path)
{
    litenpu_device_cfg_t dcfg;
    litenpu_model_cfg_t mcfg;
    int rc;
    memset(e, 0, sizeof(*e));
    e->fc.poll_rc = LITENPU_POLL_DONE;
    e->fc.mem_total_bytes = MF_MEM_BYTES;
    e->pkg = mf_read_file(pkg_path, &e->pkg_len);
    if (e->pkg == NULL) {
        return LITENPU_ERR_IO;
    }
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = mf_host_alloc;
    dcfg.platform_hooks.host_free = mf_host_free;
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
    if (litenpu_model_get_input_info(e->model, 0u, &e->in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(e->model, 0u, &e->out_info) != LITENPU_OK) {
        mf_env_teardown(e);
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

static void mf_metrics_reset(mf_ctx_t *fc)
{
    memset(&fc->c, 0, sizeof(fc->c));
    fc->sync_count = 0u;
    fc->host_alloc_calls = 0u;
    fc->host_free_calls = 0u;
    fc->host_alloc_bytes = 0ULL;
    fc->host_alloc_fail_at = 0u;
    fc->mem_alloc_fail_at = 0u;
    fc->last_batch_n = 0u;
    memset(fc->last_batch_handles, 0, sizeof(fc->last_batch_handles));
    memset(fc->last_in_handle, 0, sizeof(fc->last_in_handle));
    memset(fc->last_in_off, 0, sizeof(fc->last_in_off));
    memset(fc->last_out_handle, 0, sizeof(fc->last_out_handle));
    memset(fc->last_out_off, 0, sizeof(fc->last_out_off));
}

static void mf_env_enable_transform(mf_env_t *e)
{
    e->fc.transform_enabled = 1;
    e->fc.in_off = e->in_info.arena_offset;
    e->fc.in_bytes = e->in_info.byte_size;
    e->fc.out_off = e->out_info.arena_offset;
    e->fc.out_bytes = e->out_info.byte_size;
}

static void mf_make_raw_view(const litenpu_io_info_t *info, void *data,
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

static uint32_t mf_active_bos(const mf_ctx_t *fc)
{
    uint32_t i;
    uint32_t n = 0u;
    for (i = 0u; i < MF_MAX_BOS; ++i) {
        if (fc->bos[i].used) {
            n += 1u;
        }
    }
    return n;
}

static uint32_t mf_pinned_bos(const litenpu_device_t *dev)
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

static uint64_t mf_ioctl_core_total(const mf_counters_t *c)
{
    return c->graph_create + c->submit_graph + c->submit_batch +
           c->wait_fence + c->mem_sync;
}

static void mf_print_metrics(const char *name, const mf_ctx_t *fc,
                             const litenpu_device_t *dev)
{
    printf("METRIC %s graph_create=%llu graph_destroy=%llu submit_graph=%llu "
           "submit_batch=%llu batch_items=%llu batch_max=%llu wait=%llu "
           "mem_sync=%llu sync_zero=%llu ioctl_core=%llu mem_alloc=%llu mem_free=%llu "
           "host_alloc_calls=%u host_alloc_bytes=%llu host_live=%lld "
           "active_bos=%u active_bo_bytes=%llu pinned_bos=%u\n",
           name,
           (unsigned long long)fc->c.graph_create,
           (unsigned long long)fc->c.graph_destroy,
           (unsigned long long)fc->c.submit_graph,
           (unsigned long long)fc->c.submit_batch,
           (unsigned long long)fc->c.batch_items_total,
           (unsigned long long)fc->c.batch_max_items,
           (unsigned long long)fc->c.wait_fence,
           (unsigned long long)fc->c.mem_sync,
           (unsigned long long)fc->c.mem_sync_zero_size,
           (unsigned long long)mf_ioctl_core_total(&fc->c),
           (unsigned long long)fc->c.mem_alloc,
           (unsigned long long)fc->c.mem_free,
           fc->host_alloc_calls,
           (unsigned long long)fc->host_alloc_bytes,
           (long long)fc->host_live,
           mf_active_bos(fc),
           (unsigned long long)fc->bo_bytes_live,
           mf_pinned_bos(dev));
}

static void mf_expected_transform(const uint8_t *in, uint32_t in_bytes,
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

static int mf_sess_create(mf_env_t *e, litenpu_session_t **sess_out)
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

static int mf_ctx_create(mf_env_t *e, litenpu_context_t **ctx_out)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.enable_hw_baking = true;
    ccfg.timeout_ms = 1000u;
    return litenpu_model_create_context(e->model, &ccfg, ctx_out);
}

static int mf_check_sync_records(const mf_ctx_t *fc, uint64_t max_total)
{
    uint32_t i;
    uint32_t j;
    if (fc->c.mem_sync == 0ULL || fc->c.mem_sync > max_total) {
        return 0;
    }
    if (fc->c.mem_sync_zero_size != 0ULL) {
        return 0;
    }
    if ((uint64_t)fc->sync_count != fc->c.mem_sync) {
        return 0;
    }
    for (i = 0u; i < fc->sync_count; ++i) {
        const mf_sync_rec_t *r = &fc->syncs[i];
        if (r->handle == 0u || r->size == 0ULL) {
            return 0;
        }
        for (j = 0u; j < MF_MAX_BOS; ++j) {
            if (fc->bos[j].used && fc->bos[j].handle == r->handle) {
                if (r->offset > fc->bos[j].size ||
                    r->size > (fc->bos[j].size - r->offset)) {
                    return 0;
                }
                break;
            }
            if (j == (MF_MAX_BOS - 1u)) {
                return 0;
            }
        }
    }
    return 1;
}

static int mf_check_distinct_batch(const mf_ctx_t *fc, uint32_t n,
                                   uint32_t in_span, uint32_t out_span)
{
    uint32_t i;
    uint32_t j;
    if (fc->last_batch_n != n) {
        return 0;
    }
    for (i = 0u; i < n; ++i) {
        if (fc->last_batch_handles[i] != fc->last_batch_handles[0]) {
            return 0;
        }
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
        }
    }
    return 1;
}

/* 1. §5.7 sync-run metrics: pure 3 runs + hybrid 3 runs ---------------------------------------- */

static int scenario_sync_metrics(const char *pure_path, const char *hybrid_path,
                                 uint64_t hybrid_segments)
{
    mf_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    uint32_t r;
    uint32_t model_bos;
    uint32_t ctx_bos;
    uint64_t model_bytes;
    int64_t model_host;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env pure sync");
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    MF_CHECK(model_bos == 3u && model_bytes > 0ULL, "pure model BO baseline");
    MF_CHECK(mf_ctx_create(&e, &ctx) == LITENPU_OK && ctx != NULL, "ctx pure create");
    ctx_bos = mf_active_bos(&e.fc);
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(in_buf && out_buf, "alloc pure io");
    mf_make_raw_view(&e.in_info, in_buf, &iv);
    mf_make_raw_view(&e.out_info, out_buf, &ov);
    mf_metrics_reset(&e.fc);
    for (r = 0u; r < 3u; ++r) {
        MF_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                 "pure sync run");
    }
    MF_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_destroy == 0u,
             "pure graph create once");
    MF_CHECK(e.fc.c.submit_graph == 3u && e.fc.c.submit_batch == 0u &&
             e.fc.c.wait_fence == 3u, "pure 1 submit + 1 wait per run");
    MF_CHECK(mf_check_sync_records(&e.fc, 6ULL), "pure exact range sync <=2/run");
    MF_CHECK(mf_ioctl_core_total(&e.fc.c) <= 13ULL, "pure ioctl-class total <=13");
    MF_CHECK(e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL &&
             e.fc.host_alloc_calls == 0u, "pure warm runs zero alloc");
    MF_CHECK(mf_active_bos(&e.fc) == ctx_bos && mf_pinned_bos(e.dev) == 0u,
             "pure no BO churn/pins");
    mf_print_metrics("pure_sync_3runs", &e.fc, e.dev);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    MF_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
             e.fc.c.graph_destroy_missing == 0u, "pure destroy graph once");
    MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host && mf_pinned_bos(e.dev) == 0u,
             "pure context destroy restores model state");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "pure close no leaks");
    free(in_buf);
    free(out_buf);

    MF_CHECK(mf_env_setup(&e, hybrid_path) == MF_OK, "env hybrid sync");
    model_bos = mf_active_bos(&e.fc);
    MF_CHECK(mf_ctx_create(&e, &ctx) == LITENPU_OK && ctx != NULL, "ctx hybrid create");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(in_buf && out_buf, "alloc hybrid io");
    mf_make_raw_view(&e.in_info, in_buf, &iv);
    mf_make_raw_view(&e.out_info, out_buf, &ov);
    mf_metrics_reset(&e.fc);
    for (r = 0u; r < 3u; ++r) {
        MF_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                 "hybrid sync run");
    }
    MF_CHECK(e.fc.c.graph_create == hybrid_segments &&
             e.fc.c.graph_live == hybrid_segments, "hybrid graph per segment");
    MF_CHECK(e.fc.c.submit_graph == 3u * hybrid_segments &&
             e.fc.c.wait_fence == 3u * hybrid_segments &&
             e.fc.c.submit_batch == 0u,
             "hybrid 3 submit + 3 wait per run");
    MF_CHECK(mf_check_sync_records(&e.fc, 18ULL), "hybrid exact range sync <=6/run");
    MF_CHECK(mf_ioctl_core_total(&e.fc.c) <= 39ULL, "hybrid ioctl-class total <=39");
    MF_CHECK(e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL,
             "hybrid runs no BO alloc");
    mf_print_metrics("hybrid_sync_3runs", &e.fc, e.dev);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    MF_CHECK(e.fc.c.graph_destroy == hybrid_segments &&
             e.fc.c.graph_live == 0u && mf_active_bos(&e.fc) == model_bos &&
             mf_pinned_bos(e.dev) == 0u, "hybrid destroy restores model state");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u, "hybrid close no leaks");
    free(in_buf);
    free(out_buf);
    return MF_OK;
}

/* 2. 3-item pure kernel batch cold/warm + post-grow sync run -------------------------------- */

static int scenario_batch3_metrics(const char *pure_path)
{
    mf_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    uint8_t *in_buf[3];
    uint8_t *out_buf[3];
    uint8_t *exp = NULL;
    uint32_t b;
    uint32_t j;
    uint32_t model_bos;
    uint64_t model_bytes;
    int64_t model_host;
    int64_t host_live_before_batch;
    uint64_t grown_bytes;
    uint32_t active_before;
    litenpu_tensor_view_t siv, sov;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env batch3");
    mf_env_enable_transform(&e);
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    MF_CHECK(mf_sess_create(&e, &sess) == LITENPU_OK && sess != NULL, "sess batch3 create");
    active_before = mf_active_bos(&e.fc);
    host_live_before_batch = e.fc.host_live;
    MF_CHECK(active_before == model_bos + 3u, "workspace 3 root BOs");
    exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(exp != NULL, "alloc exp");
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        MF_CHECK(in_buf[b] && out_buf[b], "alloc batch3 io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 37u + j * 11u + 5u) & 0xFFu);
        }
        mf_make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        mf_make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }

    /* Cold run: one-time workspace slice grow (3 roots replaced in place). */
    mf_metrics_reset(&e.fc);
    MF_CHECK(litenpu_session_run_batch(sess, items, 3u,
                                       LITENPU_BATCH_FLAG_GROUP_WAIT, NULL) == LITENPU_OK,
             "batch3 cold run");
    MF_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u &&
             e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 3u &&
             e.fc.c.batch_max_items == 3u && e.fc.c.submit_graph == 0u &&
             e.fc.c.wait_fence == 1u, "batch3 cold one graph/submit_batch/group wait");
    MF_CHECK(mf_check_sync_records(&e.fc, 6ULL), "batch3 cold exact range sync <=6");
    MF_CHECK(mf_ioctl_core_total(&e.fc.c) <= 9ULL && mf_ioctl_core_total(&e.fc.c) == 9ULL,
             "batch3 cold core ioctl <=9");
    MF_CHECK(e.fc.c.mem_alloc == (uint64_t)(active_before - model_bos) &&
             e.fc.c.mem_free == (uint64_t)(active_before - model_bos),
             "batch3 cold one-time workspace root grow");
    MF_CHECK(mf_active_bos(&e.fc) == active_before, "batch3 no extra BO metadata");
    MF_CHECK(e.fc.host_alloc_calls == 0u && e.fc.host_live == host_live_before_batch,
             "batch3 cold pure host alloc 0");
    grown_bytes = e.fc.bo_bytes_live;
    MF_CHECK(grown_bytes > model_bytes && mf_pinned_bos(e.dev) == 0u,
             "batch3 cold grown workspace/no pins");
    MF_CHECK(mf_check_distinct_batch(&e.fc, 3u, e.in_info.byte_size, e.out_info.byte_size),
             "batch3 distinct per-item bindings");
    for (b = 0u; b < 3u; ++b) {
        mf_expected_transform(in_buf[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        MF_CHECK(memcmp(out_buf[b], exp, e.out_info.byte_size) == 0,
                 "batch3 cold 0-ULP");
    }
    mf_print_metrics("batch3_cold", &e.fc, e.dev);

    /* Warm run: zero heap/BO alloc, same graph handle, one submit/wait. */
    mf_metrics_reset(&e.fc);
    for (b = 0u; b < 3u; ++b) {
        memset(out_buf[b], 0xEE, e.out_info.byte_size);
    }
    MF_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
             "batch3 warm run");
    MF_CHECK(e.fc.c.graph_create == 0u && e.fc.c.submit_batch == 1u &&
             e.fc.c.batch_items_total == 3u && e.fc.c.batch_max_items == 3u &&
             e.fc.c.submit_graph == 0u && e.fc.c.wait_fence == 1u,
             "batch3 warm one submit_batch/group wait");
    MF_CHECK(mf_check_sync_records(&e.fc, 6ULL), "batch3 warm exact range sync <=6");
    MF_CHECK(mf_ioctl_core_total(&e.fc.c) <= 9ULL, "batch3 warm core ioctl <=9");
    MF_CHECK(e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL &&
             e.fc.bo_bytes_live == grown_bytes &&
             mf_active_bos(&e.fc) == active_before,
             "batch3 warm BO alloc 0/count bounded");
    MF_CHECK(e.fc.host_alloc_calls == 0u && e.fc.host_free_calls == 0u &&
             e.fc.host_live == host_live_before_batch, "batch3 warm heap alloc 0");
    MF_CHECK(mf_pinned_bos(e.dev) == 0u, "batch3 warm no pins");
    for (b = 0u; b < 3u; ++b) {
        mf_expected_transform(in_buf[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        MF_CHECK(memcmp(out_buf[b], exp, e.out_info.byte_size) == 0,
                 "batch3 warm 0-ULP");
    }
    mf_print_metrics("batch3_warm", &e.fc, e.dev);

    /* Post-grow single sync run uses rebuilt binding table with grown roots. */
    mf_metrics_reset(&e.fc);
    memset(out_buf[0], 0xAA, e.out_info.byte_size);
    siv = iv[0];
    sov = ov[0];
    MF_CHECK(litenpu_session_run(sess, &siv, 1u, &sov, 1u, NULL) == LITENPU_OK,
             "post-grow single sync run");
    MF_CHECK(e.fc.c.graph_create == 0u && e.fc.c.submit_graph == 1u &&
             e.fc.c.submit_batch == 0u && e.fc.c.wait_fence == 1u,
             "post-grow sync reuses graph and submits once");
    MF_CHECK(mf_check_sync_records(&e.fc, 2ULL), "post-grow sync exact range sync <=2");
    MF_CHECK(e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL &&
             e.fc.bo_bytes_live == grown_bytes, "post-grow sync no BO churn");
    mf_expected_transform(in_buf[0], e.in_info.byte_size, exp, e.out_info.byte_size);
    MF_CHECK(memcmp(out_buf[0], exp, e.out_info.byte_size) == 0, "post-grow sync 0-ULP");
    mf_print_metrics("post_grow_sync", &e.fc, e.dev);

    litenpu_session_destroy(sess);
    sess = NULL;
    MF_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_destroy_missing == 0u &&
             mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host &&
             mf_pinned_bos(e.dev) == 0u,
             "batch3 session destroy restores model BO/host state exactly");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "batch3 close no leaks");
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    free(exp);
    return MF_OK;
}

/* 3. 4-context BO residency + batch root count bound ----------------------------------------- */

static int scenario_bo_residency(const char *pure_path)
{
    mf_env_t e;
    litenpu_context_t *ctx[4] = { NULL, NULL, NULL, NULL };
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    uint8_t *in_buf[3];
    uint8_t *out_buf[3];
    uint8_t *exp = NULL;
    uint32_t model_bos;
    uint64_t model_bytes;
    int64_t model_host;
    uint32_t workspace_bos;
    uint32_t i;
    uint32_t b;
    uint64_t grown_ctx0_bytes;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env residency");
    mf_env_enable_transform(&e);
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    MF_CHECK(model_bos == 3u, "residency model BO count 3");
    workspace_bos = 0u;
    for (i = 0u; i < 4u; ++i) {
        uint32_t before = mf_active_bos(&e.fc);
        MF_CHECK(mf_ctx_create(&e, &ctx[i]) == LITENPU_OK && ctx[i] != NULL,
                 "residency ctx create");
        if (i == 0u) {
            workspace_bos = mf_active_bos(&e.fc) - before;
            MF_CHECK(workspace_bos > 0u && workspace_bos <= 3u,
                     "residency workspace BO roots <=3");
        }
        MF_CHECK(mf_active_bos(&e.fc) == before + workspace_bos,
                 "residency model BO shared delta0");
    }
    MF_CHECK(mf_active_bos(&e.fc) == model_bos + 4u * workspace_bos,
             "residency 4 contexts active BOs bounded");

    exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(exp != NULL, "alloc residency exp");
    for (b = 0u; b < 3u; ++b) {
        uint32_t j;
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        MF_CHECK(in_buf[b] && out_buf[b], "alloc residency io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 23u + j * 7u + 9u) & 0xFFu);
        }
        mf_make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        mf_make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    mf_metrics_reset(&e.fc);
    MF_CHECK(litenpu_context_run_batch(ctx[0], items, 3u, 0u, NULL) == LITENPU_OK,
             "residency ctx0 batch run");
    MF_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
             e.fc.c.batch_items_total == 3u && e.fc.c.wait_fence == 1u,
             "residency ctx0 batch counts");
    grown_ctx0_bytes = e.fc.bo_bytes_live;
    MF_CHECK(mf_active_bos(&e.fc) == model_bos + 4u * workspace_bos,
             "residency batch adds no BO metadata slots");
    MF_CHECK(grown_ctx0_bytes > model_bytes &&
             e.fc.c.mem_alloc == (uint64_t)workspace_bos &&
             e.fc.c.mem_free == (uint64_t)workspace_bos,
             "residency ctx0 workspace grow in place");
    MF_CHECK(mf_check_sync_records(&e.fc, 6ULL), "residency batch sync <=6");
    MF_CHECK(mf_pinned_bos(e.dev) == 0u, "residency batch no pins");
    for (b = 0u; b < 3u; ++b) {
        mf_expected_transform(in_buf[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        MF_CHECK(memcmp(out_buf[b], exp, e.out_info.byte_size) == 0,
                 "residency batch 0-ULP");
    }
    mf_print_metrics("residency_ctx_batch3", &e.fc, e.dev);

    for (i = 0u; i < 4u; ++i) {
        litenpu_context_destroy(ctx[i]);
        ctx[i] = NULL;
    }
    MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host &&
             e.fc.c.graph_live == 0u && e.fc.c.graph_destroy == 1u &&
             mf_pinned_bos(e.dev) == 0u,
             "residency context destroy restores model state exactly");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "residency close no leaks");
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    free(exp);
    return MF_OK;
}

/* 4. Staged batch allocation failure rollback, bounded buffers, warm 0, exact destroy ------- */

static int scenario_staged_alloc_rollback(const char *pure_path)
{
    mf_env_t e;
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    float *fin[3];
    float *fout[3];
    float *ref[3];
    size_t in_row;
    size_t out_row;
    uint32_t b;
    uint32_t r;
    uint32_t c;
    uint32_t k;
    uint32_t model_bos;
    uint64_t model_bytes;
    int64_t model_host;
    int have_ref = 0;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env staged rollback");
    mf_env_enable_transform(&e);
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    MF_CHECK(e.in_info.ndim == 2u && e.out_info.ndim == 2u, "staged 2D fixture");
    in_row = (size_t)e.in_info.shape[1];
    out_row = (size_t)e.out_info.shape[1];
    MF_CHECK(in_row > 0u && out_row > 0u, "staged row sanity");
    for (b = 0u; b < 3u; ++b) {
        fin[b] = (float *)calloc((in_row + 4u) * (size_t)e.in_info.shape[0], sizeof(float));
        fout[b] = (float *)calloc((out_row + 4u) * (size_t)e.out_info.shape[0], sizeof(float));
        ref[b] = (float *)calloc((out_row + 4u) * (size_t)e.out_info.shape[0], sizeof(float));
        MF_CHECK(fin[b] && fout[b] && ref[b], "alloc staged fp32 buffers");
        for (r = 0u; r < (size_t)e.in_info.shape[0]; ++r) {
            for (c = 0u; c < in_row; ++c) {
                fin[b][r * (in_row + 4u) + c] =
                    (float)(((int)(b * 13u + r * 7u + c * 3u) % 17) - 8) * 0.125f;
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
    }

    /*
     * Fresh session per cold failure point (1=input cache staging, 2=staging bank,
     * 3=output cache staging). Each failure must be rollback-clean with bounded
     * retained context-owned buffers; retry then succeeds, warm alloc is 0, and
     * session destroy restores model BO/host state exactly.
     */
    for (k = 1u; k <= 3u; ++k) {
        litenpu_session_t *sess = NULL;
        int64_t host_live_before_batch;
        uint64_t bo_bytes_before_batch;
        uint64_t grown_bytes;
        uint32_t active_before_batch;
        int rc;

        MF_CHECK(mf_sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
                 "sess staged rollback create");
        active_before_batch = mf_active_bos(&e.fc);
        bo_bytes_before_batch = e.fc.bo_bytes_live;
        host_live_before_batch = e.fc.host_live;
        MF_CHECK(active_before_batch == model_bos + 3u, "staged baseline BOs");
        for (b = 0u; b < 3u; ++b) {
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < out_row + 4u; ++c) {
                    fout[b][r * (out_row + 4u) + c] = -1234.5f;
                }
            }
        }

        mf_metrics_reset(&e.fc);
        e.fc.host_alloc_fail_at = e.fc.host_alloc_calls + k;
        rc = litenpu_session_run_batch(sess, items, 3u, 0u, NULL);
        e.fc.host_alloc_fail_at = 0u;
        MF_CHECK(rc == LITENPU_ERR_NO_MEM, "staged cold alloc failure NO_MEM");
        MF_CHECK(mf_active_bos(&e.fc) == active_before_batch &&
                 e.fc.bo_bytes_live == bo_bytes_before_batch &&
                 e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL,
                 "staged alloc failure no BO churn");
        MF_CHECK(e.fc.c.graph_create == 0u && e.fc.c.graph_live == 0u &&
                 mf_pinned_bos(e.dev) == 0u,
                 "staged alloc failure no graph/pin leak");
        MF_CHECK(e.fc.host_live >= host_live_before_batch &&
                 e.fc.host_live <= host_live_before_batch + 2,
                 "staged alloc failure retains bounded context-owned buffers");
        for (b = 0u; b < 3u; ++b) {
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < out_row + 4u; ++c) {
                    MF_CHECK(fout[b][r * (out_row + 4u) + c] == -1234.5f,
                             "staged alloc failure mutates no output");
                }
            }
        }

        /* Retry succeeds: workspace grows once, bounded total staging buffers. */
        mf_metrics_reset(&e.fc);
        MF_CHECK(litenpu_session_run_batch(sess, items, 3u,
                                           LITENPU_BATCH_FLAG_GROUP_WAIT, NULL) == LITENPU_OK,
                 "staged batch retry success");
        MF_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
                 e.fc.c.batch_items_total == 3u && e.fc.c.wait_fence == 1u,
                 "staged batch retry counts");
        MF_CHECK(mf_check_sync_records(&e.fc, 6ULL), "staged batch exact range sync <=6");
        MF_CHECK(mf_ioctl_core_total(&e.fc.c) <= 9ULL, "staged batch core ioctl <=9");
        MF_CHECK(e.fc.c.mem_alloc == (uint64_t)(active_before_batch - model_bos) &&
                 e.fc.c.mem_free == (uint64_t)(active_before_batch - model_bos),
                 "staged batch workspace grow once");
        MF_CHECK(e.fc.host_alloc_calls >= 1u && e.fc.host_alloc_calls <= 3u &&
                 e.fc.host_live == host_live_before_batch + 3,
                 "staged batch total bounded staging buffers ==3");
        MF_CHECK(mf_active_bos(&e.fc) == active_before_batch &&
                 mf_pinned_bos(e.dev) == 0u, "staged batch bounded BOs/no pins");
        grown_bytes = e.fc.bo_bytes_live;
        for (b = 0u; b < 3u; ++b) {
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < out_row; ++c) {
                    if (!have_ref) {
                        ref[b][r * (out_row + 4u) + c] = fout[b][r * (out_row + 4u) + c];
                    } else {
                        MF_CHECK(memcmp(&fout[b][r * (out_row + 4u) + c],
                                        &ref[b][r * (out_row + 4u) + c],
                                        sizeof(float)) == 0,
                                 "staged batch cold cross-history 0-ULP");
                    }
                }
                for (c = out_row; c < out_row + 4u; ++c) {
                    MF_CHECK(fout[b][r * (out_row + 4u) + c] == -1234.5f,
                             "staged batch output padding untouched");
                }
            }
        }
        have_ref = 1;
        if (k == 1u) {
            mf_print_metrics("staged_batch3_cold", &e.fc, e.dev);
        }

        /* Warm staged batch: zero heap/BO alloc, identical output bytes. */
        mf_metrics_reset(&e.fc);
        for (b = 0u; b < 3u; ++b) {
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < out_row + 4u; ++c) {
                    fout[b][r * (out_row + 4u) + c] = -777.0f;
                }
            }
        }
        MF_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
                 "staged batch warm run");
        MF_CHECK(e.fc.c.graph_create == 0u && e.fc.c.submit_batch == 1u &&
                 e.fc.c.batch_items_total == 3u && e.fc.c.wait_fence == 1u,
                 "staged batch warm counts");
        MF_CHECK(mf_check_sync_records(&e.fc, 6ULL), "staged batch warm sync <=6");
        MF_CHECK(e.fc.host_alloc_calls == 0u && e.fc.host_free_calls == 0u &&
                 e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL &&
                 e.fc.bo_bytes_live == grown_bytes &&
                 mf_active_bos(&e.fc) == active_before_batch,
                 "staged batch warm zero heap/BO alloc");
        for (b = 0u; b < 3u; ++b) {
            for (r = 0u; r < (size_t)e.out_info.shape[0]; ++r) {
                for (c = 0u; c < out_row; ++c) {
                    MF_CHECK(memcmp(&fout[b][r * (out_row + 4u) + c],
                                    &ref[b][r * (out_row + 4u) + c],
                                    sizeof(float)) == 0,
                             "staged batch warm 0-ULP vs cold");
                }
                for (c = out_row; c < out_row + 4u; ++c) {
                    MF_CHECK(fout[b][r * (out_row + 4u) + c] == -777.0f,
                             "staged batch warm padding untouched");
                }
            }
        }
        if (k == 1u) {
            mf_print_metrics("staged_batch3_warm", &e.fc, e.dev);
        }

        litenpu_session_destroy(sess);
        sess = NULL;
        MF_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_destroy_missing == 0u &&
                 mf_active_bos(&e.fc) == model_bos &&
                 e.fc.bo_bytes_live == model_bytes &&
                 e.fc.host_live == model_host &&
                 mf_pinned_bos(e.dev) == 0u,
                 "staged session destroy frees bank/cache/workspace exactly");
    }
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "staged close no leaks");
    for (b = 0u; b < 3u; ++b) {
        free(fin[b]);
        free(fout[b]);
        free(ref[b]);
    }
    return MF_OK;
}

/* 5. Workspace grow admission + mid-allocation rollback ------------------------------- */

static int scenario_workspace_rollback(const char *pure_path)
{
    mf_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[3];
    litenpu_tensor_view_t iv[3], ov[3];
    uint8_t *in_buf[3];
    uint8_t *out_buf[3];
    uint8_t *exp = NULL;
    uint32_t b;
    uint32_t j;
    uint32_t model_bos;
    uint64_t model_bytes;
    int64_t model_host;
    uint32_t active_before;
    uint64_t bytes_before;
    uint64_t alloc_before;
    uint64_t free_before;
    uint64_t total_saved;
    int rc;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env ws rollback");
    mf_env_enable_transform(&e);
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    MF_CHECK(mf_sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
             "sess ws rollback create");
    active_before = mf_active_bos(&e.fc);
    bytes_before = e.fc.bo_bytes_live;
    MF_CHECK(active_before == model_bos + 3u, "ws rollback baseline BOs");
    exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(exp != NULL, "alloc ws exp");
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        MF_CHECK(in_buf[b] && out_buf[b], "alloc ws io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 29u + j * 5u + 3u) & 0xFFu);
        }
        mf_make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        mf_make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }

    /* Admission failure: mem_free below grow delta. */
    total_saved = e.fc.mem_total_bytes;
    e.fc.mem_total_bytes = e.fc.bo_bytes_live + 1ULL;
    mf_metrics_reset(&e.fc);
    rc = litenpu_session_run_batch(sess, items, 3u, 0u, NULL);
    MF_CHECK(rc == LITENPU_ERR_NO_MEM, "ws grow admission NO_MEM");
    MF_CHECK(mf_active_bos(&e.fc) == active_before &&
             e.fc.bo_bytes_live == bytes_before &&
             e.fc.c.mem_alloc == 0ULL && e.fc.c.mem_free == 0ULL &&
             e.fc.c.graph_create == 0u && mf_pinned_bos(e.dev) == 0u,
             "ws grow admission rollback clean");
    e.fc.mem_total_bytes = total_saved;

    /* Session remains usable for sync 0-ULP after admission failure. */
    {
        litenpu_tensor_view_t siv = iv[0];
        litenpu_tensor_view_t sov = ov[0];
        mf_expected_transform(in_buf[0], e.in_info.byte_size, exp, e.out_info.byte_size);
        MF_CHECK(litenpu_session_run(sess, &siv, 1u, &sov, 1u, NULL) == LITENPU_OK,
                 "ws sync after admission failure");
        MF_CHECK(memcmp(out_buf[0], exp, e.out_info.byte_size) == 0,
                 "ws sync after admission failure 0-ULP");
    }

    /* Mid-allocation failure on fresh session: fail 2nd workspace BO alloc. */
    litenpu_session_destroy(sess);
    sess = NULL;
    free(exp);
    exp = NULL;
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
        in_buf[b] = NULL;
        out_buf[b] = NULL;
    }
    MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host,
             "ws rollback session destroy clean");
    MF_CHECK(mf_sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
             "sess ws rollback recreate");
    active_before = mf_active_bos(&e.fc);
    bytes_before = e.fc.bo_bytes_live;
    exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(exp != NULL, "alloc ws exp2");
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        MF_CHECK(in_buf[b] && out_buf[b], "alloc ws io2");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 31u + j * 9u + 7u) & 0xFFu);
        }
        mf_make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        mf_make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    mf_metrics_reset(&e.fc);
    alloc_before = e.fc.c.mem_alloc;
    free_before = e.fc.c.mem_free;
    e.fc.mem_alloc_fail_at = (uint32_t)(alloc_before + 2u);
    rc = litenpu_session_run_batch(sess, items, 3u, 0u, NULL);
    e.fc.mem_alloc_fail_at = 0u;
    MF_CHECK(rc == LITENPU_ERR_NO_MEM, "ws grow mid-alloc NO_MEM");
    MF_CHECK(mf_active_bos(&e.fc) == active_before &&
             e.fc.bo_bytes_live == bytes_before &&
             e.fc.c.mem_alloc == alloc_before + 2u &&
             e.fc.c.mem_free == free_before + 1u &&
             mf_pinned_bos(e.dev) == 0u,
             "ws grow mid-alloc rollback frees partial BO");
    MF_CHECK(mf_first_live_handle(&e.fc) == 0u && e.fc.c.graph_live == 0u,
             "ws grow mid-alloc no graph created");
    /* Retry succeeds and grows once; destroy restores exact state. */
    mf_metrics_reset(&e.fc);
    MF_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, NULL) == LITENPU_OK,
             "ws grow retry success");
    MF_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u &&
             e.fc.c.batch_items_total == 3u && e.fc.c.wait_fence == 1u,
             "ws grow retry counts");
    MF_CHECK(mf_active_bos(&e.fc) == active_before &&
             e.fc.c.mem_alloc == (uint64_t)(active_before - model_bos) &&
             e.fc.c.mem_free == (uint64_t)(active_before - model_bos),
             "ws grow retry grows roots in place");
    for (b = 0u; b < 3u; ++b) {
        mf_expected_transform(in_buf[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        MF_CHECK(memcmp(out_buf[b], exp, e.out_info.byte_size) == 0,
                 "ws grow retry 0-ULP");
    }
    litenpu_session_destroy(sess);
    sess = NULL;
    MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host &&
             e.fc.c.graph_live == 0u && mf_pinned_bos(e.dev) == 0u,
             "ws rollback destroy exact state");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "ws rollback close no leaks");
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    free(exp);
    return MF_OK;
}

/* 6. Session/context create partial host-alloc failure sweep ---------------------------- */

static int scenario_create_alloc_sweep(const char *pure_path)
{
    mf_env_t e;
    uint32_t model_bos;
    uint64_t model_bytes;
    int64_t model_host;
    int ok = 0;
    uint32_t k;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env create sweep");
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    for (k = 1u; k <= 32u; ++k) {
        litenpu_session_t *sess = NULL;
        int rc;
        e.fc.host_alloc_fail_at = e.fc.host_alloc_calls + k;
        rc = mf_sess_create(&e, &sess);
        e.fc.host_alloc_fail_at = 0u;
        if (rc == LITENPU_OK) {
            MF_CHECK(sess != NULL, "create sweep session nonnull");
            litenpu_session_destroy(sess);
            ok = 1;
            break;
        }
        MF_CHECK(rc == LITENPU_ERR_NO_MEM, "session create failure NO_MEM");
        MF_CHECK(sess == NULL, "session create failure output null");
        MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
                 e.fc.bo_bytes_live == model_bytes &&
                 e.fc.host_live == model_host &&
                 e.fc.c.graph_live == 0u && mf_pinned_bos(e.dev) == 0u,
                 "session create failure leak-free");
    }
    MF_CHECK(ok == 1, "session create sweep reached success");
    ok = 0;
    for (k = 1u; k <= 48u; ++k) {
        litenpu_context_cfg_t ccfg;
        litenpu_context_t *ctx = NULL;
        litenpu_load_diag_t diag;
        int rc;
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.enable_hw_baking = true;
        ccfg.timeout_ms = 1000u;
        memset(&diag, 0, sizeof(diag));
        e.fc.host_alloc_fail_at = e.fc.host_alloc_calls + k;
        rc = litenpu_model_create_context_ex(e.model, &ccfg, &ctx, &diag);
        e.fc.host_alloc_fail_at = 0u;
        if (rc == LITENPU_OK) {
            MF_CHECK(ctx != NULL, "create sweep ctx nonnull");
            litenpu_context_destroy(ctx);
            ok = 1;
            break;
        }
        MF_CHECK(rc == LITENPU_ERR_NO_MEM, "context create failure NO_MEM");
        MF_CHECK(ctx == NULL, "context create failure output null");
        if (k == 1u) {
            MF_CHECK(diag.code == LITENPU_ERR_NO_MEM &&
                     diag.cause == LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC &&
                     diag.required_bytes == 4720ULL &&
                     diag.available_bytes == 0ULL,
                     "context host-alloc failure diag preserves legacy required_bytes 4720");
        }
        MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
                 e.fc.bo_bytes_live == model_bytes &&
                 e.fc.host_live == model_host &&
                 e.fc.c.graph_live == 0u && mf_pinned_bos(e.dev) == 0u,
                 "context create failure leak-free");
    }
    MF_CHECK(ok == 1, "context create sweep reached success");
    MF_CHECK(mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host &&
             mf_pinned_bos(e.dev) == 0u, "create sweep final clean");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "create sweep close no leaks");
    return MF_OK;
}

/* 7. Optional submit_batch_ext absent: deterministic serial fallback, no BUSY ----------- */

static int scenario_no_batch_ext_fallback(const char *pure_path)
{
    mf_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_batch_item_t items[2];
    litenpu_tensor_view_t iv[2], ov[2];
    uint8_t *in_buf[2];
    uint8_t *out_buf[2];
    uint8_t *exp = NULL;
    uint32_t b;
    uint32_t j;
    uint32_t model_bos;
    uint64_t model_bytes;
    int64_t model_host;

    MF_CHECK(mf_env_setup(&e, pure_path) == MF_OK, "env no-batch-ext");
    mf_env_enable_transform(&e);
    model_bos = mf_active_bos(&e.fc);
    model_bytes = e.fc.bo_bytes_live;
    model_host = e.fc.host_live;
    g_use_no_batch_ext = 1;
    MF_CHECK(mf_sess_create(&e, &sess) == LITENPU_OK && sess != NULL,
             "sess no-batch-ext create");
    exp = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    MF_CHECK(exp != NULL, "alloc fallback exp");
    for (b = 0u; b < 2u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        MF_CHECK(in_buf[b] && out_buf[b], "alloc fallback io");
        for (j = 0u; j < e.in_info.byte_size; ++j) {
            in_buf[b][j] = (uint8_t)((b * 43u + j * 13u + 11u) & 0xFFu);
        }
        mf_make_raw_view(&e.in_info, in_buf[b], &iv[b]);
        mf_make_raw_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    mf_metrics_reset(&e.fc);
    MF_CHECK(litenpu_session_run_batch(sess, items, 2u, 0u, NULL) == LITENPU_OK,
             "no-batch-ext 2-item batch serial fallback ok");
    MF_CHECK(e.fc.c.submit_batch == 0ULL && e.fc.c.submit_graph == 2ULL &&
             e.fc.c.wait_fence == 2ULL && e.fc.c.graph_create == 1u &&
             e.fc.c.graph_live == 1u,
             "no-batch-ext serial submit_graph fallback counts");
    MF_CHECK(mf_check_sync_records(&e.fc, 4ULL), "no-batch-ext exact range sync <=2/item");
    MF_CHECK(mf_active_bos(&e.fc) == model_bos + 3u && mf_pinned_bos(e.dev) == 0u,
             "no-batch-ext workspace roots unchanged/no pins");
    for (b = 0u; b < 2u; ++b) {
        mf_expected_transform(in_buf[b], e.in_info.byte_size, exp, e.out_info.byte_size);
        MF_CHECK(memcmp(out_buf[b], exp, e.out_info.byte_size) == 0,
                 "no-batch-ext fallback 0-ULP");
    }
    mf_print_metrics("no_batch_ext_fallback", &e.fc, e.dev);
    litenpu_session_destroy(sess);
    sess = NULL;
    g_use_no_batch_ext = 0;
    MF_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_destroy_missing == 0u &&
             mf_active_bos(&e.fc) == model_bos &&
             e.fc.bo_bytes_live == model_bytes &&
             e.fc.host_live == model_host,
             "no-batch-ext destroy clean");
    mf_env_teardown(&e);
    MF_CHECK(e.fc.c.graph_live_at_close == 0u && e.fc.host_live == 0 &&
             mf_active_bos(&e.fc) == 0u && e.fc.bo_bytes_live == 0ULL,
             "no-batch-ext close clean");
    for (b = 0u; b < 2u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    free(exp);
    return MF_OK;
}

static uint64_t mf_parse_u64(const char *s)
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
    const char *hybrid_path;
    uint64_t hybrid_segments;
    int failures = 0;
    if (argc != 4) {
        fprintf(stderr, "Usage: %s <pure.pkg> <hybrid.pkg> <hybrid_segments>\n", argv[0]);
        return 2;
    }
    pure_path = argv[1];
    hybrid_path = argv[2];
    hybrid_segments = mf_parse_u64(argv[3]);
    if (hybrid_segments == 0ULL) {
        fprintf(stderr, "FAIL invalid hybrid_segments\n");
        return 2;
    }
    failures += scenario_sync_metrics(pure_path, hybrid_path, hybrid_segments);
    failures += scenario_batch3_metrics(pure_path);
    failures += scenario_bo_residency(pure_path);
    failures += scenario_staged_alloc_rollback(pure_path);
    failures += scenario_workspace_rollback(pure_path);
    failures += scenario_create_alloc_sweep(pure_path);
    failures += scenario_no_batch_ext_fallback(pure_path);
    if (failures != 0) {
        fprintf(stderr, "FAILURES %d\n", failures);
        return MF_FAIL;
    }
    printf("ALL SCENARIOS PASS\n");
    return MF_OK;
}
"""


def _compile_harness(work_dir: Path) -> Path:
    cc = _find_cc()
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

    work_dir.mkdir(parents=True, exist_ok=True)
    _HARNESS_SRC.write_text(_HARNESS_C, encoding="utf-8")
    common_srcs = sorted(com_dir.glob("*.c"))
    srcs = [_HARNESS_SRC, *common_srcs]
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
        f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include'}",
    ]

    def _compile_one(src: Path):
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        flags = list(base_flags)
        if src == _HARNESS_SRC:
            flags += ["-Wno-unused-function", "-Wno-unused-parameter"]
        else:
            flags += ["-Wno-format"]
        cmd = [
            *shlex.split(cc),
            "-std=gnu99" if src == _HARNESS_SRC else "-std=c99",
            *flags,
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        return obj, subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=180, check=False,
        )

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(srcs))) as pool:
        for src, (obj, proc) in zip(srcs, pool.map(_compile_one, srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"MF-23 runtime harness compile failed for {src.name}:\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )
            objs.append(obj)
    link_cmd = [
        *shlex.split(cc), "-fsanitize=address,undefined",
        *[str(o) for o in objs], "-pthread", "-lm", "-o", str(_HARNESS_BIN),
    ]
    link = subprocess.run(
        link_cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=180, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(
            f"MF-23 runtime harness link failed:\n{link.stdout}\n{link.stderr}"
        )
    return _HARNESS_BIN


class TestMf23RuntimeSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = _write_fixtures()
        cls.bin = _compile_harness(_WORK_DIR)
        cls.env = get_tool_env(include_vivado=False)
        cls.env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        cls.env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

    def test_01_runtime_session_metrics_rollback_leaks(self) -> None:
        argv = [
            str(self.bin),
            str(_FIXTURE_DIR / "pure.pkg.bin"),
            str(_FIXTURE_DIR / "hybrid.pkg.bin"),
            str(self.meta["hybrid_segments"]),
        ]
        proc = subprocess.run(
            argv, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=180, check=False,
        )
        (_WORK_DIR / "runtime_session_harness.log").write_text(
            proc.stdout + proc.stderr, encoding="utf-8"
        )
        for line in proc.stdout.splitlines():
            if line.startswith("METRIC "):
                print(line)
        self.assertEqual(
            proc.returncode, 0,
            f"MF-23 runtime/session harness failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ALL SCENARIOS PASS", proc.stdout)
        self.assertNotIn("FAIL", proc.stderr)
        for name in (
            "pure_sync_3runs",
            "hybrid_sync_3runs",
            "batch3_cold",
            "batch3_warm",
            "post_grow_sync",
            "residency_ctx_batch3",
            "staged_batch3_cold",
            "staged_batch3_warm",
            "no_batch_ext_fallback",
        ):
            self.assertIn(f"METRIC {name} ", proc.stdout)


if __name__ == "__main__":
    unittest.main()
