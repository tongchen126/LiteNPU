#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 7 P7-W3 kernel graph handle lifecycle/cache regression suite.

Generates deterministic v6 packages under ``build/refactor/P7/W3/fixtures``
(pure 2-step/1-segment and hybrid 3-segment HW/CPU plan), compiles a host C
harness with ASAN/UBSAN against the real ``driver/common`` sources and a fake
kernel backend (``litenpu_kernel_backend_ops_t`` + strong
``litenpu_npu_dev_match_kernel_ops`` + link-time registration), then verifies:

* pure single-segment sync/async/batch repeated runs: exactly one
  ``GRAPH_CREATE`` per runner, zero warm-run descriptor copy/validate bytes,
  matching ``GRAPH_DESTROY`` on runner/session/context destroy and zero live
  graphs before device close;
* hybrid 3-segment sync repeated runs: 3 unique creates once, no growth, all
  destroyed at teardown;
* two contexts sharing one immutable model: per-context handle ownership and
  complete cleanup on destroy;
* baked vs stream (``enable_hw_baking=false``), caller static descriptor
  buffer, alternate input/output buffers, and persistent low-level graph reuse
  across different binding tables;
* cache key invalidation on descriptor mutation (old handle released, new
  handle created once, no stale descriptor execution), stale/externally
  destroyed handles, handle-id reuse, double release, reset/init handle-aware
  negatives, device reset rejection, and close/reset lifecycle;
* async timeout/cancel, session-destroy-drain, batch error unwind, stale batch
  handle invalidation, prepare failure cleanup, partial-init host-allocation
  failure cleanup, and host-less one-shot sync no-leak path;
* kernel async-multi non-stale submit failure releases a freshly created graph
  handle exactly once and retry creates/reuses a new handle cleanly.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package, plan_schema as ps
from litenpu.driver import (
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder
from test.harness.models import build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = get_build_dir("refactor", "P7", "W3")
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_PROBE_SRC = _WORK_DIR / "kernel_graph_cache_probe.c"
_PROBE_BIN = _WORK_DIR / "kernel_graph_cache_probe"


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise AssertionError("host gcc is required for kernel graph cache probe (no silent skip)")
    return gcc


def _make_pure_model():
    rng = np.random.default_rng(2027)
    b = OnnxQDQGraphBuilder("kgc_pure", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y = b.linear(rng, h, "h1", 32, 16, act=None, use_gemm_transb=True)
    return b.finalize("X", (8, 16), y, (8, 16))


def _make_two_output_model():
    from onnx import TensorProto, helper

    rng = np.random.default_rng(3030)
    b = OnnxQDQGraphBuilder("kgc_2out", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -3)
    h0 = b.linear(rng, x, "h0", 16, 32, act="relu", use_gemm_transb=True)
    y0 = b.linear(rng, h0, "h1", 32, 16, act=None, use_gemm_transb=True)
    y1 = b.linear(rng, h0, "h2", 32, 16, act="relu", use_gemm_transb=True)
    graph = helper.make_graph(
        b.nodes,
        b.graph_name,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [8, 16])],
        [
            helper.make_tensor_value_info(y0, TensorProto.FLOAT, [8, 16]),
            helper.make_tensor_value_info(y1, TensorProto.FLOAT, [8, 16]),
        ],
        b.inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _hw_segments(parsed) -> tuple[int, int, int, int]:
    hw_layers = 0
    cpu_layers = 0
    segments = 0
    descs = 0
    cur_end: int | None = None
    for s in parsed.steps:
        if int(s.kind) == 0:
            hw_layers += 1
            off, sz = int(s.template_offset), int(s.template_size)
            if cur_end is None or off != cur_end:
                segments += 1
            cur_end = off + sz
            descs += sz // 64
        else:
            cpu_layers += 1
            cur_end = None
    return segments, descs, hw_layers, cpu_layers


def _write_fixtures() -> dict[str, int]:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = HardwareConfig(
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=0, features=HWFeature.FULL,
    )
    pure = compile_onnx_to_package(_make_pure_model(), hw_config=cfg)
    hybrid = compile_onnx_to_package(build_parametric_deconv_onnx(), hw_config=cfg)
    two_out = compile_onnx_to_package(_make_two_output_model(), hw_config=cfg)
    pure_sb = compile_onnx_to_package(
        _make_pure_model(), hw_config=cfg, binding_mode="op_set_base"
    )
    sb_relocs = tuple(pure_sb.parsed.plan.relocs)
    sb_w64_count = sum(1 for r in sb_relocs if int(r.width) == 64)
    first_w64 = next(i for i, r in enumerate(sb_relocs) if int(r.width) == 64)
    sb_delta_relocs = tuple(
        replace(r, kind=int(ps.RelocKind.BASE_PLUS_OFFSET), bo_byte_offset=0x1000)
        if i == first_w64 else r
        for i, r in enumerate(sb_relocs)
    )
    pure_sb_delta = ps.build_v6_package(
        replace(pure_sb.parsed.plan, relocs=sb_delta_relocs)
    )
    p_seg, p_descs, p_hw, p_cpu = _hw_segments(pure.parsed)
    h_seg, h_descs, h_hw, h_cpu = _hw_segments(hybrid.parsed)
    t_seg, t_descs, t_hw, t_cpu = _hw_segments(two_out.parsed)
    sb_seg, sb_descs, sb_hw, sb_cpu = _hw_segments(pure_sb.parsed)
    if p_seg != 1 or p_hw < 2 or p_cpu != 0:
        raise AssertionError(f"pure fixture shape unexpected: seg={p_seg} hw={p_hw} cpu={p_cpu}")
    if h_seg != 3 or h_cpu != 3 or h_hw != 3:
        raise AssertionError(f"hybrid fixture shape unexpected: seg={h_seg} hw={h_hw} cpu={h_cpu}")
    if t_seg != 1 or t_cpu != 0:
        raise AssertionError(f"two_out fixture shape unexpected: seg={t_seg} hw={t_hw} cpu={t_cpu}")
    if sb_seg != 1 or sb_hw < 2 or sb_cpu != 0:
        raise AssertionError(f"pure_sb fixture shape unexpected: seg={sb_seg} hw={sb_hw} cpu={sb_cpu}")
    pure_path = _FIXTURE_DIR / "pure.pkg.bin"
    hybrid_path = _FIXTURE_DIR / "hybrid.pkg.bin"
    two_out_path = _FIXTURE_DIR / "two_out.pkg.bin"
    pure_sb_path = _FIXTURE_DIR / "pure_sb.pkg.bin"
    pure_sb_delta_path = _FIXTURE_DIR / "pure_sb_delta.pkg.bin"
    pure_path.write_bytes(pure.pkg_bytes)
    hybrid_path.write_bytes(hybrid.pkg_bytes)
    two_out_path.write_bytes(two_out.pkg_bytes)
    pure_sb_path.write_bytes(pure_sb.pkg_bytes)
    pure_sb_delta_path.write_bytes(pure_sb_delta)
    return {
        "pure_descs": p_descs,
        "pure_bytes": p_descs * 64,
        "hybrid_descs": h_descs,
        "hybrid_bytes": h_descs * 64,
        "hybrid_segments": h_seg,
        "two_out_descs": t_descs,
        "two_out_bytes": t_descs * 64,
        "pure_sb_descs": sb_descs,
        "pure_sb_bytes": sb_descs * 64,
        "pure_sb_w64_relocs": sb_w64_count,
    }


_KERNEL_GRAPH_CACHE_HARNESS_C = r"""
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

#define HARNESS_MAX_BOS       2048u
#define HARNESS_MAX_GRAPHS    4096u
#define HARNESS_FEATURE_MASK  ((uint32_t)LITENPU_FEAT_FULL)
#define HARNESS_TILE_M        16u
#define HARNESS_TILE_N        16u
#define HARNESS_TILE_K        16u
#define HARNESS_SIMD_K        8u
#define HARNESS_LANES_N       8u
#define HARNESS_DMA_BYTES     16u
#define HARNESS_MEM_BYTES     (64ULL * 1024ULL * 1024ULL)
#define HARNESS_MAX_STATIC_DESC 64u

#define HARNESS_OK            0
#define HARNESS_FAIL          1

/* CRC call instrumentation: production `litenpu_runner_crc32` callers resolve
 * to this counting wrapper (the test-build copy of `litenpu_runner_kg.c` renames
 * its definition to `_real`), while the fake backend's own descriptor hashing
 * calls `_real` so only driver hot-path CRC work is counted. */
static uint64_t g_crc_calls = 0u;
extern uint32_t litenpu_runner_crc32_real(const uint8_t *data, size_t len);
uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len)
{
    g_crc_calls += 1u;
    return litenpu_runner_crc32_real(data, len);
}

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
    uint64_t graph_live_max;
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
    uint64_t submit_bindings_spaces;
    uint64_t uapi_reloc_graphs;
    uint64_t uapi_relocs_total;
    uint64_t uapi_relocs_w64;
    uint64_t uapi_relocs_bpo;
    uint64_t setbase_descs_total;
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
    lp_reloc_binding_reloc_t *relocs_copy;
    uint32_t num_descs;
    uint32_t num_relocs;
    uint32_t required_features;
    uint32_t used_space_mask;
    uint32_t desc_crc32;
} fake_graph_t;

typedef struct {
    fake_counters_t c;
    fake_bo_t bos[HARNESS_MAX_BOS];
    fake_graph_t graphs[HARNESS_MAX_GRAPHS];
    uint32_t next_bo_handle;
    uint32_t next_fence_id;
    uint64_t bo_bytes_live;
    bool closed;
    /* fault/control knobs */
    uint32_t host_alloc_calls;
    uint32_t host_alloc_fail_at;
    int submit_graph_fail_next_rc;
    int submit_batch_fail_next_rc;
    int wait_fail_next_rc;
    int poll_rc;
    uint32_t wait_timeout_remaining;
    /* latest submit observations */
    uint32_t last_submit_handle;
    uint32_t last_submit_crc;
    uint32_t last_submit_batch_handle;
    uint32_t last_submit_batch_crc;
    uint32_t last_graph_num_relocs;
    uint32_t last_graph_num_descs;
} fake_ctx_t;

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
        if (fc->host_alloc_fail_at != 0u &&
            fc->host_alloc_calls == fc->host_alloc_fail_at) {
            return NULL;
        }
    }
    if (posix_memalign(&p, align, size) != 0) {
        return NULL;
    }
    memset(p, 0, size);
    return p;
}

static void harness_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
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
    (void)bctx;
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
    out->onchip_kb = 0u;
    out->onchip_bytes = 0ULL;
    out->vram_bytes = HARNESS_MEM_BYTES;
    out->dma_phys_offset = 0ULL;
    return LITENPU_OK;
}

static uint32_t harness_token_handle(uint64_t token)
{
    return (uint32_t)(token >> 36);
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
    uint32_t h = harness_token_handle(dev_addr);
    uint32_t i;
    (void)host_ptr;
    if (fc == NULL) {
        return;
    }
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

static int harness_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
                              void *host_ptr, uint64_t size, uint32_t dir)
{
    fake_ctx_t *fc = (fake_ctx_t *)bctx;
    (void)dev_addr; (void)host_ptr; (void)size; (void)dir;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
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
    info->mem_total_bytes = HARNESS_MEM_BYTES;
    info->mem_free_bytes = (fc->bo_bytes_live <= HARNESS_MEM_BYTES)
        ? (HARNESS_MEM_BYTES - fc->bo_bytes_live) : 0ULL;
    info->onchip_total_bytes = 0ULL;
    snprintf(info->name, sizeof(info->name), "%s", "fake-kernel-cache");
    return LITENPU_OK;
}

static uint32_t fake_crc32_bytes(const uint8_t *data, size_t len)
{
    return litenpu_runner_crc32_real(data, len);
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
    if (cg->descs == NULL || cg->num_descs == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cg->num_relocs != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if ((cg->required_features & ~HARNESS_FEATURE_MASK) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cg->num_uapi_relocs > 0u && cg->uapi_relocs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cg->num_uapi_relocs == 0u && cg->uapi_relocs != NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cg->num_uapi_relocs > 0u &&
        lp_reloc_binding_validate_reloc_table(
            cg->uapi_relocs, cg->num_uapi_relocs, cg->num_descs,
            (const uint8_t *)(const void *)cg->descs,
            cg->num_descs * (uint32_t)LP_HWD_BYTES,
            LP_RELOC_BINDING_CHECK_SPACE_BINDABLE |
            LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD,
            NULL) != LP_RELOC_BINDING_OK) {
        return LITENPU_ERR_INVALID_ARG;
    }
    {
        uint32_t setbase_count = 0u;
        uint32_t w64_count = 0u;
        for (i = 0u; i < cg->num_descs; ++i) {
            uint32_t words[LP_HWD_FIELD_COUNT];
            uint32_t w15;
            uint32_t opcode;
            lp_hwd_desc_unpack((const uint8_t *)(const void *)&cg->descs[i], words);
            w15 = lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
            opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
            if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                setbase_count++;
                if (lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD) != 0u ||
                    lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD) != 0u) {
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        }
        for (i = 0u; i < cg->num_uapi_relocs; ++i) {
            const lp_reloc_binding_reloc_t *r = &cg->uapi_relocs[i];
            if (r->width != (uint8_t)LP_RELOC_WIDTH_64 ||
                r->field_offset != (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET ||
                r->flags != 0u || r->reserved != 0u ||
                r->template_index >= cg->num_descs) {
                return LITENPU_ERR_INVALID_ARG;
            }
            w64_count++;
            if (r->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
                fc->c.uapi_relocs_bpo++;
            }
        }
        if (w64_count != setbase_count) {
            return LITENPU_ERR_INVALID_ARG;
        }
        fc->c.setbase_descs_total += setbase_count;
        if (cg->num_uapi_relocs > 0u) {
            fc->c.uapi_reloc_graphs++;
        }
        fc->c.uapi_relocs_total += cg->num_uapi_relocs;
        fc->c.uapi_relocs_w64 += w64_count;
        fc->last_graph_num_relocs = cg->num_uapi_relocs;
        fc->last_graph_num_descs = cg->num_descs;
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
        if (opcode != LITENPU_DESC_OP_TILE &&
            opcode != LITENPU_DESC_OP_SET_BASE &&
            opcode != LITENPU_DESC_OP_NOP_FENCE) {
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
    if (cg->num_uapi_relocs > 0u) {
        fc->graphs[slot].relocs_copy = (lp_reloc_binding_reloc_t *)calloc(
            (size_t)cg->num_uapi_relocs, sizeof(lp_reloc_binding_reloc_t));
        if (fc->graphs[slot].relocs_copy == NULL) {
            free(fc->graphs[slot].descs_copy);
            memset(&fc->graphs[slot], 0, sizeof(fc->graphs[slot]));
            return LITENPU_ERR_NO_MEM;
        }
        memcpy(fc->graphs[slot].relocs_copy, cg->uapi_relocs,
               (size_t)cg->num_uapi_relocs * sizeof(lp_reloc_binding_reloc_t));
    }
    fc->graphs[slot].num_descs = cg->num_descs;
    fc->graphs[slot].num_relocs = cg->num_uapi_relocs;
    fc->graphs[slot].required_features = cg->required_features;
    fc->graphs[slot].used_space_mask = cg->used_space_mask;
    fc->graphs[slot].desc_crc32 = fake_crc32_bytes(
        fc->graphs[slot].descs_copy, (size_t)cg->num_descs * 64u);
    fc->c.graph_live += 1u;
    if (fc->c.graph_live > fc->c.graph_live_max) {
        fc->c.graph_live_max = fc->c.graph_live;
    }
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
            free(fc->graphs[i].relocs_copy);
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

/* Simulate external destruction (e.g. stale/invalid kernel handle id). */
static bool fake_external_destroy_one(fake_ctx_t *fc, uint32_t handle)
{
    uint32_t i;
    for (i = 0u; i < HARNESS_MAX_GRAPHS; ++i) {
        if (fc->graphs[i].used && fc->graphs[i].handle == handle) {
            free(fc->graphs[i].relocs_copy);
            free(fc->graphs[i].descs_copy);
            memset(&fc->graphs[i], 0, sizeof(fc->graphs[i]));
            if (fc->c.graph_live > 0u) {
                fc->c.graph_live -= 1u;
            }
            return true;
        }
    }
    return false;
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
    fc->c.submit_graph += 1u;
    if (bt != NULL) {
        for (sp = 0u; sp < LITENPU_NUM_BINDABLE_SPACES; ++sp) {
            if ((bt->valid_mask & (1u << sp)) != 0u) {
                fc->c.submit_bindings_spaces += 1u;
            }
        }
    }
    fc->last_submit_handle = graph_handle;
    fc->last_submit_crc = g->desc_crc32;
    memset(fence, 0, sizeof(*fence));
    fence->core_id = 0u;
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
    (void)bindings_arr; (void)flags;
    if (fc == NULL || graph_handles == NULL || fence == NULL || num_items == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (fc->submit_batch_fail_next_rc != 0) {
        int r = fc->submit_batch_fail_next_rc;
        fc->submit_batch_fail_next_rc = 0;
        return r;
    }
    for (i = 0u; i < num_items; ++i) {
        const fake_graph_t *g = fake_find_graph(fc, graph_handles[i]);
        if (g == NULL) {
            return LITENPU_ERR_NOT_FOUND;
        }
        fc->last_submit_batch_handle = graph_handles[i];
        fc->last_submit_batch_crc = g->desc_crc32;
    }
    fc->c.submit_batch += 1u;
    fc->c.batch_items_total += num_items;
    if (num_items > fc->c.batch_max_items) {
        fc->c.batch_max_items = num_items;
    }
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
    (void)fence_ptr; (void)timeout_ms;
    if (fc == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    fc->c.wait_fence += 1u;
    if (fc->wait_fail_next_rc != 0) {
        int r = fc->wait_fail_next_rc;
        fc->wait_fail_next_rc = 0;
        return r;
    }
    if (fc->wait_timeout_remaining > 0u) {
        fc->wait_timeout_remaining -= 1u;
        return LITENPU_ERR_HAL_TIMEOUT;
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
            free(fc->graphs[i].relocs_copy);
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
    "fake-npu-cache",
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
        "fake",
        fake_backend_ops_get,
        litenpu_npu_dev_match_kernel_ops
    };

/* Harness Environment Helpers ------------------------------------------------------------------ */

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

static int harness_open(fake_ctx_t *fc, litenpu_device_t **dev_out)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_cfg_init_default(&cfg);
    cfg.platform_hooks.host_alloc = harness_host_alloc;
    cfg.platform_hooks.host_free = harness_host_free;
    cfg.platform_hooks.user_ctx = fc;
    cfg.default_timeout_ms = 1000u;
    return litenpu_open_with_backend(&g_fake_ops, fc, true, &cfg, dev_out);
}

static int harness_open_no_host(fake_ctx_t *fc, litenpu_device_t **dev_out)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_cfg_init_default(&cfg);
    cfg.default_timeout_ms = 1000u;
    return litenpu_open_with_backend(&g_fake_ops, fc, true, &cfg, dev_out);
}

typedef struct {
    fake_ctx_t fc;
    litenpu_device_t *dev;
    litenpu_model_t *model;
    uint8_t *pkg;
    size_t pkg_len;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
} harness_env_t;

static int env_setup(harness_env_t *e, const char *pkg_path)
{
    litenpu_model_cfg_t mcfg;
    memset(e, 0, sizeof(*e));
    e->fc.poll_rc = LITENPU_POLL_DONE;
    e->pkg = harness_read_file(pkg_path, &e->pkg_len);
    if (e->pkg == NULL) {
        return LITENPU_ERR_IO;
    }
    if (harness_open(&e->fc, &e->dev) != LITENPU_OK) {
        free(e->pkg);
        e->pkg = NULL;
        return LITENPU_ERR_BACKEND;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = true;
    if (litenpu_model_load_buffer(e->dev, e->pkg, e->pkg_len, &mcfg, &e->model) != LITENPU_OK) {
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
        litenpu_model_destroy(e->model);
        litenpu_close(e->dev);
        free(e->pkg);
        memset(e, 0, sizeof(*e));
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

static void env_teardown(harness_env_t *e)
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

static void make_view(const litenpu_io_info_t *info, void *data, litenpu_tensor_view_t *v)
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

static int ctx_create(harness_env_t *e, bool baking, uint32_t timeout_ms,
                      litenpu_context_t **ctx_out)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.enable_hw_baking = baking;
    ccfg.timeout_ms = timeout_ms;
    return litenpu_model_create_context(e->model, &ccfg, ctx_out);
}

static int sess_create(harness_env_t *e, bool baking, uint32_t timeout_ms,
                       litenpu_session_t **sess_out)
{
    litenpu_session_cfg_t scfg;
    litenpu_session_cfg_init_default(&scfg);
    scfg.override_runner_cfg = true;
    scfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    scfg.enable_hw_baking = baking;
    scfg.timeout_ms = timeout_ms;
    scfg.thread_safe = false;
    return litenpu_session_create(e->model, &scfg, sess_out);
}

static void print_summary(const char *name, const fake_ctx_t *fc)
{
    printf("SUMMARY %s graph_create=%llu graph_destroy=%llu graph_destroy_missing=%llu "
           "graph_live=%llu graph_live_at_close=%llu desc_bytes_copied=%llu desc_validated=%llu "
           "submit_graph=%llu submit_batch=%llu batch_items_total=%llu batch_max_items=%llu "
           "wait_fence=%llu poll_fence=%llu\n",
           name,
           (unsigned long long)fc->c.graph_create,
           (unsigned long long)fc->c.graph_destroy,
           (unsigned long long)fc->c.graph_destroy_missing,
           (unsigned long long)fc->c.graph_live,
           (unsigned long long)fc->c.graph_live_at_close,
           (unsigned long long)fc->c.desc_bytes_copied,
           (unsigned long long)fc->c.desc_validated,
           (unsigned long long)fc->c.submit_graph,
           (unsigned long long)fc->c.submit_batch,
           (unsigned long long)fc->c.batch_items_total,
           (unsigned long long)fc->c.batch_max_items,
           (unsigned long long)fc->c.wait_fence,
           (unsigned long long)fc->c.poll_fence);
}

static int check_snapshot_unchanged(const fake_ctx_t *fc, uint64_t creates,
                                    uint64_t desc_bytes, uint64_t desc_validated)
{
    return (fc->c.graph_create == creates &&
            fc->c.desc_bytes_copied == desc_bytes &&
            fc->c.desc_validated == desc_validated) ? 1 : 0;
}

/* 1. Pure single-segment synchronous context runs --------------------------------------------- */

static int scenario_pure_sync(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov, iv2, ov2;
    uint8_t *in_buf = NULL, *out_buf = NULL, *in2 = NULL, *out2 = NULL;
    uint64_t r;
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env setup pure sync");
    rc = ctx_create(&e, true, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx create pure sync");
    crc_base = g_crc_calls;
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    in2 = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out2 = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf && in2 && out2, "alloc io buffers");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    make_view(&e.in_info, in2, &iv2);
    make_view(&e.out_info, out2, &ov2);

    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK, "pure sync run1");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u, "pure sync run1 single create");
    HARNESS_CHECK(e.fc.c.graph_destroy == 0u, "pure sync run1 no destroy");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == pure_bytes, "pure sync run1 desc bytes");
    HARNESS_CHECK(e.fc.c.desc_validated == pure_descs, "pure sync run1 desc validated");
    HARNESS_CHECK(e.fc.c.submit_graph == 1u && e.fc.c.wait_fence == 1u, "pure sync run1 submit/wait");
    HARNESS_CHECK(g_crc_calls == crc_base + 1u, "pure sync cold computes one CRC");
    for (r = 0u; r < 2u; ++r) {
        HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK, "pure sync warm run");
        HARNESS_CHECK(check_snapshot_unchanged(&e.fc, 1u, pure_bytes, pure_descs),
                      "pure sync warm run 0 new create/desc bytes");
    }
    HARNESS_CHECK(litenpu_context_run(ctx, &iv2, 1u, &ov2, 1u, NULL) == LITENPU_OK, "pure sync alternate buffers");
    HARNESS_CHECK(check_snapshot_unchanged(&e.fc, 1u, pure_bytes, pure_descs),
                  "alternate buffers reuse cached handle");
    HARNESS_CHECK(e.fc.c.submit_graph == 4u && e.fc.c.wait_fence == 4u, "pure sync submit/wait counts");
    HARNESS_CHECK(g_crc_calls == crc_base + 1u, "pure sync warm CRC calls zero");

    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_destroy_missing == 0u,
                  "pure sync destroy after context destroy");
    HARNESS_CHECK(e.fc.c.graph_live == 0u, "pure sync live 0 after context destroy");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "pure sync live 0 at close");
    print_summary("pure_sync", &e.fc);
    free(in_buf); free(out_buf); free(in2); free(out2);
    return HARNESS_OK;
}

/* 2. Pure single-segment async session runs --------------------------------------------------- */

static int scenario_pure_async(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    litenpu_async_handle_t ah;
    uint32_t r;
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env setup pure async");
    rc = sess_create(&e, true, 1000u, &sess);
    HARNESS_CHECK(rc == LITENPU_OK && sess != NULL, "session create pure async");
    crc_base = g_crc_calls;
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc async io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    for (r = 0u; r < 3u; ++r) {
        HARNESS_CHECK(litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah) == LITENPU_OK,
                      "pure async submit");
        HARNESS_CHECK(litenpu_session_wait(sess, ah, 1000u, NULL) == LITENPU_OK,
                      "pure async wait");
        if (r == 0u) {
            HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                          "pure async first create");
            HARNESS_CHECK(e.fc.c.desc_bytes_copied == pure_bytes &&
                          e.fc.c.desc_validated == pure_descs,
                          "pure async desc bytes once");
        } else {
            HARNESS_CHECK(check_snapshot_unchanged(&e.fc, 1u, pure_bytes, pure_descs),
                          "pure async warm 0 new create/desc bytes");
        }
    }
    HARNESS_CHECK(e.fc.c.submit_graph == 3u && e.fc.c.wait_fence == 3u, "pure async submit/wait counts");
    HARNESS_CHECK(g_crc_calls == crc_base + 1u, "pure async cold-only CRC then warm zero");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_destroy_missing == 0u,
                  "pure async destroy after session destroy");
    HARNESS_CHECK(e.fc.c.graph_live == 0u, "pure async live 0 after session destroy");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "pure async live 0 at close");
    print_summary("pure_async", &e.fc);
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

/* 3. Pure single-segment kernel batch runs ---------------------------------------------------- */

static int scenario_pure_batch(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv[3], ov[3];
    litenpu_batch_item_t items[3];
    uint8_t *in_buf[3] = { NULL, NULL, NULL };
    uint8_t *out_buf[3] = { NULL, NULL, NULL };
    litenpu_run_stats_t stats;
    uint32_t b;
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env setup pure batch");
    rc = sess_create(&e, true, 1000u, &sess);
    HARNESS_CHECK(rc == LITENPU_OK && sess != NULL, "session create pure batch");
    crc_base = g_crc_calls;
    for (b = 0u; b < 3u; ++b) {
        in_buf[b] = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
        out_buf[b] = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
        HARNESS_CHECK(in_buf[b] && out_buf[b], "alloc batch io");
        make_view(&e.in_info, in_buf[b], &iv[b]);
        make_view(&e.out_info, out_buf[b], &ov[b]);
        memset(&items[b], 0, sizeof(items[b]));
        items[b].inputs = &iv[b];
        items[b].num_in = 1u;
        items[b].outputs = &ov[b];
        items[b].num_out = 1u;
    }
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, &stats) == LITENPU_OK,
                  "pure batch run1");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "pure batch 1 create across 3 items");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == pure_bytes &&
                  e.fc.c.desc_validated == pure_descs,
                  "pure batch desc bytes once");
    HARNESS_CHECK(e.fc.c.submit_batch == 1u && e.fc.c.batch_items_total == 3u &&
                  e.fc.c.batch_max_items == 3u, "pure batch submit_batch shape");
    HARNESS_CHECK(e.fc.c.wait_fence == 1u, "pure batch wait count");
    HARNESS_CHECK(litenpu_session_run_batch(sess, items, 3u, 0u, &stats) == LITENPU_OK,
                  "pure batch run2");
    HARNESS_CHECK(check_snapshot_unchanged(&e.fc, 1u, pure_bytes, pure_descs),
                  "pure batch run2 0 new create");
    HARNESS_CHECK(e.fc.c.submit_batch == 2u && e.fc.c.batch_items_total == 6u &&
                  e.fc.c.batch_max_items == 3u && e.fc.c.wait_fence == 2u,
                  "pure batch run2 submit/wait counts");
    HARNESS_CHECK(g_crc_calls == crc_base + 1u, "pure batch CRC once across items/runs");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_destroy_missing == 0u &&
                  e.fc.c.graph_live == 0u, "pure batch destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "pure batch live 0 at close");
    print_summary("pure_batch", &e.fc);
    for (b = 0u; b < 3u; ++b) {
        free(in_buf[b]);
        free(out_buf[b]);
    }
    return HARNESS_OK;
}

/* 4. Hybrid multi-segment synchronous runs ---------------------------------------------------- */

static int scenario_hybrid_sync(const char *hybrid_path, uint64_t hybrid_bytes,
                                uint64_t hybrid_descs, uint64_t hybrid_segments)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    uint32_t r;
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, hybrid_path) == LITENPU_OK, "env setup hybrid");
    rc = ctx_create(&e, true, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx create hybrid");
    crc_base = g_crc_calls;
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc hybrid io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK, "hybrid run1");
    HARNESS_CHECK(e.fc.c.graph_create == hybrid_segments && e.fc.c.graph_live == hybrid_segments,
                  "hybrid run1 creates per segment");
    HARNESS_CHECK(e.fc.c.graph_destroy == 0u, "hybrid run1 no destroy");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == hybrid_bytes &&
                  e.fc.c.desc_validated == hybrid_descs,
                  "hybrid run1 desc bytes");
    HARNESS_CHECK(e.fc.c.submit_graph == hybrid_segments && e.fc.c.wait_fence == hybrid_segments,
                  "hybrid run1 submit/wait per segment");
    HARNESS_CHECK(g_crc_calls == crc_base + hybrid_segments,
                  "hybrid cold computes one CRC per segment");
    for (r = 0u; r < 2u; ++r) {
        HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                      "hybrid warm run");
        HARNESS_CHECK(check_snapshot_unchanged(&e.fc, hybrid_segments, hybrid_bytes, hybrid_descs),
                      "hybrid warm 0 new creates/desc bytes");
        HARNESS_CHECK(e.fc.c.submit_graph == (uint64_t)(r + 2u) * hybrid_segments &&
                      e.fc.c.wait_fence == (uint64_t)(r + 2u) * hybrid_segments,
                      "hybrid warm submit/wait");
    }
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(g_crc_calls == crc_base + hybrid_segments,
                  "hybrid warm CRC calls zero");
    HARNESS_CHECK(e.fc.c.graph_destroy == hybrid_segments &&
                  e.fc.c.graph_destroy_missing == 0u &&
                  e.fc.c.graph_live == 0u, "hybrid destroy all segments");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "hybrid live 0 at close");
    print_summary("hybrid_sync", &e.fc);
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

/* 5. Two contexts sharing one model ----------------------------------------------------------- */

static int scenario_two_contexts(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_context_t *ctx0 = NULL, *ctx1 = NULL;
    litenpu_tensor_view_t iv0, ov0, iv1, ov1;
    uint8_t *in0 = NULL, *out0 = NULL, *in1 = NULL, *out1 = NULL;
    uint32_t r;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env setup two contexts");
    in0 = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out0 = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    in1 = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out1 = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in0 && out0 && in1 && out1, "alloc two ctx io");
    make_view(&e.in_info, in0, &iv0);
    make_view(&e.out_info, out0, &ov0);
    make_view(&e.in_info, in1, &iv1);
    make_view(&e.out_info, out1, &ov1);
    rc = ctx_create(&e, true, 1000u, &ctx0);
    HARNESS_CHECK(rc == LITENPU_OK && ctx0 != NULL, "ctx0 create");
    rc = ctx_create(&e, true, 1000u, &ctx1);
    HARNESS_CHECK(rc == LITENPU_OK && ctx1 != NULL, "ctx1 create");
    for (r = 0u; r < 2u; ++r) {
        HARNESS_CHECK(litenpu_context_run(ctx0, &iv0, 1u, &ov0, 1u, NULL) == LITENPU_OK,
                      "ctx0 run");
        HARNESS_CHECK(litenpu_context_run(ctx1, &iv1, 1u, &ov1, 1u, NULL) == LITENPU_OK,
                      "ctx1 run");
    }
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 2u,
                  "two contexts own distinct handles");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == 2u * pure_bytes &&
                  e.fc.c.desc_validated == 2u * pure_descs,
                  "two contexts desc bytes each");
    litenpu_context_destroy(ctx0);
    ctx0 = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 1u,
                  "first context destroy releases own handle");
    litenpu_context_destroy(ctx1);
    ctx1 = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u, "second context destroy releases rest");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "two contexts live 0 at close");
    print_summary("two_contexts", &e.fc);
    free(in0); free(out0); free(in1); free(out1);
    return HARNESS_OK;
}

/* 6. Baked vs stream, static descriptor buffer, persistent bindings --------------------------- */

static int scenario_no_bake(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    uint32_t r;
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env setup no_bake");
    rc = ctx_create(&e, false, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx create no_bake");
    crc_base = g_crc_calls;
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc no_bake io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    for (r = 0u; r < 3u; ++r) {
        HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                      "no_bake run");
    }
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "stream reloc reuses cached handle");
    HARNESS_CHECK(e.fc.c.desc_bytes_copied == pure_bytes &&
                  e.fc.c.desc_validated == pure_descs,
                  "stream desc bytes once");
    HARNESS_CHECK(g_crc_calls == crc_base + 1u,
                  "stream no-bake CRC once when binding generation unchanged");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u,
                  "no_bake destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "no_bake live 0 at close");
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

static int scenario_static_desc_and_mutation(const char *pure_path,
                                             uint64_t pure_bytes, uint64_t pure_descs)
{
    fake_ctx_t fc;
    litenpu_device_t *dev = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_io_info_t in_info, out_info;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    static litenpu_hw_tile_desc_t descs[HARNESS_MAX_STATIC_DESC] __attribute__((aligned(64)));
    uint8_t *desc_bytes = (uint8_t *)descs;
    uint32_t warm_handle = 0u, warm_crc = 0u;
    uint32_t run;
    int rc;

    memset(&fc, 0, sizeof(fc));
    fc.poll_rc = LITENPU_POLL_DONE;
    pkg = harness_read_file(pure_path, &pkg_len);
    HARNESS_CHECK(pkg != NULL, "read pure pkg static");
    HARNESS_CHECK(harness_open(&fc, &dev) == LITENPU_OK, "open fake static");
    memset(descs, 0, sizeof(descs));
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rcfg.static_desc_buf = descs;
    rcfg.static_desc_cap = HARNESS_MAX_STATIC_DESC;
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL, "runner create static desc");
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    HARNESS_CHECK(litenpu_runner_get_input_info(runner, 0u, &in_info) == LITENPU_OK &&
                  litenpu_runner_get_output_info(runner, 0u, &out_info) == LITENPU_OK,
                  "runner static IO info");
    in_buf = (uint8_t *)calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc static runner io");
    for (run = 0u; run < 2u; ++run) {
        HARNESS_CHECK(litenpu_runner_run(runner, in_buf, in_info.byte_size,
                                         out_buf, out_info.byte_size, NULL) == LITENPU_OK,
                      "static runner warm run");
    }
    HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_live == 1u &&
                  fc.c.desc_bytes_copied == pure_bytes &&
                  fc.c.desc_validated == pure_descs, "static runner cached handle");
    warm_handle = fc.last_submit_handle;
    warm_crc = fc.last_submit_crc;
    HARNESS_CHECK(warm_handle != 0u, "static runner warm handle");

    /* Mutate a byte of the caller's baked descriptor segment: key must miss, old
     * handle must be released, new handle created once, and submitted copy must
     * reflect the new descriptor bytes (no stale descriptor execution). */
    desc_bytes[0] ^= 0x01u;
    HARNESS_CHECK(litenpu_runner_run(runner, in_buf, in_info.byte_size,
                                     out_buf, out_info.byte_size, NULL) == LITENPU_OK,
                  "static runner mutated run");
    HARNESS_CHECK(fc.c.graph_create == 2u && fc.c.graph_destroy == 1u &&
                  fc.c.graph_destroy_missing == 0u && fc.c.graph_live == 1u,
                  "descriptor mutation releases old and creates new once");
    HARNESS_CHECK(fc.last_submit_crc != warm_crc, "mutated descriptor bytes submitted");
    {
        const fake_graph_t *g = fake_find_graph(&fc, fc.last_submit_handle);
        HARNESS_CHECK(g != NULL && g->descs_copy != NULL && g->descs_copy[0] == desc_bytes[0],
                      "new kernel graph holds mutated copy");
    }
    for (run = 0u; run < 2u; ++run) {
        HARNESS_CHECK(litenpu_runner_run(runner, in_buf, in_info.byte_size,
                                         out_buf, out_info.byte_size, NULL) == LITENPU_OK,
                      "static runner post-mutation warm");
    }
    HARNESS_CHECK(fc.c.graph_create == 2u && fc.c.desc_bytes_copied == 2u * pure_bytes,
                  "post-mutation repeated runs reuse new handle");
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(fc.c.graph_destroy == 2u && fc.c.graph_live == 0u,
                  "static runner destroy releases all");
    litenpu_close(dev);
    dev = NULL;
    HARNESS_CHECK(fc.c.graph_live_at_close == 0u, "static runner live 0 at close");
    print_summary("static_desc_mutation", &fc);
    free(in_buf); free(out_buf); free(pkg);
    return HARNESS_OK;
}

/* 6b. Multi-output/views: cached handle independent of per-call output views ------------------ */

static int scenario_multi_output_views(const char *two_out_path,
                                       uint64_t two_out_bytes, uint64_t two_out_descs)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov0, ov1;
    uint8_t *in_buf = NULL, *out0 = NULL, *out1 = NULL;
    litenpu_io_info_t o0_info, o1_info;
    uint32_t r;
    int rc;

    HARNESS_CHECK(env_setup(&e, two_out_path) == LITENPU_OK, "env setup multi output");
    memset(&o0_info, 0, sizeof(o0_info));
    memset(&o1_info, 0, sizeof(o1_info));
    HARNESS_CHECK(litenpu_model_get_output_info(e.model, 0u, &o0_info) == LITENPU_OK &&
                  litenpu_model_get_output_info(e.model, 1u, &o1_info) == LITENPU_OK,
                  "multi output info");
    rc = ctx_create(&e, true, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx multi output");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out0 = (uint8_t *)calloc(1u, o0_info.byte_size ? o0_info.byte_size : 1u);
    out1 = (uint8_t *)calloc(1u, o1_info.byte_size ? o1_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out0 && out1, "alloc multi output io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&o0_info, out0, &ov0);
    make_view(&o1_info, out1, &ov1);
    for (r = 0u; r < 2u; ++r) {
        litenpu_tensor_view_t outs[2];
        outs[0] = ov0;
        outs[1] = ov1;
        HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, outs, 2u, NULL) == LITENPU_OK,
                      "multi output run");
    }
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u &&
                  e.fc.c.desc_bytes_copied == two_out_bytes &&
                  e.fc.c.desc_validated == two_out_descs,
                  "multi output single cached handle");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u, "multi output destroy cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "multi output live 0 close");
    free(in_buf); free(out0); free(out1);
    return HARNESS_OK;
}

static void make_tile_desc(litenpu_hw_tile_desc_t *d)
{
    memset(d, 0, sizeof(*d));
    d->flags = litenpu_pack_flags_word(false, true, false,
                                       (uint8_t)LITENPU_HW_OP_GEMM,
                                       (uint8_t)LITENPU_DTYPE_INT8,
                                       (uint8_t)LITENPU_DTYPE_INT8,
                                       0u, (uint8_t)LITENPU_DTYPE_INT8,
                                       false, false, false, false);
    d->in_base = 0u;
    d->weight_base = 0u;
    d->epi_base = 0u;
    d->out_base = 0u;
    d->in_row_stride = 64u;
    d->out_row_stride = 64u;
    d->k_len = 16u;
    d->addr_space_cfg = litenpu_pack_addr_space_cfg(3u, 1u, 5u, 4u, 6u, 6u,
                                                    0u, 0u,
                                                    (uint8_t)LITENPU_DESC_OP_TILE);
}

static int scenario_persistent_bindings(void)
{
    fake_ctx_t fc;
    litenpu_device_t *dev = NULL;
    litenpu_hw_tile_desc_t desc[3];
    litenpu_cmd_graph_t g;
    litenpu_binding_table_t bt1, bt2;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    uint32_t h1 = 0u, h2 = 0u;
    uint32_t i;
    int rc;

    memset(&fc, 0, sizeof(fc));
    fc.poll_rc = LITENPU_POLL_DONE;
    HARNESS_CHECK(harness_open(&fc, &dev) == LITENPU_OK, "open persistent");
    for (i = 0u; i < 3u; ++i) {
        make_tile_desc(&desc[i]);
    }
    memset(&g, 0, sizeof(g));
    HARNESS_CHECK(litenpu_cmd_graph_init(&g, desc, 3u, NULL, 0u) == LITENPU_OK,
                  "cmd_graph_init zero handle");
    g.num_descs = 3u;
    g.used_space_mask = (1u << (uint32_t)LITENPU_SPACE_INPUT) |
                        (1u << (uint32_t)LITENPU_SPACE_WEIGHTS);
    g.finalized = true;
    HARNESS_CHECK(litenpu_sched_ensure_kernel_graph(dev, &g, &h1) == LITENPU_OK && h1 != 0u,
                  "ensure persistent first");
    HARNESS_CHECK(litenpu_sched_ensure_kernel_graph(dev, &g, &h2) == LITENPU_OK && h2 == h1,
                  "ensure persistent second same handle");
    HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_live == 1u, "persistent single create");
    litenpu_binding_init(&bt1);
    (void)litenpu_binding_set_addr(&bt1, (uint8_t)LITENPU_SPACE_INPUT, 0x1111000ULL);
    (void)litenpu_binding_set_addr(&bt1, (uint8_t)LITENPU_SPACE_WEIGHTS, 0x2222000ULL);
    litenpu_binding_init(&bt2);
    (void)litenpu_binding_set_addr(&bt2, (uint8_t)LITENPU_SPACE_INPUT, 0x3333000ULL);
    (void)litenpu_binding_set_addr(&bt2, (uint8_t)LITENPU_SPACE_WEIGHTS, 0x4444000ULL);
    litenpu_submit_opts_init_default(&opts);
    rc = litenpu_submit_graph(dev, &g, &bt1, &opts, &fence);
    HARNESS_CHECK(rc == LITENPU_OK && litenpu_wait(dev, fence, 1000u) == LITENPU_OK,
                  "persistent submit binding A");
    rc = litenpu_submit_graph(dev, &g, &bt2, &opts, &fence);
    HARNESS_CHECK(rc == LITENPU_OK && litenpu_wait(dev, fence, 1000u) == LITENPU_OK,
                  "persistent submit binding B");
    HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_live == 1u &&
                  fc.c.submit_graph == 2u && fc.c.wait_fence == 2u &&
                  fc.c.submit_bindings_spaces == 4u,
                  "persistent handle reused across binding tables");
    HARNESS_CHECK(litenpu_sched_kernel_graph_release(dev, &g) == LITENPU_OK &&
                  g.kernel_graph_handle == 0u, "release persistent graph");
    HARNESS_CHECK(fc.c.graph_destroy == 1u && fc.c.graph_live == 0u, "persistent released once");
    HARNESS_CHECK(litenpu_sched_kernel_graph_release(dev, &g) == LITENPU_OK &&
                  fc.c.graph_destroy == 1u, "double release no-op");
    litenpu_close(dev);
    dev = NULL;
    HARNESS_CHECK(fc.c.graph_live_at_close == 0u, "persistent live 0 close");
    return HARNESS_OK;
}

/* 7. Handle-aware cmd_graph lifecycle negatives ------------------------------------------------ */

static int scenario_cmd_graph_negative(void)
{
    fake_ctx_t fc;
    litenpu_device_t *dev = NULL;
    litenpu_hw_tile_desc_t desc[3];
    litenpu_cmd_graph_t g;
    litenpu_bo_t *desc_bo = NULL;
    uint32_t h = 0u;
    uint32_t dummy = 0u;
    uint32_t i;

    memset(&fc, 0, sizeof(fc));
    fc.poll_rc = LITENPU_POLL_DONE;
    HARNESS_CHECK(harness_open(&fc, &dev) == LITENPU_OK, "open cmd negative");
    for (i = 0u; i < 3u; ++i) {
        make_tile_desc(&desc[i]);
    }
    HARNESS_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 4096ULL, &desc_bo) == LITENPU_OK &&
                  desc_bo != NULL && desc_bo->host_ptr != NULL, "alloc desc bo");
    memset(&g, 0, sizeof(g));
    HARNESS_CHECK(litenpu_cmd_graph_init(&g, desc, 3u, NULL, 0u) == LITENPU_OK,
                  "init zero handle");
    HARNESS_CHECK(g.kernel_graph_handle == 0u, "fresh init handle zero");
    g.num_descs = 3u;
    g.finalized = true;
    HARNESS_CHECK(litenpu_sched_ensure_kernel_graph(dev, &g, &h) == LITENPU_OK && h != 0u,
                  "ensure for negative init");
    HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_live == 1u, "cmd negative create1");

    HARNESS_CHECK(litenpu_cmd_graph_init(&g, desc, 3u, NULL, 0u) == LITENPU_ERR_BUSY,
                  "init nonzero handle BUSY");
    HARNESS_CHECK(g.kernel_graph_handle == h && g.num_descs == 3u && g.finalized,
                  "init BUSY did not clear/modify handle/graph");
    HARNESS_CHECK(litenpu_cmd_graph_init_bo(&g, desc_bo, NULL, 0u) == LITENPU_ERR_BUSY,
                  "init_bo nonzero handle BUSY");
    HARNESS_CHECK(g.kernel_graph_handle == h && g.num_descs == 3u && g.finalized,
                  "init_bo BUSY unchanged");
    g.uapi_relocs = (const lp_reloc_binding_reloc_t *)(const void *)desc;
    g.num_uapi_relocs = 1u;
    litenpu_cmd_graph_reset(&g);
    HARNESS_CHECK(g.kernel_graph_handle == h && g.num_descs == 0u && !g.finalized &&
                  g.uapi_relocs == NULL && g.num_uapi_relocs == 0u,
                  "reset preserves non-zero handle, clears descriptor state and uapi_relocs");
    HARNESS_CHECK(litenpu_cmd_graph_init(&g, desc, 3u, NULL, 0u) == LITENPU_ERR_BUSY,
                  "init after reset still BUSY");
    HARNESS_CHECK(litenpu_sched_kernel_graph_release(NULL, &g) == LITENPU_ERR_NULL_PTR &&
                  litenpu_sched_kernel_graph_release(dev, NULL) == LITENPU_ERR_NULL_PTR &&
                  litenpu_sched_kernel_graph_release_handle(NULL, &dummy) == LITENPU_ERR_NULL_PTR &&
                  litenpu_sched_kernel_graph_release_handle(dev, NULL) == LITENPU_ERR_NULL_PTR,
                  "release NULL_PTR args");
    HARNESS_CHECK(litenpu_sched_kernel_graph_release(dev, &g) == LITENPU_OK &&
                  g.kernel_graph_handle == 0u, "release clears handle");
    HARNESS_CHECK(fc.c.graph_destroy == 1u && fc.c.graph_live == 0u &&
                  fc.c.graph_destroy_missing == 0u, "release destroys once");
    HARNESS_CHECK(litenpu_sched_kernel_graph_release(dev, &g) == LITENPU_OK &&
                  fc.c.graph_destroy == 1u && fc.c.graph_destroy_missing == 0u,
                  "double release no-op");

    /* Fresh zero-handle callers retain existing behavior after reset/init/init_bo. */
    litenpu_cmd_graph_reset(&g);
    HARNESS_CHECK(g.kernel_graph_handle == 0u, "reset zero handle stays zero");
    HARNESS_CHECK(litenpu_cmd_graph_init(&g, desc, 3u, NULL, 0u) == LITENPU_OK,
                  "re-init after release OK");
    HARNESS_CHECK(litenpu_cmd_graph_init_bo(&g, desc_bo, NULL, 0u) == LITENPU_OK &&
                  g.desc_bo == desc_bo, "init_bo after release OK");
    HARNESS_CHECK(litenpu_bo_free(dev, desc_bo) == LITENPU_OK, "free desc bo");
    litenpu_close(dev);
    dev = NULL;
    HARNESS_CHECK(fc.c.graph_live_at_close == 0u, "cmd negative live 0 close");
    return HARNESS_OK;
}

/* 8. Stale handle / handle-id reuse / invalid submit recovery ---------------------------------- */

static int scenario_stale_sync_and_id_reuse(const char *pure_path)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    uint32_t stale_handle;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env stale sync");
    rc = ctx_create(&e, true, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx stale sync");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc stale io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "stale warm run");
    stale_handle = fake_first_live_handle(&e.fc);
    HARNESS_CHECK(stale_handle != 0u && e.fc.c.graph_create == 1u, "stale handle exists");
    HARNESS_CHECK(fake_external_destroy_one(&e.fc, stale_handle),
                  "external destroy simulate stale handle");
    HARNESS_CHECK(e.fc.c.graph_live == 0u, "stale external live 0");

    rc = litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_NOT_FOUND, "stale submit returns NOT_FOUND");
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_destroy_missing == 1u,
                  "stale handle invalidated/released deterministically");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 0u,
                  "no new handle on failed stale submit");

    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "run after stale recovery");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u &&
                  e.fc.c.graph_destroy == 1u, "new handle created once after stale recovery");

    /* INVALID_ARG from submit also clears/releases cached handle deterministically. */
    e.fc.submit_graph_fail_next_rc = LITENPU_ERR_INVALID_ARG;
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_ERR_INVALID_ARG,
                  "INVALID_ARG submit propagated");
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u,
                  "INVALID_ARG releases cached handle");
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "run after INVALID_ARG recovery");
    HARNESS_CHECK(e.fc.c.graph_create == 3u && e.fc.c.graph_live == 1u,
                  "recreated once after INVALID_ARG");

    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 3u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 1u, "stale sync teardown cleanup");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "stale sync live 0 close");
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

static int scenario_stale_async(const char *pure_path)
{
    harness_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv, ov;
    litenpu_async_handle_t ah;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    uint32_t stale_handle;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env stale async");
    rc = sess_create(&e, true, 1000u, &sess);
    HARNESS_CHECK(rc == LITENPU_OK && sess != NULL, "sess stale async");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc stale async io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    HARNESS_CHECK(litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah) == LITENPU_OK &&
                  litenpu_session_wait(sess, ah, 1000u, NULL) == LITENPU_OK,
                  "stale async warm");
    stale_handle = fake_first_live_handle(&e.fc);
    HARNESS_CHECK(stale_handle != 0u && e.fc.c.graph_create == 1u, "stale async handle");
    HARNESS_CHECK(fake_external_destroy_one(&e.fc, stale_handle), "external destroy async handle");
    rc = litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah);
    HARNESS_CHECK(rc == LITENPU_ERR_NOT_FOUND, "async stale submit NOT_FOUND");
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 1u, "async stale invalidated");
    HARNESS_CHECK(litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah) == LITENPU_OK &&
                  litenpu_session_wait(sess, ah, 1000u, NULL) == LITENPU_OK,
                  "async after stale recovery");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u,
                  "async recreated once");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u,
                  "async stale teardown");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "async stale live 0 close");
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

/* 8b. Kernel async-multi non-stale submit failure releases fresh handle ---------------------- */

static int scenario_async_multi_submit_failure(const char *pure_path)
{
    harness_env_t e;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK,
                  "env async multi submit failure");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf != NULL && out_buf != NULL, "alloc async multi fail io");
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    memset(&req, 0, sizeof(req));
    rin.data = in_buf;
    rin.byte_size = e.in_info.byte_size;
    rout.data = out_buf;
    rout.byte_size = e.out_info.byte_size;
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rc = litenpu_runner_create(e.dev, e.pkg, e.pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL,
                  "async multi fail runner create");

    /* Fresh prepare creates a new kernel graph handle; non-stale backend
     * submit failure must destroy that handle before the slot is cleared. */
    e.fc.submit_graph_fail_next_rc = LITENPU_ERR_BACKEND;
    rc = litenpu_runner_submit_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
    HARNESS_CHECK(rc == LITENPU_ERR_BACKEND, "async multi backend failure rc");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_destroy == 1u &&
                  e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "async multi backend failure releases fresh handle");

    /* Retry creates exactly one new handle and completes. */
    memset(&req, 0, sizeof(req));
    rc = litenpu_runner_submit_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
    HARNESS_CHECK(rc == LITENPU_OK && req.active,
                  "async multi retry submit");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u &&
                  e.fc.c.submit_graph == 1u,
                  "async multi retry handle count");
    HARNESS_CHECK(litenpu_runner_wait_async(runner, &req, NULL) == LITENPU_OK,
                  "async multi retry wait");
    HARNESS_CHECK(e.fc.c.graph_live == 1u && e.fc.c.graph_destroy == 1u,
                  "async multi retry handle retained");

    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "async multi failure runner destroy clean");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u,
                  "async multi failure live 0 close");
    free(in_buf);
    free(out_buf);
    return HARNESS_OK;
}

/* 8c. Stale shared-handle drop + prepared retry must not leak keyless handle --------------- */

static int scenario_stale_prepared_retry(const char *pure_path)
{
    harness_env_t e;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req0, req1, req2, req3;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK,
                  "env stale prepared retry");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf != NULL && out_buf != NULL,
                  "alloc stale prepared retry io");
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    rin.data = in_buf;
    rin.byte_size = e.in_info.byte_size;
    rout.data = out_buf;
    rout.byte_size = e.out_info.byte_size;
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rc = litenpu_runner_create(e.dev, e.pkg, e.pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL,
                  "stale prepared retry runner create");
    HARNESS_CHECK(litenpu_runner_ensure_arena_slots(runner, 2u) == 2u,
                  "stale prepared retry arena grow to 2");

    /* Prepare slot 1 first: creates the shared prepared graph handle H1 while
     * slot 0 stays idle so a failing slot-0 submit can exercise stale drop. */
    memset(&req1, 0, sizeof(req1));
    rc = litenpu_runner_prepare_async(runner, 1u, &rin, 1u, &rout, 1u,
                                      0u, &req1);
    HARNESS_CHECK(rc == LITENPU_OK && req1.active &&
                  req1.prepared_graph != NULL,
                  "stale prepared retry prepare slot1");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "stale prepared retry shared handle created");

    /* Slot-0 submit fails stale NOT_FOUND: scheduler destroys H1 and clears the
     * slot graph handle; runner drops the prepared entry + graph refs (including
     * prepared slot 1) without a double graph destroy. */
    e.fc.submit_graph_fail_next_rc = LITENPU_ERR_NOT_FOUND;
    memset(&req0, 0, sizeof(req0));
    rc = litenpu_runner_submit_async(runner, 0u, &rin, 1u, &rout, 1u,
                                     0u, &req0);
    HARNESS_CHECK(rc == LITENPU_ERR_NOT_FOUND,
                  "stale prepared retry slot0 NOT_FOUND");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_destroy == 1u &&
                  e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "stale prepared retry shared handle destroyed once");

    /* Submit the still-prepared slot-1 graph directly: handle 0 is recreated as
     * H2 and commit_prepared takes the keyless prepared-slot fallback path. */
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    opts.flags = (uint32_t)LITENPU_SUBMIT_FLAG_KEEP_BASES;
    memset(&fence, 0, sizeof(fence));
    rc = litenpu_submit_graph(e.dev, req1.prepared_graph,
                              &req1.prepared_bindings, &opts, &fence);
    HARNESS_CHECK(rc == LITENPU_OK, "stale prepared retry direct slot1 submit");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u &&
                  e.fc.c.submit_graph == 1u,
                  "stale prepared retry slot1 recreated handle H2");
    litenpu_runner_kernel_graph_commit_prepared(runner, req1.prepared_graph);
    HARNESS_CHECK(litenpu_runner_finish_async(runner, &req1, 0ULL, 0ULL,
                                              NULL) == LITENPU_OK,
                  "stale prepared retry finish slot1");

    /* Next prepare must preserve/destroy keyless H2 (no memzero leak). */
    memset(&req2, 0, sizeof(req2));
    rc = litenpu_runner_prepare_async(runner, 0u, &rin, 1u, &rout, 1u,
                                      0u, &req2);
    HARNESS_CHECK(rc == LITENPU_OK && req2.active,
                  "stale prepared retry next prepare");
    HARNESS_CHECK(e.fc.c.graph_create == 3u && e.fc.c.graph_live == 2u &&
                  e.fc.c.graph_destroy == 1u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "stale prepared retry keyless handle retained");
    litenpu_runner_abort_prepared_async(runner);

    /* Warm prepare reuses the keyed handle with zero new graph creates. */
    memset(&req3, 0, sizeof(req3));
    rc = litenpu_runner_prepare_async(runner, 0u, &rin, 1u, &rout, 1u,
                                      0u, &req3);
    HARNESS_CHECK(rc == LITENPU_OK && req3.active,
                  "stale prepared retry warm prepare");
    HARNESS_CHECK(e.fc.c.graph_create == 3u && e.fc.c.graph_live == 2u &&
                  e.fc.c.graph_destroy == 1u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "stale prepared retry warm graph_create=0 preserved");
    litenpu_runner_abort_prepared_async(runner);

    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(e.fc.c.graph_create == 3u && e.fc.c.graph_destroy == 3u &&
                  e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u,
                  "stale prepared retry destroy releases all handles");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u,
                  "stale prepared retry live 0 close");
    free(in_buf);
    free(out_buf);
    return HARNESS_OK;
}

/* 9. Async timeout/cancel and destroy-drain ---------------------------------------------------- */

static int scenario_async_timeout_cancel(const char *pure_path)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv, ov;
    litenpu_async_handle_t ah;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env async timeout");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc timeout io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);

    rc = ctx_create(&e, true, 10u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx timeout");
    HARNESS_CHECK(litenpu_context_run_async(ctx, &iv, 1u, &ov, 1u, &ah) == LITENPU_OK,
                  "ctx async submit for timeout");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u, "timeout create1");
    e.fc.wait_timeout_remaining = 1u;
    e.fc.poll_rc = LITENPU_POLL_PENDING;
    rc = litenpu_context_wait(ctx, ah, 10u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "context wait timeout retains request");
    HARNESS_CHECK(e.fc.c.graph_live == 1u && e.fc.c.graph_destroy == 0u,
                  "timeout keeps cached handle live");
    e.fc.poll_rc = LITENPU_POLL_DONE;
    HARNESS_CHECK(litenpu_context_wait(ctx, ah, 1000u, NULL) == LITENPU_OK,
                  "retry wait succeeds");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "timeout retry reuses cached handle");
    HARNESS_CHECK(litenpu_context_run_async(ctx, &iv, 1u, &ov, 1u, &ah) == LITENPU_OK,
                  "ctx async submit for cancel");
    rc = litenpu_context_cancel(ctx, ah);
    HARNESS_CHECK(rc == LITENPU_ERR_BUSY, "kernel async cancel not-queued BUSY");
    HARNESS_CHECK(litenpu_context_wait(ctx, ah, 1000u, NULL) == LITENPU_OK,
                  "wait after cancel BUSY succeeds");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "cancel attempt keeps single cached handle");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u,
                  "timeout/cancel context destroy releases handle once");

    /* Session destroy while async active drains and releases once. */
    rc = sess_create(&e, true, 1000u, &sess);
    HARNESS_CHECK(rc == LITENPU_OK && sess != NULL, "sess destroy-drain");
    HARNESS_CHECK(litenpu_session_run_async(sess, &iv, 1u, &ov, 1u, &ah) == LITENPU_OK,
                  "sess async active submit");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u,
                  "second context/runner create new handle");
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u, "destroy-drain releases active handle");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "timeout live 0 close");
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

/* 10. Batch error unwind and stale batch handle invalidation ---------------------------------- */

static int scenario_batch_errors(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_session_t *sess = NULL;
    litenpu_tensor_view_t iv, ov;
    litenpu_batch_item_t item;
    litenpu_async_handle_t ah;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    uint32_t stale_handle;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env batch errors");
    rc = sess_create(&e, true, 1000u, &sess);
    HARNESS_CHECK(rc == LITENPU_OK && sess != NULL, "sess batch errors");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc batch errors io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    memset(&item, 0, sizeof(item));
    item.inputs = &iv;
    item.num_in = 1u;
    item.outputs = &ov;
    item.num_out = 1u;

    /* Submit error (backend) unwinds slots, keeps valid cached handle, no leak. */
    e.fc.submit_batch_fail_next_rc = LITENPU_ERR_BACKEND;
    rc = litenpu_session_run_batch(sess, &item, 1u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_BACKEND, "batch submit backend error propagated");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u &&
                  e.fc.c.graph_destroy == 0u, "batch error retains valid handle");
    HARNESS_CHECK(litenpu_session_run_batch(sess, &item, 1u, 0u, NULL) == LITENPU_OK,
                  "batch retry after backend error");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.submit_batch == 1u,
                  "batch retry reuses handle");

    /* Stale batch handle: NOT_FOUND invalidates cache handle deterministically,
     * then next batch run creates a new handle once and succeeds. */
    stale_handle = fake_first_live_handle(&e.fc);
    HARNESS_CHECK(stale_handle != 0u, "batch stale handle exists");
    e.fc.submit_batch_fail_next_rc = LITENPU_ERR_NOT_FOUND;
    rc = litenpu_session_run_batch(sess, &item, 1u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_NOT_FOUND, "batch stale NOT_FOUND propagated");
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u, "batch stale invalidates cached handle");
    HARNESS_CHECK(litenpu_session_run_batch(sess, &item, 1u, 0u, NULL) == LITENPU_OK,
                  "batch after stale invalidation succeeds");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u &&
                  e.fc.c.desc_bytes_copied == 2u * pure_bytes &&
                  e.fc.c.desc_validated == 2u * pure_descs,
                  "batch stale recovery creates once with full desc copy");

    /* Wait error unwinds slots; cached handle remains live until destroy drain. */
    e.fc.wait_fail_next_rc = LITENPU_ERR_HAL_TIMEOUT;
    rc = litenpu_session_run_batch(sess, &item, 1u, 0u, NULL);
    HARNESS_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "batch wait error propagated");
    HARNESS_CHECK(e.fc.c.graph_create == 2u && e.fc.c.graph_live == 1u &&
                  e.fc.c.graph_destroy == 1u, "batch wait error retains handle");

    /* Session destroy releases final handle exactly once. */
    litenpu_session_destroy(sess);
    sess = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 2u && e.fc.c.graph_live == 0u &&
                  e.fc.c.graph_destroy_missing == 0u, "batch teardown cleanup");
    (void)ah;
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "batch live 0 close");
    free(in_buf); free(out_buf);
    return HARNESS_OK;
}

/* 11. Failure/partial-init cleanup paths ------------------------------------------------------- */

static int scenario_prepare_failure_and_partial_init(const char *pure_path)
{
    harness_env_t e;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    litenpu_io_info_t in_info, out_info;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    uint32_t sweep_creates = 0u;
    uint32_t offset;
    bool saw_fail = false;
    bool saw_success = false;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env prepare failure");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc prepare fail io");
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    rin.data = in_buf;
    rin.byte_size = e.in_info.byte_size;
    rout.data = out_buf;
    rout.byte_size = e.out_info.byte_size;

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rc = litenpu_runner_create(e.dev, e.pkg, e.pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL, "runner create prepare failure");
    HARNESS_CHECK(litenpu_runner_batch_capacity(runner) == 4u,
                  "pure-hw runner create attaches dedicated batch state");
    HARNESS_CHECK(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, NULL) == LITENPU_OK,
                  "runner warm before prepare failure");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u, "warm handle before failure");
    rin.byte_size = e.in_info.byte_size + 1u;
    memset(&req, 0, sizeof(req));
    rc = litenpu_runner_prepare_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
    HARNESS_CHECK(rc != LITENPU_OK, "prepare_async invalid input rejected");
    rin.byte_size = e.in_info.byte_size;
    HARNESS_CHECK(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, NULL) == LITENPU_OK,
                  "runner usable after prepare failure");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "prepare failure preserves cached handle");
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u,
                  "runner destroy after failure releases once");
    litenpu_model_destroy(e.model);
    e.model = NULL;
    free(in_buf); free(out_buf);
    in_buf = NULL; out_buf = NULL;

    /* Partial-init host-allocation failure sweep: every failed runner_create must
     * leave no runner and no leaked graph handles (ASAN leak checker also active). */
    sweep_creates = e.fc.c.graph_create;
    for (offset = 1u; offset <= 128u; ++offset) {
        uint32_t before = e.fc.host_alloc_calls;
        uint32_t fail_at = before + offset;
        litenpu_runner_cfg_init_default(&rcfg);
        rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        rcfg.timeout_ms = 1000u;
        e.fc.host_alloc_fail_at = fail_at;
        rc = litenpu_runner_create(e.dev, e.pkg, e.pkg_len, &rcfg, &runner);
        if (rc == LITENPU_OK && runner != NULL) {
            e.fc.host_alloc_fail_at = 0u;
            saw_success = true;
            HARNESS_CHECK(litenpu_runner_get_input_info(runner, 0u, &in_info) == LITENPU_OK &&
                          litenpu_runner_get_output_info(runner, 0u, &out_info) == LITENPU_OK,
                          "partial-init success runner info");
            litenpu_runner_destroy(runner);
            runner = NULL;
            break;
        }
        saw_fail = true;
        HARNESS_CHECK(runner == NULL, "failed runner_create returns NULL");
        HARNESS_CHECK(e.fc.c.graph_live == 0u && e.fc.c.graph_create == sweep_creates,
                      "failed partial init creates no graph handles");
        e.fc.host_alloc_fail_at = 0u;
    }
    HARNESS_CHECK(saw_fail && saw_success, "partial-init sweep hit failures then success");

    e.fc.host_alloc_fail_at = 0u;
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "prepare failure live 0 close");
    return HARNESS_OK;
}

/* 12. Device reset rejection + no-cache one-shot public executor path ------------------------- */

static int scenario_reset_and_no_cache(const char *pure_path, uint64_t pure_bytes, uint64_t pure_descs)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    fake_ctx_t fc;
    litenpu_device_t *dev = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_io_info_t in_info, out_info;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    static uint8_t arena[16384] __attribute__((aligned(64)));
    static litenpu_hw_tile_desc_t descs[HARNESS_MAX_STATIC_DESC] __attribute__((aligned(64)));
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, pure_path) == LITENPU_OK, "env reset scenario");
    rc = ctx_create(&e, true, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx reset");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf && out_buf, "alloc reset io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "reset warm run");
    HARNESS_CHECK(litenpu_device_reset(e.dev) == LITENPU_ERR_UNSUPPORTED_OP,
                  "kernel-path device reset rejected unsupported");
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "run after rejected reset");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u, "reset keeps cached handle");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u, "reset teardown");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "reset live 0 close");
    free(in_buf); free(out_buf);

    /* Host-less (static profile) kernel path: no cache allocated -> public sync
     * executor behaves one-shot (create+destroy per run), zero handle leak. */
    memset(&fc, 0, sizeof(fc));
    fc.poll_rc = LITENPU_POLL_DONE;
    pkg = harness_read_file(pure_path, &pkg_len);
    HARNESS_CHECK(pkg != NULL, "read pure pkg no-cache");
    HARNESS_CHECK(harness_open_no_host(&fc, &dev) == LITENPU_OK, "open no-host fake");
    memset(descs, 0, sizeof(descs));
    memset(arena, 0, sizeof(arena));
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rcfg.static_arena_buf = arena;
    rcfg.static_arena_bytes = sizeof(arena);
    rcfg.static_desc_buf = descs;
    rcfg.static_desc_cap = HARNESS_MAX_STATIC_DESC;
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL, "runner create no-host");
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    HARNESS_CHECK(litenpu_runner_get_input_info(runner, 0u, &in_info) == LITENPU_OK &&
                  litenpu_runner_get_output_info(runner, 0u, &out_info) == LITENPU_OK,
                  "no-host runner info");
    {
        uint8_t *nb_in = (uint8_t *)calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
        uint8_t *nb_out = (uint8_t *)calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
        crc_base = g_crc_calls;
        HARNESS_CHECK(nb_in && nb_out, "alloc no-host io");
        HARNESS_CHECK(litenpu_runner_run(runner, nb_in, in_info.byte_size,
                                         nb_out, out_info.byte_size, NULL) == LITENPU_OK,
                      "no-host run1");
        HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_destroy == 1u &&
                      fc.c.graph_live == 0u && fc.c.desc_bytes_copied == pure_bytes &&
                      fc.c.desc_validated == pure_descs,
                      "no-cache one-shot run1 create+destroy no leak");
        HARNESS_CHECK(litenpu_runner_run(runner, nb_in, in_info.byte_size,
                                         nb_out, out_info.byte_size, NULL) == LITENPU_OK,
                      "no-host run2");
        HARNESS_CHECK(fc.c.graph_create == 2u && fc.c.graph_destroy == 2u &&
                      fc.c.graph_live == 0u, "no-cache one-shot run2");
        HARNESS_CHECK(g_crc_calls == crc_base,
                      "no kernel cache path skips all descriptor CRC work");
        free(nb_in);
        free(nb_out);
    }
    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(fc.c.graph_destroy == 2u && fc.c.graph_live == 0u, "no-cache runner destroy no extra");
    litenpu_close(dev);
    dev = NULL;
    HARNESS_CHECK(fc.c.graph_live_at_close == 0u, "no-host live 0 close");
    free(pkg);
    return HARNESS_OK;
}

/* 13. Direct-BO width-64 binding override signature invalidation + CRC cache ------------------- */

static int scenario_direct_binding_crc(const char *pkg_path)
{
    harness_env_t e;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_io_copy_stats_t ios;
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *in_bo2 = NULL;
    litenpu_bo_t *out_bo = NULL;
    uint32_t crc1 = 0u;
    uint32_t handle1 = 0u;
    uint64_t crc_base;
    int rc;

    HARNESS_CHECK(env_setup(&e, pkg_path) == LITENPU_OK, "env setup direct binding");
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rc = litenpu_runner_create(e.dev, e.pkg, e.pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL, "runner create direct binding");
    HARNESS_CHECK(litenpu_bo_alloc(e.dev, LITENPU_BO_INPUT,
                                   (uint64_t)e.in_info.byte_size, &in_bo) == LITENPU_OK &&
                  in_bo != NULL, "alloc direct in bo");
    HARNESS_CHECK(litenpu_bo_alloc(e.dev, LITENPU_BO_INPUT,
                                   (uint64_t)e.in_info.byte_size, &in_bo2) == LITENPU_OK &&
                  in_bo2 != NULL, "alloc direct in bo2");
    HARNESS_CHECK(litenpu_bo_alloc(e.dev, LITENPU_BO_OUTPUT,
                                   (uint64_t)e.out_info.byte_size, &out_bo) == LITENPU_OK &&
                  out_bo != NULL, "alloc direct out bo");
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    rin.byte_size = e.in_info.byte_size;
    rout.byte_size = e.out_info.byte_size;
    rout.bo_opt = out_bo;
    rout.data = out_bo->host_ptr;

    crc_base = g_crc_calls;
    rin.bo_opt = in_bo;
    rin.data = in_bo->host_ptr;
    rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, NULL);
    HARNESS_CHECK(rc == LITENPU_OK, "direct run1");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "direct run1 one create");
    HARNESS_CHECK(g_crc_calls == crc_base + 1u, "direct run1 one CRC");
    HARNESS_CHECK(litenpu_runner_get_io_copy_stats(runner, &ios) == LITENPU_OK &&
                  ios.direct_input_binding_count == 1u &&
                  ios.direct_output_binding_count == 1u,
                  "direct overrides actually active");
    crc1 = e.fc.last_submit_crc;
    handle1 = e.fc.last_submit_handle;
    HARNESS_CHECK(crc1 != 0u && handle1 != 0u, "direct run1 crc/handle captured");

    HARNESS_CHECK(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, NULL) == LITENPU_OK,
                  "direct run2 warm same BOs");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && g_crc_calls == crc_base + 1u,
                  "direct warm same bindings reuses graph and CRC");

    /* Switching the direct input BO changes the binding signature, so the key
     * CRC is recomputed (g_crc_calls +1); however P7.S1 canonicalizes templates
     * before CRC and forwards address-free OP_SET_BASE descriptors + canonical
     * width64 relocs, so the canonical descriptor CRC/key is unchanged and the
     * cached kernel graph handle is reused without a graph recreate. */
    rin.bo_opt = in_bo2;
    rin.data = in_bo2->host_ptr;
    HARNESS_CHECK(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, NULL) == LITENPU_OK,
                  "direct run3 changed in BO");
    HARNESS_CHECK(g_crc_calls == crc_base + 2u,
                  "direct run3 recomputes CRC for changed binding generation");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_destroy == 0u &&
                  e.fc.c.graph_live == 1u &&
                  e.fc.last_submit_handle == handle1 &&
                  e.fc.last_submit_crc == crc1,
                  "direct run3 reuses canonical cached handle and CRC");

    HARNESS_CHECK(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, NULL) == LITENPU_OK,
                  "direct run4 warm new BO");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && g_crc_calls == crc_base + 2u,
                  "direct run4 reuses graph and cached CRC");

    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u,
                  "direct binding teardown releases handle");
    HARNESS_CHECK(litenpu_bo_free(e.dev, in_bo) == LITENPU_OK &&
                  litenpu_bo_free(e.dev, in_bo2) == LITENPU_OK &&
                  litenpu_bo_free(e.dev, out_bo) == LITENPU_OK,
                  "free direct BOs");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "direct binding live 0 close");
    return HARNESS_OK;
}

/* 14. Kernel-mode producer canonical UAPI reloc contract ----------------------- */

static int scenario_op_set_base_uapi_relocs(const char *name,
                                            const char *pkg_path,
                                            uint64_t expected_descs,
                                            uint64_t expected_w64,
                                            uint8_t expect_bpo)
{
    harness_env_t e;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_buf = NULL;
    uint8_t *out_buf = NULL;
    uint32_t h;
    const fake_graph_t *g;
    uint32_t setbase_count = 0u;
    uint32_t matched = 0u;
    uint32_t bpo_count = 0u;
    uint32_t i;
    int rc;

    HARNESS_CHECK(env_setup(&e, pkg_path) == LITENPU_OK, "env setup op_set_base relocs");
    rc = ctx_create(&e, true, 1000u, &ctx);
    HARNESS_CHECK(rc == LITENPU_OK && ctx != NULL, "ctx op_set_base relocs");
    in_buf = (uint8_t *)calloc(1u, e.in_info.byte_size ? e.in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, e.out_info.byte_size ? e.out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf != NULL && out_buf != NULL, "alloc op_set_base io");
    make_view(&e.in_info, in_buf, &iv);
    make_view(&e.out_info, out_buf, &ov);
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "op_set_base relocs run1");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "op_set_base relocs graph create");
    HARNESS_CHECK(e.fc.last_graph_num_descs == expected_descs,
                  "op_set_base relocs descriptor count");
    HARNESS_CHECK(expected_w64 > 0u &&
                  e.fc.last_graph_num_relocs == expected_w64 &&
                  e.fc.c.uapi_reloc_graphs == 1u &&
                  e.fc.c.uapi_relocs_total == expected_w64 &&
                  e.fc.c.uapi_relocs_w64 == expected_w64,
                  "op_set_base relocs populated");
    if (expect_bpo != 0u) {
        HARNESS_CHECK(e.fc.c.uapi_relocs_bpo >= 1u, "op_set_base delta kind preserved");
    } else {
        HARNESS_CHECK(e.fc.c.uapi_relocs_bpo == 0u, "op_set_base abs kind");
    }
    h = fake_first_live_handle(&e.fc);
    g = (h != 0u) ? fake_find_graph(&e.fc, h) : NULL;
    HARNESS_CHECK(g != NULL && g->num_relocs == expected_w64 &&
                  g->relocs_copy != NULL, "op_set_base graph relocs copy");
    for (i = 0u; i < g->num_descs; ++i) {
        uint32_t words[LP_HWD_FIELD_COUNT];
        uint32_t w15;
        uint32_t opcode;
        uint32_t space;
        uint32_t j;
        int found = 0;

        lp_hwd_desc_unpack((const uint8_t *)(const void *)&g->descs_copy[i * 64u], words);
        w15 = lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
        opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            continue;
        }
        setbase_count++;
        HARNESS_CHECK(lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD) == 0u &&
                      lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD) == 0u,
                      "op_set_base descriptor payload zero");
        space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
        for (j = 0u; j < g->num_relocs; ++j) {
            const lp_reloc_binding_reloc_t *r = &g->relocs_copy[j];
            if (r->template_index != i) {
                continue;
            }
            found++;
            matched++;
            HARNESS_CHECK(r->width == (uint8_t)LP_RELOC_WIDTH_64 &&
                          r->field_offset ==
                              (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET &&
                          r->space_id == (uint8_t)space &&
                          r->flags == 0u && r->reserved == 0u,
                          "op_set_base canonical reloc fields");
            if (r->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
                bpo_count++;
                HARNESS_CHECK(r->offset == 0x1000ULL, "op_set_base delta offset");
            } else {
                HARNESS_CHECK(r->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE &&
                              r->offset == 0ULL, "op_set_base abs offset");
            }
        }
        HARNESS_CHECK(found == 1, "op_set_base one reloc per set_base descriptor");
    }
    HARNESS_CHECK(setbase_count == expected_w64 && matched == expected_w64,
                  "op_set_base relocs cover every set_base descriptor");
    if (expect_bpo != 0u) {
        HARNESS_CHECK(bpo_count >= 1u, "op_set_base delta reloc count");
    } else {
        HARNESS_CHECK(bpo_count == 0u, "op_set_base no delta reloc count");
    }
    /* Warm run reuses the cached graph/reloc table and stays accepted. */
    HARNESS_CHECK(litenpu_context_run(ctx, &iv, 1u, &ov, 1u, NULL) == LITENPU_OK,
                  "op_set_base relocs run2");
    HARNESS_CHECK(e.fc.c.graph_create == 1u && e.fc.c.graph_live == 1u,
                  "op_set_base relocs warm reuse");
    print_summary(name, &e.fc);
    litenpu_context_destroy(ctx);
    ctx = NULL;
    HARNESS_CHECK(e.fc.c.graph_destroy == 1u && e.fc.c.graph_live == 0u,
                  "op_set_base relocs destroy graph");
    env_teardown(&e);
    HARNESS_CHECK(e.fc.c.graph_live_at_close == 0u, "op_set_base relocs live 0 close");
    free(in_buf);
    free(out_buf);
    return HARNESS_OK;
}

static int validate_op_set_base_graph_fields(const fake_graph_t *g,
                                                uint64_t expected_w64,
                                                uint8_t expect_bpo)
{
    uint32_t setbase_count = 0u;
    uint32_t matched = 0u;
    uint32_t bpo_count = 0u;
    uint32_t i;
    uint32_t j;

    if (g == NULL || g->num_relocs != (uint32_t)expected_w64 ||
        g->relocs_copy == NULL) {
        return 0;
    }
    for (i = 0u; i < g->num_descs; ++i) {
        uint32_t words[LP_HWD_FIELD_COUNT];
        uint32_t w15;
        uint32_t opcode;
        uint32_t space;
        uint32_t found = 0u;

        lp_hwd_desc_unpack((const uint8_t *)(const void *)&g->descs_copy[i * 64u],
                           words);
        w15 = lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
        opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            continue;
        }
        setbase_count++;
        if (lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD) != 0u ||
            lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD) != 0u) {
            return 0;
        }
        space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
        for (j = 0u; j < g->num_relocs; ++j) {
            const lp_reloc_binding_reloc_t *r = &g->relocs_copy[j];
            if (r->template_index != i) {
                continue;
            }
            found++;
            matched++;
            if (r->width != (uint8_t)LP_RELOC_WIDTH_64 ||
                r->field_offset !=
                    (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET ||
                r->space_id != (uint8_t)space ||
                r->flags != 0u || r->reserved != 0u) {
                return 0;
            }
            if (r->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
                bpo_count++;
                if (r->offset != 0x1000ULL) {
                    return 0;
                }
            } else if (r->kind != (uint8_t)LP_RELOC_KIND_ABS_BASE ||
                       r->offset != 0ULL) {
                return 0;
            }
        }
        if (found != 1u) {
            return 0;
        }
    }
    if (setbase_count != (uint32_t)expected_w64 ||
        matched != (uint32_t)expected_w64) {
        return 0;
    }
    if (expect_bpo != 0u) {
        return bpo_count >= 1u;
    }
    return bpo_count == 0u;
}

static int scenario_static_desc_op_set_base(const char *pure_sb_path,
                                             uint64_t expected_descs,
                                             uint64_t expected_w64)
{
    fake_ctx_t fc;
    litenpu_device_t *dev = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_io_info_t in_info, out_info;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint8_t *in_buf = NULL, *out_buf = NULL;
    static litenpu_hw_tile_desc_t descs[HARNESS_MAX_STATIC_DESC] __attribute__((aligned(64)));
    uint8_t *desc_bytes = (uint8_t *)descs;
    size_t expected_bytes;
    size_t i;
    uint32_t handle1 = 0u;
    uint32_t crc1 = 0u;
    const fake_graph_t *g;
    bool sentinel_ok = true;
    int rc;

    if (expected_descs == 0u || expected_descs > HARNESS_MAX_STATIC_DESC ||
        expected_w64 == 0u) {
        return HARNESS_FAIL;
    }
    expected_bytes = (size_t)expected_descs * (size_t)LP_HWD_BYTES;
    memset(&fc, 0, sizeof(fc));
    fc.poll_rc = LITENPU_POLL_DONE;
    pkg = harness_read_file(pure_sb_path, &pkg_len);
    HARNESS_CHECK(pkg != NULL, "read pure_sb pkg static exact desc");
    HARNESS_CHECK(harness_open(&fc, &dev) == LITENPU_OK,
                  "open fake static exact desc");
    memset(desc_bytes, 0xA5, sizeof(descs));
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.timeout_ms = 1000u;
    rcfg.static_desc_buf = descs;
    rcfg.static_desc_cap = (uint32_t)expected_descs;
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    HARNESS_CHECK(rc == LITENPU_OK && runner != NULL,
                  "runner create static exact desc width64");
    for (i = expected_bytes; i < sizeof(descs); ++i) {
        if (desc_bytes[i] != 0xA5u) {
            sentinel_ok = false;
            break;
        }
    }
    HARNESS_CHECK(sentinel_ok, "exact static_desc caller tail untouched at create");
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    HARNESS_CHECK(litenpu_runner_get_input_info(runner, 0u, &in_info) == LITENPU_OK &&
                  litenpu_runner_get_output_info(runner, 0u, &out_info) == LITENPU_OK,
                  "static exact desc IO info");
    in_buf = (uint8_t *)calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
    out_buf = (uint8_t *)calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
    HARNESS_CHECK(in_buf != NULL && out_buf != NULL, "alloc static exact desc io");

    HARNESS_CHECK(litenpu_runner_run(runner, in_buf, in_info.byte_size,
                                     out_buf, out_info.byte_size, NULL) == LITENPU_OK,
                  "static exact desc width64 first run");
    HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_live == 1u &&
                  fc.c.desc_bytes_copied == (uint64_t)expected_bytes &&
                  fc.c.desc_validated == expected_descs &&
                  fc.last_graph_num_descs == (uint32_t)expected_descs &&
                  fc.last_graph_num_relocs == (uint32_t)expected_w64 &&
                  fc.c.uapi_reloc_graphs == 1u &&
                  fc.c.uapi_relocs_total == expected_w64 &&
                  fc.c.uapi_relocs_w64 == expected_w64 &&
                  fc.c.uapi_relocs_bpo == 0u,
                  "static exact desc width64 graph/relocs created once");
    handle1 = fc.last_submit_handle;
    crc1 = fc.last_submit_crc;
    g = (handle1 != 0u) ? fake_find_graph(&fc, handle1) : NULL;
    HARNESS_CHECK(g != NULL &&
                  g->num_descs == (uint32_t)expected_descs &&
                  validate_op_set_base_graph_fields(g, expected_w64, 0u),
                  "static exact desc fake kernel reloc/descriptor validation");

    HARNESS_CHECK(litenpu_runner_run(runner, in_buf, in_info.byte_size,
                                     out_buf, out_info.byte_size, NULL) == LITENPU_OK,
                  "static exact desc width64 warm run");
    HARNESS_CHECK(fc.c.graph_create == 1u && fc.c.graph_destroy == 0u &&
                  fc.c.graph_live == 1u &&
                  fc.c.desc_bytes_copied == (uint64_t)expected_bytes &&
                  fc.c.desc_validated == expected_descs &&
                  fc.c.uapi_reloc_graphs == 1u &&
                  fc.c.uapi_relocs_total == expected_w64 &&
                  fc.c.uapi_relocs_w64 == expected_w64 &&
                  fc.last_submit_handle == handle1 &&
                  fc.last_submit_crc == crc1,
                  "static exact desc width64 warm handle/crc reused");
    sentinel_ok = true;
    for (i = expected_bytes; i < sizeof(descs); ++i) {
        if (desc_bytes[i] != 0xA5u) {
            sentinel_ok = false;
            break;
        }
    }
    HARNESS_CHECK(sentinel_ok, "exact static_desc caller tail untouched after runs");

    litenpu_runner_destroy(runner);
    runner = NULL;
    HARNESS_CHECK(fc.c.graph_destroy == 1u && fc.c.graph_live == 0u &&
                  fc.c.graph_destroy_missing == 0u,
                  "static exact desc destroy releases graph");
    litenpu_close(dev);
    dev = NULL;
    HARNESS_CHECK(fc.c.graph_live_at_close == 0u,
                  "static exact desc live 0 at close");
    print_summary("static_desc_op_set_base", &fc);
    free(in_buf); free(out_buf); free(pkg);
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
    const char *hybrid_path;
    uint64_t pure_bytes, pure_descs, hybrid_bytes, hybrid_descs, hybrid_segments;
    int failures = 0;

    const char *two_out_path;
    uint64_t two_out_bytes, two_out_descs;
    const char *pure_sb_path;
    const char *pure_sb_delta_path;
    uint64_t pure_sb_bytes, pure_sb_descs, pure_sb_w64;

    if (argc != 16) {
        fprintf(stderr, "Usage: %s <pure.pkg> <hybrid.pkg> <two_out.pkg> "
                        "<pure_sb.pkg> <pure_sb_delta.pkg> <pure_bytes> <pure_descs> "
                        "<hybrid_bytes> <hybrid_descs> <hybrid_segments> "
                        "<two_out_bytes> <two_out_descs> "
                        "<pure_sb_bytes> <pure_sb_descs> <pure_sb_w64>\n", argv[0]);
        return 2;
    }
    pure_path = argv[1];
    hybrid_path = argv[2];
    two_out_path = argv[3];
    pure_sb_path = argv[4];
    pure_sb_delta_path = argv[5];
    pure_bytes = parse_u64_arg(argv[6]);
    pure_descs = parse_u64_arg(argv[7]);
    hybrid_bytes = parse_u64_arg(argv[8]);
    hybrid_descs = parse_u64_arg(argv[9]);
    hybrid_segments = parse_u64_arg(argv[10]);
    two_out_bytes = parse_u64_arg(argv[11]);
    two_out_descs = parse_u64_arg(argv[12]);
    pure_sb_bytes = parse_u64_arg(argv[13]);
    pure_sb_descs = parse_u64_arg(argv[14]);
    pure_sb_w64 = parse_u64_arg(argv[15]);
    if (pure_bytes == 0ULL || pure_descs == 0ULL || hybrid_bytes == 0ULL ||
        hybrid_descs == 0ULL || hybrid_segments == 0ULL ||
        two_out_bytes == 0ULL || two_out_descs == 0ULL ||
        pure_sb_bytes == 0ULL || pure_sb_descs == 0ULL || pure_sb_w64 == 0ULL) {
        fprintf(stderr, "FAIL invalid expected metadata args\n");
        return 2;
    }

    {
        harness_env_t *unused = NULL; (void)unused;
    }
    failures += scenario_pure_sync(pure_path, pure_bytes, pure_descs);
    failures += scenario_pure_async(pure_path, pure_bytes, pure_descs);
    failures += scenario_pure_batch(pure_path, pure_bytes, pure_descs);
    failures += scenario_hybrid_sync(hybrid_path, hybrid_bytes, hybrid_descs, hybrid_segments);
    failures += scenario_two_contexts(pure_path, pure_bytes, pure_descs);
    failures += scenario_no_bake(pure_path, pure_bytes, pure_descs);
    failures += scenario_static_desc_and_mutation(pure_path, pure_bytes, pure_descs);
    failures += scenario_multi_output_views(two_out_path, two_out_bytes, two_out_descs);
    failures += scenario_persistent_bindings();
    failures += scenario_cmd_graph_negative();
    failures += scenario_stale_sync_and_id_reuse(pure_path);
    failures += scenario_stale_async(pure_path);
    failures += scenario_async_multi_submit_failure(pure_path);
    failures += scenario_stale_prepared_retry(pure_path);
    failures += scenario_async_timeout_cancel(pure_path);
    failures += scenario_batch_errors(pure_path, pure_bytes, pure_descs);
    failures += scenario_prepare_failure_and_partial_init(pure_path);
    failures += scenario_reset_and_no_cache(pure_path, pure_bytes, pure_descs);
    failures += scenario_direct_binding_crc(pure_sb_path);
    failures += scenario_op_set_base_uapi_relocs(
        "op_set_base_relocs", pure_sb_path, pure_sb_descs, pure_sb_w64, 0u);
    failures += scenario_op_set_base_uapi_relocs(
        "op_set_base_relocs_delta", pure_sb_delta_path, pure_sb_descs,
        pure_sb_w64, 1u);
    failures += scenario_static_desc_op_set_base(
        pure_sb_path, pure_sb_descs, pure_sb_w64);
    if (failures != 0) {
        fprintf(stderr, "FAILURES %d\n", failures);
        return HARNESS_FAIL;
    }
    litenpu_runner_destroy(NULL);
    litenpu_context_destroy(NULL);
    litenpu_session_destroy(NULL);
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
    _PROBE_SRC.write_text(_KERNEL_GRAPH_CACHE_HARNESS_C, encoding="utf-8")
    # Instrument the sole CRC definition in a test-build copy so every production
    # caller (executor + runner split modules) resolves through the probe's counting wrapper.
    runner_kg_orig = com_dir / "litenpu_runner_kg.c"
    runner_kg_text = runner_kg_orig.read_text(encoding="utf-8")
    crc_def = "uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len)\n{"
    crc_def_real = (
        "uint32_t litenpu_runner_crc32_real(const uint8_t *data, size_t len)\n{"
    )
    if runner_kg_text.count(crc_def) != 1:
        raise AssertionError("unexpected litenpu_runner_kg.c CRC definition shape")
    runner_probe = work_dir / "litenpu_runner_crc_probe.c"
    runner_probe.write_text(runner_kg_text.replace(crc_def, crc_def_real), encoding="utf-8")
    common_srcs = sorted(com_dir.glob("*.c"))
    srcs = [_PROBE_SRC]
    for src in common_srcs:
        srcs.append(runner_probe if src.name == "litenpu_runner_kg.c" else src)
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
                    f"kernel graph cache probe compile failed for {src.name}:\n"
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
            f"kernel graph cache probe link failed:\n{link.stdout}\n{link.stderr}"
        )
    return _PROBE_BIN


class TestKernelGraphCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = _write_fixtures()
        cls.probe_bin = _compile_probe(_WORK_DIR)
        cls.env = get_tool_env(include_vivado=False)
        cls.env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        cls.env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

    def test_01_graph_cache_lifecycle_counters_and_negative_paths(self) -> None:
        pure = _FIXTURE_DIR / "pure.pkg.bin"
        hybrid = _FIXTURE_DIR / "hybrid.pkg.bin"
        two_out = _FIXTURE_DIR / "two_out.pkg.bin"
        pure_sb = _FIXTURE_DIR / "pure_sb.pkg.bin"
        pure_sb_delta = _FIXTURE_DIR / "pure_sb_delta.pkg.bin"
        argv = [
            str(self.probe_bin), str(pure), str(hybrid), str(two_out),
            str(pure_sb), str(pure_sb_delta),
            str(self.meta["pure_bytes"]), str(self.meta["pure_descs"]),
            str(self.meta["hybrid_bytes"]), str(self.meta["hybrid_descs"]),
            str(self.meta["hybrid_segments"]),
            str(self.meta["two_out_bytes"]), str(self.meta["two_out_descs"]),
            str(self.meta["pure_sb_bytes"]), str(self.meta["pure_sb_descs"]),
            str(self.meta["pure_sb_w64_relocs"]),
        ]
        proc = subprocess.run(
            argv, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=180, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"kernel graph cache probe failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ALL SCENARIOS PASS", proc.stdout)
        self.assertNotIn("FAIL", proc.stderr)

        summaries: dict[str, dict[str, int]] = {}
        for line in proc.stdout.splitlines():
            if not line.startswith("SUMMARY "):
                continue
            toks = line.split()
            name = toks[1]
            kv = {}
            for tok in toks[2:]:
                k, _, v = tok.partition("=")
                kv[k] = int(v)
            summaries[name] = kv
        expected = {
            "pure_sync": (1, 1, 0),
            "pure_async": (1, 1, 0),
            "pure_batch": (1, 1, 0),
            "hybrid_sync": (
                self.meta["hybrid_segments"],
                self.meta["hybrid_segments"],
                0,
            ),
            "two_contexts": (2, 2, 0),
            "static_desc_mutation": (2, 2, 0),
            "static_desc_op_set_base": (1, 1, 0),
        }
        for name, (exp_create, exp_destroy, exp_live) in expected.items():
            self.assertIn(name, summaries, f"missing summary {name}\n{proc.stdout}")
            s = summaries[name]
            self.assertEqual(s["graph_create"], exp_create, name)
            self.assertEqual(s["graph_destroy"], exp_destroy, name)
            self.assertEqual(s["graph_destroy_missing"], 0, name)
            self.assertEqual(s["graph_live"], exp_live, name)
            self.assertEqual(s["graph_live_at_close"], 0, name)
        self.assertEqual(
            summaries["pure_sync"]["desc_bytes_copied"], self.meta["pure_bytes"]
        )
        self.assertEqual(
            summaries["pure_sync"]["desc_validated"], self.meta["pure_descs"]
        )
        self.assertEqual(
            summaries["hybrid_sync"]["desc_bytes_copied"], self.meta["hybrid_bytes"]
        )
        self.assertEqual(
            summaries["hybrid_sync"]["desc_validated"], self.meta["hybrid_descs"]
        )
        self.assertEqual(summaries["pure_batch"]["submit_batch"], 2)
        self.assertEqual(summaries["pure_batch"]["batch_items_total"], 6)
        self.assertEqual(summaries["pure_batch"]["batch_max_items"], 3)
        self.assertEqual(summaries["pure_batch"]["wait_fence"], 2)
        self.assertEqual(
            summaries["static_desc_op_set_base"]["desc_bytes_copied"],
            self.meta["pure_sb_bytes"],
        )
        self.assertEqual(
            summaries["static_desc_op_set_base"]["desc_validated"],
            self.meta["pure_sb_descs"],
        )


if __name__ == "__main__":
    unittest.main()
