#!/usr/bin/env python3
"""Stage 2B WP D2B.4c + D2B.5c verification suite.

Covers:
1. D2B.4c Userspace Internal `IMPORTED_DMABUF` Lifecycle & Backend Wiring:
   - `backend_npu_dev.c` + `litenpu_bo.c` under ASAN+UBSAN with ioctl intercept:
     * `NPU_IOC_BO_IMPORT_DMABUF` (`0x14`) + mandatory `NPU_IOC_BO_QUERY` (`0x18`)
       populates `litenpu_bo_size()`, `alloc_bytes`, `memory_kind == IMPORTED_DMABUF`,
       `host_ptr == NULL`, 0 `BO_MAP`, 0 `mmap()`.
     * `NPU_IOC_BO_SYNC` (`0x13`) works; `BO_WRITE`/`BO_READ` rejected (`UNSUPPORTED_OP`, 0 ioctls).
     * `litenpu_bo_subview()` preserves `host_ptr == NULL` and `IMPORTED_DMABUF` kind.
     * `litenpu_bo_free()` and `litenpu_close()` ALWAYS issue `NPU_IOC_BO_DESTROY` (`0x11`)
       with 0 `munmap()`, never skipping handle release due to `is_imported == 1`.
     * `NPU_IOC_BO_EXPORT_DMABUF` (`0x15`) positive & negative paths.
     * Kernel errno mapping (`-EOPNOTSUPP` -> `UNSUPPORTED_OP`, `-EINVAL`/`-EBADF` ->
       `INVALID_ARG`, `-ENOMEM`/`-ENOSPC` -> `NO_MEM`) and mandatory `BO_QUERY` failure /
       corrupt metadata rollback via `BO_DESTROY` (0 leaks).
     * Discrete PCIe VRAM (`mem_is_device_local == 1`) rejected with 0 ioctls.
   - `backend_mock.c` full parity + `backend_baremetal.c` unsupported check under ASAN+UBSAN:
     * Export -> import refcounted backing lifetime, standalone contiguous/non-contiguous/
       misaligned/zero-size/closed-fd/bad-flags/PCIe-VRAM checks, active imported handle leak
       tracking == 0 on normal destroy & `litenpu_close()`.
2. D2B.5c Runtime Direct-IO Admission for `IMPORTED_USERPTR` & `IMPORTED_DMABUF`:
   - Real compiled v6 models + `GoldenTileEmulator` under ASAN+UBSAN with spy `mem_sync64`:
     * Positive 16-step steady-state for BOTH `IMPORTED_USERPTR` and `IMPORTED_DMABUF`
       (sync session/context/runner, aligned subviews, multi-slot async, `session_run_batch`,
       `context_run_batch`, `runner_run_batch_bo`):
       - 0-ULP bit-exact outputs against `GoldenTileEmulator`.
       - 0 extra H2C/C2H staging copies (`input_copy_pass_count == 0`,
         `output_copy_pass_count == 0`, `direct_input_binding_count == 16`,
         `direct_output_binding_count == 16`).
       - CRITICAL cache maintenance check: physical cache sync (`TO_DEV` & `FROM_DEV`) IS
         STILL issued on every step when non-coherent (NOT blindly skipped like `DEVICE_ONLY`!),
         and skipped ONLY when explicitly `LITENPU_RUNNER_FLAG_DMA_COHERENT_IO` on shared memory.
   - Negative rejection matrix (all assert exact error rc, 0 HW submissions, 0 NULL derefs, 0 leaks):
     * Strict `STATE_INOUT` guard: `DEVICE_ONLY`, real `IMPORTED_USERPTR`, and real
       `IMPORTED_DMABUF` rejected across `validate_io_view`, `context_bind_io`, `session_run`,
       `session_run_async`, `context_run`, `runner_run_multi` (0 HW jobs submitted).
     * Misaligned `bo_offset`/`userptr`/`frame_stride`, out-of-range, strided/non-contiguous,
       FP32 quant, `view.data != NULL`, RO `IMPORTED_USERPTR` as output, overlapping in/out,
       PCIe VRAM (`mem_is_device_local == 1`), non-contiguous dmabuf, bad flags.
     * Hybrid CPU-fallback model & `FORCE_CPU` with `host_ptr == NULL` `IMPORTED_DMABUF` ->
       clean `LITENPU_ERR_UNSUPPORTED_OP`, 0 NULL dereference, 0 HW jobs.
3. Public ABI Symbol Table Invariance:
   - Exact `65 @@LITENPU_1.0` + `6 @@LITENPU_1.1` exports in `liblitenpu.so`, 0 new public
     dmabuf exports (ADR-0019).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import glob
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from test.harness import OnnxQDQGraphBuilder


_REPO_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_KDIR = _DRIVER_DIR / "kernel"


def _find_cc(path: str | None = None) -> str:
    for cand in ("gcc", "cc", "clang"):
        found = shutil.which(cand, path=path)
        if found:
            return found
    raise unittest.SkipTest("No C compiler found on PATH")


def _manifest_sources(var_name: str) -> list[Path]:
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
        expanded = sorted(glob.glob(m.group(1)))
        if not expanded:
            raise AssertionError(f"{var_name} wildcard matched no sources: {m.group(1)}")
        return " ".join(expanded)

    expr = re.sub(r"\$\(wildcard\s+([^()]+)\)", _expand_wildcard, expr)
    expr = re.sub(
        r"\$\(sort\s+([^()]*)\)",
        lambda m: " ".join(sorted(m.group(1).split())),
        expr,
    )
    sources: list[Path] = []
    for token in expr.split():
        p = Path(token)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if not p.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {p}")
        if p not in sources:
            sources.append(p)
    if not sources:
        raise AssertionError(f"{_SOURCES_MK} missing non-empty {var_name}")
    return sources


def _build_single_io_stateful_onnx(rows: int = 8, cols: int = 16, seed: int = 20261229) -> onnx.ModelProto:
    """Genuine single-IO stateful pure-HW INT8 GEMM (`128B`, 64B-aligned): `state_out = MatMul(state_in, W)`."""
    rng = np.random.default_rng(seed)
    w = rng.integers(-1, 2, size=(cols, cols), dtype=np.int8)
    for col in range(cols):
        if not np.any(w[:, col] != 0):
            w[col % cols, col] = np.int8(1)
    inits = [
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="s_unit"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), name="zp_0"),
        numpy_helper.from_array(w, name="W_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["state_in", "s_unit", "zp_0"], ["sin_dq"], name="dq_sin"),
        helper.make_node("DequantizeLinear", ["W_q", "s_unit", "zp_0"], ["w_dq"], name="dq_w"),
        helper.make_node("MatMul", ["sin_dq", "w_dq"], ["mm_fp"], name="matmul_state"),
        helper.make_node("QuantizeLinear", ["mm_fp", "s_unit", "zp_0"], ["state_out"], name="q_sout"),
    ]
    graph = helper.make_graph(
        nodes,
        "d2b_4c5c_stateful_gemm",
        [helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols])],
        [helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


@dataclass(frozen=True)
class _Fixtures:
    gemm_pkg: Path
    gemm_in16: Path
    gemm_exp16: Path
    hybrid_pkg: Path
    state_pkg: Path


def _compile_fixtures(root: Path) -> _Fixtures:
    root.mkdir(parents=True, exist_ok=True)
    cfg_full = HardwareConfig(features=HWFeature.FULL)
    cfg_cnn = HardwareConfig(features=HWFeature.CNN)

    # 1. Pure-HW single-segment INT8 GEMM (128B in / 128B out), 16 distinct frames.
    rng = np.random.default_rng(2026122901)
    b = OnnxQDQGraphBuilder("d2b_4c5c_direct_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp = compile_onnx_to_package(m, hw_config=cfg_full)
    emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_full)
    ins = []
    exps = []
    for _ in range(16):
        arr = rng.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
        exp = np.asarray(emu.run(arr)).reshape(-1).astype(np.int8)
        ins.append(arr)
        exps.append(exp)
    gemm_pkg = root / "direct_gemm.pkg.bin"
    gemm_in16 = root / "direct_gemm.batch16.in.bin"
    gemm_exp16 = root / "direct_gemm.batch16.exp.bin"
    gemm_pkg.write_bytes(comp.pkg_bytes)
    gemm_in16.write_bytes(np.concatenate(ins, axis=0).tobytes())
    gemm_exp16.write_bytes(np.concatenate(exps, axis=0).tobytes())

    # 2. Hybrid CPU fallback model: HW GEMM -> CPU LayerNorm (CNN lacks TRANSFORMER) -> HW GEMM.
    rng2 = np.random.default_rng(2026122902)
    b2 = OnnxQDQGraphBuilder("d2b_4c5c_cpu_hybrid", act_dtype=DType.INT8)
    x2 = b2.qdq("X", "in", 0.03, 0)
    h2 = b2.linear(rng2, x2, "fc1", 16, 16, act="relu")
    h2 = b2.layernorm(rng2, h2, "ln", 16)
    y2 = b2.linear(rng2, h2, "fc2", 16, 16, act=None)
    m2 = b2.finalize("X", (1, 4, 16), y2, (1, 4, 16))
    comp2 = compile_onnx_to_package(m2, hw_config=cfg_cnn)
    hybrid_pkg = root / "cpu_fallback_hybrid.pkg.bin"
    hybrid_pkg.write_bytes(comp2.pkg_bytes)

    # 3. Genuine compiled STATE_INOUT model (state_out = MatMul(state_in, W), 128B).
    state_onnx = _build_single_io_stateful_onnx(rows=8, cols=16, seed=2026122903)
    state_comp = compile_onnx_to_package(
        state_onnx,
        hw_config=cfg_full,
        state_inout=("state_in", "state_out"),
        strict_hw=True,
    )
    state_pkg = root / "state_inout_gemm.pkg.bin"
    state_pkg.write_bytes(state_comp.pkg_bytes)

    return _Fixtures(
        gemm_pkg=gemm_pkg,
        gemm_in16=gemm_in16,
        gemm_exp16=gemm_exp16,
        hybrid_pkg=hybrid_pkg,
        state_pkg=state_pkg,
    )


# ---------------------------------------------------------------------------
# C99 Harness 1: backend_npu_dev.c + litenpu_bo.c DMABUF ioctl intercept
# ---------------------------------------------------------------------------

_NPU_DEV_DMABUF_HARNESS_C = r"""
#define _XOPEN_SOURCE 700
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define MOCK_FD_SHARED 701
#define MOCK_FD_PCIE   702
#define MOCK_MAX_BOS   32u

#include "litenpu_driver.h"
#include "uapi/litenpu.h"

typedef struct {
    bool     live;
    uint64_t size;
    uint64_t alloc_size;
    uint64_t align;
    uint32_t flags;
    uint32_t memory_kind;
    uint8_t  can_mmap;
    uint8_t  can_sync;
    void    *mmap_buf;
} mock_kbo_t;

static mock_kbo_t g_kbos[MOCK_MAX_BOS + 1u];
static int g_cnt_create;
static int g_cnt_map;
static int g_cnt_import_dmabuf;
static int g_cnt_export_dmabuf;
static int g_cnt_query;
static int g_cnt_sync;
static int g_cnt_rw;
static int g_cnt_destroy;
static int g_cnt_mmap;
static int g_cnt_munmap;
static int g_live_kbos;
static int g_force_import_errno;
static int g_force_export_errno;
static int g_force_query_errno;
static int g_corrupt_query_mode; /* 0=ok, 1=bad_kind, 2=can_mmap1, 3=can_sync0, 4=size0, 5=bad_alloc, 6=bad_align */
static uint64_t g_mock_import_size = 4096ULL;
static uint64_t g_mock_import_alloc_size = 4096ULL;
static uint64_t g_mock_import_align = 4096ULL;
static struct npu_ioc_bo_dmabuf g_last_dmabuf_ioc;
static struct npu_ioc_bo_sync g_last_sync_ioc;

static void mock_reset_counters(void)
{
    g_cnt_create = 0;
    g_cnt_map = 0;
    g_cnt_import_dmabuf = 0;
    g_cnt_export_dmabuf = 0;
    g_cnt_query = 0;
    g_cnt_sync = 0;
    g_cnt_rw = 0;
    g_cnt_destroy = 0;
    g_cnt_mmap = 0;
    g_cnt_munmap = 0;
    g_force_import_errno = 0;
    g_force_export_errno = 0;
    g_force_query_errno = 0;
    g_corrupt_query_mode = 0;
    g_mock_import_size = 4096ULL;
    g_mock_import_alloc_size = 4096ULL;
    g_mock_import_align = 4096ULL;
}

static int mock_open(const char *path, int flags, ...)
{
    (void)flags;
    if (path != NULL && strstr(path, "npu1") != NULL) {
        return MOCK_FD_PCIE;
    }
    if (path != NULL && strstr(path, "npu") != NULL) {
        return MOCK_FD_SHARED;
    }
    errno = ENOENT;
    return -1;
}

static int mock_close(int fd)
{
    (void)fd;
    return 0;
}

static void *mock_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    (void)addr;
    (void)prot;
    (void)flags;
    (void)fd;
    (void)off;
    g_cnt_mmap++;
    void *p = calloc(1u, len > 0u ? len : 64u);
    return (p != NULL) ? p : MAP_FAILED;
}

static int mock_munmap(void *addr, size_t len)
{
    (void)len;
    g_cnt_munmap++;
    free(addr);
    return 0;
}

static int mock_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    void *arg;
    uint8_t is_local = (fd == MOCK_FD_PCIE) ? 1u : 0u;

    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);

    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *di = (struct npu_ioc_device_info *)arg;
        memset(di, 0, sizeof(*di));
        di->abi_version         = NPU_UAPI_ABI_VERSION;
        di->drv_version         = LITENPU_DRV_VERSION;
        di->hw_abi_version      = 3u;
        di->num_cores           = 1u;
        di->tile_m              = 16u;
        di->tile_n              = 16u;
        di->tile_k              = 16u;
        di->simd_k              = 8u;
        di->lanes_n             = 8u;
        di->dma_bytes           = 16u;
        di->feature_mask        = 0xFu;
        di->feature_mask_any    = 0xFu;
        di->dtype_mask          = 0x76u;
        di->mem_is_device_local = is_local;
        di->phys_addr_bits      = 32u;
        di->mem_total_bytes     = 64ULL * 1024ULL * 1024ULL;
        di->mem_free_bytes      = 60ULL * 1024ULL * 1024ULL;
        di->onchip_total_bytes  = 64ULL * 1024ULL;
        snprintf(di->name, sizeof(di->name), "%s", is_local ? "mock-pcie" : "mock-plat");
        return 0;
    }

    if (req == NPU_IOC_QUERY_HW_INFO) {
        struct npu_ioc_hw_info *hi = (struct npu_ioc_hw_info *)arg;
        memset(hi, 0, sizeof(*hi));
        hi->abi_version           = NPU_UAPI_ABI_VERSION;
        hi->struct_size           = (uint32_t)sizeof(*hi);
        hi->num_cores             = 1u;
        hi->hw_abi_version        = 3u;
        hi->drv_version           = LITENPU_DRV_VERSION;
        hi->tile_m                = 16u;
        hi->tile_n                = 16u;
        hi->tile_k                = 16u;
        hi->simd_k                = 8u;
        hi->lanes_n               = 8u;
        hi->dma_bytes             = 16u;
        hi->feature_mask          = 0xFu;
        hi->feature_mask_any      = 0xFu;
        hi->dtype_mask            = 0x76u;
        hi->cmdq_fifo_depth       = 32u;
        hi->max_ring_order        = 12u;
        hi->mem_is_device_local   = is_local;
        hi->phys_addr_bits        = 32u;
        hi->vram_bytes            = 64ULL * 1024ULL * 1024ULL;
        hi->onchip_per_core_bytes = 64ULL * 1024ULL;
        hi->onchip_total_bytes    = 64ULL * 1024ULL;
        hi->mem_total_bytes       = 64ULL * 1024ULL * 1024ULL;
        return 0;
    }

    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *cr = (struct npu_ioc_bo_create *)arg;
        uint32_t h;
        g_cnt_create++;
        for (h = 1u; h <= MOCK_MAX_BOS; ++h) {
            if (!g_kbos[h].live) {
                bool dev_only = (cr->flags == NPU_BO_FLAG_DEVICE_ONLY);
                g_kbos[h].live        = true;
                g_kbos[h].size        = cr->size;
                g_kbos[h].alloc_size  = (cr->size + 63ULL) & ~63ULL;
                g_kbos[h].align       = (cr->align >= 64ULL) ? cr->align : 64ULL;
                g_kbos[h].flags       = cr->flags;
                g_kbos[h].memory_kind = dev_only ? NPU_BO_MEM_KIND_DEVICE_ONLY
                                                 : NPU_BO_MEM_KIND_HOST_VISIBLE;
                g_kbos[h].can_mmap    = dev_only ? 0u : 1u;
                g_kbos[h].can_sync    = dev_only ? 0u : 1u;
                g_live_kbos++;
                cr->handle = h;
                return 0;
            }
        }
        errno = ENOMEM;
        return -1;
    }

    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        g_cnt_map++;
        if (m->handle == 0u || m->handle > MOCK_MAX_BOS || !g_kbos[m->handle].live) {
            errno = ENOENT;
            return -1;
        }
        if (g_kbos[m->handle].can_mmap == 0u) {
            errno = EOPNOTSUPP;
            return -1;
        }
        m->mmap_offset = (uint64_t)m->handle * 4096ULL;
        m->size        = g_kbos[m->handle].alloc_size;
        return 0;
    }

    if (req == NPU_IOC_BO_IMPORT_DMABUF) {
        struct npu_ioc_bo_dmabuf *imp = (struct npu_ioc_bo_dmabuf *)arg;
        uint32_t h;
        g_cnt_import_dmabuf++;
        g_last_dmabuf_ioc = *imp;
        if (g_force_import_errno != 0) {
            errno = g_force_import_errno;
            return -1;
        }
        if (is_local != 0u) {
            errno = EOPNOTSUPP;
            return -1;
        }
        if (imp->dmabuf_fd < 0 || imp->flags != 0u || imp->reserved != 0u) {
            errno = EINVAL;
            return -1;
        }
        for (h = 1u; h <= MOCK_MAX_BOS; ++h) {
            if (!g_kbos[h].live) {
                g_kbos[h].live        = true;
                g_kbos[h].size        = g_mock_import_size;
                g_kbos[h].alloc_size  = g_mock_import_alloc_size;
                g_kbos[h].align       = g_mock_import_align;
                g_kbos[h].flags       = 0u;
                g_kbos[h].memory_kind = NPU_BO_MEM_KIND_IMPORTED_DMABUF;
                g_kbos[h].can_mmap    = 0u;
                g_kbos[h].can_sync    = 1u;
                g_live_kbos++;
                imp->handle   = h;
                imp->reserved = 0u;
                return 0;
            }
        }
        errno = ENOMEM;
        return -1;
    }

    if (req == NPU_IOC_BO_EXPORT_DMABUF) {
        struct npu_ioc_bo_dmabuf *exp = (struct npu_ioc_bo_dmabuf *)arg;
        g_cnt_export_dmabuf++;
        g_last_dmabuf_ioc = *exp;
        if (g_force_export_errno != 0) {
            errno = g_force_export_errno;
            return -1;
        }
        if (is_local != 0u) {
            errno = EOPNOTSUPP;
            return -1;
        }
        if (exp->flags != 0u || exp->reserved != 0u) {
            errno = EINVAL;
            return -1;
        }
        if (exp->handle == 0u || exp->handle > MOCK_MAX_BOS || !g_kbos[exp->handle].live) {
            errno = ENOENT;
            return -1;
        }
        if (g_kbos[exp->handle].memory_kind != NPU_BO_MEM_KIND_HOST_VISIBLE) {
            errno = EOPNOTSUPP;
            return -1;
        }
        exp->dmabuf_fd = 900 + (int32_t)exp->handle;
        exp->reserved  = 0u;
        return 0;
    }

    if (req == NPU_IOC_BO_QUERY) {
        struct npu_ioc_bo_query *q = (struct npu_ioc_bo_query *)arg;
        mock_kbo_t *kb;
        g_cnt_query++;
        if (g_force_query_errno != 0) {
            errno = g_force_query_errno;
            return -1;
        }
        if (q->abi_version != NPU_UAPI_ABI_VERSION ||
            q->struct_size != (uint32_t)sizeof(*q) ||
            q->flags != 0u || q->reserved[0] != 0u || q->reserved[1] != 0u) {
            errno = EINVAL;
            return -1;
        }
        if (q->bo_handle == 0u || q->bo_handle > MOCK_MAX_BOS || !g_kbos[q->bo_handle].live) {
            errno = ENOENT;
            return -1;
        }
        kb = &g_kbos[q->bo_handle];
        memset(q, 0, sizeof(*q));
        q->abi_version = NPU_UAPI_ABI_VERSION;
        q->struct_size = (uint32_t)sizeof(*q);
        q->bo_handle   = (uint32_t)(kb - g_kbos);
        q->flags       = kb->flags;
        q->size        = (g_corrupt_query_mode == 4) ? 0ULL : kb->size;
        q->alloc_size  = (g_corrupt_query_mode == 5) ? (kb->size - 64ULL) : kb->alloc_size;
        q->align       = (g_corrupt_query_mode == 6) ? 96ULL : kb->align;
        q->memory_kind = (g_corrupt_query_mode == 1)
                             ? NPU_BO_MEM_KIND_HOST_VISIBLE : kb->memory_kind;
        q->can_mmap    = (g_corrupt_query_mode == 2) ? 1u : kb->can_mmap;
        q->can_sync    = (g_corrupt_query_mode == 3) ? 0u : kb->can_sync;
        return 0;
    }

    if (req == NPU_IOC_BO_SYNC) {
        struct npu_ioc_bo_sync *s = (struct npu_ioc_bo_sync *)arg;
        g_cnt_sync++;
        g_last_sync_ioc = *s;
        if (s->handle == 0u || s->handle > MOCK_MAX_BOS || !g_kbos[s->handle].live) {
            errno = ENOENT;
            return -1;
        }
        if (g_kbos[s->handle].can_sync == 0u) {
            errno = EOPNOTSUPP;
            return -1;
        }
        return 0;
    }

    if (req == NPU_IOC_BO_WRITE || req == NPU_IOC_BO_READ) {
        g_cnt_rw++;
        errno = EOPNOTSUPP;
        return -1;
    }

    if (req == NPU_IOC_BO_DESTROY) {
        struct npu_ioc_bo_destroy *d = (struct npu_ioc_bo_destroy *)arg;
        g_cnt_destroy++;
        if (d->handle == 0u || d->handle > MOCK_MAX_BOS || !g_kbos[d->handle].live) {
            errno = ENOENT;
            return -1;
        }
        g_kbos[d->handle].live = false;
        g_live_kbos--;
        return 0;
    }

    errno = ENOTTY;
    return -1;
}

#define open   mock_open
#define close  mock_close
#define ioctl  mock_ioctl
#define mmap   mock_mmap
#define munmap mock_munmap

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap

static int g_pass;
static int g_fail;

static void check_cond(const char *name, bool ok, int got, int exp)
{
    if (ok) {
        printf("PASS %s\n", name);
        g_pass++;
    } else {
        printf("FAIL %s (got=%d exp=%d)\n", name, got, exp);
        g_fail++;
    }
}

#define CHECK(name, cond) do { \
    bool _ok = (bool)(cond); \
    check_cond((name), _ok, (int)_ok, 1); \
} while (0)
#define CHECK_EQ(name, got, exp) do { \
    int _g = (int)(got); \
    int _e = (int)(exp); \
    check_cond((name), (_g == _e), _g, _e); \
} while (0)

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_backend_mem_ext_ops_t *ext = litenpu_backend_npu_dev_mem_ext_ops();
    litenpu_device_t *dev_shared = NULL;
    litenpu_device_t *dev_pcie = NULL;
    litenpu_bo_t *imp_bo = NULL;
    litenpu_bo_t *sub_bo = NULL;
    litenpu_bo_t *host_bo = NULL;
    litenpu_bo_t *dev_only_bo = NULL;
    uint8_t scratch[128];
    int exp_fd = -1;
    int rc;

    CHECK("mem_ext_wires_dmabuf_hooks",
          ext != NULL &&
          ext->abi_version == LITENPU_BACKEND_MEM_EXT_ABI_VERSION &&
          ext->struct_size == LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE &&
          ext->mem_import_dmabuf != NULL &&
          ext->mem_export_dmabuf != NULL);

    {
        void *bctx_s = NULL;
        void *bctx_p = NULL;
        CHECK_EQ("open_bctx_shared", ops->open("npu:///dev/npu0", NULL, &bctx_s), LITENPU_OK);
        CHECK_EQ("open_shared", litenpu_open_with_backend(ops, bctx_s, true, NULL, &dev_shared), LITENPU_OK);
        CHECK_EQ("open_bctx_pcie", ops->open("npu:///dev/npu1", NULL, &bctx_p), LITENPU_OK);
        CHECK_EQ("open_pcie",   litenpu_open_with_backend(ops, bctx_p, true, NULL, &dev_pcie), LITENPU_OK);
    }

    /* 1. Positive import + mandatory BO_QUERY + sync + subview + destroy (0 mmap / 0 munmap) */
    mock_reset_counters();
    g_mock_import_size       = 1920ULL;
    g_mock_import_alloc_size = 1920ULL;
    g_mock_import_align      = 4096ULL;
    rc = litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 42, 0u, &imp_bo);
    CHECK_EQ("import_dmabuf_ok", rc, LITENPU_OK);
    CHECK("import_dispatches_0x14_and_0x18_zero_mmap",
          imp_bo != NULL &&
          g_cnt_import_dmabuf == 1 &&
          g_cnt_query == 1 &&
          g_cnt_map == 0 &&
          g_cnt_mmap == 0 &&
          g_last_dmabuf_ioc.dmabuf_fd == 42 &&
          g_last_dmabuf_ioc.flags == 0u &&
          g_last_dmabuf_ioc.reserved == 0u &&
          g_live_kbos == 1);
    CHECK("import_bo_metadata_populated_from_query",
          litenpu_bo_size(imp_bo) == 1920ULL &&
          imp_bo->alloc_bytes == 1920ULL &&
          litenpu_bo_memory_kind(imp_bo) == LITENPU_MEM_KIND_IMPORTED_DMABUF &&
          litenpu_bo_host_ptr(imp_bo) == NULL &&
          litenpu_bo_is_imported(imp_bo) &&
          litenpu_bo_alloc_flags(imp_bo) == 0u &&
          imp_bo->mem_ext_owned == 1u);

    /* Sync TO_DEV & FROM_DEV dispatch NPU_IOC_BO_SYNC */
    CHECK_EQ("import_sync_to_dev",
             litenpu_bo_sync(dev_shared, imp_bo, LITENPU_SYNC_TO_DEV), LITENPU_OK);
    CHECK("sync_to_dev_ioc_exact",
          g_cnt_sync == 1 && g_last_sync_ioc.dir == NPU_BO_SYNC_TO_DEVICE &&
          g_last_sync_ioc.offset == 0ULL && g_last_sync_ioc.size == 1920ULL);
    CHECK_EQ("import_sync_range_from_dev",
             litenpu_bo_sync_range(dev_shared, imp_bo, 64ULL, 128ULL, LITENPU_SYNC_FROM_DEV),
             LITENPU_OK);
    CHECK("sync_from_dev_ioc_exact",
          g_cnt_sync == 2 && g_last_sync_ioc.dir == NPU_BO_SYNC_FROM_DEVICE &&
          g_last_sync_ioc.offset == 64ULL && g_last_sync_ioc.size == 128ULL);

    /* BO_WRITE & BO_READ rejected cleanly with 0 ioctls */
    memset(scratch, 0x5A, sizeof(scratch));
    CHECK_EQ("import_bo_write_rejected",
             litenpu_bo_write(dev_shared, imp_bo, 0ULL, scratch, sizeof(scratch)),
             LITENPU_ERR_UNSUPPORTED_OP);
    CHECK_EQ("import_bo_read_rejected",
             litenpu_bo_read(dev_shared, imp_bo, 0ULL, scratch, sizeof(scratch)),
             LITENPU_ERR_UNSUPPORTED_OP);
    CHECK_EQ("import_rw_zero_ioctls", g_cnt_rw, 0);

    /* Subview preserves host_ptr == NULL and IMPORTED_DMABUF kind */
    CHECK_EQ("import_subview_ok",
             litenpu_bo_subview(dev_shared, imp_bo, 64ULL, 256ULL, &sub_bo), LITENPU_OK);
    CHECK("import_subview_metadata",
          sub_bo != NULL &&
          litenpu_bo_host_ptr(sub_bo) == NULL &&
          litenpu_bo_memory_kind(sub_bo) == LITENPU_MEM_KIND_IMPORTED_DMABUF &&
          litenpu_bo_size(sub_bo) == 256ULL);
    CHECK_EQ("import_subview_free", litenpu_bo_free(dev_shared, sub_bo), LITENPU_OK);
    sub_bo = NULL;
    CHECK_EQ("subview_free_does_not_destroy_root", g_cnt_destroy, 0);

    /* Free root -> MUST issue NPU_IOC_BO_DESTROY (even though is_imported == 1) with 0 munmap */
    CHECK_EQ("import_root_free", litenpu_bo_free(dev_shared, imp_bo), LITENPU_OK);
    imp_bo = NULL;
    CHECK("import_destroy_issued_zero_munmap_zero_leaks",
          g_cnt_destroy == 1 && g_cnt_munmap == 0 && g_live_kbos == 0);

    /* 2. Export positive & negative */
    mock_reset_counters();
    CHECK_EQ("alloc_host_bo",
             litenpu_bo_alloc(dev_shared, LITENPU_BO_INPUT, 512ULL, &host_bo), LITENPU_OK);
    CHECK_EQ("export_host_bo_ok",
             litenpu_bo_export_dmabuf_internal(dev_shared, host_bo, 0u, &exp_fd), LITENPU_OK);
    CHECK("export_dispatches_0x15",
          g_cnt_export_dmabuf == 1 && exp_fd >= 900);
    CHECK_EQ("export_bad_flags_rejected",
             litenpu_bo_export_dmabuf_internal(dev_shared, host_bo, 1u, &exp_fd),
             LITENPU_ERR_INVALID_ARG);
    CHECK_EQ("export_bad_flags_zero_ioctls", g_cnt_export_dmabuf, 1);

    CHECK_EQ("alloc_dev_only_bo",
             litenpu_bo_alloc_ex(dev_shared, LITENPU_BO_INPUT, 512ULL, 64ULL,
                                 LITENPU_BO_FLAG_DEVICE_ONLY, &dev_only_bo),
             LITENPU_OK);
    CHECK_EQ("export_dev_only_rejected",
             litenpu_bo_export_dmabuf_internal(dev_shared, dev_only_bo, 0u, &exp_fd),
             LITENPU_ERR_UNSUPPORTED_OP);
    CHECK_EQ("export_dev_only_zero_ioctls", g_cnt_export_dmabuf, 1);

    CHECK_EQ("import_for_reexport_neg",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 55, 0u, &imp_bo),
             LITENPU_OK);
    CHECK_EQ("export_imported_rejected",
             litenpu_bo_export_dmabuf_internal(dev_shared, imp_bo, 0u, &exp_fd),
             LITENPU_ERR_UNSUPPORTED_OP);
    CHECK_EQ("export_imported_zero_ioctls", g_cnt_export_dmabuf, 1);
    CHECK_EQ("free_imp_reexport", litenpu_bo_free(dev_shared, imp_bo), LITENPU_OK);
    CHECK_EQ("free_dev_only", litenpu_bo_free(dev_shared, dev_only_bo), LITENPU_OK);
    CHECK_EQ("free_host_bo", litenpu_bo_free(dev_shared, host_bo), LITENPU_OK);
    imp_bo = dev_only_bo = host_bo = NULL;
    CHECK_EQ("zero_leaks_after_export_checks", g_live_kbos, 0);

    /* 3. Kernel errno mapping & bad args */
    mock_reset_counters();
    CHECK_EQ("neg_fd_rejected_zero_ioctls",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, -1, 0u, &imp_bo),
             LITENPU_ERR_INVALID_ARG);
    CHECK_EQ("bad_flags_rejected_zero_ioctls",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 1u, &imp_bo),
             LITENPU_ERR_INVALID_ARG);
    CHECK_EQ("onchip_partition_rejected",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_ONCHIP, 10, 0u, &imp_bo),
             LITENPU_ERR_INVALID_ARG);
    CHECK_EQ("bad_args_zero_ioctls", g_cnt_import_dmabuf, 0);

    g_force_import_errno = EOPNOTSUPP;
    CHECK_EQ("errno_eopnotsupp_maps_unsupported",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_UNSUPPORTED_OP);
    g_force_import_errno = EINVAL;
    CHECK_EQ("errno_einval_maps_invalid_arg",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_INVALID_ARG);
    g_force_import_errno = EBADF;
    CHECK_EQ("errno_ebadf_maps_invalid_arg",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_INVALID_ARG);
    g_force_import_errno = ENOMEM;
    CHECK_EQ("errno_enomem_maps_no_mem",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_NO_MEM);
    g_force_import_errno = ENOSPC;
    CHECK_EQ("errno_enospc_maps_no_mem",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_NO_MEM);
    CHECK_EQ("errno_paths_zero_leaks", g_live_kbos, 0);

    /* 4. Mandatory BO_QUERY failure & corrupt metadata rollback via BO_DESTROY */
    mock_reset_counters();
    g_force_query_errno = EIO;
    CHECK_EQ("query_eio_rolls_back",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_IO);
    CHECK("query_eio_destroyed_zero_leaks", g_cnt_destroy == 1 && g_live_kbos == 0);

    for (int mode = 1; mode <= 6; ++mode) {
        char label[64];
        mock_reset_counters();
        g_corrupt_query_mode = mode;
        snprintf(label, sizeof(label), "query_corrupt_mode_%d_bad_abi_rollback", mode);
        rc = litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0u, &imp_bo);
        CHECK(label, rc == LITENPU_ERR_BAD_ABI && g_cnt_destroy == 1 && g_live_kbos == 0);
    }

    /* 5. Discrete PCIe VRAM rejected with 0 ioctls */
    mock_reset_counters();
    CHECK_EQ("pcie_import_dmabuf_rejected",
             litenpu_bo_import_dmabuf_internal(dev_pcie, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
             LITENPU_ERR_UNSUPPORTED_OP);
    CHECK_EQ("pcie_import_zero_ioctls", g_cnt_import_dmabuf, 0);
    CHECK_EQ("pcie_alloc_host_bo",
             litenpu_bo_alloc(dev_pcie, LITENPU_BO_INPUT, 256ULL, &host_bo), LITENPU_OK);
    CHECK_EQ("pcie_export_dmabuf_rejected",
             litenpu_bo_export_dmabuf_internal(dev_pcie, host_bo, 0u, &exp_fd),
             LITENPU_ERR_UNSUPPORTED_OP);
    CHECK_EQ("pcie_export_zero_ioctls", g_cnt_export_dmabuf, 0);
    CHECK_EQ("pcie_free_host_bo", litenpu_bo_free(dev_pcie, host_bo), LITENPU_OK);
    host_bo = NULL;

    /* 6. Unfreed IMPORTED_DMABUF is destroyed cleanly on litenpu_close (0 munmap, 0 leaks) */
    mock_reset_counters();
    CHECK_EQ("import_for_close_cleanup",
             litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_OUTPUT, 77, 0u, &imp_bo),
             LITENPU_OK);
    CHECK_EQ("live_before_close", g_live_kbos, 1);
    litenpu_close(dev_shared);
    dev_shared = NULL;
    CHECK("close_destroys_live_dmabuf_zero_munmap_zero_leaks",
          g_cnt_destroy == 1 && g_cnt_munmap == 0 && g_live_kbos == 0);

    litenpu_close(dev_pcie);
    dev_pcie = NULL;

    printf("SUMMARY pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
"""


# ---------------------------------------------------------------------------
# C99 Harness 2: Full Runtime Direct-IO (USERPTR & DMABUF) + Mock/Baremetal
#                + Cache Maintenance Spy + Negative Matrix + STATE_INOUT Guard
# ---------------------------------------------------------------------------

_RUNTIME_DIRECT_IO_HARNESS_C = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "litenpu_internal.h"
#include "litenpu_baremetal.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"
#include "litenpu_context.h"

/* Test-only internal mock backend helpers from backend_mock.c */
extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void);
extern int litenpu_mock_bctx_dmabuf_create(
    void     *bctx,
    uint64_t  size_bytes,
    uint32_t  mock_flags,
    int      *fd_out,
    void    **backing_ptr_out);
extern uint32_t litenpu_mock_bctx_active_imported_handles(
    void               *bctx,
    litenpu_mem_kind_t  kind_filter);

static int g_pass;
static int g_fail;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        g_fail++; \
        return 1; \
    } \
    g_pass++; \
} while (0)

#define CHECK_EQ_INT(got, exp, msg) do { \
    int _g = (int)(got), _e = (int)(exp); \
    if (_g != _e) { \
        fprintf(stderr, "FAIL: %s (got=%d exp=%d line %d)\n", (msg), _g, _e, __LINE__); \
        g_fail++; \
        return 1; \
    } \
    g_pass++; \
} while (0)

#define CHECK_EQ_U64(got, exp, msg) do { \
    uint64_t _g = (uint64_t)(got), _e = (uint64_t)(exp); \
    if (_g != _e) { \
        fprintf(stderr, "FAIL: %s (got=%llu exp=%llu line %d)\n", \
                (msg), (unsigned long long)_g, (unsigned long long)_e, __LINE__); \
        g_fail++; \
        return 1; \
    } \
    g_pass++; \
} while (0)

/* Spy wrapper around mock backend_ops_t (keeps bctx == real mock_ctx_t) */

typedef struct {
    litenpu_dev_addr_t dev_addr;
    void              *host_ptr;
    uint64_t           size;
    uint32_t           dir;
} spy_sync_rec_t;

#define SPY_MAX_SYNCS 4096u

static const litenpu_backend_ops_t *g_real_mock_ops;
static litenpu_backend_ops_t        g_spy_ops;

static struct {
    spy_sync_rec_t syncs[SPY_MAX_SYNCS];
    uint32_t       sync_count;
    uint64_t       wptr_writes;
    uint64_t       ctrl_starts;
} g_spy;

static void spy_reset(void)
{
    memset(&g_spy, 0, sizeof(g_spy));
}

static int spy_mem_sync64(
    void              *bctx,
    litenpu_dev_addr_t dev_addr,
    void              *host_ptr,
    uint64_t           size,
    uint32_t           dir)
{
    if (g_spy.sync_count < SPY_MAX_SYNCS) {
        g_spy.syncs[g_spy.sync_count].dev_addr = dev_addr;
        g_spy.syncs[g_spy.sync_count].host_ptr = host_ptr;
        g_spy.syncs[g_spy.sync_count].size     = size;
        g_spy.syncs[g_spy.sync_count].dir      = dir;
        g_spy.sync_count += 1u;
    }
    return g_real_mock_ops->mem_sync64(bctx, dev_addr, host_ptr, size, dir);
}

static void spy_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    if (reg_offset == LITENPU_REG_CMDQ_WPTR) {
        g_spy.wptr_writes += 1ULL;
    } else if (reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_START) != 0u) {
        g_spy.ctrl_starts += 1ULL;
    }
    g_real_mock_ops->reg_write32(bctx, core_id, reg_offset, val);
}

static int init_spy_ops(void)
{
    g_real_mock_ops = litenpu_backend_mock_ops();
    CHECK(g_real_mock_ops != NULL, "real mock ops");
    g_spy_ops = *g_real_mock_ops;
    g_spy_ops.name        = "mock_spy";
    g_spy_ops.mem_sync64  = spy_mem_sync64;
    g_spy_ops.reg_write32 = spy_reg_write32;
    CHECK_EQ_INT(
        litenpu_backend_mem_ext_register_explicit(
            &g_spy_ops, litenpu_backend_mock_mem_ext_ops()),
        LITENPU_OK,
        "register spy mem_ext");
    return 0;
}

static uint64_t spy_count_bo_syncs(
    const litenpu_bo_t *bo,
    uint32_t            dir_mask,
    bool               *saw_null_host_out,
    bool               *saw_nonnull_host_out)
{
    uint64_t base = litenpu_bo_dev_addr(bo);
    uint64_t end  = base + litenpu_bo_size(bo);
    uint64_t cnt  = 0ULL;
    uint32_t i;

    if (saw_null_host_out != NULL) {
        *saw_null_host_out = false;
    }
    if (saw_nonnull_host_out != NULL) {
        *saw_nonnull_host_out = false;
    }
    for (i = 0u; i < g_spy.sync_count; ++i) {
        const spy_sync_rec_t *r = &g_spy.syncs[i];
        if ((r->dir & dir_mask) != 0u &&
            r->size > 0ULL &&
            r->dev_addr >= base &&
            r->dev_addr < end) {
            cnt += 1ULL;
            if (r->host_ptr == NULL && saw_null_host_out != NULL) {
                *saw_null_host_out = true;
            }
            if (r->host_ptr != NULL && saw_nonnull_host_out != NULL) {
                *saw_nonnull_host_out = true;
            }
        }
    }
    return cnt;
}

static uint64_t get_jobs_submitted(litenpu_device_t *dev)
{
    litenpu_device_stats_t st;
    memset(&st, 0, sizeof(st));
    if (litenpu_get_device_stats(dev, &st) != LITENPU_OK) {
        return UINT64_MAX;
    }
    return st.submitted_jobs;
}

static void *test_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void *ptr = NULL;
    size_t eff_align = (align < sizeof(void *)) ? sizeof(void *) : align;
    (void)user_ctx;
    if (size == 0u) {
        size = 1u;
    }
    if (posix_memalign(&ptr, eff_align, size) != 0) {
        return NULL;
    }
    memset(ptr, 0, size);
    return ptr;
}

static void test_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

static int open_spy_device(bool device_local, uint32_t feature_mask, litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    void *bctx = NULL;
    int rc;

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.mem_is_device_local = device_local ? 1u : 0u;
    mcfg.has_mem_local       = true;
    mcfg.feature_mask        = feature_mask;
    mcfg.has_feature_mask    = true;
    mcfg.onchip_kb           = 0u;
    mcfg.use_zero_onchip     = true;
    rc = g_spy_ops.open("mock://1", &mcfg, &bctx);
    if (rc != LITENPU_OK) {
        return rc;
    }
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = test_host_alloc;
    dcfg.platform_hooks.host_free  = test_host_free;
    rc = litenpu_open_with_backend(&g_spy_ops, bctx, true, &dcfg, dev_out);
    if (rc != LITENPU_OK) {
        g_spy_ops.close(bctx);
    }
    return rc;
}

static uint8_t *read_file_all(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void init_raw_bo_view(
    litenpu_tensor_view_t   *v,
    litenpu_bo_t            *bo,
    uint64_t                 bo_offset,
    const litenpu_io_info_t *info)
{
    uint32_t d;
    memset(v, 0, sizeof(*v));
    v->bo        = bo;
    v->bo_offset = bo_offset;
    v->data      = NULL;
    v->dtype     = info->dtype;
    v->layout    = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim      = info->ndim;
    for (d = 0u; d < info->ndim && d < 4u; ++d) {
        v->shape[d] = (int64_t)info->shape[d];
    }
}

/* -------------------------------------------------------------------------
 * Mode 1: Mock DMABUF parity + Baremetal unsupported parity
 * ------------------------------------------------------------------------- */
static int test_mock_and_baremetal_parity(void)
{
    litenpu_device_t *dev_shared = NULL;
    litenpu_device_t *dev_pcie = NULL;
    litenpu_bo_t *exp_bo = NULL;
    litenpu_bo_t *imp_bo = NULL;
    litenpu_bo_t *imp_bo2 = NULL;
    litenpu_bo_t *up_bo = NULL;
    int fd1 = -1, fd_nc = -1, fd_ma = -1, fd_zs = -1, fd_ext = -1;
    void *ext_backing = NULL;
    void *up_mem = NULL;
    uint8_t tmp[64];

    CHECK_EQ_INT(open_spy_device(false, LITENPU_FEAT_FULL, &dev_shared), LITENPU_OK, "open shared");
    CHECK_EQ_INT(open_spy_device(true, LITENPU_FEAT_FULL, &dev_pcie), LITENPU_OK, "open pcie");

    /* 1a. Export HOST_VISIBLE BO -> import DMABUF -> shared backing + refcount lifetime */
    CHECK_EQ_INT(litenpu_bo_alloc(dev_shared, LITENPU_BO_INPUT, 512ULL, &exp_bo), LITENPU_OK, "alloc exp_bo");
    memset(litenpu_bo_host_ptr(exp_bo), 0x3C, 512u);
    CHECK_EQ_INT(litenpu_bo_export_dmabuf_internal(dev_shared, exp_bo, 0u, &fd1), LITENPU_OK, "export mock bo");
    CHECK(fd1 >= 0, "exported fd >= 0");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, fd1, 0u, &imp_bo),
                 LITENPU_OK, "import exported dmabuf");
    CHECK(imp_bo != NULL &&
          litenpu_bo_memory_kind(imp_bo) == LITENPU_MEM_KIND_IMPORTED_DMABUF &&
          litenpu_bo_host_ptr(imp_bo) == NULL &&
          litenpu_bo_size(imp_bo) == 512ULL &&
          litenpu_bo_is_imported(imp_bo), "imported dmabuf metadata");
    CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev_shared->bctx, LITENPU_MEM_KIND_IMPORTED_DMABUF),
                 1ULL, "active imported dmabuf == 1");

    /* Sync allowed with host_ptr == NULL; bo_write/bo_read rejected */
    CHECK_EQ_INT(litenpu_bo_sync(dev_shared, imp_bo, LITENPU_SYNC_TO_DEV), LITENPU_OK, "mock dmabuf sync to_dev");
    CHECK_EQ_INT(litenpu_bo_sync(dev_shared, imp_bo, LITENPU_SYNC_FROM_DEV), LITENPU_OK, "mock dmabuf sync from_dev");
    CHECK_EQ_INT(litenpu_bo_write(dev_shared, imp_bo, 0ULL, tmp, sizeof(tmp)),
                 LITENPU_ERR_UNSUPPORTED_OP, "mock dmabuf write unsupported");
    CHECK_EQ_INT(litenpu_bo_read(dev_shared, imp_bo, 0ULL, tmp, sizeof(tmp)),
                 LITENPU_ERR_UNSUPPORTED_OP, "mock dmabuf read unsupported");

    /* Free exporter BO early while imported BO is live -> refcount keeps backing alive */
    CHECK_EQ_INT(litenpu_bo_free(dev_shared, exp_bo), LITENPU_OK, "free exporter early");
    exp_bo = NULL;
    CHECK_EQ_INT(litenpu_bo_sync(dev_shared, imp_bo, LITENPU_SYNC_FROM_DEV), LITENPU_OK,
                 "imported dmabuf stays valid after exporter free");
    CHECK_EQ_INT(litenpu_bo_free(dev_shared, imp_bo), LITENPU_OK, "free imported dmabuf");
    imp_bo = NULL;
    CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev_shared->bctx, LITENPU_MEM_KIND_IMPORTED_DMABUF),
                 0ULL, "active imported dmabuf == 0 after free");

    /* Closing fd prevents subsequent import */
    close(fd1);
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, fd1, 0u, &imp_bo),
                 LITENPU_ERR_INVALID_ARG, "closed dmabuf fd rejected");

    /* 1b. Standalone mock dmabuf negatives (non-contig, misaligned, zero-size, bad flags, bogus fd) */
    CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev_shared->bctx, 512ULL, 1u, &fd_nc, NULL),
                 LITENPU_OK, "create non-contig mock dmabuf");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, fd_nc, 0u, &imp_bo),
                 LITENPU_ERR_UNSUPPORTED_OP, "non-contig dmabuf rejected");
    close(fd_nc);

    CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev_shared->bctx, 512ULL, 2u, &fd_ma, NULL),
                 LITENPU_OK, "create misaligned mock dmabuf");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, fd_ma, 0u, &imp_bo),
                 LITENPU_ERR_ALIGNMENT, "misaligned dmabuf rejected");
    close(fd_ma);

    CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev_shared->bctx, 0ULL, 0u, &fd_zs, NULL),
                 LITENPU_OK, "create zero-size mock dmabuf");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, fd_zs, 0u, &imp_bo),
                 LITENPU_ERR_INVALID_ARG, "zero-size dmabuf rejected");
    close(fd_zs);

    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 99999, 0u, &imp_bo),
                 LITENPU_ERR_INVALID_ARG, "unknown fd rejected");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_INPUT, 10, 0xFFu, &imp_bo),
                 LITENPU_ERR_INVALID_ARG, "bad flags rejected");

    /* 1c. PCIe VRAM mock rejects both export and import */
    CHECK_EQ_INT(litenpu_bo_alloc(dev_pcie, LITENPU_BO_INPUT, 256ULL, &exp_bo), LITENPU_OK, "pcie alloc");
    CHECK_EQ_INT(litenpu_bo_export_dmabuf_internal(dev_pcie, exp_bo, 0u, &fd1),
                 LITENPU_ERR_UNSUPPORTED_OP, "pcie mock export rejected");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_pcie, LITENPU_BO_INPUT, 10, 0u, &imp_bo),
                 LITENPU_ERR_UNSUPPORTED_OP, "pcie mock import rejected");
    CHECK_EQ_INT(litenpu_bo_free(dev_pcie, exp_bo), LITENPU_OK, "pcie free");
    exp_bo = NULL;

    /* 1d. Close with live imported dmabuf + userptr cleans up with 0 ASAN leaks */
    CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev_shared->bctx, 256ULL, 0u, &fd_ext, &ext_backing),
                 LITENPU_OK, "create ext mock dmabuf");
    CHECK(ext_backing != NULL, "ext backing non-NULL");
    CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev_shared, LITENPU_BO_OUTPUT, fd_ext, 0u, &imp_bo2),
                 LITENPU_OK, "import ext dmabuf");
    CHECK_EQ_INT(posix_memalign(&up_mem, 64u, 256u), 0, "alloc aligned userptr");
    memset(up_mem, 0, 256u);
    CHECK_EQ_INT(litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, up_mem, 256ULL, 0u, &up_bo),
                 LITENPU_OK, "import userptr");
    CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev_shared->bctx, (litenpu_mem_kind_t)0),
                 2ULL, "active imported handles == 2 before close");
    litenpu_close(dev_shared);
    dev_shared = NULL;
    close(fd_ext);
    free(up_mem);
    litenpu_close(dev_pcie);
    dev_pcie = NULL;

    /* 1e. Baremetal mem_ext leaves dmabuf hooks NULL (unsupported) */
    {
        const litenpu_backend_ops_t *bm_ops = litenpu_backend_baremetal_ops();
        const litenpu_backend_mem_ext_ops_t *bm_ext =
            litenpu_backend_mem_ext_lookup(bm_ops);
        CHECK(bm_ops != NULL && bm_ext != NULL &&
              bm_ext->mem_import_dmabuf == NULL &&
              bm_ext->mem_export_dmabuf == NULL,
              "baremetal mem_ext keeps dmabuf hooks NULL");
    }

    printf("PASS mock_and_baremetal_parity\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Mode 2: 16-step steady-state IMPORTED_USERPTR & IMPORTED_DMABUF direct-IO
 *         (sync, subview, async, batch, coherent vs non-coherent cache sync!)
 * ------------------------------------------------------------------------- */
static int test_steady_state_direct_io(const char *pkg_path, const char *in16_path, const char *exp16_path)
{
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    uint8_t *pkg = read_file_all(pkg_path, &pkg_len);
    uint8_t *in16 = read_file_all(in16_path, &in_len);
    uint8_t *exp16 = read_file_all(exp16_path, &exp_len);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t io_stats;
    uint32_t step;

    CHECK(pkg != NULL && in16 != NULL && exp16 != NULL, "read fixtures");
    CHECK_EQ_U64(in_len, 16ULL * 128ULL, "in16 len");
    CHECK_EQ_U64(exp_len, 16ULL * 128ULL, "exp16 len");

    CHECK_EQ_INT(open_spy_device(false, LITENPU_FEAT_FULL, &dev), LITENPU_OK, "open shared spy dev");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model), LITENPU_OK, "load gemm model");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "get in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "get out_info");
    CHECK_EQ_U64(in_info.byte_size, 128ULL, "in byte_size == 128");
    CHECK_EQ_U64(out_info.byte_size, 128ULL, "out byte_size == 128");

    /* === PART A: IMPORTED_USERPTR 16-step steady-state (non-coherent + coherent) === */
    {
        void *up_in_mem = NULL;
        void *up_out_mem = NULL;
        litenpu_bo_t *up_in_bo = NULL;
        litenpu_bo_t *up_out_bo = NULL;
        litenpu_tensor_view_t vin, vout;
        bool saw_null = false, saw_nonnull = false;

        CHECK_EQ_INT(posix_memalign(&up_in_mem, 64u, 16u * 128u), 0, "alloc up_in");
        CHECK_EQ_INT(posix_memalign(&up_out_mem, 64u, 16u * 128u), 0, "alloc up_out");
        memset(up_in_mem, 0, 16u * 128u);
        memset(up_out_mem, 0, 16u * 128u);
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, up_in_mem, 16ULL * 128ULL, 0u, &up_in_bo),
                     LITENPU_OK, "import userptr in (RO)");
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_OUTPUT, up_out_mem, 16ULL * 128ULL,
                                               LITENPU_BO_IMPORT_FLAG_WRITE, &up_out_bo),
                     LITENPU_OK, "import userptr out (RW)");

        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess userptr");
        init_raw_bo_view(&vin, up_in_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, up_out_bo, 0ULL, &out_info);

        /* Non-coherent 16-step steady-state via session_run: 0-ULP + 16 TO_DEV + 16 FROM_DEV */
        spy_reset();
        for (step = 0u; step < 16u; ++step) {
            memcpy(up_in_mem, in16 + step * 128u, 128u);
            memset(up_out_mem, 0xCC, 128u);
            CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                         LITENPU_OK, "userptr non-coherent session step");
            CHECK(memcmp(up_out_mem, exp16 + step * 128u, 128u) == 0,
                  "userptr non-coherent 0-ULP output match");
        }
        CHECK_EQ_U64(spy_count_bo_syncs(up_in_bo, LITENPU_SYNC_TO_DEV, &saw_null, &saw_nonnull),
                     16ULL, "userptr non-coherent preserves 16 TO_DEV cache syncs");
        CHECK(!saw_null && saw_nonnull, "userptr sync passed non-NULL host_ptr");
        CHECK_EQ_U64(spy_count_bo_syncs(up_out_bo, LITENPU_SYNC_FROM_DEV, &saw_null, &saw_nonnull),
                     16ULL, "userptr non-coherent preserves 16 FROM_DEV cache syncs");
        CHECK(!saw_null && saw_nonnull, "userptr out sync passed non-NULL host_ptr");

        /* Non-coherent 16-step steady-state via runner_run_multi: prove exact 0 H2C/C2H staging copies */
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner up");
        litenpu_runner_reset_io_copy_stats(runner);
        spy_reset();
        for (step = 0u; step < 16u; ++step) {
            litenpu_runner_in_t rin;
            litenpu_runner_out_t rout;
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = up_in_bo;  rin.byte_size = 128u;
            rout.bo_opt = up_out_bo; rout.byte_size = 128u;
            memcpy(up_in_mem, in16 + step * 128u, 128u);
            memset(up_out_mem, 0xCA, 128u);
            CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats),
                         LITENPU_OK, "userptr runner 16-step");
            CHECK(memcmp(up_out_mem, exp16 + step * 128u, 128u) == 0, "userptr runner 0-ULP");
        }
        memset(&io_stats, 0, sizeof(io_stats));
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "userptr io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "userptr 0 H2C staging copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "userptr 0 C2H staging copies");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 16ULL, "userptr 16 direct in");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 16ULL, "userptr 16 direct out");
        CHECK_EQ_U64(spy_count_bo_syncs(up_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                     16ULL, "userptr runner 16 TO_DEV syncs");
        CHECK_EQ_U64(spy_count_bo_syncs(up_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                     16ULL, "userptr runner 16 FROM_DEV syncs");

        /* Coherent mode (explicit DMA_COHERENT_IO on shared memory): syncs skipped cleanly */
        spy_reset();
        for (step = 0u; step < 4u; ++step) {
            litenpu_batch_item_t bi;
            memcpy(up_in_mem, in16 + step * 128u, 128u);
            memset(up_out_mem, 0xBB, 128u);
            memset(&bi, 0, sizeof(bi));
            bi.inputs  = &vin;
            bi.num_in  = 1u;
            bi.outputs = &vout;
            bi.num_out = 1u;
            CHECK_EQ_INT(litenpu_session_run_batch(sess, &bi, 1u, LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &stats),
                         LITENPU_OK, "userptr coherent step");
            CHECK(memcmp(up_out_mem, exp16 + step * 128u, 128u) == 0, "userptr coherent 0-ULP");
        }
        CHECK_EQ_U64(spy_count_bo_syncs(up_in_bo, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV, NULL, NULL),
                     0ULL, "userptr coherent skips in sync");
        CHECK_EQ_U64(spy_count_bo_syncs(up_out_bo, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV, NULL, NULL),
                     0ULL, "userptr coherent skips out sync");

        /* Runner batch_bo with IMPORTED_USERPTR (16 frames, non-coherent): 0 copies + sync preserved */
        litenpu_runner_reset_io_copy_stats(runner);
        memcpy(up_in_mem, in16, 16u * 128u);
        memset(up_out_mem, 0xAA, 16u * 128u);
        spy_reset();
        CHECK_EQ_INT(litenpu_runner_run_batch_bo(runner, up_in_bo, 128u, up_out_bo, 128u, 16u, 0u, &stats),
                     LITENPU_OK, "userptr runner_run_batch_bo 16 frames");
        CHECK(memcmp(up_out_mem, exp16, 16u * 128u) == 0, "userptr batch_bo 16 frames 0-ULP");
        memset(&io_stats, 0, sizeof(io_stats));
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "userptr batch io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "userptr batch_bo 0 H2C copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "userptr batch_bo 0 C2H copies");
        CHECK_EQ_U64(spy_count_bo_syncs(up_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                     16ULL, "userptr batch_bo 16 TO_DEV syncs");
        CHECK_EQ_U64(spy_count_bo_syncs(up_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                     16ULL, "userptr batch_bo 16 FROM_DEV syncs");
        litenpu_runner_destroy(runner);
        runner = NULL;

        litenpu_session_destroy(sess);
        sess = NULL;
        CHECK_EQ_INT(litenpu_bo_free(dev, up_out_bo), LITENPU_OK, "free up_out_bo");
        CHECK_EQ_INT(litenpu_bo_free(dev, up_in_bo), LITENPU_OK, "free up_in_bo");
        free(up_out_mem);
        free(up_in_mem);
        CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev->bctx, LITENPU_MEM_KIND_IMPORTED_USERPTR),
                     0ULL, "userptr active handles == 0");
    }

    /* === PART B: IMPORTED_DMABUF 16-step steady-state (sync, subview, async, batch, coherent vs non-coherent) === */
    {
        int fd_in = -1, fd_out = -1;
        void *prod_in = NULL;
        void *cons_out = NULL;
        litenpu_bo_t *dm_in_bo = NULL;
        litenpu_bo_t *dm_out_bo = NULL;
        litenpu_bo_t *do_in_bo = NULL;
        litenpu_bo_t *do_out_bo = NULL;
        litenpu_tensor_view_t vin, vout;
        bool saw_null = false, saw_nonnull = false;

        /* 16 frames + 64B guard prefix for aligned subview test */
        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 17ULL * 128ULL, 0u, &fd_in, &prod_in),
                     LITENPU_OK, "create dmabuf in");
        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 17ULL * 128ULL, 0u, &fd_out, &cons_out),
                     LITENPU_OK, "create dmabuf out");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_INPUT, fd_in, 0u, &dm_in_bo),
                     LITENPU_OK, "import dmabuf in");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_OUTPUT, fd_out, 0u, &dm_out_bo),
                     LITENPU_OK, "import dmabuf out");
        CHECK(litenpu_bo_host_ptr(dm_in_bo) == NULL && litenpu_bo_host_ptr(dm_out_bo) == NULL,
              "dmabuf BOs have host_ptr == NULL");

        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess dmabuf");
        init_raw_bo_view(&vin, dm_in_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, dm_out_bo, 0ULL, &out_info);

        /* Non-coherent 16-step steady-state via session_run: 0-ULP + 16 TO_DEV + 16 FROM_DEV syncs! */
        spy_reset();
        for (step = 0u; step < 16u; ++step) {
            memcpy(prod_in, in16 + step * 128u, 128u);
            memset(cons_out, 0xDD, 128u);
            CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                         LITENPU_OK, "dmabuf non-coherent session step");
            CHECK(memcmp(cons_out, exp16 + step * 128u, 128u) == 0,
                  "dmabuf non-coherent 0-ULP output match");
        }
        CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV, &saw_null, &saw_nonnull),
                     16ULL, "dmabuf non-coherent preserves 16 TO_DEV cache syncs");
        CHECK(saw_null && !saw_nonnull, "dmabuf in sync passed host_ptr == NULL");
        CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_FROM_DEV, &saw_null, &saw_nonnull),
                     16ULL, "dmabuf non-coherent preserves 16 FROM_DEV cache syncs");
        CHECK(saw_null && !saw_nonnull, "dmabuf out sync passed host_ptr == NULL");

        /* Non-coherent 16-step steady-state via runner_run_multi: prove exact 0 H2C/C2H staging copies */
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner dm");
        litenpu_runner_reset_io_copy_stats(runner);
        spy_reset();
        for (step = 0u; step < 16u; ++step) {
            litenpu_runner_in_t rin;
            litenpu_runner_out_t rout;
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = dm_in_bo;  rin.byte_size = 128u;
            rout.bo_opt = dm_out_bo; rout.byte_size = 128u;
            memcpy(prod_in, in16 + step * 128u, 128u);
            memset(cons_out, 0xDB, 128u);
            CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats),
                         LITENPU_OK, "dmabuf runner 16-step");
            CHECK(memcmp(cons_out, exp16 + step * 128u, 128u) == 0, "dmabuf runner 0-ULP");
        }
        memset(&io_stats, 0, sizeof(io_stats));
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "dmabuf io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "dmabuf 0 H2C staging copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "dmabuf 0 C2H staging copies");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 16ULL, "dmabuf 16 direct in");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 16ULL, "dmabuf 16 direct out");
        CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                     16ULL, "dmabuf runner 16 TO_DEV syncs");
        CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                     16ULL, "dmabuf runner 16 FROM_DEV syncs");

        /* Contrast directly with DEVICE_ONLY on the same session: 0 syncs! */
        CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 128ULL, 64ULL,
                                         LITENPU_BO_FLAG_DEVICE_ONLY, &do_in_bo),
                     LITENPU_OK, "alloc contrast do_in");
        CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, 128ULL, 64ULL,
                                         LITENPU_BO_FLAG_DEVICE_ONLY, &do_out_bo),
                     LITENPU_OK, "alloc contrast do_out");
        CHECK_EQ_INT(litenpu_bo_write(dev, do_in_bo, 0ULL, in16, 128ULL), LITENPU_OK, "seed do_in");
        {
            litenpu_tensor_view_t dvin, dvout;
            uint8_t do_rb[128];
            init_raw_bo_view(&dvin, do_in_bo, 0ULL, &in_info);
            init_raw_bo_view(&dvout, do_out_bo, 0ULL, &out_info);
            spy_reset();
            CHECK_EQ_INT(litenpu_session_run(sess, &dvin, 1u, &dvout, 1u, &stats),
                         LITENPU_OK, "contrast DEVICE_ONLY run");
            CHECK_EQ_U64(spy_count_bo_syncs(do_in_bo, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         0ULL, "contrast DEVICE_ONLY skips in sync");
            CHECK_EQ_U64(spy_count_bo_syncs(do_out_bo, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         0ULL, "contrast DEVICE_ONLY skips out sync");
            CHECK_EQ_INT(litenpu_bo_read(dev, do_out_bo, 0ULL, do_rb, 128ULL), LITENPU_OK, "read do_out");
            CHECK(memcmp(do_rb, exp16, 128u) == 0, "contrast DEVICE_ONLY 0-ULP");
        }
        CHECK_EQ_INT(litenpu_bo_free(dev, do_out_bo), LITENPU_OK, "free do_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_in_bo), LITENPU_OK, "free do_in");

        /* Aligned bo_offset=64 subview + Context bind/run + Async multi-slot + Session/Context batch */
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx dmabuf");
        {
            litenpu_tensor_view_t sv_in, sv_out;
            init_raw_bo_view(&sv_in, dm_in_bo, 64ULL, &in_info);
            init_raw_bo_view(&sv_out, dm_out_bo, 64ULL, &out_info);
            memset(prod_in, 0xEE, 256u);
            memset(cons_out, 0xEE, 256u);
            memcpy((uint8_t *)prod_in + 64u, in16 + 3u * 128u, 128u);
            spy_reset();
            CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info.name, &sv_in), LITENPU_OK, "ctx bind dmabuf in");
            CHECK_EQ_INT(litenpu_context_bind_io(ctx, out_info.name, &sv_out), LITENPU_OK, "ctx bind dmabuf out");
            CHECK_EQ_INT(litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &stats), LITENPU_OK, "ctx run bound dmabuf subview");
            CHECK(memcmp((uint8_t *)cons_out + 64u, exp16 + 3u * 128u, 128u) == 0,
                  "dmabuf subview 0-ULP");
            CHECK(((uint8_t *)cons_out)[0] == 0xEE && ((uint8_t *)cons_out)[63] == 0xEE &&
                  ((uint8_t *)cons_out)[192] == 0xEE, "dmabuf subview guard bytes untouched");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                         1ULL, "dmabuf subview TO_DEV sync");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         1ULL, "dmabuf subview FROM_DEV sync");
        }

        /* Multi-slot async (4 concurrent frames) with IMPORTED_DMABUF */
        {
            litenpu_async_handle_t ahs[4];
            litenpu_tensor_view_t av_in[4], av_out[4];
            uint32_t k;
            memset(ahs, 0, sizeof(ahs));
            memcpy(prod_in, in16, 4u * 128u);
            memset(cons_out, 0x77, 4u * 128u);
            spy_reset();
            for (k = 0u; k < 4u; ++k) {
                init_raw_bo_view(&av_in[k], dm_in_bo, (uint64_t)k * 128ULL, &in_info);
                init_raw_bo_view(&av_out[k], dm_out_bo, (uint64_t)k * 128ULL, &out_info);
                CHECK_EQ_INT(litenpu_session_run_async(sess, &av_in[k], 1u, &av_out[k], 1u, &ahs[k]),
                             LITENPU_OK, "dmabuf async submit");
            }
            for (k = 0u; k < 4u; ++k) {
                CHECK_EQ_INT(litenpu_session_wait(sess, ahs[k], 5000u, &stats),
                             LITENPU_OK, "dmabuf async wait");
            }
            CHECK(memcmp(cons_out, exp16, 4u * 128u) == 0, "dmabuf async 4-slot 0-ULP");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                         4ULL, "dmabuf async 4 TO_DEV syncs");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         4ULL, "dmabuf async 4 FROM_DEV syncs");
        }

        /* Session batch + Context batch (non-coherent + coherent) with IMPORTED_DMABUF */
        {
            litenpu_batch_item_t items[4];
            litenpu_tensor_view_t bv_in[4], bv_out[4];
            uint32_t k;
            for (k = 0u; k < 4u; ++k) {
                init_raw_bo_view(&bv_in[k], dm_in_bo, (uint64_t)k * 128ULL, &in_info);
                init_raw_bo_view(&bv_out[k], dm_out_bo, (uint64_t)k * 128ULL, &out_info);
                memset(&items[k], 0, sizeof(items[k]));
                items[k].inputs  = &bv_in[k];
                items[k].num_in  = 1u;
                items[k].outputs = &bv_out[k];
                items[k].num_out = 1u;
            }
            memcpy(prod_in, in16 + 4u * 128u, 4u * 128u);
            memset(cons_out, 0x55, 4u * 128u);
            spy_reset();
            CHECK_EQ_INT(litenpu_session_run_batch(sess, items, 4u, 0u, &stats),
                         LITENPU_OK, "dmabuf session_run_batch non-coherent");
            CHECK(memcmp(cons_out, exp16 + 4u * 128u, 4u * 128u) == 0, "dmabuf session batch 0-ULP");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                         4ULL, "dmabuf session batch 4 TO_DEV syncs");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         4ULL, "dmabuf session batch 4 FROM_DEV syncs");

            /* Coherent context_run_batch skips cache sync cleanly */
            memcpy(prod_in, in16 + 8u * 128u, 4u * 128u);
            memset(cons_out, 0x44, 4u * 128u);
            spy_reset();
            CHECK_EQ_INT(litenpu_context_run_batch(ctx, items, 4u, LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &stats),
                         LITENPU_OK, "dmabuf context_run_batch coherent");
            CHECK(memcmp(cons_out, exp16 + 8u * 128u, 4u * 128u) == 0, "dmabuf coherent batch 0-ULP");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         0ULL, "dmabuf coherent batch skips in sync");
            CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV, NULL, NULL),
                         0ULL, "dmabuf coherent batch skips out sync");
        }

        /* Runner batch_bo with IMPORTED_DMABUF (16 frames, non-coherent): 0 copies + 16 TO_DEV + 16 FROM_DEV */
        litenpu_runner_reset_io_copy_stats(runner);
        memcpy(prod_in, in16, 16u * 128u);
        memset(cons_out, 0x33, 16u * 128u);
        spy_reset();
        CHECK_EQ_INT(litenpu_runner_run_batch_bo(runner, dm_in_bo, 128u, dm_out_bo, 128u, 16u, 0u, &stats),
                     LITENPU_OK, "dmabuf runner_run_batch_bo 16 frames");
        CHECK(memcmp(cons_out, exp16, 16u * 128u) == 0, "dmabuf batch_bo 16 frames 0-ULP");
        memset(&io_stats, 0, sizeof(io_stats));
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "dmabuf batch io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "dmabuf batch_bo 0 H2C copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "dmabuf batch_bo 0 C2H copies");
        CHECK_EQ_U64(spy_count_bo_syncs(dm_in_bo, LITENPU_SYNC_TO_DEV, NULL, NULL),
                     16ULL, "dmabuf batch_bo 16 TO_DEV syncs");
        CHECK_EQ_U64(spy_count_bo_syncs(dm_out_bo, LITENPU_SYNC_FROM_DEV, NULL, NULL),
                     16ULL, "dmabuf batch_bo 16 FROM_DEV syncs");
        litenpu_runner_destroy(runner);
        runner = NULL;

        litenpu_context_destroy(ctx);
        ctx = NULL;
        litenpu_session_destroy(sess);
        sess = NULL;
        CHECK_EQ_INT(litenpu_bo_free(dev, dm_out_bo), LITENPU_OK, "free dm_out_bo");
        CHECK_EQ_INT(litenpu_bo_free(dev, dm_in_bo), LITENPU_OK, "free dm_in_bo");
        close(fd_out);
        close(fd_in);
        CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev->bctx, (litenpu_mem_kind_t)0),
                     0ULL, "zero leaked imported handles after steady-state");
    }

    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    free(in16);
    free(exp16);
    printf("PASS steady_state_direct_io\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Mode 3: Negative Rejection Matrix & Strict STATE_INOUT Guard
 * ------------------------------------------------------------------------- */
static int test_negative_rejection_matrix(
    const char *gemm_path,
    const char *hybrid_path,
    const char *state_path)
{
    size_t g_len = 0u, h_len = 0u, s_len = 0u;
    uint8_t *g_pkg = read_file_all(gemm_path, &g_len);
    uint8_t *h_pkg = read_file_all(hybrid_path, &h_len);
    uint8_t *s_pkg = read_file_all(state_path, &s_len);
    litenpu_device_t *dev = NULL;
    litenpu_run_stats_t stats;
    litenpu_async_handle_t ah;
    int rc;

    CHECK(g_pkg != NULL && h_pkg != NULL && s_pkg != NULL, "read negative fixtures");

    /* --- 3A. STRICT STATE_INOUT GUARD: DEVICE_ONLY / IMPORTED_USERPTR / IMPORTED_DMABUF -> 0 HW submits --- */
    {
        litenpu_model_t *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_runner_t *runner = NULL;
        litenpu_io_info_t sin_info, sout_info;
        litenpu_bo_t *hv_s0 = NULL, *hv_s1 = NULL;
        litenpu_bo_t *do_state = NULL, *up_state = NULL, *dm_state = NULL;
        void *up_mem = NULL;
        int dm_fd = -1;
        litenpu_bo_t *bad_bos[3];
        const char *bad_names[3] = { "DEVICE_ONLY", "IMPORTED_USERPTR", "IMPORTED_DMABUF" };
        uint64_t jobs0;
        uint32_t k;

        CHECK_EQ_INT(open_spy_device(false, LITENPU_FEAT_FULL, &dev), LITENPU_OK, "open shared dev state");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, s_pkg, s_len, NULL, &model), LITENPU_OK, "load state model");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &sin_info), LITENPU_OK, "state sin_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &sout_info), LITENPU_OK, "state sout_info");
        CHECK_EQ_INT(sin_info.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "sin is STATE_INOUT");
        CHECK_EQ_INT(sout_info.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "sout is STATE_INOUT");

        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "state sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "state ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "state runner");

        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 128ULL, &hv_s0), LITENPU_OK, "hv_s0");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 128ULL, &hv_s1), LITENPU_OK, "hv_s1");
        CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_ARENA, 128ULL, 64ULL,
                                         LITENPU_BO_FLAG_DEVICE_ONLY, &do_state),
                     LITENPU_OK, "do_state");
        CHECK_EQ_INT(posix_memalign(&up_mem, 64u, 128u), 0, "up_mem");
        memset(up_mem, 0, 128u);
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_ARENA, up_mem, 128ULL,
                                               LITENPU_BO_IMPORT_FLAG_WRITE, &up_state),
                     LITENPU_OK, "up_state");
        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 128ULL, 0u, &dm_fd, NULL),
                     LITENPU_OK, "dm_fd");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_ARENA, dm_fd, 0u, &dm_state),
                     LITENPU_OK, "dm_state");

        /* Positive control: HOST_VISIBLE ping-pong BOs succeed cleanly on STATE_INOUT */
        {
            litenpu_tensor_view_t pv_in, pv_out;
            init_raw_bo_view(&pv_in, hv_s0, 0ULL, &sin_info);
            init_raw_bo_view(&pv_out, hv_s1, 0ULL, &sout_info);
            CHECK_EQ_INT(litenpu_session_run(sess, &pv_in, 1u, &pv_out, 1u, &stats),
                         LITENPU_OK, "STATE_INOUT positive HOST_VISIBLE control");
        }

        bad_bos[0] = do_state;
        bad_bos[1] = up_state;
        bad_bos[2] = dm_state;
        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        for (k = 0u; k < 3u; ++k) {
            litenpu_tensor_view_t vin_s, vout_s;
            litenpu_runner_in_t rin_s;
            litenpu_runner_out_t rout_s;
            const char *err_msg = NULL;

            /* Bad BO bound as state_in (valid HOST_VISIBLE hv_s1 as state_out) */
            init_raw_bo_view(&vin_s, bad_bos[k], 0ULL, &sin_info);
            init_raw_bo_view(&vout_s, hv_s1, 0ULL, &sout_info);

            CHECK_EQ_INT(litenpu_session_validate_io_view(&sin_info, &vin_s, &err_msg),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_context_bind_io(ctx, sin_info.name, &vin_s),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_session_run(sess, &vin_s, 1u, &vout_s, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_session_run_async(sess, &vin_s, 1u, &vout_s, 1u, &ah),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_context_run(ctx, &vin_s, 1u, &vout_s, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);

            /* Bad BO bound as state_out (valid HOST_VISIBLE hv_s0 as state_in) */
            init_raw_bo_view(&vin_s, hv_s0, 0ULL, &sin_info);
            init_raw_bo_view(&vout_s, bad_bos[k], 0ULL, &sout_info);
            CHECK_EQ_INT(litenpu_session_validate_io_view(&sout_info, &vout_s, &err_msg),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_context_bind_io(ctx, sout_info.name, &vout_s),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_session_run(sess, &vin_s, 1u, &vout_s, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_session_run_async(sess, &vin_s, 1u, &vout_s, 1u, &ah),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
            CHECK_EQ_INT(litenpu_context_run(ctx, &vin_s, 1u, &vout_s, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);

            /* Direct runner APIs */
            memset(&rin_s, 0, sizeof(rin_s));
            memset(&rout_s, 0, sizeof(rout_s));
            rin_s.bo_opt = bad_bos[k];  rin_s.byte_size = sin_info.byte_size;
            rout_s.bo_opt = hv_s1;      rout_s.byte_size = sout_info.byte_size;
            CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin_s, 1u, &rout_s, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);

            rin_s.bo_opt = hv_s0;
            rout_s.bo_opt = bad_bos[k];
            CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin_s, 1u, &rout_s, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, bad_names[k]);
        }

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "STATE_INOUT negatives: 0 HW jobs submitted");
        CHECK_EQ_U64(g_spy.wptr_writes, 0ULL, "STATE_INOUT negatives: 0 cmdq wptr writes");
        CHECK_EQ_U64(g_spy.ctrl_starts, 0ULL, "STATE_INOUT negatives: 0 single-tile starts");

        CHECK_EQ_INT(litenpu_bo_free(dev, dm_state), LITENPU_OK, "free dm_state");
        CHECK_EQ_INT(litenpu_bo_free(dev, up_state), LITENPU_OK, "free up_state");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_state), LITENPU_OK, "free do_state");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_s1), LITENPU_OK, "free hv_s1");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_s0), LITENPU_OK, "free hv_s0");
        close(dm_fd);
        free(up_mem);
        CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev->bctx, (litenpu_mem_kind_t)0),
                     0ULL, "state_inout zero imported leaks");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* --- 3B. Pure-HW GEMM negative matrix (misaligned, OOB, strided, quant, RO userptr out, overlap, FORCE_CPU, PCIe VRAM) --- */
    {
        litenpu_model_t *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_runner_t *runner = NULL;
        litenpu_io_info_t in_info, out_info;
        litenpu_bo_t *dm_in = NULL, *dm_out = NULL, *up_ro = NULL, *up_rw = NULL;
        int fd_in = -1, fd_out = -1;
        void *up_mem = NULL;
        uint8_t dummy_host[128];
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        uint64_t jobs0;

        CHECK_EQ_INT(open_spy_device(false, LITENPU_FEAT_FULL, &dev), LITENPU_OK, "open shared gemm neg");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, g_pkg, g_len, NULL, &model), LITENPU_OK, "load gemm");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 256ULL, 0u, &fd_in, NULL), LITENPU_OK, "fd_in");
        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 256ULL, 0u, &fd_out, NULL), LITENPU_OK, "fd_out");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_INPUT, fd_in, 0u, &dm_in), LITENPU_OK, "dm_in");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_OUTPUT, fd_out, 0u, &dm_out), LITENPU_OK, "dm_out");

        CHECK_EQ_INT(posix_memalign(&up_mem, 64u, 256u), 0, "up_mem");
        memset(up_mem, 0, 256u);
        /* Misaligned userptr import rejected */
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, (uint8_t *)up_mem + 16u, 128ULL, 0u, &up_ro),
                     LITENPU_ERR_ALIGNMENT, "misaligned userptr rejected");
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, up_mem, 256ULL, 0u, &up_ro),
                     LITENPU_OK, "ro userptr import");
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_OUTPUT, up_mem, 256ULL,
                                               LITENPU_BO_IMPORT_FLAG_WRITE, &up_rw),
                     LITENPU_OK, "rw userptr import");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        /* Misaligned bo_offset on IMPORTED_DMABUF */
        init_raw_bo_view(&vin, dm_in, 16ULL, &in_info);
        init_raw_bo_view(&vout, dm_out, 0ULL, &out_info);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_ALIGNMENT, "dmabuf misaligned bo_offset rejected");

        /* Out-of-range bo_offset on IMPORTED_DMABUF */
        init_raw_bo_view(&vin, dm_in, 192ULL, &in_info);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_BOUNDS, "dmabuf OOB bo_offset rejected");

        /* view.data != NULL on IMPORTED_DMABUF */
        init_raw_bo_view(&vin, dm_in, 0ULL, &in_info);
        vin.data = dummy_host;
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_INVALID_ARG, "dmabuf view.data != NULL rejected");

        /* Strided (non-contiguous) view on IMPORTED_DMABUF */
        init_raw_bo_view(&vin, dm_in, 0ULL, &in_info);
        vin.byte_strides[0] = 256;
        vin.byte_strides[1] = 32;
        vin.byte_strides[2] = 1;
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_UNSUPPORTED_OP, "dmabuf strided rejected");

        /* FP32 quantization view on IMPORTED_DMABUF */
        init_raw_bo_view(&vin, dm_in, 0ULL, &in_info);
        vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_BOUNDS, "dmabuf fp32 OOB/quant rejected");
        /* Even with plenty of space in dmabuf, FP32 quant is UNSUPPORTED_OP */
        {
            int fd_big = -1;
            litenpu_bo_t *dm_big = NULL;
            CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 1024ULL, 0u, &fd_big, NULL), LITENPU_OK, "fd_big");
            CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_INPUT, fd_big, 0u, &dm_big), LITENPU_OK, "dm_big");
            init_raw_bo_view(&vin, dm_big, 0ULL, &in_info);
            vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
            CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, "dmabuf fp32 quant rejected");
            CHECK_EQ_INT(litenpu_bo_free(dev, dm_big), LITENPU_OK, "free dm_big");
            close(fd_big);
        }

        /* Overlapping IMPORTED_DMABUF input & output rejected */
        init_raw_bo_view(&vin, dm_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, dm_in, 0ULL, &out_info);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_UNSUPPORTED_OP, "dmabuf overlap session rejected");
        CHECK_EQ_INT(litenpu_runner_run_batch_bo(runner, dm_in, 128u, dm_in, 128u, 2u, 0u, &stats),
                     LITENPU_ERR_UNSUPPORTED_OP, "dmabuf overlap batch_bo rejected");

        /* Unaligned frame_stride in batch_bo rejected for IMPORTED_DMABUF */
        CHECK_EQ_INT(litenpu_runner_run_batch_bo(runner, dm_in, 132u, dm_out, 128u, 2u, 0u, &stats),
                     LITENPU_ERR_BOUNDS, "dmabuf batch_bo unaligned/OOB stride rejected");
        {
            int fd_b1 = -1, fd_b2 = -1;
            litenpu_bo_t *b1 = NULL, *b2 = NULL;
            CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 512ULL, 0u, &fd_b1, NULL), LITENPU_OK, "fd_b1");
            CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 512ULL, 0u, &fd_b2, NULL), LITENPU_OK, "fd_b2");
            CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_INPUT, fd_b1, 0u, &b1), LITENPU_OK, "b1");
            CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_OUTPUT, fd_b2, 0u, &b2), LITENPU_OK, "b2");
            CHECK_EQ_INT(litenpu_runner_run_batch_bo(runner, b1, 132u, b2, 128u, 2u, 0u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, "dmabuf batch_bo unaligned frame_stride rejected");
            CHECK_EQ_INT(litenpu_bo_free(dev, b2), LITENPU_OK, "free b2");
            CHECK_EQ_INT(litenpu_bo_free(dev, b1), LITENPU_OK, "free b1");
            close(fd_b2);
            close(fd_b1);
        }

        /* Read-only IMPORTED_USERPTR bound as OUTPUT rejected everywhere (0 HW submits!) */
        init_raw_bo_view(&vin, up_rw, 0ULL, &in_info);
        init_raw_bo_view(&vout, up_ro, 0ULL, &out_info);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_ERR_UNSUPPORTED_OP, "RO userptr as output session rejected");
        CHECK_EQ_INT(litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah),
                     LITENPU_ERR_UNSUPPORTED_OP, "RO userptr as output async rejected");
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = up_rw; rin.byte_size = 128u;
        rout.bo_opt = up_ro; rout.byte_size = 128u;
        CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats),
                     LITENPU_ERR_UNSUPPORTED_OP, "RO userptr as output runner rejected");
        CHECK_EQ_INT(litenpu_runner_run_batch_bo(runner, up_rw, 128u, up_ro, 128u, 1u, 0u, &stats),
                     LITENPU_ERR_UNSUPPORTED_OP, "RO userptr as output batch_bo rejected");

        /* FORCE_CPU with host_ptr == NULL IMPORTED_DMABUF -> UNSUPPORTED_OP, 0 NULL deref */
        {
            litenpu_session_cfg_t scfg;
            litenpu_session_t *fsess = NULL;
            litenpu_runner_cfg_t rcfg;
            litenpu_runner_t *frunner = NULL;
            litenpu_session_cfg_init_default(&scfg);
            scfg.override_runner_cfg = true;
            scfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
            CHECK_EQ_INT(litenpu_session_create(model, &scfg, &fsess), LITENPU_OK, "create force_cpu sess");
            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
            CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, &rcfg, &frunner), LITENPU_OK, "create force_cpu runner");

            init_raw_bo_view(&vin, dm_in, 0ULL, &in_info);
            init_raw_bo_view(&vout, dm_out, 0ULL, &out_info);
            CHECK_EQ_INT(litenpu_session_run(fsess, &vin, 1u, &vout, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU dmabuf sess rejected");
            CHECK_EQ_INT(litenpu_session_run_async(fsess, &vin, 1u, &vout, 1u, &ah),
                         LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU dmabuf async rejected");
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = dm_in; rin.byte_size = 128u;
            rout.bo_opt = dm_out; rout.byte_size = 128u;
            CHECK_EQ_INT(litenpu_runner_run_multi(frunner, &rin, 1u, &rout, 1u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU dmabuf runner rejected");
            CHECK_EQ_INT(litenpu_runner_run_batch_bo(frunner, dm_in, 128u, dm_out, 128u, 1u, 0u, &stats),
                         LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU dmabuf batch_bo rejected");
            litenpu_runner_destroy(frunner);
            litenpu_session_destroy(fsess);
        }

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "pure-HW negatives: 0 HW jobs submitted");
        CHECK_EQ_U64(g_spy.wptr_writes, 0ULL, "pure-HW negatives: 0 wptr writes");

        CHECK_EQ_INT(litenpu_bo_free(dev, up_rw), LITENPU_OK, "free up_rw");
        CHECK_EQ_INT(litenpu_bo_free(dev, up_ro), LITENPU_OK, "free up_ro");
        CHECK_EQ_INT(litenpu_bo_free(dev, dm_out), LITENPU_OK, "free dm_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, dm_in), LITENPU_OK, "free dm_in");
        close(fd_out);
        close(fd_in);
        free(up_mem);
        CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev->bctx, (litenpu_mem_kind_t)0),
                     0ULL, "gemm neg zero imported leaks");
        litenpu_runner_destroy(runner);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* --- 3C. Hybrid CPU-fallback model with host_ptr == NULL IMPORTED_DMABUF -> 0 NULL deref, 0 HW jobs --- */
    {
        litenpu_model_t *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_runner_t *runner = NULL;
        litenpu_io_info_t in_info, out_info;
        litenpu_bo_t *dm_in = NULL, *dm_out = NULL;
        int fd_in = -1, fd_out = -1;
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        uint64_t jobs0;

        CHECK_EQ_INT(open_spy_device(false, 0x03u, &dev), LITENPU_OK, "open CNN shared dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, h_pkg, h_len, NULL, &model), LITENPU_OK, "load hybrid");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "hybrid in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "hybrid out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "hybrid sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "hybrid ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "hybrid runner");

        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 256ULL, 0u, &fd_in, NULL), LITENPU_OK, "h fd_in");
        CHECK_EQ_INT(litenpu_mock_bctx_dmabuf_create(dev->bctx, 256ULL, 0u, &fd_out, NULL), LITENPU_OK, "h fd_out");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_INPUT, fd_in, 0u, &dm_in), LITENPU_OK, "h dm_in");
        CHECK_EQ_INT(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_OUTPUT, fd_out, 0u, &dm_out), LITENPU_OK, "h dm_out");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();
        init_raw_bo_view(&vin, dm_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, dm_out, 0ULL, &out_info);

        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "hybrid CPU fallback dmabuf sync rejected");
        rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "hybrid CPU fallback dmabuf async rejected");
        rc = litenpu_context_run_async(ctx, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "hybrid CPU fallback dmabuf ctx async rejected");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = dm_in; rin.byte_size = in_info.byte_size;
        rout.bo_opt = dm_out; rout.byte_size = out_info.byte_size;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "hybrid CPU fallback dmabuf runner rejected");
        rc = litenpu_runner_run_batch_bo(runner, dm_in, 64u, dm_out, 64u, 2u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "hybrid CPU fallback dmabuf batch_bo rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "hybrid CPU fallback: 0 HW jobs submitted");
        CHECK_EQ_U64(g_spy.wptr_writes, 0ULL, "hybrid CPU fallback: 0 wptr writes");

        CHECK_EQ_INT(litenpu_bo_free(dev, dm_out), LITENPU_OK, "free h dm_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, dm_in), LITENPU_OK, "free h dm_in");
        close(fd_out);
        close(fd_in);
        CHECK_EQ_U64(litenpu_mock_bctx_active_imported_handles(dev->bctx, (litenpu_mem_kind_t)0),
                     0ULL, "hybrid zero imported leaks");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    free(g_pkg);
    free(h_pkg);
    free(s_pkg);
    printf("PASS negative_rejection_matrix\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <mode> [args...]\n", argv[0]);
        return 2;
    }
    if (init_spy_ops() != 0) {
        return 1;
    }
    if (strcmp(argv[1], "mock_bm_parity") == 0) {
        return test_mock_and_baremetal_parity();
    }
    if (strcmp(argv[1], "steady_state") == 0) {
        CHECK(argc == 5, "steady_state needs pkg in16 exp16");
        return test_steady_state_direct_io(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "negative") == 0) {
        CHECK(argc == 5, "negative needs gemm hybrid state");
        return test_negative_rejection_matrix(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 2;
}
"""


def _compile_npu_dev_harness(work_dir: Path, cc: str, env: dict[str, str]) -> Path:
    sub = work_dir / "npu_dev_dmabuf"
    sub.mkdir(parents=True, exist_ok=True)
    src = sub / "npu_dev_dmabuf_harness.c"
    exe = sub / "npu_dev_dmabuf_harness"
    src.write_text(_NPU_DEV_DMABUF_HARNESS_C, encoding="utf-8")

    inc_dir = _DRIVER_DIR / "include"
    int_dir = _DRIVER_DIR / "include" / "internal"
    com_dir = _DRIVER_DIR / "common"
    bak_dir = _DRIVER_DIR / "backends"

    extra_srcs = [
        str(com_dir / "litenpu_bo.c"),
        str(com_dir / "litenpu_pool.c"),
        str(com_dir / "litenpu_reloc_binding.c"),
        str(com_dir / "litenpu_scheduler.c"),
        str(com_dir / "litenpu_scheduler_wait.c"),
        str(bak_dir / "linux_platform.c"),
    ]
    cmd = (
        [
            cc,
            "-std=gnu11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            f"-I{bak_dir}",
            f"-I{_KDIR / 'include'}",
            str(src),
        ]
        + extra_srcs
        + ["-pthread", "-o", str(exe)]
    )
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"npu_dev dmabuf harness compile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return exe


def _compile_runtime_harness(work_dir: Path, cc: str, env: dict[str, str]) -> Path:
    sub = work_dir / "runtime_direct_io"
    obj_dir = sub / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    harness_c = sub / "runtime_direct_io_harness.c"
    harness_c.write_text(_RUNTIME_DIRECT_IO_HARNESS_C, encoding="utf-8")

    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    bm_src = _DRIVER_DIR / "backends" / "backend_baremetal.c"

    all_srcs = list(common_srcs) + list(mock_srcs) + [bm_src, harness_c]
    inc_flags = [
        f"-I{_DRIVER_DIR / 'include'}",
        f"-I{_DRIVER_DIR / 'include' / 'internal'}",
        f"-I{_DRIVER_DIR / 'common'}",
        f"-I{_DRIVER_DIR / 'backends'}",
        f"-I{_REPO_ROOT / 'software' / 'include'}",
    ]
    base_flags = [
        cc,
        "-std=c99",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
    ] + inc_flags

    objs: list[Path] = []
    compile_jobs: list[tuple[Path, Path]] = []
    for idx, src in enumerate(all_srcs):
        obj = obj_dir / f"{idx:02d}_{src.stem}.o"
        objs.append(obj)
        compile_jobs.append((src, obj))

    def _compile_one(job: tuple[Path, Path]) -> None:
        src, obj = job
        cmd = base_flags + ["-c", str(src), "-o", str(obj)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"C99 ASAN compile failed ({src}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        list(pool.map(_compile_one, compile_jobs))

    exe = sub / "runtime_direct_io_harness"
    link_cmd = (
        [cc, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        + [str(o) for o in objs]
        + ["-lm", "-lpthread", "-o", str(exe)]
    )
    proc = subprocess.run(link_cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Runtime ASAN harness link failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return exe


class TestD2B4c5cImportedDirectIO(unittest.TestCase):
    """Stage 2B WP D2B.4c + D2B.5c: internal DMABUF lifecycle & USERPTR/DMABUF direct-IO."""

    _env: dict[str, str]
    _work: Path
    _fixtures: _Fixtures
    _npu_dev_exe: Path
    _runtime_exe: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._env = get_tool_env(include_vivado=False)
        cls._work = get_build_dir("verify", "test_d2b_4c_5c_imported_direct_io")
        shutil.rmtree(cls._work, ignore_errors=True)
        cls._work.mkdir(parents=True, exist_ok=True)
        cc = _find_cc(path=cls._env.get("PATH"))
        cls._fixtures = _compile_fixtures(cls._work / "fixtures")
        cls._npu_dev_exe = _compile_npu_dev_harness(cls._work, cc, cls._env)
        cls._runtime_exe = _compile_runtime_harness(cls._work, cc, cls._env)

    def _run_asan(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        run_env = dict(self._env)
        run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        return subprocess.run(argv, env=run_env, capture_output=True, text=True)

    def test_01_npu_dev_dmabuf_lifecycle_ioctl_intercept(self) -> None:
        """backend_npu_dev.c + litenpu_bo.c 0x14/0x15/0x18/0x13/0x11 lifecycle under ASAN+UBSAN."""
        proc = self._run_asan([str(self._npu_dev_exe)])
        self.assertEqual(
            proc.returncode,
            0,
            f"npu_dev dmabuf harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertNotIn("FAIL ", proc.stdout)
        self.assertIn("SUMMARY ", proc.stdout)
        self.assertIn("fail=0", proc.stdout)
        for token in (
            "PASS mem_ext_wires_dmabuf_hooks",
            "PASS import_dmabuf_ok",
            "PASS import_dispatches_0x14_and_0x18_zero_mmap",
            "PASS import_bo_metadata_populated_from_query",
            "PASS import_sync_to_dev",
            "PASS import_sync_range_from_dev",
            "PASS import_bo_write_rejected",
            "PASS import_bo_read_rejected",
            "PASS import_destroy_issued_zero_munmap_zero_leaks",
            "PASS export_dispatches_0x15",
            "PASS errno_eopnotsupp_maps_unsupported",
            "PASS errno_einval_maps_invalid_arg",
            "PASS errno_ebadf_maps_invalid_arg",
            "PASS query_eio_destroyed_zero_leaks",
            "PASS pcie_import_dmabuf_rejected",
            "PASS pcie_import_zero_ioctls",
            "PASS close_destroys_live_dmabuf_zero_munmap_zero_leaks",
        ):
            self.assertIn(token, proc.stdout, f"Missing expected pass token: {token}")

    def test_02_mock_dmabuf_and_baremetal_parity(self) -> None:
        """backend_mock.c full DMABUF parity + backend_baremetal.c unsupported parity under ASAN+UBSAN."""
        proc = self._run_asan([str(self._runtime_exe), "mock_bm_parity"])
        self.assertEqual(
            proc.returncode,
            0,
            f"mock/baremetal parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS mock_and_baremetal_parity", proc.stdout)

    def test_03_imported_direct_io_steady_state_and_cache_sync(self) -> None:
        """IMPORTED_USERPTR & IMPORTED_DMABUF 16-step steady-state: 0-ULP, 0 copies, physical sync preserved."""
        proc = self._run_asan(
            [
                str(self._runtime_exe),
                "steady_state",
                str(self._fixtures.gemm_pkg),
                str(self._fixtures.gemm_in16),
                str(self._fixtures.gemm_exp16),
            ]
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"steady-state direct-IO failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS steady_state_direct_io", proc.stdout)

    def test_04_negative_rejection_matrix_and_state_inout_guard(self) -> None:
        """Strict STATE_INOUT guard, RO userptr out, CPU-fallback NULL safety, misalignment/OOB/overlap."""
        proc = self._run_asan(
            [
                str(self._runtime_exe),
                "negative",
                str(self._fixtures.gemm_pkg),
                str(self._fixtures.hybrid_pkg),
                str(self._fixtures.state_pkg),
            ]
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"negative rejection matrix failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS negative_rejection_matrix", proc.stdout)

    def test_05_public_abi_symbol_table_invariance(self) -> None:
        """ADR-0019: liblitenpu.so preserves exact 65 @@LITENPU_1.0 + 6 @@LITENPU_1.1 and 0 public dmabuf symbols."""
        nm = shutil.which("nm", path=self._env.get("PATH"))
        if nm is None:
            self.skipTest("nm unavailable")
        so_dir = get_build_dir("stage2b_builds", "driver_4c5c")
        so_path = so_dir / "liblitenpu.so"
        if not so_path.is_file():
            mk = subprocess.run(
                ["make", "-C", str(_DRIVER_DIR), f"OUT_DIR={so_dir}", "-j4", "all"],
                env=self._env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(mk.returncode, 0, f"driver build failed:\n{mk.stderr}")
        self.assertTrue(so_path.is_file(), f"missing {so_path}")

        res = subprocess.run(
            [nm, "-D", "--defined-only", str(so_path)],
            env=self._env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"nm failed:\n{res.stderr}")
        v10 = []
        v11 = []
        for line in res.stdout.splitlines():
            parts = line.split()
            if not parts:
                continue
            sym = parts[-1]
            self.assertNotIn("dmabuf", sym.lower(), f"Forbidden public dmabuf export: {sym}")
            if sym.endswith("@@LITENPU_1.0"):
                v10.append(sym)
            elif sym.endswith("@@LITENPU_1.1"):
                v11.append(sym)
        self.assertEqual(len(v10), 65, f"Expected 65 @@LITENPU_1.0 symbols, got {len(v10)}: {v10}")
        self.assertEqual(len(v11), 6, f"Expected 6 @@LITENPU_1.1 symbols, got {len(v11)}: {v11}")


if __name__ == "__main__":
    unittest.main()
