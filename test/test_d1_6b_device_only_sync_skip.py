#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.6b + L1.2a-2 tests: explicit `memory_kind` host-sync skip
for `DEVICE_ONLY` (and `ONCHIP`) BOs across `litenpu_range_sync.c`,
`litenpu_executor.c`, and `litenpu_runner_async.c`, while strictly preserving
exact range coalescing and `TO_DEV`/`FROM_DEV` host sync semantics on
`HOST_VISIBLE`, `IMPORTED_USERPTR`, and `IMPORTED_DMABUF` BOs.

Builds a standalone C99 test harness against the real `driver/common/` runtime
and `backend_mock.c` (resolved from canonical `driver/sources.mk`, compiled
with `-Wall -Wextra -Werror` under `${LITENPU_BUILD_DIR:-build}/stage1_builds/test_d1_6b`)
wrapped by a counting `mem_sync64` spy backend, and verifies:
  1. `litenpu_range_sync_*`:
     - `DEVICE_ONLY` root and subview BOs trigger exact 0 `mem_sync64` calls
       (`TO_DEV`, `FROM_DEV`, `TO_DEV|FROM_DEV`, and direct `plan.ranges[]`
       including full-cache carrier mode), while preserving bounds validation.
     - `HOST_VISIBLE` root and subview BOs preserve exact range coalescing,
       disjoint-range/direction separation, and `mem_sync64` call arguments
       (including mixed plans with `DEVICE_ONLY` + `HOST_VISIBLE`).
     - `ONCHIP` BOs trigger exact 0 `mem_sync64` calls.
     - `IMPORTED_USERPTR` (root and subview) and `IMPORTED_DMABUF` BOs still
       trigger exact `mem_sync64` calls (sync-skip never leaks onto them).
     - Legacy `HOST_VISIBLE` BO with `host_ptr == NULL` still triggers
       `mem_sync64` (proving classification uses explicit `memory_kind`,
       never `host_ptr == NULL`).
  2. `litenpu_executor.c` sync paths & sync schedule cache:
     - `DEVICE_ONLY` root and subview slot overrides trigger exact 0
       `mem_sync64` calls on both cold build and warm cache hit (`TO_DEV` and
       `FROM_DEV`) on pure-HW and hybrid plans.
     - `HOST_VISIBLE` overrides immediately following `DEVICE_ONLY` (including
       in-place struct reuse changing only `memory_kind`) trigger exact
       `mem_sync64` calls (bidirectional negative check & cache isolation).
     - Mixed `DEVICE_ONLY` + `HOST_VISIBLE` overrides sync only the
       `HOST_VISIBLE` side.
     - `ONCHIP` overrides trigger 0 `mem_sync64` calls; `IMPORTED_USERPTR`
       overrides still trigger exact `mem_sync64` calls.
     - `litenpu_range_sync_plan_add_resolved_prevalidated` skips `DEVICE_ONLY`
       cleanly and syncs `HOST_VISIBLE`/`IMPORTED_USERPTR`.
  3. `litenpu_runner_async.c` sync/async/batch paths:
     - `HOST_VISIBLE` and `IMPORTED_USERPTR` direct-IO sync/async and batch-BO
       runs pass 0-ULP vs `GoldenTileEmulator` and still emit expected exact
       `TO_DEV`/`FROM_DEV` `mem_sync64` calls on caller BOs.
     - Eligible `DEVICE_ONLY` direct-IO runs (`litenpu_runner_run_batch_bo`,
       `litenpu_runner_run_multi`, `litenpu_runner_submit_async`) succeed
       0-ULP with exact 0 non-ring `mem_sync64` calls (D1.7 enabled), while
       ineligible cases (overlapping `DEVICE_ONLY`, `IMPORTED_DMABUF`, `ONCHIP`)
       still reject pre-submit with exact 0 `mem_sync64` calls.
  4. Strict RV32 ILP32 freestanding compile (`-std=c99 -ffreestanding
     -march=rv32im -mabi=ilp32 -Wall -Wextra -Werror`) on all three touched
     common runtime files.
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
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (  # noqa: E402
    GoldenTileEmulator,
    compile_onnx_to_package,
)
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder  # noqa: E402


_WORK_ROOT = get_build_dir("stage1_builds", "test_d1_6b")
_DRIVER_DIR = Path(get_driver_dir())
_SOURCES_MK = _DRIVER_DIR / "sources.mk"


def _find_cc(path: str | None = None) -> str:
    candidate = os.environ.get("CC", "").strip()
    if candidate:
        resolved = shutil.which(candidate, path=path)
        if resolved is None:
            raise RuntimeError(f"CC={candidate!r} not found (no silent skip)")
        return resolved
    for name in ("gcc", "cc", "clang"):
        resolved = shutil.which(name, path=path)
        if resolved is not None:
            return resolved
    raise RuntimeError("Host C compiler (CC / gcc) required (no silent skip)")


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve a make source variable from canonical `driver/sources.mk`."""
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


@dataclass(frozen=True)
class _CompiledFixture:
    name: str
    pkg: Path
    in_bytes: Path
    exp_bytes: Path
    in_size: int
    out_size: int


def _compile_fixtures(root: Path) -> dict[str, _CompiledFixture]:
    root.mkdir(parents=True, exist_ok=True)
    cfg_full = HardwareConfig(features=HWFeature.FULL)
    cfg_cnn = HardwareConfig(features=HWFeature.CNN)
    out: dict[str, _CompiledFixture] = {}

    # 1. Pure-HW single-segment INT8 GEMM (64B aligned, 128B in / 128B out).
    rng = np.random.default_rng(202612286)
    b = OnnxQDQGraphBuilder("d16b_pure_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp = compile_onnx_to_package(m, hw_config=cfg_full)
    in_arr = rng.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
    exp = np.asarray(
        GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_full).run(in_arr)
    ).reshape(-1).astype(np.int8)
    p_pkg = root / "pure_gemm.pkg.bin"
    p_in = root / "pure_gemm.in.bin"
    p_exp = root / "pure_gemm.exp.bin"
    p_pkg.write_bytes(comp.pkg_bytes)
    p_in.write_bytes(in_arr.tobytes())
    p_exp.write_bytes(exp.tobytes())
    out["pure_gemm"] = _CompiledFixture(
        "pure_gemm", p_pkg, p_in, p_exp, int(in_arr.nbytes), int(exp.nbytes)
    )

    # 2. Hybrid model (HW -> CPU fallback LayerNorm on CNN-only target -> HW) to
    # exercise the non-pure-HW provenance tracker path in `litenpu_executor.c`.
    rng2 = np.random.default_rng(202612287)
    b2 = OnnxQDQGraphBuilder("d16b_hybrid_gemm", act_dtype=DType.INT8)
    x2 = b2.qdq("X", "in", 0.03, 0)
    h2 = b2.linear(rng2, x2, "fc1", 16, 16, act="relu")
    ln2 = b2.layernorm(rng2, h2, "ln", 16)
    y2 = b2.linear(rng2, ln2, "fc2", 16, 16, act="relu")
    m2 = b2.finalize("X", (1, 8, 16), y2, (1, 8, 16))
    comp2 = compile_onnx_to_package(m2, hw_config=cfg_cnn)
    in2 = rng2.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
    exp2 = np.asarray(
        GoldenTileEmulator(comp2.pkg_bytes, hw_config=cfg_cnn).run(in2)
    ).reshape(-1).astype(np.int8)
    p2_pkg = root / "hybrid_gemm.pkg.bin"
    p2_in = root / "hybrid_gemm.in.bin"
    p2_exp = root / "hybrid_gemm.exp.bin"
    p2_pkg.write_bytes(comp2.pkg_bytes)
    p2_in.write_bytes(in2.tobytes())
    p2_exp.write_bytes(exp2.tobytes())
    out["hybrid_gemm"] = _CompiledFixture(
        "hybrid_gemm", p2_pkg, p2_in, p2_exp, int(in2.nbytes), int(exp2.nbytes)
    )

    return out


_HARNESS_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

#include "litenpu_internal.h"
#include "litenpu_bo.h"
#include "litenpu_range_sync.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_runner.h"

static bool find_owner_slot(
    const litenpu_rt_model_t *rt,
    uint8_t                   owner_class,
    uint32_t                 *slot_out)
{
    uint32_t i;
    uint32_t n = litenpu_rt_model_slot_count(rt);
    for (i = 0u; i < n; ++i) {
        const litenpu_rt_slot_t *ms = litenpu_rt_model_get_slot(rt, i);
        if (ms != NULL && ms->owner_class == owner_class) {
            *slot_out = i;
            return true;
        }
    }
    return false;
}

extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void);
extern uint32_t litenpu_test_exec_sync_cache_hits;
extern uint32_t litenpu_test_exec_sync_cache_misses;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_RC(rc_val, exp_val, msg)                                         \
    do {                                                                       \
        int _r = (rc_val);                                                     \
        int _e = (exp_val);                                                    \
        if (_r != _e) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s (got=%d [%s], exp=%d [%s])\n",   \
                    __FILE__, __LINE__, (msg),                                 \
                    _r, litenpu_strerror(_r), _e, litenpu_strerror(_e));       \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define SPY_MAX_EVENTS 256u

typedef struct {
    litenpu_dev_addr_t dev_addr;
    void              *host_ptr;
    uint64_t           size;
    uint32_t           dir;
} spy_sync_event_t;

typedef struct {
    uint64_t         total_calls;
    uint64_t         to_dev_calls;
    uint64_t         from_dev_calls;
    uint32_t         logged;
    spy_sync_event_t events[SPY_MAX_EVENTS];
} spy_sync_log_t;

static const litenpu_backend_ops_t *g_real_ops = NULL;
static litenpu_backend_ops_t        g_spy_ops;
static litenpu_backend_ops_t        g_spy_fullcache_ops;
static spy_sync_log_t               g_spy;

static const litenpu_backend_sync_caps_registration_t g_spy_fullcache_caps_reg
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_SYNC_CAPS_SECTION) = {
        &g_spy_fullcache_ops,
        (uint32_t)(LITENPU_SYNC_CAP_TO_FULL_CACHE | LITENPU_SYNC_CAP_FROM_FULL_CACHE)
    };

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
    g_spy.total_calls += 1ULL;
    if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
        g_spy.to_dev_calls += 1ULL;
    }
    if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
        g_spy.from_dev_calls += 1ULL;
    }
    if (g_spy.logged < SPY_MAX_EVENTS) {
        g_spy.events[g_spy.logged].dev_addr = dev_addr;
        g_spy.events[g_spy.logged].host_ptr = host_ptr;
        g_spy.events[g_spy.logged].size     = size;
        g_spy.events[g_spy.logged].dir      = dir;
        g_spy.logged += 1u;
    }
    return g_real_ops->mem_sync64(bctx, dev_addr, host_ptr, size, dir);
}

static uint32_t spy_count_matching_range(
    litenpu_dev_addr_t base,
    uint64_t           span,
    uint32_t           dir_mask)
{
    uint32_t i;
    uint32_t count = 0u;
    for (i = 0u; i < g_spy.logged; ++i) {
        const spy_sync_event_t *e = &g_spy.events[i];
        if ((e->dir & dir_mask) != 0u &&
            e->dev_addr >= base &&
            e->size > 0ULL &&
            (e->dev_addr - base) < span) {
            count += 1u;
        }
    }
    return count;
}

static bool spy_has_exact_event(
    litenpu_dev_addr_t dev_addr,
    uint64_t           size,
    uint32_t           dir)
{
    uint32_t i;
    for (i = 0u; i < g_spy.logged; ++i) {
        const spy_sync_event_t *e = &g_spy.events[i];
        if (e->dev_addr == dev_addr && e->size == size && e->dir == dir) {
            return true;
        }
    }
    return false;
}

static uint32_t spy_count_non_ring_calls(const litenpu_device_t *dev)
{
    uint32_t i;
    uint32_t c;
    uint32_t count = 0u;
    for (i = 0u; i < g_spy.logged; ++i) {
        const spy_sync_event_t *e = &g_spy.events[i];
        bool is_ring = false;
        for (c = 0u; dev != NULL && c < dev->num_cores; ++c) {
            uint64_t r0 = dev->cores[c].ring_dev_addr;
            uint64_t rs = dev->cores[c].ring_alloc_bytes;
            if (rs > 0ULL && e->dev_addr >= r0 && (e->dev_addr - r0) < rs) {
                is_ring = true;
                break;
            }
        }
        if (!is_ring) {
            count += 1u;
        }
    }
    return count;
}

static void *test_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void *ptr = NULL;
    size_t eff = (align < sizeof(void *)) ? sizeof(void *) : align;
    (void)user_ctx;
    if (posix_memalign(&ptr, eff, (size == 0u) ? 1u : size) != 0) {
        return NULL;
    }
    return ptr;
}

static void test_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

static int init_spy_ops(void)
{
    const litenpu_backend_mem_ext_ops_t *ext;
    int rc;

    g_real_ops = litenpu_backend_mock_ops();
    ext        = litenpu_backend_mock_mem_ext_ops();
    CHECK(g_real_ops != NULL && ext != NULL, "mock ops & mem_ext available");

    g_spy_ops = *g_real_ops;
    g_spy_ops.mem_sync64 = spy_mem_sync64;
    rc = litenpu_backend_mem_ext_register_explicit(&g_spy_ops, ext);
    CHECK(rc == LITENPU_OK, "register spy_ops mem_ext");

    g_spy_fullcache_ops = *g_real_ops;
    g_spy_fullcache_ops.mem_sync64 = spy_mem_sync64;
    rc = litenpu_backend_mem_ext_register_explicit(&g_spy_fullcache_ops, ext);
    CHECK(rc == LITENPU_OK, "register spy_fullcache_ops mem_ext");
    return 0;
}

static int open_spy_device(
    bool                  device_local,
    uint32_t              feature_mask,
    uint32_t              onchip_kb,
    bool                  full_cache,
    litenpu_device_t    **dev_out)
{
    litenpu_mock_cfg_t   mcfg;
    litenpu_device_cfg_t dcfg;
    void                *bctx = NULL;
    const litenpu_backend_ops_t *ops = full_cache ? &g_spy_fullcache_ops : &g_spy_ops;
    int rc;

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.mem_is_device_local = device_local ? 1u : 0u;
    mcfg.has_mem_local       = true;
    mcfg.onchip_kb           = onchip_kb;
    mcfg.use_zero_onchip     = (onchip_kb == 0u);
    mcfg.feature_mask        = feature_mask;
    mcfg.has_feature_mask    = true;

    rc = g_real_ops->open("mock://1", &mcfg, &bctx);
    CHECK(rc == LITENPU_OK && bctx != NULL, "open mock bctx");

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.platform_hooks.host_alloc = test_host_alloc;
    dcfg.platform_hooks.host_free  = test_host_free;
    rc = litenpu_open_with_backend(ops, bctx, true, &dcfg, dev_out);
    if (rc != LITENPU_OK) {
        g_real_ops->close(bctx);
    }
    CHECK(rc == LITENPU_OK && *dev_out != NULL, "open device with spy ops");
    return 0;
}

static uint8_t *read_file_all(const char *path, size_t *len_out)
{
    FILE    *fp;
    long     sz;
    uint8_t *buf;

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

/* ============================================================================
 * Case 1: `litenpu_range_sync_*` across all `litenpu_mem_kind_t` values
 * ============================================================================ */
static int test_range_sync_all_kinds(void)
{
    litenpu_device_t *dev_local = NULL;
    litenpu_device_t *dev_shared = NULL;
    litenpu_device_t *dev_fc = NULL;
    litenpu_bo_t *bo_do = NULL;
    litenpu_bo_t *bo_do_sub = NULL;
    litenpu_bo_t *bo_hv = NULL;
    litenpu_bo_t *bo_hv_sub = NULL;
    litenpu_bo_t *bo_oc = NULL;
    litenpu_bo_t *bo_uptr = NULL;
    litenpu_bo_t *bo_uptr_sub = NULL;
    litenpu_bo_t *bo_ext_null = NULL;
    litenpu_bo_t *bo_fc_do = NULL;
    litenpu_bo_t *bo_fc_hv = NULL;
    litenpu_range_sync_plan_t plan;
    litenpu_range_sync_metrics_t metrics;
    static uint8_t userptr_buf[512] __attribute__((aligned(64)));
    int rc;

    CHECK(open_spy_device(true, LITENPU_FEAT_FULL, 64u, false, &dev_local) == 0,
          "open discrete spy dev");
    CHECK(open_spy_device(false, LITENPU_FEAT_FULL, 64u, false, &dev_shared) == 0,
          "open shared spy dev");
    CHECK(open_spy_device(true, LITENPU_FEAT_FULL, 64u, true, &dev_fc) == 0,
          "open full-cache spy dev");

    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_ARENA, 512ULL, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bo_do) == LITENPU_OK,
          "alloc DEVICE_ONLY root");
    CHECK(litenpu_bo_memory_kind(bo_do) == LITENPU_MEM_KIND_DEVICE_ONLY &&
          litenpu_bo_is_device_only(bo_do) &&
          litenpu_bo_host_ptr(bo_do) == NULL,
          "DEVICE_ONLY root metadata");
    CHECK(litenpu_bo_subview(dev_local, bo_do, 64ULL, 192ULL, &bo_do_sub) == LITENPU_OK,
          "subview DEVICE_ONLY");
    CHECK(litenpu_bo_memory_kind(bo_do_sub) == LITENPU_MEM_KIND_DEVICE_ONLY &&
          litenpu_bo_is_device_only(bo_do_sub) &&
          litenpu_bo_host_ptr(bo_do_sub) == NULL,
          "DEVICE_ONLY subview metadata");

    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_ARENA, 512ULL, 64ULL,
                              0u, &bo_hv) == LITENPU_OK,
          "alloc HOST_VISIBLE root");
    CHECK(litenpu_bo_memory_kind(bo_hv) == LITENPU_MEM_KIND_HOST_VISIBLE,
          "HOST_VISIBLE root metadata");
    CHECK(litenpu_bo_subview(dev_local, bo_hv, 64ULL, 256ULL, &bo_hv_sub) == LITENPU_OK,
          "subview HOST_VISIBLE");

    CHECK(litenpu_onchip_alloc(dev_local, 0u, 256ULL, &bo_oc) == LITENPU_OK,
          "alloc ONCHIP BO");
    CHECK(litenpu_bo_memory_kind(bo_oc) == LITENPU_MEM_KIND_ONCHIP,
          "ONCHIP metadata");

    /* Confirm direct litenpu_bo_sync_range on DEVICE_ONLY still rejects with
     * LITENPU_ERR_UNSUPPORTED_OP and 0 spy calls. */
    spy_reset();
    rc = litenpu_bo_sync_range(dev_local, bo_do, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV);
    CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && g_spy.total_calls == 0ULL,
          "direct bo_sync_range rejects DEVICE_ONLY with UNSUPPORTED_OP");
    rc = litenpu_bo_sync_range(dev_local, bo_do_sub, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV);
    CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && g_spy.total_calls == 0ULL,
          "direct bo_sync_range rejects DEVICE_ONLY subview with UNSUPPORTED_OP");

    /* 1a. DEVICE_ONLY root + subview in range_sync: TO_DEV, FROM_DEV, BOTH => 0 spy calls. */
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_local, NULL, NULL);
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do, 0ULL, 256ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add DEVICE_ONLY root TO_DEV");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do, 64ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add DEVICE_ONLY root FROM_DEV");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do, 0ULL, 512ULL,
                                         LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add DEVICE_ONLY root BOTH");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do_sub, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add DEVICE_ONLY subview TO_DEV");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do_sub, 64ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add DEVICE_ONLY subview FROM_DEV");
    /* Out-of-bounds must still fail deterministically even for DEVICE_ONLY! */
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do, 448ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_ERR_BOUNDS,
          "DEVICE_ONLY root OOB rejected");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do_sub, 128ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_ERR_BOUNDS,
          "DEVICE_ONLY subview OOB rejected");
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.bo_sync_calls == 0ULL &&
          metrics.bytes_synced == 0ULL &&
          metrics.range_count_before == 0ULL &&
          metrics.range_count_after == 0ULL &&
          g_spy.total_calls == 0ULL,
          "DEVICE_ONLY root & subview range_sync => exact 0 mem_sync64 calls");

    /* 1b. HOST_VISIBLE exact range coalescing + subview + direction separation. */
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_local, NULL, NULL);
    /* Overlapping & adjacent TO_DEV: [0,64) + [64,128) + [96,192) => [0,192). */
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add HV [0,64) TO");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 96ULL, 96ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add HV [96,192) TO");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 64ULL, 64ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add HV [64,128) TO");
    /* Disjoint TO_DEV: [256, 320). */
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 256ULL, 64ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add HV [256,320) TO");
    /* Different direction FROM_DEV on same range [0, 128) must NOT merge with TO_DEV. */
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 0ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add HV [0,128) FROM");
    /* Subview [32, 160) relative to bo_hv_sub (which is at root+64 => root+96..root+224). */
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv_sub, 32ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add HV subview [32,160) FROM");
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.range_count_before == 6ULL &&
          metrics.range_count_after == 4ULL &&
          metrics.bo_sync_calls == 4ULL &&
          metrics.bytes_synced == (192ULL + 64ULL + 128ULL + 128ULL) &&
          g_spy.total_calls == 4ULL &&
          spy_has_exact_event(bo_hv->dev_addr + 0ULL, 192ULL, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(bo_hv->dev_addr + 256ULL, 64ULL, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(bo_hv->dev_addr + 0ULL, 128ULL, LITENPU_SYNC_FROM_DEV) &&
          spy_has_exact_event(bo_hv_sub->dev_addr + 32ULL, 128ULL, LITENPU_SYNC_FROM_DEV),
          "HOST_VISIBLE exact coalesced ranges & directions preserved");

    /* 1c. Mixed plan (DEVICE_ONLY + HOST_VISIBLE + ONCHIP): only HOST_VISIBLE syncs. */
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_local, NULL, NULL);
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "mixed add DO");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_do_sub, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "mixed add DO sub");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_oc, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "mixed add ONCHIP");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 128ULL, 64ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "mixed add HV TO");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_hv, 192ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "mixed add HV FROM");
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.skipped_onchip == 1ULL &&
          metrics.bo_sync_calls == 2ULL &&
          metrics.bytes_synced == 192ULL &&
          g_spy.total_calls == 2ULL &&
          spy_has_exact_event(bo_hv->dev_addr + 128ULL, 64ULL, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(bo_hv->dev_addr + 192ULL, 128ULL, LITENPU_SYNC_FROM_DEV),
          "mixed plan syncs exact HOST_VISIBLE ranges and skips DEVICE_ONLY & ONCHIP");

    /* 1d. ONCHIP BO alone (both real ONCHIP and synthetic memory_kind==ONCHIP). */
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_local, NULL, NULL);
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_oc, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add ONCHIP TO");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_oc, 64ULL, 64ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add ONCHIP FROM");
    {
        litenpu_bo_t synth_oc;
        memset(&synth_oc, 0, sizeof(synth_oc));
        synth_oc.in_use      = 1u;
        synth_oc.space_id    = (uint8_t)LITENPU_SPACE_ARENA;
        synth_oc.memory_kind = (uint8_t)LITENPU_MEM_KIND_ONCHIP;
        synth_oc.dev_addr    = 0x20000ULL;
        synth_oc.size_bytes  = 256ULL;
        synth_oc.owner_dev   = dev_local;
        CHECK(litenpu_range_sync_plan_add_bo(&plan, &synth_oc, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
              "add synthetic memory_kind=ONCHIP");
    }
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.skipped_onchip == 3ULL &&
          metrics.bo_sync_calls == 0ULL &&
          g_spy.total_calls == 0ULL,
          "ONCHIP BOs => exact 0 mem_sync64 calls");

    /* 1e. IMPORTED_USERPTR (root + subview) on shared-memory spy dev MUST still sync! */
    CHECK(litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT,
                                    userptr_buf, sizeof(userptr_buf),
                                    LITENPU_BO_IMPORT_FLAG_WRITE, &bo_uptr) == LITENPU_OK,
          "import userptr BO");
    CHECK(litenpu_bo_memory_kind(bo_uptr) == LITENPU_MEM_KIND_IMPORTED_USERPTR,
          "IMPORTED_USERPTR metadata");
    CHECK(litenpu_bo_subview(dev_shared, bo_uptr, 64ULL, 256ULL, &bo_uptr_sub) == LITENPU_OK,
          "subview IMPORTED_USERPTR");
    CHECK(litenpu_bo_memory_kind(bo_uptr_sub) == LITENPU_MEM_KIND_IMPORTED_USERPTR,
          "IMPORTED_USERPTR subview metadata");
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_shared, NULL, NULL);
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_uptr, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add userptr root TO");
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_uptr_sub, 64ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
          "add userptr subview FROM");
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.bo_sync_calls == 2ULL &&
          metrics.bytes_synced == 256ULL &&
          g_spy.total_calls == 2ULL &&
          spy_has_exact_event(bo_uptr->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(bo_uptr_sub->dev_addr + 64ULL, 128ULL, LITENPU_SYNC_FROM_DEV),
          "IMPORTED_USERPTR root & subview MUST trigger exact mem_sync64 calls");

    /* 1f. IMPORTED_DMABUF (synthetic) MUST NOT be skipped by range_sync. */
    {
        litenpu_bo_t synth_dmabuf = *bo_hv;
        synth_dmabuf.memory_kind = (uint8_t)LITENPU_MEM_KIND_IMPORTED_DMABUF;
        synth_dmabuf.is_subview  = 0u;
        synth_dmabuf.parent      = NULL;
        spy_reset();
        litenpu_range_sync_plan_init(&plan, dev_local, NULL, NULL);
        CHECK(litenpu_range_sync_plan_add_bo(&plan, &synth_dmabuf, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
              "add IMPORTED_DMABUF TO");
        CHECK(litenpu_range_sync_plan_add_bo(&plan, &synth_dmabuf, 0ULL, 128ULL, LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
              "add IMPORTED_DMABUF FROM");
        rc = litenpu_range_sync_plan_execute(&plan, &metrics);
        CHECK(rc == LITENPU_OK &&
              metrics.bo_sync_calls == 2ULL &&
              g_spy.total_calls == 2ULL,
              "IMPORTED_DMABUF preserves host sync");
    }

    /* 1g. Legacy HOST_VISIBLE BO with host_ptr == NULL: proves check is by
     * explicit memory_kind, NOT host_ptr == NULL! */
    CHECK(litenpu_bo_import_external(dev_shared, LITENPU_BO_ARENA,
                                     bo_uptr->dev_addr, NULL, 256ULL,
                                     &bo_ext_null) == LITENPU_OK,
          "import external NULL host_ptr HOST_VISIBLE");
    CHECK(litenpu_bo_memory_kind(bo_ext_null) == LITENPU_MEM_KIND_HOST_VISIBLE &&
          litenpu_bo_host_ptr(bo_ext_null) == NULL,
          "external NULL host_ptr is still HOST_VISIBLE");
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_shared, NULL, NULL);
    CHECK(litenpu_range_sync_plan_add_bo(&plan, bo_ext_null, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) == LITENPU_OK,
          "add NULL-host HOST_VISIBLE BO");
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    /* Mock backend returns LITENPU_ERR_NULL_PTR when mem_sync64 receives
     * host_ptr == NULL; seeing rc==NULL_PTR AND g_spy.total_calls==1 proves
     * range_sync dispatched this HOST_VISIBLE BO to mem_sync64 rather than
     * skipping it based on host_ptr == NULL (unlike DEVICE_ONLY which gets
     * LITENPU_OK and 0 calls). */
    CHECK(rc == LITENPU_ERR_NULL_PTR &&
          metrics.bo_sync_calls == 1ULL &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(bo_ext_null->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
          "NULL-host HOST_VISIBLE BO STILL syncs (not inferred from host_ptr==NULL)");

    /* 1h. Direct manual plan.ranges[] + full-cache backend carrier defense-in-depth. */
    CHECK(litenpu_bo_alloc_ex(dev_fc, LITENPU_BO_ARENA, 256ULL, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bo_fc_do) == LITENPU_OK,
          "alloc full-cache DEVICE_ONLY");
    CHECK(litenpu_bo_alloc_ex(dev_fc, LITENPU_BO_ARENA, 256ULL, 64ULL,
                              0u, &bo_fc_hv) == LITENPU_OK,
          "alloc full-cache HOST_VISIBLE");
    /* Manual DEVICE_ONLY only => 0 calls. */
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_fc, NULL, NULL);
    plan.ranges[0].bo           = bo_fc_do;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes   = 128ULL;
    plan.ranges[0].dir          = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot         = 0u;
    plan.range_count_before     = 1ULL;
    plan.count                  = 1u;
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.bo_sync_calls == 0ULL &&
          metrics.bytes_synced == 0ULL &&
          g_spy.total_calls == 0ULL,
          "manual DEVICE_ONLY range on full-cache backend => 0 calls");

    /* Manual mixed DEVICE_ONLY + HOST_VISIBLE on full-cache backend => 1 call on HV carrier! */
    spy_reset();
    litenpu_range_sync_plan_init(&plan, dev_fc, NULL, NULL);
    plan.ranges[0].bo           = bo_fc_do;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes   = 128ULL;
    plan.ranges[0].dir          = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot         = 0u;
    plan.ranges[1].bo           = bo_fc_hv;
    plan.ranges[1].offset_bytes = 64ULL;
    plan.ranges[1].size_bytes   = 64ULL;
    plan.ranges[1].dir          = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[1].slot         = 1u;
    plan.range_count_before     = 2ULL;
    plan.count                  = 2u;
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.bo_sync_calls == 1ULL &&
          metrics.bytes_synced == 64ULL &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(bo_fc_hv->dev_addr + 64ULL, 64ULL, LITENPU_SYNC_TO_DEV),
          "full-cache mixed manual run skips DEVICE_ONLY and syncs HOST_VISIBLE carrier");

    CHECK(litenpu_bo_free(dev_fc, bo_fc_hv) == LITENPU_OK, "free fc hv");
    CHECK(litenpu_bo_free(dev_fc, bo_fc_do) == LITENPU_OK, "free fc do");
    litenpu_close(dev_fc);

    CHECK(litenpu_bo_free(dev_shared, bo_ext_null) == LITENPU_OK, "free ext_null");
    CHECK(litenpu_bo_free(dev_shared, bo_uptr_sub) == LITENPU_OK, "free uptr_sub");
    CHECK(litenpu_bo_free(dev_shared, bo_uptr) == LITENPU_OK, "free uptr");
    litenpu_close(dev_shared);

    CHECK(litenpu_bo_free(dev_local, bo_oc) == LITENPU_OK, "free oc");
    CHECK(litenpu_bo_free(dev_local, bo_hv_sub) == LITENPU_OK, "free hv_sub");
    CHECK(litenpu_bo_free(dev_local, bo_hv) == LITENPU_OK, "free hv");
    CHECK(litenpu_bo_free(dev_local, bo_do_sub) == LITENPU_OK, "free do_sub");
    CHECK(litenpu_bo_free(dev_local, bo_do) == LITENPU_OK, "free do");
    litenpu_close(dev_local);

    printf("RANGE_SYNC_ALL_KINDS_OK\n");
    return 0;
}

/* ============================================================================
 * Case 2: `litenpu_executor.c` sync paths + sync-cache isolation
 * ============================================================================ */
static int test_executor_sync_paths(const char *pure_pkg_path, const char *hybrid_pkg_path)
{
    litenpu_device_t *dev_local = NULL;
    litenpu_device_t *dev_shared = NULL;
    uint8_t *pure_blob = NULL;
    size_t   pure_len = 0u;
    uint8_t *hybrid_blob = NULL;
    size_t   hybrid_len = 0u;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t sync_state;
    litenpu_rt_model_cfg_t mcfg;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_slot_overrides_t ov;
    litenpu_range_sync_metrics_t metrics;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    uint64_t in_off = 0ULL;
    uint64_t out_off = 0ULL;
    litenpu_bo_t *do_in = NULL, *do_out = NULL;
    litenpu_bo_t *do_in_sub = NULL, *do_out_sub = NULL;
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t  oc_in_storage;
    litenpu_bo_t *oc_in = &oc_in_storage;
    litenpu_bo_t *uptr_in = NULL, *uptr_out = NULL;
    static uint8_t uptr_in_buf[256] __attribute__((aligned(64)));
    static uint8_t uptr_out_buf[256] __attribute__((aligned(64)));
    uint32_t step_count = 0u;
    uint32_t in_slot = 0u;
    uint32_t out_slot = 0u;
    uint32_t hits_before = 0u;
    int rc;

    pure_blob = read_file_all(pure_pkg_path, &pure_len);
    CHECK(pure_blob != NULL && pure_len > 0u, "read pure_gemm pkg");
    hybrid_blob = read_file_all(hybrid_pkg_path, &hybrid_len);
    CHECK(hybrid_blob != NULL && hybrid_len > 0u, "read hybrid_gemm pkg");

    CHECK(open_spy_device(true, LITENPU_FEAT_FULL, 0u, false, &dev_local) == 0,
          "open discrete spy dev for executor");
    CHECK(open_spy_device(false, LITENPU_FEAT_FULL, 0u, false, &dev_shared) == 0,
          "open shared spy dev for executor");

    memset(&rt, 0, sizeof(rt));
    memset(&ws, 0, sizeof(ws));
    memset(&sync_state, 0, sizeof(sync_state));
    litenpu_rt_model_cfg_init_default(&mcfg);
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.sync_state = &sync_state;

    rc = litenpu_rt_model_init(&rt, dev_local, pure_blob, pure_len, &mcfg);
    CHECK_RC(rc, LITENPU_OK, "rt_model_init pure");
    rc = litenpu_rt_workspace_init(&ws, dev_local, &rt, &wcfg);
    CHECK_RC(rc, LITENPU_OK, "rt_workspace_init pure");
    step_count = litenpu_rt_model_get_loaded(&rt)->step_count;
    CHECK(step_count > 0u, "pure step_count > 0");
    CHECK(find_owner_slot(&rt, (uint8_t)LP_BUF_OWNER_INPUT, &in_slot) &&
          find_owner_slot(&rt, (uint8_t)LP_BUF_OWNER_OUTPUT, &out_slot),
          "find pure input/output slots");
    CHECK_RC(litenpu_rt_model_get_input_info(&rt, 0u, &in_info),
             LITENPU_OK, "get pure input info");
    CHECK_RC(litenpu_rt_model_get_output_info(&rt, 0u, &out_info),
             LITENPU_OK, "get pure output info");
    in_off  = (uint64_t)in_info.arena_offset;
    out_off = (uint64_t)out_info.arena_offset;

    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_INPUT, 256ULL, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &do_in) == LITENPU_OK,
          "alloc DO input");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_OUTPUT, 256ULL, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &do_out) == LITENPU_OK,
          "alloc DO output");
    CHECK(litenpu_bo_subview(dev_local, do_in, 64ULL, 128ULL, &do_in_sub) == LITENPU_OK,
          "subview DO input");
    CHECK(litenpu_bo_subview(dev_local, do_out, 64ULL, 128ULL, &do_out_sub) == LITENPU_OK,
          "subview DO output");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_INPUT, 256ULL, 64ULL,
                              0u, &hv_in) == LITENPU_OK,
          "alloc HV input");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_OUTPUT, 256ULL, 64ULL,
                              0u, &hv_out) == LITENPU_OK,
          "alloc HV output");
    memset(oc_in, 0, sizeof(*oc_in));
    oc_in->in_use      = 1u;
    oc_in->space_id    = (uint8_t)LITENPU_SPACE_ONCHIP;
    oc_in->partition   = (uint8_t)LITENPU_BO_ONCHIP;
    oc_in->memory_kind = (uint8_t)LITENPU_MEM_KIND_ONCHIP;
    oc_in->dev_addr    = 0ULL;
    oc_in->size_bytes  = 256ULL;
    oc_in->alloc_bytes = 256ULL;
    oc_in->owner_dev   = dev_local;

    /* 2a. DEVICE_ONLY root overrides: cold + warm TO_DEV & FROM_DEV => 0 spy calls. */
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[in_slot]      = do_in;
    ov.slot_offsets[in_slot]  = in_off;
    ov.slot_bos[out_slot]     = do_out;
    ov.slot_offsets[out_slot] = out_off;
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK && metrics.bo_sync_calls == 0ULL && g_spy.total_calls == 0ULL,
          "executor cold TO_DEV on DEVICE_ONLY root => 0 calls");
    hits_before = litenpu_test_exec_sync_cache_hits;
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          litenpu_test_exec_sync_cache_hits > hits_before &&
          metrics.bo_sync_calls == 0ULL &&
          g_spy.total_calls == 0ULL,
          "executor warm cache-hit TO_DEV on DEVICE_ONLY root => 0 calls");

    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_FROM_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK && metrics.bo_sync_calls == 0ULL && g_spy.total_calls == 0ULL,
          "executor cold FROM_DEV on DEVICE_ONLY root => 0 calls");
    hits_before = litenpu_test_exec_sync_cache_hits;
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_FROM_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          litenpu_test_exec_sync_cache_hits > hits_before &&
          metrics.bo_sync_calls == 0ULL &&
          g_spy.total_calls == 0ULL,
          "executor warm cache-hit FROM_DEV on DEVICE_ONLY root => 0 calls");

    /* 2b. DEVICE_ONLY subview overrides: cold + warm TO_DEV & FROM_DEV => 0 spy calls. */
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[in_slot]      = do_in_sub;
    ov.slot_offsets[in_slot]  = in_off;
    ov.slot_bos[out_slot]     = do_out_sub;
    ov.slot_offsets[out_slot] = out_off;
    spy_reset();
    rc = litenpu_exec_sync_workspace_ex(&rt, &ws,
                                        litenpu_rt_workspace_sync_state(&ws),
                                        LITENPU_SYNC_TO_DEV, &ov);
    CHECK(rc == LITENPU_OK && g_spy.total_calls == 0ULL,
          "executor TO_DEV on DEVICE_ONLY subview => 0 calls");
    rc = litenpu_exec_sync_workspace_ex(&rt, &ws,
                                        litenpu_rt_workspace_sync_state(&ws),
                                        LITENPU_SYNC_FROM_DEV, &ov);
    CHECK(rc == LITENPU_OK && g_spy.total_calls == 0ULL,
          "executor FROM_DEV on DEVICE_ONLY subview => 0 calls");

    /* 2c. HOST_VISIBLE overrides right after DEVICE_ONLY: MUST sync exact ranges! */
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[in_slot]      = hv_in;
    ov.slot_offsets[in_slot]  = in_off;
    ov.slot_bos[out_slot]     = hv_out;
    ov.slot_offsets[out_slot] = out_off;
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.bo_sync_calls == 1ULL &&
          metrics.bytes_synced == 128ULL &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(hv_in->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
          "executor cold TO_DEV on HOST_VISIBLE => exact 1 call");
    hits_before = litenpu_test_exec_sync_cache_hits;
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          litenpu_test_exec_sync_cache_hits > hits_before &&
          metrics.bo_sync_calls == 1ULL &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(hv_in->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
          "executor warm cache-hit TO_DEV on HOST_VISIBLE => exact 1 call");

    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_FROM_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          metrics.bo_sync_calls == 1ULL &&
          metrics.bytes_synced == 128ULL &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(hv_out->dev_addr, 128ULL, LITENPU_SYNC_FROM_DEV),
          "executor cold FROM_DEV on HOST_VISIBLE => exact 1 call");

    /* 2d. Sync-cache isolation negative test: reuse same struct address while
     * flipping ONLY memory_kind (DEVICE_ONLY -> HOST_VISIBLE -> DEVICE_ONLY). */
    {
        litenpu_bo_t reused_bo = *hv_in;
        reused_bo.is_subview = 0u;
        reused_bo.parent     = NULL;
        reused_bo.memory_kind = (uint8_t)LITENPU_MEM_KIND_DEVICE_ONLY;

        litenpu_rt_slot_overrides_init(&ov);
        ov.slot_bos[in_slot]     = &reused_bo;
        ov.slot_offsets[in_slot] = in_off;
        spy_reset();
        rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                                  litenpu_rt_workspace_sync_state(&ws),
                                                  0u, step_count, LITENPU_SYNC_TO_DEV,
                                                  &ov, &metrics);
        CHECK(rc == LITENPU_OK && g_spy.total_calls == 0ULL,
              "reused struct as DEVICE_ONLY => 0 calls");

        /* Flip ONLY memory_kind to HOST_VISIBLE at the exact same address/generation! */
        reused_bo.memory_kind = (uint8_t)LITENPU_MEM_KIND_HOST_VISIBLE;
        spy_reset();
        rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                                  litenpu_rt_workspace_sync_state(&ws),
                                                  0u, step_count, LITENPU_SYNC_TO_DEV,
                                                  &ov, &metrics);
        CHECK(rc == LITENPU_OK &&
              metrics.bo_sync_calls == 1ULL &&
              g_spy.total_calls == 1ULL &&
              spy_has_exact_event(reused_bo.dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
              "reused struct flipped to HOST_VISIBLE MUST miss cache and sync");
    }

    /* 2e. Mixed DEVICE_ONLY INPUT + HOST_VISIBLE OUTPUT and vice versa. */
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[in_slot]      = do_in;
    ov.slot_offsets[in_slot]  = in_off;
    ov.slot_bos[out_slot]     = hv_out;
    ov.slot_offsets[out_slot] = out_off;
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK && g_spy.total_calls == 0ULL,
          "mixed DO_in + HV_out: TO_DEV => 0 calls");
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_FROM_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(hv_out->dev_addr, 128ULL, LITENPU_SYNC_FROM_DEV),
          "mixed DO_in + HV_out: FROM_DEV => 1 exact call on HV_out");

    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[in_slot]      = hv_in;
    ov.slot_offsets[in_slot]  = in_off;
    ov.slot_bos[out_slot]     = do_out;
    ov.slot_offsets[out_slot] = out_off;
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK &&
          g_spy.total_calls == 1ULL &&
          spy_has_exact_event(hv_in->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
          "mixed HV_in + DO_out: TO_DEV => 1 exact call on HV_in");
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_FROM_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_OK && g_spy.total_calls == 0ULL,
          "mixed HV_in + DO_out: FROM_DEV => 0 calls");

    /* 2f. ONCHIP override on executor sync:
     * - space_id==ONCHIP override is rejected by rt_slot_bo_ex_checked -> INVALID_ARG, 0 syncs;
     * - explicit memory_kind==ONCHIP override -> skipped_onchip >= 1, LITENPU_OK, 0 syncs. */
    litenpu_rt_slot_overrides_init(&ov);
    ov.slot_bos[in_slot]     = oc_in;
    ov.slot_offsets[in_slot] = in_off;
    spy_reset();
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                              litenpu_rt_workspace_sync_state(&ws),
                                              0u, step_count, LITENPU_SYNC_TO_DEV,
                                              &ov, &metrics);
    CHECK(rc == LITENPU_ERR_INVALID_ARG &&
          metrics.bo_sync_calls == 0ULL &&
          g_spy.total_calls == 0ULL,
          "ONCHIP space_id override on executor TO_DEV => INVALID_ARG and 0 calls");
    {
        litenpu_bo_t oc_mk = *hv_in;
        oc_mk.is_subview  = 0u;
        oc_mk.parent      = NULL;
        oc_mk.memory_kind = (uint8_t)LITENPU_MEM_KIND_ONCHIP;
        litenpu_rt_slot_overrides_init(&ov);
        ov.slot_bos[in_slot]     = &oc_mk;
        ov.slot_offsets[in_slot] = in_off;
        spy_reset();
        rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws,
                                                  litenpu_rt_workspace_sync_state(&ws),
                                                  0u, step_count, LITENPU_SYNC_TO_DEV,
                                                  &ov, &metrics);
        CHECK(rc == LITENPU_OK &&
              metrics.skipped_onchip >= 1ULL &&
              metrics.bo_sync_calls == 0ULL &&
              g_spy.total_calls == 0ULL,
              "explicit memory_kind=ONCHIP override on executor TO_DEV => skipped_onchip and 0 calls");
    }

    /* 2g. Direct `litenpu_range_sync_plan_add_resolved_prevalidated`. */
    {
        litenpu_range_sync_plan_t plan;
        spy_reset();
        litenpu_range_sync_plan_init(&plan, dev_local, &rt, &ws);
        CHECK(litenpu_range_sync_plan_add_resolved_prevalidated(
                  &plan, do_in, in_slot, 0ULL, 128ULL,
                  LITENPU_SYNC_TO_DEV) == LITENPU_OK,
              "add_resolved_prevalidated DEVICE_ONLY");
        CHECK(litenpu_range_sync_plan_add_resolved_prevalidated(
                  &plan, do_out_sub, out_slot, 0ULL, 128ULL,
                  LITENPU_SYNC_FROM_DEV) == LITENPU_OK,
              "add_resolved_prevalidated DEVICE_ONLY subview");
        rc = litenpu_range_sync_plan_execute(&plan, &metrics);
        CHECK(rc == LITENPU_OK && g_spy.total_calls == 0ULL,
              "add_resolved_prevalidated DEVICE_ONLY => 0 calls");

        litenpu_range_sync_plan_reset(&plan);
        CHECK(litenpu_range_sync_plan_add_resolved_prevalidated(
                  &plan, hv_in, in_slot, 0ULL, 128ULL,
                  LITENPU_SYNC_TO_DEV) == LITENPU_OK,
              "add_resolved_prevalidated HOST_VISIBLE");
        rc = litenpu_range_sync_plan_execute(&plan, &metrics);
        CHECK(rc == LITENPU_OK &&
              g_spy.total_calls == 1ULL &&
              spy_has_exact_event(hv_in->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
              "add_resolved_prevalidated HOST_VISIBLE => 1 exact call");
    }

    /* 2h. Hybrid model (non-pure-HW provenance-tracker slow path) with DEVICE_ONLY
     * input/output overrides: DEVICE_ONLY slots trigger 0 calls on their dev_addr! */
    {
        litenpu_device_t *dev_cnn = NULL;
        litenpu_rt_model_t rt_h;
        litenpu_rt_workspace_t ws_h;
        litenpu_rt_sync_state_t sync_h;
        litenpu_bo_t *h_do_in = NULL, *h_do_out = NULL;
        uint32_t h_steps;
        uint32_t h_in_slot = 0u;
        uint32_t h_out_slot = 0u;

        CHECK(open_spy_device(true, LITENPU_FEAT_CNN, 0u, false, &dev_cnn) == 0,
              "open CNN spy dev for hybrid");
        memset(&rt_h, 0, sizeof(rt_h));
        memset(&ws_h, 0, sizeof(ws_h));
        memset(&sync_h, 0, sizeof(sync_h));
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        wcfg.sync_state = &sync_h;
        CHECK(litenpu_rt_model_init(&rt_h, dev_cnn, hybrid_blob, hybrid_len, &mcfg) == LITENPU_OK,
              "rt_model_init hybrid");
        CHECK(litenpu_rt_workspace_init(&ws_h, dev_cnn, &rt_h, &wcfg) == LITENPU_OK,
              "rt_workspace_init hybrid");
        h_steps = litenpu_rt_model_get_loaded(&rt_h)->step_count;
        CHECK(find_owner_slot(&rt_h, (uint8_t)LP_BUF_OWNER_INPUT, &h_in_slot) &&
              find_owner_slot(&rt_h, (uint8_t)LP_BUF_OWNER_OUTPUT, &h_out_slot),
              "find hybrid input/output slots");
        litenpu_io_info_t h_in_info, h_out_info;
        CHECK_RC(litenpu_rt_model_get_input_info(&rt_h, 0u, &h_in_info),
                 LITENPU_OK, "hybrid input info");
        CHECK_RC(litenpu_rt_model_get_output_info(&rt_h, 0u, &h_out_info),
                 LITENPU_OK, "hybrid output info");
        CHECK(litenpu_bo_alloc_ex(dev_cnn, LITENPU_BO_INPUT, 256ULL, 64ULL,
                                  LITENPU_BO_FLAG_DEVICE_ONLY, &h_do_in) == LITENPU_OK,
              "alloc hybrid DO in");
        CHECK(litenpu_bo_alloc_ex(dev_cnn, LITENPU_BO_OUTPUT, 256ULL, 64ULL,
                                  LITENPU_BO_FLAG_DEVICE_ONLY, &h_do_out) == LITENPU_OK,
              "alloc hybrid DO out");
        litenpu_rt_slot_overrides_init(&ov);
        ov.slot_bos[h_in_slot]      = h_do_in;
        ov.slot_offsets[h_in_slot]  = (uint64_t)h_in_info.arena_offset;
        ov.slot_bos[h_out_slot]     = h_do_out;
        ov.slot_offsets[h_out_slot] = (uint64_t)h_out_info.arena_offset;
        spy_reset();
        rc = litenpu_exec_sync_workspace_steps_ex(&rt_h, &ws_h,
                                                  litenpu_rt_workspace_sync_state(&ws_h),
                                                  0u, h_steps,
                                                  LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV,
                                                  &ov, &metrics);
        CHECK(rc == LITENPU_OK &&
              spy_count_matching_range(h_do_in->dev_addr, h_do_in->size_bytes,
                                       LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV) == 0u &&
              spy_count_matching_range(h_do_out->dev_addr, h_do_out->size_bytes,
                                       LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV) == 0u,
              "hybrid slow provenance path emits 0 mem_sync64 on DEVICE_ONLY input/output");

        CHECK(litenpu_bo_free(dev_cnn, h_do_out) == LITENPU_OK, "free h_do_out");
        CHECK(litenpu_bo_free(dev_cnn, h_do_in) == LITENPU_OK, "free h_do_in");
        litenpu_rt_workspace_fini(&ws_h);
        litenpu_rt_model_fini(&rt_h);
        litenpu_close(dev_cnn);
    }

    /* 2i. Shared-memory IMPORTED_USERPTR overrides on executor sync MUST sync! */
    {
        litenpu_rt_model_t rt_s;
        litenpu_rt_workspace_t ws_s;
        litenpu_rt_sync_state_t sync_s;
        uint32_t s_steps;
        uint32_t s_in_slot = 0u;
        uint32_t s_out_slot = 0u;

        memset(&rt_s, 0, sizeof(rt_s));
        memset(&ws_s, 0, sizeof(ws_s));
        memset(&sync_s, 0, sizeof(sync_s));
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        wcfg.sync_state = &sync_s;
        CHECK(litenpu_rt_model_init(&rt_s, dev_shared, pure_blob, pure_len, &mcfg) == LITENPU_OK,
              "rt_model_init shared");
        CHECK(litenpu_rt_workspace_init(&ws_s, dev_shared, &rt_s, &wcfg) == LITENPU_OK,
              "rt_workspace_init shared");
        s_steps = litenpu_rt_model_get_loaded(&rt_s)->step_count;
        CHECK(find_owner_slot(&rt_s, (uint8_t)LP_BUF_OWNER_INPUT, &s_in_slot) &&
              find_owner_slot(&rt_s, (uint8_t)LP_BUF_OWNER_OUTPUT, &s_out_slot),
              "find shared input/output slots");
        litenpu_io_info_t s_in_info, s_out_info;
        CHECK_RC(litenpu_rt_model_get_input_info(&rt_s, 0u, &s_in_info),
                 LITENPU_OK, "shared input info");
        CHECK_RC(litenpu_rt_model_get_output_info(&rt_s, 0u, &s_out_info),
                 LITENPU_OK, "shared output info");
        CHECK(litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT,
                                        uptr_in_buf, sizeof(uptr_in_buf),
                                        0u, &uptr_in) == LITENPU_OK,
              "import userptr in");
        CHECK(litenpu_bo_import_userptr(dev_shared, LITENPU_BO_OUTPUT,
                                        uptr_out_buf, sizeof(uptr_out_buf),
                                        LITENPU_BO_IMPORT_FLAG_WRITE, &uptr_out) == LITENPU_OK,
              "import userptr out");
        litenpu_rt_slot_overrides_init(&ov);
        ov.slot_bos[s_in_slot]      = uptr_in;
        ov.slot_offsets[s_in_slot]  = (uint64_t)s_in_info.arena_offset;
        ov.slot_bos[s_out_slot]     = uptr_out;
        ov.slot_offsets[s_out_slot] = (uint64_t)s_out_info.arena_offset;

        spy_reset();
        rc = litenpu_exec_sync_workspace_steps_ex(&rt_s, &ws_s,
                                                  litenpu_rt_workspace_sync_state(&ws_s),
                                                  0u, s_steps, LITENPU_SYNC_TO_DEV,
                                                  &ov, &metrics);
        CHECK(rc == LITENPU_OK &&
              metrics.bo_sync_calls == 1ULL &&
              g_spy.total_calls == 1ULL &&
              spy_has_exact_event(uptr_in->dev_addr, 128ULL, LITENPU_SYNC_TO_DEV),
              "executor TO_DEV on IMPORTED_USERPTR => exact 1 call");

        spy_reset();
        rc = litenpu_exec_sync_workspace_steps_ex(&rt_s, &ws_s,
                                                  litenpu_rt_workspace_sync_state(&ws_s),
                                                  0u, s_steps, LITENPU_SYNC_FROM_DEV,
                                                  &ov, &metrics);
        CHECK(rc == LITENPU_OK &&
              metrics.bo_sync_calls == 1ULL &&
              g_spy.total_calls == 1ULL &&
              spy_has_exact_event(uptr_out->dev_addr, 128ULL, LITENPU_SYNC_FROM_DEV),
              "executor FROM_DEV on IMPORTED_USERPTR => exact 1 call");

        CHECK(litenpu_bo_free(dev_shared, uptr_out) == LITENPU_OK, "free uptr_out");
        CHECK(litenpu_bo_free(dev_shared, uptr_in) == LITENPU_OK, "free uptr_in");
        litenpu_rt_workspace_fini(&ws_s);
        litenpu_rt_model_fini(&rt_s);
    }

    CHECK(litenpu_bo_free(dev_local, hv_out) == LITENPU_OK, "free hv_out");
    CHECK(litenpu_bo_free(dev_local, hv_in) == LITENPU_OK, "free hv_in");
    CHECK(litenpu_bo_free(dev_local, do_out_sub) == LITENPU_OK, "free do_out_sub");
    CHECK(litenpu_bo_free(dev_local, do_in_sub) == LITENPU_OK, "free do_in_sub");
    CHECK(litenpu_bo_free(dev_local, do_out) == LITENPU_OK, "free do_out");
    CHECK(litenpu_bo_free(dev_local, do_in) == LITENPU_OK, "free do_in");
    litenpu_rt_workspace_fini(&ws);
    litenpu_rt_model_fini(&rt);
    litenpu_close(dev_shared);
    litenpu_close(dev_local);
    free(pure_blob);
    free(hybrid_blob);

    printf("EXECUTOR_SYNC_PATHS_OK\n");
    return 0;
}

/* ============================================================================
 * Case 3: `litenpu_runner_async.c` sync / async / batch BO paths
 * ============================================================================ */
static int test_runner_paths(
    const char *pkg_path,
    const char *in_path,
    const char *exp_path)
{
    litenpu_device_t *dev_local = NULL;
    litenpu_device_t *dev_shared = NULL;
    litenpu_runner_t *r_local = NULL;
    litenpu_runner_t *r_shared = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t *hv_bin = NULL, *hv_bout = NULL;
    litenpu_bo_t *do_in = NULL, *do_out = NULL;
    litenpu_bo_t  oc_in_storage;
    litenpu_bo_t *oc_in = &oc_in_storage;
    litenpu_bo_t *uptr_in = NULL, *uptr_out = NULL;
    static uint8_t uptr_in_buf[256] __attribute__((aligned(64)));
    static uint8_t uptr_out_buf[256] __attribute__((aligned(64)));
    uint8_t *pkg_blob = NULL, *in_buf = NULL, *exp_buf = NULL;
    size_t   pkg_len = 0u, in_len = 0u, exp_len = 0u;
    litenpu_runner_in_t  in_d;
    litenpu_runner_out_t out_d;
    litenpu_runner_async_t req;
    litenpu_run_stats_t stats;
    int rc;

    pkg_blob = read_file_all(pkg_path, &pkg_len);
    in_buf   = read_file_all(in_path, &in_len);
    exp_buf  = read_file_all(exp_path, &exp_len);
    CHECK(pkg_blob != NULL && in_buf != NULL && exp_buf != NULL, "read runner fixtures");
    CHECK(in_len == 128u && exp_len == 128u, "fixture sizes 128B");

    CHECK(open_spy_device(true, LITENPU_FEAT_FULL, 0u, false, &dev_local) == 0,
          "open discrete spy dev for runner");
    CHECK(open_spy_device(false, LITENPU_FEAT_FULL, 0u, false, &dev_shared) == 0,
          "open shared spy dev for runner");

    litenpu_runner_cfg_init_default(&rcfg);
    CHECK_RC(litenpu_runner_create(dev_local, pkg_blob, pkg_len, &rcfg, &r_local),
             LITENPU_OK, "runner_create discrete");
    CHECK_RC(litenpu_runner_create(dev_shared, pkg_blob, pkg_len, &rcfg, &r_shared),
             LITENPU_OK, "runner_create shared");

    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_INPUT, 256ULL, 64ULL, 0u, &hv_in) == LITENPU_OK,
          "alloc hv_in");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_OUTPUT, 256ULL, 64ULL, 0u, &hv_out) == LITENPU_OK,
          "alloc hv_out");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_INPUT, 512ULL, 64ULL, 0u, &hv_bin) == LITENPU_OK,
          "alloc hv_bin");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_OUTPUT, 512ULL, 64ULL, 0u, &hv_bout) == LITENPU_OK,
          "alloc hv_bout");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_INPUT, 256ULL, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &do_in) == LITENPU_OK,
          "alloc do_in");
    CHECK(litenpu_bo_alloc_ex(dev_local, LITENPU_BO_OUTPUT, 256ULL, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &do_out) == LITENPU_OK,
          "alloc do_out");
    memset(oc_in, 0, sizeof(*oc_in));
    oc_in->in_use      = 1u;
    oc_in->space_id    = (uint8_t)LITENPU_SPACE_ONCHIP;
    oc_in->partition   = (uint8_t)LITENPU_BO_ONCHIP;
    oc_in->memory_kind = (uint8_t)LITENPU_MEM_KIND_ONCHIP;
    oc_in->dev_addr    = 0ULL;
    oc_in->size_bytes  = 256ULL;
    oc_in->alloc_bytes = 256ULL;
    oc_in->owner_dev   = dev_local;

    /* 3a. HOST_VISIBLE direct-IO sync run: 0-ULP + exact TO_DEV/FROM_DEV syncs. */
    memcpy(litenpu_bo_host_ptr(hv_in), in_buf, in_len);
    memset(litenpu_bo_host_ptr(hv_out), 0x5A, exp_len);
    memset(&in_d, 0, sizeof(in_d));
    memset(&out_d, 0, sizeof(out_d));
    in_d.bo_opt = hv_in;   in_d.byte_size = (uint32_t)in_len;
    out_d.bo_opt = hv_out; out_d.byte_size = (uint32_t)exp_len;
    spy_reset();
    rc = litenpu_runner_run_multi(r_local, &in_d, 1u, &out_d, 1u, &stats);
    CHECK(rc == LITENPU_OK, "HV direct-IO sync run succeeds");
    CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_buf, exp_len) == 0,
          "HV direct-IO sync 0-ULP");
    CHECK(spy_has_exact_event(hv_in->dev_addr, (uint64_t)in_len, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(hv_out->dev_addr, (uint64_t)exp_len, LITENPU_SYNC_FROM_DEV),
          "HV direct-IO sync emitted exact TO_DEV and FROM_DEV mem_sync64");

    /* 3b. HOST_VISIBLE direct-IO async submit+wait: 0-ULP + exact TO_DEV/FROM_DEV syncs. */
    memset(litenpu_bo_host_ptr(hv_out), 0x3C, exp_len);
    spy_reset();
    rc = litenpu_runner_submit_async(r_local, 0u, &in_d, 1u, &out_d, 1u, 0u, &req);
    CHECK(rc == LITENPU_OK, "HV direct-IO async submit succeeds");
    rc = litenpu_runner_wait_async(r_local, &req, &stats);
    CHECK(rc == LITENPU_OK, "HV direct-IO async wait succeeds");
    CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_buf, exp_len) == 0,
          "HV direct-IO async 0-ULP");
    CHECK(spy_has_exact_event(hv_in->dev_addr, (uint64_t)in_len, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(hv_out->dev_addr, (uint64_t)exp_len, LITENPU_SYNC_FROM_DEV),
          "HV direct-IO async emitted exact TO_DEV and FROM_DEV mem_sync64");

    /* 3c. HOST_VISIBLE batch BO (2 frames): 0-ULP + exact per-frame TO_DEV/FROM_DEV syncs. */
    memcpy((uint8_t *)litenpu_bo_host_ptr(hv_bin) + 0u, in_buf, in_len);
    memcpy((uint8_t *)litenpu_bo_host_ptr(hv_bin) + 128u, in_buf, in_len);
    memset(litenpu_bo_host_ptr(hv_bout), 0x77, 256u);
    spy_reset();
    rc = litenpu_runner_run_batch_bo(r_local, hv_bin, 128u, hv_bout, 128u, 2u, 0u, &stats);
    CHECK(rc == LITENPU_OK, "HV batch BO succeeds");
    CHECK(memcmp((uint8_t *)litenpu_bo_host_ptr(hv_bout) + 0u, exp_buf, exp_len) == 0 &&
          memcmp((uint8_t *)litenpu_bo_host_ptr(hv_bout) + 128u, exp_buf, exp_len) == 0,
          "HV batch BO 0-ULP");
    CHECK(spy_has_exact_event(hv_bin->dev_addr + 0ULL, 128ULL, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(hv_bin->dev_addr + 128ULL, 128ULL, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(hv_bout->dev_addr + 0ULL, 128ULL, LITENPU_SYNC_FROM_DEV) &&
          spy_has_exact_event(hv_bout->dev_addr + 128ULL, 128ULL, LITENPU_SYNC_FROM_DEV),
          "HV batch BO emitted exact per-frame TO_DEV and FROM_DEV mem_sync64");

    /* 3d. D1.7 enabled: eligible DEVICE_ONLY direct-IO succeeds 0-ULP with 0
     *     non-ring mem_sync64 calls; ineligible cases still reject with 0 syncs. */
    {
        uint8_t do_read[128];
        uint8_t do_poison[128];
        litenpu_bo_t dmabuf_bo;

        memset(do_poison, 0xCC, sizeof(do_poison));
        CHECK_RC(litenpu_bo_write(dev_local, do_in, 0ULL, in_buf, in_len),
                 LITENPU_OK, "bo_write do_in");

        /* Eligible batch BO: DO -> DO (0 non-ring syncs, 0-ULP) */
        CHECK_RC(litenpu_bo_write(dev_local, do_out, 0ULL, do_poison, exp_len),
                 LITENPU_OK, "poison do_out");
        spy_reset();
        rc = litenpu_runner_run_batch_bo(r_local, do_in, 128u, do_out, 128u, 1u, 0u, &stats);
        CHECK(rc == LITENPU_OK && spy_count_non_ring_calls(dev_local) == 0u,
              "batch BO DO->DO succeeds with 0 non-ring mem_sync64 calls");
        CHECK_RC(litenpu_bo_read(dev_local, do_out, 0ULL, do_read, exp_len),
                 LITENPU_OK, "bo_read do_out batch DO->DO");
        CHECK(memcmp(do_read, exp_buf, exp_len) == 0, "batch BO DO->DO 0-ULP");

        /* Eligible batch BO: DO -> HV (0 syncs on do_in, FROM_DEV preserved on hv_bout) */
        memset(litenpu_bo_host_ptr(hv_bout), 0x88, exp_len);
        spy_reset();
        rc = litenpu_runner_run_batch_bo(r_local, do_in, 128u, hv_bout, 128u, 1u, 0u, &stats);
        CHECK(rc == LITENPU_OK &&
              spy_count_matching_range(do_in->dev_addr, do_in->size_bytes,
                                       LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV) == 0u &&
              spy_has_exact_event(hv_bout->dev_addr, (uint64_t)exp_len, LITENPU_SYNC_FROM_DEV),
              "batch BO DO->HV skips do_in sync and preserves hv_bout FROM_DEV sync");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_bout), exp_buf, exp_len) == 0,
              "batch BO DO->HV 0-ULP");

        /* Eligible batch BO: HV -> DO (TO_DEV preserved on hv_bin, 0 syncs on do_out) */
        CHECK_RC(litenpu_bo_write(dev_local, do_out, 0ULL, do_poison, exp_len),
                 LITENPU_OK, "poison do_out");
        spy_reset();
        rc = litenpu_runner_run_batch_bo(r_local, hv_bin, 128u, do_out, 128u, 1u, 0u, &stats);
        CHECK(rc == LITENPU_OK &&
              spy_has_exact_event(hv_bin->dev_addr, (uint64_t)in_len, LITENPU_SYNC_TO_DEV) &&
              spy_count_matching_range(do_out->dev_addr, do_out->size_bytes,
                                       LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV) == 0u,
              "batch BO HV->DO preserves hv_bin TO_DEV sync and skips do_out sync");
        CHECK_RC(litenpu_bo_read(dev_local, do_out, 0ULL, do_read, exp_len),
                 LITENPU_OK, "bo_read do_out batch HV->DO");
        CHECK(memcmp(do_read, exp_buf, exp_len) == 0, "batch BO HV->DO 0-ULP");

        /* Eligible runner_run_multi & runner_submit_async: DO -> DO (0 non-ring syncs, 0-ULP) */
        CHECK_RC(litenpu_bo_write(dev_local, do_out, 0ULL, do_poison, exp_len),
                 LITENPU_OK, "poison do_out");
        in_d.bo_opt = do_in;   in_d.data = NULL;
        out_d.bo_opt = do_out; out_d.data = NULL;
        spy_reset();
        rc = litenpu_runner_run_multi(r_local, &in_d, 1u, &out_d, 1u, &stats);
        CHECK(rc == LITENPU_OK && spy_count_non_ring_calls(dev_local) == 0u,
              "runner_run_multi DO->DO succeeds with 0 non-ring mem_sync64 calls");
        CHECK_RC(litenpu_bo_read(dev_local, do_out, 0ULL, do_read, exp_len),
                 LITENPU_OK, "bo_read do_out sync");
        CHECK(memcmp(do_read, exp_buf, exp_len) == 0, "runner_run_multi DO->DO 0-ULP");

        CHECK_RC(litenpu_bo_write(dev_local, do_out, 0ULL, do_poison, exp_len),
                 LITENPU_OK, "poison do_out");
        spy_reset();
        rc = litenpu_runner_submit_async(r_local, 0u, &in_d, 1u, &out_d, 1u, 0u, &req);
        CHECK(rc == LITENPU_OK, "runner_submit_async DO->DO succeeds");
        rc = litenpu_runner_wait_async(r_local, &req, &stats);
        CHECK(rc == LITENPU_OK && spy_count_non_ring_calls(dev_local) == 0u,
              "runner_submit_async DO->DO completes with 0 non-ring mem_sync64 calls");
        CHECK_RC(litenpu_bo_read(dev_local, do_out, 0ULL, do_read, exp_len),
                 LITENPU_OK, "bo_read do_out async");
        CHECK(memcmp(do_read, exp_buf, exp_len) == 0, "runner_submit_async DO->DO 0-ULP");

        /* Ineligible cases STILL reject pre-submit with exact 0 mem_sync64 calls */
        spy_reset();
        rc = litenpu_runner_run_batch_bo(r_local, oc_in, 128u, hv_bout, 128u, 1u, 0u, &stats);
        CHECK(rc == LITENPU_ERR_INVALID_ARG && g_spy.total_calls == 0ULL,
              "batch BO rejects ONCHIP input with INVALID_ARG and 0 syncs");
        rc = litenpu_runner_run_batch_bo(r_local, do_in, 128u, do_in, 128u, 1u, 0u, &stats);
        CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && g_spy.total_calls == 0ULL,
              "batch BO rejects overlapping DEVICE_ONLY with UNSUPPORTED_OP and 0 syncs");

        dmabuf_bo = *do_in;
        dmabuf_bo.memory_kind = (uint8_t)LITENPU_MEM_KIND_IMPORTED_DMABUF;
        dmabuf_bo.is_imported = 1u;
        rc = litenpu_runner_run_batch_bo(r_local, &dmabuf_bo, 128u, hv_bout, 128u, 1u, 0u, &stats);
        CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && g_spy.total_calls == 0ULL,
              "batch BO rejects IMPORTED_DMABUF with UNSUPPORTED_OP and 0 syncs");

        in_d.bo_opt = do_in; out_d.bo_opt = do_in;
        rc = litenpu_runner_run_multi(r_local, &in_d, 1u, &out_d, 1u, &stats);
        CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && g_spy.total_calls == 0ULL,
              "runner_run_multi rejects overlapping DEVICE_ONLY with 0 syncs");
        rc = litenpu_runner_submit_async(r_local, 0u, &in_d, 1u, &out_d, 1u, 0u, &req);
        CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && g_spy.total_calls == 0ULL,
              "runner_submit_async rejects overlapping DEVICE_ONLY with 0 syncs");
    }

    /* 3e. IMPORTED_USERPTR direct-IO sync & async on shared-memory spy dev:
     * 0-ULP + MUST emit TO_DEV and FROM_DEV mem_sync64 on the userptr BOs! */
    CHECK(litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT,
                                    uptr_in_buf, sizeof(uptr_in_buf),
                                    0u, &uptr_in) == LITENPU_OK,
          "import userptr in for runner");
    CHECK(litenpu_bo_import_userptr(dev_shared, LITENPU_BO_OUTPUT,
                                    uptr_out_buf, sizeof(uptr_out_buf),
                                    LITENPU_BO_IMPORT_FLAG_WRITE, &uptr_out) == LITENPU_OK,
          "import userptr out for runner");
    memcpy(uptr_in_buf, in_buf, in_len);
    memset(uptr_out_buf, 0xA5, exp_len);
    in_d.bo_opt = uptr_in;   in_d.byte_size = (uint32_t)in_len;
    out_d.bo_opt = uptr_out; out_d.byte_size = (uint32_t)exp_len;

    spy_reset();
    rc = litenpu_runner_run_multi(r_shared, &in_d, 1u, &out_d, 1u, &stats);
    CHECK(rc == LITENPU_OK, "IMPORTED_USERPTR direct-IO sync succeeds");
    CHECK(memcmp(uptr_out_buf, exp_buf, exp_len) == 0, "IMPORTED_USERPTR sync 0-ULP");
    CHECK(spy_has_exact_event(uptr_in->dev_addr, (uint64_t)in_len, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(uptr_out->dev_addr, (uint64_t)exp_len, LITENPU_SYNC_FROM_DEV),
          "IMPORTED_USERPTR sync emitted TO_DEV and FROM_DEV mem_sync64");

    memset(uptr_out_buf, 0x5A, exp_len);
    spy_reset();
    rc = litenpu_runner_submit_async(r_shared, 0u, &in_d, 1u, &out_d, 1u, 0u, &req);
    CHECK(rc == LITENPU_OK, "IMPORTED_USERPTR async submit succeeds");
    rc = litenpu_runner_wait_async(r_shared, &req, &stats);
    CHECK(rc == LITENPU_OK, "IMPORTED_USERPTR async wait succeeds");
    CHECK(memcmp(uptr_out_buf, exp_buf, exp_len) == 0, "IMPORTED_USERPTR async 0-ULP");
    CHECK(spy_has_exact_event(uptr_in->dev_addr, (uint64_t)in_len, LITENPU_SYNC_TO_DEV) &&
          spy_has_exact_event(uptr_out->dev_addr, (uint64_t)exp_len, LITENPU_SYNC_FROM_DEV),
          "IMPORTED_USERPTR async emitted TO_DEV and FROM_DEV mem_sync64");

    CHECK(litenpu_bo_free(dev_shared, uptr_out) == LITENPU_OK, "free runner uptr_out");
    CHECK(litenpu_bo_free(dev_shared, uptr_in) == LITENPU_OK, "free runner uptr_in");
    litenpu_runner_destroy(r_shared);
    litenpu_close(dev_shared);

    CHECK(litenpu_bo_free(dev_local, do_out) == LITENPU_OK, "free runner do_out");
    CHECK(litenpu_bo_free(dev_local, do_in) == LITENPU_OK, "free runner do_in");
    CHECK(litenpu_bo_free(dev_local, hv_bout) == LITENPU_OK, "free runner hv_bout");
    CHECK(litenpu_bo_free(dev_local, hv_bin) == LITENPU_OK, "free runner hv_bin");
    CHECK(litenpu_bo_free(dev_local, hv_out) == LITENPU_OK, "free runner hv_out");
    CHECK(litenpu_bo_free(dev_local, hv_in) == LITENPU_OK, "free runner hv_in");
    litenpu_runner_destroy(r_local);
    litenpu_close(dev_local);
    free(pkg_blob);
    free(in_buf);
    free(exp_buf);

    printf("RUNNER_PATHS_OK\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <mode> [args...]\n", argv[0]);
        return 2;
    }
    if (init_spy_ops() != 0) {
        return 1;
    }
    if (strcmp(argv[1], "range_sync") == 0) {
        return test_range_sync_all_kinds();
    }
    if (strcmp(argv[1], "executor") == 0 && argc >= 4) {
        return test_executor_sync_paths(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "runner") == 0 && argc >= 5) {
        return test_runner_paths(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
"""


def _compile_harness(work: Path) -> Path:
    env = get_tool_env(include_vivado=False)
    cc = _find_cc(path=env.get("PATH"))
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"

    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    backend_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")

    src = work / "d1_6b_sync_skip_probe.c"
    src.write_text(_HARNESS_C, encoding="utf-8")
    obj_dir = work / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)

    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_TEST_EXEC_SYNC_COUNTERS",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]

    jobs: list[tuple[Path, Path, list[str]]] = []
    for path in [src, *common_srcs, *backend_srcs]:
        is_backend = path.parent.resolve() == bak_dir.resolve()
        std = "-std=gnu99" if is_backend else "-std=c99"
        obj = obj_dir / f"{path.parent.name}_{path.stem}.o"
        jobs.append((path, obj, [cc, std, *base_flags, "-c", str(path), "-o", str(obj)]))

    def _compile_one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        path, _obj, argv = job
        proc = subprocess.run(
            argv,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return path, proc

    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        results = list(pool.map(_compile_one, jobs))
    for path, proc in results:
        if proc.returncode != 0:
            raise RuntimeError(
                f"Compile failed for {path.name} (rc={proc.returncode}):\n"
                f"{proc.stdout}{proc.stderr}"
            )

    objs = [str(obj) for _path, obj, _argv in jobs]
    out_bin = work / "d1_6b_sync_skip_probe"
    link = subprocess.run(
        [cc, "-O1", "-pthread", *objs, "-lm", "-o", str(out_bin)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if link.returncode != 0:
        raise RuntimeError(f"Link failed (rc={link.returncode}):\n{link.stdout}{link.stderr}")
    return out_bin


class D16bDeviceOnlySyncSkipTest(unittest.TestCase):
    """Verify WP D1.6b explicit memory_kind host-sync skip and HOST_VISIBLE preservation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env(include_vivado=False)
        shutil.rmtree(_WORK_ROOT, ignore_errors=True)
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls.probe = _compile_harness(_WORK_ROOT)
        cls.fixtures = _compile_fixtures(_WORK_ROOT / "fixtures")

    def _run_probe(self, *args: str) -> str:
        proc = subprocess.run(
            [str(self.probe), *args],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"probe failed args={args} rc={proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        return proc.stdout

    def test_01_range_sync_all_memory_kinds(self) -> None:
        out = self._run_probe("range_sync")
        self.assertIn("RANGE_SYNC_ALL_KINDS_OK", out)

    def test_02_executor_sync_paths_and_cache_isolation(self) -> None:
        pure = self.fixtures["pure_gemm"]
        hybrid = self.fixtures["hybrid_gemm"]
        out = self._run_probe("executor", str(pure.pkg), str(hybrid.pkg))
        self.assertIn("EXECUTOR_SYNC_PATHS_OK", out)

    def test_03_runner_sync_async_batch_and_device_only_reject(self) -> None:
        pure = self.fixtures["pure_gemm"]
        out = self._run_probe(
            "runner", str(pure.pkg), str(pure.in_bytes), str(pure.exp_bytes)
        )
        self.assertIn("RUNNER_PATHS_OK", out)

    def test_04_rv32_freestanding_compile_touched_units(self) -> None:
        rv_cc = shutil.which("riscv64-unknown-elf-gcc", path=self.env.get("PATH"))
        self.assertIsNotNone(rv_cc, "riscv64-unknown-elf-gcc required (no silent skip)")
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        rv_out = _WORK_ROOT / "rv32_objs"
        rv_out.mkdir(parents=True, exist_ok=True)
        touched = [
            p
            for p in _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
            if p.stem in {"litenpu_range_sync", "litenpu_executor", "litenpu_runner_async"}
        ]
        self.assertEqual(len(touched), 3, f"expected 3 touched common units, got {touched}")
        for src in touched:
            obj = rv_out / f"{src.stem}.o"
            proc = subprocess.run(
                [
                    rv_cc,
                    "-std=c99",
                    "-ffreestanding",
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-O2",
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
                ],
                cwd=str(_REPO_ROOT),
                env=self.env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"RV32 freestanding compile failed for {src.name}:\n"
                f"{proc.stdout}{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
