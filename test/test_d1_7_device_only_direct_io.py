#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.7 + L1.2b tests: positive `LITENPU_MEM_KIND_DEVICE_ONLY`
native contiguous RAW direct-IO fastpath (Sync + Async + Batch) with exact 0
host staging, exact 0 host sync (`mem_sync64`), and preserved `HOST_VISIBLE`
sync & negative admission rejections (including `STATE_INOUT`).

Builds a standalone C99 test harness against the real `driver/common/` runtime
and `backend_mock.c` (resolved from canonical `driver/sources.mk`, compiled
with `-std=c99 -Wall -Wextra -Werror` under
`${LITENPU_BUILD_DIR:-build}/stage1_builds/test_d1_7`) wrapped by a counting
`mem_sync64` spy backend, and verifies against real compiled v6 models +
`GoldenTileEmulator`:
  1. Positive sync direct-IO (`DEVICE_ONLY`, `host_ptr == NULL`, `bo_write` /
     `bo_read` roundtrip) on both `mem_is_device_local=0` (shared) and
     `mem_is_device_local=1` (discrete VRAM):
     - `litenpu_context_run` (explicit views + `litenpu_context_bind_io`),
       `litenpu_session_run`, and `litenpu_runner_run_multi` all produce
       0-ULP bit-exact output matching both `HOST_VISIBLE` golden and
       `GoldenTileEmulator`.
     - Exact 0 non-ring `mem_sync64` calls, exact 0 `mem_sync64` calls on
       `DEVICE_ONLY` BO ranges, exact 0 host staging copy passes/bytes
       (`litenpu_runner_get_io_copy_stats`), and exact direct binding counts.
  2. Positive aligned subview `DEVICE_ONLY` direct-IO:
     - Caller `litenpu_bo_subview` at non-zero 64B-aligned offset, session/
       context `view.bo_offset > 0` subviews, and disjoint input/output
       subviews carved from a single parent `DEVICE_ONLY` BO: 0-ULP bit-exact,
       exact 0 non-ring `mem_sync64`, exact 0 host staging, sentinel guard
       bytes untouched, `pin_count == 0` & `ref_count == 1` on completion.
  3. Mixed `DEVICE_ONLY` + `HOST_VISIBLE` direct-IO (`DO` in + `HV` out, and
     `HV` in + `DO` out):
     - 0-ULP bit-exact, exact 0 `mem_sync64` on the `DEVICE_ONLY` side, exact
       `TO_DEV`/`FROM_DEV` `mem_sync64` preserved on the `HOST_VISIBLE` side.
  4. Positive async & batch matrix (16-step repeated/concurrent runs):
     - `litenpu_context_run_async` + `wait`/`poll`,
       `litenpu_session_run_async` + `poll`/`wait`,
       `litenpu_runner_submit_async` + `wait`/`poll`/`finish` (both multi-slot
       hosted and single-slot static profile), including 4-way concurrent
       in-flight `DEVICE_ONLY` jobs and 16 distinct repeated frames.
     - `litenpu_runner_run_batch_bo` (16 distinct frames, multi-slot AND
       single-slot serial fallback, plus mixed `DO`+`HV` batch BO),
       `litenpu_session_run_batch` (16 items), and `litenpu_context_run_batch`
       (16 items): 0-ULP on every frame, exact 0 non-ring `mem_sync64` on
       `DEVICE_ONLY` BOs, exact 0 host staging copies, 0 BO/pin leaks.
  5. Bidirectional negative & admission rejection matrix (all assert exact
     error code, 0 submitted HW jobs, 0 non-ring `mem_sync64` calls, and
     0 leaked pins):
     - `HOST_VISIBLE` direct-IO on the exact same model (sync, async, and
       `run_batch_bo`, immediately after `DEVICE_ONLY` runs on the same
       runner/session) STILL emits exact `TO_DEV`/`FROM_DEV` `mem_sync64`.
     - Non-RAW view layouts (`NHWC`, `LOGICAL`, `NCHW`), non-contiguous /
       strided views, misaligned `bo_offset`, misaligned `run_batch_bo`
       `frame_stride`, `view.data != NULL`, FP32 quant/dequant (including warm
       shape-cache bypass), NCHW layout transform & `CH_PAD_NHWC` prepack
       (logical + native storage), padded-row output (`unaligned_head`),
       overlapping `DEVICE_ONLY` in/out BOs (sync, async, `run_batch_bo`,
       runner), hybrid CPU fallback & `FORCE_CPU` (sync, immediate async
       reject, `run_batch_bo`), `STATE_INOUT` (view validate, `bind_io`, sync,
       async, runner), and synthetic `IMPORTED_DMABUF`.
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
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder  # noqa: E402


_WORK_ROOT = get_build_dir("stage1_builds", "test_d1_7")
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


def _build_state_inout_v6_pkg(base_pkg: bytes) -> bytes:
    """Create a validated v6 package from `base_pkg` with an added `STATE_INOUT` IO record."""
    parsed = ps.parse_v6_package(base_pkg, validate=True)
    consts = parsed.constants
    ch = pp.unpack_constants_header(consts)

    weights = consts[ch.weights_offset : ch.weights_offset + ch.weights_size]
    epilogue = consts[ch.epilogue_offset : ch.epilogue_offset + ch.epilogue_size]
    params = consts[ch.params_offset : ch.params_offset + ch.params_size]
    aux = consts[ch.aux_offset : ch.aux_offset + ch.aux_size]
    op_records = consts[ch.op_records_offset : ch.op_records_offset + ch.op_records_size]
    io_raw = consts[ch.io_records_offset : ch.io_records_offset + ch.io_records_size]

    state_rec = pp.V6IoRecord(
        direction=2,  # LITENPU_IO_DIR_STATE_INOUT
        dtype=int(DType.INT8),
        zp=0,
        ndim=2,
        arena_offset=0,
        byte_size=64,
        row_stride_bytes=16,
        scale=1.0,
        shape0=4,
        shape1=16,
        shape2=1,
        shape3=1,
        name="state_kv",
        layout=0,
        prepack_kind=0,
        prepack_pad_value=0,
        prepack_flags=0,
    )
    new_io_raw = io_raw + pp.pack_v6_io_records((state_rec,))
    new_consts, new_ch = pp.build_constants_image(
        weights=weights,
        epilogue=epilogue,
        params=params,
        aux=aux,
        op_records=op_records,
        io_records=new_io_raw,
    )
    if new_ch.op_records_offset != ch.op_records_offset:
        raise RuntimeError(
            f"Unexpected op_records_offset shift: {ch.op_records_offset} -> {new_ch.op_records_offset}"
        )

    old_plan = parsed.plan
    new_plan = ps.Plan(
        tensors=parsed.tensors,
        steps=parsed.steps,
        buffers=parsed.buffers,
        relocs=parsed.relocs,
        names=parsed.names,
        templates=parsed.templates,
        constants=new_consts,
        num_inputs=int(old_plan.num_inputs) + 1,
        num_outputs=int(old_plan.num_outputs) + 1,
        num_io=int(old_plan.num_io) + 1,
        total_arena_bytes=int(old_plan.total_arena_bytes),
        total_onchip_bytes=int(old_plan.total_onchip_bytes),
        workspace_bytes=int(old_plan.workspace_bytes),
        max_pipe_depth=int(old_plan.max_pipe_depth),
        tile_count_total=int(old_plan.tile_count_total),
        diagnostics_flags=int(old_plan.diagnostics_flags),
        source_op_count=int(old_plan.source_op_count),
    )
    pkg_out = ps.serialize_v6_package(
        new_plan,
        hw_geometry=parsed.header.hw_geometry,
        required_features=int(parsed.header.required_features),
        flags=int(parsed.header.flags),
        plan_flags=int(old_plan.flags),
    )
    ps.parse_v6_package(pkg_out, validate=True)
    return pkg_out


def _compile_fixtures(root: Path) -> dict[str, _CompiledFixture]:
    root.mkdir(parents=True, exist_ok=True)
    cfg_full = HardwareConfig(features=HWFeature.FULL)
    cfg_cnn = HardwareConfig(features=HWFeature.CNN)
    out: dict[str, _CompiledFixture] = {}

    # 1. Pure-HW single-segment INT8 GEMM (64B aligned, 128B in / 128B out).
    #    Also generate 16 distinct frames for async/batch 0-ULP verification.
    rng = np.random.default_rng(2026122871)
    b = OnnxQDQGraphBuilder("d17_direct_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp = compile_onnx_to_package(m, hw_config=cfg_full)
    emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_full)
    batch_ins = []
    batch_exps = []
    for _ in range(16):
        arr = rng.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
        exp = np.asarray(emu.run(arr)).reshape(-1).astype(np.int8)
        batch_ins.append(arr)
        batch_exps.append(exp)
    in_b16 = np.concatenate(batch_ins, axis=0)
    exp_b16 = np.concatenate(batch_exps, axis=0)

    p_pkg = root / "direct_gemm.pkg.bin"
    p_in = root / "direct_gemm.batch16.in.bin"
    p_exp = root / "direct_gemm.batch16.exp.bin"
    p_pkg.write_bytes(comp.pkg_bytes)
    p_in.write_bytes(in_b16.tobytes())
    p_exp.write_bytes(exp_b16.tobytes())
    out["direct_gemm"] = _CompiledFixture(
        "direct_gemm", p_pkg, p_in, p_exp, int(batch_ins[0].nbytes), int(batch_exps[0].nbytes)
    )

    # 2. Pure-HW padded-row output head (logical 20B, row_stride 16B).
    rng2 = np.random.default_rng(2026122872)
    b2 = OnnxQDQGraphBuilder("d17_unaligned_head", act_dtype=DType.INT8)
    x2 = b2.qdq("X", "in", 0.03, 0)
    y2 = b2.linear(rng2, x2, "fc", 16, 10, act="relu")
    m2 = b2.finalize("X", (1, 2, 16), y2, (1, 2, 10))
    comp2 = compile_onnx_to_package(m2, hw_config=cfg_full)
    in2 = rng2.integers(-128, 127, size=32, dtype=np.int16).astype(np.int8)
    exp2 = np.asarray(
        GoldenTileEmulator(comp2.pkg_bytes, hw_config=cfg_full).run(in2)
    ).reshape(-1).astype(np.int8)
    p2_pkg = root / "unaligned_head.pkg.bin"
    p2_in = root / "unaligned_head.in.bin"
    p2_exp = root / "unaligned_head.exp.bin"
    p2_pkg.write_bytes(comp2.pkg_bytes)
    p2_in.write_bytes(in2.tobytes())
    p2_exp.write_bytes(exp2.tobytes())
    out["unaligned_head"] = _CompiledFixture(
        "unaligned_head", p2_pkg, p2_in, p2_exp, int(in2.nbytes), int(exp2.nbytes)
    )

    # 3. Conv2D NCHW + CH_PAD_NHWC input prepack (input C=3 -> padded).
    rng3 = np.random.default_rng(2026122873)
    b3 = OnnxQDQGraphBuilder("d17_conv_nchw_prepack", act_dtype=DType.INT8)
    x3 = b3.qdq("X", "in", 0.03, 0)
    y3 = b3.conv2d(rng3, x3, "c1", 3, 16, 3, pad=1, act="relu")
    m3 = b3.finalize("X", (1, 3, 4, 4), y3, (1, 16, 4, 4))
    comp3 = compile_onnx_to_package(m3, hw_config=cfg_full)
    in3_nchw = rng3.integers(-64, 63, size=(1, 3, 4, 4), dtype=np.int16).astype(np.int8)
    in3_nhwc = np.ascontiguousarray(np.transpose(in3_nchw, (0, 2, 3, 1)))
    exp3_nhwc = np.asarray(
        GoldenTileEmulator(comp3.pkg_bytes, hw_config=cfg_full).run(in3_nhwc)
    ).reshape(1, 4, 4, 16).astype(np.int8)
    exp3_nchw = np.ascontiguousarray(np.transpose(exp3_nhwc, (0, 3, 1, 2)))
    p3_pkg = root / "conv_nchw_prepack.pkg.bin"
    p3_in = root / "conv_nchw_prepack.in.bin"
    p3_exp = root / "conv_nchw_prepack.exp.bin"
    p3_pkg.write_bytes(comp3.pkg_bytes)
    p3_in.write_bytes(in3_nchw.tobytes())
    p3_exp.write_bytes(exp3_nchw.tobytes())
    out["conv_nchw_prepack"] = _CompiledFixture(
        "conv_nchw_prepack", p3_pkg, p3_in, p3_exp, int(in3_nchw.nbytes), int(exp3_nchw.nbytes)
    )

    # 4. Hybrid CPU fallback model: HW GEMM -> CPU LayerNorm (CNN lacks TRANSFORMER) -> HW GEMM.
    rng4 = np.random.default_rng(2026122874)
    b4 = OnnxQDQGraphBuilder("d17_cpu_fallback_hybrid", act_dtype=DType.INT8)
    x4 = b4.qdq("X", "in", 0.03, 0)
    h4 = b4.linear(rng4, x4, "fc1", 16, 16, act="relu")
    h4 = b4.layernorm(rng4, h4, "ln", 16)
    y4 = b4.linear(rng4, h4, "fc2", 16, 16, act=None)
    m4 = b4.finalize("X", (1, 4, 16), y4, (1, 4, 16))
    comp4 = compile_onnx_to_package(m4, hw_config=cfg_cnn)
    in4 = rng4.integers(-64, 63, size=64, dtype=np.int16).astype(np.int8)
    exp4 = np.asarray(
        GoldenTileEmulator(comp4.pkg_bytes, hw_config=cfg_cnn).run(in4)
    ).reshape(-1).astype(np.int8)
    p4_pkg = root / "cpu_fallback_hybrid.pkg.bin"
    p4_in = root / "cpu_fallback_hybrid.in.bin"
    p4_exp = root / "cpu_fallback_hybrid.exp.bin"
    p4_pkg.write_bytes(comp4.pkg_bytes)
    p4_in.write_bytes(in4.tobytes())
    p4_exp.write_bytes(exp4.tobytes())
    out["cpu_fallback_hybrid"] = _CompiledFixture(
        "cpu_fallback_hybrid", p4_pkg, p4_in, p4_exp, int(in4.nbytes), int(exp4.nbytes)
    )

    # 5. Validated v6 package with an explicit STATE_INOUT IO record ("state_kv").
    state_pkg_bytes = _build_state_inout_v6_pkg(comp.pkg_bytes)
    p5_pkg = root / "state_inout_gemm.pkg.bin"
    p5_pkg.write_bytes(state_pkg_bytes)
    out["state_inout_gemm"] = _CompiledFixture(
        "state_inout_gemm", p5_pkg, p_in, p_exp, int(batch_ins[0].nbytes), int(batch_exps[0].nbytes)
    )

    return out


_HARNESS_C = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_context.h"
#include "litenpu_runner.h"

extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void);

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_EQ_INT(got, exp, msg)                                            \
    do {                                                                       \
        int _g = (int)(got);                                                   \
        int _e = (int)(exp);                                                   \
        if (_g != _e) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s (got=%d expected=%d)\n",         \
                    __FILE__, __LINE__, (msg), _g, _e);                        \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_EQ_U64(got, exp, msg)                                            \
    do {                                                                       \
        uint64_t _g = (uint64_t)(got);                                         \
        uint64_t _e = (uint64_t)(exp);                                         \
        if (_g != _e) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s (got=%llu expected=%llu)\n",     \
                    __FILE__, __LINE__, (msg),                                 \
                    (unsigned long long)_g, (unsigned long long)_e);           \
            return 1;                                                          \
        }                                                                      \
    } while (0)

/* ============================================================================
 * Counting `mem_sync64` & `host_alloc` Spy Backend
 * ============================================================================ */

#define SPY_MAX_EVENTS 2048u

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
    uint64_t         host_alloc_calls;
    uint64_t         host_alloc_bytes;
} spy_state_t;

static const litenpu_backend_ops_t *g_real_ops = NULL;
static litenpu_backend_ops_t        g_spy_ops;
static spy_state_t                  g_spy;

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

static bool spy_event_is_cmd_ring(const litenpu_device_t *dev,
                                  const spy_sync_event_t *e)
{
    uint32_t c;
    if (dev == NULL || e == NULL) {
        return false;
    }
    for (c = 0u; c < dev->num_cores; ++c) {
        uint64_t r0 = dev->cores[c].ring_dev_addr;
        uint64_t rs = dev->cores[c].ring_alloc_bytes;
        if (rs > 0ULL && e->dev_addr >= r0 && (e->dev_addr - r0) < rs) {
            return true;
        }
    }
    return false;
}

static uint32_t spy_count_non_ring_syncs(const litenpu_device_t *dev,
                                         uint32_t                dir_mask)
{
    uint32_t i;
    uint32_t count = 0u;
    for (i = 0u; i < g_spy.logged; ++i) {
        const spy_sync_event_t *e = &g_spy.events[i];
        if ((e->dir & dir_mask) != 0u && !spy_event_is_cmd_ring(dev, e)) {
            count += 1u;
        }
    }
    return count;
}

static uint32_t spy_count_bo_syncs(const litenpu_bo_t *bo, uint32_t dir_mask)
{
    uint32_t i;
    uint32_t count = 0u;
    uint64_t base;
    uint64_t span;
    if (bo == NULL) {
        return 0u;
    }
    base = litenpu_bo_dev_addr(bo);
    span = litenpu_bo_size(bo);
    for (i = 0u; i < g_spy.logged; ++i) {
        const spy_sync_event_t *e = &g_spy.events[i];
        if ((e->dir & dir_mask) != 0u && e->size > 0ULL) {
            uint64_t e0 = e->dev_addr;
            uint64_t e1 = e0 + e->size;
            uint64_t b1 = base + span;
            if (e0 < b1 && base < e1) {
                count += 1u;
            }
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
    g_spy.host_alloc_calls += 1ULL;
    g_spy.host_alloc_bytes += (uint64_t)size;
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
    CHECK_EQ_INT(rc, LITENPU_OK, "register spy_ops mem_ext");
    return 0;
}

static int open_spy_device(
    bool               device_local,
    uint32_t           feature_mask,
    bool               with_host_alloc,
    litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t   mcfg;
    litenpu_device_cfg_t dcfg;
    void                *bctx = NULL;
    int rc;

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.mem_is_device_local = device_local ? 1u : 0u;
    mcfg.has_mem_local       = true;
    mcfg.onchip_kb           = 0u;
    mcfg.use_zero_onchip     = true;
    mcfg.feature_mask        = feature_mask;
    mcfg.has_feature_mask    = true;

    rc = g_real_ops->open("mock://1", &mcfg, &bctx);
    CHECK(rc == LITENPU_OK && bctx != NULL, "open mock bctx");

    litenpu_device_cfg_init_default(&dcfg);
    if (with_host_alloc) {
        dcfg.platform_hooks.host_alloc = test_host_alloc;
        dcfg.platform_hooks.host_free  = test_host_free;
    }
    rc = litenpu_open_with_backend(&g_spy_ops, bctx, true, &dcfg, dev_out);
    if (rc != LITENPU_OK) {
        g_real_ops->close(bctx);
    }
    CHECK(rc == LITENPU_OK && *dev_out != NULL, "open device with spy ops");
    return 0;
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

static void init_raw_bo_view(
    litenpu_tensor_view_t *v,
    litenpu_bo_t          *bo,
    uint64_t               bo_offset,
    const litenpu_io_info_t *info)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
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

static int alloc_device_only_checked(
    litenpu_device_t      *dev,
    litenpu_bo_partition_t part,
    uint64_t               size_bytes,
    litenpu_bo_t         **bo_out)
{
    int rc;

    rc = litenpu_bo_alloc_ex(dev, part, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES,
                             (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY, bo_out);
    CHECK_EQ_INT(rc, LITENPU_OK, "bo_alloc_ex DEVICE_ONLY");
    CHECK(*bo_out != NULL, "DEVICE_ONLY bo non-NULL");
    CHECK(litenpu_bo_host_ptr(*bo_out) == NULL, "DEVICE_ONLY host_ptr == NULL");
    CHECK(litenpu_bo_memory_kind(*bo_out) == LITENPU_MEM_KIND_DEVICE_ONLY,
          "memory_kind == DEVICE_ONLY");
    CHECK(litenpu_bo_is_device_only(*bo_out), "is_device_only == true");
    return 0;
}

/* ============================================================================
 * Mode 1: Positive Sync Direct-IO (`DEVICE_ONLY` vs `HOST_VISIBLE` Golden,
 *         both shared `device_local=0` and discrete `device_local=1`)
 * ============================================================================ */
static int test_positive_sync_direct_io(
    const char *pkg_path,
    const char *in_b16_path,
    const char *exp_b16_path,
    bool        device_local)
{
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    uint8_t *pkg = read_file_all(pkg_path, &pkg_len);
    uint8_t *in_all = read_file_all(in_b16_path, &in_len);
    uint8_t *exp_all = read_file_all(exp_b16_path, &exp_len);
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t  *runner = NULL;
    litenpu_io_info_t  in_info, out_info;
    litenpu_bo_t      *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t      *do_in = NULL, *do_out = NULL;
    litenpu_bo_alloc_caps_t bo_caps;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t io_stats;
    uint8_t hv_golden[128];
    uint8_t do_readback[128];
    uint8_t poison[128];
    int rc;

    CHECK(pkg != NULL && in_all != NULL && exp_all != NULL, "read fixtures");
    CHECK(in_len >= 128u && exp_len >= 128u, "fixture byte lengths");
    memset(poison, 0xA5, sizeof(poison));

    CHECK(open_spy_device(device_local, 0x1Fu, true, &dev) == 0, "open spy dev");
    memset(&bo_caps, 0, sizeof(bo_caps));
    CHECK_EQ_INT(litenpu_bo_alloc_caps(dev, &bo_caps), LITENPU_OK, "bo_alloc_caps");
    CHECK((bo_caps.caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) != 0u,
          "backend advertises DEVICE_ONLY_DIRECT_IO");

    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load model");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_U64(in_info.byte_size, 128ULL, "in_bytes == 128");
    CHECK_EQ_U64(out_info.byte_size, 128ULL, "out_bytes == 128");

    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create session");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create context");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                 LITENPU_OK, "create runner");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 128u, &hv_in), LITENPU_OK, "alloc hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 128u, &hv_out), LITENPU_OK, "alloc hv_out");
    CHECK(alloc_device_only_checked(dev, LITENPU_BO_INPUT, 128u, &do_in) == 0, "alloc do_in");
    CHECK(alloc_device_only_checked(dev, LITENPU_BO_OUTPUT, 128u, &do_out) == 0, "alloc do_out");

    /* Baseline HOST_VISIBLE run -> golden + verify exact TO_DEV & FROM_DEV syncs */
    memcpy(litenpu_bo_host_ptr(hv_in), in_all, 128u);
    memset(litenpu_bo_host_ptr(hv_out), 0x5A, 128u);
    {
        litenpu_tensor_view_t vin, vout;
        init_raw_bo_view(&vin, hv_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_out, 0ULL, &out_info);
        spy_reset();
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "HOST_VISIBLE session_run");
        CHECK(spy_count_bo_syncs(hv_in, LITENPU_SYNC_TO_DEV) >= 1u,
              "HOST_VISIBLE input emits TO_DEV mem_sync64");
        CHECK(spy_count_bo_syncs(hv_out, LITENPU_SYNC_FROM_DEV) >= 1u,
              "HOST_VISIBLE output emits FROM_DEV mem_sync64");
        memcpy(hv_golden, litenpu_bo_host_ptr(hv_out), 128u);
        CHECK(memcmp(hv_golden, exp_all, 128u) == 0,
              "HOST_VISIBLE matches GoldenTileEmulator 0-ULP");
    }

    /* Populate DEVICE_ONLY input via litenpu_bo_write; poison output via bo_write */
    CHECK_EQ_INT(litenpu_bo_write(dev, do_in, 0ULL, in_all, 128u), LITENPU_OK, "bo_write do_in");
    CHECK_EQ_INT(litenpu_bo_write(dev, do_out, 0ULL, poison, 128u), LITENPU_OK, "bo_write poison do_out");

    /* 1a. litenpu_session_run with DEVICE_ONLY direct-IO */
    {
        litenpu_tensor_view_t vin, vout;
        uint64_t jobs_before = get_jobs_submitted(dev);
        init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
        spy_reset();
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "DEVICE_ONLY session_run");
        CHECK_EQ_U64(get_jobs_submitted(dev), jobs_before + 1ULL, "session submitted 1 HW job");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY session_run emits 0 non-ring mem_sync64");
        CHECK_EQ_U64(spy_count_bo_syncs(do_in, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY in BO 0 mem_sync64");
        CHECK_EQ_U64(spy_count_bo_syncs(do_out, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY out BO 0 mem_sync64");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "DEVICE_ONLY session_run 0 staging host_alloc");
        memset(do_readback, 0, sizeof(do_readback));
        CHECK_EQ_INT(litenpu_bo_read(dev, do_out, 0ULL, do_readback, 128u), LITENPU_OK, "bo_read do_out");
        CHECK(memcmp(do_readback, hv_golden, 128u) == 0,
              "DEVICE_ONLY session_run matches HOST_VISIBLE golden 0-ULP");
        CHECK_EQ_U64(do_in->pin_count, 0ULL, "do_in pin_count == 0 after session_run");
        CHECK_EQ_U64(do_out->pin_count, 0ULL, "do_out pin_count == 0 after session_run");
    }

    /* 1b. litenpu_context_run (explicit views) + litenpu_context_bind_io */
    {
        litenpu_tensor_view_t vin, vout;
        init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_out, 0ULL, &out_info);

        CHECK_EQ_INT(litenpu_bo_write(dev, do_out, 0ULL, poison, 128u), LITENPU_OK, "poison do_out");
        spy_reset();
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "DEVICE_ONLY context_run explicit");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY context_run explicit 0 non-ring mem_sync64");
        /* Cold context first run may lazily allocate runner->io_cache once (<=1);
         * warm repeat & bound runs below must perform exact 0 host_alloc calls. */
        CHECK(g_spy.host_alloc_calls <= 1ULL, "DEVICE_ONLY cold context_run <=1 lazy io_cache alloc");
        CHECK_EQ_INT(litenpu_bo_read(dev, do_out, 0ULL, do_readback, 128u), LITENPU_OK, "bo_read");
        CHECK(memcmp(do_readback, hv_golden, 128u) == 0,
              "DEVICE_ONLY context_run explicit 0-ULP");

        /* Warm explicit repeat must perform exact 0 host_alloc & 0 non-ring syncs */
        CHECK_EQ_INT(litenpu_bo_write(dev, do_out, 0ULL, poison, 128u), LITENPU_OK, "poison do_out");
        spy_reset();
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "DEVICE_ONLY context_run explicit warm");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY context_run warm 0 non-ring mem_sync64");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "DEVICE_ONLY context_run warm 0 host_alloc");
        CHECK_EQ_INT(litenpu_bo_read(dev, do_out, 0ULL, do_readback, 128u), LITENPU_OK, "bo_read");
        CHECK(memcmp(do_readback, hv_golden, 128u) == 0,
              "DEVICE_ONLY context_run warm 0-ULP");

        /* Bound IO path (`litenpu_context_bind_io` + `litenpu_context_run(NULL, 0, NULL, 0)`) */
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info.name, &vin), LITENPU_OK, "bind_io in");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, out_info.name, &vout), LITENPU_OK, "bind_io out");
        CHECK_EQ_INT(litenpu_bo_write(dev, do_out, 0ULL, poison, 128u), LITENPU_OK, "poison do_out");
        spy_reset();
        rc = litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "DEVICE_ONLY context_run bound");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY context_run bound 0 non-ring mem_sync64");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "DEVICE_ONLY context_run bound 0 staging host_alloc");
        CHECK_EQ_INT(litenpu_bo_read(dev, do_out, 0ULL, do_readback, 128u), LITENPU_OK, "bo_read");
        CHECK(memcmp(do_readback, hv_golden, 128u) == 0,
              "DEVICE_ONLY context_run bound 0-ULP");
    }

    /* 1c. litenpu_runner_run_multi with DEVICE_ONLY direct-IO + io_copy_stats proof */
    {
        litenpu_runner_in_t  rin;
        litenpu_runner_out_t rout;
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt     = do_in;
        rin.data       = NULL;
        rin.byte_size  = 128u;
        rout.bo_opt    = do_out;
        rout.data      = NULL;
        rout.byte_size = 128u;

        CHECK_EQ_INT(litenpu_bo_write(dev, do_out, 0ULL, poison, 128u), LITENPU_OK, "poison do_out");
        litenpu_runner_reset_io_copy_stats(runner);
        spy_reset();
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "DEVICE_ONLY runner_run_multi");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "DEVICE_ONLY runner_run_multi 0 non-ring mem_sync64");
        memset(&io_stats, 0, sizeof(io_stats));
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "io_copy_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "0 input staging copy passes");
        CHECK_EQ_U64(io_stats.input_copy_bytes, 0ULL, "0 input staging copy bytes");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "0 output staging copy passes");
        CHECK_EQ_U64(io_stats.output_copy_bytes, 0ULL, "0 output staging copy bytes");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 1ULL, "1 direct input binding");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 1ULL, "1 direct output binding");
        CHECK_EQ_INT(litenpu_bo_read(dev, do_out, 0ULL, do_readback, 128u), LITENPU_OK, "bo_read");
        CHECK(memcmp(do_readback, hv_golden, 128u) == 0,
              "DEVICE_ONLY runner_run_multi 0-ULP");

        /* Immediately follow with HOST_VISIBLE on the SAME runner & session to prove
         * override/direct/sync caches NEVER leak DEVICE_ONLY sync-skip onto HOST_VISIBLE! */
        memset(litenpu_bo_host_ptr(hv_out), 0x33, 128u);
        rin.bo_opt     = hv_in;
        rin.data       = NULL;
        rout.bo_opt    = hv_out;
        rout.data      = NULL;
        spy_reset();
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "HOST_VISIBLE runner_run_multi after DEVICE_ONLY");
        CHECK(spy_count_bo_syncs(hv_in, LITENPU_SYNC_TO_DEV) >= 1u,
              "HOST_VISIBLE input STILL emits TO_DEV after DEVICE_ONLY");
        CHECK(spy_count_bo_syncs(hv_out, LITENPU_SYNC_FROM_DEV) >= 1u,
              "HOST_VISIBLE output STILL emits FROM_DEV after DEVICE_ONLY");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), hv_golden, 128u) == 0,
              "HOST_VISIBLE after DEVICE_ONLY 0-ULP");
    }

    /* 1d. Mixed DEVICE_ONLY + HOST_VISIBLE (DO in + HV out, and HV in + DO out) */
    {
        litenpu_tensor_view_t vin, vout;

        /* DO in + HV out */
        memset(litenpu_bo_host_ptr(hv_out), 0x77, 128u);
        init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_out, 0ULL, &out_info);
        spy_reset();
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "Mixed DO-in + HV-out session_run");
        CHECK_EQ_U64(spy_count_bo_syncs(do_in, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "Mixed DO-in 0 syncs");
        CHECK(spy_count_bo_syncs(hv_out, LITENPU_SYNC_FROM_DEV) >= 1u,
              "Mixed HV-out preserves FROM_DEV sync");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), hv_golden, 128u) == 0,
              "Mixed DO-in + HV-out 0-ULP");

        /* HV in + DO out */
        CHECK_EQ_INT(litenpu_bo_write(dev, do_out, 0ULL, poison, 128u), LITENPU_OK, "poison do_out");
        init_raw_bo_view(&vin, hv_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
        spy_reset();
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "Mixed HV-in + DO-out session_run");
        CHECK(spy_count_bo_syncs(hv_in, LITENPU_SYNC_TO_DEV) >= 1u,
              "Mixed HV-in preserves TO_DEV sync");
        CHECK_EQ_U64(spy_count_bo_syncs(do_out, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "Mixed DO-out 0 syncs");
        CHECK_EQ_INT(litenpu_bo_read(dev, do_out, 0ULL, do_readback, 128u), LITENPU_OK, "bo_read");
        CHECK(memcmp(do_readback, hv_golden, 128u) == 0,
              "Mixed HV-in + DO-out 0-ULP");
    }

    CHECK_EQ_INT(litenpu_bo_free(dev, do_out), LITENPU_OK, "free do_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, do_in), LITENPU_OK, "free do_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    free(in_all);
    free(exp_all);
    return 0;
}

/* ============================================================================
 * Mode 2: Aligned Subview `DEVICE_ONLY` Direct-IO + Guard Byte Preservation
 * ============================================================================ */
static int test_subview_direct_io(
    const char *pkg_path,
    const char *in_b16_path,
    const char *exp_b16_path)
{
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    uint8_t *pkg = read_file_all(pkg_path, &pkg_len);
    uint8_t *in_all = read_file_all(in_b16_path, &in_len);
    uint8_t *exp_all = read_file_all(exp_b16_path, &exp_len);
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t  *runner = NULL;
    litenpu_io_info_t  in_info, out_info;
    litenpu_bo_t      *parent = NULL;
    litenpu_bo_t      *sub_in = NULL, *sub_out = NULL;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t io_stats;
    uint8_t full_init[640];
    uint8_t read_all[640];
    uint8_t guard64[64];
    int rc;

    CHECK(pkg != NULL && in_all != NULL && exp_all != NULL, "read fixtures");
    CHECK(in_len >= 256u && exp_len >= 256u, "fixture lengths");
    memset(guard64, 0xCC, sizeof(guard64));
    memset(full_init, 0xCC, sizeof(full_init));

    CHECK(open_spy_device(true, 0x1Fu, true, &dev) == 0, "open discrete spy dev");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load model");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                 LITENPU_OK, "create runner");

    /* Single parent DEVICE_ONLY BO (640B) partitioned as:
     *   [0..64):    guard0
     *   [64..192):  disjoint input (128B)
     *   [192..256): guard1
     *   [256..384): disjoint output (128B)
     *   [384..448): guard2
     *   [448..576): second disjoint output for bo_offset test (128B)
     *   [576..640): guard3
     */
    CHECK(alloc_device_only_checked(dev, LITENPU_BO_ARENA, 640u, &parent) == 0, "alloc 640B parent");
    CHECK_EQ_INT(litenpu_bo_write(dev, parent, 0ULL, full_init, 640u), LITENPU_OK, "fill guards");
    CHECK_EQ_INT(litenpu_bo_write(dev, parent, 64ULL, in_all + 128u, 128u),
                 LITENPU_OK, "write frame1 input at +64");

    /* 2a. Explicit caller subviews at +64 (in) and +256 (out) via runner + session */
    CHECK_EQ_INT(litenpu_bo_subview(dev, parent, 64ULL, 128u, &sub_in), LITENPU_OK, "sub_in");
    CHECK_EQ_INT(litenpu_bo_subview(dev, parent, 256ULL, 128u, &sub_out), LITENPU_OK, "sub_out");
    CHECK(litenpu_bo_host_ptr(sub_in) == NULL && litenpu_bo_host_ptr(sub_out) == NULL,
          "subviews keep host_ptr == NULL");
    CHECK(litenpu_bo_is_device_only(sub_in) && litenpu_bo_is_device_only(sub_out),
          "subviews keep DEVICE_ONLY kind");

    {
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = sub_in;
        rin.byte_size = 128u;
        rout.bo_opt = sub_out;
        rout.byte_size = 128u;

        litenpu_runner_reset_io_copy_stats(runner);
        spy_reset();
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "runner subview direct-IO");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "runner subview 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "subview 0 input staging");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "subview 0 output staging");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 1ULL, "subview 1 direct in");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 1ULL, "subview 1 direct out");

        CHECK_EQ_INT(litenpu_bo_read(dev, parent, 0ULL, read_all, 640u), LITENPU_OK, "read parent");
        CHECK(memcmp(read_all + 256u, exp_all + 128u, 128u) == 0,
              "runner subview output matches frame1 golden 0-ULP");
        CHECK(memcmp(read_all + 0u, guard64, 64u) == 0, "guard0 intact");
        CHECK(memcmp(read_all + 192u, guard64, 64u) == 0, "guard1 intact");
        CHECK(memcmp(read_all + 384u, guard64, 64u) == 0, "guard2 intact");
    }

    /* 2b. Session/Context `view.bo_offset > 0` disjoint subviews inside parent */
    {
        litenpu_tensor_view_t vin, vout;
        init_raw_bo_view(&vin, parent, 64ULL, &in_info);
        init_raw_bo_view(&vout, parent, 448ULL, &out_info);
        spy_reset();
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "context_run bo_offset disjoint subviews");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "context bo_offset subview 0 non-ring mem_sync64");
        CHECK(g_spy.host_alloc_calls <= 1ULL, "cold context bo_offset subview <=1 lazy io_cache alloc");

        /* Warm repeat confirms exact 0 host_alloc (zero staging allocation) */
        CHECK_EQ_INT(litenpu_bo_write(dev, parent, 448ULL, guard64, 64u), LITENPU_OK, "re-poison +448");
        spy_reset();
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "context_run bo_offset disjoint subviews warm");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "context bo_offset subview warm 0 non-ring mem_sync64");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "context bo_offset subview warm 0 host_alloc");

        CHECK_EQ_INT(litenpu_bo_read(dev, parent, 0ULL, read_all, 640u), LITENPU_OK, "read parent");
        CHECK(memcmp(read_all + 448u, exp_all + 128u, 128u) == 0,
              "context bo_offset subview matches frame1 golden 0-ULP");
        CHECK(memcmp(read_all + 384u, guard64, 64u) == 0, "guard2 intact");
        CHECK(memcmp(read_all + 576u, guard64, 64u) == 0, "guard3 intact");
        CHECK_EQ_U64(parent->pin_count, 0ULL, "parent pin_count == 0");
    }

    CHECK_EQ_INT(litenpu_bo_free(dev, sub_out), LITENPU_OK, "free sub_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, sub_in), LITENPU_OK, "free sub_in");
    CHECK_EQ_U64(parent->ref_count, 1ULL, "parent ref_count back to 1 (no leaked subview refs)");
    CHECK_EQ_INT(litenpu_bo_free(dev, parent), LITENPU_OK, "free parent");

    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    free(in_all);
    free(exp_all);
    return 0;
}

/* ============================================================================
 * Mode 3: Async + Batch Matrix (16-step repeated/concurrent runs,
 *         multi-slot hosted + single-slot static profile, 0 sync, 0 staging, 0 leaks)
 * ============================================================================ */
static int test_async_and_batch_matrix(
    const char *pkg_path,
    const char *in_b16_path,
    const char *exp_b16_path)
{
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    uint8_t *pkg = read_file_all(pkg_path, &pkg_len);
    uint8_t *in_all = read_file_all(in_b16_path, &in_len);
    uint8_t *exp_all = read_file_all(exp_b16_path, &exp_len);
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t  *runner = NULL;
    litenpu_io_info_t  in_info, out_info;
    litenpu_bo_t      *batch_do_in = NULL, *batch_do_out = NULL;
    litenpu_bo_t      *batch_hv_in = NULL, *batch_hv_out = NULL;
    uint8_t            readback[16u * 128u];
    uint8_t            poison[16u * 128u];
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t io_stats;
    uint32_t           f;
    int                rc;

    CHECK(pkg != NULL && in_all != NULL && exp_all != NULL, "read fixtures");
    CHECK_EQ_U64(in_len, 16ULL * 128ULL, "16 frames input");
    CHECK_EQ_U64(exp_len, 16ULL * 128ULL, "16 frames golden");
    memset(poison, 0xE1, sizeof(poison));

    CHECK(open_spy_device(true, 0x1Fu, true, &dev) == 0, "open spy dev");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load model");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                 LITENPU_OK, "create runner");

    CHECK(alloc_device_only_checked(dev, LITENPU_BO_INPUT, 16u * 128u, &batch_do_in) == 0, "alloc batch_do_in");
    CHECK(alloc_device_only_checked(dev, LITENPU_BO_OUTPUT, 16u * 128u, &batch_do_out) == 0, "alloc batch_do_out");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 16u * 128u, &batch_hv_in),
                 LITENPU_OK, "alloc batch_hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 16u * 128u, &batch_hv_out),
                 LITENPU_OK, "alloc batch_hv_out");

    CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_in, 0ULL, in_all, 16u * 128u),
                 LITENPU_OK, "bo_write 16 frames");
    memcpy(litenpu_bo_host_ptr(batch_hv_in), in_all, 16u * 128u);

    /* 3a. 4-way concurrent in-flight `litenpu_session_run_async` + 16 frames total */
    {
        litenpu_bo_t *in_subs[4];
        litenpu_bo_t *out_subs[4];
        uint32_t wave;

        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison batch_do_out");
        for (wave = 0u; wave < 4u; ++wave) {
            litenpu_async_handle_t handles[4];
            uint32_t k;
            for (k = 0u; k < 4u; ++k) {
                uint32_t idx = wave * 4u + k;
                CHECK_EQ_INT(litenpu_bo_subview(dev, batch_do_in, (uint64_t)idx * 128ULL, 128u, &in_subs[k]),
                             LITENPU_OK, "in sub");
                CHECK_EQ_INT(litenpu_bo_subview(dev, batch_do_out, (uint64_t)idx * 128ULL, 128u, &out_subs[k]),
                             LITENPU_OK, "out sub");
            }
            spy_reset();
            for (k = 0u; k < 4u; ++k) {
                litenpu_tensor_view_t vin, vout;
                init_raw_bo_view(&vin, in_subs[k], 0ULL, &in_info);
                init_raw_bo_view(&vout, out_subs[k], 0ULL, &out_info);
                rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &handles[k]);
                CHECK_EQ_INT(rc, LITENPU_OK, "session_run_async DEVICE_ONLY");
            }
            for (k = 0u; k < 4u; ++k) {
                int prc = litenpu_session_poll(sess, handles[k]);
                CHECK(prc == LITENPU_POLL_DONE || prc == LITENPU_POLL_PENDING, "session_poll valid");
                rc = litenpu_session_wait(sess, handles[k], 5000u, &stats);
                CHECK_EQ_INT(rc, LITENPU_OK, "session_wait DEVICE_ONLY");
            }
            CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                         0ULL, "session_run_async 4-way wave 0 non-ring mem_sync64");
            for (k = 0u; k < 4u; ++k) {
                CHECK_EQ_INT(litenpu_bo_free(dev, out_subs[k]), LITENPU_OK, "free out_sub");
                CHECK_EQ_INT(litenpu_bo_free(dev, in_subs[k]), LITENPU_OK, "free in_sub");
            }
        }
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 16u * 128u),
                     LITENPU_OK, "bo_read 16 async frames");
        CHECK(memcmp(readback, exp_all, 16u * 128u) == 0,
              "session_run_async 16 distinct frames 0-ULP");
        CHECK_EQ_U64(batch_do_in->pin_count, 0ULL, "batch_do_in pin_count == 0");
        CHECK_EQ_U64(batch_do_out->pin_count, 0ULL, "batch_do_out pin_count == 0");
        CHECK_EQ_U64(batch_do_in->ref_count, 1ULL, "batch_do_in ref_count == 1");
        CHECK_EQ_U64(batch_do_out->ref_count, 1ULL, "batch_do_out ref_count == 1");
    }

    /* 3b. `litenpu_context_run_async` + `wait` (16 repeated steps using bo_offset) */
    {
        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison batch_do_out");
        spy_reset();
        for (f = 0u; f < 16u; ++f) {
            litenpu_tensor_view_t vin, vout;
            litenpu_async_handle_t h;
            init_raw_bo_view(&vin, batch_do_in, (uint64_t)f * 128ULL, &in_info);
            init_raw_bo_view(&vout, batch_do_out, (uint64_t)f * 128ULL, &out_info);
            rc = litenpu_context_run_async(ctx, &vin, 1u, &vout, 1u, &h);
            CHECK_EQ_INT(rc, LITENPU_OK, "context_run_async DEVICE_ONLY");
            rc = litenpu_context_wait(ctx, h, 5000u, &stats);
            CHECK_EQ_INT(rc, LITENPU_OK, "context_wait DEVICE_ONLY");
        }
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "context_run_async 16 steps 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 16u * 128u),
                     LITENPU_OK, "bo_read ctx async");
        CHECK(memcmp(readback, exp_all, 16u * 128u) == 0,
              "context_run_async 16 distinct frames 0-ULP");
    }

    /* 3c. `litenpu_runner_submit_async` + `wait` AND `poll`/`finish` (concurrent multi-slot) */
    {
        litenpu_bo_t *in_subs[4];
        litenpu_bo_t *out_subs[4];
        litenpu_runner_async_t reqs[4];
        uint32_t k;

        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison");
        (void)litenpu_runner_ensure_arena_slots(runner, 4u);
        for (k = 0u; k < 4u; ++k) {
            CHECK_EQ_INT(litenpu_bo_subview(dev, batch_do_in, (uint64_t)k * 128ULL, 128u, &in_subs[k]),
                         LITENPU_OK, "in_sub");
            CHECK_EQ_INT(litenpu_bo_subview(dev, batch_do_out, (uint64_t)k * 128ULL, 128u, &out_subs[k]),
                         LITENPU_OK, "out_sub");
        }
        litenpu_runner_reset_io_copy_stats(runner);
        spy_reset();
        for (k = 0u; k < 4u; ++k) {
            litenpu_runner_in_t rin;
            litenpu_runner_out_t rout;
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = in_subs[k];
            rin.byte_size = 128u;
            rout.bo_opt = out_subs[k];
            rout.byte_size = 128u;
            rc = litenpu_runner_submit_async(runner, k, &rin, 1u, &rout, 1u, 0u, &reqs[k]);
            CHECK_EQ_INT(rc, LITENPU_OK, "runner_submit_async DEVICE_ONLY");
        }
        for (k = 0u; k < 4u; ++k) {
            if ((k & 1u) == 0u) {
                rc = litenpu_runner_wait_async(runner, &reqs[k], &stats);
                CHECK_EQ_INT(rc, LITENPU_OK, "runner_wait_async DEVICE_ONLY");
            } else {
                int prc;
                do {
                    prc = litenpu_runner_poll_async(runner, &reqs[k]);
                } while (prc == LITENPU_POLL_PENDING);
                CHECK_EQ_INT(prc, LITENPU_POLL_DONE, "runner_poll_async DONE");
                rc = litenpu_runner_finish_async(runner, &reqs[k], 0ULL, 0ULL, &stats);
                CHECK_EQ_INT(rc, LITENPU_OK, "runner_finish_async DEVICE_ONLY");
            }
        }
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "runner_submit_async 4-way 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "async 0 input copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "async 0 output copies");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 4ULL, "async 4 direct in");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 4ULL, "async 4 direct out");
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 4u * 128u),
                     LITENPU_OK, "bo_read 4 async frames");
        CHECK(memcmp(readback, exp_all, 4u * 128u) == 0,
              "runner_submit_async 4-way 0-ULP");
        for (k = 0u; k < 4u; ++k) {
            CHECK_EQ_INT(litenpu_bo_free(dev, out_subs[k]), LITENPU_OK, "free out_sub");
            CHECK_EQ_INT(litenpu_bo_free(dev, in_subs[k]), LITENPU_OK, "free in_sub");
        }
    }

    /* 3d. `litenpu_runner_run_batch_bo` (16 frames: DO+DO, DO+HV, HV+DO, HV+HV) */
    {
        /* DO + DO */
        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison batch_do_out");
        litenpu_runner_reset_io_copy_stats(runner);
        spy_reset();
        rc = litenpu_runner_run_batch_bo(runner, batch_do_in, 128u, batch_do_out, 128u,
                                         16u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "run_batch_bo DO+DO 16 frames");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "run_batch_bo DO+DO 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &io_stats), LITENPU_OK, "io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "batch_bo 0 input copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "batch_bo 0 output copies");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 16ULL, "batch_bo 16 direct in");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 16ULL, "batch_bo 16 direct out");
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 16u * 128u),
                     LITENPU_OK, "bo_read 16 batch frames");
        CHECK(memcmp(readback, exp_all, 16u * 128u) == 0,
              "run_batch_bo DO+DO 16 frames 0-ULP");
        CHECK_EQ_U64(batch_do_in->pin_count, 0ULL, "batch_do_in pin_count == 0");
        CHECK_EQ_U64(batch_do_out->pin_count, 0ULL, "batch_do_out pin_count == 0");

        /* Mixed DO in + HV out */
        memset(litenpu_bo_host_ptr(batch_hv_out), 0x42, 16u * 128u);
        spy_reset();
        rc = litenpu_runner_run_batch_bo(runner, batch_do_in, 128u, batch_hv_out, 128u,
                                         16u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "run_batch_bo DO+HV 16 frames");
        CHECK_EQ_U64(spy_count_bo_syncs(batch_do_in, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "batch_bo DO-in 0 syncs");
        CHECK(spy_count_bo_syncs(batch_hv_out, LITENPU_SYNC_FROM_DEV) >= 16u,
              "batch_bo HV-out preserves 16 FROM_DEV syncs");
        CHECK(memcmp(litenpu_bo_host_ptr(batch_hv_out), exp_all, 16u * 128u) == 0,
              "run_batch_bo DO+HV 16 frames 0-ULP");

        /* Mixed HV in + DO out */
        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison");
        spy_reset();
        rc = litenpu_runner_run_batch_bo(runner, batch_hv_in, 128u, batch_do_out, 128u,
                                         16u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "run_batch_bo HV+DO 16 frames");
        CHECK(spy_count_bo_syncs(batch_hv_in, LITENPU_SYNC_TO_DEV) >= 16u,
              "batch_bo HV-in preserves 16 TO_DEV syncs");
        CHECK_EQ_U64(spy_count_bo_syncs(batch_do_out, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "batch_bo DO-out 0 syncs");
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 16u * 128u),
                     LITENPU_OK, "bo_read");
        CHECK(memcmp(readback, exp_all, 16u * 128u) == 0,
              "run_batch_bo HV+DO 16 frames 0-ULP");

        /* Negative check: HOST_VISIBLE + HOST_VISIBLE batch_bo right after DO+DO
         * STILL emits exact TO_DEV & FROM_DEV syncs on both BOs */
        memset(litenpu_bo_host_ptr(batch_hv_out), 0x19, 16u * 128u);
        spy_reset();
        rc = litenpu_runner_run_batch_bo(runner, batch_hv_in, 128u, batch_hv_out, 128u,
                                         16u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "run_batch_bo HV+HV 16 frames");
        CHECK(spy_count_bo_syncs(batch_hv_in, LITENPU_SYNC_TO_DEV) >= 16u,
              "batch_bo HV+HV preserves 16 TO_DEV syncs");
        CHECK(spy_count_bo_syncs(batch_hv_out, LITENPU_SYNC_FROM_DEV) >= 16u,
              "batch_bo HV+HV preserves 16 FROM_DEV syncs");
        CHECK(memcmp(litenpu_bo_host_ptr(batch_hv_out), exp_all, 16u * 128u) == 0,
              "run_batch_bo HV+HV 16 frames 0-ULP");
    }

    /* 3e. `litenpu_session_run_batch` & `litenpu_context_run_batch` (16 items) */
    {
        litenpu_tensor_view_t in_views[16];
        litenpu_tensor_view_t out_views[16];
        litenpu_batch_item_t  items[16];
        for (f = 0u; f < 16u; ++f) {
            init_raw_bo_view(&in_views[f], batch_do_in, (uint64_t)f * 128ULL, &in_info);
            init_raw_bo_view(&out_views[f], batch_do_out, (uint64_t)f * 128ULL, &out_info);
            items[f].inputs  = &in_views[f];
            items[f].num_in  = 1u;
            items[f].outputs = &out_views[f];
            items[f].num_out = 1u;
        }

        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison");
        spy_reset();
        rc = litenpu_session_run_batch(sess, items, 16u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "session_run_batch 16 DEVICE_ONLY items");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "session_run_batch 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 16u * 128u),
                     LITENPU_OK, "bo_read");
        CHECK(memcmp(readback, exp_all, 16u * 128u) == 0,
              "session_run_batch 16 items 0-ULP");

        CHECK_EQ_INT(litenpu_bo_write(dev, batch_do_out, 0ULL, poison, 16u * 128u),
                     LITENPU_OK, "poison");
        spy_reset();
        rc = litenpu_context_run_batch(ctx, items, 16u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "context_run_batch 16 DEVICE_ONLY items");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "context_run_batch 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_bo_read(dev, batch_do_out, 0ULL, readback, 16u * 128u),
                     LITENPU_OK, "bo_read");
        CHECK(memcmp(readback, exp_all, 16u * 128u) == 0,
              "context_run_batch 16 items 0-ULP");
    }

    CHECK_EQ_INT(litenpu_bo_free(dev, batch_hv_out), LITENPU_OK, "free batch_hv_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, batch_hv_in), LITENPU_OK, "free batch_hv_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, batch_do_out), LITENPU_OK, "free batch_do_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, batch_do_in), LITENPU_OK, "free batch_do_in");
    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);

    /* 3f. Single-slot static-profile device (`host_alloc == NULL`): exercises
     *     `runner_prepare_async_single` / `runner_async_complete` and the
     *     serial `else` branch of `litenpu_runner_run_batch_bo`! */
    {
        litenpu_device_t *sdev = NULL;
        litenpu_model_t  *smodel = NULL;
        litenpu_runner_t *srunner = NULL;
        litenpu_bo_t     *s_in = NULL, *s_out = NULL;
        litenpu_runner_async_t sreq;

        CHECK(open_spy_device(true, 0x1Fu, false, &sdev) == 0, "open static spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(sdev, pkg, pkg_len, NULL, &smodel),
                     LITENPU_OK, "load static model");
        CHECK_EQ_INT(litenpu_runner_create_from_model(sdev, smodel, NULL, &srunner),
                     LITENPU_OK, "create static runner");
        CHECK(alloc_device_only_checked(sdev, LITENPU_BO_INPUT, 4u * 128u, &s_in) == 0, "alloc s_in");
        CHECK(alloc_device_only_checked(sdev, LITENPU_BO_OUTPUT, 4u * 128u, &s_out) == 0, "alloc s_out");
        CHECK_EQ_INT(litenpu_bo_write(sdev, s_in, 0ULL, in_all, 4u * 128u), LITENPU_OK, "write s_in");
        CHECK_EQ_INT(litenpu_bo_write(sdev, s_out, 0ULL, poison, 4u * 128u), LITENPU_OK, "poison s_out");

        /* Single-slot async submit + wait */
        {
            litenpu_bo_t *sub_in = NULL, *sub_out = NULL;
            litenpu_runner_in_t rin;
            litenpu_runner_out_t rout;
            CHECK_EQ_INT(litenpu_bo_subview(sdev, s_in, 0ULL, 128u, &sub_in), LITENPU_OK, "sub_in");
            CHECK_EQ_INT(litenpu_bo_subview(sdev, s_out, 0ULL, 128u, &sub_out), LITENPU_OK, "sub_out");
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = sub_in;
            rin.byte_size = 128u;
            rout.bo_opt = sub_out;
            rout.byte_size = 128u;
            litenpu_runner_reset_io_copy_stats(srunner);
            spy_reset();
            rc = litenpu_runner_submit_async(srunner, 0u, &rin, 1u, &rout, 1u, 0u, &sreq);
            CHECK_EQ_INT(rc, LITENPU_OK, "static single-slot submit_async DEVICE_ONLY");
            rc = litenpu_runner_wait_async(srunner, &sreq, &stats);
            CHECK_EQ_INT(rc, LITENPU_OK, "static single-slot wait_async DEVICE_ONLY");
            CHECK_EQ_U64(spy_count_non_ring_syncs(sdev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                         0ULL, "static single-slot async 0 non-ring mem_sync64");
            CHECK_EQ_INT(litenpu_bo_read(sdev, sub_out, 0ULL, readback, 128u), LITENPU_OK, "read");
            CHECK(memcmp(readback, exp_all, 128u) == 0, "static single-slot async 0-ULP");
            CHECK_EQ_INT(litenpu_bo_free(sdev, sub_out), LITENPU_OK, "free sub_out");
            CHECK_EQ_INT(litenpu_bo_free(sdev, sub_in), LITENPU_OK, "free sub_in");
        }

        /* Single-slot serial batch_bo */
        CHECK_EQ_INT(litenpu_bo_write(sdev, s_out, 0ULL, poison, 4u * 128u), LITENPU_OK, "poison");
        litenpu_runner_reset_io_copy_stats(srunner);
        spy_reset();
        rc = litenpu_runner_run_batch_bo(srunner, s_in, 128u, s_out, 128u, 4u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "static serial run_batch_bo DEVICE_ONLY 4 frames");
        CHECK_EQ_U64(spy_count_non_ring_syncs(sdev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "static serial batch_bo 0 non-ring mem_sync64");
        CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(srunner, &io_stats), LITENPU_OK, "io_stats");
        CHECK_EQ_U64(io_stats.input_copy_pass_count, 0ULL, "static serial 0 input copies");
        CHECK_EQ_U64(io_stats.output_copy_pass_count, 0ULL, "static serial 0 output copies");
        CHECK_EQ_U64(io_stats.direct_input_binding_count, 4ULL, "static serial 4 direct in");
        CHECK_EQ_U64(io_stats.direct_output_binding_count, 4ULL, "static serial 4 direct out");
        CHECK_EQ_INT(litenpu_bo_read(sdev, s_out, 0ULL, readback, 4u * 128u), LITENPU_OK, "read");
        CHECK(memcmp(readback, exp_all, 4u * 128u) == 0, "static serial batch_bo 4 frames 0-ULP");

        CHECK_EQ_INT(litenpu_bo_free(sdev, s_out), LITENPU_OK, "free s_out");
        CHECK_EQ_INT(litenpu_bo_free(sdev, s_in), LITENPU_OK, "free s_in");
        litenpu_runner_destroy(srunner);
        litenpu_model_destroy(smodel);
        litenpu_close(sdev);
    }

    free(pkg);
    free(in_all);
    free(exp_all);
    return 0;
}

/* ============================================================================
 * Mode 4: Negative Rejection Matrix (All Ineligible Cases -> Deterministic
 *         UNSUPPORTED_OP / INVALID_ARG / ALIGNMENT, 0 HW Jobs, 0 BO Syncs)
 * ============================================================================ */
static int test_negative_rejection_matrix(
    const char *direct_pkg_path,
    const char *unaligned_pkg_path,
    const char *conv_pkg_path,
    const char *hybrid_pkg_path,
    const char *state_pkg_path)
{
    size_t d_len = 0u, u_len = 0u, c_len = 0u, h_len = 0u, s_len = 0u;
    uint8_t *d_pkg = read_file_all(direct_pkg_path, &d_len);
    uint8_t *u_pkg = read_file_all(unaligned_pkg_path, &u_len);
    uint8_t *c_pkg = read_file_all(conv_pkg_path, &c_len);
    uint8_t *h_pkg = read_file_all(hybrid_pkg_path, &h_len);
    uint8_t *s_pkg = read_file_all(state_pkg_path, &s_len);
    litenpu_device_t *dev = NULL;
    litenpu_run_stats_t stats;
    litenpu_async_handle_t ah;
    int rc;

    CHECK(d_pkg != NULL && u_pkg != NULL && c_pkg != NULL &&
          h_pkg != NULL && s_pkg != NULL, "read negative fixture pkgs");

    /* --- 4a. Direct GEMM negative view/stride/layout/quant/overlap/DMABUF/FORCE_CPU --- */
    {
        litenpu_model_t   *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_runner_t  *runner = NULL;
        litenpu_io_info_t  in_info, out_info;
        litenpu_bo_t      *do_in = NULL, *do_out = NULL, *do_big = NULL;
        litenpu_bo_t      *hv_in = NULL, *hv_out = NULL;
        uint64_t           jobs0;

        CHECK(open_spy_device(true, 0x1Fu, true, &dev) == 0, "open spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, d_pkg, d_len, NULL, &model),
                     LITENPU_OK, "load direct model");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                     LITENPU_OK, "create runner");

        CHECK(alloc_device_only_checked(dev, LITENPU_BO_INPUT, 512u, &do_in) == 0, "alloc do_in");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_OUTPUT, 512u, &do_out) == 0, "alloc do_out");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_ARENA, 1024u, &do_big) == 0, "alloc do_big");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 512u, &hv_in), LITENPU_OK, "hv_in");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 512u, &hv_out), LITENPU_OK, "hv_out");

        /* Warm shape cache with HOST_VISIBLE FP32 view first */
        {
            litenpu_tensor_view_t vin_f32, vout_raw;
            memset(litenpu_bo_host_ptr(hv_in), 0, 512u);
            litenpu_tensor_view_init(&vin_f32);
            vin_f32.bo    = hv_in;
            vin_f32.dtype = (uint8_t)LITENPU_DTYPE_FP32;
            vin_f32.ndim  = in_info.ndim;
            vin_f32.shape[0] = (int64_t)in_info.shape[0];
            vin_f32.shape[1] = (int64_t)in_info.shape[1];
            vin_f32.shape[2] = (int64_t)in_info.shape[2];
            init_raw_bo_view(&vout_raw, hv_out, 0ULL, &out_info);
            rc = litenpu_session_run(sess, &vin_f32, 1u, &vout_raw, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_OK, "warm shape cache with HV FP32");
        }

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        /* Non-RAW view layout: NHWC, LOGICAL -> UNSUPPORTED_OP */
        {
            litenpu_tensor_view_t vin, vout;
            init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);

            vin.layout = (uint8_t)LITENPU_IO_LAYOUT_NHWC;
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "DEVICE_ONLY NHWC layout rejected");

            vin.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "DEVICE_ONLY LOGICAL layout rejected");

            vin.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
            vout.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
            rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "DEVICE_ONLY output LOGICAL layout rejected");
        }

        /* Non-contiguous / strided DEVICE_ONLY -> UNSUPPORTED_OP */
        {
            litenpu_tensor_view_t vin, vout;
            init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
            vin.byte_strides[2] = 2;
            vin.byte_strides[1] = 32;
            vin.byte_strides[0] = 256;
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "strided DEVICE_ONLY rejected");
        }

        /* Misaligned bo_offset -> ALIGNMENT */
        {
            litenpu_tensor_view_t vin, vout;
            init_raw_bo_view(&vin, do_in, 32ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_ALIGNMENT, "misaligned bo_offset rejected");
        }

        /* Misaligned batch_bo frame_stride -> UNSUPPORTED_OP */
        {
            rc = litenpu_runner_run_batch_bo(runner, do_big, 132u, do_out, 128u, 2u, 0u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "misaligned batch_bo stride rejected");
        }

        /* view.data != NULL with DEVICE_ONLY -> INVALID_ARG */
        {
            uint8_t dummy[128];
            litenpu_tensor_view_t vin, vout;
            memset(dummy, 0, sizeof(dummy));
            init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
            vin.data = dummy;
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "DEVICE_ONLY with data!=NULL rejected");
        }

        /* FP32 quant/dequant with DEVICE_ONLY (even after warm HV FP32 cache!) -> UNSUPPORTED_OP */
        {
            litenpu_tensor_view_t vin, vout;
            init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
            vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "DEVICE_ONLY FP32 quant rejected");

            vin.dtype = in_info.dtype;
            vout.dtype = (uint8_t)LITENPU_DTYPE_FP32;
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "DEVICE_ONLY FP32 dequant rejected");
        }

        /* Overlapping DEVICE_ONLY in/out (sync, async, runner, batch_bo) -> UNSUPPORTED_OP */
        {
            litenpu_tensor_view_t vin, vout;
            litenpu_runner_in_t rin;
            litenpu_runner_out_t rout;
            init_raw_bo_view(&vin, do_big, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_big, 64ULL, &out_info); /* [0..128) overlaps [64..192) */
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "overlap sync rejected");

            rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "overlap async rejected");

            rc = litenpu_context_run_async(ctx, &vin, 1u, &vout, 1u, &ah);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "overlap context async rejected");

            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = do_big;
            rin.byte_size = 128u;
            rout.bo_opt = do_big;
            rout.byte_size = 128u;
            rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "overlap runner rejected");

            rc = litenpu_runner_run_batch_bo(runner, do_big, 128u, do_big, 128u, 2u, 0u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "overlap batch_bo rejected");
        }

        /* Synthetic IMPORTED_DMABUF -> UNSUPPORTED_OP */
        {
            litenpu_bo_t dmabuf_bo;
            litenpu_tensor_view_t vin, vout;
            litenpu_runner_in_t rin;
            litenpu_runner_out_t rout;
            dmabuf_bo = *do_in;
            dmabuf_bo.memory_kind = (uint8_t)LITENPU_MEM_KIND_IMPORTED_DMABUF;
            dmabuf_bo.is_imported = 1u;
            init_raw_bo_view(&vin, &dmabuf_bo, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "IMPORTED_DMABUF session rejected");

            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt = &dmabuf_bo;
            rin.byte_size = 128u;
            rout.bo_opt = do_out;
            rout.byte_size = 128u;
            rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "IMPORTED_DMABUF runner rejected");

            rc = litenpu_runner_run_batch_bo(runner, &dmabuf_bo, 128u, do_out, 128u, 1u, 0u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "IMPORTED_DMABUF batch_bo rejected");
        }

        /* FORCE_CPU session + async + runner -> UNSUPPORTED_OP (immediate async reject!) */
        {
            litenpu_session_cfg_t scfg;
            litenpu_session_t    *fsess = NULL;
            litenpu_runner_cfg_t  rcfg;
            litenpu_runner_t     *frunner = NULL;
            litenpu_tensor_view_t vin, vout;

            litenpu_session_cfg_init_default(&scfg);
            scfg.override_runner_cfg = true;
            scfg.fallback_policy     = LITENPU_FALLBACK_FORCE_CPU;
            CHECK_EQ_INT(litenpu_session_create(model, &scfg, &fsess), LITENPU_OK, "create FORCE_CPU sess");

            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
            CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, &rcfg, &frunner),
                         LITENPU_OK, "create FORCE_CPU runner");

            init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
            init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
            rc = litenpu_session_run(fsess, &vin, 1u, &vout, 1u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU sync rejected");
            rc = litenpu_session_run_async(fsess, &vin, 1u, &vout, 1u, &ah);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU async immediately rejected");
            rc = litenpu_runner_run_batch_bo(frunner, do_in, 128u, do_out, 128u, 2u, 0u, &stats);
            CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU batch_bo rejected");

            litenpu_runner_destroy(frunner);
            litenpu_session_destroy(fsess);
        }

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs submitted across direct_gemm negatives");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs across direct_gemm negatives");
        CHECK_EQ_U64(do_in->pin_count, 0ULL, "do_in pin_count == 0");
        CHECK_EQ_U64(do_out->pin_count, 0ULL, "do_out pin_count == 0");
        CHECK_EQ_U64(do_big->pin_count, 0ULL, "do_big pin_count == 0");

        CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_big), LITENPU_OK, "free do_big");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_out), LITENPU_OK, "free do_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_in), LITENPU_OK, "free do_in");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* --- 4b. Padded-row output (`unaligned_head`) with DEVICE_ONLY -> UNSUPPORTED_OP --- */
    {
        litenpu_model_t   *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_runner_t  *runner = NULL;
        litenpu_io_info_t  in_info, out_info;
        litenpu_bo_t      *do_in = NULL, *do_out = NULL;
        litenpu_tensor_view_t vin, vout;
        uint64_t jobs0;

        CHECK(open_spy_device(true, 0x1Fu, true, &dev) == 0, "open spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, u_pkg, u_len, NULL, &model),
                     LITENPU_OK, "load unaligned_head");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                     LITENPU_OK, "create runner");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_INPUT, 256u, &do_in) == 0, "alloc do_in");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_OUTPUT, 256u, &do_out) == 0, "alloc do_out");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();
        init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "padded-row output sync rejected");
        rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "padded-row output async rejected");
        rc = litenpu_runner_run_batch_bo(runner, do_in, 64u, do_out, 64u, 2u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "padded-row output batch_bo rejected");
        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on unaligned_head");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on unaligned_head");

        CHECK_EQ_INT(litenpu_bo_free(dev, do_out), LITENPU_OK, "free do_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_in), LITENPU_OK, "free do_in");
        litenpu_runner_destroy(runner);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* --- 4c. Layout transform + CH_PAD_NHWC prepack (`conv_nchw_prepack`) -> UNSUPPORTED_OP --- */
    {
        litenpu_model_t   *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_runner_t  *runner = NULL;
        litenpu_io_info_t  in_info, out_info;
        litenpu_bo_t      *do_in = NULL, *do_out = NULL;
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        uint32_t storage_b = 0u;
        uint64_t jobs0;

        CHECK(open_spy_device(true, 0x1Fu, true, &dev) == 0, "open spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, c_pkg, c_len, NULL, &model),
                     LITENPU_OK, "load conv_nchw_prepack");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK(litenpu_io_requires_prepack(&in_info), "conv input requires prepack");
        CHECK_EQ_INT(litenpu_io_storage_bytes(&in_info, &storage_b), 0, "storage_bytes");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                     LITENPU_OK, "create runner");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_INPUT, 512u, &do_in) == 0, "alloc do_in");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_OUTPUT, 512u, &do_out) == 0, "alloc do_out");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        /* Session logical view on prepack model */
        init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_out, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "prepack session rejected");

        /* Session NCHW layout transform */
        vin.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "NCHW layout transform rejected");

        /* Runner direct with logical or storage_b prepack bytes */
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = do_in;
        rin.byte_size = in_info.byte_size;
        rout.bo_opt = do_out;
        rout.byte_size = out_info.byte_size;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "prepack runner logical rejected");

        rin.byte_size = storage_b;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "prepack runner storage rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on conv_nchw_prepack");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on conv_nchw_prepack");

        CHECK_EQ_INT(litenpu_bo_free(dev, do_out), LITENPU_OK, "free do_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_in), LITENPU_OK, "free do_in");
        litenpu_runner_destroy(runner);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* --- 4d. Hybrid CPU fallback (`cpu_fallback_hybrid`) -> UNSUPPORTED_OP (sync + async + batch_bo) --- */
    {
        litenpu_model_t   *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_runner_t  *runner = NULL;
        litenpu_io_info_t  in_info, out_info;
        litenpu_bo_t      *do_in = NULL, *do_out = NULL;
        litenpu_tensor_view_t vin, vout;
        uint64_t jobs0;

        /* Feature mask = CNN (0x03) matches hybrid fixture */
        CHECK(open_spy_device(true, 0x03u, true, &dev) == 0, "open CNN spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, h_pkg, h_len, NULL, &model),
                     LITENPU_OK, "load cpu_fallback_hybrid");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                     LITENPU_OK, "create runner");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_INPUT, 256u, &do_in) == 0, "alloc do_in");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_OUTPUT, 256u, &do_out) == 0, "alloc do_out");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();
        init_raw_bo_view(&vin, do_in, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_out, 0ULL, &out_info);

        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "CPU fallback sync rejected");
        rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "CPU fallback session async immediately rejected");
        rc = litenpu_context_run_async(ctx, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "CPU fallback context async immediately rejected");
        rc = litenpu_runner_run_batch_bo(runner, do_in, 64u, do_out, 64u, 2u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "CPU fallback batch_bo rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on cpu_fallback_hybrid");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on cpu_fallback_hybrid");

        CHECK_EQ_INT(litenpu_bo_free(dev, do_out), LITENPU_OK, "free do_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, do_in), LITENPU_OK, "free do_in");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* --- 4e. `STATE_INOUT` (`state_inout_gemm`) with DEVICE_ONLY -> UNSUPPORTED_OP --- */
    {
        litenpu_model_t   *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_runner_t  *runner = NULL;
        litenpu_io_info_t  in0, in1, out0, out1;
        litenpu_bo_t      *hv_in = NULL, *hv_out = NULL, *do_state = NULL;
        litenpu_tensor_view_t vins[2], vouts[2];
        litenpu_runner_in_t rins[2];
        litenpu_runner_out_t routs[2];
        const char *err_msg = NULL;
        uint64_t jobs0;

        CHECK(open_spy_device(true, 0x1Fu, true, &dev) == 0, "open spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, s_pkg, s_len, NULL, &model),
                     LITENPU_OK, "load state_inout_gemm");
        CHECK_EQ_U64(litenpu_model_num_inputs(model), 2ULL, "state model 2 inputs");
        CHECK_EQ_U64(litenpu_model_num_outputs(model), 2ULL, "state model 2 outputs");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in0), LITENPU_OK, "in0");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 1u, &in1), LITENPU_OK, "in1");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out0), LITENPU_OK, "out0");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 1u, &out1), LITENPU_OK, "out1");
        CHECK_EQ_INT(in1.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "in1 is STATE_INOUT");
        CHECK_EQ_INT(out1.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "out1 is STATE_INOUT");

        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                     LITENPU_OK, "create runner");

        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 128u, &hv_in), LITENPU_OK, "hv_in");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 128u, &hv_out), LITENPU_OK, "hv_out");
        CHECK(alloc_device_only_checked(dev, LITENPU_BO_ARENA, 128u, &do_state) == 0, "alloc do_state");

        uint8_t host_in0[128];
        uint8_t host_out0[128];
        uint8_t host_state[128];
        memset(host_in0, 0, sizeof(host_in0));
        memset(host_out0, 0, sizeof(host_out0));
        memset(host_state, 0, sizeof(host_state));

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        /* Pass IO 0 via host data so IO 1 (STATE_INOUT) reaches DEVICE_ONLY rejection directly */
        init_raw_bo_view(&vins[0], NULL, 0ULL, &in0);
        vins[0].data = host_in0;
        init_raw_bo_view(&vins[1], do_state, 0ULL, &in1);
        init_raw_bo_view(&vouts[0], NULL, 0ULL, &out0);
        vouts[0].data = host_out0;
        init_raw_bo_view(&vouts[1], NULL, 0ULL, &out1);
        vouts[1].data = host_state;

        rc = litenpu_session_validate_io_view(&in1, &vins[1], &err_msg);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT validate_io_view rejected");
        rc = litenpu_context_bind_io(ctx, in1.name, &vins[1]);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT context_bind_io rejected");
        rc = litenpu_session_run(sess, vins, 2u, vouts, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT in session_run rejected");
        rc = litenpu_session_run_async(sess, vins, 2u, vouts, 2u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT in session_run_async rejected");
        rc = litenpu_context_run(ctx, vins, 2u, vouts, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT in context_run rejected");

        /* Also test DEVICE_ONLY bound to STATE_INOUT output */
        init_raw_bo_view(&vins[1], NULL, 0ULL, &in1);
        vins[1].data = host_state;
        init_raw_bo_view(&vouts[1], do_state, 0ULL, &out1);
        rc = litenpu_session_run(sess, vins, 2u, vouts, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT out session_run rejected");
        rc = litenpu_session_run_async(sess, vins, 2u, vouts, 2u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT out session_run_async rejected");
        rc = litenpu_context_run(ctx, vins, 2u, vouts, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT out context_run rejected");

        memset(rins, 0, sizeof(rins));
        memset(routs, 0, sizeof(routs));
        rins[0].bo_opt = hv_in;     rins[0].byte_size = in0.byte_size;
        rins[1].bo_opt = do_state;  rins[1].byte_size = in1.byte_size;
        routs[0].bo_opt = hv_out;   routs[0].byte_size = out0.byte_size;
        routs[1].data   = host_state; routs[1].byte_size = out1.byte_size;
        rc = litenpu_runner_run_multi(runner, rins, 2u, routs, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT in runner_run_multi rejected");

        rins[1].bo_opt  = NULL;     rins[1].data = host_state;
        routs[1].bo_opt = do_state; routs[1].data = NULL;
        rc = litenpu_runner_run_multi(runner, rins, 2u, routs, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "STATE_INOUT out runner_run_multi rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on STATE_INOUT");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on STATE_INOUT");
        CHECK_EQ_U64(do_state->pin_count, 0ULL, "do_state pin_count == 0");

        CHECK_EQ_INT(litenpu_bo_free(dev, do_state), LITENPU_OK, "free do_state");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    free(d_pkg);
    free(u_pkg);
    free(c_pkg);
    free(h_pkg);
    free(s_pkg);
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
    if (strcmp(argv[1], "sync_shared") == 0) {
        CHECK(argc == 5, "sync_shared needs pkg in exp");
        return test_positive_sync_direct_io(argv[2], argv[3], argv[4], false);
    }
    if (strcmp(argv[1], "sync_discrete") == 0) {
        CHECK(argc == 5, "sync_discrete needs pkg in exp");
        return test_positive_sync_direct_io(argv[2], argv[3], argv[4], true);
    }
    if (strcmp(argv[1], "subview") == 0) {
        CHECK(argc == 5, "subview needs pkg in exp");
        return test_subview_direct_io(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "async_batch") == 0) {
        CHECK(argc == 5, "async_batch needs pkg in exp");
        return test_async_and_batch_matrix(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "negative") == 0) {
        CHECK(argc == 7, "negative needs 5 pkgs");
        return test_negative_rejection_matrix(argv[2], argv[3], argv[4], argv[5], argv[6]);
    }
    fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 2;
}
"""


def _build_harness(work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = work_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    env = get_tool_env()
    cc = _find_cc(path=env.get("PATH"))

    harness_c = work_dir / "test_d1_7_harness.c"
    harness_c.write_text(_HARNESS_C, encoding="utf-8")

    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")

    all_srcs = list(common_srcs) + list(mock_srcs) + [harness_c]
    inc_flags = [
        f"-I{get_driver_include_dir()}",
        f"-I{get_driver_internal_include_dir()}",
        f"-I{get_driver_common_dir()}",
        f"-I{_REPO_ROOT / 'software' / 'include'}",
    ]
    base_flags = [
        cc,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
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
                f"C99 compile failed ({src}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        list(pool.map(_compile_one, compile_jobs))

    exe = work_dir / "test_d1_7_harness"
    link_cmd = [cc, "-O2"] + [str(o) for o in objs] + ["-lm", "-lpthread", "-o", str(exe)]
    proc = subprocess.run(link_cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Link failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return exe


class TestD17DeviceOnlyDirectIO(unittest.TestCase):
    """Stage 1 WP D1.7 + L1.2b: DEVICE_ONLY direct-IO fastpath & negative matrix."""

    _fixtures: dict[str, _CompiledFixture]
    _exe: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._fixtures = _compile_fixtures(_WORK_ROOT / "fixtures")
        cls._exe = _build_harness(_WORK_ROOT)

    def _run_mode(self, *args: str) -> None:
        env = get_tool_env()
        proc = subprocess.run(
            [str(self._exe), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            self.fail(
                f"Harness mode {args[0]!r} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    def test_01_positive_sync_direct_io_shared(self) -> None:
        fx = self._fixtures["direct_gemm"]
        self._run_mode("sync_shared", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))

    def test_02_positive_sync_direct_io_discrete(self) -> None:
        fx = self._fixtures["direct_gemm"]
        self._run_mode("sync_discrete", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))

    def test_03_positive_aligned_subview_direct_io(self) -> None:
        fx = self._fixtures["direct_gemm"]
        self._run_mode("subview", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))

    def test_04_positive_async_and_batch_matrix_16_steps(self) -> None:
        fx = self._fixtures["direct_gemm"]
        self._run_mode("async_batch", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))

    def test_05_negative_rejection_matrix_and_host_visible_sync_preservation(self) -> None:
        self._run_mode(
            "negative",
            str(self._fixtures["direct_gemm"].pkg),
            str(self._fixtures["unaligned_head"].pkg),
            str(self._fixtures["conv_nchw_prepack"].pkg),
            str(self._fixtures["cpu_fallback_hybrid"].pkg),
            str(self._fixtures["state_inout_gemm"].pkg),
        )


if __name__ == "__main__":
    unittest.main()
