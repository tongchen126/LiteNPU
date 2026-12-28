#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 5 B-03 explicit runtime pool/allocator policy verification.

Verifies the runtime metadata pool contract introduced for B-03:

* source/static object audit confirms business modules
  (`litenpu_bo.c`, `litenpu_context.c`, `litenpu_exec_core.c`,
  `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
  `litenpu_exec_error.c`, `litenpu_model.c`, `litenpu_runner.c`,
  `litenpu_runner_io.c`, `litenpu_runner_templates.c`,
  `litenpu_runner_kg.c`, `litenpu_runner_async.c`,
  `litenpu_runner_rows.c`, `litenpu_session.c`) contain no hidden
  `g_static_*`/pool-spin/`g_backend_registry`/`inited` mutable globals and
  expose zero mutable global symbols in freestanding objects; default backing
  storage is owned only by `litenpu_pool.c`;
* an explicit `litenpu_pool_policy_t`/`litenpu_pool_ops_t` pool supports
  deterministic claim/release/usage and rejects malformed policies;
* a custom caller-configured pool injected through
  `litenpu_open_uri_pool()` backs device/BO/job/model/context/session/runner
  objects through the full open -> load model -> create context -> destroy
  lifecycle, with release returning all slots/usage to zero;
* the `LITENPU_PROFILE_BAREMETAL=1` default profile keeps the device + BO +
  job-slot static budget within 16 KiB and preserves documented capacities;
* workspace lifecycle recovery/grow/reinit under the explicit custom pool preserves
  BO/device accounting and claims no additional pool slots;
* P6.S2 runner scratch layout helper records explicit region offsets/capacities,
  absolute alignment, worst-case static-profile budget (32/32/16/4 <= 22,528 B), keeps
  the full 4-slot async capacity on valid static models, and rejects undersized static
  arenas explicitly instead of silently shrinking capacity.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_B03", "pool_test"))
_PKG_PATH = _WORK_DIR / "pool_fixture_pkg.bin"

_BUSINESS_TU_STEMS = (
    "litenpu_bo",
    "litenpu_context",
    "litenpu_exec_core",
    "litenpu_exec_io",
    "litenpu_exec_shape_cache",
    "litenpu_exec_async",
    "litenpu_exec_error",
    "litenpu_model",
    "litenpu_runner",
    "litenpu_runner_io",
    "litenpu_runner_templates",
    "litenpu_runner_kg",
    "litenpu_runner_async",
    "litenpu_runner_rows",
    "litenpu_session",
)
_POOL_OWNER_TU_STEMS = (
    "litenpu_bo",
    "litenpu_exec_core",
    "litenpu_model",
    "litenpu_runner",
)


def _business_tu_files() -> list[str]:
    return [stem + ".c" for stem in _BUSINESS_TU_STEMS]
_FORBIDDEN_BUSINESS_TOKENS = (
    "g_static_",
    "g_pool_spin",
    "g_ctx_pool_spin",
    "g_runner_pool_spin",
    "g_sess_pool_spin",
    "g_backend_registry",
    "static uint32_t inited",
)


def _find_cc() -> str:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise AssertionError("host C compiler unavailable (no silent skip)")
        return cc
    if shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv[0]


def _find_nm() -> str:
    nm = shutil.which("nm")
    if not nm:
        raise AssertionError("nm tool unavailable (required for static global audit)")
    return nm


def _build_minimal_package() -> bytes:
    """Compile a deterministic tiny INT8 QDQ GEMM v6 package for pool lifecycle test."""
    rng = np.random.default_rng(303)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr) -> str:
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        s = const(f"{tag}_s", np.float32(scale))
        z = const(f"{tag}_z", np.asarray(zp, dtype=np.int8))
        q = f"{tag}_q"
        dq = f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, s, z], [q], name=f"{tag}_ql"))
        nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [dq], name=f"{tag}_dql"))
        return dq

    x = qdq("X", "in", 0.03, -6)
    h = qdq(x, "h", 0.04, 0)
    w_fp = (rng.standard_normal((16, 8)) * 0.16).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
    w_zp = np.zeros((8,), dtype=np.int8)
    w_q = np.clip(np.rint(w_fp / w_sc[None, :]) + w_zp[None, :], -127, 127).astype(np.int8)
    wqn = const("Wq", np.ascontiguousarray(w_q.T))
    wsn = const("Ws", w_sc)
    wzn = const("Wz", w_zp)
    b_i32 = rng.integers(-60, 61, size=(8,), dtype=np.int32)
    bsn = (np.float64(0.035) * np.asarray(w_sc, dtype=np.float64)).astype(np.float32)
    bq = const("Bq", b_i32)
    bs = const("Bs", bsn)
    bz = const("Bz", np.zeros((8,), dtype=np.int32))
    nodes.append(
        helper.make_node("DequantizeLinear", [wqn, wsn, wzn], ["W_dq"], axis=0, name="W_dql")
    )
    nodes.append(
        helper.make_node("DequantizeLinear", [bq, bs, bz], ["B_dq"], axis=0, name="B_dql")
    )
    nodes.append(helper.make_node("Gemm", [h, "W_dq", "B_dq"], ["Y_raw"], transB=1, name="fc"))
    nodes.append(helper.make_node("Relu", ["Y_raw"], ["Y_relu"], name="relu"))
    y = qdq("Y_relu", "out", 0.045, -128)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="out_id"))
    graph = helper.make_graph(
        nodes,
        "pool_min_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
    return pb.compile_onnx_to_v6_package(model, hw_config=cfg).pkg_bytes


def _write_pkg_fixture() -> Path:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    if not _PKG_PATH.is_file():
        _PKG_PATH.write_bytes(_build_minimal_package())
    return _PKG_PATH


def _compile_jobs(
    cc: str,
    jobs: list[tuple[Path, Path, list[str]]],
    env: dict[str, str],
) -> list[tuple[Path, subprocess.CompletedProcess[str]]]:
    results: list[tuple[Path, subprocess.CompletedProcess[str]]] = []
    for src, obj, flags in jobs:
        obj.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [cc, *flags, "-c", str(src), "-o", str(obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        results.append((obj, proc))
    return results


_STATIC_BUDGET_C = r"""
#include "litenpu_internal.h"
#include "litenpu_pool_impl.h"

#if defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ <= 4)
#define POOL_STATIC_BUDGET_BYTES 16384u
#else
#define POOL_STATIC_BUDGET_BYTES 18432u
#endif

LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_MAX_DEVICES == 1u, pool_bm_devices);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_BO_SLOTS == 64u, pool_bm_bo_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_JOB_SLOTS == 32u, pool_bm_job_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_QUEUE_CAP == 4u, pool_bm_def_queue);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_DESC_CAP == 0u, pool_bm_def_desc);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_MAX_SLOTS == 4u, pool_bm_runner_slots);
LITENPU_STATIC_ASSERT(LITENPU_CONTEXT_STATIC_CONTEXTS == 4u, pool_bm_contexts);
LITENPU_STATIC_ASSERT(LITENPU_SESSION_STATIC_MODELS == 2u, pool_bm_models);
LITENPU_STATIC_ASSERT(LITENPU_SESSION_STATIC_SESSIONS == 4u, pool_bm_sessions);
LITENPU_STATIC_ASSERT(LITENPU_SESSION_STATIC_DELEGATES == 1u, pool_bm_delegates);
LITENPU_STATIC_ASSERT(LITENPU_SESSION_STATIC_ASYNC_SLOTS == 2u, pool_bm_async);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_DESC_CAP == 512u, pool_bm_desc_cap);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_STREAM_CAP == 512u, pool_bm_stream_cap);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_SCRATCH_BYTES == 22528u, pool_bm_scratch);
LITENPU_STATIC_ASSERT(LITENPU_MODEL_TEMPLATE_SLOT_BYTES == 32768u, pool_bm_model_tpl);
LITENPU_STATIC_ASSERT(
    (size_t)LITENPU_DEFAULT_MAX_DEVICES * sizeof(struct litenpu_device) +
        (size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t) +
        (size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t) +
        (size_t)LITENPU_CONTEXT_STATIC_CONTEXTS * (size_t)LITENPU_POOL_CONTEXT_SLOT_BYTES +
        (size_t)LITENPU_SESSION_STATIC_SESSIONS * (size_t)LITENPU_POOL_SESSION_SLOT_BYTES +
        (size_t)LITENPU_SESSION_STATIC_MODELS * (size_t)LITENPU_POOL_MODEL_SLOT_BYTES +
        (size_t)LITENPU_SESSION_STATIC_MODELS * (size_t)LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES +
        (size_t)LITENPU_SESSION_STATIC_MODELS * (size_t)LITENPU_MODEL_TEMPLATE_SLOT_BYTES +
        (size_t)LITENPU_SESSION_STATIC_DELEGATES * (size_t)LITENPU_POOL_DELEGATE_SLOT_BYTES +
        (size_t)LITENPU_RUNNER_STATIC_MAX_SLOTS * (size_t)LITENPU_POOL_RUNNER_SLOT_BYTES +
        (size_t)LITENPU_RUNNER_STATIC_MAX_SLOTS * (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * (size_t)LP_HW_TILE_DESC_BYTES +
        (size_t)LITENPU_RUNNER_STATIC_MAX_SLOTS * (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * (size_t)LP_HW_TILE_DESC_BYTES +
        (size_t)LITENPU_RUNNER_STATIC_MAX_SLOTS * (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES +
        sizeof(litenpu_pool_t) /* mirrors production sizeof(litenpu_pool_default_state) */ <=
        LITENPU_POOL_STATIC_BUDGET_BYTES,
    pool_bm_backing_budget
);
LITENPU_STATIC_ASSERT(
    LITENPU_POOL_DEFAULT_BACKING_BYTES + sizeof(litenpu_pool_default_state) <=
        LITENPU_POOL_STATIC_BUDGET_BYTES,
    pool_bm_production_backing_budget_mirror
);
LITENPU_STATIC_ASSERT(
    sizeof(struct litenpu_device) +
        (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t) +
        (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t) <=
        POOL_STATIC_BUDGET_BYTES,
    pool_static_budget
);

int litenpu_pool_static_budget_anchor(void);
int litenpu_pool_static_budget_anchor(void)
{
    return (int)(sizeof(struct litenpu_device) +
                 (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t) +
                 (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t));
}
"""

_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_runner.h"
#include "litenpu_runner_internal.h"
#include "litenpu_session.h"
#include "litenpu_context.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

#define POOL_WORDS(bytes) ((((size_t)(bytes)) + 7u) / 8u)

/* Explicit caller-owned backing storage for a custom pool policy. */
static struct litenpu_device custom_devices[2];
static litenpu_bo_t custom_bo_pools[2][LITENPU_DEFAULT_BO_SLOTS];
static litenpu_sched_job_slot_t custom_job_pools[2][LITENPU_DEFAULT_JOB_SLOTS];
static uint64_t custom_contexts[2][POOL_WORDS(LITENPU_POOL_CONTEXT_SLOT_BYTES)];
static uint64_t custom_sessions[2][POOL_WORDS(LITENPU_POOL_SESSION_SLOT_BYTES)];
static uint64_t custom_models[2][POOL_WORDS(LITENPU_POOL_MODEL_SLOT_BYTES)];
static uint64_t custom_delegates[1][POOL_WORDS(LITENPU_POOL_DELEGATE_SLOT_BYTES)];
static uint64_t custom_runners[1][POOL_WORDS(LITENPU_POOL_RUNNER_SLOT_BYTES)];
static litenpu_hw_tile_desc_t custom_runner_descs[1][LITENPU_RUNNER_STATIC_DESC_CAP];
static litenpu_hw_tile_desc_t custom_runner_stream_descs[1][LITENPU_RUNNER_STATIC_STREAM_CAP];
static uint64_t custom_runner_scratch[1]
    [POOL_WORDS((size_t)LITENPU_RUNNER_STATIC_DESC_CAP * (size_t)LP_HW_TILE_DESC_BYTES)];

/* Custom ops callback probe storage. */
static uint64_t ops_backing[4][8];
static uint32_t ops_claim_calls = 0u;
static uint32_t ops_release_calls = 0u;

static int test_ops_claim(
    void                 *user_ctx,
    litenpu_pool_kind_t   kind,
    size_t                slot_bytes,
    void                **slot_ptr_out,
    int32_t              *slot_index_out)
{
    uint32_t idx;
    (void)user_ctx;
    if (kind != LITENPU_POOL_CONTEXT || slot_bytes > sizeof(ops_backing[0])) {
        return LITENPU_ERR_INVALID_ARG;
    }
    idx = ops_claim_calls;
    if (idx >= 4u) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    ++ops_claim_calls;
    *slot_ptr_out = (void *)&ops_backing[idx][0];
    *slot_index_out = (int32_t)idx;
    return LITENPU_OK;
}

static void test_ops_release(
    void                 *user_ctx,
    litenpu_pool_kind_t   kind,
    int32_t               slot_index)
{
    (void)user_ctx;
    if (kind == LITENPU_POOL_CONTEXT && slot_index >= 0 && slot_index < 4) {
        ++ops_release_calls;
    }
}

static const litenpu_pool_ops_t custom_ops = {
    test_ops_claim,
    test_ops_release
};

static int test_scratch_layout_helper(void)
{
    litenpu_runner_scratch_layout_t a, b, c, d;
    uint8_t storage[LITENPU_RUNNER_STATIC_SCRATCH_BYTES] __attribute__((aligned(64))) = {0};
    uint8_t *unaligned = storage + 3;
    size_t tight;
    int rc;

    rc = litenpu_runner_scratch_layout_calc(storage, sizeof(storage),
                                            1u, 1u, 6u, 4u, &a);
    CHECK(rc == LITENPU_OK, "scratch layout baseline");
    CHECK(a.cache_off == 0u && a.cache_bytes > 0u, "scratch cache region");
    CHECK(a.cache_off + a.cache_bytes <= a.async_off, "cache before async");
    CHECK((a.async_off % 64u) == 0u, "async alignment");
    CHECK(a.async_off + a.header_bytes <= a.slots_off, "header before slots");
    CHECK(a.slots_off + a.slots_bytes <= a.slice_off, "slots before slice BOs");
    CHECK(a.slice_off + a.slice_bytes <= a.desc_off, "slice BOs before descriptors");
    CHECK(a.desc_off + a.desc_bytes <= a.total_bytes, "descriptor end bound");
    CHECK(a.total_bytes <= sizeof(storage), "baseline fits storage");
    CHECK(a.slot_cap == 4u && a.slot_stride > 0u, "async slot capacity/stride");
    CHECK(a.slots_bytes == (size_t)a.slot_cap * a.slot_stride,
          "slot region capacity");
    CHECK(a.slice_bytes == (size_t)a.slot_cap * 6u * sizeof(litenpu_bo_t),
          "slice region capacity");
    CHECK(a.desc_bytes == (size_t)a.slot_cap * (a.in_stride + a.out_stride),
          "descriptor region capacity");
    CHECK(a.in_stride >= sizeof(litenpu_runner_in_t) &&
          a.out_stride >= sizeof(litenpu_runner_out_t),
          "descriptor strides");
    CHECK(a.in_stride % 16u == 0u && a.out_stride % 16u == 0u,
          "descriptor strides are 16B-aligned");
    CHECK(a.header_bytes % 64u == 0u && a.slot_stride % 64u == 0u,
          "header/slot stride are 64B-aligned");
    CHECK(a.total_bytes == a.async_off + a.async_bytes,
          "total bytes = async offset + async bytes");
    CHECK(a.slots_off == a.async_off + a.header_bytes,
          "slots follow async header without implicit padding");
    CHECK(a.async_bytes ==
              (a.slots_off - a.async_off) + a.slots_bytes +
              (a.slice_off - (a.slots_off + a.slots_bytes)) +
              a.slice_bytes +
              (a.desc_off - (a.slice_off + a.slice_bytes)) +
              a.desc_bytes,
          "explicit region offset/capacity sum");
    CHECK(a.required_bytes == a.cache_bytes + a.async_bytes + (size_t)192u,
          "baseline required bytes single formula");
    /* Region offsets are non-overlapping and monotonically ordered. */
    CHECK(a.cache_off + a.cache_bytes <= a.async_off &&
          a.async_off + a.header_bytes <= a.slots_off &&
          a.slots_off + a.slots_bytes <= a.slice_off &&
          a.slice_off + a.slice_bytes <= a.desc_off &&
          a.desc_off + a.desc_bytes <= a.total_bytes,
          "layout regions disjoint");

    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            1u, 1u, 6u, 4u, &b);
    CHECK(rc == LITENPU_OK, "scratch layout required size");
    CHECK(b.required_bytes ==
              a.cache_bytes + a.async_bytes + (size_t)192u,
          "required bytes single formula");
    CHECK(b.required_bytes >= a.total_bytes,
          "required bytes cover aligned use");

    rc = litenpu_runner_scratch_layout_calc(storage, sizeof(storage),
                                            1u, 1u, 6u, 0u, &c);
    CHECK(rc == LITENPU_OK && c.async_off == a.async_off &&
          c.async_bytes == 0u &&
          c.total_bytes == c.cache_off + c.cache_bytes,
          "cache-only layout view");

    rc = litenpu_runner_scratch_layout_calc(unaligned, sizeof(storage) - 3u,
                                            1u, 1u, 6u, 4u, &d);
    CHECK(rc == LITENPU_OK, "unaligned scratch layout");
    CHECK(d.cache_off == (size_t)(64u - ((uintptr_t)unaligned & 63u)),
          "unaligned cache alignment");
    CHECK(d.total_bytes <= sizeof(storage) - 3u, "unaligned layout fits");

    /* Absolute-64B-alignment contract across every base residue: cache,
     * async header/slots/slice/descriptors all start on absolute 64B
     * boundaries; helper async_off equals the fast-path formula; regions stay
     * disjoint and bounds-checked for arbitrary unaligned bases. */
    {
        size_t off;
        for (off = 0u; off < 64u; ++off) {
            uint8_t *base = storage + off;
            size_t cap = sizeof(storage) - off;
            litenpu_runner_scratch_layout_t u;
            uintptr_t cache_addr;
            uintptr_t fast_addr;
            size_t total_u;
            rc = litenpu_runner_scratch_layout_calc(base, cap, 1u, 1u, 6u, 4u,
                                                    &u);
            CHECK(rc == LITENPU_OK, "residue layout");
            CHECK(u.cache_off == ((off == 0u) ? 0u : (64u - off)),
                  "residue cache alignment");
            CHECK(((uintptr_t)base + u.cache_off) % 64u == 0u,
                  "residue cache absolute align");
            CHECK(u.async_off ==
                      u.cache_off + ((u.cache_bytes + 63u) & ~(size_t)63u),
                  "residue async offset contract");
            CHECK(((uintptr_t)base + u.async_off) % 64u == 0u,
                  "residue async absolute align");
            cache_addr = (uintptr_t)base + u.cache_off;
            fast_addr = cache_addr + u.cache_bytes;
            if ((fast_addr & (uintptr_t)63u) != 0u) {
                fast_addr += (uintptr_t)64u - (fast_addr & (uintptr_t)63u);
            }
            CHECK(fast_addr == (uintptr_t)base + u.async_off,
                  "residue fast/helper async parity");
            CHECK(((uintptr_t)base + u.slots_off) % 64u == 0u &&
                  ((uintptr_t)base + u.slice_off) % 64u == 0u &&
                  ((uintptr_t)base + u.desc_off) % 64u == 0u,
                  "residue async subregion absolute align");
            CHECK(u.cache_off + u.cache_bytes <= u.async_off &&
                  u.async_off + u.header_bytes <= u.slots_off &&
                  u.slots_off + u.slots_bytes <= u.slice_off &&
                  u.slice_off + u.slice_bytes <= u.desc_off &&
                  u.desc_off + u.desc_bytes <= u.total_bytes &&
                  u.total_bytes <= cap &&
                  u.total_bytes <= b.required_bytes,
                  "residue regions bounds/no-overlap");
            total_u = u.total_bytes;
            rc = litenpu_runner_scratch_layout_calc(base, total_u, 1u, 1u,
                                                    6u, 4u, &u);
            CHECK(rc == LITENPU_OK, "residue exact capacity");
            rc = litenpu_runner_scratch_layout_calc(base, total_u - 1u, 1u, 1u,
                                                    6u, 4u, &u);
            CHECK(rc == LITENPU_ERR_BOUNDS, "residue undersized rejected");
        }
    }

    tight = a.total_bytes;
    rc = litenpu_runner_scratch_layout_calc(storage, tight - 1u,
                                            1u, 1u, 6u, 4u, &b);
    CHECK(rc == LITENPU_ERR_BOUNDS, "layout rejects undersized capacity");
    rc = litenpu_runner_scratch_layout_calc(storage, tight,
                                            1u, 1u, 6u, 4u, &b);
    CHECK(rc == LITENPU_OK, "layout accepts exact capacity");

    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            32u, 32u, 16u, 4u, &b);
    CHECK(rc == LITENPU_OK, "layout worst-case calc");
    CHECK(b.required_bytes <= (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
          "layout worst-case within static scratch budget");
    CHECK(b.slot_cap == 4u && b.total_bytes <= (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES,
          "worst-case static profile keeps all 4 async slots");
    rc = litenpu_runner_scratch_layout_calc(storage, sizeof(storage),
                                            32u, 32u, 16u, 4u, &b);
    CHECK(rc == LITENPU_OK &&
          b.total_bytes <= sizeof(storage) &&
          b.required_bytes <= (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES &&
          b.total_bytes == b.async_off + b.async_bytes,
          "worst-case layout fits fixed 20KiB static scratch explicitly");
    rc = litenpu_runner_scratch_layout_calc(storage, b.total_bytes - 1u,
                                            32u, 32u, 16u, 4u, &b);
    CHECK(rc == LITENPU_ERR_BOUNDS,
          "worst-case layout rejects undersized static scratch");

    rc = litenpu_runner_scratch_layout_calc(NULL, 1024u, 1u, 1u, 6u, 5u, &b);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "layout rejects excess async cap");
    rc = litenpu_runner_scratch_layout_calc(NULL, 1024u, 1u, 1u, 6u, 1u, NULL);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "layout rejects null output");

    /* Canonical required_bytes overflow guard: the RV32 reproducer wraps a
     * 32-bit size_t if unguarded, while on 64-bit hosts the same request is a
     * valid non-wrapped sizing. */
    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            0u, 357913465u, 0u, 1u, &b);
#if UINTPTR_MAX > 0xFFFFFFFFu
    CHECK(rc == LITENPU_OK, "64-bit large layout accepted");
    CHECK(b.required_bytes >= b.total_bytes &&
          b.required_bytes ==
              b.cache_bytes + b.async_bytes + (size_t)192u,
          "64-bit required bytes non-wrapped");
#else
    CHECK(rc == LITENPU_ERR_BOUNDS,
          "32-bit required bytes overflow rejected");
#endif
    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            0xFFFFFFFFu, 0xFFFFFFFFu,
                                            0xFFFFFFFFu, 4u, &b);
#if UINTPTR_MAX > 0xFFFFFFFFu
    CHECK(rc == LITENPU_OK && b.required_bytes >= b.total_bytes,
          "64-bit max-count layout accepted non-wrapped");
#else
    CHECK(rc == LITENPU_ERR_BOUNDS,
          "32-bit max-count layout overflow rejected");
#endif
    return 0;
}

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static uint32_t probe_pool_active_bos(const litenpu_device_t *dev)
{
    uint32_t n = 0u;
    uint32_t i;
    if (dev == NULL) {
        return 0u;
    }
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u) {
                    n += 1u;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u) {
                n += 1u;
            }
        }
    }
    return n;
}

static int test_explicit_regions(void)
{
    litenpu_pool_policy_t policy;
    litenpu_pool_t pool;
    uint64_t storage[2][8];
    void *p0 = NULL;
    void *p1 = NULL;
    void *p2 = NULL;
    int32_t s0 = -1, s1 = -1, s2 = -1;
    uint32_t cap = 0u, used = 0u;

    litenpu_pool_policy_init(&policy);
    policy.regions[LITENPU_POOL_CONTEXT].storage = (void *)storage;
    policy.regions[LITENPU_POOL_CONTEXT].slot_bytes = sizeof(storage[0]);
    policy.regions[LITENPU_POOL_CONTEXT].capacity = 2u;

    CHECK(litenpu_pool_init(NULL, &policy) == LITENPU_ERR_NULL_PTR, "init null pool");
    CHECK(litenpu_pool_init(&pool, NULL) == LITENPU_ERR_NULL_PTR, "init null policy");

    {
        litenpu_pool_policy_t bad = policy;
        bad.regions[LITENPU_POOL_CONTEXT].storage = NULL;
        CHECK(litenpu_pool_init(&pool, &bad) == LITENPU_ERR_INVALID_ARG,
              "init rejects null storage with capacity");
    }
    {
        litenpu_pool_policy_t bad = policy;
        bad.regions[LITENPU_POOL_CONTEXT].capacity = LITENPU_POOL_MAX_SLOTS + 1u;
        CHECK(litenpu_pool_init(&pool, &bad) == LITENPU_ERR_INVALID_ARG,
              "init rejects oversized capacity");
    }
    {
        litenpu_pool_policy_t bad;
        litenpu_pool_policy_init(&bad);
        bad.ops = &custom_ops;
        CHECK(litenpu_pool_init(&pool, &bad) == LITENPU_OK, "ops policy accepted");
    }
    {
        static const litenpu_pool_ops_t incomplete_ops = { test_ops_claim, NULL };
        litenpu_pool_policy_t bad;
        litenpu_pool_policy_init(&bad);
        bad.ops = &incomplete_ops;
        CHECK(litenpu_pool_init(&pool, &bad) == LITENPU_ERR_INVALID_ARG,
              "incomplete ops policy rejected");
    }

    CHECK(litenpu_pool_init(&pool, &policy) == LITENPU_OK, "init explicit region pool");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) == LITENPU_OK &&
          cap == 2u && used == 0u, "initial usage");
    CHECK(litenpu_pool_claim(&pool, LITENPU_POOL_CONTEXT, 32u, &p0, &s0) == LITENPU_OK &&
          s0 == 0 && p0 == (void *)&storage[0][0], "claim first");
    CHECK(litenpu_pool_claim(&pool, LITENPU_POOL_CONTEXT, 32u, &p1, &s1) == LITENPU_OK &&
          s1 == 1 && p1 == (void *)&storage[1][0], "claim second");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) == LITENPU_OK &&
          cap == 2u && used == 2u, "full usage");
    CHECK(litenpu_pool_claim(&pool, LITENPU_POOL_CONTEXT, 32u, &p2, &s2) ==
          LITENPU_ERR_POOL_EXHAUSTED && p2 == NULL && s2 == -1, "claim exhausted");
    CHECK(litenpu_pool_claim(&pool, LITENPU_POOL_CONTEXT, 128u, &p2, &s2) ==
          LITENPU_ERR_POOL_EXHAUSTED, "claim oversized slot rejected");

    litenpu_pool_release(&pool, LITENPU_POOL_CONTEXT, s0);
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) == LITENPU_OK &&
          used == 1u, "usage after release");
    CHECK(litenpu_pool_claim(&pool, LITENPU_POOL_CONTEXT, 32u, &p2, &s2) == LITENPU_OK &&
          s2 == 0 && p2 == p0, "reused released slot");
    litenpu_pool_release(&pool, LITENPU_POOL_CONTEXT, s1);
    litenpu_pool_release(&pool, LITENPU_POOL_CONTEXT, s2);
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) == LITENPU_OK &&
          used == 0u, "all released");
    return 0;
}

static int test_explicit_ops(void)
{
    litenpu_pool_policy_t policy;
    litenpu_pool_t pool;
    void *p = NULL;
    int32_t slot = -1;
    uint32_t cap = 0u, used = 0u;

    litenpu_pool_policy_init(&policy);
    policy.ops = &custom_ops;
    policy.user_ctx = NULL;
    CHECK(litenpu_pool_init(&pool, &policy) == LITENPU_OK, "init ops policy");
    CHECK(litenpu_pool_claim(&pool, LITENPU_POOL_CONTEXT, 16u, &p, &slot) == LITENPU_OK &&
          slot == 0 && p == (void *)&ops_backing[0][0], "ops claim");
    CHECK(ops_claim_calls == 1u, "ops claim callback count");
    litenpu_pool_release(&pool, LITENPU_POOL_CONTEXT, slot);
    CHECK(ops_release_calls == 1u, "ops release callback count");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) ==
          LITENPU_ERR_UNSUPPORTED_OP, "ops usage unsupported");
    return 0;
}

static int test_runtime_custom_pool(const char *pkg_path)
{
    litenpu_pool_policy_t policy;
    litenpu_pool_t pool;
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg_model;
    litenpu_load_diag_t load_diag;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_model_info_t minfo;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint32_t cap = 0u, used = 0u;
    int rc;

    pkg = read_file(pkg_path, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg");

    litenpu_pool_policy_init(&policy);
    policy.regions[LITENPU_POOL_DEVICE].storage = (void *)custom_devices;
    policy.regions[LITENPU_POOL_DEVICE].slot_bytes = sizeof(custom_devices[0]);
    policy.regions[LITENPU_POOL_DEVICE].capacity = 2u;
    policy.regions[LITENPU_POOL_BO_POOLS].storage = (void *)custom_bo_pools;
    policy.regions[LITENPU_POOL_BO_POOLS].slot_bytes = sizeof(custom_bo_pools[0]);
    policy.regions[LITENPU_POOL_BO_POOLS].capacity = 2u;
    policy.regions[LITENPU_POOL_JOB_POOLS].storage = (void *)custom_job_pools;
    policy.regions[LITENPU_POOL_JOB_POOLS].slot_bytes = sizeof(custom_job_pools[0]);
    policy.regions[LITENPU_POOL_JOB_POOLS].capacity = 2u;
    policy.regions[LITENPU_POOL_CONTEXT].storage = (void *)custom_contexts;
    policy.regions[LITENPU_POOL_CONTEXT].slot_bytes = LITENPU_POOL_CONTEXT_SLOT_BYTES;
    policy.regions[LITENPU_POOL_CONTEXT].capacity = 2u;
    policy.regions[LITENPU_POOL_SESSION].storage = (void *)custom_sessions;
    policy.regions[LITENPU_POOL_SESSION].slot_bytes = LITENPU_POOL_SESSION_SLOT_BYTES;
    policy.regions[LITENPU_POOL_SESSION].capacity = 2u;
    policy.regions[LITENPU_POOL_MODEL].storage = (void *)custom_models;
    policy.regions[LITENPU_POOL_MODEL].slot_bytes = LITENPU_POOL_MODEL_SLOT_BYTES;
    policy.regions[LITENPU_POOL_MODEL].capacity = 2u;
    policy.regions[LITENPU_POOL_DELEGATE].storage = (void *)custom_delegates;
    policy.regions[LITENPU_POOL_DELEGATE].slot_bytes = LITENPU_POOL_DELEGATE_SLOT_BYTES;
    policy.regions[LITENPU_POOL_DELEGATE].capacity = 1u;
    policy.regions[LITENPU_POOL_RUNNER].storage = (void *)custom_runners;
    policy.regions[LITENPU_POOL_RUNNER].slot_bytes = LITENPU_POOL_RUNNER_SLOT_BYTES;
    policy.regions[LITENPU_POOL_RUNNER].capacity = 1u;
    policy.regions[LITENPU_POOL_RUNNER_DESCS].storage = (void *)custom_runner_descs;
    policy.regions[LITENPU_POOL_RUNNER_DESCS].slot_bytes =
        (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * sizeof(litenpu_hw_tile_desc_t);
    policy.regions[LITENPU_POOL_RUNNER_DESCS].capacity = 1u;
    policy.regions[LITENPU_POOL_RUNNER_STREAM_DESCS].storage = (void *)custom_runner_stream_descs;
    policy.regions[LITENPU_POOL_RUNNER_STREAM_DESCS].slot_bytes =
        (size_t)LITENPU_RUNNER_STATIC_STREAM_CAP * sizeof(litenpu_hw_tile_desc_t);
    policy.regions[LITENPU_POOL_RUNNER_STREAM_DESCS].capacity = 1u;
    policy.regions[LITENPU_POOL_RUNNER_SCRATCH].storage = (void *)custom_runner_scratch;
    policy.regions[LITENPU_POOL_RUNNER_SCRATCH].slot_bytes =
        (size_t)LITENPU_RUNNER_STATIC_DESC_CAP * (size_t)LP_HW_TILE_DESC_BYTES;
    policy.regions[LITENPU_POOL_RUNNER_SCRATCH].capacity = 1u;

    CHECK(litenpu_pool_init(&pool, &policy) == LITENPU_OK, "init custom runtime pool");

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.onchip_kb = 0u;
    mcfg.use_zero_onchip = true;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri_pool("mock://", &dcfg, &pool, &dev);
    CHECK(rc == LITENPU_OK && dev != NULL, "open with custom pool");
    CHECK(dev->pool == &pool, "device pool binding");
    CHECK((uintptr_t)dev >= (uintptr_t)custom_devices &&
          (uintptr_t)dev < (uintptr_t)(custom_devices + 2), "device from custom backing");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_DEVICE, &cap, &used) == LITENPU_OK &&
          used == 1u, "device slot used");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_BO_POOLS, &cap, &used) == LITENPU_OK &&
          used == 1u, "bo pool slot used");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_JOB_POOLS, &cap, &used) == LITENPU_OK &&
          used == 1u, "job pool slot used");

    litenpu_model_cfg_init_default(&mcfg_model);
    mcfg_model.copy_pkg_blob = false;
    litenpu_load_diag_init(&load_diag);
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg_model, &model, &load_diag);
    if (rc != LITENPU_OK) {
        fprintf(stderr,
                "model load rc=%d cause=%d code=%d req=%llu avail=%llu onchip_req=%u onchip_avail=%u\n",
                rc, (int)load_diag.cause, (int)load_diag.code,
                (unsigned long long)load_diag.required_bytes,
                (unsigned long long)load_diag.available_bytes,
                (unsigned)load_diag.required_onchip_bytes,
                (unsigned)load_diag.available_onchip_bytes);
    }
    CHECK(rc == LITENPU_OK && model != NULL, "load model with custom pool");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL, &cap, &used) == LITENPU_OK &&
          used == 1u, "model slot used");
    CHECK(litenpu_model_get_info(model, &minfo) == LITENPU_OK && minfo.num_inputs >= 1u,
          "model info");
    {
        litenpu_rt_model_t *rt = litenpu_model_get_rt_model(model);
        CHECK(rt != NULL, "runtime model pointer");
        CHECK(litenpu_rt_model_get_shared_templates(rt) == NULL &&
              litenpu_rt_model_get_shared_templates_state(rt) == LITENPU_RT_SHARED_TEMPLATES_POOL_FAILED,
              "missing template pool recorded as attach failure");
        CHECK(litenpu_rt_model_attach_shared_templates(rt) == LITENPU_ERR_POOL_EXHAUSTED,
              "shared template attach reports pool exhaustion");
        CHECK(litenpu_rt_model_get_shared_templates_state(rt) == LITENPU_RT_SHARED_TEMPLATES_POOL_FAILED,
              "attach failure state stable");
        CHECK(litenpu_rt_model_get_loaded(rt)->plan_cache == NULL,
              "absent plan-cache pool region falls back to wire decode");
    }

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.enable_shape_cache = true;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    CHECK(rc == LITENPU_OK && ctx != NULL, "create context with custom pool");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) == LITENPU_OK &&
          used == 1u, "context slot used");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_SESSION, &cap, &used) == LITENPU_OK &&
          used == 1u, "session slot used");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner slot used");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner desc slot used");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 0u,
          "baking-enabled static runner claims stream slot lazily");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) == LITENPU_OK &&
          used == 1u, "runner scratch slot used");

    litenpu_context_destroy(ctx);
    ctx = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_CONTEXT, &cap, &used) == LITENPU_OK &&
          used == 0u, "context slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_SESSION, &cap, &used) == LITENPU_OK &&
          used == 0u, "session slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER, &cap, &used) == LITENPU_OK &&
          used == 0u, "runner slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) == LITENPU_OK &&
          used == 0u, "runner desc slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
          LITENPU_OK && used == 0u, "runner stream slot remains unclaimed/released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) == LITENPU_OK &&
          used == 0u, "runner scratch slot released");

    /* P4.S2 workspace lifecycle recovery under explicit custom pool (no heap). */
    {
        static uint64_t ws_scratch[256];
        litenpu_rt_model_t *rt = litenpu_model_get_rt_model(model);
        litenpu_rt_workspace_cfg_t wcfg;
        litenpu_rt_workspace_t ws;
        litenpu_rt_sync_state_t ws_sync;
        litenpu_bo_t *slot0;
        litenpu_device_info_t dinfo_before, dinfo_after;
        uint32_t gen0;
        uint32_t active0;
        uint32_t active_after_init;
        uint32_t model_bos;
        int r;

        CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "recovery rt model");
        CHECK(litenpu_rt_model_get_loaded(rt)->templates_bytes <= sizeof(ws_scratch),
              "recovery scratch sufficient");
        litenpu_get_device_info(dev, &dinfo_before);
        model_bos = probe_pool_active_bos(dev);
        memset(&ws, 0, sizeof(ws));
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        wcfg.preferred_core = 0u;
        wcfg.static_scratch_buf = (void *)ws_scratch;
        wcfg.static_scratch_bytes = sizeof(ws_scratch);
        wcfg.sync_state = &ws_sync;
        r = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
        CHECK(r == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws) &&
              litenpu_rt_workspace_sync_state(&ws) == &ws_sync &&
              litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY,
              "recovery pool workspace init/sidecar link");
        active0 = probe_pool_active_bos(dev);
        active_after_init = active0;
        CHECK(active0 > model_bos, "recovery pool workspace BOs allocated");
        slot0 = litenpu_rt_slot_bo(rt, &ws, 0u);
        CHECK(slot0 != NULL && slot0->in_use != 0u, "recovery slot0 live");
        gen0 = slot0->generation;
        CHECK(litenpu_bo_free(dev, slot0) == LITENPU_OK &&
              probe_pool_active_bos(dev) == active0 - 1u,
              "recovery free workspace slot BO");
        CHECK(litenpu_rt_workspace_sync_begin(&ws) &&
              litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY &&
              litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_OK,
              "recovery sync_begin recovers under custom pool");
        slot0 = litenpu_rt_slot_bo(rt, &ws, 0u);
        CHECK(slot0 != NULL && slot0->in_use != 0u &&
              slot0->generation > gen0 &&
              probe_pool_active_bos(dev) == active0,
              "recovery slot0 fresh generation/count restored");
        CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_BO_POOLS, &cap, &used) ==
              LITENPU_OK && used == 1u,
              "recovery adds no pool slots");
        CHECK(litenpu_bo_free(dev, slot0) == LITENPU_OK,
              "recovery free slot before grow");
        r = litenpu_rt_workspace_grow_slices(&ws, 2u);
        CHECK(r == LITENPU_OK &&
              litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY &&
              probe_pool_active_bos(dev) == active_after_init,
              "recovery grow after invalidation restores accounting");
        r = litenpu_rt_workspace_reinit(&ws, dev, rt, &wcfg);
        CHECK(r == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws) &&
              litenpu_rt_workspace_sync_state(&ws) == &ws_sync && !litenpu_rt_sync_state_bind_valid(litenpu_rt_workspace_sync_state(&ws)) &&
              litenpu_rt_sync_state_mutation_generation(litenpu_rt_workspace_sync_state(&ws)) == 1u &&
              litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY &&
              probe_pool_active_bos(dev) == active_after_init,
              "recovery reinit under custom pool resets sidecar");
        litenpu_rt_workspace_fini(&ws);
        CHECK(litenpu_rt_workspace_sync_state(&ws) == NULL &&
              probe_pool_active_bos(dev) == model_bos,
              "recovery workspace fini leaves model BOs only and clears sidecar link");
        litenpu_get_device_info(dev, &dinfo_after);
        CHECK(dinfo_after.mem_free_bytes == dinfo_before.mem_free_bytes,
              "recovery workspace fini restores device memory");
    }

    /* Static profile capacity is explicit: an undersized caller static arena
     * is rejected deterministically instead of silently shrinking capacity,
     * and releases all claimed pool slots on failure. */
    {
        uint8_t tiny_static[1024] __attribute__((aligned(64)));
        litenpu_runner_cfg_t tcfg;
        litenpu_runner_t *tiny_runner = NULL;
        int trc;

        litenpu_runner_cfg_init_default(&tcfg);
        tcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        tcfg.preferred_core = LITENPU_CORE_ANY;
        tcfg.static_arena_buf = tiny_static;
        tcfg.static_arena_bytes = sizeof(tiny_static);
        trc = litenpu_runner_create_from_model(dev, model, &tcfg, &tiny_runner);
        CHECK(trc == LITENPU_ERR_ARENA_TOO_SMALL && tiny_runner == NULL,
              "undersized static arena rejected explicitly");
        CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER, &cap, &used) ==
                  LITENPU_OK && used == 0u,
              "undersized static arena failure leaks no runner slot");
        CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) ==
                  LITENPU_OK && used == 0u,
              "undersized static arena failure leaks no scratch slot");
    }

    /* Unaligned static arena: helper/fast-path/init agreement and async
     * init/get usability for base residues 1 and 63. */
    {
        static uint8_t scratch_storage[
            (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES + 64u]
            __attribute__((aligned(64)));
        static const size_t base_offsets[2] = { 1u, 63u };
        litenpu_rt_model_t *rt = litenpu_model_get_rt_model(model);
        size_t oi;
        CHECK(rt != NULL, "unaligned scratch rt model");
        for (oi = 0u; oi < 2u; ++oi) {
            size_t off = base_offsets[oi];
            uint8_t *base = scratch_storage + off;
            litenpu_runner_scratch_layout_t lay;
            litenpu_runner_cfg_t rcfg;
            litenpu_runner_t *runner = NULL;
            litenpu_io_info_t in_info, out_info;
            litenpu_runner_in_t in_desc;
            litenpu_runner_out_t out_desc;
            litenpu_runner_async_t req;
            uint8_t *in_buf = NULL;
            uint8_t *out_buf = NULL;
            uintptr_t fast_addr;
            int rrc;

            CHECK(litenpu_runner_scratch_layout_calc(
                      base, sizeof(scratch_storage) - off,
                      litenpu_rt_model_num_inputs(rt), litenpu_rt_model_num_outputs(rt), litenpu_rt_model_slot_count(rt), 4u,
                      &lay) == LITENPU_OK,
                  "unaligned runner layout");
            CHECK(lay.cache_off == (64u - off), "unaligned runner cache_off");
            CHECK(((uintptr_t)base + lay.async_off) % 64u == 0u,
                  "unaligned runner async absolute align");
            CHECK(lay.async_off ==
                      lay.cache_off + ((lay.cache_bytes + 63u) & ~(size_t)63u),
                  "unaligned runner async contract");
            fast_addr = (uintptr_t)base + lay.cache_off + lay.cache_bytes;
            if ((fast_addr & (uintptr_t)63u) != 0u) {
                fast_addr += (uintptr_t)64u - (fast_addr & (uintptr_t)63u);
            }
            CHECK(fast_addr == (uintptr_t)base + lay.async_off,
                  "unaligned runner fast/helper parity");
            CHECK(((uintptr_t)base + lay.slots_off) % 64u == 0u &&
                  ((uintptr_t)base + lay.slice_off) % 64u == 0u &&
                  ((uintptr_t)base + lay.desc_off) % 64u == 0u,
                  "unaligned runner subregions absolute align");
            CHECK(lay.cache_off + lay.cache_bytes <= lay.async_off &&
                  lay.async_off + lay.header_bytes <= lay.slots_off &&
                  lay.slots_off + lay.slots_bytes <= lay.slice_off &&
                  lay.slice_off + lay.slice_bytes <= lay.desc_off &&
                  lay.desc_off + lay.desc_bytes <= lay.total_bytes &&
                  lay.total_bytes <= sizeof(scratch_storage) - off &&
                  lay.total_bytes <= lay.required_bytes,
                  "unaligned runner layout bounds/no-overlap");

            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
            rcfg.preferred_core = LITENPU_CORE_ANY;
            rcfg.static_arena_buf = base;
            rcfg.static_arena_bytes = sizeof(scratch_storage) - off;
            rrc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
            CHECK(rrc == LITENPU_OK && runner != NULL,
                  "unaligned runner create");
            CHECK(litenpu_runner_is_pure_hw_single_seg(runner),
                  "unaligned runner pure-hw single segment");
            CHECK(litenpu_runner_get_input_info(runner, 0u, &in_info) ==
                      LITENPU_OK &&
                  litenpu_runner_get_output_info(runner, 0u, &out_info) ==
                      LITENPU_OK,
                  "unaligned runner IO info");
            in_buf = (uint8_t *)calloc(
                1u, in_info.byte_size ? (size_t)in_info.byte_size : 1u);
            out_buf = (uint8_t *)calloc(
                1u, out_info.byte_size ? (size_t)out_info.byte_size : 1u);
            CHECK(in_buf != NULL && out_buf != NULL,
                  "unaligned runner IO buffers");
            memset(&in_desc, 0, sizeof(in_desc));
            memset(&out_desc, 0, sizeof(out_desc));
            memset(&req, 0, sizeof(req));
            in_desc.data = in_buf;
            in_desc.byte_size = in_info.byte_size;
            out_desc.data = out_buf;
            out_desc.byte_size = out_info.byte_size;
            /* Multi-path prepare rejects out-of-range slot_idx with
             * INVALID_ARG; if init/get addresses diverged, async_state_get
             * would fail, the single-slot fallback would ignore slot_idx and
             * succeed instead. */
            rrc = litenpu_runner_prepare_async(runner, 99u, &in_desc, 1u,
                                               &out_desc, 1u, 0u, &req);
            CHECK(rrc == LITENPU_ERR_INVALID_ARG,
                  "unaligned runner async get matches init/helper");
            memset(&req, 0, sizeof(req));
            rrc = litenpu_runner_prepare_async(runner, 0u, &in_desc, 1u,
                                               &out_desc, 1u, 0u, &req);
            CHECK(rrc == LITENPU_OK && req.active,
                  "unaligned runner async prepare");
            litenpu_runner_abort_prepared_async(runner);
            /* Static profile must not silently shrink the canonical 4-slot
             * async capacity: slot 3 is valid and slot 4 rejects. */
            memset(&req, 0, sizeof(req));
            rrc = litenpu_runner_prepare_async(runner, 4u, &in_desc, 1u,
                                               &out_desc, 1u, 0u, &req);
            CHECK(rrc == LITENPU_ERR_INVALID_ARG,
                  "static runner rejects slot_idx beyond 4-slot cap");
            memset(&req, 0, sizeof(req));
            rrc = litenpu_runner_prepare_async(runner, 3u, &in_desc, 1u,
                                               &out_desc, 1u, 0u, &req);
            CHECK(rrc == LITENPU_OK && req.active && req.slot_idx == 3u,
                  "static runner keeps full 4-slot async capacity");
            litenpu_runner_abort_prepared_async(runner);
            free(in_buf);
            free(out_buf);
            litenpu_runner_destroy(runner);
            runner = NULL;
            CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER, &cap, &used) ==
                      LITENPU_OK && used == 0u,
                  "unaligned runner slot released");
            CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_RUNNER_SCRATCH,
                                     &cap, &used) == LITENPU_OK && used == 0u,
                  "unaligned runner uses caller static scratch");
        }
    }

    litenpu_model_destroy(model);
    model = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_MODEL, &cap, &used) == LITENPU_OK &&
          used == 0u, "model slot released");
    litenpu_close(dev);
    dev = NULL;
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_DEVICE, &cap, &used) == LITENPU_OK &&
          used == 0u, "device slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_BO_POOLS, &cap, &used) == LITENPU_OK &&
          used == 0u, "bo pool slot released");
    CHECK(litenpu_pool_usage(&pool, LITENPU_POOL_JOB_POOLS, &cap, &used) == LITENPU_OK &&
          used == 0u, "job pool slot released");
    free(pkg);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <pkg>\n", argv[0]);
        return 2;
    }
    if (test_scratch_layout_helper() != 0) return 1;
    if (test_explicit_regions() != 0) return 1;
    if (test_explicit_ops() != 0) return 1;
    if (test_runtime_custom_pool(argv[1]) != 0) return 1;
    printf("PASS runtime_pool_explicit_config\n");
    return 0;
}
"""

_RV32_SCRATCH_OVERFLOW_C = r"""
#include "litenpu_types.h"
#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runner_internal.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_layout.h"
#include "litenpu_liveness.h"
#include "litenpu_range_sync.h"

static void rv_exit(long code)
{
    register long a0 __asm__("a0") = code;
    register long a7 __asm__("a7") = 93;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
    for (;;) {
    }
}

static int rv_check(void)
{
    litenpu_runner_scratch_layout_t out;
    int rc;

    if (sizeof(size_t) != 4u) {
        return 1;
    }
    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            0u, 357913465u, 0u, 1u, &out);
    if (rc != LITENPU_ERR_BOUNDS) {
        return 2;
    }
    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            0xFFFFFFFFu, 0xFFFFFFFFu,
                                            0xFFFFFFFFu, 4u, &out);
    if (rc != LITENPU_ERR_BOUNDS) {
        return 3;
    }
    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            1u, 1u, 6u, 4u, &out);
    if (rc != LITENPU_OK || out.required_bytes < out.total_bytes ||
        out.required_bytes !=
            out.cache_bytes + out.async_bytes + (size_t)192u) {
        return 4;
    }
    rc = litenpu_runner_scratch_layout_calc(NULL, (size_t)(~(size_t)0u),
                                            32u, 32u, 16u, 4u, &out);
    if (rc != LITENPU_OK || out.slot_cap != 4u ||
        out.required_bytes > (size_t)LITENPU_RUNNER_STATIC_SCRATCH_BYTES ||
        out.total_bytes > out.required_bytes) {
        return 12;
    }
    {
        static uint8_t rv_scratch[LITENPU_RUNNER_STATIC_SCRATCH_BYTES] __attribute__((aligned(64)));
        static const size_t offs[3] = { 0u, 1u, 63u };
        size_t i;
        for (i = 0u; i < 3u; ++i) {
            size_t off = offs[i];
            uint8_t *base = rv_scratch + off;
            litenpu_runner_scratch_layout_t l;
            uintptr_t cache_addr;
            uintptr_t fast_addr;

            rc = litenpu_runner_scratch_layout_calc(
                base, sizeof(rv_scratch) - off, 1u, 1u, 6u, 4u, &l);
            if (rc != LITENPU_OK) {
                return 5;
            }
            if (l.cache_off != ((off == 0u) ? 0u : (64u - off))) {
                return 6;
            }
            if (((uintptr_t)base + l.cache_off) % 64u != 0u ||
                ((uintptr_t)base + l.async_off) % 64u != 0u) {
                return 7;
            }
            if (l.async_off !=
                l.cache_off + ((l.cache_bytes + 63u) & ~(size_t)63u)) {
                return 8;
            }
            cache_addr = (uintptr_t)base + l.cache_off;
            fast_addr = cache_addr + l.cache_bytes;
            if ((fast_addr & (uintptr_t)63u) != 0u) {
                fast_addr += (uintptr_t)64u - (fast_addr & (uintptr_t)63u);
            }
            if (fast_addr != (uintptr_t)base + l.async_off) {
                return 9;
            }
            if (((uintptr_t)base + l.slots_off) % 64u != 0u ||
                ((uintptr_t)base + l.slice_off) % 64u != 0u ||
                ((uintptr_t)base + l.desc_off) % 64u != 0u) {
                return 10;
            }
            if (l.cache_off + l.cache_bytes > l.async_off ||
                l.async_off + l.header_bytes > l.slots_off ||
                l.slots_off + l.slots_bytes > l.slice_off ||
                l.slice_off + l.slice_bytes > l.desc_off ||
                l.desc_off + l.desc_bytes > l.total_bytes ||
                l.total_bytes > sizeof(rv_scratch) - off ||
                l.total_bytes > l.required_bytes) {
                return 11;
            }
        }
    }
    return 0;
}

void _start(void)
{
    rv_exit((long)rv_check());
}
"""


class TestRuntimePoolConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _find_cc()
        cls.nm = _find_nm()
        cls.env = get_tool_env(include_vivado=False)
        cls.work_dir = _WORK_DIR
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.pkg_path = _write_pkg_fixture()

    def test_01_business_modules_have_no_hidden_pool_globals(self) -> None:
        com_dir = Path(get_driver_common_dir())
        for name in _business_tu_files():
            text = (com_dir / name).read_text(encoding="utf-8")
            for token in _FORBIDDEN_BUSINESS_TOKENS:
                self.assertNotIn(token, text, f"hidden global token {token!r} in {name}")
        bo_text = (com_dir / "litenpu_bo.c").read_text(encoding="utf-8")
        self.assertIn("litenpu_pool_default()", bo_text)
        for name in _POOL_OWNER_TU_STEMS:
            text = (com_dir / (name + ".c")).read_text(encoding="utf-8")
            self.assertIn("litenpu_pool_claim", text, f"{name} must claim via explicit pool API")
            self.assertIn("litenpu_pool_release", text, f"{name} must release via explicit pool API")
        self.assertTrue((com_dir / "litenpu_pool.c").is_file())
        self.assertTrue(
            (Path(get_driver_internal_include_dir()) / "litenpu_pool.h").is_file()
        )

    def test_02_business_objects_emit_no_mutable_globals(self) -> None:
        com_dir = Path(get_driver_common_dir())
        int_dir = Path(get_driver_internal_include_dir())
        inc_dir = Path(get_driver_include_dir())
        obj_dir = self.work_dir / "objs_static_audit"
        jobs = []
        for name in _business_tu_files():
            flags = [
                "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-ffreestanding", "-fno-builtin",
                "-DLITENPU_PROFILE_BAREMETAL=1", "-DLITENPU_FREESTANDING=1",
                f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}",
            ]
            jobs.append((com_dir / name, obj_dir / f"{name[:-2]}.o", flags))
        results = _compile_jobs(self.cc, jobs, self.env)
        for (obj, proc), (src, _, _) in zip(results, jobs):
            self.assertEqual(
                proc.returncode, 0,
                f"static audit compile failed for {src.name}:\n{proc.stdout}\n{proc.stderr}",
            )
            nm_proc = subprocess.run(
                [self.nm, str(obj)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
            mutable = []
            for line in nm_proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[1] in ("b", "B", "d", "D"):
                    mutable.append(parts[-1])
            self.assertEqual(mutable, [], f"mutable global symbols in {src.name}: {mutable}")

    def test_03_baremetal_profile_static_budget(self) -> None:
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        src = self.work_dir / "pool_static_budget.c"
        obj = self.work_dir / "pool_static_budget.o"
        src.write_text(_STATIC_BUDGET_C, encoding="utf-8")
        proc = subprocess.run(
            [
                self.cc, "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-ffreestanding", "-fno-builtin",
                "-DLITENPU_PROFILE_BAREMETAL=1", "-DLITENPU_FREESTANDING=1",
                f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}",
                "-c", str(src), "-o", str(obj),
            ],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"baremetal budget compile failed:\n{proc.stderr}")

    def test_04_explicit_pool_config_claim_release_and_runtime_lifecycle(self) -> None:
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        backend_stems = ("backend_mock", "mock_tile_exec")
        backend_srcs = [bak_dir / (stem + ".c") for stem in backend_stems]
        common_srcs = sorted(com_dir.glob("*.c"))
        probe_src = self.work_dir / "pool_policy_probe.c"
        probe_src.write_text(_PROBE_C, encoding="utf-8")
        obj_dir = self.work_dir / "objs_pool_probe"
        jobs = []
        common_flags = [
            "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        ]
        backend_flags = [
            "-std=gnu99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        ]
        probe_flags = [
            "-std=gnu99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
        ]
        jobs.append((probe_src, obj_dir / "pool_policy_probe.o", probe_flags))
        for src in common_srcs:
            jobs.append((src, obj_dir / f"common_{src.stem}.o", common_flags))
        for src in backend_srcs:
            jobs.append((src, obj_dir / f"backend_{src.stem}.o", backend_flags))
        results = _compile_jobs(self.cc, jobs, self.env)
        for (obj, proc), (src, _, _) in zip(results, jobs):
            self.assertEqual(
                proc.returncode, 0,
                f"compile failed for {src.name}:\n{proc.stdout}\n{proc.stderr}",
            )
        bin_path = self.work_dir / "pool_policy_probe"
        link = subprocess.run(
            [
                self.cc, "-O1", "-pthread", "-o", str(bin_path),
                *[str(obj) for obj, _ in results], "-lm",
            ],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, timeout=120,
            check=False,
        )
        self.assertEqual(link.returncode, 0, f"probe link failed:\n{link.stdout}\n{link.stderr}")
        run = subprocess.run(
            [str(bin_path), str(self.pkg_path)],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, timeout=30,
            check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"pool probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS runtime_pool_explicit_config", run.stdout)

    def test_05_scratch_layout_rv32_required_bytes_overflow_rejected(self) -> None:
        rv_cc = shutil.which("riscv64-unknown-elf-gcc", path=self.env.get("PATH"))
        qemu = shutil.which("qemu-riscv32", path=self.env.get("PATH"))
        if rv_cc is None or qemu is None:
            self.skipTest("RV32 toolchain or qemu-riscv32 unavailable for 32-bit scratch overflow probe")
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        probe_src = self.work_dir / "scratch_layout_rv32_probe.c"
        probe_src.write_text(_RV32_SCRATCH_OVERFLOW_C, encoding="utf-8")
        elf = self.work_dir / "scratch_layout_rv32_probe.elf"
        cmd = [
            rv_cc,
            "-march=rv32im",
            "-mabi=ilp32",
            "-ffreestanding",
            "-fno-builtin",
            "-ffunction-sections",
            "-fdata-sections",
            "-nostdlib",
            "-static",
            "-std=c99",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            "-Wl,--gc-sections",
            "-Wl,-e,_start",
            str(probe_src),
            str(com_dir / "litenpu_runner.c"),
            str(com_dir / "litenpu_runner_io.c"),
            str(com_dir / "litenpu_runner_templates.c"),
            str(com_dir / "litenpu_runner_kg.c"),
            str(com_dir / "litenpu_runner_async.c"),
            str(com_dir / "litenpu_runner_rows.c"),
            str(com_dir / "litenpu_exec_io.c"),
            str(com_dir / "litenpu_exec_shape_cache.c"),
            str(com_dir / "litenpu_exec_async.c"),
            str(com_dir / "litenpu_exec_error.c"),
            str(com_dir / "litenpu_exec_core.c"),
            str(com_dir / "litenpu_model.c"),
            "-o",
            str(elf),
        ]
        comp = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=120, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"RV32 scratch overflow probe compile/link failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        run = subprocess.run(
            [qemu, str(elf)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"RV32 scratch overflow probe failed rc={run.returncode}:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
