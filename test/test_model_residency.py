#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 5 model residency, ownership, admission, and workspace-isolation tests.

The suite compiles a C probe under ``build/refactor/P5/TEST_RESIDENCY/`` against
the real host driver sources with the opt-in ``mock://`` backend and a compiled
v6 package fixture (generated on the fly with the Python compiler), then runs
each residency contract case in its own subprocess.

Covered:
  * Model-load device-memory admission: deterministic OOM (``NO_MEM``) with
    required/available diagnostics (public API error + internal runtime
    ``lp_load_diag_t``), partial BO rollback on static BO-pool exhaustion
    (``POOL_EXHAUSTED``), and on-chip capacity admission failure with
    required/available on-chip bytes (``ARENA_TOO_SMALL``).
  * Multi-model residency: several resident models fit exactly, the next load
    fails deterministically, no implicit eviction of resident models occurs,
    explicit destroy releases memory immediately, and a later model can reuse
    the released range.
  * Concurrent model loads (host pthreads): admission/BO-allocation atomicity
    over repeated rounds. Capacity 1 admits exactly 1 loader (7 deterministic
    ``NO_MEM`` failures); capacity 2 admits exactly 2 loaders (6 deterministic
    ``NO_MEM`` failures), with no over-admission, exact memory/BO accounting,
    disjoint BO ranges, and clean rollback/release after destroy.
  * Model-owned immutable shared weight/epilogue/constants BOs: N contexts and
    sessions on one model allocate no duplicate weight BOs; all contexts own
    distinct, non-overlapping workspace BOs; destroying contexts/sessions
    leaves model BOs intact; destroying the model releases all memory and
    reload reuses it.
  * Context workspace device-level admission: ``NO_MEM`` with
    required/available diagnostic and clean rollback when remaining device
    memory is below the workspace requirement; ``ARENA_TOO_SMALL`` with
    required/available bytes for an undersized static scratch buffer;
    ``POOL_EXHAUSTED`` with partial BO allocation rollback; multiple contexts
    get disjoint workspace BOs with exact device-memory charging and a fifth
    context fails deterministically when capacity is exhausted; concurrent
    workspace admission (host pthreads, repeated rounds) admits exactly the
    workspace capacity (1 or 2) with deterministic ``NO_MEM`` diagnostics for
    losers, exact accounting, disjoint ranges, and clean rollback/release.
  * On-chip per-core affinity/admission at the runtime API level: model load
    selects the preferred core, workspace core selection follows model
    preference or explicit core override, workspace metadata records per-core
    on-chip required/available bytes, invalid core is rejected cleanly, on-chip
    over-capacity model admission fails with ``ARENA_TOO_SMALL`` and
    required/available on-chip diagnostics, cumulative reservations across
    co-resident contexts are accounted per core (including CORE_ANY fallback
    and rollback), and geometry-mismatched on-chip package/device pairing is
    rejected with ``HW_CAPS_MISMATCH``.
  * Public model/context creation failures return deterministic error codes and
    expose structured ``litenpu_load_diag_t`` diagnostics through
    ``litenpu_model_load_buffer_ex()`` / ``litenpu_model_create_context_ex()``
    (with ``litenpu_model_get_load_diag()`` for loaded models), matching the
    internal runtime ``lp_load_diag_t`` required/available values and rollback
    guarantees. Public contexts reserve per-core ONCHIP while capacity is available
    and transparently fall back workspace storage to a DDR ARENA BO (deterministic
    device-memory charge) once all compatible cores are exhausted; direct runtime
    workspace admission keeps strict ``ONCHIP_OOM`` diagnostics when fallback is off.
  * No board/hardware profiling or kernel-path residency is exercised here.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = Path(get_build_dir("refactor", "P5", "TEST_RESIDENCY"))
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_PROBE_SRC = _WORK_DIR / "model_residency_probe.c"
_STATIC_CHECK_SRC = _WORK_DIR / "baremetal_pool_budget_check.c"
_STATIC_MULTICTX_SRC = _WORK_DIR / "baremetal_static_multictx_probe.c"

# Expected fixture properties asserted by the probe (named on the Python side too).
_ONCHIP_ARENA_BYTES = 64 * 1024
_ARENA_FAIL_ONCHIP_BYTES = 4096
_ONCHIP_OVER_REQUIRED_BYTES = 2 * _ONCHIP_ARENA_BYTES
_ONCHIP_CTX_REQUIRED_BYTES = 32 * 1024


def _find_cc() -> list[str]:
    """Return a host C compiler argv or fail loudly (never skip silently)."""
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise AssertionError(
                "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH "
                "(this suite must fail, not skip, without a compiler)"
            )
        argv = [cc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _build_micro_gemm_onnx() -> onnx.ModelProto:
    """Deterministic inline 2-layer INT8 QDQ GEMM model (micro_gemm fixture)."""
    rng = np.random.default_rng(102)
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

    def linear(src: str, tag: str, k: int, n: int, *, act: str | None) -> str:
        w_fp = (rng.standard_normal((k, n)) * 0.16).astype(np.float32)
        sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp = np.zeros((n,), dtype=np.int8)
        wq = np.clip(np.rint(w_fp / sc[None, :]) + zp[None, :], -127, 127).astype(np.int8)
        wqn = const(f"{tag}_wq", np.ascontiguousarray(wq.T))
        wsn = const(f"{tag}_ws", sc)
        wzn = const(f"{tag}_wz", zp)
        wdq = f"{tag}_wdq"
        nodes.append(helper.make_node("DequantizeLinear", [wqn, wsn, wzn], [wdq], axis=0, name=f"{tag}_dq"))
        b_i32 = rng.integers(-60, 61, size=(n,), dtype=np.int32)
        bs = (np.float64(0.035) * np.asarray(sc, dtype=np.float64)).astype(np.float32)
        bq = const(f"{tag}_bq", b_i32)
        bsn = const(f"{tag}_bs", bs)
        bzn = const(f"{tag}_bz", np.zeros((n,), dtype=np.int32))
        bdq = f"{tag}_bdq"
        nodes.append(helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], name=f"{tag}_bdql", axis=0))
        raw = f"{tag}_raw"
        nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        if act == "relu":
            r = f"{tag}_relu"
            nodes.append(helper.make_node("Relu", [raw], [r], name=r))
            return qdq(r, tag, 0.045, -128)
        return qdq(raw, tag, 0.045, 0)

    x = qdq("X", "in", 0.03, -6)
    h = linear(x, "fc0", 24, 24, act="relu")
    y = linear(h, "fc_out", 24, 12, act=None)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="param_gemm_out_id"))
    graph = helper.make_graph(
        nodes,
        "param_gemm_m1_k24_n12",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _write_fixtures() -> dict[str, object]:
    """Compile deterministic fixture packages under the build directory."""
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    model = _build_micro_gemm_onnx()
    cfg_main = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
    res_main = pb.compile_onnx_to_v6_package(model, hw_config=cfg_main)
    parsed_main = ps.parse_v6_package(res_main.pkg_bytes)
    pkg_main = res_main.pkg_bytes

    pkg_arena_fail = ps.build_v6_package(
        parsed_main.plan, total_onchip_bytes=_ARENA_FAIL_ONCHIP_BYTES
    )
    ps.parse_v6_package(pkg_arena_fail)

    cfg_onchip = HardwareConfig(
        features=HWFeature.FULL, onchip_arena_bytes=_ONCHIP_ARENA_BYTES
    )
    res_onchip = pb.compile_onnx_to_v6_package(model, hw_config=cfg_onchip)
    parsed_onchip = ps.parse_v6_package(res_onchip.pkg_bytes)
    onchip_req = int(parsed_onchip.plan_header.total_onchip_bytes)
    assert onchip_req > 0
    pkg_onchip = res_onchip.pkg_bytes
    pkg_onchip_over = ps.build_v6_package(
        parsed_onchip.plan, total_onchip_bytes=_ONCHIP_OVER_REQUIRED_BYTES
    )
    parsed_over = ps.parse_v6_package(pkg_onchip_over)
    assert int(parsed_over.plan_header.total_onchip_bytes) == _ONCHIP_OVER_REQUIRED_BYTES
    assert int(parsed_over.hw_geometry.onchip_arena_bytes) == _ONCHIP_ARENA_BYTES
    pkg_onchip_ctx = ps.build_v6_package(
        parsed_onchip.plan, total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES
    )
    parsed_ctx = ps.parse_v6_package(pkg_onchip_ctx)
    assert int(parsed_ctx.plan_header.total_onchip_bytes) == _ONCHIP_CTX_REQUIRED_BYTES
    assert int(parsed_ctx.hw_geometry.onchip_arena_bytes) == _ONCHIP_ARENA_BYTES

    paths = {
        "pkg0": _FIXTURE_DIR / "pkg_main.bin",
        "pkg_onchip": _FIXTURE_DIR / "pkg_onchip.bin",
        "pkg_onchip_over": _FIXTURE_DIR / "pkg_onchip_over.bin",
        "pkg_onchip_ctx": _FIXTURE_DIR / "pkg_onchip_ctx.bin",
        "pkg_arena_fail": _FIXTURE_DIR / "pkg_arena_fail.bin",
    }
    paths["pkg0"].write_bytes(pkg_main)
    paths["pkg_onchip"].write_bytes(pkg_onchip)
    paths["pkg_onchip_over"].write_bytes(pkg_onchip_over)
    paths["pkg_onchip_ctx"].write_bytes(pkg_onchip_ctx)
    paths["pkg_arena_fail"].write_bytes(pkg_arena_fail)
    return {
        **paths,
        "onchip_req": onchip_req,
        "onchip_over_req": _ONCHIP_OVER_REQUIRED_BYTES,
        "onchip_ctx_req": _ONCHIP_CTX_REQUIRED_BYTES,
        "arena_fail_req": _ARENA_FAIL_ONCHIP_BYTES,
    }


def _compile_jobs(
    cc: list[str],
    jobs: list[tuple[Path, Path, list[str]]],
    env: dict[str, str],
) -> list[tuple[Path, subprocess.CompletedProcess[str]]]:
    def _one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return obj, proc

    workers = min(8, len(jobs)) if jobs else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, jobs))


def _parse_driver_sources_mk() -> dict[str, list[Path]]:
    """Resolve explicit backend source paths from canonical ``driver/sources.mk``."""
    driver_dir = Path(get_driver_common_dir()).parent
    manifest = driver_dir / "sources.mk"
    if not manifest.is_file():
        raise AssertionError(f"driver source manifest missing: {manifest}")
    raw_vars: dict[str, str] = {}
    current: str | None = None
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        continued = line.endswith("\\")
        if continued:
            line = line[:-1].rstrip()
        stripped = line.strip()
        match = None
        if current is None:
            match = re.match(r"^([A-Za-z0-9_]+)\s*[:?+]?=\s*(.*)$", stripped)
        if match is not None:
            current = match.group(1)
            raw_vars[current] = match.group(2)
        elif current is not None:
            raw_vars[current] = (raw_vars[current] + " " + stripped).strip()
        if not continued:
            current = None
    resolved: dict[str, list[Path]] = {}
    for name, value in raw_vars.items():
        expanded = value.replace("$(LITENPU_DRIVER_DIR)", str(driver_dir))
        if "$(" in expanded or "*" in expanded:
            continue
        resolved[name] = [Path(tok) for tok in expanded.split() if tok]
    return resolved


def _resolve_probe_backend_sources() -> list[Path]:
    """Select mock backend + host platform hooks from canonical driver manifest."""
    manifest_vars = _parse_driver_sources_mk()
    mock_srcs = manifest_vars.get("LITENPU_DRIVER_BACKEND_MOCK_SRCS", [])
    prod_srcs = manifest_vars.get("LITENPU_DRIVER_BACKEND_PROD_SRCS", [])
    if not mock_srcs:
        raise AssertionError("sources.mk defines no mock backend sources")
    platform_marker = "int litenpu_get_default_platform_hooks("
    platform_srcs = [
        p
        for p in prod_srcs
        if p.is_file() and platform_marker in p.read_text(encoding="utf-8")
    ]
    if len(platform_srcs) != 1:
        raise AssertionError(
            "expected exactly one production backend source defining default platform hooks, "
            f"found {len(platform_srcs)}"
        )
    return [*mock_srcs, *platform_srcs]


def _compile_probe(cc: list[str], env: dict[str, str]) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())

    common_srcs = sorted(com_dir.glob("*.c"))
    if not common_srcs:
        raise AssertionError(f"no driver common sources found under {com_dir}")
    backend_srcs = _resolve_probe_backend_sources()
    for src in [*common_srcs, *backend_srcs]:
        if not src.is_file():
            raise AssertionError(f"required C source missing: {src}")

    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_PROBE_C, encoding="utf-8")

    common_base = [
        "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-O0",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    probe_flags = [
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
        "-O0",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    backend_flags = [
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
        "-O0",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    obj_dir = _WORK_DIR / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, Path, list[str]]] = [
        (_PROBE_SRC, obj_dir / "model_residency_probe.o", probe_flags)
    ]
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", common_base))
    for src in backend_srcs:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", backend_flags))

    last_error = ""
    for attempt in range(2):
        results = _compile_jobs(cc, jobs, env)
        failures = [
            f"compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            for (_, proc), src in zip(results, [job[0] for job in jobs])
            if proc.returncode != 0
        ]
        if failures:
            last_error = "\n".join(failures)
            if attempt == 0:
                # Other work packages may edit shared driver files concurrently.
                continue
            raise AssertionError(last_error)
        probe_bin = _WORK_DIR / "model_residency_probe"
        link = [
            *cc,
            "-pthread",
            *[str(obj) for obj, _ in results],
            "-lm",
            "-o",
            str(probe_bin),
        ]
        proc = subprocess.run(
            link,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0:
            return probe_bin
        last_error = f"probe link failed:\n{proc.stdout}{proc.stderr}"
        if attempt == 0:
            continue
    raise AssertionError(last_error)


def _compile_baremetal_static_check(cc: list[str], env: dict[str, str]) -> None:
    """Compile baremetal-profile runtime/session/context sources + pool budget check."""
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _STATIC_CHECK_SRC.write_text(_STATIC_CHECK_C, encoding="utf-8")
    flags = [
        "-std=c99",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        "-DLITENPU_FREESTANDING=1",
        "-ffreestanding",
        "-fno-builtin",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
    ]
    obj_dir = _WORK_DIR / "objs_baremetal"
    jobs = [
        (_STATIC_CHECK_SRC, obj_dir / "baremetal_pool_budget_check.o", flags),
        (com_dir / "litenpu_runtime.c", obj_dir / "litenpu_runtime.o", flags),
        (com_dir / "litenpu_context.c", obj_dir / "litenpu_context.o", flags),
        (com_dir / "litenpu_exec_core.c", obj_dir / "litenpu_exec_core.o", flags),
        (com_dir / "litenpu_exec_io.c", obj_dir / "litenpu_exec_io.o", flags),
        (com_dir / "litenpu_exec_shape_cache.c", obj_dir / "litenpu_exec_shape_cache.o", flags),
        (com_dir / "litenpu_exec_async.c", obj_dir / "litenpu_exec_async.o", flags),
        (com_dir / "litenpu_exec_error.c", obj_dir / "litenpu_exec_error.o", flags),
        (com_dir / "litenpu_model.c", obj_dir / "litenpu_model.o", flags),
        (com_dir / "litenpu_session.c", obj_dir / "litenpu_session.o", flags),
    ]
    last_error = ""
    for attempt in range(2):
        results = _compile_jobs(cc, jobs, env)
        failures = [
            f"baremetal static compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            for (_, proc), src in zip(results, [job[0] for job in jobs])
            if proc.returncode != 0
        ]
        if not failures:
            return
        last_error = "\n".join(failures)
        if attempt == 0:
            continue
    raise AssertionError(last_error)


_STATIC_MULTICTX_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_context.h"
#include "litenpu_runtime.h"
#include "litenpu_pool.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

#define MC_URI "mock://?cores=2&features=0x1f&base=0x200000000&device_local=0&onchip_kb=0"
#define MC_URI_ONCHIP "mock://?cores=2&features=0x1f&base=0x200000000&device_local=0&onchip_kb=64"
#define MC_MAX_BUF 4096u

static uint8_t *mc_read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void mc_make_view(
    litenpu_tensor_view_t   *view,
    void                    *data,
    const litenpu_io_info_t *info)
{
    uint32_t d;
    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = info->ndim;
    for (d = 0u; d < info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
}

static int mc_run_async_four(
    litenpu_context_t *ctxs[4],
    const litenpu_io_info_t *in_info,
    const litenpu_io_info_t *out_info,
    const uint8_t *in_bytes,
    const uint8_t *golden,
    size_t in_len,
    size_t out_len,
    const char *tag)
{
    static uint8_t in_buf[MC_MAX_BUF] __attribute__((aligned(64)));
    static uint8_t out_buf[4][MC_MAX_BUF] __attribute__((aligned(64)));
    litenpu_tensor_view_t in_views[4];
    litenpu_tensor_view_t out_views[4];
    litenpu_async_handle_t handles[4];
    litenpu_run_stats_t stats[4];
    uint32_t i;
    int rc;

    if (in_len > MC_MAX_BUF || out_len > MC_MAX_BUF) {
        fprintf(stderr, "FAIL %s: fixture too large\n", tag);
        return 1;
    }
    memcpy(in_buf, in_bytes, in_len);
    for (i = 0u; i < 4u; ++i) {
        memset(out_buf[i], 0xA5, out_len);
        memset(&handles[i], 0, sizeof(handles[i]));
        memset(&stats[i], 0, sizeof(stats[i]));
        mc_make_view(&in_views[i], in_buf, in_info);
        mc_make_view(&out_views[i], out_buf[i], out_info);
    }
    for (i = 0u; i < 4u; ++i) {
        rc = litenpu_context_run_async(ctxs[i], &in_views[i], 1u,
                                       &out_views[i], 1u, &handles[i]);
        CHECK(rc == LITENPU_OK && handles[i].handle_id != 0ULL,
              "static multi-context async submit");
    }
    for (i = 0u; i < 4u; ++i) {
        rc = litenpu_context_wait(ctxs[i], handles[i], 5000u, &stats[i]);
        CHECK(rc == LITENPU_OK, "static multi-context async wait");
        CHECK(stats[i].logical_ops > 0ULL && stats[i].hw_layers > 0u,
              "static multi-context async stats");
        CHECK(memcmp(out_buf[i], golden, out_len) == 0,
              "static multi-context 0-ULP output mismatch");
    }
    (void)tag;
    return 0;
}

int main(int argc, char **argv)
{
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctxs[5];
    litenpu_io_info_t in_info, out_info;
    litenpu_load_diag_t diag;
    litenpu_rt_model_t *rt;
    uint8_t *pkg_main = NULL, *pkg_onchip = NULL, *in_bytes = NULL, *golden = NULL;
    size_t pkg_main_len = 0u, pkg_onchip_len = 0u, in_len = 0u, gold_len = 0u;
    uint32_t cap = 0u, used = 0u;
    uint32_t i;
    int rc;

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <pkg_main> <pkg_onchip> <in> <golden>\n", argv[0]);
        return 2;
    }
    pkg_main = mc_read_file(argv[1], &pkg_main_len);
    pkg_onchip = mc_read_file(argv[2], &pkg_onchip_len);
    in_bytes = mc_read_file(argv[3], &in_len);
    golden = mc_read_file(argv[4], &gold_len);
    CHECK(pkg_main != NULL && pkg_onchip != NULL && in_bytes != NULL && golden != NULL,
          "read fixtures");

    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_uri(MC_URI, &dcfg, &dev);
    CHECK(rc == LITENPU_OK && dev != NULL, "open static mock device");
    CHECK(dev->hooks.host_alloc == NULL, "static profile requires host_alloc == NULL");
    CHECK(dev->pool == litenpu_pool_default(), "expected default static pool");

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mcfg.copy_pkg_blob = false;
    mcfg.enable_hw_baking = true;
    mcfg.timeout_ms = 5000u;
    rc = litenpu_model_load_buffer(dev, pkg_main, pkg_main_len, &mcfg, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load static model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "model rt initialized");
    CHECK(litenpu_rt_model_get_shared_templates(rt) != NULL && litenpu_rt_model_get_shared_templates_pool_slot(rt) >= 0 &&
          litenpu_rt_model_get_shared_templates_bytes(rt) == litenpu_rt_model_get_loaded(rt)->templates_bytes,
          "model-owned shared baked templates attached");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) ==
              LITENPU_OK && cap == 2u && used == 1u,
          "model template pool usage after load");

    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK,
          "input info");
    CHECK(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK,
          "output info");
    CHECK(in_info.byte_size == (uint32_t)in_len &&
          out_info.byte_size == (uint32_t)gold_len &&
          in_info.dtype == (uint8_t)LITENPU_DTYPE_INT8 &&
          out_info.dtype == (uint8_t)LITENPU_DTYPE_INT8,
          "fixture IO sizes/dtypes mismatch");

    for (i = 0u; i < 4u; ++i) {
        litenpu_context_cfg_t ccfg;
        ctxs[i] = NULL;
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.preferred_core = (i % 2u == 0u) ? 0u : 1u;
        ccfg.timeout_ms = 5000u;
        rc = litenpu_model_create_context(model, &ccfg, &ctxs[i]);
        CHECK(rc == LITENPU_OK && ctxs[i] != NULL, "create static context");
    }
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_CONTEXT, &cap, &used) ==
              LITENPU_OK && used == 4u, "context pool 4 used");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_SESSION, &cap, &used) ==
              LITENPU_OK && used == 4u, "session pool 4 used");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER, &cap, &used) ==
              LITENPU_OK && used == 4u, "runner pool 4 used");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) ==
              LITENPU_OK && used == 4u, "runner scratch pool 4 used");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) ==
              LITENPU_OK && used == 0u, "shared templates avoid runner desc buffers");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_STREAM_DESCS, &cap, &used) ==
              LITENPU_OK && used == 0u, "shared templates avoid runner stream buffers");

    ctxs[4] = NULL;
    litenpu_load_diag_init(&diag);
    rc = litenpu_model_create_context_ex(model, NULL, &ctxs[4], &diag);
    CHECK(rc == LITENPU_ERR_POOL_EXHAUSTED && ctxs[4] == NULL,
          "fifth static context must fail POOL_EXHAUSTED");
    CHECK(diag.code == rc && diag.cause == LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED,
          "fifth context diagnostic");
    if (ctxs[4] != NULL) litenpu_context_destroy(ctxs[4]);

    CHECK(mc_run_async_four(ctxs, &in_info, &out_info, in_bytes, golden,
                            in_len, gold_len, "main") == 0,
          "concurrent static four-context 0-ULP execution");
    CHECK(litenpu_rt_model_get_shared_templates(rt) != NULL, "shared templates retain after runs");

    for (i = 0u; i < 4u; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
    }
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_CONTEXT, &cap, &used) ==
              LITENPU_OK && used == 0u, "context pool released");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_SESSION, &cap, &used) ==
              LITENPU_OK && used == 0u, "session pool released");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER, &cap, &used) ==
              LITENPU_OK && used == 0u, "runner pool released");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_SCRATCH, &cap, &used) ==
              LITENPU_OK && used == 0u, "runner scratch pool released");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) ==
              LITENPU_OK && used == 1u, "model template still held by model");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) ==
              LITENPU_OK && used == 0u, "model template released on model destroy");
    litenpu_close(dev);
    dev = NULL;

    /* Address-dependent ONCHIP plan falls back to per-runner descriptors and remains multi-context. */
    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_uri(MC_URI_ONCHIP, &dcfg, &dev);
    CHECK(rc == LITENPU_OK && dev != NULL && dev->hooks.host_alloc == NULL,
          "reopen static mock device with onchip");
    rc = litenpu_model_load_buffer(dev, pkg_onchip, pkg_onchip_len, &mcfg, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load static onchip model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_get_onchip_required_bytes(rt) > 0ULL,
          "onchip fixture requirement missing");
    CHECK(litenpu_rt_model_get_shared_templates(rt) == NULL,
          "onchip model must not use context-independent shared templates");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK &&
          litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK,
          "onchip IO info");
    for (i = 0u; i < 2u; ++i) {
        litenpu_context_cfg_t ccfg;
        ctxs[i] = NULL;
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.preferred_core = i;
        ccfg.timeout_ms = 5000u;
        rc = litenpu_model_create_context(model, &ccfg, &ctxs[i]);
        CHECK(rc == LITENPU_OK && ctxs[i] != NULL, "onchip static context create");
    }
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_RUNNER_DESCS, &cap, &used) ==
              LITENPU_OK && used == 2u, "onchip fallback desc buffers claimed");
    CHECK(litenpu_pool_usage(dev->pool, LITENPU_POOL_MODEL_TEMPLATES, &cap, &used) ==
              LITENPU_OK && used == 0u, "onchip model leaves shared slot free");
    {
        static uint8_t onchip_in[MC_MAX_BUF] __attribute__((aligned(64)));
        static uint8_t onchip_out[MC_MAX_BUF] __attribute__((aligned(64)));
        litenpu_tensor_view_t iv, ov;
        CHECK(in_len <= MC_MAX_BUF && gold_len <= MC_MAX_BUF, "onchip fixture bounds");
        memcpy(onchip_in, in_bytes, in_len);
        memset(onchip_out, 0, gold_len);
        mc_make_view(&iv, onchip_in, &in_info);
        mc_make_view(&ov, onchip_out, &out_info);
        rc = litenpu_context_run(ctxs[0], &iv, 1u, &ov, 1u, NULL);
        CHECK(rc == LITENPU_OK, "onchip static context run");
        CHECK(memcmp(onchip_out, golden, gold_len) == 0, "onchip static 0-ULP mismatch");
    }
    for (i = 0u; i < 2u; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
    }
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    free(pkg_main);
    free(pkg_onchip);
    free(in_bytes);
    free(golden);
    printf("PASS baremetal_static_multictx\n");
    return 0;
}
"""


def _compile_static_multictx_probe(cc: list[str], env: dict[str, str]) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = _parse_driver_sources_mk().get("LITENPU_DRIVER_BACKEND_MOCK_SRCS", [])
    if not backend_srcs:
        raise AssertionError("sources.mk defines no mock backend sources")
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _STATIC_MULTICTX_SRC.write_text(_STATIC_MULTICTX_PROBE_C, encoding="utf-8")
    common_flags = [
        "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    probe_flags = [
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-pthread",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    obj_dir = _WORK_DIR / "objs_static_multictx"
    jobs: list[tuple[Path, Path, list[str]]] = [
        (_STATIC_MULTICTX_SRC, obj_dir / "static_multictx_probe.o", probe_flags)
    ]
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", common_flags))
    for src in backend_srcs:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", probe_flags))
    results = _compile_jobs(cc, jobs, env)
    for (obj, proc), (src, _, _) in zip(results, jobs):
        if proc.returncode != 0:
            raise AssertionError(
                f"static multictx compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            )
    bin_path = _WORK_DIR / "baremetal_static_multictx_probe"
    link = subprocess.run(
        [*cc, "-O1", "-pthread", "-o", str(bin_path),
         *[str(obj) for obj, _ in results], "-lm"],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if link.returncode != 0:
        raise AssertionError(
            f"static multictx link failed:\nSTDOUT:\n{link.stdout}\nSTDERR:\n{link.stderr}"
        )
    return bin_path


class TestModelResidency(unittest.TestCase):
    """Phase 5 model/context residency, admission, sharing, and isolation suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.work_dir = _WORK_DIR
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.cc = _find_cc()
        cls.env = get_tool_env(include_vivado=False)
        cls.env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        cls.env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        cls.fixtures = _write_fixtures()
        cls.probe_bin = _compile_probe(cls.cc, cls.env)

    @classmethod
    def tearDownClass(cls) -> None:
        # Keep generated artifacts under build/ for inspection; nothing to clean.
        pass

    def _run_probe(self, case: str) -> str:
        cmd = [
            str(self.probe_bin),
            case,
            str(self.fixtures["pkg0"]),
            str(self.fixtures["pkg_onchip"]),
            str(self.fixtures["pkg_onchip_over"]),
            str(self.fixtures["pkg_arena_fail"]),
            str(self.fixtures["onchip_req"]),
            str(self.fixtures["onchip_over_req"]),
            str(self.fixtures["arena_fail_req"]),
            str(self.fixtures["pkg_onchip_ctx"]),
            str(self.fixtures["onchip_ctx_req"]),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"model residency probe '{case}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"PASS {case}", proc.stdout)
        return proc.stdout

    def test_01_model_load_admission_diagnostics_and_oom(self) -> None:
        self._run_probe("admission")

    def test_02_multi_model_residency_no_implicit_eviction(self) -> None:
        self._run_probe("multi_model")

    def test_03_concurrent_load_admission_atomic_and_rollback(self) -> None:
        self._run_probe("concurrent_load")

    def test_04_model_owned_shared_bos_contexts_sessions_lifetime(self) -> None:
        self._run_probe("shared_model")

    def test_05_context_workspace_admission_diagnostics_rollback(self) -> None:
        self._run_probe("workspace_admission")

    def test_06_context_workspace_isolation_and_capacity(self) -> None:
        self._run_probe("workspace_isolation")
        self._run_probe("concurrent_workspace")

    def test_07_onchip_affinity_reservation_and_geometry_admission(self) -> None:
        self._run_probe("onchip")

    def test_08_baremetal_static_profile_compile_and_pool_budget(self) -> None:
        _compile_baremetal_static_check(self.cc, self.env)

    def test_09_baremetal_static_multicontext_shared_templates_0ulp(self) -> None:
        probe_bin = _compile_static_multictx_probe(self.cc, self.env)
        pkg_main = Path(self.fixtures["pkg0"]).read_bytes()
        cfg_main = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
        q_in = (np.arange(24, dtype=np.int16) * 3 - 17).astype(np.int8)
        emu = GoldenTileEmulator(pkg_main, hw_config=cfg_main)
        golden = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1).copy()
        self.assertEqual(golden.size, 12)
        in_path = self.work_dir / "static_multictx_in.bin"
        gold_path = self.work_dir / "static_multictx_gold.bin"
        in_path.write_bytes(q_in.tobytes())
        gold_path.write_bytes(golden.tobytes())
        proc = subprocess.run(
            [
                str(probe_bin),
                str(self.fixtures["pkg0"]),
                str(self.fixtures["pkg_onchip"]),
                str(in_path),
                str(gold_path),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Static multictx probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS baremetal_static_multictx", proc.stdout)

    def test_10_baremetal_static_multicontext_rv32_budget(self) -> None:
        env = get_tool_env(include_vivado=False)
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        rv_size = shutil.which("riscv64-unknown-elf-size", path=env.get("PATH"))
        if rv_gcc is None or rv_size is None:
            self.skipTest("riscv64-unknown-elf toolchain unavailable for RV32 budget check")
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        obj_dir = self.work_dir / "objs_rv32_budget"
        obj_dir.mkdir(parents=True, exist_ok=True)
        pool_obj = obj_dir / "litenpu_pool.o"
        flags = [
            "-march=rv32im",
            "-mabi=ilp32",
            "-ffreestanding",
            "-fno-builtin",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            "-DLITENPU_FREESTANDING=1",
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
        ]
        comp = subprocess.run(
            [rv_gcc, *flags, "-c", str(com_dir / "litenpu_pool.c"), "-o", str(pool_obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            comp.returncode,
            0,
            f"RV32 litenpu_pool.c compile failed:\n{comp.stdout}\n{comp.stderr}",
        )
        sz = subprocess.run(
            [rv_size, "-A", str(pool_obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(sz.returncode, 0, f"RV32 size failed:\n{sz.stderr}")
        bss_bytes = 0
        data_bytes = 0
        saw_bss = False
        for line in sz.stdout.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            name = parts[0]
            try:
                size = int(parts[1], 0)
            except ValueError:
                continue
            if name in (".bss", ".sbss"):
                bss_bytes += size
                saw_bss = True
            elif name in (".data", ".sdata") or name.startswith(".data."):
                data_bytes += size
        self.assertTrue(saw_bss, f"missing .bss in size output:\n{sz.stdout}")
        total_static = bss_bytes + data_bytes
        # Production assert includes `sizeof(litenpu_pool_default_state)` (in .data).
        self.assertLessEqual(
            total_static,
            655360,
            f"RV32 static pool backing .bss={bss_bytes} + .data={data_bytes}="
            f"{total_static} exceeds 640 KiB budget",
        )
        self.assertGreater(
            bss_bytes, 500000, f"unexpectedly small static pool .bss={bss_bytes}"
        )
        # Compile the changed runner split/context/exec-core owner/model/runtime units freestanding RV32 too.
        for stem in ("litenpu_runner", "litenpu_runner_io",
                     "litenpu_runner_templates", "litenpu_runner_kg",
                     "litenpu_runner_async", "litenpu_runner_rows",
                     "litenpu_context", "litenpu_exec_core",
                     "litenpu_exec_io", "litenpu_exec_shape_cache",
                     "litenpu_exec_async", "litenpu_exec_error",
                     "litenpu_model", "litenpu_runtime"):
            src_path = com_dir / (stem + ".c")
            obj = obj_dir / (stem + ".o")
            c = subprocess.run(
                [
                    rv_gcc,
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-ffreestanding",
                    "-fno-builtin",
                    "-std=c99",
                    "-O1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-error=maybe-uninitialized",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    "-DLITENPU_FREESTANDING=1",
                    f"-I{inc_dir}",
                    f"-I{int_dir}",
                    f"-I{com_dir}",
                    "-c",
                    str(src_path),
                    "-o",
                    str(obj),
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                c.returncode,
                0,
                f"RV32 {stem} compile failed:\n{c.stdout}\n{c.stderr}",
            )


_STATIC_CHECK_C = r"""
#include "litenpu_runtime.h"

#if defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ <= 4)
#define PROBE_STATIC_POOL_BUDGET_BYTES 16384u
#else
#define PROBE_STATIC_POOL_BUDGET_BYTES 18432u
#endif

LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_MAX_DEVICES == 1u, probe_bm_devices);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_BO_SLOTS == 64u, probe_bm_bo_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_JOB_SLOTS == 32u, probe_bm_job_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_QUEUE_CAP == 4u, probe_bm_def_queue);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_DESC_CAP == 0u, probe_bm_def_desc);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_MAX_SLOTS == 4u, probe_bm_runner_slots);
LITENPU_STATIC_ASSERT(LITENPU_CONTEXT_STATIC_CONTEXTS == 4u, probe_bm_contexts);
LITENPU_STATIC_ASSERT(LITENPU_SESSION_STATIC_SESSIONS == 4u, probe_bm_sessions);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_DESC_CAP == 512u, probe_bm_desc_cap);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_STREAM_CAP == 512u, probe_bm_stream_cap);
LITENPU_STATIC_ASSERT(LITENPU_RUNNER_STATIC_SCRATCH_BYTES == 22528u, probe_bm_scratch);
LITENPU_STATIC_ASSERT(LITENPU_POOL_STATIC_BUDGET_BYTES == 655360u, probe_bm_pool_budget);
LITENPU_STATIC_ASSERT(
    sizeof(struct litenpu_device) +
        (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t) +
        (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t) <=
        PROBE_STATIC_POOL_BUDGET_BYTES,
    probe_bm_static_budget
);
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
    probe_bm_full_pool_backing_budget
);
LITENPU_STATIC_ASSERT(LITENPU_RT_MAX_SLOTS >= 6u, probe_rt_slots_cover_canonical_six);

int litenpu_probe_baremetal_pool_budget_anchor(void);
int litenpu_probe_baremetal_pool_budget_anchor(void)
{
    return 0;
}
"""


_PROBE_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_context.h"

/* Result / Argument Constants ------------------------------------------------------------------ */

#define PROBE_RESULT_OK                 0
#define PROBE_RESULT_FAIL               1
#define PROBE_EXPECTED_ARGC             11
#define PROBE_ARG_CASE                  1
#define PROBE_ARG_PKG0                  2
#define PROBE_ARG_PKG_ONCHIP            3
#define PROBE_ARG_PKG_ONCHIP_OVER       4
#define PROBE_ARG_PKG_ARENA_FAIL        5
#define PROBE_ARG_EXP_ONCHIP            6
#define PROBE_ARG_EXP_ONCHIP_OVER       7
#define PROBE_ARG_EXP_ARENA_FAIL        8
#define PROBE_ARG_PKG_ONCHIP_CTX        9
#define PROBE_ARG_EXP_ONCHIP_CTX        10

/* Sizes / Capacities / Allocator Constants ----------------------------------------------------- */

#define PROBE_GENEROUS_VRAM             (8ULL * 1024ULL * 1024ULL)
#define PROBE_ONCHIP_KB                 64u
#define PROBE_ONCHIP_BYTES              ((uint64_t)PROBE_ONCHIP_KB * 1024ULL)
#define PROBE_CORES_ONE                 1u
#define PROBE_CORES_TWO                 2u
#define PROBE_CORE_ZERO                 0u
#define PROBE_CORE_ONE                  1u
#define PROBE_BAD_PREFERRED_CORE        2u
#define PROBE_MODEL_SLACK_PAD_BYTES     ((uint64_t)LITENPU_ALIGN_BYTES * 4ULL)
#define PROBE_MAX_TRACKED_BOS           128u
#define PROBE_MAX_WS_BOS                8u
#define PROBE_CONCURRENT_THREADS        8u
#define PROBE_CONCURRENT_CAP_ONE        1u
#define PROBE_CONCURRENT_CAP_TWO        2u
#define PROBE_CONCURRENT_ROUNDS         10u
#define PROBE_WORKSPACE_CONCURRENT_ROUNDS 5u
#define PROBE_CONTEXTS_SHARED           4u
#define PROBE_SESSIONS_SHARED           2u
#define PROBE_GENEROUS_WORKSPACES       24u
#define PROBE_STATIC_POOL_MAX_BOS       64u
#define PROBE_STATIC_SCRATCH_SMALL_BYTES 1u
#define PROBE_STATIC_SCRATCH_BUF_BYTES  1024u
#define PROBE_MEM_PATTERN               0xA5u
#define PROBE_FNV_OFFSET_BASIS          14695981039346656037ULL
#define PROBE_FNV_PRIME                 1099511628211ULL
#define PROBE_COUNT_ZERO                0u
#define PROBE_COUNT_ONE                 1u
#define PROBE_LOOP_ZERO                 0u
#define PROBE_INDEX_LAST                1u
#define PROBE_ZERO_U64                  0ULL

/* Mock Backend Configuration Constants --------------------------------------------------------- */

#define PROBE_MOCK_URI                  "mock://"
#define PROBE_MOCK_DEV_MEM_SHARED       0u
#define PROBE_MOCK_ENABLE_IRQS          0u
#define PROBE_MOCK_DMA_BYTES            16u

static const char *g_cur_case = "init";

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s line %d: %s\n", g_cur_case, __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

#define CHECK_FREE(dev, expected, msg) \
    do { \
        litenpu_device_info_t _info; \
        memset(&_info, 0, sizeof(_info)); \
        CHECK(litenpu_get_device_info((dev), &_info) == LITENPU_OK, \
              "litenpu_get_device_info failed"); \
        CHECK(_info.mem_free_bytes == (uint64_t)(expected), (msg)); \
    } while (0)

#define CHECK_BO_COUNT(dev, expected, msg) \
    do { \
        uint32_t _n = probe_active_bo_count((dev)); \
        CHECK(_n == (uint32_t)(expected), (msg)); \
    } while (0)

/* Fixture Paths & Expected Package Constants --------------------------------------------------- */

typedef struct {
    const char *pkg0;
    const char *pkg_onchip;
    const char *pkg_onchip_over;
    const char *pkg_arena_fail;
    const char *pkg_onchip_ctx;
    uint64_t    exp_onchip_req;
    uint64_t    exp_onchip_over_req;
    uint64_t    exp_arena_fail_req;
    uint64_t    exp_onchip_ctx_req;
} probe_args_t;

/* Measured Fixture Metrics --------------------------------------------------------------------- */

typedef struct {
    uint64_t ring_used_bytes;
    uint64_t model_req;
    uint64_t loader_req;
    uint64_t ws_req;
    uint32_t model_bo_count;
    uint32_t ws_bo_count;
    uint32_t slot_count;
    uint32_t model_space_mask;
    uint32_t ws_space_mask;
    uint64_t onchip_req;
} probe_metrics_t;

/* BO Tracking / Snapshot Helpers --------------------------------------------------------------- */

typedef struct {
    litenpu_bo_t *bo;
    uint64_t      dev_addr;
    uint64_t      alloc_bytes;
} probe_track_bo_t;

typedef struct {
    uint32_t      slot;
    litenpu_bo_t *bo;
    uint64_t      dev_addr;
    uint64_t      size_bytes;
    uint64_t      hash;
} probe_model_snap_t;

/* File / Hashing Helpers ----------------------------------------------------------------------- */

static uint8_t *probe_read_file(const char *path, size_t *len_out)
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

static uint64_t probe_hash_bytes(const void *ptr, size_t len)
{
    const uint8_t *p = (const uint8_t *)ptr;
    uint64_t h = PROBE_FNV_OFFSET_BASIS;
    size_t i;
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= PROBE_FNV_PRIME;
    }
    return h;
}

/* Mock Device Open Helpers --------------------------------------------------------------------- */

static int probe_open_mock_ex(
    litenpu_device_t **dev_out,
    uint32_t           cores,
    uint64_t           vram_bytes,
    uint32_t           onchip_kb,
    bool               zero_onchip,
    litenpu_bo_t      *bo_slots,
    uint32_t           bo_slot_cap)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;

    *dev_out = NULL;
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = cores;
    mcfg.vram_bytes = vram_bytes;
    mcfg.use_zero_onchip = zero_onchip;
    if (!zero_onchip) {
        mcfg.onchip_kb = onchip_kb;
    }
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = PROBE_MOCK_DEV_MEM_SHARED;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = (uint32_t)LITENPU_FEAT_FULL;

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = (PROBE_MOCK_ENABLE_IRQS != 0u);
    dcfg.backend_cfg = &mcfg;
    if (bo_slots != NULL) {
        dcfg.pools.bo_slots = bo_slots;
        dcfg.pools.bo_slot_cap = bo_slot_cap;
    }
    return litenpu_open_uri(PROBE_MOCK_URI, &dcfg, dev_out);
}

/* Model Load Helpers --------------------------------------------------------------------------- */

static int probe_load_model_bytes(
    litenpu_device_t          *dev,
    const uint8_t             *pkg,
    size_t                     pkg_len,
    uint32_t                   preferred_core,
    bool                       copy_blob,
    litenpu_model_t          **model_out)
{
    litenpu_model_cfg_t cfg;
    litenpu_model_cfg_init_default(&cfg);
    cfg.preferred_core = preferred_core;
    cfg.copy_pkg_blob = copy_blob;
    return litenpu_model_load_buffer(dev, pkg, pkg_len, &cfg, model_out);
}

static int probe_load_model_file(
    litenpu_device_t          *dev,
    const char                *path,
    uint32_t                   preferred_core,
    bool                       copy_blob,
    litenpu_model_t          **model_out)
{
    uint8_t *pkg;
    size_t pkg_len;
    int rc;

    *model_out = NULL;
    pkg = probe_read_file(path, &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        free(pkg);
        return LITENPU_ERR_IO;
    }
    rc = probe_load_model_bytes(dev, pkg, pkg_len, preferred_core, copy_blob, model_out);
    free(pkg);
    return rc;
}

/* BO Metadata Scan / Active Accounting --------------------------------------------------------- */

static uint32_t probe_collect_active_bos(
    const litenpu_device_t *dev,
    probe_track_bo_t       *out,
    uint32_t                cap)
{
    uint32_t n = 0u;
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u) {
                    if (n >= cap) {
                        return cap + 1u;
                    }
                    out[n].bo = (litenpu_bo_t *)bo;
                    out[n].dev_addr = bo->dev_addr;
                    out[n].alloc_bytes = bo->alloc_bytes;
                    ++n;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u) {
                if (n >= cap) {
                    return cap + 1u;
                }
                out[n].bo = (litenpu_bo_t *)bo;
                out[n].dev_addr = bo->dev_addr;
                out[n].alloc_bytes = bo->alloc_bytes;
                ++n;
            }
        }
    }
    return n;
}

static uint32_t probe_active_bo_count(const litenpu_device_t *dev)
{
    uint32_t n = 0u;
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u) {
                    ++n;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u) {
                ++n;
            }
        }
    }
    return n;
}

static bool probe_bo_is_active(const litenpu_device_t *dev, const litenpu_bo_t *bo)
{
    uint32_t i;
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *cur = &chunk->slots[i];
                if (cur->in_use != 0u && cur == bo) {
                    return true;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *cur = &dev->bo_slots[i];
            if (cur->in_use != 0u && cur == bo) {
                return true;
            }
        }
    }
    return false;
}

static bool probe_ranges_overlap(uint64_t a0, uint64_t alen, uint64_t b0, uint64_t blen)
{
    return (a0 < (b0 + blen)) && (b0 < (a0 + alen));
}

/*
 * BO address namespace comparison: ONCHIP BO addresses are per-core offsets
 * (different owner cores are independent namespaces), and ONCHIP space offsets
 * never alias non-ONCHIP device ranges.
 */
static bool probe_bos_overlap(
    const litenpu_bo_t *a,
    uint64_t            a0,
    uint64_t            alen,
    const litenpu_bo_t *b,
    uint64_t            b0,
    uint64_t            blen)
{
    bool a_onchip;
    bool b_onchip;

    if (a == NULL || b == NULL) {
        return probe_ranges_overlap(a0, alen, b0, blen);
    }
    a_onchip = (a->space_id == (uint8_t)LITENPU_SPACE_ONCHIP);
    b_onchip = (b->space_id == (uint8_t)LITENPU_SPACE_ONCHIP);
    if (a_onchip != b_onchip) {
        return false;
    }
    if (a_onchip && a->owner_core != b->owner_core) {
        return false;
    }
    return probe_ranges_overlap(a0, alen, b0, blen);
}

static int probe_check_active_bos_disjoint(const litenpu_device_t *dev)
{
    probe_track_bo_t all[PROBE_MAX_TRACKED_BOS];
    uint32_t n = probe_collect_active_bos(dev, all, PROBE_MAX_TRACKED_BOS);
    uint32_t i;
    uint32_t j;
    CHECK(n <= PROBE_MAX_TRACKED_BOS, "too many active BOs to track");
    for (i = 0u; i < n; ++i) {
        CHECK(all[i].bo->is_subview == 0u, "unexpected subview BO in residency test");
        for (j = (i + 1u); j < n; ++j) {
            CHECK(!probe_bos_overlap(all[i].bo, all[i].dev_addr, all[i].alloc_bytes,
                                     all[j].bo, all[j].dev_addr, all[j].alloc_bytes),
                  "active BO device ranges overlap");
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_record_new_bos(
    const litenpu_device_t *dev,
    const probe_metrics_t  *m,
    probe_track_bo_t       *known,
    uint32_t               *known_n,
    uint32_t                expected_new_count,
    probe_track_bo_t       *new_out)
{
    probe_track_bo_t all[PROBE_MAX_TRACKED_BOS];
    uint32_t all_n = probe_collect_active_bos(dev, all, PROBE_MAX_TRACKED_BOS);
    uint32_t new_n = 0u;
    uint32_t i;
    uint32_t k;

    CHECK(all_n <= PROBE_MAX_TRACKED_BOS, "too many active BOs");
    for (i = 0u; i < all_n; ++i) {
        bool found = false;
        uint32_t space_id;
        for (k = 0u; k < *known_n; ++k) {
            if (known[k].bo == all[i].bo) {
                found = true;
                break;
            }
        }
        if (found) {
            continue;
        }
        CHECK(new_n < expected_new_count, "unexpected extra BO allocated");
        CHECK(all[i].bo->is_subview == 0u && all[i].bo->is_imported == 0u,
              "new BO is not a root allocation");
        space_id = (uint32_t)all[i].bo->space_id;
        CHECK((m->ws_space_mask & (1u << space_id)) != 0u,
              "workspace BO uses a non-workspace buffer space");
        CHECK((m->model_space_mask & (1u << space_id)) == 0u,
              "workspace BO uses a model-owned buffer space");
        for (k = 0u; k < *known_n; ++k) {
            CHECK(!probe_bos_overlap(all[i].bo, all[i].dev_addr, all[i].alloc_bytes,
                                     known[k].bo, known[k].dev_addr, known[k].alloc_bytes),
                  "new workspace BO overlaps an existing BO");
        }
        CHECK(new_n < PROBE_MAX_WS_BOS, "workspace BO count exceeds probe capacity");
        if (new_out != NULL) {
            new_out[new_n] = all[i];
        }
        ++new_n;
        CHECK(*known_n < PROBE_MAX_TRACKED_BOS, "tracked BO table full");
        known[*known_n] = all[i];
        ++(*known_n);
    }
    CHECK(new_n == expected_new_count, "unexpected number of new workspace BOs");
    CHECK(*known_n == all_n, "active BO accounting mismatch");
    return PROBE_RESULT_OK;
}

/* Model BO Snapshot / Verification ------------------------------------------------------------- */

static int probe_snapshot_model_bos(
    const litenpu_rt_model_t *rt,
    probe_model_snap_t       *snaps,
    uint32_t                 *count_out)
{
    uint32_t n = 0u;
    uint32_t i;

    for (i = 0u; i < litenpu_rt_model_slot_count(rt); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        CHECK(s != NULL, "model slot missing");
        if (!litenpu_rt_owner_is_model_owned(s->owner_class)) {
            continue;
        }
        CHECK(s->bo != NULL, "model-owned slot has no BO");
        CHECK(s->bo->in_use == 1u, "model BO not active");
        CHECK(s->bo->pin_count == 0u, "model BO unexpectedly pinned");
        CHECK(s->bo->is_subview == 0u && s->bo->is_imported == 0u,
              "model BO is not a root allocation");
        CHECK(s->bo->host_ptr != NULL, "model BO host pointer is NULL");
        CHECK(s->bo->partition == s->space_id, "model BO partition mismatch");
        CHECK(n < PROBE_MAX_WS_BOS, "too many model BOs");
        snaps[n].slot = i;
        snaps[n].bo = s->bo;
        snaps[n].dev_addr = s->bo->dev_addr;
        snaps[n].size_bytes = s->bo->size_bytes;
        snaps[n].hash = probe_hash_bytes(s->bo->host_ptr, (size_t)s->bo->size_bytes);
        ++n;
    }
    *count_out = n;
    return PROBE_RESULT_OK;
}

static int probe_verify_model_snaps(
    const litenpu_rt_model_t *rt,
    const probe_model_snap_t *snaps,
    uint32_t                  count)
{
    uint32_t i;
    for (i = 0u; i < count; ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, snaps[i].slot);
        CHECK(s != NULL && s->bo == snaps[i].bo, "model BO pointer changed");
        CHECK(s->bo->in_use == 1u, "model BO was freed unexpectedly");
        CHECK(s->bo->pin_count == 0u, "model BO pin leaked");
        CHECK(s->bo->dev_addr == snaps[i].dev_addr, "model BO device address changed");
        CHECK(s->bo->size_bytes == snaps[i].size_bytes, "model BO size changed");
        CHECK(probe_hash_bytes(s->bo->host_ptr, (size_t)s->bo->size_bytes) == snaps[i].hash,
              "model BO contents changed");
    }
    return PROBE_RESULT_OK;
}

/* Fixture Measurement (fresh generous device) -------------------------------------------------- */

static int probe_measure_pkg(
    const char       *pkg_path,
    uint32_t          onchip_kb,
    bool              zero_onchip,
    probe_metrics_t  *m)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_load_diag_t pdiag;
    uint64_t ring_used;
    uint32_t i;
    int rc;

    memset(m, 0, sizeof(*m));
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, PROBE_GENEROUS_VRAM,
                            onchip_kb, zero_onchip, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open generous mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "device info base");
    CHECK(info_base.mem_free_bytes <= info_base.mem_total_bytes, "bad free/total");
    ring_used = info_base.mem_total_bytes - info_base.mem_free_bytes;
    m->ring_used_bytes = ring_used;

    rc = probe_load_model_file(dev, pkg_path, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load fixture model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "runtime model not initialized");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "device info model");

    m->model_req = litenpu_rt_model_get_model_bo_required_bytes(rt);
    m->loader_req = litenpu_rt_model_get_loaded(rt)->model_resident_bytes;
    m->onchip_req = litenpu_rt_model_get_onchip_required_bytes(rt);
    m->slot_count = litenpu_rt_model_slot_count(rt);
    CHECK(m->model_req > 0u && m->loader_req >= m->model_req, "bad model byte metrics");
    CHECK(info_base.mem_free_bytes - info_model.mem_free_bytes == m->model_req,
          "model BO residency charge mismatch");
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    CHECK(litenpu_model_get_load_diag(model, &pdiag) == LITENPU_OK,
          "public model get_load_diag failed");
    CHECK(pdiag.code == LITENPU_OK &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE,
          "public loaded-model diag code/cause mismatch");
    CHECK(pdiag.required_bytes == m->model_req,
          "public loaded-model diag required mismatch");

    for (i = 0u; i < litenpu_rt_model_slot_count(rt); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        CHECK(s != NULL, "model slot lookup failed");
        if (litenpu_rt_owner_is_model_owned(s->owner_class)) {
            CHECK(s->bo != NULL, "model slot BO missing");
            ++m->model_bo_count;
            m->model_space_mask |= (1u << (uint32_t)s->space_id);
        } else {
            m->ws_space_mask |= (1u << (uint32_t)s->space_id);
        }
    }

    litenpu_rt_workspace_cfg_init_default(&wcfg);
    memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
    wcfg.sync_state = &ws_sync;
    rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws), "measure workspace init");
    m->ws_req = litenpu_rt_workspace_required_bytes(&ws);
    CHECK(m->ws_req > 0u, "workspace requirement zero");
    for (i = 0u; i < litenpu_rt_workspace_get_slot_count(&ws); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_workspace_get_slot(&ws, i);
        CHECK(s != NULL, "workspace slot missing");
        if (s->bo != NULL) {
            ++m->ws_bo_count;
            CHECK(s->space_id <= 31u, "workspace space id out of range");
            CHECK((m->ws_space_mask & (1u << (uint32_t)s->space_id)) != 0u,
                  "workspace BO space not in workspace mask");
            CHECK((m->model_space_mask & (1u << (uint32_t)s->space_id)) == 0u,
                  "workspace BO space overlaps model mask");
        }
    }
    CHECK(m->ws_bo_count > 0u, "workspace allocated no BOs");
    litenpu_rt_workspace_fini(&ws);

    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info after ws fini");
    CHECK(info_model.mem_free_bytes == info_base.mem_free_bytes - m->model_req,
          "workspace fini leaked device memory");
    litenpu_model_destroy(model);
    CHECK_FREE(dev, info_base.mem_free_bytes, "model destroy did not restore memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "model destroy leaked BO metadata");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

static uint64_t probe_generous_vram_for(const probe_metrics_t *m)
{
    return m->ring_used_bytes + m->loader_req +
           ((uint64_t)PROBE_GENEROUS_WORKSPACES * m->ws_req) + m->model_req;
}

/* Case 1: Model Load Admission Diagnostics / OOM / Pool / On-Chip ------------------------------ */

static int probe_test_admission(const probe_args_t *a)
{
    probe_metrics_t m;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_model_cfg_t rcfg;
    litenpu_device_info_t info_base;
    const lp_load_diag_t *diag;
    litenpu_load_diag_t pdiag;
    litenpu_model_cfg_t mcfg;
    uint8_t *pkg0 = NULL;
    size_t pkg0_len = 0u;
    uint8_t *pkg_arena = NULL;
    size_t pkg_arena_len = 0u;
    uint64_t vram;
    uint64_t free_before;
    int rc;

    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    CHECK(m.model_bo_count >= 2u, "fixture must own at least 2 model BOs");
    CHECK(m.model_req > 1u, "model requirement too small");
    CHECK(a->exp_arena_fail_req > 0u, "arena fail expectation zero");

    pkg0 = probe_read_file(a->pkg0, &pkg0_len);
    CHECK(pkg0 != NULL && pkg0_len > 0u, "read pkg0");

    /* 1a. Public + internal model load admission OOM with required/available diagnostics. */
    vram = m.ring_used_bytes + m.model_req - 1u;
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open OOM mock device");
    CHECK_FREE(dev, m.model_req - 1u, "constrained device free mismatch");

    model = NULL;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, pkg0, pkg0_len, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_NO_MEM, "public model load OOM must return NO_MEM");
    CHECK(model == NULL, "failed public model load returned non-NULL handle");
    CHECK(pdiag.code == LITENPU_ERR_NO_MEM, "public model OOM diag code mismatch");
    CHECK(pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM,
          "public model OOM diag cause mismatch");
    CHECK(strcmp(litenpu_load_diag_cause_name(pdiag.cause), "device_oom") == 0,
          "public model OOM cause name mismatch");
    CHECK(pdiag.required_bytes == m.loader_req,
          "public model OOM diag required mismatch");
    CHECK(pdiag.available_bytes == m.model_req - 1u,
          "public model OOM diag available mismatch");
    CHECK_FREE(dev, m.model_req - 1u, "failed model load mutated device memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "failed model load leaked BO metadata");

    /* Existing code-point API stays intact and rolls back identically. */
    model = NULL;
    rc = probe_load_model_bytes(dev, pkg0, pkg0_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_ERR_NO_MEM && model == NULL,
          "legacy public load OOM semantics changed");
    CHECK_FREE(dev, m.model_req - 1u, "legacy failed model load mutated device memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "legacy failed model load leaked BO metadata");

    /* Public package-validation failure diagnostic is populated and resets cleanly. */
    {
        uint8_t bad_pkg[4] = { 0u, 0u, 0u, 0u };
        model = NULL;
        memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
        rc = litenpu_model_load_buffer_ex(dev, bad_pkg, sizeof(bad_pkg), &mcfg, &model, &pdiag);
        CHECK(rc == LITENPU_ERR_PKG_TRUNCATED,
              "public truncated package rc mismatch");
        CHECK(model == NULL, "truncated public load returned non-NULL model");
        CHECK(pdiag.code == rc && pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_PACKAGE,
              "public package failure diag code/cause mismatch");
        CHECK_FREE(dev, m.model_req - 1u, "truncated public load mutated memory");
        CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "truncated public load leaked BOs");
    }

    /* NULL out-parameters populate the public diagnostic without dereferencing. */
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, pkg0, pkg0_len, &mcfg, NULL, &pdiag);
    CHECK(rc == LITENPU_ERR_NULL_PTR &&
          pdiag.code == LITENPU_ERR_NULL_PTR &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT,
          "public NULL-arg diag mismatch");
    CHECK_FREE(dev, m.model_req - 1u, "NULL-arg public load mutated memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "NULL-arg public load leaked BOs");

    memset(&rt, PROBE_MEM_PATTERN, sizeof(rt));
    litenpu_rt_model_cfg_init_default(&rcfg);
    rcfg.copy_pkg_blob = true;
    rc = litenpu_rt_model_init(&rt, dev, pkg0, pkg0_len, &rcfg);
    CHECK(rc == LITENPU_ERR_NO_MEM, "runtime model init OOM must return NO_MEM");
    diag = litenpu_rt_model_get_diag(&rt);
    CHECK(diag != NULL, "runtime model diag missing");
    CHECK(diag->code == LITENPU_ERR_NO_MEM, "runtime model diag code mismatch");
    CHECK(diag->required_bytes == m.loader_req, "runtime model diag required mismatch");
    CHECK(diag->available_bytes == m.model_req - 1u, "runtime model diag available mismatch");
    CHECK_FREE(dev, m.model_req - 1u, "runtime model OOM mutated device memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "runtime model OOM leaked BO metadata");
    litenpu_close(dev);
    dev = NULL;

    /* 1b. Static BO-pool exhaustion mid-model-load must roll back partial BOs. */
    {
        litenpu_bo_t slots[PROBE_STATIC_POOL_MAX_BOS];
        uint32_t cap = m.model_bo_count - 1u;
        CHECK(cap >= 1u && cap <= PROBE_STATIC_POOL_MAX_BOS, "bad static BO pool cap");
        vram = probe_generous_vram_for(&m);
        rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, slots, cap);
        CHECK(rc == LITENPU_OK && dev != NULL, "open static-pool mock device");
        CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info static pool");
        free_before = info_base.mem_free_bytes;

        model = NULL;
        memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
        rc = litenpu_model_load_buffer_ex(dev, pkg0, pkg0_len, &mcfg, &model, &pdiag);
        CHECK(rc == LITENPU_ERR_POOL_EXHAUSTED,
              "public model load exhausted BO pool must return POOL_EXHAUSTED");
        CHECK(model == NULL, "failed POOL_EXHAUSTED load returned non-NULL model");
        CHECK(pdiag.code == LITENPU_ERR_POOL_EXHAUSTED &&
              pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED,
              "public model pool-exhaustion diag mismatch");
        CHECK(pdiag.required_bytes == m.model_req,
              "public model pool diag required mismatch");
        CHECK(pdiag.available_bytes <= free_before,
              "public model pool diag available invalid");
        CHECK_FREE(dev, free_before, "POOL_EXHAUSTED public load did not roll back BO memory");
        CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "POOL_EXHAUSTED public load leaked BOs");

        memset(&rt, PROBE_MEM_PATTERN, sizeof(rt));
        litenpu_rt_model_cfg_init_default(&rcfg);
        rcfg.copy_pkg_blob = true;
        rc = litenpu_rt_model_init(&rt, dev, pkg0, pkg0_len, &rcfg);
        CHECK(rc == LITENPU_ERR_POOL_EXHAUSTED,
              "runtime model init BO pool exhaustion must return POOL_EXHAUSTED");
        diag = litenpu_rt_model_get_diag(&rt);
        CHECK(diag != NULL, "runtime model pool diag missing");
        CHECK(diag->code == LITENPU_ERR_POOL_EXHAUSTED, "runtime model pool diag code mismatch");
        CHECK(diag->required_bytes == m.model_req, "runtime model pool diag required mismatch");
        CHECK(diag->available_bytes <= free_before, "runtime model pool diag available invalid");
        CHECK_FREE(dev, free_before, "runtime model pool failure did not roll back BO memory");
        CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "runtime model pool failure leaked BOs");
        litenpu_close(dev);
        dev = NULL;
    }

    /* 1c. On-chip admission failure with required/available on-chip diagnostic. */
    pkg_arena = probe_read_file(a->pkg_arena_fail, &pkg_arena_len);
    CHECK(pkg_arena != NULL && pkg_arena_len > 0u, "read arena-fail fixture");
    vram = probe_generous_vram_for(&m);
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open onchip-fail mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info onchip-fail");
    free_before = info_base.mem_free_bytes;

    model = NULL;
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, pkg_arena, pkg_arena_len, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL,
          "public model load over on-chip budget must return ARENA_TOO_SMALL");
    CHECK(model == NULL, "ARENA_TOO_SMALL load returned non-NULL model");
    CHECK(pdiag.code == LITENPU_ERR_ARENA_TOO_SMALL &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM,
          "public model onchip diag code/cause mismatch");
    CHECK(pdiag.required_onchip_bytes == (uint32_t)a->exp_arena_fail_req,
          "public model onchip required mismatch");
    CHECK(pdiag.available_onchip_bytes == (uint32_t)PROBE_ZERO_U64,
          "public model onchip available mismatch");
    CHECK_FREE(dev, free_before, "ARENA_TOO_SMALL public load mutated memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "ARENA_TOO_SMALL public load leaked BOs");

    memset(&rt, PROBE_MEM_PATTERN, sizeof(rt));
    litenpu_rt_model_cfg_init_default(&rcfg);
    rcfg.copy_pkg_blob = true;
    rc = litenpu_rt_model_init(&rt, dev, pkg_arena, pkg_arena_len, &rcfg);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL,
          "runtime model init on-chip over budget must return ARENA_TOO_SMALL");
    diag = litenpu_rt_model_get_diag(&rt);
    CHECK(diag != NULL, "runtime model onchip diag missing");
    CHECK(diag->code == LITENPU_ERR_ARENA_TOO_SMALL, "runtime model onchip diag code mismatch");
    CHECK(diag->required_onchip_bytes == (uint32_t)a->exp_arena_fail_req,
          "runtime model onchip required mismatch");
    CHECK(diag->available_onchip_bytes == (uint32_t)PROBE_ZERO_U64,
          "runtime model onchip available mismatch");
    CHECK_FREE(dev, free_before, "runtime model onchip failure mutated memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "runtime model onchip failure leaked BOs");
    litenpu_close(dev);

    free(pkg_arena);
    free(pkg0);
    printf("PASS admission\n");
    return PROBE_RESULT_OK;
}

/* Case 2: Multi-Model Residency, No Implicit Eviction, Destroy/Reuse --------------------------- */

static int probe_test_multi_model(const probe_args_t *a)
{
    probe_metrics_t m;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *m1 = NULL;
    litenpu_model_t *m2 = NULL;
    litenpu_model_t *m3 = NULL;
    litenpu_rt_model_t *rt1;
    litenpu_rt_model_t *rt2;
    litenpu_rt_model_t *rt3;
    probe_model_snap_t snap1[PROBE_MAX_WS_BOS];
    probe_model_snap_t snap2[PROBE_MAX_WS_BOS];
    probe_model_snap_t snap3[PROBE_MAX_WS_BOS];
    uint32_t snap1_n = 0u;
    uint32_t snap2_n = 0u;
    uint32_t snap3_n = 0u;
    litenpu_device_info_t info_base;
    litenpu_model_info_t minfo;
    litenpu_rt_model_t rt_tmp;
    litenpu_rt_model_cfg_t rcfg;
    const lp_load_diag_t *diag;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint64_t meta;
    uint64_t slack;
    uint64_t vram;
    uint64_t base_free;
    uint64_t old_first_dev;
    int rc;
    uint32_t i;

    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    meta = m.loader_req - m.model_req;
    slack = meta + PROBE_MODEL_SLACK_PAD_BYTES;
    CHECK(slack >= meta, "slack underflow");
    CHECK(slack < m.model_req, "slack would fit a third model");
    vram = m.ring_used_bytes + (2ULL * m.model_req) + slack;

    pkg = probe_read_file(a->pkg0, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg0");

    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open multi-model mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info multi base");
    base_free = info_base.mem_free_bytes;
    CHECK(base_free == (2ULL * m.model_req) + slack, "multi-model free setup mismatch");

    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &m1);
    CHECK(rc == LITENPU_OK && m1 != NULL, "load resident model 1");
    CHECK_FREE(dev, base_free - m.model_req, "model1 residency charge mismatch");
    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &m2);
    CHECK(rc == LITENPU_OK && m2 != NULL, "load resident model 2");
    CHECK_FREE(dev, slack, "two resident models charge mismatch");
    CHECK_BO_COUNT(dev, 2u * m.model_bo_count, "two models BO count mismatch");
    CHECK(probe_check_active_bos_disjoint(dev) == PROBE_RESULT_OK,
          "two models BO ranges overlap");

    rt1 = litenpu_model_get_rt_model(m1);
    rt2 = litenpu_model_get_rt_model(m2);
    CHECK(rt1 != NULL && litenpu_rt_model_is_initialized(rt1), "rt model1 not initialized");
    CHECK(rt2 != NULL && litenpu_rt_model_is_initialized(rt2), "rt model2 not initialized");
    CHECK(probe_snapshot_model_bos(rt1, snap1, &snap1_n) == PROBE_RESULT_OK, "snap model1");
    CHECK(probe_snapshot_model_bos(rt2, snap2, &snap2_n) == PROBE_RESULT_OK, "snap model2");
    CHECK(snap1_n == m.model_bo_count && snap2_n == m.model_bo_count,
          "model BO snapshot count mismatch");
    for (i = 0u; i < snap1_n; ++i) {
        CHECK(snap1[i].bo != snap2[i].bo, "different models share a weight BO");
        CHECK(!probe_bos_overlap(snap1[i].bo, snap1[i].dev_addr, snap1[i].bo->alloc_bytes,
                                 snap2[i].bo, snap2[i].dev_addr, snap2[i].bo->alloc_bytes),
              "different models have overlapping BO ranges");
    }

    /* Third model must fail deterministically without evicting models 1/2. */
    m3 = NULL;
    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &m3);
    CHECK(rc == LITENPU_ERR_NO_MEM, "third model load must fail NO_MEM");
    CHECK(m3 == NULL, "failed third model load returned non-NULL model");
    CHECK_FREE(dev, slack, "failed third model load mutated free memory");
    CHECK_BO_COUNT(dev, 2u * m.model_bo_count, "failed third load leaked BO metadata");
    CHECK(probe_verify_model_snaps(rt1, snap1, snap1_n) == PROBE_RESULT_OK,
          "resident model1 changed after failed load (implicit eviction?)");
    CHECK(probe_verify_model_snaps(rt2, snap2, snap2_n) == PROBE_RESULT_OK,
          "resident model2 changed after failed load (implicit eviction?)");
    memset(&minfo, 0, sizeof(minfo));
    CHECK(litenpu_model_get_info(m1, &minfo) == LITENPU_OK && minfo.num_layers > 0u,
          "resident model1 unusable after failed third load");

    memset(&rt_tmp, PROBE_MEM_PATTERN, sizeof(rt_tmp));
    litenpu_rt_model_cfg_init_default(&rcfg);
    rcfg.copy_pkg_blob = true;
    rc = litenpu_rt_model_init(&rt_tmp, dev, pkg, pkg_len, &rcfg);
    CHECK(rc == LITENPU_ERR_NO_MEM, "internal runtime load must fail NO_MEM");
    diag = litenpu_rt_model_get_diag(&rt_tmp);
    CHECK(diag != NULL && diag->code == LITENPU_ERR_NO_MEM, "multi-model diag missing/bad code");
    CHECK(diag->required_bytes == m.loader_req, "multi-model diag required mismatch");
    CHECK(diag->available_bytes == slack, "multi-model diag available mismatch");
    CHECK_FREE(dev, slack, "internal runtime failed load mutated memory");
    CHECK_BO_COUNT(dev, 2u * m.model_bo_count, "internal runtime failed load leaked BOs");

    /* Explicit destroy releases immediately; model2 stays intact; reload reuses freed range. */
    old_first_dev = snap1[0].dev_addr;
    litenpu_model_destroy(m1);
    m1 = NULL;
    CHECK_FREE(dev, m.model_req + slack, "model1 destroy did not release memory immediately");
    CHECK_BO_COUNT(dev, m.model_bo_count, "model1 destroy did not release its BOs");
    CHECK(probe_verify_model_snaps(rt2, snap2, snap2_n) == PROBE_RESULT_OK,
          "model2 corrupted by model1 destroy");

    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &m3);
    CHECK(rc == LITENPU_OK && m3 != NULL, "reload model after explicit destroy failed");
    CHECK_FREE(dev, slack, "reloaded model charge mismatch");
    CHECK_BO_COUNT(dev, 2u * m.model_bo_count, "reloaded model BO count mismatch");
    rt3 = litenpu_model_get_rt_model(m3);
    CHECK(rt3 != NULL && litenpu_rt_model_is_initialized(rt3), "rt model3 not initialized");
    CHECK(probe_snapshot_model_bos(rt3, snap3, &snap3_n) == PROBE_RESULT_OK, "snap model3");
    CHECK(snap3_n == snap1_n, "reloaded model BO count changed");
    CHECK(snap3[0].dev_addr == old_first_dev, "reloaded model did not reuse released BO range");
    for (i = 0u; i < snap1_n; ++i) {
        CHECK(snap3[i].hash == snap1[i].hash, "reloaded model BO contents differ from package");
    }

    litenpu_model_destroy(m2);
    litenpu_model_destroy(m3);
    CHECK_FREE(dev, base_free, "all model destroy did not restore device memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "all model destroy leaked BO metadata");
    litenpu_close(dev);
    free(pkg);
    printf("PASS multi_model\n");
    return PROBE_RESULT_OK;
}

/* Case 3: Concurrent Load Admission Atomicity / Clean Rollback --------------------------------- */

typedef struct {
    litenpu_device_t  *dev;
    const uint8_t     *pkg;
    size_t             pkg_len;
    pthread_barrier_t *barrier;
    litenpu_model_t   *model;
    int                rc;
} probe_load_thread_arg_t;

static void *probe_load_thread_main(void *argp)
{
    probe_load_thread_arg_t *arg = (probe_load_thread_arg_t *)argp;
    (void)pthread_barrier_wait(arg->barrier);
    arg->model = NULL;
    arg->rc = probe_load_model_bytes(arg->dev, arg->pkg, arg->pkg_len,
                                     LITENPU_CORE_ANY, true, &arg->model);
    return NULL;
}

static int probe_run_concurrent_capacity(
    const probe_metrics_t *m,
    const uint8_t         *pkg,
    size_t                 pkg_len,
    uint32_t               capacity_models)
{
    litenpu_device_t *dev = NULL;
    pthread_barrier_t barrier;
    pthread_t threads[PROBE_CONCURRENT_THREADS];
    probe_load_thread_arg_t args[PROBE_CONCURRENT_THREADS];
    litenpu_device_info_t info_base;
    uint64_t meta = m->loader_req - m->model_req;
    uint64_t slack = meta + PROBE_MODEL_SLACK_PAD_BYTES;
    uint64_t vram;
    uint64_t base_free;
    uint32_t created = 0u;
    uint32_t success = 0u;
    uint32_t failed = 0u;
    uint32_t i;
    int rc;

    vram = m->ring_used_bytes + ((uint64_t)capacity_models * m->model_req) + slack;
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open concurrent-load mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "concurrent info base");
    base_free = info_base.mem_free_bytes;
    CHECK(base_free == ((uint64_t)capacity_models * m->model_req) + slack,
          "concurrent device free mismatch");

    memset(args, 0, sizeof(args));
    rc = pthread_barrier_init(&barrier, NULL, PROBE_CONCURRENT_THREADS);
    CHECK(rc == 0, "pthread_barrier_init failed");
    for (i = 0u; i < PROBE_CONCURRENT_THREADS; ++i) {
        args[i].dev = dev;
        args[i].pkg = pkg;
        args[i].pkg_len = pkg_len;
        args[i].barrier = &barrier;
        args[i].model = NULL;
        args[i].rc = 0;
        rc = pthread_create(&threads[i], NULL, probe_load_thread_main, &args[i]);
        CHECK(rc == 0, "pthread_create failed");
        ++created;
    }
    for (i = 0u; i < created; ++i) {
        (void)pthread_join(threads[i], NULL);
    }
    (void)pthread_barrier_destroy(&barrier);

    for (i = 0u; i < PROBE_CONCURRENT_THREADS; ++i) {
        if (args[i].rc == LITENPU_OK) {
            litenpu_rt_model_t *rt;
            CHECK(args[i].model != NULL, "successful concurrent load has NULL model");
            rt = litenpu_model_get_rt_model(args[i].model);
            CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "loaded concurrent model not initialized");
            ++success;
        } else {
            CHECK(args[i].rc == LITENPU_ERR_NO_MEM,
                  "failed concurrent load must return deterministic NO_MEM");
            CHECK(args[i].model == NULL, "failed concurrent load returned non-NULL model");
            ++failed;
        }
    }
    CHECK(success == capacity_models, "wrong number of concurrent model admissions");
    CHECK(failed == (PROBE_CONCURRENT_THREADS - capacity_models),
          "wrong number of concurrent load failures");
    CHECK_FREE(dev, base_free - ((uint64_t)capacity_models * m->model_req),
               "concurrent load memory accounting mismatch");
    CHECK_BO_COUNT(dev, capacity_models * m->model_bo_count,
                   "concurrent load leaked or double-allocated BOs");
    CHECK(probe_check_active_bos_disjoint(dev) == PROBE_RESULT_OK,
          "concurrent model BO ranges overlap");

    for (i = 0u; i < PROBE_CONCURRENT_THREADS; ++i) {
        if (args[i].model != NULL) {
            litenpu_model_destroy(args[i].model);
            args[i].model = NULL;
        }
    }
    CHECK_FREE(dev, base_free, "destroying concurrent models did not restore memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "destroying concurrent models leaked BOs");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

static int probe_test_concurrent_load(const probe_args_t *a)
{
    probe_metrics_t m;
    uint8_t *pkg;
    size_t pkg_len;
    uint32_t round;
    int rc;

    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    pkg = probe_read_file(a->pkg0, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg0");
    for (round = 0u; round < PROBE_CONCURRENT_ROUNDS; ++round) {
        rc = probe_run_concurrent_capacity(&m, pkg, pkg_len, PROBE_CONCURRENT_CAP_ONE);
        if (rc != PROBE_RESULT_OK) {
            free(pkg);
            return rc;
        }
        rc = probe_run_concurrent_capacity(&m, pkg, pkg_len, PROBE_CONCURRENT_CAP_TWO);
        if (rc != PROBE_RESULT_OK) {
            free(pkg);
            return rc;
        }
    }
    free(pkg);
    printf("PASS concurrent_load\n");
    return PROBE_RESULT_OK;
}

/* Concurrent Workspace Admission Atomicity / Clean Rollback ----------------------------------- */

typedef struct {
    litenpu_device_t        *dev;
    litenpu_rt_model_t      *rt;
    pthread_barrier_t       *barrier;
    litenpu_rt_workspace_t   ws;
    litenpu_rt_sync_state_t  ws_sync;
    lp_load_diag_t           diag;
    int                      rc;
} probe_ws_thread_arg_t;

static void *probe_ws_thread_main(void *argp)
{
    probe_ws_thread_arg_t *arg = (probe_ws_thread_arg_t *)argp;
    litenpu_rt_workspace_cfg_t wcfg;
    (void)pthread_barrier_wait(arg->barrier);
    memset(&arg->ws, PROBE_MEM_PATTERN, sizeof(arg->ws));
    memset(&arg->diag, PROBE_MEM_PATTERN, sizeof(arg->diag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.diag_out = &arg->diag;
    wcfg.sync_state = &arg->ws_sync;
    arg->rc = litenpu_rt_workspace_init(&arg->ws, arg->dev, arg->rt, &wcfg);
    return NULL;
}

static int probe_run_concurrent_workspace_capacity(
    const probe_metrics_t *m,
    const uint8_t         *pkg,
    size_t                 pkg_len,
    uint32_t               capacity_ws)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    pthread_barrier_t barrier;
    pthread_t threads[PROBE_CONCURRENT_THREADS];
    probe_ws_thread_arg_t args[PROBE_CONCURRENT_THREADS];
    probe_model_snap_t snaps[PROBE_MAX_WS_BOS];
    uint32_t snap_n = 0u;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    uint64_t meta = m->loader_req - m->model_req;
    uint64_t post_model_free = (uint64_t)capacity_ws * m->ws_req;
    uint64_t expected_fail_free;
    uint64_t vram;
    uint64_t base_free;
    uint32_t created = 0u;
    uint32_t success = 0u;
    uint32_t failed = 0u;
    uint32_t i;
    int rc;

    if (post_model_free < meta) {
        post_model_free = meta;
    }
    CHECK(post_model_free >= (uint64_t)capacity_ws * m->ws_req,
          "concurrent workspace capacity too low for model loader headroom");
    CHECK(post_model_free < ((uint64_t)capacity_ws + 1ULL) * m->ws_req,
          "concurrent workspace capacity slack would fit an extra workspace");
    expected_fail_free = post_model_free - ((uint64_t)capacity_ws * m->ws_req);

    vram = m->ring_used_bytes + m->model_req + post_model_free;
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open concurrent-workspace mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK,
          "concurrent-workspace info base");
    base_free = info_base.mem_free_bytes;
    CHECK(base_free == m->model_req + post_model_free,
          "concurrent-workspace device free mismatch");
    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load concurrent-workspace model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK,
          "concurrent-workspace info model");
    CHECK(info_model.mem_free_bytes == post_model_free,
          "concurrent-workspace model charge mismatch");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "concurrent-workspace rt model not initialized");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK,
          "snap concurrent-workspace model BOs");

    memset(args, 0, sizeof(args));
    rc = pthread_barrier_init(&barrier, NULL, PROBE_CONCURRENT_THREADS);
    CHECK(rc == 0, "pthread_barrier_init failed for workspace test");
    for (i = 0u; i < PROBE_CONCURRENT_THREADS; ++i) {
        args[i].dev = dev;
        args[i].rt = rt;
        args[i].barrier = &barrier;
        args[i].rc = 0;
        rc = pthread_create(&threads[i], NULL, probe_ws_thread_main, &args[i]);
        CHECK(rc == 0, "pthread_create failed for workspace test");
        ++created;
    }
    for (i = 0u; i < created; ++i) {
        (void)pthread_join(threads[i], NULL);
    }
    (void)pthread_barrier_destroy(&barrier);

    for (i = 0u; i < PROBE_CONCURRENT_THREADS; ++i) {
        if (args[i].rc == LITENPU_OK) {
            CHECK(litenpu_rt_workspace_is_initialized(&args[i].ws), "successful concurrent workspace not initialized");
            CHECK(litenpu_rt_workspace_required_bytes(&args[i].ws) == m->ws_req,
                  "successful concurrent workspace required bytes mismatch");
            CHECK(litenpu_rt_workspace_get_core_id(&args[i].ws) == litenpu_rt_model_get_core_id(rt),
                  "successful concurrent workspace core affinity mismatch");
            ++success;
        } else {
            CHECK(args[i].rc == LITENPU_ERR_NO_MEM,
                  "failed concurrent workspace must return deterministic NO_MEM");
            CHECK(args[i].diag.code == LITENPU_ERR_NO_MEM,
                  "failed concurrent workspace diag code mismatch");
            CHECK(args[i].diag.required_bytes == m->ws_req,
                  "failed concurrent workspace diag required mismatch");
            CHECK(args[i].diag.available_bytes == expected_fail_free,
                  "failed concurrent workspace diag available mismatch");
            CHECK(litenpu_rt_workspace_get_diag(&args[i].ws)->code == LITENPU_ERR_NO_MEM,
                  "failed concurrent workspace stored diag code mismatch");
            CHECK(litenpu_rt_workspace_get_diag(&args[i].ws)->required_bytes == m->ws_req,
                  "failed concurrent workspace stored diag required mismatch");
            CHECK(litenpu_rt_workspace_get_diag(&args[i].ws)->available_bytes == expected_fail_free,
                  "failed concurrent workspace stored diag available mismatch");
            CHECK(litenpu_rt_workspace_is_initialized(&args[i].ws) == false,
                  "failed concurrent workspace marked initialized");
            ++failed;
        }
    }
    CHECK(success == capacity_ws, "wrong number of concurrent workspace admissions");
    CHECK(failed == (PROBE_CONCURRENT_THREADS - capacity_ws),
          "wrong number of concurrent workspace failures");
    CHECK_FREE(dev, post_model_free - ((uint64_t)capacity_ws * m->ws_req),
               "concurrent workspace memory accounting mismatch");
    CHECK_BO_COUNT(dev, m->model_bo_count + capacity_ws * m->ws_bo_count,
                   "concurrent workspace leaked or double-allocated BOs");
    CHECK(probe_check_active_bos_disjoint(dev) == PROBE_RESULT_OK,
          "concurrent workspace BO ranges overlap");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "concurrent workspace admission mutated model BOs");

    for (i = 0u; i < PROBE_CONCURRENT_THREADS; ++i) {
        if (args[i].rc == LITENPU_OK) {
            litenpu_rt_workspace_fini(&args[i].ws);
        }
    }
    CHECK_FREE(dev, post_model_free, "concurrent workspace fini did not restore memory");
    CHECK_BO_COUNT(dev, m->model_bo_count, "concurrent workspace fini leaked BOs");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "concurrent workspace fini mutated model BOs");
    litenpu_model_destroy(model);
    CHECK_FREE(dev, base_free, "concurrent workspace model destroy did not restore memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "concurrent workspace model destroy leaked BOs");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

static int probe_test_concurrent_workspace(const probe_args_t *a)
{
    probe_metrics_t m;
    uint8_t *pkg;
    size_t pkg_len;
    uint32_t round;
    int rc;

    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    pkg = probe_read_file(a->pkg0, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg0");
    for (round = 0u; round < PROBE_WORKSPACE_CONCURRENT_ROUNDS; ++round) {
        rc = probe_run_concurrent_workspace_capacity(
            &m, pkg, pkg_len, PROBE_CONCURRENT_CAP_ONE);
        if (rc != PROBE_RESULT_OK) {
            free(pkg);
            return rc;
        }
        rc = probe_run_concurrent_workspace_capacity(
            &m, pkg, pkg_len, PROBE_CONCURRENT_CAP_TWO);
        if (rc != PROBE_RESULT_OK) {
            free(pkg);
            return rc;
        }
    }
    free(pkg);
    printf("PASS concurrent_workspace\n");
    return PROBE_RESULT_OK;
}

/* Case 4: Model-Owned Shared BOs Across Contexts/Sessions + Lifetime -------------------------- */

static int probe_test_shared_model(const probe_args_t *a)
{
    probe_metrics_t m;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_t *model_reload = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_model_t *rt_reload;
    litenpu_context_t *ctxs[PROBE_CONTEXTS_SHARED];
    litenpu_session_t *sessions[PROBE_SESSIONS_SHARED];
    probe_track_bo_t ctx_bos[PROBE_CONTEXTS_SHARED][PROBE_MAX_WS_BOS];
    probe_track_bo_t session_bos[PROBE_SESSIONS_SHARED][PROBE_MAX_WS_BOS];
    probe_track_bo_t known[PROBE_MAX_TRACKED_BOS];
    probe_model_snap_t snaps[PROBE_MAX_WS_BOS];
    probe_model_snap_t reload_snaps[PROBE_MAX_WS_BOS];
    uint32_t snap_n = 0u;
    uint32_t reload_snap_n = 0u;
    uint32_t known_n = 0u;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint64_t vram;
    uint64_t free_model;
    uint64_t old_first_dev;
    uint32_t i;
    uint32_t j;
    int rc;

    memset(ctxs, 0, sizeof(ctxs));
    memset(sessions, 0, sizeof(sessions));
    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    CHECK(m.model_bo_count == 3u && m.ws_bo_count == 3u,
          "micro_gemm fixture expected 3 model BOs + 3 workspace BOs");
    CHECK((m.model_space_mask & m.ws_space_mask) == 0u, "model/workspace spaces overlap");

    pkg = probe_read_file(a->pkg0, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg0");
    vram = probe_generous_vram_for(&m);
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open shared-model mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info shared base");

    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load shared model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info shared model");
    free_model = info_model.mem_free_bytes;
    CHECK(info_base.mem_free_bytes - free_model == m.model_req, "model BO charge mismatch");
    CHECK_BO_COUNT(dev, m.model_bo_count, "model BO count mismatch");
    CHECK(probe_check_active_bos_disjoint(dev) == PROBE_RESULT_OK, "model BO ranges overlap");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt shared model not initialized");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK, "snap model BOs");
    CHECK(snap_n == m.model_bo_count, "model BO snapshot count mismatch");
    for (i = 0u; i < snap_n; ++i) {
        known[known_n].bo = snaps[i].bo;
        known[known_n].dev_addr = snaps[i].dev_addr;
        known[known_n].alloc_bytes = snaps[i].bo->alloc_bytes;
        ++known_n;
    }

    /* N contexts share model BOs; each allocates exactly its own workspace BO set. */
    for (i = 0u; i < PROBE_CONTEXTS_SHARED; ++i) {
        litenpu_context_cfg_t ccfg;
        litenpu_device_info_t info_before;
        litenpu_device_info_t info_after;
        litenpu_context_t *ctx = NULL;
        litenpu_context_cfg_init_default(&ccfg);
        CHECK(litenpu_get_device_info(dev, &info_before) == LITENPU_OK, "ctx info before");
        rc = litenpu_model_create_context(model, &ccfg, &ctx);
        CHECK(rc == LITENPU_OK && ctx != NULL, "create shared context");
        ctxs[i] = ctx;
        CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "ctx info after");
        CHECK(info_before.mem_free_bytes - info_after.mem_free_bytes == m.ws_req,
              "context workspace charge mismatch");
        memset(ctx_bos[i], 0, sizeof(ctx_bos[i]));
        CHECK(probe_record_new_bos(dev, &m, known, &known_n, m.ws_bo_count, ctx_bos[i]) ==
              PROBE_RESULT_OK, "context workspace BO accounting");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "context creation mutated model BOs");
    }
    CHECK_FREE(dev, free_model - (uint64_t)PROBE_CONTEXTS_SHARED * m.ws_req,
               "N-context residency charge mismatch");

    /* Sessions on the same model also share model BOs (no per-session weight copy). */
    for (i = 0u; i < PROBE_SESSIONS_SHARED; ++i) {
        litenpu_session_cfg_t scfg;
        litenpu_device_info_t info_before;
        litenpu_device_info_t info_after;
        litenpu_session_t *sess = NULL;
        litenpu_session_cfg_init_default(&scfg);
        CHECK(litenpu_get_device_info(dev, &info_before) == LITENPU_OK, "session info before");
        rc = litenpu_session_create(model, &scfg, &sess);
        CHECK(rc == LITENPU_OK && sess != NULL, "create shared session");
        sessions[i] = sess;
        CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "session info after");
        CHECK(info_before.mem_free_bytes - info_after.mem_free_bytes == m.ws_req,
              "session workspace charge mismatch");
        memset(session_bos[i], 0, sizeof(session_bos[i]));
        CHECK(probe_record_new_bos(dev, &m, known, &known_n, m.ws_bo_count, session_bos[i]) ==
              PROBE_RESULT_OK, "session workspace BO accounting");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "session creation mutated model BOs");
    }
    CHECK_FREE(dev, free_model -
               (uint64_t)(PROBE_CONTEXTS_SHARED + PROBE_SESSIONS_SHARED) * m.ws_req,
               "N contexts + sessions residency charge mismatch");
    CHECK_BO_COUNT(dev, m.model_bo_count +
                        (PROBE_CONTEXTS_SHARED + PROBE_SESSIONS_SHARED) * m.ws_bo_count,
                   "contexts/sessions duplicated or leaked BOs");
    CHECK(probe_check_active_bos_disjoint(dev) == PROBE_RESULT_OK,
          "context/session workspace BO ranges overlap");

    /* Destroying contexts leaves model BOs and live session workspaces intact. */
    for (i = 0u; i < PROBE_CONTEXTS_SHARED; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
        for (j = 0u; j < m.ws_bo_count; ++j) {
            CHECK(!probe_bo_is_active(dev, ctx_bos[i][j].bo),
                  "context destroy did not free workspace BO");
        }
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "context destroy mutated/freed model BO");
    }
    CHECK_FREE(dev, free_model - (uint64_t)PROBE_SESSIONS_SHARED * m.ws_req,
               "context destroy did not release workspace memory");
    CHECK_BO_COUNT(dev, m.model_bo_count + PROBE_SESSIONS_SHARED * m.ws_bo_count,
                   "context destroy left stray BOs");
    for (i = 0u; i < PROBE_SESSIONS_SHARED; ++i) {
        for (j = 0u; j < m.ws_bo_count; ++j) {
            CHECK(probe_bo_is_active(dev, session_bos[i][j].bo),
                  "live session workspace BO was freed");
        }
    }

    /* Destroying sessions then leaves only model BOs resident. */
    for (i = 0u; i < PROBE_SESSIONS_SHARED; ++i) {
        litenpu_session_destroy(sessions[i]);
        sessions[i] = NULL;
        for (j = 0u; j < m.ws_bo_count; ++j) {
            CHECK(!probe_bo_is_active(dev, session_bos[i][j].bo),
                  "session destroy did not free workspace BO");
        }
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "session destroy mutated/freed model BO");
    }
    CHECK_FREE(dev, free_model, "session destroy did not restore model-only free memory");
    CHECK_BO_COUNT(dev, m.model_bo_count, "session destroy left stray BOs");

    /* Destroy model releases/reuses memory immediately. */
    old_first_dev = snaps[0].dev_addr;
    litenpu_model_destroy(model);
    model = NULL;
    CHECK_FREE(dev, info_base.mem_free_bytes, "model destroy did not release memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "model destroy leaked model BOs");

    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model_reload);
    CHECK(rc == LITENPU_OK && model_reload != NULL, "reload model after destroy failed");
    CHECK_FREE(dev, free_model, "reloaded model charge mismatch");
    rt_reload = litenpu_model_get_rt_model(model_reload);
    CHECK(rt_reload != NULL && litenpu_rt_model_is_initialized(rt_reload), "reloaded rt model not initialized");
    CHECK(probe_snapshot_model_bos(rt_reload, reload_snaps, &reload_snap_n) == PROBE_RESULT_OK,
          "snap reloaded model BOs");
    CHECK(reload_snap_n == snap_n, "reloaded model BO count mismatch");
    CHECK(reload_snap_n > 0u && reload_snaps[0].dev_addr == old_first_dev,
          "reloaded model did not reuse released model BO range");
    for (i = 0u; i < snap_n; ++i) {
        CHECK(reload_snaps[i].hash == snaps[i].hash, "reloaded model BO contents differ");
    }
    litenpu_model_destroy(model_reload);
    CHECK_FREE(dev, info_base.mem_free_bytes, "model_reload destroy did not restore memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "model_reload destroy leaked BOs");
    litenpu_close(dev);
    free(pkg);
    printf("PASS shared_model\n");
    return PROBE_RESULT_OK;
}

/* Case 5: Context Workspace Admission Diagnostics / Rollback ----------------------------------- */

static int probe_test_workspace_admission(const probe_args_t *a)
{
    probe_metrics_t m;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_context_t *ctx = NULL;
    probe_model_snap_t snaps[PROBE_MAX_WS_BOS];
    uint32_t snap_n = 0u;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint64_t meta;
    uint64_t pad_meta;
    uint64_t filler_charge;
    uint64_t init_free;
    uint64_t after_model_free;
    uint64_t vram;
    uint64_t free_before_fail;
    uint64_t free_model;
    lp_load_diag_t diag;
    litenpu_load_diag_t pdiag;
    uint8_t small_scratch = 0u;
    uint8_t scratch_buf[PROBE_STATIC_SCRATCH_BUF_BYTES] __attribute__((aligned(LITENPU_ALIGN_BYTES)));
    litenpu_bo_t *filler = NULL;
    uint32_t bo_count_before;
    int rc;

    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    CHECK(m.model_req > 0u && m.ws_req > 0u, "bad metrics");
    meta = m.loader_req - m.model_req;
    pad_meta = LITENPU_PAD64(meta);
    filler_charge = pad_meta + (uint64_t)LITENPU_ALIGN_BYTES;
    init_free = m.model_req + m.ws_req + meta;
    after_model_free = m.ws_req + meta;
    CHECK(filler_charge < after_model_free, "filler charge does not fit scenario");

    pkg = probe_read_file(a->pkg0, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg0");

    /* 5a. Context creation fails NO_MEM when remaining device memory < workspace requirement. */
    vram = m.ring_used_bytes + init_free;
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open workspace OOM mock device");
    CHECK_FREE(dev, init_free, "workspace OOM device free mismatch");
    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load model for workspace OOM test");
    CHECK_FREE(dev, after_model_free, "workspace OOM model charge mismatch");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt workspace OOM model not initialized");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK, "snap OOM model BOs");

    rc = litenpu_bo_alloc(dev, LITENPU_BO_RAW, filler_charge, &filler);
    CHECK(rc == LITENPU_OK && filler != NULL, "allocate filler BO");
    CHECK(filler->alloc_bytes == filler_charge, "filler BO charge mismatch");
    {
        litenpu_device_info_t info_now;
        CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK, "filler info");
        free_before_fail = info_now.mem_free_bytes;
    }
    CHECK(free_before_fail < m.ws_req, "filler did not reduce free below workspace need");
    CHECK_BO_COUNT(dev, m.model_bo_count + 1u, "filler BO count mismatch");
    bo_count_before = m.model_bo_count + 1u;

    ctx = NULL;
    {
        litenpu_context_cfg_t ccfg;
        litenpu_context_cfg_init_default(&ccfg);
        memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
        rc = litenpu_model_create_context_ex(model, &ccfg, &ctx, &pdiag);
    }
    CHECK(rc == LITENPU_ERR_NO_MEM, "context workspace OOM must return NO_MEM");
    CHECK(ctx == NULL, "failed context workspace OOM returned non-NULL context");
    CHECK(pdiag.code == LITENPU_ERR_NO_MEM &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM,
          "public context OOM diag code/cause mismatch");
    CHECK(pdiag.required_bytes == m.ws_req,
          "public context OOM diag required mismatch");
    CHECK(pdiag.available_bytes == free_before_fail,
          "public context OOM diag available mismatch");
    CHECK_FREE(dev, free_before_fail, "failed context workspace OOM mutated memory");
    CHECK_BO_COUNT(dev, bo_count_before, "failed context workspace OOM leaked BOs");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "failed context OOM mutated model BOs");

    /* Context configuration validation failures expose structured diagnostics. */
    ctx = NULL;
    {
        litenpu_context_cfg_t ccfg;
        litenpu_context_cfg_init_default(&ccfg);
        ccfg._reserved_u32 = 1u;
        memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
        rc = litenpu_model_create_context_ex(model, &ccfg, &ctx, &pdiag);
    }
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "context reserved cfg must return INVALID_ARG");
    CHECK(ctx == NULL, "invalid context cfg returned non-NULL context");
    CHECK(pdiag.code == LITENPU_ERR_INVALID_ARG &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT,
          "public context config-failure diag mismatch");
    CHECK_FREE(dev, free_before_fail, "invalid context cfg mutated memory");
    CHECK_BO_COUNT(dev, bo_count_before, "invalid context cfg leaked BOs");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "invalid context cfg mutated model BOs");

    memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.diag_out = &diag;
    wcfg.sync_state = &ws_sync;
    rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_NO_MEM, "runtime workspace init must return NO_MEM");
    CHECK(diag.code == LITENPU_ERR_NO_MEM, "workspace diag code mismatch");
    CHECK(diag.required_bytes == m.ws_req, "workspace diag required mismatch");
    CHECK(diag.available_bytes == free_before_fail, "workspace diag available mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_ERR_NO_MEM, "workspace stored diag code mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->required_bytes == m.ws_req, "workspace stored diag required mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->available_bytes == free_before_fail, "workspace stored diag available mismatch");
    CHECK(litenpu_rt_workspace_is_initialized(&ws) == false, "failed workspace init marked initialized");
    CHECK_FREE(dev, free_before_fail, "failed runtime workspace init mutated memory");
    CHECK_BO_COUNT(dev, bo_count_before, "failed runtime workspace init leaked BOs");

    CHECK(litenpu_bo_free(dev, filler) == LITENPU_OK, "free filler BO");
    filler = NULL;
    CHECK_FREE(dev, after_model_free, "filler free did not restore memory");
    {
        litenpu_context_cfg_t ccfg;
        litenpu_context_cfg_init_default(&ccfg);
        ctx = NULL;
        memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
        rc = litenpu_model_create_context_ex(model, &ccfg, &ctx, &pdiag);
    }
    CHECK(rc == LITENPU_OK && ctx != NULL, "context create after freeing filler failed");
    CHECK(pdiag.code == LITENPU_OK && pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE,
          "public context success diag code/cause mismatch");
    CHECK(pdiag.required_bytes == m.ws_req,
          "public context success diag required mismatch");
    CHECK(pdiag.available_bytes == after_model_free,
          "public context success diag available mismatch");
    CHECK_FREE(dev, after_model_free - m.ws_req, "context workspace charge mismatch");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    CHECK_FREE(dev, after_model_free, "context destroy did not release workspace");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK_FREE(dev, init_free, "model destroy did not restore OOM device memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "workspace OOM test ended with leaked BOs");
    litenpu_close(dev);
    dev = NULL;

    /* 5b. Workspace static scratch too small -> ARENA_TOO_SMALL with required/available. */
    vram = probe_generous_vram_for(&m);
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open scratch mock device");
    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load scratch test model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "scratch info model");
    free_model = info_model.mem_free_bytes;
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt scratch model not initialized");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK, "snap scratch model");

    memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.static_scratch_buf = &small_scratch;
    wcfg.static_scratch_bytes = PROBE_STATIC_SCRATCH_SMALL_BYTES;
    wcfg.diag_out = &diag;
    wcfg.sync_state = &ws_sync;
    rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL,
          "undersized workspace scratch must return ARENA_TOO_SMALL");
    CHECK(diag.code == LITENPU_ERR_ARENA_TOO_SMALL, "scratch diag code mismatch");
    CHECK(diag.required_bytes == (uint64_t)litenpu_rt_model_get_loaded(rt)->templates_bytes,
          "scratch diag required mismatch");
    CHECK(diag.available_bytes == (uint64_t)PROBE_STATIC_SCRATCH_SMALL_BYTES,
          "scratch diag available mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_ERR_ARENA_TOO_SMALL, "stored scratch diag code mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->required_bytes == (uint64_t)litenpu_rt_model_get_loaded(rt)->templates_bytes,
          "stored scratch diag required mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws)->available_bytes == (uint64_t)PROBE_STATIC_SCRATCH_SMALL_BYTES,
          "stored scratch diag available mismatch");
    CHECK(litenpu_rt_workspace_is_initialized(&ws) == false, "failed scratch workspace init marked initialized");
    CHECK_FREE(dev, free_model, "failed scratch workspace init mutated memory");
    CHECK_BO_COUNT(dev, m.model_bo_count, "failed scratch workspace init leaked BOs");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "failed scratch workspace mutated model BOs");

    CHECK(litenpu_rt_model_get_loaded(rt)->templates_bytes <= PROBE_STATIC_SCRATCH_BUF_BYTES,
          "scratch test buffer too small for fixture");
    memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.static_scratch_buf = scratch_buf;
    wcfg.static_scratch_bytes = sizeof(scratch_buf);
    wcfg.sync_state = &ws_sync;
    rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws), "workspace with static scratch failed");
    CHECK(litenpu_rt_workspace_get_scratch(&ws) == scratch_buf, "workspace did not use caller static scratch");
    CHECK(litenpu_rt_workspace_get_scratch_bytes(&ws) == sizeof(scratch_buf), "workspace static scratch capacity mismatch");
    CHECK(litenpu_rt_workspace_get_scratch_required_bytes(&ws) == litenpu_rt_model_get_loaded(rt)->templates_bytes,
          "workspace scratch requirement mismatch");
    CHECK(litenpu_rt_workspace_required_bytes(&ws) == m.ws_req, "workspace success required bytes mismatch");
    CHECK(litenpu_rt_workspace_get_available_bytes(&ws) == free_model, "workspace success available bytes mismatch");
    CHECK_FREE(dev, free_model - m.ws_req, "static scratch workspace BO charge mismatch");
    CHECK_BO_COUNT(dev, m.model_bo_count + m.ws_bo_count,
                   "static scratch workspace BO count mismatch");
    litenpu_rt_workspace_fini(&ws);
    CHECK_FREE(dev, free_model, "workspace fini did not release BO memory");
    CHECK_BO_COUNT(dev, m.model_bo_count, "workspace fini leaked BOs");
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;

    /* 5c. Workspace BO metadata pool exhaustion mid-allocation must roll back cleanly. */
    {
        litenpu_bo_t slots[PROBE_STATIC_POOL_MAX_BOS];
        uint32_t cap = m.model_bo_count + 1u;
        CHECK(m.ws_bo_count >= 2u, "workspace needs >=2 BOs for partial rollback");
        CHECK(cap <= PROBE_STATIC_POOL_MAX_BOS, "static BO pool cap too large");
        vram = probe_generous_vram_for(&m);
        rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, slots, cap);
        CHECK(rc == LITENPU_OK && dev != NULL, "open workspace-pool mock device");
        CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "workspace pool info");
        rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model);
        CHECK(rc == LITENPU_OK && model != NULL, "load workspace-pool model");
        CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "workspace pool info model");
        free_model = info_model.mem_free_bytes;
        CHECK_BO_COUNT(dev, m.model_bo_count, "model should fill static BO pool minus one");
        rt = litenpu_model_get_rt_model(model);
        CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt workspace-pool model not initialized");
        CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK,
              "snap workspace-pool model");

        ctx = NULL;
        {
            litenpu_context_cfg_t ccfg;
            litenpu_context_cfg_init_default(&ccfg);
            memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
            rc = litenpu_model_create_context_ex(model, &ccfg, &ctx, &pdiag);
        }
        CHECK(rc == LITENPU_ERR_POOL_EXHAUSTED,
              "public context workspace BO pool exhaustion must return POOL_EXHAUSTED");
        CHECK(ctx == NULL, "pool-exhausted context create returned non-NULL handle");
        CHECK(pdiag.code == LITENPU_ERR_POOL_EXHAUSTED &&
              pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED,
              "public context pool-exhaustion diag mismatch");
        CHECK(pdiag.required_bytes == m.ws_req,
              "public context pool diag required mismatch");
        CHECK(pdiag.available_bytes < (uint64_t)free_model,
              "public context pool diag available not partial");
        CHECK_FREE(dev, free_model, "public context pool failure did not roll back BO memory");
        CHECK_BO_COUNT(dev, m.model_bo_count, "public context pool failure leaked partial BOs");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "public context pool failure mutated model BOs");

        memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
        memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        wcfg.diag_out = &diag;
        wcfg.sync_state = &ws_sync;
        rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
        CHECK(rc == LITENPU_ERR_POOL_EXHAUSTED,
              "workspace BO pool exhaustion must return POOL_EXHAUSTED");
        CHECK(diag.code == LITENPU_ERR_POOL_EXHAUSTED, "workspace pool diag code mismatch");
        CHECK(diag.required_bytes == m.ws_req, "workspace pool diag required mismatch");
        CHECK(diag.available_bytes <= (uint64_t)free_model,
              "workspace pool diag available invalid");
        CHECK(diag.available_bytes < (uint64_t)free_model,
              "workspace pool failure did not occur after partial allocation");
        CHECK(pdiag.available_bytes == diag.available_bytes,
              "public context pool diag available differs from runtime admission diag");
        CHECK(litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_ERR_POOL_EXHAUSTED, "stored pool diag code mismatch");
        CHECK(litenpu_rt_workspace_is_initialized(&ws) == false, "failed workspace pool init marked initialized");
        CHECK_FREE(dev, free_model, "workspace pool failure did not roll back BO memory");
        CHECK_BO_COUNT(dev, m.model_bo_count, "workspace pool failure leaked partial BOs");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "workspace pool failure mutated model BOs");
        litenpu_model_destroy(model);
        model = NULL;
        CHECK_FREE(dev, info_base.mem_free_bytes, "workspace pool destroy memory mismatch");
        CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "workspace pool test leaked BOs");
        litenpu_close(dev);
        dev = NULL;
    }

    free(pkg);
    printf("PASS workspace_admission\n");
    return PROBE_RESULT_OK;
}

/* Case 6: Context Workspace Isolation / Exact Capacity ---------------------------------------- */

static int probe_test_workspace_isolation(const probe_args_t *a)
{
    probe_metrics_t m;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_context_t *ctxs[PROBE_CONTEXTS_SHARED];
    probe_track_bo_t ctx_bos[PROBE_CONTEXTS_SHARED][PROBE_MAX_WS_BOS];
    probe_track_bo_t known[PROBE_MAX_TRACKED_BOS];
    probe_model_snap_t snaps[PROBE_MAX_WS_BOS];
    uint32_t snap_n = 0u;
    uint32_t known_n = 0u;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_rt_workspace_cfg_t wcfg;
    lp_load_diag_t diag;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint64_t meta;
    uint64_t init_free;
    uint64_t vram;
    uint64_t free_model;
    uint32_t i;
    uint32_t j;
    int32_t idx;
    int rc;

    memset(ctxs, 0, sizeof(ctxs));
    CHECK(probe_measure_pkg(a->pkg0, 0u, true, &m) == PROBE_RESULT_OK, "measure pkg0");
    meta = m.loader_req - m.model_req;
    init_free = m.model_req + ((uint64_t)PROBE_CONTEXTS_SHARED * m.ws_req);
    CHECK(((uint64_t)PROBE_CONTEXTS_SHARED * m.ws_req) >= meta,
          "isolation fixture cannot satisfy loader headroom");

    pkg = probe_read_file(a->pkg0, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg0");
    vram = m.ring_used_bytes + init_free;
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, vram, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open isolation mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "isolation info base");
    CHECK(info_base.mem_free_bytes == init_free, "isolation device free mismatch");

    rc = probe_load_model_bytes(dev, pkg, pkg_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load isolation model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "isolation info model");
    free_model = info_model.mem_free_bytes;
    CHECK(free_model == (uint64_t)PROBE_CONTEXTS_SHARED * m.ws_req,
          "isolation exact-capacity model charge mismatch");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt isolation model not initialized");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK, "snap isolation model");
    CHECK(snap_n == m.model_bo_count, "isolation model snap count mismatch");
    for (i = 0u; i < snap_n; ++i) {
        known[known_n].bo = snaps[i].bo;
        known[known_n].dev_addr = snaps[i].dev_addr;
        known[known_n].alloc_bytes = snaps[i].bo->alloc_bytes;
        ++known_n;
    }

    for (i = 0u; i < PROBE_CONTEXTS_SHARED; ++i) {
        litenpu_context_cfg_t ccfg;
        litenpu_device_info_t info_before;
        litenpu_device_info_t info_after;
        litenpu_context_t *ctx = NULL;
        litenpu_context_cfg_init_default(&ccfg);
        CHECK(litenpu_get_device_info(dev, &info_before) == LITENPU_OK, "isolation before");
        rc = litenpu_model_create_context(model, &ccfg, &ctx);
        CHECK(rc == LITENPU_OK && ctx != NULL, "create isolation context");
        ctxs[i] = ctx;
        CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "isolation after");
        CHECK(info_before.mem_free_bytes - info_after.mem_free_bytes == m.ws_req,
              "isolation context workspace charge mismatch");
        memset(ctx_bos[i], 0, sizeof(ctx_bos[i]));
        CHECK(probe_record_new_bos(dev, &m, known, &known_n, m.ws_bo_count, ctx_bos[i]) ==
              PROBE_RESULT_OK, "isolation context workspace BO accounting");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "isolation context creation mutated model BOs");
        CHECK(probe_check_active_bos_disjoint(dev) == PROBE_RESULT_OK,
              "isolation active BO ranges overlap");
    }
    CHECK_FREE(dev, PROBE_COUNT_ZERO, "all four contexts did not consume exact capacity");
    CHECK_BO_COUNT(dev, m.model_bo_count + PROBE_CONTEXTS_SHARED * m.ws_bo_count,
                   "isolation BO count mismatch");

    /* Fifth context fails deterministically with required/available diag and no leak. */
    {
        litenpu_context_cfg_t ccfg;
        litenpu_context_t *fail_ctx = NULL;
        litenpu_context_cfg_init_default(&ccfg);
        rc = litenpu_model_create_context(model, &ccfg, &fail_ctx);
        CHECK(rc == LITENPU_ERR_NO_MEM, "fifth context must fail NO_MEM");
        CHECK(fail_ctx == NULL, "failed fifth context returned non-NULL handle");
        CHECK_FREE(dev, PROBE_COUNT_ZERO, "failed fifth context mutated free memory");
        CHECK_BO_COUNT(dev, m.model_bo_count + PROBE_CONTEXTS_SHARED * m.ws_bo_count,
                       "failed fifth context leaked BOs");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "failed fifth context mutated model BOs");

        memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
        memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        wcfg.diag_out = &diag;
        wcfg.sync_state = &ws_sync;
        rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
        CHECK(rc == LITENPU_ERR_NO_MEM, "fifth runtime workspace must fail NO_MEM");
        CHECK(diag.code == LITENPU_ERR_NO_MEM, "fifth workspace diag code mismatch");
        CHECK(diag.required_bytes == m.ws_req, "fifth workspace diag required mismatch");
        CHECK(diag.available_bytes == PROBE_ZERO_U64, "fifth workspace diag available mismatch");
        CHECK(litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_ERR_NO_MEM, "stored fifth workspace diag mismatch");
        CHECK(litenpu_rt_workspace_is_initialized(&ws) == false, "failed fifth workspace marked initialized");
        CHECK_FREE(dev, PROBE_COUNT_ZERO, "failed fifth runtime workspace mutated memory");
        CHECK_BO_COUNT(dev, m.model_bo_count + PROBE_CONTEXTS_SHARED * m.ws_bo_count,
                       "failed fifth runtime workspace leaked BOs");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "failed fifth runtime workspace mutated model BOs");
    }

    for (idx = (int32_t)PROBE_CONTEXTS_SHARED - 1; idx >= 0; --idx) {
        uint32_t destroyed = (uint32_t)(PROBE_CONTEXTS_SHARED - (uint32_t)idx);
        litenpu_context_destroy(ctxs[idx]);
        ctxs[idx] = NULL;
        for (j = 0u; j < m.ws_bo_count; ++j) {
            CHECK(!probe_bo_is_active(dev, ctx_bos[idx][j].bo),
                  "context destroy did not free workspace BO");
        }
        CHECK_FREE(dev, (uint64_t)destroyed * m.ws_req,
                   "context destroy did not release exact workspace memory");
        CHECK_BO_COUNT(dev, m.model_bo_count + (uint32_t)idx * m.ws_bo_count,
                       "context destroy left stray BOs");
        CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
              "context destroy mutated/freed model BOs");
        CHECK(probe_bo_is_active(dev, snaps[0].bo),
              "model BO not active after workspace destroy");
    }
    CHECK_FREE(dev, free_model, "all contexts destroyed memory mismatch");
    CHECK_BO_COUNT(dev, m.model_bo_count, "all contexts destroyed BO count mismatch");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK_FREE(dev, init_free, "isolation model destroy did not restore memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "isolation model destroy leaked BOs");
    litenpu_close(dev);
    free(pkg);
    printf("PASS workspace_isolation\n");
    return PROBE_RESULT_OK;
}

/* Case 7d: Public Cumulative Per-Core ONCHIP Reservation + DDR Workspace Fallback ------------ */

static int probe_check_public_onchip_cumulative(const probe_args_t *a)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_context_t *ctxs[PROBE_CONTEXTS_SHARED];
    litenpu_context_t *fallback_ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_load_diag_t pdiag;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_two;
    litenpu_device_info_t info_fail;
    litenpu_device_info_t info_now;
    litenpu_device_info_t info_after;
    probe_model_snap_t snaps[PROBE_MAX_WS_BOS];
    uint64_t ws_charge;
    uint64_t free_before_fallback;
    uint32_t snap_n = 0u;
    uint32_t bo_before_fail;
    uint32_t i;
    int rc;

    memset(ctxs, 0, sizeof(ctxs));
    CHECK(a->exp_onchip_ctx_req > 0u &&
          a->exp_onchip_ctx_req <= PROBE_ONCHIP_BYTES,
          "expected context onchip requirement invalid");
    rc = probe_open_mock_ex(&dev, PROBE_CORES_TWO, PROBE_GENEROUS_VRAM,
                            PROBE_ONCHIP_KB, false, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open public cumulative onchip device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK,
          "public cumulative info base");
    rc = probe_load_model_file(dev, a->pkg_onchip_ctx, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load public cumulative onchip model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK,
          "public cumulative info model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "public cumulative rt model");
    CHECK(litenpu_rt_model_get_core_id(rt) == PROBE_CORE_ZERO, "public cumulative model core0");
    CHECK(litenpu_rt_model_get_onchip_required_bytes(rt) == a->exp_onchip_ctx_req,
          "public cumulative model onchip requirement mismatch");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "public cumulative initial core onchip availability mismatch");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK,
          "snap public cumulative model BOs");

    /* Two explicit-core0 contexts fill core0 exactly (2 x 32 KiB) with ONCHIP BOs. */
    for (i = 0u; i < 2u; ++i) {
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.preferred_core = PROBE_CORE_ZERO;
        rc = litenpu_model_create_context(model, &ccfg, &ctxs[i]);
        CHECK(rc == LITENPU_OK && ctxs[i] != NULL,
              "create context filling core0 onchip");
    }
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL,
          "core0 onchip not exhausted by two contexts");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "core1 onchip changed by core0 contexts");
    CHECK(litenpu_get_device_info(dev, &info_two) == LITENPU_OK,
          "public cumulative info after two contexts");
    CHECK(info_two.mem_free_bytes < info_model.mem_free_bytes,
          "public cumulative contexts did not charge device memory");
    ws_charge = (info_model.mem_free_bytes - info_two.mem_free_bytes) / 2ULL;
    CHECK(ws_charge > 0ULL &&
          (info_model.mem_free_bytes - info_two.mem_free_bytes) == 2ULL * ws_charge,
          "public cumulative workspace charge mismatch");

    /* Third explicit-core0 context is blocked by hard affinity while core1 still has
     * ONCHIP capacity; it fails with deterministic public ONCHIP_OOM diagnostics. */
    bo_before_fail = probe_active_bo_count(dev);
    CHECK(litenpu_get_device_info(dev, &info_fail) == LITENPU_OK,
          "public cumulative info before explicit fail");
    fallback_ctx = NULL;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ZERO;
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_create_context_ex(model, &ccfg, &fallback_ctx, &pdiag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && fallback_ctx == NULL,
          "explicit cumulative onchip context failure rc mismatch");
    CHECK(pdiag.code == LITENPU_ERR_ARENA_TOO_SMALL,
          "public cumulative explicit diag code mismatch");
    CHECK(pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM,
          "public cumulative explicit diag cause mismatch");
    CHECK(strcmp(litenpu_load_diag_cause_name(pdiag.cause), "onchip_oom") == 0,
          "public cumulative explicit diag cause name mismatch");
    CHECK(pdiag.required_onchip_bytes == (uint32_t)a->exp_onchip_ctx_req,
          "public cumulative explicit diag required onchip mismatch");
    CHECK(pdiag.available_onchip_bytes == (uint32_t)PROBE_ZERO_U64,
          "public cumulative explicit diag available onchip mismatch");
    CHECK(pdiag.required_bytes == a->exp_onchip_ctx_req,
          "public cumulative explicit diag required bytes mismatch");
    CHECK(pdiag.available_bytes == PROBE_ZERO_U64,
          "public cumulative explicit diag available bytes mismatch");
    CHECK(probe_active_bo_count(dev) == bo_before_fail,
          "public cumulative explicit failure leaked/rolled back BOs incorrectly");
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
          info_now.mem_free_bytes == info_fail.mem_free_bytes,
          "public cumulative explicit failure mutated device free memory");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "public cumulative explicit failure mutated onchip reservations");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "public cumulative explicit failure mutated model BOs");

    /* CORE_ANY skips exhausted core0 and fills core1 with next two ONCHIP contexts. */
    for (i = 2u; i < PROBE_CONTEXTS_SHARED; ++i) {
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.preferred_core = LITENPU_CORE_ANY;
        rc = litenpu_model_create_context(model, &ccfg, &ctxs[i]);
        CHECK(rc == LITENPU_OK && ctxs[i] != NULL,
              "CORE_ANY fallback context on core1 failed");
    }
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL,
          "CORE_ANY fallback did not fill core1 onchip");

    /* Core reset preserves live public context ONCHIP workspaces on both cores. */
    {
        uint32_t bo_reset_before = probe_active_bo_count(dev);
        CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK,
              "soft reset core0 with live public contexts failed");
        CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ONE) == LITENPU_OK,
              "soft reset core1 with live public contexts failed");
        CHECK(litenpu_onchip_reset(dev, PROBE_CORE_ZERO) == LITENPU_OK,
              "public onchip_reset core0 with live contexts failed");
        CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL &&
              litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL,
              "core reset reclaimed live public context ONCHIP reservations");
        CHECK(probe_active_bo_count(dev) == bo_reset_before,
              "core reset mutated live public context workspace BOs");
    }

    /* All cores full -> CORE_ANY context succeeds with DDR fallback and deterministic charge. */
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK,
          "public cumulative info before CORE_ANY fallback");
    free_before_fallback = info_now.mem_free_bytes;
    fallback_ctx = NULL;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = LITENPU_CORE_ANY;
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_create_context_ex(model, &ccfg, &fallback_ctx, &pdiag);
    CHECK(rc == LITENPU_OK && fallback_ctx != NULL,
          "CORE_ANY cumulative onchip context DDR fallback failed");
    CHECK(pdiag.code == LITENPU_OK && pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE,
          "CORE_ANY cumulative fallback diag code/cause mismatch");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL,
          "CORE_ANY cumulative fallback mutated onchip reservations");
    CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK,
          "public cumulative info after CORE_ANY fallback");
    CHECK(free_before_fallback - info_after.mem_free_bytes ==
          ws_charge + (uint64_t)a->exp_onchip_ctx_req,
          "CORE_ANY fallback workspace DDR charge mismatch");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "CORE_ANY cumulative fallback mutated model BOs");
    litenpu_context_destroy(fallback_ctx);
    fallback_ctx = NULL;
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL,
          "CORE_ANY fallback destroy mutated onchip reservations");

    for (i = 0u; i < PROBE_CONTEXTS_SHARED; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
    }
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "context destroy did not reclaim onchip reservations");
    CHECK(probe_active_bo_count(dev) == snap_n,
          "context destroy left stray workspace BOs");
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
          info_now.mem_free_bytes == info_model.mem_free_bytes,
          "context destroy did not restore model-only device free memory");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "context destroy mutated model BOs");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK(probe_active_bo_count(dev) == PROBE_COUNT_ZERO,
          "public cumulative model destroy leaked BOs");
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
          info_now.mem_free_bytes == info_base.mem_free_bytes,
          "public cumulative model destroy did not restore device memory");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 7: On-Chip Affinity / Admission Diagnostics / Geometry Matching ------------------------- */

static int probe_test_onchip(const probe_args_t *a)
{
    probe_metrics_t m;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_t ws_any;
    litenpu_rt_workspace_t ws_zero;
    litenpu_rt_workspace_t ws_bad;
    litenpu_rt_sync_state_t ws_any_sync, ws_zero_sync, ws_bad_sync;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_model_t rt_tmp;
    litenpu_rt_model_cfg_t rcfg;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    probe_model_snap_t snaps[PROBE_MAX_WS_BOS];
    probe_track_bo_t known[PROBE_MAX_TRACKED_BOS];
    probe_track_bo_t new_bos[PROBE_MAX_WS_BOS];
    uint32_t snap_n = 0u;
    uint32_t known_n = 0u;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    uint8_t *pkg_over = NULL;
    size_t pkg_over_len = 0u;
    lp_load_diag_t diag;
    litenpu_load_diag_t pdiag;
    litenpu_model_cfg_t mcfg;
    uint64_t free_model;
    uint64_t free_base;
    uint32_t i;
    int rc;

    CHECK(probe_measure_pkg(a->pkg_onchip, PROBE_ONCHIP_KB, false, &m) == PROBE_RESULT_OK,
          "measure onchip pkg");
    CHECK(a->exp_onchip_req > 0u && a->exp_onchip_req <= PROBE_ONCHIP_BYTES,
          "expected onchip requirement invalid");
    CHECK(m.onchip_req == a->exp_onchip_req, "measured onchip requirement mismatch");

    /* 7a. 2-core on-chip device: model/workspace affinity and per-core reservation metadata. */
    pkg = probe_read_file(a->pkg_onchip, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read onchip pkg");
    rc = probe_open_mock_ex(&dev, PROBE_CORES_TWO, PROBE_GENEROUS_VRAM,
                            PROBE_ONCHIP_KB, false, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open 2-core onchip mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "onchip info base");
    rc = probe_load_model_bytes(dev, pkg, pkg_len, PROBE_CORE_ONE, true, &model);
    CHECK(rc == LITENPU_OK && model != NULL, "load onchip model on core 1");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "onchip info model");
    free_model = info_model.mem_free_bytes;
    CHECK(info_base.mem_free_bytes - free_model == m.model_req,
          "onchip model BO charge mismatch");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt onchip model not initialized");
    CHECK(litenpu_rt_model_get_core_id(rt) == PROBE_CORE_ONE, "onchip model did not select preferred core 1");
    CHECK(litenpu_rt_model_get_onchip_required_bytes(rt) == a->exp_onchip_req,
          "runtime model onchip requirement mismatch");
    CHECK(probe_snapshot_model_bos(rt, snaps, &snap_n) == PROBE_RESULT_OK,
          "snap onchip model BOs");
    for (i = 0u; i < snap_n; ++i) {
        known[known_n].bo = snaps[i].bo;
        known[known_n].dev_addr = snaps[i].dev_addr;
        known[known_n].alloc_bytes = snaps[i].bo->alloc_bytes;
        ++known_n;
    }

    memset(&ws_any, PROBE_MEM_PATTERN, sizeof(ws_any));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.sync_state = &ws_any_sync;
    rc = litenpu_rt_workspace_init(&ws_any, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws_any), "workspace CORE_ANY onchip init failed");
    CHECK(litenpu_rt_workspace_get_preferred_core(&ws_any) == LITENPU_CORE_ANY, "workspace preferred_core not CORE_ANY");
    CHECK(litenpu_rt_workspace_get_core_id(&ws_any) == PROBE_CORE_ONE, "CORE_ANY workspace did not inherit model core 1");
    CHECK(litenpu_rt_workspace_get_onchip_required_bytes(&ws_any) == a->exp_onchip_req,
          "workspace onchip required field mismatch");
    CHECK(litenpu_rt_workspace_get_onchip_available_bytes(&ws_any) == PROBE_ONCHIP_BYTES,
          "workspace onchip available field mismatch");
    CHECK(litenpu_rt_workspace_get_caps(&ws_any)->onchip_bytes == PROBE_ONCHIP_BYTES,
          "workspace selected core caps onchip mismatch");
    CHECK(litenpu_rt_workspace_required_bytes(&ws_any) == m.ws_req, "onchip workspace required bytes mismatch");
    memset(new_bos, 0, sizeof(new_bos));
    CHECK(probe_record_new_bos(dev, &m, known, &known_n, m.ws_bo_count, new_bos) ==
          PROBE_RESULT_OK, "onchip workspace1 BO accounting");
    CHECK_FREE(dev, free_model - m.ws_req, "onchip workspace1 BO charge mismatch");

    memset(&ws_zero, PROBE_MEM_PATTERN, sizeof(ws_zero));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ZERO;
    wcfg.sync_state = &ws_zero_sync;
    rc = litenpu_rt_workspace_init(&ws_zero, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws_zero), "workspace core0 onchip init failed");
    CHECK(litenpu_rt_workspace_get_core_id(&ws_zero) == PROBE_CORE_ZERO, "workspace explicit core0 selection failed");
    CHECK(litenpu_rt_workspace_get_onchip_required_bytes(&ws_zero) == a->exp_onchip_req,
          "workspace core0 onchip requirement mismatch");
    CHECK(litenpu_rt_workspace_get_onchip_available_bytes(&ws_zero) == PROBE_ONCHIP_BYTES,
          "workspace core0 onchip available mismatch");
    CHECK(litenpu_rt_workspace_required_bytes(&ws_zero) == m.ws_req, "workspace core0 required bytes mismatch");
    memset(new_bos, 0, sizeof(new_bos));
    CHECK(probe_record_new_bos(dev, &m, known, &known_n, m.ws_bo_count, new_bos) ==
          PROBE_RESULT_OK, "onchip workspace0 BO accounting");

    memset(&ws_bad, PROBE_MEM_PATTERN, sizeof(ws_bad));
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_BAD_PREFERRED_CORE;
    wcfg.diag_out = &diag;
    wcfg.sync_state = &ws_bad_sync;
    rc = litenpu_rt_workspace_init(&ws_bad, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "invalid preferred core must return INVALID_ARG");
    CHECK(diag.code == LITENPU_ERR_INVALID_ARG, "invalid core diag code mismatch");
    CHECK(litenpu_rt_workspace_get_diag(&ws_bad)->code == LITENPU_ERR_INVALID_ARG, "stored invalid core diag mismatch");
    CHECK(litenpu_rt_workspace_is_initialized(&ws_bad) == false, "failed invalid-core workspace marked initialized");
    CHECK_FREE(dev, free_model - 2ULL * m.ws_req, "invalid core mutated memory");
    CHECK_BO_COUNT(dev, m.model_bo_count + 2u * m.ws_bo_count,
                   "invalid core leaked BOs");
    CHECK(probe_verify_model_snaps(rt, snaps, snap_n) == PROBE_RESULT_OK,
          "onchip workspace ops mutated model BOs");

    litenpu_rt_workspace_fini(&ws_zero);
    litenpu_rt_workspace_fini(&ws_any);
    CHECK_FREE(dev, free_model, "onchip workspace fini did not restore memory");
    CHECK_BO_COUNT(dev, m.model_bo_count, "onchip workspace fini leaked BOs");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK_FREE(dev, info_base.mem_free_bytes, "onchip model destroy did not restore memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "onchip model destroy leaked BOs");
    litenpu_close(dev);
    dev = NULL;

    /* 7b. Geometry-mismatched on-chip package vs zero-onchip device -> HW_CAPS_MISMATCH. */
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, PROBE_GENEROUS_VRAM, 0u, true, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open zero-onchip geometry mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "geometry info base");
    free_base = info_base.mem_free_bytes;
    model = NULL;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_HW_CAPS_MISMATCH,
          "onchip package on zero-onchip device must reject HW_CAPS_MISMATCH");
    CHECK(model == NULL, "mismatched geometry load returned non-NULL model");
    CHECK(pdiag.code == LITENPU_ERR_HW_CAPS_MISMATCH &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH,
          "public geometry mismatch diag mismatch");
    CHECK(pdiag.expected != pdiag.actual,
          "public geometry mismatch diag lacks expected/actual fields");
    CHECK_FREE(dev, free_base, "geometry mismatch load mutated memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "geometry mismatch load leaked BOs");
    memset(&rt_tmp, PROBE_MEM_PATTERN, sizeof(rt_tmp));
    litenpu_rt_model_cfg_init_default(&rcfg);
    rcfg.copy_pkg_blob = true;
    rc = litenpu_rt_model_init(&rt_tmp, dev, pkg, pkg_len, &rcfg);
    CHECK(rc == LITENPU_ERR_HW_CAPS_MISMATCH,
          "runtime init mismatch must return HW_CAPS_MISMATCH");
    CHECK(litenpu_rt_model_get_diag(&rt_tmp)->code == LITENPU_ERR_HW_CAPS_MISMATCH,
          "geometry mismatch diag code mismatch");
    CHECK_FREE(dev, free_base, "runtime geometry mismatch mutated memory");
    litenpu_close(dev);
    dev = NULL;

    /* 7c. On-chip required bytes > per-core capacity -> ARENA_TOO_SMALL with onchip diag. */
    pkg_over = probe_read_file(a->pkg_onchip_over, &pkg_over_len);
    CHECK(pkg_over != NULL && pkg_over_len > 0u, "read onchip-over fixture");
    rc = probe_open_mock_ex(&dev, PROBE_CORES_ONE, PROBE_GENEROUS_VRAM,
                            PROBE_ONCHIP_KB, false, NULL, 0u);
    CHECK(rc == LITENPU_OK && dev != NULL, "open onchip-over mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "onchip-over info base");
    free_base = info_base.mem_free_bytes;
    model = NULL;
    rc = probe_load_model_bytes(dev, pkg_over, pkg_over_len, LITENPU_CORE_ANY, true, &model);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL,
          "onchip over-capacity model load must return ARENA_TOO_SMALL");
    CHECK(model == NULL, "over-capacity load returned non-NULL model");
    CHECK_FREE(dev, free_base, "over-capacity public load mutated memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "over-capacity public load leaked BOs");
    memset(&rt_tmp, PROBE_MEM_PATTERN, sizeof(rt_tmp));
    litenpu_rt_model_cfg_init_default(&rcfg);
    rcfg.copy_pkg_blob = true;
    rcfg.preferred_core = PROBE_CORE_ZERO;
    rc = litenpu_rt_model_init(&rt_tmp, dev, pkg_over, pkg_over_len, &rcfg);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL,
          "runtime onchip over-capacity must return ARENA_TOO_SMALL");
    CHECK(litenpu_rt_model_get_diag(&rt_tmp)->code == LITENPU_ERR_ARENA_TOO_SMALL,
          "onchip over-capacity diag code mismatch");
    CHECK(litenpu_rt_model_get_diag(&rt_tmp)->required_onchip_bytes ==
          (uint32_t)a->exp_onchip_over_req, "onchip over-capacity required mismatch");
    CHECK(litenpu_rt_model_get_diag(&rt_tmp)->available_onchip_bytes ==
          (uint32_t)PROBE_ONCHIP_BYTES, "onchip over-capacity available mismatch");
    CHECK_FREE(dev, free_base, "runtime onchip over-capacity mutated memory");
    CHECK_BO_COUNT(dev, PROBE_COUNT_ZERO, "runtime onchip over-capacity leaked BOs");
    litenpu_close(dev);

    CHECK(probe_check_public_onchip_cumulative(a) == PROBE_RESULT_OK,
          "public cumulative onchip diagnostics");

    free(pkg_over);
    free(pkg);
    printf("PASS onchip\n");
    return PROBE_RESULT_OK;
}

/* Entry Point ---------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    probe_args_t args;
    const char *case_name;

    if (argc != PROBE_EXPECTED_ARGC) {
        fprintf(stderr, "usage: %s <case> <pkg0> <pkg_onchip> <pkg_onchip_over> "
                        "<pkg_arena_fail> <exp_onchip> <exp_onchip_over> <exp_arena_fail> "
                        "<pkg_onchip_ctx> <exp_onchip_ctx>\n",
                argv[0]);
        return PROBE_RESULT_FAIL;
    }
    case_name = argv[PROBE_ARG_CASE];
    g_cur_case = case_name;
    memset(&args, 0, sizeof(args));
    args.pkg0 = argv[PROBE_ARG_PKG0];
    args.pkg_onchip = argv[PROBE_ARG_PKG_ONCHIP];
    args.pkg_onchip_over = argv[PROBE_ARG_PKG_ONCHIP_OVER];
    args.pkg_arena_fail = argv[PROBE_ARG_PKG_ARENA_FAIL];
    args.exp_onchip_req = strtoull(argv[PROBE_ARG_EXP_ONCHIP], NULL, 0);
    args.exp_onchip_over_req = strtoull(argv[PROBE_ARG_EXP_ONCHIP_OVER], NULL, 0);
    args.exp_arena_fail_req = strtoull(argv[PROBE_ARG_EXP_ARENA_FAIL], NULL, 0);
    args.pkg_onchip_ctx = argv[PROBE_ARG_PKG_ONCHIP_CTX];
    args.exp_onchip_ctx_req = strtoull(argv[PROBE_ARG_EXP_ONCHIP_CTX], NULL, 0);

    if (strcmp(case_name, "admission") == 0) {
        return probe_test_admission(&args);
    }
    if (strcmp(case_name, "multi_model") == 0) {
        return probe_test_multi_model(&args);
    }
    if (strcmp(case_name, "concurrent_load") == 0) {
        return probe_test_concurrent_load(&args);
    }
    if (strcmp(case_name, "concurrent_workspace") == 0) {
        return probe_test_concurrent_workspace(&args);
    }
    if (strcmp(case_name, "shared_model") == 0) {
        return probe_test_shared_model(&args);
    }
    if (strcmp(case_name, "workspace_admission") == 0) {
        return probe_test_workspace_admission(&args);
    }
    if (strcmp(case_name, "workspace_isolation") == 0) {
        return probe_test_workspace_isolation(&args);
    }
    if (strcmp(case_name, "onchip") == 0) {
        return probe_test_onchip(&args);
    }
    fprintf(stderr, "Unknown case: %s\n", case_name);
    return PROBE_RESULT_FAIL;
}
"""


if __name__ == "__main__":
    unittest.main()
