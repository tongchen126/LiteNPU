#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4/5 serial plan executor and real-HWTileDesc C mock CommandRing 0-ULP gates.

Scope note (Phase 4 vs Phase 5 split):
  `TestPlanExecutorSerialV6CMockRing` owns the Phase 4 minimal loader/binding +
  C mock backend default `CommandRing v2` (`CMDQ_WPTR` -> `mock_step_cmdq` ->
  `litenpu_mock_exec_tile_desc`) execution proof through
  `test/c_fixtures/v6_mock_ring_probe.c`: validated v6 package load, LCP2
  constants/span slab population, `lp_binding_apply_relocs` width32/width64
  patching, declared-order CommandRing submission, 0-ULP comparison against the
  independent clean-room v6 numpy oracle (`compiler.emulator.GoldenTileEmulator`),
  address-independent base maps, all-zero weights, `OP_SET_BASE` binding mode,
  and loader/binder/mock fault negatives.

  `TestPlanExecutorSerialPhase5Production` extends this file with the Phase 5
  production serial executor/runner tests on the real v6 `HWTileDesc` +
  `CommandRing` mock path via a generated host C probe under
  `build/refactor/P5/TEST_EXECUTOR/`: declared-order 0-ULP execution,
  `engine_id` classification-only/resource-selection checks (no hardware
  concurrency or overlap claim), `waits_on` static validation and cleared-waits
  BAD_PLAN rejection, independent WAW/WAR conflict-closure rejection, hybrid
  HW/CPU ordering, and deterministic ABI v3 `tile_loop.pipe_depth > 0`
  `UNSUPPORTED_OP` rejection. No test in this file is skipped.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    get_build_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from test.harness.mock_plan_runtime import build_synthetic_gemm_package
from test.harness.models import build_parametric_deconv_onnx
from test.harness.validator_sources import _validator_sources

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUILD_DIR = get_build_dir("refactor", "P4", "RT2")
_EXEC_BUILD_DIR = get_build_dir("refactor", "P5", "TEST_EXECUTOR")
_PROBE_SRC = _REPO_ROOT / "test" / "c_fixtures" / "v6_mock_ring_probe.c"
_LOADER_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"
_BACKEND_MOCK_SRC = _REPO_ROOT / "driver" / "backends" / "backend_mock.c"
_MOCK_TILE_SRC = _REPO_ROOT / "driver" / "backends" / "mock_tile_exec.c"
_INTERNAL_INC = _REPO_ROOT / "driver" / "include" / "internal"
_PUBLIC_INC = _REPO_ROOT / "driver" / "include"
_COMMON_INC = _REPO_ROOT / "driver" / "common"
_BACKENDS_INC = _REPO_ROOT / "driver" / "backends"
_EXEC_PROBE_SRC = _EXEC_BUILD_DIR / "phase5_runner_probe.c"

_PROBE_BIN: Path | None = None
_EXEC_PROBE_BIN: Path | None = None

# Status/CommandRing bits mirrored from `driver/include/internal/litenpu_hw_regs.h`.
_STATUS_DMA_ERR = 1 << 2
_STATUS_CFG_ERR = 1 << 3
_STATUS_DONE = 1 << 1
_STATUS_ERR_MASK = _STATUS_DMA_ERR | _STATUS_CFG_ERR | (1 << 4)
_CMDQ_STATUS_BUSY = 1 << 0
_CMDQ_STATUS_IDLE = 1 << 1
_CMDQ_STATUS_ERR = 1 << 2
_CMDQ_STATUS_DMA_ERR = 1 << 3
_CMDQ_STATUS_CFG_ERR = 1 << 4
_IRQ_FENCE_DONE = 1 << 0
_IRQ_ERR_HALT = 1 << 1


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        if not gcc:
            raise AssertionError("host gcc is required for v6_mock_ring_probe (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def compile_v6_mock_ring_probe() -> Path:
    """Compile the host C mock-ring probe with strict C99 flags and mock backend."""
    global _PROBE_BIN
    if _PROBE_BIN is not None and _PROBE_BIN.exists():
        return _PROBE_BIN
    cc = _find_cc()
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    common_flags = ["-Wall", "-Wextra", "-Werror", "-O1"]
    strict_c99 = [*common_flags, "-std=c99"]
    gnu_backend = [
        *common_flags,
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
    ]
    jobs = (
        (
            _PROBE_SRC,
            _BUILD_DIR / "v6_mock_ring_probe.o",
            [*strict_c99, "-I", str(_INTERNAL_INC), "-I", str(_COMMON_INC)],
        ),
        (
            _LOADER_SRC,
            _BUILD_DIR / "litenpu_plan_loader.o",
            [*strict_c99, "-I", str(_INTERNAL_INC)],
        ),
        *(
            (
                src,
                _BUILD_DIR / f"{src.stem}.o",
                [*strict_c99, "-I", str(_INTERNAL_INC)],
            )
            for src in _validator_sources()
        ),
        (
            _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c",
            _BUILD_DIR / "litenpu_reloc_binding.o",
            [*strict_c99, "-I", str(_INTERNAL_INC)],
        ),
        (
            _BACKEND_MOCK_SRC,
            _BUILD_DIR / "backend_mock.o",
            [
                *gnu_backend,
                "-I", str(_INTERNAL_INC),
                "-I", str(_COMMON_INC),
                "-I", str(_BACKENDS_INC),
            ],
        ),
        (
            _MOCK_TILE_SRC,
            _BUILD_DIR / "mock_tile_exec.o",
            [
                *gnu_backend,
                "-I", str(_INTERNAL_INC),
                "-I", str(_COMMON_INC),
                "-I", str(_BACKENDS_INC),
            ],
        ),
    )
    objs: list[Path] = []
    for src, obj, flags in jobs:
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"strict compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            )
        objs.append(obj)
    probe_bin = _BUILD_DIR / "v6_mock_ring_probe"
    link = [*cc, *[str(o) for o in objs], "-pthread", "-lm", "-o", str(probe_bin)]
    proc = subprocess.run(link, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"probe link failed:\n{proc.stdout}{proc.stderr}")
    _PROBE_BIN = probe_bin
    return probe_bin


def run_v6_mock_ring_probe(
    probe: Path,
    pkg_bytes: bytes,
    *,
    geom_fields: tuple[int, ...] | list[int] | None,
    features: int = 0,
    input_bytes: bytes | None = None,
    expected_bytes: bytes | None = None,
    emit_output: bool = False,
    expect_load_rc: int = 0,
    expect_bind_rc: int = 0,
    expect_ring_ok: int = 1,
    expect_ring_err_mask: int = 0,
    expect_err_idx: int | None = None,
    extra_args: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, str], bytes | None]:
    """Run the host C probe and return (parsed key=value fields, emitted bytes)."""
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    emitted: bytes | None = None
    with tempfile.TemporaryDirectory(prefix="case_", dir=str(_BUILD_DIR)) as td:
        work = Path(td)
        pkg_path = work / "pkg.bin"
        pkg_path.write_bytes(pkg_bytes)
        cmd = [
            str(probe),
            "--pkg", str(pkg_path),
            "--features", str(int(features)),
            "--expect-load-rc", str(int(expect_load_rc)),
            "--expect-bind-rc", str(int(expect_bind_rc)),
            "--expect-ring-ok", str(int(expect_ring_ok)),
        ]
        if geom_fields is not None:
            if len(geom_fields) != 7:
                raise AssertionError("geom_fields must have 7 values")
            cmd += ["--geom", ",".join(str(int(x)) for x in geom_fields)]
        if input_bytes is not None:
            in_path = work / "input.bin"
            in_path.write_bytes(input_bytes)
            cmd += ["--input", str(in_path)]
        if expected_bytes is not None:
            exp_path = work / "expected.bin"
            exp_path.write_bytes(expected_bytes)
            cmd += ["--expected", str(exp_path)]
        if emit_output:
            out_path = work / "output.bin"
            cmd += ["--emit-output", str(out_path)]
        if expect_ring_err_mask:
            cmd += ["--expect-ring-err-mask", str(int(expect_ring_err_mask))]
        if expect_err_idx is not None:
            cmd += ["--expect-err-idx", str(int(expect_err_idx))]
        cmd += [str(x) for x in extra_args]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                "v6_mock_ring_probe failed "
                f"(rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        fields: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields[key] = value
        if fields.get("result") != "PASS":
            raise AssertionError(f"probe result not PASS:\n{proc.stdout}\n{proc.stderr}")
        if emit_output:
            out_path = work / "output.bin"
            if not out_path.exists():
                raise AssertionError("probe did not emit output file")
            emitted = out_path.read_bytes()
    return fields, emitted


def build_micro_gemm_onnx() -> onnx.ModelProto:
    """Deterministic inline 2-layer INT8 QDQ GEMM model matching micro_gemm_odd_m1."""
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


def geom_fields_from_hw_geometry(geom: object) -> list[int]:
    return [
        int(getattr(geom, "tile_m")),
        int(getattr(geom, "tile_n")),
        int(getattr(geom, "tile_k")),
        int(getattr(geom, "simd_k")),
        int(getattr(geom, "lanes_n")),
        int(getattr(geom, "dma_bus_width")),
        int(getattr(geom, "onchip_arena_bytes")),
    ]


def plan_single_span(parsed: ps.ParsedPackage, slot: int) -> tuple[int, int]:
    spans = {
        (int(s.byte_offset), int(s.byte_len))
        for t in parsed.tensors
        for s in t.spans
        if int(s.buffer_slot) == int(slot)
    }
    if len(spans) != 1:
        raise AssertionError(
            f"expected exactly one unique span in buffer slot {slot}, got {sorted(spans)}"
        )
    return next(iter(spans))


def oracle_output_bytes(
    pkg_bytes: bytes,
    hw_config: HardwareConfig,
    input_bytes: bytes,
) -> bytes:
    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_config)
    q_in = np.frombuffer(input_bytes, dtype=np.int8).copy()
    out = np.asarray(emu.run(q_in), dtype=np.int8)
    return out.view(np.uint8).reshape(-1).tobytes()


# Phase 5 Production Serial Executor/Runner Probe (generated under build/) ------------------------

_PHASE5_PROBE_C = r'''/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Generated host Phase 5 serial executor/runner probe (test artifact; written
 * under build/ by test/test_plan_executor_serial.py). Drives the production
 * model/runner/executor path on the opt-in mock backend (`mock://`) and reports
 * 0-ULP output comparison, plan summary, runner stats, and mock CommandRing
 * registers.
 */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_plan.h"
#include "litenpu_session.h"

#define PROBE_GEOM_FIELD_COUNT 7u
#define PROBE_HEX_LIMIT 128u
#define PROBE_MAX_RUNS 4u
#define PROBE_RUNS_DEFAULT 1u
#define PROBE_REJECT_REPEAT 2u
#define PROBE_FIRST_MISMATCH_NONE UINT64_MAX
#define PROBE_MODE_RUN 0
#define PROBE_MODE_REJECT 1
#define PROBE_OK 0
#define PROBE_FAIL 1
#define PROBE_USAGE 2
#define PROBE_TRUE 1
#define PROBE_FALSE 0
#define PROBE_CORE_ID 0u
#define PROBE_MOCK_CORES 1u
#define PROBE_U32_MAX 0xFFFFFFFFu
#define PROBE_U8_MAX 255u
#define PROBE_BITS_PER_BYTE 8u
#define PROBE_KB_BYTES 1024u
#define PROBE_OUT_TAIL_BYTES 64u
#define PROBE_INT32_MAX 2147483647L
#define PROBE_INT32_MIN (-PROBE_INT32_MAX - 1L)
#define PROBE_STDIO_OK 0L
#define PROBE_ALLOC_MIN_BYTES 1u
#define PROBE_EMPTY_FILE_BYTES 0u
#define PROBE_DEFAULT_FEATURES LITENPU_FEAT_FULL
#define PROBE_EXPECT_MATCHED 1
#define PROBE_EXPECT_UNUSED (-1)

typedef struct {
    int              mode;
    const char      *pkg_path;
    const char      *input_path;
    const char      *expected_path;
    const char      *emit_path;
    const char      *fallback;
    lp_hw_geometry_t geom;
    int              have_geom;
    uint32_t         features;
    int              have_features;
    uint32_t         runs;
    int              expect_rc;
    int              have_expect_rc;
    uint32_t         timeout_ms;
    int              have_timeout;
} probe_args_t;

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    size_t n;
    uint8_t *buf;

    *len_out = PROBE_EMPTY_FILE_BYTES;
    if (path == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, PROBE_STDIO_OK, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L || fseek(fp, PROBE_STDIO_OK, SEEK_SET) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    n = (size_t)sz;
    buf = (uint8_t *)malloc((n > 0u) ? n : PROBE_ALLOC_MIN_BYTES);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (n > 0u && fread(buf, 1u, n, fp) != n) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = n;
    return buf;
}

static int probe_write_file(const char *path, const uint8_t *data, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return PROBE_FALSE;
    }
    if (len > 0u && fwrite(data, 1u, len, fp) != len) {
        (void)fclose(fp);
        return PROBE_FALSE;
    }
    return (fclose(fp) == 0) ? PROBE_TRUE : PROBE_FALSE;
}

static int probe_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long val;

    if (s == NULL || s[0] == '\0' || s[0] == '-') {
        return PROBE_FALSE;
    }
    errno = 0;
    val = strtoull(s, &end, 0);
    if (errno != 0 || end == s || end == NULL || *end != '\0') {
        return PROBE_FALSE;
    }
    *out = (uint64_t)val;
    return PROBE_TRUE;
}

static int probe_parse_i32(const char *s, int *out)
{
    char *end = NULL;
    long val;

    if (s == NULL || s[0] == '\0') {
        return PROBE_FALSE;
    }
    errno = 0;
    val = strtol(s, &end, 0);
    if (errno != 0 || end == s || end == NULL || *end != '\0' ||
        val < PROBE_INT32_MIN || val > PROBE_INT32_MAX) {
        return PROBE_FALSE;
    }
    *out = (int)val;
    return PROBE_TRUE;
}

static int probe_parse_geometry(const char *s, lp_hw_geometry_t *geom)
{
    char buf[256];
    char *p = buf;
    uint32_t vals[PROBE_GEOM_FIELD_COUNT];
    size_t len = strlen(s);
    uint32_t i;

    if (len == 0u || len >= sizeof(buf)) {
        return PROBE_FALSE;
    }
    memcpy(buf, s, len + 1u);
    memset(geom, 0, sizeof(*geom));
    for (i = 0u; i < PROBE_GEOM_FIELD_COUNT; ++i) {
        char *comma = strchr(p, ',');
        uint64_t v = 0u;
        if (i + 1u < PROBE_GEOM_FIELD_COUNT) {
            if (comma == NULL) {
                return PROBE_FALSE;
            }
            *comma = '\0';
        } else if (comma != NULL) {
            return PROBE_FALSE;
        }
        if (!probe_parse_u64(p, &v) || v > (uint64_t)PROBE_U32_MAX) {
            return PROBE_FALSE;
        }
        vals[i] = (uint32_t)v;
        p = (comma != NULL) ? (comma + 1) : p;
    }
    geom->tile_m = vals[0];
    geom->tile_n = vals[1];
    geom->tile_k = vals[2];
    geom->simd_k = vals[3];
    geom->lanes_n = vals[4];
    geom->dma_bus_width = vals[5];
    geom->onchip_arena_bytes = vals[6];
    geom->reserved = 0u;
    geom->hash = lp_hw_geometry_compute_hash(geom);
    return PROBE_TRUE;
}

static int probe_parse_args(int argc, char **argv, probe_args_t *a)
{
    int i;

    memset(a, 0, sizeof(*a));
    a->mode = PROBE_MODE_RUN;
    a->runs = PROBE_RUNS_DEFAULT;
    a->fallback = "auto";
    a->features = PROBE_DEFAULT_FEATURES;

    for (i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *val = NULL;

#define PROBE_NEED_VAL() do { \
            if (i + 1 >= argc) { \
                fprintf(stderr, "missing value for %s\n", arg); \
                return PROBE_FALSE; \
            } \
            val = argv[++i]; \
        } while (0)

        if (strcmp(arg, "--mode") == 0) {
            PROBE_NEED_VAL();
            if (strcmp(val, "run") == 0) {
                a->mode = PROBE_MODE_RUN;
            } else if (strcmp(val, "reject") == 0) {
                a->mode = PROBE_MODE_REJECT;
            } else {
                return PROBE_FALSE;
            }
        } else if (strcmp(arg, "--pkg") == 0) {
            PROBE_NEED_VAL();
            a->pkg_path = val;
        } else if (strcmp(arg, "--input") == 0) {
            PROBE_NEED_VAL();
            a->input_path = val;
        } else if (strcmp(arg, "--expected") == 0) {
            PROBE_NEED_VAL();
            a->expected_path = val;
        } else if (strcmp(arg, "--emit") == 0) {
            PROBE_NEED_VAL();
            a->emit_path = val;
        } else if (strcmp(arg, "--fallback") == 0) {
            PROBE_NEED_VAL();
            a->fallback = val;
        } else if (strcmp(arg, "--geom") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_geometry(val, &a->geom)) {
                return PROBE_FALSE;
            }
            a->have_geom = PROBE_TRUE;
        } else if (strcmp(arg, "--features") == 0) {
            uint64_t u = 0u;
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > (uint64_t)PROBE_U32_MAX) {
                return PROBE_FALSE;
            }
            a->features = (uint32_t)u;
            a->have_features = PROBE_TRUE;
        } else if (strcmp(arg, "--runs") == 0) {
            uint64_t u = 0u;
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u == 0u || u > (uint64_t)PROBE_MAX_RUNS) {
                return PROBE_FALSE;
            }
            a->runs = (uint32_t)u;
        } else if (strcmp(arg, "--expect-rc") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_i32(val, &a->expect_rc)) {
                return PROBE_FALSE;
            }
            a->have_expect_rc = PROBE_TRUE;
        } else if (strcmp(arg, "--timeout-ms") == 0) {
            uint64_t u = 0u;
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > (uint64_t)PROBE_U32_MAX) {
                return PROBE_FALSE;
            }
            a->timeout_ms = (uint32_t)u;
            a->have_timeout = PROBE_TRUE;
        } else {
            fprintf(stderr, "unknown arg: %s\n", arg);
            return PROBE_FALSE;
        }
#undef PROBE_NEED_VAL
    }
    if (a->pkg_path == NULL || !a->have_geom) {
        fprintf(stderr, "missing --pkg or --geom\n");
        return PROBE_FALSE;
    }
    if (a->mode == PROBE_MODE_REJECT && !a->have_expect_rc) {
        fprintf(stderr, "reject mode requires --expect-rc\n");
        return PROBE_FALSE;
    }
    return PROBE_TRUE;
}

static int probe_open_mock(const probe_args_t *a, litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    uint32_t onchip_kb;
    int rc;

    if ((a->geom.onchip_arena_bytes % PROBE_KB_BYTES) != 0u) {
        printf("error=onchip_geometry_not_kb_multiple\n");
        return PROBE_FAIL;
    }
    onchip_kb = a->geom.onchip_arena_bytes / PROBE_KB_BYTES;
    if (a->geom.tile_m == 0u || a->geom.tile_m > PROBE_U8_MAX ||
        a->geom.tile_n == 0u || a->geom.tile_n > PROBE_U8_MAX ||
        a->geom.tile_k == 0u || a->geom.tile_k > PROBE_U8_MAX ||
        a->geom.simd_k == 0u || a->geom.simd_k > PROBE_U8_MAX ||
        a->geom.lanes_n == 0u || a->geom.lanes_n > PROBE_U8_MAX ||
        (a->geom.dma_bus_width % PROBE_BITS_PER_BYTE) != 0u ||
        a->geom.dma_bus_width == 0u ||
        (a->geom.dma_bus_width / PROBE_BITS_PER_BYTE) > PROBE_U8_MAX ||
        onchip_kb > LITENPU_TOPOLOGY_ONCHIP_KB_MASK) {
        printf("error=mock_geometry_range\n");
        return PROBE_FAIL;
    }

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = PROBE_MOCK_CORES;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = a->features;
    mcfg.tile_m = (uint8_t)a->geom.tile_m;
    mcfg.tile_n = (uint8_t)a->geom.tile_n;
    mcfg.tile_k = (uint8_t)a->geom.tile_k;
    mcfg.simd_k = (uint8_t)a->geom.simd_k;
    mcfg.lanes_n = (uint8_t)a->geom.lanes_n;
    mcfg.dma_bytes = (uint8_t)(a->geom.dma_bus_width / PROBE_BITS_PER_BYTE);
    if (onchip_kb == 0u) {
        mcfg.use_zero_onchip = true;
        mcfg.onchip_kb = 0u;
    } else {
        mcfg.use_zero_onchip = false;
        mcfg.onchip_kb = onchip_kb;
    }
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri("mock://", &dcfg, dev_out);
    printf("mock_open_rc=%d\n", rc);
    if (rc != LITENPU_OK || *dev_out == NULL) {
        return PROBE_FAIL;
    }
    return PROBE_OK;
}

static int probe_apply_fallback(const char *name, litenpu_runner_cfg_t *rcfg)
{
    if (strcmp(name, "auto") == 0) {
        rcfg->fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    } else if (strcmp(name, "disabled") == 0) {
        rcfg->fallback_policy = LITENPU_FALLBACK_DISABLED;
    } else if (strcmp(name, "force_cpu") == 0) {
        rcfg->fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
    } else {
        printf("error=unknown_fallback\n");
        return PROBE_FAIL;
    }
    return PROBE_OK;
}

static uint32_t probe_compare(
    const uint8_t *actual,
    const uint8_t *expected,
    size_t         len,
    uint64_t      *first_out)
{
    size_t i;
    uint32_t mism = 0u;

    *first_out = PROBE_FIRST_MISMATCH_NONE;
    for (i = 0u; i < len; ++i) {
        if (actual[i] != expected[i]) {
            if (*first_out == PROBE_FIRST_MISMATCH_NONE) {
                *first_out = (uint64_t)i;
            }
            mism += 1u;
        }
    }
    return mism;
}

static int probe_reject(
    const probe_args_t *a,
    litenpu_device_t   *dev,
    const uint8_t      *pkg,
    size_t              pkg_len)
{
    litenpu_runner_cfg_t rcfg;
    litenpu_model_cfg_t mcfg;
    int runner_rc[PROBE_REJECT_REPEAT];
    int model_rc[PROBE_REJECT_REPEAT];
    int failures = 0;
    int runner_all_null = PROBE_TRUE;
    int model_all_null = PROBE_TRUE;
    uint32_t i;

    litenpu_runner_cfg_init_default(&rcfg);
    if (a->have_timeout) {
        rcfg.timeout_ms = a->timeout_ms;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = false;
    for (i = 0u; i < PROBE_REJECT_REPEAT; ++i) {
        litenpu_runner_t *runner = NULL;
        litenpu_model_t *model = NULL;
        runner_rc[i] = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
        if (runner != NULL) {
            runner_all_null = PROBE_FALSE;
            litenpu_runner_destroy(runner);
            failures += 1;
        }
        model_rc[i] = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
        if (model != NULL) {
            model_all_null = PROBE_FALSE;
            litenpu_model_destroy(model);
            failures += 1;
        }
    }
    printf("expect_rc=%d\n", a->expect_rc);
    for (i = 0u; i < PROBE_REJECT_REPEAT; ++i) {
        printf("runner_rc%u=%d\n", (unsigned)i, runner_rc[i]);
        printf("model_load_rc%u=%d\n", (unsigned)i, model_rc[i]);
        if (runner_rc[i] != a->expect_rc || model_rc[i] != a->expect_rc) {
            failures += 1;
        }
    }
    printf("runner_null=%d\n", runner_all_null);
    printf("model_null=%d\n", model_all_null);
    printf("result=%s\n", (failures == 0) ? "PASS" : "FAIL");
    return (failures == 0) ? PROBE_OK : PROBE_FAIL;
}

static int probe_run(
    const probe_args_t *a,
    litenpu_device_t   *dev,
    const uint8_t      *pkg,
    size_t              pkg_len)
{
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_run_stats_t stats;
    uint32_t num_in = 0u;
    uint32_t num_out = 0u;
    uint32_t summary_layers = 0u;
    uint32_t summary_hw = 0u;
    uint32_t summary_cpu = 0u;
    uint32_t summary_arena = 0u;
    uint32_t out_bytes = 0u;
    uint32_t in_bytes = 0u;
    uint32_t storage_bytes = 0u;
    uint8_t *in_buf = NULL;
    uint8_t *exp_buf = NULL;
    uint8_t *out_buf = NULL;
    size_t in_len = 0u;
    size_t exp_len = 0u;
    uint32_t r;
    uint32_t total_mism = 0u;
    uint64_t first_mism = PROBE_FIRST_MISMATCH_NONE;
    int failures = 0;
    int rc;
    int last_run_rc = LITENPU_OK;

    litenpu_runner_cfg_init_default(&rcfg);
    if (a->have_timeout) {
        rcfg.timeout_ms = a->timeout_ms;
    }
    rc = probe_apply_fallback(a->fallback, &rcfg);
    if (rc != PROBE_OK) {
        printf("result=FAIL\n");
        return PROBE_USAGE;
    }
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    printf("runner_create_rc=%d\n", rc);
    if (rc != LITENPU_OK || runner == NULL) {
        printf("runner_null=%d\n", PROBE_TRUE);
        printf("result=FAIL\n");
        return PROBE_FAIL;
    }
    printf("runner_null=%d\n", PROBE_FALSE);
    num_in = litenpu_runner_num_inputs(runner);
    num_out = litenpu_runner_num_outputs(runner);
    printf("num_inputs=%u\n", num_in);
    printf("num_outputs=%u\n", num_out);
    if ((num_in != 0u && num_in != 1u) || (num_out != 0u && num_out != 1u)) {
        printf("error=unsupported_io_count\n");
        failures += 1;
    }
    if (failures == 0 && num_in == 1u) {
        memset(&in_info, 0, sizeof(in_info));
        rc = litenpu_runner_get_input_info(runner, 0u, &in_info);
        if (rc != LITENPU_OK) {
            printf("error=input_info\n");
            failures += 1;
        } else {
            in_bytes = in_info.byte_size;
            storage_bytes = in_bytes;
            if (litenpu_io_storage_bytes(&in_info, &storage_bytes) != 0) {
                printf("error=io_storage_bytes\n");
                failures += 1;
            }
            printf("input_bytes=%u\n", in_bytes);
            printf("input_storage_bytes=%u\n", storage_bytes);
            if (a->input_path == NULL) {
                printf("error=missing_input\n");
                failures += 1;
            } else {
                in_buf = probe_read_file(a->input_path, &in_len);
                if (in_buf == NULL) {
                    printf("error=input_read\n");
                    failures += 1;
                } else if (in_len != (size_t)in_bytes &&
                           !(litenpu_io_requires_prepack(&in_info) &&
                             in_len == (size_t)storage_bytes)) {
                    printf("error=input_length_mismatch\n");
                    printf("input_file_bytes=%llu\n", (unsigned long long)in_len);
                    failures += 1;
                }
            }
        }
    }
    if (failures == 0 && num_out == 1u) {
        memset(&out_info, 0, sizeof(out_info));
        rc = litenpu_runner_get_output_info(runner, 0u, &out_info);
        if (rc != LITENPU_OK) {
            printf("error=output_info\n");
            failures += 1;
        } else {
            out_bytes = out_info.byte_size;
            printf("output_bytes=%u\n", out_bytes);
            out_buf = (uint8_t *)calloc((size_t)out_bytes + PROBE_OUT_TAIL_BYTES, 1u);
            if (out_buf == NULL) {
                printf("error=output_alloc\n");
                failures += 1;
            }
            if (a->expected_path == NULL) {
                printf("error=missing_expected\n");
                failures += 1;
            } else {
                exp_buf = probe_read_file(a->expected_path, &exp_len);
                if (exp_buf == NULL) {
                    printf("error=expected_read\n");
                    failures += 1;
                } else if (exp_len != (size_t)out_bytes) {
                    printf("error=expected_length_mismatch\n");
                    printf("expected_file_bytes=%llu\n", (unsigned long long)exp_len);
                    failures += 1;
                }
            }
        }
    }
    (void)litenpu_runner_get_pkg_summary(runner, &summary_layers, &summary_hw,
                                         &summary_cpu, &summary_arena);
    printf("summary_layers=%u\n", summary_layers);
    printf("summary_hw_layers=%u\n", summary_hw);
    printf("summary_cpu_layers=%u\n", summary_cpu);
    printf("summary_arena_bytes=%u\n", summary_arena);
    printf("pure_hw_single_seg=%d\n", litenpu_runner_is_pure_hw_single_seg(runner) ? 1 : 0);

    if (failures == 0) {
        for (r = 0u; r < a->runs; ++r) {
            uint32_t mism = 0u;
            memset(&stats, 0, sizeof(stats));
            if (out_buf != NULL && out_bytes > 0u) {
                memset(out_buf, 0, (size_t)out_bytes);
            }
            if (num_in == 0u && num_out == 0u) {
                last_run_rc = litenpu_runner_run_multi(runner, NULL, 0u, NULL, 0u, &stats);
            } else {
                last_run_rc = litenpu_runner_run(runner, in_buf, in_len, out_buf,
                                                 (size_t)out_bytes, &stats);
            }
            if (last_run_rc != LITENPU_OK) {
                printf("run_failed_index=%u\n", r);
                failures += 1;
                break;
            }
            if (exp_buf != NULL && out_buf != NULL) {
                uint64_t first = PROBE_FIRST_MISMATCH_NONE;
                mism = probe_compare(out_buf, exp_buf, (size_t)out_bytes, &first);
                if (mism != 0u) {
                    if (first_mism == PROBE_FIRST_MISMATCH_NONE) {
                        first_mism = first;
                    }
                    total_mism += mism;
                    failures += 1;
                }
                printf("run_mismatch_%u=%u\n", r, mism);
            }
        }
    }
    printf("run_rc=%d\n", last_run_rc);
    printf("checked_bytes=%u\n", (exp_buf != NULL) ? out_bytes : 0u);
    if (exp_buf != NULL) {
        printf("expected_match=%d\n",
               (total_mism == 0u) ? PROBE_EXPECT_MATCHED : PROBE_FALSE);
    } else {
        printf("expected_match=%d\n", PROBE_EXPECT_UNUSED);
    }
    printf("mismatch_count=%u\n", total_mism);
    printf("first_mismatch=%llu\n", (unsigned long long)first_mism);
    printf("output_hex=");
    if (out_buf != NULL && out_bytes <= PROBE_HEX_LIMIT) {
        uint32_t i;
        for (i = 0u; i < out_bytes; ++i) {
            printf("%02x", (unsigned)out_buf[i]);
        }
    }
    printf("\n");
    if (a->emit_path != NULL && out_buf != NULL && failures == 0) {
        if (!probe_write_file(a->emit_path, out_buf, (size_t)out_bytes)) {
            printf("emit_output_error=1\n");
            failures += 1;
        } else {
            printf("emit_output=1\n");
        }
    }
    if (failures == 0) {
        uint32_t core = PROBE_CORE_ID;
        uint32_t status = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_STATUS);
        uint32_t cmdq_status = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_CMDQ_STATUS);
        uint32_t rptr = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_CMDQ_RPTR);
        uint32_t wptr = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_CMDQ_WPTR);
        uint32_t completed_seq = dev->ops->reg_read32(dev->bctx, core,
                                                      LITENPU_REG_CMDQ_COMPLETED_SEQ);
        uint32_t err_idx = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_CMDQ_ERR_IDX);
        uint32_t irq_status = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_IRQ_STATUS);
        uint32_t perf_cycles = dev->ops->reg_read32(dev->bctx, core, LITENPU_REG_PERF_CYCLES);
        uint32_t perf_stall = dev->ops->reg_read32(dev->bctx, core,
                                                   LITENPU_REG_PERF_STALL_CYCLES);
        printf("stats_total_layers=%u\n", stats.total_layers);
        printf("stats_hw_layers=%u\n", stats.hw_layers);
        printf("stats_cpu_layers=%u\n", stats.cpu_fallback_layers);
        printf("stats_logical_ops=%llu\n", (unsigned long long)stats.logical_ops);
        printf("stats_padded_ops=%llu\n", (unsigned long long)stats.padded_ops);
        printf("stats_hw_cycles=%llu\n", (unsigned long long)stats.hw_cycles);
        printf("stats_stall_cycles=%llu\n", (unsigned long long)stats.stall_cycles);
        printf("stats_elapsed_us=%llu\n", (unsigned long long)stats.elapsed_us);
        printf("stats_gops_x100=%u\n", stats.gops_x100);
        printf("status=0x%x\n", (unsigned)status);
        printf("cmdq_status=0x%x\n", (unsigned)cmdq_status);
        printf("cmdq_rptr=%u\n", (unsigned)rptr);
        printf("cmdq_wptr=%u\n", (unsigned)wptr);
        printf("cmdq_completed_seq=%u\n", (unsigned)completed_seq);
        printf("cmdq_err_idx=%u\n", (unsigned)err_idx);
        printf("irq_status=0x%x\n", (unsigned)irq_status);
        printf("perf_cycles=%u\n", (unsigned)perf_cycles);
        printf("perf_stall_cycles=%u\n", (unsigned)perf_stall);
    }
    printf("result=%s\n", (failures == 0) ? "PASS" : "FAIL");

    if (out_buf != NULL) {
        free(out_buf);
    }
    if (exp_buf != NULL) {
        free(exp_buf);
    }
    if (in_buf != NULL) {
        free(in_buf);
    }
    litenpu_runner_destroy(runner);
    return (failures == 0) ? PROBE_OK : PROBE_FAIL;
}

int main(int argc, char **argv)
{
    probe_args_t args;
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    int rc;

    if (!probe_parse_args(argc, argv, &args)) {
        fprintf(stderr, "usage error\n");
        return PROBE_USAGE;
    }
    pkg = probe_read_file(args.pkg_path, &pkg_len);
    if (pkg == NULL) {
        fprintf(stderr, "failed to read package\n");
        return PROBE_USAGE;
    }
    rc = probe_open_mock(&args, &dev);
    if (rc != PROBE_OK) {
        printf("result=FAIL\n");
        free(pkg);
        return PROBE_FAIL;
    }
    if (args.mode == PROBE_MODE_REJECT) {
        rc = probe_reject(&args, dev, pkg, pkg_len);
    } else {
        rc = probe_run(&args, dev, pkg, pkg_len);
    }
    litenpu_close(dev);
    free(pkg);
    return rc;
}
'''


def compile_phase5_runner_probe() -> Path:
    """Compile the Phase 5 production runner probe + driver + mock backend."""
    global _EXEC_PROBE_BIN
    if _EXEC_PROBE_BIN is not None and _EXEC_PROBE_BIN.exists():
        return _EXEC_PROBE_BIN
    cc = _find_cc()
    _EXEC_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    _EXEC_PROBE_SRC.write_text(_PHASE5_PROBE_C, encoding="utf-8")
    common_flags = [
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O1",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
    ]
    probe_flags = [
        *common_flags,
        "-std=c99",
        "-I", str(_PUBLIC_INC),
        "-I", str(_INTERNAL_INC),
        "-I", str(_COMMON_INC),
        "-I", str(_BACKENDS_INC),
    ]
    common_src_flags = [
        *common_flags,
        "-std=c99",
        "-I", str(_PUBLIC_INC),
        "-I", str(_INTERNAL_INC),
        "-I", str(_COMMON_INC),
    ]
    backend_flags = [
        *common_flags,
        "-std=gnu99",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-I", str(_PUBLIC_INC),
        "-I", str(_INTERNAL_INC),
        "-I", str(_COMMON_INC),
        "-I", str(_BACKENDS_INC),
    ]
    common_srcs = sorted((_REPO_ROOT / "driver" / "common").glob("*.c"))
    # Resolve the opt-in mock backend sources from the tree (no hardcoded source manifest).
    backend_srcs = sorted((_REPO_ROOT / "driver" / "backends").glob("*mock*.c"))
    jobs: list[tuple[Path, Path, list[str]]] = [
        (_EXEC_PROBE_SRC, _EXEC_BUILD_DIR / "phase5_runner_probe.o", probe_flags)
    ]
    for src in common_srcs:
        jobs.append((src, _EXEC_BUILD_DIR / f"common_{src.stem}.o", common_src_flags))
    for src in backend_srcs:
        jobs.append((src, _EXEC_BUILD_DIR / f"backend_{src.stem}.o", backend_flags))

    def _compile_one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
        cmd = [*cc, *flags, "-c", str(src), "-o", str(obj)]
        return obj, subprocess.run(
            cmd, capture_output=True, text=True, timeout=120, check=False
        )

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        results = list(pool.map(_compile_one, jobs))
    for (src, _obj, _flags), (obj, proc) in zip(jobs, results):
        if proc.returncode != 0:
            raise AssertionError(
                f"strict Phase 5 probe compile failed for {src.name}:\n"
                f"{proc.stdout}{proc.stderr}"
            )
        objs.append(obj)
    probe_bin = _EXEC_BUILD_DIR / "phase5_runner_probe"
    link = [*cc, *[str(o) for o in objs], "-pthread", "-lm", "-o", str(probe_bin)]
    proc = subprocess.run(link, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"Phase 5 probe link failed:\n{proc.stdout}{proc.stderr}")
    _EXEC_PROBE_BIN = probe_bin
    return probe_bin


def run_phase5_exec_probe(
    probe: Path,
    pkg_bytes: bytes,
    *,
    geom_fields: tuple[int, ...] | list[int],
    features: int,
    mode: str = "run",
    input_bytes: bytes | None = None,
    expected_bytes: bytes | None = None,
    fallback: str = "auto",
    runs: int = 1,
    expect_rc: int | None = None,
    require_pass: bool = True,
) -> tuple[dict[str, str], bytes | None]:
    """Run the Phase 5 production runner probe and parse key=value fields."""
    _EXEC_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    emitted: bytes | None = None
    with tempfile.TemporaryDirectory(prefix="exec_case_", dir=str(_EXEC_BUILD_DIR)) as td:
        work = Path(td)
        pkg_path = work / "pkg.bin"
        pkg_path.write_bytes(pkg_bytes)
        if len(geom_fields) != 7:
            raise AssertionError("geom_fields must have 7 values")
        cmd = [
            str(probe),
            "--mode", mode,
            "--pkg", str(pkg_path),
            "--geom", ",".join(str(int(x)) for x in geom_fields),
            "--features", str(int(features)),
        ]
        if mode == "run":
            cmd += ["--fallback", fallback, "--runs", str(int(runs))]
            if input_bytes is not None:
                in_path = work / "input.bin"
                in_path.write_bytes(input_bytes)
                cmd += ["--input", str(in_path)]
            if expected_bytes is not None:
                exp_path = work / "expected.bin"
                exp_path.write_bytes(expected_bytes)
                cmd += ["--expected", str(exp_path)]
        else:
            if expect_rc is None:
                raise AssertionError("reject mode requires expect_rc")
            cmd += ["--expect-rc", str(int(expect_rc))]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120, check=False
        )
        fields: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields[key] = value
        if require_pass:
            if proc.returncode != 0:
                raise AssertionError(
                    "phase5_runner_probe failed "
                    f"(rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            if fields.get("result") != "PASS":
                raise AssertionError(
                    f"phase5_runner_probe result not PASS:\n{proc.stdout}\n{proc.stderr}"
                )
        elif fields.get("result") not in ("PASS", "FAIL"):
            raise AssertionError(
                f"phase5_runner_probe emitted no result field:\n{proc.stdout}\n{proc.stderr}"
            )
    return fields, emitted


class TestPlanExecutorSerialV6CMockRing(unittest.TestCase):
    """Phase 4 minimal loader/binding/C-mock-CommandRing 0-ULP gate (not Phase 5 executor)."""

    probe: Path
    cfg: HardwareConfig
    base_result: pb.V6CompileResult
    opsb_result: pb.V6CompileResult
    zero_result: pb.V6CompileResult
    base_input: bytes
    base_expected: bytes
    opsb_expected: bytes
    zero_expected: bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = compile_v6_mock_ring_probe()
        cls.cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        model = build_micro_gemm_onnx()
        cls.base_result = pb.compile_onnx_to_v6_package(model, hw_config=cls.cfg)
        cls.opsb_result = pb.compile_onnx_to_v6_package(
            model, hw_config=cls.cfg, binding_mode="op_set_base"
        )
        # All-zero weight tensor package: zero the CONSTANTS weights region of the
        # compiled package (runtime must not inspect/ugly-reject user zero weights).
        hdr = pp.unpack_constants_header(cls.base_result.parsed.constants)
        consts = bytearray(cls.base_result.parsed.constants)
        consts[hdr.weights_offset:hdr.weights_offset + hdr.weights_size] = (
            b"\x00" * hdr.weights_size
        )
        zero_pkg = ps.build_v6_package(cls.base_result.parsed.plan, constants=bytes(consts))
        zero_parsed = ps.parse_v6_package(zero_pkg)
        cls.zero_result = pb.V6CompileResult(
            pkg_bytes=zero_pkg,
            plan=zero_parsed.plan,
            parsed=zero_parsed,
            hw_config=cls.base_result.hw_config,
            hw_geometry=cls.base_result.hw_geometry,
            stats=cls.base_result.stats,
            metadata=cls.base_result.metadata,
            graph_ir=cls.base_result.graph_ir,
            lowered=cls.base_result.lowered,
            normalized_layout=cls.base_result.normalized_layout,
        )
        base_in_span = plan_single_span(cls.base_result.parsed, 0)
        rng = np.random.default_rng(20261216)
        cls.base_input = (
            rng.integers(-128, 128, size=base_in_span[1]).astype(np.int8).tobytes()
        )
        cls.base_expected = oracle_output_bytes(
            cls.base_result.pkg_bytes, cls.cfg, cls.base_input
        )
        opsb_expected = oracle_output_bytes(
            cls.opsb_result.pkg_bytes, cls.cfg, cls.base_input
        )
        cls.opsb_expected = opsb_expected
        zero_expected = oracle_output_bytes(
            cls.zero_result.pkg_bytes, cls.cfg, cls.base_input
        )
        cls.zero_expected = zero_expected
        # Sanity: all steps are active COMPUTE_HW templates for the probe.
        for result in (cls.base_result, cls.opsb_result, cls.zero_result):
            for step in result.parsed.steps:
                assert int(step.kind) == int(ps.StepKind.COMPUTE_HW)
                assert int(step.template_size) > 0
                assert int(step.template_size) % 64 == 0
        assert len(cls.base_expected) == 12
        assert len(cls.opsb_expected) == 12
        assert len(cls.zero_expected) == 12

    def _geom(self, result: pb.V6CompileResult | None = None) -> list[int]:
        res = self.base_result if result is None else result
        return geom_fields_from_hw_geometry(res.hw_geometry)

    def _run_base(self, **kwargs):
        kwargs.setdefault("geom_fields", self._geom())
        kwargs.setdefault("features", int(self.cfg.feature_mask))
        if kwargs.get("expect_load_rc", 0) == 0 and kwargs.get("input_bytes") is None:
            kwargs["input_bytes"] = self.base_input
        if (
            kwargs.get("expect_load_rc", 0) == 0
            and kwargs.get("expect_bind_rc", 0) == 0
            and kwargs.get("expect_ring_ok", 1) == 1
            and kwargs.get("expected_bytes") is None
            and not kwargs.get("emit_output", False)
        ):
            kwargs["expected_bytes"] = self.base_expected
        return run_v6_mock_ring_probe(self.probe, self.base_result.pkg_bytes, **kwargs)

    # Positive Execution / Address Independence ------------------------------------------------

    def test_01_loader_binding_default_commandring_0ulp(self) -> None:
        parsed = self.base_result.parsed
        self.assertEqual(len(parsed.steps), 2)
        self.assertEqual(len(parsed.relocs), 12)
        self.assertEqual(len(parsed.templates), 192)
        fields, emitted = self._run_base()
        self.assertIsNone(emitted)
        self.assertEqual(fields["load_rc"], "0")
        self.assertEqual(fields["bind_rc"], "0")
        self.assertEqual(fields["ring_ok"], "1")
        self.assertEqual(fields["binding_mode"], "base_reg")
        self.assertEqual(fields["base_reg_prog"], "host_base_reg")
        self.assertEqual(fields["templates"], "3")
        self.assertEqual(fields["templates_bytes"], "192")
        self.assertEqual(fields["relocs"], "12")
        self.assertEqual(fields["relocs_w32"], "12")
        self.assertEqual(fields["relocs_w64"], "0")
        self.assertEqual(fields["steps"], "2")
        self.assertEqual(fields["op_set_base"], "0")
        self.assertEqual(fields["tile_templates"], "3")
        self.assertEqual(fields["desc_count"], "3")
        self.assertEqual(fields["cmdq_rptr"], "3")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_completed_seq"], "0")
        self.assertEqual(fields["cmdq_err_idx"], "0")
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_ERR | _CMDQ_STATUS_CFG_ERR | _CMDQ_STATUS_DMA_ERR), 0)
        self.assertNotEqual(int(fields["status"], 0) & _STATUS_DONE, 0)
        self.assertEqual(fields["checked_bytes"], "12")
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")
        self.assertEqual(fields["first_mismatch"], str(0xFFFFFFFF))
        self.assertEqual(fields["output_hex"], self.base_expected.hex())
        self.assertEqual(fields["result"], "PASS")

    def test_02_two_bo_base_maps_and_shared_window_address_independent(self) -> None:
        runs = (
            ("map0_per_slot", ["--base-map", "0"]),
            ("map1_high_per_slot", ["--base-map", "1"]),
            ("map0_shared_window", ["--base-map", "0", "--shared-window"]),
            ("map1_high_shared_window", ["--base-map", "1", "--shared-window"]),
        )
        results: dict[str, dict[str, str]] = {}
        for label, extra in runs:
            with self.subTest(case=label):
                fields, _emitted = self._run_base(extra_args=extra)
                results[label] = fields
                self.assertEqual(fields["result"], "PASS")
                self.assertEqual(fields["ring_ok"], "1")
                self.assertEqual(fields["expected_match"], "1")
                self.assertEqual(fields["checked_bytes"], "12")
                self.assertEqual(fields["mismatch_count"], "0")
                self.assertEqual(fields["output_hex"], self.base_expected.hex())
                self.assertEqual(fields["cmdq_rptr"], "3")
                self.assertEqual(fields["cmdq_wptr"], "3")

        map0 = results["map0_per_slot"]
        map1 = results["map1_high_per_slot"]
        shared = results["map0_shared_window"]
        shared_high = results["map1_high_shared_window"]
        self.assertNotEqual(map0["bo_dev_addrs"], map1["bo_dev_addrs"])
        self.assertTrue(map1["bo_dev_addrs"].startswith("0x200000000"))
        self.assertTrue(map0["bo_dev_addrs"].startswith("0x10000000"))
        self.assertEqual(map0["window_offsets"], "0x0,0x0,0x0,0x0,0x0,0x0")
        self.assertEqual(map1["window_offsets"], "0x0,0x0,0x0,0x0,0x0,0x0")
        # Shared window derives nonzero slot window offsets within one BO slab.
        self.assertNotEqual(shared["window_offsets"], "0x0,0x0,0x0,0x0,0x0,0x0")
        self.assertEqual(shared["window_offsets"], shared_high["window_offsets"])
        self.assertNotEqual(shared["bo_dev_addrs"], shared_high["bo_dev_addrs"])
        # BASE_REG mode carries bases in CSR shadow, so patched templates differ only
        # when window offsets differ (shared window), not per-slot base maps.
        self.assertEqual(map0["patched_fnv64"], map1["patched_fnv64"])
        self.assertNotEqual(map0["patched_fnv64"], shared["patched_fnv64"])

    def test_03_all_zero_weights_positive_0ulp(self) -> None:
        parsed = self.zero_result.parsed
        regions = pp.split_constants_regions(parsed.constants)
        self.assertTrue(all(b == 0 for b in regions["weights"]))
        self.assertIn(b"\x00" * len(regions["weights"]), parsed.constants)
        # Bias/epilogue path remains active and nonzero.
        self.assertTrue(any(self.zero_expected))
        self.assertNotEqual(self.zero_expected, b"\x00" * len(self.zero_expected))
        fields, _emitted = run_v6_mock_ring_probe(
            self.probe,
            self.zero_result.pkg_bytes,
            geom_fields=self._geom(self.zero_result),
            features=int(self.cfg.feature_mask),
            input_bytes=self.base_input,
            expected_bytes=self.zero_expected,
        )
        self.assertEqual(fields["load_rc"], "0")
        self.assertEqual(fields["bind_rc"], "0")
        self.assertEqual(fields["ring_ok"], "1")
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["checked_bytes"], "12")
        self.assertEqual(fields["output_hex"], self.zero_expected.hex())
        self.assertEqual(fields["result"], "PASS")

    def test_04_op_set_base_width64_templates_through_commandring_0ulp(self) -> None:
        parsed = self.opsb_result.parsed
        self.assertEqual(len(parsed.templates) // 64, 11)
        self.assertEqual(len(parsed.relocs), 20)
        self.assertEqual(sum(1 for r in parsed.relocs if int(r.width) == 64), 8)
        self.assertEqual(sum(1 for r in parsed.relocs if int(r.width) == 32), 12)
        runs = (
            ("map0_per_slot", ["--base-map", "0"]),
            ("map1_high_shared_window", ["--base-map", "1", "--shared-window"]),
        )
        results: dict[str, dict[str, str]] = {}
        for label, extra in runs:
            with self.subTest(case=label):
                fields, _emitted = run_v6_mock_ring_probe(
                    self.probe,
                    self.opsb_result.pkg_bytes,
                    geom_fields=self._geom(self.opsb_result),
                    features=int(self.cfg.feature_mask),
                    input_bytes=self.base_input,
                    expected_bytes=self.opsb_expected,
                    extra_args=extra,
                )
                results[label] = fields
                self.assertEqual(fields["result"], "PASS")
                self.assertEqual(fields["binding_mode"], "op_set_base")
                self.assertEqual(fields["base_reg_prog"], "poisoned_op_set_base")
                self.assertEqual(fields["templates"], "11")
                self.assertEqual(fields["op_set_base"], "8")
                self.assertEqual(fields["relocs"], "20")
                self.assertEqual(fields["relocs_w64"], "8")
                self.assertEqual(fields["relocs_w32"], "12")
                self.assertEqual(fields["desc_count"], "11")
                self.assertEqual(fields["cmdq_rptr"], "11")
                self.assertEqual(fields["cmdq_wptr"], "11")
                self.assertEqual(fields["ring_ok"], "1")
                self.assertEqual(fields["expected_match"], "1")
                self.assertEqual(fields["checked_bytes"], "12")
                self.assertEqual(fields["output_hex"], self.opsb_expected.hex())
        # Width64 OP_SET_BASE bases live in the patched templates, so templates differ.
        self.assertNotEqual(
            results["map0_per_slot"]["patched_fnv64"],
            results["map1_high_shared_window"]["patched_fnv64"],
        )
        self.assertNotEqual(
            results["map0_per_slot"]["bo_dev_addrs"],
            results["map1_high_shared_window"]["bo_dev_addrs"],
        )
        self.assertNotEqual(
            results["map1_high_shared_window"]["window_offsets"],
            "0x0,0x0,0x0,0x0,0x0,0x0",
        )

    def test_05_completed_sequence_fence_last_0ulp(self) -> None:
        # `--fence-last` sets IRQ_FENCE in the last mock ring-slab descriptor copy
        # so the CommandRing advances CMDQ_COMPLETED_SEQ; template math is unchanged.
        fields, _emitted = self._run_base(extra_args=["--fence-last"])
        self.assertEqual(fields["result"], "PASS")
        self.assertEqual(fields["ring_ok"], "1")
        self.assertEqual(fields["desc_count"], "3")
        self.assertEqual(fields["cmdq_rptr"], "3")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_completed_seq"], "1")
        self.assertEqual(fields["expected_completed_seq"], "1")
        self.assertNotEqual(int(fields["irq_status"], 0) & _IRQ_FENCE_DONE, 0)
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["checked_bytes"], "12")

    # Negative Loader / Binder / Mock Fault Halts ---------------------------------------------

    def test_06_negative_loader_geometry_features_and_abi_rejections(self) -> None:
        # Geometry field mismatch (tile_m) rejected before mock/ring.
        bad_geom = self._geom()
        bad_geom[0] = 8
        fields, _ = self._run_base(
            geom_fields=bad_geom,
            input_bytes=None,
            expected_bytes=None,
            expect_load_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
        )
        self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertEqual(fields["diag_code"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertNotIn("ring_ok", fields)

        # On-chip geometry field mismatch rejected by loader geometry compare.
        bad_geom = self._geom()
        bad_geom[6] = 65536
        fields, _ = self._run_base(
            geom_fields=bad_geom,
            input_bytes=None,
            expected_bytes=None,
            expect_load_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
        )
        self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))

        # Required-features mismatch: mutate header required_features (outside
        # payload CRC range) to require TRANSFORMER while target has 0 bits.
        feat_pkg = bytearray(self.base_result.pkg_bytes)
        struct.pack_into(
            "<I", feat_pkg, int(ps.LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES),
            0x4,
        )
        fields, _ = run_v6_mock_ring_probe(
            self.probe,
            bytes(feat_pkg),
            geom_fields=self._geom(),
            features=0,
            expect_load_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
        )
        self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertEqual(fields["diag_code"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertEqual(int(fields["diag_expected"]), 0x4)
        self.assertEqual(int(fields["diag_actual"]), 0)
        self.assertNotIn("ring_ok", fields)

        # ABI v4/v5/unknown rejected deterministically with BAD_ABI before payload parsing.
        magic = int(ps.LP_PKG_V6_MAGIC)
        for abi in (0, 4, 5, 7, 99):
            with self.subTest(abi=abi):
                full = bytearray(self.base_result.pkg_bytes)
                struct.pack_into("<I", full, 4, abi)
                fields, _ = run_v6_mock_ring_probe(
                    self.probe,
                    bytes(full),
                    geom_fields=None,
                    features=0,
                    expect_load_rc=int(ps.LP_ERR_BAD_ABI),
                )
                self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_BAD_ABI)))
                self.assertEqual(fields["diag_code"], str(int(ps.LP_ERR_BAD_ABI)))
                minimal = struct.pack("<II", magic, abi)
                fields, _ = run_v6_mock_ring_probe(
                    self.probe,
                    minimal,
                    geom_fields=None,
                    features=0,
                    expect_load_rc=int(ps.LP_ERR_BAD_ABI),
                )
                self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_BAD_ABI)))

    def test_07_negative_binding_reloc_overflow_and_mock_fault_cfg_err_halt(self) -> None:
        bad_pkg = int(ps.LP_ERR_BAD_PACKAGE)
        # Missing binding/base for weights slot 1.
        fields, _ = self._run_base(
            input_bytes=None,
            expected_bytes=None,
            expect_bind_rc=bad_pkg,
            extra_args=["--drop-binding", "1"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_code"], str(bad_pkg))
        self.assertEqual(fields["bind_templates_unchanged"], "1")
        self.assertEqual(fields["patched_fnv64"], fields["templates_fnv64"])
        self.assertNotIn("ring_ok", fields)

        # Binding space mismatch: input slot 0 bound to OUTPUT space (4).
        fields, _ = self._run_base(
            input_bytes=None,
            expected_bytes=None,
            expect_bind_rc=bad_pkg,
            extra_args=["--space-override", "0:4"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_code"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_section"], str(int(ps.SECTION_ID_RELOCS)))
        self.assertEqual(int(fields["bind_diag_expected"]), 3)
        self.assertEqual(int(fields["bind_diag_actual"]), 4)
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Width32 reloc overflow via window_offset > 32-bit.
        fields, _ = self._run_base(
            input_bytes=None,
            expected_bytes=None,
            expect_bind_rc=bad_pkg,
            extra_args=["--window-offset", "0x100000000"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Width64 OP_SET_BASE BASE_PLUS_OFFSET overflow via near-max 64-bit base.
        opsb_parsed = self.opsb_result.parsed
        relocs = list(opsb_parsed.plan.relocs)
        w64_idx = next(i for i, r in enumerate(relocs) if int(r.width) == 64)
        relocs[w64_idx] = replace(
            relocs[w64_idx],
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
            bo_byte_offset=0x1000,
        )
        overflow_pkg = ps.build_v6_package(
            replace(opsb_parsed.plan, relocs=tuple(relocs))
        )
        overflow_slot = int(relocs[w64_idx].bo_slot)
        fields, _ = run_v6_mock_ring_probe(
            self.probe,
            overflow_pkg,
            geom_fields=self._geom(self.opsb_result),
            features=int(self.cfg.feature_mask),
            expect_bind_rc=bad_pkg,
            extra_args=[
                "--slot-base",
                f"{overflow_slot}:0xFFFFFFFFFFFFFF00",
            ],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Width64 OP_SET_BASE space mismatch through binder.
        sb_slot = int(opsb_parsed.relocs[w64_idx].bo_slot)
        fields, _ = run_v6_mock_ring_probe(
            self.probe,
            self.opsb_result.pkg_bytes,
            geom_fields=self._geom(self.opsb_result),
            features=int(self.cfg.feature_mask),
            expect_bind_rc=bad_pkg,
            extra_args=["--space-override", f"{sb_slot}:4"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_expected"], "3")
        self.assertEqual(fields["bind_diag_actual"], "4")
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Native CommandRing cfg_err (unknown descriptor opcode) halts and reports error.
        fields, _ = self._run_base(
            expected_bytes=None,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_CFG_ERR,
            expect_err_idx=1,
            extra_args=["--corrupt-opcode", "1"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_ERR, _CMDQ_STATUS_ERR)
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_CFG_ERR, 0)
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY), 0)
        self.assertNotEqual(int(fields["status"], 0) & _STATUS_ERR_MASK, 0)
        self.assertEqual(int(fields["status"], 0) & _STATUS_CFG_ERR, _STATUS_CFG_ERR)
        self.assertEqual(fields["cmdq_rptr"], "1")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "1")
        self.assertEqual(fields["cmdq_completed_seq"], "0")
        self.assertNotEqual(int(fields["irq_status"], 0) & _IRQ_ERR_HALT, 0)
        self.assertEqual(fields["expected_match"], "-1")

        # CommandRing config error (ring order below MIN_RING_ORDER) latches cfg_err.
        fields, _ = self._run_base(
            expected_bytes=None,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_CFG_ERR,
            expect_err_idx=0,
            extra_args=["--ring-order", "4"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_CFG_ERR, 0)
        self.assertEqual(fields["cmdq_rptr"], "0")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "0")

        # Mock fault injection (DMA_ERR before descriptor 0) halts with no output writes.
        fields, emitted = self._run_base(
            expected_bytes=None,
            emit_output=True,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_DMA_ERR,
            expect_err_idx=0,
            extra_args=["--fault-inject", str(_STATUS_DMA_ERR), "--fault-after", "0"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_ERR, 0)
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_DMA_ERR, 0)
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY), 0)
        self.assertEqual(fields["cmdq_rptr"], "0")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "0")
        self.assertEqual(int(fields["status"], 0) & _STATUS_DMA_ERR, _STATUS_DMA_ERR)
        self.assertNotEqual(int(fields["irq_status"], 0) & _IRQ_ERR_HALT, 0)
        self.assertEqual(emitted, b"\x00" * 12)

        # Mid-ring injected fault after descriptor 1 halts before completion.
        fields, _ = self._run_base(
            expected_bytes=None,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_DMA_ERR,
            expect_err_idx=1,
            extra_args=["--fault-inject", str(_STATUS_DMA_ERR), "--fault-after", "1"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertEqual(fields["cmdq_rptr"], "1")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "1")
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY), 0)




def _function_body(src: str, name: str) -> str:
    """Return the brace-balanced body text of the first C function definition `name`."""
    match = re.search(r"\b" + re.escape(name) + r"\s*\([^;{]*\)\s*\{", src)
    if match is None:
        raise AssertionError(f"function {name!r} definition not found")
    start = match.end() - 1
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[match.start():idx + 1]
    raise AssertionError(f"unterminated function {name!r}")

class TestPlanExecutorSerialPhase5Production(unittest.TestCase):
    """Phase 5 production serial executor/runner on real v6 HWTileDesc/CommandRing mock.

    Scope honesty: `engine_id` is classification/resource metadata only; there is
    no intra-core hardware concurrency/overlap claim. Steps execute in declared
    array order on the mock CommandRing path through the production runtime.
    """

    probe: Path
    cfg: HardwareConfig
    base_result: pb.V6CompileResult
    base_input: bytes
    base_expected: bytes
    hybrid_cfg: HardwareConfig
    hybrid_result: pb.V6CompileResult
    hybrid_input: bytes
    hybrid_expected: bytes
    engine_mut_pkg: bytes
    cleared_waits_pkg: bytes
    out_of_range_waits_pkg: bytes
    self_wait_pkg: bytes
    forward_wait_pkg: bytes
    waw_bad_pkg: bytes
    war_bad_pkg: bytes
    covered_wait_pkg: bytes
    minimal_geom: list[int]
    pipe_depth1_pkg: bytes
    pipe_depth1_geom: list[int]

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = compile_phase5_runner_probe()
        cls.cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        model = build_micro_gemm_onnx()
        cls.base_result = pb.compile_onnx_to_v6_package(model, hw_config=cls.cfg)
        in_span = plan_single_span(cls.base_result.parsed, 0)
        rng = np.random.default_rng(20261216)
        cls.base_input = (
            rng.integers(-128, 128, size=in_span[1]).astype(np.int8).tobytes()
        )
        cls.base_expected = oracle_output_bytes(
            cls.base_result.pkg_bytes, cls.cfg, cls.base_input
        )
        assert len(cls.base_expected) == 12

        parsed = cls.base_result.parsed
        assert len(parsed.steps) == 2
        for step in parsed.steps:
            assert int(step.kind) == int(ps.StepKind.COMPUTE_HW)
            assert int(step.template_size) > 0
            assert int(step.template_size) % 64 == 0
            assert int(step.tile_loop.pipe_depth) == 0
        assert any(step.tile_loop.active for step in parsed.steps)

        # engine_id classification-only mutation: same declared order/templates/waits.
        mut_steps = list(parsed.steps)
        mut_steps[0] = replace(mut_steps[0], engine_id=int(ps.EngineId.TILE))
        mut_steps[1] = replace(mut_steps[1], engine_id=int(ps.EngineId.DMA2D))
        cls.engine_mut_pkg = ps.build_v6_package(
            replace(parsed.plan, steps=tuple(mut_steps))
        )

        # waits_on static validation fixtures over the real compiled plan.
        cleared_steps = tuple(replace(step, waits_on=()) for step in parsed.steps)
        cls.cleared_waits_pkg = ps.build_v6_package(
            replace(parsed.plan, steps=cleared_steps)
        )
        oor_steps = list(parsed.steps)
        oor_steps[1] = replace(oor_steps[1], waits_on=(len(parsed.steps),))
        cls.out_of_range_waits_pkg = ps.build_v6_package(
            replace(parsed.plan, steps=tuple(oor_steps))
        )
        self_steps = list(parsed.steps)
        self_steps[1] = replace(self_steps[1], waits_on=(1,))
        cls.self_wait_pkg = ps.build_v6_package(
            replace(parsed.plan, steps=tuple(self_steps))
        )
        fwd_steps = list(parsed.steps)
        fwd_steps[0] = replace(fwd_steps[0], waits_on=(1,))
        cls.forward_wait_pkg = ps.build_v6_package(
            replace(parsed.plan, steps=tuple(fwd_steps))
        )

        # Minimal SYNC_RANGE conflict-closure fixtures (WAW/WAR hazard + covered positive).
        explicit = int(ps.STEP_FLAG_EXPLICIT_DEPS)

        def _sync_step(waits_on, accesses, source_op_index):
            return ps.Step(
                kind=int(ps.StepKind.SYNC_RANGE),
                engine_id=int(ps.EngineId.SYNC),
                flags=explicit,
                payload_kind=int(ps.PayloadKind.NONE),
                source_op_index=int(source_op_index),
                waits_on=tuple(int(w) for w in waits_on),
                access=tuple(accesses),
            )

        def _acc(slot: int, mode: int, offset: int = 0, length: int = 16):
            return ps.Access(
                buffer_slot=int(slot),
                mode=int(mode),
                flags=0,
                byte_offset=int(offset),
                byte_len=int(length),
                reserved=0,
            )

        buffer_owners = (
            ps.BufferOwner.INPUT,
            ps.BufferOwner.OUTPUT,
            ps.BufferOwner.ARENA,
        )
        buffers = tuple(
            ps.BufferSlot(
                slot=idx,
                flags=0,
                owner_class=int(owner),
                copies=1,
                size=256,
                alignment=64,
            )
            for idx, owner in enumerate(buffer_owners)
        )

        def _minimal_pkg(steps):
            plan = ps.Plan(tensors=(), steps=tuple(steps), buffers=buffers)
            return ps.build_v6_package(plan)

        cls.waw_bad_pkg = _minimal_pkg((
            _sync_step((), (_acc(0, ps.AccessMode.WRITE),), 0),
            _sync_step((), (_acc(0, ps.AccessMode.WRITE),), 1),
        ))
        cls.war_bad_pkg = _minimal_pkg((
            _sync_step((), (_acc(0, ps.AccessMode.WRITE),), 0),
            _sync_step((), (_acc(0, ps.AccessMode.READ),), 1),
        ))
        cls.covered_wait_pkg = _minimal_pkg((
            _sync_step((), (_acc(0, ps.AccessMode.READ),), 0),
            _sync_step((0,), (_acc(0, ps.AccessMode.WRITE),), 1),
        ))
        cls.minimal_geom = geom_fields_from_hw_geometry(
            ps.hw_geometry_from_hw_config(HardwareConfig())
        )

        # Hybrid HW/CPU ordering fixture (deconv with interleaved CPU steps).
        cls.hybrid_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=0,
            features=HWFeature.FULL,
        )
        cls.hybrid_result = pb.compile_onnx_to_v6_package(
            build_parametric_deconv_onnx(), hw_config=cls.hybrid_cfg
        )
        hybrid_span = plan_single_span(cls.hybrid_result.parsed, 0)
        hybrid_rng = np.random.default_rng(303)
        cls.hybrid_input = hybrid_rng.integers(
            0, 256, size=hybrid_span[1], dtype=np.uint8
        ).tobytes()
        cls.hybrid_expected = oracle_output_bytes(
            cls.hybrid_result.pkg_bytes, cls.hybrid_cfg, cls.hybrid_input
        )
        assert len(cls.hybrid_expected) == 4096
        hparsed = cls.hybrid_result.parsed
        assert [int(step.kind) for step in hparsed.steps] == [
            int(ps.StepKind.COMPUTE_HW),
            int(ps.StepKind.COMPUTE_CPU),
        ] * 3
        assert [int(step.engine_id) for step in hparsed.steps] == [
            int(ps.EngineId.TILE),
            int(ps.EngineId.CPU),
        ] * 3
        for step in hparsed.steps:
            assert int(step.tile_loop.pipe_depth) == 0

        # Schema-valid active tile_loop with pipe_depth > 0 (mock config geometry valid).
        small = dict(m=2, n=8, k=8, tile_m=4, tile_n=8, tile_k=8, simd_k=4)
        pipe_pkg = build_synthetic_gemm_package(
            num_steps=1, pipe_depth=1, seed=5, **small
        )
        cls.pipe_depth1_pkg = pipe_pkg.pkg_bytes
        cls.pipe_depth1_geom = geom_fields_from_hw_geometry(
            pipe_pkg.parsed.header.hw_geometry
        )

    def _run_micro(self, pkg_bytes: bytes, **kwargs):
        kwargs.setdefault("input_bytes", self.base_input)
        kwargs.setdefault("expected_bytes", self.base_expected)
        return run_phase5_exec_probe(
            self.probe,
            pkg_bytes,
            geom_fields=geom_fields_from_hw_geometry(self.base_result.hw_geometry),
            features=int(self.cfg.feature_mask),
            **kwargs,
        )

    def _reject(self, pkg_bytes: bytes, *, geom_fields, features: int, expect_rc: int):
        fields, emitted = run_phase5_exec_probe(
            self.probe,
            pkg_bytes,
            geom_fields=geom_fields,
            features=features,
            mode="reject",
            expect_rc=expect_rc,
        )
        self.assertIsNone(emitted)
        return fields

    def _assert_reject_fields(self, fields: dict[str, str], expect_rc: int) -> None:
        self.assertEqual(fields["expect_rc"], str(expect_rc))
        for key in ("runner_rc0", "runner_rc1", "model_load_rc0", "model_load_rc1"):
            self.assertEqual(fields[key], str(expect_rc), key)
        self.assertEqual(fields["runner_null"], "1")
        self.assertEqual(fields["model_null"], "1")

    def _assert_cmdq_clean(self, fields: dict[str, str]) -> None:
        cmdq_status = int(fields["cmdq_status"], 0)
        self.assertEqual(
            cmdq_status
            & (_CMDQ_STATUS_ERR | _CMDQ_STATUS_CFG_ERR | _CMDQ_STATUS_DMA_ERR),
            0,
        )
        self.assertEqual(
            cmdq_status & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY),
            _CMDQ_STATUS_IDLE,
        )
        self.assertEqual(int(fields["cmdq_err_idx"]), 0)
        self.assertEqual(fields["cmdq_rptr"], fields["cmdq_wptr"])
        self.assertEqual(int(fields["status"], 0) & _STATUS_ERR_MASK, 0)

    def test_08_production_runner_serial_micro_0ulp_declared_order_commandring(self) -> None:
        fields, emitted = self._run_micro(self.base_result.pkg_bytes)
        self.assertIsNone(emitted)
        self.assertEqual(fields["result"], "PASS")
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["runner_null"], "0")
        self.assertEqual(fields["num_inputs"], "1")
        self.assertEqual(fields["num_outputs"], "1")
        self.assertEqual(fields["checked_bytes"], str(len(self.base_expected)))
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")
        self.assertEqual(int(fields["first_mismatch"], 0), 0xFFFFFFFFFFFFFFFF)
        self.assertEqual(fields["output_hex"], self.base_expected.hex())
        self.assertEqual(fields["summary_layers"], "2")
        self.assertEqual(fields["summary_hw_layers"], "2")
        self.assertEqual(fields["summary_cpu_layers"], "0")
        self.assertEqual(fields["pure_hw_single_seg"], "1")
        self.assertEqual(fields["stats_total_layers"], "2")
        self.assertEqual(fields["stats_hw_layers"], "2")
        self.assertEqual(fields["stats_cpu_layers"], "0")
        self.assertGreater(int(fields["stats_logical_ops"]), 0)
        self.assertGreater(int(fields["stats_padded_ops"]), 0)
        self.assertGreater(int(fields["stats_hw_cycles"]), 0)
        # Two contiguous declared-order HW steps coalesce into one HW segment/job.
        self.assertEqual(fields["cmdq_completed_seq"], "1")
        self._assert_cmdq_clean(fields)
        self.assertGreaterEqual(
            int(fields["cmdq_wptr"]),
            len(self.base_result.parsed.templates) // 64,
        )
        self.assertNotEqual(int(fields["status"], 0) & _STATUS_DONE, 0)
        self.assertGreater(int(fields["perf_cycles"]), 0)

    def test_09_engine_id_classification_only_preserves_declared_order(self) -> None:
        parsed = ps.parse_v6_package(self.engine_mut_pkg)
        self.assertEqual(
            tuple(int(step.engine_id) for step in parsed.steps),
            (int(ps.EngineId.TILE), int(ps.EngineId.DMA2D)),
        )
        self.assertEqual(tuple(step.waits_on for step in parsed.steps), ((), (0,)))
        self.assertEqual(bytes(parsed.templates), bytes(self.base_result.parsed.templates))
        # No hardware concurrency/overlap claim: classification-only change must
        # still execute the same declared-order plan in one coalesced HW segment.
        fields, _ = self._run_micro(self.engine_mut_pkg)
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")
        self.assertEqual(fields["output_hex"], self.base_expected.hex())
        self.assertEqual(fields["stats_total_layers"], "2")
        self.assertEqual(fields["stats_hw_layers"], "2")
        self.assertEqual(fields["pure_hw_single_seg"], "1")
        self.assertEqual(fields["cmdq_completed_seq"], "1")
        self._assert_cmdq_clean(fields)

    def test_10_waits_on_static_validation_cleared_and_malformed_rejected(self) -> None:
        geom = geom_fields_from_hw_geometry(self.base_result.hw_geometry)
        features = int(self.cfg.feature_mask)
        cases = (
            ("cleared_waits_conflict", self.cleared_waits_pkg),
            ("out_of_range_wait", self.out_of_range_waits_pkg),
            ("self_wait", self.self_wait_pkg),
            ("forward_wait", self.forward_wait_pkg),
        )
        for label, pkg_bytes in cases:
            with self.subTest(case=label):
                fields = self._reject(
                    pkg_bytes,
                    geom_fields=geom,
                    features=features,
                    expect_rc=int(ps.LP_ERR_BAD_PLAN),
                )
                self._assert_reject_fields(fields, int(ps.LP_ERR_BAD_PLAN))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(self.cleared_waits_pkg)
        self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual(cm.exception.details.get("reason"), "access_conflict")

    def test_11_conflict_closure_rejects_artificial_waw_war_and_accepts_covered(self) -> None:
        expected_details = {
            "reason": "access_conflict",
            "buffer_slot": 0,
            "step_a": 0,
            "step_b": 1,
        }
        for label, pkg_bytes in (
            ("waw_conflict", self.waw_bad_pkg),
            ("war_conflict", self.war_bad_pkg),
        ):
            with self.subTest(hazard=label):
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.parse_v6_package(pkg_bytes)
                self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_PLAN))
                for key, value in expected_details.items():
                    self.assertEqual(cm.exception.details.get(key), value, key)
                fields = self._reject(
                    pkg_bytes,
                    geom_fields=self.minimal_geom,
                    features=0,
                    expect_rc=int(ps.LP_ERR_BAD_PLAN),
                )
                self._assert_reject_fields(fields, int(ps.LP_ERR_BAD_PLAN))
        fields, _ = run_phase5_exec_probe(
            self.probe,
            self.covered_wait_pkg,
            geom_fields=self.minimal_geom,
            features=0,
        )
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["num_inputs"], "0")
        self.assertEqual(fields["num_outputs"], "0")
        self.assertEqual(fields["summary_layers"], "2")
        self.assertEqual(fields["stats_total_layers"], "2")
        self.assertEqual(fields["stats_hw_layers"], "0")
        self.assertEqual(fields["expected_match"], "-1")
        self.assertEqual(fields["cmdq_completed_seq"], "0")
        self.assertEqual(fields["cmdq_wptr"], "0")
        self.assertEqual(fields["cmdq_rptr"], "0")

    def test_12_hybrid_hw_cpu_interleaved_ordering_0ulp_and_force_cpu(self) -> None:
        hparsed = self.hybrid_result.parsed
        for idx, step in enumerate(hparsed.steps):
            if idx > 0:
                self.assertGreater(len(step.waits_on), 0)
        geom = geom_fields_from_hw_geometry(self.hybrid_result.hw_geometry)
        features = int(self.hybrid_cfg.feature_mask)
        fields, _ = run_phase5_exec_probe(
            self.probe,
            self.hybrid_result.pkg_bytes,
            geom_fields=geom,
            features=features,
            input_bytes=self.hybrid_input,
            expected_bytes=self.hybrid_expected,
        )
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["num_inputs"], "1")
        self.assertEqual(fields["num_outputs"], "1")
        self.assertEqual(fields["checked_bytes"], str(len(self.hybrid_expected)))
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")
        self.assertEqual(fields["summary_layers"], "6")
        self.assertEqual(fields["summary_hw_layers"], "3")
        self.assertEqual(fields["summary_cpu_layers"], "3")
        self.assertEqual(fields["pure_hw_single_seg"], "0")
        self.assertEqual(fields["stats_total_layers"], "6")
        self.assertEqual(fields["stats_hw_layers"], "3")
        self.assertEqual(fields["stats_cpu_layers"], "3")
        self.assertGreater(int(fields["stats_logical_ops"]), 0)
        self.assertGreater(int(fields["stats_padded_ops"]), 0)
        self.assertGreater(int(fields["stats_hw_cycles"]), 0)
        # Three HW segments split by interleaved CPU steps executed in declared order.
        self.assertEqual(fields["cmdq_completed_seq"], "3")
        self._assert_cmdq_clean(fields)
        self.assertGreaterEqual(
            int(fields["cmdq_wptr"]),
            len(hparsed.templates) // 64,
        )
        self.assertNotEqual(int(fields["status"], 0) & _STATUS_DONE, 0)

        cpu_fields, _ = run_phase5_exec_probe(
            self.probe,
            self.hybrid_result.pkg_bytes,
            geom_fields=geom,
            features=features,
            fallback="force_cpu",
            input_bytes=self.hybrid_input,
            expected_bytes=self.hybrid_expected,
        )
        self.assertEqual(cpu_fields["runner_create_rc"], "0")
        self.assertEqual(cpu_fields["checked_bytes"], str(len(self.hybrid_expected)))
        self.assertEqual(cpu_fields["expected_match"], "1")
        self.assertEqual(cpu_fields["mismatch_count"], "0")
        self.assertEqual(cpu_fields["stats_total_layers"], "6")
        self.assertEqual(cpu_fields["stats_hw_layers"], "3")
        self.assertEqual(cpu_fields["stats_cpu_layers"], "3")
        self.assertEqual(cpu_fields["stats_hw_cycles"], "0")
        self.assertEqual(cpu_fields["cmdq_completed_seq"], "0")
        self.assertEqual(cpu_fields["cmdq_wptr"], "0")
        self.assertEqual(cpu_fields["cmdq_rptr"], "0")

    def test_13_tile_loop_pipe_depth_positive_rejected_unsupported_no_execution(self) -> None:
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(self.pipe_depth1_pkg)
        self.assertEqual(cm.exception.code, int(ps.LP_ERR_UNSUPPORTED_OP))
        parsed_pipe = ps.parse_v6_package(
            self.pipe_depth1_pkg, allow_pipelined=True
        )
        self.assertEqual(
            int(parsed_pipe.steps[0].tile_loop.pipe_depth), 1
        )
        fields = self._reject(
            self.pipe_depth1_pkg,
            geom_fields=self.pipe_depth1_geom,
            features=0,
            expect_rc=int(ps.LP_ERR_UNSUPPORTED_OP),
        )
        self._assert_reject_fields(fields, int(ps.LP_ERR_UNSUPPORTED_OP))

    def _mutated_op_record_pkg(
        self, record_indices: tuple[int, ...], mutator
    ) -> bytes:
        parsed = self.hybrid_result.parsed
        chdr = pp.unpack_constants_header(parsed.constants)
        recs = list(pp.unpack_op_records(
            parsed.constants[chdr.op_records_offset:
                             chdr.op_records_offset + chdr.op_records_size],
            chdr.record_count,
        ))
        for idx in record_indices:
            recs[idx] = mutator(recs[idx])
        consts = bytearray(parsed.constants)
        consts[chdr.op_records_offset:chdr.op_records_offset + chdr.op_records_size] = (
            pp.pack_op_records(recs)
        )
        return ps.build_v6_package(parsed.plan, constants=bytes(consts))

    def _run_hybrid_probe(self, pkg_bytes: bytes, *, require_pass: bool = True):
        return run_phase5_exec_probe(
            self.probe,
            pkg_bytes,
            geom_fields=geom_fields_from_hw_geometry(self.hybrid_result.hw_geometry),
            features=int(self.hybrid_cfg.feature_mask),
            input_bytes=self.hybrid_input,
            expected_bytes=self.hybrid_expected,
            require_pass=require_pass,
        )

    def test_14_mechanical_descriptor_resolution_and_deterministic_bad_plan(self) -> None:
        """B-05: mechanical descriptor resolution only; missing/ambiguous info -> BAD_PLAN."""
        repo_root = Path(__file__).resolve().parent.parent
        common_dir = repo_root / "driver" / "common"

        def _strip_c(src: str) -> str:
            src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
            src = re.sub(r"//[^\n]*", " ", src)
            src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
            src = re.sub(r"'(?:\\.|[^'\\])*'", "''", src)
            return src

        forbidden = (
            "cs_src1_stride", "cs_src2_stride", "cs_dst_stride",
            "cs_anti_conflict_stride", "cs_resolve_tensor_stride",
            "cs_resolve_offset_slot_raw", "cs_resolve_caps",
            "cs_gemm_ntile_bytes", "cs_align_up_u32",
            "LITENPU_LAYER_FLAG_STRIDED_IN", "LITENPU_LAYER_FLAG_STRIDED_OUT",
            "LITENPU_LAYER_FLAG_PAD64_IN", "LITENPU_LAYER_FLAG_PAD64_OUT",
            "LITENPU_SUBFLAG_STRIDED_IN2", "LITENPU_R0_PAD64_IN2",
        )
        cpu_forbidden = forbidden + (
            "cs_direct_row_pitch",
            "nib_bytes",
            "hdr_b",
            "oc_stride",
            "k_per_oc64",
        )
        cpu_step_only_forbidden = (
            "lp_layout_align_up_u32",
            "lp_layout_tile_count",
        )
        cpu_patterns = (
            r"\b(?:gpadded|n_padded|k_padded|m_padded)\s*=\s*"
            r"(?:lp_layout_align_up_u32|groups\s*\*)",
            r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*\s*\*\s*"
            r"LITENPU_CHANNEL_EPILOGUE_BYTES\b",
            r"\(total_hw\s*-\s*1u\)",
            r"\(vocab\s*-\s*1u\)",
            r"out_layout\.row_stride_bytes\s*>",
            r"op->caps->(?:tile_m|tile_n|tile_k|simd_k|lanes_n|dma_bytes)"
            r"\s*[*/%+\-]",
        )
        cpu_sources = (
            sorted(common_dir.glob("litenpu_cpu_step*.c"))
            + sorted(common_dir.glob("litenpu_executor*.c"))
        )
        self.assertGreaterEqual(len(cpu_sources), 3)
        for src in cpu_sources:
            rel = src.relative_to(repo_root).as_posix()
            text = src.read_text(encoding="utf-8")
            stripped = _strip_c(text)
            for token in cpu_forbidden:
                self.assertNotIn(
                    token, stripped,
                    f"{rel} must not reconstruct operand strides/heuristics or hand layout geometry",
                )
            if src.name == "litenpu_cpu_step.c":
                for token in cpu_step_only_forbidden:
                    self.assertNotIn(
                        token, stripped,
                        f"{rel} must delegate geometry derivation to approved lp_layout_* helpers",
                    )
            for pat in cpu_patterns:
                self.assertIsNone(
                    re.search(pat, stripped),
                    f"{rel} must not contain forbidden hand layout geometry pattern {pat}",
                )
            if src.name == "litenpu_cpu_step_helpers.c":
                self.assertIn("cs_resolve_operand_layout", stripped)
                self.assertIn("lp_layout_rows_span_elems", stripped)
                self.assertIn("lp_layout_row_stride_bytes", stripped)
                self.assertIn("lp_layout_align_up_u32", stripped)
                self.assertIn("lp_layout_slice_copy_bytes", stripped)
                self.assertIn("lp_layout_reshape_copy_2d", stripped)
                self.assertIn("lp_layout_convert_rows_2d", stripped)
            if src.name == "litenpu_cpu_step.c":
                self.assertIn("header.hw_geometry", text)
                self.assertIn("lp_layout_matrix_init", stripped)
                for required in (
                    "lp_layout_direct_prepare",
                    "lp_layout_hw_geometry_extract",
                    "lp_layout_group_layout",
                    "lp_layout_group_channels",
                    "lp_layout_epi_plan",
                    "lp_layout_epi_bytes",
                    "lp_layout_row_has_tail",
                    "lp_layout_wrow_init",
                    "lp_layout_wrow_total_bytes",
                    "lp_layout_conv_weight_k_total",
                    "lp_layout_packed_weight_group_ok",
                    "lp_layout_rows_span_bytes",
                    "lp_layout_where_row_span",
                    "lp_layout_row_logical_bytes",
                ):
                    self.assertIn(required, stripped, f"cpu_step missing approved layout helper {required}")
                body = _function_body(text, "litenpu_cpu_exec_prepare_layout")
                self.assertIn("lp_layout_direct_prepare", _strip_c(body))
                prep_body = _strip_c(body)
                for bad in ("%", "lp_layout_matrix_init",
                            "lp_layout_align_up_u32", "lp_layout_tile_count",
                            "row_pitch"):
                    self.assertNotIn(bad, prep_body,
                                     f"legacy direct prepare wrapper must not derive layout via {bad!r}")
                self.assertIsNone(
                    re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*/\s*[A-Za-z0-9_(]",
                              prep_body),
                    "legacy direct prepare wrapper must not perform row/stride division",
                )

        fallback_forbidden = (
            "cf_resolve_caps", "cf_gemm_ntile_bytes", "cf_align_up_u32",
            "cf_fill_strided_out_tail", "cf_strided_out_tail_byte",
            "cf_read_tile_blocked_elem", "cf_write_tile_blocked_elem",
            "cf_where_elem_offset",
            "cf_w4_is_double_k", "cf_read_packed_w4_elem",
            "ktile_b", "kt_per_grp", "g_idx", "sub_kt", "hdr_b",
            "grp_stride", "oc_stride", "nib_bytes",
            "row_stride == 0u", "row_stride == 0",
        )
        fallback_patterns = (
            r"\bc_k_step\s*=",
            r"\b[A-Za-z_][A-Za-z0-9_]*\s*\*\s*LITENPU_CHANNEL_EPILOGUE_BYTES\b",
            r"\b(?:tile_k|simd_k|dma_bytes|group_size)\s*%\s*\w+",
            r"\b(?:group_size|tile_k|simd_k|dma_bytes)\s*/\s*\w+",
            r"\bw_oc\s*\[",
        )
        fallback_sources = sorted(common_dir.glob("litenpu_cpu_fallback*.c"))
        self.assertEqual(len(fallback_sources), 2)
        for src in fallback_sources:
            rel = src.relative_to(repo_root).as_posix()
            text = src.read_text(encoding="utf-8")
            stripped = _strip_c(text)
            for token in fallback_forbidden:
                self.assertNotIn(
                    token, stripped,
                    f"{rel} must use pure lp_layout_* primitives for layout mechanics",
                )
            for pat in fallback_patterns:
                self.assertIsNone(
                    re.search(pat, stripped),
                    f"{rel} must not hand-derive packed-weight/group layout ({pat})",
                )
            self.assertIn("lp_layout_matrix_read_byte", stripped)
            self.assertIn("lp_layout_matrix_write_group_byte", stripped)
            self.assertIn("lp_layout_matrix_finish_row", stripped)
        fallback_text = (common_dir / "litenpu_cpu_fallback.c").read_text(encoding="utf-8")
        fallback_ops_text = (common_dir / "litenpu_cpu_fallback_ops.c").read_text(encoding="utf-8")
        fallback_stripped = _strip_c(fallback_text)
        fallback_ops_stripped = _strip_c(fallback_ops_text)
        for required in (
            "lp_layout_packed_weight_locate",
            "lp_layout_packed_weight_tile_ok",
            "lp_layout_packed_weight_group_ok",
            "lp_layout_w4_is_double_k",
            "lp_layout_weight_block_offset",
            "lp_layout_tile_split",
            "lp_layout_conv_group_k_step",
            "lp_layout_conv_group_weight_base",
            "lp_layout_conv_tap_k_index",
            "lp_layout_conv_weight_k_total",
            "lp_layout_group_channels",
            "lp_layout_group_channel_index",
        ):
            self.assertIn(required, fallback_stripped,
                          f"cpu_fallback missing approved layout helper {required}")
        for required in (
            "lp_layout_broadcast_offset",
            "lp_layout_slice_copy_bytes",
            "lp_layout_reshape_copy_2d",
            "lp_layout_group_channels",
            "lp_layout_conv_weight_k_total",
            "lp_layout_wrow_init",
            "lp_layout_wrow_locate",
            "lp_layout_group_channel_index",
            "lp_layout_conv_tap_k_index",
        ):
            self.assertIn(required, fallback_ops_stripped,
                          f"cpu_fallback_ops missing approved layout helper {required}")
        layout_text = (common_dir / "litenpu_layout.c").read_text(encoding="utf-8")
        self.assertIn("lp_layout_matrix_init", layout_text)
        self.assertIn("lp_layout_matrix_finish_row", layout_text)
        self.assertIn("lp_layout_broadcast_offset", layout_text)
        runtime_text = (common_dir / "litenpu_layout_runtime.c").read_text(encoding="utf-8")
        for required in (
            "lp_layout_direct_prepare", "lp_layout_row_geom_from_desc",
            "lp_layout_prepack_rows_u8", "lp_layout_packed_weight_locate",
            "lp_layout_wrow_locate",
        ):
            self.assertIn(required, runtime_text)
        # Descriptor resolution ignores stale OpRecord layout flags (mechanical path).
        flag_bits = (1 << 5) | (1 << 6) | (1 << 12) | (1 << 13)
        flagged_pkg = self._mutated_op_record_pkg(
            (1, 3, 5),
            lambda rec: replace(rec, layer_flags=int(rec.layer_flags) | flag_bits),
        )
        fields, _ = self._run_hybrid_probe(flagged_pkg)
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["run_rc"], "0")
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")

        # Missing frozen descriptor for a CPU-step operand -> deterministic BAD_PLAN.
        missing_pkg = self._mutated_op_record_pkg(
            (1,),
            lambda rec: replace(rec, in_arena_off=int(rec.in_arena_off) + 4),
        )
        fields, _ = self._run_hybrid_probe(missing_pkg, require_pass=False)
        self.assertEqual(fields["result"], "FAIL")
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["run_rc"], str(int(ps.LP_ERR_BAD_PLAN)))

        # Missing frozen step access entry for a CPU operand -> deterministic BAD_PLAN.
        parsed = self.hybrid_result.parsed
        steps = list(parsed.plan.steps)
        step1 = steps[1]
        pruned_access = tuple(
            acc for acc in step1.access
            if not (int(acc.buffer_slot) == 4 and int(acc.mode) == 0 and
                    int(acc.byte_offset) == 1024 and int(acc.byte_len) == 1600)
        )
        self.assertEqual(len(pruned_access), len(step1.access) - 1)
        steps[1] = replace(step1, access=pruned_access)
        no_access_pkg = ps.build_v6_package(
            replace(parsed.plan, steps=tuple(steps)),
            constants=parsed.constants,
        )
        fields, _ = self._run_hybrid_probe(no_access_pkg, require_pass=False)
        self.assertEqual(fields["result"], "FAIL")
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["run_rc"], str(int(ps.LP_ERR_BAD_PLAN)))

        # Conflicting alias descriptor (same span/shape/dtype, different layout) -> BAD_PLAN.
        t3 = parsed.plan.tensors[3]
        bad_alias = replace(
            t3,
            layout_kind=int(ps.LayoutKind.PADDED_ROW),
        )
        conflict_plan = replace(
            parsed.plan,
            tensors=tuple(parsed.plan.tensors) + (bad_alias,),
        )
        conflict_pkg = ps.build_v6_package(
            conflict_plan, constants=parsed.constants
        )
        fields, _ = self._run_hybrid_probe(conflict_pkg, require_pass=False)
        self.assertEqual(fields["result"], "FAIL")
        self.assertEqual(fields["runner_create_rc"], "0")
        self.assertEqual(fields["run_rc"], str(int(ps.LP_ERR_BAD_PLAN)))

    def test_15_padded_row_reshape_compaction_ddr_and_onchip_0ulp(self) -> None:
        """D1 regression: explicit padded-row reshape compaction executes 0-ULP on DDR + ONCHIP."""
        from litenpu.common import (
            LAYER_SPACE_IN_ONCHIP,
            LAYER_SPACE_IN2_ONCHIP,
            LAYER_SPACE_OUT_ONCHIP,
            LayerFlags,
        )
        from test.test_identity_layout_folding import (
            _flatten_layer,
            _gemm_layer,
            _graph,
            _tensor,
            _compile_graph,
        )
        from test.harness.mock_plan_runtime import run_mock_plan

        g0 = _gemm_layer("g0", ["X"], "H0", (2, 1, 16), (2, 1, 24), seed=9)
        flat = _flatten_layer("fl", "H0", "flat", (2, 1, 24), (1, 1, 48))
        g1 = _gemm_layer("g1", ["flat"], "Y", (1, 1, 48), (1, 1, 16), in_zp=0, seed=10)
        graph = _graph(
            "padded_reshape_c_regression",
            {
                "X": _tensor("X", (2, 1, 16), zp=-4),
                "H0": _tensor("H0", (2, 1, 24)),
                "flat": _tensor("flat", (1, 1, 48)),
                "Y": _tensor("Y", (1, 1, 16)),
            },
            [g0, flat, g1],
            (2, 1, 16),
            (1, 1, 16),
        )

        cfg_ddr = HardwareConfig(features=HWFeature.CORE_BASE, onchip_arena_bytes=0)
        _lowered, _diags, built, serialized = _compile_graph(graph, cfg_ddr)
        parsed = serialized.parsed
        self.assertEqual(
            [int(s.kind) for s in parsed.steps],
            [
                int(ps.StepKind.COMPUTE_HW),
                int(ps.StepKind.COPY_STRIDED),
                int(ps.StepKind.COMPUTE_HW),
            ],
        )
        cut = built.normalized_layout.steps[1]
        self.assertEqual((cut.in_row_stride_bytes, cut.out_row_stride_bytes), (32, 48))
        self.assertEqual(
            int(cut.op_record.layer_flags) & int(LayerFlags.IN_PLACE_ALIAS),
            0,
        )
        self.assertEqual(int(cut.op_record.input_slot), 4)
        self.assertEqual(int(cut.op_record.output_slot), 4)
        self.assertEqual(
            int(cut.op_record.in_arena_off), int(cut.op_record.out_arena_off),
        )
        span = plan_single_span(parsed, 0)
        rng = np.random.default_rng(20261218)
        input_bytes = rng.integers(-128, 128, size=span[1], dtype=np.int8).tobytes()
        expected = oracle_output_bytes(serialized.pkg_bytes, cfg_ddr, input_bytes)
        emu = GoldenTileEmulator(serialized.pkg_bytes, hw_config=cfg_ddr)
        emu_out = np.asarray(
            emu.run(np.frombuffer(input_bytes, dtype=np.int8)), dtype=np.int8,
        ).reshape(-1).view(np.uint8).tobytes()
        self.assertEqual(emu_out, expected)
        mp = run_mock_plan(
            serialized.pkg_bytes,
            np.frombuffer(input_bytes, dtype=np.int8),
            hw_config=cfg_ddr,
            force_serial=True,
        )
        self.assertEqual(
            np.asarray(mp.output, dtype=np.int8).reshape(-1).view(np.uint8).tobytes(),
            expected,
        )
        fields, _ = run_phase5_exec_probe(
            self.probe,
            serialized.pkg_bytes,
            geom_fields=geom_fields_from_hw_geometry(serialized.hw_geometry),
            features=int(cfg_ddr.feature_mask),
            input_bytes=input_bytes,
            expected_bytes=expected,
        )
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")

        # Same plan with slot-4 activation descriptors marked ONCHIP:
        # 1) Legacy 6-slot plan (templates still SPACE_ARENA, no explicit ONCHIP OpRecord
        #    flags): the C runtime retains host-access demotion of slot 4 to DDR and
        #    executes the non-identity compaction 0-ULP (never skipped as a pure alias).
        cfg_onchip = HardwareConfig(
            features=HWFeature.CORE_BASE, onchip_arena_bytes=64 * 1024,
        )
        _l2, _d2, built2, serialized2 = _compile_graph(graph, cfg_onchip)
        plan = serialized2.parsed.plan
        patched_tensors = tuple(
            replace(t, layout_kind=int(ps.LayoutKind.ONCHIP))
            if any(int(sp.buffer_slot) == 4 for sp in t.spans)
            else t
            for t in plan.tensors
        )
        onchip_plan = replace(
            plan, tensors=patched_tensors, total_onchip_bytes=1024,
        )
        ps.validate_plan(onchip_plan)
        onchip_pkg = ps.build_v6_package(onchip_plan)
        ps.parse_v6_package(onchip_pkg)
        fields, _ = run_phase5_exec_probe(
            self.probe,
            onchip_pkg,
            geom_fields=geom_fields_from_hw_geometry(serialized2.hw_geometry),
            features=int(cfg_onchip.feature_mask),
            input_bytes=input_bytes,
            expected_bytes=expected,
        )
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")

        # 2) ADR-0026 explicit-ONCHIP plan (OpRecords patched with matching
        #    LAYER_SPACE_*_ONCHIP flags on every slot-4 operand): GoldenTileEmulator
        #    and MockPlanRuntime validate and execute the compaction 0-ULP, while the
        #    PF1.R C runtime deterministically rejects a non-pure-HW CPU reshape step
        #    touching an explicitly committed ONCHIP slot 4.
        const_hdr = pp.unpack_constants_header(plan.constants)
        op_off = int(const_hdr.op_records_offset)
        op_sz = int(const_hdr.op_records_size)
        orig_ops = pp.unpack_op_records(plan.constants[op_off : op_off + op_sz])
        patched_ops = []
        for rec in orig_ops:
            out_dt = int(rec.out_dtype)
            if int(rec.input_slot) == 4:
                out_dt |= int(LAYER_SPACE_IN_ONCHIP)
            if int(rec.input2_slot) == 4:
                out_dt |= int(LAYER_SPACE_IN2_ONCHIP)
            if int(rec.output_slot) == 4:
                out_dt |= int(LAYER_SPACE_OUT_ONCHIP)
            patched_ops.append(replace(rec, out_dtype=out_dt))
        patched_const = bytearray(plan.constants)
        patched_const[op_off : op_off + op_sz] = pp.pack_op_records(patched_ops)
        explicit_onchip_plan = replace(
            onchip_plan, constants=bytes(patched_const),
        )
        ps.validate_plan(explicit_onchip_plan)
        explicit_onchip_pkg = ps.build_v6_package(explicit_onchip_plan)
        ps.parse_v6_package(explicit_onchip_pkg)
        emu_on = GoldenTileEmulator(explicit_onchip_pkg, hw_config=cfg_onchip)
        emu_on_out = np.asarray(
            emu_on.run(np.frombuffer(input_bytes, dtype=np.int8)), dtype=np.int8,
        ).reshape(-1).view(np.uint8).tobytes()
        self.assertEqual(emu_on_out, expected)
        mp_on = run_mock_plan(
            explicit_onchip_pkg,
            np.frombuffer(input_bytes, dtype=np.int8),
            hw_config=cfg_onchip,
            force_serial=True,
        )
        self.assertEqual(
            np.asarray(mp_on.output, dtype=np.int8).reshape(-1).view(np.uint8).tobytes(),
            expected,
        )
        rej_fields, _ = run_phase5_exec_probe(
            self.probe,
            explicit_onchip_pkg,
            geom_fields=geom_fields_from_hw_geometry(serialized2.hw_geometry),
            features=int(cfg_onchip.feature_mask),
            mode="reject",
            expect_rc=int(ps.LP_ERR_UNSUPPORTED_OP),
        )
        self.assertEqual(rej_fields["result"], "PASS")

    def test_16_bert_onchip_mockplan_and_c_mock_0ulp(self) -> None:
        """D2 regression: BERT ONCHIP plan is 0-ULP in emulator, mockplan and C mock."""
        from litenpu.common import IO_DIR_INPUT
        from test.harness.mock_plan_runtime import run_mock_plan
        from test.model_matrix.builders import build_bert_base_proxy

        cfg = HardwareConfig(
            features=HWFeature.SEQ_TF,
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=64 * 1024,
        )
        proto = build_bert_base_proxy()
        res = pb.compile_onnx_to_v6_package(proto, hw_config=cfg)
        self.assertEqual(len(res.parsed.plan.buffers), 6)
        self.assertGreater(int(res.parsed.plan_header.total_onchip_bytes), 0)
        emu = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg)
        in_b = next(
            b for b in emu.io_bindings if int(b.direction) == int(IO_DIR_INPUT)
        )
        rng = np.random.default_rng(20261219)
        q = rng.integers(-128, 128, size=int(in_b.byte_size), dtype=np.int8)
        expected = oracle_output_bytes(res.pkg_bytes, cfg, q.tobytes())
        emu_out = np.asarray(emu.run(q), dtype=np.int8).reshape(-1).view(np.uint8).tobytes()
        self.assertEqual(emu_out, expected)
        mp = run_mock_plan(
            res.pkg_bytes, q, hw_config=cfg, force_serial=True,
        )
        mp_out = np.asarray(mp.output, dtype=np.int8).reshape(-1).view(np.uint8).tobytes()
        self.assertEqual(mp_out, expected)
        fields, _ = run_phase5_exec_probe(
            self.probe,
            res.pkg_bytes,
            geom_fields=geom_fields_from_hw_geometry(res.hw_geometry),
            features=int(cfg.feature_mask),
            input_bytes=q.tobytes(),
            expected_bytes=expected,
        )
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")


if __name__ == "__main__":
    unittest.main()
