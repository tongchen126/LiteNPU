#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 5 MF-14 runtime capability/diagnostic matrix tests.

Compiles a host C probe under ``build/refactor/P5/RT2_MF14/test_artifacts``
against the canonical ``driver/sources.mk`` source manifest and the opt-in
``mock://`` backend, using freshly compiled v6 package fixtures. The probe
asserts:

* the structured capability matrix is complete and truthful (named entries,
  support classification, limitation/reject flags, diagnostic codes);
* reserved ``litenpu_context_cfg_t`` fields, invalid fallback policies, invalid
  ``preferred_core`` values, unknown batch flag bits, and the reserved/removed
  ``SPREAD`` bit (UAPI ABI v3 removed ``NPU_BATCH_SPREAD``) are rejected
  deterministically with structured diagnostics and no output mutation;
* ``GROUP_WAIT`` and ``DMA_COHERENT_IO`` batch flags are accepted (``GROUP_WAIT``
  maps to the kernel group-fence wait path or serial group wait on direct paths);
* distinct contexts on one shared immutable model run concurrently 0-ULP with
  isolated workspaces/shared model BOs, and same-context overlapping submits
  return ``LITENPU_ERR_BUSY``;
* explicit ``preferred_core`` placement, ``CORE_ANY`` inheritance, multi-core
  completion placement, and on-chip affinity/capacity gating are truthful;
* ``AUTO_CPU``/``FORCE_CPU``/``DISABLED`` host CPU fallback gating rejects
  genuine ``COMPUTE_CPU`` operator fallback under ``DISABLED`` while allowing
  layout-only plans and producing 0-ULP ``AUTO``/``FORCE_CPU`` results;
* hybrid/multi-step plans are diagnosed as synchronized async fallback (no
  fake parallel/overlap claim), and their observed async behavior matches the
  diagnostic (synchronous completion, ``poll`` DONE, cancel reports already
  completed);
* external feeder streaming is explicitly unsupported: explicit requests and
  reserved config/flag paths are rejected/diagnosed deterministically, never a
  silent no-op.

All test artifacts remain under the repository ``build/`` directory.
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

from litenpu.common import DType, HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.models import OnnxQDQGraphBuilder, build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_WORK_DIR = Path(get_build_dir("refactor", "P5", "RT2_MF14", "test_artifacts"))
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_PROBE_SRC = _WORK_DIR / "runtime_capabilities_probe.c"

_PURE_INPUT_BYTES = 24
_PURE_OUTPUT_BYTES = 12
_LAYOUT_INPUT_BYTES = 24
_LAYOUT_OUTPUT_BYTES = 12
_HYBRID_INPUT_BYTES = 256
_HYBRID_OUTPUT_BYTES = 4096
_ONCHIP_ARENA_BYTES = 64 * 1024
_ONCHIP_INPUT_BYTES = 24
_ONCHIP_OUTPUT_BYTES = 12
_NUM_PURE_VARIANTS = 2


def _find_c_compiler() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        for candidate in ("gcc", "cc", "clang"):
            resolved = shutil.which(candidate)
            if resolved is not None:
                return [resolved]
        raise AssertionError(
            "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH "
            "(this suite must fail, not skip, without a compiler)"
        )
    if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _parse_driver_sources_mk() -> dict[str, str]:
    """Parse variable definitions (including continuations) from ``driver/sources.mk``."""
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"canonical driver source manifest missing: {_SOURCES_MK}")
    parsed: dict[str, str] = {}
    current: str | None = None
    for raw_line in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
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
            parsed[current] = match.group(2)
        elif current is not None:
            parsed[current] = (parsed[current] + " " + stripped).strip()
        if not continued:
            current = None
    return parsed


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve a source variable from canonical ``driver/sources.mk``.

    Supports explicit paths and the canonical ``$(sort $(wildcard ...))`` form
    without hardcoding a second source list in this test.
    """
    raw_vars = _parse_driver_sources_mk()
    if var_name not in raw_vars:
        raise AssertionError(f"{_SOURCES_MK} missing {var_name}")
    value = raw_vars[var_name].replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))
    pattern_re = re.compile(r"\$\(wildcard\s+([^()]*)\)")
    while True:
        match = pattern_re.search(value)
        if match is None:
            break
        expanded: list[str] = []
        for token in match.group(1).split():
            pattern = Path(token)
            for path in sorted(pattern.parent.glob(pattern.name)):
                expanded.append(str(path))
        value = value[: match.start()] + " ".join(expanded) + value[match.end() :]
    value = re.sub(r"\$\(sort\s+([^()]*)\)", r"\1", value)
    if "$(" in value:
        raise AssertionError(f"unexpanded make expression in {var_name}: {value!r}")
    paths = [Path(tok) for tok in value.split() if tok]
    if not paths:
        raise AssertionError(f"{var_name} resolves to no files")
    return paths


def _resolve_probe_sources() -> tuple[list[Path], list[Path]]:
    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    prod_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_PROD_SRCS")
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
    backend_srcs = [*mock_srcs, *platform_srcs]
    for src in [*common_srcs, *backend_srcs]:
        if not src.is_file():
            raise AssertionError(f"required C source missing: {src}")
    return common_srcs, backend_srcs


def _compile_probe(cc: list[str], probe_src: Path) -> Path:
    env = get_tool_env(include_vivado=False)
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    common_srcs, backend_srcs = _resolve_probe_sources()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    probe_src.write_text(_RUNTIME_CAPABILITIES_PROBE_C, encoding="utf-8")

    common_flags = [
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
    gnuc_flags = [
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
        (probe_src, obj_dir / "runtime_capabilities_probe.o", gnuc_flags)
    ]
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", common_flags))
    for src in backend_srcs:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", gnuc_flags))

    def _compile_job(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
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

    last_error = ""
    objs: list[Path] = []
    for attempt in range(2):
        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            results = list(pool.map(_compile_job, jobs))
        failures = [
            f"compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            for (_, proc), (src, _, _) in zip(results, jobs)
            if proc.returncode != 0
        ]
        if not failures:
            objs = [obj for obj, _ in results]
            break
        last_error = "\n".join(failures)
        if attempt == 0:
            continue
    if not objs:
        raise AssertionError(last_error)

    bin_path = _WORK_DIR / "runtime_capabilities_probe"
    link = subprocess.run(
        [*cc, "-pthread", *[str(o) for o in objs], "-lm", "-o", str(bin_path)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if link.returncode != 0:
        raise AssertionError(f"probe link failed:\n{link.stdout}{link.stderr}")
    return bin_path


def _build_micro_gemm_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(102)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr):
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
        nodes.append(helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], axis=0, name=f"{tag}_bdql"))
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


def _build_layout_only_onnx() -> onnx.ModelProto:
    """GEMM followed by Flatten -> one COMPUTE_HW + one COPY_STRIDED (layout-only)."""
    graph_builder = OnnxQDQGraphBuilder("layout_only_gemm_flatten", act_dtype=DType.INT8)
    rng = np.random.default_rng(5300)
    x = graph_builder.qdq("X", "in", 0.03, -6)
    y = graph_builder.linear(
        rng, x, "fc", 24, 12, in_scale=0.03, out_scale=0.045, out_zp=0,
        use_gemm_transb=True,
    )
    graph_builder.nodes.append(helper.make_node("Flatten", [y], ["Y"], axis=1, name="flat"))
    model = graph_builder.finalize("X", (1, 24), "Y", (1, 12))
    return model


def _write_case_fixture(
    name: str,
    model: onnx.ModelProto,
    hw: HardwareConfig,
    variants: list[tuple[bytes, str]],
) -> None:
    case_dir = _FIXTURE_DIR / name
    case_dir.mkdir(parents=True, exist_ok=True)
    result = pb.compile_onnx_to_v6_package(model, hw_config=hw)
    (case_dir / "pkg.bin").write_bytes(result.pkg_bytes)
    emu = GoldenTileEmulator(result.pkg_bytes, hw_config=hw)
    for idx, (raw, dtype_name) in enumerate(variants):
        if dtype_name == "uint8":
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
        elif dtype_name == "int8":
            arr = np.frombuffer(raw, dtype=np.int8).copy()
        else:
            raise AssertionError(f"unsupported fixture input dtype {dtype_name!r}")
        out = np.asarray(emu.run(arr)).reshape(-1).astype(np.uint8).tobytes()
        (case_dir / f"input_{idx}.bin").write_bytes(raw)
        (case_dir / f"expected_{idx}.bin").write_bytes(out)


def _write_fixtures() -> None:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    hw_zero_onchip = HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=0,
        features=HWFeature.FULL,
    )
    hw_onchip = HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=_ONCHIP_ARENA_BYTES,
        features=HWFeature.FULL,
    )
    micro = _build_micro_gemm_onnx()
    pure_variants = []
    for idx in range(_NUM_PURE_VARIANTS):
        rng = np.random.default_rng(5200 + idx)
        pure_variants.append(
            (
                rng.integers(-128, 128, size=_PURE_INPUT_BYTES, dtype=np.int8).tobytes(),
                "int8",
            )
        )
    _write_case_fixture("pure", micro, hw_zero_onchip, pure_variants)

    layout_rng = np.random.default_rng(5300)
    _write_case_fixture(
        "layout_only",
        _build_layout_only_onnx(),
        hw_zero_onchip,
        [
            (
                layout_rng.integers(-128, 128, size=_LAYOUT_INPUT_BYTES, dtype=np.int8).tobytes(),
                "int8",
            )
        ],
    )

    hybrid_rng = np.random.default_rng(5400)
    _write_case_fixture(
        "hybrid",
        build_parametric_deconv_onnx(),
        hw_zero_onchip,
        [
            (
                hybrid_rng.integers(0, 256, size=_HYBRID_INPUT_BYTES, dtype=np.uint8).tobytes(),
                "uint8",
            )
        ],
    )

    onchip_rng = np.random.default_rng(5500)
    _write_case_fixture(
        "onchip",
        micro,
        hw_onchip,
        [
            (
                onchip_rng.integers(-128, 128, size=_ONCHIP_INPUT_BYTES, dtype=np.int8).tobytes(),
                "int8",
            )
        ],
    )

    pures = sorted(p.name for p in (_FIXTURE_DIR / "pure").glob("*.bin"))
    if len([n for n in pures if n.startswith("input_")]) != _NUM_PURE_VARIANTS:
        raise AssertionError("pure fixture variant generation incomplete")
    if _PURE_OUTPUT_BYTES <= 0 or _HYBRID_OUTPUT_BYTES <= 0 or _LAYOUT_OUTPUT_BYTES <= 0:
        raise AssertionError("invalid fixture constants")
    if _ONCHIP_OUTPUT_BYTES <= 0 or _ONCHIP_INPUT_BYTES <= 0:
        raise AssertionError("invalid on-chip fixture constants")


class TestRuntimeCapabilities(unittest.TestCase):
    """Phase 5 MF-14 explicit runtime capability/diagnostic matrix suite."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.cc = _find_c_compiler()
        cls.env = get_tool_env(include_vivado=False)
        _write_fixtures()
        cls.probe_bin = _compile_probe(cls.cc, _PROBE_SRC)

    def _run_mode(self, mode: str) -> str:
        proc = subprocess.run(
            [str(self.probe_bin), mode, str(_FIXTURE_DIR)],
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
            f"runtime capabilities probe mode '{mode}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"PASS {mode}", proc.stdout)
        return proc.stdout

    def test_01_capability_matrix_entries_truthful(self) -> None:
        self._run_mode("matrix")

    def test_02_reserved_cfg_and_batch_flags_deterministic(self) -> None:
        self._run_mode("cfg_flags")

    def test_03_multi_context_concurrency_and_same_context_busy(self) -> None:
        self._run_mode("multicontext")

    def test_04_multicore_preferred_core_and_onchip_affinity(self) -> None:
        self._run_mode("multicore")

    def test_05_host_cpu_fallback_policy_gating(self) -> None:
        self._run_mode("fallback")

    def test_06_async_pure_vs_hybrid_sync_fallback_diagnostic(self) -> None:
        self._run_mode("async_hybrid")

    def test_07_external_feeder_explicitly_unsupported_no_silent_noop(self) -> None:
        self._run_mode("feeder")


_RUNTIME_CAPABILITIES_PROBE_C = r"""
/* Host P5 MF-14 runtime capability/diagnostic matrix probe (mock + v6 fixtures). */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_runtime_diag.h"
#include "litenpu_context.h"

/* Named Probe Constants (no raw magic values in probe logic). */
#define PROBE_RESULT_OK             0
#define PROBE_RESULT_FAIL           1
#define PROBE_ARG_COUNT             3
#define PROBE_ZERO                  0u
#define PROBE_ONE                   1u
#define PROBE_TWO                   2u
#define PROBE_THREE                 3u
#define PROBE_FOUR                  4u
#define PROBE_U64_ZERO              0ULL
#define PROBE_U64_ONE               1ULL
#define PROBE_PATH_CAP              512u
#define PROBE_REL_CAP               128u
#define PROBE_MOCK_URI              "mock://"
#define PROBE_FEATURE_MASK          0xFu
#define PROBE_CORES_ONE             1u
#define PROBE_CORES_TWO             2u
#define PROBE_CORE_ZERO             0u
#define PROBE_CORE_ONE              1u
#define PROBE_ONCHIP_KB             64u
#define PROBE_ONCHIP_ZERO_KB        0u
#define PROBE_ONCHIP_BYTES          ((uint64_t)PROBE_ONCHIP_KB * 1024ULL)
#define PROBE_MODEL_NUM_IO          1u
#define PROBE_INPUT_VARIANTS        2u
#define PROBE_OUT_SENTINEL          0xA5u
#define PROBE_HANDLE_SENTINEL       0x5Au
#define PROBE_BUFFER_GUARD_BYTES    64u
#define PROBE_BATCH_UNKNOWN_FLAG    (1u << 31)
#define PROBE_INVALID_POLICY_VALUE  99
#define PROBE_INVALID_FEATURE_REQ   99
#define PROBE_WAIT_TIMEOUT_MS       100u
#define PROBE_POLL_SPIN_LIMIT       100000u
#define PROBE_CTX_COUNT             4u
#define PROBE_CONCURRENT_ROUNDS     3u
#define PROBE_ERR_COPY_CAP          256u

#define PROBE_FIX_PURE              "pure"
#define PROBE_FIX_LAYOUT            "layout_only"
#define PROBE_FIX_HYBRID            "hybrid"
#define PROBE_FIX_ONCHIP            "onchip"

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

#define CHECK(cond, msg) PROBE_CHECK(cond, msg)

/* File / Byte Helpers -------------------------------------------------------------------------- */

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    *len_out = (size_t)PROBE_ZERO;
    if (path == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        (void)fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > (size_t)PROBE_ZERO ? (size_t)sz : (size_t)PROBE_ONE);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, (size_t)PROBE_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int probe_path_join(char *dst, size_t cap, const char *dir, const char *rel)
{
    int n;
    if (dst == NULL || cap == (size_t)PROBE_ZERO || dir == NULL || rel == NULL) {
        return PROBE_RESULT_FAIL;
    }
    n = snprintf(dst, cap, "%s/%s", dir, rel);
    return (n > 0 && (size_t)n < cap) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static uint32_t probe_compare_bytes(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t i;
    uint32_t mism = PROBE_ZERO;
    for (i = (size_t)PROBE_ZERO; i < n; ++i) {
        if (a[i] != b[i]) {
            mism += PROBE_ONE;
        }
    }
    return mism;
}

static int probe_check_output(const uint8_t *buf, const uint8_t *exp, size_t len)
{
    return (probe_compare_bytes(buf, exp, len) == PROBE_ZERO) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static uint8_t *probe_alloc_out_buf(size_t len)
{
    return (uint8_t *)malloc(len + (size_t)PROBE_BUFFER_GUARD_BYTES);
}

static void probe_fill_sentinel(uint8_t *buf, size_t len)
{
    memset(buf, (int)PROBE_OUT_SENTINEL, len + (size_t)PROBE_BUFFER_GUARD_BYTES);
}

static int probe_buffer_untouched(const uint8_t *buf, size_t len)
{
    size_t i;
    size_t total = len + (size_t)PROBE_BUFFER_GUARD_BYTES;
    for (i = (size_t)PROBE_ZERO; i < total; ++i) {
        if (buf[i] != (uint8_t)PROBE_OUT_SENTINEL) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_handle_is_zero(const litenpu_async_handle_t *h)
{
    if (h == NULL) {
        return PROBE_RESULT_FAIL;
    }
    return (h->handle_id == PROBE_U64_ZERO &&
            h->reserved[0] == PROBE_U64_ZERO &&
            h->reserved[1] == PROBE_U64_ZERO &&
            h->reserved[2] == PROBE_U64_ZERO) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

/* Fixture / Model / View Helpers --------------------------------------------------------------- */

typedef struct {
    uint8_t *in;
    size_t   in_len;
    uint8_t *exp;
    size_t   out_len;
} probe_variant_t;

static void probe_free_variant(probe_variant_t *v)
{
    if (v == NULL) {
        return;
    }
    free(v->in);
    free(v->exp);
    memset(v, 0, sizeof(*v));
}

static int probe_load_variant(
    const char *fixdir,
    const char *case_name,
    uint32_t    idx,
    probe_variant_t *v)
{
    char rel[PROBE_REL_CAP];
    char path[PROBE_PATH_CAP];
    int n;

    memset(v, 0, sizeof(*v));
    n = snprintf(rel, sizeof(rel), "%s/input_%u.bin", case_name, idx);
    if (n <= 0 || (size_t)n >= sizeof(rel) ||
        probe_path_join(path, sizeof(path), fixdir, rel) != PROBE_RESULT_OK) {
        return PROBE_RESULT_FAIL;
    }
    v->in = probe_read_file(path, &v->in_len);
    n = snprintf(rel, sizeof(rel), "%s/expected_%u.bin", case_name, idx);
    if (n <= 0 || (size_t)n >= sizeof(rel) ||
        probe_path_join(path, sizeof(path), fixdir, rel) != PROBE_RESULT_OK) {
        probe_free_variant(v);
        return PROBE_RESULT_FAIL;
    }
    v->exp = probe_read_file(path, &v->out_len);
    if (v->in == NULL || v->exp == NULL ||
        v->in_len == (size_t)PROBE_ZERO || v->out_len == (size_t)PROBE_ZERO) {
        probe_free_variant(v);
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

static int probe_load_variants(
    const char      *fixdir,
    const char      *case_name,
    probe_variant_t *variants,
    uint32_t         count)
{
    uint32_t i;
    for (i = PROBE_ZERO; i < count; ++i) {
        if (probe_load_variant(fixdir, case_name, i, &variants[i]) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static void probe_free_variants(probe_variant_t *variants, uint32_t count)
{
    uint32_t i;
    for (i = PROBE_ZERO; i < count; ++i) {
        probe_free_variant(&variants[i]);
    }
}

static int probe_open_mock_dev(
    litenpu_device_t **dev_out,
    uint32_t           num_cores,
    uint32_t           onchip_kb,
    int                zero_onchip)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    int rc;

    *dev_out = NULL;
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = num_cores;
    if (zero_onchip != 0) {
        mcfg.use_zero_onchip = true;
        mcfg.onchip_kb = onchip_kb;
    } else {
        mcfg.use_zero_onchip = false;
        mcfg.onchip_kb = onchip_kb;
    }
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = 0u;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = PROBE_FEATURE_MASK;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri(PROBE_MOCK_URI, &dcfg, dev_out);
    return rc;
}

static int probe_load_model_fixture(
    litenpu_device_t *dev,
    const char       *fixdir,
    const char       *case_name,
    litenpu_model_t **model_out)
{
    char rel[PROBE_REL_CAP];
    char pkg_path[PROBE_PATH_CAP];
    uint8_t *pkg = NULL;
    size_t pkg_len = (size_t)PROBE_ZERO;
    litenpu_model_cfg_t mcfg;
    int n;
    int rc;

    *model_out = NULL;
    n = snprintf(rel, sizeof(rel), "%s/pkg.bin", case_name);
    if (n <= 0 || (size_t)n >= sizeof(rel) ||
        probe_path_join(pkg_path, sizeof(pkg_path), fixdir, rel) != PROBE_RESULT_OK) {
        return LITENPU_ERR_INVALID_ARG;
    }
    pkg = probe_read_file(pkg_path, &pkg_len);
    if (pkg == NULL || pkg_len == (size_t)PROBE_ZERO) {
        free(pkg);
        return LITENPU_ERR_IO;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, model_out);
    free(pkg);
    return rc;
}

static int probe_get_single_io(
    const litenpu_model_t *model,
    litenpu_io_info_t     *in_info,
    litenpu_io_info_t     *out_info)
{
    if (model == NULL || in_info == NULL || out_info == NULL) {
        return PROBE_RESULT_FAIL;
    }
    if (litenpu_model_num_inputs(model) != PROBE_MODEL_NUM_IO ||
        litenpu_model_num_outputs(model) != PROBE_MODEL_NUM_IO) {
        return PROBE_RESULT_FAIL;
    }
    memset(in_info, PROBE_ZERO, sizeof(*in_info));
    memset(out_info, PROBE_ZERO, sizeof(*out_info));
    if (litenpu_model_get_input_info(model, PROBE_ZERO, in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, PROBE_ZERO, out_info) != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (in_info->byte_size == PROBE_ZERO || out_info->byte_size == PROBE_ZERO) {
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

static int probe_make_view_from_info(
    litenpu_tensor_view_t    *view,
    const litenpu_io_info_t  *info,
    void                     *data)
{
    uint32_t d;
    if (view == NULL || info == NULL) {
        return PROBE_RESULT_FAIL;
    }
    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (uint32_t)info->ndim;
    for (d = PROBE_ZERO; d < (uint32_t)info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
    view->scale = 0.0f;
    view->zero_point = 0;
    return PROBE_RESULT_OK;
}

static int probe_make_views_for_model(
    const litenpu_model_t *model,
    litenpu_tensor_view_t *in_view,
    void                  *in_data,
    litenpu_tensor_view_t *out_view,
    void                  *out_data)
{
    litenpu_io_info_t info;
    int rc;

    memset(&info, PROBE_ZERO, sizeof(info));
    rc = litenpu_model_get_input_info(model, PROBE_ZERO, &info);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (probe_make_view_from_info(in_view, &info, in_data) != PROBE_RESULT_OK) {
        return PROBE_RESULT_FAIL;
    }
    memset(&info, PROBE_ZERO, sizeof(info));
    rc = litenpu_model_get_output_info(model, PROBE_ZERO, &info);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    return probe_make_view_from_info(out_view, &info, out_data);
}

static int probe_inspect_plan(
    const litenpu_model_t     *model,
    litenpu_exec_plan_info_t  *info_out)
{
    litenpu_rt_model_t *rt = litenpu_model_get_rt_model(model);
    if (rt == NULL || !litenpu_rt_model_is_initialized(rt) || info_out == NULL) {
        return PROBE_RESULT_FAIL;
    }
    return (litenpu_exec_inspect_plan(rt, info_out) == LITENPU_OK)
        ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

typedef struct {
    uint32_t      count;
    litenpu_bo_t *bos[LITENPU_RT_MAX_SLOTS];
    uint64_t      sizes[LITENPU_RT_MAX_SLOTS];
} probe_model_bo_snap_t;

static int probe_snapshot_model_bos(
    const litenpu_model_t   *model,
    probe_model_bo_snap_t   *snap)
{
    litenpu_rt_model_t *rt;
    uint32_t i;

    if (model == NULL || snap == NULL) {
        return PROBE_RESULT_FAIL;
    }
    memset(snap, PROBE_ZERO, sizeof(*snap));
    rt = litenpu_model_get_rt_model(model);
    if (rt == NULL || !litenpu_rt_model_is_initialized(rt)) {
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < litenpu_rt_model_slot_count(rt); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        if (s == NULL) {
            return PROBE_RESULT_FAIL;
        }
        if (!litenpu_rt_owner_is_model_owned(s->owner_class)) {
            continue;
        }
        if (s->bo == NULL || snap->count >= LITENPU_RT_MAX_SLOTS) {
            return PROBE_RESULT_FAIL;
        }
        snap->bos[snap->count] = s->bo;
        snap->sizes[snap->count] = litenpu_bo_size(s->bo);
        snap->count += PROBE_ONE;
    }
    return (snap->count > PROBE_ZERO) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static int probe_verify_model_bos(
    const litenpu_model_t     *model,
    const probe_model_bo_snap_t *before)
{
    probe_model_bo_snap_t after;
    uint32_t i;

    if (probe_snapshot_model_bos(model, &after) != PROBE_RESULT_OK ||
        after.count != before->count) {
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < before->count; ++i) {
        if (after.bos[i] != before->bos[i] || after.sizes[i] != before->sizes[i]) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_context_poll_done(
    litenpu_context_t      *ctx,
    litenpu_async_handle_t  handle,
    uint32_t               *spins_out)
{
    uint32_t spins = PROBE_ZERO;
    int rc;

    do {
        rc = litenpu_context_poll(ctx, handle);
        if (rc == LITENPU_POLL_PENDING) {
            spins += PROBE_ONE;
        }
    } while (rc == LITENPU_POLL_PENDING && spins < PROBE_POLL_SPIN_LIMIT);
    if (spins_out != NULL) {
        *spins_out = spins;
    }
    return rc;
}

/* Diagnostic / Capability Expectations --------------------------------------------------------- */

static int probe_check_diag(
    const litenpu_runtime_diag_t  *d,
    int32_t                        code,
    litenpu_runtime_cap_id_t       cap,
    litenpu_runtime_diag_reason_t  reason,
    litenpu_runtime_support_t      support)
{
    if (d == NULL) {
        return PROBE_RESULT_FAIL;
    }
    if (d->code != code || d->capability != cap || d->reason != reason ||
        d->support != support || d->message[0] == '\0') {
        return PROBE_RESULT_FAIL;
    }
    {
        const char *rn = litenpu_runtime_diag_reason_name(reason);
        if (rn == NULL || rn[0] == '\0') {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_check_cap(
    litenpu_runtime_cap_id_t  id,
    litenpu_runtime_support_t support,
    uint32_t                  must_flags,
    uint32_t                  forbid_flags,
    int32_t                   diagnostic_code)
{
    litenpu_runtime_capability_t c;
    if (litenpu_runtime_capability_get(id, &c) != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (c.id != id || c.support != support ||
        (c.flags & must_flags) != must_flags ||
        (c.flags & forbid_flags) != PROBE_ZERO ||
        c.diagnostic_code != diagnostic_code ||
        c.name == NULL || c.name[0] == '\0' ||
        c.summary == NULL || c.summary[0] == '\0') {
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

/* Test Mode 1: Capability Matrix Truthfulness -------------------------------------------------- */

static int test_matrix(void)
{
    uint32_t count = litenpu_runtime_capability_count();
    uint32_t i;
    litenpu_runtime_diag_t diag;
    litenpu_runtime_capability_t cap;

    CHECK(count == (uint32_t)LITENPU_RUNTIME_CAP_COUNT && count > PROBE_ZERO,
          "capability count matches enum");
    for (i = PROBE_ZERO; i < count; ++i) {
        litenpu_runtime_cap_id_t id = (litenpu_runtime_cap_id_t)i;
        memset(&cap, (int)PROBE_OUT_SENTINEL, sizeof(cap));
        CHECK(litenpu_runtime_capability_get(id, &cap) == LITENPU_OK, "capability get");
        CHECK(cap.id == id, "capability id round-trip");
        CHECK(cap.support >= LITENPU_RUNTIME_SUPPORT_SUPPORTED &&
              cap.support < LITENPU_RUNTIME_SUPPORT_COUNT, "capability support range");
        CHECK((cap.flags & ~LITENPU_RUNTIME_CAP_FLAG_ALL) == PROBE_ZERO,
              "capability flags known");
        CHECK(cap.name != NULL && cap.name[0] != '\0', "capability name present");
        CHECK(cap.summary != NULL && cap.summary[0] != '\0', "capability summary present");
        CHECK(litenpu_runtime_capability_id_name(id) != NULL &&
              litenpu_runtime_capability_id_name(id)[0] != '\0', "capability id name");
        CHECK(litenpu_runtime_support_name(cap.support) != NULL &&
              litenpu_runtime_support_name(cap.support)[0] != '\0', "support name");
        CHECK(litenpu_runtime_support_is_available(cap.support) ==
              (cap.support == LITENPU_RUNTIME_SUPPORT_SUPPORTED ||
               cap.support == LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS),
              "support availability helper");
    }
    for (i = PROBE_ZERO; i < (uint32_t)LITENPU_RUNTIME_SUPPORT_COUNT; ++i) {
        CHECK(litenpu_runtime_support_name((litenpu_runtime_support_t)i)[0] != '\0',
              "all support names nonempty");
    }
    for (i = PROBE_ZERO; i < (uint32_t)LITENPU_RUNTIME_DIAG_REASON_COUNT; ++i) {
        CHECK(litenpu_runtime_diag_reason_name((litenpu_runtime_diag_reason_t)i)[0] != '\0',
              "all reason names nonempty");
    }
    CHECK(litenpu_runtime_capability_id_name((litenpu_runtime_cap_id_t)count)[0] != '\0',
          "invalid id name nonempty");
    CHECK(litenpu_runtime_capability_get((litenpu_runtime_cap_id_t)count, &cap) ==
          LITENPU_ERR_INVALID_ARG, "out-of-range capability rejected");
    CHECK(litenpu_runtime_capability_get(LITENPU_RUNTIME_CAP_BATCH_SYNC, NULL) ==
          LITENPU_ERR_NULL_PTR, "NULL capability out rejected");

    memset(&diag, (int)PROBE_OUT_SENTINEL, sizeof(diag));
    CHECK(litenpu_runtime_diag_init(&diag) == LITENPU_OK, "diag init");
    CHECK(diag.code == LITENPU_OK && diag.capability == LITENPU_RUNTIME_CAP_NONE &&
          diag.reason == LITENPU_RUNTIME_DIAG_REASON_NONE &&
          diag.support == LITENPU_RUNTIME_SUPPORT_SUPPORTED &&
          diag.detail0 == PROBE_ZERO && diag.detail1 == PROBE_ZERO &&
          diag.detail2 == PROBE_ZERO && diag.detail3 == PROBE_ZERO &&
          diag.message[0] == '\0', "diag init cleared fields");
    CHECK(litenpu_runtime_diag_init(NULL) == LITENPU_ERR_NULL_PTR, "diag init NULL");
    litenpu_runtime_diag_clear(NULL);

    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_SYNC,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION |
                          LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT,
                          LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK,
                          LITENPU_OK) == PROBE_RESULT_OK, "batch sync entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_ASYNC_PURE_HW,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC |
                          LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT,
                          LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK,
                          LITENPU_OK) == PROBE_RESULT_OK, "batch async pure entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_ASYNC_SYNC_FALLBACK,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK |
                          LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM |
                          LITENPU_RUNTIME_CAP_FLAG_SINGLE_WORKSPACE_SLOT,
                          LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC,
                          LITENPU_OK) == PROBE_RESULT_OK, "batch async fallback entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_FLAG_DMA_COHERENT_IO,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED, PROBE_ZERO, PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "batch dma flag entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_FLAG_GROUP_WAIT,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_OPTIONAL_KERNEL_GROUP_PATH |
                          LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "batch group wait entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_FLAG_SPREAD,
                          LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                          LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK,
                          LITENPU_ERR_UNSUPPORTED_OP) == PROBE_RESULT_OK, "batch spread entry");
    {
        litenpu_runtime_capability_t group_cap;
        litenpu_runtime_capability_t spread_cap;
        CHECK(litenpu_runtime_capability_get(LITENPU_RUNTIME_CAP_BATCH_FLAG_GROUP_WAIT, &group_cap) ==
              LITENPU_OK && strstr(group_cap.summary, "NPU_BATCH_GROUP_FENCE") != NULL &&
              strstr(group_cap.summary, "group fence") != NULL,
              "batch GROUP_WAIT summary maps NPU_BATCH_GROUP_FENCE");
        CHECK(litenpu_runtime_capability_get(LITENPU_RUNTIME_CAP_BATCH_FLAG_SPREAD, &spread_cap) ==
              LITENPU_OK && strstr(spread_cap.summary, "removed") != NULL &&
              strstr(spread_cap.summary, "EOPNOTSUPP") != NULL,
              "batch SPREAD summary documents UAPI removal/reject");
    }
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_BATCH_UNKNOWN_FLAGS_REJECT,
                          LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                          PROBE_ZERO,
                          LITENPU_ERR_INVALID_ARG) == PROBE_RESULT_OK, "batch unknown flags entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_ASYNC_PURE_HW_SINGLE_SEG,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC |
                          LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION |
                          LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "async pure entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_ASYNC_MULTI_STEP_HYBRID_SYNC_FALLBACK,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK |
                          LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM,
                          LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC,
                          LITENPU_OK) == PROBE_RESULT_OK, "async hybrid fallback entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_ASYNC_TIMEOUT_KEEPS_PENDING,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC,
                          PROBE_ZERO,
                          LITENPU_ERR_HAL_TIMEOUT) == PROBE_RESULT_OK, "async timeout entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_ASYNC_DEFERRED_CANCEL,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "async deferred cancel entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_ASYNC_INFLIGHT_CANCEL_UNSUPPORTED,
                          LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_NO_PREEMPTION |
                          LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                          PROBE_ZERO,
                          LITENPU_ERR_BUSY) == PROBE_RESULT_OK, "async inflight cancel entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_MULTI_CONTEXT_CONCURRENT,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_PER_CONTEXT_WORKSPACE |
                          LITENPU_RUNTIME_CAP_FLAG_SHARED_MODEL_BOS,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "multi-context concurrent entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_MULTI_CONTEXT_SHARED_MODEL_BOS,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_SHARED_MODEL_BOS,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "shared model BO entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_MULTI_CONTEXT_ISOLATED_WORKSPACE,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_PER_CONTEXT_WORKSPACE,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "isolated workspace entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_MULTI_CONTEXT_SAME_CTX_BUSY,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                          PROBE_ZERO,
                          LITENPU_ERR_BUSY) == PROBE_RESULT_OK, "same-context busy entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_MULTI_CORE_PLACEMENT,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION |
                          LITENPU_RUNTIME_CAP_FLAG_NO_PREEMPTION |
                          LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "multi-core placement entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_PREFERRED_CORE_SELECTION,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "preferred core entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_CORE_ANY_SELECTION,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY |
                          LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "CORE_ANY entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_ONCHIP_CORE_AFFINITY,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_PER_CORE_AFFINITY,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "onchip affinity entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_FALLBACK_AUTO_CPU,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_GENUINE_CPU_OPERATOR_GATE,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "fallback auto entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_FALLBACK_FORCE_CPU,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS,
                          LITENPU_RUNTIME_CAP_FLAG_DIAGNOSTIC_CPU_ONLY |
                          LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "fallback force entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_FALLBACK_DISABLED_CPU_OPERATOR_REJECT,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_GENUINE_CPU_OPERATOR_GATE |
                          LITENPU_RUNTIME_CAP_FLAG_LAYOUT_ONLY_ALLOWED,
                          PROBE_ZERO,
                          LITENPU_ERR_HW_CAPS_MISMATCH) == PROBE_RESULT_OK,
          "fallback disabled reject entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_FALLBACK_LAYOUT_ONLY_STEPS_ALLOWED,
                          LITENPU_RUNTIME_SUPPORT_SUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_LAYOUT_ONLY_ALLOWED,
                          PROBE_ZERO,
                          LITENPU_OK) == PROBE_RESULT_OK, "fallback layout-only entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_EXTERNAL_FEEDER_STREAMING,
                          LITENPU_RUNTIME_SUPPORT_UNSUPPORTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                          LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK,
                          LITENPU_ERR_UNSUPPORTED_OP) == PROBE_RESULT_OK,
          "external feeder entry");
    CHECK(probe_check_cap(LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                          LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED,
                          LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT |
                          LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP,
                          PROBE_ZERO,
                          LITENPU_ERR_INVALID_ARG) == PROBE_RESULT_OK,
          "reserved config entry");
    return PROBE_RESULT_OK;
}

/* Test Mode 2: Reserved Config / Batch Flags Deterministic Rejection ---------------------------- */

static int test_cfg_flags(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_runtime_diag_t diag;
    litenpu_device_info_t info_before;
    litenpu_device_info_t info_after;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_INPUT_VARIANTS];
    litenpu_tensor_view_t in_single;
    litenpu_tensor_view_t out_single;
    uint8_t *single_out = NULL;
    uint8_t *out_a = NULL;
    uint8_t *out_b = NULL;
    litenpu_tensor_view_t in_a;
    litenpu_tensor_view_t out_a_v;
    litenpu_tensor_view_t in_b;
    litenpu_tensor_view_t out_b_v;
    litenpu_batch_item_t items[PROBE_TWO];
    litenpu_run_stats_t single_stats;
    litenpu_run_stats_t stats;
    const uint32_t accepted_flags[PROBE_FOUR] = {
        PROBE_ZERO,
        LITENPU_BATCH_FLAG_DMA_COHERENT_IO,
        LITENPU_BATCH_FLAG_GROUP_WAIT,
        LITENPU_BATCH_FLAG_DMA_COHERENT_IO | LITENPU_BATCH_FLAG_GROUP_WAIT
    };
    uint32_t accepted = PROBE_ZERO;
    uint32_t i;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open mock device");
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_PURE, &model) == LITENPU_OK &&
          model != NULL, "load pure fixture");
    CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "single IO info");
    CHECK(probe_load_variants(fixdir, PROBE_FIX_PURE, variants, PROBE_INPUT_VARIANTS) ==
          PROBE_RESULT_OK, "load pure variants");

    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) == LITENPU_OK,
          "default cfg valid");
    CHECK(probe_check_diag(&diag, LITENPU_OK, LITENPU_RUNTIME_CAP_NONE,
                           LITENPU_RUNTIME_DIAG_REASON_VALID,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK,
          "default cfg diag valid");
    CHECK(litenpu_runtime_validate_context_cfg(NULL, PROBE_CORES_TWO, &diag) == LITENPU_OK,
          "NULL cfg valid defaults");

    /* Reserved _reserved_u32 rejected before allocation. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg._reserved_u32 = PROBE_ONE;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) ==
          LITENPU_ERR_INVALID_ARG, "reserved u32 invalid");
    CHECK(probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                           LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
                           LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED) == PROBE_RESULT_OK,
          "reserved u32 diag");
    CHECK(litenpu_get_device_info(dev, &info_before) == LITENPU_OK, "info before reserved");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "reserved u32 context rejected");
    CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK &&
          info_after.mem_free_bytes == info_before.mem_free_bytes,
          "reserved rejection allocates nothing");

    /* Reserved pointer slot rejected. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg._reserved_ptrs[PROBE_ZERO] = (void *)&ccfg;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) ==
          LITENPU_ERR_INVALID_ARG &&
          probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                           LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
                           LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED) == PROBE_RESULT_OK,
          "reserved pointer rejected with diag");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "reserved pointer context rejected");

    /* Reserved u64 slot rejected. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg._reserved_u64s[PROBE_ZERO] = PROBE_U64_ONE;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) ==
          LITENPU_ERR_INVALID_ARG &&
          diag.reason == LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
          "reserved u64 rejected with diag");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "reserved u64 context rejected");

    /* Invalid fallback policy enum rejected. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = PROBE_INVALID_POLICY_VALUE;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) ==
          LITENPU_ERR_INVALID_ARG, "invalid fallback policy invalid");
    CHECK(probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_NONE,
                           LITENPU_RUNTIME_DIAG_REASON_INVALID_FALLBACK_POLICY,
                           LITENPU_RUNTIME_SUPPORT_UNSUPPORTED) == PROBE_RESULT_OK,
          "invalid fallback policy diag");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "invalid fallback policy context rejected");

    /* Invalid preferred_core rejected against device core count. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORES_TWO;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) ==
          LITENPU_ERR_INVALID_ARG, "invalid preferred_core invalid");
    CHECK(probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_PREFERRED_CORE_SELECTION,
                           LITENPU_RUNTIME_DIAG_REASON_INVALID_PREFERRED_CORE,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK &&
          diag.detail0 == PROBE_CORES_TWO && diag.detail1 == PROBE_CORES_TWO,
          "invalid preferred_core diag");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "invalid preferred_core context rejected");

    /* Valid explicit core creation works and keeps reserved zero. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ONE;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "valid explicit core context");
    litenpu_context_destroy(ctx);
    ctx = NULL;

    /* Batch flag validator deterministic matrix. */
    CHECK(litenpu_runtime_validate_batch_flags(PROBE_ZERO, &accepted, &diag) == LITENPU_OK &&
          accepted == PROBE_ZERO &&
          probe_check_diag(&diag, LITENPU_OK, LITENPU_RUNTIME_CAP_BATCH_SYNC,
                           LITENPU_RUNTIME_DIAG_REASON_VALID,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK,
          "batch flags zero accepted");
    CHECK(litenpu_runtime_validate_batch_flags(
              LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &accepted, &diag) == LITENPU_OK &&
          accepted == LITENPU_BATCH_FLAG_DMA_COHERENT_IO &&
          diag.capability == LITENPU_RUNTIME_CAP_BATCH_FLAG_DMA_COHERENT_IO,
          "batch DMA flag accepted");
    CHECK(litenpu_runtime_validate_batch_flags(
              LITENPU_BATCH_FLAG_GROUP_WAIT, &accepted, &diag) == LITENPU_OK &&
          accepted == LITENPU_BATCH_FLAG_GROUP_WAIT &&
          diag.capability == LITENPU_RUNTIME_CAP_BATCH_FLAG_GROUP_WAIT,
          "batch GROUP_WAIT flag accepted");
    CHECK(litenpu_runtime_validate_batch_flags(
              LITENPU_BATCH_FLAG_DMA_COHERENT_IO | LITENPU_BATCH_FLAG_GROUP_WAIT,
              &accepted, &diag) == LITENPU_OK &&
          accepted == (LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
                       LITENPU_BATCH_FLAG_GROUP_WAIT),
          "batch DMA+GROUP_WAIT accepted");
    CHECK(litenpu_runtime_validate_batch_flags(
              LITENPU_BATCH_FLAG_SPREAD, &accepted, &diag) ==
          LITENPU_ERR_UNSUPPORTED_OP &&
          accepted == PROBE_ZERO &&
          probe_check_diag(&diag, LITENPU_ERR_UNSUPPORTED_OP,
                           LITENPU_RUNTIME_CAP_BATCH_FLAG_SPREAD,
                           LITENPU_RUNTIME_DIAG_REASON_BATCH_SPREAD_UNSUPPORTED,
                           LITENPU_RUNTIME_SUPPORT_UNSUPPORTED) == PROBE_RESULT_OK,
          "batch SPREAD rejected");
    CHECK(litenpu_runtime_validate_batch_flags(
              LITENPU_BATCH_FLAG_SPREAD | LITENPU_BATCH_FLAG_GROUP_WAIT,
              &accepted, &diag) == LITENPU_ERR_UNSUPPORTED_OP, "batch SPREAD+GROUP rejected");
    CHECK(litenpu_runtime_validate_batch_flags(
              PROBE_BATCH_UNKNOWN_FLAG, &accepted, &diag) == LITENPU_ERR_INVALID_ARG &&
          accepted == PROBE_ZERO &&
          probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_BATCH_UNKNOWN_FLAGS_REJECT,
                           LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_BATCH_FLAG,
                           LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED) == PROBE_RESULT_OK,
          "batch unknown flag rejected");
    CHECK(litenpu_runtime_validate_batch_flags(
              PROBE_BATCH_UNKNOWN_FLAG | LITENPU_BATCH_FLAG_SPREAD,
              &accepted, &diag) == LITENPU_ERR_INVALID_ARG,
          "batch unknown flag precedence over SPREAD");

    /* Context batch execution accepts GROUP_WAIT/DMA and rejects SPREAD/unknown deterministically. */
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create batch context");
    single_out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_a = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_b = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
    CHECK(single_out != NULL && out_a != NULL && out_b != NULL, "alloc batch outputs");
    probe_fill_sentinel(single_out, variants[PROBE_ZERO].out_len);
    CHECK(probe_make_views_for_model(
              model, &in_single, variants[PROBE_ZERO].in,
              &out_single, single_out) == PROBE_RESULT_OK, "single views");
    memset(&single_stats, PROBE_ZERO, sizeof(single_stats));
    CHECK(litenpu_context_run(ctx, &in_single, PROBE_ONE, &out_single, PROBE_ONE,
                              &single_stats) == LITENPU_OK, "single baseline run");
    CHECK(probe_check_output(single_out, variants[PROBE_ZERO].exp,
                             variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
          "single baseline 0-ULP");
    CHECK(single_stats.logical_ops > PROBE_U64_ZERO, "single baseline ops");

    CHECK(probe_make_views_for_model(
              model, &in_a, variants[PROBE_ZERO].in,
              &out_a_v, out_a) == PROBE_RESULT_OK, "batch item A views");
    CHECK(probe_make_views_for_model(
              model, &in_b, variants[PROBE_ONE].in,
              &out_b_v, out_b) == PROBE_RESULT_OK, "batch item B views");
    memset(items, PROBE_ZERO, sizeof(items));
    items[0].inputs = &in_a;
    items[0].num_in = PROBE_ONE;
    items[0].outputs = &out_a_v;
    items[0].num_out = PROBE_ONE;
    items[1].inputs = &in_b;
    items[1].num_in = PROBE_ONE;
    items[1].outputs = &out_b_v;
    items[1].num_out = PROBE_ONE;

    for (i = PROBE_ZERO; i < PROBE_FOUR; ++i) {
        probe_fill_sentinel(out_a, variants[PROBE_ZERO].out_len);
        probe_fill_sentinel(out_b, variants[PROBE_ONE].out_len);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, accepted_flags[i], &stats);
        CHECK(rc == LITENPU_OK, "accepted batch flag run");
        CHECK(probe_check_output(out_a, variants[PROBE_ZERO].exp,
                                 variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK &&
              probe_check_output(out_b, variants[PROBE_ONE].exp,
                                 variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
              "accepted batch 0-ULP");
        CHECK(stats.logical_ops == single_stats.logical_ops * (uint64_t)PROBE_TWO &&
              stats.total_layers == single_stats.total_layers,
              "accepted batch stats aggregate");
        CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
              "accepted batch error clear");
    }

    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        uint32_t spread_bits = (i == PROBE_ZERO)
            ? (uint32_t)LITENPU_BATCH_FLAG_SPREAD
            : ((uint32_t)LITENPU_BATCH_FLAG_SPREAD | (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT);
        uint32_t repeat;
        for (repeat = PROBE_ZERO; repeat < PROBE_TWO; ++repeat) {
            probe_fill_sentinel(out_a, variants[PROBE_ZERO].out_len);
            probe_fill_sentinel(out_b, variants[PROBE_ONE].out_len);
            memset(&stats, PROBE_ZERO, sizeof(stats));
            rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, spread_bits, &stats);
            CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "context SPREAD rejected");
            CHECK(probe_buffer_untouched(out_a, variants[PROBE_ZERO].out_len) ==
                  PROBE_RESULT_OK &&
                  probe_buffer_untouched(out_b, variants[PROBE_ONE].out_len) ==
                  PROBE_RESULT_OK, "SPREAD reject untouched outputs");
            CHECK(strstr(litenpu_context_last_error(ctx), "SPREAD") != NULL,
                  "SPREAD diagnostic message");
        }
    }

    {
        const uint32_t bad_flags[PROBE_TWO] = {
            PROBE_BATCH_UNKNOWN_FLAG,
            PROBE_BATCH_UNKNOWN_FLAG | LITENPU_BATCH_FLAG_SPREAD
        };
        for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
            probe_fill_sentinel(out_a, variants[PROBE_ZERO].out_len);
            probe_fill_sentinel(out_b, variants[PROBE_ONE].out_len);
            rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, bad_flags[i], &stats);
            CHECK(rc == LITENPU_ERR_INVALID_ARG, "context unknown flag rejected");
            CHECK(probe_buffer_untouched(out_a, variants[PROBE_ZERO].out_len) ==
                  PROBE_RESULT_OK &&
                  probe_buffer_untouched(out_b, variants[PROBE_ONE].out_len) ==
                  PROBE_RESULT_OK, "unknown flag reject untouched outputs");
            CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
                  "unknown flag diagnostic message");
        }
    }

    /* Context remains usable after deterministic rejections. */
    probe_fill_sentinel(single_out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_run(ctx, &in_single, PROBE_ONE, &out_single, PROBE_ONE,
                              &stats) == LITENPU_OK, "context usable after flag rejects");
    CHECK(probe_check_output(single_out, variants[PROBE_ZERO].exp,
                             variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
          "post-reject run 0-ULP");
    CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "post-reject success clears last_error");

    free(single_out);
    free(out_a);
    free(out_b);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_INPUT_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 3: Multi-Context Concurrency + Same-Context BUSY ------------------------------------ */

typedef struct {
    litenpu_context_t    *ctx;
    const litenpu_model_t *model;
    probe_variant_t      *variants;
    uint32_t              variant_count;
    uint32_t              variant_offset;
    uint8_t              *out_buf;
    size_t                out_len;
    pthread_barrier_t    *barrier;
    uint32_t              rounds;
    int                   rc;
    uint32_t              mismatches;
    uint32_t              rounds_ok;
} probe_worker_t;

static void *probe_worker_main(void *arg)
{
    probe_worker_t *w = (probe_worker_t *)arg;
    uint32_t r;

    w->rc = LITENPU_OK;
    w->mismatches = PROBE_ZERO;
    w->rounds_ok = PROBE_ZERO;
    for (r = PROBE_ZERO; r < w->rounds; ++r) {
        uint32_t vi = (w->variant_offset + r) % w->variant_count;
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        int rc;

        (void)pthread_barrier_wait(w->barrier);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        probe_fill_sentinel(w->out_buf, w->out_len);
        if (probe_make_views_for_model(w->model, &in_v, w->variants[vi].in,
                                       &out_v, w->out_buf) != PROBE_RESULT_OK) {
            w->rc = LITENPU_ERR_INVALID_ARG;
            return NULL;
        }
        rc = litenpu_context_run(w->ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        if (rc != LITENPU_OK) {
            w->rc = rc;
            return NULL;
        }
        if (probe_check_output(w->out_buf, w->variants[vi].exp,
                               w->variants[vi].out_len) != PROBE_RESULT_OK) {
            w->mismatches += PROBE_ONE;
        }
        if (stats.logical_ops == PROBE_U64_ZERO) {
            w->mismatches += PROBE_ONE;
        }
        w->rounds_ok += PROBE_ONE;
    }
    return NULL;
}

static int test_multicontext(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_now;
    litenpu_device_stats_t stats_before;
    litenpu_device_stats_t stats_after;
    probe_model_bo_snap_t model_snap;
    probe_variant_t variants[PROBE_INPUT_VARIANTS];
    litenpu_context_t *ctxs[PROBE_CTX_COUNT];
    uint8_t *out_bufs[PROBE_CTX_COUNT];
    probe_worker_t workers[PROBE_CTX_COUNT];
    pthread_t threads[PROBE_CTX_COUNT];
    pthread_barrier_t barrier;
    uint64_t ws_delta = PROBE_U64_ZERO;
    uint32_t i;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    memset(ctxs, PROBE_ZERO, sizeof(ctxs));
    memset(out_bufs, PROBE_ZERO, sizeof(out_bufs));
    memset(workers, PROBE_ZERO, sizeof(workers));
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open multicontext mock device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "multicontext info base");
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_PURE, &model) == LITENPU_OK &&
          model != NULL, "load multicontext model");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "multicontext info model");
    CHECK(probe_snapshot_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "snapshot shared model BOs");
    CHECK(probe_load_variants(fixdir, PROBE_FIX_PURE, variants, PROBE_INPUT_VARIANTS) ==
          PROBE_RESULT_OK, "load multicontext variants");

    for (i = PROBE_ZERO; i < PROBE_CTX_COUNT; ++i) {
        litenpu_context_cfg_t ccfg;
        litenpu_device_info_t before;
        litenpu_device_info_t after;
        litenpu_get_device_info(dev, &before);
        litenpu_context_cfg_init_default(&ccfg);
        ccfg.preferred_core = (i % PROBE_TWO);
        rc = litenpu_model_create_context(model, &ccfg, &ctxs[i]);
        CHECK(rc == LITENPU_OK && ctxs[i] != NULL, "create multicontext");
        CHECK(litenpu_get_device_info(dev, &after) == LITENPU_OK, "multicontext info after");
        {
            uint64_t delta = before.mem_free_bytes - after.mem_free_bytes;
            if (i == PROBE_ZERO) {
                ws_delta = delta;
                CHECK(ws_delta > PROBE_U64_ZERO, "context workspace charge positive");
            }
            CHECK(delta == ws_delta, "context workspace charge isolated/equal");
        }
        out_bufs[i] = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
        CHECK(out_bufs[i] != NULL, "alloc worker output");
    }
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK, "multicontext info all");
    CHECK(info_model.mem_free_bytes - info_now.mem_free_bytes ==
          ws_delta * (uint64_t)PROBE_CTX_COUNT, "all contexts workspace charge exact");
    CHECK(probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "shared model BOs unchanged after context creation");
    CHECK(litenpu_get_device_stats(dev, &stats_before) == LITENPU_OK, "stats before concurrency");

    CHECK(pthread_barrier_init(&barrier, NULL, PROBE_CTX_COUNT) == 0, "barrier init");
    for (i = PROBE_ZERO; i < PROBE_CTX_COUNT; ++i) {
        workers[i].ctx = ctxs[i];
        workers[i].model = model;
        workers[i].variants = variants;
        workers[i].variant_count = PROBE_INPUT_VARIANTS;
        workers[i].variant_offset = i % PROBE_INPUT_VARIANTS;
        workers[i].out_buf = out_bufs[i];
        workers[i].out_len = variants[PROBE_ZERO].out_len;
        workers[i].barrier = &barrier;
        workers[i].rounds = PROBE_CONCURRENT_ROUNDS;
        CHECK(pthread_create(&threads[i], NULL, probe_worker_main, &workers[i]) == 0,
              "create worker thread");
    }
    for (i = PROBE_ZERO; i < PROBE_CTX_COUNT; ++i) {
        CHECK(pthread_join(threads[i], NULL) == 0, "join worker thread");
        CHECK(workers[i].rc == LITENPU_OK && workers[i].mismatches == PROBE_ZERO &&
              workers[i].rounds_ok == PROBE_CONCURRENT_ROUNDS,
              "concurrent context worker 0-ULP every round");
        CHECK(strlen(litenpu_context_last_error(ctxs[i])) == (size_t)PROBE_ZERO,
              "worker context last_error clear");
    }
    (void)pthread_barrier_destroy(&barrier);
    CHECK(probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "shared model BOs unchanged after concurrent runs");
    CHECK(litenpu_get_device_stats(dev, &stats_after) == LITENPU_OK,
          "stats after concurrency");
    CHECK(stats_after.per_core_completed[PROBE_CORE_ZERO] >
          stats_before.per_core_completed[PROBE_CORE_ZERO] &&
          stats_after.per_core_completed[PROBE_CORE_ONE] >
          stats_before.per_core_completed[PROBE_CORE_ONE],
          "both cores executed pinned contexts");

    /* Same-context overlapping submissions BUSY deterministically. */
    {
        litenpu_context_t *ctx = ctxs[PROBE_ZERO];
        uint8_t *out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
        uint8_t *out_batch = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_tensor_view_t batch_in_v;
        litenpu_tensor_view_t batch_out_v;
        litenpu_batch_item_t batch_item;
        litenpu_async_handle_t h;
        litenpu_async_handle_t h2;
        litenpu_run_stats_t stats;

        CHECK(out != NULL && out_batch != NULL, "alloc busy outputs");
        CHECK(probe_make_views_for_model(
                  model, &in_v, variants[PROBE_ZERO].in, &out_v, out) == PROBE_RESULT_OK,
              "busy views");
        CHECK(probe_make_views_for_model(
                  model, &batch_in_v, variants[PROBE_ONE].in,
                  &batch_out_v, out_batch) == PROBE_RESULT_OK, "busy batch views");
        memset(&batch_item, PROBE_ZERO, sizeof(batch_item));
        batch_item.inputs = &batch_in_v;
        batch_item.num_in = PROBE_ONE;
        batch_item.outputs = &batch_out_v;
        batch_item.num_out = PROBE_ONE;

        probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
        memset(&h, PROBE_ZERO, sizeof(h));
        CHECK(litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) ==
              LITENPU_OK && h.handle_id != PROBE_U64_ZERO, "async submit holds context");

        probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        CHECK(rc == LITENPU_ERR_BUSY, "same-context run BUSY");
        CHECK(probe_buffer_untouched(out, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
              "BUSY run touched no output");
        memset(&h2, (int)PROBE_HANDLE_SENTINEL, sizeof(h2));
        rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h2);
        CHECK(rc == LITENPU_ERR_BUSY && probe_handle_is_zero(&h2) == PROBE_RESULT_OK,
              "same-context async BUSY zeroed handle");
        probe_fill_sentinel(out_batch, variants[PROBE_ONE].out_len);
        rc = litenpu_context_run_batch(
            ctx, &batch_item, PROBE_ONE, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
        CHECK(rc == LITENPU_ERR_BUSY, "same-context batch BUSY");
        CHECK(probe_buffer_untouched(out_batch, variants[PROBE_ONE].out_len) ==
              PROBE_RESULT_OK, "BUSY batch touched no output");

        probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_context_wait(ctx, h, PROBE_WAIT_TIMEOUT_MS, &stats);
        CHECK(rc == LITENPU_OK, "held async wait OK");
        CHECK(probe_check_output(out, variants[PROBE_ZERO].exp,
                                 variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
              "held async 0-ULP");
        CHECK(stats.logical_ops > PROBE_U64_ZERO, "held async stats");
        CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
              "wait clears error after busy");
        probe_fill_sentinel(out, variants[PROBE_ONE].out_len);
        CHECK(probe_make_views_for_model(
                  model, &in_v, variants[PROBE_ONE].in, &out_v, out) == PROBE_RESULT_OK,
              "post-busy views");
        CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) ==
              LITENPU_OK, "context usable after busy");
        CHECK(probe_check_output(out, variants[PROBE_ONE].exp,
                                 variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
              "post-busy 0-ULP");
        free(out);
        free(out_batch);
    }

    for (i = PROBE_ZERO; i < PROBE_CTX_COUNT; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
        free(out_bufs[i]);
        out_bufs[i] = NULL;
    }
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK, "info after ctx destroy");
    CHECK(info_now.mem_free_bytes == info_model.mem_free_bytes,
          "context destroy releases workspace");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK, "info after model destroy");
    CHECK(info_now.mem_free_bytes == info_base.mem_free_bytes,
          "model destroy releases shared BOs");
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_INPUT_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 4: Multi-Core Placement / preferred_core / CORE_ANY / On-Chip Affinity ------------- */

static int test_multicore(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_runtime_diag_t diag;
    litenpu_device_stats_t before;
    litenpu_device_stats_t after;
    probe_variant_t variant;
    uint8_t *out = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;

    memset(&variant, PROBE_ZERO, sizeof(variant));
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open multicore mock device");
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_PURE, &model) == LITENPU_OK &&
          model != NULL, "load multicore model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt) &&
          litenpu_rt_model_get_core_id(rt) == PROBE_CORE_ZERO,
          "CORE_ANY model load selects deterministic core 0");
    CHECK(probe_load_variant(fixdir, PROBE_FIX_PURE, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load multicore variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc multicore out");
    CHECK(probe_make_views_for_model(
              model, &in_v, variant.in, &out_v, out) == PROBE_RESULT_OK, "multicore views");

    /* Explicit preferred_core=1 selects core 1 for the workspace/execution. */
    CHECK(litenpu_get_device_stats(dev, &before) == LITENPU_OK, "stats before core1");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ONE;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create preferred core1 ctx");
    probe_fill_sentinel(out, variant.out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "run preferred core1");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "preferred core1 0-ULP");
    CHECK(litenpu_get_device_stats(dev, &after) == LITENPU_OK, "stats after core1");
    CHECK(after.per_core_completed[PROBE_CORE_ONE] ==
          before.per_core_completed[PROBE_CORE_ONE] + PROBE_ONE &&
          after.per_core_completed[PROBE_CORE_ZERO] ==
          before.per_core_completed[PROBE_CORE_ZERO],
          "preferred core1 completion placement");
    litenpu_context_destroy(ctx);
    ctx = NULL;

    /* CORE_ANY context inherits model-selected core 0 (no per-run migration). */
    CHECK(litenpu_get_device_stats(dev, &before) == LITENPU_OK, "stats before core_any");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = LITENPU_CORE_ANY;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create CORE_ANY ctx");
    probe_fill_sentinel(out, variant.out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "run CORE_ANY ctx");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "CORE_ANY 0-ULP");
    CHECK(litenpu_get_device_stats(dev, &after) == LITENPU_OK, "stats after core_any");
    CHECK(after.per_core_completed[PROBE_CORE_ZERO] ==
          before.per_core_completed[PROBE_CORE_ZERO] + PROBE_ONE &&
          after.per_core_completed[PROBE_CORE_ONE] ==
          before.per_core_completed[PROBE_CORE_ONE],
          "CORE_ANY inherits model core0");
    litenpu_context_destroy(ctx);
    ctx = NULL;

    /* Invalid preferred_core rejected deterministically. */
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORES_TWO;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_TWO, &diag) ==
          LITENPU_ERR_INVALID_ARG &&
          diag.reason == LITENPU_RUNTIME_DIAG_REASON_INVALID_PREFERRED_CORE,
          "invalid preferred_core validation");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "invalid preferred_core rejected");

    free(out);
    out = NULL;
    probe_free_variant(&variant);
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;

    /* On-chip fixture requires the on-chip geometry/capacity and binds to selected core. */
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, 0) == LITENPU_OK &&
          dev != NULL, "open onchip mock device");
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_ONCHIP, &model) == LITENPU_OK &&
          model != NULL, "load onchip model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt) &&
          litenpu_rt_model_get_onchip_required_bytes(rt) > PROBE_U64_ZERO &&
          litenpu_rt_model_get_onchip_required_bytes(rt) <= PROBE_ONCHIP_BYTES,
          "onchip model requirement recorded");
    CHECK(probe_load_variant(fixdir, PROBE_FIX_ONCHIP, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load onchip variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc onchip out");
    CHECK(probe_make_views_for_model(
              model, &in_v, variant.in, &out_v, out) == PROBE_RESULT_OK, "onchip views");
    CHECK(litenpu_get_device_stats(dev, &before) == LITENPU_OK, "onchip stats before");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ONE;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "onchip context preferred core1");
    probe_fill_sentinel(out, variant.out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "onchip run core1");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "onchip 0-ULP");
    CHECK(litenpu_get_device_stats(dev, &after) == LITENPU_OK, "onchip stats after");
    CHECK(after.per_core_completed[PROBE_CORE_ONE] ==
          before.per_core_completed[PROBE_CORE_ONE] + PROBE_ONE &&
          after.per_core_completed[PROBE_CORE_ZERO] ==
          before.per_core_completed[PROBE_CORE_ZERO],
          "onchip affinity core1 completion");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    free(out);
    out = NULL;
    probe_free_variant(&variant);
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;

    /* Zero-onchip device rejects an onchip-requiring package deterministically. */
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open zero-onchip mock device");
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_ONCHIP, &model) ==
          LITENPU_ERR_HW_CAPS_MISMATCH && model == NULL,
          "onchip package rejected on zero-onchip device");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Test Mode 5: Host CPU Fallback Policy Gating -------------------------------------------------- */

static int probe_run_policy_ok(
    const litenpu_model_t *model,
    int                    policy,
    probe_variant_t       *variant,
    uint8_t               *out_buf,
    litenpu_run_stats_t   *stats_out)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    int rc;

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = policy;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    if (rc != LITENPU_OK || ctx == NULL) {
        fprintf(stderr, "policy ctx create rc=%d\n", rc);
        return PROBE_RESULT_FAIL;
    }
    probe_fill_sentinel(out_buf, variant->out_len);
    if (probe_make_views_for_model(model, &in_v, variant->in, &out_v, out_buf) !=
        PROBE_RESULT_OK) {
        litenpu_context_destroy(ctx);
        return PROBE_RESULT_FAIL;
    }
    memset(stats_out, PROBE_ZERO, sizeof(*stats_out));
    rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, stats_out);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "policy %d ctx run rc=%d err=%s\n",
                policy, rc, litenpu_context_last_error(ctx));
        litenpu_context_destroy(ctx);
        return PROBE_RESULT_FAIL;
    }
    if (probe_check_output(out_buf, variant->exp, variant->out_len) != PROBE_RESULT_OK) {
        fprintf(stderr, "policy %d output mismatch\n", policy);
        litenpu_context_destroy(ctx);
        return PROBE_RESULT_FAIL;
    }
    litenpu_context_destroy(ctx);
    return PROBE_RESULT_OK;
}

static int test_fallback(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_runtime_diag_t diag;
    litenpu_exec_plan_info_t info;
    probe_variant_t variant;
    uint8_t *out = NULL;
    litenpu_run_stats_t stats;
    int rc;

    memset(&variant, PROBE_ZERO, sizeof(variant));
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_ONE, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open fallback mock device");

    /* Pure HW fixture: AUTO/FORCE/DISABLED all admissible and 0-ULP. */
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_PURE, &model) == LITENPU_OK &&
          model != NULL, "load pure fallback model");
    CHECK(probe_inspect_plan(model, &info) == PROBE_RESULT_OK, "inspect pure plan");
    CHECK(info.hw_layers > PROBE_ZERO && info.cpu_fallback_layers == PROBE_ZERO &&
          info.layout_layers == PROBE_ZERO && info.pure_hw_single_seg &&
          info.hw_segments == PROBE_ONE, "pure plan classification");
    CHECK(litenpu_runtime_validate_fallback_policy(
              (int)LITENPU_FALLBACK_AUTO_CPU, &info, &diag) == LITENPU_OK &&
          probe_check_diag(&diag, LITENPU_OK,
                           LITENPU_RUNTIME_CAP_FALLBACK_AUTO_CPU,
                           LITENPU_RUNTIME_DIAG_REASON_VALID,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK,
          "AUTO policy validation");
    CHECK(litenpu_runtime_validate_fallback_policy(
              (int)LITENPU_FALLBACK_DISABLED, &info, &diag) == LITENPU_OK,
          "DISABLED admissible on pure plan");
    CHECK(litenpu_runtime_validate_fallback_policy(
              (int)LITENPU_FALLBACK_FORCE_CPU, &info, &diag) == LITENPU_OK &&
          probe_check_diag(&diag, LITENPU_OK,
                           LITENPU_RUNTIME_CAP_FALLBACK_FORCE_CPU,
                           LITENPU_RUNTIME_DIAG_REASON_VALID,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS) ==
          PROBE_RESULT_OK, "FORCE policy validation");
    CHECK(litenpu_runtime_validate_fallback_policy(
              PROBE_INVALID_POLICY_VALUE, NULL, &diag) == LITENPU_ERR_INVALID_ARG &&
          probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_NONE,
                           LITENPU_RUNTIME_DIAG_REASON_INVALID_FALLBACK_POLICY,
                           LITENPU_RUNTIME_SUPPORT_UNSUPPORTED) == PROBE_RESULT_OK,
          "invalid policy validation");

    CHECK(probe_load_variant(fixdir, PROBE_FIX_PURE, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load pure fallback variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc fallback out");
    CHECK(probe_run_policy_ok(model, (int)LITENPU_FALLBACK_AUTO_CPU,
                              &variant, out, &stats) == PROBE_RESULT_OK &&
          stats.hw_cycles > PROBE_U64_ZERO && stats.logical_ops > PROBE_U64_ZERO,
          "pure AUTO 0-ULP hw cycles");
    CHECK(probe_run_policy_ok(model, (int)LITENPU_FALLBACK_FORCE_CPU,
                              &variant, out, &stats) == PROBE_RESULT_OK &&
          stats.hw_cycles == PROBE_U64_ZERO && stats.logical_ops > PROBE_U64_ZERO,
          "pure FORCE_CPU 0-ULP no hw cycles");
    CHECK(probe_run_policy_ok(model, (int)LITENPU_FALLBACK_DISABLED,
                              &variant, out, &stats) == PROBE_RESULT_OK &&
          stats.logical_ops > PROBE_U64_ZERO, "pure DISABLED 0-ULP");
    free(out);
    out = NULL;
    probe_free_variant(&variant);
    litenpu_model_destroy(model);
    model = NULL;

    /* Hybrid fixture with genuine COMPUTE_CPU operator steps. */
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_HYBRID, &model) == LITENPU_OK &&
          model != NULL, "load hybrid fallback model");
    CHECK(probe_inspect_plan(model, &info) == PROBE_RESULT_OK, "inspect hybrid plan");
    CHECK(info.hw_layers > PROBE_ZERO && info.cpu_fallback_layers > PROBE_ZERO &&
          info.layout_layers == PROBE_ZERO && !info.pure_hw_single_seg,
          "hybrid plan has genuine CPU fallback");
    CHECK(litenpu_runtime_validate_fallback_policy(
              (int)LITENPU_FALLBACK_DISABLED, &info, &diag) ==
          LITENPU_ERR_HW_CAPS_MISMATCH &&
          probe_check_diag(&diag, LITENPU_ERR_HW_CAPS_MISMATCH,
                           LITENPU_RUNTIME_CAP_FALLBACK_DISABLED_CPU_OPERATOR_REJECT,
                           LITENPU_RUNTIME_DIAG_REASON_CPU_FALLBACK_DISABLED,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK &&
          diag.detail0 == info.hw_layers &&
          diag.detail1 == info.cpu_fallback_layers,
          "hybrid DISABLED diagnostic");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    CHECK(rc == LITENPU_ERR_HW_CAPS_MISMATCH && ctx == NULL,
          "hybrid DISABLED context rejected");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) ==
          LITENPU_ERR_HW_CAPS_MISMATCH && ctx == NULL,
          "hybrid DISABLED rejection stable");
    CHECK(probe_load_variant(fixdir, PROBE_FIX_HYBRID, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load hybrid variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc hybrid out");
    CHECK(probe_run_policy_ok(model, (int)LITENPU_FALLBACK_AUTO_CPU,
                              &variant, out, &stats) == PROBE_RESULT_OK &&
          stats.logical_ops > PROBE_U64_ZERO &&
          stats.cpu_fallback_layers == info.cpu_fallback_layers &&
          stats.hw_cycles > PROBE_U64_ZERO,
          "hybrid AUTO 0-ULP stats");
    CHECK(probe_run_policy_ok(model, (int)LITENPU_FALLBACK_FORCE_CPU,
                              &variant, out, &stats) == PROBE_RESULT_OK &&
          stats.logical_ops > PROBE_U64_ZERO && stats.hw_cycles == PROBE_U64_ZERO,
          "hybrid FORCE_CPU 0-ULP no hw cycles");
    free(out);
    out = NULL;
    probe_free_variant(&variant);
    litenpu_model_destroy(model);
    model = NULL;

    /* Layout-only fixture (COMPUTE_HW + COPY_STRIDED, zero genuine CPU operator layers). */
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_LAYOUT, &model) == LITENPU_OK &&
          model != NULL, "load layout-only fallback model");
    CHECK(probe_inspect_plan(model, &info) == PROBE_RESULT_OK, "inspect layout plan");
    CHECK(info.hw_layers > PROBE_ZERO && info.cpu_fallback_layers == PROBE_ZERO &&
          info.layout_layers > PROBE_ZERO && !info.pure_hw_single_seg,
          "layout-only plan classification");
    CHECK(litenpu_runtime_validate_fallback_policy(
              (int)LITENPU_FALLBACK_DISABLED, &info, &diag) == LITENPU_OK &&
          probe_check_diag(&diag, LITENPU_OK,
                           LITENPU_RUNTIME_CAP_FALLBACK_LAYOUT_ONLY_STEPS_ALLOWED,
                           LITENPU_RUNTIME_DIAG_REASON_LAYOUT_ONLY_ALLOWED,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK &&
          diag.detail2 == info.layout_layers,
          "layout-only DISABLED allowed diagnostic");
    CHECK(probe_load_variant(fixdir, PROBE_FIX_LAYOUT, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load layout variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc layout out");
    CHECK(probe_run_policy_ok(model, (int)LITENPU_FALLBACK_DISABLED,
                              &variant, out, &stats) == PROBE_RESULT_OK &&
          stats.cpu_fallback_layers == PROBE_ZERO &&
          stats.hw_cycles > PROBE_U64_ZERO && stats.logical_ops > PROBE_U64_ZERO,
          "layout-only DISABLED 0-ULP stats");
    free(out);
    probe_free_variant(&variant);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Test Mode 6: Async Pure Fast Path vs Hybrid Synchronized Fallback ----------------------------- */

static int test_async_hybrid(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_runtime_diag_t diag;
    litenpu_runtime_capability_t cap;
    litenpu_exec_plan_info_t info;
    probe_variant_t variant;
    uint8_t *out = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_async_handle_t handle;
    litenpu_async_handle_t handle2;
    litenpu_run_stats_t baseline;
    litenpu_run_stats_t stats;
    uint32_t spins = PROBE_ZERO;
    int rc;

    memset(&variant, PROBE_ZERO, sizeof(variant));
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_ONE, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open async hybrid mock device");

    /* Pure-HW single-segment plan -> hardware scheduler-fenced async path. */
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_PURE, &model) == LITENPU_OK &&
          model != NULL, "load pure async model");
    CHECK(probe_inspect_plan(model, &info) == PROBE_RESULT_OK && info.pure_hw_single_seg,
          "pure async plan classification");
    CHECK(litenpu_runtime_diagnose_plan(&info, (int)LITENPU_FALLBACK_AUTO_CPU, &diag) ==
          LITENPU_OK, "pure async diagnose OK");
    CHECK(probe_check_diag(&diag, LITENPU_OK,
                           LITENPU_RUNTIME_CAP_ASYNC_PURE_HW_SINGLE_SEG,
                           LITENPU_RUNTIME_DIAG_REASON_ASYNC_PURE_HW,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK,
          "pure async diagnostic");
    CHECK(litenpu_runtime_capability_get(
              LITENPU_RUNTIME_CAP_ASYNC_PURE_HW_SINGLE_SEG, &cap) == LITENPU_OK &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC) != PROBE_ZERO &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_SERIAL_RING_EXECUTION) != PROBE_ZERO &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM) != PROBE_ZERO,
          "pure async matrix flags match diagnostic");
    CHECK(probe_load_variant(fixdir, PROBE_FIX_PURE, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load pure async variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc pure async out");
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create pure async ctx");
    CHECK(probe_make_views_for_model(
              model, &in_v, variant.in, &out_v, out) == PROBE_RESULT_OK, "pure async views");
    probe_fill_sentinel(out, variant.out_len);
    memset(&handle, PROBE_ZERO, sizeof(handle));
    rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &handle);
    CHECK(rc == LITENPU_OK && handle.handle_id != PROBE_U64_ZERO, "pure async submit");
    rc = probe_context_poll_done(ctx, handle, &spins);
    CHECK(rc == LITENPU_POLL_DONE && spins < PROBE_POLL_SPIN_LIMIT, "pure async poll DONE");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_wait(ctx, handle, PROBE_WAIT_TIMEOUT_MS, &stats) == LITENPU_OK,
          "pure async wait OK");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK &&
          stats.logical_ops > PROBE_U64_ZERO &&
          strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "pure async 0-ULP stats clear");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    free(out);
    out = NULL;
    probe_free_variant(&variant);
    litenpu_model_destroy(model);
    model = NULL;

    /* Hybrid/multi-step plan -> documented synchronized async fallback (no fake async/overlap). */
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_HYBRID, &model) == LITENPU_OK &&
          model != NULL, "load hybrid async model");
    CHECK(probe_inspect_plan(model, &info) == PROBE_RESULT_OK &&
          !info.pure_hw_single_seg && info.cpu_fallback_layers > PROBE_ZERO,
          "hybrid async plan classification");
    CHECK(litenpu_runtime_diagnose_plan(&info, (int)LITENPU_FALLBACK_AUTO_CPU, &diag) ==
          LITENPU_OK, "hybrid async diagnose OK");
    CHECK(probe_check_diag(&diag, LITENPU_OK,
                           LITENPU_RUNTIME_CAP_ASYNC_MULTI_STEP_HYBRID_SYNC_FALLBACK,
                           LITENPU_RUNTIME_DIAG_REASON_ASYNC_SYNC_FALLBACK,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED_WITH_LIMITATIONS) ==
          PROBE_RESULT_OK, "hybrid async fallback diagnostic");
    CHECK(diag.detail0 == info.hw_layers &&
          diag.detail1 == info.cpu_fallback_layers &&
          diag.detail2 == info.layout_layers,
          "hybrid async diagnostic details match plan");
    CHECK(litenpu_runtime_capability_get(
              LITENPU_RUNTIME_CAP_ASYNC_MULTI_STEP_HYBRID_SYNC_FALLBACK, &cap) == LITENPU_OK &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_SYNCHRONIZED_FALLBACK) != PROBE_ZERO &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_NO_PARALLEL_OVERLAP_CLAIM) != PROBE_ZERO &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_SCHEDULER_FENCE_ASYNC) == PROBE_ZERO,
          "hybrid async matrix flags");
    CHECK(probe_load_variant(fixdir, PROBE_FIX_HYBRID, PROBE_ZERO, &variant) ==
          PROBE_RESULT_OK, "load hybrid async variant");
    out = probe_alloc_out_buf(variant.out_len);
    CHECK(out != NULL, "alloc hybrid async out");
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create hybrid async ctx");
    CHECK(probe_make_views_for_model(
              model, &in_v, variant.in, &out_v, out) == PROBE_RESULT_OK, "hybrid async views");
    probe_fill_sentinel(out, variant.out_len);
    memset(&baseline, PROBE_ZERO, sizeof(baseline));
    CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &baseline) == LITENPU_OK,
          "hybrid sync baseline");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "hybrid sync baseline 0-ULP");

    probe_fill_sentinel(out, variant.out_len);
    memset(&handle, PROBE_ZERO, sizeof(handle));
    rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &handle);
    CHECK(rc == LITENPU_OK && handle.handle_id != PROBE_U64_ZERO, "hybrid async submit");
    /* Synchronized fallback completed synchronously before run_async returned. */
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "hybrid async output complete at submit (sync fallback)");
    CHECK(litenpu_context_poll(ctx, handle) == LITENPU_POLL_DONE,
          "hybrid async poll immediately DONE");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_wait(ctx, handle, PROBE_WAIT_TIMEOUT_MS, &stats) == LITENPU_OK,
          "hybrid async wait OK");
    CHECK(stats.logical_ops == baseline.logical_ops &&
          strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "hybrid async stats match sync baseline");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "hybrid async 0-ULP");

    /* Synchronized fallback is already completed: cancel reports JOB_NOT_FOUND, not pending cancel. */
    probe_fill_sentinel(out, variant.out_len);
    memset(&handle2, PROBE_ZERO, sizeof(handle2));
    rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &handle2);
    CHECK(rc == LITENPU_OK && handle2.handle_id != PROBE_U64_ZERO, "hybrid async second submit");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "hybrid second sync fallback complete");
    CHECK(litenpu_context_cancel(ctx, handle2) == LITENPU_ERR_JOB_NOT_FOUND,
          "hybrid sync fallback cancel reports already completed");
    CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "hybrid cancel sets diagnostic error");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    CHECK(litenpu_context_wait(ctx, handle2, PROBE_WAIT_TIMEOUT_MS, &stats) == LITENPU_OK &&
          stats.logical_ops == baseline.logical_ops,
          "hybrid second wait consumes handle");
    CHECK(probe_check_output(out, variant.exp, variant.out_len) == PROBE_RESULT_OK,
          "hybrid second 0-ULP");
    CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "hybrid wait clears error");

    free(out);
    probe_free_variant(&variant);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Test Mode 7: External Feeder Explicitly Unsupported / No Silent No-Op ------------------------- */

static int test_feeder(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_runtime_diag_t diag;
    litenpu_runtime_capability_t cap;
    int rc;

    CHECK(litenpu_runtime_capability_get(
              LITENPU_RUNTIME_CAP_EXTERNAL_FEEDER_STREAMING, &cap) == LITENPU_OK &&
          cap.support == LITENPU_RUNTIME_SUPPORT_UNSUPPORTED &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_DETERMINISTIC_REJECT) != PROBE_ZERO &&
          (cap.flags & LITENPU_RUNTIME_CAP_FLAG_NO_SILENT_NOOP) != PROBE_ZERO &&
          cap.diagnostic_code == LITENPU_ERR_UNSUPPORTED_OP,
          "external feeder matrix entry unsupported");

    CHECK(litenpu_runtime_feature_request_check(
              LITENPU_RUNTIME_FEATURE_REQUEST_NONE, &diag) == LITENPU_OK &&
          probe_check_diag(&diag, LITENPU_OK, LITENPU_RUNTIME_CAP_NONE,
                           LITENPU_RUNTIME_DIAG_REASON_VALID,
                           LITENPU_RUNTIME_SUPPORT_SUPPORTED) == PROBE_RESULT_OK,
          "no feature request valid");

    rc = litenpu_runtime_feature_request_check(
        LITENPU_RUNTIME_FEATURE_REQUEST_EXTERNAL_FEEDER_STREAMING, &diag);
    CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "external feeder request rejected");
    CHECK(probe_check_diag(&diag, LITENPU_ERR_UNSUPPORTED_OP,
                           LITENPU_RUNTIME_CAP_EXTERNAL_FEEDER_STREAMING,
                           LITENPU_RUNTIME_DIAG_REASON_EXTERNAL_FEEDER_UNSUPPORTED,
                           LITENPU_RUNTIME_SUPPORT_UNSUPPORTED) == PROBE_RESULT_OK,
          "external feeder diagnostic structured");
    CHECK(strstr(diag.message, "feeder") != NULL &&
          strstr(diag.message, "unsupported") != NULL &&
          strstr(diag.message, "silent no-op") != NULL,
          "external feeder diagnostic message truthful");

    rc = litenpu_runtime_feature_request_check(
        (litenpu_runtime_feature_request_t)PROBE_INVALID_FEATURE_REQ, &diag);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "unknown feature request rejected");
    CHECK(probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_NONE,
                           LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_FEATURE_REQUEST,
                           LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED) == PROBE_RESULT_OK,
          "unknown feature request diagnostic");

    /* Reserved context config paths (potential unmapped extension requests) reject, never ignore. */
    CHECK(probe_open_mock_dev(&dev, PROBE_CORES_ONE, PROBE_ONCHIP_ZERO_KB, 1) == LITENPU_OK &&
          dev != NULL, "open feeder mock device");
    CHECK(probe_load_model_fixture(dev, fixdir, PROBE_FIX_PURE, &model) == LITENPU_OK &&
          model != NULL, "load feeder model");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg._reserved_u32 = PROBE_ONE;
    CHECK(litenpu_runtime_validate_context_cfg(&ccfg, PROBE_CORES_ONE, &diag) ==
          LITENPU_ERR_INVALID_ARG &&
          probe_check_diag(&diag, LITENPU_ERR_INVALID_ARG,
                           LITENPU_RUNTIME_CAP_RESERVED_CONFIG_REJECT,
                           LITENPU_RUNTIME_DIAG_REASON_RESERVED_CONTEXT_CFG,
                           LITENPU_RUNTIME_SUPPORT_RESERVED_REJECTED) == PROBE_RESULT_OK,
          "reserved request diagnostic");
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "reserved request rejected by context API");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg._reserved_ptrs[PROBE_ZERO] = (void *)&ccfg;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "reserved pointer request rejected by context API");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg._reserved_u64s[PROBE_ZERO] = PROBE_U64_ONE;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_ERR_INVALID_ARG &&
          ctx == NULL, "reserved u64 request rejected by context API");
    /* Unknown/reserved batch flag bits are likewise rejected, not ignored. */
    CHECK(litenpu_runtime_validate_batch_flags(
              PROBE_BATCH_UNKNOWN_FLAG, NULL, &diag) == LITENPU_ERR_INVALID_ARG &&
          diag.reason == LITENPU_RUNTIME_DIAG_REASON_UNKNOWN_BATCH_FLAG,
          "reserved batch flag rejected by validator");

    litenpu_model_destroy(model);
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Main Dispatch -------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    const char *mode;
    const char *fixdir;

    if (argc != PROBE_ARG_COUNT) {
        fprintf(stderr, "usage: %s <mode> <fixture-dir>\n", argv[0]);
        return PROBE_RESULT_FAIL;
    }
    mode = argv[1];
    fixdir = argv[2];
    if (strcmp(mode, "matrix") == 0) {
        if (test_matrix() != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "cfg_flags") == 0) {
        if (test_cfg_flags(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "multicontext") == 0) {
        if (test_multicontext(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "multicore") == 0) {
        if (test_multicore(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "fallback") == 0) {
        if (test_fallback(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "async_hybrid") == 0) {
        if (test_async_hybrid(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "feeder") == 0) {
        if (test_feeder(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else {
        fprintf(stderr, "Unknown probe mode: %s\n", mode);
        return PROBE_RESULT_FAIL;
    }
    printf("PASS %s\n", mode);
    return PROBE_RESULT_OK;
}
"""
