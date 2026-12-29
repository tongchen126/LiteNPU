#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2A WP D2A.2 + L1.4b tests: `STATE_INOUT` v0 runtime admission,
non-overlapping ping-pong direct-IO, exact per-subview range sync, and
16-step bit-exact C runtime verification.

Compiles real pure-HW stateful ONNX models via L1.3 (`state_inout=("state_in",
"state_out"), strict_hw=True`), generates 16-step ping-pong golden trajectories
with `GoldenTileEmulator`, builds a standalone C99 test harness against the
real `driver/common/` runtime and `backend_mock.c` (sources resolved from
canonical `driver/sources.mk`, `-std=c99 -Wall -Wextra -Werror`, under
`${LITENPU_BUILD_DIR:-build}/stage2a_builds/test_d2a_2`) wrapped by a counting
`mem_sync64` + `host_alloc` spy backend, and verifies:

  1. Positive 1 (2 distinct `HOST_VISIBLE` BOs, 16-step ping-pong):
     - `litenpu_context_run` (explicit views + `litenpu_context_bind_io`),
       `litenpu_session_run`, `litenpu_runner_run_multi`, and
       `litenpu_runner_run` on both `device_local=1` (discrete VRAM) and
       `device_local=0` (shared memory).
     - 0-ULP bit-exact vs `GoldenTileEmulator` at every step `0..15`.
     - Exact 0 intermediate host staging copies (`input_copy_pass_count == 0`,
       `output_copy_pass_count == 0`, `host_alloc_calls == 0`,
       `direct_input_binding_count == 16`, `direct_output_binding_count == 16`).
     - Exact per-step `TO_DEV` (`state_in` BO) and `FROM_DEV` (`state_out` BO)
       sync ranges with zero workspace-slot syncs.
  2. Positive 2 (2 strictly non-overlapping subviews of 1 shared root
     `HOST_VISIBLE` BO with sentinel guard bytes, 16-step ping-pong):
     - Both `view.bo = root_bo, view.bo_offset = 64 / 256` (plus `0 / 256`
       offset-0 exact-size subview test) AND explicit `litenpu_bo_subview()`
       handles across `context_run`, `session_run`, `runner_run_multi`, and
       `runner_run`.
     - 0-ULP bit-exact vs `GoldenTileEmulator` at every step `0..15`.
     - Sentinel guard bands (`[0..64)`, `[192..256)`, `[384..512)`) 100%
       untouched on BOTH host and device memory after all 16 steps.
     - Exact per-subview `TO_DEV` (`[root + in_off, 128)`) and `FROM_DEV`
       (`[root + out_off, 128)`) sync calls on every step — NEVER coalesced
       across the gap into a whole-BO sync — and 0 intermediate staging copies.
  3. Positive 3 (Multi-IO stateful recurrent model `x, state_in -> y, state_out`,
     16-step ping-pong):
     - Verifies distinct tensor-name resolution (`"state_in"` on input,
       `"state_out"` on output), named `litenpu_context_bind_io()`, 0-ULP
       bit-exact on both `y` and `state_out` at every step `0..15`, and
       untouched guard bytes on same-root subviews.
  4. Negative Matrix (all deterministically rejected pre-submit with explicit
     error rc, non-empty `last_error` on context/session, exact `0` HW jobs
     submitted, `0` non-ring `mem_sync64` calls, and `0` leaked BO pins):
     - Exact same-range in-place overlap (same BO, equal `bo_offset`, equal
       subview handles) across context, session, runner_run_multi, runner_run.
     - Partial 64B-aligned overlap (`[64, 192)` vs `[128, 256)` and reverse).
     - `DEVICE_ONLY`, `IMPORTED_USERPTR`, `IMPORTED_DMABUF`, `ONCHIP`,
       `MODEL_OWNED`, plain host buffer (`bo == NULL`), `host_ptr == NULL`
       (imported external & non-imported), and subview of imported BO.
     - Async (`session_run_async`, `context_run_async`, `runner_submit_async`,
       `runner_prepare_async`) and Batch (`session_run_batch`,
       `context_run_batch`, `run_parallel_group`, `runner_prepare_batch_item`,
       `runner_run_batch_bo`).
     - Misaligned `bo_offset`, non-RAW layout (`NHWC`/`LOGICAL`), strided view,
       FP32 quant view (including after warm valid runs), mismatched shape.
     - Mutated multi-state v6 package (`>1` `STATE_INOUT`), `FORCE_CPU` plan,
       and cross-IO overlap on the multi-IO stateful model.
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
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    IO_DIR_STATE_INOUT,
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


_WORK_ROOT = get_build_dir("stage2a_builds", "test_d2a_2")
_DRIVER_DIR = Path(get_driver_dir())
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_PING_PONG_STEPS = 16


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


# Synthetic Pure-HW Stateful ONNX Builders ---------------------------------------------------------

def _scalar_init(name: str, val: float | int, np_dtype: np.dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(val, dtype=np_dtype), name=name)


def _make_sparse_int8_weights(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Small integer weights in {-1, 0, 1} for lively non-saturating 16-step dynamics."""
    rng = np.random.default_rng(seed)
    w = rng.integers(-1, 2, size=shape, dtype=np.int8)
    mask = rng.random(shape) < 0.25
    w = (w * mask).astype(np.int8)
    for col in range(shape[1]):
        if not np.any(w[:, col] != 0):
            w[col % shape[0], col] = np.int8(1 if (col % 2 == 0) else -1)
    return w


def _build_single_io_stateful_onnx(
    rows: int = 8,
    cols: int = 16,
    seed: int = 20260201,
) -> tuple[onnx.ModelProto, np.ndarray]:
    """Single-IO stateful pure-HW INT8 GEMM (`128B`, 64B-aligned): `state_out = MatMul(state_in, W)`."""
    w = _make_sparse_int8_weights((cols, cols), seed=seed)
    inits = [
        _scalar_init("s_unit", 1.0, np.float32),
        _scalar_init("zp_0", 0, np.int8),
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
        "d2a2_single_io_stateful_gemm",
        [helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols])],
        [helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model, w


def _build_multi_io_stateful_onnx(
    rows: int = 8,
    cols: int = 16,
    seed: int = 20260202,
) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray]:
    """Multi-IO stateful pure-HW INT8 recurrent model (`128B` per tensor):
    `tmp = MatMul(x, W1); state_out = Add(state_in, tmp); y = MatMul(state_out, W2)`."""
    w1 = _make_sparse_int8_weights((cols, cols), seed=seed)
    w2 = _make_sparse_int8_weights((cols, cols), seed=seed + 101)
    inits = [
        _scalar_init("s_unit", 1.0, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(w1, name="W1_q"),
        numpy_helper.from_array(w2, name="W2_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s_unit", "zp_0"], ["x_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["W1_q", "s_unit", "zp_0"], ["w1_dq"], name="dq_w1"),
        helper.make_node("MatMul", ["x_dq", "w1_dq"], ["tmp_fp"], name="matmul_1"),
        helper.make_node("QuantizeLinear", ["tmp_fp", "s_unit", "zp_0"], ["tmp_q"], name="q_tmp"),
        helper.make_node("DequantizeLinear", ["tmp_q", "s_unit", "zp_0"], ["tmp_dq"], name="dq_tmp"),
        helper.make_node("DequantizeLinear", ["state_in", "s_unit", "zp_0"], ["sin_dq"], name="dq_sin"),
        helper.make_node("Add", ["sin_dq", "tmp_dq"], ["add_fp"], name="add_state"),
        helper.make_node("QuantizeLinear", ["add_fp", "s_unit", "zp_0"], ["state_out"], name="q_sout"),
        helper.make_node("DequantizeLinear", ["state_out", "s_unit", "zp_0"], ["sout_dq"], name="dq_sout"),
        helper.make_node("DequantizeLinear", ["W2_q", "s_unit", "zp_0"], ["w2_dq"], name="dq_w2"),
        helper.make_node("MatMul", ["sout_dq", "w2_dq"], ["y_fp"], name="matmul_2"),
        helper.make_node("QuantizeLinear", ["y_fp", "s_unit", "zp_0"], ["y"], name="q_y"),
    ]
    graph = helper.make_graph(
        nodes,
        "d2a2_multi_io_stateful_recurrent",
        [
            helper.make_tensor_value_info("x", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model, w1, w2


def _build_multi_state_mutated_pkg(base_pkg: bytes) -> bytes:
    """Create a validated v6 package carrying 2 `STATE_INOUT` IO records for negative rejection."""
    parsed = ps.parse_v6_package(base_pkg, validate=True)
    consts = parsed.constants
    ch = pp.unpack_constants_header(consts)
    weights = consts[ch.weights_offset : ch.weights_offset + ch.weights_size]
    epilogue = consts[ch.epilogue_offset : ch.epilogue_offset + ch.epilogue_size]
    params = consts[ch.params_offset : ch.params_offset + ch.params_size]
    aux = consts[ch.aux_offset : ch.aux_offset + ch.aux_size]
    op_records = consts[ch.op_records_offset : ch.op_records_offset + ch.op_records_size]
    io_raw = consts[ch.io_records_offset : ch.io_records_offset + ch.io_records_size]

    extra_state = pp.V6IoRecord(
        direction=int(IO_DIR_STATE_INOUT),
        dtype=int(DType.INT8),
        zp=0,
        ndim=2,
        arena_offset=0,
        byte_size=128,
        row_stride_bytes=16,
        scale=1.0,
        shape0=8,
        shape1=16,
        shape2=1,
        shape3=1,
        name="state_extra",
        layout=0,
        prepack_kind=0,
        prepack_pad_value=0,
        prepack_flags=0,
    )
    new_io_raw = io_raw + pp.pack_v6_io_records((extra_state,))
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


@dataclass(frozen=True)
class _Fixtures:
    single_pkg: Path
    single_oc64_pkg: Path
    single_init_state: Path
    single_exp_states: Path
    multi_pkg: Path
    multi_init_state: Path
    multi_xs: Path
    multi_exp_ys: Path
    multi_exp_states: Path
    multi_state_neg_pkg: Path


def _compile_fixtures(root: Path) -> _Fixtures:
    root.mkdir(parents=True, exist_ok=True)
    hw_cfg = HardwareConfig(features=HWFeature.CNN)
    hw_cfg_oc64 = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=64 * 1024)

    # 1. Single-IO stateful pure-HW INT8 GEMM (8x16 = 128B, 64B-aligned).
    single_model, single_w = _build_single_io_stateful_onnx(rows=8, cols=16, seed=20260201)
    single_comp = compile_onnx_to_package(
        single_model,
        hw_config=hw_cfg,
        state_inout=("state_in", "state_out"),
        strict_hw=True,
    )
    single_oc64_comp = compile_onnx_to_package(
        single_model,
        hw_config=hw_cfg_oc64,
        state_inout=("state_in", "state_out"),
        strict_hw=True,
    )
    single_emu = GoldenTileEmulator(single_comp.pkg_bytes, hw_config=hw_cfg)
    rng1 = np.random.default_rng(2026122901)
    s0 = rng1.integers(-16, 17, size=(8, 16), dtype=np.int8)
    cur_s = s0.copy()
    cur_ref = s0.copy()
    single_exp_list: list[np.ndarray] = []
    for _ in range(_PING_PONG_STEPS):
        emu_out = single_emu.run_multi({"state_in": cur_s})["state_out"].reshape(8, 16).astype(np.int8)
        ref_out = np.clip(cur_ref.astype(np.int32) @ single_w.astype(np.int32), -128, 127).astype(np.int8)
        if not np.array_equal(emu_out, ref_out):
            raise AssertionError("Single-IO emulator diverged from integer reference")
        single_exp_list.append(emu_out.copy())
        cur_s = emu_out
        cur_ref = ref_out

    p_single_pkg = root / "single_state.pkg.bin"
    p_single_oc64_pkg = root / "single_state_oc64.pkg.bin"
    p_single_init = root / "single_state.init.bin"
    p_single_exp = root / "single_state.exp16.bin"
    p_single_pkg.write_bytes(single_comp.pkg_bytes)
    p_single_oc64_pkg.write_bytes(single_oc64_comp.pkg_bytes)
    p_single_init.write_bytes(s0.tobytes())
    p_single_exp.write_bytes(np.concatenate(single_exp_list, axis=0).tobytes())

    # 2. Multi-IO stateful pure-HW INT8 recurrent model (8x16 = 128B each).
    multi_model, w1, w2 = _build_multi_io_stateful_onnx(rows=8, cols=16, seed=20260202)
    multi_comp = compile_onnx_to_package(
        multi_model,
        hw_config=hw_cfg,
        state_inout=("state_in", "state_out"),
        strict_hw=True,
    )
    multi_emu = GoldenTileEmulator(multi_comp.pkg_bytes, hw_config=hw_cfg)
    rng2 = np.random.default_rng(2026122902)
    m_s0 = rng2.integers(-12, 13, size=(8, 16), dtype=np.int8)
    m_cur = m_s0.copy()
    m_ref = m_s0.copy()
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ms_list: list[np.ndarray] = []
    for _ in range(_PING_PONG_STEPS):
        x_t = rng2.integers(-10, 11, size=(8, 16), dtype=np.int8)
        outs = multi_emu.run_multi({"x": x_t, "state_in": m_cur})
        y_emu = outs["y"].reshape(8, 16).astype(np.int8)
        s_emu = outs["state_out"].reshape(8, 16).astype(np.int8)
        tmp_ref = np.clip(x_t.astype(np.int32) @ w1.astype(np.int32), -128, 127).astype(np.int8)
        s_ref = np.clip(m_ref.astype(np.int32) + tmp_ref.astype(np.int32), -128, 127).astype(np.int8)
        y_ref = np.clip(s_ref.astype(np.int32) @ w2.astype(np.int32), -128, 127).astype(np.int8)
        if not np.array_equal(s_emu, s_ref) or not np.array_equal(y_emu, y_ref):
            raise AssertionError("Multi-IO emulator diverged from integer reference")
        xs_list.append(x_t.copy())
        ys_list.append(y_emu.copy())
        ms_list.append(s_emu.copy())
        m_cur = s_emu
        m_ref = s_ref

    p_multi_pkg = root / "multi_state.pkg.bin"
    p_multi_init = root / "multi_state.init.bin"
    p_multi_xs = root / "multi_state.x16.bin"
    p_multi_ys = root / "multi_state.y16.bin"
    p_multi_exp = root / "multi_state.s16.bin"
    p_multi_pkg.write_bytes(multi_comp.pkg_bytes)
    p_multi_init.write_bytes(m_s0.tobytes())
    p_multi_xs.write_bytes(np.concatenate(xs_list, axis=0).tobytes())
    p_multi_ys.write_bytes(np.concatenate(ys_list, axis=0).tobytes())
    p_multi_exp.write_bytes(np.concatenate(ms_list, axis=0).tobytes())

    # 3. Mutated multi-state (2 STATE_INOUT records) negative v6 package.
    p_multi_state_neg = root / "multi_state_neg.pkg.bin"
    p_multi_state_neg.write_bytes(_build_multi_state_mutated_pkg(single_comp.pkg_bytes))

    return _Fixtures(
        single_pkg=p_single_pkg,
        single_oc64_pkg=p_single_oc64_pkg,
        single_init_state=p_single_init,
        single_exp_states=p_single_exp,
        multi_pkg=p_multi_pkg,
        multi_init_state=p_multi_init,
        multi_xs=p_multi_xs,
        multi_exp_ys=p_multi_ys,
        multi_exp_states=p_multi_exp,
        multi_state_neg_pkg=p_multi_state_neg,
    )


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

#define STATE_BYTES      128u
#define PING_PONG_STEPS  16u
#define CNN_FEATURES     0x03u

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

#define CHECK_NONEMPTY_STR(s, msg)                                             \
    do {                                                                       \
        const char *_s = (s);                                                  \
        if (_s == NULL || _s[0] == '\0') {                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s (empty last_error)\n",           \
                    __FILE__, __LINE__, (msg));                                \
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

static bool spy_range_overlaps(uint64_t a0, uint64_t alen,
                               uint64_t b0, uint64_t blen)
{
    if (alen == 0ULL || blen == 0ULL) {
        return false;
    }
    return (a0 < (b0 + blen)) && (b0 < (a0 + alen));
}

/*
 * Assert exact per-subview / per-BO non-ring sync ranges on one single-IO
 * `STATE_INOUT` step:
 *  - Every non-ring TO_DEV event equals `[exp_in_addr, exp_bytes)` exactly.
 *  - Every non-ring FROM_DEV event equals `[exp_out_addr, exp_bytes)` exactly.
 *  - On `device_local == true` (discrete VRAM), require exactly 1 TO_DEV and
 *    1 FROM_DEV non-ring event (total 2).
 *  - Never touch any forbidden guard range or coalesce across a gap.
 */
static int spy_verify_exact_state_step_sync(
    const litenpu_device_t *dev,
    bool                    device_local,
    uint64_t                exp_in_addr,
    uint64_t                exp_out_addr,
    uint64_t                exp_bytes,
    uint64_t                guard0_addr,
    uint64_t                guard0_len,
    uint64_t                guard1_addr,
    uint64_t                guard1_len,
    uint64_t                guard2_addr,
    uint64_t                guard2_len)
{
    uint32_t i;
    uint32_t to_dev_n = 0u;
    uint32_t from_dev_n = 0u;

    for (i = 0u; i < g_spy.logged; ++i) {
        const spy_sync_event_t *e = &g_spy.events[i];
        if (spy_event_is_cmd_ring(dev, e)) {
            continue;
        }
        CHECK(!spy_range_overlaps(e->dev_addr, e->size, guard0_addr, guard0_len),
              "non-ring mem_sync64 must not touch guard0 band");
        CHECK(!spy_range_overlaps(e->dev_addr, e->size, guard1_addr, guard1_len),
              "non-ring mem_sync64 must not touch middle guard1 gap (no whole-BO coalesce)");
        CHECK(!spy_range_overlaps(e->dev_addr, e->size, guard2_addr, guard2_len),
              "non-ring mem_sync64 must not touch guard2 band");

        if (e->dir == (uint32_t)LITENPU_SYNC_TO_DEV) {
            CHECK_EQ_U64(e->dev_addr, exp_in_addr, "TO_DEV sync dev_addr matches state_in subview");
            CHECK_EQ_U64(e->size, exp_bytes, "TO_DEV sync size equals exact state_in byte_size");
            to_dev_n += 1u;
        } else if (e->dir == (uint32_t)LITENPU_SYNC_FROM_DEV) {
            CHECK_EQ_U64(e->dev_addr, exp_out_addr, "FROM_DEV sync dev_addr matches state_out subview");
            CHECK_EQ_U64(e->size, exp_bytes, "FROM_DEV sync size equals exact state_out byte_size");
            from_dev_n += 1u;
        } else {
            fprintf(stderr, "FAIL: unexpected combined/unknown sync dir=0x%x addr=0x%llx size=%llu\n",
                    e->dir, (unsigned long long)e->dev_addr, (unsigned long long)e->size);
            return 1;
        }
    }

    if (device_local) {
        CHECK_EQ_U64(to_dev_n, 1ULL, "discrete VRAM emits exactly 1 TO_DEV non-ring sync per step");
        CHECK_EQ_U64(from_dev_n, 1ULL, "discrete VRAM emits exactly 1 FROM_DEV non-ring sync per step");
    } else {
        CHECK(to_dev_n <= 1u && from_dev_n <= 1u, "shared mem emits at most 1 TO_DEV / 1 FROM_DEV sync");
    }
    return 0;
}

static void *test_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void  *ptr = NULL;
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
    uint32_t           onchip_kb,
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
    mcfg.onchip_kb           = onchip_kb;
    mcfg.use_zero_onchip     = (onchip_kb == 0u);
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
    litenpu_tensor_view_t   *view,
    litenpu_bo_t            *bo,
    uint64_t                 bo_offset,
    const litenpu_io_info_t *info)
{
    uint32_t d;
    memset(view, 0, sizeof(*view));
    view->bo        = bo;
    view->bo_offset = bo_offset;
    view->data      = NULL;
    view->phys_addr = LITENPU_DEV_ADDR_INVALID;
    view->dtype     = info->dtype;
    view->layout    = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim      = info->ndim;
    for (d = 0u; d < info->ndim && d < 4u; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
}

static bool buf_is_filled_with(const uint8_t *p, size_t n, uint8_t val)
{
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (p[i] != val) {
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * Positive 1: 16-Step Ping-Pong on 2 Distinct HOST_VISIBLE BOs
 * ============================================================================ */

static int run_positive_distinct_bos(
    bool           device_local,
    const uint8_t *pkg,
    size_t         pkg_len,
    const uint8_t *init_state,
    const uint8_t *exp_states)
{
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t  *runner = NULL;
    litenpu_io_info_t  in_info, out_info;
    litenpu_bo_t      *bo_a = NULL, *bo_b = NULL;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t cp_stats;
    uint32_t t;
    int rc;

    CHECK(open_spy_device(device_local, 0u, CNN_FEATURES, true, &dev) == 0, "open spy dev");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load single_state");
    CHECK_EQ_U64(litenpu_model_num_inputs(model), 1ULL, "single_state 1 input");
    CHECK_EQ_U64(litenpu_model_num_outputs(model), 1ULL, "single_state 1 output");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(in_info.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "in_info STATE_INOUT");
    CHECK_EQ_INT(out_info.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "out_info STATE_INOUT");
    CHECK(strcmp(in_info.name, "state_in") == 0, "in_info name == state_in");
    CHECK(strcmp(out_info.name, "state_out") == 0, "out_info name == state_out");
    CHECK_EQ_U64(in_info.byte_size, STATE_BYTES, "in_info byte_size == 128");
    CHECK_EQ_U64(out_info.byte_size, STATE_BYTES, "out_info byte_size == 128");

    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &bo_a), LITENPU_OK, "alloc bo_a");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &bo_b), LITENPU_OK, "alloc bo_b");
    CHECK(bo_a->host_ptr != NULL && bo_b->host_ptr != NULL, "HOST_VISIBLE host_ptr non-NULL");

    /* 1a. context_run (explicit views on even steps, bind_io on odd steps) */
    memcpy(bo_a->host_ptr, init_state, STATE_BYTES);
    memset(bo_b->host_ptr, 0xEE, STATE_BYTES);
    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        litenpu_bo_t         *in_bo  = ((t & 1u) == 0u) ? bo_a : bo_b;
        litenpu_bo_t         *out_bo = ((t & 1u) == 0u) ? bo_b : bo_a;
        litenpu_tensor_view_t vin, vout;

        init_raw_bo_view(&vin, in_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, out_bo, 0ULL, &out_info);
        spy_reset();
        if ((t & 1u) == 0u) {
            rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        } else {
            CHECK_EQ_INT(litenpu_context_bind_io(ctx, "state_in", &vin), LITENPU_OK, "bind state_in");
            CHECK_EQ_INT(litenpu_context_bind_io(ctx, "state_out", &vout), LITENPU_OK, "bind state_out");
            rc = litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &stats);
        }
        CHECK_EQ_INT(rc, LITENPU_OK, "distinct context_run step ok");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "distinct context_run 0 staging host_alloc");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  litenpu_bo_dev_addr(in_bo), litenpu_bo_dev_addr(out_bo), STATE_BYTES,
                  0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL) == 0,
              "distinct context_run exact sync");
        CHECK(memcmp(out_bo->host_ptr, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "distinct context_run 0-ULP bit-exact");
        CHECK_EQ_U64(bo_a->pin_count, 0ULL, "bo_a pin_count == 0");
        CHECK_EQ_U64(bo_b->pin_count, 0ULL, "bo_b pin_count == 0");
    }

    /* 1b. session_run (16-step ping-pong) */
    memcpy(bo_a->host_ptr, init_state, STATE_BYTES);
    memset(bo_b->host_ptr, 0xDD, STATE_BYTES);
    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        litenpu_bo_t         *in_bo  = ((t & 1u) == 0u) ? bo_a : bo_b;
        litenpu_bo_t         *out_bo = ((t & 1u) == 0u) ? bo_b : bo_a;
        litenpu_tensor_view_t vin, vout;

        init_raw_bo_view(&vin, in_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, out_bo, 0ULL, &out_info);
        spy_reset();
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "distinct session_run step ok");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "distinct session_run 0 staging host_alloc");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  litenpu_bo_dev_addr(in_bo), litenpu_bo_dev_addr(out_bo), STATE_BYTES,
                  0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL) == 0,
              "distinct session_run exact sync");
        CHECK(memcmp(out_bo->host_ptr, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "distinct session_run 0-ULP bit-exact");
    }

    /* 1c. runner_run_multi (16-step ping-pong + explicit io_copy_stats == 0) */
    litenpu_runner_reset_io_copy_stats(runner);
    memcpy(bo_a->host_ptr, init_state, STATE_BYTES);
    memset(bo_b->host_ptr, 0xCC, STATE_BYTES);
    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        litenpu_bo_t        *in_bo  = ((t & 1u) == 0u) ? bo_a : bo_b;
        litenpu_bo_t        *out_bo = ((t & 1u) == 0u) ? bo_b : bo_a;
        litenpu_runner_in_t  rin;
        litenpu_runner_out_t rout;

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt     = in_bo;
        rin.data       = in_bo->host_ptr;
        rin.byte_size  = STATE_BYTES;
        rout.bo_opt    = out_bo;
        rout.data      = out_bo->host_ptr;
        rout.byte_size = STATE_BYTES;
        spy_reset();
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "distinct runner_run_multi step ok");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "distinct runner_run_multi 0 staging host_alloc");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  litenpu_bo_dev_addr(in_bo), litenpu_bo_dev_addr(out_bo), STATE_BYTES,
                  0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL) == 0,
              "distinct runner_run_multi exact sync");
        CHECK(memcmp(out_bo->host_ptr, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "distinct runner_run_multi 0-ULP bit-exact");
    }
    memset(&cp_stats, 0, sizeof(cp_stats));
    CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &cp_stats), LITENPU_OK, "get copy stats");
    CHECK_EQ_U64(cp_stats.input_copy_pass_count, 0ULL, "runner_run_multi 0 input staging passes");
    CHECK_EQ_U64(cp_stats.input_copy_bytes, 0ULL, "runner_run_multi 0 input staging bytes");
    CHECK_EQ_U64(cp_stats.output_copy_pass_count, 0ULL, "runner_run_multi 0 output staging passes");
    CHECK_EQ_U64(cp_stats.output_copy_bytes, 0ULL, "runner_run_multi 0 output staging bytes");
    CHECK_EQ_U64(cp_stats.direct_input_binding_count, PING_PONG_STEPS, "runner_run_multi 16 direct in");
    CHECK_EQ_U64(cp_stats.direct_output_binding_count, PING_PONG_STEPS, "runner_run_multi 16 direct out");

    /* 1d. runner_run (resolves BOs from host_ptr; 16-step ping-pong + 0 staging) */
    litenpu_runner_reset_io_copy_stats(runner);
    memcpy(bo_a->host_ptr, init_state, STATE_BYTES);
    memset(bo_b->host_ptr, 0xBB, STATE_BYTES);
    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        litenpu_bo_t *in_bo  = ((t & 1u) == 0u) ? bo_a : bo_b;
        litenpu_bo_t *out_bo = ((t & 1u) == 0u) ? bo_b : bo_a;

        spy_reset();
        rc = litenpu_runner_run(runner, in_bo->host_ptr, STATE_BYTES,
                                out_bo->host_ptr, STATE_BYTES, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "distinct runner_run step ok");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  litenpu_bo_dev_addr(in_bo), litenpu_bo_dev_addr(out_bo), STATE_BYTES,
                  0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL) == 0,
              "distinct runner_run exact sync");
        CHECK(memcmp(out_bo->host_ptr, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "distinct runner_run 0-ULP bit-exact");
    }
    memset(&cp_stats, 0, sizeof(cp_stats));
    CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &cp_stats), LITENPU_OK, "get runner_run stats");
    CHECK_EQ_U64(cp_stats.input_copy_pass_count, 0ULL, "runner_run 0 input staging passes");
    CHECK_EQ_U64(cp_stats.output_copy_pass_count, 0ULL, "runner_run 0 output staging passes");
    CHECK_EQ_U64(cp_stats.direct_input_binding_count, PING_PONG_STEPS, "runner_run 16 direct in");
    CHECK_EQ_U64(cp_stats.direct_output_binding_count, PING_PONG_STEPS, "runner_run 16 direct out");

    CHECK_EQ_U64(bo_a->ref_count, 1ULL, "bo_a ref_count == 1");
    CHECK_EQ_U64(bo_b->ref_count, 1ULL, "bo_b ref_count == 1");
    CHECK_EQ_INT(litenpu_bo_free(dev, bo_b), LITENPU_OK, "free bo_b");
    CHECK_EQ_INT(litenpu_bo_free(dev, bo_a), LITENPU_OK, "free bo_a");
    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return 0;
}

/* ============================================================================
 * Positive 2: 16-Step Ping-Pong on 2 Non-Overlapping Subviews of 1 Root BO
 * Layout of 512B root BO:
 *   [  0.. 64) : guard0 = 0xA5
 *   [ 64..192) : slot A (128B)
 *   [192..256) : guard1 = 0x5A  (64B middle gap — proves NO whole-BO coalesce!)
 *   [256..384) : slot B (128B)
 *   [384..512) : guard2 = 0xC3
 * Also tests offset-0 layout: [0..128) slot A, [128..256) guard 0x7E, [256..384) slot B.
 * ============================================================================ */

static int run_positive_same_root_subviews(
    bool           device_local,
    const uint8_t *pkg,
    size_t         pkg_len,
    const uint8_t *init_state,
    const uint8_t *exp_states)
{
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t  *runner = NULL;
    litenpu_io_info_t  in_info, out_info;
    litenpu_bo_t      *root_bo = NULL;
    litenpu_bo_t      *sub_a = NULL, *sub_b = NULL;
    litenpu_run_stats_t stats;
    litenpu_runner_io_copy_stats_t cp_stats;
    uint8_t           *root_host;
    uint64_t           root_dev;
    uint8_t            dev_guard0[64];
    uint8_t            dev_guard1[64];
    uint8_t            dev_guard2[128];
    uint32_t           t;
    int                rc;

    CHECK(open_spy_device(device_local, 0u, CNN_FEATURES, true, &dev) == 0, "open spy dev");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load single_state");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 512u, &root_bo), LITENPU_OK, "alloc root_bo 512B");
    root_host = (uint8_t *)root_bo->host_ptr;
    root_dev  = litenpu_bo_dev_addr(root_bo);
    CHECK(root_host != NULL, "root_bo host_ptr non-NULL");

    /* 2a. view.bo = root_bo with bo_offset = 64 / 256 via context_run & session_run */
    memset(root_host + 0u,   0xA5, 64u);
    memset(root_host + 64u,  0x00, 128u);
    memset(root_host + 192u, 0x5A, 64u);
    memset(root_host + 256u, 0x00, 128u);
    memset(root_host + 384u, 0xC3, 128u);
    CHECK_EQ_INT(litenpu_bo_sync(dev, root_bo, LITENPU_SYNC_TO_DEV), LITENPU_OK, "init root guard sync");
    memcpy(root_host + 64u, init_state, STATE_BYTES);

    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        uint64_t in_off  = ((t & 1u) == 0u) ? 64ULL : 256ULL;
        uint64_t out_off = ((t & 1u) == 0u) ? 256ULL : 64ULL;
        litenpu_tensor_view_t vin, vout;

        init_raw_bo_view(&vin, root_bo, in_off, &in_info);
        init_raw_bo_view(&vout, root_bo, out_off, &out_info);
        spy_reset();
        if ((t & 1u) == 0u) {
            rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        } else {
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        }
        CHECK_EQ_INT(rc, LITENPU_OK, "same-root bo_offset step ok");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "same-root bo_offset 0 staging host_alloc");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  root_dev + in_off, root_dev + out_off, STATE_BYTES,
                  root_dev + 0ULL,   64ULL,
                  root_dev + 192ULL, 64ULL,
                  root_dev + 384ULL, 128ULL) == 0,
              "same-root bo_offset exact per-subview sync");
        CHECK(memcmp(root_host + out_off, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "same-root bo_offset 0-ULP bit-exact");
        CHECK(buf_is_filled_with(root_host + 0u,   64u,  0xA5), "host guard0 untouched");
        CHECK(buf_is_filled_with(root_host + 192u, 64u,  0x5A), "host guard1 untouched");
        CHECK(buf_is_filled_with(root_host + 384u, 128u, 0xC3), "host guard2 untouched");
    }
    CHECK_EQ_INT(litenpu_bo_read(dev, root_bo, 0ULL,   dev_guard0, 64u),  LITENPU_OK, "read dev guard0");
    CHECK_EQ_INT(litenpu_bo_read(dev, root_bo, 192ULL, dev_guard1, 64u),  LITENPU_OK, "read dev guard1");
    CHECK_EQ_INT(litenpu_bo_read(dev, root_bo, 384ULL, dev_guard2, 128u), LITENPU_OK, "read dev guard2");
    CHECK(buf_is_filled_with(dev_guard0, 64u,  0xA5), "device guard0 untouched");
    CHECK(buf_is_filled_with(dev_guard1, 64u,  0x5A), "device guard1 untouched");
    CHECK(buf_is_filled_with(dev_guard2, 128u, 0xC3), "device guard2 untouched");
    CHECK_EQ_U64(root_bo->pin_count, 0ULL, "root_bo pin_count == 0");
    CHECK_EQ_U64(root_bo->ref_count, 1ULL, "root_bo ref_count == 1 after session/ctx subviews released");

    /* 2b. Explicit litenpu_bo_subview handles across runner_run_multi, runner_run, context_run */
    CHECK_EQ_INT(litenpu_bo_subview(dev, root_bo, 64ULL, STATE_BYTES, &sub_a),
                 LITENPU_OK, "create sub_a [64..192)");
    CHECK_EQ_INT(litenpu_bo_subview(dev, root_bo, 256ULL, STATE_BYTES, &sub_b),
                 LITENPU_OK, "create sub_b [256..384)");
    CHECK_EQ_U64(root_bo->ref_count, 3ULL, "root_bo ref_count == 3 with 2 subviews");

    litenpu_runner_reset_io_copy_stats(runner);
    memcpy(sub_a->host_ptr, init_state, STATE_BYTES);
    memset(sub_b->host_ptr, 0xEE, STATE_BYTES);
    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        litenpu_bo_t        *in_sub  = ((t & 1u) == 0u) ? sub_a : sub_b;
        litenpu_bo_t        *out_sub = ((t & 1u) == 0u) ? sub_b : sub_a;
        litenpu_runner_in_t  rin;
        litenpu_runner_out_t rout;

        spy_reset();
        if ((t & 1u) == 0u) {
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            rin.bo_opt     = in_sub;
            rin.data       = in_sub->host_ptr;
            rin.byte_size  = STATE_BYTES;
            rout.bo_opt    = out_sub;
            rout.data      = out_sub->host_ptr;
            rout.byte_size = STATE_BYTES;
            rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        } else {
            rc = litenpu_runner_run(runner, in_sub->host_ptr, STATE_BYTES,
                                    out_sub->host_ptr, STATE_BYTES, &stats);
        }
        CHECK_EQ_INT(rc, LITENPU_OK, "explicit subview runner step ok");
        CHECK_EQ_U64(g_spy.host_alloc_calls, 0ULL, "explicit subview 0 staging host_alloc");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  litenpu_bo_dev_addr(in_sub), litenpu_bo_dev_addr(out_sub), STATE_BYTES,
                  root_dev + 0ULL,   64ULL,
                  root_dev + 192ULL, 64ULL,
                  root_dev + 384ULL, 128ULL) == 0,
              "explicit subview exact per-subview sync");
        CHECK(memcmp(out_sub->host_ptr, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "explicit subview 0-ULP bit-exact");
        CHECK(buf_is_filled_with(root_host + 0u,   64u,  0xA5), "subview host guard0 untouched");
        CHECK(buf_is_filled_with(root_host + 192u, 64u,  0x5A), "subview host guard1 untouched");
        CHECK(buf_is_filled_with(root_host + 384u, 128u, 0xC3), "subview host guard2 untouched");
    }
    memset(&cp_stats, 0, sizeof(cp_stats));
    CHECK_EQ_INT(litenpu_runner_get_io_copy_stats(runner, &cp_stats), LITENPU_OK, "get subview copy stats");
    CHECK_EQ_U64(cp_stats.input_copy_pass_count, 0ULL, "subview 0 input staging passes");
    CHECK_EQ_U64(cp_stats.output_copy_pass_count, 0ULL, "subview 0 output staging passes");
    CHECK_EQ_U64(cp_stats.direct_input_binding_count, PING_PONG_STEPS, "subview 16 direct in");
    CHECK_EQ_U64(cp_stats.direct_output_binding_count, PING_PONG_STEPS, "subview 16 direct out");

    CHECK_EQ_INT(litenpu_bo_free(dev, sub_b), LITENPU_OK, "free sub_b");
    CHECK_EQ_INT(litenpu_bo_free(dev, sub_a), LITENPU_OK, "free sub_a");
    CHECK_EQ_U64(root_bo->ref_count, 1ULL, "root_bo ref_count == 1 after freeing subviews");

    /* 2c. Offset-0 subview test: [0..128) vs [256..384) with [128..256) guard gap = 0x7E */
    memset(root_host + 128u, 0x7E, 128u);
    memset(root_host + 384u, 0x3C, 128u);
    CHECK_EQ_INT(litenpu_bo_sync(dev, root_bo, LITENPU_SYNC_TO_DEV), LITENPU_OK, "init off0 guards");
    memcpy(root_host + 0u, init_state, STATE_BYTES);
    for (t = 0u; t < 4u; ++t) {
        uint64_t in_off  = ((t & 1u) == 0u) ? 0ULL : 256ULL;
        uint64_t out_off = ((t & 1u) == 0u) ? 256ULL : 0ULL;
        litenpu_tensor_view_t vin, vout;

        init_raw_bo_view(&vin, root_bo, in_off, &in_info);
        init_raw_bo_view(&vout, root_bo, out_off, &out_info);
        spy_reset();
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "offset-0 same-root step ok");
        CHECK(spy_verify_exact_state_step_sync(
                  dev, device_local,
                  root_dev + in_off, root_dev + out_off, STATE_BYTES,
                  root_dev + 128ULL, 128ULL,
                  root_dev + 384ULL, 128ULL,
                  0ULL, 0ULL) == 0,
              "offset-0 same-root exact per-subview sync");
        CHECK(memcmp(root_host + out_off, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "offset-0 same-root 0-ULP bit-exact");
        CHECK(buf_is_filled_with(root_host + 128u, 128u, 0x7E), "offset-0 guard gap untouched");
        CHECK(buf_is_filled_with(root_host + 384u, 128u, 0x3C), "offset-0 tail guard untouched");
    }
    CHECK_EQ_U64(root_bo->pin_count, 0ULL, "root_bo pin_count == 0");
    CHECK_EQ_U64(root_bo->ref_count, 1ULL, "root_bo ref_count == 1");

    CHECK_EQ_INT(litenpu_bo_free(dev, root_bo), LITENPU_OK, "free root_bo");
    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return 0;
}

/* ============================================================================
 * Positive 3: Multi-IO Stateful Recurrent Model (`x, state_in -> y, state_out`)
 * ============================================================================ */

static int run_positive_multi_io(
    const uint8_t *pkg,
    size_t         pkg_len,
    const uint8_t *init_state,
    const uint8_t *xs,
    const uint8_t *exp_ys,
    const uint8_t *exp_states)
{
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t  in0, in1, out0, out1;
    litenpu_bo_t      *x_bo = NULL, *y_bo = NULL, *state_root = NULL;
    litenpu_run_stats_t stats;
    uint8_t           *sroot_host;
    uint32_t           t;
    int                rc;

    CHECK(open_spy_device(true, 0u, CNN_FEATURES, true, &dev) == 0, "open spy dev");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load multi_state");
    CHECK_EQ_U64(litenpu_model_num_inputs(model), 2ULL, "multi_state 2 inputs");
    CHECK_EQ_U64(litenpu_model_num_outputs(model), 2ULL, "multi_state 2 outputs");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in0), LITENPU_OK, "in0");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 1u, &in1), LITENPU_OK, "in1");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out0), LITENPU_OK, "out0");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 1u, &out1), LITENPU_OK, "out1");
    CHECK(strcmp(in0.name, "x") == 0, "in0 == x");
    CHECK(strcmp(in1.name, "state_in") == 0, "in1 == state_in");
    CHECK(strcmp(out0.name, "y") == 0, "out0 == y");
    CHECK(strcmp(out1.name, "state_out") == 0, "out1 == state_out");
    CHECK_EQ_INT(in1.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "in1 STATE_INOUT");
    CHECK_EQ_INT(out1.direction, (int)LITENPU_IO_DIR_STATE_INOUT, "out1 STATE_INOUT");

    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, STATE_BYTES, &x_bo), LITENPU_OK, "alloc x_bo");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, STATE_BYTES, &y_bo), LITENPU_OK, "alloc y_bo");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 512u, &state_root), LITENPU_OK, "alloc state_root");

    sroot_host = (uint8_t *)state_root->host_ptr;
    memset(sroot_host + 0u,   0x91, 64u);
    memset(sroot_host + 192u, 0x62, 64u);
    memset(sroot_host + 384u, 0x33, 128u);
    memcpy(sroot_host + 64u, init_state, STATE_BYTES);

    for (t = 0u; t < PING_PONG_STEPS; ++t) {
        uint64_t in_off  = ((t & 1u) == 0u) ? 64ULL : 256ULL;
        uint64_t out_off = ((t & 1u) == 0u) ? 256ULL : 64ULL;
        litenpu_tensor_view_t vx, vsin, vy, vsout;

        memcpy(x_bo->host_ptr, xs + (size_t)t * STATE_BYTES, STATE_BYTES);
        init_raw_bo_view(&vx, x_bo, 0ULL, &in0);
        init_raw_bo_view(&vsin, state_root, in_off, &in1);
        init_raw_bo_view(&vy, y_bo, 0ULL, &out0);
        init_raw_bo_view(&vsout, state_root, out_off, &out1);

        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "x", &vx), LITENPU_OK, "bind x");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "state_in", &vsin), LITENPU_OK, "bind state_in");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "y", &vy), LITENPU_OK, "bind y");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "state_out", &vsout), LITENPU_OK, "bind state_out");

        rc = litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_OK, "multi-IO context_run step ok");
        CHECK(memcmp(y_bo->host_ptr, exp_ys + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "multi-IO y 0-ULP bit-exact");
        CHECK(memcmp(sroot_host + out_off, exp_states + (size_t)t * STATE_BYTES, STATE_BYTES) == 0,
              "multi-IO state_out 0-ULP bit-exact");
        CHECK(buf_is_filled_with(sroot_host + 0u,   64u,  0x91), "multi-IO guard0 untouched");
        CHECK(buf_is_filled_with(sroot_host + 192u, 64u,  0x62), "multi-IO guard1 untouched");
        CHECK(buf_is_filled_with(sroot_host + 384u, 128u, 0x33), "multi-IO guard2 untouched");
    }

    /* Cross-IO overlap negative on multi-IO model: state_out == x_bo -> INVALID_ARG, 0 HW jobs */
    {
        litenpu_tensor_view_t vx, vsin, vy, vsout;
        uint64_t jobs0 = get_jobs_submitted(dev);
        init_raw_bo_view(&vx, x_bo, 0ULL, &in0);
        init_raw_bo_view(&vsin, state_root, 64ULL, &in1);
        init_raw_bo_view(&vy, y_bo, 0ULL, &out0);
        init_raw_bo_view(&vsout, x_bo, 0ULL, &out1);
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "x", &vx), LITENPU_OK, "bind x");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "state_in", &vsin), LITENPU_OK, "bind state_in");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "y", &vy), LITENPU_OK, "bind y");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, "state_out", &vsout), LITENPU_OK, "bind state_out=x_bo");
        rc = litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "cross-IO state_out==x_bo rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "cross-IO last_error");
        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on cross-IO overlap");
    }

    CHECK_EQ_INT(litenpu_bo_free(dev, state_root), LITENPU_OK, "free state_root");
    CHECK_EQ_INT(litenpu_bo_free(dev, y_bo), LITENPU_OK, "free y_bo");
    CHECK_EQ_INT(litenpu_bo_free(dev, x_bo), LITENPU_OK, "free x_bo");
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return 0;
}

/* ============================================================================
 * Negative Admission Matrix (ALL assert explicit error, last_error, 0 HW jobs)
 * ============================================================================ */

static int run_negative_matrix(
    const uint8_t *pkg,
    size_t         pkg_len,
    const uint8_t *oc64_pkg,
    size_t         oc64_pkg_len,
    const uint8_t *init_state,
    const uint8_t *multi_state_pkg,
    size_t         multi_state_pkg_len)
{
    litenpu_device_t  *dev = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t  *runner = NULL;
    litenpu_io_info_t  in_info, out_info;
    litenpu_bo_t      *hv_a = NULL, *hv_b = NULL, *root_bo = NULL;
    litenpu_bo_t      *sub_64a = NULL, *sub_64b = NULL, *sub_128 = NULL;
    litenpu_bo_t      *do_bo = NULL, *ext_null_bo = NULL;
    litenpu_bo_t      *ext_valid_bo = NULL, *ext_sub = NULL;
    litenpu_run_stats_t stats;
    litenpu_async_handle_t ah;
    litenpu_runner_async_t rreq;
    uint64_t           jobs0;
    int                rc;

    /* Part A: Discrete VRAM device (matches single_state onchip_arena_kb=0) */
    CHECK(open_spy_device(true, 0u, CNN_FEATURES, true, &dev) == 0, "open spy dev (VRAM)");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                 LITENPU_OK, "load single_state");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &hv_a), LITENPU_OK, "alloc hv_a");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &hv_b), LITENPU_OK, "alloc hv_b");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, 512u, &root_bo), LITENPU_OK, "alloc root_bo");
    CHECK_EQ_INT(litenpu_bo_subview(dev, root_bo, 64ULL, STATE_BYTES, &sub_64a), LITENPU_OK, "sub_64a");
    CHECK_EQ_INT(litenpu_bo_subview(dev, root_bo, 64ULL, STATE_BYTES, &sub_64b), LITENPU_OK, "sub_64b");
    CHECK_EQ_INT(litenpu_bo_subview(dev, root_bo, 128ULL, STATE_BYTES, &sub_128), LITENPU_OK, "sub_128");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_ARENA, STATE_BYTES, 64ULL,
                                     LITENPU_BO_FLAG_DEVICE_ONLY, &do_bo),
                 LITENPU_OK, "alloc do_bo");
    CHECK_EQ_INT(litenpu_bo_import_external(dev, LITENPU_BO_ARENA,
                                            litenpu_bo_dev_addr(hv_a), NULL,
                                            STATE_BYTES, &ext_null_bo),
                 LITENPU_OK, "import external host_ptr=NULL");
    CHECK_EQ_INT(litenpu_bo_import_external(dev, LITENPU_BO_ARENA,
                                            litenpu_bo_dev_addr(hv_a), hv_a->host_ptr,
                                            STATE_BYTES, &ext_valid_bo),
                 LITENPU_OK, "import external non-NULL");
    CHECK_EQ_INT(litenpu_bo_subview(dev, ext_valid_bo, 0ULL, STATE_BYTES, &ext_sub),
                 LITENPU_OK, "subview of imported external BO");

    /* Warm valid run first so shape/direct caches are populated before testing negatives! */
    memcpy(hv_a->host_ptr, init_state, STATE_BYTES);
    {
        litenpu_tensor_view_t vin, vout;
        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_OK, "warm valid session run");
        CHECK_EQ_INT(litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats),
                     LITENPU_OK, "warm valid context run");
    }

    /* Record baseline HW jobs AFTER warm run; EVERY negative below must add 0 HW jobs! */
    jobs0 = get_jobs_submitted(dev);
    spy_reset();

    /* N1. Exact same-range in-place overlap (same BO, equal bo_offset, equal subview handles) */
    {
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;

        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_a, 0ULL, &out_info);
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1a exact same BO context_run rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N1a context last_error");

        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1b exact same BO session_run rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N1b session last_error");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = hv_a;  rin.data = hv_a->host_ptr;  rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_a; rout.data = hv_a->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1c exact same BO runner_run_multi rejected");

        rc = litenpu_runner_run(runner, hv_a->host_ptr, STATE_BYTES,
                                hv_a->host_ptr, STATE_BYTES, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1d exact same BO runner_run rejected");

        /* Equal bo_offset on same root BO: [64..192) vs [64..192) */
        init_raw_bo_view(&vin, root_bo, 64ULL, &in_info);
        init_raw_bo_view(&vout, root_bo, 64ULL, &out_info);
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1e equal bo_offset context_run rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N1e last_error");

        /* Two distinct subview handles pointing to identical [64..192) interval */
        init_raw_bo_view(&vin, sub_64a, 0ULL, &in_info);
        init_raw_bo_view(&vout, sub_64b, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1f identical subviews session_run rejected");
        rin.bo_opt = sub_64a;  rin.data = sub_64a->host_ptr;
        rout.bo_opt = sub_64b; rout.data = sub_64b->host_ptr;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N1g identical subviews runner_run_multi rejected");
    }

    /* N2. Partial 64B-aligned overlap: [64..192) vs [128..256) and reverse */
    {
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;

        init_raw_bo_view(&vin, root_bo, 64ULL, &in_info);
        init_raw_bo_view(&vout, root_bo, 128ULL, &out_info);
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N2a partial overlap [64..192) vs [128..256) ctx rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N2a last_error");

        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N2b partial overlap session rejected");

        /* Reverse direction: [128..256) vs [64..192) */
        init_raw_bo_view(&vin, root_bo, 128ULL, &in_info);
        init_raw_bo_view(&vout, root_bo, 64ULL, &out_info);
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N2c reverse partial overlap ctx rejected");

        /* Explicit subviews partial overlap on runner_run_multi & runner_run */
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = sub_64a;  rin.data = sub_64a->host_ptr;  rin.byte_size = STATE_BYTES;
        rout.bo_opt = sub_128; rout.data = sub_128->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N2d partial overlap subviews runner_run_multi rejected");

        rc = litenpu_runner_run(runner, sub_64a->host_ptr, STATE_BYTES,
                                sub_128->host_ptr, STATE_BYTES, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N2e partial overlap subviews runner_run rejected");
    }

    /* N3. DEVICE_ONLY BO on state_in or state_out */
    {
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;

        init_raw_bo_view(&vin, do_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_context_bind_io(ctx, "state_in", &vin);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N3a DEVICE_ONLY bind_io rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N3a last_error");
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N3b DEVICE_ONLY in ctx rejected");
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N3c DEVICE_ONLY in sess rejected");

        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, do_bo, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N3d DEVICE_ONLY out sess rejected");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = do_bo;  rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_b;  rout.data = hv_b->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N3e DEVICE_ONLY runner_run_multi rejected");
    }

    /* N4. IMPORTED_DMABUF, ONCHIP, MODEL_OWNED, plain host buffer (bo == NULL), host_ptr == NULL,
     *     imported external BO & subview of imported BO */
    {
        litenpu_bo_t fake_dmabuf = *do_bo;
        litenpu_bo_t fake_model_owned = *hv_a;
        litenpu_bo_t fake_null_host = *hv_a;
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        uint8_t plain_in[STATE_BYTES];
        uint8_t plain_out[STATE_BYTES];

        memset(plain_in, 0, sizeof(plain_in));
        memset(plain_out, 0, sizeof(plain_out));

        /* IMPORTED_DMABUF */
        fake_dmabuf.memory_kind = (uint8_t)LITENPU_MEM_KIND_IMPORTED_DMABUF;
        fake_dmabuf.is_imported = 1u;
        init_raw_bo_view(&vin, &fake_dmabuf, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4a IMPORTED_DMABUF sess rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N4a last_error");
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = &fake_dmabuf; rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_b; rout.data = hv_b->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4b IMPORTED_DMABUF runner rejected");

        /* Synthetic ONCHIP (real litenpu_onchip_alloc tested in Part D below) */
        {
            litenpu_bo_t fake_onchip = *do_bo;
            fake_onchip.memory_kind = (uint8_t)LITENPU_MEM_KIND_ONCHIP;
            fake_onchip.partition   = (uint8_t)LITENPU_BO_ONCHIP;
            init_raw_bo_view(&vin, &fake_onchip, 0ULL, &in_info);
            init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
            rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
            CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
                  "N4c synthetic ONCHIP sess rejected");
            CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N4c last_error");
            rin.bo_opt = &fake_onchip; rin.data = NULL;
            rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
            CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
                  "N4d synthetic ONCHIP runner rejected");
        }

        /* MODEL_OWNED */
        fake_model_owned.memory_kind = (uint8_t)LITENPU_MEM_KIND_MODEL_OWNED;
        init_raw_bo_view(&vin, &fake_model_owned, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
              "N4e MODEL_OWNED sess rejected");
        rin.bo_opt = &fake_model_owned; rin.data = fake_model_owned.host_ptr;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
              "N4f MODEL_OWNED runner rejected");

        /* Plain host buffer (bo == NULL) */
        init_raw_bo_view(&vin, NULL, 0ULL, &in_info);
        vin.data = plain_in;
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_context_bind_io(ctx, "state_in", &vin);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4g plain host bind_io rejected");
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4h plain host sess rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N4h last_error");

        rin.bo_opt = NULL; rin.data = plain_in; rin.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4i plain host runner_run_multi rejected");

        rc = litenpu_runner_run(runner, plain_in, STATE_BYTES, plain_out, STATE_BYTES, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4j plain host runner_run rejected");

        /* host_ptr == NULL (both imported external & non-imported HOST_VISIBLE BO) */
        init_raw_bo_view(&vin, ext_null_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4k imported host_ptr==NULL sess rejected");

        fake_null_host.host_ptr = NULL;
        init_raw_bo_view(&vin, &fake_null_host, 0ULL, &in_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4l HOST_VISIBLE host_ptr==NULL sess rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N4l last_error");
        rin.bo_opt = &fake_null_host; rin.data = NULL;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4m HOST_VISIBLE host_ptr==NULL runner rejected");

        /* Imported external BO & subview of imported external BO */
        init_raw_bo_view(&vin, ext_valid_bo, 0ULL, &in_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4n imported external BO sess rejected");
        init_raw_bo_view(&vin, ext_sub, 0ULL, &in_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4o subview of imported BO sess rejected");
        rin.bo_opt = ext_sub; rin.data = ext_sub->host_ptr;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N4p subview of imported BO runner rejected");
    }

    /* N5. Async & Batch (with valid disjoint HOST_VISIBLE BOs -> UNSUPPORTED_OP, 0 HW jobs!) */
    {
        litenpu_tensor_view_t vin, vout;
        litenpu_batch_item_t  bitem;
        litenpu_parallel_item_t pitem;
        litenpu_runner_in_t   rin;
        litenpu_runner_out_t  rout;

        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);

        rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5a session_run_async rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N5a last_error");

        rc = litenpu_context_run_async(ctx, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5b context_run_async rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N5b last_error");

        memset(&bitem, 0, sizeof(bitem));
        bitem.inputs  = &vin;
        bitem.num_in  = 1u;
        bitem.outputs = &vout;
        bitem.num_out = 1u;
        rc = litenpu_session_run_batch(sess, &bitem, 1u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5c session_run_batch rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N5c last_error");

        rc = litenpu_context_run_batch(ctx, &bitem, 1u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5d context_run_batch rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N5d last_error");

        memset(&pitem, 0, sizeof(pitem));
        pitem.ctx     = ctx;
        pitem.inputs  = &vin;
        pitem.num_in  = 1u;
        pitem.outputs = &vout;
        pitem.num_out = 1u;
        rc = litenpu_run_parallel_group(&pitem, 1u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5e run_parallel_group rejected");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = hv_a;  rin.data = hv_a->host_ptr;  rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_b; rout.data = hv_b->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_submit_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &rreq);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5f runner_submit_async rejected");

        rc = litenpu_runner_prepare_async(runner, 0u, &rin, 1u, &rout, 1u, 0u, &rreq);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5g runner_prepare_async rejected");

        rc = litenpu_runner_prepare_batch_item(runner, 0u, &rin, 1u, &rout, 1u, 0u, &rreq);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5h runner_prepare_batch_item rejected");

        rc = litenpu_runner_run_batch_bo(runner, hv_a, STATE_BYTES, hv_b, STATE_BYTES, 1u, 0u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N5i runner_run_batch_bo rejected");
    }

    /* N6. Misaligned bo_offset, non-RAW layout, strided view, FP32 quant view, mismatched shape */
    {
        litenpu_tensor_view_t vin, vout;

        /* Misaligned bo_offset = 16 */
        init_raw_bo_view(&vin, root_bo, 16ULL, &in_info);
        init_raw_bo_view(&vout, root_bo, 256ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_ALIGNMENT, "N6a misaligned bo_offset=16 rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N6a last_error");

        /* Non-RAW layout: NHWC and LOGICAL */
        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        vin.layout = (uint8_t)LITENPU_IO_LAYOUT_NHWC;
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N6b NHWC layout rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N6b last_error");

        vin.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N6c LOGICAL layout rejected");

        /* Strided non-contiguous view */
        init_raw_bo_view(&vin, root_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        vin.byte_strides[0] = 32; /* contiguous would be 16 */
        vin.byte_strides[1] = 1;
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N6d strided view rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N6d last_error");

        /* FP32 quant view on INT8 state (even after warm valid runs!) */
        init_raw_bo_view(&vin, root_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N6e FP32 quant view rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N6e last_error");

        /* Mismatched shape ([4, 32] vs [8, 16], same byte count!) */
        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        vin.shape[0] = 4;
        vin.shape[1] = 32;
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_INVALID_ARG, "N6f mismatched shape rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N6f last_error");
    }

    /* N7. FORCE_CPU session + runner on valid stateful model -> UNSUPPORTED_OP, 0 HW jobs */
    {
        litenpu_session_cfg_t scfg;
        litenpu_session_t    *fsess = NULL;
        litenpu_runner_cfg_t  rcfg;
        litenpu_runner_t     *frunner = NULL;
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t   rin;
        litenpu_runner_out_t  rout;

        litenpu_session_cfg_init_default(&scfg);
        scfg.override_runner_cfg = true;
        scfg.fallback_policy     = LITENPU_FALLBACK_FORCE_CPU;
        CHECK_EQ_INT(litenpu_session_create(model, &scfg, &fsess), LITENPU_OK, "create FORCE_CPU sess");
        litenpu_runner_cfg_init_default(&rcfg);
        rcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, &rcfg, &frunner),
                     LITENPU_OK, "create FORCE_CPU runner");

        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_session_run(fsess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N7a FORCE_CPU session_run rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(fsess), "N7a last_error");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = hv_a;  rin.data = hv_a->host_ptr;  rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_b; rout.data = hv_b->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(frunner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N7b FORCE_CPU runner_run_multi rejected");

        litenpu_runner_destroy(frunner);
        litenpu_session_destroy(fsess);
    }

    CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs submitted across ALL Part A negatives");
    CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                 0ULL, "0 non-ring mem_sync64 across ALL Part A negatives");
    CHECK_EQ_U64(hv_a->pin_count, 0ULL, "hv_a pin_count == 0");
    CHECK_EQ_U64(hv_b->pin_count, 0ULL, "hv_b pin_count == 0");
    CHECK_EQ_U64(root_bo->pin_count, 0ULL, "root_bo pin_count == 0");

    CHECK_EQ_INT(litenpu_bo_free(dev, ext_sub), LITENPU_OK, "free ext_sub");
    CHECK_EQ_INT(litenpu_bo_free(dev, ext_valid_bo), LITENPU_OK, "free ext_valid_bo");
    CHECK_EQ_INT(litenpu_bo_free(dev, ext_null_bo), LITENPU_OK, "free ext_null_bo");
    CHECK_EQ_INT(litenpu_bo_free(dev, do_bo), LITENPU_OK, "free do_bo");
    CHECK_EQ_INT(litenpu_bo_free(dev, sub_128), LITENPU_OK, "free sub_128");
    CHECK_EQ_INT(litenpu_bo_free(dev, sub_64b), LITENPU_OK, "free sub_64b");
    CHECK_EQ_INT(litenpu_bo_free(dev, sub_64a), LITENPU_OK, "free sub_64a");
    CHECK_EQ_INT(litenpu_bo_free(dev, root_bo), LITENPU_OK, "free root_bo");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_b), LITENPU_OK, "free hv_b");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_a), LITENPU_OK, "free hv_a");
    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    dev = NULL;

    /* Part B: Shared-memory device for real IMPORTED_USERPTR negative */
    {
        litenpu_bo_t *up_bo = NULL;
        void         *up_ptr = NULL;
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t   rin;
        litenpu_runner_out_t  rout;

        CHECK(open_spy_device(false, 0u, CNN_FEATURES, true, &dev) == 0, "open shared spy dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model),
                     LITENPU_OK, "load single_state shared");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &hv_a), LITENPU_OK, "alloc hv_a");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &hv_b), LITENPU_OK, "alloc hv_b");
        CHECK(posix_memalign(&up_ptr, 64u, STATE_BYTES) == 0 && up_ptr != NULL, "alloc aligned userptr");
        memset(up_ptr, 0, STATE_BYTES);
        CHECK_EQ_INT(litenpu_bo_import_userptr(dev, LITENPU_BO_ARENA, up_ptr, STATE_BYTES, 0u, &up_bo),
                     LITENPU_OK, "import userptr BO");
        CHECK_EQ_INT((int)litenpu_bo_memory_kind(up_bo), (int)LITENPU_MEM_KIND_IMPORTED_USERPTR,
                     "up_bo kind == IMPORTED_USERPTR");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        init_raw_bo_view(&vin, up_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_context_bind_io(ctx, "state_in", &vin);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N8a IMPORTED_USERPTR bind_io rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N8a last_error");
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N8b IMPORTED_USERPTR in ctx rejected");
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N8c IMPORTED_USERPTR in sess rejected");

        init_raw_bo_view(&vin, hv_a, 0ULL, &in_info);
        init_raw_bo_view(&vout, up_bo, 0ULL, &out_info);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N8d IMPORTED_USERPTR out sess rejected");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = up_bo;  rin.data = up_bo->host_ptr;  rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_b;  rout.data = hv_b->host_ptr;  rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N8e IMPORTED_USERPTR runner_run_multi rejected");

        rc = litenpu_runner_run(runner, up_bo->host_ptr, STATE_BYTES,
                                hv_b->host_ptr, STATE_BYTES, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N8f IMPORTED_USERPTR runner_run rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on IMPORTED_USERPTR negatives");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on IMPORTED_USERPTR negatives");

        CHECK_EQ_INT(litenpu_bo_free(dev, up_bo), LITENPU_OK, "free up_bo");
        free(up_ptr);
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_b), LITENPU_OK, "free hv_b");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_a), LITENPU_OK, "free hv_a");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* Part C: Mutated multi-state v6 package (2 STATE_INOUT records -> UNSUPPORTED_OP, 0 HW jobs) */
    {
        litenpu_io_info_t  min0, min1, mout0, mout1;
        litenpu_bo_t      *b0 = NULL, *b1 = NULL, *b2 = NULL, *b3 = NULL;
        litenpu_tensor_view_t vins[2], vouts[2];
        litenpu_runner_in_t   rins[2];
        litenpu_runner_out_t  routs[2];

        CHECK(open_spy_device(true, 0u, CNN_FEATURES, true, &dev) == 0, "open spy dev multi-state");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, multi_state_pkg, multi_state_pkg_len, NULL, &model),
                     LITENPU_OK, "load mutated multi-state pkg");
        CHECK_EQ_U64(litenpu_model_num_inputs(model), 2ULL, "mutated pkg 2 inputs");
        CHECK_EQ_U64(litenpu_model_num_outputs(model), 2ULL, "mutated pkg 2 outputs");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &min0), LITENPU_OK, "min0");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 1u, &min1), LITENPU_OK, "min1");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &mout0), LITENPU_OK, "mout0");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 1u, &mout1), LITENPU_OK, "mout1");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &b0), LITENPU_OK, "b0");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &b1), LITENPU_OK, "b1");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &b2), LITENPU_OK, "b2");
        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &b3), LITENPU_OK, "b3");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        init_raw_bo_view(&vins[0], b0, 0ULL, &min0);
        init_raw_bo_view(&vins[1], b1, 0ULL, &min1);
        init_raw_bo_view(&vouts[0], b2, 0ULL, &mout0);
        init_raw_bo_view(&vouts[1], b3, 0ULL, &mout1);
        rc = litenpu_session_run(sess, vins, 2u, vouts, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N9a multi-state (>1) session_run rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N9a last_error");

        memset(rins, 0, sizeof(rins));
        memset(routs, 0, sizeof(routs));
        rins[0].bo_opt = b0;  rins[0].data = b0->host_ptr;  rins[0].byte_size = STATE_BYTES;
        rins[1].bo_opt = b1;  rins[1].data = b1->host_ptr;  rins[1].byte_size = STATE_BYTES;
        routs[0].bo_opt = b2; routs[0].data = b2->host_ptr; routs[0].byte_size = STATE_BYTES;
        routs[1].bo_opt = b3; routs[1].data = b3->host_ptr; routs[1].byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, rins, 2u, routs, 2u, &stats);
        CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "N9b multi-state (>1) runner_run_multi rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on multi-state negative");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on multi-state negative");

        CHECK_EQ_INT(litenpu_bo_free(dev, b3), LITENPU_OK, "free b3");
        CHECK_EQ_INT(litenpu_bo_free(dev, b2), LITENPU_OK, "free b2");
        CHECK_EQ_INT(litenpu_bo_free(dev, b1), LITENPU_OK, "free b1");
        CHECK_EQ_INT(litenpu_bo_free(dev, b0), LITENPU_OK, "free b0");
        litenpu_runner_destroy(runner);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    /* Part D: Real litenpu_onchip_alloc() BO on 64KB-onchip device -> rejected, 0 HW jobs */
    {
        litenpu_bo_t *oc_bo = NULL;
        litenpu_tensor_view_t vin, vout;
        litenpu_runner_in_t   rin;
        litenpu_runner_out_t  rout;

        CHECK(open_spy_device(true, 64u, CNN_FEATURES, true, &dev) == 0, "open 64KB onchip dev");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, oc64_pkg, oc64_pkg_len, NULL, &model),
                     LITENPU_OK, "load single_state_oc64");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "create sess");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "create ctx");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "create runner");

        CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, STATE_BYTES, &hv_b), LITENPU_OK, "alloc hv_b");
        CHECK_EQ_INT(litenpu_onchip_alloc(dev, 0u, STATE_BYTES, &oc_bo), LITENPU_OK, "alloc real oc_bo");

        jobs0 = get_jobs_submitted(dev);
        spy_reset();

        init_raw_bo_view(&vin, oc_bo, 0ULL, &in_info);
        init_raw_bo_view(&vout, hv_b, 0ULL, &out_info);
        rc = litenpu_context_bind_io(ctx, "state_in", &vin);
        CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
              "N10a real ONCHIP bind_io rejected");
        CHECK_NONEMPTY_STR(litenpu_context_last_error(ctx), "N10a last_error");
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &stats);
        CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
              "N10b real ONCHIP session_run rejected");
        CHECK_NONEMPTY_STR(litenpu_session_last_error(sess), "N10b last_error");

        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.bo_opt = oc_bo; rin.byte_size = STATE_BYTES;
        rout.bo_opt = hv_b; rout.data = hv_b->host_ptr; rout.byte_size = STATE_BYTES;
        rc = litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &stats);
        CHECK(rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_OP,
              "N10c real ONCHIP runner_run_multi rejected");

        CHECK_EQ_U64(get_jobs_submitted(dev), jobs0, "0 HW jobs on real ONCHIP negative");
        CHECK_EQ_U64(spy_count_non_ring_syncs(dev, LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV),
                     0ULL, "0 non-ring syncs on real ONCHIP negative");

        CHECK_EQ_INT(litenpu_bo_free(dev, oc_bo), LITENPU_OK, "free oc_bo");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_b), LITENPU_OK, "free hv_b");
        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        dev = NULL;
    }

    return 0;
}

int main(int argc, char **argv)
{
    uint8_t *s_pkg = NULL, *s_oc64_pkg = NULL, *s_init = NULL, *s_exp = NULL;
    uint8_t *m_pkg = NULL, *m_init = NULL, *m_xs = NULL, *m_ys = NULL, *m_exp = NULL;
    uint8_t *ms_neg_pkg = NULL;
    size_t   s_pkg_len = 0u, s_oc64_len = 0u, s_init_len = 0u, s_exp_len = 0u;
    size_t   m_pkg_len = 0u, m_init_len = 0u, m_xs_len = 0u, m_ys_len = 0u, m_exp_len = 0u;
    size_t   ms_neg_len = 0u;
    const char *mode;
    int rc = 0;

    if (argc != 12) {
        fprintf(stderr, "Usage: %s <mode> <s_pkg> <s_oc64_pkg> <s_init> <s_exp> <m_pkg> <m_init> <m_xs> <m_ys> <m_exp> <ms_neg_pkg>\n",
                argv[0]);
        return 2;
    }
    mode = argv[1];

    s_pkg      = read_file_all(argv[2], &s_pkg_len);
    s_oc64_pkg = read_file_all(argv[3], &s_oc64_len);
    s_init     = read_file_all(argv[4], &s_init_len);
    s_exp      = read_file_all(argv[5], &s_exp_len);
    m_pkg      = read_file_all(argv[6], &m_pkg_len);
    m_init     = read_file_all(argv[7], &m_init_len);
    m_xs       = read_file_all(argv[8], &m_xs_len);
    m_ys       = read_file_all(argv[9], &m_ys_len);
    m_exp      = read_file_all(argv[10], &m_exp_len);
    ms_neg_pkg = read_file_all(argv[11], &ms_neg_len);
    CHECK(s_pkg != NULL && s_oc64_pkg != NULL && s_init != NULL && s_exp != NULL &&
          m_pkg != NULL && m_init != NULL && m_xs != NULL && m_ys != NULL && m_exp != NULL &&
          ms_neg_pkg != NULL,
          "read all fixture files");
    CHECK_EQ_U64(s_init_len, STATE_BYTES, "s_init len == 128");
    CHECK_EQ_U64(s_exp_len, STATE_BYTES * PING_PONG_STEPS, "s_exp len == 128*16");
    CHECK_EQ_U64(m_init_len, STATE_BYTES, "m_init len == 128");
    CHECK_EQ_U64(m_xs_len, STATE_BYTES * PING_PONG_STEPS, "m_xs len == 128*16");
    CHECK_EQ_U64(m_ys_len, STATE_BYTES * PING_PONG_STEPS, "m_ys len == 128*16");
    CHECK_EQ_U64(m_exp_len, STATE_BYTES * PING_PONG_STEPS, "m_exp len == 128*16");

    CHECK(init_spy_ops() == 0, "init_spy_ops");

    if (strcmp(mode, "positive_distinct_vram") == 0) {
        rc = run_positive_distinct_bos(true, s_pkg, s_pkg_len, s_init, s_exp);
    } else if (strcmp(mode, "positive_distinct_shared") == 0) {
        rc = run_positive_distinct_bos(false, s_pkg, s_pkg_len, s_init, s_exp);
    } else if (strcmp(mode, "positive_same_root_vram") == 0) {
        rc = run_positive_same_root_subviews(true, s_pkg, s_pkg_len, s_init, s_exp);
    } else if (strcmp(mode, "positive_same_root_shared") == 0) {
        rc = run_positive_same_root_subviews(false, s_pkg, s_pkg_len, s_init, s_exp);
    } else if (strcmp(mode, "positive_multi_io") == 0) {
        rc = run_positive_multi_io(m_pkg, m_pkg_len, m_init, m_xs, m_ys, m_exp);
    } else if (strcmp(mode, "negative_matrix") == 0) {
        rc = run_negative_matrix(s_pkg, s_pkg_len, s_oc64_pkg, s_oc64_len,
                                 s_init, ms_neg_pkg, ms_neg_len);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        rc = 2;
    }

    free(ms_neg_pkg);
    free(m_exp);
    free(m_ys);
    free(m_xs);
    free(m_init);
    free(m_pkg);
    free(s_exp);
    free(s_init);
    free(s_oc64_pkg);
    free(s_pkg);
    return rc;
}
"""


def _build_harness(work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = work_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    harness_c = work_dir / "test_d2a_2_harness.c"
    harness_c.write_text(_HARNESS_C, encoding="utf-8")
    bin_path = work_dir / "test_d2a_2_harness"

    env = get_tool_env()
    cc = _find_cc(env.get("PATH"))
    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    all_srcs = [*common_srcs, *mock_srcs, harness_c]

    cflags = [
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        f"-I{get_driver_include_dir()}",
        f"-I{get_driver_internal_include_dir()}",
        f"-I{get_driver_common_dir()}",
        f"-I{_REPO_ROOT / 'software' / 'include'}",
    ]

    def _compile_one(src: Path) -> Path:
        obj = obj_dir / f"{src.stem}.o"
        cmd = [cc, *cflags, "-c", str(src), "-o", str(obj)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"C99 compile failed for {src.name}:\nCMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return obj

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        objs = list(pool.map(_compile_one, all_srcs))

    link_cmd = [cc, *[str(o) for o in objs], "-lm", "-lpthread", "-o", str(bin_path)]
    proc = subprocess.run(link_cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"C99 link failed:\nCMD: {' '.join(link_cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return bin_path


class TestD2A2StateInOutRuntime(unittest.TestCase):
    """D2A.2 + L1.4b C99 runtime admission, ping-pong direct-IO, and range-sync tests."""

    harness_bin: Path
    fixtures: _Fixtures

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls.fixtures = _compile_fixtures(_WORK_ROOT / "fixtures")
        cls.harness_bin = _build_harness(_WORK_ROOT)

    def _run_mode(self, mode: str) -> None:
        fx = self.fixtures
        cmd = [
            str(self.harness_bin),
            mode,
            str(fx.single_pkg),
            str(fx.single_oc64_pkg),
            str(fx.single_init_state),
            str(fx.single_exp_states),
            str(fx.multi_pkg),
            str(fx.multi_init_state),
            str(fx.multi_xs),
            str(fx.multi_exp_ys),
            str(fx.multi_exp_states),
            str(fx.multi_state_neg_pkg),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            self.fail(
                f"D2A.2 C harness failed in mode={mode!r} (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    def test_positive_16step_ping_pong_distinct_bos_vram(self) -> None:
        self._run_mode("positive_distinct_vram")

    def test_positive_16step_ping_pong_distinct_bos_shared(self) -> None:
        self._run_mode("positive_distinct_shared")

    def test_positive_16step_ping_pong_same_root_subviews_vram(self) -> None:
        self._run_mode("positive_same_root_vram")

    def test_positive_16step_ping_pong_same_root_subviews_shared(self) -> None:
        self._run_mode("positive_same_root_shared")

    def test_positive_16step_ping_pong_multi_io_named_binding(self) -> None:
        self._run_mode("positive_multi_io")

    def test_negative_admission_matrix_zero_hw_jobs(self) -> None:
        self._run_mode("negative_matrix")


if __name__ == "__main__":
    unittest.main()
