#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2A WP L1.3: `STATE_INOUT` v0 compiler, C validator, clean-room emulator, and mockplan tests.

Verifies ADR-0018 end-to-end across:
  1. Explicit `--state-inout IN=OUT` CLI and `compile_onnx_to_package(..., state_inout=...)` API.
  2. Single `V6IoRecord(direction=LP_IO_DIR_STATE_INOUT=2)` emission with zero v6 wire changes,
     passing the real C99 `litenpu_plan_validator` + `litenpu_plan_loader` + `litenpu_reloc_binding`.
  3. 16-step ping-pong stateful execution matching a pure NumPy integer reference 0-ULP in both
     clean-room `compiler/emulator.py` and mechanical `test/harness/mock_plan_runtime.py`.
  4. Strict negative rejections in compiler, clean-room emulator, and mockplan runtime.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_RAW,
    IO_PREPACK_NONE,
    get_build_dir,
)
from litenpu.compiler import cli as compiler_cli
from litenpu.compiler import layout_normalize as ln
from litenpu.compiler import packer
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from test.harness import mock_plan_runtime as mpr
from test.harness.validator_sources import _validator_sources


_BUILD_DIR = get_build_dir("verify", "stage2a", "l1_3_state_inout")
_INCLUDE_DIR = _REPO_ROOT / "driver" / "include" / "internal"
_LOADER_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"
_BINDING_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"
_PROBE_SRC = _REPO_ROOT / "test" / "c_fixtures" / "v6_loader_probe.c"


# C Plan Validator Probe Helpers -------------------------------------------------------------------

def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        if not gcc:
            raise AssertionError("host gcc is required for C plan validator probe")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv


def _compile_v6_loader_probe() -> Path:
    cc = _find_cc()
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    probe_bin = _BUILD_DIR / "v6_loader_probe_l1_3"
    cflags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(_INCLUDE_DIR)]
    validator_sources = _validator_sources(_REPO_ROOT)
    compile_steps = (
        (_BUILD_DIR / "litenpu_plan_loader.o", _LOADER_SRC),
        *((_BUILD_DIR / f"{src.stem}.o", src) for src in validator_sources),
        (_BUILD_DIR / "litenpu_reloc_binding.o", _BINDING_SRC),
        (_BUILD_DIR / "v6_loader_probe.o", _PROBE_SRC),
    )
    for obj, src in compile_steps:
        cmd = [*cc, *cflags, "-c", str(src), "-o", str(obj)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"C99 compile failed for {src.name}:\n{proc.stdout}{proc.stderr}")
    link_cmd = [
        *cc,
        *[str(obj) for obj, _ in compile_steps],
        "-o",
        str(probe_bin),
    ]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"probe link failed:\n{proc.stdout}{proc.stderr}")
    return probe_bin


def _pack_bindings(bindings: list[tuple[int, int, int, int]]) -> bytes:
    out = bytearray()
    for valid, space_id, base64, window in bindings:
        out += struct.pack(
            "<BBHIQQ",
            int(valid) & 0xFF,
            int(space_id) & 0xFF,
            0,
            0,
            int(base64) & 0xFFFFFFFFFFFFFFFF,
            int(window) & 0xFFFFFFFFFFFFFFFF,
        )
    return bytes(out)


def _default_slot_bindings(parsed: ps.ParsedPackage) -> list[tuple[int, int, int, int]]:
    slot_spaces = (
        int(AddrSpaceID.INPUT),
        int(AddrSpaceID.WEIGHTS),
        int(AddrSpaceID.LUT),
        int(AddrSpaceID.AUX_KV),
        int(AddrSpaceID.ARENA),
        int(AddrSpaceID.OUTPUT),
        int(AddrSpaceID.ARENA),
    )
    out: list[tuple[int, int, int, int]] = []
    for slot in range(len(parsed.buffers)):
        sp = slot_spaces[slot] if slot < len(slot_spaces) else int(AddrSpaceID.ARENA)
        out.append((1, sp, 0x100000000 + slot * 0x01000000, 0x00100000 + slot * 0x00100000))
    return out


def _run_c_validator(
    probe_bin: Path,
    pkg_bytes: bytes,
    parsed: ps.ParsedPackage,
    hw_config: HardwareConfig,
) -> dict[str, str]:
    bindings = _default_slot_bindings(parsed)
    header = struct.pack(
        "<12I3Q",
        len(pkg_bytes),
        1,  # geom_present
        int(hw_config.feature_mask) & 0xFFFFFFFF,
        0,  # expect_load_rc == LITENPU_OK
        0,  # admission_check
        0,
        len(bindings),
        1,  # apply_check
        0,  # expect_apply_rc == LITENPU_OK
        0,  # expected_patch_present
        0,
        0,
        0,
        0,
        0,
    )
    payload = bytearray(header)
    payload += pkg_bytes
    payload += parsed.hw_geometry.pack()
    payload += _pack_bindings(bindings)
    proc = subprocess.run(
        [str(probe_bin)],
        input=bytes(payload),
        capture_output=True,
        timeout=120,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise AssertionError(f"v6_loader_probe exited {proc.returncode}:\n{stdout}\n{stderr}")
    fields = dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)
    return fields


# Synthetic Pure-HW Stateful ONNX Builders ---------------------------------------------------------

def _scalar_init(name: str, val: float | int, np_dtype: np.dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(val, dtype=np_dtype), name=name)


def _make_sparse_int8_weights(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Small integer weights in {-1, 0, 1} so exact INT8 matmul avoids saturation collapse."""
    rng = np.random.default_rng(seed)
    w = rng.integers(-1, 2, size=shape, dtype=np.int8)
    # Keep each output column sparse (at most 3 non-zeros) for lively 16-step dynamics.
    mask = rng.random(shape) < 0.25
    w = (w * mask).astype(np.int8)
    for col in range(shape[1]):
        if not np.any(w[:, col] != 0):
            w[col % shape[0], col] = np.int8(1 if (col % 2 == 0) else -1)
    return w


def _build_stateful_recurrent_onnx(
    *,
    rows: int = 4,
    cols: int = 16,
    state_in_cols: int | None = None,
    state_out_cols: int | None = None,
    state_in_dtype: int = TensorProto.INT8,
    state_out_dtype: int = TensorProto.INT8,
    state_in_scale: float = 1.0,
    state_out_scale: float = 1.0,
    state_in_zp: int = 0,
    state_out_zp: int = 0,
    state_in_float_boundary: bool = False,
    state_out_float_boundary: bool = False,
    input_order: tuple[str, str] = ("x", "state_in"),
    output_order: tuple[str, str] = ("y", "state_out"),
    seed: int = 7,
) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray]:
    """Build pure-HW INT8 QDQ stateful graph:
      tmp       = MatMul(x, W1)
      state_out = Add(state_in, tmp)
      y         = MatMul(state_out, W2)
    with exact integer scale=1.0, zp=0 for 0-ULP integer reference matching.
    """
    s_in_c = cols if state_in_cols is None else int(state_in_cols)
    s_out_c = cols if state_out_cols is None else int(state_out_cols)
    w1 = _make_sparse_int8_weights((cols, s_in_c), seed=seed)
    w2 = _make_sparse_int8_weights((s_out_c, cols), seed=seed + 101)

    zp_in_dt = np.uint8 if state_in_dtype == TensorProto.UINT8 else np.int8
    zp_out_dt = np.uint8 if state_out_dtype == TensorProto.UINT8 else np.int8

    inits = [
        _scalar_init("s_unit", 1.0, np.float32),
        _scalar_init("zp_i8_0", 0, np.int8),
        _scalar_init("s_state_in", float(state_in_scale), np.float32),
        _scalar_init("zp_state_in", int(state_in_zp), zp_in_dt),
        _scalar_init("s_state_out", float(state_out_scale), np.float32),
        _scalar_init("zp_state_out", int(state_out_zp), zp_out_dt),
        numpy_helper.from_array(w1, name="W1_q"),
        numpy_helper.from_array(w2, name="W2_q"),
    ]
    nodes: list[onnx.NodeProto] = []

    # x -> DQ -> MatMul(W1) -> Q -> DQ -> tmp_dq
    nodes.extend([
        helper.make_node("DequantizeLinear", ["x", "s_unit", "zp_i8_0"], ["x_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["W1_q", "s_unit", "zp_i8_0"], ["w1_dq"], name="dq_w1"),
        helper.make_node("MatMul", ["x_dq", "w1_dq"], ["tmp_fp"], name="matmul_1"),
        helper.make_node("QuantizeLinear", ["tmp_fp", "s_unit", "zp_i8_0"], ["tmp_q"], name="q_tmp"),
        helper.make_node("DequantizeLinear", ["tmp_q", "s_unit", "zp_i8_0"], ["tmp_dq"], name="dq_tmp"),
    ])

    # state_in entry (native INT8/UINT8 or FP32 boundary quantize for negative test)
    if state_in_float_boundary:
        nodes.extend([
            helper.make_node("QuantizeLinear", ["state_in", "s_state_in", "zp_state_in"], ["state_in_q"], name="q_sin"),
            helper.make_node("DequantizeLinear", ["state_in_q", "s_state_in", "zp_state_in"], ["state_in_dq"], name="dq_sin"),
        ])
    else:
        nodes.append(
            helper.make_node("DequantizeLinear", ["state_in", "s_state_in", "zp_state_in"], ["state_in_dq"], name="dq_sin")
        )

    # state_out = Add(state_in_dq, tmp_dq) -> Q (optional trailing projection if s_out_c != s_in_c)
    nodes.append(helper.make_node("Add", ["state_in_dq", "tmp_dq"], ["add_fp"], name="add_state"))
    if s_out_c == s_in_c:
        state_q_name = "state_out_q" if state_out_float_boundary else "state_out"
        nodes.append(
            helper.make_node("QuantizeLinear", ["add_fp", "s_state_out", "zp_state_out"], [state_q_name], name="q_sout")
        )
    else:
        w_proj = _make_sparse_int8_weights((s_in_c, s_out_c), seed=seed + 202)
        inits.append(numpy_helper.from_array(w_proj, name="Wproj_q"))
        state_q_name = "state_out_q" if state_out_float_boundary else "state_out"
        nodes.extend([
            helper.make_node("QuantizeLinear", ["add_fp", "s_unit", "zp_i8_0"], ["add_q"], name="q_add"),
            helper.make_node("DequantizeLinear", ["add_q", "s_unit", "zp_i8_0"], ["add_dq"], name="dq_add"),
            helper.make_node("DequantizeLinear", ["Wproj_q", "s_unit", "zp_i8_0"], ["wproj_dq"], name="dq_wproj"),
            helper.make_node("MatMul", ["add_dq", "wproj_dq"], ["sproj_fp"], name="matmul_sproj"),
            helper.make_node("QuantizeLinear", ["sproj_fp", "s_state_out", "zp_state_out"], [state_q_name], name="q_sout"),
        ])

    if state_out_float_boundary:
        nodes.append(
            helper.make_node("DequantizeLinear", ["state_out_q", "s_state_out", "zp_state_out"], ["state_out"], name="dq_sout")
        )
        sout_dq_src = "state_out"
    else:
        nodes.append(
            helper.make_node("DequantizeLinear", ["state_out", "s_state_out", "zp_state_out"], ["state_out_dq"], name="dq_sout_use")
        )
        sout_dq_src = "state_out_dq"

    # y = MatMul(state_out, W2) -> Q -> y (native INT8)
    nodes.extend([
        helper.make_node("DequantizeLinear", ["W2_q", "s_unit", "zp_i8_0"], ["w2_dq"], name="dq_w2"),
        helper.make_node("MatMul", [sout_dq_src, "w2_dq"], ["y_fp"], name="matmul_2"),
        helper.make_node("QuantizeLinear", ["y_fp", "s_unit", "zp_i8_0"], ["y"], name="q_y"),
    ])

    in_vis = {
        "x": helper.make_tensor_value_info("x", TensorProto.INT8, [rows, cols]),
        "state_in": helper.make_tensor_value_info(
            "state_in",
            TensorProto.FLOAT if state_in_float_boundary else state_in_dtype,
            [rows, s_in_c],
        ),
    }
    out_vis = {
        "y": helper.make_tensor_value_info("y", TensorProto.INT8, [rows, cols]),
        "state_out": helper.make_tensor_value_info(
            "state_out",
            TensorProto.FLOAT if state_out_float_boundary else state_out_dtype,
            [rows, s_out_c],
        ),
    }
    graph = helper.make_graph(
        nodes,
        "stateful_recurrent_int8_raw",
        [in_vis[nm] for nm in input_order],
        [out_vis[nm] for nm in output_order],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model, w1, w2


def _build_single_io_stateful_onnx(rows: int = 4, cols: int = 16, seed: int = 19) -> tuple[onnx.ModelProto, np.ndarray]:
    """Single-IO stateful model: `state_out = MatMul(state_in, W)` (same layer reads slot 0 & writes slot 5 at offset 0)."""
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
        "single_io_stateful_gemm",
        [helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols])],
        [helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model, w


def _build_read_state_in_after_state_out_onnx(
    rows: int = 4,
    cols: int = 16,
    seed: int = 31,
) -> tuple[onnx.ModelProto, np.ndarray]:
    """DAG where step 0 writes `state_out = state_in + x` and step 1 still reads `state_in`: `y = state_in @ W`.

    Tests strict slot-0 (`state_in`) vs slot-5 (`state_out`) isolation at the shared offset `S`.
    """
    w = _make_sparse_int8_weights((cols, cols), seed=seed)
    inits = [
        _scalar_init("s_unit", 1.0, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(w, name="W_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s_unit", "zp_0"], ["x_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["state_in", "s_unit", "zp_0"], ["sin_dq"], name="dq_sin"),
        helper.make_node("Add", ["sin_dq", "x_dq"], ["sout_fp"], name="add_sout"),
        helper.make_node("QuantizeLinear", ["sout_fp", "s_unit", "zp_0"], ["state_out"], name="q_sout"),
        helper.make_node("DequantizeLinear", ["W_q", "s_unit", "zp_0"], ["w_dq"], name="dq_w"),
        helper.make_node("MatMul", ["sin_dq", "w_dq"], ["y_fp"], name="matmul_y_from_sin"),
        helper.make_node("QuantizeLinear", ["y_fp", "s_unit", "zp_0"], ["y"], name="q_y"),
    ]
    graph = helper.make_graph(
        nodes,
        "state_in_read_after_state_out_write",
        [
            helper.make_tensor_value_info("x", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols]),
        ],
        [
            helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("y", TensorProto.INT8, [rows, cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model, w


def _build_nchw_4d_stateful_onnx(seed: int = 43) -> onnx.ModelProto:
    """4D NCHW Conv2D stateful graph (requires NCHW->NHWC layout transform -> must be rejected)."""
    w = _make_sparse_int8_weights((16, 16), seed=seed).reshape(16, 16, 1, 1)
    inits = [
        _scalar_init("s_unit", 1.0, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(w, name="W_conv"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["state_in", "s_unit", "zp_0"], ["sin_dq"], name="dq_sin"),
        helper.make_node("DequantizeLinear", ["W_conv", "s_unit", "zp_0"], ["w_dq"], name="dq_w"),
        helper.make_node("Conv", ["sin_dq", "w_dq"], ["conv_fp"], name="conv_state", kernel_shape=[1, 1]),
        helper.make_node("QuantizeLinear", ["conv_fp", "s_unit", "zp_0"], ["state_out"], name="q_sout"),
    ]
    graph = helper.make_graph(
        nodes,
        "nchw_4d_stateful_conv",
        [helper.make_tensor_value_info("state_in", TensorProto.INT8, [1, 16, 2, 2])],
        [helper.make_tensor_value_info("state_out", TensorProto.INT8, [1, 16, 2, 2])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _mutate_add_second_state_record(pkg_bytes: bytes) -> bytes:
    """Build a valid-CRC v6 package containing 2 `LP_IO_DIR_STATE_INOUT` records for negative tests."""
    parsed = ps.parse_v6_package(pkg_bytes, validate=True)
    ch = pp.unpack_constants_header(parsed.constants)
    c = parsed.constants
    weights = c[ch.weights_offset:ch.weights_offset + ch.weights_size]
    epilogue = c[ch.epilogue_offset:ch.epilogue_offset + ch.epilogue_size]
    params = c[ch.params_offset:ch.params_offset + ch.params_size]
    aux = c[ch.aux_offset:ch.aux_offset + ch.aux_size]
    op_records = c[ch.op_records_offset:ch.op_records_offset + ch.op_records_size]
    io_records = list(pp.unpack_v6_io_records(c[ch.io_records_offset:ch.io_records_offset + ch.io_records_size]))
    state_rec = next(r for r in io_records if int(r.direction) == int(IO_DIR_STATE_INOUT))
    dup_rec = pp.V6IoRecord(
        direction=int(IO_DIR_STATE_INOUT),
        dtype=int(state_rec.dtype),
        zp=int(state_rec.zp),
        ndim=int(state_rec.ndim),
        arena_offset=int(state_rec.arena_offset),
        byte_size=int(state_rec.byte_size),
        row_stride_bytes=int(state_rec.row_stride_bytes),
        scale=float(state_rec.scale),
        shape0=int(state_rec.shape0),
        shape1=int(state_rec.shape1),
        shape2=int(state_rec.shape2),
        shape3=int(state_rec.shape3),
        name="state_dup",
        layout=int(IO_LAYOUT_RAW),
        prepack_kind=int(IO_PREPACK_NONE),
    )
    io_records.append(dup_rec)
    new_consts, _ = pp.build_constants_image(
        weights=weights,
        epilogue=epilogue,
        params=params,
        aux=aux,
        op_records=op_records,
        io_records=pp.pack_v6_io_records(io_records),
        record_count=int(ch.record_count),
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
        flags=int(old_plan.flags),
        schema_version=int(old_plan.schema_version),
        hw_geometry=parsed.hw_geometry,
        required_features=int(parsed.required_features),
        pkg_flags=int(parsed.header.flags),
    )
    return ps.build_v6_package(new_plan)


# Test Suite ---------------------------------------------------------------------------------------

class TestStateInoutCompilerAndRuntimes(unittest.TestCase):
    """End-to-end L1.3 contract tests for `STATE_INOUT` v0."""

    probe_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.hw_cfg = HardwareConfig(features=HWFeature.CNN)
        cls.probe_bin = _compile_v6_loader_probe()

    def _assert_c_validator_ok(self, compiled: packer.CompiledPackage, hw_cfg: HardwareConfig) -> None:
        fields = _run_c_validator(self.probe_bin, compiled.pkg_bytes, compiled.parsed_package, hw_cfg)
        self.assertEqual(fields.get("result"), "PASS", fields)
        self.assertEqual(int(fields["load_rc"]), 0, fields)
        self.assertEqual(int(fields["diag_code"]), 0, fields)
        self.assertEqual(int(fields["apply_rc"]), 0, fields)

    def test_multi_io_stateful_compile_cli_c_validator_and_16_step_ping_pong_0ulp(self) -> None:
        model, w1, w2 = _build_stateful_recurrent_onnx(rows=4, cols=16, seed=7)
        compiled_tuple = packer.compile_onnx_to_package(
            model,
            hw_config=self.hw_cfg,
            state_inout=("state_in", "state_out"),
            strict_hw=True,
        )
        compiled_str = packer.compile_onnx_to_package(
            model,
            hw_config=self.hw_cfg,
            state_inout="state_in=state_out",
            strict_hw=True,
        )
        self.assertEqual(compiled_tuple.pkg_bytes, compiled_str.pkg_bytes)

        # CLI compile parity (`--state-inout state_in=state_out`).
        with tempfile.TemporaryDirectory(dir=str(_BUILD_DIR)) as tmpdir:
            model_path = Path(tmpdir) / "recurrent.onnx"
            pkg_path = Path(tmpdir) / "recurrent.pkg.bin"
            meta_path = Path(tmpdir) / "recurrent.meta.json"
            onnx.save(model, str(model_path))
            rc = compiler_cli.main([
                "--model", str(model_path),
                "--output", str(pkg_path),
                "--features", "CNN",
                "--state-inout", "state_in=state_out",
                "--meta-json", str(meta_path),
                "--strict-hw",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            cli_pkg = pkg_path.read_bytes()
            self.assertEqual(cli_pkg, compiled_tuple.pkg_bytes)
            cli_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertIsNotNone(cli_meta["state_inout"])
            self.assertEqual(cli_meta["state_inout"]["input_name"], "state_in")
            self.assertEqual(cli_meta["state_inout"]["output_name"], "state_out")
            self.assertEqual(cli_meta["state_inout"]["io_record_name"], "state_in")
            self.assertEqual(cli_meta["state_inout"]["input_slot"], 0)
            self.assertEqual(cli_meta["state_inout"]["output_slot"], 5)
            self.assertEqual(cli_meta["state_inout"]["byte_size"], 64)

        # Inspect v6 package contract invariants.
        parsed = compiled_tuple.parsed_package
        self.assertIsNotNone(parsed)
        self.assertEqual(int(parsed.plan_header.num_inputs), 2)
        self.assertEqual(int(parsed.plan_header.num_outputs), 2)
        self.assertEqual(int(parsed.plan_header.num_io), 3)

        io_recs = compiled_tuple.header.io_records
        self.assertEqual(len(io_recs), 3)
        state_recs = [r for r in io_recs if int(r.direction) == int(IO_DIR_STATE_INOUT)]
        self.assertEqual(len(state_recs), 1)
        srec = state_recs[0]
        self.assertEqual(int(srec.direction), 2)
        self.assertEqual(int(srec.layout), int(IO_LAYOUT_RAW))
        self.assertEqual(int(srec.prepack_kind), int(IO_PREPACK_NONE))
        self.assertEqual(int(srec.byte_size), 64)
        self.assertEqual(int(srec.row_stride_bytes), 16)
        self.assertEqual(int(srec.arena_offset) % 64, 0)
        self.assertEqual(srec.name, "state_in")

        # Verify shared-offset IN=OUT pairing across slot 0 (INPUT) and slot 5 (OUTPUT).
        in_state_tensors = [
            t for t in parsed.tensors
            if len(t.spans) == 1
            and int(t.spans[0].buffer_slot) == 0
            and int(t.spans[0].byte_offset) == int(srec.arena_offset)
        ]
        out_state_tensors = [
            t for t in parsed.tensors
            if len(t.spans) == 1
            and int(t.spans[0].buffer_slot) == 5
            and int(t.spans[0].byte_offset) == int(srec.arena_offset)
        ]
        self.assertEqual(len(in_state_tensors), 1)
        self.assertEqual(len(out_state_tensors), 1)
        self.assertEqual(parsed.names[int(in_state_tensors[0].name_ref)], "state_in")
        self.assertEqual(parsed.names[int(out_state_tensors[0].name_ref)], "state_out")
        self.assertEqual(int(in_state_tensors[0].layout_kind), int(ps.LayoutKind.RAW))
        self.assertEqual(int(out_state_tensors[0].layout_kind), int(ps.LayoutKind.RAW))

        # C plan validator + loader + reloc binding must accept with 0 errors.
        self._assert_c_validator_ok(compiled_tuple, self.hw_cfg)

        # 16-step ping-pong bit-exact (0-ULP) parity: NumPy == Emulator == MockPlan.
        emu = GoldenTileEmulator(compiled_tuple.pkg_bytes, hw_config=self.hw_cfg)
        self.assertTrue(emu.has_state_inout)
        self.assertEqual(emu.state_in_name, "state_in")
        self.assertEqual(emu.state_out_name, "state_out")

        rng = np.random.default_rng(2026)
        ref_state = rng.integers(-12, 13, size=(4, 16), dtype=np.int8)
        emu_state = ref_state.copy()
        mock_state = ref_state.copy()

        for step in range(16):
            x_t = rng.integers(-10, 11, size=(4, 16), dtype=np.int8)
            # Pure NumPy integer reference (exact scale=1, zp=0).
            tmp_ref = np.clip(x_t.astype(np.int32) @ w1.astype(np.int32), -128, 127).astype(np.int8)
            ref_state_next = np.clip(
                ref_state.astype(np.int32) + tmp_ref.astype(np.int32), -128, 127
            ).astype(np.int8)
            y_ref = np.clip(ref_state_next.astype(np.int32) @ w2.astype(np.int32), -128, 127).astype(np.int8)

            # Clean-room emulator (alternate dict vs positional every other step).
            if step % 2 == 0:
                emu_outs = emu.run_multi({"x": x_t, "state_in": emu_state})
            else:
                emu_outs = emu.run_multi([x_t, emu_state])
            self.assertIn("y", emu_outs)
            self.assertIn("state_out", emu_outs)
            emu_y = emu_outs["y"].reshape(4, 16)
            emu_state_next = emu_outs["state_out"]
            self.assertEqual(emu_state_next.shape, (4, 16))
            self.assertEqual(emu_state_next.dtype, np.int8)

            # Mechanical MockPlan runtime (alternate dict vs positional every other step).
            if step % 2 == 0:
                mock_res = mpr.run_mock_plan(
                    compiled_tuple.pkg_bytes,
                    {"x": x_t, "state_in": mock_state},
                    hw_config=self.hw_cfg,
                )
            else:
                mock_res = mpr.run_mock_plan(
                    compiled_tuple.pkg_bytes,
                    [x_t, mock_state],
                    hw_config=self.hw_cfg,
                )
            mock_by_name = mock_res.output_by_name
            self.assertIn("y", mock_by_name)
            self.assertIn("state_out", mock_by_name)
            mock_y = mock_by_name["y"].reshape(4, 16)
            mock_state_next = mock_by_name["state_out"].reshape(4, 16)
            self.assertEqual(mock_res.metadata["state_inout"]["input_name"], "state_in")
            self.assertEqual(mock_res.metadata["state_inout"]["output_name"], "state_out")

            np.testing.assert_array_equal(emu_y, y_ref, err_msg=f"step {step} emu y mismatch")
            np.testing.assert_array_equal(emu_state_next, ref_state_next, err_msg=f"step {step} emu state mismatch")
            np.testing.assert_array_equal(mock_y, y_ref, err_msg=f"step {step} mock y mismatch")
            np.testing.assert_array_equal(mock_state_next, ref_state_next, err_msg=f"step {step} mock state mismatch")
            np.testing.assert_array_equal(emu_state_next, mock_state_next, err_msg=f"step {step} emu!=mock state")

            ref_state = ref_state_next
            emu_state = emu_state_next
            mock_state = mock_state_next

    def test_single_io_stateful_shared_offset_zero_and_16_step_ping_pong(self) -> None:
        model, w = _build_single_io_stateful_onnx(rows=4, cols=16, seed=19)
        hw_base = HardwareConfig(features=HWFeature.CORE_BASE)
        compiled = packer.compile_onnx_to_package(
            model,
            hw_config=hw_base,
            state_inout=("state_in", "state_out"),
            strict_hw=True,
        )
        self.assertEqual(len(compiled.header.io_records), 1)
        srec = compiled.header.io_records[0]
        self.assertEqual(int(srec.direction), int(IO_DIR_STATE_INOUT))
        self.assertEqual(int(srec.arena_offset), 0)
        self.assertEqual(int(srec.byte_size), 64)
        self._assert_c_validator_ok(compiled, hw_base)

        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_base)
        rng = np.random.default_rng(77)
        ref_s = rng.integers(-16, 17, size=(4, 16), dtype=np.int8)
        emu_s = ref_s.copy()
        mock_s = ref_s.copy()
        for step in range(16):
            ref_next = np.clip(ref_s.astype(np.int32) @ w.astype(np.int32), -128, 127).astype(np.int8)
            emu_next = emu.run(emu_s) if (step % 2 == 0) else emu.run_multi({"state_in": emu_s})["state_out"]
            mock_next = mpr.run_mock_plan(compiled.pkg_bytes, mock_s, hw_config=hw_base).output.reshape(4, 16)
            np.testing.assert_array_equal(emu_next, ref_next)
            np.testing.assert_array_equal(mock_next, ref_next)
            ref_s, emu_s, mock_s = ref_next, emu_next, mock_next

    def test_interleaved_io_order_and_read_state_in_after_state_out_write(self) -> None:
        # 1. Interleaved signature: inputs=[state_in, x], outputs=[y, state_out]
        model_il, w1, w2 = _build_stateful_recurrent_onnx(
            rows=4,
            cols=16,
            input_order=("state_in", "x"),
            output_order=("y", "state_out"),
            seed=23,
        )
        compiled_il = packer.compile_onnx_to_package(
            model_il,
            hw_config=self.hw_cfg,
            state_inout=("state_in", "state_out"),
            strict_hw=True,
        )
        dirs = [int(r.direction) for r in compiled_il.header.io_records]
        self.assertEqual(dirs, [int(IO_DIR_OUTPUT), int(IO_DIR_STATE_INOUT), int(IO_DIR_INPUT)])
        self._assert_c_validator_ok(compiled_il, self.hw_cfg)

        emu_il = GoldenTileEmulator(compiled_il.pkg_bytes, hw_config=self.hw_cfg)
        rng = np.random.default_rng(91)
        x0 = rng.integers(-8, 9, size=(4, 16), dtype=np.int8)
        s0 = rng.integers(-8, 9, size=(4, 16), dtype=np.int8)
        tmp = np.clip(x0.astype(np.int32) @ w1.astype(np.int32), -128, 127).astype(np.int8)
        s1_ref = np.clip(s0.astype(np.int32) + tmp.astype(np.int32), -128, 127).astype(np.int8)
        y0_ref = np.clip(s1_ref.astype(np.int32) @ w2.astype(np.int32), -128, 127).astype(np.int8)

        # Positional order must be [state_in, x] -> outputs [y, state_out]!
        emu_out = emu_il.run_multi([s0, x0])
        mock_out = mpr.run_mock_plan(compiled_il.pkg_bytes, [s0, x0], hw_config=self.hw_cfg)
        np.testing.assert_array_equal(emu_out["y"].reshape(4, 16), y0_ref)
        np.testing.assert_array_equal(emu_out["state_out"], s1_ref)
        np.testing.assert_array_equal(mock_out.outputs[0].reshape(4, 16), y0_ref)
        np.testing.assert_array_equal(mock_out.outputs[1].reshape(4, 16), s1_ref)

        # 2. DAG reading state_in AFTER state_out is written (proves slot 0 vs slot 5 isolation in emulator!).
        model_iso, w_iso = _build_read_state_in_after_state_out_onnx(rows=4, cols=16, seed=31)
        compiled_iso = packer.compile_onnx_to_package(
            model_iso,
            hw_config=self.hw_cfg,
            state_inout=("state_in", "state_out"),
            strict_hw=True,
        )
        self._assert_c_validator_ok(compiled_iso, self.hw_cfg)
        emu_iso = GoldenTileEmulator(compiled_iso.pkg_bytes, hw_config=self.hw_cfg)
        iso_s_ref = np.clip(s0.astype(np.int32) + x0.astype(np.int32), -128, 127).astype(np.int8)
        iso_y_ref = np.clip(s0.astype(np.int32) @ w_iso.astype(np.int32), -128, 127).astype(np.int8)
        iso_emu = emu_iso.run_multi({"x": x0, "state_in": s0})
        iso_mock = mpr.run_mock_plan(compiled_iso.pkg_bytes, {"x": x0, "state_in": s0}, hw_config=self.hw_cfg)
        np.testing.assert_array_equal(iso_emu["state_out"], iso_s_ref)
        np.testing.assert_array_equal(iso_emu["y"].reshape(4, 16), iso_y_ref)
        np.testing.assert_array_equal(iso_mock.output_by_name["state_out"].reshape(4, 16), iso_s_ref)
        np.testing.assert_array_equal(iso_mock.output_by_name["y"].reshape(4, 16), iso_y_ref)

    def test_negative_compile_rejections(self) -> None:
        model_ok, _, _ = _build_stateful_recurrent_onnx(rows=4, cols=16, seed=7)

        # 1. Two state pairs (Python API + CLI).
        with self.assertRaisesRegex(ValueError, "at most one"):
            packer.compile_onnx_to_package(
                model_ok,
                hw_config=self.hw_cfg,
                state_inout=[("state_in", "state_out"), ("x", "y")],
            )
        with self.assertRaisesRegex(ValueError, "at most one"):
            packer.compile_onnx_to_package(
                model_ok,
                hw_config=self.hw_cfg,
                state_inout=("state_in=state_out", "x=y"),
            )
        with tempfile.TemporaryDirectory(dir=str(_BUILD_DIR)) as tmpdir:
            mpath = Path(tmpdir) / "m.onnx"
            opath = Path(tmpdir) / "m.pkg.bin"
            onnx.save(model_ok, str(mpath))
            rc = compiler_cli.main([
                "--model", str(mpath),
                "--output", str(opath),
                "--state-inout", "state_in=state_out",
                "--state-inout", "x=y",
                "--quiet",
            ])
            self.assertNotEqual(rc, 0)
            self.assertFalse(opath.exists())

        # 2. Malformed pair syntax.
        for bad_spec in ("state_in_no_eq", "=state_out", "state_in=", "a=b=c"):
            with self.assertRaises(ValueError):
                packer.compile_onnx_to_package(model_ok, hw_config=self.hw_cfg, state_inout=bad_spec)

        # 3. Unknown tensor names.
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "not found in graph inputs"):
            packer.compile_onnx_to_package(
                model_ok, hw_config=self.hw_cfg, state_inout=("no_such_in", "state_out"),
            )
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "not found in graph outputs"):
            packer.compile_onnx_to_package(
                model_ok, hw_config=self.hw_cfg, state_inout=("state_in", "no_such_out"),
            )

        # 4. Mismatched shape.
        model_bad_shape, _, _ = _build_stateful_recurrent_onnx(
            rows=4, cols=16, state_in_cols=16, state_out_cols=32, seed=11,
        )
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "shape mismatch"):
            packer.compile_onnx_to_package(
                model_bad_shape, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )

        # 5. Mismatched dtype.
        model_bad_dt, _, _ = _build_stateful_recurrent_onnx(
            rows=4, cols=16, state_in_dtype=TensorProto.INT8, state_out_dtype=TensorProto.UINT8,
            state_out_zp=128, seed=13,
        )
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "dtype mismatch"):
            packer.compile_onnx_to_package(
                model_bad_dt, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )

        # 6. Mismatched scale / quant on state pair.
        model_bad_scale, _, _ = _build_stateful_recurrent_onnx(
            rows=4, cols=16, state_in_scale=1.0, state_out_scale=0.5, seed=15,
        )
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "quant mismatch"):
            packer.compile_onnx_to_package(
                model_bad_scale, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )

        # 7. Boundary FP32 quant/dequant on state input / state output.
        model_fp_in, _, _ = _build_stateful_recurrent_onnx(
            rows=4, cols=16, state_in_float_boundary=True, seed=17,
        )
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "boundary quantization"):
            packer.compile_onnx_to_package(
                model_fp_in, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )
        model_fp_out, _, _ = _build_stateful_recurrent_onnx(
            rows=4, cols=16, state_out_float_boundary=True, seed=17,
        )
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "boundary dequantization"):
            packer.compile_onnx_to_package(
                model_fp_out, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )

        # 8. Layout transform on state (4D NCHW -> IO_LAYOUT_NCHW != RAW).
        model_nchw = _build_nchw_4d_stateful_onnx(seed=43)
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "layout transform"):
            packer.compile_onnx_to_package(
                model_nchw, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )

        # 9. Non-contiguous padded-row state (cols=8 with tile_n=16 -> PADDED_ROW / IM2COL).
        model_padded, _ = _build_single_io_stateful_onnx(rows=4, cols=8, seed=29)
        with self.assertRaises(ln.LayoutNormalizeError):
            packer.compile_onnx_to_package(
                model_padded, hw_config=self.hw_cfg, state_inout=("state_in", "state_out"),
            )

        # 10. CPU fallback layer present (ELEMWISE_ADD requires POINTWISE; CORE_BASE forces CPU fallback).
        hw_core_only = HardwareConfig(features=HWFeature.CORE_BASE)
        with self.assertRaisesRegex(ln.LayoutNormalizeError, "pure-HW"):
            packer.compile_onnx_to_package(
                model_ok, hw_config=hw_core_only, state_inout=("state_in", "state_out"),
            )

    def test_negative_emulator_and_mockplan_rejections(self) -> None:
        model_ok, _, _ = _build_stateful_recurrent_onnx(rows=4, cols=16, seed=7)
        compiled = packer.compile_onnx_to_package(
            model_ok,
            hw_config=self.hw_cfg,
            state_inout=("state_in", "state_out"),
            strict_hw=True,
        )
        x_ok = np.zeros((4, 16), dtype=np.int8)
        s_ok = np.zeros((4, 16), dtype=np.int8)

        # 1. Multi-state package (>1 STATE_INOUT records) rejected by BOTH emulator and mockplan.
        multi_state_pkg = _mutate_add_second_state_record(compiled.pkg_bytes)
        with self.assertRaisesRegex(ValueError, "at most one STATE_INOUT"):
            GoldenTileEmulator(multi_state_pkg, hw_config=self.hw_cfg)
        with self.assertRaises(ps.PlanValidationError):
            mpr.run_mock_plan(multi_state_pkg, [x_ok, s_ok, s_ok], hw_config=self.hw_cfg)

        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=self.hw_cfg)

        # 2. Missing state binding rejected by BOTH emulator and mockplan.
        with self.assertRaises(ValueError):
            emu.run(x_ok)
        with self.assertRaises(KeyError):
            emu.run_multi({"x": x_ok})
        with self.assertRaises(mpr.MockPlanRuntimeError):
            mpr.run_mock_plan(compiled.pkg_bytes, {"x": x_ok}, hw_config=self.hw_cfg)

        # 3. State dtype mismatch rejected by BOTH emulator and mockplan.
        s_bad_u8 = np.zeros((4, 16), dtype=np.uint8)
        s_bad_f32 = np.zeros((4, 16), dtype=np.float32)
        for bad_s in (s_bad_u8, s_bad_f32):
            with self.assertRaisesRegex(ValueError, "dtype mismatch"):
                emu.run_multi({"x": x_ok, "state_in": bad_s})
            with self.assertRaisesRegex(mpr.MockPlanRuntimeError, "dtype mismatch"):
                mpr.run_mock_plan(compiled.pkg_bytes, {"x": x_ok, "state_in": bad_s}, hw_config=self.hw_cfg)

        # 4. State shape mismatch (same byte count 64B as (2,32) AND wrong byte count (2,16)) rejected by BOTH.
        for bad_shape in ((2, 32), (2, 16)):
            s_bad_shp = np.zeros(bad_shape, dtype=np.int8)
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                emu.run_multi({"x": x_ok, "state_in": s_bad_shp})
            with self.assertRaisesRegex(mpr.MockPlanRuntimeError, "shape mismatch"):
                mpr.run_mock_plan(compiled.pkg_bytes, {"x": x_ok, "state_in": s_bad_shp}, hw_config=self.hw_cfg)


if __name__ == "__main__":
    unittest.main()
