#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT2+PF2 WP RW-3.1a + RW-3.1b unit tests: internal pure-HW TILE_BLOCKED_OUT -> TILE_BLOCKED_IN.

Verifies ADR-0026 §3 / Plan §3.7.3 RW-3.1a + RW-3.1b end-to-end across:
  1. Real multi-layer ONNX M=32 (`m32`) chained GEMM (`GEMM1 -> GEMM2`) and 1-to-N fan-out
     (`GEMM1 -> {GEMM2a, GEMM2b}`) compiled with `internal_tile_blocked='auto'` vs
     `internal_tile_blocked='off'` (row-major baseline) on BOTH DDR internal roots and
     ONCHIP internal roots (`onchip_io_staging='off'` and `'auto'`), plus mixed slot 4
     ONCHIP + slot 6 DDR sibling.
  2. Strict contract invariants:
     - Producer emits `LayerFlags.TILE_BLOCKED_OUT`, consumer(s) emit `LayerFlags.TILE_BLOCKED_IN`.
     - Zero extra `COPY_2D` descriptors for internal tile-blocked roots.
     - Zero `LayoutKind.TILED_BLOCKED (2)` tensors anywhere in the plan (`RAW` or `ONCHIP` only).
     - External graph-IO (slot 0 `INPUT` and slot 5 `OUTPUT`) strictly row-major `IO_LAYOUT_RAW`.
     - Emitted `TILE_BLOCKED` descriptors satisfy physical row contiguity (`out_row_stride == tile_n`
       and `in_row_stride == tile_k`, i.e., `row_stride == row_bytes`) required by RW-3.2
       `TensorDMAAXI` cross-row coalescing.
  3. Real freestanding 5-module C99 `litenpu_plan_validator` (`-std=c99 -Wall -Wextra -Werror`,
     full-config `CHECK_DESC_CONFIG`, admission check, width-32 relocation apply): 0 errors.
  4. 0-ULP bit-exact parity across clean-room `GoldenTileEmulator` and mechanical
     `MockPlanRuntime` vs row-major baseline (including 3-layer chain with middle layer carrying
     both `TILE_BLOCKED_IN` and `TILE_BLOCKED_OUT`, partial tail `M=33` overlap regression,
     multi-K-chunk, `FUSED_LUT`, spatial `Conv2D -> 1x1 Conv2D`, and `compiler/cli.py`).
  5. Negative & fallback matrix:
     - `M == 1` stays row-major (`m_eq_1_stays_row_major`).
     - Hybrid CPU-fallback consumer (`ARGMAX` or `W4` without `LOWBIT`) stays row-major.
     - `STATE_INOUT` excluded from tile-blocked & ONCHIP (`HOST_VISIBLE`-only, 0-ULP ping-pong).
     - Optional strict tile-M / tile-K alignment gating (`tile_blocked_require_aligned_m/k`).
     - External host tile-blocked IO views rejected across placement, layout normalize, emitter,
       emulator, and mock runtime (including non-contiguous `row_stride != row_bytes`).
     - `LayoutKind.TILED_BLOCKED (2)` rejected across compiler, emulator, mock runtime, and C99 validator.
     - `K/TK` scatter `COPY_2D` and `extra_copy_descriptors > 0` rejected across all layers.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import struct
import sys
import unittest
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_RAW,
    AddrSpaceID,
    DMAOpSubMode,
    DType,
    DescOpcode,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import _plan_contract_gen as pg  # noqa: E402
from litenpu.compiler import cli as compiler_cli  # noqa: E402
from litenpu.compiler import packer  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_emitter as pe  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator, V6PackageError  # noqa: E402
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph  # noqa: E402
from litenpu.compiler.ir import LayerIR, TensorIR  # noqa: E402
from litenpu.compiler.layout_normalize import (  # noqa: E402
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_ARENA_DDR,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    LayoutNormalizeError,
    layout_normalize_full,
)
from litenpu.compiler.lowering import lower_graph_ir  # noqa: E402
from litenpu.compiler.lowering_context import LoweringContext, make_lowering_ir  # noqa: E402
from litenpu.compiler.passes.activation_placement import (  # noqa: E402
    ActivationPlacementError,
    ActivationPlacementPolicy,
    ActivationRole,
    PlacementBufferSlot,
    StagingCopySpec,
    StagingDirection,
    TileBlockedRootDecision,
    plan_activation_placement,
    reject_scatter_copy2d_request,
    tile_blocked_alloc_bytes,
    validate_external_io_view,
)
from litenpu.compiler.passes.layout_normalize import (  # noqa: E402
    prepare_activation_placement,
    validate_activation_placement_for_ir,
)
from test.harness import mock_plan_runtime as mpr  # noqa: E402
from test.test_l2_2b_onchip_staging_emitter import (  # noqa: E402
    _compile_c99_validator_probe,
    _decode_desc_fields,
    _hw_xcku5p_128k,
    _run_c99_validator,
    _step_descriptors,
    _step_relocs,
)


_BUILD_DIR = Path(get_build_dir("verify", "rt2", "rw3_1_internal_tile_blocked"))


# ONNX Model & Sample Builders ---------------------------------------------------------------------

def _scalar_init(name: str, val: float | int, np_dtype: np.dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(val, dtype=np_dtype), name=name)


def _make_samples(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x_uni = rng.integers(-48, 49, size=(int(rows), int(cols)), dtype=np.int8)
    pat = np.array([-128, 127, 0, -1, 1, -64, 63, -127], dtype=np.int8)
    total = int(rows) * int(cols)
    x_bnd = pat[np.arange(total) % len(pat)].reshape(int(rows), int(cols)).copy()
    return x_uni, x_bnd


def _build_chained_gemm_onnx(
    m_rows: int,
    dims: tuple[int, ...],
    *,
    name: str = "chained_gemm_qdq",
    seed: int = 101,
) -> onnx.ModelProto:
    """Build an N-layer QDQ MatMul chain ``X[M, d0] -> H0[M, d1] -> ... -> Y[M, dN]``."""
    assert len(dims) >= 3
    rng = np.random.default_rng(int(seed))
    inits: list[onnx.TensorProto] = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
    ]
    nodes: list[onnx.NodeProto] = []
    cur = "X"
    for idx in range(len(dims) - 1):
        k_c, n_c = int(dims[idx]), int(dims[idx + 1])
        w_name = f"W{idx}_q"
        inits.append(
            numpy_helper.from_array(
                rng.integers(-24, 25, size=(k_c, n_c), dtype=np.int8),
                name=w_name,
            )
        )
        out_name = "Y" if idx == len(dims) - 2 else f"H{idx}"
        nodes.extend([
            helper.make_node("DequantizeLinear", [cur, "s_act", "zp_0"], [f"{cur}_dq_{idx}"]),
            helper.make_node("DequantizeLinear", [w_name, "s_w", "zp_0"], [f"{w_name}_dq"]),
            helper.make_node("MatMul", [f"{cur}_dq_{idx}", f"{w_name}_dq"], [f"{out_name}_fp"], name=f"gemm{idx}"),
            helper.make_node("QuantizeLinear", [f"{out_name}_fp", "s_act", "zp_0"], [out_name]),
        ])
        cur = out_name
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("X", TensorProto.INT8, [int(m_rows), int(dims[0])])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [int(m_rows), int(dims[-1])])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_fanout_chained_gemm_onnx(
    m_rows: int = 32,
    k_in: int = 128,
    h_dim: int = 128,
    n_out: int = 64,
    *,
    seed: int = 202,
) -> onnx.ModelProto:
    """Build 1-to-N internal fan-out: ``GEMM1(X -> H) -> {GEMM2a(H -> Ya), GEMM2b(H -> Yb)}``."""
    rng = np.random.default_rng(int(seed))
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(rng.integers(-24, 25, size=(k_in, h_dim), dtype=np.int8), name="W0_q"),
        numpy_helper.from_array(rng.integers(-24, 25, size=(h_dim, n_out), dtype=np.int8), name="W1a_q"),
        numpy_helper.from_array(rng.integers(-24, 25, size=(h_dim, n_out), dtype=np.int8), name="W1b_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"]),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H_fp"], name="gemm1"),
        helper.make_node("QuantizeLinear", ["H_fp", "s_act", "zp_0"], ["H"]),
        helper.make_node("DequantizeLinear", ["H", "s_act", "zp_0"], ["H_dq"]),
        helper.make_node("DequantizeLinear", ["W1a_q", "s_w", "zp_0"], ["W1a_dq"]),
        helper.make_node("MatMul", ["H_dq", "W1a_dq"], ["Ya_fp"], name="gemm2a"),
        helper.make_node("QuantizeLinear", ["Ya_fp", "s_act", "zp_0"], ["Ya"]),
        helper.make_node("DequantizeLinear", ["W1b_q", "s_w", "zp_0"], ["W1b_dq"]),
        helper.make_node("MatMul", ["H_dq", "W1b_dq"], ["Yb_fp"], name="gemm2b"),
        helper.make_node("QuantizeLinear", ["Yb_fp", "s_act", "zp_0"], ["Yb"]),
    ]
    graph = helper.make_graph(
        nodes,
        "rw31_fanout_gemm_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, k_in])],
        [
            helper.make_tensor_value_info("Ya", TensorProto.INT8, [m_rows, n_out]),
            helper.make_tensor_value_info("Yb", TensorProto.INT8, [m_rows, n_out]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_fused_lut_chained_gemm_onnx(
    m_rows: int = 32,
    cols: int = 64,
    *,
    seed: int = 303,
) -> onnx.ModelProto:
    """Build ``GEMM1 -> Sigmoid (FUSED_LUT) -> GEMM2`` for internal tile-blocked LUT handoff."""
    rng = np.random.default_rng(int(seed))
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="W0_q"),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="W1_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"]),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H0_fp"], name="gemm1"),
        helper.make_node("QuantizeLinear", ["H0_fp", "s_act", "zp_0"], ["H0"]),
        helper.make_node("DequantizeLinear", ["H0", "s_act", "zp_0"], ["H0_dq"]),
        helper.make_node("Sigmoid", ["H0_dq"], ["H1_fp"], name="sig1"),
        helper.make_node("QuantizeLinear", ["H1_fp", "s_act", "zp_0"], ["H1"]),
        helper.make_node("DequantizeLinear", ["H1", "s_act", "zp_0"], ["H1_dq"]),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"]),
        helper.make_node("MatMul", ["H1_dq", "W1_dq"], ["Y_fp"], name="gemm2"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "rw31_fused_lut_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, cols])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_spatial_conv_to_1x1_onnx(
    *,
    h: int = 8,
    w: int = 4,
    c_in: int = 32,
    c_mid: int = 64,
    c_out: int = 32,
    seed: int = 404,
) -> onnx.ModelProto:
    """Build ``Conv2D(3x3, spatial_im2col) -> Conv2D(1x1)`` with ``M = h*w = 32``."""
    rng = np.random.default_rng(int(seed))
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(rng.integers(-16, 17, size=(c_mid, c_in, 3, 3), dtype=np.int8), name="Wc0"),
        numpy_helper.from_array(rng.integers(-16, 17, size=(c_out, c_mid, 1, 1), dtype=np.int8), name="Wc1"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["Wc0", "s_w", "zp_0"], ["Wc0_dq"]),
        helper.make_node("Conv", ["X_dq", "Wc0_dq"], ["H_fp"], name="conv3x3", kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("QuantizeLinear", ["H_fp", "s_act", "zp_0"], ["H"]),
        helper.make_node("DequantizeLinear", ["H", "s_act", "zp_0"], ["H_dq"]),
        helper.make_node("DequantizeLinear", ["Wc1", "s_w", "zp_0"], ["Wc1_dq"]),
        helper.make_node("Conv", ["H_dq", "Wc1_dq"], ["Y_fp"], name="conv1x1", kernel_shape=[1, 1]),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "rw31_spatial_conv_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [1, c_in, h, w])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [1, c_out, h, w])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_hybrid_cpu_consumer_onnx(
    m_rows: int = 32,
    cols: int = 64,
    *,
    seed: int = 505,
) -> onnx.ModelProto:
    """Build ``GEMM1 -> {GEMM2 (HW), ArgMax (CPU fallback)}`` so H must stay row-major."""
    rng = np.random.default_rng(int(seed))
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="W0_q"),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="W1_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"]),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H_fp"], name="gemm1"),
        helper.make_node("QuantizeLinear", ["H_fp", "s_act", "zp_0"], ["H"]),
        helper.make_node("DequantizeLinear", ["H", "s_act", "zp_0"], ["H_dq"]),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"]),
        helper.make_node("MatMul", ["H_dq", "W1_dq"], ["Y_fp"], name="gemm2"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"]),
        helper.make_node("ArgMax", ["H_dq"], ["IDX"], name="cpu_argmax", axis=1, keepdims=1),
    ]
    graph = helper.make_graph(
        nodes,
        "rw31_hybrid_argmax_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, cols])],
        [
            helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, cols]),
            helper.make_tensor_value_info("IDX", TensorProto.INT64, [m_rows, 1]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_state_inout_with_internal_chain_onnx(
    m_rows: int = 32,
    cols: int = 64,
    *,
    seed: int = 606,
) -> onnx.ModelProto:
    """Stateful model: ``X -> GEMM1 -> H (internal TB) -> GEMM2 -> Y`` + ``state_out = state_in + H2``."""
    rng = np.random.default_rng(int(seed))
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="W0_q"),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="W1_q"),
        numpy_helper.from_array(rng.integers(-24, 25, size=(cols, cols), dtype=np.int8), name="Ws_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["state_in", "s_act", "zp_0"], ["S_dq"]),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"]),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H_fp"], name="gemm1"),
        helper.make_node("QuantizeLinear", ["H_fp", "s_act", "zp_0"], ["H"]),
        helper.make_node("DequantizeLinear", ["H", "s_act", "zp_0"], ["H_dq"]),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"]),
        helper.make_node("MatMul", ["H_dq", "W1_dq"], ["Y_fp"], name="gemm2"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"]),
        helper.make_node("DequantizeLinear", ["Ws_q", "s_w", "zp_0"], ["Ws_dq"]),
        helper.make_node("MatMul", ["H_dq", "Ws_dq"], ["Hs_fp"], name="gemm_s"),
        helper.make_node("QuantizeLinear", ["Hs_fp", "s_act", "zp_0"], ["Hs"]),
        helper.make_node("DequantizeLinear", ["Hs", "s_act", "zp_0"], ["Hs_dq"]),
        helper.make_node("Add", ["Hs_dq", "S_dq"], ["S_next_fp"], name="state_add"),
        helper.make_node("QuantizeLinear", ["S_next_fp", "s_act", "zp_0"], ["state_out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "rw31_state_inout_chain_qdq",
        [
            helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, cols]),
            helper.make_tensor_value_info("state_in", TensorProto.INT8, [m_rows, cols]),
        ],
        [
            helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, cols]),
            helper.make_tensor_value_info("state_out", TensorProto.INT8, [m_rows, cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


# Mutation & Contract Verification Helpers ---------------------------------------------------------

def _fnv1a64(data: bytes) -> int:
    h = int(pg.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(pg.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _mutate_v6_section(pkg_bytes: bytes, section_id: int, mutator) -> bytes:
    bad = bytearray(pkg_bytes)
    dir_off, entry_size = struct.unpack_from("<2I", bad, 72)
    (section_count,) = struct.unpack_from("<I", bad, 16)
    (total_size,) = struct.unpack_from("<I", bad, 12)
    for idx in range(section_count):
        eoff = dir_off + idx * entry_size
        sid, _flags, sec_off, sec_size, _align, _crc, _res, _hash = struct.unpack_from(
            "<HHIIIIIQ", bad, eoff
        )
        if int(sid) != int(section_id):
            continue
        payload = bytearray(bad[sec_off : sec_off + sec_size])
        mutator(payload)
        bad[sec_off : sec_off + sec_size] = payload
        struct.pack_into("<I", bad, eoff + 16, zlib.crc32(bytes(payload)) & 0xFFFFFFFF)
        struct.pack_into("<Q", bad, eoff + 24, _fnv1a64(bytes(payload)))
        struct.pack_into(
            "<I", bad, 28, zlib.crc32(bytes(bad[128:total_size])) & 0xFFFFFFFF
        )
        return bytes(bad)
    raise AssertionError(f"section_id={section_id} not found")


def _rebuild_with_mutated_op_record(parsed: ps.ParsedPackage, step_idx: int, **updates) -> bytes:
    hdr = pp.unpack_constants_header(parsed.constants)
    op_raw = parsed.constants[hdr.op_records_offset : hdr.op_records_offset + hdr.op_records_size]
    ops = list(pp.unpack_op_records(op_raw, int(hdr.record_count)))
    ops[step_idx] = replace(ops[step_idx], **updates)
    new_const = bytearray(parsed.constants)
    new_op_raw = pp.pack_op_records(ops)
    new_const[hdr.op_records_offset : hdr.op_records_offset + len(new_op_raw)] = new_op_raw
    return ps.build_v6_package(replace(parsed.plan, constants=bytes(new_const)))


def _nonzero_bo_bases(parsed: ps.ParsedPackage) -> tuple[int, ...]:
    return tuple(0x00100000 + slot * 0x00200000 for slot in range(len(parsed.buffers)))


def _count_copy2d_descriptors(parsed: ps.ParsedPackage) -> int:
    count = 0
    for off in range(0, len(parsed.templates), 64):
        info = _decode_desc_fields(HWTileDesc.unpack(parsed.templates[off : off + 64]))
        if (
            info["opcode"] == int(DescOpcode.TILE)
            and info["op_mode"] == int(HWOpMode.DMA_2D_OP)
            and info["dma_submode"] == int(DMAOpSubMode.COPY_2D)
        ):
            count += 1
    return count


def _assert_rw31_package_invariants(
    tc: unittest.TestCase,
    probe_bin: Path,
    pkg_bytes: bytes,
    parsed: ps.ParsedPackage,
    hw: HardwareConfig,
    *,
    slot4_onchip: bool,
    expected_copy2d_descriptors: int,
    expected_tb_out_steps: tuple[int, ...],
    expected_tb_in_steps: tuple[int, ...],
    expected_external_io_layout: int = int(IO_LAYOUT_RAW),
) -> dict[str, str]:
    """Assert RW-3.1/RW-3.2 invariants, external IO row-major, 0 TILED_BLOCKED, and C99 validator."""
    # 1. Zero LayoutKind.TILED_BLOCKED (2) tensors anywhere in the plan.
    for ti, t in enumerate(parsed.tensors):
        tc.assertNotEqual(
            int(t.layout_kind),
            int(ps.LayoutKind.TILED_BLOCKED),
            f"tensor[{ti}] emitted forbidden LayoutKind.TILED_BLOCKED (2)",
        )

    # 2. External graph IO (slot 0 INPUT / slot 5 OUTPUT) strictly row-major host-visible.
    ch = pp.unpack_constants_header(parsed.constants)
    tc.assertEqual(int(ch.record_count), len(parsed.steps))
    io_records = pp.unpack_v6_io_records(
        parsed.constants[ch.io_records_offset : ch.io_records_offset + ch.io_records_size],
        count=int(parsed.plan_header.num_io),
    )
    for rec in io_records:
        tc.assertEqual(int(rec.layout), expected_external_io_layout)
        tc.assertIn(int(rec.direction), (int(IO_DIR_INPUT), int(IO_DIR_OUTPUT), int(IO_DIR_STATE_INOUT)))
    for t_idx in mpr.plan_input_tensor_indices(parsed):
        t = parsed.tensors[t_idx]
        tc.assertEqual(int(t.spans[0].buffer_slot), BUFFER_SLOT_INPUT)
        tc.assertEqual(int(t.layout_kind), int(ps.LayoutKind.RAW))
    for t_idx in mpr.plan_output_tensor_indices(parsed):
        t = parsed.tensors[t_idx]
        tc.assertEqual(int(t.spans[0].buffer_slot), BUFFER_SLOT_OUTPUT)
        tc.assertEqual(int(t.layout_kind), int(ps.LayoutKind.RAW))

    # 3. Exact COPY_2D count (0 extra copy descriptors for internal tile-blocked roots).
    tc.assertEqual(_count_copy2d_descriptors(parsed), expected_copy2d_descriptors)

    # 4. Exact OpRecord LayerFlags & RW-3.2 physical row contiguity (`row_stride == row_bytes`)!
    ops = pp.unpack_op_records(
        parsed.constants[ch.op_records_offset : ch.op_records_offset + ch.op_records_size],
        int(ch.record_count),
    )
    actual_tb_out: list[int] = []
    actual_tb_in: list[int] = []
    for s_idx, op in enumerate(ops):
        fl = int(op.layer_flags)
        has_out = (fl & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        has_in = (fl & int(LayerFlags.TILE_BLOCKED_IN)) != 0
        if has_out:
            actual_tb_out.append(s_idx)
            tc.assertNotIn(int(op.output_slot), (BUFFER_SLOT_INPUT, BUFFER_SLOT_OUTPUT))
        if has_in:
            actual_tb_in.append(s_idx)
            tc.assertNotIn(int(op.input_slot), (BUFFER_SLOT_INPUT, BUFFER_SLOT_OUTPUT))

        step_descs = _step_descriptors(parsed, s_idx)
        for desc in step_descs:
            d_info = _decode_desc_fields(desc)
            q_bf = hwd.unpack_field_word("quant_cfg", int(desc.quant_cfg))
            f_bf = hwd.unpack_field_word("flags", int(desc.flags))
            tb_in_bit = int(q_bf["tile_blocked_in"])
            if has_out and d_info["op_mode"] == int(HWOpMode.GEMM):
                # RW-3.2 physical row contiguity: out_row_stride == tile_n (row_bytes)!
                tc.assertEqual(
                    d_info["out_row_stride"],
                    int(hw.tile_n),
                    f"step {s_idx} TILE_BLOCKED_OUT out_row_stride={d_info['out_row_stride']} != tile_n={hw.tile_n}",
                )
            if has_in and d_info["op_mode"] == int(HWOpMode.GEMM):
                # RW-3.2 physical row contiguity: tile_blocked_in == 1 & in_row_stride == tile_k (row_bytes)!
                tc.assertEqual(tb_in_bit, 1, f"step {s_idx} missing quant_cfg.tile_blocked_in=1")
                tc.assertEqual(
                    d_info["in_row_stride"],
                    int(hw.tile_k),
                    f"step {s_idx} TILE_BLOCKED_IN in_row_stride={d_info['in_row_stride']} != tile_k={hw.tile_k}",
                )
                tc.assertNotIn(d_info["in_space"], (int(AddrSpaceID.INPUT), int(AddrSpaceID.OUTPUT)))
            else:
                tc.assertEqual(tb_in_bit, 0, f"step {s_idx} unexpectedly set tile_blocked_in=1")
            if has_out or has_in:
                tc.assertGreater(int(f_bf["m_valid"]), 0)

    tc.assertEqual(tuple(actual_tb_out), expected_tb_out_steps)
    tc.assertEqual(tuple(actual_tb_in), expected_tb_in_steps)

    # 5. Real freestanding 5-module C99 litenpu_plan_validator + loader + reloc_binding: 0 errors!
    c_out = _run_c99_validator(
        probe_bin,
        pkg_bytes,
        hw,
        parsed=parsed,
        slot4_onchip=slot4_onchip,
        check_desc_config=True,
        admission_check=True,
        apply_check=True,
    )
    tc.assertEqual(int(c_out["load_rc"]), int(ps.LP_ERR_OK), f"C99 validator failed: {c_out}")
    tc.assertEqual(int(c_out["diag_code"]), int(ps.LP_ERR_OK), f"C99 validator diag: {c_out}")
    tc.assertEqual(int(c_out["admission_rc"]), int(ps.LP_ERR_OK), f"C99 admission failed: {c_out}")
    tc.assertEqual(int(c_out["apply_rc"]), int(ps.LP_ERR_OK), f"C99 reloc apply failed: {c_out}")
    return c_out


def _assert_multi_0ulp(
    tc: unittest.TestCase,
    ref: dict[str, np.ndarray],
    got: dict[str, np.ndarray],
    *,
    label: str,
) -> None:
    tc.assertEqual(set(ref.keys()), set(got.keys()), f"{label}: output key mismatch")
    for k in sorted(ref.keys()):
        a = np.asarray(ref[k]).reshape(-1)
        b = np.asarray(got[k]).reshape(-1)
        tc.assertEqual(a.dtype, b.dtype, f"{label}[{k}]: dtype mismatch")
        np.testing.assert_array_equal(a, b, err_msg=f"{label}[{k}]: non-zero ULP mismatch")


# Test Suite ---------------------------------------------------------------------------------------

class TestRW31InternalTileBlocked(unittest.TestCase):
    probe_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe_bin = _compile_c99_validator_probe()

    # 1. M=32 Chained GEMM (`GEMM1 -> GEMM2`): DDR & ONCHIP, C99 Validator, RW-3.2 Contiguity, 0-ULP

    def test_01_m32_chained_gemm_ddr_and_onchip_0ulp_and_rw32_contiguity(self) -> None:
        model = _build_chained_gemm_onnx(32, (128, 128, 64), name="rw31_m32_chain2", seed=101)
        samples = _make_samples(32, 128, seed=1001)

        for label, oc_bytes, staging_mode, exp_copy2d, exp_out_steps, exp_in_steps in (
            ("ddr_internal", 0, "off", 0, (0,), (1,)),
            ("onchip_staged_io", 128 * 1024, "auto", 1, (1,), (2,)),
        ):
            with self.subTest(mode=label):
                hw = _hw_xcku5p_128k(onchip_bytes=oc_bytes)
                slot4_oc = staging_mode != "off"

                tb_res = packer.compile_onnx_to_package(
                    model,
                    hw_config=hw,
                    onchip_io_staging=staging_mode,
                    internal_tile_blocked="auto",
                    strict_hw=True,
                )
                rm_res = packer.compile_onnx_to_package(
                    model,
                    hw_config=hw,
                    onchip_io_staging=staging_mode,
                    internal_tile_blocked="off",
                    strict_hw=True,
                )

                # Deterministic compilation.
                tb_repeat = packer.compile_onnx_to_package(
                    model,
                    hw_config=hw,
                    onchip_io_staging=staging_mode,
                    internal_tile_blocked="auto",
                    strict_hw=True,
                )
                self.assertEqual(tb_res.pkg_bytes, tb_repeat.pkg_bytes)

                # Verify metadata & zero extra copy descriptors.
                self.assertEqual(tb_res.normalized_layout.tile_blocked_tensor_names, ("H0",))
                self.assertEqual(rm_res.normalized_layout.tile_blocked_tensor_names, ())
                self.assertTrue(tb_res.metadata["internal_tile_blocked"]["enabled"])
                self.assertEqual(tb_res.metadata["internal_tile_blocked"]["extra_copy_descriptors"], 0)
                self.assertEqual(tb_res.metadata["internal_tile_blocked"]["producer_step_indices"], list(exp_out_steps))
                self.assertEqual(tb_res.metadata["internal_tile_blocked"]["consumer_step_indices"], list(exp_in_steps))
                self.assertFalse(rm_res.metadata["internal_tile_blocked"]["enabled"])
                self.assertEqual(len(tb_res.parsed_package.steps), len(rm_res.parsed_package.steps))

                # Validate both packages through real C99 5-module validator + RW-3.2 contiguity!
                _assert_rw31_package_invariants(
                    self,
                    self.probe_bin,
                    tb_res.pkg_bytes,
                    tb_res.parsed_package,
                    hw,
                    slot4_onchip=slot4_oc,
                    expected_copy2d_descriptors=exp_copy2d,
                    expected_tb_out_steps=exp_out_steps,
                    expected_tb_in_steps=exp_in_steps,
                )
                _assert_rw31_package_invariants(
                    self,
                    self.probe_bin,
                    rm_res.pkg_bytes,
                    rm_res.parsed_package,
                    hw,
                    slot4_onchip=slot4_oc,
                    expected_copy2d_descriptors=exp_copy2d,
                    expected_tb_out_steps=(),
                    expected_tb_in_steps=(),
                )

                # Confirm row-major baseline has row_stride == 128 != 32 on H0, while TB has 32 == tile_n/tile_k!
                prod_idx, cons_idx = exp_out_steps[0], exp_in_steps[0]
                rm_prod_d0 = _decode_desc_fields(_step_descriptors(rm_res.parsed_package, prod_idx)[0])
                rm_cons_d0 = _decode_desc_fields(_step_descriptors(rm_res.parsed_package, cons_idx)[0])
                tb_prod_d0 = _decode_desc_fields(_step_descriptors(tb_res.parsed_package, prod_idx)[0])
                tb_cons_d0 = _decode_desc_fields(_step_descriptors(tb_res.parsed_package, cons_idx)[0])
                self.assertGreater(rm_prod_d0["out_row_stride"], hw.tile_n)
                self.assertGreater(rm_cons_d0["in_row_stride"], hw.tile_k)
                self.assertEqual(tb_prod_d0["out_row_stride"], hw.tile_n)
                self.assertEqual(tb_cons_d0["in_row_stride"], hw.tile_k)

                # 0-ULP parity across GoldenTileEmulator & MockPlanRuntime vs row-major baseline!
                emu_tb = GoldenTileEmulator(tb_res.pkg_bytes, hw_config=hw)
                emu_rm = GoldenTileEmulator(rm_res.pkg_bytes, hw_config=hw)
                rt_tb = mpr.MockPlanRuntime(tb_res.pkg_bytes, hw_config=hw)
                rt_rm = mpr.MockPlanRuntime(rm_res.pkg_bytes, hw_config=hw)

                for tag, x in zip(("uniform", "boundary"), samples):
                    y_emu_rm = np.asarray(emu_rm.run(x), dtype=np.int8).reshape(-1)
                    y_emu_tb = np.asarray(emu_tb.run(x), dtype=np.int8).reshape(-1)
                    r_mpr_rm = rt_rm.run(x, bo_bases=_nonzero_bo_bases(rm_res.parsed_package))
                    r_mpr_tb = rt_tb.run(x, bo_bases=_nonzero_bo_bases(tb_res.parsed_package))
                    r_mpr_tb_serial = rt_tb.run(x, force_serial=True)

                    np.testing.assert_array_equal(y_emu_tb, y_emu_rm, err_msg=f"{label}/{tag} emu")
                    np.testing.assert_array_equal(r_mpr_rm.output, y_emu_rm, err_msg=f"{label}/{tag} mpr rm")
                    np.testing.assert_array_equal(r_mpr_tb.output, y_emu_rm, err_msg=f"{label}/{tag} mpr tb")
                    np.testing.assert_array_equal(r_mpr_tb_serial.output, y_emu_rm, err_msg=f"{label}/{tag} mpr ser")
                    self.assertEqual(emu_tb.last_copy2d_count, exp_copy2d)
                    self.assertEqual(r_mpr_tb.metadata["copy2d_descriptors_executed"], exp_copy2d)
                    self.assertEqual(r_mpr_tb.metadata["tile_blocked_out_steps"], list(exp_out_steps))
                    self.assertEqual(r_mpr_tb.metadata["tile_blocked_in_steps"], list(exp_in_steps))

    # 2. M=32 1-to-N Fan-Out (`GEMM1 -> {GEMM2a, GEMM2b}`) -----------------------------------------

    def test_02_m32_fanout_1_to_n_tile_blocked_0ulp_and_c99_validated(self) -> None:
        model = _build_fanout_chained_gemm_onnx(32, 128, 128, 64, seed=202)
        samples = _make_samples(32, 128, seed=2002)

        for label, oc_bytes, staging_mode, exp_copy2d, exp_out_steps, exp_in_steps in (
            ("ddr_fanout", 0, "off", 0, (0,), (1, 2)),
            ("onchip_fanout", 128 * 1024, "auto", 1, (1,), (2, 3)),
        ):
            with self.subTest(mode=label):
                hw = _hw_xcku5p_128k(onchip_bytes=oc_bytes)
                slot4_oc = staging_mode != "off"

                tb_res = pb.compile_onnx_to_v6_package(
                    model,
                    hw_config=hw,
                    onchip_io_staging=staging_mode,
                    internal_tile_blocked="auto",
                )
                rm_res = pb.compile_onnx_to_v6_package(
                    model,
                    hw_config=hw,
                    onchip_io_staging=staging_mode,
                    internal_tile_blocked="off",
                )

                self.assertEqual(tb_res.normalized_layout.tile_blocked_tensor_names, ("H",))
                self.assertEqual(rm_res.normalized_layout.tile_blocked_tensor_names, ())
                self.assertEqual(len(tb_res.parsed.steps), len(rm_res.parsed.steps))

                _assert_rw31_package_invariants(
                    self,
                    self.probe_bin,
                    tb_res.pkg_bytes,
                    tb_res.parsed,
                    hw,
                    slot4_onchip=slot4_oc,
                    expected_copy2d_descriptors=exp_copy2d,
                    expected_tb_out_steps=exp_out_steps,
                    expected_tb_in_steps=exp_in_steps,
                )

                emu_rm = GoldenTileEmulator(rm_res.pkg_bytes, hw_config=hw)
                emu_tb = GoldenTileEmulator(tb_res.pkg_bytes, hw_config=hw)
                rt_rm = mpr.MockPlanRuntime(rm_res.pkg_bytes, hw_config=hw)
                rt_tb = mpr.MockPlanRuntime(tb_res.pkg_bytes, hw_config=hw)

                for tag, x in zip(("uniform", "boundary"), samples):
                    out_rm = emu_rm.run_multi({"X": x})
                    out_tb = emu_tb.run_multi({"X": x})
                    m_rm = rt_rm.run({"X": x})
                    m_tb = rt_tb.run({"X": x}, bo_bases=_nonzero_bo_bases(tb_res.parsed))
                    _assert_multi_0ulp(self, out_rm, out_tb, label=f"{label}/{tag} emu")
                    _assert_multi_0ulp(self, out_rm, m_rm.output_by_name, label=f"{label}/{tag} mpr rm")
                    _assert_multi_0ulp(self, out_rm, m_tb.output_by_name, label=f"{label}/{tag} mpr tb")
                    self.assertEqual(m_tb.metadata["copy2d_descriptors_executed"], exp_copy2d)
                    self.assertEqual(m_tb.metadata["tile_blocked_out_steps"], list(exp_out_steps))
                    self.assertEqual(m_tb.metadata["tile_blocked_in_steps"], list(exp_in_steps))

    # 3. 3-Layer Chain (M=32, M=33 Partial-Tile Overlap Fix, Multi-K-Chunk, FUSED_LUT, Spatial Conv)

    def test_03_three_layer_chain_partial_tile_kchunk_fused_lut_and_spatial_conv_0ulp(self) -> None:
        # A. 3-layer chains (`GEMM0 -> H0 -> GEMM1 -> H1 -> GEMM2`): middle step has BOTH TB_IN & TB_OUT!
        # Includes M=33 partial tail tile with ONCHIP staging (regression test for tile_blocked_alloc_bytes).
        for m_rows, oc_bytes, stage in (
            (32, 0, "off"),
            (32, 128 * 1024, "auto"),
            (33, 0, "off"),
            (33, 128 * 1024, "auto"),
        ):
            with self.subTest(case="3chain", m_rows=m_rows, onchip=oc_bytes):
                hw = _hw_xcku5p_128k(onchip_bytes=oc_bytes)
                slot4_oc = stage != "off"
                exp_copy2d = 1 if slot4_oc else 0
                exp_out = (1, 2) if slot4_oc else (0, 1)
                exp_in = (2, 3) if slot4_oc else (1, 2)

                model = _build_chained_gemm_onnx(m_rows, (64, 64, 64, 64), name=f"chain3_m{m_rows}", seed=301 + m_rows)
                tb_res = packer.compile_onnx_to_package(
                    model, hw_config=hw, onchip_io_staging=stage, internal_tile_blocked="auto", strict_hw=True
                )
                rm_res = packer.compile_onnx_to_package(
                    model, hw_config=hw, onchip_io_staging=stage, internal_tile_blocked="off", strict_hw=True
                )
                self.assertEqual(tb_res.normalized_layout.tile_blocked_tensor_names, ("H0", "H1"))
                self.assertEqual(
                    tile_blocked_alloc_bytes(m_rows, 64, 32, 32),
                    ((m_rows + 31) // 32) * 2 * 32 * 32,
                )
                _assert_rw31_package_invariants(
                    self,
                    self.probe_bin,
                    tb_res.pkg_bytes,
                    tb_res.parsed_package,
                    hw,
                    slot4_onchip=slot4_oc,
                    expected_copy2d_descriptors=exp_copy2d,
                    expected_tb_out_steps=exp_out,
                    expected_tb_in_steps=exp_in,
                )
                x, _ = _make_samples(m_rows, 64, seed=3100 + m_rows)
                y_rm = np.asarray(GoldenTileEmulator(rm_res.pkg_bytes, hw_config=hw).run(x), dtype=np.int8).reshape(-1)
                y_tb = np.asarray(GoldenTileEmulator(tb_res.pkg_bytes, hw_config=hw).run(x), dtype=np.int8).reshape(-1)
                m_tb = mpr.MockPlanRuntime(tb_res.pkg_bytes, hw_config=hw).run(x).output.reshape(-1)
                np.testing.assert_array_equal(y_tb, y_rm)
                np.testing.assert_array_equal(m_tb, y_rm)

        # B. Mixed slot 4 ONCHIP + slot 6 DDR sibling: H0 in ONCHIP slot 4, H1 oversized (160 KiB) in DDR slot 6.
        hw_mix = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        mix_model = _build_chained_gemm_onnx(32, (128, 128, 5120, 64), name="rw31_mixed_4_6", seed=350)
        tb_mix = packer.compile_onnx_to_package(
            mix_model, hw_config=hw_mix, onchip_io_staging="auto", internal_tile_blocked="auto", strict_hw=True
        )
        rm_mix = packer.compile_onnx_to_package(
            mix_model, hw_config=hw_mix, onchip_io_staging="auto", internal_tile_blocked="off", strict_hw=True
        )
        self.assertEqual(len(tb_mix.parsed_package.buffers), 7)
        self.assertEqual(tb_mix.normalized_layout.arena_ddr_slot, BUFFER_SLOT_ARENA_DDR)
        self.assertEqual(tb_mix.normalized_layout.tile_blocked_tensor_names, ("H0", "H1"))
        _assert_rw31_package_invariants(
            self,
            self.probe_bin,
            tb_mix.pkg_bytes,
            tb_mix.parsed_package,
            hw_mix,
            slot4_onchip=True,
            expected_copy2d_descriptors=1,
            expected_tb_out_steps=(1, 2),
            expected_tb_in_steps=(2, 3),
        )
        x_mix, _ = _make_samples(32, 128, seed=3501)
        y_mix_rm = np.asarray(GoldenTileEmulator(rm_mix.pkg_bytes, hw_config=hw_mix).run(x_mix), dtype=np.int8).reshape(-1)
        y_mix_tb = np.asarray(GoldenTileEmulator(tb_mix.pkg_bytes, hw_config=hw_mix).run(x_mix), dtype=np.int8).reshape(-1)
        m_mix_tb = mpr.MockPlanRuntime(tb_mix.pkg_bytes, hw_config=hw_mix).run(x_mix).output.reshape(-1)
        np.testing.assert_array_equal(y_mix_tb, y_mix_rm)
        np.testing.assert_array_equal(m_mix_tb, y_mix_rm)

        # C. Multi-K-chunk (K=256, max_k_chunk=64), FUSED_LUT (`Sigmoid`), and Spatial 3x3 Conv -> 1x1 Conv.
        hw_ddr = _hw_xcku5p_128k(onchip_bytes=0)
        kc_model = _build_chained_gemm_onnx(32, (128, 256, 64), name="rw31_kchunk", seed=360)
        tb_kc = packer.compile_onnx_to_package(kc_model, hw_config=hw_ddr, max_k_chunk=64, internal_tile_blocked="auto")
        rm_kc = packer.compile_onnx_to_package(kc_model, hw_config=hw_ddr, max_k_chunk=64, internal_tile_blocked="off")
        _assert_rw31_package_invariants(
            self, self.probe_bin, tb_kc.pkg_bytes, tb_kc.parsed_package, hw_ddr,
            slot4_onchip=False, expected_copy2d_descriptors=0,
            expected_tb_out_steps=(0,), expected_tb_in_steps=(1,),
        )
        x_kc, _ = _make_samples(32, 128, seed=3601)
        y_kc_rm = np.asarray(GoldenTileEmulator(rm_kc.pkg_bytes, hw_config=hw_ddr, max_k_chunk=64).run(x_kc), dtype=np.int8).reshape(-1)
        y_kc_tb = np.asarray(GoldenTileEmulator(tb_kc.pkg_bytes, hw_config=hw_ddr, max_k_chunk=64).run(x_kc), dtype=np.int8).reshape(-1)
        m_kc_tb = mpr.MockPlanRuntime(tb_kc.pkg_bytes, hw_config=hw_ddr).run(x_kc).output.reshape(-1)
        np.testing.assert_array_equal(y_kc_tb, y_kc_rm)
        np.testing.assert_array_equal(m_kc_tb, y_kc_rm)

        lut_model = _build_fused_lut_chained_gemm_onnx(32, 64, seed=370)
        tb_lut = packer.compile_onnx_to_package(lut_model, hw_config=hw_ddr, internal_tile_blocked="auto")
        rm_lut = packer.compile_onnx_to_package(lut_model, hw_config=hw_ddr, internal_tile_blocked="off")
        _assert_rw31_package_invariants(
            self, self.probe_bin, tb_lut.pkg_bytes, tb_lut.parsed_package, hw_ddr,
            slot4_onchip=False, expected_copy2d_descriptors=0,
            expected_tb_out_steps=(0,), expected_tb_in_steps=(1,),
        )
        x_lut, _ = _make_samples(32, 64, seed=3701)
        y_lut_rm = np.asarray(GoldenTileEmulator(rm_lut.pkg_bytes, hw_config=hw_ddr).run(x_lut), dtype=np.int8).reshape(-1)
        y_lut_tb = np.asarray(GoldenTileEmulator(tb_lut.pkg_bytes, hw_config=hw_ddr).run(x_lut), dtype=np.int8).reshape(-1)
        m_lut_tb = mpr.MockPlanRuntime(tb_lut.pkg_bytes, hw_config=hw_ddr).run(x_lut).output.reshape(-1)
        np.testing.assert_array_equal(y_lut_tb, y_lut_rm)
        np.testing.assert_array_equal(m_lut_tb, y_lut_rm)

        conv_model = _build_spatial_conv_to_1x1_onnx(h=8, w=4, c_in=32, c_mid=64, c_out=32, seed=380)
        tb_conv = packer.compile_onnx_to_package(conv_model, hw_config=hw_ddr, internal_tile_blocked="auto")
        rm_conv = packer.compile_onnx_to_package(conv_model, hw_config=hw_ddr, internal_tile_blocked="off")
        _assert_rw31_package_invariants(
            self, self.probe_bin, tb_conv.pkg_bytes, tb_conv.parsed_package, hw_ddr,
            slot4_onchip=False, expected_copy2d_descriptors=0,
            expected_tb_out_steps=(0,), expected_tb_in_steps=(1,),
            expected_external_io_layout=int(tb_conv.parsed_package.plan_header.num_io and 1),
        )
        xc = np.random.default_rng(3801).integers(-32, 33, size=(1, 32, 8, 4), dtype=np.int8)
        yc_rm = np.asarray(GoldenTileEmulator(rm_conv.pkg_bytes, hw_config=hw_ddr).run(xc), dtype=np.int8).reshape(-1)
        yc_tb = np.asarray(GoldenTileEmulator(tb_conv.pkg_bytes, hw_config=hw_ddr).run(xc), dtype=np.int8).reshape(-1)
        mc_tb = mpr.MockPlanRuntime(tb_conv.pkg_bytes, hw_config=hw_ddr).run(xc).output.reshape(-1)
        np.testing.assert_array_equal(yc_tb, yc_rm)
        np.testing.assert_array_equal(mc_tb, yc_rm)

    # 4. CLI End-to-End (`--internal-tile-blocked {auto,off}`) & Policy Consistency ----------------

    def test_04_cli_internal_tile_blocked_flags_and_policy_consistency(self) -> None:
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        onnx_path = _BUILD_DIR / "cli_rw31_m32.onnx"
        onnx.save(_build_chained_gemm_onnx(32, (128, 128, 64), name="cli_rw31", seed=401), str(onnx_path))

        pkg_auto = _BUILD_DIR / "cli_rw31_auto.pkg.bin"
        meta_auto = _BUILD_DIR / "cli_rw31_auto.meta.json"
        pkg_off = _BUILD_DIR / "cli_rw31_off.pkg.bin"
        meta_off = _BUILD_DIR / "cli_rw31_off.meta.json"

        common_args = [
            "--model", str(onnx_path),
            "--features", "FULL",
            "--tile-m", "32", "--tile-n", "32", "--tile-k", "32",
            "--simd-k", "16", "--lanes-n", "8", "--dma-bus-width", "256",
            "--onchip-arena-kb", "128",
            "--onchip-io-staging", "auto",
            "--strict-hw",
            "--quiet",
        ]
        rc_auto = compiler_cli.main([
            *common_args,
            "--output", str(pkg_auto),
            "--meta-json", str(meta_auto),
            "--internal-tile-blocked", "auto",
        ])
        rc_off = compiler_cli.main([
            *common_args,
            "--output", str(pkg_off),
            "--meta-json", str(meta_off),
            "--internal-tile-blocked", "off",
        ])
        self.assertEqual(rc_auto, 0)
        self.assertEqual(rc_off, 0)

        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        auto_bytes = pkg_auto.read_bytes()
        off_bytes = pkg_off.read_bytes()
        parsed_auto = packer.parse_package(auto_bytes, hw_config=hw)
        parsed_off = packer.parse_package(off_bytes, hw_config=hw)
        m_auto = json.loads(meta_auto.read_text(encoding="utf-8"))
        m_off = json.loads(meta_off.read_text(encoding="utf-8"))

        self.assertTrue(m_auto["internal_tile_blocked"]["enabled"])
        self.assertEqual(m_auto["internal_tile_blocked"]["tile_blocked_tensor_names"], ["H0"])
        self.assertEqual(m_auto["internal_tile_blocked"]["extra_copy_descriptors"], 0)
        self.assertFalse(m_off["internal_tile_blocked"]["enabled"])
        self.assertEqual(m_off["internal_tile_blocked"]["tile_blocked_tensor_names"], [])

        _assert_rw31_package_invariants(
            self, self.probe_bin, auto_bytes, parsed_auto, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
            expected_tb_out_steps=(1,), expected_tb_in_steps=(2,),
        )
        _assert_rw31_package_invariants(
            self, self.probe_bin, off_bytes, parsed_off, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
            expected_tb_out_steps=(), expected_tb_in_steps=(),
        )

        x, _ = _make_samples(32, 128, seed=4001)
        y_auto = np.asarray(GoldenTileEmulator(auto_bytes, hw_config=hw).run(x), dtype=np.int8).reshape(-1)
        y_off = np.asarray(GoldenTileEmulator(off_bytes, hw_config=hw).run(x), dtype=np.int8).reshape(-1)
        np.testing.assert_array_equal(y_auto, y_off)

        # Policy-derived `enable_tile_blocked_internal=False` works cleanly via compile_onnx_to_package!
        model = _build_chained_gemm_onnx(32, (64, 64, 64), name="pol_off_tb", seed=402)
        pol_off = packer.compile_onnx_to_package(
            model,
            hw_config=hw,
            placement_policy=ActivationPlacementPolicy(enable_tile_blocked_internal=False),
        )
        self.assertEqual(pol_off.normalized_layout.tile_blocked_tensor_names, ())
        _assert_rw31_package_invariants(
            self, self.probe_bin, pol_off.pkg_bytes, pol_off.parsed_package, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
            expected_tb_out_steps=(), expected_tb_in_steps=(),
        )

        # Conflicting explicit arguments & invalid modes raise ValueError.
        with self.assertRaises(ValueError):
            packer.compile_onnx_to_package(
                model,
                hw_config=hw,
                internal_tile_blocked="off",
                placement_policy=ActivationPlacementPolicy(enable_tile_blocked_internal=True),
            )
        with self.assertRaises(ValueError):
            pp.parse_internal_tile_blocked_mode("force")

        # Lowered program with TILE_BLOCKED flags passed to build_v6_plan with internal_tile_blocked='off' rejects!
        gir = extract_onnx_qdq_graph(model)
        lowered_tb = lower_graph_ir(gir, hw_config=hw, allow_tile_blocked=True)
        with self.assertRaises(LayoutNormalizeError) as cm_mis:
            pb.build_v6_plan_from_graph_ir(gir, lowered_tb, internal_tile_blocked="off")
        self.assertEqual(cm_mis.exception.code, "TILE_BLOCKED_POLICY_MISMATCH")

    # 5. Negative / Fallback Matrix: M=1, Hybrid CPU Consumer, STATE_INOUT, Alignment Policy -------

    def test_05_fallbacks_m1_hybrid_cpu_state_inout_and_alignment_gating(self) -> None:
        hw_ddr = _hw_xcku5p_128k(onchip_bytes=0)
        hw_oc = _hw_xcku5p_128k(onchip_bytes=128 * 1024)

        # A. M == 1 stays strictly row-major!
        m1_model = _build_chained_gemm_onnx(1, (128, 128, 64), name="rw31_m1", seed=501)
        m1_res = packer.compile_onnx_to_package(
            m1_model, hw_config=hw_ddr, internal_tile_blocked="auto", strict_hw=True
        )
        self.assertEqual(m1_res.normalized_layout.tile_blocked_tensor_names, ())
        self.assertFalse(m1_res.metadata["internal_tile_blocked"]["enabled"])
        _assert_rw31_package_invariants(
            self, self.probe_bin, m1_res.pkg_bytes, m1_res.parsed_package, hw_ddr,
            slot4_onchip=False, expected_copy2d_descriptors=0,
            expected_tb_out_steps=(), expected_tb_in_steps=(),
        )
        x1, _ = _make_samples(1, 128, seed=5001)
        y1_emu = np.asarray(GoldenTileEmulator(m1_res.pkg_bytes, hw_config=hw_ddr).run(x1), dtype=np.int8).reshape(-1)
        y1_mpr = mpr.MockPlanRuntime(m1_res.pkg_bytes, hw_config=hw_ddr).run(x1).output.reshape(-1)
        np.testing.assert_array_equal(y1_emu, y1_mpr)

        # B. Hybrid CPU-fallback consumer (`ArgMax`) disables tile-blocked cleanly on H!
        hyb_model = _build_hybrid_cpu_consumer_onnx(32, 64, seed=502)
        hyb_res = packer.compile_onnx_to_package(
            hyb_model, hw_config=hw_ddr, internal_tile_blocked="auto"
        )
        self.assertEqual(hyb_res.normalized_layout.tile_blocked_tensor_names, ())
        self.assertFalse(hyb_res.metadata["internal_tile_blocked"]["enabled"])
        _assert_rw31_package_invariants(
            self, self.probe_bin, hyb_res.pkg_bytes, hyb_res.parsed_package, hw_ddr,
            slot4_onchip=False, expected_copy2d_descriptors=0,
            expected_tb_out_steps=(), expected_tb_in_steps=(),
        )
        xh, _ = _make_samples(32, 64, seed=5002)
        oh_emu = GoldenTileEmulator(hyb_res.pkg_bytes, hw_config=hw_ddr).run_multi({"X": xh})
        oh_mpr = mpr.MockPlanRuntime(hyb_res.pkg_bytes, hw_config=hw_ddr).run({"X": xh}).output_by_name
        _assert_multi_0ulp(self, oh_emu, oh_mpr, label="hybrid_argmax")

        # C. W4 consumer without LOWBIT feature -> CPU fallback consumer -> stays row-major!
        hw_no_lb = _hw_xcku5p_128k(features=HWFeature.VIT, onchip_bytes=0)
        t_map = {
            "X": TensorIR("X", (32, 1, 64), DType.INT8),
            "H": TensorIR("H", (32, 1, 64), DType.INT8),
            "Y": TensorIR("Y", (32, 1, 64), DType.INT8),
        }
        l_w4 = [
            LayerIR(
                "g0", OpType.GEMM, ["X"], "H",
                in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=32, in_w=1, in_c=64, out_h=32, out_w=1, out_c=64,
            ),
            LayerIR(
                "g1", OpType.GEMM, ["H"], "Y",
                in_dtype=DType.INT8, w_dtype=DType.INT4, out_dtype=DType.INT8,
                in_h=32, in_w=1, in_c=64, out_h=32, out_w=1, out_c=64,
            ),
        ]
        p_w4 = plan_activation_placement(l_w4, t_map, "X", "Y", hw_no_lb)
        self.assertEqual(p_w4.tile_blocked_roots, frozenset())
        self.assertEqual(p_w4.tile_blocked_decisions["H"].reason, "non_direct_hw_gemm_consumer")

        # D. Optional strict alignment gating (`tile_blocked_require_aligned_m/k`):
        t_unaligned = {
            "X": TensorIR("X", (33, 1, 64), DType.INT8),
            "H": TensorIR("H", (33, 1, 48), DType.INT8),
            "Y": TensorIR("Y", (33, 1, 64), DType.INT8),
        }
        l_unaligned = [
            LayerIR(
                "g0", OpType.GEMM, ["X"], "H",
                in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=33, in_w=1, in_c=64, out_h=33, out_w=1, out_c=48,
            ),
            LayerIR(
                "g1", OpType.GEMM, ["H"], "Y",
                in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=33, in_w=1, in_c=48, out_h=33, out_w=1, out_c=64,
            ),
        ]
        p_strict_m = plan_activation_placement(
            l_unaligned, t_unaligned, "X", "Y", hw_ddr,
            policy=ActivationPlacementPolicy(tile_blocked_require_aligned_m=True),
        )
        self.assertEqual(p_strict_m.tile_blocked_roots, frozenset())
        self.assertEqual(p_strict_m.tile_blocked_decisions["H"].reason, "unaligned_m_tile")

        t_unaligned_k = {
            "X": TensorIR("X", (32, 1, 64), DType.INT8),
            "H": TensorIR("H", (32, 1, 48), DType.INT8),
            "Y": TensorIR("Y", (32, 1, 64), DType.INT8),
        }
        l_unaligned_k = [
            LayerIR(
                "g0", OpType.GEMM, ["X"], "H",
                in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=32, in_w=1, in_c=64, out_h=32, out_w=1, out_c=48,
            ),
            LayerIR(
                "g1", OpType.GEMM, ["H"], "Y",
                in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=32, in_w=1, in_c=48, out_h=32, out_w=1, out_c=64,
            ),
        ]
        p_strict_k = plan_activation_placement(
            l_unaligned_k, t_unaligned_k, "X", "Y", hw_ddr,
            policy=ActivationPlacementPolicy(tile_blocked_require_aligned_k=True),
        )
        self.assertEqual(p_strict_k.tile_blocked_roots, frozenset())
        self.assertEqual(p_strict_k.tile_blocked_decisions["H"].reason, "unaligned_k_tile")

        # E. STATE_INOUT excluded from tile-blocked & ONCHIP; internal non-state root H stays TB & 0-ULP!
        st_model = _build_state_inout_with_internal_chain_onnx(32, 64, seed=506)
        st_tb = packer.compile_onnx_to_package(
            st_model,
            hw_config=hw_oc,
            state_inout="state_in=state_out",
            onchip_io_staging="auto",
            internal_tile_blocked="auto",
        )
        st_rm = packer.compile_onnx_to_package(
            st_model,
            hw_config=hw_oc,
            state_inout="state_in=state_out",
            onchip_io_staging="auto",
            internal_tile_blocked="off",
        )
        # H is internal pure-HW fan-out (`gemm2`, `gemm_s`), so H is tile-blocked; state_in/state_out are NOT!
        self.assertEqual(st_tb.normalized_layout.tile_blocked_tensor_names, ("H",))
        self.assertEqual(st_rm.normalized_layout.tile_blocked_tensor_names, ())
        _assert_rw31_package_invariants(
            self, self.probe_bin, st_tb.pkg_bytes, st_tb.parsed_package, hw_oc,
            slot4_onchip=True, expected_copy2d_descriptors=1,
            expected_tb_out_steps=(1,), expected_tb_in_steps=(2, 3),
        )
        emu_st_rm = GoldenTileEmulator(st_rm.pkg_bytes, hw_config=hw_oc)
        emu_st_tb = GoldenTileEmulator(st_tb.pkg_bytes, hw_config=hw_oc)
        rt_st_tb = mpr.MockPlanRuntime(st_tb.pkg_bytes, hw_config=hw_oc)
        self.assertTrue(emu_st_tb.has_state_inout)
        st_in_t = st_tb.parsed_package.tensors[int(emu_st_tb.state_in_tensor_index)]
        st_out_t = st_tb.parsed_package.tensors[int(emu_st_tb.state_out_tensor_index)]
        self.assertEqual(int(st_in_t.layout_kind), int(ps.LayoutKind.RAW))
        self.assertEqual(int(st_out_t.layout_kind), int(ps.LayoutKind.RAW))
        self.assertEqual(int(st_in_t.spans[0].buffer_slot), BUFFER_SLOT_INPUT)
        self.assertEqual(int(st_out_t.spans[0].buffer_slot), BUFFER_SLOT_OUTPUT)

        rng = np.random.default_rng(5606)
        s_rm = np.zeros((32, 64), dtype=np.int8)
        s_tb = s_rm.copy()
        s_mpr = s_rm.copy()
        for step_k in range(4):
            xk = rng.integers(-32, 33, size=(32, 64), dtype=np.int8)
            o_rm = emu_st_rm.run_multi({"X": xk, "state_in": s_rm})
            o_tb = emu_st_tb.run_multi({"X": xk, "state_in": s_tb})
            m_tb = rt_st_tb.run({"X": xk, "state_in": s_mpr})
            _assert_multi_0ulp(self, o_rm, o_tb, label=f"state emu step {step_k}")
            _assert_multi_0ulp(self, o_rm, m_tb.output_by_name, label=f"state mpr step {step_k}")
            s_rm = o_rm["state_out"].reshape(32, 64).copy()
            s_tb = o_tb["state_out"].reshape(32, 64).copy()
            s_mpr = m_tb.output_by_name["state_out"].reshape(32, 64).copy()

    # 6. Hard Negative Matrix: External TB View, LayoutKind.TILED_BLOCKED=2, Scatter COPY_2D, Stride

    def test_06_negative_external_tb_layout_kind_2_scatter_copy2d_and_stride_rejected(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        hw_ddr = _hw_xcku5p_128k(onchip_bytes=0)
        model = _build_chained_gemm_onnx(32, (64, 64, 64), name="rw31_neg", seed=601)
        tb_ddr = packer.compile_onnx_to_package(model, hw_config=hw_ddr, internal_tile_blocked="auto")
        tb_oc = packer.compile_onnx_to_package(
            model, hw_config=hw, onchip_io_staging="auto", internal_tile_blocked="auto"
        )
        parsed_ddr = tb_ddr.parsed_package
        parsed_oc = tb_oc.parsed_package

        # 6A. External host tile-blocked view rejected at placement, emitter, emulator, mockplan!
        with self.assertRaises(ActivationPlacementError) as cm_ext_in:
            validate_external_io_view(
                name="X", role=ActivationRole.GRAPH_INPUT,
                buffer_slot=int(PlacementBufferSlot.INPUT),
                space_id=int(AddrSpaceID.INPUT),
                layout_kind=int(ps.LayoutKind.RAW),
                tile_blocked=True,
            )
        self.assertEqual(cm_ext_in.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm_ext_out:
            validate_external_io_view(
                name="Y", role=ActivationRole.GRAPH_OUTPUT,
                buffer_slot=int(PlacementBufferSlot.OUTPUT),
                space_id=int(AddrSpaceID.OUTPUT),
                layout_kind=int(ps.LayoutKind.RAW),
                tile_blocked=True,
            )
        self.assertEqual(cm_ext_out.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        # Emitter rejects external slot 0 TILE_BLOCKED_IN, slot 5 TILE_BLOCKED_OUT, and M==1 TB!
        step0 = tb_ddr.normalized_layout.steps[0]
        step1 = tb_ddr.normalized_layout.steps[1]
        with self.assertRaises(pe.PlanEmitterError) as cm_e_in:
            pe.emit_step_templates(
                replace(step0, layer_desc=replace(step0.layer_desc, flags=int(step0.layer_desc.flags) | int(LayerFlags.TILE_BLOCKED_IN))),
                hw_ddr,
            )
        self.assertEqual(cm_e_in.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        with self.assertRaises(pe.PlanEmitterError) as cm_e_out:
            pe.emit_step_templates(
                replace(step1, layer_desc=replace(step1.layer_desc, flags=int(step1.layer_desc.flags) | int(LayerFlags.TILE_BLOCKED_OUT))),
                hw_ddr,
            )
        self.assertEqual(cm_e_out.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        with self.assertRaises(pe.PlanEmitterError) as cm_e_m1:
            pe.emit_step_templates(
                replace(step0, layer_desc=replace(step0.layer_desc, out_h=1, out_w=1)),
                hw_ddr,
            )
        self.assertEqual(cm_e_m1.exception.code, "INTERNAL_TILE_BLOCKED_INVALID")

        # Emulator & MockPlanRuntime reject OpRecord external TB flags AND HWTileDesc INPUT TB!
        ch = pp.unpack_constants_header(parsed_ddr.constants)
        ops = pp.unpack_op_records(
            parsed_ddr.constants[ch.op_records_offset : ch.op_records_offset + ch.op_records_size],
            int(ch.record_count),
        )
        bad_in_pkg = _rebuild_with_mutated_op_record(
            parsed_ddr, 0, layer_flags=int(ops[0].layer_flags) | int(LayerFlags.TILE_BLOCKED_IN)
        )
        bad_out_pkg = _rebuild_with_mutated_op_record(
            parsed_ddr, 1, layer_flags=int(ops[1].layer_flags) | int(LayerFlags.TILE_BLOCKED_OUT)
        )
        for bad_pkg in (bad_in_pkg, bad_out_pkg):
            with self.assertRaises(V6PackageError):
                GoldenTileEmulator(bad_pkg, hw_config=hw_ddr)
            with self.assertRaises(ps.PlanValidationError):
                mpr.MockPlanRuntime(bad_pkg, hw_config=hw_ddr)

        def _set_desc0_tb_in(tpl_buf: bytearray) -> None:
            (q_word,) = struct.unpack_from("<I", tpl_buf, 32)
            q_word |= int(hwd.pack_bitfield("quant_cfg", "tile_blocked_in", 1))
            struct.pack_into("<I", tpl_buf, 32, q_word)

        bad_desc_pkg = _mutate_v6_section(tb_ddr.pkg_bytes, int(pg.LP_SECTION_ID_TEMPLATES), _set_desc0_tb_in)
        with self.assertRaises(V6PackageError):
            GoldenTileEmulator(bad_desc_pkg, hw_config=hw_ddr)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(bad_desc_pkg, hw_config=hw_ddr)

        # 6B. Non-contiguous row_stride != row_bytes on TILE_BLOCKED descriptor rejected by MockPlanRuntime!
        step1_tpl_off = int(parsed_ddr.steps[1].template_offset)

        def _corrupt_tb_in_stride(tpl_buf: bytearray) -> None:
            struct.pack_into("<I", tpl_buf, step1_tpl_off + 20, 64)  # in_row_stride = 64 != tk (32)

        bad_stride_pkg = _mutate_v6_section(tb_ddr.pkg_bytes, int(pg.LP_SECTION_ID_TEMPLATES), _corrupt_tb_in_stride)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(bad_stride_pkg, hw_config=hw_ddr)

        # 6C. LayoutKind.TILED_BLOCKED (2) rejected by Placement, Emitter, Emulator & MockPlanRuntime!
        #     (And out-of-range layout_kind > ONCHIP (3) rejected by C99 5-module validator!)
        with self.assertRaises(ActivationPlacementError) as cm_lk_tb:
            TileBlockedRootDecision(
                root_name="H0", role=ActivationRole.INTERNAL, eligible=True, reason="bad",
                m_rows=32, cols=64, producer_layer="gemm0", consumer_layers=("gemm1",),
                producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                descriptor_layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
            )
        self.assertEqual(cm_lk_tb.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

        tb_tensors = list(parsed_ddr.plan.tensors)
        h0_idx = tb_ddr.normalized_layout.steps[0].output_tensor_index
        tb_tensors[h0_idx] = replace(tb_tensors[h0_idx], layout_kind=int(ps.LayoutKind.TILED_BLOCKED))
        bad_lk_norm = replace(tb_ddr.normalized_layout, tensors=tuple(tb_tensors))
        with self.assertRaises(pe.PlanEmitterError) as cm_lk_em:
            pe.emit_plan_templates(bad_lk_norm)
        self.assertEqual(cm_lk_em.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

        bad_lk_pkg = ps.build_v6_package(replace(parsed_ddr.plan, tensors=tuple(tb_tensors)))
        with self.assertRaises(V6PackageError) as cm_lk_emu:
            GoldenTileEmulator(bad_lk_pkg, hw_config=hw_ddr)
        self.assertEqual(cm_lk_emu.exception.code, int(pg.LITENPU_ERR_UNSUPPORTED_OP))
        with self.assertRaises(ps.PlanValidationError) as cm_lk_mpr:
            mpr.MockPlanRuntime(bad_lk_pkg, hw_config=hw_ddr)
        self.assertEqual(cm_lk_mpr.exception.code, int(ps.LP_ERR_UNSUPPORTED_OP))

        oor_tensors = list(parsed_ddr.plan.tensors)
        oor_tensors[h0_idx] = replace(oor_tensors[h0_idx], layout_kind=int(ps.LayoutKind.ONCHIP) + 1)
        bad_oor_pkg = ps.build_v6_package(replace(parsed_ddr.plan, tensors=tuple(oor_tensors)))
        c_oor = _run_c99_validator(
            self.probe_bin, bad_oor_pkg, hw_ddr,
            check_desc_config=True, admission_check=False, apply_check=False,
        )
        self.assertNotEqual(int(c_oor["load_rc"]), int(ps.LP_ERR_OK))

        # 6D. K/TK scatter COPY_2D and extra_copy_descriptors > 0 rejected across all layers!
        with self.assertRaises(ActivationPlacementError) as cm_sc_req:
            reject_scatter_copy2d_request(root_name="X", copy_descriptors=3584 // 32, k_cols=3584, tile_k=32)
        self.assertEqual(cm_sc_req.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm_sc_tb:
            TileBlockedRootDecision(
                root_name="H0", role=ActivationRole.INTERNAL, eligible=True, reason="scatter",
                m_rows=32, cols=64, producer_layer="gemm0", consumer_layers=("gemm1",),
                producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                descriptor_layout_kind=int(ps.LayoutKind.RAW),
                extra_copy_descriptors=2,
            )
        self.assertEqual(cm_sc_tb.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        # Tamper ONCHIP staging step to hold 2 COPY_2D descriptors -> rejected by Emulator & MockPlanRuntime!
        copy_tpl = parsed_oc.templates[:64]
        new_tpls = copy_tpl + copy_tpl + parsed_oc.templates[64:]
        new_steps = list(parsed_oc.plan.steps)
        new_steps[0] = replace(new_steps[0], template_offset=0, template_size=128)
        for si in range(1, len(new_steps)):
            new_steps[si] = replace(new_steps[si], template_offset=int(new_steps[si].template_offset) + 64)
        new_relocs: list[ps.Reloc] = []
        for r in parsed_oc.plan.relocs:
            if int(r.template_byte_offset) < 64:
                new_relocs.append(r)
                new_relocs.append(replace(r, template_byte_offset=int(r.template_byte_offset) + 64))
            else:
                new_relocs.append(replace(r, template_byte_offset=int(r.template_byte_offset) + 64))
        scatter_pkg = ps.build_v6_package(
            replace(parsed_oc.plan, steps=tuple(new_steps), templates=new_tpls, relocs=tuple(new_relocs))
        )
        with self.assertRaises(V6PackageError):
            GoldenTileEmulator(scatter_pkg, hw_config=hw)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(scatter_pkg, hw_config=hw)

        # Validate LoweringIR placement guard catches tile-blocked root listed in staging_copies or non-contiguous.
        gir = extract_onnx_qdq_graph(model)
        ctx = LoweringContext.create(hw)
        ir = make_lowering_ir(
            graph_name=gir.name,
            layers=list(gir.layers),
            tensors=gir.tensors,
            input_names=tuple(gir.input_names),
            output_names=tuple(gir.output_names),
        )
        pl = prepare_activation_placement(ir, ctx)
        self.assertIn("H0", pl.tile_blocked_roots)
        self.assertTrue(pl.tile_blocked_decisions["H0"].is_rw32_row_contiguous)
        self.assertEqual(pl.tile_blocked_decisions["H0"].row_bytes, hw.tile_n)
        self.assertEqual(pl.tile_blocked_decisions["H0"].row_stride_bytes, hw.tile_n)
        notes = validate_activation_placement_for_ir(ir, ctx, pl)
        self.assertIn("placement_tile_blocked_roots=1", notes)


if __name__ == "__main__":
    unittest.main()
