#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Mechanical mock/host runtime for Phase 4 v6 ExecutionPlans (LCP2 + OpRecord).

This module is deliberately independent of the numpy compiler oracle
(`compiler.emulator.GoldenTileEmulator` / `evaluate_graph_ir`): it never calls or
imports them.  It executes a serialized v6 package *mechanically* using only the
frozen plan descriptors, LCP2 constants, 128-byte `OpRecord` semantics, 64-byte
`V6IoRecord` bindings, real 64-byte hardware `HWTileDesc` templates, and
relocations from `compiler.plan_schema` / `compiler.plan_payload`.

Execution semantics (v6 / Phase 4)
----------------------------------
* `parse_v6_package` validation with optional `hw_geometry` fingerprint and
  `required_features` capability checks (`load_v6_package`).  LCP2 `CONSTANTS`
  (`weights/epilogue/params/aux/op_records/io_records`), `OpRecord` fields,
  `V6IoRecord` fields, and the one-record-per-step mapping are validated here.
  `allow_pipelined` defaults to `False` (frozen ABI v3 rejects `tile_loop.pipe_depth > 0`
  with `LITENPU_ERR_UNSUPPORTED_OP`); mock-only synthetic pipeline tests may pass
  `allow_pipelined=True` (documented as schema/mock-simulator-only, not a hardware
  capability claim).
* Relocation validation + address-independent template patching via
  `plan_schema.validate_relocations` / `plan_schema.apply_relocations` with
  `templates=...` supplied.  Real 64-byte `HWTileDesc` templates (`<16I`) have zero
  address placeholders patched by 32-bit `BASE_PLUS_OFFSET` relocations; optional
  `OP_SET_BASE` width-64 pseudo-descriptor templates are passed through schema
  validation/patching.  `bo_bases` are per-slot offsets within the bound
  `AddrSpaceID` base window.
* `COMPUTE_HW` steps with `engine_id=TILE` and `payload_kind=GEMM` support the
  canonical R1/micro GEMM mechanical tile path using the frozen 32-byte
  `ComputePayload` + 128-byte `GemmParams` + canonical aux weights/epilogue
  records, honoring OpRecord slots/offsets/row strides and real templates/relocs.
  All other steps execute frozen `OpRecord` semantics per step (Conv2D / grouped /
  spatial im2col / Depthwise / pool / global pool / GEMM / W4 A8 per-channel &
  group quant / BMM / transpose / norm / softmax / elemwise / LUT / concat /
  slice / pad / resize / flatten / layout / NOP) over the package buffer slots
  (canonical six slots plus the optional slot 6 mixed-plan DDR arena sibling)
  using the package's LCP2 constants regions and V6 IO/prepack records.  Unsupported
  op types fail loudly with `MockPlanUnsupportedError` (no silent skip).
* Multiple sequential and/or independent steps sharing buffer slots or using
  disjoint spans (intermediate activations, multiple outputs).
* Static partial-order dispatch semantics from `effective_step_dependencies`
  (explicit `waits_on` with `STEP_FLAG_EXPLICIT_DEPS`, implicit previous-step
  default without it).  Default `dispatch_mode="waves"` is a deterministic
  *mock wave replay* (not a hardware overlap/performance measurement);
  `force_serial=True` executes the same topological order one step at a time.
  Both modes are bit-identical.  Metadata reports static
  `overlap_potential_ratio` (alias `overlap_ratio`) and explicitly labels
  mock-only replay (no hardware overlap is measured or claimed).
* Declarative `tile_loop` stage rotation (`tile_count`, `pipe_depth`, ordered
  `stages{engine_id, lag}`): stage `s` with `lag=L` operates on tile
  `cycle - L`; cycles run `0 .. tile_count - 1 + max_lag`, preserving stage
  order and never mutating depth/order/dependencies.  This is a deterministic
  *mock stage replay*, not hardware pipelining.

Public API
----------
* `load_v6_package(package, *, hw_config=None, hw_geometry=None, feature_mask=None, allow_pipelined=False, abi_capabilities=0)`
* `MockPlanRuntime(package, *, hw_config=None, ..., allow_pipelined=False, abi_capabilities=0)`
* `run_mock_plan(package, inputs, *, ..., allow_pipelined=False, abi_capabilities=0)` -> `MockPlanResult`
* `execute_mock_plan(package, inputs, *, ...)` / `execute_v6_package(...)` -> primary `np.ndarray`
* `run_mockplan_tier(pkg_bytes, q_in, hw_config, ..., allow_pipelined=False)` -> `(out_arr, meta_dict)`
* `compute_dispatch_waves(steps_or_package, *, force_serial=False, dispatch_mode="waves")`
* `make_default_bo_bases(buffers, *, base=0)` (per-slot 32-bit space-window offsets)
* `relocate_templates(parsed, bo_bases=None, *, allow_pipelined=False)` -> `(patched_templates, bases)`
* `inspect_op_set_base_templates(templates)` -> decoded optional `OP_SET_BASE` pseudo-descriptors
* `build_synthetic_gemm_package(...)` -> `SyntheticGemmPackage` (v6 LCP2/OpRecord/IO-record multi-step / tile-loop tests)
* `set_tile_pipe_depth(package, pipe_depth, *, stages=None, buffer_copies=None)` -> new package bytes
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from litenpu.common import (
    ActType,
    AddrSpaceID,
    ChannelEpilogue,
    D2S_FLAG_CRD,
    D2S_FLAG_S2D,
    DMAOpSubMode,
    DescOpcode,
    DType,
    GATHER_R0_CONST_INDICES,
    GATHER_R0_WEIGHT_TABLE,
    HWTileDesc,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    LOWBIT_GROUP_SIZES,
    LayerFlags,
    OpType,
    PAD_MODE_EDGE,
    PAD_MODE_REFLECT,
    R0_PAD64_IN2,
    REDUCE_MODE_MAX,
    REDUCE_MODE_MIN,
    SOFTMAX_R0_CAUSAL_MASK,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_DECONV_INTERLEAVE,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    align_up,
    anti_conflict_row_stride,
    eval_layernorm_rows_from_params,
    eval_rmsnorm_rows_from_params,
    eval_w4_gemm_from_params,
    eval_softmax_rows_from_params,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    is_w4_double_k,
    prepack_io_bytes,
    requantize_int32,
    unpack_int4_nibbles,
    unpack_weights_w4_from_tiles,
    w4_ntile_weight_bytes,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd
from litenpu.compiler import _plan_contract_gen as pg
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.onnx_frontend.utils import (
    eval_groupnorm_integer,
    eval_prelu_integer,
    eval_resize_bilinear_q16,
    eval_where_bytes,
)
from litenpu.compiler.layout_normalize import BUFFER_SPACE_IDS


# Errors & Public Result Containers ---------------------------------------------------------------

class MockPlanRuntimeError(ValueError):
    """Raised for invalid/unsupported plan execution requests."""

    def __init__(self, message: str, *, code: int | None = None, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(str(message))
        self.code = int(code) if code is not None else None
        self.details = dict(details) if details is not None else {}


class MockPlanUnsupportedError(MockPlanRuntimeError):
    """Raised when a plan uses features outside the v6 mechanical mock runtime scope."""


class MockPlanExecutionFault(MockPlanRuntimeError):
    """Raised on injected/simulated execution abort, error, or timeout faults."""

    def __init__(self, fault_kind: str, message: str, *, code: int, step_index: int = 0) -> None:
        super().__init__(message, code=code, details={"fault_kind": str(fault_kind), "step_index": int(step_index)})
        self.fault_kind = str(fault_kind)
        self.step_index = int(step_index)


@dataclass(frozen=True)
class MockPlanResult:
    """Full deterministic result of one mechanical mock-plan execution."""

    parsed:                  ps.ParsedPackage
    outputs:                 tuple[np.ndarray, ...]
    output:                  np.ndarray
    output_by_tensor_index:  dict[int, np.ndarray]
    buffers:                 tuple[bytearray, ...]
    patched_templates:       bytes
    bo_bases:                tuple[int, ...]
    dispatch_mode:           str
    force_serial:            bool
    dependencies:            tuple[tuple[int, ...], ...]
    dispatch_waves:          tuple[tuple[int, ...], ...]
    dispatch_order:          tuple[int, ...]
    step_stats:              tuple[dict[str, Any], ...]
    metadata:                dict[str, Any]

    @property
    def output_bytes(self) -> bytes:
        return _array_raw_bytes(self.output)

    @property
    def output_by_name(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for idx, arr in self.output_by_tensor_index.items():
            t = self.parsed.tensors[int(idx)]
            if int(t.name_ref) != int(ps.NAME_REF_NONE) and int(t.name_ref) < len(self.parsed.names):
                key = str(self.parsed.names[int(t.name_ref)])
            else:
                key = f"output_{idx}"
            out[key] = arr
        return out


@dataclass(frozen=True)
class SyntheticGemmPackage:
    """Deterministic synthetic GEMM v6 package + expected inputs for tests."""

    pkg_bytes:               bytes
    parsed:                  ps.ParsedPackage
    input_tensor_indices:    tuple[int, ...]
    output_tensor_indices:   tuple[int, ...]
    input_data:              np.ndarray
    weights:                 tuple[np.ndarray, ...]
    epilogue_records:        tuple[tuple[pp.EpilogueRecord, ...], ...]
    independent:             bool
    pipe_depth:              int
    tile_count_per_step:     int
    tile_count_total:        int


@dataclass(frozen=True)
class _PreparedStep:
    index:                   int
    step:                    ps.Step
    op_record:               pp.OpRecord
    op_view:                 "_OpLayer"
    is_compute_hw:           bool
    payload_kind:            int
    gemm_params:             pp.GemmParams | None
    gemm_epilogue_records:   tuple[pp.EpilogueRecord, ...]
    use_gemm_tile_path:      bool
    tile_count:              int
    template_tile_count:     int
    implicit_whole_matrix:   bool
    stages:                  tuple[tuple[int, int], ...]
    loop_pipe_depth:         int
    input_tensor:            Any = None
    input2_tensor:           Any = None
    output_tensor:           Any = None
    is_copy2d_staging:       bool = False
    copy2d_spec:             dict[str, Any] | None = None


@dataclass(frozen=True)
class _Lcp2Info:
    header:        pp.ConstantsHeader
    regions:       dict[str, bytes]
    op_records:    tuple[pp.OpRecord, ...]
    io_records:    tuple[pp.V6IoRecord, ...]
    state_inout:   dict[str, Any] | None = None


# Constants & Low-Level Helpers -------------------------------------------------------------------

DEFAULT_BO_BASE = 0
_GEMM_PAYLOAD_BYTES = int(ps.LP_COMPUTE_PAYLOAD_BYTES)
_TEMPLATE_BYTES = int(pp.HW_TILE_DESC_BYTES)
_EPILOGUE_BYTES = int(pp.EPILOGUE_RECORD_BYTES)
_SLOT_NONE = int(pp.OP_RECORD_SLOT_NONE)


def _fail_plan(code: int, message: str, **details: Any) -> None:
    raise ps.PlanValidationError(int(code), str(message), details)


def _np_dtype_from_code(code: int, *, where: str = "dtype") -> np.dtype:
    c = int(code) & 0xFF
    if c == int(DType.INT8):
        return np.dtype(np.int8)
    if c == int(DType.UINT8):
        return np.dtype(np.uint8)
    if c == int(DType.INT32):
        return np.dtype(np.int32)
    raise MockPlanUnsupportedError(
        f"Mechanical mockplan supports INT8/UINT8/INT32 bytes, got dtype code {c} at {where}."
    )


def _np_dt(dt_code: int) -> np.dtype:
    return _np_dtype_from_code(dt_code, where="op dtype")


def _array_raw_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr).view(np.uint8).reshape(-1).tobytes()


def _wrap_i32(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.int64)
    return (((v + 0x80000000) & 0xFFFFFFFF) - 0x80000000).astype(np.int64)


def _align_up_int(value: int, alignment: int) -> int:
    a = max(1, int(alignment))
    return (int(value) + a - 1) // a * a


def _s8_from_byte(val: int) -> int:
    b = int(val) & 0xFF
    return b - 256 if b >= 128 else b


def _v6_from_s8_for_dtype(val: int, dt_code: int) -> int:
    if (int(dt_code) & 0xFF) == int(DType.UINT8):
        return int(val) & 0xFF
    return _s8_from_byte(val)


def _unpack_pads(pads_packed: int) -> tuple[int, int, int, int]:
    return (
        (int(pads_packed) >> 24) & 0xFF,
        (int(pads_packed) >> 16) & 0xFF,
        (int(pads_packed) >> 8) & 0xFF,
        int(pads_packed) & 0xFF,
    )


# LCP2 / OpRecord / V6IoRecord Validation ---------------------------------------------------------

def _validate_op_record(idx: int, rec: pp.OpRecord) -> None:
    rec.validate()
    try:
        OpType(int(rec.op_type))
    except ValueError:
        _fail_plan(ps.LP_ERR_BAD_PACKAGE, f"OpRecord {idx} has unknown op_type {rec.op_type}", index=idx)
    for field_name in ("in_dtype", "w_dtype"):
        val = int(getattr(rec, field_name))
        if val not in (int(DType.INT8), int(DType.UINT8), int(DType.INT4), int(DType.UINT4), int(DType.INT32)):
            _fail_plan(
                ps.LP_ERR_BAD_PACKAGE,
                f"OpRecord {idx} has invalid {field_name}={val}",
                index=idx,
            )
    out_code = int(rec.out_dtype) & 0xFF
    if out_code not in (int(DType.INT8), int(DType.UINT8), int(DType.INT4), int(DType.UINT4), int(DType.INT32)):
        _fail_plan(
            ps.LP_ERR_BAD_PACKAGE,
            f"OpRecord {idx} has invalid out_dtype code {out_code}",
            index=idx,
        )
    if int(rec.reserved_slot) != 0:
        _fail_plan(ps.LP_ERR_BAD_PLAN, "OpRecord reserved_slot must be zero", index=idx)
    for name in ("input_slot", "output_slot", "weight_slot", "epilogue_slot"):
        val = int(getattr(rec, name))
        if val < 0 or val > 6:
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"OpRecord {name}={val} out of range (expected 0..6)",
                index=idx,
            )
    if int(rec.input2_slot) != _SLOT_NONE and not (0 <= int(rec.input2_slot) <= 6):
        _fail_plan(
            ps.LP_ERR_BAD_PLAN,
            f"OpRecord input2_slot={rec.input2_slot} out of range",
            index=idx,
        )


def _validate_lcp2_package(parsed: ps.ParsedPackage) -> _Lcp2Info:
    constants = bytes(parsed.constants)
    if len(constants) == 0:
        _fail_plan(ps.LP_ERR_BAD_PACKAGE, "v6 package is missing its LCP2 CONSTANTS section")
    try:
        hdr = pp.unpack_constants_header(constants)
    except ValueError as exc:
        _fail_plan(ps.LP_ERR_BAD_PACKAGE, f"invalid LCP2 CONSTANTS header: {exc}")
    regions: dict[str, bytes] = {}
    for name in pp.CONSTANTS_REGION_NAMES:
        off = int(getattr(hdr, f"{name}_offset"))
        size = int(getattr(hdr, f"{name}_size"))
        regions[name] = constants[off:off + size]
    if int(hdr.record_count) != len(parsed.steps):
        _fail_plan(
            ps.LP_ERR_BAD_PACKAGE,
            f"CONSTANTS record_count {hdr.record_count} != plan step_count {len(parsed.steps)}",
            record_count=int(hdr.record_count),
            step_count=len(parsed.steps),
        )
    op_raw = regions["op_records"]
    if len(op_raw) != len(parsed.steps) * int(pp.OP_RECORD_BYTES):
        _fail_plan(
            ps.LP_ERR_BAD_PACKAGE,
            "CONSTANTS op_records region length does not match step_count*128",
            op_records_size=len(op_raw),
            step_count=len(parsed.steps),
        )
    try:
        op_records = pp.unpack_op_records(op_raw, len(parsed.steps))
    except ValueError as exc:
        _fail_plan(ps.LP_ERR_BAD_PACKAGE, f"invalid OpRecord table: {exc}")
    for idx, rec in enumerate(op_records):
        _validate_op_record(idx, rec)

    io_raw = regions["io_records"]
    if len(io_raw) % int(pp.V6_IO_RECORD_BYTES) != 0:
        _fail_plan(
            ps.LP_ERR_BAD_PACKAGE,
            "CONSTANTS io_records region length is not a multiple of 64",
            io_records_size=len(io_raw),
        )
    try:
        io_records = pp.unpack_v6_io_records(io_raw) if io_raw else ()
    except ValueError as exc:
        _fail_plan(ps.LP_ERR_BAD_PACKAGE, f"invalid V6IoRecord table: {exc}")
    if len(io_records) != int(parsed.plan_header.num_io):
        _fail_plan(
            ps.LP_ERR_BAD_PLAN,
            f"io_records count {len(io_records)} != plan num_io {int(parsed.plan_header.num_io)}",
            io_count=len(io_records),
            num_io=int(parsed.plan_header.num_io),
        )
    for idx, rec in enumerate(io_records):
        if int(rec.direction) not in (IO_DIR_INPUT, IO_DIR_OUTPUT, IO_DIR_STATE_INOUT):
            _fail_plan(
                ps.LP_ERR_BAD_PACKAGE,
                f"V6IoRecord {idx} invalid direction {rec.direction}",
                index=idx,
            )
        if io_binding_requires_prepack(rec):
            try:
                io_binding_storage_bytes(rec)
            except ValueError as exc:
                _fail_plan(
                    ps.LP_ERR_BAD_PACKAGE,
                    f"V6IoRecord {idx} invalid prepack metadata: {exc}",
                    index=idx,
                )

    state_inout_meta: dict[str, Any] | None = None
    state_entries = [
        (idx, rec) for idx, rec in enumerate(io_records)
        if int(rec.direction) == int(IO_DIR_STATE_INOUT)
    ]
    if len(state_entries) > 1:
        _fail_plan(
            ps.LP_ERR_BAD_PLAN,
            f"STATE_INOUT v0 supports at most one STATE_INOUT IO record; found {len(state_entries)}",
            state_io_count=len(state_entries),
        )
    if len(state_entries) == 1:
        rec_idx, s_rec = state_entries[0]
        try:
            pp.validate_v6_io_records_state_inout(io_records)
        except ValueError as exc:
            _fail_plan(ps.LP_ERR_BAD_PLAN, str(exc), io_record_index=rec_idx)
        for s_idx, step in enumerate(parsed.steps):
            if int(step.kind) != int(ps.StepKind.COMPUTE_HW):
                _fail_plan(
                    ps.LP_ERR_UNSUPPORTED_OP,
                    f"STATE_INOUT v0 requires pure-HW plan; step {s_idx} has kind {int(step.kind)}",
                    step=s_idx,
                )
        for r_idx, op_rec in enumerate(op_records):
            if (int(op_rec.layer_flags) & int(LayerFlags.HW_ACCELERATED)) == 0:
                _fail_plan(
                    ps.LP_ERR_UNSUPPORTED_OP,
                    f"STATE_INOUT v0 requires pure-HW plan; step {r_idx} is not HW_ACCELERATED",
                    step=r_idx,
                )
            if (int(op_rec.layer_flags) & int(LayerFlags.IM2COL_NEEDED)) != 0:
                _fail_plan(
                    ps.LP_ERR_UNSUPPORTED_OP,
                    f"STATE_INOUT v0 requires pure-HW plan; step {r_idx} requires CPU im2col prepass",
                    step=r_idx,
                )
        in_matches = []
        out_matches = []
        for t_idx, t in enumerate(parsed.tensors):
            if len(t.spans) != 1:
                continue
            sp = t.spans[0]
            if int(sp.byte_offset) != int(s_rec.arena_offset) or int(sp.byte_len) != int(s_rec.byte_size):
                continue
            slot = int(sp.buffer_slot)
            if 0 <= slot < len(parsed.buffers):
                owner = int(parsed.buffers[slot].owner_class)
                if owner == int(ps.BufferOwner.INPUT):
                    in_matches.append(int(t_idx))
                elif owner == int(ps.BufferOwner.OUTPUT):
                    out_matches.append(int(t_idx))
        if len(in_matches) != 1 or len(out_matches) != 1:
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                (
                    f"STATE_INOUT record '{s_rec.name}' at offset {int(s_rec.arena_offset)} must "
                    f"resolve uniquely to 1 INPUT and 1 OUTPUT tensor (found in={in_matches}, out={out_matches})"
                ),
                io_record_index=rec_idx,
            )
        t_in_idx = in_matches[0]
        t_out_idx = out_matches[0]
        t_in = parsed.tensors[t_in_idx]
        t_out = parsed.tensors[t_out_idx]
        if int(t_in.dtype) != int(s_rec.dtype) or int(t_out.dtype) != int(s_rec.dtype):
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"STATE_INOUT tensor dtype mismatch: in={int(t_in.dtype)}, out={int(t_out.dtype)}, rec={int(s_rec.dtype)}",
                io_record_index=rec_idx,
            )
        if (
            int(t_in.valid_m) != int(t_out.valid_m)
            or int(t_in.valid_n) != int(t_out.valid_n)
            or tuple(t_in.dims) != tuple(t_out.dims)
        ):
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"STATE_INOUT tensor shape mismatch: in=({t_in.valid_m},{t_in.valid_n}), out=({t_out.valid_m},{t_out.valid_n})",
                io_record_index=rec_idx,
            )
        if (
            int(t_in.layout_kind) != int(ps.LayoutKind.RAW)
            or int(t_out.layout_kind) != int(ps.LayoutKind.RAW)
        ):
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"STATE_INOUT tensors must use RAW layout_kind (0); got in={int(t_in.layout_kind)}, out={int(t_out.layout_kind)}",
                io_record_index=rec_idx,
            )
        if (
            int(t_in.row_stride_bytes) != int(s_rec.row_stride_bytes)
            or int(t_out.row_stride_bytes) != int(s_rec.row_stride_bytes)
        ):
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"STATE_INOUT tensors must match contiguous row_stride_bytes {int(s_rec.row_stride_bytes)}",
                io_record_index=rec_idx,
            )

        def _t_name(t_obj: ps.TensorDesc, fallback: str) -> str:
            nr = int(t_obj.name_ref)
            if nr != int(ps.NAME_REF_NONE) and 0 <= nr < len(parsed.names):
                return str(parsed.names[nr])
            return str(fallback)

        ndim_s = max(1, min(4, int(s_rec.ndim)))
        shape_s = (int(s_rec.shape0), int(s_rec.shape1), int(s_rec.shape2), int(s_rec.shape3))[:ndim_s]
        state_inout_meta = {
            "io_record_index": int(rec_idx),
            "io_record_name": str(s_rec.name),
            "input_name": _t_name(t_in, str(s_rec.name)),
            "output_name": _t_name(t_out, str(s_rec.name)),
            "input_index": sum(
                1 for i in range(rec_idx)
                if int(io_records[i].direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
            ),
            "output_index": sum(
                1 for i in range(rec_idx)
                if int(io_records[i].direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
            ),
            "input_tensor_index": int(t_in_idx),
            "output_tensor_index": int(t_out_idx),
            "input_slot": int(t_in.spans[0].buffer_slot),
            "output_slot": int(t_out.spans[0].buffer_slot),
            "arena_offset": int(s_rec.arena_offset),
            "byte_size": int(s_rec.byte_size),
            "shape": [int(d) for d in shape_s],
            "dtype": DType(int(s_rec.dtype)).name,
        }

    # Per-step payload mapping validation (WP3A/3B frozen contract).
    step_count = len(parsed.steps)
    for idx, step in enumerate(parsed.steps):
        pk = int(step.payload_kind)
        if pk == int(ps.PayloadKind.GEMM):
            if int(step.kind) != int(ps.StepKind.COMPUTE_HW):
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {idx} non-COMPUTE_HW step must not carry GEMM payload",
                    step=idx,
                )
            if int(step.payload_size) != _GEMM_PAYLOAD_BYTES:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {idx} GEMM payload_size {step.payload_size} != 32",
                    step=idx,
                )
            p_off = int(step.payload_offset)
            if p_off < 0 or p_off + _GEMM_PAYLOAD_BYTES > len(constants):
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} ComputePayload range exceeds CONSTANTS", step=idx)
            try:
                cp = ps.ComputePayload.unpack(constants[p_off:p_off + _GEMM_PAYLOAD_BYTES])
            except ValueError as exc:
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} invalid ComputePayload: {exc}", step=idx)
            if int(cp.op_kind) != int(pp.PAYLOAD_OP_KIND_GEMM):
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} ComputePayload op_kind != GEMM", step=idx)
            if int(cp.params_size) != int(pp.GEMM_PARAMS_BYTES):
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {idx} ComputePayload params_size {cp.params_size} != {int(pp.GEMM_PARAMS_BYTES)}",
                    step=idx,
                )
            par_off = int(cp.params_offset)
            if par_off < 0 or par_off + int(cp.params_size) > len(constants):
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} GemmParams range exceeds CONSTANTS", step=idx)
            try:
                gp = pp.unpack_gemm_params(constants[par_off:par_off + int(cp.params_size)])
            except ValueError as exc:
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} invalid GemmParams: {exc}", step=idx)
            if int(gp.version) != int(pp.GEMM_PARAMS_VERSION):
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} unsupported GemmParams version {gp.version}", step=idx)
            if int(gp.weight_offset) + int(gp.weight_bytes) > len(constants):
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} GemmParams weight range exceeds CONSTANTS", step=idx)
            if int(gp.epilogue_offset) + int(gp.epilogue_count) * _EPILOGUE_BYTES > len(constants):
                _fail_plan(ps.LP_ERR_BAD_PLAN, f"step {idx} GemmParams epilogue range exceeds CONSTANTS", step=idx)
        else:
            expected_off = int(hdr.op_records_offset) + idx * int(pp.OP_RECORD_BYTES)
            if int(step.payload_size) != int(pp.OP_RECORD_BYTES) or int(step.payload_offset) != expected_off:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    (
                        f"step {idx} payload_kind NONE must reference OpRecord[{idx}] at "
                        f"offset {expected_off} with size {int(pp.OP_RECORD_BYTES)}"
                    ),
                    step=idx,
                    payload_offset=int(step.payload_offset),
                    payload_size=int(step.payload_size),
                    expected_offset=expected_off,
                    expected_size=int(pp.OP_RECORD_BYTES),
                )
    return _Lcp2Info(
        header=hdr,
        regions=regions,
        op_records=op_records,
        io_records=io_records,
        state_inout=state_inout_meta,
    )


_SLOT_INPUT = 0
_SLOT_ARENA = 4
_SLOT_OUTPUT = 5
_SLOT_ARENA_DDR = 6
_COPY2D_MAX_STREAM_ROWS = 32768


def _decode_hwd_descriptor(raw: bytes) -> dict[str, int]:
    """Decode one 64-byte HWTileDesc using generated contract helpers."""
    desc = pp.unpack_hw_tile_desc(raw)
    flags_bf = hwd.unpack_field_word("flags", int(desc.flags))
    quant_bf = hwd.unpack_field_word("quant_cfg", int(desc.quant_cfg))
    spatial_bf = hwd.unpack_field_word("spatial_cfg", int(desc.spatial_cfg))
    window_bf = hwd.unpack_field_word("window_cfg", int(desc.window_cfg))
    as_bf = hwd.unpack_field_word("addr_space_cfg", int(desc.addr_space_cfg))
    return {
        "in_base": int(desc.in_base),
        "weight_base": int(desc.weight_base),
        "epi_base": int(desc.epi_base),
        "out_base": int(desc.out_base),
        "in_row_stride": int(desc.in_row_stride),
        "out_row_stride": int(desc.out_row_stride),
        "k_len": int(desc.k_len),
        "opcode": int(as_bf["opcode"]),
        "op_space_id": int(as_bf["op_space_id"]),
        "op_mode": int(flags_bf["op_mode"]),
        "dma_submode": int(window_bf["aux"]),
        "stream_rows": int(spatial_bf["lo16"]),
        "in_space": int(as_bf["in_space"]),
        "out_space": int(as_bf["out_space"]),
        "in2_space": int(as_bf["in2_space"]),
        "lut_space": int(as_bf["lut_space"]),
        "tile_blocked_in": int(quant_bf["tile_blocked_in"]),
    }


def _effective_onchip_cap(parsed: ps.ParsedPackage, hw_config: HardwareConfig | None) -> int:
    if hw_config is not None:
        return int(hw_config.onchip_arena_bytes)
    return max(0, int(parsed.hw_geometry.onchip_arena_bytes))


def _validate_adr0026_contracts(
    parsed: ps.ParsedPackage,
    lcp2: _Lcp2Info,
    *,
    hw_config: HardwareConfig | None = None,
) -> dict[str, Any]:
    """Validate ADR-0026 ONCHIP capacity, slot 4/6 single-space, external IO, and COPY_2D invariants."""
    onchip_cap = _effective_onchip_cap(parsed, hw_config)
    req_onchip = int(parsed.plan_header.total_onchip_bytes)
    if req_onchip > onchip_cap:
        _fail_plan(
            ps.LP_ERR_ARENA_TOO_SMALL,
            f"plan requires {req_onchip} B ONCHIP scratchpad, exceeding capacity {onchip_cap} B",
            required_onchip_bytes=req_onchip,
            available_onchip_bytes=onchip_cap,
        )

    input_slots = {
        int(b.slot) for b in parsed.buffers
        if int(b.owner_class) == int(ps.BufferOwner.INPUT)
    }
    output_slots = {
        int(b.slot) for b in parsed.buffers
        if int(b.owner_class) == int(ps.BufferOwner.OUTPUT)
    }
    slot_layout_kinds: dict[int, set[int]] = {}
    for t_idx, t in enumerate(parsed.tensors):
        lk = int(t.layout_kind)
        if lk == int(ps.LayoutKind.TILED_BLOCKED):
            _fail_plan(
                ps.LP_ERR_UNSUPPORTED_OP,
                f"tensor {t_idx} uses forbidden LayoutKind.TILED_BLOCKED (2)",
                tensor=t_idx,
                layout_kind=lk,
            )
        for sp in t.spans:
            s_i = int(sp.buffer_slot)
            off_i = int(sp.byte_offset)
            len_i = int(sp.byte_len)
            slot_layout_kinds.setdefault(s_i, set()).add(lk)
            if lk == int(ps.LayoutKind.ONCHIP):
                if s_i in input_slots or s_i in output_slots:
                    _fail_plan(
                        ps.LP_ERR_BAD_PLAN,
                        f"external IO tensor {t_idx} cannot bind directly to ONCHIP space (slot {s_i})",
                        tensor=t_idx,
                        slot=s_i,
                    )
                if s_i != _SLOT_ARENA:
                    _fail_plan(
                        ps.LP_ERR_BAD_PLAN,
                        f"ONCHIP tensor {t_idx} must bind to slot 4, got slot {s_i}",
                        tensor=t_idx,
                        slot=s_i,
                    )
                if onchip_cap <= 0 or off_i + len_i > onchip_cap:
                    _fail_plan(
                        ps.LP_ERR_ARENA_TOO_SMALL,
                        f"ONCHIP tensor {t_idx} span [{off_i},{off_i + len_i}) exceeds "
                        f"onchip_arena_bytes={onchip_cap}",
                        tensor=t_idx,
                        required_onchip_bytes=off_i + len_i,
                        available_onchip_bytes=onchip_cap,
                    )

    for s_i, kinds in sorted(slot_layout_kinds.items()):
        if int(ps.LayoutKind.ONCHIP) in kinds and len(kinds) > 1:
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"buffer slot {s_i} mixes ONCHIP and non-ONCHIP tensor layouts {sorted(kinds)}",
                slot=s_i,
            )

    op_views = tuple(_OpLayer(rec) for rec in lcp2.op_records)
    any_op_onchip = any(
        (ov.in_onchip or ov.in2_onchip or ov.out_onchip)
        for ov in op_views
        if int(ov.op_type) != int(OpType.NOP)
    )
    slot4_is_onchip = bool(
        int(ps.LayoutKind.ONCHIP) in slot_layout_kinds.get(_SLOT_ARENA, set())
        or any_op_onchip
        or req_onchip > 0
    )
    if slot4_is_onchip:
        if onchip_cap <= 0:
            _fail_plan(
                ps.LP_ERR_ARENA_TOO_SMALL,
                "plan uses ONCHIP scratchpad but target onchip_arena_bytes == 0",
                available_onchip_bytes=0,
            )
        if len(parsed.buffers) > _SLOT_ARENA and int(parsed.buffers[_SLOT_ARENA].size) > onchip_cap:
            _fail_plan(
                ps.LP_ERR_ARENA_TOO_SMALL,
                f"ONCHIP buffer slot 4 size {int(parsed.buffers[_SLOT_ARENA].size)} exceeds "
                f"onchip_arena_bytes={onchip_cap}",
                required_onchip_bytes=int(parsed.buffers[_SLOT_ARENA].size),
                available_onchip_bytes=onchip_cap,
            )

    relocs_by_desc: dict[int, list[ps.Reloc]] = {}
    for rel in parsed.relocs:
        d_start = (int(rel.template_byte_offset) // _TEMPLATE_BYTES) * _TEMPLATE_BYTES
        relocs_by_desc.setdefault(d_start, []).append(rel)

    state_lo = int(lcp2.state_inout["arena_offset"]) if lcp2.state_inout is not None else -1
    state_hi = (
        state_lo + int(lcp2.state_inout["byte_size"])
        if lcp2.state_inout is not None else -1
    )

    copy2d_specs: dict[int, dict[str, Any]] = {}
    tile_blocked_in_steps: list[int] = []
    tile_blocked_out_steps: list[int] = []
    external_io_slots = input_slots | output_slots
    geom_tk = int(parsed.hw_geometry.tile_k)
    geom_tn = int(parsed.hw_geometry.tile_n)
    for step_idx, (step, ov) in enumerate(zip(parsed.steps, op_views)):
        if int(ov.op_type) == int(OpType.NOP):
            continue
        ov_tb_in = (
            (int(ov.flags) & int(LayerFlags.TILE_BLOCKED_IN)) != 0
            and (int(ov.flags) & int(LayerFlags.IM2COL_NEEDED)) == 0
        )
        ov_tb_out = (int(ov.flags) & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        if int(ov.input_slot) in input_slots:
            if ov.in_onchip:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {step_idx} binds external INPUT slot {ov.input_slot} to ONCHIP space",
                    step=step_idx,
                    slot=int(ov.input_slot),
                )
        if int(ov.input_slot) in external_io_slots and ov_tb_in:
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"step {step_idx} binds external IO slot {ov.input_slot} as tile-blocked view",
                step=step_idx,
                slot=int(ov.input_slot),
            )
        if int(ov.input2_slot) != _SLOT_NONE and int(ov.input2_slot) in input_slots:
            if ov.in2_onchip:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {step_idx} binds external INPUT2 slot {ov.input2_slot} to ONCHIP space",
                    step=step_idx,
                    slot=int(ov.input2_slot),
                )
        if int(ov.output_slot) in output_slots:
            if ov.out_onchip:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {step_idx} binds external OUTPUT slot {ov.output_slot} to ONCHIP space",
                    step=step_idx,
                    slot=int(ov.output_slot),
                )
        if int(ov.output_slot) in external_io_slots and ov_tb_out:
            _fail_plan(
                ps.LP_ERR_BAD_PLAN,
                f"step {step_idx} binds external IO slot {ov.output_slot} as tile-blocked view",
                step=step_idx,
                slot=int(ov.output_slot),
            )
        if ov_tb_in:
            tile_blocked_in_steps.append(int(step_idx))
        if ov_tb_out:
            tile_blocked_out_steps.append(int(step_idx))

        for slot_val, is_oc, role in (
            (int(ov.input_slot), ov.in_onchip, "in"),
            (int(ov.input2_slot), ov.in2_onchip, "in2"),
            (int(ov.output_slot), ov.out_onchip, "out"),
        ):
            if slot_val == _SLOT_NONE:
                continue
            if is_oc and slot_val != _SLOT_ARENA:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {step_idx} {role} marks ONCHIP on non-ONCHIP slot {slot_val}",
                    step=step_idx,
                    slot=slot_val,
                )
            if slot4_is_onchip and slot_val == _SLOT_ARENA and not is_oc:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"step {step_idx} {role} accesses ONCHIP slot 4 without ONCHIP space flag",
                    step=step_idx,
                    slot=slot_val,
                )

        step_descs: list[tuple[int, dict[str, int], dict[int, ps.Reloc]]] = []
        if int(step.template_size) > 0:
            num_d = int(step.template_size) // _TEMPLATE_BYTES
            for di in range(num_d):
                d_off = int(step.template_offset) + di * _TEMPLATE_BYTES
                info = _decode_hwd_descriptor(parsed.templates[d_off : d_off + _TEMPLATE_BYTES])
                d_rels = {
                    int(r.template_byte_offset) - d_off: r
                    for r in relocs_by_desc.get(d_off, ())
                }
                opcode = int(info["opcode"])
                if opcode == int(DescOpcode.OP_SET_BASE):
                    if int(info["op_space_id"]) == int(AddrSpaceID.ONCHIP):
                        _fail_plan(
                            ps.LP_ERR_BAD_PACKAGE,
                            f"step {step_idx} desc {di} uses forbidden OP_SET_BASE on ONCHIP space 7",
                            step=step_idx,
                            desc=di,
                        )
                elif opcode == int(DescOpcode.TILE):
                    if (
                        int(info["in_space"]) in (int(AddrSpaceID.INPUT), int(AddrSpaceID.OUTPUT))
                        and int(info["tile_blocked_in"]) != 0
                    ):
                        _fail_plan(
                            ps.LP_ERR_BAD_PLAN,
                            f"step {step_idx} desc {di} binds external IO space {int(info['in_space'])} as tile-blocked",
                            step=step_idx,
                            desc=di,
                        )
                    if (
                        int(info["op_mode"]) == int(HWOpMode.GEMM)
                        and int(info["tile_blocked_in"]) != 0
                        and geom_tk > 0
                        and int(info["in_row_stride"]) != geom_tk
                    ):
                        _fail_plan(
                            ps.LP_ERR_BAD_PLAN,
                            f"step {step_idx} desc {di} tile_blocked_in requires contiguous "
                            f"in_row_stride == tile_k ({geom_tk}), got {int(info['in_row_stride'])}",
                            step=step_idx,
                            desc=di,
                        )
                    if (
                        ov_tb_out
                        and int(info["op_mode"]) == int(HWOpMode.GEMM)
                        and geom_tn > 0
                        and int(info["out_row_stride"]) != geom_tn
                    ):
                        _fail_plan(
                            ps.LP_ERR_BAD_PLAN,
                            f"step {step_idx} desc {di} TILE_BLOCKED_OUT requires contiguous "
                            f"out_row_stride == tile_n ({geom_tn}), got {int(info['out_row_stride'])}",
                            step=step_idx,
                            desc=di,
                        )
                    for f_off, sp_key in (
                        (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), "in_space"),
                        (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), "out_space"),
                        (int(pp.HW_TILE_DESC_OFFSET_IN2_BASE), "in2_space"),
                    ):
                        sp_val = int(info[sp_key])
                        rel = d_rels.get(f_off)
                        if sp_val == int(AddrSpaceID.ONCHIP):
                            if onchip_cap <= 0:
                                _fail_plan(
                                    ps.LP_ERR_ARENA_TOO_SMALL,
                                    f"step {step_idx} desc {di} accesses ONCHIP when onchip_arena_bytes == 0",
                                    step=step_idx,
                                    desc=di,
                                )
                            if rel is not None and int(rel.bo_slot) != _SLOT_ARENA:
                                _fail_plan(
                                    ps.LP_ERR_BAD_PLAN,
                                    f"step {step_idx} desc {di} binds {sp_key}=ONCHIP to non-ONCHIP slot {int(rel.bo_slot)}",
                                    step=step_idx,
                                    desc=di,
                                    slot=int(rel.bo_slot),
                                )
                        elif (
                            slot4_is_onchip
                            and rel is not None
                            and int(rel.bo_slot) == _SLOT_ARENA
                            and sp_val != int(AddrSpaceID.ARENA)
                        ):
                            _fail_plan(
                                ps.LP_ERR_BAD_PLAN,
                                f"step {step_idx} desc {di} binds ONCHIP slot 4 to non-arena {sp_key}={sp_val}",
                                step=step_idx,
                                desc=di,
                                space=sp_val,
                            )
                    if (
                        int(info["op_mode"]) == int(HWOpMode.DMA_2D_OP)
                        and int(info["dma_submode"]) == int(DMAOpSubMode.COPY_2D)
                        and (
                            int(info["in_space"]) == int(AddrSpaceID.ONCHIP)
                            or int(info["out_space"]) == int(AddrSpaceID.ONCHIP)
                        )
                    ):
                        rows = int(info["stream_rows"])
                        k_len = int(info["k_len"])
                        if int(info["in_space"]) == int(AddrSpaceID.ONCHIP):
                            in_rel = d_rels.get(int(pp.HW_TILE_DESC_OFFSET_IN_BASE))
                            oc_off = int(in_rel.bo_byte_offset) if in_rel is not None else int(info["in_base"])
                            oc_stride = int(info["in_row_stride"]) if rows > 1 else k_len
                            oc_end = oc_off + (max(0, rows - 1) * oc_stride) + k_len
                            if oc_end > onchip_cap:
                                _fail_plan(
                                    ps.LP_ERR_ARENA_TOO_SMALL,
                                    f"step {step_idx} COPY_2D ONCHIP read [{oc_off},{oc_end}) exceeds {onchip_cap}",
                                    step=step_idx,
                                    required_onchip_bytes=oc_end,
                                    available_onchip_bytes=onchip_cap,
                                )
                        if int(info["out_space"]) == int(AddrSpaceID.ONCHIP):
                            out_rel = d_rels.get(int(pp.HW_TILE_DESC_OFFSET_OUT_BASE))
                            oc_off = int(out_rel.bo_byte_offset) if out_rel is not None else int(info["out_base"])
                            oc_stride = int(info["out_row_stride"]) if rows > 1 else k_len
                            oc_end = oc_off + (max(0, rows - 1) * oc_stride) + k_len
                            if oc_end > onchip_cap:
                                _fail_plan(
                                    ps.LP_ERR_ARENA_TOO_SMALL,
                                    f"step {step_idx} COPY_2D ONCHIP write [{oc_off},{oc_end}) exceeds {onchip_cap}",
                                    step=step_idx,
                                    required_onchip_bytes=oc_end,
                                    available_onchip_bytes=onchip_cap,
                                )
                step_descs.append((d_off, info, d_rels))

        is_staging_candidate = (
            int(step.kind) == int(ps.StepKind.COMPUTE_HW)
            and int(step.engine_id) == int(ps.EngineId.DMA2D)
            and int(ov.op_type) in (int(OpType.SLICE), int(OpType.CONCAT))
            and (int(ov.flags) & int(LayerFlags.HW_ACCELERATED)) != 0
            and (int(ov.flags) & int(LayerFlags.FUSED_LUT)) == 0
            and (bool(ov.in_onchip) ^ bool(ov.out_onchip))
            and (
                (int(ov.input_slot) == _SLOT_INPUT and int(ov.output_slot) == _SLOT_ARENA)
                or (int(ov.input_slot) == _SLOT_ARENA and int(ov.output_slot) == _SLOT_OUTPUT)
            )
            and (int(ov.in_h) * int(ov.in_w)) == (int(ov.out_h) * int(ov.out_w))
            and int(ov.in_c) == int(ov.out_c)
            and int(ov.pads_packed) == 0
            and int(ov.aux_u16) == 0
        )
        if is_staging_candidate:
            if len(step_descs) != 1:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"standalone COPY_2D ONCHIP staging step {step_idx} must contain strictly 1 "
                    f"descriptor, found {len(step_descs)} (scatter COPY_2D forbidden)",
                    step=step_idx,
                    descriptor_count=len(step_descs),
                )
            _d_off, info, d_rels = step_descs[0]
            if (
                int(info["opcode"]) != int(DescOpcode.TILE)
                or int(info["op_mode"]) != int(HWOpMode.DMA_2D_OP)
                or int(info["dma_submode"]) != int(DMAOpSubMode.COPY_2D)
            ):
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"staging step {step_idx} template is not a DMA_2D_OP/COPY_2D TILE descriptor",
                    step=step_idx,
                )
            is_copy_in = bool(ov.out_onchip and not ov.in_onchip)
            exp_in_sp = int(AddrSpaceID.INPUT) if is_copy_in else int(AddrSpaceID.ONCHIP)
            exp_out_sp = int(AddrSpaceID.ONCHIP) if is_copy_in else int(AddrSpaceID.OUTPUT)
            if int(info["in_space"]) != exp_in_sp or int(info["out_space"]) != exp_out_sp:
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"staging COPY_2D step {step_idx} space mismatch: "
                    f"got ({info['in_space']}->{info['out_space']}), expected ({exp_in_sp}->{exp_out_sp})",
                    step=step_idx,
                )
            rows = int(info["stream_rows"])
            row_bytes = int(info["k_len"])
            in_stride = int(info["in_row_stride"])
            out_stride = int(info["out_row_stride"])
            if (
                rows <= 0
                or rows > _COPY2D_MAX_STREAM_ROWS
                or row_bytes <= 0
                or in_stride != row_bytes
                or out_stride != row_bytes
            ):
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"staging COPY_2D step {step_idx} must be contiguous row-major "
                    f"(rows={rows}, k_len={row_bytes}, strides=({in_stride},{out_stride}))",
                    step=step_idx,
                )
            if hw_config is not None and HWFeature.POINTWISE not in hw_config.features:
                _fail_plan(
                    ps.LP_ERR_HW_CAPS_MISMATCH,
                    f"staging COPY_2D step {step_idx} requires HWFeature.POINTWISE",
                    step=step_idx,
                )
            in_rel = d_rels.get(int(pp.HW_TILE_DESC_OFFSET_IN_BASE))
            out_rel = d_rels.get(int(pp.HW_TILE_DESC_OFFSET_OUT_BASE))
            in_slot = int(in_rel.bo_slot) if in_rel is not None else int(ov.input_slot)
            out_slot = int(out_rel.bo_slot) if out_rel is not None else int(ov.output_slot)
            in_off = int(in_rel.bo_byte_offset) if in_rel is not None else int(ov.in_arena_off)
            out_off = int(out_rel.bo_byte_offset) if out_rel is not None else int(ov.out_arena_off)
            if in_slot != int(ov.input_slot) or out_slot != int(ov.output_slot):
                _fail_plan(
                    ps.LP_ERR_BAD_PLAN,
                    f"staging COPY_2D step {step_idx} reloc slots ({in_slot}->{out_slot}) "
                    f"disagree with OpRecord ({ov.input_slot}->{ov.output_slot})",
                    step=step_idx,
                )
            total_bytes = rows * row_bytes
            if state_lo >= 0:
                ext_off = in_off if is_copy_in else out_off
                ext_end = ext_off + total_bytes
                if not (ext_end <= state_lo or ext_off >= state_hi):
                    _fail_plan(
                        ps.LP_ERR_BAD_PLAN,
                        f"staging COPY_2D step {step_idx} cannot stage STATE_INOUT buffer into ONCHIP",
                        step=step_idx,
                    )
            copy2d_specs[step_idx] = {
                "direction": "copy_in" if is_copy_in else "copy_out",
                "in_slot": in_slot,
                "out_slot": out_slot,
                "in_off": in_off,
                "out_off": out_off,
                "in_onchip": not is_copy_in,
                "out_onchip": is_copy_in,
                "in_space": int(info["in_space"]),
                "out_space": int(info["out_space"]),
                "rows": rows,
                "row_bytes": row_bytes,
                "in_stride": in_stride,
                "out_stride": out_stride,
                "total_bytes": total_bytes,
            }

    return {
        "onchip_cap": int(onchip_cap),
        "slot4_is_onchip": bool(slot4_is_onchip),
        "has_slot6_ddr_sibling": bool(len(parsed.buffers) > _SLOT_ARENA_DDR),
        "copy2d_specs": copy2d_specs,
        "tile_blocked_in_steps": tuple(tile_blocked_in_steps),
        "tile_blocked_out_steps": tuple(tile_blocked_out_steps),
    }


# Package Loading / Validation --------------------------------------------------------------------

def load_v6_package(
    package: Any,
    *,
    hw_config: HardwareConfig | None = None,
    hw_geometry: Any = None,
    feature_mask: int | None = None,
    validate: bool = True,
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> ps.ParsedPackage:
    """Load and validate a v6 package (bytes/path/ParsedPackage/Plan/V6CompileResult)."""
    expected_geom = hw_geometry
    if expected_geom is None and hw_config is not None:
        if not isinstance(hw_config, HardwareConfig):
            raise TypeError(f"hw_config must be HardwareConfig, got {type(hw_config).__name__}.")
        expected_geom = ps.hw_geometry_from_hw_config(hw_config)
    avail_features = feature_mask
    if avail_features is None and hw_config is not None:
        avail_features = int(hw_config.feature_mask)

    if isinstance(package, ps.ParsedPackage):
        parsed = package
        if validate:
            ps.validate_plan(
                parsed,
                allow_pipelined=bool(allow_pipelined),
                abi_capabilities=int(abi_capabilities),
            )
        if expected_geom is not None:
            ps.validate_hw_geometry(parsed, expected_geom)
        if avail_features is not None:
            ps.validate_required_features(parsed, int(avail_features))
        lcp2 = _validate_lcp2_package(parsed)
        _validate_adr0026_contracts(parsed, lcp2, hw_config=hw_config)
        return parsed

    if isinstance(package, (bytes, bytearray, memoryview)):
        raw = bytes(package)
    elif isinstance(package, (str, os.PathLike)):
        raw = Path(os.fspath(package)).read_bytes()
    elif hasattr(package, "pkg_bytes"):
        raw = bytes(package.pkg_bytes)
    elif hasattr(package, "parsed") and isinstance(getattr(package, "parsed"), ps.ParsedPackage):
        return load_v6_package(
            package.parsed,
            hw_config=hw_config,
            hw_geometry=hw_geometry,
            feature_mask=feature_mask,
            validate=validate,
            allow_pipelined=allow_pipelined,
            abi_capabilities=abi_capabilities,
        )
    elif isinstance(package, ps.Plan):
        raw = ps.build_v6_package(package)
    else:
        raise TypeError(
            "package must be bytes, path, ParsedPackage, Plan, or V6CompileResult; "
            f"got {type(package).__name__}."
        )

    parsed = ps.parse_v6_package(
        raw,
        expected_hw_geometry=expected_geom,
        feature_mask=avail_features,
        validate=validate,
        allow_pipelined=bool(allow_pipelined),
        abi_capabilities=int(abi_capabilities),
    )
    lcp2 = _validate_lcp2_package(parsed)
    _validate_adr0026_contracts(parsed, lcp2, hw_config=hw_config)
    return parsed


# Plan Discovery & Address Relocation -------------------------------------------------------------

def plan_input_tensor_indices(parsed: ps.ParsedPackage) -> tuple[int, ...]:
    """Return tensor indices whose spans live in `BufferOwner.INPUT` buffer slots."""
    out: list[int] = []
    for idx, tensor in enumerate(parsed.tensors):
        for span in tensor.spans:
            if int(span.buffer_slot) >= len(parsed.buffers):
                continue
            if int(parsed.buffers[int(span.buffer_slot)].owner_class) == int(ps.BufferOwner.INPUT):
                out.append(idx)
                break
    return tuple(sorted(set(out)))


def plan_output_tensor_indices(parsed: ps.ParsedPackage) -> tuple[int, ...]:
    """Return tensor indices whose spans live in `BufferOwner.OUTPUT` buffer slots."""
    out: list[int] = []
    for idx, tensor in enumerate(parsed.tensors):
        for span in tensor.spans:
            if int(span.buffer_slot) >= len(parsed.buffers):
                continue
            if int(parsed.buffers[int(span.buffer_slot)].owner_class) == int(ps.BufferOwner.OUTPUT):
                out.append(idx)
                break
    return tuple(sorted(set(out)))


def make_default_bo_bases(
    buffers: Sequence[ps.BufferSlot],
    *,
    base: int = DEFAULT_BO_BASE,
) -> tuple[int, ...]:
    base_val = int(base)
    if base_val < 0:
        raise MockPlanRuntimeError(f"default bo base {base_val} must be non-negative.")
    return tuple(base_val for _ in buffers)


def _normalize_bo_bases(
    buffers: Sequence[ps.BufferSlot],
    bo_bases: Mapping[int, int] | Sequence[int] | None,
) -> tuple[int, ...]:
    if bo_bases is None:
        return make_default_bo_bases(buffers)
    if isinstance(bo_bases, Mapping):
        bases_map = {int(k): v for k, v in bo_bases.items()}
        bases: list[int] = []
        for slot in range(len(buffers)):
            if slot not in bases_map:
                raise MockPlanRuntimeError(f"bo_bases mapping missing buffer_slot={slot}.")
            bases.append(int(bases_map[slot]))
    else:
        seq = tuple(bo_bases)
        if len(seq) != len(buffers):
            raise MockPlanRuntimeError(
                f"bo_bases length {len(seq)} != buffer_count {len(buffers)}."
            )
        bases = [int(v) for v in seq]
    for slot, val in enumerate(bases):
        if val < 0:
            raise MockPlanRuntimeError(f"bo_bases[{slot}]={val} must be non-negative.")
        if val > 0xFFFFFFFFFFFFFFFF:
            raise MockPlanRuntimeError(f"bo_bases[{slot}]={val} exceeds 64-bit range.")
    return tuple(bases)


def relocate_templates(
    parsed: ps.ParsedPackage,
    bo_bases: Mapping[int, int] | Sequence[int] | None = None,
) -> tuple[bytes, tuple[int, ...]]:
    """Validate relocations and return `(patched_templates, normalized_bo_bases)`."""
    bases = _normalize_bo_bases(parsed.buffers, bo_bases)
    ps.validate_relocations(
        parsed.relocs,
        buffer_count=len(parsed.buffers),
        templates_size=len(parsed.templates),
        steps=parsed.steps,
        templates=parsed.templates,
    )
    patched = ps.apply_relocations(
        parsed.templates,
        parsed.relocs,
        list(bases),
        steps=parsed.steps,
        buffer_count=len(parsed.buffers),
        templates=parsed.templates,
    )
    return bytes(patched), bases


def inspect_op_set_base_templates(templates: bytes | bytearray | memoryview) -> tuple[dict[str, Any], ...]:
    """Decode optional `OP_SET_BASE` width-64 pseudo-descriptor templates."""
    raw = bytes(templates)
    if len(raw) % _TEMPLATE_BYTES != 0:
        raise MockPlanRuntimeError(
            f"templates size {len(raw)} is not a multiple of {_TEMPLATE_BYTES} bytes."
        )
    out: list[dict[str, Any]] = []
    for idx in range(len(raw) // _TEMPLATE_BYTES):
        off = idx * _TEMPLATE_BYTES
        hwd = pp.unpack_hw_tile_desc(raw[off:off + _TEMPLATE_BYTES])
        opcode = (int(hwd.addr_space_cfg) >> ps.LP_HW_TILE_DESC_OPCODE_SHIFT) & ps.LP_HW_TILE_DESC_OPCODE_MASK
        if opcode != int(DescOpcode.OP_SET_BASE):
            continue
        space_id = (
            (int(hwd.addr_space_cfg) >> ps.LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT)
            & ps.LP_HW_TILE_DESC_OP_SPACE_ID_MASK
        )
        base64 = int(hwd.in_base) | (int(hwd.weight_base) << 32)
        out.append({
            "template_index": int(idx),
            "template_byte_offset": int(off),
            "space_id": int(space_id),
            "base_addr64": int(base64),
            "irq_fence": bool(int(hwd.addr_space_cfg) & (1 << 24)),
        })
    return tuple(out)


# Dispatch Order & Tile Stage Scheduling ----------------------------------------------------------

def compute_dispatch_waves(
    steps_or_package: Any,
    *,
    force_serial: bool = False,
    dispatch_mode: str = "waves",
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Return `(dependencies, waves, flattened_order)` honoring explicit/implicit waits."""
    if hasattr(steps_or_package, "steps") and not isinstance(steps_or_package, (tuple, list)):
        steps = steps_or_package.steps
    else:
        steps = tuple(steps_or_package)
    deps = ps.effective_step_dependencies(steps)
    mode = "serial" if force_serial else str(dispatch_mode).strip().lower()
    if mode not in ("waves", "serial"):
        raise ValueError(f"Unsupported dispatch_mode {dispatch_mode!r}; expected 'waves' or 'serial'.")
    if mode == "serial":
        waves = tuple((i,) for i in range(len(steps)))
    else:
        levels: list[int] = []
        for i, dlist in enumerate(deps):
            if not dlist:
                levels.append(0)
            else:
                levels.append(1 + max(levels[int(d)] for d in dlist))
        if not steps:
            waves = ()
        else:
            waves = tuple(
                tuple(i for i, lvl in enumerate(levels) if lvl == level)
                for level in range(max(levels) + 1)
            )
    order = tuple(i for wave in waves for i in wave)
    return deps, waves, order


def tile_stage_events(
    *,
    tile_count: int,
    stages: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int, int, int], ...]:
    """Return deterministic `(cycle, stage_index, engine_id, target_tile)` events."""
    if not stages:
        stages = ((int(ps.EngineId.TILE), 0),)
    max_lag = max(int(lag) for _e, lag in stages)
    out: list[tuple[int, int, int, int]] = []
    for cycle in range(int(tile_count) + max_lag):
        for s_idx, (engine_id, lag) in enumerate(stages):
            target = cycle - int(lag)
            if 0 <= target < int(tile_count):
                out.append((int(cycle), int(s_idx), int(engine_id), int(target)))
    return tuple(out)


# OpRecord Compatibility View ---------------------------------------------------------------------

_LAYER_SPACE_IN_ONCHIP = 1 << 13
_LAYER_SPACE_IN2_ONCHIP = 1 << 14
_LAYER_SPACE_OUT_ONCHIP = 1 << 15


class _OpLayer:
    """OpRecord-backed frozen layer view (local to mock runtime, no emulator import)."""

    def __init__(self, rec: pp.OpRecord) -> None:
        self.rec = rec
        self.op_type = int(rec.op_type)
        self.act_type = int(rec.act_type)
        self.in_dtype = int(rec.in_dtype)
        self.w_dtype = int(rec.w_dtype)
        self.out_dtype = int(rec.out_dtype)
        self.flags = int(rec.layer_flags)
        self.reserved_u16 = int(rec.reserved_u16)
        self.in_h = int(rec.in_h)
        self.in_w = int(rec.in_w)
        self.in_c = int(rec.in_c)
        self.out_h = int(rec.out_h)
        self.out_w = int(rec.out_w)
        self.out_c = int(rec.out_c)
        self.m_padded = int(rec.m_padded)
        self.n_padded = int(rec.n_padded)
        self.k_padded = int(rec.k_padded)
        self.kernel_packed = int(rec.kernel_packed)
        self.input_slot = int(rec.input_slot)
        self.input2_slot = int(rec.input2_slot)
        self.output_slot = int(rec.output_slot)
        self.weight_slot = int(rec.weight_slot)
        self.epilogue_slot = int(rec.epilogue_slot)
        self.reserved_slot = int(rec.reserved_slot)
        self.in_arena_off = int(rec.in_arena_off)
        self.in2_arena_off = int(rec.in2_arena_off)
        self.out_arena_off = int(rec.out_arena_off)
        self.weight_pkg_off = int(rec.weight_pkg_off)
        self.epilogue_pkg_off = int(rec.epilogue_pkg_off)
        self.pads_packed = int(rec.pads_packed)
        self.clamp_min = int(rec.clamp_min)
        self.clamp_max = int(rec.clamp_max)
        self.in_zp = int(rec.in_zp)
        self.out_zp = int(rec.out_zp)
        self.reserved0 = int(rec.param0)
        self.reserved1 = int(rec.param1)
        self.reserved2 = int(rec.param2)
        self.reserved3 = int(rec.param3)
        self.reserved4 = int(rec.param4)
        self.reserved5 = int(rec.param5)

    @property
    def out_dtype_code(self) -> int:
        return self.out_dtype & 0xFF

    @property
    def quant_scheme_code(self) -> int:
        return (self.out_dtype >> 8) & 0x07

    @property
    def in_onchip(self) -> bool:
        return (self.out_dtype & _LAYER_SPACE_IN_ONCHIP) != 0

    @property
    def in2_onchip(self) -> bool:
        return (self.out_dtype & _LAYER_SPACE_IN2_ONCHIP) != 0

    @property
    def out_onchip(self) -> bool:
        return (self.out_dtype & _LAYER_SPACE_OUT_ONCHIP) != 0

    @property
    def in2_dtype_code(self) -> int:
        return int(DType.UINT8) if (self.reserved5 & int(SUBFLAG_IN2_UINT8)) else int(DType.INT8)

    @property
    def in_zp_val(self) -> int:
        return _v6_from_s8_for_dtype(self.in_zp, self.in_dtype)

    @property
    def out_zp_val(self) -> int:
        return _v6_from_s8_for_dtype(self.out_zp, self.out_dtype_code)

    @property
    def in2_zp_val(self) -> int:
        return _v6_from_s8_for_dtype(self.reserved2, self.in2_dtype_code)

    @property
    def aux_u16(self) -> int:
        return (self.reserved3 & 0xFF) | ((self.reserved4 & 0xFF) << 8)

    def unpack_kernel(self) -> tuple[int, int, int, int]:
        kh = (int(self.kernel_packed) >> 12) & 0xF
        kw = (int(self.kernel_packed) >> 8) & 0xF
        sh = (int(self.kernel_packed) >> 4) & 0xF
        sw = int(self.kernel_packed) & 0xF
        if int(self.op_type) in (
            int(OpType.CONV2D),
            int(OpType.DEPTHWISE_CONV2D),
            int(OpType.MAXPOOL2D),
            int(OpType.AVGPOOL2D),
        ):
            hi = int(self.reserved1) & 0xFF
            kh |= ((hi >> 7) & 1) << 4
            kw |= ((hi >> 6) & 1) << 4
            sh |= ((hi >> 5) & 1) << 4
            sw |= ((hi >> 4) & 1) << 4
        return int(kh), int(kw), int(sh), int(sw)


# Slot-Aware Memory Helpers -----------------------------------------------------------------------

def _check_slot(buffers: Sequence[bytearray], slot: int, *, where: str) -> bytearray:
    if slot < 0 or slot >= len(buffers):
        raise MockPlanRuntimeError(f"{where}: buffer_slot={slot} out of range (count={len(buffers)}).")
    return buffers[slot]


def _read_rows_slot(
    buffers: Sequence[bytearray],
    slot: int,
    offset: int,
    num_rows: int,
    logical_cols: int,
    row_stride: int,
    np_dt: Any,
    *,
    where: str = "rows",
) -> np.ndarray:
    dt = np.dtype(np_dt)
    rows = int(num_rows)
    cols = int(logical_cols)
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=dt)
    mem = _check_slot(buffers, int(slot), where=where)
    elem_b = int(dt.itemsize)
    row_bytes = cols * elem_b
    stride_bytes = int(row_stride) * elem_b
    base = int(offset)
    if base < 0:
        raise MockPlanRuntimeError(f"{where}: negative offset {base}.")
    if row_stride == logical_cols:
        end = base + rows * row_bytes
        if end > len(mem):
            raise MockPlanRuntimeError(
                f"{where}: read [{base},{end}) outside slot {slot} size {len(mem)}."
            )
        return np.frombuffer(mem, dtype=dt, count=rows * cols, offset=base).reshape(rows, cols).copy()
    span = (rows - 1) * stride_bytes + row_bytes
    if base + span > len(mem):
        raise MockPlanRuntimeError(
            f"{where}: read span {span} at {base} outside slot {slot} size {len(mem)}."
        )
    out = np.empty((rows, cols), dtype=dt)
    for r in range(rows):
        roff = base + r * stride_bytes
        out[r] = np.frombuffer(mem, dtype=dt, count=cols, offset=roff)
    return out


def _write_rows_slot(
    buffers: Sequence[bytearray],
    slot: int,
    offset: int,
    mat_2d: np.ndarray,
    row_stride: int,
    *,
    where: str = "rows",
) -> None:
    arr = np.asarray(mat_2d)
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    if rows == 0 or cols == 0:
        return
    mem = _check_slot(buffers, int(slot), where=where)
    elem_b = int(arr.dtype.itemsize)
    row_bytes = cols * elem_b
    stride_bytes = int(row_stride) * elem_b
    raw = np.ascontiguousarray(arr).view(np.uint8).reshape(rows, row_bytes)
    base = int(offset)
    if base < 0:
        raise MockPlanRuntimeError(f"{where}: negative offset {base}.")
    if row_stride == cols:
        end = base + rows * row_bytes
        if end > len(mem):
            raise MockPlanRuntimeError(
                f"{where}: write [{base},{end}) outside slot {slot} size {len(mem)}."
            )
        mem[base:end] = raw.tobytes()
        return
    span = (rows - 1) * stride_bytes + row_bytes
    if base + span > len(mem):
        raise MockPlanRuntimeError(
            f"{where}: write span {span} at {base} outside slot {slot} size {len(mem)}."
        )
    for r in range(rows):
        roff = base + r * stride_bytes
        mem[roff:roff + row_bytes] = raw[r].tobytes()


def _read_blob_slot(
    buffers: Sequence[bytearray],
    slot: int,
    offset: int,
    nbytes: int,
    *,
    where: str = "blob",
) -> bytes:
    mem = _check_slot(buffers, int(slot), where=where)
    off = int(offset)
    n = int(nbytes)
    if off < 0 or n < 0 or off + n > len(mem):
        raise MockPlanRuntimeError(
            f"{where}: read [{off},{off + n}) outside slot {slot} size {len(mem)}."
        )
    return bytes(mem[off:off + n])


def _write_blob_slot(
    buffers: Sequence[bytearray],
    slot: int,
    offset: int,
    data: bytes | bytearray | memoryview,
    *,
    where: str = "blob",
) -> None:
    mem = _check_slot(buffers, int(slot), where=where)
    raw = bytes(data)
    off = int(offset)
    if off < 0 or off + len(raw) > len(mem):
        raise MockPlanRuntimeError(
            f"{where}: write [{off},{off + len(raw)}) outside slot {slot} size {len(mem)}."
        )
    mem[off:off + len(raw)] = raw


def _read_tile_blocked_2d_slot(
    buffers: Sequence[bytearray],
    slot: int,
    offset: int,
    num_rows: int,
    logical_cols: int,
    tile_m: int,
    tile_k: int,
    np_dt: Any,
) -> np.ndarray:
    if num_rows == 0 or logical_cols == 0:
        return np.empty((num_rows, logical_cols), dtype=np_dt)
    k_padded = align_up(int(logical_cols), int(tile_k))
    m_tiles = align_up(int(num_rows), int(tile_m)) // int(tile_m)
    out = np.empty((int(num_rows), k_padded), dtype=np.int8)
    mem = _check_slot(buffers, int(slot), where="tile_blocked_in")
    for mt in range(m_tiles):
        eff_m = min(int(tile_m), int(num_rows) - mt * int(tile_m))
        tile = np.zeros((int(tile_m), k_padded), dtype=np.int8)
        k_tiles = k_padded // int(tile_k)
        tile_step = int(tile_m) * int(tile_k)
        mt_base = int(offset) + mt * k_tiles * tile_step
        for kt in range(k_tiles):
            boff = mt_base + kt * tile_step
            if boff < 0 or boff + eff_m * int(tile_k) > len(mem):
                raise MockPlanRuntimeError(
                    f"tile_blocked_in: read at {boff} outside slot {slot} size {len(mem)}."
                )
            blk = np.frombuffer(mem, dtype=np.int8, count=eff_m * int(tile_k), offset=boff).reshape(
                eff_m, int(tile_k)
            )
            tile[:eff_m, kt * int(tile_k):(kt + 1) * int(tile_k)] = blk
        out[mt * int(tile_m):mt * int(tile_m) + eff_m] = tile[:eff_m]
    return out[:, : int(logical_cols)].view(np_dt).copy()


def _src1_stride(layer: _OpLayer, tile_n: int) -> int:
    base = align_up(int(layer.in_c), tile_n) if (layer.flags & int(LayerFlags.STRIDED_IN)) else int(layer.in_c)
    if layer.flags & int(LayerFlags.PAD64_IN):
        return anti_conflict_row_stride(base)
    return base


def _src2_stride(layer: _OpLayer, tile_n: int) -> int:
    if layer.op_type == int(OpType.BATCHED_MATMUL):
        cols = int(layer.in_c) if (layer.flags & int(LayerFlags.TRANSPOSE_B)) else int(layer.out_c)
    else:
        cols = int(layer.in_c)
    base = align_up(cols, tile_n) if (layer.reserved5 & SUBFLAG_STRIDED_IN2) else cols
    if layer.op_type in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL), int(OpType.BATCHED_MATMUL)) and (
        layer.reserved0 & R0_PAD64_IN2
    ):
        return anti_conflict_row_stride(base)
    return base


def _dst_stride(layer: _OpLayer, tile_n: int) -> int:
    base = align_up(int(layer.out_c), tile_n) if (layer.flags & int(LayerFlags.STRIDED_OUT)) else int(layer.out_c)
    if layer.flags & int(LayerFlags.PAD64_OUT):
        return anti_conflict_row_stride(base)
    return base


def _tensor_descriptor_stride_elems(tensor: Any, dtype_code: int | None = None) -> int | None:
    """Return element row-stride for canonical PADDED_ROW/ONCHIP activation descriptors."""
    if tensor is None:
        return None
    layout = int(getattr(tensor, "layout_kind", int(ps.LayoutKind.RAW)))
    if layout not in (int(ps.LayoutKind.PADDED_ROW), int(ps.LayoutKind.ONCHIP)):
        return None
    dt_code = int(getattr(tensor, "dtype", dtype_code if dtype_code is not None else int(DType.INT8)))
    try:
        elem_b = int(_np_dtype_from_code(dt_code, where="tensor descriptor").itemsize)
    except MockPlanUnsupportedError:
        return None
    row_stride_bytes = int(getattr(tensor, "row_stride_bytes", 0))
    if elem_b <= 0 or row_stride_bytes <= 0 or (row_stride_bytes % elem_b) != 0:
        return None
    return row_stride_bytes // elem_b


def _desc_shape(tensor: Any) -> tuple[int, int] | None:
    """Mirror `cs_desc_shape_from_raw`: ndim-1 -> (1, dim0), else (dim0, prod(dim1..))."""
    try:
        ndim = int(getattr(tensor, "ndim", 0))
        dims = tuple(int(x) for x in getattr(tensor, "dims", ()))
    except (TypeError, ValueError):
        return None
    if ndim <= 0 or ndim > len(dims):
        return None
    rows = dims[0]
    if rows <= 0:
        return None
    if ndim == 1:
        return (1, rows)
    cols = 1
    for d in range(1, ndim):
        if dims[d] <= 0:
            return None
        cols *= dims[d]
    if cols <= 0:
        return None
    return (int(rows), int(cols))


def _bcast_rows_cols(code: int, out_rows: int, out_cols: int) -> tuple[int, int]:
    c = int(code) & 0x3
    if c == 1:  # BCAST_ROW
        return 1, int(out_cols)
    if c == 2:  # BCAST_COL
        return int(out_rows), 1
    if c == 3:  # SCALAR
        return 1, 1
    return int(out_rows), int(out_cols)


def _expected_operand_geometry(op_view: "_OpLayer") -> dict[str, int]:
    """Return expected `(rows, cols)` plus dtype controls mirroring C `cs_build_desc_impl`."""
    in_rows = max(1, int(op_view.in_h) * int(op_view.in_w))
    in_cols = max(1, int(op_view.in_c))
    out_rows = max(1, int(op_view.out_h) * int(op_view.out_w))
    out_cols = max(1, int(op_view.out_c))
    in2_rows = in_rows
    in2_cols = in_cols
    op = int(op_view.op_type)
    in_dt = int(op_view.in_dtype)
    out_dt = int(op_view.out_dtype_code)
    if out_dt == 0:
        out_dt = int(DType.INT8)
    in2_dt_any = 1
    in2_dt = int(op_view.w_dtype) if int(op_view.w_dtype) != 0 else int(DType.INT8)
    resolve_in2 = int(op_view.input2_slot) != _SLOT_NONE
    if op == int(OpType.WHERE_SELECT):
        bmask = int(op_view.aux_u16)
        x_bcast = (bmask >> 2) & 0x3
        in2_rows, in2_cols = _bcast_rows_cols(x_bcast, out_rows, out_cols)
        if (int(op_view.reserved0) & 1) != 0 or int(op_view.input2_slot) == _SLOT_NONE:
            resolve_in2 = False
    elif op == int(OpType.BATCHED_MATMUL):
        bmm_b = int(op_view.aux_u16) if int(op_view.aux_u16) > 0 else 1
        kv_repeat = int(op_view.kernel_packed) if int(op_view.kernel_packed) > 1 else 1
        transpose_b = (int(op_view.flags) & int(LayerFlags.TRANSPOSE_B)) != 0
        broadcast_in2 = (int(op_view.flags) & int(LayerFlags.BROADCAST_IN2)) != 0
        k_cols = max(1, int(op_view.in_c))
        n_cols = max(1, int(op_view.out_c))
        b_cols = k_cols if transpose_b else n_cols
        b_rows = n_cols if transpose_b else k_cols
        if bmm_b > 1 and int(op_view.in_h) == bmm_b and int(op_view.out_h) == bmm_b:
            bmm_m = max(1, int(op_view.in_w))
        else:
            bmm_m = max(1, int(op_view.out_h) * int(op_view.out_w))
        total_m = max(1, bmm_b * bmm_m)
        in_rows = total_m
        in_cols = k_cols
        out_rows = total_m
        out_cols = n_cols
        if broadcast_in2:
            b_batches = 1
        else:
            q = (bmm_b // kv_repeat) if kv_repeat > 0 else bmm_b
            b_batches = q if q > 0 else 1
        in2_rows = max(1, b_batches * b_rows)
        in2_cols = b_cols
        in2_dt_any = 0
        if int(op_view.input2_slot) == _SLOT_NONE:
            resolve_in2 = False
    elif op in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL)):
        ch = int(op_view.out_c) if int(op_view.out_c) > 0 else int(op_view.in_c)
        in2_cols = max(1, ch)
        in2_rows = 1 if (int(op_view.flags) & int(LayerFlags.BROADCAST_IN2)) != 0 else out_rows
        in2_dt_any = 0
        if int(op_view.input2_slot) == _SLOT_NONE:
            resolve_in2 = False
    elif op in (int(OpType.QUANTIZE_INPUT), int(OpType.DEQUANTIZE_OUTPUT)):
        in_rows = out_rows
        in_cols = max(1, int(op_view.in_c))
        resolve_in2 = False
    elif op == int(OpType.GATHER):
        vocab = int(op_view.pads_packed)
        in_rows = vocab if vocab > 0 else in_rows
        in_cols = max(1, int(op_view.out_c))
        resolve_in2 = False
    return {
        "in_rows": int(in_rows),
        "in_cols": int(in_cols),
        "in_dt": in_dt,
        "in2_rows": int(in2_rows),
        "in2_cols": int(in2_cols),
        "in2_dt": in2_dt,
        "in2_dt_any": int(in2_dt_any),
        "resolve_in2": int(resolve_in2),
        "out_rows": int(out_rows),
        "out_cols": int(out_cols),
        "out_dt": out_dt,
    }


def _step_access_covers(
    step: ps.Step,
    slot: int,
    offset: int,
    length: int,
    required_mode: int,
    *,
    exact_only: bool = False,
) -> bool:
    accesses = tuple(getattr(step, "access", ()) or ())
    if not accesses:
        return True
    rw = int(ps.AccessMode.RW)
    for acc in accesses:
        if int(acc.buffer_slot) != int(slot):
            continue
        mode = int(acc.mode)
        if mode != int(required_mode) and mode != rw:
            continue
        acc_off = int(acc.byte_offset)
        acc_len = int(acc.byte_len)
        if acc_off == int(offset) and acc_len == int(length):
            return True
        if (
            (not exact_only)
            and acc_off <= int(offset)
            and int(offset) + int(length) <= acc_off + acc_len
        ):
            return True
    return False


def _resolve_operand_tensor(
    parsed: ps.ParsedPackage,
    step: ps.Step,
    *,
    slot: int | None,
    offset: int,
    dtype_any: bool,
    dtype_code: int,
    rows: int,
    cols: int,
    required_mode: int,
    source_hint: int | None = None,
    where: str,
) -> Any:
    """Mirror C `cs_resolve_operand_layout` tensor-descriptor selection (phase 0/1)."""
    rows = int(rows)
    cols = int(cols)
    if rows <= 0 or cols <= 0:
        return None
    phase_matches: list[tuple[int, Any]] = []
    for phase in (0, 1):
        for exact_access in (True, False):
            found: list[tuple[int, Any]] = []
            for ti, tensor in enumerate(parsed.tensors):
                layout = int(tensor.layout_kind)
                if layout > int(ps.LayoutKind.ONCHIP):
                    continue
                dt = int(tensor.dtype)
                if (not dtype_any) and dt != int(dtype_code):
                    continue
                if int(tensor.offset_bytes) != int(offset):
                    continue
                if phase == 0:
                    shape = _desc_shape(tensor)
                    if shape != (rows, cols):
                        continue
                try:
                    elem_b = int(_np_dtype_from_code(dt, where=where).itemsize)
                except MockPlanUnsupportedError:
                    continue
                row_stride_bytes = int(tensor.row_stride_bytes)
                if row_stride_bytes <= 0 or (row_stride_bytes % elem_b) != 0:
                    continue
                stride_elems = row_stride_bytes // elem_b
                if stride_elems < cols:
                    continue
                need = (rows - 1) * row_stride_bytes + cols * elem_b
                sp_match = False
                for sp in tensor.spans:
                    sp_slot = int(sp.buffer_slot)
                    if slot is not None and sp_slot != int(slot):
                        continue
                    if int(sp.byte_offset) != int(offset):
                        continue
                    if int(sp.byte_len) < need:
                        continue
                    if not _step_access_covers(
                        step,
                        sp_slot,
                        int(sp.byte_offset),
                        int(sp.byte_len),
                        int(required_mode),
                        exact_only=exact_access,
                    ):
                        continue
                    sp_match = True
                    break
                if not sp_match:
                    continue
                # Validate any duplicate matching descriptors agree on frozen layout/stride.
                duplicate_conflict = False
                for _prev_i, prev in found:
                    if (
                        int(prev.dtype) != dt
                        or int(prev.layout_kind) != layout
                        or int(prev.row_stride_bytes) != row_stride_bytes
                    ):
                        duplicate_conflict = True
                        break
                    prev_span = next(
                        (
                            sp for sp in prev.spans
                            if (slot is None or int(sp.buffer_slot) == int(slot))
                            and int(sp.byte_offset) == int(offset)
                        ),
                        None,
                    )
                    cur_span = next(
                        (
                            sp for sp in tensor.spans
                            if (slot is None or int(sp.buffer_slot) == int(slot))
                            and int(sp.byte_offset) == int(offset)
                        ),
                        None,
                    )
                    if (
                        prev_span is not None and cur_span is not None
                        and (
                            int(prev_span.buffer_slot) != int(cur_span.buffer_slot)
                            or int(prev_span.byte_len) != int(cur_span.byte_len)
                        )
                    ):
                        duplicate_conflict = True
                        break
                if duplicate_conflict:
                    raise MockPlanRuntimeError(
                        f"{where}: ambiguous frozen descriptors at offset {offset} "
                        f"(phase={phase})."
                    )
                found.append((ti, tensor))
            if found:
                phase_matches = found
                break
        if phase_matches:
            break
    if not phase_matches:
        return None
    # Deterministically prefer source-op-matched descriptor when identical duplicates exist.
    if source_hint is not None and int(source_hint) != int(ps.SOURCE_OP_INDEX_NONE):
        for _ti, tensor in phase_matches:
            if int(tensor.source_op_index) == int(source_hint):
                return tensor
    return phase_matches[0][1]


def _select_step_tensors(
    parsed: ps.ParsedPackage,
    step: ps.Step,
    op_view: "_OpLayer",
) -> tuple[Any, Any, Any]:
    """Resolve canonical input/input2/output activation tensor descriptors for one plan step."""
    step_src = int(step.source_op_index)
    source_hint = step_src if step_src != int(ps.SOURCE_OP_INDEX_NONE) else None
    geom = _expected_operand_geometry(op_view)
    if int(op_view.input_slot) == _SLOT_NONE or int(op_view.input_slot) == 0xFFFF:
        input_tensor = None
    else:
        input_tensor = _resolve_operand_tensor(
            parsed, step,
            slot=int(op_view.input_slot), offset=int(op_view.in_arena_off),
            dtype_any=False, dtype_code=int(geom["in_dt"]),
            rows=int(geom["in_rows"]), cols=int(geom["in_cols"]),
            required_mode=int(ps.AccessMode.READ),
            source_hint=source_hint, where=f"step[{step_src}] input",
        )
    if int(geom["resolve_in2"]) == 0:
        input2_tensor = None
    else:
        input2_tensor = _resolve_operand_tensor(
            parsed, step,
            slot=int(op_view.input2_slot), offset=int(op_view.in2_arena_off),
            dtype_any=bool(int(geom["in2_dt_any"])),
            dtype_code=int(geom["in2_dt"]),
            rows=int(geom["in2_rows"]), cols=int(geom["in2_cols"]),
            required_mode=int(ps.AccessMode.READ),
            source_hint=None, where=f"step[{step_src}] input2",
        )
    output_tensor = _resolve_operand_tensor(
        parsed, step,
        slot=int(op_view.output_slot), offset=int(op_view.out_arena_off),
        dtype_any=False, dtype_code=int(geom["out_dt"]),
        rows=int(geom["out_rows"]), cols=int(geom["out_cols"]),
        required_mode=int(ps.AccessMode.WRITE),
        source_hint=source_hint, where=f"step[{step_src}] output",
    )
    return input_tensor, input2_tensor, output_tensor


def _unpack_weights_from_tiles(
    w_packed_i8: np.ndarray,
    n_padded: int,
    k_padded: int,
    tile_n: int,
    simd_k: int,
) -> np.ndarray:
    reshaped = w_packed_i8.reshape(n_padded // tile_n, k_padded // simd_k, tile_n, simd_k)
    return np.ascontiguousarray(reshaped.transpose(0, 2, 1, 3).reshape(n_padded, k_padded))


def _region_slice(region: memoryview | bytes, off: int, size: int, *, what: str) -> bytes:
    start = int(off)
    end = start + int(size)
    if start < 0 or size < 0 or end > len(region):
        raise MockPlanRuntimeError(
            f"{what}: range [{start},{end}) outside region size {len(region)}."
        )
    return bytes(region[start:end])


# OpRecord Mechanical Executor --------------------------------------------------------------------

class _OpRecordExecutor:
    """Executes one OpRecord layer mechanically over the package buffer slots."""

    def __init__(
        self,
        parsed: ps.ParsedPackage,
        lcp2: _Lcp2Info,
        hw_config: HardwareConfig | None,
    ) -> None:
        self.parsed = parsed
        self.hdr = lcp2.header
        self.weights = memoryview(lcp2.regions["weights"])
        self.epilogue = memoryview(lcp2.regions["epilogue"])
        self.constants = bytes(parsed.constants)
        geom = parsed.hw_geometry
        self.tile_m = int(geom.tile_m)
        self.tile_n = int(geom.tile_n)
        self.tile_k = int(geom.tile_k)
        self.simd_k = int(geom.simd_k)
        self.lanes_n = int(geom.lanes_n) if int(geom.lanes_n) > 0 else 8
        self.dma_bus_width = int(geom.dma_bus_width) if int(geom.dma_bus_width) > 0 else 128
        if hw_config is not None:
            self.cfg = hw_config
        else:
            self.cfg = HardwareConfig(
                tile_m=self.tile_m,
                tile_n=self.tile_n,
                tile_k=self.tile_k,
                simd_k=self.simd_k if self.simd_k > 0 else 8,
                lanes_n=self.lanes_n,
                dma_bus_width=self.dma_bus_width,
                onchip_arena_bytes=max(0, int(geom.onchip_arena_bytes)),
                features=HWFeature.FULL,
            )

    def _in_slot(self, layer: _OpLayer) -> int:
        return int(layer.input_slot)

    def _in2_slot(self, layer: _OpLayer) -> int:
        s = int(layer.input2_slot)
        return 4 if s == _SLOT_NONE else s

    def _out_slot(self, layer: _OpLayer) -> int:
        return int(layer.output_slot)

    def run_layer(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        *,
        input_tensor: Any = None,
        input2_tensor: Any = None,
        output_tensor: Any = None,
        step: ps.Step | None = None,
    ) -> None:
        flags = int(layer.flags)
        op = OpType(int(layer.op_type))
        if op == OpType.NOP:
            return
        tn = self.tile_n
        s1_str = _src1_stride(layer, tn)
        if not (flags & int(LayerFlags.TILE_BLOCKED_IN)):
            desc_s1 = _tensor_descriptor_stride_elems(input_tensor, int(layer.in_dtype))
            if desc_s1 is not None:
                s1_str = int(desc_s1)
        s2_str = _src2_stride(layer, tn)
        desc_s2 = _tensor_descriptor_stride_elems(input2_tensor, int(layer.in2_dtype_code))
        if desc_s2 is not None:
            s2_str = int(desc_s2)
        dst_str = _dst_stride(layer, tn)
        desc_dst = _tensor_descriptor_stride_elems(output_tensor, int(layer.out_dtype_code))
        if desc_dst is not None:
            dst_str = int(desc_dst)
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_slot = self._in_slot(layer)
        in2_slot = self._in2_slot(layer)
        out_slot = self._out_slot(layer)
        in_off = int(layer.in_arena_off)
        in2_off = int(layer.in2_arena_off)
        out_off = int(layer.out_arena_off)

        if op in (OpType.GEMM, OpType.CONV2D):
            self._run_linear(buffers, layer, flags, in_slot, in2_slot, out_slot, in_off, in2_off, out_off, s1_str, dst_str)
        elif op == OpType.DEPTHWISE_CONV2D:
            self._run_depthwise(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op in (OpType.MAXPOOL2D, OpType.GLOBAL_MAXPOOL2D):
            self._run_maxpool(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            self._run_avgpool(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.FLATTEN_RESHAPE:
            in_rows = int(layer.in_h) * int(layer.in_w)
            in_cols = int(layer.in_c)
            out_rows = int(layer.out_h) * int(layer.out_w)
            out_cols = int(layer.out_c)
            np_dt = _np_dt(layer.out_dtype_code)
            in_arr = _read_rows_slot(
                buffers, in_slot, in_off, in_rows, in_cols, s1_str, np_dt,
                where="flatten.in",
            )
            flat_vals = np.ascontiguousarray(in_arr).reshape(-1)
            if out_rows * out_cols != flat_vals.size:
                raise MockPlanRuntimeError(
                    f"FLATTEN_RESHAPE element count mismatch: input {flat_vals.size} != "
                    f"output {out_rows * out_cols}."
                )
            out_arr = flat_vals.reshape(out_rows, out_cols)
            _write_rows_slot(
                buffers, out_slot, out_off, out_arr, dst_str, where="flatten.out",
            )
        elif op == OpType.ELEMWISE_ADD:
            self._run_elemwise_add(buffers, layer, flags, in_slot, in2_slot, out_slot, in_off, in2_off, out_off, s1_str, s2_str, dst_str)
        elif op == OpType.ELEMWISE_MUL:
            self._run_elemwise_mul(buffers, layer, flags, in_slot, in2_slot, out_slot, in_off, in2_off, out_off, s1_str, s2_str, dst_str)
        elif op == OpType.LUT_ACT:
            m_rows = int(layer.out_h) * int(layer.out_w)
            x_u8 = _read_rows_slot(buffers, in_slot, in_off, m_rows, int(layer.out_c), s1_str, np.uint8, where="lut.in")
            lut = _region_slice(self.epilogue, layer.epilogue_pkg_off, 256, what="LUT_ACT epilogue")
            lut_arr = np.frombuffer(lut, dtype=np.uint8, count=256)
            _write_rows_slot(buffers, out_slot, out_off, lut_arr[x_u8], dst_str, where="lut.out")
        elif op == OpType.CONCAT:
            self._run_concat(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.SLICE:
            self._run_slice(buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.PAD:
            self._run_pad(buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.RESIZE_NEAREST:
            self._run_resize_nearest(buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.GATHER:
            self._run_gather(buffers, layer, flags, in_slot, in2_slot, out_slot, in_off, in2_off, out_off, s1_str, dst_str)
        elif op == OpType.BATCHED_MATMUL:
            self._run_batched_matmul(buffers, layer, flags, in_slot, in2_slot, out_slot, in_off, in2_off, out_off, s1_str, s2_str, dst_str)
        elif op == OpType.TRANSPOSE_2D:
            self._run_transpose(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op in (OpType.LAYERNORM, OpType.RMSNORM):
            self._run_norm(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.SOFTMAX:
            self._run_softmax(buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.DEPTH_TO_SPACE:
            self._run_depth_to_space(buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.REDUCE_OP:
            self._run_reduce(buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str)
        elif op == OpType.ARGMAX:
            self._run_argmax(buffers, layer, in_slot, out_slot, in_off, out_off, s1_str)
        elif op == OpType.CONV_TRANSPOSE2D:
            self._run_conv_transpose2d(
                buffers, layer, flags, in_slot, out_slot, in_off, out_off, s1_str, dst_str,
            )
        elif op == OpType.RESIZE_BILINEAR:
            self._run_resize_bilinear(
                buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str,
            )
        elif op == OpType.GROUPNORM:
            self._run_groupnorm(
                buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str,
            )
        elif op == OpType.WHERE_SELECT:
            self._run_where_select(
                buffers, layer, flags, in_slot, in2_slot, out_slot,
                in_off, in2_off, out_off, s1_str, dst_str,
                step=step,
            )
        elif op == OpType.PRELU:
            self._run_prelu(
                buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str,
            )
        elif op in (OpType.QUANTIZE_INPUT, OpType.DEQUANTIZE_OUTPUT):
            self._run_quant_boundary(
                buffers, layer, in_slot, out_slot, in_off, out_off, s1_str, dst_str,
            )
        else:
            raise MockPlanUnsupportedError(
                f"MockPlanRuntime does not implement OpRecord op_type={op.name} ({int(layer.op_type)})."
            )

    # --- Linear (GEMM / CONV2D) -------------------------------------------------------------

    def _run_linear(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        in2_slot: int,
        out_slot: int,
        in_off: int,
        in2_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        del in2_slot, in2_off
        tk, sk = self.tile_k, self.simd_k
        eff_cfg = self.cfg
        tn = self.tile_n
        out_np_dt = _np_dt(layer.out_dtype_code)
        op = OpType(int(layer.op_type))
        m_rows = int(layer.out_h) * int(layer.out_w)
        groups = max(1, int(layer.aux_u16)) if op == OpType.CONV2D else 1
        c_in_g = int(layer.in_c) // groups
        c_out_g = int(layer.out_c) // groups
        n_pad_g = align_up(c_out_g, tn)
        n_tiles_g = n_pad_g // tn
        per_ch = bool(flags & int(LayerFlags.PER_CHANNEL_REQ))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        asym_wzp = bool(flags & int(LayerFlags.ASYM_WEIGHT_ZP))
        sp_im2col = bool(flags & int(LayerFlags.SPATIAL_IM2COL))
        w_is_4b = int(layer.w_dtype) in (int(DType.INT4), int(DType.UINT4))
        w_is_u4 = int(layer.w_dtype) == int(DType.UINT4)
        grp_quant = bool(flags & int(LayerFlags.GROUP_QUANT))
        group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        in_np_dt = _np_dt(layer.in_dtype)
        if flags & int(LayerFlags.TILE_BLOCKED_IN):
            x_in_2d = _read_tile_blocked_2d_slot(
                buffers, in_slot, in_off, int(layer.in_h) * int(layer.in_w), int(layer.in_c),
                self.tile_m, tk, in_np_dt,
            )
        else:
            x_in_2d = _read_rows_slot(
                buffers, in_slot, in_off, int(layer.in_h) * int(layer.in_w), int(layer.in_c),
                s1_str, in_np_dt, where="linear.in",
            )

        lut_slice = None
        if fused_lut:
            n_rec_cnt = int(layer.n_padded) if int(layer.n_padded) >= int(layer.out_c) else align_up(int(layer.out_c), tn)
            epi_rec_b = (n_rec_cnt * _EPILOGUE_BYTES) if per_ch else _EPILOGUE_BYTES
            lut_off = int(layer.epilogue_pkg_off) + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
            lut_slice = _region_slice(self.epilogue, lut_off, 256, what="FUSED_LUT epilogue")

        if op == OpType.CONV2D:
            kh, kw, sh, sw = layer.unpack_kernel()
            sh = sh or 1
            sw = sw or 1
            dh = ((int(layer.reserved0) >> 4) & 0xF) or 1
            dw = (int(layer.reserved0) & 0xF) or 1
            pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
            c_k_step = align_up(c_in_g, tk) if sp_im2col else c_in_g
            k_total = kh * kw * c_k_step
        else:
            kh = kw = sh = sw = dh = dw = 1
            pad_t = pad_l = pad_b = pad_r = 0
            c_k_step = c_in_g
            k_total = c_in_g

        k_padded = int(layer.k_padded) if int(layer.k_padded) >= k_total else align_up(k_total, tk)
        nt_w_bytes = (
            w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
            if w_is_4b else (tn * k_padded)
        )
        w_grp_bytes = n_tiles_g * nt_w_bytes
        x_nhwc = x_in_2d.reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        zp_cast = np.uint8(int(layer.in_zp) & 0xFF).view(in_np_dt)

        y_groups: list[np.ndarray] = []
        for g in range(groups):
            if op == OpType.CONV2D:
                xg = np.ascontiguousarray(x_nhwc[:, :, g * c_in_g:(g + 1) * c_in_g])
                if pad_t or pad_l or pad_b or pad_r:
                    xg_pad = np.pad(
                        xg, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                        mode="constant", constant_values=zp_cast,
                    )
                else:
                    xg_pad = xg
                s_h, s_w, s_c = xg_pad.strides
                patches = np.lib.stride_tricks.as_strided(
                    xg_pad,
                    shape=(int(layer.out_h), int(layer.out_w), kh, kw, c_in_g),
                    strides=(s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
                )
                if sp_im2col and c_k_step > c_in_g:
                    p_pad = np.full(
                        (int(layer.out_h), int(layer.out_w), kh, kw, c_k_step),
                        zp_cast, dtype=in_np_dt,
                    )
                    p_pad[..., :c_in_g] = patches
                    x_mat = p_pad.reshape(m_rows, k_total)
                else:
                    x_mat = np.ascontiguousarray(patches).reshape(m_rows, k_total)
            else:
                x_mat = x_in_2d

            w_g_off = int(layer.weight_pkg_off) + g * w_grp_bytes
            eff_b_g = np.zeros((c_out_g,), dtype=np.int32)
            mult_g = np.zeros((c_out_g,), dtype=np.int32)
            rsh_g = np.zeros((c_out_g,), dtype=np.uint8)
            wzp_g = np.zeros((c_out_g,), dtype=np.int8)
            for oc_g in range(c_out_g):
                epi_idx = (
                    (g * n_pad_g + oc_g)
                    if (groups > 1 and int(layer.n_padded) >= groups * n_pad_g)
                    else (g * c_out_g + oc_g)
                ) if per_ch else 0
                rec_raw = _region_slice(
                    self.epilogue,
                    int(layer.epilogue_pkg_off) + epi_idx * _EPILOGUE_BYTES,
                    _EPILOGUE_BYTES,
                    what="linear epilogue",
                )
                rec = ChannelEpilogue.unpack(rec_raw)
                eff_b_g[oc_g] = rec.effective_bias
                mult_g[oc_g] = rec.mult
                rsh_g[oc_g] = rec.rshift
                wzp_g[oc_g] = rec.w_zp if asym_wzp else 0

            if w_is_4b:
                w_bytes = _region_slice(self.weights, w_g_off, w_grp_bytes, what="W4 weights")
                w4_pad, gm_pad, gz_pad = unpack_weights_w4_from_tiles(
                    w_bytes,
                    n_padded=n_pad_g,
                    k_padded=k_padded,
                    cfg=eff_cfg,
                    is_uint4=w_is_u4,
                    group_size=group_size,
                )
                yg_u8 = eval_w4_gemm_from_params(
                    x_mk=x_mat,
                    w_nk=w4_pad[:c_out_g, :k_total],
                    eff_bias_i32=eff_b_g,
                    mult_i32=mult_g,
                    rshift_u8=rsh_g,
                    out_zp=int(layer.out_zp),
                    clamp_min=int(layer.clamp_min),
                    clamp_max=int(layer.clamp_max),
                    in_dtype=DType(int(layer.in_dtype)),
                    w_dtype=DType(int(layer.w_dtype)),
                    out_dtype=DType(pre_dt),
                    wzp_s8=wzp_g,
                    group_size=group_size,
                    g_mult_u16=gm_pad[:c_out_g] if gm_pad is not None else None,
                    g_wzp_s8=gz_pad[:c_out_g] if gz_pad is not None else None,
                    lut_bytes=lut_slice,
                ).view(np.uint8)
            else:
                w_bytes = _region_slice(self.weights, w_g_off, n_pad_g * k_padded, what="W8 weights")
                w8_pack = np.frombuffer(w_bytes, dtype=np.int8, count=n_pad_g * k_padded)
                w8_pad = _unpack_weights_from_tiles(w8_pack, n_pad_g, k_padded, tn, sk)[:c_out_g, :k_total]
                x_s8 = (
                    ((x_mat.view(np.uint8) ^ 0x80).view(np.int8))
                    if int(layer.in_dtype) == int(DType.UINT8) else x_mat.view(np.int8)
                ).astype(np.int32)
                w_s8 = (
                    ((w8_pad.view(np.uint8) ^ 0x80).view(np.int8))
                    if int(layer.w_dtype) == int(DType.UINT8) else w8_pad
                ).astype(np.int32)
                acc_g = (x_s8 @ (w_s8 - wzp_g.astype(np.int32)[:, None]).T).astype(np.int32)
                pre_is_u8 = pre_dt == int(DType.UINT8)
                zp_s8 = _s8_from_byte((int(layer.out_zp) & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
                cmin_s = (
                    _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                    if pre_is_u8 else max(-128, min(127, int(layer.clamp_min)))
                )
                cmax_s = (
                    _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
                    if pre_is_u8 else max(-128, min(127, int(layer.clamp_max)))
                )
                q_s8 = requantize_int32(
                    acc_g, eff_b_g[None, :], mult_g[None, :], rsh_g[None, :],
                    zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
                )
                yg_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                if lut_slice is not None:
                    lut_arr = np.frombuffer(lut_slice, dtype=np.uint8, count=256)
                    yg_u8 = lut_arr[yg_u8]
            y_groups.append(yg_u8)

        out_u8_2d = np.concatenate(y_groups, axis=1) if groups > 1 else y_groups[0]
        if flags & int(LayerFlags.TILE_BLOCKED_OUT):
            tm_c = self.tile_m
            n_pad_tot = groups * n_pad_g
            n_tiles_c = n_pad_tot // tn
            m_tiles_c = align_up(m_rows, tm_c) // tm_c
            lut_arr_t = np.frombuffer(lut_slice, dtype=np.uint8, count=256) if lut_slice is not None else None
            tail_b = int(lut_arr_t[layer.out_zp & 0xFF]) if lut_arr_t is not None else (layer.out_zp & 0xFF)
            pad_mat = np.full((m_tiles_c * tm_c, n_pad_tot), tail_b, dtype=np.uint8)
            pad_mat[:m_rows, :int(layer.out_c)] = out_u8_2d
            for mt_c in range(m_tiles_c):
                eff_m_c = min(tm_c, m_rows - mt_c * tm_c)
                for nt_c in range(n_tiles_c):
                    tb_off = out_off + (mt_c * n_tiles_c + nt_c) * (tm_c * tn)
                    blk = np.ascontiguousarray(
                        pad_mat[mt_c * tm_c:mt_c * tm_c + eff_m_c, nt_c * tn:(nt_c + 1) * tn]
                    )
                    _write_blob_slot(buffers, out_slot, tb_off, blk.tobytes(), where="linear.out_tb")
        elif ((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT))) and dst_str > int(layer.out_c):
            lut_arr_t = np.frombuffer(lut_slice, dtype=np.uint8, count=256) if lut_slice is not None else None
            tail_b = int(lut_arr_t[layer.out_zp & 0xFF]) if lut_arr_t is not None else (layer.out_zp & 0xFF)
            padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
            padded_out[:, :int(layer.out_c)] = out_u8_2d
            _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="linear.out_pad")
        else:
            _write_rows_slot(
                buffers, out_slot, out_off, out_u8_2d.view(out_np_dt), dst_str,
                where="linear.out",
            )

    # --- Depthwise Conv2D -------------------------------------------------------------------

    def _run_depthwise(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        tn = self.tile_n
        kh, kw, sh, sw = layer.unpack_kernel()
        sh = sh or 1
        sw = sw or 1
        dh = ((int(layer.reserved0) >> 4) & 0xF) or 1
        dw = (int(layer.reserved0) & 0xF) or 1
        pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
        per_ch = bool(flags & int(LayerFlags.PER_CHANNEL_REQ))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        asym_wzp = bool(flags & int(LayerFlags.ASYM_WEIGHT_ZP))
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        in_u8 = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, np.uint8,
            where="dw.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        zp_b = np.uint8(int(layer.in_zp) & 0xFF)
        if pad_t or pad_l or pad_b or pad_r:
            x_pad = np.pad(
                in_u8, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                mode="constant", constant_values=zp_b,
            )
        else:
            x_pad = in_u8
        in_is_u8 = int(layer.in_dtype) == int(DType.UINT8)
        w_is_u8 = int(layer.w_dtype) == int(DType.UINT8)
        x_s8_pad = ((x_pad ^ 0x80).view(np.int8) if in_is_u8 else x_pad.view(np.int8)).astype(np.int32)
        taps = kh * kw
        tn_pack = int(layer.aux_u16) or tn
        n_pad_w = max(int(layer.n_padded), align_up(int(layer.out_c), tn_pack))
        w_packed_bytes = _region_slice(
            self.weights, layer.weight_pkg_off, n_pad_w * taps, what="depthwise weights"
        )
        w_packed = np.frombuffer(w_packed_bytes, dtype=np.uint8, count=n_pad_w * taps).reshape(
            n_pad_w // tn_pack, taps, tn_pack
        )
        w_taps_c = w_packed.transpose(1, 0, 2).reshape(taps, n_pad_w)[:, :int(layer.out_c)]
        w_s8 = ((w_taps_c ^ 0x80).view(np.int8) if w_is_u8 else w_taps_c.view(np.int8)).astype(np.int32)
        eff_b = np.zeros((int(layer.out_c),), dtype=np.int32)
        mult = np.zeros((int(layer.out_c),), dtype=np.int32)
        rsh = np.zeros((int(layer.out_c),), dtype=np.uint8)
        wzp = np.zeros((int(layer.out_c),), dtype=np.int32)
        if per_ch:
            for c in range(int(layer.out_c)):
                rec = ChannelEpilogue.unpack(_region_slice(
                    self.epilogue,
                    int(layer.epilogue_pkg_off) + c * _EPILOGUE_BYTES,
                    _EPILOGUE_BYTES,
                    what="depthwise epilogue",
                ))
                eff_b[c] = rec.effective_bias
                mult[c] = rec.mult
                rsh[c] = rec.rshift
                wzp[c] = rec.w_zp if asym_wzp else 0
        else:
            rec = ChannelEpilogue.unpack(_region_slice(
                self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="depthwise epilogue"
            ))
            eff_b[:] = rec.effective_bias
            mult[:] = rec.mult
            rsh[:] = rec.rshift
            wzp[:] = rec.w_zp if asym_wzp else 0
        w_diff = w_s8 - wzp[None, :]
        acc_2d = np.zeros((int(layer.out_h) * int(layer.out_w), int(layer.out_c)), dtype=np.int32)
        tap_i = 0
        for r in range(kh):
            for s in range(kw):
                win = x_s8_pad[
                    r * dh:r * dh + int(layer.out_h) * sh:sh,
                    s * dw:s * dw + int(layer.out_w) * sw:sw,
                    :,
                ].reshape(-1, int(layer.out_c))
                acc_2d = (acc_2d + win * w_diff[tap_i][None, :]).astype(np.int32)
                tap_i += 1
        pre_is_u8 = pre_dt == int(DType.UINT8)
        zp_s8 = _s8_from_byte((int(layer.out_zp) & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
        if pre_is_u8:
            cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
            cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
        else:
            cmin_s = max(-128, min(127, int(layer.clamp_min)))
            cmax_s = max(-128, min(127, int(layer.clamp_max)))
        q_s8 = requantize_int32(
            acc_2d, eff_b[None, :], mult[None, :], rsh[None, :],
            zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
        )
        pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
        if fused_lut:
            epi_rec_b = (
                (int(layer.n_padded) if (flags & int(LayerFlags.HW_ACCELERATED)) else n_pad_w) * _EPILOGUE_BYTES
            ) if per_ch else _EPILOGUE_BYTES
            lut_off = int(layer.epilogue_pkg_off) + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="depthwise LUT"),
                dtype=np.uint8, count=256,
            )
            out_u8 = lut_arr[pre_u8]
        else:
            out_u8 = pre_u8
        _write_rows_slot(
            buffers, out_slot, out_off, out_u8.view(_np_dt(layer.out_dtype_code)), dst_str,
            where="dw.out",
        )

    # --- Pooling ----------------------------------------------------------------------------

    def _run_maxpool(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        tn = self.tile_n
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        pre_np_dt = _np_dt(pre_dt)
        in_np_dt = _np_dt(layer.in_dtype)
        x = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, in_np_dt,
            where="maxpool.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        op = OpType(int(layer.op_type))
        if op == OpType.GLOBAL_MAXPOOL2D:
            out = x.reshape(int(layer.in_h) * int(layer.in_w), int(layer.in_c)).max(axis=0).reshape(
                1, 1, int(layer.out_c)
            )
        else:
            kh, kw, sh, sw = layer.unpack_kernel()
            sh = sh or 1
            sw = sw or 1
            dh = ((int(layer.reserved0) >> 4) & 0xF) or 1
            dw = (int(layer.reserved0) & 0xF) or 1
            pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
            qmin_cast = np.uint8(0) if int(layer.in_dtype) == int(DType.UINT8) else np.int8(-128)
            x_pad = (
                np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=qmin_cast)
                if (pad_t or pad_l or pad_b or pad_r) else x
            )
            out = np.empty((int(layer.out_h), int(layer.out_w), int(layer.out_c)), dtype=in_np_dt)
            for oh in range(int(layer.out_h)):
                hs = oh * sh
                for ow in range(int(layer.out_w)):
                    ws = ow * sw
                    out[oh, ow] = x_pad[hs:hs + kh * dh:dh, ws:ws + kw * dw:dw, :].max(axis=(0, 1))
        pre_zp_val = (int(layer.out_zp) & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)
        req_flag = int(layer.reserved1) & 0x0F
        has_epi = (
            req_flag != 0
            or (int(layer.reserved0) == 1 and req_flag == 0)
            or layer.in_zp_val != pre_zp_val
            or int(layer.in_dtype) != pre_dt
        )
        if has_epi:
            rec = ChannelEpilogue.unpack(_region_slice(
                self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="pool epilogue"
            ))
            if rec.mult != 0:
                out_q = requantize_int32(
                    out.astype(np.int32),
                    np.int32(rec.effective_bias),
                    np.int32(rec.mult),
                    np.uint8(rec.rshift),
                    zp_out=pre_zp_val,
                    clamp_min=int(layer.clamp_min),
                    clamp_max=int(layer.clamp_max),
                    out_dtype=pre_np_dt,
                )
            else:
                out_q = np.clip(out.astype(np.int32), int(layer.clamp_min), int(layer.clamp_max)).astype(pre_np_dt)
        else:
            out_q = np.clip(out.astype(np.int32), int(layer.clamp_min), int(layer.clamp_max)).astype(pre_np_dt)
        if fused_lut:
            epi_rec_b = _EPILOGUE_BYTES if (req_flag != 0 or (int(layer.reserved0) == 1 and req_flag == 0)) else 0
            lut_off = int(layer.epilogue_pkg_off) + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="pool LUT"),
                dtype=np.uint8, count=256,
            )
            out_q = lut_arr[out_q.view(np.uint8)].view(_np_dt(layer.out_dtype_code))
        _write_rows_slot(
            buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str,
            where="maxpool.out",
        )

    def _run_avgpool(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        op = OpType(int(layer.op_type))
        if op == OpType.GLOBAL_AVGPOOL2D:
            kh, kw, sh, sw = int(layer.in_h), int(layer.in_w), 1, 1
            pad_t = pad_l = pad_b = pad_r = 0
        else:
            kh, kw, sh, sw = layer.unpack_kernel()
            sh = sh or 1
            sw = sw or 1
            pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        pre_np_dt = _np_dt(pre_dt)
        pre_zp_val = (int(layer.out_zp) & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)
        in_np_dt = _np_dt(layer.in_dtype)
        x = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, in_np_dt,
            where="avgpool.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        rec = ChannelEpilogue.unpack(_region_slice(
            self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="avgpool epilogue"
        ))
        denom = kh * kw
        excl_pad = bool(int(layer.reserved5) & int(SUBFLAG_POOL_EXCLUDE_PAD))
        if not excl_pad or (pad_t, pad_l, pad_b, pad_r) == (0, 0, 0, 0):
            zp_cast = np.uint8(int(layer.in_zp) & 0xFF).view(in_np_dt)
            x_pad = (
                np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_cast)
                if (pad_t or pad_l or pad_b or pad_r) else x
            )
            sums = np.empty((int(layer.out_h), int(layer.out_w), int(layer.out_c)), dtype=np.int32)
            for oh in range(int(layer.out_h)):
                hs = oh * sh
                for ow in range(int(layer.out_w)):
                    ws = ow * sw
                    sums[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].astype(np.int32).sum(axis=(0, 1))
            out_q = requantize_int32(
                sums,
                np.int32(rec.effective_bias),
                np.int32(rec.mult),
                np.uint8(rec.rshift),
                zp_out=pre_zp_val,
                clamp_min=int(layer.clamp_min),
                clamp_max=int(layer.clamp_max),
                out_dtype=pre_np_dt,
            )
        else:
            out_q = np.empty((int(layer.out_h), int(layer.out_w), int(layer.out_c)), dtype=pre_np_dt)
            for oh in range(int(layer.out_h)):
                ih0 = max(0, oh * sh - pad_t)
                ih1 = min(int(layer.in_h), oh * sh - pad_t + kh)
                for ow in range(int(layer.out_w)):
                    iw0 = max(0, ow * sw - pad_l)
                    iw1 = min(int(layer.in_w), ow * sw - pad_l + kw)
                    vcnt = max(1, (ih1 - ih0) * (iw1 - iw0))
                    s_val = x[ih0:ih1, iw0:iw1, :].astype(np.int32).sum(axis=(0, 1))
                    if vcnt == denom:
                        adj = s_val
                    else:
                        diff = s_val - vcnt * layer.in_zp_val
                        num_sc = diff.astype(np.int64) * np.int64(denom)
                        adj_diff = np.where(
                            num_sc >= 0,
                            (num_sc + (vcnt // 2)) // vcnt,
                            -((-num_sc + (vcnt // 2)) // vcnt),
                        ).astype(np.int32)
                        adj = adj_diff - int(rec.effective_bias)
                    out_q[oh, ow] = requantize_int32(
                        adj, np.int32(rec.effective_bias), np.int32(rec.mult), np.uint8(rec.rshift),
                        zp_out=pre_zp_val, clamp_min=int(layer.clamp_min), clamp_max=int(layer.clamp_max),
                        out_dtype=pre_np_dt,
                    )
        if fused_lut:
            lut_off = int(layer.epilogue_pkg_off) + LITENPU_ALIGN_BYTES
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="avgpool LUT"),
                dtype=np.uint8, count=256,
            )
            out_q = lut_arr[out_q.view(np.uint8)].view(_np_dt(layer.out_dtype_code))
        _write_rows_slot(
            buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str,
            where="avgpool.out",
        )

    # --- Elementwise / LUT / DMA ops --------------------------------------------------------

    def _run_elemwise_add(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        in2_slot: int,
        out_slot: int,
        in_off: int,
        in2_off: int,
        out_off: int,
        s1_str: int,
        s2_str: int,
        dst_str: int,
    ) -> None:
        m_rows = int(layer.out_h) * int(layer.out_w)
        bcast = bool(flags & int(LayerFlags.BROADCAST_IN2))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        in1_u8 = int(layer.in_dtype) == int(DType.UINT8)
        in2_u8 = bool(int(layer.reserved5) & int(SUBFLAG_IN2_UINT8)) or int(layer.w_dtype) == int(DType.UINT8)
        pre_u8 = (
            bool(int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8))
            if fused_lut else (int(layer.out_dtype_code) == int(DType.UINT8))
        )
        x1_u8 = _read_rows_slot(buffers, in_slot, in_off, m_rows, int(layer.out_c), s1_str, np.uint8, where="add.in1")
        x2_u8 = _read_rows_slot(buffers, in2_slot, in2_off, 1 if bcast else m_rows, int(layer.out_c), s2_str, np.uint8, where="add.in2")
        s1_s8 = ((x1_u8 ^ 0x80).view(np.int8) if in1_u8 else x1_u8.view(np.int8)).astype(np.int64)
        s2_s8 = ((x2_u8 ^ 0x80).view(np.int8) if in2_u8 else x2_u8.view(np.int8)).astype(np.int64)
        rec0 = ChannelEpilogue.unpack(_region_slice(self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="add epi0"))
        rec1 = ChannelEpilogue.unpack(_region_slice(self.epilogue, layer.epilogue_pkg_off + _EPILOGUE_BYTES, _EPILOGUE_BYTES, what="add epi1"))
        d1 = s1_s8 + np.int64(rec0.effective_bias)
        d2 = s2_s8 + np.int64(rec1.effective_bias)
        r1, r2 = int(rec0.rshift), int(rec1.rshift)
        sh1 = (d1 * np.int64(rec0.mult) + (np.int64(1) << (r1 - 1) if r1 > 0 else 0)) >> r1 if r1 <= 62 else np.zeros_like(d1)
        sh2 = (d2 * np.int64(rec1.mult) + (np.int64(1) << (r2 - 1) if r2 > 0 else 0)) >> r2 if r2 <= 62 else np.zeros_like(d2)
        zp_raw = (int(layer.out_zp) & 0xFF) ^ (0x80 if pre_u8 else 0)
        zp_s = zp_raw - 256 if zp_raw >= 128 else zp_raw
        cmin_s = (int(layer.clamp_min) - 128) if pre_u8 else int(layer.clamp_min)
        cmax_s = (int(layer.clamp_max) - 128) if pre_u8 else int(layer.clamp_max)
        y_s = np.clip(sh1 + sh2 + np.int64(zp_s), cmin_s, cmax_s).astype(np.int8)
        pre_b = (y_s.view(np.uint8) ^ 0x80) if pre_u8 else y_s.view(np.uint8)
        if fused_lut:
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, int(layer.epilogue_pkg_off) + 64, 256, what="add LUT"),
                dtype=np.uint8, count=256,
            )
            out_b = lut_arr[pre_b]
        else:
            out_b = pre_b
        _write_rows_slot(buffers, out_slot, out_off, out_b, dst_str, where="add.out")

    def _run_elemwise_mul(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        in2_slot: int,
        out_slot: int,
        in_off: int,
        in2_off: int,
        out_off: int,
        s1_str: int,
        s2_str: int,
        dst_str: int,
    ) -> None:
        m_rows = int(layer.out_h) * int(layer.out_w)
        bcast = bool(flags & int(LayerFlags.BROADCAST_IN2))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        in1_dt = _np_dt(layer.in_dtype)
        in2_u8 = bool(int(layer.reserved5) & int(SUBFLAG_IN2_UINT8)) or int(layer.w_dtype) == int(DType.UINT8)
        in2_dt = np.dtype(np.uint8 if in2_u8 else np.int8)
        pre_u8 = (
            bool(int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8))
            if fused_lut else (int(layer.out_dtype_code) == int(DType.UINT8))
        )
        x1 = _read_rows_slot(buffers, in_slot, in_off, m_rows, int(layer.out_c), s1_str, in1_dt, where="mul.in1").astype(np.int32)
        x2 = _read_rows_slot(buffers, in2_slot, in2_off, 1 if bcast else m_rows, int(layer.out_c), s2_str, in2_dt, where="mul.in2").astype(np.int32)
        zp1 = layer.in_zp_val
        zp2 = (int(layer.reserved2) & 0xFF) if in2_u8 else (
            (int(layer.reserved2) & 0xFF) - 256 if (int(layer.reserved2) & 0xFF) >= 128 else (int(layer.reserved2) & 0xFF)
        )
        prod = (x1 - zp1) * (x2 - zp2)
        rec0 = ChannelEpilogue.unpack(_region_slice(self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="mul epi"))
        zp_raw = (int(layer.out_zp) & 0xFF) ^ (0x80 if pre_u8 else 0)
        zp_s = zp_raw - 256 if zp_raw >= 128 else zp_raw
        cmin_s = (int(layer.clamp_min) - 128) if pre_u8 else int(layer.clamp_min)
        cmax_s = (int(layer.clamp_max) - 128) if pre_u8 else int(layer.clamp_max)
        q_s8 = requantize_int32(
            prod, np.int32(rec0.effective_bias), np.int32(rec0.mult), np.uint8(rec0.rshift),
            zp_out=zp_s, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
        )
        pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_u8 else q_s8.view(np.uint8)
        if fused_lut:
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, int(layer.epilogue_pkg_off) + 64, 256, what="mul LUT"),
                dtype=np.uint8, count=256,
            )
            out_b = lut_arr[pre_b]
        else:
            out_b = pre_b
        _write_rows_slot(buffers, out_slot, out_off, out_b, dst_str, where="mul.out")

    def _run_concat(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        in_rows = int(layer.in_h) * int(layer.in_w)
        x_u8 = _read_rows_slot(buffers, in_slot, in_off, in_rows, int(layer.in_c), s1_str, np.uint8, where="concat.in")
        if flags & int(LayerFlags.FUSED_LUT):
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, layer.epilogue_pkg_off, 256, what="concat LUT"),
                dtype=np.uint8, count=256,
            )
            x_u8 = lut_arr[x_u8]
        offset = int(layer.aux_u16)
        if int(layer.reserved5) & int(SUBFLAG_AXIS_H):
            row_off = offset * int(layer.out_w)
            _write_rows_slot(buffers, out_slot, out_off + row_off * dst_str, x_u8, dst_str, where="concat.out_h")
        elif int(layer.reserved5) & int(SUBFLAG_AXIS_W):
            x_3d = x_u8.reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
            for h in range(int(layer.in_h)):
                for w in range(int(layer.in_w)):
                    doff = out_off + (h * int(layer.out_w) + offset + w) * dst_str
                    _write_blob_slot(buffers, out_slot, doff, x_3d[h, w].tobytes(), where="concat.out_w")
        else:
            m_rows = int(layer.out_h) * int(layer.out_w)
            for m in range(m_rows):
                doff = out_off + m * dst_str + offset
                _write_blob_slot(buffers, out_slot, doff, x_u8[m].tobytes(), where="concat.out_c")

    def _run_slice(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        in_rows = int(layer.in_h) * int(layer.in_w)
        x_3d = _read_rows_slot(buffers, in_slot, in_off, in_rows, int(layer.in_c), s1_str, np.uint8, where="slice.in").reshape(
            int(layer.in_h), int(layer.in_w), int(layer.in_c)
        )
        h0 = ((int(layer.pads_packed) >> 24) & 0xFF) | (((int(layer.pads_packed) >> 8) & 0xFF) << 8)
        w0 = ((int(layer.pads_packed) >> 16) & 0xFF) | ((int(layer.pads_packed) & 0xFF) << 8)
        c0 = int(layer.aux_u16)
        hs = ((int(layer.kernel_packed) >> 12) & 0xF) or 1
        ws = ((int(layer.kernel_packed) >> 8) & 0xF) or 1
        cs = ((int(layer.kernel_packed) >> 4) & 0xF) or 1
        sliced = np.ascontiguousarray(
            x_3d[
                h0:h0 + int(layer.out_h) * hs:hs,
                w0:w0 + int(layer.out_w) * ws:ws,
                c0:c0 + int(layer.out_c) * cs:cs,
            ]
        )
        _write_rows_slot(buffers, out_slot, out_off, sliced.reshape(-1, int(layer.out_c)), dst_str, where="slice.out")

    def _run_pad(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        pt, pl, pb, pr = _unpack_pads(layer.pads_packed)
        pc0 = int(layer.aux_u16)
        pc1 = int(layer.out_c) - pc0 - int(layer.in_c)
        in_rows = int(layer.in_h) * int(layer.in_w)
        x_3d = _read_rows_slot(buffers, in_slot, in_off, in_rows, int(layer.in_c), s1_str, np.uint8, where="pad.in").reshape(
            int(layer.in_h), int(layer.in_w), int(layer.in_c)
        )
        pad_mode = int(layer.reserved0) & 0xFF
        if pad_mode == PAD_MODE_EDGE:
            padded = np.pad(x_3d, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
            if pc0 or pc1:
                padded = np.pad(
                    padded, ((0, 0), (0, 0), (pc0, pc1)), mode="constant",
                    constant_values=np.uint8(int(layer.reserved2) & 0xFF),
                )
        elif pad_mode == PAD_MODE_REFLECT:
            padded = np.pad(x_3d, ((pt, pb), (pl, pr), (0, 0)), mode="reflect")
            if pc0 or pc1:
                padded = np.pad(
                    padded, ((0, 0), (0, 0), (pc0, pc1)), mode="constant",
                    constant_values=np.uint8(int(layer.reserved2) & 0xFF),
                )
        else:
            padded = np.pad(
                x_3d, ((pt, pb), (pl, pr), (pc0, pc1)), mode="constant",
                constant_values=np.uint8(int(layer.reserved2) & 0xFF),
            )
        _write_rows_slot(buffers, out_slot, out_off, padded.reshape(-1, int(layer.out_c)), dst_str, where="pad.out")

    def _run_resize_nearest(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        sh = ((int(layer.reserved1) >> 4) & 0xF) or (int(layer.out_h) // int(layer.in_h))
        sw = (int(layer.reserved1) & 0xF) or (int(layer.out_w) // int(layer.in_w))
        in_rows = int(layer.in_h) * int(layer.in_w)
        x_3d = _read_rows_slot(buffers, in_slot, in_off, in_rows, int(layer.in_c), s1_str, np.uint8, where="resize.in").reshape(
            int(layer.in_h), int(layer.in_w), int(layer.in_c)
        )
        resized = np.ascontiguousarray(np.repeat(np.repeat(x_3d, sh, axis=0), sw, axis=1))
        _write_rows_slot(buffers, out_slot, out_off, resized.reshape(-1, int(layer.out_c)), dst_str, where="resize.out")

    def _run_gather(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        in2_slot: int,
        out_slot: int,
        in_off: int,
        in2_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        m_rows = int(layer.out_h) * int(layer.out_w)
        out_c = int(layer.out_c)
        vocab_rows = int(layer.pads_packed)
        if int(layer.reserved0) & GATHER_R0_WEIGHT_TABLE:
            t_str = int(layer.k_padded) if int(layer.k_padded) > 0 else out_c
            idx_raw = _read_blob_slot(buffers, in_slot, in_off, m_rows * 4, where="gather.idx")
            idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
            if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                raise MockPlanRuntimeError(f"GATHER index out of bounds [0, {vocab_rows}).")
            gathered = np.empty((m_rows, out_c), dtype=np.uint8)
            for r, ix in enumerate(idx_vec):
                woff = int(layer.weight_pkg_off) + int(ix) * t_str
                gathered[r] = np.frombuffer(
                    _region_slice(self.weights, woff, out_c, what="gather weights"), dtype=np.uint8, count=out_c
                )
        elif int(layer.reserved0) & GATHER_R0_CONST_INDICES:
            v_lim = vocab_rows if vocab_rows > 0 else (int(layer.in_h) * int(layer.in_w))
            tbl_2d = _read_rows_slot(buffers, in_slot, in_off, v_lim, out_c, s1_str, np.uint8, where="gather.table")
            idx_raw = _region_slice(self.weights, layer.weight_pkg_off, m_rows * 4, what="gather const idx")
            idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
            if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                raise MockPlanRuntimeError(f"GATHER index out of bounds [0, {vocab_rows}).")
            gathered = np.ascontiguousarray(tbl_2d[idx_vec])
        else:
            v_lim = vocab_rows if vocab_rows > 0 else (int(layer.in_h) * int(layer.in_w))
            tbl_2d = _read_rows_slot(buffers, in_slot, in_off, v_lim, out_c, s1_str, np.uint8, where="gather.table")
            idx_raw = _read_blob_slot(buffers, in2_slot, in2_off, m_rows * 4, where="gather.idx")
            idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
            if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                raise MockPlanRuntimeError(f"GATHER index out of bounds [0, {vocab_rows}).")
            gathered = np.ascontiguousarray(tbl_2d[idx_vec])
        if ((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT))) and dst_str > out_c:
            padded_out = np.full((m_rows, dst_str), int(layer.out_zp) & 0xFF, dtype=np.uint8)
            padded_out[:, :out_c] = gathered
            _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="gather.out_pad")
        else:
            _write_rows_slot(buffers, out_slot, out_off, gathered, dst_str, where="gather.out")

    # --- BMM / Transpose / Norm / Softmax ---------------------------------------------------

    def _run_batched_matmul(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        in2_slot: int,
        out_slot: int,
        in_off: int,
        in2_off: int,
        out_off: int,
        s1_str: int,
        s2_str: int,
        dst_str: int,
    ) -> None:
        aux_b = int(layer.aux_u16)
        batch = aux_b if aux_b > 0 else 1
        m_per = (
            int(layer.in_w)
            if (batch > 1 and int(layer.in_h) == batch and int(layer.out_h) == batch)
            else (int(layer.out_h) * int(layer.out_w))
        )
        tot_m = batch * m_per
        k_cols = int(layer.in_c)
        n_cols = int(layer.out_c)
        k_padded = int(layer.k_padded)
        n_padded = int(layer.n_padded)
        trans_b = bool(flags & int(LayerFlags.TRANSPOSE_B))
        bcast_b = bool(flags & int(LayerFlags.BROADCAST_IN2))
        per_ch = bool(flags & int(LayerFlags.PER_CHANNEL_REQ))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        hw_accel = bool(flags & int(LayerFlags.HW_ACCELERATED))
        in1_is_u8 = int(layer.in_dtype) == int(DType.UINT8)
        in2_is_u8 = bool(int(layer.reserved5) & int(SUBFLAG_IN2_UINT8)) or int(layer.w_dtype) == int(DType.UINT8)
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        pre_is_u8 = pre_dt == int(DType.UINT8)
        b_cols = k_cols if trans_b else n_cols
        b_rows = n_cols if trans_b else k_cols
        kv_rep = max(1, int(layer.kernel_packed))
        b_batches = 1 if bcast_b else max(1, batch // kv_rep)
        a_u8 = _read_rows_slot(buffers, in_slot, in_off, tot_m, k_cols, s1_str, np.uint8, where="bmm.a").reshape(
            batch, m_per, k_cols
        )
        b_u8 = _read_rows_slot(buffers, in2_slot, in2_off, b_batches * b_rows, b_cols, s2_str, np.uint8, where="bmm.b").reshape(
            b_batches, b_rows, b_cols
        )
        zpa_raw = int(layer.in_zp) & 0xFF
        zpb_raw = int(layer.reserved2) & 0xFF
        za_s8 = _s8_from_byte(zpa_raw ^ (0x80 if in1_is_u8 else 0))
        zb_s8 = _s8_from_byte(zpb_raw ^ (0x80 if in2_is_u8 else 0))
        zp_s8 = _s8_from_byte((int(layer.out_zp) & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
        if pre_is_u8:
            cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
            cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
        else:
            cmin_s = max(-128, min(127, int(layer.clamp_min)))
            cmax_s = max(-128, min(127, int(layer.clamp_max)))
        n_epi = (n_padded if hw_accel else n_cols) if per_ch else 1
        eff_b = np.zeros((n_epi,), dtype=np.int32)
        mult = np.zeros((n_epi,), dtype=np.int32)
        rsh = np.zeros((n_epi,), dtype=np.uint8)
        for c in range(n_epi):
            rec = ChannelEpilogue.unpack(_region_slice(
                self.epilogue, int(layer.epilogue_pkg_off) + c * _EPILOGUE_BYTES,
                _EPILOGUE_BYTES, what="bmm epilogue",
            ))
            eff_b[c] = rec.effective_bias
            mult[c] = rec.mult
            rsh[c] = rec.rshift
        lut_arr = None
        if fused_lut:
            epi_rec_b = ((n_padded if hw_accel else n_cols) * _EPILOGUE_BYTES) if per_ch else _EPILOGUE_BYTES
            lut_off = int(layer.epilogue_pkg_off) + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="bmm LUT"), dtype=np.uint8, count=256
            )

        if hw_accel:
            a_pad_s8 = np.full((batch, m_per, k_padded), za_s8, dtype=np.int8)
            a_pad_s8[:, :, :k_cols] = (a_u8 ^ 0x80).view(np.int8) if in1_is_u8 else a_u8.view(np.int8)
            b_pad_s8 = np.full((b_batches, k_padded, n_padded), zb_s8, dtype=np.int8)
            b_in_s8 = (b_u8 ^ 0x80).view(np.int8) if in2_is_u8 else b_u8.view(np.int8)
            b_kn_s8 = np.swapaxes(b_in_s8, -1, -2) if trans_b else b_in_s8
            b_pad_s8[:, :k_cols, :n_cols] = b_kn_s8
            if not bcast_b and kv_rep > 1:
                b_pad_s8 = np.repeat(b_pad_s8, kv_rep, axis=0)
            a_i64 = a_pad_s8.astype(np.int64)
            b_i64 = b_pad_s8.astype(np.int64)
            raw_mac = np.matmul(a_i64, b_i64)
            rsum_a = a_i64.sum(axis=-1, keepdims=True)
            csum_b = b_i64.sum(axis=-2, keepdims=True)
            acc_hw = ((raw_mac - np.int64(zb_s8) * rsum_a - np.int64(za_s8) * csum_b) & 0xFFFFFFFF).astype(
                np.uint32
            ).view(np.int32).reshape(tot_m, n_padded)
            q_s8 = requantize_int32(
                acc_hw,
                eff_b[None, :],
                mult[None, :],
                rsh[None, :],
                zp_out=zp_s8,
                clamp_min=cmin_s,
                clamp_max=cmax_s,
                out_dtype=np.int8,
            )
            pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
            out_hw_u8 = lut_arr[pre_b] if lut_arr is not None else pre_b
            if flags & int(LayerFlags.PAD64_OUT):
                _write_rows_slot(buffers, out_slot, out_off, out_hw_u8[:, :n_cols], dst_str, where="bmm.out_hw")
            else:
                _write_rows_slot(
                    buffers, out_slot, out_off,
                    np.ascontiguousarray(out_hw_u8[:, :n_cols]), dst_str,
                    where="bmm.out_hw",
                )
        else:
            zp1_v = int(zpa_raw) if in1_is_u8 else _s8_from_byte(zpa_raw)
            zp2_v = int(zpb_raw) if in2_is_u8 else _s8_from_byte(zpb_raw)
            a_i32 = (a_u8.astype(np.int32) if in1_is_u8 else a_u8.view(np.int8).astype(np.int32)) - zp1_v
            b_raw_i32 = (b_u8.astype(np.int32) if in2_is_u8 else b_u8.view(np.int8).astype(np.int32)) - zp2_v
            b_i32 = np.swapaxes(b_raw_i32, -1, -2) if trans_b else b_raw_i32
            if not bcast_b and kv_rep > 1:
                b_i32 = np.repeat(b_i32, kv_rep, axis=0)
            dots = np.matmul(a_i32, b_i32).astype(np.int32).reshape(tot_m, n_cols)
            zp_u32 = (int(k_padded) * za_s8 * zb_s8) & 0xFFFFFFFF
            zp_bias = zp_u32 - (1 << 32) if zp_u32 >= (1 << 31) else zp_u32
            acc_cpu = ((dots.astype(np.int64) - np.int64(zp_bias)) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
            q_s8 = requantize_int32(
                acc_cpu,
                eff_b[None, :],
                mult[None, :],
                rsh[None, :],
                zp_out=zp_s8,
                clamp_min=cmin_s,
                clamp_max=cmax_s,
                out_dtype=np.int8,
            )
            pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
            out_u8 = lut_arr[pre_b] if lut_arr is not None else pre_b
            if ((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT))) and dst_str > n_cols:
                tail_b = int(lut_arr[layer.out_zp & 0xFF]) if lut_arr is not None else (int(layer.out_zp) & 0xFF)
                padded_out = np.full((tot_m, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :n_cols] = out_u8
                _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="bmm.out_cpu_pad")
            else:
                _write_rows_slot(buffers, out_slot, out_off, out_u8, dst_str, where="bmm.out_cpu")

    def _run_transpose(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        subop = int(layer.reserved0)
        fill_b = int(layer.in_zp) & 0xFF
        if subop == TRANSPOSE_SUBOP_MAT2D:
            m_rows = int(layer.out_c)
            n_cols = int(layer.in_c)
            aux_b = int(layer.aux_u16)
            in_tot = int(layer.in_h) * int(layer.in_w)
            batch = aux_b if aux_b > 1 else (in_tot // m_rows if m_rows > 0 and in_tot >= m_rows else 1)
            x_3d = _read_rows_slot(
                buffers, in_slot, in_off, batch * m_rows, n_cols, s1_str, np.uint8, where="tr.in"
            ).reshape(batch, m_rows, n_cols)
            y_2d = np.ascontiguousarray(x_3d.transpose(0, 2, 1)).reshape(batch * n_cols, m_rows)
            tot_out_rows = batch * n_cols
            out_any_str = bool((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT)))
            if flags & int(LayerFlags.HW_ACCELERATED):
                tm = self.tile_m
                dma_bytes = self.dma_bus_width // 8
                m_pad_tm = align_up(m_rows, tm)
                hw_out_str = (
                    dst_str
                    if (out_any_str and dst_str >= m_pad_tm and (dst_str % dma_bytes) == 0)
                    else m_pad_tm
                )
                hw_mat = np.full((tot_out_rows, m_pad_tm), fill_b, dtype=np.uint8)
                hw_mat[:, :m_rows] = y_2d
                _write_rows_slot(buffers, out_slot, out_off, hw_mat, hw_out_str, where="tr.out_hw")
                if (not out_any_str) and hw_out_str > m_rows and tot_out_rows > 1:
                    _write_blob_slot(buffers, out_slot, out_off, y_2d.tobytes(), where="tr.out_hw_compact")
            elif out_any_str and dst_str > m_rows:
                padded_out = np.full((tot_out_rows, dst_str), fill_b, dtype=np.uint8)
                padded_out[:, :m_rows] = y_2d
                _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="tr.out_pad")
            else:
                _write_rows_slot(buffers, out_slot, out_off, y_2d, dst_str, where="tr.out")
        elif subop == TRANSPOSE_SUBOP_SWAP_MID:
            ch = int(layer.in_c)
            d1 = int(layer.out_w)
            d2 = int(layer.in_w)
            aux_b = int(layer.aux_u16)
            batch = (aux_b if aux_b > 0 else 1) if (int(layer.in_h) == d1 and int(layer.out_h) == d2) else (
                int(layer.in_h) // d1
            )
            if flags & int(LayerFlags.HW_ACCELERATED):
                dma_bytes = self.dma_bus_width // 8
                row_bytes = align_up(ch, dma_bytes)
                x_4d = _read_rows_slot(
                    buffers, in_slot, in_off, batch * d1 * d2, row_bytes, s1_str, np.uint8, where="swap.in"
                ).reshape(batch, d1, d2, row_bytes)
                y_2d = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(batch * d2 * d1, row_bytes)
                _write_rows_slot(buffers, out_slot, out_off, y_2d, dst_str, where="swap.out_hw")
            else:
                x_4d = _read_rows_slot(
                    buffers, in_slot, in_off, batch * d1 * d2, ch, s1_str, np.uint8, where="swap.in"
                ).reshape(batch, d1, d2, ch)
                y_2d = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(batch * d2 * d1, ch)
                if ((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT))) and dst_str > ch:
                    padded_out = np.full((batch * d2 * d1, dst_str), fill_b, dtype=np.uint8)
                    padded_out[:, :ch] = y_2d
                    _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="swap.out_pad")
                else:
                    _write_rows_slot(buffers, out_slot, out_off, y_2d, dst_str, where="swap.out")
        else:
            raise MockPlanUnsupportedError(f"Unsupported TRANSPOSE_2D subop={subop}.")

    def _run_norm(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        is_rms = OpType(int(layer.op_type)) == OpType.RMSNORM
        base_m = int(layer.out_h) * int(layer.out_w)
        batch = int(layer.aux_u16) if (int(layer.aux_u16) > 1 and int(layer.m_padded) != base_m) else 1
        m_rows = base_m * batch
        ch = int(layer.in_c)
        per_ch = bool(flags & int(LayerFlags.PER_CHANNEL_REQ))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        pre_np_dt = _np_dt(pre_dt)
        pre_zp_val = (int(layer.out_zp) & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)
        in_np_dt = _np_dt(layer.in_dtype)
        x_2d = _read_rows_slot(buffers, in_slot, in_off, m_rows, ch, s1_str, in_np_dt, where="norm.in")
        hdr_rec = ChannelEpilogue.unpack(_region_slice(
            self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="norm hdr"
        ))
        raw_eps = int(hdr_rec.effective_bias) & 0xFFFFFFFF
        eps_q16 = 1 if raw_eps == 0 else raw_eps
        n_aff = ch if per_ch else 1
        gamma_q16 = np.zeros((n_aff,), dtype=np.int32)
        beta_q16 = np.zeros((n_aff,), dtype=np.int32)
        for c in range(n_aff):
            aff = ChannelEpilogue.unpack(_region_slice(
                self.epilogue, int(layer.epilogue_pkg_off) + (c + 1) * _EPILOGUE_BYTES,
                _EPILOGUE_BYTES, what="norm aff",
            ))
            gamma_q16[c] = aff.mult
            beta_q16[c] = aff.effective_bias
        if is_rms:
            out_q = eval_rmsnorm_rows_from_params(
                x=x_2d,
                in_zp=layer.in_zp_val,
                eps_q16=eps_q16,
                gamma_q16=gamma_q16,
                out_zp=pre_zp_val,
                clamp_min=int(layer.clamp_min),
                clamp_max=int(layer.clamp_max),
                out_dtype=pre_np_dt,
            )
        else:
            out_q = eval_layernorm_rows_from_params(
                x=x_2d,
                in_zp=layer.in_zp_val,
                eps_q16=eps_q16,
                gamma_q16=gamma_q16,
                beta_q16=beta_q16,
                out_zp=pre_zp_val,
                clamp_min=int(layer.clamp_min),
                clamp_max=int(layer.clamp_max),
                out_dtype=pre_np_dt,
            )
        out_u8 = out_q.view(np.uint8)
        lut_arr = None
        if fused_lut:
            epi_rec_b = (1 + n_aff) * _EPILOGUE_BYTES
            lut_off = int(layer.epilogue_pkg_off) + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="norm LUT"), dtype=np.uint8, count=256
            )
            out_u8 = lut_arr[out_u8]
        if ((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT))) and dst_str > ch:
            tail_b = int(lut_arr[layer.out_zp & 0xFF]) if lut_arr is not None else (int(layer.out_zp) & 0xFF)
            padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
            padded_out[:, :ch] = out_u8
            _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="norm.out_pad")
        else:
            _write_rows_slot(buffers, out_slot, out_off, out_u8.view(_np_dt(pre_dt)), dst_str, where="norm.out")

    def _run_softmax(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        is_causal = bool(int(layer.reserved0) & SOFTMAX_R0_CAUSAL_MASK)
        base_m = int(layer.out_h) * int(layer.out_w)
        batch = int(layer.aux_u16) if (
            (not is_causal) and int(layer.aux_u16) > 1 and int(layer.m_padded) != base_m
        ) else 1
        m_rows = base_m * batch
        ch = int(layer.in_c)
        c_base = max(1, int(layer.aux_u16)) if is_causal else 1
        s_q = max(1, int(layer.out_w))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        pre_np_dt = _np_dt(pre_dt)
        pre_zp_val = (int(layer.out_zp) & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)
        in_np_dt = _np_dt(layer.in_dtype)
        x_2d = _read_rows_slot(buffers, in_slot, in_off, m_rows, ch, s1_str, in_np_dt, where="softmax.in")
        rec = ChannelEpilogue.unpack(_region_slice(
            self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="softmax epilogue"
        ))
        inv_out_q16 = int(rec.effective_bias) & 0xFFFFFFFF
        out_q = eval_softmax_rows_from_params(
            x=x_2d,
            exp_mult=int(rec.mult),
            exp_rshift=int(rec.rshift),
            inv_out_q16=inv_out_q16,
            out_zp=pre_zp_val,
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            out_dtype=pre_np_dt,
            causal_mask=is_causal,
            causal_base=c_base,
            seq_rows_per_head=s_q,
        )
        out_u8 = out_q.view(np.uint8)
        lut_arr = None
        if fused_lut:
            lut_off = int(layer.epilogue_pkg_off) + LITENPU_ALIGN_BYTES
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="softmax LUT"), dtype=np.uint8, count=256
            )
            out_u8 = lut_arr[out_u8]
        if ((flags & int(LayerFlags.STRIDED_OUT)) or (flags & int(LayerFlags.PAD64_OUT))) and dst_str > ch:
            mz_b = int(np.clip(int(pre_zp_val), int(layer.clamp_min), int(layer.clamp_max))) & 0xFF
            raw_tail = mz_b if is_causal else (int(layer.out_zp) & 0xFF)
            tail_b = int(lut_arr[raw_tail]) if lut_arr is not None else raw_tail
            padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
            padded_out[:, :ch] = out_u8
            _write_blob_slot(buffers, out_slot, out_off, padded_out.tobytes(), where="softmax.out_pad")
        else:
            _write_rows_slot(buffers, out_slot, out_off, out_u8.view(_np_dt(pre_dt)), dst_str, where="softmax.out")

    def _run_depth_to_space(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        x_3d = _read_rows_slot(
            buffers, in_slot, in_off, int(layer.in_h) * int(layer.in_w), int(layer.in_c),
            s1_str, out_np_dt, where="d2s.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        bs = int(layer.aux_u16) if int(layer.aux_u16) > 0 else int(layer.reserved1)
        d2s_flags = int(layer.reserved0) & 0xFF
        is_s2d = bool(d2s_flags & D2S_FLAG_S2D)
        is_crd = bool(d2s_flags & D2S_FLAG_CRD)
        if is_s2d:
            oh, ow, oc = int(layer.out_h), int(layer.out_w), int(layer.out_c)
            out_q = np.ascontiguousarray(
                x_3d.reshape(oh, bs, ow, bs, int(layer.in_c)).transpose(0, 2, 1, 3, 4).reshape(oh, ow, oc)
            )
        else:
            oh, ow, oc = int(layer.out_h), int(layer.out_w), int(layer.out_c)
            if is_crd:
                out_q = np.ascontiguousarray(
                    x_3d.reshape(int(layer.in_h), int(layer.in_w), oc, bs, bs).transpose(0, 3, 1, 4, 2).reshape(oh, ow, oc)
                )
            else:
                out_q = np.ascontiguousarray(
                    x_3d.reshape(int(layer.in_h), int(layer.in_w), bs, bs, oc).transpose(0, 2, 1, 3, 4).reshape(oh, ow, oc)
                )
        _write_rows_slot(buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str, where="d2s.out")

    def _run_reduce(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_np_dt = _np_dt(layer.in_dtype)
        x_3d = _read_rows_slot(
            buffers, in_slot, in_off, int(layer.in_h) * int(layer.in_w), int(layer.in_c),
            s1_str, in_np_dt, where="reduce.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        rmode = int(layer.reserved0) & 0xFF
        amask = int(layer.reserved1) & 0xFF
        axes = tuple(ax for ax in (0, 1, 2) if (amask & (1 << ax)) != 0)
        x_i64 = x_3d.astype(np.int64)
        if not axes:
            val = x_i64
        elif rmode == REDUCE_MODE_MAX:
            val = x_i64.max(axis=axes, keepdims=True)
        elif rmode == REDUCE_MODE_MIN:
            val = x_i64.min(axis=axes, keepdims=True)
        else:
            val = x_i64.sum(axis=axes, keepdims=True)
        rec = ChannelEpilogue.unpack(_region_slice(
            self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES, what="reduce epilogue"
        ))
        out_q = requantize_int32(
            val,
            np.int64(rec.effective_bias),
            np.int32(rec.mult),
            np.uint8(rec.rshift),
            zp_out=layer.out_zp_val,
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            out_dtype=out_np_dt,
        )
        _write_rows_slot(buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str, where="reduce.out")

    def _run_argmax(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
    ) -> None:
        m_rows = int(layer.in_h) * int(layer.in_w)
        in_np_dt = _np_dt(layer.in_dtype)
        x_2d = _read_rows_slot(buffers, in_slot, in_off, m_rows, int(layer.in_c), s1_str, in_np_dt, where="argmax.in")
        am_idx = x_2d.argmax(axis=1)
        if int(layer.out_dtype_code) == int(DType.INT32):
            out = am_idx.astype("<i4")
        elif int(layer.out_dtype_code) == int(DType.UINT8):
            out = np.minimum(am_idx, 255).astype(np.uint8)
        else:
            out = np.minimum(am_idx, 127).astype(np.int8)
        _write_blob_slot(buffers, out_slot, out_off, out.tobytes(), where="argmax.out")


    def _run_conv_transpose2d(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        if int(layer.reserved5) & int(SUBFLAG_DECONV_INTERLEAVE):
            sh = (int(layer.reserved1) >> 4) & 0xF
            sw = int(layer.reserved1) & 0xF
            crop_t, crop_l, _, _ = _unpack_pads(layer.pads_packed)
            in_u8 = _read_rows_slot(
                buffers, in_slot, in_off,
                int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, np.uint8,
                where="conv_t_interleave.in",
            ).reshape(int(layer.in_h), int(layer.in_w), sh, sw, int(layer.out_c))
            grid = np.ascontiguousarray(in_u8.transpose(0, 2, 1, 3, 4)).reshape(
                int(layer.in_h) * sh, int(layer.in_w) * sw, int(layer.out_c)
            )
            out_u8 = np.full(
                (int(layer.out_h), int(layer.out_w), int(layer.out_c)),
                np.uint8(int(layer.out_zp) & 0xFF), dtype=np.uint8,
            )
            vh = min(int(layer.out_h), max(0, grid.shape[0] - crop_t))
            vw = min(int(layer.out_w), max(0, grid.shape[1] - crop_l))
            if vh > 0 and vw > 0:
                out_u8[:vh, :vw, :] = grid[crop_t:crop_t + vh, crop_l:crop_l + vw, :]
            _write_rows_slot(
                buffers, out_slot, out_off,
                out_u8.view(out_np_dt).reshape(-1, int(layer.out_c)), dst_str,
                where="conv_t_interleave.out",
            )
            return
        kh, kw, sh, sw = layer.unpack_kernel()
        dh = ((int(layer.reserved0) >> 4) & 0xF) or 1
        dw = (int(layer.reserved0) & 0xF) or 1
        pad_t, pad_l, _, _ = _unpack_pads(layer.pads_packed)
        groups = max(1, int(layer.aux_u16))
        c_in_g = int(layer.in_c) // groups
        c_out_g = int(layer.out_c) // groups
        per_ch = bool(flags & int(LayerFlags.PER_CHANNEL_REQ))
        fused_lut = bool(flags & int(LayerFlags.FUSED_LUT))
        asym_wzp = bool(flags & int(LayerFlags.ASYM_WEIGHT_ZP))
        pre_dt = (
            int(DType.UINT8)
            if (fused_lut and (int(layer.reserved5) & int(SUBFLAG_PRE_LUT_UINT8)))
            else (int(DType.INT8) if fused_lut else int(layer.out_dtype_code))
        )
        in_is_u8 = int(layer.in_dtype) == int(DType.UINT8)
        w_is_u8 = int(layer.w_dtype) == int(DType.UINT8)
        w_is_4b = int(layer.w_dtype) in (int(DType.INT4), int(DType.UINT4))
        w_is_u4 = int(layer.w_dtype) == int(DType.UINT4)
        grp_quant = bool(flags & int(LayerFlags.GROUP_QUANT))
        group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
        k_per_oc = kh * kw * c_in_g
        in_u8 = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, np.uint8,
            where="conv_t.in",
        )
        x_s8 = ((in_u8 ^ 0x80).view(np.int8) if in_is_u8 else in_u8.view(np.int8)).astype(np.int32)
        zx_s8 = _s8_from_byte((int(layer.in_zp) & 0xFF) ^ (0x80 if in_is_u8 else 0))
        eff_b = np.zeros((int(layer.out_c),), dtype=np.int32)
        mult = np.zeros((int(layer.out_c),), dtype=np.int32)
        rsh = np.zeros((int(layer.out_c),), dtype=np.uint8)
        wzp = np.zeros((int(layer.out_c),), dtype=np.int32)
        for c in range(int(layer.out_c)):
            idx_e = c if per_ch else 0
            rec = ChannelEpilogue.unpack(_region_slice(
                self.epilogue,
                int(layer.epilogue_pkg_off) + idx_e * _EPILOGUE_BYTES,
                _EPILOGUE_BYTES,
                what="conv_t epilogue",
            ))
            eff_b[c] = rec.effective_bias
            mult[c] = rec.mult
            rsh[c] = rec.rshift
            wzp[c] = rec.w_zp if (asym_wzp and not grp_quant) else 0
        if w_is_4b:
            nib_bytes = (k_per_oc + 1) // 2
            if grp_quant:
                num_grps = (k_per_oc + group_size - 1) // group_size
                hdr_b = num_grps * 2
                oc_stride = hdr_b + nib_bytes
                w_weighted = np.empty((int(layer.out_c), k_per_oc), dtype=np.int32)
                for oc in range(int(layer.out_c)):
                    base_oc = int(layer.weight_pkg_off) + oc * oc_stride
                    words = np.frombuffer(
                        _region_slice(self.weights, base_oc, hdr_b, what="conv_t group hdr"),
                        dtype="<u2",
                    )
                    gm_oc = (words & 0x03FF).astype(np.int32)
                    raw6 = ((words >> 10) & 0x3F).astype(np.int32)
                    gz_oc = np.where(raw6 >= 32, raw6 - 64, raw6)
                    nibs = unpack_int4_nibbles(
                        _region_slice(self.weights, base_oc + hdr_b, nib_bytes, what="conv_t W4"),
                        count=k_per_oc,
                        is_uint4=w_is_u4,
                    ).astype(np.int32)
                    w_s4 = (nibs - 8) if w_is_u4 else nibs
                    for k_col in range(k_per_oc):
                        g_col = k_col // group_size
                        w_weighted[oc, k_col] = (w_s4[k_col] - gz_oc[g_col]) * gm_oc[g_col]
                w_diff = w_weighted.reshape(groups, c_out_g, kh, kw, c_in_g)
            else:
                packed_rows = np.frombuffer(
                    _region_slice(
                        self.weights, int(layer.weight_pkg_off),
                        int(layer.out_c) * nib_bytes, what="conv_t W4",
                    ),
                    dtype=np.uint8,
                ).reshape(int(layer.out_c), nib_bytes)
                nibs = unpack_int4_nibbles(packed_rows, count=k_per_oc, is_uint4=w_is_u4).astype(np.int32)
                w_s4 = (nibs - 8) if w_is_u4 else nibs
                w_diff = (w_s4 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
        else:
            w_u8 = np.frombuffer(
                _region_slice(
                    self.weights, int(layer.weight_pkg_off),
                    int(layer.out_c) * k_per_oc, what="conv_t W8",
                ),
                dtype=np.uint8,
            )
            w_s8 = (
                ((w_u8 ^ 0x80).view(np.int8) if w_is_u8 else w_u8.view(np.int8))
                .astype(np.int32)
                .reshape(int(layer.out_c), k_per_oc)
            )
            w_diff = (w_s8 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
        acc_full = np.empty((int(layer.out_h), int(layer.out_w), groups, c_out_g), dtype=np.int32)
        acc_full[:] = (zx_s8 * w_diff.sum(axis=(2, 3, 4)))[None, None, :, :]
        x_zc = x_s8.reshape(int(layer.in_h), int(layer.in_w), groups, c_in_g) - zx_s8
        for kh_i in range(kh):
            for kw_i in range(kw):
                for ih in range(int(layer.in_h)):
                    oh = ih * sh + kh_i * dh - pad_t
                    if oh < 0 or oh >= int(layer.out_h):
                        continue
                    for iw in range(int(layer.in_w)):
                        ow = iw * sw + kw_i * dw - pad_l
                        if ow < 0 or ow >= int(layer.out_w):
                            continue
                        acc_full[oh, ow] = (
                            acc_full[oh, ow]
                            + np.einsum(
                                "gc,goc->go",
                                x_zc[ih, iw],
                                w_diff[:, :, kh_i, kw_i, :],
                                dtype=np.int32,
                            )
                        ).astype(np.int32)
        pre_is_u8 = pre_dt == int(DType.UINT8)
        zp_s8 = _s8_from_byte((int(layer.out_zp) & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
        if pre_is_u8:
            cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
            cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
        else:
            cmin_s = max(-128, min(127, int(layer.clamp_min)))
            cmax_s = max(-128, min(127, int(layer.clamp_max)))
        q_s8 = requantize_int32(
            acc_full.reshape(-1, int(layer.out_c)),
            eff_b[None, :], mult[None, :], rsh[None, :],
            zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
        )
        pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
        if fused_lut:
            epi_rec_b = (int(layer.out_c) * _EPILOGUE_BYTES) if per_ch else _EPILOGUE_BYTES
            lut_off = int(layer.epilogue_pkg_off) + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
            lut_arr = np.frombuffer(
                _region_slice(self.epilogue, lut_off, 256, what="conv_t LUT"),
                dtype=np.uint8, count=256,
            )
            out_u8 = lut_arr[pre_u8]
        else:
            out_u8 = pre_u8
        _write_rows_slot(
            buffers, out_slot, out_off,
            out_u8.view(out_np_dt).reshape(-1, int(layer.out_c)), dst_str,
            where="conv_t.out",
        )

    def _run_resize_bilinear(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_np_dt = _np_dt(layer.in_dtype)
        x_3d = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, in_np_dt,
            where="resize_bilinear.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        needs_req = (int(layer.reserved1) & 0x0F) != 0
        if needs_req:
            rec = ChannelEpilogue.unpack(_region_slice(
                self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES,
                what="resize_bilinear epilogue",
            ))
            mult_i32, rsh_u8, eff_in_zp = int(rec.mult), int(rec.rshift), -int(rec.effective_bias)
        else:
            mult_i32, rsh_u8, eff_in_zp = 0, 0, int(layer.in_zp_val)
        out_q = eval_resize_bilinear_q16(
            x_3d,
            out_h=int(layer.out_h),
            out_w=int(layer.out_w),
            resize_mode=int(layer.reserved0) & 0xFF,
            in_zp=eff_in_zp,
            out_zp=layer.out_zp_val,
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            out_dtype=out_np_dt,
            requant=needs_req,
            mult_i32=mult_i32,
            rshift_u8=rsh_u8,
        )
        _write_rows_slot(
            buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str,
            where="resize_bilinear.out",
        )

    def _run_groupnorm(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_np_dt = _np_dt(layer.in_dtype)
        x_3d = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, in_np_dt,
            where="groupnorm.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        hdr = np.frombuffer(
            _region_slice(self.weights, layer.weight_pkg_off, 16, what="groupnorm header"),
            dtype="<i4", count=4,
        )
        gb = np.frombuffer(
            _region_slice(
                self.weights, int(layer.weight_pkg_off) + 16,
                int(layer.out_c) * 2 * 4, what="groupnorm gamma/beta",
            ),
            dtype="<i4", count=int(layer.out_c) * 2,
        ).reshape(int(layer.out_c), 2)
        out_q = eval_groupnorm_integer(
            x_3d,
            num_groups=max(1, int(layer.aux_u16)),
            in_zp=layer.in_zp_val,
            eps_q16=int(hdr[0]),
            gamma_q16=gb[:, 0],
            beta_q16=gb[:, 1],
            out_zp=layer.out_zp_val,
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            out_dtype=out_np_dt,
        )
        _write_rows_slot(
            buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str,
            where="groupnorm.out",
        )

    def _resolve_where_y(
        self,
        layer: _OpLayer,
        step: ps.Step | None,
        y_sh: tuple[int, int, int],
    ) -> tuple[int, int]:
        if step is None:
            raise MockPlanRuntimeError(
                "WHERE_SELECT: cannot resolve y operand descriptor without step metadata."
            )
        y_rows = max(1, int(y_sh[0]) * int(y_sh[1]))
        y_cols = max(1, int(y_sh[2]))
        y_off = int(layer.pads_packed)
        out_dt = int(layer.out_dtype_code)
        if out_dt == 0:
            out_dt = int(DType.INT8)
        y_dt = int(layer.w_dtype) if int(layer.w_dtype) != 0 else out_dt
        y_tensor = _resolve_operand_tensor(
            self.parsed, step,
            slot=None, offset=y_off,
            dtype_any=False, dtype_code=y_dt,
            rows=y_rows, cols=y_cols,
            required_mode=int(ps.AccessMode.READ),
            source_hint=(
                int(step.source_op_index)
                if int(step.source_op_index) != int(ps.SOURCE_OP_INDEX_NONE)
                else None
            ),
            where="WHERE_SELECT.y",
        )
        if y_tensor is None:
            raise MockPlanRuntimeError(
                f"WHERE_SELECT: cannot resolve y operand descriptor at offset {y_off}."
            )
        try:
            elem_b = int(_np_dtype_from_code(int(y_tensor.dtype), where="WHERE y").itemsize)
        except MockPlanUnsupportedError as exc:
            raise MockPlanRuntimeError(str(exc)) from exc
        row_stride_bytes = int(y_tensor.row_stride_bytes)
        if (
            int(y_tensor.span_count) <= 0
            or row_stride_bytes <= 0
            or (row_stride_bytes % elem_b) != 0
            or (row_stride_bytes // elem_b) < y_cols
        ):
            raise MockPlanRuntimeError(
                f"WHERE_SELECT: invalid y descriptor stride {row_stride_bytes}."
            )
        y_slot: int | None = None
        for sp in y_tensor.spans:
            if int(sp.byte_offset) != y_off:
                continue
            if y_slot is None:
                y_slot = int(sp.buffer_slot)
            elif y_slot != int(sp.buffer_slot):
                raise MockPlanRuntimeError(
                    "WHERE_SELECT: ambiguous y descriptor spans across slots."
                )
        if y_slot is None:
            raise MockPlanRuntimeError(
                f"WHERE_SELECT: y descriptor lacks span at offset {y_off}."
            )
        return int(y_slot), int(row_stride_bytes // elem_b)

    def _run_where_select(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        flags: int,
        in_slot: int,
        in2_slot: int,
        out_slot: int,
        in_off: int,
        in2_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
        *,
        step: ps.Step | None = None,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        out_shape = (int(layer.out_h), int(layer.out_w), int(layer.out_c))
        sflags = int(layer.reserved0) & 0xFF
        bmask = int(layer.aux_u16)
        cond_bcast = bmask & 0x3
        x_bcast = (bmask >> 2) & 0x3
        y_bcast = (bmask >> 4) & 0x3

        def _bshape(code: int) -> tuple[int, int, int]:
            if code == 1:
                return (1, 1, int(layer.out_c))
            if code == 2:
                return (int(layer.out_h), int(layer.out_w), 1)
            if code == 3:
                return (1, 1, 1)
            return out_shape

        c_sh = _bshape(cond_bcast)
        if sflags & 4:
            c_bytes = _read_rows_slot(
                buffers, in_slot, in_off,
                c_sh[0] * c_sh[1], c_sh[2] * 4, max(s1_str, c_sh[2] * 4), np.uint8,
                where="where.cond_int32",
            )
            cond_arr = c_bytes.view(np.int32).reshape(c_sh)
        else:
            cond_arr = _read_rows_slot(
                buffers, in_slot, in_off,
                c_sh[0] * c_sh[1], c_sh[2], s1_str, np.uint8,
                where="where.cond",
            ).reshape(c_sh)

        if sflags & 1:
            x_val: np.ndarray | int = int(layer.reserved1) & 0xFF
        else:
            x_sh = _bshape(x_bcast)
            x_val = _read_rows_slot(
                buffers, in2_slot, in2_off,
                x_sh[0] * x_sh[1], x_sh[2], int(layer.kernel_packed), np.uint8,
                where="where.x",
            ).reshape(x_sh)

        if sflags & 2:
            y_val: np.ndarray | int = int(layer.reserved2) & 0xFF
        else:
            y_sh = _bshape(y_bcast)
            y_off = int(layer.pads_packed)
            y_slot, y_stride = self._resolve_where_y(layer, step, y_sh)
            y_val = _read_rows_slot(
                buffers, y_slot, y_off,
                y_sh[0] * y_sh[1], y_sh[2], y_stride, np.uint8,
                where="where.y",
            ).reshape(y_sh)

        w_sub = int(layer.reserved5)
        epi_c = int(layer.epilogue_pkg_off)
        x_lut = None
        y_lut = None
        if w_sub & 1:
            x_lut = _region_slice(self.epilogue, epi_c, 256, what="where x LUT")
            epi_c += 256
        if w_sub & 2:
            y_lut = _region_slice(self.epilogue, epi_c, 256, what="where y LUT")
        out_u8 = eval_where_bytes(cond_arr, x_val, y_val, out_shape, x_lut=x_lut, y_lut=y_lut)
        _write_rows_slot(
            buffers, out_slot, out_off,
            out_u8.view(out_np_dt).reshape(-1, int(layer.out_c)), dst_str,
            where="where.out",
        )

    def _run_prelu(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_np_dt = _np_dt(layer.in_dtype)
        x_3d = _read_rows_slot(
            buffers, in_slot, in_off,
            int(layer.in_h) * int(layer.in_w), int(layer.in_c), s1_str, in_np_dt,
            where="prelu.in",
        ).reshape(int(layer.in_h), int(layer.in_w), int(layer.in_c))
        slopes_q16 = np.frombuffer(
            _region_slice(
                self.weights, layer.weight_pkg_off, int(layer.out_c) * 4,
                what="prelu slopes",
            ),
            dtype="<i4",
            count=int(layer.out_c),
        )
        rec = ChannelEpilogue.unpack(_region_slice(
            self.epilogue, layer.epilogue_pkg_off, _EPILOGUE_BYTES,
            what="prelu epilogue",
        ))
        out_q = eval_prelu_integer(
            x_3d,
            in_zp=-int(rec.effective_bias),
            slopes_q16=slopes_q16,
            pos_mult=int(rec.mult),
            pos_rshift=int(rec.rshift),
            out_zp=layer.out_zp_val,
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            out_dtype=out_np_dt,
        )
        _write_rows_slot(
            buffers, out_slot, out_off, out_q.reshape(-1, int(layer.out_c)), dst_str,
            where="prelu.out",
        )

    def _run_quant_boundary(
        self,
        buffers: Sequence[bytearray],
        layer: _OpLayer,
        in_slot: int,
        out_slot: int,
        in_off: int,
        out_off: int,
        s1_str: int,
        dst_str: int,
    ) -> None:
        # Graph boundary quantize/dequantize opcodes are metadata identity steps for 8-bit
        # internal buffers; preserve logical rows honoring descriptor strides.
        in_np_dt = _np_dt(layer.in_dtype)
        out_np_dt = _np_dt(layer.out_dtype_code)
        m_rows = int(layer.out_h) * int(layer.out_w)
        cols = int(layer.out_c)
        in_cols = int(layer.in_c)
        arr = _read_rows_slot(
            buffers, in_slot, in_off, m_rows, in_cols, s1_str, in_np_dt,
            where=f"{OpType(int(layer.op_type)).name}.in",
        )
        if int(arr.dtype.itemsize) == int(out_np_dt.itemsize) and arr.shape[1] == cols:
            raw = arr.view(np.uint8).reshape(m_rows, cols * int(arr.dtype.itemsize))
            if int(out_np_dt.itemsize) == 1:
                out_arr = raw.view(out_np_dt)
            else:
                out_arr = raw.reshape(-1).view(out_np_dt).reshape(m_rows, cols)
        else:
            cast_arr = np.asarray(arr, dtype=np.int64)
            if cols != in_cols and in_cols == 1:
                cast_arr = np.broadcast_to(cast_arr, (m_rows, cols))
            cast_arr = np.clip(cast_arr, int(layer.clamp_min), int(layer.clamp_max))
            out_arr = cast_arr.astype(out_np_dt)
        _write_rows_slot(
            buffers, out_slot, out_off, out_arr, dst_str,
            where=f"{OpType(int(layer.op_type)).name}.out",
        )


# Step Preparation & Template Validation ----------------------------------------------------------

def _validate_gemm_params(params: pp.GemmParams, *, step_idx: int) -> None:
    if int(params.version) != int(pp.GEMM_PARAMS_VERSION):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] unsupported GemmParams version {params.version}."
        )
    for field_name in ("m", "n", "k", "m_tiles", "n_tiles", "k_tiles", "tile_count"):
        val = int(getattr(params, field_name))
        if val <= 0:
            raise MockPlanRuntimeError(f"step[{step_idx}] GemmParams.{field_name}={val} must be > 0.")
    if int(params.tile_m) <= 0 or int(params.tile_n) <= 0 or int(params.tile_k) <= 0:
        raise MockPlanRuntimeError(f"step[{step_idx}] GemmParams tile dims must be > 0.")
    if int(params.simd_k) <= 0:
        raise MockPlanRuntimeError(f"step[{step_idx}] GemmParams.simd_k must be > 0.")
    if int(params.m_padded) != int(params.m_tiles) * int(params.tile_m):
        raise MockPlanRuntimeError(f"step[{step_idx}] m_padded != m_tiles * tile_m.")
    if int(params.n_padded) != int(params.n_tiles) * int(params.tile_n):
        raise MockPlanRuntimeError(f"step[{step_idx}] n_padded != n_tiles * tile_n.")
    if int(params.k_padded) != int(params.k_tiles) * int(params.tile_k):
        raise MockPlanRuntimeError(f"step[{step_idx}] k_padded != k_tiles * tile_k.")
    if int(params.tile_count) != int(params.m_tiles) * int(params.n_tiles):
        raise MockPlanRuntimeError(f"step[{step_idx}] tile_count != m_tiles * n_tiles.")
    if (
        int(params.m_padded) < int(params.m)
        or int(params.n_padded) < int(params.n)
        or int(params.k_padded) < int(params.k)
    ):
        raise MockPlanRuntimeError(f"step[{step_idx}] padded dims smaller than logical dims.")
    if int(params.epilogue_record_bytes) != _EPILOGUE_BYTES:
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] unsupported epilogue record size {params.epilogue_record_bytes}."
        )
    if int(params.epilogue_count) < int(params.n):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] epilogue_count {params.epilogue_count} < n {params.n}."
        )
    w_code = int(params.w_dtype)
    w_is_4b = w_code in (int(DType.INT4), int(DType.UINT4))
    expected_min_row_stride = ((int(params.k) + 1) // 2) if w_is_4b else int(params.k)
    if int(params.weight_row_stride_bytes) < expected_min_row_stride:
        raise MockPlanRuntimeError(
            f"step[{step_idx}] weight row stride {params.weight_row_stride_bytes} < "
            f"minimum {expected_min_row_stride} for w_dtype={w_code}."
        )
    if int(params.weight_bytes) < int(params.n) * int(params.weight_row_stride_bytes):
        raise MockPlanRuntimeError(f"step[{step_idx}] weight_bytes too small for [N, stride].")
    if (int(params.flags) & int(pp.GEMM_PARAMS_FLAG_PER_CHANNEL)) == 0:
        raise MockPlanUnsupportedError(f"step[{step_idx}] requires per-channel GEMM epilogue.")
    if (int(params.flags) & int(pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS)) == 0:
        raise MockPlanUnsupportedError(f"step[{step_idx}] requires canonical row-major weights.")


def _validate_step_templates(
    parsed: ps.ParsedPackage,
    step: ps.Step,
    idx: int,
    *,
    template_tile_count: int,
) -> None:
    if template_tile_count < 0:
        raise MockPlanRuntimeError(f"step[{idx}] negative template tile count.")
    tpl_size = int(step.template_size)
    if tpl_size != template_tile_count * _TEMPLATE_BYTES:
        raise MockPlanRuntimeError(
            f"step[{idx}] template_size {tpl_size} != template_tiles*64 "
            f"({template_tile_count * _TEMPLATE_BYTES})."
        )
    if template_tile_count == 0:
        return
    base = int(step.template_offset)
    if base < 0 or base + tpl_size > len(parsed.templates):
        raise MockPlanRuntimeError(f"step[{idx}] template range out of bounds.")
    for tile_idx in range(template_tile_count):
        off = base + tile_idx * _TEMPLATE_BYTES
        raw = parsed.templates[off:off + _TEMPLATE_BYTES]
        try:
            hwd = pp.unpack_hw_tile_desc(raw)
        except ValueError as exc:
            raise MockPlanRuntimeError(f"step[{idx}] tile[{tile_idx}] invalid HWTileDesc: {exc}") from exc
        opcode = (int(hwd.addr_space_cfg) >> ps.LP_HW_TILE_DESC_OPCODE_SHIFT) & ps.LP_HW_TILE_DESC_OPCODE_MASK
        if opcode not in (int(DescOpcode.TILE), int(DescOpcode.OP_SET_BASE)):
            raise MockPlanUnsupportedError(
                f"step[{idx}] tile[{tile_idx}] unsupported HWTileDesc opcode {opcode}."
            )
        if opcode == int(DescOpcode.TILE):
            bounds = _reloc_bounds_for_template(parsed.relocs, off)
            for rel in bounds:
                if int(rel.width) not in (32, 64):
                    raise MockPlanRuntimeError(
                        f"step[{idx}] tile[{tile_idx}] unsupported reloc width {rel.width}."
                    )


def _reloc_bounds_for_template(relocs: Sequence[ps.Reloc], template_off: int) -> tuple[ps.Reloc, ...]:
    lo = int(template_off)
    hi = lo + _TEMPLATE_BYTES
    return tuple(r for r in relocs if lo <= int(r.template_byte_offset) < hi)


def _prepare_step(
    parsed: ps.ParsedPackage,
    lcp2: _Lcp2Info,
    idx: int,
    step: ps.Step,
    op_rec: pp.OpRecord,
    *,
    copy2d_spec: dict[str, Any] | None = None,
) -> _PreparedStep:
    op_view = _OpLayer(op_rec)
    is_compute_hw = int(step.kind) == int(ps.StepKind.COMPUTE_HW)
    payload_kind = int(step.payload_kind)
    gemm_params: pp.GemmParams | None = None
    gemm_epi: tuple[pp.EpilogueRecord, ...] = ()
    use_gemm_tile_path = False

    if payload_kind == int(ps.PayloadKind.GEMM):
        if not is_compute_hw:
            raise MockPlanUnsupportedError(
                f"step[{idx}] GEMM payload requires COMPUTE_HW step kind."
            )
        p_off = int(step.payload_offset)
        payload = ps.ComputePayload.unpack(parsed.constants[p_off:p_off + _GEMM_PAYLOAD_BYTES])
        par_off = int(payload.params_offset)
        gemm_params = pp.unpack_gemm_params(parsed.constants[par_off:par_off + int(payload.params_size)])
        _validate_gemm_params(gemm_params, step_idx=idx)
        epi_len = int(gemm_params.epilogue_count) * _EPILOGUE_BYTES
        if int(gemm_params.epilogue_offset) + epi_len > len(parsed.constants):
            raise MockPlanRuntimeError(f"step[{idx}] frozen epilogue range exceeds CONSTANTS.")
        gemm_epi = pp.unpack_epilogue_records(
            parsed.constants[int(gemm_params.epilogue_offset):int(gemm_params.epilogue_offset) + epi_len],
            count=int(gemm_params.epilogue_count),
        )
        complex_flags = (
            int(LayerFlags.IM2COL_NEEDED)
            | int(LayerFlags.SPATIAL_IM2COL)
            | int(LayerFlags.TILE_BLOCKED_IN)
            | int(LayerFlags.TILE_BLOCKED_OUT)
            | int(LayerFlags.GROUP_QUANT)
            | int(LayerFlags.FUSED_LUT)
            | int(LayerFlags.IN_PLACE_ALIAS)
        )
        w_dt = int(op_view.w_dtype)
        simple_w = w_dt in (int(DType.INT8), int(DType.UINT8), int(DType.INT4), int(DType.UINT4))
        use_gemm_tile_path = (
            int(op_view.op_type) == int(OpType.GEMM)
            and simple_w
            and (int(op_view.flags) & complex_flags) == 0
            and int(step.engine_id) == int(ps.EngineId.TILE)
            and int(step.kind) == int(ps.StepKind.COMPUTE_HW)
        )

    loop = step.tile_loop
    if loop.active:
        if not is_compute_hw:
            raise MockPlanUnsupportedError(
                f"step[{idx}] non-COMPUTE_HW step has active tile_loop."
            )
        tile_count = int(loop.tile_count)
        if tile_count < 1:
            raise MockPlanRuntimeError(f"step[{idx}] tile_loop.tile_count must be >= 1.")
        pipe_depth = int(loop.pipe_depth)
        if pipe_depth < 0:
            raise MockPlanRuntimeError(f"step[{idx}] tile_loop.pipe_depth must be >= 0.")
        if loop.stages:
            stages = tuple((int(s.engine_id), int(s.lag)) for s in loop.stages)
            if not any(engine == int(ps.EngineId.TILE) and lag == 0 for engine, lag in stages):
                raise MockPlanUnsupportedError(
                    f"step[{idx}] active COMPUTE_HW tile_loop has no TILE lag-0 stage to execute."
                )
            for _engine, lag in stages:
                if lag < 0 or lag > pipe_depth:
                    raise MockPlanRuntimeError(
                        f"step[{idx}] tile_loop stage lag {lag} exceeds pipe_depth {pipe_depth}."
                    )
        else:
            if pipe_depth > 0:
                raise MockPlanRuntimeError(
                    f"step[{idx}] pipelined tile_loop requires explicit stages."
                )
            stages = ((int(ps.EngineId.TILE), 0),)
        template_tile_count = int(step.template_size) // _TEMPLATE_BYTES
        if template_tile_count != tile_count:
            raise MockPlanRuntimeError(
                f"step[{idx}] active tile_loop tile_count {tile_count} != template_size/64 "
                f"{template_tile_count}."
            )
        implicit_whole = False
        _validate_step_templates(parsed, step, idx, template_tile_count=template_tile_count)
    else:
        pipe_depth = 0
        if is_compute_hw and int(step.template_size) == 0:
            tile_count = 1
            template_tile_count = 0
            implicit_whole = True
            stages = ((int(ps.EngineId.TILE), 0),)
        elif int(step.template_size) > 0:
            if int(step.template_size) % _TEMPLATE_BYTES != 0:
                raise MockPlanRuntimeError(
                    f"step[{idx}] template_size {step.template_size} is not a multiple of 64."
                )
            tile_count = int(step.template_size) // _TEMPLATE_BYTES
            template_tile_count = tile_count
            implicit_whole = False
            stages = ((int(ps.EngineId.TILE), 0),)
            _validate_step_templates(parsed, step, idx, template_tile_count=template_tile_count)
        else:
            tile_count = 0
            template_tile_count = 0
            implicit_whole = False
            stages = ()
        if not is_compute_hw and int(step.template_size) != 0:
            raise MockPlanRuntimeError(f"step[{idx}] non-COMPUTE_HW step must not own templates.")

    if implicit_whole:
        use_gemm_tile_path = False

    input_tensor, input2_tensor, output_tensor = _select_step_tensors(parsed, step, op_view)
    return _PreparedStep(
        index=idx,
        step=step,
        op_record=op_rec,
        op_view=op_view,
        is_compute_hw=is_compute_hw,
        payload_kind=payload_kind,
        gemm_params=gemm_params,
        gemm_epilogue_records=gemm_epi,
        use_gemm_tile_path=bool(use_gemm_tile_path),
        tile_count=int(tile_count),
        template_tile_count=int(template_tile_count),
        implicit_whole_matrix=bool(implicit_whole),
        stages=stages,
        loop_pipe_depth=int(pipe_depth),
        input_tensor=input_tensor,
        input2_tensor=input2_tensor,
        output_tensor=output_tensor,
        is_copy2d_staging=bool(copy2d_spec is not None),
        copy2d_spec=copy2d_spec,
    )


def _prepare_plan(
    parsed: ps.ParsedPackage,
    *,
    hw_config: HardwareConfig | None = None,
) -> tuple[tuple[_PreparedStep, ...], _Lcp2Info, dict[str, Any]]:
    lcp2 = _validate_lcp2_package(parsed)
    adr_info = _validate_adr0026_contracts(parsed, lcp2, hw_config=hw_config)
    if not parsed.steps:
        raise MockPlanRuntimeError("Plan contains no steps to execute.")
    copy2d_specs = adr_info["copy2d_specs"]
    prepared = tuple(
        _prepare_step(
            parsed,
            lcp2,
            idx,
            step,
            lcp2.op_records[idx],
            copy2d_spec=copy2d_specs.get(idx),
        )
        for idx, step in enumerate(parsed.steps)
    )
    return prepared, lcp2, adr_info


# R1 / Simple GEMM Tile Path ----------------------------------------------------------------------

def _slice_rows_from_memory(
    buffers: Sequence[bytearray],
    slot: int,
    base_offset: int,
    rows: int,
    cols: int,
    row_stride: int,
    dtype_code: int,
    *,
    where: str,
) -> np.ndarray:
    eff_dt = np.dtype(np.int8) if int(dtype_code) == int(DType.UINT8) else np.dtype(np.int8)
    raw = _check_slot(buffers, int(slot), where=where)
    out = np.empty((int(rows), int(cols)), dtype=np.uint8)
    for r in range(int(rows)):
        start = int(base_offset) + r * int(row_stride)
        end = start + int(cols)
        if start < 0 or end > len(raw):
            raise MockPlanRuntimeError(
                f"{where}: read [{start},{end}) outside buffer_slot={slot} size {len(raw)}."
            )
        out[r, :] = np.frombuffer(raw, dtype=np.uint8, count=int(cols), offset=start)
    del eff_dt
    code = int(dtype_code)
    if code == int(DType.UINT8):
        return out.astype(np.int64) - 128
    if code == int(DType.INT8):
        return out.view(np.int8).astype(np.int64)
    raise MockPlanUnsupportedError(f"{where}: unsupported dtype code {code}.")


def _write_rows_to_memory(
    buffers: Sequence[bytearray],
    slot: int,
    base_offset: int,
    arr: np.ndarray,
    row_stride: int,
    *,
    where: str,
) -> None:
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    mem = _check_slot(buffers, int(slot), where=where)
    raw = np.ascontiguousarray(arr).view(np.uint8).reshape(rows, cols)
    for r in range(rows):
        start = int(base_offset) + r * int(row_stride)
        end = start + cols
        if start < 0 or end > len(mem):
            raise MockPlanRuntimeError(
                f"{where}: write [{start},{end}) outside buffer_slot={slot} size {len(mem)}."
            )
        mem[start:end] = raw[r].tobytes()


def _constants_weight_rows(
    constants: bytes,
    params: pp.GemmParams,
    *,
    row0: int,
    rows: int,
    where: str,
) -> np.ndarray:
    n, k = int(params.n), int(params.k)
    row0_i, rows_i = int(row0), int(rows)
    if rows_i < 0 or row0_i < 0 or row0_i + rows_i > n:
        raise MockPlanRuntimeError(
            f"{where}: weight rows [{row0_i},{row0_i + rows_i}) outside N={n}."
        )
    stride = int(params.weight_row_stride_bytes)
    base = int(params.weight_offset)
    limit = base + int(params.weight_bytes)
    code = int(params.w_dtype)
    if code in (int(DType.INT4), int(DType.UINT4)):
        row_bytes = (k + 1) // 2
        if stride < row_bytes:
            raise MockPlanRuntimeError(f"{where}: W4 weight row stride {stride} < packed bytes {row_bytes}.")
        is_uint4 = code == int(DType.UINT4)
        rows_out = np.empty((rows_i, k), dtype=np.int64)
        for r in range(rows_i):
            start = base + (row0_i + r) * stride
            end = start + row_bytes
            if start < 0 or end > limit or end > len(constants):
                raise MockPlanRuntimeError(f"{where}: W4 weight row {row0_i + r} out of bounds.")
            packed = np.frombuffer(constants, dtype=np.uint8, count=row_bytes, offset=start)
            nibs = unpack_int4_nibbles(packed, count=k, is_uint4=is_uint4)
            if is_uint4:
                rows_out[r, :] = nibs.astype(np.int64) - 8
            else:
                rows_out[r, :] = nibs.astype(np.int64)
        return rows_out
    raw = np.empty((rows_i, k), dtype=np.uint8)
    for r in range(rows_i):
        start = base + (row0_i + r) * stride
        end = start + k
        if start < 0 or end > limit or end > len(constants):
            raise MockPlanRuntimeError(f"{where}: weight row {row0_i + r} out of bounds.")
        raw[r, :] = np.frombuffer(constants, dtype=np.uint8, count=k, offset=start)
    if code == int(DType.UINT8):
        return raw.astype(np.int64) - 128
    if code == int(DType.INT8):
        return raw.view(np.int8).astype(np.int64)
    raise MockPlanUnsupportedError(f"{where}: unsupported weight dtype code {code}.")


def _requantize_tile(
    acc: np.ndarray,
    x_signed: np.ndarray,
    params: pp.GemmParams,
    epi_records: Sequence[pp.EpilogueRecord],
    *,
    asym_weight_zp: bool,
) -> np.ndarray:
    rows, cols = int(acc.shape[0]), int(acc.shape[1])
    if len(epi_records) != cols:
        raise MockPlanRuntimeError(
            f"epilogue slice has {len(epi_records)} records for tile_n={cols}."
        )
    eff_bias = np.asarray([int(r.effective_bias) for r in epi_records], dtype=np.int64)
    mult = np.asarray([int(r.mult) for r in epi_records], dtype=np.int64)
    rshift = np.asarray([int(r.rshift) for r in epi_records], dtype=np.int64)
    w_zp = np.asarray([int(r.w_zp) for r in epi_records], dtype=np.int64)
    acc_i32 = _wrap_i32(acc)
    if asym_weight_zp:
        row_sum = _wrap_i32(x_signed.sum(axis=1))
        acc_eff = _wrap_i32(acc_i32 - row_sum[:, None] * w_zp[None, :])
    else:
        acc_eff = acc_i32
    acc64 = acc_eff + eff_bias[None, :]
    prod = acc64 * mult[None, :]
    round_off = np.where(rshift[None, :] > 0, np.int64(1) << np.maximum(rshift[None, :] - 1, 0), np.int64(0))
    scaled = ((prod + round_off) >> rshift[None, :]) + int(params.out_zp)
    clamped = np.clip(scaled, int(params.clamp_min), int(params.clamp_max))
    out_dtype = _np_dtype_from_code(params.out_dtype, where="GemmParams.out_dtype")
    return clamped.astype(out_dtype)


def _execute_gemm_tile(
    parsed: ps.ParsedPackage,
    prepared: _PreparedStep,
    buffers: Sequence[bytearray],
    tile_idx: int,
) -> None:
    idx = prepared.index
    params = prepared.gemm_params
    assert params is not None
    layer = prepared.op_view
    where = f"step[{idx}] tile[{tile_idx}]"
    n_tiles = int(params.n_tiles)
    mt, nt = divmod(int(tile_idx), n_tiles)
    if mt < 0 or mt >= int(params.m_tiles) or nt < 0 or nt >= n_tiles:
        raise MockPlanRuntimeError(
            f"{where}: tile index {tile_idx} gives ({mt},{nt}) outside "
            f"m_tiles={params.m_tiles}, n_tiles={n_tiles}."
        )
    tile_m, tile_n = int(params.tile_m), int(params.tile_n)
    m_eff = min(tile_m, int(params.m) - mt * tile_m)
    n_eff = min(tile_n, int(params.n) - nt * tile_n)
    if m_eff <= 0 or n_eff <= 0:
        raise MockPlanRuntimeError(
            f"{where}: tile ({mt},{nt}) has non-positive effective shape ({m_eff},{n_eff})."
        )
    in_stride_elems = _src1_stride(layer, tile_n)
    if not (int(layer.flags) & int(LayerFlags.TILE_BLOCKED_IN)):
        desc_s1 = _tensor_descriptor_stride_elems(prepared.input_tensor, int(layer.in_dtype))
        if desc_s1 is not None:
            in_stride_elems = int(desc_s1)
    out_stride_elems = _dst_stride(layer, tile_n)
    desc_dst = _tensor_descriptor_stride_elems(prepared.output_tensor, int(layer.out_dtype_code))
    if desc_dst is not None:
        out_stride_elems = int(desc_dst)
    in_elem_b = 1
    out_elem_b = 1
    in_off = int(layer.in_arena_off) + mt * tile_m * in_stride_elems * in_elem_b
    out_off = (
        int(layer.out_arena_off)
        + mt * tile_m * out_stride_elems * out_elem_b
        + nt * tile_n * out_elem_b
    )
    x_s = _slice_rows_from_memory(
        buffers,
        int(layer.input_slot),
        in_off,
        m_eff,
        int(params.k),
        in_stride_elems * in_elem_b,
        int(params.in_dtype),
        where=f"{where}.input",
    )
    w_s = _constants_weight_rows(
        parsed.constants,
        params,
        row0=nt * tile_n,
        rows=n_eff,
        where=f"{where}.weights",
    )
    epi_slice = prepared.gemm_epilogue_records[nt * tile_n:nt * tile_n + n_eff]
    if len(epi_slice) != n_eff:
        raise MockPlanRuntimeError(f"{where}: insufficient epilogue records.")
    asym = bool(int(layer.flags) & int(LayerFlags.ASYM_WEIGHT_ZP)) or any(
        int(r.w_zp) != 0 for r in epi_slice
    )
    acc = x_s @ w_s.T
    y = _requantize_tile(acc, x_s, params, epi_slice, asym_weight_zp=asym)
    _write_rows_to_memory(
        buffers,
        int(layer.output_slot),
        out_off,
        y,
        out_stride_elems * out_elem_b,
        where=f"{where}.output",
    )


def _execute_copy2d_staging_step(
    prepared: _PreparedStep,
    buffers: Sequence[bytearray],
    patched_templates: bytes,
    bo_bases: Sequence[int],
    onchip_cap: int,
) -> dict[str, Any]:
    """Mechanically execute one relocated 64B `DMA_2D_OP / COPY_2D` ONCHIP staging descriptor."""
    spec = prepared.copy2d_spec
    assert spec is not None
    step = prepared.step
    tpl_off = int(step.template_offset)
    info = _decode_hwd_descriptor(patched_templates[tpl_off : tpl_off + _TEMPLATE_BYTES])
    if (
        int(info["opcode"]) != int(DescOpcode.TILE)
        or int(info["op_mode"]) != int(HWOpMode.DMA_2D_OP)
        or int(info["dma_submode"]) != int(DMAOpSubMode.COPY_2D)
    ):
        raise MockPlanRuntimeError(
            f"step[{prepared.index}] relocated template is not DMA_2D_OP/COPY_2D.",
            code=ps.LP_ERR_BAD_PLAN,
        )
    in_slot = int(spec["in_slot"])
    out_slot = int(spec["out_slot"])
    in_base = int(info["in_base"]) - int(bo_bases[in_slot])
    out_base = int(info["out_base"]) - int(bo_bases[out_slot])
    rows = int(info["stream_rows"])
    row_bytes = int(info["k_len"])
    in_stride = int(info["in_row_stride"])
    out_stride = int(info["out_row_stride"])
    total_bytes = rows * row_bytes
    if in_stride != row_bytes or out_stride != row_bytes or rows <= 0 or row_bytes <= 0:
        raise MockPlanRuntimeError(
            f"step[{prepared.index}] COPY_2D descriptor is not contiguous row-major.",
            code=ps.LP_ERR_BAD_PLAN,
        )
    in_oc = int(info["in_space"]) == int(AddrSpaceID.ONCHIP)
    out_oc = int(info["out_space"]) == int(AddrSpaceID.ONCHIP)
    if in_oc:
        if in_slot != _SLOT_ARENA or onchip_cap <= 0 or in_base < 0 or in_base + total_bytes > onchip_cap:
            raise MockPlanRuntimeError(
                f"step[{prepared.index}] COPY_2D ONCHIP read [{in_base},{in_base + total_bytes}) "
                f"exceeds onchip_arena_bytes={onchip_cap}.",
                code=ps.LP_ERR_ARENA_TOO_SMALL,
            )
    if out_oc:
        if out_slot != _SLOT_ARENA or onchip_cap <= 0 or out_base < 0 or out_base + total_bytes > onchip_cap:
            raise MockPlanRuntimeError(
                f"step[{prepared.index}] COPY_2D ONCHIP write [{out_base},{out_base + total_bytes}) "
                f"exceeds onchip_arena_bytes={onchip_cap}.",
                code=ps.LP_ERR_ARENA_TOO_SMALL,
            )
    payload = _read_blob_slot(buffers, in_slot, in_base, total_bytes, where=f"step[{prepared.index}].copy2d.in")
    _write_blob_slot(buffers, out_slot, out_base, payload, where=f"step[{prepared.index}].copy2d.out")
    return {
        "copy2d_descriptors_executed": 1,
        "copy2d_direction": str(spec["direction"]),
        "copy2d_in_space": int(info["in_space"]),
        "copy2d_out_space": int(info["out_space"]),
        "copy2d_rows": int(rows),
        "copy2d_row_bytes": int(row_bytes),
        "copy2d_bytes": int(total_bytes),
    }


def _execute_step(
    parsed: ps.ParsedPackage,
    prepared: _PreparedStep,
    executor: _OpRecordExecutor,
    buffers: Sequence[bytearray],
    patched_templates: bytes,
    bo_bases: Sequence[int],
    *,
    onchip_cap: int = 0,
) -> dict[str, Any]:
    idx = prepared.index
    if prepared.is_compute_hw and prepared.tile_count > 0:
        events = tile_stage_events(tile_count=prepared.tile_count, stages=prepared.stages)
    else:
        events = ()
    tile_executions = 0
    non_tile_events = 0
    executed_tiles: list[int] = []
    layer_executions = 0
    copy2d_meta: dict[str, Any] = {"copy2d_descriptors_executed": 0}
    if prepared.is_copy2d_staging:
        copy2d_meta = _execute_copy2d_staging_step(
            prepared, buffers, patched_templates, bo_bases, onchip_cap
        )
        layer_executions = 1
        for _cycle, _stage_idx, engine_id, target_tile in events:
            if int(engine_id) != int(ps.EngineId.TILE):
                non_tile_events += 1
                continue
            tile_executions += 1
            executed_tiles.append(int(target_tile))
        math_mode = "copy2d_staging_template"
    elif prepared.use_gemm_tile_path and not prepared.implicit_whole_matrix:
        for _cycle, _stage_idx, engine_id, target_tile in events:
            if int(engine_id) != int(ps.EngineId.TILE):
                non_tile_events += 1
                continue
            _execute_gemm_tile(parsed, prepared, buffers, target_tile)
            tile_executions += 1
            executed_tiles.append(int(target_tile))
        math_mode = "gemm_tile_templates_with_gemmpayload"
    else:
        executor.run_layer(
            buffers,
            prepared.op_view,
            input_tensor=prepared.input_tensor,
            input2_tensor=prepared.input2_tensor,
            output_tensor=prepared.output_tensor,
            step=prepared.step,
        )
        layer_executions = 1
        for _cycle, _stage_idx, engine_id, target_tile in events:
            if int(engine_id) != int(ps.EngineId.TILE):
                non_tile_events += 1
                continue
            tile_executions += 1
            executed_tiles.append(int(target_tile))
        math_mode = "oprecord_layer"
    step = prepared.step
    try:
        op_name = OpType(int(prepared.op_record.op_type)).name
    except ValueError:
        op_name = str(int(prepared.op_record.op_type))
    res_dict: dict[str, Any] = {
        "step_index": int(idx),
        "op_type": op_name,
        "step_kind": int(step.kind),
        "engine_id": int(step.engine_id),
        "payload_kind": int(prepared.payload_kind),
        "math_execution_mode": math_mode,
        "layer_executions": int(layer_executions),
        "tile_count": int(prepared.tile_count),
        "pipe_depth": int(prepared.loop_pipe_depth),
        "stages": [[int(e), int(l)] for e, l in prepared.stages],
        "implicit_whole_matrix": bool(prepared.implicit_whole_matrix),
        "stage_events": int(len(events)),
        "tile_executions": int(tile_executions),
        "non_tile_stage_events": int(non_tile_events),
        "executed_tile_indices": executed_tiles,
        "unique_tiles_executed": int(len(set(executed_tiles))),
    }
    res_dict.update(copy2d_meta)
    return res_dict


# Buffer Setup & Input/Output Binding -------------------------------------------------------------

def _populate_constant_backed_buffers(
    parsed: ps.ParsedPackage,
    lcp2: _Lcp2Info,
    buffers: Sequence[bytearray],
) -> None:
    if not parsed.constants:
        return
    regions = lcp2.regions
    targets = (
        (1, regions["weights"], "weights"),
        (2, regions["epilogue"], "epilogue"),
        (3, bytes(parsed.constants), "constants"),
    )
    for slot, data, role in targets:
        if slot >= len(buffers):
            continue
        buf = buffers[slot]
        if len(buf) < len(data):
            raise MockPlanRuntimeError(
                f"buffer_slot={slot} ({role}) size {len(buf)} < constants region {len(data)}."
            )
        if data:
            buf[:len(data)] = data


def _io_binding_slot_for_tensor(
    parsed: ps.ParsedPackage,
    tensor_idx: int,
    *,
    role: str,
) -> int:
    tensor = parsed.tensors[int(tensor_idx)]
    if not tensor.spans:
        if role == "input":
            return 0
        if role == "output":
            return 5
        raise MockPlanRuntimeError(f"tensor {tensor_idx} has no memory spans.")
    return int(tensor.spans[0].buffer_slot)


def _bind_inputs(
    parsed: ps.ParsedPackage,
    lcp2: _Lcp2Info,
    buffers: Sequence[bytearray],
    inputs: Any,
) -> None:
    input_indices = plan_input_tensor_indices(parsed)
    if not input_indices:
        raise MockPlanRuntimeError("Plan has no tensors backed by BufferOwner.INPUT.")
    in_bindings = tuple(
        rec for rec in lcp2.io_records
        if int(rec.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
    )
    if len(in_bindings) != len(input_indices):
        raise MockPlanRuntimeError(
            f"Plan has {len(input_indices)} input tensor(s) but {len(in_bindings)} input IO record(s)."
        )
    idx_to_binding = {int(t_idx): binding for t_idx, binding in zip(input_indices, in_bindings)}

    mapping: dict[int, Any] = {}
    if isinstance(inputs, Mapping):
        name_to_idx: dict[str, int] = {}
        for idx in input_indices:
            t = parsed.tensors[idx]
            if int(t.name_ref) != int(ps.NAME_REF_NONE) and int(t.name_ref) < len(parsed.names):
                name_to_idx[parsed.names[int(t.name_ref)]] = idx
            b_name = str(idx_to_binding[int(idx)].name)
            if b_name and b_name not in name_to_idx:
                name_to_idx[b_name] = idx
        for key, val in inputs.items():
            if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                idx = int(key)
                if idx not in input_indices:
                    raise MockPlanRuntimeError(
                        f"inputs key tensor index {idx} is not an input tensor {input_indices}."
                    )
            elif isinstance(key, str):
                if key in name_to_idx:
                    idx = name_to_idx[key]
                else:
                    raise MockPlanRuntimeError(
                        f"inputs name {key!r} not found among input tensor names {sorted(name_to_idx)}."
                    )
            else:
                raise MockPlanRuntimeError(f"Unsupported inputs key {key!r}.")
            if idx in mapping:
                raise MockPlanRuntimeError(
                    f"Duplicate input binding provided for input tensor {idx} (key {key!r})."
                )
            mapping[idx] = val
    elif isinstance(inputs, (list, tuple)) and len(input_indices) > 1 and not all(
        isinstance(v, (int, float, np.integer, np.floating)) for v in inputs
    ):
        if len(inputs) != len(input_indices):
            raise MockPlanRuntimeError(
                f"inputs sequence length {len(inputs)} != input tensor count {len(input_indices)}."
            )
        mapping = dict(zip(input_indices, inputs))
    else:
        if len(input_indices) != 1:
            raise MockPlanRuntimeError(
                f"Plan has {len(input_indices)} input tensors {input_indices}; "
                "provide a dict or ordered list."
            )
        mapping = {int(input_indices[0]): inputs}

    missing = [idx for idx in input_indices if idx not in mapping]
    if missing:
        raise MockPlanRuntimeError(f"Missing values for input tensor(s) {missing}.")

    for idx, val in mapping.items():
        binding = idx_to_binding[int(idx)]
        slot = _io_binding_slot_for_tensor(parsed, int(idx), role="input")
        is_state_in = int(binding.direction) == int(IO_DIR_STATE_INOUT)
        if isinstance(val, (bytes, bytearray, memoryview)):
            raw = bytes(val)
        else:
            arr = np.asarray(val)
            if is_state_in:
                expected_np_dt = _np_dtype_from_code(int(binding.dtype), where=f"state input {idx}")
                if arr.dtype != expected_np_dt:
                    raise MockPlanRuntimeError(
                        f"STATE_INOUT input tensor {idx} dtype mismatch: "
                        f"expected {expected_np_dt}, got {arr.dtype}."
                    )
                ndim_s = max(1, min(4, int(binding.ndim)))
                expected_shape = (
                    int(binding.shape0),
                    int(binding.shape1),
                    int(binding.shape2),
                    int(binding.shape3),
                )[:ndim_s]
                expected_elems = int(np.prod(expected_shape))
                t_in = parsed.tensors[int(idx)]
                allowed_shapes = {
                    expected_shape,
                    (expected_elems,),
                    (int(t_in.valid_m), int(t_in.valid_n)),
                    (int(t_in.valid_m), 1, int(t_in.valid_n)),
                    (1, int(t_in.valid_m), int(t_in.valid_n)),
                }
                if tuple(arr.shape) not in allowed_shapes:
                    raise MockPlanRuntimeError(
                        f"STATE_INOUT input tensor {idx} shape mismatch: "
                        f"expected {expected_shape}, got {tuple(arr.shape)}."
                    )
            raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1).tobytes()
        logical = int(binding.byte_size)
        prepack = io_binding_requires_prepack(binding)
        storage_bytes = int(io_binding_storage_bytes(binding)) if prepack else logical
        if prepack and len(raw) == logical:
            payload = prepack_io_bytes(binding, raw)
        elif prepack and len(raw) == storage_bytes:
            payload = raw
        else:
            if len(raw) != logical:
                raise MockPlanRuntimeError(
                    f"input tensor {idx} byte length {len(raw)} != expected logical {logical}."
                )
            payload = raw
        _write_blob_slot(
            buffers, slot, int(binding.arena_offset), payload,
            where=f"input tensor {idx}",
        )


def _read_flat_tensor(
    parsed: ps.ParsedPackage,
    buffers: Sequence[bytearray],
    tensor_idx: int,
) -> np.ndarray:
    tensor = parsed.tensors[int(tensor_idx)]
    if len(tensor.spans) != 1:
        raise MockPlanUnsupportedError(
            f"output tensor {tensor_idx} must have exactly one memory span."
        )
    if int(tensor.layout_kind) not in (
        int(ps.LayoutKind.RAW),
        int(ps.LayoutKind.PADDED_ROW),
    ):
        raise MockPlanUnsupportedError(
            f"output tensor {tensor_idx} layout_kind {tensor.layout_kind} unsupported "
            "(external outputs must be HOST_VISIBLE RAW or PADDED_ROW).",
            code=ps.LP_ERR_BAD_PLAN,
        )
    span = tensor.spans[0]
    slot = int(span.buffer_slot)
    if slot < 0 or slot >= len(buffers):
        raise MockPlanRuntimeError(f"output tensor {tensor_idx} span slot out of range.")
    np_dt = _np_dtype_from_code(tensor.dtype, where=f"output tensor {tensor_idx}")
    rows = int(tensor.valid_m)
    cols = int(tensor.valid_n)
    if rows <= 0 or cols <= 0:
        raise MockPlanRuntimeError(
            f"output tensor {tensor_idx} has invalid valid shape ({rows},{cols})."
        )
    row_stride = int(tensor.row_stride_bytes)
    mem = buffers[slot]
    elem_b = int(np.dtype(np_dt).itemsize)
    out = np.empty((rows, cols), dtype=np_dt)
    for r in range(rows):
        start = int(span.byte_offset) + r * row_stride
        end = start + cols * elem_b
        if start < 0 or end > len(mem):
            raise MockPlanRuntimeError(
                f"output tensor {tensor_idx} row {r} exceeds buffer_slot={slot}."
            )
        out[r, :] = np.frombuffer(mem, dtype=np_dt, count=cols, offset=start)
    return out.reshape(-1).copy()


# Main Execution Entry Points ---------------------------------------------------------------------

def _compute_overlap_potential_ratio(parsed: ps.ParsedPackage) -> float:
    n = len(parsed.steps)
    total_pairs = n * (n - 1) // 2
    if total_pairs <= 0:
        return 0.0
    closure = ps.effective_dependency_closure(parsed.steps)
    overlappable = sum(
        1 for j in range(n) for i in range(j) if i not in closure[j]
    )
    return float(overlappable) / float(total_pairs)


def _scrub_buffers(buffers: Sequence[bytearray]) -> None:
    for buf in buffers:
        if len(buf) > 0:
            buf[:] = bytes(len(buf))


def _execute_prepared_plan(
    parsed: ps.ParsedPackage,
    prepared: Sequence[_PreparedStep],
    lcp2: _Lcp2Info,
    adr_info: Mapping[str, Any],
    inputs: Any,
    *,
    hw_config: HardwareConfig | None = None,
    bo_bases: Mapping[int, int] | Sequence[int] | None = None,
    force_serial: bool = False,
    dispatch_mode: str = "waves",
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
    runtime_owner: "MockPlanRuntime | None" = None,
) -> MockPlanResult:
    onchip_cap = int(adr_info["onchip_cap"])
    slot4_is_onchip = bool(adr_info["slot4_is_onchip"])
    has_slot6_ddr = bool(adr_info["has_slot6_ddr_sibling"])
    patched_templates, bases = relocate_templates(parsed, bo_bases)
    buffers: list[bytearray] = []
    for buf in parsed.buffers:
        if slot4_is_onchip and int(buf.slot) == _SLOT_ARENA:
            if int(buf.size) > onchip_cap:
                raise MockPlanRuntimeError(
                    f"ONCHIP buffer slot 4 size {int(buf.size)} exceeds onchip_arena_bytes={onchip_cap}.",
                    code=ps.LP_ERR_ARENA_TOO_SMALL,
                )
            buffers.append(bytearray(int(onchip_cap)))
        else:
            buffers.append(bytearray(int(buf.size)))

    _populate_constant_backed_buffers(parsed, lcp2, buffers)
    if inputs is None:
        raise MockPlanRuntimeError("inputs are required to execute a plan.")
    _bind_inputs(parsed, lcp2, buffers, inputs)

    deps, waves, order = compute_dispatch_waves(
        parsed,
        force_serial=force_serial,
        dispatch_mode=dispatch_mode,
    )
    effective_mode = "serial" if force_serial else str(dispatch_mode).strip().lower()
    executor = _OpRecordExecutor(parsed, lcp2, hw_config)
    completed: set[int] = set()
    step_stats: list[dict[str, Any]] = []

    if runtime_owner is not None:
        runtime_owner._begin_run(len(buffers), order)

    try:
        for wave in waves:
            for step_idx in wave:
                for dep in deps[step_idx]:
                    if int(dep) not in completed:
                        raise MockPlanRuntimeError(
                            f"internal dispatch error: step[{step_idx}] dependency {dep} not complete."
                        )
                if runtime_owner is not None:
                    runtime_owner._before_step(int(step_idx))
                stats = _execute_step(
                    parsed,
                    prepared[step_idx],
                    executor,
                    buffers,
                    patched_templates,
                    bases,
                    onchip_cap=onchip_cap,
                )
                step_stats.append(stats)
                completed.add(int(step_idx))
                if runtime_owner is not None:
                    runtime_owner._after_step(int(step_idx))
        if len(completed) != len(parsed.steps):
            raise MockPlanRuntimeError("Not all plan steps were executed.")

        output_indices = plan_output_tensor_indices(parsed)
        if not output_indices:
            raise MockPlanRuntimeError("Plan has no tensors backed by BufferOwner.OUTPUT.")
        out_arrays = tuple(_read_flat_tensor(parsed, buffers, idx) for idx in output_indices)
        output_by_tensor = {int(idx): arr for idx, arr in zip(output_indices, out_arrays)}
    except Exception as exc:
        _scrub_buffers(buffers)
        if runtime_owner is not None:
            onchip_len = len(buffers[_SLOT_ARENA]) if (slot4_is_onchip and len(buffers) > _SLOT_ARENA) else 0
            runtime_owner._abort_run(exc, onchip_len=onchip_len)
        raise

    if runtime_owner is not None:
        oc_snapshot = (
            bytearray(buffers[_SLOT_ARENA])
            if (slot4_is_onchip and len(buffers) > _SLOT_ARENA)
            else bytearray()
        )
        runtime_owner._finish_run(oc_snapshot)

    copy2d_exec_count = int(sum(int(s.get("copy2d_descriptors_executed", 0)) for s in step_stats))
    copy2d_steps = [
        int(s["step_index"]) for s in step_stats
        if int(s.get("copy2d_descriptors_executed", 0)) > 0
    ]
    overlap_potential_ratio = _compute_overlap_potential_ratio(parsed)
    metadata: dict[str, Any] = {
        "step_count": len(parsed.steps),
        "tensor_count": len(parsed.tensors),
        "buffer_count": len(parsed.buffers),
        "template_count": int(len(parsed.templates) // _TEMPLATE_BYTES),
        "template_bytes": len(parsed.templates),
        "reloc_count": len(parsed.relocs),
        "plan_bytes": int(parsed.header.total_size),
        "op_record_count": len(lcp2.op_records),
        "io_record_count": len(lcp2.io_records),
        "io_records": [rec.to_dict() for rec in lcp2.io_records],
        "state_inout": lcp2.state_inout,
        "constants_header": lcp2.header.to_dict(),
        "input_tensor_indices": [int(i) for i in plan_input_tensor_indices(parsed)],
        "output_tensor_indices": [int(i) for i in output_indices],
        "bo_bases": [int(b) for b in bases],
        "relocated_templates_sha256": hashlib.sha256(patched_templates).hexdigest(),
        "dispatch_mode": effective_mode,
        "force_serial": bool(force_serial),
        "step_dependencies": [[int(d) for d in ds] for ds in deps],
        "dispatch_waves": [[int(i) for i in w] for w in waves],
        "dispatch_order": [int(i) for i in order],
        "overlap_potential_ratio": float(overlap_potential_ratio),
        "overlap_ratio": float(overlap_potential_ratio),  # backward-compatible alias
        "step_stats": step_stats,
        "tile_executions": int(sum(s["tile_executions"] for s in step_stats)),
        "stage_events": int(sum(s["stage_events"] for s in step_stats)),
        "tile_count_total": int(sum(s["tile_count"] for s in step_stats)),
        "total_onchip_bytes": int(parsed.plan_header.total_onchip_bytes),
        "onchip_capacity_bytes": int(onchip_cap),
        "slot4_is_onchip": bool(slot4_is_onchip),
        "has_slot6_ddr_sibling": bool(has_slot6_ddr),
        "copy2d_descriptors_executed": int(copy2d_exec_count),
        "copy2d_staging_steps": copy2d_steps,
        "tile_blocked_in_steps": [int(x) for x in adr_info.get("tile_blocked_in_steps", ())],
        "tile_blocked_out_steps": [int(x) for x in adr_info.get("tile_blocked_out_steps", ())],
        "required_features": int(parsed.required_features),
        "hw_geometry_hash": f"0x{int(parsed.hw_geometry.hash):016X}",
        "allow_pipelined": bool(allow_pipelined or ((int(abi_capabilities) & int(ps.PLAN_CAP_PIPELINED_TILE_LOOP)) != 0)),
        "mock_only": True,
        "hardware_overlap_measured": False,
        "hardware_pipelining_measured": False,
        "dispatch_semantics": "deterministic_mock_wave_replay_not_hardware_overlap",
        "tile_loop_semantics": "deterministic_mock_stage_replay_not_hardware_pipelining",
        "execution_semantics": "v6_lcp2_oprecord_gemmpayload_mock_replay_not_hardware",
    }
    return MockPlanResult(
        parsed=parsed,
        outputs=out_arrays,
        output=out_arrays[0],
        output_by_tensor_index=output_by_tensor,
        buffers=tuple(buffers),
        patched_templates=patched_templates,
        bo_bases=bases,
        dispatch_mode=effective_mode,
        force_serial=bool(force_serial),
        dependencies=deps,
        dispatch_waves=waves,
        dispatch_order=order,
        step_stats=tuple(step_stats),
        metadata=metadata,
    )


def run_mock_plan(
    package: Any,
    inputs: Any = None,
    *,
    hw_config: HardwareConfig | None = None,
    hw_geometry: Any = None,
    feature_mask: int | None = None,
    bo_bases: Mapping[int, int] | Sequence[int] | None = None,
    force_serial: bool = False,
    dispatch_mode: str = "waves",
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> MockPlanResult:
    """Execute a v6 package mechanically and return a `MockPlanResult`."""
    parsed = load_v6_package(
        package,
        hw_config=hw_config,
        hw_geometry=hw_geometry,
        feature_mask=feature_mask,
        allow_pipelined=allow_pipelined,
        abi_capabilities=abi_capabilities,
    )
    prepared, lcp2, adr_info = _prepare_plan(parsed, hw_config=hw_config)
    return _execute_prepared_plan(
        parsed,
        prepared,
        lcp2,
        adr_info,
        inputs,
        hw_config=hw_config,
        bo_bases=bo_bases,
        force_serial=force_serial,
        dispatch_mode=dispatch_mode,
        allow_pipelined=allow_pipelined,
        abi_capabilities=abi_capabilities,
    )


def execute_mock_plan(package: Any, inputs: Any = None, **kwargs: Any) -> np.ndarray:
    """Convenience wrapper returning the flattened primary output array."""
    return run_mock_plan(package, inputs, **kwargs).output


execute_v6_package = execute_mock_plan
execute_v6_mockplan = execute_mock_plan
run_mockplan = run_mock_plan
load_and_validate_package = load_v6_package


def run_mockplan_tier(
    pkg_bytes: bytes,
    q_in: np.ndarray,
    hw_config: HardwareConfig,
    *,
    max_k_chunk: int = 0,
    bo_bases: Mapping[int, int] | Sequence[int] | None = None,
    force_serial: bool = False,
    dispatch_mode: str = "waves",
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Harness tier entry point mirroring `run_golden_emulator` signature semantics."""
    del max_k_chunk
    result = run_mock_plan(
        bytes(pkg_bytes),
        q_in,
        hw_config=hw_config,
        bo_bases=bo_bases,
        force_serial=force_serial,
        dispatch_mode=dispatch_mode,
        allow_pipelined=allow_pipelined,
        abi_capabilities=abi_capabilities,
    )
    meta = dict(result.metadata)
    meta["plan_bytes"] = int(len(pkg_bytes))
    meta["checked_bytes"] = int(result.output.nbytes)
    return result.output, meta


class MockPlanRuntime:
    """Reusable runtime object bound to one validated v6 package."""

    def __init__(
        self,
        package: Any,
        *,
        hw_config: HardwareConfig | None = None,
        hw_geometry: Any = None,
        feature_mask: int | None = None,
        allow_pipelined: bool = False,
        abi_capabilities: int = 0,
    ) -> None:
        self.package = package
        self.allow_pipelined = bool(allow_pipelined)
        self.abi_capabilities = int(abi_capabilities)
        self.hw_config = hw_config
        self.parsed = load_v6_package(
            package,
            hw_config=hw_config,
            hw_geometry=hw_geometry,
            feature_mask=feature_mask,
            allow_pipelined=allow_pipelined,
            abi_capabilities=abi_capabilities,
        )
        self._prepared, self._lcp2, self._adr_info = _prepare_plan(
            self.parsed, hw_config=hw_config
        )
        self._in_flight: bool = False
        self._active_slots: set[int] = set()
        self._pending_commands: list[int] = []
        self._last_onchip_buffer: bytearray = bytearray()
        self._aborted: bool = False
        self._last_error_code: int = int(ps.LP_ERR_OK)
        self._last_error_message: str = ""
        self._fault_hook: dict[str, Any] | None = None
        self._reset_count: int = 0

    @property
    def in_flight(self) -> bool:
        return bool(self._in_flight)

    @property
    def active_slots(self) -> tuple[int, ...]:
        return tuple(sorted(self._active_slots))

    @property
    def pending_commands(self) -> tuple[int, ...]:
        return tuple(self._pending_commands)

    @property
    def last_onchip_buffer(self) -> bytes:
        return bytes(self._last_onchip_buffer)

    @property
    def aborted(self) -> bool:
        return bool(self._aborted)

    @property
    def last_error_code(self) -> int:
        return int(self._last_error_code)

    @property
    def last_error_message(self) -> str:
        return str(self._last_error_message)

    @property
    def reset_count(self) -> int:
        return int(self._reset_count)

    def inject_fault(self, kind: str = "abort", *, at_step: int = 0) -> None:
        """Arm a one-shot abort/error/timeout fault at `at_step` for recovery testing."""
        norm = str(kind).strip().lower()
        if norm not in ("abort", "error", "timeout"):
            raise ValueError(f"Unsupported fault kind {kind!r}; expected 'abort', 'error', or 'timeout'.")
        self._fault_hook = {"kind": norm, "at_step": int(at_step)}

    def soft_reset(self) -> None:
        """Drain command queue, release pinned slots, scrub ONCHIP state, and clear fault status."""
        if len(self._last_onchip_buffer) > 0:
            self._last_onchip_buffer[:] = bytes(len(self._last_onchip_buffer))
        self._last_onchip_buffer = bytearray()
        self._active_slots.clear()
        self._pending_commands.clear()
        self._in_flight = False
        self._aborted = False
        self._last_error_code = int(ps.LP_ERR_OK)
        self._last_error_message = ""
        self._fault_hook = None
        self._reset_count += 1

    reset = soft_reset

    def _begin_run(self, buffer_count: int, order: Sequence[int]) -> None:
        if self._in_flight:
            raise MockPlanRuntimeError(
                "MockPlanRuntime is already executing a job (re-entrant run rejected).",
                code=pg.LITENPU_ERR_BUSY,
            )
        self._in_flight = True
        self._aborted = False
        self._last_error_code = int(ps.LP_ERR_OK)
        self._last_error_message = ""
        self._active_slots = set(range(int(buffer_count)))
        self._pending_commands = [int(s) for s in order]

    def _before_step(self, step_idx: int) -> None:
        hook = self._fault_hook
        if hook is None or int(hook["at_step"]) != int(step_idx):
            return
        kind = str(hook["kind"])
        self._fault_hook = None
        if kind == "timeout":
            raise MockPlanExecutionFault(
                kind,
                f"Injected execution timeout at step {step_idx}",
                code=pg.LITENPU_ERR_HAL_TIMEOUT,
                step_index=int(step_idx),
            )
        if kind == "error":
            raise MockPlanExecutionFault(
                kind,
                f"Injected execution DMA error at step {step_idx}",
                code=pg.LITENPU_ERR_HAL_DMA,
                step_index=int(step_idx),
            )
        raise MockPlanExecutionFault(
            kind,
            f"Injected execution abort at step {step_idx}",
            code=pg.LITENPU_ERR_CORE_RESET,
            step_index=int(step_idx),
        )

    def _after_step(self, step_idx: int) -> None:
        if step_idx in self._pending_commands:
            self._pending_commands.remove(step_idx)

    def _abort_run(self, exc: Exception, *, onchip_len: int) -> None:
        self._active_slots.clear()
        self._pending_commands.clear()
        self._in_flight = False
        self._last_onchip_buffer = bytearray(int(onchip_len))
        self._aborted = True
        code = getattr(exc, "code", None)
        self._last_error_code = int(code) if code is not None else int(pg.LITENPU_ERR_CORE_RESET)
        self._last_error_message = str(exc)
        self._fault_hook = None

    def _finish_run(self, onchip_snapshot: bytearray) -> None:
        self._active_slots.clear()
        self._pending_commands.clear()
        self._in_flight = False
        self._last_onchip_buffer = onchip_snapshot
        self._aborted = False
        self._last_error_code = int(ps.LP_ERR_OK)
        self._last_error_message = ""

    @classmethod
    def from_package(cls, package: Any, **kwargs: Any) -> "MockPlanRuntime":
        return cls(package, **kwargs)

    def relocate(
        self,
        bo_bases: Mapping[int, int] | Sequence[int] | None = None,
    ) -> tuple[bytes, tuple[int, ...]]:
        return relocate_templates(self.parsed, bo_bases)

    def dispatch(
        self,
        *,
        force_serial: bool = False,
        dispatch_mode: str = "waves",
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[int, ...]]:
        return compute_dispatch_waves(
            self.parsed,
            force_serial=force_serial,
            dispatch_mode=dispatch_mode,
        )

    def run(
        self,
        inputs: Any,
        *,
        bo_bases: Mapping[int, int] | Sequence[int] | None = None,
        force_serial: bool = False,
        dispatch_mode: str = "waves",
    ) -> MockPlanResult:
        return _execute_prepared_plan(
            self.parsed,
            self._prepared,
            self._lcp2,
            self._adr_info,
            inputs,
            hw_config=self.hw_config,
            bo_bases=bo_bases,
            force_serial=force_serial,
            dispatch_mode=dispatch_mode,
            allow_pipelined=self.allow_pipelined,
            abi_capabilities=self.abi_capabilities,
            runtime_owner=self,
        )

    def execute(
        self,
        inputs: Any,
        *,
        bo_bases: Mapping[int, int] | Sequence[int] | None = None,
        force_serial: bool = False,
        dispatch_mode: str = "waves",
    ) -> np.ndarray:
        return self.run(
            inputs,
            bo_bases=bo_bases,
            force_serial=force_serial,
            dispatch_mode=dispatch_mode,
        ).output

    def run_package(
        self,
        inputs: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        return self.execute(inputs, **kwargs)


# Synthetic Multi-Step GEMM Plan Helper (v6 LCP2 / OpRecord / IO records) -------------------------

def _coerce_epilogue_records(value: Any, n: int) -> tuple[pp.EpilogueRecord, ...]:
    seq = tuple(value)
    if len(seq) != n:
        raise ValueError(f"epilogue record count {len(seq)} != n={n}.")
    out: list[pp.EpilogueRecord] = []
    for rec in seq:
        if isinstance(rec, pp.EpilogueRecord):
            out.append(rec)
        elif isinstance(rec, Mapping):
            out.append(pp.EpilogueRecord(**dict(rec)))
        else:
            raise TypeError(f"Unsupported epilogue record {rec!r}.")
    return tuple(out)


def _pack_w8_weights_tiles(weights: np.ndarray, tile_n: int, tile_k: int, simd_k: int) -> tuple[bytes, int, int]:
    w_view = np.asarray(weights).view(np.int8)
    n_orig, k_orig = int(w_view.shape[0]), int(w_view.shape[1])
    n_padded = align_up(n_orig, tile_n)
    k_padded = align_up(k_orig, tile_k)
    w_pad = np.zeros((n_padded, k_padded), dtype=np.int8)
    w_pad[:n_orig, :k_orig] = w_view
    packed = np.ascontiguousarray(
        w_pad.reshape(n_padded // tile_n, tile_n, k_padded // simd_k, simd_k).transpose(0, 2, 1, 3)
    )
    return packed.tobytes(), n_padded, k_padded


def _pack_tile_clamp_byte(value: int, out_dtype: int) -> int:
    val = int(value)
    if int(out_dtype) == int(DType.UINT8):
        return max(0, min(255, val)) & 0xFF
    return max(-128, min(127, val)) & 0xFF


def _pack_tile_quant_cfg(params: pp.GemmParams) -> int:
    return (
        (int(params.out_zp) & 0xFF)
        | ((_pack_tile_clamp_byte(int(params.clamp_min), int(params.out_dtype)) & 0xFF) << 8)
        | ((_pack_tile_clamp_byte(int(params.clamp_max), int(params.out_dtype)) & 0xFF) << 16)
    )


def _pack_tile_flags(params: pp.GemmParams, m_eff: int, *, asym_w_zp: bool) -> int:
    return (
        (1 << 0)
        | (1 << 1)
        | (1 << 2)
        | ((int(HWOpMode.GEMM) & 0x1F) << 3)
        | ((int(params.in_dtype) & 0xF) << 8)
        | ((int(params.w_dtype) & 0xF) << 12)
        | ((int(m_eff) & 0xFF) << 16)
        | ((int(params.out_dtype) & 0xF) << 24)
        | ((1 if asym_w_zp else 0) << 29)
    )


def _pack_tile_addr_space_cfg(in_slot: int, weight_slot: int, epi_slot: int, out_slot: int) -> int:
    return int(pp.pack_addr_space_word(
        in_space=int(BUFFER_SPACE_IDS[in_slot]),
        weight_space=int(BUFFER_SPACE_IDS[weight_slot]),
        epi_space=int(BUFFER_SPACE_IDS[epi_slot]),
        out_space=int(BUFFER_SPACE_IDS[out_slot]),
        in2_space=int(AddrSpaceID.RAW),
        lut_space=int(AddrSpaceID.RAW),
        irq_fence=False,
        op_space_id=0,
        desc_opcode=int(DescOpcode.TILE),
    ))


def build_synthetic_gemm_package(
    *,
    num_steps: int = 1,
    m: int = 2,
    n: int = 8,
    k: int = 8,
    tile_m: int = 16,
    tile_n: int = 16,
    tile_k: int = 16,
    simd_k: int = 8,
    in_dtype: DType = DType.INT8,
    w_dtype: DType = DType.INT8,
    out_dtype: DType = DType.INT8,
    weights: Sequence[np.ndarray] | None = None,
    epilogues: Sequence[Sequence[pp.EpilogueRecord | Mapping[str, Any]]] | None = None,
    input_data: np.ndarray | None = None,
    act_types: Sequence[int] | None = None,
    asym_w_zp: bool = False,
    pipe_depth: int = 0,
    stage_specs: Sequence[tuple[int, int]] | None = None,
    independent: bool = False,
    hw_geometry: ps.HwGeometry | None = None,
    required_features: int = 0,
    seed: int = 2026,
) -> SyntheticGemmPackage:
    """Build a deterministic valid synthetic v6 LCP2 GEMM plan for schedule/tile tests."""
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1.")
    for label, val in (
        ("m", m), ("n", n), ("k", k), ("tile_m", tile_m), ("tile_n", tile_n),
        ("tile_k", tile_k), ("simd_k", simd_k), ("num_steps", num_steps),
    ):
        if int(val) <= 0:
            raise ValueError(f"{label} must be > 0, got {val}.")
    if int(pipe_depth) < 0:
        raise ValueError("pipe_depth must be negative.")
    in_dt = DType(int(in_dtype))
    w_dt = DType(int(w_dtype))
    out_dt = DType(int(out_dtype))
    for dt in (in_dt, w_dt, out_dt):
        if dt not in (DType.INT8, DType.UINT8):
            raise ValueError(f"Synthetic GEMM supports INT8/UINT8 only, got {dt}.")
    if in_dt != out_dt:
        raise ValueError("Synthetic GEMM requires identical input/output activation dtype.")
    if not independent and num_steps > 1 and int(n) != int(k):
        raise ValueError(
            "Sequential synthetic GEMM chain requires n == k (intermediate tensor feeds next step)."
        )

    m_padded = _align_up_int(m, tile_m)
    n_padded = _align_up_int(n, tile_n)
    k_padded = _align_up_int(k, tile_k)
    m_tiles = m_padded // tile_m
    n_tiles = n_padded // tile_n
    k_tiles = k_padded // tile_k
    tile_count = m_tiles * n_tiles
    if m_padded % tile_m or n_padded % tile_n or k_padded % tile_k:
        raise AssertionError("tile padding invariant failed")

    geom = hw_geometry if hw_geometry is not None else ps.make_hw_geometry(
        tile_m=int(tile_m),
        tile_n=int(tile_n),
        tile_k=int(tile_k),
        simd_k=int(simd_k),
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=0,
    )
    if (
        int(geom.tile_m) != int(tile_m)
        or int(geom.tile_n) != int(tile_n)
        or int(geom.tile_k) != int(tile_k)
        or int(geom.simd_k) != int(simd_k)
    ):
        raise ValueError("hw_geometry tile fields disagree with synthetic tile parameters.")

    if stage_specs is None:
        stages_in: tuple[tuple[int, int], ...] = ((int(ps.EngineId.TILE), 0),)
    else:
        stages_in = tuple((int(e), int(l)) for e, l in stage_specs)
        if not stages_in:
            raise ValueError("stage_specs must be non-empty when provided.")
    prev_lag = -1
    for _engine, lag in stages_in:
        if lag < prev_lag:
            raise ValueError("stage_specs lags must be non-decreasing.")
        if lag < 0 or lag > int(pipe_depth):
            raise ValueError(f"stage lag {lag} exceeds pipe_depth {pipe_depth}.")
        prev_lag = lag

    rng = np.random.default_rng(int(seed))
    w_np_dt = np.uint8 if w_dt == DType.UINT8 else np.int8
    in_np_dt = np.uint8 if in_dt == DType.UINT8 else np.int8
    out_np_dt = np.uint8 if out_dt == DType.UINT8 else np.int8
    qmin, qmax = out_dt.qmin_qmax
    in_zp = 128 if in_dt == DType.UINT8 else 0
    out_zp = 128 if out_dt == DType.UINT8 else 0
    if act_types is not None and len(act_types) != num_steps:
        raise ValueError(f"act_types length {len(act_types)} != num_steps {num_steps}.")
    act_type_seq = tuple(
        int(act_types[i]) if act_types is not None else int(ActType.NONE)
        for i in range(num_steps)
    )

    weight_arrays: list[np.ndarray] = []
    for s in range(num_steps):
        if weights is not None:
            if len(weights) != num_steps:
                raise ValueError(f"weights length {len(weights)} != num_steps {num_steps}.")
            arr = np.asarray(weights[s])
            if arr.shape != (n, k):
                raise ValueError(f"weights[{s}] shape {arr.shape} != {(n, k)}.")
            if arr.dtype != w_np_dt:
                arr = arr.astype(w_np_dt)
            weight_arrays.append(np.ascontiguousarray(arr))
        else:
            lo, hi = (0, 256) if w_dt == DType.UINT8 else (-128, 128)
            weight_arrays.append(
                np.ascontiguousarray(rng.integers(lo, hi, size=(n, k), dtype=w_np_dt))
            )

    epilogue_lists: list[tuple[pp.EpilogueRecord, ...]] = []
    for s in range(num_steps):
        if epilogues is not None:
            if len(epilogues) != num_steps:
                raise ValueError(f"epilogues length {len(epilogues)} != num_steps {num_steps}.")
            epilogue_lists.append(_coerce_epilogue_records(epilogues[s], n))
        else:
            recs = []
            for c in range(n):
                eff_bias = int(rng.integers(-120, 121))
                mult = int(rng.integers(1 << 30, 1 << 31))
                rshift = 40
                if asym_w_zp:
                    wzp = int(rng.integers(-3, 4))
                    if s == 0 and c == 0 and wzp == 0:
                        wzp = 1
                else:
                    wzp = 0
                recs.append(
                    pp.EpilogueRecord(
                        effective_bias=eff_bias,
                        mult=mult,
                        rshift=rshift,
                        w_zp=wzp,
                        flags=0,
                        reserved=0,
                    )
                )
            epilogue_lists.append(tuple(recs))

    if input_data is None:
        lo, hi = (0, 256) if in_dt == DType.UINT8 else (-128, 128)
        input_arr = np.ascontiguousarray(rng.integers(lo, hi, size=(m, k), dtype=in_np_dt))
    else:
        arr = np.asarray(input_data)
        if arr.size != m * k:
            raise ValueError(f"input_data element count {arr.size} != m*k={m * k}.")
        input_arr = np.ascontiguousarray(arr.reshape(m, k), dtype=in_np_dt)

    # Buffer slots (canonical v6 role ordering).
    slot_input, slot_weights, slot_epilogue, slot_params, slot_arena, slot_output = range(6)
    copies = max(1, int(pipe_depth), len(stages_in))
    if copies > 0xFF:
        raise ValueError(f"synthetic buffer copies {copies} exceeds u8 range.")
    buffer_roles = (
        (slot_input, int(ps.BufferOwner.INPUT)),
        (slot_weights, int(ps.BufferOwner.WEIGHTS)),
        (slot_epilogue, int(ps.BufferOwner.CONSTANT)),
        (slot_params, int(ps.BufferOwner.CONSTANT)),
        (slot_arena, int(ps.BufferOwner.ARENA)),
        (slot_output, int(ps.BufferOwner.OUTPUT)),
    )

    act_row_stride_in = k
    act_row_stride_out = n
    input_span_len = m * act_row_stride_in
    output_span_len = m * act_row_stride_out
    input_offset = 0
    if independent:
        output_offsets = [_align_up_int(i * output_span_len, 64) for i in range(num_steps)]
        output_buffer_size = _align_up_int(
            (max(output_offsets) + output_span_len) if output_offsets else 0, 64
        )
        arena_offset_list: list[int] = []
        n_outputs = num_steps
    else:
        n_inter = max(0, num_steps - 1)
        arena_offset_list = [_align_up_int(i * output_span_len, 64) for i in range(n_inter)]
        output_offsets = [0]
        output_buffer_size = _align_up_int(output_span_len, 64)
        n_outputs = 1

    # Weight/epilogue lowered blobs (packed W8 tiles + 12B ChannelEpilogue records).
    packed_step_weights: list[bytes] = []
    weight_tensor_len: list[int] = []
    weights_offsets: list[int] = []
    weights_raw = bytearray()
    for s in range(num_steps):
        packed_w, n_pad_w, k_pad_w = _pack_w8_weights_tiles(weight_arrays[s], tile_n, tile_k, simd_k)
        if n_pad_w != n_padded or k_pad_w != k_padded:
            raise AssertionError("synthetic packed weight geometry mismatch")
        off = len(weights_raw)
        weights_offsets.append(off)
        packed_step_weights.append(packed_w)
        weight_tensor_len.append(len(packed_w))
        weights_raw += packed_w
        pad = _align_up_int(len(packed_w), 64) - len(packed_w)
        weights_raw += b"\x00" * pad
    weights_region_size = _align_up_int(len(weights_raw), 64)

    epilogue_raw = bytearray()
    epilogue_offsets: list[int] = []
    epilogue_tensor_len: list[int] = []
    for s in range(num_steps):
        raw = pp.pack_epilogue_records(epilogue_lists[s])
        off = len(epilogue_raw)
        epilogue_offsets.append(off)
        epilogue_tensor_len.append(len(raw))
        epilogue_raw += raw
        pad = _align_up_int(len(raw), 64) - len(raw)
        epilogue_raw += b"\x00" * pad
    epilogue_region_size = _align_up_int(len(epilogue_raw), 64)

    params_block_bytes = _align_up_int(_GEMM_PAYLOAD_BYTES + int(pp.GEMM_PARAMS_BYTES), 64)
    params_region_size = _align_up_int(num_steps * params_block_bytes, 64)

    # Fixed LCP2 region offsets (matches plan_payload.build_constants_image).
    def _region_offsets(num_io: int) -> dict[str, int]:
        weights_offset = 64
        epilogue_offset = _align_up_int(weights_offset + weights_region_size, 64)
        params_offset = _align_up_int(epilogue_offset + epilogue_region_size, 64)
        aux_offset = _align_up_int(params_offset + params_region_size, 64)
        op_records_offset = _align_up_int(aux_offset + aux_size, 64)
        op_records_size = num_steps * int(pp.OP_RECORD_BYTES)
        io_records_offset = _align_up_int(op_records_offset + op_records_size, 64)
        io_records_size = num_io * int(pp.V6_IO_RECORD_BYTES)
        total_size = _align_up_int(io_records_offset + io_records_size, 64)
        return {
            "weights_offset": weights_offset,
            "weights_size": weights_region_size,
            "epilogue_offset": epilogue_offset,
            "epilogue_size": epilogue_region_size,
            "params_offset": params_offset,
            "params_size": params_region_size,
            "aux_offset": aux_offset,
            "op_records_offset": op_records_offset,
            "op_records_size": op_records_size,
            "io_records_offset": io_records_offset,
            "io_records_size": io_records_size,
            "total_size": total_size,
        }

    # Aux region pre-sizing: activation scales + weight scales/zps + canonical weights + canonical epilogues.
    aux_size = 0
    # First compute exact aux layout by allocating deterministically.
    aux = bytearray()
    aux_cursor = 0

    def _aux_alloc(size: int, alignment: int = 64) -> int:
        nonlocal aux_cursor
        start = _align_up_int(aux_cursor, alignment)
        if start > aux_cursor:
            aux.extend(b"\x00" * (start - aux_cursor))
        aux_cursor = start
        off = aux_cursor
        aux.extend(b"\x00" * int(size))
        aux_cursor += int(size)
        return off

    act_scale_rel: dict[str, int] = {}
    act_scale_rel["input"] = _aux_alloc(4, 64)
    for i in range(num_steps):
        act_scale_rel[f"out_{i}"] = _aux_alloc(4, 64)
    w_scale_rel: list[int] = []
    w_zp_rel: list[int] = []
    for _ in range(num_steps):
        w_scale_rel.append(_aux_alloc(4 * n, 64))
        w_zp_rel.append(_aux_alloc(n, 64))
    canon_weight_rel: list[int] = []
    canon_epi_rel: list[int] = []
    for s in range(num_steps):
        canon_weight_rel.append(_aux_alloc(n * k, 64))
        canon_epi_rel.append(_aux_alloc(len(pp.pack_epilogue_records(epilogue_lists[s])), 64))
    aux_size = _align_up_int(aux_cursor, 64)
    if len(aux) < aux_size:
        aux.extend(b"\x00" * (aux_size - len(aux)))
    region_offs = _region_offsets(1 + n_outputs)
    aux_offset = region_offs["aux_offset"]
    params_offset = region_offs["params_offset"]
    op_records_offset = region_offs["op_records_offset"]
    io_records_offset = region_offs["io_records_offset"]

    for name, rel in act_scale_rel.items():
        del name
        aux[rel:rel + 4] = np.float32(1.0).tobytes()
    for i in range(num_steps):
        aux[w_scale_rel[i]:w_scale_rel[i] + 4 * n] = np.full((n,), 1.0, dtype=np.float32).tobytes()
        wzp_bytes = np.asarray([int(r.w_zp) for r in epilogue_lists[i][:n]], dtype=np.int8).tobytes()
        aux[w_zp_rel[i]:w_zp_rel[i] + n] = wzp_bytes
        aux[canon_weight_rel[i]:canon_weight_rel[i] + n * k] = _array_raw_bytes(weight_arrays[i])
        epi_raw_s = pp.pack_epilogue_records(epilogue_lists[i])
        aux[canon_epi_rel[i]:canon_epi_rel[i] + len(epi_raw_s)] = epi_raw_s

    # Tensor descriptors and names.
    tensors: list[ps.TensorDesc] = []
    tensor_names: list[str] = []
    names_list: list[str] = ["synthetic_graph"]
    name_index: dict[str, int] = {"synthetic_graph": 0}

    def _name_ref(name: str) -> int:
        if name not in name_index:
            name_index[name] = len(names_list)
            names_list.append(name)
        return name_index[name]

    input_name = "input"
    input_tensor = ps.TensorDesc(
        offset_bytes=input_offset,
        row_stride_bytes=act_row_stride_in,
        valid_m=m,
        valid_n=k,
        valid_k=k,
        dtype=int(in_dt),
        layout_kind=int(ps.LayoutKind.RAW),
        ndim=2,
        span_count=1,
        quant=ps.QuantDesc(
            mode=int(ps.QuantMode.PER_TENSOR_AFFINE),
            zero_point=in_zp,
            scale_ref=aux_offset + act_scale_rel["input"],
            scale_count=1,
        ),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=_name_ref(input_name),
        dims=(m, k),
        elem_strides=(k, 1),
        byte_strides=(act_row_stride_in, 1),
        spans=(ps.MemorySpan(
            buffer_slot=slot_input, byte_offset=input_offset, byte_len=input_span_len,
        ),),
    )
    tensors.append(input_tensor)
    tensor_names.append(input_name)

    step_in_tensor_idx: list[int] = []
    step_out_tensor_idx: list[int] = []
    step_w_tensor_idx: list[int] = []
    step_e_tensor_idx: list[int] = []
    intermediate_tensor_indices: list[int] = []
    output_tensor_indices: list[int] = []

    for step_i in range(num_steps):
        name_tag = f"step{step_i}"
        w_idx = len(tensors)
        tensors.append(ps.TensorDesc(
            offset_bytes=weights_offsets[step_i],
            row_stride_bytes=k,
            valid_m=n,
            valid_n=k,
            valid_k=k,
            dtype=int(w_dt),
            layout_kind=int(ps.LayoutKind.RAW),
            ndim=2,
            span_count=1,
            quant=ps.QuantDesc(
                mode=int(ps.QuantMode.PER_CHANNEL_SYM),
                zero_point=0,
                scale_ref=aux_offset + w_scale_rel[step_i],
                scale_count=n,
                zp_ref=aux_offset + w_zp_rel[step_i],
            ),
            source_op_index=step_i,
            name_ref=_name_ref(f"{name_tag}.weight"),
            dims=(n, k),
            elem_strides=(k, 1),
            byte_strides=(k, 1),
            spans=(ps.MemorySpan(
                buffer_slot=slot_weights,
                byte_offset=weights_offsets[step_i],
                byte_len=weight_tensor_len[step_i],
            ),),
        ))
        tensor_names.append(f"{name_tag}.weight")
        step_w_tensor_idx.append(w_idx)

        e_idx = len(tensors)
        tensors.append(ps.TensorDesc(
            offset_bytes=epilogue_offsets[step_i],
            row_stride_bytes=_EPILOGUE_BYTES,
            valid_m=n,
            valid_n=_EPILOGUE_BYTES,
            valid_k=_EPILOGUE_BYTES,
            dtype=int(DType.INT8),
            layout_kind=int(ps.LayoutKind.RAW),
            ndim=2,
            span_count=1,
            quant=ps.QuantDesc(),
            source_op_index=step_i,
            name_ref=_name_ref(f"{name_tag}.epilogue"),
            dims=(n, _EPILOGUE_BYTES),
            elem_strides=(_EPILOGUE_BYTES, 1),
            byte_strides=(_EPILOGUE_BYTES, 1),
            spans=(ps.MemorySpan(
                buffer_slot=slot_epilogue,
                byte_offset=epilogue_offsets[step_i],
                byte_len=epilogue_tensor_len[step_i],
            ),),
        ))
        tensor_names.append(f"{name_tag}.epilogue")
        step_e_tensor_idx.append(e_idx)

        if independent:
            out_slot = slot_output
            out_off = output_offsets[step_i]
            out_name = f"output_{step_i}"
            is_final_output = True
        elif step_i < num_steps - 1:
            out_slot = slot_arena
            out_off = arena_offset_list[step_i]
            out_name = f"intermediate_{step_i}"
            is_final_output = False
        else:
            out_slot = slot_output
            out_off = output_offsets[0]
            out_name = "output"
            is_final_output = True

        out_idx = len(tensors)
        out_scale_key = f"out_{step_i}"
        tensors.append(ps.TensorDesc(
            offset_bytes=out_off,
            row_stride_bytes=act_row_stride_out,
            valid_m=m,
            valid_n=n,
            valid_k=n,
            dtype=int(out_dt),
            layout_kind=int(ps.LayoutKind.RAW),
            ndim=2,
            span_count=1,
            quant=ps.QuantDesc(
                mode=int(ps.QuantMode.PER_TENSOR_AFFINE),
                zero_point=out_zp,
                scale_ref=aux_offset + act_scale_rel[out_scale_key],
                scale_count=1,
            ),
            source_op_index=step_i,
            name_ref=_name_ref(out_name),
            dims=(m, n),
            elem_strides=(n, 1),
            byte_strides=(act_row_stride_out, 1),
            spans=(ps.MemorySpan(
                buffer_slot=out_slot,
                byte_offset=out_off,
                byte_len=output_span_len,
            ),),
        ))
        tensor_names.append(out_name)
        step_out_tensor_idx.append(out_idx)
        if independent:
            output_tensor_indices.append(out_idx)
        elif is_final_output:
            output_tensor_indices.append(out_idx)
        else:
            intermediate_tensor_indices.append(out_idx)

    for step_i in range(num_steps):
        if independent or step_i == 0:
            step_in_tensor_idx.append(0)
        else:
            step_in_tensor_idx.append(intermediate_tensor_indices[step_i - 1])

    # Build steps, OpRecords, params, templates, relocs.
    templates = bytearray()
    relocs: list[ps.Reloc] = []
    draft_steps: list[ps.Step] = []
    op_records_draft: list[pp.OpRecord] = []
    params_blob = bytearray(params_region_size)
    total_tiles = 0
    for step_i in range(num_steps):
        in_idx = step_in_tensor_idx[step_i]
        out_idx = step_out_tensor_idx[step_i]
        w_idx = step_w_tensor_idx[step_i]
        e_idx = step_e_tensor_idx[step_i]
        in_t = tensors[in_idx]
        w_t = tensors[w_idx]
        out_t = tensors[out_idx]
        e_t = tensors[e_idx]
        in_sp = in_t.spans[0]
        w_sp = w_t.spans[0]
        out_sp = out_t.spans[0]
        e_sp = e_t.spans[0]

        any_asym = any(int(r.w_zp) != 0 for r in epilogue_lists[step_i])
        gflags = (
            int(pp.GEMM_PARAMS_FLAG_PER_CHANNEL)
            | int(pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS)
            | int(pp.GEMM_PARAMS_FLAG_TAIL_FROZEN)
        )
        if any_asym:
            gflags |= int(pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP)
        in_scale_key = "input" if (independent or step_i == 0) else f"out_{step_i - 1}"
        gparams = pp.GemmParams(
            version=int(pp.GEMM_PARAMS_VERSION),
            m=int(m),
            n=int(n),
            k=int(k),
            m_padded=int(m_padded),
            n_padded=int(n_padded),
            k_padded=int(k_padded),
            m_tiles=int(m_tiles),
            n_tiles=int(n_tiles),
            k_tiles=int(k_tiles),
            tile_count=int(tile_count),
            tile_m=int(tile_m),
            tile_n=int(tile_n),
            tile_k=int(tile_k),
            simd_k=int(simd_k),
            flags=int(gflags),
            in_dtype=int(in_dt),
            w_dtype=int(w_dt),
            out_dtype=int(out_dt),
            act_type=int(act_type_seq[step_i]),
            in_zp=int(in_zp),
            out_zp=int(out_zp),
            clamp_min=int(qmin),
            clamp_max=int(qmax),
            weight_offset=int(aux_offset + canon_weight_rel[step_i]),
            weight_bytes=int(n * k),
            weight_row_stride_bytes=int(k),
            epilogue_offset=int(aux_offset + canon_epi_rel[step_i]),
            epilogue_count=int(n),
            epilogue_record_bytes=int(_EPILOGUE_BYTES),
            weight_scale_ref=int(aux_offset + w_scale_rel[step_i]),
            weight_scale_count=int(n),
            weight_zp_ref=int(aux_offset + w_zp_rel[step_i]),
            weight_zp_count=int(n),
            in_scale_ref=int(aux_offset + act_scale_rel[in_scale_key]),
            out_scale_ref=int(aux_offset + act_scale_rel[f"out_{step_i}"]),
        )
        params_bytes = gparams.pack()
        if len(params_bytes) != int(pp.GEMM_PARAMS_BYTES):
            raise AssertionError("GemmParams packing length mismatch.")
        payload_offset = params_offset + step_i * params_block_bytes
        params_rel_offset = step_i * params_block_bytes
        params_offset_field = payload_offset + _GEMM_PAYLOAD_BYTES
        payload = ps.ComputePayload(
            op_kind=int(pp.PAYLOAD_OP_KIND_GEMM),
            flags=int(pp.make_gemm_payload_flags(
                per_channel=True,
                canonical_weights=True,
                act_type=int(act_type_seq[step_i]),
            )),
            input_tensor=int(in_idx),
            input2_tensor=int(ps.GEMM_TENSOR_REF_NONE),
            weight_tensor=int(w_idx),
            output_tensor=int(out_idx),
            epilogue_tensor=int(e_idx),
            lut_tensor=int(ps.GEMM_TENSOR_REF_NONE),
            params_offset=int(params_offset_field),
            params_size=int(pp.GEMM_PARAMS_BYTES),
        )
        cp_bytes = payload.pack()
        params_blob[params_rel_offset:params_rel_offset + _GEMM_PAYLOAD_BYTES] = cp_bytes
        params_blob[params_rel_offset + _GEMM_PAYLOAD_BYTES:
                    params_rel_offset + _GEMM_PAYLOAD_BYTES + len(params_bytes)] = params_bytes

        op_records_draft.append(pp.OpRecord(
            magic=int(pp.OP_RECORD_MAGIC),
            version=int(pp.OP_RECORD_VERSION),
            op_type=int(OpType.GEMM),
            act_type=int(act_type_seq[step_i]),
            in_dtype=int(in_dt),
            w_dtype=int(w_dt),
            out_dtype=int(out_dt),
            layer_flags=int(
                LayerFlags.HW_ACCELERATED
                | LayerFlags.PER_CHANNEL_REQ
                | (LayerFlags.ASYM_WEIGHT_ZP if any_asym else LayerFlags.NONE)
            ),
            reserved_u16=0,
            in_h=1,
            in_w=1,
            in_c=int(k),
            out_h=int(m),
            out_w=1,
            out_c=int(n),
            m_padded=int(m_padded),
            n_padded=int(n_padded),
            k_padded=int(k_padded),
            kernel_packed=(1 << 12) | (1 << 8) | (1 << 4) | 1,
            input_slot=int(in_sp.buffer_slot),
            input2_slot=int(pp.OP_RECORD_SLOT_NONE),
            output_slot=int(out_sp.buffer_slot),
            weight_slot=int(w_sp.buffer_slot),
            epilogue_slot=int(e_sp.buffer_slot),
            reserved_slot=0,
            in_arena_off=int(in_sp.byte_offset),
            in2_arena_off=0,
            out_arena_off=int(out_sp.byte_offset),
            weight_pkg_off=int(weights_offsets[step_i]),
            epilogue_pkg_off=int(epilogue_offsets[step_i]),
            pads_packed=0,
            clamp_min=int(qmin),
            clamp_max=int(qmax),
            in_zp=int(in_zp),
            out_zp=int(out_zp),
            param0=0,
            param1=0,
            param2=0,
            param3=0,
            param4=0,
            param5=0,
        ))

        step_template_offset = len(templates)
        addr_space_cfg = _pack_tile_addr_space_cfg(
            int(in_sp.buffer_slot),
            int(w_sp.buffer_slot),
            int(e_sp.buffer_slot),
            int(out_sp.buffer_slot),
        )
        quant_cfg = _pack_tile_quant_cfg(gparams)
        nt_w_bytes = int(tile_n) * int(k_padded)
        for mt in range(m_tiles):
            for nt in range(n_tiles):
                m_eff = min(int(tile_m), int(m) - mt * int(tile_m))
                n_eff = min(int(tile_n), int(n) - nt * int(tile_n))
                hwd = HWTileDesc(
                    flags=int(_pack_tile_flags(gparams, m_eff, asym_w_zp=any_asym)),
                    in_base=0,
                    weight_base=0,
                    epi_base=0,
                    out_base=0,
                    in_row_stride=int(k),
                    out_row_stride=int(n),
                    k_len=int(k_padded),
                    quant_cfg=int(quant_cfg),
                    in2_base=0,
                    in2_stride=0,
                    spatial_cfg=0,
                    window_cfg=0,
                    pad_zp_cfg=0,
                    tile_coord=0,
                    addr_space_cfg=int(addr_space_cfg),
                )
                tile_off = len(templates)
                templates += pp.pack_tile_template(pp.TileTemplate.from_hw_desc(hwd))
                in_off = int(in_sp.byte_offset) + mt * int(tile_m) * int(in_t.row_stride_bytes)
                w_off = int(w_sp.byte_offset) + nt * nt_w_bytes
                out_off = (
                    int(out_sp.byte_offset)
                    + mt * int(tile_m) * int(out_t.row_stride_bytes)
                    + nt * int(tile_n)
                )
                epi_off = int(e_sp.byte_offset) + nt * int(tile_n) * _EPILOGUE_BYTES
                for field_off, slot, bo_off in (
                    (pp.HW_TILE_DESC_OFFSET_IN_BASE, int(in_sp.buffer_slot), in_off),
                    (pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE, int(w_sp.buffer_slot), w_off),
                    (pp.HW_TILE_DESC_OFFSET_EPI_BASE, int(e_sp.buffer_slot), epi_off),
                    (pp.HW_TILE_DESC_OFFSET_OUT_BASE, int(out_sp.buffer_slot), out_off),
                ):
                    relocs.append(ps.Reloc(
                        template_byte_offset=int(tile_off + field_off),
                        bo_slot=slot,
                        bo_byte_offset=int(bo_off),
                        width=int(ps.RelocWidth.W32),
                        kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
                        flags=0,
                    ))
        step_template_size = len(templates) - step_template_offset
        total_tiles += tile_count

        accesses: list[ps.Access] = []
        for span in in_t.spans:
            accesses.append(ps.Access(
                buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.READ),
                byte_offset=int(span.byte_offset), byte_len=int(span.byte_len),
            ))
        for span in w_t.spans:
            accesses.append(ps.Access(
                buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.READ),
                byte_offset=int(span.byte_offset), byte_len=int(span.byte_len),
            ))
        for span in e_t.spans:
            accesses.append(ps.Access(
                buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.READ),
                byte_offset=int(span.byte_offset), byte_len=int(span.byte_len),
            ))
        accesses.append(ps.Access(
            buffer_slot=slot_params,
            mode=int(ps.AccessMode.READ),
            byte_offset=int(payload_offset),
            byte_len=int(_GEMM_PAYLOAD_BYTES + int(pp.GEMM_PARAMS_BYTES)),
        ))
        for span in out_t.spans:
            accesses.append(ps.Access(
                buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.WRITE),
                byte_offset=int(span.byte_offset), byte_len=int(span.byte_len),
            ))

        def _stage_accesses(s_idx: int, _accesses=tuple(accesses)) -> tuple[ps.Access, ...]:
            copy_idx = int(s_idx % copies) if len(stages_in) > 1 else 0
            return tuple(replace(a, flags=copy_idx) for a in _accesses)

        tile_loop = ps.TileLoop(
            tile_count=int(tile_count),
            pipe_depth=int(pipe_depth),
            stages=tuple(
                ps.TileStage(
                    engine_id=int(engine_id),
                    lag=int(lag),
                    access=_stage_accesses(s_idx),
                )
                for s_idx, (engine_id, lag) in enumerate(stages_in)
            ),
        )
        draft_steps.append(ps.Step(
            kind=int(ps.StepKind.COMPUTE_HW),
            engine_id=int(ps.EngineId.TILE),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.GEMM),
            source_op_index=int(step_i),
            name_ref=int(_name_ref(f"step{step_i}")),
            waits_on=(),
            access=tuple(accesses),
            payload_offset=int(payload_offset),
            payload_size=int(_GEMM_PAYLOAD_BYTES),
            template_offset=int(step_template_offset),
            template_size=int(step_template_size),
            tile_loop=tile_loop,
        ))

    waits = ps.derive_waits_from_access(tuple(draft_steps))
    steps = tuple(
        replace(step, waits_on=tuple(int(w) for w in waits[i]))
        for i, step in enumerate(draft_steps)
    )

    io_records: list[pp.V6IoRecord] = []
    io_records.append(pp.V6IoRecord(
        direction=IO_DIR_INPUT,
        dtype=int(in_dt),
        zp=int(in_zp),
        ndim=2,
        arena_offset=int(input_offset),
        byte_size=int(input_span_len),
        row_stride_bytes=int(act_row_stride_in),
        scale=1.0,
        shape0=int(m), shape1=int(k), shape2=1, shape3=1,
        name="input",
        layout=0,
        prepack_kind=0,
        prepack_pad_value=0,
        prepack_flags=0,
    ))
    for i in range(n_outputs):
        out_t = tensors[output_tensor_indices[i]]
        out_sp = out_t.spans[0]
        io_records.append(pp.V6IoRecord(
            direction=IO_DIR_OUTPUT,
            dtype=int(out_dt),
            zp=int(out_zp),
            ndim=2,
            arena_offset=int(out_sp.byte_offset),
            byte_size=int(output_span_len),
            row_stride_bytes=int(act_row_stride_out),
            scale=1.0,
            shape0=int(m), shape1=int(n), shape2=1, shape3=1,
            name=("output" if n_outputs == 1 else f"output_{i}"),
            layout=0,
            prepack_kind=0,
            prepack_pad_value=0,
            prepack_flags=0,
        ))

    op_records_bytes = pp.pack_op_records(op_records_draft)
    io_records_bytes = pp.pack_v6_io_records(io_records)
    constants_bytes, constants_hdr = pp.build_constants_image(
        weights=bytes(weights_raw),
        epilogue=bytes(epilogue_raw),
        params=bytes(params_blob),
        aux=bytes(aux),
        op_records=op_records_bytes,
        io_records=io_records_bytes,
        record_count=num_steps,
    )
    for name, expected in (
        ("weights_offset", region_offs["weights_offset"]),
        ("weights_size", region_offs["weights_size"]),
        ("epilogue_offset", region_offs["epilogue_offset"]),
        ("epilogue_size", region_offs["epilogue_size"]),
        ("params_offset", region_offs["params_offset"]),
        ("params_size", region_offs["params_size"]),
        ("aux_offset", region_offs["aux_offset"]),
        ("aux_size", aux_size),
        ("op_records_offset", region_offs["op_records_offset"]),
        ("op_records_size", region_offs["op_records_size"]),
        ("io_records_offset", region_offs["io_records_offset"]),
        ("io_records_size", region_offs["io_records_size"]),
        ("total_size", region_offs["total_size"]),
    ):
        got = int(getattr(constants_hdr, name))
        if got != int(expected):
            raise AssertionError(f"LCP2 constants layout mismatch for {name}: {got} != {expected}")

    buffer_sizes = {
        slot_input: _align_up_int(input_span_len, 64),
        slot_weights: int(weights_region_size),
        slot_epilogue: int(epilogue_region_size),
        slot_params: int(len(constants_bytes)),
        slot_arena: _align_up_int(
            (max(arena_offset_list) + output_span_len) if arena_offset_list else 0, 64
        ),
        slot_output: int(output_buffer_size),
    }
    buffers = tuple(
        ps.BufferSlot(
            slot=slot,
            flags=0,
            owner_class=owner,
            copies=copies,
            size=int(buffer_sizes[slot]),
            alignment=64,
        )
        for slot, owner in buffer_roles
    )
    arena_bytes = int(buffer_sizes[slot_arena])
    for _io_rec in io_records:
        _io_end = int(_io_rec.arena_offset) + int(_io_rec.byte_size)
        if _io_end > arena_bytes:
            arena_bytes = _align_up_int(_io_end, 64)
    plan = ps.Plan(
        tensors=tuple(tensors),
        steps=steps,
        buffers=buffers,
        relocs=tuple(relocs),
        names=tuple(names_list),
        templates=bytes(templates),
        constants=bytes(constants_bytes),
        num_inputs=1,
        num_outputs=int(n_outputs),
        num_io=int(1 + n_outputs),
        total_arena_bytes=int(arena_bytes),
        total_onchip_bytes=0,
        workspace_bytes=0,
        max_pipe_depth=int(pipe_depth),
        tile_count_total=int(total_tiles),
        diagnostics_flags=0,
        source_op_count=int(num_steps),
        flags=0,
        schema_version=int(ps.PLAN_SCHEMA_VERSION),
        hw_geometry=geom,
        required_features=int(required_features),
        pkg_flags=0,
    )
    allow_pipeline_schema = bool(int(pipe_depth) > 0)
    ps.validate_plan(plan, allow_pipelined=allow_pipeline_schema)
    pkg_bytes = ps.build_v6_package(plan)
    parsed = ps.parse_v6_package(
        pkg_bytes,
        expected_hw_geometry=geom,
        allow_pipelined=allow_pipeline_schema,
    )
    return SyntheticGemmPackage(
        pkg_bytes=bytes(pkg_bytes),
        parsed=parsed,
        input_tensor_indices=plan_input_tensor_indices(parsed),
        output_tensor_indices=plan_output_tensor_indices(parsed),
        input_data=input_arr,
        weights=tuple(weight_arrays),
        epilogue_records=tuple(epilogue_lists),
        independent=bool(independent),
        pipe_depth=int(pipe_depth),
        tile_count_per_step=int(tile_count),
        tile_count_total=int(total_tiles),
    )


def set_tile_pipe_depth(
    package: Any,
    pipe_depth: int,
    *,
    stages: Sequence[Any] | None = None,
    buffer_copies: Mapping[int, int] | None = None,
) -> bytes:
    """Return a rebuilt v6 package with declarative `tile_loop.pipe_depth` changed."""
    parsed = load_v6_package(package, allow_pipelined=True)
    new_depth = int(pipe_depth)
    if new_depth < 0 or new_depth > int(ps.LP_MAX_PIPE_DEPTH):
        raise ValueError(f"pipe_depth {new_depth} out of range [0,{ps.LP_MAX_PIPE_DEPTH}].")
    copies_overrides = (
        {int(k): int(v) for k, v in buffer_copies.items()}
        if buffer_copies is not None else {}
    )
    per_step_stages: list[tuple[ps.Step, list[ps.TileStage], bool]] = []
    max_stage_count = 1
    stage_touched_slots: set[int] = set()
    written_slots: set[int] = set()
    for step in parsed.steps:
        loop = step.tile_loop
        if not loop.active:
            per_step_stages.append((step, [], False))
            continue
        if stages is None:
            stage_list = list(loop.stages)
            if not stage_list:
                stage_list = [
                    ps.TileStage(engine_id=int(ps.EngineId.TILE), lag=0, access=tuple(step.access))
                ]
            provided_new = False
        else:
            stage_list = []
            for spec in stages:
                if isinstance(spec, ps.TileStage):
                    stage_list.append(spec)
                elif isinstance(spec, Mapping):
                    stage_list.append(ps.TileStage(**dict(spec)))
                elif isinstance(spec, (tuple, list)) and len(spec) == 2:
                    engine_id, lag = int(spec[0]), int(spec[1])
                    stage_list.append(
                        ps.TileStage(engine_id=engine_id, lag=lag, access=tuple(step.access))
                    )
                else:
                    raise ValueError(f"Unsupported stage spec {spec!r}.")
            provided_new = True
        for s in stage_list:
            if int(s.lag) > new_depth:
                raise ValueError(f"stage lag {s.lag} exceeds requested pipe_depth {new_depth}.")
            if new_depth == 0 and int(s.lag) != 0:
                raise ValueError("pipe_depth=0 requires all stage lags to be 0.")
            for a in s.access:
                stage_touched_slots.add(int(a.buffer_slot))
                if int(a.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW)):
                    written_slots.add(int(a.buffer_slot))
        max_stage_count = max(max_stage_count, len(stage_list))
        per_step_stages.append((step, stage_list, provided_new))

    desired_copies = max(1, int(new_depth), int(max_stage_count))
    any_provided_new = any(new for _step, _stages, new in per_step_stages)
    new_buffers_list = list(parsed.buffers)
    for slot in sorted(stage_touched_slots | written_slots):
        if slot < 0 or slot >= len(new_buffers_list):
            raise ValueError(f"stage access buffer_slot={slot} out of range.")
        buf = new_buffers_list[slot]
        if slot in copies_overrides:
            new_copies = copies_overrides[slot]
        elif slot in written_slots:
            new_copies = max(int(buf.copies), desired_copies)
        else:
            new_copies = max(int(buf.copies), desired_copies if any_provided_new else 1)
        if int(new_copies) > 0xFF:
            raise ValueError(f"buffer_slot={slot} copies={new_copies} exceeds u8 range.")
        if int(new_copies) != int(buf.copies):
            new_buffers_list[slot] = replace(buf, copies=int(new_copies))

    new_steps: list[ps.Step] = []
    for step, stage_list, _provided_new in per_step_stages:
        loop = step.tile_loop
        if not loop.active:
            new_steps.append(step)
            continue
        new_stage_list: list[ps.TileStage] = []
        for s_idx, s in enumerate(stage_list):
            if stages is not None:
                new_accesses = []
                for a in s.access:
                    slot = int(a.buffer_slot)
                    copies = int(new_buffers_list[slot].copies)
                    copy_idx = int(s_idx % copies) if len(stage_list) > 1 else 0
                    new_accesses.append(replace(a, flags=copy_idx))
                new_stage_list.append(replace(s, access=tuple(new_accesses)))
            else:
                new_stage_list.append(s)
        new_loop = replace(loop, pipe_depth=int(new_depth), stages=tuple(new_stage_list))
        new_steps.append(replace(step, tile_loop=new_loop))

    new_max_pipe = max(
        (int(s.tile_loop.pipe_depth) for s in new_steps if s.tile_loop.active),
        default=0,
    )
    new_plan = replace(
        parsed.plan,
        steps=tuple(new_steps),
        buffers=tuple(new_buffers_list),
        max_pipe_depth=int(new_max_pipe),
    )
    allow_pipeline_schema = bool(new_depth > 0)
    ps.validate_plan(new_plan, allow_pipelined=allow_pipeline_schema)
    pkg = ps.build_v6_package(new_plan)
    ps.parse_v6_package(
        pkg,
        expected_hw_geometry=parsed.hw_geometry,
        allow_pipelined=allow_pipeline_schema,
    )
    return bytes(pkg)


__all__ = [
    "DEFAULT_BO_BASE",
    "MockPlanRuntimeError",
    "MockPlanUnsupportedError",
    "MockPlanExecutionFault",
    "MockPlanResult",
    "SyntheticGemmPackage",
    "load_v6_package",
    "load_and_validate_package",
    "plan_input_tensor_indices",
    "plan_output_tensor_indices",
    "make_default_bo_bases",
    "relocate_templates",
    "inspect_op_set_base_templates",
    "compute_dispatch_waves",
    "tile_stage_events",
    "run_mock_plan",
    "run_mockplan",
    "execute_mock_plan",
    "execute_v6_package",
    "execute_v6_mockplan",
    "run_mockplan_tier",
    "MockPlanRuntime",
    "build_synthetic_gemm_package",
    "set_tile_pipe_depth",
]
