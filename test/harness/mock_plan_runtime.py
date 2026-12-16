#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Mechanical mock/host runtime for Phase 3A v6 GEMM ExecutionPlans.

This module is deliberately independent of the numpy compiler oracle
(`compiler.emulator.GoldenTileEmulator` / `evaluate_graph_ir`): it never calls or
imports them.  It executes a serialized v6 package *mechanically* using only the
frozen plan descriptors, payloads, constants, real 64-byte hardware
`HWTileDesc` templates, and relocations from `compiler.plan_schema` /
`compiler.plan_payload`.

Supported execution semantics (Phase 3A R1 GEMM scope)
------------------------------------------------------
* `parse_v6_package` validation with optional `hw_geometry` fingerprint and
  `required_features` capability checks (`load_v6_package`).  `allow_pipelined`
  defaults to `False` (frozen ABI v3 rejects `tile_loop.pipe_depth > 0` with
  `LITENPU_ERR_UNSUPPORTED_OP`); mock-only synthetic pipeline tests may pass
  `allow_pipelined=True` (documented as schema/mock-simulator-only, not a
  hardware capability claim).
* Relocation validation + address-independent template patching via
  `plan_schema.validate_relocations` / `plan_schema.apply_relocations` with
  `templates=...` supplied.  R1 templates are real 64-byte `HWTileDesc`
  descriptors (`<16I`) whose `in_base`/`weight_base`/`epi_base`/`out_base`
  words are zero placeholders patched by 32-bit `BASE_PLUS_OFFSET` relocations.
  `bo_bases` are per-slot offsets within the bound `AddrSpaceID` base window
  (default `0` in every slot space); patched field value is
  `bo_bases[slot] + bo_byte_offset` and 32-bit overflow is rejected by schema.
  Optional `OP_SET_BASE` width-64 pseudo-descriptor templates are passed through
  schema validation/patching when present; execution does not require 64-bit
  pointer resolution for R1.
* Template validation derives tile order (`mt * n_tiles + nt`) and effective
  tile dimensions from `GemmParams`; it checks real `HWTileDesc` fields
  (`addr_space_cfg` opcode TILE and per-buffer-slot `AddrSpaceID` bindings,
  `flags` op_mode/dtypes/m_valid/accum/per_channel/asym, row strides,
  `k_len == k_padded`, and `quant_cfg` zero-point/clamp bytes) against
  `GemmParams` and tensor descriptors.
* `COMPUTE_HW` steps with `engine_id=TILE`, `payload_kind=GEMM`:
  - 32-byte `ComputePayload` decoded from `step.payload_offset` in `CONSTANTS`;
  - 128-byte `GemmParams` decoded from `payload.params_offset`;
  - per-output-channel 12-byte `EpilogueRecord`s and canonical row-major
    weights read from `CONSTANTS` using the frozen offsets in `GemmParams`;
  - input/output activation memory accessed only through frozen tensor spans,
    buffer slots, row strides and relocated `HWTileDesc` operand fields.
  Exact requantization math (bit-exact with the frozen R1 contract):
  `UINT8` inputs/weights are shifted to signed values (`raw - 128`) before the
  dot product; an asymmetric weight-zero-point correction subtracts
  `row_sum(x_s) * w_zp` (int32 wraparound domain); the epilogue adds
  `effective_bias` (int64), multiplies `mult`, adds the rounding nudge
  `1 << (rshift - 1)` when `rshift > 0`, arithmetic-right-shifts by `rshift`,
  adds `out_zp`, clamps to `[clamp_min, clamp_max]` and stores the raw
  `out_dtype` byte pattern.  `act_type` is frozen metadata; the frontend folds
  the supported R1 clamps into `clamp_min`/`clamp_max`.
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
  *mock stage replay*, not hardware pipelining.  Schema validation requires an
  active COMPUTE_HW loop to contain at least one stage including a TILE lag-0
  stage binding tile `i` to template/descriptor `i`; non-TILE stages are
  future/simulator-only schema constructs, not hardware execution semantics.
  Stages with `engine_id=TILE` execute that step's per-tile GEMM descriptor
  mathematically; other engine stages are declarative access-checked no-ops for
  this GEMM-only mock runtime.  If a plan declares more than one TILE stage the
  same frozen tile work is repeated idempotently in declared stage/lag order as
  simulator-only contract testing.  `pipe_depth` is validated against workspace
  copy counts by `plan_schema`; changing `pipe_depth` alone never changes
  results.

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
* `build_synthetic_gemm_package(...)` -> `SyntheticGemmPackage` (multi-step / tile-loop tests)
* `set_tile_pipe_depth(package, pipe_depth, *, stages=None, buffer_copies=None)` -> new package bytes

`inputs` accepted by `run_mock_plan`:
  - a single numpy array / raw `bytes` for single-input plans;
  - a list/tuple ordered by plan input tensor index for multi-input plans;
  - a dict keyed by input tensor index or `NAMES` tensor name.
Outputs are returned flattened in plan output tensor order (the primary output
is `result.output`); `run_mockplan_tier` returns that flattened primary output.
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
    DescOpcode,
    DType,
    HWTileDesc,
    HWOpMode,
    HardwareConfig,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.layout_normalize import BUFFER_SPACE_IDS


# Errors & Public Result Containers ---------------------------------------------------------------

class MockPlanRuntimeError(ValueError):
    """Raised for invalid/unsupported plan execution requests."""


class MockPlanUnsupportedError(MockPlanRuntimeError):
    """Raised when a plan uses features outside the Phase 3A R1 GEMM runtime scope."""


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
    payload:                 ps.ComputePayload
    params:                  pp.GemmParams
    payload_flags:           dict[str, Any]
    input_tensor_index:      int
    weight_tensor_index:     int
    output_tensor_index:     int
    epilogue_tensor_index:   int
    epilogue_records:        tuple[pp.EpilogueRecord, ...]
    asym_weight_zp:          bool
    tile_count:              int
    template_tile_count:     int
    implicit_whole_matrix:   bool
    stages:                  tuple[tuple[int, int], ...]
    loop_pipe_depth:         int


# Constants & Low-Level Helpers -------------------------------------------------------------------

DEFAULT_BO_BASE = 0
_GEMM_PAYLOAD_BYTES = int(ps.LP_COMPUTE_PAYLOAD_BYTES)
_TEMPLATE_BYTES = int(pp.HW_TILE_DESC_BYTES)
_EPILOGUE_BYTES = int(pp.EPILOGUE_RECORD_BYTES)
_MAX_U32 = 0xFFFFFFFF
_RELOC32_OPERAND_FIELDS = tuple(
    (name, int(off)) for name, off in pp.TILE_TEMPLATE_RELOC_FIELDS
)


def _np_dtype_from_code(code: int, *, where: str = "dtype") -> np.dtype:
    c = int(code)
    if c == int(DType.INT8):
        return np.dtype(np.int8)
    if c == int(DType.UINT8):
        return np.dtype(np.uint8)
    raise MockPlanUnsupportedError(
        f"Phase 3A mockplan supports INT8/UINT8 only, got dtype code {c} at {where}."
    )


def _array_raw_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr).view(np.uint8).reshape(-1).tobytes()


def _wrap_i32(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.int64)
    return (((v + 0x80000000) & 0xFFFFFFFF) - 0x80000000).astype(np.int64)


def _align_up_int(value: int, alignment: int) -> int:
    a = max(1, int(alignment))
    return (int(value) + a - 1) // a * a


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
    """Load and validate a v6 package (bytes/path/ParsedPackage/V6CompileResult).

    When `hw_config` is supplied, both the frozen `hw_geometry` fingerprint and
    `required_features` capability mask are checked against the target hardware
    (raising `PlanValidationError` with `LITENPU_ERR_HW_CAPS_MISMATCH` on
    mismatch).  `allow_pipelined` defaults to `False` (ABI v3 rejects active
    `tile_loop.pipe_depth > 0` with `LITENPU_ERR_UNSUPPORTED_OP`); mock-only
    synthetic pipeline tests may explicitly pass `allow_pipelined=True`.
    """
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

    return ps.parse_v6_package(
        raw,
        expected_hw_geometry=expected_geom,
        feature_mask=avail_features,
        validate=validate,
        allow_pipelined=bool(allow_pipelined),
        abi_capabilities=int(abi_capabilities),
    )


# Plan Discovery & Address Relocation -------------------------------------------------------------

def plan_input_tensor_indices(parsed: ps.ParsedPackage) -> tuple[int, ...]:
    """Return tensor indices whose spans live in `BufferOwner.INPUT` buffer slots."""
    out: list[int] = []
    for idx, tensor in enumerate(parsed.tensors):
        for span in tensor.spans:
            if int(span.buffer_slot) >= len(parsed.buffers):
                continue
            owner = int(parsed.buffers[int(span.buffer_slot)].owner_class)
            if owner == int(ps.BufferOwner.INPUT):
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
            owner = int(parsed.buffers[int(span.buffer_slot)].owner_class)
            if owner == int(ps.BufferOwner.OUTPUT):
                out.append(idx)
                break
    return tuple(sorted(set(out)))


def make_default_bo_bases(
    buffers: Sequence[ps.BufferSlot],
    *,
    base: int = DEFAULT_BO_BASE,
) -> tuple[int, ...]:
    """Return deterministic per-slot space-window offsets (default 0 for every slot).

    R1 `HWTileDesc` operand words are 32-bit offsets relative to the `AddrSpaceID`
    base window bound per buffer slot, so each slot has an independent offset
    domain and no cross-slot non-overlap constraint applies.
    """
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
    """Validate relocations and return `(patched_templates, normalized_bo_bases)`.

    Relocations are validated/applied with the package's real 64-byte
    `HWTileDesc` template bytes (`templates=parsed.templates`).  R1 TILE templates
    use 32-bit `BASE_PLUS_OFFSET` relocs (value = `bo_bases[slot] + bo_byte_offset`,
    rejected by schema on 32-bit overflow); optional `OP_SET_BASE` width-64
    synthetic templates are also handled through the schema relocation path.
    """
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
    """Decode optional `OP_SET_BASE` width-64 pseudo-descriptor templates.

    R1 GEMM packages contain only `TILE` templates; this helper exposes separate
    address-independence checks for synthetic packages that include inline
    `OP_SET_BASE` descriptors (`DescOpcode.OP_SET_BASE`, 64-bit base in the
    `{in_base,weight_base}` word pair, `space_id` in `addr_space_cfg`).
    """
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


def _extract_tile_opcode(hwd: HWTileDesc) -> int:
    return (int(hwd.addr_space_cfg) >> ps.LP_HW_TILE_DESC_OPCODE_SHIFT) & ps.LP_HW_TILE_DESC_OPCODE_MASK


def _extract_tile_space(hwd: HWTileDesc) -> tuple[int, int, int, int]:
    cfg = int(hwd.addr_space_cfg)
    mask = 0x7
    return (
        (cfg >> 0) & mask,
        (cfg >> 3) & mask,
        (cfg >> 6) & mask,
        (cfg >> 9) & mask,
    )


def _slot_space_id(slot: int, *, role: str) -> int:
    idx = int(slot)
    if idx < 0 or idx >= len(BUFFER_SPACE_IDS):
        raise MockPlanRuntimeError(
            f"{role} buffer_slot={idx} has no R1 AddrSpaceID binding (expected 0..{len(BUFFER_SPACE_IDS) - 1})."
        )
    return int(BUFFER_SPACE_IDS[idx])


def _pack_clamp_byte(value: int, out_dtype: int) -> int:
    val = int(value)
    if int(out_dtype) == int(DType.UINT8):
        return max(0, min(255, val)) & 0xFF
    return max(-128, min(127, val)) & 0xFF


def _pack_tile_quant_cfg(params: pp.GemmParams) -> int:
    return (
        (int(params.out_zp) & 0xFF)
        | ((_pack_clamp_byte(int(params.clamp_min), int(params.out_dtype)) & 0xFF) << 8)
        | ((_pack_clamp_byte(int(params.clamp_max), int(params.out_dtype)) & 0xFF) << 16)
    )


def _pack_tile_flags(
    params: pp.GemmParams,
    m_eff: int,
    *,
    asym_w_zp: bool,
) -> int:
    return (
        (1 << 0)  # accum_init
        | (1 << 1)  # accum_out
        | (1 << 2)  # per_channel
        | ((int(HWOpMode.GEMM) & 0x1F) << 3)
        | ((int(params.in_dtype) & 0xF) << 8)
        | ((int(params.w_dtype) & 0xF) << 12)
        | ((int(m_eff) & 0xFF) << 16)
        | ((int(params.out_dtype) & 0xF) << 24)
        | ((1 if asym_w_zp else 0) << 29)
    )


def _pack_tile_addr_space_cfg(
    in_slot: int,
    weight_slot: int,
    epi_slot: int,
    out_slot: int,
) -> int:
    return int(pp.pack_addr_space_word(
        in_space=_slot_space_id(in_slot, role="input"),
        weight_space=_slot_space_id(weight_slot, role="weight"),
        epi_space=_slot_space_id(epi_slot, role="epilogue"),
        out_space=_slot_space_id(out_slot, role="output"),
        in2_space=int(AddrSpaceID.RAW),
        lut_space=int(AddrSpaceID.RAW),
        irq_fence=False,
        op_space_id=0,
        desc_opcode=int(DescOpcode.TILE),
    ))


# Step Preparation & Validation --------------------------------------------------------------------

def _single_span_tensor(
    parsed: ps.ParsedPackage,
    ref: int,
    *,
    role: str,
    step_idx: int,
) -> tuple[int, ps.TensorDesc, ps.MemorySpan]:
    if int(ref) == int(ps.GEMM_TENSOR_REF_NONE):
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] GEMM payload is missing required {role} tensor reference."
        )
    if int(ref) < 0 or int(ref) >= len(parsed.tensors):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] GEMM payload {role} tensor index {ref} out of range."
        )
    tensor = parsed.tensors[int(ref)]
    if len(tensor.spans) != 1:
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] {role} tensor {ref} must have exactly one memory span, "
            f"got {len(tensor.spans)}."
        )
    return int(ref), tensor, tensor.spans[0]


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
    if int(params.m_padded) < int(params.m) or int(params.n_padded) < int(params.n) or int(params.k_padded) < int(params.k):
        raise MockPlanRuntimeError(f"step[{step_idx}] padded dims smaller than logical dims.")
    if int(params.epilogue_record_bytes) != _EPILOGUE_BYTES:
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] unsupported epilogue record size {params.epilogue_record_bytes}."
        )
    if int(params.epilogue_count) < int(params.n):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] epilogue_count {params.epilogue_count} < n {params.n}."
        )
    if int(params.weight_row_stride_bytes) < int(params.k):
        raise MockPlanRuntimeError(f"step[{step_idx}] weight row stride < k.")
    if int(params.weight_bytes) < int(params.n) * int(params.weight_row_stride_bytes):
        raise MockPlanRuntimeError(f"step[{step_idx}] weight_bytes too small for [N, stride].")
    if (int(params.flags) & int(pp.GEMM_PARAMS_FLAG_PER_CHANNEL)) == 0:
        raise MockPlanUnsupportedError(f"step[{step_idx}] requires per-channel GEMM epilogue.")
    if (int(params.flags) & int(pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS)) == 0:
        raise MockPlanUnsupportedError(f"step[{step_idx}] requires canonical row-major weights.")


def _validate_gemm_tensors(
    parsed: ps.ParsedPackage,
    params: pp.GemmParams,
    *,
    input_idx: int,
    input_t: ps.TensorDesc,
    input_sp: ps.MemorySpan,
    weight_idx: int,
    weight_t: ps.TensorDesc,
    weight_sp: ps.MemorySpan,
    output_idx: int,
    output_t: ps.TensorDesc,
    output_sp: ps.MemorySpan,
    epilogue_idx: int,
    epilogue_t: ps.TensorDesc,
    epilogue_sp: ps.MemorySpan,
    step_idx: int,
) -> None:
    m, n, k = int(params.m), int(params.n), int(params.k)

    if int(input_t.dtype) != int(params.in_dtype):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] input tensor dtype {input_t.dtype} != params.in_dtype {params.in_dtype}."
        )
    if int(input_t.layout_kind) not in (int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW)):
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] unsupported input layout_kind {input_t.layout_kind}."
        )
    if int(input_t.valid_m) != m or int(input_t.valid_n) != k:
        raise MockPlanRuntimeError(
            f"step[{step_idx}] input tensor valid shape ({input_t.valid_m},{input_t.valid_n}) != ({m},{k})."
        )
    if int(input_t.row_stride_bytes) < k:
        raise MockPlanRuntimeError(f"step[{step_idx}] input row stride < k.")
    if int(input_sp.byte_len) < m * int(input_t.row_stride_bytes):
        raise MockPlanRuntimeError(f"step[{step_idx}] input span too small for M rows.")

    if int(weight_t.dtype) != int(params.w_dtype):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] weight tensor dtype {weight_t.dtype} != params.w_dtype {params.w_dtype}."
        )
    if int(weight_t.layout_kind) != int(ps.LayoutKind.RAW):
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] unsupported weight layout_kind {weight_t.layout_kind}."
        )
    if int(weight_t.valid_m) != n or int(weight_t.valid_n) != k:
        raise MockPlanRuntimeError(
            f"step[{step_idx}] weight tensor valid shape ({weight_t.valid_m},{weight_t.valid_n}) != ({n},{k})."
        )
    if int(weight_t.row_stride_bytes) != int(params.weight_row_stride_bytes):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] weight row stride {weight_t.row_stride_bytes} != GemmParams "
            f"{params.weight_row_stride_bytes}."
        )
    if int(weight_sp.byte_len) < n * k:
        raise MockPlanRuntimeError(f"step[{step_idx}] weight span too small for [N,K].")

    if int(output_t.dtype) != int(params.out_dtype):
        raise MockPlanRuntimeError(
            f"step[{step_idx}] output tensor dtype {output_t.dtype} != params.out_dtype {params.out_dtype}."
        )
    if int(output_t.layout_kind) not in (int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW)):
        raise MockPlanUnsupportedError(
            f"step[{step_idx}] unsupported output layout_kind {output_t.layout_kind}."
        )
    if int(output_t.valid_m) != m or int(output_t.valid_n) != n:
        raise MockPlanRuntimeError(
            f"step[{step_idx}] output tensor valid shape ({output_t.valid_m},{output_t.valid_n}) != ({m},{n})."
        )
    if int(output_t.row_stride_bytes) < n:
        raise MockPlanRuntimeError(f"step[{step_idx}] output row stride < n.")
    if int(output_sp.byte_len) < m * int(output_t.row_stride_bytes):
        raise MockPlanRuntimeError(f"step[{step_idx}] output span too small for M rows.")

    if int(epilogue_t.row_stride_bytes) != _EPILOGUE_BYTES:
        raise MockPlanRuntimeError(f"step[{step_idx}] epilogue tensor row stride must be 12.")
    if int(epilogue_sp.byte_len) < int(params.epilogue_count) * _EPILOGUE_BYTES:
        raise MockPlanRuntimeError(f"step[{step_idx}] epilogue span too small for records.")


def _tile_geometry(
    params: pp.GemmParams,
    tile_idx: int,
    *,
    where: str,
) -> tuple[int, int, int, int]:
    """Derive frozen tile coordinates/effective shape from GemmParams ordering."""
    n_tiles = int(params.n_tiles)
    if n_tiles <= 0:
        raise MockPlanRuntimeError(f"{where}: invalid n_tiles={n_tiles}.")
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
    if m_eff > 0xFF:
        raise MockPlanUnsupportedError(
            f"{where}: effective M={m_eff} exceeds 8-bit HWTileDesc.flags.m_valid."
        )
    return int(mt), int(nt), int(m_eff), int(n_eff)


def _expected_tile_reloc_fields(
    params: pp.GemmParams,
    in_desc: ps.TensorDesc,
    w_desc: ps.TensorDesc,
    out_desc: ps.TensorDesc,
    epi_desc: ps.TensorDesc,
    tile_idx: int,
    *,
    where: str,
) -> dict[int, tuple[int, int]]:
    """Return expected `{hw_field_offset: (bo_slot, bo_byte_offset)}` for one R1 tile."""
    mt, nt, _m_eff, _n_eff = _tile_geometry(params, tile_idx, where=where)
    in_span = in_desc.spans[0]
    w_span = w_desc.spans[0]
    out_span = out_desc.spans[0]
    epi_span = epi_desc.spans[0]
    tile_m, tile_n = int(params.tile_m), int(params.tile_n)
    in_off = int(in_span.byte_offset) + mt * tile_m * int(in_desc.row_stride_bytes)
    w_off = int(w_span.byte_offset) + nt * tile_n * int(w_desc.row_stride_bytes)
    out_off = (
        int(out_span.byte_offset)
        + mt * tile_m * int(out_desc.row_stride_bytes)
        + nt * tile_n
    )
    epi_off = int(epi_span.byte_offset) + nt * tile_n * _EPILOGUE_BYTES
    return {
        int(pp.HW_TILE_DESC_OFFSET_IN_BASE): (int(in_span.buffer_slot), int(in_off)),
        int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE): (int(w_span.buffer_slot), int(w_off)),
        int(pp.HW_TILE_DESC_OFFSET_EPI_BASE): (int(epi_span.buffer_slot), int(epi_off)),
        int(pp.HW_TILE_DESC_OFFSET_OUT_BASE): (int(out_span.buffer_slot), int(out_off)),
    }


def _validate_hw_tile_desc(
    hwd: HWTileDesc,
    params: pp.GemmParams,
    in_desc: ps.TensorDesc,
    w_desc: ps.TensorDesc,
    out_desc: ps.TensorDesc,
    epi_desc: ps.TensorDesc,
    tile_idx: int,
    *,
    where: str,
    expect_zero_addresses: bool,
) -> tuple[int, int, int, int]:
    """Validate a real 64B `HWTileDesc` against frozen GemmParams/tensor bindings."""
    mt, nt, m_eff, n_eff = _tile_geometry(params, tile_idx, where=where)
    opcode = _extract_tile_opcode(hwd)
    if opcode != int(DescOpcode.TILE):
        raise MockPlanUnsupportedError(
            f"{where}: HWTileDesc opcode {opcode} != TILE ({int(DescOpcode.TILE)}); "
            "only TILE GEMM descriptors are executable in Phase 3A mockplan."
        )
    asym = bool(int(params.flags) & int(pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP))
    exp_flags = _pack_tile_flags(params, m_eff, asym_w_zp=asym)
    if int(hwd.flags) != exp_flags:
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc.flags mismatch: got 0x{int(hwd.flags):08X}, "
            f"expected 0x{exp_flags:08X} (op_mode=GEMM, dtypes, m_valid={m_eff}, asym={int(asym)})."
        )
    exp_quant = _pack_tile_quant_cfg(params)
    if int(hwd.quant_cfg) != exp_quant:
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc.quant_cfg mismatch: got 0x{int(hwd.quant_cfg):08X}, "
            f"expected 0x{exp_quant:08X} (out_zp/clamp vs GemmParams)."
        )
    if int(hwd.in_row_stride) != int(in_desc.row_stride_bytes):
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc.in_row_stride {hwd.in_row_stride} != input row stride "
            f"{in_desc.row_stride_bytes}."
        )
    if int(hwd.out_row_stride) != int(out_desc.row_stride_bytes):
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc.out_row_stride {hwd.out_row_stride} != output row stride "
            f"{out_desc.row_stride_bytes}."
        )
    if int(hwd.k_len) != int(params.k_padded):
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc.k_len {hwd.k_len} != GemmParams.k_padded {params.k_padded}."
        )
    in_span = in_desc.spans[0]
    w_span = w_desc.spans[0]
    epi_span = epi_desc.spans[0]
    out_span = out_desc.spans[0]
    exp_spaces = (
        _slot_space_id(int(in_span.buffer_slot), role="input"),
        _slot_space_id(int(w_span.buffer_slot), role="weight"),
        _slot_space_id(int(epi_span.buffer_slot), role="epilogue"),
        _slot_space_id(int(out_span.buffer_slot), role="output"),
    )
    got_spaces = _extract_tile_space(hwd)
    if got_spaces != exp_spaces:
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc addr_space_cfg operand spaces {got_spaces} != expected "
            f"{exp_spaces} from buffer-slot AddrSpaceID bindings."
        )
    exp_addr = _pack_tile_addr_space_cfg(
        int(in_span.buffer_slot),
        int(w_span.buffer_slot),
        int(epi_span.buffer_slot),
        int(out_span.buffer_slot),
    )
    if int(hwd.addr_space_cfg) != exp_addr:
        raise MockPlanRuntimeError(
            f"{where}: HWTileDesc.addr_space_cfg mismatch: got 0x{int(hwd.addr_space_cfg):08X}, "
            f"expected 0x{exp_addr:08X} (TILE opcode, R1 spaces, unused spaces RAW, no fence)."
        )
    for field_name in (
        "in2_base", "in2_stride", "spatial_cfg", "window_cfg", "pad_zp_cfg", "tile_coord",
    ):
        val = int(getattr(hwd, field_name))
        if val != 0:
            raise MockPlanUnsupportedError(
                f"{where}: HWTileDesc.{field_name}={val} is unsupported for R1 GEMM (expected 0)."
            )
    if expect_zero_addresses:
        for field_name in ("in_base", "weight_base", "epi_base", "out_base"):
            val = int(getattr(hwd, field_name))
            if val != 0:
                raise MockPlanRuntimeError(
                    f"{where}: address-free template placeholder {field_name}={val} must be zero "
                    "before relocation."
                )
    return mt, nt, m_eff, n_eff


def _validate_step_template_relocations(
    parsed: ps.ParsedPackage,
    step: ps.Step,
    step_idx: int,
    params: pp.GemmParams,
    in_desc: ps.TensorDesc,
    w_desc: ps.TensorDesc,
    out_desc: ps.TensorDesc,
    epi_desc: ps.TensorDesc,
    *,
    template_tile_count: int,
) -> None:
    """Validate raw HWTileDesc templates + exact R1 32-bit reloc field coverage."""
    relocs_by_off = {}
    for rel in parsed.relocs:
        relocs_by_off[int(rel.template_byte_offset)] = rel
    for tile_idx in range(int(template_tile_count)):
        where = f"step[{step_idx}] tile[{tile_idx}]"
        tile_off = int(step.template_offset) + tile_idx * _TEMPLATE_BYTES
        raw = parsed.templates[tile_off:tile_off + _TEMPLATE_BYTES]
        if len(raw) != _TEMPLATE_BYTES:
            raise MockPlanRuntimeError(f"{where}: template range out of bounds.")
        try:
            hwd = pp.unpack_hw_tile_desc(raw)
        except ValueError as exc:
            raise MockPlanRuntimeError(f"{where}: invalid HWTileDesc template: {exc}") from exc
        _validate_hw_tile_desc(
            hwd,
            params,
            in_desc,
            w_desc,
            out_desc,
            epi_desc,
            tile_idx,
            where=where,
            expect_zero_addresses=True,
        )
        expected_fields = _expected_tile_reloc_fields(
            params, in_desc, w_desc, out_desc, epi_desc, tile_idx, where=where
        )
        expected_offsets = {tile_off + off for off in expected_fields}
        tile_relocs = [
            rel for rel in parsed.relocs
            if tile_off <= int(rel.template_byte_offset) < tile_off + _TEMPLATE_BYTES
        ]
        got_offsets = {int(rel.template_byte_offset) for rel in tile_relocs}
        if got_offsets != expected_offsets or len(tile_relocs) != len(expected_offsets):
            raise MockPlanRuntimeError(
                f"{where}: relocation field coverage {sorted(got_offsets - tile_off)} != "
                f"expected {sorted(expected_fields)}."
            )
        for field_off, (exp_slot, exp_bo_off) in expected_fields.items():
            abs_off = tile_off + field_off
            rel = relocs_by_off.get(abs_off)
            if rel is None:
                raise MockPlanRuntimeError(f"{where}: missing relocation at template offset {field_off}.")
            if int(rel.width) != int(ps.RelocWidth.W32) or int(rel.kind) != int(ps.RelocKind.BASE_PLUS_OFFSET):
                raise MockPlanRuntimeError(
                    f"{where}: relocation at offset {field_off} must be width=32 BASE_PLUS_OFFSET "
                    f"(got width={rel.width}, kind={rel.kind})."
                )
            if int(rel.flags) != 0:
                raise MockPlanRuntimeError(f"{where}: relocation at offset {field_off} flags must be 0.")
            if int(rel.bo_slot) != int(exp_slot) or int(rel.bo_byte_offset) != int(exp_bo_off):
                raise MockPlanRuntimeError(
                    f"{where}: relocation at offset {field_off} bo ({rel.bo_slot},{rel.bo_byte_offset}) "
                    f"!= expected ({exp_slot},{exp_bo_off})."
                )


def _prepare_step(
    parsed: ps.ParsedPackage,
    idx: int,
    step: ps.Step,
) -> _PreparedStep:
    if int(step.kind) != int(ps.StepKind.COMPUTE_HW):
        raise MockPlanUnsupportedError(
            f"step[{idx}] kind {step.kind} unsupported by Phase 3A mockplan (COMPUTE_HW only)."
        )
    if int(step.engine_id) != int(ps.EngineId.TILE):
        raise MockPlanUnsupportedError(
            f"step[{idx}] engine_id {step.engine_id} unsupported by Phase 3A mockplan (TILE only)."
        )
    if int(step.payload_kind) != int(ps.PayloadKind.GEMM):
        raise MockPlanUnsupportedError(
            f"step[{idx}] payload_kind {step.payload_kind} unsupported by Phase 3A mockplan (GEMM only)."
        )
    if int(step.payload_size) != _GEMM_PAYLOAD_BYTES:
        raise MockPlanRuntimeError(
            f"step[{idx}] GEMM payload_size {step.payload_size} != {_GEMM_PAYLOAD_BYTES}."
        )
    p_off = int(step.payload_offset)
    if p_off + _GEMM_PAYLOAD_BYTES > len(parsed.constants):
        raise MockPlanRuntimeError(f"step[{idx}] ComputePayload range exceeds CONSTANTS.")
    payload = ps.ComputePayload.unpack(parsed.constants[p_off:p_off + _GEMM_PAYLOAD_BYTES])
    if int(payload.op_kind) != int(pp.PAYLOAD_OP_KIND_GEMM):
        raise MockPlanUnsupportedError(
            f"step[{idx}] ComputePayload op_kind {payload.op_kind} != GEMM."
        )
    if int(payload.params_size) != int(pp.GEMM_PARAMS_BYTES):
        raise MockPlanRuntimeError(
            f"step[{idx}] ComputePayload params_size {payload.params_size} != {pp.GEMM_PARAMS_BYTES}."
        )
    par_off = int(payload.params_offset)
    par_size = int(payload.params_size)
    if par_off + par_size > len(parsed.constants):
        raise MockPlanRuntimeError(f"step[{idx}] GemmParams range exceeds CONSTANTS.")
    params = pp.unpack_gemm_params(parsed.constants[par_off:par_off + par_size])
    _validate_gemm_params(params, step_idx=idx)

    pflags = pp.decode_gemm_payload_flags(int(payload.flags))
    if not pflags["per_channel"]:
        raise MockPlanUnsupportedError(f"step[{idx}] requires per-channel payload flag.")
    if not pflags["canonical_weights"]:
        raise MockPlanUnsupportedError(f"step[{idx}] requires canonical weights payload flag.")
    if int(pflags["act_type"]) != int(params.act_type):
        raise MockPlanRuntimeError(
            f"step[{idx}] payload act_type {pflags['act_type']} != GemmParams.act_type {params.act_type}."
        )
    try:
        ActType(int(params.act_type))
    except ValueError as exc:
        raise MockPlanRuntimeError(f"step[{idx}] unknown ActType {params.act_type}.") from exc
    if int(payload.input2_tensor) != int(ps.GEMM_TENSOR_REF_NONE):
        raise MockPlanUnsupportedError(f"step[{idx}] secondary GEMM input is unsupported in R1.")
    if int(payload.lut_tensor) != int(ps.GEMM_TENSOR_REF_NONE):
        raise MockPlanUnsupportedError(f"step[{idx}] LUT tensor is unsupported in R1.")

    in_idx, in_t, in_sp = _single_span_tensor(
        parsed, int(payload.input_tensor), role="input", step_idx=idx
    )
    w_idx, w_t, w_sp = _single_span_tensor(
        parsed, int(payload.weight_tensor), role="weight", step_idx=idx
    )
    out_idx, out_t, out_sp = _single_span_tensor(
        parsed, int(payload.output_tensor), role="output", step_idx=idx
    )
    epi_idx, epi_t, epi_sp = _single_span_tensor(
        parsed, int(payload.epilogue_tensor), role="epilogue", step_idx=idx
    )
    _validate_gemm_tensors(
        parsed,
        params,
        input_idx=in_idx,
        input_t=in_t,
        input_sp=in_sp,
        weight_idx=w_idx,
        weight_t=w_t,
        weight_sp=w_sp,
        output_idx=out_idx,
        output_t=out_t,
        output_sp=out_sp,
        epilogue_idx=epi_idx,
        epilogue_t=epi_t,
        epilogue_sp=epi_sp,
        step_idx=idx,
    )

    in_dtype = _np_dtype_from_code(params.in_dtype, where=f"step[{idx}].in_dtype")
    w_dtype = _np_dtype_from_code(params.w_dtype, where=f"step[{idx}].w_dtype")
    out_dtype = _np_dtype_from_code(params.out_dtype, where=f"step[{idx}].out_dtype")
    del in_dtype, w_dtype, out_dtype  # validated above; execution uses raw byte conversion.

    constants = parsed.constants
    if int(params.weight_offset) + int(params.weight_bytes) > len(constants):
        raise MockPlanRuntimeError(f"step[{idx}] frozen weights range exceeds CONSTANTS.")
    epi_bytes_len = int(params.epilogue_count) * _EPILOGUE_BYTES
    if int(params.epilogue_offset) + epi_bytes_len > len(constants):
        raise MockPlanRuntimeError(f"step[{idx}] frozen epilogue range exceeds CONSTANTS.")
    epi_records = pp.unpack_epilogue_records(
        constants[int(params.epilogue_offset):int(params.epilogue_offset) + epi_bytes_len],
        count=int(params.epilogue_count),
    )
    asym = bool(int(params.flags) & int(pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP)) or any(
        int(r.w_zp) != 0 for r in epi_records
    )

    loop = step.tile_loop
    tpl_size = int(step.template_size)
    if loop.active:
        if int(loop.tile_count) < 1:
            raise MockPlanRuntimeError(f"step[{idx}] tile_loop.tile_count must be >= 1.")
        pipe_depth = int(loop.pipe_depth)
        if pipe_depth < 0:
            raise MockPlanRuntimeError(f"step[{idx}] tile_loop.pipe_depth must be >= 0.")
        expected_tpl_size = int(loop.tile_count) * _TEMPLATE_BYTES
        if tpl_size != expected_tpl_size:
            raise MockPlanRuntimeError(
                f"step[{idx}] active tile_loop requires template_size={expected_tpl_size} "
                f"(tile_count*64), got {tpl_size}."
            )
        tpl_count = int(loop.tile_count)
        implicit_whole = False
        tile_count = int(loop.tile_count)
        if loop.stages:
            stages = tuple((int(s.engine_id), int(s.lag)) for s in loop.stages)
            if not any(
                engine == int(ps.EngineId.TILE) and lag == 0
                for engine, lag in stages
            ):
                raise MockPlanUnsupportedError(
                    f"step[{idx}] active GEMM tile_loop has no TILE lag-0 stage to execute."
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
    else:
        pipe_depth = 0
        if tpl_size == 0:
            tile_count = 1
            tpl_count = 0
            implicit_whole = True
            stages = ((int(ps.EngineId.TILE), 0),)
        else:
            if tpl_size < 0 or tpl_size % _TEMPLATE_BYTES != 0:
                raise MockPlanRuntimeError(
                    f"step[{idx}] template_size {tpl_size} is not a multiple of 64."
                )
            tpl_count = tpl_size // _TEMPLATE_BYTES
            if tpl_count < 1:
                raise MockPlanRuntimeError(f"step[{idx}] template_size too small.")
            tile_count = tpl_count
            implicit_whole = False
            stages = ((int(ps.EngineId.TILE), 0),)
    if not implicit_whole:
        _validate_step_template_relocations(
            parsed,
            step,
            idx,
            params,
            in_t,
            w_t,
            out_t,
            epi_t,
            template_tile_count=tpl_count,
        )

    return _PreparedStep(
        index=idx,
        step=step,
        payload=payload,
        params=params,
        payload_flags=pflags,
        input_tensor_index=in_idx,
        weight_tensor_index=w_idx,
        output_tensor_index=out_idx,
        epilogue_tensor_index=epi_idx,
        epilogue_records=epi_records,
        asym_weight_zp=asym,
        tile_count=tile_count,
        template_tile_count=tpl_count,
        implicit_whole_matrix=implicit_whole,
        stages=stages,
        loop_pipe_depth=pipe_depth,
    )


def _prepare_plan(parsed: ps.ParsedPackage) -> tuple[_PreparedStep, ...]:
    if parsed.constants:
        pp.unpack_constants_header(parsed.constants)
    if not parsed.steps:
        raise MockPlanRuntimeError("Plan contains no steps to execute.")
    return tuple(_prepare_step(parsed, idx, step) for idx, step in enumerate(parsed.steps))


# Dispatch Order & Tile Stage Scheduling ----------------------------------------------------------

def compute_dispatch_waves(
    steps_or_package: Any,
    *,
    force_serial: bool = False,
    dispatch_mode: str = "waves",
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Return `(dependencies, waves, flattened_order)` honoring explicit/implicit waits."""
    if isinstance(steps_or_package, ps.ParsedPackage):
        steps = steps_or_package.steps
    elif isinstance(steps_or_package, ps.Plan):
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
    """Return deterministic `(cycle, stage_index, engine_id, target_tile)` events.

    Stages are rotated mechanically by declared `lag`: at pipeline `cycle`, stage
    `s` with `lag=L` operates on tile `cycle - L` when in `[0, tile_count)`.
    Cycle count covers drain (`tile_count - 1 + max_lag`).  Stage order within a
    cycle is exactly declaration order.
    """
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


# Mechanical GEMM Tile Execution ------------------------------------------------------------------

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
    """Read signed int64 tile rows from a buffer slot using raw bytes + row stride."""
    if slot < 0 or slot >= len(buffers):
        raise MockPlanRuntimeError(f"{where}: buffer_slot={slot} out of range.")
    mem = buffers[slot]
    raw = np.empty((int(rows), int(cols)), dtype=np.uint8)
    for r in range(int(rows)):
        start = int(base_offset) + r * int(row_stride)
        end = start + int(cols)
        if start < 0 or end > len(mem):
            raise MockPlanRuntimeError(
                f"{where}: read [{start},{end}) outside buffer_slot={slot} size {len(mem)}."
            )
        raw[r, :] = np.frombuffer(mem, dtype=np.uint8, count=int(cols), offset=start)
    code = int(dtype_code)
    if code == int(DType.UINT8):
        return raw.astype(np.int64) - 128
    if code == int(DType.INT8):
        return raw.view(np.int8).astype(np.int64)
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
    if slot < 0 or slot >= len(buffers):
        raise MockPlanRuntimeError(f"{where}: buffer_slot={slot} out of range.")
    mem = buffers[slot]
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
    raw = np.empty((rows_i, k), dtype=np.uint8)
    for r in range(rows_i):
        start = base + (row0_i + r) * stride
        end = start + k
        if start < 0 or end > limit or end > len(constants):
            raise MockPlanRuntimeError(f"{where}: weight row {row0_i + r} out of bounds.")
        raw[r, :] = np.frombuffer(constants, dtype=np.uint8, count=k, offset=start)
    code = int(params.w_dtype)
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


def _decode_hw_tile_desc(
    templates: bytes,
    step: ps.Step,
    tile_idx: int,
    *,
    where: str,
) -> HWTileDesc:
    off = int(step.template_offset) + int(tile_idx) * _TEMPLATE_BYTES
    if off < 0 or off + _TEMPLATE_BYTES > len(templates):
        raise MockPlanRuntimeError(f"{where}: template range for tile {tile_idx} out of bounds.")
    try:
        return pp.unpack_hw_tile_desc(templates[off:off + _TEMPLATE_BYTES])
    except ValueError as exc:
        raise MockPlanRuntimeError(f"{where}: invalid HWTileDesc template: {exc}") from exc


def _check_relocated_operand(
    field_name: str,
    actual_value: int,
    bo_bases: Sequence[int],
    exp_slot: int,
    exp_bo_off: int,
    *,
    where: str,
) -> tuple[int, int]:
    base = int(bo_bases[int(exp_slot)])
    expected_value = base + int(exp_bo_off)
    if expected_value > _MAX_U32:
        raise MockPlanRuntimeError(
            f"{where}: relocated {field_name} base+offset 0x{expected_value:X} overflows 32-bit field."
        )
    if int(actual_value) != expected_value:
        raise MockPlanRuntimeError(
            f"{where}: relocated {field_name} field value 0x{int(actual_value):X} != "
            f"bo_bases[{exp_slot}]+offset = 0x{base:X}+0x{int(exp_bo_off):X} = 0x{expected_value:X}."
        )
    return int(exp_slot), int(exp_bo_off)


def _execute_tile(
    parsed: ps.ParsedPackage,
    prepared: _PreparedStep,
    buffers: Sequence[bytearray],
    patched_templates: bytes,
    bo_bases: Sequence[int],
    tile_idx: int,
) -> None:
    idx = prepared.index
    params = prepared.params
    step = prepared.step
    where = f"step[{idx}] tile[{tile_idx}]"
    hwd = _decode_hw_tile_desc(patched_templates, step, tile_idx, where=where)
    in_desc = parsed.tensors[prepared.input_tensor_index]
    w_desc = parsed.tensors[prepared.weight_tensor_index]
    out_desc = parsed.tensors[prepared.output_tensor_index]
    epi_desc = parsed.tensors[prepared.epilogue_tensor_index]
    mt, nt, m_eff, n_eff = _validate_hw_tile_desc(
        hwd,
        params,
        in_desc,
        w_desc,
        out_desc,
        epi_desc,
        tile_idx,
        where=where,
        expect_zero_addresses=False,
    )
    expected_fields = _expected_tile_reloc_fields(
        params, in_desc, w_desc, out_desc, epi_desc, tile_idx, where=where
    )
    in_slot, in_off = _check_relocated_operand(
        "in_base",
        int(hwd.in_base),
        bo_bases,
        *expected_fields[int(pp.HW_TILE_DESC_OFFSET_IN_BASE)],
        where=where,
    )
    w_slot, w_off = _check_relocated_operand(
        "weight_base",
        int(hwd.weight_base),
        bo_bases,
        *expected_fields[int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE)],
        where=where,
    )
    out_slot, out_off = _check_relocated_operand(
        "out_base",
        int(hwd.out_base),
        bo_bases,
        *expected_fields[int(pp.HW_TILE_DESC_OFFSET_OUT_BASE)],
        where=where,
    )
    epi_slot, epi_off = _check_relocated_operand(
        "epi_base",
        int(hwd.epi_base),
        bo_bases,
        *expected_fields[int(pp.HW_TILE_DESC_OFFSET_EPI_BASE)],
        where=where,
    )
    del w_slot, epi_slot, w_off, epi_off  # constant-backed operands read from CONSTANTS below.

    k = int(params.k)
    tile_n = int(params.tile_n)
    x_s = _slice_rows_from_memory(
        buffers,
        in_slot,
        in_off,
        m_eff,
        k,
        int(in_desc.row_stride_bytes),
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
    epi_start = nt * tile_n
    epi_slice = prepared.epilogue_records[epi_start:epi_start + n_eff]
    if len(epi_slice) != n_eff:
        raise MockPlanRuntimeError(f"{where}: insufficient epilogue records.")
    acc = x_s @ w_s.T
    y = _requantize_tile(acc, x_s, params, epi_slice, asym_weight_zp=prepared.asym_weight_zp)
    _write_rows_to_memory(
        buffers,
        out_slot,
        out_off,
        y,
        int(out_desc.row_stride_bytes),
        where=f"{where}.output",
    )


def _execute_whole_matrix(
    parsed: ps.ParsedPackage,
    prepared: _PreparedStep,
    buffers: Sequence[bytearray],
) -> None:
    idx = prepared.index
    params = prepared.params
    m, n, k = int(params.m), int(params.n), int(params.k)
    in_desc = parsed.tensors[prepared.input_tensor_index]
    out_desc = parsed.tensors[prepared.output_tensor_index]
    in_span = in_desc.spans[0]
    out_span = out_desc.spans[0]
    x_s = _slice_rows_from_memory(
        buffers,
        int(in_span.buffer_slot),
        int(in_span.byte_offset),
        m,
        k,
        int(in_desc.row_stride_bytes),
        int(params.in_dtype),
        where=f"step[{idx}].whole_input",
    )
    w_s = _constants_weight_rows(
        parsed.constants,
        params,
        row0=0,
        rows=n,
        where=f"step[{idx}].whole_weights",
    )
    epi_slice = prepared.epilogue_records[:n]
    acc = x_s @ w_s.T
    y = _requantize_tile(acc, x_s, params, epi_slice, asym_weight_zp=prepared.asym_weight_zp)
    _write_rows_to_memory(
        buffers,
        int(out_span.buffer_slot),
        int(out_span.byte_offset),
        y,
        int(out_desc.row_stride_bytes),
        where=f"step[{idx}].whole_output",
    )


def _execute_step(
    parsed: ps.ParsedPackage,
    prepared: _PreparedStep,
    buffers: Sequence[bytearray],
    patched_templates: bytes,
    bo_bases: Sequence[int],
) -> dict[str, Any]:
    idx = prepared.index
    events = tile_stage_events(tile_count=prepared.tile_count, stages=prepared.stages)
    tile_executions = 0
    non_tile_events = 0
    executed_tiles: list[int] = []
    for _cycle, _stage_idx, engine_id, target_tile in events:
        if int(engine_id) != int(ps.EngineId.TILE):
            non_tile_events += 1
            continue
        if prepared.implicit_whole_matrix:
            _execute_whole_matrix(parsed, prepared, buffers)
        else:
            _execute_tile(
                parsed,
                prepared,
                buffers,
                patched_templates,
                bo_bases,
                target_tile,
            )
        tile_executions += 1
        executed_tiles.append(target_tile)
    return {
        "step_index": int(idx),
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


# Buffer Setup & Input/Output Binding -------------------------------------------------------------

def _populate_constant_backed_buffers(
    parsed: ps.ParsedPackage,
    prepared: Sequence[_PreparedStep],
    buffers: Sequence[bytearray],
) -> None:
    if not parsed.constants:
        return
    regions = pp.split_constants_regions(parsed.constants)
    weight_slots: list[int] = []
    epi_slots: list[int] = []
    for ps_step in prepared:
        for span in parsed.tensors[ps_step.weight_tensor_index].spans:
            if int(span.buffer_slot) not in weight_slots:
                weight_slots.append(int(span.buffer_slot))
        for span in parsed.tensors[ps_step.epilogue_tensor_index].spans:
            if int(span.buffer_slot) not in epi_slots:
                epi_slots.append(int(span.buffer_slot))
    params_slots: list[int] = []
    for ps_step in prepared:
        for access in ps_step.step.access:
            slot = int(access.buffer_slot)
            if slot >= len(parsed.buffers):
                continue
            owner = int(parsed.buffers[slot].owner_class)
            if (
                owner == int(ps.BufferOwner.CONSTANT)
                and slot not in weight_slots
                and slot not in epi_slots
                and slot not in params_slots
            ):
                params_slots.append(slot)
    if not params_slots:
        for buf in parsed.buffers:
            slot = int(buf.slot)
            if (
                int(buf.owner_class) == int(ps.BufferOwner.CONSTANT)
                and slot not in weight_slots
                and slot not in epi_slots
                and len(buffers[slot]) == len(regions["params"])
            ):
                params_slots.append(slot)

    def _copy(slot: int, data: bytes, role: str) -> None:
        buf = buffers[int(slot)]
        if len(buf) < len(data):
            raise MockPlanRuntimeError(
                f"buffer_slot={slot} ({role}) size {len(buf)} < constants {role} region {len(data)}."
            )
        buf[:len(data)] = data

    for slot in weight_slots:
        _copy(slot, regions["weights"], "weights")
    for slot in epi_slots:
        _copy(slot, regions["epilogue"], "epilogue")
    for slot in params_slots:
        _copy(slot, regions["params"], "params")


def _write_compact_tensor(
    parsed: ps.ParsedPackage,
    buffers: Sequence[bytearray],
    tensor_idx: int,
    value: Any,
) -> None:
    tensor = parsed.tensors[int(tensor_idx)]
    if len(tensor.spans) != 1:
        raise MockPlanUnsupportedError(
            f"input tensor {tensor_idx} must have exactly one memory span."
        )
    span = tensor.spans[0]
    slot = int(span.buffer_slot)
    if slot < 0 or slot >= len(buffers):
        raise MockPlanRuntimeError(f"input tensor {tensor_idx} span slot out of range.")
    mem = buffers[slot]
    np_dt = _np_dtype_from_code(tensor.dtype, where=f"input tensor {tensor_idx}")
    rows = int(tensor.valid_m)
    cols = int(tensor.valid_n)
    row_stride = int(tensor.row_stride_bytes)
    if rows <= 0 or cols <= 0 or row_stride < cols:
        raise MockPlanRuntimeError(f"input tensor {tensor_idx} has invalid valid shape/stride.")

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw_in = bytes(value)
        compact_len = rows * cols
        span_len = int(span.byte_len)
        if len(raw_in) == span_len and span_len != compact_len:
            start = int(span.byte_offset)
            end = start + span_len
            if start < 0 or end > len(mem):
                raise MockPlanRuntimeError(f"input tensor {tensor_idx} span exceeds buffer.")
            mem[start:end] = raw_in
            return
        if len(raw_in) != compact_len:
            raise MockPlanRuntimeError(
                f"input tensor {tensor_idx} byte length {len(raw_in)} != expected {compact_len} "
                f"(or span length {span_len})."
            )
        arr = np.frombuffer(raw_in, dtype=np_dt, count=rows * cols).reshape(rows, cols)
    else:
        arr = np.asarray(value)
        if arr.size != rows * cols:
            raise MockPlanRuntimeError(
                f"input tensor {tensor_idx} element count {arr.size} != expected {rows * cols} "
                f"(shape {arr.shape}, valid {rows}x{cols})."
            )
        arr = np.ascontiguousarray(arr.reshape(rows, cols), dtype=np_dt)

    raw = arr.view(np.uint8).reshape(rows, cols)
    for r in range(rows):
        start = int(span.byte_offset) + r * row_stride
        end = start + cols
        if start < 0 or end > len(mem):
            raise MockPlanRuntimeError(
                f"input tensor {tensor_idx} row {r} exceeds buffer_slot={slot}."
            )
        mem[start:end] = raw[r].tobytes()


def _bind_inputs(
    parsed: ps.ParsedPackage,
    buffers: Sequence[bytearray],
    inputs: Any,
) -> None:
    input_indices = plan_input_tensor_indices(parsed)
    if not input_indices:
        raise MockPlanRuntimeError("Plan has no tensors backed by BufferOwner.INPUT.")
    mapping: dict[int, Any] = {}
    if isinstance(inputs, Mapping):
        name_to_idx: dict[str, int] = {}
        for idx in input_indices:
            t = parsed.tensors[idx]
            if int(t.name_ref) != int(ps.NAME_REF_NONE) and int(t.name_ref) < len(parsed.names):
                name_to_idx[parsed.names[int(t.name_ref)]] = idx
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
        _write_compact_tensor(parsed, buffers, idx, val)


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
    if int(tensor.layout_kind) not in (int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW)):
        raise MockPlanUnsupportedError(
            f"output tensor {tensor_idx} layout_kind {tensor.layout_kind} unsupported."
        )
    span = tensor.spans[0]
    slot = int(span.buffer_slot)
    if slot < 0 or slot >= len(buffers):
        raise MockPlanRuntimeError(f"output tensor {tensor_idx} span slot out of range.")
    np_dt = _np_dtype_from_code(tensor.dtype, where=f"output tensor {tensor_idx}")
    rows = int(tensor.valid_m)
    cols = int(tensor.valid_n)
    row_stride = int(tensor.row_stride_bytes)
    mem = buffers[slot]
    out = np.empty((rows, cols), dtype=np_dt)
    for r in range(rows):
        start = int(span.byte_offset) + r * row_stride
        end = start + cols
        if start < 0 or end > len(mem):
            raise MockPlanRuntimeError(
                f"output tensor {tensor_idx} row {r} exceeds buffer_slot={slot}."
            )
        out[r, :] = np.frombuffer(mem, dtype=np_dt, count=cols, offset=start)
    return out.reshape(-1).copy()


# Main Execution Entry Points ---------------------------------------------------------------------

def _compute_overlap_potential_ratio(parsed: ps.ParsedPackage) -> float:
    """Static step-level overlap potential ratio (not a hardware overlap measurement)."""
    n = len(parsed.steps)
    total_pairs = n * (n - 1) // 2
    if total_pairs <= 0:
        return 0.0
    closure = ps.effective_dependency_closure(parsed.steps)
    overlappable = sum(
        1 for j in range(n) for i in range(j) if i not in closure[j]
    )
    return float(overlappable) / float(total_pairs)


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
    """Execute a v6 package mechanically and return a `MockPlanResult`.

    `allow_pipelined=True` is a mock/schema-simulator-only opt-in required for
    synthetic packages with `tile_loop.pipe_depth > 0`; it is not a hardware
    capability or overlap claim.
    """
    parsed = load_v6_package(
        package,
        hw_config=hw_config,
        hw_geometry=hw_geometry,
        feature_mask=feature_mask,
        allow_pipelined=allow_pipelined,
        abi_capabilities=abi_capabilities,
    )
    prepared = _prepare_plan(parsed)
    patched_templates, bases = relocate_templates(parsed, bo_bases)
    buffers = [bytearray(int(buf.size)) for buf in parsed.buffers]
    _populate_constant_backed_buffers(parsed, prepared, buffers)
    if inputs is None:
        raise MockPlanRuntimeError("inputs are required to execute a plan.")
    _bind_inputs(parsed, buffers, inputs)

    deps, waves, order = compute_dispatch_waves(
        parsed,
        force_serial=force_serial,
        dispatch_mode=dispatch_mode,
    )
    effective_mode = "serial" if force_serial else str(dispatch_mode).strip().lower()
    completed: set[int] = set()
    step_stats: list[dict[str, Any]] = []
    for wave in waves:
        for step_idx in wave:
            for dep in deps[step_idx]:
                if int(dep) not in completed:
                    raise MockPlanRuntimeError(
                        f"internal dispatch error: step[{step_idx}] dependency {dep} not complete."
                    )
            stats = _execute_step(
                parsed,
                prepared[step_idx],
                buffers,
                patched_templates,
                bases,
            )
            step_stats.append(stats)
            completed.add(int(step_idx))
    if len(completed) != len(parsed.steps):
        raise MockPlanRuntimeError("Not all plan steps were executed.")

    output_indices = plan_output_tensor_indices(parsed)
    if not output_indices:
        raise MockPlanRuntimeError("Plan has no tensors backed by BufferOwner.OUTPUT.")
    out_arrays = tuple(_read_flat_tensor(parsed, buffers, idx) for idx in output_indices)
    output_by_tensor = {int(idx): arr for idx, arr in zip(output_indices, out_arrays)}

    overlap_potential_ratio = _compute_overlap_potential_ratio(parsed)
    metadata: dict[str, Any] = {
        "step_count": len(parsed.steps),
        "tensor_count": len(parsed.tensors),
        "buffer_count": len(parsed.buffers),
        "template_count": int(len(parsed.templates) // _TEMPLATE_BYTES),
        "template_bytes": len(parsed.templates),
        "reloc_count": len(parsed.relocs),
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
        "required_features": int(parsed.required_features),
        "hw_geometry_hash": f"0x{int(parsed.hw_geometry.hash):016X}",
        "allow_pipelined": bool(allow_pipelined or ((int(abi_capabilities) & int(ps.PLAN_CAP_PIPELINED_TILE_LOOP)) != 0)),
        "mock_only": True,
        "hardware_overlap_measured": False,
        "dispatch_semantics": "deterministic_mock_wave_replay_not_hardware_overlap",
        "tile_loop_semantics": "deterministic_mock_stage_replay_not_hardware_pipelining",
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
    del max_k_chunk  # Plan freezes all K/tile geometry; chunking is not runtime-selectable.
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
        self.parsed = load_v6_package(
            package,
            hw_config=hw_config,
            hw_geometry=hw_geometry,
            feature_mask=feature_mask,
            allow_pipelined=allow_pipelined,
            abi_capabilities=abi_capabilities,
        )
        self._prepared = _prepare_plan(self.parsed)
        self.hw_config = hw_config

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
        return run_mock_plan(
            self.package,
            inputs,
            hw_config=self.hw_config,
            bo_bases=bo_bases,
            force_serial=force_serial,
            dispatch_mode=dispatch_mode,
            allow_pipelined=self.allow_pipelined,
            abi_capabilities=self.abi_capabilities,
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


# Synthetic Multi-Step GEMM Plan Helper -----------------------------------------------------------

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
    """Build a deterministic valid synthetic v6 GEMM plan for schedule/tile tests.

    `independent=True` builds `num_steps` independent GEMM steps sharing the same
    input tensor and writing disjoint output tensors (validator-derived waits are
    empty because no accessed buffer interval conflicts).  `independent=False`
    builds a sequential chain where each step consumes the previous step's
    intermediate tensor in the arena buffer and the final step writes the output.
    All steps use the same frozen M/N/K/tile geometry and distinct weights /
    epilogues / params blocks.  `pipe_depth` > 0 sets workspace `copies` and
    (optionally) caller-provided ordered `stage_specs` `(engine_id, lag)`.
    """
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
    act_type_seq = tuple(
        int(act_types[i]) if act_types is not None else int(ActType.NONE)
        for i in range(num_steps)
    )
    if act_types is not None and len(act_types) != num_steps:
        raise ValueError(f"act_types length {len(act_types)} != num_steps {num_steps}.")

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
            recs = _coerce_epilogue_records(epilogues[s], n)
            epilogue_lists.append(recs)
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

    # Buffer slots (mirrors canonical R1 role ordering).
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

    # Activation tensor placements.
    act_row_stride_in = k
    act_row_stride_out = n
    input_span_len = m * act_row_stride_in
    output_span_len = m * act_row_stride_out
    input_offset = 0
    if independent:
        output_offsets = [
            _align_up_int(i * output_span_len, 64) for i in range(num_steps)
        ]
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

    weights_offsets: list[int] = []
    cursor = 0
    for _ in range(num_steps):
        off = _align_up_int(cursor, 64)
        weights_offsets.append(off)
        cursor = off + n * k
    weights_region_size = _align_up_int(cursor, 64)

    epilogue_offsets: list[int] = []
    cursor = 0
    for _ in range(num_steps):
        off = _align_up_int(cursor, 64)
        epilogue_offsets.append(off)
        cursor = off + n * _EPILOGUE_BYTES
    epilogue_region_size = _align_up_int(cursor, 64)

    params_block_bytes = _align_up_int(_GEMM_PAYLOAD_BYTES + int(pp.GEMM_PARAMS_BYTES), 64)
    params_offsets = [i * params_block_bytes for i in range(num_steps)]
    params_region_size = num_steps * params_block_bytes

    weights_region_offset = 64
    epilogue_region_offset = _align_up_int(weights_region_offset + weights_region_size, 64)
    params_region_offset = _align_up_int(epilogue_region_offset + epilogue_region_size, 64)
    aux_region_offset = _align_up_int(params_region_offset + params_region_size, 64)

    # Aux region: float32 activation/weight scales + int8 weight zero points.
    aux_cursor = 0

    def _aux_alloc(size: int, alignment: int = 4) -> int:
        nonlocal aux_cursor
        aux_cursor = _align_up_int(aux_cursor, alignment)
        off = aux_cursor
        aux_cursor += int(size)
        return off

    # Activation scale refs: input + all output tensors in activation order.
    act_scale_rel: dict[str, int] = {}
    act_scale_rel["input"] = _aux_alloc(4, 4)
    for i in range(num_steps):
        act_scale_rel[f"out_{i}"] = _aux_alloc(4, 4)
    w_scale_rel: list[int] = []
    w_zp_rel: list[int] = []
    for _ in range(num_steps):
        w_scale_rel.append(_aux_alloc(4 * n, 4))
        w_zp_rel.append(_aux_alloc(n, 4))
    aux_size = _align_up_int(aux_cursor, 64)
    constants_total = _align_up_int(aux_region_offset + aux_size, 64)

    constants = bytearray(constants_total)
    aux = bytearray(aux_size)
    for name, rel in act_scale_rel.items():
        aux[rel:rel + 4] = np.float32(1.0).tobytes()
    for i in range(num_steps):
        aux[w_scale_rel[i]:w_scale_rel[i] + 4 * n] = np.full((n,), 1.0, dtype=np.float32).tobytes()
        wzp_bytes = np.asarray(
            [int(r.w_zp) for r in epilogue_lists[i][:n]], dtype=np.int8
        ).tobytes()
        aux[w_zp_rel[i]:w_zp_rel[i] + n] = wzp_bytes
        constants[weights_region_offset + weights_offsets[i]:
                  weights_region_offset + weights_offsets[i] + n * k] = _array_raw_bytes(weight_arrays[i])
        epi_raw = pp.pack_epilogue_records(epilogue_lists[i])
        constants[epilogue_region_offset + epilogue_offsets[i]:
                  epilogue_region_offset + epilogue_offsets[i] + len(epi_raw)] = epi_raw
    constants[aux_region_offset:aux_region_offset + aux_size] = aux

    constants_header = pp.ConstantsHeader(
        magic=pp.CONSTANTS_MAGIC,
        version=pp.CONSTANTS_VERSION,
        layer_count=num_steps,
        weights_offset=weights_region_offset,
        weights_size=weights_region_size,
        epilogue_offset=epilogue_region_offset,
        epilogue_size=epilogue_region_size,
        params_offset=params_region_offset,
        params_size=params_region_size,
        aux_offset=aux_region_offset,
        aux_size=aux_size,
        total_size=constants_total,
    )
    constants[0:pp.CONSTANTS_HEADER_BYTES] = pp.pack_constants_header(constants_header)

    # Tensor descriptors.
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
            scale_ref=aux_region_offset + act_scale_rel["input"],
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
                scale_ref=aux_region_offset + w_scale_rel[step_i],
                scale_count=n,
                zp_ref=aux_region_offset + w_zp_rel[step_i],
            ),
            source_op_index=step_i,
            name_ref=_name_ref(f"{name_tag}.weight"),
            dims=(n, k),
            elem_strides=(k, 1),
            byte_strides=(k, 1),
            spans=(ps.MemorySpan(
                buffer_slot=slot_weights,
                byte_offset=weights_offsets[step_i],
                byte_len=n * k,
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
                byte_len=n * _EPILOGUE_BYTES,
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
                scale_ref=aux_region_offset + act_scale_rel[out_scale_key],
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
        if independent:
            step_in_tensor_idx.append(0)
        elif step_i == 0:
            step_in_tensor_idx.append(0)
        else:
            step_in_tensor_idx.append(intermediate_tensor_indices[step_i - 1])

    # Build steps, payloads, params, templates, relocs.
    templates = bytearray()
    relocs: list[ps.Reloc] = []
    draft_steps: list[ps.Step] = []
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

        payload_flags = pp.make_gemm_payload_flags(
            per_channel=True,
            canonical_weights=True,
            act_type=act_type_seq[step_i],
        )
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
            weight_offset=int(weights_region_offset + weights_offsets[step_i]),
            weight_bytes=int(n * k),
            weight_row_stride_bytes=int(k),
            epilogue_offset=int(epilogue_region_offset + epilogue_offsets[step_i]),
            epilogue_count=int(n),
            epilogue_record_bytes=int(_EPILOGUE_BYTES),
            weight_scale_ref=int(aux_region_offset + w_scale_rel[step_i]),
            weight_scale_count=int(n),
            weight_zp_ref=int(aux_region_offset + w_zp_rel[step_i]),
            weight_zp_count=int(n),
            in_scale_ref=int(aux_region_offset + act_scale_rel[in_scale_key]),
            out_scale_ref=int(aux_region_offset + act_scale_rel[f"out_{step_i}"]),
        )
        params_bytes = gparams.pack()
        if len(params_bytes) != int(pp.GEMM_PARAMS_BYTES):
            raise AssertionError("GemmParams packing length mismatch.")
        payload_offset = params_region_offset + params_offsets[step_i]
        params_offset = payload_offset + _GEMM_PAYLOAD_BYTES
        constants[payload_offset:payload_offset + _GEMM_PAYLOAD_BYTES] = b"\x00" * _GEMM_PAYLOAD_BYTES
        constants[params_offset:params_offset + len(params_bytes)] = params_bytes
        payload = ps.ComputePayload(
            op_kind=int(pp.PAYLOAD_OP_KIND_GEMM),
            flags=int(payload_flags),
            input_tensor=int(in_idx),
            input2_tensor=int(ps.GEMM_TENSOR_REF_NONE),
            weight_tensor=int(w_idx),
            output_tensor=int(out_idx),
            epilogue_tensor=int(e_idx),
            lut_tensor=int(ps.GEMM_TENSOR_REF_NONE),
            params_offset=int(params_offset),
            params_size=int(pp.GEMM_PARAMS_BYTES),
        )
        constants[payload_offset:payload_offset + _GEMM_PAYLOAD_BYTES] = payload.pack()

        step_template_offset = len(templates)
        addr_space_cfg = _pack_tile_addr_space_cfg(
            int(in_sp.buffer_slot),
            int(w_sp.buffer_slot),
            int(e_sp.buffer_slot),
            int(out_sp.buffer_slot),
        )
        quant_cfg = _pack_tile_quant_cfg(gparams)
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
                    in_row_stride=int(in_t.row_stride_bytes),
                    out_row_stride=int(out_t.row_stride_bytes),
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
                w_off = int(w_sp.byte_offset) + nt * int(tile_n) * int(w_t.row_stride_bytes)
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
            accesses.append(ps.Access(buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.READ), byte_offset=int(span.byte_offset), byte_len=int(span.byte_len)))
        for span in w_t.spans:
            accesses.append(ps.Access(buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.READ), byte_offset=int(span.byte_offset), byte_len=int(span.byte_len)))
        for span in e_t.spans:
            accesses.append(ps.Access(buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.READ), byte_offset=int(span.byte_offset), byte_len=int(span.byte_len)))
        accesses.append(ps.Access(
            buffer_slot=slot_params,
            mode=int(ps.AccessMode.READ),
            byte_offset=int(params_offsets[step_i]),
            byte_len=int(_GEMM_PAYLOAD_BYTES + int(pp.GEMM_PARAMS_BYTES)),
        ))
        for span in out_t.spans:
            accesses.append(ps.Access(buffer_slot=int(span.buffer_slot), mode=int(ps.AccessMode.WRITE), byte_offset=int(span.byte_offset), byte_len=int(span.byte_len)))
        def _stage_accesses(s_idx: int) -> tuple[ps.Access, ...]:
            copy_idx = int(s_idx % copies) if len(stages_in) > 1 else 0
            return tuple(
                replace(a, flags=copy_idx) for a in accesses
            )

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

    buffer_sizes = {
        slot_input: _align_up_int(input_span_len, 64),
        slot_weights: int(weights_region_size),
        slot_epilogue: int(epilogue_region_size),
        slot_params: int(params_region_size),
        slot_arena: _align_up_int((max(arena_offset_list) + output_span_len) if arena_offset_list else 0, 64),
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
    plan = ps.Plan(
        tensors=tuple(tensors),
        steps=steps,
        buffers=buffers,
        relocs=tuple(relocs),
        names=tuple(names_list),
        templates=bytes(templates),
        constants=bytes(constants),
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
    """Return a rebuilt v6 package with declarative `tile_loop.pipe_depth` changed.

    The helper is a schema/mock-simulator test utility: it parses the source
    package allowing existing pipelined loops for editing, preserves payloads,
    real `HWTileDesc` templates (which have no `pipe_depth` word), step order,
    dependencies/waits and stage order/lags unless `stages` is explicitly
    provided.  Stage access `flags` low byte stores the workspace copy index;
    buffer `copies` are raised for stage-accessed slots as needed.  A returned
    package with `pipe_depth > 0` is still schema-only: loading/executing it
    requires explicit `allow_pipelined=True` (no hardware pipelining claim).
    """
    parsed = load_v6_package(package, allow_pipelined=True)
    new_depth = int(pipe_depth)
    if new_depth < 0 or new_depth > int(ps.LP_MAX_PIPE_DEPTH):
        raise ValueError(f"pipe_depth {new_depth} out of range [0,{ps.LP_MAX_PIPE_DEPTH}].")
    copies_overrides = (
        {int(k): int(v) for k, v in buffer_copies.items()}
        if buffer_copies is not None else {}
    )

    # Pass 1: build requested/existing stage lists per active step.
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

    # Pass 2: workspace copies for stage-accessed slots (copy index compatibility).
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

    # Pass 3: rebuild steps with updated loop depth and stage copy-index flags.
    new_steps: list[ps.Step] = []
    for step, stage_list, provided_new in per_step_stages:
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
