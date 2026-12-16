#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Explicit deterministic ``layout_normalize`` pass for Phase 3A R1 GEMM graphs.

The pass consumes a canonical ``GraphIR`` plus its existing ``LoweredProgram``
(backend-agnostic lowering metadata) and freezes every layout/stride/tail/quant
decision into canonical ``lp_tensor_desc_t`` / ``lp_quant_desc_t`` descriptors,
memory spans, buffer slots, and a deterministic ``CONSTANTS`` section layout.

Scope for Phase 3A R1:
  * GEMM-only graphs with INT8/UINT8 activations and INT8/UINT8 per-channel weights;
  * canonical compact row-major (``LayoutKind.RAW``) tensors by default, with
    optional padded-row normalization (``LayoutKind.PADDED_ROW``) via
    ``padded_row_align_bytes``;
  * rejects non-GEMM operators, W4/group-quant/fused-LUT layers, multi-operand
    layers, CPU-fallback lowering, and unsupported layout flags cleanly with
    ``LayoutNormalizeError`` (Phase 4 expands full operator coverage).

The pass is pure and deterministic: no global state, no dynamic hooks/callbacks,
and no imports of driver/adapters/test/software modules. For every activation,
weight, and epilogue tensor it freezes:
  ``dims``, ``elem_strides``, ``byte_strides``, ``row_stride_bytes``,
  ``offset_bytes``, ``valid_m``/``valid_n``/``valid_k``, ``dtype``,
  ``layout_kind``, ``quant`` (mode/zero_point/scale_ref/scale_count/zp_ref),
  ``flags``, ``spans``, ``source_op_index``, and ``name_ref``.

Frozen constants layout (see ``compiler.plan_payload`` for the byte-exact
structures and pack/unpack helpers)::

    [0, 64)                     ConstantsHeader ("LCP1", version 1)
    [weights_offset, +size)     canonical row-major INT8/UINT8 weights [N, K]
    [epilogue_offset, +size)    per-channel 12-byte EpilogueRecord arrays
    [params_offset, +size)      per-step block: 32B ComputePayload placeholder
                                + 128B GemmParams (64B-aligned blocks)
    [aux_offset, +size)         float32 activation/weight scales + int8 weight zps

The first 32 bytes of each params block are left zero for ``plan_builder`` to
fill with the canonical ``lp_compute_payload_t``; all other bytes are complete
and deterministic. ``GemmParams`` records carry absolute ``CONSTANTS`` offsets
for weights/epilogue/scale/zp data and frozen tile partition geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import struct

import numpy as np

from litenpu.common import (
    ActType,
    DType,
    HardwareConfig,
    LayerFlags,
    OpType,
    align_up,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler.lowering import LoweredProgram


# Public Buffer Slot Map ---------------------------------------------------------------------------

BUFFER_SLOT_INPUT = 0
BUFFER_SLOT_WEIGHTS = 1
BUFFER_SLOT_EPILOGUE = 2
BUFFER_SLOT_PARAMS = 3
BUFFER_SLOT_ARENA = 4
BUFFER_SLOT_OUTPUT = 5
BUFFER_SLOT_COUNT = 6
BUFFER_ROLES: tuple[str, ...] = ("input", "weights", "epilogue", "params", "arena", "output")
# Deterministic real `AddrSpaceID` binding per buffer slot (from `plan_payload.BUFFER_ROLE_SPACE_IDS`):
# input->INPUT(3), weights->WEIGHTS(1), epilogue->LUT(6), params->AUX_KV(5), arena->ARENA(2), output->OUTPUT(4).
BUFFER_SPACE_IDS: tuple[int, ...] = tuple(
    int(pp.BUFFER_ROLE_SPACE_IDS[role]) for role in BUFFER_ROLES
)
BUFFER_ALIGNMENT_BYTES = 64

COMPUTE_PAYLOAD_BYTES = int(ps.LP_COMPUTE_PAYLOAD_BYTES) if hasattr(ps, "LP_COMPUTE_PAYLOAD_BYTES") else 32
PARAMS_BLOCK_BYTES = align_up(COMPUTE_PAYLOAD_BYTES + pp.GEMM_PARAMS_BYTES, BUFFER_ALIGNMENT_BYTES)


class LayoutNormalizeError(ValueError):
    """Raised when a graph uses layouts/operators outside Phase 3A R1 coverage."""


@dataclass(frozen=True)
class NormalizedLayer:
    """Frozen normalized metadata for one GEMM layer (all offsets frozen at compile time)."""

    layer_index: int
    source_op_index: int
    name: str
    name_ref: int
    tensor_name: str
    weight_name: str
    epilogue_name: str
    input_tensor_index: int
    weight_tensor_index: int
    epilogue_tensor_index: int
    output_tensor_index: int
    m: int
    n: int
    k: int
    m_padded: int
    n_padded: int
    k_padded: int
    m_tiles: int
    n_tiles: int
    k_tiles: int
    tile_count: int
    tile_m: int
    tile_n: int
    tile_k: int
    simd_k: int
    in_dtype: int
    w_dtype: int
    out_dtype: int
    act_type: int
    in_zp: int
    out_zp: int
    clamp_min: int
    clamp_max: int
    payload_flags: int
    payload_offset: int
    params_offset: int
    payload_buffer_offset: int
    params_buffer_offset: int
    weight_offset: int
    weight_constants_offset: int
    weight_bytes: int
    weight_row_stride_bytes: int
    weight_scale_ref: int
    weight_scale_count: int
    weight_zp_ref: int
    weight_zp_count: int
    epilogue_offset: int
    epilogue_constants_offset: int
    epilogue_count: int
    epilogue_bytes: int
    in_scale_ref: int
    out_scale_ref: int
    gemm_params: pp.GemmParams


@dataclass(frozen=True)
class NormalizedLayout:
    """Canonical normalized tensor/buffer/quant/constants layout for a GEMM graph."""

    graph_name: str
    hw_config: HardwareConfig
    hw_geometry: ps.HwGeometry
    required_features: int
    layers: tuple[NormalizedLayer, ...]
    tensors: tuple[ps.TensorDesc, ...]
    tensor_names: tuple[str, ...]
    tensor_roles: tuple[str, ...]
    input_tensor_indices: tuple[int, ...]
    output_tensor_indices: tuple[int, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    buffers: tuple[ps.BufferSlot, ...]
    buffer_roles: tuple[str, ...]
    names: tuple[str, ...]
    constants: bytes
    constants_header: pp.ConstantsHeader
    arena_bytes: int
    workspace_bytes: int
    total_tile_count: int


# Internal Helpers ---------------------------------------------------------------------------------

def _align(value: int, alignment: int = BUFFER_ALIGNMENT_BYTES) -> int:
    return align_up(int(value), int(alignment))


def _truncate_utf8(name: Any, fallback: str, max_bytes: int = 64) -> str:
    raw_name = "" if name is None else str(name)
    if not raw_name:
        raw_name = fallback
    if "\x00" in raw_name:
        raise LayoutNormalizeError(f"Tensor/layer name contains NUL byte: {raw_name!r}.")
    raw = raw_name.encode("utf-8")
    if len(raw) <= max_bytes:
        return raw_name
    clipped = raw[:max_bytes].decode("utf-8", errors="ignore")
    return clipped if clipped else fallback


class _NameTable:
    """Deterministic deduplicating UTF-8 name table (<=64 encoded bytes per entry)."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self._index: dict[str, int] = {}

    def add(self, raw_name: Any, fallback: str) -> int:
        name = _truncate_utf8(raw_name, fallback)
        if name in self._index:
            return self._index[name]
        idx = len(self.names)
        self.names.append(name)
        self._index[name] = idx
        return idx


@dataclass(frozen=True)
class _ActivationInfo:
    name: str
    rows: int
    cols: int
    dtype: DType
    scale_f32: np.float32
    zero_point: int
    source_op_index: int
    role: str


def _as_broadcast_vector(value: Any, length: int, name: str, dtype: Any) -> np.ndarray:
    if value is None:
        raise LayoutNormalizeError(f"GEMM layer is missing required field {name}.")
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        arr = np.full((length,), arr, dtype=dtype)
    else:
        arr = arr.reshape(-1)
        if arr.size == 1:
            arr = np.full((length,), arr[0], dtype=dtype)
        elif arr.size != length:
            raise LayoutNormalizeError(
                f"GEMM layer field {name} has {arr.size} entries; expected 1 or {length}."
            )
    if arr.shape != (length,):
        arr = np.broadcast_to(arr, (length,)).copy()
    return arr


def _float32_scalar(value: Any, name: str) -> np.float32:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size != 1:
        raise LayoutNormalizeError(f"{name} must be scalar for R1 GEMM layers, got shape {arr.shape}.")
    val = np.float32(arr[0])
    if not np.isfinite(float(val)):
        raise LayoutNormalizeError(f"{name} must be finite, got {val!r}.")
    return val


def _reconstruct_weight_scales(
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    in_scale: float,
    out_scale: float,
) -> np.ndarray:
    """Reconstruct canonical positive float32 weight scales from frozen requant multipliers.

    ``LayerIR`` for 8-bit GEMMs retains the precomputed fixed-point requantization
    multipliers (``mult_i32``/``rshift_u8``) rather than the original float32 weight
    scale vector.  ``M = (in_scale * w_scale) / out_scale`` is represented as
    ``mult_i32 / 2**rshift_u8``; we invert that relation deterministically so the
    canonical weight ``QuantDesc`` has a finite positive scale per channel consistent
    with the exact integer requantization parameters stored in the epilogue records.
    """
    n = int(mult_i32.size)
    out = np.zeros((n,), dtype=np.float32)
    in_s = float(in_scale)
    out_s = float(out_scale)
    if in_s <= 0.0 or out_s <= 0.0:
        raise LayoutNormalizeError(
            f"GEMM activation scales must be positive, got in_scale={in_s}, out_scale={out_s}."
        )
    for i in range(n):
        m_i64 = int(mult_i32[i])
        sh = int(rshift_u8[i])
        eff = float(np.ldexp(float(m_i64), -sh)) if sh > 0 else float(m_i64)
        scale = (eff * out_s) / in_s
        if not np.isfinite(scale) or scale < 0.0:
            raise LayoutNormalizeError(f"Reconstructed weight scale invalid at channel {i}: {scale!r}.")
        out[i] = np.float32(scale)
    return out


def _activation_from_tensor_ir(
    t: TensorIR,
    *,
    source_op_index: int,
    role: str,
) -> _ActivationInfo:
    h, w, c = (int(t.shape_nhwc[0]), int(t.shape_nhwc[1]), int(t.shape_nhwc[2]))
    if h <= 0 or w <= 0 or c <= 0:
        raise LayoutNormalizeError(f"Tensor '{t.name}' has non-positive shape {(h, w, c)}.")
    dtype = DType(int(t.dtype))
    if dtype not in (DType.INT8, DType.UINT8):
        raise LayoutNormalizeError(
            f"Tensor '{t.name}' dtype {dtype.name} unsupported in Phase 3A R1 (INT8/UINT8 only)."
        )
    scale = _float32_scalar(t.scale, f"tensor[{t.name}].scale")
    return _ActivationInfo(
        name=str(t.name),
        rows=h * w,
        cols=c,
        dtype=dtype,
        scale_f32=scale,
        zero_point=int(t.zero_point),
        source_op_index=int(source_op_index),
        role=role,
    )


def _activation_from_layer_output(layer: LayerIR, layer_index: int) -> _ActivationInfo:
    out_dtype = DType(int(layer.out_dtype))
    if out_dtype not in (DType.INT8, DType.UINT8):
        raise LayoutNormalizeError(
            f"Layer '{layer.name}' output dtype {out_dtype.name} unsupported in Phase 3A R1."
        )
    rows = int(layer.out_h) * int(layer.out_w)
    cols = int(layer.out_c)
    if rows <= 0 or cols <= 0:
        raise LayoutNormalizeError(
            f"Layer '{layer.name}' has invalid output shape ({layer.out_h},{layer.out_w},{layer.out_c})."
        )
    return _ActivationInfo(
        name=str(layer.output),
        rows=rows,
        cols=cols,
        dtype=out_dtype,
        scale_f32=_float32_scalar(layer.out_scale, f"layer[{layer.name}].out_scale"),
        zero_point=int(layer.out_zp),
        source_op_index=int(layer_index),
        role="activation",
    )


def _validate_layer(
    layer: LayerIR,
    desc: Any,
    hw_config: HardwareConfig,
    layer_index: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Validate one R1 GEMM layer/lowered descriptor and return frozen geometry facts."""
    lname = str(layer.name)
    if layer.op_type != OpType.GEMM:
        raise LayoutNormalizeError(
            f"Layer '{lname}' uses unsupported op {OpType(layer.op_type).name}; "
            "Phase 3A R1 layout_normalize supports GEMM-only graphs (Phase 4 expands coverage)."
        )
    if len(layer.inputs) != 1:
        raise LayoutNormalizeError(
            f"Layer '{lname}' has {len(layer.inputs)} inputs; R1 GEMM supports exactly 1 input."
        )
    if layer.fused_lut or layer.pre_lut_dtype is not None:
        raise LayoutNormalizeError(
            f"Layer '{lname}' uses fused LUT activation; unsupported in Phase 3A R1."
        )
    if int(layer.group_size) != 0:
        raise LayoutNormalizeError(
            f"Layer '{lname}' uses group_size={layer.group_size}; W4/group quantization is unsupported in Phase 3A R1."
        )
    if DType(int(layer.in_dtype)) not in (DType.INT8, DType.UINT8):
        raise LayoutNormalizeError(f"Layer '{lname}' input dtype must be INT8/UINT8.")
    if DType(int(layer.w_dtype)) not in (DType.INT8, DType.UINT8):
        raise LayoutNormalizeError(
            f"Layer '{lname}' weight dtype {DType(int(layer.w_dtype)).name} unsupported in Phase 3A R1."
        )
    if DType(int(layer.out_dtype)) not in (DType.INT8, DType.UINT8):
        raise LayoutNormalizeError(f"Layer '{lname}' output dtype must be INT8/UINT8.")
    try:
        ActType(int(layer.act_type))
    except ValueError as exc:
        raise LayoutNormalizeError(f"Layer '{lname}' has unknown ActType {layer.act_type}.") from exc

    if desc is None or int(desc.op_type) != int(OpType.GEMM):
        raise LayoutNormalizeError(
            f"Lowered descriptor for layer '{lname}' is not GEMM; unsupported in Phase 3A R1."
        )
    desc_flags = int(desc.flags)
    # Legacy lowering layout flags (STRIDED/PAD64/TILE_BLOCKED/IM2COL) describe the old
    # v5 runtime arena decisions; layout_normalize normalizes them away into fresh canonical
    # v6 descriptors/buffers and never leaves runtime layout-flag interpretation. Flags that
    # require genuinely unsupported semantics (LUT fusion, W4 group-quant, spatial im2col,
    # dynamic BMM, in-place aliasing) are rejected cleanly.
    layout_flags = int(
        LayerFlags.STRIDED_IN
        | LayerFlags.STRIDED_OUT
        | LayerFlags.PAD64_IN
        | LayerFlags.PAD64_OUT
        | LayerFlags.TILE_BLOCKED_IN
        | LayerFlags.TILE_BLOCKED_OUT
        | LayerFlags.IM2COL_NEEDED
    )
    allowed_flags = int(
        LayerFlags.HW_ACCELERATED
        | LayerFlags.PER_CHANNEL_REQ
        | LayerFlags.ASYM_WEIGHT_ZP
    ) | layout_flags
    disallowed = desc_flags & ~allowed_flags
    if disallowed:
        raise LayoutNormalizeError(
            f"Layer '{lname}' lowered flags 0x{desc_flags:04X} include unsupported bits "
            f"0x{disallowed:04X} (FUSED_LUT/GROUP_QUANT/SPATIAL_IM2COL/BROADCAST_IN2/TRANSPOSE_B/IN_PLACE_ALIAS)."
        )
    if not (desc_flags & int(LayerFlags.HW_ACCELERATED)):
        raise LayoutNormalizeError(
            f"Layer '{lname}' is not HW-accelerated under {hw_config.features_expr}; "
            "CPU fallback plans are unsupported in Phase 3A R1."
        )
    if not (desc_flags & int(LayerFlags.PER_CHANNEL_REQ)):
        raise LayoutNormalizeError(
            f"Layer '{lname}' lacks per-channel epilogue required for R1 GEMM."
        )

    m = int(layer.out_h) * int(layer.out_w)
    n = int(layer.out_c)
    k = int(layer.in_c)
    if m <= 0 or n <= 0 or k <= 0:
        raise LayoutNormalizeError(f"Layer '{lname}' has invalid GEMM dims M={m}, N={n}, K={k}.")
    if int(layer.in_h) * int(layer.in_w) != m:
        raise LayoutNormalizeError(
            f"Layer '{lname}' input rows {layer.in_h * layer.in_w} != output rows M={m}; unsupported GEMM shape."
        )
    tm, tn, tk = int(hw_config.tile_m), int(hw_config.tile_n), int(hw_config.tile_k)
    m_padded = _align(m, tm)
    n_padded = _align(n, tn)
    k_padded = _align(k, tk)
    if (
        int(desc.m_padded) != m_padded
        or int(desc.n_padded) != n_padded
        or int(desc.k_padded) != k_padded
    ):
        raise LayoutNormalizeError(
            f"Layer '{lname}' lowered geometry ({desc.m_padded},{desc.n_padded},{desc.k_padded}) "
            f"does not match frozen HW tile alignment ({m_padded},{n_padded},{k_padded})."
        )
    if int(desc.clamp_min) != int(layer.clamp_min) or int(desc.clamp_max) != int(layer.clamp_max):
        raise LayoutNormalizeError(f"Layer '{lname}' lowered clamp bounds differ from GraphIR layer.")
    if int(desc.in_zp) != int(layer.in_zp) or int(desc.out_zp) != int(layer.out_zp):
        raise LayoutNormalizeError(f"Layer '{lname}' lowered zero points differ from GraphIR layer.")
    if int(desc.in_c) != k or int(desc.out_c) != n or int(desc.out_h) * int(desc.out_w) != m:
        raise LayoutNormalizeError(
            f"Layer '{lname}' lowered logical dims ({desc.in_c}->{desc.out_h}x{desc.out_w}x{desc.out_c}) "
            f"do not match GraphIR GEMM dims (M={m}, N={n}, K={k})."
        )
    if int(desc.w_dtype) != int(layer.w_dtype) or int(desc.in_dtype) != int(layer.in_dtype):
        raise LayoutNormalizeError(f"Layer '{lname}' lowered dtypes differ from GraphIR layer.")

    weights = layer.weights_nhwc_i8
    if weights is None:
        raise LayoutNormalizeError(f"Layer '{lname}' is missing canonical weights.")
    w_arr = np.asarray(weights)
    if w_arr.ndim != 2 or tuple(w_arr.shape) != (n, k):
        raise LayoutNormalizeError(
            f"Layer '{lname}' weights shape {tuple(w_arr.shape)} != expected [N,K]=({n},{k})."
        )
    if w_arr.dtype not in (np.int8, np.uint8):
        raise LayoutNormalizeError(
            f"Layer '{lname}' weights dtype {w_arr.dtype} must be int8/uint8 byte pattern."
        )
    return m, n, k, m_padded, n_padded, k_padded, layer_index, int(desc.flags)


# Public Pass --------------------------------------------------------------------------------------

def layout_normalize(
    graph_ir: GraphIR,
    lowered: LoweredProgram,
    *,
    padded_row_align_bytes: int | None = None,
) -> NormalizedLayout:
    """Canonical deterministic layout/quant/constants freeze pass for R1 GEMM graphs.

    Parameters
    ----------
    graph_ir:
        Canonical quantized GraphIR extracted by the existing frontend.
    lowered:
        Existing lowered program produced by ``lower_graph_ir`` with the target
        ``HardwareConfig``; its hardware geometry and required feature mask are used
        as frozen compilation inputs.
    padded_row_align_bytes:
        Optional positive power-of-two byte alignment for canonical activation row
        strides. ``None`` (R1 default) freezes compact row-major ``RAW`` layouts.
        When set, activation rows use ``PADDED_ROW`` with ``row_stride_bytes``
        aligned up to this byte boundary (weights always remain canonical compact
        row-major ``[N, K]``).

    Returns
    -------
    NormalizedLayout
        Immutable canonical tensors, buffers, names, constants bytes, and per-layer
        frozen geometry/offset records. Raises ``LayoutNormalizeError`` for any
        operator/layout outside Phase 3A R1 coverage.
    """
    if not isinstance(graph_ir, GraphIR):
        raise TypeError(f"graph_ir must be GraphIR, got {type(graph_ir).__name__}.")
    if not isinstance(lowered, LoweredProgram):
        raise TypeError(f"lowered must be LoweredProgram, got {type(lowered).__name__}.")
    hw_config = lowered.hw_config
    hw_config.validate()
    required_features = int(lowered.required_features)
    if (required_features & ~int(hw_config.feature_mask)) != 0:
        raise LayoutNormalizeError(
            f"Lowered program requires features 0x{required_features:X} outside target mask "
            f"0x{int(hw_config.feature_mask):X}."
        )
    if padded_row_align_bytes is not None:
        align = int(padded_row_align_bytes)
        if align <= 0 or (align & (align - 1)) != 0:
            raise LayoutNormalizeError(
                f"padded_row_align_bytes must be a positive power of two, got {padded_row_align_bytes!r}."
            )
    else:
        align = None

    layers = list(graph_ir.layers)
    if not layers:
        raise LayoutNormalizeError("GraphIR contains no layers; R1 requires at least one GEMM layer.")
    descs = list(lowered.layer_descs)
    if len(descs) != len(layers):
        raise LayoutNormalizeError(
            f"Lowered program has {len(descs)} descriptors for {len(layers)} GraphIR layers; "
            "Phase 3A R1 requires one-to-one GEMM lowering without inserted transforms."
        )
    lowered_names = list(getattr(lowered, "layer_names", ()) or ())
    if lowered_names and lowered_names != [str(l.name) for l in layers]:
        raise LayoutNormalizeError(
            "Lowered layer_names do not match GraphIR layer order/names; "
            "Phase 3A R1 requires one-to-one GEMM lowering without inserted transforms."
        )

    # Inputs & outputs metadata.
    input_names = tuple(str(n) for n in (graph_ir.input_names or [graph_ir.input_name]))
    output_names = tuple(str(n) for n in (graph_ir.output_names or [graph_ir.output_name]))
    if not input_names or not output_names:
        raise LayoutNormalizeError("GraphIR must declare at least one input and one output.")
    if len(set(input_names)) != len(input_names):
        raise LayoutNormalizeError(f"GraphIR input names must be unique, got {input_names}.")
    if len(set(output_names)) != len(output_names):
        raise LayoutNormalizeError(f"GraphIR output names must be unique, got {output_names}.")
    output_name_set = set(output_names)
    input_name_set = set(input_names)

    # Name table (deterministic insertion order: graph, inputs, layer outputs, layers, weights, epilogues).
    name_table = _NameTable()
    name_table.add(graph_ir.name, "graph")
    input_name_refs: dict[str, int] = {}
    for idx, nm in enumerate(input_names):
        input_name_refs[nm] = name_table.add(nm, f"input_{idx}")
    layer_out_name_refs: dict[str, int] = {}
    for idx, layer in enumerate(layers):
        out_nm = str(layer.output)
        if out_nm in layer_out_name_refs:
            raise LayoutNormalizeError(
                f"Layer output tensor '{out_nm}' is produced by multiple layers; unsupported in R1."
            )
        layer_out_name_refs[out_nm] = name_table.add(out_nm, f"tensor_{idx}")
    layer_name_refs: list[int] = []
    weight_name_refs: list[int] = []
    epilogue_name_refs: list[int] = []
    for idx, layer in enumerate(layers):
        lname = str(layer.name)
        layer_name_refs.append(name_table.add(lname, f"layer_{idx}"))
        weight_name_refs.append(name_table.add(f"{lname}.weight", f"layer_{idx}.weight"))
        epilogue_name_refs.append(name_table.add(f"{lname}.epilogue", f"layer_{idx}.epilogue"))

    # Activation tensor info map (inputs + layer outputs) in deterministic activation order.
    activation_order: list[str] = list(input_names)
    activation_info: dict[str, _ActivationInfo] = {}
    for idx, nm in enumerate(input_names):
        if nm not in graph_ir.tensors:
            raise LayoutNormalizeError(f"Graph input tensor '{nm}' is missing from GraphIR.tensors.")
        t_ir = graph_ir.tensors[nm]
        info = _activation_from_tensor_ir(t_ir, source_op_index=int(ps.SOURCE_OP_INDEX_NONE), role="input")
        activation_info[nm] = info
    layer_output_info: list[_ActivationInfo] = []
    for idx, layer in enumerate(layers):
        out_nm = str(layer.output)
        if out_nm in activation_info:
            raise LayoutNormalizeError(
                f"Layer output tensor '{out_nm}' aliases an existing input/intermediate; unsupported in R1."
            )
        info = _activation_from_layer_output(layer, idx)
        if out_nm in graph_ir.tensors:
            t_ir = graph_ir.tensors[out_nm]
            if int(t_ir.dtype) != int(info.dtype) or int(t_ir.zero_point) != int(info.zero_point):
                raise LayoutNormalizeError(
                    f"Layer '{layer.name}' output tensor quant metadata disagrees with GraphIR.tensors['{out_nm}']."
                )
            t_scale = _float32_scalar(t_ir.scale, f"tensor[{out_nm}].scale")
            if float(t_scale) != float(info.scale_f32):
                # Preserve the GraphIR TensorIR scale as canonical if both differ only by
                # representation; reject materially inconsistent metadata.
                if abs(float(t_scale) - float(info.scale_f32)) > 1e-6 * max(1.0, abs(float(t_scale))):
                    raise LayoutNormalizeError(
                        f"Layer '{layer.name}' out_scale {info.scale_f32} disagrees with "
                        f"TensorIR scale {t_scale} for '{out_nm}'."
                    )
                info = _ActivationInfo(
                    name=info.name, rows=info.rows, cols=info.cols, dtype=info.dtype,
                    scale_f32=t_scale, zero_point=info.zero_point,
                    source_op_index=info.source_op_index, role=info.role,
                )
        activation_info[out_nm] = info
        activation_order.append(out_nm)
        layer_output_info.append(info)
    for nm in output_names:
        if nm not in activation_info:
            raise LayoutNormalizeError(
                f"Graph output tensor '{nm}' is not produced by an input or GEMM layer; unsupported in R1."
            )
        if nm in input_name_set and nm in output_name_set:
            raise LayoutNormalizeError(
                f"Tensor '{nm}' is both graph input and graph output; unsupported in R1."
            )

    # Validate layers/descriptors and collect per-layer frozen facts.
    layer_dims: list[tuple[int, int, int, int, int, int, int, int]] = []
    layer_quant_arrays: list[dict[str, Any]] = []
    for i, (layer, desc) in enumerate(zip(layers, descs)):
        m, n, k, mp, npad, kp, _li, _flags = _validate_layer(layer, desc, hw_config, i)
        in_nm = str(layer.inputs[0])
        if in_nm not in activation_info:
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' consumes tensor '{in_nm}' that is not a graph input or prior GEMM output."
            )
        in_info = activation_info[in_nm]
        if DType(int(layer.in_dtype)) != in_info.dtype:
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' in_dtype {DType(int(layer.in_dtype)).name} != input tensor dtype {in_info.dtype.name}."
            )
        if int(layer.in_zp) != int(in_info.zero_point):
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' in_zp {layer.in_zp} != input tensor zero_point {in_info.zero_point}."
            )
        if in_info.rows != m or in_info.cols != k:
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' input tensor shape [{in_info.rows},{in_info.cols}] != expected [M,K]=[{m},{k}]."
            )
        out_info = activation_info[str(layer.output)]
        if out_info.dtype != DType(int(layer.out_dtype)):
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' out_dtype {DType(int(layer.out_dtype)).name} != output tensor dtype {out_info.dtype.name}."
            )
        if int(layer.out_zp) != int(out_info.zero_point):
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' out_zp {layer.out_zp} != output tensor zero_point {out_info.zero_point}."
            )
        if out_info.rows != m or out_info.cols != n:
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' output tensor shape [{out_info.rows},{out_info.cols}] != expected [M,N]=[{m},{n}]."
            )
        layer_dims.append((m, n, k, mp, npad, kp, int(desc.flags), i))

        eff_bias = _as_broadcast_vector(layer.effective_bias_i32, n, "effective_bias_i32", np.int32)
        mult = _as_broadcast_vector(layer.mult_i32, n, "mult_i32", np.int32)
        rshift = _as_broadcast_vector(layer.rshift_u8, n, "rshift_u8", np.uint8)
        if layer.w_zp_s8 is None:
            w_zp_s8 = np.zeros((n,), dtype=np.int8)
        else:
            w_zp_s8 = _as_broadcast_vector(layer.w_zp_s8, n, "w_zp_s8", np.int8)
        w_arr = np.asarray(layer.weights_nhwc_i8)
        if w_arr.dtype == np.uint8:
            w_bytes = np.ascontiguousarray(w_arr.view(np.int8)).tobytes()
        else:
            w_bytes = np.ascontiguousarray(w_arr).tobytes()
        in_scale = float(np.float32(layer.in1_scale))
        out_scale = float(np.float32(layer.out_scale))
        if layer.w_scales_ng is not None:
            w_scales = np.asarray(layer.w_scales_ng, dtype=np.float32).reshape(-1)
            if w_scales.size != n:
                raise LayoutNormalizeError(
                    f"Layer '{layer.name}' w_scales_ng size {w_scales.size} != N={n}."
                )
            w_scales = w_scales.copy()
        else:
            w_scales = _reconstruct_weight_scales(mult, rshift, in_scale, out_scale)
        layer_quant_arrays.append({
            "eff_bias": eff_bias,
            "mult": mult,
            "rshift": rshift,
            "w_zp_s8": w_zp_s8,
            "w_bytes": w_bytes,
            "w_scales": w_scales,
            "in_scale": in_scale,
            "out_scale": out_scale,
        })

    # Determine activation placement/layout/offsets.
    act_layout: dict[str, dict[str, Any]] = {}
    buffer_cursors = [0] * BUFFER_SLOT_COUNT
    for name in activation_order:
        info = activation_info[name]
        in_in = name in input_name_set
        in_out = name in output_name_set
        if in_in and in_out:
            raise LayoutNormalizeError(f"Tensor '{name}' is both input and output; unsupported in R1.")
        if in_in:
            slot = BUFFER_SLOT_INPUT
        elif in_out:
            slot = BUFFER_SLOT_OUTPUT
        else:
            slot = BUFFER_SLOT_ARENA
        logical_row_bytes = int(info.cols) * 1
        if align is None:
            row_stride = logical_row_bytes
            layout_kind = int(ps.LayoutKind.RAW)
        else:
            row_stride = _align(logical_row_bytes, align)
            layout_kind = int(ps.LayoutKind.PADDED_ROW if row_stride > logical_row_bytes else ps.LayoutKind.RAW)
        span_len = int(info.rows) * int(row_stride)
        off = _align(buffer_cursors[slot], BUFFER_ALIGNMENT_BYTES)
        buffer_cursors[slot] = off + span_len
        act_layout[name] = {
            "slot": slot,
            "offset": off,
            "span_len": span_len,
            "row_stride": row_stride,
            "layout_kind": layout_kind,
            "scale_ref": None,
        }

    # Weight / epilogue / params block layout.
    n_layers = len(layers)
    weight_rel: list[int] = []
    epilogue_rel: list[int] = []
    params_block_rel: list[int] = []
    cursor = 0
    for i, dims in enumerate(layer_dims):
        m, n, k = dims[0], dims[1], dims[2]
        off = _align(cursor, BUFFER_ALIGNMENT_BYTES)
        weight_rel.append(off)
        cursor = off + n * k
    weights_size = _align(cursor, BUFFER_ALIGNMENT_BYTES)

    cursor = 0
    epilogue_bytes_per_layer: list[int] = []
    for i, dims in enumerate(layer_dims):
        m, n, k = dims[0], dims[1], dims[2]
        off = _align(cursor, BUFFER_ALIGNMENT_BYTES)
        epilogue_rel.append(off)
        size = n * pp.EPILOGUE_RECORD_BYTES
        epilogue_bytes_per_layer.append(size)
        cursor = off + size
    epilogue_size = _align(cursor, BUFFER_ALIGNMENT_BYTES)

    params_size = n_layers * PARAMS_BLOCK_BYTES
    for i in range(n_layers):
        params_block_rel.append(i * PARAMS_BLOCK_BYTES)

    # Constants region offsets.
    weights_region_offset = _align(pp.CONSTANTS_HEADER_BYTES, BUFFER_ALIGNMENT_BYTES)
    epilogue_region_offset = _align(weights_region_offset + weights_size, BUFFER_ALIGNMENT_BYTES)
    params_region_offset = _align(epilogue_region_offset + epilogue_size, BUFFER_ALIGNMENT_BYTES)
    aux_region_offset = _align(params_region_offset + params_size, BUFFER_ALIGNMENT_BYTES)

    # Aux region: activation scales first, then per-layer weight scales and weight zps.
    aux_cursor = 0
    act_scale_rel: dict[str, int] = {}
    for name in activation_order:
        aux_cursor = _align(aux_cursor, 4)
        act_scale_rel[name] = aux_cursor
        aux_cursor += 4
    w_scale_rel: list[int] = []
    w_zp_rel: list[int] = []
    for i, dims in enumerate(layer_dims):
        m, n, k = dims[0], dims[1], dims[2]
        aux_cursor = _align(aux_cursor, 4)
        w_scale_rel.append(aux_cursor)
        aux_cursor += 4 * n
        aux_cursor = _align(aux_cursor, 4)
        w_zp_rel.append(aux_cursor)
        aux_cursor += n
    aux_size = _align(aux_cursor, BUFFER_ALIGNMENT_BYTES)
    constants_total_size = _align(aux_region_offset + aux_size, BUFFER_ALIGNMENT_BYTES)

    # Assign absolute CONSTANTS refs for activation layouts.
    for name in activation_order:
        act_layout[name]["scale_ref"] = aux_region_offset + act_scale_rel[name]
        act_layout[name]["zero_point"] = int(activation_info[name].zero_point)
        act_layout[name]["dtype"] = int(activation_info[name].dtype)

    # Build the CONSTANTS byte image.
    constants = bytearray(constants_total_size)
    aux = bytearray(aux_size)
    for name in activation_order:
        struct.pack_into("<f", aux, act_scale_rel[name], float(activation_info[name].scale_f32))

    layer_epilogue_const_offset: list[int] = []
    layer_weight_const_offset: list[int] = []
    layer_payload_offset: list[int] = []
    layer_params_offset: list[int] = []
    layer_weight_scale_ref: list[int] = []
    layer_weight_zp_ref: list[int] = []
    for i, (layer, dims) in enumerate(zip(layers, layer_dims)):
        m, n, k, mp, npad, kp, desc_flags, layer_index = dims
        q = layer_quant_arrays[i]
        w_off_rel = weight_rel[i]
        w_off_abs = weights_region_offset + w_off_rel
        constants[w_off_abs:w_off_abs + n * k] = q["w_bytes"]
        layer_weight_const_offset.append(w_off_abs)

        epi_off_rel = epilogue_rel[i]
        epi_off_abs = epilogue_region_offset + epi_off_rel
        records = [
            pp.EpilogueRecord(
                effective_bias=int(q["eff_bias"][c]),
                mult=int(q["mult"][c]),
                rshift=int(q["rshift"][c]),
                w_zp=int(q["w_zp_s8"][c]),
                flags=0,
                reserved=0,
            )
            for c in range(n)
        ]
        epi_raw = pp.pack_epilogue_records(records)
        assert len(epi_raw) == n * pp.EPILOGUE_RECORD_BYTES
        constants[epi_off_abs:epi_off_abs + len(epi_raw)] = epi_raw
        layer_epilogue_const_offset.append(epi_off_abs)

        block_rel = params_block_rel[i]
        payload_rel = block_rel
        params_rel = block_rel + COMPUTE_PAYLOAD_BYTES
        layer_payload_offset.append(params_region_offset + payload_rel)
        layer_params_offset.append(params_region_offset + params_rel)

        wsc_rel = w_scale_rel[i]
        wzp_rel = w_zp_rel[i]
        struct.pack_into(f"<{n}f", aux, wsc_rel, *[float(np.float32(v)) for v in q["w_scales"]])
        aux[wzp_rel:wzp_rel + n] = np.asarray(q["w_zp_s8"], dtype=np.int8).reshape(n).tobytes()
        ws_ref_abs = aux_region_offset + wsc_rel
        wz_ref_abs = aux_region_offset + wzp_rel
        layer_weight_scale_ref.append(ws_ref_abs)
        layer_weight_zp_ref.append(wz_ref_abs)

        in_scale_ref = act_layout[str(layer.inputs[0])]["scale_ref"]
        out_scale_ref = act_layout[str(layer.output)]["scale_ref"]
        tm, tn, tk, sk = int(hw_config.tile_m), int(hw_config.tile_n), int(hw_config.tile_k), int(hw_config.simd_k)
        m_tiles = mp // tm
        n_tiles = npad // tn
        k_tiles = kp // tk
        tile_count = m_tiles * n_tiles
        asym = bool(np.any(q["w_zp_s8"] != 0))
        gflags = pp.GEMM_PARAMS_FLAG_PER_CHANNEL | pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS | pp.GEMM_PARAMS_FLAG_TAIL_FROZEN
        if asym:
            gflags |= pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP
        gparams = pp.GemmParams(
            version=pp.GEMM_PARAMS_VERSION,
            m=int(m),
            n=int(n),
            k=int(k),
            m_padded=int(mp),
            n_padded=int(npad),
            k_padded=int(kp),
            m_tiles=int(m_tiles),
            n_tiles=int(n_tiles),
            k_tiles=int(k_tiles),
            tile_count=int(tile_count),
            tile_m=int(tm),
            tile_n=int(tn),
            tile_k=int(tk),
            simd_k=int(sk),
            flags=int(gflags),
            reserved_u16=0,
            in_dtype=int(layer.in_dtype),
            w_dtype=int(layer.w_dtype),
            out_dtype=int(layer.out_dtype),
            act_type=int(layer.act_type),
            reserved_u8_0=0,
            reserved_u8_1=0,
            reserved_u8_2=0,
            reserved_u8_3=0,
            in_zp=int(layer.in_zp),
            out_zp=int(layer.out_zp),
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            weight_offset=int(w_off_abs),
            weight_bytes=int(n * k),
            weight_row_stride_bytes=int(k),
            epilogue_offset=int(epi_off_abs),
            epilogue_count=int(n),
            epilogue_record_bytes=int(pp.EPILOGUE_RECORD_BYTES),
            weight_scale_ref=int(ws_ref_abs),
            weight_scale_count=int(n),
            weight_zp_ref=int(wz_ref_abs),
            weight_zp_count=int(n),
            in_scale_ref=int(in_scale_ref),
            out_scale_ref=int(out_scale_ref),
        )
        gpacked = pp.pack_gemm_params(gparams)
        assert len(gpacked) == pp.GEMM_PARAMS_BYTES
        constants[params_region_offset + params_rel:params_region_offset + params_rel + len(gpacked)] = gpacked
        # Store the packed GemmParams for NormalizedLayer construction later.
        layer_quant_arrays[i]["gemm_params"] = gparams
        layer_quant_arrays[i]["epilogue_records"] = records

    # Place aux region and header.
    constants[aux_region_offset:aux_region_offset + aux_size] = aux
    c_header = pp.ConstantsHeader(
        magic=pp.CONSTANTS_MAGIC,
        version=pp.CONSTANTS_VERSION,
        layer_count=int(n_layers),
        weights_offset=int(weights_region_offset),
        weights_size=int(weights_size),
        epilogue_offset=int(epilogue_region_offset),
        epilogue_size=int(epilogue_size),
        params_offset=int(params_region_offset),
        params_size=int(params_size),
        aux_offset=int(aux_region_offset),
        aux_size=int(aux_size),
        total_size=int(constants_total_size),
        reserved0=0,
        reserved1=0,
        reserved2=0,
        reserved3=0,
    )
    constants[0:pp.CONSTANTS_HEADER_BYTES] = pp.pack_constants_header(c_header)

    # Buffer slots.
    buffer_sizes = [0] * BUFFER_SLOT_COUNT
    buffer_sizes[BUFFER_SLOT_INPUT] = _align(buffer_cursors[BUFFER_SLOT_INPUT], BUFFER_ALIGNMENT_BYTES)
    buffer_sizes[BUFFER_SLOT_WEIGHTS] = int(weights_size)
    buffer_sizes[BUFFER_SLOT_EPILOGUE] = int(epilogue_size)
    buffer_sizes[BUFFER_SLOT_PARAMS] = int(params_size)
    buffer_sizes[BUFFER_SLOT_ARENA] = _align(buffer_cursors[BUFFER_SLOT_ARENA], BUFFER_ALIGNMENT_BYTES)
    buffer_sizes[BUFFER_SLOT_OUTPUT] = _align(buffer_cursors[BUFFER_SLOT_OUTPUT], BUFFER_ALIGNMENT_BYTES)
    owner_map = (
        int(ps.BufferOwner.INPUT),
        int(ps.BufferOwner.WEIGHTS),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.ARENA),
        int(ps.BufferOwner.OUTPUT),
    )
    buffers = tuple(
        ps.BufferSlot(
            slot=slot,
            flags=0,
            owner_class=owner_map[slot],
            copies=1,
            size=int(buffer_sizes[slot]),
            alignment=int(BUFFER_ALIGNMENT_BYTES),
            reserved0=0,
            reserved1=0,
        )
        for slot in range(BUFFER_SLOT_COUNT)
    )

    # Build canonical tensor descriptors in deterministic order.
    tensors: list[ps.TensorDesc] = []
    tensor_names: list[str] = []
    tensor_roles: list[str] = []
    activation_tensor_index: dict[str, int] = {}

    def _append_activation(name: str) -> int:
        info = activation_info[name]
        lay = act_layout[name]
        slot = int(lay["slot"])
        span_off = int(lay["offset"])
        span_len = int(lay["span_len"])
        row_stride = int(lay["row_stride"])
        layout_kind = int(lay["layout_kind"])
        qu = ps.QuantDesc(
            mode=int(ps.QuantMode.PER_TENSOR_AFFINE),
            flags=0,
            reserved0=0,
            zero_point=int(info.zero_point),
            scale_ref=int(lay["scale_ref"]),
            scale_count=1,
            channel_offset=0,
            group_size=0,
            group_scale_ref=0,
            zp_ref=0,
        )
        desc = ps.TensorDesc(
            addr=0,
            offset_bytes=span_off,
            row_stride_bytes=row_stride,
            valid_m=int(info.rows),
            valid_n=int(info.cols),
            valid_k=int(info.cols),
            dtype=int(info.dtype),
            layout_kind=layout_kind,
            ndim=2,
            span_count=1,
            quant=qu,
            flags=0,
            source_op_index=int(info.source_op_index),
            name_ref=int((input_name_refs.get(name) if name in input_name_refs else layer_out_name_refs.get(name))),
            dims=(int(info.rows), int(info.cols)),
            elem_strides=(int(info.cols), 1),
            byte_strides=(row_stride, 1),
            spans=(ps.MemorySpan(
                buffer_slot=slot,
                flags=0,
                byte_offset=span_off,
                byte_len=span_len,
                reserved=0,
            ),),
        )
        idx = len(tensors)
        tensors.append(desc)
        tensor_names.append(name)
        if name in input_name_set:
            role = "input"
        elif name in output_name_set:
            role = "output"
        else:
            role = "activation"
        tensor_roles.append(role)
        return idx

    for name in input_names:
        activation_tensor_index[name] = _append_activation(name)

    layer_index_records: list[dict[str, int]] = []
    for i, layer in enumerate(layers):
        m, n, k, mp, npad, kp, desc_flags, layer_index = layer_dims[i]
        # Weight tensor descriptor.
        w_span_off = int(weight_rel[i])
        w_span_len = int(n * k)
        w_qu = ps.QuantDesc(
            mode=int(ps.QuantMode.PER_CHANNEL_SYM),
            flags=0,
            reserved0=0,
            zero_point=0,
            scale_ref=int(layer_weight_scale_ref[i]),
            scale_count=int(n),
            channel_offset=0,
            group_size=0,
            group_scale_ref=0,
            zp_ref=int(layer_weight_zp_ref[i]),
        )
        w_desc = ps.TensorDesc(
            addr=0,
            offset_bytes=w_span_off,
            row_stride_bytes=int(k),
            valid_m=int(n),
            valid_n=int(k),
            valid_k=int(k),
            dtype=int(layer.w_dtype),
            layout_kind=int(ps.LayoutKind.RAW),
            ndim=2,
            span_count=1,
            quant=w_qu,
            flags=0,
            source_op_index=int(layer_index),
            name_ref=int(weight_name_refs[i]),
            dims=(int(n), int(k)),
            elem_strides=(int(k), 1),
            byte_strides=(int(k), 1),
            spans=(ps.MemorySpan(
                buffer_slot=BUFFER_SLOT_WEIGHTS,
                flags=0,
                byte_offset=w_span_off,
                byte_len=w_span_len,
                reserved=0,
            ),),
        )
        w_idx = len(tensors)
        tensors.append(w_desc)
        tensor_names.append(f"{layer.name}.weight")
        tensor_roles.append("weight")

        # Epilogue tensor descriptor (opaque N x 12-byte records).
        e_span_off = int(epilogue_rel[i])
        e_span_len = int(n * pp.EPILOGUE_RECORD_BYTES)
        e_desc = ps.TensorDesc(
            addr=0,
            offset_bytes=e_span_off,
            row_stride_bytes=int(pp.EPILOGUE_RECORD_BYTES),
            valid_m=int(n),
            valid_n=int(pp.EPILOGUE_RECORD_BYTES),
            valid_k=int(pp.EPILOGUE_RECORD_BYTES),
            dtype=int(DType.INT8),
            layout_kind=int(ps.LayoutKind.RAW),
            ndim=2,
            span_count=1,
            quant=ps.QuantDesc(),
            flags=0,
            source_op_index=int(layer_index),
            name_ref=int(epilogue_name_refs[i]),
            dims=(int(n), int(pp.EPILOGUE_RECORD_BYTES)),
            elem_strides=(int(pp.EPILOGUE_RECORD_BYTES), 1),
            byte_strides=(int(pp.EPILOGUE_RECORD_BYTES), 1),
            spans=(ps.MemorySpan(
                buffer_slot=BUFFER_SLOT_EPILOGUE,
                flags=0,
                byte_offset=e_span_off,
                byte_len=e_span_len,
                reserved=0,
            ),),
        )
        e_idx = len(tensors)
        tensors.append(e_desc)
        tensor_names.append(f"{layer.name}.epilogue")
        tensor_roles.append("epilogue")

        # Output activation tensor descriptor.
        out_idx = _append_activation(str(layer.output))
        activation_tensor_index[str(layer.output)] = out_idx

        in_nm = str(layer.inputs[0])
        in_idx = activation_tensor_index[in_nm]
        if in_nm == str(layer.output):
            raise LayoutNormalizeError(f"Layer '{layer.name}' aliases input and output tensor; unsupported in R1.")
        layer_index_records.append({
            "input_tensor_index": int(in_idx),
            "weight_tensor_index": int(w_idx),
            "epilogue_tensor_index": int(e_idx),
            "output_tensor_index": int(out_idx),
        })

    input_tensor_indices = tuple(activation_tensor_index[n] for n in input_names)
    output_tensor_indices = tuple(activation_tensor_index[n] for n in output_names)

    # NormalizedLayer records.
    normalized_layers: list[NormalizedLayer] = []
    total_tile_count = 0
    for i, layer in enumerate(layers):
        m, n, k, mp, npad, kp, desc_flags, layer_index = layer_dims[i]
        q = layer_quant_arrays[i]
        gparams = q["gemm_params"]
        total_tile_count += int(gparams.tile_count)
        idxs = layer_index_records[i]
        in_scale_ref = act_layout[str(layer.inputs[0])]["scale_ref"]
        out_scale_ref = act_layout[str(layer.output)]["scale_ref"]
        payload_flags = pp.make_gemm_payload_flags(
            per_channel=True,
            canonical_weights=True,
            act_type=int(layer.act_type),
        )
        normalized_layers.append(NormalizedLayer(
            layer_index=int(i),
            source_op_index=int(layer_index),
            name=str(layer.name),
            name_ref=int(layer_name_refs[i]),
            tensor_name=str(layer.output),
            weight_name=f"{layer.name}.weight",
            epilogue_name=f"{layer.name}.epilogue",
            input_tensor_index=int(idxs["input_tensor_index"]),
            weight_tensor_index=int(idxs["weight_tensor_index"]),
            epilogue_tensor_index=int(idxs["epilogue_tensor_index"]),
            output_tensor_index=int(idxs["output_tensor_index"]),
            m=int(m),
            n=int(n),
            k=int(k),
            m_padded=int(mp),
            n_padded=int(npad),
            k_padded=int(kp),
            m_tiles=int(gparams.m_tiles),
            n_tiles=int(gparams.n_tiles),
            k_tiles=int(gparams.k_tiles),
            tile_count=int(gparams.tile_count),
            tile_m=int(gparams.tile_m),
            tile_n=int(gparams.tile_n),
            tile_k=int(gparams.tile_k),
            simd_k=int(gparams.simd_k),
            in_dtype=int(layer.in_dtype),
            w_dtype=int(layer.w_dtype),
            out_dtype=int(layer.out_dtype),
            act_type=int(layer.act_type),
            in_zp=int(layer.in_zp),
            out_zp=int(layer.out_zp),
            clamp_min=int(layer.clamp_min),
            clamp_max=int(layer.clamp_max),
            payload_flags=int(payload_flags),
            payload_offset=int(layer_payload_offset[i]),
            params_offset=int(layer_params_offset[i]),
            payload_buffer_offset=int(params_block_rel[i]),
            params_buffer_offset=int(params_block_rel[i] + COMPUTE_PAYLOAD_BYTES),
            weight_offset=int(weight_rel[i]),
            weight_constants_offset=int(layer_weight_const_offset[i]),
            weight_bytes=int(n * k),
            weight_row_stride_bytes=int(k),
            weight_scale_ref=int(layer_weight_scale_ref[i]),
            weight_scale_count=int(n),
            weight_zp_ref=int(layer_weight_zp_ref[i]),
            weight_zp_count=int(n),
            epilogue_offset=int(epilogue_rel[i]),
            epilogue_constants_offset=int(layer_epilogue_const_offset[i]),
            epilogue_count=int(n),
            epilogue_bytes=int(n * pp.EPILOGUE_RECORD_BYTES),
            in_scale_ref=int(in_scale_ref),
            out_scale_ref=int(out_scale_ref),
            gemm_params=gparams,
        ))

    return NormalizedLayout(
        graph_name=str(graph_ir.name),
        hw_config=hw_config,
        hw_geometry=ps.hw_geometry_from_hw_config(hw_config),
        required_features=int(required_features),
        layers=tuple(normalized_layers),
        tensors=tuple(tensors),
        tensor_names=tuple(tensor_names),
        tensor_roles=tuple(tensor_roles),
        input_tensor_indices=input_tensor_indices,
        output_tensor_indices=output_tensor_indices,
        input_names=input_names,
        output_names=output_names,
        buffers=buffers,
        buffer_roles=BUFFER_ROLES,
        names=tuple(name_table.names),
        constants=bytes(constants),
        constants_header=c_header,
        arena_bytes=int(buffer_sizes[BUFFER_SLOT_ARENA]),
        workspace_bytes=0,
        total_tile_count=int(total_tile_count),
    )


# Backward/ergonomic alias -------------------------------------------------------------------------

layout_normalize_graph = layout_normalize


__all__ = [
    "BUFFER_SLOT_INPUT",
    "BUFFER_SLOT_WEIGHTS",
    "BUFFER_SLOT_EPILOGUE",
    "BUFFER_SLOT_PARAMS",
    "BUFFER_SLOT_ARENA",
    "BUFFER_SLOT_OUTPUT",
    "BUFFER_SLOT_COUNT",
    "BUFFER_ROLES",
    "BUFFER_SPACE_IDS",
    "BUFFER_ALIGNMENT_BYTES",
    "COMPUTE_PAYLOAD_BYTES",
    "PARAMS_BLOCK_BYTES",
    "LayoutNormalizeError",
    "NormalizedLayer",
    "NormalizedLayout",
    "layout_normalize",
    "layout_normalize_graph",
]
