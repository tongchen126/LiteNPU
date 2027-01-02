#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Full deterministic v6 layout normalization pass (``layout_normalize_full``).

The pass consumes a canonical ``GraphIR`` plus ``LoweredProgram`` metadata
(backend-agnostic lowering metadata) and freezes every layout/stride/tail/quant
decision into canonical v6 ``lp_tensor_desc_t`` / ``lp_quant_desc_t`` descriptors,
memory spans, buffer slots, and a deterministic LCP2 ``CONSTANTS`` section layout.

The pass is pure and deterministic: no global state, no dynamic hooks/callbacks,
and no imports of driver/adapters/test/software modules.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_NCL,
    IO_LAYOUT_RAW,
    IO_PREPACK_NONE,
    LAYER_SPACE_IN2_ONCHIP,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    R0_PAD64_IN2,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_FLAT_STREAM,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    align_up,
    dtype_element_bytes,
    pack_int4_nibbles,
)
from litenpu.compiler import desc_layout as dl
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.geometry import geometry_for_hw
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler.lowering import LoweredProgram
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementError,
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    ActivationRole,
    StagingCopySpec,
    StagingDirection,
    plan_activation_placement,
    validate_external_io_view,
    validate_placement_plan,
    validate_staging_copy_spec,
)
from litenpu.compiler.passes.concat_slice import build_alias_map, resolve_alias_root
from litenpu.compiler.plan_ir import NormalizedPlan, NormalizedStep


# Public Buffer Slot Map ---------------------------------------------------------------------------

BUFFER_SLOT_INPUT = 0
BUFFER_SLOT_WEIGHTS = 1
BUFFER_SLOT_EPILOGUE = 2
BUFFER_SLOT_PARAMS = 3
BUFFER_SLOT_ARENA = 4
BUFFER_SLOT_OUTPUT = 5
BUFFER_SLOT_COUNT = 6
BUFFER_SLOT_ARENA_DDR = 6
BUFFER_ROLES: tuple[str, ...] = ("input", "weights", "epilogue", "params", "arena", "output")
# Deterministic real `AddrSpaceID` binding per buffer slot (from `plan_payload.BUFFER_ROLE_SPACE_IDS`):
# input->INPUT(3), weights->WEIGHTS(1), epilogue->LUT(6), params->AUX_KV(5), arena->ARENA(2), output->OUTPUT(4).
BUFFER_SPACE_IDS: tuple[int, ...] = tuple(
    int(pp.BUFFER_ROLE_SPACE_IDS[role]) for role in BUFFER_ROLES
)
BUFFER_ALIGNMENT_BYTES = 64


def buffer_slot_space_id(slot: int) -> int:
    """Return the v6 logical `AddrSpaceID` for a canonical or optional mixed-slot index."""
    s = int(slot)
    if 0 <= s < len(BUFFER_SPACE_IDS):
        return int(BUFFER_SPACE_IDS[s])
    if s == BUFFER_SLOT_ARENA_DDR:
        return int(BUFFER_SPACE_IDS[BUFFER_SLOT_ARENA])
    raise ValueError(f"Unknown buffer slot index {slot}.")

# `WHERE_SELECT` operand roles and scalar-presence flags (`LayerIR.where_scalar_flags` /
# `OpRecord.param0` bits).  Scalar X/Y literals are omitted from the lowered input tensor list.
_WHERE_OPERAND_COND = "cond"
_WHERE_OPERAND_X = "x"
_WHERE_OPERAND_Y = "y"
_WHERE_X_SCALAR_FLAG = 1 << 0
_WHERE_Y_SCALAR_FLAG = 1 << 1

COMPUTE_PAYLOAD_BYTES = int(ps.LP_COMPUTE_PAYLOAD_BYTES) if hasattr(ps, "LP_COMPUTE_PAYLOAD_BYTES") else 32
PARAMS_BLOCK_BYTES = align_up(COMPUTE_PAYLOAD_BYTES + pp.GEMM_PARAMS_BYTES, BUFFER_ALIGNMENT_BYTES)
_COPY2D_SINGLE_DESC_MAX_ROWS = 32768


class LayoutNormalizeError(ValueError):
    """Raised when layout normalization encounters unsupported layouts/operators."""

    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(str(message))
        self.code = str(code)


# Internal Helpers ---------------------------------------------------------------------------------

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
        raise LayoutNormalizeError(f"{name} must be scalar, got shape {arr.shape}.")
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


# Full v6 Layout Normalization Helpers ------------------------------------------------------------

NORMALIZE_SOURCE_NONE = int(ps.SOURCE_OP_INDEX_NONE)
NORMALIZE_GEMM_TENSOR_REF_NONE = int(ps.GEMM_TENSOR_REF_NONE)
NORMALIZE_PARAMS_BLOCK_BYTES = PARAMS_BLOCK_BYTES


def _span_bytes_for(rows: int, row_stride: int, row_bytes: int) -> int:
    rows_i = int(rows)
    stride_i = int(row_stride)
    tail_i = int(row_bytes)
    if rows_i <= 0 or tail_i <= 0:
        return 0
    if rows_i == 1:
        return tail_i
    return (rows_i - 1) * stride_i + tail_i


def _tile_blocked_bytes_for(rows: int, cols: int, tile_m: int, tile_k: int) -> int:
    rows_i = int(rows)
    cols_i = int(cols)
    tm = int(tile_m)
    tk = int(tile_k)
    if rows_i <= 0 or cols_i <= 0 or tm <= 0 or tk <= 0:
        return 0
    m_tiles = (rows_i + tm - 1) // tm
    k_tiles = (cols_i + tk - 1) // tk
    if m_tiles <= 0 or k_tiles <= 0:
        return 0
    return m_tiles * k_tiles * tm * tk


def _compute_use_stride(
    geom: Any,
    cols: int,
    *,
    strided: bool,
    pad64: bool,
    tile_blocked: bool,
    elem_bytes: int,
) -> int:
    eb = max(1, int(elem_bytes))
    cols_i = max(1, int(cols))
    if tile_blocked:
        return cols_i * eb
    stride_elems = int(geom.tensor_root_stride(
        cols_i,
        strided=bool(strided),
        pad64=bool(pad64),
    ))
    return stride_elems * eb


def _where_operand_roles(layer: Any, in_names: tuple[str, ...]) -> tuple[str, ...]:
    """Return canonical `cond`/`x`/`y` roles for lowered WHERE input tensor slots."""
    scalar_flags = int(getattr(layer, "where_scalar_flags", 0))
    x_is_scalar = (scalar_flags & _WHERE_X_SCALAR_FLAG) != 0
    y_is_scalar = (scalar_flags & _WHERE_Y_SCALAR_FLAG) != 0
    roles: list[str] = [_WHERE_OPERAND_COND]
    if not x_is_scalar:
        roles.append(_WHERE_OPERAND_X)
    if not y_is_scalar:
        roles.append(_WHERE_OPERAND_Y)
    if len(in_names) != len(roles):
        raise LayoutNormalizeError(
            f"WHERE_SELECT layer '{layer.name}' lowered input tensors {tuple(in_names)!r} do not "
            f"match scalar_flags=0x{scalar_flags:02X} (expected roles {tuple(roles)!r})."
        )
    return tuple(roles)


def _flatten_descriptor_identity(
    in_t: Any,
    out_t: Any,
    *,
    in_tile_blocked: bool,
    out_tile_blocked: bool,
) -> bool:
    """Return True iff ``in_t`` and ``out_t`` describe byte-identical 2-D physical views.

    In-place alias skipping is safe only when the descriptor row geometry/stride maps every
    logical element to the exact same physical byte in both views.  Padded-row compaction
    (e.g. ``2x24`` stride 32 -> ``1x48`` stride 48) and differing row strides are real copy
    steps even when both views share the same buffer slot/offset.
    """
    if int(in_t.dtype) != int(out_t.dtype):
        return False
    try:
        eb = max(1, int(dtype_element_bytes(int(in_t.dtype))))
    except (TypeError, ValueError):
        return False
    if int(in_t.span_count) <= 0 or int(out_t.span_count) <= 0:
        return False
    in_span = in_t.spans[0]
    out_span = out_t.spans[0]
    if int(in_span.buffer_slot) != int(out_span.buffer_slot):
        return False
    if int(in_span.byte_offset) != int(out_span.byte_offset):
        return False
    if int(in_t.dims[0]) <= 0 or int(in_t.dims[1]) <= 0:
        return False
    if int(out_t.dims[0]) <= 0 or int(out_t.dims[1]) <= 0:
        return False
    in_rows, in_cols = int(in_t.dims[0]), int(in_t.dims[1])
    out_rows, out_cols = int(out_t.dims[0]), int(out_t.dims[1])
    if in_rows * in_cols != out_rows * out_cols:
        return False
    onchip_in = int(in_t.layout_kind) == int(ps.LayoutKind.ONCHIP)
    onchip_out = int(out_t.layout_kind) == int(ps.LayoutKind.ONCHIP)
    if onchip_in != onchip_out:
        return False
    in_stride = int(in_t.row_stride_bytes)
    out_stride = int(out_t.row_stride_bytes)
    if bool(in_tile_blocked) or bool(out_tile_blocked):
        return (
            bool(in_tile_blocked) == bool(out_tile_blocked)
            and in_rows == out_rows and in_cols == out_cols
            and in_stride == out_stride
        )
    if in_rows == 1 and out_rows == 1:
        return True
    in_dense = in_stride == in_cols * eb
    out_dense = out_stride == out_cols * eb
    if in_rows == 1 and out_dense:
        return True
    if out_rows == 1 and in_dense:
        return True
    if in_rows == out_rows and in_cols == out_cols and in_stride == out_stride:
        return True
    if in_dense and out_dense:
        return True
    return False


def _where_operand_use(
    geom: Any,
    layer: Any,
    desc: Any,
    flags: int,
    role: str,
    tensor_name: str,
    tensor: TensorIR | None,
) -> tuple[int, bool]:
    """Derive `(row_stride_bytes, tile_blocked)` for one WHERE operand descriptor use.

    WHERE overloads `reserved5` with X/Y LUT-present bits and `reserved0` with scalar flags, so
    these fields must never be decoded as generic `SUBFLAG_STRIDED_IN2`/`R0_PAD64_IN2`.  The
    condition keeps genuine `LayerFlags.STRIDED_IN`/`PAD64_IN`; X/Y strides come from the frozen
    lowering OpRecord fields (`kernel_packed` for X, `weight_pkg_off` for Y) converted using the
    actual operand tensor dtype element size.
    """
    if tensor is None:
        raise LayoutNormalizeError(
            f"WHERE_SELECT layer '{layer.name}' operand '{role}' tensor '{tensor_name}' is "
            "missing from GraphIR.tensors."
        )
    cols = max(1, int(tensor.shape_nhwc[2]))
    dtype_code = _dtype_code_or_fail(
        int(tensor.dtype),
        f"WHERE_SELECT layer '{layer.name}' {role} tensor '{tensor_name}'.dtype",
    )
    eb = max(1, dtype_element_bytes(dtype_code))
    if role == _WHERE_OPERAND_COND:
        tile_blocked = bool(flags & int(LayerFlags.TILE_BLOCKED_IN))
        stride_bytes = _compute_use_stride(
            geom,
            cols,
            strided=bool(flags & int(LayerFlags.STRIDED_IN)),
            pad64=bool(flags & int(LayerFlags.PAD64_IN)),
            tile_blocked=tile_blocked,
            elem_bytes=eb,
        )
        return int(stride_bytes), tile_blocked
    if role == _WHERE_OPERAND_X:
        stride_elems = int(desc.kernel_packed)
        field_name = "kernel_packed"
    elif role == _WHERE_OPERAND_Y:
        stride_elems = int(desc.weight_pkg_off)
        field_name = "weight_pkg_off"
    else:
        raise LayoutNormalizeError(
            f"WHERE_SELECT layer '{layer.name}' has unknown operand role {role!r}."
        )
    if stride_elems <= 0:
        raise LayoutNormalizeError(
            f"WHERE_SELECT layer '{layer.name}' {role} operand '{tensor_name}' has non-positive "
            f"{field_name} stride {stride_elems}."
        )
    stride_bytes = int(stride_elems) * int(eb)
    logical_row_bytes = cols * int(eb)
    if stride_bytes < logical_row_bytes:
        raise LayoutNormalizeError(
            f"WHERE_SELECT layer '{layer.name}' {role} operand '{tensor_name}' row stride "
            f"{stride_bytes} B is smaller than logical row {logical_row_bytes} B."
        )
    return int(stride_bytes), False


# Hardware Output Physical Layout Helpers ----------------------------------------------------------
# Shared descriptor dimension/stride/padding formulas live in `compiler.desc_layout` (also
# consumed by `compiler.plan_emitter`).  The output physical layout traversal below mirrors the
# emitter descriptor loops using those canonical helpers.

def _hw_output_physical_layout(
    desc: Any,
    hw_config: HardwareConfig,
) -> tuple[int | None, int]:
    """Return `(physical_row_stride_or_None_to_keep_existing, written_span_bytes)`.

    The span is the maximum byte extent relative to `out_base` written by the emitter's
    descriptors for this layer, matching `plan_emitter` tile offsets and `mock_tile_exec.c`
    output bounds.  `row_stride` is `None` for legacy tile-blocked block layouts or flat
    streams whose canonical descriptor stride stays logical while the span covers the
    physical flat buffer.
    """
    op = int(desc.op_type)
    flags = int(desc.flags)
    tm = int(hw_config.tile_m) if int(hw_config.tile_m) > 0 else 16
    tn = int(hw_config.tile_n) if int(hw_config.tile_n) > 0 else 16
    dma_bytes = int(hw_config.dma_bus_width) // 8
    if dma_bytes <= 0:
        dma_bytes = 1
    out_c = int(desc.out_c)
    in_c = int(desc.in_c)
    n_padded = int(desc.n_padded)

    def _linear_rows() -> int:
        m = int(desc.out_h) * int(desc.out_w)
        if m == 0 or m > int(desc.m_padded):
            m = int(desc.m_padded)
        return int(m)

    if op in (int(OpType.GEMM), int(OpType.CONV2D)):
        groups = dl.aux_u16(desc) if (op == int(OpType.CONV2D) and dl.aux_u16(desc) > 1) else 1
        out_tb = (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        m_rows = _linear_rows()
        m_tiles = (m_rows + tm - 1) // tm if m_rows > 0 else 0
        if groups == 1 and not out_tb:
            out_str = dl.out_stride(desc, hw_config)
            span = ((m_rows - 1) * out_str + n_padded) if m_rows > 0 else 0
            return int(out_str), int(span)
        n_pad_g = (n_padded // groups) if groups > 0 else n_padded
        n_tiles_g = (n_pad_g // tn) if tn > 0 else 0
        if out_tb:
            block = tm * tn
            max_end = 0
            for g in range(groups):
                end = g * n_pad_g + m_tiles * n_tiles_g * block
                if end > max_end:
                    max_end = end
            return None, int(max_end)
        out_str = dl.out_stride(desc, hw_config)
        max_end = 0
        for g in range(groups):
            end = g * n_pad_g
            if m_rows > 0:
                end += (m_rows - 1) * out_str
            end += n_tiles_g * tn
            if end > max_end:
                max_end = end
        return int(out_str), int(max_end)

    if op in (
        int(OpType.DEPTHWISE_CONV2D), int(OpType.MAXPOOL2D), int(OpType.AVGPOOL2D),
        int(OpType.GLOBAL_AVGPOOL2D), int(OpType.GLOBAL_MAXPOOL2D),
    ):
        m_rows = _linear_rows()
        out_str = dl.out_stride(desc, hw_config)
        n_pad_hw = align_up(out_c, tn)
        span = ((m_rows - 1) * out_str + n_pad_hw) if m_rows > 0 else 0
        return int(out_str), int(span)

    if op == int(OpType.BATCHED_MATMUL):
        batch, m_per = dl.bmm_dims(desc)
        out_str = dl.out_stride(desc, hw_config)
        n_pad_hw = align_up(out_c, tn)
        total_rows = batch * m_per
        span = ((total_rows - 1) * out_str + n_pad_hw) if total_rows > 0 else 0
        return int(out_str), int(span)

    if op == int(OpType.TRANSPOSE_2D):
        subop = int(desc.reserved0) & 0xFF
        if subop == int(TRANSPOSE_SUBOP_MAT2D):
            batch, m_rows, n_cols = dl.transpose_dims(desc)
            out_str = dl.out_stride(desc, hw_config)
            min_s = align_up(int(desc.out_c), tm)
            total_rows = batch * n_cols
            span = ((total_rows - 1) * out_str + min_s) if total_rows > 0 else 0
            return int(out_str), int(span)
        batch, _in_rows, out_rows = dl.transpose_dims(desc)
        row_bytes = align_up(in_c, dma_bytes)
        dst_str = dl.dst_stride(desc, hw_config)
        total_rows = batch * out_rows
        span = ((total_rows - 1) * dst_str + row_bytes) if total_rows > 0 else 0
        return int(dst_str), int(span)

    if op in (int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX)):
        out_rows = dl.norm_total_rows(desc)
        norm_row_bytes = align_up(in_c, dma_bytes)
        dst = dl.out_stride(desc, hw_config)
        if out_rows <= 1:
            return int(norm_row_bytes), int(norm_row_bytes)
        span = (out_rows - 1) * dst + norm_row_bytes
        return int(dst), int(span)

    if op == int(OpType.GATHER):
        out_rows = dl.total_out_rows(desc)
        gather_row_bytes = align_up(out_c, dma_bytes)
        dst = dl.out_stride(desc, hw_config)
        if out_rows <= 1:
            return int(gather_row_bytes), int(gather_row_bytes)
        span = (out_rows - 1) * dst + gather_row_bytes
        return int(dst), int(span)

    if op in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL)):
        m_rows = int(desc.out_h) * int(desc.out_w)
        bcast = (flags & int(LayerFlags.BROADCAST_IN2)) != 0
        if (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0:
            span = _tile_blocked_bytes_for(m_rows, out_c, tm, tn)
            return None, int(span)
        flat = ((int(desc.reserved5) & int(SUBFLAG_FLAT_STREAM)) != 0) or (
            (not bcast)
            and (flags & (
                int(LayerFlags.STRIDED_IN) | int(LayerFlags.STRIDED_OUT)
                | int(LayerFlags.PAD64_IN) | int(LayerFlags.PAD64_OUT)
            )) == 0
            and (int(desc.reserved5) & int(SUBFLAG_STRIDED_IN2)) == 0
            and (int(desc.reserved0) & int(R0_PAD64_IN2)) == 0
            and (out_c % dma_bytes) != 0
        )
        if flat:
            tot = align_up(m_rows * out_c, dma_bytes)
            return (int(tot) if m_rows <= 1 else None), int(tot)
        dst_str = dl.dst_stride(desc, hw_config)
        elem_row_bytes = align_up(out_c, dma_bytes)
        d_str = dst_str if dst_str != 0 else elem_row_bytes
        span = ((m_rows - 1) * d_str + elem_row_bytes) if m_rows > 0 else 0
        return int(d_str), int(span)

    if op == int(OpType.LUT_ACT):
        m_rows = int(desc.out_h) * int(desc.out_w)
        if (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0:
            span = _tile_blocked_bytes_for(m_rows, out_c, tm, tn)
            return None, int(span)
        flat = ((int(desc.reserved5) & int(SUBFLAG_FLAT_STREAM)) != 0) or (
            (flags & (
                int(LayerFlags.STRIDED_IN) | int(LayerFlags.STRIDED_OUT)
                | int(LayerFlags.PAD64_IN) | int(LayerFlags.PAD64_OUT)
            )) == 0
            and (out_c % dma_bytes) != 0
        )
        if flat:
            tot = align_up(m_rows * out_c, dma_bytes)
            return (int(tot) if m_rows <= 1 else None), int(tot)
        dst_str = dl.dst_stride(desc, hw_config)
        lut_row_bytes = align_up(out_c, dma_bytes)
        d_str = dst_str if dst_str != 0 else lut_row_bytes
        span = ((m_rows - 1) * d_str + lut_row_bytes) if m_rows > 0 else 0
        return int(d_str), int(span)

    if op == int(OpType.CONCAT):
        dst_str = dl.dst_stride(desc, hw_config)
        s1_str = dl.src1_stride(desc, hw_config)
        m_rows = int(desc.out_h) * int(desc.out_w)
        offset = dl.aux_u16(desc)
        r5 = int(desc.reserved5)
        if (r5 & int(SUBFLAG_AXIS_H)) != 0:
            in_rows = int(desc.in_h) * int(desc.in_w)
            base = offset * int(desc.out_w) * dst_str
            if (
                s1_str == dst_str and s1_str == in_c
                and ((in_rows * s1_str) % dma_bytes) == 0
            ):
                span = base + in_rows * s1_str
            else:
                concat_row_b = align_up(in_c, dma_bytes)
                span = base + ((in_rows - 1) * dst_str + concat_row_b if in_rows > 0 else 0)
            return int(dst_str), int(max(0, span))
        if (r5 & int(SUBFLAG_AXIS_W)) != 0:
            concat_row_b = int(desc.in_w) * s1_str
            base = offset * dst_str
            n_rows = int(desc.in_h)
            dst_step = int(desc.out_w) * dst_str
            span = base + ((n_rows - 1) * dst_step + concat_row_b if n_rows > 0 else 0)
            return int(dst_str), int(max(0, span))
        concat_row_b = align_up(in_c, dma_bytes)
        span = offset + ((m_rows - 1) * dst_str + concat_row_b if m_rows > 0 else 0)
        return int(dst_str), int(max(0, span))

    if op == int(OpType.SLICE):
        dst_str = dl.dst_stride(desc, hw_config)
        s1_str = dl.src1_stride(desc, hw_config)
        start_c = dl.aux_u16(desc)
        m_rows = int(desc.out_h) * int(desc.out_w)
        if start_c == 0 and out_c == in_c and s1_str == dst_str:
            row_b = int(desc.out_w) * dst_str
            span = int(desc.out_h) * row_b
        else:
            slice_row_b = align_up(out_c, dma_bytes)
            span = ((m_rows - 1) * dst_str + slice_row_b) if m_rows > 0 else 0
        return int(dst_str), int(span)

    if op == int(OpType.PAD):
        dst_str = dl.dst_stride(desc, hw_config)
        s1_str = dl.src1_stride(desc, hw_config)
        out_row_b = int(desc.out_w) * dst_str
        fill_span = int(desc.out_h) * out_row_b
        pad_t = (int(desc.pads_packed) >> 24) & 0xFF
        pad_l = (int(desc.pads_packed) >> 16) & 0xFF
        copy_base = ((pad_t * int(desc.out_w)) + pad_l) * dst_str
        in_row_b = int(desc.in_w) * s1_str
        in_h = int(desc.in_h)
        copy_span = copy_base + ((in_h - 1) * out_row_b + in_row_b if in_h > 0 else 0)
        return int(dst_str), int(max(fill_span, copy_span))

    if op == int(OpType.RESIZE_NEAREST):
        dst_str = dl.dst_stride(desc, hw_config)
        s1_str = dl.src1_stride(desc, hw_config)
        sh = (int(desc.reserved1) >> 4) & 0x0F
        sw = int(desc.reserved1) & 0x0F
        if sh == 0 and int(desc.in_h) > 0:
            sh = int(desc.out_h) // int(desc.in_h)
        if sw == 0 and int(desc.in_w) > 0:
            sw = int(desc.out_w) // int(desc.in_w)
        out_h_phys = int(desc.in_h) * int(sh)
        out_row_stride = int(desc.out_w) * dst_str
        out_width = int(desc.in_w) * int(sw) * s1_str
        span = ((out_h_phys - 1) * out_row_stride + out_width) if out_h_phys > 0 else 0
        return int(dst_str), int(span)

    return None, 0


def _dtype_code_or_fail(value: Any, where: str) -> int:
    try:
        return int(DType(int(value)))
    except (TypeError, ValueError) as exc:
        raise LayoutNormalizeError(f"{where}: unsupported dtype code {value!r}.") from exc


def _logical_cols_from_binding(binding: Any, fallback_cols: int | None) -> tuple[int, int]:
    """Best-effort `(rows, cols)` decode from a PackageIOBinding shape/layout."""
    layout = int(getattr(binding, "layout", 0))
    ndim = max(1, min(4, int(getattr(binding, "ndim", 1))))
    sh = [
        max(1, int(getattr(binding, "shape0", 1))),
        max(1, int(getattr(binding, "shape1", 1))),
        max(1, int(getattr(binding, "shape2", 1))),
        max(1, int(getattr(binding, "shape3", 1))),
    ]
    if layout == int(IO_LAYOUT_NCHW):
        if ndim == 4:
            n, c, h, w = sh
            return n * h * w, c
        if ndim == 3:
            c, h, w = sh[:3]
            return h * w, c
        if ndim == 2:
            c, hw = sh[0], sh[1]
            return hw, c
        return sh[0], (fallback_cols or 1)
    if layout == int(IO_LAYOUT_NCL):
        if ndim == 3:
            n, c, l = sh[:3]
            return n * l, c
        if ndim == 2:
            c, l = sh[0], sh[1]
            return l, c
    if fallback_cols is not None and fallback_cols > 0:
        # Internal flattened tensor rows * fallback cols == byte_size if available.
        byte_size = int(getattr(binding, "byte_size", 0))
        if byte_size > 0 and byte_size % fallback_cols == 0:
            return max(1, byte_size // fallback_cols), fallback_cols
    if ndim == 1:
        return sh[0], 1
    if ndim == 2:
        return sh[0], sh[1]
    if ndim == 3:
        return sh[0] * sh[1], sh[2]
    return sh[0] * sh[1] * sh[2], sh[3]


def _build_weight_quant_info(
    layer: LayerIR,
    *,
    n: int,
    k: int,
    require_per_channel: bool,
    desc: Any = None,
) -> dict[str, Any]:
    """Derive canonical weight quant metadata from the effective LayerIR."""
    out: dict[str, Any] = {
        "quant_mode": int(ps.QuantMode.NONE),
        "zero_point": 0,
        "scale_values": None,
        "scale_count": 0,
        "zp_bytes": b"",
        "group_size": 0,
        "scale_rel": None,
        "zp_rel": None,
    }
    w_dtype = _dtype_code_or_fail(layer.w_dtype, f"layer[{layer.name}].w_dtype")
    group_size = int(getattr(layer, "group_size", 0) or 0)
    if desc is not None and (int(desc.flags) & int(LayerFlags.GROUP_QUANT)):
        desc_group = 1 << (int(desc.reserved1) & 0x0F)
        if group_size <= 0:
            group_size = int(desc_group)
    if w_dtype in (int(DType.INT4), int(DType.UINT4)):
        if group_size > 0:
            scales_raw = getattr(layer, "w_scales_ng", None)
            if scales_raw is None:
                return out
            scales = np.asarray(scales_raw, dtype=np.float32).reshape(-1).copy()
            if scales.size == 0 or not np.all(np.isfinite(scales)):
                return out
            if group_size not in (16, 32, 64, 128):
                raise LayoutNormalizeError(
                    f"Layer '{layer.name}' has unsupported W4 group_size={group_size}."
                )
            zp_src = getattr(layer, "w_zp_ng", None)
            if zp_src is None:
                zp_src = getattr(layer, "g_wzp_s8", None)
            if zp_src is not None and np.asarray(zp_src).size >= scales.size:
                zp_flat = np.asarray(zp_src).reshape(-1)[:scales.size]
                zp_bytes = np.asarray(zp_flat, dtype=np.int8).tobytes()
            else:
                zp_bytes = np.zeros((scales.size,), dtype=np.int8).tobytes()
            out.update({
                "quant_mode": int(ps.QuantMode.GROUP_SYM),
                "zero_point": 0,
                "scale_values": scales,
                "scale_count": int(scales.size),
                "zp_bytes": zp_bytes,
                "group_size": group_size,
            })
            return out
        scales_raw = getattr(layer, "w_scales_ng", None)
        if scales_raw is not None:
            scales = np.asarray(scales_raw, dtype=np.float32).reshape(-1).copy()
            if scales.size == n and np.all(np.isfinite(scales)):
                zp_src = getattr(layer, "w_zp_s8", None)
                if zp_src is not None and np.asarray(zp_src).size in (1, n):
                    zp_vec = _as_broadcast_vector(zp_src, n, "w_zp_s8", np.int8)
                else:
                    zp_vec = np.zeros((n,), dtype=np.int8)
                out.update({
                    "quant_mode": int(ps.QuantMode.PER_CHANNEL_SYM),
                    "zero_point": 0,
                    "scale_values": scales,
                    "scale_count": int(n),
                    "zp_bytes": np.asarray(zp_vec, dtype=np.int8).tobytes(),
                    "group_size": 0,
                })
                return out
        if require_per_channel:
            raise LayoutNormalizeError(
                f"GEMM layer '{layer.name}' W4 weights lack per-channel/group scales."
            )
        return out

    # 8-bit / other integer weights: per-channel symmetric scales are derivable from the
    # layer's fixed-point requant multipliers (same inversion as R1), else quant is opaque.
    scales_raw = getattr(layer, "w_scales_ng", None)
    scales = None
    if scales_raw is not None:
        arr = np.asarray(scales_raw, dtype=np.float32).reshape(-1)
        if arr.size == n and np.all(np.isfinite(arr)):
            scales = arr.copy()
    mult_i32 = getattr(layer, "mult_i32", None)
    rshift_u8 = getattr(layer, "rshift_u8", None)
    if scales is None and mult_i32 is not None and rshift_u8 is not None:
        in_scale = float(np.float32(getattr(layer, "in1_scale", 1.0)))
        out_scale = float(np.float32(getattr(layer, "out_scale", 1.0)))
        try:
            mult = _as_broadcast_vector(mult_i32, n, "mult_i32", np.int32)
            rshift = _as_broadcast_vector(rshift_u8, n, "rshift_u8", np.uint8)
            scales = _reconstruct_weight_scales(mult, rshift, in_scale, out_scale)
        except LayoutNormalizeError:
            if require_per_channel:
                raise
            scales = None
    if scales is None or scales.size != n or not np.all(np.isfinite(scales)):
        if require_per_channel:
            raise LayoutNormalizeError(
                f"GEMM layer '{layer.name}' lacks derivable per-channel weight quant metadata."
            )
        return out
    zp_src = getattr(layer, "w_zp_s8", None)
    if zp_src is not None and np.asarray(zp_src).size in (1, n):
        zp_vec = _as_broadcast_vector(zp_src, n, "w_zp_s8", np.int8)
    else:
        zp_vec = np.zeros((n,), dtype=np.int8)
    out.update({
        "quant_mode": int(ps.QuantMode.PER_CHANNEL_SYM),
        "zero_point": 0,
        "scale_values": np.asarray(scales, dtype=np.float32).reshape(n).copy(),
        "scale_count": int(n),
        "zp_bytes": np.asarray(zp_vec, dtype=np.int8).reshape(n).tobytes(),
        "group_size": 0,
    })
    return out


def _engine_for_hw_op(op: OpType) -> int:
    if op in (
        OpType.GEMM, OpType.CONV2D, OpType.DEPTHWISE_CONV2D,
        OpType.BATCHED_MATMUL, OpType.MAXPOOL2D, OpType.AVGPOOL2D,
        OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D, OpType.GATHER,
    ):
        return int(ps.EngineId.TILE)
    if op in (OpType.CONCAT, OpType.SLICE, OpType.PAD, OpType.RESIZE_NEAREST):
        return int(ps.EngineId.DMA2D)
    if op in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT):
        return int(ps.EngineId.POINTWISE)
    if op in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX_FP32):
        return int(ps.EngineId.NORM_REDUCE)
    if op == OpType.TRANSPOSE_2D:
        return int(ps.EngineId.TRANSPOSE)
    return int(ps.EngineId.TILE)


def _step_kind_for_cpu_layout_op(op: OpType) -> int:
    if op == OpType.FLATTEN_RESHAPE:
        return int(ps.StepKind.COPY_STRIDED)
    if op == OpType.QUANTIZE_INPUT:
        return int(ps.StepKind.QUANTIZE)
    if op == OpType.DEQUANTIZE_OUTPUT:
        return int(ps.StepKind.DEQUANTIZE)
    if op == OpType.TRANSPOSE_2D:
        return int(ps.StepKind.TRANSPOSE)
    if op == OpType.PAD:
        return int(ps.StepKind.PAD_TAIL)
    if op in (OpType.CONCAT, OpType.SLICE, OpType.RESIZE_NEAREST):
        return int(ps.StepKind.COPY_STRIDED)
    return int(ps.StepKind.COMPUTE_CPU)


def _find_state_io_index(
    target: str,
    *,
    ir_names: Sequence[str],
    onnx_names: Sequence[str],
    bindings: Sequence[Any],
    role: str,
) -> int:
    matches: list[int] = []
    for idx in range(len(ir_names)):
        cands = {str(ir_names[idx])}
        if idx < len(onnx_names) and onnx_names[idx]:
            cands.add(str(onnx_names[idx]))
        if idx < len(bindings):
            bname = str(getattr(bindings[idx], "name", "") or "")
            if bname:
                cands.add(bname)
        if target in cands:
            matches.append(idx)
    if not matches:
        avail = list(onnx_names) if onnx_names else list(ir_names)
        raise LayoutNormalizeError(
            f"STATE_INOUT {role} tensor {target!r} not found in graph {role}s {avail!r}."
        )
    if len(matches) > 1:
        raise LayoutNormalizeError(
            f"STATE_INOUT {role} tensor {target!r} matched multiple graph {role}s: {matches}."
        )
    return int(matches[0])


def _choose_shared_state_offset(
    preferred_offset: int,
    state_slot_bytes: int,
    occupied_intervals: Sequence[tuple[int, int]],
) -> int:
    def _fits(cand: int) -> bool:
        c_end = cand + state_slot_bytes
        for lo, hi in occupied_intervals:
            if cand < hi and lo < c_end:
                return False
        return True

    if _fits(0):
        return 0
    pref = int(preferred_offset)
    if pref >= 0 and (pref % BUFFER_ALIGNMENT_BYTES) == 0 and _fits(pref):
        return pref
    cand = 0
    for lo, hi in sorted(occupied_intervals):
        if cand + state_slot_bytes <= lo:
            break
        if hi > cand:
            cand = dl.align_up_bytes(hi, BUFFER_ALIGNMENT_BYTES)
    return int(cand)


def _reconstruct_placement_for_lowered(
    *,
    graph_ir: GraphIR,
    layers: Sequence[LayerIR],
    layer_infos: Sequence[dict[str, Any]],
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    hw_config: HardwareConfig,
    state_ctx: dict[str, Any] | None,
    policy: ActivationPlacementPolicy,
) -> ActivationPlacementPlan:
    """Build an :class:`ActivationPlacementPlan` deterministically from a ``LoweredProgram``."""
    layer_list = list(layers)
    alias_parent, reshaped_roots = build_alias_map(layer_list)
    tensors_map: dict[str, TensorIR] = dict(graph_ir.tensors)
    for info in layer_infos:
        desc = info["desc"]
        layer = info["layer"]
        out_nm = str(info["output_name"])
        if out_nm not in tensors_map:
            out_dt = _dtype_code_or_fail(int(desc.out_dtype) & 0xFF, f"layer[{layer.name}].out_dtype")
            tensors_map[out_nm] = TensorIR(
                name=out_nm,
                shape_nhwc=(max(1, int(desc.out_h)), max(1, int(desc.out_w)), max(1, int(desc.out_c))),
                dtype=DType(out_dt),
                scale=np.asarray([float(getattr(layer, "out_scale", 1.0))], dtype=np.float32),
                zero_point=int(getattr(layer, "out_zp", int(desc.out_zp))),
            )
        for port, in_nm in enumerate(info["input_names"]):
            in_s = str(in_nm)
            if in_s in tensors_map:
                continue
            if port == 0:
                in_dt = _dtype_code_or_fail(int(desc.in_dtype), f"layer[{layer.name}].in_dtype")
                in_sc = float(getattr(layer, "in1_scale", 1.0))
                in_zp = int(getattr(layer, "in_zp", int(desc.in_zp)))
            else:
                in_dt = _dtype_code_or_fail(
                    int(getattr(layer, "in2_dtype", layer.in_dtype)),
                    f"layer[{layer.name}].in2_dtype",
                )
                in_sc = float(getattr(layer, "in2_scale", 1.0))
                in_zp = int(getattr(layer, "in2_zp", 0))
            tensors_map[in_s] = TensorIR(
                name=in_s,
                shape_nhwc=(max(1, int(desc.in_h)), max(1, int(desc.in_w)), max(1, int(desc.in_c))),
                dtype=DType(in_dt),
                scale=np.asarray([in_sc], dtype=np.float32),
                zero_point=in_zp,
            )

    strided_roots: set[str] = set()
    pad64_roots: set[str] = set()
    tile_blocked_roots: set[str] = set()
    for info in layer_infos:
        desc = info["desc"]
        fl = int(info["flags"])
        op_i = info["op"]
        in_nms = info["input_names"]
        out_nm = str(info["output_name"])
        if in_nms:
            r0 = resolve_alias_root(alias_parent, str(in_nms[0]))
            if fl & int(LayerFlags.STRIDED_IN):
                strided_roots.add(r0)
            if fl & int(LayerFlags.PAD64_IN):
                pad64_roots.add(r0)
            if fl & int(LayerFlags.TILE_BLOCKED_IN):
                tile_blocked_roots.add(r0)
        if len(in_nms) >= 2 and op_i != OpType.WHERE_SELECT:
            r1 = resolve_alias_root(alias_parent, str(in_nms[1]))
            if int(desc.reserved5) & int(SUBFLAG_STRIDED_IN2):
                strided_roots.add(r1)
            if int(desc.reserved0) & int(R0_PAD64_IN2):
                pad64_roots.add(r1)
            if (
                op_i in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL)
                and (fl & int(LayerFlags.TILE_BLOCKED_IN)) != 0
                and (fl & int(LayerFlags.BROADCAST_IN2)) == 0
            ):
                tile_blocked_roots.add(r1)
        ro = resolve_alias_root(alias_parent, out_nm)
        if fl & int(LayerFlags.STRIDED_OUT):
            strided_roots.add(ro)
        if fl & int(LayerFlags.PAD64_OUT):
            pad64_roots.add(ro)
        if fl & int(LayerFlags.TILE_BLOCKED_OUT):
            tile_blocked_roots.add(ro)

    if tile_blocked_roots and not policy.enable_tile_blocked_internal:
        raise LayoutNormalizeError(
            f"Lowered program contains internal TILE_BLOCKED roots {sorted(tile_blocked_roots)} "
            "but placement_policy.enable_tile_blocked_internal=False; lower/compile with "
            "internal_tile_blocked='off' or allow_tile_blocked=False.",
            code="TILE_BLOCKED_POLICY_MISMATCH",
        )
    state_pairs = (
        ((str(state_ctx["in_ir"]), str(state_ctx["out_ir"])),)
        if state_ctx is not None
        else ()
    )
    try:
        return plan_activation_placement(
            layer_list,
            tensors_map,
            input_names,
            output_names,
            hw_config,
            alias_parent=alias_parent,
            strided_roots=strided_roots,
            pad64_roots=pad64_roots,
            tile_blocked_roots=tile_blocked_roots,
            reshaped_roots=reshaped_roots,
            state_inout_pairs=state_pairs,
            policy=policy,
        )
    except ActivationPlacementError as exc:
        raise LayoutNormalizeError(str(exc), code=exc.code) from exc


def _validate_and_bind_activation_placement(
    *,
    placement: ActivationPlacementPlan,
    layers: Sequence[LayerIR],
    layer_infos: Sequence[dict[str, Any]],
    activation_specs: Sequence[dict[str, Any]],
    io_activation_indices: Sequence[int],
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    hw_config: HardwareConfig,
    state_ctx: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate ADR-0026 invariants on ``placement`` and bind staging copies to lowered layers."""
    try:
        validate_placement_plan(placement)
    except ActivationPlacementError as exc:
        raise LayoutNormalizeError(str(exc), code=exc.code) from exc

    if int(placement.total_onchip_bytes) > int(hw_config.onchip_arena_bytes):
        raise LayoutNormalizeError(
            f"ActivationPlacementPlan total_onchip_bytes={placement.total_onchip_bytes} exceeds "
            f"target onchip_arena_bytes={hw_config.onchip_arena_bytes}.",
            code="ONCHIP_CAPACITY_EXCEEDED",
        )

    alias_parent, _reshaped = build_alias_map(list(layers))
    in_roots = {resolve_alias_root(alias_parent, n) for n in input_names}
    out_roots = {resolve_alias_root(alias_parent, n) for n in output_names}
    state_io_roots = {resolve_alias_root(alias_parent, n) for n in placement.state_inout_roots}
    if state_ctx is not None:
        state_io_roots.add(resolve_alias_root(alias_parent, str(state_ctx["in_ir"])))
        state_io_roots.add(resolve_alias_root(alias_parent, str(state_ctx["out_ir"])))

    for rname, dec in sorted(placement.roots.items()):
        if int(dec.layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
            raise LayoutNormalizeError(
                f"Placement root '{rname}' uses forbidden LayoutKind.TILED_BLOCKED (2).",
                code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
            )

    io_ext_in_by_root: dict[str, int] = {}
    io_ext_out_by_root: dict[str, int] = {}
    for act_idx in io_activation_indices:
        ext_spec = activation_specs[int(act_idx)]
        ext_ir = str(ext_spec["ir_name"])
        ext_root = resolve_alias_root(alias_parent, ext_ir)
        ext_role_str = str(ext_spec["role"])
        if int(ext_spec["layout_kind"]) == int(ps.LayoutKind.TILED_BLOCKED):
            raise LayoutNormalizeError(
                f"External graph-{ext_role_str} tensor '{ext_spec['display_name']}' uses "
                "forbidden LayoutKind.TILED_BLOCKED (2).",
                code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
            )
        if bool(ext_spec["tile_blocked"]):
            raise LayoutNormalizeError(
                f"External graph-{ext_role_str} tensor '{ext_spec['display_name']}' cannot use "
                "a tile-blocked view (ADR-0026 restricts tile-blocked roots to internal pure-HW roots).",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if int(ext_spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP):
            code = (
                "STATE_INOUT_ONCHIP_FORBIDDEN"
                if ext_root in state_io_roots
                else "EXTERNAL_IO_ONCHIP_FORBIDDEN"
            )
            raise LayoutNormalizeError(
                f"External graph-{ext_role_str} tensor '{ext_spec['display_name']}' must remain "
                "DDR host-visible (slot 0 / slot 5), never ONCHIP.",
                code=code,
            )
        act_role = (
            ActivationRole.STATE_INOUT
            if ext_root in state_io_roots
            else (
                ActivationRole.GRAPH_INPUT
                if ext_role_str == "input"
                else ActivationRole.GRAPH_OUTPUT
            )
        )
        dec = placement.root_decision(ext_root)
        if dec is not None:
            try:
                validate_external_io_view(
                    name=ext_root,
                    role=act_role,
                    buffer_slot=dec.buffer_slot,
                    space_id=dec.space_id,
                    layout_kind=dec.layout_kind,
                    tile_blocked=dec.is_tile_blocked,
                    host_visible=dec.host_visible,
                )
            except ActivationPlacementError as exc:
                raise LayoutNormalizeError(str(exc), code=exc.code) from exc
        if ext_role_str == "input":
            io_ext_in_by_root.setdefault(ext_root, int(act_idx))
        elif ext_role_str == "output":
            io_ext_out_by_root.setdefault(ext_root, int(act_idx))

    for rname in sorted(placement.tile_blocked_roots):
        if rname in in_roots or rname in out_roots or rname in state_io_roots:
            raise LayoutNormalizeError(
                f"External graph-IO or STATE_INOUT root '{rname}' cannot be tile-blocked.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
    for info in layer_infos:
        l_fl = int(info["flags"])
        in_nms = info["input_names"]
        if in_nms and (l_fl & int(LayerFlags.TILE_BLOCKED_IN)) != 0 and (l_fl & int(LayerFlags.IM2COL_NEEDED)) == 0:
            r0 = resolve_alias_root(alias_parent, str(in_nms[0]))
            if r0 in in_roots or r0 in out_roots or r0 in state_io_roots:
                raise LayoutNormalizeError(
                    f"Layer '{info['layer'].name}' binds external graph-IO/STATE_INOUT root '{r0}' "
                    "with TILE_BLOCKED_IN.",
                    code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                )
            if r0 not in placement.tile_blocked_roots:
                raise LayoutNormalizeError(
                    f"Layer '{info['layer'].name}' sets TILE_BLOCKED_IN on root '{r0}' not enabled "
                    "in ActivationPlacementPlan.tile_blocked_roots.",
                    code="TILE_BLOCKED_POLICY_MISMATCH",
                )
            if (
                len(in_nms) >= 2
                and info["op"] in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL)
                and (l_fl & int(LayerFlags.BROADCAST_IN2)) == 0
            ):
                r1 = resolve_alias_root(alias_parent, str(in_nms[1]))
                if r1 in in_roots or r1 in out_roots or r1 in state_io_roots:
                    raise LayoutNormalizeError(
                        f"Layer '{info['layer'].name}' binds external graph-IO/STATE_INOUT root '{r1}' "
                        "on input2 with TILE_BLOCKED_IN.",
                        code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                    )
                if r1 not in placement.tile_blocked_roots:
                    raise LayoutNormalizeError(
                        f"Layer '{info['layer'].name}' sets TILE_BLOCKED_IN on input2 root '{r1}' "
                        "not enabled in ActivationPlacementPlan.tile_blocked_roots.",
                        code="TILE_BLOCKED_POLICY_MISMATCH",
                    )
        if (l_fl & int(LayerFlags.TILE_BLOCKED_OUT)) != 0:
            ro = resolve_alias_root(alias_parent, str(info["output_name"]))
            if ro in in_roots or ro in out_roots or ro in state_io_roots:
                raise LayoutNormalizeError(
                    f"Layer '{info['layer'].name}' binds external graph-IO/STATE_INOUT root '{ro}' "
                    "with TILE_BLOCKED_OUT.",
                    code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                )
            if ro not in placement.tile_blocked_roots:
                raise LayoutNormalizeError(
                    f"Layer '{info['layer'].name}' sets TILE_BLOCKED_OUT on root '{ro}' not enabled "
                    "in ActivationPlacementPlan.tile_blocked_roots.",
                    code="TILE_BLOCKED_POLICY_MISMATCH",
                )

    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)
    consumers_by_root: dict[str, list[dict[str, Any]]] = {}
    producers_by_root: dict[str, list[dict[str, Any]]] = {}
    for info in layer_infos:
        out_r = resolve_alias_root(alias_parent, str(info["output_name"]))
        producers_by_root.setdefault(out_r, []).append(info)
        seen_in_r: set[str] = set()
        for nm in info["input_names"]:
            in_r = resolve_alias_root(alias_parent, str(nm))
            if in_r not in seen_in_r:
                seen_in_r.add(in_r)
                consumers_by_root.setdefault(in_r, []).append(info)

    copy_in_items: list[dict[str, Any]] = []
    copy_out_items: list[dict[str, Any]] = []
    effective_specs: list[StagingCopySpec] = []
    seen_roots: set[str] = set()

    for spec in placement.staging_copies:
        try:
            validate_staging_copy_spec(spec, dma_bytes=dma_bytes)
        except ActivationPlacementError as exc:
            raise LayoutNormalizeError(str(exc), code=exc.code) from exc
        if int(spec.num_rows) > _COPY2D_SINGLE_DESC_MAX_ROWS:
            raise LayoutNormalizeError(
                f"Staging COPY_2D for '{spec.root_name}' num_rows={spec.num_rows} exceeds single "
                f"descriptor cap {_COPY2D_SINGLE_DESC_MAX_ROWS} (would emit >1 COPY_2D descriptor).",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        if HWFeature.POINTWISE not in hw_config.features:
            raise LayoutNormalizeError(
                f"Staging COPY_2D for '{spec.root_name}' requires HWFeature.POINTWISE.",
                code="MISSING_POINTWISE_FEATURE",
            )
        rname = resolve_alias_root(alias_parent, str(spec.root_name))
        if rname in state_io_roots:
            raise LayoutNormalizeError(
                f"STATE_INOUT root '{rname}' cannot be staged to ONCHIP.",
                code="STATE_INOUT_ONCHIP_FORBIDDEN",
            )
        if rname in placement.tile_blocked_roots:
            raise LayoutNormalizeError(
                f"Internal tile-blocked root '{rname}' cannot emit extra COPY_2D staging descriptors.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        if rname in in_roots and rname in out_roots:
            raise LayoutNormalizeError(
                f"Passthrough graph-IO root '{rname}' cannot be staged via COPY_2D.",
                code="INVALID_PLACEMENT",
            )
        if rname in seen_roots:
            raise LayoutNormalizeError(
                f"Duplicate staging COPY_2D for root '{rname}'; strictly 1 contiguous COPY_2D "
                "per staged root is allowed.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        seen_roots.add(rname)

        if spec.direction == StagingDirection.COPY_IN:
            ext_idx = io_ext_in_by_root.get(rname)
            if ext_idx is None:
                raise LayoutNormalizeError(
                    f"COPY_IN staging root '{rname}' does not match any external graph input.",
                    code="INVALID_PLACEMENT",
                )
        elif spec.direction == StagingDirection.COPY_OUT:
            ext_idx = io_ext_out_by_root.get(rname)
            if ext_idx is None:
                raise LayoutNormalizeError(
                    f"COPY_OUT staging root '{rname}' does not match any external graph output.",
                    code="INVALID_PLACEMENT",
                )
        else:
            raise LayoutNormalizeError(
                f"Unknown staging direction {spec.direction!r}.",
                code="INVALID_PLACEMENT",
            )

        ext_spec = activation_specs[ext_idx]
        ext_dtype = int(ext_spec["dtype"])
        if ext_dtype not in (int(DType.INT8), int(DType.UINT8)):
            raise LayoutNormalizeError(
                f"Staging COPY_2D for '{rname}' requires 8-bit activation dtype, got {ext_dtype}.",
                code="INVALID_PLACEMENT",
            )
        if bool(ext_spec["is_prepack"]):
            raise LayoutNormalizeError(
                f"Prepacked graph input '{rname}' cannot be staged with raw COPY_2D.",
                code="INVALID_PLACEMENT",
            )
        if int(ext_spec["layout_kind"]) != int(ps.LayoutKind.RAW):
            raise LayoutNormalizeError(
                f"External graph-IO root '{rname}' must be row-major LayoutKind.RAW for COPY_2D staging.",
                code="INVALID_EXTERNAL_LAYOUT",
            )
        ext_eb = max(1, dtype_element_bytes(ext_dtype))
        ext_row_bytes = int(ext_spec["cols"]) * ext_eb
        if (
            int(ext_spec["rows"]) != int(spec.num_rows)
            or int(ext_spec["row_stride_bytes"]) != int(spec.row_bytes)
            or ext_row_bytes != int(spec.row_bytes)
        ):
            raise LayoutNormalizeError(
                f"Staging COPY_2D geometry for '{rname}' "
                f"(rows={spec.num_rows}, row_bytes={spec.row_bytes}) does not match contiguous "
                f"row-major external tensor (rows={ext_spec['rows']}, row_bytes={ext_row_bytes}, "
                f"stride={ext_spec['row_stride_bytes']}).",
                code="SCATTER_COPY2D_FORBIDDEN",
            )

        cons_infos = consumers_by_root.get(rname, [])
        prod_infos = producers_by_root.get(rname, [])

        def _is_pure_hw_layer(layer_info: dict[str, Any]) -> bool:
            return bool(layer_info["is_hw"]) and (
                int(layer_info["flags"]) & int(LayerFlags.IM2COL_NEEDED)
            ) == 0

        if spec.direction == StagingDirection.COPY_IN:
            if not cons_infos:
                raise LayoutNormalizeError(
                    f"COPY_IN staging root '{rname}' has no lowered consumer layers.",
                    code="INVALID_STAGING_CONSUMERS",
                )
            for c_info in cons_infos:
                if not _is_pure_hw_layer(c_info):
                    raise LayoutNormalizeError(
                        f"COPY_IN staging root '{rname}' has non-pure-HW consumer layer "
                        f"'{c_info['layer'].name}' (CPU fallback / IM2COL cannot read ONCHIP).",
                        code="HYBRID_CPU_CONSUMER_FORBIDDEN",
                    )
            anchor_orig_i = min(int(c_info["layer_index"]) for c_info in cons_infos)
        else:
            if len(prod_infos) != 1:
                raise LayoutNormalizeError(
                    f"COPY_OUT staging root '{rname}' must have exactly 1 producer layer "
                    f"(found {len(prod_infos)}).",
                    code="INVALID_STAGING_PRODUCER",
                )
            prod_info = prod_infos[0]
            if not _is_pure_hw_layer(prod_info):
                raise LayoutNormalizeError(
                    f"COPY_OUT staging root '{rname}' producer layer '{prod_info['layer'].name}' "
                    "is not pure-HW.",
                    code="HYBRID_CPU_CONSUMER_FORBIDDEN",
                )
            if spec.producer_layer_name and str(prod_info["layer"].name) != str(spec.producer_layer_name):
                raise LayoutNormalizeError(
                    f"COPY_OUT staging root '{rname}' producer mismatch: "
                    f"spec={spec.producer_layer_name!r}, lowered={prod_info['layer'].name!r}.",
                    code="INVALID_STAGING_PRODUCER",
                )
            for c_info in cons_infos:
                if not _is_pure_hw_layer(c_info):
                    raise LayoutNormalizeError(
                        f"COPY_OUT staging root '{rname}' has non-pure-HW consumer layer "
                        f"'{c_info['layer'].name}'.",
                        code="HYBRID_CPU_CONSUMER_FORBIDDEN",
                    )
            anchor_orig_i = int(prod_info["layer_index"])

        try:
            eff_spec = spec.with_external_offset(int(ext_spec["offset"]))
            validate_staging_copy_spec(eff_spec, dma_bytes=dma_bytes)
        except ActivationPlacementError as exc:
            raise LayoutNormalizeError(str(exc), code=exc.code) from exc

        item = {
            "spec": eff_spec,
            "root_name": rname,
            "ext_idx": int(ext_idx),
            "anchor_orig_i": int(anchor_orig_i),
        }
        effective_specs.append(eff_spec)
        if eff_spec.direction == StagingDirection.COPY_IN:
            copy_in_items.append(item)
        else:
            copy_out_items.append(item)

    return {
        "alias_parent": alias_parent,
        "copy_in_items": copy_in_items,
        "copy_out_items": copy_out_items,
        "effective_specs": tuple(effective_specs),
    }


def _make_empty_const_tensor_spec(
    *,
    kind: str,
    display_name: str,
    slot: int,
    name_ref: int,
    step_index: int,
) -> dict[str, Any]:
    """Build a canonical zero-span weight/epilogue TensorDesc spec for a non-parameterized step."""
    return {
        "kind": str(kind),
        "display_name": str(display_name),
        "role": str(kind),
        "layer_index": int(step_index),
        "slot": int(slot),
        "offset": 0,
        "span_len": 0,
        "rows": 1,
        "cols": 1,
        "dtype": int(DType.INT8),
        "packed4": False,
        "layout_kind": int(ps.LayoutKind.RAW),
        "row_stride_bytes": 1,
        "elem_strides": (1, 1),
        "byte_strides": (1, 1),
        "valid_m": 0,
        "valid_n": 0,
        "valid_k": 0,
        "zp": 0,
        "scale_value": 1.0,
        "scale_rel": None,
        "quant_mode": int(ps.QuantMode.NONE),
        "quant_zero_point": 0,
        "scale_values": None,
        "scale_count": 0,
        "zp_bytes": b"",
        "group_size": 0,
        "zp_rel": None,
        "source_op_index": NORMALIZE_SOURCE_NONE,
        "name_ref": int(name_ref),
        "tile_blocked": False,
        "is_prepack": False,
    }


def _build_staging_copy_layer_desc(
    spec: StagingCopySpec,
    *,
    src_tensor: ps.TensorDesc,
    dst_tensor: ps.TensorDesc,
) -> LayerDesc:
    """Build a canonical pure-HW single-descriptor contiguous row-major ``COPY_2D`` ``LayerDesc``."""
    is_copy_in = spec.direction == StagingDirection.COPY_IN
    dtype_code = int(src_tensor.dtype)
    zp_val = int(src_tensor.quant.zero_point)
    out_dtype_field = (dtype_code & 0xFF) | (
        int(LAYER_SPACE_OUT_ONCHIP) if is_copy_in else int(LAYER_SPACE_IN_ONCHIP)
    )
    num_rows = int(spec.num_rows)
    cols = int(src_tensor.dims[1])
    row_bytes = int(spec.row_bytes)
    clamp_min = -128 if dtype_code == int(DType.INT8) else 0
    clamp_max = 127 if dtype_code == int(DType.INT8) else 255
    return LayerDesc(
        op_type=int(spec.step_op_type),
        act_type=int(ActType.NONE),
        in_dtype=int(dtype_code),
        w_dtype=int(DType.INT8),
        out_dtype=int(out_dtype_field),
        flags=int(LayerFlags.HW_ACCELERATED),
        in_h=int(num_rows),
        in_w=1,
        in_c=int(cols),
        out_h=int(num_rows),
        out_w=1,
        out_c=int(cols),
        m_padded=int(num_rows),
        n_padded=int(row_bytes),
        k_padded=int(row_bytes),
        kernel_packed=0,
        in_arena_off=int(src_tensor.spans[0].byte_offset),
        in2_arena_off=0,
        out_arena_off=int(dst_tensor.spans[0].byte_offset),
        weight_pkg_off=0,
        epilogue_pkg_off=0,
        pads_packed=0,
        clamp_min=int(clamp_min),
        clamp_max=int(clamp_max),
        in_zp=int(zp_val),
        out_zp=int(zp_val),
        reserved0=0,
        reserved1=0,
        reserved2=0,
        reserved3=0,
        reserved4=0,
        reserved5=0,
    )


def layout_normalize_full(
    graph_ir: GraphIR,
    lowered: LoweredProgram,
    *,
    padded_row_align_bytes: int | None = None,
    state_inout: str | tuple[str, str] | Sequence[str | tuple[str, str]] | None = None,
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
) -> NormalizedPlan:
    """Full canonical v6 layout/quant/constants normalization for every lowered layer.

    Consumes WP2 ``LoweredProgram`` metadata (``effective_layers``, tensor input/output names,
    source-op provenance, weight/epilogue blob ranges, entry prepack specs) and optionally an
    ADR-0026 :class:`ActivationPlacementPlan` (or :class:`ActivationPlacementPolicy`).  Returns a
    ``NormalizedPlan`` with canonical v6 buffers (6 slots, or 7 when slot 4 is ONCHIP and slot 6
    is the DDR arena sibling), canonical tensors (IO/activation/staged ONCHIP shadows/weight/
    epilogue), strict 1:1 ``NormalizedStep <-> OpRecord`` entries including any standalone pure-HW
    single-descriptor ``COPY_2D`` staging steps (reusing ``OpType.SLICE``/``OpType.CONCAT``), and
    LCP2 ``CONSTANTS`` (weights, epilogue, params, aux, op_records, io_records).
    """
    if not isinstance(graph_ir, GraphIR):
        raise TypeError(f"graph_ir must be GraphIR, got {type(graph_ir).__name__}.")
    if not isinstance(lowered, LoweredProgram):
        raise TypeError(f"lowered must be LoweredProgram, got {type(lowered).__name__}.")
    if activation_placement is not None and placement_policy is not None:
        raise LayoutNormalizeError(
            "Pass either activation_placement or placement_policy to layout_normalize_full, not both.",
            code="INVALID_PLACEMENT",
        )
    if activation_placement is not None and not isinstance(activation_placement, ActivationPlacementPlan):
        raise LayoutNormalizeError(
            f"activation_placement must be ActivationPlacementPlan, got {type(activation_placement).__name__}.",
            code="INVALID_PLACEMENT",
        )
    if placement_policy is not None and not isinstance(placement_policy, ActivationPlacementPolicy):
        raise LayoutNormalizeError(
            f"placement_policy must be ActivationPlacementPolicy, got {type(placement_policy).__name__}.",
            code="INVALID_POLICY",
        )
    hw_config = lowered.hw_config
    if not isinstance(hw_config, HardwareConfig):
        raise LayoutNormalizeError("Lowered program does not carry an explicit HardwareConfig.")
    try:
        hw_config.validate()
    except Exception as exc:  # noqa: BLE001 - normalize all geometry/config failures
        raise LayoutNormalizeError(f"Invalid target HardwareConfig: {exc}") from exc
    geom = geometry_for_hw(hw_config)
    required_features = int(lowered.required_features)
    if (required_features & ~int(hw_config.feature_mask)) != 0:
        raise LayoutNormalizeError(
            f"Lowered program requires features 0x{required_features:X} outside target mask "
            f"0x{int(hw_config.feature_mask):X}."
        )
    align_override: int | None = None
    if padded_row_align_bytes is not None:
        align_override = int(padded_row_align_bytes)
        if align_override <= 0 or (align_override & (align_override - 1)) != 0:
            raise LayoutNormalizeError(
                f"padded_row_align_bytes must be a positive power of two, got {padded_row_align_bytes!r}."
            )
    raw_state_inout = state_inout if state_inout is not None else getattr(lowered, "_state_inout", None)
    try:
        state_pair = pp.parse_state_inout_spec(raw_state_inout)
    except ValueError as exc:
        raise LayoutNormalizeError(str(exc)) from exc

    layers = tuple(lowered.effective_layers)
    descs = tuple(lowered.layer_descs)
    n_layers = len(descs)
    if n_layers <= 0 or len(layers) != n_layers:
        raise LayoutNormalizeError(
            f"Lowered program must provide matching non-empty effective_layers/descs "
            f"(layers={len(layers)}, descs={len(descs)})."
        )
    if len(lowered.layer_input_names) != n_layers:
        raise LayoutNormalizeError(
            f"LoweredProgram.layer_input_names has {len(lowered.layer_input_names)} entries; "
            f"expected {n_layers}."
        )
    if len(lowered.layer_output_names) != n_layers:
        raise LayoutNormalizeError(
            f"LoweredProgram.layer_output_names has {len(lowered.layer_output_names)} entries; "
            f"expected {n_layers}."
        )
    if len(lowered.layer_weight_ranges) != n_layers:
        raise LayoutNormalizeError(
            f"LoweredProgram.layer_weight_ranges has {len(lowered.layer_weight_ranges)} entries; "
            f"expected {n_layers}."
        )
    if len(lowered.layer_epilogue_ranges) != n_layers:
        raise LayoutNormalizeError(
            f"LoweredProgram.layer_epilogue_ranges has {len(lowered.layer_epilogue_ranges)} entries; "
            f"expected {n_layers}."
        )
    layer_input_names = tuple(tuple(str(x) for x in names) for names in lowered.layer_input_names)
    layer_output_names = tuple(str(x) for x in lowered.layer_output_names)
    weight_ranges = tuple((int(r[0]), int(r[1])) for r in lowered.layer_weight_ranges)
    epilogue_ranges = tuple((int(r[0]), int(r[1])) for r in lowered.layer_epilogue_ranges)
    weights_blob = bytes(lowered.weights_blob)
    epilogue_blob = bytes(lowered.epilogue_blob)
    for label, blob, ranges in (
        ("weights", weights_blob, weight_ranges),
        ("epilogue", epilogue_blob, epilogue_ranges),
    ):
        prev_end = 0
        for idx, (off, length) in enumerate(ranges):
            if off < 0 or length < 0 or off + length > len(blob):
                raise LayoutNormalizeError(
                    f"Layer {idx} {label} range [{off},{off + length}) exceeds blob size {len(blob)}."
                )
            if off < prev_end:
                raise LayoutNormalizeError(
                    f"Layer {idx} {label} range offset {off} overlaps prior range end {prev_end}."
                )
            prev_end = off + length
    for i, desc in enumerate(descs):
        w_off, w_len = weight_ranges[i]
        e_off, e_len = epilogue_ranges[i]
        if w_len > 0 and int(desc.weight_pkg_off) != w_off:
            raise LayoutNormalizeError(
                f"Layer {i} desc.weight_pkg_off={desc.weight_pkg_off} != weight range offset {w_off}."
            )
        if e_len > 0 and int(desc.epilogue_pkg_off) != e_off:
            raise LayoutNormalizeError(
                f"Layer {i} desc.epilogue_pkg_off={desc.epilogue_pkg_off} != epilogue range offset {e_off}."
            )

    arena_plan = dict(lowered.arena_plan)
    entry_prepack_specs = dict(getattr(lowered, "entry_prepack_specs", {}) or {})
    lowered_input_names = tuple(str(x) for x in (lowered.input_names or ()))
    lowered_output_names = tuple(str(x) for x in (lowered.output_names or ()))
    if not lowered_input_names:
        lowered_input_names = tuple(str(x) for x in (graph_ir.input_names or [graph_ir.input_name]))
    if not lowered_output_names:
        lowered_output_names = tuple(str(x) for x in (graph_ir.output_names or [graph_ir.output_name]))
    input_names = lowered_input_names
    output_names = lowered_output_names
    io_bindings = tuple(lowered.io_bindings)
    if not io_bindings:
        raise LayoutNormalizeError("Lowering produced no io_bindings; cannot normalize IO tensors.")

    # Bind io_bindings to internal IR tensor names in lowered IO order.
    binding_ir_names: list[str] = []
    binding_is_output: list[bool] = []
    if len(io_bindings) == len(input_names) + len(output_names):
        for b_idx, binding in enumerate(io_bindings):
            if b_idx < len(input_names):
                ir_name = input_names[b_idx]
                is_out = False
            else:
                ir_name = output_names[b_idx - len(input_names)]
                is_out = True
            direction = int(getattr(binding, "direction", IO_DIR_INPUT))
            if direction == IO_DIR_OUTPUT:
                is_out = True
            elif direction == IO_DIR_INPUT:
                is_out = False
            binding_ir_names.append(str(ir_name))
            binding_is_output.append(bool(is_out))
    else:
        for idx, binding in enumerate(io_bindings):
            name = str(getattr(binding, "name", ""))
            if name in input_names and name not in output_names:
                binding_ir_names.append(name)
                binding_is_output.append(False)
            elif name in output_names and name not in input_names:
                binding_ir_names.append(name)
                binding_is_output.append(True)
            elif name in input_names:
                binding_ir_names.append(name)
                binding_is_output.append(False)
            elif name in output_names:
                binding_ir_names.append(name)
                binding_is_output.append(True)
            else:
                raise LayoutNormalizeError(
                    f"IO binding {idx} name {name!r} does not match lowered inputs/outputs "
                    f"({input_names}, {output_names})."
                )
        # Preserve logical input/output binding order if state_inout bindings were interleaved.
        n_in = sum(1 for flag in binding_is_output if not flag)
        if n_in != len(input_names):
            # Fall back to matching by name sets; direction remains authoritative.
            pass

    # Source-op provenance policy from WP2 metadata.
    source_indices: list[int] = []
    if len(lowered.layer_source_op_indices) == n_layers:
        raw_source_indices = [int(x) for x in lowered.layer_source_op_indices]
    else:
        raw_source_indices = [
            int(getattr(layer, "source_op_index", NORMALIZE_SOURCE_NONE))
            for layer in layers
        ]
    for i, src in enumerate(raw_source_indices):
        if src == NORMALIZE_SOURCE_NONE:
            source_indices.append(src)
            continue
        if src < 0 or src > int(ps.LP_MAX_SOURCE_OPS):
            raise LayoutNormalizeError(
                f"Layer {i} has invalid source_op_index {src}."
            )
        source_indices.append(int(src))
    source_op_count = int(lowered.source_op_count)
    if source_op_count <= 0:
        valid_src = [s for s in source_indices if s != NORMALIZE_SOURCE_NONE]
        source_op_count = (max(valid_src) + 1) if valid_src else 0
    if source_op_count > int(ps.LP_MAX_SOURCE_OPS) + 1:
        raise LayoutNormalizeError(
            f"source_op_count {source_op_count} exceeds LP_MAX_SOURCE_OPS+1 ({int(ps.LP_MAX_SOURCE_OPS) + 1})."
        )
    for i, src in enumerate(source_indices):
        if src != NORMALIZE_SOURCE_NONE and src >= source_op_count:
            raise LayoutNormalizeError(
                f"Layer {i} source_op_index {src} exceeds source_op_count {source_op_count}."
            )

    # Walk layers once to collect per-tensor layout/stride uses and basic metadata.
    use_strides: dict[str, list[dict[str, Any]]] = {}
    producer_source_by_name: dict[str, int] = {}

    def _add_use(
        tensor_name: str,
        stride_bytes: int,
        tile_blocked: bool,
        role: str,
        layer_idx: int,
    ) -> None:
        use_strides.setdefault(tensor_name, []).append({
            "stride_bytes": int(stride_bytes),
            "tile_blocked": bool(tile_blocked),
            "role": role,
            "layer_index": int(layer_idx),
        })

    layer_infos: list[dict[str, Any]] = []
    for i, (layer, desc) in enumerate(zip(layers, descs)):
        try:
            op = OpType(int(desc.op_type))
        except ValueError as exc:
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' has unknown OpType code {int(desc.op_type)}."
            ) from exc
        in_names = layer_input_names[i]
        out_name = layer_output_names[i]
        for nm in (*in_names, out_name):
            if nm not in arena_plan:
                raise LayoutNormalizeError(
                    f"Layer '{layer.name}' references tensor '{nm}' missing from lowered.arena_plan."
                )
        flags = int(desc.flags)
        is_hw = bool(flags & int(LayerFlags.HW_ACCELERATED))
        eb_in = max(1, dtype_element_bytes(int(desc.in_dtype)))
        eb_out = max(1, dtype_element_bytes(int(desc.out_dtype) & 0xFF))
        input_use_strides: list[int] = []
        where_roles = (
            _where_operand_roles(layer, in_names) if op == OpType.WHERE_SELECT else ()
        )
        for port, nm in enumerate(in_names):
            if op == OpType.WHERE_SELECT:
                stride_bytes, tile_blocked = _where_operand_use(
                    geom,
                    layer,
                    desc,
                    flags,
                    where_roles[port],
                    nm,
                    graph_ir.tensors.get(nm),
                )
            else:
                if port == 0:
                    strided = bool(flags & int(LayerFlags.STRIDED_IN))
                    pad64 = bool(flags & int(LayerFlags.PAD64_IN))
                    tile_blocked = bool(flags & int(LayerFlags.TILE_BLOCKED_IN))
                    base_cols = max(1, int(desc.in_c))
                    eb = eb_in
                elif port == 1:
                    strided = bool(int(desc.reserved5) & int(SUBFLAG_STRIDED_IN2))
                    pad64 = bool(int(desc.reserved0) & int(R0_PAD64_IN2))
                    tile_blocked = (
                        op in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL)
                        and bool(flags & int(LayerFlags.TILE_BLOCKED_IN))
                        and not bool(flags & int(LayerFlags.BROADCAST_IN2))
                    )
                    if op == OpType.BATCHED_MATMUL:
                        t2 = graph_ir.tensors.get(nm)
                        base_cols = int(t2.shape_nhwc[2]) if t2 is not None else max(1, int(desc.in_c))
                    else:
                        base_cols = max(1, int(desc.in_c))
                    eb = max(1, dtype_element_bytes(int(getattr(layer, "in2_dtype", layer.in_dtype))))
                else:
                    strided = False
                    pad64 = False
                    tile_blocked = False
                    t_extra = graph_ir.tensors.get(nm)
                    base_cols = int(t_extra.shape_nhwc[2]) if t_extra is not None else max(1, int(desc.in_c))
                    eb = eb_in
                stride_bytes = _compute_use_stride(
                    geom,
                    base_cols,
                    strided=strided,
                    pad64=pad64,
                    tile_blocked=tile_blocked,
                    elem_bytes=eb,
                )
            input_use_strides.append(stride_bytes)
            _add_use(nm, stride_bytes, tile_blocked, "consumer", i)
        out_strided = bool(flags & int(LayerFlags.STRIDED_OUT))
        out_pad64 = bool(flags & int(LayerFlags.PAD64_OUT))
        out_tile_blocked = bool(flags & int(LayerFlags.TILE_BLOCKED_OUT))
        out_stride_bytes = _compute_use_stride(
            geom,
            max(1, int(desc.out_c)),
            strided=out_strided,
            pad64=out_pad64,
            tile_blocked=out_tile_blocked,
            elem_bytes=eb_out,
        )
        _add_use(out_name, out_stride_bytes, out_tile_blocked, "producer", i)
        producer_source_by_name.setdefault(out_name, source_indices[i])
        layer_infos.append({
            "layer_index": int(i),
            "layer": layer,
            "desc": desc,
            "op": op,
            "flags": flags,
            "is_hw": is_hw,
            "input_names": in_names,
            "output_name": out_name,
            "input_use_strides": tuple(input_use_strides),
            "output_use_stride": int(out_stride_bytes),
            "out_tile_blocked": bool(out_tile_blocked),
        })
    producer_info_by_name: dict[str, dict[str, Any]] = {}
    for info in layer_infos:
        producer_info_by_name.setdefault(str(info["output_name"]), info)

    # Name table: graph, IO binding names, activation tensor names, layer/weight/epilogue names.
    name_table = _NameTable()
    name_table.add(graph_ir.name or lowered.graph_name, "graph")
    io_name_refs = [
        name_table.add(binding.name, f"io_{idx}")
        for idx, binding in enumerate(io_bindings)
    ]

    input_name_set = set(input_names)
    output_name_set = set(output_names)
    activation_specs: list[dict[str, Any]] = []
    act_index_by_name: dict[str, int] = {}

    def _make_activation_spec(
        *,
        ir_name: str,
        display_name: str,
        role: str,
        slot: int,
        binding: Any | None,
        name_ref: int,
        source_op_index: int,
        io_binding_index: int | None = None,
    ) -> dict[str, Any]:
        graph_t = graph_ir.tensors.get(ir_name)
        rows: int | None = None
        cols: int | None = None
        dtype_code: int | None = None
        zp_val: int | None = None
        scale_val: float | None = None
        if graph_t is not None:
            h, w, c = (int(graph_t.shape_nhwc[0]), int(graph_t.shape_nhwc[1]), int(graph_t.shape_nhwc[2]))
            if h <= 0 or w <= 0 or c <= 0:
                raise LayoutNormalizeError(
                    f"Tensor '{ir_name}' has non-positive shape {(h, w, c)}."
                )
            rows = h * w
            cols = c
            dtype_code = _dtype_code_or_fail(graph_t.dtype, f"tensor[{ir_name}].dtype")
            zp_val = int(graph_t.zero_point)
            scale_val = float(_float32_scalar(graph_t.scale, f"tensor[{ir_name}].scale"))
        if binding is not None:
            if rows is None or cols is None:
                # Prefer producer/consumer descriptor geometry over binding-shape heuristics.
                fallback_cols = None
                for info in layer_infos:
                    if info["output_name"] == ir_name:
                        d = info["desc"]
                        rows = int(d.out_h) * int(d.out_w)
                        cols = int(d.out_c)
                        break
                    if ir_name in info["input_names"]:
                        d = info["desc"]
                        fallback_cols = max(1, int(d.in_c))
                if rows is None or cols is None:
                    rows, cols = _logical_cols_from_binding(binding, fallback_cols)
            dtype_code = _dtype_code_or_fail(int(binding.dtype), f"io[{io_binding_index}].dtype")
            zp_val = int(binding.zp)
            scale_val = float(np.float32(binding.scale))
            if not np.isfinite(scale_val):
                raise LayoutNormalizeError(
                    f"IO binding {io_binding_index} has non-finite scale {binding.scale!r}."
                )
        if rows is None or cols is None:
            found = False
            for info in layer_infos:
                if info["output_name"] == ir_name:
                    d = info["desc"]
                    rows = int(d.out_h) * int(d.out_w)
                    cols = int(d.out_c)
                    op_dtype = _dtype_code_or_fail(int(d.out_dtype) & 0xFF, f"layer[{info['layer'].name}].out_dtype")
                    if dtype_code is None:
                        dtype_code = op_dtype
                    if zp_val is None:
                        zp_val = int(getattr(info["layer"], "out_zp", int(d.out_zp)))
                    if scale_val is None:
                        scale_val = float(_float32_scalar(info["layer"].out_scale, f"layer[{info['layer'].name}].out_scale"))
                    found = True
                    break
                if ir_name in info["input_names"]:
                    d = info["desc"]
                    rows = int(d.in_h) * int(d.in_w)
                    cols = int(d.in_c)
                    op_dtype = _dtype_code_or_fail(int(d.in_dtype), f"layer[{info['layer'].name}].in_dtype")
                    if dtype_code is None:
                        dtype_code = op_dtype
                    if zp_val is None:
                        zp_val = int(getattr(info["layer"], "in_zp", int(d.in_zp)))
                    if scale_val is None:
                        scale_val = float(_float32_scalar(info["layer"].in1_scale, f"layer[{info['layer'].name}].in1_scale"))
                    found = True
                    break
            if not found or rows is None or cols is None or rows <= 0 or cols <= 0:
                raise LayoutNormalizeError(
                    f"Cannot derive shape/dtype metadata for tensor '{ir_name}'."
                )
        assert rows is not None and cols is not None
        rows = int(rows)
        cols = int(cols)
        if rows <= 0 or cols <= 0:
            raise LayoutNormalizeError(
                f"Tensor '{ir_name}' has non-positive normalized dims ({rows}, {cols})."
            )
        if dtype_code is None:
            raise LayoutNormalizeError(f"Tensor '{ir_name}' is missing dtype metadata.")
        dtype_code = _dtype_code_or_fail(dtype_code, f"tensor[{ir_name}].dtype")
        if zp_val is None:
            zp_val = 0
        if scale_val is None:
            scale_val = 1.0
        scale_f32 = float(np.float32(scale_val))
        if not np.isfinite(scale_f32):
            raise LayoutNormalizeError(f"Tensor '{ir_name}' has non-finite scale {scale_val!r}.")
        eb = max(1, dtype_element_bytes(dtype_code))
        packed4 = dtype_code in (int(DType.INT4), int(DType.UINT4))
        logical_row_bytes = ((cols + 1) // 2) if packed4 else cols * eb
        uses = use_strides.get(ir_name, ())
        tile_blocked = any(bool(u["tile_blocked"]) for u in uses)
        if tile_blocked:
            tile_blocked_names.append(ir_name)
            layout_warnings.append(
                f"tensor '{ir_name}' lowered with TILE_BLOCKED layout; v6 descriptor uses "
                f"RAW/ONCHIP storage layout fallback because litenpu_plan_loader.c rejects "
                f"LayoutKind TILED_BLOCKED (semantics preserved in OpRecord.layer_flags)."
            )
        is_prepack = False
        prepack_spec = entry_prepack_specs.get(ir_name)
        if binding is not None and int(getattr(binding, "prepack_kind", IO_PREPACK_NONE)) != int(IO_PREPACK_NONE):
            is_prepack = True
        if role == "input" and prepack_spec is not None:
            is_prepack = True
        hw_phys_stride: int | None = None
        hw_phys_span = 0
        producer_info = producer_info_by_name.get(ir_name)
        if producer_info is not None and bool(producer_info["is_hw"]):
            hw_phys_stride, hw_phys_span = _hw_output_physical_layout(
                producer_info["desc"], hw_config
            )
        cands: list[int] = [int(logical_row_bytes)]
        if binding is not None:
            bstride = int(getattr(binding, "row_stride_bytes", 0))
            if bstride > 0:
                cands.append(bstride)
        if prepack_spec is not None:
            cands.append(int(prepack_spec.row_stride_bytes))
        for u in uses:
            if not bool(u["tile_blocked"]):
                cands.append(int(u["stride_bytes"]))
        if hw_phys_stride is not None and not tile_blocked:
            cands.append(int(hw_phys_stride))
        if align_override is not None and not tile_blocked and not is_prepack:
            cands.append(dl.align_up_bytes(int(logical_row_bytes), align_override))
        row_stride_bytes = max(cands)
        if packed4:
            row_stride_bytes = max(row_stride_bytes, int(logical_row_bytes))
        else:
            row_stride_bytes = max(row_stride_bytes, int(logical_row_bytes))

        alloc = arena_plan.get(ir_name)
        alloc_size = int(alloc.size_bytes) if alloc is not None else 0
        alloc_onchip = bool(getattr(alloc, "onchip", False)) if alloc is not None else False
        if alloc_onchip:
            # ONCHIP is the storage-location layout kind; tile-blocked physical ordering is
            # preserved through OpRecord.layer_flags + span/offsets (TILED_BLOCKED layout kind
            # is rejected by the v6 loader hardening).
            layout_kind = int(ps.LayoutKind.ONCHIP)
        elif (not tile_blocked) and row_stride_bytes > int(logical_row_bytes):
            layout_kind = int(ps.LayoutKind.PADDED_ROW)
        else:
            layout_kind = int(ps.LayoutKind.RAW)
        if tile_blocked:
            # Loader hardening rejects TILED_BLOCKED; keep descriptor RAW/ONCHIP and preserve
            # semantics via OpRecord.layer_flags + original span/offsets.
            if not alloc_onchip:
                layout_kind = int(ps.LayoutKind.RAW)
        if packed4:
            elem_strides = (0, 0)
            byte_strides = (0, 0)
        else:
            elem_strides = (int(cols), 1)
            byte_strides = (int(row_stride_bytes), int(eb))

        if binding is not None and role in ("input", "output"):
            span_offset = int(binding.arena_offset)
            if span_offset < 0:
                raise LayoutNormalizeError(f"IO tensor '{ir_name}' has negative arena_offset.")
            if role == "input":
                if is_prepack:
                    spec_rows = int(prepack_spec.rows) if prepack_spec is not None and int(prepack_spec.rows) > 0 else rows
                    storage_bytes = int(spec_rows) * int(row_stride_bytes)
                else:
                    storage_bytes = int(binding.byte_size)
                computed = _span_bytes_for(rows, row_stride_bytes, logical_row_bytes)
                if tile_blocked:
                    computed = max(
                        computed,
                        _tile_blocked_bytes_for(rows, cols, hw_config.tile_m, hw_config.tile_k),
                    )
                # IO input descriptor spans stay at logical/prepack storage size (external
                # input length / golden fixtures are checked against that), while the slot-0
                # buffer size below is expanded to the lowering allocation to bound physical
                # hardware reads (K tails/dma padding).
                span_len = max(int(storage_bytes), int(computed))
            else:
                storage_bytes = int(binding.byte_size)
                computed = _span_bytes_for(rows, row_stride_bytes, logical_row_bytes)
                if tile_blocked:
                    computed = max(
                        computed,
                        _tile_blocked_bytes_for(rows, cols, hw_config.tile_m, hw_config.tile_k),
                    )
                if rows > 1 and row_stride_bytes > logical_row_bytes:
                    padded_span = rows * row_stride_bytes
                else:
                    padded_span = computed
                if rows > 1:
                    phys_span = int(hw_phys_span)
                    alloc_bound = int(alloc_size)
                else:
                    # Single-row outputs keep their logical span (output extraction/oracle
                    # comparisons check logical bytes); the slot-5 buffer still bounds any
                    # padded tail write via its alignment/sizing below.
                    phys_span = 0
                    alloc_bound = 0
                span_len = max(
                    int(storage_bytes), int(computed), int(padded_span),
                    phys_span, alloc_bound,
                )
        else:
            if alloc is None:
                raise LayoutNormalizeError(
                    f"Activation tensor '{ir_name}' missing from lowered.arena_plan."
                )
            span_offset = int(alloc.offset)
            computed = _span_bytes_for(rows, row_stride_bytes, logical_row_bytes)
            if tile_blocked:
                computed = max(
                    computed,
                    _tile_blocked_bytes_for(rows, cols, hw_config.tile_m, hw_config.tile_k),
                )
            padded_span = rows * row_stride_bytes if row_stride_bytes > logical_row_bytes else computed
            span_len = max(
                int(alloc_size), int(computed), int(padded_span), int(hw_phys_span)
            )
        if span_len <= 0:
            raise LayoutNormalizeError(
                f"Activation tensor '{ir_name}' normalized to non-positive span length {span_len}."
            )
        return {
            "kind": "activation",
            "ir_name": str(ir_name),
            "display_name": str(display_name),
            "role": str(role),
            "slot": int(slot),
            "offset": int(span_offset),
            "span_len": int(span_len),
            "rows": int(rows),
            "cols": int(cols),
            "dtype": int(dtype_code),
            "packed4": bool(packed4),
            "layout_kind": int(layout_kind),
            "row_stride_bytes": int(row_stride_bytes),
            "elem_strides": elem_strides,
            "byte_strides": byte_strides,
            "valid_m": int(rows),
            "valid_n": int(cols),
            "valid_k": int(cols),
            "zp": int(zp_val),
            "scale_value": float(scale_f32),
            "scale_rel": None,
            "quant_mode": int(ps.QuantMode.PER_TENSOR_AFFINE),
            "source_op_index": int(source_op_index),
            "name_ref": int(name_ref),
            "tile_blocked": bool(tile_blocked),
            "is_prepack": bool(is_prepack),
            "hw_phys_span": int(hw_phys_span),
            "binding_index": io_binding_index,
            "quant": None,
        }

    tile_blocked_names: list[str] = []
    layout_warnings: list[str] = []
    io_activation_indices: list[int] = []
    for b_idx, binding in enumerate(io_bindings):
        ir_name = binding_ir_names[b_idx]
        is_out = bool(binding_is_output[b_idx])
        role = "output" if is_out else "input"
        slot = BUFFER_SLOT_OUTPUT if is_out else BUFFER_SLOT_INPUT
        display_name = str(binding.name) if str(binding.name) else ir_name
        src_idx = producer_source_by_name.get(ir_name, NORMALIZE_SOURCE_NONE) if is_out else NORMALIZE_SOURCE_NONE
        spec = _make_activation_spec(
            ir_name=ir_name,
            display_name=display_name,
            role=role,
            slot=slot,
            binding=binding,
            name_ref=io_name_refs[b_idx],
            source_op_index=src_idx,
            io_binding_index=b_idx,
        )
        idx = len(activation_specs)
        activation_specs.append(spec)
        io_activation_indices.append(idx)
        if bool(spec["tile_blocked"]):
            raise LayoutNormalizeError(
                f"External graph-{role} tensor '{display_name}' cannot use a tile-blocked view "
                "(ADR-0026 restricts tile-blocked roots to internal pure-HW roots).",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if ir_name not in act_index_by_name:
            act_index_by_name[ir_name] = idx
        if display_name not in act_index_by_name:
            act_index_by_name[display_name] = idx

    # Strict v0 STATE_INOUT validation & shared-offset pairing (ADR-0018).
    state_ctx: dict[str, Any] | None = None
    if state_pair is not None:
        state_in_req, state_out_req = state_pair
        in_binding_positions = [
            b_idx for b_idx in range(len(io_bindings)) if not bool(binding_is_output[b_idx])
        ]
        out_binding_positions = [
            b_idx for b_idx in range(len(io_bindings)) if bool(binding_is_output[b_idx])
        ]
        in_bindings_seq = [io_bindings[b_idx] for b_idx in in_binding_positions]
        out_bindings_seq = [io_bindings[b_idx] for b_idx in out_binding_positions]
        onnx_in_names = tuple(str(x) for x in (getattr(graph_ir, "onnx_input_names", None) or input_names))
        onnx_out_names = tuple(str(x) for x in (getattr(graph_ir, "onnx_output_names", None) or output_names))

        state_in_idx = _find_state_io_index(
            state_in_req,
            ir_names=input_names,
            onnx_names=onnx_in_names,
            bindings=in_bindings_seq,
            role="input",
        )
        state_out_idx = _find_state_io_index(
            state_out_req,
            ir_names=output_names,
            onnx_names=onnx_out_names,
            bindings=out_bindings_seq,
            role="output",
        )
        state_in_ir = str(input_names[state_in_idx])
        state_out_ir = str(output_names[state_out_idx])
        state_in_bpos = int(in_binding_positions[state_in_idx])
        state_out_bpos = int(out_binding_positions[state_out_idx])
        state_in_act_idx = int(io_activation_indices[state_in_bpos])
        state_out_act_idx = int(io_activation_indices[state_out_bpos])
        state_in_binding = io_bindings[state_in_bpos]
        state_out_binding = io_bindings[state_out_bpos]
        state_in_spec = activation_specs[state_in_act_idx]
        state_out_spec = activation_specs[state_out_act_idx]

        # 1. Pure-HW plan required (zero CPU fallback / hybrid im2col layers).
        for info in layer_infos:
            l_flags = int(info["flags"])
            if not bool(info["is_hw"]):
                raise LayoutNormalizeError(
                    f"STATE_INOUT v0 requires a pure-HW plan (cpu_fallback_layers == 0), "
                    f"but layer '{info['layer'].name}' ({info['op'].name}) is not HW_ACCELERATED."
                )
            if (l_flags & int(LayerFlags.IM2COL_NEEDED)) != 0:
                raise LayoutNormalizeError(
                    f"STATE_INOUT v0 requires a pure-HW plan with no CPU im2col prepass, "
                    f"but layer '{info['layer'].name}' ({info['op'].name}) sets IM2COL_NEEDED."
                )

        # 2. Reject boundary FP32 quant/dequant on the state pair.
        in_is_floats = tuple(bool(x) for x in (getattr(graph_ir, "input_is_floats", None) or ()))
        out_is_floats = tuple(bool(x) for x in (getattr(graph_ir, "output_is_floats", None) or ()))
        if state_in_idx < len(in_is_floats) and in_is_floats[state_in_idx]:
            raise LayoutNormalizeError(
                f"STATE_INOUT v0 forbids boundary quantization (FP32 input) on state input {state_in_req!r}."
            )
        if state_out_idx < len(out_is_floats) and out_is_floats[state_out_idx]:
            raise LayoutNormalizeError(
                f"STATE_INOUT v0 forbids boundary dequantization (FP32 output) on state output {state_out_req!r}."
            )

        # 3. Reject pass-through alias, missing read/write, or aliased graph IO.
        if state_in_ir == state_out_ir:
            raise LayoutNormalizeError(
                f"STATE_INOUT v0 requires state output {state_out_req!r} to be produced by a HW layer "
                f"(pass-through alias to {state_in_req!r} is unsupported)."
            )
        if sum(1 for nm in input_names if nm == state_in_ir) != 1:
            raise LayoutNormalizeError(
                f"STATE_INOUT input {state_in_req!r} aliases another graph input."
            )
        if sum(1 for nm in output_names if nm == state_out_ir) != 1:
            raise LayoutNormalizeError(
                f"STATE_INOUT output {state_out_req!r} aliases another graph output."
            )
        if not any(state_in_ir in info["input_names"] for info in layer_infos):
            raise LayoutNormalizeError(
                f"STATE_INOUT input {state_in_req!r} is not consumed by any HW layer."
            )
        if state_out_ir not in producer_info_by_name:
            raise LayoutNormalizeError(
                f"STATE_INOUT output {state_out_req!r} is not produced by any HW layer."
            )

        # 4. Forbid ONCHIP placement on graph IO.
        for io_idx_chk in io_activation_indices:
            chk_spec = activation_specs[io_idx_chk]
            chk_alloc = arena_plan.get(str(chk_spec["ir_name"]))
            if int(chk_spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP) or (
                chk_alloc is not None and bool(getattr(chk_alloc, "onchip", False))
            ):
                raise LayoutNormalizeError(
                    f"STATE_INOUT v0 forbids ONCHIP placement on graph IO tensor '{chk_spec['display_name']}'."
                )

        # 5. Exact dtype / shape / byte_size / quant-parameter match.
        in_dt = int(state_in_binding.dtype)
        out_dt = int(state_out_binding.dtype)
        if in_dt != out_dt:
            raise LayoutNormalizeError(
                f"STATE_INOUT dtype mismatch: input {state_in_req!r} has dtype {DType(in_dt).name}, "
                f"output {state_out_req!r} has dtype {DType(out_dt).name}."
            )
        if in_dt in (int(DType.INT4), int(DType.UINT4)):
            raise LayoutNormalizeError(
                f"STATE_INOUT v0 does not support packed 4-bit dtype {DType(in_dt).name}."
            )
        in_ndim = int(state_in_binding.ndim)
        out_ndim = int(state_out_binding.ndim)
        in_shape = (
            int(state_in_binding.shape0),
            int(state_in_binding.shape1),
            int(state_in_binding.shape2),
            int(state_in_binding.shape3),
        )[:max(1, min(4, in_ndim))]
        out_shape = (
            int(state_out_binding.shape0),
            int(state_out_binding.shape1),
            int(state_out_binding.shape2),
            int(state_out_binding.shape3),
        )[:max(1, min(4, out_ndim))]
        if in_ndim != out_ndim or in_shape != out_shape or (
            int(state_in_spec["rows"]), int(state_in_spec["cols"])
        ) != (int(state_out_spec["rows"]), int(state_out_spec["cols"])):
            raise LayoutNormalizeError(
                f"STATE_INOUT shape mismatch: input {state_in_req!r} has shape {in_shape} "
                f"(2D {state_in_spec['rows']}x{state_in_spec['cols']}), "
                f"output {state_out_req!r} has shape {out_shape} "
                f"(2D {state_out_spec['rows']}x{state_out_spec['cols']})."
            )
        state_bytes = int(state_in_binding.byte_size)
        if state_bytes <= 0 or state_bytes != int(state_out_binding.byte_size):
            raise LayoutNormalizeError(
                f"STATE_INOUT byte_size mismatch: input {state_in_req!r} has {state_bytes} B, "
                f"output {state_out_req!r} has {int(state_out_binding.byte_size)} B."
            )
        in_scale_f32 = float(np.float32(state_in_binding.scale))
        out_scale_f32 = float(np.float32(state_out_binding.scale))
        if int(state_in_binding.zp) != int(state_out_binding.zp) or in_scale_f32 != out_scale_f32:
            raise LayoutNormalizeError(
                f"STATE_INOUT quant mismatch (requires zero quant/dequant transform): "
                f"input {state_in_req!r} has (scale={in_scale_f32}, zp={int(state_in_binding.zp)}), "
                f"output {state_out_req!r} has (scale={out_scale_f32}, zp={int(state_out_binding.zp)})."
            )

        # 6. Native contiguous RAW layout only (zero layout transform / prepack / row padding).
        if int(state_in_binding.layout) != int(IO_LAYOUT_RAW):
            raise LayoutNormalizeError(
                f"STATE_INOUT input {state_in_req!r} requires layout transform "
                f"(layout={int(state_in_binding.layout)} != RAW)."
            )
        if int(state_out_binding.layout) != int(IO_LAYOUT_RAW):
            raise LayoutNormalizeError(
                f"STATE_INOUT output {state_out_req!r} requires layout transform "
                f"(layout={int(state_out_binding.layout)} != RAW)."
            )
        if (
            int(state_in_binding.prepack_kind) != int(IO_PREPACK_NONE)
            or int(state_out_binding.prepack_kind) != int(IO_PREPACK_NONE)
            or state_in_ir in entry_prepack_specs
            or bool(state_in_spec["is_prepack"])
            or bool(state_out_spec["is_prepack"])
        ):
            raise LayoutNormalizeError(
                f"STATE_INOUT v0 forbids input prepack on state pair ({state_in_req!r}, {state_out_req!r})."
            )
        elem_b = max(1, int(dtype_element_bytes(in_dt)))
        logical_row_bytes = int(state_in_spec["cols"]) * elem_b
        for role_lbl, sp_chk, req_nm in (
            ("input", state_in_spec, state_in_req),
            ("output", state_out_spec, state_out_req),
        ):
            if bool(sp_chk["tile_blocked"]):
                raise LayoutNormalizeError(
                    f"STATE_INOUT {role_lbl} {req_nm!r} uses TILE_BLOCKED layout (RAW required)."
                )
            if int(sp_chk["layout_kind"]) != int(ps.LayoutKind.RAW):
                raise LayoutNormalizeError(
                    f"STATE_INOUT {role_lbl} {req_nm!r} must use native contiguous RAW layout "
                    f"(got layout_kind={int(sp_chk['layout_kind'])}, row_stride_bytes={int(sp_chk['row_stride_bytes'])}, "
                    f"logical_row_bytes={logical_row_bytes})."
                )
            if int(sp_chk["row_stride_bytes"]) != logical_row_bytes:
                raise LayoutNormalizeError(
                    f"STATE_INOUT {role_lbl} {req_nm!r} row_stride_bytes={int(sp_chk['row_stride_bytes'])} "
                    f"!= logical_row_bytes={logical_row_bytes} (non-contiguous padded row layout forbidden)."
                )
        if int(state_out_spec["hw_phys_span"]) > state_bytes:
            raise LayoutNormalizeError(
                f"STATE_INOUT output {state_out_req!r} HW physical write span "
                f"{int(state_out_spec['hw_phys_span'])} B exceeds logical byte_size {state_bytes} B."
            )
        # Keep output TensorDesc span exact to logical byte_size (buffers[5] remains 64B-aligned).
        state_out_spec["span_len"] = int(state_bytes)
        if int(state_in_spec["span_len"]) != state_bytes or int(state_out_spec["span_len"]) != state_bytes:
            raise LayoutNormalizeError(
                f"STATE_INOUT span_len mismatch: in={int(state_in_spec['span_len'])}, "
                f"out={int(state_out_spec['span_len'])}, byte_size={state_bytes}."
            )

        # 7. Preserve distinct ONNX IN/OUT names in TENSORS/NAMES while emitting one shared-offset V6IoRecord.
        state_in_onnx = (
            str(onnx_in_names[state_in_idx])
            if state_in_idx < len(onnx_in_names) and onnx_in_names[state_in_idx]
            else state_in_req
        )
        state_out_onnx = (
            str(onnx_out_names[state_out_idx])
            if state_out_idx < len(onnx_out_names) and onnx_out_names[state_out_idx]
            else state_out_req
        )
        state_in_spec["display_name"] = state_in_onnx
        state_out_spec["display_name"] = state_out_onnx
        state_in_spec["name_ref"] = name_table.add(state_in_onnx, state_in_ir)
        state_out_spec["name_ref"] = name_table.add(state_out_onnx, state_out_ir)

        # 8. Choose a single 64B-aligned shared offset S disjoint from all other inputs (slot 0)
        #    and all other outputs (slot 5).
        occupied: list[tuple[int, int]] = []
        for idx_other in io_activation_indices:
            if idx_other in (state_in_act_idx, state_out_act_idx):
                continue
            osp = activation_specs[idx_other]
            o_lo = int(osp["offset"])
            o_len = int(osp["span_len"])
            if int(osp["slot"]) == BUFFER_SLOT_INPUT:
                o_alloc = arena_plan.get(str(osp["ir_name"]))
                if o_alloc is not None and not bool(getattr(o_alloc, "onchip", False)):
                    o_len = max(o_len, int(o_alloc.size_bytes))
            occupied.append((o_lo, o_lo + dl.align_up_bytes(o_len, BUFFER_ALIGNMENT_BYTES)))
        state_slot_bytes = dl.align_up_bytes(state_bytes, BUFFER_ALIGNMENT_BYTES)
        shared_offset = _choose_shared_state_offset(
            int(state_in_binding.arena_offset),
            state_slot_bytes,
            occupied,
        )
        state_in_spec["offset"] = int(shared_offset)
        state_out_spec["offset"] = int(shared_offset)

        state_io_rec = pp.V6IoRecord(
            direction=int(IO_DIR_STATE_INOUT),
            dtype=in_dt,
            zp=int(state_in_binding.zp),
            ndim=in_ndim,
            arena_offset=int(shared_offset),
            byte_size=int(state_bytes),
            row_stride_bytes=int(logical_row_bytes),
            scale=in_scale_f32,
            shape0=int(state_in_binding.shape0),
            shape1=int(state_in_binding.shape1),
            shape2=int(state_in_binding.shape2),
            shape3=int(state_in_binding.shape3),
            name=str(state_in_binding.name) if str(state_in_binding.name) else state_in_onnx,
            layout=int(IO_LAYOUT_RAW),
            prepack_kind=int(IO_PREPACK_NONE),
            prepack_pad_value=0,
            prepack_flags=0,
        )
        # Interleave non-state INPUT/OUTPUT records around the single STATE_INOUT record so
        # streaming decoders preserve exact ONNX input[] and output[] positional ordering.
        ordered_io_records: list[pp.V6IoRecord] = []
        for idx_i in range(state_in_idx):
            ordered_io_records.append(pp.V6IoRecord.from_package_io_binding(in_bindings_seq[idx_i]))
        for idx_o in range(state_out_idx):
            ordered_io_records.append(pp.V6IoRecord.from_package_io_binding(out_bindings_seq[idx_o]))
        ordered_io_records.append(state_io_rec)
        for idx_i in range(state_in_idx + 1, len(in_bindings_seq)):
            ordered_io_records.append(pp.V6IoRecord.from_package_io_binding(in_bindings_seq[idx_i]))
        for idx_o in range(state_out_idx + 1, len(out_bindings_seq)):
            ordered_io_records.append(pp.V6IoRecord.from_package_io_binding(out_bindings_seq[idx_o]))
        pp.validate_v6_io_records_state_inout(ordered_io_records)

        state_ctx = {
            "in_idx": int(state_in_idx),
            "out_idx": int(state_out_idx),
            "in_act_idx": int(state_in_act_idx),
            "out_act_idx": int(state_out_act_idx),
            "in_ir": state_in_ir,
            "out_ir": state_out_ir,
            "in_onnx": state_in_onnx,
            "out_onnx": state_out_onnx,
            "shared_offset": int(shared_offset),
            "byte_size": int(state_bytes),
            "io_records": tuple(ordered_io_records),
        }

    # Optional ADR-0026 ActivationPlacementPlan integration (explicit opt-in via
    # `activation_placement` or `placement_policy` so legacy callers stay bit-exact).
    resolved_placement: ActivationPlacementPlan | None = None
    placement_binding: dict[str, Any] | None = None
    placement_alias_parent: dict[str, str] = {}
    if placement_policy is not None:
        resolved_placement = _reconstruct_placement_for_lowered(
            graph_ir=graph_ir,
            layers=layers,
            layer_infos=layer_infos,
            input_names=input_names,
            output_names=output_names,
            hw_config=hw_config,
            state_ctx=state_ctx,
            policy=placement_policy,
        )
    elif activation_placement is not None:
        resolved_placement = activation_placement

    if resolved_placement is not None:
        placement_binding = _validate_and_bind_activation_placement(
            placement=resolved_placement,
            layers=layers,
            layer_infos=layer_infos,
            activation_specs=activation_specs,
            io_activation_indices=io_activation_indices,
            input_names=input_names,
            output_names=output_names,
            hw_config=hw_config,
            state_ctx=state_ctx,
        )
        placement_alias_parent = dict(placement_binding["alias_parent"])
        if placement_binding["effective_specs"]:
            required_features |= int(HWFeature.POINTWISE)
            if (required_features & ~int(hw_config.feature_mask)) != 0:
                raise LayoutNormalizeError(
                    f"Standalone COPY_2D staging requires HWFeature.POINTWISE outside target mask "
                    f"0x{int(hw_config.feature_mask):X}.",
                    code="MISSING_POINTWISE_FEATURE",
                )
        # Synchronize internal arena allocations from ActivationPlacementPlan so ONCHIP
        # offsets, DDR slot 6 fallback, and capacity limits come from a single truth source.
        synced_arena_plan = dict(arena_plan)
        for tname, p_alloc in resolved_placement.tensor_allocations.items():
            synced_arena_plan[str(tname)] = p_alloc
        arena_plan = synced_arena_plan

    for info in layer_infos:
        for nm in info["input_names"]:
            if nm not in act_index_by_name:
                name_ref = name_table.add(nm, f"tensor_{len(activation_specs)}")
                role = "activation"
                src_idx = producer_source_by_name.get(nm, NORMALIZE_SOURCE_NONE)
                spec = _make_activation_spec(
                    ir_name=nm,
                    display_name=nm,
                    role=role,
                    slot=BUFFER_SLOT_ARENA,
                    binding=None,
                    name_ref=name_ref,
                    source_op_index=src_idx,
                )
                act_index_by_name[nm] = len(activation_specs)
                activation_specs.append(spec)
        out_nm = info["output_name"]
        if out_nm not in act_index_by_name:
            name_ref = name_table.add(out_nm, f"tensor_{len(activation_specs)}")
            src_idx = producer_source_by_name.get(out_nm, NORMALIZE_SOURCE_NONE)
            spec = _make_activation_spec(
                ir_name=out_nm,
                display_name=out_nm,
                role="activation",
                slot=BUFFER_SLOT_ARENA,
                binding=None,
                name_ref=name_ref,
                source_op_index=src_idx,
            )
            act_index_by_name[out_nm] = len(activation_specs)
            activation_specs.append(spec)

    # Create one ONCHIP slot-4 shadow activation tensor per staged graph-IO root.
    staged_root_to_shadow_idx: dict[str, int] = {}
    staged_root_to_spec: dict[str, StagingCopySpec] = {}
    copy_in_by_orig_layer: dict[int, list[dict[str, Any]]] = {}
    copy_out_by_orig_layer: dict[int, list[dict[str, Any]]] = {}
    effective_staging_specs: tuple[StagingCopySpec, ...] = ()
    if placement_binding is not None:
        effective_staging_specs = tuple(placement_binding["effective_specs"])
        for group_key, bucket in (
            ("copy_in_items", copy_in_by_orig_layer),
            ("copy_out_items", copy_out_by_orig_layer),
        ):
            for item in placement_binding[group_key]:
                eff_spec: StagingCopySpec = item["spec"]
                rname = str(item["root_name"])
                ext_idx = int(item["ext_idx"])
                ext_spec = activation_specs[ext_idx]
                shadow_name = str(eff_spec.staged_tensor_name)
                if shadow_name in act_index_by_name:
                    raise LayoutNormalizeError(
                        f"Staged ONCHIP shadow tensor name '{shadow_name}' collides with an existing tensor.",
                        code="INVALID_PLACEMENT",
                    )
                ext_dtype = int(ext_spec["dtype"])
                ext_eb = max(1, dtype_element_bytes(ext_dtype))
                shadow_cols = int(ext_spec["cols"])
                shadow_rows = int(eff_spec.num_rows)
                shadow_stride = int(eff_spec.row_bytes)
                shadow_span_len = max(int(eff_spec.aligned_bytes), int(eff_spec.total_bytes))
                shadow_name_ref = name_table.add(
                    shadow_name,
                    f"onchip_stage_{len(activation_specs)}",
                )
                shadow_spec = {
                    "kind": "activation",
                    "ir_name": shadow_name,
                    "display_name": shadow_name,
                    "role": "activation",
                    "slot": BUFFER_SLOT_ARENA,
                    "offset": int(eff_spec.onchip_offset_bytes),
                    "span_len": int(shadow_span_len),
                    "rows": int(shadow_rows),
                    "cols": int(shadow_cols),
                    "dtype": int(ext_dtype),
                    "packed4": False,
                    "layout_kind": int(ps.LayoutKind.ONCHIP),
                    "row_stride_bytes": int(shadow_stride),
                    "elem_strides": (int(shadow_cols), 1),
                    "byte_strides": (int(shadow_stride), int(ext_eb)),
                    "valid_m": int(shadow_rows),
                    "valid_n": int(shadow_cols),
                    "valid_k": int(shadow_cols),
                    "zp": int(ext_spec["zp"]),
                    "scale_value": float(ext_spec["scale_value"]),
                    "scale_rel": None,
                    "quant_mode": int(ext_spec["quant_mode"]),
                    "source_op_index": NORMALIZE_SOURCE_NONE,
                    "name_ref": int(shadow_name_ref),
                    "tile_blocked": False,
                    "is_prepack": False,
                    "hw_phys_span": int(eff_spec.total_bytes),
                    "binding_index": None,
                    "quant": None,
                }
                shadow_idx = len(activation_specs)
                activation_specs.append(shadow_spec)
                act_index_by_name[shadow_name] = shadow_idx
                staged_root_to_shadow_idx[rname] = shadow_idx
                staged_root_to_spec[rname] = eff_spec
                stage_entry = {
                    "kind": "stage",
                    "spec": eff_spec,
                    "root_name": rname,
                    "ext_idx": int(ext_idx),
                    "shadow_idx": int(shadow_idx),
                }
                bucket.setdefault(int(item["anchor_orig_i"]), []).append(stage_entry)
        for anchor in copy_in_by_orig_layer:
            copy_in_by_orig_layer[anchor].sort(
                key=lambda e: (str(e["root_name"]), str(e["spec"].staged_tensor_name))
            )
        for anchor in copy_out_by_orig_layer:
            copy_out_by_orig_layer[anchor].sort(
                key=lambda e: (str(e["root_name"]), str(e["spec"].staged_tensor_name))
            )

    # Intermediate activation placement: homogeneous graphs keep the canonical 6-slot plan
    # (slot 4 exclusively ONCHIP or exclusively DDR).  When the graph mixes pure-HW ONCHIP
    # roots with non-pure / CPU-fallback / capacity-excluded / host-scratch roots, slot 4
    # carries the single pure ONCHIP slot and optional slot 6 (`BUFFER_SLOT_ARENA_DDR`)
    # carries the single DDR arena sibling so every slot stays single-space.
    arena_activation_specs = [
        spec for spec in activation_specs if str(spec["role"]) == "activation"
    ]
    has_onchip_arena = any(
        int(spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP)
        for spec in arena_activation_specs
    )
    has_ddr_arena = any(
        int(spec["layout_kind"]) != int(ps.LayoutKind.ONCHIP)
        for spec in arena_activation_specs
    )
    lowered_scratch_bytes = int(
        resolved_placement.scratch_bytes
        if resolved_placement is not None
        else (getattr(lowered, "scratch_bytes", 0) or 0)
    )
    used_arena_ddr_slot = bool(
        has_onchip_arena and (has_ddr_arena or lowered_scratch_bytes > 0)
    )
    if (
        resolved_placement is not None
        and used_arena_ddr_slot
        and not resolved_placement.policy.allow_slot6_ddr_sibling
    ):
        raise LayoutNormalizeError(
            "Mixed ONCHIP slot 4 + DDR arena requires slot 6 sibling, which is disabled by policy.",
            code="INVALID_BUFFER_SLOT",
        )
    if used_arena_ddr_slot:
        for spec in arena_activation_specs:
            if int(spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP):
                spec["slot"] = BUFFER_SLOT_ARENA
            else:
                spec["slot"] = BUFFER_SLOT_ARENA_DDR

    # Physical-layout consistency for aliased activation specs (e.g. multiple graph
    # outputs or an in-place alias sharing one buffer span with identical logical
    # shape/dtype): same physical buffer rows cannot simultaneously have different
    # canonical row strides/layout kinds. Unify identical-shape aliases to the
    # physical layout (widest row stride) so runtime mechanical descriptor resolution
    # never faces ambiguous frozen descriptors.
    alias_groups: dict[tuple[int, int, int, int, int, int], list[dict[str, Any]]] = {}
    for spec in activation_specs:
        key = (
            int(spec["slot"]),
            int(spec["offset"]),
            int(spec["rows"]),
            int(spec["cols"]),
            int(spec["dtype"]),
            int(spec["span_len"]),
        )
        alias_groups.setdefault(key, []).append(spec)
    for group in alias_groups.values():
        if len(group) < 2:
            continue
        if not any(str(spec["role"]) == "output" for spec in group):
            continue
        strides = {int(spec["row_stride_bytes"]) for spec in group}
        layouts = {int(spec["layout_kind"]) for spec in group}
        if len(strides) <= 1 and len(layouts) <= 1:
            continue
        stride = max(strides)
        rows = int(group[0]["rows"])
        cols = int(group[0]["cols"])
        dtype_code = int(group[0]["dtype"])
        eb = max(1, dtype_element_bytes(dtype_code))
        packed4 = bool(group[0]["packed4"])
        logical_row_bytes = ((cols + 1) // 2) if packed4 else cols * eb
        any_onchip = any(int(spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP) for spec in group)
        if any_onchip:
            layout_kind = int(ps.LayoutKind.ONCHIP)
        elif stride > logical_row_bytes:
            layout_kind = int(ps.LayoutKind.PADDED_ROW)
        else:
            layout_kind = int(ps.LayoutKind.RAW)
        computed = _span_bytes_for(rows, stride, logical_row_bytes)
        padded_span = rows * stride if (rows > 1 and stride > logical_row_bytes) else computed
        for spec in group:
            spec["row_stride_bytes"] = int(stride)
            spec["layout_kind"] = int(layout_kind)
            if packed4:
                spec["elem_strides"] = (0, 0)
                spec["byte_strides"] = (0, 0)
            else:
                spec["elem_strides"] = (int(cols), 1)
                spec["byte_strides"] = (int(stride), int(eb))
            spec["span_len"] = max(
                int(spec["span_len"]), int(computed), int(padded_span)
            )

    # Layer / weight / epilogue names.
    layer_name_refs: list[int] = []
    weight_name_refs: list[int] = []
    epilogue_name_refs: list[int] = []
    for i, layer in enumerate(layers):
        lname = str(layer.name)
        layer_name_refs.append(name_table.add(lname, f"layer_{i}"))
        weight_name_refs.append(name_table.add(f"{lname}.weight", f"layer_{i}.weight"))
        epilogue_name_refs.append(name_table.add(f"{lname}.epilogue", f"layer_{i}.epilogue"))

    # Build weight/epilogue tensor specs and canonical plain-GEMM data specs.
    weight_specs: list[dict[str, Any]] = []
    epilogue_specs: list[dict[str, Any]] = []
    for i, (layer, desc) in enumerate(zip(layers, descs)):
        info = layer_infos[i]
        w_off, w_len = weight_ranges[i]
        e_off, e_len = epilogue_ranges[i]
        src_idx = source_indices[i]
        flags = info["flags"]
        op = info["op"]
        is_group_quant = (
            bool(flags & int(LayerFlags.GROUP_QUANT))
            or int(getattr(layer, "group_size", 0) or 0) > 0
        )
        # Frozen GemmParams has no group_size/group-header fields, so W4 GROUP_SYM
        # GEMM steps are carried by their OpRecord (payload_kind=NONE) while still
        # emitting real TileEngine templates/relocs and canonical GROUP_SYM weight
        # tensor quant metadata.  Per-channel (W4/W8) GEMM keeps the GEMM payload.
        is_gemm_payload = bool(
            info["is_hw"] and
            op == OpType.GEMM and
            not bool(getattr(layer, "fused_lut", False)) and
            not bool(flags & int(LayerFlags.FUSED_LUT)) and
            not is_group_quant
        )
        info["is_gemm_payload"] = is_gemm_payload
        info["block_index"] = None

        w_arr = getattr(layer, "weights_nhwc_i8", None)
        w_np = None
        n_w = 0
        k_w = 0
        if w_arr is not None:
            arr = np.asarray(w_arr)
            if arr.ndim == 2:
                w_np = arr
                n_w, k_w = int(arr.shape[0]), int(arr.shape[1])
            else:
                w_np = None
        if w_arr is not None and w_np is not None and n_w > 0 and k_w > 0:
            w_dtype = _dtype_code_or_fail(layer.w_dtype, f"layer[{layer.name}].w_dtype")
            if w_dtype in (int(DType.INT4), int(DType.UINT4)):
                tensor_dtype = int(w_dtype)
                packed4 = True
                row_stride = (k_w + 1) // 2
                elem_strides = (0, 0)
                byte_strides = (0, 0)
            else:
                tensor_dtype = int(w_dtype) if w_dtype in (int(DType.INT8), int(DType.UINT8)) else int(DType.INT8)
                packed4 = False
                eb_w = max(1, dtype_element_bytes(tensor_dtype))
                row_stride = k_w * eb_w
                elem_strides = (k_w, 1)
                byte_strides = (row_stride, eb_w)
            quant_info = _build_weight_quant_info(
                layer, n=n_w, k=k_w, require_per_channel=is_gemm_payload, desc=desc,
            )
            w_spec = {
                "kind": "weight",
                "display_name": f"{layer.name}.weight",
                "role": "weight",
                "layer_index": int(i),
                "slot": BUFFER_SLOT_WEIGHTS,
                "offset": int(w_off),
                "span_len": int(w_len),
                "rows": int(n_w),
                "cols": int(k_w),
                "dtype": int(tensor_dtype),
                "packed4": bool(packed4),
                "layout_kind": int(ps.LayoutKind.RAW),
                "row_stride_bytes": int(row_stride),
                "elem_strides": elem_strides,
                "byte_strides": byte_strides,
                "valid_m": int(n_w),
                "valid_n": int(k_w),
                "valid_k": int(k_w),
                "zp": 0,
                "scale_value": 1.0,
                "scale_rel": None,
                "quant_mode": int(quant_info["quant_mode"]),
                "quant_zero_point": int(quant_info["zero_point"]),
                "scale_values": quant_info["scale_values"],
                "scale_count": int(quant_info["scale_count"]),
                "zp_bytes": bytes(quant_info["zp_bytes"]),
                "group_size": int(quant_info["group_size"]),
                "zp_rel": None,
                "source_op_index": int(src_idx),
                "name_ref": int(weight_name_refs[i]),
                "tile_blocked": False,
                "is_prepack": False,
            }
        elif w_len > 0:
            w_spec = {
                "kind": "weight",
                "display_name": f"{layer.name}.weight",
                "role": "weight",
                "layer_index": int(i),
                "slot": BUFFER_SLOT_WEIGHTS,
                "offset": int(w_off),
                "span_len": int(w_len),
                "rows": 1,
                "cols": int(w_len),
                "dtype": int(DType.INT8),
                "packed4": False,
                "layout_kind": int(ps.LayoutKind.RAW),
                "row_stride_bytes": int(w_len),
                "elem_strides": (int(w_len), 1),
                "byte_strides": (int(w_len), 1),
                "valid_m": 1,
                "valid_n": int(w_len),
                "valid_k": int(w_len),
                "zp": 0,
                "scale_value": 1.0,
                "scale_rel": None,
                "quant_mode": int(ps.QuantMode.NONE),
                "quant_zero_point": 0,
                "scale_values": None,
                "scale_count": 0,
                "zp_bytes": b"",
                "group_size": 0,
                "zp_rel": None,
                "source_op_index": int(src_idx),
                "name_ref": int(weight_name_refs[i]),
                "tile_blocked": False,
                "is_prepack": False,
            }
        else:
            w_spec = {
                "kind": "weight",
                "display_name": f"{layer.name}.weight",
                "role": "weight",
                "layer_index": int(i),
                "slot": BUFFER_SLOT_WEIGHTS,
                "offset": int(w_off),
                "span_len": int(w_len),
                "rows": 1,
                "cols": 1,
                "dtype": int(DType.INT8),
                "packed4": False,
                "layout_kind": int(ps.LayoutKind.RAW),
                "row_stride_bytes": 1,
                "elem_strides": (1, 1),
                "byte_strides": (1, 1),
                "valid_m": 0,
                "valid_n": 0,
                "valid_k": 0,
                "zp": 0,
                "scale_value": 1.0,
                "scale_rel": None,
                "quant_mode": int(ps.QuantMode.NONE),
                "quant_zero_point": 0,
                "scale_values": None,
                "scale_count": 0,
                "zp_bytes": b"",
                "group_size": 0,
                "zp_rel": None,
                "source_op_index": int(src_idx),
                "name_ref": int(weight_name_refs[i]),
                "tile_blocked": False,
                "is_prepack": False,
            }
        weight_specs.append(w_spec)

        if e_len > 0:
            e_spec = {
                "kind": "epilogue",
                "display_name": f"{layer.name}.epilogue",
                "role": "epilogue",
                "layer_index": int(i),
                "slot": BUFFER_SLOT_EPILOGUE,
                "offset": int(e_off),
                "span_len": int(e_len),
                "rows": 1,
                "cols": int(e_len),
                "dtype": int(DType.INT8),
                "packed4": False,
                "layout_kind": int(ps.LayoutKind.RAW),
                "row_stride_bytes": int(e_len),
                "elem_strides": (int(e_len), 1),
                "byte_strides": (int(e_len), 1),
                "valid_m": 1,
                "valid_n": int(e_len),
                "valid_k": int(e_len),
                "zp": 0,
                "scale_value": 1.0,
                "scale_rel": None,
                "quant_mode": int(ps.QuantMode.NONE),
                "quant_zero_point": 0,
                "scale_values": None,
                "scale_count": 0,
                "zp_bytes": b"",
                "group_size": 0,
                "zp_rel": None,
                "source_op_index": int(src_idx),
                "name_ref": int(epilogue_name_refs[i]),
                "tile_blocked": False,
                "is_prepack": False,
            }
        else:
            e_spec = {
                "kind": "epilogue",
                "display_name": f"{layer.name}.epilogue",
                "role": "epilogue",
                "layer_index": int(i),
                "slot": BUFFER_SLOT_EPILOGUE,
                "offset": int(e_off),
                "span_len": 0,
                "rows": 1,
                "cols": 1,
                "dtype": int(DType.INT8),
                "packed4": False,
                "layout_kind": int(ps.LayoutKind.RAW),
                "row_stride_bytes": 1,
                "elem_strides": (1, 1),
                "byte_strides": (1, 1),
                "valid_m": 0,
                "valid_n": 0,
                "valid_k": 0,
                "zp": 0,
                "scale_value": 1.0,
                "scale_rel": None,
                "quant_mode": int(ps.QuantMode.NONE),
                "quant_zero_point": 0,
                "scale_values": None,
                "scale_count": 0,
                "zp_bytes": b"",
                "group_size": 0,
                "zp_rel": None,
                "source_op_index": int(src_idx),
                "name_ref": int(epilogue_name_refs[i]),
                "tile_blocked": False,
                "is_prepack": False,
            }
        epilogue_specs.append(e_spec)

        # Canonical plain-GEMM data (row-major weights + per-channel EpilogueRecord array).
        if is_gemm_payload:
            n_gemm = int(desc.out_c)
            k_gemm = int(desc.in_c)
            if w_np is None or int(w_np.shape[0]) != n_gemm or int(w_np.shape[1]) != k_gemm:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' canonical weights shape "
                    f"{None if w_np is None else tuple(w_np.shape)} != (N,K)=({n_gemm},{k_gemm})."
                )
            w_dtype = _dtype_code_or_fail(layer.w_dtype, f"layer[{layer.name}].w_dtype")
            if w_dtype in (int(DType.INT4), int(DType.UINT4)):
                packed_w = pack_int4_nibbles(
                    np.asarray(w_np),
                    is_uint4=(w_dtype == int(DType.UINT4)),
                )
                canon_w_bytes = np.ascontiguousarray(packed_w, dtype=np.uint8).tobytes()
                canon_w_row_stride = (k_gemm + 1) // 2
            else:
                w_u8 = np.ascontiguousarray(w_np).view(np.uint8)
                canon_w_bytes = w_u8.tobytes()
                canon_w_row_stride = k_gemm
            if len(canon_w_bytes) != n_gemm * canon_w_row_stride:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' canonical weight byte length mismatch."
                )
            eff_bias = _as_broadcast_vector(layer.effective_bias_i32, n_gemm, "effective_bias_i32", np.int32)
            mult = _as_broadcast_vector(layer.mult_i32, n_gemm, "mult_i32", np.int32)
            rshift = _as_broadcast_vector(layer.rshift_u8, n_gemm, "rshift_u8", np.uint8)
            if layer.w_zp_s8 is None:
                w_zp = np.zeros((n_gemm,), dtype=np.int8)
            else:
                w_zp = _as_broadcast_vector(layer.w_zp_s8, n_gemm, "w_zp_s8", np.int8)
            epi_records = [
                pp.EpilogueRecord(
                    effective_bias=int(eff_bias[c]),
                    mult=int(mult[c]),
                    rshift=int(rshift[c]),
                    w_zp=int(w_zp[c]),
                    flags=0,
                    reserved=0,
                )
                for c in range(n_gemm)
            ]
            canon_epi_bytes = pp.pack_epilogue_records(epi_records)
            if len(canon_epi_bytes) != n_gemm * pp.EPILOGUE_RECORD_BYTES:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' canonical epilogue length mismatch."
                )
            if w_spec["quant_mode"] != int(ps.QuantMode.PER_CHANNEL_SYM) or int(w_spec["scale_count"]) != n_gemm:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' canonical weight quant is not per-channel (mode={w_spec['quant_mode']})."
                )
            info.update({
                "canon_weight_bytes_data": canon_w_bytes,
                "canon_weight_row_stride": int(canon_w_row_stride),
                "canon_weight_len": len(canon_w_bytes),
                "canon_epi_bytes": bytes(canon_epi_bytes),
                "canon_epi_records": tuple(epi_records),
                "canon_epi_count": int(n_gemm),
                "canon_asym_w_zp": bool(np.any(w_zp != 0)),
                "canon_weight_rel": None,
                "canon_epi_rel": None,
            })

    # Aux region deterministic allocation (all relative offsets stored; finalized later).
    aux = bytearray()
    aux_cursor = 0

    def _aux_alloc(size: int, alignment: int, data: bytes | None = None) -> int:
        nonlocal aux_cursor
        size_i = int(size)
        align_i = max(1, int(alignment))
        start = dl.align_up_bytes(aux_cursor, align_i)
        if start > aux_cursor:
            aux.extend(b"\x00" * (start - aux_cursor))
            aux_cursor = start
        payload = bytes(data) if data is not None else b"\x00" * size_i
        if len(payload) != size_i:
            raise LayoutNormalizeError(
                f"Internal aux allocation length {len(payload)} != reserved size {size_i}."
            )
        aux.extend(payload)
        aux_cursor += size_i
        return int(start)

    for spec in activation_specs:
        scale_bytes = np.asarray([spec["scale_value"]], dtype="<f4").tobytes()
        spec["scale_rel"] = _aux_alloc(4, BUFFER_ALIGNMENT_BYTES, scale_bytes)
    for spec in weight_specs:
        if int(spec["quant_mode"]) == int(ps.QuantMode.NONE):
            continue
        scales = np.asarray(spec["scale_values"], dtype="<f4").reshape(-1)
        if scales.size <= 0 or scales.size != int(spec["scale_count"]):
            raise LayoutNormalizeError(
                f"Weight tensor '{spec['display_name']}' has invalid scale array size."
            )
        if not np.all(np.isfinite(scales)):
            raise LayoutNormalizeError(
                f"Weight tensor '{spec['display_name']}' has non-finite weight scales."
            )
        spec["scale_values"] = scales.astype(np.float32)
        spec["scale_rel"] = _aux_alloc(int(scales.size) * 4, BUFFER_ALIGNMENT_BYTES, scales.tobytes())
        zp_data = bytes(spec["zp_bytes"])
        if len(zp_data) != int(spec["scale_count"]):
            if len(zp_data) < int(spec["scale_count"]):
                zp_data = zp_data + b"\x00" * (int(spec["scale_count"]) - len(zp_data))
            else:
                zp_data = zp_data[:int(spec["scale_count"])]
        spec["zp_bytes"] = zp_data
        spec["zp_rel"] = _aux_alloc(int(spec["scale_count"]), BUFFER_ALIGNMENT_BYTES, zp_data)
    for info in layer_infos:
        if not info["is_gemm_payload"]:
            continue
        rel = _aux_alloc(int(info["canon_weight_len"]), 64, info["canon_weight_bytes_data"])
        info["canon_weight_rel"] = int(rel)
    for info in layer_infos:
        if not info["is_gemm_payload"]:
            continue
        rel = _aux_alloc(int(len(info["canon_epi_bytes"])), 64, info["canon_epi_bytes"])
        info["canon_epi_rel"] = int(rel)
    aux_size = dl.align_up_bytes(aux_cursor, BUFFER_ALIGNMENT_BYTES)
    if aux_size > aux_cursor:
        aux.extend(b"\x00" * (aux_size - aux_cursor))
    aux_image = bytes(aux)
    if len(aux_image) != aux_size:
        raise LayoutNormalizeError("Internal aux image sizing failure.")

    # Build ordered step schedule interleaving standalone COPY_2D staging steps around
    # original lowered layers: COPY_IN immediately before first consumer, COPY_OUT
    # immediately after producer.
    scheduled_entries: list[dict[str, Any]] = []
    used_step_names: set[str] = {str(ly.name) for ly in layers}
    for orig_i in range(n_layers):
        for st_item in copy_in_by_orig_layer.get(orig_i, ()):
            eff_spec = st_item["spec"]
            base_nm = f"__litenpu_copy2d_in_{eff_spec.root_name}"
            step_nm = base_nm
            suffix = 1
            while step_nm in used_step_names:
                step_nm = f"{base_nm}_{suffix}"
                suffix += 1
            used_step_names.add(step_nm)
            step_idx = len(scheduled_entries)
            s_nref = name_table.add(step_nm, f"stage_copy_{step_idx}")
            sw_nref = name_table.add(f"{step_nm}.weight", f"stage_copy_{step_idx}.weight")
            se_nref = name_table.add(f"{step_nm}.epilogue", f"stage_copy_{step_idx}.epilogue")
            scheduled_entries.append({
                "kind": "stage",
                "spec": eff_spec,
                "root_name": str(st_item["root_name"]),
                "ext_idx": int(st_item["ext_idx"]),
                "shadow_idx": int(st_item["shadow_idx"]),
                "step_name": step_nm,
                "name_ref": int(s_nref),
                "weight_spec": _make_empty_const_tensor_spec(
                    kind="weight",
                    display_name=f"{step_nm}.weight",
                    slot=BUFFER_SLOT_WEIGHTS,
                    name_ref=int(sw_nref),
                    step_index=step_idx,
                ),
                "epilogue_spec": _make_empty_const_tensor_spec(
                    kind="epilogue",
                    display_name=f"{step_nm}.epilogue",
                    slot=BUFFER_SLOT_EPILOGUE,
                    name_ref=int(se_nref),
                    step_index=step_idx,
                ),
            })
        scheduled_entries.append({
            "kind": "orig",
            "orig_i": int(orig_i),
            "weight_spec": weight_specs[orig_i],
            "epilogue_spec": epilogue_specs[orig_i],
        })
        for st_item in copy_out_by_orig_layer.get(orig_i, ()):
            eff_spec = st_item["spec"]
            base_nm = f"__litenpu_copy2d_out_{eff_spec.root_name}"
            step_nm = base_nm
            suffix = 1
            while step_nm in used_step_names:
                step_nm = f"{base_nm}_{suffix}"
                suffix += 1
            used_step_names.add(step_nm)
            step_idx = len(scheduled_entries)
            s_nref = name_table.add(step_nm, f"stage_copy_{step_idx}")
            sw_nref = name_table.add(f"{step_nm}.weight", f"stage_copy_{step_idx}.weight")
            se_nref = name_table.add(f"{step_nm}.epilogue", f"stage_copy_{step_idx}.epilogue")
            scheduled_entries.append({
                "kind": "stage",
                "spec": eff_spec,
                "root_name": str(st_item["root_name"]),
                "ext_idx": int(st_item["ext_idx"]),
                "shadow_idx": int(st_item["shadow_idx"]),
                "step_name": step_nm,
                "name_ref": int(s_nref),
                "weight_spec": _make_empty_const_tensor_spec(
                    kind="weight",
                    display_name=f"{step_nm}.weight",
                    slot=BUFFER_SLOT_WEIGHTS,
                    name_ref=int(sw_nref),
                    step_index=step_idx,
                ),
                "epilogue_spec": _make_empty_const_tensor_spec(
                    kind="epilogue",
                    display_name=f"{step_nm}.epilogue",
                    slot=BUFFER_SLOT_EPILOGUE,
                    name_ref=int(se_nref),
                    step_index=step_idx,
                ),
            })

    n_total_steps = len(scheduled_entries)
    if n_total_steps > int(ps.LP_MAX_STEPS):
        raise LayoutNormalizeError(
            f"Total normalized steps {n_total_steps} exceeds LP_MAX_STEPS ({int(ps.LP_MAX_STEPS)})."
        )

    # Region offsets (deterministic LCP2 canonical order, all 64B aligned).
    gemm_infos = [info for info in layer_infos if info["is_gemm_payload"]]
    for block_idx, info in enumerate(gemm_infos):
        info["block_index"] = int(block_idx)
    params_size = len(gemm_infos) * NORMALIZE_PARAMS_BLOCK_BYTES
    weights_region_size = dl.align_up_bytes(len(weights_blob), BUFFER_ALIGNMENT_BYTES)
    epilogue_region_size = dl.align_up_bytes(len(epilogue_blob), BUFFER_ALIGNMENT_BYTES)
    op_records_size = n_total_steps * pp.OP_RECORD_BYTES
    io_record_count = len(state_ctx["io_records"]) if state_ctx is not None else len(io_bindings)
    io_records_size = io_record_count * pp.V6_IO_RECORD_BYTES
    cursor = pp.CONSTANTS_HEADER_BYTES
    weights_offset = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    cursor = weights_offset + weights_region_size
    epilogue_offset = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    cursor = epilogue_offset + epilogue_region_size
    params_offset = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    cursor = params_offset + params_size
    aux_offset = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    cursor = aux_offset + aux_size
    op_records_offset = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    cursor = op_records_offset + op_records_size
    io_records_offset = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    cursor = io_records_offset + io_records_size
    constants_total_size = dl.align_up_bytes(cursor, BUFFER_ALIGNMENT_BYTES)
    if constants_total_size > int(ps.LP_MAX_CONSTANTS_BYTES):
        raise LayoutNormalizeError(
            f"Normalized CONSTANTS size {constants_total_size} exceeds LP_MAX_CONSTANTS_BYTES."
        )

    # Build final TensorDesc objects in deterministic order.
    full_specs: list[dict[str, Any]] = list(activation_specs)
    step_weight_tensor_indices: list[int] = []
    step_epilogue_tensor_indices: list[int] = []
    for entry in scheduled_entries:
        step_weight_tensor_indices.append(len(full_specs))
        full_specs.append(entry["weight_spec"])
        step_epilogue_tensor_indices.append(len(full_specs))
        full_specs.append(entry["epilogue_spec"])
    if len(full_specs) > int(ps.LP_MAX_TENSORS):
        raise LayoutNormalizeError(
            f"Tensor count {len(full_specs)} exceeds LP_MAX_TENSORS ({int(ps.LP_MAX_TENSORS)})."
        )

    def _spec_to_tensor_desc(spec: dict[str, Any]) -> ps.TensorDesc:
        if spec["kind"] == "activation":
            qmode = int(spec["quant_mode"])
            if qmode == int(ps.QuantMode.PER_TENSOR_AFFINE):
                if spec["scale_rel"] is None:
                    raise LayoutNormalizeError(f"Tensor '{spec['ir_name']}' missing aux scale.")
                quant = ps.QuantDesc(
                    mode=qmode,
                    flags=0,
                    reserved0=0,
                    zero_point=int(spec["zp"]),
                    scale_ref=int(aux_offset + int(spec["scale_rel"])),
                    scale_count=1,
                    channel_offset=0,
                    group_size=0,
                    group_scale_ref=0,
                    zp_ref=0,
                )
            else:
                quant = ps.QuantDesc()
        elif spec["kind"] == "weight":
            qmode = int(spec["quant_mode"])
            if qmode == int(ps.QuantMode.NONE):
                quant = ps.QuantDesc()
            else:
                if spec["scale_rel"] is None or spec["zp_rel"] is None:
                    raise LayoutNormalizeError(
                        f"Weight tensor '{spec['display_name']}' missing aux scale/zp."
                    )
                scale_ref = int(aux_offset + int(spec["scale_rel"]))
                zp_ref = int(aux_offset + int(spec["zp_rel"]))
                if qmode == int(ps.QuantMode.PER_CHANNEL_SYM):
                    quant = ps.QuantDesc(
                        mode=qmode,
                        flags=0,
                        reserved0=0,
                        zero_point=0,
                        scale_ref=scale_ref,
                        scale_count=int(spec["scale_count"]),
                        channel_offset=0,
                        group_size=0,
                        group_scale_ref=0,
                        zp_ref=zp_ref,
                    )
                elif qmode == int(ps.QuantMode.GROUP_SYM):
                    quant = ps.QuantDesc(
                        mode=qmode,
                        flags=0,
                        reserved0=0,
                        zero_point=0,
                        scale_ref=scale_ref,
                        scale_count=int(spec["scale_count"]),
                        channel_offset=0,
                        group_size=int(spec["group_size"]),
                        group_scale_ref=scale_ref,
                        zp_ref=zp_ref,
                    )
                else:
                    quant = ps.QuantDesc()
        else:
            quant = ps.QuantDesc()
        span = ps.MemorySpan(
            buffer_slot=int(spec["slot"]),
            flags=0,
            byte_offset=int(spec["offset"]),
            byte_len=int(spec["span_len"]),
            reserved=0,
        )
        return ps.TensorDesc(
            addr=0,
            offset_bytes=int(spec["offset"]),
            row_stride_bytes=int(spec["row_stride_bytes"]),
            valid_m=int(spec["valid_m"]),
            valid_n=int(spec["valid_n"]),
            valid_k=int(spec["valid_k"]),
            dtype=int(spec["dtype"]),
            layout_kind=int(spec["layout_kind"]),
            ndim=2,
            span_count=1,
            quant=quant,
            flags=0,
            source_op_index=int(spec["source_op_index"]),
            name_ref=int(spec["name_ref"]),
            dims=(int(spec["rows"]), int(spec["cols"])),
            elem_strides=tuple(int(x) for x in spec["elem_strides"]),
            byte_strides=tuple(int(x) for x in spec["byte_strides"]),
            spans=(span,),
        )

    tensors = tuple(_spec_to_tensor_desc(spec) for spec in full_specs)
    tensor_names = tuple(str(spec["display_name"]) for spec in full_specs)
    tensor_roles = tuple(str(spec["role"]) for spec in full_specs)

    # IO tensor indices in lowering IO order.
    input_tensor_indices_list: list[int] = []
    output_tensor_indices_list: list[int] = []
    for b_idx, binding in enumerate(io_bindings):
        idx = int(io_activation_indices[b_idx])
        if int(getattr(binding, "direction", IO_DIR_INPUT)) == IO_DIR_OUTPUT or bool(binding_is_output[b_idx]):
            output_tensor_indices_list.append(idx)
        else:
            input_tensor_indices_list.append(idx)
    if len(input_tensor_indices_list) != len(input_names):
        raise LayoutNormalizeError(
            f"IO binding input count {len(input_tensor_indices_list)} != lowered inputs {len(input_names)}."
        )
    if len(output_tensor_indices_list) != len(output_names):
        raise LayoutNormalizeError(
            f"IO binding output count {len(output_tensor_indices_list)} != lowered outputs {len(output_names)}."
        )
    input_tensor_indices = tuple(input_tensor_indices_list)
    output_tensor_indices = tuple(output_tensor_indices_list)

    # Build normalized steps, GEMM payload blocks, OpRecords, and IO records.
    steps: list[NormalizedStep] = []
    staging_step_indices_list: list[int] = []
    params_bytes = bytearray(params_size)
    io_records = (
        state_ctx["io_records"]
        if state_ctx is not None
        else tuple(pp.V6IoRecord.from_package_io_binding(b) for b in io_bindings)
    )
    io_records_bytes = pp.pack_v6_io_records(io_records)
    resolved_ddr_arena_slot = int(
        BUFFER_SLOT_ARENA_DDR if used_arena_ddr_slot else BUFFER_SLOT_ARENA
    )

    for step_idx, entry in enumerate(scheduled_entries):
        w_idx = int(step_weight_tensor_indices[step_idx])
        e_idx = int(step_epilogue_tensor_indices[step_idx])
        w_span = tensors[w_idx].spans[0]
        e_span = tensors[e_idx].spans[0]

        if entry["kind"] == "stage":
            eff_spec = entry["spec"]
            is_copy_in = eff_spec.direction == StagingDirection.COPY_IN
            src_idx = int(entry["ext_idx"]) if is_copy_in else int(entry["shadow_idx"])
            dst_idx = int(entry["shadow_idx"]) if is_copy_in else int(entry["ext_idx"])
            src_tensor = tensors[src_idx]
            dst_tensor = tensors[dst_idx]
            src_span = src_tensor.spans[0]
            dst_span = dst_tensor.spans[0]
            stage_desc = _build_staging_copy_layer_desc(
                eff_spec,
                src_tensor=src_tensor,
                dst_tensor=dst_tensor,
            )
            try:
                stage_op_record = pp.OpRecord.from_layer_desc(
                    stage_desc,
                    input_slot=int(src_span.buffer_slot),
                    input2_slot=int(pp.OP_RECORD_SLOT_NONE),
                    output_slot=int(dst_span.buffer_slot),
                    weight_slot=BUFFER_SLOT_WEIGHTS,
                    epilogue_slot=BUFFER_SLOT_EPILOGUE,
                    reserved_slot=0,
                )
            except Exception as exc:  # noqa: BLE001
                raise LayoutNormalizeError(
                    f"Staging COPY_2D step '{entry['step_name']}' cannot be encoded as OpRecord: {exc}",
                    code="INVALID_PLACEMENT",
                ) from exc
            payload_offset = int(op_records_offset + step_idx * pp.OP_RECORD_BYTES)
            payload_size = int(pp.OP_RECORD_BYTES)
            payload_span = ps.MemorySpan(
                buffer_slot=BUFFER_SLOT_PARAMS,
                flags=0,
                byte_offset=int(payload_offset),
                byte_len=int(pp.OP_RECORD_BYTES),
                reserved=0,
            )
            stage_accesses: list[ps.Access] = []
            seen_stage_acc: set[tuple[int, int, int, int]] = set()

            def _add_stage_access(slot: int, mode: int, off: int, length: int) -> None:
                key = (int(slot), int(mode), int(off), int(length))
                if key in seen_stage_acc:
                    return
                seen_stage_acc.add(key)
                stage_accesses.append(ps.Access(
                    buffer_slot=int(slot),
                    mode=int(mode),
                    flags=0,
                    byte_offset=int(off),
                    byte_len=int(length),
                    reserved=0,
                ))

            for sp in src_tensor.spans:
                _add_stage_access(sp.buffer_slot, int(ps.AccessMode.READ), sp.byte_offset, sp.byte_len)
            for sp in tensors[w_idx].spans:
                _add_stage_access(sp.buffer_slot, int(ps.AccessMode.READ), sp.byte_offset, sp.byte_len)
            for sp in tensors[e_idx].spans:
                _add_stage_access(sp.buffer_slot, int(ps.AccessMode.READ), sp.byte_offset, sp.byte_len)
            _add_stage_access(
                payload_span.buffer_slot,
                int(ps.AccessMode.READ),
                payload_span.byte_offset,
                payload_span.byte_len,
            )
            for sp in dst_tensor.spans:
                _add_stage_access(sp.buffer_slot, int(ps.AccessMode.WRITE), sp.byte_offset, sp.byte_len)

            staging_step_indices_list.append(int(step_idx))
            steps.append(NormalizedStep(
                layer_index=int(step_idx),
                source_op_index=NORMALIZE_SOURCE_NONE,
                name=str(entry["step_name"]),
                name_ref=int(entry["name_ref"]),
                op_type=int(eff_spec.step_op_type),
                step_kind=int(ps.StepKind.COMPUTE_HW),
                engine_id=_engine_for_hw_op(eff_spec.step_op_type),
                payload_kind=int(ps.PayloadKind.NONE),
                payload_offset=int(payload_offset),
                payload_size=int(payload_size),
                op_record=stage_op_record,
                layer_desc=stage_desc,
                input_tensor_indices=(int(src_idx),),
                input_spans=(src_span,),
                input2_tensor_index=None,
                output_tensor_index=int(dst_idx),
                weight_tensor_index=int(w_idx),
                epilogue_tensor_index=int(e_idx),
                in_row_stride_bytes=int(src_tensor.row_stride_bytes),
                out_row_stride_bytes=int(dst_tensor.row_stride_bytes),
                in2_row_stride_bytes=0,
                in_arena_offset=int(stage_desc.in_arena_off),
                in2_arena_offset=0,
                out_arena_offset=int(stage_desc.out_arena_off),
                input_span=src_span,
                input2_span=None,
                output_span=dst_span,
                weight_span=w_span,
                epilogue_span=e_span,
                payload_span=payload_span,
                accesses=tuple(stage_accesses),
                is_gemm_payload=False,
                gemm_params=None,
                gemm_payload_offset=0,
                gemm_params_offset=0,
                gemm_canonical_weight_offset=0,
                gemm_canonical_weight_bytes=0,
                gemm_canonical_epilogue_offset=0,
                gemm_canonical_epilogue_count=0,
                weight_hw_offset=0,
                weight_hw_bytes=0,
                epilogue_hw_offset=0,
                epilogue_hw_bytes=0,
                is_staging_copy=True,
                staging_direction=str(eff_spec.direction.value),
                staging_root_name=str(eff_spec.root_name),
                staging_copy_spec=eff_spec,
            ))
            continue

        i = int(entry["orig_i"])
        info = layer_infos[i]
        layer = info["layer"]
        desc = info["desc"]
        op = info["op"]
        flags = int(info["flags"])
        is_hw = bool(info["is_hw"])
        in_names = info["input_names"]
        if staged_root_to_shadow_idx:
            in_idxs = tuple(
                int(staged_root_to_shadow_idx.get(
                    resolve_alias_root(placement_alias_parent, nm),
                    act_index_by_name[nm],
                ))
                for nm in in_names
            )
            out_root = resolve_alias_root(placement_alias_parent, info["output_name"])
            out_stage_spec = staged_root_to_spec.get(out_root)
            if out_stage_spec is not None and out_stage_spec.direction == StagingDirection.COPY_OUT:
                out_idx = int(staged_root_to_shadow_idx[out_root])
            else:
                out_idx = int(act_index_by_name[info["output_name"]])
        else:
            in_idxs = tuple(int(act_index_by_name[nm]) for nm in in_names)
            out_idx = int(act_index_by_name[info["output_name"]])
        if not in_idxs:
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' has no lowered input tensors."
            )
        primary_idx = int(in_idxs[0])
        input2_idx = int(in_idxs[1]) if len(in_idxs) >= 2 else None
        if op == OpType.FLATTEN_RESHAPE:
            # Recompute IN_PLACE_ALIAS against the final canonical tensor descriptors so
            # only byte-identical physical views skip the copy; padded-row/stride
            # compaction steps always execute.
            identity_alias = _flatten_descriptor_identity(
                tensors[primary_idx],
                tensors[out_idx],
                in_tile_blocked=bool(activation_specs[primary_idx].get("tile_blocked", False)),
                out_tile_blocked=bool(activation_specs[out_idx].get("tile_blocked", False)),
            )
            have_alias = bool(int(desc.flags) & int(LayerFlags.IN_PLACE_ALIAS))
            if have_alias != bool(identity_alias):
                new_flags = int(desc.flags)
                if identity_alias:
                    new_flags |= int(LayerFlags.IN_PLACE_ALIAS)
                else:
                    new_flags &= ~int(LayerFlags.IN_PLACE_ALIAS)
                desc = replace(desc, flags=int(new_flags))
                info["desc"] = desc
                info["flags"] = int(new_flags)
                flags = int(new_flags)
                is_hw = bool(flags & int(LayerFlags.HW_ACCELERATED))
        in_spans = tuple(tensors[idx].spans[0] for idx in in_idxs)
        in_span = in_spans[0]
        in2_span = tensors[input2_idx].spans[0] if input2_idx is not None else None
        out_span = tensors[out_idx].spans[0]
        if state_ctx is not None:
            state_act_idxs = (int(state_ctx["in_act_idx"]), int(state_ctx["out_act_idx"]))
            desc_updates: dict[str, int] = {}
            if primary_idx in state_act_idxs and int(desc.in_arena_off) != int(in_span.byte_offset):
                desc_updates["in_arena_off"] = int(in_span.byte_offset)
            if (
                input2_idx is not None
                and in2_span is not None
                and input2_idx in state_act_idxs
                and (flags & int(LayerFlags.IM2COL_NEEDED)) == 0
                and int(desc.in2_arena_off) != int(in2_span.byte_offset)
            ):
                desc_updates["in2_arena_off"] = int(in2_span.byte_offset)
            if out_idx == int(state_ctx["out_act_idx"]) and int(desc.out_arena_off) != int(out_span.byte_offset):
                desc_updates["out_arena_off"] = int(out_span.byte_offset)
            if desc_updates:
                desc = replace(desc, **desc_updates)
                info["desc"] = desc
        if resolved_placement is not None:
            p_updates: dict[str, int] = {}
            if int(desc.in_arena_off) != int(in_span.byte_offset):
                p_updates["in_arena_off"] = int(in_span.byte_offset)
            if (flags & int(LayerFlags.IM2COL_NEEDED)) != 0:
                if int(desc.in2_arena_off) != int(resolved_placement.scratch_offset_bytes):
                    p_updates["in2_arena_off"] = int(resolved_placement.scratch_offset_bytes)
            elif input2_idx is not None and in2_span is not None:
                if int(desc.in2_arena_off) != int(in2_span.byte_offset):
                    p_updates["in2_arena_off"] = int(in2_span.byte_offset)
            if int(desc.out_arena_off) != int(out_span.byte_offset):
                p_updates["out_arena_off"] = int(out_span.byte_offset)
            if (
                op == OpType.WHERE_SELECT
                and (int(desc.reserved0) & _WHERE_Y_SCALAR_FLAG) == 0
                and len(in_idxs) >= 2
            ):
                y_off_val = int(tensors[in_idxs[-1]].spans[0].byte_offset) & 0xFFFFFFFF
                if int(desc.pads_packed) != y_off_val:
                    p_updates["pads_packed"] = y_off_val
            onchip_space_mask = (
                int(LAYER_SPACE_IN_ONCHIP)
                | int(LAYER_SPACE_IN2_ONCHIP)
                | int(LAYER_SPACE_OUT_ONCHIP)
            )
            new_out_dt = int(desc.out_dtype) & ~onchip_space_mask
            if (
                int(tensors[primary_idx].layout_kind) == int(ps.LayoutKind.ONCHIP)
                and (flags & int(LayerFlags.IM2COL_NEEDED)) == 0
            ):
                new_out_dt |= int(LAYER_SPACE_IN_ONCHIP)
            if (
                input2_idx is not None
                and (flags & int(LayerFlags.IM2COL_NEEDED)) == 0
                and int(tensors[input2_idx].layout_kind) == int(ps.LayoutKind.ONCHIP)
            ):
                new_out_dt |= int(LAYER_SPACE_IN2_ONCHIP)
            if int(tensors[out_idx].layout_kind) == int(ps.LayoutKind.ONCHIP):
                new_out_dt |= int(LAYER_SPACE_OUT_ONCHIP)
            if int(desc.out_dtype) != new_out_dt:
                p_updates["out_dtype"] = int(new_out_dt)
            if p_updates:
                desc = replace(desc, **p_updates)
                info["desc"] = desc

        if is_hw:
            step_kind = int(ps.StepKind.COMPUTE_HW)
            engine_id = _engine_for_hw_op(op)
            is_gemm_payload = bool(info.get("is_gemm_payload", False))
            payload_kind = int(ps.PayloadKind.GEMM if is_gemm_payload else ps.PayloadKind.NONE)
        else:
            step_kind = _step_kind_for_cpu_layout_op(op)
            engine_id = int(ps.EngineId.CPU)
            is_gemm_payload = False
            payload_kind = int(ps.PayloadKind.NONE)

        input_slot = int(in_span.buffer_slot)
        input2_slot = int(in2_span.buffer_slot) if in2_span is not None else int(pp.OP_RECORD_SLOT_NONE)
        output_slot = int(out_span.buffer_slot)
        try:
            op_record = pp.OpRecord.from_layer_desc(
                desc,
                input_slot=input_slot,
                input2_slot=input2_slot,
                output_slot=output_slot,
                weight_slot=BUFFER_SLOT_WEIGHTS,
                epilogue_slot=BUFFER_SLOT_EPILOGUE,
                reserved_slot=0,
            )
        except Exception as exc:  # noqa: BLE001
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' cannot be encoded as OpRecord: {exc}"
            ) from exc

        if is_gemm_payload:
            block_idx = int(info["block_index"])
            gemm_payload_offset = int(params_offset + block_idx * NORMALIZE_PARAMS_BLOCK_BYTES)
            gemm_params_offset = int(gemm_payload_offset + COMPUTE_PAYLOAD_BYTES)
            payload_offset = gemm_payload_offset
            payload_size = int(COMPUTE_PAYLOAD_BYTES)
            tile_m, tile_n, tile_k, simd_k = (
                int(hw_config.tile_m), int(hw_config.tile_n),
                int(hw_config.tile_k), int(hw_config.simd_k),
            )
            m = int(desc.out_h) * int(desc.out_w)
            n = int(desc.out_c)
            k = int(desc.in_c)
            m_padded = int(desc.m_padded)
            n_padded = int(desc.n_padded)
            k_padded = int(desc.k_padded)
            if m <= 0 or n <= 0 or k <= 0:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' has invalid logical dims M={m},N={n},K={k}."
                )
            if (m_padded % tile_m) != 0 or (n_padded % tile_n) != 0 or (k_padded % tile_k) != 0:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' padded dims ({m_padded},{n_padded},{k_padded}) "
                    f"are not aligned to tile ({tile_m},{tile_n},{tile_k})."
                )
            m_tiles = m_padded // tile_m
            n_tiles = n_padded // tile_n
            k_tiles = k_padded // tile_k
            tile_count = m_tiles * n_tiles
            gflags = (
                pp.GEMM_PARAMS_FLAG_PER_CHANNEL
                | pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS
                | pp.GEMM_PARAMS_FLAG_TAIL_FROZEN
            )
            if bool(info.get("canon_asym_w_zp", False)):
                gflags |= pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP
            w_tensor = tensors[w_idx]
            if int(w_tensor.quant.mode) != int(ps.QuantMode.PER_CHANNEL_SYM):
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' weight tensor is not PER_CHANNEL_SYM."
                )
            weight_scale_ref = int(w_tensor.quant.scale_ref)
            weight_scale_count = int(w_tensor.quant.scale_count)
            weight_zp_ref = int(w_tensor.quant.zp_ref)
            in_scale_ref = int(tensors[primary_idx].quant.scale_ref)
            out_scale_ref = int(tensors[out_idx].quant.scale_ref)
            if weight_zp_ref == 0 or weight_scale_ref == 0 or in_scale_ref == 0 or out_scale_ref == 0:
                raise LayoutNormalizeError(
                    f"GEMM layer '{layer.name}' missing canonical quant aux refs."
                )
            gparams = pp.GemmParams(
                version=pp.GEMM_PARAMS_VERSION,
                m=m,
                n=n,
                k=k,
                m_padded=m_padded,
                n_padded=n_padded,
                k_padded=k_padded,
                m_tiles=m_tiles,
                n_tiles=n_tiles,
                k_tiles=k_tiles,
                tile_count=tile_count,
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                simd_k=simd_k,
                flags=int(gflags),
                reserved_u16=0,
                in_dtype=int(desc.in_dtype),
                w_dtype=int(desc.w_dtype),
                out_dtype=int(getattr(layer, "out_dtype", int(desc.out_dtype) & 0xFF)),
                act_type=int(desc.act_type),
                reserved_u8_0=0,
                reserved_u8_1=0,
                reserved_u8_2=0,
                reserved_u8_3=0,
                in_zp=int(getattr(layer, "in_zp", int(desc.in_zp))),
                out_zp=int(getattr(layer, "out_zp", int(desc.out_zp))),
                clamp_min=int(desc.clamp_min),
                clamp_max=int(desc.clamp_max),
                weight_offset=int(aux_offset + int(info["canon_weight_rel"])),
                weight_bytes=int(info["canon_weight_len"]),
                weight_row_stride_bytes=int(info["canon_weight_row_stride"]),
                epilogue_offset=int(aux_offset + int(info["canon_epi_rel"])),
                epilogue_count=int(info["canon_epi_count"]),
                epilogue_record_bytes=int(pp.EPILOGUE_RECORD_BYTES),
                weight_scale_ref=weight_scale_ref,
                weight_scale_count=weight_scale_count,
                weight_zp_ref=weight_zp_ref,
                weight_zp_count=weight_scale_count,
                in_scale_ref=in_scale_ref,
                out_scale_ref=out_scale_ref,
            )
            gpacked = pp.pack_gemm_params(gparams)
            if len(gpacked) != pp.GEMM_PARAMS_BYTES:
                raise LayoutNormalizeError("Packed GemmParams byte length mismatch.")
            compute_payload = ps.ComputePayload(
                op_kind=int(pp.PAYLOAD_OP_KIND_GEMM),
                flags=int(pp.make_gemm_payload_flags(
                    per_channel=True,
                    canonical_weights=True,
                    act_type=int(desc.act_type),
                )),
                input_tensor=int(primary_idx),
                input2_tensor=int(NORMALIZE_GEMM_TENSOR_REF_NONE),
                weight_tensor=int(w_idx),
                output_tensor=int(out_idx),
                epilogue_tensor=int(e_idx),
                lut_tensor=int(NORMALIZE_GEMM_TENSOR_REF_NONE),
                params_offset=int(gemm_params_offset),
                params_size=int(pp.GEMM_PARAMS_BYTES),
                reserved0=0,
                reserved1=0,
            )
            cp_bytes = compute_payload.pack()
            if len(cp_bytes) != COMPUTE_PAYLOAD_BYTES:
                raise LayoutNormalizeError("Packed ComputePayload byte length mismatch.")
            block_rel = int(block_idx * NORMALIZE_PARAMS_BLOCK_BYTES)
            params_bytes[block_rel:block_rel + COMPUTE_PAYLOAD_BYTES] = cp_bytes
            params_bytes[block_rel + COMPUTE_PAYLOAD_BYTES:
                         block_rel + COMPUTE_PAYLOAD_BYTES + pp.GEMM_PARAMS_BYTES] = gpacked
            payload_span = ps.MemorySpan(
                buffer_slot=BUFFER_SLOT_PARAMS,
                flags=0,
                byte_offset=int(gemm_payload_offset),
                byte_len=int(COMPUTE_PAYLOAD_BYTES + pp.GEMM_PARAMS_BYTES),
                reserved=0,
            )
            gemm_canonical_weight_offset = int(gparams.weight_offset)
            gemm_canonical_weight_bytes = int(gparams.weight_bytes)
            gemm_canonical_epilogue_offset = int(gparams.epilogue_offset)
            gemm_canonical_epilogue_count = int(gparams.epilogue_count)
            gemm_params_offset_field = int(gemm_params_offset)
        else:
            payload_offset = int(op_records_offset + step_idx * pp.OP_RECORD_BYTES)
            payload_size = int(pp.OP_RECORD_BYTES)
            gemm_payload_offset = 0
            gemm_params_offset = 0
            gemm_params_offset_field = 0
            gparams = None
            payload_span = ps.MemorySpan(
                buffer_slot=BUFFER_SLOT_PARAMS,
                flags=0,
                byte_offset=int(payload_offset),
                byte_len=int(pp.OP_RECORD_BYTES),
                reserved=0,
            )
            gemm_canonical_weight_offset = 0
            gemm_canonical_weight_bytes = 0
            gemm_canonical_epilogue_offset = 0
            gemm_canonical_epilogue_count = 0

        # Accesses: all inputs/weight/epilogue/payload reads + output write (deduped).
        accesses_list: list[ps.Access] = []
        seen_access: set[tuple[int, int, int, int]] = set()

        def _add_access(slot: int, mode: int, off: int, length: int) -> None:
            key = (int(slot), int(mode), int(off), int(length))
            if key in seen_access:
                return
            seen_access.add(key)
            accesses_list.append(ps.Access(
                buffer_slot=int(slot),
                mode=int(mode),
                flags=0,
                byte_offset=int(off),
                byte_len=int(length),
                reserved=0,
            ))

        for idx in in_idxs:
            for span in tensors[idx].spans:
                _add_access(span.buffer_slot, int(ps.AccessMode.READ), span.byte_offset, span.byte_len)
        for span in tensors[w_idx].spans:
            _add_access(span.buffer_slot, int(ps.AccessMode.READ), span.byte_offset, span.byte_len)
        for span in tensors[e_idx].spans:
            _add_access(span.buffer_slot, int(ps.AccessMode.READ), span.byte_offset, span.byte_len)
        _add_access(
            payload_span.buffer_slot,
            int(ps.AccessMode.READ),
            payload_span.byte_offset,
            payload_span.byte_len,
        )
        for span in tensors[out_idx].spans:
            _add_access(span.buffer_slot, int(ps.AccessMode.WRITE), span.byte_offset, span.byte_len)
        if (int(flags) & int(LayerFlags.IM2COL_NEEDED)) != 0:
            if op == OpType.GEMM:
                scratch_groups = 1
            else:
                scratch_groups = max(1, dl.aux_u16(desc))
            scratch_len = (
                int(scratch_groups) * int(desc.m_padded) * int(desc.k_padded)
            )
            if scratch_len > 0:
                _add_access(
                    int(resolved_ddr_arena_slot),
                    int(ps.AccessMode.RW),
                    int(desc.in2_arena_off),
                    int(scratch_len),
                )
        if len(accesses_list) > int(ps.LP_MAX_ACCESS_PER_STEP):
            raise LayoutNormalizeError(
                f"Layer '{layer.name}' has {len(accesses_list)} accesses; "
                f"limit is {int(ps.LP_MAX_ACCESS_PER_STEP)}."
            )

        steps.append(NormalizedStep(
            layer_index=int(step_idx),
            source_op_index=int(source_indices[i]),
            name=str(layer.name),
            name_ref=int(layer_name_refs[i]),
            op_type=int(desc.op_type),
            step_kind=int(step_kind),
            engine_id=int(engine_id),
            payload_kind=int(payload_kind),
            payload_offset=int(payload_offset),
            payload_size=int(payload_size),
            op_record=op_record,
            layer_desc=desc,
            input_tensor_indices=in_idxs,
            input_spans=in_spans,
            input2_tensor_index=input2_idx,
            output_tensor_index=out_idx,
            weight_tensor_index=w_idx,
            epilogue_tensor_index=e_idx,
            in_row_stride_bytes=int(tensors[primary_idx].row_stride_bytes),
            out_row_stride_bytes=int(tensors[out_idx].row_stride_bytes),
            in2_row_stride_bytes=int(tensors[input2_idx].row_stride_bytes) if input2_idx is not None else 0,
            in_arena_offset=int(desc.in_arena_off),
            in2_arena_offset=int(desc.in2_arena_off),
            out_arena_offset=int(desc.out_arena_off),
            input_span=in_span,
            input2_span=in2_span,
            output_span=out_span,
            weight_span=w_span,
            epilogue_span=e_span,
            payload_span=payload_span,
            accesses=tuple(accesses_list),
            is_gemm_payload=bool(is_gemm_payload),
            gemm_params=gparams,
            gemm_payload_offset=int(gemm_payload_offset),
            gemm_params_offset=int(gemm_params_offset_field),
            gemm_canonical_weight_offset=int(gemm_canonical_weight_offset),
            gemm_canonical_weight_bytes=int(gemm_canonical_weight_bytes),
            gemm_canonical_epilogue_offset=int(gemm_canonical_epilogue_offset),
            gemm_canonical_epilogue_count=int(gemm_canonical_epilogue_count),
            weight_hw_offset=int(weight_ranges[i][0]),
            weight_hw_bytes=int(weight_ranges[i][1]),
            epilogue_hw_offset=int(epilogue_ranges[i][0]),
            epilogue_hw_bytes=int(epilogue_ranges[i][1]),
        ))

    steps_tuple = tuple(steps)
    op_records_bytes = pp.pack_op_records(step.op_record for step in steps_tuple)
    if len(op_records_bytes) != op_records_size:
        raise LayoutNormalizeError(
            f"OpRecord region length {len(op_records_bytes)} != {op_records_size}."
        )
    constants, constants_header = pp.build_constants_image(
        weights=weights_blob,
        epilogue=epilogue_blob,
        params=bytes(params_bytes),
        aux=aux_image,
        op_records=op_records_bytes,
        io_records=io_records_bytes,
        record_count=len(steps_tuple),
    )
    expected_offsets = {
        "weights": (weights_offset, weights_region_size),
        "epilogue": (epilogue_offset, epilogue_region_size),
        "params": (params_offset, params_size),
        "aux": (aux_offset, aux_size),
        "op_records": (op_records_offset, op_records_size),
        "io_records": (io_records_offset, io_records_size),
    }
    for name, (off, size) in expected_offsets.items():
        h_off = int(getattr(constants_header, f"{name}_offset"))
        h_size = int(getattr(constants_header, f"{name}_size"))
        if h_off != int(off) or h_size != int(size):
            raise LayoutNormalizeError(
                f"Internal constants layout mismatch for {name}: "
                f"expected ({off},{size}), builder produced ({h_off},{h_size})."
            )
    if int(constants_header.total_size) != int(constants_total_size):
        raise LayoutNormalizeError("Internal constants total_size mismatch.")

    # Buffer sizes (canonical 6 slots, plus optional slot 6 when slot 4 is ONCHIP and a
    # DDR arena sibling / host scratch region is required; 64B aligned; may be 0 if unused).
    slot_count_total = BUFFER_SLOT_COUNT + (1 if used_arena_ddr_slot else 0)
    slot_max: dict[int, int] = {slot: 0 for slot in range(slot_count_total)}
    for spec in activation_specs:
        end = int(spec["offset"]) + int(spec["span_len"])
        slot = int(spec["slot"])
        if end > slot_max[slot]:
            slot_max[slot] = end
        if int(spec["slot"]) == BUFFER_SLOT_INPUT:
            alloc = arena_plan.get(str(spec["ir_name"]))
            if alloc is not None and not bool(getattr(alloc, "onchip", False)):
                alloc_end = int(spec["offset"]) + int(alloc.size_bytes)
                if alloc_end > slot_max[slot]:
                    slot_max[slot] = alloc_end
    intermediate_end = 0
    io_max_end = (
        max((int(rec.arena_offset) + int(rec.byte_size) for rec in io_records), default=0)
        if resolved_placement is not None
        else 0
    )
    placement_arena_req = (
        int(resolved_placement.total_arena_ddr_bytes)
        if resolved_placement is not None
        else 0
    )
    onchip_end = 0
    if used_arena_ddr_slot or has_onchip_arena:
        for spec in activation_specs:
            spec_slot = int(spec["slot"])
            spec_is_onchip = int(spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP)
            if spec_slot == BUFFER_SLOT_ARENA_DDR or (
                spec_slot == BUFFER_SLOT_ARENA and not spec_is_onchip
            ):
                intermediate_end = max(intermediate_end, int(spec["offset"]) + int(spec["span_len"]))
        arena_size = dl.align_up_bytes(
            max(int(lowered.arena_bytes), int(placement_arena_req), int(intermediate_end), int(io_max_end)),
            BUFFER_ALIGNMENT_BYTES,
        )
        if arena_size < int(intermediate_end):
            raise LayoutNormalizeError(
                f"Arena size {arena_size} cannot contain DDR intermediate tensor span end {intermediate_end}."
            )
        if arena_size != int(lowered.arena_bytes) and int(lowered.arena_bytes) > 0:
            layout_warnings.append(
                f"arena_bytes expanded from lowered.arena_bytes={int(lowered.arena_bytes)} "
                f"to {arena_size} to bound normalized DDR tensor spans."
            )
        for spec in activation_specs:
            if (
                int(spec["slot"]) == BUFFER_SLOT_ARENA and
                int(spec["layout_kind"]) == int(ps.LayoutKind.ONCHIP)
            ):
                onchip_end = max(onchip_end, int(spec["offset"]) + int(spec["span_len"]))
        total_onchip_req = (
            int(resolved_placement.total_onchip_bytes)
            if resolved_placement is not None
            else int(getattr(lowered, "onchip_bytes_used", 0) or 0)
        )
        arena_slot_size = dl.align_up_bytes(
            max(int(onchip_end), int(total_onchip_req), BUFFER_ALIGNMENT_BYTES),
            BUFFER_ALIGNMENT_BYTES,
        )
        if arena_slot_size < int(onchip_end):
            raise LayoutNormalizeError(
                f"ONCHIP slot size {arena_slot_size} cannot contain tensor span end {onchip_end}."
            )
        if (
            resolved_placement is not None
            and arena_slot_size > int(hw_config.onchip_arena_bytes)
        ):
            raise LayoutNormalizeError(
                f"ONCHIP slot 4 size {arena_slot_size} exceeds target onchip_arena_bytes="
                f"{int(hw_config.onchip_arena_bytes)}.",
                code="ONCHIP_CAPACITY_EXCEEDED",
            )
    else:
        for spec in activation_specs:
            if int(spec["slot"]) == BUFFER_SLOT_ARENA:
                intermediate_end = max(intermediate_end, int(spec["offset"]) + int(spec["span_len"]))
        arena_size = dl.align_up_bytes(
            max(int(lowered.arena_bytes), int(placement_arena_req), int(intermediate_end), int(io_max_end)),
            BUFFER_ALIGNMENT_BYTES,
        )
        if arena_size < int(intermediate_end):
            raise LayoutNormalizeError(
                f"Arena size {arena_size} cannot contain intermediate tensor span end {intermediate_end}."
            )
        if arena_size != int(lowered.arena_bytes) and int(lowered.arena_bytes) > 0:
            # Preserve lowered effective arena sizing; only expand if required to bound spans.
            layout_warnings.append(
                f"arena_bytes expanded from lowered.arena_bytes={int(lowered.arena_bytes)} "
                f"to {arena_size} to bound normalized tensor spans."
            )
        arena_slot_size = int(arena_size)
    if state_ctx is not None:
        state_req_arena = dl.align_up_bytes(
            int(state_ctx["shared_offset"]) + int(state_ctx["byte_size"]),
            BUFFER_ALIGNMENT_BYTES,
        )
        if state_req_arena > arena_size:
            arena_size = int(state_req_arena)
            if not (used_arena_ddr_slot or has_onchip_arena):
                arena_slot_size = int(arena_size)
    input_slot_size = dl.align_up_bytes(slot_max[BUFFER_SLOT_INPUT], BUFFER_ALIGNMENT_BYTES) if slot_max[BUFFER_SLOT_INPUT] > 0 else 0
    output_slot_size = dl.align_up_bytes(slot_max[BUFFER_SLOT_OUTPUT], BUFFER_ALIGNMENT_BYTES) if slot_max[BUFFER_SLOT_OUTPUT] > 0 else 0
    buffer_sizes = [
        int(input_slot_size),
        int(weights_region_size),
        int(epilogue_region_size),
        int(len(constants)),
        int(arena_slot_size),
        int(output_slot_size),
    ]
    owner_map = [
        int(ps.BufferOwner.INPUT),
        int(ps.BufferOwner.WEIGHTS),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.ARENA),
        int(ps.BufferOwner.OUTPUT),
    ]
    buffer_roles = BUFFER_ROLES
    if used_arena_ddr_slot:
        buffer_sizes.append(int(arena_size))
        owner_map.append(int(ps.BufferOwner.ARENA))
        buffer_roles = BUFFER_ROLES + ("arena_ddr",)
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
        for slot in range(slot_count_total)
    )
    # Validate tensor spans and accesses against the finalized buffers.
    slot_layout_kinds: dict[int, set[int]] = {}
    for t_idx, tensor in enumerate(tensors):
        is_onchip_layout = int(tensor.layout_kind) == int(ps.LayoutKind.ONCHIP)
        for span in tensor.spans:
            slot = int(span.buffer_slot)
            if slot < 0 or slot >= len(buffers):
                raise LayoutNormalizeError(f"tensor[{t_idx}] span buffer_slot={slot} out of range.")
            if int(span.byte_offset) + int(span.byte_len) > int(buffers[slot].size):
                raise LayoutNormalizeError(
                    f"tensor[{t_idx}] span [{span.byte_offset},{int(span.byte_offset) + int(span.byte_len)}) "
                    f"exceeds buffer slot {slot} size {buffers[slot].size}."
                )
            slot_layout_kinds.setdefault(slot, set()).add(
                int(ps.LayoutKind.ONCHIP) if is_onchip_layout else int(ps.LayoutKind.RAW)
            )
        if int(tensor.layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
            raise LayoutNormalizeError(
                f"tensor[{t_idx}] emitted TILED_BLOCKED layout, which v6 loader rejects."
            )
        if int(tensor.name_ref) < 0 or int(tensor.name_ref) >= len(name_table.names):
            raise LayoutNormalizeError(f"tensor[{t_idx}] name_ref out of range.")
        if (
            int(tensor.source_op_index) != NORMALIZE_SOURCE_NONE and
            int(tensor.source_op_index) >= source_op_count and
            source_op_count > 0
        ):
            raise LayoutNormalizeError(f"tensor[{t_idx}] source_op_index out of range.")
    mixed_slots = sorted(
        slot
        for slot, kinds in slot_layout_kinds.items()
        if int(ps.LayoutKind.ONCHIP) in kinds and len(kinds) > 1
    )
    if mixed_slots:
        raise LayoutNormalizeError(
            f"Buffer slot(s) {mixed_slots} mix ONCHIP and non-ONCHIP tensor layouts; "
            "v6 runtime requires any ONCHIP slot to be exclusively ONCHIP."
        )
    onchip_slots = sorted(
        slot
        for slot, kinds in slot_layout_kinds.items()
        if int(ps.LayoutKind.ONCHIP) in kinds
    )
    if len(onchip_slots) > 1:
        raise LayoutNormalizeError(
            f"Multiple ONCHIP buffer slots {onchip_slots} are unsupported by the v6 runtime."
        )
    if any(slot != BUFFER_SLOT_ARENA for slot in onchip_slots):
        raise LayoutNormalizeError(
            f"ONCHIP tensor layouts must use canonical slot {BUFFER_SLOT_ARENA}; got {onchip_slots}."
        )
    if used_arena_ddr_slot:
        if len(buffers) != BUFFER_SLOT_COUNT + 1:
            raise LayoutNormalizeError(
                f"Mixed ONCHIP/DDR arena requires {BUFFER_SLOT_COUNT + 1} buffers, got {len(buffers)}."
            )
        if int(buffers[BUFFER_SLOT_ARENA_DDR].owner_class) != int(ps.BufferOwner.ARENA):
            raise LayoutNormalizeError(
                f"DDR arena sibling slot {BUFFER_SLOT_ARENA_DDR} must use owner ARENA."
            )
        if BUFFER_SLOT_ARENA not in onchip_slots:
            raise LayoutNormalizeError(
                "Mixed ONCHIP/DDR arena plan requires ONCHIP tensors in slot 4."
            )
    for s_idx, step in enumerate(steps_tuple):
        for acc_idx, access in enumerate(step.accesses):
            if int(access.buffer_slot) < 0 or int(access.buffer_slot) >= len(buffers):
                raise LayoutNormalizeError(
                    f"step[{s_idx}] access[{acc_idx}] buffer_slot={access.buffer_slot} out of range."
                )
            if int(access.byte_offset) + int(access.byte_len) > int(buffers[int(access.buffer_slot)].size):
                raise LayoutNormalizeError(
                    f"step[{s_idx}] access[{acc_idx}] interval [{access.byte_offset},"
                    f"{int(access.byte_offset) + int(access.byte_len)}) exceeds buffer slot "
                    f"{access.buffer_slot} size {buffers[int(access.buffer_slot)].size}."
                )
        if int(step.name_ref) < 0 or int(step.name_ref) >= len(name_table.names):
            raise LayoutNormalizeError(f"step[{s_idx}] name_ref out of range.")
        if (
            int(step.source_op_index) != NORMALIZE_SOURCE_NONE and
            source_op_count > 0 and
            int(step.source_op_index) >= source_op_count
        ):
            raise LayoutNormalizeError(f"step[{s_idx}] source_op_index out of range.")

    total_tile_count = sum(
        int(step.gemm_params.tile_count)
        for step in steps_tuple
        if step.gemm_params is not None
    )
    if resolved_placement is not None:
        workspace_bytes = int(resolved_placement.scratch_bytes)
        total_onchip_bytes = int(arena_slot_size) if has_onchip_arena else 0
    else:
        workspace_bytes = int(getattr(lowered, "scratch_bytes", 0) or 0)
        total_onchip_bytes = int(getattr(lowered, "onchip_bytes_used", 0) or 0)
    return NormalizedPlan(
        graph_name=str(graph_ir.name or lowered.graph_name),
        hw_config=hw_config,
        hw_geometry=ps.hw_geometry_from_hw_config(hw_config),
        required_features=int(required_features),
        buffers=buffers,
        buffer_roles=buffer_roles,
        tensors=tensors,
        tensor_names=tensor_names,
        tensor_roles=tensor_roles,
        names=tuple(name_table.names),
        steps=steps_tuple,
        io_records=io_records,
        constants=constants,
        constants_header=constants_header,
        arena_bytes=int(arena_size),
        workspace_bytes=int(workspace_bytes),
        total_onchip_bytes=int(total_onchip_bytes),
        total_tile_count=int(total_tile_count),
        input_tensor_indices=tuple(int(x) for x in input_tensor_indices),
        output_tensor_indices=tuple(int(x) for x in output_tensor_indices),
        input_names=tuple(input_names),
        output_names=tuple(output_names),
        source_op_count=int(source_op_count),
        layout_warnings=tuple(layout_warnings),
        tile_blocked_tensor_names=tuple(dict.fromkeys(tile_blocked_names)),
        arena_ddr_slot=int(BUFFER_SLOT_ARENA_DDR if used_arena_ddr_slot else BUFFER_SLOT_ARENA),
        activation_placement=resolved_placement,
        staging_copy_specs=effective_staging_specs,
        staging_step_indices=tuple(staging_step_indices_list),
    )



def foldable_identity_reshape_layers(
    layers,
    tensors,
    *,
    input_names,
    output_names,
    alias_parent,
    strided_roots,
    pad64_roots,
    tile_blocked_roots,
    hw_config: HardwareConfig,
):
    """Return indices of `FLATTEN_RESHAPE` layers that are provable zero-work views.

    The fold is strictly compiler-side and conservative: a reshape is foldable only when it
    is a pure logical re-view of the same activation storage:

      * both sides are non-IO activation tensors (both map to the arena buffer slot after
        normalization);
      * input/output alias the same storage root;
      * dtype and element count match;
      * identical 2D matrix geometry `(rows, cols)` is a no-op for both dense and
        strided/PAD64/tile-blocked root layouts (uniform root stride on both views), while
        shape-changing views require a flag-free root with tile/dma-aligned dense columns
        (with grouped-convolution per-group alignment handled explicitly);
      * no operand uses the WHERE_SELECT special stride encoding.

    Non-dense / padded-row compaction reshapes and entry/output reshapes crossing buffer
    slots remain explicit layout steps.  This helper owns the proof so later passes and
    `layout_normalize_full` consume the resulting canonical layered plan unchanged.
    """
    def _root(name: str) -> str:
        cur = str(name)
        seen = set()
        while cur in alias_parent and cur not in seen:
            seen.add(cur)
            cur = str(alias_parent[cur])
        return cur

    io_names = set(str(x) for x in (*input_names, *output_names))
    io_roots = {_root(x) for x in io_names}
    strided = set(strided_roots)
    padded64 = set(pad64_roots)
    blocked = set(tile_blocked_roots)
    tn = int(hw_config.tile_n)
    tm = int(hw_config.tile_m)
    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)
    align_cols = max(1, tn, tm, dma_bytes)

    # Root producer lookup (resolve alias chains through the storage root; skip ambiguous
    # roots produced by more than one non-reshape layer).
    producers_by_root: dict[str, list] = {}
    for layer in layers:
        if layer.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(_root(str(layer.output)), []).append(layer)

    # Consumers of any tensor name/alias rooted where WHERE_SELECT's custom stride encoding
    # is used; folding across such roots could change the view layout observed by WHERE.
    where_operand_roots = set()
    for layer in layers:
        if layer.op_type == OpType.WHERE_SELECT:
            for inp in layer.inputs:
                where_operand_roots.add(_root(str(inp)))

    foldable = []
    for idx, layer in enumerate(layers):
        if layer.op_type != OpType.FLATTEN_RESHAPE:
            continue
        if len(layer.inputs) != 1:
            continue
        in_nm = str(layer.inputs[0])
        out_nm = str(layer.output)
        if in_nm in io_names or out_nm in io_names:
            continue
        t_in = tensors.get(in_nm)
        t_out = tensors.get(out_nm)
        if t_in is None or t_out is None:
            continue
        try:
            in_dtype = DType(int(layer.in_dtype))
            out_dtype = DType(int(layer.out_dtype))
        except (TypeError, ValueError):
            continue
        if in_dtype != out_dtype:
            continue
        if in_dtype not in (DType.INT8, DType.UINT8, DType.INT32):
            continue
        if int(t_in.dtype) != int(in_dtype) or int(t_out.dtype) != int(out_dtype):
            continue
        in_shape = (int(t_in.shape_nhwc[0]), int(t_in.shape_nhwc[1]), int(t_in.shape_nhwc[2]))
        out_shape = (int(t_out.shape_nhwc[0]), int(t_out.shape_nhwc[1]), int(t_out.shape_nhwc[2]))
        if in_shape != (int(layer.in_h), int(layer.in_w), int(layer.in_c)):
            continue
        if out_shape != (int(layer.out_h), int(layer.out_w), int(layer.out_c)):
            continue
        if min(*in_shape, *out_shape) <= 0:
            continue
        in_rows = int(in_shape[0]) * int(in_shape[1])
        in_cols = int(in_shape[2])
        out_rows = int(out_shape[0]) * int(out_shape[1])
        out_cols = int(out_shape[2])
        if in_rows * in_cols != out_rows * out_cols:
            continue
        root_in = _root(in_nm)
        root_out = _root(out_nm)
        if root_in != root_out:
            continue
        if root_in in io_roots or root_out in io_roots:
            continue
        if root_in in where_operand_roots or root_out in where_operand_roots:
            continue
        root_producers = producers_by_root.get(root_in, [])
        if len(root_producers) > 1:
            # Ambiguous storage-root producer: keep the reshape explicit.
            continue
        root_has_layout_flag = (
            root_in in strided or root_in in padded64 or root_in in blocked
        )
        same_matrix_view = (in_rows == out_rows and in_cols == out_cols)
        prod = root_producers[0] if root_producers else None
        if prod is not None and prod.op_type == OpType.CONV2D:
            groups = max(1, int(getattr(prod, "group", 1)))
            if groups > 1:
                if int(prod.out_c) % groups != 0:
                    continue
                if ((int(prod.out_c) // groups) % max(1, tn)) != 0:
                    continue
        if same_matrix_view:
            # Identical 2D row geometry: strided/PAD64/tile-blocked roots carry a uniform
            # root stride on both views; otherwise dense tile/dma-aligned columns guarantee
            # matching hardware-producer and consumer row strides.
            if (not root_has_layout_flag) and (in_cols % align_cols) != 0:
                continue
        else:
            # Shape-changing dense view: only safe when neither side carries a layout flag
            # and both multi-row sides are guaranteed dense and tile/dma aligned.
            if root_has_layout_flag:
                continue
            if in_rows > 1 and (in_cols % align_cols) != 0:
                continue
            if out_rows > 1 and (out_cols % max(1, dma_bytes)) != 0:
                continue
        foldable.append(int(idx))
    return tuple(foldable)


__all__ = [
    "BUFFER_SLOT_INPUT",
    "BUFFER_SLOT_WEIGHTS",
    "BUFFER_SLOT_EPILOGUE",
    "BUFFER_SLOT_PARAMS",
    "BUFFER_SLOT_ARENA",
    "BUFFER_SLOT_OUTPUT",
    "BUFFER_SLOT_COUNT",
    "BUFFER_SLOT_ARENA_DDR",
    "BUFFER_ROLES",
    "BUFFER_SPACE_IDS",
    "buffer_slot_space_id",
    "BUFFER_ALIGNMENT_BYTES",
    "COMPUTE_PAYLOAD_BYTES",
    "PARAMS_BLOCK_BYTES",
    "LayoutNormalizeError",
    "foldable_identity_reshape_layers",
    "layout_normalize_full",
    "NormalizedPlan",
    "NormalizedStep",
]
