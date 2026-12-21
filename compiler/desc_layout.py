#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical pure descriptor layout arithmetic shared by the v6 compiler.

Single source of truth for the pure ``LayerDesc`` dimension, row-stride,
anti-conflict padding, and output-span formulas shared by
``compiler.layout_normalize`` (canonical tensor/buffer sizing) and
``compiler.plan_emitter`` (64-byte HWTileDesc template emission).  The formulas
mirror the hardware runner/cmd-builder behavior bit for bit.

This module is pure and deterministic: constants and side-effect-free functions
only, no global state, no dynamic hooks/callbacks, and no side effects.  The
clean-room numpy oracle (``compiler.emulator``/``compiler.emulator_math``)
intentionally keeps its own independent implementation and must not import this
module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from litenpu.common import (
    LayerFlags,
    OpType,
    R0_PAD64_IN2,
    SOFTMAX_R0_CAUSAL_MASK,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    align_up,
    anti_conflict_row_stride,
)

DEFAULT_TILE_DIM = 16


def align_up_bytes(value: int, alignment: int) -> int:
    """Round byte ``value`` up to ``alignment`` (alignment <= 1 leaves it unchanged)."""
    a = int(alignment)
    if a <= 1:
        return int(value)
    return int(align_up(int(value), a))


def aux_u16(desc: Any) -> int:
    """Decode the little-endian 16-bit aux field (`reserved3` low, `reserved4` high)."""
    return (int(desc.reserved3) & 0xFF) | ((int(desc.reserved4) & 0xFF) << 8)


def anti_conflict_stride(row_bytes: int) -> int:
    """Apply PAD64 DDR anti-conflict padding to a physical row stride."""
    return int(anti_conflict_row_stride(int(row_bytes)))


def bmm_dims(desc: Any) -> tuple[int, int]:
    """Return effective ``(batch, m_per_batch)`` rows for a ``BATCHED_MATMUL`` descriptor."""
    aux_b = aux_u16(desc)
    batch = aux_b if aux_b > 0 else 1
    if batch > 1 and int(desc.in_h) == batch and int(desc.out_h) == batch:
        m_per = int(desc.in_w)
    else:
        m_per = int(desc.out_h) * int(desc.out_w)
    return int(batch), int(m_per)


@dataclass(frozen=True)
class TransposeDimsInfo:
    """Effective TRANSPOSE_2D dimensions plus strict-validation failure reason.

    ``batch``/``in_rows``/``out_rows`` match the defensive normalization view
    (invalid shapes fall back to the legacy ``(1, 1, 1)``/raw-dimension results).
    ``error`` is empty when the strict emitter validation accepts the descriptor,
    otherwise one of ``mat2d_bounds``, ``mat2d_shape``, ``swap_shape``,
    ``swap_batch``, or ``unsupported_subop``.
    """

    batch: int
    in_rows: int
    out_rows: int
    error: str = ""
    subop: int = 0

    @property
    def valid(self) -> bool:
        return not self.error


def transpose_dims_info(desc: Any) -> TransposeDimsInfo:
    """Compute TRANSPOSE_2D effective dimensions and strict validation status."""
    subop = int(desc.reserved0) & 0xFF
    if subop == int(TRANSPOSE_SUBOP_MAT2D):
        m_rows = int(desc.out_c)
        n_cols = int(desc.in_c)
        aux_b = aux_u16(desc)
        in_tot = int(desc.in_h) * int(desc.in_w)
        out_tot = int(desc.out_h) * int(desc.out_w)
        if m_rows <= 0 or n_cols <= 0:
            dims_batch, dims_in, dims_out = 1, m_rows, n_cols
        else:
            if aux_b > 1:
                dims_batch = aux_b
            elif (
                in_tot >= m_rows and out_tot >= n_cols
                and (in_tot % m_rows) == 0 and (out_tot % n_cols) == 0
                and (in_tot // m_rows) == (out_tot // n_cols)
            ):
                dims_batch = in_tot // m_rows
            else:
                dims_batch = 1
            dims_in, dims_out = m_rows, n_cols
        error = ""
        if m_rows == 0 or n_cols == 0:
            error = "mat2d_bounds"
        else:
            emit_batch = 1
            if aux_b > 1:
                emit_batch = aux_b
            elif (
                in_tot >= m_rows and out_tot >= n_cols
                and in_tot <= 0xFFFFFFFF and out_tot <= 0xFFFFFFFF
                and (in_tot % m_rows) == 0 and (out_tot % n_cols) == 0
                and (in_tot // m_rows) == (out_tot // n_cols)
            ):
                emit_batch = in_tot // m_rows
            if (
                (in_tot != m_rows and in_tot != emit_batch * m_rows)
                or (out_tot != n_cols and out_tot != emit_batch * n_cols)
            ):
                error = "mat2d_shape"
        return TransposeDimsInfo(int(dims_batch), int(dims_in), int(dims_out), error, subop)
    if subop == int(TRANSPOSE_SUBOP_SWAP_MID):
        ch = int(desc.in_c)
        d1 = int(desc.out_w)
        d2 = int(desc.in_w)
        aux_b = aux_u16(desc)
        prod = d1 * d2
        if ch == 0 or ch != int(desc.out_c) or d1 == 0 or d2 == 0:
            dims_batch, dims_in, dims_out = 1, 1, 1
        elif int(desc.in_h) == d1 and int(desc.out_h) == d2:
            dims_batch = aux_b if aux_b > 0 else 1
            dims_in, dims_out = prod, prod
        elif (
            (int(desc.in_h) % d1) == 0 and (int(desc.out_h) % d2) == 0
            and (int(desc.in_h) // d1) == (int(desc.out_h) // d2)
            and (int(desc.in_h) // d1) > 0
        ):
            dims_batch = int(desc.in_h) // d1
            dims_in, dims_out = prod, prod
        else:
            dims_batch, dims_in, dims_out = 1, 1, 1
        error = ""
        if ch == 0 or ch != int(desc.out_c) or d1 == 0 or d2 == 0 or prod > 0xFFFFFFFF:
            error = "swap_shape"
        elif int(desc.in_h) == d1 and int(desc.out_h) == d2:
            error = ""
        elif (
            (int(desc.in_h) % d1) == 0 and (int(desc.out_h) % d2) == 0
            and (int(desc.in_h) // d1) == (int(desc.out_h) // d2)
            and (int(desc.in_h) // d1) > 0
        ):
            error = ""
        else:
            error = "swap_batch"
        return TransposeDimsInfo(int(dims_batch), int(dims_in), int(dims_out), error, subop)
    return TransposeDimsInfo(1, 1, 1, "unsupported_subop", subop)


def transpose_dims(desc: Any) -> tuple[int, int, int]:
    """Return defensive effective ``(batch, in_rows, out_rows)`` for TRANSPOSE_2D."""
    info = transpose_dims_info(desc)
    return int(info.batch), int(info.in_rows), int(info.out_rows)


def norm_total_rows(desc: Any) -> int:
    """Return effective output rows for NORM_REDUCE descriptors (causal/batched aware)."""
    base_m = int(desc.out_h) * int(desc.out_w)
    is_causal = (
        int(desc.op_type) == int(OpType.SOFTMAX)
        and (int(desc.reserved0) & int(SOFTMAX_R0_CAUSAL_MASK)) != 0
    )
    aux_b = aux_u16(desc)
    batch = aux_b if (not is_causal and aux_b > 1 and int(desc.m_padded) != base_m) else 1
    return int(base_m * batch)


def total_out_rows(desc: Any) -> int:
    """Return total logical output rows for any descriptor op family."""
    op = int(desc.op_type)
    if op == int(OpType.BATCHED_MATMUL):
        batch, m_per = bmm_dims(desc)
        return int(batch * m_per)
    if op == int(OpType.TRANSPOSE_2D):
        batch, _in_rows, out_rows = transpose_dims(desc)
        return int(batch * out_rows)
    if op in (int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX)):
        return norm_total_rows(desc)
    return int(desc.out_h) * int(desc.out_w)


def dst_stride(desc: Any, cfg: Any) -> int:
    """Return physical destination row stride (STRIDED/PAD64_OUT aware), in elements."""
    tn = int(cfg.tile_n) if int(cfg.tile_n) > 0 else DEFAULT_TILE_DIM
    base = (
        align_up_bytes(int(desc.out_c), tn)
        if (int(desc.flags) & int(LayerFlags.STRIDED_OUT))
        else int(desc.out_c)
    )
    if int(desc.flags) & int(LayerFlags.PAD64_OUT):
        return anti_conflict_stride(base)
    return base


def src1_stride(desc: Any, cfg: Any) -> int:
    """Return physical primary-input row stride (STRIDED/PAD64_IN aware), in elements."""
    tn = int(cfg.tile_n) if int(cfg.tile_n) > 0 else DEFAULT_TILE_DIM
    base = (
        align_up_bytes(int(desc.in_c), tn)
        if (int(desc.flags) & int(LayerFlags.STRIDED_IN))
        else int(desc.in_c)
    )
    if int(desc.flags) & int(LayerFlags.PAD64_IN):
        return anti_conflict_stride(base)
    return base


def src2_stride(desc: Any, cfg: Any) -> int:
    """Return physical secondary-input row stride (STRIDED_IN2/PAD64_IN2 aware), in elements."""
    tn = int(cfg.tile_n) if int(cfg.tile_n) > 0 else DEFAULT_TILE_DIM
    if int(desc.op_type) == int(OpType.BATCHED_MATMUL):
        cols = (
            int(desc.in_c)
            if (int(desc.flags) & int(LayerFlags.TRANSPOSE_B))
            else int(desc.out_c)
        )
    else:
        cols = int(desc.in_c)
    base = (
        align_up_bytes(cols, tn)
        if (int(desc.reserved5) & int(SUBFLAG_STRIDED_IN2))
        else cols
    )
    has_p64 = int(desc.op_type) in (
        int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL), int(OpType.BATCHED_MATMUL)
    ) and ((int(desc.reserved0) & int(R0_PAD64_IN2)) != 0)
    return anti_conflict_stride(base) if has_p64 else base


def out_stride(desc: Any, cfg: Any) -> int:
    """Return hardware-written physical output row stride matching cmd_builder/runner."""
    tm = int(cfg.tile_m) if int(cfg.tile_m) > 0 else DEFAULT_TILE_DIM
    dma_bytes = int(cfg.dma_bus_width) // 8
    dst_str = dst_stride(desc, cfg)
    out_rows = total_out_rows(desc)
    flags = int(desc.flags)
    str_out = (flags & (
        int(LayerFlags.STRIDED_OUT)
        | int(LayerFlags.PAD64_OUT)
        | int(LayerFlags.TILE_BLOCKED_OUT)
    )) != 0
    op = int(desc.op_type)
    if op in (
        int(OpType.GEMM), int(OpType.CONV2D), int(OpType.BATCHED_MATMUL),
        int(OpType.DEPTHWISE_CONV2D), int(OpType.MAXPOOL2D), int(OpType.AVGPOOL2D),
        int(OpType.GLOBAL_AVGPOOL2D), int(OpType.GLOBAL_MAXPOOL2D),
    ):
        return dst_str if (flags & int(LayerFlags.PAD64_OUT)) else int(desc.n_padded)
    if op == int(OpType.TRANSPOSE_2D):
        if int(desc.reserved0) == int(TRANSPOSE_SUBOP_MAT2D):
            min_s = align_up_bytes(int(desc.out_c), tm)
            return (
                dst_str
                if (str_out and dst_str >= min_s and (dst_str % dma_bytes) == 0)
                else min_s
            )
        return dst_str
    if op in (
        int(OpType.LAYERNORM), int(OpType.RMSNORM), int(OpType.SOFTMAX), int(OpType.GATHER),
    ):
        ch_ref = int(desc.out_c) if op == int(OpType.GATHER) else int(desc.in_c)
        row_b = align_up_bytes(ch_ref, dma_bytes)
        if (
            (flags & (int(LayerFlags.STRIDED_OUT) | int(LayerFlags.PAD64_OUT))) == 0
            and int(desc.n_padded) >= row_b and (int(desc.n_padded) % dma_bytes) == 0
        ):
            return int(desc.n_padded)
        return dst_str if out_rows > 1 else row_b
    return dst_str


__all__ = [
    "DEFAULT_TILE_DIM",
    "TransposeDimsInfo",
    "align_up_bytes",
    "anti_conflict_stride",
    "aux_u16",
    "bmm_dims",
    "dst_stride",
    "norm_total_rows",
    "out_stride",
    "src1_stride",
    "src2_stride",
    "total_out_rows",
    "transpose_dims",
    "transpose_dims_info",
]
