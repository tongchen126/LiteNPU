#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Weight/layout planning pass: capability predicates, strided/PAD64/TB roots, and prepass plan."""

from __future__ import annotations

from dataclasses import replace

from litenpu.common import (
    TRANSPOSE_SUBOP_MAT2D,
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    align_up,
    needs_anti_conflict_pad64,
)
from litenpu.compiler.capabilities import (
    bmm_can_hw,
    bmm_dims,
    conv_can_use_spatial_im2col,
    conv_or_gemm_needs_im2col,
    gather_can_hw,
    is_direct_hw_gemm_consumer,
    linear_needs_pointwise,
    norm_or_softmax_can_hw,
    spatial_dw_or_pool_can_hw,
    tensor_root_stride,
)
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    as_name_tuple,
    make_pass_diagnostic,
)
from litenpu.compiler.passes.concat_slice import resolve_alias_root


# Root Layout Selection ----------------------------------------------------------------------------

def compute_strided_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
) -> set[str]:
    """Identify intermediate tensor roots eligible for A4 `STRIDED_OUT` (`align_up(C, tile_n)`).

    MF-07: `GLOBAL_*POOL2D` and single-row (`h*w == 1`, e.g. M=1 decode/SE/head) outputs are
    eligible when `align_up(C, tile_n) > C`: their padded row stride exposes aligned K tails to
    direct GEMM/1x1-Conv consumers and removes the legacy pad_2d/im2col prepass.
    """
    tn       = hw_config.tile_n
    io_roots = {
        resolve_alias_root(alias_parent, n)
        for n in (*as_name_tuple(input_name), *as_name_tuple(output_name))
    }

    producers_by_root: dict[str, list[LayerIR]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(resolve_alias_root(alias_parent, ly.output), []).append(ly)

    strided_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if rname in io_roots or rname in reshaped_roots:
            continue
        if len(prods) != 1:
            continue
        prod = prods[0]
        # ARGMAX is a CPU scalar reduction with non-8-bit/compact output; keep excluded.
        if prod.op_type == OpType.ARGMAX:
            continue
        if tensors[prod.output].dtype not in (DType.INT8, DType.UINT8):
            continue
        if (
            prod.op_type == OpType.TRANSPOSE_2D and
            prod.transpose_subop == TRANSPOSE_SUBOP_MAT2D and
            HWFeature.TRANSFORMER in hw_config.features and
            align_up(prod.out_c, tn) < align_up(prod.out_c, hw_config.tile_m)
        ):
            continue
        if prod.op_type == OpType.CONV2D and prod.group > 1:
            c_out_g = prod.out_c // prod.group
            if (c_out_g % tn) != 0:
                continue
        h, w, c = tensors[prod.output].shape_nhwc
        if align_up(c, tn) > c:
            strided_roots.add(rname)

    return strided_roots


def compute_tile_blocked_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
    enabled: bool = True,
) -> set[str]:
    """Identify intermediate tensor roots eligible for `[ceil(M/TM), ceil(K/TK), TM, TK]` 256B tile-blocking."""
    if not enabled or hw_config.tile_n != hw_config.tile_k:
        return set()

    io_roots = {
        resolve_alias_root(alias_parent, n)
        for n in (*as_name_tuple(input_name), *as_name_tuple(output_name))
    }
    has_lowbit = HWFeature.LOWBIT in hw_config.features
    has_pw     = HWFeature.POINTWISE in hw_config.features

    producers_by_root: dict[str, list[LayerIR]] = {}
    consumers_by_root: dict[str, list[tuple[LayerIR, int]]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(resolve_alias_root(alias_parent, ly.output), []).append(ly)
        for port_idx, inp in enumerate(ly.inputs):
            consumers_by_root.setdefault(resolve_alias_root(alias_parent, inp), []).append((ly, port_idx))

    tile_blocked_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if rname in io_roots or rname in reshaped_roots or len(prods) != 1:
            continue
        prod = prods[0]
        if prod.op_type not in (OpType.GEMM, OpType.CONV2D):
            continue
        if prod.w_dtype in (DType.INT4, DType.UINT4) and not has_lowbit:
            continue
        if linear_needs_pointwise(prod) and not has_pw:
            continue
        if max(1, int(prod.group)) != 1:
            continue
        h, w, _ = tensors[prod.output].shape_nhwc
        if (h * w) <= 1:
            continue
        cons_list = consumers_by_root.get(rname, [])
        if not cons_list:
            continue
        if all(port_idx == 0 and is_direct_hw_gemm_consumer(cons, hw_config) for cons, port_idx in cons_list):
            tile_blocked_roots.add(rname)

    return tile_blocked_roots


def compute_pad64_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
    strided_roots: set[str],
    tile_blocked_roots: set[str],
    enabled: bool = True,
) -> set[str]:
    """Identify intermediate tensor roots whose `$2^k$`/`512B` row stride gets `+64B` anti-conflict padding.

    MF-07: the avoidable `GLOBAL_*POOL` producer exclusion is removed; single-row outputs
    (`h*w == 1`) remain unpadded because no cross-row bank-conflict pattern exists for one row.
    """
    if not enabled:
        return set()

    tn       = hw_config.tile_n
    io_roots = {
        resolve_alias_root(alias_parent, n)
        for n in (*as_name_tuple(input_name), *as_name_tuple(output_name))
    }

    producers_by_root: dict[str, list[LayerIR]] = {}
    consumers_by_root: dict[str, list[LayerIR]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(resolve_alias_root(alias_parent, ly.output), []).append(ly)
        for inp in ly.inputs:
            consumers_by_root.setdefault(resolve_alias_root(alias_parent, inp), []).append(ly)

    pad64_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if (
            rname in io_roots or
            rname in reshaped_roots or
            rname in tile_blocked_roots or
            len(prods) != 1
        ):
            continue
        prod = prods[0]
        if prod.op_type in (OpType.ARGMAX, OpType.CONV_TRANSPOSE2D):
            continue
        if tensors[prod.output].dtype not in (DType.INT8, DType.UINT8):
            continue
        if (
            prod.op_type == OpType.TRANSPOSE_2D and
            prod.transpose_subop == TRANSPOSE_SUBOP_MAT2D and
            HWFeature.TRANSFORMER in hw_config.features and
            align_up(prod.out_c, tn) < align_up(prod.out_c, hw_config.tile_m)
        ):
            continue
        if prod.op_type == OpType.CONV2D and prod.group > 1:
            if ((prod.out_c // prod.group) % tn) != 0:
                continue

        cons_list = consumers_by_root.get(rname, [])
        if any(
            c.op_type in (OpType.PAD, OpType.RESIZE_NEAREST, OpType.CONV_TRANSPOSE2D) or
            (c.op_type == OpType.CONCAT and c.concat_axis != 2) or
            (c.op_type == OpType.SLICE and c.slice_starts[2] == 0 and c.out_c == c.in_c)
            for c in cons_list
        ):
            continue

        h, w, c = tensors[prod.output].shape_nhwc
        base_s  = align_up(c, tn) if (rname in strided_roots) else c
        if needs_anti_conflict_pad64(base_s):
            if (h * w) > 1:
                pad64_roots.add(rname)
            # Single-row outputs (GLOBAL_*POOL / M=1) have no row-to-row bank-conflict exposure.

    return pad64_roots


# Pass Entry Point ---------------------------------------------------------------------------------

def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Select strided/PAD64/tile-blocked roots and record the weight/im2col prepass plan."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"weight_plan expects LoweringIR, got {type(ir).__name__}.")

    layers       = list(ir.layers)
    tensors      = ir.tensor_copy()
    alias_parent = dict(ir.alias_parent)
    reshaped     = set(ir.reshaped_roots)

    strided_roots = compute_strided_roots(
        layers, tensors, ir.input_names, ir.output_names, ctx.hw_config,
        alias_parent, reshaped,
    )
    # Canonical entry prepack rows are addressable with `align_up(logical_C, tile_n)` stride by
    # non-padded-aware consumers; expose prepacked input roots as strided inputs.
    strided_roots |= set(ir.prepacked_input_roots)

    tile_blocked_roots = compute_tile_blocked_roots(
        layers, tensors, ir.input_names, ir.output_names, ctx.hw_config,
        alias_parent, reshaped, enabled=ctx.allow_tile_blocked,
    )
    pad64_roots = compute_pad64_roots(
        layers, tensors, ir.input_names, ir.output_names, ctx.hw_config,
        alias_parent, reshaped, strided_roots, tile_blocked_roots,
        enabled=ctx.allow_pad64,
    )

    spatial_im2col_layers = 0
    im2col_prepass_layers = 0
    for ly in layers:
        if ly.op_type not in (OpType.CONV2D, OpType.GEMM):
            continue
        r_in1 = resolve_alias_root(alias_parent, ly.inputs[0])
        in_str = r_in1 in strided_roots
        in_p64 = r_in1 in pad64_roots
        in_tb  = r_in1 in tile_blocked_roots
        use_sp = conv_can_use_spatial_im2col(ly, in_str, ctx.hw_config, in_p64, in_tb)
        if use_sp:
            spatial_im2col_layers += 1
        elif conv_or_gemm_needs_im2col(ly, in_str, ctx.hw_config, in_p64, in_tb):
            im2col_prepass_layers += 1

    new_ir = replace(
        ir,
        strided_roots      = frozenset(strided_roots),
        tile_blocked_roots = frozenset(tile_blocked_roots),
        pad64_roots        = frozenset(pad64_roots),
    )
    diag = make_pass_diagnostic(
        "weight_plan",
        input_layers   = ir.layers,
        output_layers  = ir.layers,
        input_tensors  = ir.tensors,
        output_tensors = ir.tensors,
        notes          = (
            f"strided_roots={len(strided_roots)}",
            f"tile_blocked_roots={len(tile_blocked_roots)}",
            f"pad64_roots={len(pad64_roots)}",
            f"spatial_im2col_layers={spatial_im2col_layers}",
            f"im2col_prepass_layers={im2col_prepass_layers}",
        ),
        metadata       = (
            ("prepacked_input_roots", str(len(ir.prepacked_input_roots))),
        ),
    )
    return new_ir, diag


run = apply


__all__ = [
    "apply",
    "bmm_can_hw",
    "bmm_dims",
    "compute_pad64_roots",
    "compute_strided_roots",
    "compute_tile_blocked_roots",
    "conv_can_use_spatial_im2col",
    "conv_or_gemm_needs_im2col",
    "gather_can_hw",
    "is_direct_hw_gemm_consumer",
    "linear_needs_pointwise",
    "norm_or_softmax_can_hw",
    "run",
    "spatial_dw_or_pool_can_hw",
    "tensor_root_stride",
]
