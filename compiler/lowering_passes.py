#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compatibility surface for pre-lowering passes, HW predicates, and static arena planner.

Phase 4 owns canonical implementations in :mod:`litenpu.compiler.passes` modules,
:mod:`litenpu.compiler.lowering_context`, and :mod:`litenpu.compiler.capabilities` (the single
source for operator capability/feature predicates).  This module keeps the historical private
helper names as thin wrappers/re-exports so existing tests and compiler callers observe identical
behavior.  Predicate names delegate to ``capabilities.*`` / ``geometry.tensor_root_stride`` (no
recursive import); ``_linear_needs_pointwise`` remains re-exported from the WP2 weight-plan pass
module which itself delegates to ``capabilities.required_feature_for_op``.
"""

from litenpu.compiler.lowering_context import (
    ArenaAllocation,
    EntryPrepackSpec,
    as_name_tuple as _as_name_tuple,
)
from litenpu.compiler.passes.arena_plan import (
    classify_layer_hw_io as _classify_layer_hw_io,
    pack_liveness_pool as _pack_liveness_pool,
    plan_static_arena as _plan_static_arena,
)
from litenpu.compiler.passes.concat_slice import (
    build_alias_map as _build_alias_map,
    resolve_alias_root as _resolve_alias_root,
)
from litenpu.compiler.passes.entry_binding import (
    _FUSABLE_PRE_OPS,
    _SPATIAL_POOL_OPS,
    decompose_conv_transpose_layers as _decompose_conv_transpose_layers,
    fuse_post_lut_layers as _fuse_post_lut_layers,
)
from litenpu.compiler.passes.pad_elimination import (
    insert_spatial2d_entry_pad_if_needed as _insert_spatial2d_entry_pad_if_needed,
)
from litenpu.compiler.passes.transpose import (
    insert_transformer_entry_stride_pad_if_needed as _insert_transformer_entry_stride_pad_if_needed,
)
from litenpu.compiler.passes.weight_plan import (
    compute_pad64_roots as _compute_pad64_roots,
    compute_strided_roots as _compute_strided_roots,
    compute_tile_blocked_roots as _compute_tile_blocked_roots,
    linear_needs_pointwise as _linear_needs_pointwise,
)
# Canonical operator capability predicates live in `compiler.capabilities`; geometry stride query
# lives in `compiler.geometry`.  Re-export under the historical private lowering names.
from litenpu.compiler.capabilities import (
    bmm_can_hw as _bmm_can_hw,
    bmm_dims as _bmm_dims,
    conv_can_use_spatial_im2col as _conv_can_use_spatial_im2col,
    conv_or_gemm_needs_im2col as _conv_or_gemm_needs_im2col,
    gather_can_hw as _gather_can_hw,
    is_direct_hw_gemm_consumer as _is_direct_hw_gemm_consumer,
    norm_or_softmax_can_hw as _norm_or_softmax_can_hw,
    spatial_dw_or_pool_can_hw as _spatial_dw_or_pool_can_hw,
    tensor_root_stride as _tensor_root_stride,
    transpose_can_hw as _transpose_can_hw,
)


__all__ = [
    "ArenaAllocation",
    "EntryPrepackSpec",
    "_FUSABLE_PRE_OPS",
    "_SPATIAL_POOL_OPS",
    "_as_name_tuple",
    "_bmm_can_hw",
    "_bmm_dims",
    "_build_alias_map",
    "_classify_layer_hw_io",
    "_compute_pad64_roots",
    "_compute_strided_roots",
    "_compute_tile_blocked_roots",
    "_conv_can_use_spatial_im2col",
    "_conv_or_gemm_needs_im2col",
    "_decompose_conv_transpose_layers",
    "_fuse_post_lut_layers",
    "_gather_can_hw",
    "_insert_spatial2d_entry_pad_if_needed",
    "_insert_transformer_entry_stride_pad_if_needed",
    "_is_direct_hw_gemm_consumer",
    "_linear_needs_pointwise",
    "_norm_or_softmax_can_hw",
    "_pack_liveness_pool",
    "_plan_static_arena",
    "_resolve_alias_root",
    "_spatial_dw_or_pool_can_hw",
    "_tensor_root_stride",
    "_transpose_can_hw",
]
