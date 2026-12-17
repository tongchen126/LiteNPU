#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Structured LiteNPU hardware capability and `HWFeature` requirement rules.

All feature bit values, preset masks, and runtime capability mappings are imported from
`litenpu.common` (`HWFeature`, `DType`, `OpType`) so the compiler does not maintain a second copy
of the RTL feature encoding.  This module is the canonical source for operator capability and
feature predicates plus deterministic compile-time validation helpers; geometry-only queries are
delegated to `compiler.geometry` (no runtime/compiler-plan imports or cycles).

Important scope notes (matching today's compiler/RTL):
  - `operator_supported(...)` reports direct TileEngine hardware acceleration capability for a
    feature mask; it is NOT "can the graph compile" (the C soft-core always offers CPU fallback for
    most operators, and W4 layers without `LOWBIT` currently compile to `HW_ACCELERATED=0`).
  - Direct descriptor HW acceleration does not exist for `CONV_TRANSPOSE2D`, `ARGMAX`,
    `RESIZE_BILINEAR`, `DEPTH_TO_SPACE`, `GROUPNORM`, `REDUCE_OP`, `WHERE_SELECT`, `PRELU`,
    `QUANTIZE_INPUT`, `DEQUANTIZE_OUTPUT`, `FLATTEN_RESHAPE`, or `NOP`; those entries are marked
    `hw_capable=False` rather than advertising absent RTL support.
  - `CONV_TRANSPOSE2D` layers may be decomposed by a graph pass into `CONV2D` + a CPU interleave
    layer before lowering; that pass behavior is not direct operator capability.
  - No module-level mutable state is used (only frozen dataclasses, tuples, and read-only
    `MappingProxyType` views).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    LOWBIT_GROUP_SIZES,
    OpType,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    align_up,
)
from litenpu.compiler.geometry import (
    GeometryRules,
    tensor_root_stride as _geometry_tensor_root_stride,
    validate_geometry,
    validate_group_size,
)

if TYPE_CHECKING:
    from litenpu.compiler.ir import LayerIR


# Feature Bit & Preset Tables ----------------------------------------------------------------------

Feature = HWFeature


@dataclass(frozen=True)
class FeatureBit:
    """Named atomic `HWFeature` capability bit."""
    name: str
    feature: HWFeature
    description: str = ""

    @property
    def mask(self) -> int:
        return int(self.feature)


@dataclass(frozen=True)
class FeaturePreset:
    """Named composite `HWFeature` preset (`CNN`, `SEQ_TF`, `VIT`, `FULL`, ...)."""
    name: str
    features: HWFeature
    description: str = ""

    @property
    def mask(self) -> int:
        return int(self.features)


FEATURE_BITS: tuple[FeatureBit, ...] = (
    FeatureBit("CORE_BASE",   HWFeature.CORE_BASE,   "Base TileEngine GEMM/CONV2D datapath (INT8, epilogue clamp)."),
    FeatureBit("POINTWISE",   HWFeature.POINTWISE,   "256B LUT, UINT8/asymmetric ZP, Elemwise Add/Mul, 2D DMA ops."),
    FeatureBit("SPATIAL2D",   HWFeature.SPATIAL2D,   "On-the-fly 2D im2col/dilated Conv, Depthwise Conv, Pooling."),
    FeatureBit("TRANSFORMER", HWFeature.TRANSFORMER, "Transpose, dynamic BatchedMatMul, LayerNorm/RMSNorm/Softmax."),
    FeatureBit("LOWBIT",      HWFeature.LOWBIT,      "W4A8 INT4/UINT4 online unpack and group-wise quantization."),
)

FEATURE_PRESETS: tuple[FeaturePreset, ...] = (
    FeaturePreset("CORE_BASE", HWFeature.CORE_BASE, "Base TileEngine only."),
    FeaturePreset("CNN",       HWFeature.CNN,       "Default CNN preset (POINTWISE | SPATIAL2D)."),
    FeaturePreset("SEQ_TF",    HWFeature.SEQ_TF,    "Sequence Transformer preset (POINTWISE | TRANSFORMER)."),
    FeaturePreset("VIT",       HWFeature.VIT,       "Vision/CNN + Transformer preset (POINTWISE | SPATIAL2D | TRANSFORMER)."),
    FeaturePreset("FULL",      HWFeature.FULL,      "All synthesized capability blocks including LOWBIT."),
)

FEATURE_BITS_BY_NAME = MappingProxyType({bit.name: bit for bit in FEATURE_BITS})
FEATURE_BIT_MASKS = MappingProxyType({bit.name: bit.feature for bit in FEATURE_BITS})
FEATURE_PRESETS_BY_NAME = MappingProxyType({p.name: p for p in FEATURE_PRESETS})
FEATURE_PRESETS_BY_MASK = MappingProxyType({p.mask: p for p in FEATURE_PRESETS})
FEATURE_PRESET_MASKS = MappingProxyType({p.name: p.features for p in FEATURE_PRESETS})


def feature_preset(name: str) -> HWFeature:
    """Look up a named `HWFeature` preset (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `FULL`)."""
    key = str(name).strip().upper()
    try:
        return FEATURE_PRESETS_BY_NAME[key].features
    except KeyError as exc:
        raise ValueError(
            f"Unknown HWFeature preset {name!r}; valid presets: {', '.join(FEATURE_PRESETS_BY_NAME)}."
        ) from exc


# Operator Capability Table ------------------------------------------------------------------------

class OperatorCategory(str, Enum):
    """High-level operator family used by capability/partitioning queries."""
    LINEAR      = "linear"
    SPATIAL     = "spatial"
    POINTWISE   = "pointwise"
    DMA         = "dma"
    TRANSFORMER = "transformer"
    METADATA    = "metadata"
    CPU_ONLY    = "cpu_only"


@dataclass(frozen=True)
class OperatorCapability:
    """Direct TileEngine acceleration contract for one `OpType`.

    `required_features` is the baseline feature mask that cannot be relaxed by modifiers.  Optional
    dtype/fusion modifiers (for example `UINT8` requiring `POINTWISE`, or `INT4`/`UINT4` weights
    requiring `LOWBIT`) are applied dynamically by `required_feature_for_op`.
    """
    op_type: OpType
    category: OperatorCategory
    hw_capable: bool
    required_features: HWFeature = HWFeature.CORE_BASE
    note: str = ""

    @property
    def op_name(self) -> str:
        return self.op_type.name

    @property
    def cpu_only(self) -> bool:
        return not self.hw_capable


def _cap(
    op_type: OpType,
    category: OperatorCategory,
    required_features: HWFeature = HWFeature.CORE_BASE,
    *,
    hw_capable: bool = True,
    note: str = "",
) -> OperatorCapability:
    return OperatorCapability(
        op_type=op_type,
        category=category,
        hw_capable=hw_capable,
        required_features=required_features,
        note=note,
    )


_OPERATOR_CAPABILITY_LIST: tuple[OperatorCapability, ...] = (
    _cap(OpType.NOP, OperatorCategory.METADATA, hw_capable=False, note="No-op marker; no hardware submission."),
    _cap(
        OpType.GEMM, OperatorCategory.LINEAR,
        note="Base INT8 GEMM; W4 weights require LOWBIT, UINT8/asymmetric-ZP/LUT require POINTWISE.",
    ),
    _cap(
        OpType.CONV2D, OperatorCategory.LINEAR,
        note="Base INT8 Conv2D (im2col can be CPU-materialized); SPATIAL2D enables on-the-fly im2col.",
    ),
    _cap(
        OpType.DEPTHWISE_CONV2D, OperatorCategory.SPATIAL, HWFeature.SPATIAL2D,
        note="Spatial2D depthwise Conv; UINT8/LUT/asymmetric weight ZP also need POINTWISE.",
    ),
    _cap(
        OpType.CONV_TRANSPOSE2D, OperatorCategory.LINEAR, hw_capable=False,
        note="No direct HW descriptor path; eligible layers decompose into CONV2D + CPU interleave.",
    ),
    _cap(
        OpType.BATCHED_MATMUL, OperatorCategory.TRANSFORMER, HWFeature.TRANSFORMER,
        note="Transformer BMM_DYN; UINT8 inputs/outputs or LUT also need POINTWISE.",
    ),
    _cap(OpType.QUANTIZE_INPUT, OperatorCategory.CPU_ONLY, hw_capable=False, note="Graph boundary quantization (CPU)."),
    _cap(OpType.DEQUANTIZE_OUTPUT, OperatorCategory.CPU_ONLY, hw_capable=False, note="Graph exit dequantization (CPU)."),
    _cap(
        OpType.MAXPOOL2D, OperatorCategory.SPATIAL, HWFeature.SPATIAL2D,
        note="Spatial2D max pooling; UINT8/LUT also need POINTWISE.",
    ),
    _cap(
        OpType.AVGPOOL2D, OperatorCategory.SPATIAL, HWFeature.SPATIAL2D,
        note="Spatial2D average pooling; UINT8/LUT also need POINTWISE.",
    ),
    _cap(
        OpType.GLOBAL_AVGPOOL2D, OperatorCategory.SPATIAL, HWFeature.SPATIAL2D,
        note="Spatial2D global average pooling; UINT8/LUT also need POINTWISE.",
    ),
    _cap(
        OpType.FLATTEN_RESHAPE, OperatorCategory.METADATA, hw_capable=False,
        note="Zero-copy arena alias or CPU memcpy; not a TileEngine HW_ACCELERATED descriptor.",
    ),
    _cap(OpType.ELEMWISE_ADD, OperatorCategory.POINTWISE, HWFeature.POINTWISE),
    _cap(OpType.ELEMWISE_MUL, OperatorCategory.POINTWISE, HWFeature.POINTWISE),
    _cap(OpType.ARGMAX, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
    _cap(
        OpType.SOFTMAX, OperatorCategory.TRANSFORMER, HWFeature.TRANSFORMER,
        note="NormReduceEngine row Softmax (incl. causal); UINT8 needs POINTWISE (fused LUT unsupported).",
    ),
    _cap(OpType.LUT_ACT, OperatorCategory.POINTWISE, HWFeature.POINTWISE),
    _cap(OpType.CONCAT, OperatorCategory.DMA, HWFeature.POINTWISE, note="DMA2DOpEngine 2D copy."),
    _cap(OpType.SLICE, OperatorCategory.DMA, HWFeature.POINTWISE, note="DMA2DOpEngine 2D copy."),
    _cap(OpType.RESIZE_NEAREST, OperatorCategory.DMA, HWFeature.POINTWISE, note="DMA2DOpEngine nearest-neighbor resize."),
    _cap(OpType.PAD, OperatorCategory.DMA, HWFeature.POINTWISE, note="DMA2DOpEngine constant fill + 2D copy (no channel pad)."),
    _cap(
        OpType.TRANSPOSE_2D, OperatorCategory.TRANSFORMER, HWFeature.TRANSFORMER,
        note="MAT2D requires TRANSFORMER; SWAP_MID requires POINTWISE; UINT8 also needs POINTWISE.",
    ),
    _cap(
        OpType.LAYERNORM, OperatorCategory.TRANSFORMER, HWFeature.TRANSFORMER,
        note="NormReduceEngine LayerNorm; UINT8 needs POINTWISE (fused LUT unsupported).",
    ),
    _cap(
        OpType.RMSNORM, OperatorCategory.TRANSFORMER, HWFeature.TRANSFORMER,
        note="NormReduceEngine RMSNorm; UINT8 needs POINTWISE (fused LUT unsupported).",
    ),
    _cap(OpType.GATHER, OperatorCategory.DMA, HWFeature.POINTWISE, note="DMA2DOpEngine GATHER_ROWS."),
    _cap(
        OpType.GLOBAL_MAXPOOL2D, OperatorCategory.SPATIAL, HWFeature.SPATIAL2D,
        note="Spatial2D global max pooling; UINT8/LUT also need POINTWISE.",
    ),
    _cap(OpType.RESIZE_BILINEAR, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
    _cap(OpType.DEPTH_TO_SPACE, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
    _cap(OpType.GROUPNORM, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
    _cap(OpType.REDUCE_OP, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
    _cap(OpType.WHERE_SELECT, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
    _cap(OpType.PRELU, OperatorCategory.CPU_ONLY, hw_capable=False, note="CPU fallback only."),
)

OPERATOR_CAPABILITIES = MappingProxyType({cap.op_type: cap for cap in _OPERATOR_CAPABILITY_LIST})
OPERATOR_REQUIREMENTS = MappingProxyType({
    op: (cap.required_features if cap.hw_capable else None)
    for op, cap in OPERATOR_CAPABILITIES.items()
})


# Fusion Category Requirements ---------------------------------------------------------------------

class FusionCategory(str, Enum):
    """Fused/accelerated operator category requiring one or more `HWFeature` bits."""
    FUSED_LUT           = "fused_lut"
    SPATIAL_IM2COL      = "spatial_im2col"
    LOWBIT_W4           = "lowbit_w4"
    GROUP_QUANT         = "group_quant"
    BMM_DYN             = "bmm_dyn"
    NORM_REDUCE         = "norm_reduce"
    TRANSPOSE_2D        = "transpose_2d"
    TRANSPOSE_SWAP_MID  = "transpose_swap_mid"
    DMA_2D_OP           = "dma_2d_op"
    POINTWISE_ELEMWISE  = "pointwise_elemwise"
    ASYM_WEIGHT_ZP      = "asym_weight_zp"


@dataclass(frozen=True)
class FusionRequirement:
    """Documented feature requirement for one fusion category."""
    category: FusionCategory
    required_features: HWFeature
    description: str = ""


_FUSION_REQUIREMENT_BY_CATEGORY = MappingProxyType({
    FusionCategory.FUSED_LUT: FusionRequirement(
        FusionCategory.FUSED_LUT, HWFeature.POINTWISE,
        "Fused 256B post-epilogue LUT (`LayerFlags.FUSED_LUT`) requires POINTWISE.",
    ),
    FusionCategory.SPATIAL_IM2COL: FusionRequirement(
        FusionCategory.SPATIAL_IM2COL, HWFeature.SPATIAL2D,
        "On-the-fly 2D spatial im2col requires SPATIAL2D.",
    ),
    FusionCategory.LOWBIT_W4: FusionRequirement(
        FusionCategory.LOWBIT_W4, HWFeature.LOWBIT,
        "W4A8 INT4/UINT4 weight unpacking requires LOWBIT.",
    ),
    FusionCategory.GROUP_QUANT: FusionRequirement(
        FusionCategory.GROUP_QUANT, HWFeature.LOWBIT,
        "Group-wise W4A8 quantization (`LayerFlags.GROUP_QUANT`) requires LOWBIT.",
    ),
    FusionCategory.BMM_DYN: FusionRequirement(
        FusionCategory.BMM_DYN, HWFeature.TRANSFORMER,
        "Dynamic activation x activation BMM requires TRANSFORMER.",
    ),
    FusionCategory.NORM_REDUCE: FusionRequirement(
        FusionCategory.NORM_REDUCE, HWFeature.TRANSFORMER,
        "LayerNorm/RMSNorm/Row-Softmax require TRANSFORMER.",
    ),
    FusionCategory.TRANSPOSE_2D: FusionRequirement(
        FusionCategory.TRANSPOSE_2D, HWFeature.TRANSFORMER,
        "Matrix transpose MAT2D requires TRANSFORMER.",
    ),
    FusionCategory.TRANSPOSE_SWAP_MID: FusionRequirement(
        FusionCategory.TRANSPOSE_SWAP_MID, HWFeature.POINTWISE,
        "4D middle-axis swap transpose requires POINTWISE.",
    ),
    FusionCategory.DMA_2D_OP: FusionRequirement(
        FusionCategory.DMA_2D_OP, HWFeature.POINTWISE,
        "Concat/Slice/Pad/ResizeNearest/Gather DMA 2D ops require POINTWISE.",
    ),
    FusionCategory.POINTWISE_ELEMWISE: FusionRequirement(
        FusionCategory.POINTWISE_ELEMWISE, HWFeature.POINTWISE,
        "Elemwise Add/Mul and standalone LUT_ACT require POINTWISE.",
    ),
    FusionCategory.ASYM_WEIGHT_ZP: FusionRequirement(
        FusionCategory.ASYM_WEIGHT_ZP, HWFeature.POINTWISE,
        "Asymmetric weight zero-point on non-W4 linear layers requires POINTWISE; W4 uses LOWBIT.",
    ),
})

FUSION_REQUIREMENTS = MappingProxyType({
    cat.value: req.required_features for cat, req in _FUSION_REQUIREMENT_BY_CATEGORY.items()
})
FUSION_SPECS = tuple(_FUSION_REQUIREMENT_BY_CATEGORY.values())


# Parsing / Coercion Helpers -----------------------------------------------------------------------

def parse_features(expr: HWFeature | int | str) -> HWFeature:
    """Parse/normalize a `HWFeature` value using `common.HWFeature.parse`."""
    return HWFeature.parse(expr)


def format_features(mask: HWFeature | int) -> str:
    """Format a feature mask using `common.HWFeature.format_expr`."""
    return HWFeature.format_expr(mask)


def _coerce_features(value: HWFeature | int | str | HardwareConfig) -> HWFeature:
    if isinstance(value, HardwareConfig):
        return value.features
    if isinstance(value, HWFeature):
        return value
    if isinstance(value, bool):
        raise ValueError(f"Unsupported HWFeature value {value!r}.")
    return HWFeature.parse(value)


def _coerce_op_type(value: OpType | int | str) -> OpType:
    if isinstance(value, OpType):
        return value
    if isinstance(value, bool):
        raise ValueError(f"Unsupported OpType value {value!r}.")
    if isinstance(value, int):
        try:
            return OpType(value)
        except ValueError as exc:
            raise ValueError(f"Unsupported OpType code {value!r}.") from exc
    if isinstance(value, str):
        key = value.strip()
        try:
            return OpType[key.upper()]
        except KeyError:
            try:
                return OpType(int(key, 0))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Unsupported OpType name {value!r}.") from exc
    raise TypeError(f"Unsupported OpType type {type(value).__name__}: {value!r}")


def _coerce_dtype(value: DType | int | str | None) -> DType | None:
    if value is None:
        return None
    if isinstance(value, DType):
        return value
    if isinstance(value, bool):
        raise ValueError(f"Unsupported DType value {value!r}.")
    if isinstance(value, int):
        try:
            return DType(value)
        except ValueError as exc:
            raise ValueError(f"Unsupported DType code {value!r}.") from exc
    if isinstance(value, str):
        key = value.strip()
        try:
            return DType[key.upper()]
        except KeyError:
            try:
                return DType(int(key, 0))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Unsupported DType name {value!r}.") from exc
    raise TypeError(f"Unsupported DType type {type(value).__name__}: {value!r}")


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    """Require a strict Python integer (rejecting bool/float/other non-int types)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    val = int(value)
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} ({val}) must be >= {minimum}.")
    return val


def is_w4_dtype(dtype: DType | int | str | None) -> bool:
    """Return True when `dtype` is `INT4` or `UINT4` (W4A8 packed weights)."""
    dt = _coerce_dtype(dtype)
    return dt in (DType.INT4, DType.UINT4)


# Feature Predicate Helpers ------------------------------------------------------------------------

def missing_features(
    required: HWFeature | int | str,
    available: HWFeature | int | str | HardwareConfig,
) -> HWFeature:
    """Return the subset of `required` capability bits absent from `available`."""
    req = HWFeature.parse(required)
    avail = _coerce_features(available)
    return HWFeature(int(req) & ~int(avail) & int(HWFeature.FULL))


def has_feature(
    feature_mask: HWFeature | int | str | HardwareConfig,
    feature: HWFeature | int | str,
) -> bool:
    """Return True when all bits of `feature` are present in `feature_mask`."""
    mask = _coerce_features(feature_mask)
    need = HWFeature.parse(feature)
    return int(missing_features(need, mask)) == 0


feature_enabled = has_feature


def validate_hw_features(
    features: HWFeature | int | str | HardwareConfig | None = None,
    required: HWFeature | int | str = HWFeature.CORE_BASE,
    *,
    hw_config: HardwareConfig | None = None,
) -> HWFeature:
    """Validate a feature mask/expression (or `HardwareConfig`) and required subset.

    Accepts an expression (`"CNN"`, `"POINTWISE+SPATIAL2D"`), integer mask, `HWFeature`, or
    `HardwareConfig`.  Raises `ValueError` for unknown/out-of-range feature bits or when any
    `required` bits are missing.  Returns the normalized `HWFeature` mask.
    """
    if features is None and hw_config is not None:
        features = hw_config
    if features is None:
        raise TypeError("validate_hw_features requires a feature mask/expression or HardwareConfig.")
    if isinstance(features, HardwareConfig):
        features.validate()
        mask = features.features
    else:
        mask = HWFeature.parse(features)
    req = HWFeature.parse(required)
    missing = missing_features(req, mask)
    if missing:
        raise ValueError(
            f"Target HWFeature {HWFeature.format_expr(mask)!r} is missing required "
            f"{HWFeature.format_expr(missing)!r} (required {HWFeature.format_expr(req)!r})."
        )
    return mask


def validate_required_features(
    required: HWFeature | int | str,
    available: HWFeature | int | str | HardwareConfig,
    *,
    context: str | None = None,
) -> HWFeature:
    """Validate that `available` satisfies `required` (raises `ValueError` with missing bits)."""
    req = HWFeature.parse(required)
    avail = _coerce_features(available)
    missing = missing_features(req, avail)
    if missing:
        prefix = f"{context}: " if context else ""
        raise ValueError(
            f"{prefix}requires HWFeature {HWFeature.format_expr(missing)!r} "
            f"(required {HWFeature.format_expr(req)!r}, available {HWFeature.format_expr(avail)!r})."
        )
    return avail


def feature_bit_names(mask: HWFeature | int | str | HardwareConfig) -> tuple[str, ...]:
    """Return canonical atomic feature names present in `mask` (excluding `CORE_BASE`)."""
    m = _coerce_features(mask)
    return tuple(bit.name for bit in FEATURE_BITS if bit.mask and (int(m) & bit.mask) == bit.mask)


def core_base_only(feature_mask: HWFeature | int | str | HardwareConfig) -> bool:
    """Return True when no optional `HWFeature` extension bits are enabled."""
    return int(_coerce_features(feature_mask)) == int(HWFeature.CORE_BASE)


is_core_base_only = core_base_only


def w4_hw_supported(feature_mask: HWFeature | int | str | HardwareConfig) -> bool:
    """Return True when `LOWBIT` is synthesized for W4A8 hardware acceleration."""
    return has_feature(feature_mask, HWFeature.LOWBIT)


lowbit_hw_supported = w4_hw_supported


def w4_hw_available(hw_config: HardwareConfig | HWFeature | int | str) -> bool:
    """Return True when W4A8 hardware execution is usable (`LOWBIT` + even `tile_k`)."""
    if isinstance(hw_config, HardwareConfig):
        features = hw_config.features
        tile_k = _require_int("tile_k", hw_config.tile_k, minimum=1)
    else:
        features = _coerce_features(hw_config)
        tile_k = 0
    return w4_hw_supported(features) and (tile_k % 2 == 0 if tile_k else True)


def w4_fallback_reason(
    feature_mask: HWFeature | int | str | HardwareConfig,
    hw_config: HardwareConfig | None = None,
) -> str | None:
    """Return a stable reason code when W4A8 cannot use hardware, else None.

    Matches current compiler/driver behavior: missing `LOWBIT` makes W4 layers compile as CPU
    fallback (`HW_ACCELERATED=0`); an odd `tile_k` is rejected by the RTL/HAL W4 check when LOWBIT
    is present.
    """
    features = _coerce_features(feature_mask)
    tile_k = _require_int("tile_k", hw_config.tile_k, minimum=1) if hw_config is not None else 0
    if not w4_hw_supported(features):
        return "missing_hw_feature:LOWBIT"
    if tile_k and (tile_k % 2) != 0:
        return "lowbit_requires_even_tile_k"
    return None


def supported_dtypes_for_features(
    feature_mask: HWFeature | int | str | HardwareConfig,
) -> tuple[DType, ...]:
    """Return `HardwareConfig.supported_dtypes` derived by `common` for `feature_mask`."""
    mask = _coerce_features(feature_mask)
    return HardwareConfig(features=mask).supported_dtypes


def dtype_supported(
    dtype: DType | int | str,
    feature_mask: HWFeature | int | str | HardwareConfig,
) -> bool:
    """Return True when `dtype` is executable under `feature_mask` (HW/CPU supported set)."""
    dt = _coerce_dtype(dtype)
    return dt in supported_dtypes_for_features(feature_mask)


# Operator / Fusion Requirement Queries -----------------------------------------------------------

def operator_capability(op_type: OpType | int | str) -> OperatorCapability:
    """Return the `OperatorCapability` entry for `op_type` (raises `ValueError` if unknown)."""
    op = _coerce_op_type(op_type)
    try:
        return OPERATOR_CAPABILITIES[op]
    except KeyError as exc:
        raise ValueError(f"Unsupported OpType {op!r}.") from exc


def required_feature_for_op(
    op_type: OpType | int | str,
    *,
    layer: "LayerIR | None" = None,
    w_dtype: DType | int | str | None = None,
    in_dtype: DType | int | str | None = None,
    in2_dtype: DType | int | str | None = None,
    out_dtype: DType | int | str | None = None,
    pre_lut_dtype: DType | int | str | None = None,
    fused_lut: bool = False,
    asym_w_zp: bool = False,
    transpose_subop: int | None = None,
    group_size: int | None = 0,
    group_quant: bool | None = None,
    spatial_im2col: bool = False,
) -> HWFeature | None:
    """Return the `HWFeature` mask required to accelerate `op_type` in the Tile Engine.

    Returns `None` when the operator has no direct Tile Engine hardware execution path
    (`CONV_TRANSPOSE2D`, `ARGMAX`, bilinear resize, GroupNorm, WhereSelect/PReLU, metadata ops, ...).

    Modifier rules mirror `lowering.py` / `lowering_passes.py` / `emulator.py`:
      - `INT4`/`UINT4` weights or `GROUP_QUANT` add `LOWBIT` (LINEAR `GEMM`/`CONV2D` only);
      - `GROUP_QUANT` requires W4 (`INT4`/`UINT4`) weights when `w_dtype` is supplied;
      - any `UINT8` input/weight/output/pre-LUT dtype, `fused_lut`, or non-W4 asymmetric weight
        zero-point adds `POINTWISE` (asymmetric ZP applies to LINEAR/DEPTHWISE layers);
      - `TRANSPOSE_2D` selects `TRANSFORMER` for `MAT2D` and `POINTWISE` for `SWAP_MID`;
      - `spatial_im2col=True` on `CONV2D` additionally requires `SPATIAL2D`;
      - combinations rejected by lowering predicates return `None`: fused LUT on `TRANSPOSE_2D`
        and `LAYERNORM`/`RMSNORM`/`SOFTMAX`, `spatial_im2col` on non-`CONV2D`, W4/group-quant on
        non-LINEAR operators.
    """
    if layer is not None:
        return required_features_for_layer(layer)
    op = _coerce_op_type(op_type)
    cap = OPERATOR_CAPABILITIES.get(op)
    if cap is None or not cap.hw_capable:
        return None

    req = cap.required_features
    w_dt = _coerce_dtype(w_dtype)
    in_dt = _coerce_dtype(in_dtype)
    in2_dt = _coerce_dtype(in2_dtype)
    out_dt = _coerce_dtype(out_dtype)
    pre_dt = _coerce_dtype(pre_lut_dtype)

    if group_size is not None:
        gs = _require_int("group_size", group_size, minimum=0)
        if gs > 0 and gs not in LOWBIT_GROUP_SIZES:
            raise ValueError(f"group_size ({gs}) must be in {LOWBIT_GROUP_SIZES}.")
        grp_enabled = bool(group_quant) or gs > 0
    else:
        grp_enabled = bool(group_quant)
    subop = None if transpose_subop is None else _require_int("transpose_subop", transpose_subop)

    # Lowering predicates reject fused LUT on NormReduceEngine ops and transpose unconditionally.
    if fused_lut and op in (OpType.TRANSPOSE_2D, OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
        return None
    if spatial_im2col and op != OpType.CONV2D:
        return None

    if op == OpType.TRANSPOSE_2D:
        subop = int(TRANSPOSE_SUBOP_MAT2D) if subop is None else subop
        if subop == int(TRANSPOSE_SUBOP_MAT2D):
            req = HWFeature.TRANSFORMER
        elif subop == int(TRANSPOSE_SUBOP_SWAP_MID):
            req = HWFeature.POINTWISE
        else:
            raise ValueError(f"Unsupported TRANSPOSE_2D sub-operation code {subop}.")

    if op == OpType.CONV2D and spatial_im2col:
        req |= HWFeature.SPATIAL2D

    w4_weights = w_dt in (DType.INT4, DType.UINT4)
    # Only LINEAR GEMM/CONV2D lowering consumes W4 weights / GROUP_QUANT.
    if (w4_weights or grp_enabled) and op not in (OpType.GEMM, OpType.CONV2D):
        return None
    if grp_enabled:
        if w_dt is not None and not w4_weights:
            raise ValueError(
                f"GROUP_QUANT requires INT4/UINT4 weights, got {w_dt.name}."
            )
        req |= HWFeature.LOWBIT
    elif w4_weights:
        req |= HWFeature.LOWBIT
    # Any UINT8 surface requires the POINTWISE datapath/table block.
    if any(dt == DType.UINT8 for dt in (w_dt, in_dt, in2_dt, out_dt, pre_dt)):
        req |= HWFeature.POINTWISE
    if fused_lut:
        req |= HWFeature.POINTWISE
    if asym_w_zp and not w4_weights and op in (OpType.GEMM, OpType.CONV2D, OpType.DEPTHWISE_CONV2D):
        req |= HWFeature.POINTWISE
    return req


def required_features_for_layer(layer: "LayerIR") -> HWFeature | None:
    """Return the minimal direct-HW feature mask for a `LayerIR`-like object, else None."""
    op = _coerce_op_type(getattr(layer, "op_type"))
    w_dtype = getattr(layer, "w_dtype", None)
    pre_lut_dtype = getattr(layer, "pre_lut_dtype", None) if getattr(layer, "fused_lut", False) else None
    group_size = getattr(layer, "group_size", 0)
    if group_size is None:
        group_size = 0
    asym = getattr(layer, "asym_w_zp", None)
    if asym is None:
        asym = getattr(layer, "asym_weight_zp", False)
    req = required_feature_for_op(
        op,
        w_dtype=w_dtype,
        in_dtype=getattr(layer, "in_dtype", None),
        in2_dtype=getattr(layer, "in2_dtype", None),
        out_dtype=getattr(layer, "out_dtype", None),
        pre_lut_dtype=pre_lut_dtype,
        fused_lut=bool(getattr(layer, "fused_lut", False)),
        asym_w_zp=bool(asym),
        transpose_subop=getattr(layer, "transpose_subop", None),
        group_size=group_size,
    )
    if req is not None and op in (OpType.GEMM, OpType.CONV2D):
        # Reference the existing lowering predicate so conditional POINTWISE behavior cannot diverge.
        if linear_needs_pointwise(layer):
            req |= HWFeature.POINTWISE
    return req


def operator_supported(
    op_type: OpType | int | str,
    feature_mask: HWFeature | int | str | HardwareConfig | None = None,
    *,
    features: HWFeature | int | str | HardwareConfig | None = None,
    **op_kwargs: Any,
) -> bool:
    """Return True when `op_type` has direct Tile Engine HW support under `feature_mask`.

    `features` is accepted as a keyword alias for `feature_mask`.  Optional `op_kwargs` are
    forwarded to `required_feature_for_op` (e.g. `w_dtype=DType.INT4`, `fused_lut=True`).
    """
    if feature_mask is None and features is not None:
        feature_mask = features
    if feature_mask is None:
        raise TypeError("operator_supported requires a feature mask/expression/HardwareConfig.")
    mask = _coerce_features(feature_mask)
    cap = OPERATOR_CAPABILITIES.get(_coerce_op_type(op_type))
    if cap is None or not cap.hw_capable:
        return False
    req = required_feature_for_op(op_type, **op_kwargs)
    if req is None:
        return False
    return int(missing_features(req, mask)) == 0


def validate_operator_features(
    op_type: OpType | int | str,
    feature_mask: HWFeature | int | str | HardwareConfig,
    **op_kwargs: Any,
) -> HWFeature:
    """Validate that `op_type` can be HW-accelerated under `feature_mask`; raise `CapabilityError`.

    `CapabilityError` subclasses `ValueError` and carries a structured `code`/`reason_code`
    (`UNSUPPORTED_OP`, `UNSUPPORTED_DTYPE`, or `HW_CAPS_MISMATCH`) plus deterministic details.
    """
    op = _coerce_op_type(op_type)
    mask = _coerce_features(feature_mask)
    cap = OPERATOR_CAPABILITIES.get(op)
    if cap is None or not cap.hw_capable:
        raise CapabilityError(
            f"Operator {op.name} has no direct TileEngine hardware acceleration path.",
            code=ERROR_CODE_UNSUPPORTED_OP,
            details={"op_type": op.name, "constraint": "cpu_only_op"},
        )
    try:
        req = required_feature_for_op(op, **op_kwargs)
    except ValueError as exc:
        msg = str(exc)
        code = ERROR_CODE_UNSUPPORTED_DTYPE if ("INT4/UINT4" in msg or "group_size" in msg or "dtype" in msg.lower()) else ERROR_CODE_HW_CAPS_MISMATCH
        raise CapabilityError(msg, code=code, details={"op_type": op.name}) from exc
    if req is None:
        raise CapabilityError(
            f"Operator {op.name} is not supported with the supplied modifiers on hardware.",
            code=ERROR_CODE_UNSUPPORTED_OP,
            details={"op_type": op.name, "constraint": "unsupported_modifier_combination"},
        )
    missing = missing_features(req, mask)
    if missing:
        raise CapabilityError(
            f"Operator {op.name} requires HWFeature {HWFeature.format_expr(missing)!r} "
            f"(required {HWFeature.format_expr(req)!r}, available {HWFeature.format_expr(mask)!r}).",
            code=ERROR_CODE_HW_CAPS_MISMATCH,
            details={
                "op_type": op.name,
                "required_features": int(req),
                "missing_features": int(missing),
                "available_features": int(mask),
                "constraint": "missing_hw_feature",
            },
        )
    # Reject unsupported dtype arguments for the validated feature mask.
    supported = tuple(supported_dtypes_for_features(mask))
    for key in ("w_dtype", "in_dtype", "in2_dtype", "out_dtype", "pre_lut_dtype"):
        raw_dt = op_kwargs.get(key)
        if raw_dt is None:
            continue
        try:
            dt = _coerce_dtype(raw_dt)
        except (TypeError, ValueError) as exc:
            raise CapabilityError(str(exc), code=ERROR_CODE_UNSUPPORTED_DTYPE, details={"op_type": op.name}) from exc
        if dt is not None and dt not in supported:
            raise CapabilityError(
                f"Operator {op.name} {key}={dt.name} is not in target supported_dtypes "
                f"{tuple(d.name for d in supported)}.",
                code=ERROR_CODE_UNSUPPORTED_DTYPE,
                details={"op_type": op.name, "dtype": dt.name, "constraint": "dtype_not_supported"},
            )
    return mask


def required_feature_for_fusion(
    category: FusionCategory | str,
) -> HWFeature:
    """Return the `HWFeature` requirement for a fusion category (string or enum)."""
    if isinstance(category, FusionCategory):
        key = category.value
    else:
        key = str(category).strip().lower()
        if key.startswith("fusioncategory."):
            key = key.split(".", 1)[1]
    if key not in FUSION_REQUIREMENTS:
        valid = ", ".join(sorted(FUSION_REQUIREMENTS))
        raise ValueError(f"Unknown fusion category {category!r}; expected one of: {valid}.")
    return FUSION_REQUIREMENTS[key]


def required_feature_for_layer_flag(flag: LayerFlags | int) -> HWFeature:
    """Return the combined `HWFeature` requirement for `LayerFlags` bits."""
    if isinstance(flag, bool) or not isinstance(flag, (LayerFlags, int)):
        raise ValueError(f"Unsupported LayerFlags value {flag!r}.")
    try:
        flags = LayerFlags(int(flag))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported LayerFlags value {flag!r}.") from exc
    req = HWFeature.CORE_BASE
    if LayerFlags.FUSED_LUT in flags:
        req |= HWFeature.POINTWISE
    if LayerFlags.SPATIAL_IM2COL in flags:
        req |= HWFeature.SPATIAL2D
    if LayerFlags.GROUP_QUANT in flags:
        req |= HWFeature.LOWBIT
    if LayerFlags.ASYM_WEIGHT_ZP in flags:
        # Non-W4 linear layers require POINTWISE; W4 weight ZP is handled by LOWBIT.
        req |= HWFeature.POINTWISE
    return req


# Canonical Hardware Capability Predicates --------------------------------------------------------

def linear_needs_pointwise(layer: "LayerIR") -> bool:
    """Return True when a GEMM/CONV2D layer requires `HWFeature.POINTWISE`.

    Canonical implementation of the historical lowering predicate.  It routes through
    `required_feature_for_op` first so conditional modifier rules stay single-sourced, with a
    deterministic fallback expression for manual/test layer objects.
    """
    try:
        req = required_feature_for_op(
            layer.op_type,
            w_dtype=layer.w_dtype,
            in_dtype=layer.in_dtype,
            out_dtype=layer.out_dtype,
            pre_lut_dtype=(
                layer.pre_lut_dtype
                if (layer.fused_lut and layer.pre_lut_dtype is not None)
                else None
            ),
            fused_lut=bool(layer.fused_lut),
            asym_w_zp=bool(layer.asym_w_zp),
            group_size=0,
        )
        if req is not None:
            return bool(int(req) & int(HWFeature.POINTWISE))
    except (TypeError, ValueError):
        pass

    is_w4  = layer.w_dtype in (DType.INT4, DType.UINT4)
    pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
    return (
        layer.in_dtype == DType.UINT8 or
        layer.w_dtype == DType.UINT8 or
        pre_dt == DType.UINT8 or
        layer.fused_lut or
        ((not is_w4) and layer.asym_w_zp != 0)
    )


# Partitioning Policy & ONNX Node Capability Rules ------------------------------------------------

class FallbackPolicy(str, Enum):
    """Partition fallback policy accepted by ORT/ET adapters (`auto` aliases `auto_cpu`)."""
    DISABLED  = "disabled"
    AUTO_CPU  = "auto_cpu"
    FORCE_CPU = "force_cpu"


FALLBACK_POLICY_CODES = MappingProxyType({
    "auto_cpu":  0,
    "auto":      0,
    "disabled":  1,
    "force_cpu": 2,
})

FALLBACK_POLICY_NAMES = MappingProxyType({
    "auto_cpu":  "auto_cpu",
    "auto":      "auto_cpu",
    "disabled":  "disabled",
    "force_cpu": "force_cpu",
})


def normalize_fallback_policy(policy: str | FallbackPolicy) -> str:
    """Normalize a partition fallback policy (`auto` -> `auto_cpu`) or raise `ValueError`."""
    key = policy.value if isinstance(policy, FallbackPolicy) else str(policy).strip().lower()
    if key not in FALLBACK_POLICY_NAMES:
        raise ValueError(
            f"Unsupported fallback_policy={policy!r}; "
            "expected 'disabled', 'auto_cpu', or 'force_cpu'."
        )
    return FALLBACK_POLICY_NAMES[key]


def fallback_policy_code(policy: str | FallbackPolicy) -> int:
    """Return the deterministic numeric policy code embedded in ETLT delegate headers."""
    return FALLBACK_POLICY_CODES[normalize_fallback_policy(policy)]


def allow_cpu_fallback(policy: str | FallbackPolicy) -> bool:
    """Return True when `policy` permits compiler CPU-fallback layers in partitioned clusters."""
    return normalize_fallback_policy(policy) != FallbackPolicy.DISABLED.value


def requires_pure_hw_policy(policy: str | FallbackPolicy) -> bool:
    """Return True when `policy` requires offloaded partitions to be 100% HW-accelerated."""
    return not allow_cpu_fallback(policy)


class OnnxOpKind(str, Enum):
    """Framework-neutral ONNX operator capability class used by partitioners."""
    BOUNDARY          = "boundary"
    LINEAR            = "linear"
    LOWBIT_LINEAR     = "lowbit_linear"
    SPATIAL           = "spatial"
    TRANSFORMER       = "transformer"
    POINTWISE         = "pointwise"
    FUSABLE_ACTIVATION = "fusable_activation"
    FUSABLE_BIAS_ADD  = "fusable_bias_add"
    BATCHNORM         = "batchnorm"
    CPU_FALLBACK      = "cpu_fallback"


@dataclass(frozen=True)
class OnnxOpCapability:
    """Single-source ONNX operator capability/constraint descriptor.

    `required_features` is the baseline direct-HW feature requirement without CORE_BASE fusion.
    `core_base_fusable` marks `Relu`/`Clip` epilogue and `Add` bias fusion candidates whose
    concrete CORE_BASE fusion eligibility is decided by `core_base_can_fuse_op` using graph-local
    `OnnxFusionContext` facts.  `allowed_modes`/`hw_modes` carry attribute-constraint metadata
    (Resize/Pad mode) and `layout`/`shape_constraint`/`axis_constraint` document the canonical
    compiler layout/shape/axis contract used by `onnx_op_partition_decision`/`onnx_axis_supported`.
    """
    op_name: str
    kind: OnnxOpKind
    required_features: HWFeature | None
    hw_capable: bool
    compiler_supported: bool = True
    boundary_passthrough: bool = False
    core_base_fusable: bool = False
    layout: str = "NHWC"
    shape_constraint: str = ""
    axis_constraint: str = ""
    allowed_modes: tuple[str, ...] = ()
    hw_modes: tuple[str, ...] = ()
    notes: str = ""


def _onnx_cap(
    op_name: str,
    kind: OnnxOpKind,
    required_features: HWFeature | None,
    *,
    hw_capable: bool = True,
    boundary_passthrough: bool = False,
    core_base_fusable: bool = False,
    layout: str = "NHWC",
    shape_constraint: str = "",
    axis_constraint: str = "",
    allowed_modes: tuple[str, ...] = (),
    hw_modes: tuple[str, ...] = (),
    notes: str = "",
) -> OnnxOpCapability:
    return OnnxOpCapability(
        op_name=op_name,
        kind=kind,
        required_features=required_features,
        hw_capable=hw_capable,
        boundary_passthrough=boundary_passthrough,
        core_base_fusable=core_base_fusable,
        layout=layout,
        shape_constraint=shape_constraint,
        axis_constraint=axis_constraint,
        allowed_modes=allowed_modes,
        hw_modes=hw_modes,
        notes=notes,
    )


_ONNX_NONLINEAR_OPS: tuple[str, ...] = (
    "Sigmoid", "Tanh", "Erf", "LeakyRelu", "Elu", "Selu", "Celu", "HardSigmoid",
    "HardSwish", "Gelu", "Softplus", "Mish", "Silu", "Swish", "Neg", "Abs", "Exp", "Log",
    "Sqrt", "Reciprocal", "Cos", "Sin", "Floor", "Ceil", "Sign",
)

_ONNX_BOUNDARY_OP_NAMES: tuple[str, ...] = (
    "Identity", "Dropout", "Cast", "Flatten", "Reshape", "Squeeze", "Unsqueeze",
    "QuantizeLinear", "DequantizeLinear",
)

_ONNX_LINEAR_OP_NAMES: tuple[str, ...] = (
    "Conv", "QLinearConv", "Gemm", "MatMul", "QLinearMatMul",
)

_ONNX_SPATIAL_POOL_OP_NAMES: tuple[str, ...] = (
    "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
    "QLinearAveragePool", "QLinearGlobalAveragePool",
)

_ONNX_TRANSFORMER_OP_NAMES: tuple[str, ...] = (
    "LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization", "Softmax", "Transpose",
)

_ONNX_POINTWISE_OP_NAMES: tuple[str, ...] = (
    "Mul", "Sub", "Div", "QLinearAdd", "QLinearMul", "QLinearSigmoid", "QLinearLeakyRelu",
    "Concat", "QLinearConcat", "Slice", "Pad", "Resize", "Upsample", "Gather",
    *_ONNX_NONLINEAR_OPS,
)

_ONNX_CPU_FALLBACK_OP_NAMES: tuple[str, ...] = (
    "ConvTranspose", "QLinearConvTranspose", "GroupNormalization", "InstanceNormalization",
    "ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "Pow", "Where", "PRelu",
    "DepthToSpace", "SpaceToDepth", "Split", "Expand", "Tile",
)


_ONNX_OP_CAPABILITY_LIST: tuple[OnnxOpCapability, ...] = (
    *[
        _onnx_cap(
            op, OnnxOpKind.BOUNDARY, None, hw_capable=False, boundary_passthrough=True,
            layout="passthrough", notes="Zero-cost layout/quant boundary op (metadata/alias).",
        )
        for op in _ONNX_BOUNDARY_OP_NAMES
    ],
    *[
        _onnx_cap(
            op, OnnxOpKind.LINEAR, HWFeature.CORE_BASE, layout="NHWC_canonical",
            shape_constraint="2d_or_4d_conv_gemm",
            notes="Base CORE_BASE GEMM/Conv2D; UINT8/W4 modifiers require POINTWISE/LOWBIT.",
        )
        for op in _ONNX_LINEAR_OP_NAMES
    ],
    _onnx_cap(
        "MatMulNBits", OnnxOpKind.LOWBIT_LINEAR, HWFeature.LOWBIT, layout="NHWC_canonical",
        shape_constraint="ops_params_group_quant", notes="W4A8 MatMulNBits requires LOWBIT.",
    ),
    *[
        _onnx_cap(
            op, OnnxOpKind.SPATIAL, HWFeature.SPATIAL2D, layout="NHWC_canonical",
            shape_constraint="ceil_mode_0;avg_dilations_1",
            notes="Spatial2D pooling requires SPATIAL2D (ceil_mode=0; AveragePool dilations=1).",
        )
        for op in _ONNX_SPATIAL_POOL_OP_NAMES
    ],
    *[
        _onnx_cap(
            op, OnnxOpKind.TRANSFORMER, HWFeature.TRANSFORMER,
            layout="row_major_2d_or_batched",
            axis_constraint="last_axis" if op != "Transpose" else "",
            shape_constraint="last_axis" if op in (
                "LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization", "Softmax"
            ) else "2d_or_4d_swap",
            notes="Transformer/NormReduce/Transpose HW path requires TRANSFORMER.",
        )
        for op in _ONNX_TRANSFORMER_OP_NAMES
    ],
    *[
        _onnx_cap(
            op, OnnxOpKind.POINTWISE, HWFeature.POINTWISE, layout="NHWC_canonical",
            shape_constraint=(
                "integer_scale_1_15" if op in ("Resize", "Upsample") else
                ("constant_no_channel_pad" if op == "Pad" else
                 ("nhwc_axis" if op in ("Concat", "Slice", "Gather") else ""))
            ),
            axis_constraint="nhwc_axis" if op == "Concat" else "",
            allowed_modes=("nearest", "linear", "bilinear") if op in ("Resize", "Upsample") else (
                ("constant", "edge", "reflect") if op == "Pad" else ()
            ),
            hw_modes=("nearest",) if op in ("Resize", "Upsample") else (
                ("constant",) if op == "Pad" else ()
            ),
            notes="Pointwise/DMA2D op requires POINTWISE (and valid mode/axis constraints).",
        )
        for op in _ONNX_POINTWISE_OP_NAMES
    ],
    _onnx_cap(
        "Relu", OnnxOpKind.FUSABLE_ACTIVATION, HWFeature.POINTWISE, core_base_fusable=True,
        shape_constraint="epilogue_activation", notes=(
            "Fuses into preceding Conv/Gemm/MatMul/MatMulNBits epilogue on CORE_BASE; "
            "standalone lowers to LUT_ACT and requires POINTWISE."
        ),
    ),
    _onnx_cap(
        "Clip", OnnxOpKind.FUSABLE_ACTIVATION, HWFeature.POINTWISE, core_base_fusable=True,
        shape_constraint="epilogue_activation", notes=(
            "Fuses into preceding Conv/Gemm/MatMul/MatMulNBits epilogue on CORE_BASE; "
            "standalone lowers to LUT_ACT and requires POINTWISE."
        ),
    ),
    _onnx_cap(
        "Add", OnnxOpKind.FUSABLE_BIAS_ADD, HWFeature.POINTWISE, core_base_fusable=True,
        shape_constraint="elementwise_or_matmul_channel_bias", notes=(
            "Constant channel-affine bias Add after MatMul/MatMulNBits fuses into GEMM on "
            "CORE_BASE; standalone lowers to ELEMWISE_ADD/LUT_ACT and requires POINTWISE."
        ),
    ),
    _onnx_cap(
        "BatchNormalization", OnnxOpKind.BATCHNORM, HWFeature.POINTWISE,
        shape_constraint="scalar_or_per_channel_affine", notes=(
            "Folds into per-channel ELEMWISE_MUL+ADD or LUT_ACT; requires POINTWISE."
        ),
    ),
    _onnx_cap(
        "ArgMax", OnnxOpKind.CPU_FALLBACK, None, hw_capable=False, layout="NHWC_canonical",
        axis_constraint="channel_axis",
        notes="Compiler CPU-fallback layer; only channel axis (NCHW axis=1, else last) is supported.",
    ),
    *[
        _onnx_cap(
            op, OnnxOpKind.CPU_FALLBACK, None, hw_capable=False, layout="NHWC_canonical",
            notes="Compiler CPU-fallback layer (no direct HW descriptor path).",
        )
        for op in _ONNX_CPU_FALLBACK_OP_NAMES
    ],
)

ONNX_OP_CAPABILITIES = MappingProxyType({
    cap.op_name: cap for cap in _ONNX_OP_CAPABILITY_LIST
})
ONNX_BOUNDARY_OPS = frozenset(
    cap.op_name for cap in _ONNX_OP_CAPABILITY_LIST if cap.boundary_passthrough
)
ONNX_CPU_ONLY_OPS = frozenset(
    cap.op_name for cap in _ONNX_OP_CAPABILITY_LIST if cap.kind is OnnxOpKind.CPU_FALLBACK
)
ONNX_SPATIAL_POOL_OPS = frozenset(
    cap.op_name for cap in _ONNX_OP_CAPABILITY_LIST if cap.kind is OnnxOpKind.SPATIAL
)
ONNX_TRANSFORMER_OPS = frozenset(
    cap.op_name for cap in _ONNX_OP_CAPABILITY_LIST if cap.kind is OnnxOpKind.TRANSFORMER
)
ONNX_POINTWISE_DMA_OPS = frozenset(
    cap.op_name for cap in _ONNX_OP_CAPABILITY_LIST
    if cap.kind in (
        OnnxOpKind.POINTWISE, OnnxOpKind.FUSABLE_ACTIVATION, OnnxOpKind.FUSABLE_BIAS_ADD,
    )
)
BOUNDARY_PASS_LAYER_OPS = frozenset({
    int(OpType.NOP),
    int(OpType.FLATTEN_RESHAPE),
    int(OpType.QUANTIZE_INPUT),
    int(OpType.DEQUANTIZE_OUTPUT),
})

_W4_DTYPE_CAPABLE_ONNX_OPS = frozenset({"Conv", "Gemm", "MatMul", "MatMulNBits"})
_CORE_BASE_EPILOGUE_PRODUCERS = frozenset({"Conv", "Gemm", "MatMul", "MatMulNBits", "Add"})
_CORE_BASE_BIAS_PRODUCERS = frozenset({"MatMul", "MatMulNBits"})


def onnx_op_capability(op_name: str) -> OnnxOpCapability:
    """Return the ONNX capability descriptor for `op_name` (raises `ValueError` if unknown)."""
    key = str(op_name)
    cap = ONNX_OP_CAPABILITIES.get(key)
    if cap is None:
        raise ValueError(
            f"Unsupported ONNX operator {op_name!r} (not in compiler frontend dispatch)."
        )
    return cap


def onnx_op_required_features(op_name: str) -> HWFeature | None:
    """Return baseline direct-HW `HWFeature` requirement for `op_name` (None if no HW path)."""
    cap = ONNX_OP_CAPABILITIES.get(str(op_name))
    if cap is None or not cap.hw_capable:
        return None
    return cap.required_features


def _hw_config_supported_dtypes(
    hw_config: HardwareConfig | HWFeature | int | str | None,
) -> tuple[DType, ...]:
    if hw_config is None:
        return HardwareConfig().supported_dtypes
    if isinstance(hw_config, HardwareConfig):
        return tuple(hw_config.supported_dtypes)
    return supported_dtypes_for_features(hw_config)


def onnx_op_supported_dtypes(
    op_name: str,
    hw_config: HardwareConfig | HWFeature | int | str | None = None,
) -> tuple[DType, ...]:
    """Return target-supported dtypes valid for `op_name` (W4 weights only on linear ops)."""
    cap = ONNX_OP_CAPABILITIES.get(str(op_name))
    if cap is None:
        return ()
    base = _hw_config_supported_dtypes(hw_config)
    if cap.op_name in _W4_DTYPE_CAPABLE_ONNX_OPS:
        return tuple(base)
    return tuple(dt for dt in base if dt not in (DType.INT4, DType.UINT4))


def onnx_op_dtype_supported(
    op_name: str,
    dtype: DType | int | str,
    hw_config: HardwareConfig | HWFeature | int | str | None = None,
) -> bool:
    """Return True when `dtype` is supported for `op_name` under the target dtypes."""
    dt = _coerce_dtype(dtype)
    if dt is None:
        return False
    return dt in onnx_op_supported_dtypes(op_name, hw_config)


def onnx_axis_supported(
    op_name: str,
    axis: int,
    *,
    rank: int,
    is_nchw: bool = False,
) -> bool:
    """Validate an ONNX axis against the compiler's canonical layout/axis constraints."""
    cap = ONNX_OP_CAPABILITIES.get(str(op_name))
    if cap is None:
        return False
    r = _require_int("rank", rank, minimum=1)
    ax = _require_int("axis", axis)
    if ax < -r or ax >= r:
        raise ValueError(f"axis ({ax}) out of range for rank {r}.")
    norm = ax + r if ax < 0 else ax
    rule = cap.axis_constraint
    if rule == "last_axis":
        if cap.op_name == "Softmax" and is_nchw and r == 4:
            return norm in (1, 3)
        return norm == r - 1
    if rule == "channel_axis":
        expected = 1 if is_nchw else r - 1
        return norm == expected
    if rule == "nhwc_axis":
        if is_nchw:
            if r == 4:
                return norm in (1, 2, 3)
            if r == 3:
                return norm in (1, 2)
            return False
        if r == 4:
            return norm in (1, 2, 3)
        if r == 3:
            return norm in (0, 1, 2)
        if r == 2:
            return norm in (0, 1)
        return False
    return True


@dataclass(frozen=True)
class OnnxFusionContext:
    """Graph-local adjacency facts for CORE_BASE epilogue/bias fusion predicates.

    Adapters populate these flags from their graph representation (ONNX producer/consumer map
    or FX users/producers) so CORE_BASE fusion decisions match compiler lowering consumption.
    """
    producer_op_name: str = ""
    producer_core_base_compute: bool = False
    producer_single_consumer: bool = False
    producer_is_graph_output: bool = False
    trailing_qdq: bool = False
    other_input_is_constant: bool = False
    other_input_channel_affine: bool = False


def core_base_fusion_kind(
    op_name: str,
    *,
    fusion_context: OnnxFusionContext | None = None,
) -> str:
    """Return the CORE_BASE fusion kind for `op_name` (`epilogue_activation`/`bias_add`/"")."""
    op = str(op_name)
    ctx = fusion_context
    if ctx is None:
        return ""
    if op in ("Relu", "Clip"):
        if (
            ctx.producer_core_base_compute and
            ctx.producer_op_name in _CORE_BASE_EPILOGUE_PRODUCERS and
            ctx.producer_single_consumer and
            not ctx.producer_is_graph_output and
            ctx.trailing_qdq
        ):
            return "epilogue_activation"
        return ""
    if op == "Add":
        if (
            ctx.producer_core_base_compute and
            ctx.producer_op_name in _CORE_BASE_BIAS_PRODUCERS and
            ctx.producer_single_consumer and
            not ctx.producer_is_graph_output and
            ctx.other_input_is_constant and
            ctx.other_input_channel_affine
        ):
            return "bias_add"
        return ""
    return ""


def core_base_can_fuse_op(
    op_name: str,
    *,
    fusion_context: OnnxFusionContext | None = None,
) -> bool:
    """Return True when `op_name` can fuse into a CORE_BASE producer (no POINTWISE needed)."""
    return bool(core_base_fusion_kind(op_name, fusion_context=fusion_context))


def _coerce_onnx_op_name(node_or_op: Any) -> str:
    if isinstance(node_or_op, str):
        return node_or_op
    if isinstance(node_or_op, Mapping):
        if "op_type" in node_or_op:
            return str(node_or_op["op_type"])
        if "op_name" in node_or_op:
            return str(node_or_op["op_name"])
        raise TypeError("ONNX node mapping must contain 'op_type'.")
    op = getattr(node_or_op, "op_type", None)
    if op is None:
        raise TypeError(
            f"Expected ONNX node or operator name, got {type(node_or_op).__name__}."
        )
    return str(op)


def _onnx_node_attrs(
    node_or_op: Any,
    attrs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if attrs is not None:
        return {str(k): v for k, v in attrs.items()}
    if isinstance(node_or_op, str) or node_or_op is None:
        return {}
    if isinstance(node_or_op, Mapping):
        raw = node_or_op.get("attrs", node_or_op.get("attribute", {}))
        return {str(k): v for k, v in raw.items()} if isinstance(raw, Mapping) else {}
    out: dict[str, Any] = {}
    raw_attrs = getattr(node_or_op, "attribute", None)
    if not raw_attrs:
        return out
    for attr in raw_attrs:
        name = getattr(attr, "name", None)
        if not name:
            continue
        name = str(name)
        atype = getattr(attr, "type", None)
        # ONNX AttributeProto type codes: 1=FLOAT, 2=INT, 3=STRING, 6=FLOATS, 7=INTS, 8=STRINGS.
        if atype == 3 or (atype is None and hasattr(attr, "s")):
            raw_s = getattr(attr, "s", b"")
            out[name] = (
                raw_s.decode("utf-8", errors="replace")
                if isinstance(raw_s, (bytes, bytearray))
                else str(raw_s)
            )
        elif atype == 2:
            out[name] = int(getattr(attr, "i", 0))
        elif atype == 7:
            out[name] = tuple(int(v) for v in getattr(attr, "ints", ()))
        elif atype == 1:
            out[name] = float(getattr(attr, "f", 0.0))
        elif atype == 6:
            out[name] = tuple(float(v) for v in getattr(attr, "floats", ()))
        elif atype == 8:
            out[name] = tuple(
                v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)
                for v in getattr(attr, "strings", ())
            )
        else:
            if hasattr(attr, "i"):
                out[name] = int(attr.i)
            elif hasattr(attr, "ints") and len(attr.ints):
                out[name] = tuple(int(v) for v in attr.ints)
            elif hasattr(attr, "s"):
                raw_s = getattr(attr, "s", b"")
                out[name] = raw_s.decode("utf-8", errors="replace") if isinstance(
                    raw_s, (bytes, bytearray)
                ) else str(raw_s)
    return out


def _onnx_attr_mode(attrs: Mapping[str, Any], default: str) -> str:
    val = attrs.get("mode", default)
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8", errors="replace")
    return str(val).strip().lower() if val is not None else default


def _onnx_attr_int_safe(attrs: Mapping[str, Any], name: str, default: int) -> int | None:
    if name not in attrs or attrs.get(name) is None:
        return default
    val = attrs.get(name)
    if isinstance(val, bool):
        return int(val)
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _onnx_attr_violation(
    cap: OnnxOpCapability,
    attrs: Mapping[str, Any],
) -> tuple[str, str] | None:
    op = cap.op_name
    if op in ("Resize", "Upsample"):
        mode = _onnx_attr_mode(attrs, "nearest")
        if mode not in cap.allowed_modes:
            return ("resize_mode", mode)
    elif op == "Pad":
        mode = _onnx_attr_mode(attrs, "constant")
        if mode not in cap.allowed_modes:
            return ("pad_mode", mode)
    elif op in ("MaxPool", "AveragePool", "QLinearAveragePool"):
        ceil_mode = _onnx_attr_int_safe(attrs, "ceil_mode", 0)
        if ceil_mode is None or ceil_mode != 0:
            return ("pool_ceil_mode", str(attrs.get("ceil_mode")))
        if op in ("AveragePool", "QLinearAveragePool"):
            dil = attrs.get("dilations")
            if dil is not None:
                if isinstance(dil, (list, tuple)):
                    try:
                        vals = tuple(int(v) for v in dil)
                    except (TypeError, ValueError):
                        return ("avgpool_dilations", str(dil))
                else:
                    try:
                        vals = (int(dil),)
                    except (TypeError, ValueError):
                        return ("avgpool_dilations", str(dil))
                if vals not in ((1,), (1, 1)):
                    return ("avgpool_dilations", str(vals))
    elif op in (
        "Softmax", "LayerNormalization", "SimplifiedLayerNormalization", "RMSNormalization",
        "ArgMax", "Concat",
    ):
        axis = attrs.get("axis")
        rank = attrs.get("rank")
        if axis is not None and rank is not None:
            try:
                ok = onnx_axis_supported(
                    op,
                    int(axis),
                    rank=int(rank),
                    is_nchw=bool(attrs.get("is_nchw", False)),
                )
            except (TypeError, ValueError):
                ok = False
            if not ok:
                return (f"{op.lower()}_axis", str(axis))
    return None


def _onnx_attr_cpu_fallback(cap: OnnxOpCapability, attrs: Mapping[str, Any]) -> tuple[str, str] | None:
    if cap.op_name in ("Resize", "Upsample"):
        mode = _onnx_attr_mode(attrs, "nearest")
        if mode not in cap.hw_modes:
            return ("resize_mode", mode)
    elif cap.op_name == "Pad":
        mode = _onnx_attr_mode(attrs, "constant")
        if mode not in cap.hw_modes:
            return ("pad_mode", mode)
    return None


@dataclass(frozen=True)
class OnnxNodeDecision:
    """Deterministic partition-policy decision for one ONNX node/operator."""
    op_name: str
    policy: str
    eligible: bool
    hw_capable: bool
    reason_code: str
    required_features: HWFeature | None = None
    missing_features: HWFeature = HWFeature(0)
    constraint: str = ""
    detail: str = ""
    boundary_passthrough: bool = False
    fused_core_base: bool = False
    compiler_supported: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": str(self.op_name),
            "policy": str(self.policy),
            "eligible": bool(self.eligible),
            "hw_capable": bool(self.hw_capable),
            "reason_code": str(self.reason_code),
            "required_features": (
                None if self.required_features is None else int(self.required_features)
            ),
            "missing_features": int(self.missing_features),
            "constraint": str(self.constraint),
            "detail": str(self.detail),
            "boundary_passthrough": bool(self.boundary_passthrough),
            "fused_core_base": bool(self.fused_core_base),
            "compiler_supported": bool(self.compiler_supported),
        }


def _resolve_target_features(
    hw_config: HardwareConfig | HWFeature | int | str | None,
) -> HWFeature:
    if hw_config is None:
        return HardwareConfig().features
    return _coerce_features(hw_config)


def onnx_op_partition_decision(
    op_name: str,
    hw_config: HardwareConfig | HWFeature | int | str | None = None,
    fallback_policy: str | FallbackPolicy = "disabled",
    *,
    attrs: Mapping[str, Any] | None = None,
    fusion_context: OnnxFusionContext | None = None,
) -> OnnxNodeDecision:
    """Return the deterministic capability/policy decision for one ONNX operator."""
    pol = normalize_fallback_policy(fallback_policy)
    op = str(op_name)
    attr_map = {str(k): v for k, v in (attrs or {}).items()}
    cap = ONNX_OP_CAPABILITIES.get(op)
    if cap is None:
        return OnnxNodeDecision(
            op_name=op,
            policy=pol,
            eligible=False,
            hw_capable=False,
            reason_code="unsupported_op",
            constraint="op_not_in_frontend_dispatch",
            detail=op,
            compiler_supported=False,
        )

    violation = _onnx_attr_violation(cap, attr_map)
    if violation is not None:
        return OnnxNodeDecision(
            op_name=op,
            policy=pol,
            eligible=False,
            hw_capable=False,
            reason_code="unsupported_attr",
            constraint=violation[0],
            detail=violation[1],
        )

    features = _resolve_target_features(hw_config)
    cpu_attr = _onnx_attr_cpu_fallback(cap, attr_map) if cap.hw_capable else None
    fused = False
    required: HWFeature | None = None
    missing = HWFeature(0)
    hw_ok = False
    constraint = ""
    detail = ""

    if cap.boundary_passthrough or not cap.hw_capable:
        hw_ok = False
    elif cpu_attr is not None:
        hw_ok = False
    else:
        fused = bool(
            cap.core_base_fusable and
            core_base_can_fuse_op(op, fusion_context=fusion_context)
        )
        required = HWFeature.CORE_BASE if fused else (cap.required_features or HWFeature.CORE_BASE)
        missing = missing_features(required, features)
        hw_ok = int(missing) == 0

    if pol == FallbackPolicy.DISABLED.value:
        if cap.boundary_passthrough:
            eligible = True
            reason_code = "eligible_boundary"
        elif not cap.hw_capable:
            eligible = False
            reason_code = "cpu_only_op"
            constraint = "cpu_fallback"
            detail = op
        elif cpu_attr is not None:
            eligible = False
            reason_code = "cpu_fallback_required"
            constraint = cpu_attr[0]
            detail = cpu_attr[1]
        elif hw_ok:
            eligible = True
            reason_code = "eligible_core_base_fusion" if fused else "eligible_hw"
        else:
            eligible = False
            if cap.core_base_fusable and int(missing & HWFeature.POINTWISE):
                reason_code = "requires_pointwise_or_fusion"
                constraint = "core_base_fusion"
                detail = op
            else:
                reason_code = "missing_hw_feature"
                constraint = "hw_feature"
                detail = format_features(missing)
    elif pol == FallbackPolicy.AUTO_CPU.value:
        eligible = True
        if cap.boundary_passthrough:
            reason_code = "eligible_boundary"
        elif hw_ok:
            reason_code = "eligible_core_base_fusion" if fused else "eligible_hw"
        else:
            reason_code = "eligible_auto_cpu"
    else:
        eligible = True
        reason_code = "eligible_boundary" if cap.boundary_passthrough else "eligible_force_cpu"

    if cpu_attr is not None and constraint == "":
        constraint, detail = cpu_attr[0], cpu_attr[1]
    elif (
        cap.hw_capable and not cap.boundary_passthrough and
        not hw_ok and int(missing) != 0 and constraint == ""
    ):
        constraint, detail = "hw_feature", format_features(missing)

    return OnnxNodeDecision(
        op_name=op,
        policy=pol,
        eligible=eligible,
        hw_capable=bool(hw_ok),
        reason_code=reason_code,
        required_features=required,
        missing_features=missing,
        constraint=constraint,
        detail=detail,
        boundary_passthrough=cap.boundary_passthrough,
        fused_core_base=fused,
        compiler_supported=cap.compiler_supported,
    )


def onnx_node_partition_decision(
    node_or_op: Any,
    hw_config: HardwareConfig | HWFeature | int | str | None = None,
    fallback_policy: str | FallbackPolicy = "disabled",
    *,
    attrs: Mapping[str, Any] | None = None,
    fusion_context: OnnxFusionContext | None = None,
) -> OnnxNodeDecision:
    """Return the deterministic capability/policy decision for an ONNX node or op name."""
    op_name = _coerce_onnx_op_name(node_or_op)
    node_attrs = _onnx_node_attrs(node_or_op, attrs)
    return onnx_op_partition_decision(
        op_name,
        hw_config=hw_config,
        fallback_policy=fallback_policy,
        attrs=node_attrs,
        fusion_context=fusion_context,
    )


def onnx_node_hw_capable(
    node_or_op: Any,
    hw_config: HardwareConfig | HWFeature | int | str | None = None,
    *,
    attrs: Mapping[str, Any] | None = None,
    fusion_context: OnnxFusionContext | None = None,
) -> bool:
    """Return True when `node_or_op` has a direct HW-accelerated path under the target features."""
    return bool(onnx_node_partition_decision(
        node_or_op,
        hw_config=hw_config,
        fallback_policy="disabled",
        attrs=attrs,
        fusion_context=fusion_context,
    ).hw_capable)


def tensor_root_stride(cols: int, tile_n: int, is_strided: bool, is_pad64: bool = False) -> int:
    """Compute physical row byte stride via `compiler.geometry.tensor_root_stride`."""
    return int(_geometry_tensor_root_stride(cols, tile_n, is_strided, is_pad64))


def is_direct_hw_gemm_consumer(layer: "LayerIR", hw_config: HardwareConfig) -> bool:
    """Return True when `layer` reads `inputs[0]` directly as a 2D `[M, K]` matrix on `TileEngine`."""
    if layer.op_type not in (OpType.GEMM, OpType.CONV2D):
        return False
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    if linear_needs_pointwise(layer) and HWFeature.POINTWISE not in hw_config.features:
        return False
    if max(1, int(layer.group)) != 1:
        return False
    if layer.op_type == OpType.CONV2D:
        return (
            layer.kernel_shape == (1, 1) and
            layer.strides == (1, 1) and
            layer.pads == (0, 0, 0, 0) and
            layer.dilations == (1, 1)
        )
    return True


def conv_can_use_spatial_im2col(
    layer: "LayerIR",
    src_is_strided: bool,
    hw_config: HardwareConfig,
    src_is_pad64: bool = False,
    src_is_tile_blocked: bool = False,
) -> bool:
    """Return True when a spatial `CONV2D` can execute via hardware `spatial_im2col` (0 scratch)."""
    if src_is_tile_blocked:
        return False
    if layer.op_type != OpType.CONV2D or HWFeature.SPATIAL2D not in hw_config.features:
        return False
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    kh, kw       = layer.kernel_shape
    sh, sw       = layer.strides
    dh, dw       = layer.dilations
    pt, pl, _, _ = layer.pads
    if (kh, kw) == (1, 1) and (sh, sw) == (1, 1) and layer.pads == (0, 0, 0, 0) and (dh, dw) == (1, 1):
        return False
    if not (1 <= kh <= 31 and 1 <= kw <= 31 and 1 <= sh <= 31 and 1 <= sw <= 31 and 1 <= dh <= 15 and 1 <= dw <= 15):
        return False
    if pt > 255 or pl > 255 or layer.in_h > 65535 or layer.in_w > 65535 or layer.out_w > 65535:
        return False

    tk        = hw_config.tile_k
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    groups    = max(1, int(layer.group))
    c_in_g    = layer.in_c // groups
    if layer.group_size > 0 and (c_in_g % tk) != 0:
        return False
    s1_stride = tensor_root_stride(layer.in_c, tn, src_is_strided, src_is_pad64)

    if (s1_stride % dma_bytes) != 0 or s1_stride < tk:
        return False
    if groups > 1 and (c_in_g % max(tk, dma_bytes)) != 0:
        return False
    if groups == 1 and align_up(c_in_g, tk) > s1_stride:
        return False

    c_k_pad  = align_up(c_in_g, tk)
    k_padded = kh * kw * c_k_pad
    return k_padded <= 65535


def spatial_dw_or_pool_can_hw(
    layer: "LayerIR",
    src_is_strided: bool,
    hw_config: HardwareConfig,
    src_is_pad64: bool = False,
) -> bool:
    """Return True when `DEPTHWISE_CONV2D` / `MAXPOOL2D` / `AVGPOOL2D` / `GLOBAL_*POOL2D` runs on HW."""
    if HWFeature.SPATIAL2D not in hw_config.features:
        return False
    pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
    if (layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut) and (
        HWFeature.POINTWISE not in hw_config.features
    ):
        return False
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    s1_stride = tensor_root_stride(layer.in_c, tn, src_is_strided, src_is_pad64)
    if (s1_stride % dma_bytes) != 0 or s1_stride < tn:
        return False
    if layer.in_h > 65535 or layer.in_w > 65535 or layer.out_w > 65535 or layer.in_c > 65535:
        return False
    if layer.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D):
        return True
    kh, kw       = layer.kernel_shape
    sh, sw       = layer.strides
    dh, dw       = layer.dilations
    pt, pl, _, _ = layer.pads
    return (
        1 <= kh <= 31 and 1 <= kw <= 31 and
        1 <= sh <= 31 and 1 <= sw <= 31 and
        1 <= dh <= 15 and 1 <= dw <= 15 and
        pt <= 255 and pl <= 255
    )


def conv_or_gemm_needs_im2col(
    layer: "LayerIR",
    src_is_strided: bool,
    hw_config: HardwareConfig,
    src_is_pad64: bool = False,
    src_is_tile_blocked: bool = False,
) -> bool:
    """Return True when a linear/spatial layer still requires the soft-core im2col/pad_2d prepass."""
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    if src_is_tile_blocked:
        return False
    if conv_can_use_spatial_im2col(layer, src_is_strided, hw_config, src_is_pad64=src_is_pad64):
        return False

    tk        = hw_config.tile_k
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    groups    = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
    c_in_g    = layer.in_c // groups
    kh, kw    = layer.kernel_shape
    k_logical = (kh * kw * c_in_g) if layer.op_type == OpType.CONV2D else layer.in_c
    k_padded  = align_up(k_logical, tk)

    if layer.op_type == OpType.CONV2D:
        if (kh, kw) != (1, 1) or layer.strides != (1, 1) or layer.pads != (0, 0, 0, 0) or layer.dilations != (1, 1):
            return True
        if groups > 1:
            return (c_in_g % tk) != 0
    if k_logical == k_padded:
        return False
    s1_s = tensor_root_stride(layer.in_c, tn, src_is_strided, src_is_pad64)
    if (
        groups == 1 and
        (src_is_strided or src_is_pad64) and
        s1_s >= k_padded and
        (s1_s % dma_bytes) == 0
    ):
        return False
    # MF-07: single-row (M=1) direct GEMM/1x1-Conv reads one contiguous row.  Canonical weight
    # packing pads the K-tail with each channel's weight zero-point, making the tail contribution
    # mathematically neutral for any trailing activation byte (INT8/UINT8/asym/W4); the arena
    # planner reserves `align_up(k_padded)` bytes for the source root.  Avoid the legacy CPU
    # pad_2d/im2col prepass for this case.
    m_rows = layer.out_h * layer.out_w
    if groups == 1 and m_rows == 1:
        return False
    return True


def bmm_dims(layer: "LayerIR") -> tuple[int, int, int, int, int, int]:
    """Return `(batch, m_per, tot_m, b_cols, b_rows_pb, b_tot_rows)` for `BATCHED_MATMUL`."""
    batch = max(1, int(layer.batch_count))
    m_per = (
        layer.in_w
        if (batch > 1 and layer.in_h == batch and layer.out_h == batch)
        else (layer.out_h * layer.out_w)
    )
    tot_m      = batch * m_per
    b_cols     = layer.in_c if layer.transpose_b else layer.out_c
    b_rows_pb  = layer.out_c if layer.transpose_b else layer.in_c
    kv_rep     = max(1, int(layer.kv_head_repeat))
    b_batches  = 1 if layer.broadcast_in2 else max(1, batch // kv_rep)
    b_tot_rows = b_batches * b_rows_pb
    return batch, m_per, tot_m, b_cols, b_rows_pb, b_tot_rows


def bmm_can_hw(
    layer: "LayerIR",
    in1_strided: bool,
    in2_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    in2_pad64: bool = False,
) -> bool:
    """Return True when `BATCHED_MATMUL` satisfies all `TileEngine` `BMM_DYN` hardware invariants."""
    if HWFeature.TRANSFORMER not in hw_config.features:
        return False
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    dma_bytes  = hw_config.dma_bus_width // 8
    has_pw     = HWFeature.POINTWISE in hw_config.features
    b_dt       = layer.in2_dtype
    pre_dt     = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
    if (layer.in_dtype == DType.UINT8 or b_dt == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut) and not has_pw:
        return False
    if (
        layer.in_dtype not in hw_config.supported_dtypes or
        b_dt not in hw_config.supported_dtypes or
        pre_dt not in hw_config.supported_dtypes
    ):
        return False

    batch, m_per, tot_m, b_cols, _, b_tot_rows = bmm_dims(layer)
    if layer.in_c <= 0 or layer.out_c <= 0 or m_per <= 0 or batch > 65535:
        return False
    k_padded  = align_up(layer.in_c, tk)
    n_padded  = align_up(layer.out_c, tn)
    m_pad_per = align_up(m_per, tm)
    if k_padded > 65535 or n_padded > 65535 or m_pad_per > 65535:
        return False

    s1_str = tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
    if tot_m > 1 and ((s1_str % dma_bytes) != 0 or s1_str < k_padded):
        return False

    s2_str     = tensor_root_stride(b_cols, tn, in2_strided, in2_pad64)
    b_min_s    = tk if layer.transpose_b else tn
    b_row_tail = k_padded if layer.transpose_b else n_padded
    if (s2_str % dma_bytes) != 0 or s2_str < b_min_s:
        return False
    if b_tot_rows > 1 and s2_str < b_row_tail:
        return False
    return True


def gather_can_hw(
    layer: "LayerIR",
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    out_pad64: bool = False,
) -> bool:
    """Return True when `OpType.GATHER` runs on `DMA2DOpEngine` (`GATHER_ROWS`)."""
    if HWFeature.POINTWISE not in hw_config.features:
        return False
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    m_rows    = layer.out_h * layer.out_w
    row_bytes = align_up(layer.out_c, dma_bytes)
    v_rows    = layer.vocab_rows if layer.vocab_rows > 0 else (
        int(layer.weights_nhwc_i8.shape[0]) if layer.weights_nhwc_i8 is not None else (layer.in_h * layer.in_w)
    )
    if layer.out_c <= 0 or m_rows <= 0 or v_rows <= 0:
        return False
    dst_str   = tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
    out_any_s = out_strided or out_pad64
    hw_out_s  = dst_str if out_any_s else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
    if m_rows > 1 and ((hw_out_s % dma_bytes) != 0 or hw_out_s < row_bytes):
        return False
    if layer.weights_nhwc_i8 is None:
        s1_str = tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
        if (s1_str % dma_bytes) != 0 or s1_str < row_bytes:
            return False
    return True


def transpose_can_hw(
    layer: "LayerIR",
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    out_pad64: bool = False,
) -> bool:
    """Return True when `TRANSPOSE_2D` (`MAT2D` or `SWAP_MID`) runs on hardware."""
    if layer.fused_lut:
        return False
    tm, tn    = hw_config.tile_m, hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw    = HWFeature.POINTWISE in hw_config.features
    has_tf    = HWFeature.TRANSFORMER in hw_config.features
    s1_str    = tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
    dst_str   = tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
    out_any_s = out_strided or out_pad64
    batch     = max(1, int(layer.batch_count))

    if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
        if not has_tf:
            return False
        if (layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8) and not has_pw:
            return False
        if layer.in_dtype not in hw_config.supported_dtypes or layer.out_dtype not in hw_config.supported_dtypes:
            return False
        if tm < dma_bytes or (tm % dma_bytes) != 0 or tn < dma_bytes or (tn % dma_bytes) != 0:
            return False
        if layer.in_c <= 0 or layer.out_c <= 0 or batch > 65535:
            return False
        if (s1_str % dma_bytes) != 0 or s1_str < align_up(layer.in_c, tn):
            return False
        if out_any_s and ((dst_str % dma_bytes) != 0 or dst_str < align_up(layer.out_c, tm)):
            return False
        return True

    if layer.transpose_subop == TRANSPOSE_SUBOP_SWAP_MID:
        if not has_pw:
            return False
        if layer.in_c <= 0 or layer.in_c != layer.out_c or layer.in_w <= 0 or layer.out_w <= 0 or batch > 65535:
            return False
        row_b = align_up(layer.in_c, dma_bytes)
        if (s1_str % dma_bytes) != 0 or s1_str < row_b or (dst_str % dma_bytes) != 0 or dst_str < row_b:
            return False
        if (layer.in_c % dma_bytes) != 0 and not out_any_s:
            return False
        return True

    return False


def norm_or_softmax_can_hw(
    layer: "LayerIR",
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    out_pad64: bool = False,
) -> bool:
    """Return True when `LAYERNORM` / `RMSNORM` / `SOFTMAX` runs on hardware."""
    if HWFeature.TRANSFORMER not in hw_config.features or layer.fused_lut:
        return False
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw    = HWFeature.POINTWISE in hw_config.features
    if (layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8) and not has_pw:
        return False
    if layer.in_dtype not in hw_config.supported_dtypes or layer.out_dtype not in hw_config.supported_dtypes:
        return False

    row_bytes     = align_up(layer.in_c, dma_bytes)
    m_rows        = layer.out_h * layer.out_w
    max_row_bytes = int(hw_config.norm_max_row_bytes)
    if layer.in_c <= 0 or layer.in_c != layer.out_c or m_rows <= 0 or row_bytes > max_row_bytes:
        return False

    s1_str     = tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
    dst_str    = tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
    out_any_s  = out_strided or out_pad64
    hw_out_str = dst_str if out_any_s else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
    if m_rows > 1:
        if (s1_str % dma_bytes) != 0 or s1_str < row_bytes:
            return False
        if (hw_out_str % dma_bytes) != 0 or hw_out_str < row_bytes:
            return False
    return True


# Structured Capability Validation ----------------------------------------------------------------

ERROR_CODE_UNSUPPORTED_OP = "UNSUPPORTED_OP"
ERROR_CODE_UNSUPPORTED_DTYPE = "UNSUPPORTED_DTYPE"
ERROR_CODE_HW_CAPS_MISMATCH = "HW_CAPS_MISMATCH"


class CapabilityError(ValueError):
    """Structured deterministic compile-time capability/geometry rejection error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ERROR_CODE_HW_CAPS_MISMATCH,
        details: Mapping[str, Any] | None = None,
        violations: Iterable["CapabilityViolation"] = (),
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.reason_code = self.code
        self.details = dict(details or {})
        self.violations = tuple(violations)


@dataclass(frozen=True)
class CapabilityViolation:
    """One deterministic capability/geometry diagnostic record for a layer or graph."""
    code: str
    message: str
    constraint: str = ""
    detail: str = ""
    layer_index: int | None = None
    layer_name: str = ""
    op_type: str = ""
    severity: str = "error"

    @property
    def reason_code(self) -> str:
        return self.code

    def to_dict(self) -> dict[str, Any]:
        return {
            "code":         str(self.code),
            "constraint":   str(self.constraint),
            "detail":       str(self.detail),
            "layer_index":  None if self.layer_index is None else int(self.layer_index),
            "layer_name":   str(self.layer_name),
            "message":      str(self.message),
            "op_type":      str(self.op_type),
            "severity":     str(self.severity),
        }


def _layer_name(layer: Any) -> str:
    return str(getattr(layer, "name", getattr(layer, "layer_name", "")))


def _op_name(op: OpType | None, fallback: Any = "") -> str:
    if op is not None:
        return op.name
    return str(fallback)


def layer_feature_violations(
    layer: Any,
    hw_config: HardwareConfig | GeometryRules,
    *,
    layer_index: int | None = None,
) -> tuple[CapabilityViolation, ...]:
    """Return deterministic capability/geometry violations for one layer under `hw_config`.

    CPU-only operators and missing-feature/constraint fallbacks are reported (so callers can
    emit explicit diagnostics or enforce `--strict-hw`) without raising.
    """
    if isinstance(hw_config, GeometryRules):
        if hw_config.tile_m <= 0:
            raise ValueError("Invalid GeometryRules.")
        cfg = hw_config.to_hw_config()
    elif isinstance(hw_config, HardwareConfig):
        cfg = hw_config
    else:
        raise TypeError(
            f"layer_feature_violations expects HardwareConfig or GeometryRules, got {type(hw_config).__name__}."
        )
    try:
        validate_geometry(cfg)
    except ValueError as exc:
        return (
            CapabilityViolation(
                code=ERROR_CODE_HW_CAPS_MISMATCH,
                message=str(exc),
                constraint="UNSUPPORTED_GEOMETRY",
                detail="geometry",
                layer_index=layer_index,
                layer_name=_layer_name(layer),
                op_type=_op_name(None, getattr(layer, "op_type", "")),
            ),
        )

    name = _layer_name(layer)
    violations: list[CapabilityViolation] = []
    seen: set[tuple[str, str, str, str]] = set()

    def _add(code: str, message: str, constraint: str = "", detail: str = "") -> None:
        op_nm = _op_name(op_obj, getattr(layer, "op_type", ""))
        key = (code, constraint, detail, message)
        if key in seen:
            return
        seen.add(key)
        violations.append(CapabilityViolation(
            code=str(code),
            message=str(message),
            constraint=str(constraint),
            detail=str(detail),
            layer_index=layer_index,
            layer_name=name,
            op_type=op_nm,
        ))

    try:
        op_obj: OpType | None = _coerce_op_type(getattr(layer, "op_type"))
    except (TypeError, ValueError) as exc:
        return (
            CapabilityViolation(
                code=ERROR_CODE_UNSUPPORTED_OP,
                message=f"Unsupported operator type on layer {name!r}: {exc}",
                constraint="unknown_op",
                detail="unknown_op",
                layer_index=layer_index,
                layer_name=name,
                op_type=str(getattr(layer, "op_type", "")),
            ),
        )

    cap = OPERATOR_CAPABILITIES.get(op_obj)
    if cap is None or not cap.hw_capable:
        note = cap.note if cap is not None and cap.note else f"Operator {op_obj.name} has no direct TileEngine hardware acceleration path."
        _add(ERROR_CODE_UNSUPPORTED_OP, note, constraint="cpu_only_op", detail=op_obj.name)
        return tuple(violations)

    w_dt: DType | None = None
    try:
        w_dt = _coerce_dtype(getattr(layer, "w_dtype", None))
    except (TypeError, ValueError) as exc:
        _add(ERROR_CODE_UNSUPPORTED_DTYPE, str(exc), constraint="dtype_not_supported", detail="unsupported_dtype:w_dtype")

    gs_raw = getattr(layer, "group_size", 0)
    if gs_raw is None:
        gs_raw = 0
    try:
        gs = _require_int("group_size", gs_raw, minimum=0)
    except ValueError as exc:
        _add(ERROR_CODE_HW_CAPS_MISMATCH, str(exc), constraint="UNSUPPORTED_GROUP_SIZE", detail="group_size")
        gs = 0
    if gs > 0:
        try:
            validate_group_size(gs, cfg.tile_k, w_dtype=w_dt)
        except ValueError as exc:
            is_dtype_err = w_dt is not None and w_dt not in (DType.INT4, DType.UINT4)
            _add(
                ERROR_CODE_UNSUPPORTED_DTYPE if is_dtype_err else ERROR_CODE_HW_CAPS_MISMATCH,
                str(exc),
                constraint="UNSUPPORTED_GROUP_SIZE",
                detail=f"group_size={gs};tile_k={cfg.tile_k}",
            )

    req: HWFeature | None = None
    try:
        req = required_features_for_layer(layer)
    except (TypeError, ValueError) as exc:
        msg = str(exc)
        code = ERROR_CODE_UNSUPPORTED_DTYPE if "INT4/UINT4" in msg else ERROR_CODE_HW_CAPS_MISMATCH
        _add(code, msg, constraint="required_feature_query", detail=op_obj.name)
    if req is None:
        if not any(v.constraint == "required_feature_query" for v in violations):
            _add(
                ERROR_CODE_UNSUPPORTED_OP,
                f"Operator {op_obj.name} is not supported with the supplied modifiers on hardware.",
                constraint="unsupported_modifier_combination",
                detail=op_obj.name,
            )
    else:
        missing = missing_features(req, cfg.features)
        if int(missing) != 0:
            _add(
                ERROR_CODE_HW_CAPS_MISMATCH,
                f"Operator {op_obj.name} requires HWFeature {format_features(missing)!r} "
                f"(required {format_features(req)!r}, available {format_features(cfg.features)!r}).",
                constraint="missing_hw_feature",
                detail=f"missing_hw_feature:{format_features(missing)}",
            )

    # Dtype support checks against the target supported_dtypes set.
    dtype_checks: list[tuple[str, Any]] = [
        ("in_dtype", getattr(layer, "in_dtype", None)),
        ("w_dtype", getattr(layer, "w_dtype", None)),
        ("in2_dtype", getattr(layer, "in2_dtype", None)),
        ("out_dtype", getattr(layer, "out_dtype", None)),
    ]
    if getattr(layer, "fused_lut", False):
        dtype_checks.append(("pre_lut_dtype", getattr(layer, "pre_lut_dtype", None)))
    supported = tuple(cfg.supported_dtypes)
    for attr_name, raw_dt in dtype_checks:
        if raw_dt is None:
            continue
        try:
            dt = _coerce_dtype(raw_dt)
        except (TypeError, ValueError) as exc:
            _add(ERROR_CODE_UNSUPPORTED_DTYPE, str(exc), constraint="dtype_not_supported", detail=f"unsupported_dtype:{attr_name}")
            continue
        if dt is not None and dt not in supported:
            _add(
                ERROR_CODE_UNSUPPORTED_DTYPE,
                f"Operator {op_obj.name} {attr_name}={dt.name} is not in target supported_dtypes "
                f"{tuple(d.name for d in supported)}.",
                constraint="dtype_not_supported",
                detail=f"unsupported_dtype:{dt.name}",
            )

    # Direct predicate geometry/layout checks for operators with a single HW descriptor predicate.
    features_ok = req is not None and int(missing_features(req, cfg.features)) == 0
    if features_ok and not violations:
        try:
            pred_ok = True
            if op_obj in (
                OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D,
                OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D,
            ):
                pred_ok = spatial_dw_or_pool_can_hw(layer, False, cfg)
            elif op_obj == OpType.BATCHED_MATMUL:
                pred_ok = bmm_can_hw(layer, False, False, cfg)
            elif op_obj == OpType.TRANSPOSE_2D:
                pred_ok = transpose_can_hw(layer, False, False, cfg)
            elif op_obj == OpType.GATHER:
                pred_ok = gather_can_hw(layer, False, False, cfg)
            elif op_obj in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
                pred_ok = norm_or_softmax_can_hw(layer, False, False, cfg)
            if not pred_ok:
                _add(
                    ERROR_CODE_UNSUPPORTED_OP,
                    f"Operator {op_obj.name} geometry/layout constraints are not satisfied on this hardware configuration.",
                    constraint="hw_constraints_not_met",
                    detail=f"hw_constraints_not_met:{op_obj.name}",
                )
        except (AttributeError, TypeError, ValueError):
            pass

    return tuple(violations)


def graph_feature_violations(
    graph_or_layers: Any,
    hw_config: HardwareConfig | GeometryRules,
) -> tuple[CapabilityViolation, ...]:
    """Collect deterministic capability/geometry violations for a GraphIR (or layer iterable)."""
    if isinstance(hw_config, GeometryRules):
        cfg = hw_config.to_hw_config()
    elif isinstance(hw_config, HardwareConfig):
        cfg = hw_config
    else:
        raise TypeError(
            f"graph_feature_violations expects HardwareConfig or GeometryRules, got {type(hw_config).__name__}."
        )
    try:
        validate_geometry(cfg)
    except ValueError as exc:
        return (
            CapabilityViolation(
                code=ERROR_CODE_HW_CAPS_MISMATCH,
                message=str(exc),
                constraint="UNSUPPORTED_GEOMETRY",
                detail="geometry",
            ),
        )

    violations: list[CapabilityViolation] = []
    seen: set[tuple[str, str, str, Any, str, str]] = set()

    def _append(v: CapabilityViolation) -> None:
        key = (v.code, v.constraint, v.detail, v.layer_index, v.layer_name, v.op_type)
        if key in seen:
            return
        seen.add(key)
        violations.append(v)

    # Graph-level IO dtype checks (when available).
    for attr_name in ("input_dtype", "output_dtype"):
        raw_dt = getattr(graph_or_layers, attr_name, None)
        if raw_dt is None:
            continue
        try:
            dt = _coerce_dtype(raw_dt)
        except (TypeError, ValueError) as exc:
            _append(CapabilityViolation(
                code=ERROR_CODE_UNSUPPORTED_DTYPE,
                message=str(exc),
                constraint="graph_io_dtype",
                detail=f"unsupported_dtype:{attr_name}",
            ))
            continue
        if dt is not None and dt not in tuple(cfg.supported_dtypes):
            _append(CapabilityViolation(
                code=ERROR_CODE_UNSUPPORTED_DTYPE,
                message=f"Graph {attr_name}={dt.name} is not in target supported_dtypes "
                        f"{tuple(d.name for d in cfg.supported_dtypes)}.",
                constraint="graph_io_dtype",
                detail=f"unsupported_dtype:{dt.name}",
            ))

    if hasattr(graph_or_layers, "layers"):
        layers = tuple(getattr(graph_or_layers, "layers") or ())
    elif hasattr(graph_or_layers, "op_type"):
        layers = (graph_or_layers,)
    else:
        try:
            layers = tuple(graph_or_layers)
        except TypeError as exc:
            raise TypeError(
                f"graph_feature_violations expects GraphIR or layer iterable, got {type(graph_or_layers).__name__}."
            ) from exc
    for idx, layer in enumerate(layers):
        for violation in layer_feature_violations(layer, cfg, layer_index=idx):
            _append(violation)
    return tuple(violations)


def validate_graph_features(
    graph_or_layers: Any,
    hw_config: HardwareConfig | GeometryRules,
    *,
    strict_hw: bool | None = None,
    raise_on_violation: bool | None = None,
) -> tuple[CapabilityViolation, ...]:
    """Validate graph capability/geometry constraints and return deterministic violations.

    Rejection-first convention: by default (or with ``strict_hw=True``) the first violation raises
    a structured :class:`CapabilityError` carrying ``UNSUPPORTED_OP`` / ``UNSUPPORTED_DTYPE`` /
    ``HW_CAPS_MISMATCH``.  Callers that need metadata-only inspection can pass
    ``strict_hw=False`` (or call :func:`graph_feature_violations` directly) to receive the
    deterministic violation tuple without raising; normal compilation keeps explicit CPU fallback
    behavior for non-HW/CPU-only operators.
    """
    violations = graph_feature_violations(graph_or_layers, hw_config)
    if raise_on_violation is None:
        should_raise = True if strict_hw is None else bool(strict_hw)
    else:
        should_raise = bool(raise_on_violation)
    if should_raise and violations:
        raise _capability_error_from_violations(violations)
    return violations


def _capability_error_from_violations(violations: tuple[CapabilityViolation, ...]) -> CapabilityError:
    first = violations[0]
    message = first.message
    if len(violations) > 1:
        message = f"{message} (+{len(violations) - 1} more capability violation(s))"
    details = first.to_dict()
    details["violation_count"] = len(violations)
    return CapabilityError(
        message,
        code=first.code,
        details=details,
        violations=violations,
    )


__all__ = [
    "Feature",
    "FeatureBit",
    "FeaturePreset",
    "FEATURE_BITS",
    "FEATURE_BITS_BY_NAME",
    "FEATURE_BIT_MASKS",
    "FEATURE_PRESETS",
    "FEATURE_PRESETS_BY_NAME",
    "FEATURE_PRESETS_BY_MASK",
    "FEATURE_PRESET_MASKS",
    "feature_preset",
    "OperatorCategory",
    "OperatorCapability",
    "OPERATOR_CAPABILITIES",
    "OPERATOR_REQUIREMENTS",
    "FusionCategory",
    "FusionRequirement",
    "FUSION_REQUIREMENTS",
    "FUSION_SPECS",
    "parse_features",
    "format_features",
    "is_w4_dtype",
    "missing_features",
    "has_feature",
    "feature_enabled",
    "validate_hw_features",
    "validate_required_features",
    "feature_bit_names",
    "core_base_only",
    "is_core_base_only",
    "w4_hw_supported",
    "lowbit_hw_supported",
    "w4_hw_available",
    "w4_fallback_reason",
    "supported_dtypes_for_features",
    "dtype_supported",
    "operator_capability",
    "required_feature_for_op",
    "required_features_for_layer",
    "operator_supported",
    "validate_operator_features",
    "required_feature_for_fusion",
    "required_feature_for_layer_flag",
    "ERROR_CODE_UNSUPPORTED_OP",
    "ERROR_CODE_UNSUPPORTED_DTYPE",
    "ERROR_CODE_HW_CAPS_MISMATCH",
    "CapabilityError",
    "CapabilityViolation",
    "layer_feature_violations",
    "graph_feature_violations",
    "validate_graph_features",
    "linear_needs_pointwise",
    "FallbackPolicy",
    "FALLBACK_POLICY_CODES",
    "FALLBACK_POLICY_NAMES",
    "normalize_fallback_policy",
    "fallback_policy_code",
    "allow_cpu_fallback",
    "requires_pure_hw_policy",
    "OnnxOpKind",
    "OnnxOpCapability",
    "ONNX_OP_CAPABILITIES",
    "ONNX_BOUNDARY_OPS",
    "ONNX_CPU_ONLY_OPS",
    "ONNX_SPATIAL_POOL_OPS",
    "ONNX_TRANSFORMER_OPS",
    "ONNX_POINTWISE_DMA_OPS",
    "BOUNDARY_PASS_LAYER_OPS",
    "onnx_op_capability",
    "onnx_op_required_features",
    "onnx_op_supported_dtypes",
    "onnx_op_dtype_supported",
    "onnx_axis_supported",
    "OnnxFusionContext",
    "core_base_fusion_kind",
    "core_base_can_fuse_op",
    "OnnxNodeDecision",
    "onnx_op_partition_decision",
    "onnx_node_partition_decision",
    "onnx_node_hw_capable",
    "tensor_root_stride",
    "is_direct_hw_gemm_consumer",
    "conv_can_use_spatial_im2col",
    "spatial_dw_or_pool_can_hw",
    "conv_or_gemm_needs_im2col",
    "bmm_dims",
    "bmm_can_hw",
    "transpose_can_hw",
    "gather_can_hw",
    "norm_or_softmax_can_hw",
]
