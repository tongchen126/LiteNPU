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
