#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Structured tile geometry, alignment, and W4 group-quantization rules for LiteNPU.

This module is the compiler-side single source of truth for geometry queries derived from
`litenpu.common.HardwareConfig` and the canonical constants/helpers exported by
`litenpu.common`.  It intentionally imports those values/functions instead of duplicating
numeric defaults or alignment formulas.

Current lowering passes still contain local geometry calculations (Phase 2 only introduces this
contract module); later phases can migrate those call sites here without changing behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LITENPU_ALIGN_BYTES,
    LITENPU_PAD64_CONFLICT_MOD,
    LITENPU_PAD64_EXTRA_BYTES,
    LITENPU_PAD64_MIN_STRIDE,
    LOWBIT_GROUP_ENTRY_BYTES,
    LOWBIT_GROUP_MAX_MULT,
    LOWBIT_GROUP_SIZES,
    align_up,
    anti_conflict_row_stride,
    is_w4_double_k,
    needs_anti_conflict_pad64,
    w4_ntile_weight_bytes,
)


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    """Require a strict Python integer (rejecting bool/float/other non-int types)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    val = int(value)
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} ({val}) must be >= {minimum}.")
    return val


def _needs_pad64_config(row_bytes: int, pad64_min_stride: int, pad64_conflict_mod: int) -> bool:
    return row_bytes >= pad64_min_stride and (row_bytes % pad64_conflict_mod) == 0


def _pad64_row_stride_config(
    row_bytes: int,
    *,
    align_bytes: int,
    pad64_min_stride: int,
    pad64_conflict_mod: int,
    pad64_extra_bytes: int,
) -> int:
    if _needs_pad64_config(row_bytes, pad64_min_stride, pad64_conflict_mod):
        return align_up(row_bytes, align_bytes) + pad64_extra_bytes
    return row_bytes


class GeometryRuleError(ValueError):
    """Structured deterministic geometry/group-size validation error (`ValueError` subclass)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "HW_CAPS_MISMATCH",
        constraint: str = "UNSUPPORTED_GEOMETRY",
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.reason_code = self.code
        self.constraint = str(constraint)


# Geometry Rule Container --------------------------------------------------------------------------

@dataclass(frozen=True, init=False)
class GeometryRules:
    """Immutable tile/alignment rule set matching one `HardwareConfig`.

    All derived values (`k_steps`, `n_groups`, `w4_double_k`, W4 group header/tile sizes) are
    queried from the fields or delegated to `litenpu.common` helpers so the compiler never
    maintains a second copy of the hardware geometry defaults.  Both `dma_bus_width` (bits) and
    `dma_bytes` (`dma_bus_width // 8`) are exposed; either may be supplied to the constructor.
    """

    tile_m: int
    tile_n: int
    tile_k: int
    simd_k: int
    lanes_n: int
    dma_bus_width: int
    dma_bytes: int
    num_engines: int = 1
    align_bytes: int = LITENPU_ALIGN_BYTES
    pad64_min_stride: int = LITENPU_PAD64_MIN_STRIDE
    pad64_conflict_mod: int = LITENPU_PAD64_CONFLICT_MOD
    pad64_extra_bytes: int = LITENPU_PAD64_EXTRA_BYTES

    def __init__(
        self,
        tile_m: int | None = None,
        tile_n: int | None = None,
        tile_k: int | None = None,
        simd_k: int | None = None,
        lanes_n: int | None = None,
        dma_bus_width: int | None = None,
        dma_bytes: int | None = None,
        num_engines: int = 1,
        align_bytes: int = LITENPU_ALIGN_BYTES,
        pad64_min_stride: int = LITENPU_PAD64_MIN_STRIDE,
        pad64_conflict_mod: int = LITENPU_PAD64_CONFLICT_MOD,
        pad64_extra_bytes: int = LITENPU_PAD64_EXTRA_BYTES,
    ) -> None:
        if tile_m is None or tile_n is None or tile_k is None or simd_k is None or lanes_n is None:
            ref = HardwareConfig()
        else:
            ref = None
        tm = ref.tile_m if tile_m is None else _require_int("tile_m", tile_m, minimum=1)
        tn = ref.tile_n if tile_n is None else _require_int("tile_n", tile_n, minimum=1)
        tk = ref.tile_k if tile_k is None else _require_int("tile_k", tile_k, minimum=1)
        sk = ref.simd_k if simd_k is None else _require_int("simd_k", simd_k, minimum=1)
        ln = ref.lanes_n if lanes_n is None else _require_int("lanes_n", lanes_n, minimum=1)
        if dma_bus_width is None and dma_bytes is None:
            if ref is None:
                ref = HardwareConfig()
            bus_bits = ref.dma_bus_width
            bus_bytes = bus_bits // 8
        elif dma_bus_width is None:
            bus_bytes = _require_int("dma_bytes", dma_bytes, minimum=1)
            bus_bits = bus_bytes * 8
        elif dma_bytes is None:
            bus_bits = _require_int("dma_bus_width", dma_bus_width, minimum=1)
            bus_bytes = bus_bits // 8
        else:
            bus_bits = _require_int("dma_bus_width", dma_bus_width, minimum=1)
            bus_bytes = _require_int("dma_bytes", dma_bytes, minimum=1)
            if bus_bytes != bus_bits // 8:
                raise ValueError(
                    f"dma_bytes ({bus_bytes}) must equal dma_bus_width // 8 ({bus_bits // 8})."
                )
        engines = _require_int("num_engines", num_engines, minimum=1)
        align = _require_int("align_bytes", align_bytes, minimum=1)
        pad_min = _require_int("pad64_min_stride", pad64_min_stride, minimum=1)
        pad_mod = _require_int("pad64_conflict_mod", pad64_conflict_mod, minimum=1)
        pad_extra = _require_int("pad64_extra_bytes", pad64_extra_bytes, minimum=0)
        object.__setattr__(self, "tile_m", tm)
        object.__setattr__(self, "tile_n", tn)
        object.__setattr__(self, "tile_k", tk)
        object.__setattr__(self, "simd_k", sk)
        object.__setattr__(self, "lanes_n", ln)
        object.__setattr__(self, "dma_bus_width", bus_bits)
        object.__setattr__(self, "dma_bytes", bus_bytes)
        object.__setattr__(self, "num_engines", engines)
        object.__setattr__(self, "align_bytes", align)
        object.__setattr__(self, "pad64_min_stride", pad_min)
        object.__setattr__(self, "pad64_conflict_mod", pad_mod)
        object.__setattr__(self, "pad64_extra_bytes", pad_extra)
        self._validate()

    def _validate(self) -> None:
        if self.tile_m <= 0 or self.tile_n <= 0 or self.tile_k <= 0:
            raise ValueError("Tile dimensions (tile_m, tile_n, tile_k) must be positive.")
        if self.simd_k <= 0 or self.lanes_n <= 0:
            raise ValueError("simd_k and lanes_n must be positive.")
        if self.align_bytes <= 0:
            raise ValueError(f"align_bytes ({self.align_bytes}) must be positive.")
        if self.pad64_min_stride <= 0 or self.pad64_conflict_mod <= 0 or self.pad64_extra_bytes < 0:
            raise ValueError(
                "PAD64 geometry constants must satisfy min_stride > 0, conflict_mod > 0, extra_bytes >= 0."
            )
        # Reuse `HardwareConfig.validate()` as the canonical geometry validator so error semantics
        # and constraints stay identical to `litenpu.common`.  Features are irrelevant here.
        self.to_hw_config().validate()

    @classmethod
    def from_hw_config(cls, hw_config: HardwareConfig) -> "GeometryRules":
        """Construct validated rules from a `HardwareConfig` (alias for `geometry_for_hw`)."""
        return geometry_for_hw(hw_config)

    def to_hw_config(self, features: HWFeature | int | str = HWFeature.CNN) -> HardwareConfig:
        """Build a `HardwareConfig` carrying this geometry (useful for `common` helper queries)."""
        return HardwareConfig(
            tile_m        = self.tile_m,
            tile_n        = self.tile_n,
            tile_k        = self.tile_k,
            simd_k        = self.simd_k,
            lanes_n       = self.lanes_n,
            dma_bus_width = self.dma_bus_width,
            num_engines   = self.num_engines,
            features      = features,
        )

    @property
    def k_steps(self) -> int:
        """Number of `SIMD_K` steps embedded in one `tile_k` reduction tile."""
        return self.tile_k // self.simd_k

    @property
    def n_groups(self) -> int:
        """Number of `lanes_n` lane groups embedded in one `tile_n` output tile."""
        return self.tile_n // self.lanes_n

    @property
    def w4_double_k(self) -> bool:
        """Whether W4A8 runs in `2 * simd_k` double-K mode (`common.is_w4_double_k`)."""
        return bool(is_w4_double_k(self.to_hw_config()))

    @property
    def group_sizes(self) -> tuple[int, ...]:
        """Supported `GROUP_QUANT` group sizes (canonical `common.LOWBIT_GROUP_SIZES`)."""
        return LOWBIT_GROUP_SIZES

    @property
    def lowbit_group_entry_bytes(self) -> int:
        """Bytes per `(group, output_channel)` group-quant header entry."""
        return LOWBIT_GROUP_ENTRY_BYTES

    @property
    def lowbit_group_max_mult(self) -> int:
        """Maximum unsigned 10-bit group multiplier."""
        return LOWBIT_GROUP_MAX_MULT

    @property
    def w4_ktile_weight_bytes(self) -> int:
        """Packed byte size of one 4-bit `(tile_n, tile_k)` weight tile."""
        return (self.tile_n * self.tile_k) // 2

    @property
    def w4_group_header_bytes(self) -> int:
        """DMA-aligned packed byte size of one N-tile `GroupHeader`."""
        return align_up(LOWBIT_GROUP_ENTRY_BYTES * self.tile_n, self.dma_bytes)

    def align(self, value: int, alignment: int | None = None) -> int:
        """Round `value` up to `alignment` (defaults to `align_bytes`)."""
        val = _require_int("value", value)
        step = self.align_bytes if alignment is None else _require_int("alignment", alignment, minimum=1)
        return align_up(val, step)

    def align_up(self, value: int, alignment: int | None = None) -> int:
        """Alias for `align` (`align_up(value, alignment)`)."""
        return self.align(value, alignment=alignment)

    def align_bytes_up(self, value: int) -> int:
        """Round `value` up to `align_bytes`."""
        return self.align(value, self.align_bytes)

    def align_m(self, rows: int) -> int:
        """Pad an output-row count `M` to `tile_m`."""
        return align_up(_require_int("rows", rows), self.tile_m)

    def align_n(self, cols: int) -> int:
        """Pad an output-column/channel count `N` to `tile_n`."""
        return align_up(_require_int("cols", cols), self.tile_n)

    def align_k(self, cols: int) -> int:
        """Pad a reduction depth `K` to `tile_k`."""
        return align_up(_require_int("cols", cols), self.tile_k)

    def needs_pad64(self, row_bytes: int) -> bool:
        """Return True when `row_bytes` triggers this geometry's configured anti-conflict PAD64 rule."""
        rb = _require_int("row_bytes", row_bytes)
        return _needs_pad64_config(rb, self.pad64_min_stride, self.pad64_conflict_mod)

    needs_anti_conflict_pad64 = needs_pad64

    def pad64_row_stride(self, row_bytes: int) -> int:
        """Return the configured anti-conflict row stride (`align_bytes` + `pad64_extra_bytes`)."""
        rb = _require_int("row_bytes", row_bytes)
        return _pad64_row_stride_config(
            rb,
            align_bytes=self.align_bytes,
            pad64_min_stride=self.pad64_min_stride,
            pad64_conflict_mod=self.pad64_conflict_mod,
            pad64_extra_bytes=self.pad64_extra_bytes,
        )

    pad64_stride = pad64_row_stride
    anti_conflict_row_stride = pad64_row_stride

    def tensor_root_stride(self, cols: int, strided: bool = False, pad64: bool = False) -> int:
        """Physical row stride using this geometry's configured `tile_n` and PAD64 fields."""
        cols_v = _require_int("cols", cols)
        base = align_up(cols_v, self.tile_n) if strided else cols_v
        return self.pad64_row_stride(base) if pad64 else base

    def row_stride(self, cols: int, *, strided: bool = False, pad64: bool = False) -> int:
        """Physical row byte stride matching `_tensor_root_stride` in `lowering_passes.py`."""
        return self.tensor_root_stride(cols, strided=strided, pad64=pad64)

    root_stride = row_stride

    def validate_group_size(
        self,
        group_size: int,
        *,
        w_dtype: DType | int | None = None,
        allow_zero: bool = False,
    ) -> int:
        """Validate `group_size` against this geometry's `tile_k` (returns the validated size)."""
        return validate_group_size(
            group_size,
            self.tile_k,
            w_dtype=w_dtype,
            allow_zero=allow_zero,
        )

    def group_ktiles(self, group_size: int, *, w_dtype: DType | int | None = None) -> int:
        """Return `group_size // tile_k` after validating group/tile compatibility."""
        gs = self.validate_group_size(group_size, w_dtype=w_dtype)
        return gs // self.tile_k

    # Explicit alias used by driver/compiler terminology (`grp_kt`).
    ktiles_per_group = group_ktiles

    def group_count(self, k_padded: int, group_size: int) -> int:
        """Number of K groups covering `k_padded` elements (validates `group_size`)."""
        gs = self.validate_group_size(group_size)
        k_val = _require_int("k_padded", k_padded, minimum=0)
        return (k_val + gs - 1) // gs

    def w4_ntile_weight_bytes(self, k_padded: int, group_size: int = 0) -> int:
        """Packed W4 weight byte size for one N-tile (`common.w4_ntile_weight_bytes`)."""
        k_val = _require_int("k_padded", k_padded, minimum=1)
        gs = _require_int("group_size", group_size, minimum=0)
        if gs > 0:
            self.validate_group_size(gs)
        return int(w4_ntile_weight_bytes(k_val, self.to_hw_config(), group_size=gs))


# Backward/compat aliases for callers that prefer the shorter or alternate name.
TileGeometry = GeometryRules
Geometry = GeometryRules


# Geometry Helper Functions ------------------------------------------------------------------------

def tensor_root_stride(
    cols: int,
    tile_n: int,
    is_strided: bool = False,
    is_pad64: bool = False,
    *,
    align_bytes: int | None = None,
    pad64_min_stride: int | None = None,
    pad64_conflict_mod: int | None = None,
    pad64_extra_bytes: int | None = None,
) -> int:
    """Compute a tensor's physical row stride from column count, striding, and PAD64 flags.

    Matches `_tensor_root_stride` in `compiler/lowering_passes.py` with default contract
    constants: `base = align_up(cols, tile_n)` when `is_strided` else `cols`; then apply
    configured PAD64 anti-conflict padding when `is_pad64`. Optional keyword overrides allow
    `GeometryRules` instance fields to govern evaluation.
    """
    cols_v = _require_int("cols", cols)
    tn_v = _require_int("tile_n", tile_n, minimum=1)
    align_v = LITENPU_ALIGN_BYTES if align_bytes is None else _require_int(
        "align_bytes", align_bytes, minimum=1)
    min_v = LITENPU_PAD64_MIN_STRIDE if pad64_min_stride is None else _require_int(
        "pad64_min_stride", pad64_min_stride, minimum=1)
    mod_v = LITENPU_PAD64_CONFLICT_MOD if pad64_conflict_mod is None else _require_int(
        "pad64_conflict_mod", pad64_conflict_mod, minimum=1)
    extra_v = LITENPU_PAD64_EXTRA_BYTES if pad64_extra_bytes is None else _require_int(
        "pad64_extra_bytes", pad64_extra_bytes, minimum=0)
    base = align_up(cols_v, tn_v) if is_strided else cols_v
    if not is_pad64:
        return base
    return _pad64_row_stride_config(
        base,
        align_bytes=align_v,
        pad64_min_stride=min_v,
        pad64_conflict_mod=mod_v,
        pad64_extra_bytes=extra_v,
    )


def geometry_for_hw(hw_config: HardwareConfig | GeometryRules) -> GeometryRules:
    """Validate and derive immutable `GeometryRules` from a `HardwareConfig`."""
    if isinstance(hw_config, GeometryRules):
        return hw_config
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(
            f"geometry_for_hw expects HardwareConfig or GeometryRules, got {type(hw_config).__name__}."
        )
    try:
        hw_config.validate()
        return GeometryRules(
            tile_m        = hw_config.tile_m,
            tile_n        = hw_config.tile_n,
            tile_k        = hw_config.tile_k,
            simd_k        = hw_config.simd_k,
            lanes_n       = hw_config.lanes_n,
            dma_bus_width = hw_config.dma_bus_width,
            num_engines   = hw_config.num_engines,
        )
    except GeometryRuleError:
        raise
    except ValueError as exc:
        raise GeometryRuleError(str(exc), code="HW_CAPS_MISMATCH", constraint="UNSUPPORTED_GEOMETRY") from exc


def validate_geometry(hw_config: HardwareConfig | GeometryRules) -> GeometryRules:
    """Validate hardware geometry and return its `GeometryRules` (raises `ValueError` on mismatch)."""
    return geometry_for_hw(hw_config)


def _resolve_group_tile_k(
    tile_k: int | GeometryRules | HardwareConfig | None,
) -> int:
    if tile_k is None:
        return _require_int("tile_k", HardwareConfig().tile_k, minimum=1)
    if isinstance(tile_k, GeometryRules):
        return _require_int("tile_k", tile_k.tile_k, minimum=1)
    if isinstance(tile_k, HardwareConfig):
        return _require_int("tile_k", tile_k.tile_k, minimum=1)
    return _require_int("tile_k", tile_k, minimum=1)


def _validate_group_size_impl(
    group_size: int,
    tile_k: int | GeometryRules | HardwareConfig | None = None,
    *,
    geometry: GeometryRules | None = None,
    hw_config: HardwareConfig | None = None,
    w_dtype: DType | int | None = None,
    allow_zero: bool = False,
) -> int:
    """Validate a W4A8 `GROUP_QUANT` group size against the target `tile_k`.

    Semantics match `litenpu.common` / `lowering.py` exactly:
      - `group_size == 0` disables group quantization (allowed only with `allow_zero=True`);
      - otherwise `group_size` must be in `common.LOWBIT_GROUP_SIZES` and divisible by `tile_k`;
      - when `w_dtype` is supplied it must be `INT4` or `UINT4`.
    Raises `ValueError` with an actionable message instead of silently accepting an unsupported
    group/tile combination.  Returns the validated integer group size.
    """
    target = tile_k
    if target is None:
        if geometry is not None:
            target = geometry
        elif hw_config is not None:
            target = hw_config
    tk = _resolve_group_tile_k(target)
    gs = _require_int("group_size", group_size, minimum=0)
    if w_dtype is not None:
        if isinstance(w_dtype, DType):
            dt = w_dtype
        elif isinstance(w_dtype, bool):
            raise ValueError(f"Unsupported w_dtype {w_dtype!r} for GROUP_QUANT.")
        elif isinstance(w_dtype, int):
            try:
                dt = DType(w_dtype)
            except ValueError as exc:
                raise ValueError(f"Unsupported w_dtype {w_dtype!r} for GROUP_QUANT.") from exc
        elif isinstance(w_dtype, str):
            try:
                dt = DType[w_dtype.strip().upper()]
            except KeyError:
                try:
                    dt = DType(int(w_dtype, 0))
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unsupported w_dtype {w_dtype!r} for GROUP_QUANT.") from exc
        else:
            raise ValueError(f"Unsupported w_dtype {w_dtype!r} for GROUP_QUANT.")
        if dt not in (DType.INT4, DType.UINT4):
            raise ValueError(
                f"GROUP_QUANT requires INT4/UINT4 weights, got {dt.name}."
            )
    if gs == 0 and allow_zero:
        return 0
    if gs not in LOWBIT_GROUP_SIZES or (gs % tk) != 0:
        raise ValueError(
            f"group_size ({gs}) must be in {LOWBIT_GROUP_SIZES} and a multiple of tile_k ({tk})."
        )
    return gs


def validate_group_size(
    group_size: int,
    tile_k: int | GeometryRules | HardwareConfig | None = None,
    *,
    geometry: GeometryRules | None = None,
    hw_config: HardwareConfig | None = None,
    w_dtype: DType | int | None = None,
    allow_zero: bool = False,
) -> int:
    """Validate a W4A8 `GROUP_QUANT` group size against the target `tile_k` (structured errors)."""
    try:
        return _validate_group_size_impl(
            group_size,
            tile_k,
            geometry=geometry,
            hw_config=hw_config,
            w_dtype=w_dtype,
            allow_zero=allow_zero,
        )
    except GeometryRuleError:
        raise
    except ValueError as exc:
        msg = str(exc)
        code = "UNSUPPORTED_DTYPE" if "INT4/UINT4" in msg else "HW_CAPS_MISMATCH"
        raise GeometryRuleError(str(exc), code=code, constraint="UNSUPPORTED_GROUP_SIZE") from exc


def group_ktiles(
    group_size: int,
    tile_k: int | GeometryRules | HardwareConfig | None = None,
    *,
    geometry: GeometryRules | None = None,
    hw_config: HardwareConfig | None = None,
    w_dtype: DType | int | None = None,
) -> int:
    """Return `group_size // tile_k` after validating the W4 group size."""
    target = tile_k
    if target is None:
        if geometry is not None:
            target = geometry
        elif hw_config is not None:
            target = hw_config
    gs = validate_group_size(group_size, target, w_dtype=w_dtype)
    tk = _resolve_group_tile_k(target)
    return gs // tk


# Common naming alias for callers validating W4 group metadata.
validate_w4_group_size = validate_group_size


def w4_group_header_bytes(tile_n: int, dma_bytes: int) -> int:
    """Compute DMA-aligned N-tile `GroupHeader` bytes (`common.pack_group_quant_header` layout)."""
    tn_v = _require_int("tile_n", tile_n, minimum=1)
    dma_v = _require_int("dma_bytes", dma_bytes, minimum=1)
    return align_up(LOWBIT_GROUP_ENTRY_BYTES * tn_v, dma_v)


def align_bytes(value: int, alignment: int = LITENPU_ALIGN_BYTES) -> int:
    """Alias for `common.align_up` kept here for compiler geometry call sites."""
    val = _require_int("value", value)
    step = _require_int("alignment", alignment, minimum=1)
    return align_up(val, step)


def pad64_row_stride(
    row_bytes: int,
    *,
    align_bytes: int | None = None,
    pad64_min_stride: int | None = None,
    pad64_conflict_mod: int | None = None,
    pad64_extra_bytes: int | None = None,
) -> int:
    """Return the configured anti-conflict row stride (defaults match `common.anti_conflict_row_stride`)."""
    rb = _require_int("row_bytes", row_bytes)
    align_v = LITENPU_ALIGN_BYTES if align_bytes is None else _require_int(
        "align_bytes", align_bytes, minimum=1)
    min_v = LITENPU_PAD64_MIN_STRIDE if pad64_min_stride is None else _require_int(
        "pad64_min_stride", pad64_min_stride, minimum=1)
    mod_v = LITENPU_PAD64_CONFLICT_MOD if pad64_conflict_mod is None else _require_int(
        "pad64_conflict_mod", pad64_conflict_mod, minimum=1)
    extra_v = LITENPU_PAD64_EXTRA_BYTES if pad64_extra_bytes is None else _require_int(
        "pad64_extra_bytes", pad64_extra_bytes, minimum=0)
    return _pad64_row_stride_config(
        rb,
        align_bytes=align_v,
        pad64_min_stride=min_v,
        pad64_conflict_mod=mod_v,
        pad64_extra_bytes=extra_v,
    )


def needs_pad64(
    row_bytes: int,
    *,
    pad64_min_stride: int | None = None,
    pad64_conflict_mod: int | None = None,
) -> bool:
    """Return whether `row_bytes` triggers the configured PAD64 anti-conflict rule."""
    rb = _require_int("row_bytes", row_bytes)
    min_v = LITENPU_PAD64_MIN_STRIDE if pad64_min_stride is None else _require_int(
        "pad64_min_stride", pad64_min_stride, minimum=1)
    mod_v = LITENPU_PAD64_CONFLICT_MOD if pad64_conflict_mod is None else _require_int(
        "pad64_conflict_mod", pad64_conflict_mod, minimum=1)
    return _needs_pad64_config(rb, min_v, mod_v)


__all__ = [
    "GeometryRules",
    "TileGeometry",
    "Geometry",
    "geometry_for_hw",
    "validate_geometry",
    "GeometryRuleError",
    "tensor_root_stride",
    "validate_group_size",
    "validate_w4_group_size",
    "group_ktiles",
    "w4_group_header_bytes",
    "align_bytes",
    "pad64_row_stride",
    "needs_pad64",
    "align_up",
    "anti_conflict_row_stride",
    "needs_anti_conflict_pad64",
    "LITENPU_ALIGN_BYTES",
    "LITENPU_PAD64_MIN_STRIDE",
    "LITENPU_PAD64_CONFLICT_MOD",
    "LITENPU_PAD64_EXTRA_BYTES",
    "LOWBIT_GROUP_SIZES",
    "LOWBIT_GROUP_ENTRY_BYTES",
    "LOWBIT_GROUP_MAX_MULT",
]
