#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compile-time v6 ``HWTileDesc`` template/relocation emitter for normalized steps.

Translates each ``compiler.plan_ir.NormalizedStep`` (lowered ``LayerDesc`` plus
canonical operand spans/row-strides/hardware weight & epilogue offsets) into real
64-byte address-free ``litenpu_hw_tile_desc_t`` templates and width-32
``lp_reloc_t`` entries.  The descriptor field/loop formulas are ported from
``driver/common/litenpu_cmd_builder.c`` / ``driver/common/litenpu_runner.c`` so
the emitted descriptors match the C command builder / mock tile executor bit for
bit.

Default plans use the width-32 ``BASE_PLUS_OFFSET`` relocation style (R1
contract): address fields are emitted as zero and patched from ``AddrSpaceID``
buffer-slot bases at bind time.  The module also provides width-64
``OP_SET_BASE`` pseudo-descriptor template emission and a deterministic ordering
helper for window-rebasing / template-binding tests:

  * ``make_op_set_base_template(space_id, irq_fence=False)``
  * ``emit_op_set_base_template(...)``
  * ``build_op_set_base_templates(templates, relocs, bindings, ...)``
  * ``validate_op_set_base_ordering(templates, ...)``

Templates reference the lowering hardware-packed weights/epilogue blobs (slot 1
/ slot 2 spans + cmd_builder tile/row offset formulas), never the canonical
row-major ``GemmParams`` aux copies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from litenpu.common import (
    AddrSpaceID,
    DescOpcode,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    LayerDesc,
    OpType,
    GATHER_R0_CONST_INDICES,
    GATHER_R0_WEIGHT_TABLE,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_IN2_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    NORM_AUX_CAUSAL_ROW_INC,
    R0_PAD64_IN2,
    SOFTMAX_R0_CAUSAL_MASK,
    SPATIAL_AUX_EXCLUDE_PAD,
    SPATIAL_AUX_GLOBAL_POOL,
    SPATIAL_AUX_POOL_BYPASS,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_FLAT_STREAM,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd
from litenpu.compiler import desc_layout as dl
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.layout_normalize import (
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_ARENA_DDR,
    BUFFER_SLOT_COUNT,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    BUFFER_SPACE_IDS,
    buffer_slot_space_id,
)
from litenpu.compiler.plan_ir import NormalizedPlan, NormalizedStep


# Emitter Constants (mirrors driver/common/litenpu_cmd_builder.c) ---------------------------------

CMD_MAX_STREAM_ROWS = 32768
CMD_MAX_NORM_BYTES = int(hwd.HWD_NORM_MAX_ROW_BYTES)
DEFAULT_RESIZE_MAX_PIXEL_BYTES = int(hwd.HWD_RESIZE_MAX_PIXEL_BYTES)
CHANNEL_EPILOGUE_BYTES = int(hwd.HWD_CHANNEL_EPILOGUE_BYTES)
LUT_BYTES = int(hwd.HWD_LUT_BYTES)
DEFAULT_MAX_K_CHUNK = 65536
MAX_SET_BASE_SPACE_ID = int(hwd.HWD_MAX_SET_BASE_SPACE_ID)

_DESC_FIELD_NAMES = tuple(hwd.HWD_FIELD_NAMES)
_RELOC32_FIELD_OFFSETS = {
    name: int(hwd.HWD_FIELD_OFFSETS[name])
    for name in ("in_base", "weight_base", "epi_base", "out_base", "in2_base", "in2_stride")
}
_SPACE_FIELD_NAMES: tuple[str, ...] = (
    "in_space", "weight_space", "epi_space", "out_space", "in2_space", "lut_space",
)


class PlanEmitterError(ValueError):
    """Deterministic compile-time descriptor/template emission failure."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "PLAN_EMITTER_ERROR",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(str(message))
        self.code = str(code)
        self.details = dict(details) if details is not None else {}


# Generated Full-Config Emission Self-Check --------------------------------------------------------

def _hwd_self_check_inputs(hw_config: Any | None) -> dict[str, int]:
    """Build target-device evaluator inputs from a ``HardwareConfig`` (or default config)."""
    cfg = hw_config if hw_config is not None else HardwareConfig()
    feature_mask = getattr(cfg, "feature_mask", None)
    if feature_mask is None:
        feature_mask = int(cfg.features)
    dtype_mask = getattr(cfg, "dtype_mask", None)
    if dtype_mask is None:
        dtype_mask = 0
        for dt in cfg.supported_dtypes:
            dtype_mask |= 1 << int(dt)
    dma_bytes = int(cfg.dma_bus_width) // 8
    return {
        "tile_m": int(cfg.tile_m),
        "tile_n": int(cfg.tile_n),
        "tile_k": int(cfg.tile_k),
        "simd_k": int(cfg.simd_k),
        "lanes_n": int(cfg.lanes_n),
        "dma_bytes": int(dma_bytes),
        "feature_mask": int(feature_mask),
        "dtype_mask": int(dtype_mask),
        "onchip_bytes": int(cfg.onchip_arena_bytes),
        "check_config": True,
    }


def _self_check_emitted_templates(
    templates: bytes | bytearray | memoryview,
    hw_config: Any | None,
    *,
    context: str = "",
) -> None:
    """Final compile-time gate: evaluate every emitted 64B template with full config checks.

    Uses the generated closed contract evaluator (``hwd.evaluate_descriptor(...,
    check_config=True)``) with the target ``HardwareConfig`` geometry, features,
    dtype mask, and on-chip capacity.  Address-free raw templates are evaluated
    as encoded (zeroed address fields) exactly like the runtime loader context
    path.  Raises ``PlanEmitterError`` with the evaluator error id and descriptor
    context on any rule failure; never alters emitted bytes.
    """
    raw = bytes(templates)
    if len(raw) % int(hwd.HWD_BYTES) != 0:
        raise PlanEmitterError(
            f"Emitted templates size {len(raw)} is not a multiple of {int(hwd.HWD_BYTES)}.",
            code="TEMPLATE_ALIGN",
            details={"context": context, "size": len(raw)},
        )
    count = len(raw) // int(hwd.HWD_BYTES)
    if count == 0:
        return
    inputs = _hwd_self_check_inputs(hw_config)
    for idx in range(count):
        template = raw[idx * int(hwd.HWD_BYTES):(idx + 1) * int(hwd.HWD_BYTES)]
        res = hwd.evaluate_descriptor(template, **inputs)
        if not res.ok:
            details = {
                "context": context,
                "template_index": idx,
                "error": res.error,
                "error_id": res.error_id,
                "selected_desc_opcode": res.selected_desc_opcode,
                "selected_op_mode": res.selected_op_mode,
                "selected_op_mode_code": res.selected_op_mode_code,
                "selected_submode": res.selected_submode,
                "selected_submode_code": res.selected_submode_code,
                "required_features": int(res.required_features),
                "feature_mask": inputs["feature_mask"],
                "dtype_mask": inputs["dtype_mask"],
                "onchip_bytes": inputs["onchip_bytes"],
                "tile_m": inputs["tile_m"],
                "tile_n": inputs["tile_n"],
                "tile_k": inputs["tile_k"],
                "simd_k": inputs["simd_k"],
                "lanes_n": inputs["lanes_n"],
                "dma_bytes": inputs["dma_bytes"],
            }
            where = f" ({context})" if context else ""
            raise PlanEmitterError(
                f"Emitted HWTileDesc template {idx}{where} failed generated full-config "
                f"contract self-check: error={res.error} error_id={res.error_id} "
                f"desc_opcode={res.selected_desc_opcode} op_mode={res.selected_op_mode} "
                f"submode={res.selected_submode}.",
                code="EMITTED_DESCRIPTOR_CONTRACT",
                details=details,
            )


# Result Containers --------------------------------------------------------------------------------

@dataclass(frozen=True)
class EmittedStepTemplates:
    """Address-free templates + relative relocation table emitted for one plan step."""

    templates: bytes = b""
    relocs: tuple[ps.Reloc, ...] = ()
    op_type: int = int(OpType.NOP)
    engine_id: int = int(ps.EngineId.TILE)
    descriptor_count: int = 0

    @property
    def template_count(self) -> int:
        return int(len(self.templates) // pp.TILE_TEMPLATE_BYTES)

    @property
    def template_size(self) -> int:
        return int(len(self.templates))

    @property
    def reloc_count(self) -> int:
        return int(len(self.relocs))

    def descriptors(self) -> tuple[pp.TileTemplate, ...]:
        return tuple(
            pp.TileTemplate.unpack(self.templates[i:i + pp.TILE_TEMPLATE_BYTES])
            for i in range(0, len(self.templates), pp.TILE_TEMPLATE_BYTES)
        )


@dataclass(frozen=True)
class OpSetBaseTemplate:
    """One width-64 ``OP_SET_BASE`` pseudo-descriptor template + reloc."""

    space_id: int
    bo_slot: int
    bo_byte_offset: int
    kind: int
    irq_fence: bool
    template: bytes
    reloc: ps.Reloc


@dataclass(frozen=True)
class SetBaseBinding:
    """Declarative binding describing an emitted ``OP_SET_BASE`` pseudo-descriptor."""

    space_id: int
    bo_slot: int
    bo_byte_offset: int = 0
    kind: int = int(ps.RelocKind.ABS_BASE)
    irq_fence: bool = False


# Low-Level C-Parity Packing Helpers ----------------------------------------------------------------

def _u32(value: int, name: str) -> int:
    v = int(value)
    if v < 0 or v > 0xFFFFFFFF:
        raise PlanEmitterError(f"{name}={v} does not fit in u32.", code="U32_RANGE")
    return v


def _log2_pow2(value: int) -> int:
    v = int(value)
    if v <= 0 or (v & (v - 1)) != 0:
        raise PlanEmitterError(f"Expected a positive power of two, got {value}.", code="POW2_RANGE")
    sh = 0
    while v > 1:
        v >>= 1
        sh += 1
    return sh


def _is_pow2(value: int) -> bool:
    v = int(value)
    return v > 0 and (v & (v - 1)) == 0


def _is_8bit_dtype(dt: int) -> bool:
    return int(dt) in (int(DType.INT8), int(DType.UINT8))


def _is_4bit_dtype(dt: int) -> bool:
    return int(dt) in (int(DType.INT4), int(DType.UINT4))


def _pack_clamp_byte(value: int, out_dtype: int) -> int:
    val = int(value)
    if int(out_dtype) == int(DType.UINT8):
        if val < 0:
            return 0
        if val > int(hwd.HWD_QUANT_CFG_CLAMP_MIN_MASK):
            return int(hwd.HWD_QUANT_CFG_CLAMP_MIN_MASK)
        return val
    if val < -128:
        return 0x80
    if val > 127:
        return 127
    return val & int(hwd.HWD_QUANT_CFG_CLAMP_MIN_MASK)


_FLAG_ACCUM_INIT = hwd.pack_bitfield("flags", "accum_init", 1)
_FLAG_ACCUM_OUT = hwd.pack_bitfield("flags", "accum_out", 1)
_QUANT_REUSE_EPI = hwd.pack_bitfield("quant_cfg", "reuse_epi", 1)
_QUANT_SP_CACHE_RESET = hwd.pack_bitfield("quant_cfg", "sp_cache_reset", 1)
_QUANT_REUSE_LUT = hwd.pack_bitfield("quant_cfg", "reuse_lut", 1)


def _flags_m_valid_bits(m_valid: int) -> int:
    return hwd.pack_bitfield("flags", "m_valid", int(m_valid) & hwd.HWD_FLAGS_M_VALID_MASK)


def _pack_spatial_cfg(lo16: int = 0, hi16: int = 0) -> int:
    return int(hwd.pack_field_word("spatial_cfg", {
        "lo16": int(lo16) & hwd.HWD_SPATIAL_CFG_LO16_MASK,
        "hi16": int(hi16) & hwd.HWD_SPATIAL_CFG_HI16_MASK,
    }))


def _pack_tile_coord(lo16: int = 0, hi16: int = 0) -> int:
    return int(hwd.pack_field_word("tile_coord", {
        "lo16": int(lo16) & hwd.HWD_TILE_COORD_LO16_MASK,
        "hi16": int(hi16) & hwd.HWD_TILE_COORD_HI16_MASK,
    }))


def _pack_tile_coord_req_n(value: int) -> int:
    return int(hwd.pack_bitfield(
        "tile_coord",
        "req_n",
        int(value) & hwd.HWD_TILE_COORD_REQ_N_MASK,
    ))


def _pack_tile_coord_max_c_valid(value: int) -> int:
    return int(hwd.pack_bitfield(
        "tile_coord",
        "max_c_valid",
        int(value) & hwd.HWD_TILE_COORD_MAX_C_VALID_MASK,
    ))


def _pack_tile_coord_vocab_rows(value: int) -> int:
    return int(hwd.pack_bitfield(
        "tile_coord",
        "vocab_rows",
        int(value) & hwd.HWD_TILE_COORD_VOCAB_ROWS_MASK,
    ))


def _pack_in2_base(c_blks: int = 0, ow_start: int = 0) -> int:
    return int(hwd.pack_field_word("in2_base", {
        "c_blks": int(c_blks) & hwd.HWD_IN2_BASE_C_BLKS_MASK,
        "ow_start": int(ow_start) & hwd.HWD_IN2_BASE_OW_START_MASK,
    }))


def _pack_flags_word(
    *,
    accum_init: bool = False,
    accum_out: bool = False,
    per_channel: bool = False,
    op_mode: int = 0,
    in_dtype: int = 0,
    w_dtype: int = 0,
    m_valid: int = 0,
    out_dtype: int = 0,
    fused_lut: bool = False,
    asym_w_zp: bool = False,
    modifier_flag: bool = False,
    spatial_im2col: bool = False,
) -> int:
    return int(hwd.pack_field_word("flags", {
        "accum_init": 1 if accum_init else 0,
        "accum_out": 1 if accum_out else 0,
        "per_channel": 1 if per_channel else 0,
        "op_mode": int(op_mode) & hwd.HWD_FLAGS_OP_MODE_MASK,
        "in_dtype": int(in_dtype) & hwd.HWD_FLAGS_IN_DTYPE_MASK,
        "w_dtype": int(w_dtype) & hwd.HWD_FLAGS_W_DTYPE_MASK,
        "m_valid": int(m_valid) & hwd.HWD_FLAGS_M_VALID_MASK,
        "out_dtype": int(out_dtype) & hwd.HWD_FLAGS_OUT_DTYPE_MASK,
        "fused_lut": 1 if fused_lut else 0,
        "asym_w_zp": 1 if asym_w_zp else 0,
        "modifier": 1 if modifier_flag else 0,
        "spatial_im2col": 1 if spatial_im2col else 0,
    }))


def _pack_quant_cfg_word(
    *,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: int,
    reuse_epi: bool = False,
    sp_cache_reset: bool = False,
    tile_blocked_in: bool = False,
    reuse_lut: bool = False,
) -> int:
    return int(hwd.pack_field_word("quant_cfg", {
        "out_zp": int(out_zp) & hwd.HWD_QUANT_CFG_OUT_ZP_MASK,
        "clamp_min": _pack_clamp_byte(clamp_min, out_dtype) & hwd.HWD_QUANT_CFG_CLAMP_MIN_MASK,
        "clamp_max": _pack_clamp_byte(clamp_max, out_dtype) & hwd.HWD_QUANT_CFG_CLAMP_MAX_MASK,
        "reuse_epi": 1 if reuse_epi else 0,
        "sp_cache_reset": 1 if sp_cache_reset else 0,
        "tile_blocked_in": 1 if tile_blocked_in else 0,
        "reuse_lut": 1 if reuse_lut else 0,
    }))


def _pack_win_hi_bits(kh: int, kw: int, sh: int, sw: int) -> int:
    return int(hwd.pack_field_word("quant_cfg", {
        "win_kh_hi": (int(kh) >> 4) & hwd.HWD_QUANT_CFG_WIN_KH_HI_MASK,
        "win_kw_hi": (int(kw) >> 4) & hwd.HWD_QUANT_CFG_WIN_KW_HI_MASK,
        "win_sh_hi": (int(sh) >> 4) & hwd.HWD_QUANT_CFG_WIN_SH_HI_MASK,
        "win_sw_hi": (int(sw) >> 4) & hwd.HWD_QUANT_CFG_WIN_SW_HI_MASK,
    }))


def _pack_window_cfg_word(
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    dh: int,
    dw: int,
    aux_mode: int,
) -> int:
    return int(hwd.pack_field_word("window_cfg", {
        "kh_lo": int(kh) & hwd.HWD_WINDOW_CFG_KH_LO_MASK,
        "kw_lo": int(kw) & hwd.HWD_WINDOW_CFG_KW_LO_MASK,
        "sh_lo": int(sh) & hwd.HWD_WINDOW_CFG_SH_LO_MASK,
        "sw_lo": int(sw) & hwd.HWD_WINDOW_CFG_SW_LO_MASK,
        "dh": int(dh) & hwd.HWD_WINDOW_CFG_DH_MASK,
        "dw": int(dw) & hwd.HWD_WINDOW_CFG_DW_MASK,
        "aux": int(aux_mode) & hwd.HWD_WINDOW_CFG_AUX_MASK,
    }))


def _pack_pad_zp_cfg_word(pad_t: int, pad_l: int, in2_zp: int, in_zp: int) -> int:
    return int(hwd.pack_field_word("pad_zp_cfg", {
        "pad_t": int(pad_t) & hwd.HWD_PAD_ZP_CFG_PAD_T_MASK,
        "pad_l": int(pad_l) & hwd.HWD_PAD_ZP_CFG_PAD_L_MASK,
        "in2_zp": int(in2_zp) & hwd.HWD_PAD_ZP_CFG_IN2_ZP_MASK,
        "in_zp": int(in_zp) & hwd.HWD_PAD_ZP_CFG_IN_ZP_MASK,
    }))


def _out_dtype_code(desc: LayerDesc) -> int:
    dt = int(desc.out_dtype) & 0xFF
    return int(DType.INT8) if dt == 0 else dt


def _in2_dtype_code(desc: LayerDesc) -> int:
    if (int(desc.reserved5) & SUBFLAG_IN2_UINT8) or int(desc.w_dtype) == int(DType.UINT8):
        return int(DType.UINT8)
    return int(DType.INT8)


def _pre_lut_dtype_code(desc: LayerDesc) -> int:
    if int(desc.flags) & int(LayerFlags.FUSED_LUT):
        if int(desc.reserved5) & SUBFLAG_PRE_LUT_UINT8:
            return int(DType.UINT8)
        return int(DType.INT8)
    return _out_dtype_code(desc)


def _unpack_kernel_5b(desc: LayerDesc) -> tuple[int, int, int, int]:
    kh = (int(desc.kernel_packed) >> 12) & 0xF
    kw = (int(desc.kernel_packed) >> 8) & 0xF
    sh = (int(desc.kernel_packed) >> 4) & 0xF
    sw = int(desc.kernel_packed) & 0xF
    if int(desc.op_type) in (
        int(OpType.CONV2D), int(OpType.DEPTHWISE_CONV2D),
        int(OpType.MAXPOOL2D), int(OpType.AVGPOOL2D),
    ):
        hi = int(desc.reserved1) & 0xFF
        kh |= ((hi >> 7) & 1) << 4
        kw |= ((hi >> 6) & 1) << 4
        sh |= ((hi >> 5) & 1) << 4
        sw |= ((hi >> 4) & 1) << 4
    return kh, kw, (1 if sh == 0 else sh), (1 if sw == 0 else sw)


def _require_transpose_dims(desc: LayerDesc) -> tuple[int, int, int]:
    """Map canonical descriptor transpose dimensions to plan-emitter validation errors."""
    info = dl.transpose_dims_info(desc)
    if not info.error:
        return int(info.batch), int(info.in_rows), int(info.out_rows)
    if info.error == "mat2d_bounds":
        raise PlanEmitterError("Transpose MAT2D requires non-zero M/N.", code="TRANSPOSE_BOUNDS")
    if info.error == "mat2d_shape":
        raise PlanEmitterError("Transpose MAT2D shape mismatch.", code="TRANSPOSE_BOUNDS")
    if info.error == "swap_shape":
        raise PlanEmitterError("Transpose SWAP_MID shape invalid.", code="TRANSPOSE_BOUNDS")
    if info.error == "swap_batch":
        raise PlanEmitterError("Transpose SWAP_MID batch mismatch.", code="TRANSPOSE_BOUNDS")
    raise PlanEmitterError(
        f"Unsupported TRANSPOSE_2D sub-op {info.subop}.",
        code="UNSUPPORTED_TRANSPOSE_SUBOP",
    )


def _gemm_ntile_weight_bytes(
    w_dtype: int,
    group_size: int,
    k_span: int,
    cfg: Any,
) -> int:
    tn = int(cfg.tile_n) if int(cfg.tile_n) > 0 else 16
    tk = int(cfg.tile_k) if int(cfg.tile_k) > 0 else 16
    dma_bytes = (int(cfg.dma_bus_width) // 8) if int(cfg.dma_bus_width) > 0 else 16
    if int(k_span) == 0:
        return 0
    if not _is_4bit_dtype(w_dtype):
        return int(k_span) * tn
    num_kt = int(k_span) // tk
    ktile_b = (tn * tk) // 2
    if int(group_size) == 0:
        return num_kt * ktile_b
    grp_sh = _log2_pow2(int(group_size))
    num_grps = (int(k_span) + int(group_size) - 1) >> grp_sh
    hdr_b = dl.align_up_bytes(2 * tn, dma_bytes)
    return num_grps * hdr_b + num_kt * ktile_b


def _group_size_from_desc(desc: LayerDesc) -> int:
    if (int(desc.flags) & int(LayerFlags.GROUP_QUANT)) == 0:
        return 0
    return 1 << (int(desc.reserved1) & 0x0F)


# Step Emitter Context -----------------------------------------------------------------------------

class _StepEmitter:
    """Per-step descriptor/template builder mirroring C runner/cmd_builder loops."""

    def __init__(
        self,
        step: NormalizedStep,
        hw_config: Any,
        *,
        max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
        buffer_sizes: Sequence[int] | None = None,
        ddr_arena_slot: int = BUFFER_SLOT_ARENA,
        emit_onchip_space: bool | None = None,
    ) -> None:
        self.step = step
        self.desc = step.layer_desc
        self.cfg = hw_config
        self.max_k_chunk = int(max_k_chunk) if int(max_k_chunk) > 0 else DEFAULT_MAX_K_CHUNK
        self.buffer_sizes = tuple(int(x) for x in buffer_sizes) if buffer_sizes is not None else None
        self.ddr_arena_slot = int(ddr_arena_slot)
        if self.ddr_arena_slot not in (BUFFER_SLOT_ARENA, BUFFER_SLOT_ARENA_DDR):
            raise PlanEmitterError(
                f"Invalid DDR arena slot {ddr_arena_slot}.",
                code="BUFFER_SLOT",
            )
        self.emit_onchip_space = (
            True
            if (bool(step.is_staging_copy) or emit_onchip_space is None)
            else bool(emit_onchip_space)
        )
        self.tm = int(hw_config.tile_m)
        self.tn = int(hw_config.tile_n)
        self.tk = int(hw_config.tile_k)
        self.dma_bytes = int(hw_config.dma_bus_width) // 8
        if self.tm <= 0 or self.tn <= 0 or self.tk <= 0 or self.dma_bytes <= 0:
            raise PlanEmitterError("Invalid hardware tile/dma geometry in emitter.", code="GEOMETRY")
        self._templates = bytearray()
        self._relocs: list[ps.Reloc] = []
        self._desc_count = 0
        self._epi_cache_valid = False
        self._epi_cache_key: tuple[int, int] | None = None
        self._epi_cache_mode = 0
        self._lut_cache_valid = False
        self._lut_cache_key: tuple[int, int] | None = None

    # --- Span / space helpers ---------------------------------------------------------------

    def _span_slot_offset(self, span: Any, what: str) -> tuple[int, int]:
        if span is None:
            raise PlanEmitterError(f"Layer '{self.step.name}' missing {what} span.", code="MISSING_SPAN")
        slot = int(span.buffer_slot)
        off = int(span.byte_offset)
        if slot < 0 or (slot >= len(BUFFER_SPACE_IDS) and slot != BUFFER_SLOT_ARENA_DDR):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' {what} slot {slot} out of range.", code="BUFFER_SLOT"
            )
        _u32(off, f"layer '{self.step.name}' {what} offset")
        return slot, off

    def _space_of_slot(self, slot: int, what: str = "operand") -> int:
        try:
            return int(buffer_slot_space_id(slot))
        except ValueError as exc:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' {what} slot {slot} out of range.", code="BUFFER_SLOT"
            ) from exc

    def _operand_space(self, slot: int, *, onchip_bit: int = 0, what: str = "operand") -> int:
        base_space = self._space_of_slot(slot, what)
        if (
            self.emit_onchip_space
            and onchip_bit != 0
            and (int(self.desc.out_dtype) & int(onchip_bit)) != 0
        ):
            if int(slot) != int(BUFFER_SLOT_ARENA):
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' {what} marks ONCHIP space bit 0x{int(onchip_bit):X} "
                    f"but uses non-ONCHIP buffer slot {slot} (expected slot {BUFFER_SLOT_ARENA}).",
                    code="ONCHIP_SLOT_MISMATCH",
                    details={"slot": int(slot), "onchip_bit": int(onchip_bit)},
                )
            return int(AddrSpaceID.ONCHIP)
        return base_space

    def _input_ref(self) -> tuple[int, int]:
        if int(self.desc.op_type) in (
            int(OpType.GEMM), int(OpType.CONV2D)
        ) and (int(self.desc.flags) & int(LayerFlags.IM2COL_NEEDED)) and not (
            int(self.desc.flags) & int(LayerFlags.SPATIAL_IM2COL)
        ):
            # Materialized im2col scratch resides in the host-visible DDR arena slot.
            return self.ddr_arena_slot, int(self.desc.in2_arena_off)
        if self.step.input_span is not None:
            return self._span_slot_offset(self.step.input_span, "input")
        if self.step.input_spans:
            return self._span_slot_offset(self.step.input_spans[0], "input")
        raise PlanEmitterError(f"Layer '{self.step.name}' has no primary input span.", code="MISSING_SPAN")

    def _output_ref(self) -> tuple[int, int]:
        return self._span_slot_offset(self.step.output_span, "output")

    def _input2_ref(self) -> tuple[int, int]:
        if self.step.input2_span is not None:
            return self._span_slot_offset(self.step.input2_span, "input2")
        return self.ddr_arena_slot, int(self.desc.in2_arena_off)

    def _weight_ref(self) -> tuple[int, int]:
        return self._span_slot_offset(self.step.weight_span, "weight")

    def _epilogue_ref(self) -> tuple[int, int]:
        return self._span_slot_offset(self.step.epilogue_span, "epilogue")

    def _check_offset(self, slot: int, offset: int, what: str) -> None:
        _u32(offset, f"layer '{self.step.name}' {what} offset")
        if self.buffer_sizes is not None and slot < len(self.buffer_sizes):
            size = self.buffer_sizes[slot]
            if size > 0 and offset >= size:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' {what} offset {offset} exceeds buffer_slot {slot} size {size}.",
                    code="OFFSET_BOUNDS",
                    details={"slot": slot, "offset": offset, "size": size},
                )

    # --- Cache helpers (mirror cmd_builder epi/lut caches) -----------------------------------

    def _invalidate_caches(self) -> None:
        self._epi_cache_valid = False
        self._epi_cache_key = None
        self._epi_cache_mode = 0
        self._lut_cache_valid = False
        self._lut_cache_key = None

    def _check_reuse_epi(self, slot: int, offset: int, mode: int) -> bool:
        key = (self._space_of_slot(slot), int(offset))
        return bool(
            self._epi_cache_valid
            and self._epi_cache_mode == int(mode)
            and self._epi_cache_key == key
        )

    def _update_epi_cache(self, slot: int, offset: int, mode: int) -> None:
        self._epi_cache_valid = True
        self._epi_cache_key = (self._space_of_slot(slot), int(offset))
        self._epi_cache_mode = int(mode)

    def _check_reuse_lut(self, slot: int, offset: int) -> bool:
        key = (self._space_of_slot(slot), int(offset))
        return bool(self._lut_cache_valid and self._lut_cache_key == key)

    def _update_lut_cache(self, slot: int, offset: int) -> None:
        self._lut_cache_valid = True
        self._lut_cache_key = (self._space_of_slot(slot), int(offset))

    # --- Descriptor append ------------------------------------------------------------------

    def _add_desc(
        self,
        fields: Mapping[str, int],
        relocs: Sequence[tuple[int, int, int]] = (),
        *,
        what: str = "descriptor",
    ) -> int:
        vals = {name: 0 for name in _DESC_FIELD_NAMES}
        for name, value in fields.items():
            if name not in vals:
                raise PlanEmitterError(f"Unknown HWTileDesc field {name}.", code="UNKNOWN_FIELD")
            vals[name] = _u32(value, f"{what}.{name}")
        desc_off = len(self._templates)
        seen_fields: set[int] = set()
        for field_offset, slot, byte_off in relocs:
            fo = int(field_offset)
            if fo not in _RELOC32_FIELD_OFFSETS.values():
                raise PlanEmitterError(
                    f"Reloc field offset {fo} is not an allowed HWTileDesc address field.",
                    code="RELOC_FIELD",
                )
            if fo in seen_fields:
                raise PlanEmitterError(
                    f"Duplicate relocation field offset {fo} in {what}.", code="DUPLICATE_RELOC"
                )
            seen_fields.add(fo)
            field_name = next(k for k, v in _RELOC32_FIELD_OFFSETS.items() if v == fo)
            if int(vals[field_name]) != 0:
                raise PlanEmitterError(
                    f"Address field {field_name} must be zero before relocation (got {vals[field_name]}).",
                    code="NONZERO_ADDRESS_FIELD",
                )
            sl = int(slot)
            if sl < 0 or (sl >= len(BUFFER_SPACE_IDS) and sl != BUFFER_SLOT_ARENA_DDR):
                raise PlanEmitterError(
                    f"Reloc bo_slot {sl} out of range in {what}.", code="BUFFER_SLOT"
                )
            bo = int(byte_off)
            self._check_offset(sl, bo, f"{what}.{field_name}")
            self._relocs.append(ps.Reloc(
                template_byte_offset=desc_off + fo,
                bo_slot=sl,
                bo_byte_offset=bo,
                width=int(ps.RelocWidth.W32),
                kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
                flags=0,
            ))
        raw = hwd.pack_hwd_bytes(vals)
        if len(raw) != int(hwd.HWD_BYTES):
            raise PlanEmitterError("HWTileDesc packing produced wrong byte length.", code="PACK_SIZE")
        self._templates += raw
        self._desc_count += 1
        return self._desc_count - 1

    # --- Shared derived layer facts ----------------------------------------------------------

    @property
    def _flags(self) -> int:
        return int(self.desc.flags)

    @property
    def _op(self) -> int:
        return int(self.desc.op_type)

    @property
    def _per_ch(self) -> bool:
        return (self._flags & int(LayerFlags.PER_CHANNEL_REQ)) != 0

    @property
    def _fused_lut(self) -> bool:
        return (self._flags & int(LayerFlags.FUSED_LUT)) != 0

    @property
    def _asym_wzp(self) -> bool:
        return (self._flags & int(LayerFlags.ASYM_WEIGHT_ZP)) != 0

    @property
    def _pre_dt(self) -> int:
        return int(_pre_lut_dtype_code(self.desc))

    @property
    def _out_dt(self) -> int:
        return int(_out_dtype_code(self.desc))

    def _lut_ref(self, epi_rec_bytes: int) -> tuple[int, int]:
        epi_slot, epi_base = self._epilogue_ref()
        lut_off = epi_base + dl.align_up_bytes(int(epi_rec_bytes), 64)
        self._check_offset(epi_slot, lut_off, "fused LUT")
        return epi_slot, lut_off

    # --- Dispatch ---------------------------------------------------------------------------

    def _validate_external_io_not_tile_blocked(self) -> None:
        flags = self._flags
        tb_in = (flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0 and (flags & int(LayerFlags.IM2COL_NEEDED)) == 0
        tb_out = (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        if bool(self.step.is_staging_copy) and (tb_in or tb_out):
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' forbids TILE_BLOCKED_IN/OUT "
                "(ADR-0026 RW-3.1 requires 0 extra copy descriptors for tile-blocked roots).",
                code="SCATTER_COPY2D_FORBIDDEN",
                details={"layer": self.step.name},
            )
        in_span = (
            self.step.input_span
            if self.step.input_span is not None
            else (self.step.input_spans[0] if self.step.input_spans else None)
        )
        if (
            in_span is not None
            and int(in_span.buffer_slot) in (int(BUFFER_SLOT_INPUT), int(BUFFER_SLOT_OUTPUT))
            and tb_in
        ):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' attempts to bind external graph-IO tensor "
                f"(slot {int(in_span.buffer_slot)}) with TILE_BLOCKED_IN (ADR-0026 bans external "
                "host tile-blocked IO views).",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                details={"layer": self.step.name, "slot": int(in_span.buffer_slot)},
            )
        in2_span = self.step.input_spans[1] if len(self.step.input_spans) >= 2 else None
        if (
            in2_span is not None
            and self._op in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL))
            and tb_in
            and (flags & int(LayerFlags.BROADCAST_IN2)) == 0
            and int(in2_span.buffer_slot) in (int(BUFFER_SLOT_INPUT), int(BUFFER_SLOT_OUTPUT))
        ):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' attempts to bind external graph-IO tensor "
                f"(slot {int(in2_span.buffer_slot)}) on input2 with TILE_BLOCKED_IN (ADR-0026 bans external "
                "host tile-blocked IO views).",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                details={"layer": self.step.name, "slot": int(in2_span.buffer_slot)},
            )
        if (
            self.step.output_span is not None
            and int(self.step.output_span.buffer_slot) in (int(BUFFER_SLOT_INPUT), int(BUFFER_SLOT_OUTPUT))
            and tb_out
        ):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' attempts to bind external graph-IO tensor "
                f"(slot {int(self.step.output_span.buffer_slot)}) with TILE_BLOCKED_OUT (ADR-0026 bans external "
                "host tile-blocked IO views).",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
                details={"layer": self.step.name, "slot": int(self.step.output_span.buffer_slot)},
            )
        if tb_in or tb_out:
            if self.tn != self.tk:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' uses TILE_BLOCKED layout with tile_n={self.tn} != tile_k={self.tk}.",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                    details={"layer": self.step.name, "tile_n": int(self.tn), "tile_k": int(self.tk)},
                )
            m_logical = int(self.desc.out_h) * int(self.desc.out_w)
            if m_logical <= 1:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' uses TILE_BLOCKED layout with M={m_logical} <= 1 "
                    "(M == 1 must stay row-major).",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                    details={"layer": self.step.name, "m_logical": int(m_logical)},
                )

    def emit(self) -> EmittedStepTemplates:
        if int(self.step.step_kind) != int(ps.StepKind.COMPUTE_HW):
            return EmittedStepTemplates(
                templates=b"", relocs=(), op_type=self._op,
                engine_id=int(self.step.engine_id), descriptor_count=0,
            )
        self._validate_external_io_not_tile_blocked()
        op = self._op
        if bool(self.step.is_staging_copy):
            self._emit_staging_copy_2d()
        elif op in (int(OpType.GEMM), int(OpType.CONV2D)):
            self._emit_gemm_or_conv()
        elif op == int(OpType.DEPTHWISE_CONV2D):
            self._emit_dwconv()
        elif op in (
            int(OpType.MAXPOOL2D), int(OpType.AVGPOOL2D),
            int(OpType.GLOBAL_AVGPOOL2D), int(OpType.GLOBAL_MAXPOOL2D),
        ):
            self._emit_pool()
        elif op == int(OpType.BATCHED_MATMUL):
            self._emit_bmm()
        elif op == int(OpType.TRANSPOSE_2D):
            self._emit_transpose()
        elif op in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL)):
            self._emit_elemwise()
        elif op == int(OpType.LUT_ACT):
            self._emit_lut_act_standalone()
        elif op in (int(OpType.LAYERNORM), int(OpType.RMSNORM)):
            self._emit_norm()
        elif op in (int(OpType.SOFTMAX_FP32), int(OpType.SOFTMAX)):
            self._emit_softmax()
        elif op == int(OpType.CONCAT):
            self._emit_concat()
        elif op == int(OpType.SLICE):
            self._emit_slice()
        elif op == int(OpType.PAD):
            self._emit_pad()
        elif op == int(OpType.RESIZE_NEAREST):
            self._emit_resize_nearest()
        elif op == int(OpType.GATHER):
            self._emit_gather()
        else:
            try:
                op_name = OpType(op).name
            except ValueError:
                op_name = str(op)
            raise PlanEmitterError(
                f"Unsupported hardware op {op_name} for layer '{self.step.name}'.",
                code="UNSUPPORTED_OP",
                details={"op_type": op, "layer": self.step.name},
            )
        if self._desc_count <= 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' emitted no hardware templates.", code="NO_TEMPLATES"
            )
        raw_templates = bytes(self._templates)
        _self_check_emitted_templates(
            raw_templates,
            self.cfg,
            context=f"step '{self.step.name}' op_type={self._op}",
        )
        return EmittedStepTemplates(
            templates=raw_templates,
            relocs=tuple(self._relocs),
            op_type=self._op,
            engine_id=int(self.step.engine_id),
            descriptor_count=self._desc_count,
        )

    # ------------------------------------------------------------------------------------------
    # GEMM / CONV2D
    # ------------------------------------------------------------------------------------------

    def _emit_gemm_or_conv(self) -> None:
        desc = self.desc
        op = self._op
        aux = dl.aux_u16(desc)
        groups = aux if (op == int(OpType.CONV2D) and aux > 1) else 1
        if groups < 1:
            raise PlanEmitterError(f"Layer '{self.step.name}' invalid conv groups={groups}.", code="INVALID_GROUP")
        sp_im2col = (self._flags & int(LayerFlags.SPATIAL_IM2COL)) != 0
        out_tb = (self._flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        out_is_i32 = (self._out_dt == int(DType.INT32))
        if out_is_i32:
            if op != int(OpType.GEMM) or groups != 1:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' INT32 direct-out is only supported on single-group GEMM.",
                    code="UNSUPPORTED_MODE",
                )
            if out_tb:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' GEMM INT32 direct-out forbids TILE_BLOCKED_OUT.",
                    code="UNSUPPORTED_LAYOUT",
                )
            if sp_im2col:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' GEMM INT32 direct-out forbids SPATIAL_IM2COL.",
                    code="UNSUPPORTED_MODE",
                )
            if self._fused_lut:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' GEMM INT32 direct-out forbids FUSED_LUT.",
                    code="UNSUPPORTED_FUSION",
                )
            if self._per_ch:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' GEMM INT32 direct-out forbids PER_CHANNEL_REQ.",
                    code="UNSUPPORTED_MODE",
                )
            if self._asym_wzp and _group_size_from_desc(desc) == 0:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' GEMM INT32 direct-out forbids non-group-quant ASYM_WEIGHT_ZP (EPI bypassed).",
                    code="UNSUPPORTED_MODE",
                )
            self._emit_gemm_base_path()
            return
        if groups == 1 and not out_tb:
            if sp_im2col:
                self._emit_conv_spatial(groups=1)
            else:
                self._emit_gemm_base_path()
            return
        n_pad_g = int(desc.n_padded) // groups
        if int(desc.n_padded) % groups != 0 or n_pad_g % self.tn != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' n_padded={desc.n_padded} not divisible by groups/tile_n.",
                code="GEOMETRY",
            )
        group_size = _group_size_from_desc(desc)
        w_grp_bytes = (n_pad_g // self.tn) * _gemm_ntile_weight_bytes(
            int(desc.w_dtype), group_size, int(desc.k_padded), self.cfg
        )
        w_slot, w_base = self._weight_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        in_slot, in_base = self._input_ref()
        n_total = int(desc.n_padded)
        lut_slot = epi_slot
        if self._fused_lut:
            epi_rec_b = (n_total * CHANNEL_EPILOGUE_BYTES) if self._per_ch else CHANNEL_EPILOGUE_BYTES
            lut_slot, lut_off = self._lut_ref(epi_rec_b)
        else:
            lut_off = 0
        c_out_g = int(desc.out_c) // groups
        if int(desc.out_c) % groups != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' out_c={desc.out_c} not divisible by groups={groups}.",
                code="GEOMETRY",
            )
        c_in_g = int(desc.in_c) // groups
        if int(desc.in_c) % groups != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' in_c={desc.in_c} not divisible by groups={groups}.",
                code="GEOMETRY",
            )
        im2col_nd = (self._flags & int(LayerFlags.IM2COL_NEEDED)) != 0
        if sp_im2col and im2col_nd:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' cannot combine SPATIAL_IM2COL and IM2COL_NEEDED.",
                code="GEOMETRY",
            )
        # Grouped `IM2COL_NEEDED` materializes one dense `[m_padded, k_padded]` scratch
        # buffer per group at `in2_arena_off + g * m_padded * k_padded` (matcher of
        # `arena_plan.py` scratch reservation and emulator/CPU prepass contract).
        group_scratch_bytes = int(desc.m_padded) * int(desc.k_padded)
        if im2col_nd and groups > 1 and group_scratch_bytes <= 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' invalid grouped IM2COL scratch "
                f"m_padded={desc.m_padded}, k_padded={desc.k_padded}.",
                code="GEOMETRY",
            )
        if im2col_nd and groups > 1 and self.buffer_sizes is not None and in_slot < len(self.buffer_sizes):
            slot_size = int(self.buffer_sizes[in_slot])
            scratch_end = int(in_base) + groups * group_scratch_bytes
            if slot_size > 0 and scratch_end > slot_size:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' grouped IM2COL scratch range "
                    f"[{int(in_base)}, {scratch_end}) exceeds buffer_slot {in_slot} size {slot_size}.",
                    code="OFFSET_BOUNDS",
                    details={"slot": in_slot, "end": scratch_end, "size": slot_size},
                )
        n_tiles_g = n_pad_g // self.tn
        for g in range(groups):
            if sp_im2col:
                g_in_step = dl.align_up_bytes(c_in_g, self.tk)
            elif im2col_nd:
                g_in_step = group_scratch_bytes
            else:
                g_in_step = c_in_g
            in_g_base = in_base + g * g_in_step
            w_g_base = w_base + g * w_grp_bytes
            epi_g_base = epi_base + ((g * n_pad_g * CHANNEL_EPILOGUE_BYTES) if self._per_ch else 0)
            if out_tb:
                out_g_base = out_base + g * n_tiles_g * self.tm * self.tn
            else:
                # Grouped outputs pack each group's valid channels contiguously at
                # `g * c_out_g` inside the padded `n_padded`-byte hardware output row;
                # ascending group order lets later groups overwrite earlier channel padding.
                out_g_base = out_base + g * c_out_g
            if sp_im2col:
                self._emit_conv_spatial(
                    groups=groups,
                    n_pad_group=n_pad_g,
                    in_slot=in_slot, in_base=in_g_base,
                    w_slot=w_slot, w_base=w_g_base,
                    epi_slot=epi_slot, epi_base=epi_g_base,
                    out_slot=out_slot, out_base=out_g_base,
                    lut_slot=lut_slot, lut_off=lut_off if self._fused_lut else 0,
                )
            else:
                self._emit_gemm_group_raw(
                    groups=groups,
                    n_pad_group=n_pad_g,
                    in_slot=in_slot, in_base=in_g_base,
                    w_slot=w_slot, w_base=w_g_base,
                    epi_slot=epi_slot, epi_base=epi_g_base,
                    out_slot=out_slot, out_base=out_g_base,
                    lut_slot=lut_slot, lut_off=lut_off if self._fused_lut else 0,
                )

    def _effective_in_stride_gemm(self, in_tb: bool, im2col_nd: bool, k_padded: int) -> int:
        if im2col_nd:
            return k_padded
        if in_tb:
            return self.tk
        return dl.src1_stride(self.desc, self.cfg)

    def _gemm_base_flags(self, *, sp_im2col: bool = False) -> tuple[int, int, int, bool, int]:
        desc = self.desc
        per_ch = self._per_ch
        fused = self._fused_lut
        asym = self._asym_wzp
        group_size = _group_size_from_desc(desc)
        grp_quant = group_size != 0
        pre_dt = self._pre_dt
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=per_ch,
            op_mode=int(HWOpMode.GEMM),
            in_dtype=int(desc.in_dtype), w_dtype=int(desc.w_dtype), m_valid=0,
            out_dtype=pre_dt, fused_lut=fused, asym_w_zp=asym,
            modifier_flag=grp_quant, spatial_im2col=sp_im2col,
        )
        return base_flags, group_size, pre_dt, grp_quant, fused

    def _k_chunk_plan(self, group_size: int) -> tuple[int, int, int]:
        tk = self.tk
        k_unit = tk
        grp_win_b = 0
        if group_size > 0:
            if (
                not _is_pow2(group_size) or group_size < 16 or group_size > 128
                or group_size < tk or (group_size % tk) != 0
            ):
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' invalid group_size={group_size} for tile_k={tk}.",
                    code="GROUP_SIZE",
                )
            grp_kt_sh = _log2_pow2(group_size // tk)
            grp_win_b = int(hwd.pack_bitfield(
                "window_cfg",
                "grp_kt_sh",
                grp_kt_sh & int(hwd.HWD_WINDOW_CFG_GRP_KT_SH_MASK),
            ))
            if group_size > k_unit:
                k_unit = group_size
        max_k = self.max_k_chunk if self.max_k_chunk > 0 else DEFAULT_MAX_K_CHUNK
        k_step_max = (max_k // k_unit) * k_unit
        if k_step_max < k_unit:
            k_step_max = k_unit
        return grp_win_b, int(k_step_max), int(k_unit)

    def _emit_gemm_base_path(self) -> None:
        """GEMM base path (groups==1, non-TILE_BLOCKED_OUT)."""
        desc = self.desc
        per_ch = self._per_ch
        fused = self._fused_lut
        flags = self._flags
        tm, tn, tk = self.tm, self.tn, self.tk
        m_logical = int(desc.out_h) * int(desc.out_w)
        if m_logical == 0 or m_logical > int(desc.m_padded):
            m_logical = int(desc.m_padded)
        n_padded = dl.align_up_bytes(int(desc.out_c), tn)
        if n_padded != int(desc.n_padded):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' GEMM n_padded {desc.n_padded} != align_up(out_c) {n_padded}.",
                code="GEOMETRY",
            )
        k_padded = int(desc.k_padded)
        if k_padded <= 0 or (k_padded % tk) != 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' invalid k_padded={k_padded}.", code="GEOMETRY")
        m_tiles = (m_logical + tm - 1) // tm
        n_tiles = n_padded // tn
        in_tb_flag = (flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0
        im2col_nd = (flags & int(LayerFlags.IM2COL_NEEDED)) != 0
        in_tb = (not im2col_nd) and in_tb_flag
        eff_in_str = self._effective_in_stride_gemm(in_tb, im2col_nd, k_padded)
        out_is_i32 = (self._out_dt == int(DType.INT32))
        out_elem_bytes = 4 if out_is_i32 else 1
        hw_out_str = dl.out_stride(desc, self.cfg)
        eff_out_str = hw_out_str * out_elem_bytes
        act_mt_step = tm * k_padded if in_tb else tm * eff_in_str
        out_mt_step = tm * eff_out_str
        out_nt_step = tn * out_elem_bytes
        k_in_mult = tm if in_tb else 1
        epi_nt_step = 0 if out_is_i32 else ((tn * CHANNEL_EPILOGUE_BYTES) if per_ch else 0)

        base_flags, group_size, pre_dt, grp_quant, fused = self._gemm_base_flags(sp_im2col=False)
        grp_win_b, k_step_max, _k_unit = self._k_chunk_plan(group_size)
        nt_w_bytes = _gemm_ntile_weight_bytes(int(desc.w_dtype), group_size, k_padded, self.cfg)
        k_w_step = _gemm_ntile_weight_bytes(int(desc.w_dtype), group_size, k_step_max, self.cfg)
        quant_w = _pack_quant_cfg_word(
            out_zp=0 if out_is_i32 else int(desc.out_zp),
            clamp_min=0 if out_is_i32 else int(desc.clamp_min),
            clamp_max=0 if out_is_i32 else int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=in_tb, reuse_lut=False,
        )

        in_slot, in_base = self._input_ref()
        w_slot, w_base = self._weight_ref()
        if out_is_i32:
            epi_slot, epi_base, epi_space = 0, 0, int(AddrSpaceID.RAW)
        else:
            epi_slot, epi_base = self._epilogue_ref()
            epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_slot, out_base = self._output_ref()
        in_space = self._operand_space(
            in_slot,
            onchip_bit=0 if im2col_nd else int(LAYER_SPACE_IN_ONCHIP),
            what="input",
        )
        w_space = self._space_of_slot(w_slot, "weight")
        out_space = self._operand_space(
            out_slot,
            onchip_bit=int(LAYER_SPACE_OUT_ONCHIP),
            what="output",
        )
        if fused:
            epi_rec_b = (n_padded * CHANNEL_EPILOGUE_BYTES) if per_ch else CHANNEL_EPILOGUE_BYTES
            lut_slot, lut_off = self._lut_ref(epi_rec_b)
            lut_space = self._space_of_slot(lut_slot, "lut")
        else:
            lut_slot, lut_off, lut_space = epi_slot, 0, int(AddrSpaceID.RAW)

        self._invalidate_caches()
        for nt in range(n_tiles):
            w_nt = w_base + nt * nt_w_bytes
            epi_nt = 0 if out_is_i32 else (epi_base + nt * epi_nt_step)
            for mt in range(m_tiles):
                rem_m = m_logical - mt * tm
                m_val = tm if rem_m > tm else rem_m
                if m_val <= 0 or m_val > int(hwd.HWD_FLAGS_M_VALID_MASK):
                    raise PlanEmitterError(
                        f"Layer '{self.step.name}' tile mt={mt} invalid effective M={m_val}.",
                        code="M_VALID_RANGE",
                    )
                in_m = in_base + mt * act_mt_step
                out_mn = out_base + mt * out_mt_step + nt * out_nt_step
                kw_off = 0
                for k_off in range(0, k_padded, k_step_max):
                    k_rem = k_padded - k_off
                    k_chunk = k_step_max if k_rem > k_step_max else k_rem
                    is_init = k_off == 0
                    is_out = (k_off + k_chunk) >= k_padded
                    q_flags = quant_w
                    if is_out and not out_is_i32:
                        if self._check_reuse_epi(epi_slot, epi_nt, 1):
                            q_flags |= _QUANT_REUSE_EPI
                        self._update_epi_cache(epi_slot, epi_nt, 1)
                        if fused:
                            if self._check_reuse_lut(lut_slot, lut_off):
                                q_flags |= _QUANT_REUSE_LUT
                            self._update_lut_cache(lut_slot, lut_off)
                    d_flags = (
                        base_flags
                        | (_FLAG_ACCUM_INIT if is_init else 0)
                        | (_FLAG_ACCUM_OUT if is_out else 0)
                        | _flags_m_valid_bits(m_val)
                    )
                    in_off = in_m + k_off * k_in_mult
                    w_off = w_nt + kw_off
                    relocs: list[tuple[int, int, int]] = [
                        (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, in_off),
                        (int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE), w_slot, w_off),
                    ]
                    epi_off = epi_nt if (is_out and not out_is_i32) else 0
                    out_off = out_mn if is_out else 0
                    if is_out:
                        if not out_is_i32:
                            relocs.append((int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_off))
                        relocs.append((int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, out_off))
                    if is_out and fused:
                        relocs.append((int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE), lut_slot, lut_off))
                    fields = {
                        "flags": d_flags,
                        "in_row_stride": eff_in_str,
                        "out_row_stride": eff_out_str,
                        "k_len": k_chunk,
                        "quant_cfg": q_flags,
                        "in2_base": 0,
                        "in2_stride": 0,
                        "spatial_cfg": 0,
                        "window_cfg": grp_win_b,
                        "pad_zp_cfg": 0,
                        "tile_coord": 0,
                        "addr_space_cfg": hwd.pack_addr_space_cfg(
                            in_space=in_space,
                            weight_space=w_space,
                            epi_space=epi_space if (is_out and not out_is_i32) else 0,
                            out_space=out_space if is_out else 0,
                            in2_space=0,
                            lut_space=lut_space if (is_out and fused) else 0,
                            irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                        ),
                    }
                    self._add_desc(fields, relocs, what=f"{self.step.name}.gemm")
                    kw_off += k_w_step

    def _emit_conv_spatial(
        self,
        *,
        groups: int,
        n_pad_group: int | None = None,
        in_slot: int | None = None, in_base: int | None = None,
        w_slot: int | None = None, w_base: int | None = None,
        epi_slot: int | None = None, epi_base: int | None = None,
        out_slot: int | None = None, out_base: int | None = None,
        lut_slot: int | None = None, lut_off: int | None = None,
    ) -> None:
        desc = self.desc
        per_ch = self._per_ch
        fused = self._fused_lut
        flags = self._flags
        tm, tn, tk = self.tm, self.tn, self.tk
        if in_slot is None:
            in_slot, in_base = self._input_ref()
        if w_slot is None:
            w_slot, w_base = self._weight_ref()
        if epi_slot is None:
            epi_slot, epi_base = self._epilogue_ref()
        if out_slot is None:
            out_slot, out_base = self._output_ref()
        if lut_slot is None or lut_off is None:
            if fused:
                epi_rec_b = (int(desc.n_padded) * CHANNEL_EPILOGUE_BYTES) if per_ch else CHANNEL_EPILOGUE_BYTES
                lut_slot, lut_off = self._lut_ref(epi_rec_b)
            else:
                lut_slot, lut_off = epi_slot, 0
        n_pad_g = int(desc.n_padded) if n_pad_group is None else int(n_pad_group)
        if n_pad_g % tn != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' spatial conv n_pad_group={n_pad_g} not tile_n aligned.",
                code="GEOMETRY",
            )
        kh, kw, sh, sw = _unpack_kernel_5b(desc)
        dh = (int(desc.reserved0) >> 4) & 0x0F
        dw = int(desc.reserved0) & 0x0F
        dh = dh if dh else 1
        dw = dw if dw else 1
        if (
            int(desc.in_h) <= 0 or int(desc.in_w) <= 0 or int(desc.in_c) <= 0
            or int(desc.out_h) <= 0 or int(desc.out_w) <= 0 or int(desc.out_c) <= 0
        ):
            raise PlanEmitterError(f"Layer '{self.step.name}' conv dims invalid.", code="GEOMETRY")
        if kh == 0 or kw == 0 or kh > 31 or kw > 31:
            raise PlanEmitterError(f"Layer '{self.step.name}' conv kernel {kh}x{kw} invalid.", code="GEOMETRY")
        if sh > 31 or sw > 31 or dh > 15 or dw > 15:
            raise PlanEmitterError(f"Layer '{self.step.name}' conv stride/dilation invalid.", code="GEOMETRY")
        if not _is_8bit_dtype(int(desc.in_dtype)) or not _is_8bit_dtype(self._pre_dt) or not (
            _is_8bit_dtype(int(desc.w_dtype)) or _is_4bit_dtype(int(desc.w_dtype))
        ):
            raise PlanEmitterError(f"Layer '{self.step.name}' conv dtype unsupported.", code="UNSUPPORTED_DTYPE")
        in_c_str = dl.src1_stride(desc, self.cfg)
        hw_out_str = dl.out_stride(desc, self.cfg)
        out_c_str = hw_out_str
        taps = kh * kw
        k_padded = int(desc.k_padded)
        if taps <= 0 or k_padded % (taps * tk) != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' spatial conv k_padded={k_padded} != taps*tk*c_blks.",
                code="GEOMETRY",
            )
        c_blks = (k_padded // taps) // tk
        if c_blks <= 0 or c_blks * tk * taps != k_padded:
            raise PlanEmitterError(f"Layer '{self.step.name}' spatial conv c_blks invalid.", code="GEOMETRY")
        m_logical = int(desc.out_h) * int(desc.out_w)
        if m_logical == 0 or m_logical > int(desc.m_padded):
            m_logical = int(desc.m_padded)
        m_tiles = (m_logical + tm - 1) // tm
        n_tiles = n_pad_g // tn
        out_tb = (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        out_nt_step = (tm * tn) if out_tb else tn
        n_tiles_total = int(desc.n_padded) // tn
        out_mt_step = (n_tiles_total * tm * tn) if out_tb else (tm * hw_out_str)
        eff_out_str = tn if out_tb else out_c_str
        epi_nt_step = (tn * CHANNEL_EPILOGUE_BYTES) if per_ch else 0
        base_flags, group_size, pre_dt, grp_quant, fused = self._gemm_base_flags(sp_im2col=True)
        grp_win_b, _k_step_max, _k_unit = self._k_chunk_plan(group_size)
        nt_w_bytes = _gemm_ntile_weight_bytes(int(desc.w_dtype), group_size, k_padded, self.cfg)
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        ) | _pack_win_hi_bits(kh, kw, sh, sw)
        sp_cfg = _pack_spatial_cfg(int(desc.in_w), int(desc.in_h))
        win_cfg = _pack_window_cfg_word(kh, kw, sh, sw, dh, dw, grp_win_b)
        pad_t = (int(desc.pads_packed) >> 24) & 0xFF
        pad_l = (int(desc.pads_packed) >> 16) & 0xFF
        pad_cfg = _pack_pad_zp_cfg_word(pad_t, pad_l, 0, int(desc.in_zp))
        sp_m_out = ((int(desc.in_w) * in_c_str) <= 2048) and (n_tiles > 1)
        sp_outer = m_tiles if sp_m_out else n_tiles
        sp_inner = n_tiles if sp_m_out else m_tiles
        out_w = int(desc.out_w) if int(desc.out_w) > 0 else 1

        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="input"
        )
        w_space = self._space_of_slot(w_slot, "weight")
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        lut_space = self._space_of_slot(lut_slot, "lut") if fused else int(AddrSpaceID.RAW)

        first_sp = True
        lut_loaded = False
        for outer in range(sp_outer):
            for inner in range(sp_inner):
                mt = outer if sp_m_out else inner
                nt = inner if sp_m_out else outer
                m0 = mt * tm
                rem_m = m_logical - m0
                m_val = tm if rem_m > tm else rem_m
                if m_val <= 0 or m_val > int(hwd.HWD_FLAGS_M_VALID_MASK):
                    raise PlanEmitterError(
                        f"Layer '{self.step.name}' conv tile ({mt},{nt}) invalid M={m_val}.",
                        code="M_VALID_RANGE",
                    )
                oh0 = m0 // out_w
                ow0 = m0 - oh0 * out_w
                q_flags = quant_w
                if first_sp:
                    q_flags |= _QUANT_SP_CACHE_RESET  # SP_CACHE_RESET
                if (not sp_m_out and inner > 0) or ((not per_ch) and (not first_sp)):
                    q_flags |= _QUANT_REUSE_EPI  # REUSE_EPI
                first_sp = False
                if fused:
                    if lut_loaded:
                        q_flags |= _QUANT_REUSE_LUT  # REUSE_LUT
                    else:
                        lut_loaded = True
                w_off = w_base + nt * nt_w_bytes
                epi_off = epi_base + nt * epi_nt_step
                out_off = out_base + mt * out_mt_step + nt * out_nt_step
                d_flags = (
                    base_flags
                    | _FLAG_ACCUM_INIT
                    | _FLAG_ACCUM_OUT
                    | _flags_m_valid_bits(m_val)
                )
                relocs: list[tuple[int, int, int]] = [
                    (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, in_base),
                    (int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE), w_slot, w_off),
                    (int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_off),
                    (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, out_off),
                ]
                if fused:
                    relocs.append((int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE), lut_slot, lut_off))
                fields = {
                    "flags": d_flags,
                    "in_row_stride": in_c_str,
                    "out_row_stride": eff_out_str,
                    "k_len": k_padded,
                    "quant_cfg": q_flags,
                    "in2_base": _pack_in2_base(c_blks, ow0),
                    "in2_stride": 0,
                    "spatial_cfg": sp_cfg,
                    "window_cfg": win_cfg,
                    "pad_zp_cfg": pad_cfg,
                    "tile_coord": _pack_tile_coord(oh0, out_w),
                    "addr_space_cfg": hwd.pack_addr_space_cfg(
                        in_space=in_space, weight_space=w_space,
                        epi_space=epi_space, out_space=out_space,
                        in2_space=0,
                        lut_space=lut_space if fused else 0,
                        irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                    ),
                }
                self._add_desc(fields, relocs, what=f"{self.step.name}.conv_spatial")

    def _emit_gemm_group_raw(
        self,
        *,
        groups: int,
        n_pad_group: int,
        in_slot: int, in_base: int,
        w_slot: int, w_base: int,
        epi_slot: int, epi_base: int,
        out_slot: int, out_base: int,
        lut_slot: int, lut_off: int,
    ) -> None:
        """Runner ``runner_emit_gemm_group_raw`` non-spatial path (TILE_BLOCKED_OUT / grouped)."""
        desc = self.desc
        per_ch = self._per_ch
        fused = self._fused_lut
        flags = self._flags
        tm, tn, tk = self.tm, self.tn, self.tk
        k_padded = int(desc.k_padded)
        if k_padded <= 0 or (k_padded % tk) != 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' invalid k_padded={k_padded}.", code="GEOMETRY")
        m_logical = int(desc.out_h) * int(desc.out_w)
        if m_logical == 0 or m_logical > int(desc.m_padded):
            m_logical = int(desc.m_padded)
        m_tiles = (m_logical + tm - 1) // tm
        if n_pad_group % tn != 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' n_pad_group={n_pad_group} not tile_n aligned.", code="GEOMETRY")
        n_tiles = n_pad_group // tn
        sp_im2col = (flags & int(LayerFlags.SPATIAL_IM2COL)) != 0
        im2col_nd = (flags & int(LayerFlags.IM2COL_NEEDED)) != 0
        in_tb = (not sp_im2col) and (not im2col_nd) and ((flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0)
        out_tb = (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        hw_out_str = dl.out_stride(desc, self.cfg)
        if im2col_nd:
            eff_in_str = k_padded
            act_mt_step = tm * k_padded
        elif in_tb:
            eff_in_str = tk
            act_mt_step = tm * k_padded
        else:
            eff_in_str = dl.src1_stride(desc, self.cfg)
            act_mt_step = tm * eff_in_str
        eff_out_str = tn if out_tb else hw_out_str
        n_tiles_total = int(desc.n_padded) // tn
        out_mt_step = (n_tiles_total * tm * tn) if out_tb else (tm * hw_out_str)
        out_nt_step = (tm * tn) if out_tb else tn
        k_in_mult = tm if in_tb else 1
        epi_nt_step = (tn * CHANNEL_EPILOGUE_BYTES) if per_ch else 0
        base_flags, group_size, pre_dt, grp_quant, fused = self._gemm_base_flags(sp_im2col=sp_im2col)
        grp_win_b, k_step_max, _k_unit = self._k_chunk_plan(group_size)
        nt_w_bytes = _gemm_ntile_weight_bytes(int(desc.w_dtype), group_size, k_padded, self.cfg)
        k_w_step = _gemm_ntile_weight_bytes(int(desc.w_dtype), group_size, k_step_max, self.cfg)
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=in_tb, reuse_lut=False,
        )
        in_space = self._operand_space(
            in_slot,
            onchip_bit=0 if im2col_nd else int(LAYER_SPACE_IN_ONCHIP),
            what="input",
        )
        w_space = self._space_of_slot(w_slot, "weight")
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        lut_space = self._space_of_slot(lut_slot, "lut") if fused else int(AddrSpaceID.RAW)

        self._invalidate_caches()
        first_mk = True
        lut_loaded = False
        for nt in range(n_tiles):
            w_nt = w_base + nt * nt_w_bytes
            epi_nt = epi_base + nt * epi_nt_step
            for mt in range(m_tiles):
                rem_m = m_logical - mt * tm
                m_val = tm if rem_m > tm else rem_m
                if m_val <= 0 or m_val > int(hwd.HWD_FLAGS_M_VALID_MASK):
                    raise PlanEmitterError(
                        f"Layer '{self.step.name}' GEMM tile ({mt},{nt}) invalid M={m_val}.",
                        code="M_VALID_RANGE",
                    )
                in_m = in_base + mt * act_mt_step
                out_mn = out_base + mt * out_mt_step + nt * out_nt_step
                kw_off = 0
                for k_off in range(0, k_padded, k_step_max):
                    k_rem = k_padded - k_off
                    k_chunk = k_step_max if k_rem > k_step_max else k_rem
                    is_init = k_off == 0
                    is_out = (k_off + k_chunk) >= k_padded
                    q_flags = quant_w
                    if is_out:
                        if mt > 0 or ((not per_ch) and (not first_mk)):
                            q_flags |= _QUANT_REUSE_EPI
                        first_mk = False
                        if fused:
                            if lut_loaded:
                                q_flags |= _QUANT_REUSE_LUT
                            else:
                                lut_loaded = True
                    d_flags = (
                        base_flags
                        | (_FLAG_ACCUM_INIT if is_init else 0)
                        | (_FLAG_ACCUM_OUT if is_out else 0)
                        | _flags_m_valid_bits(m_val)
                    )
                    in_off = in_m + k_off * k_in_mult
                    w_off = w_nt + kw_off
                    relocs: list[tuple[int, int, int]] = [
                        (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, in_off),
                        (int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE), w_slot, w_off),
                    ]
                    epi_off = epi_nt if is_out else 0
                    out_off = out_mn if is_out else 0
                    if is_out:
                        relocs.append((int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_off))
                        relocs.append((int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, out_off))
                    if is_out and fused:
                        relocs.append((int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE), lut_slot, lut_off))
                    fields = {
                        "flags": d_flags,
                        "in_row_stride": eff_in_str,
                        "out_row_stride": eff_out_str,
                        "k_len": k_chunk,
                        "quant_cfg": q_flags,
                        "in2_base": 0,
                        "in2_stride": 0,
                        "spatial_cfg": 0,
                        "window_cfg": grp_win_b,
                        "pad_zp_cfg": 0,
                        "tile_coord": 0,
                        "addr_space_cfg": hwd.pack_addr_space_cfg(
                            in_space=in_space, weight_space=w_space,
                            epi_space=epi_space if is_out else 0,
                            out_space=out_space if is_out else 0,
                            in2_space=0,
                            lut_space=lut_space if (is_out and fused) else 0,
                            irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                        ),
                    }
                    self._add_desc(fields, relocs, what=f"{self.step.name}.gemm_group")
                    kw_off += k_w_step

    # ------------------------------------------------------------------------------------------
    # DEPTHWISE_CONV2D
    # ------------------------------------------------------------------------------------------

    def _emit_dwconv(self) -> None:
        desc = self.desc
        tm, tn = self.tm, self.tn
        per_ch = self._per_ch
        fused = self._fused_lut
        asym = self._asym_wzp
        pre_dt = self._pre_dt
        kh, kw, sh, sw = _unpack_kernel_5b(desc)
        dh = (int(desc.reserved0) >> 4) & 0x0F
        dw = int(desc.reserved0) & 0x0F
        dh = dh if dh else 1
        dw = dw if dw else 1
        if (
            int(desc.in_h) <= 0 or int(desc.in_w) <= 0 or int(desc.out_c) <= 0
            or int(desc.out_h) <= 0 or int(desc.out_w) <= 0 or kh == 0 or kw == 0
            or kh > 31 or kw > 31 or sh > 31 or sw > 31 or dh > 15 or dw > 15
        ):
            raise PlanEmitterError(f"Layer '{self.step.name}' DWConv shape invalid.", code="GEOMETRY")
        if not (_is_8bit_dtype(int(desc.in_dtype)) and _is_8bit_dtype(int(desc.w_dtype)) and _is_8bit_dtype(pre_dt)):
            raise PlanEmitterError(f"Layer '{self.step.name}' DWConv dtype unsupported.", code="UNSUPPORTED_DTYPE")
        n_padded = dl.align_up_bytes(int(desc.out_c), tn)
        in_c_str = dl.src1_stride(desc, self.cfg)
        hw_out_str = dl.out_stride(desc, self.cfg)
        out_c_str = hw_out_str
        m_logical = int(desc.out_h) * int(desc.out_w)
        if m_logical == 0 or m_logical > int(desc.m_padded):
            m_logical = int(desc.m_padded)
        m_tiles = (m_logical + tm - 1) // tm
        n_tiles = n_padded // tn
        w_nt_step = kh * kw * tn
        epi_nt_step = (tn * CHANNEL_EPILOGUE_BYTES) if per_ch else 0
        base_flags = _pack_flags_word(
            accum_init=True, accum_out=True, per_channel=per_ch,
            op_mode=int(HWOpMode.DW_CONV),
            in_dtype=int(desc.in_dtype), w_dtype=int(desc.w_dtype), m_valid=0,
            out_dtype=pre_dt, fused_lut=fused, asym_w_zp=asym,
            modifier_flag=False, spatial_im2col=False,
        )
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        ) | _pack_win_hi_bits(kh, kw, sh, sw)
        sp_cfg = _pack_spatial_cfg(int(desc.in_w), int(desc.in_h))
        win_cfg = _pack_window_cfg_word(kh, kw, sh, sw, dh, dw, 0)
        pad_t = (int(desc.pads_packed) >> 24) & 0xFF
        pad_l = (int(desc.pads_packed) >> 16) & 0xFF
        pad_cfg = _pack_pad_zp_cfg_word(pad_t, pad_l, 0, int(desc.in_zp))
        in_slot, in_base = self._input_ref()
        w_slot, w_base = self._weight_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        if fused:
            epi_rec_b = (n_padded * CHANNEL_EPILOGUE_BYTES) if per_ch else CHANNEL_EPILOGUE_BYTES
            lut_slot, lut_off = self._lut_ref(epi_rec_b)
            lut_space = self._space_of_slot(lut_slot, "lut")
        else:
            lut_slot, lut_off, lut_space = epi_slot, 0, int(AddrSpaceID.RAW)
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="input"
        )
        w_space = self._space_of_slot(w_slot, "weight")
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        out_w = int(desc.out_w) if int(desc.out_w) > 0 else 1
        self._invalidate_caches()
        for nt in range(n_tiles):
            in_nt = in_base + nt * tn
            w_nt = w_base + nt * w_nt_step
            epi_nt = epi_base + nt * epi_nt_step
            for mt in range(m_tiles):
                m0 = mt * tm
                rem_m = m_logical - m0
                m_val = tm if rem_m > tm else rem_m
                if m_val <= 0 or m_val > int(hwd.HWD_FLAGS_M_VALID_MASK):
                    raise PlanEmitterError(
                        f"Layer '{self.step.name}' DWConv tile ({mt},{nt}) invalid M={m_val}.",
                        code="M_VALID_RANGE",
                    )
                oh0 = m0 // out_w
                ow0 = m0 - oh0 * out_w
                out_mn = out_base + m0 * out_c_str + nt * tn
                q_flags = quant_w
                if nt == 0 and mt == 0:
                    q_flags |= _QUANT_SP_CACHE_RESET
                if self._check_reuse_epi(epi_slot, epi_nt, 1):
                    q_flags |= _QUANT_REUSE_EPI
                self._update_epi_cache(epi_slot, epi_nt, 1)
                if fused:
                    if self._check_reuse_lut(lut_slot, lut_off):
                        q_flags |= _QUANT_REUSE_LUT
                    self._update_lut_cache(lut_slot, lut_off)
                relocs: list[tuple[int, int, int]] = [
                    (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, in_nt),
                    (int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE), w_slot, w_nt),
                    (int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_nt),
                    (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, out_mn),
                ]
                if fused:
                    relocs.append((int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE), lut_slot, lut_off))
                fields = {
                    "flags": base_flags | _flags_m_valid_bits(m_val),
                    "in_row_stride": in_c_str,
                    "out_row_stride": out_c_str,
                    "k_len": tn,
                    "quant_cfg": q_flags,
                    "in2_base": _pack_in2_base(0, ow0),
                    "in2_stride": 0,
                    "spatial_cfg": sp_cfg,
                    "window_cfg": win_cfg,
                    "pad_zp_cfg": pad_cfg,
                    "tile_coord": _pack_tile_coord(oh0, out_w),
                    "addr_space_cfg": hwd.pack_addr_space_cfg(
                        in_space=in_space, weight_space=w_space,
                        epi_space=epi_space, out_space=out_space,
                        in2_space=0, lut_space=lut_space if fused else 0,
                        irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                    ),
                }
                self._add_desc(fields, relocs, what=f"{self.step.name}.dwconv")

    # ------------------------------------------------------------------------------------------
    # Pool2D / Global Pool
    # ------------------------------------------------------------------------------------------

    def _emit_pool(self) -> None:
        desc = self.desc
        tm, tn = self.tm, self.tn
        fused = self._fused_lut
        pre_dt = self._pre_dt
        op = self._op
        kh, kw, sh, sw = _unpack_kernel_5b(desc)
        r1_lo = int(desc.reserved1) & 0x0F
        has_epi = (r1_lo != 0) or (int(desc.reserved0) == 1 and r1_lo == 0)
        is_avg = op in (int(OpType.AVGPOOL2D), int(OpType.GLOBAL_AVGPOOL2D))
        is_global = op in (int(OpType.GLOBAL_AVGPOOL2D), int(OpType.GLOBAL_MAXPOOL2D))
        bypass = (not is_avg) and (not has_epi)
        exclude_pad = (op == int(OpType.AVGPOOL2D)) and ((int(desc.reserved5) & SUBFLAG_POOL_EXCLUDE_PAD) != 0)
        if (
            int(desc.in_h) <= 0 or int(desc.in_w) <= 0 or int(desc.out_c) <= 0
            or int(desc.out_h) <= 0 or int(desc.out_w) <= 0
        ):
            raise PlanEmitterError(f"Layer '{self.step.name}' pool dims invalid.", code="GEOMETRY")
        if not is_global and (kh == 0 or kw == 0 or kh > 31 or kw > 31):
            raise PlanEmitterError(f"Layer '{self.step.name}' pool kernel invalid.", code="GEOMETRY")
        if sh > 31 or sw > 31:
            raise PlanEmitterError(f"Layer '{self.step.name}' pool stride invalid.", code="GEOMETRY")
        if not (_is_8bit_dtype(int(desc.in_dtype)) and _is_8bit_dtype(pre_dt)):
            raise PlanEmitterError(f"Layer '{self.step.name}' pool dtype unsupported.", code="UNSUPPORTED_DTYPE")
        hw_op = int(HWOpMode.AVGPOOL if is_avg else HWOpMode.MAXPOOL)
        aux_b = 0
        if is_global:
            aux_b |= int(SPATIAL_AUX_GLOBAL_POOL)
        if is_avg:
            if not is_global and exclude_pad:
                aux_b |= int(SPATIAL_AUX_EXCLUDE_PAD)
        elif bypass:
            aux_b |= int(SPATIAL_AUX_POOL_BYPASS)
        n_padded = dl.align_up_bytes(int(desc.out_c), tn)
        in_c_str = dl.src1_stride(desc, self.cfg)
        hw_out_str = dl.out_stride(desc, self.cfg)
        out_c_str = hw_out_str
        m_logical = int(desc.out_h) * int(desc.out_w)
        if m_logical == 0 or m_logical > int(desc.m_padded):
            m_logical = int(desc.m_padded)
        m_tiles = (m_logical + tm - 1) // tm
        n_tiles = n_padded // tn
        base_flags = _pack_flags_word(
            accum_init=True, accum_out=True, per_channel=False,
            op_mode=hw_op,
            in_dtype=int(desc.in_dtype), w_dtype=int(DType.INT8), m_valid=0,
            out_dtype=pre_dt, fused_lut=fused, asym_w_zp=False,
            modifier_flag=False, spatial_im2col=False,
        )
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        ) | _pack_win_hi_bits(0 if is_global else kh, 0 if is_global else kw, sh, sw)
        sp_cfg = _pack_spatial_cfg(int(desc.in_w), int(desc.in_h))
        win_cfg = _pack_window_cfg_word(kh, kw, sh, sw, 1, 1, aux_b)
        pad_t = (int(desc.pads_packed) >> 24) & 0xFF
        pad_l = (int(desc.pads_packed) >> 16) & 0xFF
        pad_cfg = _pack_pad_zp_cfg_word(pad_t, pad_l, 0, int(desc.in_zp))
        in_slot, in_base = self._input_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        if fused:
            epi_rec_b = 0 if bypass else CHANNEL_EPILOGUE_BYTES
            lut_slot, lut_off = self._lut_ref(epi_rec_b)
            lut_space = self._space_of_slot(lut_slot, "lut")
        else:
            lut_slot, lut_off, lut_space = epi_slot, 0, int(AddrSpaceID.RAW)
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="input"
        )
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        out_w = int(desc.out_w) if int(desc.out_w) > 0 else 1
        self._invalidate_caches()
        for nt in range(n_tiles):
            in_nt = in_base + nt * tn
            for mt in range(m_tiles):
                m0 = mt * tm
                rem_m = m_logical - m0
                m_val = tm if rem_m > tm else rem_m
                if m_val <= 0 or m_val > int(hwd.HWD_FLAGS_M_VALID_MASK):
                    raise PlanEmitterError(
                        f"Layer '{self.step.name}' pool tile ({mt},{nt}) invalid M={m_val}.",
                        code="M_VALID_RANGE",
                    )
                oh0 = m0 // out_w
                ow0 = m0 - oh0 * out_w
                out_mn = out_base + m0 * out_c_str + nt * tn
                q_flags = quant_w
                if nt == 0 and mt == 0:
                    q_flags |= _QUANT_SP_CACHE_RESET
                if not bypass:
                    if self._check_reuse_epi(epi_slot, epi_base, 1):
                        q_flags |= _QUANT_REUSE_EPI
                    self._update_epi_cache(epi_slot, epi_base, 1)
                if fused:
                    if self._check_reuse_lut(lut_slot, lut_off):
                        q_flags |= _QUANT_REUSE_LUT
                    self._update_lut_cache(lut_slot, lut_off)
                relocs: list[tuple[int, int, int]] = [
                    (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, in_nt),
                    (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, out_mn),
                ]
                if not bypass:
                    relocs.append((int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_base))
                if fused:
                    relocs.append((int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE), lut_slot, lut_off))
                fields = {
                    "flags": base_flags | _flags_m_valid_bits(m_val),
                    "in_row_stride": in_c_str,
                    "out_row_stride": out_c_str,
                    "k_len": tn,
                    "quant_cfg": q_flags,
                    "in2_base": _pack_in2_base(0, ow0),
                    "in2_stride": 0,
                    "spatial_cfg": sp_cfg,
                    "window_cfg": win_cfg,
                    "pad_zp_cfg": pad_cfg,
                    "tile_coord": _pack_tile_coord(oh0, out_w),
                    "addr_space_cfg": hwd.pack_addr_space_cfg(
                        in_space=in_space, weight_space=0,
                        epi_space=0 if bypass else epi_space,
                        out_space=out_space, in2_space=0,
                        lut_space=lut_space if fused else 0,
                        irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                    ),
                }
                self._add_desc(fields, relocs, what=f"{self.step.name}.pool")

    # ------------------------------------------------------------------------------------------
    # BATCHED_MATMUL
    # ------------------------------------------------------------------------------------------

    def _emit_bmm(self) -> None:
        desc = self.desc
        tm, tn, tk = self.tm, self.tn, self.tk
        flags = self._flags
        per_ch = self._per_ch
        fused = self._fused_lut
        pre_dt = self._pre_dt
        batch, m_per = dl.bmm_dims(desc)
        n = int(desc.out_c)
        k = int(desc.in_c)
        if m_per <= 0 or n <= 0 or k <= 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' BMM dims invalid.", code="GEOMETRY")
        in_dtype = int(desc.in_dtype)
        b_dtype = int(_in2_dtype_code(desc))
        if not (_is_8bit_dtype(in_dtype) and _is_8bit_dtype(b_dtype) and _is_8bit_dtype(pre_dt)):
            raise PlanEmitterError(f"Layer '{self.step.name}' BMM dtype unsupported.", code="UNSUPPORTED_DTYPE")
        trans_b = (flags & int(LayerFlags.TRANSPOSE_B)) != 0
        broadcast_b = (flags & int(LayerFlags.BROADCAST_IN2)) != 0
        kv_rep = int(desc.kernel_packed) if int(desc.kernel_packed) > 1 else 1
        a_row_str = dl.src1_stride(desc, self.cfg)
        b_row_str = dl.src2_stride(desc, self.cfg)
        out_row_str = dl.out_stride(desc, self.cfg)
        if a_row_str <= 0 or b_row_str <= 0 or out_row_str <= 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' BMM row stride invalid.", code="GEOMETRY")
        s1_m1_str = dl.align_up_bytes(a_row_str, self.dma_bytes)
        k_padded = dl.align_up_bytes(k, tk)
        n_padded = dl.align_up_bytes(n, tn)
        if k_padded != int(desc.k_padded):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' BMM k_padded {desc.k_padded} != {k_padded}.", code="GEOMETRY"
            )
        if n_padded != int(desc.n_padded):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' BMM n_padded {desc.n_padded} != {n_padded}.", code="GEOMETRY"
            )
        m_tiles = (m_per + tm - 1) // tm
        n_tiles = n_padded // tn
        # Runner sets `b_batch_stride_bytes = b_rows * s2_str` with logical
        # `b_rows = transpose_b ? out_c : in_c` (not padded N/K).
        b_rows = int(desc.out_c) if trans_b else int(desc.in_c)
        a_b_str = m_per * a_row_str
        b_b_str = b_rows * b_row_str
        out_b_str = m_per * out_row_str
        k_step_max = (self.max_k_chunk // tk) * tk
        if k_step_max < tk:
            k_step_max = tk
        epi_nt_step = (tn * CHANNEL_EPILOGUE_BYTES) if per_ch else 0
        pad_zp_word = _pack_pad_zp_cfg_word(0, 0, int(desc.reserved2), int(desc.in_zp))
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=per_ch,
            op_mode=int(HWOpMode.BMM_DYN),
            in_dtype=in_dtype, w_dtype=b_dtype, m_valid=0,
            out_dtype=pre_dt, fused_lut=fused, asym_w_zp=False,
            modifier_flag=trans_b, spatial_im2col=False,
        )
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        )
        a_slot, a_base = self._input_ref()
        b_slot, b_base = self._input2_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        if fused:
            epi_rec_b = (n_padded * CHANNEL_EPILOGUE_BYTES) if per_ch else CHANNEL_EPILOGUE_BYTES
            lut_slot, lut_off = self._lut_ref(epi_rec_b)
            lut_space = self._space_of_slot(lut_slot, "lut")
        else:
            lut_slot, lut_off, lut_space = epi_slot, 0, int(AddrSpaceID.RAW)
        a_space = self._operand_space(
            a_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="bmm A"
        )
        b_space = self._operand_space(
            b_slot, onchip_bit=int(LAYER_SPACE_IN2_ONCHIP), what="bmm B"
        )
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        epi_mode = 1 if per_ch else 2  # STD / BMM_SCALAR
        self._invalidate_caches()
        for bi in range(batch):
            b_head = 0 if broadcast_b else (bi // kv_rep if kv_rep > 1 else bi)
            a_mat = a_base + bi * a_b_str
            b_mat = b_base + b_head * b_b_str
            c_mat = out_base + bi * out_b_str
            for nt in range(n_tiles):
                rem_n = n - nt * tn if n > nt * tn else 0
                n_val = rem_n if rem_n < tn else 0
                epi_nt = epi_base + nt * epi_nt_step
                for mt in range(m_tiles):
                    rem_m = m_per - mt * tm
                    m_val = tm if rem_m > tm else rem_m
                    if m_val <= 0 or m_val > int(hwd.HWD_FLAGS_M_VALID_MASK):
                        raise PlanEmitterError(
                            f"Layer '{self.step.name}' BMM tile ({bi},{mt},{nt}) invalid M={m_val}.",
                            code="M_VALID_RANGE",
                        )
                    m_field = 0 if m_val == tm else int(m_val)
                    in_str = a_row_str if m_val > 1 else s1_m1_str
                    c_tile = c_mat + mt * tm * out_row_str + nt * tn
                    for k_off in range(0, k_padded, k_step_max):
                        k_rem = k_padded - k_off
                        k_chunk = k_step_max if k_rem > k_step_max else k_rem
                        is_init = k_off == 0
                        is_out = (k_off + k_chunk) >= k_padded
                        if k < k_off + k_chunk:
                            k_val = (k - k_off) if k > k_off else 0
                        else:
                            k_val = 0
                        a_tile = a_mat + mt * tm * a_row_str + k_off
                        if trans_b:
                            b_tile = b_mat + nt * tn * b_row_str + k_off
                        else:
                            b_tile = b_mat + k_off * b_row_str + nt * tn
                        q_flags = quant_w
                        if is_out:
                            if self._check_reuse_epi(epi_slot, epi_nt, epi_mode):
                                q_flags |= _QUANT_REUSE_EPI
                            self._update_epi_cache(epi_slot, epi_nt, epi_mode)
                            if fused:
                                if self._check_reuse_lut(lut_slot, lut_off):
                                    q_flags |= _QUANT_REUSE_LUT
                                self._update_lut_cache(lut_slot, lut_off)
                        d_flags = (
                            base_flags
                            | _flags_m_valid_bits(m_field)
                            | (_FLAG_ACCUM_INIT if is_init else 0)
                            | (_FLAG_ACCUM_OUT if is_out else 0)
                        )
                        relocs: list[tuple[int, int, int]] = [
                            (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), a_slot, a_tile),
                            (int(pp.HW_TILE_DESC_OFFSET_IN2_BASE), b_slot, b_tile),
                        ]
                        if is_out:
                            relocs.append((int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_nt))
                            relocs.append((int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, c_tile))
                            if fused:
                                relocs.append((int(pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE), lut_slot, lut_off))
                        fields = {
                            "flags": d_flags,
                            "in_row_stride": in_str,
                            "out_row_stride": out_row_str,
                            "k_len": k_chunk,
                            "quant_cfg": q_flags,
                            "in2_base": 0,
                            "in2_stride": b_row_str,
                            "spatial_cfg": _pack_spatial_cfg(k_val, 0),
                            "window_cfg": 0,
                            "pad_zp_cfg": pad_zp_word,
                            "tile_coord": _pack_tile_coord_req_n(n_val),
                            "addr_space_cfg": hwd.pack_addr_space_cfg(
                                in_space=a_space,
                                weight_space=lut_space if (is_out and fused) else 0,
                                epi_space=epi_space if is_out else 0,
                                out_space=out_space if is_out else 0,
                                in2_space=b_space,
                                lut_space=0,
                                irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                            ),
                        }
                        self._add_desc(fields, relocs, what=f"{self.step.name}.bmm")

    # ------------------------------------------------------------------------------------------
    # TRANSPOSE_2D (MAT2D native + SWAP_MID DMA path)
    # ------------------------------------------------------------------------------------------

    def _emit_transpose(self) -> None:
        desc = self.desc
        subop = int(desc.reserved0) & 0xFF
        _require_transpose_dims(desc)
        hw_str = dl.out_stride(desc, self.cfg)
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="input"
        )
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        if subop == TRANSPOSE_SUBOP_MAT2D:
            tm, tn = self.tm, self.tn
            batch, _in_rows, _out_rows = _require_transpose_dims(desc)
            m = int(desc.out_c)
            n = int(desc.in_c)
            m_tiles = (m + tm - 1) // tm
            n_tiles = (n + tn - 1) // tn
            in_str = s1_str if s1_str != 0 else dl.align_up_bytes(n, self.dma_bytes)
            out_str = hw_str
            dtype = int(desc.in_dtype)
            if not _is_8bit_dtype(dtype):
                raise PlanEmitterError(f"Layer '{self.step.name}' transpose dtype unsupported.", code="UNSUPPORTED_DTYPE")
            in_b_str = m * in_str
            out_b_str = n * out_str
            base_flags = _pack_flags_word(
                accum_init=False, accum_out=False, per_channel=False,
                op_mode=int(HWOpMode.TRANSPOSE_2D),
                in_dtype=dtype, w_dtype=int(DType.INT8), m_valid=0,
                out_dtype=dtype, fused_lut=False, asym_w_zp=False,
                modifier_flag=False, spatial_im2col=False,
            )
            pad_w = _pack_pad_zp_cfg_word(0, 0, 0, int(desc.in_zp))
            for bi in range(batch):
                b_src = in_base + bi * in_b_str
                b_dst = out_base + bi * out_b_str
                for nt in range(n_tiles):
                    rem_n = n - nt * tn
                    eff_n = rem_n if rem_n < tn else 0
                    dst_nt = b_dst + nt * tn * out_str
                    for mt in range(m_tiles):
                        rem_m = m - mt * tm
                        eff_m = rem_m if rem_m < tm else 0
                        src_off = b_src + mt * tm * in_str + nt * tn
                        dst_off = dst_nt + mt * tm
                        d_flags = base_flags | _flags_m_valid_bits(eff_m)
                        relocs = [
                            (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, src_off),
                            (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, dst_off),
                        ]
                        fields = {
                            "flags": d_flags,
                            "in_row_stride": in_str,
                            "out_row_stride": out_str,
                            "k_len": 0,
                            "quant_cfg": 0,
                            "in2_base": 0,
                            "in2_stride": 0,
                            "spatial_cfg": 0,
                            "window_cfg": 0,
                            "pad_zp_cfg": pad_w,
                            "tile_coord": _pack_tile_coord_req_n(eff_n),
                            "addr_space_cfg": hwd.pack_addr_space_cfg(
                                in_space=in_space, weight_space=0, epi_space=0,
                                out_space=out_space, in2_space=0, lut_space=0,
                                irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                            ),
                        }
                        self._add_desc(fields, relocs, what=f"{self.step.name}.transpose_mat2d")
            return
        if subop == TRANSPOSE_SUBOP_SWAP_MID:
            batch, in_rows, out_rows = _require_transpose_dims(desc)
            d1 = int(desc.out_w)
            d2 = int(desc.in_w)
            row_bytes = dl.align_up_bytes(int(desc.in_c), self.dma_bytes)
            for bi in range(batch):
                b_src = in_base + bi * in_rows * s1_str
                b_dst = out_base + bi * out_rows * dst_str
                if d1 <= d2:
                    for i1 in range(d1):
                        self._emit_dma_copy_2d(
                            src_slot=in_slot,
                            src_base=b_src + i1 * d2 * s1_str,
                            dst_slot=out_slot,
                            dst_base=b_dst + i1 * dst_str,
                            num_rows=d2,
                            row_bytes=row_bytes,
                            src_stride=s1_str,
                            dst_stride=d1 * dst_str,
                            what=f"{self.step.name}.transpose_swap",
                        )
                else:
                    for i2 in range(d2):
                        self._emit_dma_copy_2d(
                            src_slot=in_slot,
                            src_base=b_src + i2 * s1_str,
                            dst_slot=out_slot,
                            dst_base=b_dst + i2 * d1 * dst_str,
                            num_rows=d1,
                            row_bytes=row_bytes,
                            src_stride=d2 * s1_str,
                            dst_stride=dst_str,
                            what=f"{self.step.name}.transpose_swap",
                        )
            return
        raise PlanEmitterError(
            f"Layer '{self.step.name}' unsupported transpose subop {subop}.", code="UNSUPPORTED_TRANSPOSE_SUBOP"
        )

    # ------------------------------------------------------------------------------------------
    # ELEMWISE_ADD / ELEMWISE_MUL
    # ------------------------------------------------------------------------------------------

    def _emit_elemwise(self) -> None:
        desc = self.desc
        op = self._op
        flags = self._flags
        fused = self._fused_lut
        pre_dt = self._pre_dt
        is_mul = op == int(OpType.ELEMWISE_MUL)
        bcast = (flags & int(LayerFlags.BROADCAST_IN2)) != 0
        m_rows = int(desc.out_h) * int(desc.out_w)
        s1_str = dl.src1_stride(desc, self.cfg)
        s2_str = dl.src2_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        in_tb = (flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0
        out_tb = (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        flat = ((int(desc.reserved5) & SUBFLAG_FLAT_STREAM) != 0) or (
            (not bcast)
            and (flags & (
                int(LayerFlags.STRIDED_IN) | int(LayerFlags.STRIDED_OUT)
                | int(LayerFlags.PAD64_IN) | int(LayerFlags.PAD64_OUT)
            )) == 0
            and (int(desc.reserved5) & SUBFLAG_STRIDED_IN2) == 0
            and (int(desc.reserved0) & R0_PAD64_IN2) == 0
            and (int(desc.out_c) % self.dma_bytes) != 0
        )
        if in_tb or out_tb:
            if not (in_tb and out_tb):
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' elemwise requires both TILE_BLOCKED_IN and TILE_BLOCKED_OUT.",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            if bcast:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' elemwise broadcast_in2 forbids TILE_BLOCKED.",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            if int(desc.out_c) <= 0 or (int(desc.out_c) % self.tn) != 0:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' elemwise TILE_BLOCKED requires out_c ({int(desc.out_c)}) "
                    f"divisible by tile_n ({self.tn}).",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            m_tiles = (m_rows + self.tm - 1) // self.tm
            n_tiles = int(desc.out_c) // self.tn
            tot = m_tiles * n_tiles * self.tm * self.tk
            if tot <= 0 or (tot % self.dma_bytes) != 0:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' elemwise TILE_BLOCKED span {tot} is not DMA-aligned.",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            num_rows = 1
            channels = tot
            in1_stride = in2_stride = out_stride = tot
        elif flat:
            tot = dl.align_up_bytes(m_rows * int(desc.out_c), self.dma_bytes)
            num_rows = 1
            channels = tot
            in1_stride = in2_stride = out_stride = tot
        else:
            num_rows = m_rows
            channels = int(desc.out_c)
            in1_stride = s1_str
            in2_stride = s2_str
            out_stride = dst_str
        if channels <= 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' elemwise channels=0.", code="INVALID_GEOMETRY")
        if not (
            _is_8bit_dtype(int(desc.in_dtype))
            and _is_8bit_dtype(int(_in2_dtype_code(desc)))
            and _is_8bit_dtype(pre_dt)
        ):
            raise PlanEmitterError(f"Layer '{self.step.name}' elemwise dtype unsupported.", code="UNSUPPORTED_DTYPE")
        row_bytes = dl.align_up_bytes(channels, self.dma_bytes)
        s1 = in1_stride if in1_stride != 0 else row_bytes
        s2 = in2_stride if in2_stride != 0 else row_bytes
        d_str = out_stride if out_stride != 0 else row_bytes
        hw_op = int(HWOpMode.ELEMWISE_MUL if is_mul else HWOpMode.ELEMWISE_ADD)
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=hw_op,
            in_dtype=int(desc.in_dtype), w_dtype=int(_in2_dtype_code(desc)), m_valid=0,
            out_dtype=pre_dt, fused_lut=fused, asym_w_zp=False,
            modifier_flag=bcast, spatial_im2col=False,
        )
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=pre_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        )
        pad_zp = _pack_pad_zp_cfg_word(0, 0, int(desc.reserved2), int(desc.in_zp))
        in_slot, in_base = self._input_ref()
        in2_slot, in2_base = self._input2_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="in1"
        )
        in2_space = self._operand_space(
            in2_slot, onchip_bit=int(LAYER_SPACE_IN2_ONCHIP), what="in2"
        )
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        self._invalidate_caches()
        r0 = 0
        while r0 < num_rows:
            r_chunk = min(CMD_MAX_STREAM_ROWS, num_rows - r0)
            src1 = in_base + r0 * s1
            src2 = in2_base + (0 if bcast else r0 * s2)
            dst = out_base + r0 * d_str
            q_flags = quant_w
            if self._check_reuse_epi(epi_slot, epi_base, 3):  # POINTWISE
                q_flags |= _QUANT_REUSE_EPI
            self._update_epi_cache(epi_slot, epi_base, 3)
            if fused:
                if self._check_reuse_lut(epi_slot, epi_base):
                    q_flags |= _QUANT_REUSE_LUT
                self._update_lut_cache(epi_slot, epi_base)
            relocs = [
                (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, src1),
                (int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_base),
                (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, dst),
                (int(pp.HW_TILE_DESC_OFFSET_IN2_BASE), in2_slot, src2),
            ]
            fields = {
                "flags": base_flags,
                "in_row_stride": s1,
                "out_row_stride": d_str,
                "k_len": row_bytes,
                "quant_cfg": q_flags,
                "in2_base": 0,
                "in2_stride": s2,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, 0),
                "window_cfg": 0,
                "pad_zp_cfg": pad_zp,
                "tile_coord": 0,
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=in_space, weight_space=0,
                    epi_space=epi_space, out_space=out_space,
                    in2_space=in2_space, lut_space=0,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=f"{self.step.name}.elemwise")
            r0 += r_chunk

    # ------------------------------------------------------------------------------------------
    # Standalone LUT_ACT
    # ------------------------------------------------------------------------------------------

    def _emit_lut_act_standalone(self) -> None:
        desc = self.desc
        flags = self._flags
        m_rows = int(desc.out_h) * int(desc.out_w)
        in_tb = (flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0
        out_tb = (flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        flat = ((int(desc.reserved5) & SUBFLAG_FLAT_STREAM) != 0) or (
            (flags & (
                int(LayerFlags.STRIDED_IN) | int(LayerFlags.STRIDED_OUT)
                | int(LayerFlags.PAD64_IN) | int(LayerFlags.PAD64_OUT)
            )) == 0
            and (int(desc.out_c) % self.dma_bytes) != 0
        )
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        if in_tb or out_tb:
            if not (in_tb and out_tb):
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' LUT_ACT requires both TILE_BLOCKED_IN and TILE_BLOCKED_OUT.",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            if int(desc.out_c) <= 0 or (int(desc.out_c) % self.tn) != 0:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' LUT_ACT TILE_BLOCKED requires out_c ({int(desc.out_c)}) "
                    f"divisible by tile_n ({self.tn}).",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            m_tiles = (m_rows + self.tm - 1) // self.tm
            n_tiles = int(desc.out_c) // self.tn
            tot = m_tiles * n_tiles * self.tm * self.tk
            if tot <= 0 or (tot % self.dma_bytes) != 0:
                raise PlanEmitterError(
                    f"Layer '{self.step.name}' LUT_ACT TILE_BLOCKED span {tot} is not DMA-aligned.",
                    code="INTERNAL_TILE_BLOCKED_INVALID",
                )
            num_rows, channels = 1, tot
            in_stride = out_stride = tot
        elif flat:
            tot = dl.align_up_bytes(m_rows * int(desc.out_c), self.dma_bytes)
            num_rows, channels = 1, tot
            in_stride = out_stride = tot
        else:
            num_rows, channels = m_rows, int(desc.out_c)
            in_stride, out_stride = s1_str, dst_str
        if channels <= 0:
            raise PlanEmitterError(f"Layer '{self.step.name}' LUT_ACT channels=0.", code="INVALID_GEOMETRY")
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        epi_slot, epi_base = self._epilogue_ref()
        self._emit_lut_act_sequence(
            in_slot=in_slot, in_base=in_base,
            out_slot=out_slot, out_base=out_base,
            lut_slot=epi_slot, lut_base=epi_base,
            num_rows=num_rows, channels=channels,
            in_row_stride=in_stride, out_row_stride=out_stride,
            what=f"{self.step.name}.lut_act",
        )

    def _emit_lut_act_sequence(
        self,
        *,
        in_slot: int, in_base: int,
        out_slot: int, out_base: int,
        lut_slot: int, lut_base: int,
        num_rows: int, channels: int,
        in_row_stride: int, out_row_stride: int,
        what: str,
    ) -> None:
        row_bytes = dl.align_up_bytes(channels, self.dma_bytes)
        s1 = in_row_stride if in_row_stride != 0 else row_bytes
        d_str = out_row_stride if out_row_stride != 0 else row_bytes
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=int(HWOpMode.LUT_ACT),
            in_dtype=0, w_dtype=0, m_valid=0, out_dtype=0,
            fused_lut=False, asym_w_zp=False, modifier_flag=False, spatial_im2col=False,
        )
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="lut input"
        )
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="lut output"
        )
        lut_space = self._space_of_slot(lut_slot, "lut table")
        r0 = 0
        num_rows = max(1, int(num_rows))
        while r0 < num_rows:
            r_chunk = min(CMD_MAX_STREAM_ROWS, num_rows - r0)
            src = in_base + r0 * s1
            dst = out_base + r0 * d_str
            q_flags = 0
            if self._check_reuse_lut(lut_slot, lut_base):
                q_flags |= _QUANT_REUSE_LUT
            self._update_lut_cache(lut_slot, lut_base)
            relocs = [
                (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, src),
                (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, dst),
                (int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE), lut_slot, lut_base),
            ]
            fields = {
                "flags": base_flags,
                "in_row_stride": s1,
                "out_row_stride": d_str,
                "k_len": row_bytes,
                "quant_cfg": q_flags,
                "in2_base": 0,
                "in2_stride": 0,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, 0),
                "window_cfg": 0,
                "pad_zp_cfg": 0,
                "tile_coord": 0,
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=in_space, weight_space=0, epi_space=0,
                    out_space=out_space, in2_space=0, lut_space=lut_space,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=what)
            r0 += r_chunk

    # ------------------------------------------------------------------------------------------
    # LAYERNORM / RMSNORM
    # ------------------------------------------------------------------------------------------

    def _emit_norm(self) -> None:
        desc = self.desc
        per_ch = self._per_ch
        out_dt = self._out_dt
        if not (_is_8bit_dtype(int(desc.in_dtype)) and _is_8bit_dtype(out_dt)):
            raise PlanEmitterError(f"Layer '{self.step.name}' norm dtype unsupported.", code="UNSUPPORTED_DTYPE")
        c_valid = int(desc.in_c)
        if c_valid == 0 or c_valid > CMD_MAX_NORM_BYTES:
            raise PlanEmitterError(f"Layer '{self.step.name}' norm c_valid={c_valid} out of bounds.", code="NORM_BOUNDS")
        num_rows = dl.norm_total_rows(desc)
        if num_rows <= 0:
            num_rows = 1
        row_bytes = dl.align_up_bytes(c_valid, self.dma_bytes)
        if row_bytes == 0 or row_bytes > CMD_MAX_NORM_BYTES or (row_bytes % self.dma_bytes) != 0 or c_valid > row_bytes:
            raise PlanEmitterError(f"Layer '{self.step.name}' norm row_bytes={row_bytes} invalid.", code="NORM_BOUNDS")
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.out_stride(desc, self.cfg)
        s1 = s1_str if s1_str != 0 else row_bytes
        dst = dst_str if dst_str != 0 else row_bytes
        is_rms = self._op == int(OpType.RMSNORM)
        hw_op = int(HWOpMode.RMSNORM if is_rms else HWOpMode.LAYERNORM)
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=per_ch,
            op_mode=hw_op,
            in_dtype=int(desc.in_dtype), w_dtype=int(DType.INT8), m_valid=0,
            out_dtype=out_dt, fused_lut=False, asym_w_zp=False,
            modifier_flag=False, spatial_im2col=False,
        )
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=out_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        )
        pad_zp = _pack_pad_zp_cfg_word(0, 0, 0, int(desc.in_zp))
        in_slot, in_base = self._input_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="input"
        )
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        r0 = 0
        while r0 < num_rows:
            r_chunk = min(CMD_MAX_STREAM_ROWS, num_rows - r0)
            hw_in_str = s1 if r_chunk > 1 else row_bytes
            hw_out_str = dst if r_chunk > 1 else row_bytes
            src = in_base + r0 * s1
            dst_off = out_base + r0 * dst
            relocs = [
                (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, src),
                (int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_base),
                (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, dst_off),
            ]
            fields = {
                "flags": base_flags,
                "in_row_stride": hw_in_str,
                "out_row_stride": hw_out_str,
                "k_len": row_bytes,
                "quant_cfg": quant_w,
                "in2_base": 0,
                "in2_stride": 0,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, c_valid),
                "window_cfg": 0,
                "pad_zp_cfg": pad_zp,
                "tile_coord": 0,
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=in_space, weight_space=0,
                    epi_space=epi_space, out_space=out_space,
                    in2_space=0, lut_space=0,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=f"{self.step.name}.norm")
            r0 += r_chunk

    # ------------------------------------------------------------------------------------------
    # SOFTMAX_FP32
    # ------------------------------------------------------------------------------------------

    def _emit_softmax(self) -> None:
        desc = self.desc
        out_dt = self._out_dt
        if not (_is_8bit_dtype(int(desc.in_dtype)) and _is_8bit_dtype(out_dt)):
            raise PlanEmitterError(f"Layer '{self.step.name}' softmax dtype unsupported.", code="UNSUPPORTED_DTYPE")
        is_causal = (int(desc.reserved0) & SOFTMAX_R0_CAUSAL_MASK) != 0
        num_rows = dl.norm_total_rows(desc)
        if num_rows <= 0:
            num_rows = 1
        c_valid = int(desc.in_c)
        aux_u16 = dl.aux_u16(desc)
        if is_causal:
            max_cv = c_valid
            cv_base = aux_u16 if aux_u16 != 0 else 1
            if max_cv == 0 or cv_base > max_cv or max_cv > CMD_MAX_NORM_BYTES:
                raise PlanEmitterError(f"Layer '{self.step.name}' causal softmax bounds invalid.", code="NORM_BOUNDS")
        else:
            cv_base = c_valid
            max_cv = c_valid
            if max_cv == 0 or max_cv > CMD_MAX_NORM_BYTES:
                raise PlanEmitterError(f"Layer '{self.step.name}' softmax c_valid invalid.", code="NORM_BOUNDS")
        row_bytes = dl.align_up_bytes(max_cv, self.dma_bytes)
        if row_bytes == 0 or row_bytes > CMD_MAX_NORM_BYTES or (row_bytes % self.dma_bytes) != 0 or max_cv > row_bytes:
            raise PlanEmitterError(f"Layer '{self.step.name}' softmax row_bytes invalid.", code="NORM_BOUNDS")
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.out_stride(desc, self.cfg)
        s1 = s1_str if s1_str != 0 else row_bytes
        dst = dst_str if dst_str != 0 else row_bytes
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=int(HWOpMode.ROW_SOFTMAX),
            in_dtype=int(desc.in_dtype), w_dtype=int(DType.INT8), m_valid=0,
            out_dtype=out_dt, fused_lut=False, asym_w_zp=False,
            modifier_flag=False, spatial_im2col=False,
        )
        quant_w = _pack_quant_cfg_word(
            out_zp=int(desc.out_zp),
            clamp_min=int(desc.clamp_min), clamp_max=int(desc.clamp_max),
            out_dtype=out_dt, reuse_epi=False, sp_cache_reset=False,
            tile_blocked_in=False, reuse_lut=False,
        )
        in_slot, in_base = self._input_ref()
        epi_slot, epi_base = self._epilogue_ref()
        out_slot, out_base = self._output_ref()
        in_space = self._operand_space(
            in_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="input"
        )
        epi_space = self._space_of_slot(epi_slot, "epilogue")
        out_space = self._operand_space(
            out_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="output"
        )
        seq_rows_per_head = int(desc.out_w) if int(desc.out_w) > 0 else 1

        def emit_one(
            *, g_row: int, r_chunk: int, c_start: int, hw_in_str: int, hw_out_str: int,
            window_cfg: int, tile_coord: int,
        ) -> None:
            src = in_base + g_row * s1
            dst_off = out_base + g_row * dst
            relocs = [
                (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), in_slot, src),
                (int(pp.HW_TILE_DESC_OFFSET_EPI_BASE), epi_slot, epi_base),
                (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), out_slot, dst_off),
            ]
            fields = {
                "flags": base_flags,
                "in_row_stride": hw_in_str,
                "out_row_stride": hw_out_str,
                "k_len": row_bytes,
                "quant_cfg": quant_w,
                "in2_base": 0,
                "in2_stride": 0,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, c_start),
                "window_cfg": window_cfg,
                "pad_zp_cfg": 0,
                "tile_coord": tile_coord,
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=in_space, weight_space=0,
                    epi_space=epi_space, out_space=out_space,
                    in2_space=0, lut_space=0,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=f"{self.step.name}.softmax")

        if is_causal:
            s_q = seq_rows_per_head if seq_rows_per_head != 0 else num_rows
            head_r0 = 0
            while head_r0 < num_rows:
                head_rows = min(s_q, num_rows - head_r0)
                r0 = 0
                while r0 < head_rows:
                    r_chunk = min(CMD_MAX_STREAM_ROWS, head_rows - r0)
                    c_start = cv_base + r0
                    g_row = head_r0 + r0
                    if c_start > max_cv:
                        c_start = max_cv
                    hw_in_str = s1 if r_chunk > 1 else row_bytes
                    hw_out_str = dst if r_chunk > 1 else row_bytes
                    emit_one(
                        g_row=g_row, r_chunk=r_chunk, c_start=c_start,
                        hw_in_str=hw_in_str, hw_out_str=hw_out_str,
                        window_cfg=_pack_window_cfg_word(0, 0, 0, 0, 0, 0, int(NORM_AUX_CAUSAL_ROW_INC)),
                        tile_coord=_pack_tile_coord_max_c_valid(max_cv),
                    )
                    r0 += r_chunk
                head_r0 += s_q
        else:
            r0 = 0
            while r0 < num_rows:
                r_chunk = min(CMD_MAX_STREAM_ROWS, num_rows - r0)
                hw_in_str = s1 if r_chunk > 1 else row_bytes
                hw_out_str = dst if r_chunk > 1 else row_bytes
                emit_one(
                    g_row=r0, r_chunk=r_chunk, c_start=cv_base,
                    hw_in_str=hw_in_str, hw_out_str=hw_out_str,
                    window_cfg=0, tile_coord=0,
                )
                r0 += r_chunk

    # ------------------------------------------------------------------------------------------
    # DMA2D Ops
    # ------------------------------------------------------------------------------------------

    def _emit_dma_copy_2d(
        self,
        *,
        src_slot: int, src_base: int,
        dst_slot: int, dst_base: int,
        num_rows: int, row_bytes: int,
        src_stride: int, dst_stride: int,
        what: str,
        src_onchip_bit: int = int(LAYER_SPACE_IN_ONCHIP),
        dst_onchip_bit: int = int(LAYER_SPACE_OUT_ONCHIP),
    ) -> None:
        if row_bytes <= 0 or (row_bytes % self.dma_bytes) != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' DMA copy row_bytes={row_bytes} must be non-zero dma-aligned.",
                code="DMA_GEOMETRY",
            )
        num_rows = max(1, int(num_rows))
        s_str = src_stride if src_stride != 0 else row_bytes
        d_str = dst_stride if dst_stride != 0 else row_bytes
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=int(HWOpMode.DMA_2D_OP),
            in_dtype=0, w_dtype=0, m_valid=0, out_dtype=0,
            fused_lut=False, asym_w_zp=False, modifier_flag=False, spatial_im2col=False,
        )
        in_space = self._operand_space(src_slot, onchip_bit=src_onchip_bit, what="dma src")
        out_space = self._operand_space(dst_slot, onchip_bit=dst_onchip_bit, what="dma dst")
        r0 = 0
        while r0 < num_rows:
            r_chunk = min(CMD_MAX_STREAM_ROWS, num_rows - r0)
            src = src_base + r0 * s_str
            dst = dst_base + r0 * d_str
            relocs = [
                (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), src_slot, src),
                (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), dst_slot, dst),
            ]
            fields = {
                "flags": base_flags,
                "in_row_stride": s_str,
                "out_row_stride": d_str,
                "k_len": row_bytes,
                "quant_cfg": 0,
                "in2_base": 0,
                "in2_stride": 0,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, 0),
                "window_cfg": _pack_window_cfg_word(0, 0, 0, 0, 0, 0, int(DMAOpSubMode.COPY_2D)),
                "pad_zp_cfg": 0,
                "tile_coord": 0,
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=in_space, weight_space=0, epi_space=0,
                    out_space=out_space, in2_space=0, lut_space=0,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=what)
            r0 += r_chunk

    def _emit_dma_fill_const(
        self,
        *,
        dst_slot: int, dst_base: int,
        num_rows: int, row_bytes: int,
        dst_stride: int, fill_byte: int,
        what: str,
    ) -> None:
        if row_bytes <= 0 or (row_bytes % self.dma_bytes) != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' DMA fill row_bytes={row_bytes} must be non-zero dma-aligned.",
                code="DMA_GEOMETRY",
            )
        num_rows = max(1, int(num_rows))
        d_str = dst_stride if dst_stride != 0 else row_bytes
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=int(HWOpMode.DMA_2D_OP),
            in_dtype=0, w_dtype=0, m_valid=0, out_dtype=0,
            fused_lut=False, asym_w_zp=False, modifier_flag=False, spatial_im2col=False,
        )
        out_space = self._operand_space(
            dst_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="dma fill dst"
        )
        r0 = 0
        while r0 < num_rows:
            r_chunk = min(CMD_MAX_STREAM_ROWS, num_rows - r0)
            dst = dst_base + r0 * d_str
            relocs = [(int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), dst_slot, dst)]
            fields = {
                "flags": base_flags,
                "in_row_stride": 0,
                "out_row_stride": d_str,
                "k_len": row_bytes,
                "quant_cfg": 0,
                "in2_base": 0,
                "in2_stride": 0,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, 0),
                "window_cfg": _pack_window_cfg_word(0, 0, 0, 0, 0, 0, int(DMAOpSubMode.FILL_CONST)),
                "pad_zp_cfg": _pack_pad_zp_cfg_word(0, 0, 0, int(fill_byte)),
                "tile_coord": 0,
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=0, weight_space=0, epi_space=0,
                    out_space=out_space, in2_space=0, lut_space=0,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=what)
            r0 += r_chunk

    def _emit_dma_resize_nn(
        self,
        *,
        src_slot: int, src_base: int,
        dst_slot: int, dst_base: int,
        num_rows: int, in_w: int, row_bytes: int,
        src_stride: int, dst_stride: int,
        scale_h: int, scale_w: int,
        what: str,
    ) -> None:
        max_px = max(self.tm * self.tk, DEFAULT_RESIZE_MAX_PIXEL_BYTES)
        if (
            num_rows <= 0 or num_rows > int(hwd.HWD_SPATIAL_CFG_HI16_MASK)
            or in_w <= 0 or in_w > int(hwd.HWD_SPATIAL_CFG_LO16_MASK)
            or scale_h <= 0 or scale_h > int(hwd.HWD_WINDOW_CFG_SH_LO_MASK)
            or scale_w <= 0 or scale_w > int(hwd.HWD_WINDOW_CFG_SW_LO_MASK)
            or row_bytes <= 0 or (row_bytes % self.dma_bytes) != 0 or row_bytes > max_px
        ):
            raise PlanEmitterError(
                f"Layer '{self.step.name}' resize params invalid "
                f"(rows={num_rows}, in_w={in_w}, sh={scale_h}, sw={scale_w}, row_bytes={row_bytes}).",
                code="DMA_GEOMETRY",
            )
        s_str = src_stride if src_stride != 0 else in_w * row_bytes
        d_str = dst_stride if dst_stride != 0 else in_w * scale_w * row_bytes
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=int(HWOpMode.DMA_2D_OP),
            in_dtype=0, w_dtype=0, m_valid=0, out_dtype=0,
            fused_lut=False, asym_w_zp=False, modifier_flag=False, spatial_im2col=False,
        )
        in_space = self._operand_space(
            src_slot, onchip_bit=int(LAYER_SPACE_IN_ONCHIP), what="resize src"
        )
        out_space = self._operand_space(
            dst_slot, onchip_bit=int(LAYER_SPACE_OUT_ONCHIP), what="resize dst"
        )
        relocs = [
            (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), src_slot, src_base),
            (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), dst_slot, dst_base),
        ]
        fields = {
            "flags": base_flags,
            "in_row_stride": s_str,
            "out_row_stride": d_str,
            "k_len": row_bytes,
            "quant_cfg": 0,
            "in2_base": 0,
            "in2_stride": 0,
            "spatial_cfg": _pack_spatial_cfg(in_w, num_rows),
            "window_cfg": _pack_window_cfg_word(
                0, 0, scale_h, scale_w, 0, 0, int(DMAOpSubMode.RESIZE_NN)
            ),
            "pad_zp_cfg": 0,
            "tile_coord": 0,
            "addr_space_cfg": hwd.pack_addr_space_cfg(
                in_space=in_space, weight_space=0, epi_space=0,
                out_space=out_space, in2_space=0, lut_space=0,
                irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
            ),
        }
        self._add_desc(fields, relocs, what=what)

    def _emit_dma_gather_rows(
        self,
        *,
        src_slot: int, src_base: int,
        indices_slot: int, indices_base: int,
        dst_slot: int, dst_base: int,
        num_rows: int, row_bytes: int,
        src_stride: int, dst_stride: int, vocab_rows: int,
        what: str,
        src_onchip_bit: int = 0,
        idx_onchip_bit: int = 0,
        dst_onchip_bit: int = int(LAYER_SPACE_OUT_ONCHIP),
    ) -> None:
        if row_bytes <= 0 or (row_bytes % self.dma_bytes) != 0:
            raise PlanEmitterError(
                f"Layer '{self.step.name}' gather row_bytes={row_bytes} must be non-zero dma-aligned.",
                code="DMA_GEOMETRY",
            )
        num_rows = max(1, int(num_rows))
        tbl_str = src_stride if src_stride != 0 else row_bytes
        d_str = dst_stride if dst_stride != 0 else row_bytes
        chunk_align = (self.dma_bytes // 4) if self.dma_bytes >= 4 else 1
        max_gath_chk = ((CMD_MAX_STREAM_ROWS // chunk_align) * chunk_align) if chunk_align > 0 else CMD_MAX_STREAM_ROWS
        if max_gath_chk <= 0:
            max_gath_chk = chunk_align if chunk_align > 0 else 1
        base_flags = _pack_flags_word(
            accum_init=False, accum_out=False, per_channel=False,
            op_mode=int(HWOpMode.DMA_2D_OP),
            in_dtype=0, w_dtype=0, m_valid=0, out_dtype=0,
            fused_lut=False, asym_w_zp=False, modifier_flag=False, spatial_im2col=False,
        )
        in_space = self._operand_space(src_slot, onchip_bit=src_onchip_bit, what="gather src")
        idx_space = self._operand_space(indices_slot, onchip_bit=idx_onchip_bit, what="gather indices")
        out_space = self._operand_space(dst_slot, onchip_bit=dst_onchip_bit, what="gather dst")
        r0 = 0
        while r0 < num_rows:
            r_chunk = min(max_gath_chk, num_rows - r0)
            hw_out_str = d_str if r_chunk > 1 else row_bytes
            idx_off = indices_base + r0 * 4
            dst = dst_base + r0 * d_str
            relocs = [
                (int(pp.HW_TILE_DESC_OFFSET_IN_BASE), src_slot, src_base),
                (int(pp.HW_TILE_DESC_OFFSET_OUT_BASE), dst_slot, dst),
                (int(pp.HW_TILE_DESC_OFFSET_IN2_BASE), indices_slot, idx_off),
            ]
            fields = {
                "flags": base_flags,
                "in_row_stride": tbl_str,
                "out_row_stride": hw_out_str,
                "k_len": row_bytes,
                "quant_cfg": 0,
                "in2_base": 0,
                "in2_stride": 0,
                "spatial_cfg": _pack_spatial_cfg(r_chunk, 0),
                "window_cfg": _pack_window_cfg_word(0, 0, 0, 0, 0, 0, int(DMAOpSubMode.GATHER_ROWS)),
                "pad_zp_cfg": 0,
                "tile_coord": _pack_tile_coord_vocab_rows(vocab_rows),
                "addr_space_cfg": hwd.pack_addr_space_cfg(
                    in_space=in_space, weight_space=0, epi_space=0,
                    out_space=out_space, in2_space=idx_space, lut_space=0,
                    irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
                ),
            }
            self._add_desc(fields, relocs, what=what)
            r0 += r_chunk

    def _emit_staging_copy_2d(self) -> None:
        """Emit strictly 1 contiguous row-major ``DMA_2D_OP / COPY_2D`` descriptor for ONCHIP staging."""
        desc = self.desc
        op = self._op
        if op not in (int(OpType.SLICE), int(OpType.CONCAT)):
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' has invalid op_type={op}; "
                "ADR-0026 restricts standalone COPY_2D staging to OpType.SLICE or OpType.CONCAT.",
                code="INVALID_STAGING_COPY_OP",
                details={"layer": self.step.name, "op_type": op},
            )
        direction = str(self.step.staging_direction)
        if direction not in ("copy_in", "copy_out"):
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' has invalid staging_direction={direction!r}.",
                code="INVALID_STAGING_DIRECTION",
                details={"layer": self.step.name, "direction": direction},
            )
        is_copy_in = direction == "copy_in"
        forbidden_flags = (
            int(LayerFlags.FUSED_LUT)
            | int(LayerFlags.TILE_BLOCKED_IN)
            | int(LayerFlags.TILE_BLOCKED_OUT)
            | int(LayerFlags.STRIDED_IN)
            | int(LayerFlags.STRIDED_OUT)
            | int(LayerFlags.PAD64_IN)
            | int(LayerFlags.PAD64_OUT)
        )
        if (self._flags & forbidden_flags) != 0:
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' has forbidden non-contiguous/tile-blocked "
                f"layer flags 0x{self._flags:X}.",
                code="SCATTER_COPY2D_FORBIDDEN",
                details={"layer": self.step.name, "flags": int(self._flags)},
            )
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        expected_in_slot = int(BUFFER_SLOT_INPUT if is_copy_in else BUFFER_SLOT_ARENA)
        expected_out_slot = int(BUFFER_SLOT_ARENA if is_copy_in else BUFFER_SLOT_OUTPUT)
        if in_slot != expected_in_slot or out_slot != expected_out_slot:
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' ({direction}) slots "
                f"in={in_slot}, out={out_slot} do not match expected in={expected_in_slot}, "
                f"out={expected_out_slot}.",
                code="STAGING_SLOT_SPACE_MISMATCH",
                details={
                    "layer": self.step.name,
                    "direction": direction,
                    "in_slot": in_slot,
                    "out_slot": out_slot,
                },
            )
        in_oc_bit = (int(desc.out_dtype) & int(LAYER_SPACE_IN_ONCHIP)) != 0
        out_oc_bit = (int(desc.out_dtype) & int(LAYER_SPACE_OUT_ONCHIP)) != 0
        if is_copy_in and (in_oc_bit or not out_oc_bit):
            raise PlanEmitterError(
                f"COPY_IN staging step '{self.step.name}' must set LAYER_SPACE_OUT_ONCHIP only.",
                code="STAGING_SLOT_SPACE_MISMATCH",
            )
        if (not is_copy_in) and ((not in_oc_bit) or out_oc_bit):
            raise PlanEmitterError(
                f"COPY_OUT staging step '{self.step.name}' must set LAYER_SPACE_IN_ONCHIP only.",
                code="STAGING_SLOT_SPACE_MISMATCH",
            )
        spec = self.step.staging_copy_spec
        if spec is not None:
            if int(getattr(spec, "copy_descriptors", 1)) != 1:
                raise PlanEmitterError(
                    f"Staging COPY_2D step '{self.step.name}' requests "
                    f"{getattr(spec, 'copy_descriptors', None)} descriptors (strictly 1 allowed).",
                    code="SCATTER_COPY2D_FORBIDDEN",
                )
            if not bool(getattr(spec, "contiguous_row_major", True)):
                raise PlanEmitterError(
                    f"Staging COPY_2D step '{self.step.name}' must be contiguous row-major.",
                    code="SCATTER_COPY2D_FORBIDDEN",
                )
            if bool(getattr(spec, "uses_op_set_base", False)):
                raise PlanEmitterError(
                    f"Staging COPY_2D step '{self.step.name}' cannot use OP_SET_BASE on ONCHIP.",
                    code="SET_BASE_ONCHIP_UNSUPPORTED",
                )
            if bool(getattr(spec, "requires_host_copy", False)) or bool(
                getattr(spec, "requires_host_pointer", False)
            ):
                raise PlanEmitterError(
                    f"Staging COPY_2D step '{self.step.name}' forbids host copy/pointer.",
                    code="STAGING_HOST_COPY_FORBIDDEN",
                )
            if (
                int(getattr(spec, "src_layout_kind", int(ps.LayoutKind.RAW)))
                == int(ps.LayoutKind.TILED_BLOCKED)
                or int(getattr(spec, "dst_layout_kind", int(ps.LayoutKind.RAW)))
                == int(ps.LayoutKind.TILED_BLOCKED)
            ):
                raise PlanEmitterError(
                    f"Staging COPY_2D step '{self.step.name}' forbids LayoutKind.TILED_BLOCKED (2).",
                    code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
                )
        in_rows = int(desc.in_h) * int(desc.in_w)
        out_rows = int(desc.out_h) * int(desc.out_w)
        if in_rows <= 0 or out_rows != in_rows:
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' invalid row geometry "
                f"in_rows={in_rows}, out_rows={out_rows}.",
                code="DMA_GEOMETRY",
            )
        if out_rows > CMD_MAX_STREAM_ROWS:
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' num_rows={out_rows} exceeds single "
                f"descriptor cap {CMD_MAX_STREAM_ROWS} (scatter >1 COPY_2D descriptors forbidden).",
                code="SCATTER_COPY2D_FORBIDDEN",
                details={"layer": self.step.name, "num_rows": out_rows},
            )
        row_bytes = (
            int(self.step.in_row_stride_bytes)
            if int(self.step.in_row_stride_bytes) > 0
            else int(desc.in_c)
        )
        out_stride_step = (
            int(self.step.out_row_stride_bytes)
            if int(self.step.out_row_stride_bytes) > 0
            else row_bytes
        )
        if (
            row_bytes <= 0
            or int(desc.in_c) != row_bytes
            or int(desc.out_c) != row_bytes
            or out_stride_step != row_bytes
            or (row_bytes % self.dma_bytes) != 0
        ):
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' requires contiguous DMA-aligned "
                f"row_bytes={row_bytes} (in_c={desc.in_c}, out_c={desc.out_c}, "
                f"out_stride={out_stride_step}, dma_bytes={self.dma_bytes}).",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        if spec is not None:
            if (
                int(spec.num_rows) != out_rows
                or int(spec.row_bytes) != row_bytes
                or int(spec.src_row_stride_bytes) != row_bytes
                or int(spec.dst_row_stride_bytes) != row_bytes
            ):
                raise PlanEmitterError(
                    f"Staging COPY_2D step '{self.step.name}' geometry mismatches staging_copy_spec.",
                    code="SCATTER_COPY2D_FORBIDDEN",
                )
        if HWFeature.POINTWISE not in self.cfg.features:
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' requires HWFeature.POINTWISE.",
                code="MISSING_POINTWISE_FEATURE",
            )
        onchip_off = out_base if is_copy_in else in_base
        total_bytes = out_rows * row_bytes
        if int(self.cfg.onchip_arena_bytes) <= 0 or (
            int(onchip_off) + int(total_bytes) > int(self.cfg.onchip_arena_bytes)
        ):
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' ONCHIP range "
                f"[{onchip_off}, {onchip_off + total_bytes}) exceeds target "
                f"onchip_arena_bytes={int(self.cfg.onchip_arena_bytes)}.",
                code="ONCHIP_CAPACITY_EXCEEDED",
                details={
                    "layer": self.step.name,
                    "onchip_offset": int(onchip_off),
                    "total_bytes": int(total_bytes),
                    "onchip_arena_bytes": int(self.cfg.onchip_arena_bytes),
                },
            )
        before_count = self._desc_count
        self._emit_dma_copy_2d(
            src_slot=in_slot,
            src_base=in_base,
            dst_slot=out_slot,
            dst_base=out_base,
            num_rows=out_rows,
            row_bytes=row_bytes,
            src_stride=row_bytes,
            dst_stride=row_bytes,
            src_onchip_bit=int(LAYER_SPACE_IN_ONCHIP),
            dst_onchip_bit=int(LAYER_SPACE_OUT_ONCHIP),
            what=f"{self.step.name}.staging_copy2d",
        )
        if self._desc_count - before_count != 1:
            raise PlanEmitterError(
                f"Staging COPY_2D step '{self.step.name}' emitted "
                f"{self._desc_count - before_count} descriptors; strictly 1 required.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )

    def _emit_concat(self) -> None:
        desc = self.desc
        fused = self._fused_lut
        offset = dl.aux_u16(desc)
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        m_rows = int(desc.out_h) * int(desc.out_w)
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        epi_slot, epi_base = self._epilogue_ref()
        src_base = in_base
        dst_base = out_base
        if int(desc.reserved5) & SUBFLAG_AXIS_H:
            in_rows = int(desc.in_h) * int(desc.in_w)
            row_off = offset * int(desc.out_w)
            dst_base += row_off * dst_str
            if (
                s1_str == dst_str and s1_str == int(desc.in_c)
                and ((in_rows * s1_str) % self.dma_bytes) == 0
            ):
                n_rows = 1
                row_b = in_rows * s1_str
                src_s = row_b
                dst_s = row_b
            else:
                n_rows = in_rows
                row_b = dl.align_up_bytes(int(desc.in_c), self.dma_bytes)
                src_s = s1_str
                dst_s = dst_str
        elif int(desc.reserved5) & SUBFLAG_AXIS_W:
            row_b = int(desc.in_w) * s1_str
            dst_base += offset * dst_str
            n_rows = int(desc.in_h)
            src_s = row_b
            dst_s = int(desc.out_w) * dst_str
        else:
            dst_base += offset
            n_rows = m_rows
            row_b = dl.align_up_bytes(int(desc.in_c), self.dma_bytes)
            src_s = s1_str
            dst_s = dst_str
        if fused:
            self._emit_lut_act_sequence(
                in_slot=in_slot, in_base=src_base,
                out_slot=out_slot, out_base=dst_base,
                lut_slot=epi_slot, lut_base=epi_base,
                num_rows=n_rows, channels=row_b,
                in_row_stride=src_s, out_row_stride=dst_s,
                what=f"{self.step.name}.concat_lut",
            )
        else:
            self._emit_dma_copy_2d(
                src_slot=in_slot, src_base=src_base,
                dst_slot=out_slot, dst_base=dst_base,
                num_rows=n_rows, row_bytes=row_b,
                src_stride=src_s, dst_stride=dst_s,
                what=f"{self.step.name}.concat",
            )

    def _emit_slice(self) -> None:
        desc = self.desc
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        pads = int(desc.pads_packed)
        start_h = ((pads >> 24) & 0xFF) | (((pads >> 8) & 0xFF) << 8)
        start_w = ((pads >> 16) & 0xFF) | ((pads & 0xFF) << 8)
        start_c = dl.aux_u16(desc)
        m_rows = int(desc.out_h) * int(desc.out_w)
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        if start_c == 0 and int(desc.out_c) == int(desc.in_c) and s1_str == dst_str:
            row_b = int(desc.out_w) * dst_str
            src_base = in_base + ((start_h * int(desc.in_w)) + start_w) * s1_str
            num_rows = int(desc.out_h)
            row_bytes = row_b
            src_stride = int(desc.in_w) * s1_str
            dst_stride = row_b
        else:
            src_base = in_base + start_c
            num_rows = m_rows
            row_bytes = dl.align_up_bytes(int(desc.out_c), self.dma_bytes)
            src_stride = s1_str
            dst_stride = dst_str
        self._emit_dma_copy_2d(
            src_slot=in_slot, src_base=src_base,
            dst_slot=out_slot, dst_base=out_base,
            num_rows=num_rows, row_bytes=row_bytes,
            src_stride=src_stride, dst_stride=dst_stride,
            what=f"{self.step.name}.slice",
        )

    def _emit_pad(self) -> None:
        desc = self.desc
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        pad_t = (int(desc.pads_packed) >> 24) & 0xFF
        pad_l = (int(desc.pads_packed) >> 16) & 0xFF
        out_row_b = int(desc.out_w) * dst_str
        in_row_b = int(desc.in_w) * s1_str
        fill_byte = int(desc.reserved2) & 0xFF
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        self._emit_dma_fill_const(
            dst_slot=out_slot, dst_base=out_base,
            num_rows=int(desc.out_h), row_bytes=out_row_b,
            dst_stride=out_row_b, fill_byte=fill_byte,
            what=f"{self.step.name}.pad_fill",
        )
        dst_copy_base = out_base + (((pad_t * int(desc.out_w)) + pad_l) * dst_str)
        self._emit_dma_copy_2d(
            src_slot=in_slot, src_base=in_base,
            dst_slot=out_slot, dst_base=dst_copy_base,
            num_rows=int(desc.in_h), row_bytes=in_row_b,
            src_stride=in_row_b, dst_stride=out_row_b,
            what=f"{self.step.name}.pad_copy",
        )

    def _emit_resize_nearest(self) -> None:
        desc = self.desc
        s1_str = dl.src1_stride(desc, self.cfg)
        dst_str = dl.dst_stride(desc, self.cfg)
        sh = (int(desc.reserved1) >> 4) & 0x0F
        sw = int(desc.reserved1) & 0x0F
        if sh == 0 and int(desc.in_h) > 0:
            sh = int(desc.out_h) // int(desc.in_h)
        if sw == 0 and int(desc.in_w) > 0:
            sw = int(desc.out_w) // int(desc.in_w)
        in_slot, in_base = self._input_ref()
        out_slot, out_base = self._output_ref()
        self._emit_dma_resize_nn(
            src_slot=in_slot, src_base=in_base,
            dst_slot=out_slot, dst_base=out_base,
            num_rows=int(desc.in_h), in_w=int(desc.in_w),
            row_bytes=s1_str,
            src_stride=int(desc.in_w) * s1_str,
            dst_stride=int(desc.out_w) * dst_str,
            scale_h=int(sh), scale_w=int(sw),
            what=f"{self.step.name}.resize_nearest",
        )

    def _emit_gather(self) -> None:
        desc = self.desc
        r0 = int(desc.reserved0) & 0xFF
        s1_str = dl.src1_stride(desc, self.cfg)
        out_rows = dl.total_out_rows(desc)
        row_bytes = dl.align_up_bytes(int(desc.out_c), self.dma_bytes)
        hw_out_str = dl.out_stride(desc, self.cfg)
        dst_slot, dst_base = self._output_ref()
        in_slot, in_base = self._input_ref()
        w_slot, w_base = self._weight_ref()
        vocab_rows = int(desc.pads_packed)
        if r0 & GATHER_R0_WEIGHT_TABLE:
            src_slot, src_base = w_slot, w_base
            src_stride = int(desc.k_padded) if int(desc.k_padded) > 0 else row_bytes
            idx_slot, idx_base = in_slot, in_base
            src_oc_bit, idx_oc_bit = 0, int(LAYER_SPACE_IN_ONCHIP)
        elif r0 & GATHER_R0_CONST_INDICES:
            src_slot, src_base = in_slot, in_base
            src_stride = s1_str
            idx_slot, idx_base = w_slot, w_base
            src_oc_bit, idx_oc_bit = int(LAYER_SPACE_IN_ONCHIP), 0
        else:
            src_slot, src_base = in_slot, in_base
            src_stride = s1_str
            idx_slot, idx_base = self._input2_ref()
            src_oc_bit, idx_oc_bit = int(LAYER_SPACE_IN_ONCHIP), int(LAYER_SPACE_IN2_ONCHIP)
        self._emit_dma_gather_rows(
            src_slot=src_slot, src_base=src_base,
            indices_slot=idx_slot, indices_base=idx_base,
            dst_slot=dst_slot, dst_base=dst_base,
            num_rows=out_rows, row_bytes=row_bytes,
            src_stride=src_stride, dst_stride=hw_out_str,
            vocab_rows=vocab_rows,
            src_onchip_bit=src_oc_bit,
            idx_onchip_bit=idx_oc_bit,
            dst_onchip_bit=int(LAYER_SPACE_OUT_ONCHIP),
            what=f"{self.step.name}.gather",
        )


# Public Step / Plan Emission API ------------------------------------------------------------------

def validate_normalized_plan_for_emission(normalized_plan: NormalizedPlan) -> None:
    """Validate ADR-0026 layout/IO/staging emission invariants on a ``NormalizedPlan``."""
    if not isinstance(normalized_plan, NormalizedPlan):
        raise TypeError(
            f"normalized_plan must be NormalizedPlan, got {type(normalized_plan).__name__}."
        )
    for t_idx, tensor in enumerate(normalized_plan.tensors):
        if int(tensor.layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
            tname = (
                normalized_plan.tensor_names[t_idx]
                if t_idx < len(normalized_plan.tensor_names)
                else f"tensor_{t_idx}"
            )
            raise PlanEmitterError(
                f"Tensor '{tname}' uses forbidden LayoutKind.TILED_BLOCKED (2); "
                "internal tile-blocked roots must use LayerFlags.TILE_BLOCKED_OUT/IN with RAW/ONCHIP.",
                code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
                details={"tensor_index": int(t_idx), "tensor_name": str(tname)},
            )
    for role, indices, expected_slot in (
        ("input", normalized_plan.input_tensor_indices, int(BUFFER_SLOT_INPUT)),
        ("output", normalized_plan.output_tensor_indices, int(BUFFER_SLOT_OUTPUT)),
    ):
        for t_idx in indices:
            tensor = normalized_plan.tensors[int(t_idx)]
            tname = (
                normalized_plan.tensor_names[int(t_idx)]
                if int(t_idx) < len(normalized_plan.tensor_names)
                else f"tensor_{int(t_idx)}"
            )
            if int(tensor.layout_kind) == int(ps.LayoutKind.ONCHIP):
                raise PlanEmitterError(
                    f"External graph-{role} tensor '{tname}' cannot use LayoutKind.ONCHIP "
                    f"(must remain host-visible DDR slot {expected_slot}).",
                    code="EXTERNAL_IO_ONCHIP_FORBIDDEN",
                    details={"tensor_index": int(t_idx), "tensor_name": str(tname)},
                )
            if not tensor.spans or int(tensor.spans[0].buffer_slot) != expected_slot:
                got_slot = int(tensor.spans[0].buffer_slot) if tensor.spans else -1
                raise PlanEmitterError(
                    f"External graph-{role} tensor '{tname}' must reside on slot {expected_slot}, "
                    f"got slot {got_slot}.",
                    code="INVALID_EXTERNAL_SLOT",
                    details={
                        "tensor_index": int(t_idx),
                        "tensor_name": str(tname),
                        "slot": got_slot,
                        "expected_slot": expected_slot,
                    },
                )
    seen_staging_roots: set[tuple[str, str]] = set()
    for s_idx, step in enumerate(normalized_plan.steps):
        st_flags = int(step.layer_desc.flags)
        if (
            step.input_span is not None
            and int(step.input_span.buffer_slot) in (int(BUFFER_SLOT_INPUT), int(BUFFER_SLOT_OUTPUT))
            and (st_flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0
            and (st_flags & int(LayerFlags.IM2COL_NEEDED)) == 0
        ):
            raise PlanEmitterError(
                f"Step {s_idx} ('{step.name}') binds external graph-IO slot "
                f"{int(step.input_span.buffer_slot)} with TILE_BLOCKED_IN.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if (
            len(step.input_spans) >= 2
            and int(step.op_type) in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL))
            and int(step.input_spans[1].buffer_slot) in (int(BUFFER_SLOT_INPUT), int(BUFFER_SLOT_OUTPUT))
            and (st_flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0
            and (st_flags & int(LayerFlags.BROADCAST_IN2)) == 0
        ):
            raise PlanEmitterError(
                f"Step {s_idx} ('{step.name}') binds external graph-IO slot "
                f"{int(step.input_spans[1].buffer_slot)} on input2 with TILE_BLOCKED_IN.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if (
            step.output_span is not None
            and int(step.output_span.buffer_slot) in (int(BUFFER_SLOT_INPUT), int(BUFFER_SLOT_OUTPUT))
            and (st_flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        ):
            raise PlanEmitterError(
                f"Step {s_idx} ('{step.name}') binds external graph-IO slot "
                f"{int(step.output_span.buffer_slot)} with TILE_BLOCKED_OUT.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if not bool(step.is_staging_copy):
            continue
        if (st_flags & (int(LayerFlags.TILE_BLOCKED_IN) | int(LayerFlags.TILE_BLOCKED_OUT))) != 0:
            raise PlanEmitterError(
                f"Staging COPY_2D step {s_idx} ('{step.name}') forbids TILE_BLOCKED_IN/OUT.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        if int(step.step_kind) != int(ps.StepKind.COMPUTE_HW):
            raise PlanEmitterError(
                f"Staging COPY_2D step {s_idx} ('{step.name}') must be StepKind.COMPUTE_HW.",
                code="INVALID_STAGING_COPY_OP",
            )
        if int(step.op_type) not in (int(OpType.SLICE), int(OpType.CONCAT)):
            raise PlanEmitterError(
                f"Staging COPY_2D step {s_idx} ('{step.name}') op_type={step.op_type} "
                "must be OpType.SLICE or OpType.CONCAT.",
                code="INVALID_STAGING_COPY_OP",
            )
        key = (str(step.staging_direction), str(step.staging_root_name))
        if key in seen_staging_roots:
            raise PlanEmitterError(
                f"Duplicate staging COPY_2D step for ({key[0]}, {key[1]!r}); "
                "strictly 1 contiguous COPY_2D step per staged root is allowed.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        seen_staging_roots.add(key)


def emit_step_templates(
    step: NormalizedStep,
    hw_config: Any = None,
    *,
    max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
    binding_mode: str = "base_reg",
    buffer_sizes: Sequence[int] | None = None,
    ddr_arena_slot: int = BUFFER_SLOT_ARENA,
    emit_onchip_space: bool | None = None,
) -> EmittedStepTemplates:
    """Emit address-free ``HWTileDesc`` templates + relocs for one normalized step.

    Non-hardware steps return an empty emission.  ``binding_mode="base_reg"``
    (default) emits only width-32 ``BASE_PLUS_OFFSET`` relocation entries.  With
    ``binding_mode="op_set_base"``, width-64 ``OP_SET_BASE`` pseudo-descriptors
    are inserted before the first TILE template that depends on each operand
    address space.  When ``emit_onchip_space`` is ``True`` (or ``None``, the
    default for direct calls and ADR-0026 placement plans), ONCHIP operands
    encode ``AddrSpaceID.ONCHIP (7)`` directly in ``addr_space_cfg``; passing
    ``emit_onchip_space=False`` preserves legacy slot-space encoding for
    non-placement plans (staging ``COPY_2D`` steps always encode space 7).
    """
    if not isinstance(step, NormalizedStep):
        raise TypeError(f"step must be NormalizedStep, got {type(step).__name__}.")
    if hw_config is None:
        raise PlanEmitterError("emit_step_templates requires explicit hw_config.", code="MISSING_HW_CONFIG")
    if binding_mode not in ("base_reg", "op_set_base"):
        raise PlanEmitterError(
            f"Unsupported binding_mode {binding_mode!r}; expected 'base_reg' or 'op_set_base'.",
            code="BINDING_MODE",
        )
    if binding_mode == "op_set_base" and int(step.step_kind) == int(ps.StepKind.COMPUTE_HW):
        _reject_op_set_base_onchip_or_mixed(step, buffer_sizes)
    emitter = _StepEmitter(
        step, hw_config, max_k_chunk=max_k_chunk, buffer_sizes=buffer_sizes,
        ddr_arena_slot=ddr_arena_slot, emit_onchip_space=emit_onchip_space,
    )
    emitted = emitter.emit()
    if binding_mode == "op_set_base" and emitted.template_count > 0:
        _reject_op_set_base_onchip_or_mixed(step, buffer_sizes)
        bindings: list[SetBaseBinding] = []
        for slot in range(len(BUFFER_SPACE_IDS)):
            bindings.append(SetBaseBinding(
                space_id=int(BUFFER_SPACE_IDS[slot]),
                bo_slot=int(slot),
                bo_byte_offset=0,
                kind=int(ps.RelocKind.ABS_BASE),
            ))
        emitted = build_op_set_base_templates(
            emitted.templates,
            emitted.relocs,
            bindings,
            buffer_count=(
                len(buffer_sizes) if buffer_sizes is not None
                else BUFFER_SLOT_COUNT
            ),
            validate=True,
            op_type=emitted.op_type,
            engine_id=emitted.engine_id,
            hw_config=hw_config,
        )
    return emitted


def emit_plan_templates(
    normalized_plan: NormalizedPlan,
    *,
    max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
    binding_mode: str = "base_reg",
) -> tuple[EmittedStepTemplates, ...]:
    """Emit templates/relocs for all steps of a ``NormalizedPlan`` in order."""
    validate_normalized_plan_for_emission(normalized_plan)
    buffer_sizes = tuple(int(b.size) for b in normalized_plan.buffers)
    emit_onchip_space = getattr(normalized_plan, "activation_placement", None) is not None
    return tuple(
        emit_step_templates(
            step,
            normalized_plan.hw_config,
            max_k_chunk=max_k_chunk,
            binding_mode=binding_mode,
            buffer_sizes=buffer_sizes,
            ddr_arena_slot=int(getattr(normalized_plan, "arena_ddr_slot", BUFFER_SLOT_ARENA)),
            emit_onchip_space=emit_onchip_space,
        )
        for step in normalized_plan.steps
    )


# OP_SET_BASE Width-64 Pseudo-Descriptor Helpers ---------------------------------------------------

def make_op_set_base_template(
    space_id: int,
    *,
    irq_fence: bool = False,
    hw_config: Any | None = None,
) -> bytes:
    """Return one address-free 64B ``OP_SET_BASE`` pseudo-descriptor template.

    The template has zero ``w1/w2`` payload (relocated later with width-64
    ``lp_reloc_t`` at offset 4) and encodes ``space_id`` in
    ``addr_space_cfg.op_space_id``.  Space ids 7 (ONCHIP) and reserved ids are
    rejected deterministically.  The emitted pseudo-descriptor is also validated
    against the generated full-config evaluator using ``hw_config`` (or the
    default ``HardwareConfig`` when omitted for standalone calls).
    """
    if isinstance(space_id, bool) or not isinstance(space_id, int):
        raise PlanEmitterError(f"OP_SET_BASE space_id must be an integer, got {space_id!r}.", code="SET_BASE_SPACE")
    sp = int(space_id)
    if sp < 0 or sp > MAX_SET_BASE_SPACE_ID:
        raise PlanEmitterError(
            f"OP_SET_BASE space_id={sp} out of range 0..{MAX_SET_BASE_SPACE_ID}.",
            code="SET_BASE_SPACE",
            details={"space_id": sp, "max_space_id": MAX_SET_BASE_SPACE_ID},
        )
    words = hwd.make_set_base_words(sp, 0, bool(irq_fence))
    raw = hwd.pack_hwd_bytes(words)
    if len(raw) != int(hwd.HWD_BYTES):
        raise PlanEmitterError("OP_SET_BASE template packing size mismatch.", code="PACK_SIZE")
    _self_check_emitted_templates(
        raw, hw_config, context=f"OP_SET_BASE space_id={sp} irq_fence={bool(irq_fence)}"
    )
    return raw


def emit_op_set_base_template(
    space_id: int,
    *,
    bo_slot: int,
    bo_byte_offset: int = 0,
    kind: int = int(ps.RelocKind.ABS_BASE),
    irq_fence: bool = False,
    template_byte_offset: int = 0,
    hw_config: Any | None = None,
) -> OpSetBaseTemplate:
    """Emit one ``OP_SET_BASE`` template plus its width-64 ``{w1,w2}`` reloc."""
    template = make_op_set_base_template(space_id, irq_fence=irq_fence, hw_config=hw_config)
    sl = int(bo_slot)
    if sl < 0 or sl > 0xFFFF:
        raise PlanEmitterError(f"OP_SET_BASE bo_slot={bo_slot} out of u16 range.", code="SET_BASE_BO_SLOT")
    bo = int(bo_byte_offset)
    if bo < 0 or bo > 0xFFFFFFFF:
        raise PlanEmitterError(f"OP_SET_BASE bo_byte_offset={bo} out of u32 range.", code="SET_BASE_OFFSET")
    k = int(kind)
    if k not in (int(ps.RelocKind.ABS_BASE), int(ps.RelocKind.BASE_PLUS_OFFSET)):
        raise PlanEmitterError(f"OP_SET_BASE invalid relocation kind {kind}.", code="SET_BASE_KIND")
    base_off = int(template_byte_offset)
    if base_off < 0 or base_off > 0xFFFFFFFF:
        raise PlanEmitterError(f"OP_SET_BASE template_byte_offset={base_off} out of u32 range.", code="SET_BASE_OFFSET")
    reloc = ps.Reloc(
        template_byte_offset=base_off + int(ps.LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET),
        bo_slot=sl,
        bo_byte_offset=bo,
        width=int(ps.RelocWidth.W64),
        kind=k,
        flags=0,
    )
    return OpSetBaseTemplate(
        space_id=int(space_id),
        bo_slot=sl,
        bo_byte_offset=bo,
        kind=k,
        irq_fence=bool(irq_fence),
        template=template,
        reloc=reloc,
    )


def _template_opcode_and_spaces(raw: bytes) -> tuple[int, int, tuple[int, ...]]:
    words = hwd.unpack_hwd_words(raw)
    w15 = int(words[int(hwd.HWD_FIELD_WORDS["addr_space_cfg"])])
    opcode = int(hwd.extract_bitfield("addr_space_cfg", "opcode", w15))
    spaces = tuple(
        int(hwd.extract_bitfield("addr_space_cfg", name, w15))
        for name in _SPACE_FIELD_NAMES
    )
    return opcode, w15, spaces


def _reject_op_set_base_onchip_or_mixed(
    step: NormalizedStep,
    buffer_sizes: Sequence[int] | None,
) -> None:
    """Deterministically reject OP_SET_BASE binding for ONCHIP/mixed-slot plans.

    `OP_SET_BASE` encodes a 3-bit address-space id (`0..6`); ONCHIP uses raw space 7
    (forbidden for OP_SET_BASE) and the mixed-plan DDR arena sibling slot 6 shares the
    ARENA space id (2) with slot 4, so a single per-space binding cannot distinguish the
    two BO bases.  Pure all-DDR canonical 6-slot plans remain supported.
    """
    desc = step.layer_desc
    onchip_bits = int(desc.out_dtype) & (
        int(LAYER_SPACE_IN_ONCHIP) | int(LAYER_SPACE_IN2_ONCHIP) | int(LAYER_SPACE_OUT_ONCHIP)
    )
    spans = []
    if step.input_span is not None:
        spans.append(step.input_span)
    if step.input2_span is not None:
        spans.append(step.input2_span)
    spans.extend(step.input_spans)
    spans.append(step.output_span)
    slots = {int(sp.buffer_slot) for sp in spans if sp is not None}
    if bool(step.is_staging_copy) or onchip_bits != 0 or BUFFER_SLOT_ARENA_DDR in slots or any(s >= 6 for s in slots):
        raise PlanEmitterError(
            f"Layer '{step.name}' binding_mode='op_set_base' is unsupported for ONCHIP/mixed-slot "
            "plans (ONCHIP space 7 and slot-6/shared-ARENA-space bindings cannot be encoded by "
            "OP_SET_BASE); use binding_mode='base_reg'.",
            code="SET_BASE_ONCHIP_UNSUPPORTED",
            details={
                "step": str(step.name),
                "slots": sorted(int(s) for s in slots),
                "onchip_bits": int(onchip_bits),
                "is_staging_copy": bool(step.is_staging_copy),
            },
        )
    if buffer_sizes is not None and len(buffer_sizes) > BUFFER_SLOT_COUNT:
        raise PlanEmitterError(
            f"Layer '{step.name}' binding_mode='op_set_base' requires a homogeneous 6-slot plan; "
            f"got {len(buffer_sizes)} buffers (mixed slot 6).",
            code="SET_BASE_ONCHIP_UNSUPPORTED",
            details={"step": str(step.name), "buffer_count": len(buffer_sizes)},
        )


def validate_op_set_base_ordering(
    templates: bytes | bytearray | memoryview,
    relocs: Sequence[ps.Reloc] | None = None,
) -> None:
    """Validate OP_SET_BASE template encoding/precedence/duplication rules.

    Checks every 64B template opcode is one of TILE/SET_BASE/NOP_FENCE,
    OP_SET_BASE space ids are in ``0..6``, no duplicate OP_SET_BASE per space,
    and every TILE operand-space use follows the first OP_SET_BASE for that
    space.  Optionally validates the relocation table structurally.
    """
    raw = bytes(templates)
    if len(raw) % pp.HW_TILE_DESC_BYTES != 0:
        raise PlanEmitterError(
            f"Templates size {len(raw)} is not a multiple of {pp.HW_TILE_DESC_BYTES}.",
            code="TEMPLATE_ALIGN",
        )
    count = len(raw) // pp.HW_TILE_DESC_BYTES
    first_set_base: dict[int, int] = {}
    opcodes: list[int] = []
    spaces_list: list[tuple[int, ...]] = []
    for idx in range(count):
        desc_raw = raw[idx * 64:(idx + 1) * 64]
        opcode, w15, spaces = _template_opcode_and_spaces(desc_raw)
        opcodes.append(opcode)
        spaces_list.append(spaces)
        if opcode > int(DescOpcode.OP_NOP_FENCE):
            raise PlanEmitterError(
                f"Template {idx} has unknown opcode {opcode}.",
                code="TEMPLATE_OPCODE",
                details={"template_index": idx, "opcode": opcode},
            )
        if opcode == int(DescOpcode.OP_SET_BASE):
            space_id = int(hwd.extract_bitfield("addr_space_cfg", "op_space_id", w15))
            if space_id > MAX_SET_BASE_SPACE_ID:
                raise PlanEmitterError(
                    f"Template {idx} OP_SET_BASE has invalid space_id={space_id} (max {MAX_SET_BASE_SPACE_ID}).",
                    code="SET_BASE_SPACE",
                    details={"template_index": idx, "space_id": space_id},
                )
            if space_id in first_set_base:
                raise PlanEmitterError(
                    f"Duplicate OP_SET_BASE for space_id={space_id} at templates "
                    f"{first_set_base[space_id]} and {idx}.",
                    code="DUPLICATE_SET_BASE",
                    details={"space_id": space_id, "first": first_set_base[space_id], "second": idx},
                )
            first_set_base[space_id] = idx
    # Precedence: TILE descriptors using space s must come after first SET_BASE[s].
    for idx in range(count):
        if opcodes[idx] != int(DescOpcode.TILE):
            continue
        for space in spaces_list[idx]:
            if space == 0 or space > MAX_SET_BASE_SPACE_ID:
                continue
            if space in first_set_base and first_set_base[space] > idx:
                raise PlanEmitterError(
                    f"TILE template {idx} uses space_id={space} before OP_SET_BASE at template "
                    f"{first_set_base[space]}.",
                    code="SET_BASE_ORDER",
                    details={"template_index": idx, "space_id": space, "set_base_index": first_set_base[space]},
                )
    if relocs is not None:
        ps.validate_relocations(
            tuple(relocs),
            buffer_count=max(len(BUFFER_SPACE_IDS), 6),
            templates_size=len(raw),
            steps=(ps.Step(template_offset=0, template_size=len(raw)),) if raw else (),
            templates=raw,
        )


def build_op_set_base_templates(
    templates: bytes | bytearray | memoryview,
    relocs: Sequence[ps.Reloc],
    bindings: Sequence[SetBaseBinding] | Mapping[int, Any],
    *,
    buffer_count: int = max(len(BUFFER_SPACE_IDS), 6),
    validate: bool = True,
    op_type: int = int(OpType.GEMM),
    engine_id: int = int(ps.EngineId.TILE),
    hw_config: Any | None = None,
) -> EmittedStepTemplates:
    """Insert ordered width-64 ``OP_SET_BASE`` templates before dependent TILEs.

    ``bindings`` describes one ``OP_SET_BASE`` per used address space.  Missing
    bindings for a nonzero TILE operand space, duplicate space bindings, invalid
    space ids (ONCHIP/reserved) and out-of-range offsets are rejected
    deterministically.  Existing TILE relocations are shifted and validated.
    """
    raw = bytes(templates)
    if len(raw) % pp.HW_TILE_DESC_BYTES != 0:
        raise PlanEmitterError(
            f"Templates size {len(raw)} is not a multiple of {pp.HW_TILE_DESC_BYTES}.",
            code="TEMPLATE_ALIGN",
        )
    tile_count = len(raw) // pp.HW_TILE_DESC_BYTES
    # Normalize bindings with duplicate detection.
    binding_list: list[SetBaseBinding] = []
    if isinstance(bindings, Mapping):
        for k, v in bindings.items():
            if isinstance(v, SetBaseBinding):
                cond = SetBaseBinding(
                    space_id=int(k), bo_slot=v.bo_slot, bo_byte_offset=v.bo_byte_offset,
                    kind=v.kind, irq_fence=v.irq_fence,
                )
            elif isinstance(v, (tuple, list)):
                if len(v) == 2:
                    cond = SetBaseBinding(space_id=int(k), bo_slot=int(v[0]), bo_byte_offset=int(v[1]))
                elif len(v) == 3:
                    cond = SetBaseBinding(space_id=int(k), bo_slot=int(v[0]), bo_byte_offset=int(v[1]), kind=int(v[2]))
                elif len(v) == 4:
                    cond = SetBaseBinding(
                        space_id=int(k), bo_slot=int(v[0]), bo_byte_offset=int(v[1]),
                        kind=int(v[2]), irq_fence=bool(v[3]),
                    )
                else:
                    raise PlanEmitterError(f"Invalid SetBaseBinding tuple {v!r}.", code="SET_BASE_BINDING")
            elif isinstance(v, int):
                cond = SetBaseBinding(space_id=int(k), bo_slot=int(v))
            else:
                raise PlanEmitterError(f"Invalid SetBaseBinding value {v!r}.", code="SET_BASE_BINDING")
            if int(k) != cond.space_id:
                raise PlanEmitterError("SetBaseBinding mapping key/space mismatch.", code="SET_BASE_BINDING")
            binding_list.append(cond)
    else:
        for idx, b in enumerate(bindings):
            if isinstance(b, SetBaseBinding):
                binding_list.append(b)
            elif isinstance(b, Mapping):
                binding_list.append(SetBaseBinding(**dict(b)))
            else:
                raise PlanEmitterError(
                    f"Binding {idx} must be SetBaseBinding or mapping, got {type(b).__name__}.",
                    code="SET_BASE_BINDING",
                )
    by_space: dict[int, SetBaseBinding] = {}
    for b in binding_list:
        sp = int(b.space_id)
        if sp < 0 or sp > MAX_SET_BASE_SPACE_ID:
            raise PlanEmitterError(
                f"OP_SET_BASE binding space_id={sp} out of range 0..{MAX_SET_BASE_SPACE_ID}.",
                code="SET_BASE_SPACE",
            )
        if sp in by_space:
            raise PlanEmitterError(
                f"Duplicate OP_SET_BASE binding for space_id={sp}.",
                code="DUPLICATE_SET_BASE",
                details={"space_id": sp},
            )
        if int(b.bo_slot) < 0 or int(b.bo_slot) >= int(buffer_count):
            raise PlanEmitterError(
                f"OP_SET_BASE binding bo_slot={b.bo_slot} out of range (buffer_count={buffer_count}).",
                code="SET_BASE_BO_SLOT",
            )
        if int(b.bo_byte_offset) < 0 or int(b.bo_byte_offset) > 0xFFFFFFFF:
            raise PlanEmitterError(
                f"OP_SET_BASE binding bo_byte_offset={b.bo_byte_offset} out of u32 range.",
                code="SET_BASE_OFFSET",
            )
        if int(b.kind) not in (int(ps.RelocKind.ABS_BASE), int(ps.RelocKind.BASE_PLUS_OFFSET)):
            raise PlanEmitterError(f"Invalid OP_SET_BASE reloc kind {b.kind}.", code="SET_BASE_KIND")
        by_space[sp] = b
    # Parse input templates (TILE-only for this helper; reject pre-existing pseudo-descs to
    # avoid ambiguous duplicate/ordering semantics).
    input_templates = [raw[i * 64:(i + 1) * 64] for i in range(tile_count)]
    input_spaces: list[tuple[int, ...]] = []
    for idx, tpl in enumerate(input_templates):
        opcode, _w15, spaces = _template_opcode_and_spaces(tpl)
        if opcode != int(DescOpcode.TILE):
            raise PlanEmitterError(
                f"Input template {idx} is opcode {opcode}; expected TILE-only input to ordering helper.",
                code="TEMPLATE_OPCODE",
            )
        input_spaces.append(spaces)
    # Determine insertion index per space from first dependent TILE descriptor (field order).
    insertion_at: dict[int, list[int]] = {}
    seen_spaces: set[int] = set()
    for idx, spaces in enumerate(input_spaces):
        for space in spaces:
            if space == 0 or space > MAX_SET_BASE_SPACE_ID:
                continue
            if space not in by_space:
                raise PlanEmitterError(
                    f"Missing OP_SET_BASE binding for operand space_id={space} used by TILE template {idx}.",
                    code="MISSING_SET_BASE_SPACE",
                    details={"template_index": idx, "space_id": int(space)},
                )
            if space not in seen_spaces:
                seen_spaces.add(int(space))
                insertion_at.setdefault(idx, []).append(int(space))
    # Group input relocs by owning TILE descriptor index (preserve relative order).
    relocs_by_desc: dict[int, list[ps.Reloc]] = {i: [] for i in range(tile_count)}
    for reloc in relocs:
        if not isinstance(reloc, ps.Reloc):
            reloc = ps.Reloc.unpack(reloc.pack()) if hasattr(reloc, "pack") else ps.Reloc(**dict(reloc))
        off = int(reloc.template_byte_offset)
        d_idx = off // pp.HW_TILE_DESC_BYTES
        if d_idx < 0 or d_idx >= tile_count:
            raise PlanEmitterError(
                f"Input reloc offset {off} outside input templates.", code="RELOC_RANGE"
            )
        if int(reloc.width) != int(ps.RelocWidth.W32):
            raise PlanEmitterError(
                "Input TILE relocations must be width32 BASE_PLUS_OFFSET.",
                code="RELOC_WIDTH",
            )
        relocs_by_desc[d_idx].append(reloc)
    out_templates = bytearray()
    out_relocs: list[ps.Reloc] = []
    for idx in range(tile_count):
        for space in insertion_at.get(idx, ()):
            b = by_space[space]
            sb = emit_op_set_base_template(
                space,
                bo_slot=int(b.bo_slot),
                bo_byte_offset=int(b.bo_byte_offset),
                kind=int(b.kind),
                irq_fence=bool(b.irq_fence),
                template_byte_offset=len(out_templates),
                hw_config=hw_config,
            )
            out_templates += sb.template
            out_relocs.append(sb.reloc)
        tile_start = len(out_templates)
        out_templates += input_templates[idx]
        shift = tile_start - idx * pp.HW_TILE_DESC_BYTES
        for rel in relocs_by_desc[idx]:
            out_relocs.append(ps.Reloc(
                template_byte_offset=int(rel.template_byte_offset) + shift,
                bo_slot=int(rel.bo_slot),
                bo_byte_offset=int(rel.bo_byte_offset),
                width=int(rel.width),
                kind=int(rel.kind),
                flags=int(rel.flags),
            ))
    out_bytes = bytes(out_templates)
    if validate:
        validate_op_set_base_ordering(out_bytes, out_relocs)
        # Re-validate buffer_count-aware reloc target slots with the caller-specified count.
        if out_relocs:
            ps.validate_relocations(
                tuple(out_relocs),
                buffer_count=int(buffer_count),
                templates_size=len(out_bytes),
                steps=(ps.Step(template_offset=0, template_size=len(out_bytes)),),
                templates=out_bytes,
            )
    _self_check_emitted_templates(
        out_bytes,
        hw_config,
        context=f"build_op_set_base_templates op_type={int(op_type)}",
    )
    return EmittedStepTemplates(
        templates=out_bytes,
        relocs=tuple(out_relocs),
        op_type=int(op_type),
        engine_id=int(engine_id),
        descriptor_count=len(out_bytes) // pp.HW_TILE_DESC_BYTES,
    )


__all__ = [
    "PlanEmitterError",
    "EmittedStepTemplates",
    "OpSetBaseTemplate",
    "SetBaseBinding",
    "DEFAULT_MAX_K_CHUNK",
    "emit_step_templates",
    "emit_plan_templates",
    "validate_normalized_plan_for_emission",
    "make_op_set_base_template",
    "emit_op_set_base_template",
    "build_op_set_base_templates",
    "validate_op_set_base_ordering",
]
