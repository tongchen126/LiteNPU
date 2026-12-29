#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 6 P6-SPEC single-source HWTileDesc descriptor contract tests.

Covers:
  * generated Python/C descriptor field + bitfield layout and pack/unpack helpers;
  * closed per-op/submode rule, feature, span, align, and accounting reference evaluator
    parity between generated Python and generated freestanding C tables;
  * positive representative descriptors built with the current compiler
    `plan_emitter.py` packing helpers (all HWOpMode + DMAOpSubMode values) and explicit
    reference span/feature/account expectations;
  * negative validation/feature/config/accounting cases;
  * structural schema rejection of invalid spec mutations;
  * generator `--check` freshness and tamper detection for all generated artifacts;
  * read-only independence of `compiler/emulator.py` (no generator imports).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    AddrSpaceID,
    DescOpcode,
    DType,
    HWTileDesc,
    HWOpMode,
    HardwareConfig,
    DescOpcode as _DO,
    get_build_dir,
    get_tool_env,
    pack_addr_space_cfg,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import _plan_contract_gen as plan_gen  # noqa: E402
from litenpu.compiler import plan_emitter as pe  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from tools import gen_contracts  # noqa: E402

_WORK = get_build_dir("refactor", "P7", "W0_A", "test_descriptor_contract_gen")
_INT32 = int(DType.INT32)
_INT8 = int(DType.INT8)
_UINT8 = int(DType.UINT8)
_INT4 = int(DType.INT4)
_DMA_BYTES = 16
_TM = _TN = _TK = 16
_SIMD_K = 8
_LANES = 8
_FULL_FEATS = 0x0F
_DTYPE_MASK = 0x3FE  # INT8..FP32 bits 1..9


# --- Reference packing through current plan_emitter helpers -------------------------------------

def _flags(**kw) -> int:
    args = dict(
        accum_init=False, accum_out=False, per_channel=False,
        op_mode=0, in_dtype=0, w_dtype=0, m_valid=0, out_dtype=0,
        fused_lut=False, asym_w_zp=False, modifier_flag=False,
        spatial_im2col=False,
    )
    args.update(kw)
    ref = pe._pack_flags_word(**args)
    gen = hwd.pack_field_word("flags", {
        "accum_init": 1 if args["accum_init"] else 0,
        "accum_out": 1 if args["accum_out"] else 0,
        "per_channel": 1 if args["per_channel"] else 0,
        "op_mode": args["op_mode"],
        "in_dtype": args["in_dtype"],
        "w_dtype": args["w_dtype"],
        "m_valid": args["m_valid"],
        "out_dtype": args["out_dtype"],
        "fused_lut": 1 if args["fused_lut"] else 0,
        "asym_w_zp": 1 if args["asym_w_zp"] else 0,
        "modifier": 1 if args["modifier_flag"] else 0,
        "spatial_im2col": 1 if args["spatial_im2col"] else 0,
    })
    assert ref == gen, (hex(ref), hex(gen))
    return ref


def _quant(out_zp=0, clamp_min=0, clamp_max=127, out_dtype=_INT8, **kw) -> int:
    args = dict(
        out_zp=out_zp, clamp_min=clamp_min, clamp_max=clamp_max, out_dtype=out_dtype,
        reuse_epi=kw.get("reuse_epi", False),
        sp_cache_reset=kw.get("sp_cache_reset", False),
        tile_blocked_in=kw.get("tile_blocked_in", False),
        reuse_lut=kw.get("reuse_lut", False),
    )
    ref = pe._pack_quant_cfg_word(**args)
    gen = hwd.pack_field_word("quant_cfg", {
        "out_zp": out_zp & 0xFF,
        "clamp_min": pe._pack_clamp_byte(clamp_min, out_dtype) & 0xFF,
        "clamp_max": pe._pack_clamp_byte(clamp_max, out_dtype) & 0xFF,
        "reuse_epi": 1 if args["reuse_epi"] else 0,
        "sp_cache_reset": 1 if args["sp_cache_reset"] else 0,
        "tile_blocked_in": 1 if args["tile_blocked_in"] else 0,
        "reuse_lut": 1 if args["reuse_lut"] else 0,
        "win_sw_hi": 0, "win_sh_hi": 0, "win_kw_hi": 0, "win_kh_hi": 0,
    })
    assert ref == gen, (hex(ref), hex(gen))
    return ref


def _window(kh, kw, sh=1, sw=1, dh=1, dw=1, aux=0, *, hi_bits=False) -> int:
    ref = pe._pack_window_cfg_word(kh, kw, sh, sw, dh, dw, aux)
    gen = hwd.pack_field_word("window_cfg", {
        "kh_lo": kh & 0xF, "kw_lo": kw & 0xF, "sh_lo": sh & 0xF, "sw_lo": sw & 0xF,
        "dh": dh & 0xF, "dw": dw & 0xF, "aux": aux & 0xFF,
    })
    assert ref == gen, (hex(ref), hex(gen))
    if hi_bits:
        hi_ref = pe._pack_win_hi_bits(kh, kw, sh, sw)
        hi_gen = (
            ((kh >> 4) & 1) << 31 | ((kw >> 4) & 1) << 30 |
            ((sh >> 4) & 1) << 29 | ((sw >> 4) & 1) << 28
        )
        assert hi_ref == hi_gen
    return ref


def _pad_zp(pad_t=0, pad_l=0, in2_zp=0, in_zp=0) -> int:
    ref = pe._pack_pad_zp_cfg_word(pad_t, pad_l, in2_zp, in_zp)
    gen = hwd.pack_field_word("pad_zp_cfg", {
        "pad_t": pad_t, "pad_l": pad_l, "in2_zp": in2_zp, "in_zp": in_zp,
    })
    assert ref == gen, (hex(ref), hex(gen))
    return ref


def _addr(**kw) -> int:
    args = dict(
        in_space=int(AddrSpaceID.RAW), weight_space=int(AddrSpaceID.RAW),
        epi_space=int(AddrSpaceID.RAW), out_space=int(AddrSpaceID.RAW),
        in2_space=int(AddrSpaceID.RAW), lut_space=int(AddrSpaceID.RAW),
        irq_fence=0, op_space_id=0, desc_opcode=int(DescOpcode.TILE),
    )
    args.update(kw)
    ref = pack_addr_space_cfg(**args)
    gen = hwd.pack_addr_space_cfg(**args)
    assert ref == gen, (hex(ref), hex(gen))
    return ref


def _desc(fields: dict) -> tuple[int, ...]:
    vals = {name: 0 for name in hwd.HWD_FIELD_NAMES}
    vals.update(fields)
    raw = HWTileDesc(**vals).pack()
    words = hwd.pack_hwd_words(fields)
    assert words == HWTileDesc(**vals).to_words()
    assert hwd.pack_hwd_bytes(words) == raw
    assert hwd.unpack_hwd_words(raw) == words
    return words


_DEFAULT_CASE_INPUTS = dict(
    tile_m=_TM, tile_n=_TN, tile_k=_TK, simd_k=_SIMD_K, lanes_n=_LANES,
    dma_bytes=_DMA_BYTES, feature_mask=_FULL_FEATS, dtype_mask=_DTYPE_MASK,
    onchip_bytes=0,
)


def _case_inputs(overrides: dict) -> dict:
    """Resolve evaluator/device inputs from per-case overrides (deterministic defaults)."""
    inputs = dict(_DEFAULT_CASE_INPUTS)
    for key in inputs:
        if key in overrides:
            inputs[key] = int(overrides[key])
    inputs["check_config"] = bool(overrides.get("check_config", True))
    return inputs


def _py_eval(words, overrides: dict, *, check_config: bool | None = None):
    inputs = _case_inputs(overrides)
    if check_config is not None:
        inputs["check_config"] = bool(check_config)
    return hwd.evaluate_descriptor(words, **inputs)


# --- Positive reference descriptors (all HWOpMode + DMAOpSubMode) -------------------------------

def _build_positive_cases() -> list[tuple[str, tuple[int, ...], dict, dict]]:
    S_IN = int(AddrSpaceID.INPUT)
    S_W = int(AddrSpaceID.WEIGHTS)
    S_ARENA = int(AddrSpaceID.ARENA)
    S_OUT = int(AddrSpaceID.OUTPUT)
    S_AUX = int(AddrSpaceID.AUX_KV)
    S_LUT = int(AddrSpaceID.LUT)
    S_ONCHIP = int(AddrSpaceID.ONCHIP)
    cases: list[tuple[str, tuple[int, ...], dict, dict]] = []

    # 1. Plain W8 GEMM.
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=True, op_mode=0,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "quant_cfg": _quant(), "addr_space_cfg": _addr(
            in_space=S_IN, weight_space=S_W, epi_space=S_LUT, out_space=S_OUT,
        ),
    })
    cases.append(("gemm_w8", c, {}, {
        "features": 0, "mask": 90, "op": "GEMM",
        "ops": {"in": (1, S_IN, 0, 256, 1), "weight": (1, S_W, 0, 256, 1),
                "epi": (1, S_LUT, 0, 192, 16), "out": (1, S_OUT, 0, 256, 1)},
        "min": [0, 256, 0, 256, 256, 0, 192, 0],
    }))

    # 2. GEMM W4 group-quant spatial im2col + fused LUT + asym zp + UINT8 input.
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=True, op_mode=0,
                        in_dtype=_UINT8, w_dtype=_INT4, out_dtype=_INT8,
                        fused_lut=True, asym_w_zp=True, modifier_flag=True,
                        spatial_im2col=True),
        "in_row_stride": 32, "out_row_stride": 16, "k_len": 32,
        "quant_cfg": _quant(sp_cache_reset=True) | pe._pack_win_hi_bits(1, 1, 1, 1),
        "in2_base": 2,  # c_blks=2, ow_start=0
        "spatial_cfg": (2 << 16) | 2,
        "window_cfg": _window(1, 1, 1, 1, 1, 1, 0x10),  # grp_kt_shift=1 -> group_size=32
        "tile_coord": (2 << 16) | 0,  # out_w=2, oh_start=0
        "addr_space_cfg": _addr(in_space=S_IN, weight_space=S_W, epi_space=S_LUT,
                                out_space=S_OUT, lut_space=S_LUT),
    })
    cases.append(("gemm_w4_group_spatial_fused_asym", c, {}, {
        "features": 0x0B, "mask": 90, "op": "GEMM",
        "ops": {"in": (1, S_IN, 0, 128, 1), "weight": (1, S_W, 0, 288, 1),
                "epi": (1, S_LUT, 0, 192, 16), "out": (1, S_OUT, 0, 256, 1),
                "lut": (1, S_LUT, 0, 256, 1)},
        "min": [0, 288, 0, 128, 256, 0, 256, 0],
    }))

    # 3. GEMM tile_blocked_in span (tm * k_len).
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=True, op_mode=0,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 8, "out_row_stride": 16, "k_len": 16,
        "quant_cfg": _quant(tile_blocked_in=True),
        "addr_space_cfg": _addr(in_space=S_IN, weight_space=S_W, epi_space=S_LUT, out_space=S_OUT),
    })
    cases.append(("gemm_tile_blocked_in", c, {}, {
        "features": 0, "mask": 90, "op": "GEMM",
        "ops": {"in": (1, S_IN, 0, 256, 1), "weight": (1, S_W, 0, 256, 1),
                "epi": (1, S_LUT, 0, 192, 16), "out": (1, S_OUT, 0, 256, 1)},
        "min": [0, 256, 0, 256, 256, 0, 192, 0],
    }))

    # 4. DW_CONV.
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=True, op_mode=1,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8, fused_lut=True),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "quant_cfg": _quant() | pe._pack_win_hi_bits(3, 3, 1, 1),
        "spatial_cfg": (4 << 16) | 4,
        "window_cfg": _window(3, 3, 1, 1, 1, 1, 0),
        "tile_coord": 2 << 16,
        "addr_space_cfg": _addr(in_space=S_IN, weight_space=S_W, epi_space=S_LUT,
                                out_space=S_OUT, lut_space=S_LUT),
    })
    cases.append(("dwconv", c, {}, {
        "features": 0x03, "mask": 90, "op": "DW_CONV",
        "ops": {"in": (1, S_IN, 0, 256, 1), "weight": (1, S_W, 0, 144, 1),
                "epi": (1, S_LUT, 0, 192, 16), "out": (1, S_OUT, 0, 256, 1),
                "lut": (1, S_LUT, 0, 256, 1)},
        "min": [0, 144, 0, 256, 256, 0, 256, 0],
    }))

    # 5. MAXPOOL with POOL_BYPASS + fused LUT (skips epi span).
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, op_mode=2,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8, fused_lut=True),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "quant_cfg": _quant() | pe._pack_win_hi_bits(2, 2, 2, 2),
        "spatial_cfg": (4 << 16) | 4,
        "window_cfg": _window(2, 2, 2, 2, 1, 1, 4),
        "tile_coord": 2 << 16,
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT, lut_space=S_LUT),
    })
    cases.append(("maxpool_bypass_fused", c, {}, {
        "features": 0x03, "mask": 88, "op": "MAXPOOL",
        "ops": {"in": (1, S_IN, 0, 256, 1), "epi": (0, 0, 0, 0, 0),
                "out": (1, S_OUT, 0, 256, 1), "lut": (1, S_LUT, 0, 256, 1)},
        "min": [0, 0, 0, 256, 256, 0, 256, 0],
    }))

    # 6. AVGPOOL with EXCLUDE_PAD.
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, op_mode=3,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "quant_cfg": _quant() | pe._pack_win_hi_bits(2, 2, 2, 2),
        "spatial_cfg": (4 << 16) | 4,
        "window_cfg": _window(2, 2, 2, 2, 1, 1, 2),
        "tile_coord": 2 << 16,
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT),
    })
    cases.append(("avgpool_exclude_pad", c, {}, {
        "features": 0x02, "mask": 88, "op": "AVGPOOL",
        "ops": {"in": (1, S_IN, 0, 256, 1), "epi": (1, S_LUT, 0, 192, 16),
                "out": (1, S_OUT, 0, 256, 1)},
        "min": [0, 0, 0, 256, 256, 0, 192, 0],
    }))

    # 7. ELEMWISE_ADD with fused LUT epi span extension (max(32, 320)).
    c = _desc({
        "flags": _flags(op_mode=4, in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8,
                        fused_lut=True),
        "in_row_stride": 32, "in2_stride": 32, "out_row_stride": 32, "k_len": 32,
        "quant_cfg": _quant(), "spatial_cfg": 4,
        "pad_zp_cfg": _pad_zp(in_zp=1, in2_zp=2),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT,
                                in2_space=S_AUX, lut_space=0),
    })
    cases.append(("elemwise_add_fused", c, {}, {
        "features": 0x01, "mask": 120, "op": "ELEMWISE_ADD",
        "ops": {"in": (1, S_IN, 0, 128, 1), "in2": (1, S_AUX, 0, 128, 1),
                "epi": (1, S_LUT, 0, 320, 16), "out": (1, S_OUT, 0, 128, 1)},
        "min": [0, 0, 0, 128, 128, 128, 320, 0],
    }))

    # 8. ELEMWISE_MUL with modifier broadcast in2.
    c = _desc({
        "flags": _flags(op_mode=5, in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8,
                        modifier_flag=True),
        "in_row_stride": 32, "in2_stride": 48, "out_row_stride": 32, "k_len": 32,
        "quant_cfg": _quant(), "spatial_cfg": 4, "pad_zp_cfg": _pad_zp(in_zp=0, in2_zp=0),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT, in2_space=S_AUX),
    })
    cases.append(("elemwise_mul_bcast", c, {}, {
        "features": 0x01, "mask": 120, "op": "ELEMWISE_MUL",
        "ops": {"in": (1, S_IN, 0, 128, 1), "in2": (1, S_AUX, 0, 32, 1),
                "epi": (1, S_LUT, 0, 32, 16), "out": (1, S_OUT, 0, 128, 1)},
        "min": [0, 0, 0, 128, 128, 32, 32, 0],
    }))

    # 9. LUT_ACT with LUT offset in in2_stride.
    c = _desc({
        "flags": _flags(op_mode=6), "in_row_stride": 32, "out_row_stride": 32,
        "k_len": 32, "in2_stride": 64, "spatial_cfg": 2,
        "addr_space_cfg": _addr(in_space=S_IN, out_space=S_OUT, lut_space=S_LUT),
    })
    cases.append(("lut_act", c, {}, {
        "features": 0x01, "mask": 88, "op": "LUT_ACT",
        "ops": {"in": (1, S_IN, 0, 64, 1), "out": (1, S_OUT, 0, 64, 1),
                "lut": (1, S_LUT, 64, 256, 1)},
        "min": [0, 0, 0, 64, 64, 0, 320, 0],
    }))

    # 10-13. DMA_2D submodes.
    c = _desc({
        "flags": _flags(op_mode=7), "in_row_stride": 32, "out_row_stride": 32,
        "k_len": 32, "spatial_cfg": 3, "window_cfg": _window(0, 0, 1, 1, 1, 1, 0),
        "addr_space_cfg": _addr(in_space=S_IN, out_space=S_OUT),
    })
    cases.append(("dma_copy_2d", c, {}, {
        "features": 0x01, "mask": 24, "op": "DMA_2D_OP", "sub": "COPY_2D",
        "ops": {"in": (1, S_IN, 0, 96, 1), "out": (1, S_OUT, 0, 96, 1)},
        "min": [0, 0, 0, 96, 96, 0, 0, 0],
    }))

    c = _desc({
        "flags": _flags(op_mode=7), "out_row_stride": 32, "k_len": 32,
        "spatial_cfg": 3, "window_cfg": _window(0, 0, 1, 1, 1, 1, 1),
        "pad_zp_cfg": 0x5A,
        "addr_space_cfg": _addr(out_space=S_OUT),
    })
    cases.append(("dma_fill_const", c, {}, {
        "features": 0x01, "mask": 16, "op": "DMA_2D_OP", "sub": "FILL_CONST",
        "ops": {"out": (1, S_OUT, 0, 96, 1)},
        "min": [0, 0, 0, 0, 96, 0, 0, 0],
    }))

    c = _desc({
        "flags": _flags(op_mode=7), "in_row_stride": 32, "out_row_stride": 64,
        "k_len": 16, "spatial_cfg": (2 << 16) | 2,
        "window_cfg": _window(0, 0, 2, 2, 1, 1, 2),
        "addr_space_cfg": _addr(in_space=S_IN, out_space=S_OUT),
    })
    cases.append(("dma_resize_nn", c, {}, {
        "features": 0x01, "mask": 24, "op": "DMA_2D_OP", "sub": "RESIZE_NN",
        "ops": {"in": (1, S_IN, 0, 64, 1), "out": (1, S_OUT, 0, 256, 1)},
        "min": [0, 0, 0, 64, 256, 0, 0, 0],
    }))

    c = _desc({
        "flags": _flags(op_mode=7), "in_row_stride": 16, "out_row_stride": 16,
        "k_len": 16, "spatial_cfg": 2, "tile_coord": 8,
        "window_cfg": _window(0, 0, 1, 1, 1, 1, 3),
        "addr_space_cfg": _addr(in_space=S_IN, out_space=S_OUT, in2_space=S_AUX),
    })
    cases.append(("dma_gather_rows", c, {}, {
        "features": 0x01, "mask": 56, "op": "DMA_2D_OP", "sub": "GATHER_ROWS",
        "ops": {"in": (1, S_IN, 0, 128, 1), "in2": (1, S_AUX, 0, 16, 16),
                "out": (1, S_OUT, 0, 32, 1)},
        "min": [0, 0, 0, 128, 32, 16, 0, 0],
    }))

    # 14. TRANSPOSE_2D.
    c = _desc({
        "flags": _flags(op_mode=8, in_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "tile_coord": 5,
        "pad_zp_cfg": _pad_zp(in_zp=0x80),
        "addr_space_cfg": _addr(in_space=S_IN, out_space=S_OUT),
    })
    cases.append(("transpose_2d", c, {}, {
        "features": 0x04, "mask": 24, "op": "TRANSPOSE_2D",
        "ops": {"in": (1, S_IN, 0, 256, 1), "out": (1, S_OUT, 0, 80, 1)},
        "min": [0, 0, 0, 256, 80, 0, 0, 0],
    }))

    # 15. BMM_DYN W8 + fused LUT in weight_base/weight_space.
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=True, op_mode=9,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8,
                        fused_lut=True),
        "in_row_stride": 16, "out_row_stride": 16, "in2_stride": 16, "k_len": 16,
        "spatial_cfg": 4, "tile_coord": 5, "weight_base": 32,
        "quant_cfg": _quant(),
        "addr_space_cfg": _addr(in_space=S_IN, weight_space=S_LUT, epi_space=S_LUT,
                                out_space=S_OUT, in2_space=S_AUX),
    })
    cases.append(("bmm_w8_fused_lut", c, {}, {
        "features": 0x05, "mask": 120, "op": "BMM_DYN",
        "ops": {"in": (1, S_IN, 0, 256, 1), "in2": (1, S_AUX, 0, 256, 1),
                "epi": (1, S_LUT, 0, 192, 16), "out": (1, S_OUT, 0, 256, 1),
                "weight": (1, S_LUT, 32, 256, 1)},
        "min": [0, 0, 0, 256, 256, 256, 288, 0],
    }))

    # 16. BMM_DYN transposed modifier, scalar epilogue.
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=False, op_mode=9,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8,
                        modifier_flag=True),
        "in_row_stride": 16, "out_row_stride": 16, "in2_stride": 16, "k_len": 16,
        "spatial_cfg": 0, "tile_coord": 5, "quant_cfg": _quant(),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT,
                                in2_space=S_AUX),
    })
    cases.append(("bmm_transposed_scalar_epi", c, {}, {
        "features": 0x04, "mask": 120, "op": "BMM_DYN",
        "ops": {"in": (1, S_IN, 0, 256, 1), "in2": (1, S_AUX, 0, 80, 1),
                "epi": (1, S_LUT, 0, 16, 16), "out": (1, S_OUT, 0, 256, 1)},
        "min": [0, 0, 0, 256, 256, 80, 16, 0],
    }))

    # 17. LAYERNORM per-channel epilogue span.
    c = _desc({
        "flags": _flags(op_mode=10, in_dtype=_INT8, out_dtype=_INT8, per_channel=True),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "spatial_cfg": (8 << 16) | 2, "quant_cfg": _quant(),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT),
    })
    cases.append(("layernorm_per_channel", c, {}, {
        "features": 0x04, "mask": 88, "op": "LAYERNORM",
        "ops": {"in": (1, S_IN, 0, 32, 1), "epi": (1, S_LUT, 0, 112, 16),
                "out": (1, S_OUT, 0, 32, 1)},
        "min": [0, 0, 0, 32, 32, 0, 112, 0],
    }))

    # 18. RMSNORM broadcast rows.
    c = _desc({
        "flags": _flags(op_mode=11, in_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 32, "out_row_stride": 32, "k_len": 32,
        "spatial_cfg": 3, "quant_cfg": _quant(),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT),
    })
    cases.append(("rmsnorm_broadcast", c, {}, {
        "features": 0x04, "mask": 88, "op": "RMSNORM",
        "ops": {"in": (1, S_IN, 0, 96, 1), "epi": (1, S_LUT, 0, 32, 16),
                "out": (1, S_OUT, 0, 96, 1)},
        "min": [0, 0, 0, 96, 96, 0, 32, 0],
    }))

    # 19. ROW_SOFTMAX causal.
    c = _desc({
        "flags": _flags(op_mode=12, in_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "spatial_cfg": (8 << 16) | 2, "window_cfg": _window(0, 0, 1, 1, 1, 1, 1),
        "tile_coord": 8, "quant_cfg": _quant(),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT),
    })
    cases.append(("row_softmax_causal", c, {}, {
        "features": 0x04, "mask": 88, "op": "ROW_SOFTMAX",
        "ops": {"in": (1, S_IN, 0, 32, 1), "epi": (1, S_LUT, 0, 16, 16),
                "out": (1, S_OUT, 0, 32, 1)},
        "min": [0, 0, 0, 32, 32, 0, 16, 0],
    }))

    # 20. ROW_SOFTMAX non-causal.
    c = _desc({
        "flags": _flags(op_mode=12, in_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "spatial_cfg": 2, "quant_cfg": _quant(),
        "addr_space_cfg": _addr(in_space=S_IN, epi_space=S_LUT, out_space=S_OUT),
    })
    cases.append(("row_softmax_noncausal", c, {}, {
        "features": 0x04, "mask": 88, "op": "ROW_SOFTMAX",
        "ops": {"in": (1, S_IN, 0, 32, 1), "epi": (1, S_LUT, 0, 16, 16),
                "out": (1, S_OUT, 0, 32, 1)},
        "min": [0, 0, 0, 32, 32, 0, 16, 0],
    }))

    # 21-22. OP_SET_BASE / OP_NOP_FENCE pseudo-descriptors.
    sb = hwd.make_set_base_words(2, 0x123456789ABCDEF0, 1)
    assert sb == HWTileDesc.make_set_base(2, 0x123456789ABCDEF0, True).to_words()
    cases.append(("op_set_base", sb, {}, {
        "features": 0, "mask": 0, "desc": "OP_SET_BASE", "op": None, "ops": {}, "min": [0] * 8,
    }))
    nop = hwd.make_nop_fence_words(1)
    assert nop == HWTileDesc.make_nop_fence(1).to_words()
    cases.append(("op_nop_fence", nop, {}, {
        "features": 0, "mask": 0, "desc": "OP_NOP_FENCE", "op": None, "ops": {}, "min": [0] * 8,
    }))

    # 23. ONCHIP space accounting (does not set bindable space mask).
    c = _desc({
        "flags": _flags(op_mode=7), "in_row_stride": 32, "out_row_stride": 32,
        "k_len": 32, "spatial_cfg": 3, "window_cfg": _window(0, 0, 1, 1, 1, 1, 0),
        "addr_space_cfg": _addr(in_space=S_ONCHIP, out_space=S_ONCHIP),
    })
    cases.append(("dma_copy_onchip", c, {"onchip_bytes": 4096}, {
        "features": 0x01, "mask": 0, "op": "DMA_2D_OP", "sub": "COPY_2D",
        "ops": {"in": (1, S_ONCHIP, 0, 96, 1), "out": (1, S_ONCHIP, 0, 96, 1)},
        "min": [0] * 8,
    }))

    # 24. GEMM with non-dma-aligned epilogue offset: `operand.align` is metadata only
    # (computed/returned, not enforced as operand offset alignment).
    c = _desc({
        "flags": _flags(accum_init=True, accum_out=True, per_channel=True, op_mode=0,
                        in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "epi_base": 8,
        "quant_cfg": _quant(), "addr_space_cfg": _addr(
            in_space=S_IN, weight_space=S_W, epi_space=S_LUT, out_space=S_OUT,
        ),
    })
    cases.append(("gemm_epi_offset_nonaligned_metadata_only", c, {}, {
        "features": 0, "mask": 90, "op": "GEMM",
        "ops": {"in": (1, S_IN, 0, 256, 1), "weight": (1, S_W, 0, 256, 1),
                "epi": (1, S_LUT, 8, 192, 16), "out": (1, S_OUT, 0, 256, 1)},
        "min": [0, 256, 0, 256, 256, 0, 200, 0],
    }))
    return cases


def _build_negative_cases(positive_by_name: dict[str, tuple[int, ...]]) -> list[tuple[str, tuple[int, ...], dict, dict]]:
    def mut(name: str, **changes) -> tuple[int, ...]:
        words = list(positive_by_name[name])
        offsets = hwd.HWD_FIELD_OFFSETS
        for field, value in changes.items():
            idx = hwd.HWD_FIELD_INDEX[field]
            if isinstance(value, dict):
                words[idx] = hwd.pack_field_word(field, value)
            else:
                words[idx] = value & 0xFFFFFFFF
        return tuple(words)
    S_IN = int(AddrSpaceID.INPUT)
    S_OUT = int(AddrSpaceID.OUTPUT)
    S_AUX = int(AddrSpaceID.AUX_KV)
    S_LUT = int(AddrSpaceID.LUT)
    S_ONCHIP = int(AddrSpaceID.ONCHIP)
    negatives: list[tuple[str, tuple[int, ...], dict, dict]] = []
    negatives.append(("neg_gemm_k_not_multiple", mut("gemm_w8", k_len=24), {}, {"error": "EINVAL", "id": "gemm_k_len_multiple_tk_if_pow2"}))
    negatives.append(("neg_gemm_k_zero", mut("gemm_w8", k_len=0), {}, {"error": "EINVAL", "id": "gemm_k_len_min_tile_k"}))
    negatives.append(("neg_gemm_bad_in_dtype", mut("gemm_w8", flags={
        "in_dtype": _INT32, "w_dtype": _INT8, "out_dtype": _INT8, "op_mode": 0,
        "accum_init": 1, "accum_out": 1, "per_channel": 1,
    }), {}, {"error": "EINVAL", "id": "gemm_in_dtype_8bit"}))
    negatives.append(("neg_gemm_w8_modifier", mut("gemm_w8", flags={
        "op_mode": 0, "in_dtype": _INT8, "w_dtype": _INT8, "out_dtype": _INT8,
        "accum_init": 1, "accum_out": 1, "per_channel": 1, "modifier": 1,
    }), {}, {"error": "EINVAL", "id": "gemm_modifier_requires_w4"}))
    negatives.append(("neg_gemm_spatial_cblks_overflow", mut(
        "gemm_w4_group_spatial_fused_asym", in_row_stride=16,
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_c_blks_fit_row_stride"}))
    negatives.append(("neg_gemm_spatial_cblks_zero", mut(
        "gemm_w4_group_spatial_fused_asym", in2_base=0,
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_c_blks_nonzero"}))
    negatives.append(("neg_gemm_spatial_stride_lt_tk", mut(
        "gemm_w4_group_spatial_fused_asym", in_row_stride=8,
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_in_row_stride_ge_tk"}))
    negatives.append(("neg_gemm_raw_space", mut("gemm_w8", addr_space_cfg=_addr(
        in_space=0, weight_space=1, epi_space=S_LUT, out_space=S_OUT,
    )), {}, {"error": "EINVAL", "id": "account_in_raw_space"}))
    negatives.append(("neg_gemm_feature_missing", positive_by_name["gemm_w4_group_spatial_fused_asym"],
                      {"feature_mask": 0x03}, {"error": "EINVAL", "id": "feature_mask_mismatch"}))
    negatives.append(("neg_lut_config_alignment", mut("lut_act", k_len=24),
                      {"check_config": False}, {"error": None, "id": None}))
    negatives.append(("neg_lut_config_alignment_full", mut("lut_act", k_len=24),
                      {}, {"error": "EINVAL", "id": "lut_act_row_bytes_dma_aligned"}))
    negatives.append(("neg_gather_vocab_zero", mut("dma_gather_rows", tile_coord=0),
                      {}, {"error": "EINVAL", "id": "dma_gather_vocab_rows_nonzero"}))
    negatives.append(("neg_dma_unknown_submode", mut("dma_copy_2d", window_cfg=_window(0, 0, 1, 1, 1, 1, 7)),
                      {}, {"error": "EINVAL", "id": "unknown_dma_submode"}))
    negatives.append(("neg_unknown_op_mode", mut("gemm_w8", flags=_flags(
        op_mode=13, in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8,
    )), {}, {"error": "EINVAL", "id": "unknown_hw_op_mode"}))
    negatives.append(("neg_unknown_desc_opcode", mut("gemm_w8", addr_space_cfg=_addr(
        in_space=S_IN, weight_space=1, epi_space=S_LUT, out_space=S_OUT,
        desc_opcode=15,
    )), {}, {"error": "EINVAL", "id": "unknown_desc_opcode"}))
    negatives.append(("neg_set_base_space7", _desc({
        "addr_space_cfg": _addr(op_space_id=7, desc_opcode=1),
    }), {}, {"error": "EINVAL", "id": "set_base_space_in_range"}))
    negatives.append(("neg_set_base_reserved_bit", _desc({
        "in_base": 0,
        "addr_space_cfg": _addr(op_space_id=2, desc_opcode=1) | (1 << 18),
    }), {}, {"error": "EINVAL", "id": "set_base_reserved_space_bits_zero"}))
    negatives.append(("neg_nop_fence_reserved_bit", tuple(
        list(hwd.make_nop_fence_words(1))[:15] + [hwd.make_nop_fence_words(1)[15] | (1 << 18)]
    ), {}, {"error": "EINVAL", "id": "nop_fence_reserved_space_bits_zero"}))
    negatives.append(("neg_tile_reserved_bit", tuple(
        [positive_by_name["gemm_w8"][i] | ((1 << 18) if i == 15 else 0) for i in range(16)]
    ), {}, {"error": "EINVAL", "id": "tile_reserved_space_bits_zero"}))
    negatives.append(("neg_tile_m_valid_gt_tm", mut("gemm_w8", flags={
        "op_mode": 0, "in_dtype": _INT8, "w_dtype": _INT8, "out_dtype": _INT8,
        "accum_init": 1, "accum_out": 1, "per_channel": 1, "m_valid": 17,
    }), {}, {"error": "EINVAL", "id": "tile_m_valid_within_tm"}))
    negatives.append(("neg_transpose_req_n_gt_tn", mut("transpose_2d", tile_coord=17),
                      {}, {"error": "EINVAL", "id": "transpose_req_n_le_tn"}))
    negatives.append(("neg_avgpool_exclude_pad_invalid", mut(
        "avgpool_exclude_pad", window_cfg=_window(2, 2, 2, 2, 1, 1, 4),
    ), {"check_config": False}, {"error": None, "id": None}))
    negatives.append(("neg_avgpool_exclude_pad_invalid_full", mut(
        "avgpool_exclude_pad", window_cfg=_window(2, 2, 2, 2, 1, 1, 4),
    ), {}, {"error": "EINVAL", "id": "avgpool_spatial_config_valid"}))
    negatives.append(("neg_maxpool_exclude_pad_invalid", mut(
        "maxpool_bypass_fused", window_cfg=_window(2, 2, 2, 2, 1, 1, 6),
    ), {}, {"error": "EINVAL", "id": "maxpool_spatial_config_valid"}))
    negatives.append(("neg_layernorm_aux_nonzero", mut(
        "layernorm_per_channel", window_cfg=_window(0, 0, 1, 1, 1, 1, 1),
    ), {}, {"error": "EINVAL", "id": "layernorm_aux_zero"}))
    negatives.append(("neg_softmax_causal_bad_max", mut(
        "row_softmax_causal", tile_coord=6,
    ), {}, {"error": "EINVAL", "id": "row_softmax_causal_geometry"}))
    negatives.append(("neg_onchip_capacity_zero", positive_by_name["dma_copy_onchip"],
                      {"onchip_bytes": 0}, {"error": "EACCES", "id": None}))
    negatives.append(("neg_onchip_capacity_small", positive_by_name["dma_copy_onchip"],
                      {"onchip_bytes": 32}, {"error": "EACCES", "id": None}))
    negatives.append(("neg_resize_pixel_bound", mut("dma_resize_nn", k_len=2048),
                      {"check_config": False}, {"error": None, "id": None}))
    negatives.append(("neg_resize_pixel_bound_full", mut("dma_resize_nn", k_len=2048),
                      {}, {"error": "EINVAL", "id": "dma_resize_pixel_bytes_bound"}))
    # RAW space on in2 for gather.
    negatives.append(("neg_gather_raw_in2_space", mut(
        "dma_gather_rows", addr_space_cfg=_addr(in_space=S_IN, out_space=S_OUT, in2_space=0),
    ), {}, {"error": "EINVAL", "id": "account_in2_raw_space"}))
    # Unknown dtype field encodings and unsupported dtype config masks.
    negatives.append(("neg_gemm_bad_w_dtype", mut("gemm_w8", flags=_flags(
        accum_init=True, accum_out=True, per_channel=True, op_mode=0,
        in_dtype=_INT8, w_dtype=15, out_dtype=_INT8,
    )), {}, {"error": "EINVAL", "id": "gemm_weight_dtype_8bit_or_4bit"}))
    negatives.append(("neg_gemm_unknown_in_dtype", mut("gemm_w8", flags=_flags(
        accum_init=True, accum_out=True, per_channel=True, op_mode=0,
        in_dtype=15, w_dtype=_INT8, out_dtype=_INT8,
    )), {}, {"error": "EINVAL", "id": "gemm_in_dtype_8bit"}))
    negatives.append(("neg_zero_dtype_mask", positive_by_name["gemm_w8"],
                      {"dtype_mask": 0}, {"error": "EINVAL", "id": "gemm_in_dtype_supported"}))
    negatives.append(("neg_missing_dtype_mask_uint8", positive_by_name["gemm_w4_group_spatial_fused_asym"],
                      {"dtype_mask": (1 << int(DType.INT8)) | (1 << int(DType.INT4))},
                      {"error": "EINVAL", "id": "gemm_in_dtype_supported"}))
    # Feature-mask missing POINTWISE / SPATIAL2D / TRANSFORMER requirements.
    negatives.append(("neg_feature_missing_pointwise", positive_by_name["elemwise_add_fused"],
                      {"feature_mask": 0x0E}, {"error": "EINVAL", "id": "feature_mask_mismatch"}))
    negatives.append(("neg_feature_missing_spatial2d", positive_by_name["dwconv"],
                      {"feature_mask": 0x0D}, {"error": "EINVAL", "id": "feature_mask_mismatch"}))
    negatives.append(("neg_feature_missing_transformer", positive_by_name["transpose_2d"],
                      {"feature_mask": 0x03}, {"error": "EINVAL", "id": "feature_mask_mismatch"}))
    # GEMM W4 group / spatial config negatives.
    negatives.append(("neg_gemm_group_shift_range", mut(
        "gemm_w4_group_spatial_fused_asym", window_cfg=_window(1, 1, 1, 1, 1, 1, 0x50),
    ), {}, {"error": "EINVAL", "id": "gemm_group_shift_range"}))
    negatives.append(("neg_gemm_w4_geometry", positive_by_name["gemm_w4_group_spatial_fused_asym"],
                      {"lanes_n": 2, "dma_bytes": 64},
                      {"error": "EINVAL", "id": "gemm_w4_geometry"}))
    negatives.append(("neg_gemm_spatial_k_len_mismatch", mut(
        "gemm_w4_group_spatial_fused_asym", k_len=16,
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_config_valid"}))
    negatives.append(("neg_gemm_spatial_aux_bit0", mut(
        "gemm_w4_group_spatial_fused_asym", window_cfg=_window(1, 1, 1, 1, 1, 1, 0x11),
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_config_valid"}))
    negatives.append(("neg_gemm_spatial_out_w_zero", mut(
        "gemm_w4_group_spatial_fused_asym", tile_coord=0,
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_config_valid"}))
    negatives.append(("neg_gemm_spatial_stride_unaligned", mut(
        "gemm_w4_group_spatial_fused_asym", in_row_stride=33,
    ), {}, {"error": "EINVAL", "id": "gemm_spatial_config_valid"}))
    # Elemwise / LUT / DMA alignment & length negatives.
    negatives.append(("neg_elemwise_add_row_unaligned", mut(
        "elemwise_add_fused", k_len=31,
    ), {}, {"error": "EINVAL", "id": "elemwise_add_row_bytes_dma_aligned"}))
    negatives.append(("neg_lut_act_k_zero", mut("lut_act", k_len=0),
                      {}, {"error": "EINVAL", "id": "lut_act_row_bytes_nonzero"}))
    negatives.append(("neg_dma_fill_row_unaligned", mut("dma_fill_const", k_len=24),
                      {}, {"error": "EINVAL", "id": "dma_row_bytes_dma_aligned"}))
    # Transpose / BMM negatives.
    negatives.append(("neg_transpose_fused_lut", mut("transpose_2d", flags=_flags(
        op_mode=8, in_dtype=_INT8, out_dtype=_INT8, fused_lut=True,
    )), {}, {"error": "EINVAL", "id": "transpose_no_fused_lut"}))
    negatives.append(("neg_transpose_stride_unaligned", mut("transpose_2d", in_row_stride=17),
                      {}, {"error": "EINVAL", "id": "transpose_in_row_stride_dma_aligned"}))
    negatives.append(("neg_bmm_k_len_zero", mut("bmm_w8_fused_lut", k_len=0),
                      {}, {"error": "EINVAL", "id": "bmm_k_len_min_tile_k"}))
    negatives.append(("neg_bmm_k_len_not_multiple", mut("bmm_w8_fused_lut", k_len=24),
                      {}, {"error": "EINVAL", "id": "bmm_k_len_multiple_tk_if_pow2"}))
    negatives.append(("neg_bmm_in2_stride_small", mut("bmm_w8_fused_lut", in2_stride=8),
                      {}, {"error": "EINVAL", "id": "bmm_in2_stride_ge_min"}))
    negatives.append(("neg_bmm_in2_stride_unaligned", mut("bmm_w8_fused_lut", in2_stride=17),
                      {}, {"error": "EINVAL", "id": "bmm_in2_stride_dma_aligned"}))
    negatives.append(("neg_bmm_k_valid_gt_k_len", mut("bmm_w8_fused_lut", spatial_cfg=32),
                      {}, {"error": "EINVAL", "id": "bmm_k_valid_le_k_len"}))
    # Spatial / norm / softmax config negatives.
    negatives.append(("neg_dw_in_row_stride_lt_tn", mut("dwconv", in_row_stride=8),
                      {}, {"error": "EINVAL", "id": "dw_in_row_stride_ge_tn"}))
    negatives.append(("neg_dw_spatial_config_aux2", mut(
        "dwconv", window_cfg=_window(3, 3, 1, 1, 1, 1, 2),
    ), {}, {"error": "EINVAL", "id": "dw_spatial_config_valid"}))
    negatives.append(("neg_dw_kernel_zero", mut(
        "dwconv", window_cfg=_window(0, 0, 1, 1, 1, 1, 0), quant_cfg=_quant(),
    ), {}, {"error": "EINVAL", "id": "dw_kernel_nonzero"}))
    negatives.append(("neg_layernorm_fused_lut", mut("layernorm_per_channel", flags=_flags(
        op_mode=10, in_dtype=_INT8, out_dtype=_INT8, per_channel=True, fused_lut=True,
    )), {}, {"error": "EINVAL", "id": "layernorm_no_fused_lut"}))
    negatives.append(("neg_layernorm_row_unaligned", mut("layernorm_per_channel", k_len=15),
                      {}, {"error": "EINVAL", "id": "layernorm_row_bytes_dma_aligned"}))
    negatives.append(("neg_layernorm_c_valid_oob", mut("layernorm_per_channel",
                                                      spatial_cfg=(17 << 16) | 2),
                      {}, {"error": "EINVAL", "id": "layernorm_c_valid_bounds"}))
    negatives.append(("neg_rmsnorm_aux_nonzero", mut(
        "rmsnorm_broadcast", window_cfg=_window(0, 0, 1, 1, 1, 1, 1),
    ), {}, {"error": "EINVAL", "id": "rmsnorm_aux_zero"}))
    negatives.append(("neg_rmsnorm_row_unaligned", mut("rmsnorm_broadcast", k_len=30),
                      {}, {"error": "EINVAL", "id": "rmsnorm_row_bytes_dma_aligned"}))
    negatives.append(("neg_rmsnorm_c_valid_oob", mut("rmsnorm_broadcast",
                                                    spatial_cfg=(33 << 16) | 3),
                      {}, {"error": "EINVAL", "id": "rmsnorm_c_valid_bounds"}))
    negatives.append(("neg_softmax_aux_bits", mut(
        "row_softmax_noncausal", window_cfg=_window(0, 0, 1, 1, 1, 1, 2),
    ), {}, {"error": "EINVAL", "id": "row_softmax_aux_bits"}))
    negatives.append(("neg_softmax_noncausal_c_valid_oob", mut(
        "row_softmax_noncausal", spatial_cfg=(17 << 16) | 2,
    ), {}, {"error": "EINVAL", "id": "row_softmax_c_valid_nonzero"}))
    negatives.append(("neg_softmax_causal_spatial_zero", mut("row_softmax_causal",
                                                             spatial_cfg=2),
                      {}, {"error": "EINVAL", "id": "row_softmax_causal_geometry"}))
    # Resize / gather config negatives.
    negatives.append(("neg_resize_zero_scale", mut(
        "dma_resize_nn", window_cfg=_window(0, 0, 0, 2, 1, 1, 2),
    ), {}, {"error": "EINVAL", "id": "dma_resize_scales_nonzero"}))
    negatives.append(("neg_resize_dims_zero", mut("dma_resize_nn", spatial_cfg=(0 << 16) | 2),
                      {}, {"error": "EINVAL", "id": "dma_resize_dims_nonzero"}))
    negatives.append(("neg_gather_in_stride_unaligned", mut("dma_gather_rows", in_row_stride=17),
                      {}, {"error": "EINVAL", "id": "dma_gather_in_row_stride_dma_aligned"}))
    negatives.append(("neg_gather_out_stride_unaligned", mut("dma_gather_rows", out_row_stride=17),
                      {}, {"error": "EINVAL", "id": "dma_gather_out_row_stride_dma_aligned"}))
    # Additional RAW-space operand roles + ONCHIP offset overflow.
    negatives.append(("neg_gemm_raw_weight_space", mut(
        "gemm_w8", addr_space_cfg=_addr(
            in_space=S_IN, weight_space=0, epi_space=S_LUT, out_space=S_OUT,
        ),
    ), {}, {"error": "EINVAL", "id": "account_weight_raw_space"}))
    negatives.append(("neg_lut_act_raw_lut_space", mut(
        "lut_act", addr_space_cfg=_addr(in_space=S_IN, out_space=S_OUT, lut_space=0),
    ), {}, {"error": "EINVAL", "id": "account_lut_raw_space"}))
    negatives.append(("neg_dma_fill_raw_out_space", mut(
        "dma_fill_const", addr_space_cfg=_addr(out_space=0),
    ), {}, {"error": "EINVAL", "id": "account_out_raw_space"}))
    negatives.append(("neg_onchip_offset_overflow", mut("dma_copy_onchip", out_base=0x10000),
                      {"onchip_bytes": 4096},
                      {"error": "EACCES", "id": "account_out_onchip_overflow"}))
    return negatives


class TestDescriptorContractGen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env(include_vivado=False)
        cls.plan_spec = json.loads((_REPO_ROOT / "spec/plan_contract.json").read_text(encoding="utf-8"))
        cls.cap_spec = json.loads((_REPO_ROOT / "spec/capability_geometry.json").read_text(encoding="utf-8"))
        positive_cases = _build_positive_cases()
        cls.positive_by_name = {name: words for name, words, _env, _exp in positive_cases}
        cls.negative_cases = _build_negative_cases(cls.positive_by_name)
        cls.positive_cases = positive_cases
        cls.all_cases = (
            [(name, words, overrides, True) for name, words, overrides, _exp in positive_cases]
            + [(name, words, overrides, bool(overrides.get("check_config", True)))
               for name, words, overrides, _exp in cls.negative_cases]
        )
        cls.c_probe = cls._compile_c_probe()
        cls.c_case_outputs = cls._run_c_probe(cls.c_probe)
        cls.mock_probe = cls._compile_mock_probe()
        cls.mock_outputs = cls._run_mock_probe(cls.mock_probe)

    @classmethod
    def _cc(cls) -> str:
        for name in ("gcc", "cc", "clang"):
            path = shutil.which(cls.env.get("CC", "") or name) if cls.env.get("CC") else shutil.which(name)
            if path:
                return path
        raise AssertionError("host C compiler is required for descriptor contract probe")

    @classmethod
    def _compile_c_probe(cls) -> Path:
        _WORK.mkdir(parents=True, exist_ok=True)
        all_cases = []
        for name, words, overrides, _exp in cls.positive_cases:
            all_cases.append((name, words, overrides, True))
        for name, words, overrides, _exp in cls.negative_cases:
            all_cases.append((name, words, overrides, bool(overrides.get("check_config", True))))
        src: list[str] = [
            '#include "litenpu_hw_desc_contract_gen.h"',
            '#include "litenpu_hw_regs.h"',
            '#include <stdio.h>',
            '',
            'static int field_parity_checks(void) {',
            '    uint32_t words[16];',
            '    uint8_t buf[64];',
            '    uint32_t w;',
            '    lp_hwd_words_zero(words);',
            '    if (LP_HWD_BYTES != 64u || LP_HWD_FIELD_COUNT != 16u) return 1;',
            '    if (sizeof(litenpu_hw_tile_desc_t) != LP_HWD_BYTES) return 2;',
            '    if (LP_HWD_OPERAND_ALIGN_SEMANTICS_METADATA_ONLY != 1u) return 10;',
        ]
        for f in hwd.HWD_FIELD_NAMES:
            src.append(
                f'    if (offsetof(litenpu_hw_tile_desc_t, {f}) != LP_HWD_FIELD_{f.upper()}_OFFSET) return 3;'
            )
        for f in hwd.HWD_FIELD_NAMES:
            for entry in hwd.HWD_BITFIELDS[f]:
                name, shift, width, mask, reserved = entry
                if reserved:
                    continue
                src.append(
                    f'    w = lp_hwd_set_{f}_{name}(0u, 0x{mask:X}u); '
                    f'if (lp_hwd_get_{f}_{name}(w) != 0x{mask:X}u) return 4;'
                )
            for entry in hwd.HWD_ALIASES.get(f, ()):
                name, shift, width, mask, _res = entry
                src.append(
                    f'    w = lp_hwd_set_{f}_{name}(0u, 0x{mask:X}u); '
                    f'if (lp_hwd_get_{f}_{name}(w) != 0x{mask:X}u) return 5;'
                )
        src += [
            '    if (lp_hwd_pack_addr_space_cfg(3u, 1u, 6u, 4u, 5u, 6u, 1u, 2u, 0u) !=',
            '        litenpu_pack_addr_space_cfg(3u, 1u, 6u, 4u, 5u, 6u, 1u, 2u, 0u)) return 6;',
            '    {',
            '        litenpu_hw_tile_desc_t d;',
            '        litenpu_hw_desc_make_set_base(&d, 2u, 0x123456789ABCDEF0ULL, 1u);',
            '        lp_hwd_desc_make_set_base(words, 2u, 0x123456789ABCDEF0ULL, 1u);',
            '        if (words[1] != d.in_base || words[2] != d.weight_base ||',
            '            words[15] != d.addr_space_cfg) return 7;',
            '        litenpu_hw_desc_make_nop_fence(&d, 1u);',
            '        lp_hwd_desc_make_nop_fence(words, 1u);',
            '        if (words[15] != d.addr_space_cfg) return 8;',
            '    }',
            '    lp_hwd_desc_make_set_base(words, 3u, 0x0011223344556677ULL, 0u);',
            '    lp_hwd_desc_pack(words, buf);',
            '    lp_hwd_desc_unpack(buf, words);',
            '    if (words[LP_HWD_FIELD_IN_BASE_WORD] != 0x44556677u ||',
            '        words[LP_HWD_FIELD_WEIGHT_BASE_WORD] != 0x00112233u) return 9;',
            '    return 0;',
            '}',
            '',
            'int main(void) {',
            '    lp_hwd_eval_inputs_t in;',
            '    lp_hwd_eval_result_t res;',
            '    uint32_t words[16];',
            '    int rc;',
            '    int fp = field_parity_checks();',
            '    printf("FIELD_PARITY=%d\\n", fp);',
            '    in.onchip_bytes = 0ULL;',
        ]
        for idx, (name, words, overrides, _expected) in enumerate(all_cases):
            arr = ','.join(f'{int(w)}u' for w in words)
            inputs = _case_inputs(overrides)
            flags = 1 if inputs["check_config"] else 0
            src += [
                '    {',
                f'        static const uint32_t cw[{len(words)}] = {{{arr}}};',
                f'        int k; for (k = 0; k < 16; ++k) words[k] = cw[k];',
                f'        in.tile_m = {inputs["tile_m"]}u; in.tile_n = {inputs["tile_n"]}u; in.tile_k = {inputs["tile_k"]}u;',
                f'        in.simd_k = {inputs["simd_k"]}u; in.lanes_n = {inputs["lanes_n"]}u; in.dma_bytes = {inputs["dma_bytes"]}u;',
                f'        in.feature_mask = {inputs["feature_mask"]}u; in.dtype_mask = {inputs["dtype_mask"]}u;',
                f'        in.onchip_bytes = {inputs["onchip_bytes"]}ULL;',
                f'        rc = lp_hwd_eval_desc_ex(words, &in, &res, {flags}u);',
                f'        printf("CASE {idx} %d %d %d %d %d %u %u %u", rc, res.error_code,',
                '               (int)res.selected_desc_opcode, (int)res.selected_op_mode,',
                '               (int)res.selected_submode, res.required_features,',
                '               res.used_space_mask, res.used_operands);',
                '        for (k = 0; k < 6; ++k) {',
                '            printf(" %u:%llu:%llu:%llu:%u", (unsigned)res.operand_space[k],',
                '                   (unsigned long long)res.operand_offset[k],',
                '                   (unsigned long long)res.operand_span[k],',
                '                   (unsigned long long)res.operand_align[k],',
                '                   (unsigned)((res.used_operands >> k) & 1u));',
                '        }',
                '        for (k = 0; k < 8; ++k) {',
                '            printf(" %llu", (unsigned long long)res.min_space_bytes[k]);',
                '        }',
                '        printf("\\n");',
                '    }',
            ]
        src += ['    return 0;', '}']
        c_path = _WORK / "hwd_contract_probe.c"
        bin_path = _WORK / "hwd_contract_probe"
        c_path.write_text("\n".join(src) + "\n", encoding="utf-8")
        cc = cls._cc()
        cmd = [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O0",
               "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
               str(c_path), "-o", str(bin_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"descriptor C probe compile failed:\n{proc.stdout}{proc.stderr}")
        return bin_path

    @classmethod
    def _run_c_probe(cls, bin_path: Path) -> dict:
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"descriptor C probe failed rc={proc.returncode}:\n{proc.stdout}{proc.stderr}")
        lines = proc.stdout.splitlines()
        out = {"field_parity": None, "cases": {}}
        for line in lines:
            if line.startswith("FIELD_PARITY="):
                out["field_parity"] = int(line.split("=", 1)[1])
            elif line.startswith("CASE "):
                parts = line.split()
                idx = int(parts[1])
                out["cases"][idx] = {
                    "rc": int(parts[2]),
                    "error_code": int(parts[3]),
                    "desc_opcode": int(parts[4]),
                    "op_mode": int(parts[5]),
                    "submode": int(parts[6]),
                    "required_features": int(parts[7]),
                    "used_space_mask": int(parts[8]),
                    "used_operands": int(parts[9]),
                    "operand_tokens": parts[10:16],
                    "min_space_bytes": tuple(int(x) for x in parts[16:24]),
                }
        return out

    @classmethod
    def _compile_mock_probe(cls) -> Path:
        _WORK.mkdir(parents=True, exist_ok=True)
        lines = [
            '#include "mock_tile_exec.h"',
            '#include <stdio.h>',
            '#include <string.h>',
            'static uint8_t g_mock_buf[1024u * 1024u];',
            'static void *mock_resolve(void *ctx, uint32_t cid, uint8_t sp, uint32_t off,',
            '                          uint64_t bytes, bool wr, uint32_t *err)',
            '{',
            '    (void)ctx; (void)cid; (void)sp; (void)off; (void)bytes; (void)wr;',
            '    if (err != (uint32_t *)0) { *err = 0u; }',
            '    return (void *)g_mock_buf;',
            '}',
            'int main(void)',
            '{',
            '    litenpu_mock_tile_state_t st;',
            '    litenpu_hw_tile_desc_t d;',
            '    uint32_t w[16];',
            '    uint32_t err = 0u;',
            '    uint32_t cyc = 0u;',
            '    int rc;',
            '    int k;',
        ]
        for idx, (name, words, overrides, _chk) in enumerate(cls.all_cases):
            if hwd.extract_bitfield("addr_space_cfg", "opcode", words[15]) != 0:
                continue
            inputs = _case_inputs(overrides)
            arr = ",".join(f"{int(w)}u" for w in words)
            lines += [
                f'    {{ static const uint32_t cw[16] = {{{arr}}};',
                '       litenpu_core_caps_t caps;',
                '       memset(&caps, 0, sizeof(caps));',
                '       caps.abi_version = 3u; caps.num_engines = 1u; caps.phys_addr_bits = 48u;',
                f'       caps.simd_k = {int(inputs["simd_k"])}u; caps.lanes_n = {int(inputs["lanes_n"])}u;'
                f' caps.dma_bytes = {int(inputs["dma_bytes"])}u;',
                f'       caps.tile_m = {int(inputs["tile_m"])}u; caps.tile_n = {int(inputs["tile_n"])}u;'
                f' caps.tile_k = {int(inputs["tile_k"])}u;',
                f'       caps.dtype_mask = {int(inputs["dtype_mask"])}u;'
                f' caps.feature_mask = {int(inputs["feature_mask"])}u;',
                f'       caps.onchip_bytes = {int(inputs["onchip_bytes"])}ULL;',
                '       for (k = 0; k < 16; ++k) { w[k] = cw[k]; }',
                '       for (k = 0; k < 16; ++k) { ((uint32_t *)&d)[k] = w[k]; }',
                '       for (k = 0; k < 1024; ++k) { g_mock_buf[k] = 0u; }',
                '       litenpu_mock_tile_state_reset(&st, false);',
                '       rc = litenpu_mock_exec_tile_desc(&st, &caps, 0u, &d, mock_resolve, 0, &err, &cyc);',
                f'       printf("M {idx} %d %u\\n", rc, err); }}',
            ]
        lines += ['    return 0;', '}']
        c_path = _WORK / "hwd_mock_probe.c"
        bin_path = _WORK / "hwd_mock_probe"
        c_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cc = cls._cc()
        cmd = [cc, "-std=gnu99", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
               "-Wall", "-Wextra", "-Werror", "-O0",
               "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
               "-I", str(_REPO_ROOT / "driver" / "include"),
               "-I", str(_REPO_ROOT / "driver" / "common"),
               "-I", str(_REPO_ROOT / "driver" / "backends"),
               str(c_path), str(_REPO_ROOT / "driver" / "backends" / "mock_tile_exec.c"),
               "-o", str(bin_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"mock reference probe compile failed:\n{proc.stdout}{proc.stderr}")
        return bin_path

    @classmethod
    def _run_mock_probe(cls, bin_path: Path) -> dict:
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"mock reference probe failed rc={proc.returncode}:\n{proc.stdout}{proc.stderr}")
        out = {}
        for line in proc.stdout.splitlines():
            if line.startswith("M "):
                parts = line.split()
                out[int(parts[1])] = (int(parts[2]), int(parts[3]))
        return out

    # 1. Python pack/unpack + generated layout helpers roundtrip -----------------------------------
    def test_01_generated_python_layout_and_pack_unpack_helpers(self):
        self.assertEqual(hwd.HWD_BYTES, 64)
        self.assertEqual(hwd.HWD_WORD_COUNT, 16)
        self.assertEqual(tuple(hwd.HWD_FIELD_NAMES), tuple(pp.HW_TILE_DESC_FIELD_NAMES))
        self.assertEqual(hwd.HWD_FIELD_OFFSETS, dict(pp.HW_TILE_DESC_OFFSETS))
        self.assertEqual(hwd.HWD_FIELD_OFFSETS, {n: i * 4 for i, n in enumerate(hwd.HWD_FIELD_NAMES)})
        self.assertEqual(hwd.HWD_MAX_SET_BASE_SPACE_ID, int(plan_gen.LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID))
        self.assertEqual(hwd.HWD_CONTRACT_SCHEMA_VERSION, 1)
        # Reserved bits are explicitly covered and excluded from packable bitfields.
        self.assertEqual(hwd.HWD_ADDR_SPACE_CFG_RESERVED0_SHIFT, 18)
        self.assertEqual(hwd.HWD_ADDR_SPACE_CFG_RESERVED0_WIDTH, 6)
        self.assertEqual(hwd.HWD_ADDR_SPACE_CFG_RESERVED_MASK, 0x00FC0000)
        self.assertEqual(sum(hwd.HWD_RESERVED_MASKS.values()), 0x00FC0000)
        with self.assertRaises(ValueError):
            hwd.pack_bitfield("addr_space_cfg", "reserved0", 1)
        with self.assertRaises(ValueError):
            hwd.extract_bitfield("addr_space_cfg", "reserved0", 0)
        # Field roundtrips for every descriptor word.
        for f in hwd.HWD_FIELD_NAMES:
            word_vals = hwd.unpack_field_word(f, 0xA5A5F00F)
            if "value" in word_vals:
                self.assertEqual(word_vals["value"], 0xA5A5F00F)
            repacked = hwd.pack_field_word(f, {k: v for k, v in word_vals.items()
                                               if any(e[0] == k and not e[4] for e in hwd.HWD_BITFIELDS[f])})
            self.assertEqual(repacked & ~hwd.HWD_RESERVED_MASKS[f], 0xA5A5F00F & ~hwd.HWD_RESERVED_MASKS[f])
            # Full canonical bitfield set reproduces non-reserved word bits exactly.
            canon = {e[0]: e[4] for e in hwd.HWD_BITFIELDS[f]}
            full = hwd.pack_field_word(f, {k: v for k, v in word_vals.items() if k in canon})
            self.assertEqual(full, 0xA5A5F00F & ~hwd.HWD_RESERVED_MASKS[f])
        # Bitfield set/extract roundtrip and range rejection.
        for f in hwd.HWD_FIELD_NAMES:
            entries = [(e[0], e[1], e[3], e[4]) for e in hwd.HWD_BITFIELDS[f]]
            entries += [(e[0], e[1], e[3], False) for e in hwd.HWD_ALIASES.get(f, ())]
            for name, shift, mask, reserved in entries:
                if reserved:
                    continue
                val = mask
                w = hwd.pack_field_word(f, {name: val})
                self.assertEqual(hwd.extract_bitfield(f, name, w), val)
                self.assertEqual(w, (val & mask) << shift)
                self.assertEqual(hwd.unpack_field_word(f, w)[name], val)
                with self.assertRaises(ValueError):
                    hwd.pack_field_word(f, {name: mask + 1})
        # Alias views overlap canonical fields as documented.
        w = hwd.pack_field_word("window_cfg", {"aux": 0x21})
        self.assertEqual(hwd.extract_bitfield("window_cfg", "grp_kt_sh", w), 2)
        w = hwd.pack_field_word("tile_coord", {"lo16": 0x0005, "hi16": 0x0007})
        self.assertEqual(hwd.extract_bitfield("tile_coord", "req_n", w), 5)
        self.assertEqual(hwd.extract_bitfield("tile_coord", "out_w", w), 7)
        self.assertEqual(hwd.extract_bitfield("tile_coord", "vocab_rows", w), 0x00070005)
        # Descriptor pack/unpack mapping/bytes/words equivalence.
        fields = {
            "flags": {"op_mode": 0, "in_dtype": _INT8, "w_dtype": _INT8, "out_dtype": _INT8},
            "k_len": 16,
            "addr_space_cfg": {"in_space": 3, "out_space": 4, "opcode": 0},
        }
        words = hwd.pack_hwd_words(fields)
        raw = hwd.pack_hwd_bytes(fields)
        self.assertEqual(len(raw), 64)
        self.assertEqual(hwd.unpack_hwd_words(raw), words)
        self.assertEqual(hwd.pack_hwd_bytes(words), raw)
        self.assertEqual(hwd.unpack_hwd_words(raw)[hwd.HWD_FIELD_INDEX["k_len"]], 16)
        # Copy/make pseudo-descriptor helpers match common.HWTileDesc.
        for space in range(7):
            for fence in (0, 1):
                base = 0x1122334455667788 + space
                self.assertEqual(
                    hwd.make_set_base_words(space, base, fence),
                    HWTileDesc.make_set_base(space, base, bool(fence)).to_words(),
                )
        for fence in (0, 1):
            self.assertEqual(
                hwd.make_nop_fence_words(fence),
                HWTileDesc.make_nop_fence(bool(fence)).to_words(),
            )
        # Emulator remains independent of generator/plan/emitter modules (read-only parity).
        emu_tree = ast.parse((_REPO_ROOT / "compiler/emulator.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(emu_tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        for forbidden in ("litenpu.compiler._hw_desc_contract_gen",
                          "litenpu.compiler.plan_emitter", "litenpu.compiler.plan_payload",
                          "litenpu.compiler.layout_normalize", "litenpu.compiler.desc_layout",
                          "tools.gen_contracts"):
            self.assertNotIn(forbidden, imported)
        # Read-only emulator wire constant parity: P8.S2 consumes pure generated constants
        # (`_plan_contract_gen`) instead of a manual numeric mirror.
        emu_src = (_REPO_ROOT / "compiler/emulator.py").read_text(encoding="utf-8")
        self.assertIn("_V6_HW_TILE_DESC_BYTES = plan_gen.LP_HW_TILE_DESC_BYTES", emu_src)
        self.assertNotIn("_V6_HW_TILE_DESC_BYTES = 64", emu_src)

    # 2. C header self-contained compile / field helper parity ------------------------------------
    def test_02_generated_c_header_field_and_evaluator_probe(self):
        self.assertEqual(self.c_case_outputs["field_parity"], 0)
        # Also verify standalone C99/C++17 header compile without extra project headers.
        for std, lang, ext in (("c99", "c", ".c"), ("c++17", "c++", ".cpp")):
            src = _WORK / f"hdr_probe_{std.replace('+', 'p')}{ext}"
            obj = _WORK / f"hdr_probe_{std.replace('+', 'p')}.o"
            src.write_text(
                '#include "litenpu_hw_desc_contract_gen.h"\n'
                'int probe(void) { return (int)LP_HWD_BYTES; }\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [self._cc(), f"-std={std}", "-Wall", "-Wextra", "-Werror", "-c",
                 "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
                 str(src), "-o", str(obj)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{std} header compile failed:\n{proc.stderr}")
        # Freestanding RV32 compile must not pull in 64-bit libgcc division helpers.
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        if rv_cc and rv_nm:
            src = _WORK / "rv32_probe.c"
            obj = _WORK / "rv32_probe.o"
            src.write_text(
                '#include "litenpu_hw_desc_contract_gen.h"\n'
                'int rv_probe(const uint32_t *words)\n'
                '{\n'
                '    lp_hwd_eval_inputs_t in;\n'
                '    lp_hwd_eval_result_t res;\n'
                '    in.tile_m = 16u; in.tile_n = 16u; in.tile_k = 16u; in.simd_k = 8u;\n'
                '    in.lanes_n = 8u; in.dma_bytes = 16u; in.feature_mask = 0x0Fu;\n'
                '    in.dtype_mask = 0x3FEu; in.onchip_bytes = 0ULL;\n'
                '    return lp_hwd_eval_desc(words, &in, &res);\n'
                '}\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [rv_cc, "-march=rv32imac", "-mabi=ilp32", "-ffreestanding", "-O2",
                 "-Wall", "-Wextra", "-Werror",
                 "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
                 "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"RV32 header compile failed:\n{proc.stderr}")
            nm = subprocess.run([rv_nm, "-u", str(obj)], capture_output=True, text=True, timeout=30)
            undefined = {line.strip() for line in nm.stdout.splitlines() if line.strip()}
            self.assertTrue(undefined.isdisjoint({"__udivdi3", "__umoddi3", "__divdi3", "__moddi3"}))

    # 3. Positive reference evaluator cases + explicit span/feature/accounting expectations -------
    def test_03_positive_rules_against_plan_emitter_reference(self):
        cases = self.positive_cases
        for idx, (name, words, overrides, expected) in enumerate(cases):
            inputs = _case_inputs(overrides)
            with self.subTest(case=name):
                res = hwd.evaluate_descriptor(words, **inputs)
                self.assertTrue(res.ok, f"{name} rejected: {res.error} {res.error_id}")
                self.assertIsNone(res.error)
                self.assertEqual(res.required_features, expected["features"], name)
                self.assertEqual(res.used_space_mask, expected["mask"], name)
                self.assertEqual(res.min_space_bytes, tuple(expected["min"]), name)
                if "desc" in expected:
                    self.assertEqual(res.selected_desc_opcode, expected["desc"])
                else:
                    self.assertEqual(res.selected_op_mode, expected["op"])
                if "sub" in expected:
                    self.assertEqual(res.selected_submode, expected["sub"])
                for role, values in expected["ops"].items():
                    got = res.operands[role]
                    self.assertEqual(
                        (int(got.used), got.space, got.offset, got.span, got.align),
                        values, f"{name}.{role}",
                    )
                # C probe parity.
                c = self.c_case_outputs["cases"][idx]
                self.assertEqual(c["rc"], 0)
                self.assertEqual(c["error_code"], 0)
                self.assertEqual(c["required_features"], res.required_features)
                self.assertEqual(c["used_space_mask"], res.used_space_mask)
                self.assertEqual(c["min_space_bytes"], res.min_space_bytes)
                self.assertEqual(c["desc_opcode"], int(DescOpcode[res.selected_desc_opcode]))
                self.assertEqual(c["op_mode"], -1 if res.selected_op_mode_code is None else res.selected_op_mode_code)
                self.assertEqual(c["submode"], -1 if res.selected_submode_code is None else res.selected_submode_code)
                for role_idx, role in enumerate(hwd._HWD_OPERAND_ROLES):
                    rr = res.operands[role]
                    exp = f"{rr.space}:{rr.offset}:{rr.span}:{rr.align}:{1 if rr.used else 0}"
                    self.assertEqual(c["operand_tokens"][role_idx], exp, f"C {name}.{role}")
                # Bytes/mapping/word input coercion equivalence.
                py_bytes = hwd.evaluate_descriptor(hwd.pack_hwd_bytes(words), **inputs)
                self.assertEqual(py_bytes.ok, res.ok)
                self.assertEqual(py_bytes.used_space_mask, res.used_space_mask)
        # Structural-only evaluation on emitted positive descriptors equals full evaluation.
        words = self.positive_by_name["gemm_w4_group_spatial_fused_asym"]
        full = hwd.evaluate_descriptor(words, check_config=True)
        structural = hwd.evaluate_descriptor(words, check_config=False)
        self.assertEqual(full.ok, structural.ok)
        self.assertEqual(full.used_space_mask, structural.used_space_mask)
        self.assertEqual(full.min_space_bytes, structural.min_space_bytes)

    def test_03b_align_semantics_metadata_only_not_enforced(self):
        # Spec metadata + generated Python/C comments/constants make the metadata-only decision explicit.
        self.assertEqual(self.plan_spec["hw_tile_desc"]["align_semantics"], "metadata_only")
        self.assertEqual(hwd.HWD_OPERAND_ALIGN_SEMANTICS, "metadata_only")
        py_src = (_REPO_ROOT / "compiler/_hw_desc_contract_gen.py").read_text(encoding="utf-8")
        c_src = (_REPO_ROOT / "driver/include/internal/litenpu_hw_desc_contract_gen.h").read_text(
            encoding="utf-8"
        )
        self.assertIn("operand.align is metadata only", py_src)
        self.assertIn("not enforced", py_src)
        self.assertIn("#define LP_HWD_OPERAND_ALIGN_SEMANTICS_METADATA_ONLY 1u", c_src)
        self.assertIn("operand.align is metadata only", c_src)

        # Synthetic non-aligned epilogue offset still passes full config validation and is reported
        # as metadata (offset=8, align=16). C/mock parity is covered by the positive matrix case.
        words = self.positive_by_name["gemm_epi_offset_nonaligned_metadata_only"]
        res = hwd.evaluate_descriptor(
            words,
            tile_m=_TM, tile_n=_TN, tile_k=_TK, simd_k=_SIMD_K, lanes_n=_LANES,
            dma_bytes=_DMA_BYTES, feature_mask=_FULL_FEATS, dtype_mask=_DTYPE_MASK,
            onchip_bytes=0, check_config=True,
        )
        self.assertTrue(res.ok, f"non-aligned epilogue offset rejected: {res.error} {res.error_id}")
        epi = res.operands["epi"]
        self.assertTrue(epi.used)
        self.assertEqual(epi.offset, 8)
        self.assertEqual(epi.align, _DMA_BYTES)
        self.assertNotEqual(epi.offset % epi.align, 0)

        # tile_n=10 / dma=16 style per-N epilogue offset (nt=1 -> 120B is not 16B aligned)
        # remains valid under full config checks; span is align_span(10*12, 16)=128.
        epi_base_word = hwd.HWD_FIELD_INDEX["epi_base"]
        words_tn10 = list(self.positive_by_name["gemm_w8"])
        words_tn10[epi_base_word] = 120
        res_tn10 = hwd.evaluate_descriptor(
            tuple(words_tn10),
            tile_m=16, tile_n=10, tile_k=16, simd_k=8, lanes_n=2, dma_bytes=16,
            feature_mask=_FULL_FEATS, dtype_mask=_DTYPE_MASK, onchip_bytes=0,
            check_config=True,
        )
        self.assertTrue(res_tn10.ok, f"tile_n=10 epilogue offset rejected: {res_tn10.error} {res_tn10.error_id}")
        epi_tn10 = res_tn10.operands["epi"]
        self.assertEqual(epi_tn10.offset, 120)
        self.assertEqual(epi_tn10.align, 16)
        self.assertEqual(epi_tn10.span, 128)
        self.assertNotEqual(epi_tn10.offset % epi_tn10.align, 0)

    # 4. Negative reference cases + C parity -------------------------------------------------------
    def test_04_negative_rules_and_config_boundaries(self):
        offset = len(self.positive_cases)
        for nidx, (name, words, overrides, expected) in enumerate(self.negative_cases):
            inputs = _case_inputs(overrides)
            with self.subTest(case=name):
                res = hwd.evaluate_descriptor(words, **inputs)
                if expected["error"] is None:
                    self.assertTrue(res.ok, f"{name} unexpectedly rejected: {res.error} {res.error_id}")
                else:
                    self.assertFalse(res.ok, f"{name} unexpectedly accepted")
                    self.assertEqual(res.error, expected["error"], f"{name}: {res.error_id}")
                    if expected["id"] is not None:
                        self.assertEqual(res.error_id, expected["id"])
                c = self.c_case_outputs["cases"][offset + nidx]
                exp_code = 0 if expected["error"] is None else (1 if expected["error"] == "EINVAL" else 2)
                self.assertEqual(c["rc"], exp_code, f"C {name}: {c}")
                self.assertEqual(c["error_code"], exp_code, f"C {name}: {c}")
                self.assertEqual(c["used_space_mask"], res.used_space_mask, f"C {name}")
                self.assertEqual(c["required_features"], res.required_features, f"C {name}")
                for role_idx, role in enumerate(hwd._HWD_OPERAND_ROLES):
                    rr = res.operands[role]
                    exp = f"{rr.space}:{rr.offset}:{rr.span}:{rr.align}:{1 if rr.used else 0}"
                    self.assertEqual(c["operand_tokens"][role_idx], exp, f"C {name}.{role}")
        # Explicit structural vs config distinction already covered; unknown evaluator inputs reject cleanly.
        with self.assertRaises(ValueError):
            hwd.evaluate_descriptor((0,) * 15)
        with self.assertRaises(ValueError):
            hwd.unpack_hwd_words(b"\x00" * 63)

    def test_04b_mock_tile_exec_config_acceptance_parity(self):
        # For descriptors that pass structural/feature/accounting rules, the full generated
        # evaluator's config acceptance must match current `mock_tile_exec.c` HAL_CFG acceptance.
        for idx, (name, words, overrides, _chk) in enumerate(self.all_cases):
            if hwd.extract_bitfield("addr_space_cfg", "opcode", words[15]) != 0:
                continue
            inputs = _case_inputs(overrides)
            structural = hwd.evaluate_descriptor(words, **{**inputs, "check_config": False})
            if not structural.ok:
                continue
            full = hwd.evaluate_descriptor(words, **{**inputs, "check_config": True})
            rc, err_mask = self.mock_outputs[idx]
            mock_rejected_cfg = (rc == -12)  # LITENPU_ERR_HAL_CFG
            self.assertEqual(
                mock_rejected_cfg, not full.ok,
                f"mock config mismatch for {name}: rc={rc} err=0x{err_mask:x} "
                f"py={full.ok} {full.error} {full.error_id}",
            )
            if full.ok:
                self.assertEqual(rc, 0, f"valid descriptor {name} failed mock rc={rc} err=0x{err_mask:x}")

    # 5. Generator schema validation negative cases ------------------------------------------------
    def test_05_invalid_plan_spec_schema_rejected(self):
        def bad_copy() -> dict:
            return copy.deepcopy(self.plan_spec)

        # Bitfield overlap / out-of-range / unknown reserved bit / missing coverage.
        s = bad_copy()
        s["hw_tile_desc"]["bitfields"]["flags"][1]["shift"] = 0
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["bitfields"]["flags"][0]["width"] = 33
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["bitfields"]["addr_space_cfg"][6]["name"] = "not_reserved"
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["aliases"]["addr_space_cfg"] = [{"name": "bad_alias", "shift": 18, "width": 2}]
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        # Missing/duplicate op or submode and unknown feature.
        s = bad_copy()
        del s["hw_tile_desc"]["hw_ops"]["GEMM"]
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        del s["hw_tile_desc"]["hw_ops"]["DMA_2D_OP"]["submodes"]["COPY_2D"]
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["features"][0]["mask"] = "NO_SUCH_FEATURE"
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["checks"].append(
            copy.deepcopy(s["hw_tile_desc"]["hw_ops"]["GEMM"]["checks"][0])
        )
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        # Bad expressions: illegal op, unknown variable, arity mismatch, reserved state operand.
        s = bad_copy()
        s["hw_tile_desc"]["derived"]["eff_m"] = ["eval", "tm"]
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["derived"]["eff_m"] = ["select", ["eq", "bogus.var", 0], "tm", "tm"]
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["derived"]["eff_m"] = ["eq", "tm"]
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["operands"]["in"]["space"] = "addr_space_cfg.reserved0"
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        # Descriptor size / field offset / duplicate field / unknown rule key / enum drift.
        s = bad_copy()
        s["hw_tile_desc"]["bytes"] = 68
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["fields"][0]["offset"] = 4
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["fields"][1]["name"] = "flags"
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["unexpected_key"] = 1
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        s = bad_copy()
        # Fits the 5-bit op_mode field but disagrees with hw_ops.GEMM.op_mode=0.
        s["enums"]["hw_op_mode"]["GEMM"] = 13
        with self.assertRaises(ValueError):
            gen_contracts.validate_plan_spec(s)

        # Valid deep copy still validates cleanly.
        self.assertIsNone(gen_contracts.validate_plan_spec(bad_copy()))

    # 5b. Positive spec-driven mutations (spec+regen-only evolution surface) ----------------------
    def test_05b_positive_spec_mutations_validate_and_render(self):
        baseline = gen_contracts.render_contracts(self.cap_spec, self.plan_spec)

        def mutate_and_render(mutator, cap_mutator=None):
            plan = copy.deepcopy(self.plan_spec)
            cap = copy.deepcopy(self.cap_spec)
            if cap_mutator is not None:
                cap_mutator(cap)
            mutator(plan, cap)
            gen_contracts.validate_spec(cap)
            gen_contracts.validate_plan_spec(plan)
            rendered = gen_contracts.render_contracts(cap, plan)
            return rendered

        with self.subTest(mutation="reserved_bit_allocation"):
            def mutate(plan, _cap):
                bits = plan["hw_tile_desc"]["bitfields"]["addr_space_cfg"]
                idx = next(i for i, b in enumerate(bits) if b["name"] == "reserved0")
                bits[idx:idx + 1] = [
                    {"name": "reserved0", "shift": 18, "width": 3, "reserved": True},
                    {"name": "reserved1", "shift": 21, "width": 3, "reserved": True},
                ]
            rendered = mutate_and_render(mutate)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            self.assertIn("#define LP_HWD_ADDR_SPACE_CFG_RESERVED1_SHIFT 21u", header)
            self.assertIn("#define LP_HWD_ADDR_SPACE_CFG_RESERVED1_WIDTH 3u", header)
            self.assertIn("HWD_ADDR_SPACE_CFG_RESERVED1_SHIFT = 21", py_src)
            self.assertNotEqual(py_src, baseline["compiler/_hw_desc_contract_gen.py"])

        with self.subTest(mutation="bitfield_width_and_reserved_bit"):
            def mutate(plan, _cap):
                bits = plan["hw_tile_desc"]["bitfields"]["flags"]
                for b in bits:
                    if b["name"] == "m_valid":
                        b["width"] = 7
                bits.append({"name": "reserved0", "shift": 23, "width": 1, "reserved": True})
            rendered = mutate_and_render(mutate)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            self.assertIn("#define LP_HWD_FLAGS_M_VALID_WIDTH 7u", header)
            self.assertIn("#define LP_HWD_FLAGS_RESERVED0_SHIFT 23u", header)
            self.assertIn("HWD_FLAGS_M_VALID_WIDTH = 7", py_src)
            self.assertIn("HWD_FLAGS_RESERVED0_SHIFT = 23", py_src)

        with self.subTest(mutation="alias_change"):
            def mutate(plan, _cap):
                plan["hw_tile_desc"]["aliases"]["window_cfg"].append(
                    {"name": "dw_bits", "shift": 8, "width": 4}
                )
            rendered = mutate_and_render(mutate)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            self.assertIn("#define LP_HWD_WINDOW_CFG_DW_BITS_SHIFT 8u", header)
            self.assertIn("#define LP_HWD_WINDOW_CFG_DW_BITS_WIDTH 4u", header)
            self.assertIn("HWD_WINDOW_CFG_DW_BITS_SHIFT = 8", py_src)

        with self.subTest(mutation="enum_code_with_rule_key"):
            def mutate(plan, _cap):
                plan["enums"]["hw_op_mode"]["GEMM"] = 14
                plan["hw_tile_desc"]["hw_ops"]["GEMM"]["op_mode"] = 14
            rendered = mutate_and_render(mutate)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            self.assertIn("#define LP_HWD_OP_MODE_GEMM 14u", header)
            self.assertIn("HWD_OP_MODE_GEMM = 14", py_src)
            self.assertIn("14: HWD_HW_OP_RULES['GEMM']", py_src)

        with self.subTest(mutation="dtype_enum_code"):
            def mutate(plan, _cap):
                plan["enums"]["dtype"]["FP32"] = 10
            rendered = mutate_and_render(mutate)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            self.assertIn("#define LP_HWD_DTYPE_FP32 10u", header)
            self.assertIn("HWD_DTYPE_FP32 = 10", py_src)

        with self.subTest(mutation="addr_space_enum_codes"):
            def mutate(plan, _cap):
                spaces = plan["enums"]["addr_space"]
                spaces["AUX_KV"], spaces["LUT"] = spaces["LUT"], spaces["AUX_KV"]
            rendered = mutate_and_render(mutate)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            self.assertIn("#define LP_HWD_SPACE_AUX_KV 6u", header)
            self.assertIn("#define LP_HWD_SPACE_LUT 5u", header)
            self.assertIn("HWD_SPACE_AUX_KV = 6", py_src)
            self.assertIn("HWD_SPACE_LUT = 5", py_src)

        with self.subTest(mutation="desc_opcode_code_with_scalar_and_rule"):
            def mutate(plan, _cap):
                plan["enums"]["desc_opcode"]["OP_NOP_FENCE"] = 3
                plan["hw_tile_desc"]["opcode_nop_fence"] = 3
                plan["hw_tile_desc"]["desc_ops"]["OP_NOP_FENCE"]["code"] = 3
            rendered = mutate_and_render(mutate)
            desc_header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            plan_py = rendered["compiler/_plan_contract_gen.py"]
            self.assertIn("#define LP_HWD_DESC_OPCODE_OP_NOP_FENCE 3u", desc_header)
            self.assertIn("LP_HW_TILE_DESC_OP_NOP_FENCE = 3", plan_py)

        with self.subTest(mutation="rule_data"):
            def mutate(plan, _cap):
                plan["hw_tile_desc"]["hw_ops"]["GEMM"]["checks"].append({
                    "id": "gemm_effective_m_nonzero",
                    "expr": ["ne", "eff_m", 0],
                    "error": "EINVAL",
                })
            rendered = mutate_and_render(mutate)
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            self.assertIn("gemm_effective_m_nonzero", py_src)
            self.assertNotEqual(py_src, baseline["compiler/_hw_desc_contract_gen.py"])
            self.assertNotEqual(header, baseline["driver/include/internal/litenpu_hw_desc_contract_gen.h"])

        with self.subTest(mutation="new_capability_feature_bit"):
            def cap_m(cap):
                cap["features"]["bits"]["DMA_PARTIAL_WORD"] = 0x10

            def mutate(plan, _cap):
                plan["hw_tile_desc"]["accounting"]["features"].append("DMA_PARTIAL_WORD")
                plan["hw_tile_desc"]["hw_ops"]["GEMM"]["features"].append({
                    "mask": "DMA_PARTIAL_WORD",
                    "when": "flags.spatial_im2col",
                })
            rendered = mutate_and_render(mutate, cap_mutator=cap_m)
            py_src = rendered["compiler/_hw_desc_contract_gen.py"]
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            cap_py = rendered["compiler/_contract_gen.py"]
            cap_header = rendered["driver/include/internal/litenpu_capability_gen.h"]
            self.assertIn("HWD_FEAT_DMA_PARTIAL_WORD = 16", py_src)
            self.assertIn("'DMA_PARTIAL_WORD': 16", py_src)
            self.assertIn("HWD_FEATURE_FULL = 31", py_src)
            self.assertIn("#define LP_HWD_FEAT_DMA_PARTIAL_WORD 16u", header)
            self.assertIn("HW_FEATURE_DMA_PARTIAL_WORD = 16", cap_py)
            self.assertIn("#define LITENPU_FEAT_DMA_PARTIAL_WORD (1u << 4)", cap_header)
            self.assertNotEqual(py_src, baseline["compiler/_hw_desc_contract_gen.py"])
            self.assertNotEqual(header, baseline["driver/include/internal/litenpu_hw_desc_contract_gen.h"])

        with self.subTest(mutation="high_feature_bit_uses_u32_c_rule_mask"):
            def cap_m(cap):
                cap["features"]["bits"]["DMA_WIDE"] = 0x10000

            def mutate(plan, _cap):
                plan["hw_tile_desc"]["accounting"]["features"].append("DMA_WIDE")
                plan["hw_tile_desc"]["hw_ops"]["DMA_2D_OP"]["features"].append({"mask": "DMA_WIDE"})
            rendered = mutate_and_render(mutate, cap_mutator=cap_m)
            header = rendered["driver/include/internal/litenpu_hw_desc_contract_gen.h"]
            self.assertIn("#define LP_HWD_FEAT_DMA_WIDE 65536u", header)
            self.assertIn("uint32_t          mask;", header)

    # 5c. Negative structural-invariant mutations and generator+ADR boundary ---------------------
    def test_05c_negative_invariants_and_unknown_boundary(self):
        def bad_plan() -> dict:
            return copy.deepcopy(self.plan_spec)

        def bad_cap() -> dict:
            return copy.deepcopy(self.cap_spec)

        def rejects(fn) -> None:
            with self.assertRaises(ValueError):
                fn()

        # Per-field 32-bit coverage / overlap / reserved naming / unique identifiers.
        s = bad_plan()
        for b in s["hw_tile_desc"]["bitfields"]["flags"]:
            if b["name"] == "m_valid":
                b["width"] = 7
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["bitfields"]["flags"][1]["shift"] = 0
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["bitfields"]["addr_space_cfg"][6]["name"] = "not_reserved"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["bitfields"]["flags"][0]["name"] = "reserved_bad"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["aliases"]["addr_space_cfg"] = [
            {"name": "bad_alias", "shift": 18, "width": 2}
        ]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["aliases"]["tile_coord"].append(
            {"name": "lo16", "shift": 0, "width": 16}
        )
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["aliases"]["tile_coord"].append(
            {"name": "reserved_alias", "shift": 0, "width": 8}
        )
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Closed spec enums: duplicate codes, width overflow, broken dtype semantics.
        s = bad_plan()
        s["enums"]["hw_op_mode"]["DW_CONV"] = 0
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["enums"]["hw_op_mode"]["GEMM"] = 99
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["enums"]["dtype"]["FP32"] = 0
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["enums"]["dtype"]["UINT4"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["enums"]["addr_space"]["LUT"] = 8
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["enums"]["addr_space"]["ONCHIP"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Rule key sets exactly match spec enums; rule code fields agree with enum codes.
        s = bad_plan()
        del s["hw_tile_desc"]["desc_ops"]["TILE"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["desc_ops"]["EXTRA_DESC"] = copy.deepcopy(
            s["hw_tile_desc"]["desc_ops"]["TILE"]
        )
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["hw_tile_desc"]["hw_ops"]["GEMM"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["EXTRA_HW_OP"] = copy.deepcopy(
            s["hw_tile_desc"]["hw_ops"]["GEMM"]
        )
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["hw_tile_desc"]["hw_ops"]["DMA_2D_OP"]["submodes"]["COPY_2D"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["DMA_2D_OP"]["submodes"]["EXTRA_SUB"] = copy.deepcopy(
            s["hw_tile_desc"]["hw_ops"]["DMA_2D_OP"]["submodes"]["COPY_2D"]
        )
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["op_mode"] = 13
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["desc_ops"]["TILE"]["code"] = 4
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["DMA_2D_OP"]["submodes"]["COPY_2D"]["code"] = 4
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Dynamic feature references: unknown feature, missing/extra accounting feature list.
        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["features"][0]["mask"] = "NO_SUCH_FEATURE"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        c = bad_cap()
        c["features"]["bits"]["DMA_PARTIAL_WORD"] = 0x10
        gen_contracts.validate_spec(c)  # new bit is valid
        s = bad_plan()
        rejects(lambda: gen_contracts.render_contracts(c, s))  # accounting.features stale

        s = bad_plan()
        s["hw_tile_desc"]["accounting"]["features"].append("EXTRA_FEAT")
        rejects(lambda: gen_contracts.render_contracts(bad_cap(), s))

        c = bad_cap()
        c["features"]["bits"]["DMA_DUP"] = 1
        rejects(lambda: gen_contracts.validate_spec(c))

        # Expression vocabulary/arity/variable/node/depth limits and operand role mapping.
        s = bad_plan()
        s["hw_tile_desc"]["derived"]["eff_m"] = ["eval", "tm"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["derived"]["eff_m"] = ["select", ["eq", "bogus.var", 0], "tm", "tm"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["derived"]["eff_m"] = ["eq", "tm"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["operands"]["bogus"] = {
            "space": "addr_space_cfg.in_space", "offset": "in_base", "span": 1, "align": 1,
        }
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["hw_ops"]["GEMM"]["operands"]["in"]["space"] = "addr_space_cfg.reserved0"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        def nest(depth: int):
            expr = "tm"
            for _ in range(depth):
                expr = ["not", expr]
            return expr

        def tree(level: int):
            if level == 0:
                return "tm"
            return ["or", tree(level - 1), tree(level - 1)]

        s = bad_plan()
        s["hw_tile_desc"]["derived"]["eff_m"] = nest(gen_contracts._HWD_MAX_EXPR_DEPTH + 1)
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["derived"]["eff_m"] = tree(10)  # 2047 nodes, depth 11
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Accounting mapping structural/closed rules.
        s = bad_plan()
        s["hw_tile_desc"]["accounting"]["errors"]["onchip_overflow"] = "EINVAL"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["accounting"]["account_rules"]["raw_space"] = "ignore"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["accounting"]["input_vars"].append("extra_var")
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["accounting"]["raw_space"] = 1
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["accounting"]["bindable_space_max"] = 5
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["hw_tile_desc"]["accounting"]["features"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Explicit align_semantics metadata validation.
        s = bad_plan()
        s["hw_tile_desc"]["align_semantics"] = "enforced"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["hw_tile_desc"]["align_semantics"]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Generator+ADR envelope boundary: field add/remove/rename/reorder fails clearly.
        s = bad_plan()
        s["hw_tile_desc"]["fields"][1]["name"] = "flags"
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        s["hw_tile_desc"]["fields"][0], s["hw_tile_desc"]["fields"][1] = (
            s["hw_tile_desc"]["fields"][1], s["hw_tile_desc"]["fields"][0]
        )
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        s = bad_plan()
        del s["hw_tile_desc"]["fields"][-1]
        rejects(lambda: gen_contracts.validate_plan_spec(s))

        # Valid deep copies still pass.
        self.assertIsNone(gen_contracts.validate_plan_spec(bad_plan()))

    # 5d. Frozen current-generation layout snapshot (intentional H-phase update point) ------------
    def test_05d_current_generation_frozen_layout_snapshot(self):
        hw_desc = self.plan_spec["hw_tile_desc"]
        field_names = [f["name"] for f in hw_desc["fields"]]
        self.assertEqual(field_names, [
            "flags", "in_base", "weight_base", "epi_base", "out_base",
            "in_row_stride", "out_row_stride", "k_len", "quant_cfg", "in2_base",
            "in2_stride", "spatial_cfg", "window_cfg", "pad_zp_cfg", "tile_coord",
            "addr_space_cfg",
        ])
        snapshot = {
            "fields": [
                (f["name"], f["word"], f["offset"], f["width_bytes"])
                for f in hw_desc["fields"]
            ],
            "bitfields": {
                f: [
                    (b["name"], b["shift"], b["width"], bool(b.get("reserved", False)))
                    for b in hw_desc["bitfields"][f]
                ]
                for f in field_names
            },
            "aliases": {
                f: [
                    (a["name"], a["shift"], a["width"])
                    for a in hw_desc.get("aliases", {}).get(f, [])
                ]
                for f in field_names
            },
            "enums": {
                name: dict(self.plan_spec["enums"][name])
                for name in ("hw_op_mode", "dma_op_submode", "dtype", "addr_space", "desc_opcode")
            },
        }
        canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.assertEqual(
            digest,
            "1b7a68449384a00a3c4841aea897b798a861f34f320cb40703ac0574fe2cfb02",
            "Current-generation HWTileDesc layout snapshot drifted; update spec + snapshot "
            "intentionally together in an H-phase change (generator remains spec-driven).",
        )

    # 6. Generator --check freshness + all-artifact tamper/missing detection ----------------------
    def test_06_generator_check_and_all_artifacts_tamper(self):
        env = self.env
        check = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check"],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("Contract check OK", check.stdout)
        expected_generated = {
            "compiler/_contract_gen.py",
            "driver/include/internal/litenpu_capability_gen.h",
            "driver/kernel/include/uapi/litenpu_contract_gen.h",
            "compiler/_plan_contract_gen.py",
            "driver/include/internal/litenpu_plan_contract_gen.h",
            "compiler/_hw_desc_contract_gen.py",
            "driver/include/internal/litenpu_hw_desc_contract_gen.h",
            "compiler/_op_registry_gen.py",
            "driver/include/internal/litenpu_op_registry_gen.h",
            "adapters/onnxruntime/_ep_context_gen.py",
            "adapters/onnxruntime/_ep_context_gen.h",
        }
        self.assertEqual(len(gen_contracts.GENERATED_RELS), 11)
        self.assertEqual({p.as_posix() for p in gen_contracts.GENERATED_RELS}, expected_generated)
        rendered = gen_contracts.render_contracts(self.cap_spec, self.plan_spec)
        self.assertIn("compiler/_hw_desc_contract_gen.py", rendered)
        self.assertIn("driver/include/internal/litenpu_hw_desc_contract_gen.h", rendered)
        self.assertIn("compiler/_op_registry_gen.py", rendered)
        self.assertIn("driver/include/internal/litenpu_op_registry_gen.h", rendered)
        self.assertIn("adapters/onnxruntime/_ep_context_gen.py", rendered)
        self.assertIn("adapters/onnxruntime/_ep_context_gen.h", rendered)
        for rel, expected in rendered.items():
            self.assertEqual((_REPO_ROOT / rel).read_text(encoding="utf-8"), expected, rel)
            self.assertIn("DO NOT EDIT", expected, rel)
        self.assertEqual(set(rendered.keys()), expected_generated)
        self.assertEqual(set(rendered.keys()), {p.as_posix() for p in gen_contracts.GENERATED_RELS})
        # Independent fixture root containing all four specs.
        base = _WORK / "tamper"
        shutil.rmtree(base, ignore_errors=True)
        root = base / "root"
        out = base / "out"
        (root / "spec").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("capability_geometry.json", "plan_contract.json", "ops.json", "ep_context.json"):
            shutil.copyfile(_REPO_ROOT / "spec" / name, root / "spec" / name)
        rel_root = os.path.relpath(str(root), str(_REPO_ROOT))
        rel_out = os.path.relpath(str(out), str(_REPO_ROOT))
        write = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--write",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(write.returncode, 0, write.stderr)
        for rel in (p.as_posix() for p in gen_contracts.GENERATED_RELS):
            self.assertTrue((out / rel).is_file(), rel)
            self.assertEqual((out / rel).read_bytes(), (_REPO_ROOT / rel).read_bytes(), rel)
        fresh = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        for rel in sorted(p.as_posix() for p in gen_contracts.GENERATED_RELS):
            with self.subTest(tamper=rel):
                target = out / rel
                original = target.read_text(encoding="utf-8")
                target.write_text(
                    original + ("\n# tampered\n" if rel.endswith(".py") else "\n/* tampered */\n"),
                    encoding="utf-8",
                )
                tampered = subprocess.run(
                    [sys.executable, "tools/gen_contracts.py", "--check",
                     "--root", rel_root, "--output-dir", rel_out],
                    cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertNotEqual(tampered.returncode, 0)
                self.assertIn(f"STALE {rel}", tampered.stderr)
                target.write_text(original, encoding="utf-8")
        # Missing generated artifact also reported stale.
        missing_rel = "compiler/_hw_desc_contract_gen.py"
        missing = out / missing_rel
        original = missing.read_text(encoding="utf-8")
        missing.unlink()
        absent = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(absent.returncode, 0)
        self.assertIn(f"STALE {missing_rel}", absent.stderr)
        missing.write_text(original, encoding="utf-8")
        # A valid spec mutation (new alias) with stale generated artifacts is also reported by
        # --check for the affected descriptor artifacts (no repo files touched).
        fixture_plan_path = root / "spec" / "plan_contract.json"
        original_plan_text = fixture_plan_path.read_text(encoding="utf-8")
        fixture_plan = json.loads(original_plan_text)
        fixture_plan["hw_tile_desc"]["aliases"]["window_cfg"].append(
            {"name": "dw_bits", "shift": 8, "width": 4}
        )
        fixture_plan_path.write_text(json.dumps(fixture_plan, indent=2) + "\n", encoding="utf-8")
        stale_spec = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(stale_spec.returncode, 0)
        self.assertIn("STALE compiler/_hw_desc_contract_gen.py", stale_spec.stderr)
        self.assertIn("STALE driver/include/internal/litenpu_hw_desc_contract_gen.h", stale_spec.stderr)
        fixture_plan_path.write_text(original_plan_text, encoding="utf-8")
        # A valid ops-spec mutation is also caught by --check for the affected registry artifacts.
        fixture_ops_path = root / "spec" / "ops.json"
        original_ops_text = fixture_ops_path.read_text(encoding="utf-8")
        fixture_ops = json.loads(original_ops_text)
        fixture_ops["ops"][0]["note"] = str(fixture_ops["ops"][0]["note"]) + " (tampered)"
        fixture_ops_path.write_text(json.dumps(fixture_ops, indent=2) + "\n", encoding="utf-8")
        stale_ops = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(stale_ops.returncode, 0)
        self.assertIn("STALE", stale_ops.stderr)
        fixture_ops_path.write_text(original_ops_text, encoding="utf-8")
        # A valid ep_context.json mutation is also caught by --check for the EPContext artifacts.
        fixture_epc_path = root / "spec" / "ep_context.json"
        original_epc_text = fixture_epc_path.read_text(encoding="utf-8")
        fixture_epc = json.loads(original_epc_text)
        fixture_epc["onnx"]["ep_sdk_version_default"] = "1.0-tampered"
        fixture_epc_path.write_text(json.dumps(fixture_epc, indent=2) + "\n", encoding="utf-8")
        stale_epc = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(stale_epc.returncode, 0)
        self.assertIn("STALE adapters/onnxruntime/_ep_context_gen.py", stale_epc.stderr)
        self.assertIn("STALE adapters/onnxruntime/_ep_context_gen.h", stale_epc.stderr)
        fixture_epc_path.write_text(original_epc_text, encoding="utf-8")

    def test_06c_generated_op_registry_python_and_c_tables(self):
        from litenpu.compiler import _op_registry_gen as opreg
        ops_path = _REPO_ROOT / "spec" / "ops.json"
        ops_spec = json.loads(ops_path.read_text(encoding="utf-8"))
        required_exports = {
            "OP_REGISTRY", "OP_CODES", "OP_ALIASES", "OP_ORDER", "ONNX_REGISTRY",
            "ONNX_DISPATCH_OPS", "ONNX_DISPATCH_EXCEPTIONS", "ONNX_NONLINEAR_OPS",
            "ONNX_STATIC_CONST_OPS", "OP_FROZEN_TOKENS", "DIAGNOSTIC_GROUP_OPS",
            "LIVENESS_FAMILY_OPS",
        }
        for name in required_exports:
            self.assertTrue(hasattr(opreg, name), name)
        self.assertEqual(dict(opreg.OP_CODES), plan_gen.LP_OP_TYPE_CODES)
        self.assertEqual(dict(opreg.OP_ALIASES), plan_gen.LP_OP_TYPE_ALIASES)
        self.assertEqual(tuple(opreg.OP_ORDER), tuple(plan_gen.LP_OP_TYPE_CODES))
        self.assertEqual(len(opreg.OP_ORDER), 32)
        self.assertEqual(set(opreg.OP_REGISTRY), set(opreg.OP_ORDER))
        canonical_by_name = {e["name"]: e for e in ops_spec["ops"]}
        for name in opreg.OP_ORDER:
            self.assertEqual(
                opreg.OP_REGISTRY[name]["onnx_ops"],
                tuple(canonical_by_name[name]["onnx_ops"]),
                name,
            )
            self.assertEqual(
                opreg.OP_REGISTRY[name]["boundary_passthrough"],
                canonical_by_name[name]["boundary_passthrough"],
                name,
            )
            self.assertEqual(opreg.OP_REGISTRY[name]["note"], canonical_by_name[name]["note"])
            self.assertEqual(
                set(opreg.OP_FROZEN_TOKENS[name]),
                {k for k, v in canonical_by_name[name]["frozen_cpu_surface"].items() if v},
                name,
            )
        onnx_by_name = {e["op_name"]: e for e in ops_spec["onnx_ops"]}
        self.assertEqual(set(opreg.ONNX_REGISTRY), set(onnx_by_name))
        self.assertEqual(len(opreg.ONNX_REGISTRY), 86)
        for op_name, entry in onnx_by_name.items():
            self.assertEqual(opreg.ONNX_REGISTRY[op_name]["notes"], entry["notes"], op_name)
            self.assertEqual(opreg.ONNX_REGISTRY[op_name]["dispatch"], entry["dispatch"], op_name)
        self.assertIsInstance(opreg.ONNX_DISPATCH_EXCEPTIONS, dict)
        self.assertEqual(set(opreg.ONNX_DISPATCH_EXCEPTIONS), {"DequantizeLinear"})
        self.assertEqual(
            opreg.ONNX_DISPATCH_EXCEPTIONS["DequantizeLinear"],
            onnx_by_name["DequantizeLinear"]["dispatch_note"],
        )
        self.assertEqual(
            set(opreg.ONNX_DISPATCH_OPS),
            {n for n, e in onnx_by_name.items() if e["dispatch"]},
        )
        self.assertEqual(len(opreg.ONNX_DISPATCH_OPS), 85)
        self.assertEqual(
            set(opreg.ONNX_DISPATCH_OPS) | set(opreg.ONNX_DISPATCH_EXCEPTIONS),
            set(opreg.ONNX_REGISTRY),
        )
        self.assertEqual(
            set(opreg.ONNX_NONLINEAR_OPS),
            {n for n, e in onnx_by_name.items() if "nonlinear" in e["frontend_roles"]},
        )
        self.assertEqual(
            set(opreg.ONNX_STATIC_CONST_OPS),
            {n for n, e in onnx_by_name.items() if "static_const" in e["frontend_roles"]},
        )
        for group, members in opreg.DIAGNOSTIC_GROUP_OPS.items():
            self.assertEqual(
                set(members),
                {n for n, e in canonical_by_name.items() if group in e["diagnostic_groups"]},
                group,
            )
        expected_families = {}
        for name, entry in canonical_by_name.items():
            expected_families.setdefault(entry["liveness_family"], set()).add(name)
        self.assertEqual(
            {k: set(v) for k, v in opreg.LIVENESS_FAMILY_OPS.items()},
            expected_families,
        )
        # Generated artifacts are marked DO NOT EDIT and the C header is a standalone
        # freestanding C99/C++17 table with read-only inline query helpers.
        py_path = _REPO_ROOT / "compiler" / "_op_registry_gen.py"
        hdr_path = _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_op_registry_gen.h"
        self.assertIn("DO NOT EDIT", py_path.read_text(encoding="utf-8"))
        hdr_text = hdr_path.read_text(encoding="utf-8")
        self.assertIn("DO NOT EDIT", hdr_text)
        self.assertIn("static inline int lp_op_registry_op_known(", hdr_text)
        self.assertIn("static inline uint8_t lp_op_registry_liveness_family(", hdr_text)
        self.assertNotIn("(*", hdr_text)
        _WORK.mkdir(parents=True, exist_ok=True)
        src = _WORK / "op_registry_probe.c"
        exe = _WORK / "op_registry_probe"
        src.write_text(
            '#include "litenpu_op_registry_gen.h"\n'
            '#include <stdio.h>\n'
            'int main(void) {\n'
            '    if (LP_OP_REGISTRY_CANONICAL_COUNT != 32u || '
            'LP_OP_REGISTRY_ONNX_OP_COUNT != 86u) return 1;\n'
            '    if (!lp_op_registry_op_known(LP_OP_TYPE_NOP)) return 2;\n'
            '    if (!lp_op_registry_op_known(LP_OP_TYPE_GEMM)) return 3;\n'
            '    if (!lp_op_registry_op_known(LP_OP_TYPE_SOFTMAX)) return 4;\n'
            '    if (!lp_op_registry_op_known(LP_OP_TYPE_PRELU)) return 5;\n'
            '    if (lp_op_registry_op_known((uint8_t)42u)) return 6;\n'
            '    if (lp_op_registry_op_known((uint8_t)255u)) return 7;\n'
            '    if (lp_op_registry_liveness_family(LP_OP_TYPE_NOP) != '
            'LP_OP_REGISTRY_LIVENESS_FAMILY_NONE) return 8;\n'
            '    if (lp_op_registry_liveness_family(LP_OP_TYPE_GEMM) != '
            'LP_OP_REGISTRY_LIVENESS_FAMILY_GEMM_CONV) return 9;\n'
            '    if (lp_op_registry_liveness_family(LP_OP_TYPE_SOFTMAX_FP32) != '
            'LP_OP_REGISTRY_LIVENESS_FAMILY_NORM) return 10;\n'
            '    if (lp_op_registry_liveness_family(LP_OP_TYPE_TRANSPOSE_2D) != '
            'LP_OP_REGISTRY_LIVENESS_FAMILY_TRANSPOSE) return 11;\n'
            '    if (lp_op_registry_liveness_family((uint8_t)255u) != '
            'LP_OP_REGISTRY_LIVENESS_FAMILY_UNKNOWN) return 12;\n'
            '    puts("OP_REGISTRY_PROBE=0");\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        for std, lang, out in (("c99", "c", exe), ("c++17", "c++", _WORK / "op_registry_probe_cpp")):
            cmd = [self._cc(), f"-std={std}", "-Wall", "-Wextra", "-Werror",
                   "-I", str(_REPO_ROOT / "driver" / "include" / "internal")]
            if lang == "c++":
                cmd += ["-x", "c++"]
            cmd += [str(src), "-o", str(out)]
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(comp.returncode, 0, f"{std} op registry probe compile failed:\n{comp.stderr}")
            run = subprocess.run([str(out)], capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(run.returncode, 0, f"{std} op registry probe failed rc={run.returncode}")
            self.assertIn("OP_REGISTRY_PROBE=0", run.stdout)

    def test_06b_ops_spec_fallback_and_explicit_missing(self):
        env = self.env
        repo_ops = gen_contracts.load_ops_spec()
        base = _WORK / "ops_spec_semantics"
        shutil.rmtree(base, ignore_errors=True)
        legacy_root = base / "legacy_root"
        (legacy_root / "spec").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            _REPO_ROOT / "spec" / "capability_geometry.json",
            legacy_root / "spec" / "capability_geometry.json",
        )
        # Default path missing in an old fixture root falls back to the repository ops spec.
        self.assertEqual(gen_contracts.load_ops_spec(root=legacy_root), repo_ops)
        # A fixture-local ops spec wins over the repository default.
        local_root = base / "local_root"
        (local_root / "spec").mkdir(parents=True, exist_ok=True)
        local_ops = json.loads((_REPO_ROOT / "spec" / "ops.json").read_text(encoding="utf-8"))
        local_ops["ops"][0]["note"] = str(local_ops["ops"][0]["note"]) + " (fixture)"
        (local_root / "spec" / "ops.json").write_text(
            json.dumps(local_ops, indent=2) + "\n", encoding="utf-8"
        )
        loaded_local = gen_contracts.load_ops_spec(root=local_root)
        self.assertEqual(loaded_local["ops"][0]["note"], local_ops["ops"][0]["note"])
        # Explicit paths never fall back to the repository spec.
        missing_path = base / "missing_ops.json"
        with self.assertRaises(FileNotFoundError):
            gen_contracts.load_ops_spec(missing_path)
        rel_missing = os.path.relpath(str(missing_path), str(_REPO_ROOT))
        proc = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--ops-spec", rel_missing],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("Contract check error", proc.stderr)

    def test_06d_generated_ep_context_python_c99_and_fallback(self):
        import struct
        from litenpu.adapters.onnxruntime import _ep_context_gen as epc

        epc_spec = gen_contracts.load_ep_context_spec()
        self.assertEqual(epc.EPC_SCHEMA_VERSION, 1)
        self.assertEqual(epc.EPC_ONNX_DOMAIN, "com.microsoft")
        self.assertEqual(epc.EPC_ONNX_OP_TYPE, "EPContext")
        self.assertEqual(epc.EPC_SOURCE_CANONICAL, "LiteNPUExecutionProvider")
        self.assertNotIn("ep_cache_context_content", epc.EPC_STANDARD_ATTRIBUTE_SET)
        self.assertIn("ep_cache_context_content", epc.EPC_FORBIDDEN_ATTRIBUTE_SET)
        self.assertEqual(len(epc.EPC_STANDARD_ATTRIBUTES), 10)
        self.assertEqual(epc.EPC_MAGIC_BYTES, b"LNPU_EPC")
        self.assertEqual(epc.EPC_FORMAT_VERSION, 1)
        self.assertEqual(epc.EPC_HEADER_BYTES, 96)
        self.assertEqual(epc.EPC_TLV_HEADER_BYTES, 16)
        self.assertEqual(epc.EPC_V6_PKG_ABI_VERSION, 6)
        self.assertEqual(epc.EPC_V6_PKG_MAGIC, int(self.cap_spec["abi"]["pkg_magic"]))
        for sname, sz in epc.EPC_WIRE_STRUCT_SIZES.items():
            self.assertEqual(struct.calcsize(epc.EPC_WIRE_STRUCT_FORMATS[sname]), sz, sname)

        # Adapter-local pure C99 header contract: NOT under driver/include/internal/,
        # includes ONLY <stdint.h> (zero ORT headers, zero driver internal headers).
        hdr_path = _REPO_ROOT / "adapters" / "onnxruntime" / "_ep_context_gen.h"
        py_path = _REPO_ROOT / "adapters" / "onnxruntime" / "_ep_context_gen.py"
        self.assertTrue(hdr_path.is_file())
        self.assertTrue(py_path.is_file())
        self.assertFalse(
            (_REPO_ROOT / "driver" / "include" / "internal" / "_ep_context_gen.h").exists()
        )
        self.assertFalse(
            (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_ep_context_gen.h").exists()
        )
        hdr_text = hdr_path.read_text(encoding="utf-8")
        self.assertIn("DO NOT EDIT", hdr_text)
        self.assertIn("DO NOT EDIT", py_path.read_text(encoding="utf-8"))
        include_lines = [
            line.strip() for line in hdr_text.splitlines() if line.strip().startswith("#include")
        ]
        self.assertEqual(include_lines, ["#include <stdint.h>"])

        # Strict standalone C99 + C++17 compile/run probe with NO driver/ or ORT include paths.
        _WORK.mkdir(parents=True, exist_ok=True)
        src = _WORK / "ep_context_gen_probe.c"
        exe_c = _WORK / "ep_context_gen_probe_c"
        exe_cpp = _WORK / "ep_context_gen_probe_cpp"
        src.write_text(
            '#include "_ep_context_gen.h"\n'
            '#include <stdio.h>\n'
            '#include <string.h>\n'
            'int main(void) {\n'
            '    if (strcmp(LP_EPC_ONNX_DOMAIN, "com.microsoft") != 0) return 1;\n'
            '    if (strcmp(LP_EPC_ONNX_OP_TYPE, "EPContext") != 0) return 2;\n'
            '    if (strcmp(LP_EPC_SOURCE_CANONICAL, "LiteNPUExecutionProvider") != 0) return 3;\n'
            '    if (strcmp(LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT, "ep_cache_context_content") != 0) return 4;\n'
            '    if (LP_EPC_STANDARD_ATTR_COUNT != 10u) return 5;\n'
            '    if (LP_EPC_HEADER_BYTES != 96u || LP_EPC_TLV_HEADER_BYTES != 16u) return 6;\n'
            '    if (LP_EPC_MAGIC_U64_LE != UINT64_C(0x4350455F55504E4C)) return 7;\n'
            '    if (LP_EPC_TLV_TAG_HW_FINGERPRINT != 1u || LP_EPC_TLV_TAG_PARTITION_META != 6u) return 8;\n'
            '    if (LP_EPC_VARIANT_ENTRY_BYTES != 80u || LP_EPC_V6_PKG_BLOB_HEADER_BYTES != 48u) return 9;\n'
            '    if (LP_EPC_WRAPPER_FUSION_VERSION != 1u || LP_EPC_WRAPPER_CAST_MIXED != (-1)) return 10;\n'
            '    if (LP_EPC_MAX_SHARDS != 8u || LP_EPC_MAX_M_TIERS != 8u || LP_EPC_MAX_IOS != 127u) return 11;\n'
            '    if (LP_EPC_OK != 0 || LP_EPC_ERR_HW_MISMATCH != (-25)) return 12;\n'
            '    puts("EP_CONTEXT_GEN_PROBE=0");\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        for std, lang, out in (("c99", "c", exe_c), ("c++17", "c++", exe_cpp)):
            cmd = [
                self._cc(), f"-std={std}", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-I", str(_REPO_ROOT / "adapters" / "onnxruntime"),
            ]
            if lang == "c++":
                cmd += ["-x", "c++"]
            cmd += [str(src), "-o", str(out)]
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(comp.returncode, 0, f"{std} ep_context probe compile failed:\n{comp.stderr}")
            run = subprocess.run([str(out)], capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(run.returncode, 0, f"{std} ep_context probe failed rc={run.returncode}")
            self.assertIn("EP_CONTEXT_GEN_PROBE=0", run.stdout)

        # Legacy-root fallback, local fixture precedence, and explicit --ep-context-spec missing error.
        base = _WORK / "ep_context_spec_semantics"
        shutil.rmtree(base, ignore_errors=True)
        legacy_root = base / "legacy_root"
        (legacy_root / "spec").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            _REPO_ROOT / "spec" / "capability_geometry.json",
            legacy_root / "spec" / "capability_geometry.json",
        )
        self.assertEqual(gen_contracts.load_ep_context_spec(root=legacy_root), epc_spec)

        local_root = base / "local_root"
        (local_root / "spec").mkdir(parents=True, exist_ok=True)
        local_epc = copy.deepcopy(epc_spec)
        local_epc["onnx"]["ep_sdk_version_default"] = "1.0-fixture"
        (local_root / "spec" / "ep_context.json").write_text(
            json.dumps(local_epc, indent=2) + "\n", encoding="utf-8"
        )
        self.assertEqual(
            gen_contracts.load_ep_context_spec(root=local_root)["onnx"]["ep_sdk_version_default"],
            "1.0-fixture",
        )

        missing_path = base / "missing_ep_context.json"
        with self.assertRaises(FileNotFoundError):
            gen_contracts.load_ep_context_spec(missing_path)
        rel_missing = os.path.relpath(str(missing_path), str(_REPO_ROOT))
        proc = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check",
             "--ep-context-spec", rel_missing],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("Contract check error", proc.stderr)

        # Schema negative checks reject invalid mutations deterministically.
        bad_cases = []
        s = copy.deepcopy(epc_spec)
        s["onnx"]["source_canonical"] = "WrongEP"
        bad_cases.append(s)
        s = copy.deepcopy(epc_spec)
        s["onnx"]["standard_attributes"][0]["name"] = "ep_cache_context_content"
        bad_cases.append(s)
        s = copy.deepcopy(epc_spec)
        s["envelope"]["format_version"] = 2
        bad_cases.append(s)
        s = copy.deepcopy(epc_spec)
        s["wire_structs"]["tlv_header"]["fields"][1]["offset"] = 4
        bad_cases.append(s)
        s = copy.deepcopy(epc_spec)
        s["status_codes"]["ERR_BAD_MAGIC"] = 3
        bad_cases.append(s)
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                gen_contracts.validate_ep_context_spec(bad, self.cap_spec, self.plan_spec)


if __name__ == "__main__":
    unittest.main()
