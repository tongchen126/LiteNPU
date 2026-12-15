#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified execution backends for `LiteNPU` verification (`ir`, `emulator`, `c_sw`, `migen_sim`, `xsim`, `fpga`)."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from migen import Module, Signal, passive, run_simulation
from migen.fhdl import verilog
from litex.gen import LiteXModule
from litedram.common import LiteDRAMNativePort

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    JobState,
    OpType,
    PackageHeader,
    PackageIOBinding,
    SchedDebugLevel,
    align_up,
    get_tool_env,
    get_vivado_bin,
    load_hw_config_from_dir,
    unpack_job_table,
    unpack_package_io_bindings,
)
from litenpu.compiler import (
    CompiledPackage,
    GoldenTileEmulator,
    build_metadata_dict,
    evaluate_graph_ir,
    parse_package,
)
from litenpu.compiler.emulator import _nhwc_shape_from_io_binding
from litenpu.core import TileEngine
from litenpu.deploy.bundle import create_deployment_bundle
from litenpu.deploy.transport import (
    LXSLClient,
    load_boot_json_segments,
    load_sram_bitstream,
    parse_scheduler_serial_log,
    parse_soc_metadata,
    strip_ansi,
    sync_bios_prompt,
    upload_segments_and_boot_sfl,
    wait_scheduler_ready,
)
from litenpu.frontend import TensorDMA
from litenpu.deploy.legacy_lxsl import (
    build_scheduler_firmware,
    get_firmware_dir,
)
from litenpu.software import (
    get_host_sources,
    get_include_dir,
    get_src_dir,
)


# Shared Paths & C Error Codes ---------------------------------------------------------------------

VIVADO_BIN = get_vivado_bin()

LITENPU_OK                    = 0
LITENPU_ERR_NULL_PTR          = -1
LITENPU_ERR_ALIGNMENT         = -2
LITENPU_ERR_HW_CAPS_MISMATCH  = -8
LITENPU_ERR_UNSUPPORTED_OP    = -9
LITENPU_ERR_UNSUPPORTED_DTYPE = -10
LITENPU_ERR_HAL_DMA           = -11
LITENPU_ERR_HAL_CFG           = -12
LITENPU_ERR_HAL_TIMEOUT       = -13
LITENPU_ERR_BOUNDS            = -14


# Shared C Runtime ABI Structs & Aligned Memory ----------------------------------------------------

class CHwCaps(ctypes.Structure):
    _fields_ = [
        ("abi_version",        ctypes.c_uint8),
        ("simd_k",             ctypes.c_uint8),
        ("lanes_n",            ctypes.c_uint8),
        ("dma_bytes",          ctypes.c_uint8),
        ("tile_m",             ctypes.c_uint8),
        ("tile_n",             ctypes.c_uint8),
        ("tile_k",             ctypes.c_uint8),
        ("num_engines",        ctypes.c_uint8),
        ("dtype_mask",         ctypes.c_uint32),
        ("feature_mask",       ctypes.c_uint32),
        ("onchip_arena_bytes", ctypes.c_uint32),
    ]


class CLayerProf(ctypes.Structure):
    _fields_ = [
        ("total_cycles",      ctypes.c_uint32),
        ("hw_cycles",         ctypes.c_uint32),
        ("hw_stall_cycles",   ctypes.c_uint32),
        ("im2col_cycles",     ctypes.c_uint32),
        ("compact_cycles",    ctypes.c_uint32),
        ("cpu_op_cycles",     ctypes.c_uint32),
        ("cache_sync_cycles", ctypes.c_uint32),
        ("tile_dispatches",   ctypes.c_uint32),
    ]


class CRunStats(ctypes.Structure):
    _fields_ = [
        ("hw_cycles",         ctypes.c_uint64),
        ("hw_stall_cycles",   ctypes.c_uint64),
        ("total_cycles",      ctypes.c_uint32),
        ("hw_wall_cycles",    ctypes.c_uint32),
        ("im2col_cycles",     ctypes.c_uint32),
        ("compact_cycles",    ctypes.c_uint32),
        ("cpu_op_cycles",     ctypes.c_uint32),
        ("cache_sync_cycles", ctypes.c_uint32),
        ("io_copy_cycles",    ctypes.c_uint32),
        ("tile_dispatches",   ctypes.c_uint32),
        ("cache_sync_count",  ctypes.c_uint32),
        ("hw_layers",         ctypes.c_uint32),
        ("cpu_layers",        ctypes.c_uint32),
        ("profiled_layers",   ctypes.c_uint32),
    ]


class CContext(ctypes.Structure):
    _fields_ = [
        ("hdr",                ctypes.c_void_p),
        ("layers",             ctypes.c_void_p),
        ("weights_blob",       ctypes.c_void_p),
        ("epilogue_blob",      ctypes.c_void_p),
        ("arena",              ctypes.c_void_p),
        ("layer_prof",         ctypes.POINTER(CLayerProf)),
        ("layer_prof_cap",     ctypes.c_uint32),
        ("arena_capacity",     ctypes.c_uint32),
        ("pkg_total_bytes",    ctypes.c_uint32),
        ("max_k_chunk",        ctypes.c_uint32),
        ("arena_dirty_cpu_lo", ctypes.c_uint32),
        ("arena_dirty_cpu_hi", ctypes.c_uint32),
        ("hw_caps",            CHwCaps),
        ("last_stats",         CRunStats),
    ]


class CTileDesc(ctypes.Structure):
    _fields_ = [
        ("in_base",        ctypes.c_void_p),
        ("weight_base",    ctypes.c_void_p),
        ("epi_base",       ctypes.c_void_p),
        ("out_base",       ctypes.c_void_p),
        ("in2_base",       ctypes.c_void_p),
        ("lut_base",       ctypes.c_void_p),
        ("in_row_stride",  ctypes.c_uint32),
        ("out_row_stride", ctypes.c_uint32),
        ("in2_stride",     ctypes.c_uint32),
        ("k_len",          ctypes.c_uint32),
        ("spatial_cfg",    ctypes.c_uint32),
        ("window_cfg",     ctypes.c_uint32),
        ("pad_zp_cfg",     ctypes.c_uint32),
        ("op_mode",        ctypes.c_uint8),
        ("accum_init",     ctypes.c_uint8),
        ("accum_out",      ctypes.c_uint8),
        ("per_channel",    ctypes.c_uint8),
        ("in_dtype",       ctypes.c_uint8),
        ("w_dtype",        ctypes.c_uint8),
        ("out_dtype",      ctypes.c_uint8),
        ("fused_lut",      ctypes.c_uint8),
        ("asym_w_zp",      ctypes.c_uint8),
        ("modifier_flag",  ctypes.c_uint8),
        ("out_zp",         ctypes.c_int8),
        ("clamp_min",      ctypes.c_int8),
        ("clamp_max",      ctypes.c_int8),
        ("m_valid",        ctypes.c_uint8),
        ("spatial_im2col", ctypes.c_uint8),
        ("reuse_epi",       ctypes.c_uint8),
        ("sp_cache_reset",  ctypes.c_uint8),
        ("tile_blocked_in", ctypes.c_uint8),
        ("reuse_lut",       ctypes.c_uint8),
        ("win_hi4",         ctypes.c_uint8),
        ("tile_coord",     ctypes.c_uint32),
        ("in2_raw_u32",    ctypes.c_uint32),
        ("addr_space_cfg", ctypes.c_uint32),
    ]


class CHwTileDesc(ctypes.Structure):
    _fields_ = [
        ("flags",          ctypes.c_uint32),
        ("in_base",        ctypes.c_uint32),
        ("weight_base",    ctypes.c_uint32),
        ("epi_base",       ctypes.c_uint32),
        ("out_base",       ctypes.c_uint32),
        ("in_row_stride",  ctypes.c_uint32),
        ("out_row_stride", ctypes.c_uint32),
        ("k_len",          ctypes.c_uint32),
        ("quant_cfg",      ctypes.c_uint32),
        ("in2_base",       ctypes.c_uint32),
        ("in2_stride",     ctypes.c_uint32),
        ("spatial_cfg",    ctypes.c_uint32),
        ("window_cfg",     ctypes.c_uint32),
        ("pad_zp_cfg",     ctypes.c_uint32),
        ("tile_coord",     ctypes.c_uint32),
        ("addr_space_cfg", ctypes.c_uint32),
    ]

    @property
    def desc_meta(self) -> int:
        return int(self.addr_space_cfg)

    @desc_meta.setter
    def desc_meta(self, val: int) -> None:
        self.addr_space_cfg = int(val) & 0xFFFFFFFF


class CPackageIOBinding(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("direction",        ctypes.c_uint8),
        ("dtype",            ctypes.c_uint8),
        ("zp",               ctypes.c_int8),
        ("ndim",             ctypes.c_uint8),
        ("arena_offset",     ctypes.c_uint32),
        ("byte_size",        ctypes.c_uint32),
        ("row_stride_bytes", ctypes.c_uint32),
        ("scale",            ctypes.c_float),
        ("shape",            ctypes.c_uint32 * 4),
        ("name",             ctypes.c_char * 24),
        ("reserved",         ctypes.c_uint8 * 4),
    ]


class AlignedBuffer:
    """64-byte aligned ctypes buffer backed by Python memory."""

    def __init__(self, size_bytes: int, initial_bytes: bytes | None = None):
        alloc_len  = max(size_bytes, 64) + LITENPU_ALIGN_BYTES
        self._raw  = (ctypes.c_uint8 * alloc_len)()
        base_addr  = ctypes.addressof(self._raw)
        rem        = base_addr % LITENPU_ALIGN_BYTES
        self.pad   = 0 if rem == 0 else (LITENPU_ALIGN_BYTES - rem)
        self.addr  = base_addr + self.pad
        self.size  = max(size_bytes, 64)
        if initial_bytes is not None:
            if len(initial_bytes) > self.size:
                raise ValueError(f"Initial bytes ({len(initial_bytes)}) exceed buffer size ({self.size}).")
            ctypes.memmove(self.addr, initial_bytes, len(initial_bytes))

    def read_bytes(self, nbytes: int | None = None, offset: int = 0) -> bytes:
        length = self.size if nbytes is None else nbytes
        return ctypes.string_at(self.addr + offset, length)


def hw_caps_from_config(cfg: HardwareConfig) -> CHwCaps:
    return CHwCaps(
        abi_version        = cfg.abi_version,
        simd_k             = cfg.simd_k,
        lanes_n            = cfg.lanes_n,
        dma_bytes          = cfg.dma_bus_width // 8,
        tile_m             = cfg.tile_m,
        tile_n             = cfg.tile_n,
        tile_k             = cfg.tile_k,
        num_engines        = cfg.num_engines,
        dtype_mask         = cfg.dtype_mask,
        feature_mask       = cfg.feature_mask,
        onchip_arena_bytes = cfg.onchip_arena_bytes,
    )


def retarget_hw_config(base_cfg: HardwareConfig, features: HWFeature | int | str) -> HardwareConfig:
    """Clone `base_cfg` with new `features` while recomputing default `supported_dtypes`."""
    return dataclasses.replace(base_cfg, features=features, supported_dtypes=None)


def _np_dtype_from_code(dt_code: int) -> np.dtype:
    code = int(dt_code) & 0xFF
    if code == int(DType.INT32):
        return np.dtype(np.int32)
    if code == int(DType.UINT8):
        return np.dtype(np.uint8)
    return np.dtype(np.int8)


def _bind_multi_io_symbols(lib: ctypes.CDLL) -> None:
    if hasattr(lib, "litenpu_run_multi"):
        lib.litenpu_get_num_inputs.argtypes = [ctypes.POINTER(CContext)]
        lib.litenpu_get_num_inputs.restype  = ctypes.c_uint32
        lib.litenpu_get_num_outputs.argtypes = [ctypes.POINTER(CContext)]
        lib.litenpu_get_num_outputs.restype  = ctypes.c_uint32
        lib.litenpu_get_input_binding.argtypes = [
            ctypes.POINTER(CContext), ctypes.c_uint32, ctypes.POINTER(CPackageIOBinding),
        ]
        lib.litenpu_get_input_binding.restype = ctypes.c_int
        lib.litenpu_get_output_binding.argtypes = [
            ctypes.POINTER(CContext), ctypes.c_uint32, ctypes.POINTER(CPackageIOBinding),
        ]
        lib.litenpu_get_output_binding.restype = ctypes.c_int
        lib.litenpu_run_multi.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.litenpu_run_multi.restype = ctypes.c_int


def _c_binding_to_pkg_io(ob: CPackageIOBinding) -> PackageIOBinding:
    b_name = bytes(ob.name).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return PackageIOBinding(
        direction         = int(ob.direction),
        dtype             = int(ob.dtype),
        zp                = int(ob.zp),
        ndim              = int(ob.ndim),
        arena_offset      = int(ob.arena_offset),
        byte_size         = int(ob.byte_size),
        row_stride_bytes  = int(ob.row_stride_bytes),
        scale             = float(ob.scale),
        shape0            = int(ob.shape[0]),
        shape1            = int(ob.shape[1]),
        shape2            = int(ob.shape[2]),
        shape3            = int(ob.shape[3]),
        name              = b_name,
        layout            = int(ob.reserved[0]),
        prepack_kind      = int(ob.reserved[1]),
        prepack_pad_value = int(ob.reserved[2]),
        prepack_flags     = int(ob.reserved[3]),
    )


def _resolve_multi_input_blobs(
    in_spec: list[tuple[str, int]],
    q_inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
) -> list[bytes]:
    if not isinstance(q_inputs, dict) and len(q_inputs) != len(in_spec):
        raise ValueError(f"Expected {len(in_spec)} positional inputs, got {len(q_inputs)}.")
    blobs: list[bytes] = []
    for idx, (b_name, exp_bytes) in enumerate(in_spec):
        if isinstance(q_inputs, dict):
            if b_name in q_inputs:
                arr = q_inputs[b_name]
            elif len(in_spec) == 1 and len(q_inputs) == 1:
                arr = next(iter(q_inputs.values()))
            else:
                raise KeyError(f"Missing required input '{b_name}' for multi-IO runtime.")
        else:
            arr = q_inputs[idx]
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        if raw.nbytes != exp_bytes:
            raise ValueError(f"Input '{b_name}' byte length mismatch: expected {exp_bytes}, got {raw.nbytes}.")
        blobs.append(raw.tobytes())
    return blobs


def _decode_multi_io_outputs(
    pkg_bytes: bytes,
    out_bindings: list[CPackageIOBinding],
    raw_out_bytes: list[bytes],
) -> dict[str, np.ndarray]:
    _, pkg_layers, _, _ = parse_package(pkg_bytes)
    pkg_obs = [_c_binding_to_pkg_io(ob) for ob in out_bindings]
    alias_counts: dict[int, int] = {}
    for pob in pkg_obs:
        off = int(pob.arena_offset)
        alias_counts[off] = alias_counts.get(off, 0) + 1

    outputs: dict[str, np.ndarray] = {}
    for idx, (pob, raw_b) in enumerate(zip(pkg_obs, raw_out_bytes)):
        out_np_dt = _np_dtype_from_code(pob.dtype)
        elem_b    = int(out_np_dt.itemsize)
        arr       = np.frombuffer(raw_b, dtype=out_np_dt).copy()
        c_hint    = (int(pob.row_stride_bytes) // elem_b) if (
            int(pob.row_stride_bytes) >= elem_b and (int(pob.row_stride_bytes) % elem_b) == 0
        ) else 0
        prod_layer = next(
            (
                ly for ly in reversed(pkg_layers)
                if (not ly.out_onchip) and
                ly.op_type != int(OpType.NOP) and
                int(ly.out_arena_off) == int(pob.arena_offset) and
                (c_hint == 0 or int(ly.out_c) == c_hint)
            ),
            None,
        )
        if (
            alias_counts.get(int(pob.arena_offset), 0) <= 1 and
            prod_layer is not None and
            (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * elem_b) == int(pob.byte_size)
        ):
            arr = arr.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
        else:
            ob_shp = _nhwc_shape_from_io_binding(pob, elem_b)
            if ob_shp is not None:
                arr = arr.reshape(ob_shp)
            elif prod_layer is not None and (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * elem_b) == int(pob.byte_size):
                arr = arr.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
        out_key = pob.name if pob.name else (f"output_{idx}" if len(pkg_obs) > 1 else "output")
        outputs[out_key] = arr
    return outputs


# CSR Bitfield Packing Helpers ---------------------------------------------------------------------

def pack_flags_word(
    *,
    accum_init: int = 1,
    accum_out: int = 1,
    per_channel: int = 1,
    op_mode: HWOpMode | int = HWOpMode.GEMM,
    in_dtype: DType | int = DType.INT8,
    w_dtype: DType | int = DType.INT8,
    m_valid: int = 0,
    out_dtype: DType | int = DType.INT8,
    fused_lut: int = 0,
    asym_w_zp: int = 0,
    modifier_flag: int = 0,
    spatial_im2col: int = 0,
) -> int:
    return (
        ((accum_init & 1) << 0) |
        ((accum_out & 1) << 1) |
        ((per_channel & 1) << 2) |
        ((int(op_mode) & 0x1F) << 3) |
        ((int(in_dtype) & 0xF) << 8) |
        ((int(w_dtype) & 0xF) << 12) |
        ((m_valid & 0xFF) << 16) |
        ((int(out_dtype) & 0xF) << 24) |
        ((fused_lut & 1) << 28) |
        ((asym_w_zp & 1) << 29) |
        ((modifier_flag & 1) << 30) |
        ((spatial_im2col & 1) << 31)
    )


def pack_quant_word(
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    *,
    reuse_epi: bool = False,
    sp_cache_reset: bool = False,
    tile_blocked_in: bool = False,
    reuse_lut: bool = False,
) -> int:
    word = ((out_zp & 0xFF) << 0) | ((clamp_min & 0xFF) << 8) | ((clamp_max & 0xFF) << 16)
    if reuse_epi:
        word |= (1 << 24)
    if sp_cache_reset:
        word |= (1 << 25)
    if tile_blocked_in:
        word |= (1 << 26)
    if reuse_lut:
        word |= (1 << 27)
    return word


def pack_win_cfg(
    kh: int,
    kw: int,
    sh: int = 1,
    sw: int = 1,
    dh: int = 1,
    dw: int = 1,
    aux: int = 0,
) -> int:
    return (
        ((kh & 0xF) << 28) |
        ((kw & 0xF) << 24) |
        ((sh & 0xF) << 20) |
        ((sw & 0xF) << 16) |
        ((dh & 0xF) << 12) |
        ((dw & 0xF) << 8)  |
        (aux & 0xFF)
    )


def pack_pad_zp(pad_t: int, pad_l: int, in_zp: int, in2_zp: int = 0) -> int:
    return (
        ((pad_t & 0xFF) << 24) |
        ((pad_l & 0xFF) << 16) |
        ((in2_zp & 0xFF) << 8) |
        (in_zp & 0xFF)
    )


# Shared RTL Wrapper & Passive AXI-Stream Monitor --------------------------------------------------

class EngineDMAHarness(LiteXModule):
    """Unified `TileEngine` + `TensorDMA` (`LiteDRAMNativePort`) wrapper for Migen & Vivado `xsim`."""

    def __init__(
        self,
        cfg: HardwareConfig,
        addr_width: int = 18,
        fifo_depth: int = 32,
        expose_port_ios: bool = False,
        cmdq_depth: int = 32,
    ):
        self.cfg             = cfg
        self.expose_port_ios = expose_port_ios
        self.rd_port = rd_port = LiteDRAMNativePort("read",  address_width=addr_width, data_width=cfg.dma_bus_width)
        self.wr_port = wr_port = LiteDRAMNativePort("write", address_width=addr_width, data_width=cfg.dma_bus_width)
        self.engine  = eng     = TileEngine(cfg, cmdq_depth=cmdq_depth)
        self.dma     = dma     = TensorDMA(
            rd_port=rd_port, wr_port=wr_port, fifo_depth=fifo_depth,
            onchip_arena_bytes=cfg.onchip_arena_bytes,
        )

        self.cmd_start      = Signal()
        self.cmd_soft_reset = Signal()
        self.cfg_flags      = Signal(32)
        self.cfg_in_base    = Signal(32)
        self.cfg_w_base     = Signal(32)
        self.cfg_epi_base   = Signal(32)
        self.cfg_out_base   = Signal(32)
        self.cfg_in_stride  = Signal(32)
        self.cfg_out_stride = Signal(32)
        self.cfg_k_len      = Signal(32)
        self.cfg_quant      = Signal(32)
        self.cfg_in2_base   = Signal(32)
        self.cfg_in2_stride = Signal(32)
        self.cfg_spatial    = Signal(32)
        self.cfg_window     = Signal(32)
        self.cfg_pad_zp     = Signal(32)
        self.cfg_tile_coord = Signal(32)
        self.cfg_addr_space = Signal(32)

        self.sts_busy       = Signal()
        self.sts_done       = Signal()
        self.sts_dma_err    = Signal()
        self.sts_cfg_err    = Signal()
        self.sts_feat_mask  = Signal(32)
        self.sts_cycles     = Signal(32)
        self.sts_stalls     = Signal(32)

        # CommandRing v2 (`cmdq`) control & status signals.
        self.cmdq_abort             = Signal()
        self.cmdq_base              = Signal(32)
        self.cmdq_ring_order        = Signal(8, reset=16)
        self.cmdq_wptr              = Signal(32)
        self.sts_cmdq_busy          = Signal()
        self.sts_cmdq_idle          = Signal()
        self.sts_cmdq_done          = Signal()
        self.sts_cmdq_err           = Signal()
        self.sts_cmdq_dma_err       = Signal()
        self.sts_cmdq_cfg_err       = Signal()
        self.sts_cmdq_depth         = Signal(8)
        self.sts_cmdq_rptr          = Signal(32)
        self.sts_cmdq_completed_seq = Signal(32)
        self.sts_cmdq_completed     = Signal(32)
        self.sts_cmdq_err_idx       = Signal(32)

        # # #

        self.comb += [
            dma.connect_engine(eng),
            eng.ctrl.fields.start.eq(self.cmd_start),
            eng.ctrl.fields.soft_reset.eq(self.cmd_soft_reset),
            eng.cmdq_abort_i.eq(self.cmdq_abort),
            eng.cmdq_ring_base_i.eq(self.cmdq_base),
            eng.cmdq_ring_order_i.eq(self.cmdq_ring_order),
            eng.cmdq_wptr_i.eq(self.cmdq_wptr),
            eng.flags.storage.eq(self.cfg_flags),
            eng.flags.fields.accum_init.eq(self.cfg_flags[0]),
            eng.flags.fields.accum_out.eq(self.cfg_flags[1]),
            eng.flags.fields.per_channel.eq(self.cfg_flags[2]),
            eng.flags.fields.op_mode.eq(self.cfg_flags[3:8]),
            eng.flags.fields.in_dtype.eq(self.cfg_flags[8:12]),
            eng.flags.fields.w_dtype.eq(self.cfg_flags[12:16]),
            eng.flags.fields.m_valid.eq(self.cfg_flags[16:24]),
            eng.flags.fields.out_dtype.eq(self.cfg_flags[24:28]),
            eng.flags.fields.fused_lut.eq(self.cfg_flags[28]),
            eng.flags.fields.asym_w_zp.eq(self.cfg_flags[29]),
            eng.flags.fields.modifier_flag.eq(self.cfg_flags[30]),
            eng.flags.fields.spatial_im2col.eq(self.cfg_flags[31]),
            eng.in_base.storage.eq(self.cfg_in_base),
            eng.weight_base.storage.eq(self.cfg_w_base),
            eng.epi_base.storage.eq(self.cfg_epi_base),
            eng.out_base.storage.eq(self.cfg_out_base),
            eng.in_row_stride.storage.eq(self.cfg_in_stride),
            eng.out_row_stride.storage.eq(self.cfg_out_stride),
            eng.k_len.storage.eq(self.cfg_k_len),
            eng.quant_cfg.storage.eq(self.cfg_quant),
            eng.quant_cfg.fields.out_zp.eq(self.cfg_quant[0:8]),
            eng.quant_cfg.fields.clamp_min.eq(self.cfg_quant[8:16]),
            eng.quant_cfg.fields.clamp_max.eq(self.cfg_quant[16:24]),
            eng.quant_cfg.fields.reuse_epi.eq(self.cfg_quant[24]),
            eng.quant_cfg.fields.sp_cache_reset.eq(self.cfg_quant[25]),
            eng.quant_cfg.fields.tile_blocked_in.eq(self.cfg_quant[26]),
            eng.quant_cfg.fields.reuse_lut.eq(self.cfg_quant[27]),
            eng.quant_cfg.fields.win_sw_hi.eq(self.cfg_quant[28]),
            eng.quant_cfg.fields.win_sh_hi.eq(self.cfg_quant[29]),
            eng.quant_cfg.fields.win_kw_hi.eq(self.cfg_quant[30]),
            eng.quant_cfg.fields.win_kh_hi.eq(self.cfg_quant[31]),
            eng.in2_base.storage.eq(self.cfg_in2_base),
            eng.in2_stride.storage.eq(self.cfg_in2_stride),
            eng.spatial_cfg.storage.eq(self.cfg_spatial),
            eng.window_cfg.storage.eq(self.cfg_window),
            eng.pad_zp_cfg.storage.eq(self.cfg_pad_zp),
            eng.tile_coord.storage.eq(self.cfg_tile_coord),
            eng.addr_space_cfg.storage.eq(self.cfg_addr_space),

            self.sts_busy.eq(eng.status.fields.busy),
            self.sts_done.eq(eng.status.fields.done),
            self.sts_dma_err.eq(eng.status.fields.dma_err),
            self.sts_cfg_err.eq(eng.status.fields.cfg_err),
            self.sts_feat_mask.eq(eng.feature_mask.status),
            self.sts_cycles.eq(eng.perf_cycles.status),
            self.sts_stalls.eq(eng.perf_stall_cycles.status),
            self.sts_cmdq_busy.eq(eng.cmdq_busy_o),
            self.sts_cmdq_idle.eq(eng.cmdq_idle_o),
            self.sts_cmdq_done.eq(~eng.cmdq_busy_o & (eng.cmdq_idle_o | eng.cmdq_err_o)),
            self.sts_cmdq_err.eq(eng.cmdq_err_o),
            self.sts_cmdq_dma_err.eq(eng.cmdq_dma_err_o),
            self.sts_cmdq_cfg_err.eq(eng.cmdq_cfg_err_o),
            self.sts_cmdq_depth.eq(eng.cmdq_depth),
            self.sts_cmdq_rptr.eq(eng.cmdq_rptr_o),
            self.sts_cmdq_completed_seq.eq(eng.cmdq_completed_seq_o),
            self.sts_cmdq_completed.eq(eng.cmdq_rptr_o),
            self.sts_cmdq_err_idx.eq(eng.cmdq_err_idx_o),
        ]

        if expose_port_ios:
            self.rd_cmd_valid   = Signal()
            self.rd_cmd_ready   = Signal()
            self.rd_cmd_addr    = Signal(addr_width)
            self.rd_rdata_valid = Signal()
            self.rd_rdata_data  = Signal(cfg.dma_bus_width)

            self.wr_cmd_valid   = Signal()
            self.wr_cmd_ready   = Signal()
            self.wr_cmd_addr    = Signal(addr_width)
            self.wr_wdata_valid = Signal()
            self.wr_wdata_ready = Signal()
            self.wr_wdata_we    = Signal(cfg.dma_bus_width // 8)
            self.wr_wdata_data  = Signal(cfg.dma_bus_width)

            self.comb += [
                self.rd_cmd_valid.eq(rd_port.cmd.valid),
                rd_port.cmd.ready.eq(self.rd_cmd_ready),
                self.rd_cmd_addr.eq(rd_port.cmd.addr),
                rd_port.rdata.valid.eq(self.rd_rdata_valid),
                rd_port.rdata.data.eq(self.rd_rdata_data),

                self.wr_cmd_valid.eq(wr_port.cmd.valid),
                wr_port.cmd.ready.eq(self.wr_cmd_ready),
                self.wr_cmd_addr.eq(wr_port.cmd.addr),
                self.wr_wdata_valid.eq(wr_port.wdata.valid),
                wr_port.wdata.ready.eq(self.wr_wdata_ready),
                self.wr_wdata_we.eq(wr_port.wdata.we),
                self.wr_wdata_data.eq(wr_port.wdata.data),
            ]

    def ios(self) -> set:
        ports = {
            self.cmd_start, self.cmd_soft_reset, self.cfg_flags,
            self.cfg_in_base, self.cfg_w_base, self.cfg_epi_base, self.cfg_out_base,
            self.cfg_in_stride, self.cfg_out_stride, self.cfg_k_len, self.cfg_quant,
            self.cfg_in2_base, self.cfg_in2_stride, self.cfg_spatial, self.cfg_window, self.cfg_pad_zp,
            self.cfg_tile_coord, self.cfg_addr_space,
            self.sts_busy, self.sts_done, self.sts_dma_err, self.sts_cfg_err,
            self.sts_feat_mask, self.sts_cycles, self.sts_stalls,
            self.cmdq_abort, self.cmdq_base, self.cmdq_ring_order, self.cmdq_wptr,
            self.sts_cmdq_busy, self.sts_cmdq_idle, self.sts_cmdq_done, self.sts_cmdq_err,
            self.sts_cmdq_dma_err, self.sts_cmdq_cfg_err, self.sts_cmdq_depth,
            self.sts_cmdq_rptr, self.sts_cmdq_completed_seq,
            self.sts_cmdq_completed, self.sts_cmdq_err_idx,
        }
        if self.expose_port_ios:
            ports |= {
                self.rd_cmd_valid, self.rd_cmd_ready, self.rd_cmd_addr,
                self.rd_rdata_valid, self.rd_rdata_data,
                self.wr_cmd_valid, self.wr_cmd_ready, self.wr_cmd_addr,
                self.wr_wdata_valid, self.wr_wdata_ready, self.wr_wdata_we, self.wr_wdata_data,
            }
        return ports


def make_axi_stream_protocol_monitor(eng: TileEngine):
    """Passive Migen monitor asserting zero mutated stalled beats and exact `wr_data.last` counts."""

    @passive
    def monitor():
        dma_bytes       = eng.cfg.dma_bus_width // 8
        pending_wr_lens = []
        cur_wr_rem      = 0
        held_wr_valid   = 0
        held_wr_data    = 0
        held_wr_last    = 0

        while True:
            if (yield eng.soft_reset) or (yield eng.dma_err):
                pending_wr_lens.clear()
                cur_wr_rem    = 0
                held_wr_valid = 0
                yield
                continue

            wv = (yield eng.wr_data.valid)
            wr = (yield eng.wr_data.ready)
            wd = (yield eng.wr_data.data)
            wl = (yield eng.wr_data.last)

            if held_wr_valid:
                if wv != 1:
                    raise AssertionError("AXI-Stream violation: wr_data.valid dropped before wr_data.ready!")
                if wd != held_wr_data or wl != held_wr_last:
                    raise AssertionError(
                        f"AXI-Stream violation: stalled wr_data mutated! "
                        f"prev=(0x{held_wr_data:x}, last={held_wr_last}) vs cur=(0x{wd:x}, last={wl})"
                    )

            if (yield eng.wr_cmd.valid) and (yield eng.wr_cmd.ready):
                rbytes = (yield eng.wr_cmd.row_bytes)
                nrows  = (yield eng.wr_cmd.num_rows)
                beats  = nrows * (rbytes // dma_bytes)
                if cur_wr_rem == 0:
                    cur_wr_rem = beats
                else:
                    pending_wr_lens.append(beats)

            if wv and wr:
                if cur_wr_rem <= 0:
                    raise AssertionError("wr_data beat fired with no active wr_cmd beats remaining!")
                exp_last = 1 if (cur_wr_rem == 1) else 0
                if wl != exp_last:
                    raise AssertionError(f"wr_data.last={wl} != expected {exp_last} (rem={cur_wr_rem})")
                cur_wr_rem -= 1
                if cur_wr_rem == 0 and pending_wr_lens:
                    cur_wr_rem = pending_wr_lens.pop(0)
                held_wr_valid = 0
            elif wv and not wr:
                held_wr_valid = 1
                held_wr_data  = wd
                held_wr_last  = wl
            else:
                held_wr_valid = 0

            yield

    return monitor()


def make_native_dram_sim_model(rd_port, wr_port, mem_bytes: bytearray, rd_latency: int = 4, stall_prob: float = 0.2, seed: int = 0):
    """Cycle-accurate `LiteDRAMNativePort` Migen model with configurable read latency and stalls."""
    rng       = np.random.default_rng(seed)
    dma_bytes = rd_port.data_width // 8

    @passive
    def dram_model():
        rd_pipe = []
        wr_pipe = []
        while True:
            rd_cmd_rdy = 1 if rng.random() >= stall_prob else 0
            wr_cmd_rdy = 1 if rng.random() >= stall_prob else 0
            yield rd_port.cmd.ready.eq(rd_cmd_rdy)
            yield wr_port.cmd.ready.eq(wr_cmd_rdy)
            yield rd_port.rdata.valid.eq(0)
            yield wr_port.wdata.ready.eq(0)

            next_rd    = []
            emitted_rd = False
            for idx, (rem, word_addr) in enumerate(rd_pipe):
                if idx == 0 and rem == 0 and not emitted_rd:
                    emitted_rd = True
                    base_b     = word_addr * dma_bytes
                    val        = int.from_bytes(mem_bytes[base_b : base_b + dma_bytes], byteorder="little")
                    yield rd_port.rdata.valid.eq(1)
                    yield rd_port.rdata.data.eq(val)
                else:
                    next_rd.append((max(0, rem - 1), word_addr))
            rd_pipe = next_rd

            next_wr      = []
            capture_addr = None
            wdata_allow  = (rng.random() >= stall_prob)
            for idx, (rem, word_addr) in enumerate(wr_pipe):
                if idx == 0 and rem == 0 and capture_addr is None and wdata_allow:
                    yield wr_port.wdata.ready.eq(1)
                    capture_addr = word_addr
                else:
                    next_wr.append((max(0, rem - 1), word_addr))
            wr_pipe = next_wr

            yield

            if (yield rd_port.cmd.valid) and (yield rd_port.cmd.ready):
                rd_pipe.append((rd_latency, (yield rd_port.cmd.addr)))

            if (yield wr_port.cmd.valid) and (yield wr_port.cmd.ready):
                wr_delay = int(rng.integers(0, 3)) if stall_prob > 0.0 else 0
                wr_pipe.append((wr_delay, (yield wr_port.cmd.addr)))

            if capture_addr is not None and (yield wr_port.wdata.valid) and (yield wr_port.wdata.ready):
                wval   = (yield wr_port.wdata.data)
                we_bm  = (yield wr_port.wdata.we)
                base_b = capture_addr * dma_bytes
                for b in range(dma_bytes):
                    if (we_bm >> b) & 1:
                        mem_bytes[base_b + b] = (wval >> (8 * b)) & 0xFF
            elif capture_addr is not None:
                wr_pipe.insert(0, (0, capture_addr))

    return dram_model()


# Tier 1 & Tier 2: IR Reference & GoldenTileEmulator -----------------------------------------------

def run_ir_reference(compiled: CompiledPackage, x_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `GraphIR` and return `(quantized_output_flat, float_output_array)`."""
    fp_out, env = evaluate_graph_ir(compiled.graph_ir, x_fp32, return_intermediates=True)
    out_np_dt   = _np_dtype_from_code(compiled.header.output_dtype)
    q_out       = np.asarray(env[compiled.graph_ir.output_name], dtype=out_np_dt).reshape(-1).copy()
    return q_out, fp_out


def run_golden_emulator(
    pkg_bytes: bytes,
    q_in: np.ndarray,
    hw_cfg: HardwareConfig,
    max_k_chunk: int = 0,
) -> np.ndarray:
    """Run `GoldenTileEmulator` and return the flattened quantized output vector."""
    emu       = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    out_np_dt = _np_dtype_from_code(emu.header.output_dtype)
    res       = emu.run(q_in, max_k_chunk=(max_k_chunk if max_k_chunk > 0 else 65536))
    return np.asarray(res, dtype=out_np_dt).reshape(-1).copy()


# Tier 3: Host C99 Software-HAL Runtime ------------------------------------------------------------

class HostCSWRuntime:
    """Cached native host `gcc` C99 runtime wrapper (`litenpu_hal_sw.c`)."""

    _CACHE: dict[Path, ctypes.CDLL] = {}

    def __init__(self, work_dir: Path | str):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        so_path = self.work_dir / "liblitenpu_harness_host_sw_v13.so"
        if so_path not in self._CACHE or not so_path.is_file():
            gcc_bin = os.environ.get("CC") or shutil.which("gcc") or "gcc"
            subprocess.run(
                [
                    gcc_bin, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", f"-I{get_include_dir()}",
                    *get_host_sources(), "-o", str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))
            self._bind(lib)
            self._CACHE[so_path] = lib
        self.lib = self._CACHE[so_path]

    @staticmethod
    def _bind(lib: ctypes.CDLL) -> None:
        lib.litenpu_init.argtypes = [
            ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.litenpu_init.restype = ctypes.c_int
        lib.litenpu_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
        lib.litenpu_run.restype  = ctypes.c_int
        lib.litenpu_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
        lib.litenpu_set_max_k_chunk.restype  = None
        lib.litenpu_set_layer_prof_buffer.argtypes = [
            ctypes.POINTER(CContext), ctypes.POINTER(CLayerProf), ctypes.c_uint32,
        ]
        lib.litenpu_set_layer_prof_buffer.restype = None
        lib.litenpu_get_last_stats.argtypes = [ctypes.POINTER(CContext), ctypes.POINTER(CRunStats)]
        lib.litenpu_get_last_stats.restype  = None
        lib.litenpu_hal_sw_set_caps.argtypes = [ctypes.POINTER(CHwCaps)]
        lib.litenpu_hal_sw_set_caps.restype  = None
        lib.litenpu_hal_sw_reset_default_caps.argtypes = []
        lib.litenpu_hal_sw_reset_default_caps.restype  = None
        lib.litenpu_hal_run_tile.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CTileDesc),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.litenpu_hal_run_tile.restype = ctypes.c_int
        lib.litenpu_set_cmd_ring_enabled.argtypes = [ctypes.c_int]
        lib.litenpu_set_cmd_ring_enabled.restype  = None
        lib.litenpu_get_cmd_ring_enabled.argtypes = []
        lib.litenpu_get_cmd_ring_enabled.restype  = ctypes.c_int
        lib.litenpu_hal_get_cmd_ring_depth.argtypes = [ctypes.c_uint8]
        lib.litenpu_hal_get_cmd_ring_depth.restype  = ctypes.c_uint32
        lib.litenpu_hal_pack_hw_desc.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CTileDesc), ctypes.POINTER(CHwTileDesc),
        ]
        lib.litenpu_hal_pack_hw_desc.restype = ctypes.c_int
        lib.litenpu_hal_submit_desc_batch.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CHwTileDesc), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.litenpu_hal_submit_desc_batch.restype = ctypes.c_int
        lib.litenpu_hal_sw_set_cmdq_depth.argtypes = [ctypes.c_uint32]
        lib.litenpu_hal_sw_set_cmdq_depth.restype  = None
        lib.litenpu_hal_sw_set_dma_base.argtypes   = [ctypes.c_size_t]
        lib.litenpu_hal_sw_set_dma_base.restype    = None
        lib.litenpu_hal_sw_set_base_reg.argtypes   = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint64]
        lib.litenpu_hal_sw_set_base_reg.restype    = None
        lib.litenpu_hal_sw_get_base_reg.argtypes   = [ctypes.c_uint8, ctypes.c_uint8]
        lib.litenpu_hal_sw_get_base_reg.restype    = ctypes.c_uint64
        _bind_multi_io_symbols(lib)

    def set_caps(self, cfg: HardwareConfig) -> None:
        caps = hw_caps_from_config(cfg)
        self.lib.litenpu_hal_sw_set_caps(ctypes.byref(caps))

    def check_init(self, pkg_bytes: bytes, cfg: HardwareConfig) -> int:
        self.set_caps(cfg)
        hdr     = PackageHeader.unpack(pkg_bytes)
        pkg_buf = AlignedBuffer(len(pkg_bytes), pkg_bytes)
        arn_buf = AlignedBuffer(max(64, hdr.arena_bytes))
        ctx     = CContext()
        return int(self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arn_buf.addr, arn_buf.size))

    def run_tile(self, desc: CTileDesc, cfg: HardwareConfig | None = None) -> tuple[int, int, int]:
        if cfg is not None:
            self.set_caps(cfg)
        cyc = ctypes.c_uint32(0)
        stl = ctypes.c_uint32(0)
        rc  = int(self.lib.litenpu_hal_run_tile(0, ctypes.byref(desc), ctypes.byref(cyc), ctypes.byref(stl)))
        return rc, int(cyc.value), int(stl.value)

    def run_package(
        self,
        pkg_bytes: bytes,
        q_in: np.ndarray,
        cfg: HardwareConfig,
        max_k_chunk: int = 0,
        cmd_ring: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute `pkg_bytes` on the native C99 runtime + SW Tile HAL."""
        self.set_caps(cfg)
        self.lib.litenpu_set_cmd_ring_enabled(1 if cmd_ring else 0)
        hdr       = PackageHeader.unpack(pkg_bytes)
        out_np_dt = _np_dtype_from_code(hdr.output_dtype)

        pkg_buf = AlignedBuffer(len(pkg_bytes), pkg_bytes)
        arn_buf = AlignedBuffer(max(64, hdr.arena_bytes))
        in_raw  = np.ascontiguousarray(q_in).tobytes()
        in_buf  = AlignedBuffer(max(64, len(in_raw)), in_raw)
        out_buf = AlignedBuffer(max(64, hdr.output_bytes))

        ctx      = CContext()
        prof_cap = max(16, hdr.num_layers + 4)
        prof_arr = (CLayerProf * prof_cap)()

        rc = int(self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arn_buf.addr, arn_buf.size))
        if rc != LITENPU_OK:
            raise RuntimeError(f"Host C99 litenpu_init failed with rc={rc} on {cfg.features_expr}.")
        self.lib.litenpu_set_layer_prof_buffer(ctypes.byref(ctx), prof_arr, prof_cap)
        if max_k_chunk > 0:
            self.lib.litenpu_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))

        rc = int(self.lib.litenpu_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr))
        if rc != LITENPU_OK:
            raise RuntimeError(f"Host C99 litenpu_run failed with rc={rc} on {cfg.features_expr}.")

        stats = CRunStats()
        self.lib.litenpu_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        out_arr = np.frombuffer(out_buf.read_bytes(hdr.output_bytes, 0), dtype=out_np_dt).copy()

        layer_profs = [
            {
                "total_cycles":    int(prof_arr[i].total_cycles),
                "hw_cycles":       int(prof_arr[i].hw_cycles),
                "hw_stall_cycles": int(prof_arr[i].hw_stall_cycles),
                "im2col_cycles":   int(prof_arr[i].im2col_cycles),
                "compact_cycles":  int(prof_arr[i].compact_cycles),
                "cpu_op_cycles":   int(prof_arr[i].cpu_op_cycles),
                "tile_dispatches": int(prof_arr[i].tile_dispatches),
            }
            for i in range(int(stats.profiled_layers))
        ]
        meta = {
            "hw_layers":        int(stats.hw_layers),
            "cpu_layers":       int(stats.cpu_layers),
            "tile_dispatches":  int(stats.tile_dispatches),
            "cache_sync_count": int(stats.cache_sync_count),
            "hw_cycles":        int(stats.hw_cycles),
            "layer_profs":      layer_profs,
        }
        return out_arr, meta

    def run_multi(
        self,
        pkg_bytes: bytes,
        q_inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
        cfg: HardwareConfig,
        max_k_chunk: int = 0,
        cmd_ring: bool = True,
    ) -> dict[str, np.ndarray]:
        """Execute multi-input / multi-output `pkg_bytes` via `litenpu_run_multi` and return named outputs."""
        if not hasattr(self.lib, "litenpu_run_multi"):
            raise RuntimeError(
                "litenpu_run_multi is not exported by the compiled C99 runtime library "
                "(requires Package A software/ multi-IO runtime support)."
            )
        self.set_caps(cfg)
        self.lib.litenpu_set_cmd_ring_enabled(1 if cmd_ring else 0)
        hdr = PackageHeader.unpack(pkg_bytes)

        pkg_buf = AlignedBuffer(len(pkg_bytes), pkg_bytes)
        arn_buf = AlignedBuffer(max(64, hdr.arena_bytes))
        ctx     = CContext()

        rc = int(self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arn_buf.addr, arn_buf.size))
        if rc != LITENPU_OK:
            raise RuntimeError(f"Host C99 litenpu_init failed with rc={rc} on {cfg.features_expr}.")
        if max_k_chunk > 0:
            self.lib.litenpu_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))

        n_in  = int(self.lib.litenpu_get_num_inputs(ctypes.byref(ctx)))
        n_out = int(self.lib.litenpu_get_num_outputs(ctypes.byref(ctx)))

        in_bindings: list[CPackageIOBinding] = []
        for idx in range(n_in):
            ib = CPackageIOBinding()
            rc = int(self.lib.litenpu_get_input_binding(ctypes.byref(ctx), idx, ctypes.byref(ib)))
            if rc != LITENPU_OK:
                raise RuntimeError(f"litenpu_get_input_binding({idx}) failed with rc={rc}.")
            in_bindings.append(ib)

        out_bindings: list[CPackageIOBinding] = []
        for idx in range(n_out):
            ob = CPackageIOBinding()
            rc = int(self.lib.litenpu_get_output_binding(ctypes.byref(ctx), idx, ctypes.byref(ob)))
            if rc != LITENPU_OK:
                raise RuntimeError(f"litenpu_get_output_binding({idx}) failed with rc={rc}.")
            out_bindings.append(ob)

        in_spec  = [
            (bytes(ib.name).split(b"\x00", 1)[0].decode("utf-8", errors="replace"), int(ib.byte_size))
            for ib in in_bindings
        ]
        in_blobs = _resolve_multi_input_blobs(in_spec, q_inputs)
        in_bufs  = [AlignedBuffer(max(64, len(blob)), blob) for blob in in_blobs]
        out_bufs = [AlignedBuffer(max(64, int(ob.byte_size))) for ob in out_bindings]
        in_ptrs  = (ctypes.c_void_p * n_in)(*[b.addr for b in in_bufs])
        out_ptrs = (ctypes.c_void_p * n_out)(*[b.addr for b in out_bufs])

        rc = int(self.lib.litenpu_run_multi(ctypes.byref(ctx), n_in, in_ptrs, n_out, out_ptrs))
        if rc != LITENPU_OK:
            raise RuntimeError(f"Host C99 litenpu_run_multi failed with rc={rc} on {cfg.features_expr}.")

        raw_outs = [out_buf.read_bytes(int(ob.byte_size), 0) for ob, out_buf in zip(out_bindings, out_bufs)]
        return _decode_multi_io_outputs(pkg_bytes, out_bindings, raw_outs)


# Shared C `litenpu_hal_litex.c` Live CSR Bridge (Used by BOTH Migen & Vivado `xsim`) --------------

class _RTLBridgeLibrary:
    """Compiles `litenpu_runtime.c + litenpu_hal_litex.c` bridged via CSR callbacks to Migen/`xsim`."""

    MAX_QUEUED_JOBS = 8192
    _CACHE: dict[Path, ctypes.CDLL] = {}

    def __init__(self, work_dir: Path | str):
        wdir      = Path(work_dir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
        bridge_so = wdir / "liblitenpu_harness_rtl_bridge_v11.so"
        if bridge_so not in self._CACHE or not bridge_so.is_file():
            bridge_c = wdir / "harness_rtl_bridge_v8.c"
            bridge_c.write_text(f"""
#include <stddef.h>
#include <stdint.h>
#include "litenpu_hal.h"

#define RTL_BRIDGE_MAX_JOBS {self.MAX_QUEUED_JOBS}u

typedef void (*litenpu_rtl_flush_fn)(void);
typedef void (*litenpu_rtl_cmdq_fn)(
    uint32_t  base_off,
    uint32_t  count,
    uint32_t *status_out,
    uint32_t *completed_out,
    uint32_t *err_idx_out,
    uint32_t *cycles_out,
    uint32_t *stalls_out);

static uint32_t             g_csr[48];
static uint32_t             g_cmdq_meta_mask = 0u;
static uint32_t             g_cmdq_base_lo   = 0u;
static uint32_t             g_cmdq_base_hi   = 0u;
static uint32_t             g_cmdq_order     = 16u;
static uint32_t             g_cmdq_wptr      = 0u;
static uint32_t             g_cmdq_rptr      = 0u;
static uint32_t             g_cmdq_seq       = 0u;
static uint32_t             g_irq_status     = 0u;
static uint32_t             g_irq_enable     = 0u;
static uintptr_t            g_dram_base      = 0u;
static uint32_t             g_jobs[RTL_BRIDGE_MAX_JOBS * 16u];
static uint32_t             g_job_cnt        = 0u;
static litenpu_rtl_flush_fn g_flush_cb       = NULL;
static litenpu_rtl_cmdq_fn  g_cmdq_cb        = NULL;

#define CSR_LITENPU_CAPS0_ADDR       1
#define CSR_LITENPU_CMDQ_STATUS_ADDR 1
#define LITENPU_DMA_BASE_OFFSET      (g_dram_base)

static inline uint32_t litenpu_caps0_read(void)             {{ return g_csr[0]; }}
static inline uint32_t litenpu_caps1_read(void)             {{ return g_csr[1]; }}
static inline uint32_t litenpu_dtype_mask_read(void)        {{ return g_csr[2]; }}
static inline uint32_t litenpu_status_read(void)            {{ return g_csr[4]; }}
static inline uint32_t litenpu_perf_cycles_read(void)       {{ return g_csr[14]; }}
static inline uint32_t litenpu_perf_stall_cycles_read(void) {{ return g_csr[15]; }}
static inline uint32_t litenpu_feature_mask_read(void)      {{ return g_csr[16]; }}
static inline uint32_t litenpu_irq_status_read(void)        {{ return g_irq_status; }}
static inline void     litenpu_irq_status_write(uint32_t v) {{ g_irq_status &= ~v; }}
static inline uint32_t litenpu_irq_enable_read(void)        {{ return g_irq_enable; }}
static inline void     litenpu_irq_enable_write(uint32_t v) {{ g_irq_enable = v; }}
static inline uint32_t litenpu_topology_info_read(void)     {{ return g_csr[30]; }}
static inline uint32_t litenpu_vram_bytes_lo_read(void)     {{ return 0u; }}
static inline uint32_t litenpu_vram_bytes_hi_read(void)     {{ return 0u; }}

static inline uint32_t litenpu_cmdq_status_read(void)        {{ return g_csr[24]; }}
static inline uint32_t litenpu_cmdq_ring_base_lo_read(void)  {{ return g_cmdq_base_lo; }}
static inline uint32_t litenpu_cmdq_ring_base_hi_read(void)  {{ return g_cmdq_base_hi; }}
static inline uint32_t litenpu_cmdq_ring_order_read(void)    {{ return g_cmdq_order; }}
static inline uint32_t litenpu_cmdq_wptr_read(void)          {{ return g_cmdq_wptr; }}
static inline uint32_t litenpu_cmdq_rptr_read(void)          {{ return g_cmdq_rptr; }}
static inline uint32_t litenpu_cmdq_completed_seq_read(void) {{ return g_cmdq_seq; }}
static inline uint32_t litenpu_cmdq_err_idx_read(void)       {{ return g_csr[28]; }}

static inline void litenpu_flags_write(uint32_t v)          {{ g_csr[5]  = v; }}
static inline void litenpu_in_base_write(uint32_t v)        {{ g_csr[6]  = v; }}
static inline void litenpu_weight_base_write(uint32_t v)    {{ g_csr[7]  = v; }}
static inline void litenpu_epi_base_write(uint32_t v)       {{ g_csr[8]  = v; }}
static inline void litenpu_out_base_write(uint32_t v)       {{ g_csr[9]  = v; }}
static inline void litenpu_in_row_stride_write(uint32_t v)  {{ g_csr[10] = v; }}
static inline void litenpu_out_row_stride_write(uint32_t v) {{ g_csr[11] = v; }}
static inline void litenpu_k_len_write(uint32_t v)          {{ g_csr[12] = v; }}
static inline void litenpu_quant_cfg_write(uint32_t v)      {{ g_csr[13] = v; }}
static inline void litenpu_in2_base_write(uint32_t v)       {{ g_csr[17] = v; }}
static inline void litenpu_in2_stride_write(uint32_t v)     {{ g_csr[18] = v; }}
static inline void litenpu_spatial_cfg_write(uint32_t v)    {{ g_csr[19] = v; }}
static inline void litenpu_window_cfg_write(uint32_t v)     {{ g_csr[20] = v; }}
static inline void litenpu_pad_zp_cfg_write(uint32_t v)     {{ g_csr[21] = v; }}
static inline void litenpu_tile_coord_write(uint32_t v)     {{ g_csr[22] = v; }}
static inline void litenpu_addr_space_cfg_write(uint32_t v) {{ g_csr[29] = v; }}

static inline void litenpu_cmdq_ring_base_lo_write(uint32_t v) {{ g_cmdq_base_lo = v; }}
static inline void litenpu_cmdq_ring_base_hi_write(uint32_t v) {{ g_cmdq_base_hi = v; }}
static inline void litenpu_cmdq_ring_order_write(uint32_t v)   {{ g_cmdq_order   = v; }}

static inline void litenpu_cmdq_ctrl_write(uint32_t v)
{{
    g_csr[23] = v;
    if ((v & LITENPU_CMDQ_CTRL_ABORT) != 0u) {{
        g_cmdq_wptr = 0u;
        g_cmdq_rptr = 0u;
        g_cmdq_seq  = 0u;
        g_csr[28]   = 0u;
        g_csr[24]   = g_cmdq_meta_mask | LITENPU_CMDQ_STATUS_IDLE;
    }}
}}

static inline void litenpu_cmdq_wptr_write(uint32_t v)
{{
    g_cmdq_wptr = v;
    if (v != g_cmdq_rptr && g_cmdq_cb != NULL) {{
        uint32_t order = g_cmdq_order & 0x1Fu;
        if (order > 30u) {{
            order = 30u;
        }}
        uint32_t ring_slots = 1u << order;
        uint32_t ring_mask  = ring_slots - 1u;
        uint32_t tot_cyc    = 0u;
        uint32_t tot_stl    = 0u;
        uint32_t last_st    = LITENPU_CMDQ_STATUS_IDLE;

        while (g_cmdq_rptr != v) {{
            uint32_t start_slot = g_cmdq_rptr & ring_mask;
            uint32_t rem        = v - g_cmdq_rptr;
            uint32_t tail       = ring_slots - start_slot;
            uint32_t chunk      = (rem > tail) ? tail : rem;
            uint32_t fetch_off  = g_cmdq_base_lo + (start_slot * 64u);
            uint32_t st_w = 0u, comp = 0u, rel_eidx = 0u, cyc_p = 0u, stl_p = 0u;

            g_cmdq_cb(
                fetch_off, chunk,
                &st_w, &comp, &rel_eidx, &cyc_p, &stl_p
            );
            tot_cyc += cyc_p;
            tot_stl += stl_p;
            last_st  = st_w;

            const litenpu_hw_tile_desc_t *ring_p =
                (const litenpu_hw_tile_desc_t *)(g_dram_base + (uintptr_t)fetch_off);
            uint32_t comp_clamped = (comp > chunk) ? chunk : comp;
            for (uint32_t i = 0u; i < comp_clamped; ++i) {{
                if ((ring_p[i].addr_space_cfg & LITENPU_W15_IRQ_FENCE) != 0u) {{
                    g_cmdq_seq   += 1u;
                    g_irq_status |= LITENPU_IRQ_FENCE_DONE;
                }}
            }}
            uint32_t prev_rptr = g_cmdq_rptr;
            g_cmdq_rptr += comp;
            if ((st_w & LITENPU_CMDQ_STATUS_ERR) != 0u) {{
                g_csr[28]     = prev_rptr + rel_eidx;
                g_irq_status |= LITENPU_IRQ_ERR_HALT;
                break;
            }}
            if (comp < chunk) {{
                break;
            }}
        }}
        g_csr[14] = tot_cyc;
        g_csr[15] = tot_stl;
        g_csr[24] = g_cmdq_meta_mask | (last_st & 0xFFu);
        if ((last_st & LITENPU_CMDQ_STATUS_ERR) == 0u) {{
            g_csr[24] |= LITENPU_CMDQ_STATUS_IDLE;
        }}
    }}
}}

static inline void litenpu_ctrl_write(uint32_t v)
{{
    g_csr[3] = v;
    if ((v & LITENPU_CTRL_START) != 0u) {{
        if (g_job_cnt >= RTL_BRIDGE_MAX_JOBS && g_flush_cb != NULL) {{
            g_flush_cb();
        }}
        if (g_job_cnt < RTL_BRIDGE_MAX_JOBS) {{
            uint32_t *d = &g_jobs[g_job_cnt * 16u];
            d[0]  = g_csr[5];
            d[1]  = g_csr[6];
            d[2]  = g_csr[7];
            d[3]  = g_csr[8];
            d[4]  = g_csr[9];
            d[5]  = g_csr[10];
            d[6]  = g_csr[11];
            d[7]  = g_csr[12];
            d[8]  = (g_job_cnt == 0u) ? (g_csr[13] & ~LITENPU_QUANT_REUSE_LUT) : g_csr[13];
            d[9]  = g_csr[17];
            d[10] = g_csr[18];
            d[11] = g_csr[19];
            d[12] = g_csr[20];
            d[13] = g_csr[21];
            d[14] = g_csr[22];
            d[15] = g_csr[29];
            g_job_cnt += 1u;
            g_csr[4]  = LITENPU_STATUS_DONE;
            g_csr[14] = 1u;
            g_csr[15] = 0u;
        }}
    }}
}}

#define litenpu_hal_sync_for_cpu    litenpu_hal_sync_for_cpu_inner
#define litenpu_hal_sync_for_device litenpu_hal_sync_for_device_inner
void litenpu_hal_sync_for_cpu_inner(const void *addr, uint32_t bytes);
void litenpu_hal_sync_for_device_inner(const void *addr, uint32_t bytes);
#include "litenpu_hal_litex.c"
#undef litenpu_hal_sync_for_cpu
#undef litenpu_hal_sync_for_device

void litenpu_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{{
    litenpu_hal_sync_for_cpu_inner(addr, bytes);
    if (g_job_cnt > 0u && g_flush_cb != NULL) {{
        g_flush_cb();
    }}
}}

void litenpu_hal_sync_for_device(const void *addr, uint32_t bytes)
{{
    litenpu_hal_sync_for_device_inner(addr, bytes);
}}

#include "litenpu_runtime.h"
int __real_litenpu_im2col_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    uint32_t                    src_c_stride,
    uint32_t                    group_idx,
    uint32_t                    num_groups,
    int8_t                     *dst);

int __wrap_litenpu_im2col_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    uint32_t                    src_c_stride,
    uint32_t                    group_idx,
    uint32_t                    num_groups,
    int8_t                     *dst)
{{
    if (g_job_cnt > 0u && g_flush_cb != NULL) {{
        g_flush_cb();
    }}
    return __real_litenpu_im2col_nhwc_ex(layer, src, src_c_stride, group_idx, num_groups, dst);
}}

int __real_litenpu_pad_2d_ex(
    uint32_t m_rows, uint32_t k_cols, uint32_t src_row_stride,
    uint32_t m_padded, uint32_t k_padded, uint8_t pad_byte,
    const int8_t *src, int8_t *dst);

int __wrap_litenpu_pad_2d_ex(
    uint32_t m_rows, uint32_t k_cols, uint32_t src_row_stride,
    uint32_t m_padded, uint32_t k_padded, uint8_t pad_byte,
    const int8_t *src, int8_t *dst)
{{
    if (g_job_cnt > 0u && g_flush_cb != NULL) {{
        g_flush_cb();
    }}
    return __real_litenpu_pad_2d_ex(m_rows, k_cols, src_row_stride, m_padded, k_padded, pad_byte, src, dst);
}}

void rtl_bridge_configure(
    uintptr_t dram_base,
    uint32_t caps0,
    uint32_t caps1,
    uint32_t dtype_mask,
    uint32_t feature_mask,
    uint32_t cmdq_depth,
    uint32_t onchip_kb,
    uint32_t topology_info,
    litenpu_rtl_flush_fn cb,
    litenpu_rtl_cmdq_fn  cmdq_cb)
{{
    g_dram_base      = dram_base;
    g_csr[0]         = caps0;
    g_csr[1]         = caps1;
    g_csr[2]         = dtype_mask;
    g_csr[4]         = LITENPU_STATUS_DONE;
    g_csr[16]        = feature_mask;
    g_cmdq_meta_mask = ((onchip_kb & 0xFFFFu) << LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT) |
                       ((cmdq_depth & 0xFFu)  << LITENPU_CMDQ_STATUS_DEPTH_SHIFT);
    g_csr[24]        = g_cmdq_meta_mask | LITENPU_CMDQ_STATUS_IDLE;
    g_csr[28]        = 0u;
    g_csr[30]        = topology_info;
    g_cmdq_base_lo   = 0u;
    g_cmdq_base_hi   = 0u;
    g_cmdq_order     = 16u;
    g_cmdq_wptr      = 0u;
    g_cmdq_rptr      = 0u;
    g_cmdq_seq       = 0u;
    g_irq_status     = 0u;
    g_irq_enable     = 0u;
    g_job_cnt        = 0u;
    g_flush_cb       = cb;
    g_cmdq_cb        = cmdq_cb;
    g_cached_cmdq_depth = -1;
}}

uint32_t rtl_bridge_pop_jobs(uint32_t *out_words)
{{
    uint32_t n = g_job_cnt;
    if (out_words != NULL && n > 0u) {{
        for (uint32_t i = 0u; i < n * 16u; ++i) {{
            out_words[i] = g_jobs[i];
        }}
    }}
    g_job_cnt = 0u;
    return n;
}}
""", encoding="utf-8")

            c_files = [
                str(bridge_c),
                *[str(p) for p in get_host_sources() if not str(p).endswith("litenpu_hal_sw.c")],
            ]
            gcc_bin = os.environ.get("CC") or shutil.which("gcc") or "gcc"
            subprocess.run(
                [
                    gcc_bin, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC",
                    "-Wl,--wrap=litenpu_im2col_nhwc_ex",
                    "-Wl,--wrap=litenpu_pad_2d_ex",
                    f"-I{get_include_dir()}", f"-I{get_src_dir()}",
                    *c_files, "-o", str(bridge_so),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(bridge_so))
            lib.litenpu_init.argtypes = [
                ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ]
            lib.litenpu_init.restype = ctypes.c_int
            lib.litenpu_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
            lib.litenpu_run.restype  = ctypes.c_int
            lib.litenpu_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
            lib.litenpu_set_max_k_chunk.restype  = None
            lib.litenpu_set_cmd_ring_enabled.argtypes = [ctypes.c_int]
            lib.litenpu_set_cmd_ring_enabled.restype  = None
            lib.litenpu_set_cmd_ring_buffer.argtypes  = [ctypes.c_void_p, ctypes.c_uint32]
            lib.litenpu_set_cmd_ring_buffer.restype   = ctypes.c_int
            lib.rtl_bridge_configure.argtypes = [
                ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.rtl_bridge_configure.restype = None
            lib.rtl_bridge_pop_jobs.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
            lib.rtl_bridge_pop_jobs.restype  = ctypes.c_uint32
            _bind_multi_io_symbols(lib)
            self._CACHE[bridge_so] = lib
        self.lib = self._CACHE[bridge_so]

    def _run_bridged_dram(
        self,
        *,
        pkg_bytes: bytes,
        hdr: PackageHeader,
        dram: AlignedBuffer,
        pkg_off: int,
        arena_off: int,
        ring_off: int,
        ring_cap: int,
        cfg: HardwareConfig,
        batch_executor,
        cmdq_executor,
        cmd_ring: bool,
        max_k_chunk: int,
        run_fn,
    ) -> dict[str, Any]:
        tot_bytes    = dram.size
        words_buf    = (ctypes.c_uint32 * (self.MAX_QUEUED_JOBS * 16))()
        tot_tiles    = 0
        tot_cycles   = 0
        tot_stalls   = 0
        flush_calls  = 0
        cb_error: list[BaseException] = []
        use_ring     = bool(cmd_ring and cmdq_executor is not None)
        err_st_word  = ((int(cfg.cmdq_fifo_depth) & 0xFF) << 8) | (1 << 1) | (1 << 2) | (1 << 4)

        @ctypes.CFUNCTYPE(None)
        def _flush_cb():
            nonlocal tot_tiles, tot_cycles, tot_stalls, flush_calls
            if cb_error:
                return
            try:
                n_jobs = int(self.lib.rtl_bridge_pop_jobs(words_buf))
                if n_jobs == 0:
                    return
                flush_calls += 1
                tot_tiles   += n_jobs
                jobs = [
                    tuple(int(words_buf[j * 16 + k]) for k in range(16))
                    for j in range(n_jobs)
                ]
                cur_img = dram.read_bytes(tot_bytes, 0)
                new_img, cyc, stl = batch_executor(cur_img, jobs, flush_calls)
                tot_cycles += int(cyc)
                tot_stalls += int(stl)
                ctypes.memmove(dram.addr, bytes(new_img[:tot_bytes]), tot_bytes)
            except BaseException as exc:
                cb_error.append(exc)

        @ctypes.CFUNCTYPE(
            None,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        )
        def _cmdq_cb(base_off, count, st_p, comp_p, eidx_p, cyc_p, stl_p):
            nonlocal tot_tiles, tot_cycles, tot_stalls, flush_calls
            if cb_error:
                st_p[0] = err_st_word
                return
            try:
                flush_calls += 1
                cur_img = dram.read_bytes(tot_bytes, 0)
                res = cmdq_executor(cur_img, int(base_off), int(count), flush_calls)
                new_img, cyc, stl, st_word, comp, eidx = res
                tot_tiles   += int(comp)
                tot_cycles  += int(cyc)
                tot_stalls  += int(stl)
                st_p[0]      = int(st_word)
                comp_p[0]    = int(comp)
                eidx_p[0]    = int(eidx)
                cyc_p[0]     = int(cyc) & 0xFFFFFFFF
                stl_p[0]     = int(stl) & 0xFFFFFFFF
                ctypes.memmove(dram.addr, bytes(new_img[:tot_bytes]), tot_bytes)
            except BaseException as exc:
                cb_error.append(exc)
                st_p[0] = err_st_word

        self.lib.rtl_bridge_configure(
            dram.addr,
            cfg.hw_caps_word0,
            cfg.hw_caps_word1,
            cfg.dtype_mask,
            cfg.feature_mask,
            int(cfg.cmdq_fifo_depth) if use_ring else 0,
            cfg.onchip_arena_kb,
            cfg.topology_info_word,
            ctypes.cast(_flush_cb, ctypes.c_void_p),
            ctypes.cast(_cmdq_cb, ctypes.c_void_p) if use_ring else None,
        )
        self.lib.litenpu_set_cmd_ring_enabled(1 if use_ring else 0)
        self.lib.litenpu_set_cmd_ring_buffer(dram.addr + ring_off, ring_cap)
        try:
            ctx = CContext()
            rc  = int(
                self.lib.litenpu_init(
                    ctypes.byref(ctx), dram.addr + pkg_off, len(pkg_bytes),
                    dram.addr + arena_off, hdr.arena_bytes,
                )
            )
            if rc != LITENPU_OK:
                raise RuntimeError(f"RTL-bridged litenpu_init failed with rc={rc} on {cfg.features_expr}.")
            if max_k_chunk > 0:
                self.lib.litenpu_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))
            run_fn(ctx, cb_error)
            if cb_error:
                raise cb_error[0]
            _flush_cb()
            if cb_error:
                raise cb_error[0]
        finally:
            self.lib.litenpu_set_cmd_ring_buffer(None, 0)
            self.lib.litenpu_set_cmd_ring_enabled(1)
            self.lib.rtl_bridge_configure(0, 0, 0, 0, 0, 0, 0, 0, None, None)

        return {
            "dispatched_tiles": tot_tiles,
            "rtl_cycles":       tot_cycles,
            "rtl_stalls":       tot_stalls,
            "flush_batches":    flush_calls,
            "cmd_ring":         use_ring,
        }

    def execute_with_executor(
        self,
        pkg_bytes: bytes,
        q_in: np.ndarray,
        cfg: HardwareConfig,
        batch_executor,
        max_k_chunk: int = 0,
        cmdq_executor = None,
        cmd_ring: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run `litenpu_run` while executing hardware `CommandRing` batches (or legacy tile jobs)."""
        hdr       = PackageHeader.unpack(pkg_bytes)
        out_np_dt = _np_dtype_from_code(hdr.output_dtype)
        ring_cap  = 2048
        pkg_off   = 0
        arena_off = align_up(len(pkg_bytes) + 256, 256)
        in_off    = align_up(arena_off + hdr.arena_bytes + 256, 64)
        out_off   = align_up(in_off + align_up(q_in.nbytes, 64) + 64, 64)
        ring_off  = align_up(out_off + align_up(hdr.output_bytes, 64) + 64, 64)
        tot_bytes = align_up(ring_off + ring_cap * 64 + 64, 64)

        dram   = AlignedBuffer(tot_bytes)
        in_raw = np.ascontiguousarray(q_in).tobytes()
        ctypes.memmove(dram.addr + pkg_off, pkg_bytes, len(pkg_bytes))
        ctypes.memmove(dram.addr + in_off,  in_raw,    len(in_raw))

        def _run_single(ctx: CContext, cb_error: list[BaseException]) -> None:
            rc = int(self.lib.litenpu_run(ctypes.byref(ctx), dram.addr + in_off, dram.addr + out_off))
            if cb_error:
                raise cb_error[0]
            if rc != LITENPU_OK:
                raise RuntimeError(f"RTL-bridged litenpu_run failed with rc={rc} on {cfg.features_expr}.")

        meta = self._run_bridged_dram(
            pkg_bytes      = pkg_bytes,
            hdr            = hdr,
            dram           = dram,
            pkg_off        = pkg_off,
            arena_off      = arena_off,
            ring_off       = ring_off,
            ring_cap       = ring_cap,
            cfg            = cfg,
            batch_executor = batch_executor,
            cmdq_executor  = cmdq_executor,
            cmd_ring       = cmd_ring,
            max_k_chunk    = max_k_chunk,
            run_fn         = _run_single,
        )
        out_raw = dram.read_bytes(hdr.output_bytes, out_off)
        out_arr = np.frombuffer(out_raw, dtype=out_np_dt).copy()
        return out_arr, meta

    def execute_multi_with_executor(
        self,
        pkg_bytes: bytes,
        q_inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
        cfg: HardwareConfig,
        batch_executor,
        max_k_chunk: int = 0,
        cmdq_executor = None,
        cmd_ring: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Run `litenpu_run_multi` while executing hardware `CommandRing` / legacy tile batches."""
        if not hasattr(self.lib, "litenpu_run_multi"):
            raise RuntimeError("litenpu_run_multi is not exported by the compiled RTL bridge library.")
        hdr         = PackageHeader.unpack(pkg_bytes)
        io_bindings = unpack_package_io_bindings(pkg_bytes, hdr)
        if io_bindings:
            in_spec  = [(b.name, int(b.byte_size)) for b in io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
            out_spec = [int(b.byte_size) for b in io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        else:
            in_spec  = [("input", int(hdr.input_bytes))]
            out_spec = [int(hdr.output_bytes)]

        in_blobs = _resolve_multi_input_blobs(in_spec, q_inputs)

        ring_cap  = 2048
        pkg_off   = 0
        arena_off = align_up(len(pkg_bytes) + 256, 256)
        cur       = align_up(arena_off + hdr.arena_bytes + 256, 64)
        in_offs: list[int] = []
        for blob in in_blobs:
            in_offs.append(cur)
            cur = align_up(cur + max(64, len(blob)) + 64, 64)
        out_offs: list[int] = []
        for out_b in out_spec:
            out_offs.append(cur)
            cur = align_up(cur + max(64, out_b) + 64, 64)
        ring_off  = cur
        tot_bytes = align_up(ring_off + ring_cap * 64 + 64, 64)

        dram = AlignedBuffer(tot_bytes)
        ctypes.memmove(dram.addr + pkg_off, pkg_bytes, len(pkg_bytes))
        for off, blob in zip(in_offs, in_blobs):
            ctypes.memmove(dram.addr + off, blob, len(blob))

        out_bindings: list[CPackageIOBinding] = []

        def _run_multi(ctx: CContext, cb_error: list[BaseException]) -> None:
            n_in  = int(self.lib.litenpu_get_num_inputs(ctypes.byref(ctx)))
            n_out = int(self.lib.litenpu_get_num_outputs(ctypes.byref(ctx)))
            if n_in != len(in_offs) or n_out != len(out_offs):
                raise RuntimeError(
                    f"Multi-IO binding count mismatch: C reported ({n_in}, {n_out}) vs expected ({len(in_offs)}, {len(out_offs)})."
                )
            for idx in range(n_out):
                ob = CPackageIOBinding()
                rc_b = int(self.lib.litenpu_get_output_binding(ctypes.byref(ctx), idx, ctypes.byref(ob)))
                if rc_b != LITENPU_OK:
                    raise RuntimeError(f"litenpu_get_output_binding({idx}) failed with rc={rc_b}.")
                out_bindings.append(ob)
            in_ptrs  = (ctypes.c_void_p * n_in)(*[dram.addr + o for o in in_offs])
            out_ptrs = (ctypes.c_void_p * n_out)(*[dram.addr + o for o in out_offs])
            rc = int(self.lib.litenpu_run_multi(ctypes.byref(ctx), n_in, in_ptrs, n_out, out_ptrs))
            if cb_error:
                raise cb_error[0]
            if rc != LITENPU_OK:
                raise RuntimeError(f"RTL-bridged litenpu_run_multi failed with rc={rc} on {cfg.features_expr}.")

        meta = self._run_bridged_dram(
            pkg_bytes      = pkg_bytes,
            hdr            = hdr,
            dram           = dram,
            pkg_off        = pkg_off,
            arena_off      = arena_off,
            ring_off       = ring_off,
            ring_cap       = ring_cap,
            cfg            = cfg,
            batch_executor = batch_executor,
            cmdq_executor  = cmdq_executor,
            cmd_ring       = cmd_ring,
            max_k_chunk    = max_k_chunk,
            run_fn         = _run_multi,
        )
        raw_outs = [dram.read_bytes(int(ob.byte_size), off) for ob, off in zip(out_bindings, out_offs)]
        return _decode_multi_io_outputs(pkg_bytes, out_bindings, raw_outs), meta


# Tier 4A: Migen Cycle-Accurate RTL Simulation Backend ---------------------------------------------

class MigenRTLRunner:
    """End-to-end Migen RTL simulator pairing `EngineDMAHarness` + `make_axi_stream_protocol_monitor`."""

    def __init__(self, work_dir: Path | str, stall_prob: float = 0.15):
        self.bridge     = _RTLBridgeLibrary(work_dir)
        self.stall_prob = stall_prob

    def run_jobs_direct(
        self,
        cfg: HardwareConfig,
        mem_init: bytes | bytearray,
        jobs: list[tuple[int, ...]],
        seed: int = 0x2026,
        stall_prob: float | None = None,
    ) -> tuple[bytearray, int, int]:
        """Run a list of 15-word hardware tile jobs on Migen `EngineDMAHarness` without `soft_reset` between jobs."""
        dut       = EngineDMAHarness(cfg, addr_width=20, fifo_depth=32, expose_port_ios=False)
        dma_bytes = cfg.dma_bus_width // 8
        mem_bytes = bytearray(align_up(max(64, len(mem_init)), max(64, dma_bytes)))
        mem_bytes[: len(mem_init)] = mem_init

        sp        = self.stall_prob if stall_prob is None else stall_prob
        dram_gen  = make_native_dram_sim_model(dut.rd_port, dut.wr_port, mem_bytes, rd_latency=2, stall_prob=sp, seed=seed)
        mon_gen   = make_axi_stream_protocol_monitor(dut.engine)
        totals    = [0, 0]

        def tb():
            if (yield dut.sts_feat_mask) != int(cfg.feature_mask):
                raise AssertionError(f"Migen feature_mask mismatch: got={(yield dut.sts_feat_mask)} exp={cfg.feature_mask}")
            for idx, jb in enumerate(jobs):
                yield dut.cfg_flags.eq(jb[0])
                yield dut.cfg_in_base.eq(jb[1])
                yield dut.cfg_w_base.eq(jb[2])
                yield dut.cfg_epi_base.eq(jb[3])
                yield dut.cfg_out_base.eq(jb[4])
                yield dut.cfg_in_stride.eq(jb[5])
                yield dut.cfg_out_stride.eq(jb[6])
                yield dut.cfg_k_len.eq(jb[7])
                yield dut.cfg_quant.eq(jb[8])
                yield dut.cfg_in2_base.eq(jb[9])
                yield dut.cfg_in2_stride.eq(jb[10])
                yield dut.cfg_spatial.eq(jb[11])
                yield dut.cfg_window.eq(jb[12])
                yield dut.cfg_pad_zp.eq(jb[13])
                yield dut.cfg_tile_coord.eq(jb[14])
                yield dut.cfg_addr_space.eq(jb[15] if len(jb) > 15 else 0)
                yield
                yield dut.cmd_start.eq(1)
                yield
                yield dut.cmd_start.eq(0)
                yield

                timeout = 0
                while not ((yield dut.sts_done) and not (yield dut.sts_busy)):
                    yield
                    timeout += 1
                    if timeout > 500_000:
                        raise TimeoutError(f"Migen job {idx} timed out (flags=0x{jb[0]:08x})!")

                if (yield dut.sts_dma_err) or (yield dut.sts_cfg_err):
                    raise AssertionError(
                        f"Migen job {idx} error: dma_err={(yield dut.sts_dma_err)} cfg_err={(yield dut.sts_cfg_err)} flags=0x{jb[0]:08x}"
                    )
                totals[0] += int((yield dut.sts_cycles))
                totals[1] += int((yield dut.sts_stalls))

        run_simulation(dut, [tb(), dram_gen, mon_gen])
        return mem_bytes, totals[0], totals[1]

    def run_cmdq_batch(
        self,
        cfg: HardwareConfig,
        mem_init: bytes | bytearray,
        cmdq_base: int,
        cmdq_count: int,
        seed: int = 0x2026,
        stall_prob: float | None = None,
        allow_error: bool = False,
        cmdq_depth: int = 32,
    ) -> tuple[bytearray, int, int, int, int, int]:
        """Run a hardware `CommandRing` batch (`cmdq_base`, `cmdq_count`) on Migen `EngineDMAHarness`."""
        dut       = EngineDMAHarness(cfg, addr_width=20, fifo_depth=32, expose_port_ios=False, cmdq_depth=cmdq_depth)
        dma_bytes = cfg.dma_bus_width // 8
        mem_bytes = bytearray(align_up(max(64, len(mem_init)), max(64, dma_bytes)))
        mem_bytes[: len(mem_init)] = mem_init

        sp       = self.stall_prob if stall_prob is None else stall_prob
        dram_gen = make_native_dram_sim_model(dut.rd_port, dut.wr_port, mem_bytes, rd_latency=2, stall_prob=sp, seed=seed)
        mon_gen  = make_axi_stream_protocol_monitor(dut.engine)
        res_out  = [0, 0, 0, 0, 0]

        def tb():
            if cmdq_count <= 0:
                yield dut.cmdq_base.eq(cmdq_base & 0xFFFFFFFF)
                yield dut.cmdq_ring_order.eq(0)
                yield dut.cmdq_wptr.eq(1)
            else:
                yield dut.cmdq_base.eq(cmdq_base & 0xFFFFFFFF)
                yield dut.cmdq_ring_order.eq(16)
                yield dut.cmdq_wptr.eq(cmdq_count & 0xFFFFFFFF)
            yield
            yield

            timeout = 0
            while not ((yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy)):
                yield
                timeout += 1
                if timeout > 2_000_000:
                    raise TimeoutError(f"Migen CommandRing batch timed out (base=0x{cmdq_base:x}, count={cmdq_count})!")

            busy_b  = int((yield dut.sts_cmdq_busy))
            done_b  = int((yield dut.sts_cmdq_done))
            err_b   = int((yield dut.sts_cmdq_err))
            derr_b  = int((yield dut.sts_cmdq_dma_err))
            cerr_b  = int((yield dut.sts_cmdq_cfg_err))
            depth_b = int((yield dut.sts_cmdq_depth))
            comp_v  = int((yield dut.sts_cmdq_completed))
            eidx_v  = int((yield dut.sts_cmdq_err_idx))
            cyc_v   = int((yield dut.sts_cycles))
            stl_v   = int((yield dut.sts_stalls))

            st_word = (
                (busy_b << 0) | (done_b << 1) | (err_b << 2) |
                (derr_b << 3) | (cerr_b << 4) | ((depth_b & 0xFF) << 8)
            )
            if err_b and not allow_error:
                raise AssertionError(
                    f"Migen CommandRing batch error: dma_err={derr_b} cfg_err={cerr_b} "
                    f"completed={comp_v}/{cmdq_count} err_idx={eidx_v}"
                )
            res_out[:] = [cyc_v, stl_v, st_word, comp_v, eidx_v]

        run_simulation(dut, [tb(), dram_gen, mon_gen])
        return mem_bytes, res_out[0], res_out[1], res_out[2], res_out[3], res_out[4]

    def run_package(
        self,
        pkg_bytes: bytes,
        q_in: np.ndarray,
        cfg: HardwareConfig,
        max_k_chunk: int = 0,
        seed: int = 0x2026,
        cmd_ring: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        def _exec(cur_img: bytes, jobs: list[tuple[int, ...]], batch_idx: int):
            return self.run_jobs_direct(cfg, cur_img, jobs, seed=(seed ^ batch_idx))

        def _cmdq_exec(cur_img: bytes, base_off: int, count: int, batch_idx: int):
            return self.run_cmdq_batch(cfg, cur_img, base_off, count, seed=(seed ^ batch_idx))

        return self.bridge.execute_with_executor(
            pkg_bytes, q_in, cfg, _exec, max_k_chunk=max_k_chunk,
            cmdq_executor=_cmdq_exec, cmd_ring=cmd_ring,
        )

    def run_multi(
        self,
        pkg_bytes: bytes,
        q_inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
        cfg: HardwareConfig,
        max_k_chunk: int = 0,
        seed: int = 0x2026,
        cmd_ring: bool = True,
    ) -> dict[str, np.ndarray]:
        def _exec(cur_img: bytes, jobs: list[tuple[int, ...]], batch_idx: int):
            return self.run_jobs_direct(cfg, cur_img, jobs, seed=(seed ^ batch_idx))

        def _cmdq_exec(cur_img: bytes, base_off: int, count: int, batch_idx: int):
            return self.run_cmdq_batch(cfg, cur_img, base_off, count, seed=(seed ^ batch_idx))

        outputs, _ = self.bridge.execute_multi_with_executor(
            pkg_bytes, q_inputs, cfg, _exec, max_k_chunk=max_k_chunk,
            cmdq_executor=_cmdq_exec, cmd_ring=cmd_ring,
        )
        return outputs


# Tier 4B: Vivado `xsim` Snapshot RTL Simulation Backend -------------------------------------------

def is_vivado_xsim_available() -> bool:
    vbin = get_vivado_bin()
    if vbin is None:
        return False
    return (
        (vbin / "xvlog").is_file() and
        (vbin / "xelab").is_file() and
        (vbin / "xsim").is_file()
    )


class XSimSnapshotRunner:
    """Cached Vivado `xvlog` + `xelab` snapshot runner parameterized by `HardwareConfig`."""

    ADDR_WIDTH = 18  # Up to 262,144 words (4 MiB @ 128-bit DMA)
    MAX_WORDS  = 1 << ADDR_WIDTH
    MAX_JOBS   = _RTLBridgeLibrary.MAX_QUEUED_JOBS
    _SNAPSHOT_CACHE: dict[tuple[Path, str], "XSimSnapshotRunner"] = {}

    @classmethod
    def get_or_build(cls, work_dir: Path | str, cfg: HardwareConfig) -> "XSimSnapshotRunner":
        wdir = Path(work_dir).resolve()
        key_str = (
            f"tm{cfg.tile_m}_tn{cfg.tile_n}_tk{cfg.tile_k}_"
            f"sk{cfg.simd_k}_ln{cfg.lanes_n}_dw{cfg.dma_bus_width}_fm{cfg.feature_mask:02x}_"
            f"lb{cfg.sp_linebuf_bytes}_pw{cfg.pw_chunk_bytes}_oc{cfg.onchip_arena_bytes}_"
            f"cq{cfg.cmdq_fifo_depth}_ro{cfg.max_ring_order}_pa{cfg.phys_addr_width}_"
            f"w4{cfg.w4_dsp_lanes}_rs{cfg.small_ram_style}_"
            f"nm{cfg.norm_max_row_bytes}_rz{cfg.resize_max_pixel_bytes}_cr11"
        )
        cache_key = (wdir, key_str)
        if cache_key not in cls._SNAPSHOT_CACHE:
            cls._SNAPSHOT_CACHE[cache_key] = cls(wdir, key_str, cfg)
        return cls._SNAPSHOT_CACHE[cache_key]

    def __init__(self, work_dir: Path, tag: str, cfg: HardwareConfig):
        self.cfg       = cfg
        self.tag       = hashlib.md5(tag.encode("utf-8")).hexdigest()[:10]
        self.sim_dir   = work_dir / f"xsim_{tag}"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.available = is_vivado_xsim_available()
        if not self.available:
            return

        dw        = cfg.dma_bus_width
        db        = dw // 8
        oc_words  = cfg.onchip_arena_bytes // db
        oc_load   = (
            f'        $readmemh("onchip_state.hex", u_dut.onchip_scratchpad_mem, 0, {oc_words - 1});\n'
            if oc_words > 0 else ""
        )
        oc_save   = (
            f'        $writememh("onchip_state.hex", u_dut.onchip_scratchpad_mem, 0, {oc_words - 1});\n'
            if oc_words > 0 else ""
        )
        mod_name  = f"xsim_dut_{self.tag}"
        tb_name   = f"tb_{self.tag}"
        self.snap = f"snap_{self.tag}"

        snap_dir = self.sim_dir / "xsim.dir" / self.snap
        self.env = get_tool_env(include_vivado=True)

        if snap_dir.is_dir():
            return

        dut   = EngineDMAHarness(cfg, addr_width=self.ADDR_WIDTH, fifo_depth=32, expose_port_ios=True)
        v_dut = self.sim_dir / f"{mod_name}.v"
        verilog.convert(dut, ios=dut.ios(), name=mod_name).write(str(v_dut))

        tb_sv = self.sim_dir / f"{tb_name}.sv"
        tb_sv.write_text(f"""`timescale 1ns/1ps
module dram_sim_{self.tag} (
    input  wire            clk, rst,
    input  wire [1:0]      dram_mode,
    input  wire [31:0]     seed_in,
    input  wire            rd_cmd_valid, output wire rd_cmd_ready, input wire [{self.ADDR_WIDTH - 1}:0] rd_cmd_addr,
    output reg             rd_rdata_valid, output reg [{dw - 1}:0] rd_rdata_data,
    input  wire            wr_cmd_valid, output wire wr_cmd_ready, input wire [{self.ADDR_WIDTH - 1}:0] wr_cmd_addr,
    input  wire            wr_wdata_valid, output wire wr_wdata_ready, input wire [{db - 1}:0] wr_wdata_we, input wire [{dw - 1}:0] wr_wdata_data,
    output reg  [31:0]     rd_beat_cnt,
    output reg  [31:0]     rd_burst_cnt,
    output reg  [31:0]     wr_beat_cnt
);
    reg [{dw - 1}:0] mem [0:{self.MAX_WORDS - 1}];
    reg [31:0]       lfsr = 32'hCAFE_2026;
    reg [2:0]        bw_cnt = 3'd0;
    reg [{self.ADDR_WIDTH - 1}:0] prev_rd_addr = 0;
    reg              has_prev_rd = 1'b0;
    reg [{self.ADDR_WIDTH - 1}:0] rd_q [0:63];
    reg [3:0]        rd_l [0:63];
    integer          rh = 0, rt = 0, rc = 0;
    reg [{self.ADDR_WIDTH - 1}:0] wr_q [0:63];
    integer          wh = 0, wt = 0, wc = 0, k;

    wire is_ideal  = (dram_mode == 2'd1);
    wire is_bw_lim = (dram_mode == 2'd2);

    assign rd_cmd_ready   = (!rst) && (rc < 60) && (is_ideal || is_bw_lim || (lfsr[0] | lfsr[2] | lfsr[11]));
    assign wr_cmd_ready   = (!rst) && (wc < 60) && (is_ideal || is_bw_lim || (lfsr[1] | lfsr[4] | lfsr[12]));
    assign wr_wdata_ready = (!rst) && (wc > 0)  && (is_ideal || is_bw_lim || (lfsr[3] | lfsr[5] | lfsr[13]));

    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 0;
            rd_rdata_data  <= 0;
            rd_beat_cnt    <= 0;
            rd_burst_cnt   <= 0;
            wr_beat_cnt    <= 0;
            prev_rd_addr   <= 0;
            has_prev_rd    <= 0;
            bw_cnt         <= 0;
            lfsr           <= (seed_in != 32'd0) ? seed_in : 32'hCAFE_2026;
            rh <= 0; rt <= 0; rc <= 0; wh <= 0; wt <= 0; wc <= 0;
        end else begin
            lfsr <= {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
            bw_cnt <= bw_cnt + 3'd1;
            rd_rdata_valid <= 0;
            for (k = 0; k < rc; k = k + 1)
                if (rd_l[(rh + k) % 64] > 0) rd_l[(rh + k) % 64] <= rd_l[(rh + k) % 64] - 1'b1;
            if (rc > 0 && rd_l[rh] == 0 && (is_ideal || (is_bw_lim ? (bw_cnt == 3'd0) : (lfsr[6] | lfsr[7] | lfsr[14])))) begin
                rd_rdata_valid <= 1'b1;
                rd_rdata_data  <= mem[rd_q[rh]];
                rd_beat_cnt    <= rd_beat_cnt + 32'd1;
                rh <= (rh + 1) % 64;
                rc <= rc - 1 + ((rd_cmd_valid && rd_cmd_ready) ? 1 : 0);
            end else if (rd_cmd_valid && rd_cmd_ready) begin
                rc <= rc + 1;
            end
            if (rd_cmd_valid && rd_cmd_ready) begin
                rd_q[rt] <= rd_cmd_addr;
                rd_l[rt] <= (is_ideal || is_bw_lim) ? 4'd0 : (4'd1 + lfsr[9:8]);
                rt <= (rt + 1) % 64;
                if (!has_prev_rd || (rd_cmd_addr != (prev_rd_addr + 1'b1)))
                    rd_burst_cnt <= rd_burst_cnt + 32'd1;
                prev_rd_addr <= rd_cmd_addr;
                has_prev_rd  <= 1'b1;
            end
            if (wr_cmd_valid && wr_cmd_ready) begin
                wr_q[wt] <= wr_cmd_addr;
                wt <= (wt + 1) % 64;
            end
            if (wr_wdata_valid && wr_wdata_ready) begin
                for (k = 0; k < {db}; k = k + 1)
                    if (wr_wdata_we[k]) mem[wr_q[wh]][k*8 +: 8] <= wr_wdata_data[k*8 +: 8];
                wh <= (wh + 1) % 64;
                wr_beat_cnt <= wr_beat_cnt + 32'd1;
            end
            case ({{wr_cmd_valid && wr_cmd_ready, wr_wdata_valid && wr_wdata_ready}})
                2'b10: wc <= wc + 1;
                2'b01: wc <= wc - 1;
                default: ;
            endcase
        end
    end
endmodule

module {tb_name};
    reg sys_clk = 0, sys_rst = 1;
    always #5 sys_clk = ~sys_clk;

    reg        c_start = 0, c_srst = 0, c_qabort = 0;
    reg [7:0]  c_qorder = 8'd16;
    reg [31:0] c_fl = 0, c_ib = 0, c_wb = 0, c_eb = 0, c_ob = 0, c_is = 0, c_os = 0, c_kl = 0, c_qt = 0;
    reg [31:0] c_i2b = 0, c_i2s = 0, c_sp = 0, c_wn = 0, c_pd = 0, c_tc = 0, c_as = 0;
    reg [31:0] c_qbase = 0, c_qwptr = 0;
    wire       c_busy, c_done, c_derr, c_cerr;
    wire       c_qbusy, c_qidle, c_qdone, c_qerr, c_qderr, c_qcerr;
    wire [7:0] c_qdepth;
    wire [31:0] c_fm, c_cy, c_st, c_qrptr, c_qseq, c_qcomp, c_qeidx;
    wire       rc_v, rc_r, rd_v, wc_v, wc_r, wd_v, wd_r;
    wire [{self.ADDR_WIDTH - 1}:0] rc_a, wc_a;
    wire [{db - 1}:0] wd_we;
    wire [{dw - 1}:0] rd_d, wd_d;

    reg [31:0] sim_cfg [0:5];
    reg [31:0] jobs_flat [0:{self.MAX_JOBS * 16 - 1}];
    reg [31:0] seed_reg = 32'hCAFE_2026;
    reg [1:0]  dram_mode_reg = 2'd0;
    wire [31:0] dram_rd_beats, dram_rd_bursts, dram_wr_beats;

    {mod_name} u_dut (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(c_start), .cmd_soft_reset(c_srst),
        .cmdq_abort(c_qabort), .cmdq_base(c_qbase), .cmdq_ring_order(c_qorder), .cmdq_wptr(c_qwptr),
        .cfg_flags(c_fl), .cfg_in_base(c_ib), .cfg_w_base(c_wb), .cfg_epi_base(c_eb), .cfg_out_base(c_ob),
        .cfg_in_stride(c_is), .cfg_out_stride(c_os), .cfg_k_len(c_kl), .cfg_quant(c_qt),
        .cfg_in2_base(c_i2b), .cfg_in2_stride(c_i2s), .cfg_spatial(c_sp), .cfg_window(c_wn),
        .cfg_pad_zp(c_pd), .cfg_tile_coord(c_tc), .cfg_addr_space(c_as),
        .sts_busy(c_busy), .sts_done(c_done), .sts_dma_err(c_derr), .sts_cfg_err(c_cerr),
        .sts_feat_mask(c_fm), .sts_cycles(c_cy), .sts_stalls(c_st),
        .sts_cmdq_busy(c_qbusy), .sts_cmdq_idle(c_qidle), .sts_cmdq_done(c_qdone), .sts_cmdq_err(c_qerr),
        .sts_cmdq_dma_err(c_qderr), .sts_cmdq_cfg_err(c_qcerr), .sts_cmdq_depth(c_qdepth),
        .sts_cmdq_rptr(c_qrptr), .sts_cmdq_completed_seq(c_qseq),
        .sts_cmdq_completed(c_qcomp), .sts_cmdq_err_idx(c_qeidx),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );

    dram_sim_{self.tag} u_dram (
        .clk(sys_clk), .rst(sys_rst), .dram_mode(dram_mode_reg), .seed_in(seed_reg),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d),
        .rd_beat_cnt(dram_rd_beats), .rd_burst_cnt(dram_rd_bursts), .wr_beat_cnt(dram_wr_beats)
    );

    integer n_jobs, end_word, j, base_i, t, q_base_in, q_cnt_in;
    longint unsigned tot_cy = 0, tot_st = 0;

    initial begin
        $readmemh("sim_cfg.hex", sim_cfg);
        n_jobs        = sim_cfg[0];
        end_word      = sim_cfg[1];
        seed_reg      = sim_cfg[2];
        dram_mode_reg = sim_cfg[3][1:0];
        q_base_in     = sim_cfg[4];
        q_cnt_in      = sim_cfg[5];
        $readmemh("mem_init.hex", u_dram.mem, 0, end_word);
{oc_load}        if (q_cnt_in == 0 && n_jobs > 0)
            $readmemh("jobs_in.hex", jobs_flat, 0, n_jobs * 16 - 1);

        repeat (6) @(posedge sys_clk);
        sys_rst <= 0;
        repeat (2) @(posedge sys_clk);
        if (c_fm !== 32'd{int(cfg.feature_mask)})
            $fatal(1, "Expected feature_mask=0x%x, got 0x%x", 32'd{int(cfg.feature_mask)}, c_fm);

        if (q_cnt_in > 0) begin
            @(posedge sys_clk);
            c_qbase  <= q_base_in;
            c_qorder <= 8'd16;
            c_qwptr  <= q_cnt_in;
            @(posedge sys_clk);
            @(posedge sys_clk);
            t = 0;
            while (!(c_qdone && !c_qbusy) && t < 15000000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!c_qdone || c_qbusy || c_qerr) begin
                $display("XSIM_CMDQ_FAIL done=%b busy=%b err=%b derr=%b cerr=%b comp=%0d eidx=%0d t=%0d",
                         c_qdone, c_qbusy, c_qerr, c_qderr, c_qcerr, c_qcomp, c_qeidx, t);
                $fatal(1);
            end
            tot_cy = c_cy;
            tot_st = c_st;
            n_jobs = c_qcomp;
        end else begin
            for (j = 0; j < n_jobs; j = j + 1) begin
                base_i = j * 16;
                @(posedge sys_clk);
                c_fl  <= jobs_flat[base_i + 0];
                c_ib  <= jobs_flat[base_i + 1];
                c_wb  <= jobs_flat[base_i + 2];
                c_eb  <= jobs_flat[base_i + 3];
                c_ob  <= jobs_flat[base_i + 4];
                c_is  <= jobs_flat[base_i + 5];
                c_os  <= jobs_flat[base_i + 6];
                c_kl  <= jobs_flat[base_i + 7];
                c_qt  <= jobs_flat[base_i + 8];
                c_i2b <= jobs_flat[base_i + 9];
                c_i2s <= jobs_flat[base_i + 10];
                c_sp  <= jobs_flat[base_i + 11];
                c_wn  <= jobs_flat[base_i + 12];
                c_pd  <= jobs_flat[base_i + 13];
                c_tc  <= jobs_flat[base_i + 14];
                c_as  <= jobs_flat[base_i + 15];
                @(posedge sys_clk); c_start <= 1'b1;
                @(posedge sys_clk); c_start <= 1'b0;
                @(posedge sys_clk);
                t = 0;
                while (!(c_done && !c_busy) && t < 3000000) begin
                    @(posedge sys_clk);
                    t = t + 1;
                end
                if (!c_done || c_busy || c_derr || c_cerr) begin
                    $display("XSIM_JOB_FAIL idx=%0d done=%b busy=%b derr=%b cerr=%b t=%0d fl=0x%08x",
                             j, c_done, c_busy, c_derr, c_cerr, t, c_fl);
                    $fatal(1);
                end
                tot_cy = tot_cy + c_cy;
                tot_st = tot_st + c_st;
            end
        end

        $writememh("mem_out.hex", u_dram.mem, 0, end_word);
{oc_save}        $display("XSIM_BATCH_OK jobs=%0d cy=%0d st=%0d rb=%0d rburst=%0d wb=%0d", n_jobs, tot_cy, tot_st, dram_rd_beats, dram_rd_bursts, dram_wr_beats);
        $finish;
    end
endmodule
""", encoding="utf-8")

        vbin = get_vivado_bin()
        if vbin is None:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")

        for cmd in [
            [str(vbin / "xvlog"), "-sv", str(v_dut), str(tb_sv)],
            [str(vbin / "xelab"), tb_name, "-s", self.snap, "-debug", "off"],
        ]:
            proc = subprocess.run(cmd, cwd=str(self.sim_dir), env=self.env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Vivado compile failed ({cmd[0]}):\n{proc.stdout}\n{proc.stderr}")

    def reset_onchip_state(self) -> None:
        if self.cfg.onchip_arena_bytes <= 0:
            return
        db       = self.cfg.dma_bus_width // 8
        oc_words = self.cfg.onchip_arena_bytes // db
        zero_ln  = ("00" * db) + "\n"
        with open(self.sim_dir / "onchip_state.hex", "w", encoding="utf-8") as f:
            f.writelines(zero_ln for _ in range(oc_words))

    def run_jobs(
        self,
        mem_init: bytes | bytearray,
        jobs: list[tuple[int, ...]],
        seed: int = 0x5A3F2026,
        dram_mode: int = 0,
    ) -> tuple[bytearray, int, int]:
        if not self.available:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")
        vbin = get_vivado_bin()
        if vbin is None:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")
        if len(jobs) > self.MAX_JOBS:
            raise ValueError(f"Job count {len(jobs)} exceeds MAX_JOBS={self.MAX_JOBS}.")
        if self.cfg.onchip_arena_bytes > 0 and not (self.sim_dir / "onchip_state.hex").is_file():
            self.reset_onchip_state()

        db          = self.cfg.dma_bus_width // 8
        total_bytes = align_up(max(db, len(mem_init)), db)
        n_words     = total_bytes // db
        if n_words > self.MAX_WORDS:
            raise ValueError(f"DRAM image {total_bytes}B exceeds {self.MAX_WORDS * db}B.")

        padded = bytearray(total_bytes)
        padded[: len(mem_init)] = mem_init

        (self.sim_dir / "sim_cfg.hex").write_text(
            f"{len(jobs):08x}\n{n_words - 1:08x}\n{seed & 0xFFFFFFFF:08x}\n{dram_mode & 0x3:08x}\n00000000\n00000000\n",
            encoding="utf-8",
        )
        with open(self.sim_dir / "mem_init.hex", "w", encoding="utf-8") as f:
            f.writelines(f"{padded[w * db : (w + 1) * db][::-1].hex()}\n" for w in range(n_words))
        if jobs:
            with open(self.sim_dir / "jobs_in.hex", "w", encoding="utf-8") as f:
                for jb in jobs:
                    words16 = list(jb[:16]) + [0] * max(0, 16 - len(jb))
                    for v in words16:
                        f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")

        proc = subprocess.run(
            [str(vbin / "xsim"), self.snap, "-R"],
            cwd=str(self.sim_dir),
            env=self.env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or "XSIM_BATCH_OK" not in proc.stdout:
            raise AssertionError(f"Vivado xsim ({self.tag}) failed:\n{proc.stdout}\n{proc.stderr}")

        m_cy = re.search(r"XSIM_BATCH_OK jobs=(\d+) cy=(\d+) st=(\d+) rb=(\d+) rburst=(\d+) wb=(\d+)", proc.stdout)
        cycles = int(m_cy.group(2)) if m_cy else 0
        stalls = int(m_cy.group(3)) if m_cy else 0
        self.last_dram_rd_beats  = int(m_cy.group(4)) if m_cy else 0
        self.last_dram_rd_bursts = int(m_cy.group(5)) if m_cy else 0
        self.last_dram_wr_beats  = int(m_cy.group(6)) if m_cy else 0

        out_mem   = bytearray(total_bytes)
        out_lines = [
            ln.strip()
            for ln in (self.sim_dir / "mem_out.hex").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith(("/", "@"))
        ]
        for w in range(n_words):
            out_mem[w * db : (w + 1) * db] = bytes.fromhex(out_lines[w])[::-1]
        return out_mem, cycles, stalls

    def run_cmdq_batch(
        self,
        mem_init: bytes | bytearray,
        cmdq_base: int,
        cmdq_count: int,
        seed: int = 0x5A3F2026,
        dram_mode: int = 0,
    ) -> tuple[bytearray, int, int, int, int, int]:
        if not self.available:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")
        vbin = get_vivado_bin()
        if vbin is None:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")
        if self.cfg.onchip_arena_bytes > 0 and not (self.sim_dir / "onchip_state.hex").is_file():
            self.reset_onchip_state()

        db          = self.cfg.dma_bus_width // 8
        total_bytes = align_up(max(db, len(mem_init)), db)
        n_words     = total_bytes // db
        if n_words > self.MAX_WORDS:
            raise ValueError(f"DRAM image {total_bytes}B exceeds {self.MAX_WORDS * db}B.")

        padded = bytearray(total_bytes)
        padded[: len(mem_init)] = mem_init

        (self.sim_dir / "sim_cfg.hex").write_text(
            f"00000000\n{n_words - 1:08x}\n{seed & 0xFFFFFFFF:08x}\n{dram_mode & 0x3:08x}\n"
            f"{cmdq_base & 0xFFFFFFFF:08x}\n{cmdq_count & 0xFFFFFFFF:08x}\n",
            encoding="utf-8",
        )
        with open(self.sim_dir / "mem_init.hex", "w", encoding="utf-8") as f:
            f.writelines(f"{padded[w * db : (w + 1) * db][::-1].hex()}\n" for w in range(n_words))

        proc = subprocess.run(
            [str(vbin / "xsim"), self.snap, "-R"],
            cwd=str(self.sim_dir),
            env=self.env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or "XSIM_BATCH_OK" not in proc.stdout:
            raise AssertionError(f"Vivado xsim cmdq ({self.tag}) failed:\n{proc.stdout}\n{proc.stderr}")

        m_cy = re.search(r"XSIM_BATCH_OK jobs=(\d+) cy=(\d+) st=(\d+) rb=(\d+) rburst=(\d+) wb=(\d+)", proc.stdout)
        comp   = int(m_cy.group(1)) if m_cy else cmdq_count
        cycles = int(m_cy.group(2)) if m_cy else 0
        stalls = int(m_cy.group(3)) if m_cy else 0
        self.last_dram_rd_beats  = int(m_cy.group(4)) if m_cy else 0
        self.last_dram_rd_bursts = int(m_cy.group(5)) if m_cy else 0
        self.last_dram_wr_beats  = int(m_cy.group(6)) if m_cy else 0

        out_mem   = bytearray(total_bytes)
        out_lines = [
            ln.strip()
            for ln in (self.sim_dir / "mem_out.hex").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith(("/", "@"))
        ]
        for w in range(n_words):
            out_mem[w * db : (w + 1) * db] = bytes.fromhex(out_lines[w])[::-1]
        st_word = ((int(self.cfg.cmdq_fifo_depth) & 0xFF) << 8) | (1 << 1)
        return out_mem, cycles, stalls, st_word, comp, 0


class VivadoXSimRunner:
    """End-to-end Vivado `xsim` package runner."""

    def __init__(self, work_dir: Path | str, dram_mode: str = "stalled"):
        self.work_dir  = Path(work_dir).resolve()
        self.bridge    = _RTLBridgeLibrary(self.work_dir)
        self.dram_code = {"stalled": 0, "ideal": 1, "bw_limit": 2}[dram_mode]

    def run_package(
        self,
        pkg_bytes: bytes,
        q_in: np.ndarray,
        cfg: HardwareConfig,
        max_k_chunk: int = 0,
        seed: int = 0x20261206,
        cmd_ring: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        snap = XSimSnapshotRunner.get_or_build(self.work_dir, cfg)
        if not snap.available:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")
        snap.reset_onchip_state()

        dram_acc = [0, 0, 0]

        def _exec(cur_img: bytes, jobs: list[tuple[int, ...]], batch_idx: int):
            res = snap.run_jobs(cur_img, jobs, seed=(seed ^ batch_idx), dram_mode=self.dram_code)
            dram_acc[0] += getattr(snap, "last_dram_rd_beats", 0)
            dram_acc[1] += getattr(snap, "last_dram_rd_bursts", 0)
            dram_acc[2] += getattr(snap, "last_dram_wr_beats", 0)
            return res

        def _cmdq_exec(cur_img: bytes, base_off: int, count: int, batch_idx: int):
            res = snap.run_cmdq_batch(cur_img, base_off, count, seed=(seed ^ batch_idx), dram_mode=self.dram_code)
            dram_acc[0] += getattr(snap, "last_dram_rd_beats", 0)
            dram_acc[1] += getattr(snap, "last_dram_rd_bursts", 0)
            dram_acc[2] += getattr(snap, "last_dram_wr_beats", 0)
            return res

        out_arr, meta = self.bridge.execute_with_executor(
            pkg_bytes, q_in, cfg, _exec, max_k_chunk=max_k_chunk,
            cmdq_executor=_cmdq_exec, cmd_ring=cmd_ring,
        )
        meta["dram_rd_beats"]  = dram_acc[0]
        meta["dram_rd_bursts"] = dram_acc[1]
        meta["dram_wr_beats"]  = dram_acc[2]
        return out_arr, meta

    def run_multi(
        self,
        pkg_bytes: bytes,
        q_inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
        cfg: HardwareConfig,
        max_k_chunk: int = 0,
        cmd_ring: bool = True,
        seed: int = 0x20261206,
    ) -> dict[str, np.ndarray]:
        """Execute multi-input / multi-output `pkg_bytes` through live Vivado `xsim` RTL."""
        snap = XSimSnapshotRunner.get_or_build(self.work_dir, cfg)
        if not snap.available:
            raise FileNotFoundError("Vivado xsim (xvlog/vivado) not found in PATH or LITEX_ENV_VIVADO.")
        snap.reset_onchip_state()

        def _exec(cur_img: bytes, jobs: list[tuple[int, ...]], batch_idx: int):
            return snap.run_jobs(cur_img, jobs, seed=(seed ^ batch_idx), dram_mode=self.dram_code)

        def _cmdq_exec(cur_img: bytes, base_off: int, count: int, batch_idx: int):
            return snap.run_cmdq_batch(cur_img, base_off, count, seed=(seed ^ batch_idx), dram_mode=self.dram_code)

        outputs, _ = self.bridge.execute_multi_with_executor(
            pkg_bytes, q_inputs, cfg, _exec, max_k_chunk=max_k_chunk,
            cmdq_executor=_cmdq_exec, cmd_ring=cmd_ring,
        )
        return outputs


# Tier 5: On-Board FPGA Hardware Runner (Strictly Serial, SRAM `--load` Only) ----------------------

_SCHED_IDLE_LINE_RE = re.compile(r"\[SCHED\]\s+stage=IDLE\s+completed=(\d+)/(\d+)\b[^\n]*\r?\n")


def _wait_for_sched_idle_banner(
    ser,
    initial_log: str = "",
    timeout: float = 240.0,
    echo: bool = False,
) -> str:
    """Passively drain `[SCHED]` UART output until `stage=IDLE` without filling the 16B RV32 RX FIFO."""
    if _SCHED_IDLE_LINE_RE.search(initial_log):
        return ""
    buf      = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            if echo:
                sys.stdout.write(text)
                sys.stdout.flush()
            buf += text
            if _SCHED_IDLE_LINE_RE.search(strip_ansi(initial_log + "\n" + buf)):
                return strip_ansi(buf)
    raise TimeoutError(
        f"Timed out waiting for `[SCHED] stage=IDLE` ({timeout}s). Tail:\n{strip_ansi(buf)[-800:]}"
    )


def _wait_client_idle_resilient(
    client: LXSLClient,
    timeout: float = 120.0,
    poll_interval: float = 0.05,
) -> dict:
    """Poll `LXSL` status while tolerating transient `ack=None` timeouts during long CPU-fallback jobs."""
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            st = client.query_status()
            if st["pending"] == 0 and st["active_slot"] < 0:
                return st
        except (TimeoutError, RuntimeError) as exc:
            last_err = exc
            client.ser.reset_input_buffer()
        time.sleep(poll_interval)
    raise TimeoutError(
        f"Timed out waiting for LiteNPU scheduler idle ({timeout}s); last_err={last_err!r}."
    )


def _latest_software_source_mtime() -> float:
    """Return latest mtime across `software/include`, `software/src`, and legacy `firmware/legacy_lxsl/firmware`."""
    latest = 0.0
    for root_dir in (Path(get_include_dir()), Path(get_src_dir()), Path(get_firmware_dir())):
        if not root_dir.is_dir():
            continue
        for p in root_dir.rglob("*"):
            if p.is_file() and (p.suffix in (".c", ".h", ".ld") or p.name == "Makefile"):
                latest = max(latest, p.stat().st_mtime)
    return latest


def resolve_or_rebuild_scheduler_firmware(
    *,
    hw_path: Path,
    work_dir: Path,
    sched_debug: SchedDebugLevel | int | str | None = None,
    rebuild_firmware: bool | None = None,
) -> Path | None:
    """Return an up-to-date legacy `litenpu_scheduler_fw.bin`, rebuilding out-of-tree into `work_dir` if stale.

    Uses the deprecated LXSL firmware builder (`litenpu.deploy.legacy_lxsl`) and the isolated
    `firmware/legacy_lxsl/firmware/` directory. Never modifies `hw_path` (preserving read-only
    baseline `--hw-dir` directories).
    """
    soc_meta = parse_soc_metadata(hw_path)
    dbg_lvl  = SchedDebugLevel.parse(
        sched_debug if sched_debug is not None else soc_meta.get("sched_debug", SchedDebugLevel.INFO)
    )
    orig_fw_str = soc_meta.get("scheduler_fw_path")
    orig_fw     = Path(orig_fw_str) if orig_fw_str else (hw_path / "litenpu_scheduler_fw.bin")

    if rebuild_firmware is False:
        return orig_fw if orig_fw.is_file() else None

    soc_dir: Path | None = None
    for cand in (hw_path / "soc", hw_path):
        if (cand / "software" / "include" / "generated" / "csr.h").is_file():
            soc_dir = cand
            break

    if soc_dir is None:
        if rebuild_firmware is True:
            raise FileNotFoundError(
                f"Cannot rebuild scheduler firmware: no `software/include/generated/csr.h` under {hw_path}."
            )
        return orig_fw if orig_fw.is_file() else None

    src_mtime = _latest_software_source_mtime()
    is_stale  = (not orig_fw.is_file()) or (src_mtime > orig_fw.stat().st_mtime)
    if rebuild_firmware is None and not is_stale:
        return orig_fw

    out_fw_dir  = (work_dir.resolve() / "rebuilt_fw" / f"{hw_path.name}_{dbg_lvl.name.lower()}").resolve()
    rebuilt_bin = out_fw_dir / "litenpu_scheduler_fw.bin"
    if rebuild_firmware is None and rebuilt_bin.is_file() and rebuilt_bin.stat().st_mtime >= src_mtime:
        return rebuilt_bin

    fw_info = build_scheduler_firmware(
        soc_build_dir = soc_dir,
        output_dir    = out_fw_dir,
        sched_debug   = dbg_lvl,
    )
    return Path(fw_info["bin_path"])


def run_onboard_fpga_batch(
    *,
    hw_dir: Path | str,
    work_dir: Path | str,
    models_inputs: list[dict[str, Any]],
    port: str = "/dev/ttyUSB0",
    baud: int = 115200,
    cable: str | None = None,
    load_bitstream: bool = False,
    rebuild_firmware: bool | None = None,
    idle_timeout: float | None = None,
    echo_uart: bool = False,
) -> dict[tuple[str, str], tuple[np.ndarray, dict[str, Any]]]:
    """Execute a batch of `(model_name, sample_name)` jobs on physical FPGA silicon in one boot pass.

    Note: Respects physical hardware mutex — never invoke concurrently from parallel subagents, and
    only performs volatile SRAM configuration (`load_sram_bitstream`) when `load_bitstream=True`.
    """
    import serial

    hw_path    = Path(hw_dir).resolve()
    work_path  = Path(work_dir).resolve()
    bundle_dir = (work_path / f"fpga_bundle_{hw_path.name}").resolve()
    hw_cfg     = load_hw_config_from_dir(hw_path)
    fw_override = resolve_or_rebuild_scheduler_firmware(
        hw_path          = hw_path,
        work_dir         = work_path,
        rebuild_firmware = rebuild_firmware,
    )

    models_spec: list[dict] = []
    jobs_spec: list[dict]   = []
    job_key_map: dict[int, tuple[str, str, np.dtype]] = {}
    job_id = 1

    for entry in models_inputs:
        m_name     = str(entry["name"])
        pkg_bytes  = bytes(entry["pkg_bytes"])
        compiled   = entry.get("compiled")
        max_k_chk  = int(entry.get("max_k_chunk", 0))
        hdr        = PackageHeader.unpack(pkg_bytes)
        out_np_dt  = _np_dtype_from_code(hdr.output_dtype)
        meta_dict  = (
            build_metadata_dict(compiled.header, compiled.lowered, len(pkg_bytes))
            if compiled is not None else {}
        )
        models_spec.append({
            "name":      m_name,
            "pkg_bytes": pkg_bytes,
            "meta":      meta_dict,
        })
        for s_name, q_in in entry["samples"]:
            jobs_spec.append({
                "job_id":      job_id,
                "run_name":    f"{m_name}:{s_name}",
                "model":       m_name,
                "input":       np.ascontiguousarray(q_in).tobytes(),
                "max_k_chunk": max_k_chk,
                "priority":    0,
            })
            job_key_map[job_id] = (m_name, str(s_name), out_np_dt)
            job_id += 1

    manifest = create_deployment_bundle(
        output_dir     = bundle_dir,
        hw_dir         = hw_path,
        firmware_path  = fw_override,
        hw_config      = hw_cfg,
        models         = models_spec,
        jobs           = jobs_spec,
        table_capacity = max(64, len(jobs_spec) + 8),
        port           = port,
        baud           = baud,
        cable          = cable,
        print_hints    = False,
    )

    segments, boot_addr = load_boot_json_segments(bundle_dir / manifest["files"]["boot_json"])
    dbg_level           = SchedDebugLevel.parse(manifest.get("sched_debug", SchedDebugLevel.INFO))
    table_addr          = int(manifest["table_addr"])
    table_bytes         = int(manifest["table_bytes"])
    eff_idle_timeout    = float(idle_timeout) if idle_timeout is not None else max(120.0, len(jobs_spec) * 15.0)

    ser = serial.Serial(port, baud, timeout=0.05, write_timeout=2.0)
    try:
        if load_bitstream:
            ser.reset_input_buffer()
            bit_src = bundle_dir if manifest["files"].get("bitstream") else hw_path
            load_sram_bitstream(bit_src, cable=cable)

        sync_bios_prompt(ser, timeout=25.0)
        upload_segments_and_boot_sfl(ser, segments, jump_addr=boot_addr)
        boot_info   = wait_scheduler_ready(ser, timeout=20.0, echo=echo_uart, sched_debug=dbg_level)
        parsed_boot = parse_scheduler_serial_log(boot_info["raw_log"])

        if dbg_level >= SchedDebugLevel.INFO:
            caps = parsed_boot.get("hw_caps") or {}
            if caps.get("rc", -1) != 0:
                raise RuntimeError(f"FPGA [HW_CAPS] reported non-zero rc: {caps}")
            board_fm = int(str(caps.get("feature_mask", hw_cfg.feature_mask)), 0)
            if board_fm != int(hw_cfg.feature_mask):
                raise RuntimeError(
                    f"FPGA feature_mask 0x{board_fm:02x} != expected 0x{hw_cfg.feature_mask:02x} ({hw_path})."
                )
            if jobs_spec:
                _wait_for_sched_idle_banner(
                    ser,
                    initial_log = boot_info["raw_log"],
                    timeout     = eff_idle_timeout,
                    echo        = echo_uart,
                )

        client = LXSLClient(ser, cmd_timeout=10.0, echo_console=echo_uart)
        _wait_client_idle_resilient(client, timeout=eff_idle_timeout)

        raw_tbl        = client.read_mem(table_addr, table_bytes)
        tbl_hdr, slots = unpack_job_table(raw_tbl)
        if tbl_hdr.failed_jobs != 0 or tbl_hdr.completed_jobs != len(jobs_spec):
            raise RuntimeError(
                f"FPGA JobTable incomplete: completed={tbl_hdr.completed_jobs}/{len(jobs_spec)}, failed={tbl_hdr.failed_jobs}"
            )

        xadc_sample: dict[str, Any] = {}
        try:
            xadc_sample = dict(client.read_xadc(bundle_dir))
        except Exception:
            xadc_sample = {}

        results: dict[tuple[str, str], tuple[np.ndarray, dict[str, Any]]] = {}
        for j_idx, j_meta in enumerate(manifest.get("jobs", [])):
            jid                     = int(j_meta["job_id"])
            slot_idx                = j_meta.get("slot_idx", j_meta.get("slot"))
            if slot_idx is None:
                raise KeyError(f"Job manifest entry missing 'slot_idx': {j_meta}")
            slot                    = slots[int(slot_idx)]
            m_name, s_name, out_dt  = job_key_map[jid]
            if slot.state != int(JobState.DONE) or slot.result_rc != 0:
                raise RuntimeError(f"FPGA job {jid} ({m_name}:{s_name}) failed: state={slot.state} rc={slot.result_rc}")
            out_raw = client.read_mem(int(j_meta["output_addr"]), int(j_meta["output_bytes"]))
            out_arr = np.frombuffer(out_raw, dtype=out_dt).copy()
            meta_entry: dict[str, Any] = {
                "cpu_cycles":      int(slot.cpu_cycles),
                "hw_cycles":       int(slot.hw_cycles),
                "hw_stall_cycles": int(slot.hw_stall_cycles),
            }
            if j_idx == 0 and xadc_sample:
                meta_entry["xadc"] = xadc_sample
            results[(m_name, s_name)] = (out_arr, meta_entry)
        return results
    finally:
        ser.close()
