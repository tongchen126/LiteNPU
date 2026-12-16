#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Host verification helpers for the `LiteNPU` IR and golden emulator tiers.

This module retains shared ABI structs and error constants, 64-byte aligned buffers,
CSR bitfield packers, independent Migen/LiteDRAM RTL protocol helpers, and the `ir` /
`emulator` reference entry points. The `mockplan` tier is implemented separately in
:mod:`test.harness.mock_plan_runtime`.
"""

from __future__ import annotations

import ctypes
import dataclasses

import numpy as np

from migen import Signal, passive
from litex.gen import LiteXModule
from litedram.common import LiteDRAMNativePort

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
)
from litenpu.compiler import (
    CompiledPackage,
    GoldenTileEmulator,
    evaluate_graph_ir,
)
from litenpu.core import TileEngine
from litenpu.frontend import TensorDMA


# Shared C Error Codes -----------------------------------------------------------------------------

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
    """v6 `V6IoRecord` (64-byte LCP2 IO binding record) ctypes view."""

    _pack_ = 1
    _fields_ = [
        ("direction",         ctypes.c_uint8),
        ("dtype",             ctypes.c_uint8),
        ("zp",                ctypes.c_int8),
        ("ndim",              ctypes.c_uint8),
        ("arena_offset",      ctypes.c_uint32),
        ("byte_size",         ctypes.c_uint32),
        ("row_stride_bytes",  ctypes.c_uint32),
        ("scale",             ctypes.c_float),
        ("shape",             ctypes.c_uint32 * 4),
        ("name",              ctypes.c_char * 24),
        ("layout",            ctypes.c_uint8),
        ("prepack_kind",      ctypes.c_uint8),
        ("prepack_pad_value", ctypes.c_uint8),
        ("prepack_flags",     ctypes.c_uint8),
    ]


CV6IoRecord = CPackageIOBinding
assert ctypes.sizeof(CPackageIOBinding) == 64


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
    """Unified `TileEngine` + `TensorDMA` (`LiteDRAMNativePort`) wrapper for RTL simulation."""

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
