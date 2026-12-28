#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Single-source-of-truth CSR definitions & W1C IRQ helpers shared by `TileEngine` and `_EngineCDCBridge`."""

import json

from migen import *

from litex.gen import *
from litex.soc.interconnect.csr import *

from litenpu.common import (
    CMDQ_DEFAULT_RING_ORDER,
    DType,
    HardwareConfig,
    LITENPU_DMA_TIMEOUT_DEFAULT,
    compute_crc32,
    pack_topology_info,
    serialize_hw_config_manifest,
)


# Hardware Info / Monotonic Telemetry Constants ----------------------------------------------------

INFO_ABI_VERSION                = 1
INFO_HW_INFO_CLOCKS_VALID       = 1 << 0
INFO_HW_INFO_MONOTONIC_TELEMETRY = 1 << 1
INFO_HW_INFO_CLOCK_DOMAIN_ASYNC = 1 << 2
INFO_HW_INFO_CONFIG_ID_VALID    = 1 << 3
INFO_HW_INFO_ABI_VERSION        = INFO_ABI_VERSION
INFO_HW_INFO_ABI_VERSION_SHIFT  = 8
INFO_HW_INFO_ABI_VERSION_MASK   = 0xFF
INFO_HW_INFO_FLAGS_MASK         = 0x0F

# Short aliases for external consumers.
HW_INFO_CLOCKS_VALID        = INFO_HW_INFO_CLOCKS_VALID
HW_INFO_MONOTONIC_TELEMETRY = INFO_HW_INFO_MONOTONIC_TELEMETRY
HW_INFO_CLOCK_DOMAIN_ASYNC  = INFO_HW_INFO_CLOCK_DOMAIN_ASYNC
HW_INFO_CONFIG_ID_VALID     = INFO_HW_INFO_CONFIG_ID_VALID


def coerce_clk_hz(value, name: str = "clk_hz") -> int:
    """Validate/coerce a reported clock frequency (`0..0xFFFFFFFF` Hz, `0` = unknown)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative integer number of Hz, got {value!r}.")
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must be finite, got {value!r}.")
        ivalue = int(round(value))
    else:
        ivalue = int(value)
    if ivalue < 0 or ivalue > 0xFFFFFFFF:
        raise ValueError(f"{name} ({ivalue}) must be in [0..0xFFFFFFFF].")
    return ivalue


def compute_hw_config_id(
    cfg: HardwareConfig,
    sys_clk_hz: int = 0,
    npu_clk_hz: int = 0,
    async_cdc: bool = False,
) -> int:
    """Return the deterministic 32-bit CRC32 fingerprint of the synthesized configuration.

    Canonical payload = the 23 normalized `HardwareConfig` fields (via
    `serialize_hw_config_manifest()`), `sys_clk_hz`, `npu_clk_hz`, and the asynchronous clock-domain
    flag, serialized as sorted compact ASCII JSON. No timestamps, paths, or environment data enter
    the CRC (`0` is a legal CRC result; software checks `INFO_HW_INFO_CONFIG_ID_VALID`).
    """
    if not isinstance(cfg, HardwareConfig):
        raise TypeError(f"compute_hw_config_id expects HardwareConfig, got {type(cfg).__name__}.")
    sys_hz = coerce_clk_hz(sys_clk_hz, "sys_clk_hz")
    npu_hz = coerce_clk_hz(npu_clk_hz, "npu_clk_hz")
    payload = {
        "clock_domain_async": bool(async_cdc),
        "hw_config":          serialize_hw_config_manifest(cfg),
        "npu_clk_hz":         npu_hz,
        "sys_clk_hz":         sys_hz,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return compute_crc32(blob)


# Device-Readback CSRStorage -----------------------------------------------------------------------

class DevReadbackCSRStorage(CSRStorage):
    """`CSRStorage` returning live `dev_rd_data` on CSR bus reads without multi-driving `storage`."""

    def __init__(self, size: int = 32, reset: int = 0, name: str | None = None, description: str | None = None):
        super().__init__(size=size, reset=reset, name=name, description=description)
        self.dev_rd_data = Signal(self.size, reset=reset)

    def do_finalize(self, busword, ordering):
        nwords = (self.size + busword - 1) // busword
        for i in reversed(range(nwords)) if ordering == "big" else range(nwords):
            nbits = min(self.size - i * busword, busword)
            sc    = CSR(nbits, self.name + str(i) if nwords > 1 else self.name)
            self.simple_csrs.append(sc)
            lo = i * busword
            hi = lo + nbits
            self.comb += sc.rd_data.eq(self.dev_rd_data[lo:hi])
            self.sync += If(sc.wr_stb, self.storage[lo:hi].eq(sc.wr_data))
        self.sync += self.wr_stb.eq(sc.wr_stb)

    def read(self):
        return (yield self.dev_rd_data)


# Single-Source-of-Truth Engine CSR Declaration (`0x00 .. 0xB4`) -----------------------------------

def compute_engine_topology_word(cfg: HardwareConfig, cmdq_depth: int | None = None) -> int:
    """Compute the 32-bit `topology_info` (`HW_TOPOLOGY`) word for `cfg` and `cmdq_depth`."""
    eff_depth = cfg.cmdq_fifo_depth if cmdq_depth is None else int(cmdq_depth)
    return pack_topology_info(
        mem_is_device_local = bool(cfg.mem_is_device_local),
        phys_addr_bits      = cfg.phys_addr_width,
        cmdq_fifo_depth     = eff_depth,
        max_ring_order      = cfg.max_ring_order,
        onchip_kb           = cfg.onchip_arena_kb,
    )


def attach_engine_csrs(module: LiteXModule, cfg: HardwareConfig, cmdq_depth: int | None = None) -> None:
    """Attach the canonical `TileEngine` CSR bank (`0x00..0xB4`) to `module`.

    Called by BOTH `TileEngine` (`clock_domain == "sys"`) and `_EngineCDCBridge`
    (`clock_domain != "sys"`) so CSR names, bitfields, reset values, descriptions, and MMIO offsets
    have a single authoritative definition.
    """
    topo_word = compute_engine_topology_word(cfg, cmdq_depth=cmdq_depth)

    # 1. Capability CSRs (Read-Only, offsets `0x00..0x08`).
    module.caps0 = CSRStatus(
        32,
        reset       = cfg.hw_caps_word0,
        description = "Hardware capabilities word 0: [31:24]=abi, [23:16]=simd_k, [15:8]=lanes_n, [7:0]=dma_bytes.",
    )
    module.caps1 = CSRStatus(
        32,
        reset       = cfg.hw_caps_word1,
        description = "Hardware capabilities word 1: [31:24]=tile_m, [23:16]=tile_n, [15:8]=tile_k, [7:0]=num_engines.",
    )
    module.dtype_mask = CSRStatus(
        32,
        reset       = cfg.dtype_mask,
        description = "Bitmask of supported DType encodings (bit `d` = 1 when DType `d` is supported).",
    )

    # 2. Control & Status CSRs (offsets `0x0C..0x14`).
    module.ctrl = CSRStorage(fields=[
        CSRField("start",      offset=0, size=1, pulse=True, description="Pulse 1 to start single-tile execution."),
        CSRField("soft_reset", offset=1, size=1, pulse=True, description="Pulse 1 to reset engine FSMs, CommandRing v2, caches, and counters."),
    ])
    module.status = CSRStatus(fields=[
        CSRField("busy",        offset=0, size=1, description="1 while Tile Engine is executing an operation or draining aborted DMA reads."),
        CSRField("done",        offset=1, size=1, description="1 when the last started single-tile operation has completed (and writes drained)."),
        CSRField("dma_err",     offset=2, size=1, description="1 if TensorDMA reported an alignment, bounds, timeout, or bus error."),
        CSRField("cfg_err",     offset=3, size=1, description="1 if configuration (`op_mode`, `k_len`, `m_valid`, or `dtype`) was invalid."),
        CSRField("dma_timeout", offset=4, size=1, description="1 if TensorDMA watchdog timed out without command/data forward progress."),
    ])
    module.flags = CSRStorage(fields=[
        CSRField("accum_init",     offset=0,  size=1, reset=1,               description="1 to overwrite accumulator on first K-step; 0 to accumulate onto existing partial sum."),
        CSRField("accum_out",      offset=1,  size=1, reset=1,               description="1 to run epilogue requantization and write output tile to `out_base`."),
        CSRField("per_channel",    offset=2,  size=1, reset=1,               description="1 to index per-channel epilogue record `n`; 0 to broadcast record `0`."),
        CSRField("op_mode",        offset=3,  size=5, reset=0,               description="Hardware execution mode (`HWOpMode`: 0=GEMM, 4=ADD, 5=MUL, 6=LUT_ACT, 7=DMA_2D_OP)."),
        CSRField("in_dtype",       offset=8,  size=4, reset=int(DType.INT8), description="Input 1 element DType code."),
        CSRField("w_dtype",        offset=12, size=4, reset=int(DType.INT8), description="Weight / Input 2 element DType code."),
        CSRField("m_valid",        offset=16, size=8, reset=0,               description="Active row count in [1..TILE_M]; 0 selects full TILE_M."),
        CSRField("out_dtype",      offset=24, size=4, reset=0,               description="Output element DType code (0 or INT8 -> INT8; UINT8 -> UINT8)."),
        CSRField("fused_lut",      offset=28, size=1, reset=0,               description="1 to pass epilogue output bytes through 256B LUT before packing."),
        CSRField("asym_w_zp",      offset=29, size=1, reset=0,               description="1 to apply `- w_zp * row_sum_x` asymmetric weight zero-point compensation."),
        CSRField("modifier_flag",  offset=30, size=1, reset=0,               description="1 for `BROADCAST_IN2`, `TRANSPOSE_B`, or `GROUP_QUANT`."),
        CSRField("spatial_im2col", offset=31, size=1, reset=0,               description="1 for on-the-fly 2D spatial sliding window (`SPATIAL2D`)."),
    ])

    # 3. Single-Tile Address & Dimension CSRs (offsets `0x18..0x34`).
    module.in_base        = CSRStorage(32, description="Primary input sub-matrix byte base offset in DMA memory.")
    module.weight_base    = CSRStorage(32, description="Packed weight tile byte base offset in DMA memory.")
    module.epi_base       = CSRStorage(32, description="Channel epilogue table (`12 * TN` bytes) base offset in DMA memory.")
    module.out_base       = CSRStorage(32, description="Output sub-matrix byte base offset in DMA memory.")
    module.in_row_stride  = CSRStorage(32, description="Input 1 matrix row byte stride.")
    module.out_row_stride = CSRStorage(32, description="Output matrix row byte stride.")
    module.k_len          = CSRStorage(32, description="Reduction depth `K` (GEMM) or `row_bytes` / `pixel_bytes` (Pointwise/DMA).")
    module.quant_cfg      = CSRStorage(fields=[
        CSRField("out_zp",          offset=0,  size=8, reset=0,    description="Output zero-point byte (`int8` for INT8, `uint8` for UINT8)."),
        CSRField("clamp_min",       offset=8,  size=8, reset=0x80, description="Output minimum clamp byte (`int8` for INT8, `uint8` for UINT8)."),
        CSRField("clamp_max",       offset=16, size=8, reset=0x7F, description="Output maximum clamp byte (`int8` for INT8, `uint8` for UINT8)."),
        CSRField("reuse_epi",       offset=24, size=1, reset=0,    description="1 to reuse resident `EpilogueParamBuffer` when `epi_base` and format match."),
        CSRField("sp_cache_reset",  offset=25, size=1, reset=0,    description="1 to force `Spatial2DUnit` on-chip line-buffer invalidation on tile start."),
        CSRField("tile_blocked_in", offset=26, size=1, reset=0,    description="1 when GEMM/BMM input is tile-blocked `[M/TM, K/TK, TM, TK]` (`+TM*TK` per K-tile)."),
        CSRField("reuse_lut",       offset=27, size=1, reset=0,    description="1 to reuse resident 256B `LutTableBuffer` across tiles (including `SPATIAL2D`)."),
        CSRField("win_sw_hi",       offset=28, size=1, reset=0,    description="5th bit (`sw[4]`) of `Spatial2DUnit` stride W (`0..31`)."),
        CSRField("win_sh_hi",       offset=29, size=1, reset=0,    description="5th bit (`sh[4]`) of `Spatial2DUnit` stride H (`0..31`)."),
        CSRField("win_kw_hi",       offset=30, size=1, reset=0,    description="5th bit (`kw[4]`) of `Spatial2DUnit` kernel W (`0..31`)."),
        CSRField("win_kh_hi",       offset=31, size=1, reset=0,    description="5th bit (`kh[4]`) of `Spatial2DUnit` kernel H (`0..31`)."),
    ])

    # 4. Performance Telemetry CSRs (Read-Only, offsets `0x38..0x3C`).
    module.perf_cycles       = CSRStatus(32, description="Total NPU clock cycles elapsed during the most recent execution.")
    module.perf_stall_cycles = CSRStatus(32, description="DMA command/data stall NPU clock cycles elapsed during the most recent execution.")

    # 5. Extended Capability & Operator Parameter CSRs (offsets `0x40..0x5C`).
    module.feature_mask   = CSRStatus(32, reset=cfg.feature_mask, description="Synthesized `HWFeature` capability bitmask.")
    module.in2_base       = CSRStorage(32, description="Secondary input byte base offset (`ELEMWISE_ADD/MUL`, `BMM`, or `SPATIAL2D` `c_blocks`).")
    module.in2_stride     = CSRStorage(32, description="Secondary input row byte stride, or 256B `lut_base` on GEMM/SPATIAL2D/LUT_ACT.")
    module.spatial_cfg    = CSRStorage(32, description="[31:16]=in_h, [15:0]=in_w or streaming `num_rows`.")
    module.window_cfg     = CSRStorage(32, description="[31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:12]=dh, [11:8]=dw, [7:0]=aux_mode.")
    module.pad_zp_cfg     = CSRStorage(32, description="[31:24]=pad_t, [23:16]=pad_l, [15:8]=in2_zp, [7:0]=in_zp.")
    module.tile_coord     = CSRStorage(32, description="[31:16]=out_w, [15:0]=oh_start (`ow_start` in `in2_base[31:16]`) for `SPATIAL2D`.")
    module.addr_space_cfg = CSRStorage(32, reset=0, description="Single-tile `w15` `AddrSpaceID` word ([2:0]=in, [5:3]=w, [8:6]=epi, [11:9]=out, [14:12]=in2, [17:15]=lut).")

    # 6. 64-Bit Relocation Base Registers (`BASE_REG[0..7]_LO / HI`, offsets `0x60..0x9C`) & Watchdog (`0xA0`).
    module.base_reg_pairs = []
    for s_idx in range(8):
        lo_csr = DevReadbackCSRStorage(
            32, reset=0, name=f"base_reg{s_idx}_lo",
            description=f"AddrSpaceID={s_idx} 64-bit physical base address low 32 bits (CSR & OP_SET_BASE readback).",
        )
        hi_csr = DevReadbackCSRStorage(
            32, reset=0, name=f"base_reg{s_idx}_hi",
            description=f"AddrSpaceID={s_idx} 64-bit physical base address high 32 bits (CSR & OP_SET_BASE readback).",
        )
        setattr(module, f"base_reg{s_idx}_lo", lo_csr)
        setattr(module, f"base_reg{s_idx}_hi", hi_csr)
        module.base_reg_pairs.append((lo_csr, hi_csr))

    module.dma_timeout_cycles = CSRStorage(
        32,
        reset       = LITENPU_DMA_TIMEOUT_DEFAULT,
        description = "DMA stall watchdog timeout threshold in NPU clock cycles (0 = disabled).",
    )

    # 7. Standard `W1C` Interrupt Registers (`0xA4..0xA8`, MSI & Linux `generic-uio` compatible).
    module.irq_status = CSRStatus(
        fields=[
            CSRField("fence_done", offset=0, size=1, description="W1C: 1 when an `IRQ_FENCE=1` descriptor completed and DMA writes drained; write 1 to clear."),
            CSRField("err_halt",   offset=1, size=1, description="W1C: 1 when engine or CommandRing v2 halted on `dma_err`, `cfg_err`, or `dma_timeout`; write 1 to clear."),
        ],
        read_only   = False,
        description = "Write-1-to-clear (`W1C`) interrupt status register (simultaneous hardware set overrides W1C clear).",
    )
    module.irq_enable = CSRStorage(fields=[
        CSRField("fence_done", offset=0, size=1, reset=0, description="1 to assert `irq` when `irq_status.fence_done == 1`."),
        CSRField("err_halt",   offset=1, size=1, reset=0, description="1 to assert `irq` when `irq_status.err_halt == 1`."),
    ])

    # 8. Self-Describing `HW_TOPOLOGY` & 64-Bit VRAM Capacity CSRs (Read-Only, offsets `0xAC..0xB4`).
    module.topology_info = CSRStatus(
        32,
        reset       = topo_word,
        description = "Hardware topology word: [0]=mem_is_device_local, [7:1]=phys_addr_bits, [15:8]=cmdq_fifo_depth, [20:16]=max_ring_order, [31:21]=onchip_kb.",
    )
    module.vram_bytes_lo = CSRStatus(
        32,
        reset       = cfg.vram_bytes_lo,
        description = "Low 32 bits of synthesized 64-bit physical DRAM/VRAM capacity in bytes.",
    )
    module.vram_bytes_hi = CSRStatus(
        32,
        reset       = cfg.vram_bytes_hi,
        description = "High 32 bits of synthesized 64-bit physical DRAM/VRAM capacity in bytes.",
    )


# Hardware Info & Monotonic Lifetime Telemetry CSR Bank (`0xDC .. 0xF8`) ---------------------------

def attach_info_csrs(
    module: LiteXModule,
    cfg: HardwareConfig | None = None,
    sys_clk_hz: int = 0,
    npu_clk_hz: int = 0,
    async_cdc: bool = False,
    hw_config_id: int | None = None,
) -> int:
    """Attach the read-only info/telemetry CSR bank (`0xDC..0xF8`) to `module`.

    Declarations live exclusively here so both synchronous `LiteNPUCore` and the asynchronous
    `_EngineCDCBridge` expose byte-identical CSR names/offsets. Busy/stall lifetime CSR read values
    are connected by `LiteNPUCore` (`TileEngine` counters in `sys` mode, CDC mirrors in async mode).
    """
    if cfg is None:
        cfg = HardwareConfig()
    sys_hz = coerce_clk_hz(sys_clk_hz, "sys_clk_hz")
    npu_hz = coerce_clk_hz(npu_clk_hz, "npu_clk_hz")
    async_flag = bool(async_cdc)
    if hw_config_id is None:
        cfg_id = compute_hw_config_id(cfg, sys_clk_hz=sys_hz, npu_clk_hz=npu_hz, async_cdc=async_flag)
    else:
        if isinstance(hw_config_id, bool) or not isinstance(hw_config_id, int):
            raise ValueError(f"hw_config_id must be an int in [0..0xFFFFFFFF], got {hw_config_id!r}.")
        if hw_config_id < 0 or hw_config_id > 0xFFFFFFFF:
            raise ValueError(f"hw_config_id ({hw_config_id}) must be in [0..0xFFFFFFFF].")
        cfg_id = int(hw_config_id)
    clocks_valid = (sys_hz > 0) and (npu_hz > 0)
    hw_info_word = (
        (INFO_HW_INFO_CLOCKS_VALID if clocks_valid else 0) |
        INFO_HW_INFO_MONOTONIC_TELEMETRY |
        (INFO_HW_INFO_CLOCK_DOMAIN_ASYNC if async_flag else 0) |
        INFO_HW_INFO_CONFIG_ID_VALID |
        ((INFO_ABI_VERSION & INFO_HW_INFO_ABI_VERSION_MASK) << INFO_HW_INFO_ABI_VERSION_SHIFT)
    )

    module.hw_info = CSRStatus(
        32,
        reset       = hw_info_word,
        description = "HWD info flags: [0]=CLOCKS_VALID, [1]=MONOTONIC_TELEMETRY, [2]=CLOCK_DOMAIN_ASYNC, [3]=CONFIG_ID_VALID, [15:8]=INFO_ABI_VERSION.",
    )
    module.npu_clk_hz = CSRStatus(
        32,
        reset       = npu_hz,
        description = "Configured NPU/TileEngine clock frequency in Hz (`0` = unknown).",
    )
    module.sys_clk_hz = CSRStatus(
        32,
        reset       = sys_hz,
        description = "Configured SoC/system clock frequency in Hz (`0` = unknown).",
    )
    module.hw_config_id = CSRStatus(
        32,
        reset       = cfg_id,
        description = "Deterministic 32-bit CRC32 hardware configuration fingerprint (`0` is a valid CRC; check CONFIG_ID_VALID).",
    )
    module.total_busy_cycles_lo = CSRStatus(
        32,
        reset       = 0,
        description = "Low 32 bits of monotonic cumulative NPU busy cycles (reset only on hardware/clock-domain reset).",
    )
    module.total_busy_cycles_hi = CSRStatus(
        32,
        reset       = 0,
        description = "High 32 bits of monotonic cumulative NPU busy cycles (reset only on hardware/clock-domain reset).",
    )
    module.total_stall_cycles_lo = CSRStatus(
        32,
        reset       = 0,
        description = "Low 32 bits of monotonic cumulative NPU stall cycles (reset only on hardware/clock-domain reset).",
    )
    module.total_stall_cycles_hi = CSRStatus(
        32,
        reset       = 0,
        description = "High 32 bits of monotonic cumulative NPU stall cycles (reset only on hardware/clock-domain reset).",
    )
    module.comb += [
        module.hw_info.status.eq(hw_info_word),
        module.npu_clk_hz.status.eq(npu_hz),
        module.sys_clk_hz.status.eq(sys_hz),
        module.hw_config_id.status.eq(cfg_id),
    ]
    return hw_info_word


class EngineInfoCSR(LiteXModule):
    """Read-only `<name>_info_*` CSR bank (`0xDC..0xF8`) attached after `CommandRingCSR`."""

    def __init__(
        self,
        cfg: HardwareConfig | None = None,
        sys_clk_hz: int = 0,
        npu_clk_hz: int = 0,
        async_cdc: bool = False,
        hw_config_id: int | None = None,
    ):
        attach_info_csrs(
            self,
            cfg                   = cfg,
            sys_clk_hz            = sys_clk_hz,
            npu_clk_hz            = npu_clk_hz,
            async_cdc             = async_cdc,
            hw_config_id          = hw_config_id,
        )


def attach_cmdq_engine_ports(module: LiteXModule, addr_bits: int, cmdq_depth: int) -> None:
    """Attach the canonical `CommandRing v2` interconnect ports shared by `TileEngine` and `_EngineCDCBridge`."""
    module.cmdq_depth          = cmdq_depth
    module.cmdq_abort_i        = Signal()
    module.cmdq_ring_base_i    = Signal(addr_bits)
    module.cmdq_ring_base_ovf_i = Signal()
    module.cmdq_ring_order_i   = Signal(8, reset=CMDQ_DEFAULT_RING_ORDER)
    module.cmdq_ring_order_ovf_i = Signal()
    module.cmdq_wptr_i         = Signal(32)

    module.cmdq_busy_o          = Signal()
    module.cmdq_idle_o          = Signal()
    module.cmdq_err_o           = Signal()
    module.cmdq_dma_err_o       = Signal()
    module.cmdq_cfg_err_o       = Signal()
    module.cmdq_dma_timeout_o   = Signal()
    module.cmdq_rptr_o          = Signal(32)
    module.cmdq_completed_seq_o = Signal(32)
    module.cmdq_err_idx_o       = Signal(32)


def drive_readonly_cap_csrs(module: LiteXModule, cfg: HardwareConfig, cmdq_depth: int | None = None) -> list:
    """Return combinational statements driving all constant capability & topology `CSRStatus` words."""
    topo_word = compute_engine_topology_word(cfg, cmdq_depth=cmdq_depth)
    return [
        module.caps0.status.eq(cfg.hw_caps_word0),
        module.caps1.status.eq(cfg.hw_caps_word1),
        module.dtype_mask.status.eq(cfg.dtype_mask),
        module.feature_mask.status.eq(cfg.feature_mask),
        module.topology_info.status.eq(topo_word),
        module.vram_bytes_lo.status.eq(cfg.vram_bytes_lo),
        module.vram_bytes_hi.status.eq(cfg.vram_bytes_hi),
    ]


def pack_engine_flags_expr(flags_csr: CSRStorage):
    """Reconstruct raw 32-bit `flags` word from `CSRField`s (compatible with CSR writes & sim field pokes)."""
    f = flags_csr.fields
    return (
        f.accum_init |
        (f.accum_out << 1) |
        (f.per_channel << 2) |
        (f.op_mode << 3) |
        (f.in_dtype << 8) |
        (f.w_dtype << 12) |
        (f.m_valid << 16) |
        (f.out_dtype << 24) |
        (f.fused_lut << 28) |
        (f.asym_w_zp << 29) |
        (f.modifier_flag << 30) |
        (f.spatial_im2col << 31)
    )


def pack_engine_quant_expr(quant_csr: CSRStorage):
    """Reconstruct raw 32-bit `quant_cfg` word from `CSRField`s."""
    q = quant_csr.fields
    return (
        q.out_zp |
        (q.clamp_min << 8) |
        (q.clamp_max << 16) |
        (q.reuse_epi << 24) |
        (q.sp_cache_reset << 25) |
        (q.tile_blocked_in << 26) |
        (q.reuse_lut << 27) |
        (q.win_sw_hi << 28) |
        (q.win_sh_hi << 29) |
        (q.win_kw_hi << 30) |
        (q.win_kh_hi << 31)
    )


def build_w1c_irq_logic(
    module:             LiteXModule,
    fence_set_pulse:    Signal,
    err_set_pulse:      Signal,
    *,
    err_immediate_rise: bool = False,
) -> tuple[Signal, Signal]:
    """Implement sticky `W1C` `irq_status` + `irq_enable -> irq` level output in `cd_sys`.

    Guarantees hardware set (`fence_set_pulse` / `err_set_pulse`) strictly wins over a simultaneous
    software `W1C` clear on the same clock cycle so interrupts are never lost.
    """
    fence_pending = Signal()
    err_pending   = Signal()
    err_eff       = Signal()
    w1c_fence     = Signal()
    w1c_err       = Signal()

    module.comb += [
        w1c_fence.eq(module.irq_status.re & module.irq_status.r[0]),
        w1c_err.eq(module.irq_status.re & module.irq_status.r[1]),
        err_eff.eq((err_pending | err_set_pulse) if err_immediate_rise else err_pending),
        module.irq_status.fields.fence_done.eq(fence_pending),
        module.irq_status.fields.err_halt.eq(err_eff),
        module.irq.eq(
            (fence_pending & module.irq_enable.fields.fence_done) |
            (err_eff       & module.irq_enable.fields.err_halt)
        ),
    ]
    module.sync += [
        fence_pending.eq((fence_pending & ~w1c_fence) | fence_set_pulse),
        err_pending.eq((err_pending & ~w1c_err) | err_set_pulse),
    ]
    return fence_pending, err_eff
