#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Mode 3b CPU-less Pure-Hardware Wishbone Master Doorbell Reference Demo.

Demonstrates driving `LiteNPUCore` (`mode="wishbone"`, `with_irq=True`) inside a
CPU-less (`cpu_type=None`) LiteX `SoCCore` purely from a Migen hardware Wishbone
Master FSM (`WishboneDoorbellController`) with zero soft-core CPU or C runtime:

1. Writes 64-byte `CommandRing v2` descriptors (`OP_SET_BASE` + `GEMM` with
   `IRQ_FENCE=1`) plus packed `8x8x8` weights, epilogue parameters, and INT8
   activations into shared Wishbone SRAM.
2. Configures `IRQ_ENABLE`, `CMDQ_RING_BASE_LO/HI`, and `CMDQ_RING_ORDER`.
3. Rings the `CMDQ_WPTR` doorbell atomically (`wptr = 2`).
4. Waits for level `irq`, reads `CMDQ_COMPLETED_SEQ`, clears W1C `IRQ_STATUS`,
   verifies `irq` deasserts, and reads back the 0-ULP output tensor over Wishbone.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import NamedTuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from migen import Array, ClockDomain, FSM, If, Module, NextState, NextValue, Signal, run_simulation
from migen.fhdl import verilog
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.soc_core import SoCCore
from litex.soc.interconnect import wishbone

from litenpu.common import (
    IRQ_FENCE_DONE,
    AddrSpaceID,
    DescOpcode,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    pack_addr_space_cfg,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.soc import add_litenpu
from test.harness import pack_flags_word, pack_quant_word

# LiteNPU CSR Byte Offsets (32-bit CSR data width) -------------------------------------------------

CSR_IRQ_STATUS_OFF         = 0xA4  # W1C interrupt status (`IRQ_FENCE_DONE` = bit 0)
CSR_IRQ_ENABLE_OFF         = 0xA8  # Interrupt enable mask
CSR_CMDQ_RING_BASE_LO_OFF  = 0xC0  # 64B-aligned ring buffer base [31:0]
CSR_CMDQ_RING_BASE_HI_OFF  = 0xC4  # 64B-aligned ring buffer base [63:32]
CSR_CMDQ_RING_ORDER_OFF    = 0xC8  # log2(ring_slots), e.g. 5 -> 32 descriptors
CSR_CMDQ_WPTR_OFF          = 0xCC  # Atomic write pointer doorbell
CSR_CMDQ_COMPLETED_SEQ_OFF = 0xD4  # Last completed fence sequence number

# Shared SRAM Layout Offsets -----------------------------------------------------------------------

RING_SRAM_OFF = 0x0000
IN_SRAM_OFF   = 0x0400
W_SRAM_OFF    = 0x0800
EPI_SRAM_OFF  = 0x0C00
OUT_SRAM_OFF  = 0x1000


# Golden Micro-Tile Workload Builder ---------------------------------------------------------------

class MicroTileWorkload(NamedTuple):
    x_bytes: bytes
    w_bytes: bytes
    epi_bytes: bytes
    out_zp: int
    golden_bytes: bytes


def build_8x8x8_gemm_golden(cfg: HardwareConfig, seed: int = 303) -> MicroTileWorkload:
    """Builds an `8x8x8` INT8 QDQ per-channel ReLU v6 GEMM tile and computes 0-ULP golden output."""
    rng = np.random.default_rng(seed)
    in_zp, out_zp = -17, 4
    m = n = k = 8

    w_i8 = rng.integers(-64, 64, size=(k, n), dtype=np.int8)
    w_sc = np.maximum(np.max(np.abs(w_i8.astype(np.float32)), axis=0) / 127.0, 1e-5).astype(np.float32)
    inits = [
        numpy_helper.from_array(np.array(0.04, dtype=np.float32), "in_sc"),
        numpy_helper.from_array(np.array(in_zp, dtype=np.int8), "in_zp"),
        numpy_helper.from_array(w_i8, "w_q"),
        numpy_helper.from_array(w_sc, "w_sc"),
        numpy_helper.from_array(np.zeros((n,), dtype=np.int8), "w_zp"),
        numpy_helper.from_array(np.array(0.06, dtype=np.float32), "out_sc"),
        numpy_helper.from_array(np.array(out_zp, dtype=np.int8), "out_zp"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "in_sc", "in_zp"], ["X_q"]),
        helper.make_node("DequantizeLinear", ["X_q", "in_sc", "in_zp"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=1),
        helper.make_node("MatMul", ["X_dq", "w_dq"], ["mm"]),
        helper.make_node("Relu", ["mm"], ["mm_r"]),
        helper.make_node("QuantizeLinear", ["mm_r", "out_sc", "out_zp"], ["Y_q"]),
        helper.make_node("DequantizeLinear", ["Y_q", "out_sc", "out_zp"], ["Y"]),
    ]
    proto = helper.make_model(
        helper.make_graph(
            nodes, "mode3b_gemm_8x8x8",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m, k])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m, n])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )
    compiled = compile_onnx_to_package(proto, hw_config=cfg)
    layer = compiled.lowered.layer_descs[0]
    w_blob = bytes(compiled.lowered.weights_blob)
    epi_raw = bytes(compiled.lowered.epilogue_blob[: n * 12])
    out_zp = int(layer.out_zp)
    x_i8 = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
    golden = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg).run(x_i8).reshape(m, n)
    return MicroTileWorkload(
        x_bytes=x_i8.tobytes(),
        w_bytes=w_blob,
        epi_bytes=epi_raw,
        out_zp=out_zp,
        golden_bytes=golden.tobytes(),
    )


# Pure-Hardware Wishbone Master Doorbell FSM -------------------------------------------------------

class WishboneDoorbellController(Module):
    """Pure-hardware Migen Wishbone Master FSM driving `CommandRing v2` & W1C IRQ without a CPU."""

    def __init__(
        self,
        wb: wishbone.Interface,
        irq: Signal,
        wr_table: list[tuple[int, int]],
        csr_base: int,
        out_phys: int,
        out_words_n: int = 16,
    ) -> None:
        self.start           = Signal(reset=1)
        self.done            = Signal()
        self.obs_seq         = Signal(32)
        self.irq_after_clear = Signal(reset=1)
        self.out_words       = Array(Signal(32) for _ in range(out_words_n))

        # # #

        adr_rom = Array(word_adr for word_adr, _ in wr_table)
        dat_rom = Array(word_dat for _, word_dat in wr_table)
        idx     = Signal(max=max(len(wr_table), out_words_n) + 1)

        self.submodules.fsm = fsm = FSM(reset_state="IDLE")
        fsm.act("IDLE",
            If(self.start,
                NextValue(idx, 0),
                NextState("WRITE_INIT"),
            ),
        )
        fsm.act("WRITE_INIT",
            wb.cyc.eq(1),
            wb.stb.eq(1),
            wb.we.eq(1),
            wb.sel.eq(0xF),
            wb.adr.eq(adr_rom[idx]),
            wb.dat_w.eq(dat_rom[idx]),
            If(wb.ack,
                If(idx == len(wr_table) - 1,
                    NextState("WAIT_IRQ"),
                ).Else(
                    NextValue(idx, idx + 1),
                ),
            ),
        )
        fsm.act("WAIT_IRQ",
            If(irq,
                NextState("READ_SEQ"),
            ),
        )
        fsm.act("READ_SEQ",
            wb.cyc.eq(1),
            wb.stb.eq(1),
            wb.we.eq(0),
            wb.sel.eq(0xF),
            wb.adr.eq((csr_base + CSR_CMDQ_COMPLETED_SEQ_OFF) >> 2),
            If(wb.ack,
                NextValue(self.obs_seq, wb.dat_r),
                NextState("CLEAR_W1C"),
            ),
        )
        fsm.act("CLEAR_W1C",
            wb.cyc.eq(1),
            wb.stb.eq(1),
            wb.we.eq(1),
            wb.sel.eq(0xF),
            wb.adr.eq((csr_base + CSR_IRQ_STATUS_OFF) >> 2),
            wb.dat_w.eq(int(IRQ_FENCE_DONE)),
            If(wb.ack,
                NextState("SETTLE_IRQ"),
            ),
        )
        fsm.act("SETTLE_IRQ",
            NextState("LATCH_IRQ_LOW"),
        )
        fsm.act("LATCH_IRQ_LOW",
            NextValue(self.irq_after_clear, irq),
            NextValue(idx, 0),
            NextState("READ_OUT"),
        )
        fsm.act("READ_OUT",
            wb.cyc.eq(1),
            wb.stb.eq(1),
            wb.we.eq(0),
            wb.sel.eq(0xF),
            wb.adr.eq((out_phys >> 2) + idx),
            If(wb.ack,
                NextValue(self.out_words[idx], wb.dat_r),
                If(idx == out_words_n - 1,
                    NextState("DONE"),
                ).Else(
                    NextValue(idx, idx + 1),
                ),
            ),
        )
        fsm.act("DONE",
            self.done.eq(1),
        )


# CPU-less Mode 3b Reference SoC -------------------------------------------------------------------

class CPULessWishboneDoorbellSoC(SoCCore):
    """CPU-less (`cpu_type=None`, `csr_data_width=32`) SoC with `LiteNPUCore` & HW Master FSM."""

    csr_map = {"litenpu": 0, "ctrl": 1}

    def __init__(self, seed: int = 303) -> None:
        self.cd_sys = ClockDomain()
        SoCCore.__init__(
            self,
            GenericPlatform("sim", [], []),
            clk_freq                 = int(100e6),
            cpu_type                 = None,
            csr_data_width           = 32,
            integrated_main_ram_size = 0x4000,
            with_uart                = False,
            with_timer               = False,
        )
        add_litenpu(
            self,
            mode            = "wishbone",
            tile_m          = 8,
            tile_n          = 8,
            tile_k          = 8,
            simd_k          = 4,
            lanes_n         = 4,
            fifo_depth      = 16,
            onchip_arena_kb = 0,
            with_irq        = True,
        )
        self.host_wb = wishbone.Interface(
            data_width    = self.bus.data_width,
            address_width = self.bus.address_width,
            addressing    = self.bus.addressing,
        )
        self.bus.add_master(name="hw_doorbell_fsm", master=self.host_wb)

        self.workload = build_8x8x8_gemm_golden(self.litenpu.cfg, seed=seed)
        self.ram_base = int(self.mem_map["main_ram"])
        self.csr_base = int(self.mem_map["csr"])
        wr_table = self._build_init_and_doorbell_table(self.workload)

        self.submodules.hw_master = WishboneDoorbellController(
            wb          = self.host_wb,
            irq         = self.litenpu.irq,
            wr_table    = wr_table,
            csr_base    = self.csr_base,
            out_phys    = self.ram_base + OUT_SRAM_OFF,
            out_words_n = 16,
        )

    def _build_init_and_doorbell_table(self, wl: MicroTileWorkload) -> list[tuple[int, int]]:
        sb_desc = HWTileDesc(
            in_base        = self.ram_base,
            weight_base    = 0,
            addr_space_cfg = pack_addr_space_cfg(
                op_space_id = int(AddrSpaceID.RAW),
                desc_opcode = int(DescOpcode.OP_SET_BASE),
            ),
        )
        gemm_desc = HWTileDesc(
            flags = pack_flags_word(
                accum_init  = 1,
                accum_out   = 1,
                per_channel = 1,
                op_mode     = HWOpMode.GEMM,
                m_valid     = 8,
            ),
            in_base        = IN_SRAM_OFF,
            weight_base    = W_SRAM_OFF,
            epi_base       = EPI_SRAM_OFF,
            out_base       = OUT_SRAM_OFF,
            in_row_stride  = 8,
            out_row_stride = 8,
            k_len          = 8,
            quant_cfg      = pack_quant_word(wl.out_zp, wl.out_zp, 127),
            addr_space_cfg = pack_addr_space_cfg(irq_fence=1),
        )

        wr_table: list[tuple[int, int]] = []

        def enqueue_blob(phys_addr: int, blob: bytes) -> None:
            padded = blob + b"\x00" * ((4 - (len(blob) & 3)) & 3)
            for off in range(0, len(padded), 4):
                word = int.from_bytes(padded[off : off + 4], "little")
                wr_table.append(((phys_addr + off) >> 2, word))

        enqueue_blob(self.ram_base + RING_SRAM_OFF, sb_desc.pack() + gemm_desc.pack())
        enqueue_blob(self.ram_base + IN_SRAM_OFF,   wl.x_bytes)
        enqueue_blob(self.ram_base + W_SRAM_OFF,    wl.w_bytes)
        enqueue_blob(self.ram_base + EPI_SRAM_OFF,  wl.epi_bytes)

        for csr_off, val in (
            (CSR_IRQ_ENABLE_OFF,        int(IRQ_FENCE_DONE)),
            (CSR_CMDQ_RING_BASE_LO_OFF, self.ram_base + RING_SRAM_OFF),
            (CSR_CMDQ_RING_BASE_HI_OFF, 0),
            (CSR_CMDQ_RING_ORDER_OFF,   5),
            (CSR_CMDQ_WPTR_OFF,         2),
        ):
            wr_table.append(((self.csr_base + csr_off) >> 2, val & 0xFFFF_FFFF))
        return wr_table


# Verilog Export & Cycle-Accurate 0-ULP Simulation -------------------------------------------------

def export_reference_verilog(out_dir: Path, seed: int = 303) -> tuple[Path, Path]:
    """Exports standalone `WishboneDoorbellController` and full CPU-less Mode 3b SoC Verilog."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_cwd = Path.cwd()
    try:
        os.chdir(out_dir)

        wb = wishbone.Interface(data_width=32, address_width=30, addressing="word")
        irq = Signal(name="litenpu_irq")
        sample_table = [
            ((0xF000_0000 + CSR_IRQ_ENABLE_OFF) >> 2, int(IRQ_FENCE_DONE)),
            ((0xF000_0000 + CSR_CMDQ_RING_BASE_LO_OFF) >> 2, 0x4000_0000),
            ((0xF000_0000 + CSR_CMDQ_RING_BASE_HI_OFF) >> 2, 0),
            ((0xF000_0000 + CSR_CMDQ_RING_ORDER_OFF) >> 2, 5),
            ((0xF000_0000 + CSR_CMDQ_WPTR_OFF) >> 2, 2),
        ]
        ctrl = WishboneDoorbellController(
            wb=wb, irq=irq, wr_table=sample_table,
            csr_base=0xF000_0000, out_phys=0x4000_1000, out_words_n=16,
        )
        ctrl_v = out_dir / "wishbone_doorbell_controller.v"
        verilog.convert(
            ctrl,
            ios={
                wb.cyc, wb.stb, wb.we, wb.sel, wb.adr, wb.dat_w, wb.dat_r, wb.ack, wb.err,
                irq, ctrl.start, ctrl.done, ctrl.obs_seq, ctrl.irq_after_clear,
            },
            name="wishbone_doorbell_controller",
        ).write(ctrl_v.name)

        soc = CPULessWishboneDoorbellSoC(seed=seed)
        soc.finalize()
        soc_v = out_dir / "cpuless_wishbone_doorbell_soc.v"
        verilog.convert(
            soc,
            ios={
                soc.cd_sys.clk,
                soc.cd_sys.rst,
                soc.hw_master.start,
                soc.hw_master.done,
                soc.hw_master.obs_seq,
                soc.hw_master.irq_after_clear,
                soc.litenpu.irq,
            },
            name="cpuless_wishbone_doorbell_soc",
        ).write(soc_v.name)
    finally:
        os.chdir(prev_cwd)

    return ctrl_v, soc_v


def run_doorbell_sim(max_cycles: int = 600, seed: int = 303) -> dict[str, int]:
    """Runs the CPU-less Mode 3b `8x8x8` simulation and checks `< max_cycles` + 0-ULP parity."""
    soc = CPULessWishboneDoorbellSoC(seed=seed)
    soc.finalize()

    stats: dict[str, int | bytes] = {}

    def sim_tb():
        for cyc in range(1, max_cycles + 1):
            yield
            if (yield soc.hw_master.done):
                stats["cycles"] = cyc
                stats["seq"] = int((yield soc.hw_master.obs_seq))
                stats["irq_after_clear"] = int((yield soc.hw_master.irq_after_clear))
                out_wb = bytearray()
                out_mem = bytearray()
                for i in range(16):
                    out_wb.extend(int((yield soc.hw_master.out_words[i])).to_bytes(4, "little"))
                    out_mem.extend(int((yield soc.main_ram.mem[OUT_SRAM_OFF // 4 + i])).to_bytes(4, "little"))
                stats["out_wb"] = bytes(out_wb)
                stats["out_mem"] = bytes(out_mem)
                return
        raise RuntimeError(f"WishboneDoorbellController exceeded {max_cycles}-cycle budget!")

    run_simulation(soc, sim_tb())

    golden_b = soc.workload.golden_bytes
    out_wb = bytes(stats["out_wb"])
    out_mem = bytes(stats["out_mem"])
    max_ulp = int(
        np.max(
            np.abs(
                np.frombuffer(out_wb, dtype=np.int8).astype(np.int32)
                - np.frombuffer(golden_b, dtype=np.int8).astype(np.int32)
            )
        )
    )
    if out_wb != golden_b or out_mem != golden_b:
        raise AssertionError(f"0-ULP mismatch (max_ulp={max_ulp}) vs GoldenTileEmulator!")
    if int(stats["seq"]) != 1:
        raise AssertionError(f"Expected CMDQ_COMPLETED_SEQ=1, got {stats['seq']}")
    if int(stats["irq_after_clear"]) != 0:
        raise AssertionError("Expected W1C IRQ_STATUS clear to deassert level IRQ!")

    return {
        "cycles": int(stats["cycles"]),
        "completed_seq": int(stats["seq"]),
        "irq_after_clear": int(stats["irq_after_clear"]),
        "max_ulp": max_ulp,
    }


# CLI Entrypoint -----------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mode 3b CPU-less Pure-Hardware Wishbone Master Doorbell Reference Demo."
    )
    parser.add_argument(
        "--export-verilog",
        type=Path,
        default=None,
        metavar="OUT_DIR",
        help="Export standalone controller and CPU-less SoC Verilog into OUT_DIR.",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Run <600-cycle 8x8x8 Migen simulation and verify 0-ULP against GoldenTileEmulator.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=600,
        help="Maximum simulation cycle budget (default: 600).",
    )
    args = parser.parse_args(argv)

    if args.export_verilog is None and not args.sim:
        parser.print_help()
        return 0

    if args.export_verilog is not None:
        ctrl_v, soc_v = export_reference_verilog(args.export_verilog.resolve())
        print(f"[Mode3b-WB] Exported Verilog: {ctrl_v} ({ctrl_v.stat().st_size} B), {soc_v} ({soc_v.stat().st_size} B)")

    if args.sim:
        res = run_doorbell_sim(max_cycles=args.max_cycles)
        print(
            f"[Mode3b-WB] SIM PASS: cycles={res['cycles']} (<{args.max_cycles}), "
            f"completed_seq={res['completed_seq']}, irq_after_clear={res['irq_after_clear']}, "
            f"max_ulp={res['max_ulp']} (0-ULP bit-exact)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
