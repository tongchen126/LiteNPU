#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU v4 Phase 1D-1 Mode 3b CPU-less Wishbone Master & Reference Targets BIOS Verification."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from migen import Array, ClockDomain, FSM, If, Module, NextState, NextValue, Signal, run_simulation
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.soc_core import SoCCore
from litex.soc.interconnect import wishbone

from litenpu.common import (
    AddrSpaceID,
    DescOpcode,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    IRQ_FENCE_DONE,
    get_build_dir,
    get_tool_env,
    pack_addr_space_cfg,
)
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.soc import add_litenpu
from test.harness import pack_flags_word, pack_quant_word

_REPO_ROOT    = Path(__file__).resolve().parent.parent
_BAREMETAL_PY = _REPO_ROOT / "targets" / "xc7k70t_litenpu_baremetal.py"
_LINUX_PY     = _REPO_ROOT / "targets" / "xc7k70t_litenpu_riscv_linux.py"


def _has_boards_repo() -> bool:
    """Return True if sibling `boards` repo is importable without polluting `sys.path`."""
    parent_dir = str(_REPO_ROOT.parent)
    added = False
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
        added = True
    try:
        return importlib.util.find_spec("boards") is not None
    finally:
        if added:
            try:
                sys.path.remove(parent_dir)
            except ValueError:
                pass


def _build_8x8_gemm_golden(cfg: HardwareConfig, seed: int = 303):
    """Compile an 8x8x8 INT8 QDQ GEMM+ReLU v6 package and return HW blobs + 0-ULP golden."""
    rng = np.random.default_rng(seed)
    in_zp, out_zp = -17, 4
    m = n = k = 8
    w_i8 = rng.integers(-64, 64, size=(k, n), dtype=np.int8)
    w_sc = np.maximum(
        np.max(np.abs(w_i8.astype(np.float32)), axis=0) / 127.0, 1e-5
    ).astype(np.float32)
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
    onnx.checker.check_model(proto)
    compiled = compile_onnx_to_package(proto, hw_config=cfg)
    layer = compiled.lowered.layer_descs[0]
    w_blob = bytes(compiled.lowered.weights_blob)
    epi_raw = bytes(compiled.lowered.epilogue_blob[: n * 12])
    out_zp = int(layer.out_zp)
    x_i8 = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
    golden = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg).run(x_i8).reshape(m, n)
    return x_i8.tobytes(), w_blob, epi_raw, out_zp, golden.tobytes()


class _HWHostWishboneMaster(Module):
    """Pure-hardware Migen Wishbone Master FSM driving `CommandRing v2` & `W1C` IRQ without a CPU."""

    def __init__(self, wb: wishbone.Interface, irq: Signal, wr_table: list[tuple[int, int]],
                 csr_base: int, out_phys: int, out_words_n: int = 16):
        self.done            = Signal()
        self.obs_seq         = Signal(32)
        self.irq_after_clear = Signal(reset=1)
        self.out_words       = Array(Signal(32) for _ in range(out_words_n))

        adr_rom = Array( word_adr for word_adr, _ in wr_table)
        dat_rom = Array( word_dat for _, word_dat in wr_table)
        idx     = Signal(max=max(len(wr_table), out_words_n) + 1)

        self.submodules.fsm = fsm = FSM(reset_state="WRITE_INIT")
        fsm.act("WRITE_INIT",
            wb.cyc.eq(1), wb.stb.eq(1), wb.we.eq(1), wb.sel.eq(0xF),
            wb.adr.eq(adr_rom[idx]), wb.dat_w.eq(dat_rom[idx]),
            If(wb.ack,
                If(idx == len(wr_table) - 1, NextState("WAIT_IRQ"))
                .Else(NextValue(idx, idx + 1)),
            ),
        )
        fsm.act("WAIT_IRQ",
            If(irq, NextState("READ_SEQ")),
        )
        fsm.act("READ_SEQ",
            wb.cyc.eq(1), wb.stb.eq(1), wb.we.eq(0), wb.sel.eq(0xF),
            wb.adr.eq((csr_base + 0xD4) >> 2),
            If(wb.ack,
                NextValue(self.obs_seq, wb.dat_r),
                NextState("CLEAR_W1C"),
            ),
        )
        fsm.act("CLEAR_W1C",
            wb.cyc.eq(1), wb.stb.eq(1), wb.we.eq(1), wb.sel.eq(0xF),
            wb.adr.eq((csr_base + 0xA4) >> 2), wb.dat_w.eq(int(IRQ_FENCE_DONE)),
            If(wb.ack, NextState("SETTLE_IRQ")),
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
            wb.cyc.eq(1), wb.stb.eq(1), wb.we.eq(0), wb.sel.eq(0xF),
            wb.adr.eq((out_phys >> 2) + idx),
            If(wb.ack,
                NextValue(self.out_words[idx], wb.dat_r),
                If(idx == out_words_n - 1, NextState("DONE"))
                .Else(NextValue(idx, idx + 1)),
            ),
        )
        fsm.act("DONE", self.done.eq(1))


class _Mode3bCPULessWishboneSoC(SoCCore):
    csr_map = {"litenpu": 0, "ctrl": 1}

    def __init__(self):
        self.cd_sys = ClockDomain()
        SoCCore.__init__(
            self,
            GenericPlatform("sim", [], []),
            clk_freq                 = int(100e6),
            cpu_type                 = None,
            csr_data_width           = 32,
            integrated_main_ram_size = 0x10000,
            with_uart                = False,
            with_timer               = False,
        )
        add_litenpu(
            self, mode="wishbone", tile_m=8, tile_n=8, tile_k=8,
            simd_k=4, lanes_n=4, fifo_depth=16, onchip_arena_kb=16, with_irq=True,
        )
        self.host_wb = wishbone.Interface(
            data_width=self.bus.data_width, address_width=self.bus.address_width, addressing=self.bus.addressing,
        )
        self.bus.add_master(name="hw_host_fsm", master=self.host_wb)


class TestV4Phase1D1TargetsAndWishbone(unittest.TestCase):
    """Verifies Mode 3b CPU-less hardware Wishbone Master (<1,500 cycles) & XC7K70T BIOS target builds."""

    def test_01_mode3b_cpuless_hw_wishbone_master_0ulp(self) -> None:
        soc = _Mode3bCPULessWishboneSoC()
        x_b, w_b, epi_b, out_zp, golden_b = _build_8x8_gemm_golden(soc.litenpu.cfg)

        ram_base = int(soc.mem_map["main_ram"])
        csr_base = int(soc.mem_map["csr"])
        ring_off, in_off, w_off, epi_off, out_off = 0x0000, 0x0400, 0x0800, 0x0C00, 0x1000

        sb_desc = HWTileDesc(
            in_base=ram_base, weight_base=0,
            addr_space_cfg=pack_addr_space_cfg(op_space_id=int(AddrSpaceID.RAW), desc_opcode=int(DescOpcode.OP_SET_BASE)),
        )
        gemm_desc = HWTileDesc(
            flags=pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM, m_valid=8),
            in_base=in_off, weight_base=w_off, epi_base=epi_off, out_base=out_off,
            in_row_stride=8, out_row_stride=8, k_len=8,
            quant_cfg=pack_quant_word(out_zp, out_zp, 127),
            addr_space_cfg=pack_addr_space_cfg(irq_fence=1),
        )

        wr_table: list[tuple[int, int]] = []
        def enqueue_blob(phys_addr: int, blob: bytes) -> None:
            padded = blob + b"\x00" * ((4 - (len(blob) & 3)) & 3)
            for off in range(0, len(padded), 4):
                wr_table.append(((phys_addr + off) >> 2, int.from_bytes(padded[off : off + 4], "little")))

        enqueue_blob(ram_base + ring_off, sb_desc.pack() + gemm_desc.pack())
        enqueue_blob(ram_base + in_off,   x_b)
        enqueue_blob(ram_base + w_off,    w_b)
        enqueue_blob(ram_base + epi_off,  epi_b)
        for csr_off, val in (
            (0xA8, int(IRQ_FENCE_DONE)),
            (0xC0, ram_base + ring_off),
            (0xC4, 0),
            (0xC8, 5),
            (0xCC, 2),
        ):
            wr_table.append(((csr_base + csr_off) >> 2, val & 0xFFFF_FFFF))

        soc.submodules.hw_master = _HWHostWishboneMaster(
            soc.host_wb, soc.litenpu.irq, wr_table, csr_base=csr_base, out_phys=ram_base + out_off, out_words_n=16,
        )
        soc.finalize()
        self.assertEqual(soc.csr.regions["litenpu"].origin, csr_base)

        stats: dict[str, int | bytes] = {}
        def sim_tb():
            for cyc in range(1, 1500):
                yield
                if (yield soc.hw_master.done):
                    stats["cycles"] = cyc
                    stats["seq"] = (yield soc.hw_master.obs_seq)
                    stats["irq_low"] = (yield soc.hw_master.irq_after_clear)
                    out_wb = bytearray()
                    out_mem = bytearray()
                    for i in range(16):
                        out_wb.extend(int((yield soc.hw_master.out_words[i])).to_bytes(4, "little"))
                        out_mem.extend(int((yield soc.main_ram.mem[out_off // 4 + i])).to_bytes(4, "little"))
                    stats["out_wb"] = bytes(out_wb)
                    stats["out_mem"] = bytes(out_mem)
                    return
            self.fail("Mode 3b hardware Wishbone Master FSM exceeded 1,500-cycle budget!")

        run_simulation(soc, sim_tb())
        self.assertLess(int(stats["cycles"]), 1500)
        self.assertEqual(int(stats["seq"]), 1)
        self.assertEqual(int(stats["irq_low"]), 0)
        self.assertEqual(stats["out_wb"], golden_b)
        self.assertEqual(stats["out_mem"], golden_b)

    def test_02_xc7k70t_baremetal_and_riscv_linux_bios_compile(self) -> None:
        if not _has_boards_repo():
            self.skipTest("Sibling 'boards' repository is not available")
        env = get_tool_env(include_vivado=False)
        if shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH")) is None:
            self.skipTest("riscv64-unknown-elf-gcc not found on PATH")

        base_dir = get_build_dir("m6_targets_wb")
        base_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_") as tmp:
            work_dir = Path(tmp)
            no_sbt_dir = work_dir / "no_sbt_bin"
            no_sbt_dir.mkdir(parents=True, exist_ok=True)
            sbt_trap = no_sbt_dir / "sbt"
            sbt_marker = work_dir / "sbt_was_invoked.flag"
            sbt_trap.write_text(f"#!/bin/sh\ntouch {sbt_marker}\nexit 99\n", encoding="utf-8")
            sbt_trap.chmod(sbt_trap.stat().st_mode | stat.S_IEXEC)

            run_env = dict(env)
            run_env["PATH"] = f"{no_sbt_dir}:{run_env.get('PATH', '')}"

            bm_dir = work_dir / "xc7k70t_baremetal"
            subprocess.run(
                [sys.executable, str(_BAREMETAL_PY), "--build", "--no-compile-gateware", "--output-dir", str(bm_dir)],
                env=run_env, check=True, capture_output=True, text=True,
            )
            bm_bios = bm_dir / "software" / "bios" / "bios.bin"
            self.assertTrue(bm_bios.is_file() and bm_bios.stat().st_size > 0)
            with (bm_dir / "csr.csv").open("r", encoding="utf-8") as fh:
                bm_consts = {r[1]: r[2] for r in csv.reader(fh) if r and r[0] == "constant"}
            self.assertEqual(int(bm_consts["litenpu_dma_phys_offset_lo"], 0), 0x4000_0000)

            lnx_dir = work_dir / "xc7k70t_riscv_linux"
            subprocess.run(
                [sys.executable, str(_LINUX_PY), "--build", "--no-compile-gateware", "--output-dir", str(lnx_dir)],
                env=run_env, check=True, capture_output=True, text=True,
            )
            self.assertFalse(sbt_marker.exists(), "sbt must never be invoked by xc7k70t_litenpu_riscv_linux.py!")
            lnx_bios = lnx_dir / "software" / "bios" / "bios.bin"
            self.assertTrue(lnx_bios.is_file() and lnx_bios.stat().st_size > 0)
            soc_meta = json.loads((lnx_dir / "soc.json").read_text(encoding="utf-8"))
            self.assertIn("litenpu_interrupt", soc_meta.get("constants", {}))
            self.assertEqual(int(soc_meta["memories"]["main_ram"]["base"]), 0x4000_0000)


if __name__ == "__main__":
    unittest.main()
