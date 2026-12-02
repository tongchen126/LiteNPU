#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U7 Verification Suite: LiteX SoC Integration (`soc/`), Target Elaboration & Bare-Metal Build."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from migen import *

from litex.build.generic_platform import GenericPlatform
from litex.soc.interconnect import wishbone
from litex.soc.integration.export import get_csr_header, get_soc_header
from litex.soc.integration.soc_core import SoCMini

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    align_up,
    quantize_multiplier,
)
from litexnn.compiler.emulator import GoldenTileEmulator
from litexnn.compiler.lowering import pack_weights_nhwc_to_tiles
from litexnn.soc import LiteXNNCore, add_litexnn
from test.test_runtime_u6 import _assemble_pkg


_LITEXNN_DIR = Path(__file__).resolve().parent.parent
_TARGET_PATH = _LITEXNN_DIR / "bench" / "xc7k70t_litexnn.py"
_SCRIPTS_DIR = Path("/root/workspace/fpga/litex_repo/litex-boards/.github/scripts")


class _SimPlatform(GenericPlatform):
    def __init__(self):
        GenericPlatform.__init__(self, "sim", [], [])


class _WishboneSimSoC(SoCMini):
    """Minimal Wishbone SoC with 64 KiB SRAM at `0x40000000` and `add_litexnn(mode='auto')`."""
    def __init__(self):
        platform = _SimPlatform()
        self.cd_sys = ClockDomain()
        SoCMini.__init__(
            self,
            platform,
            clk_freq       = int(100e6),
            bus_data_width = 32,
            ident          = "LiteXNN Wishbone Sim SoC",
        )
        self.add_ram("main_ram", origin=0x40000000, size=0x10000)
        self.host_wb = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.bus.add_master(name="host", master=self.host_wb)
        add_litexnn(
            self,
            name       = "litexnn",
            mode       = "auto",
            tile_m     = 8,
            tile_n     = 8,
            tile_k     = 8,
            simd_k     = 8,  # Auto-clamped to 4 on 32-bit Wishbone (`dma_bus_width == 32`).
            lanes_n    = 4,
            fifo_depth = 16,
            with_irq   = True,
        )


class TestSoCU7(unittest.TestCase):
    def test_00_target_parser_style_and_alignment(self):
        """Verify `bench/xc7k70t_litexnn.py` passes LiteX-Boards parser style & alignment checks."""
        self.assertTrue(_TARGET_PATH.is_file(), f"Missing target script: {_TARGET_PATH}")

        for script_name, fn_name in [
            ("check_target_parser_style.py", "check_target"),
            ("check_target_parser_alignment.py", "check_file"),
        ]:
            spec = importlib.util.spec_from_file_location(
                script_name[:-3], _SCRIPTS_DIR / script_name
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            issues = getattr(mod, fn_name)(_TARGET_PATH)
            self.assertEqual(issues, [], f"{script_name} reported issues: {issues}")

    def test_01_wishbone_soc_auto_mode_and_migen_sim_bit_exact(self):
        """Verify `add_litexnn(mode='auto')` on SRAM SoC + full Wishbone interconnect simulation."""
        soc = _WishboneSimSoC()
        self.assertIsInstance(soc.litexnn, LiteXNNCore)
        self.assertEqual(soc.litexnn.cfg.dma_bus_width, 32)
        self.assertEqual(soc.litexnn.cfg.simd_k, 4)
        self.assertIn("litexnn_rd", soc.bus.masters)
        self.assertIn("litexnn_wr", soc.bus.masters)
        self.assertIn("LITEXNN_DMA_WISHBONE", soc.constants)
        self.assertTrue(hasattr(soc.litexnn, "ev"))

        soc.finalize()
        soc_hdr = get_soc_header(soc.constants, with_access_functions=False)
        csr_hdr = get_csr_header(soc.csr.regions, soc.constants, with_access_functions=True)
        self.assertIn("#define LITEXNN_DMA_WISHBONE", soc_hdr)
        self.assertIn("CSR_LITEXNN_ENGINE_CAPS0_ADDR", csr_hdr)
        self.assertIn("CSR_LITEXNN_EV_PENDING_ADDR", csr_hdr)
        self.assertIn("CSR_LITEXNN_SCHED_PENDING_ADDR", csr_hdr)
        self.assertIn("litexnn_sched_pending_delta_write", csr_hdr)
        self.assertIn("litexnn_engine_caps0_read", csr_hdr)

        # Build a real multi-tile [M=16, N=16, K=16] GEMM `litexnn_pkg.bin` for `(TM=8, TN=8, TK=8, SIMD_K=4)`.
        rng    = np.random.default_rng(707)
        hw_cfg = soc.litexnn.cfg
        in_zp  = -24
        out_zp = 7
        w_i8   = rng.integers(-64, 64, size=(16, 16), dtype=np.int8)
        b_i32  = rng.integers(-2000, 2000, size=(16,), dtype=np.int32)
        w_packed, n_pad, k_pad = pack_weights_nhwc_to_tiles(w_i8, hw_cfg.tile_n, hw_cfg.tile_k, hw_cfg.simd_k)
        w_blob = w_packed.tobytes()
        w_blob += b"\x00" * (align_up(len(w_blob), LITEXNN_ALIGN_BYTES) - len(w_blob))

        eff_b = b_i32 - in_zp * w_i8.astype(np.int32).sum(axis=1)
        mult_arr, rsh_arr = quantize_multiplier(rng.uniform(0.003, 0.03, size=(16,)))
        epi_blob = b"".join(
            ChannelEpilogue(int(eff_b[i]), int(mult_arr[i]), int(rsh_arr[i])).pack()
            for i in range(16)
        )
        epi_blob += b"\x00" * (align_up(len(epi_blob), LITEXNN_ALIGN_BYTES) - len(epi_blob))

        layer = LayerDesc(
            op_type          = int(OpType.GEMM),
            act_type         = int(ActType.RELU),
            flags            = int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
            in_h             = 16, in_w=1, in_c=16,
            out_h            = 16, out_w=1, out_c=16,
            m_padded         = 16, n_padded=n_pad, k_padded=k_pad,
            in_arena_off     = 0,
            out_arena_off    = 512,
            weight_pkg_off   = 0,
            epilogue_pkg_off = 0,
            clamp_min        = out_zp,
            clamp_max        = 127,
            in_zp            = in_zp,
            out_zp           = out_zp,
        )
        pkg_bytes = _assemble_pkg(
            layers        = [layer],
            weights_blob  = w_blob,
            epilogue_blob = epi_blob,
            arena_bytes   = 1024,
            input_offset  = 0,
            input_bytes   = 256,
            output_offset = 512,
            output_bytes  = 256,
            input_zp      = in_zp,
            output_zp     = out_zp,
            hw_cfg        = hw_cfg,
        )

        x_i8       = rng.integers(-128, 128, size=(16, 16), dtype=np.int8)
        emu        = GoldenTileEmulator(pkg_bytes)
        golden_out = emu.run(x_i8).reshape(16, 16)

        # Populate SoC Wishbone SRAM (`0x40000000`) with `pkg_bytes` at `+0x0000` and `arena` at `+0x2000`.
        sram_img = bytearray(0x4000)
        pkg_off  = 0x0000
        arn_off  = 0x2000
        sram_img[pkg_off : pkg_off + len(pkg_bytes)] = pkg_bytes
        sram_img[arn_off : arn_off + x_i8.nbytes]    = x_i8.tobytes()

        init_words = [
            int.from_bytes(sram_img[i : i + 4], "little")
            for i in range(0, len(sram_img), 4)
        ]
        soc.main_ram.mem.init = init_words

        hdr      = emu.header
        csr_base = soc.csr.regions["litexnn"].origin
        ram_base = 0x40000000
        wb       = soc.host_wb

        def csr_rd(byte_off: int):
            val = (yield from wb.read((csr_base + byte_off) >> 2))
            yield  # Deassert `host_wb.cyc` for 1 cycle so Wishbone Arbiter can grant DMA masters.
            return val

        def csr_wr(byte_off: int, val: int):
            yield from wb.write((csr_base + byte_off) >> 2, val & 0xFFFFFFFF)
            yield

        def tb():
            self.assertEqual((yield from csr_rd(0x00)), hw_cfg.hw_caps_word0)
            self.assertEqual((yield from csr_rd(0x04)), hw_cfg.hw_caps_word1)
            self.assertEqual((yield from csr_rd(0x08)), hw_cfg.dtype_mask)

            flags_val = (1 << 0) | (1 << 1) | (1 << 2) | (int(DType.INT8) << 8) | (int(DType.INT8) << 12)
            quant_val = (out_zp & 0xFF) | ((out_zp & 0xFF) << 8) | (127 << 16)
            yield from csr_wr(0x14, flags_val)
            yield from csr_wr(0x28, 16)
            yield from csr_wr(0x2C, 16)
            yield from csr_wr(0x30, 16)
            yield from csr_wr(0x34, quant_val)

            # Dispatch all 4 `(mt, nt)` 8x8 tiles over the real SoC Wishbone + Wishbone2CSR bus!
            for nt in range(2):
                for mt in range(2):
                    yield from csr_wr(0x44, 1)  # Clear EV_PENDING (`done`)
                    yield from csr_wr(0x18, ram_base + arn_off + layer.in_arena_off + (mt * 8) * 16)
                    yield from csr_wr(0x1C, ram_base + pkg_off + hdr.weights_offset + nt * (8 * 16))
                    yield from csr_wr(0x20, ram_base + pkg_off + hdr.epilogue_offset + (nt * 8) * 12)
                    yield from csr_wr(0x24, ram_base + arn_off + layer.out_arena_off + (mt * 8) * 16 + nt * 8)
                    yield from csr_wr(0x0C, 1)  # CTRL_START pulse

                    status = 0
                    for _ in range(400):
                        for _ in range(8):
                            yield
                        status = (yield from csr_rd(0x10))
                        if (status & 0x2) and not (status & 0x1):
                            break
                    self.assertEqual(status & 0x2, 0x2)  # STATUS_DONE
                    self.assertEqual(status & 0xC, 0x0)  # Zero DMA/CFG errors
                    self.assertGreater((yield from csr_rd(0x38)), 0)  # PERF_CYCLES > 0
                    # Verify EventManager latched rising edge of `done` (`EV_PENDING` at 0x44)!
                    self.assertEqual((yield from csr_rd(0x44)) & 0x1, 1)

            # Read back the 256-byte `[16, 16]` output matrix over Wishbone from SoC `main_ram`!
            out_bytes = bytearray()
            for w_idx in range(256 // 4):
                w_val = (yield from wb.read((ram_base + arn_off + layer.out_arena_off) // 4 + w_idx))
                out_bytes.extend(int(w_val).to_bytes(4, "little"))

            got_out = np.frombuffer(bytes(out_bytes), dtype=np.int8).reshape(16, 16)
            np.testing.assert_array_equal(got_out, golden_out)

            # Verify hardware SchedulerCSR (`pending`, `pending_set`, `pending_delta`, `table_base`, `status`)!
            # Offsets after `engine` (0x00..0x3C) and `ev` (0x40..0x48): `sched` starts at 0x4C.
            self.assertEqual((yield from csr_rd(0x4C)), 0)
            yield from csr_wr(0x50, 2)               # pending_set = 2
            self.assertEqual((yield from csr_rd(0x4C)), 2)
            yield from csr_wr(0x54, 3)               # pending_delta = +3 -> 5
            self.assertEqual((yield from csr_rd(0x4C)), 5)
            yield from csr_wr(0x54, (-2) & 0xFFFFFFFF)  # pending_delta = -2 -> 3
            self.assertEqual((yield from csr_rd(0x4C)), 3)
            yield from csr_wr(0x54, (-10) & 0xFFFFFFFF) # underflow clamps cleanly to 0!
            self.assertEqual((yield from csr_rd(0x4C)), 0)
            yield from csr_wr(0x58, 0x40040000)      # table_base
            self.assertEqual((yield from csr_rd(0x58)), 0x40040000)
            yield from csr_wr(0x5C, 0x00050201)      # status
            self.assertEqual((yield from csr_rd(0x5C)), 0x00050201)

        run_simulation(soc, tb())

    def test_02_xc7k70t_soc_elaboration_bios_and_baremetal_fw_build(self):
        """Elaborate XC7K70T DDR2 SoC + BIOS + build model-agnostic `litexnn_scheduler_fw.bin`."""
        from litexnn.bench.loader import DDRMemoryStager, export_sdcard_bundle
        from litexnn.software import build_scheduler_firmware

        os.makedirs("/tmp/opencode/litexnn", exist_ok=True)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode/litexnn") as tmp:
            soc_out = Path(tmp) / "soc_xc7k70t"
            fw_work = Path(tmp) / "fw_work"
            sd_out  = Path(tmp) / "sdcard_bundle"

            env = os.environ.copy()
            env["PATH"] = f"/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"

            subprocess.run(
                [
                    sys.executable,
                    str(_TARGET_PATH),
                    "--ddram-width=32",
                    "--build",
                    "--no-compile-gateware",
                    "--output-dir",
                    str(soc_out),
                ],
                env=env,
                check=True,
            )

            csr_h = (soc_out / "software" / "include" / "generated" / "csr.h").read_text(encoding="utf-8")
            soc_h = (soc_out / "software" / "include" / "generated" / "soc.h").read_text(encoding="utf-8")
            self.assertIn("CSR_LITEXNN_ENGINE_CAPS0_ADDR", csr_h)
            self.assertIn("CSR_LITEXNN_SCHED_PENDING_ADDR", csr_h)
            self.assertIn("litexnn_sched_pending_delta_write", csr_h)
            self.assertIn("litexnn_engine_caps0_read", csr_h)
            self.assertIn("#define LITEXNN_DMA_NATIVE", soc_h)

            fw_res = build_scheduler_firmware(soc_build_dir=soc_out, output_dir=fw_work)
            self.assertTrue(Path(fw_res["bin_path"]).is_file())
            self.assertGreater(fw_res["bin_bytes"], 4096)
            self.assertLess(fw_res["bin_bytes"], 131072)

            # Verify SDCard boot.json staging exporter.
            stager = DDRMemoryStager()
            stager.stage_bytes("dummy_pkg", b"\x00" * 128)
            manifest = export_sdcard_bundle(
                sd_out,
                Path(fw_res["bin_path"]).read_bytes(),
                stager.named_segments,
            )
            self.assertTrue(manifest.is_file())
            self.assertTrue((sd_out / "boot.bin").is_file())

            # Verify scheduler global `g_sched` in `litexnn_scheduler_fw.elf` sits in `main_ram` & 64B-aligned!
            nm_out = subprocess.check_output(
                ["/usr/bin/riscv64-unknown-elf-nm", fw_res["elf_path"]],
                text=True,
            )
            g_sched_addr = None
            for line in nm_out.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[2] == "g_sched":
                    g_sched_addr = int(parts[0], 16)
            self.assertIsNotNone(g_sched_addr, f"Missing g_sched in {fw_res['elf_path']}")
            self.assertGreaterEqual(g_sched_addr, 0x40000000)
            self.assertEqual(g_sched_addr % 64, 0)


if __name__ == "__main__":
    unittest.main()
