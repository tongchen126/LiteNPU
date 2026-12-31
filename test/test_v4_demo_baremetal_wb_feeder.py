#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical v4 verification for bare-metal external Wishbone feeder & model package tools."""

from __future__ import annotations

from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_MAGIC,
    DType,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import parse_package

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _tool_env() -> dict[str, str]:
    return get_tool_env(include_vivado=False)


def _write_csr_csv(path: Path, features_expr: str, feature_mask: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "constant,litenpu_tile_m,8,,\n"
        "constant,litenpu_tile_n,8,,\n"
        "constant,litenpu_tile_k,8,,\n"
        "constant,litenpu_simd_k,4,,\n"
        "constant,litenpu_lanes_n,4,,\n"
        "constant,litenpu_dma_bus_width,32,,\n"
        f"constant,litenpu_feature_mask,{int(feature_mask)},,\n"
        f"constant,litenpu_features_expr,{features_expr},,\n",
        encoding="utf-8",
    )


def _parse_c_byte_array(header_text: str, symbol: str) -> bytes:
    pattern = re.compile(
        rf"static\s+const\s+uint8_t\s+{re.escape(symbol)}\[(\d+)\][^{{]*\{{(.*?)\}};",
        re.DOTALL,
    )
    match = pattern.search(header_text)
    if match is None:
        raise AssertionError(f"C array `{symbol}` not found in generated header")
    declared_len = int(match.group(1))
    vals = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", match.group(2))]
    if len(vals) != declared_len:
        raise AssertionError(
            f"C array `{symbol}` length mismatch: declared={declared_len}, parsed={len(vals)}"
        )
    return bytes(vals)


class TestV4DemoBaremetalWbFeeder(unittest.TestCase):
    """End-to-end RTL simulation & packaging tests for `deploy/baremetal` Wishbone components."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("verify_3v2")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_wb_feeder_3batch_0ulp_rtl_sim(self) -> None:
        """Verify 3-batch external Wishbone master feeder RTL sim: CSR doorbell, TileEngine, 0-ULP & CRC."""
        feeder_py = _REPO_ROOT / "deploy" / "baremetal" / "fpga_img_batch_feeder.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(feeder_py),
                "--sim",
                "--batches",
                "3",
                "--batch-size",
                "2",
                "--period-cycles",
                "40",
            ],
            cwd=str(_REPO_ROOT),
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"fpga_img_batch_feeder.py --sim failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        match = re.search(
            r"\[WB-FEEDER-SIM\]\s+PASS:\s+batches=(\d+)\s+batch_size=(\d+)\s+"
            r"min_interval=(\d+)\s+\(>=40 cyc\)\s+max_wb_lat_cyc=(\d+)\s+total_cyc=(\d+)\s+"
            r"\(0-ULP \+ RTL CRC exact\)",
            proc.stdout,
        )
        self.assertIsNotNone(
            match,
            f"Expected `[WB-FEEDER-SIM] PASS` summary line in stdout:\n{proc.stdout}",
        )
        assert match is not None
        self.assertEqual(int(match.group(1)), 3)
        self.assertEqual(int(match.group(2)), 2)
        self.assertGreaterEqual(int(match.group(3)), 40)
        self.assertGreater(int(match.group(4)), 0)
        self.assertGreater(int(match.group(5)), 0)

    def test_02_default_model_pkg_gen_default_and_compile_onnx_roundtrip(self) -> None:
        """Verify `default_model_pkg.py` `gen-default` & `compile-onnx` LNOX 64B alignment & 0-ULP."""
        from demo.baremetal import default_model_pkg

        pkg_tool_py = _REPO_ROOT / "deploy" / "baremetal" / "default_model_pkg.py"
        pkg_work = self._work_root / "default_model_pkg"
        pkg_work.mkdir(parents=True, exist_ok=True)
        env = _tool_env()

        variants = [
            ("cnn", "CNN", int(HWFeature.CNN), "default_cnn_4x4x8", default_model_pkg._build_default_cnn_onnx),
            ("base", "CORE_BASE", int(HWFeature.CORE_BASE), "default_mlp_8x16", default_model_pkg._build_default_mlp_onnx),
        ]

        for tag, expr, mask, exp_model_name, model_fn in variants:
            with self.subTest(variant=tag):
                csr_csv = pkg_work / f"soc_{tag}" / "csr.csv"
                _write_csr_csv(csr_csv, expr, mask)
                hw_cfg = load_hw_config_from_dir(csr_csv)

                # 1) `gen-default` -> C header validation + 0-ULP check.
                out_header = pkg_work / f"generated_default_pkg_{tag}.h"
                gen_proc = subprocess.run(
                    [
                        sys.executable,
                        str(pkg_tool_py),
                        "gen-default",
                        "--csr-csv",
                        str(csr_csv),
                        "--out-header",
                        str(out_header),
                    ],
                    cwd=str(_REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(
                    gen_proc.returncode,
                    0,
                    f"default_model_pkg.py gen-default ({tag}) failed:\n"
                    f"STDOUT:\n{gen_proc.stdout}\nSTDERR:\n{gen_proc.stderr}",
                )
                self.assertTrue(out_header.is_file())
                hdr_text = out_header.read_text(encoding="utf-8")
                self.assertIn(f'#define DEMO_DEFAULT_MODEL_NAME       "{exp_model_name}"', hdr_text)

                pkg_bytes = _parse_c_byte_array(hdr_text, "g_default_model_pkg")
                golden_in = _parse_c_byte_array(hdr_text, "g_default_golden_in")
                golden_out = _parse_c_byte_array(hdr_text, "g_default_golden_out")
                self.assertGreater(len(pkg_bytes), 64)
                self.assertGreater(len(golden_in), 0)
                self.assertGreater(len(golden_out), 0)
                self.assertIn(f"#define DEMO_DEFAULT_PKG_BYTES        {len(pkg_bytes)}u", hdr_text)
                self.assertIn(f"#define DEMO_DEFAULT_GOLDEN_IN_BYTES  {len(golden_in)}u", hdr_text)
                self.assertIn(f"#define DEMO_DEFAULT_GOLDEN_OUT_BYTES {len(golden_out)}u", hdr_text)

                parsed_pkg = parse_package(pkg_bytes)
                self.assertEqual(parsed_pkg.header.magic, LITENPU_PKG_MAGIC)
                self.assertEqual(parsed_pkg.header.abi_version, 6)
                consts = parsed_pkg.constants
                self.assertTrue(consts.startswith(b"LCP2"))
                chdr = pp.unpack_constants_header(consts)
                self.assertEqual(chdr.version, 2)
                self.assertEqual(chdr.record_count, len(parsed_pkg.steps))
                io_records = pp.unpack_v6_io_records(
                    consts[chdr.io_records_offset:chdr.io_records_offset + chdr.io_records_size]
                )
                self.assertEqual(len(io_records), parsed_pkg.plan_header.num_io)
                in_rec = next(
                    r for r in io_records
                    if r.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
                )

                emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
                self.assertEqual(int(emu.header.abi_version), 6)
                self.assertEqual(int(emu.header.input_dtype), int(in_rec.dtype))
                in_dt = np.uint8 if int(in_rec.dtype) == int(DType.UINT8) else np.int8
                emu_out = np.ascontiguousarray(
                    emu.run(np.frombuffer(golden_in, dtype=in_dt))
                ).view(np.uint8).tobytes()
                self.assertEqual(emu_out, golden_out, f"gen-default ({tag}) 0-ULP mismatch")

                # 2) `compile-onnx` -> `model_payload.bin` header magic 0x4C4E4F58, 64B alignment & 0-ULP.
                onnx_path = pkg_work / f"model_{tag}.onnx"
                onnx.save(model_fn(), str(onnx_path))

                out_payload = pkg_work / f"model_payload_{tag}.bin"
                out_pkg = pkg_work / f"model_pkg_{tag}.bin"
                comp_proc = subprocess.run(
                    [
                        sys.executable,
                        str(pkg_tool_py),
                        "compile-onnx",
                        "--onnx",
                        str(onnx_path),
                        "--csr-csv",
                        str(csr_csv),
                        "--out-payload",
                        str(out_payload),
                        "--out-pkg",
                        str(out_pkg),
                    ],
                    cwd=str(_REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(
                    comp_proc.returncode,
                    0,
                    f"default_model_pkg.py compile-onnx ({tag}) failed:\n"
                    f"STDOUT:\n{comp_proc.stdout}\nSTDERR:\n{comp_proc.stderr}",
                )
                self.assertTrue(out_payload.is_file())
                self.assertTrue(out_pkg.is_file())

                payload = out_payload.read_bytes()
                self.assertGreaterEqual(len(payload), 64)
                self.assertEqual(len(payload) % LITENPU_ALIGN_BYTES, 0)

                (
                    magic,
                    version,
                    pkg_off,
                    pkg_len,
                    in_off,
                    in_len,
                    out_off,
                    out_len,
                    name_raw,
                ) = struct.unpack("<IIIIIIII32s", payload[:64])

                self.assertEqual(magic, 0x4C4E4F58)
                self.assertEqual(version, 1)
                self.assertEqual(pkg_off % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(in_off % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(out_off % LITENPU_ALIGN_BYTES, 0)
                self.assertGreaterEqual(pkg_off, 64)
                self.assertGreater(pkg_len, 0)
                self.assertGreater(in_len, 0)
                self.assertGreater(out_len, 0)
                self.assertGreaterEqual(in_off, pkg_off + pkg_len)
                self.assertGreaterEqual(out_off, in_off + in_len)
                self.assertGreaterEqual(len(payload), out_off + out_len)
                self.assertEqual(name_raw.split(b"\x00", 1)[0].decode("utf-8"), onnx_path.stem)

                pay_pkg = payload[pkg_off:pkg_off + pkg_len]
                pay_in = payload[in_off:in_off + in_len]
                pay_out = payload[out_off:out_off + out_len]
                self.assertEqual(pay_pkg, out_pkg.read_bytes())

                pay_parsed = parse_package(pay_pkg)
                self.assertEqual(pay_parsed.header.magic, LITENPU_PKG_MAGIC)
                self.assertEqual(pay_parsed.header.abi_version, 6)
                pay_chdr = pp.unpack_constants_header(pay_parsed.constants)
                pay_io = pp.unpack_v6_io_records(
                    pay_parsed.constants[
                        pay_chdr.io_records_offset:pay_chdr.io_records_offset + pay_chdr.io_records_size
                    ]
                )
                self.assertEqual(len(pay_io), pay_parsed.plan_header.num_io)
                pay_in_rec = next(
                    r for r in pay_io
                    if r.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
                )
                pay_emu = GoldenTileEmulator(pay_pkg, hw_config=hw_cfg)
                self.assertEqual(int(pay_emu.header.input_dtype), int(pay_in_rec.dtype))
                pay_in_dt = np.uint8 if int(pay_in_rec.dtype) == int(DType.UINT8) else np.int8
                pay_emu_out = np.ascontiguousarray(
                    pay_emu.run(np.frombuffer(pay_in, dtype=pay_in_dt))
                ).view(np.uint8).tobytes()
                self.assertEqual(pay_emu_out, pay_out, f"compile-onnx ({tag}) 0-ULP mismatch")

                # 3) `.pkg.bin` pass-through round-trip via `compile-onnx`.
                out_payload_pkg = pkg_work / f"model_payload_{tag}_from_pkg.bin"
                pkg_proc = subprocess.run(
                    [
                        sys.executable,
                        str(pkg_tool_py),
                        "compile-onnx",
                        "--onnx",
                        str(out_pkg),
                        "--csr-csv",
                        str(csr_csv),
                        "--out-payload",
                        str(out_payload_pkg),
                    ],
                    cwd=str(_REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(pkg_proc.returncode, 0, pkg_proc.stderr)
                pkg_payload = out_payload_pkg.read_bytes()
                self.assertEqual(pkg_payload[64:], payload[64:])

    def test_03_hw_wishbone_doorbell_mode3b_0ulp_sim(self) -> None:
        """Verify existing Mode 3b CPU-less pure-hardware Wishbone doorbell demo passes 0-ULP."""
        doorbell_py = _REPO_ROOT / "deploy" / "baremetal" / "hw_wishbone_doorbell_demo.py"
        proc = subprocess.run(
            [sys.executable, str(doorbell_py), "--sim", "--max-cycles", "600"],
            cwd=str(_REPO_ROOT),
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"hw_wishbone_doorbell_demo.py --sim failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        match = re.search(
            r"\[Mode3b-WB\]\s+SIM PASS:\s+cycles=(\d+)\s+\(<600\),\s+"
            r"completed_seq=1,\s+irq_after_clear=0,\s+max_ulp=0\s+\(0-ULP bit-exact\)",
            proc.stdout,
        )
        self.assertIsNotNone(
            match,
            f"Expected `[Mode3b-WB] SIM PASS` summary line in stdout:\n{proc.stdout}",
        )
        assert match is not None
        self.assertLess(int(match.group(1)), 600)

    def test_04_wb_feeder_v2_bidirectional_irq_and_pingpong_rtl_sim(self) -> None:
        """Verify v2 bidirectional IRQ + Slot 0/1 Ping-Pong double-buffering 0-ULP & RTL CRC."""
        feeder_py = _REPO_ROOT / "deploy" / "baremetal" / "fpga_img_batch_feeder.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(feeder_py),
                "--sim",
                "--pingpong",
                "--batches",
                "4",
                "--batch-size",
                "2",
                "--period-cycles",
                "20",
            ],
            cwd=str(_REPO_ROOT),
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"fpga_img_batch_feeder.py --sim --pingpong failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        m_v1 = re.search(
            r"\[WB-FEEDER-SIM\]\s+PASS:\s+batches=(\d+)\s+batch_size=(\d+)\s+"
            r"min_interval=(\d+)\s+\(>=20 cyc\)\s+max_wb_lat_cyc=(\d+)\s+total_cyc=(\d+)\s+"
            r"\(0-ULP \+ RTL CRC exact\)",
            proc.stdout,
        )
        self.assertIsNotNone(
            m_v1,
            f"Expected `[WB-FEEDER-SIM] PASS` summary line in stdout:\n{proc.stdout}",
        )
        assert m_v1 is not None
        self.assertEqual(int(m_v1.group(1)), 4)
        self.assertEqual(int(m_v1.group(2)), 2)
        self.assertGreaterEqual(int(m_v1.group(3)), 20)

        m_v2 = re.search(
            r"\[WB-FEEDER-SIM-V2\]\s+PASS:\s+pingpong=1\s+irq_events=(\d+)\s+"
            r"done_irqs=(\d+)\s+slots=\[0,\s*1,\s*0,\s*1\]",
            proc.stdout,
        )
        self.assertIsNotNone(
            m_v2,
            f"Expected `[WB-FEEDER-SIM-V2] PASS` summary line in stdout:\n{proc.stdout}",
        )
        assert m_v2 is not None
        self.assertEqual(int(m_v2.group(1)), 4)
        self.assertEqual(int(m_v2.group(2)), 4)

    def test_05_npu_bridge_v2_csr_offsets_irq_and_precedence(self) -> None:
        """Verify v1 CSR offsets stay fixed, v2 CSRs append cleanly, and IRQ/ack precedence holds."""
        from migen import ClockDomain, run_simulation
        from litex.build.generic_platform import GenericPlatform
        from litex.soc.integration.soc_core import SoCCore
        from demo.baremetal.fpga_img_batch_feeder import NPUBatchBridgeCSR, add_fpga_img_batch_feeder

        # 1) Verify v1 CSR layout stability & appended v2 CSRs.
        bridge = NPUBatchBridgeCSR(default_batch_size=4, default_period_cycles=100)
        csr_names = [c.name for c in bridge.get_csrs()]
        expected_v1 = [
            "svc_ctrl",
            "in_buf_addr",
            "out_buf_addr",
            "doorbell_wb_addr",
            "sample_in_bytes",
            "sample_out_bytes",
            "batch_size",
            "period_cycles",
            "done_seq",
            "doorbell_seq",
            "feeder_state",
            "batches_completed",
            "last_batch_lat_cycles",
            "last_result_checksum",
            "last_sample0_word0",
        ]
        self.assertEqual(csr_names[:len(expected_v1)], expected_v1)
        self.assertEqual(
            csr_names[len(expected_v1):],
            [
                "in_buf_addr1",
                "out_buf_addr1",
                "done_irq_ack",
                "slot_status",
                "ev_status",
                "ev_pending",
                "ev_enable",
            ],
        )

        # 2) Verify `soft_reset` & same-cycle `done_seq` vs `done_irq_ack` precedence + `ev.irq`.
        def tb_precedence():
            yield bridge.ev.enable.storage.eq(1)
            yield
            # Same-cycle done_seq=1 + done_irq_ack=1 -> new completion wins (done_irq=1).
            yield bridge.done_seq.storage.eq(1)
            yield bridge.done_seq.re.eq(1)
            yield bridge.done_irq_ack.storage.eq(1)
            yield bridge.done_irq_ack.re.eq(1)
            yield
            yield bridge.done_seq.re.eq(0)
            yield bridge.done_irq_ack.re.eq(0)
            yield
            self.assertEqual(int((yield bridge.done_pulse)), 1)
            self.assertEqual(int((yield bridge.done_irq)), 1)
            yield
            self.assertEqual(int((yield bridge.done_pulse)), 0)
            self.assertEqual(int((yield bridge.done_irq)), 1)

            # Same-cycle soft_reset=1 + done_seq=2 -> soft_reset clears done_irq.
            yield bridge.svc_ctrl.storage.eq(1 << 2)
            yield bridge.done_seq.storage.eq(2)
            yield bridge.done_seq.re.eq(1)
            yield
            yield bridge.done_seq.re.eq(0)
            yield bridge.svc_ctrl.storage.eq(0)
            yield
            self.assertEqual(int((yield bridge.done_irq)), 0)

            # Incoming doorbell pulse latches bridge.ev.doorbell.pending cleanly.
            yield bridge.doorbell_seq.storage.eq(1)
            yield bridge.doorbell_seq.re.eq(1)
            yield
            yield bridge.doorbell_seq.re.eq(0)
            yield
            self.assertEqual(int((yield bridge.ev.doorbell.pending)), 1)

        run_simulation(bridge, tb_precedence())

        # 3) Verify `add_fpga_img_batch_feeder` registers `npu_bridge` IRQ when `soc.irq.enabled`.
        class _DummyIrqSoC(SoCCore):
            def __init__(self) -> None:
                self.cd_sys = ClockDomain()
                SoCCore.__init__(
                    self,
                    GenericPlatform("sim", [], []),
                    clk_freq=int(100e6),
                    cpu_type=None,
                    csr_data_width=32,
                    integrated_main_ram_size=0x1000,
                    with_uart=False,
                    with_timer=False,
                )
                self.irq.enable()
                add_fpga_img_batch_feeder(self, batch_size=2, period_cycles=20)

        irq_soc = _DummyIrqSoC()
        irq_soc.finalize()
        self.assertIn("npu_bridge", irq_soc.irq.locs)

    def test_06_feeder_soft_reset_stalled_wb(self) -> None:
        """Verify `FPGAImageBatchFeeder` soft_reset under WB stalls, edge cases & fixed `main.c` reset sequence."""
        from migen import Module, run_simulation
        from demo.baremetal.fpga_img_batch_feeder import (
            FPGAImageBatchFeeder,
            NPUBatchBridgeCSR,
            compute_rtl_batch_checksum,
            synthetic_image_word,
        )

        in_base, out_base, db_base = 0x00001000, 0x00002000, 0x0000F000
        in_w, out_w, db_w = in_base >> 2, out_base >> 2, db_base >> 2

        class _FeederTB(Module):
            def __init__(self) -> None:
                self.submodules.bridge = NPUBatchBridgeCSR(default_batch_size=1, default_period_cycles=4)
                self.submodules.feeder = FPGAImageBatchFeeder(self.bridge, bus_addr_width=30)

        def _snap_wb(dut: _FeederTB) -> tuple[int, ...]:
            wb = dut.feeder.wb
            return (
                int((yield wb.cyc)),
                int((yield wb.stb)),
                int((yield wb.we)),
                int((yield wb.sel)),
                int((yield wb.adr)),
                int((yield wb.dat_w)),
            )

        def _clear_irq(b: NPUBatchBridgeCSR):
            yield b.ev.pending.wr_data.eq(1)
            yield b.ev.pending.wr_stb.eq(1)
            yield
            yield b.ev.pending.wr_stb.eq(0)
            yield

        def _init_csrs(dut: _FeederTB):
            b = dut.bridge
            yield b.svc_ctrl.storage.eq(0)
            yield b.in_buf_addr.storage.eq(in_base)
            yield b.out_buf_addr.storage.eq(out_base)
            yield b.doorbell_wb_addr.storage.eq(db_base)
            yield b.sample_in_bytes.storage.eq(8)
            yield b.sample_out_bytes.storage.eq(8)
            yield b.batch_size.storage.eq(1)
            yield b.period_cycles.storage.eq(4)
            yield b.done_seq.storage.eq(0)
            yield b.done_seq.re.eq(0)
            yield b.doorbell_seq.storage.eq(0)
            yield b.doorbell_seq.re.eq(0)
            yield b.done_irq_ack.storage.eq(0)
            yield b.done_irq_ack.re.eq(0)
            yield b.ev.enable.storage.eq(1)
            yield b.ev.pending.wr_data.eq(0)
            yield b.ev.pending.wr_stb.eq(0)
            yield dut.feeder.wb.ack.eq(0)
            yield dut.feeder.wb.dat_r.eq(0)
            yield

        def _wb_step(dut: _FeederTB, mem: dict[int, int], cycles: list[int], db_word: int = db_w):
            wb, b = dut.feeder.wb, dut.bridge
            cyc = int((yield wb.cyc))
            stb = int((yield wb.stb))
            we  = int((yield wb.we))
            adr = int((yield wb.adr))
            dat_w = int((yield wb.dat_w))
            if cyc and stb:
                yield wb.ack.eq(1)
                if we:
                    if adr == db_word:
                        yield b.doorbell_seq.storage.eq(dat_w)
                        yield b.doorbell_seq.re.eq(1)
                    else:
                        mem[adr] = dat_w
                else:
                    yield wb.dat_r.eq(mem.get(adr, 0))
                yield
                yield wb.ack.eq(0)
                yield b.doorbell_seq.re.eq(0)
                yield
                cycles[0] += 2
            else:
                yield wb.ack.eq(0)
                yield b.doorbell_seq.re.eq(0)
                yield
                cycles[0] += 1

        def _assert_reset_clean(dut: _FeederTB, tag: str):
            b, f = dut.bridge, dut.feeder
            self.assertEqual(int((yield b.feeder_state.status)), f.STATE_IDLE, tag)
            self.assertEqual(int((yield f.wb.cyc)), 0, tag)
            self.assertEqual(int((yield f.wb.stb)), 0, tag)
            self.assertEqual(int((yield b.batches_completed.status)), 0, tag)
            self.assertEqual(int((yield b.last_batch_lat_cycles.status)), 0, tag)
            self.assertEqual(int((yield b.last_result_checksum.status)), 0, tag)
            self.assertEqual(int((yield b.last_sample0_word0.status)), 0, tag)
            self.assertEqual(int((yield b.feeder_active_slot)), 0, tag)
            self.assertEqual(int((yield b.done_irq)), 0, tag)
            self.assertEqual(int((yield b.feeder_done_ack)), 0, tag)

        def _run_batch(
            dut: _FeederTB,
            mem: dict[int, int],
            out_words: list[int],
            cycles: list[int],
            in_word_base: int = in_w,
            out_word_base: int = out_w,
            db_word: int = db_w,
            exp_seq: int = 1,
            exp_completed: int = 1,
        ):
            b, f = dut.bridge, dut.feeder
            for idx, val in enumerate(out_words):
                mem[out_word_base + idx] = val
            self.assertEqual(int((yield b.feeder_state.status)), f.STATE_IDLE)
            yield b.svc_ctrl.storage.eq(1)
            yield
            cycles[0] += 1
            for _ in range(30):
                if int((yield b.feeder_state.status)) == f.STATE_WAIT_DONE:
                    break
                yield from _wb_step(dut, mem, cycles, db_word=db_word)
            self.assertEqual(int((yield b.feeder_state.status)), f.STATE_WAIT_DONE)
            self.assertEqual(int((yield b.doorbell_seq.storage)), exp_seq)
            for idx in range(2):
                self.assertEqual(mem[in_word_base + idx], synthetic_image_word(exp_seq, idx))
            yield b.done_seq.storage.eq(exp_seq)
            yield b.done_seq.re.eq(1)
            yield
            yield b.done_seq.re.eq(0)
            yield b.svc_ctrl.storage.eq(0)
            yield
            cycles[0] += 2
            for _ in range(30):
                if int((yield b.feeder_state.status)) == f.STATE_IDLE:
                    break
                yield from _wb_step(dut, mem, cycles, db_word=db_word)
            self.assertEqual(int((yield b.feeder_state.status)), f.STATE_IDLE)
            self.assertEqual(int((yield b.batches_completed.status)), exp_completed)
            self.assertEqual(int((yield b.last_result_checksum.status)), compute_rtl_batch_checksum(out_words))
            self.assertEqual(int((yield b.last_sample0_word0.status)), out_words[0])

        def _run_stalled_reset_case(target_name: str, same_cycle_ack: bool) -> None:
            dut = _FeederTB()
            b, f = dut.bridge, dut.feeder
            mem: dict[int, int] = {}
            cycles = [0]
            target_code = {
                "WRITE_IN": f.STATE_WRITE_IN,
                "RING_CSR": f.STATE_RING_CSR,
                "READ_OUT": f.STATE_READ_OUT,
                "WAIT_DONE": f.STATE_WAIT_DONE,
                "WAIT_INTERVAL": f.STATE_WAIT_5S,
            }[target_name]

            def tb():
                yield from _init_csrs(dut)
                cycles[0] += 1
                yield from _run_batch(dut, mem, [0xA1A2A3A4, 0xB1B2B3B4], cycles, exp_seq=1, exp_completed=1)
                yield b.doorbell_seq.storage.eq(0)
                yield from _clear_irq(b)
                cycles[0] += 2

                yield b.svc_ctrl.storage.eq(1)
                yield
                cycles[0] += 1
                for _ in range(40):
                    st = int((yield b.feeder_state.status))
                    if st == target_code:
                        break
                    if st == f.STATE_WAIT_DONE:
                        yield b.done_seq.storage.eq(2)
                        yield b.done_seq.re.eq(1)
                        yield
                        yield b.done_seq.re.eq(0)
                        yield
                        cycles[0] += 2
                    else:
                        yield from _wb_step(dut, mem, cycles)
                self.assertEqual(int((yield b.feeder_state.status)), target_code)

                if target_name in ("WRITE_IN", "RING_CSR", "READ_OUT"):
                    snap0 = yield from _snap_wb(dut)
                    self.assertEqual((snap0[0], snap0[1]), (1, 1))
                    if same_cycle_ack:
                        yield b.svc_ctrl.storage.eq(4)
                        if target_name == "RING_CSR":
                            yield b.doorbell_seq.storage.eq(snap0[5])
                            yield b.doorbell_seq.re.eq(1)
                        yield f.wb.ack.eq(1)
                        yield
                        yield b.svc_ctrl.storage.eq(0)
                        yield f.wb.ack.eq(0)
                        yield b.doorbell_seq.re.eq(0)
                        yield
                        cycles[0] += 2
                    else:
                        yield b.svc_ctrl.storage.eq(4)
                        yield f.wb.ack.eq(0)
                        yield
                        cycles[0] += 1
                        self.assertEqual((yield from _snap_wb(dut)), snap0)
                        self.assertEqual(int((yield b.feeder_state.status)), target_code)
                        yield b.svc_ctrl.storage.eq(0)
                        for _ in range(3):
                            yield
                            cycles[0] += 1
                            self.assertEqual((yield from _snap_wb(dut)), snap0)
                            self.assertEqual(int((yield b.feeder_state.status)), target_code)
                        yield from _wb_step(dut, mem, cycles)
                        yield
                        cycles[0] += 1
                else:
                    yield b.svc_ctrl.storage.eq(4)
                    yield
                    yield b.svc_ctrl.storage.eq(0)
                    yield
                    cycles[0] += 2

                yield from _assert_reset_clean(dut, f"{target_name}_same_ack={same_cycle_ack}")
                yield b.done_seq.storage.eq(0)
                yield b.doorbell_seq.storage.eq(0)
                yield from _clear_irq(b)
                cycles[0] += 2
                yield from _run_batch(dut, mem, [0xCAFEBABE, 0xDEADBEEF], cycles, exp_seq=1, exp_completed=1)

            run_simulation(dut, tb())
            self.assertLess(cycles[0], 200)

        # 1. Stalled wb.ack=0 + same-cycle wb.ack=1 + non-WB immediate resets.
        for st_name in ("WRITE_IN", "RING_CSR", "READ_OUT", "WAIT_DONE", "WAIT_INTERVAL"):
            with self.subTest(case=f"{st_name}_stall"):
                _run_stalled_reset_case(st_name, same_cycle_ack=False)
        for st_name in ("WRITE_IN", "RING_CSR", "READ_OUT"):
            with self.subTest(case=f"{st_name}_same_cycle_ack"):
                _run_stalled_reset_case(st_name, same_cycle_ack=True)

        # 2. Same-cycle done_seq == cur_seq & soft_reset == 1 in WAIT_DONE.
        with self.subTest(case="WAIT_DONE_same_cycle_done_seq_and_soft_reset"):
            dut = _FeederTB()
            b, f = dut.bridge, dut.feeder
            mem: dict[int, int] = {}
            cycles = [0]

            def tb_wd():
                yield from _init_csrs(dut)
                yield b.svc_ctrl.storage.eq(1)
                yield
                cycles[0] += 2
                for _ in range(30):
                    if int((yield b.feeder_state.status)) == f.STATE_WAIT_DONE:
                        break
                    yield from _wb_step(dut, mem, cycles)
                self.assertEqual(int((yield b.feeder_state.status)), f.STATE_WAIT_DONE)
                yield b.done_seq.storage.eq(1)
                yield b.done_seq.re.eq(1)
                yield b.svc_ctrl.storage.eq(4)
                yield
                yield b.done_seq.re.eq(0)
                yield b.svc_ctrl.storage.eq(0)
                yield
                cycles[0] += 2
                yield from _assert_reset_clean(dut, "wait_done_same_cycle")
                yield b.done_seq.storage.eq(0)
                yield b.doorbell_seq.storage.eq(0)
                yield from _run_batch(dut, mem, [0x12345678, 0x9ABCDEF0], cycles, exp_seq=1, exp_completed=1)

            run_simulation(dut, tb_wd())
            self.assertLess(cycles[0], 200)

        # 3. Fixed `deploy/baremetal/main.c` reset sequence during stalled RING_CSR and stalled WRITE_IN.
        for stall_state in ("RING_CSR", "WRITE_IN"):
            with self.subTest(case=f"main_c_reset_during_{stall_state}"):
                dut = _FeederTB()
                b, f = dut.bridge, dut.feeder
                mem: dict[int, int] = {}
                cycles = [0]
                target_code = f.STATE_RING_CSR if stall_state == "RING_CSR" else f.STATE_WRITE_IN
                new_in, new_out = 0x00004000, 0x00005000

                def tb_main_c():
                    yield from _init_csrs(dut)
                    yield b.svc_ctrl.storage.eq(1)
                    yield
                    cycles[0] += 2
                    for _ in range(30):
                        if int((yield b.feeder_state.status)) == target_code:
                            break
                        yield from _wb_step(dut, mem, cycles)
                    self.assertEqual(int((yield b.feeder_state.status)), target_code)
                    snap0 = yield from _snap_wb(dut)

                    # Step A (`main.c`): hold svc_ctrl=4 while polling feeder_state != 0.
                    yield b.svc_ctrl.storage.eq(4)
                    for _ in range(3):
                        yield
                        cycles[0] += 1
                        self.assertNotEqual(int((yield b.feeder_state.status)), f.STATE_IDLE)
                        self.assertEqual((yield from _snap_wb(dut)), snap0)

                    # In-flight WB beat acks while soft_reset=1 is still held; no mid-cycle adr mutation.
                    yield from _wb_step(dut, mem, cycles)
                    self.assertEqual(int((yield b.feeder_state.status)), f.STATE_IDLE)

                    # Step B (`main.c`): only AFTER feeder_state == 0, deassert svc_ctrl=0, clear seq/pending, reprogram.
                    yield b.svc_ctrl.storage.eq(0)
                    yield b.done_seq.storage.eq(0)
                    yield b.doorbell_seq.storage.eq(0)
                    yield b.in_buf_addr.storage.eq(new_in)
                    yield b.out_buf_addr.storage.eq(new_out)
                    yield b.doorbell_wb_addr.storage.eq(db_base)
                    yield from _clear_irq(b)
                    cycles[0] += 2

                    # Idle stability check: zero phantom doorbell / irq / wb activity.
                    for _ in range(3):
                        yield
                        cycles[0] += 1
                        self.assertEqual(int((yield b.doorbell_seq.storage)), 0)
                        self.assertEqual(int((yield b.ev.doorbell.pending)), 0)
                        self.assertEqual(int((yield b.ev.irq)), 0)
                        yield from _assert_reset_clean(dut, f"post_{stall_state}_idle")

                    # Follow-up batch at newly programmed addresses completes cleanly.
                    yield from _run_batch(
                        dut, mem, [0x0BADF00D, 0xFEEDFACE], cycles,
                        in_word_base=(new_in >> 2), out_word_base=(new_out >> 2),
                        exp_seq=1, exp_completed=1,
                    )

                run_simulation(dut, tb_main_c())
                self.assertLess(cycles[0], 200)


if __name__ == "__main__":
    unittest.main()
