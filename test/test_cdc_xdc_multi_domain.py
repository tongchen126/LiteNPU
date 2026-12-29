#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Focused synthetic-Verilog tests for multi-domain CDC XDC generation.

The target helper is loaded by path (`runpy`) so this downstream test never imports `targets/`.
All fixtures are small pure-text Verilog snippets; no migen simulation or vendor IP is needed.
"""

from __future__ import annotations

import hashlib
import runpy
import tempfile
import unittest
from pathlib import Path

from litenpu.common import get_build_dir


_REPO_ROOT = Path(__file__).resolve().parent.parent
_CDC_PATH = _REPO_ROOT / "targets" / "_cdc_xdc.py"
_CDC = runpy.run_path(str(_CDC_PATH))

_parse_generated_cdc_cells = _CDC["_parse_generated_cdc_cells"]
_parse_async_fifo_memories = _CDC["_parse_async_fifo_memories"]
_build_npu_cdc_xdc_lines = _CDC["_build_npu_cdc_xdc_lines"]
_rewrite_npu_mr_ff_false_path = _CDC["_rewrite_npu_mr_ff_false_path"]
_rewrite_pcie_clock_groups = _CDC["_rewrite_pcie_clock_groups"]
_install_target_cdc_xdc = _CDC["_install_target_cdc_xdc"]
_cdc_clock_domain = _CDC["_cdc_clock_domain"]
_CdcClockConfig = _CDC["_CdcClockConfig"]

# SHA-256 of the legacy sys/npu-only constraint output (including the monotonic lifetime telemetry
# snapshot registers `snap_wptr_hold`/`sys_perf_wptr` and `snap_total_*_hold`/`sys_total_*`).
_LEGACY_GOLDEN_SHA256 = "fe00363dcd5cfe4d960a6483e6c3e3cfe90d963c4870d48c3f9b4f9776711c50"

_WORK_ROOT = get_build_dir("test_cdc_xdc_multi_domain")


# Synthetic Verilog Fixture Helpers -----------------------------------------------------------------

def _decl(name: str, width: int) -> str:
    if width == 1:
        return f"reg {name};"
    return f"reg [{width - 1}:0] {name};"


def _make_core_regs(prefix: str):
    regs = []
    for i in range(16):
        regs.append((f"{prefix}engine_cdc_sys_cfg{i}", 32, "sys"))
        regs.append((f"{prefix}engine_cdc_npu_cfg{i}", 32, "npu"))
    fwd_src = [
        ("fwd_wptr_hold", 32), ("fwd_rbase_hold", 32), ("fwd_rovf_hold", 1),
        ("fwd_rord_hold", 8), ("fwd_rord_ovf_hold", 1), ("fwd_wd_hold", 32),
        ("fwd_bwe_hold", 1), ("fwd_bidx_hold", 4), ("fwd_bval_hold", 32),
    ]
    fwd_dst = [
        ("npu_wptr_reg", 32), ("npu_rbase_reg", 32), ("npu_rovf_reg", 1),
        ("npu_rord_reg", 8), ("npu_rord_ovf_reg", 1), ("npu_wd_reg", 32),
        ("npu_bwe_pulse", 1), ("npu_bidx_reg", 4), ("npu_bdat_reg", 32),
    ]
    for name, width in fwd_src:
        regs.append((f"{prefix}engine_{name}", width, "sys"))
    for name, width in fwd_dst:
        regs.append((f"{prefix}engine_{name}", width, "npu"))
    snap_src = [
        ("snap_rptr_hold", 32), ("snap_seq_hold", 32), ("snap_eidx_hold", 32),
        ("snap_ecnt_hold", 16), ("snap_sts_hold", 6), ("snap_cyc_hold", 32),
        ("snap_stl_hold", 32), ("snap_wptr_hold", 32),
        ("snap_total_busy_lo_hold", 32), ("snap_total_busy_hi_hold", 32),
        ("snap_total_stall_lo_hold", 32), ("snap_total_stall_hi_hold", 32),
    ]
    snap_dst = [
        ("sys_rptr", 32), ("sys_completed_seq", 32), ("sys_err_idx", 32),
        ("sys_err_cnt", 16), ("sys_cmdq_busy_snap", 1), ("sys_cmdq_err", 1),
        ("sys_cmdq_derr", 1), ("sys_cmdq_cerr", 1), ("sys_cmdq_terr", 1),
        ("sys_cmdq_cyc", 32), ("sys_cmdq_stl", 32), ("sys_perf_wptr", 32),
        ("sys_total_busy_lo", 32), ("sys_total_busy_hi", 32),
        ("sys_total_stall_lo", 32), ("sys_total_stall_hi", 32),
    ]
    for name, width in snap_src:
        regs.append((f"{prefix}engine_{name}", width, "npu"))
    for name, width in snap_dst:
        regs.append((f"{prefix}engine_{name}", width, "sys"))
    regs.extend([
        (f"{prefix}engine_opb_space_hold", 3, "sys"),
        (f"{prefix}engine_opb_lo_hold", 32, "sys"),
        (f"{prefix}engine_opb_hi_hold", 32, "sys"),
    ])
    for i in range(14):
        regs.append((f"{prefix}engine_cdc_sys_ebase_{i}", 32, "sys"))
    regs.append((f"{prefix}engine_tile_wd_hold", 32, "sys"))
    for name, width, clk in [
        ("npu_tile_derr", 1, "npu"), ("npu_tile_cerr", 1, "npu"),
        ("npu_tile_terr", 1, "npu"), ("npu_tile_cyc", 32, "npu"),
        ("npu_tile_stl", 32, "npu"),
        ("tile_derr_sys", 1, "sys"), ("tile_cerr_sys", 1, "sys"),
        ("tile_terr_sys", 1, "sys"), ("tile_cyc_sys", 32, "sys"),
        ("tile_stl_sys", 32, "sys"),
    ]:
        regs.append((f"{prefix}engine_{name}", width, clk))
    regs.extend([
        (f"{prefix}engine_err_pending", 1, "sys"),
        (f"{prefix}engine_fence_pending", 1, "sys"),
        (f"{prefix}engine_rst_req_srst_sys", 1, "sys"),
        (f"{prefix}engine_rst_req_abrt_sys", 1, "sys"),
        (f"{prefix}engine_soft_rst_npu_buf", 1, "npu"),
        (f"{prefix}engine_cmdq_abrt_npu_buf", 1, "npu"),
    ])
    return regs


def _make_memory(
    name: str,
    width: int,
    depth: int,
    wr_clk: str,
    rd_clk: str,
    port_base: str,
    idx_suffix: str = "",
    *,
    declare_consumer: bool = False,
    with_consumer: bool = True,
) -> str:
    lines = []
    lines.append(f"// Memory {name}: {depth}-words x {width}-bit")
    lines.append("//" + "-" * 78)
    lines.append(f"reg [{width - 1}:0] {name}[0:{depth - 1}];")
    lines.append(f"reg [{width - 1}:0] {name}_dat0;")
    lines.append(f"reg [{width - 1}:0] {name}_dat1;")
    if declare_consumer:
        lines.append(f"reg {port_base}_consumer;")
    wr_adr = f"{port_base}_cdc_cdc_wrport_adr{idx_suffix}"
    wr_datw = f"{port_base}_cdc_cdc_wrport_dat_w{idx_suffix}"
    wr_we = f"{port_base}_cdc_cdc_wrport_we{idx_suffix}"
    lines.append(f"always @(posedge {wr_clk}) begin")
    lines.append(f"\tif ({wr_we})")
    lines.append(f"\t\t{name}[{wr_adr}] <= {wr_datw};")
    lines.append(f"\t{name}_dat0 <= {name}[{wr_adr}];")
    lines.append("end")
    rd_adr = f"{port_base}_cdc_cdc_rdport_adr{idx_suffix}"
    lines.append(f"always @(posedge {rd_clk}) begin")
    lines.append(f"\t{name}_dat1 <= {name}[{rd_adr}];")
    lines.append("end")
    lines.append(f"assign {port_base}_cdc_cdc_wrport_dat_r{idx_suffix} = {name}_dat0;")
    lines.append(f"assign {port_base}_cdc_cdc_rdport_dat_r{idx_suffix} = {name}_dat1;")
    if with_consumer:
        lines.append(f"always @(posedge {rd_clk}) begin")
        lines.append(
            f"\t{port_base}_consumer <= {port_base}_cdc_cdc_rdport_dat_r{idx_suffix};"
        )
        lines.append("end")
    lines.append("")
    return "\n".join(lines)


def _make_legacy_fixture() -> str:
    prefix = "litenpucore0_"
    regs = _make_core_regs(prefix)
    regs += [
        (f"{prefix}graycounter1_q", 16, "sys"),
        ("xilinxmultiregimpl9_regs0", 16, "npu"),
        (f"{prefix}graycounter3_q", 16, "npu"),
        ("xilinxmultiregimpl10_regs0", 16, "sys"),
        ("litedramnativeportcdc0_rdata_cdc_cdc_graycounter0_q", 6, "sys"),
        ("xilinxmultiregimpl3_regs0", 6, "npu"),
        ("litedramnativeportcdc0_cmd_cdc_consumer0", 1, "sys"),
        ("litedramnativeportcdc0_cmd_cdc_consumer1", 1, "sys"),
        ("litedramnativeportcdc0_rdata_cdc_consumer", 1, "npu"),
        ("litedramnativeportcdc0_wdata_cdc_consumer", 1, "sys"),
    ]
    text_lines = [_decl(name, width) for name, width, _clk in regs]
    for clk in ("sys", "npu"):
        entries = [(name, width) for name, width, c in regs if c == clk]
        if not entries:
            continue
        text_lines.append(f"always @(posedge {clk}_clk) begin")
        for name, width in entries:
            text_lines.append(f"\t{name} <= {width}'d0;")
        text_lines.append("end")
    text_lines.append("always @(posedge npu_clk) begin")
    text_lines.append(f"\txilinxmultiregimpl9_regs0 <= {prefix}graycounter1_q;")
    text_lines.append(
        "\txilinxmultiregimpl3_regs0 <= "
        "litedramnativeportcdc0_rdata_cdc_cdc_graycounter0_q;"
    )
    text_lines.append("end")
    text_lines.append("always @(posedge sys_clk) begin")
    text_lines.append(f"\txilinxmultiregimpl10_regs0 <= {prefix}graycounter3_q;")
    text_lines.append("end")
    text_lines.append(
        _make_memory(
            "storage_10", 29, 16, "npu_clk", "sys_clk",
            "litedramnativeportcdc0_cmd", "0",
        )
    )
    text_lines.append(
        _make_memory(
            "storage_11", 258, 32, "sys_clk", "npu_clk",
            "litedramnativeportcdc0_rdata", "",
        )
    )
    text_lines.append(
        _make_memory(
            "storage_12", 29, 16, "npu_clk", "sys_clk",
            "litedramnativeportcdc0_cmd", "1",
        )
    )
    text_lines.append(
        _make_memory(
            "storage_13", 290, 32, "npu_clk", "sys_clk",
            "litedramnativeportcdc0_wdata", "",
        )
    )
    return "\n".join(text_lines) + "\n"


def _make_multi_fixture() -> str:
    prefix = "litenpucore0_"
    regs = _make_core_regs(prefix)
    regs += [
        (f"{prefix}graycounter1_q", 16, "sys"),
        ("xilinxmultiregimpl9_regs0", 16, "npu"),
        (f"{prefix}graycounter3_q", 16, "npu"),
        ("xilinxmultiregimpl10_regs0", 16, "sys"),
        ("litenpu_aw_cdc_cdc_graycounter0_q", 5, "sys"),
        ("xilinxmultiregimpl100_regs0", 5, "ui"),
        ("mig_calib_done_reg", 1, "ui"),
        ("xilinxmultiregimpl101_regs0", 1, "sys"),
    ]
    text_lines = [_decl(name, width) for name, width, _clk in regs]
    for clk in ("sys", "npu", "ui"):
        entries = [(name, width) for name, width, c in regs if c == clk]
        if not entries:
            continue
        text_lines.append(f"always @(posedge {clk}_clk) begin")
        for name, width in entries:
            text_lines.append(f"\t{name} <= {width}'d0;")
        text_lines.append("end")
    text_lines.append("always @(posedge npu_clk) begin")
    text_lines.append(f"\txilinxmultiregimpl9_regs0 <= {prefix}graycounter1_q;")
    text_lines.append("end")
    text_lines.append("always @(posedge ui_clk) begin")
    text_lines.append(
        "\txilinxmultiregimpl100_regs0 <= litenpu_aw_cdc_cdc_graycounter0_q;"
    )
    text_lines.append("end")
    text_lines.append("always @(posedge sys_clk) begin")
    text_lines.append(f"\txilinxmultiregimpl10_regs0 <= {prefix}graycounter3_q;")
    text_lines.append("\txilinxmultiregimpl101_regs0 <= mig_calib_done_reg;")
    text_lines.append("end")
    text_lines.extend([
        _make_memory("storage_100", 50, 16, "sys_clk", "ui_clk", "litenpu_aw", declare_consumer=True),
        _make_memory("storage_101", 7, 16, "ui_clk", "sys_clk", "litenpu_b", declare_consumer=True),
        _make_memory("storage_102", 50, 16, "npu_clk", "ui_clk", "litenpucore_aw", declare_consumer=True),
        _make_memory("storage_103", 39, 16, "ui_clk", "npu_clk", "litenpucore_r", declare_consumer=True),
        _make_memory("storage_104", 50, 16, "sys_clk", "npu_clk", "cpu_to_npu_aw", declare_consumer=True),
        _make_memory("storage_105", 7, 16, "npu_clk", "sys_clk", "cpu_to_npu_b", declare_consumer=True),
    ])
    return "\n".join(text_lines) + "\n"


# Test Suite ----------------------------------------------------------------------------------------

class _FakeConstraintManager:
    def __init__(self, commands):
        self.platform_commands = list(commands)


class _FakePlatform:
    def __init__(self, commands, toolchain=None):
        self.constraint_manager = _FakeConstraintManager(commands)
        self.toolchain = toolchain


class _FakeToolchain:
    def __init__(self, build_name: str):
        self._build_name = str(build_name)
        self._vns = None
        self.pre_optimize_commands = []
        self.additional_xdc_commands = []
        self.finalize_calls = 0
        orig_finalize = self._base_finalize

        def finalize():
            orig_finalize()

        self.finalize = finalize

    def _base_finalize(self):
        self.finalize_calls += 1


class _CdcTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=_WORK_ROOT, prefix="cdc_")
        cls.work_dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _write_fixture(self, name: str, text: str) -> Path:
        path = self.work_dir / name
        path.write_text(text, encoding="utf-8")
        return path


class TestClockDomainRecognition(unittest.TestCase):
    def test_legacy_and_extended_clock_names(self) -> None:
        self.assertEqual(_cdc_clock_domain("sys_clk"), "sys")
        self.assertEqual(_cdc_clock_domain("sys4x_clk"), "sys")
        self.assertEqual(_cdc_clock_domain("npu_clk"), "npu")
        self.assertEqual(_cdc_clock_domain("npu_raw_clk"), "npu")
        self.assertIsNone(_cdc_clock_domain("ui_clk"))
        self.assertIsNone(_cdc_clock_domain("pcie_clk"))

        extras = {"ui": 333.25e6, "pcie": 250e6}
        self.assertEqual(_cdc_clock_domain("ui_clk", extras), "ui")
        self.assertEqual(_cdc_clock_domain("c0_ddr4_ui_clk", extras), "ui")
        self.assertEqual(_cdc_clock_domain("mem_clk", extras), "ui")
        self.assertEqual(_cdc_clock_domain("pcie_clk", extras), "pcie")
        self.assertIsNone(_cdc_clock_domain("from117407_clk", extras))

        custom = {"dsp": {"freq_hz": 200e6, "clock_names": ["dsp_custom_clk"]}}
        self.assertEqual(_cdc_clock_domain("dsp_custom_clk", custom), "dsp")

    def test_extra_clock_config_validation(self) -> None:
        cfg = _CdcClockConfig(100e6, 125e6, ui_clk_freq=333.25e6)
        self.assertEqual(cfg.periods_ps["sys"], 10000)
        self.assertEqual(cfg.periods_ps["npu"], 8000)
        self.assertEqual(cfg.periods_ps["ui"], 3000)
        self.assertEqual(cfg.resolve("ui_clk"), "ui")

        mem_alias = _CdcClockConfig(100e6, 125e6, extra_clk_domains={"mem": 333.25e6})
        self.assertEqual(mem_alias.extra_domains, ("ui",))
        self.assertEqual(mem_alias.resolve("mem_clk"), "ui")

        clk_alias = _CdcClockConfig(100e6, 125e6, extra_clk_domains={"ui_clk": 300e6})
        self.assertEqual(clk_alias.extra_domains, ("ui",))
        self.assertEqual(clk_alias.resolve("ui_clk"), "ui")

        with self.assertRaises(ValueError):
            _CdcClockConfig(100e6, 125e6, extra_clk_domains={"ui": {"bogus": 1}})
        with self.assertRaises(ValueError):
            _CdcClockConfig(100e6, 125e6, extra_clk_domains={"sys": 100e6})
        with self.assertRaises(ValueError):
            _CdcClockConfig(100e6, 125e6, extra_clk_domains={"ui": {"clock_names": ["sys_clk"]}})
        with self.assertRaises(ValueError):
            _CdcClockConfig(
                100e6, 125e6,
                extra_clk_domains={"a": {"pattern": "x"}, "b": {"patterns": ["("]}},
            )
        with self.assertRaises(ValueError):
            _CdcClockConfig(100e6, 125e6, extra_clk_domains={"ui": 333.25e6}, ui_clk_freq=200e6)

        ambiguous = _CdcClockConfig(
            100e6, 125e6,
            extra_clk_domains={
                "a": {"freq_hz": 200e6, "clock_patterns": ["shared_clk"]},
                "b": {"freq_hz": 250e6, "clock_patterns": ["shared_clk"]},
            },
        )
        with self.assertRaises(RuntimeError):
            ambiguous.resolve("shared_clk")


class TestLegacyRegression(_CdcTestBase):
    def test_legacy_fixture_output_unchanged(self) -> None:
        path = self._write_fixture("legacy.v", _make_legacy_fixture())
        cells = _parse_generated_cdc_cells(path)
        self.assertEqual(len(cells["cores"]), 1)
        self.assertEqual(len(cells["async_fifo_memories"]), 4)
        self.assertNotIn("extra_sync_pairs", cells)
        outlines = _build_npu_cdc_xdc_lines(cells, 100e6, 125e6)
        rendered = "\n".join(outlines)
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        self.assertEqual(digest, _LEGACY_GOLDEN_SHA256)
        self.assertEqual(outlines[0], "# LiteNPU Phase 1 CDC constraints (derived from elaborated gateware)")
        self.assertIn(
            "# LiteNPU async-FIFO dual-clock memory crossings (data bus, max_delay only)",
            outlines,
        )
        self.assertTrue(
            any(line.startswith("set_max_delay 8.000 -datapath_only")
                and "*storage_10_reg*" in line for line in outlines)
        )
        # Extended snapshot bus constraints include the new monotonic telemetry/wptr registers.
        self.assertTrue(any(
            line.startswith("set_max_delay 8.000 -datapath_only")
            and "engine_snap_wptr_hold_reg" in line
            and "engine_sys_perf_wptr_reg" in line
            for line in outlines
        ))
        for hold_name, sys_name in (
            ("snap_total_busy_lo_hold",  "sys_total_busy_lo"),
            ("snap_total_busy_hi_hold",  "sys_total_busy_hi"),
            ("snap_total_stall_lo_hold", "sys_total_stall_lo"),
            ("snap_total_stall_hi_hold", "sys_total_stall_hi"),
        ):
            self.assertTrue(any(
                line.startswith("set_max_delay 8.000 -datapath_only")
                and f"engine_{hold_name}_reg" in line
                and f"engine_{sys_name}_reg" in line
                for line in outlines
            ), hold_name)

    def test_legacy_strict_rejections(self) -> None:
        # Unknown port base remains rejected in legacy mode.
        bad_port = _make_memory(
            "storage_20", 16, 16, "npu_clk", "sys_clk", "litenpu_weird",
        )
        with self.assertRaisesRegex(RuntimeError, "unexpected async-FIFO port"):
            _parse_async_fifo_memories(bad_port, "bad_port.v", 1)

        # Wrong legacy cmd direction is rejected.
        bad_dir = _make_memory(
            "storage_21", 16, 16, "sys_clk", "npu_clk", "litenpu_cmd",
        )
        with self.assertRaisesRegex(RuntimeError, "unexpected async-FIFO direction"):
            _parse_async_fifo_memories(bad_dir, "bad_dir.v", 1)

        # Recognized -> unknown clock is rejected.
        bad_clk = _make_memory(
            "storage_22", 16, 16, "mystery_clk", "sys_clk", "litenpu_cmd",
        )
        with self.assertRaisesRegex(RuntimeError, "crosses unexpected clocks"):
            _parse_async_fifo_memories(bad_clk, "bad_clk.v", 1)


class TestMultiDomainAsyncFifo(_CdcTestBase):
    def test_multi_domain_fixture_constraints(self) -> None:
        path = self._write_fixture("multi.v", _make_multi_fixture())
        cells = _parse_generated_cdc_cells(path, extra_clk_domains={"ui": 333.25e6})
        self.assertEqual(len(cells["cores"]), 1)
        memories = cells["async_fifo_memories"]
        self.assertEqual(len(memories), 6)
        self.assertEqual(
            [(m["name"], m["role"], m["write_domain"], m["read_domain"])
             for m in memories],
            [
                ("storage_100", "aw", "sys", "ui"),
                ("storage_101", "b", "ui", "sys"),
                ("storage_102", "aw", "npu", "ui"),
                ("storage_103", "r", "ui", "npu"),
                ("storage_104", "aw", "sys", "npu"),
                ("storage_105", "b", "npu", "sys"),
            ],
        )
        self.assertIn("litenpu_aw_consumer", memories[0]["dest_names"])
        extra_pairs = cells["extra_sync_pairs"]
        self.assertEqual(len(extra_pairs), 2)
        self.assertEqual(
            (extra_pairs[0]["src"], extra_pairs[0]["dst"],
             extra_pairs[0]["src_domain"], extra_pairs[0]["dst_domain"],
             extra_pairs[0]["width"]),
            ("litenpu_aw_cdc_cdc_graycounter0_q", "xilinxmultiregimpl100_regs0",
             "sys", "ui", 5),
        )
        self.assertEqual(
            (extra_pairs[1]["src"], extra_pairs[1]["dst"], extra_pairs[1]["width"]),
            ("mig_calib_done_reg", "xilinxmultiregimpl101_regs0", 1),
        )

        lines = _build_npu_cdc_xdc_lines(cells, 100e6, 125e6)
        self.assertIn(
            "# LiteNPU async-FIFO dual-clock memory crossings (data bus, max_delay + bus_skew)",
            lines,
        )
        expected_crossings = {
            "storage_100": ("3.000", "3.000"),
            "storage_101": ("3.000", "10.000"),
            "storage_102": ("3.000", "3.000"),
            "storage_103": ("3.000", "8.000"),
            "storage_104": ("8.000", "8.000"),
            "storage_105": ("8.000", "10.000"),
        }
        for name, (max_delay, skew) in expected_crossings.items():
            max_lines = [
                line for line in lines
                if line.startswith("set_max_delay ") and f"*{name}_reg*" in line
            ]
            skew_lines = [
                line for line in lines
                if line.startswith("set_bus_skew ") and f"*{name}_reg*" in line
            ]
            self.assertEqual(len(max_lines), 1, name)
            self.assertEqual(len(skew_lines), 1, name)
            self.assertTrue(max_lines[0].startswith(f"set_max_delay {max_delay} -datapath_only "), max_lines[0])
            self.assertTrue(skew_lines[0].startswith(f"set_bus_skew {skew} "), skew_lines[0])

        pair_max = [
            line for line in lines
            if line.startswith("set_max_delay 3.000 ")
            and "*litenpu_aw_cdc_cdc_graycounter0_q_reg*" in line
            and "*xilinxmultiregimpl100_regs0_reg*" in line
        ]
        pair_skew = [
            line for line in lines
            if line.startswith("set_bus_skew 3.000 ")
            and "*litenpu_aw_cdc_cdc_graycounter0_q_reg*" in line
            and "*xilinxmultiregimpl100_regs0_reg*" in line
        ]
        self.assertEqual(len(pair_max), 1)
        self.assertEqual(len(pair_skew), 1)
        single_bit_max = [
            line for line in lines
            if line.startswith("set_max_delay 3.000 ")
            and "*mig_calib_done_reg_reg*" in line
            and "*xilinxmultiregimpl101_regs0_reg*" in line
        ]
        single_bit_skew = [
            line for line in lines
            if line.startswith("set_bus_skew ")
            and "*mig_calib_done_reg_reg*" in line
            and "*xilinxmultiregimpl101_regs0_reg*" in line
        ]
        self.assertEqual(len(single_bit_max), 1)
        self.assertEqual(single_bit_skew, [])

        # Core sys<->npu constraints remain based on 8 ns max / destination bus skew.
        core_gray_skew = [
            line for line in lines
            if line.startswith("set_bus_skew 8.000 ")
            and "*litenpucore0_graycounter1_q_reg*" in line
        ]
        self.assertEqual(len(core_gray_skew), 1)

    def test_custom_extension_fallback_period(self) -> None:
        text = _make_memory(
            "storage_120", 16, 16, "sys_clk", "dsp_clk", "litenpu_aw",
        )
        cells = {
            "cores": [],
            "async_fifo_memories": _parse_async_fifo_memories(
                text, "custom.v", 0,
                extra_clk_domains={"dsp": {"clock_names": ["dsp_clk"]}},
            ),
            "extra_sync_pairs": [],
        }
        cells["async_fifo_memories"][0]["dest_names"] = [
            "storage_120_dat1", "litenpu_aw_consumer",
        ]
        lines = _build_npu_cdc_xdc_lines(
            cells, 100e6, 125e6,
            clock_config=_CdcClockConfig(
                100e6, 125e6,
                extra_clk_domains={"dsp": {"clock_names": ["dsp_clk"]}},
            ),
        )
        # No explicit dsp frequency: conservative minimum sys/npu period (8 ns) is used.
        max_lines = [
            line for line in lines
            if line.startswith("set_max_delay ") and "*storage_120_reg*" in line
        ]
        self.assertEqual(len(max_lines), 1)
        self.assertTrue(max_lines[0].startswith("set_max_delay 8.000 -datapath_only "))

    def test_malformed_and_unexpected_crossings_rejected(self) -> None:
        # One recognized, one unknown clock.
        unknown = _make_memory(
            "storage_130", 16, 16, "ui_clk", "mystery_clk", "litenpu_ar",
        )
        with self.assertRaisesRegex(RuntimeError, "crosses unexpected clocks"):
            _parse_async_fifo_memories(
                unknown, "unknown.v", 0, extra_clk_domains={"ui": 333.25e6},
            )

        # Legacy role crossing sys<->ui is rejected as an unexpected direction.
        legacy_role_ui = _make_memory(
            "storage_131", 16, 16, "sys_clk", "ui_clk", "litenpu_cmd",
        )
        with self.assertRaisesRegex(RuntimeError, "unexpected async-FIFO direction"):
            _parse_async_fifo_memories(
                legacy_role_ui, "dir.v", 0, extra_clk_domains={"ui": 333.25e6},
            )

        # Incomplete legacy role set in extended mode is rejected.
        one_cmd = _make_memory(
            "storage_132", 16, 16, "npu_clk", "sys_clk", "litenpu_cmd",
        )
        with self.assertRaisesRegex(RuntimeError, "incomplete async-FIFO role set"):
            _parse_async_fifo_memories(
                one_cmd, "incomplete.v", 1, extra_clk_domains={"ui": 333.25e6},
            )

        # Header/declaration mismatch is rejected.
        mismatch = _make_memory(
            "storage_133", 16, 16, "sys_clk", "ui_clk", "litenpu_aw",
        ).replace("reg [15:0] storage_133[0:15];", "reg [7:0] storage_133[0:15];")
        with self.assertRaisesRegex(RuntimeError, "declaration/header mismatch"):
            _parse_async_fifo_memories(
                mismatch, "mismatch.v", 0, extra_clk_domains={"ui": 333.25e6},
            )

        # Missing async-FIFO port marker is rejected.
        unhandled = _make_memory(
            "storage_134", 16, 16, "sys_clk", "ui_clk", "litenpu_aw",
        ).replace("_cdc_cdc_", "_sync_")
        with self.assertRaisesRegex(RuntimeError, "unhandled dual-clock"):
            _parse_async_fifo_memories(
                unhandled, "unhandled.v", 0, extra_clk_domains={"ui": 333.25e6},
            )

        # Missing destination capture register in the read domain is rejected by full parse.
        no_consumer = _make_memory(
            "storage_135", 16, 16, "sys_clk", "ui_clk", "litenpu_aw",
            with_consumer=False,
        )
        no_consumer_path = self._write_fixture("no_consumer.v", no_consumer)
        with self.assertRaisesRegex(RuntimeError, "failed to resolve destination capture cells"):
            _parse_generated_cdc_cells(
                no_consumer_path, extra_clk_domains={"ui": 333.25e6},
            )


class TestMrFfRewriteAndInstall(_CdcTestBase):
    def test_rewrite_excludes_parsed_extra_names(self) -> None:
        path = self._write_fixture("multi_rewrite.v", _make_multi_fixture())
        cells = _parse_generated_cdc_cells(path, extra_clk_domains={"ui": 333.25e6})
        platform = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ])
        _rewrite_npu_mr_ff_false_path(platform, cells)
        self.assertEqual(len(platform.constraint_manager.platform_commands), 1)
        template, _args = platform.constraint_manager.platform_commands[0]
        resolved = template.format(**{})
        self.assertTrue(resolved.startswith(
            "set_false_path -quiet -to [get_cells -hierarchical -filter {mr_ff == TRUE"
        ))
        for name in (
            "storage_100",
            "storage_101",
            "storage_105",
            "litenpu_aw_consumer",
            "xilinxmultiregimpl100_regs0",
            "xilinxmultiregimpl101_regs0",
            "mig_calib_done_reg",
            "litenpucore0_graycounter1_q",
        ):
            self.assertIn(f"NAME !~ *{name}_reg*", resolved)

    def test_rewrite_requires_exactly_one_blanket_mr_ff_path(self) -> None:
        path = self._write_fixture("legacy_rewrite.v", _make_legacy_fixture())
        cells = _parse_generated_cdc_cells(path)
        with self.assertRaisesRegex(RuntimeError, "expected exactly one blanket mr_ff false path command, found 0"):
            _rewrite_npu_mr_ff_false_path(_FakePlatform([]), cells)
        blanket = (
            "set_false_path -quiet -to [get_cells -hierarchical -filter "
            "{{mr_ff == TRUE}}]",
            {},
        )
        with self.assertRaisesRegex(RuntimeError, "found 2"):
            _rewrite_npu_mr_ff_false_path(_FakePlatform([blanket, blanket]), cells)
        rewritten = (
            "set_false_path -quiet -to [get_cells -hierarchical -filter "
            "{{mr_ff == TRUE && NAME !~ *x_reg*}}]",
            {},
        )
        with self.assertRaisesRegex(RuntimeError, "found 0"):
            _rewrite_npu_mr_ff_false_path(_FakePlatform([rewritten]), cells)

    def test_pcie_clock_group_rewrite_with_extra_quiet_clock(self) -> None:
        pcie_group = (
            "set_clock_groups -group [get_clocks pcie_clk] "
            "-group [get_clocks sys_clk] -asynchronous",
            {},
        )
        ui_group = (
            "set_clock_groups -group [get_clocks ui_clk] "
            "-group [get_clocks sys_clk] -asynchronous",
            {},
        )
        toolchain = _FakeToolchain("fixture")
        platform = _FakePlatform([pcie_group, ui_group], toolchain)
        _rewrite_pcie_clock_groups(platform, toolchain)
        cmds = platform.constraint_manager.platform_commands
        self.assertIn("set_clock_groups -quiet ", cmds[0][0])
        self.assertIn("get_clocks -quiet pcie_clk", cmds[0][0])
        self.assertEqual(cmds[1][0], ui_group[0])
        self.assertIn(pcie_group[0], toolchain.pre_optimize_commands)
        self.assertNotIn(ui_group[0], toolchain.pre_optimize_commands)

        toolchain2 = _FakeToolchain("fixture")
        platform2 = _FakePlatform([pcie_group, ui_group], toolchain2)
        _rewrite_pcie_clock_groups(platform2, toolchain2, extra_clock_names=("ui_clk",))
        cmds2 = platform2.constraint_manager.platform_commands
        self.assertIn("set_clock_groups -quiet ", cmds2[0][0])
        self.assertIn("set_clock_groups -quiet ", cmds2[1][0])
        self.assertIn("get_clocks -quiet ui_clk", cmds2[1][0])
        self.assertIn(ui_group[0], toolchain2.pre_optimize_commands)

    def test_install_target_cdc_xdc_finalize_legacy_and_multi_domain(self) -> None:
        legacy_path = self.work_dir / "legacy_install"
        legacy_path.with_suffix(".v").write_text(_make_legacy_fixture(), encoding="utf-8")
        tc = _FakeToolchain(legacy_path)
        platform = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ], tc)
        _install_target_cdc_xdc(platform, 100e6, 125e6)
        tc.finalize()
        self.assertEqual(tc.finalize_calls, 1)
        rendered = "\n".join(tc.additional_xdc_commands)
        self.assertEqual(
            hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            _LEGACY_GOLDEN_SHA256,
        )
        self.assertIn("*storage_10_reg*", platform.constraint_manager.platform_commands[0][0])

        # Re-installation is idempotent (does not wrap finalize a second time).
        finalize_before = tc.finalize
        _install_target_cdc_xdc(platform, 100e6, 125e6)
        self.assertIs(tc.finalize, finalize_before)

        multi_path = self.work_dir / "multi_install"
        multi_path.with_suffix(".v").write_text(_make_multi_fixture(), encoding="utf-8")
        tc2 = _FakeToolchain(multi_path)
        platform2 = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ], tc2)
        _install_target_cdc_xdc(platform2, 100e6, 125e6, ui_clk_freq=333.25e6)
        tc2.finalize()
        lines = tc2.additional_xdc_commands
        self.assertTrue(any(
            line.startswith("set_max_delay 3.000 -datapath_only ")
            and "*storage_100_reg*" in line for line in lines
        ))
        self.assertTrue(any(
            line.startswith("set_bus_skew 10.000 ")
            and "*storage_101_reg*" in line for line in lines
        ))
        self.assertTrue(any(
            line.startswith("set_max_delay 3.000 -datapath_only ")
            and "*xilinxmultiregimpl100_regs0_reg*" in line for line in lines
        ))
        rewritten = platform2.constraint_manager.platform_commands[0][0].format(**{})
        self.assertIn("NAME !~ *storage_100_reg*", rewritten)
        self.assertIn("NAME !~ *xilinxmultiregimpl100_regs0_reg*", rewritten)

    def test_install_target_cdc_xdc_without_async_npu(self) -> None:
        path = self.work_dir / "npu_off"
        path.with_suffix(".v").write_text(
            _make_memory("storage_140", 16, 16, "sys_clk", "ui_clk", "litenpu_aw"),
            encoding="utf-8",
        )
        tc = _FakeToolchain(path)
        platform = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ], tc)
        _install_target_cdc_xdc(platform, 100e6, 0.0, ui_clk_freq=333.25e6)
        tc.finalize()
        self.assertTrue(any(
            line.startswith("set_max_delay 3.000 -datapath_only ")
            and "*storage_140_reg*" in line for line in tc.additional_xdc_commands
        ))


def _make_bram_buffered_memory(
    name: str,
    width: int,
    depth: int,
    wr_clk: str,
    rd_clk: str,
    port_base: str,
    idx_suffix: str = "",
    *,
    ram_style: str = "block",
    inline_attr: bool = False,
) -> str:
    """Synthetic dual-clock `AsyncFIFOBuffered` memory with `(* ram_style = ... *)`."""
    lines = [
        f"// Memory {name}: {depth}-words x {width}-bit",
        "//" + "-" * 78,
    ]
    if inline_attr:
        lines.append(f'(* ram_style = "{ram_style}" *) reg [{width - 1}:0] {name}[0:{depth - 1}];')
    else:
        lines.append(f'(* ram_style = "{ram_style}" *)')
        lines.append(f"reg [{width - 1}:0] {name}[0:{depth - 1}];")
    lines.extend([
        f"reg [{width - 1}:0] {name}_dat0;",
        f"reg [{width - 1}:0] {name}_dat1;",
        f"reg [{width - 1}:0] {port_base}_cdc_cdc_dout;",
        f"always @(posedge {wr_clk}) begin",
        f"\tif ({port_base}_cdc_cdc_wrport_we{idx_suffix})",
        f"\t\t{name}[{port_base}_cdc_cdc_wrport_adr{idx_suffix}] <= {port_base}_cdc_cdc_wrport_dat_w{idx_suffix};",
        f"\t{name}_dat0 <= {name}[{port_base}_cdc_cdc_wrport_adr{idx_suffix}];",
        "end",
        f"always @(posedge {rd_clk}) begin",
        f"\t{name}_dat1 <= {name}[{port_base}_cdc_cdc_rdport_adr{idx_suffix}];",
        "end",
        f"assign {port_base}_cdc_cdc_wrport_dat_r{idx_suffix} = {name}_dat0;",
        f"assign {port_base}_cdc_cdc_rdport_dat_r{idx_suffix} = {name}_dat1;",
        f"always @(posedge {rd_clk}) begin",
        f"\t{port_base}_cdc_cdc_dout <= {port_base}_cdc_cdc_rdport_dat_r{idx_suffix};",
        "end",
        "",
    ])
    return "\n".join(lines)


def _make_axi_cdc_buffered_fixture() -> str:
    """Synthetic `LiteNPUAXIClockDomainCrossing` (`npu <-> ui`) with BRAM `w`/`r` `AsyncFIFOBuffered`."""
    prefix = "litenpucore0_"
    regs = _make_core_regs(prefix)
    # All 5 AXI channels x 2 Gray-counter directions (5-bit for depth=16, 7-bit for depth=64).
    gray_specs = [
        ("litenpu_axi_cdc_aw_cdc_cdc_graycounter0_q", 5, "npu", "ui",  "xilinxmultiregimpl200_regs0"),
        ("litenpu_axi_cdc_aw_cdc_cdc_graycounter1_q", 5, "ui",  "npu", "xilinxmultiregimpl201_regs0"),
        ("litenpu_axi_cdc_w_cdc_cdc_graycounter0_q",  7, "npu", "ui",  "xilinxmultiregimpl202_regs0"),
        ("litenpu_axi_cdc_w_cdc_cdc_graycounter1_q",  7, "ui",  "npu", "xilinxmultiregimpl203_regs0"),
        ("litenpu_axi_cdc_b_cdc_cdc_graycounter0_q",  5, "ui",  "npu", "xilinxmultiregimpl204_regs0"),
        ("litenpu_axi_cdc_b_cdc_cdc_graycounter1_q",  5, "npu", "ui",  "xilinxmultiregimpl205_regs0"),
        ("litenpu_axi_cdc_ar_cdc_cdc_graycounter0_q", 5, "npu", "ui",  "xilinxmultiregimpl206_regs0"),
        ("litenpu_axi_cdc_ar_cdc_cdc_graycounter1_q", 5, "ui",  "npu", "xilinxmultiregimpl207_regs0"),
        ("litenpu_axi_cdc_r_cdc_cdc_graycounter0_q",  7, "ui",  "npu", "xilinxmultiregimpl208_regs0"),
        ("litenpu_axi_cdc_r_cdc_cdc_graycounter1_q",  7, "npu", "ui",  "xilinxmultiregimpl209_regs0"),
    ]
    for src, width, src_dom, dst_dom, dst in gray_specs:
        regs.append((src, width, src_dom))
        regs.append((dst, width, dst_dom))

    text_lines = []
    for name, width, _clk in regs:
        if "graycounter" in name and name.endswith("_q"):
            text_lines.append(f'(* no_retiming = "true" *) {_decl(name, width)}')
        else:
            text_lines.append(_decl(name, width))
    for clk in ("sys", "npu", "ui"):
        entries = [(name, width) for name, width, c in regs if c == clk]
        if not entries:
            continue
        text_lines.append(f"always @(posedge {clk}_clk) begin")
        for name, width in entries:
            text_lines.append(f"\t{name} <= {width}'d0;")
        text_lines.append("end")
    for dst_dom in ("npu", "ui"):
        text_lines.append(f"always @(posedge {dst_dom}_clk) begin")
        for src, _w, _sd, dd, dst in gray_specs:
            if dd == dst_dom:
                text_lines.append(f"\t{dst} <= {src};")
        text_lines.append("end")

    text_lines.extend([
        _make_memory("storage_200", 82, 16, "npu_clk", "ui_clk", "litenpu_axi_cdc_aw", declare_consumer=True),
        _make_bram_buffered_memory(
            "storage_201", 293, 64, "npu_clk", "ui_clk", "litenpu_axi_cdc_w",
            ram_style="block", inline_attr=False,
        ),
        _make_memory("storage_202", 7, 16, "ui_clk", "npu_clk", "litenpu_axi_cdc_b", declare_consumer=True),
        _make_memory("storage_203", 82, 16, "npu_clk", "ui_clk", "litenpu_axi_cdc_ar", declare_consumer=True),
        _make_bram_buffered_memory(
            "storage_204", 263, 64, "ui_clk", "npu_clk", "litenpu_axi_cdc_r",
            ram_style="block", inline_attr=True,
        ),
    ])
    return "\n".join(text_lines) + "\n"


def _make_native_bram_cdc_fixture() -> str:
    """Synthetic `_LiteNPUNativePortCDC` (BRAM `rdata`/`wdata`) + `_NativeWriteCDCDrainTracker`."""
    prefix = "litenpucore0_"
    regs = _make_core_regs(prefix)
    regs += [
        (f"{prefix}wr_cdc_drain_graycounter1_q", 16, "sys"),
        ("xilinxmultiregimpl300_regs0", 16, "npu"),
        (f"{prefix}wr_cdc_drain_graycounter3_q", 16, "sys"),
        ("xilinxmultiregimpl301_regs0", 16, "npu"),
        ("rd_cdc_cmd_cdc_cdc_graycounter0_q", 5, "npu"),
        ("xilinxmultiregimpl302_regs0", 5, "sys"),
        ("rd_cdc_cmd_cdc_cdc_graycounter1_q", 5, "sys"),
        ("xilinxmultiregimpl303_regs0", 5, "npu"),
        ("rd_cdc_rdata_cdc_cdc_graycounter0_q", 6, "sys"),
        ("xilinxmultiregimpl304_regs0", 6, "npu"),
        ("rd_cdc_rdata_cdc_cdc_graycounter1_q", 6, "npu"),
        ("xilinxmultiregimpl305_regs0", 6, "sys"),
        ("wr_cdc_cmd_cdc_cdc_graycounter0_q", 5, "npu"),
        ("xilinxmultiregimpl306_regs0", 5, "sys"),
        ("wr_cdc_cmd_cdc_cdc_graycounter1_q", 5, "sys"),
        ("xilinxmultiregimpl307_regs0", 5, "npu"),
        ("wr_cdc_wdata_cdc_cdc_graycounter0_q", 6, "npu"),
        ("xilinxmultiregimpl308_regs0", 6, "sys"),
        ("wr_cdc_wdata_cdc_cdc_graycounter1_q", 6, "sys"),
        ("xilinxmultiregimpl309_regs0", 6, "npu"),
    ]
    text_lines = [_decl(name, width) for name, width, _clk in regs]
    for clk in ("sys", "npu"):
        entries = [(name, width) for name, width, c in regs if c == clk]
        text_lines.append(f"always @(posedge {clk}_clk) begin")
        for name, width in entries:
            text_lines.append(f"\t{name} <= {width}'d0;")
        text_lines.append("end")
    text_lines.extend([
        "always @(posedge npu_clk) begin",
        f"\txilinxmultiregimpl300_regs0 <= {prefix}wr_cdc_drain_graycounter1_q;",
        f"\txilinxmultiregimpl301_regs0 <= {prefix}wr_cdc_drain_graycounter3_q;",
        "\txilinxmultiregimpl303_regs0 <= rd_cdc_cmd_cdc_cdc_graycounter1_q;",
        "\txilinxmultiregimpl304_regs0 <= rd_cdc_rdata_cdc_cdc_graycounter0_q;",
        "\txilinxmultiregimpl307_regs0 <= wr_cdc_cmd_cdc_cdc_graycounter1_q;",
        "\txilinxmultiregimpl309_regs0 <= wr_cdc_wdata_cdc_cdc_graycounter1_q;",
        "end",
        "always @(posedge sys_clk) begin",
        "\txilinxmultiregimpl302_regs0 <= rd_cdc_cmd_cdc_cdc_graycounter0_q;",
        "\txilinxmultiregimpl305_regs0 <= rd_cdc_rdata_cdc_cdc_graycounter1_q;",
        "\txilinxmultiregimpl306_regs0 <= wr_cdc_cmd_cdc_cdc_graycounter0_q;",
        "\txilinxmultiregimpl308_regs0 <= wr_cdc_wdata_cdc_cdc_graycounter0_q;",
        "end",
        _make_memory("storage_310", 29, 16, "npu_clk", "sys_clk", "rd_cdc_cmd", declare_consumer=True),
        _make_bram_buffered_memory("storage_311", 258, 32, "sys_clk", "npu_clk", "rd_cdc_rdata"),
        _make_memory("storage_312", 29, 16, "npu_clk", "sys_clk", "wr_cdc_cmd", declare_consumer=True),
        _make_bram_buffered_memory("storage_313", 290, 32, "npu_clk", "sys_clk", "wr_cdc_wdata"),
    ])
    return "\n".join(text_lines) + "\n"


class TestRT1BufferedBramCdcDiscovery(_CdcTestBase):
    """RW-1.2d coverage for `LiteNPUAXIClockDomainCrossing`, `_LiteNPUNativePortCDC`, and drain tracker."""

    def test_axi_cdc_buffered_bram_discovery_and_finalize(self) -> None:
        base_path = self.work_dir / "axi_cdc_bram_install"
        base_path.with_suffix(".v").write_text(_make_axi_cdc_buffered_fixture(), encoding="utf-8")
        tc = _FakeToolchain(base_path)
        platform = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ], tc)
        _install_target_cdc_xdc(platform, 100e6, 200e6, ui_clk_freq=333.25e6)
        tc.finalize()

        cells = _parse_generated_cdc_cells(base_path.with_suffix(".v"), ui_clk_freq=333.25e6)
        mems_by_role = {m["role"]: m for m in cells["async_fifo_memories"]}
        self.assertEqual(set(mems_by_role), {"aw", "w", "b", "ar", "r"})
        self.assertEqual(mems_by_role["w"]["ram_style"], "block")
        self.assertEqual(mems_by_role["r"]["ram_style"], "block")
        self.assertIsNone(mems_by_role["aw"]["ram_style"])
        self.assertIsNone(mems_by_role["b"]["ram_style"])
        self.assertIsNone(mems_by_role["ar"]["ram_style"])
        self.assertIn("litenpu_axi_cdc_w_cdc_cdc_dout", mems_by_role["w"]["dest_names"])
        self.assertIn("litenpu_axi_cdc_r_cdc_cdc_dout", mems_by_role["r"]["dest_names"])

        # All 10 AXI CDC Gray-pointer synchronizers (including 7-bit AsyncFIFOBuffered w/r) discovered.
        pairs = cells["extra_sync_pairs"]
        self.assertEqual(len(pairs), 10)
        widths_by_src = {p["src"]: p["width"] for p in pairs}
        self.assertEqual(widths_by_src["litenpu_axi_cdc_w_cdc_cdc_graycounter0_q"], 7)
        self.assertEqual(widths_by_src["litenpu_axi_cdc_w_cdc_cdc_graycounter1_q"], 7)
        self.assertEqual(widths_by_src["litenpu_axi_cdc_r_cdc_cdc_graycounter0_q"], 7)
        self.assertEqual(widths_by_src["litenpu_axi_cdc_r_cdc_cdc_graycounter1_q"], 7)
        self.assertEqual(widths_by_src["litenpu_axi_cdc_aw_cdc_cdc_graycounter0_q"], 5)

        lines = tc.additional_xdc_commands
        # BRAM data memories (storage_201/storage_204) must NOT receive same-clock set_max_delay/set_bus_skew.
        for bram_name in ("storage_201", "storage_204"):
            self.assertFalse(
                any(
                    (line.startswith("set_max_delay ") or line.startswith("set_bus_skew "))
                    and f"*{bram_name}_reg*" in line
                    for line in lines
                ),
                f"Unexpected set_max_delay/set_bus_skew on BRAM async-FIFO {bram_name}",
            )
            self.assertTrue(
                any("BRAM/URAM async-FIFO" in line and bram_name in line for line in lines),
                f"Missing BRAM isolation comment for {bram_name}",
            )
        # LUTRAM cmd/resp memories (storage_200/202/203) still get set_max_delay + set_bus_skew.
        for lutram_name, skew in (("storage_200", "3.000"), ("storage_202", "5.000"), ("storage_203", "3.000")):
            self.assertTrue(any(
                line.startswith("set_max_delay 3.000 -datapath_only ") and f"*{lutram_name}_reg*" in line
                for line in lines
            ), lutram_name)
            self.assertTrue(any(
                line.startswith(f"set_bus_skew {skew} ") and f"*{lutram_name}_reg*" in line
                for line in lines
            ), lutram_name)
        # Every AsyncFIFOBuffered Gray pointer receives both max_delay (3.000 ns) and destination bus_skew.
        for p in pairs:
            exp_skew = "3.000" if p["dst_domain"] == "ui" else "5.000"
            self.assertTrue(any(
                line.startswith("set_max_delay 3.000 -datapath_only ")
                and f"*{p['src']}_reg*" in line
                and f"*{p['dst']}_reg*" in line
                for line in lines
            ), p)
            self.assertTrue(any(
                line.startswith(f"set_bus_skew {exp_skew} ")
                and f"*{p['src']}_reg*" in line
                and f"*{p['dst']}_reg*" in line
                for line in lines
            ), p)
        rewritten = platform.constraint_manager.platform_commands[0][0].format(**{})
        for p in pairs:
            self.assertIn(f"NAME !~ *{p['dst']}_reg*", rewritten)

    def test_native_port_cdc_bram_and_drain_tracker_legacy_and_extended(self) -> None:
        base_path = self.work_dir / "native_cdc_bram_install"
        v_path = base_path.with_suffix(".v")
        v_path.write_text(_make_native_bram_cdc_fixture(), encoding="utf-8")

        # 1. Legacy sys<->npu mode (e.g. rk_xcku5p_litenpu_pcie / xc7k70t_litenpu_pcie).
        tc = _FakeToolchain(base_path)
        platform = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ], tc)
        _install_target_cdc_xdc(platform, 100e6, 125e6)
        tc.finalize()
        lines = tc.additional_xdc_commands
        # Both 16-bit _NativeWriteCDCDrainTracker Gray pairs constrained (8.000 ns max + bus_skew).
        for src, dst in (
            ("litenpucore0_wr_cdc_drain_graycounter1_q", "xilinxmultiregimpl300_regs0"),
            ("litenpucore0_wr_cdc_drain_graycounter3_q", "xilinxmultiregimpl301_regs0"),
        ):
            self.assertTrue(any(
                line.startswith("set_max_delay 8.000 -datapath_only ")
                and f"*{src}_reg*" in line and f"*{dst}_reg*" in line
                for line in lines
            ))
            self.assertTrue(any(
                line.startswith("set_bus_skew 8.000 ")
                and f"*{src}_reg*" in line and f"*{dst}_reg*" in line
                for line in lines
            ))
        # LUTRAM cmd FIFOs get set_max_delay; BRAM rdata/wdata FIFOs get BRAM isolation comments.
        for cmd_mem in ("storage_310", "storage_312"):
            self.assertTrue(any(
                line.startswith("set_max_delay 8.000 -datapath_only ") and f"*{cmd_mem}_reg*" in line
                for line in lines
            ))
        for bram_mem in ("storage_311", "storage_313"):
            self.assertFalse(any(
                line.startswith("set_max_delay ") and f"*{bram_mem}_reg*" in line
                for line in lines
            ))
            self.assertTrue(any("BRAM/URAM async-FIFO" in line and bram_mem in line for line in lines))

        # 2. Extended multi-domain mode also explicitly constrains all 8 _LiteNPUNativePortCDC Gray pointers.
        cells_ext = _parse_generated_cdc_cells(v_path, extra_clk_domains={"pcie": 250e6})
        self.assertEqual(len(cells_ext["cores"]), 1)
        self.assertEqual(len(cells_ext["cores"][0]["gray"]), 2)
        self.assertEqual(len(cells_ext["extra_sync_pairs"]), 8)
        lines_ext = _build_npu_cdc_xdc_lines(cells_ext, 100e6, 125e6)
        for p in cells_ext["extra_sync_pairs"]:
            exp_skew = "8.000" if p["dst_domain"] == "npu" else "10.000"
            self.assertTrue(any(
                line.startswith("set_max_delay 8.000 -datapath_only ")
                and f"*{p['src']}_reg*" in line and f"*{p['dst']}_reg*" in line
                for line in lines_ext
            ), p)
            self.assertTrue(any(
                line.startswith(f"set_bus_skew {exp_skew} ")
                and f"*{p['src']}_reg*" in line and f"*{p['dst']}_reg*" in line
                for line in lines_ext
            ), p)

    def test_real_litenpu_axi_cdc_elaborated_verilog_finalize(self) -> None:
        from migen import ClockDomain, Signal
        from litex.build.xilinx.common import XilinxMultiReg
        from litex.gen import LiteXModule
        from litex.gen.fhdl import verilog as litex_verilog
        from litex.soc.interconnect.axi.axi_full import AXIInterface
        from litenpu.soc.integration import LiteNPUAXIClockDomainCrossing

        class _AxiCdcTop(LiteXModule):
            def __init__(self):
                self.cd_npu = ClockDomain("npu")
                self.cd_ui  = ClockDomain("ui")
                self.m = AXIInterface(
                    data_width=256, address_width=48, addressing="byte",
                    id_width=1, version="axi4", clock_domain="npu",
                )
                self.s = AXIInterface(
                    data_width=256, address_width=48, addressing="byte",
                    id_width=1, version="axi4", clock_domain="ui",
                )
                self.axi_cdc = LiteNPUAXIClockDomainCrossing(
                    self.m, self.s, cd_from="npu", cd_to="ui",
                    role="core", cmd_depth=16, data_depth=64, bram_fifo=True,
                )
                self.cons_aw = Signal(48)
                self.cons_w  = Signal(256)
                self.cons_b  = Signal(2)
                self.cons_ar = Signal(48)
                self.cons_r  = Signal(256)
                self.sync.ui  += [
                    self.cons_aw.eq(self.s.aw.addr),
                    self.cons_w.eq(self.s.w.data),
                    self.cons_ar.eq(self.s.ar.addr),
                ]
                self.sync.npu += [
                    self.cons_b.eq(self.m.b.resp),
                    self.cons_r.eq(self.m.r.data),
                ]
                self.comb += [
                    self.s.aw.ready.eq(1), self.s.w.ready.eq(1), self.s.ar.ready.eq(1),
                    self.m.b.ready.eq(1), self.m.r.ready.eq(1),
                ]

        top = _AxiCdcTop()
        v_text = str(litex_verilog.convert(
            top,
            ios={
                top.cd_npu.clk, top.cd_npu.rst, top.cd_ui.clk, top.cd_ui.rst,
                top.m.aw.valid, top.m.aw.addr, top.m.w.valid, top.m.w.data,
                top.s.b.valid, top.s.b.resp, top.m.ar.valid, top.m.ar.addr,
                top.s.r.valid, top.s.r.data,
                top.cons_aw, top.cons_w, top.cons_b, top.cons_ar, top.cons_r,
            },
            special_overrides={__import__("migen.genlib.cdc", fromlist=["MultiReg"]).MultiReg: XilinxMultiReg},
            name="rt1_real_axi_cdc",
        ))
        base_path = self.work_dir / "rt1_real_axi_cdc"
        base_path.with_suffix(".v").write_text(v_text, encoding="utf-8")

        tc = _FakeToolchain(base_path)
        platform = _FakePlatform([
            ("set_false_path -quiet -to [get_cells -hierarchical -filter {{mr_ff == TRUE}}]", {}),
        ], tc)
        _install_target_cdc_xdc(platform, 100e6, 200e6, ui_clk_freq=333.25e6)
        tc.finalize()

        cells = _parse_generated_cdc_cells(base_path.with_suffix(".v"), ui_clk_freq=333.25e6)
        self.assertEqual(len(cells["async_fifo_memories"]), 5)
        self.assertEqual(len(cells["extra_sync_pairs"]), 10)
        by_role = {m["role"]: m for m in cells["async_fifo_memories"]}
        self.assertEqual(by_role["w"]["ram_style"], "block")
        self.assertEqual(by_role["r"]["ram_style"], "block")
        self.assertEqual(by_role["w"]["depth"], 64)
        self.assertEqual(by_role["r"]["depth"], 64)
        self.assertEqual(by_role["aw"]["depth"], 16)
        self.assertEqual(by_role["b"]["depth"], 16)
        self.assertEqual(by_role["ar"]["depth"], 16)
        # Verify 10 Gray pairs + 3 LUTRAM memories = 13 set_max_delay & 13 set_bus_skew lines.
        max_delay_lines = [l for l in tc.additional_xdc_commands if l.startswith("set_max_delay ")]
        bus_skew_lines  = [l for l in tc.additional_xdc_commands if l.startswith("set_bus_skew ")]
        self.assertEqual(len(max_delay_lines), 13)
        self.assertEqual(len(bus_skew_lines), 13)


if __name__ == "__main__":
    unittest.main()
