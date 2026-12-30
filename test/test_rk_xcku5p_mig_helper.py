#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Focused tests for the RK-XCKU5P Vivado MIG board helper (`targets/_rk_xcku5p_mig.py`).

The helper is loaded with `runpy` (targets are not importable downstream), and platform-dependent
checks skip explicitly when `litex_boards.platforms.aliexpress_rk_xcku5p` is unavailable.
"""

from __future__ import annotations

import importlib.util
import re
import runpy
import unittest
from pathlib import Path

from migen import *

from litex.build.generic_platform import Drive, IOStandard, Misc, Pins, Subsignal
from litex.build.xilinx.vivado import XilinxVivadoCommands, _build_xdc
from litex.gen import LiteXModule
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.axi import AXIInterface, RESP_DECERR, RESP_OKAY

_REPO_ROOT      = Path(__file__).resolve().parent.parent
_MIG_HELPER_PATH = _REPO_ROOT / "targets" / "_rk_xcku5p_mig.py"
_MIG_TCL_PATH    = _REPO_ROOT / "targets" / "_rk_xcku5p_ddr4_mig.tcl"

_HELPER_CACHE = None


def _helper():
    global _HELPER_CACHE
    if _HELPER_CACHE is None:
        _HELPER_CACHE = runpy.run_path(str(_MIG_HELPER_PATH))
    return _HELPER_CACHE


def _has_rk_platform() -> bool:
    try:
        return importlib.util.find_spec("litex_boards.platforms.aliexpress_rk_xcku5p") is not None
    except (ModuleNotFoundError, ImportError, ValueError):
        return False


def _subsignal_map(io_list):
    resource = next(r for r in io_list if r[0] == "c0_ddr4" and r[1] == 0)
    out = {}
    for element in resource[2:]:
        if not isinstance(element, Subsignal):
            continue
        pins = []
        iostd = None
        drive = None
        misc = []
        for c in element.constraints:
            if isinstance(c, Pins):
                pins.extend(c.identifiers)
            elif isinstance(c, IOStandard):
                iostd = c.name
            elif isinstance(c, Drive):
                drive = c.strength
            elif isinstance(c, Misc):
                misc.append(c.misc)
        out[element.name] = {"pins": pins, "iostd": iostd, "drive": drive, "misc": misc}
    return out


class _AXI4MIGSlaveModel:
    """Small in-order AXI4 slave responder for MIGAXIAdapter tests (one AW/W/B and one AR/R)."""
    def __init__(self, axi):
        self.axi = axi
        self.aw_log = []
        self.ar_log = []
        self.r_log = []

    @passive
    def generator(self):
        axi = self.axi
        aw = None
        w_beats = []
        state = "aw"
        b_active = False
        ar = None
        r_active = False
        r_beat = 0
        while True:
            aw_ready = 1 if state == "aw" else 0
            w_ready  = 1 if state == "w" else 0
            b_valid  = 1 if state == "b" else 0
            ar_ready = 1 if state == "ar" else 0
            r_valid  = 1 if state == "r" else 0
            yield axi.aw.ready.eq(aw_ready)
            yield axi.w.ready.eq(w_ready)
            yield axi.ar.ready.eq(ar_ready)
            yield axi.b.valid.eq(b_valid)
            yield axi.b.resp.eq(RESP_OKAY)
            yield axi.b.id.eq(aw["id"] if aw is not None else 0)
            yield axi.r.valid.eq(r_valid)
            yield axi.r.data.eq(0x11110000 + r_beat)
            yield axi.r.resp.eq(RESP_OKAY)
            yield axi.r.last.eq(1 if (ar is not None and r_beat == ar["len"]) else 0)
            yield axi.r.id.eq(ar["id"] if ar is not None else 0)
            yield
            if aw_ready and (yield axi.aw.valid):
                aw = {}
                for key in ("addr", "len", "size", "burst", "id"):
                    aw[key] = int((yield getattr(axi.aw, key)))
                self.aw_log.append(aw)
                state = "w"
            if w_ready and (yield axi.w.valid):
                w_beats.append((
                    int((yield axi.w.data)),
                    int((yield axi.w.strb)),
                    int((yield axi.w.last)),
                ))
                if len(w_beats) == aw["len"] + 1:
                    aw["beats"] = w_beats
                    state = "b"
            if b_valid and (yield axi.b.ready):
                state = "done"
            if state == "done":
                break
        # Read transaction (clear unused write-channel outputs).
        yield axi.aw.ready.eq(0)
        yield axi.w.ready.eq(0)
        yield axi.b.valid.eq(0)
        for _ in range(500):
            ar_ready = 1 if not r_active else 0
            r_valid = 1 if r_active else 0
            yield axi.ar.ready.eq(ar_ready)
            yield axi.r.valid.eq(r_valid)
            yield axi.r.data.eq(0x11110000 + r_beat)
            yield axi.r.resp.eq(RESP_OKAY)
            yield axi.r.last.eq(1 if (ar is not None and r_beat == ar["len"]) else 0)
            yield axi.r.id.eq(ar["id"] if ar is not None else 0)
            yield
            if ar_ready and (yield axi.ar.valid):
                ar = {}
                for key in ("addr", "len", "size", "burst", "id"):
                    ar[key] = int((yield getattr(axi.ar, key)))
                self.ar_log.append(ar)
                r_active = True
                r_beat = 0
            if r_valid and (yield axi.r.ready):
                self.r_log.append((int((yield axi.r.data)), r_beat, int((yield axi.r.last))))
                r_beat += 1
                if r_beat == ar["len"] + 1:
                    break


class TestRKXCKU5PMIGHelperTclAndPins(unittest.TestCase):
    def test_00_mig_tcl_static_properties(self):
        self.assertTrue(_MIG_TCL_PATH.is_file(), f"Missing MIG Tcl file: {_MIG_TCL_PATH}")
        text = _MIG_TCL_PATH.read_text(encoding="utf-8")
        self.assertIn("create_ip -vendor xilinx.com -name ddr4 -module_name rk_xcku5p_ddr4", text)
        self.assertIn("set obj [get_ips rk_xcku5p_ddr4]", text)
        self.assertIn("set_property -dict [list \\", text)
        self.assertIn("] $obj", text)
        self.assertIn("generate_target all $obj", text)
        self.assertIn("synth_ip $obj", text)

        props = {}
        for m in re.finditer(r"CONFIG\.([A-Za-z0-9_\.]+)\s+\{([^}]*)\}", text):
            props[m.group(1)] = m.group(2)
        required = {
            "C0.DDR4_MemoryPart":       "MT40A512M16LY-075",
            "C0.DDR4_MemoryType":       "Components",
            "C0.DDR4_Slot":             "Single",
            "C0.DDR4_DataWidth":        "32",
            "C0.DDR4_TimePeriod":       "750",
            "C0.DDR4_InputClockPeriod": "5000",
            "C0.DDR4_PhyClockRatio":    "4:1",
            "C0.DDR4_AxiSelection":     "true",
            "C0.DDR4_AxiDataWidth":     "256",
            "C0.DDR4_AxiAddressWidth":  "31",
            "C0.DDR4_AxiIDWidth":       "4",
            "C0.DDR4_AxiNarrowBurst":   "true",
            "C0.DDR4_DataMask":         "DM_NO_DBI",
            "C0.DDR4_MemoryVoltage":    "1.2V",
            "C0.DDR4_Ordering":         "Normal",
            "System_Clock":             "No_Buffer",
            "Reference_Clock":          "Differential",
        }
        for key, value in required.items():
            self.assertIn(key, props, f"Missing MIG Tcl property CONFIG.{key}")
            self.assertEqual(props[key], value, f"Unexpected CONFIG.{key}")

    def test_01_mig_ip_tcl_helper_escape_and_idempotence(self):
        helper = _helper()
        class FakeToolchain:
            def __init__(self):
                self.pre_synthesis_commands = XilinxVivadoCommands()
        class FakePlatform:
            def __init__(self):
                self.toolchain = FakeToolchain()

        platform = FakePlatform()
        helper["add_rk_xcku5p_mig_ip_tcl"](platform)
        n_once = len(platform.toolchain.pre_synthesis_commands)
        self.assertEqual(n_once, len(helper["get_rk_xcku5p_mig_ip_tcl_lines"]()))
        helper["add_rk_xcku5p_mig_ip_tcl"](platform)
        self.assertEqual(len(platform.toolchain.pre_synthesis_commands), n_once)

        resolved = platform.toolchain.pre_synthesis_commands.resolve({})
        formatted = [line.format(build_name="helper_test_top") for line in resolved]
        self.assertEqual(formatted, helper["get_rk_xcku5p_mig_ip_tcl_lines"]())
        joined = "\n".join(formatted)
        self.assertIn("CONFIG.C0.DDR4_MemoryPart {MT40A512M16LY-075}", joined)
        self.assertIn("CONFIG.C0.DDR4_AxiIDWidth {4}", joined)
        self.assertIn("CONFIG.C0.DDR4_AxiNarrowBurst {true}", joined)
        self.assertNotIn("{{MT40A512M16LY-075}}", joined)
        self.assertFalse(any(line.strip().startswith("/") for line in formatted))

    def test_01b_mig_ip_tcl_axi_id_width_rollback_and_validation(self):
        helper = _helper()
        get_lines = helper["get_rk_xcku5p_mig_ip_tcl_lines"]
        add_tcl = helper["add_rk_xcku5p_mig_ip_tcl"]

        class FakeToolchain:
            def __init__(self):
                self.pre_synthesis_commands = XilinxVivadoCommands()

        class FakePlatform:
            def __init__(self):
                self.toolchain = FakeToolchain()

        lines_id4 = get_lines()
        self.assertEqual(lines_id4, get_lines(axi_id_width=4))
        lines_id1 = get_lines(axi_id_width=1)
        self.assertEqual(len(lines_id1), len(lines_id4))
        self.assertIn("CONFIG.C0.DDR4_AxiIDWidth {4}", "\n".join(lines_id4))
        self.assertIn("CONFIG.C0.DDR4_AxiIDWidth {1}", "\n".join(lines_id1))
        self.assertNotIn("CONFIG.C0.DDR4_AxiIDWidth {4}", "\n".join(lines_id1))

        # Only the DDR4_AxiIDWidth line differs between axi_id_width=4 and axi_id_width=1.
        diffs = [(a, b) for a, b in zip(lines_id4, lines_id1) if a != b]
        self.assertEqual(len(diffs), 1)
        self.assertIn("CONFIG.C0.DDR4_AxiIDWidth {4}", diffs[0][0])
        self.assertIn("CONFIG.C0.DDR4_AxiIDWidth {1}", diffs[0][1])

        # Rollback add_rk_xcku5p_mig_ip_tcl(..., axi_id_width=1) escaping, idempotence & conflict guard.
        platform_id1 = FakePlatform()
        add_tcl(platform_id1, axi_id_width=1)
        n_once = len(platform_id1.toolchain.pre_synthesis_commands)
        add_tcl(platform_id1, axi_id_width=1)
        self.assertEqual(len(platform_id1.toolchain.pre_synthesis_commands), n_once)
        resolved = platform_id1.toolchain.pre_synthesis_commands.resolve({})
        formatted = [line.format(build_name="helper_id1_top") for line in resolved]
        self.assertEqual(formatted, lines_id1)
        self.assertIn("CONFIG.C0.DDR4_AxiIDWidth {1}", "\n".join(formatted))
        with self.assertRaises(ValueError):
            add_tcl(platform_id1, axi_id_width=4)

        # Invalid axi_id_width values are rejected cleanly by both helpers.
        for bad in (0, 2, 3, 5, 8, -1, True, False, "4", None):
            with self.subTest(bad_axi_id_width=bad):
                with self.assertRaises(ValueError):
                    get_lines(axi_id_width=bad)
                with self.assertRaises(ValueError):
                    add_tcl(FakePlatform(), axi_id_width=bad)

    @unittest.skipUnless(_has_rk_platform(), "litex_boards.platforms.aliexpress_rk_xcku5p not installed.")
    def test_02_pin_extension_shared_clk200_and_generated_verilog_xdc(self):
        helper = _helper()
        from litex_boards.platforms import aliexpress_rk_xcku5p

        platform = aliexpress_rk_xcku5p.Platform(toolchain="vivado")
        clk200_before = [r for r in platform.constraint_manager.available if r[0] == "clk200"]
        self.assertEqual(len(clk200_before), 1, "Expected exactly one platform clk200 resource.")
        clk200_resource = clk200_before[0]
        clk200_subs = {e.name: e.constraints for e in clk200_resource[2:] if isinstance(e, Subsignal)}
        self.assertEqual(next(c for c in clk200_subs["p"] if isinstance(c, Pins)).identifiers, ["T24"])
        self.assertEqual(next(c for c in clk200_subs["n"] if isinstance(c, Pins)).identifiers, ["U24"])

        helper["add_rk_xcku5p_mig_pins"](platform)
        helper["add_rk_xcku5p_mig_pins"](platform)
        # Idempotent extension and no duplicate clk200 resource.
        self.assertEqual(sum(1 for r in platform.constraint_manager.available if r[0] == "c0_ddr4"), 1)
        self.assertEqual(sum(1 for r in platform.constraint_manager.available if r[0] == "clk200"), 1)

        subs = _subsignal_map(helper["RK_XCKU5P_MIG_IO"])
        expected_counts = {
            "act_n": 1, "adr": 17, "ba": 2, "bg": 1, "cke": 1, "cs_n": 1, "odt": 1,
            "ck_t": 1, "ck_c": 1, "reset_n": 1, "dm_dbi_n": 4, "dq": 32, "dqs_t": 4, "dqs_c": 4,
        }
        self.assertEqual({k: len(v["pins"]) for k, v in subs.items()}, expected_counts)
        pins = {k: v["pins"] for k, v in subs.items()}
        self.assertEqual(pins["dq"][0], "AB26")
        self.assertEqual(pins["dq"][31], "Y18")
        self.assertEqual(pins["dq"][16], "AD19")
        self.assertEqual(pins["adr"][14], "P23")   # WE_B
        self.assertEqual(pins["adr"][15], "AA25")  # CAS_B
        self.assertEqual(pins["adr"][16], "T25")   # RAS_B
        self.assertEqual(pins["ba"], ["P21", "P26"])
        self.assertEqual(pins["bg"], ["R22"])
        self.assertEqual(pins["dm_dbi_n"], ["AE25", "AE22", "AD20", "Y20"])
        self.assertEqual(pins["dqs_t"], ["AC26", "AA22", "AC18", "AB17"])
        self.assertEqual(pins["dqs_c"], ["AD26", "AB22", "AD18", "AC17"])
        self.assertEqual(pins["ck_t"], ["V24"])
        self.assertEqual(pins["ck_c"], ["W24"])
        self.assertEqual(pins["reset_n"], ["P19"])

        for name in ("act_n", "adr", "ba", "bg", "cke", "cs_n", "odt"):
            self.assertEqual(subs[name]["iostd"], "SSTL12_DCI")
            self.assertIn("SLEW=FAST", subs[name]["misc"])
        self.assertEqual(subs["ck_t"]["iostd"], "DIFF_SSTL12_DCI")
        self.assertEqual(subs["ck_c"]["iostd"], "DIFF_SSTL12_DCI")
        for name in ("dm_dbi_n", "dq"):
            self.assertEqual(subs[name]["iostd"], "POD12_DCI")
            self.assertIn("SLEW=FAST", subs[name]["misc"])
        for name in ("dqs_t", "dqs_c"):
            self.assertEqual(subs[name]["iostd"], "DIFF_POD12_DCI")
            self.assertIn("SLEW=FAST", subs[name]["misc"])
        self.assertEqual(subs["reset_n"]["iostd"], "LVCMOS12")
        self.assertEqual(subs["reset_n"]["drive"], 8)
        self.assertNotIn("SLEW=FAST", subs["reset_n"]["misc"])

        # Combined MIGCRG + RKXCKU5PMIG elaboration: MIG top port names/backtraces and XDC.
        crg = helper["MIGCRG"](platform, sys_clk_freq=100e6, npu_clk_freq=None, with_cdc_xdc=False)
        mig = helper["RKXCKU5PMIG"](platform, clk200_i=crg.mig_clk200_i, sys_rst=crg.mig_sys_rst)
        self.assertEqual([c.name for c in mig.make_mem_status().get_csrs()], ["ready"])
        class Top(LiteXModule):
            def __init__(self):
                self.submodules.crg = crg
                self.submodules.mig = mig
        top = Top()
        fragment = top.get_fragment()
        ios = set(platform.constraint_manager.get_io_signals())
        platform.finalize(fragment)
        v = platform.get_verilog(fragment, name="rk_xcku5p_mig_helper_test", ios=ios)
        verilog = str(v)
        named_sc, named_pc = platform.resolve_signals(v.ns)
        xdc = _build_xdc(named_sc, named_pc)

        # Exact top-level port names matching the generated MIG IP stub.
        for port_decl in (
            "output wire          c0_ddr4_act_n",
            "output wire   [16:0] c0_ddr4_adr",
            "output wire    [1:0] c0_ddr4_ba",
            "output wire          c0_ddr4_bg",
            "output wire          c0_ddr4_cke",
            "output wire          c0_ddr4_cs_n",
            "output wire          c0_ddr4_odt",
            "output wire          c0_ddr4_ck_t",
            "output wire          c0_ddr4_ck_c",
            "output wire          c0_ddr4_reset_n",
            "inout  wire    [3:0] c0_ddr4_dm_dbi_n",
            "inout  wire   [31:0] c0_ddr4_dq",
            "inout  wire    [3:0] c0_ddr4_dqs_t",
            "inout  wire    [3:0] c0_ddr4_dqs_c",
        ):
            self.assertIn(port_decl, verilog)
        self.assertEqual(len(re.findall(r"\binput\s+wire\s+clk200_p\b", verilog)), 1)
        self.assertEqual(len(re.findall(r"\binput\s+wire\s+clk200_n\b", verilog)), 1)
        module_header = verilog[:verilog.find(");")]
        self.assertNotIn("c0_ddr4_s_axi_awaddr", module_header)

        # MIG instance port mapping (no region ports on MIG) and shared buffered 200 MHz clock.
        self.assertRegex(verilog, r"rk_xcku5p_ddr4 rk_xcku5p_ddr4\s*\(")
        for inst_port in (
            "c0_ddr4_act_n", "c0_ddr4_adr", "c0_ddr4_dq", "c0_ddr4_dqs_t", "c0_ddr4_dqs_c",
            "c0_ddr4_dm_dbi_n", "c0_ddr4_aresetn", "c0_init_calib_complete",
            "c0_ddr4_ui_clk", "c0_ddr4_ui_clk_sync_rst", "dbg_clk", "dbg_bus",
            "c0_ddr4_s_axi_awaddr", "c0_ddr4_s_axi_araddr", "c0_ddr4_s_axi_wdata",
            "c0_ddr4_s_axi_rdata",
        ):
            self.assertRegex(verilog, rf"\.{inst_port}\s*\(")
        self.assertNotIn(".c0_ddr4_s_axi_awregion", verilog)
        self.assertNotIn(".c0_ddr4_s_axi_arregion", verilog)
        self.assertEqual(len(re.findall(r"(?m)^\s*IBUFDS\s+IBUFDS\s*\(", verilog)), 1)
        m_clk = re.search(r"\.c0_sys_clk_i\s*\(([^)]+)\)", verilog)
        m_mmcm = re.search(r"\.CLKIN1\s*\(([^)]+)\)", verilog)
        self.assertIsNotNone(m_clk)
        self.assertIsNotNone(m_mmcm)
        self.assertEqual(m_clk.group(1), m_mmcm.group(1))
        self.assertRegex(verilog, r"\.c0_ddr4_aresetn\s*\(")
        self.assertRegex(verilog, r"\.sys_rst\s*\(")

        # Generated XDC constraints (exact MIG logical pin order and IO standards).
        for expected_xdc in (
            "set_property LOC AB26 [get_ports {c0_ddr4_dq[0]}]",
            "set_property LOC Y18 [get_ports {c0_ddr4_dq[31]}]",
            "set_property LOC P23 [get_ports {c0_ddr4_adr[14]}]",
            "set_property LOC AA25 [get_ports {c0_ddr4_adr[15]}]",
            "set_property LOC T25 [get_ports {c0_ddr4_adr[16]}]",
            "set_property LOC V24 [get_ports {c0_ddr4_ck_t}]",
            "set_property LOC AC26 [get_ports {c0_ddr4_dqs_t[0]}]",
            "set_property LOC AD26 [get_ports {c0_ddr4_dqs_c[0]}]",
            "set_property LOC P19 [get_ports {c0_ddr4_reset_n}]",
            "set_property IOSTANDARD POD12_DCI [get_ports {c0_ddr4_dq[0]}]",
            "set_property IOSTANDARD DIFF_POD12_DCI [get_ports {c0_ddr4_dqs_t[0]}]",
            "set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_adr[14]}]",
            "set_property IOSTANDARD LVCMOS12 [get_ports {c0_ddr4_reset_n}]",
            "set_property DRIVE 8 [get_ports {c0_ddr4_reset_n}]",
            "set_property SLEW FAST [get_ports {c0_ddr4_dq[0]}]",
            "set_property LOC T24 [get_ports {clk200_p}]",
            "set_property LOC U24 [get_ports {clk200_n}]",
        ):
            self.assertIn(expected_xdc, xdc)
        # No duplicate constraints from reusing clk200 or double-calling the extension helper.
        for port in ("clk200_p", "clk200_n", "c0_ddr4_dq[0]", "c0_ddr4_adr[14]"):
            self.assertEqual(
                len(re.findall(rf"set_property LOC \w+ \[get_ports \{{{re.escape(port)}\}}\]", xdc)),
                1,
                f"Duplicate LOC constraint for {port}",
            )

    @unittest.skipUnless(_has_rk_platform(), "litex_boards.platforms.aliexpress_rk_xcku5p not installed.")
    def test_02b_migcrg_sync_npu_and_extended_cdc_hook(self):
        helper = _helper()
        from litex_boards.platforms import aliexpress_rk_xcku5p

        # Synchronous NPU clock (npu == sys) has no async cd_npu / no CDC wrapper needed.
        platform_sync = aliexpress_rk_xcku5p.Platform(toolchain="vivado")
        crg_sync = helper["MIGCRG"](
            platform_sync, sys_clk_freq=100e6, npu_clk_freq=100e6, with_cdc_xdc=False,
        )
        self.assertFalse(crg_sync.has_npu_cd)
        self.assertFalse(hasattr(crg_sync, "cd_npu"))
        self.assertFalse(hasattr(crg_sync, "cd_npu_raw"))
        self.assertEqual(crg_sync.ui_clk_freq, helper["RK_XCKU5P_MIG_UI_CLK_FREQ"])
        self.assertIsInstance(crg_sync.mig_clk200_i, Signal)
        self.assertIsInstance(crg_sync.mig_sys_rst, Signal)

        # Extended _cdc_xdc hook accepts multi-domain options and registers the installer once.
        platform_async = aliexpress_rk_xcku5p.Platform(toolchain="vivado")
        crg_async = helper["MIGCRG"](
            platform_async,
            sys_clk_freq    = 100e6,
            npu_clk_freq    = 125e6,
            with_cdc_xdc    = True,
            ui_clk_freq     = helper["RK_XCKU5P_MIG_UI_CLK_FREQ"],
            cdc_extra_clk_domains  = {"ui": helper["RK_XCKU5P_MIG_UI_CLK_FREQ"]},
            cdc_quiet_clock_groups = ("ui_clk",),
        )
        self.assertTrue(crg_async.has_npu_cd)
        self.assertTrue(crg_async.cdc_xdc_installed)
        self.assertTrue(getattr(platform_async.toolchain, "_litenpu_npu_cdc_xdc_installed", False))
        self.assertAlmostEqual(crg_async.npu_clk_freq, 125e6)
        self.assertEqual(helper["MIGCRG"].__name__, "MIGCRG")

    def test_03_mig_axi_adapter_inbounds_and_oob(self):
        helper = _helper()
        MIGAXIAdapter = helper["MIGAXIAdapter"]

        class Dut(Module):
            def __init__(self):
                self.s_axi = AXIInterface(data_width=256, address_width=48, id_width=1, version="axi4")
                self.m_axi = AXIInterface(data_width=256, address_width=31, id_width=1, version="axi4")
                self.submodules.adapter = MIGAXIAdapter(self.s_axi, self.m_axi)

        dut = Dut()
        model = _AXI4MIGSlaveModel(dut.m_axi)
        seen = {"aw": 0, "w": 0, "ar": 0}

        @passive
        def monitor():
            while True:
                yield
                if (yield dut.m_axi.aw.valid):
                    seen["aw"] += 1
                if (yield dut.m_axi.w.valid):
                    seen["w"] += 1
                if (yield dut.m_axi.ar.valid):
                    seen["ar"] += 1

        def send_aw(addr, length, awid):
            w = dut.s_axi
            yield w.aw.addr.eq(addr)
            yield w.aw.len.eq(length)
            yield w.aw.size.eq(5)
            yield w.aw.burst.eq(1)
            yield w.aw.id.eq(awid)
            yield w.aw.valid.eq(1)
            for _ in range(100):
                yield
                if (yield w.aw.ready):
                    break
            else:
                raise AssertionError("AW timeout")
            yield w.aw.valid.eq(0)

        def send_w(beats):
            w = dut.s_axi
            for data, strb, last in beats:
                yield w.w.data.eq(data)
                yield w.w.strb.eq(strb)
                yield w.w.last.eq(last)
                yield w.w.valid.eq(1)
                for _ in range(100):
                    yield
                    if (yield w.w.ready):
                        break
                else:
                    raise AssertionError("W timeout")
            yield w.w.valid.eq(0)

        def recv_b():
            w = dut.s_axi
            yield w.b.ready.eq(1)
            for _ in range(100):
                yield
                if (yield w.b.valid):
                    resp = int((yield w.b.resp))
                    bid = int((yield w.b.id))
                    yield w.b.ready.eq(0)
                    return resp, bid
            raise AssertionError("B timeout")

        def send_ar(addr, length, arid):
            w = dut.s_axi
            yield w.ar.addr.eq(addr)
            yield w.ar.len.eq(length)
            yield w.ar.size.eq(5)
            yield w.ar.burst.eq(1)
            yield w.ar.id.eq(arid)
            yield w.ar.valid.eq(1)
            for _ in range(100):
                yield
                if (yield w.ar.ready):
                    break
            else:
                raise AssertionError("AR timeout")
            yield w.ar.valid.eq(0)

        def recv_r(nbeats):
            w = dut.s_axi
            got = []
            yield w.r.ready.eq(1)
            for _ in range(200):
                yield
                if (yield w.r.valid):
                    got.append((
                        int((yield w.r.data)),
                        int((yield w.r.resp)),
                        int((yield w.r.last)),
                        int((yield w.r.id)),
                    ))
                    if len(got) == nbeats:
                        break
            else:
                raise AssertionError("R timeout")
            yield w.r.ready.eq(0)
            return got

        def tb():
            # 1) In-range write (ID=1, 2 beats) passes through with exact fields.
            yield from send_aw(0x1234_7820, 1, 1)
            yield from send_w([
                (0xdeadbeef00000000, 0xffffffff, 0),
                (0xdeadbeef00000001, 0xffffffff, 1),
            ])
            self.assertEqual((yield from recv_b()), (RESP_OKAY, 1))
            # 2) OOB write (bit 47 set): consumes all W beats, no MIG traffic, DECERR B.
            yield from send_aw((1 << 47) | 0x40, 1, 1)
            yield from send_w([
                (0x1111000000000000, 0xffffffff, 0),
                (0x2222000000000000, 0xffffffff, 1),
            ])
            self.assertEqual((yield from recv_b()), (RESP_DECERR, 1))
            # 3) In-range read passes through with exact fields.
            yield from send_ar(0x7abc_def0, 1, 1)
            r = yield from recv_r(2)
            self.assertEqual(r, [(0x11110000, RESP_OKAY, 0, 1), (0x11110001, RESP_OKAY, 1, 1)])
            # 4) OOB read (bit 31 set): ARLEN+1 error beats, no MIG traffic.
            yield from send_ar(1 << 31, 1, 1)
            r = yield from recv_r(2)
            self.assertEqual(r, [
                (0, RESP_DECERR, 0, 1),
                (0, RESP_DECERR, 1, 1),
            ])
            for _ in range(5):
                yield

        run_simulation(dut, [tb(), model.generator(), monitor()], clocks={"sys": 10})
        self.assertEqual(len(model.aw_log), 1)
        self.assertEqual(model.aw_log[0]["addr"], 0x1234_7820)
        self.assertEqual(model.aw_log[0]["len"], 1)
        self.assertEqual(model.aw_log[0]["beats"], [
            (0xdeadbeef00000000, 0xffffffff, 0),
            (0xdeadbeef00000001, 0xffffffff, 1),
        ])
        self.assertEqual(len(model.ar_log), 1)
        self.assertEqual(model.ar_log[0]["addr"], 0x7abc_def0)
        self.assertEqual(model.ar_log[0]["len"], 1)
        self.assertEqual(seen, {"aw": 1, "w": 2, "ar": 1})

    def test_04_mig_mem_status_sync_and_csr_name(self):
        helper = _helper()
        MIGMemStatus = helper["MIGMemStatus"]

        class Top(LiteXModule):
            def __init__(self):
                self.calib    = Signal()
                self.sync_rst = Signal()
                self.aresetn  = Signal()
                self.mem_status = MIGMemStatus(self.calib, self.sync_rst, self.aresetn)

        top = Top()
        csrs = top.get_csrs()
        self.assertEqual([c.name for c in csrs], ["mem_status_ready"])
        self.assertEqual(csrs[0].size, 1)

        def tb():
            yield top.calib.eq(0)
            yield top.sync_rst.eq(1)
            yield top.aresetn.eq(0)
            for _ in range(4):
                yield
            self.assertEqual((yield top.mem_status.ready), 0)
            # Calibration complete + UI reset released + AXI reset released -> synchronized ready.
            yield top.calib.eq(1)
            yield top.sync_rst.eq(0)
            yield top.aresetn.eq(1)
            for _ in range(4):
                yield
            self.assertEqual((yield top.mem_status.ready), 1)
            # Any deasserting condition clears ready after synchronization.
            yield top.sync_rst.eq(1)
            for _ in range(4):
                yield
            self.assertEqual((yield top.mem_status.ready), 0)
            yield top.sync_rst.eq(0)
            for _ in range(4):
                yield
            self.assertEqual((yield top.mem_status.ready), 1)
            yield top.aresetn.eq(0)
            for _ in range(4):
                yield
            self.assertEqual((yield top.mem_status.ready), 0)

        run_simulation(top, [tb()], clocks={"sys": 10})

    def test_05_cpu_axi_memory_bridge_gating_mapping_and_errors(self):
        helper = _helper()
        CPUAXIMemoryBridge = helper["CPUAXIMemoryBridge"]

        class Dut(Module):
            def __init__(self):
                self.wb = wishbone.Interface(data_width=32, adr_width=30, addressing="word")
                self.axi = AXIInterface(data_width=256, address_width=48, id_width=1, version="axi4")
                self.mem_ready = Signal()
                self.submodules.bridge = CPUAXIMemoryBridge(
                    self.wb, self.axi, self.mem_ready, timeout_cycles=8,
                )

        dut = Dut()
        mem = {}
        aw_log = []
        ar_log = []

        @passive
        def axi_slave():
            axi = dut.axi
            awq = []
            bq = []
            rq = []
            while True:
                aw_ready = 1 if (not awq and len(bq) < 4) else 0
                w_ready  = 1 if len(bq) < 4 else 0
                ar_ready = 1 if len(rq) < 4 else 0
                b_valid  = 1 if bq else 0
                r_valid  = 1 if rq else 0
                yield axi.aw.ready.eq(aw_ready)
                yield axi.w.ready.eq(w_ready)
                yield axi.ar.ready.eq(ar_ready)
                yield axi.b.valid.eq(b_valid)
                yield axi.b.resp.eq(RESP_OKAY)
                yield axi.b.id.eq(bq[0][0] if bq else 0)
                yield axi.r.valid.eq(r_valid)
                yield axi.r.data.eq(rq[0][1] if rq else 0)
                yield axi.r.resp.eq(RESP_OKAY)
                yield axi.r.last.eq(1)
                yield axi.r.id.eq(rq[0][0] if rq else 0)
                yield
                if aw_ready and (yield axi.aw.valid):
                    addr = int((yield axi.aw.addr))
                    awq.append({
                        "addr": addr,
                        "len":  int((yield axi.aw.len)),
                        "size": int((yield axi.aw.size)),
                        "id":   int((yield axi.aw.id)),
                    })
                    aw_log.append(addr)
                if w_ready and (yield axi.w.valid):
                    data = int((yield axi.w.data))
                    strb = int((yield axi.w.strb))
                    last = int((yield axi.w.last))
                    if last:
                        tx = awq.pop(0)
                        base = tx["addr"] & ~31
                        word = mem.get(base, 0)
                        for byte_i in range(32):
                            if (strb >> byte_i) & 1:
                                mask = 0xFF << (8 * byte_i)
                                word = (word & ~mask) | (data & mask)
                        mem[base] = word
                        bq.append((tx["id"],))
                if b_valid and (yield axi.b.ready):
                    bq.pop(0)
                if ar_ready and (yield axi.ar.valid):
                    addr = int((yield axi.ar.addr))
                    ar_log.append(addr)
                    rq.append((int((yield axi.ar.id)), mem.get(addr & ~31, 0)))
                if r_valid and (yield axi.r.ready):
                    rq.pop(0)

        def wb_access(adr, we=0, dat_w=0, max_cycles=100):
            wb = dut.wb
            yield wb.adr.eq(adr)
            yield wb.we.eq(we)
            yield wb.dat_w.eq(dat_w)
            yield wb.sel.eq(0xF)
            yield wb.cyc.eq(1)
            yield wb.stb.eq(1)
            for cycles in range(1, max_cycles + 1):
                yield
                if (yield wb.ack) or (yield wb.err):
                    err = int((yield wb.err))
                    dat_r = int((yield wb.dat_r))
                    yield wb.cyc.eq(0)
                    yield wb.stb.eq(0)
                    yield
                    return err, dat_r, cycles
            raise AssertionError("Wishbone access timeout")

        def tb():
            # Gating: request stalls while MIG not ready; no AXI command issued; then completes.
            wb = dut.wb
            yield dut.mem_ready.eq(0)
            yield wb.adr.eq(0x1000_0000)  # CPU byte 0x4000_0000
            yield wb.we.eq(0)
            yield wb.sel.eq(0xF)
            yield wb.cyc.eq(1)
            yield wb.stb.eq(1)
            for _ in range(5):
                yield
                self.assertEqual((yield wb.ack), 0)
                self.assertEqual((yield wb.err), 0)
            self.assertEqual(ar_log, [])
            yield dut.mem_ready.eq(1)
            for _ in range(100):
                yield
                if (yield wb.ack):
                    break
            else:
                raise AssertionError("No Wishbone ACK after mem_ready")
            self.assertEqual((yield wb.err), 0)
            self.assertEqual((yield wb.dat_r), 0)
            yield wb.cyc.eq(0)
            yield wb.stb.eq(0)
            yield
            self.assertEqual(ar_log, [0x0])

            # Write mapping: CPU byte 0x4000_0010 (word 0x1000_0004) -> offset 0x10 -> wide 0x00.
            # CPU byte 0x4000_0020 (word 0x1000_0008) -> offset 0x20 -> wide 0x20.
            self.assertEqual((yield from wb_access(0x1000_0004, we=1, dat_w=0x1234_5678))[0], 0)
            self.assertEqual((yield from wb_access(0x1000_0008, we=1, dat_w=0xdead_beef))[0], 0)
            self.assertEqual(aw_log, [0x00, 0x20])
            err, dat, _ = yield from wb_access(0x1000_0004)
            self.assertEqual((err, dat), (0, 0x1234_5678))
            err, dat, _ = yield from wb_access(0x1000_0008)
            self.assertEqual((err, dat), (0, 0xdead_beef))
            self.assertEqual(ar_log, [0x0, 0x0, 0x20])
            self.assertTrue(all((a >> 32) == 0 for a in aw_log + ar_log))

            # Top of 1 GiB window: CPU byte 0x7FFF_FFFC -> flat wide AXI 0x3FFF_FFE0.
            err, _, _ = yield from wb_access(0x1FFF_FFFF, we=1, dat_w=0xABCD_0123)
            self.assertEqual(err, 0)
            self.assertEqual(aw_log[-1], 0x3FFF_FFE0)
            self.assertEqual((aw_log[-1] >> 32), 0)

            # Bounded readiness timeout -> Wishbone error, no AXI command.
            aw_before = len(aw_log)
            ar_before = len(ar_log)
            yield dut.mem_ready.eq(0)
            err, _, cycles = yield from wb_access(0x1000_0010, max_cycles=40)
            self.assertEqual(err, 1)
            self.assertLessEqual(cycles, 12)
            self.assertEqual((len(aw_log), len(ar_log)), (aw_before, ar_before))

            # Out-of-window Wishbone addresses -> immediate error, no AXI command.
            yield dut.mem_ready.eq(1)
            err_below, _, cycles_below = yield from wb_access(0x0FFF_FFFF, max_cycles=20)
            err_above, _, cycles_above = yield from wb_access(0x2000_0000, max_cycles=20)
            self.assertEqual((err_below, err_above), (1, 1))
            self.assertLessEqual(cycles_below, 3)
            self.assertLessEqual(cycles_above, 3)
            self.assertEqual((len(aw_log), len(ar_log)), (aw_before, ar_before))

        run_simulation(dut, [tb(), axi_slave()], clocks={"sys": 10})
        self.assertEqual((mem[0x0] >> 128) & 0xFFFFFFFF, 0x1234_5678)
        self.assertEqual((mem[0x20] & 0xFFFFFFFF), 0xdead_beef)
        self.assertEqual((mem[0x3FFF_FFE0] >> 224) & 0xFFFFFFFF, 0xABCD_0123)


if __name__ == "__main__":
    unittest.main()
