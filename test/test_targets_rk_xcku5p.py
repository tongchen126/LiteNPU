#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""AliExpress RK-XCKU5P (XCKU5P) bare-metal / RISC-V Linux / PCIe target elaboration checks.

Targets are only executed through `subprocess` (no `litenpu.targets` imports), and only elaborated
with `--no-compile` (no Vivado, no software compilation).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from litenpu.common import get_build_dir, get_tool_env

_REPO_ROOT   = Path(__file__).resolve().parent.parent
_TARGETS_DIR = _REPO_ROOT / "targets"
_BAREMETAL   = _TARGETS_DIR / "rk_xcku5p_litenpu_baremetal.py"
_LINUX       = _TARGETS_DIR / "rk_xcku5p_litenpu_riscv_linux.py"
_PCIE        = _TARGETS_DIR / "rk_xcku5p_litenpu_pcie.py"

# Subprocess wrapper that records the `controller_settings` passed to `SoCCore.add_sdram()`
# while running a target script unchanged (keeps targets out of the test process).
_SDRAM_CAPTURE_WRAPPER = r"""
import json, os, runpy, sys
from litex.soc.integration.soc_core import SoCCore

recorded = []
_orig_add_sdram = SoCCore.add_sdram

def _capture_add_sdram(self, *args, **kwargs):
    settings = kwargs.get("controller_settings")
    module = kwargs.get("module")
    recorded.append({
        "name": args[0] if args else kwargs.get("name"),
        "module": type(module).__name__ if module is not None else None,
        "size": kwargs.get("size"),
        "l2_cache_size": kwargs.get("l2_cache_size"),
        "controller_settings": None if settings is None else {
            key: getattr(settings, key) for key in (
                "cmd_buffer_depth", "cmd_buffer_buffered", "read_time", "write_time",
                "refresh_postponing", "with_auto_precharge", "with_bandwidth",
            )
        },
    })
    return _orig_add_sdram(self, *args, **kwargs)

SoCCore.add_sdram = _capture_add_sdram
target = sys.argv[1]
sys.argv = [target] + sys.argv[2:]
runpy.run_path(target, run_name="__main__")
with open(os.environ["LITENPU_SDRAM_CAPTURE_JSON"], "w", encoding="utf-8") as f:
    json.dump(recorded, f, indent=2)
"""


def _has_rk_platform() -> bool:
    try:
        return importlib.util.find_spec("litex_boards.platforms.aliexpress_rk_xcku5p") is not None
    except (ModuleNotFoundError, ImportError, ValueError):
        return False


def _scripts_dir() -> Path | None:
    try:
        spec = importlib.util.find_spec("litex_boards")
    except (ModuleNotFoundError, ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    d = Path(spec.origin).resolve().parent.parent / ".github" / "scripts"
    return d if d.is_dir() else None


def _parse_csr(path: Path) -> tuple[dict[str, str], dict[str, int], dict[str, tuple[int, int]]]:
    consts: dict[str, str]  = {}
    bases:  dict[str, int]  = {}
    regions: dict[str, tuple[int, int]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "constant":
                consts[row[1].lower()] = row[2]
            elif row[0] == "csr_base":
                bases[row[1].lower()] = int(row[2], 0)
            elif row[0] == "memory_region":
                regions[row[1].lower()] = (int(row[2], 0), int(row[3], 0))
    return consts, bases, regions


@unittest.skipUnless(_has_rk_platform(), "litex_boards.platforms.aliexpress_rk_xcku5p not installed.")
class TestRKXCKU5PTargets(unittest.TestCase):
    def _elaborate(
        self, case: str, target: Path, *extra: str,
        trap_sbt: bool = False, capture_sdram: bool = False,
    ) -> Path:
        out = get_build_dir("test_targets_rk_xcku5p", case)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        env = get_tool_env()
        trap_log = out / "sbt_trap.log"
        if trap_sbt:
            trap_dir = out / "sbt_trap_bin"
            trap_dir.mkdir()
            trap = trap_dir / "sbt"
            trap.write_text(
                "#!/bin/sh\n"
                'if [ -n "$SBT_TRAP_LOG" ]; then echo "SBT_INVOKED: $*" >> "$SBT_TRAP_LOG"; fi\n'
                "exit 97\n",
                encoding="utf-8",
            )
            trap.chmod(0o755)
            env["PATH"] = f"{trap_dir}{os.pathsep}{env.get('PATH', '')}"
            env["SBT_TRAP_LOG"] = str(trap_log)
        target_args = ["--build", "--no-compile", "--output-dir", str(out), *extra]
        if capture_sdram:
            capture_path = out / "sdram_controller_capture.json"
            env["LITENPU_SDRAM_CAPTURE_JSON"] = str(capture_path)
            cmd = [sys.executable, "-c", _SDRAM_CAPTURE_WRAPPER, str(target), *target_args]
        else:
            cmd = [sys.executable, str(target), *target_args]
        proc = subprocess.run(
            cmd, cwd=_REPO_ROOT, env=env, capture_output=True, text=True,
            timeout=900, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"{cmd} failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}",
        )
        if trap_sbt and trap_log.is_file() and trap_log.read_text(encoding="utf-8").strip() != "":
            log = trap_log.read_text(encoding="utf-8")
            self.fail(f"Target invoked `sbt` (expected pre-generated netlist):\n{log}")
        if capture_sdram:
            self.assertTrue(
                (out / "sdram_controller_capture.json").is_file(),
                f"sdram controller capture missing in {out}",
            )
        self.assertTrue((out / "csr.csv").is_file(), f"csr.csv missing in {out}")
        return out

    def _assert_tuned_sdram(self, out: Path) -> None:
        capture = json.loads((out / "sdram_controller_capture.json").read_text(encoding="utf-8"))
        self.assertEqual(len(capture), 1, f"Unexpected add_sdram() calls: {capture}")
        record = capture[0]
        self.assertEqual(record["name"], "sdram")
        self.assertEqual(record["module"], "MT40A512M16")
        self.assertEqual(record["size"], 0x4000_0000)
        self.assertEqual(record["l2_cache_size"], 0)
        self.assertEqual(record["controller_settings"], {
            "cmd_buffer_depth": 16,
            "cmd_buffer_buffered": False,
            "read_time": 128,
            "write_time": 64,
            "refresh_postponing": 4,
            "with_auto_precharge": True,
            "with_bandwidth": False,
        })
        # Effective elaboration signatures of the tuned settings in the generated controller RTL.
        gw = (out / "gateware" / "aliexpress_rk_xcku5p.v").read_text(encoding="utf-8")
        self.assertRegex(gw, r"\w*time0 <= 7'd127;")
        self.assertRegex(gw, r"\w*time1 <= 6'd63;")
        self.assertRegex(gw, r"\w*postponer_count <= 3'd3;")
        self.assertRegex(
            gw,
            r"\w*bankmachine0_syncfifo0_writable = "
            r"\(\w*bankmachine0_level != 5'd16\);",
        )

    def test_00_parser_style_and_alignment(self) -> None:
        scripts = _scripts_dir()
        if scripts is None:
            self.skipTest("litex-boards .github/scripts directory not found.")
        for script_name, fn_name in (
            ("check_target_parser_style.py",     "check_target"),
            ("check_target_parser_alignment.py", "check_file"),
        ):
            spec = importlib.util.spec_from_file_location(script_name[:-3], scripts / script_name)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for target in (_BAREMETAL, _LINUX, _PCIE):
                self.assertTrue(target.is_file(), f"Missing target script: {target}")
                issues = getattr(mod, fn_name)(target)
                self.assertEqual(issues, [], f"{script_name} reported issues: {issues}")

    def test_01_baremetal_default(self) -> None:
        out = self._elaborate("bm_default", _BAREMETAL, capture_sdram=True)
        self._assert_tuned_sdram(out)
        consts, bases, regions = _parse_csr(out / "csr.csv")
        self.assertEqual(consts["litenpu_dma_bus_width"], "256")
        self.assertEqual(
            (consts["litenpu_tile_m"], consts["litenpu_tile_n"], consts["litenpu_tile_k"]),
            ("32", "32", "32"),
        )
        self.assertEqual(consts["litenpu_simd_k"], "16")
        self.assertEqual(consts["litenpu_lanes_n"], "16")
        self.assertEqual(consts["litenpu_onchip_arena_kb"], "128")
        self.assertEqual(consts["litenpu_mem_is_device_local"], "0")
        self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))
        self.assertIn("config_cpu_variant_standard", consts)
        # SYSMONE4 constants come from `USPSystemMonitor` (`add_litenpu_sysmon_constants`).
        self.assertEqual(consts["litenpu_xadc_temp_scale"], "507592")
        self.assertEqual(consts["litenpu_xadc_temp_offset"], "279427")
        self.assertEqual(consts["litenpu_xadc_adc_divisor"], "1024")
        self.assertEqual(consts["litenpu_xadc_voltage_scale"], "3000")
        self.assertEqual(consts["litenpu_xadc_voltage_divisor"], "1024")
        self.assertEqual(consts["litenpu_jtag_cable"], "ft2232")
        self.assertIn("xadc", bases)
        gw = (out / "gateware" / "aliexpress_rk_xcku5p.v").read_text(encoding="utf-8")
        self.assertIn("SYSMONE4", gw)
        self.assertIn("BUFGCE_DIV", gw)

    def test_02_baremetal_options(self) -> None:
        out = self._elaborate(
            "bm_options", _BAREMETAL,
            "--npu-clk-freq", "150e6", "--features", "FULL", "--num-cores", "2",
            "--with-spi-sdcard", "--with-litenpu-irq", "--with-dna", "--with-buttons", "--with-spi-flash",
        )
        consts, bases, _ = _parse_csr(out / "csr.csv")
        self.assertEqual(consts["litenpu_npu_clk_freq"], "150000000")
        self.assertEqual(consts["litenpu_num_cores"], "2")
        for name in ("litenpu", "litenpu1", "spisdcard", "spiflash", "dna", "buttons"):
            self.assertIn(name, bases, f"CSR bank `{name}` missing")

    def test_03_riscv_linux_native_cpu_memory(self) -> None:
        out = self._elaborate("linux", _LINUX, "--with-sdcard", trap_sbt=True, capture_sdram=True)
        self._assert_tuned_sdram(out)
        consts, bases, regions = _parse_csr(out / "csr.csv")
        self.assertIn("config_cpu_type_vexriscv_smp", consts)
        self.assertIn("config_cpu_variant_linux", consts)
        self.assertEqual(consts["litenpu_dma_bus_width"], "256")
        self.assertEqual(
            (consts["litenpu_tile_m"], consts["litenpu_tile_n"], consts["litenpu_tile_k"]),
            ("32", "32", "32"),
        )
        self.assertEqual(consts["litenpu_simd_k"], "16")
        self.assertEqual(consts["litenpu_lanes_n"], "16")
        self.assertEqual(consts["litenpu_onchip_arena_kb"], "128")
        self.assertEqual(consts["litenpu_feature_mask"], "3")
        self.assertEqual(consts["litenpu_num_cores"], "1")
        self.assertEqual(consts["litenpu_mem_is_device_local"], "0")
        self.assertEqual(consts["litenpu_dma_phys_offset_lo"], str(0x40000000))
        self.assertEqual(consts["litenpu_dma_phys_offset_hi"], "0")
        self.assertEqual(consts["litenpu_interrupt"], "3")
        self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))
        self.assertIn("sdcard", bases)
        self.assertIn("litenpu", bases)
        self.assertTrue((out / "soc.json").is_file())
        soc = json.loads((out / "soc.json").read_text(encoding="utf-8"))
        self.assertEqual(soc["memories"]["main_ram"]["base"], 0x40000000)
        self.assertEqual(soc["memories"]["main_ram"]["size"], 0x40000000)

        # Default CPU memory path must be the pre-generated zero-`sbt` native 128-bit cluster,
        # adapted to the 256-bit DDR4 controller, not the Wishbone-memory fallback.
        tcl = (out / "gateware" / "aliexpress_rk_xcku5p.tcl").read_text(encoding="utf-8")
        self.assertIn("_Ldw128_Ood.v", tcl)
        self.assertNotIn("_Ood_Wm.v", tcl)
        self.assertNotIn("Ldw256", tcl)
        gw = (out / "gateware" / "aliexpress_rk_xcku5p.v").read_text(encoding="utf-8")
        self.assertIn("VexRiscvLitexSmpCluster_Cc1_Iw32Is4096Iy1_Dw32Ds4096Dy1_ITs4DTs4_Ldw128_Ood", gw)
        self.assertNotIn("_Ood_Wm", gw)
        self.assertIn("rk_ibus_upconverter (LiteDRAMNativePortUpConverter)", gw)
        self.assertIn("rk_dbus_upconverter (LiteDRAMNativePortUpConverter)", gw)
        self.assertRegex(gw, r"\.iBridge_dram_cmd_payload_addr\s*\([A-Za-z0-9_]+_cpu_ibus_cmd_payload_addr\)")
        self.assertRegex(gw, r"\.dBridge_dram_cmd_payload_addr\s*\([A-Za-z0-9_]+_cpu_dbus_cmd_payload_addr\)")
        self.assertRegex(gw, r"assign [A-Za-z0-9_]+_litedramnativeport0_cmd_valid = [A-Za-z0-9_]+_ibus_cmd_valid;")
        self.assertRegex(gw, r"assign [A-Za-z0-9_]+_litedramnativeport1_cmd_valid = [A-Za-z0-9_]+_dbus_cmd_valid;")
        self.assertNotIn("No Direct Memory Bus", gw)

    def test_03b_riscv_linux_wishbone_fallback(self) -> None:
        out = self._elaborate("linux_wishbone", _LINUX, "--with-wishbone-memory", trap_sbt=True)
        consts, _, regions = _parse_csr(out / "csr.csv")
        self.assertIn("config_cpu_variant_linux", consts)
        self.assertEqual(consts["litenpu_dma_bus_width"], "256")
        self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))
        tcl = (out / "gateware" / "aliexpress_rk_xcku5p.tcl").read_text(encoding="utf-8")
        self.assertIn("_Ood_Wm.v", tcl)
        self.assertNotIn("_Ldw128_Ood.v", tcl)
        gw = (out / "gateware" / "aliexpress_rk_xcku5p.v").read_text(encoding="utf-8")
        self.assertIn("_Ood_Wm", gw)
        self.assertNotIn("rk_ibus_upconverter", gw)

    def test_04_pcie_default(self) -> None:
        out = self._elaborate("pcie_default", _PCIE, "--driver", capture_sdram=True)
        self._assert_tuned_sdram(out)
        consts, bases, _ = _parse_csr(out / "csr.csv")
        expected = {
            "ctrl": 0xF0000000, "litenpu": 0xF0002000, "pcie_dma0": 0xF0002800,
            "pcie_msi": 0xF0003000, "pcie_phy": 0xF0003800, "vram_dma": 0xF0005800,
            "xadc": 0xF0006000,
        }
        for name, addr in expected.items():
            self.assertEqual(bases.get(name), addr, f"{name} base mismatch")
        self.assertEqual(consts["litenpu_mem_is_device_local"], "1")
        self.assertEqual(consts["litenpu_vram_bytes_lo"], str(2 * 1024**3))
        self.assertEqual(consts["litenpu_vram_bytes_hi"], "0")
        self.assertEqual(consts["litenpu_npu_clk_freq"], "125000000")
        self.assertEqual(
            (consts["litenpu_tile_m"], consts["litenpu_tile_n"], consts["litenpu_tile_k"]),
            ("32", "32", "32"),
        )
        self.assertEqual(consts["litenpu_simd_k"], "16")
        self.assertEqual(consts["litenpu_lanes_n"], "16")
        self.assertEqual(consts["litenpu_onchip_arena_kb"], "128")
        self.assertEqual(consts["litenpu_pcie_lanes"], "4")
        self.assertEqual(consts["litenpu_xadc_temp_scale"], "507592")
        self.assertEqual(consts["litenpu_jtag_cable"], "ft2232")
        self.assertIn("config_cpu_variant_minimal", consts)
        self.assertTrue((out / "driver").is_dir())

    def test_05_pcie_sync_gen2_two_cores(self) -> None:
        out = self._elaborate(
            "pcie_gen2_two", _PCIE, "--npu-clk-freq", "0", "--pcie-speed", "gen2", "--num-cores", "2",
            "--with-buttons",
        )
        consts, bases, _ = _parse_csr(out / "csr.csv")
        self.assertEqual(consts["litenpu_npu_clk_freq"], "100000000")
        self.assertEqual(bases.get("litenpu1"), 0xF0008000)
        # Board GPIO slot 14 of the shared PCIe CSR map (`switches` on XC7K70T, `buttons` here).
        self.assertEqual(bases.get("buttons"), 0xF0007000)

    def test_06_without_xadc_exports_no_sysmon_constants(self) -> None:
        out = self._elaborate("bm_without_xadc", _BAREMETAL, "--without-xadc")
        consts, bases, _ = _parse_csr(out / "csr.csv")
        self.assertNotIn("xadc", bases)
        self.assertFalse([k for k in consts if k.startswith(("litenpu_xadc_", "xadc_hwmon_"))])
        self.assertEqual(consts["litenpu_jtag_cable"], "ft2232")


if __name__ == "__main__":
    unittest.main()
