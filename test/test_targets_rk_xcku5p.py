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
    def _elaborate(self, case: str, target: Path, *extra: str) -> Path:
        out = get_build_dir("test_targets_rk_xcku5p", case)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        cmd  = [sys.executable, str(target), "--build", "--no-compile", "--output-dir", str(out), *extra]
        proc = subprocess.run(
            cmd, cwd=_REPO_ROOT, env=get_tool_env(), capture_output=True, text=True,
            timeout=900, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"{cmd} failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}",
        )
        self.assertTrue((out / "csr.csv").is_file(), f"csr.csv missing in {out}")
        return out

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
        out = self._elaborate("bm_default", _BAREMETAL)
        consts, bases, regions = _parse_csr(out / "csr.csv")
        self.assertEqual(consts["litenpu_dma_bus_width"], "256")
        self.assertEqual(
            (consts["litenpu_tile_m"], consts["litenpu_tile_n"], consts["litenpu_tile_k"]),
            ("16", "32", "32"),
        )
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

    def test_03_riscv_linux(self) -> None:
        out = self._elaborate("linux", _LINUX, "--with-sdcard")
        consts, bases, _ = _parse_csr(out / "csr.csv")
        self.assertIn("config_cpu_type_vexriscv_smp", consts)
        self.assertEqual(consts["litenpu_dma_bus_width"], "256")
        self.assertTrue((out / "soc.json").is_file())
        self.assertIn("sdcard", bases)
        tcl = (out / "gateware" / "aliexpress_rk_xcku5p.tcl").read_text(encoding="utf-8")
        self.assertIn("_Ood_Wm.v", tcl)

    def test_04_pcie_default(self) -> None:
        out = self._elaborate("pcie_default", _PCIE, "--driver")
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
