#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""AliExpress RK-XCKU5P Vivado MIG DDR4 PCIe target elaboration checks.

The target is only executed through `subprocess` (no `litenpu.targets` imports), and only
elaborated with `--no-compile` (no Vivado, no software compilation).
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from litenpu.common import (
    DType,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
    serialize_hw_config_manifest,
)
from litenpu.deploy.build_hw import build_board_hardware

_REPO_ROOT   = Path(__file__).resolve().parent.parent
_TARGETS_DIR = _REPO_ROOT / "targets"
_TARGET      = _TARGETS_DIR / "rk_xcku5p_litenpu_mig_pcie.py"
_HELPER      = _TARGETS_DIR / "_rk_xcku5p_mig.py"
_MIG_TCL     = _TARGETS_DIR / "_rk_xcku5p_ddr4_mig.tcl"

# Expected numeric MACRO values in `software/include/generated/soc.h` (parsed as integers; LiteX
# formats some constants in hex).
_SOC_H_CONSTANTS = {
    "LITENPU_TILE_M":              32,
    "LITENPU_TILE_N":              32,
    "LITENPU_TILE_K":              32,
    "LITENPU_SIMD_K":              16,
    "LITENPU_LANES_N":             16,
    "LITENPU_DMA_BUS_WIDTH":       256,
    "LITENPU_ONCHIP_ARENA_KB":     128,
    "LITENPU_PHYS_ADDR_BITS":      48,
    "LITENPU_MEM_IS_DEVICE_LOCAL": 1,
    "LITENPU_VRAM_BYTES_LO":       2 * 1024**3,
    "LITENPU_VRAM_BYTES_HI":       0,
    "LITENPU_DMA_PHYS_OFFSET_LO":  0,
    "LITENPU_DMA_PHYS_OFFSET_HI":  0,
    "LITENPU_NPU_CLK_FREQ":        125000000,
    "LITENPU_PCIE_LANES":          4,
    "LITENPU_PCIE_BAR0_BYTES":     0x10_0000,
    "LITENPU_NUM_CORES":           1,
    "LITENPU_XADC_TEMP_SCALE":     507592,
    "LITENPU_XADC_TEMP_OFFSET":    279427,
    "LITENPU_XADC_ADC_DIVISOR":    1024,
    "LITENPU_XADC_VOLTAGE_SCALE":  3000,
    "LITENPU_XADC_VOLTAGE_DIVISOR": 1024,
}

# Shared PCIe BAR0 CSR bank bases (`litenpu_pcie_csr_map(board_gpio="buttons")`).
_EXPECTED_CSR_BASES = {
    "ctrl":      0xF0000000,
    "litenpu":   0xF0002000,
    "pcie_dma0": 0xF0002800,
    "pcie_msi":  0xF0003000,
    "pcie_phy":  0xF0003800,
    "vram_dma":  0xF0005800,
    "xadc":      0xF0006000,
}

_MEM_STATUS_BANK_OFFSET = 0xB800  # Slot 23 (unpinned; slots 0..22 are reserved).
_MEM_STATUS_BANK_BASE   = 0xF0000000 + _MEM_STATUS_BANK_OFFSET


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


def _parse_csr(path: Path) -> tuple[
    dict[str, str],
    dict[str, int],
    dict[str, int],
    dict[str, tuple[int, int]],
]:
    consts:  dict[str, str]  = {}
    bases:   dict[str, int]  = {}
    regs:    dict[str, int]  = {}
    regions: dict[str, tuple[int, int]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "constant":
                consts[row[1].lower()] = row[2]
            elif row[0] == "csr_base":
                bases[row[1].lower()] = int(row[2], 0)
            elif row[0] == "csr_register":
                regs[row[1].lower()] = int(row[2], 0)
            elif row[0] == "memory_region":
                regions[row[1].lower()] = (int(row[2], 0), int(row[3], 0))
    return consts, bases, regs, regions


def _parse_soc_h(path: Path) -> dict[str, str]:
    defines: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*#\s*define\s+(\w+)(?:\s+(.+?))?\s*$", line)
        if m:
            defines[m.group(1)] = (m.group(2) or "").strip()
    return defines


@unittest.skipUnless(_has_rk_platform(), "litex_boards.platforms.aliexpress_rk_xcku5p not installed.")
class TestRKXCKU5PMIGPCIETarget(unittest.TestCase):
    def _elaborate(self, case: str, *extra: str) -> Path:
        out = get_build_dir("test_targets_rk_xcku5p_mig", case)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        cmd = [
            sys.executable, str(_TARGET),
            "--build", "--no-compile", "--output-dir", str(out),
            *extra,
        ]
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

    def _assert_default_csr_and_headers(self, out: Path) -> None:
        consts, bases, regs, regions = _parse_csr(out / "csr.csv")
        self.assertIn("litenpu_dma_axi", consts)
        self.assertEqual(consts["litenpu_dma_bus_width"], "256")
        self.assertEqual(
            (consts["litenpu_tile_m"], consts["litenpu_tile_n"], consts["litenpu_tile_k"]),
            ("32", "32", "32"),
        )
        self.assertEqual(consts["litenpu_simd_k"], "16")
        self.assertEqual(consts["litenpu_lanes_n"], "16")
        self.assertEqual(consts["litenpu_onchip_arena_kb"], "128")
        self.assertEqual(consts["litenpu_mem_is_device_local"], "1")
        self.assertEqual(consts["litenpu_vram_bytes_lo"], str(2 * 1024**3))
        self.assertEqual(consts["litenpu_vram_bytes_hi"], "0")
        self.assertEqual(consts["litenpu_dma_phys_offset_lo"], "0")
        self.assertEqual(consts["litenpu_dma_phys_offset_hi"], "0")
        self.assertEqual(consts["litenpu_phys_addr_bits"], "48")
        self.assertEqual(consts["litenpu_npu_clk_freq"], "125000000")
        self.assertEqual(consts["litenpu_clock_domain"], "npu")
        self.assertEqual(consts["litenpu_num_cores"], "1")
        self.assertEqual(consts["litenpu_pcie_lanes"], "4")
        self.assertEqual(consts["litenpu_pcie_bar0_bytes"], str(0x10_0000))
        self.assertEqual(consts["litenpu_jtag_cable"], "ft2232")
        self.assertEqual(consts["litenpu_xadc_temp_scale"], "507592")
        self.assertEqual(consts["litenpu_xadc_temp_offset"], "279427")
        self.assertEqual(consts["litenpu_xadc_adc_divisor"], "1024")
        self.assertEqual(consts["litenpu_xadc_voltage_scale"], "3000")
        self.assertEqual(consts["litenpu_xadc_voltage_divisor"], "1024")

        for name, addr in _EXPECTED_CSR_BASES.items():
            self.assertEqual(bases.get(name), addr, f"{name} CSR base mismatch")
        self.assertEqual(
            bases.get("mem_status") - bases["ctrl"], _MEM_STATUS_BANK_OFFSET,
            "mem_status bank must occupy slot 23 (BAR0 0xB800)",
        )
        self.assertEqual(bases.get("mem_status"), _MEM_STATUS_BANK_BASE)
        self.assertIn("mem_status_ready", regs)
        self.assertEqual(regs["mem_status_ready"], _MEM_STATUS_BANK_BASE)
        self.assertNotIn("sdram", bases)
        self.assertNotIn("ddrphy", bases)
        self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))

        soc_h = _parse_soc_h(out / "software" / "include" / "generated" / "soc.h")
        for name, expected in _SOC_H_CONSTANTS.items():
            self.assertIn(name, soc_h, f"soc.h {name} missing")
            self.assertEqual(int(soc_h[name], 0), expected, f"soc.h {name} mismatch")
        self.assertEqual(soc_h.get("LITENPU_JTAG_CABLE"), '"ft2232"')
        self.assertEqual(soc_h.get("LITENPU_DMA_AXI"), "")

        mem_h = (out / "software" / "include" / "generated" / "mem.h").read_text(encoding="utf-8")
        self.assertIn("#define MAIN_RAM_BASE 0x40000000L", mem_h)
        self.assertIn("#define MAIN_RAM_SIZE 0x40000000", mem_h)
        self.assertIn("MAIN_RAM  0x40000000 0x40000000", mem_h)

    def test_00_parser_style_and_alignment(self) -> None:
        scripts = _scripts_dir()
        if scripts is None:
            self.skipTest("litex-boards .github/scripts directory not found.")
        self.assertTrue(_TARGET.is_file(), f"Missing target script: {_TARGET}")
        for script_name, fn_name in (
            ("check_target_parser_style.py",     "check_target"),
            ("check_target_parser_alignment.py", "check_file"),
        ):
            spec = importlib.util.spec_from_file_location(script_name[:-3], scripts / script_name)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            issues = getattr(mod, fn_name)(_TARGET)
            self.assertEqual(issues, [], f"{script_name} reported issues: {issues}")

    def test_01_default_elaboration(self) -> None:
        out = self._elaborate("default", "--driver")
        self._assert_default_csr_and_headers(out)
        self.assertTrue((out / "driver").is_dir(), "--driver did not generate <out>/driver")

        gw = (out / "gateware" / "aliexpress_rk_xcku5p.v").read_text(encoding="utf-8")
        self.assertIn("rk_xcku5p_ddr4", gw)
        self.assertNotIn("USPDDRPHY", gw)
        self.assertNotIn("LITEDRAM", gw)
        self.assertNotIn("uspddrphy", gw.lower())
        self.assertNotIn("litedram", gw.lower())

        tcl = (out / "gateware" / "aliexpress_rk_xcku5p.tcl").read_text(encoding="utf-8")
        for token in (
            "create_ip -vendor xilinx.com -name ddr4 -module_name rk_xcku5p_ddr4",
            "CONFIG.C0.DDR4_MemoryPart {MT40A512M16LY-075}",
            "CONFIG.C0.DDR4_AxiDataWidth {256}",
            "CONFIG.C0.DDR4_AxiAddressWidth {31}",
            "CONFIG.C0.DDR4_AxiNarrowBurst {true}",
            "CONFIG.System_Clock {No_Buffer}",
            "CONFIG.PF0_DEVICE_ID {9034}",
        ):
            self.assertIn(token, tcl)

        xdc = (out / "gateware" / "aliexpress_rk_xcku5p.xdc").read_text(encoding="utf-8")
        for token in (
            "set_property LOC AB26 [get_ports {c0_ddr4_dq[0]}]",
            "set_property LOC Y18 [get_ports {c0_ddr4_dq[31]}]",
            "set_property LOC V24 [get_ports {c0_ddr4_ck_t}]",
            "set_property LOC T24 [get_ports {clk200_p}]",
            "set_property LOC U24 [get_ports {clk200_n}]",
            "set_property LOC P23 [get_ports {c0_ddr4_adr[14]}]",
            "set_property LOC AA25 [get_ports {c0_ddr4_adr[15]}]",
            "set_property LOC T25 [get_ports {c0_ddr4_adr[16]}]",
            "set_property IOSTANDARD POD12_DCI [get_ports {c0_ddr4_dq[0]}]",
            "set_property IOSTANDARD DIFF_POD12_DCI [get_ports {c0_ddr4_dqs_t[0]}]",
            "set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_adr[14]}]",
            "set_property IOSTANDARD DIFF_SSTL12_DCI [get_ports {c0_ddr4_ck_t}]",
            "set_property IOSTANDARD LVCMOS12 [get_ports {c0_ddr4_reset_n}]",
            "create_clock -name clk200_p -period 5.0 [get_ports clk200_p]",
            "set_max_delay",
            "set_bus_skew",
            "set_clock_groups -quiet -group [get_clocks -quiet -of [get_nets -quiet pcie_clk]]",
        ):
            self.assertIn(token, xdc)

    def test_02_sync_npu_gen2_two_cores_buttons_standard_bios(self) -> None:
        out = self._elaborate(
            "sync_gen2_2c",
            "--npu-clk-freq", "0",
            "--pcie-speed", "gen2",
            "--num-cores", "2",
            "--with-buttons",
            "--with-standard-bios",
        )
        consts, bases, _, regions = _parse_csr(out / "csr.csv")
        self.assertEqual(consts["litenpu_npu_clk_freq"], "100000000")
        self.assertEqual(consts["litenpu_clock_domain"], "sys")
        self.assertEqual(consts["litenpu_num_cores"], "2")
        self.assertEqual(consts["litenpu1_clock_domain"], "sys")
        self.assertEqual(consts["litenpu1_npu_clk_freq"], "100000000")
        self.assertEqual(bases.get("litenpu1"), 0xF0008000)
        self.assertEqual(bases.get("buttons"), 0xF0007000)
        self.assertEqual(bases.get("mem_status"), _MEM_STATUS_BANK_BASE)
        self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))
        # `--with-standard-bios` skips the PCIe boot ROM auto-compile/embed path.
        self.assertFalse((out / "software" / "pcie_boot_rom").exists())
        tcl = (out / "gateware" / "aliexpress_rk_xcku5p.tcl").read_text(encoding="utf-8")
        self.assertIn("CONFIG.PF0_DEVICE_ID {9024}", tcl)

    def test_03_async_npu_200mhz_two_cores(self) -> None:
        out = self._elaborate(
            "async_200m_2c",
            "--npu-clk-freq", "200e6",
            "--num-cores", "2",
        )
        consts, bases, _, regions = _parse_csr(out / "csr.csv")
        self.assertEqual(consts["litenpu_npu_clk_freq"], "200000000")
        self.assertEqual(consts["litenpu_clock_domain"], "npu")
        self.assertEqual(consts["litenpu1_npu_clk_freq"], "200000000")
        self.assertEqual(consts["litenpu1_clock_domain"], "npu")
        self.assertEqual(consts["litenpu_num_cores"], "2")
        self.assertEqual(bases.get("litenpu1"), 0xF0008000)
        self.assertEqual(bases.get("mem_status"), _MEM_STATUS_BANK_BASE)
        self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))

    def test_03b_llm_top12_lowbit_uram_512_and_1024(self) -> None:
        expected_feat_mask = int(HWFeature.parse("CORE_BASE+LOWBIT"))
        expected_dtype_mask = (
            (1 << int(DType.INT8))
            | (1 << int(DType.INT32))
            | (1 << int(DType.INT4))
            | (1 << int(DType.UINT4))
        )
        self.assertEqual(expected_feat_mask, 0x08)
        self.assertEqual(expected_dtype_mask, 0x72)

        for arena_kb in (512, 1024):
            with self.subTest(onchip_arena_kb=arena_kb):
                arena_bytes = arena_kb * 1024
                expected_words = arena_bytes // 32  # 256-bit (32B) DMA word width
                out = self._elaborate(
                    f"llm_top12_lowbit_{arena_kb}k",
                    "--features", "CORE_BASE+LOWBIT",
                    "--onchip-arena-kb", str(arena_kb),
                    "--num-cores", "2",
                    "--simd-k", "16",
                    "--lanes-n", "16",
                    "--npu-clk-freq", "220e6",
                )
                consts, bases, _, regions = _parse_csr(out / "csr.csv")
                self.assertEqual(consts["litenpu_num_cores"], "2")
                self.assertEqual(bases.get("litenpu1"), 0xF0008000)
                self.assertEqual(bases.get("mem_status"), _MEM_STATUS_BANK_BASE)
                self.assertEqual(regions["main_ram"], (0x40000000, 0x40000000))

                for prefix in ("litenpu", "litenpu1"):
                    self.assertEqual(int(consts[f"{prefix}_feature_mask"], 0), expected_feat_mask)
                    self.assertEqual(consts[f"{prefix}_features_expr"], "LOWBIT")
                    self.assertEqual(int(consts[f"{prefix}_dtype_mask"], 0), expected_dtype_mask)
                    self.assertNotEqual(
                        int(consts[f"{prefix}_dtype_mask"], 0) & (1 << int(DType.INT32)), 0,
                        f"{prefix}_dtype_mask must include DType.INT32 bit 4 (0x10)",
                    )
                    self.assertEqual(int(consts[f"{prefix}_onchip_arena_kb"], 0), arena_kb)
                    self.assertEqual(int(consts[f"{prefix}_onchip_arena_bytes"], 0), arena_bytes)
                    self.assertEqual(consts[f"{prefix}_npu_clk_freq"], "220000000")
                    self.assertEqual(consts[f"{prefix}_clock_domain"], "npu")

                soc_h = _parse_soc_h(out / "software" / "include" / "generated" / "soc.h")
                self.assertEqual(int(soc_h["LITENPU_FEATURE_MASK"], 0), expected_feat_mask)
                self.assertEqual(int(soc_h["LITENPU_DTYPE_MASK"], 0), expected_dtype_mask)
                self.assertEqual(int(soc_h["LITENPU_ONCHIP_ARENA_KB"], 0), arena_kb)
                self.assertEqual(int(soc_h["LITENPU_ONCHIP_ARENA_BYTES"], 0), arena_bytes)

                hw_cfg = load_hw_config_from_dir(out)
                self.assertEqual(hw_cfg.feature_mask, expected_feat_mask)
                self.assertEqual(hw_cfg.features_expr, "LOWBIT")
                self.assertEqual(hw_cfg.dtype_mask, expected_dtype_mask)
                self.assertIn(DType.INT32, hw_cfg.supported_dtypes)
                self.assertEqual(hw_cfg.onchip_arena_bytes, arena_bytes)
                self.assertEqual(hw_cfg.onchip_arena_kb, arena_kb)
                self.assertEqual((hw_cfg.topology_info_word >> 21) & 0x7FF, arena_kb)

                manifest_cfg = serialize_hw_config_manifest(hw_cfg)
                self.assertEqual(manifest_cfg["features"], "LOWBIT")
                self.assertEqual(
                    manifest_cfg["supported_dtypes"], ["INT8", "INT32", "INT4", "UINT4"],
                )
                self.assertEqual(manifest_cfg["onchip_arena_bytes"], arena_bytes)

                hw_dir = get_build_dir("test_targets_rk_xcku5p_mig", f"llm_top12_hw_{arena_kb}k")
                if hw_dir.exists():
                    shutil.rmtree(hw_dir)
                build_board_hardware(soc_dir=out, output_dir=hw_dir, print_hints=False)
                hw_manifest = json.loads((hw_dir / "hw_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(hw_manifest["hw_config"]["features"], "LOWBIT")
                self.assertEqual(
                    hw_manifest["hw_config"]["supported_dtypes"],
                    ["INT8", "INT32", "INT4", "UINT4"],
                )
                self.assertEqual(hw_manifest["hw_config"]["onchip_arena_bytes"], arena_bytes)
                self.assertEqual(hw_manifest["npu_clk_freq"], 220000000)

                gw = (out / "gateware" / "aliexpress_rk_xcku5p.v").read_text(encoding="utf-8")
                for mem_name in ("onchip_scratchpad_mem", "onchip_scratchpad_mem_1"):
                    self.assertIn(
                        f"// Memory {mem_name}: {expected_words}-words x 256-bit",
                        gw,
                    )
                    self.assertRegex(
                        gw,
                        rf'\(\*\s*ram_style\s*=\s*"ultra"\s*\*\)\s*reg\s*\[255:0\]\s*{mem_name}\[0:{expected_words - 1}\];',
                    )

                xdc = (out / "gateware" / "aliexpress_rk_xcku5p.xdc").read_text(encoding="utf-8")
                for token in (
                    "create_clock -name clk200_p -period 5.0 [get_ports clk200_p]",
                    "set_max_delay",
                    "set_bus_skew",
                    "set_clock_groups -quiet -group [get_clocks -quiet -of [get_nets -quiet pcie_clk]]",
                ):
                    self.assertIn(token, xdc)

    def test_04_no_absolute_paths_in_new_files(self) -> None:
        path_like = re.compile(r"(?<![\w:])/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")
        for path in (_TARGET, _HELPER, _MIG_TCL, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if line.startswith("#!"):
                    continue
                found = path_like.search(line)
                if found is not None:
                    self.fail(
                        f"{path.name}:{lineno} contains absolute path-like token "
                        f"{found.group(0)!r}"
                    )
            if path.suffix == ".py":
                tree = ast.parse(text, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        val = node.value
                        if val.startswith("/") and len(val) > 1 and not val.startswith("//"):
                            self.fail(
                                f"{path.name}:{getattr(node, 'lineno', '?')} "
                                f"contains absolute path string literal {val!r}"
                            )


if __name__ == "__main__":
    unittest.main()
