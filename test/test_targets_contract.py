#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Board-target contract test: every `targets/*.py` must honour the same board-to-tools interface.

Each target is elaborated once in a `subprocess` (`--build --no-compile`: no Vivado, no software
compilation, no `litenpu.targets` import) and its LiteX output directory is checked for:

  1. LiteX-Boards parser style and `help=` alignment.
  2. System Monitor: a target with an `xadc` bank exports all five `LITENPU_XADC_*` constants to
     `soc.h`, equal to the upstream `xadc_hwmon_*` constants of `csr.csv`.
  3. `LITENPU_JTAG_CABLE` (`csr.csv` `litenpu_jtag_cable` + `soc.h`), except explicit exemptions.
  4. PCIe targets: BAR0 CSR bank/register offsets match the shared `litenpu_pcie_csr_map()` and
     the `NPU_PCI_*` offsets pinned in `driver/kernel/bus/npu_pci.c`.
  5. PCIe targets: the PCIe IP device ID of the generated gateware is matched by `npu_pci_ids[]`.

Adding a board target (`targets/<board>_litenpu_*.py`) automatically puts it under this contract.
"""

from __future__ import annotations

import csv
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from litenpu.common import get_build_dir, get_tool_env
from litenpu.soc.board import (
    LITENPU_PCIE_BOARD_GPIO_SLOT,
    LITENPU_PCIE_CSR_PAGE_BYTES,
    add_litenpu_jtag_cable,
    add_litenpu_sysmon_constants,
    litenpu_pcie_csr_map,
)

_REPO_ROOT   = Path(__file__).resolve().parent.parent
_TARGETS_DIR = _REPO_ROOT / "targets"
_NPU_PCI_C   = _REPO_ROOT / "driver" / "kernel" / "bus" / "npu_pci.c"
_TARGETS     = sorted(p for p in _TARGETS_DIR.glob("*.py") if p.name != "__init__.py")

# Targets that are never loaded onto a board with `openFPGALoader`, hence export no JTAG cable.
_JTAG_CABLE_EXEMPT = {
    "zynq_litenpu_axi": "Zynq AXI IP exporter: only emits `zynq_litenpu_axi.v` for a Vivado block design.",
}

_SYSMON_SOC_H = (
    ("LITENPU_XADC_TEMP_SCALE",      "xadc_hwmon_temp_scale"),
    ("LITENPU_XADC_TEMP_OFFSET",     "xadc_hwmon_temp_offset"),
    ("LITENPU_XADC_ADC_DIVISOR",     "xadc_hwmon_temp_divisor"),
    ("LITENPU_XADC_VOLTAGE_SCALE",   "xadc_hwmon_voltage_scale"),
    ("LITENPU_XADC_VOLTAGE_DIVISOR", "xadc_hwmon_voltage_divisor"),
)

# Registers pinned by `npu_pci.c`: (`NPU_PCI_*` define, `csr.csv` csr_register name).
_DRIVER_REGISTERS = (
    ("NPU_PCI_CTRL_SCRATCH",           "ctrl_scratch"),
    ("NPU_PCI_DMA0_WRITER_BASE",       "pcie_dma0_writer_enable"),
    ("NPU_PCI_DMA0_READER_BASE",       "pcie_dma0_reader_enable"),
    ("NPU_PCI_MSI_ENABLE",             "pcie_msi_enable"),
    ("NPU_PCI_MSI_CLEAR",              "pcie_msi_clear"),
    ("NPU_PCI_MSI_VECTOR",             "pcie_msi_vector"),
    ("NPU_PCI_PHY_LINK_STATUS",        "pcie_phy_link_status"),
    ("NPU_PCI_PHY_MSI_ENABLE",         "pcie_phy_msi_enable"),
    ("NPU_PCI_VDMA_H2C_BASE_LO",       "vram_dma_h2c_base_lo"),
    ("NPU_PCI_VDMA_H2C_BASE_HI",       "vram_dma_h2c_base_hi"),
    ("NPU_PCI_VDMA_H2C_LEN",           "vram_dma_h2c_length"),
    ("NPU_PCI_VDMA_H2C_CTRL",          "vram_dma_h2c_ctrl"),
    ("NPU_PCI_VDMA_H2C_STATUS",        "vram_dma_h2c_status"),
    ("NPU_PCI_VDMA_C2H_BASE_LO",       "vram_dma_c2h_base_lo"),
    ("NPU_PCI_VDMA_C2H_BASE_HI",       "vram_dma_c2h_base_hi"),
    ("NPU_PCI_VDMA_C2H_LEN",           "vram_dma_c2h_length"),
    ("NPU_PCI_VDMA_C2H_CTRL",          "vram_dma_c2h_ctrl"),
    ("NPU_PCI_VDMA_C2H_STATUS",        "vram_dma_c2h_status"),
)

# `LitePCIeDMA` register offsets relative to its writer/reader base: (`NPU_PCI_DMA0_OFF_*`, register
# suffix after `pcie_dma0_{writer,reader}_`, extra byte offset inside a multi-word register).
_DRIVER_DMA_OFFSETS = (
    ("NPU_PCI_DMA0_OFF_ENABLE",      "enable",            0),
    ("NPU_PCI_DMA0_OFF_VALUE_HI",    "table_value",       0),
    ("NPU_PCI_DMA0_OFF_VALUE_LO",    "table_value",       4),
    ("NPU_PCI_DMA0_OFF_TABLE_WE",    "table_we",          0),
    ("NPU_PCI_DMA0_OFF_LOOP_PROG_N", "table_loop_prog_n", 0),
    ("NPU_PCI_DMA0_OFF_LOOP_STATUS", "table_loop_status", 0),
    ("NPU_PCI_DMA0_OFF_TABLE_LEVEL", "table_level",       0),
    ("NPU_PCI_DMA0_OFF_TABLE_RESET", "table_reset",       0),
)

_PCIE_REQUIRED_BANKS = ("ctrl", "litenpu", "pcie_dma0", "pcie_msi", "pcie_phy", "vram_dma")


# Helpers ------------------------------------------------------------------------------------------

def _scripts_dir() -> Path | None:
    try:
        spec = importlib.util.find_spec("litex_boards")
    except (ModuleNotFoundError, ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    d = Path(spec.origin).resolve().parent.parent / ".github" / "scripts"
    return d if d.is_dir() else None


def _skip_reason(target: Path) -> str | None:
    """Return why `target` cannot be elaborated here (missing companion board platform), if so."""
    if target.stem.startswith("xc7k70t"):
        platform = _REPO_ROOT.parent / "boards" / "platforms" / "xc7k70t_hyvision_pcie_opt01.py"
        if not platform.is_file():
            return f"companion platform {platform} not available."
    elif target.stem.startswith("rk_xcku5p"):
        try:
            found = importlib.util.find_spec("litex_boards.platforms.aliexpress_rk_xcku5p") is not None
        except (ModuleNotFoundError, ImportError, ValueError):
            found = False
        if not found:
            return "litex_boards.platforms.aliexpress_rk_xcku5p not installed."
    return None


def _is_pcie(target: Path) -> bool:
    return target.stem.endswith("_pcie")


class _CsrCsv:
    """Minimal `csr.csv` view: constants, CSR bank bases, CSR register addresses and memory regions."""

    def __init__(self, path: Path) -> None:
        self.consts:  dict[str, str] = {}
        self.bases:   dict[str, int] = {}
        self.regs:    dict[str, int] = {}
        self.regions: dict[str, tuple[int, int]] = {}
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("#"):
                    continue
                if row[0] == "constant":
                    self.consts[row[1].lower()] = row[2]
                elif row[0] == "csr_base":
                    self.bases[row[1].lower()] = int(row[2], 0)
                elif row[0] == "csr_register":
                    self.regs[row[1].lower()] = int(row[2], 0)
                elif row[0] == "memory_region":
                    self.regions[row[1].lower()] = (int(row[2], 0), int(row[3], 0))

    @property
    def csr_base(self) -> int:
        return self.regions["csr"][0]

    def bank_offset(self, name: str) -> int:
        """BAR0 byte offset of a CSR bank."""
        return self.bases[name] - self.csr_base

    def reg_offset(self, name: str) -> int:
        """BAR0 byte offset of a CSR register."""
        return self.regs[name] - self.csr_base


def _parse_soc_h(path: Path) -> dict[str, str]:
    defines: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*#\s*define\s+(\w+)\s+(.+?)\s*$", line)
        if m:
            defines[m.group(1)] = m.group(2)
    return defines


def _parse_c_int_defines(path: Path) -> dict[str, int]:
    """`#define NAME <integer literal>` entries (trailing comments and u/U/l/L suffixes allowed)."""
    defines: dict[str, int] = {}
    pattern = re.compile(r"^\s*#\s*define\s+(\w+)\s+(0[xX][0-9A-Fa-f]+|\d+)[uUlL]*(?=\s|/|$)")
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pattern.match(line)
        if m:
            defines[m.group(1)] = int(m.group(2), 0)
    return defines


def _parse_driver_pci_ids(path: Path, defines: dict[str, int]) -> set[int]:
    """Device IDs of the `PCI_DEVICE(PCI_VENDOR_ID_XILINX, <id>)` entries of `npu_pci_ids[]`."""
    text = path.read_text(encoding="utf-8")
    m = re.search(r"npu_pci_ids\s*\[\s*\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if m is None:
        raise AssertionError(f"`npu_pci_ids[]` table not found in {path}")
    ids: set[int] = set()
    for tok in re.findall(r"PCI_DEVICE\(\s*PCI_VENDOR_ID_XILINX\s*,\s*(\w+)\s*\)", m.group(1)):
        if tok in defines:
            ids.add(defines[tok])
        else:
            try:
                ids.add(int(tok, 0))
            except ValueError as exc:
                raise AssertionError(f"Unresolved device ID `{tok}` in `npu_pci_ids[]` of {path}") from exc
    return ids


def _parse_gateware_pcie_device_id(gateware_dir: Path) -> int:
    """Device ID of the PCIe IP in the generated tcl (S7 `CONFIG.Device_ID`, USP `CONFIG.PF0_DEVICE_ID`)."""
    found: set[int] = set()
    for tcl in sorted(gateware_dir.glob("*.tcl")):
        text = tcl.read_text(encoding="utf-8")
        # Vivado IP configuration values are plain digit strings that denote a hex ID.
        for m in re.finditer(r"CONFIG\.(?:Device_ID|PF0_DEVICE_ID)\s*\{\s*([0-9A-Fa-f]+)\s*\}", text):
            found.add(int(m.group(1), 16))
    if len(found) != 1:
        raise AssertionError(f"Expected exactly one PCIe device ID in {gateware_dir}/*.tcl, found {sorted(found)}")
    return found.pop()


# Tests --------------------------------------------------------------------------------------------

class TestTargetsContract(unittest.TestCase):
    out:      dict[str, Path] = {}
    failures: dict[str, str]  = {}
    skipped:  dict[str, str]  = {}

    @classmethod
    def _elaborate(cls, target: Path) -> tuple[str, Path | None, str]:
        out = get_build_dir("test_targets_contract", target.stem)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        cmd = [sys.executable, str(target), "--build", "--no-compile", "--output-dir", str(out)]
        try:
            proc = subprocess.run(
                cmd, cwd=_REPO_ROOT, env=get_tool_env(), capture_output=True, text=True,
                timeout=900, check=False,
            )
        except subprocess.TimeoutExpired:
            return target.stem, None, f"{cmd} timed out."
        if proc.returncode != 0:
            return target.stem, None, f"{cmd} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
        if not (out / "csr.csv").is_file():
            return target.stem, None, f"csr.csv missing in {out}"
        return target.stem, out, ""

    @classmethod
    def setUpClass(cls) -> None:
        cls.out, cls.failures, cls.skipped = {}, {}, {}
        todo = []
        for target in _TARGETS:
            reason = _skip_reason(target)
            if reason is not None:
                cls.skipped[target.stem] = reason
            else:
                todo.append(target)
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            for stem, out, err in pool.map(cls._elaborate, todo):
                if out is None:
                    cls.failures[stem] = err
                else:
                    cls.out[stem] = out

    def _targets(self, *, pcie_only: bool = False) -> list[tuple[Path, Path]]:
        """(target script, output dir) of all elaborated targets."""
        found = [(t, self.out[t.stem]) for t in _TARGETS if t.stem in self.out and (_is_pcie(t) or not pcie_only)]
        if not found:
            self.skipTest("No target could be elaborated in this environment.")
        return found

    # 1. Parser style ------------------------------------------------------------------------------

    def test_00_parser_style_and_alignment(self) -> None:
        scripts = _scripts_dir()
        if scripts is None:
            self.skipTest("litex-boards .github/scripts directory not found.")
        self.assertTrue(_TARGETS, f"No target scripts found in {_TARGETS_DIR}")
        for script_name, fn_name in (
            ("check_target_parser_style.py",     "check_target"),
            ("check_target_parser_alignment.py", "check_file"),
        ):
            spec = importlib.util.spec_from_file_location(script_name[:-3], scripts / script_name)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for target in _TARGETS:
                with self.subTest(script=script_name, target=target.stem):
                    self.assertEqual(getattr(mod, fn_name)(target), [])

    def test_01_all_targets_elaborate(self) -> None:
        self.assertEqual(self.failures, {}, "\n\n".join(f"{k}: {v}" for k, v in self.failures.items()))
        self.assertTrue(
            self.out or self.skipped,
            "No target elaborated and none was skipped.",
        )

    # 2. System Monitor constants ------------------------------------------------------------------

    def test_02_sysmon_constants_in_soc_h(self) -> None:
        n_checked = 0
        for target, out in self._targets():
            csr = _CsrCsv(out / "csr.csv")
            with self.subTest(target=target.stem):
                if "xadc" not in csr.bases:
                    continue
                n_checked += 1
                soc_h = _parse_soc_h(out / "software" / "include" / "generated" / "soc.h")
                for define, csr_const in _SYSMON_SOC_H:
                    self.assertIn(define, soc_h, f"{define} missing in soc.h of {target.stem}")
                    self.assertIn(csr_const, csr.consts, f"{csr_const} missing in csr.csv of {target.stem}")
                    self.assertEqual(
                        int(soc_h[define], 0), int(csr.consts[csr_const], 0),
                        f"{define} != csr.csv {csr_const} for {target.stem}",
                    )
                    self.assertEqual(
                        int(csr.consts[define.lower()], 0), int(csr.consts[csr_const], 0),
                        f"csr.csv {define.lower()} != {csr_const} for {target.stem}",
                    )
        self.assertGreater(n_checked, 0, "No elaborated target instantiates a System Monitor (`xadc`).")

    # 3. JTAG cable --------------------------------------------------------------------------------

    def test_03_jtag_cable_exported(self) -> None:
        for target, out in self._targets():
            with self.subTest(target=target.stem):
                csr = _CsrCsv(out / "csr.csv")
                if target.stem in _JTAG_CABLE_EXEMPT:
                    continue
                self.assertIn("litenpu_jtag_cable", csr.consts, f"{target.stem} must export LITENPU_JTAG_CABLE")
                cable = csr.consts["litenpu_jtag_cable"]
                self.assertRegex(cable, r"^[a-z0-9_\-]+$")
                soc_h = _parse_soc_h(out / "software" / "include" / "generated" / "soc.h")
                self.assertEqual(soc_h.get("LITENPU_JTAG_CABLE"), f'"{cable}"')

    def test_03_jtag_cable_exemptions_are_explicit(self) -> None:
        stems = {t.stem for t in _TARGETS}
        for stem, reason in _JTAG_CABLE_EXEMPT.items():
            self.assertIn(stem, stems, f"Stale JTAG cable exemption `{stem}`.")
            self.assertTrue(reason.strip())

    # 4. PCIe BAR0 CSR map vs kernel driver --------------------------------------------------------

    def test_04_driver_defines_match_shared_csr_map(self) -> None:
        defines = _parse_c_int_defines(_NPU_PCI_C)
        page    = LITENPU_PCIE_CSR_PAGE_BYTES
        slots   = litenpu_pcie_csr_map()
        for define, bank in (
            ("NPU_PCI_CORE0_BASE",        "litenpu"),
            ("NPU_PCI_CORE1_BASE",        "litenpu1"),
            ("NPU_PCI_DMA0_WRITER_BASE",  "pcie_dma0"),
            ("NPU_PCI_MSI_ENABLE",        "pcie_msi"),
            ("NPU_PCI_PHY_LINK_STATUS",   "pcie_phy"),
            ("NPU_PCI_VDMA_H2C_BASE_LO",  "vram_dma"),
        ):
            with self.subTest(define=define):
                self.assertIn(define, defines, f"{define} not found in {_NPU_PCI_C}")
                self.assertEqual(defines[define], slots[bank] * page, f"{define} != slot of `{bank}` * 0x{page:X}")
        self.assertEqual(defines["NPU_PCI_CORE_STRIDE"], page)
        for core in range(1, 8):
            self.assertEqual(slots[f"litenpu{core}"], slots["litenpu1"] + core - 1)
        self.assertLessEqual((max(slots.values()) + 1) * page, defines["NPU_PCI_BAR0_MAP_SIZE"])

    def test_04_pcie_targets_csr_banks_and_registers(self) -> None:
        defines    = _parse_c_int_defines(_NPU_PCI_C)
        driver_src = _NPU_PCI_C.read_text(encoding="utf-8")
        page       = LITENPU_PCIE_CSR_PAGE_BYTES
        gpio       = {"switches", "buttons"}
        shared     = litenpu_pcie_csr_map()
        for target, out in self._targets(pcie_only=True):
            with self.subTest(target=target.stem):
                csr = _CsrCsv(out / "csr.csv")
                for bank in _PCIE_REQUIRED_BANKS:
                    self.assertIn(bank, csr.bases, f"CSR bank `{bank}` missing in {target.stem}")
                for bank in csr.bases:
                    if bank in gpio:
                        slot = LITENPU_PCIE_BOARD_GPIO_SLOT
                    elif bank in shared:
                        slot = shared[bank]
                    else:
                        self.assertGreaterEqual(
                            csr.bank_offset(bank), (max(shared.values()) + 1) * page,
                            f"unpinned CSR bank `{bank}` of {target.stem} overlaps the shared PCIe CSR map",
                        )
                        continue
                    self.assertEqual(csr.bank_offset(bank), slot * page, f"BAR0 offset of bank `{bank}`")
                # Register offsets pinned by the kernel driver (a define the driver never uses is not a contract).
                for define, reg in _DRIVER_REGISTERS:
                    self.assertIn(define, defines, f"{define} not found in {_NPU_PCI_C}")
                    if len(re.findall(rf"\b{define}\b", driver_src)) < 2:
                        continue
                    self.assertIn(reg, csr.regs, f"register `{reg}` missing in csr.csv of {target.stem}")
                    self.assertEqual(csr.reg_offset(reg), defines[define], f"{define} vs `{reg}`")
                for direction in ("WRITER", "READER"):
                    base = defines[f"NPU_PCI_DMA0_{direction}_BASE"]
                    for define, suffix, extra in _DRIVER_DMA_OFFSETS:
                        reg = f"pcie_dma0_{direction.lower()}_{suffix}"
                        self.assertEqual(
                            csr.reg_offset(reg) + extra, base + defines[define],
                            f"{define} vs `{reg}` (+{extra})",
                        )
                self.assertGreaterEqual(
                    int(csr.consts["litenpu_pcie_bar0_bytes"], 0), defines["NPU_PCI_BAR0_MAP_SIZE"],
                )

    # 5. PCIe device ID vs kernel driver -----------------------------------------------------------

    def test_05_pcie_device_id_matched_by_driver(self) -> None:
        driver_ids = _parse_driver_pci_ids(_NPU_PCI_C, _parse_c_int_defines(_NPU_PCI_C))
        self.assertTrue(driver_ids, f"No device ID found in `npu_pci_ids[]` of {_NPU_PCI_C}")
        for target, out in self._targets(pcie_only=True):
            with self.subTest(target=target.stem):
                dev_id = _parse_gateware_pcie_device_id(out / "gateware")
                self.assertIn(
                    dev_id, driver_ids,
                    f"{target.stem}: PCIe IP device ID 0x{dev_id:04X} is not in `npu_pci_ids[]` "
                    f"({sorted(f'0x{i:04X}' for i in driver_ids)}) of {_NPU_PCI_C.name}",
                )

    # Helper API (no elaboration) ------------------------------------------------------------------

    def test_06_sysmon_helper(self) -> None:
        from litex.soc.cores.xadc import S7SystemMonitor, USPSystemMonitor

        class _StubSoC:
            def __init__(self, **attrs) -> None:
                self.constants: dict[str, object] = {}
                for k, v in attrs.items():
                    setattr(self, k, v)

            def add_constant(self, name, value=None) -> None:
                assert name not in self.constants, f"duplicate constant {name}"
                self.constants[name] = value

        soc = _StubSoC(xadc=S7SystemMonitor())
        self.assertEqual(add_litenpu_sysmon_constants(soc), soc.constants)
        self.assertEqual(soc.constants, {
            "LITENPU_XADC_TEMP_SCALE":      503975,
            "LITENPU_XADC_TEMP_OFFSET":     273150,
            "LITENPU_XADC_ADC_DIVISOR":     4096,
            "LITENPU_XADC_VOLTAGE_SCALE":   3000,
            "LITENPU_XADC_VOLTAGE_DIVISOR": 4096,
        })
        soc = _StubSoC(xadc=USPSystemMonitor())
        add_litenpu_sysmon_constants(soc)
        self.assertEqual(soc.constants, {
            "LITENPU_XADC_TEMP_SCALE":      507592,
            "LITENPU_XADC_TEMP_OFFSET":     279427,
            "LITENPU_XADC_ADC_DIVISOR":     1024,
            "LITENPU_XADC_VOLTAGE_SCALE":   3000,
            "LITENPU_XADC_VOLTAGE_DIVISOR": 1024,
        })
        with self.assertRaisesRegex(ValueError, "no `xadc` System Monitor"):
            add_litenpu_sysmon_constants(_StubSoC())
        with self.assertRaisesRegex(ValueError, "hwmon"):
            add_litenpu_sysmon_constants(_StubSoC(xadc=object()))

    def test_07_jtag_cable_helper(self) -> None:
        class _StubSoC:
            def __init__(self) -> None:
                self.constants: dict[str, object] = {}

            def add_constant(self, name, value=None) -> None:
                self.constants[name] = value

        soc = _StubSoC()
        add_litenpu_jtag_cable(soc, "ft2232")
        self.assertEqual(soc.constants, {"LITENPU_JTAG_CABLE": "ft2232"})
        for bad in ("", " ", " ft2232", None, 2232):
            with self.assertRaises(ValueError, msg=repr(bad)):
                add_litenpu_jtag_cable(_StubSoC(), bad)

    def test_08_pcie_csr_map_helper(self) -> None:
        sw, btn = litenpu_pcie_csr_map("switches"), litenpu_pcie_csr_map(board_gpio="buttons")
        self.assertEqual(len(sw), 23)
        self.assertEqual(sorted(sw.values()), list(range(23)))
        self.assertEqual(sw["switches"], LITENPU_PCIE_BOARD_GPIO_SLOT)
        self.assertEqual(btn["buttons"],  LITENPU_PCIE_BOARD_GPIO_SLOT)
        self.assertEqual({k: v for k, v in sw.items() if k != "switches"}, {k: v for k, v in btn.items() if k != "buttons"})
        for bank, offset in (
            ("ctrl", 0x0000), ("litenpu", 0x2000), ("pcie_dma0", 0x2800), ("pcie_msi", 0x3000),
            ("pcie_phy", 0x3800), ("vram_dma", 0x5800), ("xadc", 0x6000), ("litenpu1", 0x8000),
            ("litenpu7", 0xB000),
        ):
            self.assertEqual(sw[bank] * LITENPU_PCIE_CSR_PAGE_BYTES, offset, bank)
        sw["litenpu"] = 99
        self.assertEqual(litenpu_pcie_csr_map()["litenpu"], 4, "helper must return a fresh dict")
        for bad in ("", "1abc", "ctrl", "a b", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                litenpu_pcie_csr_map(bad)


if __name__ == "__main__":
    unittest.main()
