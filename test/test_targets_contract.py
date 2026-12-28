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
  5. PCIe targets: the PCIe IP device ID of the generated gateware is matched by `npu_pci_ids[]`,
     and `LitePCIeDMA` writer/reader descriptor `table_depth` is `>= NPU_PCI_DMA_MAX_CHUNKS` (256).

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
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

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
_TARGETS     = sorted(p for p in _TARGETS_DIR.glob("*.py") if not p.name.startswith("_"))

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


def _scripts_skip_reason() -> str:
    """Explicit reason used when the `litex-boards` parser-style scripts are unavailable."""
    return "litex-boards .github/scripts not found; parser-style check skipped."


def _class_skip_reason(skipped: dict[str, str]) -> str | None:
    """Deterministic class-level `SkipTest` reason for an all-skipped target set, else `None`."""
    if not skipped:
        return None
    details = "; ".join(f"{stem}: {reason}" for stem, reason in sorted(skipped.items()))
    return f"All board-target elaborations skipped (missing environment dependencies): {details}"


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


def _parse_verilog_int(literal: str) -> int:
    """Parse a Verilog integer literal such as `9'h100`, `9'd256`, `9'b100000000`, or `256`."""
    cleaned = literal.strip().replace("_", "")
    m = re.fullmatch(r"(?:\d+)?'([dDhHbBoO])([0-9A-Fa-f]+)", cleaned)
    if m:
        base = {"d": 10, "h": 16, "b": 2, "o": 8}[m.group(1).lower()]
        return int(m.group(2), base)
    return int(cleaned, 0)


def _parse_gateware_pcie_dma_table_depths(gateware_dir: Path) -> dict[str, int]:
    """Extract LitePCIeDMA writer/reader descriptor table FIFO depths from generated gateware Verilog.

    Verifies both the SyncFIFO full comparison (`level != <depth>`) and the backing `storage` RAM
    declaration (`reg [...] <mem>[0:<depth-1>];`) agree for each direction.
    """
    writable_re = re.compile(
        r"\bassign\s+(\w+)_dma_(writer|reader)_table_(\w+)_syncfifo_writable\s*=\s*"
        r"\(\1_dma_\2_table_\3_level\s*!=\s*([0-9]+'[dDhHbBoO][0-9A-Fa-f_]+|\d+)\)\s*;"
    )
    wrport_re = re.compile(
        r"\b(\w+)\[\w+_dma_(writer|reader)_table_\w+_wrport_adr\]\s*<="
    )
    fifo_depths: dict[str, set[int]] = {"writer": set(), "reader": set()}
    mem_depths:  dict[str, set[int]] = {"writer": set(), "reader": set()}

    for vlog in sorted(gateware_dir.glob("*.v")):
        text = vlog.read_text(encoding="utf-8")
        for m in writable_re.finditer(text):
            direction = m.group(2)
            fifo_depths[direction].add(_parse_verilog_int(m.group(4)))
        for m in wrport_re.finditer(text):
            mem_name, direction = m.group(1), m.group(2)
            m_mem = re.search(
                rf"\breg\s+\[\d+:\d+\]\s+{re.escape(mem_name)}\s*\[0:(\d+)\]\s*;",
                text,
            )
            if m_mem is None:
                raise AssertionError(
                    f"DMA {direction} table memory `{mem_name}` declaration not found in {vlog.name}"
                )
            mem_depths[direction].add(int(m_mem.group(1), 10) + 1)

    depths: dict[str, int] = {}
    for direction in ("writer", "reader"):
        if len(fifo_depths[direction]) != 1:
            raise AssertionError(
                f"Expected exactly one LitePCIeDMA {direction} table SyncFIFO depth in "
                f"{gateware_dir}/*.v, found {sorted(fifo_depths[direction])}"
            )
        if len(mem_depths[direction]) != 1:
            raise AssertionError(
                f"Expected exactly one LitePCIeDMA {direction} table memory depth in "
                f"{gateware_dir}/*.v, found {sorted(mem_depths[direction])}"
            )
        fifo_depth = next(iter(fifo_depths[direction]))
        mem_depth  = next(iter(mem_depths[direction]))
        if fifo_depth != mem_depth:
            raise AssertionError(
                f"LitePCIeDMA {direction} SyncFIFO depth ({fifo_depth}) != memory depth ({mem_depth}) "
                f"in {gateware_dir}"
            )
        depths[direction] = fifo_depth
    return depths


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
        if cls.skipped:
            warnings.warn(
                "test_targets_contract: skipped targets: "
                + "; ".join(f"{stem}: {reason}" for stem, reason in sorted(cls.skipped.items())),
                RuntimeWarning,
                stacklevel=2,
            )
        if not cls.out and not cls.failures and cls.skipped:
            raise unittest.SkipTest(_class_skip_reason(cls.skipped))

    def _targets(self, *, pcie_only: bool = False) -> list[tuple[Path, Path]]:
        """(target script, output dir) of all elaborated targets."""
        selected = [t for t in _TARGETS if _is_pcie(t) or not pcie_only]
        found = [(t, self.out[t.stem]) for t in selected if t.stem in self.out]
        if found:
            return found
        selected_stems = {t.stem for t in selected}
        matching_failures = sorted(
            (stem, err) for stem, err in self.failures.items() if stem in selected_stems
        )
        matching_skipped = sorted(
            (stem, reason) for stem, reason in self.skipped.items() if stem in selected_stems
        )
        non_pcie_out = any(not _is_pcie(t) and t.stem in self.out for t in _TARGETS)
        if (
            pcie_only
            and selected
            and non_pcie_out
            and not matching_failures
            and selected_stems <= set(self.skipped)
        ):
            self.skipTest(
                "No PCIe target elaborated; skipped="
                + "; ".join(f"{stem}: {reason}" for stem, reason in matching_skipped)
            )
        self.fail(
            f"No target could be elaborated for selection (pcie_only={pcie_only}); "
            f"failures={matching_failures!r} skipped={matching_skipped!r}"
        )

    # 1. Parser style ------------------------------------------------------------------------------

    def test_00_parser_style_and_alignment(self) -> None:
        scripts = _scripts_dir()
        if scripts is None:
            reason = _scripts_skip_reason()
            warnings.warn(reason, RuntimeWarning, stacklevel=2)
            self.skipTest(reason)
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
        self.assertTrue(_TARGETS, f"No target scripts found in {_TARGETS_DIR}")
        targets_by_stem = {t.stem: t for t in _TARGETS}
        for stem, reason in sorted(self.skipped.items()):
            with self.subTest(skipped=stem):
                self.assertIn(stem, targets_by_stem, f"Stale skipped target `{stem}`.")
                self.assertTrue(reason.strip(), f"Empty skip reason for `{stem}`.")
                self.assertEqual(
                    _skip_reason(targets_by_stem[stem]), reason,
                    f"Stale or unexplained skip reason for `{stem}`.",
                )
        self.assertTrue(self.out, "No target elaborated (failures are reported above).")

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

    # 5. PCIe device ID & DMA table_depth vs kernel driver -----------------------------------------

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

    def test_05b_pcie_dma_table_depth_matches_driver(self) -> None:
        defines = _parse_c_int_defines(_NPU_PCI_C)
        self.assertIn("NPU_PCI_DMA_MAX_CHUNKS", defines, f"NPU_PCI_DMA_MAX_CHUNKS not found in {_NPU_PCI_C}")
        max_chunks = defines["NPU_PCI_DMA_MAX_CHUNKS"]
        self.assertEqual(
            max_chunks, 256,
            f"Expected NPU_PCI_DMA_MAX_CHUNKS == 256 in {_NPU_PCI_C.name}, got {max_chunks}",
        )
        pcie_targets = [t for t in _TARGETS if _is_pcie(t)]
        self.assertGreaterEqual(
            len(pcie_targets), 3,
            f"Expected at least 3 targets/*_pcie.py targets, found {[t.name for t in pcie_targets]}",
        )
        for target, out in self._targets(pcie_only=True):
            with self.subTest(target=target.stem):
                depths = _parse_gateware_pcie_dma_table_depths(out / "gateware")
                for direction in ("writer", "reader"):
                    depth = depths[direction]
                    self.assertGreaterEqual(
                        depth, max_chunks,
                        f"{target.stem}: LitePCIeDMA {direction} table_depth={depth} < "
                        f"NPU_PCI_DMA_MAX_CHUNKS={max_chunks} in {_NPU_PCI_C.name}",
                    )
                    self.assertGreaterEqual(
                        depth, 256,
                        f"{target.stem}: LitePCIeDMA {direction} table_depth={depth} < 256",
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

    # Explicit dependency skip/warn/fail policy (no real elaboration) ------------------------------

    def test_09_dependency_skip_policy(self) -> None:
        tc = sys.modules[__name__]
        # `_skip_reason`: xc7k70t checks the companion platform relative to the repo root.
        base = get_build_dir("test_targets_contract", "skip_policy")
        base.mkdir(parents=True, exist_ok=True)
        xc7k = Path("xc7k70t_litenpu_pcie.py")
        rk   = Path("rk_xcku5p_litenpu_pcie.py")
        with tempfile.TemporaryDirectory(dir=str(base)) as tmp:
            root = Path(tmp) / "repo"
            with mock.patch.object(tc, "_REPO_ROOT", root):
                reason = _skip_reason(xc7k)
                self.assertIsNotNone(reason)
                self.assertIn("boards/platforms/xc7k70t_hyvision_pcie_opt01.py", reason)
                platform = root.parent / "boards" / "platforms" / "xc7k70t_hyvision_pcie_opt01.py"
                platform.parent.mkdir(parents=True)
                platform.write_text("", encoding="utf-8")
                self.assertIsNone(_skip_reason(xc7k))
        # `_skip_reason`: rk_xcku5p checks the optional litex-boards platform module.
        rk_reason = "litex_boards.platforms.aliexpress_rk_xcku5p not installed."
        for error in (None, ModuleNotFoundError("missing"), ImportError("missing"), ValueError("bad spec")):
            patcher = (
                mock.patch.object(tc.importlib.util, "find_spec", return_value=None)
                if error is None
                else mock.patch.object(tc.importlib.util, "find_spec", side_effect=error)
            )
            with patcher:
                self.assertEqual(_skip_reason(rk), rk_reason)
        with mock.patch.object(tc.importlib.util, "find_spec", return_value=mock.Mock(origin="litex_boards/__init__.py")):
            self.assertIsNone(_skip_reason(rk))
        self.assertIsNone(_skip_reason(Path("zynq_litenpu_axi.py")))

        # `_class_skip_reason`: pure, sorted and deterministic.
        self.assertIsNone(_class_skip_reason({}))
        skipped_a = {"xc7k70t_litenpu_pcie": "missing parent", "rk_xcku5p_litenpu_pcie": "missing platform"}
        skipped_b = dict(reversed(list(skipped_a.items())))
        reason_a = _class_skip_reason(skipped_a)
        self.assertEqual(reason_a, _class_skip_reason(skipped_b))
        self.assertIsNotNone(reason_a)
        for stem, why in skipped_a.items():
            self.assertIn(stem, reason_a)
            self.assertIn(why, reason_a)
        self.assertLess(reason_a.index("rk_xcku5p_litenpu_pcie"), reason_a.index("xc7k70t_litenpu_pcie"))

        def _case(targets: list[Path], elaborate):
            calls: list[str] = []

            class _Case(tc.TestTargetsContract):
                @classmethod
                def _elaborate(cls, target: Path) -> tuple[str, Path | None, str]:
                    calls.append(target.stem)
                    return elaborate(target)

            return _Case, calls

        def _setup(case_cls) -> tuple[unittest.SkipTest | None, list[warnings.WarningMessage]]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    case_cls.setUpClass()
                except unittest.SkipTest as exc:
                    skip_exc = exc
                else:
                    skip_exc = None
            return skip_exc, caught

        def _skip_warnings(caught) -> list[str]:
            return [
                str(w.message) for w in caught
                if issubclass(w.category, RuntimeWarning)
                and str(w.message).startswith("test_targets_contract: skipped targets:")
            ]

        ok = Path("zynq_litenpu_axi.py")

        # All targets dependency-skipped: explicit class SkipTest + deterministic warning.
        skip_all = {xc7k.stem: "missing parent", rk.stem: "missing platform"}
        Case, calls = _case([xc7k, rk], lambda t: self.fail("must not elaborate skipped targets"))
        with mock.patch.object(tc, "_TARGETS", [xc7k, rk]), \
             mock.patch.object(tc, "_skip_reason", side_effect=lambda t: skip_all.get(t.stem)):
            exc, caught = _setup(Case)
            self.assertIsInstance(exc, unittest.SkipTest)
            self.assertEqual(calls, [])
            self.assertEqual(Case.out, {})
            self.assertEqual(Case.failures, {})
            self.assertEqual(Case.skipped, skip_all)
            self.assertIn("All board-target elaborations skipped", str(exc))
            for stem, why in skip_all.items():
                self.assertIn(stem, str(exc))
                self.assertIn(why, str(exc))
            skip_warnings = _skip_warnings(caught)
            self.assertEqual(len(skip_warnings), 1)
            for stem, why in skip_all.items():
                self.assertIn(f"{stem}: {why}", skip_warnings[0])
            self.assertLess(skip_warnings[0].index(rk.stem), skip_warnings[0].index(xc7k.stem))

        # Partial skip + success: no class skip, out recorded, warning visible, `test_01` passes.
        skip_partial = {xc7k.stem: "missing parent"}
        Case, calls = _case([xc7k, ok], lambda t: (t.stem, Path("out") / t.stem, ""))
        with mock.patch.object(tc, "_TARGETS", [xc7k, ok]), \
             mock.patch.object(tc, "_skip_reason", side_effect=lambda t: skip_partial.get(t.stem)):
            exc, caught = _setup(Case)
            self.assertIsNone(exc)
            self.assertEqual(calls, [ok.stem])
            self.assertEqual(Case.out, {ok.stem: Path("out") / ok.stem})
            self.assertEqual(Case.failures, {})
            self.assertEqual(Case.skipped, skip_partial)
            skip_warnings = _skip_warnings(caught)
            self.assertEqual(len(skip_warnings), 1)
            self.assertIn(f"{xc7k.stem}: missing parent", skip_warnings[0])
            Case("test_01_all_targets_elaborate").test_01_all_targets_elaborate()

        # Partial skip + all attempted failed: corrected condition must NOT class-skip; `test_01` fails.
        Case, calls = _case([xc7k, ok], lambda t: (t.stem, None, f"{t.stem} elaboration failed"))
        with mock.patch.object(tc, "_TARGETS", [xc7k, ok]), \
             mock.patch.object(tc, "_skip_reason", side_effect=lambda t: skip_partial.get(t.stem)):
            exc, caught = _setup(Case)
            self.assertIsNone(exc)
            self.assertEqual(Case.out, {})
            self.assertEqual(set(Case.failures), {ok.stem})
            self.assertEqual(Case.skipped, skip_partial)
            self.assertEqual(len(_skip_warnings(caught)), 1)
            with self.assertRaises(AssertionError) as cm:
                Case("test_01_all_targets_elaborate").test_01_all_targets_elaborate()
            self.assertIn("elaboration failed", str(cm.exception))

        # No skips + all failed: no class skip, `test_01` fails.
        Case, calls = _case([ok], lambda t: (t.stem, None, "all failed"))
        with mock.patch.object(tc, "_TARGETS", [ok]), \
             mock.patch.object(tc, "_skip_reason", return_value=None):
            exc, caught = _setup(Case)
            self.assertIsNone(exc)
            self.assertEqual(Case.out, {})
            self.assertEqual(Case.skipped, {})
            self.assertEqual(_skip_warnings(caught), [])
            with self.assertRaises(AssertionError) as cm:
                Case("test_01_all_targets_elaborate").test_01_all_targets_elaborate()
            self.assertIn("all failed", str(cm.exception))

        # Zero targets/failures/skips: no class skip, `test_01` fails on targets/out.
        Case, calls = _case([], lambda t: self.fail("must not elaborate"))
        with mock.patch.object(tc, "_TARGETS", []), \
             mock.patch.object(tc, "_skip_reason", return_value=None):
            exc, caught = _setup(Case)
            self.assertIsNone(exc)
            self.assertEqual(calls, [])
            self.assertEqual((Case.out, Case.failures, Case.skipped), ({}, {}, {}))
            self.assertEqual(_skip_warnings(caught), [])
            with self.assertRaises(AssertionError) as cm:
                Case("test_01_all_targets_elaborate").test_01_all_targets_elaborate()
            self.assertIn("No target scripts found", str(cm.exception))

        # `test_01` rejects stale/unexplained skip entries.
        Case, _ = _case([xc7k, ok], lambda t: (t.stem, Path("out") / t.stem, ""))
        Case.out, Case.failures, Case.skipped = {ok.stem: Path("out") / ok.stem}, {}, {"ghost": "stale"}
        with mock.patch.object(tc, "_TARGETS", [xc7k, ok]), \
             mock.patch.object(tc, "_skip_reason", return_value=None):
            with self.assertRaises(AssertionError) as cm:
                Case("test_01_all_targets_elaborate").test_01_all_targets_elaborate()
            self.assertIn("Stale skipped target", str(cm.exception))
            Case.skipped = {xc7k.stem: "fabricated reason"}
            with self.assertRaises(AssertionError) as cm:
                Case("test_01_all_targets_elaborate").test_01_all_targets_elaborate()
            self.assertIn("Stale or unexplained skip reason", str(cm.exception))

        # `_targets()` selection and skip/fail policy.
        non_pcie = Path("xc7k70t_litenpu_baremetal.py")
        selection = sorted([xc7k, non_pcie, rk])
        with mock.patch.object(tc, "_TARGETS", selection):
            case = tc.TestTargetsContract("test_01_all_targets_elaborate")
            out_map = {
                xc7k.stem: Path("out/xc7k_pcie"),
                non_pcie.stem: Path("out/xc7k_baremetal"),
                rk.stem: Path("out/rk_pcie"),
            }
            case.out, case.failures, case.skipped = out_map, {}, {}
            self.assertEqual(
                case._targets(),
                [(t, out_map[t.stem]) for t in selection],
            )
            self.assertEqual(
                case._targets(pcie_only=True),
                [(t, out_map[t.stem]) for t in selection if _is_pcie(t)],
            )

            # Empty out + failures: fail with details.
            case.out, case.failures, case.skipped = {}, {xc7k.stem: "elaboration boom"}, {}
            with self.assertRaises(AssertionError) as cm:
                case._targets(pcie_only=True)
            self.assertIn("pcie_only=True", str(cm.exception))
            self.assertIn(xc7k.stem, str(cm.exception))
            self.assertIn("elaboration boom", str(cm.exception))

            # PCIe-only: all matching PCIe targets skipped, non-PCIe out present -> explicit skip.
            case.out, case.failures = {non_pcie.stem: Path("out/xc7k_baremetal")}, {}
            case.skipped = {xc7k.stem: "missing parent", rk.stem: "missing platform"}
            with self.assertRaises(unittest.SkipTest) as cm:
                case._targets(pcie_only=True)
            self.assertIn("No PCIe target elaborated; skipped=", str(cm.exception))
            self.assertIn(f"{rk.stem}: missing platform", str(cm.exception))
            self.assertIn(f"{xc7k.stem}: missing parent", str(cm.exception))
            self.assertLess(str(cm.exception).index(rk.stem), str(cm.exception).index(xc7k.stem))

            # Mixed PCIe failure + skip must fail (skip decision only considers matching PCIe targets).
            case.failures = {xc7k.stem: "pcie elaboration boom"}
            case.skipped = {rk.stem: "missing platform"}
            with self.assertRaises(AssertionError) as cm:
                case._targets(pcie_only=True)
            self.assertIn("pcie_only=True", str(cm.exception))
            self.assertIn("pcie elaboration boom", str(cm.exception))
            self.assertIn("missing platform", str(cm.exception))

            # Non-PCIe empty out never skips.
            case.out, case.failures = {}, {}
            case.skipped = {xc7k.stem: "missing parent", rk.stem: "missing platform"}
            with self.assertRaises(AssertionError) as cm:
                case._targets()
            self.assertIn("pcie_only=False", str(cm.exception))

        # PCIe-only with zero PCIe targets (or no non-PCIe output) fails, never skips.
        with mock.patch.object(tc, "_TARGETS", [non_pcie]):
            case = tc.TestTargetsContract("test_01_all_targets_elaborate")
            case.out, case.failures, case.skipped = {non_pcie.stem: Path("out/bm")}, {}, {}
            with self.assertRaises(AssertionError) as cm:
                case._targets(pcie_only=True)
            self.assertIn("pcie_only=True", str(cm.exception))
        with mock.patch.object(tc, "_TARGETS", [xc7k]):
            case = tc.TestTargetsContract("test_01_all_targets_elaborate")
            case.out, case.failures, case.skipped = {}, {}, {xc7k.stem: "missing parent"}
            with self.assertRaises(AssertionError) as cm:
                case._targets(pcie_only=True)
            self.assertIn("pcie_only=True", str(cm.exception))

        # `test_00`: missing litex-boards scripts warns + skips explicitly mentioning `.github/scripts`.
        case = tc.TestTargetsContract("test_00_parser_style_and_alignment")
        with mock.patch.object(tc, "_scripts_dir", return_value=None):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaises(unittest.SkipTest) as cm:
                    case.test_00_parser_style_and_alignment()
        self.assertIn(".github/scripts", str(cm.exception))
        self.assertTrue(
            any(
                issubclass(w.category, RuntimeWarning) and ".github/scripts" in str(w.message)
                for w in caught
            )
        )
        if _scripts_dir() is not None:
            case.test_00_parser_style_and_alignment()


if __name__ == "__main__":
    unittest.main()
