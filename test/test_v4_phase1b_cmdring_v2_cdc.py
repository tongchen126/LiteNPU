#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU v4 Phase 1B static AST & dual-SoC `csr.csv` contract verification suite."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
import re
import tempfile
import unittest

from migen import ClockDomain
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.export import get_csr_csv
from litex.soc.integration.soc_core import SoCMini
from litedram.common import LiteDRAMNativePort

from litenpu.common import (
    HWFeature,
    get_build_dir,
)
from litenpu.core import csr_defs
from litenpu.soc.integration import add_litenpu


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_ROOT = get_build_dir("refactor", "P3B", "test_t2b", "phase1b_verify")

# Canonical MMIO Byte Offsets (`0x00 .. 0xF8`) inside `LiteNPUCore` CSR Bank -----------------------

CSR_CMDQ_ERR_IDX_OFF       = 0xD8
CSR_INFO_HW_INFO_OFF       = 0xDC
CSR_INFO_NPU_CLK_HZ_OFF    = 0xE0
CSR_INFO_SYS_CLK_HZ_OFF    = 0xE4
CSR_INFO_HW_CONFIG_ID_OFF  = 0xE8
CSR_INFO_TOTAL_BUSY_LO_OFF = 0xEC
CSR_INFO_TOTAL_BUSY_HI_OFF = 0xF0
CSR_INFO_TOTAL_STALL_LO_OFF = 0xF4
CSR_INFO_TOTAL_STALL_HI_OFF = 0xF8

INFO_CSR_NAMES_OFFS = (
    ("litenpu_info_hw_info",             CSR_INFO_HW_INFO_OFF),
    ("litenpu_info_npu_clk_hz",          CSR_INFO_NPU_CLK_HZ_OFF),
    ("litenpu_info_sys_clk_hz",          CSR_INFO_SYS_CLK_HZ_OFF),
    ("litenpu_info_hw_config_id",        CSR_INFO_HW_CONFIG_ID_OFF),
    ("litenpu_info_total_busy_cycles_lo", CSR_INFO_TOTAL_BUSY_LO_OFF),
    ("litenpu_info_total_busy_cycles_hi", CSR_INFO_TOTAL_BUSY_HI_OFF),
    ("litenpu_info_total_stall_cycles_lo", CSR_INFO_TOTAL_STALL_LO_OFF),
    ("litenpu_info_total_stall_cycles_hi", CSR_INFO_TOTAL_STALL_HI_OFF),
)


# Main Phase 1B Verification Test Suite ------------------------------------------------------------

class TestV4Phase1BCmdRingV2AndCDC(unittest.TestCase):
    """Static AST / `csr.csv` verification suite for LiteNPU v4 Phase 1B."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=_WORK_ROOT, prefix="phase1b_")
        cls.work_dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # ----------------------------------------------------------------------------------------------
    # Contract 7: Static AST & Dual-SoC (`sys` vs `cd_npu`) `csr.csv` Cleanliness Assertions
    # ----------------------------------------------------------------------------------------------

    def test_01_ast_and_csr_csv_single_source_of_truth(self) -> None:
        """Verify Contract 7: zero `SchedulerCSR`/`EventManager`, single-source CSRs & 1:1 `csr.csv`."""
        forbidden_symbols = {"SchedulerCSR", "EventManager", "EventSourceProcess", "EventSourcePulse", "EventSourceLevel"}
        csr_ctor_names    = {"CSRStorage", "CSRStatus", "DevReadbackCSRStorage"}

        # 1. Scan all `.py` files under `core/` and `soc/` for forbidden legacy scheduler/IRQ symbols.
        offenders: list[str] = []
        for sub in ("core", "soc"):
            for py_path in sorted((_REPO_ROOT / sub).rglob("*.py")):
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
                rel  = py_path.relative_to(_REPO_ROOT)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id in forbidden_symbols:
                        offenders.append(f"{rel}:{node.lineno}: Name({node.id})")
                    elif isinstance(node, ast.Attribute) and node.attr in forbidden_symbols:
                        offenders.append(f"{rel}:{node.lineno}: Attr({node.attr})")
                    elif isinstance(node, ast.ClassDef) and node.name in forbidden_symbols:
                        offenders.append(f"{rel}:{node.lineno}: ClassDef({node.name})")
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            if alias.name in forbidden_symbols:
                                offenders.append(f"{rel}:{node.lineno}: Import({alias.name})")
        self.assertEqual(offenders, [], "Forbidden legacy SchedulerCSR/EventManager found:\n" + "\n".join(offenders))

        # 2. Assert `TileEngine` (`core/engine.py`), `_EngineCDCBridge` (`soc/integration.py`),
        #    and `LiteNPUCore` contain zero manual `CSRStorage`/`CSRStatus` calls; CSR declarations
        #    live in `core/csr_defs.py` (the new info bank uses `EngineInfoCSR`/`attach_info_csrs`).
        for rel_file, cls_name in (
            ("core/engine.py", "TileEngine"),
            ("soc/integration.py", "_EngineCDCBridge"),
            ("soc/integration.py", "LiteNPUCore"),
        ):
            tree = ast.parse((_REPO_ROOT / rel_file).read_text(encoding="utf-8"), filename=rel_file)
            cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
            self.assertEqual(len(cls_nodes), 1, f"Missing class {cls_name} in {rel_file}")
            cls_node = cls_nodes[0]

            calls_attach = False
            manual_csrs: list[str] = []
            for node in ast.walk(cls_node):
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.id if isinstance(node.func, ast.Name) else
                        node.func.attr if isinstance(node.func, ast.Attribute) else
                        ""
                    )
                    if fn_name in ("attach_engine_csrs", "attach_info_csrs", "EngineInfoCSR"):
                        calls_attach = True
                    elif fn_name in csr_ctor_names:
                        manual_csrs.append(f"{rel_file}:{node.lineno}:{fn_name}")
            self.assertTrue(calls_attach, f"{cls_name} in {rel_file} does not use the shared CSR helpers!")
            self.assertEqual(
                manual_csrs, [],
                f"{cls_name} in {rel_file} duplicates CSR declarations outside core/csr_defs.py: {manual_csrs}",
            )
        csr_defs_src = (_REPO_ROOT / "core" / "csr_defs.py").read_text(encoding="utf-8")
        self.assertIn("class EngineInfoCSR(", csr_defs_src)
        self.assertIn("def attach_info_csrs(", csr_defs_src)

        # 3. Elaborate both `clock_domain='sys'` and `clock_domain='npu'` SoCs and compare `csr.csv`.
        class _DummyCrossbar:
            def get_port(self, mode: str = "read", data_width: int = 128, clock_domain: str = "sys"):
                return LiteDRAMNativePort(
                    mode=mode, address_width=29, data_width=data_width, clock_domain=clock_domain,
                )

        class _DummySDRAM:
            def __init__(self) -> None:
                self.crossbar = _DummyCrossbar()

        def build_csr_map(cd_name: str) -> tuple[list[tuple[str, int, int, str]], dict[str, str]]:
            plat = GenericPlatform("sim", [], [])
            soc  = SoCMini(plat, clk_freq=int(100e6), csr_data_width=32)
            soc.cd_sys = ClockDomain("sys")
            if cd_name != "sys":
                soc.clock_domains.cd_npu = ClockDomain(cd_name)
            soc.sdram = _DummySDRAM()
            add_litenpu(
                soc,
                mode                = "native",
                features            = HWFeature.CNN,
                onchip_arena_kb     = 64,
                clock_domain        = cd_name,
                npu_clk_freq        = (133_333_333 if cd_name != "sys" else None),
                with_irq            = True,
                vram_bytes          = 0x0000_0002_0000_0000,
                mem_is_device_local = True,
            )
            soc.finalize()
            csv_text = get_csr_csv(
                csr_regions = soc.csr.regions,
                constants   = soc.constants,
                mem_regions = soc.bus.regions,
            )
            out_dir = self.work_dir / f"csr_soc_{cd_name}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "csr.csv").write_text(csv_text, encoding="utf-8")

            regs: list[tuple[str, int, int, str]] = []
            consts: dict[str, str] = {}
            for row in csv.reader(csv_text.splitlines()):
                if not row or row[0].startswith("#"):
                    continue
                if row[0] == "csr_register" and row[1].startswith("litenpu_"):
                    regs.append((row[1], int(row[2], 0), int(row[3], 0), row[4]))
                elif row[0] == "constant" and row[1].startswith("litenpu_"):
                    consts[row[1].upper()] = row[2]
            return regs, consts

        regs_sys, consts_sys = build_csr_map("sys")
        regs_npu, consts_npu = build_csr_map("npu")

        self.assertEqual(len(regs_sys), 63, f"Expected 63 LiteNPU CSRs (0x00..0xF8), got {len(regs_sys)}")
        self.assertEqual(regs_sys, regs_npu, "LiteNPU CSR table mismatch between sys and cd_npu SoCs!")
        base_addr = regs_sys[0][1]
        self.assertEqual(regs_sys[0][0],  "litenpu_engine_caps0")
        self.assertEqual(regs_sys[-1][0], "litenpu_info_total_stall_cycles_hi")
        self.assertEqual(regs_sys[-1][1] - base_addr, CSR_INFO_TOTAL_STALL_HI_OFF)
        cmdq_err_idx = next(r for r in regs_sys if r[0] == "litenpu_cmdq_err_idx")
        self.assertEqual(cmdq_err_idx[1] - base_addr, CSR_CMDQ_ERR_IDX_OFF)
        reg_by_name = {r[0]: (r[1] - base_addr, r[2], r[3]) for r in regs_sys}
        for name, off in INFO_CSR_NAMES_OFFS:
            self.assertIn(name, reg_by_name, f"Missing info/telemetry CSR {name}")
            self.assertEqual(reg_by_name[name], (off, 1, "ro"), f"Bad info CSR {name}: {reg_by_name[name]}")
        self.assertEqual(int(consts_sys["LITENPU_NPU_CLK_FREQ"]), 100_000_000)
        self.assertEqual(int(consts_npu["LITENPU_NPU_CLK_FREQ"]), 133_333_333)
        for r_name, _, _, _ in regs_sys:
            self.assertNotIn("scheduler", r_name)
            self.assertFalse(r_name.startswith("litenpu_ev_"), f"Unexpected EventManager CSR: {r_name}")
        self.assertNotIn("LITENPU_INTERRUPT", set(consts_sys) ^ set(consts_npu))

    def test_02_info_constants_c_header_parity(self) -> None:
        """Verify Python info flags/ABI constants and encoding match `litenpu_hw_regs.h` (read-only)."""
        hdr = (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_hw_regs.h").read_text(
            encoding="utf-8"
        )

        def _c_macro(name: str) -> int:
            m = re.search(rf"^\s*#define\s+{re.escape(name)}\s+([^\n/]+)", hdr, re.M)
            self.assertIsNotNone(m, f"Missing C macro {name} in litenpu_hw_regs.h")
            expr = m.group(1).strip()
            mshift = re.fullmatch(r"\(\s*(\d+)[uUlL]*\s*<<\s*(\d+)[uUlL]*\s*\)", expr)
            if mshift is not None:
                return int(mshift.group(1)) << int(mshift.group(2))
            mint = re.fullmatch(r"(0[xX][0-9A-Fa-f]+|\d+)[uUlL]*", expr)
            self.assertIsNotNone(mint, f"Unsupported C macro expression for {name}: {expr!r}")
            return int(mint.group(1), 0)

        self.assertEqual(csr_defs.INFO_HW_INFO_CLOCKS_VALID, _c_macro("LITENPU_INFO_CLOCKS_VALID"))
        self.assertEqual(csr_defs.INFO_HW_INFO_MONOTONIC_TELEMETRY, _c_macro("LITENPU_INFO_MONOTONIC_TELEMETRY"))
        self.assertEqual(csr_defs.INFO_HW_INFO_CLOCK_DOMAIN_ASYNC, _c_macro("LITENPU_INFO_CLOCK_DOMAIN_ASYNC"))
        self.assertEqual(csr_defs.INFO_HW_INFO_CONFIG_ID_VALID, _c_macro("LITENPU_INFO_CONFIG_ID_VALID"))
        self.assertEqual(csr_defs.INFO_HW_INFO_ABI_VERSION_SHIFT, _c_macro("LITENPU_INFO_ABI_VERSION_SHIFT"))
        self.assertEqual(csr_defs.INFO_HW_INFO_ABI_VERSION_MASK, _c_macro("LITENPU_INFO_ABI_VERSION_MASK"))
        self.assertEqual(csr_defs.INFO_HW_INFO_ABI_VERSION, _c_macro("LITENPU_INFO_ABI_VERSION"))
        self.assertEqual(csr_defs.INFO_HW_INFO_FLAGS_MASK, _c_macro("LITENPU_INFO_FLAGS_MASK"))
        # Mask is unshifted (`0xFF`), and encoding applies the mask before shifting into bits[15:8].
        self.assertEqual(csr_defs.INFO_HW_INFO_ABI_VERSION_MASK, 0xFF)
        c_mask = _c_macro("LITENPU_INFO_ABI_VERSION_MASK")
        c_shift = _c_macro("LITENPU_INFO_ABI_VERSION_SHIFT")
        c_abi = _c_macro("LITENPU_INFO_ABI_VERSION")
        encoded = (
            (csr_defs.INFO_ABI_VERSION & csr_defs.INFO_HW_INFO_ABI_VERSION_MASK)
            << csr_defs.INFO_HW_INFO_ABI_VERSION_SHIFT
        )
        self.assertEqual(encoded, c_abi << c_shift)
        self.assertEqual((encoded >> c_shift) & c_mask, c_abi)
        self.assertEqual(encoded & ~(c_mask << c_shift), 0)


if __name__ == "__main__":
    unittest.main()
