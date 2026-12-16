#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU v4 Phase 1D-2 PCIe Target & Hot-Reload Safety Verification."""

from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys
import unittest

from litenpu.common import get_build_dir, get_tool_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TARGET_PY = _REPO_ROOT / "targets" / "xc7k70t_litenpu_pcie.py"
_RELOAD_SH = _REPO_ROOT / "deploy" / "pcie_reload.sh"
_WORK_DIR  = get_build_dir("m9_pcie_bridge_test")


def _parse_csr_csv_text(text: str) -> tuple[dict[str, int], dict[str, str], dict[str, int]]:
    regs: dict[str, int] = {}
    consts: dict[str, str] = {}
    regions: dict[str, int] = {}
    for row in csv.reader(text.splitlines()):
        if not row or row[0].startswith("#"):
            continue
        if row[0] == "csr_register":
            regs[row[1]] = int(row[2], 0)
        elif row[0] == "constant":
            consts[row[1]] = row[2]
        elif row[0] == "csr_base":
            regions[row[1]] = int(row[2], 0)
    return regs, consts, regions


class TestV4Phase1D2PCIeBridge(unittest.TestCase):
    """Verifies PCIe target CSR/constant contract and hot-reload script safety."""

    def test_02_pcie_target_csrs_and_hot_reload_script_safety(self) -> None:
        out_dir = _WORK_DIR / "pcie_target_no_compile"
        out_dir.mkdir(parents=True, exist_ok=True)
        env = get_tool_env(include_vivado=False)

        subprocess.run(
            [sys.executable, str(_TARGET_PY), "--build", "--no-compile", "--output-dir", str(out_dir)],
            env=env, check=True, capture_output=True, text=True,
        )
        regs, consts, regions = _parse_csr_csv_text((out_dir / "csr.csv").read_text(encoding="utf-8"))
        for req_reg in ("vram_dma_h2c_base_lo", "vram_dma_h2c_base_hi", "vram_dma_c2h_base_lo", "vram_dma_c2h_base_hi"):
            self.assertIn(req_reg, regs)
        self.assertIn("pcie_msi", regions)
        self.assertTrue(any(k.startswith("pcie_msi_") for k in regs))
        self.assertEqual(int(consts["litenpu_dma_phys_offset_lo"], 0), 0)
        self.assertEqual(int(consts["litenpu_mem_is_device_local"], 0), 1)

        dry = subprocess.run(["bash", str(_RELOAD_SH), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("openFPGALoader", dry.stdout)
        self.assertNotIn("--flash", dry.stdout)

        for forbidden in ("--flash", "-f"):
            bad = subprocess.run(["bash", str(_RELOAD_SH), forbidden], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0, f"pcie_reload.sh must reject {forbidden}")


if __name__ == "__main__":
    unittest.main()
