#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU SoC integration helpers (Unit U7: `LiteNPUCore` and `add_litenpu`)."""

from litenpu.soc.board import (
    LITENPU_PCIE_BOARD_GPIO_SLOT,
    LITENPU_PCIE_CSR_PAGE_BYTES,
    add_litenpu_jtag_cable,
    add_litenpu_sysmon_constants,
    litenpu_pcie_csr_map,
)
from litenpu.soc.integration import (
    LiteNPUCore,
    add_litenpu,
)
from litenpu.soc.pcie_bridge import MSIPulseRearmAdapter, VRAMDMAAXIBridge, VRAMDMABridge

__all__ = [
    "LITENPU_PCIE_BOARD_GPIO_SLOT",
    "LITENPU_PCIE_CSR_PAGE_BYTES",
    "LiteNPUCore",
    "MSIPulseRearmAdapter",
    "VRAMDMAAXIBridge",
    "VRAMDMABridge",
    "add_litenpu",
    "add_litenpu_jtag_cable",
    "add_litenpu_sysmon_constants",
    "litenpu_pcie_csr_map",
]
