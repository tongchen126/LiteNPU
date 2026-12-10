#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU SoC integration helpers (Unit U7: `LiteNPUCore` and `add_litenpu`)."""

from litenpu.soc.integration import (
    LiteNPUCore,
    add_litenpu,
)
from litenpu.soc.pcie_bridge import MSIPulseRearmAdapter, VRAMDMABridge

__all__ = [
    "LiteNPUCore",
    "MSIPulseRearmAdapter",
    "VRAMDMABridge",
    "add_litenpu",
]
