#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN SoC integration helpers (Unit U7: `LiteXNNCore` and `add_litexnn`)."""

from litexnn.soc.integration import LiteXNNCore, add_litexnn
from litexnn.soc.pcie_bridge import MSIPulseRearmAdapter, VRAMDMABridge

__all__ = [
    "LiteXNNCore",
    "MSIPulseRearmAdapter",
    "VRAMDMABridge",
    "add_litexnn",
]
