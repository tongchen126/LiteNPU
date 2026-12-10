#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU bus & memory stream adapters (Unit U5: AXI4, Wishbone, and LiteDRAMNativePort TensorDMA)."""

from litenpu.frontend.dma import (
    OnChipArenaScratchpad,
    TensorDMA,
    TensorDMAAXI,
    TensorDMANative,
    TensorDMAWishbone,
)

__all__ = [
    "OnChipArenaScratchpad",
    "TensorDMA",
    "TensorDMAAXI",
    "TensorDMANative",
    "TensorDMAWishbone",
]
