#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN bus & memory stream adapters (Unit U5: Wishbone and LiteDRAMNativePort TensorDMA)."""

from litexnn.frontend.dma import (
    OnChipArenaScratchpad,
    TensorDMA,
    TensorDMANative,
    TensorDMAWishbone,
)

__all__ = [
    "OnChipArenaScratchpad",
    "TensorDMA",
    "TensorDMANative",
    "TensorDMAWishbone",
]
