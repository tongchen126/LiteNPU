#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN portable Migen/LiteX compute engine cores (Unit U4: PE array, accumulator, epilogue, tile FSM)."""

from litexnn.core.pe import SIMDPEArray
from litexnn.core.accum import TileAccumulator
from litexnn.core.epilogue import (
    EPILOGUE_SINK_LAYOUT,
    EPILOGUE_SOURCE_LAYOUT,
    RequantEpilogue,
)
from litexnn.core.engine import (
    DMA_CMD_LAYOUT,
    TileEngine,
)

__all__ = [
    "SIMDPEArray",
    "TileAccumulator",
    "EPILOGUE_SINK_LAYOUT",
    "EPILOGUE_SOURCE_LAYOUT",
    "RequantEpilogue",
    "DMA_CMD_LAYOUT",
    "TileEngine",
]
