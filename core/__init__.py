#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN portable Migen/LiteX compute engine cores (Unit U4: PE array, accumulator, epilogue, subengines, tile FSM)."""

from litexnn.core.pe import SIMDPEArray
from litexnn.core.accum import TileAccumulator
from litexnn.core.epilogue import (
    EPILOGUE_SINK_LAYOUT,
    EPILOGUE_SOURCE_LAYOUT,
    RequantEpilogue,
)
from litexnn.core.subengine import (
    DMA_CMD_LAYOUT,
    DMAStreamMux,
)
from litexnn.core.dma_ops import DMA2DOpEngine
from litexnn.core.spatial2d import Spatial2DUnit
from litexnn.core.transpose import TileTransposeUnit
from litexnn.core.norm_reduce import NormReduceEngine
from litexnn.core.unpack import WeightUnpacker
from litexnn.core.engine import TileEngine

__all__ = [
    "SIMDPEArray",
    "TileAccumulator",
    "EPILOGUE_SINK_LAYOUT",
    "EPILOGUE_SOURCE_LAYOUT",
    "RequantEpilogue",
    "DMA_CMD_LAYOUT",
    "DMAStreamMux",
    "DMA2DOpEngine",
    "Spatial2DUnit",
    "TileTransposeUnit",
    "NormReduceEngine",
    "WeightUnpacker",
    "TileEngine",
]
