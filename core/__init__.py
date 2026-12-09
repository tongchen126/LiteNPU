#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN portable Migen/LiteX compute engine cores (Unit U4: PE array, accumulator, epilogue, buffers, subengines, tile FSM)."""

from litexnn.core.pe import SIMDPEArray
from litexnn.core.accum import TileAccumulator
from litexnn.core.epilogue import (
    EPILOGUE_SINK_LAYOUT,
    EPILOGUE_SOURCE_LAYOUT,
    RequantEpilogue,
)
from litexnn.core.buffers import (
    ActivationPingPongBuffer,
    EpilogueParamBuffer,
    LutTableBuffer,
    OutputWordPacker,
    WeightPingPongBuffer,
)
from litexnn.core.zp_comp import ZeroPointCompensator
from litexnn.core.subengine import (
    DMA_CMD_LAYOUT,
    DMAStreamMux,
    act_issue_dma_cmd,
    drive_dma_cmd_1d,
    drive_dma_cmd_2d,
    mux_dma_cmd_2to1,
    mux_dma_cmd_3to1,
    mux_dma_wr_data_2to1,
)
from litexnn.core.pointwise import PointwiseEngine
from litexnn.core.dma_ops import DMA2DOpEngine
from litexnn.core.spatial2d import Spatial2DUnit
from litexnn.core.transpose import TileTransposeUnit
from litexnn.core.norm_reduce import NormReduceEngine
from litexnn.core.unpack import WeightUnpacker
from litexnn.core.cmd_ring import CommandRing, HW_DESC_BYTES, HW_DESC_WORDS
from litexnn.core.csr_defs import (
    DevReadbackCSRStorage,
    attach_cmdq_engine_ports,
    attach_engine_csrs,
    build_w1c_irq_logic,
    compute_engine_topology_word,
    drive_readonly_cap_csrs,
)
from litexnn.core.engine import TileEngine

__all__ = [
    "SIMDPEArray",
    "TileAccumulator",
    "EPILOGUE_SINK_LAYOUT",
    "EPILOGUE_SOURCE_LAYOUT",
    "RequantEpilogue",
    "EpilogueParamBuffer",
    "LutTableBuffer",
    "ActivationPingPongBuffer",
    "WeightPingPongBuffer",
    "OutputWordPacker",
    "ZeroPointCompensator",
    "DMA_CMD_LAYOUT",
    "DMAStreamMux",
    "drive_dma_cmd_2d",
    "drive_dma_cmd_1d",
    "act_issue_dma_cmd",
    "mux_dma_cmd_2to1",
    "mux_dma_cmd_3to1",
    "mux_dma_wr_data_2to1",
    "PointwiseEngine",
    "DMA2DOpEngine",
    "Spatial2DUnit",
    "TileTransposeUnit",
    "NormReduceEngine",
    "WeightUnpacker",
    "HW_DESC_BYTES",
    "HW_DESC_WORDS",
    "CommandRing",
    "TileEngine",
]
