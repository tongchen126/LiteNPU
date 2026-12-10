#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU portable Migen/LiteX compute engine cores (Unit U4: PE array, accumulator, epilogue, buffers, subengines, tile FSM)."""

from litenpu.core.pe import SIMDPEArray
from litenpu.core.accum import TileAccumulator
from litenpu.core.epilogue import (
    EPILOGUE_SINK_LAYOUT,
    EPILOGUE_SOURCE_LAYOUT,
    RequantEpilogue,
)
from litenpu.core.buffers import (
    ActivationPingPongBuffer,
    EpilogueParamBuffer,
    LutTableBuffer,
    OutputWordPacker,
    WeightPingPongBuffer,
)
from litenpu.core.zp_comp import ZeroPointCompensator
from litenpu.core.subengine import (
    DMA_CMD_LAYOUT,
    DMAStreamMux,
    act_issue_dma_cmd,
    drive_dma_cmd_1d,
    drive_dma_cmd_2d,
    mux_dma_cmd_2to1,
    mux_dma_cmd_3to1,
    mux_dma_wr_data_2to1,
)
from litenpu.core.pointwise import PointwiseEngine
from litenpu.core.dma_ops import DMA2DOpEngine
from litenpu.core.spatial2d import Spatial2DUnit
from litenpu.core.transpose import TileTransposeUnit
from litenpu.core.norm_reduce import NormReduceEngine
from litenpu.core.unpack import WeightUnpacker
from litenpu.core.cmd_ring import CommandRing, HW_DESC_BYTES, HW_DESC_WORDS
from litenpu.core.csr_defs import (
    DevReadbackCSRStorage,
    attach_cmdq_engine_ports,
    attach_engine_csrs,
    build_w1c_irq_logic,
    compute_engine_topology_word,
    drive_readonly_cap_csrs,
)
from litenpu.core.engine import TileEngine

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
