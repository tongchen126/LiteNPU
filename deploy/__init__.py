#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Core FPGA hardware build (`build_hw`), deployment bundle (`bundle`), and board transport (`transport`) APIs."""

from litenpu.deploy.build_hw import build_board_hardware
from litenpu.deploy.bundle import create_deployment_bundle
from litenpu.deploy.transport import (
    DDRMemoryStager,
    encode_sfl_frame,
    export_boot_json,
    export_sdcard_bundle,
    format_debug_commands,
    load_boot_json_segments,
    load_sram_bitstream,
    parse_csr_csv,
    parse_soc_metadata,
    sync_bios_prompt,
    upload_segments_and_boot_sfl,
)

__all__ = [
    "build_board_hardware",
    "create_deployment_bundle",
    "DDRMemoryStager",
    "encode_sfl_frame",
    "export_boot_json",
    "export_sdcard_bundle",
    "format_debug_commands",
    "load_boot_json_segments",
    "load_sram_bitstream",
    "parse_csr_csv",
    "parse_soc_metadata",
    "sync_bios_prompt",
    "upload_segments_and_boot_sfl",
]
