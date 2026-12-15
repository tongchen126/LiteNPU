#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Core FPGA hardware build (`build_hw`), deployment bundle (`bundle`), and board transport (`transport`) APIs.

Legacy/deprecated transitional serial client helpers (`LXSLClient`, `encode_lxsl_frame`) remain
exported from `deploy.transport` as a debug path for existing tests/bring-up flows; new code should
use the production runtime/driver APIs instead of legacy framed serial control.
"""

from litenpu.deploy.build_hw import build_board_hardware
from litenpu.deploy.bundle import create_deployment_bundle
from litenpu.deploy.transport import (
    DDRMemoryStager,
    LXSLClient,
    encode_lxsl_frame,
    encode_sfl_frame,
    export_boot_json,
    export_sdcard_bundle,
    format_debug_commands,
    load_boot_json_segments,
    load_sram_bitstream,
    parse_csr_csv,
    parse_scheduler_serial_log,
    parse_soc_metadata,
    sync_bios_prompt,
    upload_segments_and_boot_sfl,
    wait_scheduler_ready,
)

__all__ = [
    "build_board_hardware",
    "create_deployment_bundle",
    "DDRMemoryStager",
    "LXSLClient",
    "encode_lxsl_frame",
    "encode_sfl_frame",
    "export_boot_json",
    "export_sdcard_bundle",
    "format_debug_commands",
    "load_boot_json_segments",
    "load_sram_bitstream",
    "parse_csr_csv",
    "parse_scheduler_serial_log",
    "parse_soc_metadata",
    "sync_bios_prompt",
    "upload_segments_and_boot_sfl",
    "wait_scheduler_ready",
]
