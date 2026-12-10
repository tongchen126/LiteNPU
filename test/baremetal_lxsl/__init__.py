#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Legacy bare-metal `LXSL` UART job-scheduler test firmware helpers (`test/baremetal_lxsl/firmware`)."""

import os

from litenpu.software import (
    build_scheduler_firmware,
    get_firmware_dir,
    get_include_dir,
    get_litex_sources,
    get_src_dir,
)

_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))
_FIRMWARE_DIR = os.path.join(_THIS_DIR, "firmware")


def get_lxsl_firmware_dir() -> str:
    """Return absolute path to `test/baremetal_lxsl/firmware`."""
    return _FIRMWARE_DIR


__all__ = [
    "get_firmware_dir",
    "get_lxsl_firmware_dir",
    "get_include_dir",
    "get_src_dir",
    "get_litex_sources",
    "build_scheduler_firmware",
]
