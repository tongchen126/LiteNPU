#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LEGACY / DEPRECATED: bare-metal `LXSL` UART job-scheduler firmware helpers (`firmware/legacy_lxsl/firmware`).

This directory is isolated from production packaging and kept only as a transitional
verification/bring-up asset. Use `litenpu.deploy.legacy_lxsl` for programmatic access.
"""

import os

from litenpu.deploy.legacy_lxsl import (
    build_scheduler_firmware,
    get_firmware_dir,
)
from litenpu.software import (
    get_include_dir,
    get_litex_sources,
    get_src_dir,
)

_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))
_FIRMWARE_DIR = os.path.join(_THIS_DIR, "firmware")


def get_lxsl_firmware_dir() -> str:
    """Return path to `firmware/legacy_lxsl/firmware`."""
    return _FIRMWARE_DIR


__all__ = [
    "get_firmware_dir",
    "get_lxsl_firmware_dir",
    "get_include_dir",
    "get_src_dir",
    "get_litex_sources",
    "build_scheduler_firmware",
]
