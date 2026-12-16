#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU production software assets (`software/include`, `software/pcie_boot_rom`)."""

import os

_SOFTWARE_DIR  = os.path.dirname(os.path.abspath(__file__))
_INCLUDE_DIR   = os.path.join(_SOFTWARE_DIR, "include")
_BOOT_ROM_DIR  = os.path.join(_SOFTWARE_DIR, "pcie_boot_rom")


def get_include_dir() -> str:
    """Return path to the LiteNPU C header directory (`software/include`)."""
    return _INCLUDE_DIR


def get_boot_rom_dir() -> str:
    """Return path to the PCIe boot ROM source directory (`software/pcie_boot_rom`)."""
    return _BOOT_ROM_DIR


__all__ = [
    "get_include_dir",
    "get_boot_rom_dir",
]
