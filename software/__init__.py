#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN bare-metal C runtime headers and firmware build helpers (Unit U6)."""

import os

_SOFTWARE_DIR = os.path.dirname(os.path.abspath(__file__))
_INCLUDE_DIR  = os.path.join(_SOFTWARE_DIR, "include")
_SRC_DIR      = os.path.join(_SOFTWARE_DIR, "src")

_CORE_SOURCES = (
    "litexnn_runtime.c",
    "litexnn_ops_cpu.c",
    "litexnn_loader.c",
)


def get_include_dir() -> str:
    """Return absolute path to the LiteXNN C header directory (`software/include`)."""
    return _INCLUDE_DIR


def get_src_dir() -> str:
    """Return absolute path to the LiteXNN C source directory (`software/src`)."""
    return _SRC_DIR


def get_host_sources() -> list[str]:
    """Return C source files for native host compilation with the software-emulated Tile HAL."""
    return [os.path.join(_SRC_DIR, name) for name in (*_CORE_SOURCES, "litexnn_hal_sw.c")]


def get_litex_sources() -> list[str]:
    """Return C source files for bare-metal LiteX VexRiscv compilation with CSR + Cache HAL."""
    return [os.path.join(_SRC_DIR, name) for name in (*_CORE_SOURCES, "litexnn_hal_litex.c")]


__all__ = [
    "get_include_dir",
    "get_src_dir",
    "get_host_sources",
    "get_litex_sources",
]
