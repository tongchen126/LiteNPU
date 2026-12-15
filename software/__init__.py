#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU legacy bare-metal C runtime headers/sources (`software/include`, `software/src`).

The pure bare-metal `software/src` reference stack (legacy LXSL scheduler/dispatch/runtime
sources) is DEPRECATED and remains only for transitional verification until it is migrated in
Phase 4. The legacy scheduler firmware builder now lives in the deprecated
`litenpu.deploy.legacy_lxsl` module (`firmware/legacy_lxsl/firmware/`), not in this package.
`software/pcie_boot_rom` is a production boot ROM and is not part of the legacy stack.
"""

import os

_SOFTWARE_DIR = os.path.dirname(os.path.abspath(__file__))
_INCLUDE_DIR  = os.path.join(_SOFTWARE_DIR, "include")
_SRC_DIR      = os.path.join(_SOFTWARE_DIR, "src")

# Deprecated legacy `software/src` source list retained until the Phase 4 migration.
_CORE_SOURCES = (
    "litenpu_runtime.c",
    "litenpu_ops_cpu.c",
    "litenpu_loader.c",
    "litenpu_scheduler.c",
    "litenpu_hw_dispatch.c",
)


def get_include_dir() -> str:
    """Return path to the LiteNPU C header directory (`software/include`)."""
    return _INCLUDE_DIR


def get_src_dir() -> str:
    """Return path to the deprecated legacy LiteNPU C source directory (`software/src`)."""
    return _SRC_DIR


def get_host_sources() -> list[str]:
    """Return deprecated legacy C sources for native host compilation with the software-emulated Tile HAL."""
    return [os.path.join(_SRC_DIR, name) for name in (*_CORE_SOURCES, "litenpu_hal_sw.c")]


def get_litex_sources() -> list[str]:
    """Return deprecated legacy C sources for bare-metal LiteX VexRiscv compilation with CSR + Cache HAL."""
    return [os.path.join(_SRC_DIR, name) for name in (*_CORE_SOURCES, "litenpu_hal_litex.c")]


__all__ = [
    "get_include_dir",
    "get_src_dir",
    "get_host_sources",
    "get_litex_sources",
]
