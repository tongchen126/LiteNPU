#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU unified freestanding C99 driver headers and source path helpers (v4 Step 2)."""

import os

_DRIVER_DIR           = os.path.dirname(os.path.abspath(__file__))
_INCLUDE_DIR          = os.path.join(_DRIVER_DIR, "include")
_INTERNAL_INCLUDE_DIR = os.path.join(_INCLUDE_DIR, "internal")
_COMMON_DIR           = os.path.join(_DRIVER_DIR, "common")
_BACKENDS_DIR         = os.path.join(_DRIVER_DIR, "backends")


def get_driver_dir() -> str:
    """Return absolute path to the `driver/` directory."""
    return _DRIVER_DIR


def get_driver_include_dir() -> str:
    """Return absolute path to the public `driver/include` header directory (`litenpu.h`)."""
    return _INCLUDE_DIR


def get_driver_internal_include_dir() -> str:
    """Return absolute path to internal low-level headers (`driver/include/internal`)."""
    return _INTERNAL_INCLUDE_DIR


def get_driver_common_dir() -> str:
    """Return absolute path to the platform-neutral `driver/common` C99 source directory."""
    return _COMMON_DIR


def get_driver_backends_dir() -> str:
    """Return absolute path to the backend implementations directory (`driver/backends`)."""
    return _BACKENDS_DIR


__all__ = [
    "get_driver_dir",
    "get_driver_include_dir",
    "get_driver_internal_include_dir",
    "get_driver_common_dir",
    "get_driver_backends_dir",
]
