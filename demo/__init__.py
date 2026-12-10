#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU multi-platform demo runners and shared `litenpu_demo_suite` sources."""

import os

_DEMO_DIR = os.path.dirname(os.path.abspath(__file__))


def get_demo_dir() -> str:
    """Return absolute path to the `demo/` directory."""
    return _DEMO_DIR


__all__ = [
    "get_demo_dir",
]
