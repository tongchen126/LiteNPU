#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Backward-compatible thin wrapper for `targets/xc7k70t_litenpu_baremetal.py`.
#

import importlib.util
import os
import sys

_TARGETS_DIR    = os.path.abspath(os.path.dirname(__file__))
_LITENPU_ROOT   = os.path.abspath(os.path.join(_TARGETS_DIR, ".."))
_LITEX_TEST_DIR = os.path.abspath(os.path.join(_LITENPU_ROOT, ".."))
if _LITEX_TEST_DIR not in sys.path:
    sys.path.insert(0, _LITEX_TEST_DIR)
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.targets.xc7k70t_litenpu_baremetal import LiteNPUSoC, _CRG, main

__all__ = ["_CRG", "LiteNPUSoC", "main"]


if __name__ == "__main__":
    main()
