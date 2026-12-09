#!/usr/bin/env python3

#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Backward-compatible thin wrapper for `targets/xc7k70t_litexnn_baremetal.py`.
#

import importlib.util
import os
import sys

_TARGETS_DIR    = os.path.abspath(os.path.dirname(__file__))
_LITEXNN_ROOT   = os.path.abspath(os.path.join(_TARGETS_DIR, ".."))
_LITEX_TEST_DIR = os.path.abspath(os.path.join(_LITEXNN_ROOT, ".."))
if _LITEX_TEST_DIR not in sys.path:
    sys.path.insert(0, _LITEX_TEST_DIR)
if importlib.util.find_spec("litexnn") is None:
    _spec = importlib.util.spec_from_file_location(
        "litexnn", os.path.join(_LITEXNN_ROOT, "__init__.py"), submodule_search_locations=[_LITEXNN_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litexnn"] = _mod
    _spec.loader.exec_module(_mod)

from litexnn.targets.xc7k70t_litexnn_baremetal import LiteXNNSoC, _CRG, main

__all__ = ["_CRG", "LiteXNNSoC", "main"]


if __name__ == "__main__":
    main()
