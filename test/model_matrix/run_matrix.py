#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone CLI wrapper for the feature-compatibility matrix suite.

Usage::

    python3 test/model_matrix/run_matrix.py --tiers ir,emulator,mockplan
    python3 test/model_matrix/run_matrix.py --tiers ir,emulator,mockplan --models resnet18,vit_b16
    python3 test/model_matrix/run_matrix.py --throughput
"""

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test.model_matrix.verify import main


if __name__ == "__main__":
    raise SystemExit(main())
