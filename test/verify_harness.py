#!/usr/bin/env python3

#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone CLI wrapper for `python3 test/verify_harness.py` (forwards to `test.harness.cli`)."""

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test.harness.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
