#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Static structural, driver/adapter and bare-metal profiling helpers.

The package stays self-contained under ``test/profiling/`` and uses only fast
host-side analysis: model catalog/config resolution, compile-level structural
profiling, static adapter/session boundary analysis, current bare-metal main
static/RV32 audits, and an optional host ``mock://`` runner probe. No RTL
simulation or FPGA/proprietary SDK is required.

Public modules:
  * :mod:`test.profiling.catalog` -- ONNX model manifest filters and HW config presets.
  * :mod:`test.profiling.structural` -- compile + per-layer structural/runner-plan profile.
  * :mod:`test.profiling.adapter_analysis` -- ORT/ET partitioner, boundary IO and static
    driver/session analysis for production adapter/driver sources.
  * :mod:`test.profiling.baremetal_analysis` -- current bare-metal main path
    (``deploy/baremetal/main.c`` + shared ``driver/common`` + ``backend_baremetal.c``)
    static audit, RV32 freestanding compile audit, and blocker classification.
  * :mod:`test.profiling.baremetal_runner_probe` -- host ``mock://`` static-profile
    runner/batch probe for the shared driver/common current bare-metal main path.
"""

from __future__ import annotations
