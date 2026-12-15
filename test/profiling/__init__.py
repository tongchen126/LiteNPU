#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU software-stack profiling toolkit.

The toolkit is intentionally self-contained under ``test/profiling/`` and uses only
fast analysis tiers: compile/IR structural profiling, host C99 SW-HAL runtime
statistics (``c_sw`` as a host software-tier harness), host-side adapter/driver
analysis, an optional host ``mock://`` driver session probe, and a host mock
current-bare-metal-main runner probe. No Python ``migen.sim`` sweeps and no FPGA
hardware/SDK are required. LXSL legacy scheduler/firmware is out of scope.

Public entry points:
  * :mod:`test.profiling.catalog` -- ONNX model manifest/filters and HW config presets.
  * :mod:`test.profiling.structural` -- compile + per-layer structural/runner-plan profile.
  * :mod:`test.profiling.c_sw` -- host C99 SW-HAL phase/layer profiler and optional emulator check.
  * :mod:`test.profiling.adapter_analysis` -- ORT/ET partitioner & driver/session analysis.
  * :mod:`test.profiling.baremetal_analysis` -- current bare-metal main path
    (``demo/baremetal/main.c`` + shared ``driver/common`` + ``backend_baremetal.c``)
    static audit, RV32 freestanding cross-compile audit, and scope-labeled blockers.
  * :mod:`test.profiling.baremetal_runner_probe` -- host ``mock://`` static-profile
    runner/batch probe for the shared driver/common current bare-metal main path.
  * :mod:`test.profiling.driver_probe` -- optional host ``mock://`` driver session boundary probe.
  * :mod:`test.profiling.findings` -- normalized finding schema constants/helpers
    (explicit software layers + stack/path_relevance taxonomy).
  * :mod:`test.profiling.report` -- JSON/Markdown rendering.
  * :mod:`test.profiling.profile_model` -- CLI (``python3 test/profiling/profile_model.py``).
"""

from __future__ import annotations

__all__ = [
    "SCHEMA_VERSION",
]

#: Normalized profile JSON schema version emitted by the toolkit.
SCHEMA_VERSION = "litenpu.profiling.v1"
