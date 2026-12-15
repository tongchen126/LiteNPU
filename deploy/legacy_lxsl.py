#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LEGACY / DEPRECATED: transitional LXSL scheduler firmware build helpers.

This module isolates the legacy bare-metal `LXSL` scheduler firmware builder
(`firmware/legacy_lxsl/firmware/`) out of the production `litenpu.software`
package. It remains only as an explicit transitional compatibility path for
existing verification and hardware bring-up flows; it will be removed once the
unified `driver/common` scheduler/firmware path replaces it.
"""

import os
import subprocess
from pathlib import Path

from litenpu.common import SchedDebugLevel, get_tool_env
from litenpu.software import get_include_dir, get_src_dir

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FIRMWARE_DIR = _REPO_ROOT / "firmware" / "legacy_lxsl" / "firmware"


def get_firmware_dir() -> str:
    """Return path to the legacy/deprecated LXSL scheduler firmware directory (`firmware/legacy_lxsl/firmware`)."""
    return str(_FIRMWARE_DIR)


def _resolve_soc_build_dir(soc_build_dir: str | os.PathLike) -> Path:
    """Resolve either a raw LiteX SoC build directory or a `deploy/build_hw.py` output directory."""
    soc_dir = Path(soc_build_dir).resolve()
    vars_rel = Path("software") / "include" / "generated" / "variables.mak"
    if not (soc_dir / vars_rel).is_file() and (soc_dir / "soc" / vars_rel).is_file():
        return (soc_dir / "soc").resolve()
    return soc_dir


def build_scheduler_firmware(
    soc_build_dir: str | os.PathLike,
    output_dir: str | os.PathLike,
    sched_debug: SchedDebugLevel | int | str = SchedDebugLevel.INFO,
    extra_cflags: str = "",
) -> dict:
    """Build legacy `litenpu_scheduler_fw.bin` out-of-tree into `output_dir` from `firmware/legacy_lxsl/firmware/`."""
    dbg_level = SchedDebugLevel.parse(sched_debug)
    soc_dir   = _resolve_soc_build_dir(soc_build_dir)
    out_dir   = Path(output_dir).resolve()
    fw_dir    = Path(get_firmware_dir()).resolve()
    inc_dir   = get_include_dir()
    src_dir   = get_src_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = get_tool_env()

    cmd = [
        "make",
        "-C", str(fw_dir),
        f"BUILD_DIR={soc_dir}",
        f"OUT_DIR={out_dir}",
        f"LITENPU_INC={inc_dir}",
        f"LITENPU_SRC={src_dir}",
        f"SCHED_DEBUG={dbg_level.c_macro_name}",
    ]
    if extra_cflags:
        cmd.append(f"EXTRA_CFLAGS={extra_cflags}")

    subprocess.run([*cmd, "clean", "all"], env=env, check=True)

    allowed_repo_files = {"Makefile", "linker.ld", "main.c"}
    stray = sorted(p.name for p in fw_dir.iterdir() if p.name not in allowed_repo_files)
    if stray:
        raise RuntimeError(f"Unexpected build artifacts in {fw_dir}: {stray}")

    elf_p = out_dir / "litenpu_scheduler_fw.elf"
    bin_p = out_dir / "litenpu_scheduler_fw.bin"
    return {
        "firmware_dir":      str(out_dir),
        "elf_path":          str(elf_p),
        "bin_path":          str(bin_p),
        "bin_bytes":         bin_p.stat().st_size,
        "sched_debug":       int(dbg_level),
        "sched_debug_macro": dbg_level.c_macro_name,
    }


__all__ = [
    "get_firmware_dir",
    "build_scheduler_firmware",
]
