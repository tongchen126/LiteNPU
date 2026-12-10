#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN bare-metal C runtime headers, scheduler, and firmware build helpers (Units U6/U8)."""

import os
import subprocess
from pathlib import Path

from litexnn.common import SchedDebugLevel

_SOFTWARE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT    = os.path.dirname(_SOFTWARE_DIR)
_INCLUDE_DIR  = os.path.join(_SOFTWARE_DIR, "include")
_SRC_DIR      = os.path.join(_SOFTWARE_DIR, "src")
_FIRMWARE_DIR = os.path.join(_REPO_ROOT, "test", "baremetal_lxsl", "firmware")

_CORE_SOURCES = (
    "litexnn_runtime.c",
    "litexnn_ops_cpu.c",
    "litexnn_loader.c",
    "litexnn_scheduler.c",
    "litexnn_hw_dispatch.c",
)


def get_include_dir() -> str:
    """Return absolute path to the LiteXNN C header directory (`software/include`)."""
    return _INCLUDE_DIR


def get_src_dir() -> str:
    """Return absolute path to the LiteXNN C source directory (`software/src`)."""
    return _SRC_DIR


def get_firmware_dir() -> str:
    """Return absolute path to the standalone LXSL scheduler firmware directory (`test/baremetal_lxsl/firmware`)."""
    return _FIRMWARE_DIR


def get_host_sources() -> list[str]:
    """Return C source files for native host compilation with the software-emulated Tile HAL."""
    return [os.path.join(_SRC_DIR, name) for name in (*_CORE_SOURCES, "litexnn_hal_sw.c")]


def get_litex_sources() -> list[str]:
    """Return C source files for bare-metal LiteX VexRiscv compilation with CSR + Cache HAL."""
    return [os.path.join(_SRC_DIR, name) for name in (*_CORE_SOURCES, "litexnn_hal_litex.c")]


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
    """Build `litexnn_scheduler_fw.bin` out-of-tree into `output_dir` from `test/baremetal_lxsl/firmware/`."""
    dbg_level = SchedDebugLevel.parse(sched_debug)
    soc_dir   = _resolve_soc_build_dir(soc_build_dir)
    out_dir   = Path(output_dir).resolve()
    fw_dir    = Path(_FIRMWARE_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = f"/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"

    cmd = [
        "make",
        "-C", str(fw_dir),
        f"BUILD_DIR={soc_dir}",
        f"OUT_DIR={out_dir}",
        f"LITEXNN_INC={_INCLUDE_DIR}",
        f"LITEXNN_SRC={_SRC_DIR}",
        f"SCHED_DEBUG={dbg_level.c_macro_name}",
    ]
    if extra_cflags:
        cmd.append(f"EXTRA_CFLAGS={extra_cflags}")

    subprocess.run([*cmd, "clean", "all"], env=env, check=True)

    allowed_repo_files = {"Makefile", "linker.ld", "main.c"}
    stray = sorted(p.name for p in fw_dir.iterdir() if p.name not in allowed_repo_files)
    if stray:
        raise RuntimeError(f"Unexpected build artifacts in {fw_dir}: {stray}")

    elf_p = out_dir / "litexnn_scheduler_fw.elf"
    bin_p = out_dir / "litexnn_scheduler_fw.bin"
    return {
        "firmware_dir":      str(out_dir),
        "elf_path":          str(elf_p),
        "bin_path":          str(bin_p),
        "bin_bytes":         bin_p.stat().st_size,
        "sched_debug":       int(dbg_level),
        "sched_debug_macro": dbg_level.c_macro_name,
    }


__all__ = [
    "get_include_dir",
    "get_src_dir",
    "get_firmware_dir",
    "get_host_sources",
    "get_litex_sources",
    "build_scheduler_firmware",
]
