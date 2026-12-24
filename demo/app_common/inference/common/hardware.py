#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared LiteNPU hardware-build resolution for the inference backends."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .paths import (
    ensure_litenpu_importable,
    ensure_required_artifacts,
    resolve_hw_dir,
)


def resolve_hardware(
    csr_csv: str | Path | None = None,
    *,
    driver_dir: str | Path | None = None,
    required_artifacts: Sequence[str] | None = None,
) -> tuple[Path, Any]:
    """Resolve the hardware build directory and load its ``HardwareConfig``.

    ``driver_dir`` (when given) names the build directory directly and takes
    precedence over ``csr_csv``. Both paths require a ``csr.csv`` inside the
    resolved build directory. When ``required_artifacts`` is provided, those
    files must exist in the resolved build directory (and auto-discovery only
    considers directories containing them).
    """
    ensure_litenpu_importable()
    if driver_dir is not None and str(driver_dir).strip():
        path = Path(driver_dir).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                f"--driver-dir does not point to a directory: {path}"
            )
        hw_dir = path
        ensure_required_artifacts(hw_dir, required_artifacts)
    else:
        hw_dir = resolve_hw_dir(csr_csv, required_artifacts=required_artifacts)

    csr_path = hw_dir / "csr.csv"
    if not csr_path.is_file():
        raise FileNotFoundError(
            f"Hardware csr.csv not found in hardware build directory: {csr_path}"
        )
    from litenpu.common import load_hw_config_from_dir

    return hw_dir, load_hw_config_from_dir(csr_path)


__all__ = ["resolve_hardware"]
