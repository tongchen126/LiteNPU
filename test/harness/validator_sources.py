#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared helper enumerating the canonical five plan-validator C owner modules."""

from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_VALIDATOR_STEM = "litenpu_plan_validator"
_VALIDATOR_SUFFIXES = ("", "_plan", "_reloc", "_payload", "_hardening")


def _validator_sources(repo_root: Path | None = None) -> tuple[Path, ...]:
    """Return the five canonical `driver/common/litenpu_plan_validator*.c` sources.

    Every direct single-TU validator harness compiles/links all five owner modules
    through this helper; missing files fail loudly instead of falling back to a
    partial source list.
    """
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    common_dir = root / "driver" / "common"
    sources = tuple(
        common_dir / ("%s%s.c" % (_VALIDATOR_STEM, suffix))
        for suffix in _VALIDATOR_SUFFIXES
    )
    missing = [
        "driver/common/" + source.name
        for source in sources
        if not source.is_file()
    ]
    if missing:
        raise AssertionError(
            "missing canonical validator source(s): " + ", ".join(missing)
        )
    return sources
