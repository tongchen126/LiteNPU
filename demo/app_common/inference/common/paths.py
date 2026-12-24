#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Repository paths and LiteNPU hardware-build discovery helpers.

This module intentionally uses only the Python standard library so demo
frontends can import it before ``litenpu`` or ``numpy`` is available.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib.util
import os
from pathlib import Path
import sys

# This file lives at ``demo/app_common/inference/common/paths.py``.
REPO_ROOT: Path = Path(__file__).resolve().parents[4]

_ENV_HW_DIR = "LITENPU_DEMO_HW_DIR"
_ENV_BUILD_DIR = "LITENPU_BUILD_DIR"
_PREFERRED_HW_BUILD = "demo_pcie_xcku5p_16_2_VIT_200M"
_HW_FRONTEND_ARTIFACTS = ("liblitenpu_ort.so", "liblitenpu.a")


def ensure_litenpu_importable() -> None:
    """Make the in-repository ``litenpu`` package importable from any cwd.

    Mirrors the bootstrap used by ``demo/pcie_linux/run_onnx.py`` and
    ``adapters/onnxruntime/run_ort_litenpu.py``: both the repository root and
    its parent directory are added to ``sys.path`` so both the flat ``litenpu``
    package and the sibling ``boards`` package resolve, and if no installed
    package is found the package is loaded directly from ``REPO_ROOT/__init__.py``.
    """
    root = str(REPO_ROOT)
    parent = str(REPO_ROOT.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    if "litenpu" in sys.modules:
        return

    try:
        spec_found = importlib.util.find_spec("litenpu")
    except (ImportError, ValueError):
        spec_found = None
    if spec_found is not None:
        return

    init_py = REPO_ROOT / "__init__.py"
    if not init_py.is_file():
        raise ImportError(f"Cannot locate LiteNPU package entry point: {init_py}")

    spec = importlib.util.spec_from_file_location(
        "litenpu",
        str(init_py),
        submodule_search_locations=[root],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create import spec for LiteNPU from {init_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["litenpu"] = module
    spec.loader.exec_module(module)


def _as_hw_dir(candidate: Path) -> Path | None:
    """Return the hardware build directory for a CSV file or build directory."""
    try:
        if candidate.is_file() and candidate.name.lower().endswith(".csv"):
            return candidate.parent
        if candidate.is_dir() and (candidate / "csr.csv").is_file():
            return candidate
    except OSError:
        return None
    return None


def _resolve_candidate_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _normalize_required_artifacts(
    required_artifacts: Sequence[str] | None,
) -> tuple[str, ...] | None:
    if required_artifacts is None:
        return None
    names = tuple(str(name).strip() for name in required_artifacts)
    if any(not name for name in names):
        raise ValueError("required_artifacts entries must be non-empty file names.")
    return names


def _missing_artifacts(hw_dir: Path, artifacts: tuple[str, ...]) -> list[str]:
    return [name for name in artifacts if not (hw_dir / name).is_file()]


def ensure_required_artifacts(
    hw_dir: Path, required_artifacts: Sequence[str] | None
) -> None:
    """Raise ``FileNotFoundError`` when explicit required artifacts are missing."""
    artifacts = _normalize_required_artifacts(required_artifacts)
    if artifacts is None:
        return
    missing = _missing_artifacts(hw_dir, artifacts)
    if missing:
        raise FileNotFoundError(
            f"Required LiteNPU hardware artifact(s) missing from {hw_dir}: "
            f"{', '.join(missing)}."
        )


def resolve_hw_dir(
    csr_csv: str | Path | None = None,
    *,
    required_artifacts: Sequence[str] | None = None,
) -> Path:
    """Resolve the LiteNPU hardware build directory (containing ``csr.csv``).

    Resolution order:

    1. Explicit ``csr_csv``: either a ``.csv`` file (returns its parent) or a
       directory containing ``csr.csv``.
    2. ``LITENPU_DEMO_HW_DIR`` environment variable (relative paths are
       resolved against :data:`REPO_ROOT`).
    3. ``build/demo_pcie_xcku5p_16_2_VIT_200M`` under :data:`REPO_ROOT`, if it
       contains ``csr.csv``.
    4. Newest ``build/*/csr.csv`` directory that also contains an ONNX Runtime
       plugin (``liblitenpu_ort.so``) or an ExecuTorch adapter static driver
       archive (``liblitenpu.a``) (tie-broken by path).

    When ``required_artifacts`` is given, the resolved directory must contain
    those files (and auto-discovery only considers directories containing all
    of them); ``None`` preserves the existing ONNX Runtime/ExecuTorch default
    discovery behavior.

    Raises:
        FileNotFoundError: if no valid hardware build directory can be found.
    """
    artifacts = _normalize_required_artifacts(required_artifacts)
    if csr_csv is not None:
        candidate = _resolve_candidate_path(csr_csv)
        hw_dir = _as_hw_dir(candidate)
        if hw_dir is None:
            raise FileNotFoundError(
                f"Invalid LiteNPU hardware path {csr_csv!r}: expected a .csv file or "
                "a build directory containing csr.csv."
            )
        resolved = hw_dir.resolve()
        ensure_required_artifacts(resolved, artifacts)
        return resolved

    env_value = os.environ.get(_ENV_HW_DIR, "").strip()
    if env_value:
        candidate = Path(env_value).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        candidate = candidate.resolve()
        hw_dir = _as_hw_dir(candidate)
        if hw_dir is None:
            raise FileNotFoundError(
                f"{_ENV_HW_DIR}={env_value!r} does not point to a LiteNPU hardware "
                "build directory: expected a .csv file or a directory containing csr.csv."
            )
        resolved = hw_dir.resolve()
        ensure_required_artifacts(resolved, artifacts)
        return resolved

    build_root = REPO_ROOT / "build"
    preferred = build_root / _PREFERRED_HW_BUILD
    if (preferred / "csr.csv").is_file() and (
        artifacts is None or not _missing_artifacts(preferred, artifacts)
    ):
        return preferred.resolve()

    candidates: list[tuple[float, str, Path]] = []
    if build_root.is_dir():
        try:
            csr_paths = list(build_root.glob("*/csr.csv"))
        except OSError:
            csr_paths = []
        for csr_path in csr_paths:
            if not csr_path.is_file():
                continue
            hw_dir = csr_path.parent
            if artifacts is None:
                libs = [
                    hw_dir / name
                    for name in _HW_FRONTEND_ARTIFACTS
                    if (hw_dir / name).is_file()
                ]
                if not libs:
                    continue
            elif _missing_artifacts(hw_dir, artifacts):
                continue
            try:
                csr_mtime = csr_path.stat().st_mtime
            except OSError:
                continue
            candidates.append((csr_mtime, str(hw_dir), hw_dir))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[-1][2].resolve()

    if artifacts is None:
        requirement = (
            "liblitenpu_ort.so (ONNX Runtime) or liblitenpu.a (ExecuTorch adapter)"
        )
    elif artifacts:
        requirement = ", ".join(artifacts)
    else:
        requirement = "(no required artifact)"
    raise FileNotFoundError(
        "LiteNPU hardware build directory not found. Pass csr_csv (a csr.csv file or "
        f"directory containing csr.csv), set {_ENV_HW_DIR}, or build a target SoC so "
        f"build/* contains csr.csv plus {requirement} "
        f"(preferred: build/{_PREFERRED_HW_BUILD}/csr.csv)."
    )


def default_work_dir() -> Path:
    """Return (and create) the default inference-demo scratch directory.

    Uses ``$LITENPU_BUILD_DIR/inference_demo`` when ``LITENPU_BUILD_DIR`` is
    set (resolved relative to :data:`REPO_ROOT` when not absolute), otherwise
    ``REPO_ROOT/build/inference_demo``.
    """
    raw = os.environ.get(_ENV_BUILD_DIR, "").strip()
    if raw:
        base = Path(raw).expanduser()
        if not base.is_absolute():
            base = REPO_ROOT / base
    else:
        base = REPO_ROOT / "build"
    work_dir = (base / "inference_demo").resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


__all__ = [
    "REPO_ROOT",
    "default_work_dir",
    "ensure_litenpu_importable",
    "ensure_required_artifacts",
    "resolve_hw_dir",
]
