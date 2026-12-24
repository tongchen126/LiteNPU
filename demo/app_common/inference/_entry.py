#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Direct-script bootstrap helper for the inference demos.

Entry scripts execute from subdirectories (``onnx/``, ``et/``, ``library/``)
or the inference root. This helper makes the in-repository ``litenpu`` package
importable, removes the inference root (which contains a local ``onnx/``
subpackage that must not shadow upstream ONNX) from ``sys.path``, and
dispatches vision demo entry points to their backend runner.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_INFERENCE_DIR = Path(__file__).resolve().parent


def bootstrap_litenpu() -> None:
    """Ensure ``litenpu.demo.app_common.inference`` imports without shadowing ONNX."""
    inference_dir = _INFERENCE_DIR.resolve()
    cleaned: list[str] = []
    for entry in sys.path:
        try:
            resolved = Path(entry or ".").resolve()
        except OSError:
            cleaned.append(entry)
            continue
        if resolved == inference_dir:
            continue
        cleaned.append(entry)
    sys.path[:] = cleaned

    repo_root = inference_dir.parents[2]
    for path_str in (str(repo_root.parent), str(repo_root)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    paths_py = inference_dir / "common" / "paths.py"
    spec = importlib.util.spec_from_file_location("_litenpu_inference_paths", str(paths_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load LiteNPU demo paths helper: {paths_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensure_litenpu_importable()


def run_vision(backend: str, task: str, argv: list[str] | None = None) -> int:
    """Bootstrap and dispatch a vision demo to its backend runner."""
    bootstrap_litenpu()
    if backend == "onnx":
        from litenpu.demo.app_common.inference.onnx.runner import vision_main
    elif backend == "et":
        from litenpu.demo.app_common.inference.et.runner import vision_main
    elif backend == "library":
        from litenpu.demo.app_common.inference.library.runner import vision_main
    else:
        raise ValueError(
            f"Unknown inference backend {backend!r}; expected 'onnx', 'et', or 'library'."
        )
    return vision_main(task, argv)


__all__ = ["bootstrap_litenpu", "run_vision"]
