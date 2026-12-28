#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Direct ``liblitenpu.so`` C API vision demo backend.

This module contains only the direct-library backend adapter: hardware and
shared-library resolution, v6 package compilation/caching, and
``LibLitenpuModel`` execution. All shared vision pipeline behavior (CLI,
preprocessing, decoding, overlays, headless/GUI playback and reporting) lives
in ``common.vision_app``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from ..common.hardware import resolve_hardware as _resolve_shared_hardware
from ..common.vision_app import (
    VISION_TASKS,
    OpenVisionModel,
    VisionBackend,
    build_vision_parser as _build_vision_parser,
    model_display_label,
    resolve_model_path,
    vision_main as _vision_main,
)
from ..common.vision_models import MODEL_SPECS
from ..common.real_models import REAL_MODEL_SPECS
from .backend import (
    DEFAULT_DEVICE_URI,
    DEFAULT_FALLBACK_POLICY,
    FALLBACK_POLICIES,
    LibLitenpuModel,
    resolve_library_path,
)
from .models import ensure_lib_package, package_info

_HardwareConfig = Any


def resolve_hardware(
    csr_csv: str | Path | None = None,
    library: str | Path | None = None,
) -> tuple[Path, Any]:
    """Resolve the hardware build dir and config for the direct library backend.

    Requires ``liblitenpu.so`` in the resolved hardware build directory unless
    an explicit ``library`` path is supplied.
    """
    has_library = library is not None and str(library).strip()
    required_artifacts: tuple[str, ...] = () if has_library else ("liblitenpu.so",)
    hw_dir, hw_config = _resolve_shared_hardware(
        csr_csv, required_artifacts=required_artifacts
    )
    if has_library:
        resolve_library_path(library, hw_dir)
    return hw_dir, hw_config


def _prepare_vision_package(
    task: str,
    args: argparse.Namespace,
    work_dir: Path,
    hw_config: _HardwareConfig,
    synthetic_mode: bool,
) -> tuple[Path, Path]:
    if args.model is not None:
        model_path = Path(args.model).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if model_path.suffix.lower() != ".onnx":
            raise ValueError(
                f"--model must be a .onnx model for the library backend, got {model_path}."
            )
        package_path = ensure_lib_package(
            model_path,
            hw_config,
            args.fallback_policy,
            work_dir,
            model_path.stem,
            force_rebuild=bool(args.rebuild_package),
        )
        return Path(package_path).resolve(), model_path
    source_model = resolve_model_path(task, args, work_dir, synthetic_mode)
    package_name = task if synthetic_mode else f"real_{task}"
    package_path = ensure_lib_package(
        source_model,
        hw_config,
        args.fallback_policy,
        work_dir,
        package_name,
        force_rebuild=bool(args.rebuild_package),
    )
    return Path(package_path).resolve(), source_model


class LibraryVisionBackend(VisionBackend):
    """Direct ``liblitenpu.so`` public C API vision backend via Python ctypes."""

    tag = "lib"
    backend_name = "liblitenpu"
    backend_label = "liblitenpu"
    model_suffixes = (".onnx",)

    def add_cli_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--csr-csv",
            type=Path,
            default=None,
            help="LiteNPU hardware csr.csv file or build directory (default: auto-discover).",
        )
        parser.add_argument(
            "--library",
            type=Path,
            default=None,
            help=(
                "Path to a built liblitenpu.so (default: <hw_dir>/liblitenpu.so; "
                "when omitted the hardware build directory must contain it)."
            ),
        )
        parser.add_argument(
            "--device",
            default=DEFAULT_DEVICE_URI,
            help=f"LiteNPU device URI (default: {DEFAULT_DEVICE_URI}).",
        )
        parser.add_argument(
            "--fallback-policy",
            choices=FALLBACK_POLICIES,
            default=DEFAULT_FALLBACK_POLICY,
            help=f"CPU fallback policy (default: {DEFAULT_FALLBACK_POLICY}).",
        )
        parser.add_argument(
            "--rebuild-package",
            action="store_true",
            help="Force recompiling the v6 .pkg.bin cache instead of using the cached package.",
        )

    def resolve_hardware(self, args: argparse.Namespace) -> tuple[Path, Any]:
        return resolve_hardware(args.csr_csv, getattr(args, "library", None))

    def open_model(
        self,
        task: str,
        args: argparse.Namespace,
        work_dir: Path,
        input_video: Path,
        synthetic_mode: bool,
        hw_dir: Path,
        hw_config: _HardwareConfig,
        mode_label: str,
    ) -> OpenVisionModel:
        real_mode = not synthetic_mode
        package_path, model_path = _prepare_vision_package(
            task, args, work_dir, hw_config, synthetic_mode
        )
        pkg_info = package_info(package_path)
        spec = MODEL_SPECS[task] if synthetic_mode else REAL_MODEL_SPECS[task]
        input_shape = tuple(int(v) for v in spec["input_shape"])
        output_shape = tuple(int(v) for v in spec["output_shape"])
        library_path = resolve_library_path(
            getattr(args, "library", None), hw_dir
        )

        print(
            f"[lib-{task}] mode={mode_label} hardware={hw_dir} "
            f"features={hw_config.features_expr} package={package_path} "
            f"bytes={pkg_info['package_bytes']} model={model_path} video={input_video} "
            f"input_shape={list(input_shape)} output_shape={list(output_shape)}",
            flush=True,
        )

        lib_model = LibLitenpuModel(
            package_path,
            library_path=library_path,
            hw_dir=hw_dir,
            device_uri=args.device,
            fallback_policy=args.fallback_policy,
            input_shape=input_shape,
            output_shape=output_shape,
            max_async_contexts=max(2, min(4, int(getattr(args, "async_depth", 2)))),
        )
        device = lib_model.device_uri or args.device
        layers_part = (
            f" layers={lib_model.model_info['num_layers']}"
            if lib_model.model_info is not None
            else ""
        )
        print(
            f"[lib-{task}] backend=liblitenpu device={device} "
            f"library={lib_model.library_path} "
            f"fallback_policy={lib_model.fallback_policy} input_dtype=float32 "
            f"model_io={lib_model.input_model_dtype_name}->"
            f"{lib_model.output_model_dtype_name}{layers_part}",
            flush=True,
        )

        def run(model_input: np.ndarray) -> np.ndarray:
            return lib_model.run(model_input)

        def run_async(model_input: np.ndarray):
            return lib_model.run_async(model_input)

        display_name = model_display_label(
            task, args, model_path, real_mode=real_mode
        )
        return OpenVisionModel(
            tag=self.tag,
            backend=self.backend_name,
            backend_label=self.backend_label,
            device=device,
            model_path=model_path,
            display_name=display_name,
            run=run,
            close=lib_model.close,
            summary_fields=(
                ("package", package_path),
                ("bytes", pkg_info["package_bytes"]),
                (
                    "model_io",
                    f"{lib_model.input_model_dtype_name}->"
                    f"{lib_model.output_model_dtype_name}",
                ),
            ),
            result_extras={
                "package": package_path,
                "package_bytes": pkg_info["package_bytes"],
            },
            run_async=run_async,
        )


_BACKEND = LibraryVisionBackend()


def build_vision_parser(task: str) -> argparse.ArgumentParser:
    """Build the direct liblitenpu vision CLI parser for ``task``."""
    return _build_vision_parser(_BACKEND, task)


def vision_main(task: str, argv: list[str] | None = None) -> int:
    """Run the direct liblitenpu vision demo for ``task`` and return an exit code."""
    return _vision_main(_BACKEND, task, argv)


__all__ = [
    "LibraryVisionBackend",
    "VISION_TASKS",
    "build_vision_parser",
    "resolve_hardware",
    "vision_main",
]
