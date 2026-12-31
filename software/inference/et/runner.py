#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ExecuTorch vision demo backend (ETLT delegate blob via ``LiteNPUBackend``).

This module contains only the ExecuTorch backend adapter: hardware resolution,
ETLT blob compilation/caching and ``EtModel`` execution. All shared vision
pipeline behavior (CLI, preprocessing, decoding, overlays, headless/GUI
playback and reporting) lives in ``common.vision_app``.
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
    EtModel,
)
from .models import delegate_blob_info, ensure_et_blob

_HardwareConfig = Any


def resolve_hardware(
    csr_csv: str | Path | None = None,
    driver_dir: str | Path | None = None,
) -> tuple[Path, Any]:
    """Resolve the hardware build dir (requiring ``liblitenpu.a``) and config."""
    hw_dir, hw_config = _resolve_shared_hardware(csr_csv, driver_dir=driver_dir)
    lib_path = hw_dir / "liblitenpu.a"
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"LiteNPU static driver library not found: {lib_path}. The ExecuTorch "
            "demo bridge links liblitenpu.a; build the static driver archive in the "
            "hardware build directory or pass --driver-dir <dir>."
        )
    return hw_dir, hw_config


def _prepare_vision_blob(
    task: str,
    args: argparse.Namespace,
    work_dir: Path,
    hw_config: _HardwareConfig,
    synthetic_mode: bool,
) -> tuple[Path, Path | None]:
    if args.model is not None:
        model_path = Path(args.model).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        suffix = model_path.suffix.lower()
        if suffix == ".etlt":
            delegate_blob_info(model_path)
            return model_path, None
        if suffix == ".onnx":
            blob_path = ensure_et_blob(
                model_path,
                hw_config,
                args.fallback_policy,
                work_dir,
                model_path.stem,
                force_rebuild=bool(args.rebuild_blob),
            )
            return Path(blob_path).resolve(), model_path
        raise ValueError(
            f"--model must be a .etlt delegate blob or .onnx model, got {model_path}."
        )
    source_model = resolve_model_path(task, args, work_dir, synthetic_mode)
    blob_name = task if synthetic_mode else f"real_{task}"
    blob_path = ensure_et_blob(
        source_model,
        hw_config,
        args.fallback_policy,
        work_dir,
        blob_name,
        force_rebuild=bool(args.rebuild_blob),
    )
    return Path(blob_path).resolve(), source_model


class EtVisionBackend(VisionBackend):
    """ExecuTorch ``LiteNPUBackend`` + ETLT delegate-blob vision backend."""

    tag = "et"
    backend_name = "executorch"
    backend_label = "ExecuTorch"
    model_suffixes = (".etlt", ".onnx")

    def add_cli_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--csr-csv",
            type=Path,
            default=None,
            help="LiteNPU hardware csr.csv file or build directory (default: auto-discover).",
        )
        parser.add_argument(
            "--driver-dir",
            type=Path,
            default=None,
            help=(
                "Hardware build directory containing liblitenpu.a and csr.csv "
                "(overrides --csr-csv auto-discovery)."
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
            "--rebuild-bridge",
            action="store_true",
            help="Force rebuilding liblitenpu_et_bridge.so against the selected liblitenpu.a.",
        )
        parser.add_argument(
            "--rebuild-blob",
            action="store_true",
            help="Force recompiling the ETLT delegate blob instead of using the cache.",
        )

    def resolve_hardware(self, args: argparse.Namespace) -> tuple[Path, Any]:
        return resolve_hardware(args.csr_csv, args.driver_dir)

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
        blob_path, onnx_path = _prepare_vision_blob(
            task, args, work_dir, hw_config, synthetic_mode
        )
        blob_info = delegate_blob_info(blob_path)
        spec = MODEL_SPECS[task] if synthetic_mode else REAL_MODEL_SPECS[task]
        input_shape = tuple(int(v) for v in spec["input_shape"])
        output_shape = tuple(int(v) for v in spec["output_shape"])
        model_path = onnx_path if onnx_path is not None else blob_path

        print(
            f"[et-{task}] mode={mode_label} hardware={hw_dir} "
            f"features={hw_config.features_expr} blob={blob_path} "
            f"bytes={blob_info['blob_bytes']} model={model_path} video={input_video} "
            f"input_shape={list(input_shape)} output_shape={list(output_shape)}",
            flush=True,
        )

        et_model = EtModel(
            blob_path,
            hw_dir=hw_dir,
            device_uri=args.device,
            fallback_policy=args.fallback_policy,
            input_shape=input_shape,
            output_shape=output_shape,
            input_dtype="float32",
            work_dir=work_dir,
            rebuild_bridge=bool(args.rebuild_bridge),
            async_workers=max(1, min(4, int(getattr(args, "async_depth", 2)))),
        )
        device = et_model.device_uri or args.device
        print(
            f"[et-{task}] backend=executorch delegated=1 bridge={et_model.bridge_path} "
            f"device={device} input_dtype={et_model.input_dtype} "
            f"model_io={et_model.input_model_dtype_name}->{et_model.output_model_dtype_name}",
            flush=True,
        )

        def run(model_input: np.ndarray) -> np.ndarray:
            return et_model.run(model_input)

        def run_async(model_input: np.ndarray):
            return et_model.run_async(model_input)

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
            close=et_model.close,
            summary_fields=(
                ("delegated", 1),
                ("blob", blob_path),
                ("bytes", blob_info["blob_bytes"]),
            ),
            result_extras={
                "delegated": 1,
                "blob": blob_path,
                "blob_bytes": blob_info["blob_bytes"],
            },
            run_async=run_async,
        )


_BACKEND = EtVisionBackend()


def build_vision_parser(task: str) -> argparse.ArgumentParser:
    """Build the ExecuTorch vision CLI parser for ``task``."""
    return _build_vision_parser(_BACKEND, task)


def vision_main(task: str, argv: list[str] | None = None) -> int:
    """Run the ExecuTorch vision demo for ``task`` and return an exit code."""
    return _vision_main(_BACKEND, task, argv)


__all__ = [
    "EtVisionBackend",
    "VISION_TASKS",
    "build_vision_parser",
    "resolve_hardware",
    "vision_main",
]
