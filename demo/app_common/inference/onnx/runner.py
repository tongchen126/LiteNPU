#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX Runtime vision demo backend (classification/detection/segmentation).

This module contains only the ONNX Runtime backend adapter: hardware/plugin
resolution, ONNX graph partitioning and session creation. All shared vision
pipeline behavior (CLI, preprocessing, decoding, overlays, headless/GUI
playback and reporting) lives in ``common.vision_app``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from ..common.hardware import resolve_hardware
from ..common.vision_app import (
    VISION_TASKS,
    OpenVisionModel,
    VisionBackend,
    build_vision_parser as _build_vision_parser,
    model_display_label,
    resolve_model_path,
    vision_main as _vision_main,
)
from .session import (
    OrtModel,
    add_session_arguments,
    partition_and_cache_onnx,
    resolve_plugin_path,
)


class OnnxVisionBackend(VisionBackend):
    """ONNX Runtime + ``liblitenpu_ort.so`` custom-op vision backend."""

    tag = "onnx"
    backend_name = "onnxruntime"
    backend_label = "ONNX Runtime"
    model_suffixes = (".onnx",)

    def add_cli_arguments(self, parser: argparse.ArgumentParser) -> None:
        add_session_arguments(parser, include_work_dir=False)

    def resolve_hardware(self, args: argparse.Namespace) -> tuple[Path, Any]:
        return resolve_hardware(args.csr_csv)

    def open_model(
        self,
        task: str,
        args: argparse.Namespace,
        work_dir: Path,
        input_video: Path,
        synthetic_mode: bool,
        hw_dir: Path,
        hw_config: Any,
        mode_label: str,
    ) -> OpenVisionModel:
        model_path = resolve_model_path(task, args, work_dir, synthetic_mode)
        plugin_path = resolve_plugin_path(args.plugin, hw_dir)
        print(
            f"[onnx-{task}] mode={mode_label} hardware={hw_dir} "
            f"features={hw_config.features} plugin={plugin_path} "
            f"model={model_path} video={input_video}",
            flush=True,
        )

        partitioned_path = partition_and_cache_onnx(
            model_path,
            hw_config,
            args.fallback_policy,
            args.device,
            work_dir,
        )
        ort_model = OrtModel(
            partitioned_path,
            plugin=plugin_path,
            hw_dir=hw_dir,
            device_uri=args.device,
            fallback_policy=args.fallback_policy,
        )
        device = ort_model.device_uri or args.device
        required_features = int(ort_model.partition_info.get("required_features", 0))
        print(
            f"[onnx-{task}] partitioned={partitioned_path} "
            f"custom_ops={ort_model.custom_ops} "
            f"required_features={required_features} device={device} "
            f"input_names={ort_model.input_names} output_names={ort_model.output_names}",
            flush=True,
        )
        if len(ort_model.input_names) != 1:
            ort_model.close()
            raise ValueError(
                "Vision demo expects a single-input ONNX model, got inputs "
                f"{ort_model.input_names}."
            )
        input_name = ort_model.input_names[0]

        def run(model_input: np.ndarray) -> np.ndarray:
            outputs = ort_model.run_feed({input_name: model_input})
            if not outputs:
                raise RuntimeError("ONNX Runtime returned no outputs.")
            return outputs[0]

        def run_async(model_input: np.ndarray):
            return ort_model.run_async(model_input)

        display_name = model_display_label(
            task, args, model_path, real_mode=(mode_label == "real")
        )
        return OpenVisionModel(
            tag=self.tag,
            backend=self.backend_name,
            backend_label=self.backend_label,
            device=device,
            model_path=model_path,
            display_name=display_name,
            run=run,
            close=ort_model.close,
            summary_fields=(("custom_ops", ort_model.custom_ops),),
            result_extras={"custom_ops": ort_model.custom_ops},
            run_async=run_async,
        )


_BACKEND = OnnxVisionBackend()


def build_vision_parser(task: str) -> argparse.ArgumentParser:
    """Build the ONNX Runtime vision CLI parser for ``task``."""
    return _build_vision_parser(_BACKEND, task)


def vision_main(task: str, argv: list[str] | None = None) -> int:
    """Run the ONNX Runtime vision demo for ``task`` and return an exit code."""
    return _vision_main(_BACKEND, task, argv)


__all__ = ["OnnxVisionBackend", "VISION_TASKS", "build_vision_parser", "vision_main"]
