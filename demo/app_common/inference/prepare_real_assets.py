#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Prepare and cache real videos and quantized pretrained models for the demos.

Usage:
    python3 demo/app_common/inference/prepare_real_assets.py
    python3 demo/app_common/inference/prepare_real_assets.py --task detection
    python3 demo/app_common/inference/prepare_real_assets.py --videos-only
    python3 demo/app_common/inference/prepare_real_assets.py --models-only --force-models

All generated artifacts stay under ``<work_dir>/real_assets`` (default
``build/inference_demo/real_assets``):

* ``videos/<task>.avi`` + ``.json`` metadata (uncompressed real AVI clips)
* ``models/<task>_int8_qdq.onnx`` + ``.json`` metadata (INT8 QDQ real models)
* ``labels/*.json`` (ImageNet / VOC / Cityscapes label tables)
* ``raw_videos/`` and ``raw_models/`` (downloaded source assets)

Video conversion requires an optional decoder (``pip install
opencv-python-headless``); model preparation uses ONNX + ONNX Runtime from the
normal LiteNPU Python environment. Once cached, demo execution is offline and
only needs NumPy + the pure-Python AVI reader.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def _load_entry():
    path = Path(__file__).resolve().parent / "_entry.py"
    spec = importlib.util.spec_from_file_location("_litenpu_inference_entry", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load inference entry helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ENTRY = _load_entry()


def _load_asset_modules():
    _ENTRY.bootstrap_litenpu()
    from litenpu.demo.app_common.inference.common import real_assets, real_models

    return real_assets, real_models


def _human_size(num_bytes: int) -> str:
    n = float(max(0, int(num_bytes)))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024.0 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{int(num_bytes)} B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare/download real videos (uncompressed AVI) and real pretrained "
            "INT8-QDQ ONNX models under build/inference_demo/real_assets."
        )
    )
    parser.add_argument(
        "--task",
        action="append",
        choices=["classification", "detection", "segmentation"],
        default=None,
        help="Task to prepare (repeatable; default: all three tasks).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override real_assets root directory (default: <work_dir>/real_assets).",
    )
    parser.add_argument(
        "--videos-only",
        action="store_true",
        help="Only prepare real video AVI clips (store labels, skip models).",
    )
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="Only prepare/cache quantized models (assumes videos can be ensured).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw videos and re-convert cached AVI clips.",
    )
    parser.add_argument(
        "--force-models",
        action="store_true",
        help="Rebuild quantized models even when valid cached artifacts exist.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.videos_only and args.models_only:
        raise SystemExit("--videos-only and --models-only cannot be combined.")
    real_assets, real_models = _load_asset_modules()
    tasks = tuple(args.task) if args.task else real_models.REAL_TASKS
    cache_dir = args.cache_dir

    prepared_videos: dict[str, dict] = {}
    prepared_models: dict[str, dict] = {}

    if not args.models_only:
        for task in tasks:
            print(f"[real-assets] preparing video '{task}' ...", flush=True)
            path = real_assets.ensure_real_video(
                task, cache_dir, force_download=bool(args.force_download)
            )
            meta = real_assets.real_video_metadata(task, cache_dir)
            prepared_videos[task] = meta
            size = int(path.stat().st_size)
            print(
                f"[real-assets] video {task}: {path} "
                f"({meta['width']}x{meta['height']} @ {meta['fps']:.2f} fps, "
                f"{meta['frame_count']} frames, {_human_size(size)}) source={meta['spec']['source_filename']} "
                f"start={meta['spec']['clip_start_sec']}s",
                flush=True,
            )

    labels = real_models.export_label_assets(cache_dir)
    print(
        f"[real-assets] labels cached under {Path(next(iter(labels.values()))).parent} "
        f"(ImageNet={len(real_models.IMAGENET_LABELS)}, VOC={len(real_models.VOC_LABELS)}, "
        f"Cityscapes={len(real_models.CITYSCAPES_LABELS)})",
        flush=True,
    )

    if not args.videos_only:
        for task in tasks:
            print(f"[real-assets] preparing model '{task}' ...", flush=True)
            path = real_models.ensure_real_model(
                task, cache_dir, force_rebuild=bool(args.force_models)
            )
            spec = real_models.REAL_MODEL_SPECS[task]
            size = int(path.stat().st_size)
            sidecar_path = real_models.real_model_sidecar_path(task, cache_dir)
            prepared_models[task] = {
                "path": str(path),
                "size_bytes": size,
                "sidecar": str(sidecar_path),
                "input_shape": spec["input_shape"],
                "output_shape": spec["output_shape"],
                "name": spec["display_name"],
                "license": spec["license"],
            }
            print(
                f"[real-assets] model {task}: {path} "
                f"({_human_size(size)}, input={spec['input_shape']}, "
                f"output={spec['output_shape']}, source={spec['raw_url']})",
                flush=True,
            )

    print("[real-assets] summary:", flush=True)
    for task in tasks:
        if task in prepared_videos:
            meta = prepared_videos[task]
            print(
                f"  video {task:14s}: {meta['path']} "
                f"[{meta['frame_count']}f @ {meta['fps']:.2f} fps, "
                f"{_human_size(int(Path(meta['path']).stat().st_size))}]",
                flush=True,
            )
        if task in prepared_models:
            info = prepared_models[task]
            print(
                f"  model {task:14s}: {info['path']} "
                f"[{_human_size(info['size_bytes'])}, {info['name']}]",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
