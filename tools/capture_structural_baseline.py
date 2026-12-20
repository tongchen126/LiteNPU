#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Capture a deterministic Phase-0 structural performance baseline under `build/refactor/baseline/`.

Uses only fast compile/structural analysis from `test.profiling` (no Python `migen.sim`, no
FPGA/board access, no wall-clock timings). For each representative model and hardware geometry
(`baseline` and `sensitivity`) it records:

* package/plan metrics (`pure_hw_single_seg`, steps, HW submissions, CPU fallback/hybrid layers),
* static adapter/session boundary copy passes and bytes,
* static runner BO allocation estimate (bytes/calls by partition),
* package/arena/weights/epilogue footprint and padded-op metrics.

The output contains only repo-relative paths and deterministic values (no timestamps, no
absolute filesystem paths). Default output: `build/refactor/baseline/structural_baseline.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _sys_path in (str(_REPO_ROOT), str(_REPO_ROOT.parent)):
    if _sys_path not in sys.path:
        sys.path.insert(0, _sys_path)


SCHEMA_VERSION = 1
CHANNEL_EPILOGUE_BYTES = 12
DEFAULT_ARENA_SLOTS = 2

#: Fast representative proxy models spanning every manifest family/category.
REPRESENTATIVE_MODELS: tuple[str, ...] = (
    "dlinear_mlp",
    "dlrm_recommender",
    "resnet18",
    "mobilenetv3_small",
    "yolov8n",
    "bert_base",
    "gpt2_small",
    "vit_b16",
    "whisper_tiny",
    "resnet18_w4",
    "vit_w4",
    "smollm2_w4",
)
CONFIGURATIONS: tuple[str, ...] = ("baseline", "sensitivity")


def _ensure_litenpu_package() -> None:
    if "litenpu" in sys.modules:
        return
    try:
        import litenpu  # noqa: F401
        return
    except ImportError:
        pass
    spec = importlib.util.spec_from_file_location(
        "litenpu",
        str(_REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(_REPO_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load flat LiteNPU package from repository root.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["litenpu"] = mod
    spec.loader.exec_module(mod)


_ensure_litenpu_package()

from litenpu.common import LITENPU_ALIGN_BYTES  # noqa: E402
from test.profiling.adapter_analysis import analyze_boundary_io, analyze_driver_static  # noqa: E402
from test.profiling.catalog import build_hw_config, select_models  # noqa: E402
from test.profiling.structural import compile_entry, profile_structure  # noqa: E402
from tools import check_layers  # noqa: E402


def _align_up(value: int, alignment: int = int(LITENPU_ALIGN_BYTES)) -> int:
    if value <= 0:
        return 0
    return ((int(value) + alignment - 1) // alignment) * alignment


def _sanitize_message(message: str, repo_root: Path) -> str:
    text = message.replace(str(repo_root), ".")
    return check_layers._ABS_PATH_RE.sub("<path>", text)


def _estimate_bo_alloc(comp: dict[str, Any], tile_n: int) -> dict[str, Any]:
    """Mirror split `driver/common/litenpu_runner*.c` default single-core BO allocations."""
    weights = _align_up(int(comp.get("weights_bytes", 0)))
    epilogue_raw = int(comp.get("epilogue_bytes", 0))
    epilogue = _align_up(epilogue_raw + int(CHANNEL_EPILOGUE_BYTES) * max(int(tile_n), 1)) if epilogue_raw > 0 else 0
    arena_slot = _align_up(int(comp.get("arena_bytes", 0))) if int(comp.get("arena_bytes", 0)) > 0 else int(LITENPU_ALIGN_BYTES)
    arena_slots = int(DEFAULT_ARENA_SLOTS)
    arena_total = arena_slot * arena_slots
    onchip_used = int(comp.get("onchip_bytes_used", 0))
    onchip_fallback = _align_up(onchip_used) if onchip_used > 0 else 0
    partitions = {
        "weights": weights,
        "epilogue": epilogue,
        "arena": arena_total,
        "arena_slots": arena_slots,
        "onchip_fallback": onchip_fallback,
    }
    calls = (
        (1 if weights > 0 else 0)
        + (1 if epilogue > 0 else 0)
        + (arena_slots if arena_total > 0 else 0)
        + (1 if onchip_fallback > 0 else 0)
    )
    total = weights + epilogue + arena_total + onchip_fallback
    return {
        "calls": int(calls),
        "bytes": int(total),
        "bytes_by_partition": {
            "weights": int(weights),
            "epilogue": int(epilogue),
            "arena": int(arena_total),
            "arena_slots": int(arena_slots),
            "onchip_fallback": int(onchip_fallback),
        },
    }


def _model_config_metrics(
    entry,
    config_name: str,
    repo_root: Path,
) -> dict[str, Any]:
    hw_cfg, config_desc = build_hw_config(entry, config=config_name)
    try:
        compiled, _elapsed, onnx_path = compile_entry(entry, hw_cfg)
        structure = profile_structure(
            compiled,
            hw_cfg,
            entry=entry,
            compile_elapsed_s=None,
            onnx_path=onnx_path,
        )
        comp = structure["compile"]
        boundary = analyze_boundary_io(compiled, hw_cfg)
        driver = analyze_driver_static(compiled, hw_cfg, structure)
        bo_alloc = _estimate_bo_alloc(comp, int(hw_cfg.tile_n))
        steps = list(comp.get("steps", []))
        padding_ratio = comp.get("padded_ratio")
        return {
            "status": "ok",
            "config": {
                "preset": config_name,
                "features": config_desc.get("features"),
                "feature_mask": int(config_desc.get("feature_mask", 0)),
                "tile_m": int(config_desc.get("tile_m", 0)),
                "tile_n": int(config_desc.get("tile_n", 0)),
                "tile_k": int(config_desc.get("tile_k", 0)),
                "simd_k": int(config_desc.get("simd_k", 0)),
                "lanes_n": int(config_desc.get("lanes_n", 0)),
                "dma_bus_width": int(config_desc.get("dma_bus_width", 0)),
                "dma_bytes": int(config_desc.get("dma_bytes", 0)),
            },
            "required_features": str(comp.get("required_features", "")),
            "required_feature_mask": int(comp.get("required_feature_mask", 0)),
            "num_layers": int(comp.get("num_layers", 0)),
            "hw_layers": int(comp.get("hw_layers", 0)),
            "pure_hw_layers": int(comp.get("pure_hw_layers", 0)),
            "hybrid_layers": int(comp.get("hybrid_layers", 0)),
            "cpu_fallback_layers": int(comp.get("cpu_fallback_layers", 0)),
            "alias_layers": int(comp.get("alias_layers", 0)),
            "pure_hw_single_seg": bool(comp.get("pure_hw_single_seg", False)),
            "num_steps": int(comp.get("num_steps", 0)),
            "hw_segments": int(comp.get("hw_segments", 0)),
            "hybrid_steps": int(comp.get("hybrid_steps", 0)),
            "cpu_steps": int(comp.get("cpu_steps", 0)),
            "hw_submission_estimate": int(comp.get("hw_submission_estimate", 0)),
            "step_kinds": [str(s.get("kind", "")) for s in steps],
            "estimated_total_tile_descriptors": int(comp.get("estimated_total_tile_descriptors", 0)),
            "logical_ops_per_inf": int(comp.get("logical_ops_per_inf", 0)),
            "padded_ops_per_inf": int(comp.get("padded_ops_per_inf", 0)),
            "padded_ratio": round(float(padding_ratio), 6) if padding_ratio is not None else None,
            "cpu_fallback_reasons": {
                str(k): int(v) for k, v in sorted((comp.get("cpu_fallback_reasons") or {}).items())
            },
            "hybrid_reasons": {
                str(k): int(v) for k, v in sorted((comp.get("hybrid_reasons") or {}).items())
            },
            "copy_passes": int(boundary.get("estimated_copy_pass_count", 0)),
            "copy_bytes": int(boundary.get("estimated_copy_bytes_total", 0)),
            "layout_transpose_inputs": int((boundary.get("layout_transpose") or {}).get("input_count", 0)),
            "layout_transpose_outputs": int((boundary.get("layout_transpose") or {}).get("output_count", 0)),
            "fp32_quant_inputs": int((boundary.get("fp32_boundary") or {}).get("quantize_inputs", 0)),
            "fp32_dequant_outputs": int((boundary.get("fp32_boundary") or {}).get("dequantize_outputs", 0)),
            "input_prepack_required": bool(boundary.get("input_prepack", {}).get("required", False)),
            "bo_bytes": int(bo_alloc["bytes"]),
            "bo_alloc_calls": int(bo_alloc["calls"]),
            "bo_bytes_by_partition": dict(bo_alloc["bytes_by_partition"]),
            "pkg_bytes": int(comp.get("pkg_bytes", 0)),
            "arena_bytes": int(comp.get("arena_bytes", 0)),
            "scratch_bytes": int(comp.get("scratch_bytes", 0)),
            "weights_bytes": int(comp.get("weights_bytes", 0)),
            "epilogue_bytes": int(comp.get("epilogue_bytes", 0)),
            "input_bytes": int(comp.get("input_bytes", 0)),
            "input_storage_bytes": int(comp.get("input_storage_bytes", 0)),
            "output_bytes": int(comp.get("output_bytes", 0)),
            "onchip_bytes_used": int(comp.get("onchip_bytes_used", 0)),
            "required_onchip_kb": int(comp.get("required_onchip_kb", 0)),
            "session_plan": {
                "run_batch_fastpath_eligible": bool(
                    (driver.get("session_boundary") or {}).get("run_batch_fastpath_eligible", False)
                ),
                "async_submit_fastpath_eligible": bool(
                    (driver.get("session_boundary") or {}).get("async_submit_fastpath_eligible", False)
                ),
                "direct_in_static_eligible": bool(
                    (driver.get("direct_io_eligibility") or {}).get("direct_in_static_eligible", False)
                ),
                "direct_out_static_eligible": bool(
                    (driver.get("direct_io_eligibility") or {}).get("direct_out_static_eligible", False)
                ),
                "direct_in_reason": str(
                    (driver.get("direct_io_eligibility") or {}).get("direct_in_reason", "")
                ),
                "direct_out_reason": str(
                    (driver.get("direct_io_eligibility") or {}).get("direct_out_reason", "")
                ),
            },
        }
    except Exception as exc:  # noqa: BLE001 - deterministic compile-error record for unsupported geometry
        return {
            "status": "error",
            "config": {
                "preset": config_name,
                "features": config_desc.get("features"),
                "feature_mask": int(config_desc.get("feature_mask", 0)),
                "tile_m": int(config_desc.get("tile_m", 0)),
                "tile_n": int(config_desc.get("tile_n", 0)),
                "tile_k": int(config_desc.get("tile_k", 0)),
                "simd_k": int(config_desc.get("simd_k", 0)),
                "lanes_n": int(config_desc.get("lanes_n", 0)),
                "dma_bus_width": int(config_desc.get("dma_bus_width", 0)),
                "dma_bytes": int(config_desc.get("dma_bytes", 0)),
            },
            "error_type": type(exc).__name__,
            "error": _sanitize_message(str(exc), repo_root),
        }


def _family_baseline(models: dict[str, dict[str, Any]], config_name: str) -> dict[str, dict[str, Any]]:
    families: dict[str, dict[str, Any]] = {}
    for name in sorted(models):
        model = models[name]
        family = str(model.get("family", ""))
        bucket = families.setdefault(
            family,
            {
                "family": family,
                "categories": [],
                "models": [],
            },
        )
        if model.get("category") and model["category"] not in bucket["categories"]:
            bucket["categories"].append(str(model["category"]))
        bucket["models"].append(name)

    out: dict[str, dict[str, Any]] = {}
    for family in sorted(families):
        bucket = families[family]
        ok_models: list[dict[str, Any]] = []
        error_models: list[dict[str, Any]] = []
        for name in sorted(bucket["models"]):
            metrics = models[name].get(config_name, {})
            if metrics.get("status") == "ok":
                ok_models.append(metrics)
            else:
                error_models.append(metrics)
        out[family] = {
            "family": family,
            "categories": sorted(bucket["categories"]),
            "models": sorted(bucket["models"]),
            "config": config_name,
            "model_count": len(bucket["models"]),
            "ok_model_count": len(ok_models),
            "error_model_count": len(error_models),
            "pure_hw_single_seg_models": sorted(
                name for name in bucket["models"]
                if models[name].get(config_name, {}).get("status") == "ok"
                and models[name][config_name].get("pure_hw_single_seg")
            ),
            "models_with_cpu_fallback": sorted(
                name for name in bucket["models"]
                if models[name].get(config_name, {}).get("status") == "ok"
                and int(models[name][config_name].get("cpu_fallback_layers", 0)) > 0
            ),
            "total_layers": sum(int(m.get("num_layers", 0)) for m in ok_models),
            "total_pure_hw_layers": sum(int(m.get("pure_hw_layers", 0)) for m in ok_models),
            "total_hybrid_layers": sum(int(m.get("hybrid_layers", 0)) for m in ok_models),
            "total_cpu_fallback_layers": sum(int(m.get("cpu_fallback_layers", 0)) for m in ok_models),
            "total_steps": sum(int(m.get("num_steps", 0)) for m in ok_models),
            "total_hw_submissions": sum(int(m.get("hw_submission_estimate", 0)) for m in ok_models),
            "total_copy_passes": sum(int(m.get("copy_passes", 0)) for m in ok_models),
            "total_copy_bytes": sum(int(m.get("copy_bytes", 0)) for m in ok_models),
            "total_bo_bytes": sum(int(m.get("bo_bytes", 0)) for m in ok_models),
            "total_bo_alloc_calls": sum(int(m.get("bo_alloc_calls", 0)) for m in ok_models),
            "total_pkg_bytes": sum(int(m.get("pkg_bytes", 0)) for m in ok_models),
            "total_weights_bytes": sum(int(m.get("weights_bytes", 0)) for m in ok_models),
            "total_arena_bytes": sum(int(m.get("arena_bytes", 0)) for m in ok_models),
        }
    return out


def build_structural_baseline(
    repo_root: Path = _REPO_ROOT,
    *,
    model_names: Iterable[str] | None = None,
    configurations: Iterable[str] = CONFIGURATIONS,
) -> dict[str, Any]:
    """Return deterministic structural metrics for representative models/families."""
    root = Path(repo_root).resolve()
    names = tuple(model_names) if model_names is not None else REPRESENTATIVE_MODELS
    configs = tuple(configurations)
    entries = select_models(models=list(names))
    models: dict[str, dict[str, Any]] = {}
    for entry in entries:
        item: dict[str, Any] = {
            "name": entry.name,
            "category": entry.category,
            "family": entry.family,
            "file": entry.file,
            "feature_requirement": entry.feature_requirement,
            "feature_mask": int(entry.feature_mask),
        }
        for config_name in configs:
            item[config_name] = _model_config_metrics(entry, config_name, root)
        models[entry.name] = item
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "tools/capture_structural_baseline.py",
        "metric_basis": (
            "compile-only structural metrics from test.profiling.structural + static adapter "
            "boundary copy model + static runner BO allocation estimate; no migen.sim, no "
            "wall-clock timings"
        ),
        "configurations": list(configs),
        "bo_alloc_model": (
            "Static mirror of split driver/common/litenpu_runner*.c default single-core allocation: "
            "align64(weights), align64(epilogue_bytes + tile_n*12), 2x align64(arena_bytes), "
            "plus align64(onchip_bytes_used) fallback when nonzero."
        ),
        "representative_models": list(names),
        "models": {name: models[name] for name in sorted(models)},
        "families": {
            config_name: _family_baseline(models, config_name)
            for config_name in configs
        },
    }


def _default_output_path(repo_root: Path) -> Path:
    build_base = Path(os.environ.get("LITENPU_BUILD_DIR", "build"))
    if not build_base.is_absolute():
        build_base = repo_root / build_base
    return build_base / "refactor" / "baseline" / "structural_baseline.json"


def write_structural_baseline(
    output: Path | str | None = None,
    repo_root: Path = _REPO_ROOT,
    *,
    model_names: Iterable[str] | None = None,
    payload: dict[str, Any] | None = None,
) -> Path:
    root = Path(repo_root).resolve()
    if output is None:
        out_path = _default_output_path(root)
    else:
        out_path = Path(output)
        if not out_path.is_absolute():
            out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if payload is None:
        payload = build_structural_baseline(root, model_names=model_names)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def _display_path(path: Path, root: Path = _REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture deterministic LiteNPU Phase-0 structural performance baseline JSON."
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output path relative to repo root "
            "(default: build/refactor/baseline/structural_baseline.json via LITENPU_BUILD_DIR)."
        ),
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Optional comma-separated model subset override (default: representative model set).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    model_names = None
    if args.models:
        model_names = tuple(part.strip() for part in args.models.split(",") if part.strip())
    out_path = write_structural_baseline(args.output, model_names=model_names)
    print(f"[capture_structural_baseline] wrote {_display_path(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
