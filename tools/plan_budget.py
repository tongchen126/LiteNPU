#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic v6 plan-size / structural budget report (`tools/plan_budget.py`).

Usage:
    python3 tools/plan_budget.py --models micro_gemm_odd_m1 \\
        --out-json build/refactor/P4/BENCH/plan_budget.json

All requested models are compiled with the Phase 4 full v6 plan builder
(`compiler.plan_builder.compile_onnx_to_v6_package`) and report exact serialized
package/plan bytes, section-level budget breakdown (`plan_budget_breakdown`),
tensor/step/buffer/template/reloc counts, tile/tile-loop and step-wait/access
statistics (`compute_plan_stats`).  Named representative proxies such as
`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, and `yolov8n_w4` emit
real executable v6 plans; there is no estimate-only fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import HWFeature, HardwareConfig  # noqa: E402
from litenpu.compiler.plan_builder import (  # noqa: E402
    compile_onnx_to_v6_package,
    plan_budget_breakdown,
)
from test.harness.models import get_model_catalog  # noqa: E402
from test.model_matrix.catalog import get_matrix_catalog  # noqa: E402


DEFAULT_MODELS = "micro_gemm_odd_m1"


def _split_models(raw: str | None) -> list[str]:
    txt = DEFAULT_MODELS if raw is None else str(raw)
    items = [x.strip() for x in txt.split(",") if x.strip()]
    if not items:
        raise ValueError("--models must name at least one model.")
    return items


def _resolve_model(name: str) -> dict[str, Any] | None:
    harness = get_model_catalog()
    if name in harness:
        spec = harness[name]
        cfg = HardwareConfig(features=spec.primary_features)
        proto = spec.build_fn(Path("build/refactor/P4/BENCH/plan_budget_tmp"))
        return {
            "name": name,
            "source": "harness_model_catalog",
            "model": proto,
            "hw_config": cfg,
            "features_expr": HWFeature.format_expr(int(spec.primary_features)),
            "features_mask": int(spec.primary_features),
            "description": str(spec.description),
        }
    matrix = get_matrix_catalog()
    if name in matrix:
        row = matrix[name]
        cfg = HardwareConfig(features=row.features)
        proto = row.build_fn()
        return {
            "name": name,
            "source": "model_matrix_proxy",
            "model": proto,
            "hw_config": cfg,
            "features_expr": row.features_expr,
            "features_mask": int(row.features),
            "description": str(row.reference),
        }
    return None


def _supported_entry(resolved: dict[str, Any], v6_result: Any) -> dict[str, Any]:
    stats = v6_result.stats
    budget = plan_budget_breakdown(v6_result)
    stats_dict = stats.to_dict()
    overlap = dict(stats.overlap_stats)
    overlap_potential_ratio = float(
        getattr(stats, "overlap_potential_ratio", stats.overlap_ratio)
    )
    return {
        "name": resolved["name"],
        "supported": True,
        "source": resolved["source"],
        "description": resolved["description"],
        "features": resolved["features_expr"],
        "features_mask": int(resolved["features_mask"]),
        "plan_bytes": int(v6_result.plan_bytes),
        "package_bytes": int(v6_result.package_bytes),
        "counts": {
            "tensors": int(stats.tensor_count),
            "steps": int(stats.step_count),
            "buffers": int(stats.buffer_count),
            "templates": int(stats.template_count),  # total 64B HWTileDesc templates
            "template_step_count": int(stats.template_step_count),
            "tile_templates": int(stats.tile_template_count),  # back-compat alias (total templates)
            "template_bytes": int(stats.template_bytes),
            "relocs": int(stats.reloc_count),
            "reloc_bytes": int(stats.reloc_bytes),
            "names": int(stats.name_count),
            "waits": int(stats.waits_count),
            "accesses": int(stats.access_count),
            "stages": int(stats.stage_count),
        },
        "overlap_potential_ratio": float(overlap_potential_ratio),
        "overlap_ratio": float(overlap_potential_ratio),  # backward-compatible alias
        "tile_loop": {
            "tile_loop_steps": int(stats.tile_loop_steps),
            "tile_count_total": int(stats.tile_count_total),
            "pipe_depth": int(stats.pipe_depth),
            "note": (
                "v6 plans freeze pipe_depth=0; overlap_potential_ratio reports static "
                "step-dependency overlap potential, not measured hardware overlap."
            ),
        },
        "overlap_stats": overlap,
        "stats": stats_dict,
        "sections": budget.get("sections", {}),
        "budget": budget,
    }


def build_budget_report(models: list[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    unknown: list[str] = []
    for name in models:
        resolved = _resolve_model(name)
        if resolved is None:
            unknown.append(name)
            continue
        v6_result = compile_onnx_to_v6_package(resolved["model"], hw_config=resolved["hw_config"])
        entries.append(_supported_entry(resolved, v6_result))
    if unknown:
        available = sorted(set(get_model_catalog()) | set(get_matrix_catalog()))
        raise KeyError(f"Unknown model(s) {unknown}; available examples: {available[:12]}")
    supported = [e for e in entries if e["supported"]]
    return {
        "schema": "litenpu_plan_budget_v1",
        "scope": {
            "supported": (
                "Full v6 ExecutionPlan packages for all requested models via "
                "compiler.plan_builder.compile_onnx_to_v6_package"
            ),
            "estimate_only": None,
        },
        "models": entries,
        "summary": {
            "requested_models": list(models),
            "supported_models": [e["name"] for e in supported],
            "supported_plan_bytes_total": int(sum(int(e["plan_bytes"]) for e in supported)),
            "all_supported": bool(len(supported) == len(entries) == len(models)),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic exact v6 ExecutionPlan/package budget report for all catalog models.",
    )
    p.add_argument(
        "--models",
        default=DEFAULT_MODELS,
        help=(
            "Comma-separated model names from the harness/model-matrix catalogs "
            f"(default: {DEFAULT_MODELS})."
        ),
    )
    p.add_argument(
        "--out-json",
        default=None,
        type=Path,
        help="Optional JSON output path (relative paths are recommended under build/).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        models = _split_models(args.models)
        report = build_budget_report(models)
    except Exception as exc:  # noqa: BLE001 - CLI deterministic error reporting
        print(f"[PLAN BUDGET ERROR] {exc}", file=sys.stderr)
        return 2
    for entry in report["models"]:
        c = entry["counts"]
        t = entry["tile_loop"]
        o = entry["overlap_stats"]
        overlap_ratio = float(o.get("overlap_potential_ratio", o.get("overlap_ratio", 0.0)))
        print(
            f"{entry['name']}: supported=true plan_bytes={entry['plan_bytes']} "
            f"sections={len(entry.get('sections', {}))} steps={c['steps']} tensors={c['tensors']} "
            f"buffers={c['buffers']} templates={c['templates']} "
            f"template_steps={c['template_step_count']} template_bytes={c['template_bytes']} "
            f"relocs={c['relocs']} waits={c['waits']} accesses={c['accesses']} "
            f"tiles={t['tile_count_total']} pipe_depth={t['pipe_depth']} "
            f"overlap_potential_ratio={overlap_ratio:.6f}"
        )
    if args.out_json is not None:
        out_p = Path(args.out_json)
        if out_p.parent and str(out_p.parent) not in ("", "."):
            out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Saved plan budget JSON to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
