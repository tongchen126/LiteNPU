#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic plan-size / structural budget report for Phase 3A (`tools/plan_budget.py`).

Usage:
    python3 tools/plan_budget.py --models micro_gemm_odd_m1 \\
        --out-json build/refactor/verify/plan_budget.json

Supported models are compiled with the Phase 3A R1 GEMM v6 plan builder
(`compiler.plan_builder`) and report exact serialized plan bytes, section-level
budget breakdown (`plan_budget_breakdown`), tensor/step/buffer/template/reloc
counts, tile/tile-loop and step overlap statistics (`compute_plan_stats`).

Phase 3A v6 plans are GEMM-only.  Named representative model-matrix proxies
such as `resnet18`, `mobilenetv3_small`, and `bert_base` are therefore reported
with `supported=false`, `phase3a_estimate=true` and a deterministic schema-only
estimate derived from existing lowered v5 descriptors.  Those estimates are
explicitly non-executable and are never presented as serialized v6 plans.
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
from litenpu.compiler.packer import compile_onnx_to_package  # noqa: E402
from litenpu.compiler.plan_builder import (  # noqa: E402
    compile_onnx_to_v6_package,
    plan_budget_breakdown,
)
from test.harness.models import get_model_catalog  # noqa: E402
from test.model_matrix.catalog import get_matrix_catalog  # noqa: E402


DEFAULT_MODELS = "micro_gemm_odd_m1"
_ESTIMATE_NOTE = (
    "Phase 3A R1 v6 plan builder supports GEMM-only graphs; this entry is a deterministic "
    "schema-only estimate from lowered v5 descriptors, not an executable v6 plan."
)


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
        proto = spec.build_fn(Path("build/refactor/P3A/plan_budget_tmp"))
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
        "phase3a_estimate": False,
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
                "R1 v6 plans freeze pipe_depth=0; overlap_potential_ratio reports static "
                "step-dependency overlap potential, not measured hardware overlap."
            ),
        },
        "overlap_stats": overlap,
        "stats": stats_dict,
        "budget": budget,
    }


def _unsupported_estimate_entry(resolved: dict[str, Any], reason: str) -> dict[str, Any]:
    cfg: HardwareConfig = resolved["hw_config"]
    compiled = compile_onnx_to_package(resolved["model"], hw_config=cfg)
    lowered = compiled.lowered
    descs = list(lowered.layer_descs)
    step_count = len(descs)
    tile_m, tile_n, tile_k = int(cfg.tile_m), int(cfg.tile_n), int(cfg.tile_k)

    total_tiles = 0
    hw_layers = 0
    for desc in descs:
        m = max(1, int(desc.out_h) * int(desc.out_w))
        n = max(1, int(desc.out_c))
        m_tiles = (m + tile_m - 1) // tile_m
        n_tiles = (n + tile_n - 1) // tile_n
        total_tiles += m_tiles * n_tiles
        if int(desc.flags) & 0x1:  # LayerFlags.HW_ACCELERATED
            hw_layers += 1

    tensor_count_est = 1 + 3 * step_count
    template_count_est = total_tiles  # total 64B HWTileDesc templates
    template_step_count_est = step_count
    tile_templates_est = total_tiles
    template_bytes_est = total_tiles * 64
    reloc_count_est = total_tiles * 4
    reloc_bytes_est = reloc_count_est * 16
    access_count_est = 5 * step_count
    stage_count_est = step_count
    waits_count_est = max(0, step_count - 1)
    name_count_est = 2 + 4 * step_count
    names_bytes_est = name_count_est * 20
    constants_bytes_est = (
        64
        + len(lowered.weights_blob)
        + len(lowered.epilogue_blob)
        + 192 * step_count
    )
    estimated_plan_bytes = (
        128  # v6 package header
        + 8 * 32  # 8 section directory entries
        + 128  # EXEC_PLAN / PlanHeader
        + 208 * tensor_count_est
        + (56 * step_count + 4 * waits_count_est + 16 * access_count_est + 16 * stage_count_est)
        + 24 * 6
        + template_bytes_est
        + reloc_bytes_est
        + names_bytes_est
        + constants_bytes_est
    )
    return {
        "name": resolved["name"],
        "supported": False,
        "phase3a_estimate": True,
        "source": resolved["source"],
        "description": resolved["description"],
        "features": resolved["features_expr"],
        "features_mask": int(resolved["features_mask"]),
        "plan_bytes": None,
        "unsupported_reason": _ESTIMATE_NOTE,
        "builder_error": str(reason),
        "estimate": {
            "method": "lowered_v5_descriptors_schema_estimate_v1",
            "executable": False,
            "lowered_layers": int(step_count),
            "lowered_hw_layers": int(hw_layers),
            "required_features": HWFeature.format_expr(int(lowered.required_features)),
            "required_features_mask": int(lowered.required_features),
            "reference_v5_package_bytes": int(len(compiled.pkg_bytes)),
            "weights_blob_bytes": int(len(lowered.weights_blob)),
            "epilogue_blob_bytes": int(len(lowered.epilogue_blob)),
            "counts": {
                "tensors": int(tensor_count_est),
                "steps": int(step_count),
                "buffers": 6,
                "templates": int(template_count_est),
                "template_step_count": int(template_step_count_est),
                "tile_templates": int(tile_templates_est),
                "template_bytes": int(template_bytes_est),
                "relocs": int(reloc_count_est),
                "reloc_bytes": int(reloc_bytes_est),
                "names": int(name_count_est),
                "waits": int(waits_count_est),
                "accesses": int(access_count_est),
                "stages": int(stage_count_est),
            },
            "tile_loop": {
                "tile_loop_steps_estimated": int(step_count),
                "tile_count_total_estimated": int(total_tiles),
                "pipe_depth": 0,
            },
            "estimated_plan_bytes": int(estimated_plan_bytes),
            "note": "Non-executable schema-only budget estimate; no v6 plan was emitted.",
        },
    }


def build_budget_report(models: list[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    unknown: list[str] = []
    for name in models:
        resolved = _resolve_model(name)
        if resolved is None:
            unknown.append(name)
            continue
        try:
            v6_result = compile_onnx_to_v6_package(resolved["model"], hw_config=resolved["hw_config"])
        except Exception as exc:  # noqa: BLE001 - unsupported R1 scope -> deterministic estimate
            entries.append(_unsupported_estimate_entry(resolved, f"{type(exc).__name__}: {exc}"))
        else:
            entries.append(_supported_entry(resolved, v6_result))
    if unknown:
        available = sorted(set(get_model_catalog()) | set(get_matrix_catalog()))
        raise KeyError(f"Unknown model(s) {unknown}; available examples: {available[:12]}")
    supported = [e for e in entries if e["supported"]]
    estimated = [e for e in entries if not e["supported"]]
    return {
        "schema": "litenpu_plan_budget_v1",
        "phase3a_scope": {
            "supported": "GEMM-only Phase 3A R1 v6 ExecutionPlan packages via compiler.plan_builder",
            "estimate_only": (
                "Named non-GEMM representatives are reported with supported=false and "
                "phase3a_estimate=true using deterministic schema-only estimates from lowered "
                "v5 descriptors; they are not executable v6 plans."
            ),
        },
        "models": entries,
        "summary": {
            "requested_models": list(models),
            "supported_models": [e["name"] for e in supported],
            "unsupported_estimate_models": [e["name"] for e in estimated],
            "supported_plan_bytes_total": int(sum(int(e["plan_bytes"]) for e in supported)),
            "all_supported": bool(not estimated and len(entries) == len(models)),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic Phase 3A v6 plan budget report (GEMM-only exact; proxies estimate-only).",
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
        if entry["supported"]:
            c = entry["counts"]
            t = entry["tile_loop"]
            o = entry["overlap_stats"]
            overlap_ratio = float(o.get("overlap_potential_ratio", o.get("overlap_ratio", 0.0)))
            print(
                f"{entry['name']}: supported=true plan_bytes={entry['plan_bytes']} "
                f"steps={c['steps']} tensors={c['tensors']} buffers={c['buffers']} "
                f"templates={c['templates']} template_steps={c['template_step_count']} "
                f"relocs={c['relocs']} tiles={t['tile_count_total']} "
                f"pipe_depth={t['pipe_depth']} overlap_potential_ratio={overlap_ratio:.6f}"
            )
        else:
            est = entry["estimate"]
            ec = est["counts"]
            print(
                f"{entry['name']}: supported=false phase3a_estimate=true "
                f"estimated_plan_bytes={est['estimated_plan_bytes']} "
                f"steps~{ec['steps']} tensors~{ec['tensors']} templates~{ec['templates']} "
                f"relocs~{ec['relocs']} (non-executable estimate)"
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
