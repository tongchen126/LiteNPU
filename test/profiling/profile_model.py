#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Reusable LiteNPU profiling CLI.

Examples (run from the repository root; all outputs default under ``build/profiling/``)::

    # List available manifest models/families/categories
    python3 test/profiling/profile_model.py --list-models
    python3 test/profiling/profile_model.py --list-families
    python3 test/profiling/profile_model.py --list-categories

    # Profile one model with the primary baseline config
    python3 test/profiling/profile_model.py \
        --model resnet18 --config baseline \
        --output-dir build/profiling/resnet18

    # Profile all models in a family (category) with JSON + Markdown
    python3 test/profiling/profile_model.py \
        --family nlp --config baseline \
        --output-dir build/profiling/family_nlp

    # Sensitivity geometry (16/32/32, simd_k=16, lanes_n=16, 256-bit DMA)
    python3 test/profiling/profile_model.py \
        --model resnet18 --config sensitivity \
        --output-dir build/profiling/resnet18_sensitivity

    # Explicit feature override + optional host mock driver probe
    python3 test/profiling/profile_model.py \
        --model resnet18 --config baseline --features FULL \
        --driver-probe --output-dir build/profiling/resnet18_full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# Make `python3 test/profiling/profile_model.py` work from any cwd without assuming
# where the checkout lives.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if "litenpu" not in sys.modules:
    try:
        import litenpu  # noqa: F401
    except Exception:
        pass

from litenpu.common import get_build_dir

from test.profiling import SCHEMA_VERSION
from test.profiling.catalog import (
    CONFIG_PRESETS,
    list_categories,
    list_families,
    load_models,
    normalize_config_name,
    select_models,
)
from test.profiling.pipeline import profile_one
from test.profiling.report import (
    compact_profile_summary,
    render_index_markdown,
    render_model_markdown,
    to_jsonable,
    utc_now_iso,
    write_json,
)


def _collect_list(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for item in values:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile LiteNPU models across families using fast compile/IR, host C99 SW-HAL "
            "runtime stats, and host-side adapter/driver analysis. No FPGA or Migen simulation is invoked."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    listing = parser.add_argument_group("listing")
    listing.add_argument("--manifest", default=None, help="Path to manifest.json (default: test/onnx_models/manifest.json)")
    listing.add_argument("--list-models", action="store_true", help="List models and exit")
    listing.add_argument("--list-families", action="store_true", help="List families and exit")
    listing.add_argument("--list-categories", action="store_true", help="List categories and exit")
    listing.add_argument("--list-json", action="store_true", help="Emit listing as JSON")

    select = parser.add_argument_group("model selection")
    select.add_argument("--model", action="append", default=None, metavar="NAME",
                        help="Model name (repeatable or comma-separated)")
    select.add_argument("--models", action="append", default=None, metavar="NAME[,NAME...]",
                        help="Alias for --model (comma-separated list)")
    select.add_argument("--family", action="append", default=None, metavar="NAME",
                        help="Model family, e.g. classification,nlp,llm (repeatable/comma-separated)")
    select.add_argument("--category", action="append", default=None, metavar="CAT",
                        help="Manifest category, e.g. CNN,SEQ_TF,VIT (repeatable/comma-separated)")
    select.add_argument("--all", action="store_true", help="Select all manifest models")

    cfg = parser.add_argument_group("hardware config")
    cfg.add_argument("--config", default="baseline",
                     help=f"HW geometry preset: {', '.join(sorted(CONFIG_PRESETS))} "
                          "(aliases: default, report, previous_report)")
    cfg.add_argument("--features", default=None,
                     help="HWFeature override expression (e.g. FULL, CNN, CORE_BASE, 0xB, "
                          "POINTWISE+TRANSFORMER); default uses each model manifest mask")
    cfg.add_argument("--onchip-arena-kb", type=int, default=0,
                     help="Optional on-chip arena size in KiB (default 0)")
    cfg.add_argument("--l2-size-kb", type=int, default=0,
                     help="Optional configured L2 cache size in KiB (default 0; gates L2 flush/zero-copy blocker)")

    out = parser.add_argument_group("output and stages")
    out.add_argument("--output-dir", default=None,
                     help="Output directory (default: build/profiling/results)")
    out.add_argument("--format", default="json,md",
                     help="Comma-separated output formats from json,md (default json,md)")
    out.add_argument("--no-save-artifacts", action="store_true",
                     help="Do not save model.pkg.bin/model_info.json under output-dir")
    out.add_argument("--skip-c-sw", action="store_true", help="Skip host C99 SW-HAL profiling")
    out.add_argument("--skip-adapter", action="store_true", help="Skip adapter/boundary analysis")
    out.add_argument("--skip-adapter-partition", action="store_true",
                     help="Skip running ORT/ET partitioners (still do static boundary IO analysis)")
    out.add_argument("--skip-baremetal", action="store_true",
                     help="Skip current bare-metal main static audit + host mock runner probe + RV32 cross audit")
    out.add_argument("--skip-baremetal-runner-probe", "--skip-baremetal-sim",
                     dest="skip_baremetal_runner_probe", action="store_true",
                     help="Skip host mock:// static-profile runner probe (keep static bare-metal audit)")
    out.add_argument("--no-baremetal-cross-check", dest="baremetal_cross_check",
                     action="store_false", default=argparse.SUPPRESS,
                     help="Skip cached RV32 freestanding cross-compile/zero-malloc audit (default: enabled)")
    out.add_argument("--driver-probe", action="store_true",
                     help="Also run optional host mock:// driver session boundary probe")
    out.add_argument("--driver-probe-mode", default="logical_fp32",
                     choices=("logical_fp32", "logical_q", "raw_q"),
                     help="Tensor view mode for driver probe")
    out.add_argument("--driver-probe-iters", type=int, default=2,
                     help="Number of session_run iterations in driver probe")
    out.add_argument("--verify", action="store_true",
                     help="Also compare c_sw output against GoldenTileEmulator (0-ULP check)")
    out.add_argument("--verify-ir", action="store_true",
                     help="Also compare c_sw output against GraphIR evaluator (0-ULP check)")
    out.add_argument("--distribution", default="uniform",
                     help="Deterministic input distribution for single-sample c_sw/emulator check")
    out.add_argument("--seed", type=int, default=2026)
    out.add_argument("--max-k-chunk", type=int, default=0,
                     help="Optional runtime max K chunk override for c_sw (0 = default)")
    out.add_argument("--allow-errors", action="store_true",
                     help="Exit 0 even if some profiles record errors")
    out.add_argument("--quiet", action="store_true", help="Suppress per-model progress lines")
    return parser


def _print_listing(args: argparse.Namespace, entries) -> int:
    if args.list_models:
        if args.list_json:
            print(json.dumps([e.to_dict() for e in entries], indent=2))
        else:
            print(f"{'MODEL':24s} {'CATEGORY':16s} {'FAMILY':20s} {'FEAT':12s} {'ONNX':5s} REFERENCE")
            for e in entries:
                print(
                    f"{e.name:24s} {e.category:16s} {e.family:20s} "
                    f"{e.feature_requirement:12s} {'yes' if e.onnx_exists else 'no':5s} {e.reference}"
                )
        return 0
    if args.list_families:
        fams = list_families(args.manifest)
        if args.list_json:
            print(json.dumps(fams, indent=2))
        else:
            print(f"{'FAMILY':24s} {'COUNT':5s} {'CATEGORIES':24s} MODELS")
            for fam, info in fams.items():
                print(
                    f"{fam:24s} {info['count']:5d} {','.join(info['categories']):24s} "
                    f"{', '.join(info['models'])}"
                )
        return 0
    if args.list_categories:
        cats = list_categories(args.manifest)
        if args.list_json:
            print(json.dumps(cats, indent=2))
        else:
            print(f"{'CATEGORY':16s} {'MASK':6s} {'COUNT':5s} {'REQ':16s} MODELS")
            for cat, info in cats.items():
                print(
                    f"{cat:16s} 0x{int(info['feature_mask']):-4x} {info['count']:5d} "
                    f"{info['feature_requirement']:16s} {', '.join(info['models'])}"
                )
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        cfg_name = normalize_config_name(args.config)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        entries_for_list = select_models(
            models=_collect_list((args.model or []) + (args.models or [])),
            families=_collect_list(args.family),
            categories=_collect_list(args.category),
            all_models=args.all,
            manifest_path=args.manifest,
        )
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    if args.list_models or args.list_families or args.list_categories:
        return _print_listing(args, entries_for_list)

    models_list = _collect_list((args.model or []) + (args.models or []))
    families_list = _collect_list(args.family)
    categories_list = _collect_list(args.category)
    if not (models_list or families_list or categories_list or args.all):
        parser.error("Specify --model/--models, --family, --category, or --all (or use --list-*).")
        return 2
    try:
        entries = select_models(
            models=models_list,
            families=families_list,
            categories=categories_list,
            all_models=args.all,
            manifest_path=args.manifest,
        )
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    if not entries:
        print("[profile_model] no models matched selection", file=sys.stderr)
        return 1

    formats = {f.strip().lower() for f in str(args.format).split(",") if f.strip()}
    unknown_fmt = formats - {"json", "md"}
    if unknown_fmt:
        parser.error(f"Unsupported --format values: {sorted(unknown_fmt)} (valid: json,md)")
        return 2
    if not formats:
        parser.error("--format must include at least one of: json,md")
        return 2

    out_root = (
        Path(args.output_dir)
        if args.output_dir is not None
        else get_build_dir("profiling", "results")
    )
    out_root.mkdir(parents=True, exist_ok=True)

    profiles: list[dict[str, Any]] = []
    index_items: list[dict[str, Any]] = []
    any_error = False

    for idx, entry in enumerate(entries, start=1):
        model_dir = out_root / entry.name
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir = model_dir / cfg_name
        if not args.quiet:
            print(
                f"[{idx}/{len(entries)}] profiling {entry.name} "
                f"(family={entry.family}, category={entry.category}, config={cfg_name}"
                f"{', features=' + str(args.features) if args.features else ''}) ...",
                flush=True,
            )
        profile = profile_one(
            entry,
            config=cfg_name,
            features=args.features,
            artifact_dir=artifact_dir,
            save_artifacts=not args.no_save_artifacts,
            run_c_sw=not args.skip_c_sw,
            run_adapter=not args.skip_adapter,
            run_adapter_partition=not args.skip_adapter_partition,
            run_driver_probe_enabled=bool(args.driver_probe),
            driver_probe_mode=args.driver_probe_mode,
            driver_probe_iters=int(args.driver_probe_iters),
            verify_emulator=bool(args.verify),
            verify_ir=bool(args.verify_ir),
            distribution=args.distribution,
            seed=int(args.seed),
            max_k_chunk=int(args.max_k_chunk),
            onchip_arena_bytes=max(0, int(args.onchip_arena_kb)) * 1024,
            l2_size_kb=max(0, int(args.l2_size_kb)),
            run_baremetal=not args.skip_baremetal,
            run_baremetal_runner_probe=not (
                args.skip_baremetal or getattr(args, "skip_baremetal_runner_probe", False)
            ),
            run_baremetal_cross_check=not (
                args.skip_baremetal or not getattr(args, "baremetal_cross_check", True)
            ),
        )
        profiles.append(profile)
        comp = profile.get("compile", {})
        if comp.get("status") != "ok" or profile.get("errors"):
            any_error = True

        json_rel = None
        md_rel = None
        if "json" in formats:
            json_path = model_dir / f"{cfg_name}.json"
            write_json(json_path, profile)
            json_rel = json_path.relative_to(out_root).as_posix()
        if "md" in formats:
            md_path = model_dir / f"{cfg_name}.md"
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(render_model_markdown(profile), encoding="utf-8")
            md_rel = md_path.relative_to(out_root).as_posix()

        summary = compact_profile_summary(profile)
        index_items.append({
            "model": entry.name,
            "family": entry.family,
            "category": entry.category,
            "config": cfg_name,
            "features": profile.get("config", {}).get("features"),
            "json_path": json_rel,
            "markdown_path": md_rel,
            "summary": summary,
        })
        if not args.quiet:
            if comp.get("status") == "ok":
                c_sw = profile.get("phases", {}).get("c_sw_runtime", {})
                c_cycles = (c_sw.get("stats") or {}).get("total_cycles") if c_sw.get("available") else None
                bm = profile.get("baremetal_analysis", {})
                bm_probe = bm.get("host_runner_probe", {}) if isinstance(bm, dict) else {}
                bm_rr = ((bm_probe.get("runner_run") or {}).get("gold_check") or {}).get("match") if bm_probe.get("available") else None
                bm_bb = ((bm_probe.get("batch") or {}).get("gold_check") or {}).get("match") if bm_probe.get("available") else None
                print(
                    f"    ok: layers={comp.get('num_layers')} hw_incl_hyb={comp.get('hw_layers')} "
                    f"pure_hw={comp.get('pure_hw_layers')} hyb={comp.get('hybrid_layers')} cpu={comp.get('cpu_fallback_layers')} "
                    f"alias={comp.get('alias_layers')} pure1seg={comp.get('pure_hw_single_seg')} "
                    f"steps={comp.get('num_steps')} ratio={comp.get('padded_ratio')} "
                    f"c_sw_cycles={c_cycles} bm_probe={bm_probe.get('available')} "
                    f"bm_run0ulp={bm_rr} bm_batch0ulp={bm_bb} "
                    f"errors={len(profile.get('errors', []))} "
                    f"warnings={len(profile.get('warnings', []))}",
                    flush=True,
                )
            else:
                print(f"    FAILED: {comp.get('error')}", flush=True)

    index_doc = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "config": cfg_name,
        "features_override": args.features,
        "count": len(profiles),
        "profiles": index_items,
    }
    wrote_outputs: list[str] = []
    if "json" in formats:
        write_json(out_root / "index.json", index_doc)
        wrote_outputs.append("index.json")
    if "md" in formats:
        (out_root / "index.md").write_text(
            render_index_markdown(
                profiles,
                title=f"LiteNPU Profiling Batch Index ({cfg_name})",
            ),
            encoding="utf-8",
        )
        wrote_outputs.append("index.md")
    print(
        f"[profile_model] wrote {len(profiles)} profile(s) under {out_root} "
        f"({', '.join(wrote_outputs)})"
    )
    if any_error and not args.allow_errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
