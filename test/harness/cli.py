#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Command-line interface for the reusable `LiteNPU` parameterized verification harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, load_hw_config_from_dir
from test.harness.backends import retarget_hw_config
from test.harness.distributions import CANONICAL_DISTRIBUTIONS
from test.harness.models import ModelSpec, get_model_catalog, select_model_specs
from test.harness.pipeline import ALL_TIERS, VerificationPipeline


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LiteNPU reusable canonical-tier 0-ULP verification harness.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List all registered parameterized ModelSpecs in the harness catalog and exit.",
    )
    p.add_argument(
        "--tiers",
        default="ir,emulator,mockplan",
        help=f"Comma-separated canonical tiers from {','.join(ALL_TIERS)} (default: ir,emulator,mockplan).",
    )
    p.add_argument(
        "--scales",
        default=None,
        help="Comma-separated scales from micro,medium,large,all (default: all when --models is set, else micro,medium).",
    )
    p.add_argument(
        "--alignments",
        default="all",
        help="Comma-separated alignments from aligned,odd,all (default: all).",
    )
    p.add_argument(
        "--families",
        default=None,
        help="Optional comma-separated model families (gemm,pointwise,spatial2d,resnet,unet_yolo,bert_encoder,llama_decoder,vit_hybrid,w4a8_ops,mnist_real).",
    )
    p.add_argument(
        "--models",
        default=None,
        help="Optional comma-separated explicit ModelSpec names.",
    )
    p.add_argument(
        "--features",
        default="auto",
        help="Target HWFeature expression (e.g. CNN, SEQ_TF, VIT, FULL, CORE_BASE) or 'auto' (default: auto).",
    )
    p.add_argument(
        "--distributions",
        default="uniform,boundary,checkerboard",
        help=f"Comma-separated distributions from {','.join((*CANONICAL_DISTRIBUTIONS, 'mnist', 'all'))}.",
    )
    p.add_argument(
        "--mnist-samples",
        default=0,
        type=int,
        help="Number of real/deterministic MNIST digit samples to inject alongside synthetic distributions.",
    )
    p.add_argument(
        "--onchip-arena-kb",
        default=None,
        type=int,
        help="Optional OnChip scratchpad size in KiB (e.g. 0 or 64) when --hw-dir is not set.",
    )
    p.add_argument(
        "--external-input",
        default=None,
        type=Path,
        help="Optional external .npy/.npz/.bin sample tensor file to inject alongside synthetic distributions.",
    )
    p.add_argument(
        "--no-fallbacks",
        action="store_true",
        help="Skip secondary fallback_features & HW_CAPS mismatch gate checks.",
    )
    p.add_argument(
        "--hw-dir",
        default=None,
        type=Path,
        help="Optional hardware build directory (csr.csv / hw_manifest.json) for target HardwareConfig/features.",
    )
    p.add_argument(
        "--work-dir", "--output-dir",
        dest="work_dir",
        default=str(get_build_dir("harness", "cli")),
        type=Path,
        help="Temporary directory for compiled .onnx/.pkg.bin artifacts.",
    )
    p.add_argument("--out-json", default=None, type=Path, help="Optional output path for JSON verification report.")
    p.add_argument("--seed",     default=1234, type=int,  help="Deterministic PRNG seed.")
    return p


def _split_csv(val: str | None) -> list[str] | None:
    if val is None:
        return None
    items = [x.strip() for x in val.split(",") if x.strip()]
    return items or None


def _matrix_proxy_to_spec(model: object) -> ModelSpec:
    """Adapt a read-only `test.model_matrix.catalog.MatrixModel` proxy into a harness ModelSpec."""
    build_fn = getattr(model, "build_fn")
    features = getattr(model, "features")
    return ModelSpec(
        name                  = str(getattr(model, "name")),
        family                = str(getattr(model, "family")),
        scale                 = "proxy",
        alignment             = "model_matrix",
        quant_mode            = "w4a8" if bool(getattr(model, "w4", False)) else "int8",
        primary_features      = features,
        input_shape           = tuple(getattr(model, "input_shape")),
        build_fn              = lambda _work_dir, _fn=build_fn: _fn(),
        min_compile_features  = features,
        description           = str(getattr(model, "notes", "")),
    )


def _resolve_model_specs(
    *,
    names: list[str] | None,
    families: list[str] | None,
    scales: list[str] | None,
    alignments: list[str] | None,
    compatible_with_hw_features: HWFeature | None,
) -> list[ModelSpec]:
    if not names:
        return select_model_specs(
            names                       = None,
            families                    = families,
            scales                      = scales,
            alignments                  = alignments,
            compatible_with_hw_features = compatible_with_hw_features,
        )
    harness_catalog = get_model_catalog()
    matrix_catalog: dict[str, object] = {}
    missing_from_harness = [n for n in names if n not in harness_catalog]
    if missing_from_harness:
        try:
            from test.model_matrix.catalog import get_matrix_catalog
            matrix_catalog = dict(get_matrix_catalog())
        except Exception:
            matrix_catalog = {}
    unknown = [n for n in names if n not in harness_catalog and n not in matrix_catalog]
    if unknown:
        raise KeyError(f"Unknown ModelSpec name(s): {unknown}.")
    specs: list[ModelSpec] = []
    for name in names:
        spec = harness_catalog[name] if name in harness_catalog else _matrix_proxy_to_spec(matrix_catalog[name])
        if compatible_with_hw_features is not None:
            hw_f = HWFeature.parse(compatible_with_hw_features)
            if (hw_f & spec.min_compile_features) != spec.min_compile_features:
                continue
        specs.append(spec)
    return specs


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.list:
        catalog = get_model_catalog()
        print(f"{'ModelSpec':<32} {'Scale':<7} {'Align':<8} {'Quant':<12} {'Primary':<12} {'Shape'}")
        print("-" * 96)
        for s in catalog.values():
            print(
                f"{s.name:<32} {s.scale:<7} {s.alignment:<8} {s.quant_mode:<12} "
                f"{HWFeature.format_expr(s.primary_features):<12} {s.input_shape}"
            )
        return 0

    try:
        VerificationPipeline.normalize_tiers(args.tiers)
    except ValueError as exc:
        print(f"[HARNESS ERROR] {exc}", file=sys.stderr)
        return 2

    hw_override: HardwareConfig | None = None
    compat_feat: HWFeature | None      = None

    if args.hw_dir is not None:
        base_cfg = load_hw_config_from_dir(args.hw_dir)
        if args.features.strip().lower() != "auto":
            hw_override = retarget_hw_config(base_cfg, HWFeature.parse(args.features))
        else:
            hw_override = base_cfg
        compat_feat = hw_override.features
    elif args.features.strip().lower() != "auto":
        parsed_f    = HWFeature.parse(args.features)
        oc_bytes    = max(0, int(args.onchip_arena_kb)) * 1024 if args.onchip_arena_kb is not None else 0
        hw_override = HardwareConfig(features=parsed_f, onchip_arena_bytes=oc_bytes)
        compat_feat = parsed_f

    model_names = _split_csv(args.models)
    eff_scales  = _split_csv(args.scales) if args.scales is not None else (None if model_names else ["micro", "medium"])
    try:
        specs = _resolve_model_specs(
            names                       = model_names,
            families                    = _split_csv(args.families),
            scales                      = eff_scales,
            alignments                  = _split_csv(args.alignments),
            compatible_with_hw_features = compat_feat,
        )
    except KeyError as exc:
        print(f"[HARNESS ERROR] {exc.args[0]}", file=sys.stderr)
        return 1
    if not specs:
        print("No ModelSpecs matched the requested filters.", file=sys.stderr)
        return 1

    raw_dists = _split_csv(args.distributions) or list(CANONICAL_DISTRIBUTIONS[:3])
    dists = list(CANONICAL_DISTRIBUTIONS) if "all" in [d.lower() for d in raw_dists] else raw_dists

    pipeline = VerificationPipeline(work_dir=args.work_dir)
    try:
        report = pipeline.verify_model_specs(
            specs              = specs,
            tiers              = args.tiers,
            distributions      = dists,
            mnist_samples      = args.mnist_samples,
            onchip_arena_kb    = args.onchip_arena_kb,
            hw_config_override = hw_override,
            hw_dir             = args.hw_dir,
            external_samples   = args.external_input,
            check_fallbacks    = not args.no_fallbacks,
            seed               = args.seed,
        )
    except ValueError as exc:
        print(f"[HARNESS ERROR] {exc}", file=sys.stderr)
        return 2

    print(
        f"[HARNESS PASS] models={report.total_models} samples={report.total_samples} "
        f"checked_bytes={report.total_checked_bytes} tiers={report.tiers_requested} "
        f"fallbacks={report.fallbacks_verified} caps_gates={report.caps_gates_verified} (0-ULP exact)"
    )

    if args.out_json is not None:
        out_p = args.out_json.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON verification report to {out_p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
