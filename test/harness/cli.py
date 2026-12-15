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
from test.harness.models import get_model_catalog, select_model_specs
from test.harness.pipeline import ALL_TIERS, VerificationPipeline


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LiteNPU reusable multi-scale, multi-distribution, multi-tier 0-ULP verification harness.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List all registered parameterized ModelSpecs in the harness catalog and exit.",
    )
    p.add_argument(
        "--tiers",
        default="ir,emulator,c_sw",
        help=(
            f"Comma-separated tiers from {','.join(ALL_TIERS)} (default: ir,emulator,c_sw). "
            "'all' is rejected because it includes slow migen_sim; specify explicit tiers."
        ),
    )
    p.add_argument(
        "--allow-migen-sim",
        action="store_true",
        help=(
            "Explicit opt-in for Python migen_sim; required for medium/large or multi-sample requests "
            "(or set LITENPU_HARNESS_ALLOW_MIGEN_SIM=1)."
        ),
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
        help="Hardware build directory (csr.csv / hw_manifest.json); required when 'fpga' is in --tiers.",
    )
    p.add_argument(
        "--load",
        action="store_true",
        help="Load fpga.bit into volatile SRAM via openFPGALoader before running 'fpga' tier (never flashes SPI).",
    )
    p.add_argument("--port",  default="/dev/ttyUSB0",  help="Serial UART device for 'fpga' tier.")
    p.add_argument("--baud",  default=115200, type=int, help="Serial UART baudrate.")
    p.add_argument("--cable", default=None,  help="openFPGALoader cable name when --load is set (default: from the build's hw_manifest.json / csr.csv).")
    p.add_argument(
        "--rebuild-fw",
        action="store_true",
        default=None,
        help=(
            "Force out-of-tree rebuild of the legacy/deprecated LXSL litenpu_scheduler_fw.bin "
            "from firmware/legacy_lxsl/firmware into --work-dir (default: auto-detect stale FW)."
        ),
    )
    p.add_argument(
        "--no-rebuild-fw",
        dest="rebuild_fw",
        action="store_false",
        help="Reuse existing legacy litenpu_scheduler_fw.bin from --hw-dir without staleness rebuild.",
    )
    p.add_argument(
        "--idle-timeout",
        default=None,
        type=float,
        help="Optional timeout in seconds while waiting for FPGA scheduler batch completion.",
    )
    p.add_argument(
        "--work-dir", "--output-dir",
        dest="work_dir",
        default=str(get_build_dir("harness", "cli")),
        type=Path,
        help="Temporary directory for compiled .onnx/.pkg.bin/.so/xsim/bundle artifacts.",
    )
    p.add_argument("--out-json", default=None, type=Path, help="Optional output path for JSON verification report.")
    p.add_argument("--seed",     default=1234, type=int,  help="Deterministic PRNG seed.")
    return p


def _split_csv(val: str | None) -> list[str] | None:
    if val is None:
        return None
    items = [x.strip() for x in val.split(",") if x.strip()]
    return items or None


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
    specs = select_model_specs(
        names                       = model_names,
        families                    = _split_csv(args.families),
        scales                      = eff_scales,
        alignments                  = _split_csv(args.alignments),
        compatible_with_hw_features = compat_feat,
    )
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
            load_bitstream     = args.load,
            port               = args.port,
            baud               = args.baud,
            cable              = args.cable,
            rebuild_firmware   = args.rebuild_fw,
            idle_timeout       = args.idle_timeout,
            external_samples   = args.external_input,
            check_fallbacks    = not args.no_fallbacks,
            seed               = args.seed,
            allow_migen_sim    = args.allow_migen_sim,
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
