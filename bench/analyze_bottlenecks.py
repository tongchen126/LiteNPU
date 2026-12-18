#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Bottleneck, Roofline & Workload Analysis Utility (`bench/analyze_bottlenecks.py`).
#
# Provides production, board-agnostic analysis paths:
#   1. `--suite models`: Level 1–3 real-model accuracy & performance benchmark via
#      `litenpu.bench.runners` (emulator backend).
#   2. `--suite roofline`: Offline static workload profiles, zero-stall cycle estimates,
#      and analytical TileEngine roofline ceilings (no board hardware required).
#
# Board execution and device selection live in the production runtime/deploy stack and
# canonical backend URIs (`npu://`, `baremetal://`, opt-in test-only `mock://`).
#
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_LITENPU_ROOT = Path(__file__).resolve().parent.parent
if str(_LITENPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", _LITENPU_ROOT / "__init__.py", submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.common import HardwareConfig, get_build_dir


# Offline Static Workload & Roofline Analysis ------------------------------------------------------

def run_roofline_suite(
    *,
    hw_cfg: HardwareConfig,
    sys_clk_freq: int = 100_000_000,
    npu_clk_freq: int | None = None,
) -> dict[str, Any]:
    """Build offline static cycle/roofline profiles from production microbenchmark workloads."""
    from litenpu.bench.bottlenecks.suites import summarize_workload_static_profile
    from litenpu.bench.profiler import compute_analytical_roofline
    from litenpu.bench.workloads import (
        build_conv_and_cpu_micro_suite,
        build_tile_gemm_micro_suite,
    )

    workloads = [
        *build_tile_gemm_micro_suite(hw_cfg),
        *build_conv_and_cpu_micro_suite(hw_cfg),
    ]
    rows: list[dict[str, Any]] = []
    for w in workloads:
        profile  = summarize_workload_static_profile(w, hw_cfg)
        w4_macs  = int(profile.get("logical_w4_macs_per_inf", 0))
        roofline = compute_analytical_roofline(
            hw_cfg,
            logical_ops  = int(profile["logical_ops_per_inf"]),
            padded_ops   = int(profile["padded_ops_per_inf"]),
            has_w4_macs  = w4_macs > 0,
            sys_clk_freq = sys_clk_freq,
            npu_clk_freq = npu_clk_freq,
        )
        rows.append({
            **profile,
            "description":             w.description,
            "estimated_zero_stall_ms": round(float(profile["est_zero_st_cyc"]) * 1e3 / float(sys_clk_freq), 4),
            "roofline":                roofline,
        })

    eff_npu   = int(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    peak_gops = (2.0 * hw_cfg.simd_k * hw_cfg.lanes_n * max(1, hw_cfg.num_engines) * eff_npu) / 1e9
    return {
        "hw_features":     hw_cfg.features_expr,
        "hw_feature_mask": hw_cfg.feature_mask,
        "sys_clk_freq":    int(sys_clk_freq),
        "npu_clk_freq":    eff_npu,
        "peak_int8_gops":  round(peak_gops, 3),
        "workloads":       rows,
    }


def render_roofline_markdown_report(report: dict[str, Any]) -> str:
    """Format offline static workload & analytical roofline estimates as Markdown."""
    lines = [
        "# LiteNPU Offline Workload & Roofline Analysis",
        "",
        f"- **Features**: `{report['hw_features']}` (mask `0x{int(report['hw_feature_mask']):02x}`)",
        f"- **Clock**: sys `{report['sys_clk_freq'] / 1e6:.1f} MHz`, "
        f"NPU `{report['npu_clk_freq'] / 1e6:.1f} MHz`, "
        f"peak INT8 `{report['peak_int8_gops']:.3f} GOPS`",
        "",
        "| Workload | Category | Layers | Pkg (B) | Arena (B) | Logical Ops | Padded Ops | "
        "Zero-Stall Cycles | Est. HW (ms) | Pad Eff% | Peak GOPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["workloads"]:
        pad_eff = (
            f"{100.0 * r['logical_ops_per_inf'] / r['padded_ops_per_inf']:.1f}%"
            if r["padded_ops_per_inf"] > 0 else "N/A"
        )
        lines.append(
            f"| `{r['name']}` | `{r['category']}` | {r['num_layers']} | {r['pkg_bytes']:,} | "
            f"{r['arena_bytes']:,} | {r['logical_ops_per_inf']:,} | {r['padded_ops_per_inf']:,} | "
            f"{r['est_zero_st_cyc']:,.1f} | {r['estimated_zero_stall_ms']:.4f} | {pad_eff} | "
            f"{r['roofline']['peak_gops']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


# Main Runner CLI ----------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Run LiteNPU benchmark suites, analytical roofline, and bottleneck analysis.",
    )
    p.add_argument("--suite",         choices=["models", "roofline"], default="models",
                   help="Suite: `models` (Level 1–3 real models) or `roofline` (offline static analysis).")
    p.add_argument("--backends",      default="emulator",
                   help="Comma-separated production backends for `--suite models` (default: emulator).")
    p.add_argument("--levels",        default="1,2,3",
                   help="Comma-separated model complexity levels to run (default: 1,2,3).")
    p.add_argument("--models",        default=None,
                   help="Optional comma-separated model_id filter for `--suite models`.")
    p.add_argument("--num-samples",   default=24, type=int,
                   help="Number of test samples evaluated per model (default: 24).")
    p.add_argument("--features",      default="FULL",
                   help="Target HWFeature expression when `--hw-dir` is omitted (default: FULL).")
    p.add_argument("--hw-dir",        default=None, type=Path,
                   help="Hardware artifact directory (`hw_manifest.json` / `csr.csv`) for hardware/roofline config.")
    p.add_argument("--cache-dir",     default=None, type=Path,
                   help="Optional cache directory for real model artifacts and datasets.")
    p.add_argument("--mnist-dir",     default=None, type=Path,
                   help="Optional directory containing standard IDX MNIST files.")
    p.add_argument("--work-dir",      default=get_build_dir("bench_results"), type=Path,
                   help="Output directory for generated JSON telemetry and Markdown reports.")
    p.add_argument("--out-json",      default=None, type=Path, help="Optional explicit JSON output path.")
    p.add_argument("--out-md",        default=None, type=Path, help="Optional explicit Markdown report output path.")
    return p


def main(argv: list[str] | None = None) -> int:
    args     = build_arg_parser().parse_args(argv)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "models":
        from litenpu.bench.runners import run_benchmark_suite, write_benchmark_reports

        backends  = [b.strip() for b in args.backends.split(",") if b.strip()]
        levels    = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
        model_ids = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        hw_dir    = args.hw_dir.resolve() if args.hw_dir is not None else None

        rep = run_benchmark_suite(
            work_dir     = work_dir,
            backends     = backends,
            levels       = levels,
            model_ids    = model_ids,
            num_samples  = args.num_samples,
            hw_dir       = hw_dir,
            features     = args.features,
            cache_dir    = args.cache_dir.resolve() if args.cache_dir is not None else None,
            mnist_dir    = args.mnist_dir.resolve() if args.mnist_dir is not None else None,
        )
        paths = write_benchmark_reports(rep, work_dir, stem=f"{args.suite}_report")
        if args.out_json is not None:
            args.out_json.resolve().write_text(Path(paths["json_path"]).read_text(encoding="utf-8"), encoding="utf-8")
        if args.out_md is not None:
            args.out_md.resolve().write_text(Path(paths["md_path"]).read_text(encoding="utf-8"), encoding="utf-8")
        print(Path(paths["md_path"]).read_text(encoding="utf-8"))
        return 0 if rep["all_0ulp_exact"] else 1

    # Offline static roofline / workload analysis:
    if args.hw_dir is not None:
        from litenpu.deploy.transport import parse_soc_metadata

        meta      = parse_soc_metadata(args.hw_dir.resolve())
        hw_cfg    = meta["hw_config"]
        sys_clk   = int(meta["sys_clk_freq"])
        npu_clk   = int(meta["npu_clk_freq"])
    else:
        hw_cfg    = HardwareConfig(features=args.features)
        sys_clk   = 100_000_000
        npu_clk   = None

    report = run_roofline_suite(hw_cfg=hw_cfg, sys_clk_freq=sys_clk, npu_clk_freq=npu_clk)
    json_out = (args.out_json or (work_dir / "roofline_report.json")).resolve()
    md_out   = (args.out_md   or (work_dir / "roofline_report.md")).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = render_roofline_markdown_report(report)
    md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"\n[SAVED] JSON -> {json_out}")
    print(f"[SAVED] Markdown -> {md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
