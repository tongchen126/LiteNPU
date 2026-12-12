#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""JSON and GitHub-Flavored Markdown report formatters for `litenpu.bench.runners`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from litenpu.common import HWFeature


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format a unified Accuracy + Performance benchmark report into GitHub-Flavored Markdown."""
    hw = report.get("hw_config", {})
    feat_expr = hw.get("features") or HWFeature.format_expr(int(hw.get("feature_mask", 0)))
    lines = [
        "# LiteNPU Cross-Platform Accuracy & Performance Benchmark Report",
        "",
        f"- **Hardware Config**: `TM={hw.get('tile_m')} TN={hw.get('tile_n')} TK={hw.get('tile_k')} "
        f"SIMD_K={hw.get('simd_k')} LANES_N={hw.get('lanes_n')} DW={hw.get('dma_bus_width')}b` "
        f"| **Features**: `{feat_expr}` (`0x{int(hw.get('feature_mask', 0)):02x}`)",
        f"- **System Clock**: `{report.get('sys_clk_freq', 100_000_000) / 1e6:.1f} MHz` "
        f"| **NPU Clock**: `{report.get('npu_clk_freq', report.get('sys_clk_freq', 100_000_000)) / 1e6:.2f} MHz`",
        f"- **Backends Evaluated**: `{', '.join(report.get('backends', []))}`",
        f"- **Samples per Model**: `{report.get('num_samples', 0)}`",
        f"- **0-ULP Cross-Backend Parity**: `{'PASS' if report.get('all_0ulp_exact', False) else 'FAIL'}` "
        f"(`{report.get('total_mismatches', 0)}` mismatched bytes / `{report.get('total_checked_bytes', 0)}` checked)",
        "",
        "## 1. Quantized Task Accuracy & FP32 Fidelity (Levels 1–3)",
        "",
        "| Level | Model ID | Family | Prec | Metric | FP32 Ref | Quantized | Agree vs FP32 | Cosine vs FP32 | MaxDiff | Pkg (KiB) | Arena (KiB) |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in report.get("models", []):
        acc = m.get("accuracy", {})
        lines.append(
            f"| L{m['level']} | `{m['model_id']}` | {m['family']} | `{m['precision']}` | "
            f"`{acc.get('metric_name', 'top1')}` | "
            f"{100.0 * float(acc.get('fp32_top1_or_iou', 0.0)):.2f}% | "
            f"**{100.0 * float(acc.get('quant_top1_or_iou', 0.0)):.2f}%** | "
            f"{100.0 * float(acc.get('agreement_vs_fp32', 0.0)):.2f}% | "
            f"{float(acc.get('cosine_vs_fp32', 0.0)):.5f} | "
            f"{float(acc.get('max_abs_dequant_diff', 0.0)):.4f} | "
            f"{m['pkg_bytes'] / 1024.0:.1f} | {m['arena_bytes'] / 1024.0:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Backend Execution, Cycle Breakdown & Roofline Telemetry",
        "",
        "| Model ID | Backend | Mode | 0-ULP | Tiles | E2E (ms) | HW (ms) | MMIO% | Stall% | E2E GOPS | HW Pad GOPS | Roofline% | Throughput |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for m in report.get("models", []):
        for b_key, b_res in m.get("backend_runs", {}).items():
            ulp_str = "PASS" if int(b_res.get("ulp_mismatches", 0)) == 0 else f"FAIL({b_res.get('ulp_mismatches')})"
            tput    = b_res.get("throughput_label", "-")
            lines.append(
                f"| `{m['model_id']}` | `{b_res.get('backend', b_key)}` | `{b_res.get('dispatch_mode', 'n/a')}` | "
                f"{ulp_str} | {b_res.get('tile_dispatches', '-')} | "
                f"{b_res.get('e2e_ms', 0.0):.3f} | {b_res.get('hw_ms', 0.0):.3f} | "
                f"{b_res.get('mmio_pct', 0.0):.1f}% | {b_res.get('stall_pct', 0.0):.1f}% | "
                f"{b_res.get('e2e_logical_gops', 0.0):.3f} | {b_res.get('hw_padded_gops', 0.0):.3f} | "
                f"{b_res.get('hw_roofline_util_pct', 0.0):.1f}% | {tput} |"
            )

    ab_rows = report.get("cmd_ring_ab", [])
    if ab_rows:
        lines.extend([
            "",
            "## 3. Command-Ring (`P0-3`) ON vs Legacy Single-Tile CSR OFF Comparison",
            "",
            "| Workload / Model | Ring ON E2E (cyc) | Ring OFF E2E (cyc) | E2E Speedup | Ring ON MMIO% | Ring OFF MMIO% |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in ab_rows:
            lines.append(
                f"| `{row['workload']}` | {row['ring_on_e2e_cycles']:.1f} | "
                f"{row['ring_off_e2e_cycles']:.1f} | **{row['e2e_speedup_x']:.2f}x** | "
                f"{row['ring_on_mmio_pct']:.1f}% | {row['ring_off_mmio_pct']:.1f}% |"
            )

    lines.append("")
    return "\n".join(lines)


def write_benchmark_reports(
    report: dict[str, Any],
    output_dir: Path | str,
    stem: str = "benchmark_report",
) -> dict[str, str]:
    """Write both `<stem>.json` and `<stem>.md` into `output_dir` and return their paths."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path   = out_dir / f"{stem}.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_benchmark_markdown(report), encoding="utf-8")
    return {
        "json_path": str(json_path),
        "md_path":   str(md_path),
    }
