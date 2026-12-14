#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""CLI entrypoint for `litenpu.bench.runners`: Multi-Level Accuracy & Performance Benchmark Suite."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

_LITENPU_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_LITENPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", _LITENPU_ROOT / "__init__.py", submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.bench.models import DEFAULT_BENCH_CACHE_DIR, list_zoo_models
from litenpu.bench.runners.reporter import write_benchmark_reports
from litenpu.bench.runners.runner import run_benchmark_suite
from litenpu.common import get_build_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LiteNPU Cross-Platform Multi-Level Real Model Accuracy & Performance Runner."
    )
    parser.add_argument(
        "--backends", default="emulator,c_sw",
        help="Comma-separated backends to run: emulator, c_sw, fpga (default: emulator,c_sw).",
    )
    parser.add_argument(
        "--levels", default="1,2,3",
        help="Comma-separated model complexity levels to run: 1, 2, 3 (default: 1,2,3).",
    )
    parser.add_argument(
        "--models", default=None,
        help="Optional comma-separated model_id filter (e.g. l1_mnist_lenet_int8,l3_tinyllm_w4a8_grp).",
    )
    parser.add_argument(
        "--list-models", action="store_true",
        help="Print available Level 1–3 benchmark models and exit.",
    )
    parser.add_argument(
        "--num-samples", type=int, default=24,
        help="Number of test samples evaluated per model (default: 24).",
    )
    parser.add_argument(
        "--features", default="FULL",
        help="Target HWFeature expression when --hw-dir is omitted (default: FULL).",
    )
    parser.add_argument(
        "--hw-dir", default=None,
        help="Path to LiteNPU board hardware directory (`hw_manifest.json` / `csr.csv`). Required for `fpga`.",
    )
    parser.add_argument(
        "--output-dir", default=str(get_build_dir("bench_run")),
        help="Output directory for JSON/Markdown reports and temporary bundles.",
    )
    parser.add_argument(
        "--cache-dir", default=str(DEFAULT_BENCH_CACHE_DIR),
        help="Deterministic cache directory for trained ONNX models & datasets.",
    )
    parser.add_argument(
        "--mnist-dir", default=None,
        help="Optional directory containing standard IDX MNIST files.",
    )
    parser.add_argument(
        "--compare-cmd-ring", action="store_true",
        help="Run CommandRing ON vs Legacy Single-Tile CSR OFF A/B dispatch comparison.",
    )
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Serial UART device for FPGA mode.")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baudrate (default: 115200).")
    parser.add_argument("--cable", default=None, help="openFPGALoader cable for --load (default: from the build's hw_manifest.json / csr.csv).")
    parser.add_argument("--load", action="store_true", help="Load bitstream into volatile SRAM before running.")
    parser.add_argument("--echo-uart", action="store_true", help="Echo FPGA serial log to stdout.")

    args = parser.parse_args(argv)
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]

    if args.list_models:
        for m in list_zoo_models(levels=levels):
            print(f"[L{m['level']}] {m['model_id']:24s} ({m['precision']:4s}) : {m['description']}")
        return 0

    backends  = [b.strip() for b in args.backends.split(",") if b.strip()]
    model_ids = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None

    report = run_benchmark_suite(
        work_dir         = args.output_dir,
        backends         = backends,
        levels           = levels,
        model_ids        = model_ids,
        num_samples      = args.num_samples,
        hw_dir           = args.hw_dir,
        features         = args.features,
        cache_dir        = args.cache_dir,
        mnist_dir        = args.mnist_dir,
        compare_cmd_ring = args.compare_cmd_ring,
        port             = args.port,
        baud             = args.baud,
        cable            = args.cable,
        load_bitstream   = args.load,
        echo_uart        = args.echo_uart,
    )
    paths = write_benchmark_reports(report, args.output_dir)

    print(f"[BENCH] Completed {len(report['models'])} models across backends={backends}")
    print(f"[BENCH] 0-ULP Parity : {'PASS' if report['all_0ulp_exact'] else 'FAIL'} "
          f"({report['total_mismatches']} mismatches / {report['total_checked_bytes']} bytes)")
    print(f"[BENCH] JSON Report  : {paths['json_path']}")
    print(f"[BENCH] MD Report    : {paths['md_path']}")
    return 0 if report["all_0ulp_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
