#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Command-line interface (`compiler/cli.py`) for compiling ONNX QDQ/QLinear models to `litenpu_pkg.bin`."""

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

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

from litenpu.common import HWFeature, HardwareConfig, load_hw_config_from_dir
from litenpu.compiler.packer import build_metadata_dict, compile_onnx_to_package

# CLI Entry Point ----------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description = "Compile a quantized INT8/UINT8 ONNX model into a LiteNPU binary package (`litenpu_pkg.bin`).",
    )
    parser.add_argument("--model",         required=True,               help="Input quantized `.onnx` model path.")
    parser.add_argument("--output",        required=True,               help="Output binary package path (`litenpu_pkg.bin`).")
    parser.add_argument("--hw-dir",        default=None, type=Path,     help="Optional SoC / build_hw / bundle dir to auto-load HardwareConfig.")
    parser.add_argument("--features",      default=None, type=str,      help="Target `HWFeature` expression (default: 'CNN', or inherited from `--hw-dir`).")
    parser.add_argument("--c-header",      default=None,                help="Optional C99 header output path (`model_pkg.h`).")
    parser.add_argument("--c-symbol",      default="litenpu_model_pkg", help="C array symbol name when `--c-header` is set.")
    parser.add_argument("--meta-json",     default=None,                help="Optional JSON sidecar path with scales/offsets.")
    parser.add_argument("--tile-m",        default=None, type=int,      help="Hardware output tile rows (TM).")
    parser.add_argument("--tile-n",        default=None, type=int,      help="Hardware output tile cols/channels (TN).")
    parser.add_argument("--tile-k",        default=None, type=int,      help="Hardware reduction tile chunk (TK).")
    parser.add_argument("--simd-k",        default=None, type=int,      help="Hardware inner dot-product width (SIMD_K).")
    parser.add_argument("--lanes-n",       default=None, type=int,      help="Hardware parallel output channel lanes (LANES_N).")
    parser.add_argument("--dma-bus-width", default=None, type=int, choices=[32, 64, 128, 256], help="DMA data bus width in bits.")
    parser.add_argument("--num-engines",   default=None, type=int,      help="Number of hardware tile engine instances.")
    parser.add_argument("--quiet",         action="store_true",         help="Suppress JSON summary on stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_cfg = load_hw_config_from_dir(args.hw_dir) if args.hw_dir is not None else HardwareConfig()
    overrides = {}
    if args.tile_m is not None:
        overrides["tile_m"] = args.tile_m
    if args.tile_n is not None:
        overrides["tile_n"] = args.tile_n
    if args.tile_k is not None:
        overrides["tile_k"] = args.tile_k
    if args.simd_k is not None:
        overrides["simd_k"] = args.simd_k
    if args.lanes_n is not None:
        overrides["lanes_n"] = args.lanes_n
    if args.dma_bus_width is not None:
        overrides["dma_bus_width"] = args.dma_bus_width
    if args.num_engines is not None:
        overrides["num_engines"] = args.num_engines
    if args.features is not None:
        overrides["features"] = HWFeature.parse(args.features)
        overrides["supported_dtypes"] = None

    hw_cfg = dataclasses.replace(base_cfg, **overrides)
    hw_cfg.validate()
    compiled = compile_onnx_to_package(
        onnx_path             = args.model,
        hw_config             = hw_cfg,
        output_pkg_path       = args.output,
        output_c_header_path  = args.c_header,
        output_meta_json_path = args.meta_json,
        c_symbol_name         = args.c_symbol,
    )

    if not args.quiet:
        summary = build_metadata_dict(compiled.header, compiled.lowered, len(compiled.pkg_bytes))
        summary["output_pkg_path"] = compiled.pkg_path
        if compiled.c_header_path:
            summary["output_c_header_path"] = compiled.c_header_path
        if compiled.meta_json_path:
            summary["output_meta_json_path"] = compiled.meta_json_path
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
