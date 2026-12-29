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
import os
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
from litenpu.compiler import capabilities as _capabilities
from litenpu.compiler import geometry as _geometry
from litenpu.compiler import plan_payload as _plan_payload
from litenpu.compiler.packer import (
    build_metadata_dict,
    compile_onnx_to_package,
    format_c_header,
)
from litenpu.compiler.compiler_diagnostics import (
    COMPILE_ERROR_EXIT_CODE,
    STRICT_HW_EXIT_CODE,
    StrictHWError,
    build_compile_diagnostics,
    diagnostics_to_json,
    write_diagnostics_json,
)


# CLI Error / Output Helpers -----------------------------------------------------------------------

def _print_error(
    reason_code: str,
    message: str,
    *,
    code: str | None = None,
    violations: list[dict] | None = None,
    strict_hw: bool = False,
) -> None:
    payload: dict = {
        "error": True,
        "reason_code": str(reason_code),
        "message": str(message),
        "strict_hw": bool(strict_hw),
    }
    if code is not None:
        payload["code"] = str(code)
    if violations is not None:
        payload["violations"] = violations
    print(json.dumps(payload, sort_keys=True, allow_nan=False), file=sys.stderr)


def _write_compiled_outputs(compiled, args) -> None:
    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "wb") as f:
            f.write(compiled.pkg_bytes)
    if args.c_header:
        hdr_dir = os.path.dirname(os.path.abspath(args.c_header))
        if hdr_dir:
            os.makedirs(hdr_dir, exist_ok=True)
        text = format_c_header(compiled.pkg_bytes, compiled, symbol_name=args.c_symbol)
        with open(args.c_header, "w", encoding="utf-8") as f:
            f.write(text)
    if args.meta_json:
        meta_dir = os.path.dirname(os.path.abspath(args.meta_json))
        if meta_dir:
            os.makedirs(meta_dir, exist_ok=True)
        meta = (
            compiled.metadata
            if compiled.metadata is not None
            else build_metadata_dict(compiled)
        )
        with open(args.meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, allow_nan=False)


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
    parser.add_argument("--diagnostics-json", default=None,             help="Optional deterministic schema-v1 compile diagnostics JSON sidecar path (counts only; no derived ratios).")
    parser.add_argument("--json-diagnostics", action="store_true",      help="Print deterministic schema-v1 compile diagnostics JSON to stdout instead of the metadata summary.")
    parser.add_argument("--strict-hw",     action="store_true",         help="Fail with deterministic nonzero exit if any layer is CPU fallback/non-HW or features/geometry/dtype/op are unsupported (no warning downgrade).")
    parser.add_argument("--tile-m",        default=None, type=int,      help="Hardware output tile rows (TM).")
    parser.add_argument("--tile-n",        default=None, type=int,      help="Hardware output tile cols/channels (TN).")
    parser.add_argument("--tile-k",        default=None, type=int,      help="Hardware reduction tile chunk (TK).")
    parser.add_argument("--simd-k",        default=None, type=int,      help="Hardware inner dot-product width (SIMD_K).")
    parser.add_argument("--lanes-n",       default=None, type=int,      help="Hardware parallel output channel lanes (LANES_N).")
    parser.add_argument("--dma-bus-width", default=None, type=int, choices=[32, 64, 128, 256], help="DMA data bus width in bits.")
    parser.add_argument("--num-engines",   default=None, type=int,      help="Number of hardware tile engine instances.")
    parser.add_argument("--onchip-arena-kb", default=None, type=int,    help="Optional per-core on-chip BRAM scratchpad size override in KiB (0 disables ONCHIP).")
    parser.add_argument("--onchip-io-staging", default="off", choices=list(_plan_payload.ONCHIP_IO_STAGING_MODES), help="ADR-0026 graph-IO ONCHIP staging mode: 'off' (legacy default), 'auto' (M>1 single COPY_2D staging; M==1 gated to DDR), or 'force_m1' (opt-in M==1 staging).")
    parser.add_argument("--internal-tile-blocked", default="auto", choices=list(_plan_payload.INTERNAL_TILE_BLOCKED_MODES), help="ADR-0026 RW-3.1 internal pure-HW producer->consumer tile-blocked mode: 'auto' (default, M>1 internal roots use TILE_BLOCKED_OUT->TILE_BLOCKED_IN with 0 extra copy descriptors) or 'off' (row-major internal activations).")
    parser.add_argument("--state-inout",   action="append", default=None, metavar="IN=OUT", help="Optional v0 STATE_INOUT pair mapping an ONNX input tensor to an ONNX output tensor (`IN=OUT`; at most one pair).")
    parser.add_argument("--quiet",         action="store_true",         help="Suppress JSON summary on stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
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
        if args.onchip_arena_kb is not None:
            if args.onchip_arena_kb < 0:
                raise ValueError(
                    f"--onchip-arena-kb must be >= 0, got {args.onchip_arena_kb}."
                )
            overrides["onchip_arena_bytes"] = int(args.onchip_arena_kb) * 1024
        if args.features is not None:
            overrides["features"] = HWFeature.parse(args.features)
            overrides["supported_dtypes"] = None

        hw_cfg = dataclasses.replace(base_cfg, **overrides)
        _geometry.validate_geometry(hw_cfg)
    except (ValueError, TypeError) as exc:
        code = getattr(exc, "code", _capabilities.ERROR_CODE_HW_CAPS_MISMATCH)
        _print_error(
            str(code),
            str(exc),
            code=str(code),
            strict_hw=bool(args.strict_hw),
        )
        return COMPILE_ERROR_EXIT_CODE

    try:
        compiled = compile_onnx_to_package(
            onnx_path             = args.model,
            hw_config             = hw_cfg,
            output_pkg_path       = None if args.strict_hw else args.output,
            output_c_header_path  = None if args.strict_hw else args.c_header,
            output_meta_json_path = None if args.strict_hw else args.meta_json,
            c_symbol_name         = args.c_symbol,
            strict_hw             = bool(args.strict_hw),
            state_inout           = args.state_inout,
            onchip_io_staging     = args.onchip_io_staging,
            internal_tile_blocked = args.internal_tile_blocked,
        )
    except StrictHWError as exc:
        if args.diagnostics_json:
            write_diagnostics_json(exc.diagnostics, args.diagnostics_json)
        if args.json_diagnostics:
            print(diagnostics_to_json(exc.diagnostics))
        _print_error(
            exc.reason_code,
            str(exc),
            code=exc.code,
            violations=list(exc.violations),
            strict_hw=True,
        )
        return STRICT_HW_EXIT_CODE
    except (ValueError, OSError) as exc:
        code = getattr(exc, "code", None)
        if code is None:
            msg = str(exc)
            if isinstance(exc, OSError):
                code = "COMPILE_ERROR"
            elif "STATE_INOUT" in msg:
                code = "STATE_INOUT_INVALID"
            elif "unsupported OpType" in msg or "Cannot lower unsupported" in msg:
                code = _capabilities.ERROR_CODE_UNSUPPORTED_OP
            else:
                code = _capabilities.ERROR_CODE_HW_CAPS_MISMATCH
        _print_error(
            str(code),
            str(exc),
            code=str(code),
            strict_hw=bool(args.strict_hw),
        )
        return COMPILE_ERROR_EXIT_CODE

    try:
        diagnostics_obj = (
            compiled.diagnostics
            if compiled.diagnostics is not None
            else build_compile_diagnostics(
                compiled.graph_ir,
                compiled.lowered,
                hw_cfg,
                strict_hw=bool(args.strict_hw),
            )
        )
    except StrictHWError as exc:
        if args.diagnostics_json:
            write_diagnostics_json(exc.diagnostics, args.diagnostics_json)
        if args.json_diagnostics:
            print(diagnostics_to_json(exc.diagnostics))
        _print_error(
            exc.reason_code,
            str(exc),
            code=exc.code,
            violations=list(exc.violations),
            strict_hw=True,
        )
        return STRICT_HW_EXIT_CODE

    if args.diagnostics_json:
        write_diagnostics_json(diagnostics_obj, args.diagnostics_json)

    if args.strict_hw:
        _write_compiled_outputs(compiled, args)

    if args.json_diagnostics:
        print(diagnostics_to_json(diagnostics_obj))
    elif not args.quiet:
        summary = dict(
            compiled.metadata
            if compiled.metadata is not None
            else build_metadata_dict(compiled)
        )
        summary["output_pkg_path"] = compiled.pkg_path if compiled.pkg_path is not None else args.output
        if args.c_header:
            summary["output_c_header_path"] = args.c_header
        if args.meta_json:
            summary["output_meta_json_path"] = args.meta_json
        if args.diagnostics_json:
            summary["diagnostics_json_path"] = args.diagnostics_json
        print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
