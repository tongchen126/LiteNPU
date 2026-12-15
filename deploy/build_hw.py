#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# File 1 (`deploy/build_hw.py`): Universal Board Bitstream, ROM BIOS & Scheduler Firmware Builder.
#
# Decoupled from board target definitions: invokes any LiteX target `.py` script in a subprocess
# (or consumes an existing `--soc-dir`) and packages the generic, model-agnostic board artifacts
# (`fpga.bit`, `bios.bin`, `litenpu_scheduler_fw.bin`, `csr.csv`, `hw_manifest.json`) used across
# all LiteNPU deployments on that board.
#
# NOTE: The legacy scheduler firmware build path (`litenpu.deploy.legacy_lxsl`) is LEGACY/DEPRECATED
# and kept only as a transitional compatibility path until the unified driver/common firmware
# flow replaces it.
#

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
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

from litenpu.common import HWFeature, SchedDebugLevel, get_tool_env, load_hw_config_from_dir, read_board_constant
from litenpu.deploy.legacy_lxsl import build_scheduler_firmware  # LEGACY/DEPRECATED transitional helper
from litenpu.deploy.transport import format_debug_commands, parse_soc_metadata


def _copy_if_different(src: str | Path | None, dst: Path) -> str | None:
    if src is None:
        return None
    src_p = Path(src).resolve()
    dst_p = dst.resolve()
    if not src_p.is_file():
        return None
    if src_p != dst_p:
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
    return str(dst_p)


def build_board_hardware(
    *,
    output_dir: Path | str,
    target_script: Path | str | None = None,
    soc_dir: Path | str | None = None,
    features: HWFeature | str | int | None = None,
    npu_clk_freq: float | int | None = None,
    onchip_arena_kb: int | None = None,
    target_args: list[str] | None = None,
    compile_gateware: bool = True,
    reuse_bitstream: bool = False,
    sched_debug: SchedDebugLevel | int | str = SchedDebugLevel.INFO,
    extra_cflags: str = "",
    print_hints: bool = True,
) -> dict:
    """Build or collect board bitstream, LiteX BIOS, and legacy `litenpu_scheduler_fw.bin` into `output_dir`.

    The persistent legacy scheduler firmware artifact (`litenpu.deploy.legacy_lxsl`) is retained transitionally (deprecated).
    """
    dbg_level    = SchedDebugLevel.parse(sched_debug)
    parsed_feats = HWFeature.parse(features) if features is not None else None
    out_dir      = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if soc_dir is not None and target_script is None:
        soc_build_dir = Path(soc_dir).resolve()
        if not (soc_build_dir / "csr.csv").is_file():
            raise FileNotFoundError(f"`--soc-dir` missing csr.csv: {soc_build_dir}")
    elif target_script is None:
        raise ValueError("Must provide either `target_script` (`--target`) or `soc_dir` (`--soc-dir`).")
    else:
        resolved_target = Path(target_script).resolve()
        if not resolved_target.is_file():
            raise FileNotFoundError(f"Board target script not found: {resolved_target}")

        soc_build_dir = Path(soc_dir).resolve() if soc_dir is not None else (out_dir / "soc")
        existing_bits = (
            sorted((soc_build_dir / "gateware").glob("*.bit"))
            if (soc_build_dir / "gateware").is_dir() else []
        )
        skip_run = reuse_bitstream and bool(existing_bits) and (soc_build_dir / "csr.csv").is_file()

        if not skip_run:
            env = get_tool_env(include_vivado=compile_gateware)

            extra_target_args = list(target_args or [])
            if parsed_feats is not None and not any(
                a == "--features" or a.startswith("--features=") for a in extra_target_args
            ):
                extra_target_args = [f"--features={HWFeature.format_expr(parsed_feats)}", *extra_target_args]
            if npu_clk_freq is not None and not any(
                a == "--npu-clk-freq" or a.startswith("--npu-clk-freq=") for a in extra_target_args
            ):
                extra_target_args = [f"--npu-clk-freq={int(round(float(npu_clk_freq)))}", *extra_target_args]
            if onchip_arena_kb is not None and not any(
                a == "--onchip-arena-kb" or a.startswith("--onchip-arena-kb=") for a in extra_target_args
            ):
                extra_target_args = [f"--onchip-arena-kb={int(onchip_arena_kb)}", *extra_target_args]

            cmd = [
                sys.executable,
                str(resolved_target),
                "--build",
                *(["--no-compile-gateware"] if not compile_gateware else []),
                "--output-dir",
                str(soc_build_dir),
                *extra_target_args,
            ]
            subprocess.run(cmd, env=env, check=True)

    # LEGACY/DEPRECATED legacy scheduler firmware build (`litenpu.deploy.legacy_lxsl` transitional path).
    fw_res = build_scheduler_firmware(
        soc_build_dir = soc_build_dir,
        output_dir    = out_dir / "firmware",
        sched_debug   = dbg_level,
        extra_cflags  = extra_cflags,
    )
    _copy_if_different(fw_res["bin_path"], out_dir / "litenpu_scheduler_fw.bin")
    _copy_if_different(fw_res["elf_path"], out_dir / "litenpu_scheduler_fw.elf")

    meta   = parse_soc_metadata(soc_build_dir)
    hw_cfg = load_hw_config_from_dir(soc_build_dir)

    csr_dst  = _copy_if_different(meta["csr_csv_path"],       out_dir / "csr.csv")
    bit_dst  = _copy_if_different(meta["bitstream_path"],     out_dir / "fpga.bit")
    spi_dst  = _copy_if_different(meta["spi_bitstream_path"], out_dir / "fpga.bin")
    bios_dst = _copy_if_different(meta["bios_bin_path"],      out_dir / "bios.bin")
    if (soc_build_dir / "build_info.json").is_file():
        _copy_if_different(soc_build_dir / "build_info.json", out_dir / "build_info.json")

    # Board-exported `openFPGALoader` cable (`LITENPU_JTAG_CABLE` -> `csr.csv` `litenpu_jtag_cable`).
    jtag_cable = read_board_constant(soc_build_dir, "litenpu_jtag_cable")

    hw_manifest = {
        "version":            1,
        "output_dir":         str(out_dir),
        "soc_dir":            str(soc_build_dir),
        "platform_name":      meta["platform_name"],
        "device":             meta["device"],
        "sys_clk_freq":       meta["sys_clk_freq"],
        "npu_clk_freq":       meta["npu_clk_freq"],
        "clock_domain":       meta["clock_domain"],
        "dma_mode":           meta["dma_mode"],
        "main_ram_base":      meta["main_ram_base"],
        "main_ram_size":      meta["main_ram_size"],
        "jtag_cable":         str(jtag_cable) if jtag_cable not in (None, "") else None,
        "hw_config": {
            "abi_version":            hw_cfg.abi_version,
            "tile_m":                 hw_cfg.tile_m,
            "tile_n":                 hw_cfg.tile_n,
            "tile_k":                 hw_cfg.tile_k,
            "simd_k":                 hw_cfg.simd_k,
            "lanes_n":                hw_cfg.lanes_n,
            "dma_bus_width":          hw_cfg.dma_bus_width,
            "num_engines":            hw_cfg.num_engines,
            "features":               hw_cfg.features_expr,
            "feature_mask":           hw_cfg.feature_mask,
            "dtype_mask":             hw_cfg.dtype_mask,
            "sp_linebuf_bytes":       hw_cfg.sp_linebuf_bytes,
            "pw_chunk_bytes":         hw_cfg.pw_chunk_bytes,
            "onchip_arena_bytes":     hw_cfg.onchip_arena_bytes,
            "onchip_arena_kb":        hw_cfg.onchip_arena_kb,
            "phys_addr_width":        hw_cfg.phys_addr_width,
            "mem_is_device_local":    hw_cfg.mem_is_device_local,
            "vram_bytes":             hw_cfg.vram_bytes,
            "dma_phys_offset":        hw_cfg.dma_phys_offset,
            "cmdq_fifo_depth":        hw_cfg.cmdq_fifo_depth,
            "max_ring_order":         hw_cfg.max_ring_order,
            "w4_dsp_lanes":           hw_cfg.w4_dsp_lanes,
            "small_ram_style":        hw_cfg.small_ram_style,
            "norm_max_row_bytes":     hw_cfg.norm_max_row_bytes,
            "resize_max_pixel_bytes": hw_cfg.resize_max_pixel_bytes,
        },
        "files": {
            "csr_csv":          csr_dst,
            "bitstream":        bit_dst,
            "spi_bitstream":    spi_dst,
            "bios_bin":         bios_dst,
            "scheduler_fw_bin": str(out_dir / "litenpu_scheduler_fw.bin"),
            "scheduler_fw_elf": str(out_dir / "litenpu_scheduler_fw.elf"),
        },
        "scheduler_fw_bytes": fw_res["bin_bytes"],
        "sched_debug":        int(dbg_level),
        "sched_debug_macro":  dbg_level.c_macro_name,
    }
    (out_dir / "hw_manifest.json").write_text(json.dumps(hw_manifest, indent=2) + "\n", encoding="utf-8")

    if print_hints:
        dbg_desc = {
            SchedDebugLevel.SILENT:  f"{dbg_level.c_macro_name} ({int(dbg_level)}: silent)",
            SchedDebugLevel.INFO:    f"{dbg_level.c_macro_name} ({int(dbg_level)}: stage + perf)",
            SchedDebugLevel.PROFILE: f"{dbg_level.c_macro_name} ({int(dbg_level)}: per-layer profiler)",
        }[dbg_level]
        print("=" * 80)
        print(f"LiteNPU Board Hardware Artifacts Ready: {out_dir}")
        print("=" * 80)
        print(f"  Platform      : {hw_manifest['platform_name']} ({hw_manifest['device'] or 'generic'})")
        print(
            f"  Sys Clock     : {hw_manifest['sys_clk_freq'] / 1e6:.1f} MHz  |  "
            f"NPU Clock: {hw_manifest['npu_clk_freq'] / 1e6:.2f} MHz ({hw_manifest['clock_domain']})  |  "
            f"DMA: {hw_manifest['dma_mode']} ({hw_cfg.dma_bus_width}-bit)  |  OnChip: {hw_cfg.onchip_arena_kb} KiB"
        )
        print(f"  JTAG Cable    : {hw_manifest['jtag_cable'] or '(not exported; pass --cable explicitly)'}")
        print(f"  Tile Config   : TM={hw_cfg.tile_m}, TN={hw_cfg.tile_n}, TK={hw_cfg.tile_k}, SIMD_K={hw_cfg.simd_k}, LANES_N={hw_cfg.lanes_n} | Features={hw_cfg.features_expr} (0x{hw_cfg.feature_mask:02x})")
        print(f"  Bitstream     : {bit_dst or '(not compiled; --no-compile-gateware)'}")
        print(f"  ROM BIOS      : {bios_dst or '(none)'}")
        print(f"  Scheduler FW  : {out_dir / 'litenpu_scheduler_fw.bin'} ({fw_res['bin_bytes']} bytes, debug={dbg_desc})")
        print("-" * 80)
        print("Next Steps:")
        print(
            format_debug_commands(
                out_dir,
                has_bitstream = bit_dst is not None,
                is_bundle     = False,
            )
        )
        print("=" * 80)

    return hw_manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Build generic board bitstream, LiteX BIOS, and LiteNPU RV32 scheduler firmware (`hw_manifest.json`).",
    )
    p.add_argument("--target",              default=None, type=Path,                help="Board SoC target `.py` script (required unless `--soc-dir` is given).")
    p.add_argument("--soc-dir",             default=None, type=Path,                help="Existing LiteX SoC `--output-dir` to package without re-running target script.")
    p.add_argument("--output-dir",          required=True, type=Path,               help="Destination hardware artifacts directory.")
    p.add_argument("--features",            default="CNN", type=str,                help="LiteNPU `HWFeature` expression forwarded to target build (default: 'CNN').")
    p.add_argument("--npu-clk-freq",        default=None, type=float,               help="Optional independent TileEngine clock frequency in Hz forwarded to target build.")
    p.add_argument("--onchip-arena-kb",     default=None, type=int,                 help="Optional on-chip Block-RAM scratchpad capacity in KiB forwarded to target build.")
    p.add_argument("--no-compile-gateware", action="store_true",                    help="Elaborate SoC + compile BIOS & scheduler FW without running Vivado synthesis.")
    p.add_argument("--reuse-bitstream",     action="store_true",                    help="Skip re-running target script if `<soc-dir>/gateware/*.bit` already exists.")
    p.add_argument("--sched-debug",         default=SchedDebugLevel.INFO, type=SchedDebugLevel.parse,
                   choices=list(SchedDebugLevel), metavar="{0,1,2,silent,info,profile}",
                   help="Scheduler debug macro `LITENPU_SCHED_DEBUG` (silent/0, info/1 [default], profile/2).")
    p.add_argument("--extra-cflags",        default="",                             help="Optional extra C compiler flags for `litenpu_scheduler_fw.bin`.")
    p.add_argument("--quiet",               action="store_true",                    help="Suppress next-step command banner.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args, remainder = parser.parse_known_args(argv)
    if remainder and remainder[0] == "--":
        remainder = remainder[1:]
    if args.target is None and args.soc_dir is None:
        parser.error("Must specify either `--target <board_target.py>` or `--soc-dir <litex_soc_dir>`.")

    build_board_hardware(
        output_dir       = args.output_dir,
        target_script    = args.target,
        soc_dir          = args.soc_dir,
        features         = args.features if args.soc_dir is None or args.target is not None else None,
        npu_clk_freq     = args.npu_clk_freq,
        onchip_arena_kb  = args.onchip_arena_kb,
        target_args      = remainder,
        compile_gateware = not args.no_compile_gateware,
        reuse_bitstream  = args.reuse_bitstream,
        sched_debug      = args.sched_debug,
        extra_cflags     = args.extra_cflags,
        print_hints      = not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
