#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Compile a quantized ONNX model (or built-in MNIST INT8 QDQ CNN) and golden
# `"LNSM"` verification vectors, then run `demo_pcie_linux` against the target
# device (`npu://`, or opt-in host `mock://`).
#

from __future__ import annotations

import argparse
import csv
import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np

_SCRIPT_DIR   = Path(__file__).resolve().parent
_LITENPU_ROOT = _SCRIPT_DIR.parents[1]
_LITEX_PARENT = _LITENPU_ROOT.parent

if str(_LITEX_PARENT) not in sys.path:
    sys.path.insert(0, str(_LITEX_PARENT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        str(_LITENPU_ROOT / "__init__.py"),
        submodule_search_locations=[str(_LITENPU_ROOT)],
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litenpu.compiler.packer import compile_onnx_to_package, parse_package
from litenpu.demo.riscv_linux.prepare_model_bundle import (
    LNSM_MAGIC,
    LNSM_VERSION,
    _gen_deterministic_tensor,
    _pad64,
    _resolve_io_descs,
)

DEFAULT_NPU_CLK_HZ = 125_000_000.0

_HW_INFO_ABI_VERSION = 1
_HW_INFO_SIZE = 176
_HW_INFO_FLAG_CLOCKS_VALID = 1 << 0


class LitenpuHwInfo(ctypes.Structure):
    """`litenpu_hw_info_t` (176 bytes, frozen public ABI from `litenpu_hw_info.h`)."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("info_flags", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("hw_abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("cmdq_fifo_depth", ctypes.c_uint32),
        ("max_ring_order", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint32),
        ("phys_addr_bits", ctypes.c_uint32),
        ("hw_config_id", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32 * 2),
        ("sys_clk_hz", ctypes.c_uint64),
        ("npu_clk_hz", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("onchip_per_core_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("mem_total_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 5),
    ]


# Hardware Config & Clock Discovery ----------------------------------------------------------------

def _find_csr_csv(path: Path) -> Path | None:
    if path.is_file() and path.name.lower().endswith(".csv"):
        return path
    if path.is_dir():
        for cand in (path / "csr.csv", path / "soc" / "csr.csv"):
            if cand.is_file():
                return cand
    return None


def _read_npu_clk_freq_from_csr(path: Path | None) -> float:
    if path is None:
        return DEFAULT_NPU_CLK_HZ
    csr_path = _find_csr_csv(path)
    if csr_path is None:
        return DEFAULT_NPU_CLK_HZ

    constants: dict[str, str] = {}
    with csr_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(line for line in f if line.strip() and not line.startswith("#"))
        for row in reader:
            if len(row) >= 3 and row[0].strip() == "constant":
                constants[row[1].strip().lower()] = row[2].strip()

    for key in ("litenpu_npu_clk_freq", "config_clock_frequency"):
        raw = constants.get(key)
        if raw is not None:
            try:
                hz = float(int(raw, 0))
            except ValueError:
                try:
                    hz = float(raw)
                except ValueError:
                    continue
            if hz > 0.0:
                return hz
    return DEFAULT_NPU_CLK_HZ


def _resolve_hw_and_freq(csr_arg: Path | None) -> tuple[HardwareConfig, float, str]:
    if csr_arg is not None:
        if not csr_arg.exists():
            raise FileNotFoundError(f"--csr-csv path does not exist: {csr_arg}")
        hw_cfg = load_hw_config_from_dir(csr_arg)
        npu_hz = _read_npu_clk_freq_from_csr(csr_arg)
        return hw_cfg, npu_hz, f"explicit:{csr_arg}"

    candidates = (
        get_build_dir("demo_pcie_linux", "csr.csv"),
        get_build_dir("pcie_prod_cnn_125m", "csr.csv"),
    )
    for cand in candidates:
        if cand.is_file():
            hw_cfg = load_hw_config_from_dir(cand)
            npu_hz = _read_npu_clk_freq_from_csr(cand)
            return hw_cfg, npu_hz, f"auto:{cand}"

    hw_cfg = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536)
    return hw_cfg, DEFAULT_NPU_CLK_HZ, "fallback:CNN(onchip=64KiB,125MHz)"


def _find_runtime_library(bin_dir: Path) -> Path | None:
    candidates = (
        bin_dir / "liblitenpu.so",
        get_build_dir("demo_pcie_linux", "liblitenpu.so"),
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _query_runtime_hw_clocks(uri: str, bin_dir: Path) -> tuple[float | None, float | None, str]:
    """Query `litenpu_get_hw_info()` via ctypes; return (npu_hz, sys_hz, status)."""
    if ctypes.sizeof(LitenpuHwInfo) != _HW_INFO_SIZE:
        return None, None, "ctypes hw_info size mismatch"
    lib_path = _find_runtime_library(bin_dir)
    if lib_path is None:
        return None, None, "liblitenpu.so not found"
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        return None, None, f"lib load failed: {exc}"
    try:
        open_fn = lib.litenpu_open_uri
        get_fn = lib.litenpu_get_hw_info
        close_fn = lib.litenpu_close
    except AttributeError:
        return None, None, "legacy liblitenpu.so (no litenpu_get_hw_info)"

    open_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    open_fn.restype = ctypes.c_int
    get_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(LitenpuHwInfo)]
    get_fn.restype = ctypes.c_int
    close_fn.argtypes = [ctypes.c_void_p]
    close_fn.restype = None

    dev = ctypes.c_void_p()
    try:
        rc = int(open_fn(uri.encode("utf-8"), None, ctypes.byref(dev)))
    except Exception as exc:  # noqa: BLE001 - runtime probe must never break offline compile
        return None, None, f"open exception: {exc}"
    if rc != 0 or not dev.value:
        if dev.value:
            close_fn(dev)
        return None, None, f"open failed rc={rc}"
    try:
        hw = LitenpuHwInfo()
        rc = int(get_fn(dev, ctypes.byref(hw)))
        if rc != 0:
            return None, None, f"hw_info failed rc={rc}"
        if hw.abi_version != _HW_INFO_ABI_VERSION or hw.struct_size != _HW_INFO_SIZE:
            return None, None, "hw_info ABI mismatch"
        if (hw.info_flags & _HW_INFO_FLAG_CLOCKS_VALID) == 0 or hw.npu_clk_hz == 0:
            return None, None, "clocks_valid=0"
        return float(hw.npu_clk_hz), float(hw.sys_clk_hz), "hw-info"
    except Exception as exc:  # noqa: BLE001
        return None, None, f"hw_info exception: {exc}"
    finally:
        try:
            close_fn(dev)
        except Exception:  # noqa: BLE001
            pass


def _resolve_runtime_npu_hz(
    uri: str,
    bin_dir: Path,
    offline_hz: float,
    cfg_src: str,
) -> tuple[float, str, bool]:
    """Return (npu_hz, source, inject_legacy_env).

    Priority: explicit valid `LITENPU_NPU_HZ` env override > runtime `litenpu_get_hw_info()`
    clock > offline csr.csv fallback passed via legacy env for old binaries/hardware.
    """
    raw = os.environ.get("LITENPU_NPU_HZ")
    if raw is not None and raw.strip() != "":
        try:
            env_hz = float(raw)
        except ValueError:
            env_hz = -1.0
        if math.isfinite(env_hz) and env_hz > 0.0:
            return env_hz, "env-override", False
        print(
            f"[run_onnx] WARN: invalid LITENPU_NPU_HZ='{raw}'; ignoring env override",
            file=sys.stderr,
        )

    hw_npu_hz, _hw_sys_hz, hw_status = _query_runtime_hw_clocks(uri, bin_dir)
    if hw_npu_hz is not None and hw_npu_hz > 0.0:
        return hw_npu_hz, "hw-info", False

    return offline_hz, f"legacy-env-fallback({cfg_src};{hw_status})", True


# Model Compilation & Golden Sample Bundling -------------------------------------------------------

def _ensure_default_mnist(cache_dir: Path, num_samples: int) -> tuple[Path, Path]:
    qdq_onnx   = cache_dir / "mnist_cnn_int8_qdq.onnx"
    golden_npz = cache_dir / "mnist_cnn_golden.npz"

    need_export = not (qdq_onnx.is_file() and golden_npz.is_file())
    if not need_export:
        with np.load(golden_npz) as gz:
            if int(gz["inputs_fp32"].shape[0]) < num_samples:
                need_export = True

    if need_export:
        from litenpu.bench.fixtures.mnist import build_and_export_mnist_demo

        rep = build_and_export_mnist_demo(
            output_dir           = str(cache_dir),
            arch                 = "cnn",
            n_train              = 600,
            n_test               = max(100, num_samples * 2),
            epochs               = 4,
            calib_samples        = 64,
            activation_symmetric = False,
            per_channel          = True,
            golden_samples       = max(32, num_samples),
            seed                 = 42,
        )
        qdq_onnx   = Path(rep["int8_qdq_onnx_path"])
        golden_npz = Path(rep["golden_npz_path"])

    return qdq_onnx, golden_npz


def _validate_precompiled_pkg(raw_pkg: bytes, hw_cfg: HardwareConfig) -> None:
    parsed = parse_package(raw_pkg)
    geom = parsed.hw_geometry
    if (int(geom.tile_m), int(geom.tile_n), int(geom.tile_k)) != (hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k):
        raise ValueError(
            f"Pre-compiled package tile ({geom.tile_m}, {geom.tile_n}, {geom.tile_k}) != "
            f"target hardware tile ({hw_cfg.tile_m}, {hw_cfg.tile_n}, {hw_cfg.tile_k})."
        )
    if int(geom.simd_k) != 0 and int(geom.simd_k) != hw_cfg.simd_k:
        raise ValueError(
            f"Pre-compiled package simd_k={geom.simd_k} != target hardware simd_k={hw_cfg.simd_k}."
        )
    req_feats = int(parsed.required_features)
    missing_feats = req_feats & ~int(hw_cfg.features)
    if missing_feats != 0:
        raise ValueError(
            f"Pre-compiled package requires features 0x{req_feats:02x}, "
            f"missing 0x{missing_feats:02x} on target (0x{int(hw_cfg.features):02x})."
        )
    required_onchip_bytes = int(parsed.plan_header.total_onchip_bytes)
    if required_onchip_bytes > int(hw_cfg.onchip_arena_bytes):
        raise ValueError(
            f"Pre-compiled package requires {required_onchip_bytes} B on-chip arena, "
            f"exceeding target {int(hw_cfg.onchip_arena_bytes)} B."
        )


def _prepare_pkg_and_samples(
    hw_cfg: HardwareConfig,
    work_dir: Path,
    model_path: Path,
    num_samples: int,
    *,
    golden_npz_path: Path | None = None,
) -> tuple[Path, Path, dict]:
    if num_samples <= 0:
        raise ValueError(f"--samples must be > 0, got {num_samples}.")

    src = model_path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Model file not found: {src}")

    work_dir.mkdir(parents=True, exist_ok=True)
    pkg_out     = work_dir / "model.pkg.bin"
    onnx_out    = work_dir / "model.onnx"
    samples_out = work_dir / "samples.bin"
    info_out    = work_dir / "model_info.json"

    compiled = None
    if src.name.endswith(".pkg.bin") or src.suffix.lower() == ".bin":
        pkg_bytes = src.read_bytes()
        _validate_precompiled_pkg(pkg_bytes, hw_cfg)
        if src != pkg_out.resolve():
            shutil.copyfile(src, pkg_out)
    else:
        if src != onnx_out.resolve():
            shutil.copyfile(src, onnx_out)
        compiled = compile_onnx_to_package(
            str(onnx_out),
            hw_config=hw_cfg,
            output_pkg_path=str(pkg_out),
        )
        pkg_bytes = compiled.pkg_bytes

    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    in_descs, out_descs = _resolve_io_descs(emu)
    num_in  = len(in_descs)
    num_out = len(out_descs)

    golden_x_fp32 = None
    if (
        golden_npz_path is not None
        and compiled is not None
        and num_in == 1
        and hasattr(compiled, "lowered")
    ):
        with np.load(golden_npz_path) as gz:
            x_fp32 = gz["inputs_fp32"]
        sample_q = quantize_input_nchw_to_nhwc(
            x_fp32[0:1],
            compiled.header.input_scale,
            compiled.header.input_zp,
            input_dtype=in_descs[0][1],
        ).reshape(-1)
        if int(sample_q.nbytes) == int(in_descs[0][0]):
            golden_x_fp32 = x_fp32

    buf = bytearray()
    buf += struct.pack(
        "<16I",
        LNSM_MAGIC,
        LNSM_VERSION,
        int(num_samples),
        num_in,
        num_out,
        *([0] * 11),
    )
    for bsz, dt, zp, _name in in_descs + out_descs:
        buf += struct.pack("<IIiI", int(bsz), int(dt), int(zp), 0)

    for s_idx in range(num_samples):
        if golden_x_fp32 is not None and compiled is not None:
            g_idx = s_idx % int(golden_x_fp32.shape[0])
            q_arr = quantize_input_nchw_to_nhwc(
                golden_x_fp32[g_idx : g_idx + 1],
                compiled.header.input_scale,
                compiled.header.input_zp,
                input_dtype=in_descs[0][1],
            ).reshape(-1)
            in_arrays = [np.ascontiguousarray(q_arr)]
        else:
            rng = np.random.default_rng(100 + s_idx)
            in_arrays = [
                _gen_deterministic_tensor(rng, bsz, dt)
                for bsz, dt, _zp, _name in in_descs
            ]

        if emu.io_bindings:
            in_map = {name: arr for (_, _, _, name), arr in zip(in_descs, in_arrays)}
            out_map = emu.run_multi(in_map)
            out_arrays = [out_map[name] for _, _, _, name in out_descs]
        else:
            out_arrays = [emu.run(in_arrays[0])]

        for arr in in_arrays:
            buf += _pad64(np.ascontiguousarray(arr).view(np.uint8).tobytes())
        for arr in out_arrays:
            buf += _pad64(np.ascontiguousarray(arr).view(np.uint8).tobytes())

    samples_out.write_bytes(bytes(buf))

    info = {
        "model_name":        src.stem,
        "features":          hw_cfg.features_expr,
        "required_features": HWFeature.format_expr(int(emu.pkg_header.required_features) & 0xFF),
        "num_samples":       int(num_samples),
        "num_inputs":        int(num_in),
        "num_outputs":       int(num_out),
        "num_layers":        int(len(emu.layers)),
        "pkg_bytes":         int(len(pkg_bytes)),
        "samples_bytes":     int(len(buf)),
        "arena_bytes":       int(emu.header.arena_bytes),
    }
    info_out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return pkg_out, samples_out, info


# CLI Entrypoint -----------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile an ONNX QDQ model (or default MNIST CNN) and run 0-ULP + GOPS "
            "verification via `demo_pcie_linux`."
        )
    )
    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="Input quantized .onnx model or precompiled .pkg.bin.",
    )
    src_group.add_argument(
        "--default-mnist",
        action="store_true",
        help="Compile and run the built-in quantized MNIST CNN (default if --onnx is omitted).",
    )
    parser.add_argument(
        "--csr-csv",
        type=Path,
        default=None,
        help=(
            "LiteX csr.csv (or SoC build dir) used for offline hardware-config compilation. "
            "Auto-detects build/demo_pcie_linux/csr.csv, then build/pcie_prod_cnn_125m/csr.csv, "
            "else falls back to CNN(64KiB). Runtime NPU clock is queried via "
            "litenpu_get_hw_info(); LITENPU_NPU_HZ is only an optional override or legacy fallback."
        ),
    )
    parser.add_argument("--uri", default="npu://", help="LiteNPU device URI (default: npu://).")
    parser.add_argument("--samples", type=int, default=4, help="Number of golden samples (default: 4).")
    parser.add_argument("--batch", type=int, default=None, help="Batch size forwarded to demo_pcie_linux.")
    parser.add_argument("--iters", type=int, default=None, help="Timed iterations forwarded to demo_pcie_linux.")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations forwarded to demo_pcie_linux.")
    parser.add_argument("--async", dest="use_async", action="store_true", help="Enable async pipelining.")
    parser.add_argument("--group-wait", action="store_true", help="Enable group-wait batch execution.")
    parser.add_argument("--user-buf", action="store_true", help="Use user-space buffers instead of zero-copy BOs.")
    parser.add_argument("--verify-only", action="store_true", help="Verify all samples 0-ULP and skip perf loop.")
    parser.add_argument("--perf-only", action="store_true", help="Skip per-iter ULP checks in timed loop.")
    parser.add_argument("--no-irq", action="store_true", help="Disable interrupt waiting (polling fallback).")
    parser.add_argument("--strict-hw", action="store_true", help="Reject models requiring CPU fallback.")
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force every layer onto CPU (LITENPU_FALLBACK_FORCE_CPU, no hardware jobs).",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=get_build_dir("demo_pcie_linux"),
        help="Directory containing `demo_pcie_linux` (default: build/demo_pcie_linux).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=get_build_dir("pcie_run_onnx"),
        help="Working directory for compiled model.pkg.bin & samples.bin (default: build/pcie_run_onnx).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.samples <= 0:
        print(f"Error: --samples must be > 0, got {args.samples}.", file=sys.stderr)
        return 2

    demo_bin = args.bin_dir / "demo_pcie_linux"
    if not demo_bin.is_file():
        print(
            f"Error: '{demo_bin}' not found. Build it with:\n"
            f"  make -C demo/pcie_linux driver apps",
            file=sys.stderr,
        )
        return 1

    hw_cfg, offline_npu_hz, cfg_src = _resolve_hw_and_freq(args.csr_csv)
    npu_hz, npu_hz_src, inject_legacy_env = _resolve_runtime_npu_hz(
        args.uri,
        args.bin_dir,
        offline_npu_hz,
        cfg_src,
    )

    golden_npz: Path | None = None
    if args.onnx is not None:
        model_path = args.onnx
    else:
        model_path, golden_npz = _ensure_default_mnist(
            args.work_dir / "_cached_mnist_cnn",
            args.samples,
        )

    pkg_out, samples_out, info = _prepare_pkg_and_samples(
        hw_cfg,
        args.work_dir,
        model_path,
        args.samples,
        golden_npz_path=golden_npz,
    )

    print(
        f"[run_onnx] cfg={cfg_src} tile={hw_cfg.tile_m}x{hw_cfg.tile_n}x{hw_cfg.tile_k} "
        f"features={hw_cfg.features_expr} npu_hz={int(round(npu_hz))} npu_hz_src={npu_hz_src} "
        f"model={info['model_name']} layers={info['num_layers']} pkg_bytes={info['pkg_bytes']} "
        f"samples={info['num_samples']} uri={args.uri}",
        flush=True,
    )

    cmd = [
        str(demo_bin),
        "--uri",
        args.uri,
        "--pkg",
        str(pkg_out),
        "--samples",
        str(samples_out),
    ]
    if args.batch is not None:
        cmd.extend(["--batch", str(args.batch)])
    if args.iters is not None:
        cmd.extend(["--iters", str(args.iters)])
    if args.warmup is not None:
        cmd.extend(["--warmup", str(args.warmup)])
    if args.use_async:
        cmd.append("--async")
    if args.group_wait:
        cmd.append("--group-wait")
    if args.user_buf:
        cmd.append("--user-buf")
    if args.verify_only:
        cmd.append("--verify-only")
    if args.perf_only:
        cmd.append("--perf-only")
    if args.no_irq:
        cmd.append("--no-irq")
    if args.strict_hw:
        cmd.append("--strict-hw")
    if args.cpu_only:
        cmd.append("--cpu-only")

    env = os.environ.copy()
    if inject_legacy_env:
        # Old binaries/hardware without CLOCKS_VALID hw_info fall back to csr.csv clock.
        env["LITENPU_NPU_HZ"] = str(int(round(npu_hz)))
    elif npu_hz_src == "env-override":
        # Normalize Python-valid floats (whitespace/underscores/exponents) to a plain
        # integer decimal string for child C `strtod()` parsing.
        env["LITENPU_NPU_HZ"] = str(int(round(npu_hz)))
    else:
        env.pop("LITENPU_NPU_HZ", None)

    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
