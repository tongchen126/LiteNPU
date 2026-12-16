#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Build-time model package & DDR payload helper for `demo/baremetal`.

Subcommands:
  1. `gen-default --csr-csv <PATH> --out-header <PATH>`
     Builds a compact (< 16 KiB) quantized INT8 CNN or MLP `.pkg.bin` tailored
     to the exact `HardwareConfig` (`tile_m/n/k`, `simd_k`, `features`) read from
     `csr.csv`, evaluates 1 golden sample via `GoldenTileEmulator`, and emits
     `generated_default_pkg.h`.

  2. `compile-onnx --onnx <PATH> --csr-csv <PATH> --out-payload <PATH> [--out-pkg <PATH>]`
     Compiles a user-supplied quantized `.onnx` model (or validates an existing
     `.pkg.bin`) against `csr.csv` (using permissive lowering with automatic CPU
     fallback for unsupported ops), evaluates 1 golden sample via
     `GoldenTileEmulator`, and emits a 64B-aligned `model_payload.bin` blob
     (`struct demo_onnx_payload_hdr_t`, magic `0x4C4E4F58` `"LNOX"`).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import struct
import sys

# Repo Bootstrap -----------------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        _REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(_REPO_ROOT)],
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_MAGIC,
    DType,
    HWFeature,
    HardwareConfig,
    align_up,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compile_onnx_to_package, parse_package

DEMO_ONNX_PAYLOAD_MAGIC = 0x4C4E4F58  # "LNOX"
DEMO_ONNX_PAYLOAD_HDR_FMT = "<IIIIIIII32s"
DEMO_ONNX_PAYLOAD_HDR_SIZE = struct.calcsize(DEMO_ONNX_PAYLOAD_HDR_FMT)
assert DEMO_ONNX_PAYLOAD_HDR_SIZE == 64


# Compact Default Model Builders -------------------------------------------------------------------

def _build_default_cnn_onnx() -> onnx.ModelProto:
    """Build a tiny (< 4 KiB pkg) QDQ INT8 CNN: Conv3x3(8->8) + Relu + GAP + Gemm(8->8)."""
    rng = np.random.default_rng(101)
    in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 4, 4])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])

    w_conv = rng.integers(-32, 32, size=(8, 8, 3, 3), dtype=np.int8)
    b_conv = rng.integers(-64, 64, size=(8,), dtype=np.int32)
    w_mm = rng.integers(-32, 32, size=(8, 8), dtype=np.int8)
    b_mm = rng.integers(-64, 64, size=(8,), dtype=np.int32)

    inits = [
        numpy_helper.from_array(np.float32(0.02), "s_in"),
        numpy_helper.from_array(np.int8(-4), "zp_in"),
        numpy_helper.from_array(w_conv, "w_conv_q"),
        numpy_helper.from_array(np.full(8, 0.01, dtype=np.float32), "s_wc"),
        numpy_helper.from_array(np.zeros(8, dtype=np.int8), "zp_wc"),
        numpy_helper.from_array(b_conv, "b_conv_q"),
        numpy_helper.from_array(np.full(8, 0.02 * 0.01, dtype=np.float32), "s_bc"),
        numpy_helper.from_array(np.zeros(8, dtype=np.int32), "zp_bc"),
        numpy_helper.from_array(np.float32(0.03), "s_c1"),
        numpy_helper.from_array(np.int8(-128), "zp_c1"),
        numpy_helper.from_array(np.float32(0.03), "s_gap"),
        numpy_helper.from_array(np.int8(-128), "zp_gap"),
        numpy_helper.from_array(w_mm, "w_mm_q"),
        numpy_helper.from_array(np.float32(0.015), "s_wmm"),
        numpy_helper.from_array(np.int8(0), "zp_wmm"),
        numpy_helper.from_array(b_mm, "b_mm_q"),
        numpy_helper.from_array(np.float32(0.03 * 0.015), "s_bmm"),
        numpy_helper.from_array(np.int32(0), "zp_bmm"),
        numpy_helper.from_array(np.float32(0.04), "s_out"),
        numpy_helper.from_array(np.int8(2), "zp_out"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s_in", "zp_in"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "s_in", "zp_in"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w_conv_q", "s_wc", "zp_wc"], ["w_conv_dq"]),
        helper.make_node("DequantizeLinear", ["b_conv_q", "s_bc", "zp_bc"], ["b_conv_dq"]),
        helper.make_node(
            "Conv",
            ["x_dq", "w_conv_dq", "b_conv_dq"],
            ["c1_raw"],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            strides=[1, 1],
        ),
        helper.make_node("Relu", ["c1_raw"], ["c1_relu"]),
        helper.make_node("QuantizeLinear", ["c1_relu", "s_c1", "zp_c1"], ["c1_q"]),
        helper.make_node("DequantizeLinear", ["c1_q", "s_c1", "zp_c1"], ["c1_dq"]),
        helper.make_node("GlobalAveragePool", ["c1_dq"], ["gap_raw"]),
        helper.make_node("QuantizeLinear", ["gap_raw", "s_gap", "zp_gap"], ["gap_q"]),
        helper.make_node("DequantizeLinear", ["gap_q", "s_gap", "zp_gap"], ["gap_dq"]),
        helper.make_node("Flatten", ["gap_dq"], ["flat"], axis=1),
        helper.make_node("DequantizeLinear", ["w_mm_q", "s_wmm", "zp_wmm"], ["w_mm_dq"]),
        helper.make_node("DequantizeLinear", ["b_mm_q", "s_bmm", "zp_bmm"], ["b_mm_dq"]),
        helper.make_node("MatMul", ["flat", "w_mm_dq"], ["mm_raw"]),
        helper.make_node("Add", ["mm_raw", "b_mm_dq"], ["mm_bias"]),
        helper.make_node("QuantizeLinear", ["mm_bias", "s_out", "zp_out"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "s_out", "zp_out"], ["y"]),
    ]
    return helper.make_model(
        helper.make_graph(nodes, "default_cnn_4x4x8", [in_vi], [out_vi], inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )


def _build_default_mlp_onnx() -> onnx.ModelProto:
    """Build a tiny (< 2 KiB pkg) symmetric INT8 MLP: Gemm(8x16->8x16) + Relu + Gemm(8x16->8x8)."""
    rng = np.random.default_rng(202)
    in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [8, 16])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 8])

    w1 = rng.integers(-32, 32, size=(16, 16), dtype=np.int8)
    b1 = rng.integers(-64, 64, size=(16,), dtype=np.int32)
    w2 = rng.integers(-32, 32, size=(16, 8), dtype=np.int8)
    b2 = rng.integers(-64, 64, size=(8,), dtype=np.int32)

    inits = [
        numpy_helper.from_array(np.float32(0.02), "s_in"),
        numpy_helper.from_array(np.int8(0), "zp_in"),
        numpy_helper.from_array(w1, "w1_q"),
        numpy_helper.from_array(np.float32(0.015), "s_w1"),
        numpy_helper.from_array(np.int8(0), "zp_w1"),
        numpy_helper.from_array(b1, "b1_q"),
        numpy_helper.from_array(np.float32(0.02 * 0.015), "s_b1"),
        numpy_helper.from_array(np.int32(0), "zp_b1"),
        numpy_helper.from_array(np.float32(0.03), "s_h1"),
        numpy_helper.from_array(np.int8(0), "zp_h1"),
        numpy_helper.from_array(w2, "w2_q"),
        numpy_helper.from_array(np.float32(0.015), "s_w2"),
        numpy_helper.from_array(np.int8(0), "zp_w2"),
        numpy_helper.from_array(b2, "b2_q"),
        numpy_helper.from_array(np.float32(0.03 * 0.015), "s_b2"),
        numpy_helper.from_array(np.int32(0), "zp_b2"),
        numpy_helper.from_array(np.float32(0.04), "s_out"),
        numpy_helper.from_array(np.int8(0), "zp_out"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s_in", "zp_in"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "s_in", "zp_in"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w1_q", "s_w1", "zp_w1"], ["w1_dq"]),
        helper.make_node("DequantizeLinear", ["b1_q", "s_b1", "zp_b1"], ["b1_dq"]),
        helper.make_node("MatMul", ["x_dq", "w1_dq"], ["mm1"]),
        helper.make_node("Add", ["mm1", "b1_dq"], ["mm1_b"]),
        helper.make_node("Relu", ["mm1_b"], ["h1_relu"]),
        helper.make_node("QuantizeLinear", ["h1_relu", "s_h1", "zp_h1"], ["h1_q"]),
        helper.make_node("DequantizeLinear", ["h1_q", "s_h1", "zp_h1"], ["h1_dq"]),
        helper.make_node("DequantizeLinear", ["w2_q", "s_w2", "zp_w2"], ["w2_dq"]),
        helper.make_node("DequantizeLinear", ["b2_q", "s_b2", "zp_b2"], ["b2_dq"]),
        helper.make_node("MatMul", ["h1_dq", "w2_dq"], ["mm2"]),
        helper.make_node("Add", ["mm2", "b2_dq"], ["mm2_b"]),
        helper.make_node("QuantizeLinear", ["mm2_b", "s_out", "zp_out"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "s_out", "zp_out"], ["y"]),
    ]
    return helper.make_model(
        helper.make_graph(nodes, "default_mlp_8x16", [in_vi], [out_vi], inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )


def _format_c_byte_array(symbol: str, blob: bytes) -> list[str]:
    eff = blob if len(blob) > 0 else b"\x00"
    lines = [f"static const uint8_t {symbol}[{len(eff)}] __attribute__((aligned(64))) = {{"]
    for start in range(0, len(eff), 16):
        chunk = eff[start:start + 16]
        hex_items = ", ".join(f"0x{b:02x}" for b in chunk)
        comma = "," if (start + 16) < len(eff) else ""
        lines.append(f"    {hex_items}{comma}")
    lines.append("};")
    return lines


def _format_c_u32_array(symbol: str, vals: list[int]) -> str:
    eff = vals if vals else [0]
    items = ", ".join(f"{int(v)}u" for v in eff)
    return f"static const uint32_t {symbol}[{len(eff)}] = {{ {items} }};"


def _validate_precompiled_pkg(parsed, hw_cfg: HardwareConfig) -> None:
    """Validate pre-compiled v6 `.pkg.bin` geometry, simd_k, features, and on-chip arena vs `hw_cfg`."""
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


def _gen_deterministic_tensor(rng: np.random.Generator, byte_size: int, dtype: int) -> np.ndarray:
    dt = DType(int(dtype))
    if dt == DType.INT8:
        return rng.integers(-128, 128, size=(byte_size,), dtype=np.int8)
    if dt == DType.UINT8:
        return rng.integers(0, 256, size=(byte_size,), dtype=np.uint8)
    if dt == DType.INT16:
        return rng.integers(-256, 256, size=(byte_size // 2,), dtype=np.int16)
    if dt == DType.INT32:
        return rng.integers(0, 16, size=(byte_size // 4,), dtype=np.int32)
    if dt == DType.FP32:
        return rng.uniform(-1.0, 1.0, size=(byte_size // 4,)).astype(np.float32)
    if dt in (DType.INT4, DType.UINT4):
        return rng.integers(0, 256, size=(byte_size,), dtype=np.uint8)
    return rng.integers(0, 256, size=(byte_size,), dtype=np.uint8)


def _eval_golden_io(
    pkg_bytes: bytes,
    hw_cfg: HardwareConfig,
    seed: int = 42,
) -> tuple[bytes, bytes, list[int], list[int], list[int], list[int]]:
    """Evaluate 1 deterministic input/output set (single-IO or multi-IO via `GoldenTileEmulator`)."""
    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    rng = np.random.default_rng(seed)

    if emu.io_bindings:
        in_b = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_b = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        in_arrs = [_gen_deterministic_tensor(rng, int(b.byte_size), int(b.dtype)) for b in in_b]
        in_map = {b.name: arr for b, arr in zip(in_b, in_arrs)}
        out_map = emu.run_multi(in_map)
        out_arrs = [out_map[b.name] for b in out_b]
    else:
        hdr = emu.header
        in_arrs = [_gen_deterministic_tensor(rng, int(hdr.input_bytes), int(hdr.input_dtype))]
        out_arrs = [emu.run(in_arrs[0])]

    in_chunks: list[bytes] = []
    in_offsets: list[int] = []
    in_sizes: list[int] = []
    cur_in = 0
    for arr in in_arrs:
        raw = np.ascontiguousarray(arr).view(np.uint8).tobytes()
        in_offsets.append(cur_in)
        in_sizes.append(len(raw))
        in_chunks.append(raw)
        cur_in += len(raw)

    out_chunks: list[bytes] = []
    out_offsets: list[int] = []
    out_sizes: list[int] = []
    cur_out = 0
    for arr in out_arrs:
        raw = np.ascontiguousarray(arr).view(np.uint8).tobytes()
        out_offsets.append(cur_out)
        out_sizes.append(len(raw))
        out_chunks.append(raw)
        cur_out += len(raw)

    return b"".join(in_chunks), b"".join(out_chunks), in_offsets, in_sizes, out_offsets, out_sizes


def _eval_single_io_golden(pkg_bytes: bytes, hw_cfg: HardwareConfig, seed: int = 42) -> tuple[bytes, bytes]:
    """Generate 1 deterministic test input and evaluate 0-ULP output via `GoldenTileEmulator`."""
    golden_in, golden_out, _, in_sizes, _, out_sizes = _eval_golden_io(pkg_bytes, hw_cfg, seed=seed)
    if len(in_sizes) != 1 or len(out_sizes) != 1:
        return b"", b""
    return golden_in, golden_out


# Subcommands --------------------------------------------------------------------------------------

def cmd_gen_default(csr_csv: Path, out_header: Path) -> int:
    hw_cfg = load_hw_config_from_dir(csr_csv)
    use_cnn = (
        (HWFeature.SPATIAL2D in hw_cfg.features) and
        (HWFeature.POINTWISE in hw_cfg.features)
    )
    model = _build_default_cnn_onnx() if use_cnn else _build_default_mlp_onnx()
    model_name = "default_cnn_4x4x8" if use_cnn else "default_mlp_8x16"

    compiled = compile_onnx_to_package(onnx_path=model, hw_config=hw_cfg)
    pkg_bytes = compiled.pkg_bytes
    if len(pkg_bytes) >= 1024 * 1024:
        raise RuntimeError(
            f"Built-in default package unexpectedly large ({len(pkg_bytes)} bytes >= 1 MiB)"
        )
    if len(pkg_bytes) >= 64 * 1024:
        print(
            f"[default_model_pkg] WARN: built-in default package is {len(pkg_bytes)} B "
            f"for tile=({hw_cfg.tile_m},{hw_cfg.tile_n},{hw_cfg.tile_k})"
        )

    golden_in, golden_out, in_offsets, in_sizes, out_offsets, out_sizes = _eval_golden_io(
        pkg_bytes, hw_cfg, seed=42
    )

    lines = [
        "/*",
        " * Auto-generated by `demo/baremetal/default_model_pkg.py`.",
        f" * Model       : {model_name}",
        f" * Tile Config : TM={hw_cfg.tile_m}, TN={hw_cfg.tile_n}, TK={hw_cfg.tile_k}, SIMD_K={hw_cfg.simd_k}",
        f" * Features    : {hw_cfg.features_expr} (0x{hw_cfg.feature_mask:04x})",
        f" * Package Len : {len(pkg_bytes)} bytes",
        " */",
        "",
        "#ifndef GENERATED_DEFAULT_PKG_H",
        "#define GENERATED_DEFAULT_PKG_H",
        "",
        "#include <stdint.h>",
        "",
        f'#define DEMO_DEFAULT_MODEL_NAME       "{model_name}"',
        f"#define DEMO_DEFAULT_PKG_BYTES        {len(pkg_bytes)}u",
        f"#define DEMO_DEFAULT_GOLDEN_IN_BYTES  {len(golden_in)}u",
        f"#define DEMO_DEFAULT_GOLDEN_OUT_BYTES {len(golden_out)}u",
        f"#define DEMO_DEFAULT_NUM_INPUTS       {len(in_sizes)}u",
        f"#define DEMO_DEFAULT_NUM_OUTPUTS      {len(out_sizes)}u",
        "",
        f"static const uint32_t g_demo_model_num_inputs  = {len(in_sizes)}u;",
        f"static const uint32_t g_demo_model_num_outputs = {len(out_sizes)}u;",
        _format_c_u32_array("g_demo_model_in_offsets", in_offsets),
        _format_c_u32_array("g_demo_model_in_sizes", in_sizes),
        _format_c_u32_array("g_demo_model_out_offsets", out_offsets),
        _format_c_u32_array("g_demo_model_out_sizes", out_sizes),
        "",
        *_format_c_byte_array("g_default_model_pkg", pkg_bytes),
        "",
        *_format_c_byte_array("g_default_golden_in", golden_in),
        "",
        *_format_c_byte_array("g_default_golden_out", golden_out),
        "",
        "#endif /* GENERATED_DEFAULT_PKG_H */",
        "",
    ]

    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"[default_model_pkg] Generated {out_header} ({model_name}, "
        f"pkg={len(pkg_bytes)} B, in={len(golden_in)} B ({len(in_sizes)} IO), "
        f"out={len(golden_out)} B ({len(out_sizes)} IO))"
    )
    return 0


def cmd_compile_onnx(
    onnx_path: Path,
    csr_csv: Path,
    out_payload: Path,
    out_pkg: Path | None,
) -> int:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Input model not found: {onnx_path}")

    hw_cfg = load_hw_config_from_dir(csr_csv)
    raw_head = onnx_path.read_bytes()[:4]
    is_pkg = (
        onnx_path.name.endswith(".pkg.bin") or
        (len(raw_head) == 4 and int.from_bytes(raw_head, "little") == LITENPU_PKG_MAGIC)
    )

    if is_pkg:
        pkg_bytes = onnx_path.read_bytes()
        parsed = parse_package(pkg_bytes)
        _validate_precompiled_pkg(parsed, hw_cfg)
        if out_pkg is not None:
            out_pkg.parent.mkdir(parents=True, exist_ok=True)
            out_pkg.write_bytes(pkg_bytes)
        num_layers = len(parsed.steps)
    else:
        compiled = compile_onnx_to_package(
            onnx_path=str(onnx_path),
            hw_config=hw_cfg,
            output_pkg_path=str(out_pkg) if out_pkg is not None else None,
        )
        pkg_bytes = compiled.pkg_bytes
        num_layers = compiled.header.num_layers

    golden_in, golden_out, _, in_sizes, _, out_sizes = _eval_golden_io(pkg_bytes, hw_cfg, seed=42)

    pkg_offset = align_up(DEMO_ONNX_PAYLOAD_HDR_SIZE, LITENPU_ALIGN_BYTES)
    golden_in_offset = align_up(pkg_offset + len(pkg_bytes), LITENPU_ALIGN_BYTES)
    golden_out_offset = align_up(golden_in_offset + len(golden_in), LITENPU_ALIGN_BYTES)
    total_size = align_up(golden_out_offset + len(golden_out), LITENPU_ALIGN_BYTES)

    name_bytes = onnx_path.stem.encode("utf-8", errors="replace")[:31].ljust(32, b"\x00")
    hdr_bytes = struct.pack(
        DEMO_ONNX_PAYLOAD_HDR_FMT,
        DEMO_ONNX_PAYLOAD_MAGIC,
        1,
        pkg_offset,
        len(pkg_bytes),
        golden_in_offset,
        len(golden_in),
        golden_out_offset,
        len(golden_out),
        name_bytes,
    )

    buf = bytearray(total_size)
    buf[0:DEMO_ONNX_PAYLOAD_HDR_SIZE] = hdr_bytes
    buf[pkg_offset:pkg_offset + len(pkg_bytes)] = pkg_bytes
    if golden_in:
        buf[golden_in_offset:golden_in_offset + len(golden_in)] = golden_in
    if golden_out:
        buf[golden_out_offset:golden_out_offset + len(golden_out)] = golden_out

    out_payload.parent.mkdir(parents=True, exist_ok=True)
    out_payload.write_bytes(bytes(buf))
    print(
        f"[default_model_pkg] Packaged {onnx_path.name} -> {out_payload} "
        f"(layers={num_layers}, pkg={len(pkg_bytes)} B, in={len(golden_in)} B ({len(in_sizes)} IO), "
        f"out={len(golden_out)} B ({len(out_sizes)} IO), total={total_size} B)"
    )
    return 0


# CLI Entrypoint -----------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LiteNPU bare-metal demo default model & ONNX DDR payload generator."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_def = sub.add_parser("gen-default", help="Generate compact `generated_default_pkg.h` from `csr.csv`.")
    p_def.add_argument("--csr-csv", required=True, type=Path, help="Path to LiteX `csr.csv` (or SoC dir).")
    p_def.add_argument("--out-header", required=True, type=Path, help="Output C header path.")

    p_onnx = sub.add_parser("compile-onnx", help="Compile `.onnx`/`.pkg.bin` into DDR `model_payload.bin`.")
    p_onnx.add_argument("--onnx", required=True, type=Path, help="Input quantized `.onnx` or `.pkg.bin` path.")
    p_onnx.add_argument("--csr-csv", required=True, type=Path, help="Path to LiteX `csr.csv` (or SoC dir).")
    p_onnx.add_argument("--out-payload", required=True, type=Path, help="Output `model_payload.bin` path.")
    p_onnx.add_argument("--out-pkg", default=None, type=Path, help="Optional standalone `model_pkg.bin` path.")

    args = parser.parse_args(argv)
    if args.cmd == "gen-default":
        return cmd_gen_default(args.csr_csv, args.out_header)
    if args.cmd == "compile-onnx":
        return cmd_compile_onnx(args.onnx, args.csr_csv, args.out_payload, args.out_pkg)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
