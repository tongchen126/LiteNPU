#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Prepare a self-contained LiteNPU model & deterministic golden-sample bundle
# (`model.onnx`, `model.pkg.bin`, `samples.bin`, `model_info.json`) matching the
# target hardware configuration discovered from `csr.csv`.
#

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import struct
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
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    LITENPU_ALIGN_BYTES,
    DType,
    HWFeature,
    HardwareConfig,
    align_up,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compile_onnx_to_package, parse_package

LNSM_MAGIC   = 0x4D534E4C  # "LNSM" little-endian
LNSM_VERSION = 1


# Representative QDQ ONNX Builders -----------------------------------------------------------------

def _add_qdq_act(nodes, inits, tag: str, src: str, scale: float, zp: int) -> str:
    from onnx import helper, numpy_helper

    sc_n = f"{tag}_sc"
    zp_n = f"{tag}_zp"
    q_n  = f"{tag}_q"
    dq_n = f"{tag}_dq"
    inits.extend([
        numpy_helper.from_array(np.float32(scale), sc_n),
        numpy_helper.from_array(np.int8(zp), zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src, sc_n, zp_n], [q_n]))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n]))
    return dq_n


def _add_qdq_conv_params(
    nodes,
    inits,
    rng: np.random.Generator,
    tag: str,
    out_c: int,
    in_c: int,
    kh: int,
    kw: int,
    in_scale: float,
) -> tuple[str, str]:
    from onnx import helper, numpy_helper

    w_q  = rng.integers(-32, 33, size=(out_c, in_c, kh, kw), dtype=np.int8)
    w_sc = np.full((out_c,), 0.015, dtype=np.float32)
    w_zp = np.zeros((out_c,), dtype=np.int8)
    b_q  = rng.integers(-64, 65, size=(out_c,), dtype=np.int32)
    b_sc = (w_sc * np.float32(in_scale)).astype(np.float32)
    b_zp = np.zeros((out_c,), dtype=np.int32)

    inits.extend([
        numpy_helper.from_array(w_q,  f"{tag}_wq"),
        numpy_helper.from_array(w_sc, f"{tag}_wsc"),
        numpy_helper.from_array(w_zp, f"{tag}_wzp"),
        numpy_helper.from_array(b_q,  f"{tag}_bq"),
        numpy_helper.from_array(b_sc, f"{tag}_bsc"),
        numpy_helper.from_array(b_zp, f"{tag}_bzp"),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0
    ))
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_bq", f"{tag}_bsc", f"{tag}_bzp"], [f"{tag}_bdq"], axis=0
    ))
    return f"{tag}_wdq", f"{tag}_bdq"


def _add_qdq_gemm_params(
    nodes,
    inits,
    rng: np.random.Generator,
    tag: str,
    in_k: int,
    out_n: int,
    in_scale: float,
) -> tuple[str, str]:
    from onnx import helper, numpy_helper

    # Gemm with transB=1 uses weight [out_n, in_k] and axis=0 per-channel scales.
    w_q  = rng.integers(-32, 33, size=(out_n, in_k), dtype=np.int8)
    w_sc = np.full((out_n,), 0.015, dtype=np.float32)
    w_zp = np.zeros((out_n,), dtype=np.int8)
    b_q  = rng.integers(-64, 65, size=(out_n,), dtype=np.int32)
    b_sc = (w_sc * np.float32(in_scale)).astype(np.float32)
    b_zp = np.zeros((out_n,), dtype=np.int32)

    inits.extend([
        numpy_helper.from_array(w_q,  f"{tag}_wq"),
        numpy_helper.from_array(w_sc, f"{tag}_wsc"),
        numpy_helper.from_array(w_zp, f"{tag}_wzp"),
        numpy_helper.from_array(b_q,  f"{tag}_bq"),
        numpy_helper.from_array(b_sc, f"{tag}_bsc"),
        numpy_helper.from_array(b_zp, f"{tag}_bzp"),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0
    ))
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_bq", f"{tag}_bsc", f"{tag}_bzp"], [f"{tag}_bdq"], axis=0
    ))
    return f"{tag}_wdq", f"{tag}_bdq"


def build_representative_cnn_onnx(out_path: Path) -> str:
    """Build a representative INT8 QDQ CNN (`Conv3x3 + Relu + Conv1x1 + GAP + Gemm`)."""
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(42)
    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 8, 8])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    s_in = 0.02
    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", s_in, -4)

    w1_dq, b1_dq = _add_qdq_conv_params(nodes, inits, rng, "c1", 16, 8, 3, 3, s_in)
    nodes.append(helper.make_node(
        "Conv", [x_dq, w1_dq, b1_dq], ["c1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]
    ))
    nodes.append(helper.make_node("Relu", ["c1_raw"], ["c1_relu"]))
    s_c1 = 0.03
    c1_dq = _add_qdq_act(nodes, inits, "c1_act", "c1_relu", s_c1, -128)

    w2_dq, b2_dq = _add_qdq_conv_params(nodes, inits, rng, "c2", 16, 16, 1, 1, s_c1)
    nodes.append(helper.make_node(
        "Conv", [c1_dq, w2_dq, b2_dq], ["c2_raw"], kernel_shape=[1, 1], strides=[1, 1]
    ))
    s_c2 = 0.035
    c2_dq = _add_qdq_act(nodes, inits, "c2_act", "c2_raw", s_c2, -3)

    nodes.append(helper.make_node("GlobalAveragePool", [c2_dq], ["gap_raw"]))
    s_gap = 0.035
    gap_dq = _add_qdq_act(nodes, inits, "gap_act", "gap_raw", s_gap, -3)
    nodes.append(helper.make_node("Flatten", [gap_dq], ["flat"], axis=1))

    w3_dq, b3_dq = _add_qdq_gemm_params(nodes, inits, rng, "fc", 16, 8, s_gap)
    nodes.append(helper.make_node("Gemm", ["flat", w3_dq, b3_dq], ["fc_raw"], transB=1))
    _ = _add_qdq_act(nodes, inits, "y_out", "fc_raw", 0.04, 2)
    nodes[-1].output[0] = "y"

    model = helper.make_model(
        helper.make_graph(nodes, "litenpu_demo_cnn_int8", [in_vi], [out_vi], inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return "litenpu_demo_cnn_int8"


def build_representative_mlp_onnx(out_path: Path) -> str:
    """Build a representative INT8 QDQ MLP (`Gemm + Relu + Gemm + Relu + Gemm`) for `CORE_BASE`."""
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(77)
    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    s_in = 0.02
    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", s_in, -5)

    w1_dq, b1_dq = _add_qdq_gemm_params(nodes, inits, rng, "fc1", 16, 32, s_in)
    nodes.append(helper.make_node("Gemm", [x_dq, w1_dq, b1_dq], ["fc1_raw"], transB=1))
    nodes.append(helper.make_node("Relu", ["fc1_raw"], ["fc1_relu"]))
    s_1 = 0.03
    a1_dq = _add_qdq_act(nodes, inits, "fc1_act", "fc1_relu", s_1, -128)

    w2_dq, b2_dq = _add_qdq_gemm_params(nodes, inits, rng, "fc2", 32, 32, s_1)
    nodes.append(helper.make_node("Gemm", [a1_dq, w2_dq, b2_dq], ["fc2_raw"], transB=1))
    nodes.append(helper.make_node("Relu", ["fc2_raw"], ["fc2_relu"]))
    s_2 = 0.035
    a2_dq = _add_qdq_act(nodes, inits, "fc2_act", "fc2_relu", s_2, -128)

    w3_dq, b3_dq = _add_qdq_gemm_params(nodes, inits, rng, "fc3", 32, 8, s_2)
    nodes.append(helper.make_node("Gemm", [a2_dq, w3_dq, b3_dq], ["fc3_raw"], transB=1))
    _ = _add_qdq_act(nodes, inits, "y_out", "fc3_raw", 0.04, 1)
    nodes[-1].output[0] = "y"

    model = helper.make_model(
        helper.make_graph(nodes, "litenpu_demo_mlp_int8", [in_vi], [out_vi], inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return "litenpu_demo_mlp_int8"


# Sample Generation & Binary Serialization ---------------------------------------------------------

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


def _pad64(raw: bytes) -> bytes:
    aligned = align_up(len(raw), LITENPU_ALIGN_BYTES)
    if aligned == len(raw):
        return raw
    return raw + (b"\x00" * (aligned - len(raw)))


def _resolve_io_descs(emu: GoldenTileEmulator) -> tuple[list[tuple[int, int, int, str]], list[tuple[int, int, int, str]]]:
    if emu.io_bindings:
        in_b  = [b for b in emu.io_bindings if b.direction == IO_DIR_INPUT]
        out_b = [b for b in emu.io_bindings if b.direction == IO_DIR_OUTPUT]
        ins  = [(int(b.byte_size), int(b.dtype), int(b.zp), b.name) for b in in_b]
        outs = [(int(b.byte_size), int(b.dtype), int(b.zp), b.name) for b in out_b]
        return ins, outs
    hdr = emu.header
    return (
        [(int(hdr.input_bytes), int(hdr.input_dtype), int(hdr.input_zp), "input")],
        [(int(hdr.output_bytes), int(hdr.output_dtype), int(hdr.output_zp), "output")],
    )


def prepare_model_bundle(
    csr_csv_or_dir: Path,
    out_dir: Path,
    *,
    onnx_or_pkg: Path | None = None,
    num_samples: int = 4,
) -> dict:
    """Compile model for `hw_cfg`, run `GoldenTileEmulator` on N samples, write `samples.bin` + `model_info.json`."""
    if num_samples <= 0:
        raise ValueError(f"--num-samples must be > 0, got {num_samples}.")

    hw_cfg: HardwareConfig = load_hw_config_from_dir(csr_csv_or_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_out  = out_dir / "model.pkg.bin"
    onnx_out = out_dir / "model.onnx"
    samples_out = out_dir / "samples.bin"
    info_out    = out_dir / "model_info.json"

    if onnx_or_pkg is None:
        has_cnn_hw = (
            HWFeature.SPATIAL2D in hw_cfg.features
            and HWFeature.POINTWISE in hw_cfg.features
        )
        if has_cnn_hw:
            model_name = build_representative_cnn_onnx(onnx_out)
        else:
            model_name = build_representative_mlp_onnx(onnx_out)
        compiled = compile_onnx_to_package(
            str(onnx_out),
            hw_config=hw_cfg,
            output_pkg_path=str(pkg_out),
        )
        pkg_bytes = compiled.pkg_bytes
    else:
        src = onnx_or_pkg.resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Model file not found: {src}")
        model_name = src.stem
        if src.name.endswith(".pkg.bin") or src.suffix.lower() == ".bin":
            raw_pkg = src.read_bytes()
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
            if src != pkg_out.resolve():
                shutil.copyfile(src, pkg_out)
            pkg_bytes = pkg_out.read_bytes()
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

    # Build samples.bin: 64B header + (num_in + num_out)*16B descriptors + N*(inputs + outputs)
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
            out_arr = emu.run(in_arrays[0])
            out_arrays = [out_arr]

        for arr in in_arrays:
            raw = np.ascontiguousarray(arr).view(np.uint8).tobytes()
            buf += _pad64(raw)
        for arr in out_arrays:
            raw = np.ascontiguousarray(arr).view(np.uint8).tobytes()
            buf += _pad64(raw)

    samples_out.write_bytes(bytes(buf))

    info = {
        "model_name":        model_name,
        "features":          hw_cfg.features_expr,
        "required_features": HWFeature.format_expr(int(emu.pkg_header.required_features) & 0xFF),
        "num_samples":       int(num_samples),
        "num_inputs":        int(num_in),
        "num_outputs":       int(num_out),
        "num_layers":        int(len(emu.layers)),
        "pkg_bytes":         int(len(pkg_bytes)),
        "samples_bytes":     int(len(buf)),
        "arena_bytes":       int(emu.header.arena_bytes),
        "inputs": [
            {"name": n, "byte_size": bsz, "dtype": dt, "zp": zp}
            for bsz, dt, zp, n in in_descs
        ],
        "outputs": [
            {"name": n, "byte_size": bsz, "dtype": dt, "zp": zp}
            for bsz, dt, zp, n in out_descs
        ],
    }
    info_out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile ONNX/representative model to .pkg.bin and generate samples.bin."
    )
    parser.add_argument("--csr-csv", required=True, type=Path, help="Path to csr.csv or SoC/bundle directory.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for model.pkg.bin, samples.bin, model_info.json.")
    parser.add_argument("--onnx", default=None, type=Path, help="Optional input .onnx or precompiled .pkg.bin path.")
    parser.add_argument("--num-samples", default=4, type=int, help="Number of deterministic golden samples (default: 4).")
    args = parser.parse_args(argv)

    prepare_model_bundle(
        csr_csv_or_dir=args.csr_csv,
        out_dir=args.out_dir,
        onnx_or_pkg=args.onnx,
        num_samples=args.num_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
