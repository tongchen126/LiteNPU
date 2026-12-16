#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# File 2 (`deploy/bundle.py`): Board-Ready FPGA Deployment Bundle Builder.
#
# Combines an FPGA bitstream (`fpga.bit`), optional LiteX ROM BIOS (`bios.bin`), optional production
# boot ROM (`pcie_boot_rom.bin`), `csr.csv`, and one or more quantized ONNX / `.pkg.bin` models
# (+ optional initial input tensors staged into a DDR payload) into a self-contained deployment
# directory ready for direct FPGA deployment and benchmark preflight.
#

import argparse
import dataclasses
import importlib.util
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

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

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    LITENPU_PKG_ABI_VERSION,
    IO_PREPACK_NONE,
    IO_PREPACK_KIND_NAMES,
    DType,
    HWFeature,
    HardwareConfig,
    _derive_dtypes_for_features,
    align_up,
    compute_crc32,
    load_hw_config_from_dir,
    resolve_jtag_cable,
)
from litenpu.compiler.frontend_onnx import (
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litenpu.compiler.packer import (
    PackageParseError,
    build_metadata_dict,
    compile_onnx_to_package,
    compute_layer_ops,
    parse_package,
)
from litenpu.deploy.transport import (
    DDRMemoryStager,
    format_debug_commands,
    parse_csr_csv,
    parse_csr_regions,
    parse_soc_metadata,
)


# Input & Model Normalization Helpers --------------------------------------------------------------

def _parse_named_arg(raw: str, default_stem: bool = True) -> tuple[str | None, Path]:
    if "=" in raw:
        name, path_str = raw.split("=", 1)
        return name.strip(), Path(path_str).expanduser().resolve()
    p = Path(raw).expanduser().resolve()
    if not default_stem:
        return None, p
    stem = p.name[:-8] if p.name.endswith(".pkg.bin") else p.stem
    return stem, p


_IO_LAYOUT_NAMES = {
    IO_LAYOUT_RAW:  "RAW",
    IO_LAYOUT_NCHW: "NCHW",
    IO_LAYOUT_NCL:  "NCL",
}
_IO_LAYOUT_CODES = {name: code for code, name in _IO_LAYOUT_NAMES.items()}


def _as_parsed_package(pkg_bytes: bytes, pkg_obj=None):
    """Return a validated v6 `ParsedPackage` from bytes or a `PackageMetadata`/`ParsedPackage`."""
    if pkg_obj is not None and hasattr(pkg_obj, "constants") and hasattr(pkg_obj, "steps"):
        return pkg_obj
    parsed = getattr(pkg_obj, "parsed_package", None) if pkg_obj is not None else None
    if parsed is not None:
        return parsed
    return parse_package(pkg_bytes)


def _extract_io_meta_list(
    pkg_bytes: bytes,
    hdr,
    meta_in: dict,
) -> tuple[list[dict], list[dict], int]:
    """Return `(inputs_meta, outputs_meta, num_io_bindings)` from v6 LCP2 IO records.

    `hdr` may be a v6 ``ParsedPackage``, ``PackageMetadata``, or ``None``; legacy v5
    package headers/trailers are never decoded.
    """
    meta_in = dict(meta_in or {})
    parsed = _as_parsed_package(pkg_bytes, hdr)
    built = build_metadata_dict(parsed)
    in_meta = list(built.get("inputs") or [])
    out_meta = list(built.get("outputs") or [])
    n_bind = int(built.get("num_io_bindings", 0))
    if n_bind > 0 or in_meta or out_meta:
        return in_meta, out_meta, n_bind

    if meta_in.get("inputs") and meta_in.get("outputs"):
        return list(meta_in["inputs"]), list(meta_in["outputs"]), 0

    in_shape = list(meta_in.get("input_nchw_shape") or built.get("input_nchw_shape") or [])
    out_shape = list(meta_in.get("output_shape") or built.get("output_shape") or [])
    in_names = list(meta_in.get("input_names") or built.get("input_names") or [])
    out_names = list(meta_in.get("output_names") or built.get("output_names") or [])
    in_scale = meta_in.get("input_scale", built.get("input_scale"))
    out_scale = meta_in.get("output_scale", built.get("output_scale"))
    in_dtype_code = int(built.get("input_dtype_code", int(DType.INT8)))
    out_dtype_code = int(built.get("output_dtype_code", int(DType.INT8)))
    input_offset = int(meta_in.get("input_offset", built.get("input_offset", 0)))
    input_bytes = int(meta_in.get("input_bytes", built.get("input_bytes", 0)))
    output_offset = int(meta_in.get("output_offset", built.get("output_offset", 0)))
    output_bytes = int(meta_in.get("output_bytes", built.get("output_bytes", 0)))

    in_meta = [{
        "name":             in_names[0] if in_names else "input",
        "direction":        IO_DIR_INPUT,
        "dtype":            DType(in_dtype_code).name,
        "dtype_code":       in_dtype_code,
        "zp":               int(meta_in.get("input_zp", built.get("input_zp", 0))),
        "scale":            float(in_scale) if in_scale is not None else 1.0,
        "ndim":             len(in_shape) if in_shape else 4,
        "shape":            in_shape,
        "layout":           "RAW",
        "layout_code":      int(IO_LAYOUT_RAW),
        "layout_synthesized": True,  # No v6 IO records declared: layout is NOT declared by the package.
        "arena_offset":     input_offset,
        "byte_size":        input_bytes,
        "row_stride_bytes": input_bytes,
        "prepack_kind":     int(IO_PREPACK_NONE),
        "prepack_kind_name": IO_PREPACK_KIND_NAMES.get(int(IO_PREPACK_NONE)),
        "prepack_pad_value": 0,
        "prepack_flags":    0,
        "storage_bytes":    input_bytes,
    }]
    out_meta = [{
        "name":             out_names[0] if out_names else "output",
        "direction":        IO_DIR_OUTPUT,
        "dtype":            DType(out_dtype_code).name,
        "dtype_code":       out_dtype_code,
        "zp":               int(meta_in.get("output_zp", built.get("output_zp", 0))),
        "scale":            float(out_scale) if out_scale is not None else 1.0,
        "ndim":             len(out_shape) if out_shape else 4,
        "shape":            out_shape,
        "layout":           "RAW",
        "layout_code":      int(IO_LAYOUT_RAW),
        "layout_synthesized": True,
        "arena_offset":     output_offset,
        "byte_size":        output_bytes,
        "row_stride_bytes": output_bytes,
    }]
    return in_meta, out_meta, 0


def _validate_and_build_model_meta(
    name: str,
    pkg_bytes: bytes,
    parsed,
    hw_cfg: HardwareConfig,
    meta_in: dict,
    extra_meta: dict,
    *,
    base_meta: dict | None = None,
) -> dict:
    meta_in = dict(meta_in or {})
    geom = parsed.hw_geometry
    if int(parsed.header.abi_version) != int(LITENPU_PKG_ABI_VERSION):
        raise ValueError(
            f"Unsupported package ABI version {int(parsed.header.abi_version)} "
            f"(expected v6 {LITENPU_PKG_ABI_VERSION}) for model '{name}'."
        )
    if (int(geom.tile_m), int(geom.tile_n), int(geom.tile_k)) != (
        hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k
    ):
        raise ValueError(
            f"Model '{name}' tile config ({geom.tile_m}, {geom.tile_n}, {geom.tile_k}) "
            f"does not match target HardwareConfig ({hw_cfg.tile_m}, {hw_cfg.tile_n}, {hw_cfg.tile_k})."
        )
    if geom.simd_k != 0 and int(geom.simd_k) != hw_cfg.simd_k:
        raise ValueError(
            f"Model '{name}' was packed for simd_k={geom.simd_k}, "
            f"which does not match target HardwareConfig simd_k={hw_cfg.simd_k}."
        )
    if meta_in.get("simd_k") is not None and int(meta_in["simd_k"]) != hw_cfg.simd_k:
        raise ValueError(
            f"Model '{name}' metadata simd_k={meta_in['simd_k']} "
            f"does not match target HardwareConfig simd_k={hw_cfg.simd_k}."
        )
    required_onchip_bytes = int(parsed.plan_header.total_onchip_bytes)
    required_onchip_kb = (
        align_up(required_onchip_bytes, 1024) // 1024 if required_onchip_bytes > 0 else 0
    )
    if required_onchip_bytes > hw_cfg.onchip_arena_bytes:
        raise ValueError(
            f"Model '{name}' requires on-chip arena {required_onchip_bytes}B "
            f"({required_onchip_kb} KiB), which exceeds target HardwareConfig "
            f"onchip_arena_bytes={hw_cfg.onchip_arena_bytes}B ({hw_cfg.onchip_arena_kb} KiB)."
        )
    req_feats = int(parsed.required_features) & 0xFF
    if (req_feats & ~hw_cfg.feature_mask) != 0:
        raise ValueError(
            f"Model '{name}' requires HWFeature {HWFeature.format_expr(req_feats)!r} (0x{req_feats:04x}), "
            f"which is missing from target HardwareConfig {hw_cfg.features_expr!r} (0x{hw_cfg.feature_mask:04x})."
        )

    in_meta, out_meta, n_bind = _extract_io_meta_list(pkg_bytes, parsed, meta_in)
    ops_info = compute_layer_ops(parsed, tile_m=int(geom.tile_m))
    if base_meta is None:
        base_meta = build_metadata_dict(parsed)
    meta_dict = dict(base_meta)
    meta_dict.update({
        "graph_name":            meta_in.get("graph_name", meta_dict.get("graph_name") or name),
        "abi_version":           int(parsed.header.abi_version),
        "pkg_bytes":             len(pkg_bytes),
        "payload_crc32":         f"0x{int(parsed.header.payload_crc32):08x}",
        "num_layers":            int(meta_dict.get("num_layers", len(parsed.steps))),
        "num_steps":             int(meta_dict.get("num_steps", len(parsed.steps))),
        "arena_bytes":           int(parsed.plan_header.total_arena_bytes),
        "required_onchip_bytes": required_onchip_bytes,
        "required_onchip_kb":    required_onchip_kb,
        "tile_m":                int(geom.tile_m),
        "tile_n":                int(geom.tile_n),
        "tile_k":                int(geom.tile_k),
        "simd_k":                int(geom.simd_k) if int(geom.simd_k) != 0 else hw_cfg.simd_k,
        "num_inputs":            len(in_meta),
        "num_outputs":           len(out_meta),
        "num_io_bindings":       n_bind,
        "input_names":           [m["name"] for m in in_meta],
        "output_names":          [m["name"] for m in out_meta],
        "inputs":                in_meta,
        "outputs":               out_meta,
        "lanes_n":               hw_cfg.lanes_n,
        "features":              hw_cfg.features_expr,
        "feature_mask":          hw_cfg.feature_mask,
        "required_features":     HWFeature.format_expr(req_feats),
        "required_feature_mask": req_feats,
        "input_nchw_shape":      meta_in.get("input_nchw_shape", meta_dict.get("input_nchw_shape")),
        "output_shape":          meta_in.get("output_shape", meta_dict.get("output_shape")),
        "input_scale":           meta_in.get("input_scale", meta_dict.get("input_scale")),
        "output_scale":          meta_in.get("output_scale", meta_dict.get("output_scale")),
        **ops_info,
        "extra_meta":            extra_meta,
    })
    return meta_dict


def _resolve_model_entry(entry: dict, hw_cfg: HardwareConfig, models_out_dir: Path) -> tuple[str, bytes, dict]:
    name       = str(entry["name"])
    extra_meta = dict(entry.get("extra_meta") or {})
    models_out_dir.mkdir(parents=True, exist_ok=True)
    pkg_out  = models_out_dir / f"{name}.pkg.bin"
    meta_out = models_out_dir / f"{name}_meta.json"

    if "pkg_bytes" in entry and entry["pkg_bytes"] is not None:
        pkg_bytes = bytes(entry["pkg_bytes"])
        meta_in   = dict(entry.get("meta") or {})
        try:
            parsed = parse_package(pkg_bytes)
        except PackageParseError as exc:
            msg = str(exc.message)
            prefix = f"{exc.code_name}: "
            if msg.startswith(prefix):
                msg = msg[len(prefix):]
            raise PackageParseError(
                exc.code,
                f"Model '{name}': {msg}",
                exc.details,
                code_name=exc.code_name,
            ) from exc
        base_meta = None
    else:
        src_path = Path(entry["path"]).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Model file not found for '{name}': {src_path}")
        if src_path.suffix.lower() == ".onnx":
            compiled = compile_onnx_to_package(
                str(src_path),
                hw_config       = hw_cfg,
                output_pkg_path = str(pkg_out),
            )
            meta_dict = _validate_and_build_model_meta(
                name,
                compiled.pkg_bytes,
                compiled.parsed_package,
                hw_cfg,
                {},
                extra_meta,
                base_meta=compiled.metadata,
            )
            pkg_out.write_bytes(compiled.pkg_bytes)
            meta_out.write_text(json.dumps(meta_dict, indent=2) + "\n", encoding="utf-8")
            return name, compiled.pkg_bytes, meta_dict

        pkg_bytes = src_path.read_bytes()
        sidecar   = src_path.parent / (
            (src_path.name[:-8] if src_path.name.endswith(".pkg.bin") else src_path.stem) + "_meta.json"
        )
        meta_in   = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        try:
            parsed = parse_package(pkg_bytes)
        except PackageParseError as exc:
            msg = str(exc.message)
            prefix = f"{exc.code_name}: "
            if msg.startswith(prefix):
                msg = msg[len(prefix):]
            raise PackageParseError(
                exc.code,
                f"Model '{name}': {msg}",
                exc.details,
                code_name=exc.code_name,
            ) from exc
        base_meta = None

    meta_dict = _validate_and_build_model_meta(
        name, pkg_bytes, parsed, hw_cfg, meta_in, extra_meta, base_meta=base_meta
    )
    pkg_out.write_bytes(pkg_bytes)
    meta_out.write_text(json.dumps(meta_dict, indent=2) + "\n", encoding="utf-8")
    return name, pkg_bytes, meta_dict


def _declared_layout(io_meta: dict) -> tuple:
    """Return `(layout_code, layout_name)` declared by `io_meta`, or `(None, None)` when undeclared.

    A synthesized fallback binding (`layout_synthesized`, built only when a v6 package has no IO
    records and the sidecar has no per-binding metadata) carries a placeholder `RAW` layout that
    must be treated as undeclared so the rank / `input_nchw_shape` heuristic still applies.
    """
    if io_meta.get("layout_synthesized"):
        return None, None
    return io_meta.get("layout_code"), io_meta.get("layout")


def _coerce_single_input_bytes(raw_input, io_meta: dict) -> bytes:
    expected_len = int(io_meta.get("byte_size", io_meta.get("input_bytes", 0)))
    in_dt_raw    = io_meta.get("dtype", io_meta.get("input_dtype", "INT8"))
    in_dt        = DType[in_dt_raw] if isinstance(in_dt_raw, str) else DType(int(in_dt_raw))
    in_np_dt     = np.int32 if in_dt == DType.INT32 else (np.uint8 if in_dt == DType.UINT8 else np.int8)

    if isinstance(raw_input, (bytes, bytearray, memoryview)):
        b = bytes(raw_input)
        if len(b) != expected_len:
            raise ValueError(f"Input byte length {len(b)} != model input_bytes {expected_len}.")
        return b

    if isinstance(raw_input, (str, os.PathLike)):
        p = Path(raw_input).resolve()
        if p.suffix.lower() == ".npy":
            raw_input = np.load(p)
        elif p.suffix.lower() == ".npz":
            npz = np.load(p)
            io_name = io_meta.get("name")
            if "inputs_i32" in npz:
                raw_input = npz["inputs_i32"][0]
            elif "inputs_u8" in npz:
                raw_input = npz["inputs_u8"][0]
            elif "inputs_i8" in npz:
                raw_input = npz["inputs_i8"][0]
            elif "inputs_fp32" in npz:
                raw_input = npz["inputs_fp32"][0]
            elif io_name and io_name in npz:
                raw_input = npz[io_name]
            else:
                first_key = [k for k in npz.files if k != "labels_i64"][0]
                raw_input = npz[first_key]
        else:
            b = p.read_bytes()
            if len(b) != expected_len:
                raise ValueError(f"Input file {p} size {len(b)} != model input_bytes {expected_len}.")
            return b

    arr = np.asarray(raw_input)
    if in_dt == DType.INT32:
        b = (np.rint(arr) if np.issubdtype(arr.dtype, np.floating) else arr).astype(np.int32).reshape(-1).tobytes()
    elif np.issubdtype(arr.dtype, np.floating):
        in_scale = io_meta.get("scale", io_meta.get("input_scale"))
        in_zp    = io_meta.get("zp", io_meta.get("input_zp", 0))
        if in_scale is None:
            raise ValueError("Floating-point input tensor requires `input_scale` in model metadata.")
        in_shape    = io_meta.get("shape", io_meta.get("input_nchw_shape"))
        layout_code, layout_name = _declared_layout(io_meta)
        if layout_code is None and layout_name is None:
            inputs_list = io_meta.get("inputs")
            if isinstance(inputs_list, list) and len(inputs_list) == 1 and isinstance(inputs_list[0], dict):
                layout_code, layout_name = _declared_layout(inputs_list[0])
                if in_shape is None or inputs_list[0].get("shape"):
                    in_shape = inputs_list[0].get("shape") or in_shape
        if layout_code is None and layout_name is not None:
            if isinstance(layout_name, str):
                key = layout_name.strip().upper()
                if key not in _IO_LAYOUT_CODES:
                    raise ValueError(f"Unsupported input layout {layout_name!r} in model metadata.")
                layout_code = _IO_LAYOUT_CODES[key]
            else:
                layout_code = int(layout_name)

        if layout_code is not None:
            lc = int(layout_code)
            if lc == IO_LAYOUT_NCHW:
                sample = arr if arr.ndim == 4 else arr[np.newaxis, ...]
                b = quantize_input_nchw_to_nhwc(
                    sample[:1], float(in_scale), int(in_zp), in_dt,
                    nchw=True, ncl_3d=False,
                ).reshape(-1).tobytes()
            elif lc == IO_LAYOUT_NCL:
                sample = arr[:1] if arr.ndim == 3 else (arr[np.newaxis, ...] if arr.ndim == 2 else arr)
                b = quantize_input_nchw_to_nhwc(
                    sample, float(in_scale), int(in_zp), in_dt,
                    nchw=False, ncl_3d=True,
                ).reshape(-1).tobytes()
            elif lc == IO_LAYOUT_RAW:
                seq_in = (
                    arr[:1]
                    if (in_shape and arr.ndim == len(in_shape) and arr.shape[0] > 1 and int(in_shape[0]) == 1)
                    else arr
                )
                b = quantize_input_sequence(
                    seq_in, float(in_scale), int(in_zp), in_dt
                ).reshape(-1).tobytes()
            else:
                raise ValueError(f"Unsupported input layout_code {lc!r} in model metadata.")
        elif in_shape and len(in_shape) in (2, 3):
            seq_in = (
                arr[:1]
                if (arr.ndim == len(in_shape) and arr.shape[0] > 1 and int(in_shape[0]) == 1)
                else arr
            )
            b = quantize_input_sequence(
                seq_in, float(in_scale), int(in_zp), in_dt
            ).reshape(-1).tobytes()
        elif arr.ndim in (1, 2) and not (in_shape and len(in_shape) == 4):
            b = quantize_input_sequence(
                arr, float(in_scale), int(in_zp), in_dt
            ).reshape(-1).tobytes()
        else:
            sample = arr if arr.ndim == 4 else arr[np.newaxis, ...]
            b = quantize_input_nchw_to_nhwc(
                sample[:1], float(in_scale), int(in_zp), in_dt
            ).reshape(-1).tobytes()
    else:
        b = arr.astype(in_np_dt).reshape(-1).tobytes()

    if len(b) != expected_len:
        raise ValueError(f"Quantized input length {len(b)} != model input_bytes {expected_len}.")
    return b


def _coerce_input_bytes(raw_input, model_meta: dict) -> bytes:
    return _coerce_single_input_bytes(raw_input, model_meta)


def _coerce_input_blobs(raw_input, model_meta: dict) -> list[bytes]:
    """Coerce single- or multi-input payloads (`bytes`/`ndarray`/`.npy`/`.npz`/`list`/`dict`) into ordered byte blobs."""
    in_bindings = list(model_meta.get("inputs") or [])
    if not in_bindings:
        in_bindings = [{
            "name":       "input",
            "dtype":      model_meta.get("input_dtype", "INT8"),
            "zp":         model_meta.get("input_zp", 0),
            "scale":      model_meta.get("input_scale"),
            "shape":      model_meta.get("input_nchw_shape"),
            "byte_size":  int(model_meta["input_bytes"]),
        }]

    if len(in_bindings) == 1:
        b0 = in_bindings[0]
        if isinstance(raw_input, dict):
            if b0["name"] in raw_input:
                val = raw_input[b0["name"]]
            elif len(raw_input) == 1:
                val = next(iter(raw_input.values()))
            else:
                raise KeyError(f"Missing required input '{b0['name']}' in dict input {list(raw_input.keys())}.")
        elif isinstance(raw_input, (list, tuple)):
            if len(raw_input) != 1:
                raise ValueError(f"Model expects 1 input, got {len(raw_input)}.")
            val = raw_input[0]
        else:
            val = raw_input
        merged_meta = {**model_meta, **{k: v for k, v in b0.items() if v is not None}}
        return [_coerce_single_input_bytes(val, merged_meta)]

    if isinstance(raw_input, (str, os.PathLike)):
        p = Path(raw_input).resolve()
        if p.suffix.lower() != ".npz":
            raise ValueError(
                f"Multi-input model requires dict, list/tuple, or `.npz` archive; got single file {p}."
            )
        npz = np.load(p)
        non_label_keys = [k for k in npz.files if k != "labels_i64"]
        items: list = []
        for idx, b in enumerate(in_bindings):
            if b["name"] in npz:
                arr = npz[b["name"]]
            elif len(non_label_keys) == len(in_bindings):
                arr = npz[non_label_keys[idx]]
            else:
                raise KeyError(f"Missing input '{b['name']}' in `.npz` archive {p} (keys: {non_label_keys}).")
            b_shp = b.get("shape") or []
            if arr.ndim >= 2 and b_shp and (len(arr.shape) == len(b_shp) + 1 or (int(b_shp[0]) == 1 and arr.shape[0] > 1)):
                arr = arr[0]
            items.append(arr)
        return [_coerce_single_input_bytes(v, b) for v, b in zip(items, in_bindings)]

    if isinstance(raw_input, dict):
        blobs = []
        for b in in_bindings:
            if b["name"] not in raw_input:
                raise KeyError(f"Missing required input '{b['name']}' (provided: {list(raw_input.keys())}).")
            blobs.append(_coerce_single_input_bytes(raw_input[b["name"]], b))
        return blobs

    if isinstance(raw_input, (list, tuple)):
        if len(raw_input) != len(in_bindings):
            raise ValueError(f"Model expects {len(in_bindings)} inputs, got {len(raw_input)}.")
        return [_coerce_single_input_bytes(v, b) for v, b in zip(raw_input, in_bindings)]

    raise ValueError(
        f"Multi-input model ({len(in_bindings)} inputs) requires dict, list/tuple, or `.npz`; "
        f"got {type(raw_input).__name__}."
    )


# Deployment Bundle Generator ----------------------------------------------------------------------

def _resolve_bundle_jtag_cable(
    cable: str | None,
    sources: list,
    *,
    required: bool,
) -> str | None:
    """Return the JTAG cable: explicit `cable`, else the first `sources` entry carrying `jtag_cable` metadata.

    When nothing resolves, raise `ValueError` if the bundle ships a bitstream (`required`), else return `None`
    (the cable is only used to program `fpga.bit`).
    """
    if cable:
        return str(cable)
    candidates = [s for s in sources if s is not None]
    for src in candidates:
        try:
            return resolve_jtag_cable(None, src)
        except ValueError:
            continue
    if not required:
        return None
    searched = ", ".join(str(c) for c in candidates) or "<no hw-dir / csr.csv / bitstream given>"
    raise ValueError(
        "Cannot determine the JTAG cable for this bundle (no `jtag_cable` in hw_manifest.json / "
        f"bundle_manifest.json and no `litenpu_jtag_cable` constant in csr.csv; searched: {searched}). "
        "Pass --cable <openFPGALoader cable> explicitly (or rebuild the hardware with a current target)."
    )


def create_deployment_bundle(
    *,
    output_dir: Path | str,
    hw_dir: Path | str | None = None,
    bitstream_path: Path | str | None = None,
    bios_path: Path | str | None = None,
    boot_rom_path: Path | str | None = None,
    csr_csv_path: Path | str | None = None,
    hw_config: HardwareConfig | None = None,
    sys_clk_freq: int | None = None,
    main_ram_base: int | None = None,
    models: list[dict] | None = None,
    jobs: list[dict] | None = None,
    port: str | None = None,
    baud: int = 115200,
    cable: str | None = None,
    print_hints: bool = True,
) -> dict:
    """Assemble a board-ready FPGA deployment bundle directory.

    Packages the board bitstream, optional BIOS/boot ROM/CSR metadata, compiled ONNX / `.pkg.bin`
    models, and optional initial input tensors staged into a DDR payload image. `cable` is the
    `openFPGALoader` cable. When `None` it is taken from the board build's `jtag_cable`
    (`hw_manifest.json` / `csr.csv` constant `litenpu_jtag_cable` in `hw_dir`, or next to `csr_csv_path` /
    `bitstream_path`) and recorded as `jtag_cable` in `bundle_manifest.json`. There is no board default: a
    bundle that ships a bitstream but has no resolvable cable raises `ValueError` (pass `cable` / `--cable`).
    """
    if port is None:
        port = "/dev/ttyUSB0"
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    soc_meta = parse_soc_metadata(hw_dir) if hw_dir is not None else {}

    resolved_csr      = str(Path(csr_csv_path).resolve()) if csr_csv_path else soc_meta.get("csr_csv_path")
    resolved_bit      = str(Path(bitstream_path).resolve()) if bitstream_path else soc_meta.get("bitstream_path")
    resolved_spi      = soc_meta.get("spi_bitstream_path")
    resolved_bios     = str(Path(bios_path).resolve()) if bios_path else soc_meta.get("bios_bin_path")
    resolved_boot_rom = str(Path(boot_rom_path).resolve()) if boot_rom_path else soc_meta.get("boot_rom_path")

    # Fail fast (before compiling models) when a bundle that ships a bitstream has no known JTAG cable.
    jtag_cable = _resolve_bundle_jtag_cable(
        cable,
        [hw_dir, csr_csv_path, bitstream_path],
        required=bool(resolved_bit and Path(resolved_bit).is_file()),
    )

    if hw_config is not None:
        resolved_cfg = hw_config
    elif hw_dir is not None:
        resolved_cfg = load_hw_config_from_dir(hw_dir)
    elif resolved_csr is not None:
        resolved_cfg = load_hw_config_from_dir(resolved_csr)
    else:
        resolved_cfg = HardwareConfig()

    if sys_clk_freq is None:
        if "sys_clk_freq" in soc_meta:
            sys_clk_freq = int(soc_meta["sys_clk_freq"])
        elif resolved_csr is not None:
            _c, consts   = parse_csr_csv(resolved_csr)
            sys_clk_freq = int(consts.get("config_clock_frequency", 100_000_000))
        else:
            sys_clk_freq = 100_000_000

    if main_ram_base is None:
        if "main_ram_base" in soc_meta:
            main_ram_base = int(soc_meta["main_ram_base"])
        elif resolved_csr is not None:
            regs          = parse_csr_regions(resolved_csr)
            main_ram_base = regs.get("main_ram", (0x40000000, 0))[0]
        else:
            main_ram_base = 0x40000000

    if "main_ram_size" in soc_meta:
        main_ram_size = int(soc_meta["main_ram_size"])
    elif resolved_csr is not None:
        regs_sz       = parse_csr_regions(resolved_csr)
        main_ram_size = regs_sz.get("main_ram", (main_ram_base, 0))[1]
    else:
        main_ram_size = 0

    resolved_cfg.validate()

    # Stage models & optional initial jobs into DDR layout.
    max_arena_req = 0x00080000
    models_dir    = out_dir / "models"
    resolved_models: list[tuple[str, bytes, dict]] = []
    for entry in (models or []):
        m_name, pkg_bytes, m_meta = _resolve_model_entry(entry, resolved_cfg, models_dir)
        resolved_models.append((m_name, pkg_bytes, m_meta))
        max_arena_req = max(max_arena_req, int(m_meta["arena_bytes"]))

    default_arena_addr  = main_ram_base + 0x00080000
    default_arena_bytes = max(0x00080000, ((max_arena_req + 0xFFFF) // 0x10000) * 0x10000)
    payload_base        = max(main_ram_base + 0x00100000, default_arena_addr + default_arena_bytes)

    stager = DDRMemoryStager(
        main_ram_base       = main_ram_base,
        default_arena_addr  = default_arena_addr,
        default_arena_bytes = default_arena_bytes,
        payload_base        = payload_base,
    )

    models_manifest: dict[str, dict] = {}
    for m_name, pkg_bytes, m_meta in resolved_models:
        pkg_addr = stager.stage_bytes(f"model_{m_name}_pkg", pkg_bytes)
        models_manifest[m_name] = {
            "name":                  m_name,
            "pkg_relpath":           f"models/{m_name}.pkg.bin",
            "meta_relpath":          f"models/{m_name}_meta.json",
            "pkg_addr":              pkg_addr,
            "pkg_offset_in_payload": pkg_addr - stager.payload_base,
            "pkg_bytes":             len(pkg_bytes),
            "pkg_crc32":             f"0x{compute_crc32(pkg_bytes):08x}",
            "required_features":       m_meta.get("required_features", "CORE_BASE"),
            "required_feature_mask":   int(m_meta.get("required_feature_mask", 0)),
            "num_inputs":              int(m_meta.get("num_inputs", 1)),
            "num_outputs":             int(m_meta.get("num_outputs", 1)),
            "num_io_bindings":         int(m_meta.get("num_io_bindings", 0)),
            "input_names":             list(m_meta.get("input_names") or []),
            "output_names":            list(m_meta.get("output_names") or []),
            "inputs":                  list(m_meta.get("inputs") or []),
            "outputs":                 list(m_meta.get("outputs") or []),
            "input_dtype":             m_meta.get("input_dtype", "INT8"),
            "output_dtype":            m_meta.get("output_dtype", "INT8"),
            "input_nchw_shape":        m_meta.get("input_nchw_shape"),
            "output_shape":            m_meta.get("output_shape"),
            "input_bytes":             int(m_meta["input_bytes"]),
            "output_bytes":            int(m_meta["output_bytes"]),
            "arena_bytes":             int(m_meta["arena_bytes"]),
            "num_layers":              int(m_meta["num_layers"]),
            "input_scale":             m_meta.get("input_scale"),
            "input_zp":                int(m_meta["input_zp"]),
            "output_scale":            m_meta.get("output_scale"),
            "output_zp":                int(m_meta["output_zp"]),
            "logical_ops_per_inf":     int(m_meta["logical_ops_per_inf"]),
            "padded_ops_per_inf":      int(m_meta["padded_ops_per_inf"]),
            "logical_w4_macs_per_inf": int(m_meta.get("logical_w4_macs_per_inf", 0)),
            "padded_w4_macs_per_inf":  int(m_meta.get("padded_w4_macs_per_inf", 0)),
            "extra_meta":              m_meta.get("extra_meta") or {},
        }

    input_dedup_cache: dict[tuple[str, int, bytes], int] = {}
    jobs_manifest: list[dict] = []

    for idx, j_spec in enumerate(jobs or []):
        m_name = str(j_spec["model"])
        if m_name not in models_manifest:
            raise KeyError(f"Job {idx} references unknown model '{m_name}' (staged: {list(models_manifest)}).")
        m_info = models_manifest[m_name]
        raw_in = j_spec["inputs"] if "inputs" in j_spec else j_spec["input"]
        in_blobs = _coerce_input_blobs(raw_in, m_info)

        job_id      = int(j_spec["job_id"]) if j_spec.get("job_id") is not None else (idx + 1)
        priority    = int(j_spec.get("priority", 0))
        max_k_chunk = int(j_spec.get("max_k_chunk", 0))
        run_name    = str(j_spec.get("run_name") or m_name)

        num_inputs  = int(m_info.get("num_inputs", 1))
        num_outputs = int(m_info.get("num_outputs", 1))
        is_multi_io = (num_inputs != 1 or num_outputs != 1)

        if not is_multi_io:
            in_blob   = in_blobs[0]
            dedup_key = (m_name, 0, in_blob)
            if dedup_key not in input_dedup_cache:
                input_dedup_cache[dedup_key] = stager.stage_bytes(f"{m_name}_in_{len(input_dedup_cache)}", in_blob)
            in_addr   = input_dedup_cache[dedup_key]
            out_len   = int(m_info["output_bytes"])
            out_addr  = stager.alloc_buffer(f"job_{idx}_out", out_len, fill=0x5A)

            jobs_manifest.append({
                "slot_idx":                 idx,
                "job_id":                   job_id,
                "run_name":                 run_name,
                "model":                    m_name,
                "max_k_chunk":              max_k_chunk,
                "priority":                 priority,
                "pkg_addr":                 int(m_info["pkg_addr"]),
                "pkg_bytes":                int(m_info["pkg_bytes"]),
                "input_addr":               in_addr,
                "input_offset_in_payload":  in_addr - stager.payload_base,
                "input_bytes":              len(in_blob),
                "output_addr":              out_addr,
                "output_offset_in_payload": out_addr - stager.payload_base,
                "output_bytes":             out_len,
                "label":                    j_spec.get("label"),
            })
        else:
            in_addrs: list[int] = []
            for ii, in_blob in enumerate(in_blobs):
                dedup_key = (m_name, ii, in_blob)
                if dedup_key not in input_dedup_cache:
                    input_dedup_cache[dedup_key] = stager.stage_bytes(
                        f"{m_name}_in{ii}_{len(input_dedup_cache)}", in_blob
                    )
                in_addrs.append(input_dedup_cache[dedup_key])

            out_bindings = list(m_info.get("outputs") or [])
            if not out_bindings:
                out_bindings = [{"byte_size": int(m_info["output_bytes"])}]
            out_sizes = [int(ob["byte_size"]) for ob in out_bindings]
            out_addrs = [
                stager.alloc_buffer(f"job_{idx}_out{oi}", sz, fill=0x00)
                for oi, sz in enumerate(out_sizes)
            ]

            in_addr_table  = (
                stager.stage_bytes(f"job_{idx}_in_tbl", struct.pack(f"<{len(in_addrs)}I", *in_addrs))
                if in_addrs else 0
            )
            out_addr_table = (
                stager.stage_bytes(f"job_{idx}_out_tbl", struct.pack(f"<{len(out_addrs)}I", *out_addrs))
                if out_addrs else 0
            )

            jobs_manifest.append({
                "slot_idx":                  idx,
                "job_id":                    job_id,
                "run_name":                  run_name,
                "model":                     m_name,
                "max_k_chunk":               max_k_chunk,
                "priority":                  priority,
                "multi_io":                  True,
                "pkg_addr":                  int(m_info["pkg_addr"]),
                "pkg_bytes":                 int(m_info["pkg_bytes"]),
                "input_addr":                in_addr_table,
                "input_offset_in_payload":   (in_addr_table - stager.payload_base) if in_addr_table else 0,
                "input_bytes":               sum(len(b) for b in in_blobs),
                "output_addr":               out_addr_table,
                "output_offset_in_payload":  (out_addr_table - stager.payload_base) if out_addr_table else 0,
                "output_bytes":              sum(out_sizes),
                "input_addrs":               in_addrs,
                "input_offsets_in_payload":  [a - stager.payload_base for a in in_addrs],
                "input_sizes":               [len(b) for b in in_blobs],
                "output_addrs":              out_addrs,
                "output_offsets_in_payload": [a - stager.payload_base for a in out_addrs],
                "output_sizes":              out_sizes,
                "in_addr_table":             in_addr_table,
                "out_addr_table":            out_addr_table,
                "label":                     j_spec.get("label"),
            })

    payload_addr, payload_blob = stager.pack_contiguous_payload()

    if main_ram_size > 0:
        ram_end = main_ram_base + main_ram_size
        if stager.default_arena_addr + stager.default_arena_bytes > ram_end:
            raise ValueError(
                f"Default arena [0x{stager.default_arena_addr:08x}..0x{stager.default_arena_addr + stager.default_arena_bytes:08x}) "
                f"exceeds main_ram end 0x{ram_end:08x} ({main_ram_size} B)."
            )
        if payload_blob and (payload_addr + len(payload_blob)) > ram_end:
            raise ValueError(
                f"Payload [0x{payload_addr:08x}..0x{payload_addr + len(payload_blob):08x}) "
                f"exceeds main_ram end 0x{ram_end:08x} ({main_ram_size} B)."
            )

    if payload_blob:
        (out_dir / "payload.bin").write_bytes(payload_blob)

    has_bit = False
    if resolved_bit and Path(resolved_bit).is_file():
        dst_bit = out_dir / "fpga.bit"
        if Path(resolved_bit).resolve() != dst_bit.resolve():
            shutil.copy2(resolved_bit, dst_bit)
        has_bit = True

    has_spi = False
    if resolved_spi and Path(resolved_spi).is_file():
        dst_spi = out_dir / "fpga.bin"
        if Path(resolved_spi).resolve() != dst_spi.resolve():
            shutil.copy2(resolved_spi, dst_spi)
        has_spi = True

    has_bios = False
    if resolved_bios and Path(resolved_bios).is_file():
        dst_bios = out_dir / "bios.bin"
        if Path(resolved_bios).resolve() != dst_bios.resolve():
            shutil.copy2(resolved_bios, dst_bios)
        has_bios = True

    has_boot_rom = False
    if resolved_boot_rom and Path(resolved_boot_rom).is_file():
        dst_boot_rom = out_dir / "pcie_boot_rom.bin"
        if Path(resolved_boot_rom).resolve() != dst_boot_rom.resolve():
            shutil.copy2(resolved_boot_rom, dst_boot_rom)
        has_boot_rom = True

    has_csr = False
    if resolved_csr and Path(resolved_csr).is_file():
        dst_csr = out_dir / "csr.csv"
        if Path(resolved_csr).resolve() != dst_csr.resolve():
            shutil.copy2(resolved_csr, dst_csr)
        has_csr = True

    npu_clk_freq = int(soc_meta.get("npu_clk_freq") or sys_clk_freq)
    if resolved_csr is not None and "npu_clk_freq" not in soc_meta:
        _c_npu, consts_npu = parse_csr_csv(resolved_csr)
        npu_clk_freq = int(consts_npu.get("litenpu_npu_clk_freq", sys_clk_freq))

    bundle_manifest = {
        "version":             1,
        "bundle_dir":          str(out_dir),
        "platform_name":       soc_meta.get("platform_name", "custom"),
        "sys_clk_freq":        int(sys_clk_freq),
        "npu_clk_freq":        int(npu_clk_freq),
        "clock_domain":        str(soc_meta.get("clock_domain", "sys")),
        "dma_mode":            soc_meta.get("dma_mode", "native"),
        "jtag_cable":          jtag_cable,
        "main_ram_base":       stager.main_ram_base,
        "default_arena_addr":  stager.default_arena_addr,
        "default_arena_bytes": stager.default_arena_bytes,
        "payload_base":        payload_addr,
        "payload_bytes":       len(payload_blob),
        "hw_config": {
            "abi_version":            resolved_cfg.abi_version,
            "tile_m":                 resolved_cfg.tile_m,
            "tile_n":                 resolved_cfg.tile_n,
            "tile_k":                 resolved_cfg.tile_k,
            "simd_k":                 resolved_cfg.simd_k,
            "lanes_n":                resolved_cfg.lanes_n,
            "dma_bus_width":          resolved_cfg.dma_bus_width,
            "num_engines":            resolved_cfg.num_engines,
            "features":               resolved_cfg.features_expr,
            "feature_mask":           resolved_cfg.feature_mask,
            "dtype_mask":             resolved_cfg.dtype_mask,
            "sp_linebuf_bytes":       resolved_cfg.sp_linebuf_bytes,
            "pw_chunk_bytes":         resolved_cfg.pw_chunk_bytes,
            "onchip_arena_bytes":     resolved_cfg.onchip_arena_bytes,
            "onchip_arena_kb":        resolved_cfg.onchip_arena_kb,
            "phys_addr_width":        resolved_cfg.phys_addr_width,
            "mem_is_device_local":    resolved_cfg.mem_is_device_local,
            "vram_bytes":             resolved_cfg.vram_bytes,
            "dma_phys_offset":        resolved_cfg.dma_phys_offset,
            "cmdq_fifo_depth":        resolved_cfg.cmdq_fifo_depth,
            "max_ring_order":         resolved_cfg.max_ring_order,
            "w4_dsp_lanes":           resolved_cfg.w4_dsp_lanes,
            "small_ram_style":        resolved_cfg.small_ram_style,
            "norm_max_row_bytes":     resolved_cfg.norm_max_row_bytes,
            "resize_max_pixel_bytes": resolved_cfg.resize_max_pixel_bytes,
        },
        "defaults": {
            "port":  port,
            "baud":  baud,
            "cable": jtag_cable,
        },
        "files": {
            "payload":       "payload.bin" if payload_blob else None,
            "bitstream":     "fpga.bit" if has_bit else None,
            "spi_bitstream": "fpga.bin" if has_spi else None,
            "bios":          "bios.bin" if has_bios else None,
            "boot_rom":      "pcie_boot_rom.bin" if has_boot_rom else None,
            "csr_csv":       "csr.csv"  if has_csr else None,
        },
        "models": models_manifest,
        "jobs":   jobs_manifest,
    }
    (out_dir / "bundle_manifest.json").write_text(
        json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8"
    )

    if print_hints:
        print("=" * 80)
        print(f"LiteNPU Board-Ready Deployment Bundle: {out_dir}")
        print("=" * 80)
        print("DDR Memory Map:")
        print(f"  0x{stager.default_arena_addr:08x}  [default_arena] ({stager.default_arena_bytes:>9,d} B)  Runtime Tensor Arena")
        if payload_blob:
            m_summary = ", ".join(f"{n} ({m['pkg_bytes']}B)" for n, m in models_manifest.items()) or "buffers"
            print(f"  0x{payload_addr:08x}  payload.bin     ({len(payload_blob):>9,d} B)  Models [{m_summary}] + I/O")
        print("-" * 80)
        print("Manual Bring-Up, UART Console & Debug Commands:")
        print(
            format_debug_commands(
                out_dir,
                port          = port,
                baud          = baud,
                cable         = jtag_cable or "<jtag-cable>",
                has_bitstream = has_bit,
                is_bundle     = True,
            )
        )
        print("=" * 80)

    return bundle_manifest


# CLI Entry Point (`deploy/bundle.py`) -------------------------------------------------------------

def _expand_cli_inputs(
    raw_inputs: list[str],
    default_model: str | None,
    samples_cap: int | None,
    max_k_chunk: int,
    priority: int,
) -> list[dict]:
    jobs: list[dict] = []
    for raw in raw_inputs:
        if "=" in raw:
            m_name, rhs = raw.split("=", 1)
            target_model = m_name.strip()
        else:
            rhs = raw
            target_model = default_model
        if not target_model:
            raise ValueError(f"Input '{raw}' must specify `<model_name>=<path>` when multiple models are bundled.")

        path = Path(rhs).expanduser().resolve()
        if not path.exists() and "," in rhs:
            parts = [Path(p.strip()).expanduser().resolve() for p in rhs.split(",") if p.strip()]
            if len(parts) > 1:
                jobs.append({
                    "model":       target_model,
                    "input":       parts,
                    "run_name":    target_model,
                    "max_k_chunk": max_k_chunk,
                    "priority":    priority,
                })
                continue

        if path.suffix.lower() in (".npy", ".npz"):
            if path.suffix.lower() == ".npy":
                arr    = np.load(path)
                labels = None
            else:
                npz    = np.load(path)
                labels = npz["labels_i64"] if "labels_i64" in npz else None
                if "inputs_i32" in npz:
                    arr = npz["inputs_i32"]
                elif "inputs_u8" in npz:
                    arr = npz["inputs_u8"]
                elif "inputs_i8" in npz:
                    arr = npz["inputs_i8"]
                elif "inputs_fp32" in npz:
                    arr = npz["inputs_fp32"]
                else:
                    non_label_keys = [k for k in npz.files if k != "labels_i64"]
                    if len(non_label_keys) > 1:
                        first_arr = npz[non_label_keys[0]]
                        if (
                            all(npz[k].ndim >= 2 and npz[k].shape[0] == first_arr.shape[0] for k in non_label_keys)
                            and (first_arr.shape[0] > 1 or samples_cap is not None)
                        ):
                            count = first_arr.shape[0] if samples_cap is None else min(int(samples_cap), first_arr.shape[0])
                            for s in range(count):
                                jobs.append({
                                    "model":       target_model,
                                    "input":       {k: npz[k][s] for k in non_label_keys},
                                    "run_name":    target_model,
                                    "max_k_chunk": max_k_chunk,
                                    "priority":    priority,
                                    "label":       int(labels[s]) if labels is not None and s < len(labels) else None,
                                })
                            continue
                        jobs.append({
                            "model":       target_model,
                            "input":       path,
                            "run_name":    target_model,
                            "max_k_chunk": max_k_chunk,
                            "priority":    priority,
                        })
                        continue
                    arr = npz[non_label_keys[0]]
            if arr.ndim >= 2:
                count = arr.shape[0] if samples_cap is None else min(int(samples_cap), arr.shape[0])
                for s in range(count):
                    jobs.append({
                        "model":       target_model,
                        "input":       arr[s],
                        "run_name":    target_model,
                        "max_k_chunk": max_k_chunk,
                        "priority":    priority,
                        "label":       int(labels[s]) if labels is not None and s < len(labels) else None,
                    })
                continue
        jobs.append({
            "model":       target_model,
            "input":       path,
            "run_name":    target_model,
            "max_k_chunk": max_k_chunk,
            "priority":    priority,
        })
    return jobs


def resolve_cli_hw_config_override(
    *,
    hw_dir: Path | None = None,
    csr_csv: Path | None = None,
    features: str | None = None,
    tile_m: int | None = None,
    tile_n: int | None = None,
    tile_k: int | None = None,
    simd_k: int | None = None,
    lanes_n: int | None = None,
    dma_bus_width: int | None = None,
) -> HardwareConfig | None:
    """Resolve and validate CLI `HardwareConfig` overrides against `--hw-dir` / `--csr-csv`."""
    if not any(
        v is not None for v in (features, tile_m, tile_n, tile_k, simd_k, lanes_n, dma_bus_width)
    ):
        return None

    has_hw_src = (hw_dir is not None) or (csr_csv is not None)
    if hw_dir is not None:
        base_cfg = load_hw_config_from_dir(hw_dir)
        src_desc = f"--hw-dir {hw_dir}"
    elif csr_csv is not None:
        base_cfg = load_hw_config_from_dir(csr_csv)
        src_desc = f"--csr-csv {csr_csv}"
    else:
        base_cfg = HardwareConfig()
        src_desc = "default HardwareConfig"

    replace_kw: dict[str, object] = {}
    geom_overrides = (
        ("tile_m",        "--tile-m",        tile_m),
        ("tile_n",        "--tile-n",        tile_n),
        ("tile_k",        "--tile-k",        tile_k),
        ("simd_k",        "--simd-k",        simd_k),
        ("lanes_n",       "--lanes-n",       lanes_n),
        ("dma_bus_width", "--dma-bus-width", dma_bus_width),
    )
    for field_name, flag_name, cli_val in geom_overrides:
        if cli_val is not None:
            base_val = int(getattr(base_cfg, field_name))
            if has_hw_src and int(cli_val) != base_val:
                raise ValueError(
                    f"Requested {flag_name}={cli_val} conflicts with hardware {field_name}={base_val} from {src_desc}."
                )
            replace_kw[field_name] = int(cli_val)

    if features is not None:
        parsed_feats = HWFeature.parse(features)
        if has_hw_src and (int(parsed_feats) & ~base_cfg.feature_mask) != 0:
            raise ValueError(
                f"Requested --features {HWFeature.format_expr(parsed_feats)!r} (0x{int(parsed_feats):04x}) "
                f"is not supported by {src_desc} "
                f"({base_cfg.features_expr!r}, 0x{base_cfg.feature_mask:04x})."
            )
        replace_kw["features"] = parsed_feats
        if has_hw_src:
            derived  = _derive_dtypes_for_features(parsed_feats)
            narrowed = tuple(dt for dt in base_cfg.supported_dtypes if dt in derived)
            replace_kw["supported_dtypes"] = narrowed if narrowed else (DType.INT8,)
        else:
            replace_kw["supported_dtypes"] = None

    hw_override = dataclasses.replace(base_cfg, **replace_kw)
    hw_override.validate()
    return hw_override


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Generate a board-ready FPGA deployment directory (bitstream + models + optional staged input payload).",
    )
    p.add_argument("--output-dir",     required=True, type=Path, help="Destination deployment bundle directory.")
    p.add_argument("--hw-dir",         default=None, type=Path,  help="Board hardware directory from `deploy/build_hw.py` (or LiteX SoC build dir).")
    p.add_argument("--bitstream",      default=None, type=Path,  help="Explicit FPGA SRAM `.bit` file path.")
    p.add_argument("--bios",           default=None, type=Path,  help="Optional LiteX ROM `bios.bin` path to archive in bundle.")
    p.add_argument("--boot-rom",       default=None, type=Path,  help="Optional production boot ROM `.bin` path to archive in bundle.")
    p.add_argument("--csr-csv",        default=None, type=Path,  help="Optional LiteX `csr.csv` path for hardware config auto-detection.")
    p.add_argument("--model",          action="append", default=[], help="Model `<[name=]path>` (`.onnx` or `.pkg.bin`, repeatable).")
    p.add_argument("--input",          action="append", default=[], help="Optional initial input tensor `<[model=]path>` (`.npy`/`.npz`/`.bin`, repeatable).")
    p.add_argument("--samples",        default=None, type=int,   help="Max batch samples to stage per `.npy`/`.npz` input.")
    p.add_argument("--max-k-chunk",    default=0, type=int,      help="Optional `max_k_chunk` metadata on staged input jobs.")
    p.add_argument("--priority",       default=0, type=int,      help="Priority metadata for staged input jobs.")
    p.add_argument("--features",       default=None, type=str,   help="Optional `HWFeature` override when `--hw-dir` is omitted.")
    p.add_argument("--tile-m",         default=None, type=int)
    p.add_argument("--tile-n",         default=None, type=int)
    p.add_argument("--tile-k",         default=None, type=int)
    p.add_argument("--simd-k",         default=None, type=int)
    p.add_argument("--lanes-n",        default=None, type=int)
    p.add_argument("--dma-bus-width",  default=None, type=int)
    p.add_argument("--port",           default="/dev/ttyUSB0",                                 help="Default UART port shown in helper commands.")
    p.add_argument("--baud",           default=115200, type=int, help="Default UART baudrate shown in helper commands.")
    p.add_argument("--cable",          default=None,             help="openFPGALoader cable shown in helper commands (default: `jtag_cable` from the board build's hw_manifest.json / csr.csv).")
    p.add_argument("--quiet",          action="store_true",      help="Suppress summary & helper commands on stdout.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    models_list: list[dict] = []
    for raw_m in args.model:
        m_name, m_path = _parse_named_arg(raw_m, default_stem=True)
        models_list.append({"name": m_name, "path": m_path})

    default_model = models_list[0]["name"] if len(models_list) == 1 else None
    jobs_list     = _expand_cli_inputs(
        args.input,
        default_model = default_model,
        samples_cap   = args.samples,
        max_k_chunk   = args.max_k_chunk,
        priority      = args.priority,
    )

    hw_override = resolve_cli_hw_config_override(
        hw_dir        = args.hw_dir,
        csr_csv       = args.csr_csv,
        features      = args.features,
        tile_m        = args.tile_m,
        tile_n        = args.tile_n,
        tile_k        = args.tile_k,
        simd_k        = args.simd_k,
        lanes_n       = args.lanes_n,
        dma_bus_width = args.dma_bus_width,
    )

    create_deployment_bundle(
        output_dir     = args.output_dir,
        hw_dir         = args.hw_dir,
        bitstream_path = args.bitstream,
        bios_path      = args.bios,
        boot_rom_path  = args.boot_rom,
        csr_csv_path   = args.csr_csv,
        hw_config      = hw_override,
        models         = models_list,
        jobs           = jobs_list,
        port           = args.port,
        baud           = args.baud,
        cable          = args.cable,
        print_hints    = not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
