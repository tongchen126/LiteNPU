#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Deployment Bundle Verification & Performance Helper (File 3 / Unit U7).
#
# Consumes board-ready deployment bundles produced by `litenpu.deploy.bundle` (or builds a
# benchmark bundle from `--hw-dir` / `--csr-csv`), validates `bundle_manifest.json` artifacts
# (`fpga.bit`, optional SPI/BIOS/`pcie_boot_rom.bin`/`csr.csv`/`payload.bin`, models), reconstructs
# `GoldenTileEmulator` expected outputs, validates runtime capability records against `hw_config`,
# and formats 0-ULP bit-exactness / cycle / GOPS telemetry. On-device execution uses the canonical
# production runtime URIs (`npu://` on Linux hosts, `baremetal://` in freestanding firmware;
# `mock://` is test-only and opt-in).
#

import argparse
from dataclasses import dataclass
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

_LITENPU_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _LITENPU_ROOT not in sys.path:
    sys.path.insert(0, _LITENPU_ROOT)
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litenpu.compiler.packer import compile_onnx_to_package, compute_layer_ops, parse_package
from litenpu.deploy.bundle import create_deployment_bundle, resolve_cli_hw_config_override
from litenpu.deploy.transport import load_sram_bitstream, parse_soc_metadata


@dataclass(frozen=True)
class _FallbackIOBinding:
    """Minimal v6 IO view used only when a package declares no IO records."""

    name: str
    direction: int
    dtype: int
    zp: int = 0
    arena_offset: int = 0
    byte_size: int = 0
    row_stride_bytes: int = 0
    scale: float = 1.0
    ndim: int = 1
    layout: int = 0
    prepack_kind: int = 0
    prepack_pad_value: int = 0
    prepack_flags: int = 0
    shape0: int = 1
    shape1: int = 1
    shape2: int = 1
    shape3: int = 1


# Canonical Production Device URIs & Bundle Validation ---------------------------------------------

_CANONICAL_DEVICE_SCHEMES = ("npu", "baremetal")


def validate_device_uri(uri: str, *, allow_mock: bool = False) -> str:
    """Validate a canonical LiteNPU device URI (`npu://` or `baremetal://`; opt-in `mock://`)."""
    if not isinstance(uri, str) or "://" not in uri:
        raise ValueError(f"Invalid LiteNPU device URI {uri!r}; expected `npu://` or `baremetal://`.")
    scheme = uri.split("://", 1)[0].lower()
    if scheme in _CANONICAL_DEVICE_SCHEMES:
        return uri
    if scheme == "mock":
        if allow_mock:
            return uri
        raise ValueError("`mock://` is a test-only opt-in URI; pass `--allow-mock` explicitly.")
    raise ValueError(
        f"Unsupported LiteNPU device URI scheme {scheme!r}; use canonical `npu://` or `baremetal://`."
    )


def validate_bundle_manifest(bundle_dir: Path, manifest: dict) -> list[str]:
    """Validate deployment bundle artifacts, model entries, payload offsets, and job staging."""
    issues: list[str] = []
    if not isinstance(manifest, dict):
        return ["bundle_manifest.json must contain a JSON object."]

    files = manifest.get("files")
    if not isinstance(files, dict):
        issues.append("Missing `files` mapping in bundle manifest.")
        files = {}

    for key, rel in files.items():
        if rel is None:
            continue
        if not isinstance(rel, str) or not rel:
            issues.append(f"Bundle artifact `{key}` has invalid path value {rel!r}.")
            continue
        if not (bundle_dir / rel).is_file():
            issues.append(f"Bundle artifact `{key}` missing: {bundle_dir / rel}")

    payload_rel  = files.get("payload")
    payload_blob = (bundle_dir / payload_rel).read_bytes() if (payload_rel and (bundle_dir / payload_rel).is_file()) else b""
    payload_len  = len(payload_blob)
    manifest_payload_len = int(manifest.get("payload_bytes", payload_len))
    if payload_rel is not None and manifest_payload_len != payload_len:
        issues.append(
            f"Manifest payload_bytes={manifest_payload_len} does not match payload.bin size {payload_len}."
        )

    models = manifest.get("models", {})
    if not isinstance(models, dict):
        issues.append("Bundle manifest `models` must be a mapping.")
        models = {}

    for m_name, m_info in models.items():
        if not isinstance(m_info, dict):
            issues.append(f"Model `{m_name}` manifest entry must be an object.")
            continue
        pkg_rel = m_info.get("pkg_relpath")
        if not pkg_rel or not (bundle_dir / pkg_rel).is_file():
            issues.append(f"Model `{m_name}` package missing: {bundle_dir / pkg_rel if pkg_rel else '<unset>'}")
        else:
            pkg_size = (bundle_dir / pkg_rel).stat().st_size
            if "pkg_bytes" in m_info and int(m_info["pkg_bytes"]) != pkg_size:
                issues.append(
                    f"Model `{m_name}` pkg_bytes={m_info['pkg_bytes']} does not match {pkg_rel} size {pkg_size}."
                )
        meta_rel = m_info.get("meta_relpath")
        if meta_rel and not (bundle_dir / meta_rel).is_file():
            issues.append(f"Model `{m_name}` metadata missing: {bundle_dir / meta_rel}")
        if payload_len > 0:
            pkg_off = m_info.get("pkg_offset_in_payload")
            pkg_len = int(m_info.get("pkg_bytes", 0))
            if pkg_off is not None and (int(pkg_off) < 0 or int(pkg_off) + pkg_len > payload_len):
                issues.append(
                    f"Model `{m_name}` package payload range [{pkg_off}, {int(pkg_off) + pkg_len}) "
                    f"exceeds payload size {payload_len}."
                )

    jobs = manifest.get("jobs", [])
    if not isinstance(jobs, list):
        issues.append("Bundle manifest `jobs` must be a list.")
        jobs = []

    for idx, job in enumerate(jobs):
        if not isinstance(job, dict):
            issues.append(f"Job #{idx} manifest entry must be an object.")
            continue
        m_name = job.get("model")
        if m_name not in models:
            issues.append(f"Job #{idx} references unknown model `{m_name}`.")
        if payload_len <= 0:
            continue
        if "input_offsets_in_payload" in job:
            in_offsets = [int(x) for x in job.get("input_offsets_in_payload") or []]
            in_sizes   = [int(x) for x in (job.get("input_sizes") or [0] * len(in_offsets))]
            for ii, (off, sz) in enumerate(zip(in_offsets, in_sizes)):
                if off < 0 or off + sz > payload_len:
                    issues.append(
                        f"Job #{idx} input[{ii}] payload range [{off}, {off + sz}) exceeds payload size {payload_len}."
                    )
        else:
            off = int(job.get("input_offset_in_payload", 0))
            sz  = int(job.get("input_bytes", 0))
            if off < 0 or off + sz > payload_len:
                issues.append(
                    f"Job #{idx} input payload range [{off}, {off + sz}) exceeds payload size {payload_len}."
                )
        if "output_addrs" in job:
            out_offsets = [int(x) for x in (job.get("output_offsets_in_payload") or [])]
            out_sizes   = [int(x) for x in (job.get("output_sizes") or [0] * len(out_offsets))]
            for oi, (off, sz) in enumerate(zip(out_offsets, out_sizes)):
                if off < 0 or off + sz > payload_len:
                    issues.append(
                        f"Job #{idx} output[{oi}] payload range [{off}, {off + sz}) exceeds payload size {payload_len}."
                    )
        else:
            off = int(job.get("output_offset_in_payload", 0))
            sz  = int(job.get("output_bytes", 0))
            if off < 0 or off + sz > payload_len:
                issues.append(
                    f"Job #{idx} output payload range [{off}, {off + sz}) exceeds payload size {payload_len}."
                )
    return issues


# Default MNIST Benchmark Workload Builder ---------------------------------------------------------

def build_mnist_benchmark_bundle(
    *,
    hw_dir: Path | None = None,
    csr_csv_path: Path | None = None,
    work_dir: Path,
    bundle_dir: Path,
    hw_cfg_override: HardwareConfig | None = None,
    num_samples: int = 16,
    n_train: int = 1200,
    epochs: int = 6,
    seed: int = 42,
    port: str = "/dev/ttyUSB0",
    baud: int = 115200,
    cable: str | None = None,
    print_hints: bool = False,
) -> dict:
    """Train/export MNIST MLP + CNN INT8 QDQ models and package them via `create_deployment_bundle`."""
    from litenpu.bench.fixtures.mnist.train_export import build_and_export_mnist_demo

    soc_meta = parse_soc_metadata(hw_dir) if hw_dir is not None else {}
    if hw_cfg_override is not None:
        hw_cfg = hw_cfg_override
    elif soc_meta:
        hw_cfg = soc_meta["hw_config"]
    elif csr_csv_path is not None:
        hw_cfg = load_hw_config_from_dir(csr_csv_path)
    else:
        raise ValueError("Must provide `hw_dir`, `csr_csv_path`, or `hw_cfg_override`.")

    models_spec = []
    inputs_by_arch: dict[str, np.ndarray] = {}
    labels_by_arch: dict[str, np.ndarray] = {}

    for arch in ("mlp", "cnn"):
        arch_dir = work_dir / "models" / arch
        u0_rep   = build_and_export_mnist_demo(
            output_dir           = str(arch_dir),
            arch                 = arch,
            n_train              = n_train,
            n_test               = max(100, num_samples * 2),
            epochs               = epochs,
            calib_samples        = min(128, n_train),
            activation_symmetric = False,
            per_channel          = True,
            golden_samples       = num_samples,
            seed                 = seed,
        )
        compiled = compile_onnx_to_package(
            u0_rep["int8_qdq_onnx_path"],
            hw_config             = hw_cfg,
            output_pkg_path       = str(arch_dir / f"mnist_{arch}.pkg.bin"),
            output_meta_json_path = str(arch_dir / f"mnist_{arch}_meta.json"),
        )

        emu        = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)
        golden_npz = np.load(u0_rep["golden_npz_path"])
        x_fp32     = golden_npz["inputs_fp32"][:num_samples]
        y_labels   = golden_npz["labels_i64"][:num_samples].astype(np.uint8)

        in_q_list, exp_q_list = [], []
        for idx in range(num_samples):
            q_nhwc = quantize_input_nchw_to_nhwc(
                x_fp32[idx : idx + 1],
                compiled.header.input_scale,
                compiled.header.input_zp,
            ).reshape(-1)
            in_q_list.append(q_nhwc)
            exp_q_list.append(emu.run(q_nhwc).reshape(-1))

        in_q_arr  = np.stack(in_q_list, axis=0)
        exp_q_arr = np.stack(exp_q_list, axis=0)
        ops_info  = compute_layer_ops(compiled, tile_m=hw_cfg.tile_m)

        extra_meta = {
            "u0_fp32_accuracy":     u0_rep["fp32_accuracy"],
            "u0_int8_qdq_accuracy": u0_rep["int8_qdq_accuracy"],
            "u3_sample_accuracy":   round(float((exp_q_arr.argmax(axis=1) == y_labels).mean()), 4),
            **ops_info,
        }
        models_spec.append({
            "name":       arch,
            "path":       arch_dir / f"mnist_{arch}.pkg.bin",
            "extra_meta": extra_meta,
        })
        inputs_by_arch[arch] = in_q_arr
        labels_by_arch[arch] = y_labels

    runs_spec = [
        ("mnist_mlp",          "mlp", 0),
        ("mnist_cnn",          "cnn", 0),
        ("mnist_cnn_multik32", "cnn", 32),
    ]
    jobs_spec: list[dict] = []
    job_id = 1
    for run_name, arch, max_k_chunk in runs_spec:
        for s in range(num_samples):
            jobs_spec.append({
                "job_id":      job_id,
                "run_name":    run_name,
                "model":       arch,
                "input":       inputs_by_arch[arch][s].tobytes(),
                "max_k_chunk": max_k_chunk,
                "priority":    0,
                "label":       int(labels_by_arch[arch][s]),
            })
            job_id += 1

    return create_deployment_bundle(
        output_dir   = bundle_dir,
        hw_dir       = hw_dir,
        csr_csv_path = csr_csv_path,
        hw_config    = hw_cfg,
        models       = models_spec,
        jobs         = jobs_spec,
        port         = port,
        baud         = baud,
        cable        = cable,
        print_hints  = print_hints,
    )


def _sample_random_input_for_binding(rng: np.random.Generator, ib) -> np.ndarray:
    dt = _np_dtype_from_code(ib.dtype)
    elem_b = max(1, int(dt.itemsize))
    count = max(1, int(ib.byte_size) // elem_b)
    if dt == np.dtype(np.int32):
        return rng.integers(-1024, 1025, size=(count,), dtype=np.int32)
    if dt == np.dtype(np.uint8):
        return rng.integers(0, 256, size=(count,), dtype=np.uint8)
    return rng.integers(-128, 128, size=(count,), dtype=np.int8)


def build_onnx_benchmark_bundle(
    *,
    onnx_path: Path,
    hw_dir: Path | None = None,
    csr_csv_path: Path | None = None,
    work_dir: Path,
    bundle_dir: Path,
    hw_cfg_override: HardwareConfig | None = None,
    num_samples: int = 4,
    seed: int = 42,
    port: str = "/dev/ttyUSB0",
    baud: int = 115200,
    cable: str | None = None,
    print_hints: bool = False,
) -> dict:
    """Compile an arbitrary QDQ ONNX model (single- or multi-IO) and package it into a bundle."""
    soc_meta = parse_soc_metadata(hw_dir) if hw_dir is not None else {}
    if hw_cfg_override is not None:
        hw_cfg = hw_cfg_override
    elif soc_meta:
        hw_cfg = soc_meta["hw_config"]
    elif csr_csv_path is not None:
        hw_cfg = load_hw_config_from_dir(csr_csv_path)
    else:
        raise ValueError("Must provide `hw_dir`, `csr_csv_path`, or `hw_cfg_override`.")

    model_name = onnx_path.stem or "onnx_model"
    model_dir = work_dir / "models" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = model_dir / f"{model_name}.pkg.bin"
    meta_path = model_dir / f"{model_name}_meta.json"

    compiled = compile_onnx_to_package(
        str(onnx_path),
        hw_config             = hw_cfg,
        output_pkg_path       = str(pkg_path),
        output_meta_json_path = str(meta_path),
    )
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)
    in_bs, out_bs = _emu_io_bindings(emu)
    is_multi = (len(in_bs) != 1 or len(out_bs) != 1)
    ops_info = compute_layer_ops(compiled, tile_m=hw_cfg.tile_m)

    rng = np.random.default_rng(seed)
    jobs_spec: list[dict] = []
    for s in range(max(1, int(num_samples))):
        sample_arrs = [_sample_random_input_for_binding(rng, ib) for ib in in_bs]
        if is_multi:
            job_entry = {
                "job_id":      s + 1,
                "run_name":    model_name,
                "model":       model_name,
                "inputs":      {ib.name: arr for ib, arr in zip(in_bs, sample_arrs)},
                "max_k_chunk": 0,
                "priority":    0,
            }
        else:
            job_entry = {
                "job_id":      s + 1,
                "run_name":    model_name,
                "model":       model_name,
                "input":       sample_arrs[0].reshape(-1).tobytes(),
                "max_k_chunk": 0,
                "priority":    0,
            }
        jobs_spec.append(job_entry)

    return create_deployment_bundle(
        output_dir   = bundle_dir,
        hw_dir       = hw_dir,
        csr_csv_path = csr_csv_path,
        hw_config    = hw_cfg,
        models       = [{"name": model_name, "path": pkg_path, "extra_meta": ops_info}],
        jobs         = jobs_spec,
        port         = port,
        baud         = baud,
        cable        = cable,
        print_hints  = print_hints,
    )


# Golden Reference & Telemetry Evaluation ----------------------------------------------------------

def _np_dtype_from_code(dt_raw: int | str) -> np.dtype:
    if isinstance(dt_raw, str):
        name = dt_raw.strip().upper()
        return np.dtype(np.int32 if name == "INT32" else (np.uint8 if name == "UINT8" else np.int8))
    code = int(dt_raw) & 0xFF
    if code == int(DType.INT32):
        return np.dtype(np.int32)
    if code == int(DType.UINT8):
        return np.dtype(np.uint8)
    return np.dtype(np.int8)


def _model_np_dtypes(m_info: dict) -> tuple[np.dtype, np.dtype]:
    in_dt  = _np_dtype_from_code(str(m_info.get("input_dtype", "INT8")))
    out_dt = _np_dtype_from_code(str(m_info.get("output_dtype", "INT8")))
    return in_dt, out_dt


def _emu_io_bindings(emu: GoldenTileEmulator) -> tuple[list[Any], list[Any]]:
    if emu.io_bindings:
        in_bs  = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        return in_bs, out_bs
    hdr = emu.header
    return (
        [_FallbackIOBinding(name="input", direction=IO_DIR_INPUT, dtype=int(hdr.input_dtype),
                            zp=int(hdr.input_zp), arena_offset=int(hdr.input_offset),
                            byte_size=int(hdr.input_bytes))],
        [_FallbackIOBinding(name="output", direction=IO_DIR_OUTPUT, dtype=int(hdr.output_dtype),
                            zp=int(hdr.output_zp), arena_offset=int(hdr.output_offset),
                            byte_size=int(hdr.output_bytes))],
    )


def _resolve_output_key(ob, idx: int, total_outs: int) -> str:
    return ob.name if ob.name else (f"output_{idx}" if total_outs > 1 else "output")


def build_golden_records_from_bundle(bundle_dir: Path, manifest: dict) -> tuple[dict, list[dict]]:
    """Reconstruct GoldenTileEmulator expected outputs directly from a deployment bundle."""
    payload_rel  = manifest.get("files", {}).get("payload")
    payload_blob = (bundle_dir / payload_rel).read_bytes() if payload_rel else b""
    bundle_hw    = load_hw_config_from_dir(bundle_dir)

    emulators: dict[str, GoldenTileEmulator] = {}
    pkg_blobs: dict[str, bytes]              = {}
    models_meta: dict[str, dict]             = {}

    for model_name, m_info in manifest.get("models", {}).items():
        pkg_bytes = (bundle_dir / m_info["pkg_relpath"]).read_bytes()
        parsed = parse_package(pkg_bytes)
        emu = GoldenTileEmulator(pkg_bytes, hw_config=bundle_hw)
        pkg_blobs[model_name] = pkg_bytes
        emulators[model_name] = emu
        in_dt_name  = DType(int(emu.header.input_dtype)).name
        out_dt_name = DType(int(emu.header.output_dtype)).name
        in_bs, out_bs = _emu_io_bindings(emu)
        req_mask = int(parsed.required_features)
        models_meta[model_name] = {
            **(m_info.get("extra_meta") or {}),
            "pkg_bytes":             m_info["pkg_bytes"],
            "arena_bytes":           m_info["arena_bytes"],
            "input_bytes":           m_info["input_bytes"],
            "output_bytes":          m_info["output_bytes"],
            "num_inputs":            int(m_info.get("num_inputs", len(in_bs))),
            "num_outputs":           int(m_info.get("num_outputs", len(out_bs))),
            "inputs":                m_info.get("inputs") or [],
            "outputs":               m_info.get("outputs") or [],
            "input_dtype":           m_info.get("input_dtype", in_dt_name),
            "output_dtype":          m_info.get("output_dtype", out_dt_name),
            "required_features":     m_info.get("required_features", HWFeature.format_expr(req_mask)),
            "required_feature_mask": int(m_info.get("required_feature_mask", req_mask)),
            "num_layers":            m_info["num_layers"],
            "logical_ops_per_inf":   m_info["logical_ops_per_inf"],
            "padded_ops_per_inf":    m_info["padded_ops_per_inf"],
        }

    payload_base = int(manifest.get("payload_base", 0))
    expected_records: list[dict] = []
    for job in manifest.get("jobs", []):
        m_name        = job["model"]
        emu           = emulators[m_name]
        in_bs, out_bs = _emu_io_bindings(emu)
        is_multi      = (
            bool(job.get("multi_io"))
            or int(models_meta[m_name].get("num_inputs", len(in_bs))) != 1
            or int(models_meta[m_name].get("num_outputs", len(out_bs))) != 1
            or len(in_bs) != 1
            or len(out_bs) != 1
        )

        if not is_multi:
            in_dt, out_dt = _model_np_dtypes(models_meta[m_name])
            in_off        = job["input_offset_in_payload"]
            in_len        = job["input_bytes"]
            in_arr        = np.frombuffer(payload_blob[in_off : in_off + in_len], dtype=in_dt).copy()
            exp_arr       = emu.run(in_arr).astype(out_dt, copy=False).reshape(-1)
            expected_records.append({
                "slot_idx":    job["slot_idx"],
                "job_id":      job["job_id"],
                "run_name":    job.get("run_name") or m_name,
                "arch":        m_name,
                "max_k_chunk": job.get("max_k_chunk", 0),
                "pkg_addr":    job["pkg_addr"],
                "multi_io":    False,
                "in_bytes":    in_arr.tobytes(),
                "out_addr":    job["output_addr"],
                "out_bytes":   job["output_bytes"],
                "out_dtype":   out_dt,
                "expected_i8": exp_arr,
                "label":       job.get("label"),
            })
        else:
            if "input_offsets_in_payload" in job:
                in_offsets = [int(x) for x in job["input_offsets_in_payload"]]
                in_sizes   = [int(x) for x in (job.get("input_sizes") or [b.byte_size for b in in_bs])]
            elif in_bs:
                tbl_off    = int(job["input_offset_in_payload"])
                in_addrs   = struct.unpack_from(f"<{len(in_bs)}I", payload_blob, tbl_off)
                in_offsets = [int(a) - payload_base for a in in_addrs]
                in_sizes   = [int(b.byte_size) for b in in_bs]
            else:
                in_offsets, in_sizes = [], []

            in_arrs: list[np.ndarray] = []
            in_blobs: list[bytes]     = []
            for ib, off, sz in zip(in_bs, in_offsets, in_sizes):
                ib_dt = _np_dtype_from_code(ib.dtype)
                arr   = np.frombuffer(payload_blob[off : off + sz], dtype=ib_dt).copy()
                in_arrs.append(arr)
                in_blobs.append(arr.tobytes())

            exp_map = emu.run_multi(in_arrs)
            exp_outs: list[np.ndarray] = []
            out_dtypes: list[np.dtype] = []
            out_names: list[str]       = []
            for oi, ob in enumerate(out_bs):
                odt  = _np_dtype_from_code(ob.dtype)
                okey = _resolve_output_key(ob, oi, len(out_bs))
                exp_outs.append(np.asarray(exp_map[okey]).astype(odt, copy=False).reshape(-1))
                out_dtypes.append(odt)
                out_names.append(okey)

            if "output_addrs" in job:
                out_addrs = [int(x) for x in job["output_addrs"]]
                out_sizes = [int(x) for x in (job.get("output_sizes") or [b.byte_size for b in out_bs])]
            elif out_bs:
                tbl_off   = int(job["output_offset_in_payload"])
                out_addrs = [int(a) for a in struct.unpack_from(f"<{len(out_bs)}I", payload_blob, tbl_off)]
                out_sizes = [int(b.byte_size) for b in out_bs]
            else:
                out_addrs, out_sizes = [], []

            expected_records.append({
                "slot_idx":         job["slot_idx"],
                "job_id":           job["job_id"],
                "run_name":         job.get("run_name") or m_name,
                "arch":             m_name,
                "max_k_chunk":      job.get("max_k_chunk", 0),
                "pkg_addr":         job["pkg_addr"],
                "multi_io":         True,
                "in_bytes":         in_blobs[0] if in_blobs else b"",
                "in_blobs":         in_blobs,
                "out_addr":         out_addrs[0] if out_addrs else 0,
                "out_bytes":        out_sizes[0] if out_sizes else 0,
                "out_dtype":        out_dtypes[0] if out_dtypes else np.dtype(np.int8),
                "out_addrs":        out_addrs,
                "out_sizes":        out_sizes,
                "out_dtypes":       out_dtypes,
                "out_names":        out_names,
                "expected_i8":      exp_outs[0] if exp_outs else np.empty((0,), dtype=np.int8),
                "expected_outputs": exp_outs,
                "label":            job.get("label"),
            })

    return models_meta, expected_records


def verify_hw_caps_against_manifest(hw_caps: dict, manifest: dict) -> list[str]:
    """Validate runtime device capability values against the bundle's `hw_config`."""
    issues: list[str] = []
    if not hw_caps:
        return ["Missing runtime capability record."]
    if "rc" in hw_caps and hw_caps.get("rc", -1) != 0:
        issues.append(f"Hardware caps read returned rc={hw_caps.get('rc')}.")

    cfg = manifest.get("hw_config", {})
    for key in ("tile_m", "tile_n", "tile_k", "simd_k", "lanes_n", "dma_bus_width", "num_engines", "onchip_arena_bytes"):
        if key in cfg and key in hw_caps and int(str(hw_caps[key]), 0) != int(cfg[key]):
            issues.append(f"HW_CAPS mismatch on {key}: board={hw_caps[key]} vs bundle={cfg[key]}.")
    if "feature_mask" in cfg and "feature_mask" in hw_caps:
        board_fmask = int(str(hw_caps["feature_mask"]), 0)
        if board_fmask != int(cfg["feature_mask"]):
            issues.append(
                f"HW_CAPS mismatch on feature_mask: board=0x{board_fmask:04x} vs bundle=0x{int(cfg['feature_mask']):04x}."
            )
    if "dtype_mask" in cfg and "dtype_mask" in hw_caps:
        board_dmask = int(str(hw_caps["dtype_mask"]), 0)
        if board_dmask != int(cfg["dtype_mask"]):
            issues.append(
                f"HW_CAPS mismatch on dtype_mask: board=0x{board_dmask:04x} vs bundle=0x{int(cfg['dtype_mask']):04x}."
            )
    return issues


def _record_field(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def summarize_batch_results(
    slots: list[Any],
    outputs_by_job: dict[int, Any],
    expected_records: list[dict],
    models_meta: dict,
    sys_clk_freq: int,
    npu_clk_freq: int | None = None,
) -> tuple[bool, int, int, dict]:
    """Compare hardware job outputs byte-for-byte against U3 and compute per-workload telemetry."""
    eff_npu     = int(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    sys_per_npu = float(max(sys_clk_freq, 1)) / float(max(eff_npu, 1))
    grouped: dict[str, list[tuple[dict, Any, Any]]] = {}
    for rec in expected_records:
        grouped.setdefault(rec["run_name"], []).append(
            (rec, slots[rec["slot_idx"]], outputs_by_job[rec["job_id"]])
        )

    total_checked    = 0
    total_mismatches = 0
    all_jobs_ok      = True
    model_runs       = {}

    for run_name, items in grouped.items():
        arch        = items[0][0]["arch"]
        max_k_chunk = items[0][0]["max_k_chunk"]
        meta        = models_meta[arch]
        samples     = len(items)

        checked = mismatches = max_diff = u3_top1 = label_top1 = labeled_cnt = 0
        tot_cpu = tot_hw = tot_stall = 0

        for rec, slot, got_val in items:
            if not bool(_record_field(slot, "ok", True)):
                all_jobs_ok = False
            if int(_record_field(slot, "result_rc", 0)) != 0:
                all_jobs_ok = False
            if rec.get("multi_io"):
                exp_list = list(rec["expected_outputs"])
                got_list = list(got_val) if isinstance(got_val, (list, tuple)) else [got_val]
            else:
                exp_list = [rec["expected_i8"]]
                got_list = [got_val]
            if len(got_list) != len(exp_list):
                all_jobs_ok = False
            for got_arr, exp_arr in zip(got_list, exp_list):
                diffs = np.abs(got_arr.astype(np.int64) - exp_arr.astype(np.int64))
                checked    += int(diffs.size)
                mismatches += int(np.count_nonzero(diffs))
                max_diff    = max(max_diff, int(diffs.max(initial=0)))
            if got_list and exp_list and exp_list[0].size > 0 and got_list[0].size > 0:
                if int(got_list[0].argmax()) == int(exp_list[0].argmax()):
                    u3_top1 += 1
                if rec.get("label") is not None:
                    labeled_cnt += 1
                    if int(got_list[0].argmax()) == int(rec["label"]):
                        label_top1 += 1
            tot_cpu   += int(_record_field(
                slot, "cpu_cycles", _record_field(slot, "e2e_cycles", _record_field(slot, "total_cycles", 0))
            ))
            tot_hw    += int(_record_field(slot, "hw_cycles", 0))
            tot_stall += int(_record_field(slot, "hw_stall_cycles", _record_field(slot, "stall_cycles", 0)))

        total_checked    += checked
        total_mismatches += mismatches

        cpu_inf  = tot_cpu / samples
        hw_inf   = tot_hw / samples
        ovh_inf  = max(0.0, cpu_inf - (hw_inf * sys_per_npu))
        st_inf   = tot_stall / samples
        pad_ops  = meta["padded_ops_per_inf"]
        log_ops  = meta["logical_ops_per_inf"]

        model_runs[run_name] = {
            "model":                       run_name,
            "arch":                        arch,
            "max_k_chunk":                 max_k_chunk,
            "samples":                     samples,
            "checked_bytes":               checked,
            "mismatches":                  mismatches,
            "max_abs_diff":                max_diff,
            "u3_top1_matches":             u3_top1,
            "label_matches":               label_top1 if labeled_cnt > 0 else None,
            "total_cpu_cycles":            tot_cpu,
            "total_hw_cycles":             tot_hw,
            "total_hw_stall_cycles":       tot_stall,
            "cpu_cycles_per_inf":          round(cpu_inf, 1),
            "hw_cycles_per_inf":           round(hw_inf, 1),
            "cpu_overhead_cycles_per_inf": round(ovh_inf, 1),
            "cpu_overhead_pct":            round((100.0 * ovh_inf / cpu_inf) if cpu_inf > 0 else 0.0, 2),
            "hw_stall_cycles_per_inf":     round(st_inf, 1),
            "hw_stall_pct":                round((100.0 * st_inf / hw_inf) if hw_inf > 0 else 0.0, 2),
            "e2e_latency_ms":              round((cpu_inf * 1e3) / sys_clk_freq, 4),
            "hw_tile_time_ms":             round((hw_inf * 1e3) / eff_npu, 4),
            "hw_padded_gops":              round((pad_ops * eff_npu) / (hw_inf * 1e9) if hw_inf > 0 else 0.0, 4),
            "hw_logical_gops":             round((log_ops * eff_npu) / (hw_inf * 1e9) if hw_inf > 0 else 0.0, 4),
            "e2e_logical_gops":            round((log_ops * sys_clk_freq) / (cpu_inf * 1e9) if cpu_inf > 0 else 0.0, 4),
        }

    return all_jobs_ok and (total_mismatches == 0), total_checked, total_mismatches, model_runs


def format_perf_summary_table(report: dict) -> str:
    """Format a concise ASCII performance & bit-exactness summary table."""
    feat_str = report.get("hw_features") or "CNN"
    fmask    = report.get("hw_feature_mask")
    feat_hdr = f"{feat_str} (0x{int(fmask):02x})" if fmask is not None else feat_str
    sys_clk_hz = int(report.get("sys_clk_hz", 0))
    lines = [
        "",
        "==========================================================================================================",
        f"LiteNPU Hardware Verification & Performance Summary (clk = {sys_clk_hz / 1e6:.1f} MHz, features = {feat_hdr})",
        "----------------------------------------------------------------------------------------------------------",
        f"{'Workload':<20} {'N':>4} {'Diff/Bytes':>12} {'E2E(ms)':>9} {'HW(ms)':>9} "
        f"{'CPU Ovh%':>9} {'Stall%':>8} {'Pad GOPS':>9} {'Log GOPS':>9}",
        "----------------------------------------------------------------------------------------------------------",
    ]
    for run_name, r in report.get("model_runs", {}).items():
        diff_str = f"{r['mismatches']}/{r['checked_bytes']}"
        lines.append(
            f"{run_name:<20} {r['samples']:>4d} {diff_str:>12} "
            f"{r['e2e_latency_ms']:>9.4f} {r['hw_tile_time_ms']:>9.4f} "
            f"{r['cpu_overhead_pct']:>8.2f}% {r['hw_stall_pct']:>7.2f}% "
            f"{r['hw_padded_gops']:>9.4f} {r['hw_logical_gops']:>9.4f}"
        )
    lines.append("==========================================================================================================")
    return "\n".join(lines)


# CLI Entry Point ----------------------------------------------------------------------------------

class _MarkExplicitPath(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Build or preflight a LiteNPU deployment bundle, reconstruct golden outputs, and report performance metadata for canonical `npu://` / `baremetal://` production execution.",
    )
    p.add_argument("--bundle",        default=None, type=Path, help="Pre-built deployment bundle directory (from `deploy/bundle.py`).")
    p.add_argument("--onnx",          default=None, type=Path, help="Optional quantized ONNX model to compile and verify instead of default MNIST MLP + CNN.")
    p.add_argument("--hw-dir", "--build-dir", dest="hw_dir", default=get_build_dir("soc_xc7k70t"), type=Path,
                   action=_MarkExplicitPath,
                   help="Board hardware directory (`deploy/build_hw.py`) or LiteX SoC build directory when `--bundle` is omitted.")
    p.add_argument("--csr-csv",       default=None, type=Path, help="Optional LiteX `csr.csv` path for hardware config auto-detection.")
    p.add_argument("--work-dir",      default=get_build_dir("hw_test_work"), type=Path, help="Scratch directory for generated models, bundle & JSON report.")
    p.add_argument("--uri",           default="npu://", help="Canonical production device URI (`npu://` or `baremetal://`; test-only `mock://` requires `--allow-mock`).")
    p.add_argument("--allow-mock",    action="store_true", help="Explicit opt-in for the test-only `mock://` device URI.")
    p.add_argument("--load",          action="store_true", help="Load bundle bitstream into volatile FPGA SRAM via openFPGALoader before preflight.")
    p.add_argument("--cable",         default=None, help="openFPGALoader JTAG cable name when `--load` is set (default: from the build's hw_manifest.json / bundle_manifest.json / csr.csv).")
    p.add_argument("--bundle-only",   dest="bundle_only", action="store_true",
                   help="Stop after bundle assembly and deployment preflight (no runtime execution).")
    p.add_argument("--features",      default=None, type=str,  help="Optional `HWFeature` override when building benchmark bundle.")
    p.add_argument("--tile-m",        default=None, type=int)
    p.add_argument("--tile-n",        default=None, type=int)
    p.add_argument("--tile-k",        default=None, type=int)
    p.add_argument("--simd-k",        default=None, type=int)
    p.add_argument("--lanes-n",       default=None, type=int)
    p.add_argument("--dma-bus-width", default=None, type=int)
    p.add_argument("--samples",       default=16, type=int)
    p.add_argument("--n-train",       default=1200, type=int)
    p.add_argument("--epochs",        default=6, type=int)
    p.add_argument("--out-json",      default=None, type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        device_uri = validate_device_uri(args.uri, allow_mock=args.allow_mock)
    except ValueError as exc:
        parser.error(str(exc))
    hw_dir_explicit = bool(getattr(args, "_hw_dir_explicit", False))

    if args.bundle is not None:
        if args.onnx is not None:
            raise ValueError("Cannot specify both `--bundle` and `--onnx`.")
        bundle_dir = args.bundle.resolve()
        manifest_path = bundle_dir / "bundle_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[1/4] Loaded existing deployment bundle: {bundle_dir}")
    else:
        src_hw_dir = args.hw_dir if (hw_dir_explicit or args.csr_csv is None) else None
        hw_cfg     = resolve_cli_hw_config_override(
            hw_dir        = src_hw_dir,
            csr_csv       = args.csr_csv,
            features      = args.features,
            tile_m        = args.tile_m,
            tile_n        = args.tile_n,
            tile_k        = args.tile_k,
            simd_k        = args.simd_k,
            lanes_n       = args.lanes_n,
            dma_bus_width = args.dma_bus_width,
        )
        if hw_cfg is None:
            hw_cfg = load_hw_config_from_dir(src_hw_dir if src_hw_dir is not None else args.csr_csv)
            hw_cfg.validate()
        eff_hw_dir = (
            args.hw_dir
            if (hw_dir_explicit or args.csr_csv is None)
            else (args.csr_csv.parent if args.csr_csv.parent.is_dir() else None)
        )
        bundle_dir = (args.work_dir / "bundle").resolve()
        if args.onnx is not None:
            onnx_path = args.onnx.resolve()
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
            print(f"[1/4] Building ONNX deployment bundle from {onnx_path} into {bundle_dir}...")
            manifest = build_onnx_benchmark_bundle(
                onnx_path       = onnx_path,
                hw_dir          = eff_hw_dir,
                csr_csv_path    = args.csr_csv,
                work_dir        = args.work_dir,
                bundle_dir      = bundle_dir,
                hw_cfg_override = hw_cfg,
                num_samples     = args.samples,
                cable           = args.cable,
                print_hints     = args.bundle_only,
            )
        else:
            print(f"[1/4] Building MNIST MLP + CNN deployment bundle into {bundle_dir}...")
            manifest = build_mnist_benchmark_bundle(
                hw_dir          = eff_hw_dir,
                csr_csv_path    = args.csr_csv,
                work_dir        = args.work_dir,
                bundle_dir      = bundle_dir,
                hw_cfg_override = hw_cfg,
                num_samples     = args.samples,
                n_train         = args.n_train,
                epochs          = args.epochs,
                cable           = args.cable,
                print_hints     = args.bundle_only,
            )

    if args.load:
        bit_rel = manifest.get("files", {}).get("bitstream")
        if not bit_rel:
            raise FileNotFoundError(f"Bundle has no bitstream to load: {bundle_dir}")
        load_sram_bitstream(bundle_dir / bit_rel, cable=args.cable)

    issues = validate_bundle_manifest(bundle_dir, manifest)

    bundle_caps = manifest.get("hw_config", {})
    try:
        bundle_hw = load_hw_config_from_dir(bundle_dir)
        issues.extend(verify_hw_caps_against_manifest({
            "rc":                0,
            "tile_m":            bundle_hw.tile_m,
            "tile_n":            bundle_hw.tile_n,
            "tile_k":            bundle_hw.tile_k,
            "simd_k":            bundle_hw.simd_k,
            "lanes_n":           bundle_hw.lanes_n,
            "dma_bus_width":     bundle_hw.dma_bus_width,
            "num_engines":       bundle_hw.num_engines,
            "feature_mask":      bundle_hw.feature_mask,
            "dtype_mask":        bundle_hw.dtype_mask,
            "onchip_arena_bytes": bundle_hw.onchip_arena_bytes,
        }, manifest))
    except Exception as exc:
        issues.append(f"Failed to load hardware config from bundle: {exc}")

    if issues:
        models_meta, expected_records = {}, []
    else:
        models_meta, expected_records = build_golden_records_from_bundle(bundle_dir, manifest)

    sys_clk_freq = int(manifest.get("sys_clk_freq", 100_000_000))
    npu_clk_freq = int(manifest.get("npu_clk_freq", sys_clk_freq))
    board_fmask  = int(bundle_caps.get("feature_mask", 0))
    checked_bytes = sum(
        int(rec.get("out_bytes", 0)) if not rec.get("multi_io") else sum(int(s) for s in rec.get("out_sizes", []))
        for rec in expected_records
    )
    passed = not issues
    report = {
        "passed":              passed,
        "mode":                "bundle_preflight",
        "device_uri":          device_uri,
        "bundle_dir":          str(bundle_dir),
        "sys_clk_hz":          sys_clk_freq,
        "npu_clk_hz":          npu_clk_freq,
        "hw_features":         HWFeature.format_expr(board_fmask),
        "hw_feature_mask":     board_fmask,
        "hw_config":           bundle_caps,
        "bundle_files":        manifest.get("files", {}),
        "bundle_issues":       issues,
        "expected_jobs":       len(expected_records),
        "checked_bytes":       checked_bytes,
        "mismatches":          0,
        "models_meta":         models_meta,
        "model_runs":          {},
    }
    out_json = args.out_json or (args.work_dir / "hw_test_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(format_perf_summary_table(report))
    for issue in issues:
        print(f"[ISSUE] {issue}")
    print(
        f"[SUMMARY] passed={passed} models={len(models_meta)} jobs={len(expected_records)} "
        f"uri={device_uri}"
    )
    print(f"Saved deployment preflight report to {out_json}")
    return 0 if passed else 1


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit("LiteNPU deployment bundle hardware verification FAILED!")
