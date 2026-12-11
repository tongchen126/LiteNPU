#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# File 2 (`deploy/bundle.py`): Board-Ready FPGA Deployment Bundle Builder.
#
# Combines an FPGA bitstream (`fpga.bit`), persistent soft-core scheduler firmware (`boot.bin`),
# optional LiteX ROM `bios.bin`, and one or more quantized ONNX / `.pkg.bin` models (+ optional
# pre-queued input tensors) into a self-contained directory ready for direct FPGA deployment
# (via `litex_term --serial-boot --images boot.json`, `python3 deploy/transport.py load`, FAT32
# SDCard, or `python3 bench/run_hw_test.py --bundle`).
#

import argparse
import dataclasses
import importlib.util
import json
import os
import shutil
import sys
import tempfile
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
    DType,
    HWFeature,
    HardwareConfig,
    JobDesc,
    JobState,
    JobTableHeader,
    SchedDebugLevel,
    compute_crc32,
    get_build_dir,
    load_hw_config_from_dir,
    pack_job_table,
)
from litenpu.compiler.frontend_onnx import (
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litenpu.compiler.packer import (
    build_metadata_dict,
    compile_onnx_to_package,
    compute_layer_ops,
    parse_package,
)
from litenpu.deploy.transport import (
    DDRMemoryStager,
    export_boot_json,
    format_debug_commands,
    parse_csr_csv,
    parse_csr_regions,
    parse_soc_metadata,
)
from litenpu.software import build_scheduler_firmware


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


def _resolve_model_entry(entry: dict, hw_cfg: HardwareConfig, models_out_dir: Path) -> tuple[str, bytes, dict]:
    name       = str(entry["name"])
    extra_meta = dict(entry.get("extra_meta") or {})
    models_out_dir.mkdir(parents=True, exist_ok=True)
    pkg_out  = models_out_dir / f"{name}.pkg.bin"
    meta_out = models_out_dir / f"{name}_meta.json"

    if "pkg_bytes" in entry and entry["pkg_bytes"] is not None:
        pkg_bytes = bytes(entry["pkg_bytes"])
        meta_in   = dict(entry.get("meta") or {})
    else:
        src_path = Path(entry["path"]).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Model file not found for '{name}': {src_path}")
        if src_path.suffix.lower() == ".onnx":
            compiled = compile_onnx_to_package(
                str(src_path),
                hw_config             = hw_cfg,
                output_pkg_path       = str(pkg_out),
                output_meta_json_path = str(meta_out),
            )
            meta_dict = build_metadata_dict(compiled.header, compiled.lowered, len(compiled.pkg_bytes))
            return name, compiled.pkg_bytes, {**meta_dict, "extra_meta": extra_meta}

        pkg_bytes = src_path.read_bytes()
        sidecar   = src_path.parent / (
            (src_path.name[:-8] if src_path.name.endswith(".pkg.bin") else src_path.stem) + "_meta.json"
        )
        meta_in   = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}

    hdr, layers, _w_mv, _e_mv = parse_package(pkg_bytes)
    if (hdr.tile_m, hdr.tile_n, hdr.tile_k) != (hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k):
        raise ValueError(
            f"Model '{name}' tile config ({hdr.tile_m}, {hdr.tile_n}, {hdr.tile_k}) "
            f"does not match target HardwareConfig ({hw_cfg.tile_m}, {hw_cfg.tile_n}, {hw_cfg.tile_k})."
        )
    if hdr.required_onchip_bytes > hw_cfg.onchip_arena_bytes:
        raise ValueError(
            f"Model '{name}' requires on-chip arena {hdr.required_onchip_bytes}B "
            f"({hdr.required_onchip_kb} KiB), which exceeds target HardwareConfig "
            f"onchip_arena_bytes={hw_cfg.onchip_arena_bytes}B ({hw_cfg.onchip_arena_kb} KiB)."
        )
    req_feats = hdr.flags & 0xFFFF
    if (req_feats & ~hw_cfg.feature_mask) != 0:
        raise ValueError(
            f"Model '{name}' requires HWFeature {HWFeature.format_expr(req_feats)!r} (0x{req_feats:04x}), "
            f"which is missing from target HardwareConfig {hw_cfg.features_expr!r} (0x{hw_cfg.feature_mask:04x})."
        )

    ops_info  = compute_layer_ops(layers, tile_m=hdr.tile_m)
    meta_dict = {
        "graph_name":            meta_in.get("graph_name", name),
        "abi_version":           hdr.abi_version,
        "pkg_bytes":             len(pkg_bytes),
        "payload_crc32":         f"0x{hdr.payload_crc32:08x}",
        "num_layers":            hdr.num_layers,
        "arena_bytes":           hdr.arena_bytes,
        "tile_m":                hdr.tile_m,
        "tile_n":                hdr.tile_n,
        "tile_k":                hdr.tile_k,
        "simd_k":                hw_cfg.simd_k,
        "num_io_bindings":       int(hdr.reserved_u8) & 0xFF,
        "lanes_n":               hw_cfg.lanes_n,
        "features":              hw_cfg.features_expr,
        "feature_mask":          hw_cfg.feature_mask,
        "required_features":     HWFeature.format_expr(req_feats),
        "required_feature_mask": req_feats,
        "input_dtype":           DType(hdr.input_dtype).name,
        "output_dtype":          DType(hdr.output_dtype).name,
        "input_nchw_shape":      meta_in.get("input_nchw_shape"),
        "output_shape":          meta_in.get("output_shape"),
        "input_offset":          hdr.input_offset,
        "input_bytes":           hdr.input_bytes,
        "input_scale":           meta_in.get("input_scale"),
        "input_zp":              hdr.input_zp,
        "output_offset":         hdr.output_offset,
        "output_bytes":          hdr.output_bytes,
        "output_scale":          meta_in.get("output_scale"),
        "output_zp":             hdr.output_zp,
        **ops_info,
        "extra_meta":            extra_meta,
    }
    pkg_out.write_bytes(pkg_bytes)
    meta_out.write_text(json.dumps(meta_dict, indent=2) + "\n", encoding="utf-8")
    return name, pkg_bytes, meta_dict


def _coerce_input_bytes(raw_input, model_meta: dict) -> bytes:
    expected_len = int(model_meta["input_bytes"])
    in_dt_raw    = model_meta.get("input_dtype", "INT8")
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
            if "inputs_i32" in npz:
                raw_input = npz["inputs_i32"][0]
            elif "inputs_u8" in npz:
                raw_input = npz["inputs_u8"][0]
            elif "inputs_i8" in npz:
                raw_input = npz["inputs_i8"][0]
            elif "inputs_fp32" in npz:
                raw_input = npz["inputs_fp32"][0]
            else:
                first_key = list(npz.keys())[0]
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
        in_scale = model_meta.get("input_scale")
        if in_scale is None:
            raise ValueError("Floating-point input tensor requires `input_scale` in model metadata.")
        in_shape = model_meta.get("input_nchw_shape")
        if in_shape and len(in_shape) in (2, 3):
            seq_in = (
                arr[:1]
                if (arr.ndim == len(in_shape) and arr.shape[0] > 1 and int(in_shape[0]) == 1)
                else arr
            )
            b = quantize_input_sequence(
                seq_in, float(in_scale), int(model_meta["input_zp"]), in_dt
            ).reshape(-1).tobytes()
        elif arr.ndim in (1, 2) and not (in_shape and len(in_shape) == 4):
            b = quantize_input_sequence(
                arr, float(in_scale), int(model_meta["input_zp"]), in_dt
            ).reshape(-1).tobytes()
        else:
            sample = arr if arr.ndim == 4 else arr[np.newaxis, ...]
            b = quantize_input_nchw_to_nhwc(
                sample[:1], float(in_scale), int(model_meta["input_zp"]), in_dt
            ).reshape(-1).tobytes()
    else:
        b = arr.astype(in_np_dt).reshape(-1).tobytes()

    if len(b) != expected_len:
        raise ValueError(f"Quantized input length {len(b)} != model input_bytes {expected_len}.")
    return b


# Deployment Bundle Generator ----------------------------------------------------------------------

def create_deployment_bundle(
    *,
    output_dir: Path | str,
    hw_dir: Path | str | None = None,
    bitstream_path: Path | str | None = None,
    firmware_path: Path | str | None = None,
    bios_path: Path | str | None = None,
    csr_csv_path: Path | str | None = None,
    hw_config: HardwareConfig | None = None,
    sys_clk_freq: int | None = None,
    main_ram_base: int | None = None,
    sched_debug: SchedDebugLevel | int | str | None = None,
    models: list[dict] | None = None,
    jobs: list[dict] | None = None,
    table_capacity: int | None = None,
    port: str | None = None,
    baud: int = 115200,
    cable: str = "digilent_hs2",
    print_hints: bool = True,
) -> dict:
    """Assemble a complete, directly loadable FPGA deployment bundle directory."""
    if port is None:
        port = "/dev/ttyUSB0"
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    soc_meta = parse_soc_metadata(hw_dir) if hw_dir is not None else {}

    resolved_csr  = str(Path(csr_csv_path).resolve()) if csr_csv_path else soc_meta.get("csr_csv_path")
    resolved_bit  = str(Path(bitstream_path).resolve()) if bitstream_path else soc_meta.get("bitstream_path")
    resolved_spi  = soc_meta.get("spi_bitstream_path")
    resolved_bios = str(Path(bios_path).resolve()) if bios_path else soc_meta.get("bios_bin_path")
    resolved_fw   = str(Path(firmware_path).resolve()) if firmware_path else soc_meta.get("scheduler_fw_path")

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

    resolved_sched_debug = SchedDebugLevel.parse(
        sched_debug if sched_debug is not None else soc_meta.get("sched_debug", SchedDebugLevel.INFO)
    )

    # Auto-build scheduler firmware if `--hw-dir` points to a raw LiteX SoC build directory.
    if resolved_fw is None and hw_dir is not None:
        hw_root = Path(hw_dir).resolve()
        var_mak = hw_root / "software" / "include" / "generated" / "variables.mak"
        if var_mak.is_file():
            build_root = get_build_dir()
            build_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=build_root, prefix="fw_auto_") as tmp_fw:
                fw_info  = build_scheduler_firmware(hw_root, tmp_fw, sched_debug=resolved_sched_debug)
                fw_bytes = Path(fw_info["bin_path"]).read_bytes()
        else:
            raise FileNotFoundError(
                f"No `litenpu_scheduler_fw.bin` found in {hw_root}; run `python3 deploy/build_hw.py` or pass `--firmware`."
            )
    elif resolved_fw is not None:
        fw_p = Path(resolved_fw)
        if not fw_p.is_file():
            raise FileNotFoundError(f"Scheduler firmware binary not found: {fw_p}")
        fw_bytes = fw_p.read_bytes()
    else:
        raise FileNotFoundError("Must provide either `--hw-dir` or `--firmware <litenpu_scheduler_fw.bin>`.")

    # Stage models & optional initial jobs into DDR layout.
    max_arena_req = 0x00080000
    models_dir    = out_dir / "models"
    resolved_models: list[tuple[str, bytes, dict]] = []
    for entry in (models or []):
        m_name, pkg_bytes, m_meta = _resolve_model_entry(entry, resolved_cfg, models_dir)
        resolved_models.append((m_name, pkg_bytes, m_meta))
        max_arena_req = max(max_arena_req, int(m_meta["arena_bytes"]))

    table_addr          = main_ram_base + 0x00040000
    default_arena_addr  = main_ram_base + 0x00080000
    default_arena_bytes = max(0x00080000, ((max_arena_req + 0xFFFF) // 0x10000) * 0x10000)
    payload_base        = max(main_ram_base + 0x00100000, default_arena_addr + default_arena_bytes)

    stager = DDRMemoryStager(
        main_ram_base       = main_ram_base,
        table_addr          = table_addr,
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

    input_dedup_cache: dict[tuple[str, bytes], int] = {}
    job_descs: list[JobDesc]                        = []
    jobs_manifest: list[dict]                       = []

    for idx, j_spec in enumerate(jobs or []):
        m_name = str(j_spec["model"])
        if m_name not in models_manifest:
            raise KeyError(f"Job {idx} references unknown model '{m_name}' (staged: {list(models_manifest)}).")
        m_info  = models_manifest[m_name]
        in_blob = _coerce_input_bytes(j_spec["input"], m_info)

        dedup_key = (m_name, in_blob)
        if dedup_key not in input_dedup_cache:
            input_dedup_cache[dedup_key] = stager.stage_bytes(f"{m_name}_in_{len(input_dedup_cache)}", in_blob)
        in_addr  = input_dedup_cache[dedup_key]
        out_len  = int(m_info["output_bytes"])
        out_addr = stager.alloc_buffer(f"job_{idx}_out", out_len, fill=0x5A)

        job_id      = int(j_spec["job_id"]) if j_spec.get("job_id") is not None else (idx + 1)
        priority    = int(j_spec.get("priority", 0))
        job_flags   = int(j_spec.get("flags", 0))
        max_k_chunk = int(j_spec.get("max_k_chunk", 0))
        run_name    = str(j_spec.get("run_name") or m_name)

        job_descs.append(
            JobDesc(
                job_id      = job_id,
                state       = int(JobState.PENDING),
                priority    = priority,
                flags       = job_flags,
                submit_seq  = idx,
                pkg_addr    = int(m_info["pkg_addr"]),
                pkg_bytes   = int(m_info["pkg_bytes"]),
                input_addr  = in_addr,
                output_addr = out_addr,
                max_k_chunk = max_k_chunk,
            )
        )
        jobs_manifest.append({
            "slot_idx":                 idx,
            "job_id":                   job_id,
            "run_name":                 run_name,
            "model":                    m_name,
            "max_k_chunk":              max_k_chunk,
            "priority":                 priority,
            "flags":                    job_flags,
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

    cap = int(table_capacity) if table_capacity is not None else max(64, len(job_descs) + 8)
    tbl_hdr = JobTableHeader(
        capacity            = cap,
        boot_pending        = len(job_descs),
        default_arena_addr  = stager.default_arena_addr,
        default_arena_bytes = stager.default_arena_bytes,
        next_seq            = len(job_descs),
    )
    table_bytes                = pack_job_table(tbl_hdr, job_descs, capacity=cap)
    payload_addr, payload_blob = stager.pack_contiguous_payload()

    (out_dir / "boot.bin").write_bytes(fw_bytes)
    (out_dir / "job_table.bin").write_bytes(table_bytes)

    image_entries: list[tuple[str, int]] = [("job_table.bin", stager.table_addr)]
    if payload_blob:
        (out_dir / "payload.bin").write_bytes(payload_blob)
        image_entries.append(("payload.bin", payload_addr))
    image_entries.append(("boot.bin", stager.main_ram_base))
    export_boot_json(out_dir, image_entries, boot_addr=stager.main_ram_base)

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
        "sched_debug":         int(resolved_sched_debug),
        "sched_debug_macro":   resolved_sched_debug.c_macro_name,
        "main_ram_base":       stager.main_ram_base,
        "table_addr":          stager.table_addr,
        "table_bytes":         len(table_bytes),
        "table_capacity":      cap,
        "boot_pending":        len(job_descs),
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
            "cable": cable,
        },
        "files": {
            "boot_json":     "boot.json",
            "firmware":      "boot.bin",
            "job_table":     "job_table.bin",
            "payload":       "payload.bin" if payload_blob else None,
            "bitstream":     "fpga.bit" if has_bit else None,
            "spi_bitstream": "fpga.bin" if has_spi else None,
            "bios":          "bios.bin" if has_bios else None,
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
        print(f"  0x{stager.main_ram_base:08x}  boot.bin        ({len(fw_bytes):>9,d} B)  Persistent RV32 Scheduler Firmware")
        print(f"  0x{stager.table_addr:08x}  job_table.bin   ({len(table_bytes):>9,d} B)  JobTable (capacity={cap}, boot_pending={len(job_descs)})")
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
                cable         = cable,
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
        m_name, path = _parse_named_arg(raw, default_stem=False)
        target_model = m_name or default_model
        if not target_model:
            raise ValueError(f"Input '{raw}' must specify `<model_name>=<path>` when multiple models are bundled.")
        if path.suffix.lower() in (".npy", ".npz"):
            if path.suffix.lower() == ".npy":
                arr    = np.load(path)
                labels = None
            else:
                npz    = np.load(path)
                if "inputs_u8" in npz:
                    arr = npz["inputs_u8"]
                elif "inputs_i8" in npz:
                    arr = npz["inputs_i8"]
                elif "inputs_fp32" in npz:
                    arr = npz["inputs_fp32"]
                else:
                    arr = npz[list(npz.keys())[0]]
                labels = npz["labels_i64"] if "labels_i64" in npz else None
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Generate a complete board-ready FPGA deployment directory (`boot.json` + bitstream + scheduler FW + models).",
    )
    p.add_argument("--output-dir",     required=True, type=Path, help="Destination deployment bundle directory.")
    p.add_argument("--hw-dir",         default=None, type=Path,  help="Board hardware directory from `deploy/build_hw.py` (or LiteX SoC build dir).")
    p.add_argument("--bitstream",      default=None, type=Path,  help="Explicit FPGA SRAM `.bit` file path.")
    p.add_argument("--firmware", "--scheduler-bin", dest="firmware", default=None, type=Path,
                   help="Explicit `litenpu_scheduler_fw.bin` path.")
    p.add_argument("--bios",           default=None, type=Path,  help="Optional LiteX ROM `bios.bin` path to archive in bundle.")
    p.add_argument("--csr-csv",        default=None, type=Path,  help="Optional LiteX `csr.csv` path for hardware config auto-detection.")
    p.add_argument("--model",          action="append", default=[], help="Model `<[name=]path>` (`.onnx` or `.pkg.bin`, repeatable).")
    p.add_argument("--input",          action="append", default=[], help="Optional initial input tensor `<[model=]path>` (`.npy`/`.npz`/`.bin`, repeatable).")
    p.add_argument("--samples",        default=None, type=int,   help="Max batch samples to stage per `.npy`/`.npz` input.")
    p.add_argument("--max-k-chunk",    default=0, type=int,      help="Optional `max_k_chunk` override on pre-staged jobs.")
    p.add_argument("--priority",       default=0, type=int,      help="Priority for pre-staged jobs.")
    p.add_argument("--table-capacity", default=None, type=int,   help="JobTable slot capacity (default: max(64, jobs + 8)).")
    p.add_argument("--sched-debug",    default=None, type=SchedDebugLevel.parse,
                   choices=list(SchedDebugLevel), metavar="{0,1,2,silent,info,profile}",
                   help="Scheduler debug level if auto-compiling FW from raw SoC `--hw-dir` (silent/0, info/1, profile/2).")
    p.add_argument("--features",       default=None, type=str,   help="Optional `HWFeature` override when `--hw-dir` is omitted.")
    p.add_argument("--tile-m",         default=None, type=int)
    p.add_argument("--tile-n",         default=None, type=int)
    p.add_argument("--tile-k",         default=None, type=int)
    p.add_argument("--simd-k",         default=None, type=int)
    p.add_argument("--lanes-n",        default=None, type=int)
    p.add_argument("--dma-bus-width",  default=None, type=int)
    p.add_argument("--port",           default="/dev/ttyUSB0",                                 help="Default UART port shown in helper commands.")
    p.add_argument("--baud",           default=115200, type=int, help="Default UART baudrate shown in helper commands.")
    p.add_argument("--cable",          default="digilent_hs2",   help="Default openFPGALoader cable shown in helper commands.")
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

    hw_override = None
    if any(v is not None for v in (args.features, args.tile_m, args.tile_n, args.tile_k, args.simd_k, args.lanes_n, args.dma_bus_width)):
        base_cfg = load_hw_config_from_dir(args.hw_dir) if args.hw_dir else HardwareConfig()
        replace_kw = {}
        if args.tile_m is not None:
            replace_kw["tile_m"] = args.tile_m
        if args.tile_n is not None:
            replace_kw["tile_n"] = args.tile_n
        if args.tile_k is not None:
            replace_kw["tile_k"] = args.tile_k
        if args.simd_k is not None:
            replace_kw["simd_k"] = args.simd_k
        if args.lanes_n is not None:
            replace_kw["lanes_n"] = args.lanes_n
        if args.dma_bus_width is not None:
            replace_kw["dma_bus_width"] = args.dma_bus_width
        if args.features is not None:
            replace_kw["features"] = args.features
            replace_kw["supported_dtypes"] = None
        hw_override = dataclasses.replace(base_cfg, **replace_kw)
        if args.hw_dir and args.features is not None and (hw_override.feature_mask & ~base_cfg.feature_mask) != 0:
            raise ValueError(
                f"Requested --features {hw_override.features_expr!r} (0x{hw_override.feature_mask:04x}) "
                f"is not supported by --hw-dir {args.hw_dir} "
                f"({base_cfg.features_expr!r}, 0x{base_cfg.feature_mask:04x})."
            )

    create_deployment_bundle(
        output_dir     = args.output_dir,
        hw_dir         = args.hw_dir,
        bitstream_path = args.bitstream,
        firmware_path  = args.firmware,
        bios_path      = args.bios,
        csr_csv_path   = args.csr_csv,
        hw_config      = hw_override,
        sched_debug    = args.sched_debug,
        models         = models_list,
        jobs           = jobs_list,
        table_capacity = args.table_capacity,
        port           = args.port,
        baud           = args.baud,
        cable          = args.cable,
        print_hints    = not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
