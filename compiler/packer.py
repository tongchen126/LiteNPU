#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Binary `litenpu_pkg.bin` serializer, C header exporter, and end-to-end compile helper (Unit U2)."""

import json
import os
from dataclasses import dataclass

import onnx

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_NONE,
    IO_PREPACK_KIND_NAMES,
    dtype_element_bytes,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    io_binding_logical_channels,
    io_binding_logical_rows,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_MAGIC,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    align_up,
    compute_crc32,
    pack_package_flags,
    pack_package_io_bindings,
    package_trailer_layout,
)
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph
from litenpu.compiler.ir import GraphIR
from litenpu.compiler.lowering import LoweredProgram, lower_graph_ir

# Binary Package Serialization & Unpacking ---------------------------------------------------------

@dataclass
class CompiledPackage:
    """In-memory bundle returned by `compile_onnx_to_package`."""
    graph_ir:        GraphIR
    lowered:         LoweredProgram
    header:          PackageHeader
    pkg_bytes:       bytes
    pkg_path:        str | None = None
    c_header_path:   str | None = None
    meta_json_path:  str | None = None


def serialize_package(
    lowered: LoweredProgram,
    include_io_bindings: bool = True,
) -> tuple[PackageHeader, bytes]:
    """Serialize `LoweredProgram` into a 64B-aligned `litenpu_pkg.bin` byte image + `PackageHeader`."""
    hw = lowered.hw_config
    if max(hw.tile_m, hw.tile_n, hw.tile_k, hw.simd_k) > 127:
        raise ValueError(
            f"PackageHeader encodes tile_m/tile_n/tile_k/simd_k as int8 (<= 127); got "
            f"({hw.tile_m}, {hw.tile_n}, {hw.tile_k}, {hw.simd_k})."
        )
    num_layers = len(lowered.layer_descs)
    layers_bytes = b"".join(d.pack() for d in lowered.layer_descs)
    assert len(layers_bytes) == num_layers * LayerDesc.SIZE_BYTES

    layers_end = PackageHeader.SIZE_BYTES + len(layers_bytes)
    weights_offset = align_up(layers_end, LITENPU_ALIGN_BYTES)
    pad_after_layers = b"\x00" * (weights_offset - layers_end)

    weights_bytes = len(lowered.weights_blob)
    epilogue_offset = align_up(weights_offset + weights_bytes, LITENPU_ALIGN_BYTES)
    pad_after_weights = b"\x00" * (epilogue_offset - (weights_offset + weights_bytes))

    epilogue_bytes = len(lowered.epilogue_blob)
    total_unaligned = epilogue_offset + epilogue_bytes
    total_aligned = align_up(total_unaligned, LITENPU_ALIGN_BYTES)
    pad_end = b"\x00" * (total_aligned - total_unaligned)

    n_in = len(lowered.input_names) if lowered.input_names else 1
    n_out = len(lowered.output_names) if lowered.output_names else 1
    has_prepack = any(io_binding_requires_prepack(b) for b in lowered.io_bindings)
    emit_io_bindings = (include_io_bindings or n_in != 1 or n_out != 1 or has_prepack) and len(lowered.io_bindings) > 0
    if emit_io_bindings:
        if len(lowered.io_bindings) > 127:
            raise ValueError(
                f"PackageHeader encodes num_io_bindings as int8 (<= 127); got {len(lowered.io_bindings)}."
            )
        io_trailer_bytes = pack_package_io_bindings(lowered.io_bindings)
        hdr_reserved_u8 = len(lowered.io_bindings)
    else:
        io_trailer_bytes = b""
        hdr_reserved_u8 = 0

    payload = (
        layers_bytes +
        pad_after_layers +
        lowered.weights_blob +
        pad_after_weights +
        lowered.epilogue_blob +
        pad_end +
        io_trailer_bytes
    )
    payload_crc = compute_crc32(payload)

    hdr_flags = pack_package_flags(
        int(lowered.required_features), int(hw.simd_k), int(lowered.required_onchip_kb)
    )
    hdr = PackageHeader(
        magic           = LITENPU_PKG_MAGIC,
        abi_version     = LITENPU_PKG_ABI_VERSION,
        flags           = hdr_flags,
        num_layers      = num_layers,
        arena_bytes     = lowered.arena_bytes,
        input_offset    = lowered.input_offset,
        input_bytes     = lowered.input_bytes,
        output_offset   = lowered.output_offset,
        output_bytes    = lowered.output_bytes,
        tile_m          = lowered.hw_config.tile_m,
        tile_n          = lowered.hw_config.tile_n,
        tile_k          = lowered.hw_config.tile_k,
        reserved_u8     = hdr_reserved_u8,
        input_dtype     = int(lowered.input_dtype),
        output_dtype    = int(lowered.output_dtype),
        input_zp        = lowered.input_zp,
        output_zp       = lowered.output_zp,
        weights_offset  = weights_offset,
        weights_bytes   = weights_bytes,
        epilogue_offset = epilogue_offset,
        epilogue_bytes  = epilogue_bytes,
        payload_crc32   = payload_crc,
    )
    pkg_bytes = hdr.pack() + payload
    assert len(pkg_bytes) % LITENPU_ALIGN_BYTES == 0
    # Single canonical trailer rule shared with common / emulator / C runtime / C driver.
    assert package_trailer_layout(hdr)[2] == len(pkg_bytes), "packer / canonical trailer rule mismatch"
    return hdr, pkg_bytes


def parse_package(pkg_bytes: bytes) -> tuple[PackageHeader, list[LayerDesc], memoryview, memoryview]:
    """Validate magic, ABI version, alignment, and IEEE CRC32, then unpack header & layer table."""
    hdr = PackageHeader.unpack(pkg_bytes)
    if len(pkg_bytes) < PackageHeader.SIZE_BYTES + hdr.num_layers * LayerDesc.SIZE_BYTES:
        raise ValueError("Truncated LiteNPU package: shorter than layer descriptor table.")

    _trailer_off, _io_cnt, expected_bytes = package_trailer_layout(hdr)
    if len(pkg_bytes) < expected_bytes:
        raise ValueError(
            f"Truncated LiteNPU package: {len(pkg_bytes)} bytes < expected {expected_bytes} bytes."
        )
    actual_crc = compute_crc32(pkg_bytes[PackageHeader.SIZE_BYTES:expected_bytes])
    if actual_crc != hdr.payload_crc32:
        raise ValueError(
            f"LiteNPU package CRC32 mismatch: expected 0x{hdr.payload_crc32:08x}, got 0x{actual_crc:08x}."
        )

    layers: list[LayerDesc] = []
    for i in range(hdr.num_layers):
        off = hdr.layers_offset + i * LayerDesc.SIZE_BYTES
        layers.append(LayerDesc.unpack(pkg_bytes[off:off + LayerDesc.SIZE_BYTES]))

    mv = memoryview(pkg_bytes)
    weights_mv = mv[hdr.weights_offset:hdr.weights_offset + hdr.weights_bytes]
    epilogue_mv = mv[hdr.epilogue_offset:hdr.epilogue_offset + hdr.epilogue_bytes]
    return hdr, layers, weights_mv, epilogue_mv


# C Header & Sidecar Metadata Exporters ------------------------------------------------------------

def format_c_header(
    pkg_bytes: bytes,
    lowered: LoweredProgram,
    symbol_name: str = "litenpu_model_pkg",
) -> str:
    """Format a 64B-aligned C99 header (`model_pkg.h`) for `ModelSource.EMBEDDED_C_ARRAY`."""
    guard = f"{symbol_name.upper()}_H"
    lines = [
        "/*",
        " * Auto-generated by LiteNPU compiler (`litenpu.compiler.packer`).",
        f" * Model       : {lowered.graph_name}",
        f" * Layers      : {len(lowered.layer_descs)}",
        f" * Tile Config : TM={lowered.hw_config.tile_m}, TN={lowered.hw_config.tile_n}, "
        f"TK={lowered.hw_config.tile_k}, SIMD_K={lowered.hw_config.simd_k}",
        f" * Features    : {HWFeature.format_expr(lowered.required_features)} (0x{int(lowered.required_features):04x})",
        f" * Package Len : {len(pkg_bytes)} bytes",
        f" * Arena Bytes : {lowered.arena_bytes} bytes",
        " */",
        "",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"#define LITENPU_MODEL_PKG_LEN      {len(pkg_bytes)}u",
        f"#define LITENPU_MODEL_ARENA_BYTES  {lowered.arena_bytes}u",
        f"#define LITENPU_MODEL_INPUT_BYTES  {lowered.input_bytes}u",
        f"#define LITENPU_MODEL_OUTPUT_BYTES {lowered.output_bytes}u",
        f"#define LITENPU_INPUT_DTYPE        {int(lowered.input_dtype)}u",
        f"#define LITENPU_OUTPUT_DTYPE       {int(lowered.output_dtype)}u",
        f"#define LITENPU_INPUT_SCALE        {lowered.input_scale:.10e}f",
        f"#define LITENPU_INPUT_ZP           ({lowered.input_zp})",
        f"#define LITENPU_OUTPUT_SCALE       {lowered.output_scale:.10e}f",
        f"#define LITENPU_OUTPUT_ZP          ({lowered.output_zp})",
    ]
    in_b  = [b for b in lowered.io_bindings if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    out_b = [b for b in lowered.io_bindings if int(b.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
    n_in  = len(in_b)  if in_b  else (len(lowered.input_names)  if lowered.input_names  else 1)
    n_out = len(out_b) if out_b else (len(lowered.output_names) if lowered.output_names else 1)
    if n_in != 1 or n_out != 1:
        lines.extend([
            f"#define LITENPU_MODEL_NUM_INPUTS   {n_in}u",
            f"#define LITENPU_MODEL_NUM_OUTPUTS  {n_out}u",
        ])
        for i, b in enumerate(in_b):
            lines.extend([
                f"#define LITENPU_MODEL_IN{i}_BYTES   {int(b.byte_size)}u",
                f"#define LITENPU_MODEL_IN{i}_DTYPE   {int(b.dtype)}u",
                f"#define LITENPU_MODEL_IN{i}_SCALE   {float(b.scale):.10e}f",
                f"#define LITENPU_MODEL_IN{i}_ZP      ({int(b.zp)})",
            ])
        for i, b in enumerate(out_b):
            lines.extend([
                f"#define LITENPU_MODEL_OUT{i}_BYTES  {int(b.byte_size)}u",
                f"#define LITENPU_MODEL_OUT{i}_DTYPE  {int(b.dtype)}u",
                f"#define LITENPU_MODEL_OUT{i}_SCALE  {float(b.scale):.10e}f",
                f"#define LITENPU_MODEL_OUT{i}_ZP     ({int(b.zp)})",
            ])
    lines.extend([
        "",
        f"static const uint8_t {symbol_name}[{len(pkg_bytes)}] __attribute__((aligned(64))) = {{",
    ])

    row_size = 16
    for start in range(0, len(pkg_bytes), row_size):
        chunk = pkg_bytes[start:start + row_size]
        hex_items = ", ".join(f"0x{b:02x}" for b in chunk)
        comma = "," if (start + row_size) < len(pkg_bytes) else ""
        lines.append(f"    {hex_items}{comma}")

    lines.extend([
        "};",
        "",
        f"#endif /* {guard} */",
        "",
    ])
    return "\n".join(lines)


def compute_layer_ops(layer_descs: list[LayerDesc], tile_m: int = 16) -> dict:
    """Compute per-inference logical and tile-padded MAC / OP counts across HW-accelerated layers."""
    logical_macs = 0
    padded_macs = 0
    logical_w4_macs = 0
    padded_w4_macs = 0
    logical_pw_ops = 0
    tm = max(1, int(tile_m))
    for d in layer_descs:
        if not (d.flags & int(LayerFlags.HW_ACCELERATED)):
            continue
        m_logical = int(d.out_h) * int(d.out_w)
        n_logical = int(d.out_c)
        if d.op_type in (int(OpType.GEMM), int(OpType.CONV2D)):
            if d.op_type == int(OpType.CONV2D):
                kh_u, kw_u, _, _ = d.unpack_kernel()
                kh = max(kh_u, 1)
                kw = max(kw_u, 1)
                groups = max(1, int(d.aux_u16))
                k_logical = kh * kw * (int(d.in_c) // groups)
            else:
                k_logical = int(d.in_c)
            l_mac = m_logical * n_logical * k_logical
            p_mac = int(d.m_padded) * int(d.n_padded) * int(d.k_padded)
            logical_macs += l_mac
            padded_macs += p_mac
            if d.w_dtype in (int(DType.INT4), int(DType.UINT4)):
                logical_w4_macs += l_mac
                padded_w4_macs += p_mac
        elif d.op_type == int(OpType.BATCHED_MATMUL):
            batch = max(1, int(d.aux_u16))
            m_per = (
                int(d.in_w)
                if (batch > 1 and d.in_h == batch and d.out_h == batch)
                else (int(d.out_h) * int(d.out_w))
            )
            k_logical = int(d.in_c)
            logical_macs += batch * m_per * n_logical * k_logical
            m_pad_tot = batch * align_up(m_per, tm)
            padded_macs += m_pad_tot * int(d.n_padded) * int(d.k_padded)
        elif d.op_type == int(OpType.DEPTHWISE_CONV2D):
            kh_u, kw_u, _, _ = d.unpack_kernel()
            kh = max(kh_u, 1)
            kw = max(kw_u, 1)
            logical_macs += m_logical * n_logical * (kh * kw)
            padded_macs += int(d.m_padded) * int(d.n_padded) * (kh * kw)
        elif d.op_type in (
            int(OpType.LAYERNORM),
            int(OpType.RMSNORM),
            int(OpType.SOFTMAX),
        ):
            base_m = int(d.out_h) * int(d.out_w)
            is_causal = (d.op_type == int(OpType.SOFTMAX)) and bool(d.reserved0 & 1)
            batch = int(d.aux_u16) if ((not is_causal) and int(d.aux_u16) > 1 and int(d.m_padded) != base_m) else 1
            mult_ops = 4 if d.op_type == int(OpType.LAYERNORM) else 3
            logical_pw_ops += mult_ops * base_m * batch * n_logical
        elif d.op_type == int(OpType.TRANSPOSE_2D):
            if d.reserved0 == 0:  # MAT2D
                m_rows = int(d.out_c)
                n_cols = int(d.in_c)
                in_tot = int(d.in_h) * int(d.in_w)
                batch = int(d.aux_u16) if int(d.aux_u16) > 1 else (in_tot // max(1, m_rows))
                logical_pw_ops += max(1, batch) * m_rows * n_cols
            else:
                logical_pw_ops += m_logical * n_logical
        elif d.op_type in (
            int(OpType.MAXPOOL2D),
            int(OpType.AVGPOOL2D),
            int(OpType.GLOBAL_AVGPOOL2D),
            int(OpType.GLOBAL_MAXPOOL2D),
            int(OpType.ELEMWISE_ADD),
            int(OpType.ELEMWISE_MUL),
            int(OpType.LUT_ACT),
        ):
            logical_pw_ops += m_logical * n_logical

    return {
        "logical_macs_per_inf":    logical_macs,
        "logical_ops_per_inf":     2 * logical_macs + logical_pw_ops,
        "padded_macs_per_inf":     padded_macs,
        "padded_ops_per_inf":      2 * padded_macs + logical_pw_ops,
        "logical_w4_macs_per_inf": logical_w4_macs,
        "padded_w4_macs_per_inf":  padded_w4_macs,
    }


_IO_LAYOUT_NAMES = {
    IO_LAYOUT_RAW:  "RAW",
    IO_LAYOUT_NCHW: "NCHW",
    IO_LAYOUT_NCL:  "NCL",
}


def build_metadata_dict(header: PackageHeader, lowered: LoweredProgram, pkg_len: int) -> dict:
    """Build JSON-serializable compilation metadata dictionary."""
    req_f = header.required_features

    def _io_meta(b) -> dict:
        ndim        = max(1, min(4, int(b.ndim)))
        shape       = [int(b.shape0), int(b.shape1), int(b.shape2), int(b.shape3)][:ndim]
        layout_code = int(b.layout)
        prepack_kind = int(getattr(b, "prepack_kind", IO_PREPACK_NONE))
        storage_bytes = io_binding_storage_bytes(b) if io_binding_requires_prepack(b) else int(b.byte_size)
        return {
            "name":             b.name,
            "direction":        int(b.direction),
            "dtype":            DType(int(b.dtype)).name,
            "dtype_code":       int(b.dtype),
            "zp":               int(b.zp),
            "scale":            float(b.scale),
            "ndim":             ndim,
            "shape":            shape,
            "layout":           _IO_LAYOUT_NAMES.get(layout_code, "RAW"),
            "layout_code":      layout_code,
            "arena_offset":     int(b.arena_offset),
            "byte_size":        int(b.byte_size),
            "row_stride_bytes": int(b.row_stride_bytes),
            "prepack_kind":     prepack_kind,
            "prepack_kind_name": IO_PREPACK_KIND_NAMES.get(prepack_kind, f"PREPACK_{prepack_kind}"),
            "prepack_pad_value": int(getattr(b, "prepack_pad_value", 0)) & 0xFF,
            "prepack_flags":    int(getattr(b, "prepack_flags", 0)) & 0xFF,
            "storage_bytes":    int(storage_bytes),
            "logical_channels": int(io_binding_logical_channels(b)),
            "logical_rows":     int(io_binding_logical_rows(b)),
            "padded_channels":  int(int(b.row_stride_bytes) // max(1, dtype_element_bytes(int(b.dtype)))),
            "channel_expansion": (
                round(float(int(b.row_stride_bytes) // max(1, dtype_element_bytes(int(b.dtype)))) /
                      float(io_binding_logical_channels(b)), 6)
                if io_binding_logical_channels(b) > 0 else None
            ),
        }

    in_meta  = [_io_meta(b) for b in lowered.io_bindings if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    out_meta = [_io_meta(b) for b in lowered.io_bindings if int(b.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
    return {
        "graph_name":            lowered.graph_name,
        "abi_version":           header.abi_version,
        "pkg_bytes":             pkg_len,
        "payload_crc32":         f"0x{header.payload_crc32:08x}",
        "num_layers":            header.num_layers,
        "arena_bytes":           header.arena_bytes,
        "scratch_offset":        lowered.scratch_offset,
        "scratch_bytes":         lowered.scratch_bytes,
        "tile_m":                lowered.hw_config.tile_m,
        "tile_n":                lowered.hw_config.tile_n,
        "tile_k":                lowered.hw_config.tile_k,
        "simd_k":                lowered.hw_config.simd_k,
        "lanes_n":               lowered.hw_config.lanes_n,
        "features":              lowered.hw_config.features_expr,
        "feature_mask":          lowered.hw_config.feature_mask,
        "required_features":     HWFeature.format_expr(req_f),
        "required_feature_mask": int(req_f),
        "input_dtype":           DType(header.input_dtype).name,
        "output_dtype":          DType(header.output_dtype).name,
        "input_nchw_shape":      list(lowered.input_nchw_shape),
        "output_shape":          list(lowered.output_shape),
        "input_offset":          header.input_offset,
        "input_bytes":           header.input_bytes,
        "input_scale":           lowered.input_scale,
        "input_zp":              header.input_zp,
        "output_offset":         header.output_offset,
        "output_bytes":          header.output_bytes,
        "output_scale":          lowered.output_scale,
        "output_zp":             header.output_zp,
        "weights_offset":        header.weights_offset,
        "weights_bytes":         header.weights_bytes,
        "epilogue_offset":       header.epilogue_offset,
        "epilogue_bytes":        header.epilogue_bytes,
        "num_io_bindings":       int(header.reserved_u8),
        "input_names":           list(lowered.input_names) if lowered.input_names else [],
        "output_names":          list(lowered.output_names) if lowered.output_names else [],
        "inputs":                in_meta,
        "outputs":               out_meta,
        **compute_layer_ops(lowered.layer_descs, tile_m=lowered.hw_config.tile_m),
    }


def compile_onnx_to_package(
    onnx_path: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    output_pkg_path: str | None = None,
    output_c_header_path: str | None = None,
    output_meta_json_path: str | None = None,
    c_symbol_name: str = "litenpu_model_pkg",
    include_io_bindings: bool = True,
) -> CompiledPackage:
    """End-to-end compiler entry point: ONNX QDQ -> GraphIR -> LoweredProgram -> `litenpu_pkg.bin`."""
    graph_ir = extract_onnx_qdq_graph(onnx_path)
    lowered = lower_graph_ir(graph_ir, hw_config=hw_config)
    hdr, pkg_bytes = serialize_package(lowered, include_io_bindings=include_io_bindings)

    if output_pkg_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_pkg_path)), exist_ok=True)
        with open(output_pkg_path, "wb") as f:
            f.write(pkg_bytes)

    if output_c_header_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_c_header_path)), exist_ok=True)
        c_text = format_c_header(pkg_bytes, lowered, symbol_name=c_symbol_name)
        with open(output_c_header_path, "w", encoding="utf-8") as f:
            f.write(c_text)

    if output_meta_json_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_meta_json_path)), exist_ok=True)
        meta = build_metadata_dict(hdr, lowered, len(pkg_bytes))
        with open(output_meta_json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return CompiledPackage(
        graph_ir       = graph_ir,
        lowered        = lowered,
        header         = hdr,
        pkg_bytes      = pkg_bytes,
        pkg_path       = output_pkg_path,
        c_header_path  = output_c_header_path,
        meta_json_path = output_meta_json_path,
    )
