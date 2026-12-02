#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Binary `litexnn_pkg.bin` serializer, C header exporter, and end-to-end compile helper (Unit U2)."""

import json
import os
from dataclasses import dataclass

import onnx

from litexnn.common import (
    LITEXNN_ABI_VERSION,
    LITEXNN_ALIGN_BYTES,
    LITEXNN_PKG_MAGIC,
    DType,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    align_up,
    compute_crc32,
)
from litexnn.compiler.frontend_onnx import extract_onnx_qdq_graph
from litexnn.compiler.ir import GraphIR
from litexnn.compiler.lowering import LoweredProgram, lower_graph_ir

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


def serialize_package(lowered: LoweredProgram) -> tuple[PackageHeader, bytes]:
    """Serialize `LoweredProgram` into a 64B-aligned `litexnn_pkg.bin` byte image + `PackageHeader`."""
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
    weights_offset = align_up(layers_end, LITEXNN_ALIGN_BYTES)
    pad_after_layers = b"\x00" * (weights_offset - layers_end)

    weights_bytes = len(lowered.weights_blob)
    epilogue_offset = align_up(weights_offset + weights_bytes, LITEXNN_ALIGN_BYTES)
    pad_after_weights = b"\x00" * (epilogue_offset - (weights_offset + weights_bytes))

    epilogue_bytes = len(lowered.epilogue_blob)
    total_unaligned = epilogue_offset + epilogue_bytes
    total_aligned = align_up(total_unaligned, LITEXNN_ALIGN_BYTES)
    pad_end = b"\x00" * (total_aligned - total_unaligned)

    # Encode `simd_k` in `PackageHeader.reserved_u8` (backward-compatible diagnostic hint; default 8).
    payload = (
        layers_bytes +
        pad_after_layers +
        lowered.weights_blob +
        pad_after_weights +
        lowered.epilogue_blob +
        pad_end
    )
    payload_crc = compute_crc32(payload)

    hdr = PackageHeader(
        magic           = LITEXNN_PKG_MAGIC,
        abi_version     = LITEXNN_ABI_VERSION,
        flags           = 0,
        num_layers      = num_layers,
        arena_bytes     = lowered.arena_bytes,
        input_offset    = lowered.input_offset,
        input_bytes     = lowered.input_bytes,
        output_offset   = lowered.output_offset,
        output_bytes    = lowered.output_bytes,
        tile_m          = lowered.hw_config.tile_m,
        tile_n          = lowered.hw_config.tile_n,
        tile_k          = lowered.hw_config.tile_k,
        reserved_u8     = lowered.hw_config.simd_k,
        input_dtype     = int(DType.INT8),
        output_dtype    = int(DType.INT8),
        input_zp        = lowered.input_zp,
        output_zp       = lowered.output_zp,
        weights_offset  = weights_offset,
        weights_bytes   = weights_bytes,
        epilogue_offset = epilogue_offset,
        epilogue_bytes  = epilogue_bytes,
        payload_crc32   = payload_crc,
    )
    pkg_bytes = hdr.pack() + payload
    assert len(pkg_bytes) % LITEXNN_ALIGN_BYTES == 0
    return hdr, pkg_bytes


def parse_package(pkg_bytes: bytes) -> tuple[PackageHeader, list[LayerDesc], memoryview, memoryview]:
    """Validate magic, ABI version, alignment, and IEEE CRC32, then unpack header & layer table."""
    hdr = PackageHeader.unpack(pkg_bytes)
    if len(pkg_bytes) < PackageHeader.SIZE_BYTES + hdr.num_layers * LayerDesc.SIZE_BYTES:
        raise ValueError("Truncated LiteXNN package: shorter than layer descriptor table.")

    actual_crc = compute_crc32(pkg_bytes[PackageHeader.SIZE_BYTES:])
    if actual_crc != hdr.payload_crc32:
        raise ValueError(
            f"LiteXNN package CRC32 mismatch: expected 0x{hdr.payload_crc32:08x}, got 0x{actual_crc:08x}."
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
    symbol_name: str = "litexnn_model_pkg",
) -> str:
    """Format a 64B-aligned C99 header (`model_pkg.h`) for `ModelSource.EMBEDDED_C_ARRAY`."""
    guard = f"{symbol_name.upper()}_H"
    lines = [
        "/*",
        " * Auto-generated by LiteXNN compiler (`litexnn.compiler.packer`).",
        f" * Model       : {lowered.graph_name}",
        f" * Layers      : {len(lowered.layer_descs)}",
        f" * Tile Config : TM={lowered.hw_config.tile_m}, TN={lowered.hw_config.tile_n}, "
        f"TK={lowered.hw_config.tile_k}, SIMD_K={lowered.hw_config.simd_k}",
        f" * Package Len : {len(pkg_bytes)} bytes",
        f" * Arena Bytes : {lowered.arena_bytes} bytes",
        " */",
        "",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"#define LITEXNN_MODEL_PKG_LEN      {len(pkg_bytes)}u",
        f"#define LITEXNN_MODEL_ARENA_BYTES  {lowered.arena_bytes}u",
        f"#define LITEXNN_MODEL_INPUT_BYTES  {lowered.input_bytes}u",
        f"#define LITEXNN_MODEL_OUTPUT_BYTES {lowered.output_bytes}u",
        f"#define LITEXNN_INPUT_SCALE        {lowered.input_scale:.10e}f",
        f"#define LITEXNN_INPUT_ZP           ({lowered.input_zp})",
        f"#define LITEXNN_OUTPUT_SCALE       {lowered.output_scale:.10e}f",
        f"#define LITEXNN_OUTPUT_ZP          ({lowered.output_zp})",
        "",
        f"static const uint8_t {symbol_name}[{len(pkg_bytes)}] __attribute__((aligned(64))) = {{",
    ]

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


def compute_layer_ops(layer_descs: list[LayerDesc]) -> dict:
    """Compute per-inference logical and tile-padded MAC / OP counts across HW-accelerated layers."""
    logical_macs = 0
    padded_macs = 0
    for d in layer_descs:
        if not (d.flags & int(LayerFlags.HW_ACCELERATED)):
            continue
        m_logical = int(d.out_h) * int(d.out_w)
        n_logical = int(d.out_c)
        if d.op_type == int(OpType.CONV2D):
            kh = max((d.kernel_packed >> 12) & 0xF, 1)
            kw = max((d.kernel_packed >> 8) & 0xF, 1)
            k_logical = kh * kw * int(d.in_c)
        else:
            k_logical = int(d.in_c)
        logical_macs += m_logical * n_logical * k_logical
        padded_macs += int(d.m_padded) * int(d.n_padded) * int(d.k_padded)

    return {
        "logical_macs_per_inf": logical_macs,
        "logical_ops_per_inf":  2 * logical_macs,
        "padded_macs_per_inf":  padded_macs,
        "padded_ops_per_inf":   2 * padded_macs,
    }


def build_metadata_dict(header: PackageHeader, lowered: LoweredProgram, pkg_len: int) -> dict:
    """Build JSON-serializable compilation metadata dictionary."""
    return {
        "graph_name":       lowered.graph_name,
        "abi_version":      header.abi_version,
        "pkg_bytes":        pkg_len,
        "payload_crc32":    f"0x{header.payload_crc32:08x}",
        "num_layers":       header.num_layers,
        "arena_bytes":      header.arena_bytes,
        "scratch_offset":   lowered.scratch_offset,
        "scratch_bytes":    lowered.scratch_bytes,
        "tile_m":           lowered.hw_config.tile_m,
        "tile_n":           lowered.hw_config.tile_n,
        "tile_k":           lowered.hw_config.tile_k,
        "simd_k":           lowered.hw_config.simd_k,
        "lanes_n":          lowered.hw_config.lanes_n,
        "input_nchw_shape": list(lowered.input_nchw_shape),
        "output_shape":     list(lowered.output_shape),
        "input_offset":     header.input_offset,
        "input_bytes":      header.input_bytes,
        "input_scale":      lowered.input_scale,
        "input_zp":         header.input_zp,
        "output_offset":    header.output_offset,
        "output_bytes":     header.output_bytes,
        "output_scale":     lowered.output_scale,
        "output_zp":        header.output_zp,
        "weights_offset":   header.weights_offset,
        "weights_bytes":    header.weights_bytes,
        "epilogue_offset":  header.epilogue_offset,
        "epilogue_bytes":   header.epilogue_bytes,
        **compute_layer_ops(lowered.layer_descs),
    }


def compile_onnx_to_package(
    onnx_path: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    output_pkg_path: str | None = None,
    output_c_header_path: str | None = None,
    output_meta_json_path: str | None = None,
    c_symbol_name: str = "litexnn_model_pkg",
) -> CompiledPackage:
    """End-to-end compiler entry point: ONNX QDQ -> GraphIR -> LoweredProgram -> `litexnn_pkg.bin`."""
    graph_ir = extract_onnx_qdq_graph(onnx_path)
    lowered = lower_graph_ir(graph_ir, hw_config=hw_config)
    hdr, pkg_bytes = serialize_package(lowered)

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
