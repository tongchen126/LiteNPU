#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared package-assembly helper used by unit tests."""

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
    DType,
    HardwareConfig,
    LayerDesc,
    PackageHeader,
    align_up,
    compute_crc32,
    pack_package_flags,
)


def _assemble_pkg(
    layers: list[LayerDesc],
    weights_blob: bytes,
    epilogue_blob: bytes,
    arena_bytes: int,
    input_offset: int,
    input_bytes: int,
    output_offset: int,
    output_bytes: int,
    input_zp: int = 0,
    output_zp: int = 0,
    hw_cfg: HardwareConfig = HardwareConfig(),
) -> bytes:
    layers_bytes = b"".join(l.pack() for l in layers)
    layers_end = PackageHeader.SIZE_BYTES + len(layers_bytes)
    weights_off = align_up(layers_end, LITENPU_ALIGN_BYTES)
    pad_l = b"\x00" * (weights_off - layers_end)

    w_padded_len = align_up(len(weights_blob), LITENPU_ALIGN_BYTES)
    w_pad = b"\x00" * (w_padded_len - len(weights_blob))
    epi_off = weights_off + w_padded_len

    epi_padded_len = align_up(len(epilogue_blob), LITENPU_ALIGN_BYTES)
    epi_pad = b"\x00" * (epi_padded_len - len(epilogue_blob))

    payload = layers_bytes + pad_l + weights_blob + w_pad + epilogue_blob + epi_pad
    crc = compute_crc32(payload)
    hdr = PackageHeader(
        magic           = LITENPU_PKG_MAGIC,
        abi_version     = LITENPU_PKG_ABI_VERSION,
        flags           = pack_package_flags(0, hw_cfg.simd_k),
        num_layers      = len(layers),
        arena_bytes     = align_up(arena_bytes, LITENPU_ALIGN_BYTES),
        input_offset    = input_offset,
        input_bytes     = input_bytes,
        output_offset   = output_offset,
        output_bytes    = output_bytes,
        tile_m          = hw_cfg.tile_m,
        tile_n          = hw_cfg.tile_n,
        tile_k          = hw_cfg.tile_k,
        reserved_u8     = 0,
        input_dtype     = int(DType.INT8),
        output_dtype    = int(DType.INT8),
        input_zp        = input_zp,
        output_zp       = output_zp,
        weights_offset  = weights_off,
        weights_bytes   = w_padded_len,
        epilogue_offset = epi_off,
        epilogue_bytes  = epi_padded_len,
        payload_crc32   = crc,
    )
    return hdr.pack() + payload
