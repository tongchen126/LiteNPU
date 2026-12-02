#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bit-exact Python Golden Tile Emulator operating solely on `litexnn_pkg.bin` (Unit U3)."""

import os

import numpy as np

from litexnn.common import (
    ChannelEpilogue,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    requantize_int32,
)
from litexnn.compiler.packer import parse_package

# Low-Level Kernel Unpack & NHWC Lowering Helpers --------------------------------------------------

def _unpack_kernel(kernel_packed: int) -> tuple[int, int, int, int]:
    kh = (kernel_packed >> 12) & 0xF
    kw = (kernel_packed >> 8) & 0xF
    sh = (kernel_packed >> 4) & 0xF
    sw = kernel_packed & 0xF
    return kh, kw, sh, sw


def _unpack_pads(pads_packed: int) -> tuple[int, int, int, int]:
    pad_t = (pads_packed >> 24) & 0xFF
    pad_l = (pads_packed >> 16) & 0xFF
    pad_b = (pads_packed >> 8) & 0xFF
    pad_r = pads_packed & 0xFF
    return pad_t, pad_l, pad_b, pad_r


def materialize_hw_input_buffer(
    arena: bytearray,
    layer: LayerDesc,
) -> None:
    """Materialize `[m_padded, k_padded]` activation scratch buffer at `layer.in2_arena_off`.

    Padding rules (exact match with C99 `im2col_nhwc` in Unit U6):
      - Spatial out-of-bounds `(ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)` pads with `layer.in_zp`
        so `(q_x - in_zp) == 0` in the real domain.
      - Tile alignment tail rows `m in [M .. m_padded)` and tail columns `k in [K .. k_padded)` pad
        with `0` (NOT `in_zp`!) because packed weight tail columns are `0` and `-in_zp * sum_k(w)`
        was folded strictly over logical `k in [0 .. K-1]`.
    """
    m_logical = layer.out_h * layer.out_w
    dst_bytes = layer.m_padded * layer.k_padded
    scratch = np.zeros((layer.m_padded, layer.k_padded), dtype=np.int8)

    in_bytes = layer.in_h * layer.in_w * layer.in_c
    x_nhwc = np.frombuffer(
        arena, dtype=np.int8, count=in_bytes, offset=layer.in_arena_off
    ).reshape(layer.in_h, layer.in_w, layer.in_c)

    if layer.op_type == int(OpType.CONV2D):
        kh, kw, sh, sw = _unpack_kernel(layer.kernel_packed)
        pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
        k_logical = kh * kw * layer.in_c

        if pad_t or pad_l or pad_b or pad_r:
            x_pad = np.pad(
                x_nhwc,
                ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                mode="constant",
                constant_values=np.int8(layer.in_zp),
            )
        else:
            x_pad = x_nhwc

        s_h, s_w, s_c = x_pad.strides
        patches = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(layer.out_h, layer.out_w, kh, kw, layer.in_c),
            strides=(s_h * sh, s_w * sw, s_h, s_w, s_c),
        )
        scratch[:m_logical, :k_logical] = patches.reshape(m_logical, k_logical)
    else:
        # GEMM: copy `[M, in_c]` and zero-pad `m >= M` and `k >= in_c`.
        scratch[:m_logical, :layer.in_c] = x_nhwc.reshape(m_logical, layer.in_c)

    arena[layer.in2_arena_off:layer.in2_arena_off + dst_bytes] = scratch.tobytes()


# Single-Tile Hardware Datapath Emulation ----------------------------------------------------------

def emulate_single_tile(
    act_rows_i8: np.ndarray,
    weight_tile_packed_i8: np.ndarray,
    epilogue_bytes: bytes | memoryview,
    tile_m: int,
    tile_n: int,
    simd_k: int,
    per_channel: bool,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    accum_init: bool = True,
    accum_out: bool = True,
    prev_acc_i32: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bit-exact emulation of a single `[tile_m, tile_n]` Hardware Tile Engine job.

    Parameters
    ----------
    act_rows_i8 : np.ndarray, shape `(tile_m, k_len)`, dtype `int8`
    weight_tile_packed_i8 : np.ndarray, shape `(k_len // simd_k, tile_n, simd_k)`, dtype `int8`
    epilogue_bytes : `12 * tile_n` bytes (`ChannelEpilogue[0 .. tile_n - 1]`)

    Returns
    -------
    acc_i32 : np.ndarray, shape `(tile_m, tile_n)`, dtype `int32`
    out_tile_i8 : np.ndarray, shape `(tile_m, tile_n)`, dtype `int8` (or `None` if `not accum_out`)
    """
    k_len = act_rows_i8.shape[1]
    assert act_rows_i8.shape == (tile_m, k_len)
    assert weight_tile_packed_i8.shape == (k_len // simd_k, tile_n, simd_k)

    if accum_init or prev_acc_i32 is None:
        acc = np.zeros((tile_m, tile_n), dtype=np.int32)
    else:
        acc = prev_acc_i32.astype(np.int32).copy()

    # Exact K-step SIMD_K reduction matching RTL PEArray -> Accumulator order:
    act_steps = act_rows_i8.reshape(tile_m, k_len // simd_k, simd_k).astype(np.int32)
    w_steps = weight_tile_packed_i8.astype(np.int32)
    for ks in range(k_len // simd_k):
        # `[tile_m, simd_k] @ [simd_k, tile_n] -> [tile_m, tile_n]`
        acc = (acc + (act_steps[:, ks, :] @ w_steps[ks, :, :].T)).astype(np.int32)

    if not accum_out:
        return acc, None

    eff_bias = np.zeros((tile_n,), dtype=np.int32)
    mult = np.zeros((tile_n,), dtype=np.int32)
    rshift = np.zeros((tile_n,), dtype=np.uint8)

    if per_channel:
        for nl in range(tile_n):
            rec = ChannelEpilogue.unpack(epilogue_bytes[nl * 12:(nl + 1) * 12])
            eff_bias[nl] = rec.effective_bias
            mult[nl] = rec.mult
            rshift[nl] = rec.rshift
    else:
        rec = ChannelEpilogue.unpack(epilogue_bytes[:12])
        eff_bias[:] = rec.effective_bias
        mult[:] = rec.mult
        rshift[:] = rec.rshift

    out_tile = requantize_int32(
        acc_i32            = acc,
        effective_bias_i32 = eff_bias[None, :],
        mult_i32           = mult[None, :],
        total_rshift_u8    = rshift[None, :],
        zp_out             = out_zp,
        clamp_min          = clamp_min,
        clamp_max          = clamp_max,
    )
    return acc, out_tile


# Full-Package Golden Tile Emulator ----------------------------------------------------------------

class GoldenTileEmulator:
    """Bit-exact reference executor operating strictly on `litexnn_pkg.bin` + quantized input."""

    def __init__(self, pkg_bytes_or_path: bytes | str):
        if isinstance(pkg_bytes_or_path, str):
            with open(pkg_bytes_or_path, "rb") as f:
                self.pkg_bytes = f.read()
        else:
            self.pkg_bytes = bytes(pkg_bytes_or_path)

        self.header, self.layers, self.weights_mv, self.epilogue_mv = parse_package(self.pkg_bytes)
        self.tile_m = int(self.header.tile_m)
        self.tile_n = int(self.header.tile_n)
        self.tile_k = int(self.header.tile_k)
        self.simd_k = int(self.header.reserved_u8) if int(self.header.reserved_u8) > 0 else 8

    def run(
        self,
        input_i8: np.ndarray,
        return_arena: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, bytearray]:
        """Execute all layers in topological order inside a simulated physical DDR arena."""
        in_flat = np.ascontiguousarray(input_i8, dtype=np.int8).reshape(-1)
        if in_flat.nbytes != self.header.input_bytes:
            raise ValueError(
                f"Input byte length mismatch: expected {self.header.input_bytes}, got {in_flat.nbytes}."
            )

        arena = bytearray(self.header.arena_bytes)
        arena[self.header.input_offset:self.header.input_offset + self.header.input_bytes] = in_flat.tobytes()

        for layer in self.layers:
            self._execute_layer(arena, layer)

        out_buf = np.frombuffer(
            arena,
            dtype=np.int8,
            count=self.header.output_bytes,
            offset=self.header.output_offset,
        ).copy()
        last = self.layers[-1]
        if last.out_h * last.out_w * last.out_c == self.header.output_bytes:
            out_shaped = out_buf.reshape(last.out_h, last.out_w, last.out_c)
        else:
            out_shaped = out_buf

        if return_arena:
            return out_shaped, arena
        return out_shaped

    def _execute_layer(self, arena: bytearray, layer: LayerDesc) -> None:
        flags = LayerFlags(layer.flags)
        op = OpType(layer.op_type)

        if LayerFlags.HW_ACCELERATED in flags:
            if LayerFlags.IM2COL_NEEDED in flags:
                materialize_hw_input_buffer(arena, layer)
                act_base = layer.in2_arena_off
            else:
                act_base = layer.in_arena_off

            tm, tn, sk = self.tile_m, self.tile_n, self.simd_k
            m_tiles = layer.m_padded // tm
            n_tiles = layer.n_padded // tn
            k_padded = layer.k_padded
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)

            act_mat = np.frombuffer(
                arena,
                dtype=np.int8,
                count=layer.m_padded * k_padded,
                offset=act_base,
            ).reshape(layer.m_padded, k_padded)

            out_mat = np.frombuffer(
                arena,
                dtype=np.int8,
                count=layer.m_padded * layer.n_padded,
                offset=layer.out_arena_off,
            ).reshape(layer.m_padded, layer.n_padded)

            w_layer_bytes = layer.n_padded * k_padded
            w_layer = np.frombuffer(
                self.weights_mv,
                dtype=np.int8,
                count=w_layer_bytes,
                offset=layer.weight_pkg_off,
            ).reshape(n_tiles, k_padded // sk, tn, sk)

            for nt in range(n_tiles):
                epi_off = layer.epilogue_pkg_off + (nt * tn * 12 if per_ch else 0)
                epi_len = (tn * 12) if per_ch else 12
                epi_slice = self.epilogue_mv[epi_off:epi_off + epi_len]

                for mt in range(m_tiles):
                    act_rows = act_mat[mt * tm:(mt + 1) * tm, :]
                    _, out_tile = emulate_single_tile(
                        act_rows_i8           = act_rows,
                        weight_tile_packed_i8 = w_layer[nt],
                        epilogue_bytes        = epi_slice,
                        tile_m                = tm,
                        tile_n                = tn,
                        simd_k                = sk,
                        per_channel           = per_ch,
                        out_zp                = layer.out_zp,
                        clamp_min             = layer.clamp_min,
                        clamp_max             = layer.clamp_max,
                    )
                    out_mat[mt * tm:(mt + 1) * tm, nt * tn:(nt + 1) * tn] = out_tile

            # Forward-safe in-place row stride compaction `[M, n_padded] -> [M, out_c]` when `n_padded > out_c`.
            if layer.n_padded > layer.out_c:
                m_logical = layer.out_h * layer.out_w
                compacted = np.ascontiguousarray(out_mat[:m_logical, :layer.out_c])
                arena[layer.out_arena_off:layer.out_arena_off + compacted.nbytes] = compacted.tobytes()

        elif op == OpType.MAXPOOL2D:
            kh, kw, sh, sw = _unpack_kernel(layer.kernel_packed)
            pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
            x = np.frombuffer(
                arena,
                dtype=np.int8,
                count=layer.in_h * layer.in_w * layer.in_c,
                offset=layer.in_arena_off,
            ).reshape(layer.in_h, layer.in_w, layer.in_c)

            if pad_t or pad_l or pad_b or pad_r:
                x_pad = np.pad(
                    x,
                    ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                    mode="constant",
                    constant_values=np.int8(layer.in_zp),
                )
            else:
                x_pad = x

            out = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=np.int8)
            for oh in range(layer.out_h):
                hs = oh * sh
                for ow in range(layer.out_w):
                    ws = ow * sw
                    out[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].max(axis=(0, 1))

            if layer.reserved0 != 0 or layer.in_zp != layer.out_zp:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
                if rec.mult != 0:
                    out = requantize_int32(
                        out.astype(np.int32),
                        np.int32(rec.effective_bias),
                        np.int32(rec.mult),
                        np.uint8(rec.rshift),
                        zp_out=layer.out_zp,
                        clamp_min=layer.clamp_min,
                        clamp_max=layer.clamp_max,
                    )
                else:
                    out = np.clip(out.astype(np.int16), layer.clamp_min, layer.clamp_max).astype(np.int8)
            else:
                out = np.clip(out.astype(np.int16), layer.clamp_min, layer.clamp_max).astype(np.int8)
            arena[layer.out_arena_off:layer.out_arena_off + out.nbytes] = out.tobytes()

        elif op in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            if op == OpType.GLOBAL_AVGPOOL2D:
                kh, kw, sh, sw = layer.in_h, layer.in_w, 1, 1
                pad_t, pad_l, pad_b, pad_r = 0, 0, 0, 0
            else:
                kh, kw, sh, sw = _unpack_kernel(layer.kernel_packed)
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)

            x = np.frombuffer(
                arena,
                dtype=np.int8,
                count=layer.in_h * layer.in_w * layer.in_c,
                offset=layer.in_arena_off,
            ).reshape(layer.in_h, layer.in_w, layer.in_c)

            if pad_t or pad_l or pad_b or pad_r:
                x_pad = np.pad(
                    x,
                    ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                    mode="constant",
                    constant_values=np.int8(layer.in_zp),
                )
            else:
                x_pad = x

            sums = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=np.int32)
            for oh in range(layer.out_h):
                hs = oh * sh
                for ow in range(layer.out_w):
                    ws = ow * sw
                    sums[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].astype(np.int32).sum(axis=(0, 1))

            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            out = requantize_int32(
                sums,
                np.int32(rec.effective_bias),
                np.int32(rec.mult),
                np.uint8(rec.rshift),
                zp_out=layer.out_zp,
                clamp_min=layer.clamp_min,
                clamp_max=layer.clamp_max,
            )
            arena[layer.out_arena_off:layer.out_arena_off + out.nbytes] = out.tobytes()

        elif op == OpType.FLATTEN_RESHAPE:
            if LayerFlags.IN_PLACE_ALIAS in flags and layer.in_arena_off == layer.out_arena_off:
                return
            nbytes = layer.out_h * layer.out_w * layer.out_c
            arena[layer.out_arena_off:layer.out_arena_off + nbytes] = (
                arena[layer.in_arena_off:layer.in_arena_off + nbytes]
            )

        elif op == OpType.ELEMWISE_ADD:
            nbytes = layer.out_h * layer.out_w * layer.out_c
            x1 = np.frombuffer(arena, dtype=np.int8, count=nbytes, offset=layer.in_arena_off).astype(np.int64)
            x2 = np.frombuffer(arena, dtype=np.int8, count=nbytes, offset=layer.in2_arena_off).astype(np.int64)
            rec0 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            rec1 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off + 12:layer.epilogue_pkg_off + 24])
            d1 = x1 + np.int64(rec0.effective_bias)
            d2 = x2 + np.int64(rec1.effective_bias)
            r1, r2 = int(rec0.rshift), int(rec1.rshift)
            s1 = (d1 * np.int64(rec0.mult) + (np.int64(1) << (r1 - 1) if r1 > 0 else 0)) >> r1
            s2 = (d2 * np.int64(rec1.mult) + (np.int64(1) << (r2 - 1) if r2 > 0 else 0)) >> r2
            out = np.clip(s1 + s2 + np.int64(layer.out_zp), layer.clamp_min, layer.clamp_max).astype(np.int8)
            arena[layer.out_arena_off:layer.out_arena_off + nbytes] = out.tobytes()

        elif op == OpType.ARGMAX:
            m_rows = layer.in_h * layer.in_w
            x = np.frombuffer(
                arena,
                dtype=np.int8,
                count=m_rows * layer.in_c,
                offset=layer.in_arena_off,
            ).reshape(m_rows, layer.in_c)
            out = x.argmax(axis=1).astype(np.int8)
            arena[layer.out_arena_off:layer.out_arena_off + out.nbytes] = out.tobytes()

        elif op == OpType.NOP:
            return

        else:
            raise ValueError(f"Unsupported LayerDesc op_type={layer.op_type}.")


# Hardware / RTL Test Vector Exporter (Feeds Units U4 & U5) ----------------------------------------

def export_golden_tile_vectors(
    pkg_bytes_or_path: bytes | str,
    input_i8: np.ndarray,
    layer_idx: int = 0,
    m_tile: int = 0,
    n_tile: int = 0,
) -> dict:
    """Export exact bit-true stimulus & golden outputs for a single `[TM, TN]` tile of `layer_idx`."""
    emu = GoldenTileEmulator(pkg_bytes_or_path)
    if not (0 <= layer_idx < len(emu.layers)):
        raise ValueError(f"layer_idx {layer_idx} out of range [0, {len(emu.layers) - 1}].")

    in_flat = np.ascontiguousarray(input_i8, dtype=np.int8).reshape(-1)
    arena = bytearray(emu.header.arena_bytes)
    arena[emu.header.input_offset:emu.header.input_offset + emu.header.input_bytes] = in_flat.tobytes()

    # Run preceding layers so input activations for `layer_idx` are populated in `arena`.
    for idx in range(layer_idx):
        emu._execute_layer(arena, emu.layers[idx])

    layer = emu.layers[layer_idx]
    flags = LayerFlags(layer.flags)
    if LayerFlags.HW_ACCELERATED not in flags:
        raise ValueError(f"Layer {layer_idx} (op={OpType(layer.op_type).name}) is not HW_ACCELERATED.")

    if LayerFlags.IM2COL_NEEDED in flags:
        materialize_hw_input_buffer(arena, layer)
        act_base = layer.in2_arena_off
    else:
        act_base = layer.in_arena_off

    tm, tn, sk = emu.tile_m, emu.tile_n, emu.simd_k
    m_tiles = layer.m_padded // tm
    n_tiles = layer.n_padded // tn
    if not (0 <= m_tile < m_tiles) or not (0 <= n_tile < n_tiles):
        raise ValueError(f"(m_tile={m_tile}, n_tile={n_tile}) out of bounds ({m_tiles}, {n_tiles}).")

    k_padded = layer.k_padded
    per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)

    act_mat = np.frombuffer(
        arena,
        dtype=np.int8,
        count=layer.m_padded * k_padded,
        offset=act_base,
    ).reshape(layer.m_padded, k_padded).copy()

    act_tile_i8 = np.ascontiguousarray(act_mat[m_tile * tm:(m_tile + 1) * tm, :])

    w_layer = np.frombuffer(
        emu.weights_mv,
        dtype=np.int8,
        count=layer.n_padded * k_padded,
        offset=layer.weight_pkg_off,
    ).reshape(n_tiles, k_padded // sk, tn, sk)
    weight_tile_packed_i8 = np.ascontiguousarray(w_layer[n_tile].copy())

    epi_off = layer.epilogue_pkg_off + (n_tile * tn * 12 if per_ch else 0)
    epi_bytes = bytes(emu.epilogue_mv[epi_off:epi_off + (tn * 12 if per_ch else 12)])
    if not per_ch:
        epi_bytes = epi_bytes * tn

    acc_i32, out_tile_i8 = emulate_single_tile(
        act_rows_i8           = act_tile_i8,
        weight_tile_packed_i8 = weight_tile_packed_i8,
        epilogue_bytes        = epi_bytes,
        tile_m                = tm,
        tile_n                = tn,
        simd_k                = sk,
        per_channel           = per_ch,
        out_zp                = layer.out_zp,
        clamp_min             = layer.clamp_min,
        clamp_max             = layer.clamp_max,
    )

    # Also run full layer to provide full-layer pre/post arena snapshots for Unit U5 DMA tests.
    arena_before_layer = bytes(arena)
    emu._execute_layer(arena, layer)
    arena_after_layer = bytes(arena)

    return {
        "layer_idx":             layer_idx,
        "layer_desc":            layer,
        "m_tile":                m_tile,
        "n_tile":                n_tile,
        "tile_m":                tm,
        "tile_n":                tn,
        "tile_k":                emu.tile_k,
        "simd_k":                sk,
        "k_padded":              k_padded,
        "in_row_stride":         k_padded,
        "out_row_stride":        layer.n_padded,
        "per_channel":           per_ch,
        "out_zp":                int(layer.out_zp),
        "clamp_min":             int(layer.clamp_min),
        "clamp_max":             int(layer.clamp_max),
        "act_base_off":          int(act_base + m_tile * tm * k_padded),
        "weight_base_off":       int(emu.header.weights_offset + layer.weight_pkg_off + n_tile * k_padded * tn),
        "epilogue_base_off":     int(emu.header.epilogue_offset + epi_off),
        "out_base_off":          int(layer.out_arena_off + m_tile * tm * layer.n_padded + n_tile * tn),
        "act_tile_i8":           act_tile_i8,
        "weight_tile_packed_i8": weight_tile_packed_i8,
        "epilogue_bytes":        epi_bytes,
        "acc_i32":               acc_i32,
        "out_tile_i8":           out_tile_i8,
        "arena_before_layer":    arena_before_layer,
        "arena_after_layer":     arena_after_layer,
    }
