#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U6 verification suite: Bare-Metal C99 Runtime, Loaders, CPU Fallbacks & RV32 Cross-Build."""

import ctypes
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from litexnn.common import (
    LITEXNN_ABI_VERSION,
    LITEXNN_ALIGN_BYTES,
    LITEXNN_PKG_MAGIC,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    align_up,
    compute_crc32,
    quantize_multiplier,
)
from litexnn.compiler.emulator import GoldenTileEmulator
from litexnn.compiler.lowering import pack_weights_nhwc_to_tiles
from litexnn.software import (
    get_host_sources,
    get_include_dir,
    get_litex_sources,
    get_src_dir,
)

# C Struct Mirrors & Error Constants ---------------------------------------------------------------

LITEXNN_OK                     = 0
LITEXNN_ERR_NULL_PTR           = -1
LITEXNN_ERR_ALIGNMENT          = -2
LITEXNN_ERR_BAD_MAGIC          = -3
LITEXNN_ERR_BAD_ABI            = -4
LITEXNN_ERR_PKG_TRUNCATED      = -5
LITEXNN_ERR_CRC_MISMATCH       = -6
LITEXNN_ERR_ARENA_TOO_SMALL    = -7
LITEXNN_ERR_HW_CAPS_MISMATCH   = -8
LITEXNN_ERR_UNSUPPORTED_OP     = -9
LITEXNN_ERR_UNSUPPORTED_DTYPE  = -10

LITEXNN_SERIAL_SYNC            = 0x4C58534C
LITEXNN_SERIAL_CMD_LOAD_PKG    = 0x02
LITEXNN_SERIAL_ACK             = 0x06
LITEXNN_SERIAL_NAK             = 0x15


class CHwCaps(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint8),
        ("simd_k",      ctypes.c_uint8),
        ("lanes_n",     ctypes.c_uint8),
        ("dma_bytes",   ctypes.c_uint8),
        ("tile_m",      ctypes.c_uint8),
        ("tile_n",      ctypes.c_uint8),
        ("tile_k",      ctypes.c_uint8),
        ("num_engines", ctypes.c_uint8),
        ("dtype_mask",  ctypes.c_uint32),
    ]


class CRunStats(ctypes.Structure):
    _fields_ = [
        ("hw_cycles",       ctypes.c_uint64),
        ("hw_stall_cycles", ctypes.c_uint64),
        ("tile_dispatches", ctypes.c_uint32),
        ("cache_sync_count", ctypes.c_uint32),
        ("hw_layers",       ctypes.c_uint32),
        ("cpu_layers",      ctypes.c_uint32),
    ]


class CHalPerf(ctypes.Structure):
    _fields_ = [
        ("hw_cycles",       ctypes.c_uint64),
        ("hw_stall_cycles", ctypes.c_uint64),
        ("tile_dispatches", ctypes.c_uint32),
        ("cache_flushes",   ctypes.c_uint32),
    ]


class CContext(ctypes.Structure):
    _fields_ = [
        ("hdr",             ctypes.c_void_p),
        ("layers",          ctypes.c_void_p),
        ("weights_blob",    ctypes.c_void_p),
        ("epilogue_blob",   ctypes.c_void_p),
        ("arena",           ctypes.c_void_p),
        ("arena_capacity",  ctypes.c_uint32),
        ("pkg_total_bytes", ctypes.c_uint32),
        ("max_k_chunk",     ctypes.c_uint32),
        ("hw_caps",         CHwCaps),
        ("last_stats",      CRunStats),
    ]


# 64-Byte Aligned Buffer Helper --------------------------------------------------------------------

class AlignedBuffer:
    """Allocate a guaranteed 64B-aligned ctypes buffer backed by Python memory."""

    def __init__(self, size_bytes: int, initial_bytes: bytes | None = None):
        alloc_len = max(size_bytes, 64) + LITEXNN_ALIGN_BYTES
        self._raw = (ctypes.c_uint8 * alloc_len)()
        base_addr = ctypes.addressof(self._raw)
        rem = base_addr % LITEXNN_ALIGN_BYTES
        self.pad = 0 if rem == 0 else (LITEXNN_ALIGN_BYTES - rem)
        self.addr = base_addr + self.pad
        self.size = size_bytes
        if initial_bytes is not None:
            assert len(initial_bytes) <= size_bytes
            ctypes.memmove(self.addr, initial_bytes, len(initial_bytes))

    def read_bytes(self, nbytes: int | None = None, offset: int = 0) -> bytes:
        length = self.size if nbytes is None else nbytes
        return ctypes.string_at(self.addr + offset, length)


# Synthetic Package Builder Helper -----------------------------------------------------------------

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
    weights_off = align_up(layers_end, LITEXNN_ALIGN_BYTES)
    pad_l = b"\x00" * (weights_off - layers_end)

    w_padded_len = align_up(len(weights_blob), LITEXNN_ALIGN_BYTES)
    w_pad = b"\x00" * (w_padded_len - len(weights_blob))
    epi_off = weights_off + w_padded_len

    epi_padded_len = align_up(len(epilogue_blob), LITEXNN_ALIGN_BYTES)
    epi_pad = b"\x00" * (epi_padded_len - len(epilogue_blob))

    payload = layers_bytes + pad_l + weights_blob + w_pad + epilogue_blob + epi_pad
    crc = compute_crc32(payload)
    hdr = PackageHeader(
        magic           = LITEXNN_PKG_MAGIC,
        abi_version     = LITEXNN_ABI_VERSION,
        flags           = 0,
        num_layers      = len(layers),
        arena_bytes     = align_up(arena_bytes, LITEXNN_ALIGN_BYTES),
        input_offset    = input_offset,
        input_bytes     = input_bytes,
        output_offset   = output_offset,
        output_bytes    = output_bytes,
        tile_m          = hw_cfg.tile_m,
        tile_n          = hw_cfg.tile_n,
        tile_k          = hw_cfg.tile_k,
        reserved_u8     = hw_cfg.simd_k,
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


def _build_hw_layer_blobs(
    rng: np.random.Generator,
    out_c: int,
    k_logical: int,
    in_zp: int,
    hw_cfg: HardwareConfig,
    scale_ratio_range: tuple[float, float] = (0.002, 0.04),
) -> tuple[bytes, bytes, int, int]:
    w_i8 = rng.integers(-60, 61, size=(out_c, k_logical), dtype=np.int8)
    b_i32 = rng.integers(-400, 401, size=(out_c,), dtype=np.int32)
    w_packed, n_padded, k_padded = pack_weights_nhwc_to_tiles(
        w_i8, hw_cfg.tile_n, hw_cfg.tile_k, hw_cfg.simd_k
    )
    w_bytes = w_packed.tobytes()
    w_bytes += b"\x00" * (align_up(len(w_bytes), LITEXNN_ALIGN_BYTES) - len(w_bytes))

    eff_b = np.zeros((n_padded,), dtype=np.int32)
    mult = np.zeros((n_padded,), dtype=np.int32)
    rsh = np.zeros((n_padded,), dtype=np.uint8)

    w_sum_k = w_i8.astype(np.int32).sum(axis=1)
    eff_b[:out_c] = b_i32 - int(in_zp) * w_sum_k
    ratios = rng.uniform(scale_ratio_range[0], scale_ratio_range[1], size=(out_c,))
    m_arr, r_arr = quantize_multiplier(ratios)
    mult[:out_c] = m_arr
    rsh[:out_c] = r_arr

    epi_bytes = b"".join(
        ChannelEpilogue(int(eff_b[i]), int(mult[i]), int(rsh[i])).pack()
        for i in range(n_padded)
    )
    epi_bytes += b"\x00" * (align_up(len(epi_bytes), LITEXNN_ALIGN_BYTES) - len(epi_bytes))
    return w_bytes, epi_bytes, n_padded, k_padded


# Main Unit Test Suite -----------------------------------------------------------------------------

class TestRuntimeU6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs("/tmp/opencode/litexnn", exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir="/tmp/opencode/litexnn")
        cls.so_path = os.path.join(cls._tmpdir.name, "liblitexnn_host.so")

        cmd = [
            "/usr/bin/gcc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{get_include_dir()}",
            *get_host_sources(),
            "-o",
            cls.so_path,
        ]
        subprocess.run(cmd, check=True)

        cls.lib = ctypes.CDLL(cls.so_path)
        cls._bind_ctypes(cls.lib)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    @staticmethod
    def _bind_ctypes(lib: ctypes.CDLL) -> None:
        lib.litexnn_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.litexnn_crc32.restype = ctypes.c_uint32

        lib.litexnn_init.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.litexnn_init.restype = ctypes.c_int

        lib.litexnn_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
        lib.litexnn_set_max_k_chunk.restype = None

        lib.litexnn_run.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.litexnn_run.restype = ctypes.c_int

        lib.litexnn_get_last_stats.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.POINTER(CRunStats),
        ]
        lib.litexnn_get_last_stats.restype = None

        lib.litexnn_hal_sw_set_caps.argtypes = [ctypes.POINTER(CHwCaps)]
        lib.litexnn_hal_sw_set_caps.restype = None

        lib.litexnn_hal_sw_reset_default_caps.argtypes = []
        lib.litexnn_hal_sw_reset_default_caps.restype = None

        lib.litexnn_hal_get_perf.argtypes = [ctypes.POINTER(CHalPerf)]
        lib.litexnn_hal_get_perf.restype = None

        lib.litexnn_hal_reset_perf.argtypes = []
        lib.litexnn_hal_reset_perf.restype = None

        lib.litexnn_load_from_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.litexnn_load_from_memory.restype = ctypes.c_int

    def setUp(self):
        self.lib.litexnn_hal_sw_reset_default_caps()
        self.lib.litexnn_hal_reset_perf()

    def test_00_python_helper_paths_and_zero_malloc(self):
        self.assertTrue(os.path.isdir(get_include_dir()))
        self.assertTrue(os.path.isdir(get_src_dir()))
        for path in get_host_sources() + get_litex_sources():
            self.assertTrue(os.path.isfile(path), f"Missing C source: {path}")

        # Enforce zero dynamic heap allocation symbols in compiled C runtime.
        nm_out = subprocess.check_output(["nm", "-u", self.so_path], text=True)
        for forbidden in ("malloc", "calloc", "realloc", "free"):
            self.assertNotIn(f" {forbidden}", nm_out)

    def test_01_crc32_parity_and_validation_guards(self):
        rng = np.random.default_rng(2026)
        for length in (0, 1, 7, 63, 64, 1023, 32768):
            data = rng.integers(0, 256, size=(length,), dtype=np.uint8).tobytes()
            buf = ctypes.create_string_buffer(data, len(data)) if length > 0 else None
            ptr = ctypes.cast(buf, ctypes.c_void_p) if buf is not None else ctypes.c_void_p(0)
            c_crc = self.lib.litexnn_crc32(ptr, length)
            py_crc = compute_crc32(data)
            self.assertEqual(c_crc, py_crc, f"CRC32 mismatch at length={length}")

        # Build minimal 1-layer NOP package to test header/CRC/alignment/HW_CAPS error paths.
        nop_layer = LayerDesc(
            op_type=int(OpType.NOP),
            flags=int(LayerFlags.NONE),
            in_h=1, in_w=1, in_c=16,
            out_h=1, out_w=1, out_c=16,
            in_arena_off=0, out_arena_off=0,
        )
        valid_pkg = _assemble_pkg(
            layers=[nop_layer],
            weights_blob=b"",
            epilogue_blob=b"",
            arena_bytes=256,
            input_offset=0,
            input_bytes=16,
            output_offset=0,
            output_bytes=16,
        )

        pkg_buf = AlignedBuffer(len(valid_pkg) + 64, valid_pkg)
        arena_buf = AlignedBuffer(256)
        ctx = CContext()

        # 1. Valid init succeeds.
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 256),
            LITEXNN_OK,
        )

        # 2. Unaligned package or arena pointer rejected.
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr + 4, len(valid_pkg), arena_buf.addr, 256),
            LITEXNN_ERR_ALIGNMENT,
        )
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr + 8, 256),
            LITEXNN_ERR_ALIGNMENT,
        )

        # 3. Truncated max_bytes rejected.
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg) - 64, arena_buf.addr, 256),
            LITEXNN_ERR_PKG_TRUNCATED,
        )

        # 4. Arena capacity too small rejected.
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 128),
            LITEXNN_ERR_ARENA_TOO_SMALL,
        )

        # 5. Corrupt magic rejected.
        bad_magic = bytearray(valid_pkg)
        bad_magic[0] ^= 0xFF
        bm_buf = AlignedBuffer(len(bad_magic), bytes(bad_magic))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), bm_buf.addr, len(bad_magic), arena_buf.addr, 256),
            LITEXNN_ERR_BAD_MAGIC,
        )

        # 6. Corrupt ABI version rejected.
        bad_abi = bytearray(valid_pkg)
        bad_abi[4] = 99
        ba_buf = AlignedBuffer(len(bad_abi), bytes(bad_abi))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), ba_buf.addr, len(bad_abi), arena_buf.addr, 256),
            LITEXNN_ERR_BAD_ABI,
        )

        # 7. Single-bit payload flip rejected by CRC32.
        bad_crc = bytearray(valid_pkg)
        bad_crc[80] ^= 0x01
        bc_buf = AlignedBuffer(len(bad_crc), bytes(bad_crc))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), bc_buf.addr, len(bad_crc), arena_buf.addr, 256),
            LITEXNN_ERR_CRC_MISMATCH,
        )

        # 8. HW_CAPS mismatch (tile dimension or dtype_mask) rejected.
        bad_caps = CHwCaps(
            abi_version = LITEXNN_ABI_VERSION,
            simd_k      = 8,
            lanes_n     = 8,
            dma_bytes   = 16,
            tile_m      = 32,  # Mismatches package tile_m=16
            tile_n      = 16,
            tile_k      = 16,
            num_engines = 1,
            dtype_mask  = (1 << int(DType.INT8)),
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(bad_caps))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 256),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
        )

        bad_dtype_caps = CHwCaps(
            abi_version = LITEXNN_ABI_VERSION,
            simd_k      = 8,
            lanes_n     = 8,
            dma_bytes   = 16,
            tile_m      = 16,
            tile_n      = 16,
            tile_k      = 16,
            num_engines = 1,
            dtype_mask  = (1 << int(DType.FP16)),  # Missing INT8
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(bad_dtype_caps))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 256),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
        )

    def test_02_memory_and_framed_serial_lxsl_loaders(self):
        rng = np.random.default_rng(77)
        hw_cfg = HardwareConfig()
        w_b, epi_b, n_pad, k_pad = _build_hw_layer_blobs(rng, 10, 32, 0, hw_cfg)
        gemm_layer = LayerDesc(
            op_type          = int(OpType.GEMM),
            act_type         = int(ActType.NONE),
            flags            = int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
            in_h=1, in_w=1, in_c=32,
            out_h=1, out_w=1, out_c=10,
            m_padded=16, n_padded=n_pad, k_padded=k_pad,
            in_arena_off=0, in2_arena_off=512, out_arena_off=256,
            weight_pkg_off=0, epilogue_pkg_off=0,
        )
        pkg_bytes = _assemble_pkg(
            layers=[gemm_layer],
            weights_blob=w_b,
            epilogue_blob=epi_b,
            arena_bytes=2048,
            input_offset=0,
            input_bytes=32,
            output_offset=256,
            output_bytes=10,
        )

        # Test A: `litexnn_load_from_memory` from an unaligned source address into 64B-aligned DDR.
        unaligned_src = AlignedBuffer(len(pkg_bytes) + 64)
        ctypes.memmove(unaligned_src.addr + 13, pkg_bytes, len(pkg_bytes))
        dst_ddr = AlignedBuffer(len(pkg_bytes) + 64)
        loaded = ctypes.c_size_t(0)
        rc = self.lib.litexnn_load_from_memory(
            unaligned_src.addr + 13,
            len(pkg_bytes),
            dst_ddr.addr,
            dst_ddr.size,
            ctypes.byref(loaded),
        )
        self.assertEqual(rc, LITEXNN_OK)
        self.assertEqual(loaded.value, len(pkg_bytes))
        self.assertEqual(dst_ddr.read_bytes(len(pkg_bytes)), pkg_bytes)

        # Test B: Framed "LXSL" Serial Loader with line noise + corrupted chunk -> NAK -> retry -> ACK!
        def make_frame(cmd: int, seq: int, chunk: bytes, total: int, corrupt_byte: bool = False) -> bytes:
            crc = compute_crc32(chunk)
            payload = bytearray(chunk)
            if corrupt_byte and len(payload) > 0:
                payload[len(payload) // 2] ^= 0x5A
            header = struct.pack("<IBHII", LITEXNN_SERIAL_SYNC, cmd, seq, len(chunk), total)
            return header + bytes(payload) + struct.pack("<I", crc)

        chunk_size = 256
        chunks = [pkg_bytes[i:i + chunk_size] for i in range(0, len(pkg_bytes), chunk_size)]
        self.assertGreaterEqual(len(chunks), 3)

        tx_stream = bytearray()
        tx_stream.extend(b"\x00\xFFnoise!")  # Pre-frame UART garbage before "LXSL"
        tx_stream.extend(make_frame(LITEXNN_SERIAL_CMD_LOAD_PKG, 0, chunks[0], len(pkg_bytes), corrupt_byte=False))
        # Inject bit-flip on seq=1 first attempt -> must trigger NAK, followed by clean retransmission!
        tx_stream.extend(make_frame(LITEXNN_SERIAL_CMD_LOAD_PKG, 1, chunks[1], len(pkg_bytes), corrupt_byte=True))
        tx_stream.extend(make_frame(LITEXNN_SERIAL_CMD_LOAD_PKG, 1, chunks[1], len(pkg_bytes), corrupt_byte=False))
        for seq_idx in range(2, len(chunks)):
            tx_stream.extend(
                make_frame(LITEXNN_SERIAL_CMD_LOAD_PKG, seq_idx, chunks[seq_idx], len(pkg_bytes), corrupt_byte=False)
            )

        GETC_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32)
        PUTC_FN = ctypes.CFUNCTYPE(None, ctypes.c_uint8)

        cursor = [0]
        responses: list[int] = []

        @GETC_FN
        def mock_getc(ch_ptr, _timeout):
            if cursor[0] >= len(tx_stream):
                return -15
            ch_ptr[0] = tx_stream[cursor[0]]
            cursor[0] += 1
            return 0

        @PUTC_FN
        def mock_putc(byte_val):
            responses.append(int(byte_val))

        self.lib.litexnn_serial_load_buffer.argtypes = [
            GETC_FN,
            PUTC_FN,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.litexnn_serial_load_buffer.restype = ctypes.c_int

        rx_buf = AlignedBuffer(len(pkg_bytes) + 128)
        rx_cmd = ctypes.c_uint8(0)
        rx_len = ctypes.c_size_t(0)
        rc = self.lib.litexnn_serial_load_buffer(
            mock_getc,
            mock_putc,
            1000,
            4,
            rx_buf.addr,
            rx_buf.size,
            ctypes.byref(rx_cmd),
            ctypes.byref(rx_len),
        )
        self.assertEqual(rc, LITEXNN_OK)
        self.assertEqual(rx_cmd.value, LITEXNN_SERIAL_CMD_LOAD_PKG)
        self.assertEqual(rx_len.value, len(pkg_bytes))
        self.assertEqual(rx_buf.read_bytes(len(pkg_bytes)), pkg_bytes)

        # Expected protocol handshake: ACK(seq=0), NAK(corrupt seq=1), ACK(retry seq=1), ACK(seq=2..N-1).
        expected_handshake = (
            [LITEXNN_SERIAL_ACK, LITEXNN_SERIAL_NAK, LITEXNN_SERIAL_ACK] +
            [LITEXNN_SERIAL_ACK] * (len(chunks) - 2)
        )
        self.assertEqual(responses, expected_handshake)

    def test_03_synthetic_cnn_mlp_fallbacks_multik_and_cache_coherency(self):
        """Verify 0-ULP bit-exact parity against GoldenTileEmulator across symmetric & asymmetric CNNs."""
        hw_cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8)

        for sym_mode, (in_zp, mid_zp, out_zp) in enumerate([(0, 0, 0), (-128, -40, 12)]):
            rng = np.random.default_rng(500 + sym_mode)

            # Topology:
            # L0: CONV2D 12x12x1 -> 12x12x8 (3x3, s=1, pad=1, RELU, out_c=8 < TN=16)
            # L1: MAXPOOL2D 12x12x8 -> 6x6x8 (2x2, s=2)
            # L2: CONV2D 6x6x8 -> 4x4x18 (3x3, s=1, pad=0, RELU, K=72 -> K_pad=80, out_c=18 -> N_pad=32)
            # L3: FLATTEN_RESHAPE 4x4x18 -> 1x1x288 (zero-copy IN_PLACE_ALIAS)
            # L4: GEMM 1x288 -> 1x32 (RELU, multi-chunk K tested!)
            # L5: GEMM 1x32 -> 1x10 (logits, out_c=10 < TN=16)
            w0, epi0, n0_pad, k0_pad = _build_hw_layer_blobs(rng, 8, 9, in_zp, hw_cfg)
            w2, epi2, n2_pad, k2_pad = _build_hw_layer_blobs(rng, 18, 72, mid_zp, hw_cfg)
            w4, epi4, n4_pad, k4_pad = _build_hw_layer_blobs(rng, 32, 288, mid_zp, hw_cfg)
            w5, epi5, n5_pad, k5_pad = _build_hw_layer_blobs(rng, 10, 32, mid_zp, hw_cfg)

            weights_blob = w0 + w2 + w4 + w5
            w2_off = len(w0)
            w4_off = w2_off + len(w2)
            w5_off = w4_off + len(w4)

            # Include optional MaxPool ZP-rescale epilogue record if in_zp != mid_zp
            mp_epi = b""
            mp_epi_off = 0
            epi_cursor = len(epi0) + len(epi2) + len(epi4) + len(epi5)
            epilogue_blob = epi0 + epi2 + epi4 + epi5
            epi2_off = len(epi0)
            epi4_off = epi2_off + len(epi2)
            epi5_off = epi4_off + len(epi4)

            if mid_zp != in_zp:
                m_mp, r_mp = quantize_multiplier(1.0)
                rec_mp = ChannelEpilogue(int(-in_zp), int(m_mp), int(r_mp)).pack()
                mp_epi = rec_mp + b"\x00" * (64 - len(rec_mp))
                mp_epi_off = epi_cursor
                epilogue_blob += mp_epi

            # Arena layout (generous non-overlapping 64B-aligned regions + scratch at 32768):
            off_in   = 0
            off_l0   = 1024    # 144 * 16 = 2304B
            off_l1   = 4096    # 6 * 6 * 8 = 288B
            off_l2   = 8192    # 16 * 32 = 512B (aliased by L3 Flatten!)
            off_l4   = 12288   # 16 * 32 = 512B
            off_out  = 16384   # 16 * 16 = 256B
            off_scr  = 32768   # >= 144 * 16 = 2304B & 16 * 304 = 4864B
            arena_sz = 65536

            relu_min_in  = max(-128, in_zp)
            relu_min_mid = max(-128, mid_zp)

            layers = [
                LayerDesc(
                    op_type=int(OpType.CONV2D), act_type=int(ActType.RELU),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=12, in_w=12, in_c=1,
                    out_h=12, out_w=12, out_c=8,
                    m_padded=144, n_padded=n0_pad, k_padded=k0_pad,
                    kernel_packed=LayerDesc.pack_kernel(3, 3, 1, 1),
                    pads_packed=LayerDesc.pack_pads(1, 1, 1, 1),
                    in_arena_off=off_in, in2_arena_off=off_scr, out_arena_off=off_l0,
                    weight_pkg_off=0, epilogue_pkg_off=0,
                    clamp_min=relu_min_in, clamp_max=127, in_zp=in_zp, out_zp=in_zp,
                ),
                LayerDesc(
                    op_type=int(OpType.MAXPOOL2D), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.NONE),
                    in_h=12, in_w=12, in_c=8,
                    out_h=6, out_w=6, out_c=8,
                    m_padded=36, n_padded=8, k_padded=8,
                    kernel_packed=LayerDesc.pack_kernel(2, 2, 2, 2),
                    pads_packed=0,
                    in_arena_off=off_l0, out_arena_off=off_l1,
                    epilogue_pkg_off=mp_epi_off,
                    clamp_min=-128, clamp_max=127, in_zp=in_zp, out_zp=mid_zp,
                ),
                LayerDesc(
                    op_type=int(OpType.CONV2D), act_type=int(ActType.RELU),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=6, in_w=6, in_c=8,
                    out_h=4, out_w=4, out_c=18,
                    m_padded=16, n_padded=n2_pad, k_padded=k2_pad,
                    kernel_packed=LayerDesc.pack_kernel(3, 3, 1, 1),
                    pads_packed=0,
                    in_arena_off=off_l1, in2_arena_off=off_scr, out_arena_off=off_l2,
                    weight_pkg_off=w2_off, epilogue_pkg_off=epi2_off,
                    clamp_min=relu_min_mid, clamp_max=127, in_zp=mid_zp, out_zp=mid_zp,
                ),
                LayerDesc(
                    op_type=int(OpType.FLATTEN_RESHAPE), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.IN_PLACE_ALIAS),
                    in_h=4, in_w=4, in_c=18,
                    out_h=1, out_w=1, out_c=288,
                    m_padded=1, n_padded=288, k_padded=288,
                    in_arena_off=off_l2, out_arena_off=off_l2,
                    in_zp=mid_zp, out_zp=mid_zp,
                ),
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.RELU),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=1, in_w=1, in_c=288,
                    out_h=1, out_w=1, out_c=32,
                    m_padded=16, n_padded=n4_pad, k_padded=k4_pad,
                    in_arena_off=off_l2, in2_arena_off=off_scr, out_arena_off=off_l4,
                    weight_pkg_off=w4_off, epilogue_pkg_off=epi4_off,
                    clamp_min=relu_min_mid, clamp_max=127, in_zp=mid_zp, out_zp=mid_zp,
                ),
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=1, in_w=1, in_c=32,
                    out_h=1, out_w=1, out_c=10,
                    m_padded=16, n_padded=n5_pad, k_padded=k5_pad,
                    in_arena_off=off_l4, in2_arena_off=off_scr, out_arena_off=off_out,
                    weight_pkg_off=w5_off, epilogue_pkg_off=epi5_off,
                    clamp_min=-128, clamp_max=127, in_zp=mid_zp, out_zp=out_zp,
                ),
            ]

            pkg = _assemble_pkg(
                layers=layers,
                weights_blob=weights_blob,
                epilogue_blob=epilogue_blob,
                arena_bytes=arena_sz,
                input_offset=off_in,
                input_bytes=144,
                output_offset=off_out,
                output_bytes=10,
                input_zp=in_zp,
                output_zp=out_zp,
                hw_cfg=hw_cfg,
            )

            emu = GoldenTileEmulator(pkg)
            pkg_buf = AlignedBuffer(len(pkg), pkg)
            arena_buf = AlignedBuffer(arena_sz)
            ctx = CContext()

            # Test both single-engine default AND 2-engine cluster + multi-chunk K (max_k_chunk=32)!
            for num_eng, max_k in [(1, 65536), (1, 32), (2, 16)]:
                caps = CHwCaps(
                    abi_version=LITEXNN_ABI_VERSION,
                    simd_k=8, lanes_n=8, dma_bytes=16,
                    tile_m=16, tile_n=16, tile_k=16,
                    num_engines=num_eng,
                    dtype_mask=(1 << int(DType.INT8)),
                )
                self.lib.litexnn_hal_sw_set_caps(ctypes.byref(caps))
                self.assertEqual(
                    self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_buf.addr, arena_sz),
                    LITEXNN_OK,
                )
                self.lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), max_k)

                for sample_idx in range(5):
                    x_i8 = rng.integers(-128, 128, size=(12, 12, 1), dtype=np.int8)
                    golden_out = emu.run(x_i8).reshape(-1)

                    in_c_buf = ctypes.create_string_buffer(x_i8.tobytes(), x_i8.nbytes)
                    out_c_buf = (ctypes.c_int8 * 10)()
                    rc = self.lib.litexnn_run(ctypes.byref(ctx), in_c_buf, out_c_buf)
                    self.assertEqual(rc, LITEXNN_OK)

                    got_out = np.frombuffer(out_c_buf, dtype=np.int8).copy()
                    np.testing.assert_array_equal(
                        got_out,
                        golden_out,
                        err_msg=f"Mismatch in sym_mode={sym_mode}, num_eng={num_eng}, max_k={max_k}, sample={sample_idx}",
                    )

        # Also test AVGPOOL2D, GLOBAL_AVGPOOL2D, ELEMWISE_ADD, and ARGMAX against GoldenTileEmulator!
        self._verify_avgpool_add_argmax()
        # Verify strict boundary-only cache sync count on back-to-back HW layers!
        self._verify_zero_interlayer_cache_flushes()

    def _verify_avgpool_add_argmax(self) -> None:
        self.lib.litexnn_hal_sw_reset_default_caps()
        rng = np.random.default_rng(999)

        # Epilogue blobs:
        # [0]: AVGPOOL2D 2x2 (denom=4, in_zp=-20, out_zp=10, scale_ratio=0.85)
        m_avg, r_avg = quantize_multiplier(0.85 / 4.0)
        epi_avg = ChannelEpilogue(int(-4 * (-20)), int(m_avg), int(r_avg)).pack()
        epi_avg += b"\x00" * (64 - len(epi_avg))

        # [64]: ELEMWISE_ADD (s1/sy=0.75, s2/sy=1.1, in1_zp=10, in2_zp=10, out_zp=-5)
        m_add, r_add = quantize_multiplier(np.array([0.75, 1.1]))
        epi_add = (
            ChannelEpilogue(-10, int(m_add[0]), int(r_add[0])).pack() +
            ChannelEpilogue(-10, int(m_add[1]), int(r_add[1])).pack()
        )
        epi_add += b"\x00" * (64 - len(epi_add))

        # [128]: GLOBAL_AVGPOOL2D 4x4 (denom=16, in_zp=-5, out_zp=0, scale_ratio=1.2)
        m_gap, r_gap = quantize_multiplier(1.2 / 16.0)
        epi_gap = ChannelEpilogue(int(-16 * (-5)), int(m_gap), int(r_gap)).pack()
        epi_gap += b"\x00" * (64 - len(epi_gap))

        layers = [
            # L0: AVGPOOL2D 8x8x10 -> 4x4x10
            LayerDesc(
                op_type=int(OpType.AVGPOOL2D), flags=0,
                in_h=8, in_w=8, in_c=10, out_h=4, out_w=4, out_c=10,
                kernel_packed=LayerDesc.pack_kernel(2, 2, 2, 2), pads_packed=0,
                in_arena_off=0, out_arena_off=1024, epilogue_pkg_off=0,
                clamp_min=-128, clamp_max=127, in_zp=-20, out_zp=10,
            ),
            # L1: MAXPOOL2D 8x8x10 -> 4x4x10 (same zp=10 after dummy self-add test branch)
            LayerDesc(
                op_type=int(OpType.MAXPOOL2D), flags=0,
                in_h=8, in_w=8, in_c=10, out_h=4, out_w=4, out_c=10,
                kernel_packed=LayerDesc.pack_kernel(2, 2, 2, 2), pads_packed=0,
                in_arena_off=0, out_arena_off=2048, epilogue_pkg_off=0,
                clamp_min=-128, clamp_max=127, in_zp=10, out_zp=10,
            ),
            # L2: ELEMWISE_ADD (L0 + L1) -> 4x4x10
            LayerDesc(
                op_type=int(OpType.ELEMWISE_ADD), flags=0,
                in_h=4, in_w=4, in_c=10, out_h=4, out_w=4, out_c=10,
                in_arena_off=1024, in2_arena_off=2048, out_arena_off=3072, epilogue_pkg_off=64,
                clamp_min=-100, clamp_max=100, in_zp=10, out_zp=-5,
            ),
            # L3: GLOBAL_AVGPOOL2D 4x4x10 -> 1x1x10
            LayerDesc(
                op_type=int(OpType.GLOBAL_AVGPOOL2D), flags=0,
                in_h=4, in_w=4, in_c=10, out_h=1, out_w=1, out_c=10,
                kernel_packed=0, pads_packed=0,
                in_arena_off=3072, out_arena_off=4096, epilogue_pkg_off=128,
                clamp_min=-128, clamp_max=127, in_zp=-5, out_zp=0,
            ),
            # L4: ARGMAX 1x1x10 -> 1x1x1
            LayerDesc(
                op_type=int(OpType.ARGMAX), flags=0,
                in_h=1, in_w=1, in_c=10, out_h=1, out_w=1, out_c=1,
                in_arena_off=4096, out_arena_off=5120,
            ),
        ]

        pkg = _assemble_pkg(
            layers=layers,
            weights_blob=b"",
            epilogue_blob=epi_avg + epi_add + epi_gap,
            arena_bytes=8192,
            input_offset=0,
            input_bytes=640,
            output_offset=5120,
            output_bytes=1,
            input_zp=-20,
            output_zp=0,
        )
        emu = GoldenTileEmulator(pkg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        arena_buf = AlignedBuffer(8192)
        ctx = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_buf.addr, 8192),
            LITEXNN_OK,
        )

        for _ in range(10):
            x_i8 = rng.integers(-128, 128, size=(8, 8, 10), dtype=np.int8)
            golden_out, golden_arena = emu.run(x_i8, return_arena=True)
            in_buf = ctypes.create_string_buffer(x_i8.tobytes(), x_i8.nbytes)
            out_buf = (ctypes.c_int8 * 1)()
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx), in_buf, out_buf), LITEXNN_OK)
            self.assertEqual(int(out_buf[0]), int(golden_out.reshape(-1)[0]))
            # Also compare intermediate GAP vector [1, 1, 10] at offset 4096 for 0-ULP match!
            self.assertEqual(arena_buf.read_bytes(10, 4096), bytes(golden_arena[4096:4106]))

    def _verify_zero_interlayer_cache_flushes(self) -> None:
        self.lib.litexnn_hal_sw_reset_default_caps()
        rng = np.random.default_rng(314)
        hw_cfg = HardwareConfig()

        # Two back-to-back pure HW GEMM layers where M=16, K=32, N0=32, N1=16 (no im2col, no compaction!).
        w0, e0, _, _ = _build_hw_layer_blobs(rng, 32, 32, 0, hw_cfg)
        w1, e1, _, _ = _build_hw_layer_blobs(rng, 16, 32, 0, hw_cfg)
        layers = [
            LayerDesc(
                op_type=int(OpType.GEMM), act_type=int(ActType.RELU),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
                in_h=16, in_w=1, in_c=32, out_h=16, out_w=1, out_c=32,
                m_padded=16, n_padded=32, k_padded=32,
                in_arena_off=0, out_arena_off=1024,
                weight_pkg_off=0, epilogue_pkg_off=0,
                clamp_min=0, clamp_max=127,
            ),
            LayerDesc(
                op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
                in_h=16, in_w=1, in_c=32, out_h=16, out_w=1, out_c=16,
                m_padded=16, n_padded=16, k_padded=32,
                in_arena_off=1024, out_arena_off=2048,
                weight_pkg_off=len(w0), epilogue_pkg_off=len(e0),
                clamp_min=-128, clamp_max=127,
            ),
        ]
        pkg = _assemble_pkg(
            layers=layers,
            weights_blob=w0 + w1,
            epilogue_blob=e0 + e1,
            arena_bytes=4096,
            input_offset=0,
            input_bytes=512,
            output_offset=2048,
            output_bytes=256,
        )
        emu = GoldenTileEmulator(pkg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        arena_buf = AlignedBuffer(4096)
        ctx = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_buf.addr, 4096),
            LITEXNN_OK,
        )
        x_i8 = rng.integers(-128, 128, size=(16, 1, 32), dtype=np.int8)
        out_c = (ctypes.c_int8 * 256)()
        self.assertEqual(
            self.lib.litexnn_run(
                ctypes.byref(ctx),
                ctypes.create_string_buffer(x_i8.tobytes(), 512),
                out_c,
            ),
            LITEXNN_OK,
        )
        np.testing.assert_array_equal(
            np.frombuffer(out_c, dtype=np.int8),
            emu.run(x_i8).reshape(-1),
        )
        stats = CRunStats()
        self.lib.litexnn_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        # Strictly 1 sync before Layer 0 + 1 sync after Layer 1 = 2 syncs total across 3 tile dispatches!
        self.assertEqual(stats.tile_dispatches, 3)
        self.assertEqual(stats.cache_sync_count, 2)

    def test_04_real_compiled_mnist_mlp_and_cnn_bit_exact_with_u3(self):
        """Compile real MNIST MLP & CNN ONNX QDQ models and assert 100% bit-exactness with U3."""
        from litexnn.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
        from litexnn.compiler.packer import compile_onnx_to_package
        from litexnn.examples.mnist_int8.train_export import build_and_export_mnist_demo

        with tempfile.TemporaryDirectory(dir="/tmp/opencode/litexnn") as tmp:
            for arch in ("mlp", "cnn"):
                art = build_and_export_mnist_demo(
                    output_dir     = os.path.join(tmp, f"u0_{arch}"),
                    arch           = arch,
                    n_train        = 400,
                    n_test         = 40,
                    epochs         = 4,
                    calib_samples  = 40,
                    golden_samples = 16,
                    seed           = 42,
                )
                c_hdr_path = os.path.join(tmp, f"model_{arch}_pkg.h")
                compiled = compile_onnx_to_package(
                    art["int8_qdq_onnx_path"],
                    output_c_header_path=c_hdr_path,
                )
                emu = GoldenTileEmulator(compiled.pkg_bytes)

                pkg_buf = AlignedBuffer(len(compiled.pkg_bytes), compiled.pkg_bytes)
                arena_buf = AlignedBuffer(compiled.header.arena_bytes)
                ctx = CContext()
                self.assertEqual(
                    self.lib.litexnn_init(
                        ctypes.byref(ctx),
                        pkg_buf.addr,
                        len(compiled.pkg_bytes),
                        arena_buf.addr,
                        compiled.header.arena_bytes,
                    ),
                    LITEXNN_OK,
                )

                golden_npz = np.load(art["golden_npz_path"])
                x_samples = golden_npz["inputs_fp32"]
                for idx in range(len(x_samples)):
                    q_in = quantize_input_nchw_to_nhwc(
                        x_samples[idx:idx + 1],
                        compiled.lowered.input_scale,
                        compiled.lowered.input_zp,
                    )
                    u3_out = emu.run(q_in).reshape(-1)

                    in_c = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
                    out_c = (ctypes.c_int8 * compiled.header.output_bytes)()
                    rc = self.lib.litexnn_run(ctypes.byref(ctx), in_c, out_c)
                    self.assertEqual(rc, LITEXNN_OK)

                    u6_out = np.frombuffer(out_c, dtype=np.int8)
                    np.testing.assert_array_equal(
                        u6_out,
                        u3_out,
                        err_msg=f"U6 != U3 on real MNIST {arch} sample {idx}",
                    )

                # Also test EMBEDDED_C_ARRAY compilation using generated `model_<arch>_pkg.h`!
                emb_c = os.path.join(tmp, f"test_embedded_{arch}.c")
                emb_bin = os.path.join(tmp, f"test_embedded_{arch}")
                with open(emb_c, "w", encoding="utf-8") as f:
                    f.write(
                        f'#include "{c_hdr_path}"\n'
                        '#include "litexnn_runtime.h"\n'
                        "static uint8_t g_arena[LITEXNN_MODEL_ARENA_BYTES] __attribute__((aligned(64)));\n"
                        "static int8_t  g_in[LITEXNN_MODEL_INPUT_BYTES];\n"
                        "static int8_t  g_out[LITEXNN_MODEL_OUTPUT_BYTES];\n"
                        "int main(void) {\n"
                        "    litexnn_context_t ctx;\n"
                        "    int rc = litexnn_init(&ctx, litexnn_model_pkg, LITEXNN_MODEL_PKG_LEN,\n"
                        "                          g_arena, sizeof(g_arena));\n"
                        "    if (rc != 0) return 1;\n"
                        "    rc = litexnn_run(&ctx, g_in, g_out);\n"
                        "    return (rc == 0) ? 0 : 2;\n"
                        "}\n"
                    )
                subprocess.run(
                    [
                        "/usr/bin/gcc",
                        "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        f"-I{get_include_dir()}",
                        emb_c,
                        *get_host_sources(),
                        "-o", emb_bin,
                    ],
                    check=True,
                )
                subprocess.run([emb_bin], check=True)

    def test_05_riscv_baremetal_cross_compilation_zero_warnings(self):
        """Cross-compile all bare-metal sources with riscv64-unknown-elf-gcc (rv32im_zicsr/ilp32)."""
        rv_gcc = "/usr/bin/riscv64-unknown-elf-gcc"
        self.assertTrue(os.path.isfile(rv_gcc), f"Missing RISC-V GCC at {rv_gcc}")

        base_flags = [
            rv_gcc,
            "-march=rv32im_zicsr",
            "-mabi=ilp32",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffreestanding",
            f"-I{get_include_dir()}",
        ]

        with tempfile.TemporaryDirectory(dir="/tmp/opencode/litexnn") as tmp:
            # Pass 1: Standalone freestanding build (without <generated/csr.h>).
            for src_path in get_litex_sources():
                obj_path = os.path.join(tmp, os.path.basename(src_path) + ".standalone.o")
                subprocess.run([*base_flags, "-c", src_path, "-o", obj_path], check=True)
                self.assertTrue(os.path.isfile(obj_path))

            # Pass 2: Build against mock LiteX `<generated/csr.h>`, `<generated/mem.h>`,
            # `<generated/soc.h>`, and `<system.h>` (both NativePort and Wishbone DMA modes).
            mock_inc = os.path.join(tmp, "mock_litex_inc")
            gen_dir = os.path.join(mock_inc, "generated")
            os.makedirs(gen_dir, exist_ok=True)

            with open(os.path.join(gen_dir, "soc.h"), "w", encoding="utf-8") as f:
                f.write(
                    "#ifndef __GENERATED_SOC_H\n#define __GENERATED_SOC_H\n"
                    "#define CONFIG_CPU_HAS_DCACHE 1\n"
                    "#define CONFIG_L2_SIZE 0x2000\n"
                    "#endif\n"
                )
            with open(os.path.join(gen_dir, "mem.h"), "w", encoding="utf-8") as f:
                f.write(
                    "#ifndef __GENERATED_MEM_H\n#define __GENERATED_MEM_H\n"
                    "#define MAIN_RAM_BASE 0x40000000UL\n"
                    "#endif\n"
                )
            with open(os.path.join(mock_inc, "system.h"), "w", encoding="utf-8") as f:
                f.write(
                    "#ifndef __SYSTEM_H\n#define __SYSTEM_H\n"
                    "static inline void flush_cpu_dcache(void) { __asm__ volatile(\".word 0x500F\\n\"); }\n"
                    "void flush_l2_cache(void);\n"
                    "#endif\n"
                )
            with open(os.path.join(gen_dir, "csr.h"), "w", encoding="utf-8") as f:
                f.write(
                    "#ifndef __GENERATED_CSR_H\n#define __GENERATED_CSR_H\n"
                    "#include <stdint.h>\n"
                    "#define CSR_LITEXNN_BASE 0xf0008000UL\n"
                    "#define CSR_LITEXNN_CAPS0_ADDR (CSR_LITEXNN_BASE + 0x00UL)\n"
                    "#define CSR_UART_BASE 0xf0001800UL\n"
                    "static inline uint32_t litexnn_caps0_read(void) { return 0x02080810u; }\n"
                    "static inline uint32_t litexnn_caps1_read(void) { return 0x10101001u; }\n"
                    "static inline uint32_t litexnn_dtype_mask_read(void) { return 0x2u; }\n"
                    "static inline uint32_t litexnn_status_read(void) { return 0x2u; }\n"
                    "static inline uint32_t litexnn_perf_cycles_read(void) { return 16u; }\n"
                    "static inline uint32_t litexnn_perf_stall_cycles_read(void) { return 0u; }\n"
                    "static inline void litexnn_ctrl_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_flags_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_in_base_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_weight_base_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_epi_base_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_out_base_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_in_row_stride_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_out_row_stride_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_k_len_write(uint32_t v) { (void)v; }\n"
                    "static inline void litexnn_quant_cfg_write(uint32_t v) { (void)v; }\n"
                    "static inline uint32_t uart_rxempty_read(void) { return 0u; }\n"
                    "static inline uint32_t uart_txfull_read(void) { return 0u; }\n"
                    "static inline uint32_t uart_rxtx_read(void) { return 0u; }\n"
                    "static inline void uart_rxtx_write(uint32_t v) { (void)v; }\n"
                    "static inline void uart_ev_pending_write(uint32_t v) { (void)v; }\n"
                    "#endif\n"
                )

            for mode_tag, extra in [("native", []), ("wishbone", ["-DLITEXNN_DMA_WISHBONE"])]:
                for src_path in get_litex_sources():
                    obj_path = os.path.join(tmp, f"{os.path.basename(src_path)}.{mode_tag}.o")
                    subprocess.run(
                        [*base_flags, f"-I{mock_inc}", *extra, "-c", src_path, "-o", obj_path],
                        check=True,
                    )
                    self.assertTrue(os.path.isfile(obj_path))


if __name__ == "__main__":
    unittest.main()
