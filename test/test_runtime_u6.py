#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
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

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    LITENPU_HW_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    JobDesc,
    JobFlags,
    JobState,
    JobTableHeader,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    PackageIOBinding,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SchedDebugLevel,
    SerialCmd,
    align_up,
    compute_crc32,
    get_build_dir,
    pack_job_table,
    pack_package_flags,
    pack_package_io_bindings,
    package_expected_bytes,
    quantize_multiplier,
    unpack_job_table,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles
from litenpu.software import (
    get_host_sources,
    get_include_dir,
    get_litex_sources,
    get_src_dir,
)

# C Struct Mirrors & Error Constants ---------------------------------------------------------------

LITENPU_OK                     = 0
LITENPU_ERR_NULL_PTR           = -1
LITENPU_ERR_ALIGNMENT          = -2
LITENPU_ERR_BAD_MAGIC          = -3
LITENPU_ERR_BAD_ABI            = -4
LITENPU_ERR_PKG_TRUNCATED      = -5
LITENPU_ERR_CRC_MISMATCH       = -6
LITENPU_ERR_ARENA_TOO_SMALL    = -7
LITENPU_ERR_HW_CAPS_MISMATCH   = -8
LITENPU_ERR_UNSUPPORTED_OP     = -9
LITENPU_ERR_UNSUPPORTED_DTYPE  = -10
LITENPU_ERR_BOUNDS             = -14
LITENPU_ERR_JOB_TABLE_FULL     = -16
LITENPU_ERR_JOB_NOT_FOUND      = -17
LITENPU_ERR_JOB_BUSY           = -18
LITENPU_ERR_INVALID_ARG        = -19

LITENPU_SERIAL_SYNC            = 0x4C58534C
LITENPU_SERIAL_CMD_LOAD_PKG    = 0x02
LITENPU_SERIAL_ACK             = 0x06
LITENPU_SERIAL_NAK             = 0x15


class CHwCaps(ctypes.Structure):
    _fields_ = [
        ("abi_version",        ctypes.c_uint8),
        ("simd_k",             ctypes.c_uint8),
        ("lanes_n",            ctypes.c_uint8),
        ("dma_bytes",          ctypes.c_uint8),
        ("tile_m",             ctypes.c_uint8),
        ("tile_n",             ctypes.c_uint8),
        ("tile_k",             ctypes.c_uint8),
        ("num_engines",        ctypes.c_uint8),
        ("dtype_mask",         ctypes.c_uint32),
        ("feature_mask",       ctypes.c_uint32),
        ("onchip_arena_bytes", ctypes.c_uint32),
    ]


class CLayerProf(ctypes.Structure):
    _fields_ = [
        ("total_cycles",      ctypes.c_uint32),
        ("hw_cycles",         ctypes.c_uint32),
        ("hw_stall_cycles",   ctypes.c_uint32),
        ("im2col_cycles",     ctypes.c_uint32),
        ("compact_cycles",    ctypes.c_uint32),
        ("cpu_op_cycles",     ctypes.c_uint32),
        ("cache_sync_cycles", ctypes.c_uint32),
        ("tile_dispatches",   ctypes.c_uint32),
    ]


class CRunStats(ctypes.Structure):
    _fields_ = [
        ("hw_cycles",         ctypes.c_uint64),
        ("hw_stall_cycles",   ctypes.c_uint64),
        ("total_cycles",      ctypes.c_uint32),
        ("hw_wall_cycles",    ctypes.c_uint32),
        ("im2col_cycles",     ctypes.c_uint32),
        ("compact_cycles",    ctypes.c_uint32),
        ("cpu_op_cycles",     ctypes.c_uint32),
        ("cache_sync_cycles", ctypes.c_uint32),
        ("io_copy_cycles",    ctypes.c_uint32),
        ("tile_dispatches",   ctypes.c_uint32),
        ("cache_sync_count",  ctypes.c_uint32),
        ("hw_layers",         ctypes.c_uint32),
        ("cpu_layers",        ctypes.c_uint32),
        ("profiled_layers",   ctypes.c_uint32),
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
        ("hdr",                ctypes.c_void_p),
        ("layers",             ctypes.c_void_p),
        ("weights_blob",       ctypes.c_void_p),
        ("epilogue_blob",      ctypes.c_void_p),
        ("arena",              ctypes.c_void_p),
        ("layer_prof",         ctypes.POINTER(CLayerProf)),
        ("layer_prof_cap",     ctypes.c_uint32),
        ("arena_capacity",     ctypes.c_uint32),
        ("pkg_total_bytes",    ctypes.c_uint32),
        ("max_k_chunk",        ctypes.c_uint32),
        ("arena_dirty_cpu_lo", ctypes.c_uint32),
        ("arena_dirty_cpu_hi", ctypes.c_uint32),
        ("hw_caps",            CHwCaps),
        ("last_stats",         CRunStats),
    ]


class CPkgIOBinding(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("direction",        ctypes.c_uint8),
        ("dtype",            ctypes.c_uint8),
        ("zp",               ctypes.c_int8),
        ("ndim",             ctypes.c_uint8),
        ("arena_offset",     ctypes.c_uint32),
        ("byte_size",        ctypes.c_uint32),
        ("row_stride_bytes", ctypes.c_uint32),
        ("scale",            ctypes.c_float),
        ("shape",            ctypes.c_uint32 * 4),
        ("name",             ctypes.c_char * 24),
        ("reserved",         ctypes.c_uint8 * 4),
    ]


# 64-Byte Aligned Buffer Helper --------------------------------------------------------------------

class AlignedBuffer:
    """Allocate a guaranteed 64B-aligned ctypes buffer backed by Python memory."""

    def __init__(self, size_bytes: int, initial_bytes: bytes | None = None):
        alloc_len = max(size_bytes, 64) + LITENPU_ALIGN_BYTES
        self._raw = (ctypes.c_uint8 * alloc_len)()
        base_addr = ctypes.addressof(self._raw)
        rem = base_addr % LITENPU_ALIGN_BYTES
        self.pad = 0 if rem == 0 else (LITENPU_ALIGN_BYTES - rem)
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
    w_bytes += b"\x00" * (align_up(len(w_bytes), LITENPU_ALIGN_BYTES) - len(w_bytes))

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
    epi_bytes += b"\x00" * (align_up(len(epi_bytes), LITENPU_ALIGN_BYTES) - len(epi_bytes))
    return w_bytes, epi_bytes, n_padded, k_padded


# Main Unit Test Suite -----------------------------------------------------------------------------

class TestRuntimeU6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir=str(base_tmp))
        cls.so_path = os.path.join(cls._tmpdir.name, "liblitenpu_host.so")

        cc = os.environ.get("CC") or shutil.which("gcc") or "gcc"
        cmd = [
            cc,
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
        lib.litenpu_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.litenpu_crc32.restype = ctypes.c_uint32

        lib.litenpu_init.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.litenpu_init.restype = ctypes.c_int

        lib.litenpu_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
        lib.litenpu_set_max_k_chunk.restype = None

        lib.litenpu_set_layer_prof_buffer.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.POINTER(CLayerProf),
            ctypes.c_uint32,
        ]
        lib.litenpu_set_layer_prof_buffer.restype = None

        lib.litenpu_run.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.litenpu_run.restype = ctypes.c_int

        lib.litenpu_get_num_inputs.argtypes = [ctypes.POINTER(CContext)]
        lib.litenpu_get_num_inputs.restype = ctypes.c_uint32

        lib.litenpu_get_num_outputs.argtypes = [ctypes.POINTER(CContext)]
        lib.litenpu_get_num_outputs.restype = ctypes.c_uint32

        lib.litenpu_get_input_binding.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_uint32,
            ctypes.POINTER(CPkgIOBinding),
        ]
        lib.litenpu_get_input_binding.restype = ctypes.c_int

        lib.litenpu_get_output_binding.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_uint32,
            ctypes.POINTER(CPkgIOBinding),
        ]
        lib.litenpu_get_output_binding.restype = ctypes.c_int

        lib.litenpu_run_multi.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.litenpu_run_multi.restype = ctypes.c_int

        lib.litenpu_pad_nhwc_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.litenpu_pad_nhwc_ex.restype = ctypes.c_int

        lib.litenpu_resize_bilinear_nhwc_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.litenpu_resize_bilinear_nhwc_ex.restype = ctypes.c_int

        lib.litenpu_where_select_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.litenpu_where_select_ex.restype = ctypes.c_int

        lib.litenpu_get_last_stats.argtypes = [
            ctypes.POINTER(CContext),
            ctypes.POINTER(CRunStats),
        ]
        lib.litenpu_get_last_stats.restype = None

        lib.litenpu_hal_sw_set_caps.argtypes = [ctypes.POINTER(CHwCaps)]
        lib.litenpu_hal_sw_set_caps.restype = None

        lib.litenpu_hal_sw_reset_default_caps.argtypes = []
        lib.litenpu_hal_sw_reset_default_caps.restype = None

        lib.litenpu_hal_get_perf.argtypes = [ctypes.POINTER(CHalPerf)]
        lib.litenpu_hal_get_perf.restype = None

        lib.litenpu_hal_reset_perf.argtypes = []
        lib.litenpu_hal_reset_perf.restype = None

        lib.litenpu_load_from_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.litenpu_load_from_memory.restype = ctypes.c_int

        lib.litenpu_hal_sched_get_pending.argtypes = []
        lib.litenpu_hal_sched_get_pending.restype = ctypes.c_int32

        lib.litenpu_hal_sched_set_pending.argtypes = [ctypes.c_int32]
        lib.litenpu_hal_sched_set_pending.restype = None

        lib.litenpu_hal_sched_add_pending.argtypes = [ctypes.c_int32]
        lib.litenpu_hal_sched_add_pending.restype = ctypes.c_int32

        lib.litenpu_sched_sizeof.argtypes = []
        lib.litenpu_sched_sizeof.restype = ctypes.c_size_t

        lib.litenpu_sched_debug_level.argtypes = []
        lib.litenpu_sched_debug_level.restype = ctypes.c_int

        lib.litenpu_sched_set_addr_base.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.litenpu_sched_set_addr_base.restype = None

        lib.litenpu_sched_init_table.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.litenpu_sched_init_table.restype = ctypes.c_int

        lib.litenpu_sched_attach.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.litenpu_sched_attach.restype = ctypes.c_int

        lib.litenpu_sched_add_job.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.litenpu_sched_add_job.restype = ctypes.c_int

        lib.litenpu_sched_remove_job.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.litenpu_sched_remove_job.restype = ctypes.c_int

        lib.litenpu_sched_reclaim_finished.argtypes = [ctypes.c_void_p]
        lib.litenpu_sched_reclaim_finished.restype = ctypes.c_int

        lib.litenpu_sched_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.litenpu_sched_step.restype = ctypes.c_int

    def setUp(self):
        self.lib.litenpu_hal_sw_reset_default_caps()
        self.lib.litenpu_hal_reset_perf()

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
            c_crc = self.lib.litenpu_crc32(ptr, length)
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
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 256),
            LITENPU_OK,
        )

        # 2. Unaligned package or arena pointer rejected.
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr + 4, len(valid_pkg), arena_buf.addr, 256),
            LITENPU_ERR_ALIGNMENT,
        )
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr + 8, 256),
            LITENPU_ERR_ALIGNMENT,
        )

        # 3. Truncated max_bytes rejected.
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg) - 64, arena_buf.addr, 256),
            LITENPU_ERR_PKG_TRUNCATED,
        )

        # 4. Arena capacity too small rejected.
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 128),
            LITENPU_ERR_ARENA_TOO_SMALL,
        )

        # 5. Corrupt magic rejected.
        bad_magic = bytearray(valid_pkg)
        bad_magic[0] ^= 0xFF
        bm_buf = AlignedBuffer(len(bad_magic), bytes(bad_magic))
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), bm_buf.addr, len(bad_magic), arena_buf.addr, 256),
            LITENPU_ERR_BAD_MAGIC,
        )

        # 6. Corrupt ABI version rejected.
        bad_abi = bytearray(valid_pkg)
        bad_abi[4] = 99
        ba_buf = AlignedBuffer(len(bad_abi), bytes(bad_abi))
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), ba_buf.addr, len(bad_abi), arena_buf.addr, 256),
            LITENPU_ERR_BAD_ABI,
        )

        # 7. Single-bit payload flip rejected by CRC32.
        bad_crc = bytearray(valid_pkg)
        bad_crc[80] ^= 0x01
        bc_buf = AlignedBuffer(len(bad_crc), bytes(bad_crc))
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), bc_buf.addr, len(bad_crc), arena_buf.addr, 256),
            LITENPU_ERR_CRC_MISMATCH,
        )

        # 8. HW_CAPS mismatch (tile dimension or dtype_mask) rejected.
        bad_caps = CHwCaps(
            abi_version = LITENPU_HW_ABI_VERSION,
            simd_k      = 8,
            lanes_n     = 8,
            dma_bytes   = 16,
            tile_m      = 32,  # Mismatches package tile_m=16
            tile_n      = 16,
            tile_k      = 16,
            num_engines = 1,
            dtype_mask  = (1 << int(DType.INT8)),
        )
        self.lib.litenpu_hal_sw_set_caps(ctypes.byref(bad_caps))
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 256),
            LITENPU_ERR_HW_CAPS_MISMATCH,
        )

        bad_dtype_caps = CHwCaps(
            abi_version = LITENPU_HW_ABI_VERSION,
            simd_k      = 8,
            lanes_n     = 8,
            dma_bytes   = 16,
            tile_m      = 16,
            tile_n      = 16,
            tile_k      = 16,
            num_engines = 1,
            dtype_mask  = (1 << int(DType.FP16)),  # Missing INT8
        )
        self.lib.litenpu_hal_sw_set_caps(ctypes.byref(bad_dtype_caps))
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(valid_pkg), arena_buf.addr, 256),
            LITENPU_ERR_HW_CAPS_MISMATCH,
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

        # Test A: `litenpu_load_from_memory` from an unaligned source address into 64B-aligned DDR.
        unaligned_src = AlignedBuffer(len(pkg_bytes) + 64)
        ctypes.memmove(unaligned_src.addr + 13, pkg_bytes, len(pkg_bytes))
        dst_ddr = AlignedBuffer(len(pkg_bytes) + 64)
        loaded = ctypes.c_size_t(0)
        rc = self.lib.litenpu_load_from_memory(
            unaligned_src.addr + 13,
            len(pkg_bytes),
            dst_ddr.addr,
            dst_ddr.size,
            ctypes.byref(loaded),
        )
        self.assertEqual(rc, LITENPU_OK)
        self.assertEqual(loaded.value, len(pkg_bytes))
        self.assertEqual(dst_ddr.read_bytes(len(pkg_bytes)), pkg_bytes)

        # Test B: Framed "LXSL" Serial Loader with line noise + corrupted chunk -> NAK -> retry -> ACK!
        def make_frame(cmd: int, seq: int, chunk: bytes, total: int, corrupt_byte: bool = False) -> bytes:
            crc = compute_crc32(chunk)
            payload = bytearray(chunk)
            if corrupt_byte and len(payload) > 0:
                payload[len(payload) // 2] ^= 0x5A
            header = struct.pack("<IBHII", LITENPU_SERIAL_SYNC, cmd, seq, len(chunk), total)
            return header + bytes(payload) + struct.pack("<I", crc)

        chunk_size = 256
        chunks = [pkg_bytes[i:i + chunk_size] for i in range(0, len(pkg_bytes), chunk_size)]
        self.assertGreaterEqual(len(chunks), 3)

        tx_stream = bytearray()
        tx_stream.extend(b"\x00\xFFnoise!")  # Pre-frame UART garbage before "LXSL"
        tx_stream.extend(make_frame(LITENPU_SERIAL_CMD_LOAD_PKG, 0, chunks[0], len(pkg_bytes), corrupt_byte=False))
        # Inject bit-flip on seq=1 first attempt -> must trigger NAK, followed by clean retransmission!
        tx_stream.extend(make_frame(LITENPU_SERIAL_CMD_LOAD_PKG, 1, chunks[1], len(pkg_bytes), corrupt_byte=True))
        tx_stream.extend(make_frame(LITENPU_SERIAL_CMD_LOAD_PKG, 1, chunks[1], len(pkg_bytes), corrupt_byte=False))
        for seq_idx in range(2, len(chunks)):
            tx_stream.extend(
                make_frame(LITENPU_SERIAL_CMD_LOAD_PKG, seq_idx, chunks[seq_idx], len(pkg_bytes), corrupt_byte=False)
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

        self.lib.litenpu_serial_load_buffer.argtypes = [
            GETC_FN,
            PUTC_FN,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.litenpu_serial_load_buffer.restype = ctypes.c_int

        rx_buf = AlignedBuffer(len(pkg_bytes) + 128)
        rx_cmd = ctypes.c_uint8(0)
        rx_len = ctypes.c_size_t(0)
        rc = self.lib.litenpu_serial_load_buffer(
            mock_getc,
            mock_putc,
            1000,
            4,
            rx_buf.addr,
            rx_buf.size,
            ctypes.byref(rx_cmd),
            ctypes.byref(rx_len),
        )
        self.assertEqual(rc, LITENPU_OK)
        self.assertEqual(rx_cmd.value, LITENPU_SERIAL_CMD_LOAD_PKG)
        self.assertEqual(rx_len.value, len(pkg_bytes))
        self.assertEqual(rx_buf.read_bytes(len(pkg_bytes)), pkg_bytes)

        # Expected protocol handshake: ACK(seq=0), NAK(corrupt seq=1), ACK(retry seq=1), ACK(seq=2..N-1).
        expected_handshake = (
            [LITENPU_SERIAL_ACK, LITENPU_SERIAL_NAK, LITENPU_SERIAL_ACK] +
            [LITENPU_SERIAL_ACK] * (len(chunks) - 2)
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

            emu = GoldenTileEmulator(pkg, hw_config=hw_cfg)
            pkg_buf = AlignedBuffer(len(pkg), pkg)
            arena_buf = AlignedBuffer(arena_sz)
            ctx = CContext()

            # Test both single-engine default AND 2-engine cluster + multi-chunk K (max_k_chunk=32)!
            for num_eng, max_k in [(1, 65536), (1, 32), (2, 16)]:
                caps = CHwCaps(
                    abi_version=LITENPU_HW_ABI_VERSION,
                    simd_k=8, lanes_n=8, dma_bytes=16,
                    tile_m=16, tile_n=16, tile_k=16,
                    num_engines=num_eng,
                    dtype_mask=(1 << int(DType.INT8)),
                )
                self.lib.litenpu_hal_sw_set_caps(ctypes.byref(caps))
                self.assertEqual(
                    self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_buf.addr, arena_sz),
                    LITENPU_OK,
                )
                self.lib.litenpu_set_max_k_chunk(ctypes.byref(ctx), max_k)

                for sample_idx in range(5):
                    x_i8 = rng.integers(-128, 128, size=(12, 12, 1), dtype=np.int8)
                    golden_out = emu.run(x_i8).reshape(-1)

                    in_c_buf = ctypes.create_string_buffer(x_i8.tobytes(), x_i8.nbytes)
                    out_c_buf = (ctypes.c_int8 * 10)()
                    rc = self.lib.litenpu_run(ctypes.byref(ctx), in_c_buf, out_c_buf)
                    self.assertEqual(rc, LITENPU_OK)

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
        self.lib.litenpu_hal_sw_reset_default_caps()
        rng = np.random.default_rng(999)
        hw_cfg = HardwareConfig()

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
        emu = GoldenTileEmulator(pkg, hw_config=hw_cfg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        arena_buf = AlignedBuffer(8192)
        ctx = CContext()
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_buf.addr, 8192),
            LITENPU_OK,
        )

        for _ in range(10):
            x_i8 = rng.integers(-128, 128, size=(8, 8, 10), dtype=np.int8)
            golden_out, golden_arena = emu.run(x_i8, return_arena=True)
            in_buf = ctypes.create_string_buffer(x_i8.tobytes(), x_i8.nbytes)
            out_buf = (ctypes.c_int8 * 1)()
            self.assertEqual(self.lib.litenpu_run(ctypes.byref(ctx), in_buf, out_buf), LITENPU_OK)
            self.assertEqual(int(out_buf[0]), int(golden_out.reshape(-1)[0]))
            # Also compare intermediate GAP vector [1, 1, 10] at offset 4096 for 0-ULP match!
            self.assertEqual(arena_buf.read_bytes(10, 4096), bytes(golden_arena[4096:4106]))

    def _verify_zero_interlayer_cache_flushes(self) -> None:
        self.lib.litenpu_hal_sw_reset_default_caps()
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
        emu = GoldenTileEmulator(pkg, hw_config=hw_cfg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        arena_buf = AlignedBuffer(4096)
        ctx = CContext()
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_buf.addr, 4096),
            LITENPU_OK,
        )
        x_i8 = rng.integers(-128, 128, size=(16, 1, 32), dtype=np.int8)
        out_c = (ctypes.c_int8 * 256)()
        self.assertEqual(
            self.lib.litenpu_run(
                ctypes.byref(ctx),
                ctypes.create_string_buffer(x_i8.tobytes(), 512),
                out_c,
            ),
            LITENPU_OK,
        )
        np.testing.assert_array_equal(
            np.frombuffer(out_c, dtype=np.int8),
            emu.run(x_i8).reshape(-1),
        )
        stats = CRunStats()
        self.lib.litenpu_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        # Verify zero interlayer syncs: 1-layer and 2-layer pure HW graphs share identical boundary sync count!
        w_s, e_s, _, _ = _build_hw_layer_blobs(rng, 16, 32, 0, hw_cfg)
        single_pkg = _assemble_pkg(
            layers=[
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
                    in_h=16, in_w=1, in_c=32, out_h=16, out_w=1, out_c=16,
                    m_padded=16, n_padded=16, k_padded=32,
                    in_arena_off=0, out_arena_off=1024,
                    weight_pkg_off=0, epilogue_pkg_off=0,
                    clamp_min=-128, clamp_max=127,
                ),
            ],
            weights_blob=w_s,
            epilogue_blob=e_s,
            arena_bytes=4096,
            input_offset=0,
            input_bytes=512,
            output_offset=1024,
            output_bytes=256,
        )
        single_buf = AlignedBuffer(len(single_pkg), single_pkg)
        single_ctx = CContext()
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(single_ctx), single_buf.addr, len(single_pkg), arena_buf.addr, 4096),
            LITENPU_OK,
        )
        self.assertEqual(
            self.lib.litenpu_run(
                ctypes.byref(single_ctx),
                ctypes.create_string_buffer(x_i8.tobytes(), 512),
                out_c,
            ),
            LITENPU_OK,
        )
        single_stats = CRunStats()
        self.lib.litenpu_get_last_stats(ctypes.byref(single_ctx), ctypes.byref(single_stats))
        self.assertEqual(stats.tile_dispatches, 3)
        self.assertIn(stats.cache_sync_count, (2, 3))
        self.assertEqual(stats.cache_sync_count, single_stats.cache_sync_count)

    def test_04_real_compiled_mnist_mlp_and_cnn_bit_exact_with_u3(self):
        """Compile real MNIST MLP & CNN ONNX QDQ models and assert 100% bit-exactness with U3."""
        from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
        from litenpu.compiler.packer import compile_onnx_to_package
        from litenpu.bench.fixtures.mnist.train_export import build_and_export_mnist_demo

        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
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
                emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=compiled.lowered.hw_config)

                pkg_buf = AlignedBuffer(len(compiled.pkg_bytes), compiled.pkg_bytes)
                arena_buf = AlignedBuffer(compiled.header.arena_bytes)
                ctx = CContext()
                self.assertEqual(
                    self.lib.litenpu_init(
                        ctypes.byref(ctx),
                        pkg_buf.addr,
                        len(compiled.pkg_bytes),
                        arena_buf.addr,
                        compiled.header.arena_bytes,
                    ),
                    LITENPU_OK,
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
                    rc = self.lib.litenpu_run(ctypes.byref(ctx), in_c, out_c)
                    self.assertEqual(rc, LITENPU_OK)

                    u6_out = np.frombuffer(out_c, dtype=np.int8)
                    np.testing.assert_array_equal(
                        u6_out,
                        u3_out,
                        err_msg=f"U6 != U3 on real MNIST {arch} sample {idx}",
                    )

                # Also test EMBEDDED_C_ARRAY compilation using generated `model_<arch>_pkg.h`!
                test_dir = os.path.dirname(os.path.abspath(__file__))
                emb_c    = os.path.join(test_dir, "c_fixtures", "embedded_model_smoke.c")
                emb_bin  = os.path.join(tmp, f"test_embedded_{arch}")
                cc = os.environ.get("CC") or shutil.which("gcc") or "gcc"
                subprocess.run(
                    [
                        cc,
                        "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        f"-I{get_include_dir()}",
                        f"-I{tmp}",
                        f'-DMODEL_HDR_FILE="{os.path.basename(c_hdr_path)}"',
                        emb_c,
                        *get_host_sources(),
                        "-o", emb_bin,
                    ],
                    check=True,
                )
                subprocess.run([emb_bin], check=True)

    def test_05_riscv_baremetal_cross_compilation_zero_warnings(self):
        """Cross-compile all bare-metal sources with riscv64-unknown-elf-gcc (rv32im_zicsr/ilp32)."""
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc")
        if not rv_gcc:
            self.skipTest("riscv64-unknown-elf-gcc not found in PATH")

        base_flags = [
            rv_gcc,
            "-march=rv32im_zicsr",
            "-mabi=ilp32",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wshadow",
            "-Werror",
            "-ffreestanding",
            f"-I{get_include_dir()}",
        ]
        mock_inc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c_fixtures", "mock_litex")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")

        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            # Pass 1: Standalone freestanding build across all SchedDebugLevel macros (without <generated/csr.h>).
            for dbg in SchedDebugLevel:
                for src_path in get_litex_sources():
                    obj_path = os.path.join(tmp, f"{os.path.basename(src_path)}.standalone.{dbg.name.lower()}.o")
                    subprocess.run(
                        [*base_flags, f"-DLITENPU_SCHED_DEBUG={dbg.c_macro_name}", "-c", src_path, "-o", obj_path],
                        check=True,
                    )
                    self.assertTrue(os.path.isfile(obj_path))
                    if rv_nm and os.path.basename(src_path) == "litenpu_ops_cpu.c":
                        nm_u = subprocess.check_output([rv_nm, "-u", obj_path], text=True)
                        self.assertNotIn("__moddi3", nm_u)

            # Pass 2: Build against static mock LiteX headers (NativePort & Wishbone DMA + SILENT/INFO/PROFILE).
            for mode_tag, extra in [
                ("native_info",     [f"-DLITENPU_SCHED_DEBUG={SchedDebugLevel.INFO.c_macro_name}"]),
                ("native_silent",   [f"-DLITENPU_SCHED_DEBUG={SchedDebugLevel.SILENT.c_macro_name}"]),
                ("native_profile",  [f"-DLITENPU_SCHED_DEBUG={SchedDebugLevel.PROFILE.c_macro_name}"]),
                ("native_range_l2", ["-DLITENPU_ENABLE_RANGE_L2_FLUSH", f"-DLITENPU_SCHED_DEBUG={SchedDebugLevel.INFO.c_macro_name}"]),
                ("wishbone_info",   ["-DLITENPU_DMA_WISHBONE", f"-DLITENPU_SCHED_DEBUG={SchedDebugLevel.INFO.c_macro_name}"]),
            ]:
                for src_path in get_litex_sources():
                    obj_path = os.path.join(tmp, f"{os.path.basename(src_path)}.{mode_tag}.o")
                    subprocess.run(
                        [*base_flags, f"-I{mock_inc}", *extra, "-c", src_path, "-o", obj_path],
                        check=True,
                    )
                    self.assertTrue(os.path.isfile(obj_path))
                    if rv_nm:
                        nm_u = subprocess.check_output([rv_nm, "-u", obj_path], text=True)
                        for forbidden in ("malloc", "calloc", "realloc", "free", "__moddi3"):
                            self.assertNotIn(forbidden, nm_u)

    def test_06_scheduler_polling_dynamic_add_remove_and_lxsl_cmds(self):
        """Verify persistent C scheduler: priority+FIFO, mid-run add/cancel guards, context cache, & LXSL."""
        from litenpu.deploy.transport import encode_lxsl_frame

        rng    = np.random.default_rng(202612)
        hw_cfg = HardwareConfig()

        # Build two distinct GEMM models (model A: 32->16, model B: 32->10) to test context switching & reuse.
        w_a, e_a, n_a, k_a = _build_hw_layer_blobs(rng, 16, 32, 0, hw_cfg)
        pkg_a = _assemble_pkg(
            layers=[
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.RELU),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=1, in_w=1, in_c=32, out_h=1, out_w=1, out_c=16,
                    m_padded=16, n_padded=n_a, k_padded=k_a,
                    in_arena_off=0, in2_arena_off=512, out_arena_off=256,
                    weight_pkg_off=0, epilogue_pkg_off=0, clamp_min=0, clamp_max=127,
                )
            ],
            weights_blob=w_a, epilogue_blob=e_a,
            arena_bytes=2048, input_offset=0, input_bytes=32, output_offset=256, output_bytes=16,
        )
        w_b, e_b, n_b, k_b = _build_hw_layer_blobs(rng, 10, 32, -10, hw_cfg)
        pkg_b = _assemble_pkg(
            layers=[
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=1, in_w=1, in_c=32, out_h=1, out_w=1, out_c=10,
                    m_padded=16, n_padded=n_b, k_padded=k_b,
                    in_arena_off=0, in2_arena_off=512, out_arena_off=256,
                    weight_pkg_off=0, epilogue_pkg_off=0, clamp_min=-128, clamp_max=127,
                    in_zp=-10, out_zp=5,
                )
            ],
            weights_blob=w_b, epilogue_blob=e_b,
            arena_bytes=2048, input_offset=0, input_bytes=32, output_offset=256, output_bytes=10,
            input_zp=-10, output_zp=5,
        )
        emu_a = GoldenTileEmulator(pkg_a, hw_config=hw_cfg)
        emu_b = GoldenTileEmulator(pkg_b, hw_config=hw_cfg)

        # Simulated 256 KiB DDR buffer mapped via `litenpu_sched_set_addr_base`.
        ddr = AlignedBuffer(256 * 1024)
        sched_buf = AlignedBuffer(int(self.lib.litenpu_sched_sizeof()) + 64)
        self.lib.litenpu_sched_set_addr_base(sched_buf.addr, ddr.addr)

        # Capture default `LITENPU_SCHED_DEBUG_INFO` stage & bottleneck output via `litenpu_sched_set_log_putc`.
        self.assertEqual(self.lib.litenpu_sched_debug_level(), int(SchedDebugLevel.INFO))
        LOG_PUTC_FN = ctypes.CFUNCTYPE(None, ctypes.c_uint8)
        self.lib.litenpu_sched_set_log_putc.argtypes = [ctypes.c_void_p, LOG_PUTC_FN]
        self.lib.litenpu_sched_set_log_putc.restype = None
        captured_log = bytearray()

        @LOG_PUTC_FN
        def capture_putc(ch):
            captured_log.append(int(ch))

        self.lib.litenpu_sched_set_log_putc(sched_buf.addr, capture_putc)

        off_tbl   = 0x01000
        off_arena = 0x04000
        off_pkg_a = 0x10000
        off_pkg_b = 0x14000
        off_io    = 0x20000

        ctypes.memmove(ddr.addr + off_pkg_a, pkg_a, len(pkg_a))
        ctypes.memmove(ddr.addr + off_pkg_b, pkg_b, len(pkg_b))

        inputs = [rng.integers(-128, 128, size=(32,), dtype=np.int8) for _ in range(5)]
        in_offs  = []
        out_offs = []
        for idx, arr in enumerate(inputs):
            in_o  = off_io + idx * 128
            out_o = in_o + 64
            ctypes.memmove(ddr.addr + in_o, arr.tobytes(), 32)
            ctypes.memset(ddr.addr + out_o, 0x5A, 32)
            in_offs.append(in_o)
            out_offs.append(out_o)

        self.assertEqual(
            self.lib.litenpu_sched_init_table(
                sched_buf.addr, ddr.addr + off_tbl, (1 + 8) * 64, 8, off_arena, 0x4000
            ),
            LITENPU_OK,
        )
        self.assertEqual(self.lib.litenpu_hal_sched_get_pending(), 0)

        # Enqueue 3 initial jobs:
        #   job 10 (prio=1, model A), job 20 (prio=10, model A -> runs FIRST!), job 30 (prio=5, model B -> will be cancelled!)
        slot_u32 = ctypes.c_uint32(0)
        for jid, prio, p_off, p_len, io_idx in [
            (10, 1,  off_pkg_a, len(pkg_a), 0),
            (20, 10, off_pkg_a, len(pkg_a), 1),
            (30, 5,  off_pkg_b, len(pkg_b), 2),
        ]:
            raw = JobDesc(
                job_id=jid, priority=prio, pkg_addr=p_off, pkg_bytes=p_len,
                input_addr=in_offs[io_idx], output_addr=out_offs[io_idx],
            ).pack()
            c_spec = ctypes.create_string_buffer(raw, 64)
            self.assertEqual(self.lib.litenpu_sched_add_job(sched_buf.addr, c_spec, ctypes.byref(slot_u32)), LITENPU_OK)

        self.assertEqual(self.lib.litenpu_hal_sched_get_pending(), 3)

        # Register mid-execution hook to mutate queue while job 20 is actively RUNNING!
        HOOK_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        self.lib.litenpu_sched_set_running_hook.argtypes = [ctypes.c_void_p, HOOK_FN, ctypes.c_void_p]
        self.lib.litenpu_sched_set_running_hook.restype = None

        hook_events: list[tuple] = []

        @HOOK_FN
        def on_running(s_ptr, _ud):
            if len(hook_events) == 0:
                s_idx = ctypes.c_uint32(99)
                # 1. Attempting to remove RUNNING job 20 MUST fail with LITENPU_ERR_JOB_BUSY (-18)!
                rc_busy = self.lib.litenpu_sched_remove_job(s_ptr, 20, ctypes.byref(s_idx))
                p_after_busy = self.lib.litenpu_hal_sched_get_pending()
                # 2. Removing queued PENDING job 30 MUST succeed and decrement pending 3 -> 2!
                rc_cancel = self.lib.litenpu_sched_remove_job(s_ptr, 30, ctypes.byref(s_idx))
                p_after_cancel = self.lib.litenpu_hal_sched_get_pending()
                # 3. Dynamically adding job 40 (prio=2, model B) while job 20 is RUNNING increments 2 -> 3!
                j40 = JobDesc(
                    job_id=40, priority=2, pkg_addr=off_pkg_b, pkg_bytes=len(pkg_b),
                    input_addr=in_offs[3], output_addr=out_offs[3],
                ).pack()
                rc_add = self.lib.litenpu_sched_add_job(
                    s_ptr, ctypes.create_string_buffer(j40, 64), ctypes.byref(s_idx)
                )
                p_after_add = self.lib.litenpu_hal_sched_get_pending()
                hook_events.append((rc_busy, p_after_busy, rc_cancel, p_after_cancel, rc_add, p_after_add))
            return 0

        self.lib.litenpu_sched_set_running_hook(sched_buf.addr, on_running, None)

        execution_order: list[int] = []
        exec_slot = ctypes.c_int(-1)
        while self.lib.litenpu_hal_sched_get_pending() > 0:
            rc = self.lib.litenpu_sched_step(sched_buf.addr, ctypes.byref(exec_slot))
            self.assertEqual(rc, LITENPU_OK)
            self.assertGreaterEqual(exec_slot.value, 0)
            _, cur_slots = unpack_job_table(ddr.read_bytes((1 + 8) * 64, off_tbl))
            execution_order.append(cur_slots[exec_slot.value].job_id)

        self.assertEqual(hook_events, [(LITENPU_ERR_JOB_BUSY, 3, LITENPU_OK, 2, LITENPU_OK, 3)])
        # Expected priority order: job 20 (prio 10) -> job 40 (prio 2, dynamically added!) -> job 10 (prio 1); job 30 cancelled!
        self.assertEqual(execution_order, [20, 40, 10])

        thdr, final_slots = unpack_job_table(ddr.read_bytes((1 + 8) * 64, off_tbl))
        self.assertEqual(thdr.completed_jobs, 3)
        self.assertEqual(thdr.failed_jobs, 0)
        self.assertEqual(thdr.cancelled_jobs, 1)
        self.assertEqual(final_slots[2].state, int(JobState.CANCELLED))
        # Cancelled job 30 output buffer remained untouched (0x5A sentinel).
        self.assertEqual(ddr.read_bytes(10, out_offs[2]), b"\x5A" * 10)

        # Verify bit-exact outputs for executed jobs 20, 40, 10:
        np.testing.assert_array_equal(
            np.frombuffer(ddr.read_bytes(16, out_offs[1]), dtype=np.int8),
            emu_a.run(inputs[1]).reshape(-1),
        )
        np.testing.assert_array_equal(
            np.frombuffer(ddr.read_bytes(10, out_offs[3]), dtype=np.int8),
            emu_b.run(inputs[3]).reshape(-1),
        )
        np.testing.assert_array_equal(
            np.frombuffer(ddr.read_bytes(16, out_offs[0]), dtype=np.int8),
            emu_a.run(inputs[0]).reshape(-1),
        )

        # Verify framed LXSL runtime control commands (PING, WRITE_MEM, ADD_JOB, QUERY_STATUS, READ_MEM, REBOOT).
        GETC_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32)
        PUTC_FN = ctypes.CFUNCTYPE(None, ctypes.c_uint8)
        self.lib.litenpu_sched_service_serial_once.argtypes = [ctypes.c_void_p, GETC_FN, GETC_FN, PUTC_FN]
        self.lib.litenpu_sched_service_serial_once.restype = ctypes.c_int

        rx_q = bytearray()
        tx_q = bytearray()

        @GETC_FN
        def q_getc(ch_p, _to):
            if not rx_q:
                return -15
            ch_p[0] = rx_q[0]
            del rx_q[0]
            return 0

        @PUTC_FN
        def q_putc(b):
            tx_q.append(int(b))

        def run_lxsl(cmd_code: SerialCmd, payload: bytes = b"") -> tuple[int, int, bytes]:
            tx_q.clear()
            rx_q.extend(encode_lxsl_frame(cmd_code, payload))
            svc_rc = self.lib.litenpu_sched_service_serial_once(sched_buf.addr, q_getc, q_getc, q_putc)
            ack = tx_q[0]
            if len(tx_q) == 1:
                return svc_rc, ack, b""
            sync, rcmd, _seq, clen, _tlen = struct.unpack("<IBHII", bytes(tx_q[1:16]))
            self.assertEqual(sync, LITENPU_SERIAL_SYNC)
            self.assertEqual(rcmd, int(SerialCmd.REPLY))
            body = bytes(tx_q[16 : 16 + clen])
            (rcrc,) = struct.unpack("<I", bytes(tx_q[16 + clen : 20 + clen]))
            self.assertEqual(rcrc, compute_crc32(body))
            return svc_rc, ack, body

        self.assertEqual(run_lxsl(SerialCmd.PING), (0, LITENPU_SERIAL_ACK, b"PONG"))
        self.assertEqual(
            run_lxsl(SerialCmd.WRITE_MEM, struct.pack("<I", in_offs[4]) + inputs[4].tobytes()),
            (0, LITENPU_SERIAL_ACK, b""),
        )
        j50 = JobDesc(
            job_id=50, priority=3, flags=int(JobFlags.AUTO_FREE),
            pkg_addr=off_pkg_a, pkg_bytes=len(pkg_a), input_addr=in_offs[4], output_addr=out_offs[4],
        )
        _, ack_add, rep_add = run_lxsl(SerialCmd.ADD_JOB, j50.pack())
        self.assertEqual(ack_add, LITENPU_SERIAL_ACK)
        self.assertEqual(struct.unpack("<iii", rep_add)[0], LITENPU_OK)
        self.assertEqual(struct.unpack("<iii", rep_add)[2], 1)

        self.assertEqual(self.lib.litenpu_sched_step(sched_buf.addr, ctypes.byref(exec_slot)), LITENPU_OK)
        _, _, rep_st = run_lxsl(SerialCmd.QUERY_STATUS)
        pending_now, act_s, _act_j, comp_n, fail_n, canc_n, _tbase = struct.unpack("<iiiIIII", rep_st)
        self.assertEqual((pending_now, act_s, comp_n, fail_n, canc_n), (0, -1, 4, 0, 1))

        _, _, rep_out = run_lxsl(SerialCmd.READ_MEM, struct.pack("<II", out_offs[4], 16))
        np.testing.assert_array_equal(np.frombuffer(rep_out, dtype=np.int8), emu_a.run(inputs[4]).reshape(-1))
        self.assertEqual(run_lxsl(SerialCmd.REBOOT), (1, LITENPU_SERIAL_ACK, b""))

        log_text = captured_log.decode("utf-8")
        for expected_tok in (
            "[SCHED] stage=INIT_TABLE",
            "[SCHED] stage=DISPATCH job=20",
            "[SCHED] stage=MODEL_INIT job=20",
            "[SCHED] stage=INFER job=20 ctx=LOAD",
            "[SCHED] stage=INFER job=10",
            "[SCHED] stage=DONE job=20",
            "done=1/3",
            "cyc: e2e=",
            "bound=",
            "[SCHED] stage=IDLE completed=3/3",
            "[SCHED] stage=ENQUEUE job=50",
            "[SCHED] stage=REBOOT",
        ):
            self.assertIn(expected_tok, log_text, f"Missing '{expected_tok}' in scheduler log:\n{log_text}")
        # Ensure debug text can never collide with binary LXSL framing / ACK / NAK control bytes.
        self.assertNotIn("LXSL", log_text)
        self.assertNotIn(LITENPU_SERIAL_ACK, captured_log)
        self.assertNotIn(LITENPU_SERIAL_NAK, captured_log)

    def test_07_scheduler_debug_macro_silent_and_verbose_profiler_modes(self):
        """Verify `LITENPU_SCHED_DEBUG_SILENT` and `LITENPU_SCHED_DEBUG_PROFILE` modes."""
        rng    = np.random.default_rng(7788)
        hw_cfg = HardwareConfig()

        # Multi-layer CNN+MLP model exercising HW Conv2D (im2col + compact), MaxPool2D (CPU), Flatten (ALIAS), GEMM.
        w0, e0, n0_p, k0_p = _build_hw_layer_blobs(rng, 8, 9, 0, hw_cfg)
        w3, e3, n3_p, k3_p = _build_hw_layer_blobs(rng, 10, 72, 0, hw_cfg)
        layers = [
            LayerDesc(
                op_type=int(OpType.CONV2D), act_type=int(ActType.RELU),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                in_h=8, in_w=8, in_c=1, out_h=6, out_w=6, out_c=8,
                m_padded=48, n_padded=n0_p, k_padded=k0_p,
                kernel_packed=LayerDesc.pack_kernel(3, 3, 1, 1), pads_packed=0,
                in_arena_off=0, in2_arena_off=8192, out_arena_off=1024,
                weight_pkg_off=0, epilogue_pkg_off=0, clamp_min=0, clamp_max=127,
            ),
            LayerDesc(
                op_type=int(OpType.MAXPOOL2D), act_type=int(ActType.NONE), flags=0,
                in_h=6, in_w=6, in_c=8, out_h=3, out_w=3, out_c=8,
                kernel_packed=LayerDesc.pack_kernel(2, 2, 2, 2), pads_packed=0,
                in_arena_off=1024, out_arena_off=2048, clamp_min=-128, clamp_max=127,
            ),
            LayerDesc(
                op_type=int(OpType.FLATTEN_RESHAPE), act_type=int(ActType.NONE),
                flags=int(LayerFlags.IN_PLACE_ALIAS),
                in_h=3, in_w=3, in_c=8, out_h=1, out_w=1, out_c=72,
                in_arena_off=2048, out_arena_off=2048,
            ),
            LayerDesc(
                op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                in_h=1, in_w=1, in_c=72, out_h=1, out_w=1, out_c=10,
                m_padded=16, n_padded=n3_p, k_padded=k3_p,
                in_arena_off=2048, in2_arena_off=8192, out_arena_off=4096,
                weight_pkg_off=len(w0), epilogue_pkg_off=len(e0), clamp_min=-128, clamp_max=127,
            ),
        ]
        pkg = _assemble_pkg(
            layers=layers, weights_blob=w0 + w3, epilogue_blob=e0 + e3,
            arena_bytes=16384, input_offset=0, input_bytes=64, output_offset=4096, output_bytes=10,
        )
        x_in = rng.integers(-128, 128, size=(64,), dtype=np.int8)
        exp_out = GoldenTileEmulator(pkg, hw_config=hw_cfg).run(x_in.reshape(8, 8, 1)).reshape(-1)

        cc = os.environ.get("CC") or shutil.which("gcc") or "gcc"
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            for dbg_level in (SchedDebugLevel.SILENT, SchedDebugLevel.PROFILE):
                so_p = os.path.join(tmp, f"liblitenpu_{dbg_level.name.lower()}.so")
                subprocess.run(
                    [
                        cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", f"-DLITENPU_SCHED_DEBUG={dbg_level.c_macro_name}",
                        f"-I{get_include_dir()}", *get_host_sources(), "-o", so_p,
                    ],
                    check=True,
                )
                dlib = ctypes.CDLL(so_p)
                self._bind_ctypes(dlib)
                self.assertEqual(dlib.litenpu_sched_debug_level(), int(dbg_level))

                LOG_PUTC_FN = ctypes.CFUNCTYPE(None, ctypes.c_uint8)
                dlib.litenpu_sched_set_log_putc.argtypes = [ctypes.c_void_p, LOG_PUTC_FN]
                dlib.litenpu_sched_set_log_putc.restype = None
                log_bytes = bytearray()

                @LOG_PUTC_FN
                def sink_putc(ch):
                    log_bytes.append(int(ch))

                ddr = AlignedBuffer(128 * 1024)
                sched_b = AlignedBuffer(int(dlib.litenpu_sched_sizeof()) + 64)
                dlib.litenpu_sched_set_addr_base(sched_b.addr, ddr.addr)
                dlib.litenpu_sched_set_log_putc(sched_b.addr, sink_putc)

                off_tbl, off_arn, off_pkg, off_in, off_out = 0x1000, 0x4000, 0x10000, 0x18000, 0x18400
                ctypes.memmove(ddr.addr + off_pkg, pkg, len(pkg))
                ctypes.memmove(ddr.addr + off_in, x_in.tobytes(), 64)
                self.assertEqual(
                    dlib.litenpu_sched_init_table(sched_b.addr, ddr.addr + off_tbl, 9 * 64, 8, off_arn, 16384),
                    LITENPU_OK,
                )
                slot_idx = ctypes.c_uint32(0)
                j_raw = JobDesc(
                    job_id=7, priority=1, pkg_addr=off_pkg, pkg_bytes=len(pkg),
                    input_addr=off_in, output_addr=off_out,
                ).pack()
                self.assertEqual(
                    dlib.litenpu_sched_add_job(sched_b.addr, ctypes.create_string_buffer(j_raw, 64), ctypes.byref(slot_idx)),
                    LITENPU_OK,
                )
                exec_s = ctypes.c_int(-1)
                self.assertEqual(dlib.litenpu_sched_step(sched_b.addr, ctypes.byref(exec_s)), LITENPU_OK)
                np.testing.assert_array_equal(
                    np.frombuffer(ddr.read_bytes(10, off_out), dtype=np.int8),
                    exp_out,
                )

                if dbg_level == SchedDebugLevel.SILENT:
                    self.assertEqual(len(log_bytes), 0, f"Expected silent mode, got: {log_bytes!r}")
                else:
                    txt = log_bytes.decode("utf-8")
                    self.assertIn("layer[0] op=CONV2D(HW)", txt)
                    self.assertIn("util=", txt)
                    self.assertIn("layer[1] op=MAXPOOL2D(CPU)", txt)
                    self.assertIn("layer[2] op=FLATTEN(ALIAS)", txt)
                    self.assertIn("layer[3] op=GEMM(HW)", txt)
                    self.assertNotIn("LXSL", txt)

    def test_08_word_memops_and_multimodel_scheduler_cache(self):
        """Verify word-aligned/unaligned memcpy/memset/memmove and A->B->C->A->B->C scheduler cache."""
        rng = np.random.default_rng(202608)
        inc_dir = get_include_dir()

        hdr_includes = []
        for fname in sorted(os.listdir(inc_dir)):
            if not fname.endswith(".h"):
                continue
            with open(os.path.join(inc_dir, fname), "r", encoding="utf-8") as f:
                src_txt = f.read()
            if (
                "litenpu_memcpy" in src_txt or
                "litenpu_memset" in src_txt or
                "litenpu_memmove" in src_txt
            ):
                hdr_includes.append(f'#include "{fname}"')

        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            if hdr_includes:
                wrap_c  = os.path.join(tmp, "memops_wrap.c")
                wrap_so = os.path.join(tmp, "libmemops_wrap.so")
                includes_block = "\n".join(hdr_includes)
                with open(wrap_c, "w", encoding="utf-8") as f:
                    f.write(
                        f"#include <stddef.h>\n"
                        f"#include <stdint.h>\n"
                        f"{includes_block}\n"
                        f"void test_wrap_memcpy(void *dst, const void *src, size_t n) {{\n"
                        f"    (void)litenpu_memcpy(dst, src, n);\n"
                        f"}}\n"
                        f"void test_wrap_memset(void *dst, uint8_t val, size_t n) {{\n"
                        f"    (void)litenpu_memset(dst, val, n);\n"
                        f"}}\n"
                        f"void test_wrap_memmove(void *dst, const void *src, size_t n) {{\n"
                        f"    (void)litenpu_memmove(dst, src, n);\n"
                        f"}}\n"
                    )
                cc = os.environ.get("CC") or shutil.which("gcc") or "gcc"
                subprocess.run(
                    [
                        cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", f"-I{inc_dir}", wrap_c, *get_host_sources(), "-o", wrap_so,
                    ],
                    check=True,
                )
                mlib = ctypes.CDLL(wrap_so)
                fn_memcpy  = mlib.test_wrap_memcpy
                fn_memset  = mlib.test_wrap_memset
                fn_memmove = mlib.test_wrap_memmove
            else:
                fn_memcpy  = self.lib.litenpu_memcpy
                fn_memset  = self.lib.litenpu_memset
                fn_memmove = self.lib.litenpu_memmove

            fn_memcpy.argtypes  = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            fn_memcpy.restype   = None
            fn_memset.argtypes  = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_size_t]
            fn_memset.restype   = None
            fn_memmove.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            fn_memmove.restype  = None

            test_lengths = (0, 1, 3, 7, 16, 31, 64, 259)
            misalignments = (0, 1, 2, 3, 5, 7)

            src_buf = AlignedBuffer(512)
            dst_buf = AlignedBuffer(512)

            # 1. `litenpu_memcpy`: aligned & unaligned combinations + prefix/suffix guard checks.
            for length in test_lengths:
                payload = rng.integers(0, 256, size=(max(length, 1),), dtype=np.uint8).tobytes()[:length]
                guard   = rng.integers(0, 256, size=(512,), dtype=np.uint8).tobytes()
                for s_mis in misalignments:
                    for d_mis in misalignments:
                        s_off = 32 + s_mis
                        d_off = 32 + d_mis
                        ctypes.memmove(src_buf.addr, guard, 512)
                        ctypes.memmove(dst_buf.addr, guard, 512)
                        if length > 0:
                            ctypes.memmove(src_buf.addr + s_off, payload, length)

                        fn_memcpy(dst_buf.addr + d_off, src_buf.addr + s_off, length)

                        expected = bytearray(guard)
                        expected[d_off : d_off + length] = payload
                        self.assertEqual(
                            dst_buf.read_bytes(512),
                            bytes(expected),
                            f"litenpu_memcpy mismatch len={length}, s_mis={s_mis}, d_mis={d_mis}",
                        )

            # 2. `litenpu_memset`: aligned & unaligned + high-bit fill bytes (`0x80`, `0xFF`) + guards.
            for length in test_lengths:
                guard = rng.integers(0, 256, size=(512,), dtype=np.uint8).tobytes()
                for d_mis in misalignments:
                    for fill_val in (0x00, 0x5A, 0x80, 0xFF):
                        d_off = 32 + d_mis
                        ctypes.memmove(dst_buf.addr, guard, 512)
                        fn_memset(dst_buf.addr + d_off, fill_val, length)

                        expected = bytearray(guard)
                        expected[d_off : d_off + length] = bytes([fill_val]) * length
                        self.assertEqual(
                            dst_buf.read_bytes(512),
                            bytes(expected),
                            f"litenpu_memset mismatch len={length}, d_mis={d_mis}, val=0x{fill_val:02x}",
                        )

            # 3. `litenpu_memmove`: exact alias, forward overlap (`dst < src`), and backward overlap (`dst > src`).
            mv_buf = AlignedBuffer(512)
            for length in test_lengths:
                init_pat = rng.integers(0, 256, size=(512,), dtype=np.uint8).tobytes()
                for base_mis in (0, 1, 2, 3):
                    s_off = 64 + base_mis
                    for delta in (0, -16, -13, -8, -7, -4, -3, -2, -1, 1, 2, 3, 4, 7, 8, 13, 16):
                        d_off = s_off + delta
                        ctypes.memmove(mv_buf.addr, init_pat, 512)
                        fn_memmove(mv_buf.addr + d_off, mv_buf.addr + s_off, length)

                        expected = bytearray(init_pat)
                        expected[d_off : d_off + length] = expected[s_off : s_off + length]
                        self.assertEqual(
                            mv_buf.read_bytes(512),
                            bytes(expected),
                            f"litenpu_memmove mismatch len={length}, base_mis={base_mis}, delta={delta}",
                        )

        # 4. Multi-model alternating scheduler run (`Model A -> Model B -> Model C -> Model A -> Model B -> Model C`)
        #    also exercising direct M-tail GEMM (`IM2COL_NEEDED` elided) + 4-slot context cache!
        hw_cfg = HardwareConfig()

        # Model A: Direct M=1 GEMM (1x32 -> 1x16, IM2COL_NEEDED elided).
        w_a, e_a, n_a, k_a = _build_hw_layer_blobs(rng, 16, 32, 0, hw_cfg)
        pkg_a = _assemble_pkg(
            layers=[
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.RELU),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
                    in_h=1, in_w=1, in_c=32, out_h=1, out_w=1, out_c=16,
                    m_padded=16, n_padded=n_a, k_padded=k_a,
                    in_arena_off=0, out_arena_off=1024,
                    weight_pkg_off=0, epilogue_pkg_off=0, clamp_min=0, clamp_max=127,
                ),
            ],
            weights_blob=w_a, epilogue_blob=e_a,
            arena_bytes=2048, input_offset=0, input_bytes=32, output_offset=1024, output_bytes=16,
        )

        # Model B: Direct M=3 GEMM with N-compaction (3x48 -> 3x10, asymmetric ZP, IM2COL_NEEDED elided).
        w_b, e_b, n_b, k_b = _build_hw_layer_blobs(rng, 10, 48, -15, hw_cfg)
        pkg_b = _assemble_pkg(
            layers=[
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
                    in_h=3, in_w=1, in_c=48, out_h=3, out_w=1, out_c=10,
                    m_padded=16, n_padded=n_b, k_padded=k_b,
                    in_arena_off=0, out_arena_off=1024,
                    weight_pkg_off=0, epilogue_pkg_off=0, clamp_min=-128, clamp_max=127,
                    in_zp=-15, out_zp=7,
                ),
            ],
            weights_blob=w_b, epilogue_blob=e_b,
            arena_bytes=2048, input_offset=0, input_bytes=144, output_offset=1024, output_bytes=30,
            input_zp=-15, output_zp=7,
        )

        # Model C: CONV2D (6x6x2 -> 4x4x16, IM2COL) -> FLATTEN (ALIAS) -> Direct M=1 GEMM (1x256 -> 1x12).
        w_c0, e_c0, nc0, kc0 = _build_hw_layer_blobs(rng, 16, 18, 4, hw_cfg)
        w_c2, e_c2, nc2, kc2 = _build_hw_layer_blobs(rng, 12, 256, 4, hw_cfg)
        pkg_c = _assemble_pkg(
            layers=[
                LayerDesc(
                    op_type=int(OpType.CONV2D), act_type=int(ActType.RELU),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
                    in_h=6, in_w=6, in_c=2, out_h=4, out_w=4, out_c=16,
                    m_padded=16, n_padded=nc0, k_padded=kc0,
                    kernel_packed=LayerDesc.pack_kernel(3, 3, 1, 1), pads_packed=0,
                    in_arena_off=0, in2_arena_off=12288, out_arena_off=4096,
                    weight_pkg_off=0, epilogue_pkg_off=0, clamp_min=4, clamp_max=127,
                    in_zp=4, out_zp=4,
                ),
                LayerDesc(
                    op_type=int(OpType.FLATTEN_RESHAPE), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.IN_PLACE_ALIAS),
                    in_h=4, in_w=4, in_c=16, out_h=1, out_w=1, out_c=256,
                    m_padded=1, n_padded=256, k_padded=256,
                    in_arena_off=4096, out_arena_off=4096, in_zp=4, out_zp=4,
                ),
                LayerDesc(
                    op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
                    flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
                    in_h=1, in_w=1, in_c=256, out_h=1, out_w=1, out_c=12,
                    m_padded=16, n_padded=nc2, k_padded=kc2,
                    in_arena_off=4096, out_arena_off=1024,
                    weight_pkg_off=len(w_c0), epilogue_pkg_off=len(e_c0),
                    clamp_min=-128, clamp_max=127, in_zp=4, out_zp=-9,
                ),
            ],
            weights_blob=w_c0 + w_c2, epilogue_blob=e_c0 + e_c2,
            arena_bytes=16384, input_offset=0, input_bytes=72, output_offset=1024, output_bytes=12,
            input_zp=4, output_zp=-9,
        )

        emu_a = GoldenTileEmulator(pkg_a, hw_config=hw_cfg)
        emu_b = GoldenTileEmulator(pkg_b, hw_config=hw_cfg)
        emu_c = GoldenTileEmulator(pkg_c, hw_config=hw_cfg)

        ddr = AlignedBuffer(512 * 1024)
        sched_buf = AlignedBuffer(int(self.lib.litenpu_sched_sizeof()) + 64)
        self.lib.litenpu_sched_set_addr_base(sched_buf.addr, ddr.addr)

        LOG_PUTC_FN = ctypes.CFUNCTYPE(None, ctypes.c_uint8)
        self.lib.litenpu_sched_set_log_putc.argtypes = [ctypes.c_void_p, LOG_PUTC_FN]
        self.lib.litenpu_sched_set_log_putc.restype = None
        captured_log = bytearray()

        @LOG_PUTC_FN
        def capture_putc(ch):
            captured_log.append(int(ch))

        self.lib.litenpu_sched_set_log_putc(sched_buf.addr, capture_putc)

        off_tbl   = 0x01000
        off_arena = 0x04000
        off_pkg_a = 0x10000
        off_pkg_b = 0x18000
        off_pkg_c = 0x20000
        off_io    = 0x30000

        ctypes.memmove(ddr.addr + off_pkg_a, pkg_a, len(pkg_a))
        ctypes.memmove(ddr.addr + off_pkg_b, pkg_b, len(pkg_b))
        ctypes.memmove(ddr.addr + off_pkg_c, pkg_c, len(pkg_c))

        self.assertEqual(
            self.lib.litenpu_sched_init_table(
                sched_buf.addr, ddr.addr + off_tbl, (1 + 8) * 64, 8, off_arena, 0x8000
            ),
            LITENPU_OK,
        )

        # Sequence: Model A -> Model B -> Model C -> Model A -> Model B -> Model C
        schedule_specs = [
            (101, off_pkg_a, len(pkg_a), (1, 1, 32), 16, emu_a),
            (102, off_pkg_b, len(pkg_b), (3, 1, 48), 30, emu_b),
            (103, off_pkg_c, len(pkg_c), (6, 6, 2),  12, emu_c),
            (104, off_pkg_a, len(pkg_a), (1, 1, 32), 16, emu_a),
            (105, off_pkg_b, len(pkg_b), (3, 1, 48), 30, emu_b),
            (106, off_pkg_c, len(pkg_c), (6, 6, 2),  12, emu_c),
        ]

        job_records = []
        slot_u32 = ctypes.c_uint32(0)
        for idx, (jid, p_off, p_len, in_shape, out_nbytes, emu) in enumerate(schedule_specs):
            x_arr = rng.integers(-128, 128, size=in_shape, dtype=np.int8)
            in_o  = off_io + idx * 512
            out_o = in_o + 256
            ctypes.memmove(ddr.addr + in_o, x_arr.tobytes(), x_arr.nbytes)
            ctypes.memset(ddr.addr + out_o, 0x5A, 64)

            raw = JobDesc(
                job_id=jid, priority=5, pkg_addr=p_off, pkg_bytes=p_len,
                input_addr=in_o, output_addr=out_o,
            ).pack()
            c_spec = ctypes.create_string_buffer(raw, 64)
            self.assertEqual(
                self.lib.litenpu_sched_add_job(sched_buf.addr, c_spec, ctypes.byref(slot_u32)),
                LITENPU_OK,
            )
            job_records.append((jid, x_arr, out_o, out_nbytes, emu))

        self.assertEqual(self.lib.litenpu_hal_sched_get_pending(), 6)

        exec_order: list[int] = []
        exec_slot = ctypes.c_int(-1)
        while self.lib.litenpu_hal_sched_get_pending() > 0:
            rc = self.lib.litenpu_sched_step(sched_buf.addr, ctypes.byref(exec_slot))
            self.assertEqual(rc, LITENPU_OK)
            _, cur_slots = unpack_job_table(ddr.read_bytes((1 + 8) * 64, off_tbl))
            exec_order.append(cur_slots[exec_slot.value].job_id)

        self.assertEqual(exec_order, [101, 102, 103, 104, 105, 106])
        thdr, _ = unpack_job_table(ddr.read_bytes((1 + 8) * 64, off_tbl))
        self.assertEqual(thdr.completed_jobs, 6)
        self.assertEqual(thdr.failed_jobs, 0)

        # Verify 4-slot context cache avoided re-running `MODEL_INIT` on the second A->B->C pass!
        log_text = captured_log.decode("utf-8")
        self.assertEqual(log_text.count("[SCHED] stage=MODEL_INIT"), 3, log_text)

        for jid, x_arr, out_o, out_nbytes, emu in job_records:
            got = np.frombuffer(ddr.read_bytes(out_nbytes, out_o), dtype=np.int8)
            exp = emu.run(x_arr).reshape(-1)
            np.testing.assert_array_equal(got, exp, err_msg=f"0-ULP mismatch on job {jid}")

    def test_10_multi_io_and_edge_guards(self):
        self.lib.litenpu_hal_sw_reset_default_caps()
        rng = np.random.default_rng(2026)

        # 1. Multi-I/O package (2 inputs + 2 outputs via trailer, total 4 bindings).
        in0_bytes = 16
        in1_bytes = 16
        out0_bytes = 16
        out1_bytes = 16
        epi_add = ChannelEpilogue(0, 1 << 20, 20).pack() + ChannelEpilogue(0, 1 << 20, 20).pack()
        epi_mul = ChannelEpilogue(0, 1 << 20, 20).pack()
        epi_blob = epi_add + b"\x00" * (64 - len(epi_add)) + epi_mul
        epi_blob += b"\x00" * (align_up(len(epi_blob), LITENPU_ALIGN_BYTES) - len(epi_blob))

        l0 = LayerDesc(
            op_type=int(OpType.ELEMWISE_ADD),
            in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            in_h=1, in_w=1, in_c=16, out_h=1, out_w=1, out_c=16,
            in_arena_off=0, in2_arena_off=64, out_arena_off=128,
            epilogue_pkg_off=0, clamp_min=-128, clamp_max=127,
        )
        l1 = LayerDesc(
            op_type=int(OpType.ELEMWISE_MUL),
            in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            in_h=1, in_w=1, in_c=16, out_h=1, out_w=1, out_c=16,
            in_arena_off=0, in2_arena_off=64, out_arena_off=192,
            epilogue_pkg_off=64, clamp_min=-128, clamp_max=127,
        )
        bindings = [
            PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8), arena_offset=0,   byte_size=in0_bytes,  name="x0"),
            PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8), arena_offset=64,  byte_size=in1_bytes,  name="x1"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=128, byte_size=out0_bytes, name="y_add"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=192, byte_size=out1_bytes, name="y_mul"),
        ]
        layers_bytes = l0.pack() + l1.pack()
        w_off = align_up(PackageHeader.SIZE_BYTES + len(layers_bytes), LITENPU_ALIGN_BYTES)
        e_off = w_off
        base_payload = (
            layers_bytes
            + b"\x00" * (w_off - (PackageHeader.SIZE_BYTES + len(layers_bytes)))
            + epi_blob
        )
        trailer = pack_package_io_bindings(bindings)
        full_payload = base_payload + trailer
        hdr = PackageHeader(
            magic=LITENPU_PKG_MAGIC, abi_version=LITENPU_PKG_ABI_VERSION, flags=pack_package_flags(0, 8),
            num_layers=2, arena_bytes=256,
            input_offset=0, input_bytes=in0_bytes, output_offset=128, output_bytes=out0_bytes,
            tile_m=16, tile_n=16, tile_k=16, reserved_u8=len(bindings),
            input_dtype=int(DType.INT8), output_dtype=int(DType.INT8),
            weights_offset=w_off, weights_bytes=0,
            epilogue_offset=e_off, epilogue_bytes=len(epi_blob),
            payload_crc32=compute_crc32(full_payload),
        )
        multi_pkg = hdr.pack() + full_payload

        pkg_buf = AlignedBuffer(len(multi_pkg), multi_pkg)
        dst_pkg = AlignedBuffer(len(multi_pkg))
        arena_buf = AlignedBuffer(512)
        loaded_sz = ctypes.c_size_t(0)
        self.assertEqual(
            self.lib.litenpu_load_from_memory(
                pkg_buf.addr, len(multi_pkg), dst_pkg.addr, len(multi_pkg), ctypes.byref(loaded_sz)
            ),
            LITENPU_OK,
        )
        self.assertEqual(loaded_sz.value, len(multi_pkg))

        ctx = CContext()
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), dst_pkg.addr, len(multi_pkg), arena_buf.addr, 512),
            LITENPU_OK,
        )
        self.assertEqual(self.lib.litenpu_get_num_inputs(ctypes.byref(ctx)), 2)
        self.assertEqual(self.lib.litenpu_get_num_outputs(ctypes.byref(ctx)), 2)

        b_in = CPkgIOBinding()
        self.assertEqual(self.lib.litenpu_get_input_binding(ctypes.byref(ctx), 1, ctypes.byref(b_in)), LITENPU_OK)
        self.assertEqual(b_in.arena_offset, 64)
        self.assertEqual(b_in.name, b"x1")
        self.assertEqual(self.lib.litenpu_get_input_binding(ctypes.byref(ctx), 2, ctypes.byref(b_in)), LITENPU_ERR_BOUNDS)

        x0 = rng.integers(-10, 11, size=(16,), dtype=np.int8)
        x1 = rng.integers(-10, 11, size=(16,), dtype=np.int8)
        y0_buf = AlignedBuffer(64)
        y1_buf = AlignedBuffer(64)
        x0_buf = AlignedBuffer(64, x0.tobytes())
        x1_buf = AlignedBuffer(64, x1.tobytes())

        in_ptrs = (ctypes.c_void_p * 2)(x0_buf.addr, x1_buf.addr)
        out_ptrs = (ctypes.c_void_p * 2)(y0_buf.addr, y1_buf.addr)
        self.assertEqual(
            self.lib.litenpu_run_multi(ctypes.byref(ctx), 2, in_ptrs, 2, out_ptrs),
            LITENPU_OK,
        )
        np.testing.assert_array_equal(np.frombuffer(y0_buf.read_bytes(16), dtype=np.int8), x0 + x1)
        np.testing.assert_array_equal(np.frombuffer(y1_buf.read_bytes(16), dtype=np.int8), x0 * x1)

        # `litenpu_run` with non-NULL buffers on multi-IO returns `LITENPU_ERR_INVALID_ARG`.
        self.assertEqual(self.lib.litenpu_run(ctypes.byref(ctx), x0_buf.addr, y0_buf.addr), LITENPU_ERR_INVALID_ARG)
        # `litenpu_run(ctx, NULL, NULL)` executes on pre-populated arena.
        x0_p = rng.integers(-5, 6, size=(16,), dtype=np.int8)
        x1_p = rng.integers(-5, 6, size=(16,), dtype=np.int8)
        ctypes.memmove(arena_buf.addr + 0, x0_p.tobytes(), 16)
        ctypes.memmove(arena_buf.addr + 64, x1_p.tobytes(), 16)
        self.assertEqual(self.lib.litenpu_run(ctypes.byref(ctx), None, None), LITENPU_OK)
        np.testing.assert_array_equal(np.frombuffer(arena_buf.read_bytes(16, 128), dtype=np.int8), x0_p + x1_p)
        np.testing.assert_array_equal(np.frombuffer(arena_buf.read_bytes(16, 192), dtype=np.int8), x0_p * x1_p)

        # Invalid multi-IO binding trailer checks (bad direction & OOB arena_offset).
        bad_dir_bindings = list(bindings)
        bad_dir_bindings[1] = PackageIOBinding(direction=99, dtype=int(DType.INT8), arena_offset=64, byte_size=16)
        bad_dir_payload = base_payload + pack_package_io_bindings(bad_dir_bindings)
        bad_dir_hdr = PackageHeader(**{**hdr.__dict__, "payload_crc32": compute_crc32(bad_dir_payload)})
        bad_dir_buf = AlignedBuffer(len(multi_pkg), bad_dir_hdr.pack() + bad_dir_payload)
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), bad_dir_buf.addr, len(multi_pkg), arena_buf.addr, 512),
            LITENPU_ERR_BAD_ABI,
        )

        oob_bindings = list(bindings)
        oob_bindings[1] = PackageIOBinding(direction=IO_DIR_INPUT, dtype=int(DType.INT8), arena_offset=250, byte_size=16)
        oob_payload = base_payload + pack_package_io_bindings(oob_bindings)
        oob_hdr = PackageHeader(**{**hdr.__dict__, "payload_crc32": compute_crc32(oob_payload)})
        oob_buf = AlignedBuffer(len(multi_pkg), oob_hdr.pack() + oob_payload)
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), oob_buf.addr, len(multi_pkg), arena_buf.addr, 512),
            LITENPU_ERR_BOUNDS,
        )

        # 2. EDGE / REFLECT zero-extent pad rejection and O(1) REFLECT modular folding.
        pad_src = AlignedBuffer(64, np.arange(1, 5, dtype=np.int8).tobytes())
        pad_dst = AlignedBuffer(128)
        for pmode in (1, 2):
            zero_pad = LayerDesc(
                op_type=int(OpType.PAD), in_h=0, in_w=2, in_c=1, out_h=2, out_w=2, out_c=1,
                reserved0=pmode,
            ).pack()
            z_buf = ctypes.create_string_buffer(zero_pad, 64)
            self.assertEqual(
                self.lib.litenpu_pad_nhwc_ex(z_buf, 0, 0, pad_src.addr, pad_dst.addr),
                LITENPU_ERR_BOUNDS,
            )

        reflect_pad = LayerDesc(
            op_type=int(OpType.PAD), in_h=1, in_w=4, in_c=1, out_h=1, out_w=16, out_c=1,
            pads_packed=LayerDesc.pack_pads(0, 6, 0, 6), reserved0=2,
        ).pack()
        r_buf = ctypes.create_string_buffer(reflect_pad, 64)
        self.assertEqual(
            self.lib.litenpu_pad_nhwc_ex(r_buf, 0, 0, pad_src.addr, pad_dst.addr),
            LITENPU_OK,
        )
        got_ref = np.frombuffer(pad_dst.read_bytes(16), dtype=np.int8)
        exp_ref = np.pad(np.arange(1, 5, dtype=np.int8), (6, 6), mode="reflect")
        np.testing.assert_array_equal(got_ref, exp_ref)

        # 3. `litenpu_resize_bilinear_nhwc_ex` `d_str < out_c` & `litenpu_where_select_ex` stride bounds.
        rs_desc = LayerDesc(
            op_type=int(OpType.RESIZE_BILINEAR),
            in_h=2, in_w=2, in_c=4, out_h=2, out_w=2, out_c=8,
        ).pack()
        rs_buf = ctypes.create_string_buffer(rs_desc, 64)
        self.assertEqual(
            self.lib.litenpu_resize_bilinear_nhwc_ex(rs_buf, 4, 6, pad_src.addr, pad_dst.addr, None),
            LITENPU_ERR_BOUNDS,
        )

        wh_desc = LayerDesc(
            op_type=int(OpType.WHERE_SELECT),
            out_h=1, out_w=2, out_c=8, kernel_packed=4,
        ).pack()
        wh_buf = ctypes.create_string_buffer(wh_desc, 64)
        self.assertEqual(
            self.lib.litenpu_where_select_ex(
                wh_buf, 0, pad_src.addr, pad_src.addr, pad_src.addr, None, None, 0, pad_dst.addr
            ),
            LITENPU_ERR_BOUNDS,
        )

        # 4. `JobFlags.MULTI_IO` persistent scheduler execution (1-in/2-out + 2-in/2-out + 0 in-arena + >32 IO).
        ddr = AlignedBuffer(128 * 1024)
        sched_buf = AlignedBuffer(int(self.lib.litenpu_sched_sizeof()) + 64)
        self.lib.litenpu_sched_set_addr_base(sched_buf.addr, ddr.addr)
        tbl_off = 0x1000
        arn_off = 0x4000
        self.assertEqual(
            self.lib.litenpu_sched_init_table(sched_buf.addr, ddr.addr + tbl_off, 4096, 8, arn_off, 4096),
            LITENPU_OK,
        )

        # 4a. 1-in/2-out multi-IO model (`y0 = x0 + x0`, `y1 = x0 * x0`).
        l0_1in = LayerDesc(
            op_type=int(OpType.ELEMWISE_ADD),
            in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            in_h=1, in_w=1, in_c=16, out_h=1, out_w=1, out_c=16,
            in_arena_off=0, in2_arena_off=0, out_arena_off=64,
            epilogue_pkg_off=0, clamp_min=-128, clamp_max=127,
        )
        l1_1in = LayerDesc(
            op_type=int(OpType.ELEMWISE_MUL),
            in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            in_h=1, in_w=1, in_c=16, out_h=1, out_w=1, out_c=16,
            in_arena_off=0, in2_arena_off=0, out_arena_off=128,
            epilogue_pkg_off=64, clamp_min=-128, clamp_max=127,
        )
        b_1in = [
            PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8), arena_offset=0,   byte_size=16, name="x"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=64,  byte_size=16, name="y_double"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=128, byte_size=16, name="y_sq"),
        ]
        ly_1in = l0_1in.pack() + l1_1in.pack()
        wo_1in = align_up(PackageHeader.SIZE_BYTES + len(ly_1in), LITENPU_ALIGN_BYTES)
        pl_1in = ly_1in + b"\x00" * (wo_1in - (PackageHeader.SIZE_BYTES + len(ly_1in))) + epi_blob + pack_package_io_bindings(b_1in)
        pkg_1in = PackageHeader(
            magic=LITENPU_PKG_MAGIC, abi_version=LITENPU_PKG_ABI_VERSION, flags=pack_package_flags(0, 8),
            num_layers=2, arena_bytes=256,
            input_offset=0, input_bytes=16, output_offset=64, output_bytes=16,
            tile_m=16, tile_n=16, tile_k=16, reserved_u8=len(b_1in),
            input_dtype=int(DType.INT8), output_dtype=int(DType.INT8),
            weights_offset=wo_1in, weights_bytes=0,
            epilogue_offset=wo_1in, epilogue_bytes=len(epi_blob),
            payload_crc32=compute_crc32(pl_1in),
        ).pack() + pl_1in

        pkg_1in_off = 0x10000
        pkg_2in_off = 0x14000
        io_off = 0x18000
        ctypes.memmove(ddr.addr + pkg_1in_off, pkg_1in, len(pkg_1in))
        ctypes.memmove(ddr.addr + pkg_2in_off, multi_pkg, len(multi_pkg))

        x_1in = rng.integers(-8, 9, size=(16,), dtype=np.int8)
        ctypes.memmove(ddr.addr + io_off, x_1in.tobytes(), 16)
        in_tbl_1in = io_off + 256
        out_tbl_1in = io_off + 320
        ctypes.memmove(ddr.addr + in_tbl_1in, struct.pack("<I", io_off), 4)
        ctypes.memmove(ddr.addr + out_tbl_1in, struct.pack("<2I", io_off + 64, io_off + 128), 8)

        spec_1in = JobDesc(
            job_id=101, priority=1, flags=int(JobFlags.MULTI_IO),
            pkg_addr=pkg_1in_off, pkg_bytes=len(pkg_1in),
            input_addr=in_tbl_1in, output_addr=out_tbl_1in,
            arena_addr=arn_off, arena_bytes=4096,
        )
        self.assertEqual(self.lib.litenpu_sched_add_job(sched_buf.addr, spec_1in.pack(), None), LITENPU_OK)
        self.assertEqual(self.lib.litenpu_sched_step(sched_buf.addr, None), LITENPU_OK)
        _, slots_1 = unpack_job_table(ddr.read_bytes(64 + 8 * 64, tbl_off))
        self.assertEqual(slots_1[0].state, int(JobState.DONE))
        self.assertEqual(slots_1[0].result_rc, LITENPU_OK)
        np.testing.assert_array_equal(np.frombuffer(ddr.read_bytes(16, io_off + 64), dtype=np.int8), x_1in + x_1in)
        np.testing.assert_array_equal(np.frombuffer(ddr.read_bytes(16, io_off + 128), dtype=np.int8), x_1in * x_1in)

        # 4b. 2-in/2-out via JobFlags.MULTI_IO: mixed pointer table + `0` in-arena entries, then `(0, 0)` all in-arena.
        x0_s = rng.integers(-9, 10, size=(16,), dtype=np.int8)
        x1_s = rng.integers(-9, 10, size=(16,), dtype=np.int8)
        ctypes.memmove(ddr.addr + io_off + 512, x0_s.tobytes(), 16)
        ctypes.memmove(ddr.addr + arn_off + 64, x1_s.tobytes(), 16)  # in1 pre-staged in arena
        in_tbl_2in = io_off + 768
        out_tbl_2in = io_off + 832
        ctypes.memmove(ddr.addr + in_tbl_2in, struct.pack("<2I", io_off + 512, 0), 8)
        ctypes.memmove(ddr.addr + out_tbl_2in, struct.pack("<2I", io_off + 576, 0), 8)

        spec_2a = JobDesc(
            job_id=102, priority=1, flags=int(JobFlags.MULTI_IO),
            pkg_addr=pkg_2in_off, pkg_bytes=len(multi_pkg),
            input_addr=in_tbl_2in, output_addr=out_tbl_2in,
            arena_addr=arn_off, arena_bytes=4096,
        )
        self.assertEqual(self.lib.litenpu_sched_add_job(sched_buf.addr, spec_2a.pack(), None), LITENPU_OK)
        self.assertEqual(self.lib.litenpu_sched_step(sched_buf.addr, None), LITENPU_OK)
        _, slots_2a = unpack_job_table(ddr.read_bytes(64 + 8 * 64, tbl_off))
        self.assertEqual(slots_2a[1].result_rc, LITENPU_OK)
        np.testing.assert_array_equal(np.frombuffer(ddr.read_bytes(16, io_off + 576), dtype=np.int8), x0_s + x1_s)
        np.testing.assert_array_equal(np.frombuffer(ddr.read_bytes(16, arn_off + 192), dtype=np.int8), x0_s * x1_s)

        x0_ar = rng.integers(-7, 8, size=(16,), dtype=np.int8)
        x1_ar = rng.integers(-7, 8, size=(16,), dtype=np.int8)
        ctypes.memmove(ddr.addr + arn_off + 0, x0_ar.tobytes(), 16)
        ctypes.memmove(ddr.addr + arn_off + 64, x1_ar.tobytes(), 16)
        spec_2b = JobDesc(
            job_id=103, priority=1, flags=int(JobFlags.MULTI_IO),
            pkg_addr=pkg_2in_off, pkg_bytes=len(multi_pkg),
            input_addr=0, output_addr=0,
            arena_addr=arn_off, arena_bytes=4096,
        )
        self.assertEqual(self.lib.litenpu_sched_add_job(sched_buf.addr, spec_2b.pack(), None), LITENPU_OK)
        self.assertEqual(self.lib.litenpu_sched_step(sched_buf.addr, None), LITENPU_OK)
        _, slots_2b = unpack_job_table(ddr.read_bytes(64 + 8 * 64, tbl_off))
        self.assertEqual(slots_2b[2].result_rc, LITENPU_OK)
        np.testing.assert_array_equal(np.frombuffer(ddr.read_bytes(16, arn_off + 128), dtype=np.int8), x0_ar + x1_ar)
        np.testing.assert_array_equal(np.frombuffer(ddr.read_bytes(16, arn_off + 192), dtype=np.int8), x0_ar * x1_ar)

        # > LITENPU_SCHED_MAX_MULTI_IO (32) rejected with LITENPU_ERR_INVALID_ARG.
        b_33 = [b_1in[0]] + [
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=64, byte_size=16, name=f"y{i}")
            for i in range(33)
        ]
        pl_33 = ly_1in + b"\x00" * (wo_1in - (PackageHeader.SIZE_BYTES + len(ly_1in))) + epi_blob + pack_package_io_bindings(b_33)
        pkg_33 = PackageHeader(
            magic=LITENPU_PKG_MAGIC, abi_version=LITENPU_PKG_ABI_VERSION, flags=pack_package_flags(0, 8),
            num_layers=2, arena_bytes=256,
            input_offset=0, input_bytes=16, output_offset=64, output_bytes=16,
            tile_m=16, tile_n=16, tile_k=16, reserved_u8=len(b_33),
            input_dtype=int(DType.INT8), output_dtype=int(DType.INT8),
            weights_offset=wo_1in, weights_bytes=0,
            epilogue_offset=wo_1in, epilogue_bytes=len(epi_blob),
            payload_crc32=compute_crc32(pl_33),
        ).pack() + pl_33
        pkg_33_off = 0x1A000
        ctypes.memmove(ddr.addr + pkg_33_off, pkg_33, len(pkg_33))
        spec_33 = JobDesc(
            job_id=104, priority=1, flags=int(JobFlags.MULTI_IO),
            pkg_addr=pkg_33_off, pkg_bytes=len(pkg_33),
            input_addr=0, output_addr=0,
            arena_addr=arn_off, arena_bytes=4096,
        )
        self.assertEqual(self.lib.litenpu_sched_add_job(sched_buf.addr, spec_33.pack(), None), LITENPU_OK)
        self.assertEqual(self.lib.litenpu_sched_step(sched_buf.addr, None), LITENPU_ERR_INVALID_ARG)
        _, slots_33 = unpack_job_table(ddr.read_bytes(64 + 8 * 64, tbl_off))
        self.assertEqual(slots_33[3].state, int(JobState.ERROR))
        self.assertEqual(slots_33[3].result_rc, LITENPU_ERR_INVALID_ARG)

        # 5. CONCAT invalid `aux_u16`, RESIZE_BILINEAR `out_c == 0` / `in_c != out_c`, `out_onchip` + compaction, ARGMAX, PRELU.
        cat_arena = AlignedBuffer(4096)
        for bad_concat in (
            LayerDesc(op_type=int(OpType.CONCAT), flags=0, in_h=2, in_w=2, in_c=16, out_h=4, out_w=2, out_c=16, reserved3=3, reserved5=SUBFLAG_AXIS_H),
            LayerDesc(op_type=int(OpType.CONCAT), flags=int(LayerFlags.HW_ACCELERATED), in_h=2, in_w=2, in_c=16, out_h=4, out_w=2, out_c=16, reserved3=3, reserved5=SUBFLAG_AXIS_H),
            LayerDesc(op_type=int(OpType.CONCAT), flags=0, in_h=2, in_w=2, in_c=16, out_h=2, out_w=4, out_c=16, reserved3=3, reserved5=SUBFLAG_AXIS_W),
            LayerDesc(op_type=int(OpType.CONCAT), flags=0, in_h=2, in_w=2, in_c=16, out_h=2, out_w=2, out_c=32, reserved3=20, reserved5=0x00),
            LayerDesc(op_type=int(OpType.CONCAT), flags=0, in_h=2, in_w=2, in_c=16, out_h=2, out_w=2, out_c=16, reserved3=0, reserved5=(SUBFLAG_AXIS_H | SUBFLAG_AXIS_W)),
        ):
            p_cat = _assemble_pkg([bad_concat], b"", b"", 4096, 0, 64, 512, 64)
            p_buf = AlignedBuffer(len(p_cat), p_cat)
            self.assertEqual(
                self.lib.litenpu_init(ctypes.byref(ctx), p_buf.addr, len(p_cat), cat_arena.addr, 4096),
                LITENPU_ERR_BOUNDS,
            )

        for oc_bad in (0, 8):
            rs_bad_desc = LayerDesc(
                op_type=int(OpType.RESIZE_BILINEAR),
                in_h=2, in_w=2, in_c=4, out_h=2, out_w=2, out_c=oc_bad,
            )
            self.assertEqual(
                self.lib.litenpu_resize_bilinear_nhwc_ex(
                    ctypes.create_string_buffer(rs_bad_desc.pack(), 64), 4, 8, pad_src.addr, pad_dst.addr, None
                ),
                LITENPU_ERR_BOUNDS,
            )
            p_rs = _assemble_pkg([rs_bad_desc], b"", b"", 512, 0, 16, 64, 16)
            self.assertEqual(
                self.lib.litenpu_init(
                    ctypes.byref(ctx), AlignedBuffer(len(p_rs), p_rs).addr, len(p_rs), arena_buf.addr, 512
                ),
                LITENPU_ERR_BOUNDS,
            )

        # `out_onchip` disallowed when CPU row compaction will run.
        caps_oc = CHwCaps(
            abi_version=LITENPU_HW_ABI_VERSION, simd_k=8, lanes_n=8, dma_bytes=16,
            tile_m=16, tile_n=16, tile_k=16, num_engines=1,
            dtype_mask=(1 << int(DType.INT8)) | (1 << int(DType.UINT8)),
            feature_mask=0x0F, onchip_arena_bytes=65536,
        )
        self.lib.litenpu_hal_sw_set_caps(ctypes.byref(caps_oc))
        w_oc, e_oc, n_oc, k_oc = _build_hw_layer_blobs(rng, 4, 16, 0, HardwareConfig())
        ly_oc = LayerDesc(
            op_type=int(OpType.GEMM), flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
            out_dtype=(int(DType.INT8) | 0x8000),  # LITENPU_LAYER_SPACE_OUT_ONCHIP
            in_h=2, in_w=1, in_c=16, out_h=2, out_w=1, out_c=4,
            m_padded=16, n_padded=n_oc, k_padded=k_oc,
            in_arena_off=0, out_arena_off=0,
        )
        p_oc = _assemble_pkg([ly_oc], w_oc, e_oc, 512, 0, 32, 0, 8)
        p_oc_buf = AlignedBuffer(len(p_oc), p_oc)
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(ctx), p_oc_buf.addr, len(p_oc), arena_buf.addr, 512),
            LITENPU_ERR_BOUNDS,
        )
        self.lib.litenpu_hal_sw_reset_default_caps()

        # ARGMAX UINT8 clamps to 255 (not 127) and rejects `in_rows > out_rows`.
        self.lib.litenpu_argmax_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.litenpu_argmax_ex.restype = ctypes.c_int
        am_arr = np.zeros((300,), dtype=np.uint8)
        am_arr[270] = 250
        am_in = AlignedBuffer(320, am_arr.tobytes())
        am_out = AlignedBuffer(64)
        am_u8 = LayerDesc(
            op_type=int(OpType.ARGMAX), in_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
            in_h=1, in_w=1, in_c=300, out_h=1, out_w=1, out_c=1,
        )
        self.assertEqual(
            self.lib.litenpu_argmax_ex(ctypes.create_string_buffer(am_u8.pack(), 64), 300, am_in.addr, am_out.addr),
            LITENPU_OK,
        )
        self.assertEqual(am_out.read_bytes(1)[0], 255)
        am_bad = LayerDesc(op_type=int(OpType.ARGMAX), in_h=2, in_w=2, in_c=4, out_h=1, out_w=2, out_c=1)
        self.assertEqual(
            self.lib.litenpu_argmax_ex(ctypes.create_string_buffer(am_bad.pack(), 64), 4, am_in.addr, am_out.addr),
            LITENPU_ERR_BOUNDS,
        )

        # PRELU `rshift > 62` rejected safely without shift UB.
        self.lib.litenpu_prelu_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.litenpu_prelu_ex.restype = ctypes.c_int
        pr_desc = LayerDesc(op_type=int(OpType.PRELU), in_h=1, in_w=1, in_c=4, out_h=1, out_w=1, out_c=4)
        pr_epi = ChannelEpilogue(0, 1 << 20, 63).pack()
        pr_slopes = np.zeros((4,), dtype=np.int32).tobytes()
        self.assertEqual(
            self.lib.litenpu_prelu_ex(
                ctypes.create_string_buffer(pr_desc.pack(), 64), 4, 4,
                am_in.addr, ctypes.create_string_buffer(pr_slopes, 16), am_out.addr,
                ctypes.create_string_buffer(pr_epi, 16),
            ),
            LITENPU_ERR_BOUNDS,
        )

        # 6. GQA BMM (`kv_rep > 1`) CPU 0-ULP + non-divisible `batch % kv_rep` rejection.
        self.lib.litenpu_bmm_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.litenpu_bmm_ex.restype = ctypes.c_int
        gqa_b, gqa_kv_rep, gqa_m, gqa_k, gqa_n = 4, 2, 3, 8, 5
        a_gqa = rng.integers(-12, 13, size=(gqa_b, gqa_m, gqa_k), dtype=np.int8)
        b_gqa = rng.integers(-12, 13, size=(gqa_b // gqa_kv_rep, gqa_k, gqa_n), dtype=np.int8)
        m_bmm, r_bmm = quantize_multiplier(0.25)
        epi_bmm = ChannelEpilogue(0, int(m_bmm), int(r_bmm)).pack()
        gqa_desc = LayerDesc(
            op_type=int(OpType.BATCHED_MATMUL),
            in_h=gqa_b, in_w=gqa_m, in_c=gqa_k,
            out_h=gqa_b, out_w=gqa_m, out_c=gqa_n,
            kernel_packed=gqa_kv_rep, reserved3=gqa_b,
            clamp_min=-128, clamp_max=127,
        )
        gqa_in_a = AlignedBuffer(256, a_gqa.tobytes())
        gqa_in_b = AlignedBuffer(256, b_gqa.tobytes())
        gqa_out = AlignedBuffer(256)
        self.assertEqual(
            self.lib.litenpu_bmm_ex(
                ctypes.create_string_buffer(gqa_desc.pack(), 64),
                gqa_k, gqa_n, gqa_n,
                gqa_in_a.addr,
                gqa_in_b.addr,
                gqa_out.addr,
                ctypes.create_string_buffer(epi_bmm, 16),
                None,
            ),
            LITENPU_OK,
        )
        got_gqa = np.frombuffer(gqa_out.read_bytes(gqa_b * gqa_m * gqa_n), dtype=np.int8).reshape(gqa_b, gqa_m, gqa_n)
        exp_gqa = np.zeros_like(got_gqa)
        rnd_bmm = (1 << (int(r_bmm) - 1)) if int(r_bmm) > 0 else 0
        for bh in range(gqa_b):
            acc = a_gqa[bh].astype(np.int64) @ b_gqa[bh // gqa_kv_rep].astype(np.int64)
            scaled = (acc * int(m_bmm) + rnd_bmm) >> int(r_bmm)
            exp_gqa[bh] = np.clip(scaled, -128, 127).astype(np.int8)
        np.testing.assert_array_equal(got_gqa, exp_gqa)
        bad_gqa = LayerDesc(
            op_type=int(OpType.BATCHED_MATMUL),
            in_h=3, in_w=gqa_m, in_c=gqa_k, out_h=3, out_w=gqa_m, out_c=gqa_n,
            kernel_packed=2, reserved3=3,
        )
        self.assertEqual(
            self.lib.litenpu_bmm_ex(
                ctypes.create_string_buffer(bad_gqa.pack(), 64),
                gqa_k, gqa_n, gqa_n, am_in.addr, am_in.addr, gqa_out.addr,
                ctypes.create_string_buffer(epi_bmm, 16), None,
            ),
            LITENPU_ERR_BOUNDS,
        )

        # 7. Bake-capture overflow safety (`reserve_ring_slot` must not emit to `s_cmd_ring_buf` or HW).
        self.lib.litenpu_hw_reset_batch.argtypes = []
        self.lib.litenpu_hw_reset_batch.restype = None
        self.lib.litenpu_hw_pending_batch_count.argtypes = []
        self.lib.litenpu_hw_pending_batch_count.restype = ctypes.c_uint32
        self.lib.litenpu_hw_begin_bake_capture.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.litenpu_hw_begin_bake_capture.restype = None
        self.lib.litenpu_hw_end_bake_capture.argtypes = [ctypes.POINTER(ctypes.c_bool)]
        self.lib.litenpu_hw_end_bake_capture.restype = ctypes.c_uint32
        self.lib.litenpu_hw_run_gemm_group.argtypes = [
            ctypes.POINTER(CContext), ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.litenpu_hw_run_gemm_group.restype = ctypes.c_int

        w_bk, e_bk, n_bk, k_bk = _build_hw_layer_blobs(rng, 32, 16, 0, HardwareConfig())
        ly_bk = LayerDesc(
            op_type=int(OpType.GEMM), flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
            in_h=32, in_w=1, in_c=16, out_h=32, out_w=1, out_c=32,
            m_padded=32, n_padded=n_bk, k_padded=k_bk,
            in_arena_off=0, out_arena_off=1024, weight_pkg_off=0, epilogue_pkg_off=0,
        )
        p_bk = _assemble_pkg([ly_bk], w_bk, e_bk, 4096, 0, 512, 1024, 1024)
        bk_arena = AlignedBuffer(4096)
        bk_pkg_buf = AlignedBuffer(len(p_bk), p_bk)
        bk_ctx = CContext()
        self.assertEqual(
            self.lib.litenpu_init(
                ctypes.byref(bk_ctx), bk_pkg_buf.addr, len(p_bk), bk_arena.addr, 4096
            ),
            LITENPU_OK,
        )
        self.lib.litenpu_hal_reset_perf()
        self.lib.litenpu_hw_reset_batch()
        bake_pool = AlignedBuffer(4 * 64)
        self.lib.litenpu_hw_begin_bake_capture(bake_pool.addr, 2)  # 4 tiles needed -> overflows on 3rd tile
        eng_mask = ctypes.c_uint8(0)
        rc_bk = self.lib.litenpu_hw_run_gemm_group(
            ctypes.byref(bk_ctx), ctypes.create_string_buffer(ly_bk.pack(), 64),
            bk_arena.addr, 16,
            ctypes.create_string_buffer(w_bk, len(w_bk)),
            ctypes.create_string_buffer(e_bk, len(e_bk)),
            None, bk_arena.addr + 1024, 32, 32, ctypes.byref(eng_mask),
        )
        self.assertEqual(rc_bk, LITENPU_ERR_BOUNDS)
        self.assertEqual(self.lib.litenpu_hw_pending_batch_count(), 0)
        ovf_flag = ctypes.c_bool(False)
        captured = self.lib.litenpu_hw_end_bake_capture(ctypes.byref(ovf_flag))
        self.assertTrue(ovf_flag.value)
        self.assertEqual(captured, 2)
        perf_bk = CHalPerf()
        self.lib.litenpu_hal_get_perf(ctypes.byref(perf_bk))
        self.assertEqual(perf_bk.tile_dispatches, 0)
        self.lib.litenpu_hw_reset_batch()


    def _pkg_with_bindings(self, base_pkg: bytes, bindings, **hdr_overrides) -> bytes:
        """Re-seal `base_pkg` with an `PackageIOBinding` trailer (canonical offset) and header overrides."""
        hdr = PackageHeader.unpack(base_pkg[:PackageHeader.SIZE_BYTES])
        payload = base_pkg[PackageHeader.SIZE_BYTES:package_expected_bytes(hdr)]
        hdr.reserved_u8 = len(bindings)
        full = payload + pack_package_io_bindings(bindings)
        for k, v in hdr_overrides.items():
            setattr(hdr, k, v)
        hdr.payload_crc32 = compute_crc32(full)
        return hdr.pack() + full

    def test_11_package_abi_v4_simd_k_trailer_and_bounded_length_gates(self):
        lib = self.lib
        lib.litenpu_hal_sw_reset_default_caps()
        nop_layer = LayerDesc(
            op_type=int(OpType.NOP), flags=int(LayerFlags.NONE),
            in_h=1, in_w=1, in_c=16, out_h=1, out_w=1, out_c=16, in_arena_off=0, out_arena_off=0,
        )
        valid = _assemble_pkg(
            layers=[nop_layer], weights_blob=b"", epilogue_blob=b"", arena_bytes=256,
            input_offset=0, input_bytes=16, output_offset=0, output_bytes=16,
        )
        arena = AlignedBuffer(256)

        def init_pkg(pkg: bytes, max_bytes: int | None = None) -> int:
            buf = AlignedBuffer(len(pkg) + 64, pkg)
            ctx = CContext()
            return lib.litenpu_init(
                ctypes.byref(ctx), buf.addr, len(pkg) if max_bytes is None else max_bytes, arena.addr, 256
            )

        self.assertEqual(init_pkg(valid), LITENPU_OK)
        hdr = PackageHeader.unpack(valid[:64])
        self.assertEqual((hdr.abi_version, hdr.simd_k), (LITENPU_PKG_ABI_VERSION, 8))

        # Legacy v3 package (reserved_u8 meant simd_k) -> BAD_ABI.
        legacy = bytearray(valid)
        legacy[4:8] = (3).to_bytes(4, "little")
        self.assertEqual(init_pkg(bytes(legacy)), LITENPU_ERR_BAD_ABI)

        # simd_k mismatch -> HW_CAPS_MISMATCH; wildcard (0) accepted.
        mism = bytearray(valid)
        mism[9] = 4  # flags[15:8]
        self.assertEqual(init_pkg(bytes(mism)), LITENPU_ERR_HW_CAPS_MISMATCH)
        wild = bytearray(valid)
        wild[9] = 0
        self.assertEqual(init_pkg(bytes(wild)), LITENPU_OK)

        # Degenerate / inconsistent HW geometry is rejected.
        for kw in (dict(simd_k=0), dict(lanes_n=0), dict(simd_k=7), dict(lanes_n=5)):
            fields = dict(
                abi_version=LITENPU_HW_ABI_VERSION, simd_k=8, lanes_n=8, dma_bytes=16,
                tile_m=16, tile_n=16, tile_k=16, num_engines=1,
                dtype_mask=(1 << int(DType.INT8)) | (1 << int(DType.UINT8)),
            )
            fields.update(kw)
            lib.litenpu_hal_sw_set_caps(ctypes.byref(CHwCaps(**fields)))
            self.assertEqual(init_pkg(bytes(wild)), LITENPU_ERR_HW_CAPS_MISMATCH, str(kw))
        lib.litenpu_hal_sw_reset_default_caps()

        # Bounded length: pkg_max_bytes == 0 (old "derive") is rejected; so is src_max_bytes == 0.
        self.assertEqual(init_pkg(valid, 0), LITENPU_ERR_PKG_TRUNCATED)
        src = AlignedBuffer(len(valid), valid)
        dst = AlignedBuffer(len(valid))
        loaded = ctypes.c_size_t(0)
        self.assertEqual(
            lib.litenpu_load_from_memory(src.addr, 0, dst.addr, len(valid), ctypes.byref(loaded)),
            LITENPU_ERR_PKG_TRUNCATED,
        )
        self.assertEqual(
            lib.litenpu_load_from_memory(src.addr, len(valid), dst.addr, len(valid), ctypes.byref(loaded)),
            LITENPU_OK,
        )

        # Truncated trailer (reserved_u8 = 3 but no trailer present) and reserved_u8 >= 128 -> PKG_TRUNCATED.
        trunc = bytearray(valid)
        trunc[39] = 3
        self.assertEqual(init_pkg(bytes(trunc)), LITENPU_ERR_PKG_TRUNCATED)
        self.assertEqual(
            lib.litenpu_load_from_memory(
                AlignedBuffer(len(trunc), bytes(trunc)).addr, len(trunc), dst.addr, len(valid), ctypes.byref(loaded)
            ),
            LITENPU_ERR_PKG_TRUNCATED,
        )
        big = bytearray(valid + bytes(128 * 64))
        big[39] = 128
        self.assertEqual(init_pkg(bytes(big)), LITENPU_ERR_PKG_TRUNCATED)

        # Weights / epilogue blobs may not overlap the layer table.
        ovl = bytearray(valid)
        ovl[52:56] = (64).to_bytes(4, "little")   # epilogue_offset (hdr byte 52) < layers_end
        ovl[56:60] = (64).to_bytes(4, "little")   # epilogue_bytes (hdr byte 56)
        self.assertEqual(init_pkg(bytes(ovl)), LITENPU_ERR_BOUNDS)

        # Multi-IO: INT32 outputs (hdr + binding) are accepted; unsupported binding dtype is rejected.
        io_ok = [
            PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8),  arena_offset=0,  byte_size=16, name="x"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT32), arena_offset=64, byte_size=64, name="y"),
        ]
        pkg_i32 = self._pkg_with_bindings(valid, io_ok, output_dtype=int(DType.INT32))
        self.assertEqual(init_pkg(pkg_i32), LITENPU_OK)
        io_bad = [io_ok[0], PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.FP16), arena_offset=64, byte_size=32, name="y")]
        self.assertEqual(init_pkg(self._pkg_with_bindings(valid, io_bad)), LITENPU_ERR_UNSUPPORTED_DTYPE)
        # Header output dtype outside {INT8, UINT8, INT32} is rejected.
        bad_out = bytearray(valid)
        bad_out[41] = int(DType.FP16)
        self.assertEqual(init_pkg(bytes(bad_out)), LITENPU_ERR_UNSUPPORTED_DTYPE)

    def test_12_overlapping_input_staging_memmove_0ulp(self):
        """Verify 1-IO `litenpu_run` and multi-IO `litenpu_run_multi` handle overlapping `src < dst` input staging."""
        self.lib.litenpu_hal_sw_reset_default_caps()
        rng = np.random.default_rng(1212)
        hw_cfg = HardwareConfig()

        # 1. Single-IO 1-layer HW GEMM (`input_offset=64`, `input_bytes=64`) with `src < dst` and `src > dst` overlap.
        w_b, e_b, n_pad, k_pad = _build_hw_layer_blobs(rng, 8, 16, -3, hw_cfg)
        l_gemm = LayerDesc(
            op_type=int(OpType.GEMM), act_type=int(ActType.NONE),
            flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
            in_h=4, in_w=1, in_c=16, out_h=4, out_w=1, out_c=8,
            m_padded=16, n_padded=n_pad, k_padded=k_pad,
            in_arena_off=64, out_arena_off=256,
            weight_pkg_off=0, epilogue_pkg_off=0,
            clamp_min=-128, clamp_max=127, in_zp=-3, out_zp=2,
        )
        pkg_1io = _assemble_pkg(
            layers=[l_gemm], weights_blob=w_b, epilogue_blob=e_b, arena_bytes=512,
            input_offset=64, input_bytes=64, output_offset=256, output_bytes=32,
            input_zp=-3, output_zp=2, hw_cfg=hw_cfg,
        )
        emu_1io = GoldenTileEmulator(pkg_1io, hw_config=hw_cfg)
        pkg_1io_trail = self._pkg_with_bindings(
            pkg_1io,
            [
                PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8), arena_offset=64,  byte_size=64, name="x"),
                PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=256, byte_size=32, name="y"),
            ],
        )

        for tag, pkg_bytes in (("raw_1io", pkg_1io), ("trailer_1io", pkg_1io_trail)):
            pkg_buf = AlignedBuffer(len(pkg_bytes), pkg_bytes)
            arena_buf = AlignedBuffer(512)
            ctx = CContext()
            self.assertEqual(
                self.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arena_buf.addr, 512),
                LITENPU_OK,
            )
            for shift in (-1, -4, -13, 1):
                x_i8 = rng.integers(-64, 65, size=(4, 1, 16), dtype=np.int8)
                ref_out = emu_1io.run(x_i8).reshape(-1)
                ctypes.memset(arena_buf.addr, 0x5A, 512)
                src_addr = arena_buf.addr + 64 + shift
                ctypes.memmove(src_addr, x_i8.tobytes(), 64)
                out_buf = AlignedBuffer(64)
                rc = self.lib.litenpu_run(ctypes.byref(ctx), src_addr, out_buf.addr)
                self.assertEqual(rc, LITENPU_OK, f"{tag} shift={shift} failed rc={rc}")
                got_out = np.frombuffer(out_buf.read_bytes(32), dtype=np.int8)
                np.testing.assert_array_equal(got_out, ref_out, err_msg=f"{tag} shift={shift} 0-ULP mismatch")

        # 2. Multi-IO (`litenpu_run_multi`) with both inputs staged at `src = arena + offset - k` (`src < dst`).
        epi_add = b"".join(ChannelEpilogue(0, 1 << 20, 20).pack() for _ in range(16))
        epi_mul = b"".join(ChannelEpilogue(0, 1 << 20, 20).pack() for _ in range(16))
        epi_blob = epi_add + epi_mul
        l_add = LayerDesc(
            op_type=int(OpType.ELEMWISE_ADD),
            in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            in_h=1, in_w=4, in_c=16, out_h=1, out_w=4, out_c=16,
            in_arena_off=64, in2_arena_off=192, out_arena_off=256,
            epilogue_pkg_off=0, clamp_min=-128, clamp_max=127,
        )
        l_mul = LayerDesc(
            op_type=int(OpType.ELEMWISE_MUL),
            in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            in_h=1, in_w=4, in_c=16, out_h=1, out_w=4, out_c=16,
            in_arena_off=64, in2_arena_off=192, out_arena_off=320,
            epilogue_pkg_off=len(epi_add), clamp_min=-128, clamp_max=127,
        )
        bindings = [
            PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8), arena_offset=64,  byte_size=64, name="x0"),
            PackageIOBinding(direction=IO_DIR_INPUT,  dtype=int(DType.INT8), arena_offset=192, byte_size=64, name="x1"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=256, byte_size=64, name="y_add"),
            PackageIOBinding(direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), arena_offset=320, byte_size=64, name="y_mul"),
        ]
        base_multi = _assemble_pkg(
            layers=[l_add, l_mul], weights_blob=b"", epilogue_blob=epi_blob, arena_bytes=512,
            input_offset=64, input_bytes=64, output_offset=256, output_bytes=64, hw_cfg=hw_cfg,
        )
        pkg_multi = self._pkg_with_bindings(base_multi, bindings)
        emu_multi = GoldenTileEmulator(pkg_multi, hw_config=hw_cfg)

        m_pkg_buf = AlignedBuffer(len(pkg_multi), pkg_multi)
        m_arena_buf = AlignedBuffer(512)
        m_ctx = CContext()
        self.assertEqual(
            self.lib.litenpu_init(ctypes.byref(m_ctx), m_pkg_buf.addr, len(pkg_multi), m_arena_buf.addr, 512),
            LITENPU_OK,
        )

        x0 = rng.integers(-10, 11, size=(1, 4, 16), dtype=np.int8)
        x1 = rng.integers(-10, 11, size=(1, 4, 16), dtype=np.int8)
        ref_multi = emu_multi.run_multi({"x0": x0, "x1": x1})

        for shift0, shift1 in ((-1, -1), (-3, -4), (-17, 1)):
            ctypes.memset(m_arena_buf.addr, 0x3C, 512)
            src0 = m_arena_buf.addr + 64 + shift0
            src1 = m_arena_buf.addr + 192 + shift1
            ctypes.memmove(src0, x0.tobytes(), 64)
            ctypes.memmove(src1, x1.tobytes(), 64)
            y0_buf = AlignedBuffer(64)
            y1_buf = AlignedBuffer(64)
            in_ptrs = (ctypes.c_void_p * 2)(src0, src1)
            out_ptrs = (ctypes.c_void_p * 2)(y0_buf.addr, y1_buf.addr)
            rc_m = self.lib.litenpu_run_multi(ctypes.byref(m_ctx), 2, in_ptrs, 2, out_ptrs)
            self.assertEqual(rc_m, LITENPU_OK, f"multi shift=({shift0},{shift1}) failed rc={rc_m}")
            np.testing.assert_array_equal(
                np.frombuffer(y0_buf.read_bytes(64), dtype=np.int8),
                ref_multi["y_add"].reshape(-1),
            )
            np.testing.assert_array_equal(
                np.frombuffer(y1_buf.read_bytes(64), dtype=np.int8),
                ref_multi["y_mul"].reshape(-1),
            )


if __name__ == "__main__":
    unittest.main()
