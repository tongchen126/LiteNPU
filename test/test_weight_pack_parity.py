#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-26 C weight/epilogue packer parity against compiler packing rules.

Compiles ``driver/common/litenpu_weight_pack.c`` with strict freestanding C99 flags into a
shared probe under the relative build tree and exercises the public packer APIs through
``ctypes``:

* ``litenpu_pack_weights_w4`` vs ``common.pack_weights_w4_to_tiles`` across INT4/UINT4,
  element and packed-nibble input, multiple tile geometries (double-K and 1x-K modes),
  N/K padding (``n=1,7,16,33``, ``k=1,7,16,33,64``), group sizes in ``{16,32,64,128}``
  (validated as multiples of ``tile_k``), group-header padding, combined
  ``(g_mult_u10 | (g_wzp_s6 << 10))`` header words, and non-group per-channel raw
  weight-ZP K-tail padding (via the optional ``group_params_ng`` per-channel raw-ZP array
  when ``group_size == 0``, matching compiler ``w_zp_raw``);
* ``litenpu_pack_weights_i8`` / ``litenpu_pack_weights_u8`` vs
  ``compiler.lowering.pack_weights_nhwc_to_tiles``;
* ``litenpu_pack_dwconv_weights_i8`` vs ``compiler.lowering.pack_depthwise_weights_to_tiles``
  (unpadded channels with asymmetric shifted ZP, and padded channels with zero shifted ZP;
  the compiler currently zero-fills padded channel lanes regardless of ``w_zp_raw``, while
  the C packer fills ``w_zp_shifted`` -- C padding contract is verified separately);
* ``litenpu_pack_epilogue`` vs ``common.ChannelEpilogue`` records (per-channel and
  per-tensor, including N-tail zero padding); and
* ``litenpu_quantize_multiplier_f32`` vs ``common.quantize_multiplier``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu import common  # noqa: E402
from litenpu.common import (  # noqa: E402
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
    pack_int4_nibbles,
    pack_weights_w4_to_tiles,
)
from litenpu.compiler.lowering import (  # noqa: E402
    pack_depthwise_weights_to_tiles,
    pack_weights_nhwc_to_tiles,
)


def _parse_error_codes() -> dict[str, int]:
    header = (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_hw_regs.h").read_text(
        encoding="utf-8"
    )
    pattern = re.compile(r"#define\s+(LITENPU_(?:OK|ERR_[A-Z0-9_]+))\s+\(?(-?\d+)\)?")
    return {m.group(1): int(m.group(2)) for m in pattern.finditer(header)}


_ERR = _parse_error_codes()
LP_OK = _ERR["LITENPU_OK"]
LP_ERR_NULL_PTR = _ERR["LITENPU_ERR_NULL_PTR"]
LP_ERR_INVALID_ARG = _ERR["LITENPU_ERR_INVALID_ARG"]
LP_ERR_BOUNDS = _ERR["LITENPU_ERR_BOUNDS"]


class CCoreCaps(ctypes.Structure):
    _fields_ = [
        ("core_id", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint8),
        ("simd_k", ctypes.c_uint8),
        ("lanes_n", ctypes.c_uint8),
        ("dma_bytes", ctypes.c_uint8),
        ("tile_m", ctypes.c_uint8),
        ("tile_n", ctypes.c_uint8),
        ("tile_k", ctypes.c_uint8),
        ("num_engines", ctypes.c_uint8),
        ("dtype_mask", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint8),
        ("phys_addr_bits", ctypes.c_uint8),
        ("cmdq_fifo_depth", ctypes.c_uint8),
        ("max_ring_order", ctypes.c_uint8),
        ("onchip_kb", ctypes.c_uint32),
        ("onchip_bytes", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("dma_phys_offset", ctypes.c_uint64),
    ]


class WeightPackCLib:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        lib = self.lib
        cptr = ctypes.POINTER(CCoreCaps)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i8p = ctypes.POINTER(ctypes.c_int8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        u32 = ctypes.c_uint32
        u64 = ctypes.c_uint64

        lib.litenpu_quantize_multiplier_f32.argtypes = [
            ctypes.c_float, i32p, u8p,
        ]
        lib.litenpu_quantize_multiplier_f32.restype = ctypes.c_int

        lib.litenpu_packed_weights_i8_bytes.argtypes = [cptr, u32, u32]
        lib.litenpu_packed_weights_i8_bytes.restype = u64
        lib.litenpu_packed_weights_u8_bytes.argtypes = [cptr, u32, u32]
        lib.litenpu_packed_weights_u8_bytes.restype = u64
        lib.litenpu_packed_weights_w4_bytes.argtypes = [cptr, u32, u32, u32]
        lib.litenpu_packed_weights_w4_bytes.restype = u64
        lib.litenpu_packed_dwconv_weights_bytes.argtypes = [cptr, u32, u32, u32]
        lib.litenpu_packed_dwconv_weights_bytes.restype = u64
        lib.litenpu_packed_epilogue_bytes.argtypes = [cptr, u32, ctypes.c_bool]
        lib.litenpu_packed_epilogue_bytes.restype = u64

        lib.litenpu_pack_weights_i8.argtypes = [
            cptr, ctypes.c_void_p, u32, u32, ctypes.c_void_p, u64, i32p,
        ]
        lib.litenpu_pack_weights_i8.restype = ctypes.c_int
        lib.litenpu_pack_weights_u8.argtypes = [
            cptr, ctypes.c_void_p, u32, u32, ctypes.c_uint8,
            ctypes.c_void_p, u64, i32p,
        ]
        lib.litenpu_pack_weights_u8.restype = ctypes.c_int
        lib.litenpu_pack_weights_w4.argtypes = [
            cptr, ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool,
            u32, u32, u32, u16p, ctypes.c_void_p, u64,
        ]
        lib.litenpu_pack_weights_w4.restype = ctypes.c_int
        lib.litenpu_pack_dwconv_weights_i8.argtypes = [
            cptr, ctypes.c_void_p, u32, u32, u32, ctypes.c_int8,
            ctypes.c_void_p, u64,
        ]
        lib.litenpu_pack_dwconv_weights_i8.restype = ctypes.c_int
        lib.litenpu_pack_epilogue.argtypes = [
            cptr, i32p, i32p, u8p, i8p, u32, ctypes.c_bool,
            ctypes.c_void_p, u64,
        ]
        lib.litenpu_pack_epilogue.restype = ctypes.c_int


def _find_cc() -> list[str]:
    raw = os.environ.get("CC", "").strip()
    if raw:
        argv = shlex.split(raw)
        if argv and shutil.which(argv[0]):
            return argv
    for candidate in ("gcc", "cc", "clang"):
        path = shutil.which(candidate)
        if path:
            return [path]
    raise AssertionError("host C compiler (gcc/cc/clang) is required for weight-pack parity")


def _caps_for(cfg: HardwareConfig) -> CCoreCaps:
    caps = CCoreCaps()
    caps.core_id = 0
    caps.abi_version = 3
    caps.simd_k = int(cfg.simd_k)
    caps.lanes_n = int(cfg.lanes_n)
    caps.dma_bytes = int(cfg.dma_bus_width) // 8
    caps.tile_m = int(cfg.tile_m)
    caps.tile_n = int(cfg.tile_n)
    caps.tile_k = int(cfg.tile_k)
    caps.num_engines = int(cfg.num_engines)
    return caps


def _in_buf(data: bytes):
    arr = (ctypes.c_uint8 * max(1, len(data)))()
    if data:
        ctypes.memmove(arr, data, len(data))
    return arr


def _out_buf(size: int):
    return (ctypes.c_uint8 * max(1, int(size)))()


def _u16_array(values) -> tuple[ctypes.Array, int]:
    flat = np.ascontiguousarray(np.asarray(values, dtype="<u2")).reshape(-1)
    arr = (ctypes.c_uint16 * max(1, int(flat.size)))()
    if flat.size:
        ctypes.memmove(arr, flat.tobytes(), flat.nbytes)
    return arr, int(flat.size)


def _ptr(arr):
    return ctypes.cast(arr, ctypes.c_void_p)


class _WeightPackParityBase(unittest.TestCase):
    cc_path: Path
    lib_path: Path
    lib: WeightPackCLib
    work: Path

    _CONFIGS: dict[str, dict[str, int]] = {
        "16x16_l8_dma16": dict(tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128),
        "16x32_l16_dma16": dict(tile_n=16, tile_k=32, simd_k=8, lanes_n=16, dma_bus_width=128),
        "32x16_l8_dma16": dict(tile_n=32, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128),
        "16x16_l16_dma32": dict(tile_n=16, tile_k=16, simd_k=8, lanes_n=16, dma_bus_width=256),
        "16x16_l8_dma8_1xk": dict(tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=64),
        "8x16_l8_dma32_hdrpad": dict(tile_n=8, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=256),
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P5", "RT2_WP")
        cls.work.mkdir(parents=True, exist_ok=True)
        cc_argv = _find_cc()
        src = _REPO_ROOT / "driver" / "common" / "litenpu_weight_pack.c"
        inc_public = _REPO_ROOT / "driver" / "include"
        inc_internal = inc_public / "internal"
        for required in (src, inc_internal / "litenpu_cmd_builder.h",
                         inc_internal / "litenpu_hw_regs.h"):
            if not required.is_file():
                raise AssertionError(f"required C header/source missing: {required.relative_to(_REPO_ROOT)}")
        cls.lib_path = cls.work / "liblitenpu_weight_pack_rt2.so"
        cmd = [
            *cc_argv, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-O1", "-fPIC", "-shared",
            f"-I{inc_public}", f"-I{inc_internal}",
            str(src), "-o", str(cls.lib_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"failed to compile litenpu_weight_pack.c strict probe:\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        cls.lib = WeightPackCLib(cls.lib_path)
        cls.cfg_cache = {
            name: HardwareConfig(features=HWFeature.FULL, **kwargs)
            for name, kwargs in cls._CONFIGS.items()
        }
        cls.caps_cache = {
            name: _caps_for(cfg) for name, cfg in cls.cfg_cache.items()
        }

    @classmethod
    def cfg(cls, name: str) -> HardwareConfig:
        return cls.cfg_cache[name]

    @classmethod
    def caps(cls, name: str) -> CCoreCaps:
        return cls.caps_cache[name]

    # C API wrappers ---------------------------------------------------------------------------------

    def c_pack_w4(
        self,
        cfg_name: str,
        w_src,
        *,
        packed: bool,
        is_uint4: bool,
        n: int,
        k: int,
        group_size: int = 0,
        group_params=None,
        dst_cap: int | None = None,
    ) -> tuple[int, bytes, int]:
        data = np.ascontiguousarray(w_src).tobytes() if isinstance(w_src, np.ndarray) else bytes(w_src)
        caps = self.caps(cfg_name)
        need = int(self.lib.lib.litenpu_packed_weights_w4_bytes(
            ctypes.byref(caps), n, k, group_size))
        if dst_cap is None:
            cap = need
        else:
            cap = int(dst_cap)
        src = _in_buf(data)
        dst = _out_buf(max(1, need))
        gp_ptr = None
        gp_keep = None
        if group_params is not None:
            gp_keep, gp_len = _u16_array(group_params)
            if gp_len > 0:
                gp_ptr = ctypes.cast(gp_keep, ctypes.POINTER(ctypes.c_uint16))
        rc = int(self.lib.lib.litenpu_pack_weights_w4(
            ctypes.byref(caps), _ptr(src), bool(packed), bool(is_uint4),
            n, k, group_size, gp_ptr, _ptr(dst), cap,
        ))
        return rc, bytes(dst)[:cap], need

    def c_pack_i8(self, cfg_name: str, w: np.ndarray) -> tuple[int, bytes, int, list[int]]:
        w = np.ascontiguousarray(w)
        n, k = (int(w.shape[0]), int(w.shape[1]))
        caps = self.caps(cfg_name)
        need = int(self.lib.lib.litenpu_packed_weights_i8_bytes(
            ctypes.byref(caps), n, k))
        dst = _out_buf(need)
        src = _in_buf(w.tobytes())
        col_sum = (ctypes.c_int32 * max(1, n))()
        rc = int(self.lib.lib.litenpu_pack_weights_i8(
            ctypes.byref(caps), _ptr(src), n, k, _ptr(dst), need,
            ctypes.cast(col_sum, ctypes.POINTER(ctypes.c_int32)),
        ))
        return rc, bytes(dst)[:need], need, [int(col_sum[i]) for i in range(n)]

    def c_pack_u8(
        self, cfg_name: str, w: np.ndarray, w_zp_u8: int,
    ) -> tuple[int, bytes, int, list[int]]:
        w = np.ascontiguousarray(w)
        n, k = (int(w.shape[0]), int(w.shape[1]))
        caps = self.caps(cfg_name)
        need = int(self.lib.lib.litenpu_packed_weights_u8_bytes(
            ctypes.byref(caps), n, k))
        dst = _out_buf(need)
        src = _in_buf(w.tobytes())
        col_sum = (ctypes.c_int32 * max(1, n))()
        rc = int(self.lib.lib.litenpu_pack_weights_u8(
            ctypes.byref(caps), _ptr(src), n, k, int(w_zp_u8), _ptr(dst), need,
            ctypes.cast(col_sum, ctypes.POINTER(ctypes.c_int32)),
        ))
        return rc, bytes(dst)[:need], need, [int(col_sum[i]) for i in range(n)]

    def c_pack_dwconv(
        self, cfg_name: str, w_i8: np.ndarray, kh: int, kw: int, w_zp_shifted: int,
    ) -> tuple[int, bytes, int]:
        w = np.ascontiguousarray(w_i8)
        channels = int(w.shape[0])
        caps = self.caps(cfg_name)
        need = int(self.lib.lib.litenpu_packed_dwconv_weights_bytes(
            ctypes.byref(caps), channels, kh, kw))
        dst = _out_buf(need)
        src = _in_buf(w.tobytes())
        rc = int(self.lib.lib.litenpu_pack_dwconv_weights_i8(
            ctypes.byref(caps), _ptr(src), channels, kh, kw,
            ctypes.c_int8(int(w_zp_shifted)), _ptr(dst), need,
        ))
        return rc, bytes(dst)[:need], need

    def c_pack_epilogue(
        self,
        cfg_name: str,
        *,
        eb: np.ndarray | None,
        mu: np.ndarray,
        rs: np.ndarray,
        wz: np.ndarray | None,
        n_channels: int,
        per_channel: bool,
    ) -> tuple[int, bytes, int]:
        caps = self.caps(cfg_name)
        need = int(self.lib.lib.litenpu_packed_epilogue_bytes(
            ctypes.byref(caps), n_channels, per_channel))
        dst = _out_buf(need)
        mu_c = np.ascontiguousarray(mu, dtype=np.int32)
        rs_c = np.ascontiguousarray(rs, dtype=np.uint8)
        eb_c = None if eb is None else np.ascontiguousarray(eb, dtype=np.int32)
        wz_c = None if wz is None else np.ascontiguousarray(wz, dtype=np.int8)
        eb_ptr = None if eb_c is None else ctypes.cast(
            eb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.POINTER(ctypes.c_int32)
        )
        wz_ptr = None if wz_c is None else ctypes.cast(
            wz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.POINTER(ctypes.c_int8)
        )
        rc = int(self.lib.lib.litenpu_pack_epilogue(
            ctypes.byref(caps),
            eb_ptr,
            ctypes.cast(mu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(rs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.POINTER(ctypes.c_uint8)),
            wz_ptr,
            n_channels, bool(per_channel), _ptr(dst), need,
        ))
        return rc, bytes(dst)[:need], need


class TestWeightPackParity(_WeightPackParityBase):
    def test_00_probe_compiled_strictly_under_build_dir(self) -> None:
        self.assertTrue(self.lib_path.is_file())
        self.assertEqual(self.lib_path.parent, self.work)
        self.assertEqual(ctypes.sizeof(CCoreCaps), 56)

    def test_01_w4_matrix_parity(self) -> None:
        rng = np.random.default_rng(20261216)
        n_values = (1, 7, 16, 33)
        k_values = (1, 7, 16, 33, 64)
        checked = 0
        for cfg_name in self._CONFIGS:
            cfg = self.cfg(cfg_name)
            tn, tk = int(cfg.tile_n), int(cfg.tile_k)
            valid_groups = [gs for gs in (16, 32, 64, 128) if gs % tk == 0]
            for is_uint4 in (False, True):
                dtype = np.uint8 if is_uint4 else np.int8
                for n in n_values:
                    for k in k_values:
                        if is_uint4:
                            w = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
                        else:
                            w = rng.integers(-8, 8, size=(n, k), dtype=np.int8)
                        packed_src = pack_int4_nibbles(w, is_uint4=is_uint4)
                        for packed in (False, True):
                            src = packed_src if packed else w
                            ctx = f"cfg={cfg_name} dtype={'u4' if is_uint4 else 'i4'} " \
                                  f"n={n} k={k} packed={packed}"
                            # Non-group neutral-nibble K-tail padding.
                            rc, cb, need = self.c_pack_w4(
                                cfg_name, src, packed=packed, is_uint4=is_uint4,
                                n=n, k=k, group_size=0,
                            )
                            pb, py_npad, py_kpad = pack_weights_w4_to_tiles(
                                w, cfg, is_uint4=is_uint4, w_zp_raw=None, group_size=0)
                            self.assertEqual(py_npad, common.align_up(n, tn), msg=ctx)
                            self.assertEqual(py_kpad, common.align_up(k, tk), msg=ctx)
                            self.assertEqual(rc, LP_OK, msg=f"{ctx} group=0 rc")
                            self.assertEqual(need, len(pb), msg=f"{ctx} group=0 need")
                            self.assertEqual(cb, pb, msg=f"{ctx} group=0 bytes")
                            checked += 1

                            for gs in valid_groups:
                                kp = common.align_up(k, tk)
                                num_groups = (kp + gs - 1) // gs
                                gm = rng.integers(0, 1024, size=(n, num_groups), dtype=np.uint16)
                                gm[0, 0] = 0
                                gm[-1, -1] = 1023
                                gz = rng.integers(-32, 32, size=(n, num_groups), dtype=np.int8)
                                gz[0, 0] = -32
                                gz[-1, -1] = 31
                                gp_words = (
                                    (gm.astype(np.uint32) & 0x03FF)
                                    | ((gz.astype(np.int32) & 0x3F) << 10)
                                ).astype("<u2")
                                rc, cb, need = self.c_pack_w4(
                                    cfg_name, src, packed=packed, is_uint4=is_uint4,
                                    n=n, k=k, group_size=gs, group_params=gp_words,
                                )
                                pb, _, py_kpad = pack_weights_w4_to_tiles(
                                    w, cfg, is_uint4=is_uint4, group_size=gs,
                                    g_mult_ng=gm, g_wzp_ng=gz,
                                )
                                gctx = f"{ctx} group={gs}"
                                self.assertEqual(py_kpad, common.align_up(k, tk), msg=gctx)
                                self.assertEqual(rc, LP_OK, msg=f"{gctx} rc")
                                self.assertEqual(need, len(pb), msg=f"{gctx} need")
                                self.assertEqual(cb, pb, msg=f"{gctx} bytes")
                                checked += 1
        self.assertGreater(checked, 2000)

    def test_02_w4_non_group_w_zp_raw_tail_parity(self) -> None:
        """Compiler ``w_zp_raw`` K-tail padding matches C optional per-channel raw-ZP array."""
        rng = np.random.default_rng(4242)
        checked = 0
        for cfg_name in ("16x16_l8_dma16", "16x32_l16_dma16", "16x16_l16_dma32"):
            cfg = self.cfg(cfg_name)
            for is_uint4 in (False, True):
                for n, k in ((1, 7), (7, 33), (16, 1), (33, 7)):
                    if is_uint4:
                        w = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
                        zp_raw = rng.integers(0, 16, size=(n,), dtype=np.int16)
                    else:
                        w = rng.integers(-8, 8, size=(n, k), dtype=np.int8)
                        zp_raw = rng.integers(-8, 8, size=(n,), dtype=np.int16)
                    zp_words = (zp_raw.astype(np.int32) & 0xFFFF).astype("<u2")
                    for packed in (False, True):
                        src = pack_int4_nibbles(w, is_uint4=is_uint4) if packed else w
                        rc, cb, need = self.c_pack_w4(
                            cfg_name, src, packed=packed, is_uint4=is_uint4,
                            n=n, k=k, group_size=0, group_params=zp_words,
                        )
                        pb, _, _ = pack_weights_w4_to_tiles(
                            w, cfg, is_uint4=is_uint4, w_zp_raw=zp_raw, group_size=0)
                        ctx = f"cfg={cfg_name} dtype={'u4' if is_uint4 else 'i4'} " \
                              f"n={n} k={k} packed={packed}"
                        self.assertEqual(rc, LP_OK, msg=ctx)
                        self.assertEqual(need, len(pb), msg=ctx)
                        self.assertEqual(cb, pb, msg=ctx)
                        checked += 1
                    # Neutral defaults (INT4 0, UINT4 8) match compiler's omitted w_zp_raw path.
                    neutral = 8 if is_uint4 else 0
                    pb_def, _, _ = pack_weights_w4_to_tiles(
                        w, cfg, is_uint4=is_uint4,
                        w_zp_raw=np.full((n,), neutral, dtype=np.int16), group_size=0)
                    pb_none, _, _ = pack_weights_w4_to_tiles(
                        w, cfg, is_uint4=is_uint4, w_zp_raw=None, group_size=0)
                    self.assertEqual(pb_def, pb_none)
        self.assertGreater(checked, 40)

    def test_03_w4_validation_and_error_parity(self) -> None:
        cfg_name = "16x16_l8_dma16"
        caps = self.caps(cfg_name)
        rng = np.random.default_rng(11)
        w_i4 = rng.integers(-8, 8, size=(7, 33), dtype=np.int8)
        w_u4 = rng.integers(0, 16, size=(7, 33), dtype=np.uint8)

        # Invalid group sizes / tile_k incompatibilities rejected by both sides.
        for cfg_n, gs in (("16x16_l8_dma16", 24), ("16x16_l8_dma16", 8),
                          ("16x32_l16_dma16", 16), ("16x16_l8_dma16", 256)):
            caps_n = self.caps(cfg_n)
            self.assertEqual(int(self.lib.lib.litenpu_packed_weights_w4_bytes(
                ctypes.byref(caps_n), 7, 33, gs)), 0)
            rc, _, _ = self.c_pack_w4(
                cfg_n, w_i4, packed=False, is_uint4=False, n=7, k=33,
                group_size=gs, group_params=np.zeros((7, 1), dtype=np.uint16),
            )
            self.assertEqual(rc, LP_ERR_INVALID_ARG)
            with self.assertRaises(ValueError):
                pack_weights_w4_to_tiles(
                    w_i4, self.cfg(cfg_n), is_uint4=False, group_size=gs,
                    g_mult_ng=np.zeros((7, 1), dtype=np.uint16),
                )

        # NULL group_params when GROUP_QUANT is requested.
        rc, _, _ = self.c_pack_w4(
            cfg_name, w_i4, packed=False, is_uint4=False, n=7, k=33,
            group_size=16, group_params=None,
        )
        self.assertEqual(rc, LP_ERR_NULL_PTR)

        # Out-of-range element values.
        bad_i4 = w_i4.copy()
        bad_i4[0, 0] = 8
        rc, _, _ = self.c_pack_w4(cfg_name, bad_i4, packed=False, is_uint4=False, n=7, k=33)
        self.assertEqual(rc, LP_ERR_INVALID_ARG)
        with self.assertRaises(ValueError):
            pack_weights_w4_to_tiles(bad_i4, self.cfg(cfg_name), is_uint4=False)
        bad_u4 = w_u4.copy()
        bad_u4[0, 0] = 16
        rc, _, _ = self.c_pack_w4(cfg_name, bad_u4, packed=False, is_uint4=True, n=7, k=33)
        self.assertEqual(rc, LP_ERR_INVALID_ARG)
        with self.assertRaises(ValueError):
            pack_weights_w4_to_tiles(bad_u4, self.cfg(cfg_name), is_uint4=True)

        # Insufficient destination capacity / NULL pointer checks.
        need = int(self.lib.lib.litenpu_packed_weights_w4_bytes(
            ctypes.byref(caps), 7, 33, 0))
        self.assertGreater(need, 0)
        rc, _, _ = self.c_pack_w4(
            cfg_name, w_i4, packed=False, is_uint4=False, n=7, k=33,
            dst_cap=need - 1,
        )
        self.assertEqual(rc, LP_ERR_BOUNDS)
        dst = _out_buf(need)
        rc = int(self.lib.lib.litenpu_pack_weights_w4(
            ctypes.byref(caps), None, False, False, 7, 33, 0, None, _ptr(dst), need))
        self.assertEqual(rc, LP_ERR_NULL_PTR)
        src = _in_buf(w_i4.tobytes())
        rc = int(self.lib.lib.litenpu_pack_weights_w4(
            ctypes.byref(caps), _ptr(src), False, False, 7, 33, 0, None, None, need))
        self.assertEqual(rc, LP_ERR_NULL_PTR)

    def test_04_i8_parity(self) -> None:
        rng = np.random.default_rng(101)
        for cfg_name in ("16x16_l8_dma16", "16x32_l16_dma16",
                         "32x16_l8_dma16", "16x16_l8_dma8_1xk"):
            cfg = self.cfg(cfg_name)
            tn, tk, sk = int(cfg.tile_n), int(cfg.tile_k), int(cfg.simd_k)
            for n, k in ((1, 1), (7, 7), (16, 16), (17, 5), (33, 33), (7, 64)):
                w = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
                py_packed, py_npad, py_kpad = pack_weights_nhwc_to_tiles(
                    w, tile_n=tn, tile_k=tk, simd_k=sk)
                pb = np.ascontiguousarray(py_packed).tobytes()
                rc, cb, need, col_sum = self.c_pack_i8(cfg_name, w)
                ctx = f"i8 cfg={cfg_name} n={n} k={k}"
                self.assertEqual(rc, LP_OK, msg=ctx)
                self.assertEqual(py_npad, common.align_up(n, tn), msg=ctx)
                self.assertEqual(py_kpad, common.align_up(k, tk), msg=ctx)
                self.assertEqual(need, len(pb), msg=ctx)
                self.assertEqual(cb, pb, msg=ctx)
                self.assertEqual(col_sum, [int(v) for v in w.astype(np.int32).sum(axis=1)],
                                 msg=f"{ctx} col_sum")

    def test_05_u8_parity_raw_layout(self) -> None:
        """C U8 packer stores raw UINT8 bytes / raw ZP byte (matching compiler + HW XOR-on-load)."""
        rng = np.random.default_rng(202)
        for cfg_name in ("16x16_l8_dma16", "16x32_l16_dma16",
                         "32x16_l8_dma16", "16x16_l8_dma8_1xk"):
            cfg = self.cfg(cfg_name)
            tn, tk, sk = int(cfg.tile_n), int(cfg.tile_k), int(cfg.simd_k)
            for w_zp_u8 in (0, 17, 128, 255):
                for n, k in ((1, 1), (1, 7), (7, 33), (17, 5), (33, 33)):
                    w_u8 = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
                    py_packed, _, _ = pack_weights_nhwc_to_tiles(
                        w_u8.view(np.int8), tile_n=tn, tile_k=tk, simd_k=sk,
                        w_zp_raw=np.full((n,), w_zp_u8, dtype=np.uint8),
                    )
                    pb = np.ascontiguousarray(py_packed).tobytes()
                    rc, cb, need, col_sum = self.c_pack_u8(cfg_name, w_u8, w_zp_u8)
                    ctx = f"u8 cfg={cfg_name} zp={w_zp_u8} n={n} k={k}"
                    self.assertEqual(rc, LP_OK, msg=ctx)
                    self.assertEqual(need, len(pb), msg=ctx)
                    self.assertEqual(cb, pb, msg=ctx)
                    expected_sum = w_u8.astype(np.int32).sum(axis=1) - 128 * k
                    self.assertEqual(col_sum, [int(v) for v in expected_sum],
                                     msg=f"{ctx} col_sum_shifted")

    def test_06_dwconv_parity_and_padding_contract(self) -> None:
        rng = np.random.default_rng(303)
        for cfg_name in ("16x16_l8_dma16", "32x16_l8_dma16", "16x16_l16_dma32"):
            cfg = self.cfg(cfg_name)
            tn = int(cfg.tile_n)
            dma_bytes = int(cfg.dma_bus_width) // 8
            for kh, kw in ((3, 3), (1, 2), (5, 5)):
                taps = kh * kw
                # Unpadded channels: asymmetric shifted ZP never enters padding lanes, so
                # compiler bytes match C exactly for both INT8 values and raw UINT8 bytes.
                for channels in (tn, 2 * tn):
                    w_i8 = rng.integers(-128, 128, size=(channels, taps), dtype=np.int8)
                    for wzp in (0, -5, 7):
                        pb, py_npad = pack_depthwise_weights_to_tiles(
                            w_i8, kh, kw, tn, w_zp_raw=None)
                        pb_bytes = np.ascontiguousarray(pb).tobytes()
                        rc, cb, need = self.c_pack_dwconv(
                            cfg_name, w_i8, kh, kw, wzp)
                        ctx = f"dw cfg={cfg_name} {kh}x{kw} c={channels} wzp={wzp}"
                        self.assertEqual(rc, LP_OK, msg=ctx)
                        self.assertEqual(py_npad, common.align_up(channels, tn), msg=ctx)
                        exp_need = common.align_up(len(pb_bytes), dma_bytes)
                        self.assertEqual(need, exp_need, msg=ctx)
                        self.assertEqual(
                            cb,
                            pb_bytes + b"\x00" * (exp_need - len(pb_bytes)),
                            msg=ctx,
                        )

                # Padded channels: compiler zero-fills padding (and ignores w_zp_raw); with
                # zero shifted ZP C's padding matches compiler byte-for-byte.
                for channels in (1, 7, tn + 1, tn + 17):
                    w_i8 = rng.integers(-128, 128, size=(channels, taps), dtype=np.int8)
                    pb, py_npad = pack_depthwise_weights_to_tiles(
                        w_i8, kh, kw, tn, w_zp_raw=None)
                    pb_bytes = np.ascontiguousarray(pb).tobytes()
                    rc, cb, need = self.c_pack_dwconv(cfg_name, w_i8, kh, kw, 0)
                    ctx = f"dw-pad cfg={cfg_name} {kh}x{kw} c={channels}"
                    self.assertEqual(rc, LP_OK, msg=ctx)
                    self.assertEqual(py_npad, common.align_up(channels, tn), msg=ctx)
                    self.assertEqual(need, common.align_up(len(pb_bytes), dma_bytes), msg=ctx)
                    self.assertGreaterEqual(need, len(pb_bytes), msg=ctx)
                    self.assertEqual(cb[:len(pb_bytes)], pb_bytes, msg=ctx)
                    self.assertEqual(cb[len(pb_bytes):], b"\x00" * (need - len(pb_bytes)), msg=ctx)

                # C padding contract: padded channel lanes are filled with `w_zp_shifted`.
                channels = tn + 1
                w_i8 = rng.integers(-128, 128, size=(channels, taps), dtype=np.int8)
                wzp = -5
                rc, cb, need = self.c_pack_dwconv(cfg_name, w_i8, kh, kw, wzp)
                n_pad = common.align_up(channels, tn)
                expected = np.zeros((n_pad // tn, taps, tn), dtype=np.int8)
                for nt_idx in range(n_pad // tn):
                    for tap_i in range(taps):
                        for nl in range(tn):
                            c = nt_idx * tn + nl
                            expected[nt_idx, tap_i, nl] = (
                                w_i8[c, tap_i] if c < channels else wzp
                            )
                exp_bytes = expected.tobytes()
                exp_padded = exp_bytes + b"\x00" * (
                    common.align_up(len(exp_bytes), dma_bytes) - len(exp_bytes))
                self.assertEqual(rc, LP_OK)
                self.assertEqual(cb, exp_padded)

    def test_07_epilogue_parity(self) -> None:
        rng = np.random.default_rng(404)
        for cfg_name in ("16x16_l8_dma16", "16x16_l16_dma32", "8x16_l8_dma32_hdrpad"):
            cfg = self.cfg(cfg_name)
            tn = int(cfg.tile_n)
            dma_bytes = int(cfg.dma_bus_width) // 8
            for per_channel in (True, False):
                for n_channels in (1, 7, tn, tn + 1, tn + 17):
                    count = n_channels if per_channel else 1
                    eb = rng.integers(-2**31, 2**31 - 1, size=max(count, n_channels),
                                      dtype=np.int32)
                    mu = rng.integers(-2**31, 2**31 - 1, size=max(count, 1), dtype=np.int32)
                    rs = rng.integers(0, 256, size=max(count, 1), dtype=np.uint8)
                    wz = rng.integers(-128, 128, size=max(count, n_channels), dtype=np.int8)
                    rc, cb, need = self.c_pack_epilogue(
                        cfg_name, eb=eb, mu=mu, rs=rs, wz=wz,
                        n_channels=n_channels, per_channel=per_channel,
                    )
                    ctx = f"epi cfg={cfg_name} per_ch={per_channel} n={n_channels}"
                    recs = b"".join(
                        common.ChannelEpilogue(
                            int(eb[i]), int(mu[i]), int(rs[i]), int(wz[i])).pack()
                        for i in range(count)
                    )
                    n_recs = common.align_up(n_channels, tn) if per_channel else tn
                    raw_len = n_recs * common.ChannelEpilogue.SIZE_BYTES
                    expected = recs + b"\x00" * (raw_len - len(recs))
                    exp_need = common.align_up(raw_len, dma_bytes)
                    self.assertEqual(rc, LP_OK, msg=ctx)
                    self.assertEqual(need, exp_need, msg=ctx)
                    self.assertEqual(cb, expected + b"\x00" * (exp_need - len(expected)),
                                     msg=ctx)

                # Optional NULL effective_bias / w_zp pointers default to zero.
                n_channels = 7
                count = n_channels if per_channel else 1
                mu = rng.integers(-2**31, 2**31 - 1, size=max(count, 1), dtype=np.int32)
                rs = rng.integers(0, 256, size=max(count, 1), dtype=np.uint8)
                rc, cb, need = self.c_pack_epilogue(
                    cfg_name, eb=None, mu=mu, rs=rs, wz=None,
                    n_channels=n_channels, per_channel=per_channel,
                )
                recs = b"".join(
                    common.ChannelEpilogue(0, int(mu[i]), int(rs[i]), 0).pack()
                    for i in range(count)
                )
                n_recs = common.align_up(n_channels, tn) if per_channel else tn
                raw_len = n_recs * common.ChannelEpilogue.SIZE_BYTES
                exp_need = common.align_up(raw_len, dma_bytes)
                self.assertEqual(rc, LP_OK)
                self.assertEqual(need, exp_need)
                self.assertEqual(cb, recs + b"\x00" * (exp_need - len(recs)))

    def test_08_quantize_multiplier_parity(self) -> None:
        rng = np.random.default_rng(505)
        vals = [0.0, -0.0, 1.0, 0.5, 0.25, 1e-30, 1e-45, 3.0e-1, 0.04321]
        vals.extend(float(v) for v in np.exp2(rng.uniform(-40, 30, 128)).astype(np.float32))
        vals.extend(float(v) for v in rng.uniform(0.0, 10.0, 128).astype(np.float32))
        lib = self.lib.lib
        for value in vals:
            vf = np.float32(value)
            pm, pr = common.quantize_multiplier(float(vf))
            cm = ctypes.c_int32()
            cr = ctypes.c_uint8()
            rc = int(lib.litenpu_quantize_multiplier_f32(
                ctypes.c_float(float(vf)), ctypes.byref(cm), ctypes.byref(cr)))
            self.assertEqual(rc, LP_OK, msg=f"quant {vf!r}")
            self.assertEqual((int(pm), int(pr)), (int(cm.value), int(cr.value)),
                             msg=f"quant {vf!r}")
        for bad in (-1.0, float("nan"), float("inf")):
            cm = ctypes.c_int32()
            cr = ctypes.c_uint8()
            rc = int(lib.litenpu_quantize_multiplier_f32(
                ctypes.c_float(bad), ctypes.byref(cm), ctypes.byref(cr)))
            self.assertEqual(rc, LP_ERR_INVALID_ARG, msg=f"quant bad {bad!r}")


if __name__ == "__main__":
    unittest.main()
