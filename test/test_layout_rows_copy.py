#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 5 pure layout row-copy primitive tests.

Covers the two freestanding row copy helpers declared in
``driver/include/internal/litenpu_layout.h`` and implemented in
``driver/common/litenpu_layout.c`` (with approved primitive helper module
``driver/common/litenpu_layout_f32.c`` and private helpers in
``driver/common/litenpu_layout_view.c``):

* ``lp_layout_copy_rows_compact`` - dense or padded source rows compacted to
  contiguous destination rows (forward/backward safe in-place operation);
* ``lp_layout_copy_rows_pad`` - source rows copied into padded destination rows
  with deterministic trailing pad byte fill.

The C implementation is compiled from the repository tree into a small shared
library under the mandated relative ``build/`` directory and exercised through
``ctypes``.  Expected bytes are computed by an independent simple Python
reference in this test file.  Error codes are loaded from the contract spec.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402

_SPEC = json.loads((_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))
_ERR = _SPEC["errors"]
LP_OK = int(_ERR["OK"])
LP_ERR_NULL_PTR = int(_ERR["NULL_PTR"])
LP_ERR_BOUNDS = int(_ERR["BOUNDS"])
LP_ERR_INVALID_ARG = int(_ERR["INVALID_ARG"])

_PTR_BITS = 8 * ctypes.sizeof(ctypes.c_void_p)
_PTR_MAX = (1 << _PTR_BITS) - 1
_U32_MAX = 0xFFFFFFFF
_RANDOM_SEED = 0x5EED
_RANDOM_CASES = 48
_ADDR_GUARD_OFFSET = 8
_OVERFLOW_ROW_BYTES = 16


# Independent Python Reference --------------------------------------------------------------


def ref_copy_rows_compact(
    src_full: bytes,
    src_off: int,
    src_stride: int,
    dst_init: bytes,
    dst_off: int,
    rows: int,
    row_bytes: int,
) -> bytes:
    out = bytearray(dst_init)
    for row in range(rows):
        s = src_off + row * src_stride
        d = dst_off + row * row_bytes
        out[d:d + row_bytes] = src_full[s:s + row_bytes]
    return bytes(out)


def ref_copy_rows_pad(
    src_full: bytes,
    src_off: int,
    src_stride: int,
    dst_init: bytes,
    dst_off: int,
    dst_stride: int,
    rows: int,
    row_bytes: int,
    pad_byte: int,
) -> bytes:
    out = bytearray(dst_init)
    pad = bytes([pad_byte & 0xFF]) * (dst_stride - row_bytes)
    for row in range(rows):
        s = src_off + row * src_stride
        d = dst_off + row * dst_stride
        out[d:d + row_bytes] = src_full[s:s + row_bytes]
        out[d + row_bytes:d + dst_stride] = pad
    return bytes(out)


def pattern(length: int, seed: int = 0x5A) -> bytes:
    return bytes(((idx * 37 + seed + (idx >> 2) * 11) & 0xFF) for idx in range(length))


# C ctypes Binding --------------------------------------------------------------------------


class RowsCopyCLib:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        vp = ctypes.c_void_p
        u32 = ctypes.c_uint32
        lib = self.lib

        lib.lp_layout_copy_rows_compact.argtypes = [vp, u32, vp, u32, u32]
        lib.lp_layout_copy_rows_compact.restype = ctypes.c_int
        lib.lp_layout_copy_rows_pad.argtypes = [
            vp, u32, vp, u32, u32, u32, ctypes.c_uint8,
        ]
        lib.lp_layout_copy_rows_pad.restype = ctypes.c_int


def _ptr(addr: int | None):
    return None if addr is None else ctypes.c_void_p(addr)


def _array(data: bytes):
    arr = (ctypes.c_uint8 * max(1, len(data)))()
    if data:
        ctypes.memmove(arr, data, len(data))
    return arr


def _addr(arr) -> int:
    return int(ctypes.addressof(arr))


def _bytes(arr, length: int) -> bytes:
    return bytes(arr)[:length]


# Test Suite --------------------------------------------------------------------------------


class TestLayoutRowsCopy(unittest.TestCase):
    lib: RowsCopyCLib = None  # type: ignore[assignment]

    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P5", "TEST_LAYOUT_ROWS")
        cls.work.mkdir(parents=True, exist_ok=True)
        cc = os.environ.get("CC", "").strip()
        resolved = shutil.which(cc) if cc else None
        if resolved is None:
            for candidate in ("gcc", "cc", "clang"):
                resolved = shutil.which(candidate)
                if resolved:
                    break
        if not resolved:
            raise AssertionError("host C compiler unavailable (required for layout rows copy test)")
        cls.cc = resolved

        src = _REPO_ROOT / "driver" / "common" / "litenpu_layout.c"
        f32_src = _REPO_ROOT / "driver" / "common" / "litenpu_layout_f32.c"
        helper_src = _REPO_ROOT / "driver" / "common" / "litenpu_layout_view.c"
        inc_public = _REPO_ROOT / "driver" / "include"
        inc_internal = inc_public / "internal"
        for required in (
            src,
            f32_src,
            helper_src,
            inc_internal / "litenpu_layout.h",
            inc_internal / "litenpu_layout_view.h",
            inc_internal / "litenpu_plan.h",
            inc_internal / "litenpu_plan_contract_gen.h",
        ):
            if not required.is_file():
                raise AssertionError(
                    f"required C layout source/header missing: {required.relative_to(_REPO_ROOT)}"
                )

        lib_path = cls.work / "liblitenpu_layout_rows_p5.so"
        cmd = [
            cls.cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fPIC",
            "-shared",
            f"-I{inc_public}",
            f"-I{inc_internal}",
            str(src),
            str(f32_src),
            str(helper_src),
            "-o",
            str(lib_path),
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
                f"failed to compile litenpu_layout.c probe:\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        if not lib_path.is_file():
            raise AssertionError("shared layout probe library was not created")
        cls.lib_path = lib_path
        cls.lib = RowsCopyCLib(lib_path)

    # C wrappers -----------------------------------------------------------------------------

    def call_compact(
        self,
        src_addr: int | None,
        src_stride: int,
        dst_addr: int | None,
        rows: int,
        row_bytes: int,
    ) -> int:
        return int(
            self.lib.lib.lp_layout_copy_rows_compact(
                _ptr(src_addr), src_stride, _ptr(dst_addr), rows, row_bytes
            )
        )

    def call_pad(
        self,
        src_addr: int | None,
        src_stride: int,
        dst_addr: int | None,
        dst_stride: int,
        rows: int,
        row_bytes: int,
        pad_byte: int,
    ) -> int:
        return int(
            self.lib.lib.lp_layout_copy_rows_pad(
                _ptr(src_addr), src_stride, _ptr(dst_addr),
                dst_stride, rows, row_bytes, pad_byte,
            )
        )

    def run_compact(
        self,
        src_bytes: bytes,
        src_off: int,
        src_stride: int,
        dst_init: bytes,
        dst_off: int,
        rows: int,
        row_bytes: int,
    ) -> tuple[int, bytes, bytes]:
        src_arr = _array(src_bytes)
        dst_arr = _array(dst_init)
        rc = self.call_compact(
            _addr(src_arr) + src_off,
            src_stride,
            _addr(dst_arr) + dst_off,
            rows,
            row_bytes,
        )
        return rc, _bytes(dst_arr, len(dst_init)), _bytes(src_arr, len(src_bytes))

    def run_pad(
        self,
        src_bytes: bytes,
        src_off: int,
        src_stride: int,
        dst_init: bytes,
        dst_off: int,
        dst_stride: int,
        rows: int,
        row_bytes: int,
        pad_byte: int,
    ) -> tuple[int, bytes, bytes]:
        src_arr = _array(src_bytes)
        dst_arr = _array(dst_init)
        rc = self.call_pad(
            _addr(src_arr) + src_off,
            src_stride,
            _addr(dst_arr) + dst_off,
            dst_stride,
            rows,
            row_bytes,
            pad_byte,
        )
        return rc, _bytes(dst_arr, len(dst_init)), _bytes(src_arr, len(src_bytes))

    def run_compact_inplace(
        self,
        initial: bytes,
        src_off: int,
        src_stride: int,
        dst_off: int,
        rows: int,
        row_bytes: int,
    ) -> tuple[int, bytes]:
        buf = _array(initial)
        rc = self.call_compact(
            _addr(buf) + src_off,
            src_stride,
            _addr(buf) + dst_off,
            rows,
            row_bytes,
        )
        return rc, _bytes(buf, len(initial))

    def run_pad_inplace(
        self,
        initial: bytes,
        src_off: int,
        src_stride: int,
        dst_off: int,
        dst_stride: int,
        rows: int,
        row_bytes: int,
        pad_byte: int,
    ) -> tuple[int, bytes]:
        buf = _array(initial)
        rc = self.call_pad(
            _addr(buf) + src_off,
            src_stride,
            _addr(buf) + dst_off,
            dst_stride,
            rows,
            row_bytes,
            pad_byte,
        )
        return rc, _bytes(buf, len(initial))

    # Tests ----------------------------------------------------------------------------------

    def test_00_probe_library_under_build_dir(self) -> None:
        self.assertTrue(self.lib_path.is_file())
        self.assertEqual(self.lib_path.parent, self.work)
        self.assertEqual(self.work, get_build_dir("refactor", "P5", "TEST_LAYOUT_ROWS"))

    def test_01_compact_dense_and_strided_rows(self) -> None:
        cases = [
            ("dense_rows", 4, 5, 5, 0, 3),
            ("padded_source_rows", 3, 4, 9, 0, 2),
            ("single_padded_row", 1, 7, 11, 0, 1),
            ("multiple_trailing_stride_gaps", 5, 3, 8, 2, 4),
        ]
        for name, rows, row_bytes, src_stride, src_off, dst_off in cases:
            with self.subTest(case=name):
                src_len = src_off + (rows - 1) * src_stride + row_bytes
                src_bytes = pattern(src_len, seed=0x31 + rows)
                dst_logical = rows * row_bytes
                dst_init = pattern(dst_off + dst_logical + 5, seed=0x77 + row_bytes)
                rc, got, src_after = self.run_compact(
                    src_bytes, src_off, src_stride, dst_init, dst_off, rows, row_bytes
                )
                expected = ref_copy_rows_compact(
                    src_bytes, src_off, src_stride, dst_init, dst_off, rows, row_bytes
                )
                self.assertEqual(rc, LP_OK)
                self.assertEqual(got, expected)
                self.assertEqual(src_after, src_bytes)
                # Destination guard bytes before and after the logical rows are untouched.
                self.assertEqual(got[:dst_off], dst_init[:dst_off])
                self.assertEqual(got[dst_off + dst_logical:], dst_init[dst_off + dst_logical:])

    def test_02_compact_overlaps_forward_and_backward(self) -> None:
        cases = [
            (
                "forward_inplace_compaction_same_base",
                pattern(30, seed=0x11),
                0, 7, 0, 4, 3,
            ),
            (
                "forward_dense_shift_left",
                pattern(24, seed=0x22),
                3, 4, 0, 4, 4,
            ),
            (
                "backward_dense_shift_right",
                pattern(24, seed=0x33),
                0, 4, 2, 4, 4,
            ),
            (
                "backward_padded_source_shift_right",
                pattern(18, seed=0x44),
                0, 4, 4, 3, 2,
            ),
        ]
        for name, initial, src_off, src_stride, dst_off, rows, row_bytes in cases:
            with self.subTest(case=name):
                rc, got = self.run_compact_inplace(
                    initial, src_off, src_stride, dst_off, rows, row_bytes
                )
                expected = ref_copy_rows_compact(
                    initial, src_off, src_stride, initial, dst_off, rows, row_bytes
                )
                self.assertEqual(rc, LP_OK)
                self.assertEqual(got, expected)

    def test_03_compact_error_cases(self) -> None:
        src_init = pattern(48, seed=0x51)
        dst_init = pattern(48, seed=0x52)
        src_arr = _array(src_init)
        dst_arr = _array(dst_init)
        src_addr = _addr(src_arr)
        dst_addr = _addr(dst_arr)

        error_cases = [
            ("null_src", (None, 4, dst_addr, 2, 4), LP_ERR_NULL_PTR),
            ("null_dst", (src_addr, 4, None, 2, 4), LP_ERR_NULL_PTR),
            ("zero_rows", (src_addr, 4, dst_addr, 0, 4), LP_ERR_INVALID_ARG),
            ("zero_row_bytes", (src_addr, 4, dst_addr, 2, 0), LP_ERR_INVALID_ARG),
            ("zero_rows_and_row_bytes", (src_addr, 4, dst_addr, 0, 0), LP_ERR_INVALID_ARG),
            ("source_stride_below_row_bytes", (src_addr, 3, dst_addr, 2, 4), LP_ERR_INVALID_ARG),
            (
                "source_span_overflow_small_row",
                (src_addr, _U32_MAX, dst_addr, _U32_MAX, 1),
                LP_ERR_BOUNDS,
            ),
            (
                "source_span_overflow_large_row",
                (src_addr, _U32_MAX, dst_addr, _U32_MAX, _U32_MAX),
                LP_ERR_BOUNDS,
            ),
            (
                "source_address_overflow",
                (_PTR_MAX - _ADDR_GUARD_OFFSET, _OVERFLOW_ROW_BYTES,
                 dst_addr, 1, _OVERFLOW_ROW_BYTES),
                LP_ERR_BOUNDS,
            ),
            (
                "dest_address_overflow",
                (src_addr, _OVERFLOW_ROW_BYTES,
                 _PTR_MAX - _ADDR_GUARD_OFFSET, 1, _OVERFLOW_ROW_BYTES),
                LP_ERR_BOUNDS,
            ),
        ]
        for name, args, expected_rc in error_cases:
            with self.subTest(case=name):
                self.assertEqual(self.call_compact(*args), expected_rc)
        # Validation failures must not touch destination bytes.
        self.assertEqual(_bytes(dst_arr, len(dst_init)), dst_init)

        # Ambiguous overlap: row 1 destination is above source, row 2 destination is below.
        overlap_init = pattern(32, seed=0x53)
        overlap_arr = _array(overlap_init)
        rc = self.call_compact(_addr(overlap_arr), 8, _addr(overlap_arr) + 6, 3, 4)
        self.assertEqual(rc, LP_ERR_INVALID_ARG)
        self.assertEqual(_bytes(overlap_arr, len(overlap_init)), overlap_init)

    def test_04_pad_dense_and_padded_input_zero_and_constant_pad(self) -> None:
        cases = [
            ("dense_to_padded_zero", 4, 5, 5, 9, 0, 0, 3),
            ("dense_to_padded_constant", 3, 4, 4, 8, 0, 0x7E, 2),
            ("padded_source_to_padded", 5, 3, 7, 6, 0, 0xA5, 4),
            ("equal_stride_no_pad_bytes", 3, 4, 4, 4, 0, 0xCC, 1),
        ]
        for name, rows, row_bytes, src_stride, dst_stride, src_off, pad_byte, dst_off in cases:
            with self.subTest(case=name):
                src_len = src_off + (rows - 1) * src_stride + row_bytes
                src_bytes = pattern(src_len, seed=0x61 + dst_stride)
                dst_logical = rows * dst_stride
                suffix = 6
                dst_init = pattern(dst_off + dst_logical + suffix, seed=0x91 + row_bytes)
                rc, got, src_after = self.run_pad(
                    src_bytes,
                    src_off,
                    src_stride,
                    dst_init,
                    dst_off,
                    dst_stride,
                    rows,
                    row_bytes,
                    pad_byte,
                )
                expected = ref_copy_rows_pad(
                    src_bytes,
                    src_off,
                    src_stride,
                    dst_init,
                    dst_off,
                    dst_stride,
                    rows,
                    row_bytes,
                    pad_byte,
                )
                self.assertEqual(rc, LP_OK)
                self.assertEqual(got, expected)
                self.assertEqual(src_after, src_bytes)
                self.assertEqual(got[:dst_off], dst_init[:dst_off])
                self.assertEqual(got[dst_off + dst_logical:], dst_init[dst_off + dst_logical:])
                for row in range(rows):
                    d = dst_off + row * dst_stride
                    self.assertEqual(
                        got[d + row_bytes:d + dst_stride],
                        bytes([pad_byte]) * (dst_stride - row_bytes),
                    )

    def test_05_pad_overlaps_forward_backward_and_same_stride(self) -> None:
        cases = [
            (
                "forward_overlap_compacting_stride",
                pattern(22, seed=0x71),
                0, 8, 0, 4, 3, 2, 0xCC,
            ),
            (
                "backward_overlap_expanding_stride",
                pattern(30, seed=0x72),
                0, 4, 0, 8, 3, 4, 0x3C,
            ),
            (
                "backward_overlap_shifted_destination",
                pattern(26, seed=0x73),
                0, 4, 4, 6, 3, 4, 0x99,
            ),
            (
                "same_base_same_stride_padding_fill",
                pattern(19, seed=0x74),
                0, 5, 0, 5, 3, 3, 0xE7,
            ),
        ]
        for name, initial, src_off, src_stride, dst_off, dst_stride, rows, row_bytes, pad_byte in cases:
            with self.subTest(case=name):
                rc, got = self.run_pad_inplace(
                    initial,
                    src_off,
                    src_stride,
                    dst_off,
                    dst_stride,
                    rows,
                    row_bytes,
                    pad_byte,
                )
                expected = ref_copy_rows_pad(
                    initial,
                    src_off,
                    src_stride,
                    initial,
                    dst_off,
                    dst_stride,
                    rows,
                    row_bytes,
                    pad_byte,
                )
                self.assertEqual(rc, LP_OK)
                self.assertEqual(got, expected)

    def test_06_pad_error_cases(self) -> None:
        src_init = pattern(48, seed=0x81)
        dst_init = pattern(48, seed=0x82)
        src_arr = _array(src_init)
        dst_arr = _array(dst_init)
        src_addr = _addr(src_arr)
        dst_addr = _addr(dst_arr)
        pad_byte = 0x5C

        error_cases = [
            ("null_src", (None, 4, dst_addr, 6, 2, 4, pad_byte), LP_ERR_NULL_PTR),
            ("null_dst", (src_addr, 4, None, 6, 2, 4, pad_byte), LP_ERR_NULL_PTR),
            ("zero_rows", (src_addr, 4, dst_addr, 6, 0, 4, pad_byte), LP_ERR_INVALID_ARG),
            ("zero_row_bytes", (src_addr, 4, dst_addr, 6, 2, 0, pad_byte), LP_ERR_INVALID_ARG),
            (
                "source_stride_below_row_bytes",
                (src_addr, 3, dst_addr, 6, 2, 4, pad_byte),
                LP_ERR_INVALID_ARG,
            ),
            (
                "dest_stride_below_row_bytes",
                (src_addr, 4, dst_addr, 3, 2, 4, pad_byte),
                LP_ERR_INVALID_ARG,
            ),
            (
                "source_span_overflow",
                (src_addr, _U32_MAX, dst_addr, 1, _U32_MAX, 1, pad_byte),
                LP_ERR_BOUNDS,
            ),
            (
                "dest_span_overflow",
                (src_addr, 1, dst_addr, _U32_MAX, _U32_MAX, 1, pad_byte),
                LP_ERR_BOUNDS,
            ),
            (
                "source_address_overflow",
                (_PTR_MAX - _ADDR_GUARD_OFFSET, _OVERFLOW_ROW_BYTES, dst_addr,
                 _OVERFLOW_ROW_BYTES, 1, _OVERFLOW_ROW_BYTES, pad_byte),
                LP_ERR_BOUNDS,
            ),
            (
                "dest_address_overflow",
                (src_addr, _OVERFLOW_ROW_BYTES, _PTR_MAX - _ADDR_GUARD_OFFSET,
                 _OVERFLOW_ROW_BYTES, 1, _OVERFLOW_ROW_BYTES, pad_byte),
                LP_ERR_BOUNDS,
            ),
        ]
        for name, args, expected_rc in error_cases:
            with self.subTest(case=name):
                self.assertEqual(self.call_pad(*args), expected_rc)
        self.assertEqual(_bytes(dst_arr, len(dst_init)), dst_init)

        # Ambiguous overlap: row 1 destination is above source, row 2 destination is below.
        overlap_init = pattern(32, seed=0x83)
        overlap_arr = _array(overlap_init)
        rc = self.call_pad(
            _addr(overlap_arr), 8,
            _addr(overlap_arr) + 6, 4,
            3, 2, pad_byte,
        )
        self.assertEqual(rc, LP_ERR_INVALID_ARG)
        self.assertEqual(_bytes(overlap_arr, len(overlap_init)), overlap_init)

    def test_07_random_reference_parity(self) -> None:
        rng = random.Random(_RANDOM_SEED)
        for case_idx in range(_RANDOM_CASES):
            rows = rng.randint(1, 6)
            row_bytes = rng.randint(1, 9)
            src_stride = row_bytes + rng.randint(0, 7)
            src_len = (rows - 1) * src_stride + row_bytes
            src_bytes = bytes(rng.randrange(256) for _ in range(src_len))
            prefix = rng.randint(0, 4)
            suffix = rng.randint(0, 6)
            dst_off = prefix

            compact_init = bytes(
                rng.randrange(256) for _ in range(prefix + rows * row_bytes + suffix)
            )
            rc, got, src_after = self.run_compact(
                src_bytes, 0, src_stride, compact_init, dst_off, rows, row_bytes
            )
            expected = ref_copy_rows_compact(
                src_bytes, 0, src_stride, compact_init, dst_off, rows, row_bytes
            )
            with self.subTest(case=case_idx, op="compact", rows=rows,
                              row_bytes=row_bytes, src_stride=src_stride):
                self.assertEqual(rc, LP_OK)
                self.assertEqual(got, expected)
                self.assertEqual(src_after, src_bytes)

            dst_stride = row_bytes + rng.randint(0, 7)
            pad_byte = rng.randrange(256)
            pad_suffix = rng.randint(0, 6)
            pad_init = bytes(
                rng.randrange(256)
                for _ in range(prefix + rows * dst_stride + pad_suffix)
            )
            rc, got, src_after = self.run_pad(
                src_bytes, 0, src_stride, pad_init, dst_off,
                dst_stride, rows, row_bytes, pad_byte,
            )
            expected = ref_copy_rows_pad(
                src_bytes, 0, src_stride, pad_init, dst_off,
                dst_stride, rows, row_bytes, pad_byte,
            )
            with self.subTest(case=case_idx, op="pad", rows=rows,
                              row_bytes=row_bytes, src_stride=src_stride,
                              dst_stride=dst_stride, pad_byte=pad_byte):
                self.assertEqual(rc, LP_OK)
                self.assertEqual(got, expected)
                self.assertEqual(src_after, src_bytes)


if __name__ == "__main__":
    unittest.main()
