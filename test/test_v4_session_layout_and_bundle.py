#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Layout metadata, bundle FP32 coercion, and Phase 5 session layout/cache execution tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import unittest

import numpy as np
from onnx import TensorProto, helper

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    LITENPU_PKG_MAGIC,
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import (
    PackageParseError,
    build_metadata_dict,
    compile_onnx_to_package,
    parse_package,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from deploy.bundle import (
    create_deployment_bundle,
    main as bundle_main,
    _coerce_input_blobs,
    _coerce_input_bytes,
    _coerce_single_input_bytes,
    _extract_io_meta_list,
)
from test.harness import OnnxQDQGraphBuilder


def _find_cc() -> str | None:
    cand = os.environ.get("CC", "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which("gcc")


def _sanitizer_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    """Resolve C source paths listed under `var_name` in `driver/sources.mk`."""
    if not manifest_path.is_file():
        raise AssertionError(f"canonical source manifest missing: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_*]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    paths: list[Path] = []
    seen: set[Path] = set()
    for rel in rels:
        candidates = sorted(manifest_path.parent.glob(rel)) if "*" in rel else [manifest_path.parent / rel]
        for path in candidates:
            if path not in seen:
                seen.add(path)
                paths.append(path)
    if not paths:
        raise AssertionError(f"{var_name} resolved no C sources in canonical driver/sources.mk")
    return paths


class TestV4SessionLayoutAndBundle(unittest.TestCase):
    """Verify compiler/bundle layout metadata, FP32 coercion, and session layout validation."""

    def setUp(self) -> None:
        self._work_root = get_build_dir("refactor", "P5", "MIGRATE_SESSION_LAYOUT", "work")
        self._work_root.mkdir(parents=True, exist_ok=True)

    def test_01_packer_and_bundle_layout_metadata_and_fp32_coercion(self) -> None:
        cfg = HardwareConfig(features=HWFeature.FULL)
        rng = np.random.default_rng(20261)

        # 1. 4D NCHW Conv2D
        b4 = OnnxQDQGraphBuilder("m4_nchw", act_dtype=DType.INT8)
        x4 = b4.qdq("X", "in", 0.03, -4)
        y4 = b4.conv2d(rng, x4, "c0", 4, 8, kh=3, kw=3, pad=1, act="relu")
        m4 = b4.finalize("X", (1, 4, 4, 4), y4, (1, 8, 4, 4))
        c4 = compile_onnx_to_package(m4, hw_config=cfg)
        meta4 = build_metadata_dict(c4.header, c4.lowered, len(c4.pkg_bytes))
        self.assertEqual(meta4["inputs"][0]["layout"], "NCHW")
        self.assertEqual(meta4["inputs"][0]["layout_code"], IO_LAYOUT_NCHW)
        self.assertEqual(meta4["outputs"][0]["layout"], "NCHW")
        self.assertEqual(meta4["outputs"][0]["layout_code"], IO_LAYOUT_NCHW)
        in4_m, out4_m, n4_b = _extract_io_meta_list(c4.pkg_bytes, c4.header, {})
        self.assertEqual(n4_b, 2)
        self.assertEqual(in4_m[0]["layout"], "NCHW")
        self.assertEqual(out4_m[0]["layout_code"], IO_LAYOUT_NCHW)

        x4_fp = rng.uniform(-1.0, 1.0, size=(1, 4, 4, 4)).astype(np.float32)
        exp4 = quantize_input_nchw_to_nhwc(
            x4_fp, c4.lowered.input_scale, c4.lowered.input_zp, DType.INT8, nchw=True, ncl_3d=False,
        ).reshape(-1).tobytes()
        self.assertEqual(_coerce_single_input_bytes(x4_fp, meta4["inputs"][0]), exp4)
        self.assertEqual(_coerce_input_blobs(x4_fp, meta4), [exp4])

        # 2. 3D NCL Conv1D
        b3 = OnnxQDQGraphBuilder("m3_ncl", act_dtype=DType.INT8)
        x3 = b3.qdq("X", "in", 0.03, -4)
        w3_fp = (rng.standard_normal((8, 4, 3)) * 0.15).astype(np.float32)
        sc3_w = np.maximum(np.max(np.abs(w3_fp), axis=(1, 2)) / 110.0, 1e-4).astype(np.float32)
        w3_q  = np.clip(np.rint(w3_fp / sc3_w[:, None, None]), -127, 127).astype(np.int8)
        b3.nodes.append(helper.make_node(
            "DequantizeLinear",
            [b3.const("w3q", w3_q), b3.const("w3s", sc3_w), b3.const("w3z", np.zeros((8,), dtype=np.int8))],
            ["w3dq"],
            axis=0,
        ))
        b3.nodes.append(helper.make_node("Conv", [x3, "w3dq"], ["c1d_r"], strides=[1], pads=[1, 1]))
        y3 = b3.qdq("c1d_r", "out", 0.03, -4)
        m3 = b3.finalize("X", (1, 4, 6), y3, (1, 8, 6))
        c3 = compile_onnx_to_package(m3, hw_config=cfg)
        meta3 = build_metadata_dict(c3.header, c3.lowered, len(c3.pkg_bytes))
        self.assertEqual(meta3["inputs"][0]["layout"], "NCL")
        self.assertEqual(meta3["inputs"][0]["layout_code"], IO_LAYOUT_NCL)
        self.assertEqual(meta3["outputs"][0]["layout"], "NCL")
        self.assertEqual(meta3["outputs"][0]["layout_code"], IO_LAYOUT_NCL)
        in3_m, out3_m, _ = _extract_io_meta_list(c3.pkg_bytes, c3.header, {})
        self.assertEqual(in3_m[0]["layout"], "NCL")
        self.assertEqual(out3_m[0]["layout_code"], IO_LAYOUT_NCL)

        x3_fp = rng.uniform(-1.0, 1.0, size=(1, 4, 6)).astype(np.float32)
        exp3 = quantize_input_nchw_to_nhwc(
            x3_fp, c3.lowered.input_scale, c3.lowered.input_zp, DType.INT8, nchw=False, ncl_3d=True,
        ).reshape(-1).tobytes()
        # Previously 3D NCL used quantize_input_sequence() without transposing (0, 2, 1)!
        self.assertEqual(_coerce_single_input_bytes(x3_fp, meta3["inputs"][0]), exp3)
        self.assertEqual(_coerce_input_bytes(x3_fp, meta3), exp3)
        self.assertEqual(_coerce_input_blobs(x3_fp, meta3), [exp3])

        # 3. 4D RAW sequence/attention tensor [1, H=2, S=4, D=8]
        b_raw4 = OnnxQDQGraphBuilder("m4_raw", act_dtype=DType.INT8)
        xr = b_raw4.qdq("X", "in", 0.03, 0)
        yr = b_raw4.linear(rng, xr, "fc", 8, 8, act="relu")
        m_raw4 = b_raw4.finalize("X", (1, 2, 4, 8), yr, (1, 2, 4, 8))
        c_raw4 = compile_onnx_to_package(m_raw4, hw_config=cfg)
        meta_r4 = build_metadata_dict(c_raw4.header, c_raw4.lowered, len(c_raw4.pkg_bytes))
        self.assertEqual(meta_r4["inputs"][0]["layout"], "RAW")
        self.assertEqual(meta_r4["inputs"][0]["layout_code"], IO_LAYOUT_RAW)
        self.assertEqual(meta_r4["outputs"][0]["layout"], "RAW")
        self.assertEqual(meta_r4["outputs"][0]["layout_code"], IO_LAYOUT_RAW)

        xr_fp = rng.uniform(-1.0, 1.0, size=(1, 2, 4, 8)).astype(np.float32)
        exp_r4 = quantize_input_sequence(
            xr_fp, c_raw4.lowered.input_scale, c_raw4.lowered.input_zp, DType.INT8,
        ).reshape(-1).tobytes()
        # Previously 4D RAW fell into quantize_input_nchw_to_nhwc(..., nchw=True) and scrambled axes!
        self.assertEqual(_coerce_single_input_bytes(xr_fp, meta_r4["inputs"][0]), exp_r4)
        self.assertEqual(_coerce_input_bytes(xr_fp, meta_r4), exp_r4)
        self.assertEqual(_coerce_input_blobs(xr_fp, meta_r4), [exp_r4])

        # 4. v6 LCP2 IO records always carry declared layout/prepack metadata
        #    (`include_io_bindings` is accepted only for call compatibility).
        self.assertTrue(bool(in4_m[0]["prepack_kind"]))
        self.assertEqual(in4_m[0]["prepack_kind_name"], "CH_PAD_NHWC")
        self.assertEqual(in4_m[0]["logical_channels"], 4)
        self.assertEqual(in4_m[0]["padded_channels"], 16)
        self.assertEqual(in4_m[0]["byte_size"], 4 * 4 * 4)
        self.assertEqual(in4_m[0]["storage_bytes"], 4 * 4 * 16)
        self.assertEqual(in4_m[0]["prepack_pad_value"], 0xFC)  # input zp = -4
        self.assertFalse(in4_m[0].get("layout_synthesized", False))
        self.assertEqual(meta4["schema"], "litenpu_v6_package_metadata_v1")
        self.assertEqual(meta4["abi_version"], 6)
        self.assertEqual(len(meta4["io_records"]), 2)
        self.assertEqual(meta4["constants_header"]["magic"], int(pp.CONSTANTS_MAGIC))
        self.assertEqual(meta4["constants_header"]["version"], 2)
        self.assertEqual(
            build_metadata_dict(c4.header, c4.lowered, len(c4.pkg_bytes)),
            meta4,
        )

        c4_force = compile_onnx_to_package(m4, hw_config=cfg, include_io_bindings=False)
        self.assertEqual(c4_force.header.num_io_bindings, 2)
        self.assertEqual(c4_force.header.num_io_bindings, c4.header.num_io_bindings)
        self.assertEqual(c4_force.pkg_bytes, c4.pkg_bytes)
        in4_f, out4_f, n4_f = _extract_io_meta_list(c4_force.pkg_bytes, c4_force.header, {})
        self.assertEqual(n4_f, 2)
        self.assertEqual(in4_f[0]["layout"], "NCHW")
        self.assertEqual(out4_f[0]["layout_code"], IO_LAYOUT_NCHW)

        parsed4 = parse_package(c4_force.pkg_bytes, hw_config=cfg)
        self.assertNotIsInstance(parsed4, tuple)
        self.assertEqual(parsed4.header.abi_version, 6)
        self.assertEqual(parsed4.header.magic, int(LITENPU_PKG_MAGIC))
        self.assertEqual(parsed4.plan_header.num_io, 2)
        self.assertEqual(parsed4.plan_header.num_inputs, 1)
        self.assertEqual(parsed4.plan_header.num_outputs, 1)
        chdr4 = pp.unpack_constants_header(parsed4.constants)
        self.assertEqual(chdr4.magic, int(pp.CONSTANTS_MAGIC))
        self.assertEqual(chdr4.version, 2)
        self.assertEqual(chdr4.record_count, len(parsed4.steps))
        self.assertEqual(chdr4.op_records_size, chdr4.record_count * 128)
        regions4 = pp.split_constants_regions(parsed4.constants)
        io_rec4 = pp.unpack_v6_io_records(regions4["io_records"])
        self.assertEqual(len(io_rec4), 2)
        self.assertEqual(chdr4.io_records_offset % 64, 0)
        self.assertEqual(chdr4.io_records_size, 2 * 64)
        in_rec4, out_rec4 = io_rec4
        self.assertEqual(in_rec4.direction, IO_DIR_INPUT)
        self.assertEqual(in_rec4.layout, IO_LAYOUT_NCHW)
        self.assertEqual(in_rec4.name, "X")
        self.assertEqual(in_rec4.dtype, int(DType.INT8))
        self.assertEqual(in_rec4.zp, -4)
        self.assertEqual(in_rec4.byte_size, 64)
        self.assertEqual(in_rec4.row_stride_bytes, 16)
        self.assertEqual(in_rec4.prepack_kind, IO_PREPACK_CH_PAD_NHWC)
        self.assertEqual(in_rec4.prepack_pad_value, 0xFC)
        self.assertEqual(out_rec4.direction, IO_DIR_OUTPUT)
        self.assertEqual(out_rec4.layout, IO_LAYOUT_NCHW)
        self.assertEqual(out_rec4.prepack_kind, IO_PREPACK_NONE)
        self.assertEqual(out_rec4.byte_size, 128)

        # v4/v5 packages are rejected deterministically before payload parsing (no acceptance fixture).
        for abi in (4, 5):
            with self.subTest(legacy_abi=abi):
                bad = bytearray(c4_force.pkg_bytes)
                struct.pack_into("<I", bad, 4, abi)
                bad[-1] ^= 0xFF
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(bytes(bad))
                self.assertEqual(cm.exception.code, -4)
                self.assertEqual(cm.exception.code_name, "BAD_ABI")

    def test_02_session_invalid_layout_and_baremetal_zero_flag_asan_ubsan(self) -> None:
        cc = _find_cc()
        self.assertIsNotNone(cc, "Host C compiler (CC / gcc) required")
        assert cc is not None

        # Match mock backend default core geometry (tile 16/16/16, simd 8, lanes 8,
        # 128-bit DMA, 64 KiB on-chip arena) for v6 package geometry validation.
        cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=65536)
        rng = np.random.default_rng(20262)
        b = OnnxQDQGraphBuilder("sym_4x4x4_conv", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -4)
        y = b.conv2d(rng, x, "c0", 4, 4, kh=3, kw=3, pad=1, act="relu")
        model = b.finalize("X", (1, 4, 4, 4), y, (1, 4, 4, 4))
        comp = compile_onnx_to_package(model, hw_config=cfg)

        in_binding = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_INPUT)
        out_binding = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_OUTPUT)
        in_shape = (
            int(in_binding.shape0), int(in_binding.shape1),
            int(in_binding.shape2), int(in_binding.shape3),
        )
        out_c, out_h, out_w = (
            int(out_binding.shape1), int(out_binding.shape2), int(out_binding.shape3),
        )
        in_bytes = int(in_binding.byte_size)
        out_bytes = int(out_binding.byte_size)

        # Deterministic input/output fixture bytes (0-ULP independent v6 emulator oracle).
        fixture_rng = np.random.default_rng(20265)
        q_a_nchw = fixture_rng.integers(-128, 128, size=in_shape, dtype=np.int8)
        q_b_nchw = fixture_rng.integers(-128, 128, size=in_shape, dtype=np.int8)
        fp32_nchw = fixture_rng.uniform(-1.0, 1.0, size=in_shape).astype(np.float32)
        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg)

        def _nhwc_q(q_nchw: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(q_nchw.transpose(0, 2, 3, 1))

        def _raw_output(q_nchw: np.ndarray) -> np.ndarray:
            raw = np.asarray(emu.run(_nhwc_q(q_nchw)), dtype=np.int8).reshape(-1)
            self.assertEqual(raw.size, out_bytes)
            return raw

        def _nchw_output(raw_nhwc: np.ndarray) -> np.ndarray:
            return raw_nhwc.reshape(out_h, out_w, out_c).transpose(2, 0, 1).reshape(-1)

        raw_a = _raw_output(q_a_nchw)
        raw_b = _raw_output(q_b_nchw)
        out_nchw_a = _nchw_output(raw_a)
        out_nchw_b = _nchw_output(raw_b)

        in_scale = np.float32(comp.lowered.input_scale)
        in_zp = int(comp.lowered.input_zp)
        q_fp32_nchw = np.clip(
            np.rint(fp32_nchw.astype(np.float32) / in_scale) + np.float32(in_zp),
            -128, 127,
        ).astype(np.int8)
        raw_fp32 = _raw_output(q_fp32_nchw)
        out_scale = np.float32(comp.lowered.output_scale)
        out_zp = int(comp.lowered.output_zp)
        out_fp32_nhwc = (
            (raw_fp32.astype(np.int32) - out_zp).astype(np.float32) * out_scale
        )
        out_fp32_nchw = out_fp32_nhwc.reshape(out_h, out_w, out_c).transpose(2, 0, 1).reshape(-1)

        work = self._work_root / "c_session_layout_val"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        fixture_dir = work / "fixtures"
        fixture_dir.mkdir()
        pkg_path = fixture_dir / "sym.pkg.bin"
        pkg_path.write_bytes(comp.pkg_bytes)
        fixtures = {
            "input_nchw_i8_a.bin": q_a_nchw.reshape(-1).tobytes(),
            "expected_nchw_i8_a.bin": out_nchw_a.astype(np.int8).tobytes(),
            "input_nchw_i8_b.bin": q_b_nchw.reshape(-1).tobytes(),
            "expected_nchw_i8_b.bin": out_nchw_b.astype(np.int8).tobytes(),
            "input_nhwc_i8_a.bin": _nhwc_q(q_a_nchw).reshape(-1).tobytes(),
            "expected_nhwc_i8_a.bin": raw_a.astype(np.int8).tobytes(),
            "input_fp32_nchw.bin": fp32_nchw.reshape(-1).astype("<f4").tobytes(),
            "expected_fp32_nchw.bin": out_fp32_nchw.astype("<f4").tobytes(),
        }
        for name, payload in fixtures.items():
            (fixture_dir / name).write_bytes(payload)

        harness_c = work / "test_session_layout_val.c"
        harness_c.write_text(
            r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_runner.h"
#include "litenpu_exec_core.h"

/* Named probe constants (no raw magic numbers in probe logic). */
#define PROBE_ARG_COUNT               3
#define PROBE_RESULT_OK               0
#define PROBE_RESULT_FAIL             1
#define PROBE_ZERO                    0u
#define PROBE_ONE                     1u
#define PROBE_TWO                     2u
#define PROBE_FOUR                    4u
#define PROBE_U64_ZERO                0ULL
#define PROBE_PATH_CAP                512u
#define PROBE_REL_CAP                 128u
#define PROBE_MOCK_URI                "mock://?features=0xf&onchip_kb=64"
#define PROBE_ENV_DEVICE_URI          "LITENPU_DEVICE_URI"
#define PROBE_ENV_ALLOW_MOCK          "LITENPU_ALLOW_MOCK_FALLBACK"
#define PROBE_PKG_ABI_OFFSET          4u
#define PROBE_PKG_MAGIC_OFFSET        0u
#define PROBE_BAD_ABI_V4              4u
#define PROBE_BAD_ABI_V5              5u
#define PROBE_BAD_ABI_UNKNOWN         99u
#define PROBE_BAD_MAGIC               0x12345678u
#define PROBE_DIM_N                   1u
#define PROBE_DIM_C                   4u
#define PROBE_DIM_H                   4u
#define PROBE_DIM_W                   4u
#define PROBE_IN_ELEMS                64u
#define PROBE_OUT_ELEMS               64u
#define PROBE_IN_STORAGE_BYTES        256u
#define PROBE_FP32_BYTES              4u
#define PROBE_FP32_IN_BYTES           (PROBE_IN_ELEMS * PROBE_FP32_BYTES)
#define PROBE_FP32_OUT_BYTES          (PROBE_OUT_ELEMS * PROBE_FP32_BYTES)
/* Output staging is quantized bytes only, aligned to 64 B (no trailing FP32 temp). */
#define PROBE_FP32_OUT_STAGING_BYTES  PROBE_OUT_ELEMS
#define PROBE_GUARD_BYTES             64u
#define PROBE_OUT_SENTINEL            0xA5u
#define PROBE_PAD_SENTINEL            0x5Au
#define PROBE_HANDLE_SENTINEL         0x5Au
#define PROBE_STRIDE_N                128u
#define PROBE_STRIDE_C                32u
#define PROBE_STRIDE_H                8u
#define PROBE_STRIDE_W                1u
#define PROBE_STRIDED_SPAN            128u
#define PROBE_POLL_SPIN_LIMIT         100000u
#define PROBE_WAIT_TIMEOUT_MS         1000u
#define PROBE_CACHE_IO_IDX            0u
#define PROBE_CACHE_ENTRIES_FP32      6u
#define PROBE_IN_ZP                   (-4)
#define PROBE_BATCH_ITEMS             2u
#define PROBE_ENV_TRUE                 "1"
#define PROBE_ENV_FALSE                "0"
#define PROBE_ENV_OVERWRITE            PROBE_ONE
#define PROBE_BYTE_MASK                0xFFu
#define PROBE_PREPACK_PAD_BYTE        0xFCu
#define PROBE_REQ_FEATURES_MASK       ((uint32_t)LITENPU_FEAT_FULL)
#define PROBE_FILE_IN_NCHW_A          "input_nchw_i8_a.bin"
#define PROBE_FILE_EXP_NCHW_A         "expected_nchw_i8_a.bin"
#define PROBE_FILE_IN_NCHW_B          "input_nchw_i8_b.bin"
#define PROBE_FILE_EXP_NCHW_B         "expected_nchw_i8_b.bin"
#define PROBE_FILE_IN_NHWC_A          "input_nhwc_i8_a.bin"
#define PROBE_FILE_EXP_NHWC_A         "expected_nhwc_i8_a.bin"
#define PROBE_FILE_IN_FP32            "input_fp32_nchw.bin"
#define PROBE_FILE_EXP_FP32           "expected_fp32_nchw.bin"

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

/* File / Byte Helpers -------------------------------------------------------------------------- */

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    *len_out = (size_t)PROBE_ZERO;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        (void)fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > (size_t)PROBE_ZERO ? (size_t)sz : (size_t)PROBE_ONE);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, (size_t)PROBE_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int probe_path_join(char *dst, size_t cap, const char *dir, const char *rel)
{
    int n;

    if (dst == NULL || dir == NULL || rel == NULL || cap == (size_t)PROBE_ZERO) {
        return PROBE_RESULT_FAIL;
    }
    n = snprintf(dst, cap, "%s/%s", dir, rel);
    if (n <= 0 || (size_t)n >= cap) {
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

static uint8_t *probe_read_fixture(const char *fixdir, const char *name, size_t expected_len)
{
    char path[PROBE_PATH_CAP];
    size_t len = (size_t)PROBE_ZERO;
    uint8_t *buf;

    if (probe_path_join(path, sizeof(path), fixdir, name) != PROBE_RESULT_OK) {
        return NULL;
    }
    buf = probe_read_file(path, &len);
    if (buf == NULL || len != expected_len) {
        free(buf);
        return NULL;
    }
    return buf;
}

static void probe_put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & PROBE_BYTE_MASK);
    p[1] = (uint8_t)((v >> 8) & PROBE_BYTE_MASK);
    p[2] = (uint8_t)((v >> 16) & PROBE_BYTE_MASK);
    p[3] = (uint8_t)((v >> 24) & PROBE_BYTE_MASK);
}

static void probe_fill_sentinel(uint8_t *buf, size_t len)
{
    size_t i;

    for (i = (size_t)PROBE_ZERO; i < len; ++i) {
        buf[i] = (uint8_t)PROBE_OUT_SENTINEL;
    }
}

static uint8_t *probe_alloc_guarded(size_t len)
{
    uint8_t *buf = (uint8_t *)malloc(len + (size_t)PROBE_GUARD_BYTES);
    if (buf == NULL) {
        return NULL;
    }
    probe_fill_sentinel(buf, len + (size_t)PROBE_GUARD_BYTES);
    return buf;
}

static int probe_check_guarded(const uint8_t *buf, const uint8_t *exp, size_t len, const char *tag)
{
    size_t i;

    for (i = (size_t)PROBE_ZERO; i < len; ++i) {
        if (buf[i] != exp[i]) {
            fprintf(stderr, "FAIL %s byte %zu: got 0x%02X expected 0x%02X\n",
                    tag, i, (unsigned)buf[i], (unsigned)exp[i]);
            return PROBE_RESULT_FAIL;
        }
    }
    for (i = len; i < len + (size_t)PROBE_GUARD_BYTES; ++i) {
        if (buf[i] != (uint8_t)PROBE_OUT_SENTINEL) {
            fprintf(stderr, "FAIL %s guard overwritten at +%zu\n",
                    tag, i - len);
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_handle_is_zero(const litenpu_async_handle_t *h)
{
    const uint8_t *p = (const uint8_t *)h;
    size_t i;

    for (i = (size_t)PROBE_ZERO; i < sizeof(*h); ++i) {
        if (p[i] != PROBE_ZERO) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

/* View / Cache Helpers ------------------------------------------------------------------------- */

static void probe_init_i8_nchw_view(litenpu_tensor_view_t *v, int8_t *data)
{
    litenpu_tensor_view_init(v);
    v->data    = data;
    v->dtype   = (uint8_t)LITENPU_DTYPE_INT8;
    v->layout  = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
    v->ndim    = PROBE_FOUR;
    v->shape[0] = (int64_t)PROBE_DIM_N;
    v->shape[1] = (int64_t)PROBE_DIM_C;
    v->shape[2] = (int64_t)PROBE_DIM_H;
    v->shape[3] = (int64_t)PROBE_DIM_W;
}

static void probe_init_i8_nhwc_view(litenpu_tensor_view_t *v, int8_t *data)
{
    litenpu_tensor_view_init(v);
    v->data    = data;
    v->dtype   = (uint8_t)LITENPU_DTYPE_INT8;
    v->layout  = (uint8_t)LITENPU_IO_LAYOUT_NHWC;
    v->ndim    = PROBE_FOUR;
    v->shape[0] = (int64_t)PROBE_DIM_N;
    v->shape[1] = (int64_t)PROBE_DIM_C;
    v->shape[2] = (int64_t)PROBE_DIM_H;
    v->shape[3] = (int64_t)PROBE_DIM_W;
}

static void probe_init_i8_strided_nchw_view(litenpu_tensor_view_t *v, int8_t *data)
{
    probe_init_i8_nchw_view(v, data);
    v->byte_strides[0] = (int64_t)PROBE_STRIDE_N;
    v->byte_strides[1] = (int64_t)PROBE_STRIDE_C;
    v->byte_strides[2] = (int64_t)PROBE_STRIDE_H;
    v->byte_strides[3] = (int64_t)PROBE_STRIDE_W;
}

static void probe_init_fp32_nchw_view(litenpu_tensor_view_t *v, float *data)
{
    litenpu_tensor_view_init(v);
    v->data    = data;
    v->dtype   = (uint8_t)LITENPU_DTYPE_FP32;
    v->layout  = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
    v->ndim    = PROBE_FOUR;
    v->shape[0] = (int64_t)PROBE_DIM_N;
    v->shape[1] = (int64_t)PROBE_DIM_C;
    v->shape[2] = (int64_t)PROBE_DIM_H;
    v->shape[3] = (int64_t)PROBE_DIM_W;
    v->scale       = 0.0f;
    v->zero_point  = 0;
}

static int probe_find_cache_entry(
    litenpu_session_t                     *sess,
    uint8_t                                is_output,
    uint8_t                                layout,
    uint8_t                                dtype,
    litenpu_exec_core_shape_cache_view_t  *out)
{
    const litenpu_exec_core_t *core = litenpu_exec_session_core(sess);
    uint32_t i;

    if (core == NULL || out == NULL) {
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        litenpu_exec_core_shape_cache_view_t e;
        if (!litenpu_exec_core_shape_cache_peek(core, i, &e)) {
            continue;
        }
        if (e.valid && e.is_output == is_output &&
            (int)e.io_idx == (int)PROBE_CACHE_IO_IDX &&
            e.layout == layout && e.dtype == dtype) {
            *out = e;
            return PROBE_RESULT_OK;
        }
    }
    return PROBE_RESULT_FAIL;
}

static uint32_t probe_count_valid_cache_entries(const litenpu_session_t *sess)
{
    return litenpu_exec_core_shape_cache_valid_count(
        litenpu_exec_session_core(sess));
}

static int probe_all_cache_entries_unpinned(const litenpu_session_t *sess)
{
    return litenpu_exec_core_shape_cache_all_unpinned(
        litenpu_exec_session_core(sess)) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static int probe_poll_session_done(
    litenpu_session_t     *sess,
    litenpu_async_handle_t handle)
{
    uint32_t spins = PROBE_ZERO;
    int rc;

    for (;;) {
        rc = litenpu_session_poll(sess, handle);
        if (rc != LITENPU_POLL_PENDING) {
            break;
        }
        spins += PROBE_ONE;
        if (spins >= PROBE_POLL_SPIN_LIMIT) {
            break;
        }
    }
    return rc;
}

int main(int argc, char **argv)
{
    const char *pkg_path;
    const char *fixdir;
    size_t pkg_sz = (size_t)PROBE_ZERO;
    uint8_t *pkg = NULL;
    uint8_t *bad = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_t *bad_model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_session_t *sess_nocache = NULL;
    litenpu_delegate_t *dlg = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_info;
    litenpu_session_cfg_t scfg;
    litenpu_session_cfg_t nocfg;
    litenpu_tensor_view_t inv, outv;
    litenpu_async_handle_t ah;
    litenpu_batch_item_t item;
    litenpu_run_stats_t stats;
    uint8_t *in_a = NULL;
    uint8_t *exp_a = NULL;
    uint8_t *in_b = NULL;
    uint8_t *exp_b = NULL;
    uint8_t *in_nhwc = NULL;
    uint8_t *exp_nhwc = NULL;
    uint8_t *in_fp32 = NULL;
    uint8_t *exp_fp32 = NULL;
    uint8_t *out_buf = NULL;
    uint8_t *out_buf2 = NULL;
    uint8_t *out_buf3 = NULL;
    uint8_t *stride_in = NULL;
    uint8_t *stride_out = NULL;
    uint8_t stride_mask[PROBE_STRIDED_SPAN];
    litenpu_exec_core_shape_cache_view_t cin;
    litenpu_exec_core_shape_cache_view_t cout;
    uint64_t cout_staging = 0ULL;
    uint64_t seq_before = PROBE_U64_ZERO;
    uint32_t storage_bytes = PROBE_ZERO;
    uint32_t n, c, h, w;
    int rc;

    PROBE_CHECK(argc == PROBE_ARG_COUNT, "argument count");
    pkg_path = argv[1];
    fixdir = argv[2];
    pkg = probe_read_file(pkg_path, &pkg_sz);
    PROBE_CHECK(pkg != NULL && pkg_sz > (size_t)PROBE_ZERO, "read package");
    in_a = probe_read_fixture(fixdir, PROBE_FILE_IN_NCHW_A, (size_t)PROBE_IN_ELEMS);
    exp_a = probe_read_fixture(fixdir, PROBE_FILE_EXP_NCHW_A, (size_t)PROBE_OUT_ELEMS);
    in_b = probe_read_fixture(fixdir, PROBE_FILE_IN_NCHW_B, (size_t)PROBE_IN_ELEMS);
    exp_b = probe_read_fixture(fixdir, PROBE_FILE_EXP_NCHW_B, (size_t)PROBE_OUT_ELEMS);
    in_nhwc = probe_read_fixture(fixdir, PROBE_FILE_IN_NHWC_A, (size_t)PROBE_IN_ELEMS);
    exp_nhwc = probe_read_fixture(fixdir, PROBE_FILE_EXP_NHWC_A, (size_t)PROBE_OUT_ELEMS);
    in_fp32 = probe_read_fixture(fixdir, PROBE_FILE_IN_FP32, (size_t)PROBE_FP32_IN_BYTES);
    exp_fp32 = probe_read_fixture(fixdir, PROBE_FILE_EXP_FP32, (size_t)PROBE_FP32_OUT_BYTES);
    PROBE_CHECK(in_a != NULL && exp_a != NULL && in_b != NULL && exp_b != NULL &&
                in_nhwc != NULL && exp_nhwc != NULL && in_fp32 != NULL && exp_fp32 != NULL,
                "read fixtures");
    out_buf = probe_alloc_guarded((size_t)PROBE_OUT_ELEMS);
    out_buf2 = probe_alloc_guarded((size_t)PROBE_OUT_ELEMS);
    out_buf3 = probe_alloc_guarded((size_t)PROBE_FP32_OUT_BYTES);
    stride_in = (uint8_t *)malloc((size_t)PROBE_STRIDED_SPAN);
    stride_out = (uint8_t *)malloc((size_t)PROBE_STRIDED_SPAN + (size_t)PROBE_GUARD_BYTES);
    PROBE_CHECK(out_buf != NULL && out_buf2 != NULL && out_buf3 != NULL &&
                stride_in != NULL && stride_out != NULL, "allocate output buffers");

    /* Verify -DLITENPU_PROFILE_BAREMETAL=0 keeps Linux env var lookup active in delegate init. */
    {
        litenpu_device_t *probe_hw = NULL;
        int has_live_hw = (litenpu_open_uri("npu://", NULL, &probe_hw) == LITENPU_OK &&
                           probe_hw != NULL);
        if (probe_hw != NULL) {
            litenpu_close(probe_hw);
            probe_hw = NULL;
        }
        (void)unsetenv(PROBE_ENV_DEVICE_URI);
        PROBE_CHECK(setenv(PROBE_ENV_ALLOW_MOCK, PROBE_ENV_TRUE, PROBE_ENV_OVERWRITE) == 0,
                    "setenv allow mock");
        rc = litenpu_delegate_init(NULL, pkg, pkg_sz, NULL, &dlg);
        if (!has_live_hw) {
            PROBE_CHECK(rc == LITENPU_OK && dlg != NULL, "delegate init env mock fallback");
        } else {
            PROBE_CHECK((rc == LITENPU_OK && dlg != NULL) ||
                        ((rc == LITENPU_ERR_HW_CAPS_MISMATCH ||
                          rc == LITENPU_ERR_BAD_PACKAGE) && dlg == NULL),
                        "delegate init env mock fallback");
        }
        if (dlg != NULL) {
            litenpu_delegate_destroy(dlg);
            dlg = NULL;
        }
    }

    PROBE_CHECK(setenv(PROBE_ENV_ALLOW_MOCK, PROBE_ENV_FALSE, PROBE_ENV_OVERWRITE) == 0,
                "clear allow mock");
    PROBE_CHECK(setenv(PROBE_ENV_DEVICE_URI, PROBE_MOCK_URI, PROBE_ENV_OVERWRITE) == 0,
                "set env uri");
    rc = litenpu_delegate_init(NULL, pkg, pkg_sz, NULL, &dlg);
    PROBE_CHECK(rc == LITENPU_OK && dlg != NULL, "delegate init env uri");
    litenpu_delegate_destroy(dlg);
    dlg = NULL;
    (void)unsetenv(PROBE_ENV_DEVICE_URI);
    (void)unsetenv(PROBE_ENV_ALLOW_MOCK);

    PROBE_CHECK(litenpu_open_uri(PROBE_MOCK_URI, NULL, &dev) == LITENPU_OK && dev != NULL,
                "open mock device");
    PROBE_CHECK(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model) == LITENPU_OK &&
                model != NULL, "load model");
    memset(&minfo, 0, sizeof(minfo));
    PROBE_CHECK(litenpu_model_get_info(model, &minfo) == LITENPU_OK, "model info");
    PROBE_CHECK(minfo.num_layers >= PROBE_ONE, "model num_layers");
    PROBE_CHECK(minfo.num_inputs == PROBE_ONE && minfo.num_outputs == PROBE_ONE,
                "model io counts");
    PROBE_CHECK(minfo.total_arena_bytes > PROBE_U64_ZERO, "model arena bytes");
    PROBE_CHECK(minfo.required_features != PROBE_ZERO &&
                (minfo.required_features & ~PROBE_REQ_FEATURES_MASK) == PROBE_ZERO,
                "model required features");

    /* v6 V6IoRecord metadata exposed through model/runner introspection. */
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    PROBE_CHECK(litenpu_model_get_input_info(model, PROBE_CACHE_IO_IDX, &in_info) == LITENPU_OK,
                "input info");
    PROBE_CHECK(in_info.direction == (uint8_t)LITENPU_IO_DIR_INPUT, "input direction");
    PROBE_CHECK(in_info.dtype == (uint8_t)LITENPU_DTYPE_INT8, "input dtype");
    PROBE_CHECK(in_info.ndim == PROBE_FOUR, "input ndim");
    PROBE_CHECK(in_info.shape[0] == PROBE_DIM_N && in_info.shape[1] == PROBE_DIM_C &&
                in_info.shape[2] == PROBE_DIM_H && in_info.shape[3] == PROBE_DIM_W,
                "input shape");
    PROBE_CHECK(in_info.layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW, "input layout");
    PROBE_CHECK(in_info.byte_size == PROBE_IN_ELEMS, "input byte size");
    PROBE_CHECK(in_info.row_stride_bytes == PROBE_IN_STORAGE_BYTES / PROBE_DIM_H / PROBE_DIM_W,
                "input row stride");
    PROBE_CHECK(in_info.zp == PROBE_IN_ZP, "input zp");
    PROBE_CHECK(in_info.prepack_kind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC,
                "input prepack kind");
    PROBE_CHECK(in_info.prepack_pad_value == PROBE_PREPACK_PAD_BYTE,
                "input prepack pad");
    PROBE_CHECK(strcmp(in_info.name, "X") == PROBE_RESULT_OK, "input name");
    PROBE_CHECK(litenpu_io_storage_bytes(&in_info, &storage_bytes) == PROBE_RESULT_OK &&
                storage_bytes == PROBE_IN_STORAGE_BYTES, "input storage bytes");
    PROBE_CHECK(litenpu_model_get_output_info(model, PROBE_CACHE_IO_IDX, &out_info) == LITENPU_OK,
                "output info");
    PROBE_CHECK(out_info.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT, "output direction");
    PROBE_CHECK(out_info.dtype == (uint8_t)LITENPU_DTYPE_INT8, "output dtype");
    PROBE_CHECK(out_info.ndim == PROBE_FOUR, "output ndim");
    PROBE_CHECK(out_info.shape[0] == PROBE_DIM_N && out_info.shape[1] == PROBE_DIM_C &&
                out_info.shape[2] == PROBE_DIM_H && out_info.shape[3] == PROBE_DIM_W,
                "output shape");
    PROBE_CHECK(out_info.layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW, "output layout");
    PROBE_CHECK(out_info.byte_size == PROBE_OUT_ELEMS, "output byte size");
    PROBE_CHECK(out_info.row_stride_bytes == PROBE_DIM_C, "output row stride");
    PROBE_CHECK(out_info.prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE,
                "output prepack kind");

    /* v6 loader clean-rejects v4/v5/unknown ABI and bad magic before payload parsing. */
    bad = (uint8_t *)malloc(pkg_sz);
    PROBE_CHECK(bad != NULL, "alloc bad pkg");
    memcpy(bad, pkg, pkg_sz);
    probe_put_u32_le(bad + PROBE_PKG_ABI_OFFSET, PROBE_BAD_ABI_V5);
    PROBE_CHECK(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) ==
                LITENPU_ERR_BAD_ABI && bad_model == NULL, "reject v5 abi");
    probe_put_u32_le(bad + PROBE_PKG_ABI_OFFSET, PROBE_BAD_ABI_V4);
    PROBE_CHECK(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) ==
                LITENPU_ERR_BAD_ABI && bad_model == NULL, "reject v4 abi");
    probe_put_u32_le(bad + PROBE_PKG_ABI_OFFSET, PROBE_BAD_ABI_UNKNOWN);
    PROBE_CHECK(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) ==
                LITENPU_ERR_BAD_ABI && bad_model == NULL, "reject unknown abi");
    memcpy(bad, pkg, pkg_sz);
    probe_put_u32_le(bad + PROBE_PKG_MAGIC_OFFSET, PROBE_BAD_MAGIC);
    PROBE_CHECK(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) ==
                LITENPU_ERR_BAD_MAGIC && bad_model == NULL, "reject bad magic");
    free(bad);
    bad = NULL;

    PROBE_CHECK(litenpu_model_num_inputs(model) == PROBE_ONE &&
                litenpu_model_num_outputs(model) == PROBE_ONE, "model num io");
    litenpu_session_cfg_init_default(&scfg);
    PROBE_CHECK(scfg.enable_shape_cache, "default shape cache enabled");
    PROBE_CHECK(litenpu_session_create(model, &scfg, &sess) == LITENPU_OK && sess != NULL,
                "session create");
    PROBE_CHECK(litenpu_exec_session_core(sess) != NULL, "session core handle");

    probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_a);
    probe_init_i8_nchw_view(&outv, (int8_t *)(uintptr_t)out_buf);

    /* 1. Tensor count / NULL argument validation is preserved. */
    rc = litenpu_session_run(sess, &inv, PROBE_ZERO, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "run num_in 0 invalid");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) > (size_t)PROBE_ZERO,
                "run count error set");
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_TWO, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "run num_out 2 invalid");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) > (size_t)PROBE_ZERO,
                "run out count error set");
    rc = litenpu_session_run(sess, NULL, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_NULL_PTR, "run null input invalid");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) > (size_t)PROBE_ZERO,
                "run null error set");
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, NULL, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_NULL_PTR, "run null output invalid");
    memset(&ah, PROBE_HANDLE_SENTINEL, sizeof(ah));
    PROBE_CHECK(litenpu_session_run_async(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, NULL) ==
                LITENPU_ERR_NULL_PTR, "async null handle");
    memset(&ah, PROBE_HANDLE_SENTINEL, sizeof(ah));
    rc = litenpu_session_run_async(sess, &inv, PROBE_TWO, &outv, PROBE_ONE, &ah);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG &&
                probe_handle_is_zero(&ah) == PROBE_RESULT_OK,
                "async count mismatch zeroes handle");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) > (size_t)PROBE_ZERO,
                "async count error set");

    /* 2. Synchronous NCHW INT8 layout transform + prepack + cache miss/hit path. */
    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "nchw sync run");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_a, (size_t)PROBE_OUT_ELEMS,
                                    "nchw sync run a") == PROBE_RESULT_OK,
                "nchw sync output a exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO && stats.total_layers >= PROBE_ONE,
                "nchw sync stats");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) == (size_t)PROBE_ZERO,
                "nchw sync clears last_error");
    PROBE_CHECK(probe_find_cache_entry(sess, PROBE_ZERO, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_INT8, &cin) == PROBE_RESULT_OK &&
                probe_find_cache_entry(sess, PROBE_ONE, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_INT8, &cout) == PROBE_RESULT_OK,
                "nchw cache entries created");
    PROBE_CHECK(cin.layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC &&
                cout.layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC,
                "nchw layout xform cached");
    /* Fused v6 prepack writes the prepacked view directly into runner workspace:
     * the input entry stays staging-free while output staging is still cached. */
    PROBE_CHECK(!cin.has_staging && cin.staging_bytes == (size_t)PROBE_ZERO,
                "nchw fused prepack input staging-free");
    PROBE_CHECK(cout.has_staging && cout.staging_id != 0ULL &&
                cout.staging_bytes >= PROBE_OUT_ELEMS,
                "nchw output staging cached");
    PROBE_CHECK(probe_all_cache_entries_unpinned(sess) == PROBE_RESULT_OK,
                "nchw cache unpinned");
    PROBE_CHECK(probe_count_valid_cache_entries(sess) == PROBE_TWO,
                "nchw cache count 2");
    cout_staging = cout.staging_id;
    seq_before = litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess));

    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "nchw sync run cache hit");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_a, (size_t)PROBE_OUT_ELEMS,
                                    "nchw cache hit a") == PROBE_RESULT_OK,
                "nchw cache hit output exact");
    PROBE_CHECK(probe_find_cache_entry(sess, PROBE_ZERO, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_INT8, &cin) == PROBE_RESULT_OK &&
                probe_find_cache_entry(sess, PROBE_ONE, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_INT8, &cout) == PROBE_RESULT_OK &&
                !cin.has_staging && cin.staging_bytes == (size_t)PROBE_ZERO &&
                cout.has_staging && cout.staging_id == cout_staging,
                "nchw cache hit reuses output staging and keeps input staging-free");
    PROBE_CHECK(litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess)) == seq_before + PROBE_TWO,
                "nchw cache hit updates lru sequence");
    PROBE_CHECK(probe_count_valid_cache_entries(sess) == PROBE_TWO,
                "nchw cache hit no new entries");
    PROBE_CHECK(probe_all_cache_entries_unpinned(sess) == PROBE_RESULT_OK,
                "nchw cache hit unpinned");

    /* 3. Second deterministic INT8 input variant. */
    probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_b);
    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "nchw sync run b");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_b, (size_t)PROBE_OUT_ELEMS,
                                    "nchw sync run b") == PROBE_RESULT_OK,
                "nchw sync output b exact");

    /* 4. NHWC view (no layout transform) exercises canonical-layout prepack/copy path. */
    probe_init_i8_nhwc_view(&inv, (int8_t *)(uintptr_t)in_nhwc);
    probe_init_i8_nhwc_view(&outv, (int8_t *)(uintptr_t)out_buf2);
    probe_fill_sentinel(out_buf2, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "nhwc sync run");
    PROBE_CHECK(probe_check_guarded(out_buf2, exp_nhwc, (size_t)PROBE_OUT_ELEMS,
                                    "nhwc sync run") == PROBE_RESULT_OK,
                "nhwc sync output exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "nhwc sync stats");
    PROBE_CHECK(probe_count_valid_cache_entries(sess) == PROBE_FOUR,
                "nhwc cache entries distinct");
    PROBE_CHECK(probe_find_cache_entry(sess, PROBE_ZERO, (uint8_t)LITENPU_IO_LAYOUT_NHWC,
                                       (uint8_t)LITENPU_DTYPE_INT8, &cin) == PROBE_RESULT_OK &&
                probe_find_cache_entry(sess, PROBE_ONE, (uint8_t)LITENPU_IO_LAYOUT_NHWC,
                                       (uint8_t)LITENPU_DTYPE_INT8, &cout) == PROBE_RESULT_OK &&
                cin.layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE &&
                cout.layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NONE,
                "nhwc layout xform none cached");

    /* 5. FP32 NCHW input/output: fused quant+transpose+prepack and dequant+unpack. */
    probe_init_fp32_nchw_view(&inv, (float *)(uintptr_t)in_fp32);
    probe_init_fp32_nchw_view(&outv, (float *)(uintptr_t)out_buf3);
    probe_fill_sentinel(out_buf3, (size_t)PROBE_FP32_OUT_BYTES + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "fp32 nchw sync run");
    PROBE_CHECK(probe_check_guarded(out_buf3, exp_fp32, (size_t)PROBE_FP32_OUT_BYTES,
                                    "fp32 nchw sync run") == PROBE_RESULT_OK,
                "fp32 nchw sync output exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "fp32 nchw stats");
    PROBE_CHECK(probe_count_valid_cache_entries(sess) == PROBE_CACHE_ENTRIES_FP32,
                "fp32 cache entries distinct");
    PROBE_CHECK(probe_find_cache_entry(sess, PROBE_ZERO, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_FP32, &cin) == PROBE_RESULT_OK &&
                probe_find_cache_entry(sess, PROBE_ONE, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_FP32, &cout) == PROBE_RESULT_OK &&
                cin.needs_quant && cout.needs_quant &&
                cin.layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC &&
                cout.layout_xform == (uint8_t)LITENPU_EXEC_LAYOUT_XFORM_NCHW_NHWC,
                "fp32 cache quant/layout flags");
    PROBE_CHECK(!cin.has_staging && cin.staging_bytes == (size_t)PROBE_ZERO,
                "fp32 fused quant+prepack input staging-free");
    PROBE_CHECK(cout.has_staging && cout.staging_id != 0ULL &&
                cout.staging_bytes >= PROBE_OUT_ELEMS &&
                cout.staging_bytes == PROBE_FP32_OUT_STAGING_BYTES &&
                cout.staging_bytes < PROBE_FP32_OUT_BYTES,
                "fp32 output staging is quantized bytes only (fused dequant, no temp)");
    cout_staging = cout.staging_id;
    seq_before = litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess));
    probe_fill_sentinel(out_buf3, (size_t)PROBE_FP32_OUT_BYTES + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "fp32 nchw cache hit run");
    PROBE_CHECK(probe_check_guarded(out_buf3, exp_fp32, (size_t)PROBE_FP32_OUT_BYTES,
                                    "fp32 nchw cache hit") == PROBE_RESULT_OK,
                "fp32 nchw cache hit output exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "fp32 nchw cache hit stats");
    PROBE_CHECK(probe_find_cache_entry(sess, PROBE_ONE, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                       (uint8_t)LITENPU_DTYPE_FP32, &cout) == PROBE_RESULT_OK &&
                cout.has_staging && cout.staging_id == cout_staging &&
                cout.staging_bytes == PROBE_FP32_OUT_STAGING_BYTES,
                "fp32 output cache hit reuses quantized staging");
    PROBE_CHECK(litenpu_exec_core_cache_use_seq(litenpu_exec_session_core(sess)) == seq_before + PROBE_TWO,
                "fp32 cache hit updates lru sequence");
    PROBE_CHECK(probe_count_valid_cache_entries(sess) == PROBE_CACHE_ENTRIES_FP32,
                "fp32 cache hit no new entries");

    /* 6. Strided NCHW INT8 view exercises strided layout transform + cache key. */
    memset(stride_mask, 0, sizeof(stride_mask));
    memset(stride_in, (int)PROBE_PAD_SENTINEL, (size_t)PROBE_STRIDED_SPAN);
    for (n = PROBE_ZERO; n < PROBE_DIM_N; ++n) {
        for (c = PROBE_ZERO; c < PROBE_DIM_C; ++c) {
            for (h = PROBE_ZERO; h < PROBE_DIM_H; ++h) {
                for (w = PROBE_ZERO; w < PROBE_DIM_W; ++w) {
                    uint32_t off = c * PROBE_STRIDE_C + h * PROBE_STRIDE_H + w * PROBE_STRIDE_W;
                    size_t src_i = (size_t)c * (size_t)PROBE_DIM_H * (size_t)PROBE_DIM_W +
                                   (size_t)h * (size_t)PROBE_DIM_W + (size_t)w;
                    stride_in[off] = in_a[src_i];
                    stride_mask[off] = (uint8_t)PROBE_ONE;
                }
            }
        }
    }
    memset(stride_out, (int)PROBE_PAD_SENTINEL,
           (size_t)PROBE_STRIDED_SPAN + (size_t)PROBE_GUARD_BYTES);
    probe_init_i8_strided_nchw_view(&inv, (int8_t *)(uintptr_t)stride_in);
    probe_init_i8_strided_nchw_view(&outv, (int8_t *)(uintptr_t)stride_out);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "strided nchw sync run");
    for (n = PROBE_ZERO; n < PROBE_DIM_N; ++n) {
        for (c = PROBE_ZERO; c < PROBE_DIM_C; ++c) {
            for (h = PROBE_ZERO; h < PROBE_DIM_H; ++h) {
                for (w = PROBE_ZERO; w < PROBE_DIM_W; ++w) {
                    uint32_t off = c * PROBE_STRIDE_C + h * PROBE_STRIDE_H + w * PROBE_STRIDE_W;
                    size_t src_i = (size_t)c * (size_t)PROBE_DIM_H * (size_t)PROBE_DIM_W +
                                   (size_t)h * (size_t)PROBE_DIM_W + (size_t)w;
                    PROBE_CHECK(stride_out[off] == exp_a[src_i], "strided nchw output exact");
                }
            }
        }
    }
    for (n = PROBE_ZERO; n < PROBE_STRIDED_SPAN; ++n) {
        if (stride_mask[n] == PROBE_ZERO) {
            PROBE_CHECK(stride_out[n] == (uint8_t)PROBE_PAD_SENTINEL,
                        "strided nchw padding untouched");
        }
    }
    for (n = PROBE_STRIDED_SPAN; n < PROBE_STRIDED_SPAN + PROBE_GUARD_BYTES; ++n) {
        PROBE_CHECK(stride_out[n] == (uint8_t)PROBE_PAD_SENTINEL,
                    "strided nchw guard untouched");
    }
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "strided nchw stats");
    PROBE_CHECK(probe_count_valid_cache_entries(sess) == LITENPU_SESSION_SHAPE_CACHE,
                "shape cache full with all distinct keys");
    PROBE_CHECK(probe_all_cache_entries_unpinned(sess) == PROBE_RESULT_OK,
                "all cache entries unpinned");

    /* 7. Cache-disabled session produces identical exact output with no cache entries. */
    litenpu_session_cfg_init_default(&nocfg);
    nocfg.enable_shape_cache = false;
    PROBE_CHECK(litenpu_session_create(model, &nocfg, &sess_nocache) == LITENPU_OK &&
                sess_nocache != NULL, "nocache session create");
    probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_a);
    probe_init_i8_nchw_view(&outv, (int8_t *)(uintptr_t)out_buf);
    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run(sess_nocache, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "nocache nchw run");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_a, (size_t)PROBE_OUT_ELEMS,
                                    "nocache nchw run") == PROBE_RESULT_OK,
                "nocache nchw output exact");
    PROBE_CHECK(probe_count_valid_cache_entries(sess_nocache) == PROBE_ZERO,
                "nocache session has no cache entries");
    litenpu_session_destroy(sess_nocache);
    sess_nocache = NULL;

    /* 7b. Legacy non-fused prepack path (allow_fuse=false) still caches input staging. */
    {
        litenpu_session_t *sess_legacy = NULL;
        litenpu_exec_core_test_legacy_prepare_result_t legacy;
        uint8_t legacy_copy[PROBE_IN_STORAGE_BYTES];

        PROBE_CHECK(litenpu_session_create(model, &scfg, &sess_legacy) == LITENPU_OK &&
                    sess_legacy != NULL, "legacy session create");
        probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_a);
        memset(&legacy, 0, sizeof(legacy));
        memset(legacy_copy, 0, sizeof(legacy_copy));
        rc = litenpu_exec_core_test_prepare_legacy_input(
            sess_legacy, PROBE_CACHE_IO_IDX, &inv,
            legacy_copy, sizeof(legacy_copy), &legacy);
        PROBE_CHECK(rc == LITENPU_OK, "legacy prepack prepare");
        PROBE_CHECK(legacy.has_staging && legacy.staging_id != 0ULL &&
                    legacy.staging_bytes >= PROBE_IN_STORAGE_BYTES &&
                    legacy.prepack_flags == PROBE_ZERO &&
                    legacy.run_uses_staging &&
                    legacy.run_byte_size == PROBE_IN_STORAGE_BYTES &&
                    legacy.copied_bytes == PROBE_IN_STORAGE_BYTES &&
                    !legacy.copy_truncated,
                    "legacy non-fused prepack caches staging");
        PROBE_CHECK(probe_find_cache_entry(sess_legacy, PROBE_ZERO,
                                           (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                                           (uint8_t)LITENPU_DTYPE_INT8, &cin) == PROBE_RESULT_OK &&
                    cin.has_staging && cin.staging_id == legacy.staging_id &&
                    cin.staging_bytes >= PROBE_IN_STORAGE_BYTES,
                    "legacy prepack staging cached in entry");
        litenpu_session_destroy(sess_legacy);
    }

    /* 8. Async submit + poll completion + wait on variant B, plus direct wait on A. */
    probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_b);
    probe_init_i8_nchw_view(&outv, (int8_t *)(uintptr_t)out_buf);
    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&ah, PROBE_HANDLE_SENTINEL, sizeof(ah));
    rc = litenpu_session_run_async(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &ah);
    PROBE_CHECK(rc == LITENPU_OK && ah.handle_id != PROBE_U64_ZERO,
                "async submit b");
    PROBE_CHECK(probe_poll_session_done(sess, ah) == LITENPU_POLL_DONE,
                "async poll done b");
    memset(&stats, 0, sizeof(stats));
    PROBE_CHECK(litenpu_session_wait(sess, ah, PROBE_WAIT_TIMEOUT_MS, &stats) == LITENPU_OK,
                "async wait after poll b");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_b, (size_t)PROBE_OUT_ELEMS,
                                    "async poll+wait b") == PROBE_RESULT_OK,
                "async output b exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "async stats");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) == (size_t)PROBE_ZERO,
                "async clears last_error");

    probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_a);
    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&ah, PROBE_HANDLE_SENTINEL, sizeof(ah));
    rc = litenpu_session_run_async(sess, &inv, PROBE_ONE, &outv, PROBE_ONE, &ah);
    PROBE_CHECK(rc == LITENPU_OK && ah.handle_id != PROBE_U64_ZERO,
                "async submit a");
    memset(&stats, 0, sizeof(stats));
    PROBE_CHECK(litenpu_session_wait(sess, ah, PROBE_WAIT_TIMEOUT_MS, &stats) == LITENPU_OK,
                "async direct wait a");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_a, (size_t)PROBE_OUT_ELEMS,
                                    "async wait a") == PROBE_RESULT_OK,
                "async direct wait output a exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "async wait a stats");

    /* 9. Batch execution (2 items, exact per-item outputs) + preserved negatives. */
    {
        litenpu_tensor_view_t b_in[PROBE_BATCH_ITEMS];
        litenpu_tensor_view_t b_out[PROBE_BATCH_ITEMS];
        litenpu_batch_item_t items[PROBE_BATCH_ITEMS];
        probe_init_i8_nchw_view(&b_in[0], (int8_t *)(uintptr_t)in_a);
        probe_init_i8_nchw_view(&b_in[1], (int8_t *)(uintptr_t)in_b);
        probe_init_i8_nchw_view(&b_out[0], (int8_t *)(uintptr_t)out_buf);
        probe_init_i8_nchw_view(&b_out[1], (int8_t *)(uintptr_t)out_buf2);
        memset(items, 0, sizeof(items));
        items[0].inputs = &b_in[0];
        items[0].num_in = PROBE_ONE;
        items[0].outputs = &b_out[0];
        items[0].num_out = PROBE_ONE;
        items[1].inputs = &b_in[1];
        items[1].num_in = PROBE_ONE;
        items[1].outputs = &b_out[1];
        items[1].num_out = PROBE_ONE;
        probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
        probe_fill_sentinel(out_buf2, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_run_batch(
            sess, items, PROBE_TWO,
            LITENPU_BATCH_FLAG_GROUP_WAIT | LITENPU_BATCH_FLAG_DMA_COHERENT_IO,
            &stats);
        PROBE_CHECK(rc == LITENPU_OK, "session batch run");
        PROBE_CHECK(probe_check_guarded(out_buf, exp_a, (size_t)PROBE_OUT_ELEMS,
                                        "batch item 0") == PROBE_RESULT_OK,
                    "batch item 0 exact");
        PROBE_CHECK(probe_check_guarded(out_buf2, exp_b, (size_t)PROBE_OUT_ELEMS,
                                        "batch item 1") == PROBE_RESULT_OK,
                    "batch item 1 exact");
        PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO && stats.total_layers >= PROBE_ONE,
                    "batch stats");
        PROBE_CHECK(strlen(litenpu_session_last_error(sess)) == (size_t)PROBE_ZERO,
                    "batch clears last_error");

        item = items[0];
        PROBE_CHECK(litenpu_session_run_batch(sess, &item, PROBE_ZERO, PROBE_ZERO, &stats) ==
                    LITENPU_ERR_INVALID_ARG, "batch num_items 0 invalid");
        PROBE_CHECK(litenpu_session_run_batch(sess, NULL, PROBE_ONE, PROBE_ZERO, &stats) ==
                    LITENPU_ERR_NULL_PTR, "batch null items");
        PROBE_CHECK(litenpu_session_run_batch(sess, items, PROBE_TWO,
                                              LITENPU_BATCH_FLAG_SPREAD, &stats) ==
                    LITENPU_ERR_UNSUPPORTED_OP, "batch SPREAD reject preserved");
        item.num_out = PROBE_TWO;
        PROBE_CHECK(litenpu_session_run_batch(sess, &item, PROBE_ONE, PROBE_ZERO, &stats) ==
                    LITENPU_ERR_INVALID_ARG, "batch item count mismatch invalid");
        PROBE_CHECK(probe_all_cache_entries_unpinned(sess) == PROBE_RESULT_OK,
                    "batch releases cache pins");
    }

    /* 10. Delegate execute uses real mock-backed session (exact output + count negative). */
    PROBE_CHECK(litenpu_delegate_init(PROBE_MOCK_URI, pkg, pkg_sz, NULL, &dlg) ==
                LITENPU_OK && dlg != NULL, "delegate init mock");
    PROBE_CHECK(litenpu_delegate_num_inputs(dlg) == PROBE_ONE &&
                litenpu_delegate_num_outputs(dlg) == PROBE_ONE,
                "delegate io counts");
    probe_init_i8_nchw_view(&inv, (int8_t *)(uintptr_t)in_a);
    probe_init_i8_nchw_view(&outv, (int8_t *)(uintptr_t)out_buf);
    probe_fill_sentinel(out_buf, (size_t)PROBE_OUT_ELEMS + (size_t)PROBE_GUARD_BYTES);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_delegate_execute(dlg, &inv, PROBE_ONE, &outv, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "delegate execute");
    PROBE_CHECK(probe_check_guarded(out_buf, exp_a, (size_t)PROBE_OUT_ELEMS,
                                    "delegate execute") == PROBE_RESULT_OK,
                "delegate execute exact");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "delegate stats");
    PROBE_CHECK(strlen(litenpu_delegate_last_error(dlg)) == (size_t)PROBE_ZERO,
                "delegate success clears last_error");
    PROBE_CHECK(litenpu_delegate_execute(dlg, &inv, PROBE_ONE, &outv, PROBE_TWO, &stats) ==
                LITENPU_ERR_INVALID_ARG, "delegate count mismatch invalid");
    PROBE_CHECK(strlen(litenpu_delegate_last_error(dlg)) > (size_t)PROBE_ZERO,
                "delegate error set");
    litenpu_delegate_destroy(dlg);
    dlg = NULL;

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(stride_out);
    free(stride_in);
    free(out_buf3);
    free(out_buf2);
    free(out_buf);
    free(exp_fp32);
    free(in_fp32);
    free(exp_nhwc);
    free(in_nhwc);
    free(exp_b);
    free(in_b);
    free(exp_a);
    free(in_a);
    free(pkg);
    printf("PASS SESSION_V6_LOAD_INFO_IO_LAYOUT_EXEC_AND_CACHE\n");
    return PROBE_RESULT_OK;
}
""",
            encoding="utf-8",
        )

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        kernel_inc = Path(get_driver_dir()) / "kernel" / "include"
        manifest_path = Path(get_driver_dir()) / "sources.mk"
        common_srcs = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_COMMON_SRCS")
        backend_srcs = (
            _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
            + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
        )
        all_srcs = [harness_c, *common_srcs, *backend_srcs]
        for src in all_srcs:
            self.assertTrue(src.is_file(), f"required C source missing: {src}")

        obj_dir = work / "objs"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bin_path = work / "test_session_layout_val"
        env = _sanitizer_env()
        compiler = cc
        base_flags = [
            "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_PROFILE_BAREMETAL=0",
            "-DLITENPU_ENABLE_MOCK_BACKEND=1",
            "-O1",
            "-g",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            f"-I{bak_dir}",
            f"-I{kernel_inc}",
        ]

        def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
            is_backend = src.parent.resolve() == bak_dir.resolve()
            cmd = [
                compiler,
                "-std=gnu99" if is_backend else "-std=c99",
                *base_flags,
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            return obj, subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )

        objs: list[Path] = []
        with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
            for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"C compile failed for {src.name}:\n{proc.stdout}{proc.stderr}",
                )
                objs.append(obj)
        link = subprocess.run(
            [
                compiler,
                "-fsanitize=address,undefined",
                *(str(o) for o in objs),
                "-lm",
                "-pthread",
                "-o",
                str(bin_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            link.returncode,
            0,
            f"Session layout validation link failed:\n{link.stdout}{link.stderr}",
        )
        proc = subprocess.run(
            [str(bin_path), str(pkg_path), str(fixture_dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Session layout validation ASAN/UBSAN failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS SESSION_V6_LOAD_INFO_IO_LAYOUT_EXEC_AND_CACHE", proc.stdout)

    def test_04_v6_bundle_model_metadata_golden_and_legacy_reject(self) -> None:
        """Deployment bundle + golden reconstruction from a v6 package; v4/v5 ABI clean reject."""
        from litenpu.bench.run_hw_test import build_golden_records_from_bundle
        from litenpu.compiler.emulator import GoldenTileEmulator

        cfg = HardwareConfig(
            features=HWFeature.FULL,
            tile_m=8, tile_n=8, tile_k=8,
            simd_k=4, lanes_n=4, dma_bus_width=32,
            onchip_arena_bytes=65536,
        )
        rng = np.random.default_rng(20264)
        b = OnnxQDQGraphBuilder("bundle_v6_mlp", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -2)
        y = b.linear(rng, x, "fc", 8, 8, act="relu")
        model = b.finalize("X", (2, 8), y, (2, 8))
        compiled = compile_onnx_to_package(model, hw_config=cfg)
        self.assertEqual(compiled.header.abi_version, 6)
        x_q = rng.integers(-64, 64, size=(2, 8), dtype=np.int8)
        golden = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg).run(x_q).reshape(-1)

        work = self._work_root / "bundle_v6_model"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        hw_dir = work / "hw"
        hw_dir.mkdir()
        (hw_dir / "csr.csv").write_text(
            "\n".join([
                f"constant,litenpu_tile_m,{cfg.tile_m},,",
                f"constant,litenpu_tile_n,{cfg.tile_n},,",
                f"constant,litenpu_tile_k,{cfg.tile_k},,",
                f"constant,litenpu_simd_k,{cfg.simd_k},,",
                f"constant,litenpu_lanes_n,{cfg.lanes_n},,",
                f"constant,litenpu_dma_bus_width,{cfg.dma_bus_width},,",
                f"constant,litenpu_feature_mask,{int(cfg.feature_mask)},,",
                f"constant,litenpu_features_expr,{cfg.features_expr},,",
                f"constant,litenpu_onchip_arena_bytes,{int(cfg.onchip_arena_bytes)},,",
            ]) + "\n",
            encoding="utf-8",
        )
        bundle_dir = work / "bundle"
        manifest = create_deployment_bundle(
            output_dir=bundle_dir,
            hw_dir=hw_dir,
            models=[{"name": "mlp_v6", "pkg_bytes": compiled.pkg_bytes}],
            jobs=[{"model": "mlp_v6", "input": x_q.reshape(-1).tobytes(), "label": 0}],
            print_hints=False,
        )
        self.assertTrue((bundle_dir / "models" / "mlp_v6.pkg.bin").is_file())
        self.assertEqual((bundle_dir / "models" / "mlp_v6.pkg.bin").read_bytes(), compiled.pkg_bytes)
        expected_hw_fields = [f.name for f in dataclasses.fields(HardwareConfig)]
        self.assertEqual(list(manifest["hw_config"]), expected_hw_fields)
        self.assertEqual(set(manifest["hw_config"]), set(expected_hw_fields))
        self.assertEqual(len(manifest["hw_config"]), 23)
        for legacy_key in (
            "feature_mask", "dtype_mask", "onchip_arena_kb",
            "vram_bytes_lo", "vram_bytes_hi", "dma_phys_offset_lo", "dma_phys_offset_hi",
        ):
            self.assertNotIn(legacy_key, manifest["hw_config"])
        self.assertEqual(
            manifest["hw_config"]["supported_dtypes"], ["INT8", "UINT8", "INT32", "INT4", "UINT4"]
        )
        self.assertEqual(load_hw_config_from_dir(bundle_dir), cfg)
        m_entry = manifest["models"]["mlp_v6"]
        self.assertEqual(m_entry["num_io_bindings"], 2)
        self.assertEqual(m_entry["num_inputs"], 1)
        self.assertEqual(m_entry["num_outputs"], 1)
        self.assertEqual(m_entry["inputs"][0]["name"], "X")
        self.assertEqual(m_entry["inputs"][0]["layout"], "RAW")

        m_meta = json.loads((bundle_dir / "models" / "mlp_v6_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(m_meta["schema"], "litenpu_v6_package_metadata_v1")
        self.assertEqual(m_meta["abi_version"], 6)
        self.assertEqual(m_meta["constants_header"]["magic"], int(pp.CONSTANTS_MAGIC))
        self.assertEqual(m_meta["constants_header"]["version"], 2)
        self.assertEqual(len(m_meta["io_records"]), 2)
        self.assertEqual(m_meta["io_records"][0]["name"], "X")
        self.assertEqual(m_meta["num_io_bindings"], 2)

        models_meta, expected = build_golden_records_from_bundle(bundle_dir, manifest)
        self.assertIn("mlp_v6", models_meta)
        self.assertEqual(len(expected), 1)
        np.testing.assert_array_equal(expected[0]["expected_i8"], golden)

        # v4/v5 ABI packages are deterministically rejected at bundle model resolution.
        for abi in (4, 5):
            with self.subTest(legacy_abi=abi):
                legacy = bytearray(compiled.pkg_bytes)
                struct.pack_into("<I", legacy, 4, abi)
                with self.assertRaises(PackageParseError) as cm:
                    create_deployment_bundle(
                        output_dir=work / f"bundle_bad_abi_{abi}",
                        hw_dir=hw_dir,
                        models=[{"name": "bad_legacy", "pkg_bytes": bytes(legacy)}],
                        print_hints=False,
                    )
                self.assertEqual(cm.exception.code, -4)
                self.assertEqual(cm.exception.code_name, "BAD_ABI")

    def test_03_bundle_jtag_cable_from_board_build_metadata(self) -> None:
        """`create_deployment_bundle` / `bundle.py` take the JTAG cable from the board build (no hardcoded default)."""
        cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        work = self._work_root / "bundle_jtag_cable"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)

        def make_hw_dir(name: str, *, cable_csr: str | None = None, cable_manifest: str | None = None,
                        bitstream: bool = True, boot_rom: bool = False) -> Path:
            d = work / name
            d.mkdir()
            rows = [
                f"constant,litenpu_tile_m,{cfg.tile_m},,",
                f"constant,litenpu_tile_n,{cfg.tile_n},,",
                f"constant,litenpu_tile_k,{cfg.tile_k},,",
                f"constant,litenpu_simd_k,{cfg.simd_k},,",
                f"constant,litenpu_lanes_n,{cfg.lanes_n},,",
                f"constant,litenpu_dma_bus_width,{cfg.dma_bus_width},,",
                f"constant,litenpu_feature_mask,{int(cfg.feature_mask)},,",
                f"constant,litenpu_features_expr,{cfg.features_expr},,",
                f"constant,litenpu_onchip_arena_bytes,{int(cfg.onchip_arena_bytes)},,",
            ]
            if cable_csr is not None:
                rows.append(f"constant,litenpu_jtag_cable,{cable_csr},,")
            (d / "csr.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            if boot_rom:
                (d / "pcie_boot_rom.bin").write_bytes(b"\x05\x00\x00\x00" * 16)
            if bitstream:
                (d / "fpga.bit").write_bytes(b"\x00" * 64)
            if cable_manifest is not None:
                (d / "hw_manifest.json").write_text(json.dumps({"jtag_cable": cable_manifest}), encoding="utf-8")
            return d

        def build(hw: Path, out: str, **kw) -> tuple[dict, str]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                man = create_deployment_bundle(
                    output_dir=work / out, hw_dir=hw, hw_config=cfg, print_hints=True, **kw,
                )
            return man, buf.getvalue()

        # 1. `csr.csv` constant `litenpu_jtag_cable` -> manifest `jtag_cable`, `defaults.cable`, helper commands.
        man, out = build(make_hw_dir("hw_csr", cable_csr="ft2232", boot_rom=True), "b_csr")
        self.assertEqual(man["jtag_cable"], "ft2232")
        self.assertEqual(man["defaults"]["cable"], "ft2232")
        self.assertEqual(
            set(man["files"].keys()),
            {"payload", "bitstream", "spi_bitstream", "bios", "boot_rom", "csr_csv"},
        )
        self.assertEqual(man["files"]["boot_rom"], "pcie_boot_rom.bin")
        self.assertTrue((work / "b_csr" / "pcie_boot_rom.bin").is_file())
        for legacy_name in ("boot.bin", "job_table.bin", "boot.json", "litenpu_scheduler_fw.bin"):
            self.assertFalse(
                (work / "b_csr" / legacy_name).exists(),
                f"bundle must not emit legacy file {legacy_name}",
            )
        on_disk = json.loads((work / "b_csr" / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["jtag_cable"], "ft2232")
        self.assertEqual(on_disk["files"], man["files"])
        self.assertIn("openFPGALoader -c ft2232 ", out)
        self.assertIn("--load --cable ft2232", out)
        self.assertNotIn("--load-bitstream", out)
        self.assertNotIn("digilent_hs2", out)

        # 2. `hw_manifest.json` `jtag_cable` (copied there by `deploy/build_hw.py`).
        man, out = build(make_hw_dir("hw_manifest", cable_manifest="usb_blaster"), "b_man")
        self.assertEqual(man["jtag_cable"], "usb_blaster")
        self.assertIn("openFPGALoader -c usb_blaster ", out)

        # 3. Explicit `cable` wins over board metadata.
        man, out = build(make_hw_dir("hw_explicit", cable_csr="ft2232"), "b_explicit", cable="digilent_hs2")
        self.assertEqual(man["jtag_cable"], "digilent_hs2")
        self.assertEqual(man["defaults"]["cable"], "digilent_hs2")
        self.assertIn("openFPGALoader -c digilent_hs2 ", out)

        # 4. Bitstream shipped but no metadata (old build dir) and no `--cable`: clear error naming `--cable`.
        hw_old = make_hw_dir("hw_old")
        with self.assertRaises(ValueError) as cm:
            build(hw_old, "b_old")
        self.assertIn("--cable", str(cm.exception))
        self.assertIn("jtag_cable", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            bundle_main(["--hw-dir", str(hw_old), "--output-dir", str(work / "b_old_cli"), "--quiet"])
        self.assertIn("--cable", str(cm.exception))
        # ... but `--cable` makes the same old build dir usable.
        rc = bundle_main([
            "--hw-dir", str(hw_old), "--output-dir", str(work / "b_old_cli_ok"), "--cable", "ft2232", "--quiet",
        ])
        self.assertEqual(rc, 0)
        cli_man = json.loads((work / "b_old_cli_ok" / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(cli_man["jtag_cable"], "ft2232")

        # 5. CLI picks the cable up from board metadata without `--cable`.
        rc = bundle_main([
            "--hw-dir", str(make_hw_dir("hw_cli", cable_csr="ft2232")),
            "--output-dir", str(work / "b_cli_meta"), "--quiet",
        ])
        self.assertEqual(rc, 0)
        cli_man = json.loads((work / "b_cli_meta" / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(cli_man["jtag_cable"], "ft2232")

        # 6. The cable is only needed to program `fpga.bit`: a bitstream-less bundle needs no cable metadata.
        man, _out = build(make_hw_dir("hw_nobit", bitstream=False), "b_nobit")
        self.assertIsNone(man["jtag_cable"])
        self.assertIsNone(man["files"]["bitstream"])

        # 7. A bundle directory itself (carrying `jtag_cable`) can be reused as `--hw-dir`.
        man, _out = build(work / "b_csr", "b_reuse")
        self.assertEqual(man["jtag_cable"], "ft2232")
        self.assertEqual(man["files"]["boot_rom"], "pcie_boot_rom.bin")

        # 8. Explicit `boot_rom_path` archives the production boot ROM as `pcie_boot_rom.bin`.
        ext_boot_rom = work / "external_boot_rom.bin"
        ext_boot_rom.write_bytes(b"\xAA" * 128)
        man, _out = build(
            make_hw_dir("hw_bootrom_arg", cable_csr="ft2232"), "b_bootrom_arg", boot_rom_path=ext_boot_rom,
        )
        self.assertEqual(man["files"]["boot_rom"], "pcie_boot_rom.bin")
        self.assertEqual((work / "b_bootrom_arg" / "pcie_boot_rom.bin").read_bytes(), ext_boot_rom.read_bytes())


if __name__ == "__main__":
    unittest.main()
