#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 2 regression tests for layout metadata, bundle FP32 coercion, and session layout validation."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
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
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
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


class TestV4SessionLayoutAndBundle(unittest.TestCase):
    """Verify compiler/bundle layout metadata, FP32 coercion, and session layout validation."""

    def setUp(self) -> None:
        self._work_root = get_build_dir("test_v4_session_layout_and_bundle")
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

        # Match mock backend default core geometry (tile 16/16/16, simd 8, lanes 8,
        # 128-bit DMA, 64 KiB on-chip arena) for v6 package geometry validation.
        cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=65536)
        rng = np.random.default_rng(20262)
        b = OnnxQDQGraphBuilder("sym_4x4x4_conv", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -4)
        y = b.conv2d(rng, x, "c0", 4, 4, kh=3, kw=3, pad=1, act="relu")
        model = b.finalize("X", (1, 4, 4, 4), y, (1, 4, 4, 4))
        comp  = compile_onnx_to_package(model, hw_config=cfg)

        work = self._work_root / "c_session_layout_val"
        work.mkdir(parents=True, exist_ok=True)
        pkg_path = work / "sym.pkg.bin"
        pkg_path.write_bytes(comp.pkg_bytes)

        harness_c = work / "test_session_layout_val.c"
        harness_c.write_text(
            r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

static uint8_t *read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    assert(fp != NULL);
    assert(fseek(fp, 0, SEEK_END) == 0);
    sz = ftell(fp);
    assert(sz > 0);
    assert(fseek(fp, 0, SEEK_SET) == 0);
    buf = (uint8_t *)malloc((size_t)sz);
    assert(buf != NULL);
    assert(fread(buf, 1u, (size_t)sz, fp) == (size_t)sz);
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

int main(int argc, char **argv)
{
    size_t pkg_sz = 0u;
    uint8_t *pkg = NULL;
    uint8_t *bad = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_t *bad_model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_delegate_t *dlg = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t inv, outv;
    litenpu_async_handle_t ah;
    litenpu_batch_item_t item;
    litenpu_run_stats_t stats;
    int8_t q_in[64];
    int8_t q_out[64];
    int rc;

    assert(argc == 2);
    pkg = read_bin(argv[1], &pkg_sz);
    memset(q_in, 0, sizeof(q_in));
    memset(q_out, 0, sizeof(q_out));
    memset(&minfo, 0, sizeof(minfo));
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));

    /* Verify -DLITENPU_PROFILE_BAREMETAL=0 keeps Linux env var lookup active in delegate init */
    unsetenv("LITENPU_DEVICE_URI");
    setenv("LITENPU_ALLOW_MOCK_FALLBACK", "1", 1);
    rc = litenpu_delegate_init(NULL, pkg, pkg_sz, NULL, &dlg);
    assert(rc == LITENPU_OK && dlg != NULL);
    litenpu_delegate_destroy(dlg);
    dlg = NULL;

    setenv("LITENPU_ALLOW_MOCK_FALLBACK", "0", 1);
    setenv("LITENPU_DEVICE_URI", "mock://?features=0xf&onchip_kb=64", 1);
    rc = litenpu_delegate_init(NULL, pkg, pkg_sz, NULL, &dlg);
    assert(rc == LITENPU_OK && dlg != NULL);
    litenpu_delegate_destroy(dlg);
    dlg = NULL;
    unsetenv("LITENPU_DEVICE_URI");
    unsetenv("LITENPU_ALLOW_MOCK_FALLBACK");

    assert(litenpu_open_uri("mock://?features=0xf&onchip_kb=64", NULL, &dev) == LITENPU_OK);
    assert(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model) == LITENPU_OK);
    assert(litenpu_model_get_info(model, &minfo) == LITENPU_OK);
    assert(minfo.num_layers >= 1u);
    assert(minfo.num_inputs == 1u && minfo.num_outputs == 1u);
    assert(minfo.total_arena_bytes > 0ULL);
    assert(minfo.required_features != 0u);
    assert((minfo.required_features & ~(uint32_t)LITENPU_FEAT_FULL) == 0u);

    /* v6 V6IoRecord metadata exposed through model/runner introspection. */
    assert(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK);
    assert(in_info.direction == (uint8_t)LITENPU_IO_DIR_INPUT);
    assert(in_info.dtype == (uint8_t)LITENPU_DTYPE_INT8);
    assert(in_info.ndim == 4u);
    assert(in_info.shape[0] == 1u && in_info.shape[1] == 4u &&
           in_info.shape[2] == 4u && in_info.shape[3] == 4u);
    assert(in_info.layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW);
    assert(in_info.byte_size == 64u);
    assert(in_info.row_stride_bytes == 16u);
    assert(in_info.zp == -4);
    assert(in_info.prepack_kind == (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC);
    assert(in_info.prepack_pad_value == 0xFCu);
    assert(strcmp(in_info.name, "X") == 0);
    assert(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK);
    assert(out_info.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT);
    assert(out_info.dtype == (uint8_t)LITENPU_DTYPE_INT8);
    assert(out_info.ndim == 4u);
    assert(out_info.shape[0] == 1u && out_info.shape[1] == 4u &&
           out_info.shape[2] == 4u && out_info.shape[3] == 4u);
    assert(out_info.layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW);
    assert(out_info.byte_size == 64u);
    assert(out_info.row_stride_bytes == 4u);
    assert(out_info.prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE);

    /* v6 loader clean-rejects v4/v5/unknown ABI and bad magic before payload parsing. */
    bad = (uint8_t *)malloc(pkg_sz);
    assert(bad != NULL);
    memcpy(bad, pkg, pkg_sz);
    put_u32_le(bad + 4, 5u);
    assert(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) == LITENPU_ERR_BAD_ABI);
    assert(bad_model == NULL);
    put_u32_le(bad + 4, 4u);
    assert(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) == LITENPU_ERR_BAD_ABI);
    assert(bad_model == NULL);
    put_u32_le(bad + 4, 99u);
    assert(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) == LITENPU_ERR_BAD_ABI);
    assert(bad_model == NULL);
    memcpy(bad, pkg, pkg_sz);
    put_u32_le(bad + 0, 0x12345678u);
    assert(litenpu_model_load_buffer(dev, bad, pkg_sz, NULL, &bad_model) == LITENPU_ERR_BAD_MAGIC);
    free(bad);
    bad = NULL;

    assert(litenpu_model_num_inputs(model) == 1u && litenpu_model_num_outputs(model) == 1u);
    assert(litenpu_session_create(model, NULL, &sess) == LITENPU_OK && sess != NULL);

    litenpu_tensor_view_init(&inv);
    inv.data     = q_in;
    inv.dtype    = LITENPU_DTYPE_INT8;
    inv.layout   = LITENPU_IO_LAYOUT_NCHW;
    inv.ndim     = 4u;
    inv.shape[0] = 1; inv.shape[1] = 4; inv.shape[2] = 4; inv.shape[3] = 4;

    litenpu_tensor_view_init(&outv);
    outv.data     = q_out;
    outv.dtype    = LITENPU_DTYPE_INT8;
    outv.layout   = LITENPU_IO_LAYOUT_NCHW;
    outv.ndim     = 4u;
    outv.shape[0] = 1; outv.shape[1] = 4; outv.shape[2] = 4; outv.shape[3] = 4;

    /* 1. Tensor count validation is preserved ahead of Phase 5 deferral. */
    rc = litenpu_session_run(sess, &inv, 0u, &outv, 1u, &stats);
    assert(rc == LITENPU_ERR_INVALID_ARG);
    assert(strlen(litenpu_session_last_error(sess)) > 0u);
    rc = litenpu_session_run(sess, &inv, 1u, &outv, 2u, &stats);
    assert(rc == LITENPU_ERR_INVALID_ARG);
    assert(strlen(litenpu_session_last_error(sess)) > 0u);

    /* 2. Valid v6 session run returns deterministic Phase 5 UNSUPPORTED_OP. */
    rc = litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats);
    assert(rc == LITENPU_ERR_UNSUPPORTED_OP);
    assert(strstr(litenpu_session_last_error(sess), "Phase 5") != NULL);

    memset(&ah, 0xAA, sizeof(ah));
    rc = litenpu_session_run_async(sess, &inv, 1u, &outv, 1u, &ah);
    assert(rc == LITENPU_ERR_UNSUPPORTED_OP);
    assert(ah.handle_id == 0u);
    assert(strstr(litenpu_session_last_error(sess), "Phase 5") != NULL);

    item.inputs  = &inv;
    item.num_in  = 1u;
    item.outputs = &outv;
    item.num_out = 1u;
    assert(litenpu_session_run_batch(sess, &item, 1u, 0u, &stats) == LITENPU_ERR_UNSUPPORTED_OP);
    assert(litenpu_session_run_batch(sess, &item, 0u, 0u, &stats) == LITENPU_ERR_INVALID_ARG);
    assert(litenpu_session_run_batch(sess, NULL, 1u, 0u, &stats) == LITENPU_ERR_NULL_PTR);

    /* 3. Delegate execute shares Phase 4 session load/count contract. */
    assert(litenpu_delegate_init("mock://?features=0xf&onchip_kb=64", pkg, pkg_sz, NULL, &dlg)
           == LITENPU_OK && dlg != NULL);
    assert(litenpu_delegate_num_inputs(dlg) == 1u && litenpu_delegate_num_outputs(dlg) == 1u);
    assert(litenpu_delegate_execute(dlg, &inv, 1u, &outv, 1u, &stats) == LITENPU_ERR_UNSUPPORTED_OP);
    assert(strstr(litenpu_delegate_last_error(dlg), "Phase 5") != NULL);
    assert(litenpu_delegate_execute(dlg, &inv, 1u, &outv, 2u, &stats) == LITENPU_ERR_INVALID_ARG);
    assert(strlen(litenpu_delegate_last_error(dlg)) > 0u);
    litenpu_delegate_destroy(dlg);
    dlg = NULL;

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    printf("PASS SESSION_V6_LOAD_INFO_IO_AND_PHASE5_DEFER\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        obj_dir = work / "objs"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bin_path = work / "test_session_layout_val"

        common_srcs  = sorted(com_dir.glob("*.c"))
        backend_srcs = [
            bak_dir / "linux_platform.c",
            bak_dir / "linux_file_io.c",
            bak_dir / "backend_mock.c",
            bak_dir / "mock_tile_exec.c",
        ]
        objs: list[Path] = []
        for src in [harness_c, *common_srcs, *backend_srcs]:
            obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
            is_backend = src.parent == bak_dir
            cmd = [
                cc,
                "-std=gnu99" if is_backend else "-std=c99",
                "-D_DEFAULT_SOURCE",
                "-D_POSIX_C_SOURCE=200809L",
                "-DLITENPU_PROFILE_BAREMETAL=0",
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
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            subprocess.run(cmd, env=_sanitizer_env(), check=True, capture_output=True, text=True)
            objs.append(obj)

        subprocess.run(
            [cc, "-fsanitize=address,undefined", *(str(o) for o in objs), "-lm", "-pthread", "-o", str(bin_path)],
            env=_sanitizer_env(),
            check=True,
            capture_output=True,
            text=True,
        )
        proc = subprocess.run(
            [str(bin_path), str(pkg_path)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Session layout validation ASAN/UBSAN failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS SESSION_V6_LOAD_INFO_IO_AND_PHASE5_DEFER", proc.stdout)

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
