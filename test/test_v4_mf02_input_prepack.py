#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-02 regression tests: v6 input prepack contract (no graph CPU entry PAD).

Covers:
  * compiler prepack metadata for unaligned spatial entry channels (C=1/3/7, INT8/UINT8/asym/W4,
    baseline+sensitivity) with no `entry_ch_align_pad` CPU fallback layer, emitted into v6 LCP2
    `V6IoRecord`s and OpRecords;
  * canonical prepack behavior for multi-consumer entry graphs (no legacy CPU PAD fallback);
  * emulator + IR 0-ULP parity against GraphIR evaluator (v6 `GoldenTileEmulator`);
  * Phase 4 runtime v6 load/info/IO/prepack metadata, v4/v5/ABI/corrupt clean rejection and
    deterministic Phase 5 execution deferral (`LITENPU_ERR_UNSUPPORTED_OP` = -9) via the C
    driver harness (production prepack execution/staging is Phase 5 work);
  * adapter `disabled` partitioner no longer blocked by entry channel PAD;
  * synthetic constant-GEMM entry consumer weight zero-extension at lowerer level.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper

from litenpu.common import (
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    PackageIOBinding,
    compute_crc32,
    get_build_dir,
    get_tool_env,
    io_binding_storage_bytes,
    prepack_io_bytes,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    parse_package,
    plan_payload as pp,
    plan_schema as ps,
)
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.lowering_passes import _insert_spatial2d_entry_pad_if_needed
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from litenpu.adapters.executorch.aot_partitioner import compile_subgraph_to_delegate_blob
from test.harness import OnnxQDQGraphBuilder, run_ir_reference
from test.harness.distributions import generate_distribution_sample, quantize_for_graph
from test.profiling.adapter_analysis import analyze_driver_static
from test.profiling.structural import profile_structure


def _build_conv_model(
    *,
    in_c: int = 3,
    out_c: int = 32,
    h: int = 4,
    w: int = 4,
    act_dtype: DType = DType.INT8,
    in_zp: int = -4,
    w_bits: int = 8,
    is_uint_w: bool = False,
    asym_w_zp: bool = False,
    group_size: int = 0,
    seed: int = 123,
    in_scale: float = 0.025,
    name: str = "prepack_conv",
):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(name, act_dtype=act_dtype)
    x = b.qdq("X", "in", in_scale, in_zp)
    y = b.conv2d(
        rng, x, "c0", in_c, out_c, kh=3, kw=3, stride=1, pad=1, act=None,
        w_bits=w_bits, is_uint_w=is_uint_w, asym_w_zp=asym_w_zp, group_size=group_size,
    )
    return b.finalize("X", (1, in_c, h, w), y, (1, out_c, h, w))


def _op_records(comp) -> tuple[pp.OpRecord, ...]:
    regions = pp.split_constants_regions(comp.parsed.constants)
    return pp.unpack_op_records(regions["op_records"], len(comp.parsed.steps))


def _v6_io_records(comp) -> tuple[pp.V6IoRecord, ...]:
    regions = pp.split_constants_regions(comp.parsed.constants)
    return pp.unpack_v6_io_records(regions["io_records"], len(comp.io_bindings))


def _fnv1a64(data: bytes) -> int:
    h = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _section_entries(raw: bytes | bytearray) -> list[dict[str, int]]:
    count = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT))[0]
    dir_off = int(ps.PKG_V6_DIRECTORY_OFFSET)
    out = []
    for idx in range(int(count)):
        pos = dir_off + idx * int(ps.SECTION_ENTRY_BYTES)
        sid, flags, offset, size, alignment, crc32, reserved, h = struct.unpack_from(
            "<HHIIIIIQ", raw, pos
        )
        out.append({
            "pos": pos, "section_id": int(sid), "flags": int(flags),
            "offset": int(offset), "size": int(size), "alignment": int(alignment),
            "crc32": int(crc32), "reserved": int(reserved), "hash": int(h),
        })
    return out


def _section_entry(raw: bytes | bytearray, section_id: int) -> dict[str, int]:
    for entry in _section_entries(raw):
        if entry["section_id"] == int(section_id):
            return entry
    raise AssertionError(f"section {section_id} not found")


def _repair_section_and_payload(raw: bytearray, section_id: int) -> None:
    entry = _section_entry(raw, section_id)
    payload = bytes(raw[entry["offset"]:entry["offset"] + entry["size"]])
    struct.pack_into(
        "<I", raw, entry["pos"] + int(ps.LP_SECTION_ENTRY_OFFSET_CRC32),
        int(compute_crc32(payload)),
    )
    struct.pack_into(
        "<Q", raw, entry["pos"] + int(ps.LP_SECTION_ENTRY_OFFSET_HASH),
        _fnv1a64(payload),
    )
    hdr_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE))[0]
    total_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE))[0]
    body = bytes(raw[int(hdr_size):int(total_size)])
    struct.pack_into(
        "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
        int(compute_crc32(body)),
    )


def _mutate_abi(pkg_bytes: bytes, abi_version: int) -> bytes:
    out = bytearray(pkg_bytes)
    struct.pack_into("<I", out, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), int(abi_version))
    return bytes(out)


def _mutate_magic(pkg_bytes: bytes, magic: int) -> bytes:
    out = bytearray(pkg_bytes)
    struct.pack_into("<I", out, int(ps.LP_PKG_V6_HEADER_OFFSET_MAGIC), int(magic))
    return bytes(out)


def _mutate_constants(pkg_bytes: bytes, rel_off: int, new_bytes: bytes) -> bytes:
    out = bytearray(pkg_bytes)
    entry = _section_entry(out, int(ps.SECTION_ID_CONSTANTS))
    start = entry["offset"] + int(rel_off)
    out[start:start + len(new_bytes)] = new_bytes
    _repair_section_and_payload(out, int(ps.SECTION_ID_CONSTANTS))
    return bytes(out)


def _mutate_io_record(pkg_bytes: bytes, index: int, field_off: int, new_bytes: bytes) -> bytes:
    out = bytearray(pkg_bytes)
    entry = _section_entry(out, int(ps.SECTION_ID_CONSTANTS))
    constants = bytes(out[entry["offset"]:entry["offset"] + entry["size"]])
    chdr = pp.unpack_constants_header(constants)
    rec_off = int(chdr.io_records_offset) + int(index) * int(pp.V6_IO_RECORD_BYTES) + int(field_off)
    return _mutate_constants(bytes(out), rec_off, bytes(new_bytes))


def _compile_driver_harness(work: Path, src_text: str) -> Path:
    cc = os.environ.get("CC") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("Host C compiler (CC / gcc) required")
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    src = work / "mf02_harness.c"
    src.write_text(src_text, encoding="utf-8")
    obj_dir = work / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    srcs = [src] + sorted(com_dir.glob("*.c")) + [
        bak_dir / "linux_platform.c",
        bak_dir / "linux_file_io.c",
        bak_dir / "backend_mock.c",
        bak_dir / "mock_tile_exec.c",
    ]
    objs = []
    for s in srcs:
        obj = obj_dir / (s.parent.name + "_" + s.stem + ".o")
        is_backend = s.parent == bak_dir
        cmd = [
            cc,
            "-std=gnu99" if is_backend else "-std=c99",
            "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
            "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
            "-c", str(s), "-o", str(obj),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Compile failed for {s.name}:\n{proc.stderr}")
        objs.append(obj)
    out = work / "mf02_harness"
    proc = subprocess.run(
        [cc, "-O1", *[str(o) for o in objs], "-pthread", "-lm", "-o", str(out)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed:\n{proc.stderr}")
    return out


_HARNESS_C = r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

#define EXPECT_PHASE5_RC (-9)

static uint8_t *read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = 0u;
    assert(fp != NULL);
    assert(fseek(fp, 0L, SEEK_END) == 0);
    sz = ftell(fp);
    assert(sz >= 0L);
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    assert(buf != NULL);
    if (sz > 0L) {
        assert(fread(buf, 1u, (size_t)sz, fp) == (size_t)sz);
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static int all_zero(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (b[i] != 0u) {
            return 0;
        }
    }
    return 1;
}

static void reset_view(litenpu_tensor_view_t *v)
{
    litenpu_tensor_view_init(v);
}

static int run_prepack_case(int argc, char **argv)
{
    if (argc != 14) {
        fprintf(stderr, "bad prepack args %d\n", argc);
        return 2;
    }
    const char *pkg_path     = argv[2];
    uint32_t exp_in_dtype    = (uint32_t)strtoul(argv[3], NULL, 0);
    int      exp_in_zp       = (int)strtol(argv[4], NULL, 0);
    uint32_t exp_kind        = (uint32_t)strtoul(argv[5], NULL, 0);
    uint32_t exp_pad_value   = (uint32_t)strtoul(argv[6], NULL, 0);
    uint32_t exp_logical_b   = (uint32_t)strtoul(argv[7], NULL, 0);
    uint32_t exp_storage_b   = (uint32_t)strtoul(argv[8], NULL, 0);
    uint32_t exp_row_stride  = (uint32_t)strtoul(argv[9], NULL, 0);
    uint32_t exp_in_ch       = (uint32_t)strtoul(argv[10], NULL, 0);
    uint32_t exp_out_ch      = (uint32_t)strtoul(argv[11], NULL, 0);
    uint32_t exp_out_b       = (uint32_t)strtoul(argv[12], NULL, 0);
    uint32_t exp_layers      = (uint32_t)strtoul(argv[13], NULL, 0);

    size_t pkg_len = 0u;
    uint8_t *pkg = read_bin(pkg_path, &pkg_len);

    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_info_t minfo;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info, r_in_info, r_out_info;
    litenpu_run_stats_t stats;
    litenpu_bo_t *in_batch_bo = NULL, *out_batch_bo = NULL;
    litenpu_async_handle_t ah;
    uint8_t *in_fp32 = NULL, *out_buf = NULL, *in_q = NULL, *prepack = NULL;
    uint32_t in_stride, out_stride;
    uint32_t num_layers = 0u, hw_layers = 0u, cpu_layers = 0u, arena_bytes = 0u;
    int rc = 1;

    assert(exp_logical_b > 0u && exp_storage_b >= exp_logical_b && exp_out_b > 0u);

    if (litenpu_open_uri("mock://?features=0xf&onchip_kb=0", NULL, &dev) != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL open mock\n");
        goto done;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL model load\n");
        goto done;
    }
    if (litenpu_model_num_inputs(model) != 1u || litenpu_model_num_outputs(model) != 1u) {
        fprintf(stderr, "FAIL model IO counts\n");
        goto done;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL model io info\n");
        goto done;
    }
    if ((uint32_t)in_info.prepack_kind != exp_kind ||
        (uint32_t)in_info.prepack_pad_value != exp_pad_value ||
        (uint32_t)in_info.byte_size != exp_logical_b ||
        (uint32_t)in_info.row_stride_bytes != exp_row_stride ||
        (uint32_t)in_info.shape[1] != exp_in_ch ||
        (uint32_t)out_info.shape[1] != exp_out_ch ||
        (uint32_t)out_info.byte_size != exp_out_b ||
        (uint32_t)in_info.dtype != exp_in_dtype ||
        (int)in_info.zp != exp_in_zp ||
        in_info.layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
        in_info.ndim != 4u || out_info.ndim != 4u ||
        in_info.name[0] == '\0') {
        fprintf(stderr, "FAIL v6 IO metadata kind=%u pad=%u bytes=%u rs=%u in_c=%u out_c=%u out_b=%u dt=%u zp=%d layout=%u ndim=%u\n",
                (unsigned)in_info.prepack_kind, (unsigned)in_info.prepack_pad_value,
                (unsigned)in_info.byte_size, (unsigned)in_info.row_stride_bytes,
                (unsigned)in_info.shape[1], (unsigned)out_info.shape[1],
                (unsigned)out_info.byte_size, (unsigned)in_info.dtype,
                (int)in_info.zp, (unsigned)in_info.layout, (unsigned)in_info.ndim);
        goto done;
    }
    {
        uint32_t sb = 0u;
        if (litenpu_io_storage_bytes(&in_info, &sb) != 0 || sb != exp_storage_b) {
            fprintf(stderr, "FAIL storage bytes %u != %u\n", (unsigned)sb, (unsigned)exp_storage_b);
            goto done;
        }
    }
    memset(&minfo, 0, sizeof(minfo));
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_layers != exp_layers || minfo.num_inputs != 1u ||
        minfo.num_outputs != 1u || minfo.total_arena_bytes == 0ULL) {
        fprintf(stderr, "FAIL model_get_info layers=%u/%u in=%u out=%u arena=%llu\n",
                minfo.num_layers, exp_layers, minfo.num_inputs, minfo.num_outputs,
                (unsigned long long)minfo.total_arena_bytes);
        goto done;
    }

    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "FAIL session create\n");
        goto done;
    }

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner) != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL runner create\n");
        goto done;
    }
    if (litenpu_runner_num_inputs(runner) != 1u || litenpu_runner_num_outputs(runner) != 1u ||
        litenpu_runner_get_input_info(runner, 0u, &r_in_info) != LITENPU_OK ||
        litenpu_runner_get_output_info(runner, 0u, &r_out_info) != LITENPU_OK ||
        memcmp(&in_info, &r_in_info, sizeof(in_info)) != 0 ||
        memcmp(&out_info, &r_out_info, sizeof(out_info)) != 0) {
        fprintf(stderr, "FAIL runner IO metadata parity\n");
        goto done;
    }
    if (litenpu_runner_get_pkg_summary(runner, &num_layers, &hw_layers, &cpu_layers,
                                       &arena_bytes) != LITENPU_OK ||
        num_layers != exp_layers || (hw_layers + cpu_layers) != num_layers) {
        fprintf(stderr, "FAIL runner summary layers=%u/%u hw=%u cpu=%u\n",
                num_layers, exp_layers, hw_layers, cpu_layers);
        goto done;
    }
    /* Phase 4 defers runtime prepack/executor/baking ownership to Phase 5. */
    if (litenpu_runner_is_pure_hw_single_seg(runner) ||
        litenpu_runner_num_arena_slots(runner) != 0u) {
        fprintf(stderr, "FAIL Phase 4 runner execution metadata must be deferred\n");
        goto done;
    }

    in_fp32 = (uint8_t *)calloc((size_t)exp_logical_b * 4u + 64u, 1u);
    out_buf = (uint8_t *)calloc((size_t)exp_out_b + 64u, 1u);
    in_q = (uint8_t *)calloc((size_t)exp_logical_b + 64u, 1u);
    prepack = (uint8_t *)calloc((size_t)exp_storage_b + 64u, 1u);
    assert(in_fp32 != NULL && out_buf != NULL && in_q != NULL && prepack != NULL);

    /* Runner raw logical + prepacked lengths: deterministic Phase 5 unsupported. */
    memset(&stats, 0xAA, sizeof(stats));
    if (litenpu_runner_run(runner, in_q, exp_logical_b, out_buf, exp_out_b, &stats) != EXPECT_PHASE5_RC ||
        !all_zero(&stats, sizeof(stats))) {
        fprintf(stderr, "FAIL runner_run logical expected -9\n");
        goto done;
    }
    if (litenpu_runner_run(runner, prepack, exp_storage_b, out_buf, exp_out_b, &stats) != EXPECT_PHASE5_RC) {
        fprintf(stderr, "FAIL runner_run prepacked expected -9\n");
        goto done;
    }
    if (!all_zero(out_buf, (size_t)exp_out_b)) {
        fprintf(stderr, "FAIL Phase 4 runner wrote output\n");
        goto done;
    }

    in_stride  = (uint32_t)((exp_logical_b + 63u) & ~63u);
    out_stride = (uint32_t)((exp_out_b + 63u) & ~63u);
    if (in_stride < 64u) in_stride = 64u;
    if (out_stride < 64u) out_stride = 64u;
    if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_stride * 3u, &in_batch_bo) != LITENPU_OK ||
        litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_stride * 3u, &out_batch_bo) != LITENPU_OK) {
        fprintf(stderr, "FAIL batch BO alloc\n");
        goto done;
    }
    if (litenpu_runner_run_batch_bo(runner, in_batch_bo, in_stride, out_batch_bo, out_stride,
                                    3u, 0u, &stats) != EXPECT_PHASE5_RC ||
        !all_zero(litenpu_bo_host_ptr(out_batch_bo), (size_t)out_stride * 3u)) {
        fprintf(stderr, "FAIL runner_run_batch_bo expected -9\n");
        goto done;
    }

    {
        litenpu_tensor_view_t inv, outv;
        uint32_t C = (uint32_t)in_info.shape[1];
        uint32_t H = (uint32_t)in_info.shape[2];
        uint32_t W = (uint32_t)in_info.shape[3];
        uint32_t OC = (uint32_t)out_info.shape[1];
        uint32_t OH = (uint32_t)out_info.shape[2];
        uint32_t OW = (uint32_t)out_info.shape[3];

        /* Session FP32 LOGICAL NCHW view */
        reset_view(&inv);
        inv.data = in_fp32;
        inv.dtype = (uint8_t)LITENPU_DTYPE_FP32;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        inv.ndim = 4u;
        inv.shape[0] = 1; inv.shape[1] = (int64_t)C; inv.shape[2] = (int64_t)H; inv.shape[3] = (int64_t)W;
        reset_view(&outv);
        memset(out_buf, 0, exp_out_b);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        outv.ndim = 4u;
        outv.shape[0] = 1; outv.shape[1] = (int64_t)OC; outv.shape[2] = (int64_t)OH; outv.shape[3] = (int64_t)OW;
        if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != EXPECT_PHASE5_RC ||
            strstr(litenpu_session_last_error(sess), "Phase 5") == NULL ||
            !all_zero(out_buf, (size_t)exp_out_b)) {
            fprintf(stderr, "FAIL session_run FP32 expected Phase 5 -9: %s\n",
                    litenpu_session_last_error(sess));
            goto done;
        }

        /* Session quantized RAW 1D view */
        reset_view(&inv);
        inv.data = in_q;
        inv.dtype = in_info.dtype;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        inv.ndim = 1u;
        inv.shape[0] = (int64_t)exp_logical_b;
        reset_view(&outv);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        outv.ndim = 1u;
        outv.shape[0] = (int64_t)exp_out_b;
        if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != EXPECT_PHASE5_RC) {
            fprintf(stderr, "FAIL session_run RAW expected -9\n");
            goto done;
        }

        /* Session async: deterministic -9, handle zeroed */
        reset_view(&outv);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        outv.ndim = 4u;
        outv.shape[0] = 1; outv.shape[1] = (int64_t)OC; outv.shape[2] = (int64_t)OH; outv.shape[3] = (int64_t)OW;
        reset_view(&inv);
        inv.data = in_fp32;
        inv.dtype = (uint8_t)LITENPU_DTYPE_FP32;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        inv.ndim = 4u;
        inv.shape[0] = 1; inv.shape[1] = (int64_t)C; inv.shape[2] = (int64_t)H; inv.shape[3] = (int64_t)W;
        memset(&ah, 0xAA, sizeof(ah));
        if (litenpu_session_run_async(sess, &inv, 1u, &outv, 1u, &ah) != EXPECT_PHASE5_RC ||
            !all_zero(&ah, sizeof(ah))) {
            fprintf(stderr, "FAIL session_run_async expected -9\n");
            goto done;
        }

        /* Session batch (2 items) */
        {
            litenpu_tensor_view_t ins[2], outs[2];
            litenpu_batch_item_t items[2];
            uint32_t bi;
            for (bi = 0u; bi < 2u; ++bi) {
                reset_view(&ins[bi]);
                ins[bi].data = in_fp32;
                ins[bi].dtype = (uint8_t)LITENPU_DTYPE_FP32;
                ins[bi].layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
                ins[bi].ndim = 4u;
                ins[bi].shape[0] = 1; ins[bi].shape[1] = (int64_t)C;
                ins[bi].shape[2] = (int64_t)H; ins[bi].shape[3] = (int64_t)W;
                reset_view(&outs[bi]);
                outs[bi].data = out_buf;
                outs[bi].dtype = out_info.dtype;
                outs[bi].layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
                outs[bi].ndim = 4u;
                outs[bi].shape[0] = 1; outs[bi].shape[1] = (int64_t)OC;
                outs[bi].shape[2] = (int64_t)OH; outs[bi].shape[3] = (int64_t)OW;
                items[bi].inputs = &ins[bi]; items[bi].num_in = 1u;
                items[bi].outputs = &outs[bi]; items[bi].num_out = 1u;
            }
            if (litenpu_session_run_batch(sess, items, 2u, 0u, &stats) != EXPECT_PHASE5_RC) {
                fprintf(stderr, "FAIL session_run_batch expected -9\n");
                goto done;
            }
        }
    }

    printf("PASS V6_METADATA kind=%u pad=%u logical=%u storage=%u layers=%u phase5_rc=%d\n",
           (unsigned)exp_kind, (unsigned)exp_pad_value,
           (unsigned)exp_logical_b, (unsigned)exp_storage_b,
           (unsigned)exp_layers, EXPECT_PHASE5_RC);
    rc = 0;

done:
    if (in_batch_bo) (void)litenpu_bo_free(dev, in_batch_bo);
    if (out_batch_bo) (void)litenpu_bo_free(dev, out_batch_bo);
    free(in_fp32); free(out_buf); free(in_q); free(prepack);
    if (runner) litenpu_runner_destroy(runner);
    if (sess) litenpu_session_destroy(sess);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(pkg);
    return rc;
}

static int run_reject_case(int argc, char **argv)
{
    if (argc != 4) return 2;
    const char *pkg_path = argv[2];
    int expected_rc = (int)strtol(argv[3], NULL, 0);
    size_t pkg_len = 0u;
    uint8_t *pkg = read_bin(pkg_path, &pkg_len);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    int mrc, rrc;
    if (litenpu_open_uri("mock://?features=0xf&onchip_kb=0", NULL, &dev) != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL REJECT open\n");
        free(pkg);
        return 1;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mrc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rrc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (mrc != expected_rc || rrc != expected_rc || model != NULL || runner != NULL) {
        fprintf(stderr, "FAIL REJECT model_rc=%d runner_rc=%d expected=%d model=%p runner=%p\n",
                mrc, rrc, expected_rc, (void *)model, (void *)runner);
        if (runner) litenpu_runner_destroy(runner);
        if (model) litenpu_model_destroy(model);
        litenpu_close(dev);
        free(pkg);
        return 1;
    }
    printf("PASS REJECT model_rc=%d runner_rc=%d\n", mrc, rrc);
    litenpu_close(dev);
    free(pkg);
    return 0;
}

static int run_rowcopy_case(void)
{
    static const struct {
        uint32_t rows;
        uint32_t lc;
        uint32_t rs;
    } cases[] = {
        { 4u, 3u, 16u },
        { 8u, 7u, 16u },
        { 3u, 16u, 16u },
        { 5u, 1u, 16u },
        { 6u, 5u, 8u },
    };
    static const int shifts[] = {
        -128, -64, -32, -16, -13, -4, -2, -1, 0, 1, 2, 4, 13, 16, 32, 64, 128
    };
    uint8_t buf[1024];
    uint8_t ref[128];
    const int dst_off = 512;
    uint32_t ci, si;
    for (ci = 0u; ci < (uint32_t)(sizeof(cases) / sizeof(cases[0])); ++ci) {
        uint32_t rows = cases[ci].rows;
        uint32_t lc   = cases[ci].lc;
        uint32_t rs   = cases[ci].rs;
        for (si = 0u; si < (uint32_t)(sizeof(shifts) / sizeof(shifts[0])); ++si) {
            int src_off = dst_off + shifts[si];
            uint32_t i, r, k;
            memset(buf, 0xA5, sizeof(buf));
            for (i = 0u; i < rows * lc; ++i) {
                buf[(size_t)src_off + i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
            }
            memcpy(ref, buf + (size_t)src_off, (size_t)(rows * lc));
            litenpu_drv_prepack_rows_u8(
                buf + (size_t)src_off, buf + (size_t)dst_off, rows, lc, rs, 0x7Cu);
            for (r = 0u; r < rows; ++r) {
                for (k = 0u; k < lc; ++k) {
                    if (buf[(size_t)dst_off + (size_t)r * rs + k] != ref[(size_t)r * lc + k]) {
                        fprintf(stderr, "FAIL ROWCOPY case=%u shift=%d row=%u k=%u\n",
                                ci, shifts[si], (unsigned)r, (unsigned)k);
                        return 1;
                    }
                }
                for (k = lc; k < rs; ++k) {
                    if (buf[(size_t)dst_off + (size_t)r * rs + k] != 0x7Cu) {
                        fprintf(stderr, "FAIL ROWCOPY pad case=%u shift=%d row=%u k=%u\n",
                                ci, shifts[si], (unsigned)r, (unsigned)k);
                        return 1;
                    }
                }
            }
        }
    }
    printf("PASS ROWCOPY\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    if (strcmp(argv[1], "prepack") == 0) return run_prepack_case(argc, argv);
    if (strcmp(argv[1], "reject") == 0) return run_reject_case(argc, argv);
    if (strcmp(argv[1], "rowcopy") == 0) return run_rowcopy_case();
    return 2;
}
"""


class TestV4MF02InputPrepack(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=str(base_tmp))
        cls.work = Path(cls._tmp.name)
        cls.harness = _compile_driver_harness(cls.work, _HARNESS_C)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _write(self, name: str, data: bytes | np.ndarray) -> Path:
        p = self.work / name
        p.write_bytes(np.ascontiguousarray(data).tobytes() if isinstance(data, np.ndarray) else bytes(data))
        return p

    def _sample_quant(self, compiled, seed: int = 2026):
        gir = compiled.graph_ir
        sample = generate_distribution_sample(
            "uniform", tuple(int(v) for v in gir.input_nchw_shape),
            float(gir.input_scale), int(gir.input_zp), gir.input_dtype, seed=seed,
        )
        q_in = quantize_for_graph(gir, sample.x_fp32)
        return sample, q_in

    def _run_harness(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.harness), *args],
            capture_output=True, text=True, timeout=120,
            env=get_tool_env(include_vivado=False),
        )

    def test_01_compiler_prepack_contract_and_canonical_multi_consumer(self) -> None:
        for act_dtype, zp in ((DType.INT8, -4), (DType.UINT8, 124)):
            model = _build_conv_model(act_dtype=act_dtype, in_zp=zp, in_c=3, seed=101 + int(zp))
            for cfg_name, max_align in (("baseline", 16), ("sensitivity", 32)):
                cfg = (
                    HardwareConfig(features=HWFeature.CNN)
                    if cfg_name == "baseline"
                    else HardwareConfig(
                        tile_m=16, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
                        dma_bus_width=256, features=HWFeature.CNN,
                    )
                )
                comp = compile_onnx_to_package(model, hw_config=cfg)
                parsed = parse_package(comp.pkg_bytes, hw_config=cfg)
                self.assertEqual(parsed.header.abi_version, 6)
                self.assertNotIn("entry_ch_align_pad", comp.lowered.layer_names)
                self.assertTrue(comp.lowered.layer_names[0].startswith("c0"))
                op0 = _op_records(comp)[0]
                self.assertEqual(int(op0.op_type), int(OpType.CONV2D))
                self.assertTrue(bool(op0.layer_flags & 0x1 | op0.layer_flags & 0x800))
                self.assertTrue(bool(op0.layer_flags & 0x800))  # SPATIAL_IM2COL
                self.assertEqual(int(op0.in_c), max_align)

                io_records = _v6_io_records(comp)
                self.assertEqual(io_records, tuple(comp.io_bindings))
                in_b = next(r for r in io_records if int(r.direction) == 0)
                self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
                self.assertEqual(int(in_b.prepack_pad_value), int(zp) & 0xFF)
                self.assertEqual(int(in_b.shape1), 3)
                self.assertEqual(int(in_b.row_stride_bytes), max_align)
                self.assertEqual(int(in_b.byte_size), 4 * 4 * 3)
                self.assertEqual(int(in_b.layout), IO_LAYOUT_NCHW)
                self.assertEqual(io_binding_storage_bytes(in_b), 4 * 4 * max_align)
                self.assertEqual(int(comp.header.input_bytes), 4 * 4 * 3)
                self.assertGreaterEqual(int(comp.header.arena_bytes), 4 * 4 * max_align)
                self.assertEqual(len(comp.io_bindings), 2)
                self.assertEqual(int(comp.header.num_io_bindings), 2)

                struct = profile_structure(comp, cfg)
                c = struct["compile"]
                self.assertEqual(c["cpu_fallback_layers"], 0)
                self.assertEqual(c["hybrid_layers"], 0)
                self.assertTrue(c["pure_hw_single_seg"])
                self.assertEqual(c["num_steps"], 1)
                self.assertTrue(c["input_prepack_required"])
                self.assertEqual(c["input_storage_bytes"], 4 * 4 * max_align)
                prep = c["input_prepack"]["bindings"][0]
                self.assertEqual(prep["logical_channels"], 3)
                self.assertEqual(prep["padded_channels"], max_align)
                self.assertEqual(prep["prepack_pad_value"], int(zp) & 0xFF)
                self.assertAlmostEqual(prep["channel_expansion"], max_align / 3.0, places=4)
                di = analyze_driver_static(comp, cfg, struct)["direct_io_eligibility"]
                self.assertTrue(di["direct_in_static_eligible"])
                self.assertTrue(di["direct_out_static_eligible"])
                self.assertIn("prepacked caller BO", di["direct_in_reason"])

        # C=1 / C=7 prepack sizes
        for in_c in (1, 7):
            model = _build_conv_model(in_c=in_c, in_zp=-4, seed=200 + in_c)
            comp = compile_onnx_to_package(model, hw_config=HardwareConfig(features=HWFeature.CNN))
            in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
            self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
            self.assertEqual(int(in_b.shape1), in_c)
            self.assertEqual(int(in_b.row_stride_bytes), 16)
            self.assertEqual(int(in_b.prepack_pad_value), (-4) & 0xFF)

        # H=W=1 edge skips spatial entry prepack (H*W <= 1) and has no CPU PAD layer.
        m11 = _build_conv_model(in_c=3, out_c=32, h=1, w=1, in_zp=-4, seed=303)
        c11 = compile_onnx_to_package(m11, hw_config=HardwareConfig(features=HWFeature.CNN))
        b11 = next(r for r in c11.io_bindings if int(r.direction) == 0)
        self.assertEqual(int(b11.prepack_kind), IO_PREPACK_NONE)
        self.assertNotIn("entry_ch_align_pad", c11.lowered.layer_names)

        # Canonical multi-consumer entry: v6 MF-02 prepack applies to the shared entry tensor
        # with no legacy CPU PAD layer and remains 0-ULP against the IR oracle.
        rng = np.random.default_rng(404)
        b = OnnxQDQGraphBuilder("multi_consumer_entry", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -4)
        conv = b.conv2d(rng, x, "c0", 3, 3, kh=3, kw=3, stride=1, pad=1, act=None)
        b.nodes.append(helper.make_node("Relu", [x], ["relu_raw"]))
        relu_q = b.apply_act_qdq("relu_raw", "relu", 0.03, -4, None)
        b.nodes.append(helper.make_node("Add", [conv, relu_q], ["add_raw"]))
        y = b.qdq("add_raw", "out", 0.035, 0)
        m_multi = b.finalize("X", (1, 3, 4, 4), y, (1, 3, 4, 4))
        cfg_multi = HardwareConfig(features=HWFeature.CNN)
        c_multi = compile_onnx_to_package(m_multi, hw_config=cfg_multi)
        self.assertNotIn("entry_ch_align_pad", c_multi.lowered.layer_names)
        b_in = next(r for r in c_multi.io_bindings if int(r.direction) == 0)
        self.assertEqual(int(b_in.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
        self.assertEqual(int(b_in.row_stride_bytes), 16)
        self.assertEqual(int(b_in.prepack_pad_value), (-4) & 0xFF)
        self.assertTrue(
            profile_structure(c_multi, cfg_multi)["compile"]["input_prepack_required"]
        )
        sample_m, q_in_m = self._sample_quant(c_multi, seed=405)
        ir_q_m, _ = run_ir_reference(c_multi, sample_m.x_fp32)
        emu_q_m = np.asarray(
            GoldenTileEmulator(c_multi.pkg_bytes, hw_config=cfg_multi).run(q_in_m, max_k_chunk=65536),
            dtype=np.int8,
        ).reshape(-1)
        np.testing.assert_array_equal(ir_q_m, emu_q_m)

    def test_02_lowerer_gemm_const_entry_consumer_padding(self) -> None:
        hw = HardwareConfig(features=HWFeature.CNN)
        t_in = TensorIR(
            name="X", shape_nhwc=(4, 4, 3), dtype=DType.INT8, zero_point=-4,
            orig_nchw_shape=(1, 3, 4, 4), logical_shape=(1, 3, 4, 4),
        )
        weights_conv = np.zeros((32, 3 * 3 * 3), dtype=np.int8)
        conv = LayerIR(
            name="conv", op_type=OpType.CONV2D, inputs=["X"], output="conv_o",
            in_dtype=DType.INT8, out_dtype=DType.INT8, w_dtype=DType.UINT8,
            in_h=4, in_w=4, in_c=3, out_h=4, out_w=4, out_c=32,
            kernel_shape=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1),
            weights_nhwc_i8=weights_conv,
            w_zp_raw=np.full((32,), 128, dtype=np.uint8),
            in_zp=-4, out_zp=0, in1_scale=0.03, out_scale=0.03,
        )
        gemm = LayerIR(
            name="const_load", op_type=OpType.GEMM, inputs=["X"], output="const_o",
            in_dtype=DType.INT8, out_dtype=DType.INT8, w_dtype=DType.INT8,
            in_h=1, in_w=1, in_c=3, out_h=1, out_w=1, out_c=32,
            weights_nhwc_i8=np.zeros((32, 3), dtype=np.int8),
            w_zp_raw=np.zeros((32,), dtype=np.int8),
            in_zp=-4, out_zp=0, in1_scale=0.03, out_scale=0.03,
        )
        tensors = {
            "X": t_in,
            "conv_o": TensorIR(name="conv_o", shape_nhwc=(4, 4, 32)),
            "const_o": TensorIR(name="const_o", shape_nhwc=(1, 1, 32)),
        }
        layers, tensors_out, specs = _insert_spatial2d_entry_pad_if_needed(
            [conv, gemm], tensors, ["X"], hw,
        )
        self.assertEqual(len(layers), 2)
        self.assertTrue(all(ly.op_type != OpType.PAD for ly in layers))
        self.assertEqual(tensors_out["X"].shape_nhwc, (4, 4, 16))
        self.assertEqual(int(layers[0].in_c), 16)
        self.assertEqual(int(layers[1].in_c), 16)
        self.assertEqual(layers[0].weights_nhwc_i8.shape, (32, 3 * 3 * 16))
        # UINT8 conv padded columns use shifted zero-point raw byte 128 == int8 -128.
        self.assertTrue(np.all(layers[0].weights_nhwc_i8.reshape(32, 3, 3, 16)[:, :, :, 3:] == np.int8(-128)))
        self.assertEqual(layers[1].weights_nhwc_i8.shape, (32, 16))
        self.assertTrue(np.all(layers[1].weights_nhwc_i8[:, 3:] == 0))
        self.assertIn("X", specs)
        self.assertEqual(specs["X"].logical_channels, 3)
        self.assertEqual(specs["X"].padded_channels, 16)
        self.assertEqual(specs["X"].pad_value, 0xFC)

    def test_03_emulator_and_ir_0ulp_across_variants(self) -> None:
        variants = [
            ("int8_c3_base", dict(act_dtype=DType.INT8, in_zp=-4, in_c=3), 16, "baseline"),
            ("int8_c3_sens", dict(act_dtype=DType.INT8, in_zp=-4, in_c=3), 32, "sensitivity"),
            ("uint8_c3_base", dict(act_dtype=DType.UINT8, in_zp=124, in_c=3), 16, "baseline"),
            ("int8_c1_base", dict(act_dtype=DType.INT8, in_zp=-4, in_c=1), 16, "baseline"),
            ("uint8_c7_base", dict(act_dtype=DType.UINT8, in_zp=120, in_c=7), 16, "baseline"),
            ("int8_asym_wzp_c3", dict(act_dtype=DType.UINT8, in_zp=120, in_c=3, asym_w_zp=True), 16, "baseline"),
            ("int4_pc_c3_base", dict(act_dtype=DType.INT8, in_zp=-4, in_c=3, w_bits=4, is_uint_w=False, group_size=0), 16, "baseline"),
            ("uint4_pc_c3_base", dict(act_dtype=DType.INT8, in_zp=-4, in_c=3, w_bits=4, is_uint_w=True, group_size=0), 16, "baseline"),
            ("int4_asym_wzp_c3", dict(act_dtype=DType.INT8, in_zp=-4, in_c=3, w_bits=4, is_uint_w=False, asym_w_zp=True, group_size=0), 16, "baseline"),
            ("uint4_asym_wzp_c3", dict(act_dtype=DType.INT8, in_zp=-4, in_c=3, w_bits=4, is_uint_w=True, asym_w_zp=True, group_size=0), 16, "baseline"),
        ]
        for tag, kw, max_align, cfg_name in variants:
            with self.subTest(tag=tag):
                model = _build_conv_model(seed=500 + len(tag), **kw)
                features = HWFeature.CNN
                if kw.get("w_bits") == 4:
                    features = HWFeature.CNN | HWFeature.LOWBIT
                if cfg_name == "baseline":
                    cfg = HardwareConfig(features=features)
                else:
                    cfg = HardwareConfig(
                        tile_m=16, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
                        dma_bus_width=256, features=features,
                    )
                comp = compile_onnx_to_package(model, hw_config=cfg)
                in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
                self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
                self.assertEqual(int(in_b.row_stride_bytes), max_align)
                self.assertEqual(int(in_b.prepack_pad_value), int(kw["in_zp"]) & 0xFF)
                self.assertEqual(int(_op_records(comp)[0].in_c), max_align)

                sample, q_in = self._sample_quant(comp)
                prepped = np.frombuffer(prepack_io_bytes(in_b, q_in), dtype=np.uint8)
                rows = int(in_b.shape0) * int(in_b.shape2) * int(in_b.shape3)
                rs = int(in_b.row_stride_bytes)
                lc = int(in_b.shape1)
                self.assertEqual(prepped.size, rows * rs)
                self.assertTrue(np.all(prepped.reshape(rows, rs)[:, lc:] == (int(kw["in_zp"]) & 0xFF)))

                ir_q, _ = run_ir_reference(comp, sample.x_fp32)
                emu_out_dt = np.int8 if int(comp.header.output_dtype) == int(DType.INT8) else np.uint8
                emu_q = np.asarray(
                    GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_in, max_k_chunk=65536),
                    dtype=emu_out_dt,
                ).reshape(-1)
                np.testing.assert_array_equal(ir_q, emu_q)

    def test_04_session_runner_v6_metadata_clean_reject_and_phase5_deferral(self) -> None:
        cfg = HardwareConfig(features=HWFeature.CNN)
        for tag, act_dtype, in_zp in (
            ("int8", DType.INT8, -4),
            ("uint8", DType.UINT8, 124),
        ):
            with self.subTest(tag=tag):
                model = _build_conv_model(act_dtype=act_dtype, in_zp=in_zp, in_c=3, out_c=32, seed=700 + int(in_zp))
                comp = compile_onnx_to_package(model, hw_config=cfg)
                parsed = parse_package(comp.pkg_bytes, hw_config=cfg)
                self.assertEqual(parsed.header.abi_version, 6)
                in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
                self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
                sample, q_in_nhwc = self._sample_quant(comp)
                prepacked = prepack_io_bytes(in_b, q_in_nhwc)
                self.assertEqual(len(prepacked), io_binding_storage_bytes(in_b))
                # Python v6 oracle remains 0-ULP; runtime prepack execution is Phase 5 deferred.
                out_nhwc = np.asarray(
                    GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_in_nhwc, max_k_chunk=65536)
                ).reshape(-1)
                self.assertEqual(out_nhwc.size, int(comp.header.output_bytes))

                prefix = f"{tag}_"
                num_layers = len(comp.parsed.steps)
                args = [
                    "prepack",
                    str(self._write(prefix + "model.pkg.bin", comp.pkg_bytes)),
                    str(int(in_b.dtype)),
                    str(int(in_b.zp)),
                    str(int(in_b.prepack_kind)),
                    str(int(in_b.prepack_pad_value)),
                    str(int(in_b.byte_size)),
                    str(io_binding_storage_bytes(in_b)),
                    str(int(in_b.row_stride_bytes)),
                    str(int(in_b.shape1)),
                    str(int(next(r for r in comp.io_bindings if int(r.direction) == 1).shape1)),
                    str(int(comp.header.output_bytes)),
                    str(num_layers),
                ]
                proc = self._run_harness(args)
                self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
                self.assertIn("PASS V6_METADATA", proc.stdout)
                self.assertIn("phase5_rc=-9", proc.stdout)

        # v6-only clean rejects: legacy v4/v5 ABI, bad magic, invalid IO metadata and bounds.
        model = _build_conv_model(act_dtype=DType.INT8, in_zp=-4, in_c=3, out_c=32, seed=750)
        comp = compile_onnx_to_package(model, hw_config=cfg)
        self.assertEqual(comp.parsed.header.abi_version, 6)
        rejects = [
            ("abi_v4", _mutate_abi(comp.pkg_bytes, 4), -4),
            ("abi_v5", _mutate_abi(comp.pkg_bytes, 5), -4),
            ("abi_v3", _mutate_abi(comp.pkg_bytes, 3), -4),
            ("abi_unknown", _mutate_abi(comp.pkg_bytes, 99), -4),
            ("bad_magic", _mutate_magic(comp.pkg_bytes, 0x12345678), -3),
            ("bad_io_dtype", _mutate_io_record(comp.pkg_bytes, 0, 1, bytes([0])), -26),
            ("bad_io_direction", _mutate_io_record(comp.pkg_bytes, 0, 0, bytes([7])), -26),
            ("io_arena_oob", _mutate_io_record(comp.pkg_bytes, 0, 4, struct.pack("<I", 0x7FFFFFFF)), -14),
            ("lcp2_magic", _mutate_constants(comp.pkg_bytes, 0, b"BAD!"), -26),
        ]
        for label, pkg_bad, expected_rc in rejects:
            with self.subTest(reject=label):
                proc = self._run_harness([
                    "reject", str(self._write(f"reject_{label}.pkg.bin", pkg_bad)), str(expected_rc),
                ])
                self.assertEqual(proc.returncode, 0, msg=f"{label}: {proc.stdout}\n{proc.stderr}")
                self.assertIn(f"PASS REJECT model_rc={expected_rc} runner_rc={expected_rc}", proc.stdout)

    def test_05_adapter_disabled_policy_accepts_prepack_entry(self) -> None:
        model = _build_conv_model(in_c=3, out_c=32, in_zp=-4, seed=1001)
        cfg = HardwareConfig(features=HWFeature.CNN)
        comp = compile_onnx_to_package(model, hw_config=cfg)
        self.assertNotIn("entry_ch_align_pad", comp.lowered.layer_names)
        part = partition_onnx_for_litenpu(model, hw_config=cfg, fallback_policy="disabled")
        custom = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(custom), 1)
        pkg_attr = next((a for a in custom[0].attribute if a.name == "litenpu_pkg_blob"), None)
        self.assertIsNotNone(pkg_attr)
        parsed_blob = parse_package(bytes(pkg_attr.s), hw_config=cfg)
        self.assertEqual(parsed_blob.header.abi_version, 6)
        blob = compile_subgraph_to_delegate_blob(model, hw_config=cfg, fallback_policy="disabled")
        self.assertGreater(len(blob), 16)

    def test_07_prepack_rowcopy_overlap_driver(self) -> None:
        proc = self._run_harness(["rowcopy"])
        self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("PASS ROWCOPY", proc.stdout)

    def test_08_emulator_extreme_quant_and_validation_parity(self) -> None:
        cfg = HardwareConfig(features=HWFeature.CNN)
        cases = (
            ("uint8_pos", DType.UINT8, 124, 1.0e30, 255),
            ("int8_neg", DType.INT8, -4, -1.0e30, -128),
        )
        for tag, act_dtype, in_zp, xval, rawq in cases:
            with self.subTest(tag=tag):
                model = _build_conv_model(
                    in_c=3, out_c=32, act_dtype=act_dtype, in_zp=in_zp, seed=1080 + int(in_zp),
                )
                comp = compile_onnx_to_package(model, hw_config=cfg)
                in_b = next(r for r in comp.io_bindings if int(r.direction) == 0)
                q_raw = np.frombuffer(bytes([rawq & 0xFF]) * int(in_b.byte_size), dtype=np.uint8)
                emu_out = np.asarray(
                    GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_raw, max_k_chunk=65536)
                ).reshape(-1)
                fp32_shape = (
                    int(in_b.shape0), int(in_b.shape1), int(in_b.shape2), int(in_b.shape3),
                )
                fp32_nchw = np.full(fp32_shape, xval, dtype=np.float32)
                ir_q, _ = run_ir_reference(comp, fp32_nchw)
                out_np_dt = np.uint8 if int(comp.header.output_dtype) == int(DType.UINT8) else np.int8
                np.testing.assert_array_equal(ir_q, emu_out.astype(out_np_dt).reshape(-1))

        # Python helper validation parity: reject non-INT8/UINT8 dtype and >32-bit storage.
        for dt in (DType.INT4, DType.UINT4):
            bad_b = PackageIOBinding(
                direction=0, dtype=int(dt), ndim=2, byte_size=16, row_stride_bytes=16,
                shape0=4, shape1=4, shape2=1, shape3=1, layout=IO_LAYOUT_RAW,
                prepack_kind=IO_PREPACK_CH_PAD_NHWC, prepack_pad_value=0,
            )
            with self.assertRaises(ValueError):
                io_binding_storage_bytes(bad_b)
            with self.assertRaises(ValueError):
                prepack_io_bytes(bad_b, bytes(16))
        big_b = PackageIOBinding(
            direction=0, dtype=int(DType.INT8), ndim=2, byte_size=1 << 20, row_stride_bytes=4096,
            shape0=1 << 20, shape1=1, shape2=1, shape3=1, layout=IO_LAYOUT_RAW,
            prepack_kind=IO_PREPACK_CH_PAD_NHWC, prepack_pad_value=0,
        )
        with self.assertRaises(ValueError):
            io_binding_storage_bytes(big_b)

    def test_09_lowerer_uint8_default_wzp_none_prepack_weight_extension(self) -> None:
        hw = HardwareConfig(features=HWFeature.CNN)
        t_in = TensorIR(
            name="X", shape_nhwc=(4, 4, 3), dtype=DType.INT8, zero_point=-4,
            orig_nchw_shape=(1, 3, 4, 4), logical_shape=(1, 3, 4, 4),
        )
        conv = LayerIR(
            name="conv_u8w_none_zp", op_type=OpType.CONV2D, inputs=["X"], output="conv_o",
            in_dtype=DType.INT8, out_dtype=DType.INT8, w_dtype=DType.UINT8,
            in_h=4, in_w=4, in_c=3, out_h=4, out_w=4, out_c=32,
            kernel_shape=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1),
            weights_nhwc_i8=np.zeros((32, 3 * 3 * 3), dtype=np.int8),
            w_zp_raw=None,
            in_zp=-4, out_zp=0, in1_scale=0.03, out_scale=0.03,
        )
        tensors = {
            "X": t_in,
            "conv_o": TensorIR(name="conv_o", shape_nhwc=(4, 4, 32)),
        }
        layers_out, tensors_out, specs = _insert_spatial2d_entry_pad_if_needed(
            [conv], tensors, ["X"], hw,
        )
        self.assertEqual(len(layers_out), 1)
        self.assertEqual(tensors_out["X"].shape_nhwc, (4, 4, 16))
        self.assertEqual(int(layers_out[0].in_c), 16)
        self.assertEqual(layers_out[0].weights_nhwc_i8.shape, (32, 3 * 3 * 16))
        w4d = layers_out[0].weights_nhwc_i8.reshape(32, 3, 3, 16)
        self.assertTrue(np.all(w4d[:, :, :, 3:] == np.int8(-128)))
        self.assertIn("X", specs)
        self.assertEqual(specs["X"].logical_channels, 3)
        self.assertEqual(specs["X"].padded_channels, 16)


if __name__ == "__main__":
    unittest.main()
