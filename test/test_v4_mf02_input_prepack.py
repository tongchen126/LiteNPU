#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-02 regression tests: Package ABI v5 input prepack contract (no graph CPU entry PAD).

Covers:
  * compiler prepack metadata for unaligned spatial entry channels (C=1/3/7, INT8/UINT8/asym/W4,
    baseline+sensitivity) with no `entry_ch_align_pad` CPU fallback layer;
  * legacy fallback PAD only for multi-consumer entry graphs (old-style v4 package compatibility);
  * emulator + host C99 runtime 0-ULP parity against GraphIR evaluator;
  * runner/session ABI (logical vs prepacked input bytes, FP32/quantized/LOGICAL/RAW views,
    async + batch fastpaths, BO-backed views);
  * adapter `disabled` partitioner no longer blocked by entry channel PAD;
  * synthetic constant-GEMM entry consumer weight zero-extension at lowerer level.
"""

from __future__ import annotations

import ctypes
import dataclasses
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper

from litenpu.common import (
    IO_DIR_OUTPUT,
    IO_LAYOUT_RAW,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageHeader,
    PackageIOBinding,
    align_up,
    compute_crc32,
    get_build_dir,
    get_tool_env,
    io_binding_storage_bytes,
    pack_package_io_bindings,
    package_trailer_layout,
    prepack_io_bytes,
    unpack_package_io_bindings,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    extract_onnx_qdq_graph,
    lower_graph_ir,
    parse_package,
    quantize_input_nchw_to_nhwc,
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
from test.harness import AlignedBuffer, CContext, LITENPU_OK, OnnxQDQGraphBuilder
from test.harness.backends import HostCSWRuntime, run_ir_reference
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


def _make_v4_package(pkg_bytes: bytes) -> bytes:
    """Re-tag a v5 package header as legacy v4 (keeping v4-compatible trailer bytes / CRC refresh)."""
    hdr, _layers, _w, _e = parse_package(pkg_bytes)
    hdr4 = dataclasses.replace(hdr, abi_version=LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED)
    payload_end = len(pkg_bytes)
    hdr4.payload_crc32 = compute_crc32(pkg_bytes[64:payload_end])
    return hdr4.pack() + pkg_bytes[64:]


def _rebuild_package(
    pkg_bytes: bytes,
    *,
    layer0_flags: int | None = None,
    layer0_in2_off: int | None = None,
    arena_bytes: int | None = None,
    bindings: list[PackageIOBinding] | None = None,
) -> bytes:
    """Mutate header/layer0/trailer fields and recompute canonical package CRC."""
    hdr, layers, _w, _e = parse_package(pkg_bytes)
    old_trailer_off, _old_cnt, _old_expected = package_trailer_layout(hdr)
    base = bytearray(pkg_bytes[:old_trailer_off])
    if layer0_flags is not None:
        layers[0] = dataclasses.replace(layers[0], flags=int(layer0_flags))
    if layer0_in2_off is not None:
        layers[0] = dataclasses.replace(layers[0], in2_arena_off=int(layer0_in2_off))
    for i, ly in enumerate(layers):
        base[64 + i * 64: 64 + (i + 1) * 64] = ly.pack()
    if bindings is None:
        bindings = unpack_package_io_bindings(pkg_bytes, hdr)
    new_hdr = dataclasses.replace(
        hdr,
        arena_bytes=int(hdr.arena_bytes if arena_bytes is None else arena_bytes),
        reserved_u8=len(bindings),
    )
    full = bytearray(base)
    if bindings:
        full.extend(pack_package_io_bindings(bindings))
    new_hdr.payload_crc32 = compute_crc32(bytes(full[64:]))
    full[:64] = new_hdr.pack()
    assert len(full) == package_trailer_layout(new_hdr)[2]
    return bytes(full)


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

static void reset_view(litenpu_tensor_view_t *v)
{
    litenpu_tensor_view_init(v);
}

static int run_prepack_case(int argc, char **argv)
{
    if (argc != 16) {
        fprintf(stderr, "bad prepack args %d\n", argc);
        return 2;
    }
    const char *pkg_path   = argv[2];
    const char *in_nhwc_p  = argv[3];
    const char *in_nchw_p  = argv[4];
    const char *in_fp32_p  = argv[5];
    const char *prepack_p  = argv[6];
    const char *exp_nhwc_p = argv[7];
    const char *exp_nchw_p = argv[8];
    uint32_t exp_prepack_kind = (uint32_t)strtoul(argv[9], NULL, 0);
    uint32_t exp_pad_value    = (uint32_t)strtoul(argv[10], NULL, 0);
    uint32_t exp_logical_b    = (uint32_t)strtoul(argv[11], NULL, 0);
    uint32_t exp_storage_b    = (uint32_t)strtoul(argv[12], NULL, 0);
    uint32_t exp_in_ch        = (uint32_t)strtoul(argv[13], NULL, 0);
    uint32_t exp_out_ch       = (uint32_t)strtoul(argv[14], NULL, 0);
    uint32_t exp_hw           = (uint32_t)strtoul(argv[15], NULL, 0);

    size_t pkg_len, in_nhwc_len, in_nchw_len, in_fp32_len, prepack_len, exp_nhwc_len, exp_nchw_len;
    uint8_t *pkg = read_bin(pkg_path, &pkg_len);
    uint8_t *in_nhwc = read_bin(in_nhwc_p, &in_nhwc_len);
    uint8_t *in_nchw = read_bin(in_nchw_p, &in_nchw_len);
    uint8_t *in_fp32 = read_bin(in_fp32_p, &in_fp32_len);
    uint8_t *prepack = read_bin(prepack_p, &prepack_len);
    uint8_t *exp_nhwc = read_bin(exp_nhwc_p, &exp_nhwc_len);
    uint8_t *exp_nchw = read_bin(exp_nchw_p, &exp_nchw_len);

    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_run_stats_t stats;
    uint32_t out_b = exp_nhwc_len;
    uint32_t in_lb = exp_logical_b;
    uint32_t in_sb = exp_storage_b;
    uint8_t *out_buf = NULL;
    litenpu_bo_t *in_batch_bo = NULL, *out_batch_bo = NULL;
    litenpu_bo_t *in_view_bo = NULL;
    uint32_t in_stride = 0u, out_stride = 0u;
    int rc = 1;

    assert(in_nhwc_len == in_lb);
    assert(in_nchw_len == in_lb);
    assert(in_fp32_len == (size_t)in_lb * 4u);
    assert(prepack_len == in_sb);
    assert(exp_nhwc_len == exp_nchw_len);
    assert(exp_hw == 1u);
    (void)exp_hw;
    (void)exp_in_ch;
    (void)exp_out_ch;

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
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL model io info\n");
        goto done;
    }
    if ((uint32_t)in_info.prepack_kind != exp_prepack_kind ||
        (uint32_t)in_info.prepack_pad_value != exp_pad_value ||
        (uint32_t)in_info.byte_size != exp_logical_b ||
        (uint32_t)in_info.shape[1] != exp_in_ch ||
        (uint32_t)out_info.shape[1] != exp_out_ch ||
        (uint32_t)out_info.byte_size != out_b) {
        fprintf(stderr, "FAIL prepack/io metadata kind=%u pad=%u bytes=%u in_c=%u out_c=%u out_b=%u\n",
                (unsigned)in_info.prepack_kind, (unsigned)in_info.prepack_pad_value,
                (unsigned)in_info.byte_size, (unsigned)in_info.shape[1],
                (unsigned)out_info.shape[1], (unsigned)out_info.byte_size);
        goto done;
    }
    {
        uint32_t sb = 0u;
        if (litenpu_io_storage_bytes(&in_info, &sb) != 0 || sb != exp_storage_b) {
            fprintf(stderr, "FAIL storage bytes %u != %u\n", (unsigned)sb, (unsigned)exp_storage_b);
            goto done;
        }
    }

    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "FAIL session create\n");
        goto done;
    }

    out_buf = (uint8_t *)calloc((size_t)out_b + 64u, 1u);
    assert(out_buf != NULL);

    /* 1) Runner raw API: logical native NHWC bytes (byte_size = logical) */
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner) != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL runner create\n");
        goto done;
    }
    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        fprintf(stderr, "FAIL expected pure_hw_single_seg\n");
        goto done;
    }
    memset(out_buf, 0, out_b);
    if (litenpu_runner_run(runner, in_nhwc, in_lb, out_buf, out_b, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run logical rc\n");
        goto done;
    }
    if (memcmp(out_buf, exp_nhwc, out_b) != 0) {
        fprintf(stderr, "FAIL runner_run logical 0-ULP\n");
        goto done;
    }
    if (stats.cpu_fallback_layers != 0u || stats.hw_layers != exp_hw) {
        fprintf(stderr, "FAIL runner stats cpu=%u hw=%u\n",
                (unsigned)stats.cpu_fallback_layers, (unsigned)stats.hw_layers);
        goto done;
    }

    /* 2) Runner raw API: prepacked storage bytes (byte_size = storage) */
    memset(out_buf, 0, out_b);
    if (litenpu_runner_run(runner, prepack, in_sb, out_buf, out_b, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run prepacked rc\n");
        goto done;
    }
    if (memcmp(out_buf, exp_nhwc, out_b) != 0) {
        fprintf(stderr, "FAIL runner_run prepacked 0-ULP\n");
        goto done;
    }

    /* 3) Runner batch BO path (logical frames; runner prepacks per frame into arena slots) */
    in_stride  = (uint32_t)((in_lb + 63u) & ~63u);
    out_stride = (uint32_t)((out_b + 63u) & ~63u);
    if (in_stride < 64u) in_stride = 64u;
    if (out_stride < 64u) out_stride = 64u;
    if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_stride * 3u, &in_batch_bo) != LITENPU_OK ||
        litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_stride * 3u, &out_batch_bo) != LITENPU_OK) {
        fprintf(stderr, "FAIL batch BO alloc\n");
        goto done;
    }
    for (uint32_t f = 0u; f < 3u; ++f) {
        memcpy((uint8_t *)litenpu_bo_host_ptr(in_batch_bo) + (size_t)f * in_stride, in_nhwc, in_lb);
    }
    memset(litenpu_bo_host_ptr(out_batch_bo), 0, (size_t)out_stride * 3u);
    if (litenpu_runner_run_batch_bo(runner, in_batch_bo, in_stride, out_batch_bo, out_stride,
                                    3u, 0u, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL runner_run_batch_bo rc\n");
        goto done;
    }
    for (uint32_t f = 0u; f < 3u; ++f) {
        if (memcmp((uint8_t *)litenpu_bo_host_ptr(out_batch_bo) + (size_t)f * out_stride,
                   exp_nhwc, out_b) != 0) {
            fprintf(stderr, "FAIL runner_run_batch_bo 0-ULP frame %u\n", (unsigned)f);
            goto done;
        }
    }

    {
        litenpu_tensor_view_t inv, outv;
        litenpu_async_handle_t ah;
        uint32_t C = (uint32_t)in_info.shape[1];
        uint32_t H = (uint32_t)in_info.shape[2];
        uint32_t W = (uint32_t)in_info.shape[3];
        uint32_t OC = (uint32_t)out_info.shape[1];
        uint32_t OH = (uint32_t)out_info.shape[2];
        uint32_t OW = (uint32_t)out_info.shape[3];

        /* 4) Session sync: FP32 LOGICAL NCHW view -> fused quantize+transpose+prepack */
        reset_view(&inv);
        inv.data = in_fp32;
        inv.dtype = (uint8_t)LITENPU_DTYPE_FP32;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        inv.ndim = 4u;
        inv.shape[0] = 1; inv.shape[1] = (int64_t)C; inv.shape[2] = (int64_t)H; inv.shape[3] = (int64_t)W;
        reset_view(&outv);
        memset(out_buf, 0, out_b);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        outv.ndim = 4u;
        outv.shape[0] = 1; outv.shape[1] = (int64_t)OC; outv.shape[2] = (int64_t)OH; outv.shape[3] = (int64_t)OW;
        if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "FAIL session FP32 LOGICAL NCHW rc: %s\n", litenpu_session_last_error(sess));
            goto done;
        }
        if (memcmp(out_buf, exp_nchw, out_b) != 0) {
            fprintf(stderr, "FAIL session FP32 LOGICAL NCHW 0-ULP\n");
            goto done;
        }

        /* 5) Session sync: quantized LOGICAL NCHW view (fused transpose+prepack, no quantize) */
        reset_view(&inv);
        inv.data = in_nchw;
        inv.dtype = in_info.dtype;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        inv.ndim = 4u;
        inv.shape[0] = 1; inv.shape[1] = (int64_t)C; inv.shape[2] = (int64_t)H; inv.shape[3] = (int64_t)W;
        reset_view(&outv);
        memset(out_buf, 0, out_b);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        outv.ndim = 4u;
        outv.shape[0] = 1; outv.shape[1] = (int64_t)OC; outv.shape[2] = (int64_t)OH; outv.shape[3] = (int64_t)OW;
        if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "FAIL session quant NCHW rc: %s\n", litenpu_session_last_error(sess));
            goto done;
        }
        if (memcmp(out_buf, exp_nchw, out_b) != 0) {
            fprintf(stderr, "FAIL session quant NCHW 0-ULP\n");
            goto done;
        }

        /* 6) Session sync: RAW quantized native NHWC 1D view (row copy + zero-fill prepack) */
        reset_view(&inv);
        inv.data = in_nhwc;
        inv.dtype = in_info.dtype;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        inv.ndim = 1u;
        inv.shape[0] = (int64_t)in_lb;
        reset_view(&outv);
        memset(out_buf, 0, out_b);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        outv.ndim = 1u;
        outv.shape[0] = (int64_t)out_b;
        if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "FAIL session RAW rc: %s\n", litenpu_session_last_error(sess));
            goto done;
        }
        if (memcmp(out_buf, exp_nhwc, out_b) != 0) {
            fprintf(stderr, "FAIL session RAW 0-ULP\n");
            goto done;
        }

        /* 7) Session async + wait with quantized LOGICAL NCHW view */
        reset_view(&inv);
        inv.data = in_nchw;
        inv.dtype = in_info.dtype;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        inv.ndim = 4u;
        inv.shape[0] = 1; inv.shape[1] = (int64_t)C; inv.shape[2] = (int64_t)H; inv.shape[3] = (int64_t)W;
        reset_view(&outv);
        memset(out_buf, 0, out_b);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        outv.ndim = 4u;
        outv.shape[0] = 1; outv.shape[1] = (int64_t)OC; outv.shape[2] = (int64_t)OH; outv.shape[3] = (int64_t)OW;
        if (litenpu_session_run_async(sess, &inv, 1u, &outv, 1u, &ah) != LITENPU_OK ||
            litenpu_session_wait(sess, ah, 5000u, &stats) != LITENPU_OK) {
            fprintf(stderr, "FAIL session async rc: %s\n", litenpu_session_last_error(sess));
            goto done;
        }
        if (memcmp(out_buf, exp_nchw, out_b) != 0) {
            fprintf(stderr, "FAIL session async 0-ULP\n");
            goto done;
        }

        /* 8) Session batch (2 items) with quantized LOGICAL NCHW views */
        {
            uint8_t *out_b1 = (uint8_t *)calloc((size_t)out_b + 64u, 1u);
            litenpu_tensor_view_t ins[2], outs[2];
            litenpu_batch_item_t items[2];
            assert(out_b1 != NULL);
            for (uint32_t bi = 0u; bi < 2u; ++bi) {
                reset_view(&ins[bi]);
                ins[bi].data = in_nchw;
                ins[bi].dtype = in_info.dtype;
                ins[bi].layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
                ins[bi].ndim = 4u;
                ins[bi].shape[0] = 1; ins[bi].shape[1] = (int64_t)C;
                ins[bi].shape[2] = (int64_t)H; ins[bi].shape[3] = (int64_t)W;
                reset_view(&outs[bi]);
                outs[bi].data = (bi == 0u) ? out_buf : out_b1;
                memset(outs[bi].data, 0, out_b);
                outs[bi].dtype = out_info.dtype;
                outs[bi].layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
                outs[bi].ndim = 4u;
                outs[bi].shape[0] = 1; outs[bi].shape[1] = (int64_t)OC;
                outs[bi].shape[2] = (int64_t)OH; outs[bi].shape[3] = (int64_t)OW;
                items[bi].inputs = &ins[bi]; items[bi].num_in = 1u;
                items[bi].outputs = &outs[bi]; items[bi].num_out = 1u;
            }
            if (litenpu_session_run_batch(sess, items, 2u, 0u, &stats) != LITENPU_OK) {
                fprintf(stderr, "FAIL session batch rc: %s\n", litenpu_session_last_error(sess));
                free(out_b1);
                goto done;
            }
            if (memcmp(out_buf, exp_nchw, out_b) != 0 || memcmp(out_b1, exp_nchw, out_b) != 0) {
                fprintf(stderr, "FAIL session batch 0-ULP\n");
                free(out_b1);
                goto done;
            }
            free(out_b1);
        }

        /* 9) Session with BO-backed logical input view (must prepack from BO host ptr into staging) */
        if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_lb, &in_view_bo) != LITENPU_OK) {
            fprintf(stderr, "FAIL input view BO alloc\n");
            goto done;
        }
        memcpy(litenpu_bo_host_ptr(in_view_bo), in_nchw, in_lb);
        if (litenpu_bo_sync(dev, in_view_bo, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
            fprintf(stderr, "FAIL input view BO sync\n");
            goto done;
        }
        reset_view(&inv);
        inv.data = litenpu_bo_host_ptr(in_view_bo);
        inv.bo = in_view_bo;
        inv.dtype = in_info.dtype;
        inv.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        inv.ndim = 4u;
        inv.shape[0] = 1; inv.shape[1] = (int64_t)C; inv.shape[2] = (int64_t)H; inv.shape[3] = (int64_t)W;
        reset_view(&outv);
        memset(out_buf, 0, out_b);
        outv.data = out_buf;
        outv.dtype = out_info.dtype;
        outv.layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        outv.ndim = 4u;
        outv.shape[0] = 1; outv.shape[1] = (int64_t)OC; outv.shape[2] = (int64_t)OH; outv.shape[3] = (int64_t)OW;
        if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "FAIL session BO input rc: %s\n", litenpu_session_last_error(sess));
            goto done;
        }
        if (memcmp(out_buf, exp_nchw, out_b) != 0) {
            fprintf(stderr, "FAIL session BO input 0-ULP\n");
            goto done;
        }
    }

    printf("PASS PREPACK kind=%u pad=%u logical=%u storage=%u\n",
           (unsigned)exp_prepack_kind, (unsigned)exp_pad_value,
           (unsigned)exp_logical_b, (unsigned)exp_storage_b);
    rc = 0;

done:
    if (in_view_bo) (void)litenpu_bo_free(dev, in_view_bo);
    if (in_batch_bo) (void)litenpu_bo_free(dev, in_batch_bo);
    if (out_batch_bo) (void)litenpu_bo_free(dev, out_batch_bo);
    if (out_buf) free(out_buf);
    if (runner) litenpu_runner_destroy(runner);
    if (sess) litenpu_session_destroy(sess);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(pkg); free(in_nhwc); free(in_nchw); free(in_fp32); free(prepack);
    free(exp_nhwc); free(exp_nchw);
    return rc;
}

static int run_legacy_case(int argc, char **argv)
{
    if (argc != 6) return 2;
    const char *pkg_path = argv[2];
    const char *in_p     = argv[3];
    const char *exp_p    = argv[4];
    uint32_t exp_cpu_layers = (uint32_t)strtoul(argv[5], NULL, 0);
    size_t pkg_len, in_len, exp_len;
    uint8_t *pkg = read_bin(pkg_path, &pkg_len);
    uint8_t *in_b = read_bin(in_p, &in_len);
    uint8_t *exp = read_bin(exp_p, &exp_len);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_io_info_t in_info, out_info;
    litenpu_run_stats_t stats;
    uint8_t *out = NULL;
    litenpu_tensor_view_t inv, outv;
    litenpu_async_handle_t ah;
    int rc = 1;

    assert(exp_len > 0u);
    if (litenpu_open_uri("mock://?features=0xf&onchip_kb=0", NULL, &dev) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy open\n");
        goto done;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL legacy model load\n");
        goto done;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy io info\n");
        goto done;
    }
    if ((uint32_t)in_info.byte_size != (uint32_t)in_len ||
        (uint32_t)out_info.byte_size != (uint32_t)exp_len ||
        in_info.prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
        fprintf(stderr, "FAIL legacy io metadata\n");
        goto done;
    }

    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy session create\n");
        goto done;
    }
    out = (uint8_t *)calloc(exp_len + 64u, 1u);
    assert(out != NULL);

    /* Session RAW 1D quantized view (works for both NCHW-v4 and trailerless RAW packages) */
    reset_view(&inv);
    inv.data = in_b;
    inv.dtype = in_info.dtype;
    inv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    inv.ndim = 1u;
    inv.shape[0] = (int64_t)in_len;
    reset_view(&outv);
    outv.data = out;
    outv.dtype = out_info.dtype;
    outv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    outv.ndim = 1u;
    outv.shape[0] = (int64_t)exp_len;
    if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy session run rc: %s\n", litenpu_session_last_error(sess));
        goto done;
    }
    if (memcmp(out, exp, exp_len) != 0) {
        fprintf(stderr, "FAIL legacy session 0-ULP\n");
        goto done;
    }
    memset(out, 0, exp_len);
    reset_view(&outv);
    outv.data = out;
    outv.dtype = out_info.dtype;
    outv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    outv.ndim = 1u;
    outv.shape[0] = (int64_t)exp_len;
    if (litenpu_session_run_async(sess, &inv, 1u, &outv, 1u, &ah) != LITENPU_OK ||
        litenpu_session_wait(sess, ah, 5000u, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy session async rc: %s\n", litenpu_session_last_error(sess));
        goto done;
    }
    if (memcmp(out, exp, exp_len) != 0) {
        fprintf(stderr, "FAIL legacy session async 0-ULP\n");
        goto done;
    }

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy runner create\n");
        goto done;
    }
    memset(out, 0, exp_len);
    if (litenpu_runner_run(runner, in_b, in_len, out, exp_len, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL legacy runner run rc\n");
        goto done;
    }
    if (memcmp(out, exp, exp_len) != 0) {
        fprintf(stderr, "FAIL legacy runner run 0-ULP\n");
        goto done;
    }
    if (stats.cpu_fallback_layers != exp_cpu_layers) {
        fprintf(stderr, "FAIL legacy cpu layers=%u expected=%u\n",
                (unsigned)stats.cpu_fallback_layers, (unsigned)exp_cpu_layers);
        goto done;
    }

    printf("PASS LEGACY cpu_layers=%u\n", (unsigned)stats.cpu_fallback_layers);
    rc = 0;

done:
    if (out) free(out);
    if (runner) litenpu_runner_destroy(runner);
    if (sess) litenpu_session_destroy(sess);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(pkg); free(in_b); free(exp);
    return rc;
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
                        fprintf(stderr, "FAIL ROWCOPY case=%u shift=%d row=%u k=%u\\n",
                                ci, shifts[si], (unsigned)r, (unsigned)k);
                        return 1;
                    }
                }
                for (k = lc; k < rs; ++k) {
                    if (buf[(size_t)dst_off + (size_t)r * rs + k] != 0x7Cu) {
                        fprintf(stderr, "FAIL ROWCOPY pad case=%u shift=%d row=%u k=%u\\n",
                                ci, shifts[si], (unsigned)r, (unsigned)k);
                        return 1;
                    }
                }
            }
        }
    }
    printf("PASS ROWCOPY\\n");
    return 0;
}

static int run_extreme_case(int argc, char **argv)
{
    const char *pkg_path;
    const char *in_fp32_p;
    const char *exp_p;
    size_t pkg_len, in_len, exp_len;
    uint8_t *pkg;
    uint8_t *in_fp32;
    uint8_t *exp;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_run_stats_t stats;
    litenpu_tensor_view_t inv, outv;
    uint8_t *out_buf = NULL;
    int rc = 1;
    if (argc != 5) return 2;
    pkg_path = argv[2];
    in_fp32_p = argv[3];
    exp_p = argv[4];
    pkg = read_bin(pkg_path, &pkg_len);
    in_fp32 = read_bin(in_fp32_p, &in_len);
    exp = read_bin(exp_p, &exp_len);
    if (litenpu_open_uri("mock://?features=0xf&onchip_kb=0", NULL, &dev) != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL EXTREME open\\n");
        goto done;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL EXTREME model load\\n");
        goto done;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL EXTREME io info\\n");
        goto done;
    }
    if (in_len != (size_t)in_info.byte_size * 4u || exp_len != (size_t)out_info.byte_size) {
        fprintf(stderr, "FAIL EXTREME lengths in=%zu/%zu out=%zu/%u\\n",
                in_len, (size_t)in_info.byte_size * 4u, exp_len, (unsigned)out_info.byte_size);
        goto done;
    }
    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "FAIL EXTREME session create\\n");
        goto done;
    }
    out_buf = (uint8_t *)calloc((size_t)out_info.byte_size + 64u, 1u);
    assert(out_buf != NULL);
    reset_view(&inv);
    inv.data = in_fp32;
    inv.dtype = (uint8_t)LITENPU_DTYPE_FP32;
    inv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    inv.ndim = in_info.ndim;
    inv.shape[0] = in_info.shape[0]; inv.shape[1] = in_info.shape[1];
    inv.shape[2] = in_info.shape[2]; inv.shape[3] = in_info.shape[3];
    reset_view(&outv);
    outv.data = out_buf;
    outv.dtype = out_info.dtype;
    outv.layout = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
    outv.ndim = out_info.ndim;
    outv.shape[0] = out_info.shape[0]; outv.shape[1] = out_info.shape[1];
    outv.shape[2] = out_info.shape[2]; outv.shape[3] = out_info.shape[3];
    if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL EXTREME session run rc: %s\\n", litenpu_session_last_error(sess));
        goto done;
    }
    if (memcmp(out_buf, exp, (size_t)out_info.byte_size) != 0) {
        fprintf(stderr, "FAIL EXTREME 0-ULP\\n");
        goto done;
    }
    printf("PASS EXTREME\\n");
    rc = 0;
done:
    if (out_buf) free(out_buf);
    if (sess) litenpu_session_destroy(sess);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(pkg); free(in_fp32); free(exp);
    return rc;
}

static int run_bad_dtype_case(int argc, char **argv)
{
    const char *pkg_path = argv[2];
    size_t pkg_len;
    uint8_t *pkg = read_bin(pkg_path, &pkg_len);
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_runner_cfg_t rcfg;
    int mrc, rrc;
    if (argc != 3) return 2;
    if (litenpu_open_uri("mock://?features=0xf&onchip_kb=0", NULL, &dev) != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL BADDTYPE open\\n");
        free(pkg);
        return 1;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    mrc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rrc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (mrc == LITENPU_OK || rrc == LITENPU_OK) {
        fprintf(stderr, "FAIL BADDTYPE accepted model_rc=%d runner_rc=%d\\n", mrc, rrc);
        if (runner) litenpu_runner_destroy(runner);
        if (model) litenpu_model_destroy(model);
        litenpu_close(dev);
        free(pkg);
        return 1;
    }
    printf("PASS BADDTYPE model_rc=%d runner_rc=%d\\n", mrc, rrc);
    if (runner) litenpu_runner_destroy(runner);
    if (model) litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    if (strcmp(argv[1], "prepack") == 0) return run_prepack_case(argc, argv);
    if (strcmp(argv[1], "legacy") == 0) return run_legacy_case(argc, argv);
    if (strcmp(argv[1], "rowcopy") == 0) return run_rowcopy_case();
    if (strcmp(argv[1], "extreme") == 0) return run_extreme_case(argc, argv);
    if (strcmp(argv[1], "bad_dtype") == 0) return run_bad_dtype_case(argc, argv);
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
        cls.c_sw = HostCSWRuntime(cls.work / "c_sw")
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

    def test_01_compiler_prepack_contract_and_legacy_fallback(self) -> None:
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
                self.assertNotIn("entry_ch_align_pad", comp.lowered.layer_names)
                self.assertTrue(comp.lowered.layer_names[0].startswith("c0"))
                d0 = comp.lowered.layer_descs[0]
                self.assertEqual(int(d0.op_type), int(OpType.CONV2D))
                self.assertTrue(bool(d0.flags & 0x1 | d0.flags & 0x800))
                self.assertTrue(bool(d0.flags & 0x800))  # SPATIAL_IM2COL
                self.assertEqual(int(d0.in_c), max_align)

                in_b = next(b for b in comp.lowered.io_bindings if int(b.direction) == 0)
                self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
                self.assertEqual(int(in_b.prepack_pad_value), int(zp) & 0xFF)
                self.assertEqual(int(in_b.shape1), 3)
                self.assertEqual(int(in_b.row_stride_bytes), max_align)
                self.assertEqual(int(in_b.byte_size), 4 * 4 * 3)
                self.assertEqual(io_binding_storage_bytes(in_b), 4 * 4 * max_align)
                self.assertEqual(int(comp.header.input_bytes), 4 * 4 * 3)
                self.assertGreaterEqual(int(comp.header.arena_bytes), 4 * 4 * max_align)
                self.assertEqual(comp.header.reserved_u8, 2)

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
            in_b = next(b for b in comp.lowered.io_bindings if int(b.direction) == 0)
            self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
            self.assertEqual(int(in_b.shape1), in_c)
            self.assertEqual(int(in_b.row_stride_bytes), 16)
            self.assertEqual(int(in_b.prepack_pad_value), (-4) & 0xFF)

        # H=W=1 edge skips spatial entry prepack (H*W <= 1) and has no CPU PAD layer.
        m11 = _build_conv_model(in_c=3, out_c=32, h=1, w=1, in_zp=-4, seed=303)
        c11 = compile_onnx_to_package(m11, hw_config=HardwareConfig(features=HWFeature.CNN))
        b11 = next(b for b in c11.lowered.io_bindings if int(b.direction) == 0)
        self.assertEqual(int(b11.prepack_kind), IO_PREPACK_NONE)
        self.assertNotIn("entry_ch_align_pad", c11.lowered.layer_names)

        # Legacy fallback: graph with another consumer of the entry tensor keeps the legacy CPU PAD layer
        # (exact old-package style behavior; no prepack metadata).
        rng = np.random.default_rng(404)
        b = OnnxQDQGraphBuilder("multi_consumer_entry", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -4)
        conv = b.conv2d(rng, x, "c0", 3, 3, kh=3, kw=3, stride=1, pad=1, act=None)
        b.nodes.append(helper.make_node("Relu", [x], ["relu_raw"]))
        relu_q = b.apply_act_qdq("relu_raw", "relu", 0.03, -4, None)
        b.nodes.append(helper.make_node("Add", [conv, relu_q], ["add_raw"]))
        y = b.qdq("add_raw", "out", 0.035, 0)
        m_multi = b.finalize("X", (1, 3, 4, 4), y, (1, 3, 4, 4))
        c_multi = compile_onnx_to_package(m_multi, hw_config=HardwareConfig(features=HWFeature.CNN))
        self.assertIn("entry_ch_align_pad", c_multi.lowered.layer_names)
        b_in = next(b for b in c_multi.lowered.io_bindings if int(b.direction) == 0)
        self.assertEqual(int(b_in.prepack_kind), IO_PREPACK_NONE)
        self.assertFalse(profile_structure(c_multi, HardwareConfig(features=HWFeature.CNN))
                         ["compile"]["input_prepack_required"])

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

    def test_03_emulator_and_c_runtime_0ulp_across_variants(self) -> None:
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
                in_b = next(b for b in comp.lowered.io_bindings if int(b.direction) == 0)
                self.assertEqual(int(in_b.prepack_kind), IO_PREPACK_CH_PAD_NHWC)
                self.assertEqual(int(in_b.row_stride_bytes), max_align)
                self.assertEqual(int(in_b.prepack_pad_value), int(kw["in_zp"]) & 0xFF)
                self.assertEqual(int(comp.lowered.layer_descs[0].in_c), max_align)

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
                cs_q, cs_meta = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, max_k_chunk=65536)
                cs_q = np.asarray(cs_q).reshape(-1)
                np.testing.assert_array_equal(ir_q, emu_q)
                np.testing.assert_array_equal(emu_q, cs_q)
                self.assertEqual(cs_meta["hw_layers"], 1)
                self.assertEqual(cs_meta["cpu_layers"], 0)

    def test_04_session_runner_abi_and_legacy_v4_compat(self) -> None:
        for tag, act_dtype, in_zp in (
            ("int8", DType.INT8, -4),
            ("uint8", DType.UINT8, 124),
        ):
            with self.subTest(tag=tag):
                model = _build_conv_model(act_dtype=act_dtype, in_zp=in_zp, in_c=3, out_c=32, seed=700 + int(in_zp))
                cfg = HardwareConfig(features=HWFeature.CNN)
                comp = compile_onnx_to_package(model, hw_config=cfg)
                in_b = next(b for b in comp.lowered.io_bindings if int(b.direction) == 0)
                sample, q_in_nhwc = self._sample_quant(comp)
                gir = comp.graph_ir
                q_in = np.asarray(q_in_nhwc).reshape(int(in_b.shape0), int(in_b.shape2), int(in_b.shape3), int(in_b.shape1))
                out_nhwc = np.asarray(
                    GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_in, max_k_chunk=65536)
                ).reshape(-1)
                # NCHW logical quantized input/output views
                q_in_nchw = q_in.transpose(3, 0, 1, 2).reshape(-1)
                out_np_dt = np.uint8 if int(comp.header.output_dtype) == int(DType.UINT8) else np.int8
                out_shape = list(comp.lowered.output_shape)
                # output_shape from GraphIR is ONNX logical shape [1,32,4,4] (NCHW)
                out_nchw = out_nhwc.astype(out_np_dt).reshape(1, 4, 4, 32).transpose(0, 3, 1, 2).reshape(-1)
                # FP32 NCHW input reconstructed from quantized sample via model input scale/zp
                in_scale = float(gir.input_scale)
                in_zp_val = int(gir.input_zp)
                fp_in_nchw = ((q_in_nchw.astype(np.float32) - np.float32(in_zp_val)) * np.float32(in_scale)).astype(np.float32)
                prepacked = prepack_io_bytes(in_b, q_in_nhwc)

                prefix = f"{tag}_"
                args = [
                    "prepack",
                    str(self._write(prefix + "model.pkg.bin", comp.pkg_bytes)),
                    str(self._write(prefix + "in_nhwc.bin", q_in_nhwc)),
                    str(self._write(prefix + "in_nchw.bin", q_in_nchw)),
                    str(self._write(prefix + "in_fp32_nchw.bin", fp_in_nchw)),
                    str(self._write(prefix + "prepacked.bin", prepacked)),
                    str(self._write(prefix + "exp_nhwc.bin", out_nhwc.astype(out_np_dt))),
                    str(self._write(prefix + "exp_nchw.bin", out_nchw)),
                    str(int(in_b.prepack_kind)),
                    str(int(in_b.prepack_pad_value)),
                    str(int(in_b.byte_size)),
                    str(io_binding_storage_bytes(in_b)),
                    str(int(in_b.shape1)),
                    str(int(comp.lowered.layer_descs[0].out_c)),
                    str(len(comp.lowered.layer_descs)),
                ]
                proc = self._run_harness(args)
                self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
                self.assertIn("PASS PREPACK", proc.stdout)

        # Legacy v4 package with graph CPU PAD layer (multi-consumer fallback)
        rng = np.random.default_rng(801)
        b = OnnxQDQGraphBuilder("legacy_pad", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, -4)
        conv = b.conv2d(rng, x, "c0", 3, 3, kh=3, kw=3, stride=1, pad=1, act=None)
        b.nodes.append(helper.make_node("Relu", [x], ["relu_raw"]))
        relu_q = b.apply_act_qdq("relu_raw", "relu", 0.03, -4, None)
        b.nodes.append(helper.make_node("Add", [conv, relu_q], ["add_raw"]))
        y = b.qdq("add_raw", "out", 0.035, 0)
        m_leg = b.finalize("X", (1, 3, 4, 4), y, (1, 3, 4, 4))
        cfg = HardwareConfig(features=HWFeature.CNN)
        comp_leg = compile_onnx_to_package(m_leg, hw_config=cfg)
        self.assertIn("entry_ch_align_pad", comp_leg.lowered.layer_names)
        pkg_v4 = _make_v4_package(comp_leg.pkg_bytes)
        sample, q_in = self._sample_quant(comp_leg)
        out_ref = np.asarray(
            GoldenTileEmulator(comp_leg.pkg_bytes, hw_config=cfg).run(q_in, max_k_chunk=65536)
        ).reshape(-1)
        leg_cpu = int(profile_structure(comp_leg, cfg)["compile"]["cpu_fallback_layers"])
        self.assertGreaterEqual(leg_cpu, 1)
        proc = self._run_harness([
            "legacy",
            str(self._write("legacy_v4_pad.pkg.bin", pkg_v4)),
            str(self._write("legacy_in.bin", q_in)),
            str(self._write("legacy_exp.bin", out_ref)),
            str(leg_cpu),
        ])
        self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("PASS LEGACY", proc.stdout)

        # Legacy v4 trailerless package (aligned entry, no binding trailer, no prepack)
        m_align = _build_conv_model(in_c=16, out_c=32, seed=901)
        comp_align = compile_onnx_to_package(m_align, hw_config=cfg, include_io_bindings=False)
        self.assertEqual(comp_align.header.num_io_bindings, 0)
        pkg_v4_legacy = _make_v4_package(comp_align.pkg_bytes)
        sample, q_in = self._sample_quant(comp_align)
        out_ref = np.asarray(
            GoldenTileEmulator(comp_align.pkg_bytes, hw_config=cfg).run(q_in, max_k_chunk=65536)
        ).reshape(-1)
        proc = self._run_harness([
            "legacy",
            str(self._write("legacy_v4_notrailer.pkg.bin", pkg_v4_legacy)),
            str(self._write("legacy_notrailer_in.bin", q_in)),
            str(self._write("legacy_notrailer_exp.bin", out_ref)),
            "0",
        ])
        self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("PASS LEGACY", proc.stdout)

    def test_05_adapter_disabled_policy_accepts_prepack_entry(self) -> None:
        model = _build_conv_model(in_c=3, out_c=32, in_zp=-4, seed=1001)
        cfg = HardwareConfig(features=HWFeature.CNN)
        comp = compile_onnx_to_package(model, hw_config=cfg)
        self.assertNotIn("entry_ch_align_pad", comp.lowered.layer_names)
        part = partition_onnx_for_litenpu(model, hw_config=cfg, fallback_policy="disabled")
        custom = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(custom), 1)
        blob = compile_subgraph_to_delegate_blob(model, hw_config=cfg, fallback_policy="disabled")
        self.assertGreater(len(blob), 16)

    def _raw_run_single_bytes(self, pkg: bytes, in_bytes: bytes, cfg: HardwareConfig) -> np.ndarray:
        self.c_sw.set_caps(cfg)
        hdr = PackageHeader.unpack(pkg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        arn_buf = AlignedBuffer(max(64, int(hdr.arena_bytes)))
        in_buf = AlignedBuffer(max(64, len(in_bytes)), in_bytes)
        out_buf = AlignedBuffer(max(64, int(hdr.output_bytes)))
        ctx = CContext()
        rc = int(self.c_sw.lib.litenpu_init(
            ctypes.byref(ctx), pkg_buf.addr, len(pkg), arn_buf.addr, arn_buf.size))
        self.assertEqual(rc, LITENPU_OK)
        rc = int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr))
        self.assertEqual(rc, LITENPU_OK)
        return np.frombuffer(out_buf.read_bytes(int(hdr.output_bytes)), dtype=np.int8).copy()

    def _raw_run_multi_bytes(
        self, pkg: bytes, in_bytes: bytes, cfg: HardwareConfig, n_out: int,
    ) -> np.ndarray:
        self.c_sw.set_caps(cfg)
        hdr = PackageHeader.unpack(pkg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        arn_buf = AlignedBuffer(max(64, int(hdr.arena_bytes)))
        in_buf = AlignedBuffer(max(64, len(in_bytes)), in_bytes)
        out_bufs = [
            AlignedBuffer(max(64, int(hdr.output_bytes) if i == 0 else 64))
            for i in range(n_out)
        ]
        ctx = CContext()
        rc = int(self.c_sw.lib.litenpu_init(
            ctypes.byref(ctx), pkg_buf.addr, len(pkg), arn_buf.addr, arn_buf.size))
        self.assertEqual(rc, LITENPU_OK)
        in_ptrs = (ctypes.c_void_p * 1)(in_buf.addr)
        out_ptrs = (ctypes.c_void_p * n_out)(*[b.addr for b in out_bufs])
        rc = int(self.c_sw.lib.litenpu_run_multi(
            ctypes.byref(ctx), 1, in_ptrs, n_out, out_ptrs))
        self.assertEqual(rc, LITENPU_OK)
        return np.frombuffer(out_bufs[0].read_bytes(int(hdr.output_bytes)), dtype=np.int8).copy()

    def _raw_run_single_staged(
        self, pkg: bytes, in_bytes: bytes, cfg: HardwareConfig, shift: int,
    ) -> np.ndarray:
        self.c_sw.set_caps(cfg)
        hdr = PackageHeader.unpack(pkg)
        pkg_buf = AlignedBuffer(len(pkg), pkg)
        margin = 256
        backing = AlignedBuffer(max(64, int(hdr.arena_bytes)) + 2 * margin + 64)
        ctypes.memset(backing.addr, 0x5A, backing.size)
        arena_addr = backing.addr + margin
        src_addr = arena_addr + int(hdr.input_offset) + int(shift)
        ctypes.memmove(src_addr, in_bytes, len(in_bytes))
        out_buf = AlignedBuffer(max(64, int(hdr.output_bytes)))
        ctx = CContext()
        rc = int(self.c_sw.lib.litenpu_init(
            ctypes.byref(ctx), pkg_buf.addr, len(pkg), arena_addr, int(hdr.arena_bytes)))
        self.assertEqual(rc, LITENPU_OK)
        rc = int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx), src_addr, out_buf.addr))
        self.assertEqual(rc, LITENPU_OK)
        return np.frombuffer(out_buf.read_bytes(int(hdr.output_bytes)), dtype=np.int8).copy()

    def test_06_runtime_cpu_hybrid_first_layer_prepack_and_multio_0ulp(self) -> None:
        cfg = HardwareConfig(features=HWFeature.CNN)
        model = _build_conv_model(in_c=3, out_c=32, act_dtype=DType.INT8, in_zp=-4, seed=1060)
        comp = compile_onnx_to_package(model, hw_config=cfg)
        _sample, q_in = self._sample_quant(comp)
        exp = np.asarray(
            GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_in, max_k_chunk=65536)
        ).reshape(-1).astype(np.int8)
        hdr, layers, _w, _e = parse_package(comp.pkg_bytes)
        bindings = unpack_package_io_bindings(comp.pkg_bytes, hdr)
        d0 = layers[0]
        self.assertTrue(int(d0.flags) & int(LayerFlags.SPATIAL_IM2COL))

        cpu_flags = int(d0.flags) & ~int(
            LayerFlags.HW_ACCELERATED | LayerFlags.SPATIAL_IM2COL | LayerFlags.IM2COL_NEEDED
        )
        pkg_cpu = _rebuild_package(comp.pkg_bytes, layer0_flags=cpu_flags)

        hyb_flags = (int(d0.flags) & ~int(LayerFlags.SPATIAL_IM2COL)) | int(LayerFlags.IM2COL_NEEDED)
        scratch_off = align_up(int(hdr.arena_bytes), 64)
        scratch_sz = int(d0.m_padded) * int(d0.k_padded)
        hyb_arena = align_up(scratch_off + scratch_sz, 64)
        pkg_hyb = _rebuild_package(
            comp.pkg_bytes, layer0_flags=hyb_flags, layer0_in2_off=scratch_off, arena_bytes=hyb_arena,
        )
        extra_out = PackageIOBinding(
            direction=IO_DIR_OUTPUT, dtype=int(DType.INT8), zp=0, ndim=1,
            arena_offset=0, byte_size=0, row_stride_bytes=0, scale=1.0,
            shape0=1, shape1=1, shape2=1, shape3=1, name="dummy_out", layout=IO_LAYOUT_RAW,
        )
        in_bytes = np.ascontiguousarray(q_in).tobytes()
        for tag, pkg in (("cpu", pkg_cpu), ("hybrid", pkg_hyb)):
            with self.subTest(tag=tag):
                got_single = self._raw_run_single_bytes(pkg, in_bytes, cfg)
                np.testing.assert_array_equal(got_single, exp, err_msg=f"{tag} raw litenpu_run 0-ULP")
                hdr_m, _layers_m, _w_m, _e_m = parse_package(pkg)
                binds_m = unpack_package_io_bindings(pkg, hdr_m) + [extra_out]
                pkg_multi = _rebuild_package(pkg, bindings=binds_m)
                got_multi = self._raw_run_multi_bytes(pkg_multi, in_bytes, cfg, n_out=2)
                np.testing.assert_array_equal(got_multi, exp, err_msg=f"{tag} raw litenpu_run_multi 0-ULP")
                for shift in (4, -4):
                    got_staged = self._raw_run_single_staged(pkg, in_bytes, cfg, shift)
                    np.testing.assert_array_equal(
                        got_staged, exp, err_msg=f"{tag} raw staged shift={shift} 0-ULP",
                    )

    def test_07_prepack_rowcopy_overlap_runtime_and_driver(self) -> None:
        proc = self._run_harness(["rowcopy"])
        self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("PASS ROWCOPY", proc.stdout)

        cfg = HardwareConfig(features=HWFeature.CNN)
        model = _build_conv_model(in_c=3, out_c=32, act_dtype=DType.INT8, in_zp=-4, seed=1070)
        comp = compile_onnx_to_package(model, hw_config=cfg)
        _sample, q_in = self._sample_quant(comp)
        exp = np.asarray(
            GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_in, max_k_chunk=65536)
        ).reshape(-1).astype(np.int8)
        in_bytes = np.ascontiguousarray(q_in).tobytes()
        for shift in (1, 2, 4, 13, 16, 32, -1, -2, -4, -13, -16, -32):
            with self.subTest(shift=shift):
                got = self._raw_run_single_staged(comp.pkg_bytes, in_bytes, cfg, shift)
                np.testing.assert_array_equal(got, exp, err_msg=f"runtime overlap shift={shift} 0-ULP")

    def test_08_session_fp32_extreme_quant_and_validation_parity(self) -> None:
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
                in_b = next(b for b in comp.lowered.io_bindings if int(b.direction) == 0)
                q_raw = np.frombuffer(bytes([rawq & 0xFF]) * int(in_b.byte_size), dtype=np.uint8)
                emu_out = np.asarray(
                    GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_raw, max_k_chunk=65536)
                ).reshape(-1)
                d = comp.lowered.layer_descs[-1]
                oh, ow, oc = int(d.out_h), int(d.out_w), int(d.out_c)
                out_np_dt = np.uint8 if int(comp.header.output_dtype) == int(DType.UINT8) else np.int8
                exp_nchw = emu_out.reshape(oh, ow, oc).transpose(2, 0, 1).reshape(-1).astype(out_np_dt)
                fp32_shape = (
                    int(in_b.shape0), int(in_b.shape1), int(in_b.shape2), int(in_b.shape3),
                )
                fp32_nchw = np.full(fp32_shape, xval, dtype=np.float32)
                proc = self._run_harness([
                    "extreme",
                    str(self._write(f"{tag}_model.pkg.bin", comp.pkg_bytes)),
                    str(self._write(f"{tag}_fp32_nchw.bin", fp32_nchw)),
                    str(self._write(f"{tag}_exp_nchw.bin", exp_nchw)),
                ])
                self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
                self.assertIn("PASS EXTREME", proc.stdout)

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

        # C loaders/runner/runtime reject INT4/UINT4 prepack bindings.
        model = _build_conv_model(in_c=3, out_c=32, in_zp=-4, seed=1090)
        comp = compile_onnx_to_package(model, hw_config=cfg)
        hdr = PackageHeader.unpack(comp.pkg_bytes)
        bindings = unpack_package_io_bindings(comp.pkg_bytes, hdr)
        for dt in (DType.INT4, DType.UINT4):
            bad_bindings = [
                dataclasses.replace(b, dtype=int(dt)) if int(b.direction) == 0 else b
                for b in bindings
            ]
            pkg_bad = _rebuild_package(comp.pkg_bytes, bindings=bad_bindings)
            proc = self._run_harness([
                "bad_dtype", str(self._write(f"bad_prepack_{int(dt)}.pkg.bin", pkg_bad)),
            ])
            self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
            self.assertIn("PASS BADDTYPE", proc.stdout)
            self.c_sw.set_caps(cfg)
            bad_hdr = PackageHeader.unpack(pkg_bad)
            pkg_buf = AlignedBuffer(len(pkg_bad), pkg_bad)
            arn_buf = AlignedBuffer(max(64, int(bad_hdr.arena_bytes)))
            ctx = CContext()
            rc = int(self.c_sw.lib.litenpu_init(
                ctypes.byref(ctx), pkg_buf.addr, len(pkg_bad), arn_buf.addr, arn_buf.size))
            self.assertNotEqual(rc, LITENPU_OK)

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
