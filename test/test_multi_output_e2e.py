#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Comprehensive multi-output & edge-case E2E verification suite (no slow `migen.sim`)."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.bench.run_hw_test import build_golden_records_from_bundle
from litenpu.bench.runners.runner import BenchHostCSWRunner, run_benchmark_suite
from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
    SUBFLAG_AXIS_H,
    ChannelEpilogue,
    DType,
    HWFeature,
    HardwareConfig,
    JobDesc,
    JobFlags,
    JobState,
    LayerDesc,
    OpType,
    PackageHeader,
    PackageIOBinding,
    align_up,
    compute_crc32,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
    pack_package_flags,
    unpack_job_table,
    unpack_package_io_bindings,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    evaluate_graph_ir_multi,
)
from litenpu.deploy.bundle import create_deployment_bundle, main as bundle_main, resolve_cli_hw_config_override
from litenpu.driver import get_driver_include_dir
from test.harness import (
    LITENPU_OK,
    AlignedBuffer,
    CHwTileDesc,
    HostCSWRuntime,
    VivadoXSimRunner,
    XSimSnapshotRunner,
    quantize_for_graph,
)
from test.harness.backends import CPackageIOBinding, _RTLBridgeLibrary

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_DIR = _REPO_ROOT / "driver"

LITENPU_ERR_BOUNDS = -14
LITENPU_ERR_INVALID_ARG = -19


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


def _sanitizer_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    if extra:
        env.update(extra)
    return env


def _write_csr_csv(path: Path, *, features_expr: str = "CNN", feature_mask: int = int(HWFeature.CNN),
                   tile_m: int = 16, tile_n: int = 16, tile_k: int = 16, simd_k: int = 8,
                   lanes_n: int = 8, dma_bus_width: int = 128, onchip_bytes: int = 65536,
                   vram_bytes: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"constant,litenpu_tile_m,{tile_m},,",
        f"constant,litenpu_tile_n,{tile_n},,",
        f"constant,litenpu_tile_k,{tile_k},,",
        f"constant,litenpu_simd_k,{simd_k},,",
        f"constant,litenpu_lanes_n,{lanes_n},,",
        f"constant,litenpu_dma_bus_width,{dma_bus_width},,",
        f"constant,litenpu_feature_mask,{int(feature_mask)},,",
        f"constant,litenpu_features_expr,{features_expr},,",
        f"constant,litenpu_onchip_arena_bytes,{int(onchip_bytes)},,",
    ]
    if vram_bytes > 0:
        lines.append(f"constant,litenpu_vram_bytes_lo,{int(vram_bytes) & 0xFFFFFFFF},,")
        lines.append(f"constant,litenpu_vram_bytes_hi,{(int(vram_bytes) >> 32) & 0xFFFFFFFF},,")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _assemble_crafted_pkg(
    *,
    layers: list[LayerDesc],
    weights_blob: bytes,
    epilogue_blob: bytes,
    arena_bytes: int,
    input_offset: int,
    input_bytes: int,
    output_offset: int,
    output_bytes: int,
    hw_cfg: HardwareConfig,
    in_dtype: DType = DType.INT8,
    out_dtype: DType = DType.INT8,
    required_features: int = 0,
) -> bytes:
    layers_raw = b"".join(ly.pack() for ly in layers)
    w_off = align_up(PackageHeader.SIZE_BYTES + len(layers_raw), LITENPU_ALIGN_BYTES)
    w_pad = weights_blob + b"\x00" * (align_up(len(weights_blob), LITENPU_ALIGN_BYTES) - len(weights_blob))
    e_off = w_off + len(w_pad)
    e_pad = epilogue_blob + b"\x00" * (align_up(len(epilogue_blob), LITENPU_ALIGN_BYTES) - len(epilogue_blob))
    payload = (
        layers_raw
        + b"\x00" * (w_off - (PackageHeader.SIZE_BYTES + len(layers_raw)))
        + w_pad
        + e_pad
    )
    hdr = PackageHeader(
        magic=LITENPU_PKG_MAGIC,
        abi_version=LITENPU_PKG_ABI_VERSION,
        flags=pack_package_flags(required_features, simd_k=hw_cfg.simd_k),
        num_layers=len(layers),
        arena_bytes=align_up(max(64, arena_bytes), LITENPU_ALIGN_BYTES),
        input_offset=input_offset,
        input_bytes=input_bytes,
        output_offset=output_offset,
        output_bytes=output_bytes,
        tile_m=hw_cfg.tile_m,
        tile_n=hw_cfg.tile_n,
        tile_k=hw_cfg.tile_k,
        reserved_u8=0,
        input_dtype=int(in_dtype),
        output_dtype=int(out_dtype),
        weights_offset=w_off,
        weights_bytes=len(w_pad),
        epilogue_offset=e_off,
        epilogue_bytes=len(e_pad),
        payload_crc32=compute_crc32(payload),
    ).pack()
    return hdr + payload


# ONNX QDQ Model Builders --------------------------------------------------------------------------

def _add_qdq(ns: list, ins: list, src: str, tag: str, scale: float, zp: int, u8: bool = False) -> str:
    dt = np.uint8 if u8 else np.int8
    ins.extend([
        numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{tag}_sc"),
        numpy_helper.from_array(np.array(zp, dtype=dt), f"{tag}_zp"),
    ])
    ns.append(helper.make_node("QuantizeLinear", [src, f"{tag}_sc", f"{tag}_zp"], [f"{tag}_q"]))
    ns.append(helper.make_node("DequantizeLinear", [f"{tag}_q", f"{tag}_sc", f"{tag}_zp"], [f"{tag}_dq"]))
    return f"{tag}_dq"


def _add_conv_qparams(
    ns: list,
    ins: list,
    rng: np.random.Generator,
    src_dq: str,
    tag: str,
    in_c: int,
    out_c: int,
    kh: int,
    kw: int,
    out_scale: float,
    out_zp: int,
    *,
    with_relu: bool = True,
    u8_out: bool = False,
    out_dq_name: str | None = None,
) -> str:
    w_fp = (rng.standard_normal((out_c, in_c, kh, kw)) * 0.22).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp.reshape(out_c, -1)), axis=1) / 63.0, 1e-4).astype(np.float32)
    w_q = np.clip(np.rint(w_fp / w_sc[:, None, None, None]), -127, 127).astype(np.int8)
    w_zp = np.zeros((out_c,), dtype=np.int8)
    b_fp = (rng.uniform(-0.08, 0.08, size=(out_c,))).astype(np.float32)
    ins.extend([
        numpy_helper.from_array(w_q, f"{tag}_wq"),
        numpy_helper.from_array(w_sc, f"{tag}_wsc"),
        numpy_helper.from_array(w_zp, f"{tag}_wzp"),
        numpy_helper.from_array(b_fp, f"{tag}_b"),
    ])
    ns.append(helper.make_node("DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0))
    pads = [kh // 2, kw // 2, kh // 2, kw // 2]
    ns.append(
        helper.make_node(
            "Conv",
            [src_dq, f"{tag}_wdq", f"{tag}_b"],
            [f"{tag}_raw"],
            kernel_shape=[kh, kw],
            pads=pads,
            strides=[1, 1],
        )
    )
    pre = f"{tag}_raw"
    if with_relu:
        ns.append(helper.make_node("Relu", [pre], [f"{tag}_relu"]))
        pre = f"{tag}_relu"
    dt = np.uint8 if u8_out else np.int8
    ins.extend([
        numpy_helper.from_array(np.array(out_scale, dtype=np.float32), f"{tag}_osc"),
        numpy_helper.from_array(np.array(out_zp, dtype=dt), f"{tag}_ozp"),
    ])
    ns.append(helper.make_node("QuantizeLinear", [pre, f"{tag}_osc", f"{tag}_ozp"], [f"{tag}_oq"]))
    dq_out = out_dq_name or f"{tag}_odq"
    ns.append(helper.make_node("DequantizeLinear", [f"{tag}_oq", f"{tag}_osc", f"{tag}_ozp"], [dq_out]))
    return dq_out


def _build_model_a_1in_2out(seed: int = 101) -> onnx.ModelProto:
    """Model A (1-in / 2-out): Conv3x3+Relu backbone -> Head 0 (Conv+GAP+FC INT8) + Head 1 (Conv UINT8)."""
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    x_dq = _add_qdq(ns, ins, "x", "xin", 0.04, -5)
    bb_dq = _add_conv_qparams(ns, ins, rng, x_dq, "bb", 8, 8, 3, 3, 0.05, -128, with_relu=True)

    # Head 0: Conv1x1 -> Relu -> GAP -> Flatten -> MatMul+Add -> INT8 [1, 8]
    h0_c = _add_conv_qparams(ns, ins, rng, bb_dq, "h0c", 8, 8, 1, 1, 0.04, -128, with_relu=True)
    ns.append(helper.make_node("GlobalAveragePool", [h0_c], ["h0_gap_raw"]))
    h0_gap = _add_qdq(ns, ins, "h0_gap_raw", "h0_gap", 0.04, -128)
    ns.append(helper.make_node("Flatten", [h0_gap], ["h0_flat"], axis=1))
    w_fc = (rng.standard_normal((8, 8)) * 0.25).astype(np.float32)
    sc_fc = np.maximum(np.max(np.abs(w_fc), axis=0) / 63.0, 1e-4).astype(np.float32)
    wq_fc = np.clip(np.rint(w_fc / sc_fc[None, :]), -127, 127).astype(np.int8)
    b_fc = rng.uniform(-0.05, 0.05, size=(8,)).astype(np.float32)
    ins.extend([
        numpy_helper.from_array(wq_fc, "h0fc_wq"),
        numpy_helper.from_array(sc_fc, "h0fc_wsc"),
        numpy_helper.from_array(np.zeros((8,), dtype=np.int8), "h0fc_wzp"),
        numpy_helper.from_array(b_fc, "h0fc_b"),
    ])
    ns.append(helper.make_node("DequantizeLinear", ["h0fc_wq", "h0fc_wsc", "h0fc_wzp"], ["h0fc_wdq"], axis=1))
    ns.append(helper.make_node("MatMul", ["h0_flat", "h0fc_wdq"], ["h0_mm"]))
    ns.append(helper.make_node("Add", ["h0_mm", "h0fc_b"], ["h0_mmb"]))
    _add_qdq(ns, ins, "h0_mmb", "h0_out", 0.045, 3)
    ns.append(helper.make_node("Identity", ["h0_out_dq"], ["head0_logits"]))

    # Head 1: Conv3x3 (8->4) -> Relu -> UINT8 [1, 4, 4, 4]
    _add_conv_qparams(
        ns, ins, rng, bb_dq, "h1c", 8, 4, 3, 3, 0.03, 12,
        with_relu=True, u8_out=True, out_dq_name="head1_spatial",
    )

    model = helper.make_model(
        helper.make_graph(
            ns,
            "model_a_1in_2out",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 4, 4])],
            [
                helper.make_tensor_value_info("head0_logits", TensorProto.FLOAT, [1, 8]),
                helper.make_tensor_value_info("head1_spatial", TensorProto.FLOAT, [1, 4, 4, 4]),
            ],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    return model


def _build_model_b_1in_3out_shared_argmax(seed: int = 202) -> onnx.ModelProto:
    """Model B (1-in / 3-out): Head 0 (Conv+Relu) is graph output AND feeds Head 1 (Relu->Conv) & Head 2 (ArgMax C=140 -> INT32)."""
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    x_dq = _add_qdq(ns, ins, "x", "xin", 0.04, -3)

    # Shared Conv+Relu -> QDQ -> "head0_shared" ([1, 140, 4, 4], INT8)
    _add_conv_qparams(
        ns, ins, rng, x_dq, "shared", 8, 140, 3, 3, 0.05, 0,
        with_relu=True, out_dq_name="head0_shared",
    )

    # Head 1: Relu("head0_shared") -> QDQ -> Conv1x1(140->8) -> QDQ -> "head1_conv" ([1, 8, 4, 4], INT8)
    ns.append(helper.make_node("Relu", ["head0_shared"], ["h1_relu"]))
    h1_in = _add_qdq(ns, ins, "h1_relu", "h1_in", 0.05, -128)
    _add_conv_qparams(
        ns, ins, rng, h1_in, "h1c", 140, 8, 1, 1, 0.06, 4,
        with_relu=False, out_dq_name="head1_conv",
    )

    # Head 2: ArgMax("head0_shared", axis=1, keepdims=0) -> "head2_argmax" ([1, 4, 4], INT64 -> DType.INT32)
    ns.append(helper.make_node("ArgMax", ["head0_shared"], ["head2_argmax"], axis=1, keepdims=0))

    model = helper.make_model(
        helper.make_graph(
            ns,
            "model_b_1in_3out_argmax",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 4, 4])],
            [
                helper.make_tensor_value_info("head0_shared", TensorProto.FLOAT, [1, 140, 4, 4]),
                helper.make_tensor_value_info("head1_conv", TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info("head2_argmax", TensorProto.INT64, [1, 4, 4]),
            ],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    return model


def _build_model_c_2in_2out_aliased_long_names(seed: int = 303) -> onnx.ModelProto:
    """Model C (2-in / 2-out): aliased Identity/Reshape outputs with >24-char shared prefix names."""
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    in_a = "input_alpha_very_long_tensor_name_gt24"
    in_b = "input_beta_very_long_tensor_name_gt24"
    out_a = "shared_long_output_prefix_head_primary_alpha"
    out_b = "shared_long_output_prefix_head_aliased_beta"

    a_dq = _add_qdq(ns, ins, in_a, "ina", 0.04, -4)
    b_dq = _add_qdq(ns, ins, in_b, "inb", 0.04, 2)
    ns.append(helper.make_node("Add", [a_dq, b_dq], ["sum_raw"]))
    sum_dq = _add_qdq(ns, ins, "sum_raw", "sum", 0.05, -2)
    shared_dq = _add_conv_qparams(ns, ins, rng, sum_dq, "mix", 8, 8, 1, 1, 0.05, -128, with_relu=True)

    ins.append(numpy_helper.from_array(np.array([1, 8, 16], dtype=np.int64), "reshape_shape_c"))
    ns.append(helper.make_node("Identity", [shared_dq], [out_a]))
    ns.append(helper.make_node("Reshape", [shared_dq, "reshape_shape_c"], [out_b]))

    model = helper.make_model(
        helper.make_graph(
            ns,
            "model_c_2in_2out_aliased",
            [
                helper.make_tensor_value_info(in_a, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(in_b, TensorProto.FLOAT, [1, 8, 4, 4]),
            ],
            [
                helper.make_tensor_value_info(out_a, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(out_b, TensorProto.FLOAT, [1, 8, 16]),
            ],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    return model


def _build_model_d_1in_9out_wide(seed: int = 404) -> onnx.ModelProto:
    """Model D (1-in / 9-out, `num_in + num_out = 10 > 8`, pure-HW single-segment on CNN/FULL)."""
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    x_dq = _add_qdq(ns, ins, "x", "xin", 0.04, -2)
    bb_dq = _add_conv_qparams(ns, ins, rng, x_dq, "bb", 16, 16, 3, 3, 0.05, -128, with_relu=True)

    out_vis = []
    for h in range(9):
        h_name = f"head_{h}"
        _add_conv_qparams(
            ns, ins, rng, bb_dq, f"hd{h}", 16, 16, 1, 1,
            0.04 + 0.003 * h, (h * 5) - 20,
            with_relu=True, out_dq_name=h_name,
        )
        out_vis.append(helper.make_tensor_value_info(h_name, TensorProto.FLOAT, [1, 16, 4, 4]))

    model = helper.make_model(
        helper.make_graph(
            ns,
            "model_d_1in_9out",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 4, 4])],
            out_vis,
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    return model


# Shared Comparison & C Harness Sources ------------------------------------------------------------

def _build_ir_quant_map(compiled, x_fp_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run `evaluate_graph_ir_multi` and extract quantized NHWC arrays keyed by `PackageIOBinding.name`."""
    gir = compiled.graph_ir
    _outs_fmt, env = evaluate_graph_ir_multi(gir, x_fp_map, return_intermediates=True)
    res: dict[str, np.ndarray] = {}
    for ir_out, bname in zip(gir.output_names, gir.output_binding_names):
        res[bname] = np.ascontiguousarray(env[ir_out])
    return res


def _build_fp_inputs_for_compiled(rng: np.random.Generator, compiled) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    gir = compiled.graph_ir
    fp_map: dict[str, np.ndarray] = {}
    q_map: dict[str, np.ndarray] = {}
    for idx, (in_name, bname) in enumerate(zip(gir.input_names, gir.input_binding_names)):
        t_in = gir.tensors[in_name]
        shape = tuple(gir.input_onnx_shapes[idx])
        x_fp = rng.uniform(-1.5, 1.5, size=shape).astype(np.float32)
        fp_map[in_name] = x_fp
        sc = float(t_in.scale.reshape(-1)[0])
        zp = int(t_in.zero_point)
        if len(shape) == 4 and t_in.orig_nchw_shape is not None:
            q_arr = np.rint(x_fp / sc + zp)
            np_dt = np.uint8 if t_in.dtype == DType.UINT8 else np.int8
            lo, hi = (0, 255) if np_dt == np.uint8 else (-128, 127)
            q_nhwc = np.clip(q_arr, lo, hi).astype(np_dt).transpose(0, 2, 3, 1)
            q_map[bname] = np.ascontiguousarray(q_nhwc.reshape(t_in.shape_nhwc))
        else:
            q_map[bname] = np.ascontiguousarray(quantize_for_graph(gir, x_fp))
    return fp_map, q_map


def _assert_multi_outputs_0ulp(
    tc: unittest.TestCase,
    ref_map: dict[str, np.ndarray],
    got_map: dict[str, np.ndarray],
    out_bindings: list[PackageIOBinding],
    label: str,
) -> None:
    tc.assertEqual(set(got_map.keys()), set(ref_map.keys()), f"{label}: output key mismatch")
    for ob in out_bindings:
        key = ob.name
        ref_arr = np.ascontiguousarray(ref_map[key])
        got_arr = np.ascontiguousarray(got_map[key])
        tc.assertEqual(got_arr.dtype, ref_arr.dtype, f"{label} [{key}] dtype mismatch")
        tc.assertEqual(got_arr.size, ref_arr.size, f"{label} [{key}] element count mismatch")
        np.testing.assert_array_equal(
            got_arr.reshape(-1),
            ref_arr.reshape(-1),
            err_msg=f"{label} [{key}] 0-ULP mismatch",
        )


_MODEL_D_SESSION_HARNESS_C = r"""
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
    *sz_out = 0u;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void init_dense_view(litenpu_tensor_view_t *v, void *data, uint64_t phys_addr,
                            const litenpu_io_info_t *info)
{
    litenpu_tensor_view_init(v);
    v->data          = data;
    v->_reserved_hw0 = phys_addr;
    v->dtype         = info->dtype;
    v->ndim          = 1u;
    v->shape[0]      = (int64_t)info->byte_size;
}

static int verify_9outs(const char *tag, uint8_t *const out_ptrs[9],
                        const litenpu_io_info_t out_infos[9], const uint8_t *ref_all,
                        uint32_t sample_idx)
{
    size_t off = (size_t)sample_idx * 9u * (size_t)out_infos[0].byte_size;
    for (uint32_t h = 0u; h < 9u; ++h) {
        size_t sz = (size_t)out_infos[h].byte_size;
        if (memcmp(out_ptrs[h], ref_all + off + (size_t)h * sz, sz) != 0) {
            fprintf(stderr, "FAIL [%s] sample=%u head=%u 0-ULP mismatch\n", tag, sample_idx, h);
            return -1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    size_t pkg_sz = 0u, in_sz = 0u, ref_sz = 0u;
    uint8_t *pkg = NULL, *in_all = NULL, *ref_all = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_infos[9];
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess_cached = NULL;
    litenpu_session_t *sess_nocache = NULL;
    litenpu_delegate_t *dlg = NULL;
    int rc = 1;

    if (argc != 4) return 2;
    pkg = read_bin(argv[1], &pkg_sz);
    in_all = read_bin(argv[2], &in_sz);
    ref_all = read_bin(argv[3], &ref_sz);
    if (!pkg || !in_all || !ref_all) goto done;

    if (litenpu_open("mock://", NULL, &dev) != LITENPU_OK || !dev) {
        fprintf(stderr, "FAIL: litenpu_open(mock://)\n");
        goto done;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    if (litenpu_model_load_buffer(dev, pkg, pkg_sz, &mcfg, &model) != LITENPU_OK || !model) {
        fprintf(stderr, "FAIL: litenpu_model_load_buffer\n");
        goto done;
    }
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_inputs != 1u || minfo.num_outputs != 9u) {
        fprintf(stderr, "FAIL: expected 1-in/9-out, got %u/%u\n", minfo.num_inputs, minfo.num_outputs);
        goto done;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL: get_input_info\n");
        goto done;
    }
    for (uint32_t h = 0u; h < 9u; ++h) {
        if (litenpu_model_get_output_info(model, h, &out_infos[h]) != LITENPU_OK) {
            fprintf(stderr, "FAIL: get_output_info[%u]\n", h);
            goto done;
        }
    }

    /* 1. Session with enable_shape_cache=true (num_in + num_out = 10 > 8). */
    litenpu_session_cfg_init_default(&scfg);
    scfg.enable_shape_cache = true;
    int sc_rc = litenpu_session_create(model, &scfg, &sess_cached);
    if (sc_rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: session_create(cache=1) rc=%d (%s)\n", sc_rc, litenpu_strerror(sc_rc));
        goto done;
    }

    uint8_t *out_bufs[9] = {NULL};
    for (uint32_t h = 0u; h < 9u; ++h) {
        out_bufs[h] = (uint8_t *)malloc(out_infos[h].byte_size);
        if (!out_bufs[h]) goto done;
    }

    for (uint32_t s = 0u; s < 4u; ++s) {
        litenpu_tensor_view_t inv, outvs[9];
        litenpu_run_stats_t stats;
        init_dense_view(&inv, in_all + (size_t)s * in_info.byte_size, ~(uint64_t)0ULL, &in_info);
        for (uint32_t h = 0u; h < 9u; ++h) {
            memset(out_bufs[h], 0x5A, out_infos[h].byte_size);
            init_dense_view(&outvs[h], out_bufs[h], ~(uint64_t)0ULL, &out_infos[h]);
        }
        if (litenpu_session_run(sess_cached, &inv, 1u, outvs, 9u, &stats) != LITENPU_OK) {
            fprintf(stderr, "FAIL: session_run(cache=1) %s\n", litenpu_session_last_error(sess_cached));
            goto done;
        }
        if (verify_9outs("cache_true", out_bufs, out_infos, ref_all, s) != 0) goto done;
    }

    /* 2. Session with enable_shape_cache=false (UAF regression guard for >8 IOs & cache disabled). */
    litenpu_session_cfg_init_default(&scfg);
    scfg.enable_shape_cache = false;
    if (litenpu_session_create(model, &scfg, &sess_nocache) != LITENPU_OK) {
        fprintf(stderr, "FAIL: session_create(cache=0)\n");
        goto done;
    }

    for (uint32_t s = 0u; s < 2u; ++s) {
        litenpu_tensor_view_t inv, outvs[9];
        init_dense_view(&inv, in_all + (size_t)s * in_info.byte_size, ~(uint64_t)0ULL, &in_info);
        for (uint32_t h = 0u; h < 9u; ++h) {
            memset(out_bufs[h], 0x3C, out_infos[h].byte_size);
            init_dense_view(&outvs[h], out_bufs[h], ~(uint64_t)0ULL, &out_infos[h]);
        }
        if (litenpu_session_run(sess_nocache, &inv, 1u, outvs, 9u, NULL) != LITENPU_OK) {
            fprintf(stderr, "FAIL: session_run(cache=0) %s\n", litenpu_session_last_error(sess_nocache));
            goto done;
        }
        if (verify_9outs("cache_false", out_bufs, out_infos, ref_all, s) != 0) goto done;
    }

    /* 3. Async out-of-order wait + arena slot exhaustion -> LITENPU_ERR_BUSY. */
    uint8_t *async_outs[10][9];
    memset(async_outs, 0, sizeof(async_outs));
    litenpu_async_handle_t handles[10];
    litenpu_tensor_view_t a_invs[10];
    litenpu_tensor_view_t a_outvs[10][9];
    uint32_t submitted = 0u;
    int busy_rc = 0;

    for (uint32_t k = 0u; k < 10u; ++k) {
        uint32_t s = k % 4u;
        init_dense_view(&a_invs[k], in_all + (size_t)s * in_info.byte_size, ~(uint64_t)0ULL, &in_info);
        for (uint32_t h = 0u; h < 9u; ++h) {
            async_outs[k][h] = (uint8_t *)malloc(out_infos[h].byte_size);
            if (!async_outs[k][h]) goto done_async;
            memset(async_outs[k][h], 0xA5, out_infos[h].byte_size);
            init_dense_view(&a_outvs[k][h], async_outs[k][h], ~(uint64_t)0ULL, &out_infos[h]);
        }
        int arc = litenpu_session_run_async(sess_cached, &a_invs[k], 1u, a_outvs[k], 9u, &handles[k]);
        if (arc == LITENPU_ERR_BUSY) {
            busy_rc = arc;
            break;
        }
        if (arc != LITENPU_OK) {
            fprintf(stderr, "FAIL: run_async[%u] rc=%d (%s)\n", k, arc, litenpu_session_last_error(sess_cached));
            goto done_async;
        }
        submitted += 1u;
    }
    if (submitted < 2u || busy_rc != LITENPU_ERR_BUSY) {
        fprintf(stderr, "FAIL: expected >=2 async slots and LITENPU_ERR_BUSY, got submitted=%u busy_rc=%d\n",
                submitted, busy_rc);
        goto done_async;
    }

    /* Out-of-order wait (reverse order). */
    for (uint32_t idx = submitted; idx > 0u; --idx) {
        uint32_t k = idx - 1u;
        int prc = litenpu_session_poll(sess_cached, handles[k]);
        if (prc < 0) {
            fprintf(stderr, "FAIL: session_poll[%u] rc=%d\n", k, prc);
            goto done_async;
        }
        if (litenpu_session_wait(sess_cached, handles[k], 5000u, NULL) != LITENPU_OK) {
            fprintf(stderr, "FAIL: session_wait[%u] %s\n", k, litenpu_session_last_error(sess_cached));
            goto done_async;
        }
        if (verify_9outs("async_ooo", async_outs[k], out_infos, ref_all, k % 4u) != 0) goto done_async;
    }

    /* Re-submit after freeing async slots. */
    {
        litenpu_async_handle_t h_again;
        if (litenpu_session_run_async(sess_cached, &a_invs[0], 1u, a_outvs[0], 9u, &h_again) != LITENPU_OK ||
            litenpu_session_wait(sess_cached, h_again, 5000u, NULL) != LITENPU_OK) {
            fprintf(stderr, "FAIL: async resubmit after wait failed\n");
            goto done_async;
        }
        if (verify_9outs("async_resubmit", async_outs[0], out_infos, ref_all, 0u) != 0) goto done_async;
    }

    /* 4. Session run_batch with 4 items x 9 outputs. */
    {
        uint8_t *batch_outs[4][9];
        memset(batch_outs, 0, sizeof(batch_outs));
        litenpu_batch_item_t items[4];
        litenpu_tensor_view_t b_invs[4];
        litenpu_tensor_view_t b_outvs[4][9];
        for (uint32_t s = 0u; s < 4u; ++s) {
            init_dense_view(&b_invs[s], in_all + (size_t)s * in_info.byte_size, ~(uint64_t)0ULL, &in_info);
            for (uint32_t h = 0u; h < 9u; ++h) {
                batch_outs[s][h] = (uint8_t *)malloc(out_infos[h].byte_size);
                if (!batch_outs[s][h]) {
                    for (uint32_t ps = 0u; ps < 4u; ++ps)
                        for (uint32_t ph = 0u; ph < 9u; ++ph) free(batch_outs[ps][ph]);
                    goto done_async;
                }
                memset(batch_outs[s][h], 0x77, out_infos[h].byte_size);
                init_dense_view(&b_outvs[s][h], batch_outs[s][h], ~(uint64_t)0ULL, &out_infos[h]);
            }
            items[s].inputs  = &b_invs[s];
            items[s].num_in  = 1u;
            items[s].outputs = b_outvs[s];
            items[s].num_out = 9u;
        }
        int brc_all = litenpu_session_run_batch(sess_cached, items, 4u, 0u, NULL);
        if (brc_all != LITENPU_OK) {
            fprintf(stderr, "FAIL: run_batch %s\n", litenpu_session_last_error(sess_cached));
        } else {
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (verify_9outs("batch", batch_outs[s], out_infos, ref_all, s) != 0) {
                    brc_all = -1;
                    break;
                }
            }
        }
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t h = 0u; h < 9u; ++h) free(batch_outs[s][h]);
        }
        if (brc_all != LITENPU_OK) goto done_async;
    }

    /* 5. Delegate execute (1-in / 9-out). */
    if (litenpu_delegate_init("mock://", pkg, pkg_sz, &mcfg, &dlg) != LITENPU_OK || !dlg) {
        fprintf(stderr, "FAIL: delegate_init\n");
        goto done_async;
    }
    if (litenpu_delegate_num_inputs(dlg) != 1u || litenpu_delegate_num_outputs(dlg) != 9u) {
        fprintf(stderr, "FAIL: delegate counts %u/%u\n",
                litenpu_delegate_num_inputs(dlg), litenpu_delegate_num_outputs(dlg));
        goto done_async;
    }
    {
        litenpu_tensor_view_t dinv, doutvs[9];
        init_dense_view(&dinv, in_all + (size_t)2u * in_info.byte_size, ~(uint64_t)0ULL, &in_info);
        for (uint32_t h = 0u; h < 9u; ++h) {
            memset(out_bufs[h], 0x11, out_infos[h].byte_size);
            init_dense_view(&doutvs[h], out_bufs[h], ~(uint64_t)0ULL, &out_infos[h]);
        }
        if (litenpu_delegate_execute(dlg, &dinv, 1u, doutvs, 9u, NULL) != LITENPU_OK) {
            fprintf(stderr, "FAIL: delegate_execute %s\n", litenpu_delegate_last_error(dlg));
            goto done_async;
        }
        if (verify_9outs("delegate", out_bufs, out_infos, ref_all, 2u) != 0) goto done_async;
    }

    printf("PASS MODEL_D_9OUT_ALL slots=%u 0-ULP\n", submitted);
    rc = 0;

done_async:
    for (uint32_t k = 0u; k < 10u; ++k) {
        for (uint32_t h = 0u; h < 9u; ++h) free(async_outs[k][h]);
    }
    for (uint32_t h = 0u; h < 9u; ++h) free(out_bufs[h]);
done:
    if (dlg) litenpu_delegate_destroy(dlg);
    if (sess_nocache) litenpu_session_destroy(sess_nocache);
    if (sess_cached) litenpu_session_destroy(sess_cached);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(pkg);
    free(in_all);
    free(ref_all);
    return rc;
}
"""


_EDGE_CASES_C = r"""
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
    *sz_out = 0u;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void *alloc_aligned64(size_t nbytes, void **raw_out)
{
    uint8_t *raw = (uint8_t *)malloc(nbytes + 128u);
    uintptr_t p;
    if (!raw) {
        *raw_out = NULL;
        return NULL;
    }
    *raw_out = raw;
    p = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    return (void *)p;
}

int main(int argc, char **argv)
{
    /* argv: <model_d_pkg> <in> <ref9> <bad_concat_pkg> <bad_resize_pkg> <convt_r1_pkg> <convt_in> <convt_ref> */
    if (argc != 9) return 2;

    size_t d_pkg_sz = 0u, d_in_sz = 0u, d_ref_sz = 0u;
    size_t cat_sz = 0u, rsz_sz = 0u, ct_sz = 0u, ct_in_sz = 0u, ct_ref_sz = 0u;
    uint8_t *d_pkg = read_bin(argv[1], &d_pkg_sz);
    uint8_t *d_in  = read_bin(argv[2], &d_in_sz);
    uint8_t *d_ref = read_bin(argv[3], &d_ref_sz);
    uint8_t *cat_pkg = read_bin(argv[4], &cat_sz);
    uint8_t *rsz_pkg = read_bin(argv[5], &rsz_sz);
    uint8_t *ct_pkg  = read_bin(argv[6], &ct_sz);
    uint8_t *ct_in   = read_bin(argv[7], &ct_in_sz);
    uint8_t *ct_ref  = read_bin(argv[8], &ct_ref_sz);

    litenpu_device_t *dev = NULL;
    litenpu_model_t *d_model = NULL;
    litenpu_session_t *d_sess = NULL;
    litenpu_bo_t *small_bo = NULL;
    void *raw_in_a = NULL, *raw_in_b = NULL, *raw_out_a[9] = {0}, *raw_out_b[9] = {0};
    int rc = 1;

    if (!d_pkg || !d_in || !d_ref || !cat_pkg || !rsz_pkg || !ct_pkg || !ct_in || !ct_ref) goto done;

    /* M3: static liblitenpu.a without --whole-archive must resolve mock:// automatically. */
    if (litenpu_open("mock://", NULL, &dev) != LITENPU_OK || !dev) {
        fprintf(stderr, "FAIL [M3]: litenpu_open(mock://) failed on static liblitenpu.a\n");
        goto done;
    }

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    int lrc = litenpu_model_load_buffer(dev, d_pkg, d_pkg_sz, &mcfg, &d_model);
    if (lrc != LITENPU_OK) {
        fprintf(stderr, "FAIL: load model_d rc=%d (%s)\n", lrc, litenpu_strerror(lrc));
        goto done;
    }

    litenpu_io_info_t in_info, out_infos[9];
    if (litenpu_model_get_input_info(d_model, 0u, &in_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL: get_input_info\n");
        goto done;
    }
    for (uint32_t h = 0u; h < 9u; ++h) {
        if (litenpu_model_get_output_info(d_model, h, &out_infos[h]) != LITENPU_OK) {
            fprintf(stderr, "FAIL: get_output_info[%u]\n", h);
            goto done;
        }
    }

    litenpu_session_cfg_t scfg;
    litenpu_session_cfg_init_default(&scfg);
    int scrc = litenpu_session_create(d_model, &scfg, &d_sess);
    if (scrc != LITENPU_OK) {
        fprintf(stderr, "FAIL: session_create rc=%d (%s)\n", scrc, litenpu_strerror(scrc));
        goto done;
    }

    /* M2: 16B-aligned external view (staging fallback) vs 64B-aligned external view (zero-copy). */
    uint8_t *in_64 = (uint8_t *)alloc_aligned64(in_info.byte_size + 64u, &raw_in_a);
    uint8_t *in_16_base = (uint8_t *)alloc_aligned64(in_info.byte_size + 64u, &raw_in_b);
    if (!in_64 || !in_16_base) goto done;
    uint8_t *in_16 = in_16_base + 16u;
    memcpy(in_64, d_in, in_info.byte_size);
    memcpy(in_16, d_in, in_info.byte_size);

    uint8_t *out_64[9], *out_16[9];
    for (uint32_t h = 0u; h < 9u; ++h) {
        out_64[h] = (uint8_t *)alloc_aligned64(out_infos[h].byte_size + 64u, &raw_out_a[h]);
        uint8_t *o_base = (uint8_t *)alloc_aligned64(out_infos[h].byte_size + 64u, &raw_out_b[h]);
        if (!out_64[h] || !o_base) goto done;
        out_16[h] = o_base + 16u;
        memset(out_64[h], 0x22, out_infos[h].byte_size);
        memset(out_16[h], 0x33, out_infos[h].byte_size);
    }

    litenpu_tensor_view_t inv_16, outvs_16[9], inv_64, outvs_64[9];
    litenpu_tensor_view_init(&inv_16);
    inv_16.data          = in_16;
    inv_16._reserved_hw0 = 0x04000010ULL; /* 16B-aligned -> staging fallback */
    inv_16.dtype         = in_info.dtype;
    inv_16.ndim          = 1u;
    inv_16.shape[0]      = (int64_t)in_info.byte_size;
    for (uint32_t h = 0u; h < 9u; ++h) {
        litenpu_tensor_view_init(&outvs_16[h]);
        outvs_16[h].data          = out_16[h];
        outvs_16[h]._reserved_hw0 = 0x05000010ULL + ((uint64_t)h * 0x1000ULL);
        outvs_16[h].dtype         = out_infos[h].dtype;
        outvs_16[h].ndim          = 1u;
        outvs_16[h].shape[0]      = (int64_t)out_infos[h].byte_size;
    }
    if (litenpu_session_run(d_sess, &inv_16, 1u, outvs_16, 9u, NULL) != LITENPU_OK) {
        fprintf(stderr, "FAIL [M2 16B staging]: %s\n", litenpu_session_last_error(d_sess));
        goto done;
    }

    litenpu_tensor_view_init(&inv_64);
    inv_64.data          = in_64;
    inv_64._reserved_hw0 = 0x06000000ULL; /* 64B-aligned -> zero-copy external import */
    inv_64.dtype         = in_info.dtype;
    inv_64.ndim          = 1u;
    inv_64.shape[0]      = (int64_t)in_info.byte_size;
    for (uint32_t h = 0u; h < 9u; ++h) {
        litenpu_tensor_view_init(&outvs_64[h]);
        outvs_64[h].data          = out_64[h];
        outvs_64[h]._reserved_hw0 = 0x07000000ULL + ((uint64_t)h * 0x1000ULL);
        outvs_64[h].dtype         = out_infos[h].dtype;
        outvs_64[h].ndim          = 1u;
        outvs_64[h].shape[0]      = (int64_t)out_infos[h].byte_size;
    }
    if (litenpu_session_run(d_sess, &inv_64, 1u, outvs_64, 9u, NULL) != LITENPU_OK) {
        fprintf(stderr, "FAIL [M2 64B zero-copy]: %s\n", litenpu_session_last_error(d_sess));
        goto done;
    }

    for (uint32_t h = 0u; h < 9u; ++h) {
        size_t sz = (size_t)out_infos[h].byte_size;
        const uint8_t *ref_h = d_ref + (size_t)h * sz;
        if (memcmp(out_16[h], ref_h, sz) != 0 || memcmp(out_64[h], ref_h, sz) != 0) {
            fprintf(stderr, "FAIL [M2]: 0-ULP mismatch at head %u\n", h);
            goto done;
        }
    }

    /* Negative bounds 1: input/output count mismatch -> LITENPU_ERR_INVALID_ARG. */
    if (litenpu_session_run(d_sess, &inv_64, 0u, outvs_64, 9u, NULL) != LITENPU_ERR_INVALID_ARG ||
        litenpu_session_run(d_sess, &inv_64, 1u, outvs_64, 2u, NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: expected LITENPU_ERR_INVALID_ARG on count mismatch\n");
        goto done;
    }

    /* Negative bounds 2: strided bo->size overflow -> LITENPU_ERR_BOUNDS. */
    if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_info.byte_size, &small_bo) != LITENPU_OK) goto done;
    {
        litenpu_tensor_view_t bad_str_in;
        litenpu_tensor_view_init(&bad_str_in);
        bad_str_in.bo              = small_bo;
        bad_str_in.data            = NULL;
        bad_str_in.dtype           = in_info.dtype;
        bad_str_in.ndim            = 2u;
        bad_str_in.shape[0]        = 4;
        bad_str_in.shape[1]        = (int64_t)(in_info.byte_size / 4u);
        bad_str_in.byte_strides[0] = (int64_t)(in_info.byte_size); /* span > bo_size */
        bad_str_in.byte_strides[1] = 1;
        int brc = litenpu_session_run(d_sess, &bad_str_in, 1u, outvs_64, 9u, NULL);
        if (brc != LITENPU_ERR_BOUNDS) {
            fprintf(stderr, "FAIL: expected LITENPU_ERR_BOUNDS for strided bo overflow, got %d\n", brc);
            goto done;
        }
    }

    /* N-6 & N-8: unified driver rejects bad CONCAT aux_u16 & RESIZE_BILINEAR out_c=0 with LITENPU_ERR_BOUNDS. */
    {
        litenpu_model_cfg_t auto_cfg;
        litenpu_model_cfg_init_default(&auto_cfg);
        auto_cfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        litenpu_model_t *bad_m = NULL;
        litenpu_session_t *bad_s = NULL;
        int rc_cat = litenpu_model_load_buffer(dev, cat_pkg, cat_sz, &auto_cfg, &bad_m);
        if (rc_cat == LITENPU_OK) {
            rc_cat = litenpu_session_create(bad_m, &scfg, &bad_s);
        }
        if (bad_s) { litenpu_session_destroy(bad_s); bad_s = NULL; }
        if (bad_m) { litenpu_model_destroy(bad_m); bad_m = NULL; }
        if (rc_cat != LITENPU_ERR_BOUNDS) {
            fprintf(stderr, "FAIL [N-6]: expected LITENPU_ERR_BOUNDS, got %d\n", rc_cat);
            goto done;
        }
        int rc_rsz = litenpu_model_load_buffer(dev, rsz_pkg, rsz_sz, &auto_cfg, &bad_m);
        if (rc_rsz == LITENPU_OK) {
            rc_rsz = litenpu_session_create(bad_m, &scfg, &bad_s);
        }
        if (bad_s) { litenpu_session_destroy(bad_s); bad_s = NULL; }
        if (bad_m) { litenpu_model_destroy(bad_m); bad_m = NULL; }
        if (rc_rsz != LITENPU_ERR_BOUNDS) {
            fprintf(stderr, "FAIL [N-8]: expected LITENPU_ERR_BOUNDS, got %d\n", rc_rsz);
            goto done;
        }

        /* §5: CONV_TRANSPOSE2D with reserved1=0x80 must NOT trigger 17x OOB weight read under ASan. */
        litenpu_model_t *ct_model = NULL;
        litenpu_session_t *ct_sess = NULL;
        if (litenpu_model_load_buffer(dev, ct_pkg, ct_sz, &auto_cfg, &ct_model) != LITENPU_OK) {
            fprintf(stderr, "FAIL [sec5]: ConvTranspose2D reserved1=0x80 load failed\n");
            goto done;
        }
        if (litenpu_session_create(ct_model, &scfg, &ct_sess) != LITENPU_OK) {
            litenpu_model_destroy(ct_model);
            goto done;
        }
        litenpu_io_info_t ct_iinfo, ct_oinfo;
        litenpu_model_get_input_info(ct_model, 0u, &ct_iinfo);
        litenpu_model_get_output_info(ct_model, 0u, &ct_oinfo);
        uint8_t *ct_out = (uint8_t *)malloc(ct_oinfo.byte_size);
        litenpu_tensor_view_t ctin, ctout;
        litenpu_tensor_view_init(&ctin);
        ctin.data = ct_in;
        ctin.dtype = ct_iinfo.dtype;
        ctin.ndim = 1u;
        ctin.shape[0] = (int64_t)ct_iinfo.byte_size;
        litenpu_tensor_view_init(&ctout);
        ctout.data = ct_out;
        ctout.dtype = ct_oinfo.dtype;
        ctout.ndim = 1u;
        ctout.shape[0] = (int64_t)ct_oinfo.byte_size;
        if (litenpu_session_run(ct_sess, &ctin, 1u, &ctout, 1u, NULL) != LITENPU_OK ||
            memcmp(ct_out, ct_ref, ct_oinfo.byte_size) != 0) {
            fprintf(stderr, "FAIL [sec5]: ConvTranspose2D reserved1=0x80 exec/0-ULP failed\n");
            free(ct_out);
            litenpu_session_destroy(ct_sess);
            litenpu_model_destroy(ct_model);
            goto done;
        }
        free(ct_out);
        litenpu_session_destroy(ct_sess);
        litenpu_model_destroy(ct_model);
    }

    printf("PASS EDGE_CASES_M2_M3_BOUNDS_SEC5\n");
    rc = 0;

done:
    for (uint32_t h = 0u; h < 9u; ++h) {
        free(raw_out_a[h]);
        free(raw_out_b[h]);
    }
    free(raw_in_a);
    free(raw_in_b);
    if (small_bo) (void)litenpu_bo_free(dev, small_bo);
    if (d_sess) litenpu_session_destroy(d_sess);
    if (d_model) litenpu_model_destroy(d_model);
    if (dev) litenpu_close(dev);
    free(d_pkg); free(d_in); free(d_ref);
    free(cat_pkg); free(rsz_pkg); free(ct_pkg); free(ct_in); free(ct_ref);
    return rc;
}
"""


class TestMultiOutputE2E(unittest.TestCase):
    """Comprehensive Multi-Output & Edge-Case E2E Verification Suite (no slow `migen.sim`)."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("multi_output_e2e")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls.cfg_cnn = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
        cls.c_sw = HostCSWRuntime(cls._work_root / "c_sw")

        cls.models_onnx = {
            "model_a": _build_model_a_1in_2out(),
            "model_b": _build_model_b_1in_3out_shared_argmax(),
            "model_c": _build_model_c_2in_2out_aliased_long_names(),
            "model_d": _build_model_d_1in_9out_wide(),
        }
        cls.compiled = {
            name: compile_onnx_to_package(onnx_m, hw_config=cls.cfg_cnn)
            for name, onnx_m in cls.models_onnx.items()
        }

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_ir_emulator_csw_0ulp_and_aliasing_and_fusion_guard(self) -> None:
        """Coverage 1: `evaluate_graph_ir_multi == GoldenTileEmulator.run_multi == HostCSWRuntime.run_multi` (0-ULP)."""
        rng = np.random.default_rng(0xE2E001)
        for mname, comp in self.compiled.items():
            with self.subTest(model=mname):
                emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=self.cfg_cnn)
                out_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
                in_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]

                for _ in range(2):
                    fp_map, q_map = _build_fp_inputs_for_compiled(rng, comp)
                    ir_q = _build_ir_quant_map(comp, fp_map)
                    emu_q = emu.run_multi(q_map)
                    csw_q = self.c_sw.run_multi(comp.pkg_bytes, q_map, self.cfg_cnn, cmd_ring=True)

                    _assert_multi_outputs_0ulp(self, ir_q, emu_q, out_bs, f"{mname}:IR_vs_Emu")
                    _assert_multi_outputs_0ulp(self, emu_q, csw_q, out_bs, f"{mname}:Emu_vs_CSW")

                for b in in_bs + out_bs:
                    self.assertLessEqual(len(b.name.encode("utf-8")), 23, f"{mname} binding name > 23B: {b.name!r}")

        # Model B specific checks: shared intermediate output + fusion guard + INT32 ArgMax (C=140 > 128).
        comp_b = self.compiled["model_b"]
        out_b = [b for b in comp_b.lowered.io_bindings if b.direction == IO_DIR_OUTPUT]
        self.assertEqual(len(out_b), 3)
        self.assertEqual(out_b[0].name, comp_b.graph_ir.output_binding_names[0])
        self.assertEqual(out_b[0].name, "shared_oq")
        self.assertEqual(comp_b.graph_ir.onnx_output_names[0], "head0_shared")
        self.assertEqual(DType(out_b[2].dtype), DType.INT32)
        self.assertEqual(int(out_b[2].byte_size), 1 * 4 * 4 * 4)  # 16 x int32

        # Model C specific checks: >24-char names disambiguated <=23B, distinct, shapes preserved.
        comp_c = self.compiled["model_c"]
        out_c = [b for b in comp_c.lowered.io_bindings if b.direction == IO_DIR_OUTPUT]
        self.assertEqual(len(out_c), 2)
        self.assertEqual(len({b.name for b in out_c}), 2, f"Aliased output names collided: {[b.name for b in out_c]}")
        self.assertEqual(out_c[0].arena_offset, out_c[1].arena_offset)
        self.assertEqual((out_c[0].shape0, out_c[0].shape1, out_c[0].shape2, out_c[0].shape3), (1, 8, 4, 4))
        self.assertEqual((out_c[1].shape0, out_c[1].shape1, out_c[1].shape2, out_c[1].shape3), (1, 8, 16, 1))
        self.assertEqual(
            [comp_c.graph_ir.onnx_output_names[0], comp_c.graph_ir.onnx_output_names[1]],
            ["shared_long_output_prefix_head_primary_alpha", "shared_long_output_prefix_head_aliased_beta"],
        )

    def test_02_persistent_scheduler_multi_io_0ulp(self) -> None:
        """Coverage 2: Persistent C scheduler `litenpu_scheduler.c` via `JobFlags.MULTI_IO` (incl. `0` in-arena slots)."""
        lib = self.c_sw.lib
        lib.litenpu_sched_sizeof.argtypes = []
        lib.litenpu_sched_sizeof.restype = ctypes.c_size_t
        lib.litenpu_sched_reset.argtypes = [ctypes.c_void_p]
        lib.litenpu_sched_reset.restype = None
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
        lib.litenpu_sched_add_job.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.litenpu_sched_add_job.restype = ctypes.c_int
        lib.litenpu_sched_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.litenpu_sched_step.restype = ctypes.c_int

        self.c_sw.set_caps(self.cfg_cnn)
        ddr = AlignedBuffer(2 * 1024 * 1024)
        sched_buf = AlignedBuffer(int(lib.litenpu_sched_sizeof()) + 64)
        lib.litenpu_sched_reset(sched_buf.addr)
        lib.litenpu_sched_set_addr_base(sched_buf.addr, ddr.addr)

        tbl_off = 0x1000
        arn_off = 0x10000
        arn_cap = 0x40000
        self.assertEqual(
            int(lib.litenpu_sched_init_table(sched_buf.addr, ddr.addr + tbl_off, 8192, 16, arn_off, arn_cap)),
            LITENPU_OK,
        )

        rng = np.random.default_rng(0xE2E002)
        cursor = 0x80000

        def _alloc_ddr(nbytes: int, data: bytes | None = None) -> int:
            nonlocal cursor
            cursor = align_up(cursor, 64)
            off = cursor
            cursor += align_up(max(64, nbytes), 64)
            if data is not None:
                ctypes.memmove(ddr.addr + off, data, len(data))
            return off

        cases = []
        for idx, (mname, zero_mode) in enumerate([
            ("model_a", "explicit"),
            ("model_b", "explicit"),
            ("model_c", "mixed_zero"),
            ("model_c", "all_zero"),
        ]):
            comp = self.compiled[mname]
            emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=self.cfg_cnn)
            in_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
            out_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]

            fp_map, q_map = _build_fp_inputs_for_compiled(rng, comp)
            ref_map = emu.run_multi(q_map)
            pkg_off = _alloc_ddr(len(comp.pkg_bytes), comp.pkg_bytes)

            if zero_mode == "explicit":
                in_offs = [_alloc_ddr(b.byte_size, q_map[b.name].tobytes()) for b in in_bs]
                out_offs = [_alloc_ddr(b.byte_size) for b in out_bs]
                in_tbl = _alloc_ddr(len(in_offs) * 4, struct.pack(f"<{len(in_offs)}I", *in_offs))
                out_tbl = _alloc_ddr(len(out_offs) * 4, struct.pack(f"<{len(out_offs)}I", *out_offs))
                out_read_locs = out_offs
            elif zero_mode == "mixed_zero":
                # Input 0 explicit DDR, Input 1 staged in arena (ptr=0); Output 0 explicit, Output 1 in-arena (ptr=0).
                in0_off = _alloc_ddr(in_bs[0].byte_size, q_map[in_bs[0].name].tobytes())
                ctypes.memmove(ddr.addr + arn_off + in_bs[1].arena_offset, q_map[in_bs[1].name].tobytes(), in_bs[1].byte_size)
                out0_off = _alloc_ddr(out_bs[0].byte_size)
                in_tbl = _alloc_ddr(8, struct.pack("<2I", in0_off, 0))
                out_tbl = _alloc_ddr(8, struct.pack("<2I", out0_off, 0))
                out_read_locs = [out0_off, arn_off + out_bs[1].arena_offset]
            else:
                # All inputs & outputs in-arena (`input_addr=0, output_addr=0`).
                for b in in_bs:
                    ctypes.memmove(ddr.addr + arn_off + b.arena_offset, q_map[b.name].tobytes(), b.byte_size)
                in_tbl = 0
                out_tbl = 0
                out_read_locs = [arn_off + b.arena_offset for b in out_bs]

            job = JobDesc(
                job_id=500 + idx,
                priority=1,
                flags=int(JobFlags.MULTI_IO),
                pkg_addr=pkg_off,
                pkg_bytes=len(comp.pkg_bytes),
                input_addr=in_tbl,
                output_addr=out_tbl,
                arena_addr=arn_off,
                arena_bytes=arn_cap,
            )
            self.assertEqual(int(lib.litenpu_sched_add_job(sched_buf.addr, job.pack(), None)), LITENPU_OK)
            self.assertEqual(int(lib.litenpu_sched_step(sched_buf.addr, None)), LITENPU_OK)
            _, slots = unpack_job_table(ddr.read_bytes(64 + 16 * 64, tbl_off))
            sl = slots[idx]
            self.assertEqual(sl.state, int(JobState.DONE), f"{mname}/{zero_mode} slot state={sl.state}")
            self.assertEqual(sl.result_rc, LITENPU_OK, f"{mname}/{zero_mode} rc={sl.result_rc}")
            for ob, loc in zip(out_bs, out_read_locs):
                dt = np.int32 if ob.dtype == int(DType.INT32) else (np.uint8 if ob.dtype == int(DType.UINT8) else np.int8)
                got = np.frombuffer(ddr.read_bytes(ob.byte_size, loc), dtype=dt).copy()
                ref = np.ascontiguousarray(ref_map[ob.name]).astype(dt).reshape(-1)
                np.testing.assert_array_equal(got, ref, err_msg=f"sched {mname}/{zero_mode} [{ob.name}] mismatch")

    def test_03_bundle_bench_and_default_model_pkg_multi_io_0ulp(self) -> None:
        """Coverage 3 & 4: `deploy/bundle.py`, `bench/run_hw_test.py`, `BenchHostCSWRunner`, `run_benchmark_suite`, and `default_model_pkg.py`."""
        from demo.baremetal import default_model_pkg

        work = self._work_root / "bundle_bench_demo"
        work.mkdir(parents=True, exist_ok=True)
        csr_csv = work / "csr.csv"
        _write_csr_csv(csr_csv, features_expr="CNN", feature_mask=int(HWFeature.CNN), onchip_bytes=65536)
        fake_fw = work / "fake_fw.bin"
        fake_fw.write_bytes(b"\x13\x00\x00\x00" * 16)

        rng = np.random.default_rng(0xE2E003)
        samples_q: dict[str, list[dict[str, np.ndarray]]] = {}
        ref_outs: dict[str, list[dict[str, np.ndarray]]] = {}
        for mname in ("model_a", "model_b", "model_c", "model_d"):
            comp = self.compiled[mname]
            emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=self.cfg_cnn)
            samples_q[mname] = []
            ref_outs[mname] = []
            for _ in range(2):
                fp_map, q_map = _build_fp_inputs_for_compiled(rng, comp)
                samples_q[mname].append(q_map)
                ref_outs[mname].append(emu.run_multi(q_map))

        # 3a. `create_deployment_bundle` + `build_golden_records_from_bundle` across A/B/C/D.
        models_spec = [{"name": n, "pkg_bytes": self.compiled[n].pkg_bytes} for n in ("model_a", "model_b", "model_c", "model_d")]
        jobs_spec = []
        jid = 1
        for n in ("model_a", "model_b", "model_c", "model_d"):
            for s_i in range(2):
                jobs_spec.append({"job_id": jid, "model": n, "inputs": samples_q[n][s_i]})
                jid += 1

        bdir = work / "bundle"
        manifest = create_deployment_bundle(
            output_dir=bdir,
            firmware_path=fake_fw,
            csr_csv_path=csr_csv,
            hw_config=self.cfg_cnn,
            models=models_spec,
            jobs=jobs_spec,
            print_hints=False,
        )
        self.assertEqual(len(manifest["jobs"]), 8)
        for jb in manifest["jobs"]:
            self.assertTrue(bool(jb["flags"] & int(JobFlags.MULTI_IO)))
            self.assertTrue(jb["multi_io"])

        _tbl_hdr, tbl_slots = unpack_job_table((bdir / "job_table.bin").read_bytes())
        for idx in range(8):
            self.assertTrue(bool(tbl_slots[idx].flags & int(JobFlags.MULTI_IO)))

        _b_meta, golden_recs = build_golden_records_from_bundle(bdir, manifest)
        self.assertEqual(len(golden_recs), 8)
        for rec in golden_recs:
            mname = rec["arch"]
            s_i = (rec["job_id"] - 1) % 2
            self.assertTrue(rec["multi_io"])
            expected_dict = dict(zip(rec["out_names"], rec["expected_outputs"]))
            out_bs = [b for b in self.compiled[mname].lowered.io_bindings if b.direction == IO_DIR_OUTPUT]
            _assert_multi_outputs_0ulp(self, ref_outs[mname][s_i], expected_dict, out_bs, f"bundle:{mname}[{s_i}]")
            if mname == "model_b":
                self.assertEqual(rec["out_dtypes"][2], np.dtype(np.int32))

        # 3b. `BenchHostCSWRunner.run_batch` on A/B/C/D (`cmd_ring=True` and `False`).
        bench_csw = BenchHostCSWRunner(work / "bench_c_build")
        for mname in ("model_a", "model_b", "model_c", "model_d"):
            comp = self.compiled[mname]
            out_bs = [b for b in comp.lowered.io_bindings if b.direction == IO_DIR_OUTPUT]
            in_keys = list(samples_q[mname][0].keys())
            batched_in = {k: np.stack([s[k] for s in samples_q[mname]], axis=0) for k in in_keys}
            for ring_en in (True, False):
                got_batch, _meta = bench_csw.run_batch(comp.pkg_bytes, batched_in, self.cfg_cnn, cmd_ring=ring_en)
                self.assertIsInstance(got_batch, dict)
                for s_i in range(2):
                    got_s = {k: v[s_i] for k, v in got_batch.items()}
                    _assert_multi_outputs_0ulp(self, ref_outs[mname][s_i], got_s, out_bs, f"bench_batch:{mname}:ring={ring_en}[{s_i}]")

        # 3c. `run_benchmark_suite` (`emulator` + `c_sw`) -> 0-ULP!
        suite_report = run_benchmark_suite(
            work_dir=work / "bench_suite",
            backends=("emulator", "c_sw"),
            levels=(1,),
            model_ids=["l1_mnist_mlp_int8"],
            num_samples=2,
            cache_dir=work / "bench_cache",
        )
        self.assertEqual(suite_report["total_mismatches"], 0)
        self.assertEqual(len(suite_report["models"]), 1)

        # 4. `demo/baremetal/default_model_pkg.py` generating multi-IO header + binary payload for Model A.
        onnx_a = work / "model_a.onnx"
        onnx.save(self.models_onnx["model_a"], str(onnx_a))
        out_payload = work / "model_a_payload.bin"
        out_pkg = work / "model_a_pkg.bin"
        rc_comp = default_model_pkg.main([
            "compile-onnx",
            "--onnx", str(onnx_a),
            "--csr-csv", str(csr_csv),
            "--out-payload", str(out_payload),
            "--out-pkg", str(out_pkg),
        ])
        self.assertEqual(rc_comp, 0)
        pay_bytes = out_payload.read_bytes()
        magic, ver, pkg_off, pkg_len, in_off, in_len, out_off, out_len, _nm = struct.unpack("<IIIIIIII32s", pay_bytes[:64])
        self.assertEqual(magic, default_model_pkg.DEMO_ONNX_PAYLOAD_MAGIC)
        self.assertEqual(ver, 1)
        pay_pkg = pay_bytes[pkg_off : pkg_off + pkg_len]
        pay_in = pay_bytes[in_off : in_off + in_len]
        pay_out = pay_bytes[out_off : out_off + out_len]
        emu_a = GoldenTileEmulator(pay_pkg, hw_config=self.cfg_cnn)
        in_bs_a = [b for b in emu_a.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_bs_a = [b for b in emu_a.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        x_arr = np.frombuffer(pay_in, dtype=np.int8)
        emu_a_outs = emu_a.run_multi({in_bs_a[0].name: x_arr})
        csw_a_outs = self.c_sw.run_multi(pay_pkg, {in_bs_a[0].name: x_arr}, self.cfg_cnn)
        _assert_multi_outputs_0ulp(self, emu_a_outs, csw_a_outs, out_bs_a, "default_model_pkg:LNOX")
        concat_emu = b"".join(np.ascontiguousarray(emu_a_outs[b.name]).view(np.uint8).tobytes() for b in out_bs_a)
        self.assertEqual(concat_emu, pay_out)

        # Also exercise `gen-default` multi-IO C header emission with Model A.
        out_hdr = work / "generated_model_a_pkg.h"
        with patch.object(default_model_pkg, "_build_default_cnn_onnx", return_value=self.models_onnx["model_a"]):
            rc_hdr = default_model_pkg.main(["gen-default", "--csr-csv", str(csr_csv), "--out-header", str(out_hdr)])
        self.assertEqual(rc_hdr, 0)
        hdr_txt = out_hdr.read_text(encoding="utf-8")
        self.assertIn("#define DEMO_DEFAULT_NUM_INPUTS       1u", hdr_txt)
        self.assertIn("#define DEMO_DEFAULT_NUM_OUTPUTS      2u", hdr_txt)
        self.assertIn("g_demo_model_out_offsets[2]", hdr_txt)
        self.assertIn("g_demo_model_out_sizes[2]", hdr_txt)
        m_pkg = re.search(r"static\s+const\s+uint8_t\s+g_default_model_pkg\[(\d+)\][^{]*\{(.*?)\};", hdr_txt, re.DOTALL)
        m_in = re.search(r"static\s+const\s+uint8_t\s+g_default_golden_in\[(\d+)\][^{]*\{(.*?)\};", hdr_txt, re.DOTALL)
        m_out = re.search(r"static\s+const\s+uint8_t\s+g_default_golden_out\[(\d+)\][^{]*\{(.*?)\};", hdr_txt, re.DOTALL)
        self.assertIsNotNone(m_pkg)
        self.assertIsNotNone(m_in)
        self.assertIsNotNone(m_out)
        hdr_pkg_b = bytes(int(t, 16) for t in re.findall(r"0x[0-9a-fA-F]+", m_pkg.group(2)))
        hdr_in_b = bytes(int(t, 16) for t in re.findall(r"0x[0-9a-fA-F]+", m_in.group(2)))
        hdr_out_b = bytes(int(t, 16) for t in re.findall(r"0x[0-9a-fA-F]+", m_out.group(2)))
        self.assertEqual(len(hdr_pkg_b), int(m_pkg.group(1)))
        self.assertEqual(hdr_in_b, pay_in)
        self.assertEqual(hdr_out_b, pay_out)

    def test_04_rtl_bridge_execute_multi_and_ring_wrap_no_migen(self) -> None:
        """Coverage 5: `_RTLBridgeLibrary.execute_multi_with_executor` + CommandRing wrap via pure-Python SW executor."""
        bridge = _RTLBridgeLibrary(self._work_root / "rtl_bridge")
        rng = np.random.default_rng(0xE2E004)

        def _make_sw_cmdq_executor(cfg: HardwareConfig):
            def _cmdq_exec(cur_img: bytes, base_off: int, count: int, flush_idx: int):
                self.c_sw.set_caps(cfg)
                mem_buf = AlignedBuffer(len(cur_img), cur_img)
                if flush_idx == 1:
                    for sp in range(8):
                        self.c_sw.lib.litenpu_hal_sw_set_base_reg(0, sp, 0)
                self.c_sw.lib.litenpu_hal_sw_set_dma_base(mem_buf.addr)
                descs_ptr = ctypes.cast(mem_buf.addr + base_off, ctypes.POINTER(CHwTileDesc))
                comp = ctypes.c_uint32(0)
                eidx = ctypes.c_uint32(0)
                cyc = ctypes.c_uint32(0)
                stl = ctypes.c_uint32(0)
                rc = int(
                    self.c_sw.lib.litenpu_hal_submit_desc_batch(
                        0, descs_ptr, int(count),
                        ctypes.byref(comp), ctypes.byref(eidx), ctypes.byref(cyc), ctypes.byref(stl),
                    )
                )
                self.assertEqual(rc, LITENPU_OK, f"SW cmdq executor failed rc={rc}")
                st_word = ((int(cfg.cmdq_fifo_depth) & 0xFF) << 8) | (1 << 1)
                return mem_buf.read_bytes(len(cur_img), 0), int(cyc.value), int(stl.value), st_word, int(comp.value), int(eidx.value)

            def _batch_exec(cur_img: bytes, jobs: list[tuple[int, ...]], flush_idx: int):
                self.c_sw.set_caps(cfg)
                mem_buf = AlignedBuffer(len(cur_img), cur_img)
                if flush_idx == 1:
                    for sp in range(8):
                        self.c_sw.lib.litenpu_hal_sw_set_base_reg(0, sp, 0)
                self.c_sw.lib.litenpu_hal_sw_set_dma_base(mem_buf.addr)
                arr = (CHwTileDesc * len(jobs))()
                for ji, words in enumerate(jobs):
                    raw = struct.pack("<16I", *words)
                    ctypes.memmove(ctypes.byref(arr[ji]), raw, 64)
                comp = ctypes.c_uint32(0)
                eidx = ctypes.c_uint32(0)
                cyc = ctypes.c_uint32(0)
                stl = ctypes.c_uint32(0)
                rc = int(
                    self.c_sw.lib.litenpu_hal_submit_desc_batch(
                        0, arr, len(jobs),
                        ctypes.byref(comp), ctypes.byref(eidx), ctypes.byref(cyc), ctypes.byref(stl),
                    )
                )
                self.assertEqual(rc, LITENPU_OK, f"SW batch executor failed rc={rc}")
                return mem_buf.read_bytes(len(cur_img), 0), int(cyc.value), int(stl.value)

            return _batch_exec, _cmdq_exec

        batch_ex, cmdq_ex = _make_sw_cmdq_executor(self.cfg_cnn)
        for mname in ("model_a", "model_b"):
            comp = self.compiled[mname]
            emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=self.cfg_cnn)
            out_bs = [b for b in emu.io_bindings if b.direction == IO_DIR_OUTPUT]
            _fp_map, q_map = _build_fp_inputs_for_compiled(rng, comp)
            ref_q = emu.run_multi(q_map)

            got_q, meta = bridge.execute_multi_with_executor(
                comp.pkg_bytes, q_map, self.cfg_cnn, batch_ex, cmdq_executor=cmdq_ex, cmd_ring=True,
            )
            self.assertTrue(meta["cmd_ring"])
            self.assertGreater(meta["dispatched_tiles"], 0)
            _assert_multi_outputs_0ulp(self, ref_q, got_q, out_bs, f"rtl_bridge:{mname}")

        # Verify CommandRing wrap splitting (`ring_order=5` -> 32 slots, advancing wptr across 24->48).
        comp_a = self.compiled["model_a"]
        hdr_a = PackageHeader.unpack(comp_a.pkg_bytes)
        ring_slots = 32
        ring_order = 5
        pkg_off = 0
        arena_off = align_up(len(comp_a.pkg_bytes) + 256, 256)
        ring_off = align_up(arena_off + hdr_a.arena_bytes + 256, 64)
        out_off = align_up(ring_off + ring_slots * 64 + 64, 64)
        dram = AlignedBuffer(out_off + 4096)
        ctypes.memmove(dram.addr + pkg_off, comp_a.pkg_bytes, len(comp_a.pkg_bytes))

        observed_chunks: list[tuple[int, int]] = []
        fill_flags = (7 << 3)  # HWOpMode.DMA_2D_OP = 7
        for i in range(ring_slots):
            slot = i
            bval = (i * 13 + 7) & 0xFF
            # HWTileDesc(DMA_2D_OP FILL_CONST) writing 16B to out_off + i*16
            hd = struct.pack(
                "<16I",
                fill_flags, 0, 0, 0, out_off + i * 16,
                0, 16, 16, 0, 0, 0, 1, 1, bval, 0, 0,
            )
            ctypes.memmove(dram.addr + ring_off + slot * 64, hd, 64)

        def _wrap_cmdq_exec(cur_img: bytes, base_off: int, count: int, flush_idx: int):
            observed_chunks.append((base_off - ring_off, count))
            return cmdq_ex(cur_img, base_off, count, flush_idx)

        bridge.lib.litenpu_hal_cmdq_configure_ring.argtypes = [ctypes.c_uint8, ctypes.c_void_p, ctypes.c_uint8]
        bridge.lib.litenpu_hal_cmdq_configure_ring.restype = ctypes.c_int
        bridge.lib.litenpu_hal_submit_cmd_ring.argtypes = [
            ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        bridge.lib.litenpu_hal_submit_cmd_ring.restype = ctypes.c_int

        def _run_wrap(_ctx, cb_error):
            self.assertEqual(
                int(bridge.lib.litenpu_hal_cmdq_configure_ring(0, dram.addr + ring_off, ring_order)),
                LITENPU_OK,
            )
            rptr = ctypes.c_uint32(0)
            seq = ctypes.c_uint32(0)
            eidx = ctypes.c_uint32(0)
            # First submit 24 descriptors (rptr: 0 -> 24).
            self.assertEqual(
                int(bridge.lib.litenpu_hal_submit_cmd_ring(0, 24, 0, 1, ctypes.byref(rptr), ctypes.byref(seq), ctypes.byref(eidx))),
                LITENPU_OK,
            )
            # Next submit wraps from slot 24 across 32 to slot 16 (wptr: 24 -> 48).
            # Rewrite slots 0..15 with values for indices 32..47 before advancing wptr!
            for i in range(32, 48):
                slot = i % ring_slots
                bval = (i * 13 + 7) & 0xFF
                hd = struct.pack(
                    "<16I",
                    fill_flags, 0, 0, 0, out_off + i * 16,
                    0, 16, 16, 0, 0, 0, 1, 1, bval, 0, 0,
                )
                ctypes.memmove(dram.addr + ring_off + slot * 64, hd, 64)
            self.assertEqual(
                int(bridge.lib.litenpu_hal_submit_cmd_ring(0, 48, 0, 1, ctypes.byref(rptr), ctypes.byref(seq), ctypes.byref(eidx))),
                LITENPU_OK,
            )
            if cb_error:
                raise cb_error[0]

        bridge._run_bridged_dram(
            pkg_bytes=comp_a.pkg_bytes,
            hdr=hdr_a,
            dram=dram,
            pkg_off=pkg_off,
            arena_off=arena_off,
            ring_off=ring_off,
            ring_cap=ring_slots,
            cfg=self.cfg_cnn,
            batch_executor=batch_ex,
            cmdq_executor=_wrap_cmdq_exec,
            cmd_ring=True,
            max_k_chunk=0,
            run_fn=_run_wrap,
        )
        self.assertEqual(observed_chunks, [(0, 24), (24 * 64, 8), (0, 16)])
        for i in range(48):
            bval = (i * 13 + 7) & 0xFF
            self.assertEqual(dram.read_bytes(16, out_off + i * 16), bytes([bval]) * 16)

    def _build_asan_driver(self, out_dir: Path) -> tuple[str, Path]:
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc, "CC / gcc is required")
        san_cflags = "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined"
        san_ldflags = "-fsanitize=address,undefined"
        subprocess.run(
            [
                "make", "-C", str(_DRIVER_DIR),
                f"OUT_DIR={out_dir}",
                f"CC={cc}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"EXTRA_CFLAGS={san_cflags}",
                f"EXTRA_LDFLAGS={san_ldflags}",
                f"-j{os.cpu_count() or 4}",
                "clean", "all",
            ],
            env=get_tool_env(include_vivado=False),
            check=True,
            capture_output=True,
            text=True,
        )
        return str(cc), out_dir

    def test_05_unified_driver_wide_9out_session_async_batch_delegate_asan_ubsan(self) -> None:
        """Model D (1-in / 9-out): session cache on/off, async OOO + ERR_BUSY, batch & delegate under ASan+UBSan."""
        work = self._work_root / "drv_model_d"
        work.mkdir(parents=True, exist_ok=True)
        drv_dir = work / "drv_asan"
        cc, drv_out = self._build_asan_driver(drv_dir)

        comp_d = self.compiled["model_d"]
        emu_d = GoldenTileEmulator(comp_d.pkg_bytes, hw_config=self.cfg_cnn)
        in_bs = [b for b in emu_d.io_bindings if b.direction == IO_DIR_INPUT]
        out_bs = [b for b in emu_d.io_bindings if b.direction == IO_DIR_OUTPUT]
        self.assertEqual(len(in_bs), 1)
        self.assertEqual(len(out_bs), 9)

        rng = np.random.default_rng(0xE2E005)
        in_blobs = []
        ref_blobs = []
        for _ in range(4):
            _fp_map, q_map = _build_fp_inputs_for_compiled(rng, comp_d)
            outs = emu_d.run_multi(q_map)
            in_blobs.append(np.ascontiguousarray(q_map[in_bs[0].name]).tobytes())
            ref_blobs.append(b"".join(np.ascontiguousarray(outs[b.name]).tobytes() for b in out_bs))

        pkg_p = work / "model_d.pkg.bin"
        in_p = work / "model_d_in.bin"
        ref_p = work / "model_d_ref.bin"
        pkg_p.write_bytes(comp_d.pkg_bytes)
        in_p.write_bytes(b"".join(in_blobs))
        ref_p.write_bytes(b"".join(ref_blobs))

        harness_c = work / "model_d_harness.c"
        harness_bin = work / "model_d_harness"
        harness_c.write_text(_MODEL_D_SESSION_HARNESS_C, encoding="utf-8")

        subprocess.run(
            [
                cc, "-std=c11", "-O1", "-g", "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
                f"-I{_DRIVER_DIR / 'include'}",
                str(harness_c),
                f"-L{drv_out}", f"-Wl,-rpath,{drv_out}",
                "-llitenpu", "-pthread", "-lm",
                "-o", str(harness_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        proc = subprocess.run(
            [str(harness_bin), str(pkg_p), str(in_p), str(ref_p)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Model D ASan+UBSan driver harness failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS MODEL_D_9OUT_ALL", proc.stdout)

    def test_06_edge_cases_m2_m3_bounds_and_cli_overrides_asan_ubsan(self) -> None:
        """Edge cases: M3 static liblitenpu.a, M2 16B vs 64B, negative bounds, CSR overrides, N-6/N-8/sec5."""
        work = self._work_root / "edge_cases"
        work.mkdir(parents=True, exist_ok=True)
        drv_dir = work / "drv_asan"
        cc, drv_out = self._build_asan_driver(drv_dir)

        # 1) CLI `--csr-csv` + override preservation & mismatched `--simd-k` rejection.
        csr_csv = work / "csr_edge.csv"
        _write_csr_csv(
            csr_csv, features_expr="CNN", feature_mask=int(HWFeature.CNN),
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, onchip_bytes=32768, vram_bytes=0x0100_0000,
        )
        preserved = resolve_cli_hw_config_override(csr_csv=csr_csv, features="CORE_BASE")
        self.assertEqual(preserved.features, HWFeature.CORE_BASE)
        self.assertEqual(preserved.onchip_arena_bytes, 32768)
        self.assertEqual(preserved.vram_bytes, 0x0100_0000)
        self.assertEqual((preserved.tile_m, preserved.tile_n, preserved.tile_k, preserved.simd_k), (16, 16, 16, 8))

        fake_fw = work / "fw.bin"
        fake_fw.write_bytes(b"\x13\x00\x00\x00" * 16)
        # Model A requires CNN features; build a CORE_BASE GEMM model for the `--features CORE_BASE` CLI preservation check.
        core_cfg = HardwareConfig(
            features=HWFeature.CORE_BASE, tile_m=16, tile_n=16, tile_k=16, simd_k=8,
            onchip_arena_bytes=32768, vram_bytes=0x0100_0000,
        )
        rng_cb = np.random.default_rng(777)
        ns_cb, ins_cb = [], []
        cb_x_dq = _add_qdq(ns_cb, ins_cb, "x", "xin", 0.04, 0)
        cb_w = (rng_cb.standard_normal((8, 8)) * 0.2).astype(np.float32)
        cb_wsc = np.full((8,), 0.01, dtype=np.float32)
        cb_wq = np.clip(np.rint(cb_w / cb_wsc[None, :]), -127, 127).astype(np.int8)
        ins_cb.extend([
            numpy_helper.from_array(cb_wq, "cb_wq"),
            numpy_helper.from_array(cb_wsc, "cb_wsc"),
            numpy_helper.from_array(np.zeros((8,), dtype=np.int8), "cb_wzp"),
        ])
        ns_cb.append(helper.make_node("DequantizeLinear", ["cb_wq", "cb_wsc", "cb_wzp"], ["cb_wdq"], axis=1))
        ns_cb.append(helper.make_node("MatMul", [cb_x_dq, "cb_wdq"], ["cb_mm"]))
        cb_y = _add_qdq(ns_cb, ins_cb, "cb_mm", "cb_out", 0.05, 0)
        ns_cb.append(helper.make_node("Identity", [cb_y], ["y"]))
        cb_onnx = helper.make_model(
            helper.make_graph(
                ns_cb, "core_base_gemm",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 8])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 8])],
                ins_cb,
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        core_comp = compile_onnx_to_package(cb_onnx, hw_config=core_cfg)
        pkg_cb_path = work / "core_base.pkg.bin"
        pkg_cb_path.write_bytes(core_comp.pkg_bytes)
        cli_bdir = work / "cli_bundle"
        rc_b = bundle_main([
            "--output-dir", str(cli_bdir),
            "--csr-csv", str(csr_csv),
            "--firmware", str(fake_fw),
            "--model", f"core_base={pkg_cb_path}",
            "--features", "CORE_BASE",
            "--quiet",
        ])
        self.assertEqual(rc_b, 0)
        cli_man = json.loads((cli_bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(cli_man["hw_config"]["features"], "CORE_BASE")
        self.assertEqual(cli_man["hw_config"]["onchip_arena_bytes"], 32768)
        self.assertEqual(cli_man["hw_config"]["simd_k"], 8)

        with self.assertRaises(ValueError):
            resolve_cli_hw_config_override(csr_csv=csr_csv, simd_k=4)

        bad_cli = subprocess.run(
            [
                os.environ.get("PYTHON_BIN") or shutil.which("python3") or "python3",
                str(_REPO_ROOT / "deploy" / "bundle.py"),
                "--output-dir", str(work / "bad_bundle"),
                "--csr-csv", str(csr_csv),
                "--firmware", str(fake_fw),
                "--simd-k", "4",
                "--quiet",
            ],
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)
        self.assertIn("simd_k", bad_cli.stderr)

        # 2) Craft N-6 (bad CONCAT aux_u16), N-8 (RESIZE_BILINEAR out_c=0), §5 (CONV_TRANSPOSE2D reserved1=0x80).
        bad_concat = LayerDesc(
            op_type=int(OpType.CONCAT), flags=0,
            in_h=2, in_w=2, in_c=4, out_h=4, out_w=2, out_c=4,
            in_arena_off=0, out_arena_off=64,
            reserved3=3, reserved5=SUBFLAG_AXIS_H,  # aux_u16=3 -> 3 + 2 > 4 (OOB)
        )
        bad_concat_pkg = _assemble_crafted_pkg(
            layers=[bad_concat], weights_blob=b"", epilogue_blob=b"\x00" * 64,
            arena_bytes=256, input_offset=0, input_bytes=16, output_offset=64, output_bytes=32,
            hw_cfg=self.cfg_cnn,
        )
        bad_resize = LayerDesc(
            op_type=int(OpType.RESIZE_BILINEAR), flags=0,
            in_h=2, in_w=2, in_c=4, out_h=4, out_w=4, out_c=0,
            in_arena_off=0, out_arena_off=64,
        )
        bad_resize_pkg = _assemble_crafted_pkg(
            layers=[bad_resize], weights_blob=b"", epilogue_blob=b"\x00" * 64,
            arena_bytes=256, input_offset=0, input_bytes=16, output_offset=64, output_bytes=64,
            hw_cfg=self.cfg_cnn,
        )

        # §5: valid 1x1 CONV_TRANSPOSE2D with reserved1=0x80 (previously caused 17x OOB weight read).
        rng = np.random.default_rng(0x55AA)
        w_ct = rng.integers(-8, 9, size=(4, 4), dtype=np.int8)
        epi_ct = b"".join(ChannelEpilogue(0, 1 << 30, 0).pack() for _ in range(4))
        convt_layer = LayerDesc(
            op_type=int(OpType.CONV_TRANSPOSE2D),
            flags=0,
            in_h=2, in_w=2, in_c=4, out_h=2, out_w=2, out_c=4,
            m_padded=4, n_padded=4, k_padded=4,
            kernel_packed=(1 << 12) | (1 << 8) | (1 << 4) | 1,
            in_arena_off=0, out_arena_off=64,
            weight_pkg_off=0, epilogue_pkg_off=0,
            clamp_min=-128, clamp_max=127,
            reserved1=0x80,
        )
        convt_pkg = _assemble_crafted_pkg(
            layers=[convt_layer], weights_blob=w_ct.tobytes(), epilogue_blob=epi_ct,
            arena_bytes=256, input_offset=0, input_bytes=16, output_offset=64, output_bytes=16,
            hw_cfg=self.cfg_cnn,
        )
        ct_in = rng.integers(-6, 7, size=(2, 2, 4), dtype=np.int8)
        ct_ref = GoldenTileEmulator(convt_pkg, hw_config=self.cfg_cnn).run(ct_in)

        # Verify N-6, N-8, and §5 on HostCSWRuntime (`software/src/litenpu_runtime.c`).
        self.assertEqual(self.c_sw.check_init(bad_concat_pkg, self.cfg_cnn), LITENPU_ERR_BOUNDS)
        self.assertEqual(self.c_sw.check_init(bad_resize_pkg, self.cfg_cnn), LITENPU_ERR_BOUNDS)
        ct_csw, _ = self.c_sw.run_package(convt_pkg, ct_in, self.cfg_cnn)
        np.testing.assert_array_equal(ct_csw.reshape(-1), ct_ref.reshape(-1))

        # 3) Compile & run C edge-case suite linking STATIC `liblitenpu.a` WITHOUT `--whole-archive` under ASan+UBSan!
        comp_d = self.compiled["model_d"]
        emu_d = GoldenTileEmulator(comp_d.pkg_bytes, hw_config=self.cfg_cnn)
        in_bs_d = [b for b in emu_d.io_bindings if b.direction == IO_DIR_INPUT]
        out_bs_d = [b for b in emu_d.io_bindings if b.direction == IO_DIR_OUTPUT]
        _fp_d, q_d = _build_fp_inputs_for_compiled(rng, comp_d)
        ref_d = emu_d.run_multi(q_d)
        d_in_bytes = np.ascontiguousarray(q_d[in_bs_d[0].name]).tobytes()
        d_ref_bytes = b"".join(np.ascontiguousarray(ref_d[b.name]).tobytes() for b in out_bs_d)

        files = {
            "d_pkg": comp_d.pkg_bytes,
            "d_in": d_in_bytes,
            "d_ref": d_ref_bytes,
            "cat": bad_concat_pkg,
            "rsz": bad_resize_pkg,
            "ct_pkg": convt_pkg,
            "ct_in": ct_in.tobytes(),
            "ct_ref": ct_ref.tobytes(),
        }
        paths = {}
        for k, blob in files.items():
            p = work / f"{k}.bin"
            p.write_bytes(blob)
            paths[k] = str(p)

        edge_c = work / "edge_cases.c"
        edge_bin = work / "edge_cases_static"
        edge_c.write_text(_EDGE_CASES_C, encoding="utf-8")

        # Link directly against `liblitenpu.a` WITHOUT `-Wl,--whole-archive` (M3 regression test!).
        subprocess.run(
            [
                cc, "-std=c11", "-O1", "-g", "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
                f"-I{_DRIVER_DIR / 'include'}",
                str(edge_c),
                str(drv_out / "liblitenpu.a"),
                "-pthread", "-lm",
                "-o", str(edge_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        proc = subprocess.run(
            [str(edge_bin), *[paths[k] for k in ("d_pkg", "d_in", "d_ref", "cat", "rsz", "ct_pkg", "ct_in", "ct_ref")]],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Edge-case static ASan+UBSan binary failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS EDGE_CASES_M2_M3_BOUNDS_SEC5", proc.stdout)

    def test_07_run_hw_test_onnx_multi_io_bundle_only(self) -> None:
        """Verify `bench/run_hw_test.py --onnx` compiles 1-in/2-out ONNX and stages MULTI_IO bundle."""
        from litenpu.bench.run_hw_test import main as run_hw_test_main

        work = self._work_root / "run_hw_test_onnx_multi"
        work.mkdir(parents=True, exist_ok=True)
        csr_csv = work / "csr.csv"
        _write_csr_csv(csr_csv, features_expr="CNN", feature_mask=int(HWFeature.CNN), onchip_bytes=65536)
        (work / "litenpu_scheduler_fw.bin").write_bytes(b"\x13\x00\x00\x00" * 16)
        onnx_a = work / "model_a.onnx"
        onnx.save(self.models_onnx["model_a"], str(onnx_a))

        rc = run_hw_test_main([
            "--csr-csv", str(csr_csv),
            "--onnx", str(onnx_a),
            "--samples", "3",
            "--work-dir", str(work / "hw_work"),
            "--bundle-only",
        ])
        self.assertEqual(rc, 0)
        bdir = work / "hw_work" / "bundle"
        manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["jobs"]), 3)
        self.assertTrue(all(j["multi_io"] and (j["flags"] & int(JobFlags.MULTI_IO)) for j in manifest["jobs"]))
        _meta, exp_recs = build_golden_records_from_bundle(bdir, manifest)
        self.assertEqual(len(exp_recs), 3)
        for rec in exp_recs:
            self.assertTrue(rec["multi_io"])
            self.assertEqual(len(rec["expected_outputs"]), 2)

    def test_08_live_xsim_run_multi_0ulp(self) -> None:
        """Verify live Vivado `xsim` (`dram_mode='stalled'`) `run_multi()` 0-ULP on Models A & B."""
        xsim_work = self._work_root / "xsim_live_multi"
        xsim_work.mkdir(parents=True, exist_ok=True)
        snap = XSimSnapshotRunner.get_or_build(xsim_work, self.cfg_cnn)
        if not snap.available:
            self.skipTest("Vivado xsim (xvlog/xelab/xsim) is not available")

        runner = VivadoXSimRunner(work_dir=xsim_work, dram_mode="stalled")
        rng = np.random.default_rng(0xF308)

        for mname, cmd_ring_modes in (("model_a", (True, False)), ("model_b", (True,))):
            comp = self.compiled[mname]
            emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=self.cfg_cnn)
            out_bs = [b for b in emu.io_bindings if b.direction == IO_DIR_OUTPUT]
            _fp_map, q_map = _build_fp_inputs_for_compiled(rng, comp)
            ref_outs = emu.run_multi(q_map)

            for cmd_ring in cmd_ring_modes:
                with self.subTest(model=mname, cmd_ring=cmd_ring):
                    got_outs = runner.run_multi(comp.pkg_bytes, q_map, self.cfg_cnn, cmd_ring=cmd_ring)
                    self.assertEqual(list(got_outs.keys()), list(ref_outs.keys()))
                    for ob in out_bs:
                        r = ref_outs[ob.name]
                        g = got_outs[ob.name]
                        self.assertEqual(g.dtype, r.dtype)
                        self.assertEqual(g.shape, r.shape)
                        self.assertEqual(
                            np.ascontiguousarray(g).view(np.uint8).tobytes(),
                            np.ascontiguousarray(r).view(np.uint8).tobytes(),
                            f"{mname}[{ob.name}](cmd_ring={cmd_ring}): live xsim 0-ULP mismatch",
                        )


if __name__ == "__main__":
    unittest.main()
