#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Comprehensive multi-output & edge-case E2E verification suite (no slow `migen.sim`)."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    DType,
    HWFeature,
    HardwareConfig,
    compute_crc32,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    PackageParseError,
    compile_onnx_to_package,
    evaluate_graph_ir_multi,
    parse_package,
    quantize_input_nchw_to_nhwc,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import V6PackageError
from litenpu.deploy.bundle import (
    create_deployment_bundle,
    main as bundle_main,
    resolve_cli_hw_config_override,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_DIR = _REPO_ROOT / "driver"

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


# v6 Package Mutation Helpers ---------------------------------------------------------------------

def _v6_section_entry(raw: bytes, section_id: int) -> tuple[int, int, int]:
    count = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT))[0]
    for idx in range(int(count)):
        pos = int(ps.PKG_V6_DIRECTORY_OFFSET) + idx * int(ps.SECTION_ENTRY_BYTES)
        sid, _flags, off, size, _align, _crc, _res, _h = struct.unpack_from(
            "<HHIIIIIQ", raw, pos
        )
        if int(sid) == int(section_id):
            return pos, int(off), int(size)
    raise AssertionError(f"v6 section {section_id} not found")


def _fnv1a64(data: bytes) -> int:
    h = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _v6_resign(raw: bytearray, pos: int, off: int, size: int) -> bytes:
    payload = bytes(raw[off:off + size])
    struct.pack_into(
        "<I", raw, pos + int(ps.LP_SECTION_ENTRY_OFFSET_CRC32), int(compute_crc32(payload))
    )
    struct.pack_into(
        "<Q", raw, pos + int(ps.LP_SECTION_ENTRY_OFFSET_HASH), _fnv1a64(payload)
    )
    hdr_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE))[0]
    total = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE))[0]
    struct.pack_into(
        "<I",
        raw,
        int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
        int(compute_crc32(bytes(raw[hdr_size:total]))),
    )
    return bytes(raw)


def _v6_negative_packages(compiled) -> dict[str, bytes]:
    """Build deterministic negative v6 packages (ABI, LCP2/IO, plan, OpRecord, template, reloc)."""
    pkg = bytes(compiled.pkg_bytes)
    parsed = compiled.parsed_package
    chdr = pp.unpack_constants_header(parsed.constants)
    out: dict[str, bytes] = {}

    for abi in (4, 5):
        bad = bytearray(pkg)
        struct.pack_into("<I", bad, 4, abi)
        out[f"abi{abi}"] = bytes(bad)
    bad = bytearray(pkg)
    struct.pack_into("<I", bad, 0, 0x12345678)
    out["magic"] = bytes(bad)

    def mutate_constants(fn) -> bytes:
        pos, off, size = _v6_section_entry(pkg, int(ps.SECTION_ID_CONSTANTS))
        raw = bytearray(pkg)
        fn(raw, off)
        return _v6_resign(raw, pos, off, size)

    def mut_op_magic(raw, off):
        raw[off + chdr.op_records_offset:off + chdr.op_records_offset + 4] = b"\x00\x00\x00\x00"

    def mut_lcp2_magic(raw, off):
        raw[off:off + 4] = b"XXXX"

    def mut_io_dir(raw, off):
        raw[off + chdr.io_records_offset] = 9

    def mut_io_arena(raw, off):
        struct.pack_into("<I", raw, off + chdr.io_records_offset + 4, 0x7FFFFFFF)

    out["op_magic"] = mutate_constants(mut_op_magic)
    out["lcp2_magic"] = mutate_constants(mut_lcp2_magic)
    out["io_dir"] = mutate_constants(mut_io_dir)
    out["io_arena"] = mutate_constants(mut_io_arena)

    def mutate_exec_plan(rel_off: int, value: int) -> bytes:
        pos, off, size = _v6_section_entry(pkg, int(ps.SECTION_ID_EXEC_PLAN))
        raw = bytearray(pkg)
        struct.pack_into("<I", raw, off + rel_off, value)
        return _v6_resign(raw, pos, off, size)

    out["plan_num_io"] = mutate_exec_plan(int(ps.LP_PLAN_HEADER_OFFSET_NUM_IO), 2)
    out["plan_num_out"] = mutate_exec_plan(int(ps.LP_PLAN_HEADER_OFFSET_NUM_OUTPUTS), 1)

    bad_tpl = bytearray(parsed.templates)
    struct.pack_into(
        "<I",
        bad_tpl,
        60,
        (0xF << int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)) & 0xFFFFFFFF,
    )
    out["template"] = ps.build_v6_package(replace(parsed.plan, templates=bytes(bad_tpl)))
    out["reloc"] = ps.build_v6_package(
        replace(
            parsed.plan,
            relocs=(replace(parsed.relocs[0], width=16),) + tuple(parsed.relocs[1:]),
        )
    )
    out["step_kind"] = ps.build_v6_package(
        replace(
            parsed.plan,
            steps=(replace(parsed.steps[0], kind=250),) + tuple(parsed.steps[1:]),
        )
    )
    return out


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

def _quantize_for_graph(gir, x_fp32: np.ndarray) -> np.ndarray:
    """Quantize one ONNX-shaped input into the exact layout expected by `GraphIR`."""
    in_dt = gir.input_dtype
    in_is_nchw = gir.input_tensor.orig_nchw_shape is not None
    in_shp = tuple(gir.input_nchw_shape)
    is_ncl_3d = in_is_nchw and len(in_shp) == 3
    return quantize_input_nchw_to_nhwc(
        x_fp32,
        gir.input_scale,
        gir.input_zp,
        in_dt,
        nchw=(in_is_nchw and not is_ncl_3d),
        ncl_3d=is_ncl_3d,
    )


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
            q_map[bname] = np.ascontiguousarray(_quantize_for_graph(gir, x_fp))
    return fp_map, q_map


def _assert_multi_outputs_0ulp(
    tc: unittest.TestCase,
    ref_map: dict[str, np.ndarray],
    got_map: dict[str, np.ndarray],
    out_bindings: list[object],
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


def _build_compiled_io_frames(compiled, hw_config, *, seed: int, nframes: int):
    """Generate dense input blobs and emulator/IR-verified expected output bytes per frame."""
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_config)
    in_recs = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    out_recs = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
    gir = compiled.graph_ir
    rng = np.random.default_rng(seed)
    frames: list[tuple[list[bytes], bytes]] = []
    for _ in range(nframes):
        fp_map, q_map = _build_fp_inputs_for_compiled(rng, compiled)
        ir_q = _build_ir_quant_map(compiled, fp_map)
        emu_q = emu.run_multi(q_map)
        for _ir_out, bname in zip(gir.output_names, gir.output_binding_names):
            np.testing.assert_array_equal(
                np.ascontiguousarray(emu_q[bname]).reshape(-1),
                np.ascontiguousarray(ir_q[bname]).reshape(-1),
                err_msg=f"emulator vs IR mismatch for {bname}",
            )
        in_blobs = [np.ascontiguousarray(q_map[b.name]).tobytes() for b in in_recs]
        out_blobs = [np.ascontiguousarray(emu_q[b.name]).tobytes() for b in out_recs]
        for rec, blob in zip(in_recs, in_blobs):
            assert len(blob) == int(rec.byte_size), (rec.name, len(blob), int(rec.byte_size))
        for rec, blob in zip(out_recs, out_blobs):
            assert len(blob) == int(rec.byte_size), (rec.name, len(blob), int(rec.byte_size))
        frames.append((in_blobs, b"".join(out_blobs)))
    return in_recs, out_recs, frames


def _write_single_input_frames(
    base_dir: Path,
    frames: list[tuple[list[bytes], bytes]],
) -> tuple[list[Path], list[Path]]:
    base_dir.mkdir(parents=True, exist_ok=True)
    in_paths: list[Path] = []
    exp_paths: list[Path] = []
    for idx, (in_blobs, expected_all) in enumerate(frames):
        assert len(in_blobs) == 1, f"expected 1 input per frame, got {len(in_blobs)}"
        in_path = base_dir / f"in_{idx}.bin"
        exp_path = base_dir / f"expected_{idx}.bin"
        in_path.write_bytes(in_blobs[0])
        exp_path.write_bytes(expected_all)
        in_paths.append(in_path)
        exp_paths.append(exp_path)
    return in_paths, exp_paths


_MODEL_D_SESSION_HARNESS_C = r"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

#define MD_OK                   0
#define MD_FAIL                 1
#define MD_USAGE_RC             2
#define MD_ZERO                 0u
#define MD_ONE                  1u
#define MD_TWO                  2u
#define MD_ARGC                 10
#define MD_ARGV_PKG             1u
#define MD_ARGV_IN_BASE         2u
#define MD_ARGV_EXP_BASE        6u
#define MD_FRAME_COUNT          4u
#define MD_NUM_INPUTS           1u
#define MD_NUM_OUTPUTS          9u
#define MD_MIN_LAYERS           1u
#define MD_DIM_BATCH            1u
#define MD_DIM_CHANNELS         16u
#define MD_DIM_H                4u
#define MD_DIM_W                4u
#define MD_NDIM                 4u
#define MD_IO_BYTES             256u
#define MD_ROW_STRIDE_BYTES     16u
#define MD_INPUT_ZP             (-2)
#define MD_TOTAL_OUT_BYTES      (MD_NUM_OUTPUTS * MD_IO_BYTES)
#define MD_GUARD_BYTES          64u
#define MD_GUARD_SENTINEL       0xA5u
#define MD_HANDLE_SENTINEL      0xAAu
#define MD_RESERVED_WORDS       3u
#define MD_SESSION_COUNT        2u
#define MD_REPEAT_PASSES        2u
#define MD_SYNC_REPEATS         2u
#define MD_BATCH_FLAGS          0u
#define MD_WAIT_TIMEOUT_MS      5000u
#define MD_POLL_SPIN_LIMIT      1000000u
#define MD_NAME_CAP             16u
#define MD_OUTPUT_NAME_PREFIX   "hd"
#define MD_OUTPUT_NAME_SUFFIX   "_oq"
#define MD_INPUT_NAME           "x"
#define MD_MOCK_URI             "mock://"
#define MD_ABI_VERSION_OFFSET   4u
#define MD_BAD_ABI_VERSION      5u
#define MD_OUT_SLOT_BYTES       (MD_GUARD_BYTES + MD_IO_BYTES + MD_GUARD_BYTES)
#define MD_FRAME_OUT_BYTES      (MD_NUM_OUTPUTS * MD_OUT_SLOT_BYTES)
#define MD_BATCH_OUT_BYTES      (MD_FRAME_COUNT * MD_FRAME_OUT_BYTES)
#define MD_ASYNC_MODE_WAIT      MD_ZERO
#define MD_ASYNC_MODE_POLL      MD_ONE

static uint8_t *md_read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = (size_t)MD_ZERO;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + (size_t)MD_ONE);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, (size_t)MD_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void md_put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void md_init_dense_view(litenpu_tensor_view_t *v, void *data, const litenpu_io_info_t *info)
{
    litenpu_tensor_view_init(v);
    v->data     = data;
    v->dtype    = info->dtype;
    v->ndim     = (uint32_t)MD_ONE;
    v->shape[0] = (int64_t)info->byte_size;
}

static void md_prepare_outputs(
    uint8_t                   *storage,
    litenpu_tensor_view_t     *views,
    const litenpu_io_info_t   *infos)
{
    uint32_t h;
    for (h = MD_ZERO; h < MD_NUM_OUTPUTS; ++h) {
        uint8_t *base = storage + (size_t)h * (size_t)MD_OUT_SLOT_BYTES;
        memset(base, MD_GUARD_SENTINEL, (size_t)MD_GUARD_BYTES);
        memset(base + MD_GUARD_BYTES, 0, (size_t)MD_IO_BYTES);
        memset(base + MD_GUARD_BYTES + MD_IO_BYTES,
               MD_GUARD_SENTINEL, (size_t)MD_GUARD_BYTES);
        md_init_dense_view(&views[h], base + MD_GUARD_BYTES, &infos[h]);
    }
}

static int md_check_guards(const uint8_t *base)
{
    uint32_t i;
    for (i = MD_ZERO; i < MD_GUARD_BYTES; ++i) {
        if (base[i] != MD_GUARD_SENTINEL ||
            base[MD_GUARD_BYTES + MD_IO_BYTES + i] != MD_GUARD_SENTINEL) {
            return MD_FAIL;
        }
    }
    return MD_OK;
}

static int md_verify_outputs(
    const uint8_t *storage,
    const uint8_t *expected,
    const char    *label)
{
    uint32_t h;
    uint32_t b;
    for (h = MD_ZERO; h < MD_NUM_OUTPUTS; ++h) {
        const uint8_t *base = storage + (size_t)h * (size_t)MD_OUT_SLOT_BYTES;
        if (md_check_guards(base) != MD_OK) {
            fprintf(stderr, "FAIL %s out=%u guard corrupt\n", label, (unsigned)h);
            return MD_FAIL;
        }
        for (b = MD_ZERO; b < MD_IO_BYTES; ++b) {
            uint8_t got = base[MD_GUARD_BYTES + b];
            uint8_t exp = expected[(size_t)h * (size_t)MD_IO_BYTES + (size_t)b];
            if (got != exp) {
                fprintf(stderr, "FAIL %s out=%u byte=%u got=%u exp=%u\n",
                        label, (unsigned)h, (unsigned)b,
                        (unsigned)got, (unsigned)exp);
                return MD_FAIL;
            }
        }
    }
    return MD_OK;
}

int main(int argc, char **argv)
{
    size_t pkg_sz = (size_t)MD_ZERO;
    size_t in_sz[MD_FRAME_COUNT];
    size_t exp_sz[MD_FRAME_COUNT];
    uint8_t *pkg = NULL;
    uint8_t *in_buf[MD_FRAME_COUNT];
    uint8_t *exp_buf[MD_FRAME_COUNT];
    uint8_t *bad = NULL;
    uint8_t *out_storage = NULL;
    uint8_t *batch_storage = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_model_t *bad_model = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_infos[MD_NUM_OUTPUTS];
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess[MD_SESSION_COUNT];
    litenpu_delegate_t *dlg = NULL;
    litenpu_tensor_view_t in_view;
    litenpu_tensor_view_t inv[MD_FRAME_COUNT][MD_NUM_INPUTS];
    litenpu_tensor_view_t outvs[MD_NUM_OUTPUTS];
    litenpu_tensor_view_t boutvs[MD_FRAME_COUNT][MD_NUM_OUTPUTS];
    litenpu_batch_item_t items[MD_FRAME_COUNT];
    litenpu_run_stats_t stats;
    litenpu_async_handle_t ah;
    uint32_t i;
    uint32_t c;
    uint32_t r;
    uint32_t h;
    uint32_t pass;
    int rc;
    int status = MD_FAIL;

    if (argc != MD_ARGC) return MD_USAGE_RC;
    memset(in_buf, 0, sizeof(in_buf));
    memset(exp_buf, 0, sizeof(exp_buf));
    memset(in_sz, 0, sizeof(in_sz));
    memset(exp_sz, 0, sizeof(exp_sz));
    memset(sess, 0, sizeof(sess));
    memset(&stats, 0, sizeof(stats));

    pkg = md_read_bin(argv[MD_ARGV_PKG], &pkg_sz);
    if (!pkg || pkg_sz == (size_t)MD_ZERO) {
        fprintf(stderr, "FAIL: read package\n");
        goto done;
    }
    for (i = MD_ZERO; i < MD_FRAME_COUNT; ++i) {
        in_buf[i] = md_read_bin(argv[MD_ARGV_IN_BASE + i], &in_sz[i]);
        exp_buf[i] = md_read_bin(argv[MD_ARGV_EXP_BASE + i], &exp_sz[i]);
        if (!in_buf[i] || !exp_buf[i] ||
            in_sz[i] != (size_t)MD_IO_BYTES ||
            exp_sz[i] != (size_t)MD_TOTAL_OUT_BYTES) {
            fprintf(stderr, "FAIL: read frame %u fixtures\n", (unsigned)i);
            goto done;
        }
    }

    if (litenpu_open(MD_MOCK_URI, NULL, &dev) != LITENPU_OK || !dev) {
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
        minfo.num_inputs != MD_NUM_INPUTS || minfo.num_outputs != MD_NUM_OUTPUTS ||
        minfo.num_layers < MD_MIN_LAYERS || minfo.total_arena_bytes == 0ULL ||
        minfo.required_features == 0u ||
        (minfo.required_features & ~(uint32_t)LITENPU_FEAT_FULL) != 0u) {
        fprintf(stderr, "FAIL: model info 1-in/9-out mismatch\n");
        goto done;
    }
    if (litenpu_model_get_input_info(model, MD_ZERO, &in_info) != LITENPU_OK ||
        in_info.direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
        in_info.dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        in_info.ndim != MD_NDIM ||
        in_info.shape[0] != MD_DIM_BATCH || in_info.shape[1] != MD_DIM_CHANNELS ||
        in_info.shape[2] != MD_DIM_H || in_info.shape[3] != MD_DIM_W ||
        in_info.layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
        in_info.byte_size != MD_IO_BYTES ||
        in_info.row_stride_bytes != MD_ROW_STRIDE_BYTES ||
        in_info.prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
        in_info.zp != MD_INPUT_ZP || in_info.scale <= 0.0f ||
        strcmp(in_info.name, MD_INPUT_NAME) != 0) {
        fprintf(stderr, "FAIL: input v6 IO metadata mismatch\n");
        goto done;
    }
    for (h = MD_ZERO; h < MD_NUM_OUTPUTS; ++h) {
        char exp_name[MD_NAME_CAP];
        snprintf(exp_name, sizeof(exp_name), "%s%u%s",
                 MD_OUTPUT_NAME_PREFIX, (unsigned)h, MD_OUTPUT_NAME_SUFFIX);
        if (litenpu_model_get_output_info(model, h, &out_infos[h]) != LITENPU_OK ||
            out_infos[h].direction != (uint8_t)LITENPU_IO_DIR_OUTPUT ||
            out_infos[h].dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
            out_infos[h].ndim != MD_NDIM ||
            out_infos[h].shape[0] != MD_DIM_BATCH ||
            out_infos[h].shape[1] != MD_DIM_CHANNELS ||
            out_infos[h].shape[2] != MD_DIM_H ||
            out_infos[h].shape[3] != MD_DIM_W ||
            out_infos[h].layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
            out_infos[h].byte_size != MD_IO_BYTES ||
            out_infos[h].row_stride_bytes != MD_ROW_STRIDE_BYTES ||
            out_infos[h].prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
            out_infos[h].scale <= 0.0f ||
            strcmp(out_infos[h].name, exp_name) != 0) {
            fprintf(stderr, "FAIL: output[%u] v6 IO metadata mismatch\n", (unsigned)h);
            goto done;
        }
    }

    for (c = MD_ZERO; c < MD_SESSION_COUNT; ++c) {
        litenpu_session_cfg_init_default(&scfg);
        scfg.enable_shape_cache = (c == MD_ZERO);
        rc = litenpu_session_create(model, &scfg, &sess[c]);
        if (rc != LITENPU_OK || !sess[c]) {
            fprintf(stderr, "FAIL: session_create(cache=%u) rc=%d (%s)\n",
                    (unsigned)(c == MD_ZERO), rc, litenpu_strerror(rc));
            goto done;
        }
    }

    md_init_dense_view(&in_view, in_buf[0], &in_info);
    for (r = MD_ZERO; r < MD_FRAME_COUNT; ++r) {
        for (i = MD_ZERO; i < MD_NUM_INPUTS; ++i) {
            md_init_dense_view(&inv[r][i], in_buf[r], &in_info);
        }
    }

    out_storage = (uint8_t *)malloc((size_t)MD_FRAME_OUT_BYTES);
    batch_storage = (uint8_t *)malloc((size_t)MD_BATCH_OUT_BYTES);
    if (!out_storage || !batch_storage) {
        fprintf(stderr, "FAIL: allocate output buffers\n");
        goto done;
    }

    /* Count validation negatives remain deterministic. */
    if (litenpu_session_run(sess[0], &in_view, MD_ZERO, outvs, MD_NUM_OUTPUTS, NULL) !=
            LITENPU_ERR_INVALID_ARG ||
        litenpu_session_run(sess[0], &in_view, MD_NUM_INPUTS, outvs,
                            MD_NUM_OUTPUTS - MD_ONE, NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: session_run count mismatch validation\n");
        goto done;
    }

    /* Repeated real mock execution with shape cache on and off. */
    for (pass = MD_ZERO; pass < MD_REPEAT_PASSES; ++pass) {
        for (c = MD_ZERO; c < MD_SESSION_COUNT; ++c) {
            for (r = MD_ZERO; r < MD_SYNC_REPEATS; ++r) {
                char label[64];
                md_prepare_outputs(out_storage, outvs, out_infos);
                rc = litenpu_session_run(sess[c], &in_view, MD_NUM_INPUTS,
                                         outvs, MD_NUM_OUTPUTS, &stats);
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "FAIL: session_run c=%u pass=%u r=%u rc=%d (%s)\n",
                            (unsigned)c, (unsigned)pass, (unsigned)r, rc,
                            litenpu_session_last_error(sess[c]));
                    goto done;
                }
                if (stats.total_layers < MD_MIN_LAYERS) {
                    fprintf(stderr, "FAIL: session_run stats c=%u pass=%u r=%u\n",
                            (unsigned)c, (unsigned)pass, (unsigned)r);
                    goto done;
                }
                snprintf(label, sizeof(label), "sync c=%u pass=%u r=%u",
                         (unsigned)c, (unsigned)pass, (unsigned)r);
                if (md_verify_outputs(out_storage, exp_buf[0], label) != MD_OK) {
                    goto done;
                }
            }
        }
    }

    /* Async completion: direct wait (cache on) and poll-to-DONE then wait (cache off). */
    for (c = MD_ZERO; c < MD_SESSION_COUNT; ++c) {
        const char *label = (c == MD_ASYNC_MODE_WAIT) ? "async_wait" : "async_poll";
        md_prepare_outputs(out_storage, outvs, out_infos);
        memset(&ah, (int)MD_HANDLE_SENTINEL, sizeof(ah));
        rc = litenpu_session_run_async(sess[c], &in_view, MD_NUM_INPUTS,
                                       outvs, MD_NUM_OUTPUTS, &ah);
        if (rc != LITENPU_OK || ah.handle_id == 0ULL) {
            fprintf(stderr, "FAIL: %s submit rc=%d handle=%llu\n",
                    label, rc, (unsigned long long)ah.handle_id);
            goto done;
        }
        for (i = MD_ZERO; i < MD_RESERVED_WORDS; ++i) {
            if (ah.reserved[i] != 0ULL) {
                fprintf(stderr, "FAIL: %s reserved[%u] not zeroed\n",
                        label, (unsigned)i);
                goto done;
            }
        }
        if (c == MD_ASYNC_MODE_POLL) {
            uint32_t spins = MD_ZERO;
            int prc = LITENPU_POLL_PENDING;
            while (spins < MD_POLL_SPIN_LIMIT) {
                prc = litenpu_session_poll(sess[c], ah);
                if (prc != LITENPU_POLL_PENDING) {
                    break;
                }
                ++spins;
            }
            if (prc != LITENPU_POLL_DONE) {
                fprintf(stderr, "FAIL: %s poll rc=%d spins=%u\n",
                        label, prc, (unsigned)spins);
                goto done;
            }
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_wait(sess[c], ah, MD_WAIT_TIMEOUT_MS, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: %s wait rc=%d (%s)\n",
                    label, rc, litenpu_session_last_error(sess[c]));
            goto done;
        }
        if (stats.total_layers < MD_MIN_LAYERS) {
            fprintf(stderr, "FAIL: %s wait stats incomplete\n", label);
            goto done;
        }
        if (md_verify_outputs(out_storage, exp_buf[0], label) != MD_OK) {
            goto done;
        }
    }

    /* Batch execution with four distinct frames and per-frame expected bytes. */
    for (r = MD_ZERO; r < MD_FRAME_COUNT; ++r) {
        md_prepare_outputs(batch_storage + (size_t)r * (size_t)MD_FRAME_OUT_BYTES,
                           boutvs[r], out_infos);
        items[r].inputs  = inv[r];
        items[r].num_in  = MD_NUM_INPUTS;
        items[r].outputs = boutvs[r];
        items[r].num_out = MD_NUM_OUTPUTS;
    }
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run_batch(sess[0], items, MD_FRAME_COUNT,
                                   MD_BATCH_FLAGS, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: session_run_batch rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess[0]));
        goto done;
    }
    for (r = MD_ZERO; r < MD_FRAME_COUNT; ++r) {
        char label[64];
        snprintf(label, sizeof(label), "batch frame=%u", (unsigned)r);
        if (md_verify_outputs(batch_storage + (size_t)r * (size_t)MD_FRAME_OUT_BYTES,
                              exp_buf[r], label) != MD_OK) {
            goto done;
        }
    }
    if (litenpu_session_run_batch(sess[0], items, MD_ZERO, MD_BATCH_FLAGS, NULL) !=
        LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: session_run_batch count validation\n");
        goto done;
    }

    /* Delegate 1-in / 9-out metadata, real execution and count validation. */
    if (litenpu_delegate_init(MD_MOCK_URI, pkg, pkg_sz, &mcfg, &dlg) != LITENPU_OK || !dlg) {
        fprintf(stderr, "FAIL: delegate_init\n");
        goto done;
    }
    if (litenpu_delegate_num_inputs(dlg) != MD_NUM_INPUTS ||
        litenpu_delegate_num_outputs(dlg) != MD_NUM_OUTPUTS) {
        fprintf(stderr, "FAIL: delegate counts %u/%u\n",
                (unsigned)litenpu_delegate_num_inputs(dlg),
                (unsigned)litenpu_delegate_num_outputs(dlg));
        goto done;
    }
    md_prepare_outputs(out_storage, outvs, out_infos);
    rc = litenpu_delegate_execute(dlg, &in_view, MD_NUM_INPUTS,
                                  outvs, MD_NUM_OUTPUTS, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: delegate_execute rc=%d (%s)\n",
                rc, litenpu_delegate_last_error(dlg));
        goto done;
    }
    if (md_verify_outputs(out_storage, exp_buf[0], "delegate") != MD_OK) {
        goto done;
    }
    if (litenpu_delegate_execute(dlg, &in_view, MD_NUM_INPUTS, outvs,
                                 MD_NUM_OUTPUTS - MD_ONE, NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: delegate_execute count validation\n");
        goto done;
    }

    /* v5 ABI clean reject through the unified loader. */
    bad = (uint8_t *)malloc(pkg_sz);
    if (!bad) {
        fprintf(stderr, "FAIL: allocate bad package\n");
        goto done;
    }
    memcpy(bad, pkg, pkg_sz);
    md_put_u32_le(bad + MD_ABI_VERSION_OFFSET, MD_BAD_ABI_VERSION);
    if (litenpu_model_load_buffer(dev, bad, pkg_sz, &mcfg, &bad_model) != LITENPU_ERR_BAD_ABI ||
        bad_model != NULL) {
        fprintf(stderr, "FAIL: v5 ABI was not clean-rejected with BAD_ABI\n");
        goto done;
    }

    status = MD_OK;
    printf("PASS MODEL_D_9OUT_V6_API\n");

done:
    if (dlg) litenpu_delegate_destroy(dlg);
    for (c = MD_ZERO; c < MD_SESSION_COUNT; ++c) {
        if (sess[c]) litenpu_session_destroy(sess[c]);
    }
    if (bad_model) litenpu_model_destroy(bad_model);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(batch_storage);
    free(out_storage);
    for (i = MD_ZERO; i < MD_FRAME_COUNT; ++i) {
        free(in_buf[i]);
        free(exp_buf[i]);
    }
    free(bad);
    free(pkg);
    return status;
}
"""


_MODEL_A_NONALIGNED_HARNESS_C = r"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

#define MA_OK                   0
#define MA_FAIL                 1
#define MA_USAGE_RC             2
#define MA_ZERO                 0u
#define MA_ONE                  1u
#define MA_ARGC                 10
#define MA_ARGV_PKG             1u
#define MA_ARGV_IN_BASE         2u
#define MA_ARGV_EXP_BASE        6u
#define MA_FRAME_COUNT          4u
#define MA_NUM_INPUTS           1u
#define MA_NUM_OUTPUTS          2u
#define MA_MIN_LAYERS           1u
#define MA_SESSION_COUNT        2u
#define MA_REPEAT_PASSES        2u
#define MA_SYNC_REPEATS         2u
#define MA_BATCH_FLAGS          0u
#define MA_WAIT_TIMEOUT_MS      5000u
#define MA_POLL_SPIN_LIMIT      1000000u
#define MA_RESERVED_WORDS       3u
#define MA_HANDLE_SENTINEL      0xAAu
#define MA_NAME_CAP             16u
#define MA_MOCK_URI             "mock://"
#define MA_INPUT_NAME           "x"
#define MA_INPUT_BYTES          128u
#define MA_INPUT_DIM_N          1u
#define MA_INPUT_DIM_C          8u
#define MA_INPUT_DIM_H          4u
#define MA_INPUT_DIM_W          4u
#define MA_NDIM                 4u
#define MA_INPUT_ROW_STRIDE     16u
#define MA_INPUT_ZP             (-5)
#define MA_INPUT_PREPACK_PAD    0xFBu
#define MA_OUT0_NAME            "h0_out_q"
#define MA_OUT0_BYTES           8u
#define MA_OUT0_NDIM            2u
#define MA_OUT0_DIM0            1u
#define MA_OUT0_DIM1            8u
#define MA_OUT0_ROW_STRIDE      8u
#define MA_OUT0_ZP              3
#define MA_OUT1_NAME            "h1c_oq"
#define MA_OUT1_BYTES           64u
#define MA_OUT1_NDIM            4u
#define MA_OUT1_DIM_N           1u
#define MA_OUT1_DIM_C           4u
#define MA_OUT1_DIM_H           4u
#define MA_OUT1_DIM_W           4u
#define MA_OUT1_ROW_STRIDE      4u
#define MA_OUT1_ZP              12
#define MA_TOTAL_OUT_BYTES      (MA_OUT0_BYTES + MA_OUT1_BYTES)
#define MA_OUT_GUARD_BYTES      64u
#define MA_OUT_GUARD_SENTINEL   0xA5u
#define MA_OUT0_SLOT_OFFSET     0u
#define MA_OUT0_DATA_OFFSET     (MA_OUT0_SLOT_OFFSET + MA_OUT_GUARD_BYTES)
#define MA_OUT0_SLOT_BYTES      (MA_OUT0_DATA_OFFSET + MA_OUT0_BYTES + MA_OUT_GUARD_BYTES)
#define MA_OUT1_SLOT_OFFSET     MA_OUT0_SLOT_BYTES
#define MA_OUT1_DATA_OFFSET     (MA_OUT1_SLOT_OFFSET + MA_OUT_GUARD_BYTES)
#define MA_OUT1_SLOT_BYTES      (MA_OUT1_DATA_OFFSET + MA_OUT1_BYTES + MA_OUT_GUARD_BYTES)
#define MA_OUT_FRAME_BYTES      (MA_OUT0_SLOT_BYTES + MA_OUT1_SLOT_BYTES)
#define MA_BATCH_OUT_BYTES      (MA_FRAME_COUNT * MA_OUT_FRAME_BYTES)

static uint8_t *ma_read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = (size_t)MA_ZERO;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + (size_t)MA_ONE);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, (size_t)MA_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void ma_init_dense_view(litenpu_tensor_view_t *v, void *data, const litenpu_io_info_t *info)
{
    litenpu_tensor_view_init(v);
    v->data     = data;
    v->dtype    = info->dtype;
    v->ndim     = (uint32_t)MA_ONE;
    v->shape[0] = (int64_t)info->byte_size;
}

static void ma_prepare_outputs(
    uint8_t                 *storage,
    litenpu_tensor_view_t   *views,
    const litenpu_io_info_t *infos)
{
    memset(storage, MA_OUT_GUARD_SENTINEL, (size_t)MA_OUT_FRAME_BYTES);
    memset(storage + MA_OUT0_DATA_OFFSET, 0, (size_t)MA_OUT0_BYTES);
    memset(storage + MA_OUT1_DATA_OFFSET, 0, (size_t)MA_OUT1_BYTES);
    ma_init_dense_view(&views[0], storage + MA_OUT0_DATA_OFFSET, &infos[0]);
    ma_init_dense_view(&views[1], storage + MA_OUT1_DATA_OFFSET, &infos[1]);
}

static int ma_region_ok(const uint8_t *p, uint32_t bytes, uint8_t sentinel)
{
    uint32_t i;
    for (i = MA_ZERO; i < bytes; ++i) {
        if (p[i] != sentinel) {
            return MA_FAIL;
        }
    }
    return MA_OK;
}

static int ma_verify_outputs(
    const uint8_t *storage,
    const uint8_t *expected,
    const char    *label)
{
    uint32_t b;
    if (ma_region_ok(storage + MA_OUT0_SLOT_OFFSET,
                     MA_OUT_GUARD_BYTES, MA_OUT_GUARD_SENTINEL) != MA_OK ||
        ma_region_ok(storage + MA_OUT0_DATA_OFFSET + MA_OUT0_BYTES,
                     MA_OUT_GUARD_BYTES, MA_OUT_GUARD_SENTINEL) != MA_OK ||
        ma_region_ok(storage + MA_OUT1_SLOT_OFFSET,
                     MA_OUT_GUARD_BYTES, MA_OUT_GUARD_SENTINEL) != MA_OK ||
        ma_region_ok(storage + MA_OUT1_DATA_OFFSET + MA_OUT1_BYTES,
                     MA_OUT_GUARD_BYTES, MA_OUT_GUARD_SENTINEL) != MA_OK) {
        fprintf(stderr, "FAIL %s guard corrupt\n", label);
        return MA_FAIL;
    }
    for (b = MA_ZERO; b < MA_OUT0_BYTES; ++b) {
        uint8_t got = storage[MA_OUT0_DATA_OFFSET + b];
        uint8_t exp = expected[b];
        if (got != exp) {
            fprintf(stderr, "FAIL %s out=0 byte=%u got=%u exp=%u\n",
                    label, (unsigned)b, (unsigned)got, (unsigned)exp);
            return MA_FAIL;
        }
    }
    for (b = MA_ZERO; b < MA_OUT1_BYTES; ++b) {
        uint8_t got = storage[MA_OUT1_DATA_OFFSET + b];
        uint8_t exp = expected[MA_OUT0_BYTES + b];
        if (got != exp) {
            fprintf(stderr, "FAIL %s out=1 byte=%u got=%u exp=%u\n",
                    label, (unsigned)b, (unsigned)got, (unsigned)exp);
            return MA_FAIL;
        }
    }
    return MA_OK;
}

int main(int argc, char **argv)
{
    size_t pkg_sz = (size_t)MA_ZERO;
    size_t in_sz[MA_FRAME_COUNT];
    size_t exp_sz[MA_FRAME_COUNT];
    uint8_t *pkg = NULL;
    uint8_t *in_buf[MA_FRAME_COUNT];
    uint8_t *exp_buf[MA_FRAME_COUNT];
    uint8_t *out_storage = NULL;
    uint8_t *batch_storage = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_infos[MA_NUM_OUTPUTS];
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess[MA_SESSION_COUNT];
    litenpu_delegate_t *dlg = NULL;
    litenpu_tensor_view_t in_view;
    litenpu_tensor_view_t inv[MA_FRAME_COUNT][MA_NUM_INPUTS];
    litenpu_tensor_view_t outvs[MA_NUM_OUTPUTS];
    litenpu_tensor_view_t boutvs[MA_FRAME_COUNT][MA_NUM_OUTPUTS];
    litenpu_batch_item_t items[MA_FRAME_COUNT];
    litenpu_run_stats_t stats;
    litenpu_async_handle_t ah;
    uint32_t i;
    uint32_t c;
    uint32_t r;
    uint32_t pass;
    int rc;
    int status = MA_FAIL;

    if (argc != MA_ARGC) return MA_USAGE_RC;
    memset(in_buf, 0, sizeof(in_buf));
    memset(exp_buf, 0, sizeof(exp_buf));
    memset(in_sz, 0, sizeof(in_sz));
    memset(exp_sz, 0, sizeof(exp_sz));
    memset(sess, 0, sizeof(sess));
    memset(&stats, 0, sizeof(stats));

    pkg = ma_read_bin(argv[MA_ARGV_PKG], &pkg_sz);
    if (!pkg || pkg_sz == (size_t)MA_ZERO) {
        fprintf(stderr, "FAIL: read package\n");
        goto done;
    }
    for (i = MA_ZERO; i < MA_FRAME_COUNT; ++i) {
        in_buf[i] = ma_read_bin(argv[MA_ARGV_IN_BASE + i], &in_sz[i]);
        exp_buf[i] = ma_read_bin(argv[MA_ARGV_EXP_BASE + i], &exp_sz[i]);
        if (!in_buf[i] || !exp_buf[i] ||
            in_sz[i] != (size_t)MA_INPUT_BYTES ||
            exp_sz[i] != (size_t)MA_TOTAL_OUT_BYTES) {
            fprintf(stderr, "FAIL: read frame %u fixtures\n", (unsigned)i);
            goto done;
        }
    }

    if (litenpu_open(MA_MOCK_URI, NULL, &dev) != LITENPU_OK || !dev) {
        fprintf(stderr, "FAIL: litenpu_open(mock://)\n");
        goto done;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    if (litenpu_model_load_buffer(dev, pkg, pkg_sz, &mcfg, &model) != LITENPU_OK || !model) {
        fprintf(stderr, "FAIL: litenpu_model_load_buffer\n");
        goto done;
    }
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_inputs != MA_NUM_INPUTS || minfo.num_outputs != MA_NUM_OUTPUTS ||
        minfo.num_layers < MA_MIN_LAYERS || minfo.total_arena_bytes == 0ULL ||
        minfo.required_features == 0u ||
        (minfo.required_features & ~(uint32_t)LITENPU_FEAT_FULL) != 0u) {
        fprintf(stderr, "FAIL: model info 1-in/2-out mismatch\n");
        goto done;
    }
    if (litenpu_model_get_input_info(model, MA_ZERO, &in_info) != LITENPU_OK ||
        in_info.direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
        in_info.dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        in_info.ndim != MA_NDIM ||
        in_info.shape[0] != MA_INPUT_DIM_N || in_info.shape[1] != MA_INPUT_DIM_C ||
        in_info.shape[2] != MA_INPUT_DIM_H || in_info.shape[3] != MA_INPUT_DIM_W ||
        in_info.layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
        in_info.byte_size != MA_INPUT_BYTES ||
        in_info.row_stride_bytes != MA_INPUT_ROW_STRIDE ||
        in_info.prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
        in_info.prepack_pad_value != (uint8_t)MA_INPUT_PREPACK_PAD ||
        in_info.zp != MA_INPUT_ZP || in_info.scale <= 0.0f ||
        strcmp(in_info.name, MA_INPUT_NAME) != 0) {
        fprintf(stderr, "FAIL: input v6 IO metadata mismatch\n");
        goto done;
    }
    if (litenpu_model_get_output_info(model, MA_ZERO, &out_infos[0]) != LITENPU_OK ||
        out_infos[0].direction != (uint8_t)LITENPU_IO_DIR_OUTPUT ||
        out_infos[0].dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
        out_infos[0].ndim != MA_OUT0_NDIM ||
        out_infos[0].shape[0] != MA_OUT0_DIM0 ||
        out_infos[0].shape[1] != MA_OUT0_DIM1 ||
        out_infos[0].layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        out_infos[0].byte_size != MA_OUT0_BYTES ||
        out_infos[0].row_stride_bytes != MA_OUT0_ROW_STRIDE ||
        out_infos[0].prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
        out_infos[0].zp != MA_OUT0_ZP || out_infos[0].scale <= 0.0f ||
        strcmp(out_infos[0].name, MA_OUT0_NAME) != 0) {
        fprintf(stderr, "FAIL: output[0] v6 IO metadata mismatch\n");
        goto done;
    }
    if (litenpu_model_get_output_info(model, (uint32_t)MA_ONE, &out_infos[1]) != LITENPU_OK ||
        out_infos[1].direction != (uint8_t)LITENPU_IO_DIR_OUTPUT ||
        out_infos[1].dtype != (uint8_t)LITENPU_DTYPE_UINT8 ||
        out_infos[1].ndim != MA_OUT1_NDIM ||
        out_infos[1].shape[0] != MA_OUT1_DIM_N ||
        out_infos[1].shape[1] != MA_OUT1_DIM_C ||
        out_infos[1].shape[2] != MA_OUT1_DIM_H ||
        out_infos[1].shape[3] != MA_OUT1_DIM_W ||
        out_infos[1].layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
        out_infos[1].byte_size != MA_OUT1_BYTES ||
        out_infos[1].row_stride_bytes != MA_OUT1_ROW_STRIDE ||
        out_infos[1].prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
        out_infos[1].zp != MA_OUT1_ZP || out_infos[1].scale <= 0.0f ||
        strcmp(out_infos[1].name, MA_OUT1_NAME) != 0) {
        fprintf(stderr, "FAIL: output[1] non-tile-aligned v6 IO metadata mismatch\n");
        goto done;
    }

    for (c = MA_ZERO; c < MA_SESSION_COUNT; ++c) {
        litenpu_session_cfg_init_default(&scfg);
        scfg.enable_shape_cache = (c == MA_ZERO);
        rc = litenpu_session_create(model, &scfg, &sess[c]);
        if (rc != LITENPU_OK || !sess[c]) {
            fprintf(stderr, "FAIL: session_create(cache=%u) rc=%d (%s)\n",
                    (unsigned)(c == MA_ZERO), rc, litenpu_strerror(rc));
            goto done;
        }
    }

    ma_init_dense_view(&in_view, in_buf[0], &in_info);
    for (r = MA_ZERO; r < MA_FRAME_COUNT; ++r) {
        for (i = MA_ZERO; i < MA_NUM_INPUTS; ++i) {
            ma_init_dense_view(&inv[r][i], in_buf[r], &in_info);
        }
    }

    out_storage = (uint8_t *)malloc((size_t)MA_OUT_FRAME_BYTES);
    batch_storage = (uint8_t *)malloc((size_t)MA_BATCH_OUT_BYTES);
    if (!out_storage || !batch_storage) {
        fprintf(stderr, "FAIL: allocate output buffers\n");
        goto done;
    }

    if (litenpu_session_run(sess[0], &in_view, MA_ZERO, outvs, MA_NUM_OUTPUTS, NULL) !=
            LITENPU_ERR_INVALID_ARG ||
        litenpu_session_run(sess[0], &in_view, MA_NUM_INPUTS, outvs,
                            MA_NUM_OUTPUTS - MA_ONE, NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: session_run count mismatch validation\n");
        goto done;
    }

    for (pass = MA_ZERO; pass < MA_REPEAT_PASSES; ++pass) {
        for (c = MA_ZERO; c < MA_SESSION_COUNT; ++c) {
            for (r = MA_ZERO; r < MA_SYNC_REPEATS; ++r) {
                char label[64];
                ma_prepare_outputs(out_storage, outvs, out_infos);
                rc = litenpu_session_run(sess[c], &in_view, MA_NUM_INPUTS,
                                         outvs, MA_NUM_OUTPUTS, &stats);
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "FAIL: session_run c=%u pass=%u r=%u rc=%d (%s)\n",
                            (unsigned)c, (unsigned)pass, (unsigned)r, rc,
                            litenpu_session_last_error(sess[c]));
                    goto done;
                }
                snprintf(label, sizeof(label), "sync c=%u pass=%u r=%u",
                         (unsigned)c, (unsigned)pass, (unsigned)r);
                if (ma_verify_outputs(out_storage, exp_buf[0], label) != MA_OK) {
                    goto done;
                }
            }
        }
    }

    for (c = MA_ZERO; c < MA_SESSION_COUNT; ++c) {
        const char *label = (c == MA_ZERO) ? "async_wait" : "async_poll";
        ma_prepare_outputs(out_storage, outvs, out_infos);
        memset(&ah, (int)MA_HANDLE_SENTINEL, sizeof(ah));
        rc = litenpu_session_run_async(sess[c], &in_view, MA_NUM_INPUTS,
                                       outvs, MA_NUM_OUTPUTS, &ah);
        if (rc != LITENPU_OK || ah.handle_id == 0ULL) {
            fprintf(stderr, "FAIL: %s submit rc=%d handle=%llu\n",
                    label, rc, (unsigned long long)ah.handle_id);
            goto done;
        }
        for (i = MA_ZERO; i < MA_RESERVED_WORDS; ++i) {
            if (ah.reserved[i] != 0ULL) {
                fprintf(stderr, "FAIL: %s reserved[%u] not zeroed\n",
                        label, (unsigned)i);
                goto done;
            }
        }
        if (c == (uint32_t)MA_ONE) {
            uint32_t spins = MA_ZERO;
            int prc = LITENPU_POLL_PENDING;
            while (spins < MA_POLL_SPIN_LIMIT) {
                prc = litenpu_session_poll(sess[c], ah);
                if (prc != LITENPU_POLL_PENDING) {
                    break;
                }
                ++spins;
            }
            if (prc != LITENPU_POLL_DONE) {
                fprintf(stderr, "FAIL: %s poll rc=%d spins=%u\n",
                        label, prc, (unsigned)spins);
                goto done;
            }
        }
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_wait(sess[c], ah, MA_WAIT_TIMEOUT_MS, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "FAIL: %s wait rc=%d (%s)\n",
                    label, rc, litenpu_session_last_error(sess[c]));
            goto done;
        }
        if (ma_verify_outputs(out_storage, exp_buf[0], label) != MA_OK) {
            goto done;
        }
    }

    for (r = MA_ZERO; r < MA_FRAME_COUNT; ++r) {
        ma_prepare_outputs(batch_storage + (size_t)r * (size_t)MA_OUT_FRAME_BYTES,
                           boutvs[r], out_infos);
        items[r].inputs  = inv[r];
        items[r].num_in  = MA_NUM_INPUTS;
        items[r].outputs = boutvs[r];
        items[r].num_out = MA_NUM_OUTPUTS;
    }
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_session_run_batch(sess[0], items, MA_FRAME_COUNT,
                                   MA_BATCH_FLAGS, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: session_run_batch rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess[0]));
        goto done;
    }
    for (r = MA_ZERO; r < MA_FRAME_COUNT; ++r) {
        char label[64];
        snprintf(label, sizeof(label), "batch frame=%u", (unsigned)r);
        if (ma_verify_outputs(batch_storage + (size_t)r * (size_t)MA_OUT_FRAME_BYTES,
                              exp_buf[r], label) != MA_OK) {
            goto done;
        }
    }
    if (litenpu_session_run_batch(sess[0], items, MA_ZERO, MA_BATCH_FLAGS, NULL) !=
        LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: session_run_batch count validation\n");
        goto done;
    }

    if (litenpu_delegate_init(MA_MOCK_URI, pkg, pkg_sz, &mcfg, &dlg) != LITENPU_OK || !dlg) {
        fprintf(stderr, "FAIL: delegate_init\n");
        goto done;
    }
    if (litenpu_delegate_num_inputs(dlg) != MA_NUM_INPUTS ||
        litenpu_delegate_num_outputs(dlg) != MA_NUM_OUTPUTS) {
        fprintf(stderr, "FAIL: delegate counts %u/%u\n",
                (unsigned)litenpu_delegate_num_inputs(dlg),
                (unsigned)litenpu_delegate_num_outputs(dlg));
        goto done;
    }
    ma_prepare_outputs(out_storage, outvs, out_infos);
    rc = litenpu_delegate_execute(dlg, &in_view, MA_NUM_INPUTS,
                                  outvs, MA_NUM_OUTPUTS, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: delegate_execute rc=%d (%s)\n",
                rc, litenpu_delegate_last_error(dlg));
        goto done;
    }
    if (ma_verify_outputs(out_storage, exp_buf[0], "delegate") != MA_OK) {
        goto done;
    }
    if (litenpu_delegate_execute(dlg, &in_view, MA_NUM_INPUTS, outvs,
                                 MA_NUM_OUTPUTS - MA_ONE, NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: delegate_execute count validation\n");
        goto done;
    }

    status = MA_OK;
    printf("PASS MODEL_A_NONALIGNED_OUTPUT_V6_EXEC\n");

done:
    if (dlg) litenpu_delegate_destroy(dlg);
    for (c = MA_ZERO; c < MA_SESSION_COUNT; ++c) {
        if (sess[c]) litenpu_session_destroy(sess[c]);
    }
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(batch_storage);
    free(out_storage);
    for (i = MA_ZERO; i < MA_FRAME_COUNT; ++i) {
        free(in_buf[i]);
        free(exp_buf[i]);
    }
    free(pkg);
    return status;
}
"""


_EDGE_CASES_C = r"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

#define EDGE_OK                 0
#define EDGE_FAIL               1
#define EDGE_USAGE_RC           2
#define EDGE_ZERO               0u
#define EDGE_ONE                1u
#define EDGE_ARGC               15
#define EDGE_ARGV_PKG           1u
#define EDGE_ARGV_INPUT         2u
#define EDGE_ARGV_EXPECTED      3u
#define EDGE_ARGV_BAD_PKG_BASE  4u
#define EDGE_NEG_PKG_COUNT      11u
#define EDGE_NEG_IDX_ABI5       8u
#define EDGE_NEG_IDX_ABI4       9u
#define EDGE_NUM_INPUTS         1u
#define EDGE_NUM_OUTPUTS        9u
#define EDGE_MIN_LAYERS         1u
#define EDGE_INPUT_BYTES        256u
#define EDGE_IO_BYTES           256u
#define EDGE_TOTAL_OUT_BYTES    (EDGE_NUM_OUTPUTS * EDGE_IO_BYTES)
#define EDGE_ALIGN64_BYTES      64u
#define EDGE_ALIGN16_BYTES      16u
#define EDGE_ALLOC_PAD_BYTES    (EDGE_ALIGN64_BYTES * 2u)
#define EDGE_OUT_SENTINEL       0xA5u
#define EDGE_MOCK_URI           "mock://"
#define EDGE_INVALID_OUT_COUNT  2u
#define EDGE_DIM_BATCH          1u
#define EDGE_DIM_CHANNELS       16u
#define EDGE_DIM_H              4u
#define EDGE_DIM_W              4u
#define EDGE_NDIM               4u
#define EDGE_ROW_STRIDE_BYTES   16u

static uint8_t *edge_read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = (size_t)EDGE_ZERO;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + (size_t)EDGE_ONE);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, (size_t)EDGE_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void *edge_alloc_aligned64(size_t nbytes, void **raw_out)
{
    uint8_t *raw = (uint8_t *)malloc(nbytes + (size_t)EDGE_ALLOC_PAD_BYTES);
    uintptr_t p;
    if (!raw) {
        *raw_out = NULL;
        return NULL;
    }
    *raw_out = raw;
    p = ((uintptr_t)raw + (uintptr_t)(EDGE_ALIGN64_BYTES - EDGE_ONE)) &
        ~(uintptr_t)(EDGE_ALIGN64_BYTES - EDGE_ONE);
    return (void *)p;
}

static void edge_init_dense_view(
    litenpu_tensor_view_t   *v,
    void                   *data,
    const litenpu_io_info_t *info)
{
    litenpu_tensor_view_init(v);
    v->data     = data;
    v->dtype    = info->dtype;
    v->ndim     = (uint32_t)EDGE_ONE;
    v->shape[0] = (int64_t)info->byte_size;
}

static int edge_verify_outputs(
    const litenpu_tensor_view_t *views,
    const uint8_t               *expected,
    const char                  *label)
{
    uint32_t h;
    uint32_t b;
    for (h = EDGE_ZERO; h < EDGE_NUM_OUTPUTS; ++h) {
        const uint8_t *got = (const uint8_t *)views[h].data;
        if (!got) {
            fprintf(stderr, "FAIL %s out=%u NULL data\n", label, (unsigned)h);
            return EDGE_FAIL;
        }
        for (b = EDGE_ZERO; b < EDGE_IO_BYTES; ++b) {
            uint8_t exp = expected[(size_t)h * (size_t)EDGE_IO_BYTES + (size_t)b];
            if (got[b] != exp) {
                fprintf(stderr, "FAIL %s out=%u byte=%u got=%u exp=%u\n",
                        label, (unsigned)h, (unsigned)b,
                        (unsigned)got[b], (unsigned)exp);
                return EDGE_FAIL;
            }
        }
    }
    return EDGE_OK;
}

int main(int argc, char **argv)
{
    static const int expected_rc[EDGE_NEG_PKG_COUNT] = {
        LITENPU_ERR_BAD_PACKAGE,  /* bad LCP2 magic */
        LITENPU_ERR_BAD_PACKAGE,  /* bad IO direction */
        LITENPU_ERR_BOUNDS,       /* IO arena OOB */
        LITENPU_ERR_BAD_PACKAGE,  /* plan num_io mismatch */
        LITENPU_ERR_BAD_PACKAGE,  /* plan num_outputs mismatch */
        LITENPU_ERR_BAD_PACKAGE,  /* invalid template opcode */
        LITENPU_ERR_BAD_PACKAGE,  /* invalid reloc width */
        LITENPU_ERR_BAD_PLAN,     /* unknown step kind */
        LITENPU_ERR_BAD_ABI,      /* ABI v5 */
        LITENPU_ERR_BAD_ABI,      /* ABI v4 */
        LITENPU_ERR_BAD_MAGIC,    /* bad package magic */
    };
    size_t d_pkg_sz = (size_t)EDGE_ZERO;
    size_t input_sz = (size_t)EDGE_ZERO;
    size_t expected_sz = (size_t)EDGE_ZERO;
    uint8_t *d_pkg = NULL;
    uint8_t *input_blob = NULL;
    uint8_t *expected_blob = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *d_model = NULL;
    litenpu_model_t *bad_model = NULL;
    litenpu_session_t *d_sess = NULL;
    void *raw_in_a = NULL;
    void *raw_in_b = NULL;
    void *raw_out_a = NULL;
    void *raw_out_b = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_infos[EDGE_NUM_OUTPUTS];
    uint32_t h;
    uint32_t idx;
    int status = EDGE_FAIL;

    if (argc != EDGE_ARGC) return EDGE_USAGE_RC;
    d_pkg = edge_read_bin(argv[EDGE_ARGV_PKG], &d_pkg_sz);
    input_blob = edge_read_bin(argv[EDGE_ARGV_INPUT], &input_sz);
    expected_blob = edge_read_bin(argv[EDGE_ARGV_EXPECTED], &expected_sz);
    if (!d_pkg || !input_blob || !expected_blob ||
        input_sz != (size_t)EDGE_INPUT_BYTES ||
        expected_sz != (size_t)EDGE_TOTAL_OUT_BYTES) {
        fprintf(stderr, "FAIL: read model_d fixtures\n");
        goto done;
    }

    /* M3: static liblitenpu.a without --whole-archive must resolve mock:// automatically. */
    if (litenpu_open(EDGE_MOCK_URI, NULL, &dev) != LITENPU_OK || !dev) {
        fprintf(stderr, "FAIL [M3]: litenpu_open(mock://) failed on static liblitenpu.a\n");
        goto done;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    if (litenpu_model_load_buffer(dev, d_pkg, d_pkg_sz, &mcfg, &d_model) != LITENPU_OK) {
        fprintf(stderr, "FAIL: load model_d\n");
        goto done;
    }
    if (litenpu_model_get_info(d_model, &minfo) != LITENPU_OK ||
        minfo.num_inputs != EDGE_NUM_INPUTS ||
        minfo.num_outputs != EDGE_NUM_OUTPUTS ||
        minfo.num_layers < EDGE_MIN_LAYERS) {
        fprintf(stderr, "FAIL: model_d info\n");
        goto done;
    }
    if (litenpu_model_get_input_info(d_model, EDGE_ZERO, &in_info) != LITENPU_OK ||
        in_info.byte_size != EDGE_INPUT_BYTES || in_info.ndim != EDGE_NDIM ||
        in_info.direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
        in_info.shape[0] != EDGE_DIM_BATCH ||
        in_info.shape[1] != EDGE_DIM_CHANNELS ||
        in_info.shape[2] != EDGE_DIM_H ||
        in_info.shape[3] != EDGE_DIM_W ||
        in_info.row_stride_bytes != EDGE_ROW_STRIDE_BYTES) {
        fprintf(stderr, "FAIL: model_d input info\n");
        goto done;
    }
    for (h = EDGE_ZERO; h < EDGE_NUM_OUTPUTS; ++h) {
        if (litenpu_model_get_output_info(d_model, h, &out_infos[h]) != LITENPU_OK ||
            out_infos[h].byte_size != EDGE_IO_BYTES ||
            out_infos[h].row_stride_bytes != EDGE_ROW_STRIDE_BYTES ||
            out_infos[h].direction != (uint8_t)LITENPU_IO_DIR_OUTPUT) {
            fprintf(stderr, "FAIL: model_d output info[%u]\n", (unsigned)h);
            goto done;
        }
    }
    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(d_model, &scfg, &d_sess) != LITENPU_OK || !d_sess) {
        fprintf(stderr, "FAIL: session_create\n");
        goto done;
    }

    /* M2: 16B-aligned and 64B-aligned external views execute with exact output bytes. */
    {
        litenpu_tensor_view_t inv_16, inv_64, outvs_16[EDGE_NUM_OUTPUTS], outvs_64[EDGE_NUM_OUTPUTS];
        uint8_t *in_64 = (uint8_t *)edge_alloc_aligned64(
            (size_t)EDGE_INPUT_BYTES + (size_t)EDGE_ALIGN64_BYTES, &raw_in_a);
        uint8_t *in_16_base = (uint8_t *)edge_alloc_aligned64(
            (size_t)EDGE_INPUT_BYTES + (size_t)EDGE_ALIGN64_BYTES, &raw_in_b);
        uint8_t *out_64 = (uint8_t *)edge_alloc_aligned64(
            (size_t)EDGE_TOTAL_OUT_BYTES + (size_t)EDGE_ALIGN64_BYTES, &raw_out_a);
        uint8_t *out_16_base = (uint8_t *)edge_alloc_aligned64(
            (size_t)EDGE_TOTAL_OUT_BYTES + (size_t)EDGE_ALIGN64_BYTES, &raw_out_b);
        if (!in_64 || !in_16_base || !out_64 || !out_16_base) {
            fprintf(stderr, "FAIL: allocate aligned views\n");
            goto done;
        }
        memcpy(in_64, input_blob, (size_t)EDGE_INPUT_BYTES);
        memcpy(in_16_base + EDGE_ALIGN16_BYTES, input_blob, (size_t)EDGE_INPUT_BYTES);
        memset(out_64, EDGE_OUT_SENTINEL, (size_t)EDGE_TOTAL_OUT_BYTES);
        memset(out_16_base, EDGE_OUT_SENTINEL,
               (size_t)EDGE_ALIGN16_BYTES + (size_t)EDGE_TOTAL_OUT_BYTES);
        edge_init_dense_view(&inv_16, in_16_base + EDGE_ALIGN16_BYTES, &in_info);
        edge_init_dense_view(&inv_64, in_64, &in_info);
        for (h = EDGE_ZERO; h < EDGE_NUM_OUTPUTS; ++h) {
            edge_init_dense_view(&outvs_16[h],
                                 out_16_base + EDGE_ALIGN16_BYTES +
                                     (size_t)h * (size_t)EDGE_IO_BYTES,
                                 &out_infos[h]);
            edge_init_dense_view(&outvs_64[h],
                                 out_64 + (size_t)h * (size_t)EDGE_IO_BYTES,
                                 &out_infos[h]);
        }
        if (litenpu_session_run(d_sess, &inv_16, EDGE_NUM_INPUTS,
                                outvs_16, EDGE_NUM_OUTPUTS, NULL) != LITENPU_OK) {
            fprintf(stderr, "FAIL [M2]: 16B-aligned view run (%s)\n",
                    litenpu_session_last_error(d_sess));
            goto done;
        }
        if (edge_verify_outputs(outvs_16, expected_blob, "aligned16") != EDGE_OK) {
            goto done;
        }
        if (litenpu_session_run(d_sess, &inv_64, EDGE_NUM_INPUTS,
                                outvs_64, EDGE_NUM_OUTPUTS, NULL) != LITENPU_OK) {
            fprintf(stderr, "FAIL [M2]: 64B-aligned view run (%s)\n",
                    litenpu_session_last_error(d_sess));
            goto done;
        }
        if (edge_verify_outputs(outvs_64, expected_blob, "aligned64") != EDGE_OK) {
            goto done;
        }
        if (litenpu_session_run(d_sess, &inv_64, EDGE_ZERO,
                                outvs_64, EDGE_NUM_OUTPUTS, NULL) != LITENPU_ERR_INVALID_ARG ||
            litenpu_session_run(d_sess, &inv_64, EDGE_NUM_INPUTS,
                                outvs_64, EDGE_INVALID_OUT_COUNT, NULL) !=
                LITENPU_ERR_INVALID_ARG) {
            fprintf(stderr, "FAIL: session_run count validation\n");
            goto done;
        }
    }

    /* Negative v6 packages rejected deterministically by the unified driver loader. */
    for (idx = EDGE_ZERO; idx < EDGE_NEG_PKG_COUNT; ++idx) {
        size_t bad_sz = (size_t)EDGE_ZERO;
        uint8_t *bad_pkg = edge_read_bin(argv[EDGE_ARGV_BAD_PKG_BASE + idx], &bad_sz);
        int lrc;
        if (!bad_pkg) goto done;
        bad_model = NULL;
        lrc = litenpu_model_load_buffer(dev, bad_pkg, bad_sz, &mcfg, &bad_model);
        if (lrc != expected_rc[idx] || bad_model != NULL) {
            fprintf(stderr, "FAIL: negative pkg %u expected rc=%d got rc=%d\n",
                    (unsigned)idx, expected_rc[idx], lrc);
            free(bad_pkg);
            goto done;
        }
        free(bad_pkg);
        bad_sz = (size_t)EDGE_ZERO;
    }

    /* v5/v4 ABI through the delegate path too. */
    for (idx = EDGE_NEG_IDX_ABI5; idx <= EDGE_NEG_IDX_ABI4; ++idx) {
        size_t abi_sz = (size_t)EDGE_ZERO;
        uint8_t *abi_pkg = edge_read_bin(argv[EDGE_ARGV_BAD_PKG_BASE + idx], &abi_sz);
        litenpu_delegate_t *dlg = NULL;
        if (!abi_pkg) goto done;
        if (litenpu_delegate_init(EDGE_MOCK_URI, abi_pkg, abi_sz, &mcfg, &dlg) !=
                LITENPU_ERR_BAD_ABI || dlg != NULL) {
            fprintf(stderr, "FAIL: delegate_init ABI reject idx=%u\n", (unsigned)idx);
            free(abi_pkg);
            goto done;
        }
        free(abi_pkg);
    }

    status = EDGE_OK;
    printf("PASS EDGE_CASES_V6_STATIC_M2_M3_REJECTS\n");

done:
    free(raw_out_a);
    free(raw_out_b);
    free(raw_in_a);
    free(raw_in_b);
    if (d_sess) litenpu_session_destroy(d_sess);
    if (bad_model) litenpu_model_destroy(bad_model);
    if (d_model) litenpu_model_destroy(d_model);
    if (dev) litenpu_close(dev);
    free(d_pkg);
    free(input_blob);
    free(expected_blob);
    return status;
}
"""


class TestMultiOutputE2E(unittest.TestCase):
    """Comprehensive Multi-Output & Edge-Case E2E Verification Suite (no slow `migen.sim`)."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("refactor", "P5", "MIGRATE_MULTI_OUT", "e2e_work")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls.cfg_cnn = HardwareConfig(features="CNN", onchip_arena_bytes=65536)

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

    def test_01_ir_emulator_0ulp_and_aliasing_and_fusion_guard(self) -> None:
        """Coverage 1: `evaluate_graph_ir_multi == GoldenTileEmulator.run_multi` (0-ULP)."""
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
                    _assert_multi_outputs_0ulp(self, ir_q, emu_q, out_bs, f"{mname}:IR_vs_Emu")

                for b in in_bs + out_bs:
                    self.assertLessEqual(len(b.name.encode("utf-8")), 23, f"{mname} binding name > 23B: {b.name!r}")

        # Every compiled model carries v6 LCP2 IO records matching the plan IO count.
        for mname, comp in self.compiled.items():
            parsed = comp.parsed_package
            self.assertEqual(parsed.header.abi_version, 6)
            chdr = pp.unpack_constants_header(parsed.constants)
            self.assertEqual(chdr.magic, int(pp.CONSTANTS_MAGIC))
            self.assertEqual(chdr.version, 2)
            self.assertEqual(chdr.record_count, len(parsed.steps))
            regions = pp.split_constants_regions(parsed.constants)
            io_records = pp.unpack_v6_io_records(regions["io_records"])
            self.assertEqual(len(io_records), parsed.plan_header.num_io)
            self.assertEqual(io_records, tuple(comp.io_bindings))
            self.assertEqual(len(io_records), len(comp.lowered.io_bindings))

        # Model B specific checks: shared intermediate output + fusion guard + INT32 ArgMax (C=140 > 128).
        comp_b = self.compiled["model_b"]
        out_b = [b for b in comp_b.io_bindings if b.direction == IO_DIR_OUTPUT]
        self.assertEqual(len(out_b), 3)
        self.assertEqual(out_b[0].name, comp_b.graph_ir.output_binding_names[0])
        self.assertEqual(out_b[0].name, "shared_oq")
        self.assertEqual(comp_b.graph_ir.onnx_output_names[0], "head0_shared")
        self.assertEqual(DType(out_b[2].dtype), DType.INT32)
        self.assertEqual(int(out_b[2].byte_size), 1 * 4 * 4 * 4)  # 16 x int32

        # Model C specific checks: >24-char names disambiguated <=23B, distinct, shapes preserved.
        comp_c = self.compiled["model_c"]
        out_c = [b for b in comp_c.io_bindings if b.direction == IO_DIR_OUTPUT]
        self.assertEqual(len(out_c), 2)
        self.assertEqual(len({b.name for b in out_c}), 2, f"Aliased output names collided: {[b.name for b in out_c]}")
        self.assertEqual(out_c[0].arena_offset, out_c[1].arena_offset)
        self.assertEqual((out_c[0].shape0, out_c[0].shape1, out_c[0].shape2, out_c[0].shape3), (1, 8, 4, 4))
        self.assertEqual((out_c[1].shape0, out_c[1].shape1, out_c[1].shape2, out_c[1].shape3), (1, 8, 16, 1))
        self.assertEqual(
            [comp_c.graph_ir.onnx_output_names[0], comp_c.graph_ir.onnx_output_names[1]],
            ["shared_long_output_prefix_head_primary_alpha", "shared_long_output_prefix_head_aliased_beta"],
        )
        # Aliased output descriptors sharing one physical buffer span must freeze a
        # consistent row layout/stride (B-05 mechanical descriptor resolution).
        parsed_c = comp_c.parsed_package
        alias_out_descs = [
            t for t in parsed_c.tensors
            if int(t.spans[0].buffer_slot) == 5
            and int(t.spans[0].byte_offset) == 0
            and int(t.ndim) == 2
            and (int(t.dims[0]), int(t.dims[1])) == (16, 8)
            and int(t.dtype) == int(DType.INT8)
        ]
        self.assertGreaterEqual(len(alias_out_descs), 2)
        self.assertEqual(
            {(int(t.row_stride_bytes), int(t.layout_kind)) for t in alias_out_descs},
            {(16, int(ps.LayoutKind.PADDED_ROW))},
        )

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

    def _compile_shared_harness(
        self,
        cc: str,
        drv_out: Path,
        work: Path,
        stem: str,
        source: str,
    ) -> Path:
        harness_c = work / f"{stem}.c"
        harness_bin = work / stem
        harness_c.write_text(source, encoding="utf-8")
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
        return harness_bin

    def test_02_unified_driver_wide_9out_session_async_batch_delegate_asan_ubsan(self) -> None:
        """Model D (1-in/9-out) + Model A (non-tile-aligned outputs): v6 metadata, real mock execution ASan+UBSan."""
        work = self._work_root / "drv_model_d"
        work.mkdir(parents=True, exist_ok=True)
        drv_dir = work / "drv_asan"
        cc, drv_out = self._build_asan_driver(drv_dir)

        comp_d = self.compiled["model_d"]
        pkg_p = work / "model_d.pkg.bin"
        pkg_p.write_bytes(comp_d.pkg_bytes)

        in_recs_d, out_recs_d, frames_d = _build_compiled_io_frames(
            comp_d, self.cfg_cnn, seed=0xE2E0D1, nframes=4
        )
        self.assertEqual(len(in_recs_d), 1)
        self.assertEqual(len(out_recs_d), 9)
        for h, ob in enumerate(out_recs_d):
            self.assertEqual(ob.name, f"hd{h}_oq")
        d_in_paths, d_exp_paths = _write_single_input_frames(work / "model_d_frames", frames_d)

        harness_bin = self._compile_shared_harness(
            cc, drv_out, work, "model_d_harness", _MODEL_D_SESSION_HARNESS_C
        )
        proc = subprocess.run(
            [
                str(harness_bin), str(pkg_p),
                *[str(p) for p in d_in_paths],
                *[str(p) for p in d_exp_paths],
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Model D ASan+UBSan driver harness failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS MODEL_D_9OUT_V6_API", proc.stdout)

        # Model A: non-tile-aligned output channels (4-ch UINT8 + 8-wide INT8) real execution.
        comp_a = self.compiled["model_a"]
        pkg_a_p = work / "model_a.pkg.bin"
        pkg_a_p.write_bytes(comp_a.pkg_bytes)
        in_recs_a, out_recs_a, frames_a = _build_compiled_io_frames(
            comp_a, self.cfg_cnn, seed=0xE2E0A2, nframes=4
        )
        self.assertEqual(len(in_recs_a), 1)
        self.assertEqual(len(out_recs_a), 2)
        self.assertEqual([ob.name for ob in out_recs_a], ["h0_out_q", "h1c_oq"])
        self.assertEqual([int(ob.row_stride_bytes) for ob in out_recs_a], [8, 4])
        self.assertEqual(int(out_recs_a[1].dtype), int(DType.UINT8))
        a_in_paths, a_exp_paths = _write_single_input_frames(work / "model_a_frames", frames_a)

        harness_a_bin = self._compile_shared_harness(
            cc, drv_out, work, "model_a_harness", _MODEL_A_NONALIGNED_HARNESS_C
        )
        proc_a = subprocess.run(
            [
                str(harness_a_bin), str(pkg_a_p),
                *[str(p) for p in a_in_paths],
                *[str(p) for p in a_exp_paths],
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc_a.returncode, 0,
            f"Model A non-tile-aligned ASan+UBSan driver harness failed (rc={proc_a.returncode}):\n"
            f"STDOUT:\n{proc_a.stdout}\nSTDERR:\n{proc_a.stderr}",
        )
        self.assertIn("PASS MODEL_A_NONALIGNED_OUTPUT_V6_EXEC", proc_a.stdout)

    def test_03_edge_cases_v6_plan_rejects_and_multi_io_bundle_asan_ubsan(self) -> None:
        """v6 negative plan/OpRecord/template/IO rejects, multi-IO bundle flow, static M2/M3 ASan+UBSan."""
        from litenpu.bench.run_hw_test import build_golden_records_from_bundle

        work = self._work_root / "edge_cases"
        work.mkdir(parents=True, exist_ok=True)
        drv_dir = work / "drv_asan"
        cc, drv_out = self._build_asan_driver(drv_dir)

        # 1) CLI `--csr-csv` + override preservation & mismatched `--simd-k` rejection (v6 CORE_BASE pkg).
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

        # 2) Positive multi-input / multi-output v6 deployment bundle + golden reconstruction.
        csr_multi = work / "csr_multi.csv"
        _write_csr_csv(
            csr_multi, features_expr="CNN", feature_mask=int(HWFeature.CNN),
            tile_m=16, tile_n=16, tile_k=16, simd_k=8,
            lanes_n=8, dma_bus_width=128, onchip_bytes=65536,
        )
        rng_multi = np.random.default_rng(0xE2E099)
        comp_a = self.compiled["model_a"]
        comp_c = self.compiled["model_c"]
        _fp_a, q_a = _build_fp_inputs_for_compiled(rng_multi, comp_a)
        _fp_c, q_c = _build_fp_inputs_for_compiled(rng_multi, comp_c)
        in_a_names = [
            b.name for b in comp_a.io_bindings
            if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
        ]
        out_a_names = [
            b.name for b in comp_a.io_bindings
            if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
        ]
        in_c_names = [
            b.name for b in comp_c.io_bindings
            if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
        ]
        out_c_names = [
            b.name for b in comp_c.io_bindings
            if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
        ]
        bundle_dir = work / "multi_bundle"
        manifest = create_deployment_bundle(
            output_dir=bundle_dir,
            csr_csv_path=csr_multi,
            models=[
                {"name": "model_a", "pkg_bytes": comp_a.pkg_bytes},
                {"name": "model_c", "pkg_bytes": comp_c.pkg_bytes},
            ],
            jobs=[
                {
                    "model": "model_a",
                    "inputs": {in_a_names[0]: np.ascontiguousarray(q_a[in_a_names[0]]).tobytes()},
                    "run_name": "a_job",
                    "label": 1,
                },
                {
                    "model": "model_c",
                    "inputs": {
                        n: np.ascontiguousarray(q_c[n]).tobytes() for n in in_c_names
                    },
                    "run_name": "c_job",
                },
            ],
            print_hints=False,
        )
        for mname, n_in, n_out, n_io in (
            ("model_a", 1, 2, 3),
            ("model_c", 2, 2, 4),
        ):
            m_entry = manifest["models"][mname]
            self.assertEqual(m_entry["num_inputs"], n_in)
            self.assertEqual(m_entry["num_outputs"], n_out)
            self.assertEqual(m_entry["num_io_bindings"], n_io)
            self.assertEqual(len(m_entry["inputs"]), n_in)
            self.assertEqual(len(m_entry["outputs"]), n_out)
            self.assertTrue((bundle_dir / "models" / f"{mname}.pkg.bin").is_file())
            m_meta = json.loads(
                (bundle_dir / "models" / f"{mname}_meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(m_meta["schema"], "litenpu_v6_package_metadata_v1")
            self.assertEqual(m_meta["abi_version"], 6)
            self.assertEqual(m_meta["constants_header"]["version"], 2)
            self.assertEqual(len(m_meta["io_records"]), n_io)
        jobs_by_name = {j["run_name"]: j for j in manifest["jobs"]}
        self.assertTrue(jobs_by_name["a_job"]["multi_io"])
        self.assertEqual(len(jobs_by_name["a_job"]["input_offsets_in_payload"]), 1)
        self.assertEqual(len(jobs_by_name["a_job"]["output_addrs"]), 2)
        self.assertTrue(jobs_by_name["c_job"]["multi_io"])
        self.assertEqual(len(jobs_by_name["c_job"]["input_offsets_in_payload"]), 2)
        self.assertEqual(len(jobs_by_name["c_job"]["output_addrs"]), 2)

        models_meta, exp_records = build_golden_records_from_bundle(bundle_dir, manifest)
        self.assertEqual(set(models_meta), {"model_a", "model_c"})
        self.assertEqual(len(exp_records), 2)
        rec_by_run = {r["run_name"]: r for r in exp_records}
        emu_a = GoldenTileEmulator(comp_a.pkg_bytes, hw_config=self.cfg_cnn)
        emu_c = GoldenTileEmulator(comp_c.pkg_bytes, hw_config=self.cfg_cnn)
        exp_a = emu_a.run_multi(q_a)
        exp_c = emu_c.run_multi(q_c)
        for rec, names, exp in (
            (rec_by_run["a_job"], out_a_names, exp_a),
            (rec_by_run["c_job"], out_c_names, exp_c),
        ):
            self.assertTrue(rec["multi_io"])
            self.assertEqual(rec["out_names"], names)
            self.assertEqual(len(rec["expected_outputs"]), len(names))
            for arr, key in zip(rec["expected_outputs"], names):
                ref = np.asarray(exp[key]).reshape(-1).astype(arr.dtype, copy=False)
                np.testing.assert_array_equal(arr, ref)
            np.testing.assert_array_equal(rec["expected_i8"], rec["expected_outputs"][0])

        # 3) Negative v6 packages: parser/emulator rejects + unified driver loader C rejects.
        neg = _v6_negative_packages(comp_a)
        for key, code in (("abi4", -4), ("abi5", -4), ("magic", -3)):
            with self.subTest(negative=key):
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(neg[key])
                self.assertEqual(cm.exception.code, code)
                with self.assertRaises(V6PackageError) as cm_emu:
                    GoldenTileEmulator(neg[key])
                self.assertEqual(cm_emu.exception.code, code)
        for key in ("op_magic", "lcp2_magic", "io_dir"):
            with self.subTest(negative=key):
                with self.assertRaises(V6PackageError) as cm:
                    GoldenTileEmulator(neg[key])
                self.assertEqual(cm.exception.code, -26)
        for key, code in (("template", -26), ("reloc", -26), ("step_kind", -27)):
            with self.subTest(negative=key):
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(neg[key])
                self.assertEqual(cm.exception.code, code)
                with self.assertRaises(V6PackageError) as cm_emu:
                    GoldenTileEmulator(neg[key])
                self.assertEqual(cm_emu.exception.code, code)

        # Multi-input negative API checks on the clean-room v6 emulator.
        with self.assertRaises(ValueError):
            emu_c.run_multi([np.zeros(128, dtype=np.int8)])
        with self.assertRaises(KeyError):
            emu_c.run_multi({"unknown_input": np.zeros(128, dtype=np.int8)})
        with self.assertRaises(ValueError):
            emu_c.run_multi({
                in_c_names[0]: np.zeros(127, dtype=np.int8),
                in_c_names[1]: np.zeros(128, dtype=np.int8),
            })

        comp_d = self.compiled["model_d"]
        in_recs_edge, out_recs_edge, frames_edge = _build_compiled_io_frames(
            comp_d, self.cfg_cnn, seed=0xE2E0ED, nframes=1
        )
        self.assertEqual((len(in_recs_edge), len(out_recs_edge)), (1, 9))
        edge_in_paths, edge_exp_paths = _write_single_input_frames(
            work / "edge_model_d_frames", frames_edge
        )
        edge_files = {
            "d_pkg": comp_d.pkg_bytes,
            "bad_lcp2": neg["lcp2_magic"],
            "bad_io_dir": neg["io_dir"],
            "bad_io_arena": neg["io_arena"],
            "bad_num_io": neg["plan_num_io"],
            "bad_num_out": neg["plan_num_out"],
            "bad_template": neg["template"],
            "bad_reloc": neg["reloc"],
            "bad_step_kind": neg["step_kind"],
            "bad_abi5": neg["abi5"],
            "bad_abi4": neg["abi4"],
            "bad_magic": neg["magic"],
        }
        paths = {}
        for k, blob in edge_files.items():
            p = work / f"{k}.bin"
            p.write_bytes(blob)
            paths[k] = str(p)

        edge_c = work / "edge_cases.c"
        edge_bin = work / "edge_cases_static"
        edge_c.write_text(_EDGE_CASES_C, encoding="utf-8")

        # Link directly against `liblitenpu.a` WITHOUT `-Wl,--whole-archive` (M3 regression test).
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

        arg_order = (
            "d_pkg", "bad_lcp2", "bad_io_dir", "bad_io_arena", "bad_num_io",
            "bad_num_out", "bad_template", "bad_reloc", "bad_step_kind",
            "bad_abi5", "bad_abi4", "bad_magic",
        )
        proc = subprocess.run(
            [
                str(edge_bin),
                paths["d_pkg"],
                str(edge_in_paths[0]),
                str(edge_exp_paths[0]),
                *[paths[k] for k in arg_order[1:]],
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Edge-case static ASan+UBSan binary failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS EDGE_CASES_V6_STATIC_M2_M3_REJECTS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
