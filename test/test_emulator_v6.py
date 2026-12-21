#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP5A clean-room v6 numpy oracle tests.

Verifies that `GoldenTileEmulator` decodes only v6 packages (PKG_V6 header/sections,
LCP2 CONSTANTS, OpRecord/IO record tables), rejects v4/v5/unknown ABI before payload
parsing, executes all required model-matrix proxies bit-exactly against the independent
GraphIR evaluator, exports golden tile vectors, and imports no compiler plan/pass/emitter/
packer/lowering modules.
"""

from __future__ import annotations

import ast
import base64
import importlib.util
import inspect
import json
from pathlib import Path
import struct
import subprocess
import sys
import types
import unittest
import zlib

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HardwareConfig,
    HWFeature,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
)
from litenpu.compiler.emulator import (  # noqa: E402
    GoldenTileEmulator,
    V6PackageError,
    emulate_single_tile,
    export_golden_tile_vectors,
)
from litenpu.compiler.frontend_onnx import (  # noqa: E402
    evaluate_graph_ir,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litenpu.compiler.plan_builder import compile_onnx_to_v6_package  # noqa: E402

_REQUIRED_MATRIX_MODELS = (
    "resnet18",
    "mobilenetv3_small",
    "bert_base",
    "vit_b16",
    "yolov8n_w4",
)
_ALL_MODELS = ("micro_gemm_odd_m1",) + _REQUIRED_MATRIX_MODELS

_FORBIDDEN_SOURCE_IMPORTS = (
    "onnx",
    "onnxruntime",
    "litenpu.driver",
    "litenpu.adapters",
    "litenpu.compiler.ir",
    "litenpu.compiler.frontend_onnx",
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.desc_layout",
    "litenpu.compiler.packer",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.compiler.onnx_frontend",
    "test.harness.mock_plan_runtime",
    "test.harness.pipeline",
)

# Fresh-process import checks target oracle-owned forbidden compiler/runtime/ONNX modules;
# the oracle must import/run with `onnx`/`onnxruntime` unavailable.
_FORBIDDEN_FRESH_MODULES = (
    "litenpu.driver",
    "litenpu.adapters",
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.desc_layout",
    "litenpu.compiler.packer",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.compiler.onnx_frontend",
    "litenpu.compiler.frontend_onnx",
    "litenpu.compiler.ir",
    "onnx",
    "onnxruntime",
    "test.harness.mock_plan_runtime",
    "test.harness.pipeline",
)


def _load_proxy_builders() -> tuple[dict, dict]:
    """Load model-matrix/harness builders without triggering heavy package initializers."""
    saved: dict[str, object] = {}
    added: list[str] = []

    def remember(name: str) -> None:
        if name in sys.modules:
            saved[name] = sys.modules[name]
        else:
            added.append(name)

    def install(name: str, mod: types.ModuleType) -> types.ModuleType:
        remember(name)
        sys.modules[name] = mod
        return mod

    def stub_pkg(name: str, rel_dir: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = [str(_REPO_ROOT / rel_dir)]
        return install(name, mod)

    def load_mod(name: str, rel_file: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / rel_file)
        if spec is None or spec.loader is None:
            raise AssertionError(f"cannot load {name} from {rel_file}")
        mod = importlib.util.module_from_spec(spec)
        install(name, mod)
        spec.loader.exec_module(mod)
        return mod

    try:
        stub_pkg("litenpu.bench", "bench")
        stub_pkg("litenpu.bench.fixtures", "bench/fixtures")
        stub_pkg("litenpu.bench.fixtures.mnist", "bench/fixtures/mnist")
        te = types.ModuleType("litenpu.bench.fixtures.mnist.train_export")
        te.build_and_export_mnist_demo = lambda *a, **k: None  # type: ignore[attr-defined]
        install("litenpu.bench.fixtures.mnist.train_export", te)
        stub_pkg("test.harness", "test/harness")
        stub_pkg("test.model_matrix", "test/model_matrix")
        harness_models = load_mod("test.harness.models", "test/harness/models.py")
        load_mod("test.model_matrix.builders", "test/model_matrix/builders.py")
        catalog_mod = load_mod("test.model_matrix.catalog", "test/model_matrix/catalog.py")
        return dict(catalog_mod.get_matrix_catalog()), dict(harness_models.get_model_catalog())
    finally:
        for name in added:
            sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod


def _dtype_np(dtype: DType) -> type:
    if dtype == DType.UINT8:
        return np.uint8
    if dtype == DType.INT32:
        return np.int32
    return np.int8


def _make_input_pair(graph_ir, seed: int, boundary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic `(x_fp32, quantized_hw_input)` for one sample."""
    shape = tuple(graph_ir.input_nchw_shape)
    dt = graph_ir.input_dtype
    rng = np.random.default_rng(int(seed))
    n = int(np.prod(shape))
    if dt == DType.INT32:
        vocab = max(2, int(round(float(graph_ir.input_scale)))) if float(graph_ir.input_scale) >= 2.0 else 64
        if boundary:
            pat = np.array([0, vocab - 1, 1, vocab // 2, 0, max(0, vocab - 2)], dtype=np.int32)
            x_q = pat[np.arange(n) % len(pat)].reshape(shape)
        else:
            x_q = rng.integers(0, vocab, size=shape, dtype=np.int32)
        return x_q, x_q
    qmin, qmax = dt.qmin_qmax
    if boundary:
        pat = np.array([qmin, qmax, 0, 1, max(qmin, -1), min(qmax, 1)], dtype=np.int64)
        tok = pat[np.arange(n) % len(pat)]
    else:
        tok = rng.integers(qmin, qmax + 1, size=n, dtype=np.int64)
    scale = float(graph_ir.input_scale)
    zp = int(graph_ir.input_zp)
    f_flat = (tok.astype(np.float32) - float(zp)) * scale
    shape_in = tuple(graph_ir.input_onnx_shapes[0]) if graph_ir.input_onnx_shapes else shape
    x_fp32 = f_flat.reshape(shape_in).astype(np.float32)
    in_is_nchw = graph_ir.input_tensor.orig_nchw_shape is not None
    is_ncl_3d = bool(in_is_nchw and len(shape) == 3)
    if in_is_nchw and not is_ncl_3d:
        q = quantize_input_nchw_to_nhwc(x_fp32, scale, zp, dt, nchw=True)
    else:
        q = quantize_input_sequence(x_fp32, scale, zp, dt)
    return x_fp32, q


def _ir_quantized_reference(graph_ir, x_input: np.ndarray) -> np.ndarray:
    _, env = evaluate_graph_ir(graph_ir, x_input, return_intermediates=True)
    out_dt = _dtype_np(graph_ir.output_dtype)
    return np.asarray(env[graph_ir.output_name], dtype=out_dt).reshape(-1).copy()


def _fnv1a64(data: bytes) -> int:
    h = 14695981039346656037
    prime = 1099511628211
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _mutate_v6_section_payload(pkg: bytes, section_id: int, mutator) -> bytes:
    """Mutate a section payload and repair section CRC/FNV + package payload CRC."""
    bad = bytearray(pkg)
    dir_off, entry_size = struct.unpack_from("<2I", bad, 72)
    (section_count,) = struct.unpack_from("<I", bad, 16)
    (total_size,) = struct.unpack_from("<I", bad, 12)
    for idx in range(section_count):
        eoff = dir_off + idx * entry_size
        sid, _flags, sec_off, sec_size, _align, _crc, _res, _hash = struct.unpack_from(
            "<HHIIIIIQ", bad, eoff
        )
        if int(sid) != int(section_id):
            continue
        payload = bytearray(bad[sec_off:sec_off + sec_size])
        mutator(payload)
        bad[sec_off:sec_off + sec_size] = payload
        struct.pack_into("<I", bad, eoff + 16, zlib.crc32(bytes(payload)) & 0xFFFFFFFF)
        struct.pack_into("<Q", bad, eoff + 24, _fnv1a64(bytes(payload)))
        struct.pack_into(
            "<I", bad, 28, zlib.crc32(bytes(bad[128:total_size])) & 0xFFFFFFFF
        )
        return bytes(bad)
    raise AssertionError(f"section_id {section_id} not found")


class TestEmulatorV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        matrix, harness = _load_proxy_builders()
        cls.compiled: dict[str, tuple[object, HardwareConfig]] = {}
        cls.protos: dict[str, object] = {}
        for name in _ALL_MODELS:
            if name in matrix:
                spec = matrix[name]
                proto = spec.build_fn()
                features = spec.features
            else:
                spec = harness[name]
                proto = spec.build_fn(None)
                features = spec.primary_features
            cls.protos[name] = proto
            cfg = HardwareConfig(
                features=features,
                tile_m=16,
                tile_n=16,
                tile_k=16,
                simd_k=8,
                lanes_n=8,
                dma_bus_width=128,
            )
            result = compile_onnx_to_v6_package(proto, hw_config=cfg)
            cls.compiled[name] = (result, cfg)
        cls.parity_checked = {}

    def test_v6_models_run_and_run_multi_0ulp_deterministic(self) -> None:
        summary = {}
        for name in _ALL_MODELS:
            result, cfg = self.compiled[name]
            pkg = result.pkg_bytes
            graph_ir = result.graph_ir
            emu = GoldenTileEmulator(pkg, hw_config=cfg)
            self.assertEqual(emu.header.abi_version, int(LITENPU_PKG_ABI_VERSION))
            self.assertEqual(emu.header.num_layers, len(emu.layers))
            self.assertEqual((emu.tile_m, emu.tile_n, emu.tile_k, emu.simd_k), (16, 16, 16, 8))
            self.assertEqual(int(emu.header.required_features), int(result.required_features))
            self.assertGreater(len(emu.weights_mv), 0)
            self.assertGreater(len(emu.epilogue_mv), 0)
            self.assertEqual(len(emu.weights_mv), int(emu.constants_header.weights_size))
            self.assertEqual(len(emu.epilogue_mv), int(emu.constants_header.epilogue_size))
            checked_bytes = 0
            out_bindings = [
                b for b in emu.io_bindings
                if int(b.direction) in (1, 2)
            ]
            out_keys = [b.name for b in out_bindings]
            for sample_idx in range(2):
                x_fp32, q_in = _make_input_pair(
                    graph_ir,
                    seed=202600 + sample_idx,
                    boundary=bool(sample_idx == 1),
                )
                ref = _ir_quantized_reference(graph_ir, x_fp32)
                got = np.asarray(emu.run(q_in), dtype=ref.dtype).reshape(-1).copy()
                self.assertEqual(got.shape, ref.shape, msg=f"{name} sample {sample_idx} shape")
                self.assertTrue(
                    np.array_equal(got, ref),
                    msg=f"{name} sample {sample_idx} run mismatch",
                )
                got2 = np.asarray(emu.run(q_in), dtype=ref.dtype).reshape(-1).copy()
                self.assertEqual(
                    got.view(np.uint8).tobytes(),
                    got2.view(np.uint8).tobytes(),
                    msg=f"{name} sample {sample_idx} non-deterministic run",
                )
                multi = emu.run_multi([q_in])
                self.assertGreaterEqual(len(multi), 1)
                key = out_keys[0] if out_keys and out_keys[0] in multi else next(iter(multi))
                got_multi = np.asarray(multi[key], dtype=ref.dtype).reshape(-1).copy()
                self.assertEqual(got_multi.shape, ref.shape, msg=f"{name} sample {sample_idx} run_multi shape")
                self.assertTrue(
                    np.array_equal(got_multi, ref),
                    msg=f"{name} sample {sample_idx} run_multi mismatch",
                )
                checked_bytes += int(ref.nbytes)
            summary[name] = {"samples": 2, "checked_bytes": checked_bytes}
        self.assertEqual(set(summary), set(_ALL_MODELS))
        self.assertTrue(all(v["checked_bytes"] > 0 for v in summary.values()))
        self.__class__.parity_checked = summary

    def test_non_v6_abi_bad_magic_truncated_and_crc_clean_reject(self) -> None:
        result, _cfg = self.compiled["micro_gemm_odd_m1"]
        pkg = result.pkg_bytes
        # v4/v5/unknown/future ABI rejected with BAD_ABI before any payload/header parse.
        for abi in (0, 4, 5, 7, 99, 0xFFFFFFFF):
            minimal = struct.pack("<II", int(LITENPU_PKG_MAGIC), int(abi))
            with self.assertRaises(V6PackageError) as cm:
                GoldenTileEmulator(minimal)
            self.assertEqual(cm.exception.code, -4)
            self.assertIsInstance(cm.exception, ValueError)
            minimal_with_payload = minimal + b"\x00" * 120
            with self.assertRaises(V6PackageError) as cm2:
                GoldenTileEmulator(minimal_with_payload)
            self.assertEqual(cm2.exception.code, -4)
            bad_full = bytearray(pkg)
            struct.pack_into("<I", bad_full, 4, int(abi))
            with self.assertRaises(V6PackageError) as cm3:
                GoldenTileEmulator(bytes(bad_full))
            self.assertEqual(cm3.exception.code, -4)

        for bad_magic in (0, 0x12345678, 0xFFFFFFFF):
            with self.assertRaises(V6PackageError) as cm:
                GoldenTileEmulator(struct.pack("<II", int(bad_magic), 6))
            self.assertEqual(cm.exception.code, -3)
            bad_full = bytearray(pkg)
            struct.pack_into("<I", bad_full, 0, int(bad_magic))
            with self.assertRaises(V6PackageError) as cm2:
                GoldenTileEmulator(bytes(bad_full))
            self.assertEqual(cm2.exception.code, -3)

        for truncated in (b"", pkg[:4], pkg[:8], pkg[:127], pkg[:-1]):
            with self.assertRaises(V6PackageError) as cm:
                GoldenTileEmulator(truncated)
            self.assertEqual(cm.exception.code, -5)

        # Payload CRC32 mismatch.
        tampered = bytearray(pkg)
        tampered[200] ^= 0x01
        with self.assertRaises(V6PackageError) as cm:
            GoldenTileEmulator(bytes(tampered))
        self.assertEqual(cm.exception.code, -6)

        # Header hw_geometry hash tamper (outside payload CRC range) -> BAD_PACKAGE.
        bad_geom = bytearray(pkg)
        bad_geom[64] ^= 0x01
        with self.assertRaises(V6PackageError) as cm:
            GoldenTileEmulator(bytes(bad_geom))
        self.assertEqual(cm.exception.code, -26)

    def test_reserved_package_and_plan_header_flags_rejected(self) -> None:
        result, _cfg = self.compiled["micro_gemm_odd_m1"]
        pkg = result.pkg_bytes
        # Package header flags (offset 20) are reserved zero; payload CRC excludes the header.
        bad_pkg_flags = bytearray(pkg)
        struct.pack_into("<I", bad_pkg_flags, 20, 1)
        with self.assertRaises(V6PackageError) as cm:
            GoldenTileEmulator(bytes(bad_pkg_flags))
        self.assertEqual(cm.exception.code, -26)
        self.assertEqual(str(cm.exception), "v6 package header flags must be zero")
        self.assertEqual(cm.exception.details.get("flags"), 1)

        # Plan header flags (EXEC_PLAN payload +4) are reserved zero; repair section CRC/FNV + CRC.
        def _bad_plan_flags(buf: bytearray) -> None:
            struct.pack_into("<I", buf, 4, 1)
        bad_plan_pkg = _mutate_v6_section_payload(pkg, 1, _bad_plan_flags)
        with self.assertRaises(V6PackageError) as cm:
            GoldenTileEmulator(bad_plan_pkg)
        self.assertEqual(cm.exception.code, -27)
        self.assertEqual(str(cm.exception), "plan header flags must be zero")
        self.assertEqual(cm.exception.details.get("flags"), 1)

    def test_tensor_offset_and_span_out_of_buffer_bounds_rejected(self) -> None:
        result, _cfg = self.compiled["micro_gemm_odd_m1"]
        pkg = result.pkg_bytes
        # TensorDesc.offset_bytes (offset 8 in tensor record 0) > buffer slot 0 size.
        def _bad_offset(buf: bytearray) -> None:
            struct.pack_into("<I", buf, 8, 0xFFFFF)
        bad_offset_pkg = _mutate_v6_section_payload(pkg, 2, _bad_offset)
        with self.assertRaises(V6PackageError) as cm:
            GoldenTileEmulator(bad_offset_pkg)
        self.assertEqual(cm.exception.code, -27)
        self.assertIn("offset_bytes exceeds buffer_slot", str(cm.exception))
        self.assertIn("tensor 0", str(cm.exception))

        # MemorySpan.byte_len (offset 144 + 8 in tensor record 0) pushes end past slot size.
        def _bad_span(buf: bytearray) -> None:
            struct.pack_into("<I", buf, 144 + 8, 0xFFFFF)
        bad_span_pkg = _mutate_v6_section_payload(pkg, 2, _bad_span)
        with self.assertRaises(V6PackageError) as cm:
            GoldenTileEmulator(bad_span_pkg)
        self.assertEqual(cm.exception.code, -27)
        self.assertIn("span 0 exceeds buffer_slot", str(cm.exception))
        self.assertIn("tensor 0", str(cm.exception))

    def test_hw_config_geometry_features_and_onchip_validation(self) -> None:
        result, _cfg = self.compiled["micro_gemm_odd_m1"]
        pkg = result.pkg_bytes
        base = dict(
            features=HWFeature.CORE_BASE,
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8, dma_bus_width=128,
            onchip_arena_bytes=0,
        )
        mismatches = (
            ("tile_m", 8),
            ("tile_n", 8),
            ("tile_k", 8),
            ("simd_k", 4),
            ("lanes_n", 4),
            ("dma_bus_width", 64),
            ("onchip_arena_bytes", 65536),
        )
        for field, value in mismatches:
            cfg_dict = dict(base)
            cfg_dict[field] = value
            with self.assertRaises(ValueError) as cm:
                GoldenTileEmulator(pkg, hw_config=HardwareConfig(**cfg_dict))
            self.assertIn(field, str(cm.exception))

        resnet_result, resnet_cfg = self.compiled["resnet18"]
        no_features_cfg = HardwareConfig(
            features=HWFeature.CORE_BASE,
            tile_m=resnet_cfg.tile_m,
            tile_n=resnet_cfg.tile_n,
            tile_k=resnet_cfg.tile_k,
            simd_k=resnet_cfg.simd_k,
            lanes_n=resnet_cfg.lanes_n,
            dma_bus_width=resnet_cfg.dma_bus_width,
            onchip_arena_bytes=resnet_cfg.onchip_arena_bytes,
        )
        with self.assertRaises(ValueError) as cm:
            GoldenTileEmulator(resnet_result.pkg_bytes, hw_config=no_features_cfg)
        self.assertIn("requires HWFeature", str(cm.exception))

        # On-chip scratchpad package executes identically with and without hw_config.
        onchip_cfg = HardwareConfig(
            features=HWFeature.CORE_BASE,
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8, dma_bus_width=128,
            onchip_arena_bytes=65536,
        )
        onchip_result = compile_onnx_to_v6_package(
            self.__class__.protos["micro_gemm_odd_m1"], hw_config=onchip_cfg
        )
        emu = GoldenTileEmulator(onchip_result.pkg_bytes, hw_config=onchip_cfg)
        self.assertEqual(
            emu.header.required_onchip_bytes,
            int(onchip_result.parsed.plan_header.total_onchip_bytes),
        )
        self.assertGreater(emu.header.required_onchip_bytes, 0)
        graph_ir = onchip_result.graph_ir
        x_fp32, q_in = _make_input_pair(graph_ir, seed=7781)
        ref = _ir_quantized_reference(graph_ir, x_fp32)
        got = np.asarray(emu.run(q_in), dtype=ref.dtype).reshape(-1)
        self.assertTrue(np.array_equal(got, ref))
        self.assertEqual(len(emu.last_onchip_arena), 65536)
        emu_no_cfg = GoldenTileEmulator(onchip_result.pkg_bytes)
        got2 = np.asarray(emu_no_cfg.run(q_in), dtype=ref.dtype).reshape(-1)
        self.assertTrue(np.array_equal(got2, ref))
        self.assertEqual(len(emu_no_cfg.last_onchip_arena), 65536)

    def test_export_golden_tile_vectors_v6_micro(self) -> None:
        result, cfg = self.compiled["micro_gemm_odd_m1"]
        pkg = result.pkg_bytes
        graph_ir = result.graph_ir
        _x_fp32, q_in = _make_input_pair(graph_ir, seed=9182)
        vec = export_golden_tile_vectors(pkg, q_in, layer_idx=0, m_tile=0, n_tile=0)
        expected_keys = {
            "layer_idx", "layer_desc", "m_tile", "n_tile", "tile_m", "tile_n",
            "tile_k", "simd_k", "k_padded", "in_row_stride", "out_row_stride",
            "per_channel", "out_zp", "clamp_min", "clamp_max", "act_base_off",
            "weight_base_off", "epilogue_base_off", "out_base_off", "act_tile_i8",
            "weight_tile_packed_i8", "epilogue_bytes", "lut_bytes", "acc_i32",
            "out_tile_i8", "arena_before_layer", "arena_after_layer",
        }
        self.assertTrue(expected_keys.issubset(set(vec)))
        k_pad = vec["k_padded"]
        self.assertEqual(k_pad, 32)
        self.assertEqual(vec["act_tile_i8"].shape, (16, k_pad))
        self.assertEqual(vec["weight_tile_packed_i8"].shape, (k_pad // 8, 16, 8))
        self.assertEqual(len(vec["epilogue_bytes"]), 16 * 12)
        self.assertEqual(vec["acc_i32"].shape, (16, 16))
        self.assertEqual(vec["out_tile_i8"].shape, (16, 16))

        emu = GoldenTileEmulator(pkg, hw_config=cfg)
        layer = emu.layers[0]
        nt_w_bytes = 16 * k_pad
        self.assertEqual(
            vec["weight_base_off"],
            int(emu.header.weights_offset) + int(layer.weight_pkg_off),
        )
        self.assertEqual(
            vec["epilogue_base_off"],
            int(emu.header.epilogue_offset) + int(layer.epilogue_pkg_off),
        )
        w_pkg = bytes(pkg[vec["weight_base_off"]:vec["weight_base_off"] + nt_w_bytes])
        self.assertEqual(
            w_pkg,
            bytes(emu.weights_mv[int(layer.weight_pkg_off):int(layer.weight_pkg_off) + nt_w_bytes]),
        )
        epi_len = len(vec["epilogue_bytes"])
        self.assertEqual(
            bytes(pkg[vec["epilogue_base_off"]:vec["epilogue_base_off"] + epi_len]),
            bytes(vec["epilogue_bytes"]),
        )

        act_full = vec["act_tile_i8"]
        w_full = vec["weight_tile_packed_i8"]
        partial_acc, partial_out = emulate_single_tile(
            act_rows_i8=act_full[:, :16],
            weight_tile_packed_i8=w_full[:2],
            epilogue_bytes=vec["epilogue_bytes"],
            tile_m=16, tile_n=16, simd_k=8,
            per_channel=vec["per_channel"],
            out_zp=vec["out_zp"],
            clamp_min=vec["clamp_min"],
            clamp_max=vec["clamp_max"],
            accum_init=True, accum_out=False,
        )
        self.assertIsNone(partial_out)
        final_acc, final_out = emulate_single_tile(
            act_rows_i8=act_full[:, 16:],
            weight_tile_packed_i8=w_full[2:],
            epilogue_bytes=vec["epilogue_bytes"],
            tile_m=16, tile_n=16, simd_k=8,
            per_channel=vec["per_channel"],
            out_zp=vec["out_zp"],
            clamp_min=vec["clamp_min"],
            clamp_max=vec["clamp_max"],
            accum_init=False, accum_out=True,
            prev_acc_i32=partial_acc,
        )
        np.testing.assert_array_equal(final_acc, vec["acc_i32"])
        np.testing.assert_array_equal(final_out, vec["out_tile_i8"])

    def test_v6_oracle_reproduces_frozen_golden_bytes(self) -> None:
        result, cfg = self.compiled["micro_gemm_odd_m1"]
        emu = GoldenTileEmulator(result.pkg_bytes, hw_config=cfg)
        golden_dir = _REPO_ROOT / "test" / "golden"
        manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
        entries = [e for e in manifest["entries"] if e.get("model") == "micro_gemm_odd_m1"]
        self.assertGreaterEqual(len(entries), 2)
        for entry in entries:
            self.assertEqual(entry["input"]["dtype"], "int8")
            self.assertEqual(entry["output"]["dtype"], "int8")
            raw_in = (golden_dir / entry["input"]["file"]).read_bytes()
            raw_exp = (golden_dir / entry["output"]["file"]).read_bytes()
            q_in = np.frombuffer(raw_in, dtype=np.int8).reshape(tuple(entry["input"]["shape"])).copy()
            got = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)
            self.assertEqual(got.view(np.uint8).tobytes(), raw_exp)

    def test_clean_room_oracle_import_and_pkg_bytes_only_api(self) -> None:
        for rel in ("compiler/emulator.py", "compiler/emulator_math.py"):
            source_path = _REPO_ROOT / rel
            self.assertTrue(source_path.is_file(), f"missing oracle source {rel}")
            source = source_path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imported.add(node.module)
            for bad in _FORBIDDEN_SOURCE_IMPORTS:
                matches = [
                    mod for mod in imported
                    if mod == bad or mod.startswith(bad + ".")
                ]
                self.assertEqual(
                    matches,
                    [],
                    f"{rel} imports forbidden module(s) {matches}",
                )
            self.assertNotIn("litenpu.compiler.onnx_frontend.utils", imported)
            self.assertNotIn("onnx", imported)
        emulator_tree = ast.parse((_REPO_ROOT / "compiler/emulator.py").read_text(encoding="utf-8"))
        emulator_imported: set[str] = set()
        for node in ast.walk(emulator_tree):
            if isinstance(node, ast.Import):
                emulator_imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                emulator_imported.add(node.module)
        self.assertIn("litenpu.compiler.emulator_math", emulator_imported)
        self.assertTrue(
            any(
                isinstance(node, ast.ImportFrom) and (
                    node.module == "litenpu.compiler._plan_contract_gen"
                    or (
                        node.module == "litenpu.compiler"
                        and any(a.name == "_plan_contract_gen" for a in node.names)
                    )
                )
                for node in ast.walk(emulator_tree)
            ),
            "emulator.py must consume generated pure plan/wire constants",
        )
        self.assertNotIn("litenpu.compiler.desc_layout", emulator_imported)
        self.assertNotIn("litenpu.compiler.plan_payload", emulator_imported)
        self.assertNotIn("litenpu.compiler.layout_normalize", emulator_imported)

        probe = (
            "import json, sys\n"
            "class _BlockOnnx:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'onnx' or fullname.startswith('onnx.') or "
            "fullname == 'onnxruntime' or fullname.startswith('onnxruntime.'):\n"
            "            raise ImportError('onnx blocked for ONNX-free oracle test: ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockOnnx())\n"
            "import litenpu.compiler.emulator as emulator\n"
            "print(json.dumps(sorted(sys.modules)))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            f"fresh emulator import failed:\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        loaded = set(json.loads(completed.stdout.strip().splitlines()[-1]))
        self.assertIn("litenpu.compiler.emulator", loaded)
        self.assertIn("litenpu.compiler.emulator_math", loaded)
        self.assertIn("litenpu.compiler._plan_contract_gen", loaded)
        for forbidden in _FORBIDDEN_FRESH_MODULES:
            matches = sorted(
                mod for mod in loaded
                if mod == forbidden or mod.startswith(forbidden + ".")
            )
            self.assertEqual(
                matches,
                [],
                f"fresh emulator import loaded forbidden module(s) {matches}",
            )

        # Execute the oracle on a frozen golden package/input in a subprocess where any
        # attempted `onnx`/`onnxruntime` import fails, proving an ONNX-free run path.
        result, _cfg = self.compiled["micro_gemm_odd_m1"]
        golden_dir = _REPO_ROOT / "test" / "golden"
        manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
        entry = next(
            e for e in manifest["entries"]
            if e["id"] == "micro_gemm_odd_m1_uniform"
        )
        gold_in = (golden_dir / entry["input"]["file"]).read_bytes()
        gold_exp = (golden_dir / entry["output"]["file"]).read_bytes()
        run_probe = (
            "import base64, json, sys\n"
            "class _BlockOnnx:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'onnx' or fullname.startswith('onnx.') or "
            "fullname == 'onnxruntime' or fullname.startswith('onnxruntime.'):\n"
            "            raise ImportError('onnx blocked for ONNX-free oracle test: ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockOnnx())\n"
            "import numpy as np\n"
            "import litenpu.compiler.emulator as emulator\n"
            "payload = json.loads(sys.stdin.read())\n"
            "pkg = base64.b64decode(payload['pkg'])\n"
            "raw_in = base64.b64decode(payload['in'])\n"
            "q_in = np.frombuffer(raw_in, dtype=np.int8).reshape(tuple(payload['shape'])).copy()\n"
            "emu = emulator.GoldenTileEmulator(pkg)\n"
            "out = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)\n"
            "print(json.dumps({\n"
            "    'loaded': sorted(sys.modules),\n"
            "    'out': base64.b64encode(out.view(np.uint8).tobytes()).decode(),\n"
            "}))\n"
        )
        payload = json.dumps({
            "pkg": base64.b64encode(result.pkg_bytes).decode(),
            "in": base64.b64encode(gold_in).decode(),
            "shape": entry["input"]["shape"],
        })
        run_completed = subprocess.run(
            [sys.executable, "-c", run_probe],
            cwd=str(_REPO_ROOT),
            input=payload,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            run_completed.returncode,
            0,
            "ONNX-free emulator run failed:\n"
            f"stdout:\n{run_completed.stdout}\nstderr:\n{run_completed.stderr}",
        )
        run_payload = json.loads(run_completed.stdout.strip().splitlines()[-1])
        run_loaded = set(run_payload["loaded"])
        self.assertIn("litenpu.compiler.emulator_math", run_loaded)
        for forbidden in _FORBIDDEN_FRESH_MODULES:
            matches = sorted(
                mod for mod in run_loaded
                if mod == forbidden or mod.startswith(forbidden + ".")
            )
            self.assertEqual(
                matches,
                [],
                f"ONNX-free emulator run loaded forbidden module(s) {matches}",
            )
        self.assertEqual(base64.b64decode(run_payload["out"]), gold_exp)

        init_sig = list(inspect.signature(GoldenTileEmulator.__init__).parameters)
        self.assertEqual(init_sig, ["self", "pkg_bytes_or_path", "hw_config", "max_k_chunk"])
        run_sig = list(inspect.signature(GoldenTileEmulator.run).parameters)
        self.assertEqual(run_sig, ["self", "input_q", "return_arena", "max_k_chunk"])
        for fn in (GoldenTileEmulator.__init__, GoldenTileEmulator.run, GoldenTileEmulator.run_multi):
            ann = " ".join(str(v) for v in getattr(fn, "__annotations__", {}).values())
            self.assertNotIn("GraphIR", ann)
            self.assertNotIn("onnx", ann.lower())


if __name__ == "__main__":
    unittest.main()
