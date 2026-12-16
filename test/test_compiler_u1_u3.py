#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Automated unit tests for LiteNPU Compiler Units U1, U2, and U3."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    dequantize_output,
    emulate_single_tile,
    evaluate_graph_ir,
    export_golden_tile_vectors,
    extract_onnx_qdq_graph,
    lower_graph_ir,
    pack_weights_nhwc_to_tiles,
    parse_package,
    quantize_input_nchw_to_nhwc,
    unpack_weights_from_tiles,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.cli import main as cli_main


def _load_mnist_train_export():
    """Load the MNIST demo builder without executing unrelated `litenpu.bench` initializers."""
    root = Path(__file__).resolve().parent.parent
    package_paths = (
        ("litenpu.bench", root / "bench"),
        ("litenpu.bench.fixtures", root / "bench" / "fixtures"),
        ("litenpu.bench.fixtures.mnist", root / "bench" / "fixtures" / "mnist"),
    )
    watched = (
        "litenpu.bench",
        "litenpu.bench.fixtures",
        "litenpu.bench.fixtures.mnist",
        "litenpu.bench.fixtures.mnist.dataset",
        "litenpu.bench.fixtures.mnist.train_export",
    )
    saved: dict[str, object] = {name: sys.modules[name] for name in watched if name in sys.modules}
    added: list[str] = []
    try:
        for name, path in package_paths:
            if name not in saved:
                pkg = types.ModuleType(name)
                pkg.__path__ = [str(path)]
                sys.modules[name] = pkg
                added.append(name)
        spec = importlib.util.spec_from_file_location(
            "litenpu.bench.fixtures.mnist.train_export",
            root / "bench" / "fixtures" / "mnist" / "train_export.py",
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load MNIST train_export module")
        mod = importlib.util.module_from_spec(spec)
        if "litenpu.bench.fixtures.mnist.train_export" not in saved:
            added.append("litenpu.bench.fixtures.mnist.train_export")
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod.build_and_export_mnist_demo
    finally:
        for name in watched:
            if name in saved:
                sys.modules[name] = saved[name]
            elif name in sys.modules and (name in added or name not in saved):
                sys.modules.pop(name, None)


build_and_export_mnist_demo = _load_mnist_train_export()


def _iter_ratio_keys(obj, prefix=""):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            low = str(key).lower()
            if low in {"channel_expansion", "ratios"} or low.endswith("_ratio"):
                found.append(path)
            found.extend(_iter_ratio_keys(value, path))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            found.extend(_iter_ratio_keys(value, f"{prefix}[{idx}]"))
    return found


def _run_ort_with_q_intermediates(onnx_path: str, x_batch: np.ndarray, q_tensor_names: list[str]) -> dict[str, np.ndarray]:
    """Run ONNX Runtime with `ORT_DISABLE_ALL` exposing requested internal quantized tensors."""
    model = onnx.load(onnx_path)
    existing_outs = {o.name for o in model.graph.output}
    for qname in q_tensor_names:
        if qname and qname not in existing_outs:
            model.graph.output.append(helper.make_tensor_value_info(qname, TensorProto.INT8, None))
            existing_outs.add(qname)

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    fetch_names = [o.name for o in model.graph.output]
    collected: dict[str, list[np.ndarray]] = {k: [] for k in fetch_names}
    in_name = model.graph.input[0].name
    for i in range(x_batch.shape[0]):
        outs = sess.run(fetch_names, {in_name: x_batch[i:i + 1]})
        for k, v in zip(fetch_names, outs):
            collected[k].append(v)
    return {k: np.stack(v, axis=0) for k, v in collected.items()}


class TestCompilerU1ToU3(unittest.TestCase):
    """End-to-end unit tests covering U1 (ONNX QDQ IR), U2 (Lowering/Packer), and U3 (Golden Emulator)."""

    @classmethod
    def setUpClass(cls):
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_tmp))
        cls.work_dir = cls._tmp_dir.name

        # Build fast, deterministic MNIST MLP & CNN models in both asymmetric and symmetric QDQ modes.
        cls.models = {}
        configs = [
            ("mlp_asym", "mlp", False, True,  11),
            ("mlp_sym",  "mlp", True,  False, 12),
            ("cnn_asym", "cnn", False, True,  21),
            ("cnn_sym",  "cnn", True,  True,  22),
        ]
        for key, arch, act_sym, per_ch, seed in configs:
            cls.models[key] = build_and_export_mnist_demo(
                output_dir           = os.path.join(cls.work_dir, key),
                arch                 = arch,
                n_train              = 800,
                n_test               = 120,
                epochs               = 5,
                calib_samples        = 64,
                activation_symmetric = act_sym,
                per_channel          = per_ch,
                golden_samples       = 32,
                seed                 = seed,
            )

    @classmethod
    def tearDownClass(cls):
        cls._tmp_dir.cleanup()

    # Unit U1 Tests --------------------------------------------------------------------------------

    def test_u1_layer_by_layer_and_top1_match_onnxruntime(self):
        for key, rep in self.models.items():
            with self.subTest(model=key):
                onnx_path = rep["int8_qdq_onnx_path"]
                golden = np.load(rep["golden_npz_path"])
                inputs_fp32 = golden["inputs_fp32"]
                ort_logits_golden = golden["logits_qdq"]

                graph_ir = extract_onnx_qdq_graph(onnx_path)
                q_names = [
                    graph_ir.tensors[layer.output].onnx_q_name
                    for layer in graph_ir.layers
                    if graph_ir.tensors[layer.output].onnx_q_name is not None
                ]
                ort_dumps = _run_ort_with_q_intermediates(onnx_path, inputs_fp32[:8], q_names)

                # Verify layer-by-layer <= 1 ULP agreement across 8 test samples (including CNN Flatten->Gemm!).
                for s_idx in range(8):
                    _, ir_env = evaluate_graph_ir(graph_ir, inputs_fp32[s_idx:s_idx + 1], return_intermediates=True)
                    for layer in graph_ir.layers:
                        t_ir = graph_ir.tensors[layer.output]
                        q_name = t_ir.onnx_q_name
                        if q_name not in ort_dumps:
                            continue
                        ort_q = ort_dumps[q_name][s_idx, 0]  # strip batch=1
                        ir_q_nhwc = ir_env[layer.output]

                        if ort_q.ndim == 3:
                            # ORT tensor is [C, H, W]; convert to NHWC [H, W, C].
                            ort_q_nhwc = np.ascontiguousarray(ort_q.transpose(1, 2, 0))
                        elif ort_q.ndim == 1 and t_ir.orig_nchw_shape is not None:
                            # Flattened NCHW tensor `[C*H*W]` -> transpose to `[H*W*C]` for comparison with NHWC alias.
                            _, c, h, w = t_ir.orig_nchw_shape
                            ort_q_nhwc = ort_q.reshape(c, h, w).transpose(1, 2, 0).reshape(1, 1, c * h * w)
                        else:
                            ort_q_nhwc = ort_q.reshape(ir_q_nhwc.shape)

                        max_ulp = int(np.max(np.abs(ir_q_nhwc.astype(np.int32) - ort_q_nhwc.astype(np.int32))))
                        self.assertLessEqual(
                            max_ulp, 1,
                            msg=f"[{key}] sample={s_idx} layer={layer.name} ({layer.op_type.name}) max_ulp={max_ulp}",
                        )

                # Verify full golden set top-1 agreement >= 98%.
                ir_logits = np.vstack([
                    evaluate_graph_ir(graph_ir, inputs_fp32[i:i + 1])
                    for i in range(inputs_fp32.shape[0])
                ])
                agreement = float((ir_logits.argmax(axis=1) == ort_logits_golden.argmax(axis=1)).mean())
                self.assertGreaterEqual(agreement, 0.98, msg=f"[{key}] top-1 agreement={agreement}")

    def test_u1_residual_add_avgpool_1x1conv_and_clip(self):
        # Construct a synthetic QDQ graph exercising 1x1 Conv (direct GEMM path), Residual Add,
        # Clip, GlobalAveragePool, and MatMul+Add.
        rng = np.random.default_rng(99)
        in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 4, 4])
        out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6])

        w_conv = rng.integers(-30, 30, size=(16, 16, 1, 1), dtype=np.int8)
        w_mm   = rng.integers(-30, 30, size=(16, 6), dtype=np.int8)
        b_mm   = rng.integers(-100, 100, size=(6,), dtype=np.int32)

        inits = [
            numpy_helper.from_array(np.float32(0.02), "s_in"),
            numpy_helper.from_array(np.int8(-10),     "zp_in"),
            numpy_helper.from_array(w_conv,           "w_conv_q"),
            numpy_helper.from_array(np.full(16, 0.01, dtype=np.float32), "s_wc"),
            numpy_helper.from_array(np.zeros(16, dtype=np.int8),         "zp_wc"),
            numpy_helper.from_array(np.float32(0.025), "s_c1"),
            numpy_helper.from_array(np.int8(-5),       "zp_c1"),
            numpy_helper.from_array(np.float32(-0.5),  "clip_min"),
            numpy_helper.from_array(np.float32(0.5),   "clip_max"),
            numpy_helper.from_array(np.float32(0.03),  "s_add"),
            numpy_helper.from_array(np.int8(0),        "zp_add"),
            numpy_helper.from_array(np.float32(0.03),  "s_gap"),
            numpy_helper.from_array(np.int8(0),        "zp_gap"),
            numpy_helper.from_array(w_mm,              "w_mm_q"),
            numpy_helper.from_array(np.float32(0.015), "s_wmm"),
            numpy_helper.from_array(np.int8(0),        "zp_wmm"),
            numpy_helper.from_array(b_mm,              "b_mm_q"),
            numpy_helper.from_array(np.float32(0.03 * 0.015), "s_bmm"),
            numpy_helper.from_array(np.int32(0),       "zp_bmm"),
            numpy_helper.from_array(np.float32(0.04),  "s_out"),
            numpy_helper.from_array(np.int8(3),        "zp_out"),
        ]
        nodes = [
            helper.make_node("QuantizeLinear",   ["x", "s_in", "zp_in"], ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "s_in", "zp_in"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["w_conv_q", "s_wc", "zp_wc"], ["w_conv_dq"]),
            helper.make_node("Conv",             ["x_dq", "w_conv_dq"], ["c1"], kernel_shape=[1, 1]),
            helper.make_node("Clip",             ["c1", "clip_min", "clip_max"], ["c1_clip"]),
            helper.make_node("QuantizeLinear",   ["c1_clip", "s_c1", "zp_c1"], ["c1_q"]),
            helper.make_node("DequantizeLinear", ["c1_q", "s_c1", "zp_c1"], ["c1_dq"]),
            helper.make_node("Add",              ["x_dq", "c1_dq"], ["add_raw"]),
            helper.make_node("QuantizeLinear",   ["add_raw", "s_add", "zp_add"], ["add_q"]),
            helper.make_node("DequantizeLinear", ["add_q", "s_add", "zp_add"], ["add_dq"]),
            helper.make_node("GlobalAveragePool", ["add_dq"], ["gap_raw"]),
            helper.make_node("QuantizeLinear",   ["gap_raw", "s_gap", "zp_gap"], ["gap_q"]),
            helper.make_node("DequantizeLinear", ["gap_q", "s_gap", "zp_gap"], ["gap_dq"]),
            helper.make_node("Flatten",          ["gap_dq"], ["flat"], axis=1),
            helper.make_node("DequantizeLinear", ["w_mm_q", "s_wmm", "zp_wmm"], ["w_mm_dq"]),
            helper.make_node("DequantizeLinear", ["b_mm_q", "s_bmm", "zp_bmm"], ["b_mm_dq"]),
            helper.make_node("MatMul",           ["flat", "w_mm_dq"], ["mm_raw"]),
            helper.make_node("Add",              ["mm_raw", "b_mm_dq"], ["mm_bias"]),
            helper.make_node("QuantizeLinear",   ["mm_bias", "s_out", "zp_out"], ["y_q"]),
            helper.make_node("DequantizeLinear", ["y_q", "s_out", "zp_out"], ["y"]),
        ]
        model = helper.make_model(
            helper.make_graph(nodes, "synthetic_res_gap", [in_vi], [out_vi], inits),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        onnx_path = os.path.join(self.work_dir, "synthetic_res_gap.onnx")
        onnx.save(model, onnx_path)
        onnx.checker.check_model(onnx_path)

        compiled = compile_onnx_to_package(onnx_path)
        # 1x1 Conv on 4x4 (M=16 == TM=16, K=16 == TK=16) needs NO im2col scratch!
        conv_desc = compiled.lowered.layer_descs[0]
        self.assertEqual(conv_desc.op_type, int(OpType.CONV2D))
        self.assertFalse(bool(conv_desc.flags & int(LayerFlags.IM2COL_NEEDED)))

        x_sample = rng.uniform(-0.8, 0.8, size=(1, 16, 4, 4)).astype(np.float32)
        ort_dumps = _run_ort_with_q_intermediates(onnx_path, x_sample, ["y_q"])
        ort_yq = ort_dumps["y_q"][0, 0]

        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=compiled.lowered.hw_config)
        q_in = quantize_input_nchw_to_nhwc(x_sample, compiled.graph_ir.input_scale, compiled.graph_ir.input_zp)
        emu_yq = emu.run(q_in).reshape(-1)
        max_ulp = int(np.max(np.abs(emu_yq.astype(np.int32) - ort_yq.astype(np.int32))))
        self.assertLessEqual(max_ulp, 1)

    # Unit U2 Tests --------------------------------------------------------------------------------

    def test_u2_weight_packing_roundtrip_and_lanes_invariance(self):
        rng = np.random.default_rng(7)
        w = rng.integers(-127, 128, size=(23, 37), dtype=np.int8)
        w_packed, n_pad, k_pad = pack_weights_nhwc_to_tiles(w, tile_n=16, tile_k=16, simd_k=8)
        self.assertEqual((n_pad, k_pad), (32, 48))
        self.assertEqual(w_packed.shape, (2, 6, 16, 8))

        # Check exact element indexing contract: W_packed[nt, ks, nl, s] == W_padded[nt*TN + nl, ks*SK + s]
        for nt in range(2):
            for ks in range(6):
                for nl in range(16):
                    for s in range(8):
                        n_idx = nt * 16 + nl
                        k_idx = ks * 8 + s
                        expected = w[n_idx, k_idx] if (n_idx < 23 and k_idx < 37) else 0
                        self.assertEqual(int(w_packed[nt, ks, nl, s]), int(expected))

        w_unpacked = unpack_weights_from_tiles(w_packed, n_pad, k_pad, tile_n=16, simd_k=8)
        np.testing.assert_array_equal(w_unpacked[:23, :37], w)
        np.testing.assert_array_equal(w_unpacked[23:, :], 0)
        np.testing.assert_array_equal(w_unpacked[:, 37:], 0)

    def test_u2_alignment_arena_liveness_crc32_and_c_header(self):
        for key in ("mlp_asym", "cnn_asym"):
            with self.subTest(model=key):
                onnx_path = self.models[key]["int8_qdq_onnx_path"]
                pkg_path = os.path.join(self.work_dir, f"{key}.bin")
                hdr_path = os.path.join(self.work_dir, f"{key}_pkg.h")
                meta_path = os.path.join(self.work_dir, f"{key}_meta.json")
                hw_cfg = HardwareConfig()

                compiled = compile_onnx_to_package(
                    onnx_path             = onnx_path,
                    hw_config             = hw_cfg,
                    output_pkg_path       = pkg_path,
                    output_c_header_path  = hdr_path,
                    output_meta_json_path = meta_path,
                )

                # 1. Verify v6 package metadata + 64-byte alignment everywhere.
                hdr = compiled.header
                self.assertEqual(type(hdr).__name__, "PackageMetadata")
                self.assertEqual(hdr.abi_version, int(ps.PKG_V6_ABI_VERSION))
                self.assertEqual(int(hdr.magic), int(ps.PKG_V6_MAGIC))
                self.assertIsNotNone(compiled.plan)
                self.assertIsNotNone(compiled.parsed_package)
                self.assertIs(compiled.v6_package, compiled.parsed_package)
                self.assertEqual(len(compiled.pkg_bytes) % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(hdr.weights_offset % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(hdr.epilogue_offset % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(hdr.arena_bytes % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(hdr.input_offset % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(hdr.output_offset % LITENPU_ALIGN_BYTES, 0)
                self.assertEqual(hdr.hw_geometry, ps.hw_geometry_from_hw_config(hw_cfg))
                self.assertEqual(hdr.num_layers, len(compiled.plan.steps))
                self.assertEqual(hdr.num_io_bindings, len(hdr.io_records))

                for desc in compiled.lowered.layer_descs:
                    self.assertEqual(desc.in_arena_off % LITENPU_ALIGN_BYTES, 0)
                    self.assertEqual(desc.out_arena_off % LITENPU_ALIGN_BYTES, 0)
                    self.assertEqual(desc.in2_arena_off % LITENPU_ALIGN_BYTES, 0)
                    self.assertEqual(desc.weight_pkg_off % LITENPU_ALIGN_BYTES, 0)
                    self.assertEqual(desc.epilogue_pkg_off % LITENPU_ALIGN_BYTES, 0)

                parsed = parse_package(compiled.pkg_bytes, hw_config=hw_cfg)
                self.assertIsInstance(parsed, ps.ParsedPackage)
                self.assertEqual(parsed.header, compiled.parsed_package.header)
                self.assertEqual(parsed.plan_header, compiled.parsed_package.plan_header)
                self.assertEqual(parsed.constants, compiled.parsed_package.constants)
                self.assertEqual(parsed.templates, compiled.parsed_package.templates)
                self.assertEqual(parsed.header.total_size, len(compiled.pkg_bytes))
                for entry in parsed.section_entries:
                    self.assertEqual(int(entry.offset) % int(entry.alignment), 0)
                constants_hdr = pp.unpack_constants_header(parsed.constants)
                self.assertEqual(parsed.constants[:4], b"LCP2")
                self.assertEqual(constants_hdr.version, int(pp.CONSTANTS_VERSION))
                self.assertEqual(constants_hdr.total_size, len(parsed.constants))
                for name in pp.CONSTANTS_REGION_NAMES:
                    self.assertEqual(int(getattr(constants_hdr, f"{name}_offset")) % LITENPU_ALIGN_BYTES, 0)
                    self.assertEqual(int(getattr(constants_hdr, f"{name}_size")) % LITENPU_ALIGN_BYTES, 0)
                regions = pp.split_constants_regions(parsed.constants)
                self.assertEqual(regions["weights"], compiled.lowered.weights_blob)
                self.assertEqual(regions["epilogue"], compiled.lowered.epilogue_blob)
                self.assertEqual(
                    tuple(pp.unpack_v6_io_records(regions["io_records"])),
                    tuple(hdr.io_records),
                )

                # 2. Verify liveness non-overlap across all execution steps.
                plan = compiled.lowered.arena_plan
                unique_roots = {}
                for alloc in plan.values():
                    unique_roots.setdefault((alloc.offset, alloc.size_bytes, alloc.first_step, alloc.last_step), alloc)
                root_list = list(unique_roots.values())
                for i in range(len(root_list)):
                    a = root_list[i]
                    self.assertLessEqual(a.offset + a.size_bytes, hdr.arena_bytes)
                    if compiled.lowered.scratch_bytes > 0:
                        self.assertLessEqual(a.offset + a.size_bytes, compiled.lowered.scratch_offset)
                    for j in range(i + 1, len(root_list)):
                        b = root_list[j]
                        time_overlap = not (a.last_step < b.first_step or b.last_step < a.first_step)
                        if time_overlap:
                            mem_overlap = not (
                                (a.offset + a.size_bytes) <= b.offset or
                                (b.offset + b.size_bytes) <= a.offset
                            )
                            self.assertFalse(mem_overlap, msg=f"Overlapping live buffers: {a} vs {b}")

                # 3. Verify CRC32 pass and corrupt-byte rejection.
                corrupted = bytearray(compiled.pkg_bytes)
                corrupted[-17] ^= 0x5A
                with self.assertRaisesRegex(ValueError, "CRC32 mismatch"):
                    parse_package(bytes(corrupted))
                with self.assertRaises(ps.PlanValidationError):
                    parse_package(bytes(corrupted))

                # 4. Verify C99 header compiles cleanly with GCC; raw v6 array matches binary byte-for-byte.
                header_text = Path(hdr_path).read_text(encoding="utf-8")
                self.assertIn("LITENPU_MODEL_PKG_ABI_VERSION", header_text)
                self.assertIn("static const uint8_t litenpu_model_pkg[", header_text)
                self.assertNotIn("litenpu_pkg_header_t", header_text)
                self.assertNotIn("LayerDesc", header_text)
                gcc = shutil.which("gcc")
                if gcc is not None:
                    c_src = os.path.join(self.work_dir, f"{key}_v6_header_check.c")
                    c_exe = os.path.join(self.work_dir, f"{key}_verify")
                    with open(c_src, "w", encoding="utf-8") as f:
                        f.write(
                            "#include <stdint.h>\n"
                            "#include <stdio.h>\n"
                            "#include MODEL_HDR_FILE\n"
                            "int main(void) {\n"
                            "    if (sizeof(litenpu_model_pkg) != LITENPU_MODEL_PKG_LEN) return 1;\n"
                            "    if (LITENPU_MODEL_PKG_LEN != EXPECTED_LEN) return 2;\n"
                            "    if (LITENPU_MODEL_PKG_ABI_VERSION != 6u) return 3;\n"
                            "    if (LITENPU_MODEL_PKG_MAGIC != EXPECTED_MAGIC) return 4;\n"
                            "    if ((((uintptr_t)litenpu_model_pkg) & 63u) != 0u) return 5;\n"
                            "    if (fwrite(litenpu_model_pkg, 1, sizeof(litenpu_model_pkg), stdout) != sizeof(litenpu_model_pkg)) return 6;\n"
                            "    return 0;\n"
                            "}\n"
                        )
                    subprocess.run(
                        [
                            gcc,
                            "-std=c11", "-O2", "-Wall", "-Werror",
                            f"-I{self.work_dir}",
                            f'-DMODEL_HDR_FILE="{os.path.basename(hdr_path)}"',
                            f"-DEXPECTED_LEN={len(compiled.pkg_bytes)}u",
                            f"-DEXPECTED_MAGIC=0x{int(ps.PKG_V6_MAGIC):08x}u",
                            c_src,
                            "-o", c_exe,
                        ],
                        check=True,
                    )
                    proc = subprocess.run([c_exe], check=True, capture_output=True)
                    self.assertEqual(proc.stdout, compiled.pkg_bytes)

                meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
                self.assertEqual(meta["abi_version"], int(ps.PKG_V6_ABI_VERSION))
                self.assertEqual(meta["pkg_bytes"], len(compiled.pkg_bytes))
                self.assertEqual(_iter_ratio_keys(meta), [])

    def test_u2_cli_entrypoint(self):
        onnx_path = self.models["mlp_asym"]["int8_qdq_onnx_path"]
        out_pkg = os.path.join(self.work_dir, "cli_mlp.bin")
        out_hdr = os.path.join(self.work_dir, "cli_mlp.h")
        out_meta = os.path.join(self.work_dir, "cli_mlp.json")
        rc = cli_main([
            "--model", onnx_path,
            "--output", out_pkg,
            "--c-header", out_hdr,
            "--meta-json", out_meta,
            "--quiet",
        ])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(out_pkg))
        self.assertTrue(os.path.isfile(out_hdr))
        parsed = parse_package(Path(out_pkg).read_bytes())
        self.assertEqual(parsed.header.abi_version, int(ps.PKG_V6_ABI_VERSION))
        with open(out_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["abi_version"], int(ps.PKG_V6_ABI_VERSION))
        self.assertEqual(meta["pkg_bytes"], os.path.getsize(out_pkg))
        self.assertEqual(_iter_ratio_keys(meta), [])
        hdr_text = Path(out_hdr).read_text(encoding="utf-8")
        self.assertIn("LITENPU_MODEL_PKG_ABI_VERSION", hdr_text)
        self.assertIn("LITENPU_MODEL_PKG_MAGIC", hdr_text)

    # Unit U3 Tests --------------------------------------------------------------------------------

    def test_u3_golden_tile_emulator_bit_exact_with_u1_and_matches_ort(self):
        for key, rep in self.models.items():
            with self.subTest(model=key):
                compiled = compile_onnx_to_package(rep["int8_qdq_onnx_path"])
                pkg_only_bytes = bytes(compiled.pkg_bytes)

                # Instantiate GoldenTileEmulator strictly from `pkg_bytes` (zero ONNX/GraphIR access).
                emu = GoldenTileEmulator(pkg_only_bytes, hw_config=compiled.lowered.hw_config)

                golden = np.load(rep["golden_npz_path"])
                inputs_fp32 = golden["inputs_fp32"]
                ort_logits = golden["logits_qdq"]

                emu_logits_all = []
                for i in range(inputs_fp32.shape[0]):
                    x_sample = inputs_fp32[i:i + 1]
                    u1_logits = evaluate_graph_ir(compiled.graph_ir, x_sample).reshape(-1)

                    q_in = quantize_input_nchw_to_nhwc(
                        x_sample,
                        compiled.graph_ir.input_scale,
                        compiled.graph_ir.input_zp,
                    )
                    q_out = emu.run(q_in).reshape(-1)
                    u3_logits = dequantize_output(
                        q_out,
                        compiled.graph_ir.output_scale,
                        compiled.graph_ir.output_zp,
                    )

                    # U3 MUST be 100% bit-exact (0 ULP) with U1!
                    np.testing.assert_array_equal(u3_logits, u1_logits)
                    emu_logits_all.append(u3_logits)

                emu_logits_mat = np.stack(emu_logits_all, axis=0)
                top1_agree = float((emu_logits_mat.argmax(axis=1) == ort_logits.argmax(axis=1)).mean())
                self.assertGreaterEqual(top1_agree, 0.98, msg=f"[{key}] U3 vs ORT top1={top1_agree}")

                # Check quantized output ULP diff vs ORT <= 1 ULP.
                ort_q_approx = np.clip(
                    np.rint(ort_logits / compiled.graph_ir.output_scale) + compiled.graph_ir.output_zp,
                    -128,
                    127,
                ).astype(np.int32)
                u3_q_approx = np.clip(
                    np.rint(emu_logits_mat / compiled.graph_ir.output_scale) + compiled.graph_ir.output_zp,
                    -128,
                    127,
                ).astype(np.int32)
                self.assertLessEqual(int(np.max(np.abs(u3_q_approx - ort_q_approx))), 1)

    def test_u3_export_golden_tile_vectors_and_multi_k_chunk_accumulation(self):
        rep = self.models["cnn_asym"]
        compiled = compile_onnx_to_package(rep["int8_qdq_onnx_path"])
        golden = np.load(rep["golden_npz_path"])
        q_in = quantize_input_nchw_to_nhwc(
            golden["inputs_fp32"][0:1],
            compiled.graph_ir.input_scale,
            compiled.graph_ir.input_zp,
        )

        # Export tile vectors from CNN Conv2 (Conv 8->16, 3x3, K=72 -> k_padded=80 or 144).
        conv2_idx = next(
            i for i, d in enumerate(compiled.lowered.layer_descs)
            if d.op_type == int(OpType.CONV2D) and d.out_c == 16
        )
        vec = export_golden_tile_vectors(compiled.pkg_bytes, q_in, layer_idx=conv2_idx, m_tile=1, n_tile=0)
        k_pad_c2 = vec["k_padded"]
        self.assertEqual(vec["act_tile_i8"].shape, (16, k_pad_c2))
        self.assertEqual(vec["weight_tile_packed_i8"].shape, (k_pad_c2 // 8, 16, 8))
        self.assertEqual(len(vec["epilogue_bytes"]), 16 * 12)
        self.assertEqual(vec["acc_i32"].shape, (16, 16))
        self.assertEqual(vec["out_tile_i8"].shape, (16, 16))

        # Verify Multi-K-Chunk partial-sum accumulation (`accum_init` / `accum_out`) matches 0-ULP!
        act_full = vec["act_tile_i8"]
        w_full = vec["weight_tile_packed_i8"]
        partial_acc, partial_out = emulate_single_tile(
            act_rows_i8           = act_full[:, :48],
            weight_tile_packed_i8 = w_full[:6],
            epilogue_bytes        = vec["epilogue_bytes"],
            tile_m                = 16,
            tile_n                = 16,
            simd_k                = 8,
            per_channel           = vec["per_channel"],
            out_zp                = vec["out_zp"],
            clamp_min             = vec["clamp_min"],
            clamp_max             = vec["clamp_max"],
            accum_init            = True,
            accum_out             = False,
        )
        self.assertIsNone(partial_out)

        final_acc, final_out = emulate_single_tile(
            act_rows_i8           = act_full[:, 48:],
            weight_tile_packed_i8 = w_full[6:],
            epilogue_bytes        = vec["epilogue_bytes"],
            tile_m                = 16,
            tile_n                = 16,
            simd_k                = 8,
            per_channel           = vec["per_channel"],
            out_zp                = vec["out_zp"],
            clamp_min             = vec["clamp_min"],
            clamp_max             = vec["clamp_max"],
            accum_init            = False,
            accum_out             = True,
            prev_acc_i32          = partial_acc,
        )
        np.testing.assert_array_equal(final_acc, vec["acc_i32"])
        np.testing.assert_array_equal(final_out, vec["out_tile_i8"])


if __name__ == "__main__":
    unittest.main()
