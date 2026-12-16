#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP4 tests: compiler diagnostics builder, padded-op stats, constraints, capability helpers."""

from __future__ import annotations

import json
import sys
import types
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    QuantScheme,
    align_up,
    get_build_dir,
)
from litenpu.compiler import capabilities, geometry, lowering_passes
from litenpu.compiler.compiler_diagnostics import (
    ConstraintRecord,
    StrictHWError,
    build_compile_diagnostics,
    build_constraint_records,
    build_constraints_summary,
    compute_padded_op_stats,
    derive_padded_op_ratios,
    diagnostics_to_json,
    strict_hw_violations,
    write_diagnostics_json,
)
from litenpu.compiler.diagnostics import (
    CompileDiagnostics,
    ExecutionClass,
    LayerDiagnostic,
    SCHEMA_VERSION,
    validate_diagnostics,
)
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler.lowering import lower_graph_ir_with_diagnostics


_DERIVED_RATIO_KEYS = frozenset({
    "effective_ratio", "padded_ratio", "padding_ratio", "padded_to_effective_ratio",
    "effective_row_ratio", "nk_padded_ratio", "raw_onnx_ratio", "padded_to_effective_ratio",
    "ratio", "ratios", "padding_factor",
})


def _ratio_keys_in(obj, prefix=""):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if str(k).lower() in _DERIVED_RATIO_KEYS or str(k).lower().endswith("_ratio"):
                found.append(path)
            found.extend(_ratio_keys_in(v, path))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_ratio_keys_in(v, f"{prefix}[{i}]"))
    return found


def _load_harness_models():
    """Load `test.harness.models` without executing unrelated package initializers."""
    try:
        from test.harness import models as hm  # type: ignore
        return hm
    except Exception:
        pass
    stubs = (
        ("litenpu.bench", _REPO_ROOT / "bench"),
        ("litenpu.bench.fixtures", _REPO_ROOT / "bench" / "fixtures"),
        ("litenpu.bench.fixtures.mnist", _REPO_ROOT / "bench" / "fixtures" / "mnist"),
        ("test.harness", _REPO_ROOT / "test" / "harness"),
    )
    original = {name: sys.modules.get(name) for name, _path in stubs}
    for name, path in stubs:
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(path)]
            sys.modules[name] = pkg
    mod_name = "test.harness.models"
    spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / "test" / "harness" / "models.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load test.harness.models")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        prefixes = tuple(name for name, _path in stubs)
        for key in list(sys.modules):
            if key == mod_name:
                continue
            if any(key == pfx or key.startswith(pfx + ".") for pfx in prefixes):
                if key in original and original[key] is not None:
                    sys.modules[key] = original[key]
                else:
                    sys.modules.pop(key, None)
        if "test.harness.models" not in original:
            sys.modules.pop(mod_name, None)
    return mod


def _linear_arrays(out_c: int, seed: int = 0):
    n = out_c
    return dict(
        w_zp_s8=np.zeros((n,), dtype=np.int8),
        w_zp_raw=np.zeros((n,), dtype=np.uint8),
        raw_bias_i32=np.zeros((n,), dtype=np.int32),
        effective_bias_i32=np.zeros((n,), dtype=np.int32),
        mult_i32=np.full((n,), 1 << 30, dtype=np.int32),
        rshift_u8=np.full((n,), 30, dtype=np.uint8),
    )


def _gemm_graph(*, k: int = 24, n: int = 12, hidden: int = 24, in_zp: int = -4, name: str = "gemm_graph") -> GraphIR:
    rng = np.random.default_rng(k * 100 + n)
    tensors = {
        "X": TensorIR(
            name="X", shape_nhwc=(1, 1, k), dtype=DType.INT8,
            scale=np.array(0.1, dtype=np.float32), zero_point=in_zp,
            logical_shape=(1, k),
        ),
    }
    layers = []
    prev_name, prev_c, prev_zp = "X", k, in_zp
    dims = [hidden, n] if hidden > 0 else [n]
    for idx, out_c in enumerate(dims):
        out_name = "Y" if idx == len(dims) - 1 else f"H{idx}"
        tensors[out_name] = TensorIR(
            name=out_name, shape_nhwc=(1, 1, out_c), dtype=DType.INT8,
            scale=np.array(0.1, dtype=np.float32), zero_point=0,
            logical_shape=(1, out_c),
        )
        w = rng.integers(-6, 6, size=(out_c, prev_c), dtype=np.int8)
        layers.append(LayerIR(
            name=f"gemm_{idx}", op_type=OpType.GEMM, inputs=[prev_name], output=out_name,
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_CHANNEL_SYM,
            in_h=1, in_w=1, in_c=prev_c, out_h=1, out_w=1, out_c=out_c,
            in_zp=prev_zp, out_zp=0, in1_scale=0.1, out_scale=0.1,
            weights_nhwc_i8=w, **_linear_arrays(out_c, idx + 1),
        ))
        prev_name, prev_c, prev_zp = out_name, out_c, 0
    return GraphIR(
        name=name, tensors=tensors, layers=layers,
        input_name="X", output_name=prev_name,
        input_nchw_shape=(1, k), output_onnx_shape=(1, n),
        input_scale=0.1, input_zp=in_zp, output_scale=0.1, output_zp=0,
        input_dtype=DType.INT8, output_dtype=DType.INT8,
        input_names=["X"], output_names=[prev_name],
        onnx_input_names=["X"], onnx_output_names=[prev_name],
        input_onnx_shapes=[(1, k)], output_onnx_shapes=[(1, n)],
        input_is_float=True, output_is_float=True,
    )


def _lut_graph() -> GraphIR:
    def _t(name: str, zp: int) -> TensorIR:
        return TensorIR(
            name=name, shape_nhwc=(2, 2, 4), dtype=DType.INT8,
            scale=np.array(0.05, dtype=np.float32), zero_point=zp,
            logical_shape=(1, 4, 2, 2),
        )
    layer = LayerIR(
        name="lut0", op_type=OpType.LUT_ACT, inputs=["X"], output="Y",
        in_dtype=DType.INT8, out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
        in_h=2, in_w=2, in_c=4, out_h=2, out_w=2, out_c=4,
        in_zp=0, out_zp=0, in1_scale=0.05, out_scale=0.05,
        lut_bytes=bytes(range(256)),
    )
    return GraphIR(
        name="lut_graph", tensors={"X": _t("X", 0), "Y": _t("Y", 0)}, layers=[layer],
        input_name="X", output_name="Y",
        input_nchw_shape=(1, 4, 2, 2), output_onnx_shape=(1, 4, 2, 2),
        input_scale=0.05, input_zp=0, output_scale=0.05, output_zp=0,
        input_dtype=DType.INT8, output_dtype=DType.INT8,
        input_names=["X"], output_names=["Y"],
        onnx_input_names=["X"], onnx_output_names=["Y"],
        input_onnx_shapes=[(1, 4, 2, 2)], output_onnx_shapes=[(1, 4, 2, 2)],
        input_is_float=True, output_is_float=True,
    )


def _swap_mid_graph(in_c: int = 8, in_w: int = 4) -> GraphIR:
    def _t(name: str) -> TensorIR:
        return TensorIR(
            name=name, shape_nhwc=(2, in_w, in_c), dtype=DType.INT8,
            scale=np.array(0.05, dtype=np.float32), zero_point=0,
            logical_shape=(1, 2, in_w, in_c),
        )
    from litenpu.common import TRANSPOSE_SUBOP_SWAP_MID
    layer = LayerIR(
        name="swap", op_type=OpType.TRANSPOSE_2D, inputs=["X"], output="Y",
        in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
        quant_scheme=QuantScheme.PER_TENSOR_AFFINE,
        in_h=2, in_w=in_w, in_c=in_c, out_h=2, out_w=in_w, out_c=in_c,
        transpose_subop=int(TRANSPOSE_SUBOP_SWAP_MID), batch_count=1,
        in_zp=0, out_zp=0, in1_scale=0.05, out_scale=0.05,
    )
    return GraphIR(
        name="swap_graph", tensors={"X": _t("X"), "Y": _t("Y")}, layers=[layer],
        input_name="X", output_name="Y",
        input_nchw_shape=(1, in_c, 2, in_w), output_onnx_shape=(1, in_c, 2, in_w),
        input_scale=0.05, input_zp=0, output_scale=0.05, output_zp=0,
        input_dtype=DType.INT8, output_dtype=DType.INT8,
        input_names=["X"], output_names=["Y"],
        onnx_input_names=["X"], onnx_output_names=["Y"],
        input_onnx_shapes=[(1, in_c, 2, in_w)], output_onnx_shapes=[(1, in_c, 2, in_w)],
        input_is_float=True, output_is_float=True,
    )


class CompilerDiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P4", "WP4", "test_compiler_diagnostics")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.hm = _load_harness_models()
        cls.catalog = cls.hm.get_model_catalog()
        cls.odd_m1_path = cls.work / "micro_gemm_odd_m1.onnx"
        onnx.save(cls.catalog["micro_gemm_odd_m1"].build_fn(cls.work), cls.odd_m1_path)
        cls.pointwise_path = cls.work / "micro_pointwise_dma_odd.onnx"
        onnx.save(cls.catalog["micro_pointwise_dma_odd"].build_fn(cls.work), cls.pointwise_path)
        cls.w4_path = cls.work / "micro_w4_group.onnx"
        onnx.save(
            cls.hm.build_parametric_gemm_onnx(
                m_rows=1, k_cols=48, n_cols=32, hidden_dim=0,
                w_bits=4, group_size=16, seed=77,
            ),
            cls.w4_path,
        )

    def test_schema_roundtrip_determinism_and_ratio_rejection(self):
        graph = extract_onnx_qdq_graph(str(self.odd_m1_path))
        cfg = HardwareConfig(features=HWFeature.CNN)
        lowered, _pass_diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        diag = build_compile_diagnostics(graph, lowered, cfg)
        self.assertEqual(diag.schema_version, SCHEMA_VERSION)
        data = diag.to_dict()
        self.assertEqual(validate_diagnostics(data).to_dict(), data)
        self.assertEqual(CompileDiagnostics.from_dict(data).to_dict(), data)
        text = diag.to_json()
        self.assertEqual(json.loads(text), data)
        self.assertEqual(diag.to_json(), text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
        self.assertEqual(diagnostics_to_json(diag), text)
        self.assertEqual(_ratio_keys_in(data), [])
        self.assertNotIn("effective_ratio", text)
        self.assertNotIn("padded_ratio", text)

        # Builder determinism on repeated compilation.
        lowered2, _ = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        diag2 = build_compile_diagnostics(graph, lowered2, cfg)
        self.assertEqual(diag.to_json(), diag2.to_json())

        # Derived ratio keys are never serialized and are rejected on load at any depth.
        for mutated in (
            {**data, "effective_ratio": 0.5},
            {**data, "padded_ratio": 1.0},
            {**data, "padding_ratio": 1.0},
            {**data, "padded_to_effective_ratio": 1.0},
            {**data, "layers": [{**data["layers"][0], "padded_ratio": 1.0}]},
            {**data, "padded_op_stats": {**data["padded_op_stats"], "logical_ratio": 1.0}},
            {**data, "constraints": {**data["constraints"], "raw_onnx_ratio": 1.0}},
        ):
            with self.subTest(mutated=sorted(mutated.keys())):
                with self.assertRaises(ValueError):
                    CompileDiagnostics.from_dict(mutated)
        with self.assertRaises(ValueError) as cm:
            LayerDiagnostic.from_dict({**data["layers"][0], "effective_ratio": 1.0})
        self.assertIn("Computed", str(cm.exception))

        # In-memory ratio helper exists but is not embedded in serialized diagnostics.
        ratios = derive_padded_op_ratios(data["padded_op_stats"])
        self.assertIn("padded_ratio", ratios)
        self.assertNotIn("ratios", json.loads(text))

        # Default schema-v1 objects keep the exact legacy serialized key set.
        plain_layer = LayerDiagnostic("plain", layer_index=0, op_type=OpType.GEMM)
        self.assertEqual(set(plain_layer.to_dict()), {
            "layer_index", "layer_name", "op_type", "exec_class", "reason_code",
            "reason", "fallback_reason", "logical_ops", "effective_ops", "padded_ops",
            "steps", "hw_submissions", "pure_hw_single_seg",
        })
        plain_cd = CompileDiagnostics.from_layers([plain_layer], graph_name="plain")
        self.assertEqual(set(plain_cd.to_dict()), {
            "schema_version", "graph_name", "pure_hw_single_seg", "layers",
        })

        # write_diagnostics_json writes deterministic validated JSON under relative build dir.
        out = write_diagnostics_json(diag, self.work / "diag_roundtrip.json")
        out2 = write_diagnostics_json(diag2, self.work / "diag_roundtrip_2.json")
        self.assertEqual(Path(out).read_bytes(), Path(out2).read_bytes())
        loaded = json.loads(Path(out).read_text(encoding="utf-8"))
        self.assertEqual(validate_diagnostics(loaded).to_dict(), data)

    def test_pure_hw_and_fallback_classification_strict_vs_nonstrict(self):
        graph = extract_onnx_qdq_graph(str(self.odd_m1_path))
        cfg = HardwareConfig(features=HWFeature.CNN)
        lowered, pass_diags = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        diag = build_compile_diagnostics(graph, lowered, cfg, strict_hw=True)
        self.assertTrue(diag.pure_hw_single_seg)
        self.assertEqual(diag.strict_hw_violations, [])
        self.assertEqual(strict_hw_violations(diag), [])
        for layer in diag.layers:
            self.assertEqual(layer.exec_class, ExecutionClass.PURE_HW.value)
            self.assertEqual(layer.reason_code, "hw_accelerated")
            self.assertIsNone(layer.fallback_reason)
            self.assertEqual(layer.steps, 1)
            self.assertEqual(layer.hw_submissions, 1)
            self.assertTrue(layer.pure_hw_single_seg)
        self.assertIn("entry_binding", diag.pass_diagnostics["passes"][0]["pass"])
        self.assertIn("fallback_diagnostics", [p["pass"] for p in diag.pass_diagnostics["passes"]])
        self.assertEqual(diag.constraints["metadata_only"], True)
        self.assertEqual(diag.constraints["feature_claims"], {"h1": False, "h2": False, "h3": False})

        # Missing-feature CPU fallback: non-strict compiles with explicit diagnosis; strict rejects.
        lut_graph = _lut_graph()
        cfg_core = HardwareConfig(features=HWFeature.CORE_BASE)
        lut_lowered, _ = lower_graph_ir_with_diagnostics(lut_graph, hw_config=cfg_core)
        lut_diag = build_compile_diagnostics(lut_graph, lut_lowered, cfg_core)
        self.assertFalse(lut_diag.pure_hw_single_seg)
        layer = lut_diag.layers[0]
        self.assertEqual(layer.exec_class, ExecutionClass.CPU_FALLBACK.value)
        self.assertEqual(layer.reason_code, "missing_hw_feature:POINTWISE")
        self.assertTrue(layer.reason)
        self.assertEqual(layer.fallback_reason, "missing_hw_feature:POINTWISE")
        self.assertEqual(layer.hw_submissions, 0)
        self.assertFalse(layer.pure_hw_single_seg)
        self.assertEqual(strict_hw_violations(lut_diag)[0]["structured_code"], "HW_CAPS_MISMATCH")
        with self.assertRaises(StrictHWError) as cm:
            build_compile_diagnostics(lut_graph, lut_lowered, cfg_core, strict_hw=True)
        err = cm.exception
        self.assertEqual(err.code, "HW_CAPS_MISMATCH")
        self.assertEqual(err.reason_code, "missing_hw_feature:POINTWISE")
        rejected = err.diagnostics.to_dict()
        self.assertEqual(rejected["strict_hw_violations"][0]["reason_code"], "missing_hw_feature:POINTWISE")
        validate_diagnostics(rejected)

        # Geometry-constraint CPU fallback on SWAP_MID sub-DMA-word rows (unmet predicate, features present).
        swap_graph = _swap_mid_graph(in_c=8, in_w=4)
        cfg_cnn = HardwareConfig(features=HWFeature.CNN)
        swap_lowered, _ = lower_graph_ir_with_diagnostics(swap_graph, hw_config=cfg_cnn)
        swap_diag = build_compile_diagnostics(swap_graph, swap_lowered, cfg_cnn)
        swap_layer = swap_diag.layers[0]
        self.assertEqual(swap_layer.exec_class, ExecutionClass.CPU_FALLBACK.value)
        self.assertIn("TRANSPOSE_2D", swap_layer.reason_code)
        self.assertIsNotNone(swap_layer.fallback_reason)
        self.assertIn("MF05_SWAP_MID_PARTIAL_WORD", swap_diag.constraints["counts"])

        # CORE_BASE multi-branch pointwise model has hybrid/CPU-fallback layers in non-strict mode.
        pw_graph = extract_onnx_qdq_graph(str(self.pointwise_path))
        pw_lowered, _ = lower_graph_ir_with_diagnostics(pw_graph, hw_config=cfg_core)
        pw_diag = build_compile_diagnostics(pw_graph, pw_lowered, cfg_core)
        self.assertFalse(pw_diag.pure_hw_single_seg)
        self.assertEqual(pw_diag.pure_hw_layers + pw_diag.hybrid_layers + pw_diag.cpu_fallback_layers, len(pw_diag.layers))
        self.assertGreater(pw_diag.fallback_layers, 0)
        for layer in pw_diag.layers:
            if layer.exec_class != ExecutionClass.PURE_HW.value:
                self.assertTrue(layer.reason_code)
                self.assertTrue(layer.reason)
                self.assertIsNotNone(layer.fallback_reason)
        with self.assertRaises(StrictHWError) as cm:
            build_compile_diagnostics(pw_graph, pw_lowered, cfg_core, strict_hw=True)
        self.assertNotEqual(cm.exception.code, "")
        self.assertTrue(cm.exception.violations)
        reasons = {v["reason_code"] for v in cm.exception.violations}
        self.assertIn("missing_hw_feature:POINTWISE", reasons)

    def test_padded_op_stats_logical_effective_nk_raw_counts(self):
        graph = extract_onnx_qdq_graph(str(self.odd_m1_path))
        cfg = HardwareConfig(features=HWFeature.CNN)
        lowered, _ = lower_graph_ir_with_diagnostics(graph, hw_config=cfg)
        stats = compute_padded_op_stats(graph, lowered, cfg)
        self.assertEqual(_ratio_keys_in(stats), [])
        self.assertTrue(stats["counts_only"])
        self.assertEqual(len(stats["layers"]), len(lowered.effective_layers))
        self.assertEqual(len(stats["raw_onnx_layers"]), len(graph.layers))
        totals = {k: sum(int(r[k]) for r in stats["layers"]) for k in (
            "logical_macs", "logical_ops", "effective_row_macs", "effective_row_ops",
            "nk_padded_macs", "nk_padded_ops", "padded_macs", "padded_ops",
        )}
        for key, value in totals.items():
            self.assertEqual(stats[key], value, key)
        self.assertEqual(stats["raw_onnx_ops"], sum(r["raw_onnx_ops"] for r in stats["raw_onnx_layers"]))
        self.assertEqual(stats["raw_onnx_macs"], sum(r["raw_onnx_macs"] for r in stats["raw_onnx_layers"]))

        # M=1 decode GEMM: effective rows = 1 vs tile-padded rows = 16; N-K padded isolates tails.
        first = stats["layers"][0]
        self.assertEqual(first["m_logical"], 1)
        self.assertEqual(first["m_effective"], 1)
        self.assertEqual(first["m_padded"], 16)
        self.assertEqual(first["logical_ops"], first["effective_row_ops"])
        self.assertLess(first["effective_row_ops"], first["nk_padded_ops"])
        self.assertLess(first["nk_padded_ops"], first["padded_ops"])
        self.assertGreater(stats["padded_ops"], stats["nk_padded_ops"])
        self.assertGreater(stats["nk_padded_ops"], stats["effective_row_ops"])

        diag = build_compile_diagnostics(graph, lowered, cfg)
        self.assertEqual(diag.padded_op_stats, stats)
        for layer, rec in zip(diag.layers, stats["layers"]):
            self.assertEqual(layer.logical_ops, rec["logical_ops"])
            self.assertEqual(layer.effective_ops, rec["effective_row_ops"])
            self.assertEqual(layer.padded_ops, rec["padded_ops"])
            self.assertEqual(layer.nk_padded_ops, rec["nk_padded_ops"])
            self.assertEqual(layer.raw_onnx_ops, rec["raw_onnx_ops"])
            self.assertIsNotNone(layer.source_op_index)

        # Catalog proxy with entry prepack/fusion: raw ONNX differs from lowered logical counts.
        pw_graph = extract_onnx_qdq_graph(str(self.pointwise_path))
        pw_lowered, _ = lower_graph_ir_with_diagnostics(pw_graph, hw_config=cfg)
        pw_stats = compute_padded_op_stats(pw_graph, pw_lowered, cfg)
        self.assertGreater(pw_stats["raw_onnx_ops"], 0)
        self.assertGreater(pw_stats["logical_ops"], 0)
        self.assertNotEqual(pw_stats["raw_onnx_ops"], pw_stats["logical_ops"])
        self.assertGreater(pw_stats["padded_ops"], pw_stats["effective_row_ops"])
        ratios = derive_padded_op_ratios(pw_stats)
        self.assertNotIn("_ratio", json.dumps(pw_stats))

    def test_constraint_metadata_codes_and_capability_validation(self):
        # W4 group model triggers MF-09/MF-10/MF-12 metadata-only constraints.
        w4_graph = extract_onnx_qdq_graph(str(self.w4_path))
        cfg_full = HardwareConfig(features=HWFeature.FULL)
        w4_lowered, _ = lower_graph_ir_with_diagnostics(w4_graph, hw_config=cfg_full)
        w4_diag = build_compile_diagnostics(w4_graph, w4_lowered, cfg_full)
        counts = w4_diag.constraints["counts"]
        for code in (
            "MF09_TILE_TAIL_PADDING",
            "MF10_W4_SMALL_M_TILE_PADDING",
            "MF12_W4_GROUP_HEADER_OVERHEAD",
            "PLAN_METADATA_ONLY_H1_H3",
        ):
            self.assertIn(code, counts)
            self.assertGreaterEqual(counts[code], 1)
        records = w4_diag.constraints["records"]
        for rec in records:
            self.assertTrue(rec["metadata_only"])
            self.assertIsInstance(rec, dict)
        plan_rec = next(r for r in records if r["code"] == "PLAN_METADATA_ONLY_H1_H3")
        self.assertEqual(plan_rec["details"]["h1_claimed"], "0")
        self.assertEqual(plan_rec["details"]["h2_claimed"], "0")
        self.assertEqual(plan_rec["details"]["h3_claimed"], "0")

        # Pointwise proxy triggers MF-06 partial-word DMA and NormReduce metadata constraint.
        pw_graph = extract_onnx_qdq_graph(str(self.pointwise_path))
        cfg_cnn = HardwareConfig(features=HWFeature.CNN)
        pw_lowered, _ = lower_graph_ir_with_diagnostics(pw_graph, hw_config=cfg_cnn)
        pw_summary = build_constraints_summary(pw_graph, pw_lowered, cfg_cnn)
        mf06_codes = [c for c in pw_summary["counts"] if c.startswith("MF06_")]
        self.assertTrue(any("CONCAT" in c for c in mf06_codes), mf06_codes)
        self.assertTrue(any("SLICE" in c for c in mf06_codes), mf06_codes)
        self.assertTrue(any("PAD" in c for c in mf06_codes), mf06_codes)
        self.assertIn("NORM_REDUCE_CONSTRAINT", pw_summary["counts"])
        self.assertEqual(pw_summary["feature_claims"], {"h1": False, "h2": False, "h3": False})
        self.assertEqual(_ratio_keys_in(pw_summary), [])

        # MF-04 record for group_size < tile_k (metadata-only; compile-time validation rejects).
        w4_layer = w4_graph.layers[0]
        import dataclasses
        lowered_mf04 = dataclasses.replace(
            w4_lowered,
            effective_layers=tuple(dataclasses.replace(ly, group_size=16) for ly in w4_lowered.effective_layers),
        )
        cfg_tk32 = HardwareConfig(features=HWFeature.FULL, tile_k=32, simd_k=8)
        recs = build_constraint_records(w4_graph, lowered_mf04, cfg_tk32)
        self.assertTrue(any(r.code == "MF04_GROUP_SIZE_TILE_K" for r in recs))
        self.assertTrue(all(isinstance(r, ConstraintRecord) and r.metadata_only for r in recs))

        # Structured capability validation helpers and reason codes.
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_operator_features(OpType.ELEMWISE_ADD, HWFeature.CORE_BASE)
        self.assertEqual(cm.exception.code, "HW_CAPS_MISMATCH")
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_operator_features(OpType.ARGMAX, HWFeature.FULL)
        self.assertEqual(cm.exception.code, "UNSUPPORTED_OP")
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_operator_features(OpType.GEMM, HWFeature.FULL, in_dtype=DType.INT32)
        self.assertEqual(cm.exception.code, "UNSUPPORTED_DTYPE")

        lut_layer = _lut_graph().layers[0]
        cfg_core = HardwareConfig(features=HWFeature.CORE_BASE)
        violations = capabilities.graph_feature_violations(lut_layer, cfg_core)
        self.assertEqual(violations[0].code, "HW_CAPS_MISMATCH")
        self.assertEqual(violations[0].detail, "missing_hw_feature:POINTWISE")
        self.assertEqual(capabilities.validate_graph_features(lut_layer, cfg_core, strict_hw=False), violations)
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_graph_features(lut_layer, cfg_core)
        self.assertEqual(cm.exception.code, "HW_CAPS_MISMATCH")
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_graph_features(lut_layer, cfg_core, strict_hw=True)
        self.assertEqual(cm.exception.code, "HW_CAPS_MISMATCH")
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_graph_features(w4_layer, cfg_tk32, strict_hw=True)
        self.assertEqual(cm.exception.code, "HW_CAPS_MISMATCH")
        self.assertEqual(cm.exception.details.get("constraint"), "UNSUPPORTED_GROUP_SIZE")

        argmax_layer = LayerIR(
            name="arg", op_type=OpType.ARGMAX, inputs=["X"], output="Y",
            in_h=1, in_w=1, in_c=8, out_h=1, out_w=1, out_c=1,
        )
        with self.assertRaises(capabilities.CapabilityError) as cm:
            capabilities.validate_graph_features(argmax_layer, HardwareConfig(features=HWFeature.FULL), strict_hw=True)
        self.assertEqual(cm.exception.code, "UNSUPPORTED_OP")

        # Capability predicate parity with lowering_passes compatibility wrappers.
        conv = LayerIR(
            name="conv", op_type=OpType.CONV2D, inputs=["x"], output="y",
            kernel_shape=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1),
            in_c=16, in_h=5, in_w=5, out_c=16, out_h=5, out_w=5,
        )
        dw = LayerIR(
            name="dw", op_type=OpType.DEPTHWISE_CONV2D, inputs=["x"], output="y",
            kernel_shape=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1),
            in_c=16, in_h=5, in_w=5, out_c=16, out_h=5, out_w=5,
        )
        self.assertEqual(
            capabilities.conv_can_use_spatial_im2col(conv, False, cfg_cnn),
            lowering_passes._conv_can_use_spatial_im2col(conv, False, cfg_cnn),
        )
        self.assertEqual(
            capabilities.spatial_dw_or_pool_can_hw(dw, False, cfg_cnn),
            lowering_passes._spatial_dw_or_pool_can_hw(dw, False, cfg_cnn),
        )
        for cols in (0, 1, 15, 17, 1024):
            for strided in (False, True):
                for pad64 in (False, True):
                    self.assertEqual(
                        capabilities.tensor_root_stride(cols, 16, strided, pad64),
                        geometry.tensor_root_stride(cols, 16, strided, pad64),
                    )
                    self.assertEqual(
                        lowering_passes._tensor_root_stride(cols, 16, strided, pad64),
                        geometry.tensor_root_stride(cols, 16, strided, pad64),
                    )


if __name__ == "__main__":
    unittest.main()
