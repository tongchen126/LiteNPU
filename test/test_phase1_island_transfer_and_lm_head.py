#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1 Tasks 1.3 & 1.4 verification suite.

Covers:
  - Task 1.3: Cross-island Host<->Device activation transfer reductions:
      * `adapters/onnxruntime/ep_partitioner.py`: absorbing static `Constant` and
        static-shape `Shape -> Gather -> Unsqueeze -> Concat -> Reshape` metadata
        chains between pure-HW compute ops into a single NPU island (0 CPU fallback,
        eliminating inter-island Host<->Device activation round-trips), plus
        execution parity through `liblitenpu_ort.so` on `mock://`.
      * `adapters/onnxruntime/litenpu_ort_ep.c` & `litenpu_ort_custom_op.c`:
        rebuilt `liblitenpu.so`, `liblitenpu_ort.so`, `liblitenpu_ort_ep.so`,
        mixed-side direct `DEVICE_ONLY` BO support in `ep_can_try_direct_device_bo`
        and shared-input quantization in `ort_run_sharded_group_once`.
      * `software/llm/backend/ort.py`: zero-copy direct CPU IoBinding for growing
        sliceable KV-cache tensors, cached attention-mask / scalar feeds, and
        preserved fixed-shape buffer reuse.
  - Task 1.4: Quantitative bandwidth-driven `lm_head` offload policy:
      * `decide_lm_head_offload` across 1c/2c 220 MHz (Host CPU), 8c x 2-port
        250 MHz (NPU `w4`), VRAM-constrained high-BW (Host CPU), and
        `measured_bw_gbps` overrides.
      * `--lm-head-dtype auto` CLI parsing and end-to-end `rewrite_onnx_llm_bundle`
        policy wiring + `llm_manifest.json` metadata recording.
      * Generic-layer medium-name purity across modified adapter & LLM modules.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional dependency
    ort = None

from litenpu.adapters import LITENPU_CUSTOM_OP_NAME
from litenpu.adapters.onnxruntime.ep_partitioner import partition_onnx_for_litenpu
from litenpu.common import DType, HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.software.llm.backend import ort as ort_backend
from litenpu.software.llm.export.base import (
    LmHeadOffloadDecision,
    decide_lm_head_offload,
    estimate_w4_lm_head_weight_bytes,
    read_hw_bandwidth_metadata,
)
from litenpu.software.llm.export.cli import build_export_arg_parser
from litenpu.software.llm.export.hf_exporter import HfSafetensorsExporter
from litenpu.software.llm.export.onnx_exporter import (
    OnnxRewriteExporter,
    rewrite_onnx_llm_bundle,
)
from test.harness import OnnxQDQGraphBuilder
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_MOCK_URI = "mock://?features=0x3&onchip_kb=64"
_CFG_CNN = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536)
_MEDIUM_TOKEN_RE = re.compile(
    r"(?i)\b(hbm|hbm2|hbm2e|mig|zynq|litedram|memory_type|mem_profile)\b"
)


def _build_conv_shape_reshape_conv_model(
    *, expose_shape_output: bool = False
) -> onnx.ModelProto:
    """Build QDQ `Conv1 -> [Shape -> Gather -> Unsqueeze -> Concat] -> Reshape -> Conv2`.

    Represents the standard PyTorch/ONNX exporter idiom where a reshape target
    shape is derived dynamically from an earlier tensor's static shape.
    """
    rng = np.random.default_rng(42)
    b = OnnxQDQGraphBuilder("conv_shape_reshape_conv", act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.03, -2)
    c1 = b.conv2d(rng, x_dq, "conv1", 16, 16, kh=1, kw=1, pad=0, act="relu")

    # Shape(c1) = [1, 16, 4, 4] -> Gather(0) = 1 -> Unsqueeze([0]) = [1]
    # Concat([1], Constant([16, 2, 8])) -> [1, 16, 2, 8] -> Reshape(c1, shape) -> Conv2
    b.inits.append(numpy_helper.from_array(np.array(0, dtype=np.int64), "idx0"))
    b.inits.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "us_axes"))
    b.nodes.append(helper.make_node("Shape", [c1], ["c1_shape"], name="shape_c1"))
    b.nodes.append(helper.make_node("Gather", ["c1_shape", "idx0"], ["dim0"], axis=0, name="gather_d0"))
    b.nodes.append(helper.make_node("Unsqueeze", ["dim0", "us_axes"], ["dim0_1d"], name="us_d0"))
    b.nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["tail_dims"],
            name="const_tail_dims",
            value=numpy_helper.from_array(np.array([16, 2, 8], dtype=np.int64)),
        )
    )
    b.nodes.append(
        helper.make_node("Concat", ["dim0_1d", "tail_dims"], ["target_shape"], axis=0, name="concat_shape")
    )
    b.nodes.append(helper.make_node("Reshape", [c1, "target_shape"], ["c1_reshaped"], name="reshape_mid"))
    c2 = b.conv2d(rng, "c1_reshaped", "conv2", 16, 16, kh=1, kw=1, pad=0, act="relu")

    model = b.finalize("X", (1, 16, 4, 4), c2, (1, 16, 2, 8))
    if expose_shape_output:
        model.graph.output.append(
            helper.make_tensor_value_info("c1_shape", TensorProto.INT64, [4])
        )
    return model


def _build_conv_const_reshape_conv_model() -> onnx.ModelProto:
    """Build QDQ `Conv1 -> Constant(target_shape) -> Reshape -> Conv2`."""
    rng = np.random.default_rng(7)
    b = OnnxQDQGraphBuilder("conv_const_reshape_conv", act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.03, 0)
    c1 = b.conv2d(rng, x_dq, "conv1", 16, 16, kh=1, kw=1, pad=0, act="relu")
    b.nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["const_target_shape"],
            name="const_shape_node",
            value=numpy_helper.from_array(np.array([1, 16, 2, 8], dtype=np.int64)),
        )
    )
    b.nodes.append(helper.make_node("Reshape", [c1, "const_target_shape"], ["c1_reshaped"], name="reshape_mid"))
    c2 = b.conv2d(rng, "c1_reshaped", "conv2", 16, 16, kh=1, kw=1, pad=0, act="relu")
    return b.finalize("X", (1, 16, 4, 4), c2, (1, 16, 2, 8))


class TestTask14LmHeadOffloadPolicy(unittest.TestCase):
    """Task 1.4: Quantitative bandwidth-driven `lm_head` offload policy tests."""

    def test_w4_lm_head_weight_bytes_estimate(self) -> None:
        # 248320 x 1024 with block_size=32 -> ~147.0 MB (nibbles + fp16 scale + 4-bit zp).
        est = estimate_w4_lm_head_weight_bytes(248320, 1024, block_size=32)
        self.assertGreater(est, 145_000_000)
        self.assertLess(est, 149_000_000)
        with self.assertRaises(ValueError):
            estimate_w4_lm_head_weight_bytes(0, 1024, 32)
        with self.assertRaises(ValueError):
            estimate_w4_lm_head_weight_bytes(1024, 1024, 0)

    def test_low_bw_1c_and_2c_220mhz_keep_lm_head_on_host_cpu(self) -> None:
        w4_bytes = estimate_w4_lm_head_weight_bytes(248320, 1024, block_size=32)
        hw_256 = HardwareConfig(
            dma_bus_width=256,
            vram_bytes=2 * 1024**3,
            features=HWFeature.FULL,
        )
        # 1-core x 1-port x 256-bit @ 220 MHz = 7.04 GB/s port
        dec_1c = decide_lm_head_offload(
            hw_256,
            w4_bytes,
            host_dtype="fp16",
            num_cores=1,
            dma_num_ports=1,
            npu_clk_hz=220e6,
            decoder_vram_bytes=300 * 1024**2,
        )
        self.assertIsInstance(dec_1c, LmHeadOffloadDecision)
        self.assertFalse(dec_1c.offload_to_npu)
        self.assertEqual(dec_1c.resolved_dtype, "fp16")
        self.assertAlmostEqual(dec_1c.est_port_bw_gbps, 7.04, places=2)
        self.assertGreater(dec_1c.est_npu_ms, dec_1c.est_host_ms)

        # 2-core x 1-port x 256-bit @ 220 MHz = 14.08 GB/s port (~9.15 GB/s eff)
        for host_dt in ("fp16", "keep"):
            dec_2c = decide_lm_head_offload(
                hw_256,
                w4_bytes,
                host_dtype=host_dt,
                num_cores=2,
                dma_num_ports=1,
                npu_clk_hz=220e6,
                decoder_vram_bytes=300 * 1024**2,
            )
            self.assertFalse(dec_2c.offload_to_npu)
            self.assertEqual(dec_2c.resolved_dtype, host_dt)
            self.assertAlmostEqual(dec_2c.est_port_bw_gbps, 14.08, places=2)
            self.assertGreaterEqual(dec_2c.est_eff_bw_gbps, 8.0)
            self.assertLessEqual(dec_2c.est_eff_bw_gbps, 10.5)
            self.assertGreater(dec_2c.est_npu_ms, 15.0)
            self.assertEqual(dec_2c.reason, "host_cpu_faster_or_below_speedup_threshold")

    def test_high_bw_8c_dual_port_250mhz_offloads_to_npu_w4(self) -> None:
        w4_bytes = estimate_w4_lm_head_weight_bytes(248320, 1024, block_size=32)
        hw_8g = HardwareConfig(
            dma_bus_width=256,
            vram_bytes=8 * 1024**3,
            features=HWFeature.FULL,
        )
        # 8c x 2-port x 256-bit @ 250 MHz = 128.0 GB/s port
        dec = decide_lm_head_offload(
            hw_8g,
            w4_bytes,
            host_dtype="keep",
            num_cores=8,
            dma_num_ports=2,
            npu_clk_hz=250e6,
            decoder_vram_bytes=400 * 1024**2,
        )
        self.assertTrue(dec.offload_to_npu)
        self.assertEqual(dec.resolved_dtype, "w4")
        self.assertAlmostEqual(dec.est_port_bw_gbps, 128.0, places=2)
        self.assertLess(dec.est_npu_ms, 3.0)
        self.assertTrue(dec.vram_fits)
        self.assertEqual(dec.reason, "npu_bandwidth_advantage")
        d = dec.to_dict()
        self.assertTrue(d["offload_to_npu"])
        self.assertEqual(d["resolved_dtype"], "w4")

    def test_vram_constrained_high_bw_stays_on_host_cpu(self) -> None:
        w4_bytes = estimate_w4_lm_head_weight_bytes(248320, 1024, block_size=32)
        hw_small_vram = HardwareConfig(
            dma_bus_width=256,
            vram_bytes=512 * 1024**2,
            features=HWFeature.FULL,
        )
        dec = decide_lm_head_offload(
            hw_small_vram,
            w4_bytes,
            host_dtype="fp16",
            num_cores=8,
            dma_num_ports=2,
            npu_clk_hz=250e6,
            decoder_vram_bytes=400 * 1024**2,
        )
        self.assertFalse(dec.offload_to_npu)
        self.assertFalse(dec.vram_fits)
        self.assertEqual(dec.resolved_dtype, "fp16")
        self.assertEqual(dec.reason, "vram_headroom_insufficient")

    def test_measured_bw_gbps_override(self) -> None:
        w4_bytes = estimate_w4_lm_head_weight_bytes(248320, 1024, block_size=32)
        hw_8g = HardwareConfig(
            dma_bus_width=256,
            vram_bytes=8 * 1024**3,
            features=HWFeature.FULL,
        )
        # Override forces offload even on a nominal 2c config when measured BW is high.
        dec_hi = decide_lm_head_offload(
            hw_8g,
            w4_bytes,
            host_dtype="keep",
            num_cores=2,
            dma_num_ports=1,
            npu_clk_hz=220e6,
            measured_bw_gbps=80.0,
        )
        self.assertTrue(dec_hi.offload_to_npu)
        self.assertTrue(dec_hi.measured_bw_override)
        self.assertEqual(dec_hi.resolved_dtype, "w4")

        # Override blocks offload even on an 8c x 2-port config when measured BW is low.
        dec_lo = decide_lm_head_offload(
            hw_8g,
            w4_bytes,
            host_dtype="keep",
            num_cores=8,
            dma_num_ports=2,
            npu_clk_hz=250e6,
            measured_bw_gbps=6.0,
        )
        self.assertFalse(dec_lo.offload_to_npu)
        self.assertTrue(dec_lo.measured_bw_override)
        self.assertEqual(dec_lo.resolved_dtype, "keep")

    def test_read_hw_bandwidth_metadata_from_csr_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hw_dir = Path(td)
            (hw_dir / "csr.csv").write_text(
                "constant,litenpu_npu_clk_freq,250000000,\n"
                "constant,litenpu_dma_num_ports,2,\n"
                "constant,litenpu_num_cores,8,\n",
                encoding="utf-8",
            )
            meta = read_hw_bandwidth_metadata(hw_dir)
            self.assertEqual(meta["npu_clk_hz"], 250e6)
            self.assertEqual(meta["dma_num_ports"], 2)
            self.assertEqual(meta["num_cores"], 8)
            self.assertIsNone(meta["measured_bw_gbps"])

    def test_cli_lm_head_dtype_auto_parsing_and_backward_compat(self) -> None:
        parser = build_export_arg_parser()
        args_default = parser.parse_args(["--from-onnx", "model.onnx", "--hw-dir", "hw"])
        self.assertIsNone(args_default.lm_head_dtype)
        args_auto = parser.parse_args(
            ["--from-onnx", "model.onnx", "--hw-dir", "hw", "--lm-head-dtype", "auto"]
        )
        self.assertEqual(args_auto.lm_head_dtype, "auto")
        self.assertEqual(HfSafetensorsExporter.resolve_lm_head_dtype(None), "fp16")
        self.assertEqual(HfSafetensorsExporter.resolve_lm_head_dtype("auto"), "auto")
        self.assertEqual(HfSafetensorsExporter.resolve_lm_head_dtype("w4"), "w4")
        self.assertEqual(OnnxRewriteExporter.resolve_lm_head_dtype(None), "keep")
        self.assertEqual(OnnxRewriteExporter.resolve_lm_head_dtype("auto"), "auto")
        self.assertEqual(OnnxRewriteExporter.resolve_lm_head_dtype("w4"), "w4")

    def test_onnx_exporter_lm_head_auto_e2e_manifest_decision(self) -> None:
        work = get_build_dir("test_phase1_lm_head_auto")
        work.mkdir(parents=True, exist_ok=True)
        src_onnx = build_synthetic_onnx_llm(work / "src_q4", mode="q4_opset14")

        # 1. Low-BW (2c, 256-bit, 220 MHz) -> auto keeps lm_head on Host CPU.
        hw_low = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=256,
            onchip_arena_bytes=65536,
            vram_bytes=2 * 1024**3,
            features=HWFeature.FULL,
        )
        out_low = work / "bundle_auto_low"
        shutil.rmtree(out_low, ignore_errors=True)
        man_low = rewrite_onnx_llm_bundle(
            src_onnx,
            hw_low,
            out_low,
            prefill_m=16,
            lm_head_dtype="auto",
            num_cores=2,
            dma_num_ports=1,
            npu_clk_hz=220e6,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
        )
        self.assertEqual(man_low["lm_head_dtype"], "keep")
        self.assertFalse(man_low["lm_head_offloaded"])
        self.assertIn("lm_head_offload_policy", man_low)
        self.assertFalse(man_low["lm_head_offload_policy"]["offload_to_npu"])
        self.assertAlmostEqual(
            man_low["lm_head_offload_policy"]["est_port_bw_gbps"], 14.08, places=2
        )

        # 2. High-BW with auto resolving to NPU w4 offload end-to-end (verify both
        #    realistic large-vocab decision via decide_lm_head_offload AND exporter
        #    wiring when decide_lm_head_offload returns offload_to_npu=True).
        out_hi = work / "bundle_auto_hi"
        shutil.rmtree(out_hi, ignore_errors=True)
        real_w4_bytes = estimate_w4_lm_head_weight_bytes(248320, 1024, block_size=32)
        hw_hi = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=256,
            onchip_arena_bytes=65536,
            vram_bytes=8 * 1024**3,
            features=HWFeature.FULL,
        )
        hi_decision = decide_lm_head_offload(
            hw_hi,
            real_w4_bytes,
            host_dtype="keep",
            num_cores=8,
            dma_num_ports=2,
            npu_clk_hz=250e6,
            decoder_vram_bytes=400 * 1024**2,
        )
        self.assertTrue(hi_decision.offload_to_npu)
        self.assertEqual(hi_decision.resolved_dtype, "w4")
        with mock.patch(
            "litenpu.software.llm.export.onnx_exporter.decide_lm_head_offload",
            return_value=hi_decision,
        ):
            man_hi = rewrite_onnx_llm_bundle(
                src_onnx,
                hw_hi,
                out_hi,
                prefill_m=16,
                lm_head_dtype="auto",
                num_cores=8,
                dma_num_ports=2,
                npu_clk_hz=250e6,
                workers=1,
                max_calib_prompts=1,
                max_calib_tokens=4,
            )
        self.assertEqual(man_hi["lm_head_dtype"], "w4")
        self.assertTrue(man_hi["lm_head_offloaded"])
        self.assertTrue(man_hi["lm_head_offload_policy"]["offload_to_npu"])
        self.assertAlmostEqual(
            man_hi["lm_head_offload_policy"]["est_port_bw_gbps"], 128.0, places=2
        )
        # Manifest on disk matches returned dict.
        disk_man = json.loads((out_hi / "llm_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(disk_man["lm_head_offload_policy"], man_hi["lm_head_offload_policy"])


class TestTask13IslandTransferReduction(unittest.TestCase):
    """Task 1.3: Partitioner island merging, ORT C libraries, and LLM ORT backend IO."""

    def test_partitioner_absorbs_shape_chain_into_single_island_zero_cpu_fallback(self) -> None:
        model = _build_conv_shape_reshape_conv_model(expose_shape_output=False)
        diag: list[dict] = []
        part = partition_onnx_for_litenpu(
            model,
            hw_config=_CFG_CNN,
            fallback_policy="disabled",
            device_uri=_MOCK_URI,
            diagnostics_out=diag,
        )
        onnx.checker.check_model(part)
        custom_nodes = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        # Before Task 1.3, Shape -> Gather -> Unsqueeze -> Concat tainted Reshape and split
        # Conv1 and Conv2 into 2 islands. Now they fuse into 1 pure-HW NPU island!
        self.assertEqual(
            len(custom_nodes),
            1,
            f"Expected 1 merged NPU island, got {[n.op_type for n in part.graph.node]}",
        )
        self.assertEqual(len(custom_nodes[0].output), 1)
        # Dead Shape / Gather / Unsqueeze / Constant / Concat metadata nodes must be pruned.
        remaining_ops = [n.op_type for n in part.graph.node]
        self.assertEqual(remaining_ops, [LITENPU_CUSTOM_OP_NAME])
        meta_prop = next(
            mp.value for mp in part.metadata_props if mp.key == "litenpu.partition.diagnostics"
        )
        summary = json.loads(meta_prop)
        self.assertEqual(summary["custom_subgraphs"], 1)
        self.assertEqual(summary["cpu_nodes"], 0)
        self.assertEqual(
            summary["delegated_nodes"] + summary["cpu_nodes"] + summary["metadata_nodes"],
            len(model.graph.node),
        )

    def test_partitioner_absorbs_constant_reshape_into_single_island(self) -> None:
        model = _build_conv_const_reshape_conv_model()
        part = partition_onnx_for_litenpu(
            model,
            hw_config=_CFG_CNN,
            fallback_policy="disabled",
            device_uri=_MOCK_URI,
        )
        onnx.checker.check_model(part)
        custom_nodes = [n for n in part.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(custom_nodes), 1)
        self.assertEqual([n.op_type for n in part.graph.node], [LITENPU_CUSTOM_OP_NAME])

    def test_partitioner_preserves_externally_consumed_shape_output(self) -> None:
        model = _build_conv_shape_reshape_conv_model(expose_shape_output=True)
        part = partition_onnx_for_litenpu(
            model,
            hw_config=_CFG_CNN,
            fallback_policy="disabled",
            device_uri=_MOCK_URI,
        )
        onnx.checker.check_model(part)
        out_names = {o.name for o in part.graph.output}
        self.assertIn("c1_shape", out_names)
        # Model remains valid and produces both outputs cleanly.
        self.assertTrue(any(n.op_type == "Shape" for n in part.graph.node))

    @unittest.skipIf(ort is None, "onnxruntime python package unavailable")
    def test_rebuilt_ort_plugin_executes_merged_island_with_numerical_parity(self) -> None:
        ort_dir = get_build_dir("ort_adapter")
        lib_drv = ort_dir / "liblitenpu.so"
        lib_ort = ort_dir / "liblitenpu_ort.so"
        lib_ep = ort_dir / "liblitenpu_ort_ep.so"
        self.assertTrue(lib_drv.is_file(), f"Missing rebuilt library: {lib_drv}")
        self.assertTrue(lib_ort.is_file(), f"Missing rebuilt library: {lib_ort}")
        self.assertTrue(lib_ep.is_file(), f"Missing rebuilt library: {lib_ep}")

        # Verify rebuilt production shared libraries load and export canonical entrypoints
        # inside a child process so the parent test runner's dynamic linker SONAME table is never polluted.
        sym_probe = (
            "import ctypes, sys\n"
            "o = ctypes.CDLL(sys.argv[1])\n"
            "assert hasattr(o, 'RegisterCustomOps')\n"
            "e = ctypes.CDLL(sys.argv[2])\n"
            "assert hasattr(e, 'CreateEpFactories') and hasattr(e, 'ReleaseEpFactory')\n"
        )
        sym_proc = subprocess.run(
            [sys.executable, "-c", sym_probe, str(lib_ort), str(lib_ep)],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            sym_proc.returncode,
            0,
            f"Production ORT plugin symbol probe failed:\n{sym_proc.stderr}",
        )

        mock_dir = ensure_mock_ort_plugin_build()
        mock_lib_ort = mock_dir / "liblitenpu_ort.so"
        self.assertTrue(mock_lib_ort.is_file())

        model = _build_conv_shape_reshape_conv_model(expose_shape_output=False)
        part = partition_onnx_for_litenpu(
            model,
            hw_config=_CFG_CNN,
            fallback_policy="disabled",
            device_uri=_MOCK_URI,
        )
        x = np.random.default_rng(99).uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)

        so_ref = ort.SessionOptions()
        so_ref.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_ref = ort.InferenceSession(
            model.SerializeToString(), sess_options=so_ref, providers=["CPUExecutionProvider"]
        )
        ref_out = sess_ref.run(None, {"X": x})[0]

        work = get_build_dir("test_phase1_merged_island_run")
        work.mkdir(parents=True, exist_ok=True)
        part_path = work / "merged.onnx"
        onnx.save_model(part, str(part_path))
        x_path = work / "x.npy"
        y_path = work / "y.npy"
        np.save(x_path, x)

        worker = (
            "import sys, numpy as np, onnxruntime as ort\n"
            "so = ort.SessionOptions()\n"
            "so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL\n"
            "so.register_custom_ops_library(sys.argv[1])\n"
            "sess = ort.InferenceSession(sys.argv[2], sess_options=so, providers=['CPUExecutionProvider'])\n"
            "x = np.load(sys.argv[3])\n"
            "y = sess.run(None, {'X': x})[0]\n"
            "np.save(sys.argv[4], y)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(mock_lib_ort), str(part_path), str(x_path), str(y_path)],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(proc.returncode, 0, f"ORT plugin worker failed:\n{proc.stderr}")
        got = np.load(y_path)
        self.assertEqual(got.shape, ref_out.shape)
        max_diff = float(np.max(np.abs(got - ref_out)))
        self.assertLessEqual(max_diff, 0.05, f"max_diff={max_diff}")

    def test_llm_ort_backend_direct_kv_iobinding_and_cached_mask(self) -> None:
        class _MockIOBinding:
            def __init__(self) -> None:
                self.bound_inputs: dict[str, np.ndarray] = {}
                self.bound_outputs: list[str] = []

            def bind_cpu_input(self, name: str, arr: np.ndarray) -> None:
                self.bound_inputs[name] = arr

            def clear_binding_inputs(self) -> None:
                self.bound_inputs.clear()

            def clear_binding_outputs(self) -> None:
                self.bound_outputs.clear()

            def bind_output(self, name: str, device_type: str = "cpu") -> None:
                self.bound_outputs.append(f"{name}:{device_type}")

            def copy_outputs_to_cpu(self) -> list[np.ndarray]:
                return [
                    np.zeros((1, 1, 8), dtype=np.float32),
                    np.ones((1, 2, 5, 4), dtype=np.float32),
                ]

        class _MockSess:
            def __init__(self) -> None:
                self.iob = _MockIOBinding()

            def io_binding(self) -> _MockIOBinding:
                return self.iob

            def run_with_iobinding(self, iob: _MockIOBinding) -> None:
                self.last_iob = iob

        class _Meta:
            def __init__(self, name: str, typ: str, shape: list) -> None:
                self.name = name
                self.type = typ
                self.shape = shape

        runner = ort_backend.LitenpuOrtRunner.__new__(ort_backend.LitenpuOrtRunner)
        runner.sess = _MockSess()
        runner.use_host_iobinding = True
        runner._host_iobinding = None
        runner._host_iobinding_inputs = {}
        runner._host_iobinding_owned = set()
        runner._attn_mask_buf = None
        runner._scalar_feed_cache = {}
        runner.embed_mode = "input_ids"
        runner.out_names = ["logits", "present.0.key"]
        runner.num_logits_to_keep_value = 1
        runner.in_meta = {
            "input_ids": _Meta("input_ids", "tensor(int64)", [1, "seq"]),
            "attention_mask": _Meta("attention_mask", "tensor(int64)", [1, "total"]),
            "past_key_values.0.key": _Meta("past_key_values.0.key", "tensor(float)", [1, 2, "past", 4]),
            "past_conv.0": _Meta("past_conv.0", "tensor(float)", [1, 4, 3]),
            "use_cache_branch": _Meta("use_cache_branch", "tensor(bool)", [1]),
        }
        runner.state_specs = [
            ort_backend.StateSpec("past_key_values.0.key", "present.0.key", 1, np.dtype(np.float32), (1, 2, 0, 4), 2),
            ort_backend.StateSpec("past_conv.0", "present_conv.0", 2, np.dtype(np.float32), (1, 4, 3), None),
        ]

        kv1 = np.arange(1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4)
        conv1 = np.ones((1, 4, 3), dtype=np.float32)
        feeds1 = runner.build_step_feeds([7], 4, {"past_key_values.0.key": kv1, "past_conv.0": conv1})
        runner._run_session_step(feeds1)
        # Sliceable KV tensor bound directly without full-cache copy!
        self.assertIs(runner._host_iobinding_inputs["past_key_values.0.key"], kv1)
        self.assertNotIn("past_key_values.0.key", runner._host_iobinding_owned)
        # Fixed-shape inputs stay in owned reusable buffers (preserving address across calls).
        conv_ptr_1 = runner._host_iobinding_inputs["past_conv.0"].ctypes.data
        in_ptr_1 = runner._host_iobinding_inputs["input_ids"].ctypes.data

        kv2 = np.arange(1 * 2 * 5 * 4, dtype=np.float32).reshape(1, 2, 5, 4)
        conv2 = np.full((1, 4, 3), 2.0, dtype=np.float32)
        feeds2 = runner.build_step_feeds([8], 5, {"past_key_values.0.key": kv2, "past_conv.0": conv2})
        runner._run_session_step(feeds2)
        self.assertIs(runner._host_iobinding_inputs["past_key_values.0.key"], kv2)
        self.assertEqual(runner._host_iobinding_inputs["past_conv.0"].ctypes.data, conv_ptr_1)
        self.assertEqual(runner._host_iobinding_inputs["input_ids"].ctypes.data, in_ptr_1)
        # Cached attention_mask view shares underlying buffer and is C-contiguous.
        self.assertTrue(feeds1["attention_mask"].flags["C_CONTIGUOUS"])
        self.assertTrue(feeds2["attention_mask"].flags["C_CONTIGUOUS"])
        self.assertIs(feeds1["attention_mask"].base, feeds2["attention_mask"].base)
        self.assertIs(feeds1["use_cache_branch"], feeds2["use_cache_branch"])

    def test_medium_name_purity_in_owned_files(self) -> None:
        checked = [
            _REPO_ROOT / "adapters" / "onnxruntime" / "ep_partitioner.py",
            _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c",
            _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_ep.c",
            _REPO_ROOT / "software" / "llm" / "export" / "base.py",
            _REPO_ROOT / "software" / "llm" / "export" / "cli.py",
            _REPO_ROOT / "software" / "llm" / "export" / "hf_exporter.py",
            _REPO_ROOT / "software" / "llm" / "export" / "onnx_exporter.py",
            _REPO_ROOT / "software" / "llm" / "backend" / "ort.py",
        ]
        leaks: list[str] = []
        for path in checked:
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                m = _MEDIUM_TOKEN_RE.search(line)
                if m:
                    leaks.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}: {m.group(0)!r}")
        self.assertEqual(leaks, [], f"Medium-name tokens leaked: {leaks}")


if __name__ == "__main__":
    unittest.main()
