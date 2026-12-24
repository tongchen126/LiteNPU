#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2 tests for ORT CustomOp 5-mode parallel execution & `ep_partitioner.py`.

Covers all general non-LLM ONNX parallelism modes controlled by `spec/parallel_policy.json`
on both `mock://2` and live RK-XCKU5P `npu://`:
  1. `BATCH_SPLIT`: Zero-recompile `B=1` 4D QDQ CNN package running `B=4` across 2 cores
     in one `litenpu_context_run_batch()` call with 0-ULP parity vs 4x `B=1` runs.
  2. `DAG_BRANCH`: YOLO-style decoupled dual-head (`box || cls`) multi-branch QDQ CNN
     partitioned into `parallel_mode="dag_branch", num_shards=2` (and deep 4-layer linear
     CNN chain preserved intact without breaking on-chip BRAM fusion).
  3. `TENSOR_SHARD`: Single-layer wide QDQ `Conv` (`[1, 512, 8, 8]`, `NCHW` zero-copy!)
     and wide QDQ `Gemm` (`[1, 1024]`, zero-copy!) split across 2 cores (`num_shards=2`).
  4. `ROW_STRIP`: ViT-style patch sequence (`[1, 197, 256]`) auto-compiled as `{M=1, M=32}`
     inline tensors with multi-core batched strips (`6 * 32 + 5` tail) and 0-ULP parity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.adapters.onnxruntime.ep_partitioner import partition_onnx_for_litenpu
from litenpu.common import (
    DType,
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.model_builders import OnnxQDQGraphBuilder
from test.harness.llm_fixtures import ensure_mock_ort_plugin_build


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_partition_diag(model: onnx.ModelProto) -> dict:
    for mp in model.metadata_props:
        if mp.key == "litenpu.partition.diagnostics":
            return json.loads(mp.value)
    return {}


def _build_qdq_cnn_linear_4l(hw_c: int = 32) -> tuple[onnx.ModelProto, np.ndarray]:
    """Build a 4-layer deep linear QDQ CNN `[1, C, 16, 16]` (tests BATCH_SPLIT + fusion protection)."""
    rng = np.random.default_rng(101)
    b = OnnxQDQGraphBuilder("cnn_linear_4l", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, 0)
    h = b.conv2d(rng, x, "c0", hw_c, hw_c, kh=3, kw=3, pad=1, act="relu")
    h = b.conv2d(rng, h, "c1", hw_c, hw_c, kh=3, kw=3, pad=1, act="relu")
    h = b.conv2d(rng, h, "c2", hw_c, hw_c, kh=3, kw=3, pad=1, act="relu")
    y = b.conv2d(rng, h, "c3", hw_c, hw_c, kh=3, kw=3, pad=1, act="relu")
    m = b.finalize("X", (1, hw_c, 16, 16), y, (1, hw_c, 16, 16))
    # Mark batch dim symbolic so ORT accepts B=4 at runtime on a B=1 compiled package.
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "B"
    m.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "B"
    x_b4 = rng.uniform(-1.0, 1.0, size=(4, hw_c, 16, 16)).astype(np.float32)
    return m, x_b4


def _build_qdq_yolo_dual_head() -> tuple[onnx.ModelProto, np.ndarray]:
    """Build a decoupled dual-head QDQ CNN (shared input -> box_branch || cls_branch)."""
    rng = np.random.default_rng(202)
    b = OnnxQDQGraphBuilder("yolo_dual_head", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, 0)
    # Two heavy independent 2-layer 3x3 Conv branches (> 1M MACs each).
    b0 = b.conv2d(rng, x, "box_c0", 64, 64, kh=3, kw=3, pad=1, act="relu")
    b0 = b.conv2d(rng, b0, "box_c1", 64, 64, kh=3, kw=3, pad=1, act="relu")
    b1 = b.conv2d(rng, x, "cls_c0", 64, 64, kh=3, kw=3, pad=1, act="relu")
    b1 = b.conv2d(rng, b1, "cls_c1", 64, 64, kh=3, kw=3, pad=1, act="relu")
    graph = helper.make_graph(
        b.nodes,
        "yolo_dual_head",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64, 16, 16])],
        [
            helper.make_tensor_value_info(b0, TensorProto.FLOAT, [1, 64, 16, 16]),
            helper.make_tensor_value_info(b1, TensorProto.FLOAT, [1, 64, 16, 16]),
        ],
        initializer=b.inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    x_fp = rng.uniform(-1.0, 1.0, size=(1, 64, 16, 16)).astype(np.float32)
    return m, x_fp


def _build_qdq_wide_conv_and_gemm() -> tuple[onnx.ModelProto, np.ndarray, onnx.ModelProto, np.ndarray]:
    """Build single-layer wide QDQ Conv `[1, 64, 8, 8] -> [1, 512, 8, 8]` and wide QDQ Gemm `[1, 512] -> [1, 1024]`."""
    rng = np.random.default_rng(303)
    bc = OnnxQDQGraphBuilder("wide_conv", act_dtype=DType.INT8)
    xc = bc.qdq("X", "in", 0.03, 0)
    yc = bc.conv2d(rng, xc, "conv_wide", 64, 512, kh=3, kw=3, pad=1, act="relu")
    m_conv = bc.finalize("X", (1, 64, 8, 8), yc, (1, 512, 8, 8))
    x_conv = rng.uniform(-1.0, 1.0, size=(1, 64, 8, 8)).astype(np.float32)

    bg = OnnxQDQGraphBuilder("wide_gemm", act_dtype=DType.INT8)
    xg = bg.qdq("X", "in", 0.03, 0)
    yg = bg.linear(rng, xg, "fc_wide", 512, 1024, act="relu", use_gemm_transb=True)
    m_gemm = bg.finalize("X", (1, 512), yg, (1, 1024))
    x_gemm = rng.uniform(-1.0, 1.0, size=(1, 512)).astype(np.float32)
    return m_conv, x_conv, m_gemm, x_gemm


def _build_qdq_vit_patch_mlp() -> tuple[onnx.ModelProto, np.ndarray]:
    """Build a ViT-style 3D patch projection `[1, 197, 256] -> [1, 197, 512]` (tests ROW_STRIP)."""
    rng = np.random.default_rng(404)
    w = rng.normal(0.0, 0.12, size=(256, 512)).astype(np.float32)
    w_sc = np.float32((float(np.max(np.abs(w))) + 1e-6) / 127.0)
    w_q = np.clip(np.round(w / w_sc), -127, 127).astype(np.int8)
    inits = [
        numpy_helper.from_array(np.array(0.03, dtype=np.float32), "x_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "x_zp"),
        numpy_helper.from_array(w_q, "w_q"),
        numpy_helper.from_array(np.array(w_sc, dtype=np.float32), "w_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
        numpy_helper.from_array(np.array(0.08, dtype=np.float32), "y_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "y_zp"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "x_sc", "x_zp"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "x_sc", "x_zp"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"]),
        helper.make_node("MatMul", ["x_dq", "w_dq"], ["y_mm"]),
        helper.make_node("QuantizeLinear", ["y_mm", "y_sc", "y_zp"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "y_sc", "y_zp"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "vit_patch_proj",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 197, 256])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 197, 512])],
        initializer=inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    x_fp = rng.uniform(-1.0, 1.0, size=(1, 197, 256)).astype(np.float32)
    return m, x_fp


class TestOrtParallelModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_ort_parallel_modes"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.mock_dir = ensure_mock_ort_plugin_build()

    def _run_modes_suite(
        self,
        hw_cfg: HardwareConfig,
        plugin_so: Path,
        uri: str,
        tag: str,
        *,
        is_live_hw: bool,
    ) -> None:
        sub = self.work / tag
        sub.mkdir(parents=True, exist_ok=True)

        # 1. BATCH_SPLIT + deep linear chain preservation (4-layer CNN)
        m_cnn, x_b4 = _build_qdq_cnn_linear_4l(32)
        m_cnn_b1 = deepcopy_model = onnx.ModelProto()
        m_cnn_b1.CopyFrom(m_cnn)
        m_cnn_b1.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
        m_cnn_b1.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1
        part_cnn = partition_onnx_for_litenpu(
            m_cnn_b1, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="auto", num_cores=2,
        )
        diag_cnn = _parse_partition_diag(part_cnn)
        self.assertEqual(diag_cnn["parallel_profile"], "cnn_vision")
        self.assertEqual(diag_cnn["custom_subgraphs"], 1)
        # Deep 4-layer linear CNN must NOT be split into shards (preserves BRAM fusion).
        self.assertEqual(diag_cnn["subgraphs"][0]["parallel_mode"], "none")
        # Restore dynamic B on outer graph IO so ORT feeds B=4 into the B=1 compiled package!
        part_cnn.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "B"
        part_cnn.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "B"
        onnx.save(part_cnn, str(sub / "cnn_batch_split.onnx"))
        np.save(sub / "x_cnn_b4.npy", x_b4)

        # 2. DAG_BRANCH (YOLO-style decoupled dual-head)
        m_yolo, x_yolo = _build_qdq_yolo_dual_head()
        part_yolo_ser = partition_onnx_for_litenpu(
            m_yolo, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="serial", num_cores=1,
        )
        part_yolo_dag = partition_onnx_for_litenpu(
            m_yolo, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="auto", num_cores=2,
        )
        diag_yolo = _parse_partition_diag(part_yolo_dag)
        self.assertEqual(diag_yolo["parallel_profile"], "cnn_vision")
        self.assertEqual(diag_yolo["subgraphs"][0]["parallel_mode"], "dag_branch")
        self.assertEqual(diag_yolo["subgraphs"][0]["num_shards"], 2)
        onnx.save(part_yolo_ser, str(sub / "yolo_serial.onnx"))
        onnx.save(part_yolo_dag, str(sub / "yolo_dag.onnx"))
        np.save(sub / "x_yolo.npy", x_yolo)

        # 3. TENSOR_SHARD (single-layer wide Conv [1,512,8,8] & wide Gemm [1,1024])
        m_wconv, x_wconv, m_wgemm, x_wgemm = _build_qdq_wide_conv_and_gemm()
        part_wconv_ser = partition_onnx_for_litenpu(
            m_wconv, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="serial", num_cores=1,
        )
        part_wconv_ts = partition_onnx_for_litenpu(
            m_wconv, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="auto", num_cores=2,
        )
        diag_wc = _parse_partition_diag(part_wconv_ts)
        self.assertEqual(diag_wc["subgraphs"][0]["parallel_mode"], "tensor_shard")
        self.assertEqual(diag_wc["subgraphs"][0]["num_shards"], 2)
        onnx.save(part_wconv_ser, str(sub / "wconv_serial.onnx"))
        onnx.save(part_wconv_ts, str(sub / "wconv_ts.onnx"))
        np.save(sub / "x_wconv.npy", x_wconv)

        part_wgemm_ser = partition_onnx_for_litenpu(
            m_wgemm, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="serial", num_cores=1,
        )
        part_wgemm_ts = partition_onnx_for_litenpu(
            m_wgemm, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="auto", num_cores=2,
        )
        diag_wg = _parse_partition_diag(part_wgemm_ts)
        self.assertEqual(diag_wg["subgraphs"][0]["parallel_mode"], "tensor_shard")
        self.assertEqual(diag_wg["subgraphs"][0]["num_shards"], 2)
        onnx.save(part_wgemm_ser, str(sub / "wgemm_serial.onnx"))
        onnx.save(part_wgemm_ts, str(sub / "wgemm_ts.onnx"))
        np.save(sub / "x_wgemm.npy", x_wgemm)

        # 4. ROW_STRIP (ViT [1, 197, 256] patch projection -> {M=1, M=32} multi-core batch strips)
        m_vit, x_vit = _build_qdq_vit_patch_mlp()
        part_vit_ser = partition_onnx_for_litenpu(
            m_vit, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="serial", num_cores=1,
        )
        part_vit_rs = partition_onnx_for_litenpu(
            m_vit, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="vit_encoder", num_cores=2,
        )
        diag_vit = _parse_partition_diag(part_vit_rs)
        self.assertEqual(diag_vit["parallel_profile"], "vit_encoder")
        self.assertEqual(diag_vit["subgraphs"][0]["parallel_mode"], "row_strip")
        onnx.save(part_vit_ser, str(sub / "vit_serial.onnx"))
        onnx.save(part_vit_rs, str(sub / "vit_rs.onnx"))
        np.save(sub / "x_vit.npy", x_vit)

        worker = (
            "import os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "from test.harness.llm_fixtures import query_device_telemetry\n"
            "sub, plug, uri, is_live = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], (sys.argv[4] == '1')\n"
            "lib_so = plug.parent / 'liblitenpu.so'\n"
            "os.environ['LITENPU_DEVICE_URI'] = uri\n"
            "def mk_sess(mp):\n"
            "    so = ort.SessionOptions()\n"
            "    so.register_custom_ops_library(str(plug))\n"
            "    return ort.InferenceSession(str(mp), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "def tele():\n"
            "    return query_device_telemetry(lib_so, uri) if is_live else None\n"
            "# 1. BATCH_SPLIT B=4 vs 4x B=1\n"
            "s_cnn = mk_sess(sub / 'cnn_batch_split.onnx')\n"
            "x_b4 = np.load(sub / 'x_cnn_b4.npy')\n"
            "ref_b4 = np.concatenate([s_cnn.run(None, {'X': x_b4[i:i+1]})[0] for i in range(4)], axis=0)\n"
            "t0 = tele()\n"
            "got_b4 = s_cnn.run(None, {'X': x_b4})[0]\n"
            "t1 = tele()\n"
            "np.testing.assert_array_equal(got_b4, ref_b4)\n"
            "if t0 and t1:\n"
            "    d = [t1['per_core_completed'][c] - t0['per_core_completed'][c] for c in range(t1['num_cores'])]\n"
            "    assert d[0] >= 2 and d[1] >= 2 and t1['failed_jobs'] == t0['failed_jobs'], d\n"
            "del s_cnn\n"
            "# 2. DAG_BRANCH dual-head vs serial\n"
            "x_y = np.load(sub / 'x_yolo.npy')\n"
            "s_ys = mk_sess(sub / 'yolo_serial.onnx')\n"
            "ref_y = s_ys.run(None, {'X': x_y})\n"
            "del s_ys\n"
            "s_yd = mk_sess(sub / 'yolo_dag.onnx')\n"
            "t0 = tele()\n"
            "got_y = s_yd.run(None, {'X': x_y})\n"
            "t1 = tele()\n"
            "for a, b in zip(got_y, ref_y):\n"
            "    np.testing.assert_array_equal(a, b)\n"
            "if t0 and t1:\n"
            "    d = [t1['per_core_completed'][c] - t0['per_core_completed'][c] for c in range(t1['num_cores'])]\n"
            "    assert d[0] >= 1 and d[1] >= 1 and t1['failed_jobs'] == t0['failed_jobs'], d\n"
            "del s_yd\n"
            "# 3a. TENSOR_SHARD wide NCHW Conv (zero-copy outer_rows==1)\n"
            "x_wc = np.load(sub / 'x_wconv.npy')\n"
            "s_wcs = mk_sess(sub / 'wconv_serial.onnx')\n"
            "ref_wc = s_wcs.run(None, {'X': x_wc})[0]\n"
            "del s_wcs\n"
            "s_wct = mk_sess(sub / 'wconv_ts.onnx')\n"
            "t0 = tele()\n"
            "got_wc = s_wct.run(None, {'X': x_wc})[0]\n"
            "t1 = tele()\n"
            "np.testing.assert_array_equal(got_wc, ref_wc)\n"
            "if t0 and t1:\n"
            "    d = [t1['per_core_completed'][c] - t0['per_core_completed'][c] for c in range(t1['num_cores'])]\n"
            "    assert d[0] >= 1 and d[1] >= 1 and t1['failed_jobs'] == t0['failed_jobs'], d\n"
            "del s_wct\n"
            "# 3b. TENSOR_SHARD wide Gemm (zero-copy outer_rows==1)\n"
            "x_wg = np.load(sub / 'x_wgemm.npy')\n"
            "s_wgs = mk_sess(sub / 'wgemm_serial.onnx')\n"
            "ref_wg = s_wgs.run(None, {'X': x_wg})[0]\n"
            "del s_wgs\n"
            "s_wgt = mk_sess(sub / 'wgemm_ts.onnx')\n"
            "t0 = tele()\n"
            "got_wg = s_wgt.run(None, {'X': x_wg})[0]\n"
            "t1 = tele()\n"
            "np.testing.assert_array_equal(got_wg, ref_wg)\n"
            "if t0 and t1:\n"
            "    d = [t1['per_core_completed'][c] - t0['per_core_completed'][c] for c in range(t1['num_cores'])]\n"
            "    assert d[0] >= 1 and d[1] >= 1 and t1['failed_jobs'] == t0['failed_jobs'], d\n"
            "del s_wgt\n"
            "# 4. ROW_STRIP ViT [1, 197, 256] batched strips + 5-row tail\n"
            "x_v = np.load(sub / 'x_vit.npy')\n"
            "s_vs = mk_sess(sub / 'vit_serial.onnx')\n"
            "ref_v = s_vs.run(None, {'X': x_v})[0]\n"
            "del s_vs\n"
            "s_vr = mk_sess(sub / 'vit_rs.onnx')\n"
            "t0 = tele()\n"
            "got_v = s_vr.run(None, {'X': x_v})[0]\n"
            "t1 = tele()\n"
            "np.testing.assert_array_equal(got_v, ref_v)\n"
            "if t0 and t1:\n"
            "    d = [t1['per_core_completed'][c] - t0['per_core_completed'][c] for c in range(t1['num_cores'])]\n"
            "    assert d[0] >= 3 and d[1] >= 3 and t1['failed_jobs'] == t0['failed_jobs'], d\n"
            "del s_vr\n"
            "print('ORT_PARALLEL_MODES_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(sub), str(plugin_so), uri, "1" if is_live_hw else "0"],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ORT parallel modes ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ORT_PARALLEL_MODES_OK", proc.stdout)

    def test_all_ort_parallel_modes_mock(self) -> None:
        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )
        self._run_modes_suite(
            hw_cfg,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            "mock_2core",
            is_live_hw=False,
        )

    def test_sharded_wave_oversubscription_batch_chunk_and_multi_input_row_strip(self) -> None:
        """Verify num_shards > ncores wave fallback (2-shard on 1-core, 4-shard on 2-core),
        batch_split_max_chunk wiring, and multi-input ROW_STRIP 0-ULP reference emulation."""
        from litenpu.adapters.onnxruntime.run_ort_litenpu import _emulate_partitioned_model_reference

        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )
        sub = self.work / "stage2_wave_and_chunk"
        sub.mkdir(parents=True, exist_ok=True)

        # 1. 2-shard & 4-shard wide Gemm models (executed on mock://1 and mock://2 respectively).
        _, _, m_wgemm, x_wgemm = _build_qdq_wide_conv_and_gemm()
        part_ser = partition_onnx_for_litenpu(
            m_wgemm, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="serial", num_cores=1,
        )
        part_s2 = partition_onnx_for_litenpu(
            m_wgemm, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="mlp_dense", num_cores=2,
        )
        part_s4 = partition_onnx_for_litenpu(
            m_wgemm, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="mlp_dense", num_cores=4,
        )
        self.assertEqual(_parse_partition_diag(part_s2)["subgraphs"][0]["num_shards"], 2)
        self.assertEqual(_parse_partition_diag(part_s4)["subgraphs"][0]["num_shards"], 4)
        onnx.save(part_ser, str(sub / "wg_ser.onnx"))
        onnx.save(part_s2, str(sub / "wg_s2.onnx"))
        onnx.save(part_s4, str(sub / "wg_s4.onnx"))
        np.save(sub / "x_wg.npy", x_wgemm)

        # 2. BATCH_SPLIT with custom batch_split_max_chunk=2 on B=5 CNN batch.
        m_cnn, x_cnn_b4 = _build_qdq_cnn_linear_4l(hw_c=32)
        m_cnn.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
        m_cnn.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1
        x_cnn_b5 = np.concatenate([x_cnn_b4, x_cnn_b4[:1]], axis=0)
        part_cnn = partition_onnx_for_litenpu(
            m_cnn, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="cnn_vision", num_cores=2,
        )
        self.assertEqual(_parse_partition_diag(part_cnn)["custom_subgraphs"], 1)
        part_cnn.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "B"
        part_cnn.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "B"
        chunk_attr_found = False
        for nd in part_cnn.graph.node:
            if nd.op_type == "LiteNPUSubgraph":
                for attr in nd.attribute:
                    if attr.name == "batch_split_max_chunk":
                        attr.i = 2
                        chunk_attr_found = True
        self.assertTrue(chunk_attr_found, "missing batch_split_max_chunk attribute on LiteNPUSubgraph")
        onnx.save(part_cnn, str(sub / "cnn_chunk2.onnx"))
        np.save(sub / "x_cnn_b5.npy", x_cnn_b5)

        # 3. Multi-input ROW_STRIP ([1, 70, 64] + [1, 70, 64] -> Add -> MatMul) 0-ULP ref parity.
        rng = np.random.default_rng(5151)
        w_mi = rng.normal(0.0, 0.12, size=(64, 64)).astype(np.float32)
        w_sc = np.float32((float(np.max(np.abs(w_mi))) + 1e-6) / 127.0)
        w_q = np.clip(np.round(w_mi / w_sc), -127, 127).astype(np.int8)
        mi_inits = [
            numpy_helper.from_array(np.array(0.04, dtype=np.float32), "a_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "a_zp"),
            numpy_helper.from_array(np.array(0.04, dtype=np.float32), "b_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "b_zp"),
            numpy_helper.from_array(np.array(0.06, dtype=np.float32), "s_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "s_zp"),
            numpy_helper.from_array(w_q, "w_q"),
            numpy_helper.from_array(np.array(w_sc, dtype=np.float32), "w_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
            numpy_helper.from_array(np.array(0.08, dtype=np.float32), "y_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "y_zp"),
        ]
        mi_nodes = [
            helper.make_node("QuantizeLinear", ["A", "a_sc", "a_zp"], ["a_q"]),
            helper.make_node("DequantizeLinear", ["a_q", "a_sc", "a_zp"], ["a_dq"]),
            helper.make_node("QuantizeLinear", ["B", "b_sc", "b_zp"], ["b_q"]),
            helper.make_node("DequantizeLinear", ["b_q", "b_sc", "b_zp"], ["b_dq"]),
            helper.make_node("Add", ["a_dq", "b_dq"], ["s_fp"]),
            helper.make_node("QuantizeLinear", ["s_fp", "s_sc", "s_zp"], ["s_q"]),
            helper.make_node("DequantizeLinear", ["s_q", "s_sc", "s_zp"], ["s_dq"]),
            helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"]),
            helper.make_node("MatMul", ["s_dq", "w_dq"], ["y_mm"]),
            helper.make_node("QuantizeLinear", ["y_mm", "y_sc", "y_zp"], ["y_q"]),
            helper.make_node("DequantizeLinear", ["y_q", "y_sc", "y_zp"], ["Y"]),
        ]
        mi_graph = helper.make_graph(
            mi_nodes,
            "mi_row_strip",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 70, 64]),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, 70, 64]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 70, 64])],
            initializer=mi_inits,
        )
        m_mi = helper.make_model(mi_graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        a_np = (rng.integers(-60, 60, size=(1, 70, 64), dtype=np.int8).astype(np.float32) * 0.04).astype(np.float32)
        b_np = (rng.integers(-60, 60, size=(1, 70, 64), dtype=np.int8).astype(np.float32) * 0.04).astype(np.float32)
        part_mi = partition_onnx_for_litenpu(
            m_mi, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="vit_encoder", num_cores=2,
        )
        self.assertEqual(_parse_partition_diag(part_mi)["subgraphs"][0]["parallel_mode"], "row_strip")
        ref_mi = _emulate_partitioned_model_reference(part_mi, {"A": a_np, "B": b_np}, hw_cfg)[0]
        onnx.save(part_mi, str(sub / "mi_rs.onnx"))
        np.save(sub / "a_mi.npy", a_np)
        np.save(sub / "b_mi.npy", b_np)
        np.save(sub / "ref_mi.npy", ref_mi)

        worker = (
            "import os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "sub, plug = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "def mk(mp, uri):\n"
            "    os.environ['LITENPU_DEVICE_URI'] = uri\n"
            "    so = ort.SessionOptions()\n"
            "    so.register_custom_ops_library(str(plug))\n"
            "    return ort.InferenceSession(str(mp), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "x_wg = np.load(sub / 'x_wg.npy')\n"
            "s_ref = mk(sub / 'wg_ser.onnx', 'mock://1?features=15&onchip_kb=64')\n"
            "ref_wg = s_ref.run(None, {'X': x_wg})[0]\n"
            "del s_ref\n"
            "# 2-shard model gracefully runs in 1-core wave mode on mock://1\n"
            "s_1c = mk(sub / 'wg_s2.onnx', 'mock://1?features=15&onchip_kb=64')\n"
            "np.testing.assert_array_equal(s_1c.run(None, {'X': x_wg})[0], ref_wg)\n"
            "del s_1c\n"
            "# 4-shard model gracefully runs in 2x2 waves on mock://2\n"
            "s_4s = mk(sub / 'wg_s4.onnx', 'mock://2?features=15&onchip_kb=64')\n"
            "np.testing.assert_array_equal(s_4s.run(None, {'X': x_wg})[0], ref_wg)\n"
            "del s_4s\n"
            "# batch_split_max_chunk=2 on B=5\n"
            "x_b5 = np.load(sub / 'x_cnn_b5.npy')\n"
            "s_c = mk(sub / 'cnn_chunk2.onnx', 'mock://2?features=15&onchip_kb=64')\n"
            "ref_b5 = np.concatenate([s_c.run(None, {'X': x_b5[i:i+1]})[0] for i in range(5)], axis=0)\n"
            "np.testing.assert_array_equal(s_c.run(None, {'X': x_b5})[0], ref_b5)\n"
            "del s_c\n"
            "# Multi-input ROW_STRIP 0-ULP parity vs generalized Python reference emulator\n"
            "s_mi = mk(sub / 'mi_rs.onnx', 'mock://2?features=15&onchip_kb=64')\n"
            "got_mi = s_mi.run(None, {'A': np.load(sub / 'a_mi.npy'), 'B': np.load(sub / 'b_mi.npy')})[0]\n"
            "np.testing.assert_array_equal(got_mi, np.load(sub / 'ref_mi.npy'))\n"
            "del s_mi\n"
            "print('STAGE2_WAVE_CHUNK_MI_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(sub), str(self.mock_dir / "liblitenpu_ort.so")],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Stage 2 wave/chunk/multi-input test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("STAGE2_WAVE_CHUNK_MI_OK", proc.stdout)

    def test_all_ort_parallel_modes_live_hw(self) -> None:
        hw_uri = os.environ.get("LITENPU_HW_URI", "").strip()
        hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
        if not hw_uri or not hw_dir:
            self.skipTest("set LITENPU_HW_URI and LITENPU_HW_BUILD_DIR for live FPGA check")
        hw_path = Path(hw_dir)
        plugin_so = hw_path / "liblitenpu_ort.so"
        if not plugin_so.is_file():
            self.skipTest(f"missing {plugin_so}")
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_modes_suite(
            hw_cfg,
            plugin_so,
            hw_uri,
            "live_xcku5p",
            is_live_hw=True,
        )


if __name__ == "__main__":
    unittest.main()
