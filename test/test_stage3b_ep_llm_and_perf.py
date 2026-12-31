#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3B Wave 3B-3b (A6.3) Python/LLM Plugin EP Integration & Host Benchmark Suite.

Verifies:
  1. `adapters/onnxruntime/run_ort_litenpu.py` CLI + reusable helpers (`ensure_plugin_ep_registered`,
     `create_litenpu_ort_session`, `run_session_with_device_iobinding`) across `custom_op`,
     `plugin_ep` (CPU tensors, `embed_mode=1` and `embed_mode=0`), and `plugin_ep --device-iobinding`,
     asserting 0-ULP exact equality against `GoldenTileEmulator`.
  2. Realistic mini-LLM decoder ONNX graph (embedding + RMSNorm/Cast wrapper + sibling W4
     `MatMulNBits` QKV/MLP islands + stateful KV-cache attention + residual adds + LM head)
     rewritten via `software/llm/export_from_onnx.py` into `custom_op`,
     `epcontext (embed_mode=1)`, and `epcontext (embed_mode=0)` and executed through
     `software/llm/backend/ort.py` (`LitenpuOrtRunner`) with 0-ULP parity across
     prefill (`M=8`), decode (`M=1`), greedy `generate()`, and `--ort-profile`.
  3. Default `custom_op` non-regression across `run_ort_litenpu.py` and `chat_llm.py`,
     plus simultaneous CustomOp + Plugin EP dual-export coexistence from `liblitenpu_ort_ep.so`.
  4. Reproducible host-scope (`mock://`) benchmark comparing:
       (a) `custom_op_cpu` (`liblitenpu_ort.so`, `com.litenpu::LiteNPUSubgraph`, CPU tensors),
       (b) `plugin_ep_cpu` (`liblitenpu_ort_ep.so`, `com.microsoft::EPContext`, CPU tensors),
       (c) `plugin_ep_device_iobinding` (`liblitenpu_ort_ep.so`, `com.microsoft::EPContext`,
           `DEVICE_ONLY` BOs via canonical ORT 1.32.0 `IoBinding`),
     recording median/p95 us/iter, throughput, speedup ratios, 0-ULP parity, and real steady-state
     H2C/C2H bytes via `LD_PRELOAD` BO interposer to
     `${LITENPU_BUILD_DIR:-build}/verify/stage3b/custom_op_vs_ep_host_bench.json`.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from litenpu.adapters import LITENPU_CUSTOM_OP_DOMAIN, LITENPU_CUSTOM_OP_NAME
from litenpu.adapters.onnxruntime import _ep_context_gen as epc
from litenpu.adapters.onnxruntime import ep_context, ep_partitioner, run_ort_litenpu
from litenpu.common import HWFeature, HardwareConfig, get_build_dir
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.software.llm import export_from_onnx
from litenpu.software.llm.backend import ort as ort_backend
from litenpu.software.llm.common.quant_compile import (
    pack_ort_u4_zero_points,
    quantize_w4_group_asym,
)
from litenpu.software.llm.frontend import cli as llm_cli
from litenpu.tools import check_layers
from test.harness.llm_fixtures import write_minimal_hf_tokenizer


_REPO_ROOT = Path(__file__).resolve().parent.parent
_MOCK_DIR = get_build_dir("stage3b_mock")
_TMP_ROOT = get_build_dir("stage3b_builds", "test_ep_llm_and_perf")
_BENCH_JSON_PATH = get_build_dir("verify", "stage3b", "custom_op_vs_ep_host_bench.json")
_EP_NAME = epc.EPC_SOURCE_CANONICAL


def _hw_cfg_cnn(num_engines: int = 1) -> HardwareConfig:
    return HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        num_engines=num_engines,
        onchip_arena_bytes=64 * 1024,
        features=HWFeature.CNN,
    )


def _hw_cfg_full(num_engines: int = 1) -> HardwareConfig:
    return HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        num_engines=num_engines,
        onchip_arena_bytes=64 * 1024,
        features=HWFeature.FULL,
    )


def _write_csr_hw_dir(dst_dir: Path, hw_cfg: HardwareConfig) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "hw_config": {
            "tile_m": int(hw_cfg.tile_m),
            "tile_n": int(hw_cfg.tile_n),
            "tile_k": int(hw_cfg.tile_k),
            "simd_k": int(hw_cfg.simd_k),
            "lanes_n": int(hw_cfg.lanes_n),
            "dma_bus_width": int(hw_cfg.dma_bus_width),
            "num_engines": int(hw_cfg.num_engines),
            "onchip_arena_bytes": int(hw_cfg.onchip_arena_bytes),
            "features": str(hw_cfg.features_expr),
        }
    }
    (dst_dir / "hw_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dst_dir


def _build_qdq_gemm_f32_onnx(m: int = 16, k: int = 32, n: int = 32, *, seed: int = 3101) -> onnx.ModelProto:
    """Build a pure-HW INT8 QDQ GEMM with FP32 ONNX graph IO."""
    rng = np.random.default_rng(seed)
    w_q = rng.integers(-40, 41, size=(k, n), dtype=np.int8)
    inits = [
        helper.make_tensor("x_scale", TensorProto.FLOAT, [], np.array(0.0625, np.float32).tobytes(), raw=True),
        helper.make_tensor("x_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("w_q", TensorProto.INT8, [k, n], w_q.tobytes(), raw=True),
        helper.make_tensor("w_scale", TensorProto.FLOAT, [], np.array(0.03125, np.float32).tobytes(), raw=True),
        helper.make_tensor("w_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("y_scale", TensorProto.FLOAT, [], np.array(0.125, np.float32).tobytes(), raw=True),
        helper.make_tensor("y_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "x_scale", "x_zp"], ["X_q"]),
        helper.make_node("DequantizeLinear", ["X_q", "x_scale", "x_zp"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["W_dq"]),
        helper.make_node("MatMul", ["X_dq", "W_dq"], ["Y_fp"]),
        helper.make_node("QuantizeLinear", ["Y_fp", "y_scale", "y_zp"], ["Y_q"]),
        helper.make_node("DequantizeLinear", ["Y_q", "y_scale", "y_zp"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        f"qdq_gemm_f32_{m}x{k}x{n}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _build_native_int8_gemm_onnx(m: int = 32, k: int = 128, n: int = 128, *, seed: int = 3401) -> onnx.ModelProto:
    """Build a pure-HW INT8 GEMM with native INT8 ONNX IO (eligible for direct DEVICE_ONLY BO path)."""
    rng = np.random.default_rng(seed)
    w_q = rng.integers(-32, 33, size=(k, n), dtype=np.int8)
    inits = [
        helper.make_tensor("x_scale", TensorProto.FLOAT, [], np.array(0.0625, np.float32).tobytes(), raw=True),
        helper.make_tensor("x_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("w_q", TensorProto.INT8, [k, n], w_q.tobytes(), raw=True),
        helper.make_tensor("w_scale", TensorProto.FLOAT, [], np.array(0.03125, np.float32).tobytes(), raw=True),
        helper.make_tensor("w_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("y_scale", TensorProto.FLOAT, [], np.array(0.25, np.float32).tobytes(), raw=True),
        helper.make_tensor("y_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "x_scale", "x_zp"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["W_dq"]),
        helper.make_node("MatMul", ["X_dq", "W_dq"], ["Y_fp"]),
        helper.make_node("QuantizeLinear", ["Y_fp", "y_scale", "y_zp"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        f"native_i8_gemm_{m}x{k}x{n}",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m, k])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [m, n])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _build_realistic_mini_llm_onnx(src_dir: Path) -> Path:
    """Build a realistic mini-LLM decoder ONNX with RMSNorm+Cast, W4 QKV/MLP, KV-cache attention, residual & LM head."""
    src_dir.mkdir(parents=True, exist_ok=True)
    hidden = 64
    vocab = 128
    bs = 32
    n_blocks = hidden // bs
    rng = np.random.default_rng(202632)

    write_minimal_hf_tokenizer(src_dir, vocab_size=vocab)

    emb = rng.normal(0.0, 0.25, size=(vocab, hidden)).astype(np.float32)
    rms_w = rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32)
    lm_w = rng.normal(0.0, 0.12, size=(hidden, vocab)).astype(np.float32)
    # Keep EOS token (id=2) suppressed so greedy decode consistently runs all requested steps.
    lm_w[:, 2] -= 2.0

    def _add_nbits(
        inits_list: list[onnx.TensorProto],
        prefix: str,
        seed_off: int,
    ) -> tuple[str, str, str]:
        w_fp = np.random.default_rng(202632 + seed_off).normal(0.0, 0.14, size=(hidden, hidden)).astype(np.float32)
        b_q, s_q, z_q = quantize_w4_group_asym(w_fp, block_size=bs)
        zp_ort = pack_ort_u4_zero_points(z_q, hidden, n_blocks)
        bn, sn, zn = f"{prefix}_B", f"{prefix}_S", f"{prefix}_Z"
        inits_list.extend([
            numpy_helper.from_array(b_q, bn),
            numpy_helper.from_array(s_q, sn),
            numpy_helper.from_array(zp_ort, zn),
        ])
        return bn, sn, zn

    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(emb, "embed_w"),
        numpy_helper.from_array(rms_w, "rms_w"),
        numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "rms_eps"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis_1"),
        numpy_helper.from_array(np.array(1.0 / np.sqrt(float(hidden)), dtype=np.float32), "inv_sqrt_d"),
        numpy_helper.from_array(lm_w, "lm_w"),
    ]
    q_b, q_s, q_z = _add_nbits(inits, "q_proj", 1)
    k_b, k_s, k_z = _add_nbits(inits, "k_proj", 2)
    v_b, v_s, v_z = _add_nbits(inits, "v_proj", 3)
    g_b, g_s, g_z = _add_nbits(inits, "gate_proj", 4)
    u_b, u_s, u_z = _add_nbits(inits, "up_proj", 5)
    d_b, d_s, d_z = _add_nbits(inits, "down_proj", 6)

    nodes = [
        # 1. Token embedding
        helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0, name="embed"),
        # 2. Host RMSNorm + FP16 Cast round-trip wrapper before QKV island
        helper.make_node("Mul", ["h0", "h0"], ["h0_sq"], name="rms_sq"),
        helper.make_node("ReduceMean", ["h0_sq"], ["h0_ms"], axes=[-1], keepdims=1, name="rms_mean"),
        helper.make_node("Add", ["h0_ms", "rms_eps"], ["h0_ms_eps"], name="rms_add_eps"),
        helper.make_node("Sqrt", ["h0_ms_eps"], ["h0_rms"], name="rms_sqrt"),
        helper.make_node("Div", ["h0", "h0_rms"], ["h0_norm"], name="rms_div"),
        helper.make_node("Mul", ["h0_norm", "rms_w"], ["h_norm_f32"], name="rms_scale"),
        helper.make_node("Cast", ["h_norm_f32"], ["h_norm_f16"], to=int(TensorProto.FLOAT16), name="cast_to_f16"),
        helper.make_node("Cast", ["h_norm_f16"], ["h_norm"], to=int(TensorProto.FLOAT), name="cast_to_f32"),
        # 3. Sibling W4 Q/K/V projections (fused into 1 multi-output island)
        helper.make_node(
            "MatMulNBits", ["h_norm", q_b, q_s, q_z], ["q_out"],
            name="q_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
        ),
        helper.make_node(
            "MatMulNBits", ["h_norm", k_b, k_s, k_z], ["k_out"],
            name="k_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
        ),
        helper.make_node(
            "MatMulNBits", ["h_norm", v_b, v_s, v_z], ["v_out"],
            name="v_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
        ),
        # 4. Host stateful KV-cache scaled dot-product attention
        helper.make_node("Unsqueeze", ["q_out", "axis_1"], ["q_4d"], name="q_unsq"),
        helper.make_node("Unsqueeze", ["k_out", "axis_1"], ["k_4d"], name="k_unsq"),
        helper.make_node("Unsqueeze", ["v_out", "axis_1"], ["v_4d"], name="v_unsq"),
        helper.make_node("Concat", ["past_key_values.0.key", "k_4d"], ["present.0.key"], axis=2, name="kv_cat_k"),
        helper.make_node("Concat", ["past_key_values.0.value", "v_4d"], ["present.0.value"], axis=2, name="kv_cat_v"),
        helper.make_node("Transpose", ["present.0.key"], ["k_t"], perm=[0, 1, 3, 2], name="k_trans"),
        helper.make_node("MatMul", ["q_4d", "k_t"], ["attn_scores"], name="attn_qk"),
        helper.make_node("Mul", ["attn_scores", "inv_sqrt_d"], ["attn_scaled"], name="attn_scale"),
        helper.make_node("Softmax", ["attn_scaled"], ["attn_probs"], axis=-1, name="attn_softmax"),
        helper.make_node("MatMul", ["attn_probs", "present.0.value"], ["attn_ctx4d"], name="attn_av"),
        helper.make_node("Squeeze", ["attn_ctx4d", "axis_1"], ["attn_out"], name="attn_sq"),
        # 5. Host residual add
        helper.make_node("Add", ["h0", "attn_out"], ["h_res1"], name="res_add_1"),
        # 6. Sibling W4 MLP gate/up + SiLU + W4 down_proj + residual add
        helper.make_node(
            "MatMulNBits", ["h_res1", g_b, g_s, g_z], ["gate_out"],
            name="gate_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
        ),
        helper.make_node(
            "MatMulNBits", ["h_res1", u_b, u_s, u_z], ["up_out"],
            name="up_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
        ),
        helper.make_node("Sigmoid", ["gate_out"], ["gate_sig"], name="mlp_sig"),
        helper.make_node("Mul", ["gate_out", "gate_sig"], ["gate_silu"], name="mlp_silu"),
        helper.make_node("Mul", ["gate_silu", "up_out"], ["mlp_act"], name="mlp_mul"),
        helper.make_node(
            "MatMulNBits", ["mlp_act", d_b, d_s, d_z], ["mlp_out"],
            name="down_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
        ),
        helper.make_node("Add", ["h_res1", "mlp_out"], ["h_final"], name="res_add_2"),
        # 7. Host LM head
        helper.make_node("MatMul", ["h_final", "lm_w"], ["logits"], name="lm_head_host"),
    ]

    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch_size", 1, "past_len", hidden]),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, ["batch_size", 1, "past_len", hidden]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab]),
        helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, ["batch_size", 1, "total_len", hidden]),
        helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, ["batch_size", 1, "total_len", hidden]),
    ]
    graph = helper.make_graph(nodes, "stage3b_mini_llm_decoder", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )
    onnx_path = src_dir / "model_q4.onnx"
    onnx.save(model, str(onnx_path))

    cfg = {
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": hidden,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return onnx_path


# Test-only LD_PRELOAD BO I/O & sync interposer for real H2C / C2H byte accounting ----------------

_BENCH_INTERPOSER_MAP = """LITENPU_1.0 {
  global:
    litenpu_bo_sync;
    litenpu_bo_sync_range;
    litenpu_bench_io_reset;
    litenpu_bench_io_get;
};
LITENPU_1.1 {
  global:
    litenpu_bo_write;
    litenpu_bo_read;
} LITENPU_1.0;
"""

_BENCH_INTERPOSER_C = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

typedef struct litenpu_device litenpu_device_t;
typedef struct litenpu_bo     litenpu_bo_t;

#define LP_SYNC_TO_DEV   (1u << 0)
#define LP_SYNC_FROM_DEV (1u << 1)

typedef int (*bo_write_fn)(litenpu_device_t *, litenpu_bo_t *, uint64_t, const void *, uint64_t);
typedef int (*bo_read_fn)(litenpu_device_t *, litenpu_bo_t *, uint64_t, void *, uint64_t);
typedef int (*bo_sync_fn)(litenpu_device_t *, litenpu_bo_t *, uint32_t);
typedef int (*bo_sync_range_fn)(litenpu_device_t *, litenpu_bo_t *, uint64_t, uint64_t, uint32_t);

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_bo_write_calls = 0u;
static uint64_t g_bo_write_bytes = 0u;
static uint64_t g_bo_read_calls  = 0u;
static uint64_t g_bo_read_bytes  = 0u;
static uint64_t g_sync_h2c_calls = 0u;
static uint64_t g_sync_h2c_bytes = 0u;
static uint64_t g_sync_c2h_calls = 0u;
static uint64_t g_sync_c2h_bytes = 0u;
static uint64_t g_sync_full_calls = 0u;

static void *resolve_next_sym(const char *sym, const char *ver)
{
    void *p = dlvsym(RTLD_NEXT, sym, ver);
    if (p == NULL) {
        p = dlsym(RTLD_NEXT, sym);
    }
    return p;
}

int litenpu_bo_write(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes)
{
    bo_write_fn real_fn = (bo_write_fn)(uintptr_t)resolve_next_sym("litenpu_bo_write", "LITENPU_1.1");
    int rc = real_fn(dev, bo, dst_offset, src_host, size_bytes);
    if (rc == 0) {
        pthread_mutex_lock(&g_mu);
        g_bo_write_calls += 1u;
        g_bo_write_bytes += size_bytes;
        pthread_mutex_unlock(&g_mu);
    }
    return rc;
}

int litenpu_bo_read(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes)
{
    bo_read_fn real_fn = (bo_read_fn)(uintptr_t)resolve_next_sym("litenpu_bo_read", "LITENPU_1.1");
    int rc = real_fn(dev, bo, src_offset, dst_host, size_bytes);
    if (rc == 0) {
        pthread_mutex_lock(&g_mu);
        g_bo_read_calls += 1u;
        g_bo_read_bytes += size_bytes;
        pthread_mutex_unlock(&g_mu);
    }
    return rc;
}

int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)
{
    bo_sync_fn real_fn = (bo_sync_fn)(uintptr_t)resolve_next_sym("litenpu_bo_sync", "LITENPU_1.0");
    int rc = real_fn(dev, bo, dir);
    if (rc == 0) {
        pthread_mutex_lock(&g_mu);
        g_sync_full_calls += 1u;
        pthread_mutex_unlock(&g_mu);
    }
    return rc;
}

int litenpu_bo_sync_range(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir)
{
    bo_sync_range_fn real_fn = (bo_sync_range_fn)(uintptr_t)resolve_next_sym("litenpu_bo_sync_range", "LITENPU_1.0");
    int rc = real_fn(dev, bo, offset_bytes, size_bytes, dir);
    if (rc == 0) {
        pthread_mutex_lock(&g_mu);
        if ((dir & LP_SYNC_TO_DEV) != 0u) {
            g_sync_h2c_calls += 1u;
            g_sync_h2c_bytes += size_bytes;
        }
        if ((dir & LP_SYNC_FROM_DEV) != 0u) {
            g_sync_c2h_calls += 1u;
            g_sync_c2h_bytes += size_bytes;
        }
        pthread_mutex_unlock(&g_mu);
    }
    return rc;
}

void litenpu_bench_io_reset(void)
{
    pthread_mutex_lock(&g_mu);
    g_bo_write_calls = 0u;
    g_bo_write_bytes = 0u;
    g_bo_read_calls  = 0u;
    g_bo_read_bytes  = 0u;
    g_sync_h2c_calls = 0u;
    g_sync_h2c_bytes = 0u;
    g_sync_c2h_calls = 0u;
    g_sync_c2h_bytes = 0u;
    g_sync_full_calls = 0u;
    pthread_mutex_unlock(&g_mu);
}

void litenpu_bench_io_get(uint64_t out9[9])
{
    pthread_mutex_lock(&g_mu);
    out9[0] = g_bo_write_calls;
    out9[1] = g_bo_write_bytes;
    out9[2] = g_bo_read_calls;
    out9[3] = g_bo_read_bytes;
    out9[4] = g_sync_h2c_calls;
    out9[5] = g_sync_h2c_bytes;
    out9[6] = g_sync_c2h_calls;
    out9[7] = g_sync_c2h_bytes;
    out9[8] = g_sync_full_calls;
    pthread_mutex_unlock(&g_mu);
}
'''


_BENCH_SUBPROC_PY = r'''
import ctypes
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort

custom_so, ep_so, custom_onnx, ep_onnx, in_npy, golden_npy, warmup_s, iters_s = sys.argv[1:9]
warmup = int(warmup_s)
iters = int(iters_s)

libc = ctypes.CDLL(None)
io_reset = libc.litenpu_bench_io_reset
io_get = libc.litenpu_bench_io_get
io_get.argtypes = [ctypes.POINTER(ctypes.c_uint64)]

def snap_io():
    arr = (ctypes.c_uint64 * 9)()
    io_get(arr)
    vals = [int(arr[i]) for i in range(9)]
    return {
        "bo_write_calls": vals[0],
        "bo_write_bytes": vals[1],
        "bo_read_calls": vals[2],
        "bo_read_bytes": vals[3],
        "sync_h2c_calls": vals[4],
        "sync_h2c_bytes": vals[5],
        "sync_c2h_calls": vals[6],
        "sync_c2h_bytes": vals[7],
        "sync_full_calls": vals[8],
        "h2c_calls": vals[0] + vals[4],
        "h2c_bytes": vals[1] + vals[5],
        "c2h_calls": vals[2] + vals[6],
        "c2h_bytes": vals[3] + vals[7],
        "sync_calls": vals[4] + vals[6] + vals[8],
    }

def summarize(mode, dso_name, op_schema, binding, times_ns, io_stats, got_arr, golden_arr):
    us = np.asarray(times_ns, dtype=np.float64) / 1000.0
    total_s = float(np.sum(times_ns)) / 1e9
    max_diff = int(np.max(np.abs(got_arr.astype(np.int32) - golden_arr.astype(np.int32))))
    zero_ulp = bool(np.array_equal(got_arr, golden_arr))
    return {
        "mode": mode,
        "dso": dso_name,
        "op_schema": op_schema,
        "tensor_binding": binding,
        "warmup_iters": warmup,
        "timed_iters": iters,
        "median_us": round(float(np.median(us)), 3),
        "p95_us": round(float(np.percentile(us, 95.0)), 3),
        "mean_us": round(float(np.mean(us)), 3),
        "min_us": round(float(np.min(us)), 3),
        "max_us": round(float(np.max(us)), 3),
        "throughput_iter_per_s": round(float(iters) / max(total_s, 1e-12), 2),
        "steady_state_h2c_calls": int(io_stats["h2c_calls"]),
        "steady_state_h2c_bytes": int(io_stats["h2c_bytes"]),
        "steady_state_h2c_bytes_per_iter": round(float(io_stats["h2c_bytes"]) / max(iters, 1), 2),
        "steady_state_c2h_calls": int(io_stats["c2h_calls"]),
        "steady_state_c2h_bytes": int(io_stats["c2h_bytes"]),
        "steady_state_c2h_bytes_per_iter": round(float(io_stats["c2h_bytes"]) / max(iters, 1), 2),
        "steady_state_sync_calls": int(io_stats["sync_calls"]),
        "steady_state_bo_write_bytes": int(io_stats["bo_write_bytes"]),
        "steady_state_bo_read_bytes": int(io_stats["bo_read_bytes"]),
        "steady_state_sync_h2c_bytes": int(io_stats["sync_h2c_bytes"]),
        "steady_state_sync_c2h_bytes": int(io_stats["sync_c2h_bytes"]),
        "max_abs_diff": max_diff,
        "zero_ulp": zero_ulp,
    }

x_i8 = np.ascontiguousarray(np.load(in_npy))
golden_i8 = np.ascontiguousarray(np.load(golden_npy))
results = {}

# 1. custom_op_cpu (liblitenpu_ort.so + com.litenpu::LiteNPUSubgraph + CPU tensors)
os.environ["LITENPU_DEVICE_URI"] = "mock://"
so_custom = ort.SessionOptions()
so_custom.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
so_custom.register_custom_ops_library(custom_so)
sess_custom = ort.InferenceSession(custom_onnx, sess_options=so_custom, providers=["CPUExecutionProvider"])
for _ in range(warmup):
    sess_custom.run(["Y"], {"X": x_i8})
io_reset()
t_custom = []
out_custom = None
for _ in range(iters):
    t0 = time.perf_counter_ns()
    out_custom = sess_custom.run(["Y"], {"X": x_i8})[0]
    t_custom.append(time.perf_counter_ns() - t0)
io_custom = snap_io()
results["custom_op_cpu"] = summarize(
    "custom_op_cpu",
    "liblitenpu_ort.so",
    "com.litenpu::LiteNPUSubgraph",
    "cpu",
    t_custom,
    io_custom,
    np.asarray(out_custom),
    golden_i8,
)
del sess_custom

# 2. Register Plugin EP once (liblitenpu_ort_ep.so -> LiteNPUExecutionProvider)
ort.register_execution_provider_library("LiteNPUExecutionProvider", ep_so)
ep_dev = [d for d in ort.get_ep_devices() if d.ep_name == "LiteNPUExecutionProvider"][0]
so_ep = ort.SessionOptions()
so_ep.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
so_ep.add_provider_for_devices([ep_dev], {"device_uri": "mock://", "fallback_policy": "disabled"})
sess_ep = ort.InferenceSession(ep_onnx, sess_options=so_ep)

# 2a. plugin_ep_cpu (CPU tensors)
for _ in range(warmup):
    sess_ep.run(["Y"], {"X": x_i8})
io_reset()
t_ep_cpu = []
out_ep_cpu = None
for _ in range(iters):
    t0 = time.perf_counter_ns()
    out_ep_cpu = sess_ep.run(["Y"], {"X": x_i8})[0]
    t_ep_cpu.append(time.perf_counter_ns() - t0)
io_ep_cpu = snap_io()
results["plugin_ep_cpu"] = summarize(
    "plugin_ep_cpu",
    "liblitenpu_ort_ep.so",
    "com.microsoft::EPContext",
    "cpu",
    t_ep_cpu,
    io_ep_cpu,
    np.asarray(out_ep_cpu),
    golden_i8,
)

# 2b. plugin_ep_device_iobinding (DEVICE_ONLY BOs via canonical ORT 1.32.0 IoBinding)
mi = ep_dev.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
ov_cpu = ort.OrtValue.ortvalue_from_numpy(x_i8)
ov_in = ort.OrtValue.ortvalue_from_shape_and_type(list(x_i8.shape), x_i8.dtype, memory_info=mi)
ov_out = ort.OrtValue.ortvalue_from_shape_and_type(list(golden_i8.shape), golden_i8.dtype, memory_info=mi)
ort.copy_tensors([ov_cpu], [ov_in])
iob = sess_ep.io_binding()
iob.bind_ortvalue_input("X", ov_in)
iob.bind_ortvalue_output("Y", ov_out)
for _ in range(warmup):
    sess_ep.run_with_iobinding(iob)
io_reset()
t_ep_iob = []
for _ in range(iters):
    t0 = time.perf_counter_ns()
    sess_ep.run_with_iobinding(iob)
    t_ep_iob.append(time.perf_counter_ns() - t0)
io_ep_iob = snap_io()
out_ep_iob = np.asarray(ov_out.numpy())
results["plugin_ep_device_iobinding"] = summarize(
    "plugin_ep_device_iobinding",
    "liblitenpu_ort_ep.so",
    "com.microsoft::EPContext",
    "device_iobinding",
    t_ep_iob,
    io_ep_iob,
    out_ep_iob,
    golden_i8,
)

del ov_cpu, ov_in, ov_out, iob, sess_ep
ort.unregister_execution_provider_library("LiteNPUExecutionProvider")
print("BENCH_JSON:" + json.dumps(results))
'''


class TestStage3BEpLlmAndPerf(unittest.TestCase):
    """Wave 3B-3b (A6.3) Python/LLM Plugin EP integration & host benchmark tests."""

    cc: str | None = None
    custom_so: Path = _MOCK_DIR / "liblitenpu_ort.so"
    ep_so: Path = _MOCK_DIR / "liblitenpu_ort_ep.so"
    ep_dev: object | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = shutil.which("gcc") or shutil.which("cc")
        if cls.cc is None:
            raise RuntimeError("Host C compiler (gcc/cc) is required")
        _MOCK_DIR.mkdir(parents=True, exist_ok=True)
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)

        if not (
            (_MOCK_DIR / "liblitenpu.so").is_file()
            and cls.custom_so.is_file()
            and cls.ep_so.is_file()
        ):
            probe = subprocess.run(
                ["bash", "-c", 'set -euo pipefail; source env.sh; printf "%s" "${ORT_INCLUDE_DIR:-}"'],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            inc = probe.stdout.strip()
            if not inc or not (Path(inc) / "onnxruntime_ep_c_api.h").is_file():
                raise RuntimeError("ORT >= 1.23.0 C Plugin EP headers not found via source env.sh")
            env = os.environ.copy()
            env["ORT_INCLUDE_DIR"] = inc
            proc = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    f"OUT_DIR={_MOCK_DIR}",
                    "all",
                    "ort_plugin",
                    "ort_plugin_ep",
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Mock driver + plugin build failed (rc={proc.returncode}):\n{proc.stderr}"
                )

        cls.ep_dev = run_ort_litenpu.ensure_plugin_ep_registered(cls.ep_so)

    # 1. run_ort_litenpu.py CLI & Helpers: custom_op vs plugin_ep (CPU & Device IoBinding) --------

    def test_01_run_ort_litenpu_custom_op_vs_plugin_ep(self) -> None:
        hw_cfg = _hw_cfg_cnn()

        # Idempotent registration check: calling ensure_plugin_ep_registered repeatedly is safe.
        dev_a = run_ort_litenpu.ensure_plugin_ep_registered(self.ep_so)
        dev_b = run_ort_litenpu.ensure_plugin_ep_registered(self.ep_so)
        self.assertEqual(dev_a.ep_name, _EP_NAME)
        self.assertEqual(dev_b.ep_name, _EP_NAME)

        # Sibling auto-resolution: passing liblitenpu_ort.so resolves sibling liblitenpu_ort_ep.so.
        resolved_ep = run_ort_litenpu.resolve_ep_plugin_path(None, plugin_path=self.custom_so)
        self.assertEqual(resolved_ep.resolve(), self.ep_so.resolve())

        with tempfile.TemporaryDirectory(dir=str(_TMP_ROOT)) as td_str:
            td = Path(td_str)
            hw_dir = _write_csr_hw_dir(td / "hw", hw_cfg)

            # 1a. Built-in --mixed (Conv+Relu+Flatten+Gemm on NPU + CPU PRelu): custom_op vs plugin_ep
            for label, argv in (
                (
                    "mixed_custom_op",
                    [
                        "--mixed",
                        "--uri",
                        "mock://",
                        "--plugin",
                        str(self.custom_so),
                        "--csr-csv",
                        str(hw_dir),
                        "--work-dir",
                        str(td / "w_custom"),
                    ],
                ),
                (
                    "mixed_plugin_ep_emb1",
                    [
                        "--mixed",
                        "--execution-provider",
                        "plugin_ep",
                        "--uri",
                        "mock://",
                        "--ep-plugin",
                        str(self.ep_so),
                        "--csr-csv",
                        str(hw_dir),
                        "--ep-embed-mode",
                        "1",
                        "--work-dir",
                        str(td / "w_ep1"),
                    ],
                ),
                (
                    "mixed_plugin_ep_emb0_sibling",
                    [
                        "--mixed",
                        "--execution-provider",
                        "plugin_ep",
                        "--uri",
                        "mock://",
                        "--plugin",
                        str(self.custom_so),
                        "--csr-csv",
                        str(hw_dir),
                        "--ep-embed-mode",
                        "0",
                        "--save-partitioned",
                        str(td / "w_ep0" / "part.onnx"),
                        "--work-dir",
                        str(td / "w_ep0"),
                    ],
                ),
                (
                    "mixed_plugin_ep_device_iobinding",
                    [
                        "--mixed",
                        "--execution-provider",
                        "plugin_ep",
                        "--device-iobinding",
                        "--uri",
                        "mock://",
                        "--ep-plugin",
                        str(self.ep_so),
                        "--csr-csv",
                        str(hw_dir),
                        "--work-dir",
                        str(td / "w_iob"),
                    ],
                ),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_ort_litenpu.main(argv)
                self.assertEqual(rc, 0, f"{label} failed (rc={rc}):\n{buf.getvalue()}")
                self.assertIn("max_abs_diff=0", buf.getvalue(), f"{label} expected 0-ULP: {buf.getvalue()}")

            # 1b. Pure-HW quantized QDQ model (--model) + direct helper 0-ULP comparison
            qdq_model = _build_qdq_gemm_f32_onnx(16, 32, 32, seed=3101)
            qdq_path = td / "qdq_gemm.onnx"
            onnx.save(qdq_model, str(qdq_path))

            buf_c = io.StringIO()
            with contextlib.redirect_stdout(buf_c):
                rc_c = run_ort_litenpu.main([
                    "--model", str(qdq_path),
                    "--uri", "mock://",
                    "--plugin", str(self.custom_so),
                    "--csr-csv", str(hw_dir),
                ])
            self.assertEqual(rc_c, 0, buf_c.getvalue())

            buf_p = io.StringIO()
            with contextlib.redirect_stdout(buf_p):
                rc_p = run_ort_litenpu.main([
                    "--model", str(qdq_path),
                    "--execution-provider", "plugin_ep",
                    "--device-iobinding",
                    "--uri", "mock://",
                    "--ep-plugin", str(self.ep_so),
                    "--csr-csv", str(hw_dir),
                ])
            self.assertEqual(rc_p, 0, buf_p.getvalue())
            self.assertIn("execution_provider=plugin_ep", buf_p.getvalue())
            self.assertIn("iobinding=device", buf_p.getvalue())
            self.assertIn("max_abs_diff=0", buf_p.getvalue())

            # 1c. Native INT8 pure-HW model via reusable Python helpers (custom_op vs plugin_ep CPU vs Device IoBinding)
            i8_model = _build_native_int8_gemm_onnx(16, 32, 32, seed=3102)
            pkg_bytes = bytes(compile_onnx_to_package(i8_model, hw_config=hw_cfg).pkg_bytes)
            rng = np.random.default_rng(3102)
            x_i8 = rng.integers(-48, 49, size=(16, 32), dtype=np.int8)
            golden_i8 = np.asarray(GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run(x_i8)[0], dtype=np.int8)

            ep_nd = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=hw_cfg,
                embed_mode=1,
                node_name="helper_i8_epc",
            )
            ep_m = ep_context.build_ep_context_model(
                ep_node=ep_nd,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [16, 32])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 32])],
            )
            ep_m_path = td / "helper_i8_epc.onnx"
            onnx.save(ep_m, str(ep_m_path))

            custom_m = ep_partitioner.partition_onnx_for_litenpu(
                i8_model, hw_config=hw_cfg, output_format="custom_op"
            )
            custom_m_path = td / "helper_i8_custom.onnx"
            onnx.save(custom_m, str(custom_m_path))

            sess_c = run_ort_litenpu.create_litenpu_ort_session(
                custom_m_path,
                execution_provider="custom_op",
                plugin_path=self.custom_so,
                device_uri="mock://",
            )
            sess_ep = run_ort_litenpu.create_litenpu_ort_session(
                ep_m_path,
                execution_provider="plugin_ep",
                ep_plugin_path=self.ep_so,
                device_uri="mock://",
                engine_mask="0x1",
                fallback_policy="disabled",
            )
            out_c = np.asarray(sess_c.run(["Y"], {"X": x_i8})[0])
            out_ep_cpu = np.asarray(sess_ep.run(["Y"], {"X": x_i8})[0])
            out_ep_iob = run_ort_litenpu.run_session_with_device_iobinding(
                sess_ep, dev_a, ["Y"], {"X": x_i8}
            )[0]
            self.assertTrue(np.array_equal(out_c, golden_i8), "custom_op helper mismatch vs GoldenTileEmulator")
            self.assertTrue(np.array_equal(out_ep_cpu, golden_i8), "plugin_ep CPU helper mismatch vs GoldenTileEmulator")
            self.assertTrue(np.array_equal(out_ep_iob, golden_i8), "plugin_ep Device IoBinding helper mismatch vs GoldenTileEmulator")
            del sess_c, sess_ep

            # 1d. CLI validation guards: reject incompatible flag combinations cleanly.
            with self.assertRaises(SystemExit) as cm1:
                with contextlib.redirect_stderr(io.StringIO()):
                    run_ort_litenpu.main([
                        "--mixed",
                        "--execution-provider", "plugin_ep",
                        "--output-format", "custom_op",
                    ])
            self.assertEqual(cm1.exception.code, 2)

            with self.assertRaises(SystemExit) as cm2:
                with contextlib.redirect_stderr(io.StringIO()):
                    run_ort_litenpu.main([
                        "--mixed",
                        "--execution-provider", "custom_op",
                        "--device-iobinding",
                    ])
            self.assertEqual(cm2.exception.code, 2)

    # 2. Rewritten Mini-LLM (RMSNorm/Cast + W4 MatMulNBits + KV Attention) via LitenpuOrtRunner ---

    def test_02_rewritten_llm_epcontext_plugin_ep_0ulp(self) -> None:
        hw_cfg = _hw_cfg_full()

        with tempfile.TemporaryDirectory(dir=str(_TMP_ROOT)) as td_str:
            td = Path(td_str)
            src_dir = td / "mini_llm_src"
            src_onnx = _build_realistic_mini_llm_onnx(src_dir)

            b_custom = td / "bundle_custom"
            b_ep_emb1 = td / "bundle_ep_emb1"
            b_ep_emb0 = td / "bundle_ep_emb0"

            export_from_onnx.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx,
                hw_cfg=hw_cfg,
                out_dir=b_custom,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="custom_op",
            )
            export_from_onnx.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx,
                hw_cfg=hw_cfg,
                out_dir=b_ep_emb1,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="epcontext",
                ep_embed_mode=1,
            )
            export_from_onnx.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx,
                hw_cfg=hw_cfg,
                out_dir=b_ep_emb0,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="epcontext",
                ep_embed_mode=0,
            )

            # Confirm real EPContext islands were emitted in both embed modes.
            for bdir, mode in ((b_ep_emb1, 1), (b_ep_emb0, 0)):
                m_check = onnx.load(str(bdir / "model.onnx"), load_external_data=False)
                ep_nodes = [n for n in m_check.graph.node if ep_context.is_litenpu_ep_context_node(n)]
                self.assertGreaterEqual(len(ep_nodes), 3, f"Expected >=3 EPContext islands (embed_mode={mode})")

            uri = "mock://?features=15"
            prefill_tokens = [1, 7, 13, 21, 34, 55, 89, 12]       # M = 8 exact prefill tier
            decode_tokens = [19, 42, 63, 77, 11, 29, 51, 88]      # M = 1 x 8 steps (activates MemoryPatternPlanner)

            prof_dir = td / "ort_prof_ep"
            with (
                ort_backend.LitenpuOrtRunner(
                    b_custom,
                    self.custom_so,
                    uri,
                    execution_provider="custom_op",
                ) as r_custom,
                ort_backend.LitenpuOrtRunner(
                    b_ep_emb1,
                    None,
                    uri,
                    execution_provider="plugin_ep",
                    ep_plugin_so=self.ep_so,
                    fallback_policy="disabled",
                    enable_ort_profile=True,
                    ort_profile_dir=prof_dir,
                ) as r_ep1,
                ort_backend.LitenpuOrtRunner(
                    b_ep_emb0,
                    self.custom_so,  # omit ep_plugin_so -> auto-resolve sibling liblitenpu_ort_ep.so
                    uri,
                    execution_provider="plugin_ep",
                    fallback_policy="disabled",
                ) as r_ep0,
            ):
                st_c = r_custom.init_states()
                st_1 = r_ep1.init_states()
                st_0 = r_ep0.init_states()

                # Prefill (M = 8)
                lg_c, st_c = r_custom.run_step(prefill_tokens, 0, st_c)
                lg_1, st_1 = r_ep1.run_step(prefill_tokens, 0, st_1)
                lg_0, st_0 = r_ep0.run_step(prefill_tokens, 0, st_0)

                np.testing.assert_array_equal(
                    lg_1.view(np.uint32), lg_c.view(np.uint32),
                    "Prefill (M=8) embed_mode=1 logits 0-ULP mismatch vs CustomOp",
                )
                np.testing.assert_array_equal(
                    lg_0.view(np.uint32), lg_c.view(np.uint32),
                    "Prefill (M=8) embed_mode=0 logits 0-ULP mismatch vs CustomOp",
                )
                for k in st_c:
                    np.testing.assert_array_equal(
                        st_1[k].view(np.uint32), st_c[k].view(np.uint32),
                        f"Prefill (M=8) embed_mode=1 state {k} 0-ULP mismatch",
                    )
                    np.testing.assert_array_equal(
                        st_0[k].view(np.uint32), st_c[k].view(np.uint32),
                        f"Prefill (M=8) embed_mode=0 state {k} 0-ULP mismatch",
                    )

                # Decode (M = 1 x 8 steps under default ORT enable_mem_pattern=True)
                past_len = len(prefill_tokens)
                for step_idx, tok in enumerate(decode_tokens):
                    lg_c, st_c = r_custom.run_step([tok], past_len, st_c)
                    lg_1, st_1 = r_ep1.run_step([tok], past_len, st_1)
                    lg_0, st_0 = r_ep0.run_step([tok], past_len, st_0)
                    np.testing.assert_array_equal(
                        lg_1.view(np.uint32), lg_c.view(np.uint32),
                        f"Decode step {step_idx} (M=1) embed_mode=1 logits 0-ULP mismatch",
                    )
                    np.testing.assert_array_equal(
                        lg_0.view(np.uint32), lg_c.view(np.uint32),
                        f"Decode step {step_idx} (M=1) embed_mode=0 logits 0-ULP mismatch",
                    )
                    for k in st_c:
                        np.testing.assert_array_equal(
                            st_1[k].view(np.uint32), st_c[k].view(np.uint32),
                            f"Decode step {step_idx} embed_mode=1 state {k} mismatch",
                        )
                        np.testing.assert_array_equal(
                            st_0[k].view(np.uint32), st_c[k].view(np.uint32),
                            f"Decode step {step_idx} embed_mode=0 state {k} mismatch",
                        )
                    past_len += 1

                # End-to-end greedy generate() parity across all 3 runners.
                gen_c = r_custom.generate(
                    "hello fpga npu", max_new_tokens=4, temperature=0.0, raw_prompt=True, stream=False
                )
                gen_1 = r_ep1.generate(
                    "hello fpga npu", max_new_tokens=4, temperature=0.0, raw_prompt=True, stream=False
                )
                gen_0 = r_ep0.generate(
                    "hello fpga npu", max_new_tokens=4, temperature=0.0, raw_prompt=True, stream=False
                )
                self.assertEqual(gen_1["generated_ids"], gen_c["generated_ids"])
                self.assertEqual(gen_0["generated_ids"], gen_c["generated_ids"])
                self.assertEqual(gen_1["response"], gen_c["response"])
                self.assertEqual(gen_0["response"], gen_c["response"])
                self.assertEqual(gen_1.get("execution_provider"), "plugin_ep")
                self.assertEqual(gen_0.get("execution_provider"), "plugin_ep")
                self.assertNotIn("execution_provider", gen_c)

                # Verify ORT profiling works cleanly in plugin_ep mode with ZERO MemcpyFromHost/MemcpyToHost.
                prof_summary = r_ep1.end_ort_profiling()
                self.assertIsInstance(prof_summary, dict)
                assert prof_summary is not None
                self.assertEqual(prof_summary["status"], "ok")
                self.assertGreater(int(prof_summary["total_node_events"]), 0)
                self.assertEqual(
                    check_layers.find_absolute_paths_in_text(json.dumps(prof_summary), "ort_profile"),
                    [],
                )
                prof_files = sorted(prof_dir.glob("*.json"))
                self.assertGreaterEqual(len(prof_files), 1, f"Expected ORT profile JSON in {prof_dir}")
                raw_events = json.loads(prof_files[-1].read_text(encoding="utf-8"))
                memcpy_nodes = [
                    ev for ev in raw_events
                    if isinstance(ev, dict)
                    and ev.get("cat") == "Node"
                    and ev.get("args", {}).get("op_name") in ("MemcpyFromHost", "MemcpyToHost")
                ]
                self.assertEqual(
                    memcpy_nodes,
                    [],
                    f"Hybrid mini-LLM EPContext must have ZERO MemcpyFromHost/MemcpyToHost nodes, got: {memcpy_nodes}",
                )

            # Verify CLI main() end-to-end in plugin_ep mode with --json-out and --ort-profile.
            cli_json = td / "llm_ep_cli.json"
            cli_out = io.StringIO()
            with contextlib.redirect_stdout(cli_out):
                rc_cli = llm_cli.main([
                    "--backend", "ort",
                    "--mode", "run",
                    "--bundle-dir", str(b_ep_emb0),
                    "--execution-provider", "plugin_ep",
                    "--ep-plugin", str(self.ep_so),
                    "--uri", uri,
                    "--prompt", "hello fpga npu",
                    "--raw-prompt",
                    "--max-new-tokens", "4",
                    "--ort-profile",
                    "--json-out", str(cli_json),
                ])
            self.assertEqual(rc_cli, 0, cli_out.getvalue())
            cli_rep = json.loads(cli_json.read_text(encoding="utf-8"))
            self.assertEqual(cli_rep.get("execution_provider"), "plugin_ep")
            self.assertEqual(cli_rep["runs"][0]["generated_ids"], gen_c["generated_ids"])
            self.assertEqual(cli_rep["ort_profile"]["status"], "ok")
            self.assertEqual(
                check_layers.find_absolute_paths_in_text(cli_json.read_text(encoding="utf-8"), "llm_ep_cli.json"),
                [],
            )

    # 3. Default custom_op Non-Regression & Dual-Export Coexistence -------------------------------

    def test_03_genai_custom_op_non_regression(self) -> None:
        # 3a. Verify default CLI & Python API signatures remain strictly custom_op.
        args_run = run_ort_litenpu.build_arg_parser().parse_args([])
        self.assertEqual(args_run.execution_provider, "custom_op")
        self.assertEqual(args_run.output_format, "custom_op")
        self.assertFalse(args_run.device_iobinding)
        self.assertIsNone(args_run.ep_plugin)

        llm_parser = llm_cli.build_unified_arg_parser()
        args_llm = llm_parser.parse_args([
            "--bundle-dir", "bundle",
            "--plugin", "liblitenpu_ort.so",
        ])
        self.assertEqual(args_llm.execution_provider, "custom_op")
        self.assertIsNone(args_llm.ep_plugin)
        self.assertFalse(args_llm.use_host_iobinding)

        # Missing --plugin still errors (rc=2) in default custom_op mode when no plugin
        # can be auto-resolved, while plugin_ep mode allows omitting --plugin.
        with (
            mock.patch.object(
                llm_cli,
                "resolve_custom_op_plugin_path",
                side_effect=FileNotFoundError("plugin not found"),
            ),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            rc_missing = llm_cli.main(["--backend", "ort", "--mode", "run", "--bundle-dir", "bundle"])
        self.assertEqual(rc_missing, 2)

        args_llm_ep = llm_parser.parse_args([
            "--bundle-dir", "bundle",
            "--execution-provider", "plugin_ep",
            "--ep-plugin", "liblitenpu_ort_ep.so",
        ])
        self.assertEqual(args_llm_ep.execution_provider, "plugin_ep")
        self.assertIsNone(args_llm_ep.plugin)

        self.assertEqual(
            inspect.signature(ort_backend.LitenpuOrtRunner.__init__).parameters["execution_provider"].default,
            "custom_op",
        )
        self.assertEqual(
            inspect.signature(ort_backend.generate_text).parameters["execution_provider"].default,
            "custom_op",
        )
        self.assertEqual(
            inspect.signature(run_ort_litenpu.create_litenpu_ort_session).parameters["execution_provider"].default,
            "custom_op",
        )

        # 3b. Dual-export coexistence: CustomOp session + Plugin EP session running together
        # from the SINGLE liblitenpu_ort_ep.so library with 0-ULP exact match!
        hw_cfg = _hw_cfg_cnn()
        model = _build_qdq_gemm_f32_onnx(16, 32, 32, seed=3303)
        rng = np.random.default_rng(3303)
        x_f32 = (rng.integers(-48, 49, size=(16, 32), dtype=np.int8).astype(np.float32)) * 0.0625

        with tempfile.TemporaryDirectory(dir=str(_TMP_ROOT)) as td_str:
            td = Path(td_str)
            m_custom = ep_partitioner.partition_onnx_for_litenpu(
                model, hw_config=hw_cfg, output_format="custom_op"
            )
            m_epc = ep_partitioner.partition_onnx_for_litenpu(
                model, hw_config=hw_cfg, output_format="epcontext", ep_embed_mode=1
            )
            p_custom = td / "coexist_custom.onnx"
            p_epc = td / "coexist_epc.onnx"
            onnx.save(m_custom, str(p_custom))
            onnx.save(m_epc, str(p_epc))

            sess_custom_dual = run_ort_litenpu.create_litenpu_ort_session(
                p_custom,
                execution_provider="custom_op",
                plugin_path=self.ep_so,  # dual-exported RegisterCustomOps inside liblitenpu_ort_ep.so
                device_uri="mock://",
            )
            sess_custom_port = run_ort_litenpu.create_litenpu_ort_session(
                p_custom,
                execution_provider="custom_op",
                plugin_path=self.custom_so,
                device_uri="mock://",
            )
            sess_plugin_ep = run_ort_litenpu.create_litenpu_ort_session(
                p_epc,
                execution_provider="plugin_ep",
                ep_plugin_path=self.ep_so,
                device_uri="mock://",
            )

            ref = run_ort_litenpu.emulate_partitioned_model_reference(m_epc, {"X": x_f32}, hw_cfg)[0]
            # Interleave executions across all 3 coexisting sessions.
            for _ in range(3):
                out_dual = np.asarray(sess_custom_dual.run(["Y"], {"X": x_f32})[0])
                out_ep = np.asarray(sess_plugin_ep.run(["Y"], {"X": x_f32})[0])
                out_port = np.asarray(sess_custom_port.run(["Y"], {"X": x_f32})[0])
                self.assertTrue(np.array_equal(out_dual, ref), "Dual-export CustomOp 0-ULP mismatch")
                self.assertTrue(np.array_equal(out_ep, ref), "Plugin EP coexistence 0-ULP mismatch")
                self.assertTrue(np.array_equal(out_port, ref), "Portable CustomOp coexistence 0-ULP mismatch")

            del sess_custom_dual, sess_custom_port, sess_plugin_ep

    # 4. Reproducible Host-Scope (mock://) CustomOp vs Plugin EP Benchmark ------------------------

    def test_04_host_custom_op_vs_plugin_ep_benchmark(self) -> None:
        assert self.cc is not None
        hw_cfg = _hw_cfg_cnn()
        m_rows, k_dim, n_dim = 32, 128, 128
        warmup_iters = 20
        timed_iters = 200

        base_model = _build_native_int8_gemm_onnx(m_rows, k_dim, n_dim, seed=3404)
        pkg_bytes = bytes(compile_onnx_to_package(base_model, hw_config=hw_cfg).pkg_bytes)
        rng = np.random.default_rng(3404)
        x_i8 = np.ascontiguousarray(rng.integers(-48, 49, size=(m_rows, k_dim), dtype=np.int8))
        golden_i8 = np.ascontiguousarray(
            np.asarray(GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run(x_i8)[0], dtype=np.int8)
        )

        # Build both CustomOp and EPContext ONNX models wrapping the exact same compiled v6 package.
        custom_node = helper.make_node(
            LITENPU_CUSTOM_OP_NAME,
            inputs=["X"],
            outputs=["Y"],
            name="bench_custom_op",
            domain=LITENPU_CUSTOM_OP_DOMAIN,
            litenpu_pkg_tensor=helper.make_tensor(
                "litenpu_pkg_tensor", TensorProto.UINT8, [len(pkg_bytes)], pkg_bytes, raw=True
            ),
            fallback_policy="disabled",
        )
        custom_model = helper.make_model(
            helper.make_graph(
                [custom_node],
                "bench_custom_graph",
                [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, k_dim])],
                [helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, n_dim])],
            ),
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
            ],
            ir_version=8,
        )

        ep_node = ep_context.build_ep_context_node_from_subgraph(
            inputs=["X"],
            outputs=["Y"],
            variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
            hw_config=hw_cfg,
            embed_mode=1,
            fallback_policy="disabled",
            node_name="bench_ep_context",
        )
        ep_model = ep_context.build_ep_context_model(
            ep_node=ep_node,
            graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, k_dim])],
            graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, n_dim])],
        )

        with tempfile.TemporaryDirectory(dir=str(_TMP_ROOT)) as td_str:
            td = Path(td_str)
            custom_onnx_p = td / "bench_custom.onnx"
            ep_onnx_p = td / "bench_ep.onnx"
            in_npy_p = td / "in.npy"
            golden_npy_p = td / "golden.npy"
            onnx.save(custom_model, str(custom_onnx_p))
            onnx.save(ep_model, str(ep_onnx_p))
            np.save(str(in_npy_p), x_i8)
            np.save(str(golden_npy_p), golden_i8)

            interposer_c = td / "bench_interposer.c"
            interposer_map = td / "bench_interposer.map"
            interposer_so = td / "libbench_interposer.so"
            interposer_c.write_text(_BENCH_INTERPOSER_C, encoding="utf-8")
            interposer_map.write_text(_BENCH_INTERPOSER_MAP, encoding="utf-8")

            c_proc = subprocess.run(
                [
                    self.cc,
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-Wl,--version-script={interposer_map}",
                    str(interposer_c),
                    f"-L{_MOCK_DIR}",
                    f"-Wl,-rpath,{_MOCK_DIR}",
                    "-Wl,--no-as-needed",
                    "-llitenpu",
                    "-ldl",
                    "-pthread",
                    "-o",
                    str(interposer_so),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(c_proc.returncode, 0, f"Benchmark interposer build failed:\n{c_proc.stderr}")

            bench_py = td / "run_bench.py"
            bench_py.write_text(_BENCH_SUBPROC_PY, encoding="utf-8")

            env = os.environ.copy()
            prev_preload = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{interposer_so}:{prev_preload}" if prev_preload else str(interposer_so)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(bench_py),
                    str(self.custom_so.resolve()),
                    str(self.ep_so.resolve()),
                    str(custom_onnx_p),
                    str(ep_onnx_p),
                    str(in_npy_p),
                    str(golden_npy_p),
                    str(warmup_iters),
                    str(timed_iters),
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Benchmark subprocess failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            marker = "BENCH_JSON:"
            json_lines = [ln[len(marker) :] for ln in proc.stdout.splitlines() if ln.startswith(marker)]
            self.assertEqual(len(json_lines), 1, f"Missing BENCH_JSON output:\n{proc.stdout}")
            modes = json.loads(json_lines[0])

        c_cpu = modes["custom_op_cpu"]
        p_cpu = modes["plugin_ep_cpu"]
        p_iob = modes["plugin_ep_device_iobinding"]

        # Assert 0-ULP across all 3 modes.
        for label, rec in modes.items():
            self.assertEqual(rec["max_abs_diff"], 0, f"{label} max_abs_diff != 0")
            self.assertIs(rec["zero_ulp"], True, f"{label} zero_ulp != True")

        # Confirm real steady-state H2C/C2H bytes observed for CPU-bound modes,
        # and ZERO steady-state H2C/C2H/sync for Device IoBinding!
        self.assertGreaterEqual(c_cpu["steady_state_h2c_bytes"], timed_iters * int(x_i8.nbytes))
        self.assertGreaterEqual(c_cpu["steady_state_c2h_bytes"], timed_iters * int(golden_i8.nbytes))
        self.assertGreaterEqual(p_cpu["steady_state_h2c_bytes"], timed_iters * int(x_i8.nbytes))
        self.assertGreaterEqual(p_cpu["steady_state_c2h_bytes"], timed_iters * int(golden_i8.nbytes))
        self.assertEqual(p_iob["steady_state_h2c_bytes"], 0)
        self.assertEqual(p_iob["steady_state_c2h_bytes"], 0)
        self.assertEqual(p_iob["steady_state_sync_calls"], 0)

        speedups = {
            "plugin_ep_cpu_vs_custom_op_cpu": round(c_cpu["median_us"] / max(p_cpu["median_us"], 1e-6), 4),
            "plugin_ep_device_iobinding_vs_custom_op_cpu": round(c_cpu["median_us"] / max(p_iob["median_us"], 1e-6), 4),
            "plugin_ep_device_iobinding_vs_plugin_ep_cpu": round(p_cpu["median_us"] / max(p_iob["median_us"], 1e-6), 4),
        }

        report = {
            "schema_version": 1,
            "stage": "stage3b",
            "wp": "A6.3",
            "scope": "host_mock",
            "device_uri": "mock://",
            "ort_version": str(getattr(ort, "__version__", "unknown")),
            "model": {
                "name": f"native_i8_gemm_{m_rows}x{k_dim}x{n_dim}",
                "input_shape": [m_rows, k_dim],
                "output_shape": [m_rows, n_dim],
                "dtype": "INT8",
                "input_bytes": int(x_i8.nbytes),
                "output_bytes": int(golden_i8.nbytes),
                "pkg_bytes": len(pkg_bytes),
            },
            "benchmark_config": {
                "warmup_iters": warmup_iters,
                "timed_iters": timed_iters,
                "transfer_measurement": "LD_PRELOAD interposer on litenpu_bo_{write,read,sync,sync_range}",
            },
            "modes": modes,
            "speedup_ratios": speedups,
            "all_zero_ulp": all(r["zero_ulp"] for r in modes.values()),
            "device_iobinding_zero_transfer_verified": (
                p_iob["steady_state_h2c_bytes"] == 0
                and p_iob["steady_state_c2h_bytes"] == 0
                and p_iob["steady_state_sync_calls"] == 0
            ),
        }

        _BENCH_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        raw_json = json.dumps(report, indent=2) + "\n"
        _BENCH_JSON_PATH.write_text(raw_json, encoding="utf-8")

        # Strict zero hardcoded absolute paths check on the generated JSON artifact.
        abs_findings = check_layers.find_absolute_paths_in_text(
            raw_json, "custom_op_vs_ep_host_bench.json"
        )
        self.assertEqual(abs_findings, [], f"Absolute paths in benchmark JSON: {abs_findings}")

        # Print exact summary table.
        print("\n=== Stage 3B Host Benchmark: CustomOp vs Plugin EP (mock://) ===", flush=True)
        print(
            f"{'Mode':<28} {'Median(us)':>11} {'P95(us)':>10} {'Iter/s':>10} "
            f"{'H2C(B)':>10} {'C2H(B)':>10} {'0-ULP':>6}",
            flush=True,
        )
        for name in ("custom_op_cpu", "plugin_ep_cpu", "plugin_ep_device_iobinding"):
            r = modes[name]
            print(
                f"{name:<28} {r['median_us']:>11.3f} {r['p95_us']:>10.3f} "
                f"{r['throughput_iter_per_s']:>10.2f} {r['steady_state_h2c_bytes']:>10d} "
                f"{r['steady_state_c2h_bytes']:>10d} {str(r['zero_ulp']):>6}",
                flush=True,
            )
        print(
            f"Speedups (median): ep_cpu/custom={speedups['plugin_ep_cpu_vs_custom_op_cpu']:.3f}x, "
            f"ep_iob/custom={speedups['plugin_ep_device_iobinding_vs_custom_op_cpu']:.3f}x, "
            f"ep_iob/ep_cpu={speedups['plugin_ep_device_iobinding_vs_plugin_ep_cpu']:.3f}x",
            flush=True,
        )

    # 5. Hybrid LLM Zero MemcpyFromHost/ToHost & Zero Extra BO Ping-Pong --------------------------

    def test_05_hybrid_llm_zero_memcpy_and_zero_bo_ping_pong(self) -> None:
        hw_cfg = _hw_cfg_full(num_engines=1)
        with tempfile.TemporaryDirectory(dir=str(_TMP_ROOT)) as td_str:
            td = Path(td_str)
            src_onnx = _build_realistic_mini_llm_onnx(td / "src_llm")
            b_custom = td / "bundle_custom"
            b_ep = td / "bundle_ep"

            export_from_onnx.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx,
                hw_cfg=hw_cfg,
                out_dir=b_custom,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="custom_op",
            )
            export_from_onnx.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx,
                hw_cfg=hw_cfg,
                out_dir=b_ep,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="epcontext",
                ep_embed_mode=1,
            )

            interposer_c = td / "llm_interposer.c"
            interposer_map = td / "llm_interposer.map"
            interposer_so = td / "libllm_interposer.so"
            interposer_c.write_text(_BENCH_INTERPOSER_C, encoding="utf-8")
            interposer_map.write_text(_BENCH_INTERPOSER_MAP, encoding="utf-8")
            c_proc = subprocess.run(
                [
                    self.cc,
                    "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-Wl,--version-script={interposer_map}",
                    str(interposer_c),
                    f"-L{_MOCK_DIR}", f"-Wl,-rpath,{_MOCK_DIR}",
                    "-Wl,--no-as-needed", "-llitenpu", "-ldl", "-pthread",
                    "-o", str(interposer_so),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_proc.returncode, 0, c_proc.stderr)

            sub_py = td / "run_llm_bo_check.py"
            sub_py.write_text(
                r'''
import ctypes, json, sys
from pathlib import Path
import numpy as np
from litenpu.software.llm.backend import ort as ort_backend

custom_so, ep_so, b_custom, b_ep, prof_dir = sys.argv[1:6]
lib = ctypes.CDLL(None)
lib.litenpu_bench_io_reset.argtypes = []
lib.litenpu_bench_io_get.argtypes = [ctypes.POINTER(ctypes.c_uint64)]

uri = "mock://?features=15"
prefill = [1, 7, 13, 21]
decode_seq = [19, 42, 63]

def measure(runner):
    st = runner.init_states()
    lg, st = runner.run_step(prefill, 0, st)  # warmup
    lib.litenpu_bench_io_reset()
    past = len(prefill)
    last_lg = lg
    for tok in decode_seq:
        last_lg, st = runner.run_step([tok], past, st)
        past += 1
    arr = (ctypes.c_uint64 * 9)()
    lib.litenpu_bench_io_get(arr)
    return last_lg, {
        "h2c": int(arr[1] + arr[5]),
        "c2h": int(arr[3] + arr[7]),
        "bo_write_calls": int(arr[0]),
        "bo_read_calls": int(arr[2]),
        "sync_calls": int(arr[4] + arr[6] + arr[8]),
    }

with ort_backend.LitenpuOrtRunner(
    Path(b_custom), Path(custom_so), uri, execution_provider="custom_op"
) as r_c:
    lg_c, io_c = measure(r_c)

with ort_backend.LitenpuOrtRunner(
    Path(b_ep), None, uri,
    execution_provider="plugin_ep",
    ep_plugin_so=Path(ep_so),
    fallback_policy="disabled",
    enable_ort_profile=True,
    ort_profile_dir=Path(prof_dir),
) as r_ep:
    lg_ep, io_ep = measure(r_ep)
    r_ep.end_ort_profiling()

assert np.array_equal(lg_ep.view(np.uint32), lg_c.view(np.uint32)), "0-ULP mismatch"
prof_files = sorted(Path(prof_dir).glob("*.json"))
events = json.loads(prof_files[-1].read_text(encoding="utf-8"))
memcpy_cnt = sum(
    1 for ev in events
    if isinstance(ev, dict)
    and ev.get("cat") == "Node"
    and ev.get("args", {}).get("op_name") in ("MemcpyFromHost", "MemcpyToHost")
)
print("LLM_PINGPONG_JSON:" + json.dumps({"custom": io_c, "plugin_ep": io_ep, "memcpy_nodes": memcpy_cnt}))
''',
                encoding="utf-8",
            )
            env = os.environ.copy()
            prev = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{interposer_so}:{prev}" if prev else str(interposer_so)
            proc = subprocess.run(
                [
                    sys.executable, str(sub_py),
                    str(self.custom_so.resolve()), str(self.ep_so.resolve()),
                    str(b_custom), str(b_ep), str(td / "prof_pingpong"),
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True, text=True, timeout=120, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            lines = [ln[len("LLM_PINGPONG_JSON:"):] for ln in proc.stdout.splitlines() if ln.startswith("LLM_PINGPONG_JSON:")]
            self.assertEqual(len(lines), 1, proc.stdout)
            res = json.loads(lines[0])
            self.assertEqual(res["memcpy_nodes"], 0, f"Expected 0 MemcpyFromHost/MemcpyToHost nodes: {res}")
            self.assertEqual(
                res["plugin_ep"]["bo_read_calls"], 0,
                f"Plugin EP had unexpected bo_read_calls (D2H bounce): {res}",
            )
            self.assertEqual(
                res["plugin_ep"]["h2c"], res["custom"]["h2c"],
                f"Plugin EP had extra H2C ping-pong vs CustomOp: {res}",
            )
            self.assertEqual(
                res["plugin_ep"]["c2h"], res["custom"]["c2h"],
                f"Plugin EP had extra C2H ping-pong vs CustomOp: {res}",
            )


if __name__ == "__main__":
    unittest.main()
