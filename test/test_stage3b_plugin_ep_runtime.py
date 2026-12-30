#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3B Wave 3B-3a (A6.2a + L4.3c-1) Plugin EP runtime verification suite.

Covers real ONNX Runtime 1.32.0 execution of `liblitenpu_ort_ep.so` (`LiteNPUExecutionProvider`)
against the mock backend (`mock://`) plus strict C99/ASAN/UBSAN/LSAN lifecycle checks:

  1. Build-flavor separation & linkage (`liblitenpu_ort.so` vs `liblitenpu_ort_ep.so`):
     - Zero `-lonnxruntime` NEEDED linkage in both DSOs.
     - Zero `CreateEpFactories` / `ReleaseEpFactory` exports in portable `liblitenpu_ort.so`.
     - Dual `RegisterCustomOps` + `CreateEpFactories` + `ReleaseEpFactory` exports in
       `liblitenpu_ort_ep.so` with zero leaked internal `litenpu_ort_core_*` /
       `litenpu_ort_ep_allocator_*` / `litenpu_ort_ep_data_transfer_*` / `litenpu_epc_*` symbols.
  2. Shared `g_ort_dev_list` singleton (`open_count == 1 -> 0`) across CustomOp + Plugin EP
     kernel + Plugin EP `OrtAllocator`, plus dual-session in-process ORT coexistence.
  3. Single-island & multi-island graphs in both `embed_mode=1` (embedded `0x00` + non-UTF-8
     bytes) and `embed_mode=0` (relative sidecar & `base_dir` provider option) -> 0-ULP vs
     `GoldenTileEmulator` & `CustomOp`.
  4. Dynamic Multi-M tiers (`M=1`, `M=8`, strip-mined `M=5`), 2-shard TP2, 4-step `STATE_INOUT`,
     and G-04 wrapper fusion (`embed_mode=0` & `embed_mode=1`) -> 0-ULP vs reference & CustomOp.
  5. 16-step steady-state Device `IoBinding` (`DEVICE_ONLY` BOs via Plugin EP `OrtAllocator` +
     `OrtDataTransferImpl` + `ort.copy_tensors`): 0-ULP across 16 ping-pong steps AND proven
     steady-state `H2C bytes delta == 0` and `C2H bytes delta == 0` via real BO I/O interposer,
     plus H2D/D2D/D2H round-trip validation.
  6. Negative `OrtStatus*` matrix with zero silent CPU fallback (`main_context=0`, non-1
     `main_context`, corrupt/truncated payload, absolute, traversal, symlink-escape, or missing
     sidecar, forbidden `ep_cache_context_content`, HW mismatch, unconfigured default URI never
     falling back to `mock://`, and `com.litenpu::LiteNPUSubgraph` left unclaimed by Plugin EP).
  7. 4-thread concurrent `InferenceSession.run()` stress test (0-ULP) + real ASAN/UBSAN/LSAN
     (`detect_leaks=1`) C harness covering the full Plugin EP + Allocator + DataTransfer +
     EPContext + CustomOp lifecycle with 0 leaks and 0 sanitizer errors.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from litenpu.adapters import LITENPU_CUSTOM_OP_DOMAIN, LITENPU_CUSTOM_OP_NAME
from litenpu.adapters.onnxruntime import _ep_context_gen as epc
from litenpu.adapters.onnxruntime import ep_context, ep_partitioner
from litenpu.common import HWFeature, HardwareConfig, get_build_dir
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.demo.app_common.llm import rewrite_onnx_llm_litenpu
from litenpu.demo.app_common.llm.llm_common import (
    pack_ort_u4_zero_points,
    quantize_w4_group_asym,
)
from litenpu.tools import check_layers


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir() / "stage3b_mock"
_TEST_TMP_ROOT = get_build_dir() / "stage3b_builds" / "test_plugin_ep_runtime"
_ADAPTER_DIR = _REPO_ROOT / "adapters" / "onnxruntime"
_EP_H = _ADAPTER_DIR / "litenpu_ort_ep.h"
_EP_C = _ADAPTER_DIR / "litenpu_ort_ep.c"
_EP_ALLOC_C = _ADAPTER_DIR / "litenpu_ort_ep_alloc.c"
_EP_TRANSFER_C = _ADAPTER_DIR / "litenpu_ort_ep_transfer.c"
_EPC_C = _ADAPTER_DIR / "litenpu_ort_ep_context.c"
_CUSTOM_OP_C = _ADAPTER_DIR / "litenpu_ort_custom_op.c"

_EP_NAME = epc.EPC_SOURCE_CANONICAL
_VENDOR_ID = 0x4C4E5055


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


def _build_qdq_gemm_onnx(
    m: int = 16,
    k: int = 16,
    n: int = 16,
    *,
    seed: int = 321,
    w_q: np.ndarray | None = None,
    x_scale_val: float = 0.0625,
    w_scale_val: float = 0.03125,
    y_scale_val: float = 0.125,
) -> onnx.ModelProto:
    """Build a small pure-HW INT8 QDQ MatMul model."""
    if w_q is None:
        rng = np.random.default_rng(seed)
        w_q = rng.integers(-40, 41, size=(k, n), dtype=np.int8)
    else:
        w_q = np.ascontiguousarray(w_q, dtype=np.int8)
    inits = [
        helper.make_tensor("x_scale", TensorProto.FLOAT, [], np.array(x_scale_val, np.float32).tobytes(), raw=True),
        helper.make_tensor("x_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("w_q", TensorProto.INT8, [k, n], w_q.tobytes(), raw=True),
        helper.make_tensor("w_scale", TensorProto.FLOAT, [], np.array(w_scale_val, np.float32).tobytes(), raw=True),
        helper.make_tensor("w_zp", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("y_scale", TensorProto.FLOAT, [], np.array(y_scale_val, np.float32).tobytes(), raw=True),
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
        f"qdq_gemm_{m}x{k}x{n}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def _build_two_island_qdq_onnx() -> onnx.ModelProto:
    """Build a 2-island QDQ model separated by a CPU-only Sin op so ep_partitioner emits 2 islands."""
    rng = np.random.default_rng(909)
    w1 = rng.integers(-32, 33, size=(16, 16), dtype=np.int8)
    w2 = rng.integers(-32, 33, size=(16, 16), dtype=np.int8)
    inits = [
        helper.make_tensor("s_in", TensorProto.FLOAT, [], np.array(0.0625, np.float32).tobytes(), raw=True),
        helper.make_tensor("z0", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
        helper.make_tensor("w1_q", TensorProto.INT8, [16, 16], w1.tobytes(), raw=True),
        helper.make_tensor("w2_q", TensorProto.INT8, [16, 16], w2.tobytes(), raw=True),
        helper.make_tensor("s_w", TensorProto.FLOAT, [], np.array(0.03125, np.float32).tobytes(), raw=True),
        helper.make_tensor("s_mid", TensorProto.FLOAT, [], np.array(0.125, np.float32).tobytes(), raw=True),
        helper.make_tensor("s_out", TensorProto.FLOAT, [], np.array(0.125, np.float32).tobytes(), raw=True),
    ]
    nodes = [
        # Island 0
        helper.make_node("QuantizeLinear", ["X", "s_in", "z0"], ["X_q"], name="q0"),
        helper.make_node("DequantizeLinear", ["X_q", "s_in", "z0"], ["X_dq"], name="dq0"),
        helper.make_node("DequantizeLinear", ["w1_q", "s_w", "z0"], ["W1_dq"], name="dqw1"),
        helper.make_node("MatMul", ["X_dq", "W1_dq"], ["M1_fp"], name="mm1"),
        helper.make_node("QuantizeLinear", ["M1_fp", "s_mid", "z0"], ["M1_q"], name="q1"),
        helper.make_node("DequantizeLinear", ["M1_q", "s_mid", "z0"], ["M1_dq"], name="dq1"),
        # CPU bridge op (FP64 Cast round-trip -> guaranteed CPU-only, forces 2 distinct convex islands)
        helper.make_node("Cast", ["M1_dq"], ["M1_f64"], name="cpu_cast_f64", to=int(TensorProto.DOUBLE)),
        helper.make_node("Sin", ["M1_f64"], ["SIN_f64"], name="cpu_sin_f64"),
        helper.make_node("Cast", ["SIN_f64"], ["BRIDGE"], name="cpu_cast_f32", to=int(TensorProto.FLOAT)),
        # Island 1
        helper.make_node("QuantizeLinear", ["BRIDGE", "s_in", "z0"], ["B_q"], name="q2"),
        helper.make_node("DequantizeLinear", ["B_q", "s_in", "z0"], ["B_dq"], name="dq2"),
        helper.make_node("DequantizeLinear", ["w2_q", "s_w", "z0"], ["W2_dq"], name="dqw2"),
        helper.make_node("MatMul", ["B_dq", "W2_dq"], ["M2_fp"], name="mm2"),
        helper.make_node("QuantizeLinear", ["M2_fp", "s_out", "z0"], ["Y_q"], name="q3"),
        helper.make_node("DequantizeLinear", ["Y_q", "s_out", "z0"], ["Y"], name="dq3"),
    ]
    graph = helper.make_graph(
        nodes,
        "two_island_sin_bridge",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [16, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [16, 16])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def _build_stateful_int8_onnx(rows: int = 8, cols: int = 16, seed: int = 202612) -> onnx.ModelProto:
    """Build a pure-HW stateful model with explicit (state_in, state_out) pair."""
    rng = np.random.default_rng(seed)
    w0 = rng.integers(-2, 3, size=(cols, cols), dtype=np.int8)
    w1 = rng.integers(-2, 3, size=(cols, cols), dtype=np.int8)
    inits = [
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="s1"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), name="z0"),
        numpy_helper.from_array(w0, name="W0"),
        numpy_helper.from_array(w1, name="W1"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x0", "s1", "z0"], ["x0_dq"]),
        helper.make_node("DequantizeLinear", ["x1", "s1", "z0"], ["x1_dq"]),
        helper.make_node("DequantizeLinear", ["state_in", "s1", "z0"], ["sin_dq"]),
        helper.make_node("DequantizeLinear", ["W0", "s1", "z0"], ["w0_dq"]),
        helper.make_node("DequantizeLinear", ["W1", "s1", "z0"], ["w1_dq"]),
        helper.make_node("MatMul", ["x0_dq", "w0_dq"], ["m0_fp"]),
        helper.make_node("QuantizeLinear", ["m0_fp", "s1", "z0"], ["m0_q"]),
        helper.make_node("DequantizeLinear", ["m0_q", "s1", "z0"], ["m0_dq"]),
        helper.make_node("Add", ["m0_dq", "x1_dq"], ["a0_fp"]),
        helper.make_node("QuantizeLinear", ["a0_fp", "s1", "z0"], ["a0_q"]),
        helper.make_node("DequantizeLinear", ["a0_q", "s1", "z0"], ["a0_dq"]),
        helper.make_node("Add", ["a0_dq", "sin_dq"], ["sout_fp"]),
        helper.make_node("QuantizeLinear", ["sout_fp", "s1", "z0"], ["state_out"]),
        helper.make_node("DequantizeLinear", ["state_out", "s1", "z0"], ["sout_dq"]),
        helper.make_node("MatMul", ["sout_dq", "w1_dq"], ["y_fp"]),
        helper.make_node("QuantizeLinear", ["y_fp", "s1", "z0"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "stage3b_stateful_int8",
        [
            helper.make_tensor_value_info("x0", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("x1", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_tiny_llm_nbits_onnx(path: Path) -> Path:
    """Build a minimal valid ONNX LLM graph with 2 sibling MatMulNBits projections."""
    rng = np.random.default_rng(7711)
    hidden = 64
    vocab = 128
    bs = 32
    emb = rng.normal(0.0, 0.2, size=(vocab, hidden)).astype(np.float32)
    w_gate = rng.normal(0.0, 0.15, size=(64, hidden)).astype(np.float32)
    w_up = rng.normal(0.0, 0.15, size=(64, hidden)).astype(np.float32)
    w_lm = rng.normal(0.0, 0.1, size=(hidden, vocab)).astype(np.float32)

    b_g, s_g, z_g = quantize_w4_group_asym(w_gate, block_size=bs)
    b_u, s_u, z_u = quantize_w4_group_asym(w_up, block_size=bs)
    n_blocks = hidden // bs
    zp_g_ort = pack_ort_u4_zero_points(z_g, 64, n_blocks)
    zp_u_ort = pack_ort_u4_zero_points(z_u, 64, n_blocks)

    inits = [
        numpy_helper.from_array(emb, "embed_w"),
        numpy_helper.from_array(b_g, "gate_B"),
        numpy_helper.from_array(s_g, "gate_S"),
        numpy_helper.from_array(zp_g_ort, "gate_Z"),
        numpy_helper.from_array(b_u, "up_B"),
        numpy_helper.from_array(s_u, "up_S"),
        numpy_helper.from_array(zp_u_ort, "up_Z"),
        numpy_helper.from_array(w_lm, "lm_w"),
    ]
    nodes = [
        helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0, name="embed"),
        helper.make_node(
            "MatMulNBits",
            ["h0", "gate_B", "gate_S", "gate_Z"],
            ["gate_out"],
            name="gate_proj",
            domain="com.microsoft",
            K=hidden,
            N=64,
            bits=4,
            block_size=bs,
        ),
        helper.make_node(
            "MatMulNBits",
            ["h0", "up_B", "up_S", "up_Z"],
            ["up_out"],
            name="up_proj",
            domain="com.microsoft",
            K=hidden,
            N=64,
            bits=4,
            block_size=bs,
        ),
        helper.make_node("Add", ["gate_out", "up_out"], ["h1"], name="combine"),
        helper.make_node("MatMul", ["h1", "lm_w"], ["logits"], name="lm_head_host"),
    ]
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch_size", 1, "past_len", 64]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab]),
    ]
    graph = helper.make_graph(nodes, "tiny_llm_epc", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )
    onnx.save(model, str(path))
    cfg = {
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (path.parent / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _make_custom_op_session(model_path: Path, custom_so: Path, device_uri: str = "mock://") -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.register_custom_ops_library(str(custom_so))
    old_uri = os.environ.get("LITENPU_DEVICE_URI")
    os.environ["LITENPU_DEVICE_URI"] = device_uri
    try:
        return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    finally:
        if old_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = old_uri


# Test-Only LD_PRELOAD Interposer for Real H2C / C2H Byte Counting (Test 05) ----------------------

_IO_INTERPOSER_MAP = """LITENPU_1.0 {
  global:
    litenpu_bo_sync;
    litenpu_bo_sync_range;
    litenpu_test_io_counters_reset;
    litenpu_test_io_counters_get;
};
LITENPU_1.1 {
  global:
    litenpu_bo_write;
    litenpu_bo_read;
} LITENPU_1.0;
"""

_IO_INTERPOSER_C = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>

typedef struct litenpu_device litenpu_device_t;
typedef struct litenpu_bo     litenpu_bo_t;

typedef int (*bo_write_fn)(litenpu_device_t *, litenpu_bo_t *, uint64_t, const void *, uint64_t);
typedef int (*bo_read_fn)(litenpu_device_t *, litenpu_bo_t *, uint64_t, void *, uint64_t);
typedef int (*bo_sync_fn)(litenpu_device_t *, litenpu_bo_t *, uint32_t);
typedef int (*bo_sync_range_fn)(litenpu_device_t *, litenpu_bo_t *, uint64_t, uint64_t, uint32_t);

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_h2c_calls = 0u;
static uint64_t g_h2c_bytes = 0u;
static uint64_t g_c2h_calls = 0u;
static uint64_t g_c2h_bytes = 0u;
static uint64_t g_sync_calls = 0u;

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
        g_h2c_calls += 1u;
        g_h2c_bytes += size_bytes;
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
        g_c2h_calls += 1u;
        g_c2h_bytes += size_bytes;
        pthread_mutex_unlock(&g_mu);
    }
    return rc;
}

int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)
{
    bo_sync_fn real_fn = (bo_sync_fn)(uintptr_t)resolve_next_sym("litenpu_bo_sync", "LITENPU_1.0");
    pthread_mutex_lock(&g_mu);
    g_sync_calls += 1u;
    pthread_mutex_unlock(&g_mu);
    return real_fn(dev, bo, dir);
}

int litenpu_bo_sync_range(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir)
{
    bo_sync_range_fn real_fn = (bo_sync_range_fn)(uintptr_t)resolve_next_sym("litenpu_bo_sync_range", "LITENPU_1.0");
    pthread_mutex_lock(&g_mu);
    g_sync_calls += 1u;
    pthread_mutex_unlock(&g_mu);
    return real_fn(dev, bo, offset_bytes, size_bytes, dir);
}

void litenpu_test_io_counters_reset(void)
{
    pthread_mutex_lock(&g_mu);
    g_h2c_calls = 0u;
    g_h2c_bytes = 0u;
    g_c2h_calls = 0u;
    g_c2h_bytes = 0u;
    g_sync_calls = 0u;
    pthread_mutex_unlock(&g_mu);
}

void litenpu_test_io_counters_get(
    uint64_t *h2c_calls,
    uint64_t *h2c_bytes,
    uint64_t *c2h_calls,
    uint64_t *c2h_bytes,
    uint64_t *sync_calls)
{
    pthread_mutex_lock(&g_mu);
    if (h2c_calls)  *h2c_calls  = g_h2c_calls;
    if (h2c_bytes)  *h2c_bytes  = g_h2c_bytes;
    if (c2h_calls)  *c2h_calls  = g_c2h_calls;
    if (c2h_bytes)  *c2h_bytes  = g_c2h_bytes;
    if (sync_calls) *sync_calls = g_sync_calls;
    pthread_mutex_unlock(&g_mu);
}
'''


# Self-Contained C99 Harness for Shared Singleton + Full ASAN/UBSAN/LSAN Zero-Leak Proof ----------

_ASAN_EP_LIFECYCLE_C = r'''
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <onnxruntime_c_api.h>

#include "litenpu.h"
#include "litenpu_ort_custom_op.h"
#include "litenpu_ort_ep.h"
#include "litenpu_ort_ep_alloc.h"
#include "litenpu_ort_ep_context.h"
#include "litenpu_ort_ep_transfer.h"
#include "litenpu_ort_shared_core.h"

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            return 1;                                                              \
        }                                                                          \
    } while (0)

/* Minimal Faithful C99 OrtApi + OrtEpApi Harness (Zero External ORT Link, Zero Leaks) ---------- */

struct OrtStatus {
    OrtErrorCode code;
    char         msg[512];
};

struct OrtMemoryDevice {
    OrtMemoryInfoDeviceType dev_type;
    OrtDeviceMemoryType     mem_type;
    uint32_t                vendor_id;
    uint32_t                device_id;
};

struct OrtMemoryInfo {
    char             name[64];
    OrtAllocatorType alloc_type;
    size_t           alignment;
    struct OrtMemoryDevice dev;
};

struct OrtHardwareDevice {
    OrtHardwareDeviceType type;
    uint32_t              vendor_id;
    uint32_t              device_id;
    char                  vendor_name[64];
};

struct OrtKeyValuePairs {
    char  *keys[32];
    char  *vals[32];
    size_t count;
};

struct OrtEpDevice {
    OrtEpFactory            *factory;
    const OrtHardwareDevice *hw;
    const OrtMemoryInfo     *alloc_mi;
};

struct OrtSessionOptions {
    char   keys[16][128];
    char   vals[16][512];
    size_t count;
};

struct OrtOpAttr {
    char          name[64];
    OrtOpAttrType type;
    int64_t       ival;
    const uint8_t *sdata;
    size_t        slen;
};

struct OrtNode {
    char             name[64];
    char             domain[64];
    char             op_type[64];
    size_t           num_inputs;
    size_t           num_outputs;
    struct OrtOpAttr attrs[12];
    size_t           num_attrs;
};

struct OrtGraph {
    char                  model_path[1024];
    const struct OrtNode *nodes[8];
    size_t                num_nodes;
};

struct OrtEpGraphSupportInfo {
    const struct OrtNode *fused_nodes[8];
    size_t                fused_count;
};

struct OrtTensorTypeAndShapeInfo {
    enum ONNXTensorElementDataType elem_type;
    int64_t                        dims[6];
    size_t                         ndim;
};

struct OrtValue {
    struct OrtTensorTypeAndShapeInfo tinfo;
    struct OrtMemoryDevice           mem_dev;
    void                            *data;
    size_t                           bytes;
    OrtAllocator                    *owning_alloc;
};

struct OrtKernelContext {
    const struct OrtValue *inputs[8];
    size_t                 num_inputs;
    struct OrtValue       *outputs[8];
    size_t                 num_outputs;
};

static OrtApi   g_ort_api;
static OrtEpApi g_ep_api;

static OrtStatus *ORT_API_CALL stub_create_status(OrtErrorCode code, const char *msg)
{
    OrtStatus *s = (OrtStatus *)calloc(1u, sizeof(*s));
    if (s == NULL) return NULL;
    s->code = code;
    (void)snprintf(s->msg, sizeof(s->msg), "%s", (msg != NULL) ? msg : "");
    return s;
}
static OrtErrorCode ORT_API_CALL stub_get_err_code(const OrtStatus *s) { return s ? s->code : ORT_OK; }
static const char *ORT_API_CALL stub_get_err_msg(const OrtStatus *s) { return s ? s->msg : ""; }
static void ORT_API_CALL stub_release_status(OrtStatus *s) { free(s); }

static const OrtEpApi *ORT_API_CALL stub_get_ep_api(void) { return &g_ep_api; }

static OrtStatus *ORT_API_CALL stub_create_mem_info_v2(
    const char *name, enum OrtMemoryInfoDeviceType dt, uint32_t vid, int32_t did,
    enum OrtDeviceMemoryType mt, size_t align, enum OrtAllocatorType at, OrtMemoryInfo **out)
{
    OrtMemoryInfo *mi = (OrtMemoryInfo *)calloc(1u, sizeof(*mi));
    if (mi == NULL) return stub_create_status(ORT_FAIL, "oom");
    (void)snprintf(mi->name, sizeof(mi->name), "%s", name ? name : "");
    mi->alloc_type    = at;
    mi->alignment     = align;
    mi->dev.dev_type  = dt;
    mi->dev.mem_type  = mt;
    mi->dev.vendor_id = vid;
    mi->dev.device_id = (uint32_t)did;
    *out = mi;
    return NULL;
}
static void ORT_API_CALL stub_release_mem_info(OrtMemoryInfo *mi) { free(mi); }
static OrtStatus *ORT_API_CALL stub_mi_name(const OrtMemoryInfo *p, const char **o) { *o = p->name; return NULL; }
static OrtStatus *ORT_API_CALL stub_mi_id(const OrtMemoryInfo *p, int *o) { *o = (int)p->dev.device_id; return NULL; }
static OrtStatus *ORT_API_CALL stub_mi_type(const OrtMemoryInfo *p, OrtAllocatorType *o) { *o = p->alloc_type; return NULL; }
static void ORT_API_CALL stub_mi_dev_type(const OrtMemoryInfo *p, OrtMemoryInfoDeviceType *o) { *o = p->dev.dev_type; }
static OrtDeviceMemoryType ORT_API_CALL stub_mi_dev_mem_type(const OrtMemoryInfo *p) { return p->dev.mem_type; }
static uint32_t ORT_API_CALL stub_mi_vendor(const OrtMemoryInfo *p) { return p->dev.vendor_id; }
static OrtStatus *ORT_API_CALL stub_cmp_mi(const OrtMemoryInfo *a, const OrtMemoryInfo *b, int *out)
{
    int eq = (strcmp(a->name, b->name) == 0 &&
              a->alloc_type == b->alloc_type &&
              a->alignment == b->alignment &&
              a->dev.dev_type == b->dev.dev_type &&
              a->dev.mem_type == b->dev.mem_type &&
              a->dev.vendor_id == b->dev.vendor_id &&
              a->dev.device_id == b->dev.device_id);
    *out = eq ? 0 : 1;
    return NULL;
}

static void ORT_API_CALL stub_create_kvp(OrtKeyValuePairs **out)
{
    *out = (OrtKeyValuePairs *)calloc(1u, sizeof(OrtKeyValuePairs));
}
static void ORT_API_CALL stub_add_kvp(OrtKeyValuePairs *k, const char *key, const char *val)
{
    if (k == NULL || k->count >= 32u) return;
    k->keys[k->count] = strdup(key ? key : "");
    k->vals[k->count] = strdup(val ? val : "");
    k->count += 1u;
}
static const char *ORT_API_CALL stub_get_kv(const OrtKeyValuePairs *k, const char *key)
{
    size_t i;
    if (k == NULL || key == NULL) return NULL;
    for (i = 0u; i < k->count; ++i) {
        if (strcmp(k->keys[i], key) == 0) return k->vals[i];
    }
    return NULL;
}
static void ORT_API_CALL stub_release_kvp(OrtKeyValuePairs *k)
{
    size_t i;
    if (k == NULL) return;
    for (i = 0u; i < k->count; ++i) {
        free(k->keys[i]);
        free(k->vals[i]);
    }
    free(k);
}

static OrtStatus *ORT_API_CALL stub_has_cfg(const OrtSessionOptions *o, const char *k, int *out)
{
    size_t i;
    *out = 0;
    if (o == NULL || k == NULL) return NULL;
    for (i = 0u; i < o->count; ++i) {
        if (strcmp(o->keys[i], k) == 0) { *out = 1; return NULL; }
    }
    return NULL;
}
static OrtStatus *ORT_API_CALL stub_get_cfg(const OrtSessionOptions *o, const char *k, char *v, size_t *sz)
{
    size_t i;
    for (i = 0u; i < o->count; ++i) {
        if (strcmp(o->keys[i], k) == 0) {
            size_t need = strlen(o->vals[i]) + 1u;
            if (v == NULL) { *sz = need; return NULL; }
            if (*sz < need) { *sz = need; return stub_create_status(ORT_INVALID_ARGUMENT, "small buf"); }
            memcpy(v, o->vals[i], need);
            *sz = need;
            return NULL;
        }
    }
    return stub_create_status(ORT_NOT_FOUND, "missing config key");
}

static OrtStatus *ORT_API_CALL stub_graph_model_path(const OrtGraph *g, const ORTCHAR_T **out) { *out = g->model_path; return NULL; }
static OrtStatus *ORT_API_CALL stub_graph_num_nodes(const OrtGraph *g, size_t *out) { *out = g->num_nodes; return NULL; }
static OrtStatus *ORT_API_CALL stub_graph_nodes(const OrtGraph *g, const OrtNode **out, size_t n)
{
    size_t i;
    for (i = 0u; i < n && i < g->num_nodes; ++i) out[i] = g->nodes[i];
    return NULL;
}
static OrtStatus *ORT_API_CALL stub_node_name(const OrtNode *n, const char **o) { *o = n->name; return NULL; }
static OrtStatus *ORT_API_CALL stub_node_domain(const OrtNode *n, const char **o) { *o = n->domain; return NULL; }
static OrtStatus *ORT_API_CALL stub_node_op(const OrtNode *n, const char **o) { *o = n->op_type; return NULL; }
static OrtStatus *ORT_API_CALL stub_node_nin(const OrtNode *n, size_t *o) { *o = n->num_inputs; return NULL; }
static OrtStatus *ORT_API_CALL stub_node_nout(const OrtNode *n, size_t *o) { *o = n->num_outputs; return NULL; }
static OrtStatus *ORT_API_CALL stub_node_attr_by_name(const OrtNode *n, const char *name, const OrtOpAttr **out)
{
    size_t i;
    *out = NULL;
    for (i = 0u; i < n->num_attrs; ++i) {
        if (strcmp(n->attrs[i].name, name) == 0) { *out = &n->attrs[i]; return NULL; }
    }
    return stub_create_status(ORT_NOT_FOUND, "attr not found");
}
static OrtStatus *ORT_API_CALL stub_attr_type(const OrtOpAttr *a, OrtOpAttrType *o) { *o = a->type; return NULL; }
static OrtStatus *ORT_API_CALL stub_read_attr(const OrtOpAttr *a, OrtOpAttrType t, void *data, size_t len, size_t *out)
{
    if (a->type != t) return stub_create_status(ORT_INVALID_ARGUMENT, "attr type mismatch");
    if (t == ORT_OP_ATTR_INT) {
        *out = sizeof(int64_t);
        if (data == NULL || len < sizeof(int64_t)) return stub_create_status(ORT_INVALID_ARGUMENT, "short");
        memcpy(data, &a->ival, sizeof(int64_t));
        return NULL;
    }
    if (t == ORT_OP_ATTR_STRING) {
        *out = a->slen;
        if (data == NULL || len < a->slen) return stub_create_status(ORT_INVALID_ARGUMENT, "short");
        if (a->slen > 0u) memcpy(data, a->sdata, a->slen);
        return NULL;
    }
    return stub_create_status(ORT_NOT_IMPLEMENTED, "unsupported attr");
}

static OrtStatus *ORT_API_CALL stub_kc_nin(const OrtKernelContext *c, size_t *o) { *o = c->num_inputs; return NULL; }
static OrtStatus *ORT_API_CALL stub_kc_nout(const OrtKernelContext *c, size_t *o) { *o = c->num_outputs; return NULL; }
static OrtStatus *ORT_API_CALL stub_kc_in(const OrtKernelContext *c, size_t i, const OrtValue **o) { *o = c->inputs[i]; return NULL; }
static OrtStatus *ORT_API_CALL stub_kc_out(OrtKernelContext *c, size_t i, const int64_t *dims, size_t nd, OrtValue **o)
{
    size_t d;
    (void)dims;
    (void)nd;
    for (d = 0u; d < nd && d < 6u; ++d) c->outputs[i]->tinfo.dims[d] = dims[d];
    c->outputs[i]->tinfo.ndim = nd;
    *o = c->outputs[i];
    return NULL;
}

static OrtStatus *ORT_API_CALL stub_get_tdata(const OrtValue *v, const void **o) { *o = v->data; return NULL; }
static OrtStatus *ORT_API_CALL stub_get_tmdata(OrtValue *v, void **o) { *o = v->data; return NULL; }
static OrtStatus *ORT_API_CALL stub_get_tsize(const OrtValue *v, size_t *o) { *o = v->bytes; return NULL; }
static OrtStatus *ORT_API_CALL stub_get_tinfo(const OrtValue *v, OrtTensorTypeAndShapeInfo **o)
{
    OrtTensorTypeAndShapeInfo *cp = (OrtTensorTypeAndShapeInfo *)calloc(1u, sizeof(*cp));
    *cp = v->tinfo;
    *o = cp;
    return NULL;
}
static OrtStatus *ORT_API_CALL stub_get_et(const OrtTensorTypeAndShapeInfo *ti, enum ONNXTensorElementDataType *o) { *o = ti->elem_type; return NULL; }
static OrtStatus *ORT_API_CALL stub_get_dc(const OrtTensorTypeAndShapeInfo *ti, size_t *o) { *o = ti->ndim; return NULL; }
static OrtStatus *ORT_API_CALL stub_get_dims(const OrtTensorTypeAndShapeInfo *ti, int64_t *o, size_t n)
{
    memcpy(o, ti->dims, n * sizeof(int64_t));
    return NULL;
}
static OrtStatus *ORT_API_CALL stub_get_ecount(const OrtTensorTypeAndShapeInfo *ti, size_t *o)
{
    size_t d, c = 1u;
    for (d = 0u; d < ti->ndim; ++d) c *= (size_t)ti->dims[d];
    *o = c;
    return NULL;
}
static void ORT_API_CALL stub_release_tinfo(OrtTensorTypeAndShapeInfo *ti) { free(ti); }

/* OrtEpApi Stubs */
static OrtStatus *ORT_API_CALL stub_create_hw(
    OrtHardwareDeviceType t, uint32_t vid, uint32_t did, const char *vn,
    const OrtKeyValuePairs *m, OrtHardwareDevice **out)
{
    OrtHardwareDevice *h = (OrtHardwareDevice *)calloc(1u, sizeof(*h));
    (void)m;
    h->type = t; h->vendor_id = vid; h->device_id = did;
    (void)snprintf(h->vendor_name, sizeof(h->vendor_name), "%s", vn ? vn : "");
    *out = h;
    return NULL;
}
static void ORT_API_CALL stub_release_hw(OrtHardwareDevice *h) { free(h); }

static OrtStatus *ORT_API_CALL stub_create_ep_dev(
    OrtEpFactory *f, const OrtHardwareDevice *hw,
    const OrtKeyValuePairs *em, const OrtKeyValuePairs *eo, OrtEpDevice **out)
{
    OrtEpDevice *d = (OrtEpDevice *)calloc(1u, sizeof(*d));
    (void)em; (void)eo;
    d->factory = f; d->hw = hw;
    *out = d;
    return NULL;
}
static void ORT_API_CALL stub_release_ep_dev(OrtEpDevice *d) { free(d); }
static OrtStatus *ORT_API_CALL stub_ep_dev_add_alloc(OrtEpDevice *d, const OrtMemoryInfo *mi) { d->alloc_mi = mi; return NULL; }
static OrtStatus *ORT_API_CALL stub_add_nodes_to_fuse(
    OrtEpGraphSupportInfo *gsi, const OrtNode *const *nodes, size_t n, const OrtNodeFusionOptions *opts)
{
    size_t i;
    (void)opts;
    for (i = 0u; i < n && gsi->fused_count < 8u; ++i) gsi->fused_nodes[gsi->fused_count++] = nodes[i];
    return NULL;
}
static const OrtMemoryDevice *ORT_API_CALL stub_mi_get_md(const OrtMemoryInfo *mi) { return &mi->dev; }
static const OrtMemoryDevice *ORT_API_CALL stub_val_get_md(const OrtValue *v) { return &v->mem_dev; }
static bool ORT_API_CALL stub_md_eq(const OrtMemoryDevice *a, const OrtMemoryDevice *b)
{
    return a->dev_type == b->dev_type && a->vendor_id == b->vendor_id &&
           a->device_id == b->device_id && a->mem_type == b->mem_type;
}
static OrtMemoryInfoDeviceType ORT_API_CALL stub_md_dt(const OrtMemoryDevice *m) { return m->dev_type; }
static OrtDeviceMemoryType ORT_API_CALL stub_md_mt(const OrtMemoryDevice *m) { return m->mem_type; }
static uint32_t ORT_API_CALL stub_md_vid(const OrtMemoryDevice *m) { return m->vendor_id; }
static uint32_t ORT_API_CALL stub_md_did(const OrtMemoryDevice *m) { return m->device_id; }

static const OrtApi *ORT_API_CALL stub_base_get_api(uint32_t ver) { (void)ver; return &g_ort_api; }

static uint8_t *read_file_all(const char *p, size_t *len_out)
{
    FILE *f = fopen(p, "rb");
    long sz;
    uint8_t *buf;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1u, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static void init_stub_apis(void)
{
    memset(&g_ort_api, 0, sizeof(g_ort_api));
    memset(&g_ep_api, 0, sizeof(g_ep_api));

    g_ort_api.CreateStatus                  = stub_create_status;
    g_ort_api.GetErrorCode                  = stub_get_err_code;
    g_ort_api.GetErrorMessage               = stub_get_err_msg;
    g_ort_api.ReleaseStatus                 = stub_release_status;
    g_ort_api.GetEpApi                      = stub_get_ep_api;
    g_ort_api.CreateMemoryInfo_V2           = stub_create_mem_info_v2;
    g_ort_api.ReleaseMemoryInfo             = stub_release_mem_info;
    g_ort_api.MemoryInfoGetName             = stub_mi_name;
    g_ort_api.MemoryInfoGetId               = stub_mi_id;
    g_ort_api.MemoryInfoGetType             = stub_mi_type;
    g_ort_api.MemoryInfoGetDeviceType       = stub_mi_dev_type;
    g_ort_api.MemoryInfoGetDeviceMemType    = stub_mi_dev_mem_type;
    g_ort_api.MemoryInfoGetVendorId         = stub_mi_vendor;
    g_ort_api.CompareMemoryInfo             = stub_cmp_mi;
    g_ort_api.CreateKeyValuePairs           = stub_create_kvp;
    g_ort_api.AddKeyValuePair               = stub_add_kvp;
    g_ort_api.GetKeyValue                   = stub_get_kv;
    g_ort_api.ReleaseKeyValuePairs          = stub_release_kvp;
    g_ort_api.HasSessionConfigEntry         = stub_has_cfg;
    g_ort_api.GetSessionConfigEntry         = stub_get_cfg;
    g_ort_api.Graph_GetModelPath            = stub_graph_model_path;
    g_ort_api.Graph_GetNumNodes             = stub_graph_num_nodes;
    g_ort_api.Graph_GetNodes                = stub_graph_nodes;
    g_ort_api.Node_GetName                  = stub_node_name;
    g_ort_api.Node_GetDomain                = stub_node_domain;
    g_ort_api.Node_GetOperatorType          = stub_node_op;
    g_ort_api.Node_GetNumInputs             = stub_node_nin;
    g_ort_api.Node_GetNumOutputs            = stub_node_nout;
    g_ort_api.Node_GetAttributeByName       = stub_node_attr_by_name;
    g_ort_api.OpAttr_GetType                = stub_attr_type;
    g_ort_api.ReadOpAttr                    = stub_read_attr;
    g_ort_api.KernelContext_GetInputCount   = stub_kc_nin;
    g_ort_api.KernelContext_GetOutputCount  = stub_kc_nout;
    g_ort_api.KernelContext_GetInput        = stub_kc_in;
    g_ort_api.KernelContext_GetOutput       = stub_kc_out;
    g_ort_api.GetTensorData                 = stub_get_tdata;
    g_ort_api.GetTensorMutableData          = stub_get_tmdata;
    g_ort_api.GetTensorSizeInBytes          = stub_get_tsize;
    g_ort_api.GetTensorTypeAndShape         = stub_get_tinfo;
    g_ort_api.GetTensorElementType          = stub_get_et;
    g_ort_api.GetDimensionsCount            = stub_get_dc;
    g_ort_api.GetDimensions                 = stub_get_dims;
    g_ort_api.GetTensorShapeElementCount    = stub_get_ecount;
    g_ort_api.ReleaseTensorTypeAndShapeInfo = stub_release_tinfo;

    g_ep_api.CreateHardwareDevice              = stub_create_hw;
    g_ep_api.ReleaseHardwareDevice             = stub_release_hw;
    g_ep_api.CreateEpDevice                    = stub_create_ep_dev;
    g_ep_api.ReleaseEpDevice                   = stub_release_ep_dev;
    g_ep_api.EpDevice_AddAllocatorInfo         = stub_ep_dev_add_alloc;
    g_ep_api.EpGraphSupportInfo_AddNodesToFuse = stub_add_nodes_to_fuse;
    g_ep_api.MemoryInfo_GetMemoryDevice        = stub_mi_get_md;
    g_ep_api.Value_GetMemoryDevice             = stub_val_get_md;
    g_ep_api.MemoryDevice_AreEqual             = stub_md_eq;
    g_ep_api.MemoryDevice_GetDeviceType        = stub_md_dt;
    g_ep_api.MemoryDevice_GetMemoryType        = stub_md_mt;
    g_ep_api.MemoryDevice_GetVendorId          = stub_md_vid;
    g_ep_api.MemoryDevice_GetDeviceId          = stub_md_did;
}

static void add_str_attr(struct OrtNode *n, const char *name, const void *data, size_t len)
{
    struct OrtOpAttr *a = &n->attrs[n->num_attrs++];
    (void)snprintf(a->name, sizeof(a->name), "%s", name);
    a->type  = ORT_OP_ATTR_STRING;
    a->sdata = (const uint8_t *)data;
    a->slen  = len;
}

static void add_int_attr(struct OrtNode *n, const char *name, int64_t val)
{
    struct OrtOpAttr *a = &n->attrs[n->num_attrs++];
    (void)snprintf(a->name, sizeof(a->name), "%s", name);
    a->type = ORT_OP_ATTR_INT;
    a->ival = val;
}

int main(int argc, char **argv)
{
    /* argv: pkg_path emb_epc_path ext_epc_rel ext_base_dir in_bin golden_bin */
    OrtApiBase api_base;
    OrtEpFactory *factories[4];
    size_t num_factories = 0u;
    OrtEpDevice *ep_devs[4];
    size_t num_ep_devs = 0u;
    OrtSessionOptions sess_opts;
    OrtEp *ep = NULL;
    OrtAllocator *shared_alloc = NULL;
    OrtAllocator *ep_alloc = NULL;
    OrtDataTransferImpl *xfer = NULL;
    const OrtMemoryDevice *def_md = NULL;
    litenpu_ort_kernel_t *custom_k = NULL;
    uint8_t *pkg_buf = NULL, *emb_buf = NULL, *in_buf = NULL, *golden_buf = NULL;
    size_t pkg_len = 0u, emb_len = 0u, in_len = 0u, golden_len = 0u;
    OrtStatus *st = NULL;
    int rc;

    CHECK(argc == 7, "expected 6 CLI args");
    init_stub_apis();
    memset(&api_base, 0, sizeof(api_base));
    api_base.GetApi = stub_base_get_api;

    pkg_buf    = read_file_all(argv[1], &pkg_len);
    emb_buf    = read_file_all(argv[2], &emb_len);
    in_buf     = read_file_all(argv[5], &in_len);
    golden_buf = read_file_all(argv[6], &golden_len);
    CHECK(pkg_buf && emb_buf && in_buf && golden_buf, "read fixture inputs");

    CHECK(litenpu_ort_core_device_open_count() == 0u, "initial open_count == 0");

    /* 1. Create CustomOp kernel on mock:// -> open_count == 1 */
    rc = litenpu_ort_custom_op_create("mock://", pkg_buf, pkg_len, LITENPU_FALLBACK_DISABLED, &custom_k);
    CHECK(rc == LITENPU_OK && custom_k != NULL, "custom_op create");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count == 1 after CustomOp");

    /* 2. CreateEpFactories -> GetSupportedDevices -> CreateAllocator (deferred) + CreateDataTransfer */
    st = CreateEpFactories("LiteNPUExecutionProvider", &api_base, NULL, factories, 4u, &num_factories);
    CHECK(st == NULL && num_factories == 1u && factories[0] != NULL, "CreateEpFactories");
    CHECK(strcmp(factories[0]->GetName(factories[0]), "LiteNPUExecutionProvider") == 0, "GetName");
    CHECK(factories[0]->GetVendorId(factories[0]) == LITENPU_ORT_EP_VENDOR_ID, "GetVendorId");

    st = factories[0]->GetSupportedDevices(factories[0], NULL, 0u, ep_devs, 4u, &num_ep_devs);
    CHECK(st == NULL && num_ep_devs == 1u && ep_devs[0] != NULL && ep_devs[0]->alloc_mi != NULL, "GetSupportedDevices");

    st = factories[0]->CreateAllocator(factories[0], ep_devs[0]->alloc_mi, NULL, &shared_alloc);
    CHECK(st == NULL && shared_alloc != NULL, "factory CreateAllocator");

    st = factories[0]->CreateDataTransfer(factories[0], &xfer);
    CHECK(st == NULL && xfer != NULL, "factory CreateDataTransfer");

    /* 3. CreateEp with device_uri="mock://" & base_dir */
    memset(&sess_opts, 0, sizeof(sess_opts));
    (void)snprintf(sess_opts.keys[0], sizeof(sess_opts.keys[0]), "ep.litenpuexecutionprovider.device_uri");
    (void)snprintf(sess_opts.vals[0], sizeof(sess_opts.vals[0]), "mock://");
    (void)snprintf(sess_opts.keys[1], sizeof(sess_opts.keys[1]), "ep.litenpuexecutionprovider.base_dir");
    (void)snprintf(sess_opts.vals[1], sizeof(sess_opts.vals[1]), "%s", argv[4]);
    sess_opts.count = 2u;

    st = factories[0]->CreateEp(factories[0], &ep_devs[0]->hw, NULL, 1u, &sess_opts, NULL, &ep);
    CHECK(st == NULL && ep != NULL, "CreateEp");
    st = ep->GetDefaultMemoryDevice(ep, &def_md);
    CHECK(st == NULL && def_md != NULL, "GetDefaultMemoryDevice");
    CHECK(g_ep_api.MemoryDevice_GetDeviceType(def_md) == OrtMemoryInfoDeviceType_NPU, "default mem dev is NPU");
    CHECK(g_ep_api.MemoryDevice_GetVendorId(def_md) == LITENPU_ORT_EP_VENDOR_ID, "default mem dev vendor");

    /* Session allocator shares the exact same g_ort_dev_list singleton (open_count == 1) */
    st = ep->CreateAllocator(ep, ep_devs[0]->alloc_mi, &ep_alloc);
    CHECK(st == NULL && ep_alloc != NULL, "ep CreateAllocator");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count == 1 with CustomOp + EP Allocator");
    CHECK(litenpu_ort_ep_allocator_get_device(ep_alloc) == litenpu_ort_core_kernel_device(custom_k),
          "EP allocator shares exact device handle with CustomOp");

    /* 4. GetCapability positive + negative main_context=0 + legacy LiteNPUSubgraph unclaimed */
    {
        struct OrtNode ep_nd, legacy_nd, bad_mc_nd;
        struct OrtGraph g_ok, g_bad;
        struct OrtEpGraphSupportInfo gsi;

        memset(&ep_nd, 0, sizeof(ep_nd));
        (void)snprintf(ep_nd.name, sizeof(ep_nd.name), "ep_ok");
        (void)snprintf(ep_nd.domain, sizeof(ep_nd.domain), "com.microsoft");
        (void)snprintf(ep_nd.op_type, sizeof(ep_nd.op_type), "EPContext");
        ep_nd.num_inputs = 1u; ep_nd.num_outputs = 1u;
        add_str_attr(&ep_nd, "source", "LiteNPUExecutionProvider", strlen("LiteNPUExecutionProvider"));
        add_int_attr(&ep_nd, "main_context", 1);
        add_int_attr(&ep_nd, "embed_mode", 1);
        add_str_attr(&ep_nd, "ep_cache_context", emb_buf, emb_len);

        memset(&legacy_nd, 0, sizeof(legacy_nd));
        (void)snprintf(legacy_nd.name, sizeof(legacy_nd.name), "legacy_custom");
        (void)snprintf(legacy_nd.domain, sizeof(legacy_nd.domain), "com.litenpu");
        (void)snprintf(legacy_nd.op_type, sizeof(legacy_nd.op_type), "LiteNPUSubgraph");

        memset(&g_ok, 0, sizeof(g_ok));
        g_ok.nodes[0] = &ep_nd;
        g_ok.nodes[1] = &legacy_nd;
        g_ok.num_nodes = 2u;

        memset(&gsi, 0, sizeof(gsi));
        st = ep->GetCapability(ep, &g_ok, &gsi);
        CHECK(st == NULL && gsi.fused_count == 1u && gsi.fused_nodes[0] == &ep_nd,
              "GetCapability claims only EPContext, leaves LiteNPUSubgraph unclaimed");

        bad_mc_nd = ep_nd;
        bad_mc_nd.attrs[1].ival = 0; /* main_context=0 */
        memset(&g_bad, 0, sizeof(g_bad));
        g_bad.nodes[0] = &bad_mc_nd;
        g_bad.num_nodes = 1u;
        memset(&gsi, 0, sizeof(gsi));
        st = ep->GetCapability(ep, &g_bad, &gsi);
        CHECK(st != NULL && st->code == ORT_NOT_IMPLEMENTED, "GetCapability rejects main_context=0");
        g_ort_api.ReleaseStatus(st);
    }

    /* 5. Compile both embed_mode=1 and embed_mode=0 + negative corrupt & traversal errors */
    {
        struct OrtNode nd_emb, nd_ext, nd_corrupt, nd_trav;
        struct OrtGraph g_emb, g_ext, g_corrupt, g_trav;
        const OrtGraph *gs[2];
        const OrtNode *fns[2];
        OrtNodeComputeInfo *ncis[2];
        OrtNodeComputeInfo *bad_nci[1];
        uint8_t bad_env[16];
        const char *trav_rel = "../escape.epctx.bin";

        memset(&nd_emb, 0, sizeof(nd_emb));
        (void)snprintf(nd_emb.name, sizeof(nd_emb.name), "ep_emb");
        (void)snprintf(nd_emb.domain, sizeof(nd_emb.domain), "com.microsoft");
        (void)snprintf(nd_emb.op_type, sizeof(nd_emb.op_type), "EPContext");
        nd_emb.num_inputs = 1u; nd_emb.num_outputs = 1u;
        add_str_attr(&nd_emb, "source", "LiteNPUExecutionProvider", strlen("LiteNPUExecutionProvider"));
        add_int_attr(&nd_emb, "main_context", 1);
        add_int_attr(&nd_emb, "embed_mode", 1);
        add_str_attr(&nd_emb, "ep_cache_context", emb_buf, emb_len);
        memset(&g_emb, 0, sizeof(g_emb));
        g_emb.nodes[0] = &nd_emb; g_emb.num_nodes = 1u;

        memset(&nd_ext, 0, sizeof(nd_ext));
        (void)snprintf(nd_ext.name, sizeof(nd_ext.name), "ep_ext");
        (void)snprintf(nd_ext.domain, sizeof(nd_ext.domain), "com.microsoft");
        (void)snprintf(nd_ext.op_type, sizeof(nd_ext.op_type), "EPContext");
        nd_ext.num_inputs = 1u; nd_ext.num_outputs = 1u;
        add_str_attr(&nd_ext, "source", "LiteNPUExecutionProvider", strlen("LiteNPUExecutionProvider"));
        add_int_attr(&nd_ext, "main_context", 1);
        add_int_attr(&nd_ext, "embed_mode", 0);
        add_str_attr(&nd_ext, "ep_cache_context", argv[3], strlen(argv[3]));
        memset(&g_ext, 0, sizeof(g_ext));
        g_ext.nodes[0] = &nd_ext; g_ext.num_nodes = 1u;

        gs[0] = &g_emb; gs[1] = &g_ext;
        fns[0] = &nd_emb; fns[1] = &nd_ext;
        ncis[0] = NULL; ncis[1] = NULL;
        st = ep->Compile(ep, gs, fns, 2u, ncis, NULL);
        CHECK(st == NULL && ncis[0] != NULL && ncis[1] != NULL, "Compile 2 subgraphs (embed=1 & embed=0)");
        CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 after 2 EP kernels");

        /* Negative Compile: corrupt payload */
        memset(bad_env, 0xAA, sizeof(bad_env));
        nd_corrupt = nd_emb;
        nd_corrupt.attrs[3].sdata = bad_env;
        nd_corrupt.attrs[3].slen  = sizeof(bad_env);
        memset(&g_corrupt, 0, sizeof(g_corrupt));
        g_corrupt.nodes[0] = &nd_corrupt; g_corrupt.num_nodes = 1u;
        const OrtGraph *gbad1[1] = { &g_corrupt };
        const OrtNode *fbad1[1] = { &nd_corrupt };
        st = ep->Compile(ep, gbad1, fbad1, 1u, bad_nci, NULL);
        CHECK(st != NULL, "Compile rejects corrupt envelope");
        g_ort_api.ReleaseStatus(st);

        /* Negative Compile: traversal path */
        nd_trav = nd_ext;
        nd_trav.attrs[3].sdata = (const uint8_t *)trav_rel;
        nd_trav.attrs[3].slen  = strlen(trav_rel);
        memset(&g_trav, 0, sizeof(g_trav));
        g_trav.nodes[0] = &nd_trav; g_trav.num_nodes = 1u;
        const OrtGraph *gbad2[1] = { &g_trav };
        const OrtNode *fbad2[1] = { &nd_trav };
        st = ep->Compile(ep, gbad2, fbad2, 1u, bad_nci, NULL);
        CHECK(st != NULL, "Compile rejects traversal path");
        g_ort_api.ReleaseStatus(st);

        /* 6. Exercise OrtAllocator + OrtDataTransferImpl (H2D/D2D/D2H) + Compute (CPU + DEVICE_ONLY BO + bad token) */
        {
            void *dev_tok_in  = ep_alloc->Alloc(ep_alloc, in_len);
            void *dev_tok_mid = shared_alloc->Alloc(shared_alloc, in_len);
            void *dev_tok_out = ep_alloc->Alloc(ep_alloc, golden_len);
            uint8_t *host_out = (uint8_t *)calloc(golden_len, 1u);
            struct OrtValue v_cpu_in, v_cpu_out, v_dev_in, v_dev_mid, v_dev_out;
            struct OrtKernelContext kc;
            void *cstate = NULL;
            OrtKeyValuePairs *stats_kv = NULL;

            CHECK(dev_tok_in && dev_tok_mid && dev_tok_out && host_out, "alloc device BO tokens");
            CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 with deferred shared_alloc active");

            st = ep_alloc->GetStats(ep_alloc, &stats_kv);
            CHECK(st == NULL && stats_kv != NULL, "ep_alloc GetStats");
            g_ort_api.ReleaseKeyValuePairs(stats_kv);

            memset(&v_cpu_in, 0, sizeof(v_cpu_in));
            v_cpu_in.tinfo.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
            v_cpu_in.tinfo.ndim = 2u; v_cpu_in.tinfo.dims[0] = 16; v_cpu_in.tinfo.dims[1] = 16;
            v_cpu_in.mem_dev.dev_type = OrtMemoryInfoDeviceType_CPU;
            v_cpu_in.data = in_buf; v_cpu_in.bytes = in_len;

            v_cpu_out = v_cpu_in;
            v_cpu_out.data = host_out; v_cpu_out.bytes = golden_len;

            v_dev_in = v_cpu_in;
            v_dev_in.mem_dev = *def_md;
            v_dev_in.data = dev_tok_in;

            v_dev_mid = v_dev_in;
            v_dev_mid.data = dev_tok_mid;

            v_dev_out = v_dev_in;
            v_dev_out.data = dev_tok_out;
            v_dev_out.bytes = golden_len;

            /* H2D + D2D via OrtDataTransferImpl */
            CHECK(xfer->CanCopy(xfer, &v_cpu_in.mem_dev, &v_dev_in.mem_dev), "CanCopy H2D");
            CHECK(xfer->CanCopy(xfer, &v_dev_in.mem_dev, &v_dev_mid.mem_dev), "CanCopy D2D");
            CHECK(xfer->CanCopy(xfer, &v_dev_out.mem_dev, &v_cpu_out.mem_dev), "CanCopy D2H");
            const OrtValue *h2d_src[1] = { &v_cpu_in };
            OrtValue *h2d_dst[1] = { &v_dev_in };
            st = xfer->CopyTensors(xfer, h2d_src, h2d_dst, NULL, 1u);
            CHECK(st == NULL, "CopyTensors H2D");

            const OrtValue *d2d_src[1] = { &v_dev_in };
            OrtValue *d2d_dst[1] = { &v_dev_mid };
            st = xfer->CopyTensors(xfer, d2d_src, d2d_dst, NULL, 1u);
            CHECK(st == NULL, "CopyTensors D2D");

            /* Execute embed=1 kernel directly on DEVICE_ONLY BOs */
            st = ncis[0]->CreateState(ncis[0], NULL, &cstate);
            CHECK(st == NULL, "CreateState");
            kc.num_inputs = 1u; kc.inputs[0] = &v_dev_mid;
            kc.num_outputs = 1u; kc.outputs[0] = &v_dev_out;
            st = ncis[0]->Compute(ncis[0], cstate, &kc);
            CHECK(st == NULL, "Compute on DEVICE_ONLY BOs");

            const OrtValue *d2h_src[1] = { &v_dev_out };
            OrtValue *d2h_dst[1] = { &v_cpu_out };
            st = xfer->CopyTensors(xfer, d2h_src, d2h_dst, NULL, 1u);
            CHECK(st == NULL, "CopyTensors D2H");
            CHECK(memcmp(host_out, golden_buf, golden_len) == 0, "DEVICE_ONLY BO compute 0-ULP");

            /* Execute embed=0 kernel on CPU tensors */
            memset(host_out, 0x55, golden_len);
            kc.inputs[0] = &v_cpu_in;
            kc.outputs[0] = &v_cpu_out;
            st = ncis[1]->Compute(ncis[1], NULL, &kc);
            CHECK(st == NULL, "Compute embed=0 on CPU tensors");
            CHECK(memcmp(host_out, golden_buf, golden_len) == 0, "embed=0 CPU compute 0-ULP");

            /* Negative: corrupt/unregistered BO handles rejected cleanly (ZERO dereference) */
            {
                litenpu_ort_bo_token_t bad_tok;
                litenpu_ort_bo_token_t resolved_tok;
                struct OrtValue v_bad = v_dev_in;
                memset(&bad_tok, 0, sizeof(bad_tok));
                bad_tok.magic = 0xDEADBEEFULL;
                v_bad.data = &bad_tok;
                kc.inputs[0] = &v_bad;
                kc.outputs[0] = &v_dev_out;
                st = ncis[0]->Compute(ncis[0], cstate, &kc);
                CHECK(st != NULL && st->code == ORT_INVALID_ARGUMENT, "stack/corrupt BO token rejected");
                g_ort_api.ReleaseStatus(st);

                /* Forged non-dereferenceable synthetic address never allocated -> rejected safely */
                v_bad.data = (void *)(uintptr_t)(LITENPU_ORT_EP_HANDLE_BASE + (uintptr_t)0x1000000u);
                st = ncis[0]->Compute(ncis[0], cstate, &kc);
                CHECK(st != NULL && st->code == ORT_INVALID_ARGUMENT, "forged synthetic handle rejected by Compute");
                g_ort_api.ReleaseStatus(st);

                {
                    const OrtValue *bad_src[1] = { &v_bad };
                    OrtValue *bad_dst[1] = { &v_cpu_out };
                    st = xfer->CopyTensors(xfer, bad_src, bad_dst, NULL, 1u);
                    CHECK(st != NULL && st->code == ORT_INVALID_ARGUMENT, "forged synthetic handle rejected by D2H");
                    g_ort_api.ReleaseStatus(st);
                }

                CHECK(litenpu_ort_ep_bo_resolve(NULL, &resolved_tok) == 0, "resolve(NULL) == 0");
                CHECK(litenpu_ort_ep_bo_resolve(&bad_tok, &resolved_tok) == 0, "resolve(&stack) == 0");
                CHECK(litenpu_ort_ep_bo_resolve(v_bad.data, &resolved_tok) == 0, "resolve(forged) == 0");
            }

            /* 6b. Synthetic BO Handle Range Registry: sub-allocated slab (MemoryPatternPlanner),
             *     overlapping D2D, bo_offset > 0 direct-BO Compute, OOB rejection & interior Free. */
            {
                const size_t stride = ((in_len > golden_len ? in_len : golden_len) + 255u) & ~(size_t)255u;
                const size_t slab_bytes = stride * 3u;
                void *slab = ep_alloc->Alloc(ep_alloc, slab_bytes);
                void *slab_next = ep_alloc->Alloc(ep_alloc, 128u);
                litenpu_ort_bo_token_t rtok;
                uint8_t *slab_p0 = NULL;
                uint8_t *slab_p1 = NULL;
                uint8_t *slab_p2 = NULL;
                uint8_t *ov_src_buf = NULL;
                uint8_t *ov_got_buf = NULL;
                uint8_t *ov_ref_buf = NULL;
                struct OrtValue v_sub0, v_sub1, v_sub2, v_oob, v_ov_cpu, v_ov_dev0, v_ov_dev1;
                size_t bi;

                CHECK(slab != NULL && slab_next != NULL, "alloc peak slab and next slab");
                CHECK((uintptr_t)slab >= LITENPU_ORT_EP_HANDLE_BASE, "slab >= HANDLE_BASE");
                CHECK(((uintptr_t)slab & 63u) == 0u, "slab 64B aligned");
                CHECK((uintptr_t)slab_next >= ((uintptr_t)slab + slab_bytes + LITENPU_ORT_EP_HANDLE_GUARD),
                      "next slab respects >=64B guard gap");

                slab_p0 = (uint8_t *)slab;
                slab_p1 = (uint8_t *)slab + stride;
                slab_p2 = (uint8_t *)slab + (stride * 2u);

                /* Resolve base, interior, and guard-gap boundary */
                CHECK(litenpu_ort_ep_bo_resolve(slab_p0, &rtok) == 1 && rtok.byte_offset == 0u && rtok.size_bytes == slab_bytes,
                      "resolve slab base");
                CHECK(litenpu_ort_ep_bo_resolve(slab_p1, &rtok) == 1 && rtok.byte_offset == (uint64_t)stride,
                      "resolve slab interior offset 1");
                CHECK(litenpu_ort_ep_bo_resolve(slab_p2, &rtok) == 1 && rtok.byte_offset == (uint64_t)(stride * 2u),
                      "resolve slab interior offset 2");
                CHECK(litenpu_ort_ep_bo_resolve((uint8_t *)slab + slab_bytes, &rtok) == 0,
                      "resolve exact end / guard gap rejected");

                /* Sub-slice H2D -> D2D -> direct DEVICE_ONLY Compute (both in & out bo_offset > 0 in same slab!) -> D2H */
                v_sub0 = v_dev_in; v_sub0.data = slab_p0; v_sub0.bytes = in_len;
                v_sub1 = v_dev_in; v_sub1.data = slab_p1; v_sub1.bytes = in_len;
                v_sub2 = v_dev_out; v_sub2.data = slab_p2; v_sub2.bytes = golden_len;

                {
                    const OrtValue *s1[1] = { &v_cpu_in };
                    OrtValue *d1[1] = { &v_sub0 };
                    st = xfer->CopyTensors(xfer, s1, d1, NULL, 1u);
                    CHECK(st == NULL, "sub-slice H2D at offset 0");

                    const OrtValue *s2[1] = { &v_sub0 };
                    OrtValue *d2[1] = { &v_sub1 };
                    st = xfer->CopyTensors(xfer, s2, d2, NULL, 1u);
                    CHECK(st == NULL, "sub-slice D2D 0 -> stride within same slab");
                }

                kc.num_inputs = 1u; kc.inputs[0] = &v_sub1;
                kc.num_outputs = 1u; kc.outputs[0] = &v_sub2;
                st = ncis[0]->Compute(ncis[0], cstate, &kc);
                CHECK(st == NULL, "direct DEVICE_ONLY BO Compute with bo_offset > 0 in same slab");

                memset(host_out, 0x33, golden_len);
                {
                    const OrtValue *s3[1] = { &v_sub2 };
                    OrtValue *d3[1] = { &v_cpu_out };
                    st = xfer->CopyTensors(xfer, s3, d3, NULL, 1u);
                    CHECK(st == NULL, "sub-slice D2H from 2*stride");
                    CHECK(memcmp(host_out, golden_buf, golden_len) == 0, "sub-slice bo_offset > 0 Compute 0-ULP");
                }

                /* Overlapping D2D inside the same slab BO (backward + forward memmove parity) */
                ov_src_buf = (uint8_t *)malloc(in_len);
                ov_got_buf = (uint8_t *)malloc(in_len);
                ov_ref_buf = (uint8_t *)malloc(in_len);
                CHECK(ov_src_buf && ov_got_buf && ov_ref_buf, "alloc overlap scratch");
                for (bi = 0u; bi < in_len; ++bi) {
                    ov_src_buf[bi] = (uint8_t)((bi * 37u + 13u) & 0xFFu);
                }
                v_ov_cpu = v_cpu_in; v_ov_cpu.data = ov_src_buf; v_ov_cpu.bytes = in_len;
                v_ov_dev0 = v_dev_in; v_ov_dev0.data = slab_p0; v_ov_dev0.bytes = in_len;
                v_ov_dev1 = v_dev_in; v_ov_dev1.data = slab_p0 + 64u; v_ov_dev1.bytes = in_len;
                {
                    const OrtValue *s_h2d[1] = { &v_ov_cpu };
                    OrtValue *d_h2d[1] = { &v_ov_dev0 };
                    const OrtValue *s_back[1] = { &v_ov_dev0 };
                    OrtValue *d_back[1] = { &v_ov_dev1 };
                    const OrtValue *s_d2h[1] = { &v_ov_dev1 };
                    OrtValue *d_d2h[1] = { &v_ov_cpu };

                    st = xfer->CopyTensors(xfer, s_h2d, d_h2d, NULL, 1u);
                    CHECK(st == NULL, "overlap seed H2D");
                    st = xfer->CopyTensors(xfer, s_back, d_back, NULL, 1u);
                    CHECK(st == NULL, "overlapping backward D2D within same slab");
                    v_ov_cpu.data = ov_got_buf;
                    st = xfer->CopyTensors(xfer, s_d2h, d_d2h, NULL, 1u);
                    CHECK(st == NULL, "overlap backward D2H");
                    CHECK(memcmp(ov_got_buf, ov_src_buf, in_len) == 0, "overlapping backward D2D exact bytes");

                    /* Now overlapping forward D2D: (slab + 64) -> (slab + 0) */
                    {
                        const OrtValue *s_fwd[1] = { &v_ov_dev1 };
                        OrtValue *d_fwd[1] = { &v_ov_dev0 };
                        const OrtValue *s_d2h2[1] = { &v_ov_dev0 };
                        st = xfer->CopyTensors(xfer, s_fwd, d_fwd, NULL, 1u);
                        CHECK(st == NULL, "overlapping forward D2D within same slab");
                        memset(ov_got_buf, 0, in_len);
                        st = xfer->CopyTensors(xfer, s_d2h2, d_d2h, NULL, 1u);
                        CHECK(st == NULL, "overlap forward D2H");
                        CHECK(memcmp(ov_got_buf, ov_src_buf, in_len) == 0, "overlapping forward D2D exact bytes");
                    }
                }
                free(ov_src_buf);
                free(ov_got_buf);
                free(ov_ref_buf);

                /* Sub-slice OOB bounds rejection (offset + size > logical_size) */
                v_oob = v_dev_in;
                v_oob.data = (uint8_t *)slab + (slab_bytes - 64u); /* only 64 bytes left, but in_len == 256 */
                v_oob.bytes = in_len;
                {
                    const OrtValue *soob1[1] = { &v_cpu_in };
                    OrtValue *doob1[1] = { &v_oob };
                    const OrtValue *soob2[1] = { &v_oob };
                    OrtValue *doob2[1] = { &v_cpu_out };
                    st = xfer->CopyTensors(xfer, soob1, doob1, NULL, 1u);
                    CHECK(st != NULL && st->code == ORT_INVALID_ARGUMENT, "OOB sub-slice H2D rejected");
                    g_ort_api.ReleaseStatus(st);
                    st = xfer->CopyTensors(xfer, soob2, doob2, NULL, 1u);
                    CHECK(st != NULL && st->code == ORT_INVALID_ARGUMENT, "OOB sub-slice D2H rejected");
                    g_ort_api.ReleaseStatus(st);
                    kc.inputs[0] = &v_oob;
                    kc.outputs[0] = &v_sub2;
                    st = ncis[0]->Compute(ncis[0], cstate, &kc);
                    CHECK(st != NULL && st->code == ORT_INVALID_ARGUMENT, "OOB sub-slice Compute rejected");
                    g_ort_api.ReleaseStatus(st);
                }

                /* Interior-pointer Free & wrong-owner Free are safe no-ops; slab stays valid */
                ep_alloc->Free(ep_alloc, slab_p1);
                ep_alloc->Free(ep_alloc, slab_p2);
                ep_alloc->Free(ep_alloc, (uint8_t *)slab + 1u);
                shared_alloc->Free(shared_alloc, slab); /* wrong owner allocator */
                CHECK(litenpu_ort_ep_bo_resolve(slab_p0, &rtok) == 1,
                      "slab survives interior and wrong-owner Free calls");

                /* Exact Free removes slab; double-Free is a safe no-op; resolve returns 0 */
                ep_alloc->Free(ep_alloc, slab);
                ep_alloc->Free(ep_alloc, slab);
                CHECK(litenpu_ort_ep_bo_resolve(slab_p0, &rtok) == 0, "freed slab resolve returns 0");
                CHECK(litenpu_ort_ep_bo_resolve(slab_p1, &rtok) == 0, "freed slab interior resolve returns 0");
                ep_alloc->Free(ep_alloc, slab_next);
                CHECK(litenpu_ort_ep_bo_resolve(slab_next, &rtok) == 0, "freed slab_next resolve returns 0");
            }

            ncis[0]->ReleaseState(ncis[0], cstate);
            ep_alloc->Free(ep_alloc, dev_tok_in);
            shared_alloc->Free(shared_alloc, dev_tok_mid);
            ep_alloc->Free(ep_alloc, dev_tok_out);
            free(host_out);
        }

        ep->ReleaseNodeComputeInfos(ep, ncis, 2u);
    }

    /* 7. Full teardown and open_count == 0 check */
    xfer->Release(xfer);
    factories[0]->ReleaseAllocator(factories[0], ep_alloc);
    factories[0]->ReleaseAllocator(factories[0], shared_alloc);
    factories[0]->ReleaseEp(factories[0], ep);
    g_ep_api.ReleaseEpDevice(ep_devs[0]);
    st = ReleaseEpFactory(factories[0]);
    CHECK(st == NULL, "ReleaseEpFactory");

    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count == 1 while CustomOp still lives");
    litenpu_ort_custom_op_destroy(custom_k);
    CHECK(litenpu_ort_core_device_open_count() == 0u, "open_count == 0 after full teardown");

    free(pkg_buf);
    free(emb_buf);
    free(in_buf);
    free(golden_buf);
    printf("ASAN_EP_LIFECYCLE_PASS\n");
    return 0;
}
'''


class TestStage3BPluginEpRuntime(unittest.TestCase):
    """Comprehensive Stage 3B Plugin EP runtime & verification suite."""

    cc: str | None = None
    ort_include_dir: Path | None = None
    ep_so: Path = _WORK_DIR / "liblitenpu_ort_ep.so"
    custom_so: Path = _WORK_DIR / "liblitenpu_ort.so"
    ep_dev: ort.OrtEpDevice | None = None
    ep_mem_info: object | None = None
    _ep_registered: bool = False

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = shutil.which("gcc") or shutil.which("cc")
        if cls.cc is None:
            raise RuntimeError("Host C compiler (gcc/cc) is required")

        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        _TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)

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
        cls.ort_include_dir = Path(inc)

        env = os.environ.copy()
        env["ORT_INCLUDE_DIR"] = str(cls.ort_include_dir)
        build_proc = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"OUT_DIR={_WORK_DIR}",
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
        if build_proc.returncode != 0:
            raise RuntimeError(
                f"make driver all ort_plugin ort_plugin_ep failed (rc={build_proc.returncode}):\n"
                f"STDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
            )

        # Register Plugin EP library once for the test class.
        existing = [d for d in ort.get_ep_devices() if d.ep_name == _EP_NAME]
        if not existing:
            ort.register_execution_provider_library(_EP_NAME, str(cls.ep_so.resolve()))
            cls._ep_registered = True
            existing = [d for d in ort.get_ep_devices() if d.ep_name == _EP_NAME]
        if len(existing) != 1:
            raise RuntimeError(f"Expected 1 {_EP_NAME} OrtEpDevice, got {len(existing)}")
        cls.ep_dev = existing[0]
        cls.ep_mem_info = cls.ep_dev.memory_info(ort.OrtDeviceMemoryType.DEFAULT)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.ep_dev = None
        cls.ep_mem_info = None
        if cls._ep_registered:
            try:
                ort.unregister_execution_provider_library(_EP_NAME)
            except Exception:
                pass
            cls._ep_registered = False

    def _make_ep_session(
        self,
        model_or_bytes: Path | bytes,
        *,
        device_uri: str = "mock://",
        extra_opts: dict[str, str] | None = None,
        use_providers_arg: bool = False,
    ) -> ort.InferenceSession:
        assert self.ep_dev is not None
        opts: dict[str, str] = {"device_uri": device_uri}
        if extra_opts:
            opts.update(extra_opts)
        src: str | bytes = str(model_or_bytes) if isinstance(model_or_bytes, Path) else model_or_bytes
        if use_providers_arg:
            return ort.InferenceSession(src, providers=[(_EP_NAME, opts)])
        so = ort.SessionOptions()
        so.add_provider_for_devices([self.ep_dev], opts)
        return ort.InferenceSession(src, sess_options=so)

    # 1. Build-Flavor Separation & Linkage ---------------------------------------------------------

    def test_01_flavor_separation_and_linkage(self) -> None:
        self.assertTrue(self.custom_so.is_file())
        self.assertTrue(self.ep_so.is_file())

        # Also verify adapters/onnxruntime Makefile `plugin_ep` target succeeds cleanly.
        assert self.ort_include_dir is not None
        env = os.environ.copy()
        env["ORT_INCLUDE_DIR"] = str(self.ort_include_dir)
        mk_ep = subprocess.run(
            [
                "make",
                "-C",
                str(_ADAPTER_DIR),
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"DRV_DIR={_WORK_DIR}",
                "plugin_ep",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(mk_ep.returncode, 0, f"adapters/onnxruntime plugin_ep failed:\n{mk_ep.stderr}")

        def _exported_syms(so_path: Path) -> set[str]:
            p = subprocess.run(
                ["nm", "-D", "--defined-only", str(so_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            syms: set[str] = set()
            for line in p.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    syms.add(parts[-1])
            return syms

        def _needed_libs(so_path: Path) -> list[str]:
            p = subprocess.run(
                ["readelf", "-d", str(so_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            return [ln.strip() for ln in p.stdout.splitlines() if "(NEEDED)" in ln]

        portable_syms = _exported_syms(self.custom_so)
        ep_syms = _exported_syms(self.ep_so)

        # Portable CustomOp DSO: RegisterCustomOps present, ZERO EP or internal symbols.
        self.assertIn("RegisterCustomOps", portable_syms)
        self.assertNotIn("CreateEpFactories", portable_syms)
        self.assertNotIn("ReleaseEpFactory", portable_syms)
        for prefix in (
            "litenpu_ort_core_",
            "litenpu_ort_ep_allocator_",
            "litenpu_ort_ep_bo_",
            "litenpu_ort_ep_data_transfer_",
            "litenpu_epc_",
        ):
            leaked = [s for s in portable_syms if s.startswith(prefix)]
            self.assertEqual(leaked, [], f"Portable .so leaked {prefix}*: {leaked}")

        # Plugin EP DSO: RegisterCustomOps + CreateEpFactories + ReleaseEpFactory, ZERO internal leaks.
        self.assertIn("RegisterCustomOps", ep_syms)
        self.assertIn("CreateEpFactories", ep_syms)
        self.assertIn("ReleaseEpFactory", ep_syms)
        for prefix in (
            "litenpu_ort_core_",
            "litenpu_ort_ep_allocator_",
            "litenpu_ort_ep_bo_",
            "litenpu_ort_ep_data_transfer_",
            "litenpu_epc_",
        ):
            leaked = [s for s in ep_syms if s.startswith(prefix)]
            self.assertEqual(leaked, [], f"Plugin EP .so leaked {prefix}*: {leaked}")

        # Zero -lonnxruntime linkage in both DSOs.
        for label, so_path in (("portable", self.custom_so), ("plugin_ep", self.ep_so)):
            needed = _needed_libs(so_path)
            self.assertFalse(
                any("onnxruntime" in ln.lower() for ln in needed),
                f"{label} DSO must not link libonnxruntime: {needed}",
            )
            self.assertTrue(
                any("liblitenpu.so" in ln for ln in needed),
                f"{label} DSO should link liblitenpu.so: {needed}",
            )

        # Boundary & zero-absolute-path checks on new Plugin EP files.
        for p in (_EP_H, _EP_C):
            txt = p.read_text(encoding="utf-8")
            inc_lines = [ln for ln in txt.splitlines() if ln.lstrip().startswith("#include")]
            for ln in inc_lines:
                self.assertNotIn("internal", ln, f"Forbidden internal include in {p.name}: {ln}")
            self.assertEqual(
                check_layers.find_absolute_paths_in_text(txt, str(p.relative_to(_REPO_ROOT))),
                [],
            )

    # 2. Shared Process-Wide g_ort_dev_list Singleton & Coexistence --------------------------------

    def test_02_shared_device_singleton(self) -> None:
        assert self.ep_dev is not None
        hw_cfg = _hw_cfg_cnn()
        model = _build_qdq_gemm_onnx(16, 16, 16, seed=102)
        pkg_bytes = bytes(compile_onnx_to_package(model, hw_config=hw_cfg).pkg_bytes)
        rng = np.random.default_rng(202)
        x_f32 = (rng.integers(-48, 48, size=(16, 16), dtype=np.int8).astype(np.float32)) * 0.0625

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)
            m_custom = ep_partitioner.partition_onnx_for_litenpu(
                model, hw_config=hw_cfg, output_format="custom_op"
            )
            m_epc = ep_partitioner.partition_onnx_for_litenpu(
                model, hw_config=hw_cfg, output_format="epcontext", ep_embed_mode=1
            )
            p_custom = td / "custom.onnx"
            p_epc = td / "epc.onnx"
            onnx.save(m_custom, str(p_custom))
            onnx.save(m_epc, str(p_epc))

            # Coexistence: load BOTH CustomOp and Plugin EP from the SINGLE liblitenpu_ort_ep.so!
            sess_custom = _make_custom_op_session(p_custom, self.ep_so, device_uri="mock://")
            sess_ep = self._make_ep_session(p_epc, device_uri="mock://")

            out_custom = sess_custom.run(None, {"X": x_f32})[0]
            out_ep = sess_ep.run(None, {"X": x_f32})[0]
            self.assertTrue(np.array_equal(out_custom, out_ep), "CustomOp vs Plugin EP 0-ULP mismatch")

            # Also verify exact open_count == 1 -> 0 across CustomOp + EP + Allocator in C probe
            # (exercised thoroughly under ASAN/UBSAN/LSAN in test_07 as well).
            del sess_custom, sess_ep

            # Check EP device metadata exposed by ORT 1.32.0.
            self.assertEqual(self.ep_dev.ep_name, _EP_NAME)
            self.assertEqual(self.ep_dev.ep_vendor, "LiteNPU")
            self.assertEqual(self.ep_dev.device.type, ort.OrtHardwareDeviceType.NPU)
            self.assertEqual(self.ep_dev.device.vendor_id, _VENDOR_ID)
            self.assertEqual(self.ep_dev.device.device_id, 0)
            self.assertEqual(self.ep_dev.ep_metadata.get("version"), "1.0.0")
            self.assertGreater(len(pkg_bytes), 128)

    # 3. Single-Island & Multi-Island (embed_mode=1 & embed_mode=0) 0-ULP --------------------------

    def test_03_single_and_multi_island_embed_and_external_0ulp(self) -> None:
        hw_cfg = _hw_cfg_cnn()
        rng = np.random.default_rng(303)

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)

            # 3a. Single-island native INT8 + FP32 QDQ in embed_mode=1 & embed_mode=0
            base_model = _build_qdq_gemm_onnx(16, 16, 16, seed=3031)
            pkg_bytes = bytes(compile_onnx_to_package(base_model, hw_config=hw_cfg).pkg_bytes)
            q_in = rng.integers(-60, 61, size=(16, 16), dtype=np.int8)
            x_f32 = q_in.astype(np.float32) * 0.0625
            golden_i8 = np.asarray(GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run(q_in)[0], dtype=np.int8)
            golden_f32 = golden_i8.astype(np.float32) * 0.125

            # Embedded binary EPContext node (assert embedded 0x00 and non-UTF-8 >= 0x80 bytes!)
            ep_nd_emb = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=hw_cfg,
                embed_mode=1,
                node_name="single_emb",
            )
            raw_ctx_attr = next(a.s for a in ep_nd_emb.attribute if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT)
            self.assertIn(0x00, raw_ctx_attr, "embed_mode=1 payload must exercise embedded NUL bytes")
            self.assertTrue(
                any(b >= 0x80 for b in raw_ctx_attr),
                "embed_mode=1 payload must exercise non-UTF-8 bytes",
            )

            m_emb_i8 = ep_context.build_ep_context_model(
                ep_node=ep_nd_emb,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 16])],
            )
            p_emb_i8 = td / "single_emb_i8.onnx"
            onnx.save(m_emb_i8, str(p_emb_i8))

            # Verify BOTH add_provider_for_devices AND providers=[("LiteNPUExecutionProvider", ...)]
            for use_prov in (False, True):
                sess = self._make_ep_session(p_emb_i8, use_providers_arg=use_prov)
                out = sess.run(None, {"X": q_in})[0]
                self.assertTrue(
                    np.array_equal(out, golden_i8),
                    f"Single-island embed=1 INT8 mismatch (use_providers_arg={use_prov})",
                )
                del sess

            # External sidecar embed_mode=0 (both file-loaded AND memory-bytes + explicit base_dir)
            ext_dir = td / "single_ext_dir"
            ext_dir.mkdir()
            ep_nd_ext = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=hw_cfg,
                embed_mode=0,
                sidecar_dir=ext_dir,
                node_name="single_ext",
            )
            m_ext_f32 = ep_context.build_ep_context_model(
                ep_node=ep_nd_ext,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [16, 16])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [16, 16])],
            )
            p_ext_f32 = ext_dir / "model.onnx"
            onnx.save(m_ext_f32, str(p_ext_f32))

            sess_ext_file = self._make_ep_session(p_ext_f32)
            out_ext_file = sess_ext_file.run(None, {"X": x_f32})[0]
            self.assertTrue(np.array_equal(out_ext_file, golden_f32))
            del sess_ext_file

            sess_ext_mem = self._make_ep_session(
                p_ext_f32.read_bytes(), extra_opts={"base_dir": str(ext_dir)}
            )
            out_ext_mem = sess_ext_mem.run(None, {"X": x_f32})[0]
            self.assertTrue(np.array_equal(out_ext_mem, golden_f32))
            del sess_ext_mem

            # 3b. Multi-island (2 LiteNPU islands separated by CPU Sin) in embed=1 & embed=0
            two_island_src = _build_two_island_qdq_onnx()
            m_two_custom = ep_partitioner.partition_onnx_for_litenpu(
                two_island_src, hw_config=hw_cfg, output_format="custom_op"
            )
            p_two_custom = td / "two_custom.onnx"
            onnx.save(m_two_custom, str(p_two_custom))
            sess_two_custom = _make_custom_op_session(p_two_custom, self.custom_so)
            ref_two = sess_two_custom.run(None, {"X": x_f32})[0]
            del sess_two_custom

            for mode in (1, 0):
                mdir = td / f"two_epc_m{mode}"
                mdir.mkdir()
                m_two_epc = ep_partitioner.partition_onnx_for_litenpu(
                    two_island_src,
                    hw_config=hw_cfg,
                    output_format="epcontext",
                    ep_embed_mode=mode,
                    ep_sidecar_dir=mdir if mode == 0 else None,
                )
                ep_nodes = [n for n in m_two_epc.graph.node if ep_context.is_litenpu_ep_context_node(n)]
                self.assertEqual(len(ep_nodes), 2, f"Expected 2 EPContext islands (embed_mode={mode})")
                p_two_epc = mdir / "model.onnx"
                onnx.save(m_two_epc, str(p_two_epc))
                sess_two_ep = self._make_ep_session(p_two_epc)
                out_two_ep = sess_two_ep.run(None, {"X": x_f32})[0]
                self.assertTrue(
                    np.array_equal(out_two_ep, ref_two),
                    f"Multi-island embed_mode={mode} 0-ULP mismatch vs CustomOp",
                )
                del sess_two_ep

    # 4. Multi-M Tiers, TP2 Sharding, STATE_INOUT, and G-04 Wrapper Fusion -------------------------

    def test_04_multi_m_tiers_tp2_state_inout_and_wrapper_fusion(self) -> None:
        hw_cnn = _hw_cfg_cnn(num_engines=1)
        hw_tp2 = _hw_cfg_cnn(num_engines=2)
        hw_full = _hw_cfg_full(num_engines=1)
        rng = np.random.default_rng(404)

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)

            # 4a. Dynamic Multi-M tiers (M=1 decode, M=8 prefill tier, M=5 strip-mined)
            w_shared = rng.integers(-35, 36, size=(16, 16), dtype=np.int8)
            pkg_m1 = bytes(
                compile_onnx_to_package(_build_qdq_gemm_onnx(1, 16, 16, w_q=w_shared), hw_config=hw_cnn).pkg_bytes
            )
            pkg_m8 = bytes(
                compile_onnx_to_package(_build_qdq_gemm_onnx(8, 16, 16, w_q=w_shared), hw_config=hw_cnn).pkg_bytes
            )
            emu_m1 = GoldenTileEmulator(pkg_m1, hw_config=hw_cnn)
            emu_m8 = GoldenTileEmulator(pkg_m8, hw_config=hw_cnn)

            vi_dyn = {
                "X": helper.make_tensor_value_info("X", TensorProto.INT8, ["M", 16]),
                "Y": helper.make_tensor_value_info("Y", TensorProto.INT8, ["M", 16]),
            }
            for mode in (1, 0):
                mdir = td / f"mtier_m{mode}"
                mdir.mkdir()
                nd_mtier = ep_context.build_ep_context_node_from_subgraph(
                    inputs=["X"],
                    outputs=["Y"],
                    variants=[
                        ep_context.SubgraphVariantSpec(
                            pkg_bytes=pkg_m1, role=epc.EPC_VARIANT_ROLE_DECODE, m_val=1
                        ),
                        ep_context.SubgraphVariantSpec(
                            pkg_bytes=pkg_m8,
                            role=epc.EPC_VARIANT_ROLE_PREFILL_TIER,
                            m_val=8,
                            shared_weights=True,
                        ),
                    ],
                    hw_config=hw_cnn,
                    vi_map=vi_dyn,
                    embed_mode=mode,
                    num_m_tiers=2,
                    sidecar_dir=mdir if mode == 0 else None,
                    node_name="mtier_epc",
                )
                m_mtier = ep_context.build_ep_context_model(
                    ep_node=nd_mtier,
                    graph_inputs=[vi_dyn["X"]],
                    graph_outputs=[vi_dyn["Y"]],
                )
                p_mtier = mdir / "model.onnx"
                onnx.save(m_mtier, str(p_mtier))
                sess_mt = self._make_ep_session(p_mtier)

                # M=1 decode
                x1 = rng.integers(-48, 49, size=(1, 16), dtype=np.int8)
                g1 = np.asarray(emu_m1.run(x1)[0], dtype=np.int8)
                self.assertTrue(np.array_equal(sess_mt.run(None, {"X": x1})[0], g1))

                # M=8 exact prefill tier
                x8 = rng.integers(-48, 49, size=(8, 16), dtype=np.int8)
                g8 = np.asarray(emu_m8.run(x8)[0], dtype=np.int8)
                self.assertTrue(np.array_equal(sess_mt.run(None, {"X": x8})[0], g8))

                # M=5 dynamic row strip-mining
                x5 = rng.integers(-48, 49, size=(5, 16), dtype=np.int8)
                g5 = np.concatenate(
                    [np.asarray(emu_m1.run(x5[r : r + 1])[0], dtype=np.int8) for r in range(5)],
                    axis=0,
                )
                self.assertTrue(np.array_equal(sess_mt.run(None, {"X": x5})[0], g5))
                del sess_mt

            # 4b. 2-shard TP2 model (OUT_MAP_SLICE_AXIS across 2 mock cores)
            w_s0 = rng.integers(-35, 36, size=(16, 16), dtype=np.int8)
            w_s1 = rng.integers(-35, 36, size=(16, 16), dtype=np.int8)
            pkg_s0 = bytes(
                compile_onnx_to_package(_build_qdq_gemm_onnx(16, 16, 16, w_q=w_s0), hw_config=hw_tp2).pkg_bytes
            )
            pkg_s1 = bytes(
                compile_onnx_to_package(_build_qdq_gemm_onnx(16, 16, 16, w_q=w_s1), hw_config=hw_tp2).pkg_bytes
            )
            x_tp2 = rng.integers(-50, 51, size=(16, 16), dtype=np.int8)
            g_s0 = np.asarray(GoldenTileEmulator(pkg_s0, hw_config=hw_tp2).run(x_tp2)[0], dtype=np.int8)
            g_s1 = np.asarray(GoldenTileEmulator(pkg_s1, hw_config=hw_tp2).run(x_tp2)[0], dtype=np.int8)
            g_tp2 = np.concatenate([g_s0, g_s1], axis=1)

            vi_tp2 = {
                "X": helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16]),
                "Y": helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 32]),
            }
            for mode in (1, 0):
                tdir = td / f"tp2_m{mode}"
                tdir.mkdir()
                nd_tp2 = ep_context.build_ep_context_node_from_subgraph(
                    inputs=["X"],
                    outputs=["Y"],
                    variants=[
                        ep_context.SubgraphVariantSpec(pkg_bytes=pkg_s0, shard_index=0, shard_count=2),
                        ep_context.SubgraphVariantSpec(pkg_bytes=pkg_s1, shard_index=1, shard_count=2),
                    ],
                    hw_config=hw_tp2,
                    vi_map=vi_tp2,
                    embed_mode=mode,
                    parallel_mode="tensor_shard",
                    num_shards=2,
                    out_map=[
                        ep_context.EpOutMapEntry(0, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, 1, 0, 16),
                        ep_context.EpOutMapEntry(0, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, 1, 16, 16),
                    ],
                    shard_in_offsets=[0, 1, 2],
                    shard_in_indices=[0, 0],
                    shard_out_offsets=[0, 1, 2],
                    sidecar_dir=tdir if mode == 0 else None,
                    node_name="tp2_epc",
                )
                m_tp2 = ep_context.build_ep_context_model(
                    ep_node=nd_tp2,
                    graph_inputs=[vi_tp2["X"]],
                    graph_outputs=[vi_tp2["Y"]],
                )
                p_tp2 = tdir / "model.onnx"
                onnx.save(m_tp2, str(p_tp2))
                sess_tp2 = self._make_ep_session(p_tp2, device_uri="mock://?cores=2")
                out_tp2 = sess_tp2.run(None, {"X": x_tp2})[0]
                self.assertTrue(
                    np.array_equal(out_tp2, g_tp2),
                    f"TP2 embed_mode={mode} 0-ULP mismatch vs GoldenTileEmulator",
                )
                del sess_tp2

            # 4c. STATE_INOUT multi-step (4-step ping-pong) execution
            m_state_src = _build_stateful_int8_onnx(rows=8, cols=16)
            pkg_state = bytes(
                compile_onnx_to_package(
                    m_state_src,
                    hw_config=hw_full,
                    state_inout=("state_in", "state_out"),
                    strict_hw=True,
                ).pkg_bytes
            )
            emu_state = GoldenTileEmulator(pkg_state, hw_config=hw_full)
            vi_state = {
                "x0": helper.make_tensor_value_info("x0", TensorProto.INT8, [8, 16]),
                "x1": helper.make_tensor_value_info("x1", TensorProto.INT8, [8, 16]),
                "state_in": helper.make_tensor_value_info("state_in", TensorProto.INT8, [8, 16]),
                "y": helper.make_tensor_value_info("y", TensorProto.INT8, [8, 16]),
                "state_out": helper.make_tensor_value_info("state_out", TensorProto.INT8, [8, 16]),
            }
            nd_state = ep_context.build_ep_context_node_from_subgraph(
                inputs=["x0", "x1", "state_in"],
                outputs=["y", "state_out"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_state)],
                hw_config=hw_full,
                vi_map=vi_state,
                embed_mode=1,
                node_name="state_epc",
            )
            m_state_epc = ep_context.build_ep_context_model(
                ep_node=nd_state,
                graph_inputs=[vi_state["x0"], vi_state["x1"], vi_state["state_in"]],
                graph_outputs=[vi_state["y"], vi_state["state_out"]],
            )
            p_state = td / "state_epc.onnx"
            onnx.save(m_state_epc, str(p_state))
            sess_state = self._make_ep_session(p_state, device_uri="mock://?features=15")

            s_ep = rng.integers(-3, 4, size=(8, 16), dtype=np.int8)
            s_emu = s_ep.copy()
            for step in range(4):
                x0_s = rng.integers(-3, 4, size=(8, 16), dtype=np.int8)
                x1_s = rng.integers(-3, 4, size=(8, 16), dtype=np.int8)
                emu_res = emu_state.run_multi([x0_s, x1_s, s_emu])
                y_emu = np.asarray(emu_res["y"], dtype=np.int8).reshape(8, 16)
                s_emu = np.asarray(emu_res["state_out"], dtype=np.int8).reshape(8, 16)
                y_ep, s_ep = sess_state.run(None, {"x0": x0_s, "x1": x1_s, "state_in": s_ep})
                self.assertTrue(np.array_equal(y_ep, y_emu), f"STATE_INOUT step {step} y mismatch")
                self.assertTrue(np.array_equal(s_ep, s_emu), f"STATE_INOUT step {step} state_out mismatch")
            del sess_state

            # 4d. G-04 Wrapper Fusion + Multi-M Tiers (embed_mode=0 & embed_mode=1) vs CustomOp
            llm_src_dir = td / "llm_src"
            llm_src_dir.mkdir()
            llm_src_onnx = _build_tiny_llm_nbits_onnx(llm_src_dir / "model_q4.onnx")

            out_custom = td / "llm_custom"
            rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                onnx_path=llm_src_onnx,
                hw_cfg=hw_full,
                out_dir=out_custom,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="custom_op",
            )
            out_ep_emb = td / "llm_ep_emb"
            rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                onnx_path=llm_src_onnx,
                hw_cfg=hw_full,
                out_dir=out_ep_emb,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="epcontext",
                ep_embed_mode=1,
            )
            out_ep_ext = td / "llm_ep_ext"
            rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                onnx_path=llm_src_onnx,
                hw_cfg=hw_full,
                out_dir=out_ep_ext,
                prefill_m_tiers="4,8",
                enable_wrapper_fusion=True,
                workers=1,
                parallel_profile="serial",
                output_format="epcontext",
                ep_embed_mode=0,
            )

            old_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
            os.environ["LITENPU_ORT_PKG_DIR"] = str(out_custom / "pkgs")
            try:
                sess_llm_custom = _make_custom_op_session(
                    out_custom / "model.onnx", self.custom_so, device_uri="mock://?features=15"
                )
            finally:
                if old_pkg_dir is None:
                    os.environ.pop("LITENPU_ORT_PKG_DIR", None)
                else:
                    os.environ["LITENPU_ORT_PKG_DIR"] = old_pkg_dir

            sess_llm_emb = self._make_ep_session(out_ep_emb / "model.onnx", device_uri="mock://?features=15")
            sess_llm_ext = self._make_ep_session(out_ep_ext / "model.onnx", device_uri="mock://?features=15")

            for seq_len in (1, 4, 8, 5):
                ids = rng.integers(0, 128, size=(1, seq_len), dtype=np.int64)
                pkv = np.zeros((1, 1, 1, 64), dtype=np.float32)
                feeds = {"input_ids": ids, "past_key_values.0.key": pkv}
                ref_logits = sess_llm_custom.run(None, feeds)[0]
                emb_logits = sess_llm_emb.run(None, feeds)[0]
                ext_logits = sess_llm_ext.run(None, feeds)[0]
                self.assertTrue(
                    np.array_equal(emb_logits, ref_logits),
                    f"G-04 wrapper fusion embed_mode=1 seq_len={seq_len} mismatch vs CustomOp",
                )
                self.assertTrue(
                    np.array_equal(ext_logits, ref_logits),
                    f"G-04 wrapper fusion embed_mode=0 seq_len={seq_len} mismatch vs CustomOp",
                )

            del sess_llm_custom, sess_llm_emb, sess_llm_ext

    # 5. 16-Step Device IoBinding Zero H2C / Zero C2H + DataTransfer Round-Trip --------------------

    def test_05_device_iobinding_16step_zero_h2c_c2h(self) -> None:
        assert self.cc is not None
        hw_cfg = _hw_cfg_cnn()
        rng = np.random.default_rng(505)
        model = _build_qdq_gemm_onnx(16, 16, 16, seed=5051)
        pkg_bytes = bytes(compile_onnx_to_package(model, hw_config=hw_cfg).pkg_bytes)
        q_in = rng.integers(-48, 49, size=(16, 16), dtype=np.int8)

        # Compute exact 16-step iterated GoldenTileEmulator reference (step t out -> step t+1 in).
        emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
        cur = q_in.copy()
        for _ in range(16):
            cur = np.asarray(emu.run(cur)[0], dtype=np.int8)
        golden_after_16 = cur

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)
            ep_nd = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=hw_cfg,
                embed_mode=1,
                node_name="iob16_epc",
            )
            ep_model = ep_context.build_ep_context_model(
                ep_node=ep_nd,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 16])],
            )
            model_path = td / "iob16.onnx"
            in_path = td / "in.npy"
            golden_path = td / "golden16.npy"
            onnx.save(ep_model, str(model_path))
            np.save(str(in_path), q_in)
            np.save(str(golden_path), golden_after_16)

            # Build test-only LD_PRELOAD interposer matching liblitenpu.so symbol versions.
            interposer_c = td / "io_interposer.c"
            interposer_map = td / "io_interposer.map"
            interposer_so = td / "libio_interposer.so"
            interposer_c.write_text(_IO_INTERPOSER_C, encoding="utf-8")
            interposer_map.write_text(_IO_INTERPOSER_MAP, encoding="utf-8")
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
                    f"-L{_WORK_DIR}",
                    f"-Wl,-rpath,{_WORK_DIR}",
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
            self.assertEqual(c_proc.returncode, 0, f"Interposer compile failed:\n{c_proc.stderr}")

            child_script = td / "run_iob16.py"
            child_script.write_text(
                "\n".join([
                    "import ctypes, json, sys",
                    "import numpy as np",
                    "import onnxruntime as ort",
                    "",
                    "ep_so, model_p, in_p, golden_p = sys.argv[1:5]",
                    "libc = ctypes.CDLL(None)",
                    "reset_fn = libc.litenpu_test_io_counters_reset",
                    "get_fn = libc.litenpu_test_io_counters_get",
                    "get_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 5",
                    "def snap():",
                    "    vals = [ctypes.c_uint64(0) for _ in range(5)]",
                    "    get_fn(*[ctypes.byref(v) for v in vals])",
                    "    return [int(v.value) for v in vals]",
                    "",
                    "ort.register_execution_provider_library('LiteNPUExecutionProvider', ep_so)",
                    "ep_dev = [d for d in ort.get_ep_devices() if d.ep_name == 'LiteNPUExecutionProvider'][0]",
                    "mi = ep_dev.memory_info(ort.OrtDeviceMemoryType.DEFAULT)",
                    "so = ort.SessionOptions()",
                    "so.add_provider_for_devices([ep_dev], {'device_uri': 'mock://'})",
                    "sess = ort.InferenceSession(model_p, sess_options=so)",
                    "",
                    "q_in = np.load(in_p)",
                    "golden16 = np.load(golden_p)",
                    "nbytes = int(q_in.nbytes)",
                    "",
                    "# 1. Verify H2D / D2D / D2H copy_tensors round-trip and live interposer visibility",
                    "reset_fn()",
                    "ov_cpu_src = ort.OrtValue.ortvalue_from_numpy(q_in)",
                    "ov_a = ort.OrtValue.ortvalue_from_shape_and_type([16, 16], np.int8, memory_info=mi)",
                    "ov_b = ort.OrtValue.ortvalue_from_shape_and_type([16, 16], np.int8, memory_info=mi)",
                    "ov_cpu_chk = ort.OrtValue.ortvalue_from_shape_and_type([16, 16], np.int8)",
                    "ort.copy_tensors([ov_cpu_src], [ov_a])",
                    "c_after_h2d = snap()",
                    "ort.copy_tensors([ov_a], [ov_b])",
                    "ort.copy_tensors([ov_b], [ov_cpu_chk])",
                    "c_after_rt = snap()",
                    "assert np.array_equal(ov_cpu_chk.numpy(), q_in), 'H2D/D2D/D2H roundtrip mismatch'",
                    "",
                    "# 2. 16-step steady-state ping-pong Device IoBinding loop (ov_a <-> ov_b)",
                    "reset_fn()",
                    "ort.copy_tensors([ov_cpu_src], [ov_a])",
                    "c_pre = snap()",
                    "iob_ab = sess.io_binding()",
                    "iob_ab.bind_ortvalue_input('X', ov_a)",
                    "iob_ab.bind_ortvalue_output('Y', ov_b)",
                    "iob_ba = sess.io_binding()",
                    "iob_ba.bind_ortvalue_input('X', ov_b)",
                    "iob_ba.bind_ortvalue_output('Y', ov_a)",
                    "for step in range(16):",
                    "    sess.run_with_iobinding(iob_ab if (step % 2) == 0 else iob_ba)",
                    "c_post = snap()",
                    "final_out = ov_a.numpy()",
                    "c_end = snap()",
                    "assert np.array_equal(final_out, golden16), '16-step Device IoBinding 0-ULP mismatch'",
                    "res = {",
                    "    'nbytes': nbytes,",
                    "    'rt_h2d_bytes': c_after_h2d[1],",
                    "    'rt_total_h2c': c_after_rt[1],",
                    "    'rt_total_c2h': c_after_rt[3],",
                    "    'setup_h2c_bytes': c_pre[1],",
                    "    'setup_c2h_bytes': c_pre[3],",
                    "    'loop16_h2c_calls_delta': c_post[0] - c_pre[0],",
                    "    'loop16_h2c_bytes_delta': c_post[1] - c_pre[1],",
                    "    'loop16_c2h_calls_delta': c_post[2] - c_pre[2],",
                    "    'loop16_c2h_bytes_delta': c_post[3] - c_pre[3],",
                    "    'loop16_sync_calls_delta': c_post[4] - c_pre[4],",
                    "    'readback_c2h_bytes_delta': c_end[3] - c_post[3],",
                    "}",
                    "print('IOB16_JSON:' + json.dumps(res))",
                    "del ov_cpu_src, ov_a, ov_b, ov_cpu_chk, iob_ab, iob_ba, sess",
                    "ort.unregister_execution_provider_library('LiteNPUExecutionProvider')",
                ]),
                encoding="utf-8",
            )

            child_env = os.environ.copy()
            prev_preload = child_env.get("LD_PRELOAD", "")
            child_env["LD_PRELOAD"] = (
                f"{interposer_so}:{prev_preload}" if prev_preload else str(interposer_so)
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(child_script),
                    str(self.ep_so.resolve()),
                    str(model_path),
                    str(in_path),
                    str(golden_path),
                ],
                cwd=str(_REPO_ROOT),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"16-step Device IoBinding subprocess failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            marker = "IOB16_JSON:"
            json_lines = [ln[len(marker) :] for ln in proc.stdout.splitlines() if ln.startswith(marker)]
            self.assertEqual(len(json_lines), 1, f"Missing IOB16_JSON in stdout:\n{proc.stdout}")
            metrics = json.loads(json_lines[0])

            # Confirm interposer actually observed setup H2D and final D2H traffic.
            self.assertEqual(metrics["rt_h2d_bytes"], metrics["nbytes"])
            self.assertGreaterEqual(metrics["rt_total_h2c"], 2 * metrics["nbytes"])
            self.assertGreaterEqual(metrics["rt_total_c2h"], 2 * metrics["nbytes"])
            self.assertEqual(metrics["setup_h2c_bytes"], metrics["nbytes"])
            self.assertEqual(metrics["setup_c2h_bytes"], 0)
            self.assertEqual(metrics["readback_c2h_bytes_delta"], metrics["nbytes"])

            # Core Stage 3B zero-copy invariant: ZERO H2C and ZERO C2H across all 16 steady-state steps!
            self.assertEqual(metrics["loop16_h2c_calls_delta"], 0)
            self.assertEqual(metrics["loop16_h2c_bytes_delta"], 0)
            self.assertEqual(metrics["loop16_c2h_calls_delta"], 0)
            self.assertEqual(metrics["loop16_c2h_bytes_delta"], 0)
            self.assertEqual(metrics["loop16_sync_calls_delta"], 0)

    # 6. Negative OrtStatus Matrix (Zero Silent CPU Fallback) --------------------------------------

    def test_06_negative_ort_status_matrix_no_silent_fallback(self) -> None:
        hw_cfg = _hw_cfg_cnn()
        base_model = _build_qdq_gemm_onnx(16, 16, 16, seed=606)
        pkg_bytes = bytes(compile_onnx_to_package(base_model, hw_config=hw_cfg).pkg_bytes)

        def _make_raw_ep_model(attrs: list[onnx.AttributeProto]) -> onnx.ModelProto:
            nd = helper.make_node(
                epc.EPC_ONNX_OP_TYPE,
                inputs=["X"],
                outputs=["Y"],
                name="neg_epc",
                domain=epc.EPC_ONNX_DOMAIN,
            )
            nd.attribute.extend(attrs)
            g = helper.make_graph(
                [nd],
                "neg_epc_graph",
                [helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16])],
                [helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 16])],
            )
            m = helper.make_model(
                g,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(epc.EPC_ONNX_DOMAIN, 1)],
            )
            m.ir_version = 8
            return m

        valid_nd = ep_context.build_ep_context_node_from_subgraph(
            inputs=["X"],
            outputs=["Y"],
            variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
            hw_config=hw_cfg,
            embed_mode=1,
            node_name="valid_epc",
        )
        valid_payload = bytes(
            next(a.s for a in valid_nd.attribute if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT)
        )

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)

            # 6a. main_context=0 -> rejected cleanly (GetCapability returns OrtStatus* AND ORT refuses session; NO silent CPU fallback!)
            m_mc0 = _make_raw_ep_model([
                helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 0),
                helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 1),
                helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, valid_payload),
            ])
            with self.assertRaises(Exception) as cm_mc0:
                self._make_ep_session(m_mc0.SerializeToString())
            msg_mc0 = str(cm_mc0.exception)
            self.assertTrue(
                ("main_context=1" in msg_mc0) or ("EPContext" in msg_mc0),
                f"Unexpected main_context=0 error message: {msg_mc0}",
            )

            # 6b. Non-1 main_context=2 -> rejected cleanly (NO silent CPU fallback!
            # Note: per ORT EPContext schema, omitted main_context defaults to 1.)
            m_mc2 = _make_raw_ep_model([
                helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 2),
                helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 1),
                helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, valid_payload),
            ])
            with self.assertRaises(Exception) as cm_mc2:
                self._make_ep_session(m_mc2.SerializeToString())
            msg_mc2 = str(cm_mc2.exception)
            self.assertTrue(
                ("main_context=1" in msg_mc2) or ("EPContext" in msg_mc2),
                f"Unexpected main_context=2 error message: {msg_mc2}",
            )

            # 6c. Corrupt magic, bad CRC, truncated payload -> all rejected cleanly
            bad_magic = bytearray(valid_payload)
            bad_magic[0] ^= 0xFF
            bad_crc = bytearray(valid_payload)
            bad_crc[-1] ^= 0x5A
            truncated = valid_payload[:32]
            for label, payload in (("magic", bytes(bad_magic)), ("crc", bytes(bad_crc)), ("trunc", truncated)):
                m_bad = _make_raw_ep_model([
                    helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                    helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 1),
                    helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 1),
                    helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, payload),
                ])
                with self.assertRaises(Exception, msg=f"Corrupt payload ({label}) must fail"):
                    self._make_ep_session(m_bad.SerializeToString())

            # 6d. embed_mode=0 invalid paths: absolute path, .. traversal, symlink escape, missing file, no base_dir
            abs_bad = os.sep + "etc" + os.sep + "passwd"
            trav_bad = ".." + os.sep + "escape.epctx.bin"
            for label, rel in (("abs", abs_bad), ("trav", trav_bad), ("missing", "epctx/missing.epctx.bin")):
                m_path = _make_raw_ep_model([
                    helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                    helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 1),
                    helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 0),
                    helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, rel),
                ])
                p_path = td / f"bad_path_{label}.onnx"
                onnx.save(m_path, str(p_path))
                with self.assertRaises(Exception, msg=f"Bad sidecar path ({label}) must fail"):
                    self._make_ep_session(p_path)

            # Symlink escape outside base_dir
            outside = td / "outside.epctx.bin"
            outside.write_bytes(valid_payload)
            sym_dir = td / "sym_base"
            sym_dir.mkdir()
            (sym_dir / "link.epctx.bin").symlink_to(outside)
            m_sym = _make_raw_ep_model([
                helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 1),
                helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 0),
                helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, "link.epctx.bin"),
            ])
            p_sym = sym_dir / "model.onnx"
            onnx.save(m_sym, str(p_sym))
            with self.assertRaises(Exception, msg="Symlink escaping base_dir must fail"):
                self._make_ep_session(p_sym)

            # Memory-loaded embed_mode=0 without base_dir
            m_nobase = _make_raw_ep_model([
                helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 1),
                helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 0),
                helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, "epctx/part.epctx.bin"),
            ])
            with self.assertRaises(Exception) as cm_nb:
                self._make_ep_session(m_nobase.SerializeToString())
            self.assertIn("base_dir", str(cm_nb.exception))

            # 6e. Forbidden ep_cache_context_content attribute
            m_forbid = _make_raw_ep_model([
                helper.make_attribute(epc.EPC_ATTR_SOURCE, _EP_NAME),
                helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, 1),
                helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, 1),
                helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, valid_payload),
                helper.make_attribute(epc.EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT, b"forbidden"),
            ])
            with self.assertRaises(Exception):
                self._make_ep_session(m_forbid.SerializeToString())

            # 6f. Hardware fingerprint mismatch
            bad_hw = HardwareConfig(
                tile_m=32,
                tile_n=16,
                tile_k=16,
                simd_k=8,
                lanes_n=8,
                dma_bus_width=128,
                num_engines=1,
                onchip_arena_bytes=64 * 1024,
                features=HWFeature.CNN,
            )
            nd_bad_hw = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=bad_hw,
                embed_mode=1,
                node_name="bad_hw_epc",
            )
            m_bad_hw = ep_context.build_ep_context_model(
                ep_node=nd_bad_hw,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 16])],
            )
            with self.assertRaises(Exception):
                self._make_ep_session(m_bad_hw.SerializeToString())

            # 6g. Unconfigured default device_uri must try npu://0, NEVER silently default to mock://
            m_valid = ep_context.build_ep_context_model(
                ep_node=valid_nd,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 16])],
            )
            old_uri = os.environ.pop("LITENPU_DEVICE_URI", None)
            try:
                assert self.ep_dev is not None
                so_def = ort.SessionOptions()
                so_def.add_provider_for_devices([self.ep_dev], {})
                with self.assertRaises(Exception) as cm_def:
                    ort.InferenceSession(m_valid.SerializeToString(), sess_options=so_def)
                msg_def = str(cm_def.exception)
                self.assertTrue(
                    ("npu://0" in msg_def)
                    or ("ERR_HW_MISMATCH" in msg_def)
                    or ("hardware fingerprint mismatch" in msg_def),
                    f"Unexpected default-URI failure (expected npu://0 open or HW mismatch): {msg_def}",
                )
                self.assertNotIn("mock://", msg_def)
            finally:
                if old_uri is not None:
                    os.environ["LITENPU_DEVICE_URI"] = old_uri

            # 6h. Legacy com.litenpu::LiteNPUSubgraph is NOT claimed by Plugin EP GetCapability
            m_legacy = ep_partitioner.partition_onnx_for_litenpu(
                base_model, hw_config=hw_cfg, output_format="custom_op"
            )
            self.assertTrue(any(n.op_type == LITENPU_CUSTOM_OP_NAME for n in m_legacy.graph.node))
            with self.assertRaises(Exception) as cm_leg:
                # Without register_custom_ops_library, ORT cannot bind com.litenpu::LiteNPUSubgraph
                # because Plugin EP explicitly refuses to claim it.
                self._make_ep_session(m_legacy.SerializeToString())
            self.assertIn(LITENPU_CUSTOM_OP_NAME, str(cm_leg.exception))

    # 7. 4-Thread Concurrency + ASAN/UBSAN/LSAN Zero-Leak C Harness --------------------------------

    def test_07_concurrency_and_asan_ubsan_lsan_zero_leak(self) -> None:
        assert self.cc is not None
        assert self.ort_include_dir is not None
        hw_cfg = _hw_cfg_cnn()
        model = _build_qdq_gemm_onnx(16, 16, 16, seed=707)
        pkg_bytes = bytes(compile_onnx_to_package(model, hw_config=hw_cfg).pkg_bytes)
        emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)

            # 7a. 4-thread concurrent InferenceSession.run() stress test through real ORT 1.32.0
            ep_nd = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=hw_cfg,
                embed_mode=1,
                node_name="conc_epc",
            )
            ep_model = ep_context.build_ep_context_model(
                ep_node=ep_nd,
                graph_inputs=[helper.make_tensor_value_info("X", TensorProto.INT8, [16, 16])],
                graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.INT8, [16, 16])],
            )
            p_conc = td / "conc.onnx"
            onnx.save(ep_model, str(p_conc))
            sess = self._make_ep_session(p_conc)

            thread_cases: list[tuple[np.ndarray, np.ndarray]] = []
            for tid in range(4):
                rng_t = np.random.default_rng(7000 + tid)
                x_t = rng_t.integers(-64, 64, size=(16, 16), dtype=np.int8)
                g_t = np.asarray(emu.run(x_t)[0], dtype=np.int8)
                thread_cases.append((x_t, g_t))

            def _worker(tid: int) -> int:
                x_t, g_t = thread_cases[tid]
                for _ in range(16):
                    y_t = sess.run(None, {"X": x_t})[0]
                    if not np.array_equal(y_t, g_t):
                        raise AssertionError(f"Thread {tid} 0-ULP mismatch")
                return 16

            with ThreadPoolExecutor(max_workers=4) as pool:
                counts = list(pool.map(_worker, range(4)))
            self.assertEqual(counts, [16, 16, 16, 16])
            del sess

            # 7b. Real ASAN + UBSAN + LSAN (detect_leaks=1) C lifecycle harness
            emb_epc = bytes(next(a.s for a in ep_nd.attribute if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT))
            ext_dir = td / "asan_ext"
            ext_dir.mkdir()
            ep_nd_ext = ep_context.build_ep_context_node_from_subgraph(
                inputs=["X"],
                outputs=["Y"],
                variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
                hw_config=hw_cfg,
                embed_mode=0,
                sidecar_dir=ext_dir,
                node_name="asan_ext_epc",
            )
            ext_rel = next(a.s for a in ep_nd_ext.attribute if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT).decode("utf-8")

            pkg_p = td / "gemm.pkg.bin"
            emb_p = td / "emb.epc"
            in_p = td / "in.bin"
            gold_p = td / "gold.bin"
            pkg_p.write_bytes(pkg_bytes)
            emb_p.write_bytes(emb_epc)
            in_p.write_bytes(thread_cases[0][0].tobytes())
            gold_p.write_bytes(thread_cases[0][1].tobytes())

            harness_c = td / "asan_ep_lifecycle.c"
            harness_bin = td / "asan_ep_lifecycle"
            harness_c.write_text(_ASAN_EP_LIFECYCLE_C, encoding="utf-8")

            compile_cmd = [
                self.cc,
                "-std=gnu99",
                "-D_DEFAULT_SOURCE",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                "-DLITENPU_ORT_BUILD_PLUGIN_EP=1",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_ADAPTER_DIR}",
                f"-I{self.ort_include_dir}",
                str(harness_c),
                str(_EP_C),
                str(_EP_ALLOC_C),
                str(_EP_TRANSFER_C),
                str(_EPC_C),
                str(_CUSTOM_OP_C),
                f"-L{_WORK_DIR}",
                f"-Wl,-rpath,{_WORK_DIR}",
                "-llitenpu",
                "-pthread",
                "-lm",
                "-o",
                str(harness_bin),
            ]
            c_proc = subprocess.run(
                compile_cmd,
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(
                c_proc.returncode,
                0,
                f"ASAN/UBSAN harness compile failed:\nSTDOUT:\n{c_proc.stdout}\nSTDERR:\n{c_proc.stderr}",
            )

            asan_env = os.environ.copy()
            asan_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:strict_string_checks=1"
            asan_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run_proc = subprocess.run(
                [
                    str(harness_bin),
                    str(pkg_p),
                    str(emb_p),
                    ext_rel,
                    str(ext_dir),
                    str(in_p),
                    str(gold_p),
                ],
                cwd=str(_REPO_ROOT),
                env=asan_env,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"ASAN/UBSAN/LSAN harness failed (rc={run_proc.returncode}):\n"
                f"STDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn("ASAN_EP_LIFECYCLE_PASS", run_proc.stdout)
            self.assertNotIn("ERROR: LeakSanitizer", run_proc.stderr)
            self.assertNotIn("ERROR: AddressSanitizer", run_proc.stderr)
            self.assertNotIn("runtime error:", run_proc.stderr)

    # 8. Multi-Output EPContext Island with ORT Default enable_mem_pattern=True --------------------

    def test_08_multi_output_mem_pattern_enabled_repeated_iters(self) -> None:
        """Verify 3-output QKV & 2-output Gate/Up EPContext islands under ORT default enable_mem_pattern=True."""
        assert self.ep_dev is not None
        hw_full = _hw_cfg_full(num_engines=1)
        rng = np.random.default_rng(808)
        hidden = 64
        vocab = 128
        bs = 32
        n_blocks = hidden // bs

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)
            src_dir = td / "qkv_gateup_src"
            src_dir.mkdir()

            emb = rng.normal(0.0, 0.2, size=(vocab, hidden)).astype(np.float32)
            w_lm = rng.normal(0.0, 0.1, size=(hidden, vocab)).astype(np.float32)
            inits: list[onnx.TensorProto] = [
                numpy_helper.from_array(emb, "embed_w"),
                numpy_helper.from_array(w_lm, "lm_w"),
            ]

            def _add_nbits(prefix: str, seed_off: int) -> tuple[str, str, str]:
                w = np.random.default_rng(8080 + seed_off).normal(0.0, 0.15, size=(hidden, hidden)).astype(np.float32)
                b_q, s_q, z_q = quantize_w4_group_asym(w, block_size=bs)
                zp_ort = pack_ort_u4_zero_points(z_q, hidden, n_blocks)
                inits.extend([
                    numpy_helper.from_array(b_q, f"{prefix}_B"),
                    numpy_helper.from_array(s_q, f"{prefix}_S"),
                    numpy_helper.from_array(zp_ort, f"{prefix}_Z"),
                ])
                return f"{prefix}_B", f"{prefix}_S", f"{prefix}_Z"

            qb, qs, qz = _add_nbits("q_proj", 1)
            kb, ks, kz = _add_nbits("k_proj", 2)
            vb, vs, vz = _add_nbits("v_proj", 3)
            gb, gs, gz = _add_nbits("gate_proj", 4)
            ub, us, uz = _add_nbits("up_proj", 5)

            nodes = [
                helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0, name="embed"),
                # 3-output fused QKV island
                helper.make_node(
                    "MatMulNBits", ["h0", qb, qs, qz], ["q_out"],
                    name="q_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
                ),
                helper.make_node(
                    "MatMulNBits", ["h0", kb, ks, kz], ["k_out"],
                    name="k_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
                ),
                helper.make_node(
                    "MatMulNBits", ["h0", vb, vs, vz], ["v_out"],
                    name="v_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
                ),
                helper.make_node("Add", ["q_out", "k_out"], ["qk_sum"], name="add_qk"),
                helper.make_node("Add", ["qk_sum", "v_out"], ["h1"], name="add_qkv"),
                # 2-output fused Gate/Up island
                helper.make_node(
                    "MatMulNBits", ["h1", gb, gs, gz], ["gate_out"],
                    name="gate_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
                ),
                helper.make_node(
                    "MatMulNBits", ["h1", ub, us, uz], ["up_out"],
                    name="up_proj", domain="com.microsoft", K=hidden, N=hidden, bits=4, block_size=bs,
                ),
                helper.make_node("Add", ["gate_out", "up_out"], ["h2"], name="add_gu"),
                helper.make_node("MatMul", ["h2", "lm_w"], ["logits"], name="lm_head_host"),
            ]
            graph = helper.make_graph(
                nodes,
                "multi_out_mem_pattern_graph",
                [
                    helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
                    helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch_size", 1, "past_len", hidden]),
                ],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab])],
                initializer=inits,
            )
            src_onnx = src_dir / "model_q4.onnx"
            onnx.save(
                helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                    ir_version=8,
                ),
                str(src_onnx),
            )
            (src_dir / "config.json").write_text(
                json.dumps({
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
                }),
                encoding="utf-8",
            )

            out_custom = td / "b_custom"
            out_ep_emb1 = td / "b_ep1"
            out_ep_emb0 = td / "b_ep0"
            rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx, hw_cfg=hw_full, out_dir=out_custom,
                prefill_m_tiers="4", enable_wrapper_fusion=True, workers=1,
                parallel_profile="serial", output_format="custom_op",
            )
            rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx, hw_cfg=hw_full, out_dir=out_ep_emb1,
                prefill_m_tiers="4", enable_wrapper_fusion=True, workers=1,
                parallel_profile="serial", output_format="epcontext", ep_embed_mode=1,
            )
            rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                onnx_path=src_onnx, hw_cfg=hw_full, out_dir=out_ep_emb0,
                prefill_m_tiers="4", enable_wrapper_fusion=True, workers=1,
                parallel_profile="serial", output_format="epcontext", ep_embed_mode=0,
            )

            # Confirm a 3-output QKV EPContext node and a 2-output Gate/Up EPContext node exist.
            m_ep1 = onnx.load(str(out_ep_emb1 / "model.onnx"), load_external_data=False)
            ep_out_counts = sorted(
                len(n.output) for n in m_ep1.graph.node if ep_context.is_litenpu_ep_context_node(n)
            )
            self.assertEqual(ep_out_counts, [2, 3], f"Expected 2-out Gate/Up & 3-out QKV islands, got {ep_out_counts}")

            old_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
            os.environ["LITENPU_ORT_PKG_DIR"] = str(out_custom / "pkgs")
            try:
                sess_ref = _make_custom_op_session(
                    out_custom / "model.onnx", self.custom_so, device_uri="mock://?features=15"
                )
            finally:
                if old_pkg_dir is None:
                    os.environ.pop("LITENPU_ORT_PKG_DIR", None)
                else:
                    os.environ["LITENPU_ORT_PKG_DIR"] = old_pkg_dir

            # Explicitly use ORT default SessionOptions with enable_mem_pattern == True!
            so1 = ort.SessionOptions()
            self.assertTrue(so1.enable_mem_pattern, "ORT default enable_mem_pattern must be True")
            so1.add_provider_for_devices([self.ep_dev], {"device_uri": "mock://?features=15"})
            sess_ep1 = ort.InferenceSession(str(out_ep_emb1 / "model.onnx"), sess_options=so1)

            so0 = ort.SessionOptions()
            self.assertTrue(so0.enable_mem_pattern, "ORT default enable_mem_pattern must be True")
            so0.add_provider_for_devices([self.ep_dev], {"device_uri": "mock://?features=15"})
            sess_ep0 = ort.InferenceSession(str(out_ep_emb0 / "model.onnx"), sess_options=so0)

            # Run 12 repeated iterations of M=1 and 10 repeated iterations of M=4 so ORT's
            # MemoryPatternPlanner activates (iter >= 2) and sub-allocates base + offset slabs.
            for seq_len, n_iters in ((1, 12), (4, 10)):
                for it in range(n_iters):
                    ids = rng.integers(0, vocab, size=(1, seq_len), dtype=np.int64)
                    pkv = np.zeros((1, 1, 1, hidden), dtype=np.float32)
                    feeds = {"input_ids": ids, "past_key_values.0.key": pkv}
                    ref_y = sess_ref.run(None, feeds)[0]
                    ep1_y = sess_ep1.run(None, feeds)[0]
                    ep0_y = sess_ep0.run(None, feeds)[0]
                    self.assertTrue(
                        np.array_equal(ep1_y.view(np.uint32), ref_y.view(np.uint32)),
                        f"enable_mem_pattern=True embed=1 mismatch at seq={seq_len} iter={it}",
                    )
                    self.assertTrue(
                        np.array_equal(ep0_y.view(np.uint32), ref_y.view(np.uint32)),
                        f"enable_mem_pattern=True embed=0 mismatch at seq={seq_len} iter={it}",
                    )

            del sess_ref, sess_ep1, sess_ep0

    # 9. 3D Sharded EPContext Axis Mapping + Multi-M Tiers + G-04 Wrapper Fusion -------------------

    def test_09_sharded_3d_epcontext_dynamic_m_and_wrapper_fusion(self) -> None:
        """Verify 3D [1, S, K] -> [1, S, N0], [1, S, N1] 2-shard TP2 EPContext axis remapping.

        Covers:
          1. End-to-end 2-core LLM rewrite (`parallel_profile='llm_decoder'`, `strip_batch_enable=1`,
             Multi-M tiers M=1/8/16, G-04 wrapper fusion) in BOTH `embed_mode=0` and `embed_mode=1`
             where `ep_context.py` resolves `axis=-1 -> axis=2` in `TLV_VARIANT_TABLE` while shard
             `.pkg.bin` tensors are 2D `[M, sub_N]`. Runs through real ORT 1.32.0 with default
             `enable_mem_pattern=True` for S=1, 8, 16 (plus dynamic tail S=5) and proves 0-ULP
             bitwise equality against CustomOp.
          2. Direct 2-output 3D `[1, S, 16] -> [1, S, 32], [1, S, 32]` 2-shard TP2 where BOTH
             outputs use `SLICE_AXIS` (`axis=-1 -> axis=2`), verifying 0-ULP for S=1, 8, 16 AND
             strict non-NULL `OrtStatus*` rejection of invalid out-of-range axes (`axis=3`,
             `axis=-4`) and collapsed batch/seq-dim slices (`axis=0`, `axis=1`) with prefill.
        """
        assert self.ep_dev is not None
        hw_tp2_full = _hw_cfg_full(num_engines=2)
        hw_tp2_cnn = _hw_cfg_cnn(num_engines=2)
        rng = np.random.default_rng(9099)

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)

            # 9a. Realistic 3D [1, S, K] -> [1, S, N0], [1, S, N1] 2-shard TP2 LLM with
            #     strip_batch_enable=1, Multi-M tiers (M=1, 8, 16), and G-04 wrapper fusion.
            src_dir = td / "sharded_3d_llm_src"
            src_dir.mkdir()
            k_dim = 256
            n0_dim = 384
            n1_dim = 128
            vocab = 128
            bs = 32
            n_blocks = k_dim // bs

            emb = rng.normal(0.0, 0.2, size=(vocab, k_dim)).astype(np.float32)
            w_p0 = rng.normal(0.0, 0.12, size=(n0_dim, k_dim)).astype(np.float32)
            w_p1 = rng.normal(0.0, 0.12, size=(n1_dim, k_dim)).astype(np.float32)
            w_lm = rng.normal(0.0, 0.08, size=(n0_dim + n1_dim, vocab)).astype(np.float32)

            b0, s0, z0 = quantize_w4_group_asym(w_p0, block_size=bs)
            b1, s1, z1 = quantize_w4_group_asym(w_p1, block_size=bs)
            zp0_ort = pack_ort_u4_zero_points(z0, n0_dim, n_blocks)
            zp1_ort = pack_ort_u4_zero_points(z1, n1_dim, n_blocks)

            inits = [
                numpy_helper.from_array(emb, "embed_w"),
                numpy_helper.from_array(b0, "p0_B"),
                numpy_helper.from_array(s0, "p0_S"),
                numpy_helper.from_array(zp0_ort, "p0_Z"),
                numpy_helper.from_array(b1, "p1_B"),
                numpy_helper.from_array(s1, "p1_S"),
                numpy_helper.from_array(zp1_ort, "p1_Z"),
                numpy_helper.from_array(w_lm, "lm_w"),
            ]
            nodes = [
                helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0, name="embed"),
                helper.make_node(
                    "MatMulNBits",
                    ["h0", "p0_B", "p0_S", "p0_Z"],
                    ["y0"],
                    name="proj0",
                    domain="com.microsoft",
                    K=k_dim,
                    N=n0_dim,
                    bits=4,
                    block_size=bs,
                ),
                helper.make_node(
                    "MatMulNBits",
                    ["h0", "p1_B", "p1_S", "p1_Z"],
                    ["y1"],
                    name="proj1",
                    domain="com.microsoft",
                    K=k_dim,
                    N=n1_dim,
                    bits=4,
                    block_size=bs,
                ),
                helper.make_node("Concat", ["y0", "y1"], ["h_cat"], axis=-1, name="concat_proj"),
                helper.make_node("MatMul", ["h_cat", "lm_w"], ["logits"], name="lm_head_host"),
            ]
            graph = helper.make_graph(
                nodes,
                "sharded_3d_tp2_llm",
                [
                    helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
                    helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch_size", 1, "past_len", k_dim]),
                ],
                [
                    helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab]),
                ],
                initializer=inits,
            )
            src_onnx = src_dir / "model_q4.onnx"
            onnx.save(
                helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                    ir_version=8,
                ),
                str(src_onnx),
            )
            (src_dir / "config.json").write_text(
                json.dumps({
                    "model_type": "llama",
                    "hidden_size": k_dim,
                    "intermediate_size": n0_dim,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "head_dim": k_dim // 4,
                    "vocab_size": vocab,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "max_position_embeddings": 128,
                    "tie_word_embeddings": False,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                }),
                encoding="utf-8",
            )

            out_custom = td / "sh3d_custom"
            out_ep1 = td / "sh3d_ep1"
            out_ep0 = td / "sh3d_ep0"
            for out_d, fmt, emode in (
                (out_custom, "custom_op", 1),
                (out_ep1, "epcontext", 1),
                (out_ep0, "epcontext", 0),
            ):
                rewrite_onnx_llm_litenpu.rewrite_onnx_llm_bundle(
                    onnx_path=src_onnx,
                    hw_cfg=hw_tp2_full,
                    out_dir=out_d,
                    prefill_m_tiers="8,16",
                    enable_wrapper_fusion=True,
                    slice_lm_head_last_token=False,
                    workers=1,
                    parallel_profile="llm_decoder",
                    num_cores=2,
                    output_format=fmt,
                    ep_embed_mode=emode,
                )

            # Inspect emitted EPContext envelope to confirm exact 3D axis=2 + 2D shard pkg contract.
            m_ep1 = onnx.load(str(out_ep1 / "model.onnx"), load_external_data=False)
            ep_nodes = [n for n in m_ep1.graph.node if ep_context.is_litenpu_ep_context_node(n)]
            self.assertEqual(len(ep_nodes), 1, f"Expected 1 fused sharded EPContext island, got {len(ep_nodes)}")
            raw_epc1 = bytes(
                next(a.s for a in ep_nodes[0].attribute if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT)
            )
            parsed1 = ep_context.parse_and_validate_ep_context_payload(raw_epc1)
            self.assertEqual(parsed1.variant_table.num_shards, 2)
            self.assertEqual(parsed1.variant_table.strip_batch_enable, 1)
            self.assertIsNotNone(parsed1.wrapper_fusion, "Expected G-04 wrapper fusion TLV")
            out_descs = [io for io in parsed1.ios if io.direction == epc.EPC_IO_DIR_OUTPUT]
            self.assertEqual(len(out_descs), 2)
            for od in out_descs:
                self.assertEqual(od.rank, 3, f"Expected 3D ONNX output rank in TLV_IO_DESC, got {od}")
            slice_oms = [
                om for om in parsed1.variant_table.out_map
                if om.mode == epc.EPC_OUT_MAP_MODE_SLICE_AXIS
            ]
            self.assertGreaterEqual(len(slice_oms), 2, "Expected >=2 SLICE_AXIS entries across shards")
            for om in slice_oms:
                self.assertEqual(om.axis, 2, f"Expected canonicalized 3D axis=2 in TLV_VARIANT_TABLE, got {om.axis}")
            tier_m_vals = sorted({
                v.m_val for v in parsed1.variant_table.variants
                if v.role == epc.EPC_VARIANT_ROLE_PREFILL_TIER
            })
            self.assertEqual(tier_m_vals, [8, 16])
            for v in parsed1.variant_table.variants:
                pkg_b = ep_context.extract_variant_pkg_bytes(parsed1, v.variant_index)
                out_recs = [r for r in ep_context._v6_io_records(pkg_b) if int(r.direction) == 1]
                self.assertGreaterEqual(len(out_recs), 1)
                for r in out_recs:
                    self.assertEqual(int(r.ndim), 2, f"Shard .pkg.bin output must be 2D [M, sub_N], got ndim={r.ndim}")

            mock_uri_tp2 = "mock://?cores=2&features=15"
            old_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
            os.environ["LITENPU_ORT_PKG_DIR"] = str(out_custom / "pkgs")
            try:
                sess_ref = _make_custom_op_session(
                    out_custom / "model.onnx", self.custom_so, device_uri=mock_uri_tp2
                )
            finally:
                if old_pkg_dir is None:
                    os.environ.pop("LITENPU_ORT_PKG_DIR", None)
                else:
                    os.environ["LITENPU_ORT_PKG_DIR"] = old_pkg_dir

            # Default SessionOptions with enable_mem_pattern=True for both embed_mode=1 and embed_mode=0.
            so1 = ort.SessionOptions()
            self.assertTrue(so1.enable_mem_pattern, "ORT default enable_mem_pattern must be True")
            so1.add_provider_for_devices([self.ep_dev], {"device_uri": mock_uri_tp2})
            sess_ep1 = ort.InferenceSession(str(out_ep1 / "model.onnx"), sess_options=so1)

            so0 = ort.SessionOptions()
            self.assertTrue(so0.enable_mem_pattern, "ORT default enable_mem_pattern must be True")
            so0.add_provider_for_devices([self.ep_dev], {"device_uri": mock_uri_tp2})
            sess_ep0 = ort.InferenceSession(str(out_ep0 / "model.onnx"), sess_options=so0)

            for seq_len, n_iters in ((1, 4), (8, 4), (16, 4), (5, 2)):
                for it in range(n_iters):
                    ids = rng.integers(0, vocab, size=(1, seq_len), dtype=np.int64)
                    pkv = np.zeros((1, 1, 1, k_dim), dtype=np.float32)
                    feeds = {"input_ids": ids, "past_key_values.0.key": pkv}
                    ref_y = sess_ref.run(None, feeds)[0]
                    ep1_y = sess_ep1.run(None, feeds)[0]
                    ep0_y = sess_ep0.run(None, feeds)[0]
                    self.assertEqual(ep1_y.shape, (1, seq_len, vocab))
                    self.assertEqual(ep0_y.shape, (1, seq_len, vocab))
                    self.assertTrue(
                        np.array_equal(ep1_y.view(np.uint32), ref_y.view(np.uint32)),
                        f"3D sharded TP2 embed_mode=1 0-ULP mismatch at S={seq_len} iter={it}",
                    )
                    self.assertTrue(
                        np.array_equal(ep0_y.view(np.uint32), ref_y.view(np.uint32)),
                        f"3D sharded TP2 embed_mode=0 0-ULP mismatch at S={seq_len} iter={it}",
                    )

            del sess_ref, sess_ep1, sess_ep0

            # 9b. Direct 2-output both-SLICE_AXIS 3D TP2 + strict negative axis validation matrix.
            def _build_two_out_qdq_gemm(m_rows: int, w_a: np.ndarray, w_b: np.ndarray) -> onnx.ModelProto:
                inits_2 = [
                    helper.make_tensor("x_sc", TensorProto.FLOAT, [], np.array(0.0625, np.float32).tobytes(), raw=True),
                    helper.make_tensor("z0", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
                    helper.make_tensor("wa_q", TensorProto.INT8, [16, 16], np.ascontiguousarray(w_a, np.int8).tobytes(), raw=True),
                    helper.make_tensor("wb_q", TensorProto.INT8, [16, 16], np.ascontiguousarray(w_b, np.int8).tobytes(), raw=True),
                    helper.make_tensor("w_sc", TensorProto.FLOAT, [], np.array(0.03125, np.float32).tobytes(), raw=True),
                    helper.make_tensor("y_sc", TensorProto.FLOAT, [], np.array(0.125, np.float32).tobytes(), raw=True),
                ]
                nds_2 = [
                    helper.make_node("DequantizeLinear", ["X", "x_sc", "z0"], ["X_dq"]),
                    helper.make_node("DequantizeLinear", ["wa_q", "w_sc", "z0"], ["WA_dq"]),
                    helper.make_node("DequantizeLinear", ["wb_q", "w_sc", "z0"], ["WB_dq"]),
                    helper.make_node("MatMul", ["X_dq", "WA_dq"], ["YA_fp"]),
                    helper.make_node("MatMul", ["X_dq", "WB_dq"], ["YB_fp"]),
                    helper.make_node("QuantizeLinear", ["YA_fp", "y_sc", "z0"], ["Y0"]),
                    helper.make_node("QuantizeLinear", ["YB_fp", "y_sc", "z0"], ["Y1"]),
                ]
                g2 = helper.make_graph(
                    nds_2,
                    f"two_out_qdq_{m_rows}",
                    [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, 16])],
                    [
                        helper.make_tensor_value_info("Y0", TensorProto.INT8, [m_rows, 16]),
                        helper.make_tensor_value_info("Y1", TensorProto.INT8, [m_rows, 16]),
                    ],
                    initializer=inits_2,
                )
                m2 = helper.make_model(g2, opset_imports=[helper.make_opsetid("", 13)])
                onnx.checker.check_model(m2)
                return m2

            w_s0_a = rng.integers(-30, 31, size=(16, 16), dtype=np.int8)
            w_s0_b = rng.integers(-30, 31, size=(16, 16), dtype=np.int8)
            w_s1_a = rng.integers(-30, 31, size=(16, 16), dtype=np.int8)
            w_s1_b = rng.integers(-30, 31, size=(16, 16), dtype=np.int8)

            pkgs_s0: dict[int, bytes] = {}
            pkgs_s1: dict[int, bytes] = {}
            for m_val in (1, 8, 16):
                pkgs_s0[m_val] = bytes(
                    compile_onnx_to_package(
                        _build_two_out_qdq_gemm(m_val, w_s0_a, w_s0_b), hw_config=hw_tp2_cnn
                    ).pkg_bytes
                )
                pkgs_s1[m_val] = bytes(
                    compile_onnx_to_package(
                        _build_two_out_qdq_gemm(m_val, w_s1_a, w_s1_b), hw_config=hw_tp2_cnn
                    ).pkg_bytes
                )

            vi_3d_2out = {
                "X": helper.make_tensor_value_info("X", TensorProto.INT8, ["B", "S", 16]),
                "Y0": helper.make_tensor_value_info("Y0", TensorProto.INT8, ["B", "S", 32]),
                "Y1": helper.make_tensor_value_info("Y1", TensorProto.INT8, ["B", "S", 32]),
            }
            variants_with_tiers = [
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s0[1], role=epc.EPC_VARIANT_ROLE_DECODE, shard_index=0, shard_count=2, m_val=1
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s0[8], role=epc.EPC_VARIANT_ROLE_PREFILL_TIER, shard_index=0, shard_count=2, m_val=8
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s0[16], role=epc.EPC_VARIANT_ROLE_PREFILL_TIER, shard_index=0, shard_count=2, m_val=16
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s1[1], role=epc.EPC_VARIANT_ROLE_DECODE, shard_index=1, shard_count=2, m_val=1
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s1[8], role=epc.EPC_VARIANT_ROLE_PREFILL_TIER, shard_index=1, shard_count=2, m_val=8
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s1[16], role=epc.EPC_VARIANT_ROLE_PREFILL_TIER, shard_index=1, shard_count=2, m_val=16
                ),
            ]
            variants_no_tiers = [
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s0[1], role=epc.EPC_VARIANT_ROLE_DEFAULT, shard_index=0, shard_count=2, m_val=1
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkgs_s1[1], role=epc.EPC_VARIANT_ROLE_DEFAULT, shard_index=1, shard_count=2, m_val=1
                ),
            ]

            def _make_direct_3d_tp2_model(axis_val: int, *, with_tiers: bool, mode: int = 1, sdir: Path | None = None) -> onnx.ModelProto:
                om_list = [
                    ep_context.EpOutMapEntry(0, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, axis_val, 0, 16),
                    ep_context.EpOutMapEntry(1, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, axis_val, 0, 16),
                    ep_context.EpOutMapEntry(0, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, axis_val, 16, 16),
                    ep_context.EpOutMapEntry(1, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, axis_val, 16, 16),
                ]
                nd = ep_context.build_ep_context_node_from_subgraph(
                    inputs=["X"],
                    outputs=["Y0", "Y1"],
                    variants=variants_with_tiers if with_tiers else variants_no_tiers,
                    hw_config=hw_tp2_cnn,
                    vi_map=vi_3d_2out,
                    embed_mode=mode,
                    parallel_mode="tensor_shard",
                    num_shards=2,
                    num_m_tiers=3 if with_tiers else 0,
                    strip_batch_enable=True,
                    out_map=om_list,
                    shard_in_offsets=[0, 1, 2],
                    shard_in_indices=[0, 0],
                    shard_out_offsets=[0, 2, 4],
                    sidecar_dir=sdir if mode == 0 else None,
                    node_name=f"direct_3d_tp2_ax{axis_val}",
                )
                return ep_context.build_ep_context_model(
                    ep_node=nd,
                    graph_inputs=[vi_3d_2out["X"]],
                    graph_outputs=[vi_3d_2out["Y0"], vi_3d_2out["Y1"]],
                )

            # Valid axis=-1 (resolved to axis=2 by ep_context.py) -> 0-ULP across S=1, 8, 16.
            for mode in (1, 0):
                ddir = td / f"direct_3d_m{mode}"
                ddir.mkdir()
                m_ok = _make_direct_3d_tp2_model(-1, with_tiers=True, mode=mode, sdir=ddir)
                p_ok = ddir / "model.onnx"
                onnx.save(m_ok, str(p_ok))
                so_ok = ort.SessionOptions()
                self.assertTrue(so_ok.enable_mem_pattern)
                so_ok.add_provider_for_devices([self.ep_dev], {"device_uri": "mock://?cores=2"})
                sess_ok = ort.InferenceSession(str(p_ok), sess_options=so_ok)
                for seq_len in (1, 8, 16):
                    x_3d = rng.integers(-40, 41, size=(1, seq_len, 16), dtype=np.int8)
                    x_2d = x_3d.reshape(seq_len, 16)
                    e0 = GoldenTileEmulator(pkgs_s0[seq_len], hw_config=hw_tp2_cnn).run_multi([x_2d])
                    e1 = GoldenTileEmulator(pkgs_s1[seq_len], hw_config=hw_tp2_cnn).run_multi([x_2d])
                    g_y0 = np.concatenate(
                        [np.asarray(e0["Y0"], np.int8).reshape(1, seq_len, 16), np.asarray(e1["Y0"], np.int8).reshape(1, seq_len, 16)],
                        axis=2,
                    )
                    g_y1 = np.concatenate(
                        [np.asarray(e0["Y1"], np.int8).reshape(1, seq_len, 16), np.asarray(e1["Y1"], np.int8).reshape(1, seq_len, 16)],
                        axis=2,
                    )
                    got_y0, got_y1 = sess_ok.run(None, {"X": x_3d})
                    self.assertTrue(np.array_equal(got_y0, g_y0), f"Direct 3D TP2 Y0 mismatch (mode={mode}, S={seq_len})")
                    self.assertTrue(np.array_equal(got_y1, g_y1), f"Direct 3D TP2 Y1 mismatch (mode={mode}, S={seq_len})")
                del sess_ok

            # Negative axis validation matrix: zero weakened validation!
            for label, bad_axis, with_tiers in (
                ("out_of_range_axis3_with_prefill", 3, True),
                ("out_of_range_axis3_no_prefill", 3, False),
                ("out_of_range_neg_axis4_no_prefill", -4, False),
                ("collapsed_batch_axis0_with_prefill", 0, True),
                ("collapsed_seq_axis1_with_prefill", 1, True),
            ):
                m_bad = _make_direct_3d_tp2_model(bad_axis, with_tiers=with_tiers, mode=1)
                with self.assertRaises(Exception, msg=f"Invalid 3D sharded slice axis ({label}) must fail cleanly"):
                    self._make_ep_session(m_bad.SerializeToString(), device_uri="mock://?cores=2")

    # 10. Dual-Mode Host-Bridge Zero MemcpyFromHost/MemcpyToHost (Including Multi-Output) ---------

    def test_10_host_bridge_zero_memcpy_and_multi_output_cpu_memtype(self) -> None:
        rng = np.random.default_rng(20261010)
        hw_cfg = _hw_cfg_cnn()

        # Build a 3-output FP32 QDQ sibling GEMM (models 3-output QKV island) to exercise
        # Guardrail A1-1 variadic OrtMemTypeCPUOutput binding across output indices 0, 1, 2.
        m_rows, k_dim, n_dim = 8, 16, 16
        inits = [
            helper.make_tensor("x_s", TensorProto.FLOAT, [], np.array(0.0625, np.float32).tobytes(), raw=True),
            helper.make_tensor("z0", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
            helper.make_tensor("w_s", TensorProto.FLOAT, [], np.array(0.03125, np.float32).tobytes(), raw=True),
            helper.make_tensor("y_s", TensorProto.FLOAT, [], np.array(0.125, np.float32).tobytes(), raw=True),
        ]
        nodes = [
            helper.make_node("QuantizeLinear", ["X", "x_s", "z0"], ["X_q"]),
            helper.make_node("DequantizeLinear", ["X_q", "x_s", "z0"], ["X_dq"]),
        ]
        out_names = ["Q", "K", "V"]
        for name in out_names:
            wq = rng.integers(-30, 31, size=(k_dim, n_dim), dtype=np.int8)
            inits.append(helper.make_tensor(f"w_{name}", TensorProto.INT8, [k_dim, n_dim], wq.tobytes(), raw=True))
            nodes.extend([
                helper.make_node("DequantizeLinear", [f"w_{name}", "w_s", "z0"], [f"w_{name}_dq"]),
                helper.make_node("MatMul", ["X_dq", f"w_{name}_dq"], [f"{name}_fp"]),
                helper.make_node("QuantizeLinear", [f"{name}_fp", "y_s", "z0"], [f"{name}_q"]),
                helper.make_node("DequantizeLinear", [f"{name}_q", "y_s", "z0"], [name]),
            ])
        g = helper.make_graph(
            nodes,
            "qkv_f32_3out",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, k_dim])],
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, [m_rows, n_dim]) for n in out_names],
            initializer=inits,
        )
        raw_model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(raw_model)
        pkg_bytes = bytes(compile_onnx_to_package(raw_model, hw_config=hw_cfg).pkg_bytes)

        vi_map = {
            "X": helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, k_dim]),
            **{n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [m_rows, n_dim]) for n in out_names},
        }
        ep_node = ep_context.build_ep_context_node_from_subgraph(
            inputs=["X"],
            outputs=out_names,
            variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
            hw_config=hw_cfg,
            vi_map=vi_map,
            embed_mode=1,
            node_name="qkv_epc_host_bridge",
        )
        ep_model = ep_context.build_ep_context_model(
            ep_node=ep_node,
            graph_inputs=[vi_map["X"]],
            graph_outputs=[vi_map[n] for n in out_names],
        )

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)
            ep_onnx = td / "qkv_ep.onnx"
            onnx.save(ep_model, str(ep_onnx))

            so = ort.SessionOptions()
            so.enable_profiling = True
            so.profile_file_prefix = str(td / "prof_qkv")
            so.add_provider_for_devices([self.ep_dev], {"device_uri": "mock://"})
            sess = ort.InferenceSession(str(ep_onnx), sess_options=so)

            x_f32 = rng.uniform(-2.0, 2.0, size=(m_rows, k_dim)).astype(np.float32)
            # Match host-bridge exact FP32->INT8 quantization (ties-to-even, x_s=0.0625, z0=0)
            # and INT8->FP32 dequantization (y_s=0.125, z0=0) against GoldenTileEmulator.
            x_i8 = np.clip(np.rint(x_f32 / np.float32(0.0625)), -128, 127).astype(np.int8)
            emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
            gold_map = emu.run_multi([x_i8])

            outs = sess.run(None, {"X": x_f32})
            self.assertEqual(len(outs), 3)
            for idx, name in enumerate(out_names):
                gold_f32 = (
                    np.asarray(gold_map[f"{name}_q"], dtype=np.int8)
                    .reshape(m_rows, n_dim)
                    .astype(np.float32)
                    * np.float32(0.125)
                )
                self.assertTrue(
                    np.array_equal(outs[idx].view(np.uint32), gold_f32.view(np.uint32)),
                    f"3-output host-bridge EPContext output {name} 0-ULP mismatch",
                )

            prof_path = Path(sess.end_profiling())
            del sess
            events = json.loads(prof_path.read_text(encoding="utf-8"))
            memcpy_events = [
                ev for ev in events
                if isinstance(ev, dict)
                and ev.get("cat") == "Node"
                and ev.get("args", {}).get("op_name") in ("MemcpyFromHost", "MemcpyToHost")
            ]
            self.assertEqual(
                memcpy_events,
                [],
                f"Expected ZERO MemcpyFromHost/MemcpyToHost nodes on 3-output host-bridge EPContext, got: {memcpy_events}",
            )
            ep_node_events = [
                ev for ev in events
                if isinstance(ev, dict)
                and ev.get("cat") == "Node"
                and ev.get("args", {}).get("op_name") == "EPContext"
            ]
            self.assertGreaterEqual(len(ep_node_events), 1, "Expected EPContext kernel execution event in ORT profile")
            for ev in ep_node_events:
                self.assertEqual(ev.get("args", {}).get("provider"), _EP_NAME)

    # 11. Multi-IO Native-INT8 AddSingleNode & 1-in/1-out Multi-Tier Direct-BO IoBinding ---------

    def test_11_multi_io_native_int8_device_iobinding_zero_copy(self) -> None:
        """Verify BOTH native-INT8 contracts end-to-end under mock:// with LD_PRELOAD BO accounting:
        - Part A: 2-in/2-out native-INT8 EPContext routes via AddSingleNode (0 Memcpy*, 0 bo_read,
          0-ULP on both CPU runs and DEVICE_ONLY IoBinding).
        - Part B: 1-in/1-out dynamic multi-tier [M=1 decode, M=4, M=16] native-INT8 EPContext
          routes via AddNodesToFuse with 0 H2C, 0 C2H, 0 sync, and 0-ULP across both M=4 and M=16
          steady-state DEVICE_ONLY IoBinding runs.
        """
        rng = np.random.default_rng(20261011)
        hw_cfg = _hw_cfg_cnn()
        m_rows, k_dim, n_dim = 16, 32, 32

        # Part A: 2-in / 2-out native-INT8 EPContext (routes via AddSingleNode -> 0 Memcpy*)
        w0 = rng.integers(-30, 31, size=(k_dim, n_dim), dtype=np.int8)
        w1 = rng.integers(-30, 31, size=(k_dim, n_dim), dtype=np.int8)
        inits = [
            helper.make_tensor("x_s", TensorProto.FLOAT, [], np.array(0.0625, np.float32).tobytes(), raw=True),
            helper.make_tensor("z0", TensorProto.INT8, [], np.array(0, np.int8).tobytes(), raw=True),
            helper.make_tensor("w0_q", TensorProto.INT8, [k_dim, n_dim], w0.tobytes(), raw=True),
            helper.make_tensor("w1_q", TensorProto.INT8, [k_dim, n_dim], w1.tobytes(), raw=True),
            helper.make_tensor("w_s", TensorProto.FLOAT, [], np.array(0.03125, np.float32).tobytes(), raw=True),
            helper.make_tensor("y_s", TensorProto.FLOAT, [], np.array(0.25, np.float32).tobytes(), raw=True),
        ]
        nodes = [
            helper.make_node("DequantizeLinear", ["X0", "x_s", "z0"], ["X0_dq"]),
            helper.make_node("DequantizeLinear", ["X1", "x_s", "z0"], ["X1_dq"]),
            helper.make_node("DequantizeLinear", ["w0_q", "w_s", "z0"], ["W0_dq"]),
            helper.make_node("DequantizeLinear", ["w1_q", "w_s", "z0"], ["W1_dq"]),
            helper.make_node("MatMul", ["X0_dq", "W0_dq"], ["Y0_fp"]),
            helper.make_node("MatMul", ["X1_dq", "W1_dq"], ["Y1_fp"]),
            helper.make_node("QuantizeLinear", ["Y0_fp", "y_s", "z0"], ["Y0"]),
            helper.make_node("QuantizeLinear", ["Y1_fp", "y_s", "z0"], ["Y1"]),
        ]
        g = helper.make_graph(
            nodes,
            "multi_io_native_i8_2x2",
            [
                helper.make_tensor_value_info("X0", TensorProto.INT8, [m_rows, k_dim]),
                helper.make_tensor_value_info("X1", TensorProto.INT8, [m_rows, k_dim]),
            ],
            [
                helper.make_tensor_value_info("Y0", TensorProto.INT8, [m_rows, n_dim]),
                helper.make_tensor_value_info("Y1", TensorProto.INT8, [m_rows, n_dim]),
            ],
            initializer=inits,
        )
        raw_model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(raw_model)
        pkg_bytes = bytes(compile_onnx_to_package(raw_model, hw_config=hw_cfg).pkg_bytes)

        vi_map = {
            "X0": helper.make_tensor_value_info("X0", TensorProto.INT8, [m_rows, k_dim]),
            "X1": helper.make_tensor_value_info("X1", TensorProto.INT8, [m_rows, k_dim]),
            "Y0": helper.make_tensor_value_info("Y0", TensorProto.INT8, [m_rows, n_dim]),
            "Y1": helper.make_tensor_value_info("Y1", TensorProto.INT8, [m_rows, n_dim]),
        }
        ep_node = ep_context.build_ep_context_node_from_subgraph(
            inputs=["X0", "X1"],
            outputs=["Y0", "Y1"],
            variants=[ep_context.SubgraphVariantSpec(pkg_bytes=pkg_bytes)],
            hw_config=hw_cfg,
            vi_map=vi_map,
            embed_mode=1,
            node_name="multi_io_native_i8_epc",
        )
        ep_model = ep_context.build_ep_context_model(
            ep_node=ep_node,
            graph_inputs=[vi_map["X0"], vi_map["X1"]],
            graph_outputs=[vi_map["Y0"], vi_map["Y1"]],
        )

        x0 = rng.integers(-60, 61, size=(m_rows, k_dim), dtype=np.int8)
        x1 = rng.integers(-60, 61, size=(m_rows, k_dim), dtype=np.int8)
        gold_map = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run_multi([x0, x1])
        gold_y0 = np.asarray(gold_map["Y0"], dtype=np.int8).reshape(m_rows, n_dim)
        gold_y1 = np.asarray(gold_map["Y1"], dtype=np.int8).reshape(m_rows, n_dim)

        # Part B: 1-in / 1-out dynamic multi-tier [M=1 decode, M=4, M=16] native-INT8 EPContext
        w_tier = rng.integers(-30, 31, size=(k_dim, n_dim), dtype=np.int8)
        pkg_m1 = bytes(
            compile_onnx_to_package(_build_qdq_gemm_onnx(1, k_dim, n_dim, w_q=w_tier), hw_config=hw_cfg).pkg_bytes
        )
        pkg_m4 = bytes(
            compile_onnx_to_package(_build_qdq_gemm_onnx(4, k_dim, n_dim, w_q=w_tier), hw_config=hw_cfg).pkg_bytes
        )
        pkg_m16 = bytes(
            compile_onnx_to_package(_build_qdq_gemm_onnx(16, k_dim, n_dim, w_q=w_tier), hw_config=hw_cfg).pkg_bytes
        )
        vi_tier = {
            "X": helper.make_tensor_value_info("X", TensorProto.INT8, ["M", k_dim]),
            "Y": helper.make_tensor_value_info("Y", TensorProto.INT8, ["M", n_dim]),
        }
        ep_tier_node = ep_context.build_ep_context_node_from_subgraph(
            inputs=["X"],
            outputs=["Y"],
            variants=[
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkg_m1, role=epc.EPC_VARIANT_ROLE_DECODE, m_val=1
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkg_m4, role=epc.EPC_VARIANT_ROLE_PREFILL_TIER, m_val=4, shared_weights=True
                ),
                ep_context.SubgraphVariantSpec(
                    pkg_bytes=pkg_m16, role=epc.EPC_VARIANT_ROLE_PREFILL_TIER, m_val=16, shared_weights=True
                ),
            ],
            hw_config=hw_cfg,
            vi_map=vi_tier,
            embed_mode=1,
            num_m_tiers=3,
            node_name="multi_tier_native_i8_epc",
        )
        ep_tier_model = ep_context.build_ep_context_model(
            ep_node=ep_tier_node,
            graph_inputs=[vi_tier["X"]],
            graph_outputs=[vi_tier["Y"]],
        )
        x_m4 = rng.integers(-60, 61, size=(4, k_dim), dtype=np.int8)
        x_m16 = rng.integers(-60, 61, size=(16, k_dim), dtype=np.int8)
        gold_m4 = np.asarray(GoldenTileEmulator(pkg_m4, hw_config=hw_cfg).run(x_m4)[0], dtype=np.int8).reshape(4, n_dim)
        gold_m16 = np.asarray(
            GoldenTileEmulator(pkg_m16, hw_config=hw_cfg).run(x_m16)[0], dtype=np.int8
        ).reshape(16, n_dim)

        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)
            ep_onnx = td / "multi_io_i8.onnx"
            tier_onnx = td / "multi_tier_i8.onnx"
            onnx.save(ep_model, str(ep_onnx))
            onnx.save(ep_tier_model, str(tier_onnx))

            interposer_c = td / "bo_cnt.c"
            interposer_map = td / "bo_cnt.map"
            interposer_so = td / "libbo_cnt.so"
            interposer_map.write_text(
                "LITENPU_1.0 {\n  global:\n    litenpu_bo_sync;\n    litenpu_bo_sync_range;\n"
                "    bo_cnt_reset;\n    bo_cnt_get;\n};\n"
                "LITENPU_1.1 {\n  global:\n    litenpu_bo_write;\n    litenpu_bo_read;\n} LITENPU_1.0;\n",
                encoding="utf-8",
            )
            interposer_c.write_text(
                r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_h2c = 0, g_c2h = 0, g_sync = 0;
void bo_cnt_reset(void) { pthread_mutex_lock(&g_mu); g_h2c = g_c2h = g_sync = 0; pthread_mutex_unlock(&g_mu); }
void bo_cnt_get(uint64_t *h, uint64_t *c, uint64_t *s) {
    pthread_mutex_lock(&g_mu); *h = g_h2c; *c = g_c2h; *s = g_sync; pthread_mutex_unlock(&g_mu);
}
int litenpu_bo_write(void *d, void *b, uint64_t off, const void *src, uint64_t sz) {
    typedef int (*fn_t)(void*, void*, uint64_t, const void*, uint64_t);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "litenpu_bo_write");
    int rc = real_fn(d, b, off, src, sz);
    if (rc == 0) { pthread_mutex_lock(&g_mu); g_h2c += sz; pthread_mutex_unlock(&g_mu); }
    return rc;
}
int litenpu_bo_read(void *d, void *b, uint64_t off, void *dst, uint64_t sz) {
    typedef int (*fn_t)(void*, void*, uint64_t, void*, uint64_t);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "litenpu_bo_read");
    int rc = real_fn(d, b, off, dst, sz);
    if (rc == 0) { pthread_mutex_lock(&g_mu); g_c2h += sz; pthread_mutex_unlock(&g_mu); }
    return rc;
}
int litenpu_bo_sync(void *d, void *b, uint32_t f) {
    typedef int (*fn_t)(void*, void*, uint32_t);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "litenpu_bo_sync");
    int rc = real_fn(d, b, f);
    if (rc == 0) { pthread_mutex_lock(&g_mu); g_sync += 1; pthread_mutex_unlock(&g_mu); }
    return rc;
}
int litenpu_bo_sync_range(void *d, void *b, uint64_t o, uint64_t l, uint32_t f) {
    typedef int (*fn_t)(void*, void*, uint64_t, uint64_t, uint32_t);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)dlsym(RTLD_NEXT, "litenpu_bo_sync_range");
    int rc = real_fn(d, b, o, l, f);
    if (rc == 0) { pthread_mutex_lock(&g_mu); g_sync += 1; pthread_mutex_unlock(&g_mu); }
    return rc;
}
''',
                encoding="utf-8",
            )
            c_proc = subprocess.run(
                [
                    self.cc, "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-Wl,--version-script={interposer_map}",
                    str(interposer_c), f"-L{_WORK_DIR}", f"-Wl,-rpath,{_WORK_DIR}",
                    "-Wl,--no-as-needed", "-llitenpu", "-ldl", "-pthread", "-o", str(interposer_so),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_proc.returncode, 0, c_proc.stderr)

            np.save(str(td / "x0.npy"), x0)
            np.save(str(td / "x1.npy"), x1)
            np.save(str(td / "g0.npy"), gold_y0)
            np.save(str(td / "g1.npy"), gold_y1)
            np.save(str(td / "xm4.npy"), x_m4)
            np.save(str(td / "gm4.npy"), gold_m4)
            np.save(str(td / "xm16.npy"), x_m16)
            np.save(str(td / "gm16.npy"), gold_m16)

            sub_py = td / "run_multi_io.py"
            sub_py.write_text(
                r'''
import ctypes, json, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

(
    ep_so, model_a_p, model_b_p, prof_prefix,
    x0_p, x1_p, g0_p, g1_p,
    xm4_p, gm4_p, xm16_p, gm16_p,
) = sys.argv[1:13]

lib = ctypes.CDLL(None)
lib.bo_cnt_reset.argtypes = []
lib.bo_cnt_get.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]

ort.register_execution_provider_library("LiteNPUExecutionProvider", ep_so)
ep_dev = [d for d in ort.get_ep_devices() if d.ep_name == "LiteNPUExecutionProvider"][0]
mi = ep_dev.memory_info(ort.OrtDeviceMemoryType.DEFAULT)

# Part A: 2-in / 2-out native-INT8 EPContext (AddSingleNode -> 0 Memcpy*, 0 bo_read, 0-ULP)
so_a = ort.SessionOptions()
so_a.enable_profiling = True
so_a.profile_file_prefix = prof_prefix
so_a.add_provider_for_devices([ep_dev], {"device_uri": "mock://"})
sess_a = ort.InferenceSession(model_a_p, sess_options=so_a)

x0 = np.load(x0_p)
x1 = np.load(x1_p)
g0 = np.load(g0_p)
g1 = np.load(g1_p)

_ = sess_a.run(None, {"X0": x0, "X1": x1})  # warmup
lib.bo_cnt_reset()
out0, out1 = None, None
for _ in range(5):
    out0, out1 = sess_a.run(None, {"X0": x0, "X1": x1})
ha, ca, sa = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
lib.bo_cnt_get(ctypes.byref(ha), ctypes.byref(ca), ctypes.byref(sa))
assert np.array_equal(out0, g0), "Part A CPU Y0 mismatch"
assert np.array_equal(out1, g1), "Part A CPU Y1 mismatch"

cpu_x0 = ort.OrtValue.ortvalue_from_numpy(x0)
cpu_x1 = ort.OrtValue.ortvalue_from_numpy(x1)
dev_x0 = ort.OrtValue.ortvalue_from_shape_and_type(list(x0.shape), np.int8, memory_info=mi)
dev_x1 = ort.OrtValue.ortvalue_from_shape_and_type(list(x1.shape), np.int8, memory_info=mi)
dev_y0 = ort.OrtValue.ortvalue_from_shape_and_type(list(g0.shape), np.int8, memory_info=mi)
dev_y1 = ort.OrtValue.ortvalue_from_shape_and_type(list(g1.shape), np.int8, memory_info=mi)
ort.copy_tensors([cpu_x0, cpu_x1], [dev_x0, dev_x1])
iob_a = sess_a.io_binding()
iob_a.bind_ortvalue_input("X0", dev_x0)
iob_a.bind_ortvalue_input("X1", dev_x1)
iob_a.bind_ortvalue_output("Y0", dev_y0)
iob_a.bind_ortvalue_output("Y1", dev_y1)
sess_a.run_with_iobinding(iob_a)
cpu_y0 = ort.OrtValue.ortvalue_from_shape_and_type(list(g0.shape), np.int8)
cpu_y1 = ort.OrtValue.ortvalue_from_shape_and_type(list(g1.shape), np.int8)
ort.copy_tensors([dev_y0, dev_y1], [cpu_y0, cpu_y1])
assert np.array_equal(cpu_y0.numpy(), g0), "Part A IoBinding Y0 mismatch"
assert np.array_equal(cpu_y1.numpy(), g1), "Part A IoBinding Y1 mismatch"

prof_path = Path(sess_a.end_profiling())
events = json.loads(prof_path.read_text(encoding="utf-8"))
memcpy_cnt = sum(
    1 for ev in events
    if isinstance(ev, dict)
    and ev.get("cat") == "Node"
    and ev.get("args", {}).get("op_name") in ("MemcpyFromHost", "MemcpyToHost")
)
ep_ev_cnt = sum(
    1 for ev in events
    if isinstance(ev, dict)
    and ev.get("cat") == "Node"
    and ev.get("args", {}).get("op_name") == "EPContext"
    and ev.get("args", {}).get("provider") == "LiteNPUExecutionProvider"
)
del cpu_x0, cpu_x1, dev_x0, dev_x1, dev_y0, dev_y1, cpu_y0, cpu_y1, iob_a, sess_a

# Part B: 1-in / 1-out dynamic multi-tier [M=4, M=16] direct DEVICE_ONLY BO zero-copy
so_b = ort.SessionOptions()
so_b.add_provider_for_devices([ep_dev], {"device_uri": "mock://"})
sess_b = ort.InferenceSession(model_b_p, sess_options=so_b)

xm4 = np.load(xm4_p)
gm4 = np.load(gm4_p)
xm16 = np.load(xm16_p)
gm16 = np.load(gm16_p)

cpu_x4 = ort.OrtValue.ortvalue_from_numpy(xm4)
cpu_x16 = ort.OrtValue.ortvalue_from_numpy(xm16)
dev_x4 = ort.OrtValue.ortvalue_from_shape_and_type(list(xm4.shape), np.int8, memory_info=mi)
dev_y4 = ort.OrtValue.ortvalue_from_shape_and_type(list(gm4.shape), np.int8, memory_info=mi)
dev_x16 = ort.OrtValue.ortvalue_from_shape_and_type(list(xm16.shape), np.int8, memory_info=mi)
dev_y16 = ort.OrtValue.ortvalue_from_shape_and_type(list(gm16.shape), np.int8, memory_info=mi)
ort.copy_tensors([cpu_x4, cpu_x16], [dev_x4, dev_x16])

iob_4 = sess_b.io_binding()
iob_4.bind_ortvalue_input("X", dev_x4)
iob_4.bind_ortvalue_output("Y", dev_y4)
iob_16 = sess_b.io_binding()
iob_16.bind_ortvalue_input("X", dev_x16)
iob_16.bind_ortvalue_output("Y", dev_y16)

sess_b.run_with_iobinding(iob_4)   # warmup M=4
sess_b.run_with_iobinding(iob_16)  # warmup M=16
lib.bo_cnt_reset()
for _ in range(5):
    sess_b.run_with_iobinding(iob_4)
for _ in range(5):
    sess_b.run_with_iobinding(iob_16)
hb, cb, sb = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
lib.bo_cnt_get(ctypes.byref(hb), ctypes.byref(cb), ctypes.byref(sb))

cpu_y4 = ort.OrtValue.ortvalue_from_shape_and_type(list(gm4.shape), np.int8)
cpu_y16 = ort.OrtValue.ortvalue_from_shape_and_type(list(gm16.shape), np.int8)
ort.copy_tensors([dev_y4, dev_y16], [cpu_y4, cpu_y16])
assert np.array_equal(cpu_y4.numpy(), gm4), "Part B M=4 Y mismatch"
assert np.array_equal(cpu_y16.numpy(), gm16), "Part B M=16 Y mismatch"

print("MULTI_IO_JSON:" + json.dumps({
    "part_a": {"h2c": ha.value, "c2h": ca.value, "sync": sa.value, "memcpy_nodes": memcpy_cnt, "ep_events": ep_ev_cnt},
    "part_b": {"h2c": hb.value, "c2h": cb.value, "sync": sb.value},
}))
del cpu_x4, cpu_x16, dev_x4, dev_y4, dev_x16, dev_y16, cpu_y4, cpu_y16, iob_4, iob_16, sess_b
ort.unregister_execution_provider_library("LiteNPUExecutionProvider")
''',
                encoding="utf-8",
            )
            env = os.environ.copy()
            prev = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{interposer_so}:{prev}" if prev else str(interposer_so)
            proc = subprocess.run(
                [
                    sys.executable, str(sub_py),
                    str(self.ep_so.resolve()), str(ep_onnx), str(tier_onnx), str(td / "prof_a"),
                    str(td / "x0.npy"), str(td / "x1.npy"), str(td / "g0.npy"), str(td / "g1.npy"),
                    str(td / "xm4.npy"), str(td / "gm4.npy"), str(td / "xm16.npy"), str(td / "gm16.npy"),
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            lines = [ln[len("MULTI_IO_JSON:"):] for ln in proc.stdout.splitlines() if ln.startswith("MULTI_IO_JSON:")]
            self.assertEqual(len(lines), 1, proc.stdout)
            stats = json.loads(lines[0])
            part_a = stats["part_a"]
            part_b = stats["part_b"]
            self.assertEqual(part_a["memcpy_nodes"], 0, f"Part A expected 0 MemcpyFromHost/ToHost nodes: {part_a}")
            self.assertGreaterEqual(part_a["ep_events"], 1, f"Part A expected >=1 EPContext event: {part_a}")
            self.assertEqual(part_a["c2h"], 0, f"Part A expected 0 bo_read ping-pong: {part_a}")
            self.assertEqual(part_b["h2c"], 0, f"Part B multi-tier direct BO had non-zero H2C: {part_b}")
            self.assertEqual(part_b["c2h"], 0, f"Part B multi-tier direct BO had non-zero C2H: {part_b}")
            self.assertEqual(part_b["sync"], 0, f"Part B multi-tier direct BO had non-zero sync: {part_b}")

    # 12. Per-Session BO Pool Reuse, Safety, Double-Free, Shrink & Deferred Isolation -------------

    def test_12_per_session_bo_pool_reuse_safety_and_shrink(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(_TEST_TMP_ROOT)) as td_str:
            td = Path(td_str)
            probe_c = td / "bo_pool_probe.c"
            probe_bin = td / "bo_pool_probe"
            probe_c.write_text(
                r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <onnxruntime_c_api.h>
#include "litenpu.h"
#include "litenpu_ort_ep_alloc.h"
#include "litenpu_ort_shared_core.h"

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, (msg)); return 1; } } while (0)

struct OrtStatus { OrtErrorCode code; char msg[256]; };
struct OrtMemoryDevice { OrtMemoryInfoDeviceType dt; OrtDeviceMemoryType mt; uint32_t vid; uint32_t did; };
struct OrtMemoryInfo { char name[64]; OrtAllocatorType at; size_t align; struct OrtMemoryDevice dev; };

static OrtApi g_ort_api;
static OrtStatus *ORT_API_CALL s_status(OrtErrorCode c, const char *m) {
    OrtStatus *s = (OrtStatus *)calloc(1u, sizeof(*s));
    if (s) { s->code = c; (void)snprintf(s->msg, sizeof(s->msg), "%s", m ? m : ""); }
    return s;
}
static void ORT_API_CALL s_rel_status(OrtStatus *s) { free(s); }
static OrtStatus *ORT_API_CALL s_create_mi(const char *n, enum OrtMemoryInfoDeviceType dt, uint32_t vid, int32_t did,
    enum OrtDeviceMemoryType mt, size_t al, enum OrtAllocatorType at, OrtMemoryInfo **out) {
    OrtMemoryInfo *mi = (OrtMemoryInfo *)calloc(1u, sizeof(*mi));
    (void)snprintf(mi->name, sizeof(mi->name), "%s", n ? n : "");
    mi->at = at; mi->align = al; mi->dev.dt = dt; mi->dev.mt = mt; mi->dev.vid = vid; mi->dev.did = (uint32_t)did;
    *out = mi; return NULL;
}
static void ORT_API_CALL s_rel_mi(OrtMemoryInfo *mi) { free(mi); }
static OrtStatus *ORT_API_CALL s_mi_name(const OrtMemoryInfo *p, const char **o) { *o = p->name; return NULL; }
static OrtStatus *ORT_API_CALL s_mi_id(const OrtMemoryInfo *p, int *o) { *o = (int)p->dev.did; return NULL; }
static OrtStatus *ORT_API_CALL s_mi_type(const OrtMemoryInfo *p, OrtAllocatorType *o) { *o = p->at; return NULL; }
static void ORT_API_CALL s_mi_dt(const OrtMemoryInfo *p, OrtMemoryInfoDeviceType *o) { *o = p->dev.dt; }
static OrtDeviceMemoryType ORT_API_CALL s_mi_mt(const OrtMemoryInfo *p) { return p->dev.mt; }
static uint32_t ORT_API_CALL s_mi_vid(const OrtMemoryInfo *p) { return p->dev.vid; }
static OrtStatus *ORT_API_CALL s_cmp_mi(const OrtMemoryInfo *a, const OrtMemoryInfo *b, int *o) {
    *o = (strcmp(a->name, b->name) == 0 && a->align == b->align && a->dev.vid == b->dev.vid) ? 0 : 1;
    return NULL;
}

static void resolve_mock_uri(void *ctx, char *uri_out, size_t cap, uint32_t *mask_out) {
    (void)ctx;
    (void)snprintf(uri_out, cap, "mock://");
    if (mask_out) *mask_out = 0u;
}

int main(void) {
    OrtAllocator *sess_alloc = NULL;
    OrtAllocator *def_alloc = NULL;
    OrtStatus *st = NULL;
    void *p1, *p2, *p3, *d1;
    litenpu_ort_bo_token_t t1, t2, t3;

    memset(&g_ort_api, 0, sizeof(g_ort_api));
    g_ort_api.CreateStatus = s_status;
    g_ort_api.ReleaseStatus = s_rel_status;
    g_ort_api.CreateMemoryInfo_V2 = s_create_mi;
    g_ort_api.ReleaseMemoryInfo = s_rel_mi;
    g_ort_api.MemoryInfoGetName = s_mi_name;
    g_ort_api.MemoryInfoGetId = s_mi_id;
    g_ort_api.MemoryInfoGetType = s_mi_type;
    g_ort_api.MemoryInfoGetDeviceType = s_mi_dt;
    g_ort_api.MemoryInfoGetDeviceMemType = s_mi_mt;
    g_ort_api.MemoryInfoGetVendorId = s_mi_vid;
    g_ort_api.CompareMemoryInfo = s_cmp_mi;

    CHECK(litenpu_ort_core_device_open_count() == 0u, "initial open_count == 0");

    /* 1. Per-session allocator pools freed BOs safely */
    st = litenpu_ort_ep_allocator_create(&g_ort_api, NULL, NULL, "mock://", 0u, &sess_alloc);
    CHECK(st == NULL && sess_alloc != NULL, "create session allocator");

    p1 = sess_alloc->Alloc(sess_alloc, 4096u);
    CHECK(p1 != NULL, "p1 alloc");
    CHECK(litenpu_ort_ep_bo_resolve(p1, &t1) == 1 && t1.bo != NULL, "p1 resolve");

    /* Free must immediately unregister p1 so resolve(p1)==0 and double-Free is a safe no-op */
    sess_alloc->Free(sess_alloc, p1);
    CHECK(litenpu_ort_ep_bo_resolve(p1, &t2) == 0, "freed p1 must not resolve");
    sess_alloc->Free(sess_alloc, p1); /* double-free safety */
    CHECK(litenpu_ort_ep_bo_resolve(p1, &t2) == 0, "double-freed p1 must not resolve");

    /* Exact-size re-alloc hits pool: same underlying BO pointer, fresh monotonic handle != p1 */
    p2 = sess_alloc->Alloc(sess_alloc, 4096u);
    CHECK(p2 != NULL && p2 != p1, "p2 must get fresh monotonic handle");
    CHECK(litenpu_ort_ep_bo_resolve(p2, &t2) == 1, "p2 resolve");
    CHECK(t2.bo == t1.bo, "p2 must reuse exact pooled DEVICE_ONLY BO");

    /* Free + Shrink drains pool, so next Alloc allocates a new BO */
    sess_alloc->Free(sess_alloc, p2);
    CHECK(litenpu_ort_ep_bo_resolve(p2, &t3) == 0, "freed p2 must not resolve");
    st = sess_alloc->Shrink(sess_alloc);
    CHECK(st == NULL, "Shrink ok");

    p3 = sess_alloc->Alloc(sess_alloc, 4096u);
    CHECK(p3 != NULL && p3 != p2, "p3 alloc after Shrink");
    CHECK(litenpu_ort_ep_bo_resolve(p3, &t3) == 1, "p3 resolve");
    sess_alloc->Free(sess_alloc, p3);
    litenpu_ort_ep_allocator_destroy(sess_alloc);
    CHECK(litenpu_ort_core_device_open_count() == 0u, "session allocator destroy releases device");

    /* 2. Deferred factory allocator NEVER pools and releases device immediately when live_allocs==0 */
    st = litenpu_ort_ep_allocator_create_deferred(&g_ort_api, NULL, NULL, resolve_mock_uri, NULL, &def_alloc);
    CHECK(st == NULL && def_alloc != NULL, "create deferred allocator");
    CHECK(litenpu_ort_core_device_open_count() == 0u, "deferred opens lazily");
    d1 = def_alloc->Alloc(def_alloc, 4096u);
    CHECK(d1 != NULL && litenpu_ort_core_device_open_count() == 1u, "deferred opens on first alloc");
    def_alloc->Free(def_alloc, d1);
    CHECK(litenpu_ort_ep_bo_resolve(d1, &t3) == 0, "deferred freed handle unregistered");
    CHECK(litenpu_ort_core_device_open_count() == 0u, "deferred releases device immediately when live_allocs==0");
    litenpu_ort_ep_allocator_destroy(def_alloc);
    CHECK(litenpu_ort_core_device_open_count() == 0u, "final open_count == 0");

    printf("BO_POOL_PROBE_OK\n");
    return 0;
}
''',
                encoding="utf-8",
            )
            assert self.ort_include_dir is not None
            comp = subprocess.run(
                [
                    self.cc,
                    "-std=gnu99",
                    "-D_DEFAULT_SOURCE",
                    "-D_POSIX_C_SOURCE=200809L",
                    "-Wall", "-Wextra", "-Werror",
                    "-O1", "-g",
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    "-DLITENPU_ORT_BUILD_PLUGIN_EP=1",
                    f"-I{_REPO_ROOT / 'driver' / 'include'}",
                    f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                    f"-I{self.ort_include_dir}",
                    str(probe_c),
                    str(_REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_ep_alloc.c"),
                    str(_REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"),
                    str(_REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_ep_context.c"),
                    f"-L{_WORK_DIR}",
                    f"-Wl,-rpath,{_WORK_DIR}",
                    "-llitenpu",
                    "-pthread",
                    "-lm",
                    "-o",
                    str(probe_bin),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, f"BO pool probe compile failed:\n{comp.stderr}")
            env = os.environ.copy()
            env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1:halt_on_error=1"
            env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
            run = subprocess.run([str(probe_bin)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"BO pool probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")
            self.assertIn("BO_POOL_PROBE_OK", run.stdout)
            self.assertNotIn("Sanitizer", run.stderr)


if __name__ == "__main__":
    unittest.main()
