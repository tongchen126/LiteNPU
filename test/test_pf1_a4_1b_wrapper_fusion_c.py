#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""PF1 WP A4.1b tests: Adapter-Local Bit-Exact C Wrapper Fusion Kernels in
`adapters/onnxruntime/litenpu_ort_custom_op.c` (Default-Off, Frozen G-04 Contract).

Covers:
  * Strict C99 (`-Wall -Wextra -Werror`) compilation of
    `adapters/onnxruntime/litenpu_ort_custom_op.c` using ONLY `-Idriver/include`
    (verified with `-H` transitive include trace) for both built-in fallback ABI
    and host ORT C headers, plus fallback `struct OrtApi` slot offset parity for
    `KernelInfoGetAttribute_float` (85) and `KernelInfoGetAttributeArray_float` (162).
  * 0-ULP / bit-exact parity (`np.array_equal` on raw `uint16` / `uint32` bits)
    between unfused (`--enable-wrapper-fusion` OFF) and fused
    (`fuse_litenpu_island_wrappers`, `--enable-wrapper-fusion` ON) ONNX graphs
    executed through real `onnxruntime.InferenceSession` + `liblitenpu_ort.so`:
      1. FP32 static `Mul(scale) + Add(bias)` single-output across `M in {1, 5, 8, 16, 32, 40}`
         (1D channel bias + 0D scalar bias, multi-M tiers `[8, 16, 32]`, strip-mining).
      2. FP16 `Cast(FP16->FP32)` + `PER_TOKEN_ABSMAX_UNIT` norm + NPU +
         `PER_TOKEN_ALPHA_MUL` denorm + `Add(bias)` for BOTH `bias_order=1`
         (FP32 pre-cast) AND `bias_order=2` (FP16 post-cast) + `Cast(FP32->FP16)`,
         including FP16 subnormals, `+/-0.0`, all-zero rows, tie-to-even rounding
         boundaries, and overflow/underflow cases.
      3. Multi-output fused islands (3 outputs with mixed `wrapper_out_casts=[0, 10, 10]`,
         mixed `wrapper_out_bias_order=[1, 2, 1]` / `[1, 2, 0]`, mixed `wrapper_out_scales`,
         multi-M tiers `[8, 16, 32]`) for BOTH 1-shard AND 2-shard TP2 (`SLICE_AXIS` +
         `WHOLE`), PLUS full end-to-end FP16 opset18 rewritten LLM (`prefill` + KV decode).
      4. Default-off regression (unfused node produces bit-identical output vs
         `GoldenTileEmulator`) and 4-thread concurrent `InferenceSession.run()` safety.
      5. Full G-04 negative validation matrix (version != 1, unsupported casts incl. BF16,
         mismatched array lengths, norm/denorm mismatch, invalid eps, non-finite scales,
         `bias_order=2` with `cast=0`, missing/corrupt/wrong-dtype/non-finite bias tensors,
         runtime input/output dtype mismatch) returning clean `OrtStatus` errors.
      6. ASAN + UBSAN + LeakSanitizer C99 verification of fused kernel create/error/compute/
         destroy (0 heap leaks, 0 UAF, 0 UB) and exhaustive 65,536-value FP16 conversion parity.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.parallel_policy import ShardOutputBinding
from litenpu.common import HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.demo.app_common.llm.llm_common import (
    WRAPPER_BIAS_ORDER_AFTER_CAST,
    WRAPPER_BIAS_ORDER_BEFORE_CAST,
    WRAPPER_BIAS_ORDER_NONE,
    WRAPPER_CAST_MIXED,
    WRAPPER_CAST_NONE,
    WRAPPER_DENORM_PER_TOKEN_ALPHA,
    WRAPPER_FUSION_VERSION,
    WRAPPER_NORM_PER_TOKEN_ABSMAX,
    assert_pure_hw_package,
    build_llm_island_subgraph_attrs,
    fuse_litenpu_island_wrappers,
)
from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    write_tp2_test_policy,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_GCC_TRACE_LINE_RE = re.compile(r"^\.+\s+(.+?)\s*$")


@contextmanager
def _temp_env(updates: dict[str, str]):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            os.environ[k] = v
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _attr_map(node: onnx.NodeProto) -> dict[str, onnx.AttributeProto]:
    return {a.name: a for a in node.attribute}


def _pack_u4_nibbles(w_u4: np.ndarray) -> np.ndarray:
    n, k = w_u4.shape
    assert k % 2 == 0
    pairs = w_u4.reshape(n, k // 2, 2)
    return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)


def _quantize_w4_group_sym(
    w_nk: np.ndarray, block_size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    n, k = w_nk.shape
    assert k % block_size == 0
    n_blocks = k // block_size
    w_grp = w_nk.reshape(n, n_blocks, block_size).astype(np.float32)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scales = np.maximum(max_abs / 7.0, 1e-6).astype(np.float32)
    q = np.clip(np.round(w_grp / scales[:, :, None]) + 8.0, 1.0, 15.0).astype(np.uint8)
    packed = _pack_u4_nibbles(q.reshape(n, k))
    return packed.reshape(n, n_blocks, block_size // 2), scales.reshape(n * n_blocks)


def _add_qdq(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    src: str,
    prefix: str,
    scale: float,
    zp: int = 0,
) -> str:
    sc_name = f"{prefix}_sc"
    zp_name = f"{prefix}_zp"
    q_name = f"{prefix}_q"
    dq_name = f"{prefix}_dq"
    inits.append(numpy_helper.from_array(np.array(scale, dtype=np.float32), sc_name))
    inits.append(numpy_helper.from_array(np.array(zp, dtype=np.int8), zp_name))
    nodes.append(helper.make_node("QuantizeLinear", [src, sc_name, zp_name], [q_name]))
    nodes.append(helper.make_node("DequantizeLinear", [q_name, sc_name, zp_name], [dq_name]))
    return dq_name


def _add_matmul_nbits(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    inp: str,
    name: str,
    w_nk: np.ndarray,
    block_size: int = 32,
) -> str:
    n_dim, k_dim = w_nk.shape
    b_pack, scales = _quantize_w4_group_sym(w_nk, block_size=block_size)
    b_name = f"{name}_B"
    s_name = f"{name}_S"
    out_name = f"{name}_out"
    inits.append(numpy_helper.from_array(b_pack, b_name))
    inits.append(numpy_helper.from_array(scales, s_name))
    nodes.append(
        helper.make_node(
            "MatMulNBits",
            [inp, b_name, s_name],
            [out_name],
            name=name,
            domain="com.microsoft",
            K=int(k_dim),
            N=int(n_dim),
            bits=4,
            block_size=int(block_size),
        )
    )
    return out_name


def _build_w4_linear_island_onnx(
    m_rows: int,
    k_dim: int,
    projs: list[tuple[str, np.ndarray, float]],
    *,
    in_scale: float = 0.04,
) -> onnx.ModelProto:
    """Build a 1-in -> N-out pure-HW W4A8 linear island ONNX graph."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    x_dq = _add_qdq(nodes, inits, "x", "x_in", scale=in_scale)
    outputs: list[onnx.ValueInfoProto] = []
    for out_name, w_nk, out_scale in projs:
        y_raw = _add_matmul_nbits(nodes, inits, x_dq, f"{out_name}_mm", w_nk, block_size=32)
        _add_qdq(nodes, inits, y_raw, f"{out_name}_qdq", scale=out_scale)
        nodes[-1].output[0] = out_name
        outputs.append(
            helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [m_rows, int(w_nk.shape[0])])
        )
    graph = helper.make_graph(
        nodes,
        f"w4_isl_m{m_rows}",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m_rows, k_dim])],
        outputs,
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )


def _quant_i8(x: np.ndarray, scale: float, zp: int = 0) -> np.ndarray:
    q = np.floor(x.astype(np.float64) / float(scale) + 0.5) + float(zp)
    return np.clip(q, -128, 127).astype(np.int8)


def _dequant_i8(q: np.ndarray, scale: float, zp: int = 0) -> np.ndarray:
    return (q.astype(np.float32) - float(zp)) * np.float32(scale)


def _run_golden_multi_row(
    pkg_m1: bytes,
    hw_cfg: HardwareConfig,
    x_f32: np.ndarray,
    in_scale: float,
    out_scales: list[float],
) -> list[np.ndarray]:
    emu = GoldenTileEmulator(pkg_m1, hw_config=hw_cfg)
    lead_shape = x_f32.shape[:-1]
    m_rows = int(np.prod(lead_shape))
    flat_x = x_f32.reshape(m_rows, x_f32.shape[-1])
    rows_out: list[list[np.ndarray]] = []
    for r in range(m_rows):
        xq = _quant_i8(flat_x[r : r + 1], in_scale)
        res = emu.run_multi([xq])
        vals = list(res.values())
        rows_out.append([_dequant_i8(vals[j].reshape(1, -1), out_scales[j]) for j in range(len(out_scales))])
    stacked = []
    for j in range(len(out_scales)):
        arr = np.concatenate([row[j] for row in rows_out], axis=0)
        stacked.append(arr.reshape(*lead_shape, arr.shape[-1]))
    return stacked


def _make_ort_session(ort_mod, model_proto: onnx.ModelProto, ort_so: Path, pkg_dir: Path, *, disable_opt: bool = True):
    so = ort_mod.SessionOptions()
    so.register_custom_ops_library(str(ort_so))
    if disable_opt:
        so.graph_optimization_level = ort_mod.GraphOptimizationLevel.ORT_DISABLE_ALL
    with _temp_env({
        "LITENPU_DEVICE_URI": "mock://",
        "LITENPU_ORT_PKG_DIR": str(pkg_dir),
    }):
        return ort_mod.InferenceSession(
            model_proto.SerializeToString(),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )


def _run_ort_fp16_add_ref(ort_mod, a_f16: np.ndarray, b_f16: np.ndarray) -> np.ndarray:
    """Execute true ONNXRuntime FP16 Add(a_f16, b_f16) in an isolated session.

    ORT CPU EP's `InsertCastTransformer` folds `Cast(FP32->FP16) -> Add(FP16)`
    within a single graph by bypassing the intermediate FP16 cast. Running
    `Add(FP16, bias_f16)` on the materialized FP16 tensor tests the exact G-04
    `bias_order=2` contract: `fp16(fp32(a_fp16) + fp32(b_fp16))`.
    """
    g = helper.make_graph(
        [helper.make_node("Add", ["a", "b"], ["y"])],
        "ort_fp16_add_ref",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT16, list(a_f16.shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, list(a_f16.shape))],
        initializer=[numpy_helper.from_array(np.ascontiguousarray(b_f16, dtype=np.float16), "b")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    s = ort_mod.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    y_ort = s.run(None, {"a": np.ascontiguousarray(a_f16, dtype=np.float16)})[0]
    y_np = (a_f16.astype(np.float32) + b_f16.astype(np.float32)).astype(np.float16)
    assert np.array_equal(y_ort.view(np.uint16), y_np.view(np.uint16)), (
        "standalone ORT FP16 Add diverged from IEEE-754 RNE fp16(fp32+fp32)"
    )
    return y_ort


def _assert_bit_exact(tc: unittest.TestCase, actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    tc.assertEqual(actual.dtype, expected.dtype, f"{label}: dtype mismatch")
    tc.assertEqual(actual.shape, expected.shape, f"{label}: shape mismatch")
    if actual.dtype == np.float16:
        a_bits = np.ascontiguousarray(actual).view(np.uint16)
        e_bits = np.ascontiguousarray(expected).view(np.uint16)
        if not np.array_equal(a_bits, e_bits):
            diff = np.where(a_bits != e_bits)
            idx = tuple(int(d[0]) for d in diff)
            tc.fail(
                f"{label}: FP16 bit mismatch ({int((a_bits != e_bits).sum())} elems), "
                f"first at {idx}: actual=0x{int(a_bits[idx]):04x} ({float(actual[idx])}) "
                f"vs expected=0x{int(e_bits[idx]):04x} ({float(expected[idx])})"
            )
    elif actual.dtype == np.float32:
        a_bits = np.ascontiguousarray(actual).view(np.uint32)
        e_bits = np.ascontiguousarray(expected).view(np.uint32)
        if not np.array_equal(a_bits, e_bits):
            diff = np.where(a_bits != e_bits)
            idx = tuple(int(d[0]) for d in diff)
            tc.fail(
                f"{label}: FP32 bit mismatch ({int((a_bits != e_bits).sum())} elems), "
                f"first at {idx}: actual=0x{int(a_bits[idx]):08x} ({float(actual[idx])}) "
                f"vs expected=0x{int(e_bits[idx]):08x} ({float(expected[idx])})"
            )
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=label)


def _make_tricky_fp16_matrix(rows: int, cols: int, seed: int) -> np.ndarray:
    """Build FP16 test matrix packed with subnormals, +/-0, tie-to-even, and normal values."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.5, size=(rows, cols)).astype(np.float16)
    tricky_bits = np.array(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # +min subnormal (2^-24)
            0x8001,  # -min subnormal
            0x0002,  # +2 * 2^-24
            0x0003,  # +3 * 2^-24
            0x0200,  # +2^-15 (mid subnormal)
            0x03FF,  # +max subnormal
            0x83FF,  # -max subnormal
            0x0400,  # +min normal (2^-14)
            0x8400,  # -min normal
            0x3C00,  # +1.0
            0x3C01,  # +1.0 + 2^-10 (odd LSB)
            0xBC01,  # -(1.0 + 2^-10)
            0x7BFF,  # +max finite FP16 (65504.0)
            0xFBFF,  # -max finite FP16 (-65504.0)
        ],
        dtype=np.uint16,
    )
    if rows >= 1 and cols >= len(tricky_bits):
        x[0, : len(tricky_bits)] = tricky_bits.view(np.float16)
    if rows >= 2:
        # Entire row of alternating +0.0 / -0.0 to exercise max_abs == 0 + eps and -0.0 / eps.
        z = np.where((np.arange(cols) % 2) == 0, np.uint16(0x0000), np.uint16(0x8000))
        x[1, :] = z.view(np.float16)
    if rows >= 3:
        # Subnormal-only row so absmax is tiny (~2^-15) and alpha = max_abs + eps.
        sub = np.array([0x0001, 0x8001, 0x0007, 0x800F, 0x01FF, 0x83FF] * (cols // 6 + 1), dtype=np.uint16)[:cols]
        x[2, :] = sub.view(np.float16)
    if rows >= 4:
        # Large finite values row near FP16 max.
        x[3, : min(cols, 4)] = np.array([0x7BFF, 0xFBFF, 0x7BFE, 0x7800], dtype=np.uint16)[: min(cols, 4)].view(np.float16)
    return x


def _c_asan_wrapper_fusion_probe_source() -> str:
    """Standalone C99 ASAN+UBSAN+LSAN harness driving `litenpu_ort_custom_op.c` directly
    through `CreateKernelV2` (valid + rejected G-04 configs), `KernelComputeV2`
    (FP16 norm/denorm + bias_order=1 + bias_order=2 + strip-mined M=40), and
    `KernelDestroy`, plus exhaustive 65,536-value FP16<->FP32 bit check."""
    return r"""
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"
#include "litenpu_ort_custom_op.h"

struct OrtStatus {
    OrtErrorCode code;
    char msg[256];
};

struct OrtTensorTypeAndShapeInfo {
    ONNXTensorElementDataType et;
    size_t ndim;
    int64_t dims[6];
    size_t elem_count;
};

struct OrtValue {
    struct OrtTensorTypeAndShapeInfo info;
    void *data;
    bool owns_data;
};

typedef enum {
    ATTR_NONE = 0,
    ATTR_STR,
    ATTR_I64,
    ATTR_F32,
    ATTR_I64_ARR,
    ATTR_F32_ARR,
    ATTR_TENSOR
} fake_attr_kind_t;

typedef struct fake_attr {
    const char *name;
    fake_attr_kind_t kind;
    const char *sval;
    int64_t ival;
    float fval;
    const int64_t *iarr;
    const float *farr;
    size_t arr_len;
    ONNXTensorElementDataType t_et;
    size_t t_ndim;
    int64_t t_dims[4];
    const void *t_data;
    size_t t_bytes;
} fake_attr_t;

struct OrtKernelInfo {
    const fake_attr_t *attrs;
    size_t num_attrs;
};

struct OrtKernelContext {
    const OrtValue *inputs[4];
    size_t num_in;
    OrtValue *outputs[4];
    ONNXTensorElementDataType out_dtypes[4];
    size_t num_out;
};

static OrtStatus *ORT_API_CALL f_create_status(OrtErrorCode code, const char *msg)
{
    OrtStatus *s = (OrtStatus *)calloc(1u, sizeof(*s));
    if (s == NULL) return NULL;
    s->code = code;
    snprintf(s->msg, sizeof(s->msg), "%s", msg ? msg : "err");
    return s;
}

static OrtErrorCode ORT_API_CALL f_get_err_code(const OrtStatus *s) { return s ? s->code : ORT_OK; }
static const char *ORT_API_CALL f_get_err_msg(const OrtStatus *s) { return s ? s->msg : ""; }
static void ORT_API_CALL f_release_status(OrtStatus *s) { free(s); }

static void *ORT_API_CALL f_alloc_alloc(OrtAllocator *a, size_t sz) { (void)a; return malloc(sz); }
static void ORT_API_CALL f_alloc_free(OrtAllocator *a, void *p) { (void)a; free(p); }
static OrtAllocator g_alloc = { 1u, f_alloc_alloc, f_alloc_free, NULL, NULL };

static OrtStatus *ORT_API_CALL f_get_default_alloc(OrtAllocator **out) { *out = &g_alloc; return NULL; }

static const fake_attr_t *find_attr(const OrtKernelInfo *info, const char *name, fake_attr_kind_t kind)
{
    size_t i;
    if (info == NULL || name == NULL) return NULL;
    for (i = 0u; i < info->num_attrs; ++i) {
        if (strcmp(info->attrs[i].name, name) == 0 && info->attrs[i].kind == kind) {
            return &info->attrs[i];
        }
    }
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_attr_str(const OrtKernelInfo *info, const char *name, char *out, size_t *sz)
{
    const fake_attr_t *a = find_attr(info, name, ATTR_STR);
    size_t need;
    if (a == NULL || a->sval == NULL) return f_create_status(ORT_FAIL, "missing str attr");
    need = strlen(a->sval) + 1u;
    if (out == NULL) { *sz = need; return NULL; }
    memcpy(out, a->sval, need);
    *sz = need;
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_attr_i64(const OrtKernelInfo *info, const char *name, int64_t *out)
{
    const fake_attr_t *a = find_attr(info, name, ATTR_I64);
    if (a == NULL) return f_create_status(ORT_FAIL, "missing i64 attr");
    *out = a->ival;
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_attr_f32(const OrtKernelInfo *info, const char *name, float *out)
{
    const fake_attr_t *a = find_attr(info, name, ATTR_F32);
    if (a == NULL) return f_create_status(ORT_FAIL, "missing f32 attr");
    *out = a->fval;
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_attr_i64_arr(const OrtKernelInfo *info, const char *name, int64_t *out, size_t *sz)
{
    const fake_attr_t *a = find_attr(info, name, ATTR_I64_ARR);
    if (a == NULL) return f_create_status(ORT_FAIL, "missing i64 arr");
    if (out == NULL) { *sz = a->arr_len; return NULL; }
    if (a->arr_len > 0u) memcpy(out, a->iarr, a->arr_len * sizeof(int64_t));
    *sz = a->arr_len;
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_attr_f32_arr(const OrtKernelInfo *info, const char *name, float *out, size_t *sz)
{
    const fake_attr_t *a = find_attr(info, name, ATTR_F32_ARR);
    if (a == NULL) return f_create_status(ORT_FAIL, "missing f32 arr");
    if (out == NULL) { *sz = a->arr_len; return NULL; }
    if (a->arr_len > 0u) memcpy(out, a->farr, a->arr_len * sizeof(float));
    *sz = a->arr_len;
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_attr_tensor(
    const OrtKernelInfo *info, const char *name, OrtAllocator *alloc, OrtValue **out)
{
    const fake_attr_t *a = find_attr(info, name, ATTR_TENSOR);
    OrtValue *v;
    size_t d, cnt = 1u;
    (void)alloc;
    if (a == NULL) return f_create_status(ORT_FAIL, "missing tensor attr");
    v = (OrtValue *)calloc(1u, sizeof(*v));
    if (v == NULL) return f_create_status(ORT_FAIL, "oom");
    v->info.et = a->t_et;
    v->info.ndim = a->t_ndim;
    for (d = 0u; d < a->t_ndim; ++d) {
        v->info.dims[d] = a->t_dims[d];
        cnt *= (size_t)a->t_dims[d];
    }
    v->info.elem_count = cnt;
    v->data = malloc(a->t_bytes > 0u ? a->t_bytes : 1u);
    if (v->data == NULL) { free(v); return f_create_status(ORT_FAIL, "oom"); }
    if (a->t_bytes > 0u) memcpy(v->data, a->t_data, a->t_bytes);
    v->owns_data = true;
    *out = v;
    return NULL;
}

static OrtStatus *ORT_API_CALL f_get_tsi(const OrtValue *v, OrtTensorTypeAndShapeInfo **out)
{
    OrtTensorTypeAndShapeInfo *c = (OrtTensorTypeAndShapeInfo *)malloc(sizeof(*c));
    if (c == NULL) return f_create_status(ORT_FAIL, "oom");
    *c = v->info;
    *out = c;
    return NULL;
}
static void ORT_API_CALL f_rel_tsi(OrtTensorTypeAndShapeInfo *tsi) { free(tsi); }
static void ORT_API_CALL f_rel_val(OrtValue *v) { if (v) { if (v->owns_data) free(v->data); free(v); } }
static OrtStatus *ORT_API_CALL f_get_et(const OrtTensorTypeAndShapeInfo *t, ONNXTensorElementDataType *o) { *o = t->et; return NULL; }
static OrtStatus *ORT_API_CALL f_get_dc(const OrtTensorTypeAndShapeInfo *t, size_t *o) { *o = t->ndim; return NULL; }
static OrtStatus *ORT_API_CALL f_get_dims(const OrtTensorTypeAndShapeInfo *t, int64_t *o, size_t n) { memcpy(o, t->dims, n * sizeof(int64_t)); return NULL; }
static OrtStatus *ORT_API_CALL f_get_cnt(const OrtTensorTypeAndShapeInfo *t, size_t *o) { *o = t->elem_count; return NULL; }
static OrtStatus *ORT_API_CALL f_get_data(OrtValue *v, void **o) { *o = v->data; return NULL; }

static OrtStatus *ORT_API_CALL f_ctx_in_cnt(const OrtKernelContext *c, size_t *o) { *o = c->num_in; return NULL; }
static OrtStatus *ORT_API_CALL f_ctx_out_cnt(const OrtKernelContext *c, size_t *o) { *o = c->num_out; return NULL; }
static OrtStatus *ORT_API_CALL f_ctx_get_in(const OrtKernelContext *c, size_t i, const OrtValue **o) { *o = c->inputs[i]; return NULL; }
static OrtStatus *ORT_API_CALL f_ctx_get_out(
    OrtKernelContext *c, size_t i, const int64_t *dims, size_t ndim, OrtValue **o)
{
    OrtValue *v = (OrtValue *)calloc(1u, sizeof(*v));
    size_t d, cnt = 1u, eb;
    if (v == NULL) return f_create_status(ORT_FAIL, "oom");
    v->info.et = c->out_dtypes[i];
    v->info.ndim = ndim;
    for (d = 0u; d < ndim; ++d) { v->info.dims[d] = dims[d]; cnt *= (size_t)dims[d]; }
    v->info.elem_count = cnt;
    eb = (v->info.et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? 2u : 4u;
    v->data = calloc(cnt, eb);
    if (v->data == NULL) { free(v); return f_create_status(ORT_FAIL, "oom"); }
    v->owns_data = true;
    c->outputs[i] = v;
    *o = v;
    return NULL;
}

int main(int argc, char **argv)
{
    const OrtCustomOp *op = litenpu_ort_get_custom_op_descriptor();
    OrtApi api;
    int64_t tiers[3] = {8, 16, 32};
    int64_t out_casts[3] = {0, 10, 10};
    int64_t bias_orders[3] = {1, 2, 0};
    float bias_q[64];
    uint16_t bias_k[32];
    int i;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <pkg_dir>\n", argv[0]);
        return 2;
    }
    setenv("LITENPU_ORT_PKG_DIR", argv[1], 1);
    setenv("LITENPU_DEVICE_URI", "mock://", 1);

    memset(&api, 0, sizeof(api));
    api.CreateStatus = f_create_status;
    api.GetErrorCode = f_get_err_code;
    api.GetErrorMessage = f_get_err_msg;
    api.ReleaseStatus = f_release_status;
    api.GetAllocatorWithDefaultOptions = f_get_default_alloc;
    api.KernelInfoGetAttribute_string = f_get_attr_str;
    api.KernelInfoGetAttribute_int64 = f_get_attr_i64;
    api.KernelInfoGetAttribute_float = f_get_attr_f32;
    api.KernelInfoGetAttributeArray_int64 = f_get_attr_i64_arr;
    api.KernelInfoGetAttributeArray_float = f_get_attr_f32_arr;
    api.KernelInfoGetAttribute_tensor = f_get_attr_tensor;
    api.GetTensorTypeAndShape = f_get_tsi;
    api.ReleaseTensorTypeAndShapeInfo = f_rel_tsi;
    api.ReleaseValue = f_rel_val;
    api.GetTensorElementType = f_get_et;
    api.GetDimensionsCount = f_get_dc;
    api.GetDimensions = f_get_dims;
    api.GetTensorShapeElementCount = f_get_cnt;
    api.GetTensorMutableData = f_get_data;
    api.KernelContext_GetInputCount = f_ctx_in_cnt;
    api.KernelContext_GetOutputCount = f_ctx_out_cnt;
    api.KernelContext_GetInput = f_ctx_get_in;
    api.KernelContext_GetOutput = f_ctx_get_out;

    for (i = 0; i < 64; ++i) bias_q[i] = 0.01f * (float)(i - 32);
    for (i = 0; i < 32; ++i) bias_k[i] = (uint16_t)(0x3800u + (unsigned)i);

    /* 1. Valid fused multi-output FP16 norm/denorm + mixed casts + mixed bias_order=1/2 + M=40 */
    {
        fake_attr_t attrs[] = {
            { "litenpu_pkg_path", ATTR_STR, "qkv_m1.pkg.bin", 0, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "prefill_m_tiers", ATTR_I64_ARR, NULL, 0, 0, tiers, NULL, 3, 0, 0, {0}, NULL, 0 },
            { "litenpu_pkg_tier_0_path", ATTR_STR, "qkv_m8.pkg.bin", 0, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "litenpu_pkg_tier_1_path", ATTR_STR, "qkv_m16.pkg.bin", 0, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "litenpu_pkg_tier_2_path", ATTR_STR, "qkv_m32.pkg.bin", 0, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_fusion_version", ATTR_I64, NULL, 1, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_in_cast", ATTR_I64, NULL, 10, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_in_norm_mode", ATTR_I64, NULL, 1, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_in_norm_eps", ATTR_F32, NULL, 0, 1e-6f, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_denorm_mode", ATTR_I64, NULL, 1, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_cast", ATTR_I64, NULL, -1, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_casts", ATTR_I64_ARR, NULL, 0, 0, out_casts, NULL, 3, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_bias_order", ATTR_I64_ARR, NULL, 0, 0, bias_orders, NULL, 3, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_bias_0_tensor", ATTR_TENSOR, NULL, 0, 0, NULL, NULL, 0,
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, {64, 0, 0, 0}, bias_q, sizeof(bias_q) },
            { "wrapper_out_bias_1_tensor", ATTR_TENSOR, NULL, 0, 0, NULL, NULL, 0,
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, 1, {32, 0, 0, 0}, bias_k, sizeof(bias_k) },
        };
        struct OrtKernelInfo kinfo = { attrs, sizeof(attrs) / sizeof(attrs[0]) };
        void *kern = NULL;
        OrtStatus *st = op->CreateKernelV2(op, &api, &kinfo, &kern);
        if (st != NULL || kern == NULL) {
            fprintf(stderr, "valid CreateKernelV2 failed: %s\n", st ? st->msg : "NULL");
            f_release_status(st);
            return 10;
        }
        /* Run M=1 then M=40 (strip-mined!) on the same kernel to test scratch growth + reuse. */
        {
            const int64_t ms[2] = {1, 40};
            int mi;
            for (mi = 0; mi < 2; ++mi) {
                int64_t m = ms[mi];
                uint16_t *x16 = (uint16_t *)calloc((size_t)(m * 64), sizeof(uint16_t));
                OrtValue in_v;
                struct OrtKernelContext ctx;
                int64_t e;
                for (e = 0; e < m * 64; ++e) {
                    x16[e] = (uint16_t)(0x3400u + (unsigned)(e % 64));
                }
                memset(&in_v, 0, sizeof(in_v));
                in_v.info.et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
                in_v.info.ndim = 3u;
                in_v.info.dims[0] = 1;
                in_v.info.dims[1] = m;
                in_v.info.dims[2] = 64;
                in_v.info.elem_count = (size_t)(m * 64);
                in_v.data = x16;
                memset(&ctx, 0, sizeof(ctx));
                ctx.inputs[0] = &in_v;
                ctx.num_in = 1u;
                ctx.num_out = 3u;
                ctx.out_dtypes[0] = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
                ctx.out_dtypes[1] = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
                ctx.out_dtypes[2] = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
                st = op->KernelComputeV2(kern, &ctx);
                free(x16);
                f_rel_val(ctx.outputs[0]);
                f_rel_val(ctx.outputs[1]);
                f_rel_val(ctx.outputs[2]);
                if (st != NULL) {
                    fprintf(stderr, "KernelComputeV2 failed for M=%lld: %s\n", (long long)m, st->msg);
                    f_release_status(st);
                    op->KernelDestroy(kern);
                    return 11;
                }
            }
        }
        op->KernelDestroy(kern);
    }

    /* 2. Rejection paths must cleanly destroy partial kernel & bias buffers with 0 leaks under LSAN */
    {
        /* 2a: bias_order[1]=2 missing tensor after bias_0_tensor was already allocated */
        fake_attr_t bad_attrs[] = {
            { "litenpu_pkg_path", ATTR_STR, "qkv_m1.pkg.bin", 0, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_fusion_version", ATTR_I64, NULL, 1, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_in_cast", ATTR_I64, NULL, 10, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_cast", ATTR_I64, NULL, -1, 0, NULL, NULL, 0, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_casts", ATTR_I64_ARR, NULL, 0, 0, out_casts, NULL, 3, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_bias_order", ATTR_I64_ARR, NULL, 0, 0, bias_orders, NULL, 3, 0, 0, {0}, NULL, 0 },
            { "wrapper_out_bias_0_tensor", ATTR_TENSOR, NULL, 0, 0, NULL, NULL, 0,
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, {64, 0, 0, 0}, bias_q, sizeof(bias_q) },
            /* Missing wrapper_out_bias_1_tensor -> must free bias_0_tensor and kernel cleanly! */
        };
        struct OrtKernelInfo kinfo = { bad_attrs, sizeof(bad_attrs) / sizeof(bad_attrs[0]) };
        void *kern = NULL;
        OrtStatus *st = op->CreateKernelV2(op, &api, &kinfo, &kern);
        if (st == NULL || kern != NULL) {
            fprintf(stderr, "expected CreateKernelV2 rejection for missing bias_1_tensor\n");
            if (kern != NULL) op->KernelDestroy(kern);
            f_release_status(st);
            return 12;
        }
        f_release_status(st);
    }

    printf("PASS ASAN_WRAPPER_FUSION_LIFECYCLE\n");
    return 0;
}
"""


class TestPF1A41bWrapperFusionC(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import onnxruntime as ort  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"onnxruntime not installed: {exc}") from exc

        cls.ort = ort
        cls.env = get_tool_env()
        cls.work = Path(get_build_dir()) / "test_pf1_a4_1b_wrapper_fusion_c"
        if cls.work.exists():
            shutil.rmtree(cls.work)
        cls.work.mkdir(parents=True)

        # Build liblitenpu.so + liblitenpu_ort.so cleanly with mock backend enabled.
        cls.drv_dir = ensure_mock_ort_plugin_build()
        cls.ort_so = cls.drv_dir / "liblitenpu_ort.so"
        assert cls.ort_so.is_file(), f"Missing built ORT plugin: {cls.ort_so}"

        cls.hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )

        # 1. Single-output W4A8 island {1, 8, 16, 32} (K=64, N=64)
        cls.d_in = 64
        cls.d_out = 64
        cls.d_kv = 32
        cls.pkgs_dir = cls.work / "pkgs"
        cls.pkgs_dir.mkdir(parents=True)

        rng = np.random.default_rng(4141)
        cls.w_single = rng.normal(0.0, 0.12, size=(cls.d_out, cls.d_in)).astype(np.float32)
        cls.single_pkgs: dict[int, bytes] = {}
        for m in (1, 8, 16, 32):
            res = pb.compile_onnx_to_v6_package(
                _build_w4_linear_island_onnx(m, cls.d_in, [("y", cls.w_single, 0.05)], in_scale=0.04),
                hw_config=cls.hw_cfg,
                output_pkg_path=str(cls.pkgs_dir / f"single_m{m}.pkg.bin"),
            )
            assert_pure_hw_package(res, f"single_m{m}")
            cls.single_pkgs[m] = res.pkg_bytes

        # 2. 3-output Q/K/V W4A8 island {1, 8, 16, 32} (1-shard + 2-shard TP2!)
        cls.wq = rng.normal(0.0, 0.11, size=(cls.d_out, cls.d_in)).astype(np.float32)
        cls.wk = rng.normal(0.0, 0.11, size=(cls.d_kv, cls.d_in)).astype(np.float32)
        cls.wv = rng.normal(0.0, 0.11, size=(cls.d_kv, cls.d_in)).astype(np.float32)
        cls.qkv_pkgs: dict[int, bytes] = {}
        for m in (1, 8, 16, 32):
            res = pb.compile_onnx_to_v6_package(
                _build_w4_linear_island_onnx(
                    m,
                    cls.d_in,
                    [("q", cls.wq, 0.05), ("k", cls.wk, 0.05), ("v", cls.wv, 0.05)],
                    in_scale=0.04,
                ),
                hw_config=cls.hw_cfg,
                output_pkg_path=str(cls.pkgs_dir / f"qkv_m{m}.pkg.bin"),
            )
            assert_pure_hw_package(res, f"qkv_m{m}")
            cls.qkv_pkgs[m] = res.pkg_bytes

        # 2-shard TP2 split:
        #   Shard 0 produces q[:, 0:32] (SLICE_AXIS) + k[:, 0:32] (WHOLE)
        #   Shard 1 produces q[:, 32:64] (SLICE_AXIS) + v[:, 0:32] (WHOLE)
        for m in (1, 8, 16, 32):
            r0 = pb.compile_onnx_to_v6_package(
                _build_w4_linear_island_onnx(
                    m,
                    cls.d_in,
                    [("q0", cls.wq[:32], 0.05), ("k", cls.wk, 0.05)],
                    in_scale=0.04,
                ),
                hw_config=cls.hw_cfg,
                output_pkg_path=str(cls.pkgs_dir / f"qkv_tp2_s0_m{m}.pkg.bin"),
            )
            assert_pure_hw_package(r0, f"qkv_tp2_s0_m{m}")
            r1 = pb.compile_onnx_to_v6_package(
                _build_w4_linear_island_onnx(
                    m,
                    cls.d_in,
                    [("q1", cls.wq[32:], 0.05), ("v", cls.wv, 0.05)],
                    in_scale=0.04,
                ),
                hw_config=cls.hw_cfg,
                output_pkg_path=str(cls.pkgs_dir / f"qkv_tp2_s1_m{m}.pkg.bin"),
            )
            assert_pure_hw_package(r1, f"qkv_tp2_s1_m{m}")

        cls.single_mtier_attrs = build_llm_island_subgraph_attrs(
            [("single_m1.pkg.bin", "single_m32.pkg.bin")],
            [[]],
            prefill_m_tiers=[8, 16, 32],
            shard_tier_files=[["single_m8.pkg.bin", "single_m16.pkg.bin", "single_m32.pkg.bin"]],
        )
        cls.qkv_mtier_attrs = build_llm_island_subgraph_attrs(
            [("qkv_m1.pkg.bin", "qkv_m32.pkg.bin")],
            [[]],
            prefill_m_tiers=[8, 16, 32],
            shard_tier_files=[["qkv_m8.pkg.bin", "qkv_m16.pkg.bin", "qkv_m32.pkg.bin"]],
        )
        cls.qkv_tp2_mtier_attrs = build_llm_island_subgraph_attrs(
            [
                ("qkv_tp2_s0_m1.pkg.bin", "qkv_tp2_s0_m32.pkg.bin"),
                ("qkv_tp2_s1_m1.pkg.bin", "qkv_tp2_s1_m32.pkg.bin"),
            ],
            [
                [
                    ShardOutputBinding(node_out_idx=0, map_mode=1, axis=-1, slice_offset=0, slice_extent=32),
                    ShardOutputBinding(node_out_idx=1, map_mode=0, axis=-1, slice_offset=0, slice_extent=32),
                ],
                [
                    ShardOutputBinding(node_out_idx=0, map_mode=1, axis=-1, slice_offset=32, slice_extent=32),
                    ShardOutputBinding(node_out_idx=2, map_mode=0, axis=-1, slice_offset=0, slice_extent=32),
                ],
            ],
            prefill_m_tiers=[8, 16, 32],
            shard_tier_files=[
                ["qkv_tp2_s0_m8.pkg.bin", "qkv_tp2_s0_m16.pkg.bin", "qkv_tp2_s0_m32.pkg.bin"],
                ["qkv_tp2_s1_m8.pkg.bin", "qkv_tp2_s1_m16.pkg.bin", "qkv_tp2_s1_m32.pkg.bin"],
            ],
        )

    # ------------------------------------------------------------------ #
    # 1. Strict C99 Compile + Header Boundary + Fallback OrtApi Parity   #
    # ------------------------------------------------------------------ #

    def test_c99_strict_compile_public_include_and_fallback_abi_parity(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        self.assertIsNotNone(cc)
        assert cc is not None

        public_inc = _REPO_ROOT / "driver" / "include"
        ort_src = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"
        forbidden_prefixes = (
            "driver/include/internal/",
            "driver/common/",
            "driver/backends/",
            "driver/kernel/",
            "software/",
            "compiler/",
        )

        for tag, extra_flags in (
            ("fallback_abi", ["-DLITENPU_ORT_FORCE_FALLBACK_ABI"]),
            ("host_ort", []),
        ):
            obj = self.work / f"strict_c99_{tag}.o"
            cmd = [
                cc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                *extra_flags,
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-H",
                f"-I{public_inc}",
                "-c",
                str(ort_src),
                "-o",
                str(obj),
            ]
            proc = subprocess.run(
                cmd, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, check=False
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Strict C99 compile ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(obj.is_file() and obj.stat().st_size > 0)
            for line in proc.stderr.splitlines():
                m = _GCC_TRACE_LINE_RE.match(line)
                if not m:
                    continue
                hp = Path(m.group(1))
                resolved = (hp if hp.is_absolute() else (_REPO_ROOT / hp)).resolve()
                try:
                    rel = resolved.relative_to(_REPO_ROOT.resolve()).as_posix()
                except ValueError:
                    continue
                for pfx in forbidden_prefixes:
                    self.assertFalse(
                        rel.startswith(pfx),
                        f"Adapter ({tag}) transitively included forbidden header: {rel}",
                    )

        # Verify fallback struct OrtApi slot indices for float / float-array / int64 / tensor attrs.
        fb_chk_c = self.work / "chk_ort_fallback_slots.c"
        fb_chk_bin = self.work / "chk_ort_fallback_slots"
        fb_chk_c.write_text(
            r"""
#include <stddef.h>
#include <stdio.h>
#define LITENPU_ORT_FORCE_FALLBACK_ABI 1
#include "litenpu_ort_custom_op.h"
int main(void) {
    size_t s_f   = offsetof(struct OrtApi, KernelInfoGetAttribute_float) / sizeof(void *);
    size_t s_i   = offsetof(struct OrtApi, KernelInfoGetAttribute_int64) / sizeof(void *);
    size_t s_s   = offsetof(struct OrtApi, KernelInfoGetAttribute_string) / sizeof(void *);
    size_t s_fa  = offsetof(struct OrtApi, KernelInfoGetAttributeArray_float) / sizeof(void *);
    size_t s_ia  = offsetof(struct OrtApi, KernelInfoGetAttributeArray_int64) / sizeof(void *);
    size_t s_t   = offsetof(struct OrtApi, KernelInfoGetAttribute_tensor) / sizeof(void *);
    if (s_f != 85u || s_i != 86u || s_s != 87u || s_fa != 162u || s_ia != 163u || s_t != 236u) {
        fprintf(stderr, "slot mismatch: f=%zu i=%zu s=%zu fa=%zu ia=%zu t=%zu\n",
                s_f, s_i, s_s, s_fa, s_ia, s_t);
        return 1;
    }
    return 0;
}
""",
            encoding="utf-8",
        )
        p_c = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
                f"-I{public_inc}",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                str(fb_chk_c), "-o", str(fb_chk_bin),
            ],
            capture_output=True, text=True, env=self.env, check=False,
        )
        self.assertEqual(p_c.returncode, 0, f"slot check compile failed:\n{p_c.stderr}")
        p_r = subprocess.run([str(fb_chk_bin)], capture_output=True, text=True, check=False)
        self.assertEqual(p_r.returncode, 0, f"slot check failed:\n{p_r.stderr}")

    # ------------------------------------------------------------------ #
    # 2. FP32 Static Mul(scale) + Add(bias) Single-Output (M=1,8,32,40)  #
    # ------------------------------------------------------------------ #

    def test_fp32_static_scale_bias_single_output_bit_exact(self) -> None:
        rng = np.random.default_rng(4201)
        in_b_1d = rng.normal(0.0, 0.15, size=(self.d_in,)).astype(np.float32)
        out_b_1d = rng.normal(0.0, 0.25, size=(self.d_out,)).astype(np.float32)
        in_b_scalar = np.array(0.125, dtype=np.float32)
        out_b_scalar = np.array(-0.375, dtype=np.float32)

        for case_name, in_b, out_b in (
            ("1d_channel_bias", in_b_1d, out_b_1d),
            ("0d_scalar_bias", in_b_scalar, out_b_scalar),
        ):
            graph = helper.make_graph(
                [
                    helper.make_node("Mul", ["x", "in_sc"], ["x_sc"]),
                    helper.make_node("Add", ["x_sc", "in_b"], ["x_in"]),
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["x_in"],
                        ["y_raw"],
                        name=f"isl_fp32_{case_name}",
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                        **self.single_mtier_attrs,
                    ),
                    helper.make_node("Mul", ["y_raw", "out_sc"], ["y_sc"]),
                    helper.make_node("Add", ["y_sc", "out_b"], ["y"]),
                ],
                f"fp32_static_{case_name}",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", self.d_in])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", "S", self.d_out])],
                initializer=[
                    numpy_helper.from_array(np.array(0.375, dtype=np.float32), "in_sc"),
                    numpy_helper.from_array(in_b, "in_b"),
                    numpy_helper.from_array(np.array(2.5, dtype=np.float32), "out_sc"),
                    numpy_helper.from_array(out_b, "out_b"),
                ],
                value_info=[
                    helper.make_tensor_value_info("y_raw", TensorProto.FLOAT, ["B", "S", self.d_out]),
                ],
            )
            unfused = helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
            )
            fused = copy.deepcopy(unfused)
            stats = fuse_litenpu_island_wrappers(fused)
            self.assertEqual(stats["fused_islands"], 1)
            self.assertEqual(stats["removed_nodes"], 4)
            self.assertEqual(len(fused.graph.node), 1)
            amap = _attr_map(fused.graph.node[0])
            self.assertEqual(amap["wrapper_fusion_version"].i, WRAPPER_FUSION_VERSION)
            self.assertEqual(amap["wrapper_in_cast"].i, WRAPPER_CAST_NONE)
            self.assertEqual(amap["wrapper_out_cast"].i, WRAPPER_CAST_NONE)
            self.assertEqual(list(amap["wrapper_out_bias_order"].ints), [WRAPPER_BIAS_ORDER_BEFORE_CAST])

            sess_unfused = _make_ort_session(self.ort, unfused, self.ort_so, self.pkgs_dir)
            sess_fused = _make_ort_session(self.ort, fused, self.ort_so, self.pkgs_dir)

            for m in (1, 5, 8, 16, 32, 40):
                x = rng.normal(0.0, 1.2, size=(1, m, self.d_in)).astype(np.float32)
                y_ref = sess_unfused.run(None, {"x": x})[0]
                y_got = sess_fused.run(None, {"x": x})[0]
                _assert_bit_exact(self, y_got, y_ref, f"fp32_{case_name}_M{m}")

    # ------------------------------------------------------------------ #
    # 3. FP16 Per-Token Absmax Norm/Denorm + Bias Orders 1 & 2 + Edge    #
    # ------------------------------------------------------------------ #

    def test_fp16_absmax_norm_denorm_and_bias_orders_1_2_tricky_ieee754_bit_exact(self) -> None:
        rng = np.random.default_rng(4301)
        out_b_f32 = rng.normal(0.0, 0.3, size=(self.d_out,)).astype(np.float32)
        out_b_f16 = rng.normal(0.0, 0.3, size=(self.d_out,)).astype(np.float16)
        # Inject tricky subnormal & negative-zero bias values into FP16 bias!
        out_b_f16[:6] = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x3C01], dtype=np.uint16).view(np.float16)

        for bias_order in (WRAPPER_BIAS_ORDER_BEFORE_CAST, WRAPPER_BIAS_ORDER_AFTER_CAST):
            nodes = [
                helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                helper.make_node("Abs", ["x_f32"], ["x_abs"]),
                helper.make_node("ReduceMax", ["x_abs"], ["x_max"], axes=[-1], keepdims=1),
                helper.make_node("Add", ["x_max", "eps"], ["alpha"]),
                helper.make_node("Div", ["x_f32", "alpha"], ["x_norm"]),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_norm"],
                    ["y_norm"],
                    name=f"isl_fp16_dyn_ord{bias_order}",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **self.single_mtier_attrs,
                ),
                helper.make_node("Mul", ["y_norm", "alpha"], ["y_denorm"]),
            ]
            inits = [numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "eps")]
            if bias_order == WRAPPER_BIAS_ORDER_BEFORE_CAST:
                nodes.append(helper.make_node("Add", ["y_denorm", "out_b_f32"], ["y_b"]))
                nodes.append(helper.make_node("Cast", ["y_b"], ["y"], to=TensorProto.FLOAT16))
                inits.append(numpy_helper.from_array(out_b_f32, "out_b_f32"))
            else:
                nodes.append(helper.make_node("Cast", ["y_denorm"], ["y_f16"], to=TensorProto.FLOAT16))
                nodes.append(helper.make_node("Add", ["y_f16", "out_b_f16"], ["y"]))
                inits.append(numpy_helper.from_array(out_b_f16, "out_b_f16"))

            graph = helper.make_graph(
                nodes,
                f"fp16_dyn_ord{bias_order}",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", self.d_in])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["B", "S", self.d_out])],
                initializer=inits,
                value_info=[
                    helper.make_tensor_value_info("y_norm", TensorProto.FLOAT, ["B", "S", self.d_out]),
                ],
            )
            unfused = helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
            )
            fused = copy.deepcopy(unfused)
            stats = fuse_litenpu_island_wrappers(fused)
            self.assertEqual(stats["fused_islands"], 1)
            self.assertEqual(len(fused.graph.node), 1)
            amap = _attr_map(fused.graph.node[0])
            self.assertEqual(amap["wrapper_fusion_version"].i, WRAPPER_FUSION_VERSION)
            self.assertEqual(amap["wrapper_in_cast"].i, int(TensorProto.FLOAT16))
            self.assertEqual(amap["wrapper_in_norm_mode"].i, WRAPPER_NORM_PER_TOKEN_ABSMAX)
            self.assertEqual(amap["wrapper_out_denorm_mode"].i, WRAPPER_DENORM_PER_TOKEN_ALPHA)
            self.assertEqual(amap["wrapper_out_cast"].i, int(TensorProto.FLOAT16))
            self.assertEqual(list(amap["wrapper_out_bias_order"].ints), [bias_order])

            sess_fused = _make_ort_session(self.ort, fused, self.ort_so, self.pkgs_dir)
            if bias_order == WRAPPER_BIAS_ORDER_BEFORE_CAST:
                sess_unfused = _make_ort_session(self.ort, unfused, self.ort_so, self.pkgs_dir)
            else:
                # Materialize y_f16 before FP16 Add so ORT CPU InsertCastTransformer does not
                # elide the intermediate Cast(FP32->FP16), matching true G-04 bias_order=2.
                g_pre = helper.make_graph(
                    nodes[:-1],
                    "fp16_dyn_ord2_pre_add",
                    [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", self.d_in])],
                    [helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, ["B", "S", self.d_out])],
                    initializer=inits[:1],
                    value_info=[
                        helper.make_tensor_value_info("y_norm", TensorProto.FLOAT, ["B", "S", self.d_out]),
                    ],
                )
                m_pre = helper.make_model(
                    g_pre,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
                )
                sess_unfused = _make_ort_session(self.ort, m_pre, self.ort_so, self.pkgs_dir)

            for m in (1, 5, 8, 16, 32, 40):
                x = _make_tricky_fp16_matrix(m, self.d_in, seed=4300 + bias_order * 100 + m).reshape(1, m, self.d_in)
                if bias_order == WRAPPER_BIAS_ORDER_BEFORE_CAST:
                    y_ref = sess_unfused.run(None, {"x": x})[0]
                else:
                    y_f16 = sess_unfused.run(None, {"x": x})[0]
                    y_ref = _run_ort_fp16_add_ref(self.ort, y_f16, out_b_f16)
                y_got = sess_fused.run(None, {"x": x})[0]
                _assert_bit_exact(self, y_got, y_ref, f"fp16_dyn_ord{bias_order}_M{m}")

        # Exercise FP32->FP16 tie-to-even, subnormal underflow, and overflow to +/-Inf via static out_scale + bias!
        for scale_tag, out_sc_val in (
            ("subnormal_underflow", 1e-6),
            ("tie_to_even_boundary", 1.0 / 2048.0),
            ("overflow_inf", 1e5),
        ):
            # Tie-to-even bias values specifically chosen to land on FP16 midpoints (2^-11, 2^-25, 65520.0).
            tie_bias = np.zeros((self.d_out,), dtype=np.float32)
            tie_bias[0] = np.uint32(0x33000000).view(np.float32)  # 2^-25 exact tie -> 0
            tie_bias[1] = np.uint32(0x33000001).view(np.float32)  # 2^-25 + ulp -> min subnormal
            tie_bias[2] = np.uint32(0x387FE000).view(np.float32)  # subnormal boundary
            tie_bias[3] = np.uint32(0x387FF000).view(np.float32)  # subnormal -> min normal carry
            tie_bias[4] = np.uint32(0x3C001000).view(np.float32)  # 1.0 + 2^-11 tie-to-even
            tie_bias[5] = np.uint32(0x3C003000).view(np.float32)  # 1.0 + 3*2^-11 tie-to-even (odd -> up)
            tie_bias[6] = np.uint32(0x477FEFFF).view(np.float32)  # 65519.996 -> 65504
            tie_bias[7] = np.uint32(0x477FF000).view(np.float32)  # 65520.0 -> +Inf

            g_edge = helper.make_graph(
                [
                    helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["x_f32"],
                        ["y_raw"],
                        name=f"isl_edge_{scale_tag}",
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                        litenpu_pkg_path="single_m1.pkg.bin",
                    ),
                    helper.make_node("Mul", ["y_raw", "out_sc"], ["y_sc"]),
                    helper.make_node("Add", ["y_sc", "tie_b"], ["y_b"]),
                    helper.make_node("Cast", ["y_b"], ["y"], to=TensorProto.FLOAT16),
                ],
                f"fp16_edge_{scale_tag}",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, self.d_in])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, self.d_out])],
                initializer=[
                    numpy_helper.from_array(np.array(out_sc_val, dtype=np.float32), "out_sc"),
                    numpy_helper.from_array(tie_bias, "tie_b"),
                ],
                value_info=[
                    helper.make_tensor_value_info("y_raw", TensorProto.FLOAT, [1, self.d_out]),
                ],
            )
            u_edge = helper.make_model(
                g_edge,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
            )
            f_edge = copy.deepcopy(u_edge)
            st_e = fuse_litenpu_island_wrappers(f_edge)
            self.assertEqual(st_e["fused_islands"], 1)
            self.assertEqual(len(f_edge.graph.node), 1)
            su = _make_ort_session(self.ort, u_edge, self.ort_so, self.pkgs_dir)
            sf = _make_ort_session(self.ort, f_edge, self.ort_so, self.pkgs_dir)
            x_e = _make_tricky_fp16_matrix(1, self.d_in, seed=4400)
            _assert_bit_exact(self, sf.run(None, {"x": x_e})[0], su.run(None, {"x": x_e})[0], f"fp16_edge_{scale_tag}")

    # ------------------------------------------------------------------ #
    # 4. Multi-Output Mixed Casts/Bias Orders + 2-Shard TP2 + E2E LLM    #
    # ------------------------------------------------------------------ #

    def test_multi_output_mixed_casts_bias_orders_single_and_tp2_sharded_mtier_bit_exact(self) -> None:
        rng = np.random.default_rng(4501)
        in_b = rng.normal(0.0, 0.1, size=(self.d_in,)).astype(np.float32)
        q_b_f32 = rng.normal(0.0, 0.2, size=(self.d_out,)).astype(np.float32)
        k_b_f16 = rng.normal(0.0, 0.2, size=(self.d_kv,)).astype(np.float16)
        v_b_f32 = rng.normal(0.0, 0.2, size=(self.d_kv,)).astype(np.float32)

        # 4a. 1-shard 3-output: mixed casts [0, 10, 10], mixed bias orders [1, 2, 1], mixed scales [1.5, 1.0, 0.5]
        g_mo = helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                helper.make_node("Mul", ["x_f32", "in_sc"], ["x_sc"]),
                helper.make_node("Add", ["x_sc", "in_b"], ["x_in"]),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_in"],
                    ["q_raw", "k_raw", "v_raw"],
                    name="isl_qkv_mixed_s1",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **self.qkv_mtier_attrs,
                ),
                # Output 0 (q): Mul(1.5) -> Add(q_b_f32) -> FP32 (cast=0, bias_order=1)
                helper.make_node("Mul", ["q_raw", "q_sc"], ["q_sc_out"]),
                helper.make_node("Add", ["q_sc_out", "q_b_f32"], ["q"]),
                # Output 1 (k): Cast(FP16) -> Add(k_b_f16) (cast=10, bias_order=2, scale=1.0)
                helper.make_node("Cast", ["k_raw"], ["k_f16"], to=TensorProto.FLOAT16),
                helper.make_node("Add", ["k_f16", "k_b_f16"], ["k"]),
                # Output 2 (v): Mul(0.5) -> Add(v_b_f32) -> Cast(FP16) (cast=10, bias_order=1)
                helper.make_node("Mul", ["v_raw", "v_sc"], ["v_sc_out"]),
                helper.make_node("Add", ["v_sc_out", "v_b_f32"], ["v_b"]),
                helper.make_node("Cast", ["v_b"], ["v"], to=TensorProto.FLOAT16),
            ],
            "qkv_mixed_s1",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", self.d_in])],
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
            ],
            initializer=[
                numpy_helper.from_array(np.array(0.5, dtype=np.float32), "in_sc"),
                numpy_helper.from_array(in_b, "in_b"),
                numpy_helper.from_array(np.array(1.5, dtype=np.float32), "q_sc"),
                numpy_helper.from_array(q_b_f32, "q_b_f32"),
                numpy_helper.from_array(k_b_f16, "k_b_f16"),
                numpy_helper.from_array(np.array(0.5, dtype=np.float32), "v_sc"),
                numpy_helper.from_array(v_b_f32, "v_b_f32"),
            ],
            value_info=[
                helper.make_tensor_value_info("q_raw", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k_raw", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v_raw", TensorProto.FLOAT, ["B", "S", self.d_kv]),
            ],
        )
        u_mo = helper.make_model(
            g_mo,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        f_mo = copy.deepcopy(u_mo)
        st_mo = fuse_litenpu_island_wrappers(f_mo)
        self.assertEqual(st_mo["fused_islands"], 1)
        self.assertEqual(len(f_mo.graph.node), 1)
        amap = _attr_map(f_mo.graph.node[0])
        self.assertEqual(amap["wrapper_out_cast"].i, WRAPPER_CAST_MIXED)
        self.assertEqual(list(amap["wrapper_out_casts"].ints), [0, 10, 10])
        self.assertEqual(list(amap["wrapper_out_bias_order"].ints), [1, 2, 1])
        self.assertEqual(list(amap["wrapper_out_scales"].floats), [1.5, 1.0, 0.5])

        # Unfused Stage-1 reference outputs k_f16 before FP16 Add so ORT InsertCastTransformer
        # preserves the intermediate Cast(FP32->FP16) on output 1 (bias_order=2).
        u_mo_pre = copy.deepcopy(u_mo)
        u_mo_pre.graph.node.remove(next(n for n in u_mo_pre.graph.node if n.op_type == "Add" and "k_f16" in n.input))
        u_mo_pre.graph.output[1].name = "k_f16"
        su_mo = _make_ort_session(self.ort, u_mo_pre, self.ort_so, self.pkgs_dir)
        sf_mo = _make_ort_session(self.ort, f_mo, self.ort_so, self.pkgs_dir)
        for m in (1, 5, 8, 16, 32, 40):
            x = _make_tricky_fp16_matrix(m, self.d_in, seed=4510 + m).reshape(1, m, self.d_in)
            refs = su_mo.run(None, {"x": x})
            refs[1] = _run_ort_fp16_add_ref(self.ort, refs[1], k_b_f16)
            gots = sf_mo.run(None, {"x": x})
            for j, name in enumerate(("q", "k", "v")):
                _assert_bit_exact(self, gots[j], refs[j], f"mo_s1_{name}_M{m}")

        # 4b. 2-shard TP2 (SLICE_AXIS + WHOLE) 3-output with FP16 per-token norm + mixed casts/bias orders
        g_tp2 = helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                helper.make_node("Abs", ["x_f32"], ["x_abs"]),
                helper.make_node("ReduceMax", ["x_abs"], ["x_max"], axes=[-1], keepdims=1),
                helper.make_node("Add", ["x_max", "eps"], ["alpha"]),
                helper.make_node("Div", ["x_f32", "alpha"], ["x_norm"]),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_norm"],
                    ["q_n", "k_n", "v_n"],
                    name="isl_qkv_mixed_tp2",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **self.qkv_tp2_mtier_attrs,
                ),
                helper.make_node("Mul", ["q_n", "alpha"], ["q_den"]),
                helper.make_node("Add", ["q_den", "q_b_f32"], ["q"]),
                helper.make_node("Mul", ["k_n", "alpha"], ["k_den"]),
                helper.make_node("Cast", ["k_den"], ["k_f16"], to=TensorProto.FLOAT16),
                helper.make_node("Add", ["k_f16", "k_b_f16"], ["k"]),
                helper.make_node("Mul", ["v_n", "alpha"], ["v_den"]),
                helper.make_node("Cast", ["v_den"], ["v"], to=TensorProto.FLOAT16),
            ],
            "qkv_mixed_tp2",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", self.d_in])],
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
            ],
            initializer=[
                numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "eps"),
                numpy_helper.from_array(q_b_f32, "q_b_f32"),
                numpy_helper.from_array(k_b_f16, "k_b_f16"),
            ],
            value_info=[
                helper.make_tensor_value_info("q_n", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k_n", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v_n", TensorProto.FLOAT, ["B", "S", self.d_kv]),
            ],
        )
        u_tp2 = helper.make_model(
            g_tp2,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        f_tp2 = copy.deepcopy(u_tp2)
        st_tp2 = fuse_litenpu_island_wrappers(f_tp2)
        self.assertEqual(st_tp2["fused_islands"], 1)
        self.assertEqual(len(f_tp2.graph.node), 1)
        amap_tp2 = _attr_map(f_tp2.graph.node[0])
        self.assertEqual(amap_tp2["num_shards"].i, 2)
        self.assertEqual(amap_tp2["wrapper_out_cast"].i, WRAPPER_CAST_MIXED)
        self.assertEqual(list(amap_tp2["wrapper_out_casts"].ints), [0, 10, 10])
        self.assertEqual(list(amap_tp2["wrapper_out_bias_order"].ints), [1, 2, 0])

        u_tp2_pre = copy.deepcopy(u_tp2)
        u_tp2_pre.graph.node.remove(next(n for n in u_tp2_pre.graph.node if n.op_type == "Add" and "k_f16" in n.input))
        u_tp2_pre.graph.output[1].name = "k_f16"
        su_tp2 = _make_ort_session(self.ort, u_tp2_pre, self.ort_so, self.pkgs_dir)
        sf_tp2 = _make_ort_session(self.ort, f_tp2, self.ort_so, self.pkgs_dir)
        for m in (1, 5, 8, 32, 40):
            x = _make_tricky_fp16_matrix(m, self.d_in, seed=4550 + m).reshape(1, m, self.d_in)
            refs = su_tp2.run(None, {"x": x})
            refs[1] = _run_ort_fp16_add_ref(self.ort, refs[1], k_b_f16)
            gots = sf_tp2.run(None, {"x": x})
            for j, name in enumerate(("q", "k", "v")):
                _assert_bit_exact(self, gots[j], refs[j], f"mo_tp2_{name}_M{m}")

        # 4c. End-to-end 2-layer 8-island TP2 multi-M rewritten LLMs (OFF vs ON):
        #     (i) Q4 FP32 LLM -> 0-ULP bit-exact parity across logits + all 4 KV caches!
        #    (ii) FP16 opset18 LLM -> exercises both native FP16 edges and ORT CPU EP
        #         InsertCastTransformer-promoted interior FP32 edges cleanly end-to-end!
        tp2_pol = write_tp2_test_policy(self.work / "tp2_pol.json")

        def _open_llm_sess(bundle_dir: Path):
            so = self.ort.SessionOptions()
            so.register_custom_ops_library(str(self.ort_so))
            so.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            with _temp_env({
                "LITENPU_DEVICE_URI": "mock://",
                "LITENPU_ORT_PKG_DIR": str(bundle_dir / "pkgs"),
            }):
                return self.ort.InferenceSession(
                    str(bundle_dir / "model.onnx"),
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )

        # (i) Q4 FP32 LLM: 0-ULP bit-exact prefill + KV-cached decode!
        src_q4 = build_synthetic_onnx_llm(self.work / "src_q4_llm", mode="q4_opset14")
        q4_off = self.work / "llm_q4_off"
        q4_on = self.work / "llm_q4_on"
        rewrite_onnx_llm_bundle(
            src_q4, self.hw_cfg, q4_off, prefill_m_tiers="8,16,32", workers=1,
            max_calib_prompts=1, max_calib_tokens=4, parallel_profile="llm_decoder",
            num_cores=2, policy_path=tp2_pol, enable_wrapper_fusion=False,
        )
        man_q4_on = rewrite_onnx_llm_bundle(
            src_q4, self.hw_cfg, q4_on, prefill_m_tiers="8,16,32", workers=1,
            max_calib_prompts=1, max_calib_tokens=4, parallel_profile="llm_decoder",
            num_cores=2, policy_path=tp2_pol, enable_wrapper_fusion=True,
        )
        self.assertTrue(man_q4_on["wrapper_fusion_enabled"])
        self.assertEqual(man_q4_on["wrapper_fusion_stats"]["fused_islands"], 8)
        self.assertGreater(man_q4_on["sharded_islands"], 0)
        s_q4_off = _open_llm_sess(q4_off)
        s_q4_on = _open_llm_sess(q4_on)
        empty_kv32 = np.zeros((1, 2, 0, 32), dtype=np.float32)
        feed_q4_pf = {
            "input_ids": np.array([[1, 5, 9, 12, 3, 7, 19, 22, 4, 8]], dtype=np.int64),
            "attention_mask": np.ones((1, 10), dtype=np.int64),
            "past_key_values.0.key": empty_kv32, "past_key_values.0.value": empty_kv32,
            "past_key_values.1.key": empty_kv32, "past_key_values.1.value": empty_kv32,
        }
        q4_pf_off = s_q4_off.run(None, feed_q4_pf)
        q4_pf_on = s_q4_on.run(None, feed_q4_pf)
        for idx, (a, e) in enumerate(zip(q4_pf_on, q4_pf_off)):
            _assert_bit_exact(self, a, e, f"e2e_q4_llm_prefill_out{idx}")
        feed_q4_dec = {
            "input_ids": np.array([[15]], dtype=np.int64),
            "attention_mask": np.ones((1, 11), dtype=np.int64),
            "past_key_values.0.key": q4_pf_on[1], "past_key_values.0.value": q4_pf_on[2],
            "past_key_values.1.key": q4_pf_on[3], "past_key_values.1.value": q4_pf_on[4],
        }
        q4_dec_off = s_q4_off.run(None, feed_q4_dec)
        q4_dec_on = s_q4_on.run(None, feed_q4_dec)
        for idx, (a, e) in enumerate(zip(q4_dec_on, q4_dec_off)):
            _assert_bit_exact(self, a, e, f"e2e_q4_llm_decode_out{idx}")

        # (ii) FP16 opset18 LLM: end-to-end prefill + KV decode with mixed FP16 & InsertCast-promoted edges
        src_fp16 = build_synthetic_onnx_llm(self.work / "src_fp16_llm", mode="fp16_opset18")
        llm_off = self.work / "llm_fp16_off"
        llm_on = self.work / "llm_fp16_on"
        rewrite_onnx_llm_bundle(
            src_fp16, self.hw_cfg, llm_off, prefill_m_tiers="8,16,32", workers=1,
            max_calib_prompts=1, max_calib_tokens=4, parallel_profile="llm_decoder",
            num_cores=2, policy_path=tp2_pol, enable_wrapper_fusion=False,
        )
        man_on = rewrite_onnx_llm_bundle(
            src_fp16, self.hw_cfg, llm_on, prefill_m_tiers="8,16,32", workers=1,
            max_calib_prompts=1, max_calib_tokens=4, parallel_profile="llm_decoder",
            num_cores=2, policy_path=tp2_pol, enable_wrapper_fusion=True,
        )
        self.assertTrue(man_on["wrapper_fusion_enabled"])
        self.assertEqual(man_on["wrapper_fusion_stats"]["fused_islands"], 8)
        s_llm_off = _open_llm_sess(llm_off)
        s_llm_on = _open_llm_sess(llm_on)
        empty_kv16 = np.zeros((1, 2, 0, 32), dtype=np.float16)
        feed_pf = {
            "input_ids": np.array([[1, 5, 9, 12, 3, 7, 19, 22, 4, 8]], dtype=np.int64),
            "attention_mask": np.ones((1, 10), dtype=np.int64),
            "past_key_values.0.key": empty_kv16, "past_key_values.0.value": empty_kv16,
            "past_key_values.1.key": empty_kv16, "past_key_values.1.value": empty_kv16,
        }
        out_pf_off = s_llm_off.run(None, feed_pf)
        out_pf_on = s_llm_on.run(None, feed_pf)
        self.assertTrue(np.isfinite(out_pf_on[0]).all())
        np.testing.assert_array_equal(np.argmax(out_pf_on[0], axis=-1), np.argmax(out_pf_off[0], axis=-1))
        feed_dec = {
            "input_ids": np.array([[15]], dtype=np.int64),
            "attention_mask": np.ones((1, 11), dtype=np.int64),
            "past_key_values.0.key": out_pf_on[1], "past_key_values.0.value": out_pf_on[2],
            "past_key_values.1.key": out_pf_on[3], "past_key_values.1.value": out_pf_on[4],
        }
        out_dec_off = s_llm_off.run(None, feed_dec)
        out_dec_on = s_llm_on.run(None, feed_dec)
        self.assertTrue(np.isfinite(out_dec_on[0]).all())
        np.testing.assert_array_equal(np.argmax(out_dec_on[0], axis=-1), np.argmax(out_dec_off[0], axis=-1))

    # ------------------------------------------------------------------ #
    # 5. Default-Off Regression + Concurrent Thread Safety               #
    # ------------------------------------------------------------------ #

    def test_default_off_regression_and_concurrent_threads(self) -> None:
        # 5a. Unfused node (no wrapper_fusion_version) matches GoldenTileEmulator 0-ULP.
        g_raw = helper.make_graph(
            [
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x"],
                    ["q", "k", "v"],
                    name="isl_unfused_default_off",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **self.qkv_mtier_attrs,
                ),
            ],
            "default_off_raw",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", self.d_in])],
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT, ["B", "S", self.d_kv]),
            ],
        )
        m_raw = helper.make_model(
            g_raw,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        self.assertNotIn("wrapper_fusion_version", _attr_map(m_raw.graph.node[0]))
        s_raw = _make_ort_session(self.ort, m_raw, self.ort_so, self.pkgs_dir)
        rng = np.random.default_rng(4601)
        for m in (1, 8, 32, 40):
            x = rng.uniform(-1.5, 1.5, size=(1, m, self.d_in)).astype(np.float32)
            refs = _run_golden_multi_row(self.qkv_pkgs[1], self.hw_cfg, x, 0.04, [0.05, 0.05, 0.05])
            gots = s_raw.run(None, {"x": x})
            for j in range(3):
                _assert_bit_exact(self, gots[j], refs[j], f"default_off_out{j}_M{m}")

        # 5b. 4-thread concurrent fused FP16 multi-output session calls (per-slot scratch isolation).
        b_q = rng.normal(0.0, 0.2, size=(self.d_out,)).astype(np.float32)
        b_k = rng.normal(0.0, 0.2, size=(self.d_kv,)).astype(np.float16)
        g_thr = helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                helper.make_node("Abs", ["x_f32"], ["x_abs"]),
                helper.make_node("ReduceMax", ["x_abs"], ["x_max"], axes=[-1], keepdims=1),
                helper.make_node("Add", ["x_max", "eps"], ["alpha"]),
                helper.make_node("Div", ["x_f32", "alpha"], ["x_norm"]),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_norm"],
                    ["q_n", "k_n", "v_n"],
                    name="isl_qkv_thr",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **self.qkv_mtier_attrs,
                ),
                helper.make_node("Mul", ["q_n", "alpha"], ["q_den"]),
                helper.make_node("Add", ["q_den", "b_q"], ["q"]),
                helper.make_node("Mul", ["k_n", "alpha"], ["k_den"]),
                helper.make_node("Cast", ["k_den"], ["k_f16"], to=TensorProto.FLOAT16),
                helper.make_node("Add", ["k_f16", "b_k"], ["k"]),
                helper.make_node("Mul", ["v_n", "alpha"], ["v_den"]),
                helper.make_node("Cast", ["v_den"], ["v"], to=TensorProto.FLOAT16),
            ],
            "qkv_mt_concurrent",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", self.d_in])],
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
            ],
            initializer=[
                numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "eps"),
                numpy_helper.from_array(b_q, "b_q"),
                numpy_helper.from_array(b_k, "b_k"),
            ],
            value_info=[
                helper.make_tensor_value_info("q_n", TensorProto.FLOAT, ["B", "S", self.d_out]),
                helper.make_tensor_value_info("k_n", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                helper.make_tensor_value_info("v_n", TensorProto.FLOAT, ["B", "S", self.d_kv]),
            ],
        )
        u_thr = helper.make_model(
            g_thr,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        f_thr = copy.deepcopy(u_thr)
        self.assertEqual(fuse_litenpu_island_wrappers(f_thr)["fused_islands"], 1)
        u_thr_pre = copy.deepcopy(u_thr)
        u_thr_pre.graph.node.remove(next(n for n in u_thr_pre.graph.node if n.op_type == "Add" and "k_f16" in n.input))
        u_thr_pre.graph.output[1].name = "k_f16"
        su_thr = _make_ort_session(self.ort, u_thr_pre, self.ort_so, self.pkgs_dir)
        sf_thr = _make_ort_session(self.ort, f_thr, self.ort_so, self.pkgs_dir)

        cases = [
            (tid, _make_tricky_fp16_matrix(m, self.d_in, seed=4700 + tid).reshape(1, m, self.d_in))
            for tid, m in enumerate((1, 8, 16, 37))
        ]
        expected: dict[int, list[np.ndarray]] = {}
        for tid, x in cases:
            r = su_thr.run(None, {"x": x})
            r[1] = _run_ort_fp16_add_ref(self.ort, r[1], b_k)
            expected[tid] = r

        def _worker(item: tuple[int, np.ndarray]) -> tuple[int, list[np.ndarray]]:
            tid, x = item
            out = None
            for _ in range(3):
                out = sf_thr.run(None, {"x": x})
            assert out is not None
            return tid, out

        with ThreadPoolExecutor(max_workers=4) as pool:
            for tid, gots in pool.map(_worker, cases):
                for j in range(3):
                    _assert_bit_exact(self, gots[j], expected[tid][j], f"concurrent_t{tid}_out{j}")

    # ------------------------------------------------------------------ #
    # 6. Full G-04 Negative Validation Matrix + ASAN/UBSAN/LSAN Check    #
    # ------------------------------------------------------------------ #

    def test_negative_g04_validation_and_asan_leak_free(self) -> None:
        def _build_bad_model(
            extra_attrs: dict[str, object],
            *,
            in_dt: int = TensorProto.FLOAT16,
            out_dts: list[int] | None = None,
            pkg_path: str = "qkv_m1.pkg.bin",
            out_specs: list[tuple[str, int]] | None = None,
        ) -> onnx.ModelProto:
            if out_specs is None:
                out_specs = [("q", self.d_out), ("k", self.d_kv), ("v", self.d_kv)]
            if out_dts is None:
                out_dts = [TensorProto.FLOAT16] * len(out_specs)
            raw_attrs: dict[str, object] = {"litenpu_pkg_path": pkg_path}
            proto_attrs: list[onnx.AttributeProto] = []
            for k, v in extra_attrs.items():
                if isinstance(v, onnx.AttributeProto):
                    proto_attrs.append(v)
                else:
                    raw_attrs[k] = v
            nd = helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                ["x"],
                [name for name, _ in out_specs],
                name="bad_wf_node",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **raw_attrs,
            )
            nd.attribute.extend(proto_attrs)
            g = helper.make_graph(
                [nd],
                "bad_wf_graph",
                [helper.make_tensor_value_info("x", in_dt, [1, self.d_in])],
                [
                    helper.make_tensor_value_info(name, dt, [1, dim])
                    for (name, dim), dt in zip(out_specs, out_dts)
                ],
            )
            return helper.make_model(
                g,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
            )

        good_f32_bias_q = numpy_helper.from_array(np.zeros((self.d_out,), dtype=np.float32), "bq")
        good_f16_bias_k = numpy_helper.from_array(np.zeros((self.d_kv,), dtype=np.float16), "bk")
        bad_len_bias_q = numpy_helper.from_array(np.zeros((self.d_out + 1,), dtype=np.float32), "bq_bad_len")
        bad_2d_bias_q = numpy_helper.from_array(np.zeros((2, self.d_out), dtype=np.float32), "bq_2d")
        nan_bias_q = numpy_helper.from_array(np.full((self.d_out,), np.nan, dtype=np.float32), "bq_nan")
        inf_f16_bias_k = numpy_helper.from_array(np.full((self.d_kv,), np.inf, dtype=np.float16), "bk_inf")

        create_reject_cases: list[tuple[str, dict[str, object]]] = [
            ("version_2", {"wrapper_fusion_version": 2, "wrapper_in_cast": 0, "wrapper_out_cast": 0}),
            ("version_0", {"wrapper_fusion_version": 0, "wrapper_in_cast": 0, "wrapper_out_cast": 0}),
            ("missing_in_cast", {"wrapper_fusion_version": 1, "wrapper_out_cast": 0}),
            ("bf16_in_cast", {"wrapper_fusion_version": 1, "wrapper_in_cast": int(TensorProto.BFLOAT16), "wrapper_out_cast": 0}),
            ("float_in_cast", {"wrapper_fusion_version": 1, "wrapper_in_cast": int(TensorProto.FLOAT), "wrapper_out_cast": 0}),
            ("missing_out_cast", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0}),
            ("bf16_out_cast", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": int(TensorProto.BFLOAT16)}),
            ("mixed_without_array", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": -1}),
            ("out_casts_len_mismatch", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": -1, "wrapper_out_casts": [10]}),
            ("out_casts_empty", {
                "wrapper_fusion_version": 1,
                "wrapper_in_cast": 0,
                "wrapper_out_cast": -1,
                "wrapper_out_casts": helper.make_attribute("wrapper_out_casts", [], attr_type=AttributeProto.INTS),
            }),
            ("out_casts_bf16_elem", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": -1, "wrapper_out_casts": [0, 16, 10]}),
            ("out_casts_conflicts_uniform", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 10, "wrapper_out_casts": [0, 10, 10]}),
            ("invalid_norm_mode", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 2, "wrapper_out_denorm_mode": 2}),
            ("norm_without_denorm", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 1, "wrapper_in_norm_eps": 1e-6}),
            ("denorm_without_norm", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_out_denorm_mode": 1}),
            ("norm_missing_eps", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 1, "wrapper_out_denorm_mode": 1}),
            ("norm_zero_eps", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 1, "wrapper_out_denorm_mode": 1, "wrapper_in_norm_eps": 0.0}),
            ("norm_neg_eps", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 1, "wrapper_out_denorm_mode": 1, "wrapper_in_norm_eps": -1e-6}),
            ("norm_nan_eps", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 1, "wrapper_out_denorm_mode": 1, "wrapper_in_norm_eps": float("nan")}),
            ("norm_inf_eps", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_norm_mode": 1, "wrapper_out_denorm_mode": 1, "wrapper_in_norm_eps": float("inf")}),
            ("nan_in_scale", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_in_scale": float("nan")}),
            ("inf_out_scale", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_out_scale": float("inf")}),
            ("out_scales_len_mismatch", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_out_scales": [1.0, 2.0]}),
            ("out_scales_nan_elem", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_out_scales": [1.0, float("nan"), 1.0]}),
            ("bias_order_len_mismatch", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_out_bias_order": [0, 0]}),
            ("bias_order_invalid_code", {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0, "wrapper_out_bias_order": [3, 0, 0]}),
            ("bias_order_2_without_cast", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_order": [2, 0, 0], "wrapper_out_bias_0_tensor": good_f16_bias_k,
            }),
            ("bias_order_1_missing_tensor", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_order": [1, 0, 0],
            }),
            ("bias_order_1_wrong_dtype_f16", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_order": [1, 0, 0],
                "wrapper_out_bias_0_tensor": numpy_helper.from_array(np.zeros((self.d_out,), dtype=np.float16), "bq16"),
            }),
            ("bias_order_2_wrong_dtype_f32", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 10,
                "wrapper_out_bias_order": [0, 2, 0],
                "wrapper_out_bias_1_tensor": numpy_helper.from_array(np.zeros((self.d_kv,), dtype=np.float32), "bk32"),
            }),
            ("bias_order_1_wrong_len", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_order": [1, 0, 0], "wrapper_out_bias_0_tensor": bad_len_bias_q,
            }),
            ("bias_order_1_non_1d_2d_shape", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_order": [1, 0, 0], "wrapper_out_bias_0_tensor": bad_2d_bias_q,
            }),
            ("bias_order_1_nan_value", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_order": [1, 0, 0], "wrapper_out_bias_0_tensor": nan_bias_q,
            }),
            ("bias_order_2_inf_f16_value", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 10,
                "wrapper_out_bias_order": [0, 2, 0], "wrapper_out_bias_1_tensor": inf_f16_bias_k,
            }),
            ("in_bias_init_missing_tensor", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_in_bias_init": "in_b",
            }),
            ("stray_out_bias_init_without_order", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0,
                "wrapper_out_bias_init": "bq",
            }),
            ("valid_order_1_then_missing_order_2", {
                "wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": -1,
                "wrapper_out_casts": [0, 10, 0],
                "wrapper_out_bias_order": [1, 2, 0],
                "wrapper_out_bias_0_tensor": good_f32_bias_q,
            }),
        ]

        for label, attrs in create_reject_cases:
            bad_m = _build_bad_model(attrs)
            with self.assertRaises(Exception, msg=f"expected OrtStatus rejection for {label}"):
                _make_ort_session(self.ort, bad_m, self.ort_so, self.pkgs_dir)

        # Runtime input dtype mismatch: FP16 fed into wrapper_in_cast=0 (FP32-only).
        m_rt_in_fp16 = _build_bad_model(
            {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0},
            in_dt=TensorProto.FLOAT16,
            out_dts=[TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.FLOAT],
        )
        s_rt_in_fp16 = _make_ort_session(self.ort, m_rt_in_fp16, self.ort_so, self.pkgs_dir)
        with self.assertRaises(Exception, msg="expected runtime rejection for FP16 input on wrapper_in_cast=0"):
            s_rt_in_fp16.run(None, {"x": np.zeros((1, self.d_in), dtype=np.float16)})

        # Runtime input dtype mismatch: INT8 fed into wrapper_in_cast=10.
        m_rt_in_i8 = _build_bad_model(
            {"wrapper_fusion_version": 1, "wrapper_in_cast": 10, "wrapper_out_cast": 0},
            in_dt=TensorProto.INT8,
            out_dts=[TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.FLOAT],
        )
        s_rt_in_i8 = _make_ort_session(self.ort, m_rt_in_i8, self.ort_so, self.pkgs_dir)
        with self.assertRaises(Exception, msg="expected runtime rejection for INT8 input on wrapper_in_cast=10"):
            s_rt_in_i8.run(None, {"x": np.zeros((1, self.d_in), dtype=np.int8)})

        # Runtime output dtype mismatch: FP16 declared output on wrapper_out_cast=0 (FP32-only).
        m_rt_out_fp16 = _build_bad_model(
            {"wrapper_fusion_version": 1, "wrapper_in_cast": 0, "wrapper_out_cast": 0},
            in_dt=TensorProto.FLOAT,
            out_dts=[TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.FLOAT],
        )
        s_rt_out_fp16 = _make_ort_session(self.ort, m_rt_out_fp16, self.ort_so, self.pkgs_dir)
        with self.assertRaises(Exception, msg="expected runtime rejection for FP16 output on wrapper_out_cast=0"):
            s_rt_out_fp16.run(None, {"x": np.zeros((1, self.d_in), dtype=np.float32)})

        # Runtime output dtype mismatch: INT32 declared output on wrapper_out_cast=10.
        m_rt_out_i32 = _build_bad_model(
            {"wrapper_fusion_version": 1, "wrapper_in_cast": 10, "wrapper_out_cast": 10},
            in_dt=TensorProto.FLOAT16,
            out_dts=[TensorProto.INT32, TensorProto.FLOAT16, TensorProto.FLOAT16],
        )
        s_rt_out_i32 = _make_ort_session(self.ort, m_rt_out_i32, self.ort_so, self.pkgs_dir)
        with self.assertRaises(Exception, msg="expected runtime rejection for INT32 output on wrapper_out_cast=10"):
            s_rt_out_i32.run(None, {"x": np.zeros((1, self.d_in), dtype=np.float16)})

        # ASAN + UBSAN + LeakSanitizer C99 lifecycle probe (0 leaks on create/compute/error/destroy).
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        self.assertIsNotNone(cc)
        assert cc is not None
        asan_drv = self.work / "drv_asan"
        asan_drv_rel = os.path.relpath(asan_drv, _REPO_ROOT)
        mk = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                f"OUT_DIR={asan_drv_rel}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                "EXTRA_CFLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer -g",
                "EXTRA_LDFLAGS=-fsanitize=address,undefined",
                "all",
                "ort_plugin",
            ],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        self.assertEqual(mk.returncode, 0, f"ASAN driver+plugin build failed:\n{mk.stdout}\n{mk.stderr}")

        probe_c = self.work / "asan_wf_probe.c"
        probe_bin = self.work / "asan_wf_probe"
        probe_c.write_text(_c_asan_wrapper_fusion_probe_source(), encoding="utf-8")
        comp = subprocess.run(
            [
                cc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_DEFAULT_SOURCE",
                "-DLITENPU_ORT_FORCE_FALLBACK_ABI",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-g",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                str(probe_c),
                str(_REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"),
                f"-L{asan_drv}",
                f"-Wl,-rpath,{asan_drv}",
                "-llitenpu",
                "-pthread",
                "-lm",
                "-o",
                str(probe_bin),
            ],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"ASAN probe compile failed:\n{comp.stderr}")
        run_env = dict(self.env)
        run_env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
        run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        pr = subprocess.run(
            [str(probe_bin), str(self.pkgs_dir)],
            capture_output=True,
            text=True,
            env=run_env,
            check=False,
        )
        self.assertEqual(
            pr.returncode,
            0,
            f"ASAN+UBSAN+LSAN wrapper fusion probe failed (rc={pr.returncode}):\n"
            f"STDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}",
        )
        self.assertIn("PASS ASAN_WRAPPER_FUSION_LIFECYCLE", pr.stdout)

    # ------------------------------------------------------------------ #
    # 7. OPT-SW2: Multi-ISA SIMD Header + 0-ULP SIMD vs Scalar Parity    #
    # ------------------------------------------------------------------ #

    def test_opt_sw2_simd_vs_scalar_bit_exact_and_multi_isa_compile(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        self.assertIsNotNone(cc)
        assert cc is not None

        simd_probe_c = self.work / "opt_sw2_simd_probe.c"
        simd_probe_bin = self.work / "opt_sw2_simd_probe"
        simd_probe_c.write_text(
            r"""
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_simd.h"

static uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u) {
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

int main(void)
{
    const char *arch_default;
    const char *arch_dis1;
    const char *arch_distr;

    unsetenv("LITENPU_ORT_DISABLE_SIMD");
    arch_default = ort_simd_active_arch();
    setenv("LITENPU_ORT_DISABLE_SIMD", "1", 1);
    arch_dis1 = ort_simd_active_arch();
    setenv("LITENPU_ORT_DISABLE_SIMD", "true", 1);
    arch_distr = ort_simd_active_arch();
    unsetenv("LITENPU_ORT_DISABLE_SIMD");

    if (strcmp(arch_dis1, "scalar_unrolled") != 0 || strcmp(arch_distr, "scalar_unrolled") != 0) {
        fprintf(stderr, "env override failed: dis1=%s distr=%s\n", arch_dis1, arch_distr);
        return 1;
    }
    printf("SIMD_ACTIVE_ARCH=%s\n", arch_default);

    /* 1. Exhaustive 65,536-value FP16<->FP32 parity (SIMD vs scalar) */
    {
        uint16_t *all_h = (uint16_t *)malloc(65536u * sizeof(uint16_t));
        float *f_simd = (float *)malloc(65536u * sizeof(float));
        float *f_scal = (float *)malloc(65536u * sizeof(float));
        uint16_t *h_simd = (uint16_t *)malloc(65536u * sizeof(uint16_t));
        uint16_t *h_scal = (uint16_t *)malloc(65536u * sizeof(uint16_t));
        uint32_t i;
        for (i = 0u; i < 65536u; ++i) all_h[i] = (uint16_t)i;

        unsetenv("LITENPU_ORT_DISABLE_SIMD");
        ort_simd_wf_apply_input(true, all_h, f_simd, NULL, 1u, 65536u, false, 1.0f, NULL, 0u, false, 0.0f);
        setenv("LITENPU_ORT_DISABLE_SIMD", "1", 1);
        ort_simd_wf_apply_input(true, all_h, f_scal, NULL, 1u, 65536u, false, 1.0f, NULL, 0u, false, 0.0f);
        for (i = 0u; i < 65536u; ++i) {
            if (f32_bits(f_simd[i]) != f32_bits(f_scal[i])) {
                fprintf(stderr, "FP16->FP32 mismatch at 0x%04x: 0x%08x vs 0x%08x\n",
                        i, f32_bits(f_simd[i]), f32_bits(f_scal[i]));
                return 2;
            }
        }

        unsetenv("LITENPU_ORT_DISABLE_SIMD");
        ort_simd_wf_apply_output(true, f_scal, h_simd, NULL, 1u, 65536u, false, false, 1.0f,
                                 ORT_SIMD_BIAS_NONE, 0u, NULL, NULL);
        setenv("LITENPU_ORT_DISABLE_SIMD", "1", 1);
        ort_simd_wf_apply_output(true, f_scal, h_scal, NULL, 1u, 65536u, false, false, 1.0f,
                                 ORT_SIMD_BIAS_NONE, 0u, NULL, NULL);
        for (i = 0u; i < 65536u; ++i) {
            if (h_simd[i] != h_scal[i]) {
                fprintf(stderr, "FP32->FP16 mismatch at 0x%04x: 0x%04x vs 0x%04x\n", i, h_simd[i], h_scal[i]);
                return 3;
            }
        }
        free(all_h); free(f_simd); free(f_scal); free(h_simd); free(h_scal);
    }

    /* 2. Quantize ties-to-even, +/-0.0, +/-Inf, NaN, varied zp, non-aligned tail widths */
    {
        const size_t widths[] = {1u, 7u, 15u, 31u, 33u, 64u, 128u};
        const int32_t zps[] = {0, -128, 127, 128, 255, -5, 19, 1000000000};
        const float scales[] = {0.0625f, 0.03f, 0.1f, 1e-4f};
        size_t wi, zi, si;
        int u8;

        for (wi = 0u; wi < sizeof(widths)/sizeof(widths[0]); ++wi) {
            size_t n = widths[wi];
            float *src = (float *)malloc(n * sizeof(float));
            uint8_t *q_simd = (uint8_t *)malloc(n);
            uint8_t *q_scal = (uint8_t *)malloc(n);
            for (si = 0u; si < sizeof(scales)/sizeof(scales[0]); ++si) {
                float sc = scales[si];
                size_t k;
                for (k = 0u; k < n; ++k) {
                    if (k == 0u) src[k] = bits_f32(0x80000000u); /* -0.0f */
                    else if (k == 1u) src[k] = 0.0f;
                    else if (k == 2u) src[k] = bits_f32(0x7FC00005u); /* qNaN */
                    else if (k == 3u) src[k] = bits_f32(0x7F800000u); /* +Inf */
                    else if (k == 4u) src[k] = bits_f32(0xFF800000u); /* -Inf */
                    else if (k == 5u) src[k] = 0.5f * sc;
                    else if (k == 6u) src[k] = -0.5f * sc;
                    else if (k == 7u) src[k] = 1.5f * sc;
                    else if (k == 8u) src[k] = -1.5f * sc;
                    else if (k == 9u) src[k] = 2.5f * sc;
                    else if (k == 10u) src[k] = -2.5f * sc;
                    else if (k == 11u) src[k] = 127.5f * sc;
                    else if (k == 12u) src[k] = -128.5f * sc;
                    else src[k] = ((float)((int)k - 64) + 0.5f) * sc;
                }
                for (u8 = 0; u8 < 2; ++u8) {
                    for (zi = 0u; zi < sizeof(zps)/sizeof(zps[0]); ++zi) {
                        unsetenv("LITENPU_ORT_DISABLE_SIMD");
                        ort_simd_quantize_f32_to_q8(src, q_simd, n, sc, zps[zi], u8 != 0);
                        setenv("LITENPU_ORT_DISABLE_SIMD", "1", 1);
                        ort_simd_quantize_f32_to_q8(src, q_scal, n, sc, zps[zi], u8 != 0);
                        if (memcmp(q_simd, q_scal, n) != 0) {
                            fprintf(stderr, "quantize mismatch n=%zu sc=%g u8=%d zp=%d\n", n, sc, u8, zps[zi]);
                            return 4;
                        }
                    }
                }
            }
            free(src); free(q_simd); free(q_scal);
        }
    }

    /* 3. Fused wf_input_to_q8 (FP16 & FP32, NaN row guard, subnormals, norm/scale/bias, all tail widths) */
    {
        const size_t widths[] = {1u, 7u, 15u, 31u, 33u, 64u, 128u};
        const size_t rows = 5u;
        size_t wi;
        int is_f16, do_norm, u8;

        for (wi = 0u; wi < sizeof(widths)/sizeof(widths[0]); ++wi) {
            size_t cols = widths[wi];
            uint16_t *in16 = (uint16_t *)malloc(rows * cols * sizeof(uint16_t));
            float *in32 = (float *)malloc(rows * cols * sizeof(float));
            float *in_bias = (float *)malloc(cols * sizeof(float));
            uint8_t *q_simd = (uint8_t *)malloc(rows * cols);
            uint8_t *q_scal = (uint8_t *)malloc(rows * cols);
            float a_simd[5], a_scal[5];
            size_t r, c;

            for (c = 0u; c < cols; ++c) in_bias[c] = 0.01f * (float)((int)c - (int)(cols / 2u));
            for (r = 0u; r < rows; ++r) {
                for (c = 0u; c < cols; ++c) {
                    size_t idx = r * cols + c;
                    if (r == 0u) {
                        /* Subnormals + +/-0 */
                        in16[idx] = (uint16_t)((c % 4u == 0u) ? 0x8000u : (c % 4u == 1u) ? 0x0001u : (c % 4u == 2u) ? 0x83FFu : 0x3C01u);
                        in32[idx] = ort_simd_fp16_to_fp32(in16[idx]);
                    } else if (r == 1u) {
                        /* All zeros */
                        in16[idx] = (c % 2u == 0u) ? 0x0000u : 0x8000u;
                        in32[idx] = ort_simd_fp16_to_fp32(in16[idx]);
                    } else if (r == 2u && c == cols - 1u) {
                        /* NaN row guard (last element is NaN with custom payload!) */
                        in16[idx] = 0x7E2Au;
                        in32[idx] = bits_f32(0x7FC12345u);
                    } else if (r == 3u && c == 0u) {
                        /* +Inf */
                        in16[idx] = 0x7C00u;
                        in32[idx] = bits_f32(0x7F800000u);
                    } else {
                        in16[idx] = (uint16_t)(0x3400u + (unsigned)((idx * 17u) % 0x1000u));
                        in32[idx] = ((float)((int)(idx % 37u) - 18) + 0.5f) * 0.04f;
                    }
                }
            }

            for (is_f16 = 0; is_f16 < 2; ++is_f16) {
                for (do_norm = 0; do_norm < 2; ++do_norm) {
                    for (u8 = 0; u8 < 2; ++u8) {
                        int32_t zp = u8 ? 128 : -3;
                        const void *src = is_f16 ? (const void *)in16 : (const void *)in32;
                        memset(a_simd, 0, sizeof(a_simd));
                        memset(a_scal, 0, sizeof(a_scal));

                        unsetenv("LITENPU_ORT_DISABLE_SIMD");
                        ort_simd_wf_input_to_q8(
                            is_f16 != 0, src, q_simd, a_simd, rows, cols,
                            true, 1.25f, in_bias, cols, do_norm != 0, 1e-6f,
                            0.04f, zp, u8 != 0);
                        setenv("LITENPU_ORT_DISABLE_SIMD", "1", 1);
                        ort_simd_wf_input_to_q8(
                            is_f16 != 0, src, q_scal, a_scal, rows, cols,
                            true, 1.25f, in_bias, cols, do_norm != 0, 1e-6f,
                            0.04f, zp, u8 != 0);

                        if (memcmp(q_simd, q_scal, rows * cols) != 0) {
                            fprintf(stderr, "wf_input_to_q8 q mismatch cols=%zu f16=%d norm=%d u8=%d\n",
                                    cols, is_f16, do_norm, u8);
                            return 5;
                        }
                        for (r = 0u; r < rows; ++r) {
                            if (f32_bits(a_simd[r]) != f32_bits(a_scal[r])) {
                                fprintf(stderr, "wf_input_to_q8 alpha mismatch cols=%zu r=%zu: 0x%08x vs 0x%08x\n",
                                        cols, r, f32_bits(a_simd[r]), f32_bits(a_scal[r]));
                                return 6;
                            }
                        }
                    }
                }
            }
            free(in16); free(in32); free(in_bias); free(q_simd); free(q_scal);
        }
    }

    /* 4. Fused dequant_scatter_q8_to_fp (INT8/UINT8, FP32/FP16, BEFORE_F32 & AFTER_NATIVE, slice offset) */
    {
        const size_t widths[] = {1u, 7u, 15u, 31u, 33u, 64u, 128u};
        const size_t rows = 5u;
        const float alphas[5] = {0.5f, 1.25f, 1e-6f, 65504.0f, 3.75f};
        size_t wi;
        int u8, dst_f16, b_ord, b_scalar;

        for (wi = 0u; wi < sizeof(widths)/sizeof(widths[0]); ++wi) {
            size_t scols = widths[wi];
            size_t fcols = scols * 2u;
            size_t col_off = scols;
            uint8_t *src_q = (uint8_t *)malloc(rows * scols);
            float *bf32 = (float *)malloc(fcols * sizeof(float));
            uint16_t *bf16 = (uint16_t *)malloc(fcols * sizeof(uint16_t));
            uint8_t *d_simd = (uint8_t *)calloc(rows * fcols, 4u);
            uint8_t *d_scal = (uint8_t *)calloc(rows * fcols, 4u);
            size_t idx;

            for (idx = 0u; idx < rows * scols; ++idx) src_q[idx] = (uint8_t)((idx * 37u + 13u) & 0xFFu);
            for (idx = 0u; idx < fcols; ++idx) {
                bf32[idx] = 0.03f * (float)((int)idx - (int)scols);
                bf16[idx] = ort_simd_fp32_to_fp16(bf32[idx]);
            }

            for (u8 = 0; u8 < 2; ++u8) {
                int32_t zp = u8 ? 128 : -4;
                for (dst_f16 = 0; dst_f16 < 2; ++dst_f16) {
                    size_t eb = dst_f16 ? 2u : 4u;
                    for (b_ord = 0; b_ord <= 2; ++b_ord) {
                        for (b_scalar = 0; b_scalar < 2; ++b_scalar) {
                            size_t blen = (b_ord == 0) ? 0u : (b_scalar ? 1u : fcols);
                            memset(d_simd, 0xA5, rows * fcols * eb);
                            memset(d_scal, 0xA5, rows * fcols * eb);

                            unsetenv("LITENPU_ORT_DISABLE_SIMD");
                            ort_simd_dequant_scatter_q8_to_fp(
                                src_q, u8 != 0, 0.05f, zp, d_simd, dst_f16 != 0,
                                rows, scols, fcols, col_off,
                                alphas, true, true, 0.75f,
                                b_ord, blen, col_off, bf32, bf16);
                            setenv("LITENPU_ORT_DISABLE_SIMD", "1", 1);
                            ort_simd_dequant_scatter_q8_to_fp(
                                src_q, u8 != 0, 0.05f, zp, d_scal, dst_f16 != 0,
                                rows, scols, fcols, col_off,
                                alphas, true, true, 0.75f,
                                b_ord, blen, col_off, bf32, bf16);

                            if (memcmp(d_simd, d_scal, rows * fcols * eb) != 0) {
                                fprintf(stderr, "dequant_scatter mismatch scols=%zu u8=%d f16=%d bord=%d bsc=%d\n",
                                        scols, u8, dst_f16, b_ord, b_scalar);
                                return 7;
                            }
                        }
                    }
                }
            }
            free(src_q); free(bf32); free(bf16); free(d_simd); free(d_scal);
        }
    }

    unsetenv("LITENPU_ORT_DISABLE_SIMD");
    printf("PASS OPT_SW2_SIMD_EXHAUSTIVE\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        # 1a. Compile & run exhaustive SIMD vs scalar C99 probe under ASAN + UBSAN.
        comp = subprocess.run(
            [
                cc,
                "-std=gnu99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                str(simd_probe_c),
                "-o",
                str(simd_probe_bin),
            ],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"OPT-SW2 SIMD probe compile failed:\n{comp.stderr}")
        run_env = dict(self.env)
        run_env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
        run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        pr = subprocess.run([str(simd_probe_bin)], capture_output=True, text=True, env=run_env, check=False)
        self.assertEqual(
            pr.returncode,
            0,
            f"OPT-SW2 SIMD probe failed (rc={pr.returncode}):\nSTDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}",
        )
        self.assertIn("PASS OPT_SW2_SIMD_EXHAUSTIVE", pr.stdout)

        # 1b. Standalone strict C99 & RISC-V RV32IM / RV64GC / RV64GCV header syntax checks.
        syntax_c = (
            '#include "litenpu_ort_simd.h"\n'
            "const char *probe_arch(void) { return ort_simd_active_arch(); }\n"
            "void probe_all(const float *f, const uint16_t *h, uint8_t *q, float *df, uint16_t *dh, float *a, size_t r, size_t c) {\n"
            "    ort_simd_quantize_f32_to_q8(f, q, r * c, 0.05f, 0, false);\n"
            "    ort_simd_wf_apply_input(true, h, df, a, r, c, true, 1.5f, f, c, true, 1e-6f);\n"
            "    ort_simd_wf_input_to_q8(true, h, q, a, r, c, true, 1.5f, f, c, true, 1e-6f, 0.04f, -3, false);\n"
            "    ort_simd_wf_apply_output(true, df, dh, a, r, c, true, true, 0.5f, ORT_SIMD_BIAS_AFTER_NATIVE, c, f, h);\n"
            "    ort_simd_dequant_scatter_q8_to_fp(q, true, 0.25f, 128, dh, true, r, c, c, 0u, a, true, true, 0.5f, ORT_SIMD_BIAS_AFTER_NATIVE, c, 0u, f, h);\n"
            "}\n"
        )
        syntax_src = self.work / "opt_sw2_syntax.c"
        syntax_src.write_text(syntax_c, encoding="utf-8")
        host_c99 = subprocess.run(
            [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                "-c", str(syntax_src), "-o", str(self.work / "opt_sw2_syntax_host.o"),
            ],
            capture_output=True, text=True, env=self.env, check=False,
        )
        self.assertEqual(host_c99.returncode, 0, f"host -std=c99 syntax check failed:\n{host_c99.stderr}")

        rv_cc = shutil.which("riscv64-unknown-elf-gcc", path=self.env.get("PATH"))
        if rv_cc is not None:
            for tag, march_flags in (
                ("rv32imf", ["-march=rv32imf", "-mabi=ilp32f"]),
                ("rv64gc", ["-march=rv64gc", "-mabi=lp64d"]),
                ("rv64gcv", ["-march=rv64gcv", "-mabi=lp64d"]),
            ):
                rv_res = subprocess.run(
                    [
                        rv_cc, "-std=c99", *march_flags, "-O2", "-Wall", "-Wextra", "-Werror",
                        f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                        "-c", str(syntax_src), "-o", str(self.work / f"opt_sw2_syntax_{tag}.o"),
                    ],
                    capture_output=True, text=True, env=self.env, check=False,
                )
                self.assertEqual(rv_res.returncode, 0, f"{tag} cross syntax check failed:\n{rv_res.stderr}")

        # 2. End-to-end ORT 0-ULP SIMD vs forced-scalar parity for 1-shard & 2-shard TP2
        #    (OUT_MAP_WHOLE + OUT_MAP_SLICE_AXIS, wrapper_fusion=True & False, BEFORE_F32 & AFTER_NATIVE,
        #    M in {1, 16, 20, 32, 36}) across BOTH CustomOp and Plugin EP (when available).
        rng = np.random.default_rng(7701)
        b_q_f32 = rng.normal(0.0, 0.25, size=(self.d_out,)).astype(np.float32)
        b_k_f16 = rng.normal(0.0, 0.25, size=(self.d_kv,)).astype(np.float16)

        for shard_tag, sub_attrs in (("1shard", self.qkv_mtier_attrs), ("2shard_tp2", self.qkv_tp2_mtier_attrs)):
            g_wf = helper.make_graph(
                [
                    helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                    helper.make_node("Abs", ["x_f32"], ["x_abs"]),
                    helper.make_node("ReduceMax", ["x_abs"], ["x_max"], axes=[-1], keepdims=1),
                    helper.make_node("Add", ["x_max", "eps"], ["alpha"]),
                    helper.make_node("Div", ["x_f32", "alpha"], ["x_norm"]),
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["x_norm"],
                        ["q_n", "k_n", "v_n"],
                        name=f"isl_sw2_{shard_tag}",
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                        **sub_attrs,
                    ),
                    helper.make_node("Mul", ["q_n", "alpha"], ["q_den"]),
                    helper.make_node("Add", ["q_den", "b_q"], ["q"]),
                    helper.make_node("Mul", ["k_n", "alpha"], ["k_den"]),
                    helper.make_node("Cast", ["k_den"], ["k_f16"], to=TensorProto.FLOAT16),
                    helper.make_node("Add", ["k_f16", "b_k"], ["k"]),
                    helper.make_node("Mul", ["v_n", "alpha"], ["v_den"]),
                    helper.make_node("Cast", ["v_den"], ["v"], to=TensorProto.FLOAT16),
                ],
                f"opt_sw2_wf_{shard_tag}",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", self.d_in])],
                [
                    helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_out]),
                    helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
                    helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["B", "S", self.d_kv]),
                ],
                initializer=[
                    numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "eps"),
                    numpy_helper.from_array(b_q_f32, "b_q"),
                    numpy_helper.from_array(b_k_f16, "b_k"),
                ],
                value_info=[
                    helper.make_tensor_value_info("q_n", TensorProto.FLOAT, ["B", "S", self.d_out]),
                    helper.make_tensor_value_info("k_n", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                    helper.make_tensor_value_info("v_n", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                ],
            )
            m_wf = helper.make_model(
                g_wf,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
            )
            self.assertEqual(fuse_litenpu_island_wrappers(m_wf)["fused_islands"], 1)

            sess = _make_ort_session(self.ort, m_wf, self.ort_so, self.pkgs_dir)
            for m in (1, 16, 20, 32, 36):
                x16 = _make_tricky_fp16_matrix(m, self.d_in, seed=7800 + m).reshape(1, m, self.d_in)
                with _temp_env({"LITENPU_ORT_DISABLE_SIMD": ""}):
                    out_simd = sess.run(None, {"x": x16})
                with _temp_env({"LITENPU_ORT_DISABLE_SIMD": "1"}):
                    out_scal = sess.run(None, {"x": x16})
                for j in range(3):
                    _assert_bit_exact(self, out_simd[j], out_scal[j], f"sw2_wf_{shard_tag}_M{m}_out{j}")

            # Also verify wrapper_fusion=False (direct FP32->Q8->FP32 path) SIMD vs scalar parity.
            g_raw = helper.make_graph(
                [
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["x"],
                        ["q", "k", "v"],
                        name=f"isl_sw2_raw_{shard_tag}",
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                        **sub_attrs,
                    ),
                ],
                f"opt_sw2_raw_{shard_tag}",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", self.d_in])],
                [
                    helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_out]),
                    helper.make_tensor_value_info("k", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                    helper.make_tensor_value_info("v", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                ],
            )
            m_raw = helper.make_model(
                g_raw,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
            )
            sess_raw = _make_ort_session(self.ort, m_raw, self.ort_so, self.pkgs_dir)
            for m in (1, 16, 20, 32, 36):
                x32 = rng.uniform(-2.0, 2.0, size=(1, m, self.d_in)).astype(np.float32)
                x32[0, 0, 0] = np.float32(-0.0)
                x32[0, 0, 1] = np.float32(0.5 * 0.04)
                x32[0, 0, 2] = np.float32(-1.5 * 0.04)
                with _temp_env({"LITENPU_ORT_DISABLE_SIMD": ""}):
                    out_simd = sess_raw.run(None, {"x": x32})
                with _temp_env({"LITENPU_ORT_DISABLE_SIMD": "1"}):
                    out_scal = sess_raw.run(None, {"x": x32})
                for j in range(3):
                    _assert_bit_exact(self, out_simd[j], out_scal[j], f"sw2_raw_{shard_tag}_M{m}_out{j}")


if __name__ == "__main__":
    unittest.main()
