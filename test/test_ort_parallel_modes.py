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

import fcntl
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

from litenpu.adapters.onnxruntime.ep_context import convert_litenpu_model_to_ep_context
from litenpu.adapters.onnxruntime.ep_partitioner import partition_onnx_for_litenpu
from litenpu.common import (
    DType,
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import compile_onnx_to_package
from litenpu.driver import get_driver_include_dir
from litenpu.model_builders import OnnxQDQGraphBuilder
from test.harness.llm_fixtures import (
    ensure_mock_ort_plugin_build,
    resolve_live_hw_ort_env,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_mock_ort_ep_build(mock_dir: Path) -> tuple[Path, Path]:
    """Ensure mock `liblitenpu_ort.so` and `liblitenpu_ort_ep.so` are built in `mock_dir`."""
    mock_dir.mkdir(parents=True, exist_ok=True)
    env = get_tool_env()
    ort_inc = env.get("ORT_INCLUDE_DIR", "").strip()
    if not ort_inc or not (Path(ort_inc) / "onnxruntime_ep_c_api.h").is_file():
        probe = subprocess.run(
            ["bash", "-c", 'set -euo pipefail; source env.sh; printf "%s" "${ORT_INCLUDE_DIR:-}"'],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            ort_inc = probe.stdout.strip()
            env["ORT_INCLUDE_DIR"] = ort_inc
    if not ort_inc or not (Path(ort_inc) / "onnxruntime_ep_c_api.h").is_file():
        raise unittest.SkipTest("ORT >= 1.23.0 C Plugin EP headers not found")

    lock_path = mock_dir / ".make.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            proc = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    f"OUT_DIR={mock_dir}",
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    "all",
                    "ort_plugin",
                    "ort_plugin_ep",
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                env=env,
                timeout=240,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"mock ort_plugin + ort_plugin_ep build failed:\n{proc.stdout}\n{proc.stderr}"
                )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return mock_dir / "liblitenpu_ort.so", mock_dir / "liblitenpu_ort_ep.so"


def _make_edge_case_fp32_vector(
    shape: tuple[int, ...],
    scale: float,
    zp: int,
    *,
    is_uint8: bool = False,
    seed: int = 9001,
) -> np.ndarray:
    """Build an FP32 test tensor exercising exact ties-to-even halfways, -0.0f, NaN, +/-Inf, and saturation."""
    rng = np.random.default_rng(seed)
    n_total = int(np.prod(shape))
    s = np.float32(scale)
    vals: list[np.float32] = [
        np.float32(-0.0),
        np.float32(+0.0),
        np.float32(np.nan),
        np.float32(np.inf),
        np.float32(-np.inf),
        np.float32(1e10),
        np.float32(-1e10),
        np.float32(1e20),
        np.float32(-1e20),
    ]
    # Exact halfway ties-to-even samples across negative, zero-crossing, positive, and clamp edges.
    for half_k in (
        -128.5, -127.5, -126.5, -3.5, -2.5, -1.5, -0.5,
        0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 125.5, 126.5, 127.5,
    ):
        vals.append(np.float32(half_k) * s)
    # Near-halfway values (+/- 1 ULP around 0.5 and 1.5 multiples).
    for base in (0.5, 1.5, -0.5, -1.5, 2.5, -2.5):
        v = np.float32(base) * s
        vals.append(np.nextafter(v, np.float32(np.inf)))
        vals.append(np.nextafter(v, np.float32(-np.inf)))
    if is_uint8:
        for u_half in (-zp - 0.5, -zp + 0.5, 254 - zp + 0.5, 255 - zp + 0.5):
            vals.append(np.float32(u_half) * s)
    arr = rng.uniform(-140.0 * float(s), 140.0 * float(s), size=(n_total,)).astype(np.float32)
    n_special = min(n_total, len(vals))
    arr[:n_special] = np.array(vals[:n_special], dtype=np.float32)
    # Also sprinkle ties-to-even halfways into later rows for multi-M testing.
    if n_total > 128:
        stride = max(1, (n_total - n_special) // 32)
        for idx, v in enumerate(vals[:24]):
            pos = n_special + idx * stride
            if pos < n_total:
                arr[pos] = v
    return arr.reshape(shape)


def _build_single_shard_linear_onnx(
    *,
    m_rows: int,
    k_dim: int,
    n_cols: int,
    w_q: np.ndarray,
    w_sc: float,
    x_sc: float,
    x_zp: int,
    y_sc: float,
    y_zp: int,
    io_boundary: str,
    act_dtype: str,
    is_3d: bool,
) -> onnx.ModelProto:
    """Build a single shard MatMul QDQ/native-INT8 ONNX graph suitable for `compile_onnx_to_package`."""
    is_u8 = act_dtype == "uint8"
    q_np = np.uint8 if is_u8 else np.int8
    q_tp = TensorProto.UINT8 if is_u8 else TensorProto.INT8
    in_shape = [1, m_rows, k_dim] if is_3d else [m_rows, k_dim]
    out_shape = [1, m_rows, n_cols] if is_3d else [m_rows, n_cols]

    inits = [
        numpy_helper.from_array(np.array(x_sc, dtype=np.float32), "x_sc"),
        numpy_helper.from_array(np.array(x_zp, dtype=q_np), "x_zp"),
        numpy_helper.from_array(w_q.astype(np.int8), "w_q"),
        numpy_helper.from_array(np.array(w_sc, dtype=np.float32), "w_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
        numpy_helper.from_array(np.array(y_sc, dtype=np.float32), "y_sc"),
        numpy_helper.from_array(np.array(y_zp, dtype=q_np), "y_zp"),
    ]
    if io_boundary == "fp32":
        nodes = [
            helper.make_node("QuantizeLinear", ["X", "x_sc", "x_zp"], ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "x_sc", "x_zp"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"]),
            helper.make_node("MatMul", ["x_dq", "w_dq"], ["y_mm"]),
            helper.make_node("QuantizeLinear", ["y_mm", "y_sc", "y_zp"], ["y_q"]),
            helper.make_node("DequantizeLinear", ["y_q", "y_sc", "y_zp"], ["Y"]),
        ]
        in_tp = TensorProto.FLOAT
        out_tp = TensorProto.FLOAT
    elif io_boundary == "int8":
        nodes = [
            helper.make_node("DequantizeLinear", ["X", "x_sc", "x_zp"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"]),
            helper.make_node("MatMul", ["x_dq", "w_dq"], ["y_mm"]),
            helper.make_node("QuantizeLinear", ["y_mm", "y_sc", "y_zp"], ["Y"]),
        ]
        in_tp = q_tp
        out_tp = q_tp
    else:
        raise ValueError(f"unsupported io_boundary={io_boundary!r}")

    graph = helper.make_graph(
        nodes,
        f"shard_mm_{m_rows}x{k_dim}x{n_cols}",
        [helper.make_tensor_value_info("X", in_tp, in_shape)],
        [helper.make_tensor_value_info("Y", out_tp, out_shape)],
        initializer=inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(m)
    return m


def _build_sharded_linear_models(
    out_dir: Path,
    tag: str,
    *,
    hw_cfg: HardwareConfig,
    num_shards: int,
    m_list: list[int],
    k_dim: int,
    n_total: int,
    io_boundary: str = "fp32",
    act_dtype: str = "int8",
    x_scales: list[float] | None = None,
    x_zp: int = 0,
    seed: int = 4242,
) -> tuple[Path, Path]:
    """Compile a multi-shard `LiteNPUSubgraph` model + sibling `EPContext` model.

    Supports single-M (`len(m_list) == 1`) inline packages and multi-M (`m_list = [1, 16, 32]`)
    lazy tier packages (`prefill_m_tiers`), FP32 or INT8/UINT8 IO boundaries, and optional
    per-shard differing input scales.
    """
    assert n_total % num_shards == 0
    n_shard = n_total // num_shards
    is_mtier = len(m_list) > 1
    is_3d = is_mtier
    if x_scales is None:
        x_scales = [0.0625] * num_shards
    assert len(x_scales) == num_shards

    rng = np.random.default_rng(seed)
    w_full = rng.integers(-40, 41, size=(k_dim, n_total), dtype=np.int8)
    w_sc = 0.03125
    y_sc = 0.25
    y_zp = 128 if act_dtype == "uint8" else 0

    pkg_dir = out_dir / f"{tag}_pkgs"
    if is_mtier:
        pkg_dir.mkdir(parents=True, exist_ok=True)

    attrs: dict[str, object] = {
        "num_shards": int(num_shards),
        "fallback_policy": "disabled",
        "shard_in_offsets": list(range(num_shards + 1)),
        "shard_in_indices": [0] * num_shards,
        "shard_out_offsets": list(range(num_shards + 1)),
        "shard_out_map": [],
    }
    out_map: list[int] = []
    slice_axis = 2 if is_3d else 1
    for s in range(num_shards):
        w_s = w_full[:, s * n_shard : (s + 1) * n_shard]
        out_map.extend([0, 1, slice_axis, s * n_shard, n_shard])
        for m_idx, m_rows in enumerate(m_list):
            m_onnx = _build_single_shard_linear_onnx(
                m_rows=m_rows,
                k_dim=k_dim,
                n_cols=n_shard,
                w_q=w_s,
                w_sc=w_sc,
                x_sc=x_scales[s],
                x_zp=x_zp,
                y_sc=y_sc,
                y_zp=y_zp,
                io_boundary=io_boundary,
                act_dtype=act_dtype,
                is_3d=is_3d,
            )
            pkg = bytes(compile_onnx_to_package(m_onnx, hw_config=hw_cfg).pkg_bytes)
            if is_mtier:
                rel = f"s{s}_m{m_rows}.pkg.bin"
                (pkg_dir / rel).write_bytes(pkg)
                if m_idx == 0:
                    attrs[f"shard_{s}_pkg_path"] = rel
                else:
                    attrs[f"shard_{s}_tier_{m_idx - 1}_path"] = rel
            else:
                attrs[f"shard_{s}_pkg_tensor"] = helper.make_tensor(
                    f"s{s}_pkg",
                    TensorProto.UINT8,
                    [len(pkg)],
                    pkg,
                    raw=True,
                )
    attrs["shard_out_map"] = out_map
    if is_mtier:
        attrs["prefill_m_tiers"] = [int(v) for v in m_list[1:]]

    if io_boundary == "fp32":
        io_tp = TensorProto.FLOAT
    else:
        io_tp = TensorProto.UINT8 if act_dtype == "uint8" else TensorProto.INT8

    in_dims = [1, "S", k_dim] if is_3d else [m_list[0], k_dim]
    out_dims = [1, "S", n_total] if is_3d else [m_list[0], n_total]
    node = helper.make_node(
        "LiteNPUSubgraph",
        ["X"],
        ["Y"],
        name=f"litenpu_{tag}",
        domain="com.litenpu",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        f"graph_{tag}",
        [helper.make_tensor_value_info("X", io_tp, in_dims)],
        [helper.make_tensor_value_info("Y", io_tp, out_dims)],
    )
    custom_m = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.litenpu", 1)],
        ir_version=8,
    )
    epc_m = convert_litenpu_model_to_ep_context(
        custom_m,
        hw_config=hw_cfg,
        embed_mode=1,
        pkgs_dir=pkg_dir if is_mtier else None,
    )
    p_custom = out_dir / f"{tag}_custom.onnx"
    p_epc = out_dir / f"{tag}_epc.onnx"
    onnx.save(custom_m, str(p_custom))
    onnx.save(epc_m, str(p_epc))
    return p_custom, p_epc


def _build_sw12_bo_interposer(out_dir: Path) -> Path:
    """Compile a lightweight LD_PRELOAD BO transfer/leak interposer for SW1.2 verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    c_path = out_dir / "sw12_bo_interposer.c"
    map_path = out_dir / "sw12_bo_interposer.map"
    so_path = out_dir / "sw12_bo_interposer.so"

    map_path.write_text(
        "LITENPU_1.0 {\n"
        "  global:\n"
        "    litenpu_bo_sync;\n"
        "    litenpu_bo_sync_range;\n"
        "    litenpu_bo_free;\n"
        "    litenpu_run_parallel_group;\n"
        "    sw12_io_reset;\n"
        "    sw12_io_get;\n"
        "    sw12_reset_fail_pg_once;\n"
        "  local: *;\n"
        "};\n"
        "LITENPU_1.1 {\n"
        "  global:\n"
        "    litenpu_bo_alloc_ex;\n"
        "    litenpu_bo_write;\n"
        "    litenpu_bo_read;\n"
        "    litenpu_bo_alloc_caps;\n"
        "} LITENPU_1.0;\n",
        encoding="utf-8",
    )
    c_path.write_text(
        "#define _GNU_SOURCE\n"
        "#include <dlfcn.h>\n"
        "#include <pthread.h>\n"
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "#include \"litenpu.h\"\n"
        "\n"
        "#define SW12_MAX_TRACKED_BOS 4096u\n"
        "\n"
        "typedef struct {\n"
        "    litenpu_bo_t *bo;\n"
        "    bool          is_input;\n"
        "} sw12_bo_slot_t;\n"
        "\n"
        "static pthread_mutex_t g_resolve_mu = PTHREAD_MUTEX_INITIALIZER;\n"
        "static void           *g_real_lib   = NULL;\n"
        "static pthread_mutex_t g_mu         = PTHREAD_MUTEX_INITIALIZER;\n"
        "static sw12_bo_slot_t  g_live_bos[SW12_MAX_TRACKED_BOS];\n"
        "static uint64_t g_bo_write_calls       = 0u;\n"
        "static uint64_t g_bo_write_bytes       = 0u;\n"
        "static uint64_t g_in_bo_write_calls    = 0u;\n"
        "static uint64_t g_in_bo_write_bytes    = 0u;\n"
        "static uint64_t g_bo_read_calls        = 0u;\n"
        "static uint64_t g_bo_read_bytes        = 0u;\n"
        "static uint64_t g_sync_h2c_calls       = 0u;\n"
        "static uint64_t g_sync_h2c_bytes       = 0u;\n"
        "static uint64_t g_sync_c2h_calls       = 0u;\n"
        "static uint64_t g_sync_c2h_bytes       = 0u;\n"
        "static uint64_t g_sync_full_calls      = 0u;\n"
        "static uint64_t g_dev_only_in_allocs   = 0u;\n"
        "static uint64_t g_dev_only_in_frees    = 0u;\n"
        "static uint64_t g_dev_only_in_live     = 0u;\n"
        "static uint64_t g_dev_only_all_live    = 0u;\n"
        "static bool     g_fail_pg_fired        = false;\n"
        "\n"
        "static void *resolve_next_sym(const char *sym, const char *ver)\n"
        "{\n"
        "    void *fn = dlvsym(RTLD_NEXT, sym, ver);\n"
        "    if (fn == NULL) {\n"
        "        fn = dlsym(RTLD_NEXT, sym);\n"
        "    }\n"
        "    if (fn == NULL) {\n"
        "        pthread_mutex_lock(&g_resolve_mu);\n"
        "        if (g_real_lib == NULL) {\n"
        "            const char *lib_p = getenv(\"LITENPU_SW12_REAL_LIB\");\n"
        "            if (lib_p != NULL && lib_p[0] != '\\0') {\n"
        "                g_real_lib = dlopen(lib_p, RTLD_LAZY | RTLD_LOCAL);\n"
        "            }\n"
        "        }\n"
        "        if (g_real_lib != NULL) {\n"
        "            fn = dlvsym(g_real_lib, sym, ver);\n"
        "            if (fn == NULL) {\n"
        "                fn = dlsym(g_real_lib, sym);\n"
        "            }\n"
        "        }\n"
        "        pthread_mutex_unlock(&g_resolve_mu);\n"
        "    }\n"
        "    return fn;\n"
        "}\n"
        "\n"
        "int litenpu_bo_alloc_caps(litenpu_device_t *dev, litenpu_bo_alloc_caps_t *caps_out)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_alloc_caps_t *);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_alloc_caps\", \"LITENPU_1.1\");\n"
        "    int rc = real_fn(dev, caps_out);\n"
        "    if (rc == LITENPU_OK && caps_out != NULL) {\n"
        "        const char *hide = getenv(\"LITENPU_SW12_HIDE_DEVICE_ONLY\");\n"
        "        if (hide != NULL && strcmp(hide, \"1\") == 0) {\n"
        "            caps_out->caps &= ~(uint32_t)LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO;\n"
        "        }\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_bo_alloc_ex(\n"
        "    litenpu_device_t   *dev,\n"
        "    litenpu_bo_usage_t  usage,\n"
        "    uint64_t            size_bytes,\n"
        "    uint64_t            align_bytes,\n"
        "    uint32_t            flags,\n"
        "    litenpu_bo_t      **bo_out)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_usage_t, uint64_t,\n"
        "                        uint64_t, uint32_t, litenpu_bo_t **);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_alloc_ex\", \"LITENPU_1.1\");\n"
        "    int rc = real_fn(dev, usage, size_bytes, align_bytes, flags, bo_out);\n"
        "    if (rc == LITENPU_OK && bo_out != NULL && *bo_out != NULL &&\n"
        "        (flags & (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY) != 0u) {\n"
        "        size_t i;\n"
        "        bool is_in = (usage == LITENPU_BO_INPUT);\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        for (i = 0u; i < SW12_MAX_TRACKED_BOS; ++i) {\n"
        "            if (g_live_bos[i].bo == NULL) {\n"
        "                g_live_bos[i].bo       = *bo_out;\n"
        "                g_live_bos[i].is_input = is_in;\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        g_dev_only_all_live += 1u;\n"
        "        if (is_in) {\n"
        "            g_dev_only_in_allocs += 1u;\n"
        "            g_dev_only_in_live   += 1u;\n"
        "        }\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_t *);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_free\", \"LITENPU_1.0\");\n"
        "    int rc = real_fn(dev, bo);\n"
        "    if (rc == LITENPU_OK && bo != NULL) {\n"
        "        size_t i;\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        for (i = 0u; i < SW12_MAX_TRACKED_BOS; ++i) {\n"
        "            if (g_live_bos[i].bo == bo) {\n"
        "                bool is_in = g_live_bos[i].is_input;\n"
        "                g_live_bos[i].bo       = NULL;\n"
        "                g_live_bos[i].is_input = false;\n"
        "                if (g_dev_only_all_live > 0u) {\n"
        "                    g_dev_only_all_live -= 1u;\n"
        "                }\n"
        "                if (is_in) {\n"
        "                    g_dev_only_in_frees += 1u;\n"
        "                    if (g_dev_only_in_live > 0u) {\n"
        "                        g_dev_only_in_live -= 1u;\n"
        "                    }\n"
        "                }\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_bo_write(\n"
        "    litenpu_device_t *dev,\n"
        "    litenpu_bo_t     *bo,\n"
        "    uint64_t          dst_offset,\n"
        "    const void       *src_host,\n"
        "    uint64_t          size_bytes)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_t *, uint64_t, const void *, uint64_t);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_write\", \"LITENPU_1.1\");\n"
        "    int rc = real_fn(dev, bo, dst_offset, src_host, size_bytes);\n"
        "    if (rc == LITENPU_OK) {\n"
        "        size_t i;\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        g_bo_write_calls += 1u;\n"
        "        g_bo_write_bytes += size_bytes;\n"
        "        for (i = 0u; i < SW12_MAX_TRACKED_BOS; ++i) {\n"
        "            if (g_live_bos[i].bo == bo && g_live_bos[i].is_input) {\n"
        "                g_in_bo_write_calls += 1u;\n"
        "                g_in_bo_write_bytes += size_bytes;\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_bo_read(\n"
        "    litenpu_device_t *dev,\n"
        "    litenpu_bo_t     *bo,\n"
        "    uint64_t          src_offset,\n"
        "    void             *dst_host,\n"
        "    uint64_t          size_bytes)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_t *, uint64_t, void *, uint64_t);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_read\", \"LITENPU_1.1\");\n"
        "    int rc = real_fn(dev, bo, src_offset, dst_host, size_bytes);\n"
        "    if (rc == LITENPU_OK) {\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        g_bo_read_calls += 1u;\n"
        "        g_bo_read_bytes += size_bytes;\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_t *, uint32_t);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_sync\", \"LITENPU_1.0\");\n"
        "    int rc = real_fn(dev, bo, dir);\n"
        "    if (rc == LITENPU_OK) {\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        g_sync_full_calls += 1u;\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_bo_sync_range(\n"
        "    litenpu_device_t *dev,\n"
        "    litenpu_bo_t     *bo,\n"
        "    uint64_t          offset_bytes,\n"
        "    uint64_t          size_bytes,\n"
        "    uint32_t          dir)\n"
        "{\n"
        "    typedef int (*fn_t)(litenpu_device_t *, litenpu_bo_t *, uint64_t, uint64_t, uint32_t);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_bo_sync_range\", \"LITENPU_1.0\");\n"
        "    int rc = real_fn(dev, bo, offset_bytes, size_bytes, dir);\n"
        "    if (rc == LITENPU_OK) {\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {\n"
        "            g_sync_h2c_calls += 1u;\n"
        "            g_sync_h2c_bytes += size_bytes;\n"
        "        }\n"
        "        if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {\n"
        "            g_sync_c2h_calls += 1u;\n"
        "            g_sync_c2h_bytes += size_bytes;\n"
        "        }\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
        "\n"
        "int litenpu_run_parallel_group(\n"
        "    const litenpu_parallel_item_t *items,\n"
        "    uint32_t                       num_items,\n"
        "    uint32_t                       flags,\n"
        "    litenpu_run_stats_t           *stats_out)\n"
        "{\n"
        "    typedef int (*fn_t)(const litenpu_parallel_item_t *, uint32_t, uint32_t, litenpu_run_stats_t *);\n"
        "    fn_t real_fn = (fn_t)(uintptr_t)resolve_next_sym(\"litenpu_run_parallel_group\", \"LITENPU_1.0\");\n"
        "    const char *fail_once = getenv(\"LITENPU_SW12_FAIL_PG_ONCE\");\n"
        "    if (fail_once != NULL && strcmp(fail_once, \"1\") == 0 &&\n"
        "        items != NULL && num_items > 0u && items[0].num_in > 0u &&\n"
        "        items[0].inputs != NULL && items[0].inputs[0].bo != NULL) {\n"
        "        bool should_fail = false;\n"
        "        pthread_mutex_lock(&g_mu);\n"
        "        if (!g_fail_pg_fired) {\n"
        "            g_fail_pg_fired = true;\n"
        "            should_fail = true;\n"
        "        }\n"
        "        pthread_mutex_unlock(&g_mu);\n"
        "        if (should_fail) {\n"
        "            return LITENPU_ERR_UNSUPPORTED_OP;\n"
        "        }\n"
        "    }\n"
        "    return real_fn(items, num_items, flags, stats_out);\n"
        "}\n"
        "\n"
        "void sw12_reset_fail_pg_once(void)\n"
        "{\n"
        "    pthread_mutex_lock(&g_mu);\n"
        "    g_fail_pg_fired = false;\n"
        "    pthread_mutex_unlock(&g_mu);\n"
        "}\n"
        "\n"
        "void sw12_io_reset(void)\n"
        "{\n"
        "    pthread_mutex_lock(&g_mu);\n"
        "    g_bo_write_calls     = 0u;\n"
        "    g_bo_write_bytes     = 0u;\n"
        "    g_in_bo_write_calls  = 0u;\n"
        "    g_in_bo_write_bytes  = 0u;\n"
        "    g_bo_read_calls      = 0u;\n"
        "    g_bo_read_bytes      = 0u;\n"
        "    g_sync_h2c_calls     = 0u;\n"
        "    g_sync_h2c_bytes     = 0u;\n"
        "    g_sync_c2h_calls     = 0u;\n"
        "    g_sync_c2h_bytes     = 0u;\n"
        "    g_sync_full_calls    = 0u;\n"
        "    g_dev_only_in_allocs = 0u;\n"
        "    g_dev_only_in_frees  = 0u;\n"
        "    pthread_mutex_unlock(&g_mu);\n"
        "}\n"
        "\n"
        "void sw12_io_get(uint64_t out15[15])\n"
        "{\n"
        "    pthread_mutex_lock(&g_mu);\n"
        "    out15[0]  = g_bo_write_calls;\n"
        "    out15[1]  = g_bo_write_bytes;\n"
        "    out15[2]  = g_bo_read_calls;\n"
        "    out15[3]  = g_bo_read_bytes;\n"
        "    out15[4]  = g_sync_h2c_calls;\n"
        "    out15[5]  = g_sync_h2c_bytes;\n"
        "    out15[6]  = g_sync_c2h_calls;\n"
        "    out15[7]  = g_sync_c2h_bytes;\n"
        "    out15[8]  = g_sync_full_calls;\n"
        "    out15[9]  = g_dev_only_in_allocs;\n"
        "    out15[10] = g_dev_only_in_frees;\n"
        "    out15[11] = g_dev_only_in_live;\n"
        "    out15[12] = g_dev_only_all_live;\n"
        "    out15[13] = g_in_bo_write_calls;\n"
        "    out15[14] = g_in_bo_write_bytes;\n"
        "    pthread_mutex_unlock(&g_mu);\n"
        "}\n",
        encoding="utf-8",
    )
    cc = subprocess.run(
        [
            "gcc", "-std=c99", "-O2", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            f"-I{get_driver_include_dir()}",
            str(c_path),
            f"-Wl,--version-script={map_path}",
            "-ldl", "-lpthread",
            "-o", str(so_path),
        ],
        capture_output=True,
        text=True,
        env=get_tool_env(),
    )
    if cc.returncode != 0:
        raise RuntimeError(f"SW1.2 BO interposer compile failed:\n{cc.stdout}\n{cc.stderr}")
    return so_path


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
        from litenpu.adapters.onnxruntime.run_ort_litenpu import emulate_partitioned_model_reference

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
        ref_mi = emulate_partitioned_model_reference(part_mi, {"A": a_np, "B": b_np}, hw_cfg)[0]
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

    def test_disjoint_multi_slot_core_placement_and_row_strip_max_chunk_mock(self) -> None:
        """Verify two runtime regressions at the public `liblitenpu.so` ABI boundary via LD_PRELOAD spy:
        1. Two concurrent ORT threads on a 2-shard model with 4 cores receive disjoint `{0,1}` and `{2,3}`
           `preferred_core` assignments (zero core overlap).
        2. Multi-input `ROW_STRIP` honors `batch_split_max_chunk = 2` on `5 * 32 = 160` rows with 0-ULP parity.
        """
        from litenpu.adapters.onnxruntime.run_ort_litenpu import emulate_partitioned_model_reference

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
        sub = self.work / "spy_slot_and_rowstrip_chunk"
        sub.mkdir(parents=True, exist_ok=True)

        # 1. 2-shard Gemm for 4-core concurrent 2-thread slot placement check.
        _, _, m_wgemm, x_wgemm = _build_qdq_wide_conv_and_gemm()
        part_s2 = partition_onnx_for_litenpu(
            m_wgemm, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="mlp_dense", num_cores=2,
        )
        self.assertEqual(_parse_partition_diag(part_s2)["subgraphs"][0]["num_shards"], 2)
        ref_s2 = emulate_partitioned_model_reference(part_s2, {"X": x_wgemm}, hw_cfg)[0]
        onnx.save(part_s2, str(sub / "wg_s2.onnx"))
        np.save(sub / "x_wg.npy", x_wgemm)
        np.save(sub / "ref_wg.npy", ref_s2)

        # 2. 160-row (5 * 32 strips) ROW_STRIP model with batch_split_max_chunk = 2.
        rng = np.random.default_rng(7070)
        w_rs = rng.normal(0.0, 0.12, size=(64, 64)).astype(np.float32)
        w_sc = np.float32((float(np.max(np.abs(w_rs))) + 1e-6) / 127.0)
        w_q = np.clip(np.round(w_rs / w_sc), -127, 127).astype(np.int8)
        rs_inits = [
            numpy_helper.from_array(np.array(0.04, dtype=np.float32), "a_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "a_zp"),
            numpy_helper.from_array(w_q, "w_q"),
            numpy_helper.from_array(np.array(w_sc, dtype=np.float32), "w_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
            numpy_helper.from_array(np.array(0.08, dtype=np.float32), "y_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "y_zp"),
        ]
        rs_nodes = [
            helper.make_node("QuantizeLinear", ["X", "a_sc", "a_zp"], ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "a_sc", "a_zp"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"]),
            helper.make_node("MatMul", ["x_dq", "w_dq"], ["y_mm"]),
            helper.make_node("QuantizeLinear", ["y_mm", "y_sc", "y_zp"], ["y_q"]),
            helper.make_node("DequantizeLinear", ["y_q", "y_sc", "y_zp"], ["Y"]),
        ]
        rs_graph = helper.make_graph(
            rs_nodes,
            "rs_160",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 160, 64])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 160, 64])],
            initializer=rs_inits,
        )
        m_rs = helper.make_model(rs_graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        x_rs = (rng.integers(-60, 60, size=(1, 160, 64), dtype=np.int8).astype(np.float32) * 0.04).astype(np.float32)
        part_rs = partition_onnx_for_litenpu(
            m_rs, hw_config=hw_cfg, fallback_policy="disabled",
            parallel_profile="vit_encoder", num_cores=2,
        )
        self.assertEqual(_parse_partition_diag(part_rs)["subgraphs"][0]["parallel_mode"], "row_strip")
        for nd in part_rs.graph.node:
            if nd.op_type == "LiteNPUSubgraph":
                for attr in nd.attribute:
                    if attr.name == "batch_split_max_chunk":
                        attr.i = 2
        ref_rs = emulate_partitioned_model_reference(part_rs, {"X": x_rs}, hw_cfg)[0]
        onnx.save(part_rs, str(sub / "rs_chunk2.onnx"))
        np.save(sub / "x_rs.npy", x_rs)
        np.save(sub / "ref_rs.npy", ref_rs)

        # Build lightweight LD_PRELOAD spy matching `@LITENPU_1.0` public symbols.
        spy_c = sub / "spy_ort_calls.c"
        spy_map = sub / "spy_ort_calls.map"
        spy_so = sub / "spy_ort_calls.so"
        spy_log = sub / "spy.log"
        spy_map.write_text(
            "LITENPU_1.0 {\n"
            "  global:\n"
            "    litenpu_model_create_context_ex;\n"
            "    litenpu_run_parallel_group;\n"
            "    litenpu_context_run_batch;\n"
            "  local: *;\n"
            "};\n",
            encoding="utf-8",
        )
        spy_c.write_text(
            "#define _GNU_SOURCE\n"
            "#include <dlfcn.h>\n"
            "#include <pthread.h>\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <time.h>\n"
            "#include \"litenpu.h\"\n"
            "\n"
            "static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;\n"
            "static pthread_cond_t  g_cv = PTHREAD_COND_INITIALIZER;\n"
            "static int g_pg_entered = 0;\n"
            "\n"
            "static void spy_log_line(const char *tag, unsigned int val) {\n"
            "    const char *p = getenv(\"LITENPU_SPY_LOG\");\n"
            "    FILE *f;\n"
            "    if (!p || !p[0]) return;\n"
            "    pthread_mutex_lock(&g_mu);\n"
            "    f = fopen(p, \"a\");\n"
            "    if (f) {\n"
            "        fprintf(f, \"%s %u\\n\", tag, val);\n"
            "        fclose(f);\n"
            "    }\n"
            "    pthread_mutex_unlock(&g_mu);\n"
            "}\n"
            "\n"
            "static void *resolve_next(const char *sym) {\n"
            "    void *fn = dlvsym(RTLD_NEXT, sym, \"LITENPU_1.0\");\n"
            "    if (!fn) fn = dlsym(RTLD_NEXT, sym);\n"
            "    if (!fn) {\n"
            "        const char *lib_p = getenv(\"LITENPU_SPY_REAL_LIB\");\n"
            "        static void *g_real_lib = NULL;\n"
            "        if (g_real_lib == NULL && lib_p && lib_p[0]) {\n"
            "            g_real_lib = dlopen(lib_p, RTLD_LAZY | RTLD_LOCAL);\n"
            "        }\n"
            "        if (g_real_lib != NULL) {\n"
            "            fn = dlvsym(g_real_lib, sym, \"LITENPU_1.0\");\n"
            "            if (!fn) fn = dlsym(g_real_lib, sym);\n"
            "        }\n"
            "    }\n"
            "    return fn;\n"
            "}\n"
            "\n"
            "int litenpu_model_create_context_ex(\n"
            "    const litenpu_model_t *model,\n"
            "    const litenpu_context_cfg_t *cfg,\n"
            "    litenpu_context_t **ctx_out,\n"
            "    litenpu_load_diag_t *diag_out)\n"
            "{\n"
            "    typedef int (*fn_t)(const litenpu_model_t *, const litenpu_context_cfg_t *,\n"
            "                        litenpu_context_t **, litenpu_load_diag_t *);\n"
            "    fn_t real_fn = (fn_t)resolve_next(\"litenpu_model_create_context_ex\");\n"
            "    if (cfg != NULL) {\n"
            "        spy_log_line(\"CTX_CORE\", (unsigned int)cfg->preferred_core);\n"
            "    }\n"
            "    return real_fn(model, cfg, ctx_out, diag_out);\n"
            "}\n"
            "\n"
            "int litenpu_run_parallel_group(\n"
            "    const litenpu_parallel_item_t *items,\n"
            "    uint32_t num_items,\n"
            "    uint32_t flags,\n"
            "    litenpu_run_stats_t *stats_out)\n"
            "{\n"
            "    typedef int (*fn_t)(const litenpu_parallel_item_t *, uint32_t, uint32_t, litenpu_run_stats_t *);\n"
            "    fn_t real_fn = (fn_t)resolve_next(\"litenpu_run_parallel_group\");\n"
            "    if (getenv(\"LITENPU_SPY_HOLD_FIRST\") != NULL) {\n"
            "        pthread_mutex_lock(&g_mu);\n"
            "        g_pg_entered += 1;\n"
            "        if (g_pg_entered == 1) {\n"
            "            struct timespec ts;\n"
            "            clock_gettime(CLOCK_REALTIME, &ts);\n"
            "            ts.tv_sec += 10;\n"
            "            while (g_pg_entered < 2) {\n"
            "                if (pthread_cond_timedwait(&g_cv, &g_mu, &ts) != 0) break;\n"
            "            }\n"
            "        } else {\n"
            "            pthread_cond_broadcast(&g_cv);\n"
            "        }\n"
            "        pthread_mutex_unlock(&g_mu);\n"
            "    }\n"
            "    return real_fn(items, num_items, flags, stats_out);\n"
            "}\n"
            "\n"
            "int litenpu_context_run_batch(\n"
            "    litenpu_context_t *ctx,\n"
            "    const litenpu_batch_item_t *items,\n"
            "    uint32_t num_items,\n"
            "    uint32_t flags,\n"
            "    litenpu_run_stats_t *stats_out)\n"
            "{\n"
            "    typedef int (*fn_t)(litenpu_context_t *, const litenpu_batch_item_t *,\n"
            "                        uint32_t, uint32_t, litenpu_run_stats_t *);\n"
            "    fn_t real_fn = (fn_t)resolve_next(\"litenpu_context_run_batch\");\n"
            "    spy_log_line(\"BATCH_N\", (unsigned int)num_items);\n"
            "    return real_fn(ctx, items, num_items, flags, stats_out);\n"
            "}\n",
            encoding="utf-8",
        )
        cc = subprocess.run(
            [
                "gcc", "-std=c99", "-O2", "-shared", "-fPIC",
                "-Wall", "-Wextra", "-Werror",
                f"-I{get_driver_include_dir()}",
                str(spy_c),
                f"-Wl,--version-script={spy_map}",
                "-ldl", "-lpthread",
                "-o", str(spy_so),
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(cc.returncode, 0, f"spy compile failed:\n{cc.stdout}\n{cc.stderr}")
        if spy_log.exists():
            spy_log.unlink()

        worker = (
            "import os, sys, threading, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "sub, plug = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "# Part A: 2 concurrent threads on 2-shard Gemm with 4-core mock device\n"
            "os.environ['LITENPU_DEVICE_URI'] = 'mock://4?features=15&onchip_kb=64'\n"
            "os.environ['LITENPU_SPY_HOLD_FIRST'] = '1'\n"
            "so = ort.SessionOptions()\n"
            "so.register_custom_ops_library(str(plug))\n"
            "sess = ort.InferenceSession(str(sub / 'wg_s2.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "x_wg, ref_wg = np.load(sub / 'x_wg.npy'), np.load(sub / 'ref_wg.npy')\n"
            "errs = []\n"
            "def _run():\n"
            "    try:\n"
            "        got = sess.run(None, {'X': x_wg})[0]\n"
            "        np.testing.assert_array_equal(got, ref_wg)\n"
            "    except Exception as exc:\n"
            "        errs.append(exc)\n"
            "t0, t1 = threading.Thread(target=_run), threading.Thread(target=_run)\n"
            "t0.start(); t1.start(); t0.join(); t1.join()\n"
            "assert not errs, errs\n"
            "del sess\n"
            "# Part B: ROW_STRIP (160 rows = 5 strips) with batch_split_max_chunk=2\n"
            "os.environ.pop('LITENPU_SPY_HOLD_FIRST', None)\n"
            "os.environ['LITENPU_DEVICE_URI'] = 'mock://2?features=15&onchip_kb=64'\n"
            "so2 = ort.SessionOptions()\n"
            "so2.register_custom_ops_library(str(plug))\n"
            "s_rs = ort.InferenceSession(str(sub / 'rs_chunk2.onnx'), sess_options=so2, providers=['CPUExecutionProvider'])\n"
            "got_rs = s_rs.run(None, {'X': np.load(sub / 'x_rs.npy')})[0]\n"
            "np.testing.assert_array_equal(got_rs, np.load(sub / 'ref_rs.npy'))\n"
            "del s_rs\n"
            "print('SPY_DISJOINT_AND_ROWSTRIP_CHUNK_OK')\n"
        )
        env = get_tool_env()
        prev_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{spy_so}:{prev_preload}" if prev_preload else str(spy_so)
        env["LITENPU_SPY_LOG"] = str(spy_log)
        env["LITENPU_SPY_REAL_LIB"] = str(self.mock_dir / "liblitenpu.so")
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(sub), str(self.mock_dir / "liblitenpu_ort.so")],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"spy test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("SPY_DISJOINT_AND_ROWSTRIP_CHUNK_OK", proc.stdout)

        lines = [ln.strip().split() for ln in spy_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ctx_cores = [int(v) for tag, v in lines if tag == "CTX_CORE"]
        batch_ns = [int(v) for tag, v in lines if tag == "BATCH_N"]
        # First 4 CTX_CORE entries belong to the two 2-shard concurrent slots on 4-core mock:
        # slot0 -> {0,1} and slot1 -> {2,3} (disjoint across all 4 cores!).
        self.assertGreaterEqual(len(ctx_cores), 4, f"expected >=4 shard contexts, got {ctx_cores}")
        self.assertEqual(set(ctx_cores[:4]), {0, 1, 2, 3}, f"expected disjoint 4-core placement, got {ctx_cores[:4]}")
        # 5 strips with max_chunk=2 -> two batch calls of 2 (+ 1 single strip); never > 2!
        self.assertGreaterEqual(len(batch_ns), 2, f"expected batched row-strip calls, got {batch_ns}")
        self.assertTrue(all(1 <= n <= 2 for n in batch_ns), f"row_strip exceeded max_chunk=2: {batch_ns}")
        self.assertEqual(max(batch_ns), 2)

    def test_sw12_shared_input_bo_parity_h2c_reduction_and_zero_leaks_mock(self) -> None:
        """SW1.2: Verify single-pass ties-to-even quantize + shared DEVICE_ONLY input BO across:
        - 2-shard & 4-shard FP32-boundary (INT8 zp=-5 & UINT8 zp=128) and INT8-boundary models;
        - Both CustomOp (`liblitenpu_ort.so`) and Plugin EP `EPContext` (`liblitenpu_ort_ep.so`);
        - M=1 and Multi-M (`M=1, 16, 32`, plus `M=20` tail) with BO growth/reuse and 0 BO leaks;
        - Exact 2x (-50%) H2C byte drop on 2 shards and 4x (-75%) H2C byte drop on 4 shards
          with 0 `litenpu_bo_sync(TO_DEV)` calls;
        - 0-ULP bit-identical outputs on halfway `.5f` ties-to-even, `-0.0f`, `NaN`, `+/-Inf`.
        """
        custom_so, ep_so = _ensure_mock_ort_ep_build(self.mock_dir)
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
        sub = self.work / "sw12_shared_input_bo"
        sub.mkdir(parents=True, exist_ok=True)
        interposer_so = _build_sw12_bo_interposer(sub)

        # Build test models (CustomOp + EPContext pairs)
        cases = {}
        # 1. 2-shard FP32-boundary INT8 (non-zero signed zp = -5), M=1, K=256, N=256
        c_p, e_p = _build_sharded_linear_models(
            sub, "s2_fp32_i8_m1", hw_cfg=hw_cfg, num_shards=2, m_list=[1],
            k_dim=256, n_total=256, io_boundary="fp32", act_dtype="int8",
            x_scales=[0.0625, 0.0625], x_zp=-5, seed=1201,
        )
        x_s2_i8 = _make_edge_case_fp32_vector((1, 256), 0.0625, -5, is_uint8=False, seed=1201)
        np.save(sub / "x_s2_fp32_i8.npy", x_s2_i8)
        cases["s2_fp32_i8"] = {
            "custom": str(c_p), "epc": str(e_p), "x": str(sub / "x_s2_fp32_i8.npy"),
            "shards": 2, "in_bytes": 256, "uri": "mock://2?features=15&onchip_kb=64",
        }

        # 2. 4-shard FP32-boundary INT8 (zp = 0), M=1, K=256, N=512
        c_p, e_p = _build_sharded_linear_models(
            sub, "s4_fp32_i8_m1", hw_cfg=hw_cfg, num_shards=4, m_list=[1],
            k_dim=256, n_total=512, io_boundary="fp32", act_dtype="int8",
            x_scales=[0.0625] * 4, x_zp=0, seed=1202,
        )
        x_s4_i8 = _make_edge_case_fp32_vector((1, 256), 0.0625, 0, is_uint8=False, seed=1202)
        np.save(sub / "x_s4_fp32_i8.npy", x_s4_i8)
        cases["s4_fp32_i8"] = {
            "custom": str(c_p), "epc": str(e_p), "x": str(sub / "x_s4_fp32_i8.npy"),
            "shards": 4, "in_bytes": 256, "uri": "mock://4?features=15&onchip_kb=64",
        }

        # 3. 2-shard FP32-boundary UINT8 (zp = 128 -> exercises uint8 zero-point sign-extension!), M=1
        c_p, e_p = _build_sharded_linear_models(
            sub, "s2_fp32_u8_m1", hw_cfg=hw_cfg, num_shards=2, m_list=[1],
            k_dim=256, n_total=256, io_boundary="fp32", act_dtype="uint8",
            x_scales=[0.0625, 0.0625], x_zp=128, seed=1203,
        )
        x_s2_u8 = _make_edge_case_fp32_vector((1, 256), 0.0625, 128, is_uint8=True, seed=1203)
        np.save(sub / "x_s2_fp32_u8.npy", x_s2_u8)
        cases["s2_fp32_u8"] = {
            "custom": str(c_p), "epc": str(e_p), "x": str(sub / "x_s2_fp32_u8.npy"),
            "shards": 2, "in_bytes": 256, "uri": "mock://2?features=15&onchip_kb=64",
        }

        # 4. 2-shard & 4-shard Native INT8-boundary models (zero quantization buffer needed!)
        rng_i8 = np.random.default_rng(1204)
        x_nat_i8 = rng_i8.integers(-128, 128, size=(1, 256), dtype=np.int8)
        np.save(sub / "x_nat_i8.npy", x_nat_i8)
        for nsh, uri_c in ((2, "mock://2?features=15&onchip_kb=64"), (4, "mock://4?features=15&onchip_kb=64")):
            c_p, e_p = _build_sharded_linear_models(
                sub, f"s{nsh}_int8_m1", hw_cfg=hw_cfg, num_shards=nsh, m_list=[1],
                k_dim=256, n_total=128 * nsh, io_boundary="int8", act_dtype="int8",
                x_scales=[0.0625] * nsh, x_zp=0, seed=1204 + nsh,
            )
            cases[f"s{nsh}_int8"] = {
                "custom": str(c_p), "epc": str(e_p), "x": str(sub / "x_nat_i8.npy"),
                "shards": nsh, "in_bytes": 256, "uri": uri_c,
            }

        # 5. Multi-M 2-shard FP32-boundary (M=1 + prefill_m_tiers=[16, 32], K=128, N=256)
        c_mt, e_mt = _build_sharded_linear_models(
            sub, "s2_mtier_fp32", hw_cfg=hw_cfg, num_shards=2, m_list=[1, 16, 32],
            k_dim=128, n_total=256, io_boundary="fp32", act_dtype="int8",
            x_scales=[0.0625, 0.0625], x_zp=-3, seed=1210,
        )
        for m_val in (1, 16, 32, 20, 36):
            xm = _make_edge_case_fp32_vector((1, m_val, 128), 0.0625, -3, is_uint8=False, seed=1210 + m_val)
            np.save(sub / f"x_mt_m{m_val}.npy", xm)
        mtier_cfg = {
            "custom": str(c_mt),
            "epc": str(e_mt),
            "pkg_dir": str(sub / "s2_mtier_fp32_pkgs"),
            "x_by_m": {str(m_val): str(sub / f"x_mt_m{m_val}.npy") for m_val in (1, 16, 32, 20, 36)},
            "shards": 2,
            "k_dim": 128,
            "uri": "mock://2?features=15&onchip_kb=64",
        }

        cfg_path = sub / "sw12_cases.json"
        cfg_path.write_text(json.dumps({"cases": cases, "mtier": mtier_cfg}), encoding="utf-8")

        worker = r'''
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import numpy as np
from litenpu.adapters.onnxruntime import run_ort_litenpu

cfg_path = Path(sys.argv[1])
custom_so = Path(sys.argv[2])
ep_so = Path(sys.argv[3])
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

lib_self = ctypes.CDLL(None)
io_reset = lib_self.sw12_io_reset
io_reset.argtypes = []
io_reset.restype = None
io_get = lib_self.sw12_io_get
io_get.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
io_get.restype = None

def get_counters():
    arr = (ctypes.c_uint64 * 15)()
    io_get(arr)
    return {
        "bo_write_calls": int(arr[0]),
        "bo_write_bytes": int(arr[1]),
        "bo_read_calls": int(arr[2]),
        "bo_read_bytes": int(arr[3]),
        "sync_h2c_calls": int(arr[4]),
        "sync_h2c_bytes": int(arr[5]),
        "sync_c2h_calls": int(arr[6]),
        "sync_c2h_bytes": int(arr[7]),
        "sync_full_calls": int(arr[8]),
        "dev_only_in_allocs": int(arr[9]),
        "dev_only_in_frees": int(arr[10]),
        "dev_only_in_live": int(arr[11]),
        "dev_only_all_live": int(arr[12]),
        "in_bo_write_calls": int(arr[13]),
        "in_bo_write_bytes": int(arr[14]),
    }

def mk_sess(model_path, mode, uri, hide_dev_only):
    os.environ["LITENPU_SW12_HIDE_DEVICE_ONLY"] = "1" if hide_dev_only else "0"
    if mode == "custom_op":
        return run_ort_litenpu.create_litenpu_ort_session(
            model_path, execution_provider="custom_op", plugin_path=custom_so, device_uri=uri,
        )
    return run_ort_litenpu.create_litenpu_ort_session(
        model_path, execution_provider="plugin_ep", ep_plugin_path=ep_so, device_uri=uri,
    )

def assert_bit_identical(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, f"{label}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    if a.dtype == np.float32:
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32), err_msg=f"{label}: bit mismatch")
    else:
        np.testing.assert_array_equal(a, b, err_msg=f"{label}: exact mismatch")

metrics = {}

# Part 1: Single-M 2-shard & 4-shard (FP32-i8, FP32-u8, INT8-native) on CustomOp & Plugin EP
for name, info in cfg["cases"].items():
    x = np.load(info["x"])
    nsh = int(info["shards"])
    in_b = int(info["in_bytes"])
    uri = info["uri"]
    for mode, m_key in (("custom_op", "custom"), ("plugin_ep", "epc")):
        m_path = Path(info[m_key])
        # Legacy baseline (HIDE_DEVICE_ONLY=1)
        s_leg = mk_sess(m_path, mode, uri, hide_dev_only=True)
        io_reset()
        y_leg = np.asarray(s_leg.run(["Y"], {"X": x})[0])
        c_leg = get_counters()
        del s_leg
        gc.collect()
        assert c_leg["in_bo_write_calls"] == 0, (name, mode, c_leg)
        if mode == "custom_op":
            assert c_leg["bo_write_calls"] == 0, (name, mode, c_leg)
        assert c_leg["sync_h2c_calls"] == nsh, (name, mode, c_leg)
        assert c_leg["sync_h2c_bytes"] == nsh * in_b, (name, mode, c_leg)
        leg_h2c = c_leg["in_bo_write_bytes"] + c_leg["sync_h2c_bytes"]

        # SW1.2 shared DEVICE_ONLY BO fastpath
        s_opt = mk_sess(m_path, mode, uri, hide_dev_only=False)
        io_reset()
        y_opt1 = np.asarray(s_opt.run(["Y"], {"X": x})[0])
        c_opt1 = get_counters()
        assert_bit_identical(y_opt1, y_leg, f"{name}/{mode}/run1")
        assert c_opt1["in_bo_write_calls"] == 1, (name, mode, c_opt1)
        assert c_opt1["in_bo_write_bytes"] == in_b, (name, mode, c_opt1)
        if mode == "custom_op":
            assert c_opt1["bo_write_calls"] == 1 and c_opt1["bo_write_bytes"] == in_b, (name, mode, c_opt1)
        assert c_opt1["sync_h2c_calls"] == 0, (name, mode, c_opt1)
        assert c_opt1["sync_h2c_bytes"] == 0, (name, mode, c_opt1)
        assert c_opt1["sync_full_calls"] == 0, (name, mode, c_opt1)
        assert c_opt1["dev_only_in_allocs"] == 1, (name, mode, c_opt1)

        # Second run reuses slot->shard_shared_in_bo with 0 new allocs
        io_reset()
        y_opt2 = np.asarray(s_opt.run(["Y"], {"X": x})[0])
        c_opt2 = get_counters()
        assert_bit_identical(y_opt2, y_leg, f"{name}/{mode}/run2")
        assert c_opt2["in_bo_write_calls"] == 1, (name, mode, c_opt2)
        assert c_opt2["in_bo_write_bytes"] == in_b, (name, mode, c_opt2)
        assert c_opt2["sync_h2c_calls"] == 0, (name, mode, c_opt2)
        assert c_opt2["dev_only_in_allocs"] == 0, (name, mode, c_opt2)

        del s_opt
        gc.collect()
        c_after = get_counters()
        assert c_after["dev_only_in_live"] == 0, f"input BO leak on {name}/{mode}: {c_after}"
        assert c_after["dev_only_all_live"] == 0, f"total DEVICE_ONLY BO leak on {name}/{mode}: {c_after}"

        opt_h2c = c_opt1["in_bo_write_bytes"] + c_opt1["sync_h2c_bytes"]
        assert leg_h2c == nsh * opt_h2c, f"{name}/{mode}: expected {nsh}x drop, got {leg_h2c} vs {opt_h2c}"
        metrics[f"{name}:{mode}"] = {"legacy_h2c": leg_h2c, "sw12_h2c": opt_h2c, "ratio": leg_h2c / opt_h2c}

# Part 2: Multi-M (M=1 -> M=16 -> M=32 -> M=1 -> M=20 tail) on both CustomOp & Plugin EP
mt = cfg["mtier"]
os.environ["LITENPU_ORT_PKG_DIR"] = mt["pkg_dir"]
x_by_m = {int(k): np.load(v) for k, v in mt["x_by_m"].items()}
k_dim = int(mt["k_dim"])
nsh = int(mt["shards"])
uri = mt["uri"]
for mode, m_key in (("custom_op", "custom"), ("plugin_ep", "epc")):
    m_path = Path(mt[m_key])
    s_leg = mk_sess(m_path, mode, uri, hide_dev_only=True)
    leg_out = {}
    leg_h2c_by_m = {}
    for m_val in (1, 16, 32, 20, 36):
        io_reset()
        leg_out[m_val] = np.asarray(s_leg.run(["Y"], {"X": x_by_m[m_val]})[0])
        c_l = get_counters()
        leg_h2c_by_m[m_val] = c_l["in_bo_write_bytes"] + c_l["sync_h2c_bytes"]
        assert c_l["in_bo_write_calls"] == 0, (mode, m_val, c_l)
    del s_leg
    gc.collect()

    s_opt = mk_sess(m_path, mode, uri, hide_dev_only=False)
    # Sequence: M=1 (alloc 128B) -> M=16 (grow 2048B) -> M=32 (grow 4096B) -> M=1 (reuse)
    #           -> M=20 (1 padded M=32 wave, reuse) -> M=36 (1 full M=32 + 1 padded M=32 tail, reuse)
    seq = [
        (1, 1, 1 * k_dim, 1),
        (16, 1, 16 * k_dim, 1),
        (32, 1, 32 * k_dim, 1),
        (1, 0, 1 * k_dim, 1),
        (20, 0, 32 * k_dim, 1),
        (36, 0, 64 * k_dim, 2),
    ]
    for m_val, exp_allocs, exp_h2c, exp_writes in seq:
        io_reset()
        got = np.asarray(s_opt.run(["Y"], {"X": x_by_m[m_val]})[0])
        c_o = get_counters()
        assert_bit_identical(got, leg_out[m_val], f"mtier/{mode}/M={m_val}")
        assert c_o["in_bo_write_calls"] == exp_writes, (mode, m_val, c_o)
        assert c_o["in_bo_write_bytes"] == exp_h2c, (mode, m_val, c_o)
        if mode == "custom_op":
            assert c_o["bo_write_calls"] == exp_writes and c_o["bo_write_bytes"] == exp_h2c, (mode, m_val, c_o)
        assert c_o["sync_h2c_calls"] == 0, (mode, m_val, c_o)
        assert c_o["sync_h2c_bytes"] == 0, (mode, m_val, c_o)
        assert c_o["sync_full_calls"] == 0, (mode, m_val, c_o)
        assert c_o["dev_only_in_allocs"] == exp_allocs, (mode, m_val, c_o)
        assert leg_h2c_by_m[m_val] == nsh * exp_h2c, (mode, m_val, leg_h2c_by_m[m_val], exp_h2c)
        metrics[f"mtier_M{m_val}:{mode}"] = {
            "legacy_h2c": leg_h2c_by_m[m_val], "sw12_h2c": exp_h2c,
            "ratio": leg_h2c_by_m[m_val] / exp_h2c,
        }
    del s_opt
    gc.collect()
    c_end = get_counters()
    assert c_end["dev_only_in_live"] == 0, f"mtier input BO leak ({mode}): {c_end}"
    assert c_end["dev_only_all_live"] == 0, f"mtier total BO leak ({mode}): {c_end}"

(cfg_path.parent / "sw12_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
print("SW12_METRICS_JSON=" + json.dumps(metrics, sort_keys=True))
print("SW12_SHARED_INPUT_BO_OK")
'''
        env = get_tool_env()
        prev_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{interposer_so}:{prev_preload}" if prev_preload else str(interposer_so)
        env["LITENPU_SW12_REAL_LIB"] = str(self.mock_dir / "liblitenpu.so")
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(cfg_path), str(custom_so), str(ep_so)],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"SW1.2 shared-input BO test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("SW12_SHARED_INPUT_BO_OK", proc.stdout)

    def test_sw12_shared_input_bo_scale_mismatch_and_unsupported_fallback_mock(self) -> None:
        """SW1.2: Verify safe fallbacks when:
        1. Shard input quantization scales differ (0.03 vs 0.05) -> bypasses shared BO, 0-ULP exact;
        2. `litenpu_run_parallel_group` returns `LITENPU_ERR_UNSUPPORTED_OP` on shared BO ->
           latches per-tier/base disable flag, restores legacy host views, retries seamlessly,
           and skips shared BO on subsequent runs with 0 BO leaks.
        """
        custom_so, ep_so = _ensure_mock_ort_ep_build(self.mock_dir)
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
        sub = self.work / "sw12_fallbacks"
        sub.mkdir(parents=True, exist_ok=True)
        interposer_so = _build_sw12_bo_interposer(sub)

        # Model A: 2-shard with differing input scales (0.03 vs 0.05)
        c_diff, e_diff = _build_sharded_linear_models(
            sub, "s2_diff_scale", hw_cfg=hw_cfg, num_shards=2, m_list=[1],
            k_dim=128, n_total=256, io_boundary="fp32", act_dtype="int8",
            x_scales=[0.03, 0.05], x_zp=0, seed=1301,
        )
        x_diff = _make_edge_case_fp32_vector((1, 128), 0.03, 0, is_uint8=False, seed=1301)
        np.save(sub / "x_diff.npy", x_diff)

        # Model B: 2-shard with identical input scales (0.0625) for UNSUPPORTED_OP fallback latch test
        c_fb, e_fb = _build_sharded_linear_models(
            sub, "s2_unsup_fb", hw_cfg=hw_cfg, num_shards=2, m_list=[1],
            k_dim=128, n_total=256, io_boundary="fp32", act_dtype="int8",
            x_scales=[0.0625, 0.0625], x_zp=0, seed=1302,
        )
        x_fb = _make_edge_case_fp32_vector((1, 128), 0.0625, 0, is_uint8=False, seed=1302)
        np.save(sub / "x_fb.npy", x_fb)

        worker = r'''
import ctypes
import gc
import os
from pathlib import Path
import sys
import numpy as np
from litenpu.adapters.onnxruntime import run_ort_litenpu

sub = Path(sys.argv[1])
custom_so = Path(sys.argv[2])
ep_so = Path(sys.argv[3])
uri = "mock://2?features=15&onchip_kb=64"

lib_self = ctypes.CDLL(None)
io_reset = lib_self.sw12_io_reset
io_reset.argtypes = []
io_reset.restype = None
io_get = lib_self.sw12_io_get
io_get.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
io_get.restype = None
reset_fail = lib_self.sw12_reset_fail_pg_once
reset_fail.argtypes = []
reset_fail.restype = None

def get_counters():
    arr = (ctypes.c_uint64 * 15)()
    io_get(arr)
    return {
        "bo_write_calls": int(arr[0]),
        "bo_write_bytes": int(arr[1]),
        "sync_h2c_calls": int(arr[4]),
        "sync_h2c_bytes": int(arr[5]),
        "dev_only_in_live": int(arr[11]),
        "dev_only_all_live": int(arr[12]),
        "in_bo_write_calls": int(arr[13]),
        "in_bo_write_bytes": int(arr[14]),
    }

def mk_sess(model_path, mode, hide_dev_only):
    os.environ["LITENPU_SW12_HIDE_DEVICE_ONLY"] = "1" if hide_dev_only else "0"
    if mode == "custom_op":
        return run_ort_litenpu.create_litenpu_ort_session(
            model_path, execution_provider="custom_op", plugin_path=custom_so, device_uri=uri,
        )
    return run_ort_litenpu.create_litenpu_ort_session(
        model_path, execution_provider="plugin_ep", ep_plugin_path=ep_so, device_uri=uri,
    )

# 1. Differing shard input scales (0.03 vs 0.05) must cleanly bypass shared BO (CustomOp + EPContext)
x_diff = np.load(sub / "x_diff.npy")
for mode, fname in (("custom_op", "s2_diff_scale_custom.onnx"), ("plugin_ep", "s2_diff_scale_epc.onnx")):
    os.environ["LITENPU_SW12_FAIL_PG_ONCE"] = "0"
    s_leg = mk_sess(sub / fname, mode, hide_dev_only=True)
    y_leg = np.asarray(s_leg.run(["Y"], {"X": x_diff})[0])
    del s_leg
    gc.collect()

    s_opt = mk_sess(sub / fname, mode, hide_dev_only=False)
    io_reset()
    y_opt = np.asarray(s_opt.run(["Y"], {"X": x_diff})[0])
    c = get_counters()
    np.testing.assert_array_equal(y_opt.view(np.uint32), y_leg.view(np.uint32))
    assert c["in_bo_write_calls"] == 0, f"differing scales must not use shared BO ({mode}): {c}"
    if mode == "custom_op":
        assert c["bo_write_calls"] == 0, f"differing scales custom_op bo_write ({mode}): {c}"
    assert c["sync_h2c_calls"] == 2 and c["sync_h2c_bytes"] == 256, (mode, c)
    del s_opt
    gc.collect()
    c_end = get_counters()
    assert c_end["dev_only_in_live"] == 0 and c_end["dev_only_all_live"] == 0, c_end

# 2. LITENPU_ERR_UNSUPPORTED_OP on wave 0 triggers seamless fallback + disable latch (CustomOp + EPContext)
x_fb = np.load(sub / "x_fb.npy")
for mode, fname in (("custom_op", "s2_unsup_fb_custom.onnx"), ("plugin_ep", "s2_unsup_fb_epc.onnx")):
    os.environ["LITENPU_SW12_FAIL_PG_ONCE"] = "0"
    s_leg = mk_sess(sub / fname, mode, hide_dev_only=True)
    y_leg = np.asarray(s_leg.run(["Y"], {"X": x_fb})[0])
    del s_leg
    gc.collect()

    s_fb = mk_sess(sub / fname, mode, hide_dev_only=False)
    reset_fail()
    os.environ["LITENPU_SW12_FAIL_PG_ONCE"] = "1"
    io_reset()
    y_try1 = np.asarray(s_fb.run(["Y"], {"X": x_fb})[0])
    c1 = get_counters()
    np.testing.assert_array_equal(y_try1.view(np.uint32), y_leg.view(np.uint32))
    # First run attempted shared BO (1 in_bo_write), hit UNSUPPORTED_OP, latched disable, retried via host sync (2 h2c syncs)
    assert c1["in_bo_write_calls"] == 1 and c1["sync_h2c_calls"] == 2, (mode, c1)

    # Second run must see latched disable flag: 0 in_bo_writes, direct legacy host path (2 h2c syncs)
    os.environ["LITENPU_SW12_FAIL_PG_ONCE"] = "0"
    io_reset()
    y_try2 = np.asarray(s_fb.run(["Y"], {"X": x_fb})[0])
    c2 = get_counters()
    np.testing.assert_array_equal(y_try2.view(np.uint32), y_leg.view(np.uint32))
    assert c2["in_bo_write_calls"] == 0 and c2["sync_h2c_calls"] == 2, (mode, c2)

    del s_fb
    gc.collect()
    c_end = get_counters()
    assert c_end["dev_only_in_live"] == 0 and c_end["dev_only_all_live"] == 0, c_end

print("SW12_FALLBACKS_OK")
'''
        env = get_tool_env()
        prev_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{interposer_so}:{prev_preload}" if prev_preload else str(interposer_so)
        env["LITENPU_SW12_REAL_LIB"] = str(self.mock_dir / "liblitenpu.so")
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(sub), str(custom_so), str(ep_so)],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"SW1.2 fallback test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("SW12_FALLBACKS_OK", proc.stdout)

    def test_opt_sw2_simd_direct_q8_and_wf_parity_custom_and_ep_mock(self) -> None:
        """OPT-SW2: Verify 0-ULP bit-exact parity between SIMD (`LITENPU_ORT_DISABLE_SIMD` unset)
        and forced scalar (`LITENPU_ORT_DISABLE_SIMD=1`) in BOTH CustomOp (`liblitenpu_ort.so`)
        and Plugin EP (`liblitenpu_ort_ep.so`) across:
          - 1-shard non-aligned tail width (`K=33, N=31`), INT8 (`zp=-5`) & UINT8 (`zp=128`)
            with `.5f` ties-to-even, `+/-0.0f`, `+/-Inf`, `NaN`, and multi-M `M in {1, 16, 20, 32, 36}`;
          - 2-shard & 4-shard (`OUT_MAP_SLICE_AXIS` + `OUT_MAP_WHOLE`, INT8 & UINT8 `zp=128`,
            multi-M `M in {1, 16, 20, 32, 36}`);
          - Wrapper fusion (`wrapper_fusion=True`, FP16 + absmax norm/denorm + `BEFORE_F32` &
            `AFTER_NATIVE` biases) on 1-shard and 2-shard TP2 in BOTH CustomOp and Plugin EP.
        """
        custom_so, ep_so = _ensure_mock_ort_ep_build(self.mock_dir)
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
        sub = self.work / "opt_sw2_parity"
        sub.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20262)

        def _build_single_shard_custom_and_ep(
            tag: str,
            *,
            m_list: list[int],
            k_dim: int,
            n_cols: int,
            act_dtype: str,
            x_sc: float,
            x_zp: int,
            y_sc: float,
            y_zp: int,
            seed: int,
        ) -> tuple[Path, Path, Path | None]:
            local_rng = np.random.default_rng(seed)
            w_q = local_rng.integers(-40, 41, size=(k_dim, n_cols), dtype=np.int8)
            is_mtier = len(m_list) > 1
            pkg_dir = sub / f"{tag}_pkgs"
            if is_mtier:
                pkg_dir.mkdir(parents=True, exist_ok=True)
            attrs: dict[str, object] = {"fallback_policy": "disabled"}
            for idx, m_rows in enumerate(m_list):
                m_onnx = _build_single_shard_linear_onnx(
                    m_rows=m_rows, k_dim=k_dim, n_cols=n_cols,
                    w_q=w_q, w_sc=0.03125, x_sc=x_sc, x_zp=x_zp,
                    y_sc=y_sc, y_zp=y_zp, io_boundary="fp32",
                    act_dtype=act_dtype, is_3d=is_mtier,
                )
                pkg = bytes(compile_onnx_to_package(m_onnx, hw_config=hw_cfg).pkg_bytes)
                if is_mtier:
                    rel = f"m{m_rows}.pkg.bin"
                    (pkg_dir / rel).write_bytes(pkg)
                    if idx == 0:
                        attrs["litenpu_pkg_path"] = rel
                    else:
                        attrs[f"litenpu_pkg_tier_{idx - 1}_path"] = rel
                else:
                    attrs["litenpu_pkg_tensor"] = helper.make_tensor(
                        f"{tag}_pkg", TensorProto.UINT8, [len(pkg)], pkg, raw=True,
                    )
            if is_mtier:
                attrs["prefill_m_tiers"] = [int(v) for v in m_list[1:]]
            in_dims = [1, "S", k_dim] if is_mtier else [m_list[0], k_dim]
            out_dims = [1, "S", n_cols] if is_mtier else [m_list[0], n_cols]
            nd = helper.make_node(
                "LiteNPUSubgraph", ["X"], ["Y"],
                name=f"litenpu_{tag}", domain="com.litenpu", **attrs,
            )
            g = helper.make_graph(
                [nd], f"g_{tag}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, in_dims)],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_dims)],
            )
            cm = helper.make_model(
                g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.litenpu", 1)],
                ir_version=8,
            )
            em = convert_litenpu_model_to_ep_context(
                cm, hw_config=hw_cfg, embed_mode=1, pkgs_dir=pkg_dir if is_mtier else None,
            )
            pc = sub / f"{tag}_custom.onnx"
            pe = sub / f"{tag}_epc.onnx"
            onnx.save(cm, str(pc))
            onnx.save(em, str(pe))
            return pc, pe, (pkg_dir if is_mtier else None)

        # 1. 1-shard non-aligned tail width (K=33, N=31), INT8 (zp=-5) and UINT8 (zp=128)
        cases: list[dict[str, object]] = []
        for tag, act_dt, xzp, yzp, is_u8, seed in (
            ("s1_tail_i8", "int8", -5, -2, False, 2101),
            ("s1_tail_u8", "uint8", 128, 128, True, 2102),
        ):
            pc, pe, pdir = _build_single_shard_custom_and_ep(
                tag, m_list=[1, 16, 32], k_dim=33, n_cols=31,
                act_dtype=act_dt, x_sc=0.0625, x_zp=xzp, y_sc=0.25, y_zp=yzp, seed=seed,
            )
            x_by_m: dict[str, str] = {}
            for m_val in (1, 16, 20, 32, 36):
                xm = _make_edge_case_fp32_vector((1, m_val, 33), 0.0625, xzp, is_uint8=is_u8, seed=seed + m_val)
                xp = sub / f"{tag}_x_m{m_val}.npy"
                np.save(xp, xm)
                x_by_m[str(m_val)] = str(xp)
            cases.append({
                "tag": tag, "custom": str(pc), "epc": str(pe),
                "pkg_dir": str(pdir) if pdir else "", "uri": "mock://1?features=15&onchip_kb=64",
                "x_by_m": x_by_m, "out_names": ["Y"],
            })

        # 2. 2-shard UINT8 (zp=128) & 4-shard INT8 (zp=-3) multi-M (OUT_MAP_SLICE_AXIS)
        for tag, nsh, act_dt, xzp, is_u8, seed, uri in (
            ("s2_mt_u8", 2, "uint8", 128, True, 2201, "mock://2?features=15&onchip_kb=64"),
            ("s4_mt_i8", 4, "int8", -3, False, 2202, "mock://4?features=15&onchip_kb=64"),
        ):
            pc, pe = _build_sharded_linear_models(
                sub, tag, hw_cfg=hw_cfg, num_shards=nsh, m_list=[1, 16, 32],
                k_dim=64, n_total=32 * nsh, io_boundary="fp32", act_dtype=act_dt,
                x_scales=[0.0625] * nsh, x_zp=xzp, seed=seed,
            )
            x_by_m = {}
            for m_val in (1, 16, 20, 32, 36):
                xm = _make_edge_case_fp32_vector((1, m_val, 64), 0.0625, xzp, is_uint8=is_u8, seed=seed + m_val)
                xp = sub / f"{tag}_x_m{m_val}.npy"
                np.save(xp, xm)
                x_by_m[str(m_val)] = str(xp)
            cases.append({
                "tag": tag, "custom": str(pc), "epc": str(pe),
                "pkg_dir": str(sub / f"{tag}_pkgs"), "uri": uri,
                "x_by_m": x_by_m, "out_names": ["Y"],
            })

        # 3. 2-shard TP2 Wrapper Fusion (FP16 + absmax norm/denorm + BEFORE_F32 & AFTER_NATIVE biases,
        #    OUT_MAP_SLICE_AXIS on Y0 + OUT_MAP_WHOLE on Y1) in BOTH CustomOp AND Plugin EP!
        wf_pkg_dir = sub / "s2_wf_tp2_pkgs"
        wf_pkg_dir.mkdir(parents=True, exist_ok=True)
        w_q0 = rng.integers(-30, 31, size=(64, 32), dtype=np.int8)
        w_q1 = rng.integers(-30, 31, size=(64, 32), dtype=np.int8)
        w_k = rng.integers(-30, 31, size=(64, 32), dtype=np.int8)
        w_v = rng.integers(-30, 31, size=(64, 32), dtype=np.int8)

        def _build_2out_shard_onnx(m_rows: int, wa: np.ndarray, wb: np.ndarray) -> onnx.ModelProto:
            inits = [
                numpy_helper.from_array(np.array(0.04, dtype=np.float32), "x_sc"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "x_zp"),
                numpy_helper.from_array(wa, "wa_q"),
                numpy_helper.from_array(np.array(0.03125, dtype=np.float32), "wa_sc"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "wa_zp"),
                numpy_helper.from_array(wb, "wb_q"),
                numpy_helper.from_array(np.array(0.03125, dtype=np.float32), "wb_sc"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "wb_zp"),
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), "y_sc"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "y_zp"),
            ]
            nodes = [
                helper.make_node("QuantizeLinear", ["X", "x_sc", "x_zp"], ["x_q"]),
                helper.make_node("DequantizeLinear", ["x_q", "x_sc", "x_zp"], ["x_dq"]),
                helper.make_node("DequantizeLinear", ["wa_q", "wa_sc", "wa_zp"], ["wa_dq"]),
                helper.make_node("DequantizeLinear", ["wb_q", "wb_sc", "wb_zp"], ["wb_dq"]),
                helper.make_node("MatMul", ["x_dq", "wa_dq"], ["ya_mm"]),
                helper.make_node("MatMul", ["x_dq", "wb_dq"], ["yb_mm"]),
                helper.make_node("QuantizeLinear", ["ya_mm", "y_sc", "y_zp"], ["ya_q"]),
                helper.make_node("DequantizeLinear", ["ya_q", "y_sc", "y_zp"], ["YA"]),
                helper.make_node("QuantizeLinear", ["yb_mm", "y_sc", "y_zp"], ["yb_q"]),
                helper.make_node("DequantizeLinear", ["yb_q", "y_sc", "y_zp"], ["YB"]),
            ]
            g = helper.make_graph(
                nodes, f"s2_wf_m{m_rows}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, 64])],
                [
                    helper.make_tensor_value_info("YA", TensorProto.FLOAT, [1, m_rows, 32]),
                    helper.make_tensor_value_info("YB", TensorProto.FLOAT, [1, m_rows, 32]),
                ],
                initializer=inits,
            )
            return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)

        wf_attrs: dict[str, object] = {
            "num_shards": 2,
            "fallback_policy": "disabled",
            "prefill_m_tiers": [16, 32],
            "shard_in_offsets": [0, 1, 2],
            "shard_in_indices": [0, 0],
            "shard_out_offsets": [0, 2, 4],
            "shard_out_map": [
                0, 1, 2, 0, 32,   # shard 0 out 0 -> node out 0 [:, :, 0:32] (SLICE_AXIS)
                1, 0, 2, 0, 32,   # shard 0 out 1 -> node out 1 WHOLE
                0, 1, 2, 32, 32,  # shard 1 out 0 -> node out 0 [:, :, 32:64] (SLICE_AXIS)
                2, 0, 2, 0, 32,   # shard 1 out 1 -> node out 2 WHOLE
            ],
            "wrapper_fusion_version": 1,
            "wrapper_in_cast": int(TensorProto.FLOAT16),
            "wrapper_in_norm_mode": 1,
            "wrapper_in_norm_eps": 1e-6,
            "wrapper_out_denorm_mode": 1,
            "wrapper_out_cast": -1,
            "wrapper_out_casts": [0, int(TensorProto.FLOAT16), int(TensorProto.FLOAT16)],
            "wrapper_out_bias_order": [1, 2, 0],
            "wrapper_out_bias_0_init": "b_q_f32",
            "wrapper_out_bias_0_tensor": numpy_helper.from_array(
                rng.normal(0.0, 0.2, size=(64,)).astype(np.float32), "b_q_f32",
            ),
            "wrapper_out_bias_1_init": "b_k_f16",
            "wrapper_out_bias_1_tensor": numpy_helper.from_array(
                rng.normal(0.0, 0.2, size=(32,)).astype(np.float16), "b_k_f16",
            ),
        }
        for s_idx, (wa, wb) in enumerate(((w_q0, w_k), (w_q1, w_v))):
            for m_idx, m_rows in enumerate((1, 16, 32)):
                pkg = bytes(compile_onnx_to_package(_build_2out_shard_onnx(m_rows, wa, wb), hw_config=hw_cfg).pkg_bytes)
                rel = f"s{s_idx}_m{m_rows}.pkg.bin"
                (wf_pkg_dir / rel).write_bytes(pkg)
                if m_idx == 0:
                    wf_attrs[f"shard_{s_idx}_pkg_path"] = rel
                else:
                    wf_attrs[f"shard_{s_idx}_tier_{m_idx - 1}_path"] = rel

        wf_node = helper.make_node(
            "LiteNPUSubgraph", ["X"], ["Q", "K", "V"],
            name="litenpu_s2_wf_tp2", domain="com.litenpu", **wf_attrs,
        )
        wf_graph = helper.make_graph(
            [wf_node], "g_s2_wf_tp2",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT16, [1, "S", 64])],
            [
                helper.make_tensor_value_info("Q", TensorProto.FLOAT, [1, "S", 64]),
                helper.make_tensor_value_info("K", TensorProto.FLOAT16, [1, "S", 32]),
                helper.make_tensor_value_info("V", TensorProto.FLOAT16, [1, "S", 32]),
            ],
        )
        wf_custom = helper.make_model(
            wf_graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.litenpu", 1)],
            ir_version=8,
        )
        wf_epc = convert_litenpu_model_to_ep_context(
            wf_custom, hw_config=hw_cfg, embed_mode=1, pkgs_dir=wf_pkg_dir,
        )
        wf_pc = sub / "s2_wf_tp2_custom.onnx"
        wf_pe = sub / "s2_wf_tp2_epc.onnx"
        onnx.save(wf_custom, str(wf_pc))
        onnx.save(wf_epc, str(wf_pe))

        wf_x_by_m: dict[str, str] = {}
        for m_val in (1, 16, 20, 32, 36):
            x16 = rng.normal(0.0, 1.5, size=(1, m_val, 64)).astype(np.float16)
            x16[0, 0, :6] = np.array([0x0000, 0x8000, 0x0001, 0x83FF, 0x3C01, 0x7BFF], dtype=np.uint16).view(np.float16)
            xp = sub / f"s2_wf_x_m{m_val}.npy"
            np.save(xp, x16)
            wf_x_by_m[str(m_val)] = str(xp)
        cases.append({
            "tag": "s2_wf_tp2", "custom": str(wf_pc), "epc": str(wf_pe),
            "pkg_dir": str(wf_pkg_dir), "uri": "mock://2?features=15&onchip_kb=64",
            "x_by_m": wf_x_by_m, "out_names": ["Q", "K", "V"],
        })

        cfg_path = sub / "opt_sw2_cases.json"
        cfg_path.write_text(json.dumps(cases), encoding="utf-8")

        worker = r'''
import json
import os
from pathlib import Path
import sys
import numpy as np
from litenpu.adapters.onnxruntime import run_ort_litenpu

cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
custom_so = Path(sys.argv[2])
ep_so = Path(sys.argv[3])

def assert_bit_exact(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, f"{label}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    if a.dtype == np.float32:
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32), err_msg=label)
    elif a.dtype == np.float16:
        np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16), err_msg=label)
    else:
        np.testing.assert_array_equal(a, b, err_msg=label)

for c in cases:
    tag = c["tag"]
    uri = c["uri"]
    out_names = c["out_names"]
    if c["pkg_dir"]:
        os.environ["LITENPU_ORT_PKG_DIR"] = c["pkg_dir"]
    else:
        os.environ.pop("LITENPU_ORT_PKG_DIR", None)

    for mode, m_key in (("custom_op", "custom"), ("plugin_ep", "epc")):
        m_path = Path(c[m_key])
        if mode == "custom_op":
            sess = run_ort_litenpu.create_litenpu_ort_session(
                m_path, execution_provider="custom_op", plugin_path=custom_so, device_uri=uri,
            )
        else:
            sess = run_ort_litenpu.create_litenpu_ort_session(
                m_path, execution_provider="plugin_ep", ep_plugin_path=ep_so, device_uri=uri,
            )
        for m_str, x_path in c["x_by_m"].items():
            x = np.load(x_path)
            os.environ.pop("LITENPU_ORT_DISABLE_SIMD", None)
            y_simd = [np.asarray(v) for v in sess.run(out_names, {"X": x})]
            os.environ["LITENPU_ORT_DISABLE_SIMD"] = "1"
            y_scal = [np.asarray(v) for v in sess.run(out_names, {"X": x})]
            os.environ.pop("LITENPU_ORT_DISABLE_SIMD", None)
            for j, oname in enumerate(out_names):
                assert_bit_exact(y_simd[j], y_scal[j], f"{tag}/{mode}/M={m_str}/{oname}")

print("OPT_SW2_PARITY_CUSTOM_AND_EP_OK")
'''
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(cfg_path), str(custom_so), str(ep_so)],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"OPT-SW2 parity test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OPT_SW2_PARITY_CUSTOM_AND_EP_OK", proc.stdout)

    def test_all_ort_parallel_modes_live_hw(self) -> None:
        hw_uri, hw_path, plugin_so = resolve_live_hw_ort_env(self)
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
