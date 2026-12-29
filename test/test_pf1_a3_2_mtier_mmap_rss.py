#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""PF1 WP A3.2 + L2.5b tests: Adapter C Multi-M Tier Selection, Read-Only `mmap` +
`copy_pkg_blob = false` Refcounted Lifetime, Lazy On-Demand Tier Loading,
`0` Extra Weight BO / `1x` VRAM, and Host RSS Hard Gate.

Covers:
  * Strict C99 compilation of `adapters/onnxruntime/litenpu_ort_custom_op.c`
    with ONLY `-Idriver/include` (verifying adapter public-header boundary via
    `-H` transitive include trace).
  * Multi-M tier bundle (`M in {1, 8, 16, 32}`) exported via A3.1
    (`rewrite_onnx_llm_bundle`) for BOTH 1-shard and 2-shard TP2 plus
    standalone `PreAttn_QKV` islands:
      - 0-ULP parity across `M in {1, 5, 8, 16, 32, 33, 40}` vs
        `GoldenTileEmulator` and legacy single-prefill (`prefill_m=32`) on
        BOTH ORT `InferenceSession` and direct C API (`litenpu_ort_custom_op_*`).
      - Lazy on-demand tier loading verified via procfs self `maps` (`r--p`
        read-only file `mmap`), procfs self `fd` (0 open `.pkg.bin` FDs), and
        `litenpu_ort_custom_op_loaded_tiers_mask()`.
      - 0 extra weight BO / 1x VRAM verified via runtime `diag.required_bytes`
        (`litenpu_ort_custom_op_tier_model_bo_bytes() == 0`) AND live device
        `litenpu_get_device_info()` `mem_free_bytes` delta (`0` bytes across
        all 3 shared tiers).
      - Host RSS hard gate on multi-MB `.pkg.bin` tiers (`copy_pkg_blob=false`):
        `mallinfo2().uordblks` and procfs self `status` `RssAnon` deltas stay
        far below 1x single-tier package size (zero package-blob heap copies).
  * ASAN + UBSAN (with LeakSanitizer) verification:
      - Arbitrary destroy order (donor destroyed before borrower AND borrower
        destroyed before donor): 0 UAF, 0 `mmap`/FD/BO/heap leaks.
      - Different-weight tier negative: allocates independent weight BO
        (`model_bo_bytes > 0`), never borrows stale donor BO, 0-ULP correct.
      - Cross-device donor negative: deterministically rejected.
      - 4-thread concurrent lazy tier loading race: 0 race, 0 double-load,
        0-ULP outputs, 0 leaks.
  * Legacy single-prefill backward compatibility (no `prefill_m_tiers`) and
    full G-04 attribute rejection matrix (empty/unsorted/duplicate/`<=1`/`>8`
    total tiers, path traversal/absolute/backslash/drive prefix, missing/extra
    tier paths, tier package `M` mismatch).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.demo.app_common.llm.llm_common import assert_pure_hw_package
from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    write_tp2_test_policy,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_GCC_TRACE_LINE_RE = re.compile(r"^\.+\s+(.+?)\s*$")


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


def _build_pre_attn_island_onnx(
    m_rows: int,
    d_model: int,
    d_kv: int,
    params: dict[str, np.ndarray],
    *,
    x_in_scale: float = 0.04,
) -> onnx.ModelProto:
    """1-in -> 3-out PreAttn_QKV island (RMSNorm + W4A8 Q/K/V MatMulNBits)."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x_dq = _add_qdq(nodes, inits, "x", "x_in", scale=x_in_scale)
    inits.append(numpy_helper.from_array(params["rms_w"].astype(np.float32), "rms_w"))
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [x_dq, "rms_w"],
            ["rms_out"],
            name="pre_rmsnorm",
            axis=-1,
            epsilon=1e-5,
        )
    )
    rms_dq = _add_qdq(nodes, inits, "rms_out", "rms", scale=0.04)

    q_raw = _add_matmul_nbits(nodes, inits, rms_dq, "q_proj", params["wq"])
    k_raw = _add_matmul_nbits(nodes, inits, rms_dq, "k_proj", params["wk"])
    v_raw = _add_matmul_nbits(nodes, inits, rms_dq, "v_proj", params["wv"])

    _add_qdq(nodes, inits, q_raw, "q_out", scale=0.05)
    _add_qdq(nodes, inits, k_raw, "k_out", scale=0.05)
    _add_qdq(nodes, inits, v_raw, "v_out", scale=0.05)
    nodes[-5].output[0] = "q"
    nodes[-3].output[0] = "k"
    nodes[-1].output[0] = "v"

    graph = helper.make_graph(
        nodes,
        f"pre_attn_m{m_rows}",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m_rows, d_model])],
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [m_rows, d_model]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [m_rows, d_kv]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [m_rows, d_kv]),
        ],
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )


def _build_large_w4_linear_onnx(
    m_rows: int, k_dim: int, n_dim: int, w_nk: np.ndarray
) -> onnx.ModelProto:
    """Single multi-MB W4A8 linear projection island for Host RSS & shared BO gates."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    x_dq = _add_qdq(nodes, inits, "x", "x_in", scale=0.04)
    y_raw = _add_matmul_nbits(nodes, inits, x_dq, "big_proj", w_nk, block_size=32)
    _add_qdq(nodes, inits, y_raw, "y_out", scale=0.05)
    nodes[-1].output[0] = "y"
    graph = helper.make_graph(
        nodes,
        f"big_w4_m{m_rows}",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m_rows, k_dim])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [m_rows, n_dim])],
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
    inputs_f32: list[np.ndarray],
    in_scales: list[float],
    out_scales: list[float],
) -> list[np.ndarray]:
    emu = GoldenTileEmulator(pkg_m1, hw_config=hw_cfg)
    lead_shape = inputs_f32[0].shape[:-1]
    m_rows = int(np.prod(lead_shape))
    flat_ins = [x.reshape(m_rows, x.shape[-1]) for x in inputs_f32]
    outs_per_row: list[list[np.ndarray]] = []
    for r in range(m_rows):
        row_qs = [_quant_i8(flat_ins[i][r : r + 1], in_scales[i]) for i in range(len(flat_ins))]
        res = emu.run_multi(row_qs)
        out_vals = list(res.values())
        row_outs = [
            _dequant_i8(out_vals[j].reshape(1, -1), out_scales[j])
            for j in range(len(out_scales))
        ]
        outs_per_row.append(row_outs)
    stacked = []
    for j in range(len(out_scales)):
        arr = np.concatenate([row[j] for row in outs_per_row], axis=0)
        stacked.append(arr.reshape(*lead_shape, arr.shape[-1]))
    return stacked


def _make_pre_attn_ort_wrapper(
    d_model: int,
    d_kv: int,
    attrs: dict[str, object],
) -> onnx.ModelProto:
    raw_attrs: dict[str, object] = {}
    extra_protos: list[onnx.AttributeProto] = []
    for key, val in attrs.items():
        if isinstance(val, onnx.AttributeProto):
            extra_protos.append(val)
        elif isinstance(val, list) and len(val) == 0:
            extra_protos.append(
                helper.make_attribute(key, [], attr_type=onnx.AttributeProto.INTS)
            )
        else:
            raw_attrs[key] = val
    node = helper.make_node(
        "LiteNPUSubgraph",
        ["x"],
        ["q", "k", "v"],
        name="pre_attn_node",
        domain="com.litenpu",
        **raw_attrs,
    )
    node.attribute.extend(extra_protos)
    graph = helper.make_graph(
        [node],
        "pre_attn_mtier_wrapper",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", d_model])],
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", d_model]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, ["B", "S", d_kv]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, ["B", "S", d_kv]),
        ],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.litenpu", 1)],
        ir_version=8,
    )


def _c_rss_vram_probe_source() -> str:
    """Strict C99 probe for direct C API: lazy loading, 0 extra weight BO / 1x VRAM,
    Host RSS hard gate (`mallinfo2` + procfs self `status` `RssAnon`), read-only `mmap`
    & FD audit (procfs self `maps`, procfs self `fd`), and 0-ULP parity."""
    return r"""
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "litenpu.h"
#include "litenpu_ort_custom_op.h"

static void build_proc_self_path(char *dst, size_t cap, const char *leaf)
{
    snprintf(dst, cap, "%c%s%c%s%c%s", '/', "proc", '/', "self", '/', leaf);
}

static size_t count_proc_maps_matching(const char *substr, bool require_ro_private)
{
    char maps_path[64];
    FILE *f;
    char line[1024];
    size_t hits = 0u;
    build_proc_self_path(maps_path, sizeof(maps_path), "maps");
    f = fopen(maps_path, "r");
    if (f == NULL) {
        return 0u;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
        if (strstr(line, substr) != NULL) {
            if (!require_ro_private || strstr(line, " r--p ") != NULL) {
                hits += 1u;
            }
        }
    }
    fclose(f);
    return hits;
}

static size_t count_open_fds_matching(const char *substr)
{
    char fd_dir[64];
    DIR *d;
    struct dirent *ent;
    size_t hits = 0u;
    build_proc_self_path(fd_dir, sizeof(fd_dir), "fd");
    d = opendir(fd_dir);
    if (d == NULL) {
        return 0u;
    }
    while ((ent = readdir(d)) != NULL) {
        char link_path[512];
        char target[1024];
        ssize_t n;
        if (ent->d_name[0] == '.') {
            continue;
        }
        snprintf(link_path, sizeof(link_path), "%s%c%s", fd_dir, '/', ent->d_name);
        n = readlink(link_path, target, sizeof(target) - 1u);
        if (n > 0) {
            target[n] = '\0';
            if (strstr(target, substr) != NULL) {
                hits += 1u;
            }
        }
    }
    closedir(d);
    return hits;
}

static uint64_t read_proc_status_kb(const char *key)
{
    char status_path[64];
    FILE *f;
    char line[256];
    size_t klen = strlen(key);
    uint64_t val = 0ULL;
    build_proc_self_path(status_path, sizeof(status_path), "status");
    f = fopen(status_path, "r");
    if (f == NULL) {
        return 0ULL;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
        if (strncmp(line, key, klen) == 0) {
            unsigned long long kb = 0ULL;
            if (sscanf(line + klen, "%llu", &kb) == 1) {
                val = (uint64_t)kb;
            }
            break;
        }
    }
    fclose(f);
    return val;
}

static uint8_t *read_raw_file(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static void *mmap_ro_file(const char *path, size_t *len_out)
{
    struct stat st;
    void *p;
    int fd = open(path, O_RDONLY);
    *len_out = 0u;
    if (fd < 0) {
        return NULL;
    }
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        return NULL;
    }
    *len_out = (size_t)st.st_size;
    return p;
}

static void fill_f32_view(litenpu_tensor_view_t *v, float *ptr, int64_t rows, int64_t cols)
{
    litenpu_tensor_view_init(v);
    v->data     = ptr;
    v->dtype    = (uint8_t)LITENPU_DTYPE_FP32;
    v->layout   = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim     = 2u;
    v->shape[0] = rows;
    v->shape[1] = cols;
}

static int run_big_mtier_rss_vram_gate(const char *big_dir, const char *uri, const char *json_out_path)
{
    const int64_t tiers[3] = {8, 16, 32};
    const char *tier_paths[3] = {"big_m8.pkg.bin", "big_m16.pkg.bin", "big_m32.pkg.bin"};
    char p_m1[512], p_m8[512], p_m16[512], p_m32[512];
    size_t sz_m1 = 0u, sz_m8 = 0u, sz_m16 = 0u, sz_m32 = 0u;
    struct stat st;
    int rc;

    /* Part 1: Model-only shared-BO exact 0-byte VRAM + 0-copy heap check via public litenpu.h */
    litenpu_device_t *dev = NULL;
    litenpu_model_t *dm1 = NULL, *dm8 = NULL, *dm16 = NULL, *dm32 = NULL;
    litenpu_device_info_t di0, di1, di3;
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t diag1, diag8, diag16, diag32;
    void *mm1 = NULL, *mm8 = NULL, *mm16 = NULL, *mm32 = NULL;
    struct mallinfo2 mi_m1, mi_m3;
    uint64_t rss_anon_m1_kb, rss_anon_m3_kb;
    uint64_t model_only_heap_delta;
    uint64_t model_only_vram_delta;

    snprintf(p_m1,  sizeof(p_m1),  "%s/big_m1.pkg.bin",  big_dir);
    snprintf(p_m8,  sizeof(p_m8),  "%s/big_m8.pkg.bin",  big_dir);
    snprintf(p_m16, sizeof(p_m16), "%s/big_m16.pkg.bin", big_dir);
    snprintf(p_m32, sizeof(p_m32), "%s/big_m32.pkg.bin", big_dir);

    if (stat(p_m1, &st) != 0 || st.st_size < 1000000) {
        fprintf(stderr, "big_m1.pkg.bin missing or smaller than 1 MB\n");
        return 10;
    }
    sz_m1 = (size_t)st.st_size;

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "litenpu_open_uri failed: %d\n", rc);
        return 11;
    }
    litenpu_get_device_info(dev, &di0);
    mm1  = mmap_ro_file(p_m1,  &sz_m1);
    mm8  = mmap_ro_file(p_m8,  &sz_m8);
    mm16 = mmap_ro_file(p_m16, &sz_m16);
    mm32 = mmap_ro_file(p_m32, &sz_m32);
    if (!mm1 || !mm8 || !mm16 || !mm32) {
        fprintf(stderr, "mmap_ro_file failed\n");
        return 12;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    mcfg.copy_pkg_blob   = false;

    if (litenpu_model_load_buffer_ex(dev, mm1, sz_m1, &mcfg, &dm1, &diag1) != LITENPU_OK) {
        fprintf(stderr, "dm1 load failed\n");
        return 13;
    }
    litenpu_get_device_info(dev, &di1);
    mi_m1 = mallinfo2();
    rss_anon_m1_kb = read_proc_status_kb("RssAnon:");

    if (litenpu_model_load_buffer_shared(dev, mm8,  sz_m8,  &mcfg, dm1, &dm8,  &diag8)  != LITENPU_OK ||
        litenpu_model_load_buffer_shared(dev, mm16, sz_m16, &mcfg, dm1, &dm16, &diag16) != LITENPU_OK ||
        litenpu_model_load_buffer_shared(dev, mm32, sz_m32, &mcfg, dm1, &dm32, &diag32) != LITENPU_OK) {
        fprintf(stderr, "shared tier model load failed\n");
        return 14;
    }
    litenpu_get_device_info(dev, &di3);
    mi_m3 = mallinfo2();
    rss_anon_m3_kb = read_proc_status_kb("RssAnon:");

    model_only_vram_delta = (di1.mem_free_bytes >= di3.mem_free_bytes)
                                ? (di1.mem_free_bytes - di3.mem_free_bytes)
                                : 0ULL;
    model_only_heap_delta = (mi_m3.uordblks >= mi_m1.uordblks)
                                ? (uint64_t)(mi_m3.uordblks - mi_m1.uordblks)
                                : 0ULL;

    if (diag8.required_bytes != 0ULL || diag16.required_bytes != 0ULL || diag32.required_bytes != 0ULL) {
        fprintf(stderr, "expected 0 required_bytes for shared tiers, got %llu/%llu/%llu\n",
                (unsigned long long)diag8.required_bytes,
                (unsigned long long)diag16.required_bytes,
                (unsigned long long)diag32.required_bytes);
        return 15;
    }
    if (model_only_vram_delta != 0ULL) {
        fprintf(stderr, "expected EXACT 0 extra VRAM bytes for 3 shared tiers, got %llu\n",
                (unsigned long long)model_only_vram_delta);
        return 16;
    }

    litenpu_model_destroy(dm32);
    litenpu_model_destroy(dm16);
    litenpu_model_destroy(dm8);
    litenpu_model_destroy(dm1);
    munmap(mm32, sz_m32);
    munmap(mm16, sz_m16);
    munmap(mm8,  sz_m8);
    munmap(mm1,  sz_m1);
    litenpu_close(dev);

    /* Part 2: Adapter C API multi-M lazy loading + mmap + Host RSS + 0 extra weight BO */
    {
        litenpu_ort_kernel_t *kern = NULL;
        litenpu_device_info_t ki_m1, ki_m8, ki_m32, ki_all;
        struct mallinfo2 kmi_m1, kmi_all;
        uint64_t krss_anon_m1_kb, krss_anon_all_kb, krss_vm_all_kb;
        uint64_t k_heap_delta;
        uint64_t k_vram_m1, k_vram_all, k_vram_delta;
        uint64_t base_bo_bytes, t0_bo, t1_bo, t2_bo;
        size_t maps_init_m1, maps_init_other, fds_init;
        size_t maps_after_m8, maps_after_m32, maps_after_m16, maps_after_destroy, fds_after_destroy;
        const int64_t K = 1024, N = 4096;
        float *x_buf = (float *)calloc((size_t)(40 * K), sizeof(float));
        float *y_m1  = (float *)calloc((size_t)(1  * N), sizeof(float));
        float *y_run = (float *)calloc((size_t)(40 * N), sizeof(float));
        litenpu_tensor_view_t inv, outv;
        litenpu_run_stats_t stats;
        int64_t r, c;

        if (!x_buf || !y_m1 || !y_run) {
            return 20;
        }
        /* Fill every row identically so row 0 of M=8/16/32/40 must match M=1 0-ULP! */
        for (c = 0; c < K; ++c) {
            float v = (float)(((int)(c % 29) - 14) * 0.08f);
            for (r = 0; r < 40; ++r) {
                x_buf[r * K + c] = v;
            }
        }

        rc = litenpu_ort_custom_op_create_mtier_files(
            uri, big_dir, "big_m1.pkg.bin",
            tiers, tier_paths, 3u,
            LITENPU_FALLBACK_DISABLED, &kern);
        if (rc != LITENPU_OK || kern == NULL) {
            fprintf(stderr, "create_mtier_files failed: rc=%d\n", rc);
            return 21;
        }
        if (litenpu_ort_custom_op_num_prefill_tiers(kern) != 3u ||
            litenpu_ort_custom_op_loaded_tiers_mask(kern) != 0u ||
            litenpu_ort_custom_op_tier_rows(kern, 0u) != 8u ||
            litenpu_ort_custom_op_tier_rows(kern, 1u) != 16u ||
            litenpu_ort_custom_op_tier_rows(kern, 2u) != 32u) {
            fprintf(stderr, "unexpected initial tier metadata/mask=%u\n",
                    litenpu_ort_custom_op_loaded_tiers_mask(kern));
            return 22;
        }

        maps_init_m1    = count_proc_maps_matching("big_m1.pkg.bin", true);
        maps_init_other = count_proc_maps_matching("big_m8.pkg.bin", false) +
                          count_proc_maps_matching("big_m16.pkg.bin", false) +
                          count_proc_maps_matching("big_m32.pkg.bin", false);
        fds_init        = count_open_fds_matching("big_m");
        if (maps_init_m1 != 1u || maps_init_other != 0u || fds_init != 0u) {
            fprintf(stderr, "init maps/fd mismatch: m1=%zu other=%zu fds=%zu\n",
                    maps_init_m1, maps_init_other, fds_init);
            return 23;
        }

        litenpu_ort_custom_op_get_device_info(kern, &ki_m1);
        k_vram_m1 = ki_m1.mem_total_bytes - ki_m1.mem_free_bytes;
        base_bo_bytes = litenpu_ort_custom_op_model_bo_bytes(kern);
        kmi_m1 = mallinfo2();
        krss_anon_m1_kb = read_proc_status_kb("RssAnon:");

        /* Step 1: M=1 decode -> must NOT load any prefill tier! */
        fill_f32_view(&inv, x_buf, 1, K);
        fill_f32_view(&outv, y_m1, 1, N);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "M=1 compute failed: %s\n", litenpu_ort_custom_op_last_error(kern));
            return 24;
        }
        if (litenpu_ort_custom_op_loaded_tiers_mask(kern) != 0u) {
            fprintf(stderr, "M=1 unexpectedly loaded a prefill tier\n");
            return 25;
        }

        /* Step 2: M=8 -> must load ONLY tier 0 (M=8)! */
        memset(y_run, 0, (size_t)(8 * N) * sizeof(float));
        fill_f32_view(&inv, x_buf, 8, K);
        fill_f32_view(&outv, y_run, 8, N);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "M=8 compute failed: %s\n", litenpu_ort_custom_op_last_error(kern));
            return 26;
        }
        if (litenpu_ort_custom_op_loaded_tiers_mask(kern) != 0x1u) {
            fprintf(stderr, "M=8 loaded mask=%u, expected 0x1\n",
                    litenpu_ort_custom_op_loaded_tiers_mask(kern));
            return 27;
        }
        if (memcmp(y_run, y_m1, (size_t)N * sizeof(float)) != 0 ||
            memcmp(y_run + 7 * N, y_m1, (size_t)N * sizeof(float)) != 0) {
            fprintf(stderr, "M=8 0-ULP mismatch against M=1\n");
            return 28;
        }
        maps_after_m8 = count_proc_maps_matching("big_m8.pkg.bin", true);
        if (maps_after_m8 != 1u ||
            count_proc_maps_matching("big_m16.pkg.bin", false) != 0u ||
            count_proc_maps_matching("big_m32.pkg.bin", false) != 0u) {
            fprintf(stderr, "M=8 lazy mmap check failed\n");
            return 29;
        }
        litenpu_ort_custom_op_get_device_info(kern, &ki_m8);

        /* Step 3: M=32 -> must load ONLY tier 2 (M=32); tier 1 (M=16) STILL unloaded! */
        memset(y_run, 0, (size_t)(32 * N) * sizeof(float));
        fill_f32_view(&inv, x_buf, 32, K);
        fill_f32_view(&outv, y_run, 32, N);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "M=32 compute failed: %s\n", litenpu_ort_custom_op_last_error(kern));
            return 30;
        }
        if (litenpu_ort_custom_op_loaded_tiers_mask(kern) != 0x5u) {
            fprintf(stderr, "M=32 loaded mask=%u, expected 0x5\n",
                    litenpu_ort_custom_op_loaded_tiers_mask(kern));
            return 31;
        }
        if (memcmp(y_run, y_m1, (size_t)N * sizeof(float)) != 0 ||
            memcmp(y_run + 31 * N, y_m1, (size_t)N * sizeof(float)) != 0) {
            fprintf(stderr, "M=32 0-ULP mismatch against M=1\n");
            return 32;
        }
        maps_after_m32 = count_proc_maps_matching("big_m32.pkg.bin", true);
        if (maps_after_m32 != 1u ||
            count_proc_maps_matching("big_m16.pkg.bin", false) != 0u) {
            fprintf(stderr, "M=32 lazy mmap check failed (m16 should remain unloaded)\n");
            return 33;
        }
        litenpu_ort_custom_op_get_device_info(kern, &ki_m32);

        /* Step 4: M=16 -> loads tier 1 (M=16) */
        memset(y_run, 0, (size_t)(16 * N) * sizeof(float));
        fill_f32_view(&inv, x_buf, 16, K);
        fill_f32_view(&outv, y_run, 16, N);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
            fprintf(stderr, "M=16 compute failed: %s\n", litenpu_ort_custom_op_last_error(kern));
            return 34;
        }
        if (litenpu_ort_custom_op_loaded_tiers_mask(kern) != 0x7u) {
            fprintf(stderr, "M=16 loaded mask=%u, expected 0x7\n",
                    litenpu_ort_custom_op_loaded_tiers_mask(kern));
            return 35;
        }
        if (memcmp(y_run, y_m1, (size_t)N * sizeof(float)) != 0 ||
            memcmp(y_run + 15 * N, y_m1, (size_t)N * sizeof(float)) != 0) {
            fprintf(stderr, "M=16 0-ULP mismatch against M=1\n");
            return 36;
        }
        maps_after_m16 = count_proc_maps_matching("big_m16.pkg.bin", true);
        if (maps_after_m16 != 1u) {
            fprintf(stderr, "M=16 mmap missing\n");
            return 37;
        }

        litenpu_ort_custom_op_get_device_info(kern, &ki_all);
        k_vram_all = ki_all.mem_total_bytes - ki_all.mem_free_bytes;
        k_vram_delta = (k_vram_all >= k_vram_m1) ? (k_vram_all - k_vram_m1) : 0ULL;
        t0_bo = litenpu_ort_custom_op_tier_model_bo_bytes(kern, 0u);
        t1_bo = litenpu_ort_custom_op_tier_model_bo_bytes(kern, 1u);
        t2_bo = litenpu_ort_custom_op_tier_model_bo_bytes(kern, 2u);
        kmi_all = mallinfo2();
        krss_anon_all_kb = read_proc_status_kb("RssAnon:");
        krss_vm_all_kb   = read_proc_status_kb("VmRSS:");
        k_heap_delta = (kmi_all.uordblks >= kmi_m1.uordblks)
                           ? (uint64_t)(kmi_all.uordblks - kmi_m1.uordblks)
                           : 0ULL;

        if (t0_bo != 0ULL || t1_bo != 0ULL || t2_bo != 0ULL) {
            fprintf(stderr, "expected 0 extra weight BO bytes for tiers 8/16/32, got %llu/%llu/%llu\n",
                    (unsigned long long)t0_bo, (unsigned long long)t1_bo, (unsigned long long)t2_bo);
            return 38;
        }

        litenpu_ort_custom_op_destroy(kern);
        kern = NULL;
        maps_after_destroy = count_proc_maps_matching("big_m", false);
        fds_after_destroy  = count_open_fds_matching("big_m");
        if (maps_after_destroy != 0u || fds_after_destroy != 0u) {
            fprintf(stderr, "leak after destroy: maps=%zu fds=%zu\n",
                    maps_after_destroy, fds_after_destroy);
            return 39;
        }

        free(x_buf);
        free(y_m1);
        free(y_run);

        /* Write structured metrics JSON for Python assertions & reporting. */
        {
            FILE *jf = fopen(json_out_path, "w");
            if (jf == NULL) {
                return 40;
            }
            fprintf(
                jf,
                "{\n"
                "  \"pkg_size_bytes\": {\"m1\": %zu, \"m8\": %zu, \"m16\": %zu, \"m32\": %zu, \"tiers_3_sum\": %zu},\n"
                "  \"model_only_shared\": {\n"
                "    \"base_model_bo_bytes\": %llu,\n"
                "    \"tier_required_bytes\": [%llu, %llu, %llu],\n"
                "    \"extra_vram_bytes\": %llu,\n"
                "    \"heap_uordblks_delta_bytes\": %llu,\n"
                "    \"rss_anon_delta_bytes\": %llu\n"
                "  },\n"
                "  \"mtier_kernel\": {\n"
                "    \"base_model_bo_bytes\": %llu,\n"
                "    \"tier_model_bo_bytes\": [%llu, %llu, %llu],\n"
                "    \"vram_used_after_m1_bytes\": %llu,\n"
                "    \"vram_used_after_3_tiers_bytes\": %llu,\n"
                "    \"vram_delta_3_tiers_bytes\": %llu,\n"
                "    \"heap_uordblks_delta_bytes\": %llu,\n"
                "    \"rss_anon_delta_bytes\": %llu,\n"
                "    \"vm_rss_after_3_tiers_bytes\": %llu,\n"
                "    \"maps_after_destroy\": %zu,\n"
                "    \"fds_after_destroy\": %zu\n"
                "  }\n"
                "}\n",
                sz_m1, sz_m8, sz_m16, sz_m32, (sz_m8 + sz_m16 + sz_m32),
                (unsigned long long)diag1.required_bytes,
                (unsigned long long)diag8.required_bytes,
                (unsigned long long)diag16.required_bytes,
                (unsigned long long)diag32.required_bytes,
                (unsigned long long)model_only_vram_delta,
                (unsigned long long)model_only_heap_delta,
                (unsigned long long)((rss_anon_m3_kb >= rss_anon_m1_kb) ? ((rss_anon_m3_kb - rss_anon_m1_kb) * 1024ULL) : 0ULL),
                (unsigned long long)base_bo_bytes,
                (unsigned long long)t0_bo, (unsigned long long)t1_bo, (unsigned long long)t2_bo,
                (unsigned long long)k_vram_m1,
                (unsigned long long)k_vram_all,
                (unsigned long long)k_vram_delta,
                (unsigned long long)k_heap_delta,
                (unsigned long long)((krss_anon_all_kb >= krss_anon_m1_kb) ? ((krss_anon_all_kb - krss_anon_m1_kb) * 1024ULL) : 0ULL),
                (unsigned long long)(krss_vm_all_kb * 1024ULL),
                maps_after_destroy,
                fds_after_destroy
            );
            fclose(jf);
        }
    }
    return 0;
}

static int run_qkv_direct_c_parity(const char *qkv_dir, const char *uri)
{
    const int64_t tiers[3] = {8, 16, 32};
    const char *tier_paths[3] = {"pre_m8.pkg.bin", "pre_m16.pkg.bin", "pre_m32.pkg.bin"};
    const int64_t test_ms[7] = {1, 5, 8, 16, 32, 33, 40};
    const uint32_t expected_masks[7] = {0x0u, 0x1u, 0x1u, 0x3u, 0x7u, 0x7u, 0x7u};
    const int64_t d_model = 128, d_kv = 64;
    litenpu_ort_kernel_t *kern = NULL;
    size_t idx;
    int rc;

    rc = litenpu_ort_custom_op_create_mtier_files(
        uri, qkv_dir, "pre_m1.pkg.bin",
        tiers, tier_paths, 3u,
        LITENPU_FALLBACK_DISABLED, &kern);
    if (rc != LITENPU_OK || kern == NULL) {
        fprintf(stderr, "qkv create_mtier_files failed: %d\n", rc);
        return 50;
    }

    for (idx = 0u; idx < 7u; ++idx) {
        int64_t m = test_ms[idx];
        char p_x[512], p_q[512], p_k[512], p_v[512];
        size_t bx = 0u, bq = 0u, bk = 0u, bv = 0u;
        uint8_t *x_raw, *q_ref, *k_ref, *v_ref;
        float *q_got, *k_got, *v_got;
        litenpu_tensor_view_t inv;
        litenpu_tensor_view_t outv[3];
        litenpu_run_stats_t stats;

        snprintf(p_x, sizeof(p_x), "%s/gold_m%lld_x.bin", qkv_dir, (long long)m);
        snprintf(p_q, sizeof(p_q), "%s/gold_m%lld_q.bin", qkv_dir, (long long)m);
        snprintf(p_k, sizeof(p_k), "%s/gold_m%lld_k.bin", qkv_dir, (long long)m);
        snprintf(p_v, sizeof(p_v), "%s/gold_m%lld_v.bin", qkv_dir, (long long)m);

        x_raw = read_raw_file(p_x, &bx);
        q_ref = read_raw_file(p_q, &bq);
        k_ref = read_raw_file(p_k, &bk);
        v_ref = read_raw_file(p_v, &bv);
        q_got = (float *)calloc((size_t)(m * d_model), sizeof(float));
        k_got = (float *)calloc((size_t)(m * d_kv), sizeof(float));
        v_got = (float *)calloc((size_t)(m * d_kv), sizeof(float));
        if (!x_raw || !q_ref || !k_ref || !v_ref || !q_got || !k_got || !v_got) {
            return 51;
        }

        fill_f32_view(&inv, (float *)x_raw, m, d_model);
        fill_f32_view(&outv[0], q_got, m, d_model);
        fill_f32_view(&outv[1], k_got, m, d_kv);
        fill_f32_view(&outv[2], v_got, m, d_kv);

        rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, outv, 3u, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "qkv M=%lld compute failed: %s\n",
                    (long long)m, litenpu_ort_custom_op_last_error(kern));
            return 52;
        }
        if (litenpu_ort_custom_op_loaded_tiers_mask(kern) != expected_masks[idx]) {
            fprintf(stderr, "qkv M=%lld loaded_mask=%u, expected=%u\n",
                    (long long)m,
                    litenpu_ort_custom_op_loaded_tiers_mask(kern),
                    expected_masks[idx]);
            return 53;
        }
        if (memcmp(q_got, q_ref, bq) != 0 ||
            memcmp(k_got, k_ref, bk) != 0 ||
            memcmp(v_got, v_ref, bv) != 0) {
            fprintf(stderr, "qkv M=%lld 0-ULP mismatch!\n", (long long)m);
            return 54;
        }
        free(x_raw);
        free(q_ref);
        free(k_ref);
        free(v_ref);
        free(q_got);
        free(k_got);
        free(v_got);
    }

    if (litenpu_ort_custom_op_tier_model_bo_bytes(kern, 0u) != 0ULL ||
        litenpu_ort_custom_op_tier_model_bo_bytes(kern, 1u) != 0ULL ||
        litenpu_ort_custom_op_tier_model_bo_bytes(kern, 2u) != 0ULL) {
        fprintf(stderr, "qkv expected 0 extra weight BO bytes across all tiers\n");
        return 55;
    }

    litenpu_ort_custom_op_destroy(kern);
    if (count_proc_maps_matching("pre_m", false) != 0u ||
        count_open_fds_matching("pre_m") != 0u) {
        fprintf(stderr, "qkv mmap/fd leak after destroy\n");
        return 56;
    }
    return 0;
}

int main(int argc, char **argv)
{
    int rc;
    if (argc != 5) {
        fprintf(stderr, "usage: %s <big_dir> <qkv_dir> <uri> <json_out>\n", argv[0]);
        return 2;
    }
    rc = run_big_mtier_rss_vram_gate(argv[1], argv[3], argv[4]);
    if (rc != 0) {
        return rc;
    }
    rc = run_qkv_direct_c_parity(argv[2], argv[3]);
    if (rc != 0) {
        return rc;
    }
    printf("DIRECT_C_RSS_VRAM_PARITY_PASS\n");
    return 0;
}
"""


def _c_asan_safety_probe_source() -> str:
    """Strict C99 ASAN+UBSAN+LSAN safety harness testing:
      1. Donor destroyed BEFORE borrower (0 UAF, 0-ULP, 0 mmap/FD/BO/heap leaks).
      2. Borrower destroyed BEFORE donor (0 UAF, 0-ULP, 0 mmap/FD/BO/heap leaks).
      3. Different-weight tier negative (does NOT share weight BO, independent alloc, 0-ULP).
      4. Cross-device donor negative (`LITENPU_ERR_INVALID_ARG`).
      5. 4-thread concurrent lazy tier loading race (0 race, 0 double-load, 0-ULP, 0 leaks).
      6. Direct C API invalid tiers & path-traversal rejection matrix.
    """
    return r"""
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include <dirent.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "litenpu.h"
#include "litenpu_ort_custom_op.h"

static void build_proc_self_path(char *dst, size_t cap, const char *leaf)
{
    snprintf(dst, cap, "%c%s%c%s%c%s", '/', "proc", '/', "self", '/', leaf);
}

static size_t count_proc_maps_matching(const char *substr, bool require_ro_private)
{
    char maps_path[64];
    FILE *f;
    char line[1024];
    size_t hits = 0u;
    build_proc_self_path(maps_path, sizeof(maps_path), "maps");
    f = fopen(maps_path, "r");
    if (f == NULL) {
        return 0u;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
        if (strstr(line, substr) != NULL) {
            if (!require_ro_private || strstr(line, " r--p ") != NULL) {
                hits += 1u;
            }
        }
    }
    fclose(f);
    return hits;
}

static size_t count_open_fds_matching(const char *substr)
{
    char fd_dir[64];
    DIR *d;
    struct dirent *ent;
    size_t hits = 0u;
    build_proc_self_path(fd_dir, sizeof(fd_dir), "fd");
    d = opendir(fd_dir);
    if (d == NULL) {
        return 0u;
    }
    while ((ent = readdir(d)) != NULL) {
        char link_path[512];
        char target[1024];
        ssize_t n;
        if (ent->d_name[0] == '.') {
            continue;
        }
        snprintf(link_path, sizeof(link_path), "%s%c%s", fd_dir, '/', ent->d_name);
        n = readlink(link_path, target, sizeof(target) - 1u);
        if (n > 0) {
            target[n] = '\0';
            if (strstr(target, substr) != NULL) {
                hits += 1u;
            }
        }
    }
    closedir(d);
    return hits;
}

static uint8_t *read_raw_file(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static void fill_f32_view(litenpu_tensor_view_t *v, float *ptr, int64_t rows, int64_t cols)
{
    litenpu_tensor_view_init(v);
    v->data     = ptr;
    v->dtype    = (uint8_t)LITENPU_DTYPE_FP32;
    v->layout   = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim     = 2u;
    v->shape[0] = rows;
    v->shape[1] = cols;
}

typedef struct race_arg {
    pthread_barrier_t    *barrier;
    litenpu_ort_kernel_t *kern;
    int64_t               m_rows;
    const float          *x_in;
    const float          *q_ref;
    const float          *k_ref;
    const float          *v_ref;
    size_t                bq;
    size_t                bk;
    size_t                bv;
    int                   ok;
} race_arg_t;

static void *race_worker(void *p)
{
    race_arg_t *a = (race_arg_t *)p;
    const int64_t d_model = 128, d_kv = 64;
    float *q_got = (float *)calloc((size_t)(a->m_rows * d_model), sizeof(float));
    float *k_got = (float *)calloc((size_t)(a->m_rows * d_kv), sizeof(float));
    float *v_got = (float *)calloc((size_t)(a->m_rows * d_kv), sizeof(float));
    int iter;
    a->ok = 1;
    if (!q_got || !k_got || !v_got) {
        a->ok = 0;
        free(q_got);
        free(k_got);
        free(v_got);
        return NULL;
    }

    pthread_barrier_wait(a->barrier);
    for (iter = 0; iter < 4; ++iter) {
        litenpu_tensor_view_t inv;
        litenpu_tensor_view_t outv[3];
        litenpu_run_stats_t stats;
        int rc;
        memset(q_got, 0, a->bq);
        memset(k_got, 0, a->bk);
        memset(v_got, 0, a->bv);
        fill_f32_view(&inv, (float *)(uintptr_t)a->x_in, a->m_rows, d_model);
        fill_f32_view(&outv[0], q_got, a->m_rows, d_model);
        fill_f32_view(&outv[1], k_got, a->m_rows, d_kv);
        fill_f32_view(&outv[2], v_got, a->m_rows, d_kv);
        rc = litenpu_ort_custom_op_compute(a->kern, &inv, 1u, outv, 3u, &stats);
        if (rc != LITENPU_OK ||
            memcmp(q_got, a->q_ref, a->bq) != 0 ||
            memcmp(k_got, a->k_ref, a->bk) != 0 ||
            memcmp(v_got, a->v_ref, a->bv) != 0) {
            a->ok = 0;
            break;
        }
    }
    free(q_got);
    free(k_got);
    free(v_got);
    return NULL;
}

int main(int argc, char **argv)
{
    const char *qkv_dir;
    const char *uri = "mock://2?features=15&onchip_kb=64";
    const char *uri_other = "mock://1?features=15&onchip_kb=64";
    const int64_t d_model = 128, d_kv = 64;
    char p_m1[512], p_m8[512], p_m8_diff[512];
    char p_x1[512], p_q1[512], p_k1[512], p_v1[512];
    char p_x8[512], p_q8[512], p_k8[512], p_v8[512];
    char p_q8_diff[512], p_k8_diff[512], p_v8_diff[512];
    char p_x5[512], p_q5[512], p_k5[512], p_v5[512];
    char p_x16[512], p_q16[512], p_k16[512], p_v16[512];
    char p_x32[512], p_q32[512], p_k32[512], p_v32[512];
    uint8_t *x1, *q1, *k1, *v1;
    uint8_t *x8, *q8, *k8, *v8;
    uint8_t *q8_diff, *k8_diff, *v8_diff;
    uint8_t *x5, *q5, *k5, *v5;
    uint8_t *x16, *q16, *k16, *v16;
    uint8_t *x32, *q32, *k32, *v32;
    size_t bx1, bq1, bk1, bv1;
    size_t bx8, bq8, bk8, bv8;
    size_t bq8d, bk8d, bv8d;
    size_t bx5, bq5, bk5, bv5;
    size_t bx16, bq16, bk16, bv16;
    size_t bx32, bq32, bk32, bv32;
    int rc;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <qkv_dir>\n", argv[0]);
        return 2;
    }
    qkv_dir = argv[1];

    snprintf(p_m1,      sizeof(p_m1),      "%s/pre_m1.pkg.bin",      qkv_dir);
    snprintf(p_m8,      sizeof(p_m8),      "%s/pre_m8.pkg.bin",      qkv_dir);
    snprintf(p_m8_diff, sizeof(p_m8_diff), "%s/pre_m8_diff.pkg.bin", qkv_dir);

    snprintf(p_x1,  sizeof(p_x1),  "%s/gold_m1_x.bin",  qkv_dir);
    snprintf(p_q1,  sizeof(p_q1),  "%s/gold_m1_q.bin",  qkv_dir);
    snprintf(p_k1,  sizeof(p_k1),  "%s/gold_m1_k.bin",  qkv_dir);
    snprintf(p_v1,  sizeof(p_v1),  "%s/gold_m1_v.bin",  qkv_dir);

    snprintf(p_x8,  sizeof(p_x8),  "%s/gold_m8_x.bin",  qkv_dir);
    snprintf(p_q8,  sizeof(p_q8),  "%s/gold_m8_q.bin",  qkv_dir);
    snprintf(p_k8,  sizeof(p_k8),  "%s/gold_m8_k.bin",  qkv_dir);
    snprintf(p_v8,  sizeof(p_v8),  "%s/gold_m8_v.bin",  qkv_dir);

    snprintf(p_q8_diff, sizeof(p_q8_diff), "%s/gold_m8_diff_q.bin", qkv_dir);
    snprintf(p_k8_diff, sizeof(p_k8_diff), "%s/gold_m8_diff_k.bin", qkv_dir);
    snprintf(p_v8_diff, sizeof(p_v8_diff), "%s/gold_m8_diff_v.bin", qkv_dir);

    snprintf(p_x5,  sizeof(p_x5),  "%s/gold_m5_x.bin",  qkv_dir);
    snprintf(p_q5,  sizeof(p_q5),  "%s/gold_m5_q.bin",  qkv_dir);
    snprintf(p_k5,  sizeof(p_k5),  "%s/gold_m5_k.bin",  qkv_dir);
    snprintf(p_v5,  sizeof(p_v5),  "%s/gold_m5_v.bin",  qkv_dir);

    snprintf(p_x16, sizeof(p_x16), "%s/gold_m16_x.bin", qkv_dir);
    snprintf(p_q16, sizeof(p_q16), "%s/gold_m16_q.bin", qkv_dir);
    snprintf(p_k16, sizeof(p_k16), "%s/gold_m16_k.bin", qkv_dir);
    snprintf(p_v16, sizeof(p_v16), "%s/gold_m16_v.bin", qkv_dir);

    snprintf(p_x32, sizeof(p_x32), "%s/gold_m32_x.bin", qkv_dir);
    snprintf(p_q32, sizeof(p_q32), "%s/gold_m32_q.bin", qkv_dir);
    snprintf(p_k32, sizeof(p_k32), "%s/gold_m32_k.bin", qkv_dir);
    snprintf(p_v32, sizeof(p_v32), "%s/gold_m32_v.bin", qkv_dir);

    x1 = read_raw_file(p_x1, &bx1); q1 = read_raw_file(p_q1, &bq1);
    k1 = read_raw_file(p_k1, &bk1); v1 = read_raw_file(p_v1, &bv1);
    x8 = read_raw_file(p_x8, &bx8); q8 = read_raw_file(p_q8, &bq8);
    k8 = read_raw_file(p_k8, &bk8); v8 = read_raw_file(p_v8, &bv8);
    q8_diff = read_raw_file(p_q8_diff, &bq8d);
    k8_diff = read_raw_file(p_k8_diff, &bk8d);
    v8_diff = read_raw_file(p_v8_diff, &bv8d);
    x5 = read_raw_file(p_x5, &bx5); q5 = read_raw_file(p_q5, &bq5);
    k5 = read_raw_file(p_k5, &bk5); v5 = read_raw_file(p_v5, &bv5);
    x16 = read_raw_file(p_x16, &bx16); q16 = read_raw_file(p_q16, &bq16);
    k16 = read_raw_file(p_k16, &bk16); v16 = read_raw_file(p_v16, &bv16);
    x32 = read_raw_file(p_x32, &bx32); q32 = read_raw_file(p_q32, &bq32);
    k32 = read_raw_file(p_k32, &bk32); v32 = read_raw_file(p_v32, &bv32);
    if (!x1 || !q1 || !k1 || !v1 || !x8 || !q8 || !k8 || !v8 ||
        !q8_diff || !k8_diff || !v8_diff ||
        !x5 || !q5 || !k5 || !v5 || !x16 || !q16 || !k16 || !v16 ||
        !x32 || !q32 || !k32 || !v32) {
        fprintf(stderr, "failed reading golden fixtures\n");
        return 10;
    }

    /* 1. Donor destroyed BEFORE Borrower (refcounted mmap & deferred donor model finalize) */
    {
        litenpu_ort_kernel_t *donor = NULL;
        litenpu_ort_kernel_t *borrower = NULL;
        float *qo = (float *)calloc((size_t)(8 * d_model), sizeof(float));
        float *ko = (float *)calloc((size_t)(8 * d_kv), sizeof(float));
        float *vo = (float *)calloc((size_t)(8 * d_kv), sizeof(float));
        litenpu_tensor_view_t inv, outv[3];
        litenpu_run_stats_t stats;

        if (litenpu_ort_custom_op_create_from_file_shared(
                uri, p_m1, LITENPU_FALLBACK_DISABLED, NULL, &donor) != LITENPU_OK) {
            return 11;
        }
        if (litenpu_ort_custom_op_create_from_file_shared(
                uri, p_m8, LITENPU_FALLBACK_DISABLED, donor, &borrower) != LITENPU_OK) {
            return 12;
        }
        if (litenpu_ort_custom_op_model_bo_bytes(donor) == 0ULL ||
            litenpu_ort_custom_op_model_bo_bytes(borrower) != 0ULL) {
            fprintf(stderr, "donor/borrower BO bytes mismatch\n");
            return 13;
        }

        /* Destroy donor FIRST while borrower is alive! */
        litenpu_ort_custom_op_destroy(donor);
        donor = NULL;

        /* Donor mmap MUST remain mapped because borrower holds a ref! */
        if (count_proc_maps_matching("pre_m1.pkg.bin", true) != 1u ||
            count_proc_maps_matching("pre_m8.pkg.bin", true) != 1u) {
            fprintf(stderr, "donor mmap prematurely unmapped while borrower alive\n");
            return 14;
        }

        fill_f32_view(&inv, (float *)x8, 8, d_model);
        fill_f32_view(&outv[0], qo, 8, d_model);
        fill_f32_view(&outv[1], ko, 8, d_kv);
        fill_f32_view(&outv[2], vo, 8, d_kv);
        rc = litenpu_ort_custom_op_compute(borrower, &inv, 1u, outv, 3u, &stats);
        if (rc != LITENPU_OK ||
            memcmp(qo, q8, bq8) != 0 ||
            memcmp(ko, k8, bk8) != 0 ||
            memcmp(vo, v8, bv8) != 0) {
            fprintf(stderr, "borrower compute failed after donor destroy (rc=%d)\n", rc);
            return 15;
        }

        /* Now destroy borrower -> BOTH mmaps must be unmapped, 0 leaks! */
        litenpu_ort_custom_op_destroy(borrower);
        borrower = NULL;
        free(qo); free(ko); free(vo);
        if (count_proc_maps_matching("pre_m", false) != 0u ||
            count_open_fds_matching("pre_m") != 0u) {
            fprintf(stderr, "donor-first destroy leaked mmap or fd\n");
            return 16;
        }
    }

    /* 2. Borrower destroyed BEFORE Donor */
    {
        litenpu_ort_kernel_t *donor = NULL;
        litenpu_ort_kernel_t *borrower = NULL;
        float *qo = (float *)calloc((size_t)(1 * d_model), sizeof(float));
        float *ko = (float *)calloc((size_t)(1 * d_kv), sizeof(float));
        float *vo = (float *)calloc((size_t)(1 * d_kv), sizeof(float));
        litenpu_tensor_view_t inv, outv[3];
        litenpu_run_stats_t stats;

        if (litenpu_ort_custom_op_create_from_file_shared(
                uri, p_m1, LITENPU_FALLBACK_DISABLED, NULL, &donor) != LITENPU_OK ||
            litenpu_ort_custom_op_create_from_file_shared(
                uri, p_m8, LITENPU_FALLBACK_DISABLED, donor, &borrower) != LITENPU_OK) {
            return 20;
        }
        litenpu_ort_custom_op_destroy(borrower);
        borrower = NULL;
        if (count_proc_maps_matching("pre_m8.pkg.bin", false) != 0u ||
            count_proc_maps_matching("pre_m1.pkg.bin", true) != 1u) {
            fprintf(stderr, "borrower-first destroy mapping state unexpected\n");
            return 21;
        }
        fill_f32_view(&inv, (float *)x1, 1, d_model);
        fill_f32_view(&outv[0], qo, 1, d_model);
        fill_f32_view(&outv[1], ko, 1, d_kv);
        fill_f32_view(&outv[2], vo, 1, d_kv);
        rc = litenpu_ort_custom_op_compute(donor, &inv, 1u, outv, 3u, &stats);
        if (rc != LITENPU_OK ||
            memcmp(qo, q1, bq1) != 0 ||
            memcmp(ko, k1, bk1) != 0 ||
            memcmp(vo, v1, bv1) != 0) {
            fprintf(stderr, "donor compute failed after borrower destroy\n");
            return 22;
        }
        litenpu_ort_custom_op_destroy(donor);
        donor = NULL;
        free(qo); free(ko); free(vo);
        if (count_proc_maps_matching("pre_m", false) != 0u ||
            count_open_fds_matching("pre_m") != 0u) {
            fprintf(stderr, "borrower-first destroy leaked mmap or fd\n");
            return 23;
        }
    }

    /* 3. Different-weight tier negative (must NOT borrow donor weight BO; 0-ULP on diff weights!) */
    {
        const int64_t tiers[2] = {8, 16};
        const char *tier_paths[2] = {"pre_m8_diff.pkg.bin", "pre_m16.pkg.bin"};
        litenpu_ort_kernel_t *kern = NULL;
        float *qo = (float *)calloc((size_t)(16 * d_model), sizeof(float));
        float *ko = (float *)calloc((size_t)(16 * d_kv), sizeof(float));
        float *vo = (float *)calloc((size_t)(16 * d_kv), sizeof(float));
        litenpu_tensor_view_t inv, outv[3];
        litenpu_run_stats_t stats;

        if (litenpu_ort_custom_op_create_mtier_files(
                uri, qkv_dir, "pre_m1.pkg.bin", tiers, tier_paths, 2u,
                LITENPU_FALLBACK_DISABLED, &kern) != LITENPU_OK) {
            return 30;
        }
        fill_f32_view(&inv, (float *)x8, 8, d_model);
        fill_f32_view(&outv[0], qo, 8, d_model);
        fill_f32_view(&outv[1], ko, 8, d_kv);
        fill_f32_view(&outv[2], vo, 8, d_kv);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, outv, 3u, &stats) != LITENPU_OK) {
            return 31;
        }
        /* Tier 0 has different weights -> MUST allocate independent BO (>0), match diff golden! */
        if (litenpu_ort_custom_op_tier_model_bo_bytes(kern, 0u) == 0ULL) {
            fprintf(stderr, "different-weight tier erroneously shared donor weight BO!\n");
            return 32;
        }
        if (memcmp(qo, q8_diff, bq8d) != 0 ||
            memcmp(ko, k8_diff, bk8d) != 0 ||
            memcmp(vo, v8_diff, bv8d) != 0) {
            fprintf(stderr, "different-weight tier output did not match its own weights!\n");
            return 33;
        }
        if (memcmp(qo, q8, bq8) == 0) {
            fprintf(stderr, "different-weight tier unexpectedly produced donor weights output!\n");
            return 34;
        }
        /* Tier 1 has identical weights -> MUST share donor weight BO (==0)! */
        fill_f32_view(&inv, (float *)x16, 16, d_model);
        fill_f32_view(&outv[0], qo, 16, d_model);
        fill_f32_view(&outv[1], ko, 16, d_kv);
        fill_f32_view(&outv[2], vo, 16, d_kv);
        if (litenpu_ort_custom_op_compute(kern, &inv, 1u, outv, 3u, &stats) != LITENPU_OK) {
            return 35;
        }
        if (litenpu_ort_custom_op_tier_model_bo_bytes(kern, 1u) != 0ULL ||
            memcmp(qo, q16, bq16) != 0 ||
            memcmp(ko, k16, bk16) != 0 ||
            memcmp(vo, v16, bv16) != 0) {
            fprintf(stderr, "same-weight sibling tier 1 failed sharing or parity!\n");
            return 36;
        }
        litenpu_ort_custom_op_destroy(kern);
        free(qo); free(ko); free(vo);
    }

    /* 4. Cross-device donor negative */
    {
        litenpu_ort_kernel_t *donor = NULL;
        litenpu_ort_kernel_t *bad = NULL;
        if (litenpu_ort_custom_op_create_from_file_shared(
                uri, p_m1, LITENPU_FALLBACK_DISABLED, NULL, &donor) != LITENPU_OK) {
            return 40;
        }
        rc = litenpu_ort_custom_op_create_from_file_shared(
            uri_other, p_m8, LITENPU_FALLBACK_DISABLED, donor, &bad);
        if (rc != LITENPU_ERR_INVALID_ARG || bad != NULL) {
            fprintf(stderr, "expected LITENPU_ERR_INVALID_ARG for cross-device donor, got %d\n", rc);
            litenpu_ort_custom_op_destroy(bad);
            litenpu_ort_custom_op_destroy(donor);
            return 41;
        }
        litenpu_ort_custom_op_destroy(donor);
    }

    /* 5. Concurrent 4-thread lazy tier loading race */
    {
        const int64_t tiers[3] = {8, 16, 32};
        const char *tier_paths[3] = {"pre_m8.pkg.bin", "pre_m16.pkg.bin", "pre_m32.pkg.bin"};
        litenpu_ort_kernel_t *kern = NULL;
        pthread_barrier_t barrier;
        pthread_t th[4];
        race_arg_t args[4];
        int i;

        if (litenpu_ort_custom_op_create_mtier_files(
                uri, qkv_dir, "pre_m1.pkg.bin", tiers, tier_paths, 3u,
                LITENPU_FALLBACK_DISABLED, &kern) != LITENPU_OK) {
            return 50;
        }
        pthread_barrier_init(&barrier, NULL, 4u);
        args[0] = (race_arg_t){&barrier, kern,  5, (const float *)x5,  (const float *)q5,  (const float *)k5,  (const float *)v5,  bq5,  bk5,  bv5,  0};
        args[1] = (race_arg_t){&barrier, kern,  8, (const float *)x8,  (const float *)q8,  (const float *)k8,  (const float *)v8,  bq8,  bk8,  bv8,  0};
        args[2] = (race_arg_t){&barrier, kern, 16, (const float *)x16, (const float *)q16, (const float *)k16, (const float *)v16, bq16, bk16, bv16, 0};
        args[3] = (race_arg_t){&barrier, kern, 32, (const float *)x32, (const float *)q32, (const float *)k32, (const float *)v32, bq32, bk32, bv32, 0};

        for (i = 0; i < 4; ++i) {
            if (pthread_create(&th[i], NULL, race_worker, &args[i]) != 0) {
                return 51;
            }
        }
        for (i = 0; i < 4; ++i) {
            pthread_join(th[i], NULL);
            if (!args[i].ok) {
                fprintf(stderr, "concurrent race thread %d failed\n", i);
                return 52;
            }
        }
        pthread_barrier_destroy(&barrier);
        if (litenpu_ort_custom_op_loaded_tiers_mask(kern) != 0x7u ||
            litenpu_ort_custom_op_tier_model_bo_bytes(kern, 0u) != 0ULL ||
            litenpu_ort_custom_op_tier_model_bo_bytes(kern, 1u) != 0ULL ||
            litenpu_ort_custom_op_tier_model_bo_bytes(kern, 2u) != 0ULL) {
            fprintf(stderr, "concurrent lazy load post-state invalid\n");
            return 53;
        }
        litenpu_ort_custom_op_destroy(kern);
    }

    /* 6. Direct C API invalid tiers & path-traversal rejection negatives */
    {
        litenpu_ort_kernel_t *bad = NULL;
        const int64_t bad_unsorted[2] = {16, 8};
        const int64_t bad_dup[2]      = {8, 8};
        const int64_t bad_one[1]      = {1};
        const int64_t bad_too_many[8] = {2, 4, 6, 8, 12, 16, 24, 32};
        const int64_t ok_t[1]         = {8};
        const char *ok_p[2]           = {"pre_m8.pkg.bin", "pre_m16.pkg.bin"};
        const char *many_p[8]         = {"a","b","c","d","e","f","g","h"};
        const char *bad_paths[5]      = {
            "../pre_m8.pkg.bin",
            "sub/../pre_m8.pkg.bin",
            "a\\pre_m8.pkg.bin",
            "C:pre_m8.pkg.bin",
            ""
        };
        int i;

        if (litenpu_ort_custom_op_create_mtier_files(uri, qkv_dir, "pre_m1.pkg.bin", bad_unsorted, ok_p, 2u, LITENPU_FALLBACK_DISABLED, &bad) != LITENPU_ERR_INVALID_ARG ||
            litenpu_ort_custom_op_create_mtier_files(uri, qkv_dir, "pre_m1.pkg.bin", bad_dup,      ok_p, 2u, LITENPU_FALLBACK_DISABLED, &bad) != LITENPU_ERR_INVALID_ARG ||
            litenpu_ort_custom_op_create_mtier_files(uri, qkv_dir, "pre_m1.pkg.bin", bad_one,      ok_p, 1u, LITENPU_FALLBACK_DISABLED, &bad) != LITENPU_ERR_INVALID_ARG ||
            litenpu_ort_custom_op_create_mtier_files(uri, qkv_dir, "pre_m1.pkg.bin", bad_too_many, many_p, 8u, LITENPU_FALLBACK_DISABLED, &bad) != LITENPU_ERR_INVALID_ARG) {
            fprintf(stderr, "invalid prefill_m_tiers not rejected\n");
            return 60;
        }
        for (i = 0; i < 5; ++i) {
            const char *bp[1] = {bad_paths[i]};
            if (litenpu_ort_custom_op_create_mtier_files(
                    uri, qkv_dir, "pre_m1.pkg.bin", ok_t, bp, 1u,
                    LITENPU_FALLBACK_DISABLED, &bad) != LITENPU_ERR_INVALID_ARG) {
                fprintf(stderr, "bad path #%d not rejected\n", i);
                return 61;
            }
        }
    }

    free(x1); free(q1); free(k1); free(v1);
    free(x8); free(q8); free(k8); free(v8);
    free(q8_diff); free(k8_diff); free(v8_diff);
    free(x5); free(q5); free(k5); free(v5);
    free(x16); free(q16); free(k16); free(v16);
    free(x32); free(q32); free(k32); free(v32);

    if (count_proc_maps_matching("pre_m", false) != 0u ||
        count_open_fds_matching("pre_m") != 0u) {
        fprintf(stderr, "residual mmap/fd leak at process exit\n");
        return 70;
    }
    printf("ASAN_UBSAN_SAFETY_PASS\n");
    return 0;
}
"""


class TestPF1A32MTierMmapRss(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.env = get_tool_env()
        cls.work = Path(get_build_dir()) / "test_pf1_a3_2_mtier_mmap_rss"
        if cls.work.exists():
            shutil.rmtree(cls.work)
        cls.work.mkdir(parents=True)

        # Build fresh mock driver + liblitenpu_ort.so
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"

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

        # 1. Compile PreAttn_QKV multi-M tier family {1, 8, 16, 32} + different-weight M=8 + goldens
        cls.d_model = 128
        cls.d_kv = 64
        rng = np.random.default_rng(3201)
        cls.qkv_params = {
            "rms_w": rng.uniform(0.7, 1.3, size=(cls.d_model,)).astype(np.float32),
            "wq": rng.normal(0.0, 0.12, size=(cls.d_model, cls.d_model)).astype(np.float32),
            "wk": rng.normal(0.0, 0.12, size=(cls.d_kv, cls.d_model)).astype(np.float32),
            "wv": rng.normal(0.0, 0.12, size=(cls.d_kv, cls.d_model)).astype(np.float32),
        }
        rng_diff = np.random.default_rng(9999)
        cls.qkv_diff_params = {
            "rms_w": cls.qkv_params["rms_w"].copy(),
            "wq": rng_diff.normal(0.0, 0.12, size=(cls.d_model, cls.d_model)).astype(np.float32),
            "wk": rng_diff.normal(0.0, 0.12, size=(cls.d_kv, cls.d_model)).astype(np.float32),
            "wv": rng_diff.normal(0.0, 0.12, size=(cls.d_kv, cls.d_model)).astype(np.float32),
        }

        cls.qkv_dir = cls.work / "qkv_pkgs"
        cls.qkv_dir.mkdir(parents=True)
        cls.qkv_pkgs: dict[int, bytes] = {}
        for m in (1, 8, 16, 32):
            res = pb.compile_onnx_to_v6_package(
                _build_pre_attn_island_onnx(m, cls.d_model, cls.d_kv, cls.qkv_params),
                hw_config=cls.hw_cfg,
                output_pkg_path=str(cls.qkv_dir / f"pre_m{m}.pkg.bin"),
            )
            assert_pure_hw_package(res, f"pre_m{m}")
            cls.qkv_pkgs[m] = res.pkg_bytes

        # Different-weight M=8 tier (same IO shape/scale/quant, distinct weights)
        res_diff_m1 = pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(1, cls.d_model, cls.d_kv, cls.qkv_diff_params),
            hw_config=cls.hw_cfg,
        )
        res_diff_m8 = pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(8, cls.d_model, cls.d_kv, cls.qkv_diff_params),
            hw_config=cls.hw_cfg,
            output_pkg_path=str(cls.qkv_dir / "pre_m8_diff.pkg.bin"),
        )
        assert_pure_hw_package(res_diff_m8, "pre_m8_diff")
        cls.qkv_diff_m1_bytes = res_diff_m1.pkg_bytes

        # Bad quant-scale M=32 for legacy rejection check
        pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(32, cls.d_model, cls.d_kv, cls.qkv_params, x_in_scale=0.08),
            hw_config=cls.hw_cfg,
            output_pkg_path=str(cls.qkv_dir / "pre_m32_bad_scale.pkg.bin"),
        )

        # Save golden binary vectors for C tests (M in {1, 5, 8, 16, 32, 33, 40})
        rng_in = np.random.default_rng(7711)
        cls.qkv_goldens: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for m in (1, 5, 8, 16, 32, 33, 40):
            x = rng_in.uniform(-1.6, 1.6, size=(m, cls.d_model)).astype(np.float32)
            q_ref, k_ref, v_ref = _run_golden_multi_row(
                cls.qkv_pkgs[1], cls.hw_cfg, [x], [0.04], [0.05, 0.05, 0.05]
            )
            cls.qkv_goldens[m] = (x, q_ref, k_ref, v_ref)
            (cls.qkv_dir / f"gold_m{m}_x.bin").write_bytes(np.ascontiguousarray(x).tobytes())
            (cls.qkv_dir / f"gold_m{m}_q.bin").write_bytes(np.ascontiguousarray(q_ref).tobytes())
            (cls.qkv_dir / f"gold_m{m}_k.bin").write_bytes(np.ascontiguousarray(k_ref).tobytes())
            (cls.qkv_dir / f"gold_m{m}_v.bin").write_bytes(np.ascontiguousarray(v_ref).tobytes())

        x8 = cls.qkv_goldens[8][0]
        qd, kd, vd = _run_golden_multi_row(
            cls.qkv_diff_m1_bytes, cls.hw_cfg, [x8], [0.04], [0.05, 0.05, 0.05]
        )
        (cls.qkv_dir / "gold_m8_diff_q.bin").write_bytes(np.ascontiguousarray(qd).tobytes())
        (cls.qkv_dir / "gold_m8_diff_k.bin").write_bytes(np.ascontiguousarray(kd).tobytes())
        (cls.qkv_dir / "gold_m8_diff_v.bin").write_bytes(np.ascontiguousarray(vd).tobytes())

        # 2. Compile multi-MB W4A8 linear projection {1, 8, 16, 32} (~2.3 MiB/tier -> ~9.2 MiB total)
        cls.big_dir = cls.work / "big_pkgs"
        cls.big_dir.mkdir(parents=True)
        rng_big = np.random.default_rng(4242)
        w_big = rng_big.normal(0.0, 0.1, size=(4096, 1024)).astype(np.float32)
        for m in (1, 8, 16, 32):
            res = pb.compile_onnx_to_v6_package(
                _build_large_w4_linear_onnx(m, 1024, 4096, w_big),
                hw_config=cls.hw_cfg,
                output_pkg_path=str(cls.big_dir / f"big_m{m}.pkg.bin"),
            )
            assert_pure_hw_package(res, f"big_m{m}")

    # ------------------------------------------------------------------ #
    # 1. Strict C99 Compile + Public Header Boundary Check               #
    # ------------------------------------------------------------------ #

    def test_c99_strict_compile_public_include_only(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        self.assertIsNotNone(cc)
        assert cc is not None

        public_inc = _REPO_ROOT / "driver" / "include"
        ort_src = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"
        obj = self.work / "strict_c99_fallback.o"
        cmd = [
            cc,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_ORT_FORCE_FALLBACK_ABI",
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
            f"Strict C99 adapter compile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertTrue(obj.is_file() and obj.stat().st_size > 0)

        forbidden_prefixes = (
            "driver/include/internal/",
            "driver/common/",
            "driver/backends/",
            "driver/kernel/",
            "software/",
            "compiler/",
        )
        resolved_root = _REPO_ROOT.resolve()
        for line in proc.stderr.splitlines():
            m = _GCC_TRACE_LINE_RE.match(line)
            if not m:
                continue
            p = Path(m.group(1).strip())
            p = (p if p.is_absolute() else (_REPO_ROOT / p)).resolve()
            try:
                rel = p.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            self.assertFalse(
                rel.startswith(forbidden_prefixes),
                f"Adapter transitively included forbidden repo header: {rel}",
            )

    # ------------------------------------------------------------------ #
    # 2. ORT CustomOp E2E: A3.1 Multi-M (1-Shard + TP2) + Lazy + 0-ULP   #
    # ------------------------------------------------------------------ #

    def test_mtier_ort_e2e_lazy_mmap_0ulp_and_legacy_compat(self) -> None:
        # 2a. Standalone PreAttn_QKV wrapper: multi-M {1,8,16,32} vs legacy {1,32} vs GoldenTileEmulator
        mtier_qkv_onnx = self.work / "pre_attn_mtier.onnx"
        legacy_qkv_onnx = self.work / "pre_attn_legacy.onnx"
        onnx.save(
            _make_pre_attn_ort_wrapper(
                self.d_model,
                self.d_kv,
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "litenpu_pkg_prefill_path": "pre_m32.pkg.bin",
                    "prefill_m_tiers": [8, 16, 32],
                    "litenpu_pkg_tier_paths": [
                        "pre_m8.pkg.bin",
                        "pre_m16.pkg.bin",
                        "pre_m32.pkg.bin",
                    ],
                    "litenpu_pkg_tier_0_path": "pre_m8.pkg.bin",
                    "litenpu_pkg_tier_1_path": "pre_m16.pkg.bin",
                    "litenpu_pkg_tier_2_path": "pre_m32.pkg.bin",
                },
            ),
            str(mtier_qkv_onnx),
        )
        onnx.save(
            _make_pre_attn_ort_wrapper(
                self.d_model,
                self.d_kv,
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "litenpu_pkg_prefill_path": "pre_m32.pkg.bin",
                },
            ),
            str(legacy_qkv_onnx),
        )

        # 2b. Full A3.1 `rewrite_onnx_llm_bundle` multi-M (1-shard + 2-shard TP2) vs legacy prefill_m=32
        src_llm = build_synthetic_onnx_llm(self.work / "src_llm", mode="q4_opset14")
        tp2_policy = write_tp2_test_policy(self.work / "tp2_policy.json")

        llm_s1_mtier = self.work / "llm_s1_mtier"
        llm_s1_legacy = self.work / "llm_s1_legacy"
        llm_tp2_mtier = self.work / "llm_tp2_mtier"
        llm_tp2_legacy = self.work / "llm_tp2_legacy"

        rewrite_onnx_llm_bundle(
            src_llm,
            self.hw_cfg,
            llm_s1_mtier,
            prefill_m_tiers="8,16,32",
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        rewrite_onnx_llm_bundle(
            src_llm,
            self.hw_cfg,
            llm_s1_legacy,
            prefill_m=32,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        rewrite_onnx_llm_bundle(
            src_llm,
            self.hw_cfg,
            llm_tp2_mtier,
            prefill_m_tiers="8,16,32",
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="llm_decoder",
            num_cores=2,
            policy_path=tp2_policy,
        )
        rewrite_onnx_llm_bundle(
            src_llm,
            self.hw_cfg,
            llm_tp2_legacy,
            prefill_m=32,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="llm_decoder",
            num_cores=2,
            policy_path=tp2_policy,
        )

        worker = r"""
import gc, json, os, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

plugin_so = sys.argv[1]
qkv_dir = Path(sys.argv[2])
mtier_qkv = sys.argv[3]
legacy_qkv = sys.argv[4]
llm_s1_mtier = Path(sys.argv[5])
llm_s1_legacy = Path(sys.argv[6])
llm_tp2_mtier = Path(sys.argv[7])
llm_tp2_legacy = Path(sys.argv[8])

PROC_SELF = Path(os.sep) / "proc" / "self"

def maps_matching(sub, ro_only=True):
    hits = []
    with open(PROC_SELF / "maps", "r", encoding="utf-8") as f:
        for ln in f:
            if sub in ln and (not ro_only or " r--p " in ln):
                hits.append(ln.strip())
    return hits

def open_fds_matching(sub):
    hits = []
    fd_dir = PROC_SELF / "fd"
    for name in os.listdir(fd_dir):
        try:
            tgt = os.readlink(fd_dir / name)
        except OSError:
            continue
        if sub in tgt:
            hits.append(tgt)
    return hits

def make_sess(model_path, pkg_dir):
    os.environ["LITENPU_ORT_PKG_DIR"] = str(pkg_dir)
    so = ort.SessionOptions()
    so.register_custom_ops_library(plugin_so)
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])

# --- Part A: Standalone PreAttn_QKV multi-M lazy loading + 0-ULP vs GoldenTileEmulator & legacy ---
sess_m = make_sess(mtier_qkv, qkv_dir)
assert len(maps_matching("pre_m1.pkg.bin", True)) == 1, "m1 must be read-only mmap'd at init"
assert len(maps_matching("pre_m8.pkg.bin", False)) == 0, "m8 must NOT be loaded at init"
assert len(maps_matching("pre_m16.pkg.bin", False)) == 0, "m16 must NOT be loaded at init"
assert len(maps_matching("pre_m32.pkg.bin", False)) == 0, "m32 must NOT be loaded at init"
assert len(open_fds_matching("pre_m")) == 0, "FD must be closed immediately after mmap"

def load_gold(m):
    x = np.frombuffer((qkv_dir / f"gold_m{m}_x.bin").read_bytes(), dtype=np.float32).reshape(1, m, 128)
    q = np.frombuffer((qkv_dir / f"gold_m{m}_q.bin").read_bytes(), dtype=np.float32).reshape(1, m, 128)
    k = np.frombuffer((qkv_dir / f"gold_m{m}_k.bin").read_bytes(), dtype=np.float32).reshape(1, m, 64)
    v = np.frombuffer((qkv_dir / f"gold_m{m}_v.bin").read_bytes(), dtype=np.float32).reshape(1, m, 64)
    return x, q, k, v

# Test order specifically validates lazy on-demand loading: M=1 -> M=5 -> M=8 -> M=32 -> M=40 -> M=33 -> M=16
for m, expect_mapped in [
    (1,  (True, False, False, False)),
    (5,  (True, True,  False, False)),
    (8,  (True, True,  False, False)),
    (32, (True, True,  False, True)),
    (40, (True, True,  False, True)),
    (33, (True, True,  False, True)),
    (16, (True, True,  True,  True)),
]:
    x, q_ref, k_ref, v_ref = load_gold(m)
    q_got, k_got, v_got = sess_m.run(None, {"x": x})
    np.testing.assert_array_equal(q_got, q_ref, err_msg=f"ORT mtier M={m} Q mismatch")
    np.testing.assert_array_equal(k_got, k_ref, err_msg=f"ORT mtier M={m} K mismatch")
    np.testing.assert_array_equal(v_got, v_ref, err_msg=f"ORT mtier M={m} V mismatch")
    got_mapped = tuple(len(maps_matching(f"pre_m{t}.pkg.bin", True)) == 1 for t in (1, 8, 16, 32))
    assert got_mapped == expect_mapped, f"Lazy mmap state at M={m}: got {got_mapped}, expected {expect_mapped}"
    assert len(open_fds_matching("pre_m")) == 0, f"Leaked FD at M={m}"

del sess_m
gc.collect()
assert len(maps_matching("pre_m", False)) == 0, "Residual pre_m mmap after session teardown"
assert len(open_fds_matching("pre_m")) == 0, "Residual pre_m FD after session teardown"

# --- Part B: Legacy single-prefill backward compatibility (no prefill_m_tiers) ---
sess_leg = make_sess(legacy_qkv, qkv_dir)
assert len(maps_matching("pre_m1.pkg.bin", True)) == 1
assert len(maps_matching("pre_m32.pkg.bin", True)) == 1
assert len(open_fds_matching("pre_m")) == 0
for m in (1, 5, 8, 16, 32, 40):
    x, q_ref, k_ref, v_ref = load_gold(m)
    q_got, k_got, v_got = sess_leg.run(None, {"x": x})
    np.testing.assert_array_equal(q_got, q_ref, err_msg=f"ORT legacy M={m} Q mismatch")
    np.testing.assert_array_equal(k_got, k_ref, err_msg=f"ORT legacy M={m} K mismatch")
    np.testing.assert_array_equal(v_got, v_ref, err_msg=f"ORT legacy M={m} V mismatch")
del sess_leg
gc.collect()
assert len(maps_matching("pre_m", False)) == 0

# --- Part C: Full A3.1 rewritten LLM bundle (1-shard AND 2-shard TP2) multi-M vs legacy 0-ULP ---
def run_llm_inputs(sess, seq_len, seed):
    rng = np.random.default_rng(seed)
    feeds = {}
    for inp in sess.get_inputs():
        if inp.name == "input_ids":
            feeds[inp.name] = rng.integers(0, 64, size=(1, seq_len), dtype=np.int64)
        elif inp.name == "attention_mask":
            feeds[inp.name] = np.ones((1, seq_len), dtype=np.int64)
        elif inp.name == "position_ids":
            feeds[inp.name] = np.arange(seq_len, dtype=np.int64).reshape(1, seq_len)
        elif "past_key_values" in inp.name:
            shape = [int(d) if isinstance(d, int) else (1 if i == 0 else 0) for i, d in enumerate(inp.shape)]
            dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
            feeds[inp.name] = np.zeros(shape, dtype=dtype)
    return sess.run(None, feeds)

for label, mt_dir, leg_dir in [
    ("llm_1shard", llm_s1_mtier, llm_s1_legacy),
    ("llm_2shard_tp2", llm_tp2_mtier, llm_tp2_legacy),
]:
    sess_mt = make_sess(mt_dir / "model.onnx", mt_dir / "pkgs")
    # Verify lazy loading on A3.1 bundle (m1 mapped, m8/m16/m32 NOT mapped at init!)
    tag = str(mt_dir / "pkgs")
    assert len(maps_matching(tag, True)) > 0, f"{label}: base m1 packages not mmap'd"
    assert len(maps_matching("_m8.pkg.bin", False)) == 0, f"{label}: m8 eagerly loaded!"
    assert len(maps_matching("_m16.pkg.bin", False)) == 0, f"{label}: m16 eagerly loaded!"
    assert len(maps_matching("_m32.pkg.bin", False)) == 0, f"{label}: m32 eagerly loaded!"

    sess_lg = make_sess(leg_dir / "model.onnx", leg_dir / "pkgs")
    for seq_len in (1, 5, 8, 32, 40, 16):
        out_mt = run_llm_inputs(sess_mt, seq_len, seed=100 + seq_len)
        out_lg = run_llm_inputs(sess_lg, seq_len, seed=100 + seq_len)
        assert len(out_mt) == len(out_lg)
        for oi, (a, b) in enumerate(zip(out_mt, out_lg)):
            np.testing.assert_array_equal(a, b, err_msg=f"{label} S={seq_len} out[{oi}] mismatch")
        if seq_len == 1:
            assert len(maps_matching(f"{tag}/", False)) == len(maps_matching(f"{tag}/", True))
            assert not any("_m8.pkg.bin" in x or "_m16.pkg.bin" in x or "_m32.pkg.bin" in x for x in maps_matching(tag, False))
        elif seq_len == 5:
            mt_maps = maps_matching(tag, True)
            assert any("_m8.pkg.bin" in x for x in mt_maps), f"{label}: m8 not loaded at S=5"
            assert not any("_m16.pkg.bin" in x or "_m32.pkg.bin" in x for x in mt_maps), f"{label}: m16/m32 prematurely loaded at S=5"
        elif seq_len == 32:
            mt_maps = maps_matching(tag, True)
            assert any("_m32.pkg.bin" in x for x in mt_maps), f"{label}: m32 not loaded at S=32"
            assert not any("_m16.pkg.bin" in x for x in mt_maps), f"{label}: m16 prematurely loaded at S=32"
        elif seq_len == 16:
            mt_maps = maps_matching(tag, True)
            assert any("_m16.pkg.bin" in x for x in mt_maps), f"{label}: m16 not loaded at S=16"
    del sess_mt
    del sess_lg
    gc.collect()
    assert len(maps_matching(tag, False)) == 0, f"{label}: leaked mmap after session close"
    assert len(open_fds_matching(tag)) == 0, f"{label}: leaked FD after session close"

print("ORT_MTIER_E2E_PASS")
"""
        env = self.env.copy()
        env["LITENPU_DEVICE_URI"] = "mock://2?features=15&onchip_kb=64"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                worker,
                str(self.plugin_so),
                str(self.qkv_dir),
                str(mtier_qkv_onnx),
                str(legacy_qkv_onnx),
                str(llm_s1_mtier),
                str(llm_s1_legacy),
                str(llm_tp2_mtier),
                str(llm_tp2_legacy),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ORT multi-M E2E worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ORT_MTIER_E2E_PASS", proc.stdout)

    # ------------------------------------------------------------------ #
    # 3. Direct C API: 0 Extra Weight BO / 1x VRAM + Host RSS Hard Gate  #
    # ------------------------------------------------------------------ #

    def test_direct_c_api_0_extra_weight_bo_vram_lazy_and_host_rss_hard_gate(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        self.assertIsNotNone(cc)
        assert cc is not None

        probe_c = self.work / "c_rss_vram_probe.c"
        probe_bin = self.work / "c_rss_vram_probe"
        metrics_json = self.work / "rss_vram_metrics.json"
        probe_c.write_text(_c_rss_vram_probe_source(), encoding="utf-8")

        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{_REPO_ROOT / 'driver' / 'include'}",
            f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
            str(probe_c),
            "-o",
            str(probe_bin),
            f"-L{self.mock_dir}",
            f"-Wl,-rpath,{self.mock_dir}",
            "-llitenpu_ort",
            "-llitenpu",
            "-pthread",
            "-lm",
        ]
        comp = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, check=False)
        self.assertEqual(
            comp.returncode,
            0,
            f"Direct C RSS/VRAM probe compile failed:\n{comp.stdout}\n{comp.stderr}",
        )

        run = subprocess.run(
            [
                str(probe_bin),
                str(self.big_dir),
                str(self.qkv_dir),
                "mock://2?features=15&onchip_kb=64&vram=268435456",
                str(metrics_json),
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"Direct C RSS/VRAM probe failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("DIRECT_C_RSS_VRAM_PARITY_PASS", run.stdout)

        metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
        pkg_m1 = int(metrics["pkg_size_bytes"]["m1"])
        tiers_3_sum = int(metrics["pkg_size_bytes"]["tiers_3_sum"])
        self.assertGreater(pkg_m1, 2_000_000, f"Expected multi-MB .pkg.bin, got {pkg_m1} bytes")

        # 0 extra weight BO / 1x VRAM assertions
        mo = metrics["model_only_shared"]
        self.assertGreater(mo["base_model_bo_bytes"], 2_000_000)
        self.assertEqual(mo["tier_required_bytes"], [0, 0, 0])
        self.assertEqual(mo["extra_vram_bytes"], 0)

        mk = metrics["mtier_kernel"]
        self.assertGreater(mk["base_model_bo_bytes"], 2_000_000)
        self.assertEqual(mk["tier_model_bo_bytes"], [0, 0, 0])
        # Device VRAM delta on full multi-M kernel is ONLY the small M=8/16/32 context arenas
        # (no duplicate weight BOs -> strictly far below 1x base weight BO).
        self.assertLess(
            mk["vram_delta_3_tiers_bytes"],
            mk["base_model_bo_bytes"] // 2,
            f"Multi-M VRAM delta too large (suspected duplicate weight BO): {mk}",
        )

        # Host RSS Hard Gate assertions (`copy_pkg_blob == false`):
        # 3 lazily loaded tiers total > 6.5 MB on disk; heap & RssAnon delta must NOT copy
        # package blobs (`heap_delta << pkg_size`, well under 1x non-weight metadata budget).
        self.assertLess(
            mo["heap_uordblks_delta_bytes"],
            pkg_m1 // 4,
            f"Model-only 3-tier heap delta copied package blobs! metrics={metrics}",
        )
        self.assertLess(
            mo["rss_anon_delta_bytes"],
            pkg_m1 // 2,
            f"Model-only 3-tier RssAnon delta too large! metrics={metrics}",
        )
        self.assertLess(
            mk["heap_uordblks_delta_bytes"],
            pkg_m1,
            f"Multi-M kernel 3-tier heap delta >= 1x pkg_size (tiers_3_sum={tiers_3_sum}): {mk}",
        )
        self.assertLess(
            mk["rss_anon_delta_bytes"],
            pkg_m1,
            f"Multi-M kernel 3-tier RssAnon delta >= 1x pkg_size: {mk}",
        )
        self.assertEqual(mk["maps_after_destroy"], 0)
        self.assertEqual(mk["fds_after_destroy"], 0)

    # ------------------------------------------------------------------ #
    # 4. ASAN + UBSAN: Arbitrary Destroy Order, Diff Weights, Concurrency#
    # ------------------------------------------------------------------ #

    def test_asan_ubsan_destroy_order_diff_weights_cross_dev_and_multithread(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        self.assertIsNotNone(cc)
        assert cc is not None

        asan_drv_dir = self.work / "asan_drv"
        asan_drv_dir.mkdir(parents=True, exist_ok=True)
        san_flags = "-fsanitize=address,undefined -fno-omit-frame-pointer -g"
        mk_proc = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                f"OUT_DIR={asan_drv_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"EXTRA_CFLAGS={san_flags}",
                f"EXTRA_LDFLAGS=-fsanitize=address,undefined",
                "all",
                "ort_plugin",
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            mk_proc.returncode,
            0,
            f"ASAN+UBSAN driver/plugin build failed:\n{mk_proc.stdout}\n{mk_proc.stderr}",
        )

        probe_c = self.work / "c_asan_safety_probe.c"
        probe_bin = self.work / "c_asan_safety_probe"
        probe_c.write_text(_c_asan_safety_probe_source(), encoding="utf-8")

        comp = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                str(probe_c),
                "-o",
                str(probe_bin),
                f"-L{asan_drv_dir}",
                f"-Wl,-rpath,{asan_drv_dir}",
                "-llitenpu_ort",
                "-llitenpu",
                "-pthread",
                "-lm",
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            comp.returncode,
            0,
            f"ASAN+UBSAN safety probe compile failed:\n{comp.stdout}\n{comp.stderr}",
        )

        run_env = self.env.copy()
        run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=1"
        run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        run = subprocess.run(
            [str(probe_bin), str(self.qkv_dir)],
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"ASAN+UBSAN safety probe failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("ASAN_UBSAN_SAFETY_PASS", run.stdout)

    # ------------------------------------------------------------------ #
    # 5. G-04 ORT CustomOp Attribute Rejection Boundaries & Legacy Reject#
    # ------------------------------------------------------------------ #

    def test_ort_custom_op_g04_rejection_boundaries(self) -> None:
        neg_dir = self.work / "neg_models"
        neg_dir.mkdir(parents=True)

        bad_init_cases: list[tuple[str, dict[str, object]]] = [
            (
                "empty_tiers",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [],
                },
            ),
            (
                "tier_le_1",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [1, 8],
                    "litenpu_pkg_tier_0_path": "pre_m1.pkg.bin",
                    "litenpu_pkg_tier_1_path": "pre_m8.pkg.bin",
                },
            ),
            (
                "unsorted_tiers",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [16, 8],
                    "litenpu_pkg_tier_0_path": "pre_m16.pkg.bin",
                    "litenpu_pkg_tier_1_path": "pre_m8.pkg.bin",
                },
            ),
            (
                "duplicate_tiers",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8, 8],
                    "litenpu_pkg_tier_0_path": "pre_m8.pkg.bin",
                    "litenpu_pkg_tier_1_path": "pre_m8.pkg.bin",
                },
            ),
            (
                "exceeds_hard_max_8_total",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [2, 4, 6, 8, 12, 16, 24, 32],
                    **{f"litenpu_pkg_tier_{i}_path": "pre_m8.pkg.bin" for i in range(8)},
                },
            ),
            (
                "missing_tier_path",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8, 16],
                    "litenpu_pkg_tier_0_path": "pre_m8.pkg.bin",
                },
            ),
            (
                "extra_tier_path",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8],
                    "litenpu_pkg_tier_0_path": "pre_m8.pkg.bin",
                    "litenpu_pkg_tier_1_path": "pre_m16.pkg.bin",
                },
            ),
            (
                "traversal_tier_path",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8],
                    "litenpu_pkg_tier_0_path": "../pre_m8.pkg.bin",
                },
            ),
            (
                "absolute_tier_path",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8],
                    "litenpu_pkg_tier_0_path": os.sep + "abs/pre_m8.pkg.bin",
                },
            ),
            (
                "backslash_tier_path",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8],
                    "litenpu_pkg_tier_0_path": "sub\\pre_m8.pkg.bin",
                },
            ),
            (
                "drive_prefix_tier_path",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8],
                    "litenpu_pkg_tier_0_path": "C:pre_m8.pkg.bin",
                },
            ),
            (
                "legacy_mismatched_prefill_scale",
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "litenpu_pkg_prefill_path": "pre_m32_bad_scale.pkg.bin",
                },
            ),
        ]

        init_paths: list[tuple[str, str]] = []
        for name, attrs in bad_init_cases:
            mp = neg_dir / f"{name}.onnx"
            onnx.save(_make_pre_attn_ort_wrapper(self.d_model, self.d_kv, attrs), str(mp))
            init_paths.append((name, str(mp)))

        # Lazy compute-time rejection: declares prefill_m_tiers=[8] but points to M=16 package.
        mismatch_m_onnx = neg_dir / "tier_m_mismatch.onnx"
        onnx.save(
            _make_pre_attn_ort_wrapper(
                self.d_model,
                self.d_kv,
                {
                    "fallback_policy": "disabled",
                    "litenpu_pkg_path": "pre_m1.pkg.bin",
                    "prefill_m_tiers": [8],
                    "litenpu_pkg_tier_0_path": "pre_m16.pkg.bin",
                },
            ),
            str(mismatch_m_onnx),
        )

        manifest_path = neg_dir / "neg_manifest.json"
        manifest_path.write_text(
            json.dumps({"init_cases": init_paths, "mismatch_m_onnx": str(mismatch_m_onnx)}),
            encoding="utf-8",
        )

        worker = r"""
import gc, json, sys, numpy as np, onnxruntime as ort

plugin_so, manifest_path = sys.argv[1], sys.argv[2]
cfg = json.loads(open(manifest_path, encoding="utf-8").read())

for name, mp in cfg["init_cases"]:
    so = ort.SessionOptions()
    so.register_custom_ops_library(plugin_so)
    raised = False
    try:
        ort.InferenceSession(mp, sess_options=so, providers=["CPUExecutionProvider"])
    except Exception:
        raised = True
    assert raised, f"Expected CreateKernelV2 rejection for {name}"

# Mismatched tier M rows: init succeeds (lazy!), M=1 succeeds, first M=8 compute rejects!
so = ort.SessionOptions()
so.register_custom_ops_library(plugin_so)
sess = ort.InferenceSession(cfg["mismatch_m_onnx"], sess_options=so, providers=["CPUExecutionProvider"])
sess.run(None, {"x": np.zeros((1, 1, 128), dtype=np.float32)})
raised = False
try:
    sess.run(None, {"x": np.zeros((1, 8, 128), dtype=np.float32)})
except Exception:
    raised = True
assert raised, "Expected lazy tier M=8 vs pkg M=16 mismatch to be rejected on first Compute"
del sess
gc.collect()
print("G04_REJECTIONS_PASS")
"""
        env = self.env.copy()
        env["LITENPU_DEVICE_URI"] = "mock://2?features=15&onchip_kb=64"
        env["LITENPU_ORT_PKG_DIR"] = str(self.qkv_dir)
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(self.plugin_so), str(manifest_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"G-04 rejection worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("G04_REJECTIONS_PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
