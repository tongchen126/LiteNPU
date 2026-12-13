#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Stage 2 verification: ASAN+UBSAN & TSAN 0-ULP tests for driver, runner, Linux session & adapters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
    get_tool_env,
    unpack_package_io_bindings,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    quantize_input_nchw_to_nhwc,
)
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from adapters.executorch.aot_partitioner import (
    ETLT_MAGIC,
    compile_subgraph_to_delegate_blob,
    unpack_delegate_blob,
)
from adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from test.harness import (
    OnnxQDQGraphBuilder,
    build_parametric_gemm_onnx,
    build_w4a8_comprehensive_onnx,
    quantize_for_graph,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


def _read_elf32_section(obj_path: Path, section_name: str) -> bytes:
    """Parse an ELF32 relocatable object and extract raw bytes of `section_name`."""
    raw = obj_path.read_bytes()
    if raw[:4] != b"\x7fELF" or raw[4] != 1 or raw[5] != 1:
        raise ValueError(f"{obj_path} is not a little-endian ELF32 object")
    e_machine = struct.unpack_from("<H", raw, 18)[0]
    if e_machine != 243:  # EM_RISCV
        raise ValueError(f"{obj_path} unexpected e_machine={e_machine} (expected EM_RISCV=243)")
    e_shoff, _, _, _, _, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<IIHHHHHH", raw, 32)
    sh_str_off, sh_str_size = struct.unpack_from("<II", raw, e_shoff + e_shstrndx * e_shentsize + 16)
    shstr = raw[sh_str_off : sh_str_off + sh_str_size]
    for i in range(e_shnum):
        sh_name_idx, _sh_type, _sh_flags, _sh_addr, sh_off, sh_size = struct.unpack_from(
            "<IIIIII", raw, e_shoff + i * e_shentsize
        )
        end = shstr.find(b"\x00", sh_name_idx)
        nm = shstr[sh_name_idx:end].decode("ascii", errors="replace")
        if nm == section_name:
            return raw[sh_off : sh_off + sh_size]
    raise KeyError(f"Section {section_name!r} not found in {obj_path}")


def _tool_env() -> dict[str, str]:
    return get_tool_env(include_vivado=False)


def _sanitizer_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = _tool_env()
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    env.setdefault("TSAN_OPTIONS", "halt_on_error=1:second_deadlock_stack=1")
    if extra:
        env.update(extra)
    return env


def _compile_host_c_binary(
    work_dir: Path,
    bin_name: str,
    harness_c: Path,
    sanitizer_flags: list[str],
    extra_c_flags: list[str] | None = None,
) -> Path:
    """Compile a standalone host C binary against `driver/common/*.c` + mock/linux backends."""
    cc = _find_compiler("CC", "gcc")
    if cc is None:
        raise RuntimeError("Host C compiler (CC / gcc) not found on PATH")

    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())

    obj_dir = work_dir / f"objs_{bin_name}"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / bin_name

    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = [
        bak_dir / "linux_platform.c",
        bak_dir / "linux_file_io.c",
        bak_dir / "backend_mock.c",
        bak_dir / "mock_tile_exec.c",
    ]
    all_srcs = [harness_c] + common_srcs + backend_srcs

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent == bak_dir
        cmd = [
            cc,
            "-std=gnu99" if is_backend else "-std=c99",
            "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L",
            "-O1",
            "-g",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Werror",
            *sanitizer_flags,
            *(extra_c_flags or []),
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            f"-I{bak_dir}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise RuntimeError(f"Compile failed for {src.name}:\n{proc.stderr}")
            objs.append(obj)

    link_cmd = [
        cc,
        *sanitizer_flags,
        *[str(o) for o in objs],
        "-pthread",
        "-lm",
        "-o",
        str(bin_path),
    ]
    link_proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if link_proc.returncode != 0:
        raise RuntimeError(f"Link failed for {bin_name}:\n{link_proc.stderr}")
    return bin_path


# 1. >2,500-Descriptor Large-Graph Streaming Test C Harness ----------------------------------------

_LARGE_GRAPH_STREAMING_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_scheduler.h"

static void fill_pattern_i8(int8_t *dst, size_t n, uint32_t seed)
{
    uint32_t x = seed;
    size_t i;
    for (i = 0u; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        dst[i] = (int8_t)(((int32_t)((x >> 24) & 0x3Fu)) - 32);
    }
}

static int run_large_chain_for_ring_order(uint8_t ring_order)
{
    /* 3 chained INT8 GEMMs -> 8*8*20 + 8*8*8 + 8*16*8 = 2816 tile descriptors (> 2500). */
    const uint32_t M  = 128u;
    const uint32_t K1 = 320u;
    const uint32_t N1 = 128u;
    const uint32_t K2 = 128u;
    const uint32_t N2 = 128u;
    const uint32_t K3 = 128u;
    const uint32_t N3 = 256u;

    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_core_caps_t caps;
    litenpu_bo_t *w_bo = NULL;
    litenpu_bo_t *epi_bo = NULL;
    litenpu_bo_t *arena_bo = NULL;
    litenpu_hw_tile_desc_t *descs = NULL;
    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t bld;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t sopts;
    litenpu_fence_t fence;

    int8_t *x_raw = NULL;
    int8_t *w1_raw = NULL, *w2_raw = NULL, *w3_raw = NULL;
    int8_t *cpu_h1 = NULL, *cpu_h2 = NULL, *cpu_out = NULL;
    int32_t *col_sum1 = NULL, *col_sum2 = NULL, *col_sum3 = NULL;
    int32_t *bias1 = NULL, *bias2 = NULL, *bias3 = NULL;
    int32_t *mult1 = NULL, *mult2 = NULL, *mult3 = NULL;
    uint8_t *rsh1 = NULL, *rsh2 = NULL, *rsh3 = NULL;
    int8_t *wzp1 = NULL, *wzp2 = NULL, *wzp3 = NULL;

    uint64_t w1_sz, w2_sz, w3_sz, w_tot;
    uint64_t e1_sz, e2_sz, e3_sz, e_tot;
    uint64_t w1_off, w2_off, w3_off;
    uint64_t e1_off, e2_off, e3_off;
    uint64_t x_off, h1_off, h2_off, out_off, arena_tot;
    uint8_t *w_ptr, *e_ptr, *a_ptr;
    uint32_t i;
    int rc = 1;

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.cmdq_ring_order = ring_order;
    if (litenpu_open_uri("mock://?cores=1&features=0xf&onchip_kb=64", &dcfg, &dev) != LITENPU_OK) {
        fprintf(stderr, "FAIL: open_uri ring_order=%u\n", (unsigned)ring_order);
        return 10;
    }
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) {
        fprintf(stderr, "FAIL: get_core_caps\n");
        goto cleanup;
    }

    w1_sz = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(&caps, N1, K1));
    w2_sz = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(&caps, N2, K2));
    w3_sz = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(&caps, N3, K3));
    w1_off = 0ULL;
    w2_off = w1_off + w1_sz;
    w3_off = w2_off + w2_sz;
    w_tot  = w3_off + w3_sz;

    e1_sz = LITENPU_PAD64(litenpu_packed_epilogue_bytes(&caps, N1, true));
    e2_sz = LITENPU_PAD64(litenpu_packed_epilogue_bytes(&caps, N2, true));
    e3_sz = LITENPU_PAD64(litenpu_packed_epilogue_bytes(&caps, N3, true));
    e1_off = 0ULL;
    e2_off = e1_off + e1_sz;
    e3_off = e2_off + e2_sz;
    e_tot  = e3_off + e3_sz;

    x_off   = 0ULL;
    h1_off  = x_off   + LITENPU_PAD64((uint64_t)M * K1);
    h2_off  = h1_off  + LITENPU_PAD64((uint64_t)M * N1);
    out_off = h2_off  + LITENPU_PAD64((uint64_t)M * N2);
    arena_tot = out_off + LITENPU_PAD64((uint64_t)M * N3);

    if (litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_tot, &w_bo) != LITENPU_OK ||
        litenpu_bo_alloc(dev, LITENPU_BO_LUT, e_tot, &epi_bo) != LITENPU_OK ||
        litenpu_bo_alloc(dev, LITENPU_BO_ARENA, arena_tot, &arena_bo) != LITENPU_OK) {
        fprintf(stderr, "FAIL: bo_alloc\n");
        goto cleanup;
    }

    x_raw   = (int8_t *)calloc((size_t)M * K1, 1u);
    w1_raw  = (int8_t *)calloc((size_t)N1 * K1, 1u);
    w2_raw  = (int8_t *)calloc((size_t)N2 * K2, 1u);
    w3_raw  = (int8_t *)calloc((size_t)N3 * K3, 1u);
    cpu_h1  = (int8_t *)calloc((size_t)M * N1, 1u);
    cpu_h2  = (int8_t *)calloc((size_t)M * N2, 1u);
    cpu_out = (int8_t *)calloc((size_t)M * N3, 1u);

    col_sum1 = (int32_t *)calloc(N1, sizeof(int32_t));
    col_sum2 = (int32_t *)calloc(N2, sizeof(int32_t));
    col_sum3 = (int32_t *)calloc(N3, sizeof(int32_t));
    bias1 = (int32_t *)calloc(N1, sizeof(int32_t));
    bias2 = (int32_t *)calloc(N2, sizeof(int32_t));
    bias3 = (int32_t *)calloc(N3, sizeof(int32_t));
    mult1 = (int32_t *)calloc(N1, sizeof(int32_t));
    mult2 = (int32_t *)calloc(N2, sizeof(int32_t));
    mult3 = (int32_t *)calloc(N3, sizeof(int32_t));
    rsh1 = (uint8_t *)calloc(N1, 1u);
    rsh2 = (uint8_t *)calloc(N2, 1u);
    rsh3 = (uint8_t *)calloc(N3, 1u);
    wzp1 = (int8_t *)calloc(N1, 1u);
    wzp2 = (int8_t *)calloc(N2, 1u);
    wzp3 = (int8_t *)calloc(N3, 1u);
    descs = (litenpu_hw_tile_desc_t *)calloc(4096u, sizeof(litenpu_hw_tile_desc_t));

    if (!x_raw || !w1_raw || !w2_raw || !w3_raw || !cpu_h1 || !cpu_h2 || !cpu_out ||
        !col_sum1 || !col_sum2 || !col_sum3 || !bias1 || !bias2 || !bias3 ||
        !mult1 || !mult2 || !mult3 || !rsh1 || !rsh2 || !rsh3 ||
        !wzp1 || !wzp2 || !wzp3 || !descs) {
        fprintf(stderr, "FAIL: host calloc\n");
        goto cleanup;
    }

    fill_pattern_i8(x_raw,  (size_t)M * K1, 0x101u + ring_order);
    fill_pattern_i8(w1_raw, (size_t)N1 * K1, 0x202u + ring_order);
    fill_pattern_i8(w2_raw, (size_t)N2 * K2, 0x303u + ring_order);
    fill_pattern_i8(w3_raw, (size_t)N3 * K3, 0x404u + ring_order);

    for (i = 0u; i < N1; ++i) {
        bias1[i] = (int32_t)(i % 19u) - 9;
        (void)litenpu_quantize_multiplier_f32(0.0045f + 0.0001f * (float)(i % 7u), &mult1[i], &rsh1[i]);
    }
    for (i = 0u; i < N2; ++i) {
        bias2[i] = (int32_t)(i % 17u) - 8;
        (void)litenpu_quantize_multiplier_f32(0.0065f + 0.0001f * (float)(i % 5u), &mult2[i], &rsh2[i]);
    }
    for (i = 0u; i < N3; ++i) {
        bias3[i] = (int32_t)(i % 23u) - 11;
        (void)litenpu_quantize_multiplier_f32(0.0055f + 0.0001f * (float)(i % 9u), &mult3[i], &rsh3[i]);
    }

    w_ptr = (uint8_t *)litenpu_bo_host_ptr(w_bo);
    e_ptr = (uint8_t *)litenpu_bo_host_ptr(epi_bo);
    a_ptr = (uint8_t *)litenpu_bo_host_ptr(arena_bo);

    if (litenpu_pack_weights_i8(&caps, w1_raw, N1, K1, w_ptr + w1_off, w1_sz, col_sum1) != LITENPU_OK ||
        litenpu_pack_weights_i8(&caps, w2_raw, N2, K2, w_ptr + w2_off, w2_sz, col_sum2) != LITENPU_OK ||
        litenpu_pack_weights_i8(&caps, w3_raw, N3, K3, w_ptr + w3_off, w3_sz, col_sum3) != LITENPU_OK) {
        fprintf(stderr, "FAIL: pack_weights_i8\n");
        goto cleanup;
    }

    if (litenpu_pack_epilogue(&caps, bias1, mult1, rsh1, wzp1, N1, true, e_ptr + e1_off, e1_sz) != LITENPU_OK ||
        litenpu_pack_epilogue(&caps, bias2, mult2, rsh2, wzp2, N2, true, e_ptr + e2_off, e2_sz) != LITENPU_OK ||
        litenpu_pack_epilogue(&caps, bias3, mult3, rsh3, wzp3, N3, true, e_ptr + e3_off, e3_sz) != LITENPU_OK) {
        fprintf(stderr, "FAIL: pack_epilogue\n");
        goto cleanup;
    }

    memcpy(a_ptr + x_off, x_raw, (size_t)M * K1);

    if (litenpu_bo_sync(dev, w_bo, LITENPU_SYNC_TO_DEV) != LITENPU_OK ||
        litenpu_bo_sync(dev, epi_bo, LITENPU_SYNC_TO_DEV) != LITENPU_OK ||
        litenpu_bo_sync(dev, arena_bo, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        fprintf(stderr, "FAIL: bo_sync TO_DEV\n");
        goto cleanup;
    }

    if (litenpu_cmd_graph_init(&graph, descs, 4096u, NULL, 0u) != LITENPU_OK ||
        litenpu_cmd_builder_init_graph(&bld, &caps, &graph) != LITENPU_OK) {
        fprintf(stderr, "FAIL: cmd_graph/builder init\n");
        goto cleanup;
    }
    litenpu_cmd_builder_set_max_k_chunk(&bld, 16u);

    {
        litenpu_gemm_params_t g1, g2, g3;
        memset(&g1, 0, sizeof(g1));
        g1.input = litenpu_ptr_ref(LITENPU_SPACE_ARENA, x_off);
        g1.weights = litenpu_ptr_ref(LITENPU_SPACE_WEIGHTS, w1_off);
        g1.epilogue = litenpu_ptr_ref(LITENPU_SPACE_LUT, e1_off);
        g1.output = litenpu_ptr_ref(LITENPU_SPACE_ARENA, h1_off);
        g1.m = M; g1.n = N1; g1.k = K1;
        g1.in_dtype = LITENPU_DTYPE_INT8; g1.w_dtype = LITENPU_DTYPE_INT8; g1.out_dtype = LITENPU_DTYPE_INT8;
        g1.out_zp = -128; g1.clamp_min = -128; g1.clamp_max = 127;
        g1.per_channel = true;

        memset(&g2, 0, sizeof(g2));
        g2.input = litenpu_ptr_ref(LITENPU_SPACE_ARENA, h1_off);
        g2.weights = litenpu_ptr_ref(LITENPU_SPACE_WEIGHTS, w2_off);
        g2.epilogue = litenpu_ptr_ref(LITENPU_SPACE_LUT, e2_off);
        g2.output = litenpu_ptr_ref(LITENPU_SPACE_ARENA, h2_off);
        g2.m = M; g2.n = N2; g2.k = K2;
        g2.in_dtype = LITENPU_DTYPE_INT8; g2.w_dtype = LITENPU_DTYPE_INT8; g2.out_dtype = LITENPU_DTYPE_INT8;
        g2.out_zp = -128; g2.clamp_min = -128; g2.clamp_max = 127;
        g2.per_channel = true;

        memset(&g3, 0, sizeof(g3));
        g3.input = litenpu_ptr_ref(LITENPU_SPACE_ARENA, h2_off);
        g3.weights = litenpu_ptr_ref(LITENPU_SPACE_WEIGHTS, w3_off);
        g3.epilogue = litenpu_ptr_ref(LITENPU_SPACE_LUT, e3_off);
        g3.output = litenpu_ptr_ref(LITENPU_SPACE_ARENA, out_off);
        g3.m = M; g3.n = N3; g3.k = K3;
        g3.in_dtype = LITENPU_DTYPE_INT8; g3.w_dtype = LITENPU_DTYPE_INT8; g3.out_dtype = LITENPU_DTYPE_INT8;
        g3.out_zp = 0; g3.clamp_min = -128; g3.clamp_max = 127;
        g3.per_channel = true;

        if (litenpu_emit_gemm(&bld, &g1) != LITENPU_OK ||
            litenpu_emit_gemm(&bld, &g2) != LITENPU_OK ||
            litenpu_emit_gemm(&bld, &g3) != LITENPU_OK ||
            litenpu_cmd_graph_finalize(&graph, true) != LITENPU_OK) {
            fprintf(stderr, "FAIL: emit_gemm/finalize\n");
            goto cleanup;
        }
    }

    if (graph.num_descs <= 2500u) {
        fprintf(stderr, "FAIL: expected >2500 descs, got %u\n", graph.num_descs);
        goto cleanup;
    }

    litenpu_binding_init(&bt);
    litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, w_bo);
    litenpu_binding_set_bo(&bt, LITENPU_SPACE_LUT, epi_bo);
    litenpu_binding_set_bo(&bt, LITENPU_SPACE_ARENA, arena_bo);

    litenpu_submit_opts_init_default(&sopts);
    sopts.preferred_core = 0u;
    if (litenpu_submit_graph(dev, &graph, &bt, &sopts, &fence) != LITENPU_OK) {
        fprintf(stderr, "FAIL: submit_graph ring_order=%u descs=%u\n", (unsigned)ring_order, graph.num_descs);
        goto cleanup;
    }
    if (litenpu_wait(dev, fence, 10000u) != LITENPU_OK) {
        fprintf(stderr, "FAIL: wait ring_order=%u\n", (unsigned)ring_order);
        goto cleanup;
    }
    if (litenpu_bo_sync(dev, arena_bo, LITENPU_SYNC_FROM_DEV) != LITENPU_OK) {
        fprintf(stderr, "FAIL: bo_sync FROM_DEV\n");
        goto cleanup;
    }

    /* Independent CPU reference execution for all 3 chained GEMMs */
    {
        litenpu_cpu_op_desc_t op1, op2, op3;
        memset(&op1, 0, sizeof(op1));
        op1.op_type = LITENPU_OP_GEMM; op1.caps = &caps;
        op1.in1 = x_raw; op1.weights = w1_raw; op1.epilogue = e_ptr + e1_off; op1.out = cpu_h1;
        op1.batch = 1u; op1.in_h = M; op1.in_w = 1u; op1.in_c = K1;
        op1.out_h = M; op1.out_w = 1u; op1.out_c = N1;
        op1.in1_dtype = LITENPU_DTYPE_INT8; op1.w_dtype = LITENPU_DTYPE_INT8; op1.out_dtype = LITENPU_DTYPE_INT8;
        op1.out_zp = -128; op1.clamp_min = -128; op1.clamp_max = 127; op1.per_channel = true;

        memset(&op2, 0, sizeof(op2));
        op2.op_type = LITENPU_OP_GEMM; op2.caps = &caps;
        op2.in1 = cpu_h1; op2.weights = w2_raw; op2.epilogue = e_ptr + e2_off; op2.out = cpu_h2;
        op2.batch = 1u; op2.in_h = M; op2.in_w = 1u; op2.in_c = K2;
        op2.out_h = M; op2.out_w = 1u; op2.out_c = N2;
        op2.in1_dtype = LITENPU_DTYPE_INT8; op2.w_dtype = LITENPU_DTYPE_INT8; op2.out_dtype = LITENPU_DTYPE_INT8;
        op2.out_zp = -128; op2.clamp_min = -128; op2.clamp_max = 127; op2.per_channel = true;

        memset(&op3, 0, sizeof(op3));
        op3.op_type = LITENPU_OP_GEMM; op3.caps = &caps;
        op3.in1 = cpu_h2; op3.weights = w3_raw; op3.epilogue = e_ptr + e3_off; op3.out = cpu_out;
        op3.batch = 1u; op3.in_h = M; op3.in_w = 1u; op3.in_c = K3;
        op3.out_h = M; op3.out_w = 1u; op3.out_c = N3;
        op3.in1_dtype = LITENPU_DTYPE_INT8; op3.w_dtype = LITENPU_DTYPE_INT8; op3.out_dtype = LITENPU_DTYPE_INT8;
        op3.out_zp = 0; op3.clamp_min = -128; op3.clamp_max = 127; op3.per_channel = true;

        if (litenpu_cpu_exec_op(&op1) != LITENPU_OK ||
            litenpu_cpu_exec_op(&op2) != LITENPU_OK ||
            litenpu_cpu_exec_op(&op3) != LITENPU_OK) {
            fprintf(stderr, "FAIL: cpu_exec_op\n");
            goto cleanup;
        }
    }

    {
        const int8_t *hw_out = (const int8_t *)(a_ptr + out_off);
        uint32_t max_diff = 0u;
        uint32_t mismatches = 0u;
        size_t total_elems = (size_t)M * N3;
        size_t idx;
        for (idx = 0u; idx < total_elems; ++idx) {
            int32_t d = (int32_t)hw_out[idx] - (int32_t)cpu_out[idx];
            uint32_t ad = (uint32_t)(d < 0 ? -d : d);
            if (ad > 0u) {
                mismatches += 1u;
                if (ad > max_diff) max_diff = ad;
            }
        }
        if (mismatches != 0u || max_diff != 0u) {
            fprintf(stderr, "FAIL: 0-ULP mismatch ring_order=%u mismatches=%u max_diff=%u\n",
                    (unsigned)ring_order, mismatches, max_diff);
            goto cleanup;
        }
        printf("PASS ring_order=%u descs=%u elems=%zu max_abs_diff=0\n",
               (unsigned)ring_order, graph.num_descs, total_elems);
    }

    rc = 0;

cleanup:
    free(x_raw); free(w1_raw); free(w2_raw); free(w3_raw);
    free(cpu_h1); free(cpu_h2); free(cpu_out);
    free(col_sum1); free(col_sum2); free(col_sum3);
    free(bias1); free(bias2); free(bias3);
    free(mult1); free(mult2); free(mult3);
    free(rsh1); free(rsh2); free(rsh3);
    free(wzp1); free(wzp2); free(wzp3);
    free(descs);
    if (arena_bo) litenpu_bo_free(dev, arena_bo);
    if (epi_bo)   litenpu_bo_free(dev, epi_bo);
    if (w_bo)     litenpu_bo_free(dev, w_bo);
    if (dev)      litenpu_close(dev);
    return rc;
}

int main(void)
{
    int rc;
    rc = run_large_chain_for_ring_order(10u);
    if (rc != 0) return rc;
    rc = run_large_chain_for_ring_order(5u);
    if (rc != 0) return rc;
    return 0;
}
"""


# 2. Broad L3 Runner Batch Verification Harness (ASAN+UBSAN) ---------------------------------------

_RUNNER_BATCH_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_runner.h"

static uint8_t *read_entire_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int write_entire_file(const char *path, const void *buf, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return -1;
    }
    if (len > 0u && fwrite(buf, 1u, len, fp) != len) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}

static litenpu_fallback_policy_t parse_pol(const char *s)
{
    if (strcmp(s, "disabled") == 0) return LITENPU_FALLBACK_DISABLED;
    if (strcmp(s, "force_cpu") == 0) return LITENPU_FALLBACK_FORCE_CPU;
    return LITENPU_FALLBACK_AUTO_CPU;
}

int main(int argc, char **argv)
{
    FILE *mf;
    char line[8192];
    int case_idx = 0;
    int failures = 0;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s <manifest.txt>\n", argv[0]);
        return 2;
    }

    mf = fopen(argv[1], "r");
    if (mf == NULL) {
        fprintf(stderr, "FAIL: cannot open manifest %s\n", argv[1]);
        return 3;
    }

    while (fgets(line, sizeof(line), mf) != NULL) {
        char *toks[64];
        int ntok = 0;
        char *p = line;
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0u || line[0] == '#') {
            continue;
        }
        while (*p != '\0' && ntok < 64) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            toks[ntok++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') ++p;
            if (*p != '\0') *p++ = '\0';
        }
        if (ntok < 4) {
            fprintf(stderr, "FAIL: malformed manifest line %d\n", case_idx);
            failures += 1;
            case_idx += 1;
            continue;
        }

        if (strcmp(toks[0], "RUN") == 0) {
            const char *uri = toks[1];
            litenpu_fallback_policy_t pol = parse_pol(toks[2]);
            const char *pkg_path = toks[3];
            uint32_t num_in = (uint32_t)strtoul(toks[4], NULL, 10);
            uint32_t num_out;
            size_t pkg_len = 0u;
            uint8_t *pkg = read_entire_file(pkg_path, &pkg_len);
            litenpu_device_t *dev = NULL;
            litenpu_runner_cfg_t rcfg;
            litenpu_runner_t *runner = NULL;
            litenpu_runner_in_t ins[8];
            litenpu_runner_out_t outs[8];
            uint8_t *in_bufs[8];
            uint8_t *out_bufs[8];
            litenpu_run_stats_t stats;
            uint32_t i;
            int rc;
            int case_ok = 1;

            memset(in_bufs, 0, sizeof(in_bufs));
            memset(out_bufs, 0, sizeof(out_bufs));

            if (pkg == NULL || ntok < (int)(6u + num_in)) {
                fprintf(stderr, "FAIL case %d: bad RUN\n", case_idx);
                failures += 1;
                goto cleanup_run;
            }
            num_out = (uint32_t)strtoul(toks[5u + num_in], NULL, 10);
            if ((uint32_t)ntok != (6u + num_in + num_out) || num_in > 8u || num_out > 8u) {
                fprintf(stderr, "FAIL case %d: bad IO counts\n", case_idx);
                failures += 1;
                goto cleanup_run;
            }

            rc = litenpu_open_uri(uri, NULL, &dev);
            if (rc != LITENPU_OK || dev == NULL) {
                fprintf(stderr, "FAIL case %d: open_uri(%s) rc=%d\n", case_idx, uri, rc);
                failures += 1;
                goto cleanup_run;
            }
            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = pol;
            rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
            if (rc != LITENPU_OK || runner == NULL) {
                fprintf(stderr, "FAIL case %d: runner_create(%s, %s) rc=%d\n", case_idx, pkg_path, uri, rc);
                failures += 1;
                goto cleanup_run;
            }
            if (litenpu_runner_num_inputs(runner) != num_in ||
                litenpu_runner_num_outputs(runner) != num_out) {
                fprintf(stderr, "FAIL case %d: IO count mismatch for %s\n", case_idx, pkg_path);
                failures += 1;
                goto cleanup_run;
            }

            for (i = 0u; i < num_in; ++i) {
                size_t ilen = 0u;
                in_bufs[i] = read_entire_file(toks[5u + i], &ilen);
                if (in_bufs[i] == NULL) {
                    fprintf(stderr, "FAIL case %d: read input %s\n", case_idx, toks[5u + i]);
                    failures += 1;
                    case_ok = 0;
                    break;
                }
                ins[i].data = in_bufs[i];
                ins[i].byte_size = (uint32_t)ilen;
                ins[i].bo_opt = NULL;
            }
            if (!case_ok) goto cleanup_run;

            for (i = 0u; i < num_out; ++i) {
                litenpu_io_info_t info;
                if (litenpu_runner_get_output_info(runner, i, &info) != LITENPU_OK) {
                    failures += 1;
                    case_ok = 0;
                    break;
                }
                out_bufs[i] = (uint8_t *)calloc(info.byte_size > 0u ? info.byte_size : 1u, 1u);
                outs[i].data = out_bufs[i];
                outs[i].byte_size = info.byte_size;
                outs[i].bo_opt = NULL;
            }
            if (!case_ok) goto cleanup_run;

            memset(&stats, 0, sizeof(stats));
            if (num_in == 1u && num_out == 1u) {
                rc = litenpu_runner_run(runner, ins[0].data, ins[0].byte_size,
                                        outs[0].data, outs[0].byte_size, &stats);
            } else {
                rc = litenpu_runner_run_multi(runner, ins, num_in, outs, num_out, &stats);
            }
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL case %d: runner_run(%s, %s) rc=%d\n", case_idx, pkg_path, uri, rc);
                failures += 1;
                goto cleanup_run;
            }
            for (i = 0u; i < num_out; ++i) {
                if (write_entire_file(toks[6u + num_in + i], outs[i].data, outs[i].byte_size) != 0) {
                    fprintf(stderr, "FAIL case %d: write output\n", case_idx);
                    failures += 1;
                    case_ok = 0;
                    break;
                }
            }
            if (case_ok) {
                printf("CASE %d PASS uri=%s total=%u hw=%u cpu=%u\n",
                       case_idx, uri, stats.total_layers, stats.hw_layers, stats.cpu_fallback_layers);
            }

        cleanup_run:
            for (i = 0u; i < 8u; ++i) {
                free(out_bufs[i]);
                free(in_bufs[i]);
            }
            if (runner != NULL) litenpu_runner_destroy(runner);
            if (dev != NULL)    litenpu_close(dev);
            free(pkg);
        } else if (strcmp(toks[0], "EXPECT_RC") == 0) {
            const char *uri = toks[1];
            litenpu_fallback_policy_t pol = parse_pol(toks[2]);
            const char *pkg_path = toks[3];
            int expected_rc = atoi(toks[4]);
            size_t pkg_len = 0u;
            uint8_t *pkg = read_entire_file(pkg_path, &pkg_len);
            litenpu_device_t *dev = NULL;
            litenpu_runner_cfg_t rcfg;
            litenpu_runner_t *runner = NULL;
            int rc;

            if (pkg == NULL) {
                failures += 1;
                case_idx += 1;
                continue;
            }
            if (litenpu_open_uri(uri, NULL, &dev) != LITENPU_OK) {
                free(pkg);
                failures += 1;
                case_idx += 1;
                continue;
            }
            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = pol;
            rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
            if (rc != expected_rc) {
                fprintf(stderr, "FAIL case %d: EXPECT_RC(%s, %s) expected %d got %d\n",
                        case_idx, pkg_path, uri, expected_rc, rc);
                failures += 1;
            } else {
                printf("CASE %d PASS expect_rc=%d\n", case_idx, expected_rc);
            }
            if (runner != NULL) {
                litenpu_runner_destroy(runner);
            }
            litenpu_close(dev);
            free(pkg);
        } else {
            fprintf(stderr, "FAIL: unknown op %s\n", toks[0]);
            failures += 1;
        }
        case_idx += 1;
    }

    fclose(mf);
    return (failures == 0) ? 0 : 1;
}
"""


# 3. Multi-Device, >200 BOs & 8-Thread Shared Model Session Harness (TSAN & ASAN+UBSAN) ------------

_MULTITHREAD_SESSION_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_session.h"

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

typedef struct {
    uint32_t             tid;
    litenpu_device_t    *dev;
    const litenpu_model_t *model;
    const float         *in_fp32;
    const float         *ref_fp32;
    const int8_t        *in_i8;
    const int8_t        *ref_i8;
    uint32_t             m_rows;
    uint32_t             k_cols;
    uint32_t             n_cols;
    float                in_scale;
    int32_t              in_zp;
    float                out_scale;
    int32_t              out_zp;
    int                  mode; /* 0 = device_local=1 unaligned FP32, 1 = device_local=0 zero-copy */
    int                  rc;
} worker_arg_t;

static void *session_worker(void *arg)
{
    worker_arg_t *w = (worker_arg_t *)arg;
    litenpu_session_t *sess = NULL;
    litenpu_session_cfg_t scfg;
    int it;

    litenpu_session_cfg_init_default(&scfg);
    scfg.thread_safe = true;
    if (litenpu_session_create(w->model, &scfg, &sess) != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "FAIL tid=%u: session_create\n", w->tid);
        w->rc = 1;
        return NULL;
    }

    if (w->mode == 0) {
        /* Unaligned FP32 input stride (+7 bytes padding per row) + FP32 output */
        uint32_t unaligned_row_bytes = w->k_cols * (uint32_t)sizeof(float) + 7u;
        size_t strided_in_bytes = (size_t)w->m_rows * (size_t)unaligned_row_bytes;
        uint8_t *strided_in = (uint8_t *)calloc(strided_in_bytes, 1u);
        float *out_fp32 = (float *)calloc((size_t)w->m_rows * (size_t)w->n_cols, sizeof(float));
        int8_t *out_i8 = (int8_t *)calloc((size_t)w->m_rows * (size_t)w->n_cols, 1u);
        uint32_t r;

        if (!strided_in || !out_fp32 || !out_i8) {
            free(strided_in); free(out_fp32); free(out_i8);
            litenpu_session_destroy(sess);
            w->rc = 2;
            return NULL;
        }

        for (r = 0u; r < w->m_rows; ++r) {
            memcpy(strided_in + (size_t)r * unaligned_row_bytes,
                   w->in_fp32 + (size_t)r * w->k_cols,
                   (size_t)w->k_cols * sizeof(float));
        }

        for (it = 0; it < 6; ++it) {
            litenpu_tensor_view_t inv, outv;
            litenpu_run_stats_t stats;
            litenpu_tensor_view_init(&inv);
            inv.data = strided_in;
            inv.phys_addr = LITENPU_DEV_ADDR_INVALID;
            inv.dtype = LITENPU_DTYPE_FP32;
            inv.ndim = 3u;
            inv.shape[0] = 1;
            inv.shape[1] = (int64_t)w->m_rows;
            inv.shape[2] = (int64_t)w->k_cols;
            inv.byte_strides[0] = (int64_t)strided_in_bytes;
            inv.byte_strides[1] = (int64_t)unaligned_row_bytes;
            inv.byte_strides[2] = (int64_t)sizeof(float);
            inv.scale = w->in_scale;
            inv.zero_point = w->in_zp;

            litenpu_tensor_view_init(&outv);
            outv.phys_addr = LITENPU_DEV_ADDR_INVALID;
            outv.ndim = 3u;
            outv.shape[0] = 1;
            outv.shape[1] = (int64_t)w->m_rows;
            outv.shape[2] = (int64_t)w->n_cols;
            if ((it & 1) == 0) {
                memset(out_fp32, 0, (size_t)w->m_rows * w->n_cols * sizeof(float));
                outv.data = out_fp32;
                outv.dtype = LITENPU_DTYPE_FP32;
                outv.scale = w->out_scale;
                outv.zero_point = w->out_zp;
            } else {
                memset(out_i8, 0, (size_t)w->m_rows * w->n_cols);
                outv.data = out_i8;
                outv.dtype = LITENPU_DTYPE_INT8;
            }

            if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
                fprintf(stderr, "FAIL tid=%u it=%d: session_run(fp32): %s\n",
                        w->tid, it, litenpu_session_last_error(sess));
                free(strided_in); free(out_fp32); free(out_i8);
                litenpu_session_destroy(sess);
                w->rc = 3;
                return NULL;
            }

            if ((it & 1) == 0) {
                if (memcmp(out_fp32, w->ref_fp32, (size_t)w->m_rows * w->n_cols * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL tid=%u it=%d: FP32 0-ULP mismatch\n", w->tid, it);
                    free(strided_in); free(out_fp32); free(out_i8);
                    litenpu_session_destroy(sess);
                    w->rc = 4;
                    return NULL;
                }
            } else {
                if (memcmp(out_i8, w->ref_i8, (size_t)w->m_rows * w->n_cols) != 0) {
                    fprintf(stderr, "FAIL tid=%u it=%d: INT8 0-ULP mismatch\n", w->tid, it);
                    free(strided_in); free(out_fp32); free(out_i8);
                    litenpu_session_destroy(sess);
                    w->rc = 5;
                    return NULL;
                }
            }
        }
        free(strided_in);
        free(out_fp32);
        free(out_i8);
    } else {
        /* device_local=0: 64B (16B-multiple) zero-copy path via phys_addr -> litenpu_bo_import_external */
        litenpu_bo_t *in_bo = NULL;
        litenpu_bo_t *out_bo = NULL;
        litenpu_bo_t *ext_probe = NULL;
        size_t in_bytes = (size_t)w->m_rows * (size_t)w->k_cols;
        size_t out_bytes = (size_t)w->m_rows * (size_t)w->n_cols;

        if (litenpu_bo_alloc(w->dev, LITENPU_BO_INPUT, (uint64_t)in_bytes + 128ULL, &in_bo) != LITENPU_OK ||
            litenpu_bo_alloc(w->dev, LITENPU_BO_OUTPUT, (uint64_t)out_bytes + 128ULL, &out_bo) != LITENPU_OK) {
            fprintf(stderr, "FAIL tid=%u: bo_alloc zero-copy\n", w->tid);
            litenpu_session_destroy(sess);
            w->rc = 10;
            return NULL;
        }

        /* Also directly exercise litenpu_bo_import_external on a 64B-aligned sub-offset */
        if (litenpu_bo_import_external(
                w->dev,
                LITENPU_BO_INPUT,
                litenpu_bo_dev_addr(in_bo) + 64ULL,
                (uint8_t *)litenpu_bo_host_ptr(in_bo) + 64u,
                (uint64_t)in_bytes,
                &ext_probe) != LITENPU_OK) {
            fprintf(stderr, "FAIL tid=%u: direct bo_import_external\n", w->tid);
            litenpu_bo_free(w->dev, in_bo);
            litenpu_bo_free(w->dev, out_bo);
            litenpu_session_destroy(sess);
            w->rc = 11;
            return NULL;
        }
        memcpy(litenpu_bo_host_ptr(ext_probe), w->in_i8, in_bytes);
        (void)litenpu_bo_sync(w->dev, ext_probe, LITENPU_SYNC_TO_DEV);

        for (it = 0; it < 6; ++it) {
            litenpu_tensor_view_t inv, outv;
            litenpu_run_stats_t stats;
            memset(litenpu_bo_host_ptr(out_bo), 0, out_bytes + 128u);

            litenpu_tensor_view_init(&inv);
            inv.data = litenpu_bo_host_ptr(ext_probe);
            inv.phys_addr = litenpu_bo_dev_addr(ext_probe);
            inv.dtype = LITENPU_DTYPE_INT8;
            inv.ndim = 3u;
            inv.shape[0] = 1;
            inv.shape[1] = (int64_t)w->m_rows;
            inv.shape[2] = (int64_t)w->k_cols;

            litenpu_tensor_view_init(&outv);
            outv.data = (uint8_t *)litenpu_bo_host_ptr(out_bo) + 64u;
            outv.phys_addr = litenpu_bo_dev_addr(out_bo) + 64ULL;
            outv.dtype = LITENPU_DTYPE_INT8;
            outv.ndim = 3u;
            outv.shape[0] = 1;
            outv.shape[1] = (int64_t)w->m_rows;
            outv.shape[2] = (int64_t)w->n_cols;

            if (litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats) != LITENPU_OK) {
                fprintf(stderr, "FAIL tid=%u it=%d: session_run(zero-copy): %s\n",
                        w->tid, it, litenpu_session_last_error(sess));
                litenpu_bo_free(w->dev, ext_probe);
                litenpu_bo_free(w->dev, in_bo);
                litenpu_bo_free(w->dev, out_bo);
                litenpu_session_destroy(sess);
                w->rc = 12;
                return NULL;
            }
            if (memcmp(outv.data, w->ref_i8, out_bytes) != 0) {
                fprintf(stderr, "FAIL tid=%u it=%d: zero-copy 0-ULP mismatch\n", w->tid, it);
                litenpu_bo_free(w->dev, ext_probe);
                litenpu_bo_free(w->dev, in_bo);
                litenpu_bo_free(w->dev, out_bo);
                litenpu_session_destroy(sess);
                w->rc = 13;
                return NULL;
            }
        }

        litenpu_bo_free(w->dev, ext_probe);
        litenpu_bo_free(w->dev, in_bo);
        litenpu_bo_free(w->dev, out_bo);
    }

    litenpu_session_destroy(sess);
    w->rc = 0;
    return NULL;
}

static int run_mode_threads(
    const char    *uri,
    const char    *pkg_path,
    const float   *in_fp32,
    const float   *ref_fp32,
    const int8_t  *in_i8,
    const int8_t  *ref_i8,
    uint32_t       m_rows,
    uint32_t       k_cols,
    uint32_t       n_cols,
    float          in_scale,
    int32_t        in_zp,
    float          out_scale,
    int32_t        out_zp,
    int            mode)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    pthread_t tids[8];
    worker_arg_t args[8];
    int i;
    int rc = 0;

    if (litenpu_open_uri(uri, NULL, &dev) != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL: open_uri(%s)\n", uri);
        return 1;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    mcfg.copy_pkg_blob = true;
    if (litenpu_model_load_file(dev, pkg_path, &mcfg, &model) != LITENPU_OK || model == NULL) {
        fprintf(stderr, "FAIL: model_load_file(%s)\n", pkg_path);
        litenpu_close(dev);
        return 2;
    }

    for (i = 0; i < 8; ++i) {
        args[i].tid = (uint32_t)i;
        args[i].dev = dev;
        args[i].model = model;
        args[i].in_fp32 = in_fp32;
        args[i].ref_fp32 = ref_fp32;
        args[i].in_i8 = in_i8;
        args[i].ref_i8 = ref_i8;
        args[i].m_rows = m_rows;
        args[i].k_cols = k_cols;
        args[i].n_cols = n_cols;
        args[i].in_scale = in_scale;
        args[i].in_zp = in_zp;
        args[i].out_scale = out_scale;
        args[i].out_zp = out_zp;
        args[i].mode = mode;
        args[i].rc = -1;
        if (pthread_create(&tids[i], NULL, session_worker, &args[i]) != 0) {
            fprintf(stderr, "FAIL: pthread_create %d\n", i);
            rc = 3;
            break;
        }
    }
    for (i = 0; i < 8; ++i) {
        (void)pthread_join(tids[i], NULL);
        if (args[i].rc != 0) {
            rc = args[i].rc;
        }
    }

    litenpu_model_destroy(model);
    litenpu_close(dev);
    return rc;
}

int main(int argc, char **argv)
{
    const char *pkg_path;
    const char *in_i8_path;
    const char *ref_i8_path;
    const char *in_fp32_path;
    const char *ref_fp32_path;
    uint32_t m_rows, k_cols, n_cols;
    float in_scale, out_scale;
    int32_t in_zp, out_zp;

    litenpu_device_t *devs[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    litenpu_bo_t *bos[220];
    uint32_t i;
    size_t sz;
    int8_t *in_i8 = NULL, *ref_i8 = NULL;
    float *in_fp32 = NULL, *ref_fp32 = NULL;

    if (argc != 13) {
        fprintf(stderr, "Usage: %s pkg in_i8 ref_i8 in_fp32 ref_fp32 M K N in_sc in_zp out_sc out_zp\n", argv[0]);
        return 2;
    }
    pkg_path      = argv[1];
    in_i8_path    = argv[2];
    ref_i8_path   = argv[3];
    in_fp32_path  = argv[4];
    ref_fp32_path = argv[5];
    m_rows        = (uint32_t)strtoul(argv[6], NULL, 10);
    k_cols        = (uint32_t)strtoul(argv[7], NULL, 10);
    n_cols        = (uint32_t)strtoul(argv[8], NULL, 10);
    in_scale      = strtof(argv[9], NULL);
    in_zp         = (int32_t)strtol(argv[10], NULL, 10);
    out_scale     = strtof(argv[11], NULL);
    out_zp        = (int32_t)strtol(argv[12], NULL, 10);

    in_i8    = (int8_t *)read_file_bytes(in_i8_path, &sz);
    ref_i8   = (int8_t *)read_file_bytes(ref_i8_path, &sz);
    in_fp32  = (float *)read_file_bytes(in_fp32_path, &sz);
    ref_fp32 = (float *)read_file_bytes(ref_fp32_path, &sz);
    if (!in_i8 || !ref_i8 || !in_fp32 || !ref_fp32) {
        fprintf(stderr, "FAIL: read test vectors\n");
        return 3;
    }

    /* 1. Open 6 concurrent devices (exceeds old 4-device static limit) */
    for (i = 0u; i < 6u; ++i) {
        if (litenpu_open_uri("mock://?cores=2&features=0xf", NULL, &devs[i]) != LITENPU_OK ||
            devs[i] == NULL || litenpu_get_num_cores(devs[i]) != 2u) {
            fprintf(stderr, "FAIL: open 6 concurrent devices at idx=%u\n", i);
            return 4;
        }
    }

    /* 2. Allocate 220 concurrent BOs on devs[0] (exceeds old 128-BO static limit) */
    memset(bos, 0, sizeof(bos));
    for (i = 0u; i < 220u; ++i) {
        if (litenpu_bo_alloc(devs[0], LITENPU_BO_ARENA, 256u, &bos[i]) != LITENPU_OK || bos[i] == NULL) {
            fprintf(stderr, "FAIL: bo_alloc #220 failed at i=%u\n", i);
            return 5;
        }
        ((uint32_t *)litenpu_bo_host_ptr(bos[i]))[0] = 0xA5000000u | i;
    }
    for (i = 0u; i < 220u; ++i) {
        if (((uint32_t *)litenpu_bo_host_ptr(bos[i]))[0] != (0xA5000000u | i)) {
            fprintf(stderr, "FAIL: BO data mismatch at i=%u\n", i);
            return 6;
        }
        if (litenpu_bo_free(devs[0], bos[i]) != LITENPU_OK) {
            fprintf(stderr, "FAIL: bo_free at i=%u\n", i);
            return 7;
        }
    }
    for (i = 0u; i < 6u; ++i) {
        litenpu_close(devs[i]);
        devs[i] = NULL;
    }

    /* 3. Share 1 litenpu_model_t across 8 threads (device_local=1 unaligned FP32) */
    if (run_mode_threads("mock://?cores=2&device_local=1&features=0xf",
                         pkg_path, in_fp32, ref_fp32, in_i8, ref_i8,
                         m_rows, k_cols, n_cols, in_scale, in_zp, out_scale, out_zp, 0) != 0) {
        return 8;
    }

    /* 4. Share 1 litenpu_model_t across 8 threads (device_local=0 zero-copy bo_import_external) */
    if (run_mode_threads("mock://?cores=2&device_local=0&features=0xf",
                         pkg_path, in_fp32, ref_fp32, in_i8, ref_i8,
                         m_rows, k_cols, n_cols, in_scale, in_zp, out_scale, out_zp, 1) != 0) {
        return 9;
    }

    free(in_i8); free(ref_i8); free(in_fp32); free(ref_fp32);
    printf("PASS devices=6 bos=220 threads=8x2 0-ULP\n");
    return 0;
}
"""


# 4a. ONNX Runtime CustomOp C Test Harness (links liblitenpu_ort.so) --------------------------------

_ORT_ADAPTER_TEST_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_custom_op.h"

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

int main(int argc, char **argv)
{
    size_t pkg_len = 0u, in_len = 0u, ref_len = 0u;
    uint8_t *pkg, *in_q, *ref_q, *out_q;
    litenpu_ort_kernel_t *kern = NULL;
    const OrtCustomOp *desc;
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t stats;
    int rc;

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <pkg> <in_q> <ref_q>\n", argv[0]);
        return 2;
    }
    pkg   = read_file(argv[1], &pkg_len);
    in_q  = read_file(argv[2], &in_len);
    ref_q = read_file(argv[3], &ref_len);
    out_q = (uint8_t *)calloc(ref_len, 1u);
    if (!pkg || !in_q || !ref_q || !out_q) return 3;

    desc = litenpu_ort_get_custom_op_descriptor();
    if (desc == NULL || strcmp(desc->GetName(desc), LITENPU_ORT_OP_NAME) != 0) {
        fprintf(stderr, "FAIL: ORT CustomOp descriptor mismatch\n");
        return 4;
    }

    rc = litenpu_ort_custom_op_create(
        "mock://?features=0x3&onchip_kb=64",
        pkg, pkg_len, LITENPU_FALLBACK_DISABLED, &kern);
    if (rc != LITENPU_OK || kern == NULL) {
        fprintf(stderr, "FAIL: litenpu_ort_custom_op_create rc=%d\n", rc);
        return 5;
    }
    if (litenpu_ort_custom_op_num_inputs(kern) != 1u ||
        litenpu_ort_custom_op_num_outputs(kern) != 1u) {
        fprintf(stderr, "FAIL: ORT IO count mismatch\n");
        litenpu_ort_custom_op_destroy(kern);
        return 6;
    }

    litenpu_tensor_view_init(&inv);
    inv.data = in_q;
    inv.dtype = LITENPU_DTYPE_INT8;
    inv.ndim = 1u;
    inv.shape[0] = (int64_t)in_len;

    litenpu_tensor_view_init(&outv);
    outv.data = out_q;
    outv.dtype = LITENPU_DTYPE_INT8;
    outv.ndim = 1u;
    outv.shape[0] = (int64_t)ref_len;

    memset(&stats, 0, sizeof(stats));
    rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_ort_custom_op_compute rc=%d (%s)\n",
                rc, litenpu_ort_custom_op_last_error(kern));
        litenpu_ort_custom_op_destroy(kern);
        return 7;
    }

    if (memcmp(out_q, ref_q, ref_len) != 0) {
        fprintf(stderr, "FAIL: ORT CustomOp 0-ULP mismatch\n");
        litenpu_ort_custom_op_destroy(kern);
        return 8;
    }

    litenpu_ort_custom_op_destroy(kern);
    free(pkg); free(in_q); free(ref_q); free(out_q);
    printf("PASS ORT bytes=%zu hw_layers=%u 0-ULP\n", ref_len, stats.hw_layers);
    return 0;
}
"""


# 4b. ExecuTorch C++17 Backend Test Harness (links liblitenpu_et.a + liblitenpu.a) -----------------

_ET_ADAPTER_TEST_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "litenpu_et_backend.h"

namespace {

std::vector<uint8_t> read_bin(const char *path)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(sz));
    }
    return buf;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <etlt_blob> <in_q> <ref_q>\n", argv[0]);
        return 2;
    }

    auto blob  = read_bin(argv[1]);
    auto in_q  = read_bin(argv[2]);
    auto ref_q = read_bin(argv[3]);
    if (blob.empty() || in_q.empty() || ref_q.empty()) {
        std::fprintf(stderr, "FAIL: empty input file\n");
        return 3;
    }
    std::vector<uint8_t> out_q(ref_q.size(), 0u);

    litenpu::executorch::LiteNPUBackend backend;
    if (!backend.is_available()) {
        std::fprintf(stderr, "FAIL: LiteNPUBackend::is_available() returned false\n");
        return 4;
    }

    litenpu::executorch::ProcessedBlob processed{blob.data(), blob.size()};
    std::vector<litenpu::executorch::CompileSpec> specs{
        {"device_uri", "mock://?features=0x3&onchip_kb=64"},
    };
    litenpu::executorch::BackendHandle *handle = nullptr;
    int rc = backend.init(processed, specs, &handle);
    if (rc != LITENPU_OK || handle == nullptr) {
        std::fprintf(stderr, "FAIL: LiteNPUBackend::init rc=%d\n", rc);
        return 5;
    }
    if (litenpu::executorch::LiteNPUBackend::num_inputs(handle) != 1u ||
        litenpu::executorch::LiteNPUBackend::num_outputs(handle) != 1u) {
        std::fprintf(stderr, "FAIL: IO count mismatch\n");
        backend.destroy(handle);
        return 6;
    }

    litenpu::executorch::TensorView args[2];
    args[0].data      = in_q.data();
    args[0].dtype     = litenpu::executorch::ScalarType::Char;
    args[0].ndim      = 1u;
    args[0].shape[0]  = static_cast<int64_t>(in_q.size());

    args[1].data      = out_q.data();
    args[1].dtype     = litenpu::executorch::ScalarType::Char;
    args[1].ndim      = 1u;
    args[1].shape[0]  = static_cast<int64_t>(out_q.size());

    litenpu::executorch::EValueSpan span{args, 2u};
    litenpu_run_stats_t stats{};
    rc = backend.execute(handle, span, &stats);
    if (rc != LITENPU_OK) {
        std::fprintf(stderr, "FAIL: LiteNPUBackend::execute rc=%d (%s)\n",
                     rc, litenpu::executorch::LiteNPUBackend::last_error(handle));
        backend.destroy(handle);
        return 7;
    }

    if (std::memcmp(out_q.data(), ref_q.data(), ref_q.size()) != 0) {
        std::fprintf(stderr, "FAIL: ExecuTorch backend 0-ULP mismatch\n");
        backend.destroy(handle);
        return 8;
    }

    backend.destroy(handle);
    std::printf("PASS ExecuTorch bytes=%zu hw_layers=%u 0-ULP\n", ref_q.size(), stats.hw_layers);
    return 0;
}
"""


def _build_mixed_cnn_prelu_onnx() -> tuple[onnx.ModelProto, onnx.ModelProto, np.ndarray]:
    """Build a mixed QDQ ONNX model (Conv+Relu+Flatten+Gemm -> PRelu) and standalone CNN subgraph."""
    rng = np.random.default_rng(2026)

    def _make_prefix(b: OnnxQDQGraphBuilder) -> str:
        x_dq = b.qdq("X", "in", 0.03, -4)
        c0 = b.conv2d(rng, x_dq, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
        b.nodes.append(helper.make_node("Flatten", [c0], ["flat"], axis=1, name="flat"))
        g0 = b.linear(rng, "flat", "fc0", 16 * 4 * 4, 16, act="relu", use_gemm_transb=True)
        return g0

    # Standalone HW-accelerable subgraph (Conv+Relu+Flatten+Gemm)
    b_sub = OnnxQDQGraphBuilder("hw_cnn_sub", act_dtype=DType.INT8)
    g0_sub = _make_prefix(b_sub)
    sub_model = b_sub.finalize("X", (1, 16, 4, 4), g0_sub, (1, 16))

    # Full mixed model: Conv+Relu+Flatten+Gemm followed by PRelu (CPU-only in disabled mode)
    b_mix = OnnxQDQGraphBuilder("mixed_cnn_prelu", act_dtype=DType.INT8)
    g0_mix = _make_prefix(b_mix)
    sl = b_mix.const("prelu_slope", rng.uniform(0.1, 0.3, size=(16,)).astype(np.float32))
    b_mix.nodes.append(helper.make_node("PRelu", [g0_mix, sl], ["prelu_r"], name="cpu_prelu"))
    y_mix = b_mix.qdq("prelu_r", "out", 0.035, -2)
    mix_model = b_mix.finalize("X", (1, 16, 4, 4), y_mix, (1, 16))

    x_fp = rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)
    return mix_model, sub_model, x_fp


def _build_broad_model_suite() -> list[tuple[str, onnx.ModelProto, dict[str, np.ndarray], bool]]:
    """Build 18 real QDQ ONNX models covering FULL HW ops, hybrid CPU fallbacks, and Multi-IO."""
    rng = np.random.default_rng(2468)
    cases: list[tuple[str, onnx.ModelProto, dict[str, np.ndarray], bool]] = []

    # 1. W4A8 comprehensive (INT4/UINT4 per-channel + group_quant + MatMulNBits)
    m_w4a8 = build_w4a8_comprehensive_onnx(m_rows=8, seed=43)
    cases.append(("w4a8", m_w4a8, {"X": rng.uniform(-1.0, 1.0, size=(1, 8, 48)).astype(np.float32)}, False))

    # 2. ViT-B/16 (16x16 patch conv, stride=16)
    b_vit = OnnxQDQGraphBuilder("vit_b16_patch", act_dtype=DType.INT8)
    xv = b_vit.qdq("X", "in", 0.04, -3)
    cv = b_vit.conv2d(rng, xv, "patch", 16, 16, kh=16, kw=16, stride=16, pad=0, act=None)
    m_vit = b_vit.finalize("X", (1, 16, 32, 32), cv, (1, 16, 2, 2))
    cases.append(("vit_b16_patch", m_vit, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 32, 32)).astype(np.float32)}, False))

    # 3. NormReduce 4096B LayerNorm
    b_ln = OnnxQDQGraphBuilder("ln_4096", act_dtype=DType.INT8)
    xl = b_ln.qdq("X", "in", 0.03, -4)
    gl = b_ln.const("gamma", rng.uniform(0.6, 1.4, size=(4096,)).astype(np.float32))
    bl = b_ln.const("beta", rng.uniform(-0.3, 0.3, size=(4096,)).astype(np.float32))
    b_ln.nodes.append(helper.make_node("LayerNormalization", [xl, gl, bl], ["ln_r"], axis=-1, epsilon=1e-5))
    yl = b_ln.qdq("ln_r", "out", 0.035, 2)
    m_ln = b_ln.finalize("X", (1, 2, 4096), yl, (1, 2, 4096))
    cases.append(("norm_ln_4096", m_ln, {"X": rng.uniform(-1.0, 1.0, size=(1, 2, 4096)).astype(np.float32)}, False))

    # 4. NormReduce 3072B RMSNorm
    b_rms = OnnxQDQGraphBuilder("rms_3072", act_dtype=DType.INT8)
    xr = b_rms.qdq("X", "in", 0.03, -4)
    gr = b_rms.const("gamma", rng.uniform(0.6, 1.4, size=(3072,)).astype(np.float32))
    b_rms.nodes.append(helper.make_node("SimplifiedLayerNormalization", [xr, gr], ["rms_r"], axis=-1, epsilon=1e-5))
    yr = b_rms.qdq("rms_r", "out", 0.035, -2)
    m_rms = b_rms.finalize("X", (1, 2, 3072), yr, (1, 2, 3072))
    cases.append(("norm_rms_3072", m_rms, {"X": rng.uniform(-1.0, 1.0, size=(1, 2, 3072)).astype(np.float32)}, False))

    # 5. NormReduce 4096B Row-Softmax
    b_sm = OnnxQDQGraphBuilder("softmax_4096", act_dtype=DType.INT8)
    xs = b_sm.qdq("X", "in", 0.05, 0)
    b_sm.nodes.append(helper.make_node("Softmax", [xs], ["sm_r"], axis=-1))
    ys = b_sm.qdq("sm_r", "out", 1.0 / 256.0, -128)
    m_sm = b_sm.finalize("X", (1, 2, 4096), ys, (1, 2, 4096))
    cases.append(("norm_softmax_4096", m_sm, {"X": rng.uniform(-1.0, 1.0, size=(1, 2, 4096)).astype(np.float32)}, False))

    # 6. RESIZE_NN (C=512, 2x2 nearest)
    b_rnn = OnnxQDQGraphBuilder("resize_nn_512", act_dtype=DType.INT8)
    xrn = b_rnn.qdq("X", "in", 0.025, -5)
    b_rnn.nodes.append(
        helper.make_node(
            "Resize",
            [xrn, b_rnn.const("roi", np.array([], dtype=np.float32)), b_rnn.const("sc", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))],
            ["rsz_nn"],
            mode="nearest",
        )
    )
    m_rnn = b_rnn.finalize("X", (1, 512, 1, 2), "rsz_nn", (1, 512, 2, 4))
    cases.append(("resize_nn_512", m_rnn, {"X": rng.uniform(-1.0, 1.0, size=(1, 512, 1, 2)).astype(np.float32)}, False))

    # 7. Resize(bilinear)
    b_rbl = OnnxQDQGraphBuilder("resize_bilinear", act_dtype=DType.INT8)
    xrb = b_rbl.qdq("X", "in", 0.03, -5)
    b_rbl.nodes.append(
        helper.make_node(
            "Resize",
            [xrb, b_rbl.const("roi", np.array([], dtype=np.float32)), b_rbl.const("sc", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))],
            ["rsz_bl"],
            mode="linear",
        )
    )
    yrb = b_rbl.qdq("rsz_bl", "out", 0.03, -5)
    m_rbl = b_rbl.finalize("X", (1, 8, 3, 4), yrb, (1, 8, 6, 8))
    cases.append(("resize_bilinear", m_rbl, {"X": rng.uniform(-1.0, 1.0, size=(1, 8, 3, 4)).astype(np.float32)}, False))

    # 8 & 9. DepthToSpace (DCR & CRD)
    for mode_s in ("DCR", "CRD"):
        b_d2s = OnnxQDQGraphBuilder(f"d2s_{mode_s}", act_dtype=DType.INT8)
        xd = b_d2s.qdq("X", "in", 0.03, 0)
        b_d2s.nodes.append(helper.make_node("DepthToSpace", [xd], ["d2s_r"], blocksize=2, mode=mode_s))
        m_d2s = b_d2s.finalize("X", (1, 16, 3, 4), "d2s_r", (1, 4, 6, 8))
        cases.append((f"d2s_{mode_s.lower()}", m_d2s, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 3, 4)).astype(np.float32)}, False))

    # 10. GroupNormalization (opset 23 requires per-channel 1-D `(C,)` scale & bias)
    b_gn = OnnxQDQGraphBuilder("groupnorm", act_dtype=DType.INT8)
    xg = b_gn.qdq("X", "in", 0.03, -2)
    b_gn.nodes.append(
        helper.make_node(
            "GroupNormalization",
            [xg, b_gn.const("g", rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)), b_gn.const("b", rng.uniform(-0.2, 0.2, size=(16,)).astype(np.float32))],
            ["gn_r"],
            num_groups=4,
            epsilon=1e-5,
        )
    )
    yg = b_gn.qdq("gn_r", "out", 0.035, 1)
    m_gn = b_gn.finalize("X", (1, 16, 4, 4), yg, (1, 16, 4, 4))
    onnx.checker.check_model(m_gn)
    cases.append(("groupnorm", m_gn, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)}, False))

    # 11. PRelu
    b_pr = OnnxQDQGraphBuilder("prelu", act_dtype=DType.INT8)
    xp = b_pr.qdq("X", "in", 0.03, -4)
    b_pr.nodes.append(helper.make_node("PRelu", [xp, b_pr.const("sl", rng.uniform(0.05, 0.4, size=(1, 16, 1, 1)).astype(np.float32))], ["pr_r"]))
    yp = b_pr.qdq("pr_r", "out", 0.03, -4)
    m_pr = b_pr.finalize("X", (1, 16, 4, 4), yp, (1, 16, 4, 4))
    cases.append(("prelu", m_pr, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)}, False))

    # 12 & 13. ReduceMean & ReduceMax
    for red_op in ("ReduceMean", "ReduceMax"):
        b_rd = OnnxQDQGraphBuilder(f"red_{red_op.lower()}", act_dtype=DType.INT8)
        xrd = b_rd.qdq("X", "in", 0.03, -4)
        b_rd.nodes.append(helper.make_node(red_op, [xrd, b_rd.const("axes", np.array([1], dtype=np.int64))], ["rd_r"], keepdims=1))
        yrd = b_rd.qdq("rd_r", "out", 0.03, 0)
        m_rd = b_rd.finalize("X", (1, 16, 4, 4), yrd, (1, 1, 4, 4))
        cases.append((red_op.lower(), m_rd, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)}, False))

    # 14. Where (3-input Multi-IO)
    b_wh = OnnxQDQGraphBuilder("where_op", act_dtype=DType.INT8)
    x_wh = b_wh.qdq("X", "x", 0.03, -2)
    y_wh = b_wh.qdq("Y", "y", 0.03, 3)
    b_wh.nodes.append(helper.make_node("Where", ["COND", x_wh, y_wh], ["wh_r"]))
    z_wh = b_wh.qdq("wh_r", "out", 0.03, 0)
    g_wh = helper.make_graph(
        b_wh.nodes,
        "where_graph",
        [
            helper.make_tensor_value_info("COND", TensorProto.BOOL, [1, 16, 1]),
            helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 8]),
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 8]),
        ],
        [helper.make_tensor_value_info(z_wh, TensorProto.FLOAT, [1, 16, 8])],
        initializer=b_wh.inits,
    )
    m_wh = helper.make_model(g_wh, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(m_wh)
    cases.append((
        "where",
        m_wh,
        {
            "COND": rng.integers(0, 2, size=(1, 16, 1), dtype=bool),
            "X": rng.uniform(-1.0, 1.0, size=(1, 16, 8)).astype(np.float32),
            "Y": rng.uniform(-1.0, 1.0, size=(1, 16, 8)).astype(np.float32),
        },
        True,
    ))

    # 15. Pad(reflect)
    b_pd = OnnxQDQGraphBuilder("pad_reflect", act_dtype=DType.INT8)
    xpd = b_pd.qdq("X", "in", 0.03, -4)
    b_pd.nodes.append(helper.make_node("Pad", [xpd, b_pd.const("pads", np.array([0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64))], ["pd_r"], mode="reflect"))
    m_pd = b_pd.finalize("X", (1, 8, 4, 5), "pd_r", (1, 8, 7, 8))
    cases.append(("pad_reflect", m_pd, {"X": rng.uniform(-1.0, 1.0, size=(1, 8, 4, 5)).astype(np.float32)}, False))

    # 16. Conv1d + MaxPool1d (3D [1, C, L])
    b_c1 = OnnxQDQGraphBuilder("conv1d", act_dtype=DType.INT8)
    xc1 = b_c1.qdq("X", "in", 0.03, -4)
    w_fp = (rng.standard_normal((16, 16, 3)) * 0.15).astype(np.float32)
    sc_w = np.maximum(np.max(np.abs(w_fp), axis=(1, 2)) / 110.0, 1e-4).astype(np.float32)
    zp_w = np.zeros((16,), dtype=np.int8)
    w_q = np.clip(np.rint(w_fp / sc_w[:, None, None]), -127, 127).astype(np.int8)
    b_c1.nodes.append(helper.make_node("DequantizeLinear", [b_c1.const("wq", w_q), b_c1.const("ws", sc_w), b_c1.const("wz", zp_w)], ["wdq"], axis=0))
    bn = b_c1.const("cb", (rng.standard_normal((16,)) * 0.05).astype(np.float32))
    b_c1.nodes.append(helper.make_node("Conv", [xc1, "wdq", bn], ["c1d_r"], strides=[1], pads=[1, 1], dilations=[1]))
    b_c1.nodes.append(helper.make_node("Relu", ["c1d_r"], ["c1d_relu"]))
    c1d_dq = b_c1.qdq("c1d_relu", "c1d", 0.035, -128)
    b_c1.nodes.append(helper.make_node("MaxPool", [c1d_dq], ["mp1d_r"], kernel_shape=[3], strides=[2], pads=[1, 1]))
    mp1d_dq = b_c1.qdq("mp1d_r", "mp1d", 0.035, -128)
    m_c1 = b_c1.finalize("X", (1, 16, 32), mp1d_dq, (1, 16, 16))
    cases.append(("conv1d", m_c1, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 32)).astype(np.float32)}, False))

    # 17. GlobalMaxPool
    b_gm = OnnxQDQGraphBuilder("global_maxpool", act_dtype=DType.INT8)
    xgm = b_gm.qdq("X", "in", 0.03, -6)
    cgm = b_gm.conv2d(rng, xgm, "c0", 3, 16, kh=3, kw=3, pad=1, act="relu")
    b_gm.nodes.append(helper.make_node("GlobalMaxPool", [cgm], ["gmp_r"]))
    ygm = b_gm.qdq("gmp_r", "gmp", 0.03, -6)
    m_gm = b_gm.finalize("X", (1, 3, 6, 6), ygm, (1, 16, 1, 1))
    cases.append(("global_maxpool", m_gm, {"X": rng.uniform(-1.0, 1.0, size=(1, 3, 6, 6)).astype(np.float32)}, False))

    # 18. 2-input / 2-output Multi-IO ONNX model
    b_mio = OnnxQDQGraphBuilder("multi_io_2in_2out", act_dtype=DType.INT8)
    x0_dq = b_mio.qdq("X0", "in0", 0.03, -4)
    x1_dq = b_mio.qdq("X1", "in1", 0.03, 5)
    b_mio.nodes.append(helper.make_node("Add", [x0_dq, x1_dq], ["add_r"]))
    add_dq = b_mio.qdq("add_r", "add", 0.04, 0)
    b_mio.nodes.append(helper.make_node("Split", [add_dq, b_mio.const("sp_sz", np.array([16, 16], dtype=np.int64))], ["sp0", "sp1"], axis=1))
    y0 = b_mio.conv2d(rng, "sp0", "head0", 16, 8, kh=1, kw=1, pad=0, act="relu")
    y1 = b_mio.conv2d(rng, "sp1", "head1", 16, 12, kh=1, kw=1, pad=0, act=None)
    g_mio = helper.make_graph(
        b_mio.nodes,
        "multi_io_2in_2out",
        [
            helper.make_tensor_value_info("X0", TensorProto.FLOAT, [1, 32, 4, 4]),
            helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 32, 4, 4]),
        ],
        [
            helper.make_tensor_value_info(y0, TensorProto.FLOAT, [1, 8, 4, 4]),
            helper.make_tensor_value_info(y1, TensorProto.FLOAT, [1, 12, 4, 4]),
        ],
        initializer=b_mio.inits,
    )
    m_mio = helper.make_model(g_mio, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(m_mio)
    cases.append((
        "multi_io_2in_2out",
        m_mio,
        {
            "X0": rng.uniform(-1.0, 1.0, size=(1, 32, 4, 4)).astype(np.float32),
            "X1": rng.uniform(-1.0, 1.0, size=(1, 32, 4, 4)).astype(np.float32),
        },
        True,
    ))

    return cases


class TestV4DriverLinuxAndRunner(unittest.TestCase):
    """Comprehensive ASAN+UBSAN & TSAN 0-ULP verification of Stage 2 driver, runner, session & adapters."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("verify_2v2")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_large_graph_streaming_1023_and_31_slot_ring_asan_ubsan(self) -> None:
        """Stream >2,500-desc GEMM chain on ring_order=10 (1023) & ring_order=5 (31) with 0-ULP under ASAN+UBSAN."""
        work = self._work_root / "t1_large_ring"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "large_ring_test.c"
        src.write_text(_LARGE_GRAPH_STREAMING_C, encoding="utf-8")

        bin_path = _compile_host_c_binary(
            work,
            "large_ring_test_asan",
            src,
            ["-fsanitize=address,undefined"],
        )
        proc = subprocess.run(
            [str(bin_path)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Large-graph ring streaming failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS ring_order=10", proc.stdout)
        self.assertIn("PASS ring_order=5", proc.stdout)
        self.assertIn("max_abs_diff=0", proc.stdout)

    def test_02_baremetal_auto_cpu_fallback_broad_models_0ulp(self) -> None:
        """Run 18 FULL-compiled models on CORE_BASE(0x0), CNN(0x3), FULL(0xf) with 0-ULP + DISABLED gating."""
        work = self._work_root / "t2_runner_broad"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "runner_batch.c"
        src.write_text(_RUNNER_BATCH_HARNESS_C, encoding="utf-8")

        runner_bin = _compile_host_c_binary(
            work,
            "runner_batch_asan",
            src,
            ["-fsanitize=address,undefined"],
        )

        cfg_full = HardwareConfig(features="FULL")
        cfg_cnn = HardwareConfig(features="CNN")
        device_presets = [
            ("core_base", "mock://?features=0x0&onchip_kb=0"),
            ("cnn",       "mock://?features=0x3&onchip_kb=64"),
            ("full",      "mock://?features=0xf&onchip_kb=64"),
        ]

        cases = _build_broad_model_suite()
        self.assertGreaterEqual(len(cases), 18)

        manifest_lines: list[str] = []
        verify_jobs: list[tuple[str, str, list[tuple[Path, np.ndarray]]]] = []

        for name, model, inputs_fp, is_multi in cases:
            case_dir = work / name
            case_dir.mkdir(parents=True, exist_ok=True)
            compiled = compile_onnx_to_package(model, hw_config=cfg_full)
            pkg_path = case_dir / "model.pkg.bin"
            pkg_path.write_bytes(compiled.pkg_bytes)

            emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg_full)
            if not is_multi and compiled.header.reserved_u8 == 0:
                x_fp = next(iter(inputs_fp.values()))
                t_in = compiled.graph_ir.input_tensor
                is_ncl3d = (t_in.orig_nchw_shape is not None and len(compiled.graph_ir.input_nchw_shape) == 3)
                if is_ncl3d:
                    q_in = quantize_input_nchw_to_nhwc(
                        x_fp, compiled.graph_ir.input_scale, compiled.graph_ir.input_zp,
                        t_in.dtype, nchw=False, ncl_3d=True,
                    )
                else:
                    q_in = quantize_for_graph(compiled.graph_ir, x_fp)
                in_path = case_dir / "in_0.bin"
                in_path.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).tobytes())
                ref_out = np.ascontiguousarray(emu.run(q_in)).view(np.uint8).reshape(-1)
                in_paths = [in_path]
                ref_outs = [ref_out]
            else:
                bindings = unpack_package_io_bindings(compiled.pkg_bytes, compiled.header)
                in_bindings = [b for b in bindings if b.direction == IO_DIR_INPUT]
                out_bindings = [b for b in bindings if b.direction == IO_DIR_OUTPUT]
                q_in_map: dict[str, np.ndarray] = {}
                in_paths = []
                for idx, bd in enumerate(in_bindings):
                    t_ir = compiled.graph_ir.tensors[bd.name]
                    q_arr = quantize_input_nchw_to_nhwc(
                        inputs_fp[bd.name],
                        float(t_ir.scale.reshape(-1)[0]),
                        int(t_ir.zero_point),
                        t_ir.dtype,
                        nchw=(t_ir.orig_nchw_shape is not None),
                    )
                    q_in_map[bd.name] = q_arr
                    ip = case_dir / f"in_{idx}.bin"
                    ip.write_bytes(np.ascontiguousarray(q_arr).view(np.uint8).tobytes())
                    in_paths.append(ip)
                emu_outs = emu.run_multi(q_in_map)
                ref_outs = [
                    np.ascontiguousarray(emu_outs[bd.name]).view(np.uint8).reshape(-1)
                    for bd in out_bindings
                ]

            for preset_tag, uri in device_presets:
                out_paths: list[Path] = []
                expected_pairs: list[tuple[Path, np.ndarray]] = []
                for o_idx, ref_arr in enumerate(ref_outs):
                    op = case_dir / f"out_{preset_tag}_{o_idx}.bin"
                    out_paths.append(op)
                    expected_pairs.append((op, ref_arr))
                in_tokens = " ".join(str(p) for p in in_paths)
                out_tokens = " ".join(str(p) for p in out_paths)
                manifest_lines.append(
                    f"RUN {uri} auto_cpu {pkg_path} {len(in_paths)} {in_tokens} {len(out_paths)} {out_tokens}"
                )
                verify_jobs.append((name, preset_tag, expected_pairs))

        # Policy LITENPU_FALLBACK_DISABLED gating checks:
        # 1) FULL model (e.g. w4a8 / vit_b16_patch / norm_ln_4096) rejected on CORE_BASE with -8 (LITENPU_ERR_HW_CAPS_MISMATCH)
        for full_name in ("w4a8", "vit_b16_patch", "norm_ln_4096"):
            pkg_p = work / full_name / "model.pkg.bin"
            manifest_lines.append(
                f"EXPECT_RC mock://?features=0x0&onchip_kb=0 disabled {pkg_p} -8"
            )

        # 2) 100%-HW CNN subgraph accepted on CNN (0x3) with LITENPU_FALLBACK_DISABLED and 0-ULP
        _, cnn_sub, cnn_x = _build_mixed_cnn_prelu_onnx()
        cnn_comp = compile_onnx_to_package(cnn_sub, hw_config=cfg_cnn)
        self.assertTrue(
            all(
                (d.flags & int(LayerFlags.HW_ACCELERATED))
                or int(d.op_type) in (int(OpType.NOP), int(OpType.FLATTEN_RESHAPE), int(OpType.QUANTIZE_INPUT), int(OpType.DEQUANTIZE_OUTPUT))
                for d in cnn_comp.lowered.layer_descs
            )
        )
        cnn_dir = work / "cnn_pure_hw"
        cnn_dir.mkdir(parents=True, exist_ok=True)
        cnn_pkg = cnn_dir / "cnn_sub.pkg.bin"
        cnn_pkg.write_bytes(cnn_comp.pkg_bytes)
        cnn_q_in = quantize_for_graph(cnn_comp.graph_ir, cnn_x)
        cnn_in_p = cnn_dir / "in_0.bin"
        cnn_in_p.write_bytes(np.ascontiguousarray(cnn_q_in).view(np.uint8).tobytes())
        cnn_out_p = cnn_dir / "out_0.bin"
        cnn_ref = np.ascontiguousarray(GoldenTileEmulator(cnn_comp.pkg_bytes, hw_config=cfg_cnn).run(cnn_q_in)).view(np.uint8).reshape(-1)
        manifest_lines.append(
            f"RUN mock://?features=0x3&onchip_kb=64 disabled {cnn_pkg} 1 {cnn_in_p} 1 {cnn_out_p}"
        )
        verify_jobs.append(("cnn_pure_hw_disabled", "cnn", [(cnn_out_p, cnn_ref)]))

        manifest_path = work / "manifest.txt"
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [str(runner_bin), str(manifest_path)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Runner broad model suite failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

        # Strict 0-ULP check on every single model x every device preset
        checked_runs = 0
        for name, preset_tag, expected_pairs in verify_jobs:
            for o_idx, (out_path, ref_bytes) in enumerate(expected_pairs):
                self.assertTrue(out_path.is_file(), f"Missing output {out_path}")
                got_bytes = np.frombuffer(out_path.read_bytes(), dtype=np.uint8)
                self.assertEqual(
                    got_bytes.size,
                    ref_bytes.size,
                    f"Byte size mismatch on {name} [{preset_tag}] out[{o_idx}]",
                )
                max_abs_diff = int(np.max(np.abs(got_bytes.astype(np.int16) - ref_bytes.astype(np.int16))))
                self.assertEqual(
                    max_abs_diff,
                    0,
                    f"0-ULP mismatch on {name} [{preset_tag}] out[{o_idx}]: max_abs_diff={max_abs_diff}",
                )
            checked_runs += 1
        self.assertEqual(checked_runs, 18 * 3 + 1)

    def test_03_linux_multithreaded_8_sessions_tsan_and_asan(self) -> None:
        """Test 6 devices, 220 BOs, and 1 shared model across 8 threads under both TSAN and ASAN+UBSAN."""
        work = self._work_root / "t3_mt_sessions"
        work.mkdir(parents=True, exist_ok=True)
        src = work / "mt_session_test.c"
        src.write_text(_MULTITHREAD_SESSION_C, encoding="utf-8")

        # Compile an INT8 GEMM model (M=8, K=16, N=16) so both FP32 unaligned staging and 64B zero-copy work
        m_rows, k_cols, n_cols = 8, 16, 16
        model = build_parametric_gemm_onnx(
            m_rows=m_rows, k_cols=k_cols, n_cols=n_cols, hidden_dim=16,
            act_dtype=DType.INT8, act="relu", seed=77,
        )
        cfg_full = HardwareConfig(features="FULL")
        compiled = compile_onnx_to_package(model, hw_config=cfg_full)
        rng = np.random.default_rng(777)
        x_fp_seed = rng.uniform(-1.0, 1.0, size=(1, m_rows, k_cols)).astype(np.float32)
        in_scale = float(compiled.graph_ir.input_scale)
        in_zp = int(compiled.graph_ir.input_zp)
        out_scale = float(compiled.graph_ir.output_scale)
        out_zp = int(compiled.graph_ir.output_zp)

        q_in = quantize_for_graph(compiled.graph_ir, x_fp_seed).astype(np.int8)
        # Construct exact FP32 values whose quantize_f32 yields q_in bit-for-bit
        x_fp_exact = ((q_in.astype(np.float32) - np.float32(in_zp)) * np.float32(in_scale)).astype(np.float32)
        q_out = np.asarray(GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg_full).run(q_in), dtype=np.int8).reshape(-1)
        ref_fp_exact = ((q_out.astype(np.float32) - np.float32(out_zp)) * np.float32(out_scale)).astype(np.float32)

        pkg_path = work / "mt_gemm.pkg.bin"
        in_i8_path = work / "in_i8.bin"
        ref_i8_path = work / "ref_i8.bin"
        in_fp_path = work / "in_fp32.bin"
        ref_fp_path = work / "ref_fp32.bin"

        pkg_path.write_bytes(compiled.pkg_bytes)
        in_i8_path.write_bytes(np.ascontiguousarray(q_in).tobytes())
        ref_i8_path.write_bytes(np.ascontiguousarray(q_out).tobytes())
        in_fp_path.write_bytes(np.ascontiguousarray(x_fp_exact).tobytes())
        ref_fp_path.write_bytes(np.ascontiguousarray(ref_fp_exact).tobytes())

        cmd_args = [
            str(pkg_path),
            str(in_i8_path),
            str(ref_i8_path),
            str(in_fp_path),
            str(ref_fp_path),
            str(m_rows),
            str(k_cols),
            str(n_cols),
            f"{in_scale:.10e}",
            str(in_zp),
            f"{out_scale:.10e}",
            str(out_zp),
        ]

        # Build & run with TSAN
        tsan_bin = _compile_host_c_binary(
            work, "mt_session_tsan", src, ["-fsanitize=thread"],
        )
        tsan_proc = subprocess.run(
            [str(tsan_bin), *cmd_args],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            tsan_proc.returncode,
            0,
            f"TSAN multi-thread session test failed (rc={tsan_proc.returncode}):\n"
            f"STDOUT:\n{tsan_proc.stdout}\nSTDERR:\n{tsan_proc.stderr}",
        )
        self.assertIn("PASS devices=6 bos=220 threads=8x2 0-ULP", tsan_proc.stdout)

        # Build & run with ASAN+UBSAN
        asan_bin = _compile_host_c_binary(
            work, "mt_session_asan", src, ["-fsanitize=address,undefined"],
        )
        asan_proc = subprocess.run(
            [str(asan_bin), *cmd_args],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            asan_proc.returncode,
            0,
            f"ASAN+UBSAN multi-thread session test failed (rc={asan_proc.returncode}):\n"
            f"STDOUT:\n{asan_proc.stdout}\nSTDERR:\n{asan_proc.stderr}",
        )
        self.assertIn("PASS devices=6 bos=220 threads=8x2 0-ULP", asan_proc.stdout)

    def test_04_e2e_onnxruntime_and_executorch_adapters_0ulp(self) -> None:
        """Verify ONNX Runtime ep_partitioner + liblitenpu_ort.so and ExecuTorch ETLT + LiteNPUBackend 0-ULP."""
        work = self._work_root / "t4_adapters"
        work.mkdir(parents=True, exist_ok=True)
        drv_asan_rel = os.path.relpath(work / "drv_asan", _REPO_ROOT)
        cc = _find_compiler("CC", "gcc")
        cxx = _find_compiler("CXX", "g++")
        self.assertIsNotNone(cc, "Host C compiler (CC / gcc) required")
        self.assertIsNotNone(cxx, "Host C++ compiler (CXX / g++) required")

        # Build liblitenpu.a, liblitenpu.so, liblitenpu_ort.so, liblitenpu_et.a with ASAN+UBSAN via driver/Makefile
        make_cmd = [
            "make",
            "-C",
            str(_REPO_ROOT / "driver"),
            "all",
            "adapters",
            f"CC={cc}",
            f"CXX={cxx}",
            f"LITENPU_BUILD_DIR={drv_asan_rel}",
            "EXTRA_CFLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer -g -O1",
            "EXTRA_CXXFLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer -g -O1",
            "EXTRA_LDFLAGS=-fsanitize=address,undefined",
            f"-j{os.cpu_count() or 4}",
        ]
        mk_proc = subprocess.run(
            make_cmd,
            cwd=str(_REPO_ROOT),
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            mk_proc.returncode,
            0,
            f"driver/Makefile ASAN build failed:\nSTDOUT:\n{mk_proc.stdout}\nSTDERR:\n{mk_proc.stderr}",
        )

        drv_out = work / "drv_asan" / "driver"
        self.assertTrue((drv_out / "liblitenpu.a").is_file())
        self.assertTrue((drv_out / "liblitenpu.so").is_file())
        self.assertTrue((drv_out / "liblitenpu_ort.so").is_file())
        self.assertTrue((drv_out / "liblitenpu_et.a").is_file())

        cfg_cnn = HardwareConfig(features="CNN")
        mix_model, sub_model, x_fp = _build_mixed_cnn_prelu_onnx()

        # --- (A) ONNX Runtime EP partitioner + liblitenpu_ort.so ---
        part_model = partition_onnx_for_litenpu(
            mix_model,
            hw_config=cfg_cnn,
            fallback_policy="disabled",
        )
        custom_nodes = [
            n for n in part_model.graph.node
            if n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
        ]
        self.assertEqual(len(custom_nodes), 1, f"Expected 1 LiteNPUSubgraph node, got {len(custom_nodes)}")
        cpu_ops = [n.op_type for n in part_model.graph.node if n.domain != LITENPU_CUSTOM_OP_DOMAIN]
        self.assertIn("PRelu", cpu_ops, "Expected unsupported PRelu to remain on CPU EP")

        pkg_attr = next((a for a in custom_nodes[0].attribute if a.name == "litenpu_pkg_blob"), None)
        self.assertIsNotNone(pkg_attr, "Missing litenpu_pkg_blob attribute on LiteNPUSubgraph")
        ort_pkg_bytes = bytes(pkg_attr.s)
        self.assertGreater(len(ort_pkg_bytes), 64)

        sub_comp = compile_onnx_to_package(sub_model, hw_config=cfg_cnn)
        q_in = quantize_for_graph(sub_comp.graph_ir, x_fp)
        ort_ref_q = np.ascontiguousarray(GoldenTileEmulator(ort_pkg_bytes, hw_config=cfg_cnn).run(q_in)).view(np.uint8).reshape(-1)

        ort_pkg_p = work / "ort_sub.pkg.bin"
        ort_in_p = work / "ort_in.bin"
        ort_ref_p = work / "ort_ref.bin"
        ort_pkg_p.write_bytes(ort_pkg_bytes)
        ort_in_p.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).tobytes())
        ort_ref_p.write_bytes(ort_ref_q.tobytes())

        ort_c = work / "test_ort_plugin.c"
        ort_bin = work / "test_ort_plugin"
        ort_c.write_text(_ORT_ADAPTER_TEST_C, encoding="utf-8")

        self.assertIsNotNone(cc)
        inc_dir = Path(get_driver_include_dir())
        ort_inc = _REPO_ROOT / "adapters" / "onnxruntime"
        ort_compile = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{ort_inc}",
                str(ort_c),
                f"-L{drv_out}",
                f"-Wl,-rpath,{drv_out}",
                "-llitenpu_ort",
                "-llitenpu",
                "-pthread",
                "-lm",
                "-o",
                str(ort_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ort_compile.returncode, 0, f"ORT test compile failed:\n{ort_compile.stderr}")

        ort_run = subprocess.run(
            [str(ort_bin), str(ort_pkg_p), str(ort_in_p), str(ort_ref_p)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            ort_run.returncode,
            0,
            f"ORT CustomOp execution failed (rc={ort_run.returncode}):\n"
            f"STDOUT:\n{ort_run.stdout}\nSTDERR:\n{ort_run.stderr}",
        )
        self.assertIn("PASS ORT", ort_run.stdout)
        self.assertIn("0-ULP", ort_run.stdout)

        # --- (B) ExecuTorch AOT partitioner + LiteNPUBackend C++17 adapter ---
        etlt_blob = compile_subgraph_to_delegate_blob(
            sub_model,
            hw_config=cfg_cnn,
            fallback_policy="disabled",
        )
        et_magic, = struct.unpack("<I", etlt_blob[:4])
        self.assertEqual(et_magic, ETLT_MAGIC)
        et_ver, _et_flags, et_pkg_bytes = unpack_delegate_blob(etlt_blob)
        self.assertEqual(et_ver, 1)

        et_ref_q = np.ascontiguousarray(GoldenTileEmulator(et_pkg_bytes, hw_config=cfg_cnn).run(q_in)).view(np.uint8).reshape(-1)
        et_blob_p = work / "et_sub.etlt.bin"
        et_in_p = work / "et_in.bin"
        et_ref_p = work / "et_ref.bin"
        et_blob_p.write_bytes(etlt_blob)
        et_in_p.write_bytes(np.ascontiguousarray(q_in).view(np.uint8).tobytes())
        et_ref_p.write_bytes(et_ref_q.tobytes())

        et_cpp = work / "test_et_backend.cpp"
        et_bin = work / "test_et_backend"
        et_cpp.write_text(_ET_ADAPTER_TEST_CPP, encoding="utf-8")

        self.assertIsNotNone(cxx)
        et_inc = _REPO_ROOT / "adapters" / "executorch"
        et_compile = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{et_inc}",
                str(et_cpp),
                str(drv_out / "liblitenpu_et.a"),
                "-Wl,--whole-archive",
                str(drv_out / "liblitenpu.a"),
                "-Wl,--no-whole-archive",
                "-pthread",
                "-lm",
                "-o",
                str(et_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(et_compile.returncode, 0, f"ExecuTorch C++17 compile failed:\n{et_compile.stderr}")

        et_run = subprocess.run(
            [str(et_bin), str(et_blob_p), str(et_in_p), str(et_ref_p)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            et_run.returncode,
            0,
            f"ExecuTorch C++17 execution failed (rc={et_run.returncode}):\n"
            f"STDOUT:\n{et_run.stdout}\nSTDERR:\n{et_run.stderr}",
        )
        self.assertIn("PASS ExecuTorch", et_run.stdout)
        self.assertIn("0-ULP", et_run.stdout)

    def test_public_header_abi_and_so_symbol_hiding(self) -> None:
        """Stage 4: audit liblitenpu.so symbol hiding, public-only C11 ABI & struct layout 1:1 parity."""
        work = self._work_root / "t5_public_abi_and_so"
        work.mkdir(parents=True, exist_ok=True)
        so_out = work / "drv_so"
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc, "Host C compiler (CC / gcc) required")

        mk_proc = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                "clean",
                "all",
                f"CC={cc}",
                f"OUT_DIR={so_out}",
                f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT),
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            mk_proc.returncode,
            0,
            f"driver/Makefile liblitenpu.so build failed:\nSTDOUT:\n{mk_proc.stdout}\nSTDERR:\n{mk_proc.stderr}",
        )

        lib_so = so_out / "liblitenpu.so"
        self.assertTrue(lib_so.is_file(), f"Missing {lib_so}")

        # 1. Audit `nm -D --defined-only` against `driver/liblitenpu.map` & forbidden internal symbols.
        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        expected_syms = {
            m.group(1)
            for m in re.finditer(r"\b(litenpu_[A-Za-z0-9_]+)\s*;", map_text)
        }
        self.assertGreaterEqual(len(expected_syms), 30)

        nm_bin = shutil.which("nm")
        self.assertIsNotNone(nm_bin, "nm tool not found on PATH")
        nm_proc = subprocess.run(
            [nm_bin, "-D", "--defined-only", str(lib_so)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(nm_proc.returncode, 0, f"nm failed:\n{nm_proc.stderr}")

        forbidden_re = re.compile(
            r"(tile|desc|cmd_builder|emit_|pack_|sched|csr|reg_|dev_addr|phys_addr|"
            r"subview|import_external|onchip|soft_reset|core_caps|diag_core|preferred_core)",
            re.IGNORECASE,
        )
        exported_syms: set[str] = set()
        for raw_line in nm_proc.stdout.splitlines():
            parts = raw_line.strip().split()
            if not parts:
                continue
            sym_type = parts[-2] if len(parts) >= 2 else ""
            sym_name = parts[-1]
            if sym_type == "A" and sym_name == "LITENPU_1.0":
                continue
            self.assertTrue(
                sym_name.endswith("@@LITENPU_1.0"),
                f"Unexpected unversioned/foreign symbol exported in liblitenpu.so: {raw_line}",
            )
            base_sym = sym_name[: -len("@@LITENPU_1.0")]
            self.assertIsNone(
                forbidden_re.search(base_sym),
                f"Forbidden internal symbol leaked in liblitenpu.so: {base_sym}",
            )
            exported_syms.add(base_sym)

        self.assertEqual(
            exported_syms,
            expected_syms,
            f"Exported symbols mismatch liblitenpu.map.\n"
            f"Extra: {sorted(exported_syms - expected_syms)}\n"
            f"Missing: {sorted(expected_syms - exported_syms)}",
        )

        # 2. Standalone C11 test with ONLY `-I driver/include` (NO `internal/`) linked to `liblitenpu.so`.
        model = build_parametric_gemm_onnx(
            m_rows=8, k_cols=16, n_cols=16, hidden_dim=16,
            act_dtype=DType.INT8, act="relu", seed=123,
        )
        cfg_full = HardwareConfig(features="FULL")
        compiled = compile_onnx_to_package(model, hw_config=cfg_full)
        rng = np.random.default_rng(1234)
        batch_n = 4
        q_ins: list[np.ndarray] = []
        q_refs: list[np.ndarray] = []
        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg_full)
        for _ in range(batch_n):
            x_fp = rng.uniform(-1.0, 1.0, size=(1, 8, 16)).astype(np.float32)
            qi = np.ascontiguousarray(quantize_for_graph(compiled.graph_ir, x_fp)).astype(np.int8)
            qo = np.ascontiguousarray(emu.run(qi)).astype(np.int8).reshape(-1)
            q_ins.append(qi.reshape(-1))
            q_refs.append(qo)

        pkg_p = work / "pub_gemm.pkg.bin"
        in_p = work / "pub_batch_in.bin"
        ref_p = work / "pub_batch_ref.bin"
        pkg_p.write_bytes(compiled.pkg_bytes)
        in_p.write_bytes(np.concatenate(q_ins).tobytes())
        ref_p.write_bytes(np.concatenate(q_refs).tobytes())

        pub_c = work / "public_api_c11_test.c"
        pub_bin = work / "public_api_c11_test"
        pub_c.write_text(
            r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

static uint8_t *read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = 0u;
    if (!fp) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

int main(int argc, char **argv)
{
    size_t pkg_sz = 0u, in_sz = 0u, ref_sz = 0u;
    uint8_t *pkg = NULL, *in_all = NULL, *ref_all = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_device_info_t dinfo;
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info, out_info;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_bo_t *in_bos[4] = {NULL, NULL, NULL, NULL};
    litenpu_bo_t *out_bos[4] = {NULL, NULL, NULL, NULL};
    litenpu_tensor_view_t in_views[4];
    litenpu_tensor_view_t out_views[4];
    litenpu_batch_item_t items[4];
    litenpu_run_stats_t stats;
    uint32_t i;
    int rc = 1;

    if (argc != 4) return 2;
    pkg = read_bin(argv[1], &pkg_sz);
    in_all = read_bin(argv[2], &in_sz);
    ref_all = read_bin(argv[3], &ref_sz);
    if (!pkg || !in_all || !ref_all) goto done;

    if (litenpu_open("mock://", NULL, &dev) != LITENPU_OK || !dev) {
        fprintf(stderr, "FAIL: litenpu_open(mock://)\n");
        goto done;
    }
    memset(&dinfo, 0, sizeof(dinfo));
    if (litenpu_get_device_info(dev, &dinfo) != LITENPU_OK || dinfo.num_cores == 0u) {
        fprintf(stderr, "FAIL: litenpu_get_device_info\n");
        goto done;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    if (litenpu_model_load_buffer(dev, pkg, pkg_sz, &mcfg, &model) != LITENPU_OK || !model) {
        fprintf(stderr, "FAIL: litenpu_model_load_buffer\n");
        goto done;
    }
    memset(&minfo, 0, sizeof(minfo));
    if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
        minfo.num_layers == 0u || minfo.num_inputs != 1u || minfo.num_outputs != 1u) {
        fprintf(stderr, "FAIL: litenpu_model_get_info\n");
        goto done;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, 0u, &out_info) != LITENPU_OK) {
        fprintf(stderr, "FAIL: model get_input/output_info\n");
        goto done;
    }
    if (in_sz != 4u * (size_t)in_info.byte_size || ref_sz != 4u * (size_t)out_info.byte_size) {
        fprintf(stderr, "FAIL: batch size mismatch\n");
        goto done;
    }

    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK || !sess) {
        fprintf(stderr, "FAIL: litenpu_session_create\n");
        goto done;
    }

    for (i = 0u; i < 4u; ++i) {
        if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_info.byte_size, &in_bos[i]) != LITENPU_OK ||
            litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_info.byte_size, &out_bos[i]) != LITENPU_OK) {
            fprintf(stderr, "FAIL: litenpu_bo_alloc\n");
            goto done;
        }
        if (litenpu_bo_size(in_bos[i]) != in_info.byte_size ||
            litenpu_bo_size(out_bos[i]) != out_info.byte_size ||
            litenpu_bo_host_ptr(in_bos[i]) == NULL ||
            litenpu_bo_host_ptr(out_bos[i]) == NULL) {
            fprintf(stderr, "FAIL: litenpu_bo_size/host_ptr\n");
            goto done;
        }
        memcpy(litenpu_bo_host_ptr(in_bos[i]), in_all + (size_t)i * in_info.byte_size, in_info.byte_size);
        if (litenpu_bo_sync(dev, in_bos[i], LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
            fprintf(stderr, "FAIL: litenpu_bo_sync TO_DEV\n");
            goto done;
        }

        litenpu_tensor_view_init(&in_views[i]);
        in_views[i].data     = litenpu_bo_host_ptr(in_bos[i]);
        in_views[i].bo       = in_bos[i];
        in_views[i].dtype    = in_info.dtype;
        in_views[i].ndim     = 1u;
        in_views[i].shape[0] = (int64_t)in_info.byte_size;

        litenpu_tensor_view_init(&out_views[i]);
        out_views[i].data     = litenpu_bo_host_ptr(out_bos[i]);
        out_views[i].bo       = out_bos[i];
        out_views[i].dtype    = out_info.dtype;
        out_views[i].ndim     = 1u;
        out_views[i].shape[0] = (int64_t)out_info.byte_size;

        items[i].inputs  = &in_views[i];
        items[i].num_in  = 1u;
        items[i].outputs = &out_views[i];
        items[i].num_out = 1u;
    }

    memset(&stats, 0, sizeof(stats));
    if (litenpu_session_run_batch(sess, items, 4u, 0u, &stats) != LITENPU_OK) {
        fprintf(stderr, "FAIL: litenpu_session_run_batch (%s)\n", litenpu_session_last_error(sess));
        goto done;
    }

    for (i = 0u; i < 4u; ++i) {
        const uint8_t *got = (const uint8_t *)litenpu_bo_host_ptr(out_bos[i]);
        const uint8_t *ref = ref_all + (size_t)i * out_info.byte_size;
        if (memcmp(got, ref, out_info.byte_size) != 0) {
            fprintf(stderr, "FAIL: 0-ULP mismatch at batch item %u\n", i);
            goto done;
        }
    }

    printf("PASS PUBLIC_C11_ABI batch=4 layers=%u 0-ULP\n", minfo.num_layers);
    rc = 0;

done:
    for (i = 0u; i < 4u; ++i) {
        if (in_bos[i]) (void)litenpu_bo_free(dev, in_bos[i]);
        if (out_bos[i]) (void)litenpu_bo_free(dev, out_bos[i]);
    }
    if (sess) litenpu_session_destroy(sess);
    if (model) litenpu_model_destroy(model);
    if (dev) litenpu_close(dev);
    free(pkg);
    free(in_all);
    free(ref_all);
    return rc;
}
""",
            encoding="utf-8",
        )

        self.assertIsNotNone(cc)
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())

        pub_compile = subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                str(pub_c),
                f"-L{so_out}",
                f"-Wl,-rpath,{so_out}",
                "-llitenpu",
                "-o",
                str(pub_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            pub_compile.returncode,
            0,
            f"Public C11 compile failed:\n{pub_compile.stderr}",
        )

        pub_run = subprocess.run(
            [str(pub_bin), str(pkg_p), str(in_p), str(ref_p)],
            env=_tool_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            pub_run.returncode,
            0,
            f"Public C11 test failed (rc={pub_run.returncode}):\n"
            f"STDOUT:\n{pub_run.stdout}\nSTDERR:\n{pub_run.stderr}",
        )
        self.assertIn("PASS PUBLIC_C11_ABI batch=4", pub_run.stdout)
        self.assertIn("0-ULP", pub_run.stdout)

        # 3. Verify 1:1 `sizeof` and key field `offsetof` parity between `litenpu.h` and `internal/*.h`.
        abi_hdr = work / "abi_layout_check.h"
        abi_pub_c = work / "abi_pub.c"
        abi_int_c = work / "abi_int.c"
        abi_main_c = work / "abi_main.c"
        abi_bin = work / "abi_parity"

        abi_hdr.write_text(
            r"""
#ifndef ABI_LAYOUT_CHECK_H
#define ABI_LAYOUT_CHECK_H
#include <stddef.h>
typedef struct {
    size_t sz_dev_cfg, off_dcfg_irqs, off_dcfg_tmo, off_dcfg_wd, off_dcfg_bcfg, off_dcfg_pools, off_dcfg_hooks;
    size_t sz_pools, sz_hooks;
    size_t sz_dev_info, off_di_abi, off_di_cores, off_di_feat, off_di_local, off_di_abits, off_di_memtot, off_di_onchip, off_di_name;
    size_t sz_dev_stats, off_ds_wd, off_ds_sub, off_ds_cyc, off_ds_percore;
    size_t sz_model_cfg, off_mc_pol, off_mc_core, off_mc_tmo, off_mc_bake, off_mc_copy;
    size_t sz_io_info, off_io_dir, off_io_off, off_io_scale, off_io_shape, off_io_name;
    size_t sz_model_info, off_mi_layers, off_mi_feat, off_mi_arena, off_mi_onchip, off_mi_nin, off_mi_nout;
    size_t sz_sess_cfg, off_sc_ovr, off_sc_pol, off_sc_core, off_sc_tmo, off_sc_ts, off_sc_cache, off_sc_arena, off_sc_stg;
    size_t sz_tview, off_tv_data, off_tv_hw0, off_tv_bo, off_tv_booff, off_tv_dt, off_tv_ndim, off_tv_shape, off_tv_str, off_tv_scale, off_tv_zp;
    size_t sz_async, off_ah_id;
    size_t sz_batch_item, off_bi_ins, off_bi_nin, off_bi_outs, off_bi_nout;
    size_t sz_run_stats, off_rs_us, off_rs_hw, off_rs_stl, off_rs_log, off_rs_pad, off_rs_tot, off_rs_hwl, off_rs_cpu, off_rs_gops;
    int enum_bo_raw, enum_bo_weights, enum_bo_scratch, enum_bo_input, enum_bo_output;
    int enum_fb_auto, enum_fb_disabled, enum_fb_force;
    int enum_dt_int8, enum_dt_uint8, enum_dt_int16, enum_dt_int32, enum_dt_int4, enum_dt_uint4, enum_dt_fp16, enum_dt_bf16, enum_dt_fp32;
    int enum_iodir_input, enum_iodir_output, enum_iodir_state;
    unsigned int flag_sync_to_dev, flag_sync_from_dev;
} abi_layout_t;
void collect_pub_abi(abi_layout_t *out);
void collect_int_abi(abi_layout_t *out);
#endif
""",
            encoding="utf-8",
        )

        abi_pub_c.write_text(
            r"""
#include "abi_layout_check.h"
#include "litenpu.h"

void collect_pub_abi(abi_layout_t *o)
{
    o->sz_dev_cfg     = sizeof(litenpu_device_cfg_t);
    o->off_dcfg_irqs  = offsetof(litenpu_device_cfg_t, enable_irqs);
    o->off_dcfg_tmo   = offsetof(litenpu_device_cfg_t, default_timeout_ms);
    o->off_dcfg_wd    = offsetof(litenpu_device_cfg_t, watchdog_stall_ms);
    o->off_dcfg_bcfg  = offsetof(litenpu_device_cfg_t, backend_cfg);
    o->off_dcfg_pools = offsetof(litenpu_device_cfg_t, _reserved_pools);
    o->off_dcfg_hooks = offsetof(litenpu_device_cfg_t, _reserved_hooks);
    o->sz_pools       = sizeof(litenpu_device_pool_reserved_t);
    o->sz_hooks       = sizeof(litenpu_device_hooks_reserved_t);

    o->sz_dev_info    = sizeof(litenpu_device_info_t);
    o->off_di_abi     = offsetof(litenpu_device_info_t, abi_version);
    o->off_di_cores   = offsetof(litenpu_device_info_t, num_cores);
    o->off_di_feat    = offsetof(litenpu_device_info_t, feature_mask);
    o->off_di_local   = offsetof(litenpu_device_info_t, mem_is_device_local);
    o->off_di_abits   = offsetof(litenpu_device_info_t, address_bits);
    o->off_di_memtot  = offsetof(litenpu_device_info_t, mem_total_bytes);
    o->off_di_onchip  = offsetof(litenpu_device_info_t, onchip_total_bytes);
    o->off_di_name    = offsetof(litenpu_device_info_t, name);

    o->sz_dev_stats   = sizeof(litenpu_device_stats_t);
    o->off_ds_wd      = offsetof(litenpu_device_stats_t, watchdog_resets);
    o->off_ds_sub     = offsetof(litenpu_device_stats_t, submitted_jobs);
    o->off_ds_cyc     = offsetof(litenpu_device_stats_t, total_hw_cycles);
    o->off_ds_percore = offsetof(litenpu_device_stats_t, per_core_completed);

    o->sz_model_cfg   = sizeof(litenpu_model_cfg_t);
    o->off_mc_pol     = offsetof(litenpu_model_cfg_t, fallback_policy);
    o->off_mc_core    = offsetof(litenpu_model_cfg_t, _reserved_core);
    o->off_mc_tmo     = offsetof(litenpu_model_cfg_t, timeout_ms);
    o->off_mc_bake    = offsetof(litenpu_model_cfg_t, enable_hw_baking);
    o->off_mc_copy    = offsetof(litenpu_model_cfg_t, copy_pkg_blob);

    o->sz_io_info     = sizeof(litenpu_io_info_t);
    o->off_io_dir     = offsetof(litenpu_io_info_t, direction);
    o->off_io_off     = offsetof(litenpu_io_info_t, arena_offset);
    o->off_io_scale   = offsetof(litenpu_io_info_t, scale);
    o->off_io_shape   = offsetof(litenpu_io_info_t, shape);
    o->off_io_name    = offsetof(litenpu_io_info_t, name);

    o->sz_model_info  = sizeof(litenpu_model_info_t);
    o->off_mi_layers  = offsetof(litenpu_model_info_t, num_layers);
    o->off_mi_feat    = offsetof(litenpu_model_info_t, required_features);
    o->off_mi_arena   = offsetof(litenpu_model_info_t, total_arena_bytes);
    o->off_mi_onchip  = offsetof(litenpu_model_info_t, onchip_arena_bytes);
    o->off_mi_nin     = offsetof(litenpu_model_info_t, num_inputs);
    o->off_mi_nout    = offsetof(litenpu_model_info_t, num_outputs);

    o->sz_sess_cfg    = sizeof(litenpu_session_cfg_t);
    o->off_sc_ovr     = offsetof(litenpu_session_cfg_t, override_runner_cfg);
    o->off_sc_pol     = offsetof(litenpu_session_cfg_t, fallback_policy);
    o->off_sc_core    = offsetof(litenpu_session_cfg_t, _reserved_core);
    o->off_sc_tmo     = offsetof(litenpu_session_cfg_t, timeout_ms);
    o->off_sc_ts      = offsetof(litenpu_session_cfg_t, thread_safe);
    o->off_sc_cache   = offsetof(litenpu_session_cfg_t, enable_shape_cache);
    o->off_sc_arena   = offsetof(litenpu_session_cfg_t, _reserved_arena_buf);
    o->off_sc_stg     = offsetof(litenpu_session_cfg_t, _reserved_staging_bytes);

    o->sz_tview       = sizeof(litenpu_tensor_view_t);
    o->off_tv_data    = offsetof(litenpu_tensor_view_t, data);
    o->off_tv_hw0     = offsetof(litenpu_tensor_view_t, _reserved_hw0);
    o->off_tv_bo      = offsetof(litenpu_tensor_view_t, bo);
    o->off_tv_booff   = offsetof(litenpu_tensor_view_t, bo_offset);
    o->off_tv_dt      = offsetof(litenpu_tensor_view_t, dtype);
    o->off_tv_ndim    = offsetof(litenpu_tensor_view_t, ndim);
    o->off_tv_shape   = offsetof(litenpu_tensor_view_t, shape);
    o->off_tv_str     = offsetof(litenpu_tensor_view_t, byte_strides);
    o->off_tv_scale   = offsetof(litenpu_tensor_view_t, scale);
    o->off_tv_zp      = offsetof(litenpu_tensor_view_t, zero_point);

    o->sz_async       = sizeof(litenpu_async_handle_t);
    o->off_ah_id      = offsetof(litenpu_async_handle_t, handle_id);

    o->sz_batch_item  = sizeof(litenpu_batch_item_t);
    o->off_bi_ins     = offsetof(litenpu_batch_item_t, inputs);
    o->off_bi_nin     = offsetof(litenpu_batch_item_t, num_in);
    o->off_bi_outs    = offsetof(litenpu_batch_item_t, outputs);
    o->off_bi_nout    = offsetof(litenpu_batch_item_t, num_out);

    o->sz_run_stats   = sizeof(litenpu_run_stats_t);
    o->off_rs_us      = offsetof(litenpu_run_stats_t, elapsed_us);
    o->off_rs_hw      = offsetof(litenpu_run_stats_t, hw_cycles);
    o->off_rs_stl     = offsetof(litenpu_run_stats_t, stall_cycles);
    o->off_rs_log     = offsetof(litenpu_run_stats_t, logical_ops);
    o->off_rs_pad     = offsetof(litenpu_run_stats_t, padded_ops);
    o->off_rs_tot     = offsetof(litenpu_run_stats_t, total_layers);
    o->off_rs_hwl     = offsetof(litenpu_run_stats_t, hw_layers);
    o->off_rs_cpu     = offsetof(litenpu_run_stats_t, cpu_fallback_layers);
    o->off_rs_gops    = offsetof(litenpu_run_stats_t, gops_x100);

    o->enum_bo_raw     = (int)LITENPU_BO_RAW;
    o->enum_bo_weights = (int)LITENPU_BO_WEIGHTS;
    o->enum_bo_scratch = (int)LITENPU_BO_SCRATCH;
    o->enum_bo_input   = (int)LITENPU_BO_INPUT;
    o->enum_bo_output     = (int)LITENPU_BO_OUTPUT;
    o->enum_fb_auto       = (int)LITENPU_FALLBACK_AUTO_CPU;
    o->enum_fb_disabled   = (int)LITENPU_FALLBACK_DISABLED;
    o->enum_fb_force      = (int)LITENPU_FALLBACK_FORCE_CPU;
    o->enum_dt_int8       = (int)LITENPU_DTYPE_INT8;
    o->enum_dt_uint8      = (int)LITENPU_DTYPE_UINT8;
    o->enum_dt_int16      = (int)LITENPU_DTYPE_INT16;
    o->enum_dt_int32      = (int)LITENPU_DTYPE_INT32;
    o->enum_dt_int4       = (int)LITENPU_DTYPE_INT4;
    o->enum_dt_uint4      = (int)LITENPU_DTYPE_UINT4;
    o->enum_dt_fp16       = (int)LITENPU_DTYPE_FP16;
    o->enum_dt_bf16       = (int)LITENPU_DTYPE_BF16;
    o->enum_dt_fp32       = (int)LITENPU_DTYPE_FP32;
    o->enum_iodir_input   = (int)LITENPU_IO_DIR_INPUT;
    o->enum_iodir_output  = (int)LITENPU_IO_DIR_OUTPUT;
    o->enum_iodir_state   = (int)LITENPU_IO_DIR_STATE_INOUT;
    o->flag_sync_to_dev   = (unsigned int)LITENPU_SYNC_TO_DEV;
    o->flag_sync_from_dev = (unsigned int)LITENPU_SYNC_FROM_DEV;
}
""",
            encoding="utf-8",
        )

        abi_int_c.write_text(
            r"""
#include "abi_layout_check.h"
#include "litenpu_session.h"

void collect_int_abi(abi_layout_t *o)
{
    o->sz_dev_cfg     = sizeof(litenpu_device_cfg_t);
    o->off_dcfg_irqs  = offsetof(litenpu_device_cfg_t, enable_irqs);
    o->off_dcfg_tmo   = offsetof(litenpu_device_cfg_t, default_timeout_ms);
    o->off_dcfg_wd    = offsetof(litenpu_device_cfg_t, watchdog_stall_ms);
    o->off_dcfg_bcfg  = offsetof(litenpu_device_cfg_t, backend_cfg);
    o->off_dcfg_pools = offsetof(litenpu_device_cfg_t, pools);
    o->off_dcfg_hooks = offsetof(litenpu_device_cfg_t, platform_hooks);
    o->sz_pools       = sizeof(litenpu_pool_cfg_t);
    o->sz_hooks       = sizeof(litenpu_platform_hooks_t);

    o->sz_dev_info    = sizeof(litenpu_device_info_t);
    o->off_di_abi     = offsetof(litenpu_device_info_t, abi_version);
    o->off_di_cores   = offsetof(litenpu_device_info_t, num_cores);
    o->off_di_feat    = offsetof(litenpu_device_info_t, feature_mask);
    o->off_di_local   = offsetof(litenpu_device_info_t, mem_is_device_local);
    o->off_di_abits   = offsetof(litenpu_device_info_t, phys_addr_bits);
    o->off_di_memtot  = offsetof(litenpu_device_info_t, mem_total_bytes);
    o->off_di_onchip  = offsetof(litenpu_device_info_t, onchip_total_bytes);
    o->off_di_name    = offsetof(litenpu_device_info_t, name);

    o->sz_dev_stats   = sizeof(litenpu_device_stats_t);
    o->off_ds_wd      = offsetof(litenpu_device_stats_t, watchdog_resets);
    o->off_ds_sub     = offsetof(litenpu_device_stats_t, submitted_jobs);
    o->off_ds_cyc     = offsetof(litenpu_device_stats_t, total_hw_cycles);
    o->off_ds_percore = offsetof(litenpu_device_stats_t, per_core_completed);

    o->sz_model_cfg   = sizeof(litenpu_model_cfg_t);
    o->off_mc_pol     = offsetof(litenpu_model_cfg_t, fallback_policy);
    o->off_mc_core    = offsetof(litenpu_model_cfg_t, preferred_core);
    o->off_mc_tmo     = offsetof(litenpu_model_cfg_t, timeout_ms);
    o->off_mc_bake    = offsetof(litenpu_model_cfg_t, enable_hw_baking);
    o->off_mc_copy    = offsetof(litenpu_model_cfg_t, copy_pkg_blob);

    o->sz_io_info     = sizeof(litenpu_io_info_t);
    o->off_io_dir     = offsetof(litenpu_io_info_t, direction);
    o->off_io_off     = offsetof(litenpu_io_info_t, arena_offset);
    o->off_io_scale   = offsetof(litenpu_io_info_t, scale);
    o->off_io_shape   = offsetof(litenpu_io_info_t, shape);
    o->off_io_name    = offsetof(litenpu_io_info_t, name);

    o->sz_model_info  = sizeof(litenpu_model_info_t);
    o->off_mi_layers  = offsetof(litenpu_model_info_t, num_layers);
    o->off_mi_feat    = offsetof(litenpu_model_info_t, required_features);
    o->off_mi_arena   = offsetof(litenpu_model_info_t, total_arena_bytes);
    o->off_mi_onchip  = offsetof(litenpu_model_info_t, onchip_arena_bytes);
    o->off_mi_nin     = offsetof(litenpu_model_info_t, num_inputs);
    o->off_mi_nout    = offsetof(litenpu_model_info_t, num_outputs);

    o->sz_sess_cfg    = sizeof(litenpu_session_cfg_t);
    o->off_sc_ovr     = offsetof(litenpu_session_cfg_t, override_runner_cfg);
    o->off_sc_pol     = offsetof(litenpu_session_cfg_t, fallback_policy);
    o->off_sc_core    = offsetof(litenpu_session_cfg_t, preferred_core);
    o->off_sc_tmo     = offsetof(litenpu_session_cfg_t, timeout_ms);
    o->off_sc_ts      = offsetof(litenpu_session_cfg_t, thread_safe);
    o->off_sc_cache   = offsetof(litenpu_session_cfg_t, enable_shape_cache);
    o->off_sc_arena   = offsetof(litenpu_session_cfg_t, static_arena_buf);
    o->off_sc_stg     = offsetof(litenpu_session_cfg_t, static_staging_bytes);

    o->sz_tview       = sizeof(litenpu_tensor_view_t);
    o->off_tv_data    = offsetof(litenpu_tensor_view_t, data);
    o->off_tv_hw0     = offsetof(litenpu_tensor_view_t, phys_addr);
    o->off_tv_bo      = offsetof(litenpu_tensor_view_t, bo);
    o->off_tv_booff   = offsetof(litenpu_tensor_view_t, bo_offset);
    o->off_tv_dt      = offsetof(litenpu_tensor_view_t, dtype);
    o->off_tv_ndim    = offsetof(litenpu_tensor_view_t, ndim);
    o->off_tv_shape   = offsetof(litenpu_tensor_view_t, shape);
    o->off_tv_str     = offsetof(litenpu_tensor_view_t, byte_strides);
    o->off_tv_scale   = offsetof(litenpu_tensor_view_t, scale);
    o->off_tv_zp      = offsetof(litenpu_tensor_view_t, zero_point);

    o->sz_async       = sizeof(litenpu_async_handle_t);
    o->off_ah_id      = offsetof(litenpu_async_handle_t, handle_id);

    o->sz_batch_item  = sizeof(litenpu_batch_item_t);
    o->off_bi_ins     = offsetof(litenpu_batch_item_t, inputs);
    o->off_bi_nin     = offsetof(litenpu_batch_item_t, num_in);
    o->off_bi_outs    = offsetof(litenpu_batch_item_t, outputs);
    o->off_bi_nout    = offsetof(litenpu_batch_item_t, num_out);

    o->sz_run_stats   = sizeof(litenpu_run_stats_t);
    o->off_rs_us      = offsetof(litenpu_run_stats_t, elapsed_us);
    o->off_rs_hw      = offsetof(litenpu_run_stats_t, hw_cycles);
    o->off_rs_stl     = offsetof(litenpu_run_stats_t, stall_cycles);
    o->off_rs_log     = offsetof(litenpu_run_stats_t, logical_ops);
    o->off_rs_pad     = offsetof(litenpu_run_stats_t, padded_ops);
    o->off_rs_tot     = offsetof(litenpu_run_stats_t, total_layers);
    o->off_rs_hwl     = offsetof(litenpu_run_stats_t, hw_layers);
    o->off_rs_cpu     = offsetof(litenpu_run_stats_t, cpu_fallback_layers);
    o->off_rs_gops    = offsetof(litenpu_run_stats_t, gops_x100);

    o->enum_bo_raw     = (int)LITENPU_BO_RAW;
    o->enum_bo_weights = (int)LITENPU_BO_WEIGHTS;
    o->enum_bo_scratch = (int)LITENPU_BO_ARENA;
    o->enum_bo_input   = (int)LITENPU_BO_INPUT;
    o->enum_bo_output     = (int)LITENPU_BO_OUTPUT;
    o->enum_fb_auto       = (int)LITENPU_FALLBACK_AUTO_CPU;
    o->enum_fb_disabled   = (int)LITENPU_FALLBACK_DISABLED;
    o->enum_fb_force      = (int)LITENPU_FALLBACK_FORCE_CPU;
    o->enum_dt_int8       = (int)LITENPU_DTYPE_INT8;
    o->enum_dt_uint8      = (int)LITENPU_DTYPE_UINT8;
    o->enum_dt_int16      = (int)LITENPU_DTYPE_INT16;
    o->enum_dt_int32      = (int)LITENPU_DTYPE_INT32;
    o->enum_dt_int4       = (int)LITENPU_DTYPE_INT4;
    o->enum_dt_uint4      = (int)LITENPU_DTYPE_UINT4;
    o->enum_dt_fp16       = (int)LITENPU_DTYPE_FP16;
    o->enum_dt_bf16       = (int)LITENPU_DTYPE_BF16;
    o->enum_dt_fp32       = (int)LITENPU_DTYPE_FP32;
    o->enum_iodir_input   = (int)LITENPU_IO_DIR_INPUT;
    o->enum_iodir_output  = (int)LITENPU_IO_DIR_OUTPUT;
    o->enum_iodir_state   = (int)LITENPU_IO_DIR_STATE_INOUT;
    o->flag_sync_to_dev   = (unsigned int)LITENPU_SYNC_TO_DEV;
    o->flag_sync_from_dev = (unsigned int)LITENPU_SYNC_FROM_DEV;
}
""",
            encoding="utf-8",
        )

        abi_main_c.write_text(
            r"""
#include <stdio.h>
#include <string.h>
#include "abi_layout_check.h"

int main(void)
{
    abi_layout_t pub_l, int_l;
    memset(&pub_l, 0xAA, sizeof(pub_l));
    memset(&int_l, 0x55, sizeof(int_l));
    collect_pub_abi(&pub_l);
    collect_int_abi(&int_l);
    if (memcmp(&pub_l, &int_l, sizeof(abi_layout_t)) != 0) {
        fprintf(stderr, "FAIL: ABI layout mismatch between public litenpu.h and internal/*.h\n");
        return 1;
    }
    printf("PASS ABI_PARITY bytes=%zu\n", sizeof(abi_layout_t));
    return 0;
}
""",
            encoding="utf-8",
        )

        abi_compile = subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{work}",
                f"-I{inc_dir}",
                "-c",
                str(abi_pub_c),
                "-o",
                str(work / "abi_pub.o"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(abi_compile.returncode, 0, f"abi_pub.c compile failed:\n{abi_compile.stderr}")

        abi_int_compile = subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{work}",
                f"-I{int_dir}",
                "-c",
                str(abi_int_c),
                "-o",
                str(work / "abi_int.o"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(abi_int_compile.returncode, 0, f"abi_int.c compile failed:\n{abi_int_compile.stderr}")

        abi_link = subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{work}",
                str(abi_main_c),
                str(work / "abi_pub.o"),
                str(work / "abi_int.o"),
                "-o",
                str(abi_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(abi_link.returncode, 0, f"abi_main link failed:\n{abi_link.stderr}")

        abi_run = subprocess.run([str(abi_bin)], capture_output=True, text=True, timeout=15, check=False)
        self.assertEqual(abi_run.returncode, 0, f"ABI parity check failed:\n{abi_run.stderr}")
        self.assertIn("PASS ABI_PARITY", abi_run.stdout)

    def test_rv32_ilp32_compile_time_abi_parity(self) -> None:
        """Compile-time RV32 `ilp32` ABI layout parity between `litenpu.h` and `internal/*.h`."""
        env = _tool_env()
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        if rv_gcc is None:
            self.skipTest("riscv64-unknown-elf-gcc not found on PATH")

        work = self._work_root / "t6_rv32_ilp32_abi"
        work.mkdir(parents=True, exist_ok=True)
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())

        entries = [
            ("sizeof_ptr",        "sizeof(void *)",                            "sizeof(void *)"),
            ("sizeof_size_t",     "sizeof(size_t)",                            "sizeof(size_t)"),
            ("sz_dev_cfg",        "sizeof(litenpu_device_cfg_t)",              "sizeof(litenpu_device_cfg_t)"),
            ("off_dcfg_irqs",     "offsetof(litenpu_device_cfg_t, enable_irqs)",          "offsetof(litenpu_device_cfg_t, enable_irqs)"),
            ("off_dcfg_tmo",      "offsetof(litenpu_device_cfg_t, default_timeout_ms)",   "offsetof(litenpu_device_cfg_t, default_timeout_ms)"),
            ("off_dcfg_wd",       "offsetof(litenpu_device_cfg_t, watchdog_stall_ms)",    "offsetof(litenpu_device_cfg_t, watchdog_stall_ms)"),
            ("off_dcfg_bcfg",     "offsetof(litenpu_device_cfg_t, backend_cfg)",          "offsetof(litenpu_device_cfg_t, backend_cfg)"),
            ("off_dcfg_pools",    "offsetof(litenpu_device_cfg_t, _reserved_pools)",      "offsetof(litenpu_device_cfg_t, pools)"),
            ("off_dcfg_hooks",    "offsetof(litenpu_device_cfg_t, _reserved_hooks)",      "offsetof(litenpu_device_cfg_t, platform_hooks)"),
            ("sz_pools",          "sizeof(litenpu_device_pool_reserved_t)",    "sizeof(litenpu_pool_cfg_t)"),
            ("sz_hooks",          "sizeof(litenpu_device_hooks_reserved_t)",   "sizeof(litenpu_platform_hooks_t)"),
            ("sz_dev_info",       "sizeof(litenpu_device_info_t)",             "sizeof(litenpu_device_info_t)"),
            ("off_di_abi",        "offsetof(litenpu_device_info_t, abi_version)",         "offsetof(litenpu_device_info_t, abi_version)"),
            ("off_di_cores",      "offsetof(litenpu_device_info_t, num_cores)",           "offsetof(litenpu_device_info_t, num_cores)"),
            ("off_di_feat",       "offsetof(litenpu_device_info_t, feature_mask)",        "offsetof(litenpu_device_info_t, feature_mask)"),
            ("off_di_local",      "offsetof(litenpu_device_info_t, mem_is_device_local)", "offsetof(litenpu_device_info_t, mem_is_device_local)"),
            ("off_di_abits",      "offsetof(litenpu_device_info_t, address_bits)",        "offsetof(litenpu_device_info_t, phys_addr_bits)"),
            ("off_di_memtot",     "offsetof(litenpu_device_info_t, mem_total_bytes)",     "offsetof(litenpu_device_info_t, mem_total_bytes)"),
            ("off_di_onchip",     "offsetof(litenpu_device_info_t, onchip_total_bytes)",  "offsetof(litenpu_device_info_t, onchip_total_bytes)"),
            ("off_di_name",       "offsetof(litenpu_device_info_t, name)",                "offsetof(litenpu_device_info_t, name)"),
            ("sz_dev_stats",      "sizeof(litenpu_device_stats_t)",            "sizeof(litenpu_device_stats_t)"),
            ("off_ds_wd",         "offsetof(litenpu_device_stats_t, watchdog_resets)",    "offsetof(litenpu_device_stats_t, watchdog_resets)"),
            ("off_ds_sub",        "offsetof(litenpu_device_stats_t, submitted_jobs)",     "offsetof(litenpu_device_stats_t, submitted_jobs)"),
            ("off_ds_cyc",        "offsetof(litenpu_device_stats_t, total_hw_cycles)",    "offsetof(litenpu_device_stats_t, total_hw_cycles)"),
            ("off_ds_percore",    "offsetof(litenpu_device_stats_t, per_core_completed)", "offsetof(litenpu_device_stats_t, per_core_completed)"),
            ("sz_model_cfg",      "sizeof(litenpu_model_cfg_t)",             "sizeof(litenpu_model_cfg_t)"),
            ("off_mc_pol",        "offsetof(litenpu_model_cfg_t, fallback_policy)",       "offsetof(litenpu_model_cfg_t, fallback_policy)"),
            ("off_mc_core",       "offsetof(litenpu_model_cfg_t, _reserved_core)",        "offsetof(litenpu_model_cfg_t, preferred_core)"),
            ("off_mc_tmo",        "offsetof(litenpu_model_cfg_t, timeout_ms)",            "offsetof(litenpu_model_cfg_t, timeout_ms)"),
            ("off_mc_bake",       "offsetof(litenpu_model_cfg_t, enable_hw_baking)",      "offsetof(litenpu_model_cfg_t, enable_hw_baking)"),
            ("off_mc_copy",       "offsetof(litenpu_model_cfg_t, copy_pkg_blob)",         "offsetof(litenpu_model_cfg_t, copy_pkg_blob)"),
            ("sz_io_info",        "sizeof(litenpu_io_info_t)",               "sizeof(litenpu_io_info_t)"),
            ("off_io_dir",        "offsetof(litenpu_io_info_t, direction)",               "offsetof(litenpu_io_info_t, direction)"),
            ("off_io_off",        "offsetof(litenpu_io_info_t, arena_offset)",            "offsetof(litenpu_io_info_t, arena_offset)"),
            ("off_io_scale",      "offsetof(litenpu_io_info_t, scale)",                   "offsetof(litenpu_io_info_t, scale)"),
            ("off_io_shape",      "offsetof(litenpu_io_info_t, shape)",                   "offsetof(litenpu_io_info_t, shape)"),
            ("off_io_name",       "offsetof(litenpu_io_info_t, name)",                    "offsetof(litenpu_io_info_t, name)"),
            ("sz_model_info",     "sizeof(litenpu_model_info_t)",            "sizeof(litenpu_model_info_t)"),
            ("off_mi_layers",     "offsetof(litenpu_model_info_t, num_layers)",           "offsetof(litenpu_model_info_t, num_layers)"),
            ("off_mi_feat",       "offsetof(litenpu_model_info_t, required_features)",    "offsetof(litenpu_model_info_t, required_features)"),
            ("off_mi_arena",      "offsetof(litenpu_model_info_t, total_arena_bytes)",    "offsetof(litenpu_model_info_t, total_arena_bytes)"),
            ("off_mi_onchip",     "offsetof(litenpu_model_info_t, onchip_arena_bytes)",   "offsetof(litenpu_model_info_t, onchip_arena_bytes)"),
            ("off_mi_nin",        "offsetof(litenpu_model_info_t, num_inputs)",           "offsetof(litenpu_model_info_t, num_inputs)"),
            ("off_mi_nout",       "offsetof(litenpu_model_info_t, num_outputs)",          "offsetof(litenpu_model_info_t, num_outputs)"),
            ("sz_sess_cfg",       "sizeof(litenpu_session_cfg_t)",           "sizeof(litenpu_session_cfg_t)"),
            ("off_sc_ovr",        "offsetof(litenpu_session_cfg_t, override_runner_cfg)", "offsetof(litenpu_session_cfg_t, override_runner_cfg)"),
            ("off_sc_pol",        "offsetof(litenpu_session_cfg_t, fallback_policy)",     "offsetof(litenpu_session_cfg_t, fallback_policy)"),
            ("off_sc_core",       "offsetof(litenpu_session_cfg_t, _reserved_core)",      "offsetof(litenpu_session_cfg_t, preferred_core)"),
            ("off_sc_tmo",        "offsetof(litenpu_session_cfg_t, timeout_ms)",          "offsetof(litenpu_session_cfg_t, timeout_ms)"),
            ("off_sc_ts",         "offsetof(litenpu_session_cfg_t, thread_safe)",         "offsetof(litenpu_session_cfg_t, thread_safe)"),
            ("off_sc_cache",      "offsetof(litenpu_session_cfg_t, enable_shape_cache)",  "offsetof(litenpu_session_cfg_t, enable_shape_cache)"),
            ("off_sc_arena",      "offsetof(litenpu_session_cfg_t, _reserved_arena_buf)", "offsetof(litenpu_session_cfg_t, static_arena_buf)"),
            ("off_sc_stg",        "offsetof(litenpu_session_cfg_t, _reserved_staging_bytes)", "offsetof(litenpu_session_cfg_t, static_staging_bytes)"),
            ("sz_tview",          "sizeof(litenpu_tensor_view_t)",           "sizeof(litenpu_tensor_view_t)"),
            ("off_tv_data",       "offsetof(litenpu_tensor_view_t, data)",                "offsetof(litenpu_tensor_view_t, data)"),
            ("off_tv_hw0",        "offsetof(litenpu_tensor_view_t, _reserved_hw0)",       "offsetof(litenpu_tensor_view_t, phys_addr)"),
            ("off_tv_bo",         "offsetof(litenpu_tensor_view_t, bo)",                  "offsetof(litenpu_tensor_view_t, bo)"),
            ("off_tv_booff",      "offsetof(litenpu_tensor_view_t, bo_offset)",           "offsetof(litenpu_tensor_view_t, bo_offset)"),
            ("off_tv_dt",         "offsetof(litenpu_tensor_view_t, dtype)",               "offsetof(litenpu_tensor_view_t, dtype)"),
            ("off_tv_ndim",       "offsetof(litenpu_tensor_view_t, ndim)",                "offsetof(litenpu_tensor_view_t, ndim)"),
            ("off_tv_shape",      "offsetof(litenpu_tensor_view_t, shape)",               "offsetof(litenpu_tensor_view_t, shape)"),
            ("off_tv_str",        "offsetof(litenpu_tensor_view_t, byte_strides)",        "offsetof(litenpu_tensor_view_t, byte_strides)"),
            ("off_tv_scale",      "offsetof(litenpu_tensor_view_t, scale)",               "offsetof(litenpu_tensor_view_t, scale)"),
            ("off_tv_zp",         "offsetof(litenpu_tensor_view_t, zero_point)",          "offsetof(litenpu_tensor_view_t, zero_point)"),
            ("sz_async",          "sizeof(litenpu_async_handle_t)",          "sizeof(litenpu_async_handle_t)"),
            ("off_ah_id",         "offsetof(litenpu_async_handle_t, handle_id)",          "offsetof(litenpu_async_handle_t, handle_id)"),
            ("sz_batch_item",     "sizeof(litenpu_batch_item_t)",            "sizeof(litenpu_batch_item_t)"),
            ("off_bi_ins",        "offsetof(litenpu_batch_item_t, inputs)",               "offsetof(litenpu_batch_item_t, inputs)"),
            ("off_bi_nin",        "offsetof(litenpu_batch_item_t, num_in)",               "offsetof(litenpu_batch_item_t, num_in)"),
            ("off_bi_outs",       "offsetof(litenpu_batch_item_t, outputs)",              "offsetof(litenpu_batch_item_t, outputs)"),
            ("off_bi_nout",       "offsetof(litenpu_batch_item_t, num_out)",              "offsetof(litenpu_batch_item_t, num_out)"),
            ("sz_run_stats",      "sizeof(litenpu_run_stats_t)",             "sizeof(litenpu_run_stats_t)"),
            ("off_rs_us",         "offsetof(litenpu_run_stats_t, elapsed_us)",            "offsetof(litenpu_run_stats_t, elapsed_us)"),
            ("off_rs_hw",         "offsetof(litenpu_run_stats_t, hw_cycles)",             "offsetof(litenpu_run_stats_t, hw_cycles)"),
            ("off_rs_stl",        "offsetof(litenpu_run_stats_t, stall_cycles)",          "offsetof(litenpu_run_stats_t, stall_cycles)"),
            ("off_rs_log",        "offsetof(litenpu_run_stats_t, logical_ops)",           "offsetof(litenpu_run_stats_t, logical_ops)"),
            ("off_rs_pad",        "offsetof(litenpu_run_stats_t, padded_ops)",            "offsetof(litenpu_run_stats_t, padded_ops)"),
            ("off_rs_tot",        "offsetof(litenpu_run_stats_t, total_layers)",          "offsetof(litenpu_run_stats_t, total_layers)"),
            ("off_rs_hwl",        "offsetof(litenpu_run_stats_t, hw_layers)",             "offsetof(litenpu_run_stats_t, hw_layers)"),
            ("off_rs_cpu",        "offsetof(litenpu_run_stats_t, cpu_fallback_layers)",   "offsetof(litenpu_run_stats_t, cpu_fallback_layers)"),
            ("off_rs_gops",       "offsetof(litenpu_run_stats_t, gops_x100)",             "offsetof(litenpu_run_stats_t, gops_x100)"),
            ("enum_bo_raw",       "LITENPU_BO_RAW",                          "LITENPU_BO_RAW"),
            ("enum_bo_weights",   "LITENPU_BO_WEIGHTS",                      "LITENPU_BO_WEIGHTS"),
            ("enum_bo_scratch",   "LITENPU_BO_SCRATCH",                      "LITENPU_BO_ARENA"),
            ("enum_bo_input",     "LITENPU_BO_INPUT",                        "LITENPU_BO_INPUT"),
            ("enum_bo_output",    "LITENPU_BO_OUTPUT",                       "LITENPU_BO_OUTPUT"),
            ("enum_fb_auto",      "LITENPU_FALLBACK_AUTO_CPU",               "LITENPU_FALLBACK_AUTO_CPU"),
            ("enum_fb_disabled",  "LITENPU_FALLBACK_DISABLED",               "LITENPU_FALLBACK_DISABLED"),
            ("enum_fb_force",     "LITENPU_FALLBACK_FORCE_CPU",              "LITENPU_FALLBACK_FORCE_CPU"),
            ("enum_dt_int8",      "LITENPU_DTYPE_INT8",                      "LITENPU_DTYPE_INT8"),
            ("enum_dt_uint8",     "LITENPU_DTYPE_UINT8",                     "LITENPU_DTYPE_UINT8"),
            ("enum_dt_int16",     "LITENPU_DTYPE_INT16",                     "LITENPU_DTYPE_INT16"),
            ("enum_dt_int32",     "LITENPU_DTYPE_INT32",                     "LITENPU_DTYPE_INT32"),
            ("enum_dt_int4",      "LITENPU_DTYPE_INT4",                      "LITENPU_DTYPE_INT4"),
            ("enum_dt_uint4",     "LITENPU_DTYPE_UINT4",                     "LITENPU_DTYPE_UINT4"),
            ("enum_dt_fp16",      "LITENPU_DTYPE_FP16",                      "LITENPU_DTYPE_FP16"),
            ("enum_dt_bf16",      "LITENPU_DTYPE_BF16",                      "LITENPU_DTYPE_BF16"),
            ("enum_dt_fp32",      "LITENPU_DTYPE_FP32",                      "LITENPU_DTYPE_FP32"),
            ("enum_iodir_in",     "LITENPU_IO_DIR_INPUT",                    "LITENPU_IO_DIR_INPUT"),
            ("enum_iodir_out",    "LITENPU_IO_DIR_OUTPUT",                   "LITENPU_IO_DIR_OUTPUT"),
            ("enum_iodir_state",  "LITENPU_IO_DIR_STATE_INOUT",              "LITENPU_IO_DIR_STATE_INOUT"),
            ("flag_sync_to",      "LITENPU_SYNC_TO_DEV",                     "LITENPU_SYNC_TO_DEV"),
            ("flag_sync_from",    "LITENPU_SYNC_FROM_DEV",                   "LITENPU_SYNC_FROM_DEV"),
        ]

        pub_c = work / "rv32_pub.c"
        int_c = work / "rv32_int.c"
        pub_o = work / "rv32_pub.o"
        int_o = work / "rv32_int.o"

        pub_items = ",\n    ".join(f"(uint32_t)({expr})" for _, expr, _ in entries)
        int_items = ",\n    ".join(f"(uint32_t)({expr})" for _, _, expr in entries)
        pub_c.write_text(
            f'#include <stddef.h>\n#include <stdint.h>\n#include "litenpu.h"\n'
            f'const uint32_t g_rv32_abi_vals[{len(entries)}] __attribute__((section(".rodata.litenpu_abi"), used)) = {{\n'
            f'    {pub_items}\n}};\n',
            encoding="utf-8",
        )
        int_c.write_text(
            f'#include <stddef.h>\n#include <stdint.h>\n#include "litenpu_session.h"\n'
            f'const uint32_t g_rv32_abi_vals[{len(entries)}] __attribute__((section(".rodata.litenpu_abi"), used)) = {{\n'
            f'    {int_items}\n}};\n',
            encoding="utf-8",
        )

        rv32_flags = [
            rv_gcc,
            "-std=c11",
            "-ffreestanding",
            "-march=rv32im",
            "-mabi=ilp32",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
        ]
        subprocess.run(
            [*rv32_flags, f"-I{inc_dir}", "-c", str(pub_c), "-o", str(pub_o)],
            env=env, check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [*rv32_flags, "-DLITENPU_FREESTANDING", f"-I{int_dir}", "-c", str(int_c), "-o", str(int_o)],
            env=env, check=True, capture_output=True, text=True,
        )

        pub_raw = _read_elf32_section(pub_o, ".rodata.litenpu_abi")
        int_raw = _read_elf32_section(int_o, ".rodata.litenpu_abi")
        self.assertEqual(len(pub_raw), len(entries) * 4)
        self.assertEqual(len(int_raw), len(entries) * 4)

        pub_vals = list(struct.unpack(f"<{len(entries)}I", pub_raw))
        int_vals = list(struct.unpack(f"<{len(entries)}I", int_raw))
        self.assertEqual(pub_vals[0], 4, "RV32 ilp32 pointer size must be 4")
        self.assertEqual(pub_vals[1], 4, "RV32 ilp32 size_t size must be 4")
        for (tag, _pe, _ie), pv, iv in zip(entries, pub_vals, int_vals):
            self.assertEqual(pv, iv, f"RV32 ilp32 ABI mismatch for {tag}: public={pv} != internal={iv}")

        # Compile-time _Static_assert verification on RV32 ilp32 checking internal headers against public values.
        assert_c = work / "rv32_static_asserts.c"
        assert_o = work / "rv32_static_asserts.o"
        assert_lines = "\n".join(
            f'_Static_assert((uint32_t)({ie}) == {pv}u, "rv32_abi_{tag}");'
            for (tag, _pe, ie), pv in zip(entries, pub_vals)
        )
        assert_c.write_text(
            f'#include <stddef.h>\n#include <stdint.h>\n#include "litenpu_session.h"\n{assert_lines}\n',
            encoding="utf-8",
        )
        subprocess.run(
            [*rv32_flags, "-DLITENPU_FREESTANDING", f"-I{int_dir}", "-c", str(assert_c), "-o", str(assert_o)],
            env=env, check=True, capture_output=True, text=True,
        )
        self.assertTrue(assert_o.is_file())


if __name__ == "__main__":
    unittest.main()
