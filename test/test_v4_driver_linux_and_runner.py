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
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    plan_schema as ps,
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


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    """Resolve C source paths listed under `var_name` in canonical `driver/sources.mk`."""
    if not manifest_path.is_file():
        raise AssertionError(f"canonical source manifest missing: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_*]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    paths: list[Path] = []
    seen: set[Path] = set()
    for rel in rels:
        candidates = sorted(manifest_path.parent.glob(rel)) if "*" in rel else [manifest_path.parent / rel]
        for path in candidates:
            if path not in seen:
                seen.add(path)
                paths.append(path)
    if not paths:
        raise AssertionError(f"{var_name} resolved no C sources in canonical driver/sources.mk")
    return paths


def _compile_host_c_binary(
    work_dir: Path,
    bin_name: str,
    harness_c: Path,
    sanitizer_flags: list[str],
    extra_c_flags: list[str] | None = None,
) -> Path:
    """Compile a standalone host C binary against canonical driver sources + mock/linux backends."""
    cc = _find_compiler("CC", "gcc")
    if cc is None:
        raise RuntimeError("Host C compiler (CC / gcc) not found on PATH")

    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = com_dir.parent / "kernel" / "include"
    manifest_path = com_dir.parent / "sources.mk"

    obj_dir = work_dir / f"objs_{bin_name}"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / bin_name

    common_srcs = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_COMMON_SRCS")
    backend_srcs = (
        _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    all_srcs = [harness_c] + common_srcs + backend_srcs
    for src in all_srcs:
        if not src.is_file():
            raise RuntimeError(f"required C source missing: {src}")

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent == bak_dir
        cmd = [
            cc,
            "-std=gnu99" if is_backend else "-std=c99",
            "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L",
            "-D_FILE_OFFSET_BITS=64",
            "-DLITENPU_ENABLE_MOCK_BACKEND=1",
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
            f"-I{kernel_inc}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        return obj, subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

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


def _build_large_streaming_gemm_chain_model() -> onnx.ModelProto:
    """Build a 4-layer INT8 GEMM chain whose v6 plan emits 2,880 descriptor templates at max_k_chunk=16."""
    rng = np.random.default_rng(20261217)
    m_rows = 96
    layers = [
        (320, 128, 0.045, -2),
        (128, 128, 0.045, -2),
        (128, 256, 0.045, -2),
        (256, 128, 0.05, 0),
    ]
    b = OnnxQDQGraphBuilder("p6_large_stream_chain", act_dtype=DType.INT8)
    inp = b.qdq("X", "in", 0.04, -3)
    for idx, (k_dim, n_out, out_scale, out_zp) in enumerate(layers):
        tag = f"g{idx}"
        w_fp = (rng.standard_normal((k_dim, n_out)) * 0.15).astype(np.float32)
        sc_w = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp_w = np.zeros((n_out,), dtype=np.int8)
        w_q = np.clip(np.rint(w_fp / sc_w[None, :]), -127, 127).astype(np.int8)
        b.nodes.append(helper.make_node(
            "DequantizeLinear",
            [
                b.const(f"{tag}_wq", w_q),
                b.const(f"{tag}_ws", sc_w),
                b.const(f"{tag}_wz", zp_w),
            ],
            [f"{tag}_wdq"],
            axis=1,
        ))
        bias = b.const(
            f"{tag}_bias",
            (rng.standard_normal((n_out,)) * 0.05).astype(np.float32),
        )
        b.nodes.append(helper.make_node("Gemm", [inp, f"{tag}_wdq", bias], [f"{tag}_mm"]))
        inp = b.qdq(f"{tag}_mm", tag, out_scale, out_zp)
    graph = helper.make_graph(
        b.nodes,
        "p6_large_stream_chain",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, layers[0][0]])],
        [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [m_rows, layers[-1][1]])],
        initializer=b.inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(model)
    return model


# 1. >2,500-Descriptor Large-Graph Streaming Test C Harness ----------------------------------------

_LARGE_GRAPH_STREAMING_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_runner.h"

static uint8_t *read_file_bytes(const char *path, size_t *len_out)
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
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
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

static int run_large_chain_for_ring_order(
    uint8_t ring_order,
    const uint8_t *pkg, size_t pkg_len,
    const uint8_t *in_buf, size_t in_len,
    const uint8_t *gold_buf, size_t gold_len,
    uint32_t expected_descs)
{
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_in_t in_desc;
    litenpu_runner_out_t out_desc;
    litenpu_io_info_t in_info, out_info;
    litenpu_run_stats_t stats;
    uint8_t *out_buf = NULL;
    uint32_t mismatches = 0u;
    uint32_t max_diff = 0u;
    size_t i;
    int rc = 1;

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.cmdq_ring_order = ring_order;
    if (litenpu_open_uri("mock://?cores=1&features=0xf&onchip_kb=0", &dcfg, &dev) != LITENPU_OK ||
        dev == NULL) {
        fprintf(stderr, "FAIL: open_uri ring_order=%u\n", (unsigned)ring_order);
        return 10;
    }
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    litenpu_runner_cfg_init_default(&rcfg);
    rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        fprintf(stderr, "FAIL: runner_create ring_order=%u rc=%d\n", (unsigned)ring_order, rc);
        goto cleanup;
    }
    if (litenpu_runner_num_inputs(runner) != 1u || litenpu_runner_num_outputs(runner) != 1u ||
        litenpu_runner_get_input_info(runner, 0u, &in_info) != LITENPU_OK ||
        litenpu_runner_get_output_info(runner, 0u, &out_info) != LITENPU_OK ||
        in_info.byte_size != (uint32_t)in_len ||
        out_info.byte_size != (uint32_t)gold_len ||
        !litenpu_runner_is_pure_hw_single_seg(runner)) {
        fprintf(stderr, "FAIL: runner metadata ring_order=%u in=%u/%zu out=%u/%zu pure=%u\n",
                (unsigned)ring_order, in_info.byte_size, in_len,
                out_info.byte_size, gold_len,
                litenpu_runner_is_pure_hw_single_seg(runner) ? 1u : 0u);
        goto cleanup;
    }
    out_buf = (uint8_t *)calloc(gold_len > 0u ? gold_len : 1u, 1u);
    if (out_buf == NULL) {
        fprintf(stderr, "FAIL: calloc ring_order=%u\n", (unsigned)ring_order);
        goto cleanup;
    }
    memset(&stats, 0, sizeof(stats));
    in_desc.data = in_buf;
    in_desc.byte_size = (uint32_t)in_len;
    in_desc.bo_opt = NULL;
    out_desc.data = out_buf;
    out_desc.byte_size = (uint32_t)gold_len;
    out_desc.bo_opt = NULL;
    rc = litenpu_runner_run_multi(runner, &in_desc, 1u, &out_desc, 1u, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: runner_run ring_order=%u descs=%u rc=%d\n",
                (unsigned)ring_order, (unsigned)expected_descs, rc);
        goto cleanup;
    }
    if (stats.hw_cycles == 0ULL || stats.total_layers == 0u ||
        stats.hw_layers != stats.total_layers || stats.cpu_fallback_layers != 0u) {
        fprintf(stderr, "FAIL: stats ring_order=%u layers=%u hw=%u cpu=%u cycles=%llu\n",
                (unsigned)ring_order, stats.total_layers, stats.hw_layers,
                stats.cpu_fallback_layers, (unsigned long long)stats.hw_cycles);
        goto cleanup;
    }
    for (i = 0u; i < gold_len; ++i) {
        int32_t d = (int32_t)out_buf[i] - (int32_t)gold_buf[i];
        uint32_t ad = (uint32_t)(d < 0 ? -d : d);
        if (ad != 0u) {
            mismatches += 1u;
            if (ad > max_diff) {
                max_diff = ad;
            }
        }
    }
    if (mismatches != 0u || max_diff != 0u) {
        fprintf(stderr, "FAIL: 0-ULP mismatch ring_order=%u mismatches=%u max_diff=%u\n",
                (unsigned)ring_order, mismatches, max_diff);
        goto cleanup;
    }
    printf("PASS ring_order=%u descs=%u elems=%zu max_abs_diff=0\n",
           (unsigned)ring_order, (unsigned)expected_descs, gold_len);
    rc = 0;

cleanup:
    free(out_buf);
    if (runner != NULL) {
        litenpu_runner_destroy(runner);
    }
    if (dev != NULL) {
        litenpu_close(dev);
    }
    return rc;
}

int main(int argc, char **argv)
{
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u;
    uint8_t *pkg = NULL, *in_buf = NULL, *gold_buf = NULL;
    uint32_t descs;
    int rc;

    if (argc != 5) {
        fprintf(stderr, "Usage: %s <pkg> <in> <gold> <expected_descs>\n", argv[0]);
        return 2;
    }
    pkg = read_file_bytes(argv[1], &pkg_len);
    in_buf = read_file_bytes(argv[2], &in_len);
    gold_buf = read_file_bytes(argv[3], &gold_len);
    descs = (uint32_t)strtoul(argv[4], NULL, 10);
    if (pkg == NULL || in_buf == NULL || gold_buf == NULL || descs <= 2500u) {
        fprintf(stderr, "FAIL: fixture read/descs=%u\n", (unsigned)descs);
        free(pkg);
        free(in_buf);
        free(gold_buf);
        return 3;
    }
    rc = run_large_chain_for_ring_order(
        10u, pkg, pkg_len, in_buf, in_len, gold_buf, gold_len, descs);
    if (rc == 0) {
        rc = run_large_chain_for_ring_order(
            5u, pkg, pkg_len, in_buf, in_len, gold_buf, gold_len, descs);
    }
    free(pkg);
    free(in_buf);
    free(gold_buf);
    return rc;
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
#include "litenpu_session.h"

#define HARNESS_MAX_IO          8u
#define HARNESS_OUT_SENTINEL    0xA5u
#define HARNESS_STATS_SENTINEL  0xAAu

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
        char *toks[16];
        int ntok = 0;
        char *p = line;
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0u || line[0] == '#') {
            continue;
        }
        while (*p != '\0' && ntok < 16) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            toks[ntok++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') ++p;
            if (*p != '\0') *p++ = '\0';
        }

        if (strcmp(toks[0], "RUN") == 0) {
            if (ntok != 10) {
                fprintf(stderr, "FAIL case %d: malformed RUN\n", case_idx);
                failures += 1;
                case_idx += 1;
                continue;
            }
            const char *uri = toks[1];
            litenpu_fallback_policy_t pol = parse_pol(toks[2]);
            const char *pkg_path = toks[3];
            uint32_t num_in = (uint32_t)strtoul(toks[4], NULL, 10);
            uint32_t num_out = (uint32_t)strtoul(toks[5], NULL, 10);
            const char *in_path = toks[6];
            const char *ref_path = toks[7];
            const char *mode = toks[8];
            const char *tag = toks[9];
            size_t pkg_len = 0u, in_len = 0u, ref_len = 0u;
            uint8_t *pkg = read_entire_file(pkg_path, &pkg_len);
            uint8_t *in_data = read_entire_file(in_path, &in_len);
            uint8_t *ref_data = read_entire_file(ref_path, &ref_len);
            litenpu_device_t *dev = NULL;
            litenpu_model_t *model = NULL;
            litenpu_model_cfg_t mcfg;
            litenpu_model_info_t minfo;
            litenpu_runner_cfg_t rcfg;
            litenpu_runner_t *runner = NULL;
            litenpu_run_stats_t stats;
            litenpu_runner_in_t ins[HARNESS_MAX_IO];
            litenpu_runner_out_t outs[HARNESS_MAX_IO];
            litenpu_io_info_t out_infos[HARNESS_MAX_IO];
            uint8_t *out_bufs[HARNESS_MAX_IO];
            size_t in_off = 0u, out_off = 0u;
            uint32_t nl = 0u, hwl = 0u, cpul = 0u, arenab = 0u;
            uint32_t i;
            int rc;
            int ok = 1;
            int exact_match = 0;

            memset(ins, 0, sizeof(ins));
            memset(outs, 0, sizeof(outs));
            memset(out_bufs, 0, sizeof(out_bufs));
            memset(out_infos, 0, sizeof(out_infos));
            if (pkg == NULL || in_data == NULL || ref_data == NULL) {
                fprintf(stderr, "FAIL case %d: read fixtures for %s\n", case_idx, tag);
                failures += 1;
                free(pkg); free(in_data); free(ref_data);
                case_idx += 1;
                continue;
            }
            if (litenpu_open_uri(uri, NULL, &dev) != LITENPU_OK || dev == NULL) {
                fprintf(stderr, "FAIL case %d: open_uri(%s)\n", case_idx, uri);
                failures += 1;
                free(pkg); free(in_data); free(ref_data);
                case_idx += 1;
                continue;
            }
            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = pol;
            rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
            if (rc != LITENPU_OK || runner == NULL) {
                fprintf(stderr, "FAIL case %d: runner_create(%s, %s) rc=%d\n",
                        case_idx, pkg_path, uri, rc);
                failures += 1;
                ok = 0;
            }
            if (ok && (litenpu_runner_num_inputs(runner) != num_in ||
                       litenpu_runner_num_outputs(runner) != num_out)) {
                fprintf(stderr, "FAIL case %d: IO count mismatch for %s\n", case_idx, pkg_path);
                failures += 1;
                ok = 0;
            }
            if (ok && (litenpu_runner_num_arena_slots(runner) != 1u)) {
                fprintf(stderr, "FAIL case %d: runner arena slots=%u expected=1\n",
                        case_idx, litenpu_runner_num_arena_slots(runner));
                failures += 1;
                ok = 0;
            }
            if (ok) {
                for (i = 0u; i < num_in; ++i) {
                    litenpu_io_info_t info;
                    if (litenpu_runner_get_input_info(runner, i, &info) != LITENPU_OK ||
                        info.byte_size == 0u || info.name[0] == '\0') {
                        fprintf(stderr, "FAIL case %d: bad input info %u\n", case_idx, i);
                        failures += 1;
                        ok = 0;
                        break;
                    }
                    if (in_off + info.byte_size > in_len) {
                        fprintf(stderr, "FAIL case %d: input fixture short for %s[%u]\n",
                                case_idx, tag, i);
                        failures += 1;
                        ok = 0;
                        break;
                    }
                    ins[i].data = in_data + in_off;
                    ins[i].byte_size = info.byte_size;
                    in_off += info.byte_size;
                }
                if (ok && in_off != in_len) {
                    fprintf(stderr, "FAIL case %d: input fixture size mismatch for %s\n",
                            case_idx, tag);
                    failures += 1;
                    ok = 0;
                }
            }
            if (ok) {
                for (i = 0u; i < num_out; ++i) {
                    litenpu_io_info_t info;
                    if (litenpu_runner_get_output_info(runner, i, &info) != LITENPU_OK ||
                        info.byte_size == 0u || info.name[0] == '\0') {
                        fprintf(stderr, "FAIL case %d: bad output info %u\n", case_idx, i);
                        failures += 1;
                        ok = 0;
                        break;
                    }
                    if (out_off + info.byte_size > ref_len) {
                        fprintf(stderr, "FAIL case %d: ref fixture short for %s[%u]\n",
                                case_idx, tag, i);
                        failures += 1;
                        ok = 0;
                        break;
                    }
                    out_infos[i] = info;
                    out_bufs[i] = (uint8_t *)malloc(info.byte_size);
                    if (out_bufs[i] == NULL) {
                        fprintf(stderr, "FAIL case %d: output alloc for %s\n", case_idx, tag);
                        failures += 1;
                        ok = 0;
                        break;
                    }
                    memset(out_bufs[i], (int)HARNESS_OUT_SENTINEL, info.byte_size);
                    outs[i].data = out_bufs[i];
                    outs[i].byte_size = info.byte_size;
                    out_off += info.byte_size;
                }
                if (ok && out_off != ref_len) {
                    fprintf(stderr, "FAIL case %d: ref fixture size mismatch for %s\n",
                            case_idx, tag);
                    failures += 1;
                    ok = 0;
                }
            }
            if (ok && (litenpu_runner_get_pkg_summary(runner, &nl, &hwl, &cpul, &arenab) != LITENPU_OK ||
                       nl == 0u || hwl + cpul > nl || arenab == 0u)) {
                fprintf(stderr, "FAIL case %d: runner summary layers=%u hw=%u cpu=%u arena=%u\n",
                        case_idx, nl, hwl, cpul, arenab);
                failures += 1;
                ok = 0;
            }
            litenpu_model_cfg_init_default(&mcfg);
            mcfg.fallback_policy = pol;
            if (ok && (litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) != LITENPU_OK ||
                       model == NULL)) {
                fprintf(stderr, "FAIL case %d: model_load_buffer\n", case_idx);
                failures += 1;
                ok = 0;
            }
            if (ok) {
                memset(&minfo, 0, sizeof(minfo));
                if (litenpu_model_get_info(model, &minfo) != LITENPU_OK ||
                    minfo.num_layers != nl || minfo.num_inputs != num_in ||
                    minfo.num_outputs != num_out) {
                    fprintf(stderr, "FAIL case %d: model_get_info mismatch\n", case_idx);
                    failures += 1;
                    ok = 0;
                }
            }
            if (ok) {
                memset(&stats, (int)HARNESS_STATS_SENTINEL, sizeof(stats));
                if (num_in == 1u && num_out == 1u) {
                    rc = litenpu_runner_run(runner, ins[0].data, (size_t)ins[0].byte_size,
                                            outs[0].data, (size_t)outs[0].byte_size, &stats);
                } else {
                    rc = litenpu_runner_run_multi(runner, ins, num_in, outs, num_out, &stats);
                }
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "FAIL case %d (%s): runner run rc=%d expected OK (%s)\n",
                            case_idx, tag, rc, mode);
                    failures += 1;
                    ok = 0;
                } else if (stats.total_layers != nl || stats.hw_layers != hwl ||
                           stats.cpu_fallback_layers != cpul ||
                           stats.logical_ops == 0ULL || stats.padded_ops == 0ULL) {
                    fprintf(stderr,
                            "FAIL case %d (%s): stats total=%u hw=%u cpu=%u logical=%llu padded=%llu\n",
                            case_idx, tag, stats.total_layers, stats.hw_layers,
                            stats.cpu_fallback_layers,
                            (unsigned long long)stats.logical_ops,
                            (unsigned long long)stats.padded_ops);
                    failures += 1;
                    ok = 0;
                } else {
                    exact_match = 1;
                    out_off = 0u;
                    for (i = 0u; i < num_out && exact_match; ++i) {
                        if (memcmp(out_bufs[i], ref_data + out_off,
                                   out_infos[i].byte_size) != 0) {
                            exact_match = 0;
                        }
                        out_off += out_infos[i].byte_size;
                    }
                    if (!exact_match) {
                        fprintf(stderr, "FAIL case %d (%s): 0-ULP output mismatch\n",
                                case_idx, tag);
                        failures += 1;
                        ok = 0;
                    }
                }
            }
            if (ok) {
                if (strcmp(mode, "exact") != 0 || !exact_match) {
                    fprintf(stderr, "FAIL case %d (%s): unexpected run mode/mismatch\n",
                            case_idx, tag);
                    failures += 1;
                    ok = 0;
                } else {
                    printf("CASE %d PASS RUN tag=%s uri=%s layers=%u hw=%u cpu=%u exact=1\n",
                           case_idx, tag, uri, nl, hwl, cpul);
                }
            }

            for (i = 0u; i < num_out; ++i) free(out_bufs[i]);
            if (runner != NULL) litenpu_runner_destroy(runner);
            if (model != NULL) litenpu_model_destroy(model);
            if (dev != NULL) litenpu_close(dev);
            free(pkg); free(in_data); free(ref_data);
        } else if (strcmp(toks[0], "EXPECT_RC") == 0) {
            if (ntok != 5) {
                fprintf(stderr, "FAIL case %d: malformed EXPECT_RC\n", case_idx);
                failures += 1;
                case_idx += 1;
                continue;
            }
            const char *uri = toks[1];
            litenpu_fallback_policy_t pol = parse_pol(toks[2]);
            const char *pkg_path = toks[3];
            int expected_rc = atoi(toks[4]);
            size_t pkg_len = 0u;
            uint8_t *pkg = read_entire_file(pkg_path, &pkg_len);
            litenpu_device_t *dev = NULL;
            litenpu_model_cfg_t mcfg;
            litenpu_model_t *model = NULL;
            litenpu_runner_cfg_t rcfg;
            litenpu_runner_t *runner = NULL;
            int mrc = 0, rrc = 0;

            if (pkg == NULL) {
                failures += 1;
                case_idx += 1;
                continue;
            }
            if (litenpu_open_uri(uri, NULL, &dev) != LITENPU_OK || dev == NULL) {
                free(pkg);
                failures += 1;
                case_idx += 1;
                continue;
            }
            litenpu_model_cfg_init_default(&mcfg);
            mcfg.fallback_policy = pol;
            mrc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = pol;
            rrc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
            if (mrc != expected_rc || rrc != expected_rc || model != NULL || runner != NULL) {
                fprintf(stderr, "FAIL case %d: EXPECT_RC(%s) expected %d got model=%d runner=%d\n",
                        case_idx, uri, expected_rc, mrc, rrc);
                failures += 1;
            } else {
                printf("CASE %d PASS EXPECT_RC rc=%d\n", case_idx, expected_rc);
            }
            if (runner != NULL) litenpu_runner_destroy(runner);
            if (model != NULL) litenpu_model_destroy(model);
            litenpu_close(dev);
            free(pkg);
        } else {
            fprintf(stderr, "FAIL: unknown op %s\n", toks[0]);
            failures += 1;
        }
        case_idx += 1;
    }

    fclose(mf);
    if (failures != 0) {
        fprintf(stderr, "FAIL: cases=%d failures=%d\n", case_idx, failures);
        return 1;
    }
    printf("PASS broad cases=%d\n", case_idx);
    return 0;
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

#define MT_ITERATIONS           6
#define MT_THREAD_COUNT         8
#define MT_DEVICE_COUNT         6
#define MT_BO_COUNT             220
#define MT_EXPECTED_MIN_LAYERS  1u
#define MT_FP32_ROW_PAD_BYTES   7u
#define MT_ALIGN_64_BYTES       64u
#define MT_ALIGN_SLACK_BYTES    128u
#define MT_STATS_SENTINEL       0xAAu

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
        /* Unaligned FP32 input stride (+uniform padding per row) + FP32/INT8 output */
        uint32_t unaligned_row_bytes = w->k_cols * (uint32_t)sizeof(float) + MT_FP32_ROW_PAD_BYTES;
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

        for (it = 0; it < MT_ITERATIONS; ++it) {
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

            {
                size_t elem_count = (size_t)w->m_rows * (size_t)w->n_cols;
                memset(out_fp32, 0, elem_count * sizeof(float));
                memset(out_i8, 0, elem_count);
                memset(&stats, (int)MT_STATS_SENTINEL, sizeof(stats));
                {
                    int rc = litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats);
                    if (rc != LITENPU_OK) {
                        fprintf(stderr, "FAIL tid=%u it=%d: session_run(fp32) rc=%d: %s\n",
                                w->tid, it, rc, litenpu_session_last_error(sess));
                        free(strided_in); free(out_fp32); free(out_i8);
                        litenpu_session_destroy(sess);
                        w->rc = 3;
                        return NULL;
                    }
                }
                if (stats.total_layers < MT_EXPECTED_MIN_LAYERS ||
                    stats.logical_ops == 0ULL ||
                    stats.hw_layers + stats.cpu_fallback_layers > stats.total_layers) {
                    fprintf(stderr, "FAIL tid=%u it=%d: fp32 stats total=%u hw=%u cpu=%u\n",
                            w->tid, it, stats.total_layers, stats.hw_layers,
                            stats.cpu_fallback_layers);
                    free(strided_in); free(out_fp32); free(out_i8);
                    litenpu_session_destroy(sess);
                    w->rc = 4;
                    return NULL;
                }
                if (litenpu_session_last_error(sess)[0] != '\0') {
                    fprintf(stderr, "FAIL tid=%u it=%d: fp32 last_error not cleared: %s\n",
                            w->tid, it, litenpu_session_last_error(sess));
                    free(strided_in); free(out_fp32); free(out_i8);
                    litenpu_session_destroy(sess);
                    w->rc = 5;
                    return NULL;
                }
                if ((it & 1) == 0) {
                    if (memcmp(out_fp32, w->ref_fp32, elem_count * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL tid=%u it=%d: fp32 output mismatch\n", w->tid, it);
                        free(strided_in); free(out_fp32); free(out_i8);
                        litenpu_session_destroy(sess);
                        w->rc = 6;
                        return NULL;
                    }
                } else if (memcmp(out_i8, w->ref_i8, elem_count) != 0) {
                    fprintf(stderr, "FAIL tid=%u it=%d: int8 output mismatch\n", w->tid, it);
                    free(strided_in); free(out_fp32); free(out_i8);
                    litenpu_session_destroy(sess);
                    w->rc = 7;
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

        if (litenpu_bo_alloc(w->dev, LITENPU_BO_INPUT,
                             (uint64_t)in_bytes + MT_ALIGN_SLACK_BYTES, &in_bo) != LITENPU_OK ||
            litenpu_bo_alloc(w->dev, LITENPU_BO_OUTPUT,
                             (uint64_t)out_bytes + MT_ALIGN_SLACK_BYTES, &out_bo) != LITENPU_OK) {
            fprintf(stderr, "FAIL tid=%u: bo_alloc zero-copy\n", w->tid);
            litenpu_session_destroy(sess);
            w->rc = 10;
            return NULL;
        }

        /* Also directly exercise litenpu_bo_import_external on a 64B-aligned sub-offset */
        if (litenpu_bo_import_external(
                w->dev,
                LITENPU_BO_INPUT,
                litenpu_bo_dev_addr(in_bo) + MT_ALIGN_64_BYTES,
                (uint8_t *)litenpu_bo_host_ptr(in_bo) + MT_ALIGN_64_BYTES,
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

        for (it = 0; it < MT_ITERATIONS; ++it) {
            litenpu_tensor_view_t inv, outv;
            litenpu_run_stats_t stats;
            int rc;
            memset(litenpu_bo_host_ptr(out_bo), 0, out_bytes + MT_ALIGN_SLACK_BYTES);

            litenpu_tensor_view_init(&inv);
            inv.data = litenpu_bo_host_ptr(ext_probe);
            inv.phys_addr = litenpu_bo_dev_addr(ext_probe);
            inv.dtype = LITENPU_DTYPE_INT8;
            inv.ndim = 3u;
            inv.shape[0] = 1;
            inv.shape[1] = (int64_t)w->m_rows;
            inv.shape[2] = (int64_t)w->k_cols;

            litenpu_tensor_view_init(&outv);
            outv.data = (uint8_t *)litenpu_bo_host_ptr(out_bo) + MT_ALIGN_64_BYTES;
            outv.phys_addr = litenpu_bo_dev_addr(out_bo) + MT_ALIGN_64_BYTES;
            outv.dtype = LITENPU_DTYPE_INT8;
            outv.ndim = 3u;
            outv.shape[0] = 1;
            outv.shape[1] = (int64_t)w->m_rows;
            outv.shape[2] = (int64_t)w->n_cols;

            memset(&stats, (int)MT_STATS_SENTINEL, sizeof(stats));
            rc = litenpu_session_run(sess, &inv, 1u, &outv, 1u, &stats);
            if (rc != LITENPU_OK) {
                fprintf(stderr, "FAIL tid=%u it=%d: session_run(zero-copy) rc=%d: %s\n",
                        w->tid, it, rc, litenpu_session_last_error(sess));
                litenpu_bo_free(w->dev, ext_probe);
                litenpu_bo_free(w->dev, in_bo);
                litenpu_bo_free(w->dev, out_bo);
                litenpu_session_destroy(sess);
                w->rc = 12;
                return NULL;
            }
            if (stats.total_layers < MT_EXPECTED_MIN_LAYERS ||
                stats.logical_ops == 0ULL ||
                stats.hw_layers + stats.cpu_fallback_layers > stats.total_layers ||
                litenpu_session_last_error(sess)[0] != '\0') {
                fprintf(stderr, "FAIL tid=%u it=%d: zero-copy stats/error\n", w->tid, it);
                litenpu_bo_free(w->dev, ext_probe);
                litenpu_bo_free(w->dev, in_bo);
                litenpu_bo_free(w->dev, out_bo);
                litenpu_session_destroy(sess);
                w->rc = 13;
                return NULL;
            }
            if (memcmp(outv.data, w->ref_i8, out_bytes) != 0) {
                fprintf(stderr, "FAIL tid=%u it=%d: zero-copy output mismatch\n", w->tid, it);
                litenpu_bo_free(w->dev, ext_probe);
                litenpu_bo_free(w->dev, in_bo);
                litenpu_bo_free(w->dev, out_bo);
                litenpu_session_destroy(sess);
                w->rc = 14;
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
    pthread_t tids[MT_THREAD_COUNT];
    worker_arg_t args[MT_THREAD_COUNT];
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

    for (i = 0; i < MT_THREAD_COUNT; ++i) {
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
    for (i = 0; i < MT_THREAD_COUNT; ++i) {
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

    litenpu_device_t *devs[MT_DEVICE_COUNT] = {NULL};
    litenpu_bo_t *bos[MT_BO_COUNT];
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
    for (i = 0u; i < (uint32_t)MT_DEVICE_COUNT; ++i) {
        if (litenpu_open_uri("mock://?cores=2&features=0xf", NULL, &devs[i]) != LITENPU_OK ||
            devs[i] == NULL || litenpu_get_num_cores(devs[i]) != 2u) {
            fprintf(stderr, "FAIL: open 6 concurrent devices at idx=%u\n", i);
            return 4;
        }
    }

    /* 2. Allocate 220 concurrent BOs on devs[0] (exceeds old 128-BO static limit) */
    memset(bos, 0, sizeof(bos));
    for (i = 0u; i < (uint32_t)MT_BO_COUNT; ++i) {
        if (litenpu_bo_alloc(devs[0], LITENPU_BO_ARENA, 256u, &bos[i]) != LITENPU_OK || bos[i] == NULL) {
            fprintf(stderr, "FAIL: bo_alloc #220 failed at i=%u\n", i);
            return 5;
        }
        ((uint32_t *)litenpu_bo_host_ptr(bos[i]))[0] = 0xA5000000u | i;
    }
    for (i = 0u; i < (uint32_t)MT_BO_COUNT; ++i) {
        if (((uint32_t *)litenpu_bo_host_ptr(bos[i]))[0] != (0xA5000000u | i)) {
            fprintf(stderr, "FAIL: BO data mismatch at i=%u\n", i);
            return 6;
        }
        if (litenpu_bo_free(devs[0], bos[i]) != LITENPU_OK) {
            fprintf(stderr, "FAIL: bo_free at i=%u\n", i);
            return 7;
        }
    }
    for (i = 0u; i < (uint32_t)MT_DEVICE_COUNT; ++i) {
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
    printf("PASS devices=%d bos=%d threads=%dx2 exec_0ulp\n", MT_DEVICE_COUNT, MT_BO_COUNT, MT_THREAD_COUNT);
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

/* Flatten folds into the adjacent Conv/Gemm plan; only Conv and Gemm remain (both HW). */
#define ORT_TEST_EXPECTED_LAYERS      2u
#define ORT_TEST_EXPECTED_HW_LAYERS   2u
#define ORT_TEST_EXPECTED_CPU_LAYERS  0u
#define ORT_TEST_STATS_SENTINEL       0xAAu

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

    memset(&stats, (int)ORT_TEST_STATS_SENTINEL, sizeof(stats));
    rc = litenpu_ort_custom_op_compute(kern, &inv, 1u, &outv, 1u, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: ORT compute rc=%d (%s)\n",
                rc, litenpu_ort_custom_op_last_error(kern));
        litenpu_ort_custom_op_destroy(kern);
        return 7;
    }
    if (litenpu_ort_custom_op_last_error(kern)[0] != '\0') {
        fprintf(stderr, "FAIL: ORT last_error not cleared: %s\n",
                litenpu_ort_custom_op_last_error(kern));
        litenpu_ort_custom_op_destroy(kern);
        return 8;
    }
    if (stats.total_layers != ORT_TEST_EXPECTED_LAYERS ||
        stats.hw_layers != ORT_TEST_EXPECTED_HW_LAYERS ||
        stats.cpu_fallback_layers != ORT_TEST_EXPECTED_CPU_LAYERS ||
        stats.logical_ops == 0ULL || stats.padded_ops == 0ULL) {
        fprintf(stderr, "FAIL: ORT compute stats total=%u hw=%u cpu=%u\n",
                stats.total_layers, stats.hw_layers, stats.cpu_fallback_layers);
        litenpu_ort_custom_op_destroy(kern);
        return 9;
    }
    for (size_t zi = 0u; zi < ref_len; ++zi) {
        if (out_q[zi] != ref_q[zi]) {
            fprintf(stderr, "FAIL: ORT 0-ULP mismatch at %zu got=%u ref=%u\n",
                    zi, (unsigned)out_q[zi], (unsigned)ref_q[zi]);
            litenpu_ort_custom_op_destroy(kern);
            return 10;
        }
    }

    litenpu_ort_custom_op_destroy(kern);
    free(pkg); free(in_q); free(ref_q); free(out_q);
    printf("PASS ORT exec bytes=%zu layers=%u hw=%u cpu=%u\n",
           ref_len, stats.total_layers, stats.hw_layers, stats.cpu_fallback_layers);
    return 0;
}
"""

_ORT_ABI_REAL_TU_C = r"""
#include <stddef.h>
#if defined(__has_include)
#  if __has_include(<onnxruntime_c_api.h>)
#    include <onnxruntime_c_api.h>
#  elif __has_include(<onnxruntime/onnxruntime_c_api.h>)
#    include <onnxruntime/onnxruntime_c_api.h>
#  endif
#endif

size_t litenpu_test_real_ort_offset(int idx)
{
    switch (idx) {
    case 0:  return offsetof(OrtApi, CreateStatus);
    case 1:  return offsetof(OrtApi, GetErrorCode);
    case 2:  return offsetof(OrtApi, GetErrorMessage);
    case 3:  return offsetof(OrtApi, ReleaseStatus);
    case 4:  return offsetof(OrtApi, CreateCustomOpDomain);
    case 5:  return offsetof(OrtApi, ReleaseCustomOpDomain);
    case 6:  return offsetof(OrtApi, CustomOpDomain_Add);
    case 7:  return offsetof(OrtApi, AddCustomOpDomain);
    case 8:  return offsetof(OrtApi, GetAllocatorWithDefaultOptions);
    case 9:  return offsetof(OrtApi, ReleaseValue);
    case 10: return offsetof(OrtApi, KernelInfoGetAttribute_string);
    case 11: return offsetof(OrtApi, KernelInfoGetAttribute_tensor);
    case 12: return offsetof(OrtApi, KernelContext_GetInputCount);
    case 13: return offsetof(OrtApi, KernelContext_GetOutputCount);
    case 14: return offsetof(OrtApi, KernelContext_GetInput);
    case 15: return offsetof(OrtApi, KernelContext_GetOutput);
    case 16: return offsetof(OrtApi, GetTensorTypeAndShape);
    case 17: return offsetof(OrtApi, ReleaseTensorTypeAndShapeInfo);
    case 18: return offsetof(OrtApi, GetTensorElementType);
    case 19: return offsetof(OrtApi, GetDimensionsCount);
    case 20: return offsetof(OrtApi, GetDimensions);
    case 21: return offsetof(OrtApi, GetTensorShapeElementCount);
    case 22: return offsetof(OrtApi, GetTensorMutableData);
    case 23: return sizeof(OrtCustomOp);
    case 24: return offsetof(OrtCustomOp, CreateKernelV2);
    case 25: return offsetof(OrtCustomOp, KernelComputeV2);
    case 26: return offsetof(OrtCustomOp, ReleaseAliasMap);
    case 27: return sizeof(OrtAllocator);
    case 28: return sizeof(OrtApiBase);
    default: return (size_t)-1;
    }
}
"""

_ORT_ABI_FB_MAIN_C = r"""
#define LITENPU_ORT_FORCE_FALLBACK_ABI 1
#include <stddef.h>
#include <stdio.h>
#include "litenpu_ort_custom_op.h"

size_t litenpu_test_real_ort_offset(int idx);

int main(void)
{
    const size_t fb[] = {
        offsetof(OrtApi, CreateStatus),
        offsetof(OrtApi, GetErrorCode),
        offsetof(OrtApi, GetErrorMessage),
        offsetof(OrtApi, ReleaseStatus),
        offsetof(OrtApi, CreateCustomOpDomain),
        offsetof(OrtApi, ReleaseCustomOpDomain),
        offsetof(OrtApi, CustomOpDomain_Add),
        offsetof(OrtApi, AddCustomOpDomain),
        offsetof(OrtApi, GetAllocatorWithDefaultOptions),
        offsetof(OrtApi, ReleaseValue),
        offsetof(OrtApi, KernelInfoGetAttribute_string),
        offsetof(OrtApi, KernelInfoGetAttribute_tensor),
        offsetof(OrtApi, KernelContext_GetInputCount),
        offsetof(OrtApi, KernelContext_GetOutputCount),
        offsetof(OrtApi, KernelContext_GetInput),
        offsetof(OrtApi, KernelContext_GetOutput),
        offsetof(OrtApi, GetTensorTypeAndShape),
        offsetof(OrtApi, ReleaseTensorTypeAndShapeInfo),
        offsetof(OrtApi, GetTensorElementType),
        offsetof(OrtApi, GetDimensionsCount),
        offsetof(OrtApi, GetDimensions),
        offsetof(OrtApi, GetTensorShapeElementCount),
        offsetof(OrtApi, GetTensorMutableData),
        sizeof(OrtCustomOp),
        offsetof(OrtCustomOp, CreateKernelV2),
        offsetof(OrtCustomOp, KernelComputeV2),
        offsetof(OrtCustomOp, ReleaseAliasMap),
        sizeof(OrtAllocator),
        sizeof(OrtApiBase),
    };
    size_t i;
    for (i = 0u; i < sizeof(fb) / sizeof(fb[0]); ++i) {
        size_t real_off = litenpu_test_real_ort_offset((int)i);
        if (fb[i] != real_off) {
            fprintf(stderr, "FAIL ABI offset idx=%zu fallback=%zu real=%zu\n", i, fb[i], real_off);
            return 1;
        }
    }
    printf("PASS ORT_FALLBACK_ABI_PARITY count=%zu\n", sizeof(fb) / sizeof(fb[0]));
    return 0;
}
"""

_ORT_PLUGIN_SAFETY_C = r"""
#define LITENPU_ORT_FORCE_FALLBACK_ABI 1
#include <assert.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_custom_op.h"

#define ORT_SAFETY_THREAD_ITERATIONS 8
#define ORT_SAFETY_THREAD_COUNT      4
#define ORT_SAFETY_OPTS_COUNT        6
#define ORT_SAFETY_IN_DIMS           4
#define ORT_SAFETY_IN_BATCH          1
#define ORT_SAFETY_IN_CH             16
#define ORT_SAFETY_IN_H              4
#define ORT_SAFETY_IN_W              4

struct OrtStatus {
    OrtErrorCode code;
    char msg[256];
};
struct OrtSessionOptions {
    OrtCustomOpDomain *domains[8];
    size_t num_domains;
};
struct OrtCustomOpDomain {
    char name[64];
    const OrtCustomOp *ops[4];
    size_t num_ops;
};
struct OrtTensorTypeAndShapeInfo {
    ONNXTensorElementDataType dtype;
    size_t ndim;
    int64_t dims[4];
};
struct OrtValue {
    struct OrtTensorTypeAndShapeInfo tsi;
    void *data;
    bool owns_data;
};
struct OrtKernelInfo {
    const uint8_t *pkg;
    size_t pkg_len;
};
struct OrtKernelContext {
    size_t num_in;
    size_t num_out;
    OrtValue *ins[2];
    OrtValue *outs[2];
};

static size_t g_domains_created = 0u;

static OrtStatus *ORT_API_CALL s_create_status(OrtErrorCode code, const char *msg)
{
    OrtStatus *st = (OrtStatus *)calloc(1u, sizeof(*st));
    if (st != NULL) {
        st->code = code;
        snprintf(st->msg, sizeof(st->msg), "%s", (msg != NULL) ? msg : "");
    }
    return st;
}
static OrtErrorCode ORT_API_CALL s_err_code(const OrtStatus *s) { return s ? s->code : ORT_OK; }
static const char *ORT_API_CALL s_err_msg(const OrtStatus *s) { return s ? s->msg : ""; }
static void ORT_API_CALL s_rel_status(OrtStatus *s) { free(s); }
static OrtStatus *ORT_API_CALL s_create_dom(const char *name, OrtCustomOpDomain **out)
{
    OrtCustomOpDomain *d = (OrtCustomOpDomain *)calloc(1u, sizeof(*d));
    snprintf(d->name, sizeof(d->name), "%s", name);
    *out = d;
    g_domains_created += 1u;
    return NULL;
}
static void ORT_API_CALL s_rel_dom(OrtCustomOpDomain *d) { free(d); }
static OrtStatus *ORT_API_CALL s_dom_add(OrtCustomOpDomain *d, const OrtCustomOp *op)
{
    d->ops[d->num_ops++] = op;
    return NULL;
}
static OrtStatus *ORT_API_CALL s_add_dom(OrtSessionOptions *opts, OrtCustomOpDomain *d)
{
    opts->domains[opts->num_domains++] = d;
    return NULL;
}
static OrtStatus *ORT_API_CALL s_get_attr_str(const OrtKernelInfo *info, const char *name, char *out, size_t *sz)
{
    if (strcmp(name, "device_uri") == 0) {
        const char *u = "mock://?features=0x3&onchip_kb=64";
        size_t n = strlen(u) + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, u, n); *sz = n; return NULL;
    }
    if (strcmp(name, "litenpu_pkg_blob") == 0) {
        size_t n = info->pkg_len + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, info->pkg, info->pkg_len);
        out[info->pkg_len] = '\0';
        *sz = n;
        return NULL;
    }
    return s_create_status(ORT_FAIL, "missing");
}
static OrtStatus *ORT_API_CALL s_in_cnt(const OrtKernelContext *c, size_t *o) { *o = c->num_in; return NULL; }
static OrtStatus *ORT_API_CALL s_out_cnt(const OrtKernelContext *c, size_t *o) { *o = c->num_out; return NULL; }
static OrtStatus *ORT_API_CALL s_get_in(const OrtKernelContext *c, size_t i, const OrtValue **o) { *o = c->ins[i]; return NULL; }
static OrtStatus *ORT_API_CALL s_get_out(OrtKernelContext *c, size_t i, const int64_t *dims, size_t nd, OrtValue **o)
{
    OrtValue *v = (OrtValue *)calloc(1u, sizeof(*v));
    size_t elems = 1u, d;
    v->tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    v->tsi.ndim = nd;
    for (d = 0u; d < nd; ++d) { v->tsi.dims[d] = dims[d]; elems *= (size_t)dims[d]; }
    v->data = calloc(elems, sizeof(float));
    v->owns_data = true;
    c->outs[i] = v;
    *o = v;
    return NULL;
}
static OrtStatus *ORT_API_CALL s_get_tsi(const OrtValue *v, OrtTensorTypeAndShapeInfo **o)
{
    OrtTensorTypeAndShapeInfo *t = (OrtTensorTypeAndShapeInfo *)malloc(sizeof(*t));
    *t = v->tsi;
    *o = t;
    return NULL;
}
static void ORT_API_CALL s_rel_tsi(OrtTensorTypeAndShapeInfo *t) { free(t); }
static OrtStatus *ORT_API_CALL s_get_et(const OrtTensorTypeAndShapeInfo *t, ONNXTensorElementDataType *o) { *o = t->dtype; return NULL; }
static OrtStatus *ORT_API_CALL s_get_dc(const OrtTensorTypeAndShapeInfo *t, size_t *o) { *o = t->ndim; return NULL; }
static OrtStatus *ORT_API_CALL s_get_dims(const OrtTensorTypeAndShapeInfo *t, int64_t *d, size_t n)
{
    memcpy(d, t->dims, n * sizeof(int64_t));
    return NULL;
}
static OrtStatus *ORT_API_CALL s_get_cnt(const OrtTensorTypeAndShapeInfo *t, size_t *o)
{
    size_t i, tot = 1u;
    for (i = 0u; i < t->ndim; ++i) tot *= (size_t)t->dims[i];
    *o = tot;
    return NULL;
}
static OrtStatus *ORT_API_CALL s_get_data(OrtValue *v, void **o) { *o = v->data; return NULL; }

static const OrtApi g_s_api = {
    .CreateStatus                   = s_create_status,
    .GetErrorCode                   = s_err_code,
    .GetErrorMessage                = s_err_msg,
    .ReleaseStatus                  = s_rel_status,
    .CreateCustomOpDomain           = s_create_dom,
    .ReleaseCustomOpDomain          = s_rel_dom,
    .CustomOpDomain_Add             = s_dom_add,
    .AddCustomOpDomain              = s_add_dom,
    .KernelInfoGetAttribute_string  = s_get_attr_str,
    .KernelContext_GetInputCount    = s_in_cnt,
    .KernelContext_GetOutputCount   = s_out_cnt,
    .KernelContext_GetInput         = s_get_in,
    .KernelContext_GetOutput        = s_get_out,
    .GetTensorTypeAndShape          = s_get_tsi,
    .ReleaseTensorTypeAndShapeInfo  = s_rel_tsi,
    .GetTensorElementType           = s_get_et,
    .GetDimensionsCount             = s_get_dc,
    .GetDimensions                  = s_get_dims,
    .GetTensorShapeElementCount     = s_get_cnt,
    .GetTensorMutableData           = s_get_data,
};
static const OrtApiBase g_s_base = {
    .GetApi = (const OrtApi *(ORT_API_CALL *)(uint32_t))(void *)((uintptr_t)&s_create_status), /* overridden below */
    .GetVersionString = NULL
};
static const OrtApi *ORT_API_CALL s_get_api(uint32_t v) { (void)v; return &g_s_api; }

typedef struct {
    const OrtCustomOp *op;
    void *kernel;
    const float *in_fp;
    const float *ref_fp;
    size_t elems;
    size_t in_bytes;
} thread_ctx_t;

static void *worker_run(void *arg)
{
    thread_ctx_t *tc = (thread_ctx_t *)arg;
    int iter;
    for (iter = 0; iter < ORT_SAFETY_THREAD_ITERATIONS; ++iter) {
        struct OrtValue inv;
        struct OrtKernelContext ctx;
        OrtStatus *st;
        memset(&inv, 0, sizeof(inv));
        inv.tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        inv.tsi.ndim = ORT_SAFETY_IN_DIMS;
        inv.tsi.dims[0] = ORT_SAFETY_IN_BATCH;
        inv.tsi.dims[1] = ORT_SAFETY_IN_CH;
        inv.tsi.dims[2] = ORT_SAFETY_IN_H;
        inv.tsi.dims[3] = ORT_SAFETY_IN_W;
        inv.data = (void *)(uintptr_t)tc->in_fp;

        memset(&ctx, 0, sizeof(ctx));
        if ((iter & 1) == 0) {
            ctx.num_in = 1u;
            ctx.num_out = 1u;
            ctx.ins[0] = &inv;
            st = tc->op->KernelComputeV2(tc->kernel, &ctx);
            assert(st == NULL);
            assert(ctx.outs[0] != NULL);
            assert(ctx.outs[0]->data != NULL);
            assert(memcmp(ctx.outs[0]->data, tc->ref_fp,
                          tc->elems * sizeof(float)) == 0);
            free(ctx.outs[0]->data);
            free(ctx.outs[0]);
        } else {
            ctx.num_in = 0u;
            ctx.num_out = 1u;
            st = tc->op->KernelComputeV2(tc->kernel, &ctx);
            assert(st != NULL);
            assert(s_err_code(st) != ORT_OK);
            s_rel_status(st);
        }
    }
    return NULL;
}

int main(int argc, char **argv)
{
    void *dl;
    OrtStatus *(ORT_API_CALL *reg)(OrtSessionOptions *, const OrtApiBase *);
    OrtApiBase base;
    OrtSessionOptions opts[ORT_SAFETY_OPTS_COUNT];
    OrtStatus *st;
    const OrtCustomOp *op = NULL;
    struct OrtKernelInfo kinfo;
    void *kernel = NULL;
    FILE *fp;
    long pkg_sz, in_sz, ref_sz;
    uint8_t *pkg;
    float *in_fp, *ref_fp;
    pthread_t th[ORT_SAFETY_THREAD_COUNT];
    thread_ctx_t tc;
    int i;

    if (argc != 5) return 2;
    dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(dl != NULL);
    *(void **)(&reg) = dlsym(dl, "RegisterCustomOps");
    assert(reg != NULL);

    base = g_s_base;
    base.GetApi = s_get_api;

    /* P3: RegisterCustomOps(NULL, ...) must return an error status, not NULL */
    st = reg(NULL, &base);
    assert(st != NULL && s_err_code(st) != ORT_OK);
    s_rel_status(st);

    /* P3: Repeated RegisterCustomOps reuses cached domain (only 1 created) */
    for (i = 0; i < ORT_SAFETY_OPTS_COUNT; ++i) {
        memset(&opts[i], 0, sizeof(opts[i]));
        st = reg(&opts[i], &base);
        assert(st == NULL);
    }
    assert(g_domains_created == 1u);
    assert(opts[0].domains[0] == opts[ORT_SAFETY_OPTS_COUNT - 1].domains[0]);
    op = opts[0].domains[0]->ops[0];

    fp = fopen(argv[2], "rb"); assert(fp); fseek(fp, 0, SEEK_END); pkg_sz = ftell(fp); rewind(fp);
    pkg = (uint8_t *)malloc((size_t)pkg_sz); assert(fread(pkg, 1u, (size_t)pkg_sz, fp) == (size_t)pkg_sz); fclose(fp);
    fp = fopen(argv[3], "rb"); assert(fp); fseek(fp, 0, SEEK_END); in_sz = ftell(fp); rewind(fp);
    in_fp = (float *)malloc((size_t)in_sz); assert(fread(in_fp, 1u, (size_t)in_sz, fp) == (size_t)in_sz); fclose(fp);
    fp = fopen(argv[4], "rb"); assert(fp); fseek(fp, 0, SEEK_END); ref_sz = ftell(fp); rewind(fp);
    ref_fp = (float *)malloc((size_t)ref_sz); assert(fread(ref_fp, 1u, (size_t)ref_sz, fp) == (size_t)ref_sz); fclose(fp);

    kinfo.pkg = pkg;
    kinfo.pkg_len = (size_t)pkg_sz;
    st = op->CreateKernelV2(op, &g_s_api, &kinfo, &kernel);
    assert(st == NULL && kernel != NULL);

    /* P3: KernelComputeV2(kernel, NULL) must return an error status, not NULL */
    st = op->KernelComputeV2(kernel, NULL);
    assert(st != NULL && s_err_code(st) != ORT_OK);
    s_rel_status(st);

    tc.op = op; tc.kernel = kernel; tc.in_fp = in_fp; tc.ref_fp = ref_fp;
    tc.elems = (size_t)ref_sz / sizeof(float); tc.in_bytes = (size_t)in_sz;
    for (i = 0; i < ORT_SAFETY_THREAD_COUNT; ++i) assert(pthread_create(&th[i], NULL, worker_run, &tc) == 0);
    for (i = 0; i < ORT_SAFETY_THREAD_COUNT; ++i) assert(pthread_join(th[i], NULL) == 0);

    op->KernelDestroy(kernel);
    {
        /* Plugin destructor never calls back into ORT: release cached mock domains explicitly (leak-clean). */
        void (*release_domains)(void) = NULL;
        *(void **)(&release_domains) = dlsym(dl, "litenpu_ort_custom_op_release_domains");
        assert(release_domains != NULL);
        release_domains();
    }
    dlclose(dl);
    free(pkg); free(in_fp); free(ref_fp);
    printf("PASS ORT_PLUGIN_SAFETY_AND_THREADS\n");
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

/* Flatten folds into the adjacent Conv/Gemm plan; only Conv and Gemm remain (both HW). */
#define ET_TEST_EXPECTED_LAYERS      2u
#define ET_TEST_EXPECTED_HW_LAYERS   2u
#define ET_TEST_EXPECTED_CPU_LAYERS  0u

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
    if (litenpu::executorch::LiteNPUBackend::last_error(handle)[0] != '\0') {
        std::fprintf(stderr, "FAIL: ExecuTorch last_error not cleared\n");
        backend.destroy(handle);
        return 8;
    }
    if (stats.total_layers != ET_TEST_EXPECTED_LAYERS ||
        stats.hw_layers != ET_TEST_EXPECTED_HW_LAYERS ||
        stats.cpu_fallback_layers != ET_TEST_EXPECTED_CPU_LAYERS ||
        stats.logical_ops == 0ULL || stats.padded_ops == 0ULL) {
        std::fprintf(stderr, "FAIL: ExecuTorch stats total=%u hw=%u cpu=%u\n",
                     stats.total_layers, stats.hw_layers, stats.cpu_fallback_layers);
        backend.destroy(handle);
        return 9;
    }
    for (size_t zi = 0u; zi < out_q.size(); ++zi) {
        if (out_q[zi] != ref_q[zi]) {
            std::fprintf(stderr, "FAIL: ExecuTorch 0-ULP mismatch at %zu got=%u ref=%u\n",
                         zi, (unsigned)out_q[zi], (unsigned)ref_q[zi]);
            backend.destroy(handle);
            return 10;
        }
    }

    backend.destroy(handle);
    std::printf("PASS ExecuTorch exec bytes=%zu layers=%u hw=%u cpu=%u\n",
                ref_q.size(), stats.total_layers, stats.hw_layers, stats.cpu_fallback_layers);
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
        """Stream >2,500-desc v6 GEMM chain package on ring_order=10 (1023) & ring_order=5 (31) with 0-ULP under ASAN+UBSAN."""
        work = self._work_root / "t1_large_ring"
        work.mkdir(parents=True, exist_ok=True)
        model = _build_large_streaming_gemm_chain_model()
        hw = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            features=HWFeature.FULL,
            onchip_arena_bytes=0,
        )
        compiled = compile_onnx_to_package(model, hw_config=hw, max_k_chunk=16)
        self.assertEqual(int(compiled.parsed.header.abi_version), 6)
        template_count = int(compiled.parsed.plan_header.template_count)
        self.assertGreater(template_count, 2500)
        self.assertEqual(
            [int(step.kind) for step in compiled.parsed.steps],
            [int(ps.StepKind.COMPUTE_HW)] * 4,
        )
        rng = np.random.default_rng(20261218)
        x_q = rng.integers(-64, 64, size=(96, 320), dtype=np.int8)
        golden = np.asarray(
            GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw).run(x_q, max_k_chunk=16),
            dtype=np.int8,
        ).reshape(-1)
        self.assertEqual(int(golden.size), 96 * 128)

        pkg_path = work / "large_chain.pkg.bin"
        in_path = work / "large_chain_in.bin"
        gold_path = work / "large_chain_golden.bin"
        pkg_path.write_bytes(compiled.pkg_bytes)
        in_path.write_bytes(np.ascontiguousarray(x_q).tobytes())
        gold_path.write_bytes(np.ascontiguousarray(golden).tobytes())

        src = work / "large_ring_test.c"
        src.write_text(_LARGE_GRAPH_STREAMING_C, encoding="utf-8")
        bin_path = _compile_host_c_binary(
            work,
            "large_ring_test_asan",
            src,
            ["-fsanitize=address,undefined"],
        )
        proc = subprocess.run(
            [str(bin_path), str(pkg_path), str(in_path), str(gold_path), str(template_count)],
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
        self.assertIn(f"descs={template_count}", proc.stdout)
        self.assertIn("max_abs_diff=0", proc.stdout)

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
        cfg_full = HardwareConfig(features="FULL", onchip_arena_bytes=65536)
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
        self.assertIn("PASS devices=6 bos=220 threads=8x2 exec_0ulp", tsan_proc.stdout)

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
        self.assertIn("PASS devices=6 bos=220 threads=8x2 exec_0ulp", asan_proc.stdout)

    def test_04_e2e_onnxruntime_and_executorch_adapters_0ulp(self) -> None:
        """Verify ONNX Runtime/ExecuTorch adapters: v6 package load/metadata, thread/URI safety, Phase 5 0-ULP execution."""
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
            "LITENPU_ENABLE_MOCK_BACKEND=1",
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

        cfg_cnn = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
        mix_model, sub_model, x_fp = _build_mixed_cnn_prelu_onnx()

        # --- (A) ONNX Runtime EP partitioner + liblitenpu_ort.so ---
        part_model = partition_onnx_for_litenpu(
            mix_model,
            hw_config=cfg_cnn,
            fallback_policy="disabled",
            device_uri="mock://?features=0x3&onchip_kb=64",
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
        tensor_attr = next((a for a in custom_nodes[0].attribute if a.name == "litenpu_pkg_tensor"), None)
        self.assertIsNotNone(tensor_attr, "Missing litenpu_pkg_tensor attribute on LiteNPUSubgraph")
        self.assertEqual(bytes(tensor_attr.t.raw_data), ort_pkg_bytes)
        pol_attr = next((a for a in custom_nodes[0].attribute if a.name == "fallback_policy"), None)
        self.assertIsNotNone(pol_attr)
        self.assertEqual(pol_attr.s.decode("utf-8"), "disabled")
        uri_attr = next((a for a in custom_nodes[0].attribute if a.name == "device_uri"), None)
        self.assertIsNotNone(uri_attr)
        self.assertEqual(uri_attr.s.decode("utf-8"), "mock://?features=0x3&onchip_kb=64")
        vi_names = {vi.name for vi in part_model.graph.value_info}
        for sub_out in custom_nodes[0].output:
            if sub_out not in {o.name for o in part_model.graph.output}:
                self.assertIn(sub_out, vi_names, f"Missing preserved value_info for {sub_out}")

        sub_comp = compile_onnx_to_package(sub_model, hw_config=cfg_cnn)
        self.assertEqual(len(sub_comp.lowered.layer_descs), 2)
        self.assertTrue(
            all(
                (d.flags & int(LayerFlags.HW_ACCELERATED)) != 0
                for d in sub_comp.lowered.layer_descs
            ),
            "Folded Conv+Flatten+Gemm subgraph lowers to 2 HW layers",
        )
        in_binding = next(r for r in sub_comp.io_bindings if int(r.direction) == 0)
        in_shape_str = ",".join(
            str(int(getattr(in_binding, f"shape{d}"))) for d in range(int(in_binding.ndim))
        )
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
        self.assertIn("PASS ORT exec", ort_run.stdout)
        self.assertIn("layers=2 hw=2 cpu=0", ort_run.stdout)

        # --- (A2) Real-ABI dlopen C99 runner (ort_plugin_runner_c) under ASAN+UBSAN ---
        ort_runner_c_bin = work / "ort_plugin_runner_c_asan"
        ort_rc_compile = subprocess.run(
            [
                cc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-DLITENPU_ORT_FORCE_FALLBACK_ABI=1",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{ort_inc}",
                str(ort_inc / "ort_plugin_runner_c.c"),
                "-ldl",
                "-pthread",
                "-lm",
                "-o",
                str(ort_runner_c_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ort_rc_compile.returncode, 0, f"ort_plugin_runner_c compile failed:\n{ort_rc_compile.stderr}")

        sub_out_fp_q = np.ascontiguousarray(GoldenTileEmulator(ort_pkg_bytes, hw_config=cfg_cnn).run(q_in))
        sub_out_fp = ((sub_out_fp_q.astype(np.int32) - int(sub_comp.header.output_zp)) * np.float32(sub_comp.graph_ir.output_scale)).astype(np.float32)
        ort_fp_in_p = work / "ort_in_fp32.bin"
        ort_fp_ref_p = work / "ort_ref_fp32.bin"
        ort_fp_in_p.write_bytes(np.ascontiguousarray(x_fp, dtype=np.float32).tobytes())
        ort_fp_ref_p.write_bytes(np.ascontiguousarray(sub_out_fp, dtype=np.float32).tobytes())

        for attr_mode in ("both", "blob"):
            rc_run = subprocess.run(
                [
                    str(ort_runner_c_bin),
                    "--plugin",
                    str(drv_out / "liblitenpu_ort.so"),
                    "--pkg",
                    str(ort_pkg_p),
                    "--in",
                    str(ort_fp_in_p),
                    "--ref",
                    str(ort_fp_ref_p),
                    "--uri",
                    "mock://?features=0x3&onchip_kb=64",
                    "--in-shape",
                    in_shape_str,
                    "--attr-mode",
                    attr_mode,
                    "--tol",
                    "0.0",
                ],
                env=_sanitizer_env(),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            # Explicit --in-shape is required because the Phase 5 runner C harness still uses the
            # legacy package IO-shape fallback parser (reported adapter limitation, no adapter edit).
            self.assertEqual(
                rc_run.returncode,
                0,
                f"({attr_mode}) ORT runner C execution failed (rc={rc_run.returncode}):\n"
                f"STDOUT:\n{rc_run.stdout}\nSTDERR:\n{rc_run.stderr}",
            )
            self.assertIn("PASS ORT_PLUGIN_RUNNER_C", rc_run.stdout)
            self.assertIn("0-ULP", rc_run.stdout)
            self.assertNotIn("AddressSanitizer", rc_run.stderr)
            self.assertNotIn("UndefinedBehaviorSanitizer", rc_run.stderr)

        # (A2b) ASAN+UBSAN negative early-error paths: absent URI, missing package,
        # malformed overflow package, and legacy ABI v4/v5 clean rejects.
        for label, extra_args in [
            (
                "absent_uri",
                [
                    "--plugin", str(drv_out / "liblitenpu_ort.so"),
                    "--pkg", str(ort_pkg_p),
                    "--in", str(ort_fp_in_p),
                    "--uri", "npu://15",
                    "--in-shape", in_shape_str,
                ],
            ),
            (
                "missing_pkg",
                [
                    "--plugin", str(drv_out / "liblitenpu_ort.so"),
                    "--pkg", str(work / "does_not_exist.pkg.bin"),
                    "--in", str(ort_fp_in_p),
                    "--uri", "mock://?features=0x3&onchip_kb=64",
                    "--in-shape", in_shape_str,
                ],
            ),
        ]:
            neg_proc = subprocess.run(
                [str(ort_runner_c_bin), *extra_args],
                env=_sanitizer_env(),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(neg_proc.returncode, 0, f"Expected failure on {label}, got 0")
            self.assertNotIn("AddressSanitizer", neg_proc.stderr)
            self.assertNotIn("UndefinedBehaviorSanitizer", neg_proc.stderr)

        # Malformed package with 32-bit wrap-around offsets must fail cleanly without OOB read
        bad_pkg_hdr = bytearray(ort_pkg_bytes[:64])
        struct.pack_into("<IIII", bad_pkg_hdr, 44, 0xFFFFFFF0, 0x100, 0, 0)
        bad_pkg_p = work / "bad_overflow.pkg.bin"
        bad_pkg_p.write_bytes(bytes(bad_pkg_hdr) + ort_pkg_bytes[64:])
        bad_proc = subprocess.run(
            [
                str(ort_runner_c_bin),
                "--plugin", str(drv_out / "liblitenpu_ort.so"),
                "--pkg", str(bad_pkg_p),
                "--in", str(ort_fp_in_p),
                "--uri", "mock://?features=0x3&onchip_kb=64",
                "--in-shape", in_shape_str,
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertNotIn("AddressSanitizer", bad_proc.stderr)

        # v4/v5 ABI packages are cleanly rejected by the ORT plugin's v6-only loader.
        for abi_ver in (4, 5):
            bad_abi = bytearray(ort_pkg_bytes)
            struct.pack_into("<I", bad_abi, 4, abi_ver)
            bad_abi_p = work / f"bad_abi_v{abi_ver}.pkg.bin"
            bad_abi_p.write_bytes(bytes(bad_abi))
            abi_proc = subprocess.run(
                [
                    str(ort_runner_c_bin),
                    "--plugin", str(drv_out / "liblitenpu_ort.so"),
                    "--pkg", str(bad_abi_p),
                    "--in", str(ort_fp_in_p),
                    "--uri", "mock://?features=0x3&onchip_kb=64",
                    "--in-shape", in_shape_str,
                ],
                env=_sanitizer_env(),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(abi_proc.returncode, 0, f"v{abi_ver} ABI package unexpectedly accepted")
            self.assertNotIn("AddressSanitizer", abi_proc.stderr)
            self.assertNotIn("UndefinedBehaviorSanitizer", abi_proc.stderr)

        # (A2c) Thread-safety, NULL-context/NULL-options error status, and domain caching under ASAN+UBSAN
        safety_c = work / "ort_plugin_safety.c"
        safety_bin = work / "ort_plugin_safety"
        safety_c.write_text(_ORT_PLUGIN_SAFETY_C, encoding="utf-8")
        safety_comp = subprocess.run(
            [
                cc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{ort_inc}",
                str(safety_c),
                "-ldl",
                "-pthread",
                "-lm",
                "-o",
                str(safety_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(safety_comp.returncode, 0, f"safety compile failed:\n{safety_comp.stderr}")
        safety_proc = subprocess.run(
            [
                str(safety_bin),
                str(drv_out / "liblitenpu_ort.so"),
                str(ort_pkg_p),
                str(ort_fp_in_p),
                str(ort_fp_ref_p),
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            safety_proc.returncode,
            0,
            f"ORT plugin safety/thread test failed:\n{safety_proc.stdout}\n{safety_proc.stderr}",
        )
        self.assertIn("PASS ORT_PLUGIN_SAFETY_AND_THREADS", safety_proc.stdout)

        # (A2d) Compile-time offsetof parity check of fallback struct OrtApi vs real ORT C header (when present)
        has_real_ort_hdr = subprocess.run(
            [
                cc,
                "-E",
                "-x",
                "c",
                "-",
                "-o",
                "/dev/null",
            ],
            input=(
                "#if defined(__has_include) && "
                "(__has_include(<onnxruntime_c_api.h>) || __has_include(<onnxruntime/onnxruntime_c_api.h>))\n"
                "int ok;\n#else\n#error missing\n#endif\n"
            ),
            capture_output=True,
            text=True,
            check=False,
        ).returncode == 0
        if has_real_ort_hdr:
            abi_real_c = work / "ort_abi_real.c"
            abi_fb_c = work / "ort_abi_fb.c"
            abi_chk_bin = work / "ort_abi_chk"
            abi_real_c.write_text(_ORT_ABI_REAL_TU_C, encoding="utf-8")
            abi_fb_c.write_text(_ORT_ABI_FB_MAIN_C, encoding="utf-8")
            abi_comp = subprocess.run(
                [
                    cc,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{inc_dir}",
                    f"-I{ort_inc}",
                    str(abi_real_c),
                    str(abi_fb_c),
                    "-o",
                    str(abi_chk_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(abi_comp.returncode, 0, f"ORT fallback ABI check compile failed:\n{abi_comp.stderr}")
            abi_run = subprocess.run([str(abi_chk_bin)], capture_output=True, text=True, check=False)
            self.assertEqual(abi_run.returncode, 0, f"ORT fallback ABI mismatch:\n{abi_run.stdout}\n{abi_run.stderr}")
            self.assertIn("PASS ORT_FALLBACK_ABI_PARITY", abi_run.stdout)

        # --- (A3) Real onnxruntime.InferenceSession E2E (when onnxruntime is installed) ---
        try:
            import onnxruntime as _ort  # noqa: F401
            _has_real_ort = True
        except ImportError:
            _has_real_ort = False
        if _has_real_ort:
            drv_noasan_rel = os.path.relpath(work / "drv_noasan", _REPO_ROOT)
            mk_noasan = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    "all",
                    "ort_plugin",
                    f"CC={cc}",
                    f"LITENPU_BUILD_DIR={drv_noasan_rel}",
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    f"-j{os.cpu_count() or 4}",
                ],
                cwd=str(_REPO_ROOT),
                env=_tool_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(mk_noasan.returncode, 0, f"non-ASAN ort_plugin build failed:\n{mk_noasan.stderr}")
            noasan_plugin = work / "drv_noasan" / "driver" / "liblitenpu_ort.so"
            self.assertTrue(noasan_plugin.is_file())

            # Also build fallback-ABI plugin (LITENPU_ORT_FORCE_FALLBACK_ABI=1) and verify real ORT compatibility!
            drv_fb_rel = os.path.relpath(work / "drv_fb_abi", _REPO_ROOT)
            mk_fb = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    "all",
                    "ort_plugin",
                    f"CC={cc}",
                    f"LITENPU_BUILD_DIR={drv_fb_rel}",
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    "EXTRA_CFLAGS=-DLITENPU_ORT_FORCE_FALLBACK_ABI=1",
                    f"-j{os.cpu_count() or 4}",
                ],
                cwd=str(_REPO_ROOT),
                env=_tool_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(mk_fb.returncode, 0, f"fallback-ABI ort_plugin build failed:\n{mk_fb.stderr}")
            fb_plugin = work / "drv_fb_abi" / "driver" / "liblitenpu_ort.so"
            self.assertTrue(fb_plugin.is_file())

            from adapters.onnxruntime.run_ort_litenpu import (
                _emulate_partitioned_model_reference,
                _max_abs_diff_checked,
            )

            for plugin_so in (noasan_plugin, fb_plugin):
                sess_opts0 = _ort.SessionOptions()
                sess_opts0.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                sess_opts0.register_custom_ops_library(str(plugin_so))
                sess0 = _ort.InferenceSession(
                    part_model.SerializeToString(),
                    sess_options=sess_opts0,
                    providers=["CPUExecutionProvider"],
                )
                ref_mixed = np.asarray(
                    _emulate_partitioned_model_reference(part_model, {"X": x_fp}, cfg_cnn)[0],
                    dtype=np.float32,
                )
                self.assertEqual(ref_mixed.shape, (1, 16))
                got_mixed = sess0.run(["Y"], {"X": x_fp})[0]
                self.assertEqual(np.asarray(got_mixed).shape, ref_mixed.shape)
                self.assertEqual(_max_abs_diff_checked(got_mixed, ref_mixed), 0.0)

            # Verify _max_abs_diff_checked rejects NaN cleanly
            with self.assertRaises(ValueError):
                _max_abs_diff_checked(np.array([np.nan], dtype=np.float32), np.array([0.0], dtype=np.float32))

            # (A3b) Multi-segment QDQ (top-placed weight DQs), branching graph toposort, 4D-NCHW & INT8-output 0-ULP
            rng_p3 = np.random.default_rng(77)

            # 1. Multi-segment Conv0 -> PRelu -> Conv1 with weight DQs hoisted to front of graph.node
            bm = OnnxQDQGraphBuilder("multi_seg_qdq", act_dtype=DType.INT8)
            xm_dq = bm.qdq("X", "in", 0.03, -4)
            cm0 = bm.conv2d(rng_p3, xm_dq, "c0", 16, 16, kh=3, kw=3, pad=1, act="relu")
            slm = bm.const("sl", rng_p3.uniform(0.1, 0.3, size=(16, 1, 1)).astype(np.float32))
            bm.nodes.append(helper.make_node("PRelu", [cm0, slm], ["pr"], name="cpu_prelu"))
            prm_dq = bm.qdq("pr", "mid", 0.035, -3)
            cm1 = bm.conv2d(rng_p3, prm_dq, "c1", 16, 16, kh=3, kw=3, pad=1, act="relu")
            m_multi = bm.finalize("X", (1, 16, 4, 4), cm1, (1, 16, 4, 4))
            init_set_m = {i.name for i in m_multi.graph.initializer}
            cdqs = [
                n for n in m_multi.graph.node
                if n.op_type == "DequantizeLinear" and all((not x) or (x in init_set_m) for x in n.input)
            ]
            non_cdqs = [n for n in m_multi.graph.node if n not in cdqs]
            del m_multi.graph.node[:]
            m_multi.graph.node.extend(cdqs + non_cdqs)
            part_multi = partition_onnx_for_litenpu(
                m_multi,
                hw_config=cfg_cnn,
                fallback_policy="disabled",
                device_uri="mock://?features=0x3&onchip_kb=64",
            )
            onnx.checker.check_model(part_multi)
            multi_custom = [
                n for n in part_multi.graph.node
                if n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
            ]
            self.assertEqual(len(multi_custom), 2, f"Expected 2 subgraphs, got {len(multi_custom)}")

            # Also check policy normalization (" AUTO " -> "auto_cpu")
            part_pol = partition_onnx_for_litenpu(
                m_multi,
                hw_config=cfg_cnn,
                fallback_policy=" AUTO ",
                device_uri="mock://?features=0x3&onchip_kb=64",
            )
            pol_norm_attr = next(a.s.decode("utf-8") for a in part_pol.graph.node[0].attribute if a.name == "fallback_policy")
            self.assertEqual(pol_norm_attr, "auto_cpu")

            # 2. Branching DAG where Conv1 is placed after PRelu in source graph (must be toposorted cleanly)
            bb = OnnxQDQGraphBuilder("branching_qdq", act_dtype=DType.INT8)
            xb_dq = bb.qdq("X", "in", 0.03, -4)
            b0 = bb.conv2d(rng_p3, xb_dq, "b0", 16, 16, kh=3, kw=3, pad=1, act="relu")
            slb = bb.const("slb", rng_p3.uniform(0.1, 0.3, size=(16, 1, 1)).astype(np.float32))
            bb.nodes.append(helper.make_node("PRelu", [b0, slb], ["b0_pr"], name="cpu_prelu"))
            b1 = bb.conv2d(rng_p3, xb_dq, "b1", 16, 16, kh=3, kw=3, pad=1, act="relu")
            b0_pr_dq = bb.qdq("b0_pr", "b0_pr_q", 0.035, -3)
            b1_dq = bb.qdq(b1, "b1_q", 0.035, -3)
            bb.nodes.append(helper.make_node("Add", [b0_pr_dq, b1_dq], ["sum_fp"], name="merge_add"))
            yb = bb.qdq("sum_fp", "out", 0.04, -2)
            m_branch = bb.finalize("X", (1, 16, 4, 4), yb, (1, 16, 4, 4))
            part_branch = partition_onnx_for_litenpu(
                m_branch,
                hw_config=cfg_cnn,
                fallback_policy="disabled",
                device_uri="mock://?features=0x3&onchip_kb=64",
            )
            onnx.checker.check_model(part_branch)

            # 3. Quantized INT8 4D-NCHW input & output subgraph
            bq = OnnxQDQGraphBuilder("quant_nchw_i8", act_dtype=DType.INT8)
            bq_si = bq.const("si", np.float32(0.03))
            bq_zi = bq.const("zi", np.int8(-4))
            bq.nodes.append(helper.make_node("DequantizeLinear", ["X", bq_si, bq_zi], ["xq_dq"], name="in_dql"))
            cq = bq.conv2d(rng_p3, "xq_dq", "cq", 16, 16, kh=3, kw=3, pad=1, act="relu")
            bq_so = bq.const("so", np.float32(0.04))
            bq_zo = bq.const("zo", np.int8(-5))
            bq.nodes.append(helper.make_node("QuantizeLinear", [cq, bq_so, bq_zo], ["Y"], name="out_ql"))
            gq = helper.make_graph(
                bq.nodes,
                "quant_nchw_i8",
                [helper.make_tensor_value_info("X", TensorProto.INT8, [1, 16, 4, 4])],
                [helper.make_tensor_value_info("Y", TensorProto.INT8, [1, 16, 4, 4])],
                initializer=bq.inits,
            )
            mq = helper.make_model(gq, opset_imports=[helper.make_opsetid("", 21)])
            mq.ir_version = 10
            part_q = partition_onnx_for_litenpu(
                mq,
                hw_config=cfg_cnn,
                fallback_policy="disabled",
                device_uri="mock://?features=0x3&onchip_kb=64",
            )
            onnx.checker.check_model(part_q)

            x4_fp_test = rng_p3.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)
            x4_i8_test = rng_p3.integers(-60, 60, size=(1, 16, 4, 4), dtype=np.int8)
            for pm_label, pm, feed_dict in [
                ("multi_seg_4d", part_multi, {"X": x4_fp_test}),
                ("branching_4d", part_branch, {"X": x4_fp_test}),
                ("quant_i8_4d", part_q, {"X": x4_i8_test}),
            ]:
                so_p3 = _ort.SessionOptions()
                so_p3.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                so_p3.register_custom_ops_library(str(fb_plugin))
                sess_p3 = _ort.InferenceSession(
                    pm.SerializeToString(),
                    sess_options=so_p3,
                    providers=["CPUExecutionProvider"],
                )
                ref_p3 = np.asarray(_emulate_partitioned_model_reference(pm, feed_dict, cfg_cnn)[0])
                self.assertGreater(ref_p3.size, 0, f"{pm_label} reference empty")
                got_p3 = np.asarray(sess_p3.run(["Y"], feed_dict)[0])
                self.assertEqual(got_p3.shape, ref_p3.shape, f"{pm_label} shape mismatch")
                self.assertEqual(
                    _max_abs_diff_checked(got_p3, ref_p3),
                    0.0,
                    f"{pm_label} expected 0-ULP output",
                )

            # (A3c) adapters/onnxruntime/Makefile repo-relative OUT_DIR == DRV_DIR + C++17 ort_runner NaN/INT8 checks
            ort_mk_dir = work / "ort_mk_rel"
            ort_mk_rel = os.path.relpath(ort_mk_dir, _REPO_ROOT)
            mk_ort = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "adapters" / "onnxruntime"),
                    f"OUT_DIR={ort_mk_rel}",
                    f"CC={cc}",
                    f"CXX={cxx}",
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    "all",
                    f"-j{os.cpu_count() or 4}",
                ],
                cwd=str(_REPO_ROOT),
                env=_tool_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(mk_ort.returncode, 0, f"adapters/onnxruntime/Makefile failed:\n{mk_ort.stderr}")
            self.assertTrue((ort_mk_dir / "liblitenpu_ort.so").is_file())
            self.assertTrue((ort_mk_dir / "ort_plugin_runner_c").is_file())

            ort_cpp_bin = ort_mk_dir / "ort_runner"
            if ort_cpp_bin.is_file():
                pm_onnx = work / "ort_cpp_multi.onnx"
                pm_in = work / "ort_cpp_multi_in.bin"
                pm_ref = work / "ort_cpp_multi_ref.bin"
                pm_compat = onnx.ModelProto()
                pm_compat.CopyFrom(part_multi)
                for _op in pm_compat.opset_import:
                    if _op.domain in ("", "ai.onnx") and _op.version > 21:
                        _op.version = 21
                pm_compat.ir_version = min(int(pm_compat.ir_version), 10)
                onnx.save(pm_compat, str(pm_onnx))
                pm_in.write_bytes(np.ascontiguousarray(x4_fp_test, dtype=np.float32).tobytes())
                pm_ref_bytes = np.ascontiguousarray(
                    _emulate_partitioned_model_reference(part_multi, {"X": x4_fp_test}, cfg_cnn)[0],
                    dtype=np.float32,
                )
                pm_ref.write_bytes(pm_ref_bytes.tobytes())
                cpp_run = subprocess.run(
                    [
                        str(ort_cpp_bin),
                        "--model", str(pm_onnx),
                        "--plugin", str(ort_mk_dir / "liblitenpu_ort.so"),
                        "--input", str(pm_in),
                        "--ref", str(pm_ref),
                        "--disable-fusion",
                        "--tol", "0.0",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(
                    cpp_run.returncode,
                    0,
                    f"ort_runner execution failed (rc={cpp_run.returncode}):\n"
                    f"STDOUT:\n{cpp_run.stdout}\nSTDERR:\n{cpp_run.stderr}",
                )
                self.assertIn("PASS ORT_RUNNER", cpp_run.stdout)
                self.assertIn("max_abs_diff=0", cpp_run.stdout)
                self.assertNotIn("AddressSanitizer", cpp_run.stderr)
                self.assertNotIn("UndefinedBehaviorSanitizer", cpp_run.stderr)

            # Strict non-fallback on absent card URI (must NOT fall back to mock://)
            part_abs = partition_onnx_for_litenpu(
                mix_model,
                hw_config=cfg_cnn,
                fallback_policy="disabled",
                device_uri="npu://15",
            )
            sess_abs_opts = _ort.SessionOptions()
            sess_abs_opts.register_custom_ops_library(str(noasan_plugin))
            with self.assertRaises(Exception):
                sess_abs = _ort.InferenceSession(
                    part_abs.SerializeToString(),
                    sess_options=sess_abs_opts,
                    providers=["CPUExecutionProvider"],
                )
                sess_abs.run(["Y"], {"X": x_fp})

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
            env=_sanitizer_env({"LITENPU_ALLOW_MOCK_FALLBACK": "1"}),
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
        self.assertIn("PASS ExecuTorch exec", et_run.stdout)
        self.assertIn("layers=2 hw=2 cpu=0", et_run.stdout)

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
                "LITENPU_ENABLE_MOCK_BACKEND=1",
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
            if sym_type == "A" and sym_name in ("LITENPU_1.0", "LITENPU_1.1"):
                continue
            if sym_name.endswith("@@LITENPU_1.0"):
                base_sym = sym_name[: -len("@@LITENPU_1.0")]
            elif sym_name.endswith("@@LITENPU_1.1"):
                base_sym = sym_name[: -len("@@LITENPU_1.1")]
            else:
                self.fail(
                    f"Unexpected unversioned/foreign symbol exported in liblitenpu.so: {raw_line}"
                )
            # `litenpu_bo_subview` is an intentional public ABI v1.1 symbol (Stage 1);
            # keep `forbidden_re` strict for every other symbol.
            if not (sym_name.endswith("@@LITENPU_1.1") and base_sym == "litenpu_bo_subview"):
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
        cfg_full = HardwareConfig(features="FULL", onchip_arena_bytes=65536)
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

#define PUB_BATCH_ITEMS 4u
#define PUB_STATS_SENTINEL 0xAAu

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
    litenpu_bo_t *in_bos[PUB_BATCH_ITEMS] = {NULL};
    litenpu_bo_t *out_bos[PUB_BATCH_ITEMS] = {NULL};
    litenpu_tensor_view_t in_views[PUB_BATCH_ITEMS];
    litenpu_tensor_view_t out_views[PUB_BATCH_ITEMS];
    litenpu_batch_item_t items[PUB_BATCH_ITEMS];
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
    if (in_sz != (size_t)PUB_BATCH_ITEMS * (size_t)in_info.byte_size ||
        ref_sz != (size_t)PUB_BATCH_ITEMS * (size_t)out_info.byte_size) {
        fprintf(stderr, "FAIL: batch size mismatch\n");
        goto done;
    }

    litenpu_session_cfg_init_default(&scfg);
    if (litenpu_session_create(model, &scfg, &sess) != LITENPU_OK || !sess) {
        fprintf(stderr, "FAIL: litenpu_session_create\n");
        goto done;
    }

    for (i = 0u; i < PUB_BATCH_ITEMS; ++i) {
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

    memset(&stats, (int)PUB_STATS_SENTINEL, sizeof(stats));
    rc = litenpu_session_run_batch(sess, items, PUB_BATCH_ITEMS, 0u, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL: session_run_batch rc=%d (%s)\n",
                rc, litenpu_session_last_error(sess));
        goto done;
    }
    if (litenpu_session_last_error(sess)[0] != '\0') {
        fprintf(stderr, "FAIL: session_run_batch last_error not cleared (%s)\n",
                litenpu_session_last_error(sess));
        goto done;
    }
    if (stats.total_layers != minfo.num_layers ||
        stats.hw_layers + stats.cpu_fallback_layers > stats.total_layers ||
        stats.logical_ops == 0ULL || stats.padded_ops == 0ULL) {
        fprintf(stderr, "FAIL: session_run_batch stats total=%u hw=%u cpu=%u\n",
                stats.total_layers, stats.hw_layers, stats.cpu_fallback_layers);
        goto done;
    }

    for (i = 0u; i < PUB_BATCH_ITEMS; ++i) {
        const uint8_t *got = (const uint8_t *)litenpu_bo_host_ptr(out_bos[i]);
        const uint8_t *ref = ref_all + (size_t)i * (size_t)out_info.byte_size;
        if (memcmp(got, ref, out_info.byte_size) != 0) {
            fprintf(stderr, "FAIL: batch item %u output mismatch\n", i);
            goto done;
        }
    }

    memset(&stats, (int)PUB_STATS_SENTINEL, sizeof(stats));
    if (litenpu_session_run_batch(sess, items, PUB_BATCH_ITEMS,
                                  LITENPU_BATCH_FLAG_SPREAD, &stats) !=
            LITENPU_ERR_UNSUPPORTED_OP ||
        strstr(litenpu_session_last_error(sess), "SPREAD") == NULL) {
        fprintf(stderr, "FAIL: session_run_batch SPREAD reject not preserved\n");
        goto done;
    }
    if (litenpu_session_run_batch(sess, items, 0u, 0u, &stats) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: session_run_batch zero-item reject not preserved\n");
        goto done;
    }

    printf("PASS PUBLIC_C11_ABI batch=%u layers=%u exec_0ulp\n",
           PUB_BATCH_ITEMS, minfo.num_layers);
    rc = 0;

done:
    for (i = 0u; i < PUB_BATCH_ITEMS; ++i) {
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
        self.assertIn("exec_0ulp", pub_run.stdout)

        # 2b. Public-header-only static link against `liblitenpu.a` auto-registers backends
        # without any internal header or explicit platform init call.
        static_work = work / "pub_static"
        static_work.mkdir(parents=True, exist_ok=True)
        static_c = static_work / "public_static_probe.c"
        static_bin = static_work / "public_static_probe"
        static_c.write_text(
            r"""
#include <stdint.h>
#include <stdio.h>
#include "litenpu.h"

int main(void)
{
    litenpu_device_t *dev = NULL;
    if (litenpu_open_uri("npu://99", NULL, &dev) != LITENPU_ERR_INVALID_ARG || dev != NULL) {
        fprintf(stderr, "FAIL static npu auto-register\n");
        return 1;
    }
    if (litenpu_open("mock://", NULL, &dev) != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "FAIL static mock auto-register\n");
        return 2;
    }
    if (litenpu_get_num_cores(dev) == 0u) {
        litenpu_close(dev);
        return 3;
    }
    litenpu_close(dev);
    printf("PASS PUBLIC_STATIC_AUTO_REG\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        static_compile = subprocess.run(
            [
                cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{inc_dir}", str(static_c), str(so_out / "liblitenpu.a"),
                "-pthread", "-lm", "-o", str(static_bin),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(
            static_compile.returncode, 0,
            f"Public C11 static-link compile failed:\n{static_compile.stderr}",
        )
        static_run = subprocess.run(
            [str(static_bin)], env=_tool_env(), capture_output=True, text=True,
            timeout=30, check=False,
        )
        self.assertEqual(
            static_run.returncode, 0,
            f"Public C11 static-link run failed:\n{static_run.stdout}\n{static_run.stderr}",
        )
        self.assertIn("PASS PUBLIC_STATIC_AUTO_REG", static_run.stdout)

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
    size_t sz_io_info, off_io_dir, off_io_off, off_io_scale, off_io_shape, off_io_name, off_io_layout;
    size_t sz_model_info, off_mi_layers, off_mi_feat, off_mi_arena, off_mi_onchip, off_mi_nin, off_mi_nout;
    size_t sz_sess_cfg, off_sc_ovr, off_sc_pol, off_sc_core, off_sc_tmo, off_sc_ts, off_sc_cache, off_sc_arena, off_sc_stg;
    size_t sz_tview, off_tv_data, off_tv_hw0, off_tv_bo, off_tv_booff, off_tv_dt, off_tv_layout, off_tv_ndim, off_tv_shape, off_tv_str, off_tv_scale, off_tv_zp;
    size_t sz_async, off_ah_id;
    size_t sz_batch_item, off_bi_ins, off_bi_nin, off_bi_outs, off_bi_nout;
    size_t sz_run_stats, off_rs_us, off_rs_hw, off_rs_stl, off_rs_log, off_rs_pad, off_rs_tot, off_rs_hwl, off_rs_cpu, off_rs_gops;
    int enum_bo_raw, enum_bo_weights, enum_bo_scratch, enum_bo_input, enum_bo_output;
    int enum_fb_auto, enum_fb_disabled, enum_fb_force;
    int enum_dt_int8, enum_dt_uint8, enum_dt_int16, enum_dt_int32, enum_dt_int4, enum_dt_uint4, enum_dt_fp16, enum_dt_bf16, enum_dt_fp32;
    int enum_iodir_input, enum_iodir_output, enum_iodir_state;
    size_t flag_iolayout_raw, flag_iolayout_nchw, flag_iolayout_ncl, flag_iolayout_nhwc, flag_iolayout_logical;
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
    o->off_io_layout  = offsetof(litenpu_io_info_t, layout);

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
    o->off_tv_layout  = offsetof(litenpu_tensor_view_t, layout);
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
    o->flag_iolayout_raw     = (size_t)LITENPU_IO_LAYOUT_RAW;
    o->flag_iolayout_nchw    = (size_t)LITENPU_IO_LAYOUT_NCHW;
    o->flag_iolayout_ncl     = (size_t)LITENPU_IO_LAYOUT_NCL;
    o->flag_iolayout_nhwc    = (size_t)LITENPU_IO_LAYOUT_NHWC;
    o->flag_iolayout_logical = (size_t)LITENPU_IO_LAYOUT_LOGICAL;
    o->flag_sync_to_dev      = (unsigned int)LITENPU_SYNC_TO_DEV;
    o->flag_sync_from_dev    = (unsigned int)LITENPU_SYNC_FROM_DEV;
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
    o->off_io_layout  = offsetof(litenpu_io_info_t, layout);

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
    o->off_tv_layout  = offsetof(litenpu_tensor_view_t, layout);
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
    o->flag_iolayout_raw     = (size_t)LITENPU_IO_LAYOUT_RAW;
    o->flag_iolayout_nchw    = (size_t)LITENPU_IO_LAYOUT_NCHW;
    o->flag_iolayout_ncl     = (size_t)LITENPU_IO_LAYOUT_NCL;
    o->flag_iolayout_nhwc    = (size_t)LITENPU_IO_LAYOUT_NHWC;
    o->flag_iolayout_logical = (size_t)LITENPU_IO_LAYOUT_LOGICAL;
    o->flag_sync_to_dev      = (unsigned int)LITENPU_SYNC_TO_DEV;
    o->flag_sync_from_dev    = (unsigned int)LITENPU_SYNC_FROM_DEV;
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
    if (pub_l.sz_io_info != 64u || pub_l.off_io_layout != 61u) {
        fprintf(stderr, "FAIL: unexpected litenpu_io_info_t layout size=%zu layout_off=%zu\n",
                pub_l.sz_io_info, pub_l.off_io_layout);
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
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")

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
            ("off_io_layout",     "offsetof(litenpu_io_info_t, layout)",                  "offsetof(litenpu_io_info_t, layout)"),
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
            ("off_tv_layout",     "offsetof(litenpu_tensor_view_t, layout)",              "offsetof(litenpu_tensor_view_t, layout)"),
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
            ("iolayout_raw",      "LITENPU_IO_LAYOUT_RAW",                   "LITENPU_IO_LAYOUT_RAW"),
            ("iolayout_nchw",     "LITENPU_IO_LAYOUT_NCHW",                  "LITENPU_IO_LAYOUT_NCHW"),
            ("iolayout_ncl",      "LITENPU_IO_LAYOUT_NCL",                   "LITENPU_IO_LAYOUT_NCL"),
            ("iolayout_nhwc",     "LITENPU_IO_LAYOUT_NHWC",                  "LITENPU_IO_LAYOUT_NHWC"),
            ("iolayout_logical",  "LITENPU_IO_LAYOUT_LOGICAL",               "LITENPU_IO_LAYOUT_LOGICAL"),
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

    def test_05b_public_hw_info_and_internal_caps(self) -> None:
        """Public `litenpu_hw_info_t`/APIs + internal `litenpu_core_caps_t` INFO fields on mock."""
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc, "Host C compiler (CC / gcc) required")
        work = self._work_root / "t5b_hw_info"
        work.mkdir(parents=True, exist_ok=True)
        out_dir = work / "driver_mock"
        mk = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"),
                f"OUT_DIR={out_dir}", f"CC={cc}",
                "LITENPU_ENABLE_MOCK_BACKEND=1", "all", f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT), env=_tool_env(), capture_output=True, text=True,
            timeout=180, check=False,
        )
        self.assertEqual(mk.returncode, 0, f"mock driver build failed:\n{mk.stdout}\n{mk.stderr}")
        lib_a = out_dir / "liblitenpu.a"
        self.assertTrue(lib_a.is_file())

        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        for sym in ("litenpu_get_hw_info", "litenpu_monitor_get_hw_info"):
            self.assertRegex(map_text, rf"(?m)^\s*{sym};\s*$")

        pub_src = work / "public_hw_info_probe.c"
        pub_bin = work / "public_hw_info_probe"
        pub_src.write_text(
            r"""
#include <stdio.h>
#include <string.h>
#include "litenpu.h"

typedef char chk_hw_info_size[(sizeof(litenpu_hw_info_t) == 176u) ? 1 : -1];
typedef char chk_dev_info_size[(sizeof(litenpu_device_info_t) == 112u) ? 1 : -1];
typedef char chk_mon_info_size[(sizeof(litenpu_monitor_info_t) == 168u) ? 1 : -1];

int main(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hi;
    litenpu_device_info_t di;
    int rc;

    if (litenpu_get_hw_info(NULL, &hi) != LITENPU_ERR_NULL_PTR) return 1;
    rc = litenpu_open("mock://", NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) return 2;
    if (litenpu_get_hw_info(dev, NULL) != LITENPU_ERR_NULL_PTR) return 3;
    memset(&hi, 0xAA, sizeof(hi));
    rc = litenpu_get_hw_info(dev, &hi);
    if (rc != LITENPU_OK) return 4;
    if (hi.abi_version != LITENPU_HW_INFO_ABI_VERSION ||
        hi.struct_size != (uint32_t)sizeof(hi)) return 5;
    if (hi.info_flags != (LITENPU_HW_INFO_FLAG_CLOCKS_VALID |
                          LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY |
                          LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID)) return 6;
    if (hi.npu_clk_hz != 100000000ULL || hi.sys_clk_hz != 100000000ULL ||
        hi.hw_config_id != 0x4C4E5055u) return 7;
    if (hi.num_cores == 0u || hi.hw_abi_version != 3u ||
        hi.tile_m == 0u || hi.simd_k == 0u || hi.vram_bytes == 0ULL ||
        hi.onchip_per_core_bytes == 0ULL || hi.onchip_total_bytes == 0ULL ||
        hi.mem_total_bytes == 0ULL || hi.cmdq_fifo_depth == 0u ||
        hi.max_ring_order == 0u) return 8;
    if (litenpu_get_device_info(dev, &di) != LITENPU_OK || di.num_cores != hi.num_cores) return 9;
    litenpu_close(dev);
    dev = NULL;

    rc = litenpu_open("mock://?legacy_info=1", NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) return 10;
    memset(&hi, 0xAA, sizeof(hi));
    if (litenpu_get_hw_info(dev, &hi) != LITENPU_OK) return 11;
    if (hi.info_flags != 0u || hi.npu_clk_hz != 0ULL ||
        hi.sys_clk_hz != 0ULL || hi.hw_config_id != 0u) return 12;
    if (hi.num_cores == 0u || hi.tile_m == 0u || hi.vram_bytes == 0ULL) return 13;
    litenpu_close(dev);
    printf("PASS PUBLIC_HW_INFO\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
             f"-I{get_driver_include_dir()}", str(pub_src), str(lib_a),
             "-pthread", "-lm", "-o", str(pub_bin)],
            cwd=str(_REPO_ROOT), env=_tool_env(), capture_output=True, text=True,
            timeout=60, check=False,
        )
        self.assertEqual(comp.returncode, 0, f"public hw_info probe compile failed:\n{comp.stderr}")
        run = subprocess.run([str(pub_bin)], cwd=str(_REPO_ROOT), env=_tool_env(),
                             capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(run.returncode, 0, f"public hw_info probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PUBLIC_HW_INFO", run.stdout)

        int_src = work / "internal_caps_probe.c"
        int_bin = work / "internal_caps_probe"
        int_src.write_text(
            r"""
#include <stdio.h>
#include <string.h>
#include "litenpu_internal.h"

int main(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_core_caps_t caps;
    litenpu_hw_info_t hi;
    int rc;

    rc = litenpu_open("mock://?info_flags=0xf&npu_clk_hz=150000000&sys_clk_hz=200000000&hw_config_id=0x12345678",
                      NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) return 1;
    memset(&caps, 0, sizeof(caps));
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) return 2;
    if (caps.info_flags != 0xFu || caps.npu_clk_hz != 150000000ULL ||
        caps.sys_clk_hz != 200000000ULL || caps.hw_config_id != 0x12345678u) return 3;
    if (litenpu_get_hw_info(dev, &hi) != LITENPU_OK) return 4;
    if (hi.info_flags != 0xFu || hi.npu_clk_hz != 150000000ULL ||
        hi.sys_clk_hz != 200000000ULL || hi.hw_config_id != 0x12345678u) return 5;
    litenpu_close(dev);
    dev = NULL;

    rc = litenpu_open("mock://?legacy_info=1", NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) return 6;
    memset(&caps, 0, sizeof(caps));
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) return 7;
    if (caps.info_flags != 0u || caps.npu_clk_hz != 0ULL ||
        caps.sys_clk_hz != 0ULL || caps.hw_config_id != 0u) return 8;
    if (dev->ops == NULL || dev->ops->reg_read32 == NULL) return 9;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_HW_INFO) != 0u) return 10;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_NPU_CLK_HZ) != 0u) return 11;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_SYS_CLK_HZ) != 0u) return 12;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_HW_CONFIG_ID) != 0u) return 13;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_TOTAL_BUSY_CYCLES_LO) != 0u) return 14;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_TOTAL_BUSY_CYCLES_HI) != 0u) return 15;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_TOTAL_STALL_CYCLES_LO) != 0u) return 16;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_TOTAL_STALL_CYCLES_HI) != 0u) return 17;
    litenpu_close(dev);
    dev = NULL;

    /* INFO ABI v1 with info_flags=0 must report zero clocks/config and zero telemetry CSRs. */
    rc = litenpu_open("mock://?info_flags=0&npu_clk_hz=150000000&sys_clk_hz=200000000&hw_config_id=0x12345678",
                      NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) return 18;
    memset(&caps, 0, sizeof(caps));
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) return 19;
    if (caps.info_flags != 0u || caps.npu_clk_hz != 0ULL ||
        caps.sys_clk_hz != 0ULL || caps.hw_config_id != 0u) return 20;
    if (litenpu_get_hw_info(dev, &hi) != LITENPU_OK) return 21;
    if (hi.info_flags != 0u || hi.npu_clk_hz != 0ULL ||
        hi.sys_clk_hz != 0ULL || hi.hw_config_id != 0u) return 22;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_NPU_CLK_HZ) != 0u) return 23;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_SYS_CLK_HZ) != 0u) return 24;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_INFO_HW_CONFIG_ID) != 0u) return 25;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_TOTAL_BUSY_CYCLES_LO) != 0u) return 26;
    if (dev->ops->reg_read32(dev->bctx, 0u, LITENPU_REG_TOTAL_STALL_CYCLES_HI) != 0u) return 27;
    litenpu_close(dev);
    printf("PASS INTERNAL_CAPS\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
             f"-I{get_driver_include_dir()}", f"-I{get_driver_internal_include_dir()}",
             f"-I{get_driver_common_dir()}", str(int_src), str(lib_a),
             "-pthread", "-lm", "-o", str(int_bin)],
            cwd=str(_REPO_ROOT), env=_tool_env(), capture_output=True, text=True,
            timeout=60, check=False,
        )
        self.assertEqual(comp.returncode, 0, f"internal caps probe compile failed:\n{comp.stderr}")
        run = subprocess.run([str(int_bin)], cwd=str(_REPO_ROOT), env=_tool_env(),
                             capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(run.returncode, 0, f"internal caps probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS INTERNAL_CAPS", run.stdout)

    def test_05_backend_npu_dev_uri_and_no_sync_asan_ubsan(self) -> None:
        """Verify canonical npu://N URI parsing, removed `npu_dev://` alias rejection, /dev/npu0 fallback, and NPU_BIND_NO_SYNC on VRAM."""
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc, "Host C compiler (CC / gcc) required")

        work = self._work_root / "t7_backend_npu_dev"
        work.mkdir(parents=True, exist_ok=True)
        harness_c = work / "test_npu_dev_unit.c"
        bin_path = work / "test_npu_dev_unit"

        harness_c.write_text(
            r"""
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

static char     g_last_opened_path[256];
static char     g_open_history[4][256];
static int      g_open_history_n = 0;
static const char *g_allow_path = "/dev/npu";
static uint8_t  g_mock_device_local = 0u;
static uint32_t g_next_bo_handle = 1u;

/* Include UAPI and internal headers first so struct field names (ops->open/close) are parsed before syscall macros. */
#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

static struct npu_space_binding g_cap_binds[8];
static struct npu_space_binding g_cap_batch_binds[8];
static uint32_t g_cap_nbinds = 0u;
static uint32_t g_cap_batch_nbinds = 0u;
static struct npu_ioc_graph_create_v2 g_last_graph_v2;
static uint8_t g_last_graph_v2_descs[8 * 64];
static struct npu_graph_reloc_v2 g_last_graph_v2_relocs[16];
static uint32_t g_last_graph_v2_num_descs = 0u;
static uint32_t g_last_graph_v2_num_relocs = 0u;

static int mock_open(const char *path, int flags, ...)
{
    (void)flags;
    snprintf(g_last_opened_path, sizeof(g_last_opened_path), "%s", path);
    if (g_open_history_n < 4) {
        snprintf(g_open_history[g_open_history_n++], sizeof(g_open_history[0]), "%s", path);
    }
    if (g_allow_path != NULL && strcmp(path, g_allow_path) == 0) {
        return 700;
    }
    errno = ENOENT;
    return -1;
}

static int mock_close(int fd)
{
    (void)fd;
    return 0;
}

static int mock_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    void *arg;
    (void)fd;
    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);

    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *info = (struct npu_ioc_device_info *)arg;
        memset(info, 0, sizeof(*info));
        info->abi_version         = NPU_UAPI_ABI_VERSION;
        info->drv_version         = 0x00040000u;
        info->hw_abi_version      = 3u;
        info->num_cores           = 1u;
        info->tile_m              = 16u;
        info->tile_n              = 16u;
        info->tile_k              = 16u;
        info->simd_k              = 8u;
        info->lanes_n             = 8u;
        info->dma_bytes           = 16u;
        info->feature_mask        = 0xFu;
        info->feature_mask_any    = 0xFu;
        info->dtype_mask          = 0x76u;
        info->mem_is_device_local = g_mock_device_local;
        info->phys_addr_bits      = 48u;
        info->mem_total_bytes     = 0x1000000ULL;
        info->mem_free_bytes      = 0x1000000ULL;
        info->onchip_total_bytes  = 65536ULL;
        snprintf(info->name, sizeof(info->name), "mock-npu");
        return 0;
    }
    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *c = (struct npu_ioc_bo_create *)arg;
        c->handle = g_next_bo_handle++;
        return 0;
    }
    if (req == NPU_IOC_BO_DESTROY) {
        return 0;
    }
    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        m->mmap_offset = ((uint64_t)m->handle) << 12;
        m->size        = 4096ULL;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_CREATE) {
        struct npu_ioc_graph_create *g = (struct npu_ioc_graph_create *)arg;
        g->graph_handle    = 1u;
        g->used_space_mask = 0u;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_CREATE_V2) {
        struct npu_ioc_graph_create_v2 *g = (struct npu_ioc_graph_create_v2 *)arg;
        assert(g->abi_version == NPU_UAPI_ABI_VERSION);
        assert(g->struct_size == sizeof(*g));
        assert(g->flags == 0u && g->reserved0 == 0u && g->reserved1 == 0u);
        assert(g->num_descs > 0u && g->num_descs <= 8u);
        assert(g->num_relocs <= 16u);
        assert((g->num_relocs == 0u) == (g->relocs_ptr == 0ULL));
        memset(&g_last_graph_v2, 0, sizeof(g_last_graph_v2));
        g_last_graph_v2 = *g;
        g_last_graph_v2_num_descs = g->num_descs;
        g_last_graph_v2_num_relocs = g->num_relocs;
        memset(g_last_graph_v2_descs, 0, sizeof(g_last_graph_v2_descs));
        memset(g_last_graph_v2_relocs, 0, sizeof(g_last_graph_v2_relocs));
        memcpy(g_last_graph_v2_descs, (const void *)(uintptr_t)g->descs_ptr,
               (size_t)g->num_descs * 64u);
        if (g->num_relocs > 0u) {
            memcpy(g_last_graph_v2_relocs, (const void *)(uintptr_t)g->relocs_ptr,
                   (size_t)g->num_relocs * sizeof(g_last_graph_v2_relocs[0]));
        }
        g->graph_handle    = 1u;
        g->used_space_mask = 0u;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_DESTROY) {
        return 0;
    }
    if (req == NPU_IOC_SUBMIT) {
        struct npu_ioc_submit *s = (struct npu_ioc_submit *)arg;
        g_cap_nbinds = s->num_bindings;
        assert(g_cap_nbinds <= 8u);
        if (g_cap_nbinds > 0u) {
            memcpy(g_cap_binds, (const void *)(uintptr_t)s->bindings_ptr,
                   (size_t)g_cap_nbinds * sizeof(g_cap_binds[0]));
        }
        s->fence_id = 1u;
        return 0;
    }
    if (req == NPU_IOC_SUBMIT_BATCH) {
        struct npu_ioc_submit_batch *b = (struct npu_ioc_submit_batch *)arg;
        const struct npu_ioc_submit *subs = (const struct npu_ioc_submit *)(uintptr_t)b->submits_ptr;
        assert(b->num_submits == 1u);
        g_cap_batch_nbinds = subs[0].num_bindings;
        assert(g_cap_batch_nbinds <= 8u);
        if (g_cap_batch_nbinds > 0u) {
            memcpy(g_cap_batch_binds, (const void *)(uintptr_t)subs[0].bindings_ptr,
                   (size_t)g_cap_batch_nbinds * sizeof(g_cap_batch_binds[0]));
        }
        b->group_fence = 2u;
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        errno = ENOTTY;
        return -1;
    }
    errno = EINVAL;
    return -1;
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    return calloc(1u, length ? length : 1u);
}

static int mock_munmap(void *addr, size_t length)
{
    (void)length;
    free(addr);
    return 0;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
    (void)fds; (void)nfds; (void)timeout;
    return 0;
}

#define open   mock_open
#define close  mock_close
#define ioctl  mock_ioctl
#define mmap   mock_mmap
#define munmap mock_munmap
#define poll   mock_poll

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef poll

static void check_submit_flags(const char *uri, uint8_t device_local, bool expect_no_sync)
{
    (void)expect_no_sync;
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_kernel_backend_ops_t *kops = litenpu_npu_dev_match_kernel_ops(ops);
    void *bctx = NULL;
    litenpu_dev_addr_t da_w = 0, da_a = 0, da_in = 0, da_out = 0;
    void *hp_w = NULL, *hp_a = NULL, *hp_in = NULL, *hp_out = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t cg;
    litenpu_binding_table_t bt;
    litenpu_fence_t fence;
    uint32_t ghandle = 0u;
    const void *bt_arr[1];
    uint32_t gh_arr[1];
    uint32_t i;

    g_mock_device_local = device_local;
    assert(ops->open(uri, NULL, &bctx) == LITENPU_OK && bctx != NULL);

    assert(ops->mem_alloc64(bctx, 4096ULL, 64ULL, &da_w, &hp_w) == LITENPU_OK);
    assert(ops->mem_alloc64(bctx, 4096ULL, 64ULL, &da_a, &hp_a) == LITENPU_OK);
    assert(ops->mem_alloc64(bctx, 4096ULL, 64ULL, &da_in, &hp_in) == LITENPU_OK);
    assert(ops->mem_alloc64(bctx, 4096ULL, 64ULL, &da_out, &hp_out) == LITENPU_OK);

    memset(&desc, 0, sizeof(desc));
    memset(&cg, 0, sizeof(cg));
    cg.descs     = &desc;
    cg.num_descs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_OK && ghandle != 0u);

    litenpu_binding_init(&bt);
    litenpu_binding_set_addr(&bt, NPU_SPACE_WEIGHTS, da_w);
    litenpu_binding_set_addr(&bt, NPU_SPACE_ARENA, da_a);
    litenpu_binding_set_addr(&bt, NPU_SPACE_INPUT, da_in);
    litenpu_binding_set_addr(&bt, NPU_SPACE_OUTPUT, da_out);

    g_cap_nbinds = 0u;
    assert(kops->submit_graph_ext(bctx, ghandle, &bt, NULL, &fence) == LITENPU_OK);
    assert(g_cap_nbinds == 4u);
    for (i = 0u; i < g_cap_nbinds; ++i) {
        /* P7.S1: backend forwards BO identity/offset only; kernel derives
         * READ/WRITE/NO_SYNC from validated descriptor access. */
        assert(g_cap_binds[i].flags == 0u);
    }

    gh_arr[0] = ghandle;
    bt_arr[0] = &bt;
    g_cap_batch_nbinds = 0u;
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) == LITENPU_OK);
    assert(g_cap_batch_nbinds == 4u);
    for (i = 0u; i < g_cap_batch_nbinds; ++i) {
        assert(g_cap_batch_binds[i].flags == 0u);
    }

    kops->graph_destroy(bctx, ghandle);
    ops->mem_free64(bctx, da_w, hp_w, 4096ULL);
    ops->mem_free64(bctx, da_a, hp_a, 4096ULL);
    ops->mem_free64(bctx, da_in, hp_in, 4096ULL);
    ops->mem_free64(bctx, da_out, hp_out, 4096ULL);
    ops->close(bctx);
}

static void check_onchip_and_token_bindings(const char *uri)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_kernel_backend_ops_t *kops = litenpu_npu_dev_match_kernel_ops(ops);
    void *bctx = NULL;
    litenpu_dev_addr_t da_w = 0, da_a = 0, da_in = 0, da_out = 0;
    void *hp_w = NULL, *hp_a = NULL, *hp_in = NULL, *hp_out = NULL;
    uint64_t tok_w, tok_a, tok_in, tok_out;
    uint32_t h_w, h_a, h_in, h_out;
    litenpu_bo_t onchip_bo;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t cg;
    litenpu_binding_table_t bt;
    litenpu_fence_t fence;
    uint32_t ghandle = 0u;
    const void *bt_arr[1];
    uint32_t gh_arr[1];
    uint32_t i;
    uint32_t seen_mask = 0u;

    assert(ops->open(uri, NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(ops->mem_alloc64(bctx, 1024ULL, 64ULL, &da_w, &hp_w) == LITENPU_OK);
    assert(ops->mem_alloc64(bctx, 1024ULL, 64ULL, &da_a, &hp_a) == LITENPU_OK);
    assert(ops->mem_alloc64(bctx, 1024ULL, 64ULL, &da_in, &hp_in) == LITENPU_OK);
    assert(ops->mem_alloc64(bctx, 1024ULL, 64ULL, &da_out, &hp_out) == LITENPU_OK);
    tok_w   = da_w;
    tok_a   = da_a;
    tok_in  = da_in;
    /* Non-zero 64B-aligned subview offset inside the encoded BO token. */
    tok_out = da_out + 0x40ULL;
    h_w   = (uint32_t)(tok_w >> 36);
    h_a   = (uint32_t)(tok_a >> 36);
    h_in  = (uint32_t)(tok_in >> 36);
    h_out = (uint32_t)(tok_out >> 36);

    memset(&desc, 0, sizeof(desc));
    memset(&cg, 0, sizeof(cg));
    cg.descs     = &desc;
    cg.num_descs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_OK && ghandle != 0u);

    memset(&onchip_bo, 0, sizeof(onchip_bo));
    onchip_bo.in_use     = 1u;
    onchip_bo.generation = 3u;
    onchip_bo.space_id   = (uint8_t)LP_HWD_SPACE_ONCHIP;
    onchip_bo.partition  = (uint8_t)LITENPU_BO_ONCHIP;
    onchip_bo.onchip_state = (uint8_t)LITENPU_ONCHIP_STATE_ACTIVE;

    litenpu_binding_init(&bt);
    assert(litenpu_binding_set_addr(&bt, NPU_SPACE_WEIGHTS, tok_w) == LITENPU_OK);
    assert(litenpu_binding_set_addr(&bt, NPU_SPACE_ARENA, tok_a) == LITENPU_OK);
    assert(litenpu_binding_set_addr(&bt, NPU_SPACE_INPUT, tok_in) == LITENPU_OK);
    assert(litenpu_binding_set_addr(&bt, NPU_SPACE_OUTPUT, tok_out) == LITENPU_OK);
    assert(litenpu_binding_set_bo(&bt, (uint8_t)LP_HWD_SPACE_ONCHIP, &onchip_bo) == LITENPU_OK);
    assert((bt.valid_mask & (uint8_t)(1u << (uint32_t)LP_HWD_SPACE_ONCHIP)) != 0u);
    assert(bt.bo_refs[LP_HWD_SPACE_ONCHIP] == &onchip_bo);

    g_cap_nbinds = 0u;
    memset(g_cap_binds, 0, sizeof(g_cap_binds));
    assert(kops->submit_graph_ext(bctx, ghandle, &bt, NULL, &fence) == LITENPU_OK);
    /* Space 7 is userspace-managed ONCHIP and must not be packed into UAPI bindings. */
    assert(g_cap_nbinds == 4u);
    for (i = 0u; i < g_cap_nbinds; ++i) {
        const struct npu_space_binding *b = &g_cap_binds[i];
        assert(b->space_id >= NPU_SPACE_WEIGHTS && b->space_id <= NPU_SPACE_LUT);
        seen_mask |= (1u << b->space_id);
        if (b->space_id == NPU_SPACE_WEIGHTS) {
            assert(b->bo_handle == h_w && b->offset == (tok_w & ((1ULL << 36) - 1ULL)));
        } else if (b->space_id == NPU_SPACE_ARENA) {
            assert(b->bo_handle == h_a && b->offset == 0ULL);
        } else if (b->space_id == NPU_SPACE_INPUT) {
            assert(b->bo_handle == h_in && b->offset == 0ULL);
        } else if (b->space_id == NPU_SPACE_OUTPUT) {
            assert(b->bo_handle == h_out && b->offset == 0x40ULL);
        }
    }
    assert(seen_mask == ((1u << NPU_SPACE_WEIGHTS) | (1u << NPU_SPACE_ARENA) |
                         (1u << NPU_SPACE_INPUT) | (1u << NPU_SPACE_OUTPUT)));

    gh_arr[0] = ghandle;
    bt_arr[0] = &bt;
    g_cap_batch_nbinds = 0u;
    memset(g_cap_batch_binds, 0, sizeof(g_cap_batch_binds));
    assert(kops->submit_batch_ext(bctx, gh_arr, bt_arr, 1u, 0u, &fence) == LITENPU_OK);
    assert(g_cap_batch_nbinds == 4u);
    for (i = 0u; i < g_cap_batch_nbinds; ++i) {
        assert(g_cap_batch_binds[i].space_id != (uint32_t)LP_HWD_SPACE_ONCHIP);
        if (g_cap_batch_binds[i].space_id == NPU_SPACE_OUTPUT) {
            assert(g_cap_batch_binds[i].bo_handle == h_out &&
                   g_cap_batch_binds[i].offset == 0x40ULL);
        }
    }

    kops->graph_destroy(bctx, ghandle);
    ops->mem_free64(bctx, da_w, hp_w, 1024ULL);
    ops->mem_free64(bctx, da_a, hp_a, 1024ULL);
    ops->mem_free64(bctx, da_in, hp_in, 1024ULL);
    ops->mem_free64(bctx, da_out, hp_out, 1024ULL);
    ops->close(bctx);
}

static void check_graph_create_v2_translation(const char *uri)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    const litenpu_kernel_backend_ops_t *kops = litenpu_npu_dev_match_kernel_ops(ops);
    void *bctx = NULL;
    litenpu_hw_tile_desc_t descs[3];
    litenpu_cmd_graph_t cg;
    litenpu_graph_reloc_t crel;
    lp_reloc_binding_reloc_t urels[4];
    lp_reloc_binding_reloc_t bad_rel;
    uint32_t words[16];
    uint32_t ghandle = 0u;
    const uint64_t token = (0x1234ULL << 36) | 0x40ULL;

    assert(ops->open(uri, NULL, &bctx) == LITENPU_OK && bctx != NULL);

    /* 1. Base-reg TILE-only package (zero relocs) passes through unchanged on v2. */
    memset(descs, 0, sizeof(descs));
    memset(&cg, 0, sizeof(cg));
    cg.descs = descs;
    cg.num_descs = 1u;
    cg.required_features = 0x3u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_OK && ghandle != 0u);
    assert(g_last_graph_v2.abi_version == NPU_UAPI_ABI_VERSION);
    assert(g_last_graph_v2.struct_size == sizeof(g_last_graph_v2));
    assert(g_last_graph_v2.num_descs == 1u && g_last_graph_v2.num_relocs == 0u);
    assert(g_last_graph_v2.relocs_ptr == 0ULL);
    assert(g_last_graph_v2.required_features == 0x3u);
    assert(memcmp(g_last_graph_v2_descs, &descs[0], 64u) == 0);
    kops->graph_destroy(bctx, ghandle);

    /* 2. Canonical width64 OP_SET_BASE template + raw UAPI-layout reloc is
     * validated and forwarded verbatim (no runtime->v2 dialect translation). */
    memset(descs, 0, sizeof(descs));
    lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_ARENA, 0ULL, 0u);
    memcpy(&descs[0], words, sizeof(words));
    lp_hwd_desc_make_nop_fence(words, 0u);
    memcpy(&descs[1], words, sizeof(words));
    memset(urels, 0, sizeof(urels));
    urels[0].template_index = 0u;
    urels[0].field_offset = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
    urels[0].offset = 0x1000ULL;
    urels[0].width = (uint8_t)LP_RELOC_WIDTH_64;
    urels[0].kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    urels[0].space_id = (uint8_t)NPU_SPACE_ARENA;
    memset(&cg, 0, sizeof(cg));
    cg.descs = descs;
    cg.num_descs = 2u;
    cg.uapi_relocs = urels;
    cg.num_uapi_relocs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_OK && ghandle != 0u);
    assert(g_last_graph_v2.num_descs == 2u && g_last_graph_v2.num_relocs == 1u);
    assert(g_last_graph_v2.relocs_ptr != 0ULL);
    assert(memcmp(g_last_graph_v2_descs, descs, 2u * 64u) == 0);
    assert(g_last_graph_v2_relocs[0].template_index == 0u);
    assert(g_last_graph_v2_relocs[0].field_offset == LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET);
    assert(g_last_graph_v2_relocs[0].offset == 0x1000ULL);
    assert(g_last_graph_v2_relocs[0].width == (uint8_t)LP_RELOC_WIDTH_64);
    assert(g_last_graph_v2_relocs[0].kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET);
    assert(g_last_graph_v2_relocs[0].space_id == NPU_SPACE_ARENA);
    assert(g_last_graph_v2_relocs[0].flags == 0u);
    assert(g_last_graph_v2_relocs[0].reserved == 0u);
    kops->graph_destroy(bctx, ghandle);

    /* 3. Canonical width32 TILE field reloc forwarded verbatim. */
    memset(descs, 0, sizeof(descs));
    lp_hwd_words_zero(words);
    words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = lp_hwd_pack_addr_space_cfg(
        (uint8_t)NPU_SPACE_INPUT, (uint8_t)NPU_SPACE_WEIGHTS,
        (uint8_t)NPU_SPACE_AUX_KV, (uint8_t)NPU_SPACE_OUTPUT,
        (uint8_t)LP_HWD_SPACE_LUT, (uint8_t)LP_HWD_SPACE_LUT,
        0u, 0u, (uint8_t)LP_HWD_DESC_OPCODE_TILE);
    memcpy(&descs[0], words, sizeof(words));
    memset(urels, 0, sizeof(urels));
    urels[0].template_index = 0u;
    urels[0].field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
    urels[0].offset = 0x40ULL;
    urels[0].width = (uint8_t)LP_RELOC_WIDTH_32;
    urels[0].kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    urels[0].space_id = (uint8_t)NPU_SPACE_OUTPUT;
    memset(&cg, 0, sizeof(cg));
    cg.descs = descs;
    cg.num_descs = 1u;
    cg.uapi_relocs = urels;
    cg.num_uapi_relocs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_OK && ghandle != 0u);
    assert(g_last_graph_v2.num_descs == 1u && g_last_graph_v2.num_relocs == 1u);
    assert(g_last_graph_v2_relocs[0].template_index == 0u);
    assert(g_last_graph_v2_relocs[0].field_offset == LP_HWD_FIELD_OUT_BASE_OFFSET);
    assert(g_last_graph_v2_relocs[0].offset == 0x40ULL);
    assert(g_last_graph_v2_relocs[0].width == (uint8_t)LP_RELOC_WIDTH_32);
    assert(g_last_graph_v2_relocs[0].kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET);
    assert(g_last_graph_v2_relocs[0].space_id == NPU_SPACE_OUTPUT);
    kops->graph_destroy(bctx, ghandle);

    /* 4. Legacy runtime scheduler reloc dialect is rejected locally (never translated). */
    memset(descs, 0, sizeof(descs));
    lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_WEIGHTS, 0xDEADBEEF00000000ULL, 0u);
    memcpy(&descs[1], words, sizeof(words));
    memset(&crel, 0, sizeof(crel));
    crel.desc_index = 1u;
    crel.space_id = (uint8_t)NPU_SPACE_OUTPUT;
    crel.base_delta = 0x1000ULL;
    memset(&cg, 0, sizeof(cg));
    cg.descs = descs;
    cg.num_descs = 2u;
    cg.relocs = &crel;
    cg.num_relocs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_ERR_INVALID_ARG);

    /* 5. Invalid descriptors/relocs rejected locally by shared helper validation. */
    memset(&cg, 0, sizeof(cg));
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_ERR_INVALID_ARG);
    cg.descs = descs;
    cg.num_descs = 1u;
    cg.num_uapi_relocs = 1u;
    cg.uapi_relocs = NULL;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_ERR_INVALID_ARG);
    /* Non-zero OP_SET_BASE payload rejected by CHECK_SET_BASE_ZERO_PAYLOAD. */
    lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_ARENA, token, 0u);
    memcpy(&descs[0], words, sizeof(words));
    memset(urels, 0, sizeof(urels));
    urels[0].template_index = 0u;
    urels[0].field_offset = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
    urels[0].offset = 0u;
    urels[0].width = (uint8_t)LP_RELOC_WIDTH_64;
    urels[0].kind = (uint8_t)LP_RELOC_KIND_ABS_BASE;
    urels[0].space_id = (uint8_t)NPU_SPACE_ARENA;
    memset(&cg, 0, sizeof(cg));
    cg.descs = descs;
    cg.num_descs = 1u;
    cg.uapi_relocs = urels;
    cg.num_uapi_relocs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_ERR_INVALID_ARG);
    /* Non-zero reloc flags rejected locally. */
    lp_hwd_desc_make_set_base(words, (uint8_t)NPU_SPACE_ARENA, 0ULL, 0u);
    memcpy(&descs[0], words, sizeof(words));
    bad_rel = urels[0];
    bad_rel.flags = 1u;
    cg.uapi_relocs = &bad_rel;
    cg.num_uapi_relocs = 1u;
    assert(kops->graph_create(bctx, &cg, &ghandle) == LITENPU_ERR_INVALID_ARG);

    ops->close(bctx);
}

int main(void)
{
    char path_buf[64];
    char tiny_buf[9];
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    void *bctx = NULL;

    /* 1. URI parser: canonical npu:// only (`npu_dev://` alias rejected), query strip, explicit path, overflow guard */
    assert(npu_dev_parse_uri("npu://", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://1", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu1") == 0);
    assert(npu_dev_parse_uri("npu_dev://12?cores=1", path_buf, sizeof(path_buf)) == LITENPU_ERR_NOT_FOUND);
    assert(ops->open("npu_dev://0", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(npu_dev_parse_uri("npu:///dev/npu3?foo=1", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu3") == 0);
    assert(npu_dev_parse_uri("npu://1", tiny_buf, sizeof(tiny_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://99999999999999999999999999999999", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);

    /* 2. Open npu://0 -> /dev/npu, npu://1 -> /dev/npu1, and /dev/npu -> /dev/npu0 ENOENT fallback */
    g_allow_path = "/dev/npu";
    g_open_history_n = 0;
    assert(ops->open("npu://0", NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(strcmp(g_open_history[0], "/dev/npu") == 0);
    ops->close(bctx);

    g_allow_path = "/dev/npu1";
    g_open_history_n = 0;
    assert(ops->open("npu://1", NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(strcmp(g_open_history[0], "/dev/npu1") == 0);
    ops->close(bctx);

    g_allow_path = "/dev/npu0";
    g_open_history_n = 0;
    assert(ops->open("npu://", NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(g_open_history_n == 2 &&
           strcmp(g_open_history[0], "/dev/npu") == 0 &&
           strcmp(g_open_history[1], "/dev/npu0") == 0);
    ops->close(bctx);

    /* 3. NPU_BIND_NO_SYNC set iff mem_is_device_local != 0 */
    g_allow_path = "/dev/npu";
    check_submit_flags("npu://0", 1u, true);
    check_submit_flags("npu://0", 0u, false);

    /* 4. Space-7 ONCHIP skip + encoded token handle/offset binding packing. */
    check_onchip_and_token_bindings("npu://0");

    /* 5. Graph Create v2 address-free template/reloc translation. */
    check_graph_create_v2_translation("npu://0");

    printf("NPU_DEV_URI_AND_NO_SYNC_PASS\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        drv_dir = _REPO_ROOT / "driver"
        compile_proc = subprocess.run(
            [
                cc,
                "-std=gnu99",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{drv_dir / 'include'}",
                f"-I{drv_dir / 'include' / 'internal'}",
                f"-I{drv_dir / 'common'}",
                f"-I{drv_dir / 'backends'}",
                f"-I{drv_dir / 'kernel' / 'include'}",
                str(harness_c),
                str(drv_dir / "common" / "litenpu_reloc_binding.c"),
                "-pthread",
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"test_npu_dev_unit compile failed:\n{compile_proc.stderr}",
        )

        run_proc = subprocess.run(
            [str(bin_path)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            run_proc.returncode,
            0,
            f"test_npu_dev_unit failed:\n{run_proc.stdout}\n{run_proc.stderr}",
        )
        self.assertIn("NPU_DEV_URI_AND_NO_SYNC_PASS", run_proc.stdout)

    def test_06_session_layout_transpose_and_delegate_uri_policy_asan_ubsan(self) -> None:
        """Verify v6 NCHW/NCL IO metadata, delegate URI policy and Phase 5 layout/async/delegate 0-ULP execution."""
        work = self._work_root / "t6_layout_and_uri"
        work.mkdir(parents=True, exist_ok=True)

        # 1. Build 4D NCHW Conv2D+Relu (1, 16, 4, 4) -> (1, 16, 4, 4)
        rng = np.random.default_rng(314159)
        b4 = OnnxQDQGraphBuilder("conv2d_nchw_4d", act_dtype=DType.INT8)
        x4_dq = b4.qdq("X", "in", 0.03, -5)
        y4_dq = b4.conv2d(rng, x4_dq, "c0", 16, 16, kh=3, kw=3, pad=1, act="relu")
        m_nchw = b4.finalize("X", (1, 16, 4, 4), y4_dq, (1, 16, 4, 4))

        cfg_full = HardwareConfig(features="FULL", onchip_arena_bytes=65536)
        comp_4d = compile_onnx_to_package(m_nchw, hw_config=cfg_full)
        self.assertEqual(comp_4d.parsed.header.abi_version, 6)
        self.assertEqual(len(comp_4d.io_bindings), 2)
        in4_rec = next(r for r in comp_4d.io_bindings if int(r.direction) == 0)
        self.assertEqual(int(in4_rec.layout), 1)  # NCHW
        self.assertEqual(int(in4_rec.ndim), 4)
        self.assertEqual(
            (int(in4_rec.shape0), int(in4_rec.shape1), int(in4_rec.shape2), int(in4_rec.shape3)),
            (1, 16, 4, 4),
        )
        self.assertEqual(int(in4_rec.byte_size), 16 * 4 * 4)

        # 2. Build 3D NCL Conv1D+Relu (1, 16, 8) -> (1, 16, 8)
        b3 = OnnxQDQGraphBuilder("conv1d_ncl_3d", act_dtype=DType.INT8)
        x3_dq = b3.qdq("X", "in", 0.03, -4)
        w1d_fp = (rng.standard_normal((16, 16, 3)) * 0.15).astype(np.float32)
        sc1d_w = np.maximum(np.max(np.abs(w1d_fp), axis=(1, 2)) / 110.0, 1e-4).astype(np.float32)
        zp1d_w = np.zeros((16,), dtype=np.int8)
        w1d_q = np.clip(np.rint(w1d_fp / sc1d_w[:, None, None]), -127, 127).astype(np.int8)
        b3.nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [b3.const("wq", w1d_q), b3.const("ws", sc1d_w), b3.const("wz", zp1d_w)],
                ["wdq"],
                axis=0,
            )
        )
        bn1d = b3.const("cb", (rng.standard_normal((16,)) * 0.05).astype(np.float32))
        b3.nodes.append(helper.make_node("Conv", [x3_dq, "wdq", bn1d], ["c1d_r"], strides=[1], pads=[1, 1], dilations=[1]))
        b3.nodes.append(helper.make_node("Relu", ["c1d_r"], ["c1d_relu"]))
        y3_dq = b3.qdq("c1d_relu", "out", 0.035, -8)
        m_ncl = b3.finalize("X", (1, 16, 8), y3_dq, (1, 16, 8))

        comp_3d = compile_onnx_to_package(m_ncl, hw_config=cfg_full)
        self.assertEqual(comp_3d.parsed.header.abi_version, 6)
        in3_rec = next(r for r in comp_3d.io_bindings if int(r.direction) == 0)
        self.assertEqual(int(in3_rec.layout), 2)  # NCL
        self.assertEqual(int(in3_rec.ndim), 3)
        self.assertEqual(
            (int(in3_rec.shape0), int(in3_rec.shape1), int(in3_rec.shape2)),
            (1, 16, 8),
        )

        # Python v6 oracle remains functional for layout-equivalent quantized inputs.
        x4_seed = rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)
        q4_in_nhwc = quantize_input_nchw_to_nhwc(
            x4_seed, float(comp_4d.graph_ir.input_scale), int(comp_4d.graph_ir.input_zp),
            DType.INT8, nchw=True,
        )
        q4_out_nhwc = np.asarray(
            GoldenTileEmulator(comp_4d.pkg_bytes, hw_config=cfg_full).run(q4_in_nhwc), dtype=np.int8
        )
        self.assertEqual(q4_out_nhwc.shape, (4, 4, 16))
        x3_seed = rng.uniform(-1.0, 1.0, size=(1, 16, 8)).astype(np.float32)
        q3_in_nlc = quantize_input_nchw_to_nhwc(
            x3_seed, float(comp_3d.graph_ir.input_scale), int(comp_3d.graph_ir.input_zp),
            DType.INT8, nchw=False, ncl_3d=True,
        )
        q3_out_nlc = np.asarray(
            GoldenTileEmulator(comp_3d.pkg_bytes, hw_config=cfg_full).run(q3_in_nlc), dtype=np.int8
        )
        self.assertEqual(q3_out_nlc.shape, (1, 8, 16))

        # Zero-input golden fixture bytes for C session/delegate 0-ULP comparisons.
        def _dequant_f32(q_arr: np.ndarray, zp: int, scale: float) -> np.ndarray:
            return (
                (np.asarray(q_arr).astype(np.int32) - np.int32(zp)).astype(np.float32)
                * np.float32(scale)
            ).astype(np.float32)

        emu4 = GoldenTileEmulator(comp_4d.pkg_bytes, hw_config=cfg_full)
        q4_zero_fp = quantize_input_nchw_to_nhwc(
            np.zeros((1, 16, 4, 4), dtype=np.float32),
            float(comp_4d.graph_ir.input_scale), int(comp_4d.graph_ir.input_zp),
            DType.INT8, nchw=True,
        )
        out4_fp_nhwc = np.asarray(emu4.run(q4_zero_fp), dtype=np.int8).reshape(4, 4, 16)
        out4_fp_nchw = np.ascontiguousarray(out4_fp_nhwc.transpose(2, 0, 1))
        exp4_fp_logical = _dequant_f32(
            out4_fp_nchw, int(comp_4d.graph_ir.output_zp), float(comp_4d.graph_ir.output_scale)
        ).reshape(-1)
        exp4_fp_nhwc = _dequant_f32(
            out4_fp_nhwc, int(comp_4d.graph_ir.output_zp), float(comp_4d.graph_ir.output_scale)
        ).reshape(-1)
        out4_i8_nhwc = np.asarray(
            emu4.run(np.zeros((4, 4, 16), dtype=np.int8)), dtype=np.int8
        ).reshape(4, 4, 16)
        exp4_i8_raw = np.ascontiguousarray(out4_i8_nhwc).reshape(-1)
        exp4_i8_nchw = np.ascontiguousarray(out4_i8_nhwc.transpose(2, 0, 1)).reshape(-1)

        emu3 = GoldenTileEmulator(comp_3d.pkg_bytes, hw_config=cfg_full)
        q3_zero_fp = quantize_input_nchw_to_nhwc(
            np.zeros((1, 16, 8), dtype=np.float32),
            float(comp_3d.graph_ir.input_scale), int(comp_3d.graph_ir.input_zp),
            DType.INT8, nchw=False, ncl_3d=True,
        )
        out3_nlc = np.asarray(emu3.run(q3_zero_fp), dtype=np.int8).reshape(1, 8, 16)
        exp3_fp_ncl = _dequant_f32(
            np.ascontiguousarray(out3_nlc.transpose(0, 2, 1)).reshape(1, 16, 8),
            int(comp_3d.graph_ir.output_zp), float(comp_3d.graph_ir.output_scale),
        ).reshape(-1)

        pkg4_p = work / "conv2d_4d.pkg.bin"
        pkg3_p = work / "conv1d_3d.pkg.bin"
        exp4_fp_logical_p = work / "exp4_fp_logical.bin"
        exp4_i8_nchw_p = work / "exp4_i8_nchw.bin"
        exp4_i8_raw_p = work / "exp4_i8_raw.bin"
        exp4_fp_nhwc_p = work / "exp4_fp_nhwc.bin"
        exp3_fp_ncl_p = work / "exp3_fp_ncl.bin"
        pkg4_p.write_bytes(comp_4d.pkg_bytes)
        pkg3_p.write_bytes(comp_3d.pkg_bytes)
        exp4_fp_logical_p.write_bytes(exp4_fp_logical.tobytes())
        exp4_i8_nchw_p.write_bytes(exp4_i8_nchw.tobytes())
        exp4_i8_raw_p.write_bytes(exp4_i8_raw.tobytes())
        exp4_fp_nhwc_p.write_bytes(exp4_fp_nhwc.tobytes())
        exp3_fp_ncl_p.write_bytes(exp3_fp_ncl.tobytes())

        src = work / "test_layout_and_uri.c"
        src.write_text(
            r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_session.h"

#define LAYOUT_IO_INFO_BYTES        64u
#define LAYOUT_IO_LAYOUT_OFFSET     61u
#define LAYOUT_ZERO                 0u
#define LAYOUT_ONE                  1u
#define LAYOUT_TWO                  2u
#define LAYOUT_NDIM4                4u
#define LAYOUT_NDIM3                3u
#define LAYOUT_N                    1u
#define LAYOUT_CH                   16u
#define LAYOUT_H4                   4u
#define LAYOUT_W4                   4u
#define LAYOUT_L3                   8u
#define LAYOUT_ELEMS4               (LAYOUT_CH * LAYOUT_H4 * LAYOUT_W4)
#define LAYOUT_ELEMS3               (LAYOUT_CH * LAYOUT_L3)
#define LAYOUT_FP32_BYTES           4u
#define LAYOUT_STRIDE_W             7u
#define LAYOUT_STRIDE_ELEMS         (LAYOUT_CH * LAYOUT_H4 * LAYOUT_STRIDE_W)
#define LAYOUT_WAIT_TIMEOUT_MS      5000u
#define LAYOUT_POLL_SPIN_LIMIT      1000000u
#define LAYOUT_HANDLE_SENTINEL      0xAAu
#define LAYOUT_STATS_SENTINEL       0xAAu
#define LAYOUT_RESERVED_WORDS       3u
#define LAYOUT_EXPECTED_LAYERS      1u
#define LAYOUT_EXPECTED_HW_LAYERS   1u
#define LAYOUT_EXPECTED_CPU_LAYERS  0u

LITENPU_STATIC_ASSERT(sizeof(litenpu_io_info_t) == LAYOUT_IO_INFO_BYTES, io_info_64b);
LITENPU_STATIC_ASSERT(offsetof(litenpu_io_info_t, layout) == LAYOUT_IO_LAYOUT_OFFSET, io_info_layout_off_61);

static uint8_t *read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = 0u;
    assert(fp != NULL);
    assert(fseek(fp, 0L, SEEK_END) == 0);
    sz = ftell(fp);
    assert(sz >= 0L);
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    assert(buf != NULL);
    if (sz > 0L) {
        assert(fread(buf, 1u, (size_t)sz, fp) == (size_t)sz);
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void check_stats(const char *label, const litenpu_run_stats_t *stats)
{
    if (stats->total_layers != LAYOUT_EXPECTED_LAYERS ||
        stats->hw_layers != LAYOUT_EXPECTED_HW_LAYERS ||
        stats->cpu_fallback_layers != LAYOUT_EXPECTED_CPU_LAYERS ||
        stats->logical_ops == 0ULL || stats->padded_ops == 0ULL) {
        fprintf(stderr, "FAIL[%s]: stats total=%u hw=%u cpu=%u logical=%llu padded=%llu\n",
                label, stats->total_layers, stats->hw_layers, stats->cpu_fallback_layers,
                (unsigned long long)stats->logical_ops,
                (unsigned long long)stats->padded_ops);
        exit(1);
    }
}

static void check_bytes_exact(
    const char *label,
    const void *got,
    const void *exp,
    size_t nbytes)
{
    const uint8_t *g = (const uint8_t *)got;
    const uint8_t *e = (const uint8_t *)exp;
    size_t i;
    for (i = 0u; i < nbytes; ++i) {
        if (g[i] != e[i]) {
            fprintf(stderr, "FAIL[%s]: 0-ULP mismatch byte=%zu got=%u exp=%u\n",
                    label, i, (unsigned)g[i], (unsigned)e[i]);
            exit(1);
        }
    }
}

static void init_view4(
    litenpu_tensor_view_t *v,
    void *data,
    uint8_t dtype,
    uint8_t layout)
{
    litenpu_tensor_view_init(v);
    v->data       = data;
    v->dtype      = dtype;
    v->layout     = layout;
    v->ndim       = LAYOUT_NDIM4;
    v->shape[0]   = LAYOUT_N;
    v->shape[1]   = LAYOUT_CH;
    v->shape[2]   = LAYOUT_H4;
    v->shape[3]   = LAYOUT_W4;
}

static void init_view3(
    litenpu_tensor_view_t *v,
    void *data,
    uint8_t dtype,
    uint8_t layout)
{
    litenpu_tensor_view_init(v);
    v->data       = data;
    v->dtype      = dtype;
    v->layout     = layout;
    v->ndim       = LAYOUT_NDIM3;
    v->shape[0]   = LAYOUT_N;
    v->shape[1]   = LAYOUT_CH;
    v->shape[2]   = LAYOUT_L3;
}

static void check_async_poll_wait(
    litenpu_session_t     *sess,
    litenpu_tensor_view_t *inv,
    litenpu_tensor_view_t *outv,
    const uint8_t         *exp,
    size_t                 exp_bytes,
    const char            *label)
{
    litenpu_async_handle_t ah;
    litenpu_run_stats_t stats;
    uint32_t spins = LAYOUT_ZERO;
    int rc;
    uint32_t ri;

    memset(&ah, (int)LAYOUT_HANDLE_SENTINEL, sizeof(ah));
    rc = litenpu_session_run_async(sess, inv, LAYOUT_ONE, outv, LAYOUT_ONE, &ah);
    assert(rc == LITENPU_OK);
    assert(ah.handle_id != 0ULL);
    for (ri = LAYOUT_ZERO; ri < LAYOUT_RESERVED_WORDS; ++ri) {
        assert(ah.reserved[ri] == 0ULL);
    }
    do {
        rc = litenpu_session_poll(sess, ah);
        ++spins;
    } while (rc == LITENPU_POLL_PENDING && spins < LAYOUT_POLL_SPIN_LIMIT);
    assert(rc == LITENPU_POLL_DONE);
    memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
    assert(litenpu_session_wait(sess, ah, LAYOUT_WAIT_TIMEOUT_MS, &stats) == LITENPU_OK);
    check_stats(label, &stats);
    assert(litenpu_session_last_error(sess)[0] == '\0');
    check_bytes_exact(label, outv->data, exp, exp_bytes);
}

static void check_4d_nchw_session(
    const uint8_t *pkg4,
    size_t         pkg4_sz,
    const uint8_t *exp_fp_logical,
    size_t         exp_fp_logical_sz,
    const uint8_t *exp_i8_nchw,
    size_t         exp_i8_nchw_sz,
    const uint8_t *exp_i8_raw,
    size_t         exp_i8_raw_sz,
    const uint8_t *exp_fp_nhwc,
    size_t         exp_fp_nhwc_sz)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_info_t minfo;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t stats;
    float in_fp[LAYOUT_ELEMS4];
    float out_fp[LAYOUT_ELEMS4];

    assert(exp_fp_logical_sz == (size_t)LAYOUT_ELEMS4 * LAYOUT_FP32_BYTES);
    assert(exp_fp_nhwc_sz == (size_t)LAYOUT_ELEMS4 * LAYOUT_FP32_BYTES);
    assert(exp_i8_nchw_sz == (size_t)LAYOUT_ELEMS4);
    assert(exp_i8_raw_sz == (size_t)LAYOUT_ELEMS4);

    assert(litenpu_open_uri("mock://?features=0xf&onchip_kb=64", NULL, &dev) == LITENPU_OK && dev != NULL);
    assert(litenpu_model_load_buffer(dev, pkg4, pkg4_sz, NULL, &model) == LITENPU_OK && model != NULL);
    memset(&minfo, 0, sizeof(minfo));
    assert(litenpu_model_get_info(model, &minfo) == LITENPU_OK);
    assert(minfo.num_layers >= LAYOUT_ONE && minfo.num_inputs == LAYOUT_ONE &&
           minfo.num_outputs == LAYOUT_ONE);
    assert(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK);
    assert(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK);
    assert(in_info.layout == LITENPU_IO_LAYOUT_NCHW);
    assert(out_info.layout == LITENPU_IO_LAYOUT_NCHW);
    assert(in_info.ndim == LAYOUT_NDIM4 &&
           in_info.shape[0] == LAYOUT_N && in_info.shape[1] == LAYOUT_CH &&
           in_info.shape[2] == LAYOUT_H4 && in_info.shape[3] == LAYOUT_W4);
    assert(litenpu_session_create(model, NULL, &sess) == LITENPU_OK && sess != NULL);

    memset(in_fp, 0, sizeof(in_fp));
    /* 1a. Contiguous 4D FP32 NCHW logical view. */
    memset(out_fp, 0, sizeof(out_fp));
    init_view4(&inv, in_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    init_view4(&outv, out_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
    assert(litenpu_session_run(sess, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) == LITENPU_OK);
    check_stats("4d_fp32_sync", &stats);
    assert(litenpu_session_last_error(sess)[0] == '\0');
    check_bytes_exact("4d_fp32_sync", out_fp, exp_fp_logical, sizeof(out_fp));

    /* 1b. Strided 4D FP32 logical view. */
    {
        float *str_in = (float *)calloc(LAYOUT_STRIDE_ELEMS, sizeof(float));
        float *str_out = (float *)calloc(LAYOUT_STRIDE_ELEMS, sizeof(float));
        const float *exp_f = (const float *)(const void *)exp_fp_logical;
        uint32_t ch_i, h_i, w_i;
        assert(str_in != NULL && str_out != NULL);
        init_view4(&inv, str_in, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
        inv.byte_strides[0] = (int64_t)((size_t)LAYOUT_CH * (size_t)LAYOUT_H4 *
                                        (size_t)LAYOUT_STRIDE_W * sizeof(float));
        inv.byte_strides[1] = (int64_t)((size_t)LAYOUT_H4 * (size_t)LAYOUT_STRIDE_W * sizeof(float));
        inv.byte_strides[2] = (int64_t)((size_t)LAYOUT_STRIDE_W * sizeof(float));
        inv.byte_strides[3] = (int64_t)sizeof(float);
        init_view4(&outv, str_out, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
        outv.byte_strides[0] = inv.byte_strides[0];
        outv.byte_strides[1] = inv.byte_strides[1];
        outv.byte_strides[2] = inv.byte_strides[2];
        outv.byte_strides[3] = inv.byte_strides[3];
        memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
        assert(litenpu_session_run(sess, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) == LITENPU_OK);
        check_stats("4d_fp32_strided", &stats);
        assert(litenpu_session_last_error(sess)[0] == '\0');
        for (ch_i = 0u; ch_i < LAYOUT_CH; ++ch_i) {
            for (h_i = 0u; h_i < LAYOUT_H4; ++h_i) {
                for (w_i = 0u; w_i < LAYOUT_STRIDE_W; ++w_i) {
                    size_t off = ((size_t)ch_i * (size_t)LAYOUT_H4 + (size_t)h_i) *
                                     (size_t)LAYOUT_STRIDE_W + (size_t)w_i;
                    if (w_i < LAYOUT_W4) {
                        size_t exp_off = ((size_t)ch_i * (size_t)LAYOUT_H4 + (size_t)h_i) *
                                             (size_t)LAYOUT_W4 + (size_t)w_i;
                        assert(memcmp(&str_out[off], &exp_f[exp_off], sizeof(float)) == 0);
                    } else {
                        assert(str_out[off] == 0.0f);
                    }
                }
            }
        }
        free(str_in);
        free(str_out);
    }

    /* 1c. Async submit + poll-to-DONE + wait executes exactly. */
    memset(out_fp, 0, sizeof(out_fp));
    init_view4(&inv, in_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    init_view4(&outv, out_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    check_async_poll_wait(sess, &inv, &outv, exp_fp_logical, sizeof(out_fp), "4d_fp32_async");

    /* 1d. Explicit NCHW / LOGICAL INT8, RAW INT8 and NHWC FP32 views. */
    {
        static const uint8_t k_explicit_layouts[LAYOUT_TWO] = {
            (uint8_t)LITENPU_IO_LAYOUT_NCHW,
            (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
        };
        int8_t q_in[LAYOUT_ELEMS4];
        int8_t q_out[LAYOUT_ELEMS4];
        size_t li;
        memset(q_in, 0, sizeof(q_in));
        for (li = 0u; li < (size_t)LAYOUT_TWO; ++li) {
            memset(q_out, 0, sizeof(q_out));
            init_view4(&inv, q_in, LITENPU_DTYPE_INT8, k_explicit_layouts[li]);
            init_view4(&outv, q_out, LITENPU_DTYPE_INT8, k_explicit_layouts[li]);
            memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
            assert(litenpu_session_run(sess, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) == LITENPU_OK);
            check_stats("4d_i8_explicit_layout", &stats);
            assert(litenpu_session_last_error(sess)[0] == '\0');
            check_bytes_exact("4d_i8_explicit_layout", q_out, exp_i8_nchw, sizeof(q_out));
        }
        memset(q_out, 0, sizeof(q_out));
        litenpu_tensor_view_init(&inv);
        inv.data = q_in; inv.dtype = LITENPU_DTYPE_INT8; inv.ndim = LAYOUT_NDIM4;
        inv.shape[0] = LAYOUT_N; inv.shape[1] = LAYOUT_CH;
        inv.shape[2] = LAYOUT_H4; inv.shape[3] = LAYOUT_W4;
        assert(inv.layout == (uint8_t)LITENPU_IO_LAYOUT_RAW);
        litenpu_tensor_view_init(&outv);
        outv.data = q_out; outv.dtype = LITENPU_DTYPE_INT8; outv.ndim = LAYOUT_NDIM4;
        outv.shape[0] = LAYOUT_N; outv.shape[1] = LAYOUT_CH;
        outv.shape[2] = LAYOUT_H4; outv.shape[3] = LAYOUT_W4;
        memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
        assert(litenpu_session_run(sess, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) == LITENPU_OK);
        check_stats("4d_i8_raw", &stats);
        assert(litenpu_session_last_error(sess)[0] == '\0');
        check_bytes_exact("4d_i8_raw", q_out, exp_i8_raw, sizeof(q_out));
    }
    {
        memset(out_fp, 0, sizeof(out_fp));
        init_view4(&inv, in_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_NHWC);
        init_view4(&outv, out_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_NHWC);
        memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
        assert(litenpu_session_run(sess, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) == LITENPU_OK);
        check_stats("4d_fp32_nhwc", &stats);
        assert(litenpu_session_last_error(sess)[0] == '\0');
        check_bytes_exact("4d_fp32_nhwc", out_fp, exp_fp_nhwc, sizeof(out_fp));
    }

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
}

static void check_3d_ncl_session(
    const uint8_t *pkg3,
    size_t         pkg3_sz,
    const uint8_t *exp3_fp_ncl,
    size_t         exp3_fp_ncl_sz)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t stats;
    float in_fp[LAYOUT_ELEMS3];
    float out_fp[LAYOUT_ELEMS3];

    assert(exp3_fp_ncl_sz == (size_t)LAYOUT_ELEMS3 * LAYOUT_FP32_BYTES);
    assert(litenpu_open_uri("mock://?features=0xf&onchip_kb=64", NULL, &dev) == LITENPU_OK && dev != NULL);
    assert(litenpu_model_load_buffer(dev, pkg3, pkg3_sz, NULL, &model) == LITENPU_OK && model != NULL);
    assert(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK);
    assert(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK);
    assert(in_info.layout == LITENPU_IO_LAYOUT_NCL);
    assert(out_info.layout == LITENPU_IO_LAYOUT_NCL);
    assert(in_info.ndim == LAYOUT_NDIM3 && in_info.shape[0] == LAYOUT_N &&
           in_info.shape[1] == LAYOUT_CH && in_info.shape[2] == LAYOUT_L3);
    assert(litenpu_session_create(model, NULL, &sess) == LITENPU_OK && sess != NULL);

    memset(in_fp, 0, sizeof(in_fp));
    memset(out_fp, 0, sizeof(out_fp));
    init_view3(&inv, in_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    init_view3(&outv, out_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
    assert(litenpu_session_run(sess, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) == LITENPU_OK);
    check_stats("3d_ncl_sync", &stats);
    assert(litenpu_session_last_error(sess)[0] == '\0');
    check_bytes_exact("3d_ncl_sync", out_fp, exp3_fp_ncl, sizeof(out_fp));

    memset(out_fp, 0, sizeof(out_fp));
    check_async_poll_wait(sess, &inv, &outv, exp3_fp_ncl, sizeof(out_fp), "3d_ncl_async");

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
}

static void check_delegate_uri_policy(
    const uint8_t *pkg4,
    size_t         pkg4_sz,
    const uint8_t *exp_fp_logical,
    size_t         exp_fp_logical_sz)
{
    litenpu_delegate_t *dlg = NULL;
    litenpu_tensor_view_t inv, outv;
    litenpu_run_stats_t stats;
    float in_fp[LAYOUT_ELEMS4];
    float out_fp[LAYOUT_ELEMS4];
    int rc;

    assert(exp_fp_logical_sz == (size_t)LAYOUT_ELEMS4 * LAYOUT_FP32_BYTES);
    memset(in_fp, 0, sizeof(in_fp));
    init_view4(&inv, in_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);
    init_view4(&outv, out_fp, LITENPU_DTYPE_FP32, LITENPU_IO_LAYOUT_LOGICAL);

    /* 1. Neither device_uri, LITENPU_DEVICE_URI, nor LITENPU_ALLOW_MOCK_FALLBACK. */
    unsetenv("LITENPU_DEVICE_URI");
    unsetenv("LITENPU_ALLOW_MOCK_FALLBACK");
    rc = litenpu_delegate_init(NULL, pkg4, pkg4_sz, NULL, &dlg);
    assert(rc != LITENPU_OK && dlg == NULL);

    setenv("LITENPU_ALLOW_MOCK_FALLBACK", "0", 1);
    rc = litenpu_delegate_init(NULL, pkg4, pkg4_sz, NULL, &dlg);
    assert(rc != LITENPU_OK && dlg == NULL);

    /* 2. LITENPU_DEVICE_URI overrides auto-probe; delegate metadata + 0-ULP execution. */
    setenv("LITENPU_DEVICE_URI", "mock://?features=0xf&onchip_kb=64", 1);
    rc = litenpu_delegate_init(NULL, pkg4, pkg4_sz, NULL, &dlg);
    assert(rc == LITENPU_OK && dlg != NULL);
    assert(litenpu_delegate_num_inputs(dlg) == LAYOUT_ONE &&
           litenpu_delegate_num_outputs(dlg) == LAYOUT_ONE);

    memset(out_fp, 0, sizeof(out_fp));
    memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
    rc = litenpu_delegate_execute(dlg, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats);
    assert(rc == LITENPU_OK);
    assert(litenpu_delegate_last_error(dlg)[0] == '\0');
    check_stats("delegate_execute", &stats);
    check_bytes_exact("delegate_execute", out_fp, exp_fp_logical, sizeof(out_fp));
    assert(litenpu_delegate_execute(dlg, &inv, LAYOUT_ZERO, &outv, LAYOUT_ONE, &stats) ==
           LITENPU_ERR_INVALID_ARG);
    assert(litenpu_delegate_last_error(dlg)[0] != '\0');
    litenpu_delegate_destroy(dlg);
    dlg = NULL;

    /* 3. Explicit device_uri overrides LITENPU_DEVICE_URI. */
    setenv("LITENPU_DEVICE_URI", "nonexistent://0", 1);
    rc = litenpu_delegate_init("mock://?features=0xf&onchip_kb=64", pkg4, pkg4_sz, NULL, &dlg);
    assert(rc == LITENPU_OK && dlg != NULL);
    litenpu_delegate_destroy(dlg);
    dlg = NULL;

    /* 4. LITENPU_ALLOW_MOCK_FALLBACK=1 enables mock:// fallback when no HW device exists;
     * when live npu:// HW is present, live npu:// takes priority over silent mock:// fallback. */
    {
        litenpu_device_t *probe_hw = NULL;
        int has_live_hw = (litenpu_open_uri("npu://", NULL, &probe_hw) == LITENPU_OK &&
                           probe_hw != NULL);
        if (probe_hw != NULL) {
            litenpu_close(probe_hw);
            probe_hw = NULL;
        }
        unsetenv("LITENPU_DEVICE_URI");
        setenv("LITENPU_ALLOW_MOCK_FALLBACK", "1", 1);
        rc = litenpu_delegate_init(NULL, pkg4, pkg4_sz, NULL, &dlg);
        if (!has_live_hw) {
            assert(rc == LITENPU_OK && dlg != NULL);
            memset(out_fp, 0, sizeof(out_fp));
            memset(&stats, (int)LAYOUT_STATS_SENTINEL, sizeof(stats));
            assert(litenpu_delegate_execute(dlg, &inv, LAYOUT_ONE, &outv, LAYOUT_ONE, &stats) ==
                   LITENPU_OK);
            check_stats("delegate_fallback", &stats);
            check_bytes_exact("delegate_fallback", out_fp, exp_fp_logical, sizeof(out_fp));
        } else {
            assert((rc == LITENPU_OK && dlg != NULL) ||
                   ((rc == LITENPU_ERR_HW_CAPS_MISMATCH ||
                     rc == LITENPU_ERR_BAD_PACKAGE) && dlg == NULL));
        }
        if (dlg != NULL) {
            litenpu_delegate_destroy(dlg);
            dlg = NULL;
        }
    }

    unsetenv("LITENPU_ALLOW_MOCK_FALLBACK");
}

int main(int argc, char **argv)
{
    size_t pkg4_sz = 0u, pkg3_sz = 0u;
    size_t exp_fp_logical_sz = 0u, exp_i8_nchw_sz = 0u, exp_i8_raw_sz = 0u;
    size_t exp_fp_nhwc_sz = 0u, exp3_fp_ncl_sz = 0u;
    uint8_t *pkg4, *pkg3;
    uint8_t *exp_fp_logical, *exp_i8_nchw, *exp_i8_raw, *exp_fp_nhwc, *exp3_fp_ncl;

    if (argc != 8) {
        return 2;
    }
    pkg4 = read_bin(argv[1], &pkg4_sz);
    pkg3 = read_bin(argv[2], &pkg3_sz);
    exp_fp_logical = read_bin(argv[3], &exp_fp_logical_sz);
    exp_i8_nchw = read_bin(argv[4], &exp_i8_nchw_sz);
    exp_i8_raw = read_bin(argv[5], &exp_i8_raw_sz);
    exp_fp_nhwc = read_bin(argv[6], &exp_fp_nhwc_sz);
    exp3_fp_ncl = read_bin(argv[7], &exp3_fp_ncl_sz);

    check_4d_nchw_session(pkg4, pkg4_sz,
                          exp_fp_logical, exp_fp_logical_sz,
                          exp_i8_nchw, exp_i8_nchw_sz,
                          exp_i8_raw, exp_i8_raw_sz,
                          exp_fp_nhwc, exp_fp_nhwc_sz);
    check_3d_ncl_session(pkg3, pkg3_sz, exp3_fp_ncl, exp3_fp_ncl_sz);
    check_delegate_uri_policy(pkg4, pkg4_sz, exp_fp_logical, exp_fp_logical_sz);

    free(pkg4);
    free(pkg3);
    free(exp_fp_logical);
    free(exp_i8_nchw);
    free(exp_i8_raw);
    free(exp_fp_nhwc);
    free(exp3_fp_ncl);
    printf("PASS LAYOUT_XFORM_AND_URI_POLICY exec_0ulp\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        bin_path = _compile_host_c_binary(
            work,
            "test_layout_and_uri_asan",
            src,
            ["-fsanitize=address,undefined"],
        )
        proc = subprocess.run(
            [
                str(bin_path),
                str(pkg4_p),
                str(pkg3_p),
                str(exp4_fp_logical_p),
                str(exp4_i8_nchw_p),
                str(exp4_i8_raw_p),
                str(exp4_fp_nhwc_p),
                str(exp3_fp_ncl_p),
            ],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Layout transpose / delegate URI test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS LAYOUT_XFORM_AND_URI_POLICY exec_0ulp", proc.stdout)

    def test_07_multi_card_uri_bdf_concurrent_and_reload_asan_ubsan(self) -> None:
        """Verify Stage 3M multi-card URI/BDF routing, strict non-fallback, parallel pthread sessions, and pcie_reload guard."""
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc, "Host C compiler (CC / gcc) required")
        drv_dir = _REPO_ROOT / "driver"

        work = self._work_root / "t7_multicard_3m"
        work.mkdir(parents=True, exist_ok=True)

        # 1. Mocked sysfs + mocked open() unit checks for `backend_npu_dev.c`
        sys_npu = work / "sys_class_npu"
        sys_pci = work / "sys_pci_devices"
        pci_dev0 = work / "sys_devices" / "pci0000:00" / "0000:00:03.1" / "0000:1f:00.0"
        pci_dev1 = work / "sys_devices" / "pci0000:00" / "0000:00:03.2" / "0000:20:00.0"
        pci_dev0.mkdir(parents=True, exist_ok=True)
        pci_dev1.mkdir(parents=True, exist_ok=True)
        (sys_npu / "npu").mkdir(parents=True, exist_ok=True)
        (sys_npu / "npu1").mkdir(parents=True, exist_ok=True)
        (sys_npu / "npu" / "device").symlink_to(pci_dev0)
        (sys_npu / "npu1" / "device").symlink_to(pci_dev1)

        (sys_pci / "0000:00:03.1").mkdir(parents=True, exist_ok=True)
        (sys_pci / "0000:00:03.1" / "vendor").write_text("0x10ee\n", encoding="utf-8")
        (sys_pci / "0000:00:03.1" / "class").write_text("0x060400\n", encoding="utf-8")
        (sys_pci / "0000:20:00.0").mkdir(parents=True, exist_ok=True)
        (sys_pci / "0000:20:00.0" / "vendor").write_text("0x10ee\n", encoding="utf-8")
        (sys_pci / "0000:20:00.0" / "class").write_text("0x058000\n", encoding="utf-8")
        (sys_pci / "0000:1f:00.0").mkdir(parents=True, exist_ok=True)
        (sys_pci / "0000:1f:00.0" / "vendor").write_text("0x10ee\n", encoding="utf-8")
        (sys_pci / "0000:1f:00.0" / "class").write_text("0x058000\n", encoding="utf-8")

        npu_mc_c = work / "test_npu_dev_multicard.c"
        npu_mc_bin = work / "test_npu_dev_multicard"
        npu_mc_c.write_text(
            r"""
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

static char g_open_history[32][256];
static int  g_open_history_n = 0;
static const char *g_allow_paths[4] = { NULL, NULL, NULL, NULL };

static int mc_open(const char *path, int flags, ...)
{
    int i;
    (void)flags;
    if (g_open_history_n < 32) {
        snprintf(g_open_history[g_open_history_n++], sizeof(g_open_history[0]), "%s", path);
    }
    for (i = 0; i < 4; ++i) {
        if (g_allow_paths[i] != NULL && strcmp(path, g_allow_paths[i]) == 0) {
            return 710 + i;
        }
    }
    errno = ENOENT;
    return -1;
}

static int mc_close(int fd) { (void)fd; return 0; }

static int mc_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    void *arg;
    (void)fd;
    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);
    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *info = (struct npu_ioc_device_info *)arg;
        memset(info, 0, sizeof(*info));
        info->abi_version = NPU_UAPI_ABI_VERSION;
        info->num_cores   = 1u;
        info->tile_m      = 16u;
        info->tile_n      = 16u;
        info->tile_k      = 16u;
        info->simd_k      = 8u;
        info->lanes_n     = 8u;
        info->dma_bytes   = 16u;
        snprintf(info->name, sizeof(info->name), "mock-mc");
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        errno = ENOTTY;
        return -1;
    }
    errno = EINVAL;
    return -1;
}

static void *mc_mmap(void *a, size_t l, int p, int f, int fd, off_t o) { (void)a;(void)p;(void)f;(void)fd;(void)o; return calloc(1, l ? l : 1); }
static int mc_munmap(void *a, size_t l) { (void)l; free(a); return 0; }
static int mc_poll(struct pollfd *f, nfds_t n, int t) { (void)f;(void)n;(void)t; return 0; }

#define open   mc_open
#define close  mc_close
#define ioctl  mc_ioctl
#define mmap   mc_mmap
#define munmap mc_munmap
#define poll   mc_poll

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef poll

static void reset_allows(const char *p0, const char *p1)
{
    g_allow_paths[0] = p0;
    g_allow_paths[1] = p1;
    g_allow_paths[2] = NULL;
    g_allow_paths[3] = NULL;
    g_open_history_n = 0;
}

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_npu_dev_ops();
    void *bctx = NULL;
    char path_buf[256];

    /* 1. Bare default npu:// discovers active card 1 when card 0 is unplugged */
    reset_allows("/dev/npu1", NULL);
    assert(ops->open("npu://", NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(g_open_history_n == 3 &&
           strcmp(g_open_history[0], "/dev/npu") == 0 &&
           strcmp(g_open_history[1], "/dev/npu0") == 0 &&
           strcmp(g_open_history[2], "/dev/npu1") == 0);
    ops->close(bctx);
    bctx = NULL;

    /* 2. Explicit card 0 only uses bidirectional /dev/npu <-> /dev/npu0 and NEVER falls back to card 1 */
    reset_allows("/dev/npu1", NULL);
    assert(ops->open("npu://0", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(g_open_history_n == 2 &&
           strcmp(g_open_history[0], "/dev/npu") == 0 &&
           strcmp(g_open_history[1], "/dev/npu0") == 0);

    reset_allows("/dev/npu1", NULL);
    assert(ops->open("npu://npu0", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(g_open_history_n == 2 &&
           strcmp(g_open_history[0], "/dev/npu0") == 0 &&
           strcmp(g_open_history[1], "/dev/npu") == 0);

    reset_allows("/dev/npu", NULL);
    assert(ops->open("npu:///dev/npu0", NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(g_open_history_n == 2 &&
           strcmp(g_open_history[0], "/dev/npu0") == 0 &&
           strcmp(g_open_history[1], "/dev/npu") == 0);
    ops->close(bctx);
    bctx = NULL;

    /* 3. Explicit card k >= 1 strictly opens /dev/npu<k> and NEVER falls back to card 0 */
    reset_allows("/dev/npu", "/dev/npu0");
    assert(ops->open("npu://1", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(g_open_history_n == 1 && strcmp(g_open_history[0], "/dev/npu1") == 0);
    reset_allows("/dev/npu", "/dev/npu0");
    assert(ops->open("npu://npu1", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(g_open_history_n == 1 && strcmp(g_open_history[0], "/dev/npu1") == 0);
    reset_allows("/dev/npu", "/dev/npu0");
    assert(ops->open("npu:///dev/npu1", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(g_open_history_n == 1 && strcmp(g_open_history[0], "/dev/npu1") == 0);
    reset_allows("/dev/npu", "/dev/npu0");
    assert(ops->open("npu://15", NULL, &bctx) == LITENPU_ERR_NOT_FOUND && bctx == NULL);
    assert(g_open_history_n == 1 && strcmp(g_open_history[0], "/dev/npu15") == 0);

    /* 4. Reject out-of-range indices (>= 16) and invalid targets cleanly */
    assert(npu_dev_parse_uri("npu://16", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://99", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://npu16", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://not-a-bdf", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://?bdf=", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://bdf=not-a-bdf", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);
    assert(npu_dev_parse_uri("npu://1f:00.8", path_buf, sizeof(path_buf)) == LITENPU_ERR_INVALID_ARG);

    /* 5. BDF targeting via mocked /sys/class/npu (full, short, case-insensitive, bdf=, ?bdf=) */
    assert(npu_dev_parse_uri("npu://0000:1f:00.0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://1f:00.0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://1F:00.0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://bdf=0000:1f:00.0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://?bdf=1f:00.0&irq=0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu") == 0);
    assert(npu_dev_parse_uri("npu://20:00.0", path_buf, sizeof(path_buf)) == LITENPU_OK);
    assert(strcmp(path_buf, "/dev/npu1") == 0);
    assert(npu_dev_parse_uri("npu://0000:21:00.0", path_buf, sizeof(path_buf)) == LITENPU_ERR_NOT_FOUND);

    reset_allows("/dev/npu1", NULL);
    assert(ops->open("npu://20:00.0", NULL, &bctx) == LITENPU_OK && bctx != NULL);
    assert(g_open_history_n == 1 && strcmp(g_open_history[0], "/dev/npu1") == 0);
    ops->close(bctx);
    bctx = NULL;

    printf("PASS NPU_DEV_MULTICARD_UNIT\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                cc, "-std=gnu99", "-O1", "-g", "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
                f'-DNPU_DEV_SYS_CLASS_DIR="{sys_npu}"',
                f"-I{drv_dir / 'include'}", f"-I{drv_dir / 'include' / 'internal'}",
                f"-I{drv_dir / 'common'}", f"-I{drv_dir / 'backends'}",
                f"-I{drv_dir / 'kernel' / 'include'}",
                str(npu_mc_c), str(drv_dir / "common" / "litenpu_reloc_binding.c"),
                "-pthread", "-o", str(npu_mc_bin),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f"compile npu_dev_multicard failed:\n{proc.stderr}")
        proc = subprocess.run([str(npu_mc_bin)], env=_sanitizer_env(), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"npu_dev_multicard failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("PASS NPU_DEV_MULTICARD_UNIT", proc.stdout)

        # 2. Full `liblitenpu` ASAN+UBSAN check: `litenpu_open_uri` strict non-fallback + 2 concurrent pthreads
        rng = np.random.default_rng(7711)
        b = OnnxQDQGraphBuilder("conv2d_mc", act_dtype=DType.INT8)
        x_dq = b.qdq("X", "in", 0.03, -5)
        y_dq = b.conv2d(rng, x_dq, "c0", 16, 16, kh=3, kw=3, pad=1, act="relu")
        m_onnx = b.finalize("X", (1, 16, 4, 4), y_dq, (1, 16, 4, 4))
        cfg_full = HardwareConfig(features="FULL", onchip_arena_bytes=65536)
        comp = compile_onnx_to_package(m_onnx, hw_config=cfg_full)
        self.assertEqual(comp.parsed.header.abi_version, 6)
        in0_q = quantize_input_nchw_to_nhwc(rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32),
                                            float(comp.graph_ir.input_scale), int(comp.graph_ir.input_zp),
                                            DType.INT8, nchw=True)
        in1_q = quantize_input_nchw_to_nhwc(rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32),
                                            float(comp.graph_ir.input_scale), int(comp.graph_ir.input_zp),
                                            DType.INT8, nchw=True)
        ref0_q = np.asarray(GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_full).run(in0_q), dtype=np.int8)
        ref1_q = np.asarray(GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_full).run(in1_q), dtype=np.int8)

        self.assertEqual(ref0_q.shape, (4, 4, 16))
        self.assertEqual(ref1_q.shape, (4, 4, 16))
        pkg_p = work / "mc.pkg.bin"
        pkg_p.write_bytes(comp.pkg_bytes)

        conc_in0_p = work / "conc_in0.bin"
        conc_ref0_p = work / "conc_ref0.bin"
        conc_in1_p = work / "conc_in1.bin"
        conc_ref1_p = work / "conc_ref1.bin"
        conc_in0_p.write_bytes(np.ascontiguousarray(in0_q).view(np.uint8).reshape(-1).tobytes())
        conc_ref0_p.write_bytes(np.ascontiguousarray(ref0_q).view(np.uint8).reshape(-1).tobytes())
        conc_in1_p.write_bytes(np.ascontiguousarray(in1_q).view(np.uint8).reshape(-1).tobytes())
        conc_ref1_p.write_bytes(np.ascontiguousarray(ref1_q).view(np.uint8).reshape(-1).tobytes())

        conc_c = work / "test_concurrent_devices_uri.c"
        conc_bin = work / "test_concurrent_devices_uri"
        conc_c.write_text(
            r"""
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

#define CONC_THREAD_COUNT        2
#define CONC_ITERATIONS          6
#define CONC_IO_BYTES            256u
#define CONC_IO_DIM_N            1u
#define CONC_IO_DIM_C            16u
#define CONC_IO_DIM_H            4u
#define CONC_IO_DIM_W            4u
#define CONC_IO_NDIM             4u
#define CONC_ZERO                0u
#define CONC_ONE                 1u
#define CONC_TWO_OPS             2u
#define CONC_WAIT_TIMEOUT_MS     5000u
#define CONC_POLL_SPIN_LIMIT     1000000u
#define CONC_HANDLE_SENTINEL     0xAAu
#define CONC_STATS_SENTINEL      0xAAu
#define CONC_RESERVED_WORDS      3u
#define CONC_EXPECTED_MIN_LAYERS 1u
#define CONC_DIRECT_WAIT_ITER    3

typedef struct {
    int            tid;
    const uint8_t *pkg;
    size_t         pkg_sz;
    const uint8_t *in_data;
    size_t         in_len;
    const uint8_t *ref_data;
    size_t         ref_len;
} worker_arg_t;

static uint8_t *read_bin(const char *path, size_t *sz_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    *sz_out = 0u;
    assert(fp != NULL);
    assert(fseek(fp, 0L, SEEK_END) == 0);
    sz = ftell(fp);
    assert(sz >= 0L);
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz + 1u);
    assert(buf != NULL);
    if (sz > 0L) {
        assert(fread(buf, 1u, (size_t)sz, fp) == (size_t)sz);
    }
    fclose(fp);
    *sz_out = (size_t)sz;
    return buf;
}

static void check_worker_stats(const char *label, const litenpu_run_stats_t *stats)
{
    if (stats->total_layers < CONC_EXPECTED_MIN_LAYERS ||
        stats->logical_ops == 0ULL ||
        stats->hw_layers + stats->cpu_fallback_layers > stats->total_layers) {
        fprintf(stderr, "FAIL[%s]: stats total=%u hw=%u cpu=%u\n",
                label, stats->total_layers, stats->hw_layers,
                stats->cpu_fallback_layers);
        exit(1);
    }
}

static void *worker_fn(void *arg_raw)
{
    worker_arg_t *w = (worker_arg_t *)arg_raw;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t inv, outv;
    litenpu_async_handle_t ahandle;
    litenpu_run_stats_t stats;
    uint8_t in_buf[CONC_IO_BYTES];
    uint8_t out_buf[CONC_IO_BYTES];
    int iter;
    const char *uri = (w->tid == 0)
        ? "mock://?cores=1&features=0xf&onchip_kb=64"
        : "mock://2?features=0xf&onchip_kb=64";

    assert(w->in_len == CONC_IO_BYTES && w->ref_len == CONC_IO_BYTES);
    memcpy(in_buf, w->in_data, CONC_IO_BYTES);
    memset(out_buf, 0, sizeof(out_buf));
    assert(litenpu_open_uri(uri, NULL, &dev) == LITENPU_OK && dev != NULL);
    assert(litenpu_model_load_buffer(dev, w->pkg, w->pkg_sz, NULL, &model) == LITENPU_OK && model != NULL);
    assert(litenpu_model_get_input_info(model, CONC_ZERO, &in_info) == LITENPU_OK);
    assert(litenpu_model_get_output_info(model, CONC_ZERO, &out_info) == LITENPU_OK);
    assert(in_info.byte_size == CONC_IO_BYTES && out_info.byte_size == CONC_IO_BYTES);
    assert(litenpu_session_create(model, NULL, &sess) == LITENPU_OK && sess != NULL);

    for (iter = 0; iter < CONC_ITERATIONS; ++iter) {
        litenpu_tensor_view_init(&inv);
        inv.data = in_buf;
        inv.dtype = LITENPU_DTYPE_INT8;
        inv.ndim = CONC_IO_NDIM;
        inv.shape[0] = CONC_IO_DIM_N;
        inv.shape[1] = CONC_IO_DIM_C;
        inv.shape[2] = CONC_IO_DIM_H;
        inv.shape[3] = CONC_IO_DIM_W;

        litenpu_tensor_view_init(&outv);
        outv.data = out_buf;
        outv.dtype = LITENPU_DTYPE_INT8;
        outv.ndim = CONC_IO_NDIM;
        outv.shape[0] = CONC_IO_DIM_N;
        outv.shape[1] = CONC_IO_DIM_C;
        outv.shape[2] = CONC_IO_DIM_H;
        outv.shape[3] = CONC_IO_DIM_W;

        memset(out_buf, 0, sizeof(out_buf));
        memset(&stats, (int)CONC_STATS_SENTINEL, sizeof(stats));
        if ((iter & 1) == 0) {
            assert(litenpu_session_run(sess, &inv, CONC_ONE, &outv, CONC_ONE, &stats) ==
                   LITENPU_OK);
            assert(litenpu_session_last_error(sess)[0] == '\0');
            check_worker_stats("sync", &stats);
            assert(memcmp(out_buf, w->ref_data, CONC_IO_BYTES) == 0);
        } else {
            uint32_t ri;
            memset(&ahandle, (int)CONC_HANDLE_SENTINEL, sizeof(ahandle));
            assert(litenpu_session_run_async(sess, &inv, CONC_ONE, &outv, CONC_ONE, &ahandle) ==
                   LITENPU_OK);
            assert(ahandle.handle_id != 0ULL);
            for (ri = CONC_ZERO; ri < CONC_RESERVED_WORDS; ++ri) {
                assert(ahandle.reserved[ri] == 0ULL);
            }
            if (iter == CONC_DIRECT_WAIT_ITER) {
                memset(&stats, (int)CONC_STATS_SENTINEL, sizeof(stats));
                assert(litenpu_session_wait(sess, ahandle, CONC_WAIT_TIMEOUT_MS, &stats) ==
                       LITENPU_OK);
            } else {
                uint32_t spins = CONC_ZERO;
                int prc;
                do {
                    prc = litenpu_session_poll(sess, ahandle);
                    ++spins;
                } while (prc == LITENPU_POLL_PENDING && spins < CONC_POLL_SPIN_LIMIT);
                assert(prc == LITENPU_POLL_DONE);
                memset(&stats, (int)CONC_STATS_SENTINEL, sizeof(stats));
                assert(litenpu_session_wait(sess, ahandle, CONC_WAIT_TIMEOUT_MS, &stats) ==
                       LITENPU_OK);
            }
            assert(litenpu_session_last_error(sess)[0] == '\0');
            check_worker_stats("async", &stats);
            assert(memcmp(out_buf, w->ref_data, CONC_IO_BYTES) == 0);
        }
    }

    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return NULL;
}

int main(int argc, char **argv)
{
    litenpu_device_t *dev = NULL;
    size_t pkg_sz = 0u, in0_sz = 0u, ref0_sz = 0u, in1_sz = 0u, ref1_sz = 0u;
    worker_arg_t w[CONC_THREAD_COUNT];
    pthread_t tids[CONC_THREAD_COUNT];
    uint8_t *pkg, *in0, *ref0, *in1, *ref1;
    int i;

    if (argc != 6) {
        return 2;
    }

    /* Strict non-fallback via public litenpu_open_uri; Linux backends auto-register on open. */
    assert(litenpu_open_uri("npu://15", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    assert(litenpu_open_uri("npu://99", NULL, &dev) == LITENPU_ERR_INVALID_ARG && dev == NULL);
    assert(litenpu_open("npu://99", NULL, &dev) == LITENPU_ERR_INVALID_ARG && dev == NULL);
    assert(litenpu_open_uri("npu://not-a-bdf", NULL, &dev) == LITENPU_ERR_INVALID_ARG && dev == NULL);
    assert(litenpu_open_uri("npu://0000:ff:1f.7", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    /* Removed legacy Linux bring-up schemes & NPU backend aliases resolve cleanly to NOT_FOUND. */
    assert(litenpu_open_uri("npu_dev://0", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    assert(litenpu_open_uri("uio://", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    assert(litenpu_open_uri("linux_uio://", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    assert(litenpu_open_uri("devmem://", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    assert(litenpu_open_uri("pcie://", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);
    assert(litenpu_open_uri("pcie_linux://", NULL, &dev) == LITENPU_ERR_NOT_FOUND && dev == NULL);

    pkg = read_bin(argv[1], &pkg_sz);
    in0 = read_bin(argv[2], &in0_sz);
    ref0 = read_bin(argv[3], &ref0_sz);
    in1 = read_bin(argv[4], &in1_sz);
    ref1 = read_bin(argv[5], &ref1_sz);
    memset(w, 0, sizeof(w));
    w[0].tid = 0; w[0].pkg = pkg; w[0].pkg_sz = pkg_sz;
    w[0].in_data = in0; w[0].in_len = in0_sz;
    w[0].ref_data = ref0; w[0].ref_len = ref0_sz;
    w[1].tid = 1; w[1].pkg = pkg; w[1].pkg_sz = pkg_sz;
    w[1].in_data = in1; w[1].in_len = in1_sz;
    w[1].ref_data = ref1; w[1].ref_len = ref1_sz;

    for (i = 0; i < CONC_THREAD_COUNT; ++i) {
        assert(pthread_create(&tids[i], NULL, worker_fn, &w[i]) == 0);
    }
    for (i = 0; i < CONC_THREAD_COUNT; ++i) {
        assert(pthread_join(tids[i], NULL) == 0);
    }

    free(pkg); free(in0); free(ref0); free(in1); free(ref1);
    printf("PASS CONCURRENT_DEVICES_AND_NON_FALLBACK exec_0ulp\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        kinc_dir = drv_dir / "kernel" / "include"
        manifest_path = drv_dir / "sources.mk"
        all_srcs = (
            [conc_c]
            + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_COMMON_SRCS")
            + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
            + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
        )
        obj_dir = work / "objs_conc"
        obj_dir.mkdir(parents=True, exist_ok=True)
        objs: list[Path] = []
        for src_p in all_srcs:
            obj_p = obj_dir / f"{src_p.parent.name}_{src_p.stem}.o"
            is_backend = src_p.parent == bak_dir
            is_common = src_p.parent == com_dir
            cflags = [
                cc,
                "-std=gnu99" if (is_backend or src_p == conc_c) else "-std=c99",
                "-D_DEFAULT_SOURCE",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-DLITENPU_ENABLE_MOCK_BACKEND=1",
                f"-I{inc_dir}",
                f"-I{int_dir}",
                f"-I{com_dir}",
                f"-I{bak_dir}",
                f"-I{kinc_dir}",
            ]
            if is_common:
                cflags.append("-DLITENPU_LINK_LINUX_BACKENDS")
            cproc = subprocess.run([*cflags, "-c", str(src_p), "-o", str(obj_p)],
                                   capture_output=True, text=True, check=False)
            self.assertEqual(cproc.returncode, 0, f"compile {src_p.name} failed:\n{cproc.stderr}")
            objs.append(obj_p)
        lproc = subprocess.run(
            [cc, "-fsanitize=address,undefined", *[str(o) for o in objs], "-pthread", "-lm", "-o", str(conc_bin)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(lproc.returncode, 0, f"link conc_bin failed:\n{lproc.stderr}")
        rproc = subprocess.run(
            [str(conc_bin), str(pkg_p), str(conc_in0_p), str(conc_ref0_p),
             str(conc_in1_p), str(conc_ref1_p)],
            env=_sanitizer_env(), capture_output=True, text=True, check=False,
        )
        self.assertEqual(rproc.returncode, 0, f"conc_bin failed:\n{rproc.stdout}\n{rproc.stderr}")
        self.assertIn("PASS CONCURRENT_DEVICES_AND_NON_FALLBACK exec_0ulp", rproc.stdout)

        # 4. `deploy/pcie_reload.sh` syntax, --dry-run --bdf, and multi-card ambiguity abort check
        reload_sh = _REPO_ROOT / "deploy" / "pcie_reload.sh"
        bash_chk = subprocess.run(["bash", "-n", str(reload_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(bash_chk.returncode, 0, bash_chk.stderr)

        # Use the fixture sysfs (Xilinx endpoints) so the explicit-BDF vendor/class guard never reads the host.
        env_rl = _tool_env()
        env_rl["LITENPU_SYSFS_PCI_ROOT"] = str(sys_pci)
        dry_bdf = subprocess.run(
            ["bash", str(reload_sh), "--dry-run", "--bdf", "0000:1f:00.0"],
            env=env_rl, capture_output=True, text=True, check=False,
        )
        self.assertEqual(dry_bdf.returncode, 0, f"{dry_bdf.stdout}\n{dry_bdf.stderr}")
        self.assertIn("Target BDF: 0000:1f:00.0", dry_bdf.stdout)

        mock_bin = work / "mock_bin"
        mock_bin.mkdir(parents=True, exist_ok=True)
        mock_lspci = mock_bin / "lspci"
        mock_lspci.write_text(
            "#!/usr/bin/env bash\n"
            "cat <<'EOF'\n"
            "0000:00:03.1 0604: 10ee:7000\n"
            "0000:1f:00.0 0580: 10ee:7024\n"
            "0000:20:00.0 0580: 10ee:7024\n"
            "EOF\n",
            encoding="utf-8",
        )
        mock_lspci.chmod(0o755)
        env_mc = dict(env_rl)
        env_mc["PATH"] = f"{mock_bin}:{env_mc.get('PATH', '')}"

        ambig = subprocess.run(
            ["bash", str(reload_sh), "--dry-run"],
            env=env_mc, capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(ambig.returncode, 0, f"Expected multi-card ambiguity abort, got rc=0:\n{ambig.stdout}")
        self.assertIn("0000:1f:00.0", ambig.stderr)
        self.assertIn("0000:20:00.0", ambig.stderr)

        explicit_mc = subprocess.run(
            ["bash", str(reload_sh), "--dry-run", "--bdf", "20:00.0"],
            env=env_mc, capture_output=True, text=True, check=False,
        )
        self.assertEqual(explicit_mc.returncode, 0, f"{explicit_mc.stdout}\n{explicit_mc.stderr}")
        self.assertIn("Target BDF: 0000:20:00.0", explicit_mc.stdout)


if __name__ == "__main__":
    unittest.main()
