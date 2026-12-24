#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1 tests for 1x VRAM weight residency and sibling BO sharing.

Covers:
  * ``LITENPU_FALLBACK_DISABLED`` omitting redundant ``slot[3]`` device VRAM
    allocation on pure-HW packages (3x -> 1x VRAM weight residency).
  * ``litenpu_model_load_buffer_shared()`` sharing read-only ``WEIGHTS`` and
    ``EPILOGUE`` device BOs across ``{M=1, M=32}`` sibling packages (2x -> 1x,
    zero extra model VRAM bytes, zero double-free on destroy, 0-ULP parity
    against ``GoldenTileEmulator``).
  * Negative guards: mismatched device rejected with ``LITENPU_ERR_INVALID_ARG``
    and non-identical weights never borrow stale donor BOs.
  * Optional live hardware check when ``LITENPU_HW_URI`` (e.g. ``npu://``) and
    ``LITENPU_HW_BUILD_DIR`` are provided in the environment.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import get_driver_include_dir


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_qdq_gemm_onnx(
    m_rows: int,
    k_dim: int,
    n_dim: int,
    w_int8: np.ndarray,
    w_scale: np.ndarray,
    bias_f32: np.ndarray,
) -> onnx.ModelProto:
    in_scale = np.array(0.05, dtype=np.float32)
    in_zp = np.array(0, dtype=np.int8)
    out_scale = np.array(0.08, dtype=np.float32)
    out_zp = np.array(0, dtype=np.int8)
    w_zp = np.zeros((n_dim,), dtype=np.int8)

    inits = [
        numpy_helper.from_array(in_scale, "in_scale"),
        numpy_helper.from_array(in_zp, "in_zp"),
        numpy_helper.from_array(out_scale, "out_scale"),
        numpy_helper.from_array(out_zp, "out_zp"),
        numpy_helper.from_array(w_int8.astype(np.int8), "w_q"),
        numpy_helper.from_array(w_scale.astype(np.float32), "w_scale"),
        numpy_helper.from_array(w_zp, "w_zp"),
        numpy_helper.from_array(bias_f32.astype(np.float32), "bias"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "in_scale", "in_zp"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "in_scale", "in_zp"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], axis=0),
        helper.make_node("Gemm", ["x_dq", "w_dq", "bias"], ["y_f"], transB=1),
        helper.make_node("Relu", ["y_f"], ["y_relu"]),
        helper.make_node("QuantizeLinear", ["y_relu", "out_scale", "out_zp"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "out_scale", "out_zp"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        f"gemm_m{m_rows}",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m_rows, k_dim])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [m_rows, n_dim])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model


_C_PROBE = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

static uint8_t *read_all(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static int run_and_check_i8(
    litenpu_model_t *model,
    const int8_t *in_data,
    int64_t rows,
    int64_t cols_in,
    const int8_t *exp_data,
    int64_t cols_out,
    const char *label)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_load_diag_t diag;
    litenpu_tensor_view_t inv;
    litenpu_tensor_view_t outv;
    litenpu_run_stats_t stats;
    int8_t *out_buf = (int8_t *)calloc((size_t)(rows * cols_out), 1u);
    int rc;

    if (!out_buf) return -1;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    rc = litenpu_model_create_context_ex(model, &ccfg, &ctx, &diag);
    if (rc != LITENPU_OK || !ctx) {
        fprintf(stderr, "[%s] create_context failed rc=%d cause=%s\n",
                label, rc, litenpu_load_diag_cause_name(diag.cause));
        free(out_buf);
        return -1;
    }

    litenpu_tensor_view_init(&inv);
    inv.data = (void *)in_data;
    inv.dtype = (uint8_t)LITENPU_DTYPE_INT8;
    inv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    inv.ndim = 2u;
    inv.shape[0] = rows;
    inv.shape[1] = cols_in;
    inv.byte_strides[0] = cols_in;
    inv.byte_strides[1] = 1;

    litenpu_tensor_view_init(&outv);
    outv.data = (void *)out_buf;
    outv.dtype = (uint8_t)LITENPU_DTYPE_INT8;
    outv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    outv.ndim = 2u;
    outv.shape[0] = rows;
    outv.shape[1] = cols_out;
    outv.byte_strides[0] = cols_out;
    outv.byte_strides[1] = 1;

    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx, &inv, 1u, &outv, 1u, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[%s] context_run failed rc=%d err=%s\n",
                label, rc, litenpu_context_last_error(ctx));
        litenpu_context_destroy(ctx);
        free(out_buf);
        return -1;
    }
    if (stats.cpu_fallback_layers != 0u) {
        fprintf(stderr, "[%s] unexpected cpu_fallback_layers=%u\n",
                label, stats.cpu_fallback_layers);
        litenpu_context_destroy(ctx);
        free(out_buf);
        return -1;
    }
    for (int64_t i = 0; i < rows * cols_out; ++i) {
        if (out_buf[i] != exp_data[i]) {
            fprintf(stderr, "[%s] mismatch at idx=%lld got=%d exp=%d\n",
                    label, (long long)i, (int)out_buf[i], (int)exp_data[i]);
            litenpu_context_destroy(ctx);
            free(out_buf);
            return -1;
        }
    }
    litenpu_context_destroy(ctx);
    free(out_buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 11) {
        fprintf(stderr, "usage: probe <uri> <m1.pkg> <m32.pkg> <m32_diff.pkg> "
                        "<in1.bin> <exp1.bin> <in32.bin> <exp32.bin> <exp_diff.bin> "
                        "<k_dim> <n_dim>\n");
        return 2;
    }
    const char *uri = argv[1];
    size_t len_m1 = 0, len_m32 = 0, len_diff = 0;
    size_t len_in1 = 0, len_exp1 = 0, len_in32 = 0, len_exp32 = 0, len_exp_diff = 0;
    uint8_t *pkg_m1   = read_all(argv[2], &len_m1);
    uint8_t *pkg_m32  = read_all(argv[3], &len_m32);
    uint8_t *pkg_diff = read_all(argv[4], &len_diff);
    uint8_t *in1      = read_all(argv[5], &len_in1);
    uint8_t *exp1     = read_all(argv[6], &len_exp1);
    uint8_t *in32     = read_all(argv[7], &len_in32);
    uint8_t *exp32    = read_all(argv[8], &len_exp32);
    uint8_t *exp_diff = read_all(argv[9], &len_exp_diff);
    int64_t k_dim = atoll(argv[10]);
    int64_t n_dim = atoll(argv[11]);
    if (!pkg_m1 || !pkg_m32 || !pkg_diff || !in1 || !exp1 || !in32 || !exp32 || !exp_diff) {
        fprintf(stderr, "failed reading fixture files\n");
        return 2;
    }

    litenpu_device_cfg_t dcfg;
    litenpu_device_cfg_init_default(&dcfg);
    litenpu_device_t *dev = NULL;
    litenpu_device_t *dev2 = NULL;
    int rc = litenpu_open_uri(uri, &dcfg, &dev);
    if (rc != LITENPU_OK || !dev) {
        fprintf(stderr, "open_uri(%s) failed rc=%d\n", uri, rc);
        return 3;
    }

    litenpu_device_info_t info_base, info_auto, info_m1, info_m32, info_end;
    if (litenpu_get_device_info(dev, &info_base) != LITENPU_OK) return 4;

    /* 1. Compare AUTO_CPU vs DISABLED model VRAM footprint */
    litenpu_model_cfg_t cfg_auto;
    litenpu_model_cfg_init_default(&cfg_auto);
    cfg_auto.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    litenpu_model_t *m_auto = NULL;
    litenpu_load_diag_t diag_auto;
    rc = litenpu_model_load_buffer_ex(dev, pkg_m1, len_m1, &cfg_auto, &m_auto, &diag_auto);
    if (rc != LITENPU_OK || !m_auto) {
        fprintf(stderr, "AUTO_CPU load failed rc=%d\n", rc);
        return 5;
    }
    if (litenpu_get_device_info(dev, &info_auto) != LITENPU_OK) return 5;
    uint64_t vram_auto = info_base.mem_free_bytes - info_auto.mem_free_bytes;
    litenpu_model_destroy(m_auto);

    /* 2. Load M=1 with FALLBACK_DISABLED (slot[3] omitted -> 1x weights VRAM) */
    litenpu_model_cfg_t cfg_hw;
    litenpu_model_cfg_init_default(&cfg_hw);
    cfg_hw.fallback_policy = LITENPU_FALLBACK_DISABLED;
    litenpu_model_t *m1 = NULL;
    litenpu_load_diag_t diag_m1;
    rc = litenpu_model_load_buffer_ex(dev, pkg_m1, len_m1, &cfg_hw, &m1, &diag_m1);
    if (rc != LITENPU_OK || !m1) {
        fprintf(stderr, "DISABLED m1 load failed rc=%d\n", rc);
        return 6;
    }
    if (litenpu_get_device_info(dev, &info_m1) != LITENPU_OK) return 6;
    uint64_t vram_m1 = info_base.mem_free_bytes - info_m1.mem_free_bytes;

    /* Expect >= 2x VRAM reduction when slot[3] is omitted; kernel PCIe BO
     * allocator may round each BO up to a 4 KiB page (<= 8 KiB across 2 BOs). */
    if (!(vram_m1 > 0ULL && vram_auto >= vram_m1 * 2ULL &&
          vram_m1 >= diag_m1.required_bytes &&
          vram_m1 <= diag_m1.required_bytes + 8192ULL)) {
        fprintf(stderr, "VRAM reduction check failed: auto=%llu m1=%llu diag_m1=%llu\n",
                (unsigned long long)vram_auto, (unsigned long long)vram_m1,
                (unsigned long long)diag_m1.required_bytes);
        return 7;
    }

    /* 3. Load M=32 sharing WEIGHTS/EPILOGUE BOs from M=1 -> 0 extra model VRAM */
    litenpu_model_t *m32 = NULL;
    litenpu_load_diag_t diag_m32;
    rc = litenpu_model_load_buffer_shared(dev, pkg_m32, len_m32, &cfg_hw, m1, &m32, &diag_m32);
    if (rc != LITENPU_OK || !m32) {
        fprintf(stderr, "shared m32 load failed rc=%d\n", rc);
        return 8;
    }
    if (litenpu_get_device_info(dev, &info_m32) != LITENPU_OK) return 8;
    uint64_t vram_m32_delta = info_m1.mem_free_bytes - info_m32.mem_free_bytes;
    if (diag_m32.required_bytes != 0ULL || vram_m32_delta != 0ULL) {
        fprintf(stderr, "shared m32 charged unexpected VRAM: diag=%llu delta=%llu\n",
                (unsigned long long)diag_m32.required_bytes,
                (unsigned long long)vram_m32_delta);
        return 9;
    }

    /* 4. Execute both M=1 and shared M=32 with 0-ULP verification */
    if (run_and_check_i8(m1, (const int8_t *)in1, 1, k_dim,
                         (const int8_t *)exp1, n_dim, "m1") != 0) {
        return 10;
    }
    if (run_and_check_i8(m32, (const int8_t *)in32, 32, k_dim,
                         (const int8_t *)exp32, n_dim, "m32_shared") != 0) {
        return 11;
    }

    /* 5. Negative guard: different weights must NOT borrow donor BO */
    litenpu_model_t *m_diff = NULL;
    litenpu_load_diag_t diag_diff;
    rc = litenpu_model_load_buffer_shared(dev, pkg_diff, len_diff, &cfg_hw, m1, &m_diff, &diag_diff);
    if (rc != LITENPU_OK || !m_diff || diag_diff.required_bytes == 0ULL) {
        fprintf(stderr, "diff weights guard failed rc=%d diag=%llu\n",
                rc, (unsigned long long)diag_diff.required_bytes);
        return 12;
    }
    if (run_and_check_i8(m_diff, (const int8_t *)in32, 32, k_dim,
                         (const int8_t *)exp_diff, n_dim, "m32_diff") != 0) {
        return 13;
    }
    litenpu_model_destroy(m_diff);

    /* 6. Negative guard: cross-device donor rejected */
    if (strncmp(uri, "mock://", 7) == 0) {
        rc = litenpu_open_uri(uri, &dcfg, &dev2);
        if (rc == LITENPU_OK && dev2 != NULL) {
            litenpu_model_t *m_bad = NULL;
            rc = litenpu_model_load_buffer_shared(dev2, pkg_m32, len_m32, &cfg_hw, m1, &m_bad, NULL);
            if (rc != LITENPU_ERR_INVALID_ARG || m_bad != NULL) {
                fprintf(stderr, "cross-device guard failed rc=%d\n", rc);
                return 14;
            }
            litenpu_close(dev2);
        }
    }

    /* 7. Reverse destroy order (donor BEFORE borrower) must remain lifetime-safe */
    litenpu_model_destroy(m1);
    if (run_and_check_i8(m32, (const int8_t *)in32, 32, k_dim,
                         (const int8_t *)exp32, n_dim, "m32_after_donor_destroy") != 0) {
        return 15;
    }
    litenpu_model_destroy(m32);

    if (litenpu_get_device_info(dev, &info_end) != LITENPU_OK) return 16;
    if (info_end.mem_free_bytes != info_base.mem_free_bytes) {
        fprintf(stderr, "VRAM leak after destroy: base=%llu end=%llu\n",
                (unsigned long long)info_base.mem_free_bytes,
                (unsigned long long)info_end.mem_free_bytes);
        return 17;
    }

    printf("PASS uri=%s vram_auto=%llu vram_m1=%llu vram_m32_shared_delta=%llu ratio=%.2fx\n",
           uri,
           (unsigned long long)vram_auto,
           (unsigned long long)vram_m1,
           (unsigned long long)vram_m32_delta,
           (double)vram_auto / (double)vram_m1);

    litenpu_close(dev);
    free(pkg_m1); free(pkg_m32); free(pkg_diff);
    free(in1); free(exp1); free(in32); free(exp32); free(exp_diff);
    return 0;
}
"""


class TestLlmVramSharing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_llm_vram_sharing"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.mock_lib_dir = cls.work / "driver_mock"
        cls.mock_lib_dir.mkdir(parents=True, exist_ok=True)

        env = get_tool_env()
        proc = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                f"OUT_DIR={cls.mock_lib_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                "all",
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"mock driver build failed:\n{proc.stdout}\n{proc.stderr}")

        cls.probe_src = cls.work / "probe.c"
        cls.probe_src.write_text(_C_PROBE, encoding="utf-8")

    def _compile_probe(self, lib_dir: Path, out_bin: Path) -> None:
        inc = get_driver_include_dir()
        cmd = [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{inc}",
            str(self.probe_src),
            f"-L{lib_dir}",
            f"-Wl,-rpath,{lib_dir}",
            "-llitenpu",
            "-pthread",
            "-lm",
            "-o",
            str(out_bin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=get_tool_env())
        self.assertEqual(proc.returncode, 0, f"probe compile failed:\n{proc.stdout}\n{proc.stderr}")

    def _run_suite_for_hw(self, hw_cfg: HardwareConfig, lib_dir: Path, uri: str, tag: str) -> None:
        rng = np.random.default_rng(42)
        k_dim, n_dim = 256, 512
        w1 = rng.integers(-64, 64, size=(n_dim, k_dim), dtype=np.int8)
        w2 = rng.integers(-64, 64, size=(n_dim, k_dim), dtype=np.int8)
        w_scale = np.full((n_dim,), 0.02, dtype=np.float32)
        bias = rng.uniform(-0.5, 0.5, size=(n_dim,)).astype(np.float32)

        m1_onnx = _build_qdq_gemm_onnx(1, k_dim, n_dim, w1, w_scale, bias)
        m32_onnx = _build_qdq_gemm_onnx(32, k_dim, n_dim, w1, w_scale, bias)
        m32_diff_onnx = _build_qdq_gemm_onnx(32, k_dim, n_dim, w2, w_scale, bias)

        pkg_m1 = pb.build_v6_package_from_onnx(m1_onnx, hw_config=hw_cfg).pkg_bytes
        pkg_m32 = pb.build_v6_package_from_onnx(m32_onnx, hw_config=hw_cfg).pkg_bytes
        pkg_diff = pb.build_v6_package_from_onnx(m32_diff_onnx, hw_config=hw_cfg).pkg_bytes

        in1 = rng.integers(-40, 40, size=(1, k_dim), dtype=np.int8)
        in32 = rng.integers(-40, 40, size=(32, k_dim), dtype=np.int8)
        exp1 = GoldenTileEmulator(pkg_m1, hw_config=hw_cfg).run(in1)
        exp32 = GoldenTileEmulator(pkg_m32, hw_config=hw_cfg).run(in32)
        exp_diff = GoldenTileEmulator(pkg_diff, hw_config=hw_cfg).run(in32)

        sub = self.work / tag
        sub.mkdir(parents=True, exist_ok=True)
        paths = {
            "m1": sub / "m1.pkg.bin",
            "m32": sub / "m32.pkg.bin",
            "diff": sub / "diff.pkg.bin",
            "in1": sub / "in1.bin",
            "exp1": sub / "exp1.bin",
            "in32": sub / "in32.bin",
            "exp32": sub / "exp32.bin",
            "exp_diff": sub / "exp_diff.bin",
        }
        paths["m1"].write_bytes(pkg_m1)
        paths["m32"].write_bytes(pkg_m32)
        paths["diff"].write_bytes(pkg_diff)
        paths["in1"].write_bytes(in1.tobytes())
        paths["exp1"].write_bytes(exp1.tobytes())
        paths["in32"].write_bytes(in32.tobytes())
        paths["exp32"].write_bytes(exp32.tobytes())
        paths["exp_diff"].write_bytes(exp_diff.tobytes())

        probe_bin = sub / "probe_bin"
        self._compile_probe(lib_dir, probe_bin)
        env = get_tool_env()
        if uri.startswith("mock://"):
            env["LITENPU_MOCK_TILE_M"] = str(hw_cfg.tile_m)
            env["LITENPU_MOCK_TILE_N"] = str(hw_cfg.tile_n)
            env["LITENPU_MOCK_TILE_K"] = str(hw_cfg.tile_k)
            env["LITENPU_MOCK_SIMD_K"] = str(hw_cfg.simd_k)
            env["LITENPU_MOCK_LANES_N"] = str(hw_cfg.lanes_n)
            env["LITENPU_MOCK_DMA_BYTES"] = str(hw_cfg.dma_bus_width // 8)
            env["LITENPU_MOCK_ONCHIP_BYTES"] = str(hw_cfg.onchip_arena_bytes)
            env["LITENPU_MOCK_FEATURE_MASK"] = str(int(hw_cfg.features))

        proc = subprocess.run(
            [
                str(probe_bin),
                uri,
                str(paths["m1"]),
                str(paths["m32"]),
                str(paths["diff"]),
                str(paths["in1"]),
                str(paths["exp1"]),
                str(paths["in32"]),
                str(paths["exp32"]),
                str(paths["exp_diff"]),
                str(k_dim),
                str(n_dim),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"probe ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS ", proc.stdout)

    def test_vram_1x_residency_and_sibling_sharing_mock(self) -> None:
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
        self._run_suite_for_hw(
            hw_cfg, self.mock_lib_dir, "mock://2?features=15&onchip_kb=64", "mock_default"
        )

    def test_vram_1x_residency_and_sibling_sharing_live_hw(self) -> None:
        hw_uri = os.environ.get("LITENPU_HW_URI", "").strip()
        hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
        if not hw_uri or not hw_dir:
            self.skipTest("set LITENPU_HW_URI and LITENPU_HW_BUILD_DIR for live FPGA check")
        hw_path = Path(hw_dir)
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_suite_for_hw(hw_cfg, hw_path, hw_uri, "live_hw")


if __name__ == "__main__":
    unittest.main()
