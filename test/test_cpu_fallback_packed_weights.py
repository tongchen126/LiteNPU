#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Regression tests for CPU-fallback packed-weight mapping (P6-CPU-FALLBACK-PACKED).

The v6 compiler always emits tile-packed weights for ``GEMM`` / ``CONV2D`` (W8,
W4, per-channel and group-quant) and ``DEPTHWISE_CONV2D`` even when the layer is
a CPU fallback (``HW_ACCELERATED == 0``).  ``CONV_TRANSPOSE2D`` instead emits a
raw per-output-channel weight layout (including the W4 group-header layout).

These tests compile representative CPU-fallback models, assert the compiler
emits genuine ``COMPUTE_CPU/CPU`` steps, and execute the compiled v6 package
through the public C API on the opt-in ``mock://`` backend with an
``auto_cpu`` context.  Every output byte is compared against the clean-room
``GoldenTileEmulator`` golden output (0-ULP).  A small low-level C probe also
verifies that direct ``litenpu_cpu_exec_op`` callers constructing descriptors
with ``weights_packed=false`` still consume raw weights unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import helper

from litenpu.common import (
    DType,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    LayerFlags,
    OpType,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.driver import (
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder
from test.harness.distributions import quantize_for_graph


_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = Path(get_build_dir("refactor", "P6", "CPU_FALLBACK_PACKED", "test_artifacts"))

_CFG_CORE = HardwareConfig(features="CORE_BASE", onchip_arena_bytes=65536)
_CFG_PW = HardwareConfig(features="POINTWISE", onchip_arena_bytes=65536)


# Focused model builders ---------------------------------------------------------------------------

def _conv_model(
    name: str,
    *,
    in_c: int = 16,
    out_c: int = 16,
    groups: int = 1,
    kh: int = 3,
    kw: int = 3,
    pad: int = 1,
    act_dtype: DType = DType.INT8,
    act: str | None = "relu",
    w_bits: int = 8,
    is_uint_w: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    seed: int = 11,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(name, act_dtype=act_dtype)
    in_zp = -4 if act_dtype == DType.INT8 else 128
    out_zp = -2 if act_dtype == DType.INT8 else 130
    x = b.qdq("X", "in", 0.03, in_zp)
    wdq, w_sc = b.weight_conv_4d(
        rng, "conv_w", out_c, in_c // groups, kh, kw,
        w_bits=w_bits, is_uint=is_uint_w, group_size=group_size, asym_zp=asym_w_zp,
    )
    bdq = b.bias_dq(rng, "conv_b", out_c, 0.03, w_sc)
    out_h = (4 + 2 * pad - (kh - 1) - 1) + 1
    out_w = (4 + 2 * pad - (kw - 1) - 1) + 1
    b.nodes.append(helper.make_node(
        "Conv", [x, wdq, bdq], ["conv_raw"],
        kernel_shape=[kh, kw], strides=[1, 1], pads=[pad, pad, pad, pad],
        dilations=[1, 1], group=groups, name="conv0",
    ))
    cur = "conv_raw"
    if act == "relu":
        b.nodes.append(helper.make_node("Relu", [cur], ["act_raw"], name="act0"))
        cur = "act_raw"
    elif act == "clip":
        lo = b.const("clip_min", np.float32(-1.0))
        hi = b.const("clip_max", np.float32(1.0))
        b.nodes.append(helper.make_node("Clip", [cur, lo, hi], ["act_raw"], name="act0"))
        cur = "act_raw"
    elif act == "sigmoid":
        b.nodes.append(helper.make_node("Sigmoid", [cur], ["act_raw"], name="act0"))
        cur = "act_raw"
    elif act not in (None, "none"):
        raise ValueError(f"unsupported test activation {act!r}")
    y = b.qdq(cur, "out", 0.035, out_zp)
    return b.finalize("X", (1, in_c, 4, 4), y, (1, out_c, out_h, out_w))


def _gemm_model(
    name: str,
    *,
    k_cols: int = 16,
    n_cols: int = 16,
    act_dtype: DType = DType.INT8,
    act: str | None = None,
    w_bits: int = 8,
    is_uint_w: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    seed: int = 14,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(name, act_dtype=act_dtype)
    in_zp = -4 if act_dtype == DType.INT8 else 128
    out_zp = -2 if act_dtype == DType.INT8 else 130
    in_shp = (1, k_cols) if w_bits == 8 else (1, 1, k_cols)
    out_shp = (1, n_cols) if w_bits == 8 else (1, 1, n_cols)
    x = b.qdq("X", "in", 0.03, in_zp)
    out = b.linear(
        rng, x, "fc", k_cols, n_cols,
        in_scale=0.03, out_scale=0.035, out_zp=out_zp, act=act,
        w_bits=w_bits, is_uint_w=is_uint_w, group_size=group_size,
        asym_w_zp=asym_w_zp,
    )
    return b.finalize("X", in_shp, out, out_shp)


def _deconv_group2_model(
    *,
    act_dtype: DType = DType.INT8,
    is_uint_w: bool = False,
    asym_w_zp: bool = False,
    act: str | None = "relu",
    seed: int = 218,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(f"deconv_g2_{act_dtype.name.lower()}", act_dtype=act_dtype)
    in_zp = -4 if act_dtype == DType.INT8 else 128
    out_zp = -2 if act_dtype == DType.INT8 else 130
    x = b.qdq("X", "in", 0.03, in_zp)
    in_c, out_c, groups = 16, 16, 2
    wdq, _w_sc = b.weight_conv_4d(
        rng, "dc_w", in_c, out_c // groups, 3, 3,
        w_bits=8, is_uint=is_uint_w, asym_zp=asym_w_zp, quant_axis=1,
    )
    b.nodes.append(helper.make_node(
        "ConvTranspose", [x, wdq], ["dc_raw"],
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
        group=groups, name="dc0",
    ))
    cur = "dc_raw"
    if act == "relu":
        b.nodes.append(helper.make_node("Relu", [cur], ["act_raw"], name="act0"))
        cur = "act_raw"
    elif act == "sigmoid":
        b.nodes.append(helper.make_node("Sigmoid", [cur], ["act_raw"], name="act0"))
        cur = "act_raw"
    elif act not in (None, "none"):
        raise ValueError(f"unsupported test activation {act!r}")
    y = b.qdq(cur, "out", 0.035, out_zp)
    return b.finalize("X", (1, in_c, 4, 4), y, (1, out_c, 4, 4))


# Minimal public C runtime probe (manifest-driven) ------------------------------------------------

_RUNTIME_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu.h"

static uint8_t *read_file(const char *path, size_t *len_out)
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

static void make_view(
    litenpu_tensor_view_t   *view,
    const litenpu_io_info_t *info,
    void                    *data)
{
    uint32_t d;
    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (uint32_t)info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
}

int main(int argc, char **argv)
{
    FILE *mf;
    char line[4096];
    int failures = 0;
    int cases = 0;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <manifest.txt>\n", argv[0]);
        return 2;
    }
    mf = fopen(argv[1], "r");
    if (mf == NULL) return 3;
    while (fgets(line, sizeof(line), mf) != NULL) {
        char *tok[16];
        int nt = 0;
        char *p = line;
        size_t len = strlen(line);
        const char *tag;
        const char *uri;
        const char *pkgp;
        const char *inp;
        const char *refp;
        int pol;
        uint32_t exp_req, exp_total, exp_hw, exp_cpu, exp_ok;
        size_t plen = 0u, ilen = 0u, rlen = 0u;
        uint8_t *pkg = NULL, *in_data = NULL, *ref = NULL, *out = NULL;
        litenpu_device_t *dev = NULL;
        litenpu_model_t *model = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_model_cfg_t mcfg;
        litenpu_context_cfg_t ccfg;
        litenpu_model_info_t minfo;
        litenpu_io_info_t iinfo, oinfo;
        litenpu_tensor_view_t iv, ov;
        litenpu_run_stats_t stats;
        int rc = 0;
        int ok = 1;

        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0u || line[0] == '#') continue;
        while (*p != '\0' && nt < 16) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            tok[nt++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') ++p;
            if (*p != '\0') *p++ = '\0';
        }
        if (nt == 0) continue;
        if (strcmp(tok[0], "RUN") != 0 || nt != 12) {
            fprintf(stderr, "FAIL malformed manifest line\n");
            failures++;
            cases++;
            continue;
        }
        uri = tok[1];
        pkgp = tok[2];
        pol = atoi(tok[3]);
        inp = tok[4];
        refp = tok[5];
        tag = tok[6];
        exp_req = (uint32_t)strtoul(tok[7], NULL, 0);
        exp_total = (uint32_t)strtoul(tok[8], NULL, 0);
        exp_hw = (uint32_t)strtoul(tok[9], NULL, 0);
        exp_cpu = (uint32_t)strtoul(tok[10], NULL, 0);
        exp_ok = (uint32_t)strtoul(tok[11], NULL, 0);

        pkg = read_file(pkgp, &plen);
        in_data = read_file(inp, &ilen);
        ref = read_file(refp, &rlen);
        if (pkg == NULL || in_data == NULL || ref == NULL) {
            fprintf(stderr, "FAIL %s read\n", tag);
            failures++;
            cases++;
            goto done;
        }
        rc = litenpu_open_uri(uri, NULL, &dev);
        if (rc != LITENPU_OK || dev == NULL) {
            fprintf(stderr, "FAIL %s open rc=%d\n", tag, rc);
            failures++;
            ok = 0;
        }
        if (ok) {
            litenpu_model_cfg_init_default(&mcfg);
            mcfg.fallback_policy = (litenpu_fallback_policy_t)pol;
            rc = litenpu_model_load_buffer(dev, pkg, plen, &mcfg, &model);
            if (rc != LITENPU_OK || model == NULL) {
                fprintf(stderr, "FAIL %s load rc=%d\n", tag, rc);
                failures++;
                ok = 0;
            }
        }
        if (ok) {
            memset(&minfo, 0, sizeof(minfo));
            rc = litenpu_model_get_info(model, &minfo);
            if (rc != LITENPU_OK || minfo.required_features != exp_req ||
                minfo.num_layers != exp_total || minfo.num_inputs != 1u ||
                minfo.num_outputs != 1u) {
                fprintf(stderr,
                        "FAIL %s info rc=%d req=%u/%u layers=%u/%u io=%u/%u\n",
                        tag, rc, minfo.required_features, exp_req,
                        minfo.num_layers, exp_total,
                        minfo.num_inputs, minfo.num_outputs);
                failures++;
                ok = 0;
            }
        }
        if (ok) {
            litenpu_context_cfg_init_default(&ccfg);
            ccfg.fallback_policy = (litenpu_fallback_policy_t)pol;
            rc = litenpu_model_create_context(model, &ccfg, &ctx);
            if (rc != LITENPU_OK || ctx == NULL) {
                fprintf(stderr, "FAIL %s ctx rc=%d\n", tag, rc);
                failures++;
                ok = 0;
            }
        }
        if (ok) {
            rc = litenpu_model_get_input_info(model, 0u, &iinfo);
            if (rc == LITENPU_OK) rc = litenpu_model_get_output_info(model, 0u, &oinfo);
            if (rc != LITENPU_OK || (size_t)iinfo.byte_size != ilen ||
                (size_t)oinfo.byte_size != rlen) {
                fprintf(stderr,
                        "FAIL %s io rc=%d in=%u/%zu out=%u/%zu\n",
                        tag, rc, iinfo.byte_size, ilen, oinfo.byte_size, rlen);
                failures++;
                ok = 0;
            }
        }
        if (ok) {
            out = (uint8_t *)malloc(rlen > 0u ? rlen : 1u);
            if (out == NULL) {
                failures++;
                ok = 0;
            } else {
                memset(out, 0xA5, rlen);
                make_view(&iv, &iinfo, in_data);
                make_view(&ov, &oinfo, out);
                memset(&stats, 0, sizeof(stats));
                rc = litenpu_context_run(ctx, &iv, 1u, &ov, 1u, &stats);
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "FAIL %s run rc=%d err=%s\n",
                            tag, rc, litenpu_context_last_error(ctx));
                    failures++;
                    ok = 0;
                }
            }
        }
        if (ok) {
            if (stats.total_layers != exp_total || stats.hw_layers != exp_hw ||
                stats.cpu_fallback_layers != exp_cpu || stats.logical_ops == 0ULL) {
                fprintf(stderr,
                        "FAIL %s stats total=%u/%u hw=%u/%u cpu=%u/%u logical=%llu\n",
                        tag, stats.total_layers, exp_total,
                        stats.hw_layers, exp_hw,
                        stats.cpu_fallback_layers, exp_cpu,
                        (unsigned long long)stats.logical_ops);
                failures++;
                ok = 0;
            }
        }
        if (ok && memcmp(out, ref, rlen) != 0) {
            size_t i, diffs = 0u;
            for (i = 0u; i < rlen; ++i) {
                if (out[i] != ref[i]) diffs++;
            }
            fprintf(stderr, "FAIL %s 0-ULP mismatch diffs=%zu/%zu\n", tag, diffs, rlen);
            failures++;
            ok = 0;
        }
        if (ok) {
            cases++;
            printf("PASS RUN tag=%s\n", tag);
        } else {
            cases++;
            (void)exp_ok;
        }
    done:
        free(out); free(pkg); free(in_data); free(ref);
        if (ctx != NULL) litenpu_context_destroy(ctx);
        if (model != NULL) litenpu_model_destroy(model);
        if (dev != NULL) litenpu_close(dev);
    }
    fclose(mf);
    if (failures != 0) {
        fprintf(stderr, "FAIL total=%d failures=%d\n", cases, failures);
        return 1;
    }
    printf("PASS total=%d\n", cases);
    return 0;
}
"""

# Low-level raw-weight API probe (`litenpu_cpu_exec_op` with `weights_packed=false`).
_RAW_API_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "litenpu_types.h"
#include "litenpu_cmd_builder.h"

int main(void)
{
    int8_t x[16];
    int8_t w[16 * 16];
    int8_t y[16];
    uint8_t epi[12];
    litenpu_cpu_op_desc_t op;
    int n, k, rc;

    for (k = 0; k < 16; ++k) {
        x[k] = (int8_t)(((k % 3) - 1));
    }
    for (n = 0; n < 16; ++n) {
        for (k = 0; k < 16; ++k) {
            w[n * 16 + k] = (int8_t)(((n + k) % 7) - 3);
        }
    }
    memset(y, 0, sizeof(y));
    memset(epi, 0, sizeof(epi));
    epi[4] = 1u; /* mult = 1, rshift = 0, effective_bias = 0, w_zp = 0 */
    memset(&op, 0, sizeof(op));
    op.op_type        = LITENPU_OP_GEMM;
    op.in1            = x;
    op.weights        = w;
    op.epilogue       = epi;
    op.out            = y;
    op.batch          = 1u;
    op.in_h           = 1u;
    op.in_w           = 1u;
    op.in_c           = 16u;
    op.out_h          = 1u;
    op.out_w          = 1u;
    op.out_c          = 16u;
    op.in1_row_stride = 16u;
    op.out_row_stride = 16u;
    op.in1_dtype      = LITENPU_DTYPE_INT8;
    op.w_dtype        = LITENPU_DTYPE_INT8;
    op.out_dtype      = LITENPU_DTYPE_INT8;
    op.pre_lut_dtype  = LITENPU_DTYPE_INT8;
    op.clamp_min      = -128;
    op.clamp_max      = 127;
    op.weights_packed = false;
    op.per_channel    = false;

    rc = litenpu_cpu_exec_op(&op);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "FAIL raw_api rc=%d\n", rc);
        return 1;
    }
    for (n = 0; n < 16; ++n) {
        int32_t acc = 0;
        int32_t v;
        for (k = 0; k < 16; ++k) {
            acc += (int32_t)x[k] * (int32_t)w[n * 16 + k];
        }
        v = acc;
        if (v < -128) v = -128;
        if (v > 127) v = 127;
        if ((int32_t)y[n] != v) {
            fprintf(stderr, "FAIL raw_api n=%d got=%d exp=%d\n",
                    n, (int)y[n], (int)v);
            return 1;
        }
    }
    printf("PASS raw_api\n");
    return 0;
}
"""


class TestCpuFallbackPackedWeights(unittest.TestCase):
    """Public mock runtime + low-level raw API regression coverage."""

    _probe: Path | None = None
    _raw_probe: Path | None = None
    _build_note: str = ""
    _fixture_cache: dict[str, tuple] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cc = shutil.which(os.environ.get("CC", "").strip() or "gcc")
        if cc is None or shutil.which("make") is None:
            cls._build_note = "host C compiler / make unavailable"
            return
        work = _WORK_DIR / "runtime_mock"
        work.mkdir(parents=True, exist_ok=True)
        driver_dir = work / "driver_mock"
        env = get_tool_env(include_vivado=False)
        proc = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"), "all",
                f"CC={cc}",
                f"OUT_DIR={driver_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        lib = driver_dir / "liblitenpu.a"
        if proc.returncode != 0 or not lib.is_file():
            cls._build_note = (
                f"mock driver build failed:\n{proc.stdout}\n{proc.stderr}"
            )
            return
        probe_src = work / "cpu_fallback_packed_probe.c"
        probe_bin = work / "cpu_fallback_packed_probe"
        probe_src.write_text(_RUNTIME_PROBE_C, encoding="utf-8")
        comp = subprocess.run(
            [
                cc, "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                f"-I{get_driver_include_dir()}", str(probe_src), str(lib),
                "-pthread", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if comp.returncode != 0 or not probe_bin.is_file():
            cls._build_note = (
                f"runtime probe compile failed:\n{comp.stdout}\n{comp.stderr}"
            )
            return
        cls._probe = probe_bin

        raw_src = work / "raw_weight_api_probe.c"
        raw_bin = work / "raw_weight_api_probe"
        raw_src.write_text(_RAW_API_PROBE_C, encoding="utf-8")
        raw_comp = subprocess.run(
            [
                cc, "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                str(raw_src), str(lib), "-pthread", "-lm", "-o", str(raw_bin),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if raw_comp.returncode != 0 or not raw_bin.is_file():
            cls._build_note = (
                "raw API probe compile failed:\n"
                f"{raw_comp.stdout}\n{raw_comp.stderr}"
            )
            return
        cls._raw_probe = raw_bin

    def _probe_or_fail(self) -> Path:
        if self._probe is None:
            if self._build_note and not self._build_note.startswith("host C compiler"):
                self.fail(self._build_note)
            self.skipTest(self._build_note or "runtime mock probe unavailable")
        return self._probe

    def _raw_probe_or_fail(self) -> Path:
        if self._raw_probe is None:
            if self._build_note and not self._build_note.startswith("host C compiler"):
                self.fail(self._build_note)
            self.skipTest(self._build_note or "raw API probe unavailable")
        return self._raw_probe

    def _prepare_case(
        self,
        name: str,
        build_model,
        cfg: HardwareConfig,
        seed: int,
    ) -> tuple[Path, Path, Path, object, int, int]:
        cached = self._fixture_cache.get(name)
        if cached is not None:
            return cached
        model = build_model()
        comp = compile_onnx_to_package(model, hw_config=cfg)
        case_dir = _WORK_DIR / "runtime_mock" / "fixtures" / name
        case_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        shape = tuple(int(x) for x in (
            comp.graph_ir.input_nchw_shape or comp.graph_ir.input_tensor.shape
        ))
        x_fp = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        q_in = quantize_for_graph(comp.graph_ir, x_fp)
        in_rec = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_INPUT)
        out_rec = next(r for r in comp.io_bindings if int(r.direction) == IO_DIR_OUTPUT)
        self.assertEqual(int(q_in.nbytes), int(in_rec.byte_size))
        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg)
        ref = np.ascontiguousarray(emu.run(q_in)).view(np.uint8).reshape(-1)
        self.assertEqual(int(ref.size), int(out_rec.byte_size))
        pkg_path = case_dir / "pkg.bin"
        in_path = case_dir / "in.bin"
        ref_path = case_dir / "ref.bin"
        pkg_path.write_bytes(comp.pkg_bytes)
        in_path.write_bytes(
            np.ascontiguousarray(q_in).view(np.uint8).reshape(-1).tobytes()
        )
        ref_path.write_bytes(ref.tobytes())
        hw_layers = sum(
            1 for s in comp.parsed.steps
            if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
        )
        cpu_layers = sum(
            1 for s in comp.parsed.steps
            if int(s.kind) == int(ps.StepKind.COMPUTE_CPU)
        )
        result = (pkg_path, in_path, ref_path, comp, hw_layers, cpu_layers)
        self._fixture_cache[name] = result
        return result

    def _assert_cpu_fallback_compiled(
        self,
        comp,
        *,
        op_type: OpType,
        required_flags: int = 0,
        forbidden_flags: int = 0,
        exact_flags: int | None = None,
    ) -> None:
        self.assertEqual(len(comp.lowered.effective_layers), 1)
        self.assertEqual(len(comp.parsed.steps), 1)
        layer = comp.lowered.effective_layers[0]
        desc = comp.lowered.layer_descs[0]
        step = comp.parsed.steps[0]
        self.assertEqual(int(layer.op_type), int(op_type))
        self.assertEqual(int(desc.op_type), int(op_type))
        self.assertEqual(int(step.kind), int(ps.StepKind.COMPUTE_CPU))
        self.assertEqual(int(step.engine_id), int(ps.EngineId.CPU))
        flags = int(desc.flags)
        self.assertEqual(flags & int(LayerFlags.HW_ACCELERATED), 0)
        self.assertEqual(flags & forbidden_flags, 0)
        self.assertEqual(flags & required_flags, required_flags)
        if exact_flags is not None:
            self.assertEqual(flags, exact_flags)
        self.assertEqual(int(comp.required_features), 0)

    def _run_specs(self, specs: list[tuple]) -> None:
        probe = self._probe_or_fail()
        manifest_lines: list[str] = []
        tags: list[str] = []
        for spec in specs:
            (
                tag, name, build_model, cfg, seed,
                op_type, required_flags, forbidden_flags, exact_flags,
            ) = spec
            pkg, inp, refp, comp, hw, cpu = self._prepare_case(
                name, build_model, cfg, seed
            )
            self._assert_cpu_fallback_compiled(
                comp,
                op_type=op_type,
                required_flags=required_flags,
                forbidden_flags=forbidden_flags,
                exact_flags=exact_flags,
            )
            self.assertGreater(cpu, 0)
            self.assertEqual(hw, 0)
            uri = f"mock://?features=0x{int(cfg.feature_mask):x}&onchip_kb=64"
            manifest_lines.append(
                f"RUN {uri} {pkg} 0 {inp} {refp} {tag} "
                f"{int(comp.required_features)} {len(comp.parsed.steps)} "
                f"{hw} {cpu} 1"
            )
            tags.append(tag)
        manifest_path = _WORK_DIR / "runtime_mock" / "manifest.txt"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(probe), str(manifest_path)],
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"CPU fallback packed-weight probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        for tag in tags:
            self.assertIn(f"PASS RUN tag={tag}", proc.stdout)
        self.assertIn(f"PASS total={len(tags)}", proc.stdout)

    # Tests ---------------------------------------------------------------------------------

    def test_01_reported_uint8_conv3x3_relu_core_base_auto_cpu_0ulp(self) -> None:
        self._run_specs([
            (
                "uint8_conv3x3_relu_core",
                "uint8_conv3x3_relu_core",
                lambda: _conv_model(
                    "conv3x3_relu", act_dtype=DType.UINT8, kh=3, kw=3, pad=1, act="relu",
                ),
                _CFG_CORE,
                101,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
        ])

    def test_02_uint8_conv1x1_clip_core_base_auto_cpu_0ulp(self) -> None:
        self._run_specs([
            (
                "uint8_conv1x1_clip_core",
                "uint8_conv1x1_clip_core",
                lambda: _conv_model(
                    "conv1x1_clip", act_dtype=DType.UINT8, kh=1, kw=1, pad=0, act="clip",
                ),
                _CFG_CORE,
                102,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
            (
                "uint8_conv3x3_uintw_out12_core",
                "uint8_conv3x3_uintw_out12_core",
                lambda: _conv_model(
                    "conv3x3_uintw_out12", out_c=12, act_dtype=DType.UINT8,
                    is_uint_w=True, kh=3, kw=3, pad=1, act="relu",
                ),
                _CFG_CORE,
                103,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
        ])

    def test_03_grouped_and_depthwise_cpu_fallback_0ulp(self) -> None:
        self._run_specs([
            (
                "int8_conv_group2_asym_core",
                "int8_conv_group2_asym_core",
                lambda: _conv_model(
                    "conv_group2_asym", groups=2, act_dtype=DType.INT8,
                    asym_w_zp=True, kh=3, kw=3, pad=1, act="relu",
                ),
                _CFG_CORE,
                106,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
            ),
            (
                "uint8_conv_group2_out12_core",
                "uint8_conv_group2_out12_core",
                lambda: _conv_model(
                    "conv_group2_uint8_out12", out_c=12, groups=2,
                    act_dtype=DType.UINT8, kh=3, kw=3, pad=1, act="clip",
                ),
                _CFG_CORE,
                107,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
            (
                "int8_dwconv_asym_core",
                "int8_dwconv_asym_core",
                lambda: _conv_model(
                    "dwconv_asym", groups=16, act_dtype=DType.INT8,
                    asym_w_zp=True, kh=3, kw=3, pad=1, act="relu",
                ),
                _CFG_CORE,
                110,
                OpType.DEPTHWISE_CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
            ),
            (
                "uint8_dwconv_uintw_asym_core",
                "uint8_dwconv_uintw_asym_core",
                lambda: _conv_model(
                    "dwconv_u8_u8asym", groups=16, act_dtype=DType.UINT8,
                    is_uint_w=True, asym_w_zp=True, kh=3, kw=3, pad=1, act="relu",
                ),
                _CFG_CORE,
                213,
                OpType.DEPTHWISE_CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
            ),
        ])

    def test_04_gemm_cpu_fallback_0ulp(self) -> None:
        self._run_specs([
            (
                "uint8_matmul_add_bias_core",
                "uint8_matmul_add_bias_core",
                lambda: _gemm_model(
                    "matmul_add_bias_uint8", act_dtype=DType.UINT8, act=None,
                ),
                _CFG_CORE,
                111,
                OpType.GEMM,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
            (
                "uint8_gemm_k33n13_core",
                "uint8_gemm_k33n13_core",
                lambda: _gemm_model(
                    "gemm_k33n13", k_cols=33, n_cols=13,
                    act_dtype=DType.UINT8, act="relu",
                ),
                _CFG_CORE,
                203,
                OpType.GEMM,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
        ])

    def test_05_w4_packed_cpu_fallback_per_channel_and_group_quant_0ulp(self) -> None:
        self._run_specs([
            (
                "int4_conv_pc_core",
                "int4_conv_pc_core",
                lambda: _conv_model(
                    "conv_i4_pc", act_dtype=DType.INT8, w_bits=4,
                    kh=1, kw=1, pad=0, act="relu",
                ),
                _CFG_CORE,
                114,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ),
                0,
                int(LayerFlags.PER_CHANNEL_REQ),
            ),
            (
                "uint4_conv_pc_asym_core",
                "uint4_conv_pc_asym_core",
                lambda: _conv_model(
                    "conv_u4_pc_asym", act_dtype=DType.INT8, w_bits=4,
                    is_uint_w=True, asym_w_zp=True, kh=1, kw=1, pad=0, act=None,
                ),
                _CFG_CORE,
                115,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
            ),
            (
                "int4_conv_group_quant_g2_core",
                "int4_conv_group_quant_g2_core",
                lambda: _conv_model(
                    "conv_i4_grp16_g2", in_c=32, out_c=12, groups=2,
                    act_dtype=DType.INT8, w_bits=4, group_size=16,
                    kh=1, kw=1, pad=0, act=None,
                ),
                _CFG_CORE,
                210,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.GROUP_QUANT),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.GROUP_QUANT),
            ),
            (
                "uint4_gemm_group_quant_k64n13_core",
                "uint4_gemm_group_quant_k64n13_core",
                lambda: _gemm_model(
                    "gemm_u4_grp16_k64n13", k_cols=64, n_cols=13,
                    act_dtype=DType.INT8, w_bits=4, is_uint_w=True,
                    group_size=16, asym_w_zp=True, act=None,
                ),
                _CFG_CORE,
                208,
                OpType.GEMM,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.GROUP_QUANT),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.GROUP_QUANT),
            ),
        ])

    def test_06_fused_lut_and_deconv_cpu_fallback_0ulp(self) -> None:
        self._run_specs([
            (
                "int4_conv_fused_lut_pw",
                "int4_conv_fused_lut_pw",
                lambda: _conv_model(
                    "conv_i4_fused_lut", act_dtype=DType.INT8, w_bits=4,
                    kh=1, kw=1, pad=0, act="sigmoid",
                ),
                _CFG_PW,
                123,
                OpType.CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.FUSED_LUT),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.FUSED_LUT),
            ),
            (
                "int8_dwconv_fused_lut_out8_pw",
                "int8_dwconv_fused_lut_out8_pw",
                lambda: _conv_model(
                    "dwconv_fused_lut_out8", in_c=8, out_c=8, groups=8,
                    act_dtype=DType.INT8, kh=3, kw=3, pad=1, act="sigmoid",
                ),
                _CFG_PW,
                214,
                OpType.DEPTHWISE_CONV2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.FUSED_LUT),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.FUSED_LUT),
            ),
            (
                "deconv_group2_uint8_core",
                "deconv_group2_uint8_core",
                lambda: _deconv_group2_model(
                    act_dtype=DType.UINT8, is_uint_w=True, asym_w_zp=True,
                    act="relu", seed=218,
                ),
                _CFG_CORE,
                218,
                OpType.CONV_TRANSPOSE2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.ASYM_WEIGHT_ZP),
            ),
            (
                "deconv_group2_int8_fused_lut_pw",
                "deconv_group2_int8_fused_lut_pw",
                lambda: _deconv_group2_model(
                    act_dtype=DType.INT8, act="sigmoid", seed=223,
                ),
                _CFG_PW,
                223,
                OpType.CONV_TRANSPOSE2D,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.FUSED_LUT),
                0,
                int(LayerFlags.PER_CHANNEL_REQ) | int(LayerFlags.FUSED_LUT),
            ),
        ])

    def test_07_low_level_raw_weight_descriptor_api_preserved(self) -> None:
        raw_probe = self._raw_probe_or_fail()
        proc = subprocess.run(
            [str(raw_probe)],
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"raw weight API probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS raw_api", proc.stdout)


if __name__ == "__main__":
    unittest.main()
