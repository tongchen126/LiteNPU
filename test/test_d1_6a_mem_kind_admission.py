#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.6a + L1.2a-1 tests: explicit `memory_kind` consumption &
deterministic `DEVICE_ONLY` pre-submit admission/rejection matrix.

Builds a standalone C99 test harness against the real `driver/common/` runtime
and `backend_mock.c` (resolved from canonical `driver/sources.mk`, compiled
with `-Wall -Wextra -Werror` under `${LITENPU_BUILD_DIR:-build}/stage1_builds/test_d1_6a`),
and verifies against real compiled v6 packages + `GoldenTileEmulator`:
  1. `DEVICE_ONLY` BO (and subviews) report `host_ptr == NULL`,
     `litenpu_bo_memory_kind() == LITENPU_MEM_KIND_DEVICE_ONLY`,
     `litenpu_bo_is_device_only() == true`, support `bo_write`/`bo_read`, and
     reject `bo_sync*` with `LITENPU_ERR_UNSUPPORTED_OP`.
  2. Deterministic pre-submit rejection (non-crash, `LITENPU_ERR_UNSUPPORTED_OP`,
     clear `last_error`, zero submitted HW jobs) across the complete matrix:
     - Host-staging required paths (strided pack/unpack, overlapping
       input/output BO, padded-row canonicalization; native contiguous RAW
       `DEVICE_ONLY` direct-IO succeeds 0-ULP after D1.7)
     - Host quantization / dequantization (FP32 input/output, including after
       warming the shape cache with identical `HOST_VISIBLE` FP32 views)
     - Host layout transform (`NCHW`/`LOGICAL`) and input prepack (`CH_PAD_NHWC`
       logical and native storage views)
     - CPU fallback models (hybrid `HW -> COMPUTE_CPU -> HW`) and `FORCE_CPU`
     - `STATE_INOUT` bound to `DEVICE_ONLY` (both view-validation APIs and a
       full validated v6 package through context/session/runner)
  3. Malformed / invalid BO classifications (`DEVICE_ONLY` + `view.data != NULL`,
     unaligned `bo_offset`, `ONCHIP`, `MODEL_OWNED`, `IMPORTED_DMABUF`).
  4. Existing `HOST_VISIBLE` execution paths stay 0-ULP green across all models.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import glob
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (  # noqa: E402
    GoldenTileEmulator,
    compile_onnx_to_package,
)
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder  # noqa: E402


_WORK_ROOT = get_build_dir("stage1_builds", "test_d1_6a")
_DRIVER_DIR = Path(get_driver_dir())
_SOURCES_MK = _DRIVER_DIR / "sources.mk"


def _find_cc(path: str | None = None) -> str:
    candidate = os.environ.get("CC", "").strip()
    if candidate:
        resolved = shutil.which(candidate, path=path)
        if resolved is None:
            raise RuntimeError(f"CC={candidate!r} not found (no silent skip)")
        return resolved
    for name in ("gcc", "cc", "clang"):
        resolved = shutil.which(name, path=path)
        if resolved is not None:
            return resolved
    raise RuntimeError("Host C compiler (CC / gcc) required (no silent skip)")


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve a make source variable from canonical `driver/sources.mk`."""
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"canonical driver source manifest missing: {_SOURCES_MK}")
    clean_lines: list[str] = []
    for raw in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            clean_lines.append("")
        else:
            clean_lines.append(raw.split("#", 1)[0])
    text = "\n".join(clean_lines).replace("\\\n", " ")
    match = re.search(
        rf"(?m)^\s*{re.escape(var_name)}\s*(?::=|\+=|=)\s*(.*)$",
        text,
    )
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    expr = match.group(1).strip().replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))

    def _expand_wildcard(m: re.Match[str]) -> str:
        expanded = sorted(glob.glob(m.group(1)))
        if not expanded:
            raise AssertionError(f"{var_name} wildcard matched no sources: {m.group(1)}")
        return " ".join(expanded)

    expr = re.sub(r"\$\(wildcard\s+([^()]+)\)", _expand_wildcard, expr)
    expr = re.sub(
        r"\$\(sort\s+([^()]*)\)",
        lambda m: " ".join(sorted(m.group(1).split())),
        expr,
    )
    sources: list[Path] = []
    for token in expr.split():
        p = Path(token)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if not p.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {p}")
        if p not in sources:
            sources.append(p)
    if not sources:
        raise AssertionError(f"{_SOURCES_MK} missing non-empty {var_name}")
    return sources


@dataclass(frozen=True)
class _CompiledFixture:
    name: str
    pkg: Path
    in_bytes: Path
    exp_bytes: Path
    in_size: int
    out_size: int


def _build_state_inout_v6_pkg(base_pkg: bytes) -> bytes:
    """Create a validated v6 package from `base_pkg` with an added `STATE_INOUT` IO record."""
    parsed = ps.parse_v6_package(base_pkg, validate=True)
    consts = parsed.constants
    ch = pp.unpack_constants_header(consts)

    weights = consts[ch.weights_offset : ch.weights_offset + ch.weights_size]
    epilogue = consts[ch.epilogue_offset : ch.epilogue_offset + ch.epilogue_size]
    params = consts[ch.params_offset : ch.params_offset + ch.params_size]
    aux = consts[ch.aux_offset : ch.aux_offset + ch.aux_size]
    op_records = consts[ch.op_records_offset : ch.op_records_offset + ch.op_records_size]
    io_raw = consts[ch.io_records_offset : ch.io_records_offset + ch.io_records_size]

    state_rec = pp.V6IoRecord(
        direction=2,  # LITENPU_IO_DIR_STATE_INOUT
        dtype=int(DType.INT8),
        zp=0,
        ndim=2,
        arena_offset=0,
        byte_size=64,
        row_stride_bytes=16,
        scale=1.0,
        shape0=4,
        shape1=16,
        shape2=1,
        shape3=1,
        name="state_kv",
        layout=0,
        prepack_kind=0,
        prepack_pad_value=0,
        prepack_flags=0,
    )
    new_io_raw = io_raw + pp.pack_v6_io_records((state_rec,))
    new_consts, new_ch = pp.build_constants_image(
        weights=weights,
        epilogue=epilogue,
        params=params,
        aux=aux,
        op_records=op_records,
        io_records=new_io_raw,
    )
    if new_ch.op_records_offset != ch.op_records_offset:
        raise RuntimeError(
            f"Unexpected op_records_offset shift: {ch.op_records_offset} -> {new_ch.op_records_offset}"
        )

    old_plan = parsed.plan
    new_plan = ps.Plan(
        tensors=parsed.tensors,
        steps=parsed.steps,
        buffers=parsed.buffers,
        relocs=parsed.relocs,
        names=parsed.names,
        templates=parsed.templates,
        constants=new_consts,
        num_inputs=int(old_plan.num_inputs) + 1,
        num_outputs=int(old_plan.num_outputs) + 1,
        num_io=int(old_plan.num_io) + 1,
        total_arena_bytes=int(old_plan.total_arena_bytes),
        total_onchip_bytes=int(old_plan.total_onchip_bytes),
        workspace_bytes=int(old_plan.workspace_bytes),
        max_pipe_depth=int(old_plan.max_pipe_depth),
        tile_count_total=int(old_plan.tile_count_total),
        diagnostics_flags=int(old_plan.diagnostics_flags),
        source_op_count=int(old_plan.source_op_count),
    )
    pkg_out = ps.serialize_v6_package(
        new_plan,
        hw_geometry=parsed.header.hw_geometry,
        required_features=int(parsed.header.required_features),
        flags=int(parsed.header.flags),
        plan_flags=int(old_plan.flags),
    )
    # Sanity-verify roundtrip parse.
    ps.parse_v6_package(pkg_out, validate=True)
    return pkg_out


def _compile_fixtures(root: Path) -> dict[str, _CompiledFixture]:
    root.mkdir(parents=True, exist_ok=True)
    cfg_full = HardwareConfig(features=HWFeature.FULL)
    cfg_cnn = HardwareConfig(features=HWFeature.CNN)
    out: dict[str, _CompiledFixture] = {}

    # 1. Pure-HW single-segment INT8 GEMM (64B aligned, 128B in / 128B out).
    rng = np.random.default_rng(202612281)
    b = OnnxQDQGraphBuilder("d16a_direct_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp = compile_onnx_to_package(m, hw_config=cfg_full)
    in_arr = rng.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
    exp = np.asarray(
        GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_full).run(in_arr)
    ).reshape(-1).astype(np.int8)
    p_pkg = root / "direct_gemm.pkg.bin"
    p_in = root / "direct_gemm.in.bin"
    p_exp = root / "direct_gemm.exp.bin"
    p_pkg.write_bytes(comp.pkg_bytes)
    p_in.write_bytes(in_arr.tobytes())
    p_exp.write_bytes(exp.tobytes())
    out["direct_gemm"] = _CompiledFixture(
        "direct_gemm", p_pkg, p_in, p_exp, int(in_arr.nbytes), int(exp.nbytes)
    )

    # 2. Pure-HW padded-row output head (logical 20B, row_stride 16B).
    rng2 = np.random.default_rng(202612282)
    b2 = OnnxQDQGraphBuilder("d16a_unaligned_head", act_dtype=DType.INT8)
    x2 = b2.qdq("X", "in", 0.03, 0)
    y2 = b2.linear(rng2, x2, "fc", 16, 10, act="relu")
    m2 = b2.finalize("X", (1, 2, 16), y2, (1, 2, 10))
    comp2 = compile_onnx_to_package(m2, hw_config=cfg_full)
    in2 = rng2.integers(-128, 127, size=32, dtype=np.int16).astype(np.int8)
    exp2 = np.asarray(
        GoldenTileEmulator(comp2.pkg_bytes, hw_config=cfg_full).run(in2)
    ).reshape(-1).astype(np.int8)
    p2_pkg = root / "unaligned_head.pkg.bin"
    p2_in = root / "unaligned_head.in.bin"
    p2_exp = root / "unaligned_head.exp.bin"
    p2_pkg.write_bytes(comp2.pkg_bytes)
    p2_in.write_bytes(in2.tobytes())
    p2_exp.write_bytes(exp2.tobytes())
    out["unaligned_head"] = _CompiledFixture(
        "unaligned_head", p2_pkg, p2_in, p2_exp, int(in2.nbytes), int(exp2.nbytes)
    )

    # 3. Conv2D NCHW + CH_PAD_NHWC input prepack (input C=3 -> padded).
    rng3 = np.random.default_rng(202612283)
    b3 = OnnxQDQGraphBuilder("d16a_conv_nchw_prepack", act_dtype=DType.INT8)
    x3 = b3.qdq("X", "in", 0.03, 0)
    y3 = b3.conv2d(rng3, x3, "c1", 3, 16, 3, pad=1, act="relu")
    m3 = b3.finalize("X", (1, 3, 4, 4), y3, (1, 16, 4, 4))
    comp3 = compile_onnx_to_package(m3, hw_config=cfg_full)
    # GoldenTileEmulator takes NHWC/NCHW; pass NCHW shape (1, 3, 4, 4) and also
    # save NCHW bytes for host_visible NCHW session verification.
    in3_nchw = rng3.integers(-64, 63, size=(1, 3, 4, 4), dtype=np.int16).astype(np.int8)
    in3_nhwc = np.ascontiguousarray(np.transpose(in3_nchw, (0, 2, 3, 1)))
    exp3_nhwc = np.asarray(
        GoldenTileEmulator(comp3.pkg_bytes, hw_config=cfg_full).run(in3_nhwc)
    ).reshape(1, 4, 4, 16).astype(np.int8)
    exp3_nchw = np.ascontiguousarray(np.transpose(exp3_nhwc, (0, 3, 1, 2)))
    p3_pkg = root / "conv_nchw_prepack.pkg.bin"
    p3_in = root / "conv_nchw_prepack.in.bin"
    p3_exp = root / "conv_nchw_prepack.exp.bin"
    p3_pkg.write_bytes(comp3.pkg_bytes)
    p3_in.write_bytes(in3_nchw.tobytes())
    p3_exp.write_bytes(exp3_nchw.tobytes())
    out["conv_nchw_prepack"] = _CompiledFixture(
        "conv_nchw_prepack", p3_pkg, p3_in, p3_exp, int(in3_nchw.nbytes), int(exp3_nchw.nbytes)
    )

    # 4. Hybrid CPU fallback model: HW GEMM -> CPU LayerNorm (CNN lacks TRANSFORMER) -> HW GEMM.
    rng4 = np.random.default_rng(202612284)
    b4 = OnnxQDQGraphBuilder("d16a_cpu_fallback_hybrid", act_dtype=DType.INT8)
    x4 = b4.qdq("X", "in", 0.03, 0)
    h4 = b4.linear(rng4, x4, "fc1", 16, 16, act="relu")
    h4 = b4.layernorm(rng4, h4, "ln", 16)
    y4 = b4.linear(rng4, h4, "fc2", 16, 16, act=None)
    m4 = b4.finalize("X", (1, 4, 16), y4, (1, 4, 16))
    comp4 = compile_onnx_to_package(m4, hw_config=cfg_cnn)
    in4 = rng4.integers(-64, 63, size=64, dtype=np.int16).astype(np.int8)
    exp4 = np.asarray(
        GoldenTileEmulator(comp4.pkg_bytes, hw_config=cfg_cnn).run(in4)
    ).reshape(-1).astype(np.int8)
    p4_pkg = root / "cpu_fallback_hybrid.pkg.bin"
    p4_in = root / "cpu_fallback_hybrid.in.bin"
    p4_exp = root / "cpu_fallback_hybrid.exp.bin"
    p4_pkg.write_bytes(comp4.pkg_bytes)
    p4_in.write_bytes(in4.tobytes())
    p4_exp.write_bytes(exp4.tobytes())
    out["cpu_fallback_hybrid"] = _CompiledFixture(
        "cpu_fallback_hybrid", p4_pkg, p4_in, p4_exp, int(in4.nbytes), int(exp4.nbytes)
    )

    # 5. Validated v6 package with an explicit STATE_INOUT IO record ("state_kv").
    state_pkg_bytes = _build_state_inout_v6_pkg(comp.pkg_bytes)
    p5_pkg = root / "state_inout_gemm.pkg.bin"
    p5_pkg.write_bytes(state_pkg_bytes)
    out["state_inout_gemm"] = _CompiledFixture(
        "state_inout_gemm", p5_pkg, p_in, p_exp, int(in_arr.nbytes), int(exp.nbytes)
    )

    return out


_HARNESS_C = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_context.h"
#include "litenpu_runner.h"

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_EQ_INT(got, exp, msg)                                            \
    do {                                                                       \
        int _g = (int)(got);                                                   \
        int _e = (int)(exp);                                                   \
        if (_g != _e) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s (got=%d expected=%d)\n",         \
                    __FILE__, __LINE__, (msg), _g, _e);                        \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_ERR_CONTAINS(err_str, needle, msg)                               \
    do {                                                                       \
        const char *_s = (err_str);                                            \
        if (_s == NULL || _s[0] == '\0' || strstr(_s, (needle)) == NULL) {     \
            fprintf(stderr, "FAIL [%s:%d]: %s (err=\"%s\", want \"%s\")\n",    \
                    __FILE__, __LINE__, (msg), _s ? _s : "<null>", (needle));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint8_t *read_all_file(const char *path, size_t *len_out)
{
    FILE *f;
    long sz;
    uint8_t *buf;
    size_t n;

    *len_out = 0u;
    f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    n = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *len_out = (size_t)sz;
    return buf;
}

static uint64_t get_submitted_jobs(litenpu_device_t *dev)
{
    litenpu_device_stats_t ds;
    memset(&ds, 0, sizeof(ds));
    if (litenpu_get_device_stats(dev, &ds) != LITENPU_OK) {
        return UINT64_MAX;
    }
    return ds.submitted_jobs;
}

static void init_bo_view_from_info(
    litenpu_tensor_view_t *v,
    const litenpu_io_info_t *info,
    litenpu_bo_t *bo,
    uint64_t bo_offset,
    uint8_t layout)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->bo        = bo;
    v->bo_offset = bo_offset;
    v->data      = NULL;
    v->dtype     = info->dtype;
    v->layout    = layout;
    v->ndim      = info->ndim;
    for (d = 0u; d < info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        v->shape[d]        = (int64_t)info->shape[d];
        v->byte_strides[d] = 0;
    }
}

/* Mode 1: DEVICE_ONLY metadata contract + HOST_VISIBLE 0-ULP baseline across all models */
static int run_mode_baseline(
    const char *gemm_pkg_p, const char *gemm_in_p, const char *gemm_exp_p,
    const char *unaligned_pkg_p, const char *unaligned_in_p, const char *unaligned_exp_p,
    const char *conv_pkg_p, const char *conv_in_p, const char *conv_exp_p,
    const char *fb_pkg_p, const char *fb_in_p, const char *fb_exp_p)
{
    litenpu_device_t *dev = NULL;
    litenpu_bo_t *dev_bo = NULL;
    litenpu_bo_t *dev_sub = NULL;
    litenpu_bo_t *hv_in = NULL;
    litenpu_bo_t *hv_out = NULL;
    uint8_t pat_w[128];
    uint8_t pat_r[128];
    uint32_t i;
    int rc;

    rc = litenpu_open("mock://?features=0xf&onchip_kb=0", NULL, &dev);
    CHECK_EQ_INT(rc, LITENPU_OK, "litenpu_open mock://");

    /* 1a. Verify DEVICE_ONLY BO metadata, subview inheritance, rw roundtrip, sync reject. */
    rc = litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 256u, 64u,
                             LITENPU_BO_FLAG_DEVICE_ONLY, &dev_bo);
    CHECK_EQ_INT(rc, LITENPU_OK, "alloc DEVICE_ONLY BO");
    CHECK(litenpu_bo_host_ptr(dev_bo) == NULL, "DEVICE_ONLY host_ptr must be NULL");
    CHECK_EQ_INT(litenpu_bo_memory_kind(dev_bo), LITENPU_MEM_KIND_DEVICE_ONLY,
                 "DEVICE_ONLY memory_kind");
    CHECK(litenpu_bo_is_device_only(dev_bo), "litenpu_bo_is_device_only(root)");
    CHECK(!litenpu_bo_is_imported(dev_bo), "!litenpu_bo_is_imported(DEVICE_ONLY)");

    rc = litenpu_bo_subview(dev, dev_bo, 64u, 128u, &dev_sub);
    CHECK_EQ_INT(rc, LITENPU_OK, "subview of DEVICE_ONLY BO");
    CHECK(litenpu_bo_host_ptr(dev_sub) == NULL, "DEVICE_ONLY subview host_ptr must be NULL");
    CHECK_EQ_INT(litenpu_bo_memory_kind(dev_sub), LITENPU_MEM_KIND_DEVICE_ONLY,
                 "DEVICE_ONLY subview memory_kind");
    CHECK(litenpu_bo_is_device_only(dev_sub), "litenpu_bo_is_device_only(subview)");

    for (i = 0u; i < 128u; ++i) {
        pat_w[i] = (uint8_t)(0xA5u ^ i);
        pat_r[i] = 0u;
    }
    rc = litenpu_bo_write(dev, dev_sub, 0u, pat_w, sizeof(pat_w));
    CHECK_EQ_INT(rc, LITENPU_OK, "bo_write on DEVICE_ONLY subview");
    rc = litenpu_bo_read(dev, dev_bo, 64u, pat_r, sizeof(pat_r));
    CHECK_EQ_INT(rc, LITENPU_OK, "bo_read on DEVICE_ONLY root");
    CHECK(memcmp(pat_w, pat_r, sizeof(pat_w)) == 0, "DEVICE_ONLY rw roundtrip exact");

    CHECK_EQ_INT(litenpu_bo_sync(dev, dev_bo, LITENPU_SYNC_TO_DEV),
                 LITENPU_ERR_UNSUPPORTED_OP, "bo_sync on DEVICE_ONLY -> UNSUPPORTED_OP");
    CHECK_EQ_INT(litenpu_bo_sync_range(dev, dev_sub, 0u, 64u, LITENPU_SYNC_FROM_DEV),
                 LITENPU_ERR_UNSUPPORTED_OP, "bo_sync_range on DEVICE_ONLY subview -> UNSUPPORTED_OP");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_sub), LITENPU_OK, "free dev_sub");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_bo), LITENPU_OK, "free dev_bo");

    /* 1b. Verify HOST_VISIBLE 0-ULP across direct_gemm (session, context, async, runner). */
    {
        size_t pkg_sz = 0u, in_sz = 0u, exp_sz = 0u;
        uint8_t *pkg = read_all_file(gemm_pkg_p, &pkg_sz);
        uint8_t *in_b = read_all_file(gemm_in_p, &in_sz);
        uint8_t *exp_b = read_all_file(gemm_exp_p, &exp_sz);
        litenpu_model_t *model = NULL;
        litenpu_session_t *sess = NULL;
        litenpu_context_t *ctx = NULL;
        litenpu_runner_t *runner = NULL;
        litenpu_io_info_t in_info, out_info;
        litenpu_tensor_view_t vin, vout;
        litenpu_run_stats_t st;
        litenpu_async_handle_t ah;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;

        CHECK(pkg != NULL && in_b != NULL && exp_b != NULL, "read direct_gemm files");
        CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model),
                     LITENPU_OK, "load direct_gemm");
        CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
        CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
        CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "sess create");
        CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "ctx create");
        CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner),
                     LITENPU_OK, "runner create");

        CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, in_sz, 64u, 0u, &hv_in),
                     LITENPU_OK, "alloc hv_in");
        CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, exp_sz, 64u, 0u, &hv_out),
                     LITENPU_OK, "alloc hv_out");
        CHECK_EQ_INT(litenpu_bo_memory_kind(hv_in), LITENPU_MEM_KIND_HOST_VISIBLE,
                     "hv_in memory_kind");
        CHECK(litenpu_bo_host_ptr(hv_in) != NULL, "hv_in host_ptr != NULL");
        memcpy(litenpu_bo_host_ptr(hv_in), in_b, in_sz);

        /* Session sync 0-ULP */
        init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
        init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
        memset(litenpu_bo_host_ptr(hv_out), 0xEE, exp_sz);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                     LITENPU_OK, "session_run HOST_VISIBLE");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_b, exp_sz) == 0,
              "session_run HOST_VISIBLE 0-ULP");

        /* Session async 0-ULP */
        memset(litenpu_bo_host_ptr(hv_out), 0xDD, exp_sz);
        CHECK_EQ_INT(litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah),
                     LITENPU_OK, "session_run_async HOST_VISIBLE");
        CHECK_EQ_INT(litenpu_session_wait(sess, ah, 5000u, &st),
                     LITENPU_OK, "session_wait HOST_VISIBLE");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_b, exp_sz) == 0,
              "session_run_async HOST_VISIBLE 0-ULP");

        /* Context bind_io + run 0-ULP */
        memset(litenpu_bo_host_ptr(hv_out), 0xCC, exp_sz);
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info.name, &vin),
                     LITENPU_OK, "ctx bind_io in HOST_VISIBLE");
        CHECK_EQ_INT(litenpu_context_bind_io(ctx, out_info.name, &vout),
                     LITENPU_OK, "ctx bind_io out HOST_VISIBLE");
        CHECK_EQ_INT(litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &st),
                     LITENPU_OK, "ctx run bound HOST_VISIBLE");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_b, exp_sz) == 0,
              "context_run HOST_VISIBLE 0-ULP");

        /* Runner direct 0-ULP */
        memset(litenpu_bo_host_ptr(hv_out), 0xBB, exp_sz);
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        rin.data      = litenpu_bo_host_ptr(hv_in);
        rin.byte_size = (uint32_t)in_sz;
        rin.bo_opt    = hv_in;
        rout.data      = litenpu_bo_host_ptr(hv_out);
        rout.byte_size = (uint32_t)exp_sz;
        rout.bo_opt    = hv_out;
        CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &st),
                     LITENPU_OK, "runner_run_multi HOST_VISIBLE");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_b, exp_sz) == 0,
              "runner_run_multi HOST_VISIBLE 0-ULP");

        litenpu_runner_destroy(runner);
        litenpu_context_destroy(ctx);
        litenpu_session_destroy(sess);
        litenpu_model_destroy(model);
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
        CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
        free(pkg);
        free(in_b);
        free(exp_b);
    }

    /* 1c. HOST_VISIBLE 0-ULP on unaligned_head, conv_nchw_prepack, cpu_fallback_hybrid. */
    {
        const char *pkgs[3] = { unaligned_pkg_p, conv_pkg_p, fb_pkg_p };
        const char *ins[3]  = { unaligned_in_p,  conv_in_p,  fb_in_p };
        const char *exps[3] = { unaligned_exp_p, conv_exp_p, fb_exp_p };
        const uint8_t layouts[3] = {
            LITENPU_IO_LAYOUT_RAW, LITENPU_IO_LAYOUT_NCHW, LITENPU_IO_LAYOUT_RAW
        };
        uint32_t m_idx;

        for (m_idx = 0u; m_idx < 3u; ++m_idx) {
            size_t pkg_sz = 0u, in_sz = 0u, exp_sz = 0u;
            uint8_t *pkg = read_all_file(pkgs[m_idx], &pkg_sz);
            uint8_t *in_b = read_all_file(ins[m_idx], &in_sz);
            uint8_t *exp_b = read_all_file(exps[m_idx], &exp_sz);
            litenpu_model_t *model = NULL;
            litenpu_session_t *sess = NULL;
            litenpu_session_cfg_t scfg;
            litenpu_io_info_t in_info, out_info;
            litenpu_tensor_view_t vin, vout;
            litenpu_run_stats_t st;

            CHECK(pkg != NULL && in_b != NULL && exp_b != NULL, "read baseline model");
            CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model),
                         LITENPU_OK, "load baseline model");
            CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
            CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
            litenpu_session_cfg_init_default(&scfg);
            scfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
            CHECK_EQ_INT(litenpu_session_create(model, &scfg, &sess), LITENPU_OK, "sess create");

            CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_sz, &hv_in),
                         LITENPU_OK, "alloc hv_in");
            CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, exp_sz, &hv_out),
                         LITENPU_OK, "alloc hv_out");
            memcpy(litenpu_bo_host_ptr(hv_in), in_b, in_sz);
            memset(litenpu_bo_host_ptr(hv_out), 0xAA, exp_sz);

            init_bo_view_from_info(&vin, &in_info, hv_in, 0u, layouts[m_idx]);
            init_bo_view_from_info(&vout, &out_info, hv_out, 0u, layouts[m_idx]);
            CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                         LITENPU_OK, "baseline session_run HOST_VISIBLE");
            CHECK(memcmp(litenpu_bo_host_ptr(hv_out), exp_b, exp_sz) == 0,
                  "baseline model HOST_VISIBLE 0-ULP");
            if (m_idx == 2u) {
                CHECK(st.cpu_fallback_layers > 0u, "cpu_fallback_hybrid has cpu_fallback_layers > 0");
            }

            litenpu_session_destroy(sess);
            litenpu_model_destroy(model);
            CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
            CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
            free(pkg);
            free(in_b);
            free(exp_b);
        }
    }

    litenpu_close(dev);
    printf("BASELINE_OK\n");
    return 0;
}

/* Mode 2: Host-staging required paths & malformed/invalid memory_kind matrix */
static int run_mode_staging(const char *gemm_pkg_p, const char *unaligned_pkg_p)
{
    litenpu_device_t *dev = NULL;
    size_t pkg_sz = 0u, upkg_sz = 0u;
    uint8_t *pkg = read_all_file(gemm_pkg_p, &pkg_sz);
    uint8_t *upkg = read_all_file(unaligned_pkg_p, &upkg_sz);
    litenpu_model_t *model = NULL;
    litenpu_model_t *umodel = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_session_t *usess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info, uin_info, uout_info;
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t *dev_in = NULL, *dev_out = NULL, *dev_big = NULL, *dev_sub = NULL;
    litenpu_bo_t *onchip_bo = NULL;
    litenpu_tensor_view_t vin, vout;
    litenpu_run_stats_t st;
    litenpu_async_handle_t ah;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    uint64_t jobs_before;
    uint8_t dummy_host[128];
    int rc;

    CHECK(pkg != NULL && upkg != NULL, "read staging pkgs");
    CHECK_EQ_INT(litenpu_open("mock://?features=0xf&onchip_kb=0", NULL, &dev), LITENPU_OK, "open mock");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model), LITENPU_OK, "load gemm");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, upkg, upkg_sz, NULL, &umodel), LITENPU_OK, "load unaligned");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(litenpu_model_get_input_info(umodel, 0u, &uin_info), LITENPU_OK, "uin_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(umodel, 0u, &uout_info), LITENPU_OK, "uout_info");
    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "sess create");
    CHECK_EQ_INT(litenpu_session_create(umodel, NULL, &usess), LITENPU_OK, "usess create");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "ctx create");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "runner create");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 512u, &hv_in), LITENPU_OK, "hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 512u, &hv_out), LITENPU_OK, "hv_out");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 256u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_in),
                 LITENPU_OK, "dev_in");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, 256u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_out),
                 LITENPU_OK, "dev_out");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 512u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_big),
                 LITENPU_OK, "dev_big");
    CHECK_EQ_INT(litenpu_bo_subview(dev, dev_big, 64u, 256u, &dev_sub), LITENPU_OK, "dev_sub");

    /* Warm shape cache with a strided HOST_VISIBLE run to verify shape cache bypass. */
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
    vin.byte_strides[0] = 256;
    vin.byte_strides[1] = 32;
    vin.byte_strides[2] = 1;
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                 LITENPU_OK, "warm strided HOST_VISIBLE run");

    jobs_before = get_submitted_jobs(dev);

    /* 2a. Strided DEVICE_ONLY input (even with warm shape cache!) -> UNSUPPORTED_OP */
    init_bo_view_from_info(&vin, &in_info, dev_big, 0u, LITENPU_IO_LAYOUT_RAW);
    vin.byte_strides[0] = 256;
    vin.byte_strides[1] = 32;
    vin.byte_strides[2] = 1;
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "strided DEVICE_ONLY input -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "DEVICE_ONLY", "strided in last_error");
    CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info.name, &vin),
                 LITENPU_ERR_UNSUPPORTED_OP, "ctx bind_io strided DEVICE_ONLY -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_context_last_error(ctx), "DEVICE_ONLY", "ctx strided last_error");

    /* 2b. Strided DEVICE_ONLY output -> UNSUPPORTED_OP */
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &out_info, dev_big, 0u, LITENPU_IO_LAYOUT_RAW);
    vout.byte_strides[0] = 256;
    vout.byte_strides[1] = 32;
    vout.byte_strides[2] = 1;
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "strided DEVICE_ONLY output -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "DEVICE_ONLY", "strided out last_error");

    /* Confirm 2a/2b strided rejections submitted 0 HW jobs before positive D1.7 2c checks. */
    CHECK(get_submitted_jobs(dev) == jobs_before,
          "strided rejections (2a/2b) must submit 0 HW jobs");

    /* 2c. Contiguous RAW DEVICE_ONLY input/output/subview (enabled in D1.7: 0-ULP direct-IO) */
    {
        uint8_t ref_in[128];
        uint8_t golden_out[128];
        uint8_t do_out_buf[128];
        uint32_t bi;

        for (bi = 0u; bi < 128u; ++bi) {
            ref_in[bi] = (uint8_t)((bi * 7u + 13u) & 0x7Fu);
        }
        memcpy(litenpu_bo_host_ptr(hv_in), ref_in, 128u);
        memset(litenpu_bo_host_ptr(hv_out), 0x5A, 128u);
        init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
        init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                     LITENPU_OK, "2c HOST_VISIBLE golden run");
        memcpy(golden_out, litenpu_bo_host_ptr(hv_out), 128u);

        CHECK_EQ_INT(litenpu_bo_write(dev, dev_in, 0u, ref_in, 128u),
                     LITENPU_OK, "2c bo_write dev_in");
        CHECK_EQ_INT(litenpu_bo_write(dev, dev_sub, 64u, ref_in, 128u),
                     LITENPU_OK, "2c bo_write dev_sub+64");

        /* Session sync: DEVICE_ONLY input -> HOST_VISIBLE output */
        memset(litenpu_bo_host_ptr(hv_out), 0xA5, 128u);
        init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
        init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
        CHECK_EQ_INT(rc, LITENPU_OK, "D1.7 DEVICE_ONLY input session_run -> OK");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), golden_out, 128u) == 0,
              "D1.7 DEVICE_ONLY input session_run 0-ULP");

        /* Session async: DEVICE_ONLY input -> HOST_VISIBLE output */
        memset(litenpu_bo_host_ptr(hv_out), 0xA5, 128u);
        rc = litenpu_session_run_async(sess, &vin, 1u, &vout, 1u, &ah);
        CHECK_EQ_INT(rc, LITENPU_OK, "D1.7 async DEVICE_ONLY input -> OK");
        rc = litenpu_session_wait(sess, ah, 5000u, &st);
        CHECK_EQ_INT(rc, LITENPU_OK, "D1.7 async DEVICE_ONLY wait -> OK");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), golden_out, 128u) == 0,
              "D1.7 async DEVICE_ONLY input 0-ULP");

        /* Context sync: DEVICE_ONLY input -> HOST_VISIBLE output */
        memset(litenpu_bo_host_ptr(hv_out), 0xA5, 128u);
        rc = litenpu_context_run(ctx, &vin, 1u, &vout, 1u, &st);
        CHECK_EQ_INT(rc, LITENPU_OK, "D1.7 ctx DEVICE_ONLY input -> OK");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), golden_out, 128u) == 0,
              "D1.7 ctx DEVICE_ONLY input 0-ULP");

        /* Contiguous RAW DEVICE_ONLY subview + bo_offset=64 (verifies 0-ULP & zero subview leak) */
        memset(litenpu_bo_host_ptr(hv_out), 0xA5, 128u);
        init_bo_view_from_info(&vin, &in_info, dev_sub, 64u, LITENPU_IO_LAYOUT_RAW);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
        CHECK_EQ_INT(rc, LITENPU_OK, "D1.7 DEVICE_ONLY subview+off -> OK");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), golden_out, 128u) == 0,
              "D1.7 DEVICE_ONLY subview+off 0-ULP");

        /* Contiguous RAW DEVICE_ONLY output */
        memset(do_out_buf, 0x33, 128u);
        CHECK_EQ_INT(litenpu_bo_write(dev, dev_out, 0u, do_out_buf, 128u),
                     LITENPU_OK, "2c poison dev_out");
        init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
        init_bo_view_from_info(&vout, &out_info, dev_out, 0u, LITENPU_IO_LAYOUT_RAW);
        rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
        CHECK_EQ_INT(rc, LITENPU_OK, "D1.7 DEVICE_ONLY output -> OK");
        CHECK_EQ_INT(litenpu_bo_read(dev, dev_out, 0u, do_out_buf, 128u),
                     LITENPU_OK, "2c bo_read dev_out");
        CHECK(memcmp(do_out_buf, golden_out, 128u) == 0,
              "D1.7 DEVICE_ONLY output 0-ULP");

        /* Direct runner_run_multi with DEVICE_ONLY input and output */
        memset(&rin, 0, sizeof(rin));
        memset(&rout, 0, sizeof(rout));
        memset(litenpu_bo_host_ptr(hv_out), 0xA5, 128u);
        rin.data      = NULL;
        rin.byte_size = in_info.byte_size;
        rin.bo_opt    = dev_in;
        rout.data      = NULL;
        rout.byte_size = out_info.byte_size;
        rout.bo_opt    = hv_out;
        CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &st),
                     LITENPU_OK, "D1.7 runner DEVICE_ONLY input -> OK");
        CHECK(memcmp(litenpu_bo_host_ptr(hv_out), golden_out, 128u) == 0,
              "D1.7 runner DEVICE_ONLY input 0-ULP");

        memset(do_out_buf, 0x44, 128u);
        CHECK_EQ_INT(litenpu_bo_write(dev, dev_out, 0u, do_out_buf, 128u),
                     LITENPU_OK, "2c poison dev_out");
        rin.data   = NULL;
        rin.bo_opt = hv_in;
        rout.data  = NULL;
        rout.bo_opt = dev_out;
        CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &st),
                     LITENPU_OK, "D1.7 runner DEVICE_ONLY output -> OK");
        CHECK_EQ_INT(litenpu_bo_read(dev, dev_out, 0u, do_out_buf, 128u),
                     LITENPU_OK, "2c bo_read runner dev_out");
        CHECK(memcmp(do_out_buf, golden_out, 128u) == 0,
              "D1.7 runner DEVICE_ONLY output 0-ULP");
    }

    /* Reset job baseline before all remaining negative rejection checks (overlap, 2d, 2e). */
    jobs_before = get_submitted_jobs(dev);

    /* Overlapping DEVICE_ONLY BO as both input and output */
    init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &out_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "overlapping DEVICE_ONLY in/out -> UNSUPPORTED_OP");

    /* 2d. Padded-row canonicalization required (unaligned_head) with DEVICE_ONLY output */
    init_bo_view_from_info(&vin, &uin_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &uout_info, dev_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(usess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "padded-row DEVICE_ONLY output -> UNSUPPORTED_OP");
    CHECK(litenpu_session_last_error(usess)[0] != '\0', "padded-row last_error non-empty");

    /* 2e. Malformed / invalid memory_kind classifications */
    memset(dummy_host, 0, sizeof(dummy_host));
    init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
    vin.data = dummy_host;
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                 LITENPU_ERR_INVALID_ARG, "DEVICE_ONLY with non-NULL view.data -> INVALID_ARG");

    /* Runner direct DEVICE_ONLY with non-NULL data -> INVALID_ARG */
    rin.data   = dummy_host;
    rin.bo_opt = dev_in;
    rout.data  = litenpu_bo_host_ptr(hv_out);
    rout.bo_opt = hv_out;
    CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &st),
                 LITENPU_ERR_INVALID_ARG, "runner DEVICE_ONLY + host data -> INVALID_ARG");

    /* Unaligned bo_offset on DEVICE_ONLY BO -> ALIGNMENT */
    init_bo_view_from_info(&vin, &in_info, dev_in, 16u, LITENPU_IO_LAYOUT_RAW);
    CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                 LITENPU_ERR_ALIGNMENT, "DEVICE_ONLY unaligned bo_offset -> ALIGNMENT");

    /* Real ONCHIP BO (from onchip_kb=64 device) as user IO -> INVALID_ARG */
    {
        litenpu_device_t *dev_oc = NULL;
        CHECK_EQ_INT(litenpu_open("mock://?features=0xf&onchip_kb=64", NULL, &dev_oc),
                     LITENPU_OK, "open mock onchip_kb=64");
        CHECK_EQ_INT(litenpu_onchip_alloc(dev_oc, 0u, 256u, &onchip_bo),
                     LITENPU_OK, "litenpu_onchip_alloc");
        CHECK_EQ_INT(litenpu_bo_memory_kind(onchip_bo), LITENPU_MEM_KIND_ONCHIP,
                     "onchip memory_kind");
        init_bo_view_from_info(&vin, &in_info, onchip_bo, 0u, LITENPU_IO_LAYOUT_RAW);
        CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                     LITENPU_ERR_INVALID_ARG, "ONCHIP BO as user input -> INVALID_ARG");
        CHECK_EQ_INT(litenpu_bo_free(dev_oc, onchip_bo), LITENPU_OK, "free onchip_bo");
        litenpu_close(dev_oc);
    }

    /* Synthetic MODEL_OWNED and IMPORTED_DMABUF classification tests */
    {
        litenpu_bo_t synth_bo;
        const char *err_msg = NULL;

        memset(&synth_bo, 0, sizeof(synth_bo));
        synth_bo.in_use      = 1u;
        synth_bo.dev_addr    = 0x100000ULL;
        synth_bo.size_bytes  = 256u;
        synth_bo.alloc_bytes = 256u;
        synth_bo.space_id    = (uint8_t)LITENPU_SPACE_WEIGHTS;
        synth_bo.memory_kind = (uint8_t)LITENPU_MEM_KIND_MODEL_OWNED;
        CHECK_EQ_INT(litenpu_bo_memory_kind(&synth_bo), LITENPU_MEM_KIND_MODEL_OWNED,
                     "synth MODEL_OWNED memory_kind");
        init_bo_view_from_info(&vin, &in_info, &synth_bo, 0u, LITENPU_IO_LAYOUT_RAW);
        CHECK_EQ_INT(litenpu_session_validate_io_view(&in_info, &vin, &err_msg),
                     LITENPU_ERR_INVALID_ARG, "MODEL_OWNED BO -> INVALID_ARG");

        synth_bo.space_id    = (uint8_t)LITENPU_SPACE_INPUT;
        synth_bo.memory_kind = (uint8_t)LITENPU_MEM_KIND_IMPORTED_DMABUF;
        CHECK_EQ_INT(litenpu_bo_memory_kind(&synth_bo), LITENPU_MEM_KIND_IMPORTED_DMABUF,
                     "synth IMPORTED_DMABUF memory_kind");
        CHECK(litenpu_bo_is_imported(&synth_bo), "IMPORTED_DMABUF is_imported");
        init_bo_view_from_info(&vin, &in_info, &synth_bo, 0u, LITENPU_IO_LAYOUT_RAW);
        vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
        synth_bo.size_bytes = 1024u;
        CHECK_EQ_INT(litenpu_session_validate_io_view(&in_info, &vin, &err_msg),
                     LITENPU_ERR_UNSUPPORTED_OP, "IMPORTED_DMABUF quant -> UNSUPPORTED_OP");
    }

    /* Confirm ZERO hardware jobs were submitted across all rejection cases! */
    CHECK(get_submitted_jobs(dev) == jobs_before,
          "staging rejections must be strictly pre-submit (0 HW jobs)");

    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(usess);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(umodel);
    litenpu_model_destroy(model);
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_sub), LITENPU_OK, "free dev_sub");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_big), LITENPU_OK, "free dev_big");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_in), LITENPU_OK, "free dev_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_out), LITENPU_OK, "free dev_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
    litenpu_close(dev);
    free(pkg);
    free(upkg);
    printf("STAGING_OK\n");
    return 0;
}

/* Mode 3: Quantization / float-input & float-output rejection on DEVICE_ONLY BO */
static int run_mode_quant(const char *gemm_pkg_p)
{
    litenpu_device_t *dev = NULL;
    size_t pkg_sz = 0u;
    uint8_t *pkg = read_all_file(gemm_pkg_p, &pkg_sz);
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t *dev_in = NULL, *dev_out = NULL;
    litenpu_tensor_view_t vin, vout;
    litenpu_run_stats_t st;
    uint64_t jobs_before;
    int rc;

    CHECK(pkg != NULL, "read gemm pkg");
    CHECK_EQ_INT(litenpu_open("mock://?features=0xf&onchip_kb=0", NULL, &dev), LITENPU_OK, "open mock");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model), LITENPU_OK, "load gemm");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "out_info");
    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "sess create");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "ctx create");

    /* 128 elems * 4 bytes (FP32) = 512 bytes */
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 512u, &hv_in), LITENPU_OK, "hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 512u, &hv_out), LITENPU_OK, "hv_out");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 512u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_in),
                 LITENPU_OK, "dev_in fp32");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, 512u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_out),
                 LITENPU_OK, "dev_out fp32");

    /* Warm shape cache with a valid HOST_VISIBLE FP32 quant/dequant run first! */
    memset(litenpu_bo_host_ptr(hv_in), 0, 512u);
    memset(litenpu_bo_host_ptr(hv_out), 0, 512u);
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
    vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    vout.dtype = (uint8_t)LITENPU_DTYPE_FP32;
    CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                 LITENPU_OK, "warm HOST_VISIBLE FP32 quant/dequant run");

    jobs_before = get_submitted_jobs(dev);

    /* FP32 input bound to DEVICE_ONLY BO -> UNSUPPORTED_OP (not NULL_PTR!) */
    init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
    vin.dtype = (uint8_t)LITENPU_DTYPE_FP32;
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "FP32 DEVICE_ONLY input -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "quantization", "FP32 in last_error");
    CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info.name, &vin),
                 LITENPU_ERR_UNSUPPORTED_OP, "ctx bind_io FP32 DEVICE_ONLY in -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_context_last_error(ctx), "quantization", "ctx FP32 in last_error");

    /* FP32 output bound to DEVICE_ONLY BO -> UNSUPPORTED_OP */
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &out_info, dev_out, 0u, LITENPU_IO_LAYOUT_RAW);
    vout.dtype = (uint8_t)LITENPU_DTYPE_FP32;
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "FP32 DEVICE_ONLY output -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "quantization", "FP32 out last_error");
    CHECK_EQ_INT(litenpu_context_bind_io(ctx, out_info.name, &vout),
                 LITENPU_ERR_UNSUPPORTED_OP, "ctx bind_io FP32 DEVICE_ONLY out -> UNSUPPORTED_OP");

    CHECK(get_submitted_jobs(dev) == jobs_before,
          "quantization rejections must submit 0 HW jobs");

    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_in), LITENPU_OK, "free dev_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_out), LITENPU_OK, "free dev_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
    litenpu_close(dev);
    free(pkg);
    printf("QUANT_OK\n");
    return 0;
}

/* Mode 4: Layout transform (NCHW/LOGICAL) and host prepack (CH_PAD_NHWC) rejection */
static int run_mode_layout_prepack(const char *conv_pkg_p)
{
    litenpu_device_t *dev = NULL;
    size_t pkg_sz = 0u;
    uint8_t *pkg = read_all_file(conv_pkg_p, &pkg_sz);
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t *dev_in = NULL, *dev_out = NULL;
    litenpu_tensor_view_t vin, vout;
    litenpu_run_stats_t st;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    uint32_t storage_b = 0u;
    uint64_t jobs_before;
    int rc;

    CHECK(pkg != NULL, "read conv pkg");
    CHECK_EQ_INT(litenpu_open("mock://?features=0xf&onchip_kb=0", NULL, &dev), LITENPU_OK, "open mock");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model), LITENPU_OK, "load conv");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info), LITENPU_OK, "conv in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info), LITENPU_OK, "conv out_info");
    CHECK(in_info.layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW, "conv input is NCHW");
    CHECK(litenpu_io_requires_prepack(&in_info), "conv input requires prepack");
    CHECK_EQ_INT(litenpu_io_storage_bytes(&in_info, &storage_b), 0, "storage_bytes");
    CHECK(storage_b > in_info.byte_size, "prepack storage_b > logical byte_size");

    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "sess create");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "ctx create");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "runner create");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, storage_b, &hv_in), LITENPU_OK, "hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_info.byte_size, &hv_out), LITENPU_OK, "hv_out");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, storage_b, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_in),
                 LITENPU_OK, "dev_in");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, out_info.byte_size, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_out),
                 LITENPU_OK, "dev_out");

    /* Warm shape cache with valid HOST_VISIBLE NCHW prepack run first */
    memset(litenpu_bo_host_ptr(hv_in), 0, storage_b);
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_NCHW);
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_NCHW);
    CHECK_EQ_INT(litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st),
                 LITENPU_OK, "warm HOST_VISIBLE NCHW+prepack run");

    jobs_before = get_submitted_jobs(dev);

    /* 4a. Layout transform NCHW -> NHWC on DEVICE_ONLY input */
    init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_NCHW);
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_NCHW);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "NCHW DEVICE_ONLY input -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "layout transform", "NCHW in last_error");
    CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info.name, &vin),
                 LITENPU_ERR_UNSUPPORTED_OP, "ctx bind_io NCHW DEVICE_ONLY -> UNSUPPORTED_OP");

    /* 4b. Layout transform LOGICAL on DEVICE_ONLY input */
    init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_LOGICAL);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "LOGICAL DEVICE_ONLY input -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "layout transform", "LOGICAL in last_error");

    /* 4c. Layout transform NHWC -> NCHW on DEVICE_ONLY output */
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_NCHW);
    init_bo_view_from_info(&vout, &out_info, dev_out, 0u, LITENPU_IO_LAYOUT_NCHW);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "NCHW DEVICE_ONLY output -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "layout transform", "NCHW out last_error");

    /* 4d. Host prepack required on RAW contiguous logical NHWC DEVICE_ONLY input */
    litenpu_tensor_view_init(&vin);
    vin.bo     = dev_in;
    vin.dtype  = in_info.dtype;
    vin.layout = LITENPU_IO_LAYOUT_RAW;
    vin.ndim   = 4u;
    vin.shape[0] = (int64_t)in_info.shape[0];
    vin.shape[1] = (int64_t)in_info.shape[2];
    vin.shape[2] = (int64_t)in_info.shape[3];
    vin.shape[3] = (int64_t)in_info.shape[1];
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "RAW prepack DEVICE_ONLY input -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "prepack", "RAW prepack last_error");

    /* 4e. Native prepacked storage shape on DEVICE_ONLY input */
    litenpu_tensor_view_init(&vin);
    vin.bo       = dev_in;
    vin.dtype    = in_info.dtype;
    vin.layout   = LITENPU_IO_LAYOUT_RAW;
    vin.ndim     = 1u;
    vin.shape[0] = (int64_t)storage_b;
    rc = litenpu_session_run(sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "native prepack DEVICE_ONLY -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "prepack", "native prepack last_error");

    /* 4f. Direct runner_run_multi with DEVICE_ONLY input on prepack model */
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    rin.data      = NULL;
    rin.byte_size = in_info.byte_size;
    rin.bo_opt    = dev_in;
    rout.data      = litenpu_bo_host_ptr(hv_out);
    rout.byte_size = out_info.byte_size;
    rout.bo_opt    = hv_out;
    CHECK_EQ_INT(litenpu_runner_run_multi(runner, &rin, 1u, &rout, 1u, &st),
                 LITENPU_ERR_UNSUPPORTED_OP, "runner prepack DEVICE_ONLY -> UNSUPPORTED_OP");

    CHECK(get_submitted_jobs(dev) == jobs_before,
          "layout/prepack rejections must submit 0 HW jobs");

    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_in), LITENPU_OK, "free dev_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_out), LITENPU_OK, "free dev_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
    litenpu_close(dev);
    free(pkg);
    printf("LAYOUT_PREPACK_OK\n");
    return 0;
}

/* Mode 5: CPU fallback model & FORCE_CPU rejection on DEVICE_ONLY BO */
static int run_mode_cpu_fallback(const char *fb_pkg_p, const char *gemm_pkg_p)
{
    litenpu_device_t *dev = NULL;
    size_t fb_sz = 0u, gemm_sz = 0u;
    uint8_t *fb_pkg = read_all_file(fb_pkg_p, &fb_sz);
    uint8_t *gemm_pkg = read_all_file(gemm_pkg_p, &gemm_sz);
    litenpu_model_t *fb_model = NULL;
    litenpu_model_t *gemm_model = NULL;
    litenpu_session_t *fb_sess = NULL;
    litenpu_session_t *force_sess = NULL;
    litenpu_context_t *fb_ctx = NULL;
    litenpu_runner_t *fb_runner = NULL;
    litenpu_runner_t *force_runner = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_context_cfg_t ccfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_io_info_t in_info, out_info, gin_info, gout_info;
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL;
    litenpu_bo_t *dev_in = NULL, *dev_out = NULL;
    litenpu_tensor_view_t vin, vout;
    litenpu_run_stats_t st;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    uint32_t cpu_layers = 0u;
    uint64_t jobs_before;
    int rc;

    CHECK(fb_pkg != NULL && gemm_pkg != NULL, "read fb/gemm pkgs");
    CHECK_EQ_INT(litenpu_open("mock://?features=0xf&onchip_kb=0", NULL, &dev), LITENPU_OK, "open mock");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, fb_pkg, fb_sz, NULL, &fb_model), LITENPU_OK, "load fb");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, gemm_pkg, gemm_sz, NULL, &gemm_model), LITENPU_OK, "load gemm");
    CHECK_EQ_INT(litenpu_model_get_input_info(fb_model, 0u, &in_info), LITENPU_OK, "fb in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(fb_model, 0u, &out_info), LITENPU_OK, "fb out_info");
    CHECK_EQ_INT(litenpu_model_get_input_info(gemm_model, 0u, &gin_info), LITENPU_OK, "gemm in_info");
    CHECK_EQ_INT(litenpu_model_get_output_info(gemm_model, 0u, &gout_info), LITENPU_OK, "gemm out_info");

    litenpu_session_cfg_init_default(&scfg);
    scfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    CHECK_EQ_INT(litenpu_session_create(fb_model, &scfg, &fb_sess), LITENPU_OK, "fb sess create");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    CHECK_EQ_INT(litenpu_model_create_context(fb_model, &ccfg, &fb_ctx), LITENPU_OK, "fb ctx create");

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, fb_model, &rcfg, &fb_runner),
                 LITENPU_OK, "fb runner create");
    CHECK_EQ_INT(litenpu_runner_get_pkg_summary(fb_runner, NULL, NULL, &cpu_layers, NULL),
                 LITENPU_OK, "fb summary");
    CHECK(cpu_layers > 0u, "hybrid model must have cpu_fallback_layers > 0");

    scfg.override_runner_cfg = true;
    scfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
    CHECK_EQ_INT(litenpu_session_create(gemm_model, &scfg, &force_sess), LITENPU_OK, "force sess");
    rcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, gemm_model, &rcfg, &force_runner),
                 LITENPU_OK, "force runner");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 256u, &hv_in), LITENPU_OK, "hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 256u, &hv_out), LITENPU_OK, "hv_out");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 256u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_in),
                 LITENPU_OK, "dev_in");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, 256u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_out),
                 LITENPU_OK, "dev_out");

    jobs_before = get_submitted_jobs(dev);

    /* 5a. Hybrid CPU fallback model with DEVICE_ONLY input -> UNSUPPORTED_OP */
    init_bo_view_from_info(&vin, &in_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &out_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(fb_sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "cpu fallback DEVICE_ONLY in -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(fb_sess), "CPU fallback", "fb in last_error");

    rc = litenpu_context_run(fb_ctx, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "ctx cpu fallback DEVICE_ONLY in -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_context_last_error(fb_ctx), "CPU fallback", "ctx fb last_error");

    /* 5b. Hybrid CPU fallback model with DEVICE_ONLY output -> UNSUPPORTED_OP */
    init_bo_view_from_info(&vin, &in_info, hv_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &out_info, dev_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(fb_sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "cpu fallback DEVICE_ONLY out -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(fb_sess), "CPU fallback", "fb out last_error");

    /* 5c. Direct runner_run_multi on CPU fallback model with DEVICE_ONLY */
    memset(&rin, 0, sizeof(rin));
    memset(&rout, 0, sizeof(rout));
    rin.data      = NULL;
    rin.byte_size = in_info.byte_size;
    rin.bo_opt    = dev_in;
    rout.data      = litenpu_bo_host_ptr(hv_out);
    rout.byte_size = out_info.byte_size;
    rout.bo_opt    = hv_out;
    CHECK_EQ_INT(litenpu_runner_run_multi(fb_runner, &rin, 1u, &rout, 1u, &st),
                 LITENPU_ERR_UNSUPPORTED_OP, "runner cpu fallback DEVICE_ONLY -> UNSUPPORTED_OP");

    /* 5d. FORCE_CPU on pure-HW GEMM with DEVICE_ONLY input -> UNSUPPORTED_OP */
    init_bo_view_from_info(&vin, &gin_info, dev_in, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&vout, &gout_info, hv_out, 0u, LITENPU_IO_LAYOUT_RAW);
    rc = litenpu_session_run(force_sess, &vin, 1u, &vout, 1u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "FORCE_CPU DEVICE_ONLY -> UNSUPPORTED_OP");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(force_sess), "FORCE_CPU", "force_cpu last_error");

    rin.data      = NULL;
    rin.byte_size = gin_info.byte_size;
    rin.bo_opt    = dev_in;
    rout.data      = litenpu_bo_host_ptr(hv_out);
    rout.byte_size = gout_info.byte_size;
    rout.bo_opt    = hv_out;
    CHECK_EQ_INT(litenpu_runner_run_multi(force_runner, &rin, 1u, &rout, 1u, &st),
                 LITENPU_ERR_UNSUPPORTED_OP, "runner FORCE_CPU DEVICE_ONLY -> UNSUPPORTED_OP");

    CHECK(get_submitted_jobs(dev) == jobs_before,
          "CPU fallback / FORCE_CPU rejections must submit 0 HW jobs");

    litenpu_runner_destroy(force_runner);
    litenpu_runner_destroy(fb_runner);
    litenpu_context_destroy(fb_ctx);
    litenpu_session_destroy(force_sess);
    litenpu_session_destroy(fb_sess);
    litenpu_model_destroy(gemm_model);
    litenpu_model_destroy(fb_model);
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_in), LITENPU_OK, "free dev_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_out), LITENPU_OK, "free dev_out");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
    litenpu_close(dev);
    free(fb_pkg);
    free(gemm_pkg);
    printf("CPU_FALLBACK_OK\n");
    return 0;
}

/* Mode 6: STATE_INOUT bound to DEVICE_ONLY rejection (view API + full v6 package) */
static int run_mode_state_inout(const char *state_pkg_p)
{
    litenpu_device_t *dev = NULL;
    size_t pkg_sz = 0u;
    uint8_t *pkg = read_all_file(state_pkg_p, &pkg_sz);
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info[2], out_info[2];
    litenpu_bo_t *hv_in = NULL, *hv_out = NULL, *hv_state = NULL, *dev_state = NULL;
    litenpu_tensor_view_t vins[2], vouts[2], v_state_dev, v_state_hv;
    litenpu_session_view_info_t vinfo;
    litenpu_run_stats_t st;
    litenpu_runner_in_t rins[2];
    litenpu_runner_out_t routs[2];
    const char *err_msg = NULL;
    uint64_t jobs_before;
    int rc;

    CHECK(pkg != NULL, "read state_inout pkg");
    CHECK_EQ_INT(litenpu_open("mock://?features=0xf&onchip_kb=0", NULL, &dev), LITENPU_OK, "open mock");
    CHECK_EQ_INT(litenpu_model_load_buffer(dev, pkg, pkg_sz, NULL, &model),
                 LITENPU_OK, "load state_inout v6 pkg");
    CHECK_EQ_INT(litenpu_model_num_inputs(model), 2u, "state_inout num_inputs == 2");
    CHECK_EQ_INT(litenpu_model_num_outputs(model), 2u, "state_inout num_outputs == 2");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 0u, &in_info[0]), LITENPU_OK, "in0");
    CHECK_EQ_INT(litenpu_model_get_input_info(model, 1u, &in_info[1]), LITENPU_OK, "in1(state)");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 0u, &out_info[0]), LITENPU_OK, "out0");
    CHECK_EQ_INT(litenpu_model_get_output_info(model, 1u, &out_info[1]), LITENPU_OK, "out1(state)");
    CHECK_EQ_INT(in_info[1].direction, LITENPU_IO_DIR_STATE_INOUT, "in1 direction == STATE_INOUT");
    CHECK_EQ_INT(out_info[1].direction, LITENPU_IO_DIR_STATE_INOUT, "out1 direction == STATE_INOUT");

    CHECK_EQ_INT(litenpu_session_create(model, NULL, &sess), LITENPU_OK, "sess create");
    CHECK_EQ_INT(litenpu_model_create_context(model, NULL, &ctx), LITENPU_OK, "ctx create");
    CHECK_EQ_INT(litenpu_runner_create_from_model(dev, model, NULL, &runner), LITENPU_OK, "runner create");

    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 256u, &hv_in), LITENPU_OK, "hv_in");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 256u, &hv_out), LITENPU_OK, "hv_out");
    CHECK_EQ_INT(litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, 256u, &hv_state), LITENPU_OK, "hv_state");
    CHECK_EQ_INT(litenpu_bo_alloc_ex(dev, LITENPU_BO_AUX_KV, 256u, 64u, LITENPU_BO_FLAG_DEVICE_ONLY, &dev_state),
                 LITENPU_OK, "dev_state");

    /* 6a. Direct view validation/analysis APIs on STATE_INOUT */
    init_bo_view_from_info(&v_state_dev, &in_info[1], dev_state, 0u, LITENPU_IO_LAYOUT_RAW);
    init_bo_view_from_info(&v_state_hv, &in_info[1], hv_state, 0u, LITENPU_IO_LAYOUT_RAW);

    rc = litenpu_session_validate_io_view(&in_info[1], &v_state_dev, &err_msg);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "validate_io_view STATE_INOUT DEVICE_ONLY");
    CHECK_ERR_CONTAINS(err_msg, "STATE_INOUT", "validate_io_view err_msg");

    rc = litenpu_session_analyze_io_view(&in_info[1], &v_state_dev, &vinfo, &err_msg);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "analyze_io_view STATE_INOUT DEVICE_ONLY");
    CHECK_ERR_CONTAINS(err_msg, "STATE_INOUT", "analyze_io_view err_msg");

    CHECK_EQ_INT(litenpu_session_validate_io_view(&in_info[1], &v_state_hv, &err_msg),
                 LITENPU_OK, "validate_io_view STATE_INOUT HOST_VISIBLE -> OK");

    jobs_before = get_submitted_jobs(dev);

    /* 6b. context_bind_io rejects DEVICE_ONLY on STATE_INOUT, accepts HOST_VISIBLE */
    rc = litenpu_context_bind_io(ctx, in_info[1].name, &v_state_dev);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "ctx bind_io STATE_INOUT DEVICE_ONLY");
    CHECK_ERR_CONTAINS(litenpu_context_last_error(ctx), "STATE_INOUT", "ctx bind_io STATE_INOUT err");
    CHECK_EQ_INT(litenpu_context_bind_io(ctx, in_info[1].name, &v_state_hv),
                 LITENPU_OK, "ctx bind_io STATE_INOUT HOST_VISIBLE -> OK");

    /* 6c. session_run rejects DEVICE_ONLY bound to STATE_INOUT input or output */
    init_bo_view_from_info(&vins[0], &in_info[0], NULL, 0u, LITENPU_IO_LAYOUT_RAW);
    vins[0].data = litenpu_bo_host_ptr(hv_in);
    vins[1] = v_state_dev;
    init_bo_view_from_info(&vouts[0], &out_info[0], NULL, 0u, LITENPU_IO_LAYOUT_RAW);
    vouts[0].data = litenpu_bo_host_ptr(hv_out);
    init_bo_view_from_info(&vouts[1], &out_info[1], NULL, 0u, LITENPU_IO_LAYOUT_RAW);
    vouts[1].data = litenpu_bo_host_ptr(hv_state);
    rc = litenpu_session_run(sess, vins, 2u, vouts, 2u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "session_run STATE_INOUT in DEVICE_ONLY");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "STATE_INOUT", "sess STATE_INOUT in err");

    init_bo_view_from_info(&vins[1], &in_info[1], NULL, 0u, LITENPU_IO_LAYOUT_RAW);
    vins[1].data = litenpu_bo_host_ptr(hv_state);
    vouts[1] = v_state_dev;
    rc = litenpu_session_run(sess, vins, 2u, vouts, 2u, &st);
    CHECK_EQ_INT(rc, LITENPU_ERR_UNSUPPORTED_OP, "session_run STATE_INOUT out DEVICE_ONLY");
    CHECK_ERR_CONTAINS(litenpu_session_last_error(sess), "STATE_INOUT", "sess STATE_INOUT out err");

    /* 6d. Direct runner_run_multi rejects DEVICE_ONLY bound to STATE_INOUT */
    memset(rins, 0, sizeof(rins));
    memset(routs, 0, sizeof(routs));
    rins[0].data      = litenpu_bo_host_ptr(hv_in);
    rins[0].byte_size = in_info[0].byte_size;
    rins[0].bo_opt    = hv_in;
    rins[1].data      = NULL;
    rins[1].byte_size = in_info[1].byte_size;
    rins[1].bo_opt    = dev_state;
    routs[0].data      = litenpu_bo_host_ptr(hv_out);
    routs[0].byte_size = out_info[0].byte_size;
    routs[0].bo_opt    = hv_out;
    routs[1].data      = litenpu_bo_host_ptr(hv_state);
    routs[1].byte_size = out_info[1].byte_size;
    routs[1].bo_opt    = hv_state;
    CHECK_EQ_INT(litenpu_runner_run_multi(runner, rins, 2u, routs, 2u, &st),
                 LITENPU_ERR_UNSUPPORTED_OP, "runner STATE_INOUT in DEVICE_ONLY");

    rins[1].data   = litenpu_bo_host_ptr(hv_state);
    rins[1].bo_opt = hv_state;
    routs[1].data  = NULL;
    routs[1].bo_opt = dev_state;
    CHECK_EQ_INT(litenpu_runner_run_multi(runner, rins, 2u, routs, 2u, &st),
                 LITENPU_ERR_UNSUPPORTED_OP, "runner STATE_INOUT out DEVICE_ONLY");

    CHECK(get_submitted_jobs(dev) == jobs_before,
          "STATE_INOUT rejections must submit 0 HW jobs");

    litenpu_runner_destroy(runner);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    CHECK_EQ_INT(litenpu_bo_free(dev, dev_state), LITENPU_OK, "free dev_state");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_state), LITENPU_OK, "free hv_state");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_in), LITENPU_OK, "free hv_in");
    CHECK_EQ_INT(litenpu_bo_free(dev, hv_out), LITENPU_OK, "free hv_out");
    litenpu_close(dev);
    free(pkg);
    printf("STATE_INOUT_OK\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <mode> [args...]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "baseline") == 0 && argc == 14) {
        return run_mode_baseline(
            argv[2], argv[3], argv[4],
            argv[5], argv[6], argv[7],
            argv[8], argv[9], argv[10],
            argv[11], argv[12], argv[13]);
    }
    if (strcmp(argv[1], "staging") == 0 && argc == 4) {
        return run_mode_staging(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "quant") == 0 && argc == 3) {
        return run_mode_quant(argv[2]);
    }
    if (strcmp(argv[1], "layout_prepack") == 0 && argc == 3) {
        return run_mode_layout_prepack(argv[2]);
    }
    if (strcmp(argv[1], "cpu_fallback") == 0 && argc == 4) {
        return run_mode_cpu_fallback(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "state_inout") == 0 && argc == 3) {
        return run_mode_state_inout(argv[2]);
    }
    fprintf(stderr, "invalid mode/argc: mode=%s argc=%d\n", argv[1], argc);
    return 2;
}
"""


def _compile_harness(work: Path) -> Path:
    env = get_tool_env(include_vivado=False)
    cc = _find_cc(path=env.get("PATH"))
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _DRIVER_DIR / "kernel" / "include"

    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    backend_srcs = (
        _manifest_sources("LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )

    src = work / "d1_6a_mem_kind_probe.c"
    src.write_text(_HARNESS_C, encoding="utf-8")
    obj_dir = work / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)

    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_LINK_LINUX_BACKENDS",
        "-O0",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]

    jobs: list[tuple[Path, Path, list[str]]] = []
    for path in [src, *common_srcs, *backend_srcs]:
        is_backend = path.parent.resolve() == bak_dir.resolve()
        std = "-std=gnu99" if is_backend else "-std=c99"
        obj = obj_dir / f"{path.parent.name}_{path.stem}.o"
        jobs.append((path, obj, [cc, std, *base_flags, "-c", str(path), "-o", str(obj)]))

    def _compile_one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        path, _obj, argv = job
        proc = subprocess.run(
            argv,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return path, proc

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_compile_one, jobs))
    for path, proc in results:
        if proc.returncode != 0:
            raise RuntimeError(
                f"Compile failed for {path.name} (rc={proc.returncode}):\n"
                f"{proc.stdout}{proc.stderr}"
            )

    objs = [str(obj) for _path, obj, _argv in jobs]
    out_bin = work / "d1_6a_mem_kind_probe"
    link = subprocess.run(
        [cc, "-O0", "-pthread", *objs, "-lm", "-o", str(out_bin)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if link.returncode != 0:
        raise RuntimeError(f"Link failed (rc={link.returncode}):\n{link.stdout}{link.stderr}")
    return out_bin


class D16aMemKindAdmissionTest(unittest.TestCase):
    """Verify WP D1.6a explicit memory_kind classification and DEVICE_ONLY rejection matrix."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env(include_vivado=False)
        shutil.rmtree(_WORK_ROOT, ignore_errors=True)
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls.probe = _compile_harness(_WORK_ROOT)
        cls.fixtures = _compile_fixtures(_WORK_ROOT / "fixtures")

    def _run_probe(self, *args: str) -> str:
        proc = subprocess.run(
            [str(self.probe), *args],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"probe failed args={args} rc={proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        return proc.stdout

    def test_01_device_only_metadata_and_host_visible_0ulp_baseline(self) -> None:
        g = self.fixtures["direct_gemm"]
        u = self.fixtures["unaligned_head"]
        c = self.fixtures["conv_nchw_prepack"]
        fb = self.fixtures["cpu_fallback_hybrid"]
        out = self._run_probe(
            "baseline",
            str(g.pkg), str(g.in_bytes), str(g.exp_bytes),
            str(u.pkg), str(u.in_bytes), str(u.exp_bytes),
            str(c.pkg), str(c.in_bytes), str(c.exp_bytes),
            str(fb.pkg), str(fb.in_bytes), str(fb.exp_bytes),
        )
        self.assertIn("BASELINE_OK", out)

    def test_02_device_only_host_staging_and_invalid_mem_kind_matrix(self) -> None:
        g = self.fixtures["direct_gemm"]
        u = self.fixtures["unaligned_head"]
        out = self._run_probe("staging", str(g.pkg), str(u.pkg))
        self.assertIn("STAGING_OK", out)

    def test_03_device_only_quantization_float_rejection(self) -> None:
        g = self.fixtures["direct_gemm"]
        out = self._run_probe("quant", str(g.pkg))
        self.assertIn("QUANT_OK", out)

    def test_04_device_only_layout_transform_and_prepack_rejection(self) -> None:
        c = self.fixtures["conv_nchw_prepack"]
        out = self._run_probe("layout_prepack", str(c.pkg))
        self.assertIn("LAYOUT_PREPACK_OK", out)

    def test_05_device_only_cpu_fallback_and_force_cpu_rejection(self) -> None:
        fb = self.fixtures["cpu_fallback_hybrid"]
        g = self.fixtures["direct_gemm"]
        out = self._run_probe("cpu_fallback", str(fb.pkg), str(g.pkg))
        self.assertIn("CPU_FALLBACK_OK", out)

    def test_06_device_only_state_inout_rejection(self) -> None:
        s = self.fixtures["state_inout_gemm"]
        out = self._run_probe("state_inout", str(s.pkg))
        self.assertIn("STATE_INOUT_OK", out)


if __name__ == "__main__":
    unittest.main()
