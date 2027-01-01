#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Contract tests for RTL Top 1: ``HWOpMode.GEMM`` with ``out_dtype == DType.INT32``.

Verifies end-to-end contract parity across:
  * ``compiler/emulator.py`` (``GoldenTileEmulator``) vs C99 ``mock://``
    (``litenpu_model_load_buffer`` + ``litenpu_context_run``) — 0-ULP bit-exact
    match across diverse shapes (``M in {1, 3, 17, 32}``, ``K in {32, 128, 1024}``,
    ``N in {32, 64, 256}``) for both ``INT8xINT8`` and ``W4A8 GROUP_QUANT``
    (``bs=32`` and ``bs=128``, ``asym_w_zp=0/1``, ``INT4`` and ``UINT4``),
    including 32-bit two's-complement wrapping accumulation.
  * Default ``mock://`` ``dtype_mask`` derivation (``CORE_BASE=0x12``,
    ``CNN=0x16``, ``FULL=0x76``) and explicit URI override (``dtypes=0x66``,
    ``0x06``, ``0x02``).
  * Negative capability & structural checks:
      - Old bitstreams lacking ``INT32`` bit 4 (``0x66``, ``0x06``, ``0x02``)
        deterministically fail with ``LITENPU_ERR_HW_CAPS_MISMATCH``.
      - Illegal flags on ``GEMM out_dtype == INT32`` (``fused_lut=1``,
        ``per_channel=1``, ``reuse_epi=1``, ``spatial_im2col=1``, non-group
        ``asym_w_zp=1``, ``out_row_stride < tn * 4``) deterministically fail
        with ``LITENPU_ERR_BAD_PACKAGE``.
      - Output buffer too small for 4-byte span (while still large enough for
        1-byte span) is deterministically rejected by validator/loader and
        ``litenpu_reloc_binding``, and ``EPI`` space is neither accessed nor
        required.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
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
    LayerFlags,
    OpType,
    QuantScheme,
    compute_crc32,
    get_build_dir,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import _plan_contract_gen as pg  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR  # noqa: E402
from litenpu.compiler.lowering import lower_graph_ir  # noqa: E402

# Default mock device geometry (matches `litenpu_mock_cfg_init_default` in `litenpu_internal.h`)
_MOCK_HW_CFG = HardwareConfig(
    tile_m=16,
    tile_n=16,
    tile_k=16,
    simd_k=8,
    lanes_n=8,
    dma_bus_width=128,
    features="FULL",
    onchip_arena_bytes=64 * 1024,
)

# Public `litenpu.h` error / diagnostic constants
_LITENPU_OK = 0
_LITENPU_ERR_HW_CAPS_MISMATCH = -8
_LITENPU_ERR_BOUNDS = -14
_LITENPU_ERR_BAD_PACKAGE = -26
_LITENPU_ERR_BAD_PLAN = -27
_LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH = 3

_WORK_DIR = Path(get_build_dir("test_tmp", "gemm_int32_out_contract"))
_MOCK_DRIVER_DIR = Path(get_build_dir("driver_mock"))

_MOCK_RUNNER_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

static uint8_t *read_file_all(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int write_file_all(const char *path, const void *buf, size_t len)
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

int main(int argc, char **argv)
{
    const char *mode;
    const char *uri;
    litenpu_device_t *dev = NULL;
    int rc;

    if (argc < 3) {
        fprintf(stderr, "usage: %s <hw_info|load_only|run> <uri> [pkg] [in] [out]\n", argv[0]);
        return 2;
    }
    mode = argv[1];
    uri = argv[2];

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        printf("{\"open_rc\": %d}\n", rc);
        return 0;
    }

    if (strcmp(mode, "hw_info") == 0) {
        litenpu_device_info_t dinfo;
        memset(&dinfo, 0, sizeof(dinfo));
        rc = litenpu_get_device_info(dev, &dinfo);
        printf("{\"open_rc\": 0, \"info_rc\": %d, \"feature_mask\": %u, \"dtype_mask\": %u}\n",
               rc, dinfo.feature_mask, dinfo.dtype_mask);
        litenpu_close(dev);
        return 0;
    }

    if (argc < 4) {
        litenpu_close(dev);
        return 2;
    }
    {
        size_t pkg_len = 0u;
        uint8_t *pkg = read_file_all(argv[3], &pkg_len);
        litenpu_model_cfg_t mcfg;
        litenpu_model_t *model = NULL;
        litenpu_load_diag_t diag;

        if (pkg == NULL) {
            litenpu_close(dev);
            fprintf(stderr, "failed to read pkg %s\n", argv[3]);
            return 3;
        }
        litenpu_model_cfg_init_default(&mcfg);
        mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
        litenpu_load_diag_init(&diag);

        rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg, &model, &diag);
        if (strcmp(mode, "load_only") == 0 || rc != LITENPU_OK) {
            printf("{\"open_rc\": 0, \"load_rc\": %d, \"diag_code\": %d, \"diag_cause\": %u, "
                   "\"diag_section\": %u, \"diag_expected\": %llu, \"diag_actual\": %llu}\n",
                   rc, diag.code, (unsigned)diag.cause, (unsigned)diag.section_id,
                   (unsigned long long)diag.expected, (unsigned long long)diag.actual);
            if (model != NULL) {
                litenpu_model_destroy(model);
            }
            free(pkg);
            litenpu_close(dev);
            return 0;
        }

        if (argc < 6) {
            litenpu_model_destroy(model);
            free(pkg);
            litenpu_close(dev);
            return 2;
        }
        {
            litenpu_io_info_t in_info;
            litenpu_io_info_t out_info;
            litenpu_context_cfg_t ccfg;
            litenpu_context_t *ctx = NULL;
            litenpu_tensor_view_t in_view;
            litenpu_tensor_view_t out_view;
            litenpu_run_stats_t stats;
            size_t in_len = 0u;
            uint8_t *in_buf = read_file_all(argv[4], &in_len);
            uint8_t *out_buf = NULL;
            uint32_t d;

            if (in_buf == NULL) {
                litenpu_model_destroy(model);
                free(pkg);
                litenpu_close(dev);
                return 3;
            }
            memset(&in_info, 0, sizeof(in_info));
            memset(&out_info, 0, sizeof(out_info));
            rc = litenpu_model_get_input_info(model, 0u, &in_info);
            if (rc == LITENPU_OK) {
                rc = litenpu_model_get_output_info(model, 0u, &out_info);
            }
            if (rc != LITENPU_OK) {
                printf("{\"open_rc\": 0, \"load_rc\": 0, \"io_rc\": %d}\n", rc);
                free(in_buf);
                litenpu_model_destroy(model);
                free(pkg);
                litenpu_close(dev);
                return 0;
            }
            out_buf = (uint8_t *)calloc(1u, out_info.byte_size > 0u ? out_info.byte_size : 1u);
            if (out_buf == NULL) {
                free(in_buf);
                litenpu_model_destroy(model);
                free(pkg);
                litenpu_close(dev);
                return 4;
            }
            litenpu_context_cfg_init_default(&ccfg);
            ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
            rc = litenpu_model_create_context(model, &ccfg, &ctx);
            if (rc != LITENPU_OK || ctx == NULL) {
                printf("{\"open_rc\": 0, \"load_rc\": 0, \"ctx_rc\": %d}\n", rc);
                free(out_buf);
                free(in_buf);
                litenpu_model_destroy(model);
                free(pkg);
                litenpu_close(dev);
                return 0;
            }

            litenpu_tensor_view_init(&in_view);
            in_view.data = in_buf;
            in_view.dtype = in_info.dtype;
            in_view.layout = in_info.layout;
            in_view.ndim = in_info.ndim;
            for (d = 0u; d < in_info.ndim && d < 4u; ++d) {
                in_view.shape[d] = (int64_t)in_info.shape[d];
            }

            litenpu_tensor_view_init(&out_view);
            out_view.data = out_buf;
            out_view.dtype = out_info.dtype;
            out_view.layout = out_info.layout;
            out_view.ndim = out_info.ndim;
            for (d = 0u; d < out_info.ndim && d < 4u; ++d) {
                out_view.shape[d] = (int64_t)out_info.shape[d];
            }

            memset(&stats, 0, sizeof(stats));
            rc = litenpu_context_run(ctx, &in_view, 1u, &out_view, 1u, &stats);
            if (rc == LITENPU_OK) {
                if (write_file_all(argv[5], out_buf, out_info.byte_size) != 0) {
                    rc = -999;
                }
            }
            printf("{\"open_rc\": 0, \"load_rc\": 0, \"run_rc\": %d, "
                   "\"out_dtype\": %u, \"out_bytes\": %u, "
                   "\"hw_layers\": %u, \"cpu_fallback_layers\": %u, "
                   "\"last_error\": \"%s\"}\n",
                   rc, (unsigned)out_info.dtype, (unsigned)out_info.byte_size,
                   stats.hw_layers, stats.cpu_fallback_layers,
                   litenpu_context_last_error(ctx));

            litenpu_context_destroy(ctx);
            free(out_buf);
            free(in_buf);
        }
        litenpu_model_destroy(model);
        free(pkg);
    }
    litenpu_close(dev);
    return 0;
}
'''

_RELOC_BINDING_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_reloc_binding.h"

static uint8_t *read_file_all(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

int main(int argc, char **argv)
{
    size_t desc_len = 0u;
    uint8_t *desc;
    uint32_t words[LP_HWD_FIELD_COUNT];
    lp_hwd_eval_inputs_t in;
    lp_hwd_eval_result_t res;
    uint8_t space_access[LP_RELOC_BINDING_SPACE_COUNT];
    int eval_rc;
    uint64_t out_span;
    int bounds_exact;
    int bounds_short_1;
    int bounds_1b_only;
    uint64_t span_1b;

    if (argc < 3) {
        fprintf(stderr, "usage: %s <desc64.bin> <dtype_mask_hex>\n", argv[0]);
        return 2;
    }
    desc = read_file_all(argv[1], &desc_len);
    if (desc == NULL || desc_len != LP_HWD_BYTES) {
        free(desc);
        return 3;
    }

    lp_hwd_desc_unpack(desc, words);
    memset(&in, 0, sizeof(in));
    in.tile_m = 16u;
    in.tile_n = 16u;
    in.tile_k = 16u;
    in.simd_k = 8u;
    in.lanes_n = 8u;
    in.dma_bytes = 16u;
    in.feature_mask = 0x0Fu;
    in.dtype_mask = (uint32_t)strtoul(argv[2], NULL, 0);
    in.onchip_bytes = 64ULL * 1024ULL;

    eval_rc = lp_hwd_eval_desc_ex(words, &in, &res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);
    memset(space_access, 0, sizeof(space_access));
    if (eval_rc == LP_HWD_RULE_OK) {
        lp_reloc_binding_note_descriptor_access(space_access, &res);
    }

    out_span = res.operand_span[LP_HWD_ROLE_OUT];
    bounds_exact = lp_reloc_binding_bounds_check(0ULL, out_span, out_span, 0ULL);
    bounds_short_1 = lp_reloc_binding_bounds_check(0ULL, out_span > 0ULL ? out_span - 1ULL : 0ULL, out_span, 0ULL);
    span_1b = out_span / 4ULL;
    bounds_1b_only = lp_reloc_binding_bounds_check(0ULL, span_1b, out_span, 0ULL);

    printf("{\"eval_rc\": %d, \"used_operands\": %u, "
           "\"epi_used\": %u, \"out_used\": %u, \"out_span\": %llu, "
           "\"epi_space\": %u, \"epi_access\": %u, \"out_access\": %u, "
           "\"bounds_exact\": %d, \"bounds_short_1\": %d, \"bounds_1b_only\": %d}\n",
           eval_rc, (unsigned)res.used_operands,
           (unsigned)((res.used_operands >> LP_HWD_ROLE_EPI) & 1u),
           (unsigned)((res.used_operands >> LP_HWD_ROLE_OUT) & 1u),
           (unsigned long long)out_span,
           (unsigned)res.operand_space[LP_HWD_ROLE_EPI],
           (unsigned)space_access[LP_HWD_SPACE_AUX_KV],
           (unsigned)space_access[res.operand_space[LP_HWD_ROLE_OUT]],
           bounds_exact, bounds_short_1, bounds_1b_only);

    free(desc);
    return 0;
}
'''


def _wrap_i32_w8a8(x_s8: np.ndarray, w_s8: np.ndarray) -> np.ndarray:
    """Exact 32-bit two's-complement wrapping W8A8 matmul ``x_s8 @ w_s8.T``."""
    M, K = x_s8.shape
    N = w_s8.shape[0]
    acc = np.zeros((M, N), dtype=np.uint32)
    for k0 in range(0, K, 16):
        xk = x_s8[:, k0:k0 + 16].astype(np.int64)
        wk = w_s8[:, k0:k0 + 16].astype(np.int64)
        prod = (xk @ wk.T) & 0xFFFFFFFF
        acc = (acc + prod.astype(np.uint32)).astype(np.uint32)
    return acc.view(np.int32)


def _wrap_i32_w4a8_gq(
    x_s8: np.ndarray,
    w_s4: np.ndarray,
    g_mult_u16: np.ndarray,
    g_wzp_s8: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Exact 32-bit two's-complement wrapping W4A8 GROUP_QUANT matmul."""
    M, K = x_s8.shape
    N = w_s4.shape[0]
    ng = K // group_size
    acc = np.zeros((M, N), dtype=np.uint32)
    for g in range(ng):
        xg = x_s8[:, g * group_size:(g + 1) * group_size].astype(np.int64)
        wg = w_s4[:, g * group_size:(g + 1) * group_size].astype(np.int64) - g_wzp_s8[:, g:g + 1].astype(np.int64)
        dot = ((xg @ wg.T) & 0xFFFFFFFF).astype(np.uint32)
        contrib = (dot * g_mult_u16[:, g].astype(np.uint32)[None, :]).astype(np.uint32)
        acc = (acc + contrib).astype(np.uint32)
    return acc.view(np.int32)


def _build_gemm_int32_pkg(
    *,
    M: int,
    K: int,
    N: int,
    w_dtype: DType,
    weights: np.ndarray,
    hw_config: HardwareConfig = _MOCK_HW_CFG,
    group_size: int = 0,
    g_mult_u16: np.ndarray | None = None,
    g_wzp_s8: np.ndarray | None = None,
    set_asym_flag: bool = False,
) -> bytes:
    """Build a valid v6 package for a single ``GEMM`` layer with ``out_dtype == DType.INT32``."""
    tensors = {
        "X": TensorIR(
            name="X",
            shape_nhwc=(M, 1, K),
            dtype=DType.INT8,
            quant_scheme=QuantScheme.PER_TENSOR_SYM,
            scale=np.array(1.0, dtype=np.float32),
            zero_point=0,
            logical_shape=(M, K),
        ),
        "Y": TensorIR(
            name="Y",
            shape_nhwc=(M, 1, N),
            dtype=DType.INT32,
            quant_scheme=QuantScheme.PER_TENSOR_SYM,
            scale=np.array(1.0, dtype=np.float32),
            zero_point=0,
            logical_shape=(M, N),
        ),
    }
    layer_kwargs = dict(
        name="gemm_i32",
        op_type=OpType.GEMM,
        inputs=["X"],
        output="Y",
        in_dtype=DType.INT8,
        w_dtype=w_dtype,
        out_dtype=DType.INT32,
        in_h=M,
        in_w=1,
        in_c=K,
        out_h=M,
        out_w=1,
        out_c=N,
        weights_nhwc_i8=weights,
        effective_bias_i32=np.zeros((N,), dtype=np.int32),
        mult_i32=np.ones((N,), dtype=np.int32),
        rshift_u8=np.zeros((N,), dtype=np.uint8),
    )
    if group_size > 0:
        ng = K // group_size
        layer_kwargs.update(
            group_size=group_size,
            w_scales_ng=np.ones((N, ng), dtype=np.float32),
            g_mult_u16=g_mult_u16,
            g_wzp_s8=g_wzp_s8,
        )
    layer = LayerIR(**layer_kwargs)
    gir = GraphIR(
        name=f"gemm_i32_{M}x{K}x{N}",
        input_name="X",
        output_name="Y",
        input_nchw_shape=(M, K),
        output_onnx_shape=(M, N),
        input_scale=1.0,
        input_zp=0,
        output_scale=1.0,
        output_zp=0,
        input_dtype=DType.INT8,
        output_dtype=DType.INT32,
        tensors=tensors,
        layers=[layer],
    )
    lowered = lower_graph_ir(gir, hw_config)
    ld = lowered.layer_descs[0]
    ld.flags = int(ld.flags) & ~int(LayerFlags.PER_CHANNEL_REQ)
    if set_asym_flag:
        ld.flags = int(ld.flags) | int(LayerFlags.ASYM_WEIGHT_ZP)
    built = pb.build_v6_plan_from_graph_ir(gir, lowered)
    return ps.build_v6_package(built.plan)


def _fnv1a64(data: bytes) -> int:
    h = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _section_entry(raw: bytes | bytearray, section_id: int) -> tuple[int, int, int]:
    count = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT))[0]
    dir_off = int(ps.PKG_V6_DIRECTORY_OFFSET)
    for idx in range(int(count)):
        pos = dir_off + idx * int(ps.SECTION_ENTRY_BYTES)
        sid, _flags, offset, size, _align, _crc, _res, _h = struct.unpack_from(
            "<HHIIIIIQ", raw, pos
        )
        if int(sid) == int(section_id):
            return pos, int(offset), int(size)
    raise AssertionError(f"section {section_id} not found")


def _repair_payload_crc(raw: bytearray) -> None:
    hdr_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE))[0]
    total_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE))[0]
    body = bytes(raw[int(hdr_size):int(total_size)])
    struct.pack_into(
        "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32), int(compute_crc32(body))
    )


def _mutate_section(raw: bytes, section_id: int, rel_off: int, new_bytes: bytes) -> bytes:
    out = bytearray(raw)
    entry_pos, offset, size = _section_entry(out, section_id)
    start = offset + int(rel_off)
    out[start:start + len(new_bytes)] = new_bytes
    payload = bytes(out[offset:offset + size])
    struct.pack_into(
        "<I", out, entry_pos + int(ps.LP_SECTION_ENTRY_OFFSET_CRC32), int(compute_crc32(payload))
    )
    struct.pack_into(
        "<Q", out, entry_pos + int(ps.LP_SECTION_ENTRY_OFFSET_HASH), _fnv1a64(payload)
    )
    _repair_payload_crc(out)
    return bytes(out)


def _set_bits(word: int, shift: int, mask: int, val: int) -> int:
    return (word & ~(mask << shift)) | ((val & mask) << shift)


def _mutate_last_template_words(pkg: bytes, mutator) -> bytes:
    """Mutate the last 64-byte template descriptor in ``pkg`` (an accum_out tile) and repair CRCs."""
    _, tmpl_off, tmpl_size = _section_entry(pkg, ps.SECTION_ID_TEMPLATES)
    assert tmpl_size >= hwd.HWD_BYTES and (tmpl_size % hwd.HWD_BYTES) == 0
    rel_off = tmpl_size - hwd.HWD_BYTES
    words = list(struct.unpack_from("<16I", pkg, tmpl_off + rel_off))
    mutator(words)
    return _mutate_section(pkg, ps.SECTION_ID_TEMPLATES, rel_off, struct.pack("<16I", *words))


class TestGemmInt32OutContract(unittest.TestCase):
    """End-to-end contract tests for ``HWOpMode.GEMM`` with ``out_dtype == DType.INT32``."""

    mock_probe_bin: Path
    reloc_probe_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        lib_a = _MOCK_DRIVER_DIR / "liblitenpu.a"
        if not lib_a.exists():
            subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    f"OUT_DIR={_MOCK_DRIVER_DIR}",
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    "all",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        cls.mock_probe_bin = _WORK_DIR / "mock_runner_probe"
        mock_src = _WORK_DIR / "mock_runner_probe.c"
        mock_src.write_text(_MOCK_RUNNER_PROBE_SRC, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                str(mock_src),
                str(lib_a),
                "-pthread",
                "-lm",
                "-o",
                str(cls.mock_probe_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        cls.reloc_probe_bin = _WORK_DIR / "reloc_binding_probe"
        reloc_src = _WORK_DIR / "reloc_binding_probe.c"
        reloc_src.write_text(_RELOC_BINDING_PROBE_SRC, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
                str(reloc_src),
                str(_REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
                "-o",
                str(cls.reloc_probe_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def _run_mock_probe(self, *args: str) -> dict:
        proc = subprocess.run(
            [str(self.mock_probe_bin), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())

    def _run_reloc_probe(self, desc64: bytes, dtype_mask: int) -> dict:
        desc_path = _WORK_DIR / "probe_desc64.bin"
        desc_path.write_bytes(desc64)
        proc = subprocess.run(
            [str(self.reloc_probe_bin), str(desc_path), hex(dtype_mask)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())

    def _execute_and_verify(
        self,
        tag: str,
        pkg: bytes,
        x_s8: np.ndarray,
        ref_i32: np.ndarray,
    ) -> None:
        M, N = ref_i32.shape
        emu = GoldenTileEmulator(pkg, hw_config=_MOCK_HW_CFG)
        y_emu = emu.run(x_s8)
        self.assertEqual(y_emu.dtype, np.int32, f"{tag}: emulator output dtype")
        self.assertTrue(
            np.array_equal(y_emu.reshape(M, N), ref_i32),
            f"{tag}: emulator vs reference mismatch",
        )

        pkg_path = _WORK_DIR / f"{tag}.pkg.bin"
        in_path = _WORK_DIR / f"{tag}.in.bin"
        out_path = _WORK_DIR / f"{tag}.out.bin"
        pkg_path.write_bytes(pkg)
        in_path.write_bytes(np.ascontiguousarray(x_s8, dtype=np.int8).tobytes())

        res = self._run_mock_probe("run", "mock://1", str(pkg_path), str(in_path), str(out_path))
        self.assertEqual(res.get("open_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("load_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("run_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("out_dtype"), int(DType.INT32), f"{tag}: {res}")
        self.assertEqual(res.get("out_bytes"), M * N * 4, f"{tag}: {res}")
        self.assertEqual(res.get("cpu_fallback_layers"), 0, f"{tag}: expected pure-HW path, got {res}")
        self.assertGreaterEqual(res.get("hw_layers", 0), 1, f"{tag}: {res}")

        y_mock = np.frombuffer(out_path.read_bytes(), dtype="<i4").reshape(M, N)
        self.assertTrue(
            np.array_equal(y_mock, y_emu.reshape(M, N)),
            f"{tag}: C99 mock:// vs emulator mismatch (max abs diff="
            f"{int(np.max(np.abs(y_mock.astype(np.int64) - y_emu.reshape(M, N).astype(np.int64))))})",
        )

    def test_01_default_mock_dtype_mask_includes_int32(self) -> None:
        cases = [
            ("mock://1?features=0", 0x00, 0x12),
            ("mock://1?features=3", 0x03, 0x16),
            ("mock://1?features=15", 0x0F, 0x76),
            ("mock://1", 0x0F, 0x76),
            # Explicit old-bitstream URI overrides remain intact
            ("mock://1?features=0&dtypes=0x02", 0x00, 0x02),
            ("mock://1?features=3&dtypes=0x06", 0x03, 0x06),
            ("mock://1?features=15&dtypes=0x66", 0x0F, 0x66),
        ]
        for uri, exp_feat, exp_dm in cases:
            with self.subTest(uri=uri):
                res = self._run_mock_probe("hw_info", uri)
                self.assertEqual(res["open_rc"], _LITENPU_OK)
                self.assertEqual(res["info_rc"], _LITENPU_OK)
                self.assertEqual(res["feature_mask"], exp_feat)
                self.assertEqual(res["dtype_mask"], exp_dm)

    def test_02_int8_gemm_int32_out_bit_exact_diverse_shapes(self) -> None:
        shapes = [
            (1, 32, 32),
            (3, 128, 64),
            (17, 128, 64),
            (17, 1024, 64),
            (32, 128, 256),
            (3, 1024, 256),
        ]
        for idx, (M, K, N) in enumerate(shapes):
            with self.subTest(shape=(M, K, N)):
                rng = np.random.default_rng(100 + idx)
                x = rng.integers(-128, 128, size=(M, K), dtype=np.int8)
                w = rng.integers(-128, 128, size=(N, K), dtype=np.int8)
                pkg = _build_gemm_int32_pkg(M=M, K=K, N=N, w_dtype=DType.INT8, weights=w)
                ref = _wrap_i32_w8a8(x, w)
                self._execute_and_verify(f"w8a8_{M}x{K}x{N}", pkg, x, ref)

    def test_03_w4a8_group_quant_int32_out_bit_exact(self) -> None:
        cases = [
            # (M, K, N, bs, asym_w_zp, w_dtype, wrap_stress)
            (1, 32, 32, 32, 0, DType.INT4, False),
            (3, 128, 64, 32, 1, DType.INT4, False),
            (17, 128, 64, 32, 1, DType.UINT4, False),
            (1, 128, 32, 128, 0, DType.INT4, False),
            (17, 128, 64, 128, 1, DType.INT4, False),
            (32, 1024, 256, 32, 1, DType.INT4, False),
            (32, 1024, 64, 128, 1, DType.INT4, True),
        ]
        for idx, (M, K, N, bs, asym, w_dt, wrap_stress) in enumerate(cases):
            with self.subTest(case=(M, K, N, bs, asym, w_dt.name, wrap_stress)):
                rng = np.random.default_rng(200 + idx)
                ng = K // bs
                if wrap_stress:
                    # Force 32-bit two's-complement accumulator wrap across groups
                    x = np.full((M, K), -128, dtype=np.int8)
                    w_raw = np.full((N, K), -8, dtype=np.int8)
                    g_mult = np.full((N, ng), 1023, dtype=np.uint16)
                    g_wzp = np.full((N, ng), 7, dtype=np.int8)
                    w_s4 = w_raw
                else:
                    x = rng.integers(-128, 128, size=(M, K), dtype=np.int8)
                    if w_dt == DType.UINT4:
                        w_u4 = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
                        w_raw = w_u4
                        w_s4 = (w_u4.astype(np.int16) - 8).astype(np.int8)
                    else:
                        w_s4 = rng.integers(-8, 8, size=(N, K), dtype=np.int8)
                        w_raw = w_s4
                    g_mult = rng.integers(1, 512, size=(N, ng), dtype=np.uint16)
                    g_wzp = (
                        rng.integers(-8, 8, size=(N, ng), dtype=np.int8)
                        if asym
                        else np.zeros((N, ng), dtype=np.int8)
                    )
                pkg = _build_gemm_int32_pkg(
                    M=M,
                    K=K,
                    N=N,
                    w_dtype=w_dt,
                    weights=w_raw,
                    group_size=bs,
                    g_mult_u16=g_mult,
                    g_wzp_s8=g_wzp,
                    set_asym_flag=bool(asym),
                )
                ref = _wrap_i32_w4a8_gq(x, w_s4, g_mult, g_wzp, bs)
                self._execute_and_verify(
                    f"w4gq_{w_dt.name}_{M}x{K}x{N}_bs{bs}_a{asym}",
                    pkg,
                    x,
                    ref,
                )

    def test_04_old_bitstream_dtype_mask_rejected_hw_caps_mismatch(self) -> None:
        rng = np.random.default_rng(301)
        w8 = rng.integers(-32, 32, size=(32, 32), dtype=np.int8)
        pkg_w8 = _build_gemm_int32_pkg(M=3, K=32, N=32, w_dtype=DType.INT8, weights=w8)
        pkg_w8_path = _WORK_DIR / "old_bs_w8.pkg.bin"
        pkg_w8_path.write_bytes(pkg_w8)

        w4 = rng.integers(-8, 8, size=(32, 32), dtype=np.int8)
        pkg_w4 = _build_gemm_int32_pkg(
            M=3,
            K=32,
            N=32,
            w_dtype=DType.INT4,
            weights=w4,
            group_size=32,
            g_mult_u16=np.ones((32, 1), dtype=np.uint16),
            g_wzp_s8=np.zeros((32, 1), dtype=np.int8),
        )
        pkg_w4_path = _WORK_DIR / "old_bs_w4.pkg.bin"
        pkg_w4_path.write_bytes(pkg_w4)

        old_bitstream_cases = [
            ("mock://1?features=15&dtypes=0x66", pkg_w8_path, 0x66),
            ("mock://1?features=3&dtypes=0x06", pkg_w8_path, 0x06),
            ("mock://1?features=0&dtypes=0x02", pkg_w8_path, 0x02),
            ("mock://1?features=15&dtypes=0x66", pkg_w4_path, 0x66),
        ]
        for uri, pkg_path, exp_actual_dm in old_bitstream_cases:
            with self.subTest(uri=uri, pkg=pkg_path.name):
                res = self._run_mock_probe("load_only", uri, str(pkg_path))
                self.assertEqual(res["load_rc"], _LITENPU_ERR_HW_CAPS_MISMATCH, res)
                self.assertEqual(res["diag_code"], _LITENPU_ERR_HW_CAPS_MISMATCH, res)
                self.assertEqual(res["diag_cause"], _LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH, res)
                self.assertEqual(res["diag_expected"], 1 << int(DType.INT32), res)
                self.assertEqual(res["diag_actual"], exp_actual_dm, res)

        # Emulator also rejects old bitstream HardwareConfig lacking DType.INT32
        old_hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            features="FULL",
            supported_dtypes=(DType.INT8, DType.UINT8, DType.INT4, DType.UINT4),
            onchip_arena_bytes=64 * 1024,
        )
        with self.assertRaises(ValueError) as cm:
            GoldenTileEmulator(pkg_w8, hw_config=old_hw_cfg)
        self.assertIn("INT32", str(cm.exception))

    def test_05_illegal_flags_and_stride_rejected(self) -> None:
        rng = np.random.default_rng(401)
        # Single-tile GEMM (M=3, K=16, N=16 -> 1 template with accum_out=1) so every mutation
        # hits template 0 directly on both capable (0x76) and old-bitstream (0x66) targets.
        w8 = rng.integers(-32, 32, size=(16, 16), dtype=np.int8)
        base_pkg = _build_gemm_int32_pkg(M=3, K=16, N=16, w_dtype=DType.INT8, weights=w8)

        w_flags = hwd.HWD_FIELD_FLAGS_WORD
        w_qcfg = hwd.HWD_FIELD_QUANT_CFG_WORD
        w_out_str = hwd.HWD_FIELD_OUT_ROW_STRIDE_WORD

        mutations = {
            "fused_lut": lambda w: w.__setitem__(
                w_flags, _set_bits(w[w_flags], hwd.HWD_FLAGS_FUSED_LUT_SHIFT, hwd.HWD_FLAGS_FUSED_LUT_MASK, 1)
            ),
            "per_channel": lambda w: w.__setitem__(
                w_flags, _set_bits(w[w_flags], hwd.HWD_FLAGS_PER_CHANNEL_SHIFT, hwd.HWD_FLAGS_PER_CHANNEL_MASK, 1)
            ),
            "reuse_epi": lambda w: w.__setitem__(
                w_qcfg, _set_bits(w[w_qcfg], hwd.HWD_QUANT_CFG_REUSE_EPI_SHIFT, hwd.HWD_QUANT_CFG_REUSE_EPI_MASK, 1)
            ),
            "spatial_im2col": lambda w: w.__setitem__(
                w_flags,
                _set_bits(w[w_flags], hwd.HWD_FLAGS_SPATIAL_IM2COL_SHIFT, hwd.HWD_FLAGS_SPATIAL_IM2COL_MASK, 1),
            ),
            "non_group_asym_w_zp": lambda w: w.__setitem__(
                w_flags, _set_bits(w[w_flags], hwd.HWD_FLAGS_ASYM_W_ZP_SHIFT, hwd.HWD_FLAGS_ASYM_W_ZP_MASK, 1)
            ),
            "stride_lt_4b_row": lambda w: w.__setitem__(
                w_out_str, _MOCK_HW_CFG.tile_n * 4 - 4
            ),
        }

        for name, mutator in mutations.items():
            with self.subTest(mutation=name):
                bad_pkg = _mutate_last_template_words(base_pkg, mutator)
                bad_path = _WORK_DIR / f"bad_{name}.pkg.bin"
                bad_path.write_bytes(bad_pkg)

                # Must be rejected as BAD_PACKAGE on capable hardware (dtypes=0x76)
                res = self._run_mock_probe("load_only", "mock://1", str(bad_path))
                self.assertEqual(res["load_rc"], _LITENPU_ERR_BAD_PACKAGE, f"{name}: {res}")

                # Must STILL be rejected as BAD_PACKAGE (not HW_CAPS_MISMATCH) on old bitstream (dtypes=0x66)
                res_old = self._run_mock_probe(
                    "load_only", "mock://1?features=15&dtypes=0x66", str(bad_path)
                )
                self.assertEqual(res_old["load_rc"], _LITENPU_ERR_BAD_PACKAGE, f"{name} old: {res_old}")

    def test_06_output_buffer_4b_span_and_no_epi_reloc_binding(self) -> None:
        rng = np.random.default_rng(501)
        M, K, N = 3, 32, 32
        w8 = rng.integers(-32, 32, size=(N, K), dtype=np.int8)
        pkg = _build_gemm_int32_pkg(M=M, K=K, N=N, w_dtype=DType.INT8, weights=w8)

        # 1. Direct C99 `lp_hwd_eval_desc_ex` + `lp_reloc_binding` verification on the emitted accum_out template
        _, tmpl_off, tmpl_size = _section_entry(pkg, ps.SECTION_ID_TEMPLATES)
        last_desc = pkg[tmpl_off + tmpl_size - hwd.HWD_BYTES:tmpl_off + tmpl_size]
        words = struct.unpack("<16I", last_desc)
        out_row_stride = words[hwd.HWD_FIELD_OUT_ROW_STRIDE_WORD]
        exp_4b_span = (M - 1) * out_row_stride + _MOCK_HW_CFG.tile_n * 4

        rb = self._run_reloc_probe(last_desc, 0x76)
        self.assertEqual(rb["eval_rc"], 0, rb)
        self.assertEqual(rb["epi_used"], 0, f"EPI must NOT be used for GEMM INT32: {rb}")
        self.assertEqual(rb["epi_space"], 0, f"EPI space must be RAW (0): {rb}")
        self.assertEqual(rb["out_used"], 1, rb)
        self.assertEqual(rb["out_span"], exp_4b_span, rb)
        self.assertEqual(rb["epi_access"], 0, f"EPI space must have zero access flags: {rb}")
        self.assertEqual(rb["out_access"], 2, f"OUT space must have WRITE access flag: {rb}")
        self.assertEqual(rb["bounds_exact"], 0, rb)
        self.assertEqual(rb["bounds_short_1"], -2, f"4B_span - 1 must fail BOUNDS: {rb}")
        self.assertEqual(rb["bounds_1b_only"], -2, f"1B-sized BO must fail BOUNDS: {rb}")

        # 2. Package loader/validator check: shrink output arena buffer size to fit 1B output
        #    but NOT 4B output (keeping input offset + 1B output valid, below 4B output end).
        parsed = ps.parse_v6_package(pkg)
        arena_slot_idx = 2  # canonical slot 2 = ARENA (holds input + output)
        arena_buf = parsed.plan.buffers[arena_slot_idx]
        # Shrink arena size by 64 bytes (still >> 1B output size, aligned, but < 4B output end)
        shrunk_arena = int(arena_buf.size) - 64
        self.assertGreater(shrunk_arena, M * K + M * N)
        bad_arena_pkg = _mutate_section(
            pkg,
            ps.SECTION_ID_BUFFERS,
            arena_slot_idx * pg.LP_BUFFER_SLOT_BYTES + pg.LP_BUFFER_SLOT_OFFSET_SIZE,
            struct.pack("<Q", shrunk_arena),
        )
        bad_arena_pkg = _mutate_section(
            bad_arena_pkg,
            ps.SECTION_ID_EXEC_PLAN,
            pg.LP_PLAN_HEADER_OFFSET_TOTAL_ARENA_BYTES,
            struct.pack("<I", shrunk_arena),
        )
        bad_arena_path = _WORK_DIR / "bad_small_out_arena.pkg.bin"
        bad_arena_path.write_bytes(bad_arena_pkg)

        res = self._run_mock_probe("load_only", "mock://1", str(bad_arena_path))
        self.assertIn(
            res["load_rc"],
            (_LITENPU_ERR_BOUNDS, _LITENPU_ERR_BAD_PACKAGE, _LITENPU_ERR_BAD_PLAN),
            f"Undersized 4B output buffer must be deterministically rejected: {res}",
        )


if __name__ == "__main__":
    unittest.main()
