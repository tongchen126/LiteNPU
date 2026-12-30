#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3B Wave 3B-1 (A6.0 + L4.3a + A6.1 + L4.3b) verification suite.

Verifies:
  1. Provisioned ORT 1.32.0 SDK gate decision (`build/verify/stage3b/sdk_gate_decision.json`)
     and exact Plugin EP ABI layout (`build/verify/stage3b/ort_1_32_ep_abi_layout.json`) with
     zero hardcoded absolute paths.
  2. `env.sh` safe discovery under `set -euo pipefail` + `driver/ort.mk` real C compile probe
     (`HAS_ORT_EP_API=1` under `source env.sh`; empty with an empty `ORT_INCLUDE_DIR`;
     actionable guard error on `make -C driver ort_plugin_ep` when EP headers are missing).
  3. `adapters/onnxruntime/litenpu_ort_shared_core.h` standalone strict C99 compilation
     (`-std=c99 -Wall -Wextra -Werror -pedantic`) with zero ORT include paths and zero
     `onnxruntime` / `Ort` / `driver/include/internal` tokens.
  4. Portable CustomOp build isolation (`make -C driver LITENPU_ENABLE_MOCK_BACKEND=1 all ort_plugin`):
     `liblitenpu_ort.so` exports zero `CreateEpFactories` / `ReleaseEpFactory` /
     `litenpu_ort_core_` / `litenpu_epc_` dynamic symbols, has zero `libonnxruntime` linkage,
     and single-file strict C99 compile of `litenpu_ort_custom_op.c` succeeds.
  5. Live mock-backend C harness (`-DLITENPU_ORT_BUILD_PLUGIN_EP=1`, ZERO `-lonnxruntime`):
     - Shared `g_ort_dev_list` singleton (`open_count == 1` across CustomOp +
       `litenpu_ort_core_device_acquire` + `litenpu_ort_core_create_from_epc`, dropping to `0`
       after all releases).
     - `litenpu_ort_core_create_from_epc` builds live kernels from both `embed_mode=1` and
       `embed_mode=0` EPContext envelopes produced by `adapters/onnxruntime/ep_context.py`,
       matching `GoldenTileEmulator` at 0-ULP; rejects tampered sidecars and HW mismatches.
     - `litenpu_ort_core_compute_ext` executes with `LITENPU_BO_FLAG_DEVICE_ONLY` BO inputs
       and outputs (`data == NULL`, `layout == LITENPU_IO_LAYOUT_RAW`), matching
       `GoldenTileEmulator` at 0-ULP with zero host staging.
  6. All 8 `_SOURCE_PATTERNS` for `adapters/onnxruntime/litenpu_ort_custom_op.c` in
     `test/profiling/adapter_analysis.py` remain matched.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.adapters.onnxruntime import _ep_context_gen as epc
from litenpu.adapters.onnxruntime import ep_context
from litenpu.common import HWFeature, HardwareConfig, get_build_dir
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.tools import check_layers


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir() / "stage3b_builds" / "test_a6_0_1_sdk_and_shared_core"
_STAGE3B_VERIFY_DIR = get_build_dir() / "verify" / "stage3b"
_SDK_DECISION_PATH = _STAGE3B_VERIFY_DIR / "sdk_gate_decision.json"
_ABI_LAYOUT_PATH = _STAGE3B_VERIFY_DIR / "ort_1_32_ep_abi_layout.json"
_SHARED_CORE_HDR = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_shared_core.h"
_CUSTOM_OP_SRC = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.c"
_EPC_SRC = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_ep_context.c"


def _build_quantized_gemm_onnx(m: int = 16, k: int = 16, n: int = 16) -> onnx.ModelProto:
    """Build a small pure-HW INT8 QDQ MatMul model (M=16, K=16, N=16 -> 256B RAW IO)."""
    rng = np.random.default_rng(321)
    w_q = rng.integers(-40, 41, size=(k, n), dtype=np.int8)
    x_scale = np.array(0.0625, dtype=np.float32)
    x_zp = np.array(0, dtype=np.int8)
    w_scale = np.array(0.03125, dtype=np.float32)
    w_zp = np.array(0, dtype=np.int8)
    y_scale = np.array(0.125, dtype=np.float32)
    y_zp = np.array(0, dtype=np.int8)

    inits = [
        helper.make_tensor("x_scale", TensorProto.FLOAT, [], x_scale.tobytes(), raw=True),
        helper.make_tensor("x_zp", TensorProto.INT8, [], x_zp.tobytes(), raw=True),
        helper.make_tensor("w_q", TensorProto.INT8, [k, n], w_q.tobytes(), raw=True),
        helper.make_tensor("w_scale", TensorProto.FLOAT, [], w_scale.tobytes(), raw=True),
        helper.make_tensor("w_zp", TensorProto.INT8, [], w_zp.tobytes(), raw=True),
        helper.make_tensor("y_scale", TensorProto.FLOAT, [], y_scale.tobytes(), raw=True),
        helper.make_tensor("y_zp", TensorProto.INT8, [], y_zp.tobytes(), raw=True),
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
        "stage3b_gemm_16x16",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def _build_epc_envelope(
    pkg_bytes: bytes,
    hw_cfg: HardwareConfig,
    *,
    embed_blobs: bool,
    sidecar_relpath: str = "",
) -> bytes:
    """Serialize a canonical v1 EPContext envelope via `adapters/onnxruntime/ep_context.py`."""
    ios = ep_context.extract_io_descs_from_v6_package(pkg_bytes)
    fp = ep_context.EpHwFingerprint.from_hw_config(hw_cfg)
    crc = zlib.crc32(pkg_bytes) & 0xFFFFFFFF
    sha = hashlib.sha256(pkg_bytes).digest()

    if embed_blobs:
        variant = ep_context.EpVariantEntry(
            variant_index=0,
            role=epc.EPC_VARIANT_ROLE_DEFAULT,
            shard_index=0,
            shard_count=1,
            m_val=16,
            flags=epc.EPC_VARIANT_FLAG_EMBEDDED,
            blob_index=0,
            pkg_crc32=crc,
            pkg_byte_offset=0,
            pkg_byte_length=len(pkg_bytes),
            pkg_sha256=sha,
            required_features_lo=int(hw_cfg.feature_mask) & 0xFFFFFFFF,
            sidecar_path="",
        )
        blobs = (
            ep_context.EpV6PkgBlob(
                blob_index=0,
                pkg_crc32=crc,
                pkg_byte_length=len(pkg_bytes),
                pkg_sha256=sha,
                pkg_bytes=pkg_bytes,
            ),
        )
    else:
        variant = ep_context.EpVariantEntry(
            variant_index=0,
            role=epc.EPC_VARIANT_ROLE_DEFAULT,
            shard_index=0,
            shard_count=1,
            m_val=16,
            flags=epc.EPC_VARIANT_FLAG_EXTERNAL,
            blob_index=epc.EPC_INDEX_NONE_U16,
            pkg_crc32=crc,
            pkg_byte_offset=0,
            pkg_byte_length=len(pkg_bytes),
            pkg_sha256=sha,
            required_features_lo=int(hw_cfg.feature_mask) & 0xFFFFFFFF,
            sidecar_path=sidecar_relpath,
        )
        blobs = ()

    vt = ep_context.EpVariantTable(
        num_shards=1,
        num_m_tiers=0,
        parallel_mode=epc.EPC_PARALLEL_MODE_NONE,
        fallback_policy=epc.EPC_FALLBACK_POLICY_DISABLED,
        strip_batch_enable=0,
        batch_split_max_chunk=16,
        out_map=(),
        shard_in_offsets=(),
        shard_in_indices=(),
        shard_out_offsets=(),
        variants=(variant,),
    )
    pm = ep_context.EpPartitionMeta(
        max_size=len(pkg_bytes),
        partition_name="stage3b_shared_core_test",
        onnx_model_filename="models/stage3b_gemm.onnx",
        ep_sdk_version=epc.EPC_SDK_VERSION_DEFAULT,
        notes="stage3b-a6-1",
        flags=epc.EPC_PART_META_FLAG_MAIN_CONTEXT | epc.EPC_PART_META_FLAG_HAS_MAX_SIZE,
    )
    return ep_context.serialize_ep_context_payload(
        hw_fingerprint=fp,
        ios=ios,
        variant_table=vt,
        blobs=blobs,
        partition_meta=pm,
        embed_blobs=embed_blobs,
    )


_HARNESS_C_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"
#include "litenpu_ort_custom_op.h"
#include "litenpu_ort_shared_core.h"

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static uint8_t *read_file_exact(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    size_t len;
    uint8_t *buf;

    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz <= 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    len = (size_t)sz;
    buf = (uint8_t *)malloc(len);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1u, len, fp) != len) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = len;
    return buf;
}

static int verify_kernel_host_and_device_bo(
    litenpu_ort_custom_op_t *kernel,
    const uint8_t           *in_bytes,
    size_t                   in_len,
    const uint8_t           *golden_bytes,
    size_t                   golden_len)
{
    size_t n_in = 0u, n_out = 0u;
    litenpu_io_info_t in_info, out_info;
    litenpu_ort_core_io_view_t vin, vout;
    int64_t inferred_dims[LITENPU_TENSOR_MAX_DIMS];
    uint32_t inferred_ndim = 0u;
    uint8_t inferred_dtype = 0u;
    uint8_t *host_out = NULL;
    uint8_t *do_readback = NULL;
    uint8_t *poison = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_bo_alloc_caps_t caps;
    litenpu_bo_t *do_in = NULL;
    litenpu_bo_t *do_out = NULL;
    litenpu_ort_bo_token_t tok_in, tok_out, tok_bad;
    char err[256];
    int rc;

    CHECK(litenpu_ort_core_get_io_counts(kernel, &n_in, &n_out) == LITENPU_OK, "get_io_counts");
    CHECK(n_in == 1u && n_out == 1u, "expected 1 input and 1 output");
    CHECK(litenpu_ort_core_get_io_info(kernel, false, 0u, &in_info) == LITENPU_OK, "get in_info");
    CHECK(litenpu_ort_core_get_io_info(kernel, true, 0u, &out_info) == LITENPU_OK, "get out_info");
    CHECK(in_info.byte_size == in_len, "in_info.byte_size matches input");
    CHECK(out_info.byte_size == golden_len, "out_info.byte_size matches golden");

    /* 1. Host pointer compute_ext -> 0-ULP match with GoldenTileEmulator */
    host_out = (uint8_t *)calloc(golden_len, 1u);
    CHECK(host_out != NULL, "alloc host_out");
    memset(host_out, 0xA5, golden_len);

    litenpu_ort_core_io_view_init(&vin);
    vin.data   = (void *)(uintptr_t)in_bytes;
    vin.dtype  = in_info.dtype;
    vin.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    vin.ndim   = in_info.ndim;
    for (uint32_t d = 0u; d < in_info.ndim; ++d) {
        vin.dims[d] = (int64_t)in_info.shape[d];
    }

    CHECK(litenpu_ort_core_infer_output_shape(
              kernel, &vin, 1u, 0u, inferred_dims, &inferred_ndim, &inferred_dtype) == LITENPU_OK,
          "infer_output_shape");
    CHECK(inferred_ndim == out_info.ndim && inferred_dtype == out_info.dtype, "inferred rank/dtype");
    for (uint32_t d = 0u; d < out_info.ndim; ++d) {
        CHECK(inferred_dims[d] == (int64_t)out_info.shape[d], "inferred output dim");
    }

    litenpu_ort_core_io_view_init(&vout);
    vout.data   = host_out;
    vout.dtype  = out_info.dtype;
    vout.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    vout.ndim   = out_info.ndim;
    for (uint32_t d = 0u; d < out_info.ndim; ++d) {
        vout.dims[d] = (int64_t)out_info.shape[d];
    }

    err[0] = '\0';
    rc = litenpu_ort_core_compute_ext(kernel, &vin, 1u, &vout, 1u, err, sizeof(err));
    CHECK(rc == LITENPU_OK, err[0] != '\0' ? err : "host compute_ext failed");
    CHECK(memcmp(host_out, golden_bytes, golden_len) == 0, "host compute_ext 0-ULP mismatch");

    /* 2. DEVICE_ONLY BO direct-IO compute_ext (data=NULL, zero host staging) */
    dev = litenpu_ort_core_kernel_device(kernel);
    CHECK(dev != NULL, "kernel device non-NULL");
    CHECK(litenpu_bo_alloc_caps(dev, &caps) == LITENPU_OK, "bo_alloc_caps");
    CHECK((caps.supported_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u, "DEVICE_ONLY supported");
    CHECK((caps.caps & LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) != 0u, "DEVICE_ONLY direct IO cap");

    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, (uint64_t)in_len, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &do_in) == LITENPU_OK, "alloc do_in");
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, (uint64_t)golden_len, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &do_out) == LITENPU_OK, "alloc do_out");
    CHECK(litenpu_bo_host_ptr(do_in) == NULL, "do_in must have NULL host_ptr");
    CHECK(litenpu_bo_host_ptr(do_out) == NULL, "do_out must have NULL host_ptr");

    /* Validate BO token helper (positive + negative) */
    memset(&tok_in, 0, sizeof(tok_in));
    tok_in.magic       = LITENPU_ORT_BO_TOKEN_MAGIC;
    tok_in.version     = LITENPU_ORT_BO_TOKEN_VERSION;
    tok_in.flags       = LITENPU_ORT_BO_TOKEN_FLAG_DEVICE_ONLY;
    tok_in.device      = dev;
    tok_in.bo          = do_in;
    tok_in.size_bytes  = (uint64_t)in_len;
    tok_in.byte_offset = 0u;
    CHECK(litenpu_ort_bo_token_is_valid(&tok_in), "tok_in valid");

    tok_out = tok_in;
    tok_out.bo         = do_out;
    tok_out.size_bytes = (uint64_t)golden_len;
    CHECK(litenpu_ort_bo_token_is_valid(&tok_out), "tok_out valid");

    tok_bad = tok_in;
    tok_bad.magic ^= 1ULL;
    CHECK(!litenpu_ort_bo_token_is_valid(&tok_bad), "bad magic rejected");
    tok_bad = tok_in;
    tok_bad.version = 99u;
    CHECK(!litenpu_ort_bo_token_is_valid(&tok_bad), "bad version rejected");
    tok_bad = tok_in;
    tok_bad.bo = NULL;
    CHECK(!litenpu_ort_bo_token_is_valid(&tok_bad), "NULL bo rejected");
    CHECK(!litenpu_ort_bo_token_is_valid(NULL), "NULL token rejected");

    poison = (uint8_t *)malloc(golden_len);
    do_readback = (uint8_t *)calloc(golden_len, 1u);
    CHECK(poison != NULL && do_readback != NULL, "alloc poison/readback");
    memset(poison, 0x5A, golden_len);

    CHECK(litenpu_bo_write(dev, do_in, 0u, in_bytes, (uint64_t)in_len) == LITENPU_OK, "bo_write in");
    CHECK(litenpu_bo_write(dev, do_out, 0u, poison, (uint64_t)golden_len) == LITENPU_OK, "bo_write poison");

    litenpu_ort_core_io_view_init(&vin);
    vin.data          = NULL;
    vin.bo            = tok_in.bo;
    vin.bo_offset     = tok_in.byte_offset;
    vin.bo_size_bytes = tok_in.size_bytes;
    vin.dtype         = in_info.dtype;
    vin.layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    vin.is_device_bo  = 1u;
    vin.ndim          = in_info.ndim;
    for (uint32_t d = 0u; d < in_info.ndim; ++d) {
        vin.dims[d] = (int64_t)in_info.shape[d];
    }

    litenpu_ort_core_io_view_init(&vout);
    vout.data          = NULL;
    vout.bo            = tok_out.bo;
    vout.bo_offset     = tok_out.byte_offset;
    vout.bo_size_bytes = tok_out.size_bytes;
    vout.dtype         = out_info.dtype;
    vout.layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    vout.is_device_bo  = 1u;
    vout.ndim          = out_info.ndim;
    for (uint32_t d = 0u; d < out_info.ndim; ++d) {
        vout.dims[d] = (int64_t)out_info.shape[d];
    }

    err[0] = '\0';
    rc = litenpu_ort_core_compute_ext(kernel, &vin, 1u, &vout, 1u, err, sizeof(err));
    CHECK(rc == LITENPU_OK, err[0] != '\0' ? err : "DEVICE_ONLY compute_ext failed");
    CHECK(litenpu_bo_read(dev, do_out, 0u, do_readback, (uint64_t)golden_len) == LITENPU_OK, "bo_read out");
    CHECK(memcmp(do_readback, golden_bytes, golden_len) == 0, "DEVICE_ONLY compute_ext 0-ULP mismatch");

    /* 3. Negative checks on device-BO views */
    {
        litenpu_ort_core_io_view_t bad_in = vin;
        bad_in.bo = NULL;
        CHECK(litenpu_ort_core_compute_ext(kernel, &bad_in, 1u, &vout, 1u, err, sizeof(err))
              == LITENPU_ERR_INVALID_ARG, "device BO NULL bo rejected");

        bad_in = vin;
        bad_in.bo_offset = 16u;
        CHECK(litenpu_ort_core_compute_ext(kernel, &bad_in, 1u, &vout, 1u, err, sizeof(err))
              == LITENPU_ERR_ALIGNMENT, "unaligned bo_offset rejected");

        bad_in = vin;
        bad_in.bo_offset = (uint64_t)in_len + 64u;
        CHECK(litenpu_ort_core_compute_ext(kernel, &bad_in, 1u, &vout, 1u, err, sizeof(err))
              == LITENPU_ERR_BOUNDS, "out-of-bounds bo_offset rejected");
    }

    CHECK(litenpu_bo_free(dev, do_in) == LITENPU_OK, "free do_in");
    CHECK(litenpu_bo_free(dev, do_out) == LITENPU_OK, "free do_out");
    free(poison);
    free(do_readback);
    free(host_out);
    return 0;
}

int main(int argc, char **argv)
{
    /* argv: pkg_path emb_epc_path ext_epc_path ext_base_dir bad_hw_epc_path in_bin golden_bin tamper_base_dir */
    uint8_t *pkg_buf = NULL, *emb_buf = NULL, *ext_buf = NULL, *bad_hw_buf = NULL;
    uint8_t *in_buf = NULL, *golden_buf = NULL;
    size_t pkg_len = 0u, emb_len = 0u, ext_len = 0u, bad_hw_len = 0u;
    size_t in_len = 0u, golden_len = 0u;
    litenpu_ort_kernel_t *custom_k = NULL;
    litenpu_ort_custom_op_t *epc_emb_k = NULL;
    litenpu_ort_custom_op_t *epc_ext_k = NULL;
    litenpu_ort_custom_op_t *bad_k = NULL;
    litenpu_device_t *dev_acq = NULL;
    litenpu_device_t *dev_bad = NULL;
    litenpu_epc_parsed_t parsed_emb, parsed_ext, parsed_bad_hw;
    char err[256];
    int rc;

    CHECK(argc == 9, "expected 8 CLI arguments");

    pkg_buf    = read_file_exact(argv[1], &pkg_len);
    emb_buf    = read_file_exact(argv[2], &emb_len);
    ext_buf    = read_file_exact(argv[3], &ext_len);
    bad_hw_buf = read_file_exact(argv[5], &bad_hw_len);
    in_buf     = read_file_exact(argv[6], &in_len);
    golden_buf = read_file_exact(argv[7], &golden_len);
    CHECK(pkg_buf && emb_buf && ext_buf && bad_hw_buf && in_buf && golden_buf, "read fixture files");

    CHECK(litenpu_epc_parse_and_validate(emb_buf, emb_len, NULL, &parsed_emb) == LP_EPC_OK,
          "parse embed_mode=1 EPC");
    CHECK(litenpu_epc_parse_and_validate(ext_buf, ext_len, NULL, &parsed_ext) == LP_EPC_OK,
          "parse embed_mode=0 EPC");
    CHECK(litenpu_epc_parse_and_validate(bad_hw_buf, bad_hw_len, NULL, &parsed_bad_hw) == LP_EPC_OK,
          "parse bad-HW EPC");

    /* 1. Shared g_ort_dev_list singleton verification */
    CHECK(litenpu_ort_core_device_open_count() == 0u, "initial open_count == 0");

    rc = litenpu_ort_custom_op_create("mock://", pkg_buf, pkg_len, LITENPU_FALLBACK_DISABLED, &custom_k);
    CHECK(rc == LITENPU_OK && custom_k != NULL, "CustomOp create on mock://");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count == 1 after CustomOp create");

    /* Invalid engine_mask must fail cleanly without leaking a device ref */
    rc = litenpu_ort_core_device_acquire("mock://", (1u << 7), &dev_bad, err, sizeof(err));
    CHECK(rc == LITENPU_ERR_INVALID_ARG && dev_bad == NULL, "invalid engine_mask rejected");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 after rejected engine_mask");

    rc = litenpu_ort_core_device_acquire("mock://", 0u, &dev_acq, err, sizeof(err));
    CHECK(rc == LITENPU_OK && dev_acq != NULL, "core_device_acquire on mock://");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count remains 1 (singleton shared)");
    CHECK(dev_acq == litenpu_ort_core_kernel_device(custom_k), "exact same device handle shared");

    /* 2. Create live kernel from embed_mode=1 EPContext + share same device */
    rc = litenpu_ort_core_create_from_epc(
        &parsed_emb, NULL, "mock://", 1u, 1, -1, &epc_emb_k, err, sizeof(err));
    CHECK(rc == LITENPU_OK && epc_emb_k != NULL, err[0] != '\0' ? err : "create_from_epc embed=1");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 with EPContext kernel");
    CHECK(litenpu_ort_core_kernel_device(epc_emb_k) == dev_acq, "EPContext kernel shares device");

    /* Verify host compute + DEVICE_ONLY BO direct IO on embed_mode=1 kernel */
    CHECK(verify_kernel_host_and_device_bo(epc_emb_k, in_buf, in_len, golden_buf, golden_len) == 0,
          "embed=1 host & DEVICE_ONLY BO verification");

    /* 3. Create live kernel from embed_mode=0 EPContext (sidecar resolved under argv[4]) */
    rc = litenpu_ort_core_create_from_epc(
        &parsed_ext, argv[4], "mock://", 0u, 0, (int)LITENPU_FALLBACK_DISABLED,
        &epc_ext_k, err, sizeof(err));
    CHECK(rc == LITENPU_OK && epc_ext_k != NULL, err[0] != '\0' ? err : "create_from_epc embed=0");
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 with embed=0 kernel");

    /* Verify host compute + DEVICE_ONLY BO direct IO on embed_mode=0 kernel */
    CHECK(verify_kernel_host_and_device_bo(epc_ext_k, in_buf, in_len, golden_buf, golden_len) == 0,
          "embed=0 host & DEVICE_ONLY BO verification");

    /* 4. Negative: tampered external sidecar CRC rejected */
    rc = litenpu_ort_core_create_from_epc(
        &parsed_ext, argv[8], "mock://", 0u, 0, -1, &bad_k, err, sizeof(err));
    CHECK(rc == LITENPU_ERR_CRC_MISMATCH && bad_k == NULL, "tampered sidecar CRC rejected");

    /* 5. Negative: mismatched hardware fingerprint rejected */
    rc = litenpu_ort_core_create_from_epc(
        &parsed_bad_hw, NULL, "mock://", 0u, 0, -1, &bad_k, err, sizeof(err));
    CHECK(rc == LITENPU_ERR_HW_CAPS_MISMATCH && bad_k == NULL, "HW fingerprint mismatch rejected");

    /* 6. Release all handles and confirm open_count drops back to 0 */
    litenpu_ort_core_destroy(epc_ext_k);
    litenpu_ort_core_destroy(epc_emb_k);
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 while CustomOp + acquire live");

    litenpu_ort_core_device_release(dev_acq);
    CHECK(litenpu_ort_core_device_open_count() == 1u, "open_count still 1 while CustomOp lives");

    litenpu_ort_custom_op_destroy(custom_k);
    CHECK(litenpu_ort_core_device_open_count() == 0u, "open_count == 0 after all releases");

    free(pkg_buf);
    free(emb_buf);
    free(ext_buf);
    free(bad_hw_buf);
    free(in_buf);
    free(golden_buf);
    printf("SHARED_CORE_HARNESS_PASS\n");
    return 0;
}
'''


class TestStage3BWave1SdkAndSharedCore(unittest.TestCase):
    """Wave 3B-1 (A6.0 + L4.3a + A6.1 + L4.3b) verification tests."""

    cc: str | None = None
    drv_out: Path = _WORK_DIR / "drv_mock"
    ort_include_dir: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = shutil.which("gcc") or shutil.which("cc")
        if cls.cc is None:
            raise RuntimeError("Host C compiler (gcc/cc) is required")

        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.drv_out.mkdir(parents=True, exist_ok=True)

        # Discover provisioned ORT 1.32.0 include dir via env.sh.
        probe = subprocess.run(
            ["bash", "-c", 'set -euo pipefail; source env.sh; printf "%s" "${ORT_INCLUDE_DIR:-}"'],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        inc = probe.stdout.strip()
        cls.ort_include_dir = Path(inc) if inc else None

        # Build mock liblitenpu.so + portable liblitenpu_ort.so once into _WORK_DIR/drv_mock.
        env = os.environ.copy()
        if cls.ort_include_dir is not None:
            env["ORT_INCLUDE_DIR"] = str(cls.ort_include_dir)
        build_proc = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"OUT_DIR={cls.drv_out}",
                "all",
                "ort_plugin",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if build_proc.returncode != 0:
            raise RuntimeError(
                f"make driver all ort_plugin failed (rc={build_proc.returncode}):\n"
                f"STDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
            )

    def test_01_sdk_gate_and_abi_layout_json(self) -> None:
        self.assertTrue(_SDK_DECISION_PATH.is_file(), f"Missing {_SDK_DECISION_PATH}")
        self.assertTrue(_ABI_LAYOUT_PATH.is_file(), f"Missing {_ABI_LAYOUT_PATH}")

        dec_raw = _SDK_DECISION_PATH.read_text(encoding="utf-8")
        abi_raw = _ABI_LAYOUT_PATH.read_text(encoding="utf-8")
        dec = json.loads(dec_raw)
        abi = json.loads(abi_raw)

        # Zero hardcoded absolute paths in both JSON artifacts.
        self.assertEqual(
            check_layers.find_absolute_paths_in_text(dec_raw, "sdk_gate_decision.json"),
            [],
        )
        self.assertEqual(
            check_layers.find_absolute_paths_in_text(abi_raw, "ort_1_32_ep_abi_layout.json"),
            [],
        )

        # SDK gate decision schema & state checks.
        self.assertEqual(dec["stage"], "stage3b")
        self.assertEqual(dec["status"], "UNBLOCKED")
        self.assertIs(dec["sdk_gate_satisfied"], True)
        self.assertEqual(dec["detected_version"], "1.32.0")
        self.assertEqual(dec["ort_api_version"], 32)
        self.assertEqual(dec["compile_probe_rc"], 0)
        self.assertIsInstance(dec["claims_3b_verified"], bool)
        for sym in (
            "OrtEpFactory",
            "CreateEpFactories",
            "ReleaseEpFactory",
            "OrtEp",
            "GetCapability",
            "Compile",
            "OrtEp_CreateAllocator",
            "OrtEpFactory_CreateAllocator",
            "OrtEpFactory_ReleaseAllocator",
            "CreateDataTransfer",
            "OrtDataTransferImpl",
        ):
            self.assertEqual(dec["provisioned_c_sdk_probe"]["symbol_probe_results"][sym], "VERIFIED")

        # ABI layout completeness checks.
        self.assertEqual(abi["sdk_version"], "1.32.0")
        self.assertEqual(abi["ort_api_version"], 32)
        self.assertIn("onnxruntime_ep_c_api.h", abi["headers"])
        self.assertIn("onnxruntime_c_api.h", abi["headers"])
        self.assertEqual(abi["structs"]["OrtEpFactory"]["field_count"], 22)
        self.assertEqual(len(abi["structs"]["OrtEpFactory"]["fields_in_order"]), 22)
        self.assertEqual(abi["structs"]["OrtEp"]["field_count"], 27)
        self.assertEqual(len(abi["structs"]["OrtEp"]["fields_in_order"]), 27)
        self.assertEqual(abi["structs"]["OrtAllocator"]["field_count"], 8)
        self.assertEqual(abi["structs"]["OrtDataTransferImpl"]["field_count"], 4)
        self.assertEqual(abi["structs"]["OrtNodeComputeInfo"]["field_count"], 4)
        self.assertEqual(abi["compile_probe"]["rc"], 0)

    def test_02_env_sh_and_ort_mk_ep_api_detection(self) -> None:
        self.assertIsNotNone(self.ort_include_dir, "env.sh did not resolve ORT_INCLUDE_DIR")
        assert self.ort_include_dir is not None
        self.assertTrue((self.ort_include_dir / "onnxruntime_ep_c_api.h").is_file())

        # Verify env.sh leaves ORT_INCLUDE_DIR unset when LITENPU_BUILD_DIR is empty.
        with tempfile.TemporaryDirectory(dir=str(_WORK_DIR)) as empty_build:
            empty_env_proc = subprocess.run(
                [
                    "bash",
                    "-c",
                    'set -euo pipefail; unset ORT_INCLUDE_DIR ORT_LIB_DIR; '
                    'export LITENPU_BUILD_DIR="$1"; source env.sh; '
                    'printf "INC=%s;LIB=%s" "${ORT_INCLUDE_DIR:-}" "${ORT_LIB_DIR:-}"',
                    "--",
                    empty_build,
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(empty_env_proc.stdout, "INC=;LIB=")

            # driver/ort.mk detects HAS_ORT_EP_API=1 under source env.sh.
            mk_snippet = "include driver/ort.mk\nall:\n\t@echo $(HAS_ORT_EP_API)\n"
            has_ep = subprocess.run(
                ["bash", "-c", "set -euo pipefail; source env.sh; make -s -f -"],
                input=mk_snippet,
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(has_ep.stdout.strip(), "1")

            # driver/ort.mk detects empty HAS_ORT_EP_API with empty ORT_INCLUDE_DIR.
            env_empty_inc = os.environ.copy()
            env_empty_inc["ORT_INCLUDE_DIR"] = empty_build
            no_ep = subprocess.run(
                ["make", "-s", "-f", "-"],
                input=mk_snippet,
                cwd=str(_REPO_ROOT),
                env=env_empty_inc,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(no_ep.stdout.strip(), "")

            # make -C driver ort_plugin_ep fails cleanly with actionable message when headers missing.
            guard_proc = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    f"ORT_INCLUDE_DIR={empty_build}",
                    "ort_plugin_ep",
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(guard_proc.returncode, 0)
            combined = guard_proc.stdout + "\n" + guard_proc.stderr
            self.assertIn("ORT_INCLUDE_DIR", combined)
            self.assertIn("1.23.0", combined)

    def test_03_shared_core_header_strict_c99_and_zero_ort(self) -> None:
        self.assertTrue(_SHARED_CORE_HDR.is_file())
        hdr_text = _SHARED_CORE_HDR.read_text(encoding="utf-8")
        for forbidden in ("onnxruntime", "Ort", "driver/include/internal"):
            self.assertNotIn(
                forbidden,
                hdr_text,
                f"Forbidden token {forbidden!r} found in litenpu_ort_shared_core.h",
            )

        assert self.cc is not None
        probe_c = (
            '#include "litenpu_ort_shared_core.h"\n'
            "int main(void) {\n"
            "    litenpu_ort_bo_token_t tok;\n"
            "    litenpu_ort_core_io_view_t v;\n"
            "    tok.magic = LITENPU_ORT_BO_TOKEN_MAGIC;\n"
            "    tok.version = LITENPU_ORT_BO_TOKEN_VERSION;\n"
            "    tok.flags = LITENPU_ORT_BO_TOKEN_FLAG_DEVICE_ONLY;\n"
            "    tok.device = NULL;\n"
            "    tok.bo = NULL;\n"
            "    tok.size_bytes = 64u;\n"
            "    tok.byte_offset = 0u;\n"
            "    tok.owns_device_ref = 0u;\n"
            "    tok.reserved = 0u;\n"
            "    litenpu_ort_core_io_view_init(&v);\n"
            "    return litenpu_ort_bo_token_is_valid(&tok) ? 1 : 0;\n"
            "}\n"
        )
        for extra_flags in ([], ["-DLITENPU_ORT_BUILD_PLUGIN_EP=1"]):
            proc = subprocess.run(
                [
                    self.cc,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    f"-I{_REPO_ROOT / 'driver' / 'include'}",
                    f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                    *extra_flags,
                    "-fsyntax-only",
                    "-x",
                    "c",
                    "-",
                ],
                input=probe_c,
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Standalone C99 compile failed ({extra_flags}):\n{proc.stderr}",
            )

    def test_04_portable_custom_op_isolation_and_single_file_compile(self) -> None:
        so_path = self.drv_out / "liblitenpu_ort.so"
        self.assertTrue(so_path.is_file(), f"Missing portable plugin: {so_path}")

        nm_proc = subprocess.run(
            ["nm", "-D", str(so_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        for forbidden_sym in (
            "CreateEpFactories",
            "ReleaseEpFactory",
            "litenpu_ort_core_",
            "litenpu_epc_",
        ):
            self.assertNotIn(
                forbidden_sym,
                nm_proc.stdout,
                f"Portable liblitenpu_ort.so must not export/reference {forbidden_sym!r}",
            )
        self.assertIn("RegisterCustomOps", nm_proc.stdout)

        ldd_proc = subprocess.run(
            ["ldd", str(so_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotIn("onnxruntime", ldd_proc.stdout.lower())

        # Single-file strict C99 compile with fallback ABI and -Idriver/include ONLY.
        assert self.cc is not None
        single_obj = _WORK_DIR / "single_file_custom_op.o"
        c99_proc = subprocess.run(
            [
                self.cc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                "-DLITENPU_ORT_FORCE_FALLBACK_ABI",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                "-c",
                str(_CUSTOM_OP_SRC),
                "-o",
                str(single_obj),
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(c99_proc.returncode, 0, f"Single-file compile failed:\n{c99_proc.stderr}")
        nm_obj = subprocess.run(["nm", "-u", str(single_obj)], capture_output=True, text=True, check=True)
        self.assertNotIn("litenpu_epc_", nm_obj.stdout)

    def test_05_shared_device_pool_epc_and_device_only_bo(self) -> None:
        assert self.cc is not None
        assert self.ort_include_dir is not None

        # Compile a real pure-HW 16x16 INT8 GEMM model matching mock:// default HardwareConfig.
        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            num_engines=1,
            onchip_arena_bytes=64 * 1024,
            features=HWFeature.CNN,
        )
        model = _build_quantized_gemm_onnx(16, 16, 16)
        pkg = compile_onnx_to_package(model, hw_config=hw_cfg)
        pkg_bytes = bytes(pkg.pkg_bytes)

        rng = np.random.default_rng(2026)
        q_in = rng.integers(-64, 64, size=(16, 16), dtype=np.int8)
        emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
        golden_out = np.asarray(emu.run(q_in), dtype=np.int8)
        self.assertEqual(golden_out.size, 16 * 16)

        # Build embed_mode=1, embed_mode=0, and mismatched-HW EPContext payloads via ep_context.py.
        emb_epc_bytes = _build_epc_envelope(pkg_bytes, hw_cfg, embed_blobs=True)
        sidecar_rel = "sub/gemm_16x16.v6.pkg.bin"
        ext_epc_bytes = _build_epc_envelope(
            pkg_bytes, hw_cfg, embed_blobs=False, sidecar_relpath=sidecar_rel
        )
        bad_hw_cfg = HardwareConfig(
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
        bad_hw_epc_bytes = _build_epc_envelope(pkg_bytes, bad_hw_cfg, embed_blobs=True)

        with tempfile.TemporaryDirectory(dir=str(_WORK_DIR)) as tmp_str:
            tmp = Path(tmp_str)
            pkg_path = tmp / "gemm_16x16.v6.pkg.bin"
            emb_path = tmp / "embed.epc"
            ext_path = tmp / "external.epc"
            bad_hw_path = tmp / "bad_hw.epc"
            in_path = tmp / "in.bin"
            golden_path = tmp / "golden.bin"

            ext_base = tmp / "ext_dir"
            (ext_base / "sub").mkdir(parents=True, exist_ok=True)
            (ext_base / sidecar_rel).write_bytes(pkg_bytes)

            tamper_base = tmp / "tamper_dir"
            (tamper_base / "sub").mkdir(parents=True, exist_ok=True)
            tampered = bytearray(pkg_bytes)
            tampered[-1] ^= 0xFF
            (tamper_base / sidecar_rel).write_bytes(bytes(tampered))

            pkg_path.write_bytes(pkg_bytes)
            emb_path.write_bytes(emb_epc_bytes)
            ext_path.write_bytes(ext_epc_bytes)
            bad_hw_path.write_bytes(bad_hw_epc_bytes)
            in_path.write_bytes(q_in.tobytes())
            golden_path.write_bytes(golden_out.tobytes())

            harness_c = tmp / "shared_core_harness.c"
            harness_bin = tmp / "shared_core_harness"
            harness_c.write_text(_HARNESS_C_SOURCE, encoding="utf-8")

            compile_cmd = [
                self.cc,
                "-std=gnu99",
                "-D_DEFAULT_SOURCE",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                "-DLITENPU_ORT_BUILD_PLUGIN_EP=1",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                f"-I{self.ort_include_dir}",
                str(harness_c),
                str(_CUSTOM_OP_SRC),
                str(_EPC_SRC),
                f"-L{self.drv_out}",
                f"-Wl,-rpath,{self.drv_out}",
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
                check=False,
            )
            self.assertEqual(
                c_proc.returncode,
                0,
                f"Shared core C harness compile failed:\nSTDOUT:\n{c_proc.stdout}\nSTDERR:\n{c_proc.stderr}",
            )

            # Confirm ZERO libonnxruntime linkage on harness binary.
            ldd_proc = subprocess.run(["ldd", str(harness_bin)], capture_output=True, text=True, check=True)
            self.assertNotIn("onnxruntime", ldd_proc.stdout.lower())

            run_proc = subprocess.run(
                [
                    str(harness_bin),
                    str(pkg_path),
                    str(emb_path),
                    str(ext_path),
                    str(ext_base),
                    str(bad_hw_path),
                    str(in_path),
                    str(golden_path),
                    str(tamper_base),
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"Shared core C harness failed (rc={run_proc.returncode}):\n"
                f"STDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn("SHARED_CORE_HARNESS_PASS", run_proc.stdout)

    def test_06_adapter_analysis_source_patterns_preserved(self) -> None:
        from test.profiling import adapter_analysis

        audit = adapter_analysis.source_pattern_audit(force=True)
        ort_patterns = [
            p for p in audit["patterns"]
            if p["file"] == "adapters/onnxruntime/litenpu_ort_custom_op.c"
        ]
        self.assertEqual(len(ort_patterns), 8, f"Expected 8 ORT source patterns, got {len(ort_patterns)}")
        for rec in ort_patterns:
            self.assertGreaterEqual(
                rec["hit_count"],
                1,
                f"adapter_analysis pattern {rec['name']!r} ({rec['pattern']!r}) lost match!",
            )


if __name__ == "__main__":
    unittest.main()
