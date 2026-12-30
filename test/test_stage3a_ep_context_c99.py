#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3A (L4.2 + A5.3) standalone C99 EPContext validator & Stage 3B SDK gate tests.

Verifies:
  1. Strict C99 (`-std=c99 -Wall -Wextra -Werror -pedantic`) + `-H` transitive header
     trace proving ZERO ONNX Runtime headers and ZERO `driver/include/internal/`
     headers, C++17 header compilation, and standalone `adapters/onnxruntime/Makefile`
     `ep_context_validator` target (zero ORT SDK required).
  2. Freestanding pure-C99 IEEE 802.3 CRC32 and FIPS 180-4 SHA-256 bit-exactness vs
     Python `zlib.crc32` and `hashlib.sha256`, plus full `LP_EPC_*` status-name parity.
  3. Positive cross-language equivalence under ASAN + UBSAN + LSAN:
     - Embedded (`embed_mode=1`) envelope built from `_ep_context_gen.py` carrying a
       real compiled v6 `.pkg.bin` (with `0x00` & `0x80..0xFF` bytes), `PARTITION_META`,
       and unknown optional TLV skip; extracted v6 blob executes in `GoldenTileEmulator`
       with **0-ULP** exact equality against the original compiled package.
     - External sidecar (`embed_mode=0`) envelope with relative POSIX sidecar paths.
     - Complex multi-feature envelope: multi-M tiers (`M=1, 8, 32`), 2-shard TP2
       (`out_map` + shard IO offset/index tables), paired `STATE_INOUT` (`direction=2`),
       and frozen G-04 `TLV_WRAPPER_FUSION` (norm/denorm, casts, scales, FP32/FP16 biases).
     - Live cross-check against `adapters/onnxruntime/ep_context.py` serializer output.
  4. Full negative & security matrix under ASAN + UBSAN + LSAN (exact-size `malloc`
     buffers to catch any 1-byte over-read): NULL checks, truncation at every boundary,
     trailing bytes, integer overflows, bad magic/version/header/CRC/SHA256/flags/
     reserved/alignment/padding, unknown required TLV, duplicates, missing required TLVs,
     IO/variant/blob/wrapper-fusion violations, HW fingerprint & `litenpu_hw_info_t`
     mismatches, and unsafe sidecar path attacks.
  5. Deterministic mutation fuzzing (>= 256 mutated inputs) under ASAN + UBSAN + LSAN:
     zero crashes, zero sanitizer findings, 100% clean rejection.
  6. Formal Stage 3B `BLOCKED/DEFERRED` SDK gate decision record verification.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import unittest
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.adapters.onnxruntime import _ep_context_gen as epc
from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler import compile_onnx_to_package


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir() / "stage3a_builds" / "test_ep_context_c99"
_PROBE_BIN = _WORK_DIR / "epc_c99_probe"
_PROBE_SRC = _WORK_DIR / "epc_c99_probe.c"
_EPC_SRC = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_ep_context.c"
_EPC_HDR = _REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_ep_context.h"
_STAGE3B_DECISION_PATH = _REPO_ROOT / "build" / "verify" / "stage3b" / "sdk_gate_decision.json"


_PROBE_C_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_ep_context.h"

static uint8_t *read_exact_file(const char *path, size_t *out_len)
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
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    len = (size_t)sz;
    buf = (uint8_t *)malloc(len > 0u ? len : 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (len > 0u && fread(buf, 1u, len, fp) != len) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = len;
    return buf;
}

static void print_hex(const uint8_t *p, size_t len)
{
    size_t i;
    for (i = 0u; i < len; ++i) {
        printf("%02x", (unsigned int)p[i]);
    }
}

static void print_slice(const char *p, size_t len)
{
    size_t i;
    for (i = 0u; i < len; ++i) {
        putchar((int)(unsigned char)p[i]);
    }
}

static uint32_t rd_u32_le(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t rd_u64_le(const uint8_t *p)
{
    return ((uint64_t)rd_u32_le(p)) |
           ((uint64_t)rd_u32_le(p + 4u) << 32);
}

static int cmd_crc32(const char *path)
{
    size_t len = 0u;
    uint8_t *buf = read_exact_file(path, &len);
    uint32_t crc;
    if (buf == NULL) {
        return 2;
    }
    crc = litenpu_epc_crc32(len > 0u ? (const void *)buf : NULL, len);
    printf("0x%08x\n", (unsigned int)crc);
    free(buf);
    return 0;
}

static int cmd_sha256(const char *path)
{
    size_t len = 0u;
    uint8_t *buf = read_exact_file(path, &len);
    uint8_t digest[LP_EPC_SHA256_BYTES];
    if (buf == NULL) {
        return 2;
    }
    litenpu_epc_sha256(len > 0u ? (const void *)buf : NULL, len, digest);
    print_hex(digest, LP_EPC_SHA256_BYTES);
    putchar('\n');
    free(buf);
    return 0;
}

static int cmd_status(const char *code_str)
{
    int code = atoi(code_str);
    printf("%s\n", litenpu_epc_status_str(code));
    return 0;
}

static int cmd_relpath(const char *path)
{
    size_t len = 0u;
    uint8_t *buf = read_exact_file(path, &len);
    int rc;
    if (buf == NULL) {
        return 2;
    }
    rc = litenpu_epc_validate_sidecar_relpath((const char *)buf, len);
    printf("rc=%d str=%s\n", rc, litenpu_epc_status_str(rc));
    free(buf);
    return 0;
}

static int cmd_null_checks(void)
{
    litenpu_epc_parsed_t parsed;
    litenpu_epc_hw_fingerprint_t fp;
    litenpu_hw_info_t hw_info;
    litenpu_epc_out_map_entry_t om;
    litenpu_epc_wrapper_out_bias_t ob;
    const uint8_t *blob_ptr = NULL;
    size_t blob_len = 0u;
    uint32_t u32v = 0u;
    int16_t i16v = 0;
    uint8_t u8v = 0u;
    uint8_t sha[LP_EPC_SHA256_BYTES];

    memset(&parsed, 0, sizeof(parsed));
    memset(&fp, 0, sizeof(fp));
    memset(&hw_info, 0, sizeof(hw_info));

    if (litenpu_epc_parse_and_validate(NULL, 0u, NULL, &parsed) != LP_EPC_ERR_NULL_PTR) return 10;
    if (litenpu_epc_parse_and_validate(&fp, 16u, NULL, NULL) != LP_EPC_ERR_NULL_PTR) return 11;
    if (litenpu_epc_validate_sidecar_relpath(NULL, 0u) != LP_EPC_ERR_NULL_PTR) return 12;
    if (litenpu_epc_verify_hw_fingerprint(NULL, &fp) != LP_EPC_ERR_NULL_PTR) return 13;
    if (litenpu_epc_verify_hw_fingerprint(&parsed, NULL) != LP_EPC_ERR_NULL_PTR) return 14;
    if (litenpu_epc_verify_hw_fingerprint(&parsed, &fp) != LP_EPC_ERR_BAD_HW_FINGERPRINT) return 15;
    if (litenpu_epc_verify_hw_info(NULL, &hw_info) != LP_EPC_ERR_NULL_PTR) return 16;
    if (litenpu_epc_verify_hw_info(&parsed, NULL) != LP_EPC_ERR_NULL_PTR) return 17;
    if (litenpu_epc_get_variant_blob(NULL, 0u, &blob_ptr, &blob_len) != LP_EPC_ERR_NULL_PTR) return 18;
    if (litenpu_epc_get_variant_blob(&parsed, 0u, NULL, &blob_len) != LP_EPC_ERR_NULL_PTR) return 19;
    if (litenpu_epc_get_variant_blob(&parsed, 0u, &blob_ptr, NULL) != LP_EPC_ERR_NULL_PTR) return 20;
    if (litenpu_epc_get_out_map_entry(NULL, 0u, &om) != LP_EPC_ERR_NULL_PTR) return 21;
    if (litenpu_epc_get_shard_in_offset(NULL, 0u, &u32v) != LP_EPC_ERR_NULL_PTR) return 22;
    if (litenpu_epc_get_shard_in_index(NULL, 0u, &u32v) != LP_EPC_ERR_NULL_PTR) return 23;
    if (litenpu_epc_get_shard_out_offset(NULL, 0u, &u32v) != LP_EPC_ERR_NULL_PTR) return 24;
    if (litenpu_epc_get_wrapper_out_scale_bits(NULL, 0u, &u32v) != LP_EPC_ERR_NULL_PTR) return 25;
    if (litenpu_epc_get_wrapper_out_cast(NULL, 0u, &i16v) != LP_EPC_ERR_NULL_PTR) return 26;
    if (litenpu_epc_get_wrapper_out_bias_order(NULL, 0u, &u8v) != LP_EPC_ERR_NULL_PTR) return 27;
    if (litenpu_epc_get_wrapper_out_bias(NULL, 0u, &ob) != LP_EPC_ERR_NULL_PTR) return 28;
    if (litenpu_epc_crc32(NULL, 0u) != 0u) return 29;
    litenpu_epc_sha256(NULL, 0u, sha);
    if (sha[0] != 0xE3u || sha[31] != 0x55u) return 30;
    printf("NULL_CHECKS_OK\n");
    return 0;
}

static int cmd_parse(int argc, char **argv)
{
    const char *env_path = argv[2];
    const char *exp_hw_path = (argc >= 4 && strcmp(argv[3], "-") != 0) ? argv[3] : NULL;
    int dump_var_idx = (argc >= 5) ? atoi(argv[4]) : -1;
    const char *dump_out_path = (argc >= 6) ? argv[5] : NULL;
    size_t env_len = 0u;
    uint8_t *env_buf = read_exact_file(env_path, &env_len);
    litenpu_epc_hw_fingerprint_t exp_hw;
    const litenpu_epc_hw_fingerprint_t *exp_hw_ptr = NULL;
    litenpu_epc_parsed_t *parsed;
    int rc;
    uint16_t i;

    if (env_buf == NULL) {
        return 2;
    }

    if (exp_hw_path != NULL) {
        size_t hw_len = 0u;
        uint8_t *hw_buf = read_exact_file(exp_hw_path, &hw_len);
        if (hw_buf == NULL || hw_len < LP_EPC_HW_FINGERPRINT_HEADER_BYTES) {
            free(hw_buf);
            free(env_buf);
            return 3;
        }
        memset(&exp_hw, 0, sizeof(exp_hw));
        exp_hw.hw_config_id         = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_HW_CONFIG_ID);
        exp_hw.hw_abi_version       = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_HW_ABI_VERSION);
        exp_hw.pkg_abi_version      = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_PKG_ABI_VERSION);
        exp_hw.tile_m               = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_TILE_M);
        exp_hw.tile_n               = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_TILE_N);
        exp_hw.tile_k               = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_TILE_K);
        exp_hw.simd_k               = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_SIMD_K);
        exp_hw.lanes_n              = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_LANES_N);
        exp_hw.dma_bus_width        = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_DMA_BUS_WIDTH);
        exp_hw.num_engines          = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_NUM_ENGINES);
        exp_hw.onchip_arena_bytes   = rd_u64_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_ONCHIP_ARENA_BYTES);
        exp_hw.required_features_lo = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_REQUIRED_FEATURES_LO);
        exp_hw.required_features_hi = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_REQUIRED_FEATURES_HI);
        exp_hw.dtype_mask           = rd_u32_le(hw_buf + LP_EPC_HW_FINGERPRINT_HEADER_OFF_DTYPE_MASK);
        exp_hw_ptr = &exp_hw;
        free(hw_buf);
    }

    parsed = (litenpu_epc_parsed_t *)malloc(sizeof(*parsed));
    if (parsed == NULL) {
        free(env_buf);
        return 4;
    }

    rc = litenpu_epc_parse_and_validate(env_buf, env_len, exp_hw_ptr, parsed);
    printf("rc=%d status=%s valid=%d\n", rc, litenpu_epc_status_str(rc), parsed->valid ? 1 : 0);

    if (rc == LP_EPC_OK) {
        printf("hdr flags=0x%x total=%llu body=%llu tlvs=%u vars=%u ios=%u blobs=%u cid=0x%x req_lo=0x%x req_hi=0x%x opt_skip=%u\n",
               (unsigned int)parsed->header.flags,
               (unsigned long long)parsed->header.total_bytes,
               (unsigned long long)parsed->header.body_bytes,
               (unsigned int)parsed->header.tlv_count,
               (unsigned int)parsed->header.variant_count,
               (unsigned int)parsed->header.io_count,
               (unsigned int)parsed->header.blob_count,
               (unsigned int)parsed->header.hw_config_id,
               (unsigned int)parsed->header.required_features_lo,
               (unsigned int)parsed->header.required_features_hi,
               (unsigned int)parsed->unknown_optional_tlv_count);
        printf("hw abi=%u pkg_abi=%u tile=%u,%u,%u simd=%u lanes=%u dma=%u eng=%u oc=%llu dtype=0x%x arch=",
               (unsigned int)parsed->hw_fp.hw_abi_version,
               (unsigned int)parsed->hw_fp.pkg_abi_version,
               (unsigned int)parsed->hw_fp.tile_m,
               (unsigned int)parsed->hw_fp.tile_n,
               (unsigned int)parsed->hw_fp.tile_k,
               (unsigned int)parsed->hw_fp.simd_k,
               (unsigned int)parsed->hw_fp.lanes_n,
               (unsigned int)parsed->hw_fp.dma_bus_width,
               (unsigned int)parsed->hw_fp.num_engines,
               (unsigned long long)parsed->hw_fp.onchip_arena_bytes,
               (unsigned int)parsed->hw_fp.dtype_mask);
        if (parsed->hw_fp.hw_arch_str != NULL) {
            print_slice(parsed->hw_fp.hw_arch_str, parsed->hw_fp.hw_arch_str_bytes);
        }
        putchar('\n');

        for (i = 0u; i < parsed->io_count; ++i) {
            const litenpu_epc_io_desc_t *io = &parsed->ios[i];
            printf("io[%u] pair=%u dir=%u dt=%u onnx=%u rank=%u lay=%u flg=%u dims=%lld,%lld,%lld,%lld,%lld,%lld name=",
                   (unsigned int)io->io_index,
                   (unsigned int)io->paired_io_index,
                   (unsigned int)io->direction,
                   (unsigned int)io->litenpu_dtype,
                   (unsigned int)io->onnx_elem_type,
                   (unsigned int)io->rank,
                   (unsigned int)io->layout,
                   (unsigned int)io->flags,
                   (long long)io->dims[0], (long long)io->dims[1], (long long)io->dims[2],
                   (long long)io->dims[3], (long long)io->dims[4], (long long)io->dims[5]);
            if (io->name != NULL) {
                print_slice(io->name, io->name_bytes);
            }
            putchar('\n');
        }

        printf("vt shards=%u tiers=%u out_map=%u pmode=%u fb=%u strip=%u chunk=%u in_off=%u in_idx=%u out_off=%u\n",
               (unsigned int)parsed->variant_table.num_shards,
               (unsigned int)parsed->variant_table.num_m_tiers,
               (unsigned int)parsed->variant_table.out_map_count,
               (unsigned int)parsed->variant_table.parallel_mode,
               (unsigned int)parsed->variant_table.fallback_policy,
               (unsigned int)parsed->variant_table.strip_batch_enable,
               (unsigned int)parsed->variant_table.batch_split_max_chunk,
               (unsigned int)parsed->variant_table.shard_in_offset_count,
               (unsigned int)parsed->variant_table.shard_in_index_count,
               (unsigned int)parsed->variant_table.shard_out_offset_count);

        for (i = 0u; i < parsed->variant_table.out_map_count; ++i) {
            litenpu_epc_out_map_entry_t om;
            if (litenpu_epc_get_out_map_entry(parsed, i, &om) == LP_EPC_OK) {
                printf("om[%u] out=%u mode=%u axis=%u off=%u len=%u\n",
                       (unsigned int)i, (unsigned int)om.out_idx, (unsigned int)om.mode,
                       (unsigned int)om.axis, (unsigned int)om.slice_offset, (unsigned int)om.slice_length);
            }
        }
        for (i = 0u; i < parsed->variant_table.shard_in_offset_count; ++i) {
            uint32_t v = 0u;
            if (litenpu_epc_get_shard_in_offset(parsed, i, &v) == LP_EPC_OK) {
                printf("sin_off[%u]=%u\n", (unsigned int)i, (unsigned int)v);
            }
        }
        for (i = 0u; i < parsed->variant_table.shard_in_index_count; ++i) {
            uint32_t v = 0u;
            if (litenpu_epc_get_shard_in_index(parsed, i, &v) == LP_EPC_OK) {
                printf("sin_idx[%u]=%u\n", (unsigned int)i, (unsigned int)v);
            }
        }
        for (i = 0u; i < parsed->variant_table.shard_out_offset_count; ++i) {
            uint32_t v = 0u;
            if (litenpu_epc_get_shard_out_offset(parsed, i, &v) == LP_EPC_OK) {
                printf("sout_off[%u]=%u\n", (unsigned int)i, (unsigned int)v);
            }
        }

        for (i = 0u; i < parsed->variant_table.variant_count; ++i) {
            const litenpu_epc_variant_t *v = &parsed->variants[i];
            printf("var[%u] role=%u shard=%u/%u m=%u flg=0x%x blob=%u crc=0x%08x len=%llu sha=",
                   (unsigned int)v->variant_index, (unsigned int)v->role,
                   (unsigned int)v->shard_index, (unsigned int)v->shard_count,
                   (unsigned int)v->m_val, (unsigned int)v->flags,
                   (unsigned int)v->blob_index, (unsigned int)v->pkg_crc32,
                   (unsigned long long)v->pkg_byte_length);
            print_hex(v->pkg_sha256, LP_EPC_SHA256_BYTES);
            printf(" sidecar=");
            if (v->sidecar_path != NULL) {
                print_slice(v->sidecar_path, v->sidecar_path_bytes);
            }
            putchar('\n');
        }

        if (parsed->has_wrapper_fusion) {
            const litenpu_epc_wrapper_fusion_t *wf = &parsed->wrapper_fusion;
            printf("wf ver=%u nout=%u ic=%d oc=%d inorm=%u odenorm=%u flg=0x%x eps=0x%08x isc=0x%08x osc=0x%08x ib_cnt=%u ob_cnt=%u ib_name=",
                   (unsigned int)wf->fusion_version, (unsigned int)wf->num_outputs,
                   (int)wf->in_cast, (int)wf->out_cast,
                   (unsigned int)wf->in_norm_mode, (unsigned int)wf->out_denorm_mode,
                   (unsigned int)wf->flags, (unsigned int)wf->in_norm_eps_bits,
                   (unsigned int)wf->in_scale_bits, (unsigned int)wf->out_scale_bits,
                   (unsigned int)wf->in_bias_elem_count, (unsigned int)wf->out_bias_count);
            if (wf->in_bias_name != NULL) {
                print_slice(wf->in_bias_name, wf->in_bias_name_bytes);
            }
            putchar('\n');
            for (i = 0u; i < wf->num_outputs; ++i) {
                uint32_t sc = 0u;
                int16_t oc = 0;
                uint8_t bo = 0u;
                if (wf->out_scales_raw != NULL &&
                    litenpu_epc_get_wrapper_out_scale_bits(parsed, i, &sc) == LP_EPC_OK) {
                    printf("wf_osc[%u]=0x%08x\n", (unsigned int)i, (unsigned int)sc);
                }
                if (litenpu_epc_get_wrapper_out_cast(parsed, i, &oc) == LP_EPC_OK) {
                    printf("wf_ocast[%u]=%d\n", (unsigned int)i, (int)oc);
                }
                if (litenpu_epc_get_wrapper_out_bias_order(parsed, i, &bo) == LP_EPC_OK) {
                    printf("wf_obo[%u]=%u\n", (unsigned int)i, (unsigned int)bo);
                }
            }
            for (i = 0u; i < wf->out_bias_count; ++i) {
                litenpu_epc_wrapper_out_bias_t ob;
                if (litenpu_epc_get_wrapper_out_bias(parsed, i, &ob) == LP_EPC_OK) {
                    printf("wf_ob[%u] out=%u ord=%u dt=%u cnt=%u bytes=%u name=",
                           (unsigned int)i, (unsigned int)ob.output_index,
                           (unsigned int)ob.bias_order, (unsigned int)ob.elem_dtype,
                           (unsigned int)ob.elem_count, (unsigned int)ob.data_bytes);
                    if (ob.name != NULL) {
                        print_slice(ob.name, ob.name_bytes);
                    }
                    putchar('\n');
                }
            }
        }

        if (parsed->has_partition_meta) {
            const litenpu_epc_partition_meta_t *pm = &parsed->partition_meta;
            printf("pm flg=0x%x max_size=%llu pname=", (unsigned int)pm->flags,
                   (unsigned long long)pm->max_size);
            if (pm->partition_name != NULL) print_slice(pm->partition_name, pm->partition_name_bytes);
            printf(" mfile=");
            if (pm->onnx_model_filename != NULL) print_slice(pm->onnx_model_filename, pm->onnx_model_filename_bytes);
            printf(" sdk=");
            if (pm->ep_sdk_version != NULL) print_slice(pm->ep_sdk_version, pm->ep_sdk_version_bytes);
            printf(" notes=");
            if (pm->notes != NULL) print_slice(pm->notes, pm->notes_bytes);
            putchar('\n');
        }

        if (dump_var_idx >= 0) {
            const uint8_t *bptr = NULL;
            size_t blen = 0u;
            int brc = litenpu_epc_get_variant_blob(parsed, (uint16_t)dump_var_idx, &bptr, &blen);
            printf("get_blob rc=%d len=%zu\n", brc, blen);
            if (brc == LP_EPC_OK && dump_out_path != NULL && strcmp(dump_out_path, "-") != 0) {
                FILE *out_fp = fopen(dump_out_path, "wb");
                if (out_fp == NULL) {
                    free(parsed);
                    free(env_buf);
                    return 5;
                }
                if (blen > 0u && fwrite(bptr, 1u, blen, out_fp) != blen) {
                    fclose(out_fp);
                    free(parsed);
                    free(env_buf);
                    return 6;
                }
                fclose(out_fp);
            }
        }
    }

    free(parsed);
    free(env_buf);
    return 0;
}

static int cmd_verify_hw_info(const char *env_path, const char *hw_bin_path)
{
    size_t env_len = 0u;
    size_t hw_len = 0u;
    uint8_t *env_buf = read_exact_file(env_path, &env_len);
    uint8_t *hw_buf = read_exact_file(hw_bin_path, &hw_len);
    litenpu_epc_parsed_t *parsed;
    litenpu_hw_info_t info;
    int prc;
    int vrc;

    if (env_buf == NULL || hw_buf == NULL || hw_len != sizeof(info)) {
        free(env_buf);
        free(hw_buf);
        return 2;
    }
    memcpy(&info, hw_buf, sizeof(info));
    free(hw_buf);

    parsed = (litenpu_epc_parsed_t *)malloc(sizeof(*parsed));
    if (parsed == NULL) {
        free(env_buf);
        return 3;
    }
    prc = litenpu_epc_parse_and_validate(env_buf, env_len, NULL, parsed);
    vrc = (prc == LP_EPC_OK) ? litenpu_epc_verify_hw_info(parsed, &info) : prc;
    printf("prc=%d vrc=%d str=%s\n", prc, vrc, litenpu_epc_status_str(vrc));

    free(parsed);
    free(env_buf);
    return 0;
}

static int cmd_fuzz_batch(const char *batch_path)
{
    size_t batch_len = 0u;
    uint8_t *batch_buf = read_exact_file(batch_path, &batch_len);
    litenpu_epc_parsed_t *parsed;
    size_t off = 0u;
    unsigned int total = 0u;
    unsigned int rejected = 0u;
    unsigned int accepted = 0u;

    if (batch_buf == NULL) {
        return 2;
    }
    parsed = (litenpu_epc_parsed_t *)malloc(sizeof(*parsed));
    if (parsed == NULL) {
        free(batch_buf);
        return 3;
    }

    while (off + 4u <= batch_len) {
        uint32_t item_len = rd_u32_le(batch_buf + off);
        uint8_t *exact_buf;
        int rc;

        off += 4u;
        if (item_len > batch_len - off) {
            free(parsed);
            free(batch_buf);
            return 4;
        }
        /* Exact-size malloc per mutated payload so ASAN traps even 1-byte OOB reads. */
        exact_buf = (uint8_t *)malloc(item_len > 0u ? (size_t)item_len : 1u);
        if (exact_buf == NULL) {
            free(parsed);
            free(batch_buf);
            return 5;
        }
        if (item_len > 0u) {
            memcpy(exact_buf, batch_buf + off, (size_t)item_len);
        }
        rc = litenpu_epc_parse_and_validate(exact_buf, (size_t)item_len, NULL, parsed);
        free(exact_buf);
        total++;
        if (rc < 0 && !parsed->valid) {
            rejected++;
        } else {
            accepted++;
        }
        off += (size_t)item_len;
    }

    printf("total=%u rejected=%u accepted=%u\n", total, rejected, accepted);
    free(parsed);
    free(batch_buf);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        return 1;
    }
    if (strcmp(argv[1], "crc32") == 0 && argc == 3) {
        return cmd_crc32(argv[2]);
    }
    if (strcmp(argv[1], "sha256") == 0 && argc == 3) {
        return cmd_sha256(argv[2]);
    }
    if (strcmp(argv[1], "status") == 0 && argc == 3) {
        return cmd_status(argv[2]);
    }
    if (strcmp(argv[1], "relpath") == 0 && argc == 3) {
        return cmd_relpath(argv[2]);
    }
    if (strcmp(argv[1], "null_checks") == 0) {
        return cmd_null_checks();
    }
    if (strcmp(argv[1], "parse") == 0 && argc >= 3) {
        return cmd_parse(argc, argv);
    }
    if (strcmp(argv[1], "verify_hw_info") == 0 && argc == 4) {
        return cmd_verify_hw_info(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "fuzz_batch") == 0 && argc == 3) {
        return cmd_fuzz_batch(argv[2]);
    }
    return 1;
}
'''


# Pure `_ep_context_gen.py` Wire Builders ----------------------------------------------------------

def _crc32_u32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _pack_tlv(tag: int, flags: int, version: int, value: bytes, pad_byte: int = 0) -> bytes:
    rem = len(value) % epc.EPC_TLV_ALIGN_BYTES
    pad_len = (epc.EPC_TLV_ALIGN_BYTES - rem) % epc.EPC_TLV_ALIGN_BYTES
    hdr = struct.pack(epc.EPC_TLV_HEADER_STRUCT_FMT, tag, flags, version, len(value))
    return hdr + value + bytes([pad_byte]) * pad_len


def _pack_hw_fp_value(
    hw_cfg: HardwareConfig,
    *,
    hw_config_id: int = 0x12345678,
    required_features: int | None = None,
    arch_str: str = "litenpu-v3-t16x16x16-s8x8-dma128-e1-CNN",
) -> bytes:
    req = int(hw_cfg.feature_mask) if required_features is None else int(required_features)
    arch_b = arch_str.encode("utf-8")
    return struct.pack(
        epc.EPC_HW_FINGERPRINT_HEADER_STRUCT_FMT,
        int(hw_config_id),
        int(hw_cfg.abi_version),
        epc.EPC_V6_PKG_ABI_VERSION,
        int(hw_cfg.tile_m),
        int(hw_cfg.tile_n),
        int(hw_cfg.tile_k),
        int(hw_cfg.simd_k),
        int(hw_cfg.lanes_n),
        int(hw_cfg.dma_bus_width),
        int(hw_cfg.num_engines),
        int(hw_cfg.onchip_arena_bytes),
        req & 0xFFFFFFFF,
        (req >> 32) & 0xFFFFFFFF,
        int(hw_cfg.dtype_mask),
        len(arch_b),
        0,
    ) + arch_b


def _pack_io_desc_value(ios: list[dict]) -> bytes:
    buf = bytearray(struct.pack(epc.EPC_IO_DESC_HEADER_STRUCT_FMT, len(ios), 0, 0))
    for io in ios:
        name_b = io["name"].encode("utf-8")
        dims = list(io["dims"]) + [0] * (epc.EPC_MAX_TENSOR_DIMS - len(io["dims"]))
        buf.extend(
            struct.pack(
                epc.EPC_IO_DESC_ENTRY_STRUCT_FMT,
                io["io_index"],
                io["paired_io_index"],
                io["direction"],
                io["litenpu_dtype"],
                io["onnx_elem_type"],
                io["rank"],
                io["layout"],
                io["flags"],
                len(name_b),
                0,
                *dims[: epc.EPC_MAX_TENSOR_DIMS],
            )
        )
        buf.extend(name_b)
    return bytes(buf)


def _pack_variant_table_value(
    variants: list[dict],
    *,
    num_shards: int = 1,
    num_m_tiers: int = 0,
    parallel_mode: int = epc.EPC_PARALLEL_MODE_NONE,
    fallback_policy: int = epc.EPC_FALLBACK_POLICY_AUTO_CPU,
    strip_batch_enable: int = 0,
    batch_split_max_chunk: int = 0,
    out_map: list[tuple[int, int, int, int, int]] = (),
    shard_in_offsets: list[int] = (),
    shard_in_indices: list[int] = (),
    shard_out_offsets: list[int] = (),
) -> bytes:
    buf = bytearray(
        struct.pack(
            epc.EPC_VARIANT_TABLE_HEADER_STRUCT_FMT,
            len(variants),
            num_shards,
            num_m_tiers,
            len(out_map),
            parallel_mode,
            fallback_policy,
            strip_batch_enable,
            0,
            batch_split_max_chunk,
            len(shard_in_offsets),
            len(shard_in_indices),
            len(shard_out_offsets),
            0,
        )
    )
    for om in out_map:
        buf.extend(struct.pack(epc.EPC_OUT_MAP_ENTRY_STRUCT_FMT, om[0], om[1], om[2] & 0xFFFFFFFF, om[3], om[4]))
    for x in shard_in_offsets:
        buf.extend(struct.pack("<I", x))
    for x in shard_in_indices:
        buf.extend(struct.pack("<I", x))
    for x in shard_out_offsets:
        buf.extend(struct.pack("<I", x))
    for v in variants:
        sp = v.get("sidecar_path", "").encode("utf-8")
        buf.extend(
            struct.pack(
                epc.EPC_VARIANT_ENTRY_STRUCT_FMT,
                v["variant_index"],
                v["role"],
                v["shard_index"],
                v["shard_count"],
                v["m_val"],
                v["flags"],
                v["blob_index"],
                len(sp),
                v["pkg_crc32"],
                v.get("pkg_byte_offset", 0),
                v["pkg_byte_length"],
                v["pkg_sha256"],
                v.get("required_features_lo", 0),
                v.get("reserved0", 0),
            )
        )
        buf.extend(sp)
    return bytes(buf)


def _pack_v6_blob_value(blob_index: int, pkg_bytes: bytes) -> bytes:
    return struct.pack(
        epc.EPC_V6_PKG_BLOB_HEADER_STRUCT_FMT,
        blob_index,
        0,
        _crc32_u32(pkg_bytes),
        len(pkg_bytes),
        hashlib.sha256(pkg_bytes).digest(),
    ) + pkg_bytes


def _pack_wrapper_fusion_value(
    *,
    num_outputs: int,
    in_cast: int = epc.EPC_WRAPPER_CAST_FLOAT16,
    out_cast: int = epc.EPC_WRAPPER_CAST_MIXED,
    in_norm_mode: int = epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT,
    out_denorm_mode: int = epc.EPC_WRAPPER_OUT_DENORM_PER_TOKEN_ALPHA_MUL,
    in_norm_eps: float = 1e-6,
    in_scale: float | None = 0.5,
    out_scale: float | None = 1.0,
    in_bias_name: str = "in_bias_0",
    in_bias_f32: tuple[float, ...] = (0.25, -0.5, 1.0, 0.0),
    out_scales: tuple[float, ...] = (1.25, 0.75),
    out_casts: tuple[int, ...] = (epc.EPC_WRAPPER_CAST_NONE, epc.EPC_WRAPPER_CAST_FLOAT16),
    out_bias_order: tuple[int, ...] = (
        epc.EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32,
        epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE,
    ),
    out_biases: list[dict] | None = None,
) -> bytes:
    flags = 0
    if in_scale is not None:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_IN_SCALE
    if in_bias_f32:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_IN_BIAS
    if out_scales:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES
    if out_casts:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_CASTS
    if out_biases:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS

    eps_bits = struct.unpack("<I", struct.pack("<f", in_norm_eps))[0] if in_norm_mode else 0
    in_sc_bits = struct.unpack("<I", struct.pack("<f", in_scale))[0] if in_scale is not None else 0
    out_sc_bits = struct.unpack("<I", struct.pack("<f", out_scale))[0] if (out_scales and out_scale is not None) else 0
    in_bias_name_b = in_bias_name.encode("utf-8") if in_bias_f32 else b""
    ob_list = out_biases or []

    buf = bytearray(
        struct.pack(
            epc.EPC_WRAPPER_FUSION_HEADER_STRUCT_FMT,
            epc.EPC_WRAPPER_FUSION_VERSION,
            num_outputs,
            in_cast,
            out_cast,
            in_norm_mode,
            out_denorm_mode,
            flags,
            eps_bits,
            in_sc_bits,
            out_sc_bits,
            len(in_bias_f32),
            len(in_bias_name_b),
            len(ob_list),
            0,
            0,
        )
    )
    if in_bias_f32:
        buf.extend(in_bias_name_b)
        for v in in_bias_f32:
            buf.extend(struct.pack("<f", v))
    if out_scales:
        for sc in out_scales:
            buf.extend(struct.pack("<f", sc))
    if out_casts:
        for oc in out_casts:
            buf.extend(struct.pack("<h", oc))
    if ob_list:
        for bo in out_bias_order:
            buf.extend(struct.pack("<B", bo))
        for ob in ob_list:
            nm_b = ob["name"].encode("utf-8")
            dat = ob["data"]
            buf.extend(
                struct.pack(
                    epc.EPC_WRAPPER_OUT_BIAS_HEADER_STRUCT_FMT,
                    ob["output_index"],
                    ob["bias_order"],
                    ob["elem_dtype"],
                    ob["elem_count"],
                    len(dat),
                    len(nm_b),
                    0,
                )
            )
            buf.extend(nm_b)
            buf.extend(dat)
    return bytes(buf)


def _pack_partition_meta_value(
    *,
    max_size: int = 4096,
    partition_name: str = "subgraph_0",
    onnx_model_filename: str = "models/tiny_gemm.onnx",
    ep_sdk_version: str = epc.EPC_SDK_VERSION_DEFAULT,
    notes: str = "stage3a-c99-test",
    flags: int = epc.EPC_PART_META_FLAG_MAIN_CONTEXT | epc.EPC_PART_META_FLAG_HAS_MAX_SIZE,
) -> bytes:
    pn = partition_name.encode("utf-8")
    mf = onnx_model_filename.encode("utf-8")
    sv = ep_sdk_version.encode("utf-8")
    nt = notes.encode("utf-8")
    return struct.pack(
        epc.EPC_PARTITION_META_HEADER_STRUCT_FMT,
        max_size,
        len(pn),
        len(mf),
        len(sv),
        len(nt),
        flags,
        0,
    ) + pn + mf + sv + nt


def _pack_envelope(
    tlvs: list[bytes],
    *,
    flags: int,
    variant_count: int,
    io_count: int,
    blob_count: int,
    hw_config_id: int,
    required_features: int,
    format_version: int = epc.EPC_FORMAT_VERSION,
    header_bytes: int = epc.EPC_HEADER_BYTES,
    reserved0: int = 0,
    tlv_count_override: int | None = None,
    body_bytes_override: int | None = None,
    total_bytes_override: int | None = None,
    magic: bytes = epc.EPC_MAGIC_BYTES,
) -> bytes:
    body = b"".join(tlvs)
    body_bytes = len(body) if body_bytes_override is None else body_bytes_override
    total_bytes = (epc.EPC_HEADER_BYTES + len(body)) if total_bytes_override is None else total_bytes_override
    tlv_count = len(tlvs) if tlv_count_override is None else tlv_count_override
    payload_crc = _crc32_u32(body)
    payload_sha = hashlib.sha256(body).digest()
    hdr_no_crc = struct.pack(
        epc.EPC_ENVELOPE_HEADER_STRUCT_FMT,
        magic,
        format_version,
        header_bytes,
        flags,
        total_bytes,
        body_bytes,
        payload_crc,
        tlv_count,
        variant_count,
        io_count,
        blob_count,
        hw_config_id,
        required_features & 0xFFFFFFFF,
        (required_features >> 32) & 0xFFFFFFFF,
        payload_sha,
        reserved0,
        0,
    )[: epc.EPC_HEADER_CRC_COVERED_BYTES]
    hdr_crc = _crc32_u32(hdr_no_crc)
    return hdr_no_crc + struct.pack("<I", hdr_crc) + body


def _recompute_header_crc(raw: bytearray) -> bytes:
    hdr_crc = _crc32_u32(bytes(raw[: epc.EPC_HEADER_CRC_COVERED_BYTES]))
    struct.pack_into("<I", raw, epc.EPC_ENVELOPE_HEADER_OFF_HEADER_CRC32, hdr_crc)
    return bytes(raw)


def _recompute_body_and_header_integrity(raw: bytearray) -> bytes:
    body = bytes(raw[epc.EPC_HEADER_BYTES :])
    struct.pack_into("<I", raw, epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_CRC32, _crc32_u32(body))
    raw[
        epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256 : epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256 + epc.EPC_SHA256_BYTES
    ] = hashlib.sha256(body).digest()
    return _recompute_header_crc(raw)


def _build_tiny_qdq_gemm_model() -> onnx.ModelProto:
    """Build a small deterministic INT8 QDQ MatMul+Add ONNX model for v6 compilation."""
    rng = np.random.default_rng(20260301)
    w_q = rng.integers(-60, 61, size=(16, 16), dtype=np.int8)
    b_q = rng.integers(-200, 201, size=(16,), dtype=np.int32)
    in_scale = np.array(0.05, dtype=np.float32)
    in_zp = np.array(0, dtype=np.int8)
    w_scale = np.array(0.02, dtype=np.float32)
    w_zp = np.array(0, dtype=np.int8)
    b_scale = np.array(0.05 * 0.02, dtype=np.float32)
    b_zp = np.array(0, dtype=np.int32)
    out_scale = np.array(0.1, dtype=np.float32)
    out_zp = np.array(0, dtype=np.int8)

    inits = [
        helper.make_tensor("in_s", TensorProto.FLOAT, [], [float(in_scale)]),
        helper.make_tensor("in_z", TensorProto.INT8, [], [int(in_zp)]),
        helper.make_tensor("w_q", TensorProto.INT8, list(w_q.shape), w_q.tobytes(), raw=True),
        helper.make_tensor("w_s", TensorProto.FLOAT, [], [float(w_scale)]),
        helper.make_tensor("w_z", TensorProto.INT8, [], [int(w_zp)]),
        helper.make_tensor("b_q", TensorProto.INT32, list(b_q.shape), b_q.tobytes(), raw=True),
        helper.make_tensor("b_s", TensorProto.FLOAT, [], [float(b_scale)]),
        helper.make_tensor("b_z", TensorProto.INT32, [], [int(b_zp)]),
        helper.make_tensor("out_s", TensorProto.FLOAT, [], [float(out_scale)]),
        helper.make_tensor("out_z", TensorProto.INT8, [], [int(out_zp)]),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "in_s", "in_z"], ["X_q"]),
        helper.make_node("DequantizeLinear", ["X_q", "in_s", "in_z"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_z"], ["W_dq"]),
        helper.make_node("DequantizeLinear", ["b_q", "b_s", "b_z"], ["B_dq"]),
        helper.make_node("MatMul", ["X_dq", "W_dq"], ["MM"]),
        helper.make_node("Add", ["MM", "B_dq"], ["Y_pre"]),
        helper.make_node("QuantizeLinear", ["Y_pre", "out_s", "out_z"], ["Y_q"]),
        helper.make_node("DequantizeLinear", ["Y_q", "out_s", "out_z"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_epc_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [4, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 16])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


class TestStage3AEpContextC99(unittest.TestCase):
    """Comprehensive Stage 3A L4.2+A5.3 C99 validator & Stage 3B SDK gate suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.gcc = shutil.which("gcc")
        cls.gxx = shutil.which("g++")
        cls.make = shutil.which("make")
        if not cls.gcc:
            raise unittest.SkipTest("gcc not available on PATH")

        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        _PROBE_SRC.write_text(_PROBE_C_SOURCE, encoding="utf-8")

        # Compile the ASAN+UBSAN+LSAN test probe binary strictly in C99 with zero ORT headers.
        comp = subprocess.run(
            [
                cls.gcc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-g",
                "-O1",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                str(_PROBE_SRC),
                str(_EPC_SRC),
                "-o",
                str(_PROBE_BIN),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            raise AssertionError(
                f"Failed to build ASAN+UBSAN C99 probe (rc={comp.returncode}):\n"
                f"STDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
            )

        # Compile one real v6 package for 0-ULP emulator cross-checks.
        cls.hw_cfg = HardwareConfig(features=HWFeature.CNN)
        cls.model_proto = _build_tiny_qdq_gemm_model()
        cls.compiled = compile_onnx_to_package(cls.model_proto, hw_config=cls.hw_cfg)
        cls.v6_pkg = bytes(cls.compiled.pkg_bytes)
        assert len(cls.v6_pkg) >= epc.EPC_MIN_V6_PKG_BYTES
        # Confirm real compiled package exercises both 0x00 and high-bit 0x80..0xFF bytes.
        assert 0x00 in cls.v6_pkg and any(b >= 0x80 for b in cls.v6_pkg)

        # Build canonical embedded, external, and complex payloads using `_ep_context_gen.py`.
        cls.hw_config_id = 0xCAFEBABE
        cls.base_ios = [
            {
                "io_index": 0,
                "paired_io_index": epc.EPC_INDEX_NONE_U16,
                "direction": epc.EPC_IO_DIR_INPUT,
                "litenpu_dtype": int(DType.INT8),
                "onnx_elem_type": int(TensorProto.FLOAT),
                "rank": 2,
                "layout": epc.EPC_IO_LAYOUT_RAW,
                "flags": 0,
                "dims": [4, 16],
                "name": "X",
            },
            {
                "io_index": 1,
                "paired_io_index": epc.EPC_INDEX_NONE_U16,
                "direction": epc.EPC_IO_DIR_OUTPUT,
                "litenpu_dtype": int(DType.INT8),
                "onnx_elem_type": int(TensorProto.FLOAT),
                "rank": 2,
                "layout": epc.EPC_IO_LAYOUT_RAW,
                "flags": 0,
                "dims": [4, 16],
                "name": "Y",
            },
        ]
        cls.pkg_crc = _crc32_u32(cls.v6_pkg)
        cls.pkg_sha = hashlib.sha256(cls.v6_pkg).digest()

        cls.embedded_env = _pack_envelope(
            [
                _pack_tlv(
                    epc.EPC_TLV_TAG_HW_FINGERPRINT,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_HW_FINGERPRINT,
                    _pack_hw_fp_value(cls.hw_cfg, hw_config_id=cls.hw_config_id),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_IO_DESC,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_IO_DESC,
                    _pack_io_desc_value(cls.base_ios),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_VARIANT_TABLE,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_VARIANT_TABLE,
                    _pack_variant_table_value(
                        [
                            {
                                "variant_index": 0,
                                "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                                "shard_index": 0,
                                "shard_count": 1,
                                "m_val": 4,
                                "flags": epc.EPC_VARIANT_FLAG_EMBEDDED,
                                "blob_index": 0,
                                "pkg_crc32": cls.pkg_crc,
                                "pkg_byte_offset": 0,
                                "pkg_byte_length": len(cls.v6_pkg),
                                "pkg_sha256": cls.pkg_sha,
                                "required_features_lo": int(cls.hw_cfg.feature_mask),
                            }
                        ]
                    ),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_V6_PKG_BLOB,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_V6_PKG_BLOB,
                    _pack_v6_blob_value(0, cls.v6_pkg),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_PARTITION_META,
                    epc.EPC_TLV_FLAG_OPTIONAL,
                    epc.EPC_TLV_VERSION_PARTITION_META,
                    _pack_partition_meta_value(),
                ),
                # Unknown optional TLV (tag=0x00FF, flags=OPTIONAL) must be skipped cleanly.
                _pack_tlv(0x00FF, epc.EPC_TLV_FLAG_OPTIONAL, 1, b"\x00\x80\xFE\xFF\x01"),
            ],
            flags=epc.EPC_FLAG_EMBEDDED_BLOBS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=1,
            hw_config_id=cls.hw_config_id,
            required_features=int(cls.hw_cfg.feature_mask),
        )

        cls.external_env = _pack_envelope(
            [
                _pack_tlv(
                    epc.EPC_TLV_TAG_HW_FINGERPRINT,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_HW_FINGERPRINT,
                    _pack_hw_fp_value(cls.hw_cfg, hw_config_id=cls.hw_config_id),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_IO_DESC,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_IO_DESC,
                    _pack_io_desc_value(cls.base_ios),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_VARIANT_TABLE,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_VARIANT_TABLE,
                    _pack_variant_table_value(
                        [
                            {
                                "variant_index": 0,
                                "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                                "shard_index": 0,
                                "shard_count": 1,
                                "m_val": 4,
                                "flags": epc.EPC_VARIANT_FLAG_EXTERNAL,
                                "blob_index": epc.EPC_INDEX_NONE_U16,
                                "pkg_crc32": cls.pkg_crc,
                                "pkg_byte_offset": 0,
                                "pkg_byte_length": len(cls.v6_pkg),
                                "pkg_sha256": cls.pkg_sha,
                                "required_features_lo": int(cls.hw_cfg.feature_mask),
                                "sidecar_path": "models/sub/layer_0.v6.pkg.bin",
                            }
                        ]
                    ),
                ),
            ],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=cls.hw_config_id,
            required_features=int(cls.hw_cfg.feature_mask),
        )

    def _run_probe(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        proc = subprocess.run(
            [str(_PROBE_BIN), *args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Probe command {args!r} failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertNotIn("Sanitizer", proc.stderr)
        self.assertNotIn("runtime error:", proc.stderr)
        return proc

    def _parse_bytes(
        self,
        payload: bytes,
        *,
        name: str = "case.epc",
        expected_hw_bytes: bytes | None = None,
        dump_var_idx: int = -1,
        dump_blob_path: Path | None = None,
    ) -> list[str]:
        p = _WORK_DIR / name
        p.write_bytes(payload)
        args = ["parse", str(p)]
        if expected_hw_bytes is not None:
            hw_p = _WORK_DIR / f"{name}.hw"
            hw_p.write_bytes(expected_hw_bytes)
            args.append(str(hw_p))
        else:
            args.append("-")
        if dump_var_idx >= 0:
            args.append(str(dump_var_idx))
            args.append(str(dump_blob_path) if dump_blob_path is not None else "-")
        proc = self._run_probe(*args)
        return proc.stdout.strip().splitlines()

    def _parse_rc(self, payload: bytes, name: str = "neg.epc", expected_hw_bytes: bytes | None = None) -> tuple[int, int]:
        lines = self._parse_bytes(payload, name=name, expected_hw_bytes=expected_hw_bytes)
        self.assertGreaterEqual(len(lines), 1)
        parts = dict(tok.split("=", 1) for tok in lines[0].split())
        return int(parts["rc"]), int(parts["valid"])

    # 1. Strict C99, -H Header Audit, C++17 Header, Standalone Makefile Target ---------------------

    def test_01_strict_c99_header_audit_cxx17_and_makefile(self) -> None:
        obj_out = _WORK_DIR / "strict_c99_epc.o"
        comp = subprocess.run(
            [
                self.gcc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-H",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                "-c",
                str(_EPC_SRC),
                "-o",
                str(obj_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"Strict C99 compile failed:\n{comp.stderr}")
        self.assertTrue(obj_out.is_file())

        # Parse `-H` transitive header trace lines (prefixed with `.` dots).
        traced_headers: list[str] = []
        for line in comp.stderr.splitlines():
            stripped = line.lstrip(".")
            if line.startswith(".") and stripped.startswith(" "):
                traced_headers.append(stripped.strip().replace("\\", "/"))
        self.assertGreater(len(traced_headers), 0, f"Expected -H trace lines:\n{comp.stderr}")

        # Must include adapter-local _ep_context_gen.h and public litenpu.h.
        self.assertTrue(any(h.endswith("adapters/onnxruntime/_ep_context_gen.h") for h in traced_headers))
        self.assertTrue(any(h.endswith("driver/include/litenpu.h") for h in traced_headers))

        # Strictly ZERO ORT headers, ZERO driver/include/internal/, ZERO kernel/UAPI, ZERO JSON/zlib/crypto.
        for hdr in traced_headers:
            low = hdr.lower()
            self.assertNotIn("onnxruntime_c_api", low, f"Forbidden ORT C API header included: {hdr}")
            self.assertNotIn("onnxruntime_ep_c_api", low, f"Forbidden ORT EP C API header included: {hdr}")
            self.assertNotIn("onnxruntime_cxx_api", low, f"Forbidden ORT C++ API header included: {hdr}")
            self.assertNotIn("driver/include/internal", low, f"Forbidden internal driver header: {hdr}")
            self.assertNotIn("driver/kernel", low, f"Forbidden kernel header: {hdr}")
            self.assertNotIn("uapi/", low, f"Forbidden UAPI header: {hdr}")
            self.assertNotIn("json", low, f"Forbidden JSON header: {hdr}")
            self.assertNotIn("zlib", low, f"Forbidden zlib header: {hdr}")
            self.assertNotIn("openssl", low, f"Forbidden crypto header: {hdr}")

        # Verify C++17 header inclusion with zero warnings.
        if self.gxx:
            cxx_probe = _WORK_DIR / "cxx17_hdr_check.cpp"
            cxx_probe.write_text(
                '#include "litenpu_ort_ep_context.h"\n'
                "int main() { return LP_EPC_OK; }\n",
                encoding="utf-8",
            )
            cxx_comp = subprocess.run(
                [
                    self.gxx,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    f"-I{_REPO_ROOT / 'driver' / 'include'}",
                    f"-I{_REPO_ROOT / 'adapters' / 'onnxruntime'}",
                    "-fsyntax-only",
                    str(cxx_probe),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cxx_comp.returncode, 0, f"C++17 header check failed:\n{cxx_comp.stderr}")

        # Verify standalone Makefile target works even with bogus ORT_INCLUDE_DIR (zero ORT flags).
        if self.make:
            mk_out = _WORK_DIR / "make_epc_standalone"
            mk = subprocess.run(
                [
                    self.make,
                    "-C",
                    str(_REPO_ROOT / "adapters" / "onnxruntime"),
                    f"OUT_DIR={mk_out}",
                    "ORT_INCLUDE_DIR=nonexistent_ort_sdk_dir",
                    "ep_context_validator",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(mk.returncode, 0, f"Makefile ep_context_validator failed:\n{mk.stdout}\n{mk.stderr}")
            self.assertTrue((mk_out / "obj" / "litenpu_ort_ep_context.o").is_file())
            self.assertNotIn("nonexistent_ort_sdk_dir", mk.stdout)

    # 2. Freestanding CRC32, SHA-256, Status Strings & NULL Checks ---------------------------------

    def test_02_crc32_sha256_status_and_null_safety(self) -> None:
        self._run_probe("null_checks")

        vectors = [
            b"",
            b"abc",
            b"123456789",
            b"\x00",
            b"\x00\x80\xfe\xff" * 17,
            b"a" * 55,
            b"a" * 56,
            b"a" * 57,
            b"a" * 63,
            b"a" * 64,
            b"a" * 65,
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            bytes(range(256)) * 5,
            self.v6_pkg,
        ]
        vec_file = _WORK_DIR / "hash_vec.bin"
        for idx, data in enumerate(vectors):
            vec_file.write_bytes(data)
            c_crc = int(self._run_probe("crc32", str(vec_file)).stdout.strip(), 16)
            self.assertEqual(c_crc, _crc32_u32(data), f"CRC32 mismatch on vector {idx} (len={len(data)})")
            c_sha = self._run_probe("sha256", str(vec_file)).stdout.strip()
            self.assertEqual(c_sha, hashlib.sha256(data).hexdigest(), f"SHA-256 mismatch on vector {idx}")

        # Verify every single generated status code maps identically.
        for code, expected_name in epc.EPC_STATUS_NAMES.items():
            got = self._run_probe("status", str(code)).stdout.strip()
            self.assertEqual(got, expected_name, f"Status string mismatch for {code}")
        self.assertEqual(self._run_probe("status", "-9999").stdout.strip(), "UNKNOWN")

    # 3. Positive Embedded (0-ULP Emulator) & External Sidecar Payloads ----------------------------

    def test_03_positive_embedded_zero_ulp_and_external_sidecar(self) -> None:
        extracted_pkg_path = _WORK_DIR / "extracted_v6.pkg.bin"
        exp_hw_bytes = _pack_hw_fp_value(self.hw_cfg, hw_config_id=self.hw_config_id)
        lines = self._parse_bytes(
            self.embedded_env,
            name="pos_embedded.epc",
            expected_hw_bytes=exp_hw_bytes,
            dump_var_idx=0,
            dump_blob_path=extracted_pkg_path,
        )
        self.assertIn("rc=0 status=OK valid=1", lines[0])
        self.assertTrue(any("opt_skip=1" in ln for ln in lines), f"Expected unknown optional TLV skip:\n{lines}")
        self.assertTrue(any("pm flg=0x3 max_size=4096 pname=subgraph_0 mfile=models/tiny_gemm.onnx" in ln for ln in lines))
        self.assertTrue(any(f"get_blob rc=0 len={len(self.v6_pkg)}" in ln for ln in lines))

        # Byte-exact embedded v6 blob + GoldenTileEmulator 0-ULP equivalence!
        extracted_pkg = extracted_pkg_path.read_bytes()
        self.assertEqual(extracted_pkg, self.v6_pkg)

        rng = np.random.default_rng(77)
        q_in = rng.integers(-64, 64, size=(4, 16), dtype=np.int8)
        emu_orig = GoldenTileEmulator(self.v6_pkg, hw_config=self.hw_cfg)
        emu_ext = GoldenTileEmulator(extracted_pkg, hw_config=self.hw_cfg)
        out_orig = np.asarray(emu_orig.run(q_in))
        out_ext = np.asarray(emu_ext.run(q_in))
        self.assertEqual(out_orig.dtype, out_ext.dtype)
        self.assertEqual(out_orig.shape, out_ext.shape)
        self.assertTrue(np.array_equal(out_orig, out_ext), "Extracted v6 blob diverged from original (non-0-ULP)!")

        # Positive external sidecar payload (`embed_mode=0`): blob getter must return ERR_BAD_VARIANT.
        ext_lines = self._parse_bytes(
            self.external_env,
            name="pos_external.epc",
            expected_hw_bytes=exp_hw_bytes,
            dump_var_idx=0,
        )
        self.assertIn("rc=0 status=OK valid=1", ext_lines[0])
        self.assertTrue(any("sidecar=models/sub/layer_0.v6.pkg.bin" in ln for ln in ext_lines))
        self.assertTrue(any(f"get_blob rc={epc.EPC_ERR_BAD_VARIANT} " in ln for ln in ext_lines))

    # 4. Positive Complex Payload: Multi-M Tiers + TP2 Shards + STATE_INOUT + G-04 Wrapper Fusion --

    def test_04_positive_mtier_tp2_state_inout_and_wrapper_fusion(self) -> None:
        # Build a second distinct real compiled v6 package (different binary bytes) for blob_index=1.
        cfg2 = HardwareConfig(features=HWFeature.CNN)
        pkg0 = self.v6_pkg
        pkg1 = bytes(compile_onnx_to_package(self.model_proto, hw_config=cfg2).pkg_bytes)
        c0, s0 = _crc32_u32(pkg0), hashlib.sha256(pkg0).digest()
        c1, s1 = _crc32_u32(pkg1), hashlib.sha256(pkg1).digest()

        complex_ios = [
            {
                "io_index": 0,
                "paired_io_index": epc.EPC_INDEX_NONE_U16,
                "direction": epc.EPC_IO_DIR_INPUT,
                "litenpu_dtype": int(DType.INT8),
                "onnx_elem_type": int(TensorProto.FLOAT16),
                "rank": 3,
                "layout": epc.EPC_IO_LAYOUT_NCL,
                "flags": epc.EPC_IO_FLAG_DYNAMIC_DIM,
                "dims": [1, -1, 16],
                "name": "hidden_in",
            },
            {
                "io_index": 1,
                "paired_io_index": 3,
                "direction": epc.EPC_IO_DIR_STATE_INOUT,
                "litenpu_dtype": int(DType.INT8),
                "onnx_elem_type": int(TensorProto.FLOAT),
                "rank": 2,
                "layout": epc.EPC_IO_LAYOUT_RAW,
                "flags": epc.EPC_IO_FLAG_STATE_INPUT,
                "dims": [1, 16],
                "name": "state_in",
            },
            {
                "io_index": 2,
                "paired_io_index": epc.EPC_INDEX_NONE_U16,
                "direction": epc.EPC_IO_DIR_OUTPUT,
                "litenpu_dtype": int(DType.INT8),
                "onnx_elem_type": int(TensorProto.FLOAT),
                "rank": 3,
                "layout": epc.EPC_IO_LAYOUT_NCL,
                "flags": epc.EPC_IO_FLAG_DYNAMIC_DIM,
                "dims": [1, -1, 16],
                "name": "hidden_out",
            },
            {
                "io_index": 3,
                "paired_io_index": 1,
                "direction": epc.EPC_IO_DIR_STATE_INOUT,
                "litenpu_dtype": int(DType.INT8),
                "onnx_elem_type": int(TensorProto.FLOAT16),
                "rank": 2,
                "layout": epc.EPC_IO_LAYOUT_RAW,
                "flags": epc.EPC_IO_FLAG_STATE_OUTPUT,
                "dims": [1, 16],
                "name": "state_out",
            },
        ]

        # 2 shards x 3 M-tiers (M=1 decode, M=8 tier, M=32 tier) = 6 variants sharing 2 blobs.
        variants = []
        v_idx = 0
        for s_idx in range(2):
            b_idx = s_idx
            bc, bs, bl = (c0, s0, len(pkg0)) if b_idx == 0 else (c1, s1, len(pkg1))
            for role, m_val, extra_flg in (
                (epc.EPC_VARIANT_ROLE_DECODE, 1, 0),
                (epc.EPC_VARIANT_ROLE_PREFILL_TIER, 8, epc.EPC_VARIANT_FLAG_SHARED_WEIGHTS),
                (epc.EPC_VARIANT_ROLE_PREFILL_TIER, 32, epc.EPC_VARIANT_FLAG_SHARED_WEIGHTS),
            ):
                variants.append(
                    {
                        "variant_index": v_idx,
                        "role": role,
                        "shard_index": s_idx,
                        "shard_count": 2,
                        "m_val": m_val,
                        "flags": epc.EPC_VARIANT_FLAG_EMBEDDED | extra_flg,
                        "blob_index": b_idx,
                        "pkg_crc32": bc,
                        "pkg_byte_offset": 0,
                        "pkg_byte_length": bl,
                        "pkg_sha256": bs,
                        "required_features_lo": int(self.hw_cfg.feature_mask),
                    }
                )
                v_idx += 1

        out_bias_0 = np.array([0.5, -0.25, 1.5, 0.0], dtype="<f4").tobytes()
        out_bias_1 = np.array([0.125, -0.5, 2.0, 0.25], dtype="<f2").tobytes()

        complex_env = _pack_envelope(
            [
                _pack_tlv(
                    epc.EPC_TLV_TAG_HW_FINGERPRINT,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_HW_FINGERPRINT,
                    _pack_hw_fp_value(self.hw_cfg, hw_config_id=self.hw_config_id),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_IO_DESC,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_IO_DESC,
                    _pack_io_desc_value(complex_ios),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_VARIANT_TABLE,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_VARIANT_TABLE,
                    _pack_variant_table_value(
                        variants,
                        num_shards=2,
                        num_m_tiers=3,
                        parallel_mode=epc.EPC_PARALLEL_MODE_TENSOR_SHARD,
                        fallback_policy=epc.EPC_FALLBACK_POLICY_DISABLED,
                        strip_batch_enable=1,
                        batch_split_max_chunk=8,
                        out_map=[
                            (0, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, 2, 0, 8),
                            (0, epc.EPC_OUT_MAP_MODE_SLICE_AXIS, 2, 8, 8),
                            (1, epc.EPC_OUT_MAP_MODE_WHOLE, 0, 0, 0),
                        ],
                        shard_in_offsets=[0, 2, 4],
                        shard_in_indices=[0, 1, 0, 1],
                        shard_out_offsets=[0, 1, 3],
                    ),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_V6_PKG_BLOB,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_V6_PKG_BLOB,
                    _pack_v6_blob_value(0, pkg0),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_V6_PKG_BLOB,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_V6_PKG_BLOB,
                    _pack_v6_blob_value(1, pkg1),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_WRAPPER_FUSION,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_WRAPPER_FUSION,
                    _pack_wrapper_fusion_value(
                        num_outputs=2,
                        out_biases=[
                            {
                                "output_index": 0,
                                "bias_order": epc.EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32,
                                "elem_dtype": epc.EPC_ONNX_DTYPE_FLOAT,
                                "elem_count": 4,
                                "name": "out_bias_0",
                                "data": out_bias_0,
                            },
                            {
                                "output_index": 1,
                                "bias_order": epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE,
                                "elem_dtype": epc.EPC_ONNX_DTYPE_FLOAT16,
                                "elem_count": 4,
                                "name": "out_bias_1",
                                "data": out_bias_1,
                            },
                        ],
                    ),
                ),
            ],
            flags=(
                epc.EPC_FLAG_EMBEDDED_BLOBS
                | epc.EPC_FLAG_HAS_WRAPPER_FUSION
                | epc.EPC_FLAG_HAS_STATE_INOUT
                | epc.EPC_FLAG_HAS_MTIER
                | epc.EPC_FLAG_SHARDED
                | epc.EPC_FLAG_HAS_SHA256
            ),
            variant_count=6,
            io_count=4,
            blob_count=2,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )

        lines = self._parse_bytes(complex_env, name="pos_complex.epc", dump_var_idx=5)
        self.assertIn("rc=0 status=OK valid=1", lines[0])
        self.assertTrue(any("io[1] pair=3 dir=2 " in ln and "name=state_in" in ln for ln in lines))
        self.assertTrue(any("io[3] pair=1 dir=2 " in ln and "name=state_out" in ln for ln in lines))
        self.assertTrue(any("vt shards=2 tiers=3 out_map=3 pmode=3 fb=1 strip=1 chunk=8" in ln for ln in lines))
        self.assertTrue(any("om[0] out=0 mode=1 axis=2 off=0 len=8" in ln for ln in lines))
        self.assertTrue(any("om[2] out=1 mode=0 axis=0 off=0 len=0" in ln for ln in lines))
        self.assertTrue(any("var[5] role=3 shard=1/2 m=32 flg=0x5 blob=1 " in ln for ln in lines))
        self.assertTrue(any("wf ver=1 nout=2 ic=10 oc=-1 inorm=1 odenorm=1 flg=0x1f " in ln for ln in lines))
        self.assertTrue(any("wf_ocast[0]=0" in ln for ln in lines))
        self.assertTrue(any("wf_ocast[1]=10" in ln for ln in lines))
        self.assertTrue(any("wf_obo[0]=1" in ln for ln in lines))
        self.assertTrue(any("wf_obo[1]=2" in ln for ln in lines))
        self.assertTrue(any("wf_ob[0] out=0 ord=1 dt=1 cnt=4 bytes=16 name=out_bias_0" in ln for ln in lines))
        self.assertTrue(any("wf_ob[1] out=1 ord=2 dt=10 cnt=4 bytes=8 name=out_bias_1" in ln for ln in lines))
        self.assertTrue(any(f"get_blob rc=0 len={len(pkg1)}" in ln for ln in lines))

        # Live cross-check with `adapters/onnxruntime/ep_context.py` if present in workspace.
        try:
            from litenpu.adapters.onnxruntime import ep_context as ep_ctx
        except ImportError:
            ep_ctx = None
        if ep_ctx is not None:
            parsed_py = ep_ctx.parse_and_validate_ep_context_payload(complex_env, expected_hw_config=self.hw_cfg)
            self.assertEqual(parsed_py.variant_count, 6)
            self.assertEqual(parsed_py.io_count, 4)
            self.assertEqual(parsed_py.blob_count, 2)
            # Re-serialize via Python canonical serializer and verify C99 parses it identically.
            reserialized = ep_ctx.serialize_ep_context_payload(
                hw_fingerprint=parsed_py.hw_fingerprint,
                ios=parsed_py.ios,
                variant_table=parsed_py.variant_table,
                blobs=parsed_py.blobs,
                wrapper_fusion=parsed_py.wrapper_fusion,
                partition_meta=parsed_py.partition_meta,
                embed_blobs=True,
            )
            self.assertEqual(reserialized, complex_env, "C99 test envelope must be byte-identical to ep_context.py!")
            rc_re, val_re = self._parse_rc(reserialized, name="pos_ep_ctx_py.epc")
            self.assertEqual((rc_re, val_re), (epc.EPC_OK, 1))

    # 5. Sidecar Path Security Matrix --------------------------------------------------------------

    def test_05_sidecar_relpath_security(self) -> None:
        slash = chr(47)
        bslash = chr(92)
        positive_paths = [
            b"layer0.pkg.bin",
            b"sub/dir/layer_0.v6.pkg.bin",
            b"a..b/foo..bar.pkg.bin",
            b"x" * epc.EPC_MAX_REL_PATH_BYTES,
        ]
        negative_paths = [
            b"",
            (slash + "abs" + slash + "path.pkg.bin").encode("ascii"),
            b"../escape.pkg.bin",
            b"a/../b.pkg.bin",
            b"a/..",
            b"..",
            b".",
            b"./local.pkg.bin",
            b"a/./b.pkg.bin",
            b"a//b.pkg.bin",
            b"dir/",
            ("dir" + bslash + "file.pkg.bin").encode("ascii"),
            b"C:foo.pkg.bin",
            b"file:foo.pkg.bin",
            b"~user/foo.pkg.bin",
            b" leading.pkg.bin",
            b"trailing.pkg.bin ",
            b"foo\x00bar.pkg.bin",
            b"foo\nbar.pkg.bin",
            b"a" * (epc.EPC_MAX_REL_PATH_BYTES + 1),
        ]

        path_file = _WORK_DIR / "relpath_case.bin"
        for p in positive_paths:
            path_file.write_bytes(p)
            out = self._run_probe("relpath", str(path_file)).stdout.strip()
            self.assertEqual(out, "rc=0 str=OK", f"Expected OK for valid path {p!r}, got {out!r}")

        for p in negative_paths:
            path_file.write_bytes(p)
            out = self._run_probe("relpath", str(path_file)).stdout.strip()
            self.assertEqual(
                out,
                f"rc={epc.EPC_ERR_INVALID_PATH} str=ERR_INVALID_PATH",
                f"Expected ERR_INVALID_PATH for unsafe path {p!r}, got {out!r}",
            )

    # 6. Exhaustive Negative Matrix (Bounds, Overflow, Integrity, TLVs, HW Mismatch, Wrapper) ------

    def test_06_negative_matrix(self) -> None:
        base = self.embedded_env

        # Truncation at header and body boundaries.
        for cut in (0, 1, 7, 8, 95, 96, 104, 120, len(base) // 2, len(base) - 1):
            rc, valid = self._parse_rc(base[:cut], name=f"trunc_{cut}.epc")
            self.assertEqual((rc, valid), (epc.EPC_ERR_TRUNCATED, 0), f"cut={cut}")

        # Trailing extra unauthenticated byte.
        self.assertEqual(self._parse_rc(base + b"\x00", name="trailing.epc"), (epc.EPC_ERR_BAD_HEADER, 0))

        # Bad magic.
        m = bytearray(base)
        m[0] ^= 0x01
        self.assertEqual(self._parse_rc(bytes(m), name="bad_magic.epc"), (epc.EPC_ERR_BAD_MAGIC, 0))

        # Bad format_version.
        m = bytearray(base)
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_FORMAT_VERSION, 2)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="bad_ver.epc"), (epc.EPC_ERR_BAD_VERSION, 0))

        # Bad header_bytes.
        m = bytearray(base)
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_HEADER_BYTES, 104)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="bad_hb.epc"), (epc.EPC_ERR_BAD_HEADER, 0))

        # Bad header_crc32.
        m = bytearray(base)
        m[epc.EPC_ENVELOPE_HEADER_OFF_HEADER_CRC32] ^= 0x80
        self.assertEqual(self._parse_rc(bytes(m), name="bad_hcrc.epc"), (epc.EPC_ERR_HEADER_CRC, 0))

        # Non-zero header reserved0.
        m = bytearray(base)
        struct.pack_into("<I", m, epc.EPC_ENVELOPE_HEADER_OFF_RESERVED0, 1)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="res0.epc"), (epc.EPC_ERR_RESERVED_NONZERO, 0))

        # Unknown header flags bit.
        m = bytearray(base)
        struct.pack_into("<I", m, epc.EPC_ENVELOPE_HEADER_OFF_FLAGS, epc.EPC_FLAG_ALL_MASK + 1)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="bad_flags.epc"), (epc.EPC_ERR_BAD_FLAGS, 0))

        # Integer overflow in body_bytes + header_bytes.
        m = bytearray(base)
        struct.pack_into("<Q", m, epc.EPC_ENVELOPE_HEADER_OFF_BODY_BYTES, (1 << 64) - 16)
        struct.pack_into("<Q", m, epc.EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES, 80)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="ovf_body.epc"), (epc.EPC_ERR_OVERFLOW, 0))

        # total_bytes > MAX_TOTAL_BYTES.
        m = bytearray(base)
        struct.pack_into("<Q", m, epc.EPC_ENVELOPE_HEADER_OFF_BODY_BYTES, epc.EPC_MAX_TOTAL_BYTES)
        struct.pack_into("<Q", m, epc.EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES, epc.EPC_MAX_TOTAL_BYTES + 96)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="max_total.epc"), (epc.EPC_ERR_OVERFLOW, 0))

        # Unaligned body_bytes.
        m = bytearray(base) + b"\x00\x00\x00"
        struct.pack_into("<Q", m, epc.EPC_ENVELOPE_HEADER_OFF_BODY_BYTES, len(m) - epc.EPC_HEADER_BYTES)
        struct.pack_into("<Q", m, epc.EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES, len(m))
        self.assertEqual(self._parse_rc(_recompute_body_and_header_integrity(m), name="unalign.epc"), (epc.EPC_ERR_TLV_BOUNDS, 0))

        # Bad payload_crc32.
        m = bytearray(base)
        m[epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_CRC32] ^= 0x01
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="bad_pcrc.epc"), (epc.EPC_ERR_PAYLOAD_CRC, 0))

        # Bad payload_sha256 (CRC32 valid, SHA-256 corrupted).
        m = bytearray(base)
        m[epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256] ^= 0x40
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="bad_psha.epc"), (epc.EPC_ERR_PAYLOAD_SHA256, 0))

        # variant_count > MAX_VARIANTS.
        m = bytearray(base)
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_VARIANT_COUNT, epc.EPC_MAX_VARIANTS + 1)
        self.assertEqual(self._parse_rc(_recompute_header_crc(m), name="var_max.epc"), (epc.EPC_ERR_LIMIT_EXCEEDED, 0))

        # TLV value_bytes uint64 overflow.
        m = bytearray(base)
        struct.pack_into("<Q", m, epc.EPC_HEADER_BYTES + epc.EPC_TLV_HEADER_OFF_VALUE_BYTES, (1 << 64) - 2)
        self.assertEqual(
            self._parse_rc(_recompute_body_and_header_integrity(m), name="tlv_ovf.epc"),
            (epc.EPC_ERR_OVERFLOW, 0),
        )

        # TLV value_bytes exceeds remaining body.
        m = bytearray(base)
        struct.pack_into("<Q", m, epc.EPC_HEADER_BYTES + epc.EPC_TLV_HEADER_OFF_VALUE_BYTES, len(base))
        self.assertEqual(
            self._parse_rc(_recompute_body_and_header_integrity(m), name="tlv_oob.epc"),
            (epc.EPC_ERR_TLV_BOUNDS, 0),
        )

        # Non-zero TLV alignment padding byte.
        bad_pad_env = _pack_envelope(
            [
                _pack_tlv(
                    epc.EPC_TLV_TAG_HW_FINGERPRINT,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_HW_FINGERPRINT,
                    _pack_hw_fp_value(self.hw_cfg, hw_config_id=self.hw_config_id, arch_str="abc"),
                    pad_byte=0xA5,
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_IO_DESC,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_IO_DESC,
                    _pack_io_desc_value(self.base_ios),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_VARIANT_TABLE,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_VARIANT_TABLE,
                    _pack_variant_table_value(
                        [
                            {
                                "variant_index": 0,
                                "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                                "shard_index": 0,
                                "shard_count": 1,
                                "m_val": 4,
                                "flags": epc.EPC_VARIANT_FLAG_EXTERNAL,
                                "blob_index": epc.EPC_INDEX_NONE_U16,
                                "pkg_crc32": self.pkg_crc,
                                "pkg_byte_offset": 0,
                                "pkg_byte_length": len(self.v6_pkg),
                                "pkg_sha256": self.pkg_sha,
                                "sidecar_path": "a.pkg.bin",
                            }
                        ]
                    ),
                ),
            ],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(bad_pad_env, name="bad_pad.epc"), (epc.EPC_ERR_TLV_PADDING_NONZERO, 0))

        # Unknown REQUIRED TLV rejected.
        unk_req_env = _pack_envelope(
            [
                _pack_tlv(
                    epc.EPC_TLV_TAG_HW_FINGERPRINT,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_HW_FINGERPRINT,
                    _pack_hw_fp_value(self.hw_cfg, hw_config_id=self.hw_config_id),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_IO_DESC,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_IO_DESC,
                    _pack_io_desc_value(self.base_ios),
                ),
                _pack_tlv(
                    epc.EPC_TLV_TAG_VARIANT_TABLE,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_VARIANT_TABLE,
                    _pack_variant_table_value(
                        [
                            {
                                "variant_index": 0,
                                "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                                "shard_index": 0,
                                "shard_count": 1,
                                "m_val": 4,
                                "flags": epc.EPC_VARIANT_FLAG_EXTERNAL,
                                "blob_index": epc.EPC_INDEX_NONE_U16,
                                "pkg_crc32": self.pkg_crc,
                                "pkg_byte_offset": 0,
                                "pkg_byte_length": len(self.v6_pkg),
                                "pkg_sha256": self.pkg_sha,
                                "sidecar_path": "a.pkg.bin",
                            }
                        ]
                    ),
                ),
                _pack_tlv(0x7777, epc.EPC_TLV_FLAG_REQUIRED, 1, b"future"),
            ],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(unk_req_env, name="unk_req.epc"), (epc.EPC_ERR_TLV_UNKNOWN_REQUIRED, 0))

        # Duplicate singleton TLV (HW_FINGERPRINT).
        hw_tlv = _pack_tlv(
            epc.EPC_TLV_TAG_HW_FINGERPRINT,
            epc.EPC_TLV_FLAG_REQUIRED,
            epc.EPC_TLV_VERSION_HW_FINGERPRINT,
            _pack_hw_fp_value(self.hw_cfg, hw_config_id=self.hw_config_id),
        )
        io_tlv = _pack_tlv(
            epc.EPC_TLV_TAG_IO_DESC,
            epc.EPC_TLV_FLAG_REQUIRED,
            epc.EPC_TLV_VERSION_IO_DESC,
            _pack_io_desc_value(self.base_ios),
        )
        vt_ext_tlv = _pack_tlv(
            epc.EPC_TLV_TAG_VARIANT_TABLE,
            epc.EPC_TLV_FLAG_REQUIRED,
            epc.EPC_TLV_VERSION_VARIANT_TABLE,
            _pack_variant_table_value(
                [
                    {
                        "variant_index": 0,
                        "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                        "shard_index": 0,
                        "shard_count": 1,
                        "m_val": 4,
                        "flags": epc.EPC_VARIANT_FLAG_EXTERNAL,
                        "blob_index": epc.EPC_INDEX_NONE_U16,
                        "pkg_crc32": self.pkg_crc,
                        "pkg_byte_offset": 0,
                        "pkg_byte_length": len(self.v6_pkg),
                        "pkg_sha256": self.pkg_sha,
                        "sidecar_path": "a.pkg.bin",
                    }
                ]
            ),
        )
        dup_env = _pack_envelope(
            [hw_tlv, hw_tlv, io_tlv, vt_ext_tlv],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(dup_env, name="dup_tlv.epc"), (epc.EPC_ERR_TLV_DUPLICATE, 0))

        # Missing required TLV (omit VARIANT_TABLE).
        miss_env = _pack_envelope(
            [hw_tlv, io_tlv],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(miss_env, name="miss_tlv.epc"), (epc.EPC_ERR_TLV_MISSING_REQUIRED, 0))

        # IO count mismatch between header and TLV_IO_DESC.
        io_mm_env = _pack_envelope(
            [hw_tlv, io_tlv, vt_ext_tlv],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=3,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(io_mm_env, name="io_mm.epc"), (epc.EPC_ERR_BAD_IO_DESC, 0))

        # Variant pkg_byte_offset + pkg_byte_length overflow.
        ovf_var_tlv = _pack_tlv(
            epc.EPC_TLV_TAG_VARIANT_TABLE,
            epc.EPC_TLV_FLAG_REQUIRED,
            epc.EPC_TLV_VERSION_VARIANT_TABLE,
            _pack_variant_table_value(
                [
                    {
                        "variant_index": 0,
                        "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                        "shard_index": 0,
                        "shard_count": 1,
                        "m_val": 4,
                        "flags": epc.EPC_VARIANT_FLAG_EMBEDDED,
                        "blob_index": 0,
                        "pkg_crc32": self.pkg_crc,
                        "pkg_byte_offset": (1 << 64) - 64,
                        "pkg_byte_length": len(self.v6_pkg),
                        "pkg_sha256": self.pkg_sha,
                    }
                ]
            ),
        )
        blob_tlv = _pack_tlv(
            epc.EPC_TLV_TAG_V6_PKG_BLOB,
            epc.EPC_TLV_FLAG_REQUIRED,
            epc.EPC_TLV_VERSION_V6_PKG_BLOB,
            _pack_v6_blob_value(0, self.v6_pkg),
        )
        ovf_var_env = _pack_envelope(
            [hw_tlv, io_tlv, ovf_var_tlv, blob_tlv],
            flags=epc.EPC_FLAG_EMBEDDED_BLOBS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=1,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(ovf_var_env, name="ovf_var.epc"), (epc.EPC_ERR_OVERFLOW, 0))

        # Corrupted embedded blob pkg_crc32 / pkg_sha256 / v6 magic.
        for kind in ("crc", "sha", "magic"):
            raw_blob = bytearray(_pack_v6_blob_value(0, self.v6_pkg))
            if kind == "crc":
                raw_blob[epc.EPC_V6_PKG_BLOB_HEADER_OFF_PKG_CRC32] ^= 0x01
            elif kind == "sha":
                raw_blob[epc.EPC_V6_PKG_BLOB_HEADER_OFF_PKG_SHA256] ^= 0x01
            else:
                bad_pkg = bytearray(self.v6_pkg)
                struct.pack_into("<I", bad_pkg, 0, 0xDEADBEEF)
                raw_blob = bytearray(_pack_v6_blob_value(0, bytes(bad_pkg)))
            bad_blob_env = _pack_envelope(
                [
                    hw_tlv,
                    io_tlv,
                    _pack_tlv(
                        epc.EPC_TLV_TAG_VARIANT_TABLE,
                        epc.EPC_TLV_FLAG_REQUIRED,
                        epc.EPC_TLV_VERSION_VARIANT_TABLE,
                        _pack_variant_table_value(
                            [
                                {
                                    "variant_index": 0,
                                    "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                                    "shard_index": 0,
                                    "shard_count": 1,
                                    "m_val": 4,
                                    "flags": epc.EPC_VARIANT_FLAG_EMBEDDED,
                                    "blob_index": 0,
                                    "pkg_crc32": self.pkg_crc,
                                    "pkg_byte_offset": 0,
                                    "pkg_byte_length": len(self.v6_pkg),
                                    "pkg_sha256": self.pkg_sha,
                                }
                            ]
                        ),
                    ),
                    _pack_tlv(
                        epc.EPC_TLV_TAG_V6_PKG_BLOB,
                        epc.EPC_TLV_FLAG_REQUIRED,
                        epc.EPC_TLV_VERSION_V6_PKG_BLOB,
                        bytes(raw_blob),
                    ),
                ],
                flags=epc.EPC_FLAG_EMBEDDED_BLOBS | epc.EPC_FLAG_HAS_SHA256,
                variant_count=1,
                io_count=2,
                blob_count=1,
                hw_config_id=self.hw_config_id,
                required_features=int(self.hw_cfg.feature_mask),
            )
            self.assertEqual(self._parse_rc(bad_blob_env, name=f"bad_blob_{kind}.epc"), (epc.EPC_ERR_BAD_BLOB, 0))

        # Unsafe external sidecar path inside VARIANT_TABLE.
        bad_path_tlv = _pack_tlv(
            epc.EPC_TLV_TAG_VARIANT_TABLE,
            epc.EPC_TLV_FLAG_REQUIRED,
            epc.EPC_TLV_VERSION_VARIANT_TABLE,
            _pack_variant_table_value(
                [
                    {
                        "variant_index": 0,
                        "role": epc.EPC_VARIANT_ROLE_DEFAULT,
                        "shard_index": 0,
                        "shard_count": 1,
                        "m_val": 4,
                        "flags": epc.EPC_VARIANT_FLAG_EXTERNAL,
                        "blob_index": epc.EPC_INDEX_NONE_U16,
                        "pkg_crc32": self.pkg_crc,
                        "pkg_byte_offset": 0,
                        "pkg_byte_length": len(self.v6_pkg),
                        "pkg_sha256": self.pkg_sha,
                        "sidecar_path": "../escape.pkg.bin",
                    }
                ]
            ),
        )
        bad_path_env = _pack_envelope(
            [hw_tlv, io_tlv, bad_path_tlv],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(bad_path_env, name="bad_sidecar.epc"), (epc.EPC_ERR_INVALID_PATH, 0))

        # Hardware fingerprint mismatches (hw_config_id, required_features, tile geometry).
        bad_cid_hw = _pack_hw_fp_value(self.hw_cfg, hw_config_id=0x99999999)
        self.assertEqual(
            self._parse_rc(self.embedded_env, name="hw_mm_cid.epc", expected_hw_bytes=bad_cid_hw),
            (epc.EPC_ERR_HW_MISMATCH, 0),
        )
        missing_feat_hw = _pack_hw_fp_value(
            self.hw_cfg, hw_config_id=self.hw_config_id, required_features=int(HWFeature.CORE_BASE)
        )
        self.assertEqual(
            self._parse_rc(self.embedded_env, name="hw_mm_feat.epc", expected_hw_bytes=missing_feat_hw),
            (epc.EPC_ERR_HW_MISMATCH, 0),
        )
        diff_geom_cfg = HardwareConfig(tile_m=32, features=HWFeature.CNN)
        diff_geom_hw = _pack_hw_fp_value(diff_geom_cfg, hw_config_id=self.hw_config_id)
        self.assertEqual(
            self._parse_rc(self.embedded_env, name="hw_mm_geom.epc", expected_hw_bytes=diff_geom_hw),
            (epc.EPC_ERR_HW_MISMATCH, 0),
        )

        # Public `litenpu_hw_info_t` bridge verification (match & mismatch).
        env_file = _WORK_DIR / "hw_info_env.epc"
        env_file.write_bytes(self.embedded_env)
        hw_info_file = _WORK_DIR / "hw_info.bin"
        # Layout matches `driver/include/litenpu_hw_info.h` (176 bytes).
        def _pack_hw_info(cid: int, feat_mask: int, info_flags: int = 8) -> bytes:
            return struct.pack(
                "<22I11Q",
                1,                                  # abi_version
                176,                                # struct_size
                info_flags,                         # info_flags (CONFIG_ID_VALID=8)
                int(self.hw_cfg.num_engines),       # num_cores
                int(self.hw_cfg.abi_version),       # hw_abi_version
                0x00050000,                         # drv_version
                int(self.hw_cfg.tile_m),            # tile_m
                int(self.hw_cfg.tile_n),            # tile_n
                int(self.hw_cfg.tile_k),            # tile_k
                int(self.hw_cfg.simd_k),            # simd_k
                int(self.hw_cfg.lanes_n),           # lanes_n
                int(self.hw_cfg.dma_bus_width) // 8,  # dma_bytes
                feat_mask,                          # feature_mask
                feat_mask,                          # feature_mask_any
                int(self.hw_cfg.dtype_mask),        # dtype_mask
                64,                                 # cmdq_fifo_depth
                8,                                  # max_ring_order
                0,                                  # mem_is_device_local
                32,                                 # phys_addr_bits
                cid,                                # hw_config_id
                0, 0,                               # reserved0[2]
                0, 0, 0,                            # sys_clk_hz, npu_clk_hz, vram_bytes
                int(self.hw_cfg.onchip_arena_bytes),  # onchip_per_core_bytes
                int(self.hw_cfg.onchip_arena_bytes),  # onchip_total_bytes
                0,                                  # mem_total_bytes
                0, 0, 0, 0, 0,                      # reserved[5]
            )

        hw_info_file.write_bytes(_pack_hw_info(self.hw_config_id, int(HWFeature.FULL)))
        self.assertIn("prc=0 vrc=0 str=OK", self._run_probe("verify_hw_info", str(env_file), str(hw_info_file)).stdout)

        hw_info_file.write_bytes(_pack_hw_info(self.hw_config_id, int(HWFeature.CORE_BASE)))
        self.assertIn(
            f"prc=0 vrc={epc.EPC_ERR_HW_MISMATCH} str=ERR_HW_MISMATCH",
            self._run_probe("verify_hw_info", str(env_file), str(hw_info_file)).stdout,
        )

        # Wrapper fusion G-04 rejection: AFTER_CAST_NATIVE when output has no cast.
        bad_wf_env = _pack_envelope(
            [
                hw_tlv,
                io_tlv,
                vt_ext_tlv,
                _pack_tlv(
                    epc.EPC_TLV_TAG_WRAPPER_FUSION,
                    epc.EPC_TLV_FLAG_REQUIRED,
                    epc.EPC_TLV_VERSION_WRAPPER_FUSION,
                    _pack_wrapper_fusion_value(
                        num_outputs=1,
                        in_cast=epc.EPC_WRAPPER_CAST_NONE,
                        out_cast=epc.EPC_WRAPPER_CAST_NONE,
                        in_norm_mode=epc.EPC_WRAPPER_IN_NORM_NONE,
                        out_denorm_mode=epc.EPC_WRAPPER_OUT_DENORM_NONE,
                        in_scale=None,
                        out_scale=None,
                        in_bias_f32=(),
                        out_scales=(),
                        out_casts=(),
                        out_bias_order=(epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE,),
                        out_biases=[
                            {
                                "output_index": 0,
                                "bias_order": epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE,
                                "elem_dtype": epc.EPC_ONNX_DTYPE_FLOAT16,
                                "elem_count": 2,
                                "name": "illegal_native",
                                "data": np.array([1.0, 2.0], dtype="<f2").tobytes(),
                            }
                        ],
                    ),
                ),
            ],
            flags=epc.EPC_FLAG_EXTERNAL_SIDECARS | epc.EPC_FLAG_HAS_WRAPPER_FUSION | epc.EPC_FLAG_HAS_SHA256,
            variant_count=1,
            io_count=2,
            blob_count=0,
            hw_config_id=self.hw_config_id,
            required_features=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(self._parse_rc(bad_wf_env, name="bad_wf.epc"), (epc.EPC_ERR_BAD_WRAPPER_FUSION, 0))

    # 7. Deterministic Mutation Fuzzing (>= 260 Corrupt + 200 Forged Deep-TLV under ASAN+UBSAN) ----

    def test_07_deterministic_mutation_fuzzing_asan_ubsan(self) -> None:
        rng = random.Random(0x3A2BF00D)
        seeds = (self.embedded_env, self.external_env)

        # Batch A: 260 mutated payloads (no forged body SHA-256/CRC32) -> 100% MUST be rejected.
        batch_a = bytearray()
        num_reject_cases = 260
        for idx in range(num_reject_cases):
            src = seeds[idx % len(seeds)]
            mut = bytearray(src)
            mode = idx % 5
            if mode == 0:
                # Single-bit flip anywhere in header or body.
                pos = rng.randrange(len(mut))
                mut[pos] ^= 1 << rng.randrange(8)
            elif mode == 1:
                # Multi-byte overwrite in body + header CRC repair only (body CRC/SHA still invalid).
                for _ in range(rng.randint(1, 4)):
                    pos = rng.randrange(epc.EPC_HEADER_BYTES, len(mut))
                    mut[pos] ^= rng.randint(1, 255)
                _recompute_header_crc(mut)
            elif mode == 2:
                # Header field corruption (bounds/flags/counts) + header CRC repair.
                hdr_pos = rng.choice(
                    [
                        epc.EPC_ENVELOPE_HEADER_OFF_FORMAT_VERSION,
                        epc.EPC_ENVELOPE_HEADER_OFF_HEADER_BYTES,
                        epc.EPC_ENVELOPE_HEADER_OFF_FLAGS,
                        epc.EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES,
                        epc.EPC_ENVELOPE_HEADER_OFF_BODY_BYTES,
                        epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT,
                        epc.EPC_ENVELOPE_HEADER_OFF_VARIANT_COUNT,
                        epc.EPC_ENVELOPE_HEADER_OFF_IO_COUNT,
                        epc.EPC_ENVELOPE_HEADER_OFF_BLOB_COUNT,
                        epc.EPC_ENVELOPE_HEADER_OFF_RESERVED0,
                    ]
                )
                mut[hdr_pos] ^= rng.randint(1, 255)
                _recompute_header_crc(mut)
            elif mode == 3:
                # Random truncation.
                cut = rng.randrange(len(mut))
                mut = mut[:cut]
            else:
                # Random extension or pure random garbage.
                if idx % 2 == 0:
                    mut.extend(bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 32))))
                else:
                    mut = bytearray(rng.getrandbits(8) for _ in range(rng.randint(0, 256)))

            if bytes(mut) == src:
                mut[0] ^= 0xFF

            batch_a.extend(struct.pack("<I", len(mut)))
            batch_a.extend(mut)

        batch_a_path = _WORK_DIR / "fuzz_260_reject.bin"
        batch_a_path.write_bytes(bytes(batch_a))
        out_a = self._run_probe("fuzz_batch", str(batch_a_path)).stdout.strip()
        self.assertEqual(
            out_a,
            f"total={num_reject_cases} rejected={num_reject_cases} accepted=0",
            f"Fuzz batch A did not cleanly reject all mutated inputs: {out_a!r}",
        )

        # Batch B: 200 deep inner-TLV structural mutations with forged body CRC32 + SHA-256 + header CRC32
        # to stress every TLV parser boundary against ASAN + UBSAN + LSAN.
        batch_b = bytearray()
        num_deep_cases = 200
        for idx in range(num_deep_cases):
            src = seeds[idx % len(seeds)]
            mut = bytearray(src)
            for _ in range(rng.randint(1, 3)):
                pos = rng.randrange(epc.EPC_HEADER_BYTES, len(mut))
                mut[pos] ^= rng.randint(1, 255)
            _recompute_body_and_header_integrity(mut)
            batch_b.extend(struct.pack("<I", len(mut)))
            batch_b.extend(mut)

        batch_b_path = _WORK_DIR / "fuzz_200_deep_tlv.bin"
        batch_b_path.write_bytes(bytes(batch_b))
        out_b = self._run_probe("fuzz_batch", str(batch_b_path)).stdout.strip()
        parts_b = dict(tok.split("=", 1) for tok in out_b.split())
        self.assertEqual(int(parts_b["total"]), num_deep_cases)
        # Every forged deep mutation runs with 0 ASAN/UBSAN/LSAN crashes and rejects structural corruptions.
        self.assertGreater(int(parts_b["rejected"]), num_deep_cases // 2, f"Unexpectedly few deep rejections: {out_b!r}")

    # 8. Formal Stage 3B SDK Gate Decision Record Verification -------------------------------------

    def test_08_stage3b_sdk_gate_decision_record(self) -> None:
        self.assertTrue(_STAGE3B_DECISION_PATH.is_file(), f"Missing {_STAGE3B_DECISION_PATH}")
        raw_text = _STAGE3B_DECISION_PATH.read_text(encoding="utf-8")
        doc = json.loads(raw_text)

        self.assertEqual(doc["stage"], "stage3b")
        self.assertEqual(doc["required_min_ort_version"], "1.23.0")
        self.assertIs(doc["uncompilable_skeleton_written"], False)
        self.assertIsInstance(doc["claims_3b_verified"], bool)

        status = doc["status"]
        self.assertIn(status, ("BLOCKED/DEFERRED", "UNBLOCKED"))

        if status == "BLOCKED/DEFERRED":
            self.assertIs(doc["sdk_gate_satisfied"], False)
            self.assertIs(doc["claims_3b_verified"], False)

            c_probe = doc["host_c_sdk_probe"]
            self.assertEqual(c_probe["ort_api_version"], 21)
            self.assertIs(c_probe["onnxruntime_ep_c_api_h_present"], False)
            for sym in ("OrtEpFactory", "CreateEpFactories", "OrtEp", "OrtDataTransferImpl"):
                self.assertEqual(c_probe["symbol_probe_results"][sym], "MISSING")

            py_probe = doc["python_ort_wheel_probe"]
            self.assertIs(py_probe["has_c_headers"], False)
        else:
            # Post-3B UNBLOCKED record: strict schema & compile-probe validation.
            self.assertIs(doc["sdk_gate_satisfied"], True)
            self.assertGreaterEqual(int(doc["ort_api_version"]), 23)
            self.assertEqual(int(doc["compile_probe_rc"]), 0)

            c_probe = doc.get("provisioned_c_sdk_probe") or doc.get("host_c_sdk_probe")
            self.assertIsInstance(c_probe, dict, "UNBLOCKED record must include C SDK probe details")
            self.assertGreaterEqual(int(c_probe["ort_api_version"]), 23)
            self.assertIs(c_probe["onnxruntime_c_api_h_present"], True)
            self.assertIs(c_probe["onnxruntime_ep_c_api_h_present"], True)
            self.assertEqual(int(c_probe["compile_probe_rc"]), 0)
            for sym in (
                "OrtEpFactory",
                "CreateEpFactories",
                "ReleaseEpFactory",
                "OrtEp",
                "OrtDataTransferImpl",
            ):
                self.assertEqual(c_probe["symbol_probe_results"][sym], "VERIFIED")

            py_probe = doc["python_ort_wheel_probe"]
            self.assertIs(py_probe["has_plugin_ep_python_apis"], True)
            for api_name in (
                "register_execution_provider_library",
                "get_ep_devices",
                "SessionOptions.add_provider_for_devices",
            ):
                self.assertIn(api_name, py_probe["plugin_ep_apis"])

        # Zero hardcoded absolute filesystem paths in the JSON record.
        from litenpu.tools import check_layers
        abs_findings = check_layers.find_absolute_paths_in_text(raw_text, "sdk_gate_decision.json")
        self.assertEqual(abs_findings, [], f"Hardcoded absolute paths found in sdk_gate_decision.json: {abs_findings}")

    # 9. Slice-by-8 CRC32 & Stateless HW SHA-256 Parity, Zero Globals & ISA Confinement -----------

    def test_09_slice_by_8_crc32_and_shani_sha256_parity_and_confinement(self) -> None:
        import ctypes
        import platform

        obj_hw = _WORK_DIR / "epc_opt_hw.o"
        obj_sw = _WORK_DIR / "epc_opt_sw.o"
        so_hw = _WORK_DIR / "libepc_opt_hw.so"
        so_sw = _WORK_DIR / "libepc_opt_sw.so"

        base_flags = [
            self.gcc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O2",
            f"-I{_REPO_ROOT / 'driver' / 'include'}",
        ]
        for out_obj, extra in ((obj_hw, []), (obj_sw, ["-DEPC_DISABLE_HW_SHA256=1"])):
            c = subprocess.run(
                [*base_flags, *extra, "-c", str(_EPC_SRC), "-o", str(out_obj)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(c.returncode, 0, f"Compile failed ({out_obj.name}):\n{c.stderr}")

        # Verify ZERO mutable global symbols (.bss / .data / common) in the compiled object.
        nm_bin = shutil.which("nm")
        if nm_bin:
            nm_out = subprocess.check_output([nm_bin, str(obj_hw)], text=True)
            mutable_syms = [
                ln for ln in nm_out.splitlines()
                if len(ln.split()) >= 2 and ln.split()[-2] in ("B", "b", "D", "d", "C", "c")
            ]
            self.assertEqual(mutable_syms, [], f"Mutable globals found in litenpu_ort_ep_context.o: {mutable_syms}")

        # On x86_64/i386, verify SHA-NI mnemonics are strictly confined to epc_sha256_compress_shani.
        objdump_bin = shutil.which("objdump")
        arch = platform.machine().lower()
        if objdump_bin and arch in ("x86_64", "amd64", "i386", "i686"):
            dis = subprocess.check_output([objdump_bin, "-dr", str(obj_hw)], text=True)
            cur_fn = None
            sha_fns: set[str] = set()
            sha_insns = 0
            for ln in dis.splitlines():
                if ln.endswith(">:"):
                    cur_fn = ln.split("<", 1)[1].split(">", 1)[0]
                elif "\t" in ln:
                    parts = ln.split("\t")
                    if len(parts) >= 3 and parts[2].strip():
                        mnem = parts[2].strip().split()[0]
                        if mnem.startswith("sha256"):
                            sha_fns.add(str(cur_fn))
                            sha_insns += 1
            self.assertGreater(sha_insns, 0, "Expected SHA-NI mnemonics in epc_sha256_compress_shani")
            self.assertEqual(
                sha_fns,
                {"epc_sha256_compress_shani"},
                f"SHA-NI mnemonics leaked outside target-attributed helper: {sha_fns}",
            )

        # Build HW and scalar DSOs and verify bit-exact parity across edge sizes + real v6 pkg.
        for out_so, extra in ((so_hw, []), (so_sw, ["-DEPC_DISABLE_HW_SHA256=1"])):
            c = subprocess.run(
                [*base_flags, "-shared", "-fPIC", *extra, str(_EPC_SRC), "-o", str(out_so)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(c.returncode, 0, f"DSO build failed ({out_so.name}):\n{c.stderr}")

        lib_hw = ctypes.CDLL(str(so_hw.resolve()))
        lib_sw = ctypes.CDLL(str(so_sw.resolve()))
        for lib in (lib_hw, lib_sw):
            lib.litenpu_epc_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.litenpu_epc_crc32.restype = ctypes.c_uint32
            lib.litenpu_epc_sha256.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            lib.litenpu_epc_sha256.restype = None

        rng = random.Random(20260919)
        test_payloads: list[tuple[str, bytes]] = [
            (f"sz_{sz}", bytes(rng.getrandbits(8) for _ in range(sz)))
            for sz in (0, 1, 7, 8, 9, 15, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 4097, 131072)
        ]
        test_payloads.append(("v6_pkg", self.v6_pkg))

        for label, payload in test_payloads:
            exp_crc = _crc32_u32(payload)
            exp_sha = hashlib.sha256(payload).digest()
            ptr = payload if len(payload) > 0 else None
            for tag, lib in (("hw", lib_hw), ("sw", lib_sw)):
                got_crc = int(lib.litenpu_epc_crc32(ptr, len(payload)))
                self.assertEqual(got_crc, exp_crc, f"{tag} CRC32 mismatch on {label}")
                out_buf = ctypes.create_string_buffer(32)
                lib.litenpu_epc_sha256(ptr, len(payload), out_buf)
                self.assertEqual(out_buf.raw, exp_sha, f"{tag} SHA-256 mismatch on {label}")

        # Verify tamper detection remains strictly enforced (header, body CRC/SHA, and blob).
        tamper_hdr = bytearray(self.embedded_env)
        tamper_hdr[12] ^= 0x01
        rc_h, valid_h = self._parse_rc(bytes(tamper_hdr), name="tamper_opt_hdr.epc")
        self.assertEqual(rc_h, epc.EPC_ERR_HEADER_CRC)
        self.assertEqual(valid_h, 0)

        tamper_body_sha = bytearray(self.embedded_env)
        tamper_body_sha[-1] ^= 0x01
        struct.pack_into(
            "<I",
            tamper_body_sha,
            epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_CRC32,
            _crc32_u32(bytes(tamper_body_sha[epc.EPC_HEADER_BYTES :])),
        )
        _recompute_header_crc(tamper_body_sha)
        rc_s, valid_s = self._parse_rc(bytes(tamper_body_sha), name="tamper_opt_sha.epc")
        self.assertEqual(rc_s, epc.EPC_ERR_PAYLOAD_SHA256)
        self.assertEqual(valid_s, 0)


if __name__ == "__main__":
    unittest.main()
