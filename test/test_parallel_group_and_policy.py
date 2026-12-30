#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1 tests for `spec/parallel_policy.json` and `litenpu_run_parallel_group()`.

Covers:
  * `spec/parallel_policy.json` schema validation, operator-registry validation
    (`compiler.operators.onnx_op_exists`), auto-rule detection (CNN / ViT / MLP
    / LLM), `litenpu_num_cores` board-constant resolution, `tile_n`-aligned
    channel slicing, and `LiteNPUSubgraph` attribute encoding.
  * Public C ABI `litenpu_run_parallel_group()` in `liblitenpu.so` executing
    heterogeneous distinct models across multiple NPU cores in one call with
    0-ULP `GoldenTileEmulator` parity, dual-core `per_core_completed` balance,
    and full negative/error-unwinding checks (`NULL`, `0 items`, duplicate `ctx`
    `LITENPU_ERR_BUSY`, cross-device `LITENPU_ERR_INVALID_ARG`, bad flags) on
    both `mock://2` and live RK-XCKU5P `npu://`.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from litenpu.adapters.parallel_policy import (
    MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
    MAX_PARALLEL_SHARDS_HARD_LIMIT,
    OUT_MAP_SLICE_AXIS,
    OUT_MAP_TUPLE_LEN,
    OUT_MAP_WHOLE,
    PARALLEL_MODE_TENSOR_SHARD,
    ShardOutputBinding,
    compute_balanced_channel_slices,
    encode_sharded_subgraph_attrs,
    inspect_onnx_model_signals,
    list_parallel_profile_choices,
    load_parallel_policy,
    resolve_hw_num_cores,
    resolve_parallel_profile,
    validate_parallel_policy,
)
from litenpu.common import (
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.llm_fixtures import (
    ensure_mock_ort_plugin_build,
    make_llm_policy_signal_model,
    resolve_live_hw_ort_env,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_qdq_gemm_onnx(
    m_rows: int,
    k_dim: int,
    n_dim: int,
    w_nk: np.ndarray,
    in_scale: float = 0.04,
    out_scale: float = 0.08,
    name: str = "gemm_m",
) -> onnx.ModelProto:
    w_max = float(np.max(np.abs(w_nk))) + 1e-6
    w_sc = np.float32(w_max / 127.0)
    w_q = np.clip(np.round(w_nk / w_sc), -127, 127).astype(np.int8)
    inits = [
        numpy_helper.from_array(np.array(in_scale, dtype=np.float32), "x_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "x_zp"),
        numpy_helper.from_array(w_q, "w_q"),
        numpy_helper.from_array(np.array(w_sc, dtype=np.float32), "w_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
        numpy_helper.from_array(np.array(out_scale, dtype=np.float32), "y_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "y_zp"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "x_sc", "x_zp"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "x_sc", "x_zp"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"]),
        helper.make_node("Gemm", ["x_dq", "w_dq"], ["y_mm"], transB=1),
        helper.make_node("QuantizeLinear", ["y_mm", "y_sc", "y_zp"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "y_sc", "y_zp"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m_rows, k_dim])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [m_rows, n_dim])],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


_PARALLEL_GROUP_PROBE_C = r"""
#include "litenpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_file_all(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    const char *uri;
    const char *pkg0_path;
    const char *pkg1_path;
    const char *in0_path;
    const char *in1_path;
    const char *ref0_path;
    const char *ref1_path;
    int check_cross_dev;
    size_t pkg0_len = 0, pkg1_len = 0;
    size_t in0_len = 0, in1_len = 0, ref0_len = 0, ref1_len = 0;
    uint8_t *pkg0 = NULL, *pkg1 = NULL;
    uint8_t *in0 = NULL, *in1 = NULL, *ref0 = NULL, *ref1 = NULL;
    uint8_t *out0 = NULL, *out1 = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *m0 = NULL, *m1 = NULL;
    litenpu_context_t *c0 = NULL, *c1 = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_io_info_t in0_info, in1_info, out0_info, out1_info;
    litenpu_tensor_view_t v_in0, v_in1, v_out0, v_out1;
    litenpu_parallel_item_t items[2];
    litenpu_device_stats_t st_before, st_after;
    litenpu_run_stats_t rstats;
    int rc;

    if (argc < 9) {
        fprintf(stderr, "usage: probe uri pkg0 pkg1 in0 in1 ref0 ref1 check_cross_dev\n");
        return 2;
    }
    uri = argv[1];
    pkg0_path = argv[2];
    pkg1_path = argv[3];
    in0_path = argv[4];
    in1_path = argv[5];
    ref0_path = argv[6];
    ref1_path = argv[7];
    check_cross_dev = atoi(argv[8]);

    pkg0 = read_file_all(pkg0_path, &pkg0_len);
    pkg1 = read_file_all(pkg1_path, &pkg1_len);
    in0  = read_file_all(in0_path, &in0_len);
    in1  = read_file_all(in1_path, &in1_len);
    ref0 = read_file_all(ref0_path, &ref0_len);
    ref1 = read_file_all(ref1_path, &ref1_len);
    if (!pkg0 || !pkg1 || !in0 || !in1 || !ref0 || !ref1) {
        fprintf(stderr, "failed reading fixture files\n");
        return 3;
    }

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || !dev) {
        fprintf(stderr, "open_uri failed: %d\n", rc);
        return 4;
    }
    if (litenpu_get_num_cores(dev) < 2u) {
        fprintf(stderr, "expected >= 2 cores, got %u\n", litenpu_get_num_cores(dev));
        litenpu_close(dev);
        return 5;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    rc = litenpu_model_load_buffer(dev, pkg0, pkg0_len, &mcfg, &m0);
    if (rc != LITENPU_OK) { fprintf(stderr, "load m0 failed: %d\n", rc); return 6; }
    rc = litenpu_model_load_buffer(dev, pkg1, pkg1_len, &mcfg, &m1);
    if (rc != LITENPU_OK) { fprintf(stderr, "load m1 failed: %d\n", rc); return 7; }

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    if (check_cross_dev) {
        ccfg.preferred_core = 0u;
    }
    rc = litenpu_model_create_context(m0, &ccfg, &c0);
    if (rc != LITENPU_OK) { fprintf(stderr, "create c0 failed: %d\n", rc); return 8; }
    if (check_cross_dev) {
        ccfg.preferred_core = 1u;
    }
    rc = litenpu_model_create_context(m1, &ccfg, &c1);
    if (rc != LITENPU_OK) { fprintf(stderr, "create c1 failed: %d\n", rc); return 9; }
    ccfg.preferred_core = LITENPU_CORE_ANY;

    if (litenpu_model_get_input_info(m0, 0u, &in0_info) != LITENPU_OK ||
        litenpu_model_get_input_info(m1, 0u, &in1_info) != LITENPU_OK ||
        litenpu_model_get_output_info(m0, 0u, &out0_info) != LITENPU_OK ||
        litenpu_model_get_output_info(m1, 0u, &out1_info) != LITENPU_OK) {
        fprintf(stderr, "get_io_info failed\n");
        return 10;
    }
    out0 = (uint8_t *)calloc(1u, ref0_len);
    out1 = (uint8_t *)calloc(1u, ref1_len);
    if (!out0 || !out1) { fprintf(stderr, "oom\n"); return 11; }

    litenpu_tensor_view_init(&v_in0);
    v_in0.data = in0; v_in0.dtype = in0_info.dtype; v_in0.layout = LITENPU_IO_LAYOUT_RAW;
    v_in0.ndim = in0_info.ndim;
    for (uint32_t d = 0; d < in0_info.ndim; ++d) v_in0.shape[d] = in0_info.shape[d];

    litenpu_tensor_view_init(&v_in1);
    v_in1.data = in1; v_in1.dtype = in1_info.dtype; v_in1.layout = LITENPU_IO_LAYOUT_RAW;
    v_in1.ndim = in1_info.ndim;
    for (uint32_t d = 0; d < in1_info.ndim; ++d) v_in1.shape[d] = in1_info.shape[d];

    litenpu_tensor_view_init(&v_out0);
    v_out0.data = out0; v_out0.dtype = out0_info.dtype; v_out0.layout = LITENPU_IO_LAYOUT_RAW;
    v_out0.ndim = out0_info.ndim;
    for (uint32_t d = 0; d < out0_info.ndim; ++d) v_out0.shape[d] = out0_info.shape[d];

    litenpu_tensor_view_init(&v_out1);
    v_out1.data = out1; v_out1.dtype = out1_info.dtype; v_out1.layout = LITENPU_IO_LAYOUT_RAW;
    v_out1.ndim = out1_info.ndim;
    for (uint32_t d = 0; d < out1_info.ndim; ++d) v_out1.shape[d] = out1_info.shape[d];

    items[0].ctx = c0; items[0].inputs = &v_in0; items[0].num_in = 1u; items[0].outputs = &v_out0; items[0].num_out = 1u;
    items[1].ctx = c1; items[1].inputs = &v_in1; items[1].num_in = 1u; items[1].outputs = &v_out1; items[1].num_out = 1u;

    /* 1. Negative validation & unwinding checks */
    if (litenpu_run_parallel_group(NULL, 2u, 0u, NULL) != LITENPU_ERR_NULL_PTR) {
        fprintf(stderr, "expected NULL_PTR for NULL items\n"); return 20;
    }
    if (litenpu_run_parallel_group(items, 0u, 0u, NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "expected INVALID_ARG for 0 items\n"); return 21;
    }
    if (litenpu_run_parallel_group(items, 2u, (1u << 6), NULL) != LITENPU_ERR_INVALID_ARG) {
        fprintf(stderr, "expected INVALID_ARG for unknown flag\n"); return 22;
    }
    if (litenpu_run_parallel_group(items, 2u, LITENPU_BATCH_FLAG_SPREAD, NULL) != LITENPU_ERR_UNSUPPORTED_OP) {
        fprintf(stderr, "expected UNSUPPORTED_OP for removed SPREAD flag\n"); return 23;
    }
    {
        litenpu_parallel_item_t dup[2] = { items[0], items[0] };
        if (litenpu_run_parallel_group(dup, 2u, 0u, NULL) != LITENPU_ERR_BUSY) {
            fprintf(stderr, "expected BUSY for duplicate ctx in group\n"); return 24;
        }
    }
    /* Cross-chunk (>8 items) duplicate context must also fail up-front with BUSY. */
    {
        litenpu_context_t *extra[7];
        litenpu_parallel_item_t big[9];
        uint32_t e;
        memset(extra, 0, sizeof(extra));
        big[0] = items[0];
        big[1] = items[1];
        for (e = 0u; e < 7u; ++e) {
            if (litenpu_model_create_context(m0, &ccfg, &extra[e]) != LITENPU_OK) {
                fprintf(stderr, "create extra ctx %u failed\n", e); return 28;
            }
            big[2u + e] = items[0];
            big[2u + e].ctx = extra[e];
        }
        big[8].ctx = items[0].ctx; /* duplicate across chunk boundary (0 and 8) */
        if (litenpu_run_parallel_group(big, 9u, 0u, NULL) != LITENPU_ERR_BUSY) {
            fprintf(stderr, "expected BUSY for cross-chunk duplicate ctx\n"); return 29;
        }
        for (e = 0u; e < 7u; ++e) {
            litenpu_context_destroy(extra[e]);
        }
    }
    /* Reject FORCE_CPU context override when model omitted slot[3] under FALLBACK_DISABLED. */
    {
        litenpu_context_cfg_t fcfg;
        litenpu_context_t *fc = NULL;
        litenpu_context_cfg_init_default(&fcfg);
        fcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
        rc = litenpu_model_create_context(m0, &fcfg, &fc);
        if (rc != LITENPU_ERR_INVALID_ARG || fc != NULL) {
            fprintf(stderr, "expected INVALID_ARG for FORCE_CPU override on omitted-slot3 model, got %d\n", rc);
            if (fc != NULL) litenpu_context_destroy(fc);
            return 35;
        }
    }
    if (check_cross_dev) {
        litenpu_device_t *dev2 = NULL;
        litenpu_model_t *m2 = NULL;
        litenpu_context_t *c2 = NULL;
        litenpu_parallel_item_t xdev[2];
        if (litenpu_open_uri(uri, NULL, &dev2) != LITENPU_OK) {
            fprintf(stderr, "open dev2 failed\n"); return 25;
        }
        if (litenpu_model_load_buffer(dev2, pkg1, pkg1_len, &mcfg, &m2) != LITENPU_OK ||
            litenpu_model_create_context(m2, &ccfg, &c2) != LITENPU_OK) {
            fprintf(stderr, "create c2 on dev2 failed\n"); return 26;
        }
        xdev[0] = items[0];
        xdev[1] = items[1];
        xdev[1].ctx = c2;
        if (litenpu_run_parallel_group(xdev, 2u, 0u, NULL) != LITENPU_ERR_INVALID_ARG) {
            fprintf(stderr, "expected INVALID_ARG for cross-device contexts\n"); return 27;
        }
        litenpu_context_destroy(c2);
        litenpu_model_destroy(m2);
        litenpu_close(dev2);
    }

    /* 2. Positive heterogeneous parallel execution + dual-core telemetry + 0-ULP check */
    memset(&st_before, 0, sizeof(st_before));
    memset(&st_after, 0, sizeof(st_after));
    memset(&rstats, 0, sizeof(rstats));
    (void)litenpu_get_device_stats(dev, &st_before);

    rc = litenpu_run_parallel_group(items, 2u, 0u, &rstats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "litenpu_run_parallel_group failed: %d (c0=%s c1=%s)\n",
                rc, litenpu_context_last_error(c0), litenpu_context_last_error(c1));
        return 30;
    }
    (void)litenpu_get_device_stats(dev, &st_after);

    if (memcmp(out0, ref0, ref0_len) != 0) {
        fprintf(stderr, "out0 0-ULP mismatch!\n"); return 31;
    }
    if (memcmp(out1, ref1, ref1_len) != 0) {
        fprintf(stderr, "out1 0-ULP mismatch!\n"); return 32;
    }
    {
        uint64_t dc0 = st_after.per_core_completed[0] - st_before.per_core_completed[0];
        uint64_t dc1 = st_after.per_core_completed[1] - st_before.per_core_completed[1];
        uint64_t df  = st_after.failed_jobs - st_before.failed_jobs;
        if (df != 0ULL) {
            fprintf(stderr, "unexpected failed_jobs=%llu\n", (unsigned long long)df);
            return 33;
        }
        if (dc0 < 1ULL || dc1 < 1ULL) {
            fprintf(stderr, "expected both cores active, got delta=[%llu, %llu]\n",
                    (unsigned long long)dc0, (unsigned long long)dc1);
            return 34;
        }
        printf("PARALLEL_GROUP_OK cores=[%llu,%llu] hw_cycles=%llu elapsed_us=%llu\n",
               (unsigned long long)dc0, (unsigned long long)dc1,
               (unsigned long long)rstats.hw_cycles,
               (unsigned long long)rstats.elapsed_us);
    }

    litenpu_context_destroy(c0);
    litenpu_context_destroy(c1);
    litenpu_model_destroy(m0);
    litenpu_model_destroy(m1);
    litenpu_close(dev);
    free(out0); free(out1);
    free(pkg0); free(pkg1);
    free(in0); free(in1);
    free(ref0); free(ref1);
    return 0;
}
"""


class TestParallelGroupAndPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = Path(get_build_dir()) / "test_parallel_group_and_policy"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.has_gcc = shutil.which("gcc") is not None and shutil.which("make") is not None
        cls.mock_dir = ensure_mock_ort_plugin_build() if cls.has_gcc else (cls.work / "driver_mock")

    def test_policy_schema_validation_and_tamper_negatives(self) -> None:
        pol = load_parallel_policy()
        self.assertEqual(pol["schema_version"], 1)
        for name in ("serial", "cnn_vision", "vit_encoder", "mlp_dense", "llm_decoder"):
            self.assertIn(name, pol["profiles"])

        bad_ver = deepcopy(pol)
        bad_ver["schema_version"] = 99
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_ver)

        bad_op = deepcopy(pol)
        bad_op["profiles"]["cnn_vision"]["tensor_shard"]["allowed_ops"].append("NotARealOnnxOp")
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_op)

        bad_shards = deepcopy(pol)
        bad_shards["global_limits"]["max_parallel_shards"] = 99
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_shards)

        # Unknown/unconsumed keys must fail schema validation (preventing dead knobs).
        bad_knob = deepcopy(pol)
        bad_knob["profiles"]["cnn_vision"]["multi_stream_slots"] = 4
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_knob)

        # `auto_rules` and `auto_rules[].when` keys & bool types must be strictly validated.
        bad_rule_key = deepcopy(pol)
        bad_rule_key["auto_rules"][0]["unexpected_field"] = 1
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_rule_key)

        bad_when_key = deepcopy(pol)
        bad_when_key["auto_rules"][0]["when"] = {"has_kv_cache": True}
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_when_key)

        bad_when_type = deepcopy(pol)
        bad_when_type["auto_rules"][0]["when"] = {"has_kv_cache_io": "yes"}
        with self.assertRaises(ValueError):
            validate_parallel_policy(bad_when_type)

        # Single-source wire-protocol parity between Python policy/adapter and C header.
        hdr_text = (_REPO_ROOT / "adapters" / "onnxruntime" / "litenpu_ort_custom_op.h").read_text(encoding="utf-8")
        expected_macros = {
            "LITENPU_ORT_MAX_SHARDS": MAX_PARALLEL_SHARDS_HARD_LIMIT,
            "LITENPU_ORT_MAX_BATCH_ITEMS": MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
            "LITENPU_ORT_OUT_MAP_WHOLE": OUT_MAP_WHOLE,
            "LITENPU_ORT_OUT_MAP_SLICE_AXIS": OUT_MAP_SLICE_AXIS,
            "LITENPU_ORT_OUT_MAP_TUPLE_LEN": OUT_MAP_TUPLE_LEN,
        }
        for macro, expected_val in expected_macros.items():
            m = re.search(rf"#define\s+{macro}\s+(\d+)u?\b", hdr_text)
            self.assertIsNotNone(m, f"missing macro {macro} in litenpu_ort_custom_op.h")
            assert m is not None
            self.assertEqual(int(m.group(1)), int(expected_val), f"{macro} drift vs Python")
        self.assertIn(f'#define LITENPU_ORT_OP_DOMAIN "{LITENPU_CUSTOM_OP_DOMAIN}"', hdr_text)
        self.assertIn(f'#define LITENPU_ORT_OP_NAME   "{LITENPU_CUSTOM_OP_NAME}"', hdr_text)
        self.assertEqual(
            set(list_parallel_profile_choices()),
            {"auto", *pol["profiles"].keys()},
        )

    def test_custom_policy_path_target_cores_honored_by_partitioner(self) -> None:
        """Regression test: custom policy_path target_cores=2 must not be shadowed by default policy."""
        pol = load_parallel_policy()
        custom = deepcopy(pol)
        custom["target_cores"] = 2
        custom["profiles"]["mlp_dense"]["tensor_shard"]["min_out_channels"] = 64
        custom["profiles"]["mlp_dense"]["tensor_shard"]["min_macs"] = 1024
        custom_path = self.work / "custom_policy_tc2.json"
        custom_path.write_text(json.dumps(custom, indent=2), encoding="utf-8")

        hw_cfg = HardwareConfig(
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
            dma_bus_width=128, onchip_arena_bytes=65536, features=HWFeature.FULL,
        )
        # HardwareConfig.num_engines (1 or 4) must NEVER be misread as SoC core count.
        self.assertEqual(resolve_hw_num_cores(hw_cfg, policy_path=custom_path), 2)
        self.assertEqual(resolve_hw_num_cores(hw_cfg), 1)

        rng = np.random.default_rng(31337)
        w = rng.normal(0.0, 0.15, size=(128, 64)).astype(np.float32)
        model = _build_qdq_gemm_onnx(1, 64, 128, w, name="tc2_gemm")
        part = partition_onnx_for_litenpu(
            model,
            hw_config=hw_cfg,
            fallback_policy="disabled",
            parallel_profile="auto",
            num_cores=None,
            hw_dir=None,
            policy_path=custom_path,
        )
        diag_raw = next(mp.value for mp in part.metadata_props if mp.key == "litenpu.partition.diagnostics")
        diag = json.loads(diag_raw)
        self.assertEqual(diag["target_cores"], 2)
        self.assertEqual(diag["subgraphs"][0]["parallel_mode"], "tensor_shard")
        self.assertEqual(diag["subgraphs"][0]["num_shards"], 2)

        # Custom `default_profile: "serial"` must be honored when parallel_profile is omitted (None).
        custom_ser = deepcopy(custom)
        custom_ser["default_profile"] = "serial"
        custom_ser_path = self.work / "custom_policy_default_serial.json"
        custom_ser_path.write_text(json.dumps(custom_ser, indent=2), encoding="utf-8")
        part_ser = partition_onnx_for_litenpu(
            model,
            hw_config=hw_cfg,
            fallback_policy="disabled",
            num_cores=None,
            hw_dir=None,
            policy_path=custom_ser_path,
        )
        diag_ser = json.loads(
            next(mp.value for mp in part_ser.metadata_props if mp.key == "litenpu.partition.diagnostics")
        )
        self.assertEqual(diag_ser["parallel_profile"], "serial")
        self.assertEqual(diag_ser["subgraphs"][0]["parallel_mode"], "none")
        self.assertEqual(diag_ser["subgraphs"][0]["num_shards"], 1)

        sig_model = make_llm_policy_signal_model()
        self.assertEqual(
            resolve_parallel_profile(None, model=sig_model, hw_config=hw_cfg, policy_path=custom_ser_path).name,
            "serial",
        )
        self.assertEqual(
            resolve_parallel_profile(None, model=sig_model, hw_config=hw_cfg, policy_path=custom_path).name,
            "llm_decoder",
        )

    def test_policy_auto_matching_cores_and_channel_slicing(self) -> None:
        hw_ku5p = HardwareConfig(tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16, features=HWFeature.FULL)

        # 1. LLM KV-cache model -> llm_decoder
        g_llm = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "llm",
            [
                helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 8]),
                helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, [1, 2, 0, 32]),
            ],
            [
                helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8, 256]),
                helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, [1, 2, 8, 32]),
            ],
        )
        p_llm = resolve_parallel_profile("auto", model=helper.make_model(g_llm), hw_config=hw_ku5p, num_cores=2)
        self.assertEqual(p_llm.name, "llm_decoder")
        self.assertTrue(p_llm.tensor_shard_enabled)
        self.assertEqual(p_llm.tensor_shard_max_shards, 2)
        self.assertEqual(p_llm.tile_n, 32)

        # 2. ViT 3D token activation model (no Conv, no KV-cache) -> vit_encoder
        g_vit = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "vit",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 197, 256])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 197, 256])],
        )
        p_vit = resolve_parallel_profile("auto", model=helper.make_model(g_vit), hw_config=hw_ku5p, num_cores=2)
        self.assertEqual(p_vit.name, "vit_encoder")
        self.assertTrue(p_vit.row_strip_enabled)
        self.assertTrue(p_vit.row_strip_batch_across_cores)

        # 3. CNN model -> cnn_vision
        g_cnn = helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["y"])],
            "cnn",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 32, 8, 8])],
        )
        p_cnn = resolve_parallel_profile("auto", model=helper.make_model(g_cnn), hw_config=hw_ku5p, num_cores=2)
        self.assertEqual(p_cnn.name, "cnn_vision")
        self.assertTrue(p_cnn.batch_split_enabled)
        self.assertTrue(p_cnn.dag_branch_enabled)
        self.assertEqual(p_cnn.dag_branch_max_branches, 2)

        # 4. Serial profile disables all multi-core modes even when num_cores=4
        p_ser = resolve_parallel_profile("serial", model=helper.make_model(g_llm), hw_config=hw_ku5p, num_cores=4)
        self.assertFalse(p_ser.batch_split_enabled)
        self.assertFalse(p_ser.row_strip_enabled)
        self.assertFalse(p_ser.dag_branch_enabled)
        self.assertFalse(p_ser.tensor_shard_enabled)

        # 5. Balanced channel slicing aligned to tile_n
        self.assertEqual(compute_balanced_channel_slices(576, 2, 32), [(0, 288), (288, 576)])
        self.assertEqual(compute_balanced_channel_slices(896, 2, 32), [(0, 448), (448, 896)])
        self.assertEqual(compute_balanced_channel_slices(160, 3, 32), [(0, 64), (64, 128), (128, 160)])
        self.assertEqual(compute_balanced_channel_slices(32, 2, 32), [(0, 32)])
        self.assertEqual(compute_balanced_channel_slices(48, 2, 32), [(0, 48)])

        # 6. Board constant core resolution on real XCKU5P hw_dir when present
        hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
        if hw_dir and (Path(hw_dir) / "csr.csv").is_file():
            self.assertEqual(resolve_hw_num_cores(hw_ku5p, hw_dir=hw_dir), 2)

        # 7. Sharded attribute encoding
        attrs = encode_sharded_subgraph_attrs(
            PARALLEL_MODE_TENSOR_SHARD,
            shard_input_indices=[[0], [0]],
            shard_output_bindings=[
                [ShardOutputBinding(0, OUT_MAP_SLICE_AXIS, -1, 0, 288)],
                [ShardOutputBinding(0, OUT_MAP_SLICE_AXIS, -1, 288, 288), ShardOutputBinding(1, OUT_MAP_WHOLE)],
            ],
        )
        self.assertEqual(attrs["num_shards"], 2)
        self.assertEqual(attrs["shard_in_offsets"], [0, 1, 2])
        self.assertEqual(attrs["shard_out_offsets"], [0, 1, 3])
        self.assertEqual(len(attrs["shard_out_map"]), 15)

    def test_policy_auto_matching_hybrid_ssm_and_causal_lm_preserves_other_profiles(self) -> None:
        hw_ku5p = HardwareConfig(tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16, features=HWFeature.FULL)

        # 1. Hybrid/recurrent/SSM state IO pairs -> has_kv_cache_io=True -> llm_decoder
        for label, past_name, present_name in (
            ("conv_state", "past_conv.0", "present_conv.0"),
            ("recurrent_state", "past_recurrent.0", "present_recurrent.0"),
            ("generic_state", "past_state.0", "present_state.0"),
            ("matching_past_present_pair", "past_h.0", "present_h.0"),
        ):
            with self.subTest(case=label):
                g_ssm = helper.make_graph(
                    [helper.make_node("MatMul", ["inputs_embeds", "w"], ["logits"])],
                    f"ssm_{label}",
                    [
                        helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, [1, 8, 64]),
                        helper.make_tensor_value_info(past_name, TensorProto.FLOAT, [1, 64, 4]),
                    ],
                    [
                        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8, 256]),
                        helper.make_tensor_value_info(present_name, TensorProto.FLOAT, [1, 64, 4]),
                    ],
                )
                m_ssm = helper.make_model(g_ssm)
                sig = inspect_onnx_model_signals(m_ssm)
                self.assertTrue(sig["has_kv_cache_io"])
                prof = resolve_parallel_profile("auto", model=m_ssm, hw_config=hw_ku5p, num_cores=2)
                self.assertEqual(prof.name, "llm_decoder")

        # 2. Causal LM without KV-cache (input_ids + logits) -> has_kv_cache_io=True -> llm_decoder
        g_causal = helper.make_graph(
            [helper.make_node("MatMul", ["h", "w"], ["logits"])],
            "causal_lm_no_kv",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 16])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 16, 256])],
        )
        m_causal = helper.make_model(g_causal)
        sig_causal = inspect_onnx_model_signals(m_causal)
        self.assertTrue(sig_causal["has_kv_cache_io"])
        self.assertEqual(
            resolve_parallel_profile("auto", model=m_causal, hw_config=hw_ku5p, num_cores=2).name,
            "llm_decoder",
        )

        # 3. Non-LLM profiles (g_vit, g_cnn, mlp_dense) remain unaffected, even with `logits` output
        #    or non-boundary names like `pastel_in`/`presenter_out`.
        g_vit_logits = helper.make_graph(
            [helper.make_node("MatMul", ["pastel_in", "w"], ["logits"])],
            "vit_cls",
            [helper.make_tensor_value_info("pastel_in", TensorProto.FLOAT, [1, 197, 256])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1000])],
        )
        m_vit_logits = helper.make_model(g_vit_logits)
        self.assertFalse(inspect_onnx_model_signals(m_vit_logits)["has_kv_cache_io"])
        self.assertEqual(
            resolve_parallel_profile("auto", model=m_vit_logits, hw_config=hw_ku5p, num_cores=2).name,
            "vit_encoder",
        )

        g_cnn_logits = helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["logits"])],
            "cnn_cls",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 32, 8, 8])],
        )
        m_cnn_logits = helper.make_model(g_cnn_logits)
        self.assertFalse(inspect_onnx_model_signals(m_cnn_logits)["has_kv_cache_io"])
        self.assertEqual(
            resolve_parallel_profile("auto", model=m_cnn_logits, hw_config=hw_ku5p, num_cores=2).name,
            "cnn_vision",
        )

        g_mlp = helper.make_graph(
            [helper.make_node("Gemm", ["x", "w"], ["logits"])],
            "mlp_cls",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 128])],
        )
        m_mlp = helper.make_model(g_mlp)
        self.assertFalse(inspect_onnx_model_signals(m_mlp)["has_kv_cache_io"])
        self.assertEqual(
            resolve_parallel_profile("auto", model=m_mlp, hw_config=hw_ku5p, num_cores=2).name,
            "mlp_dense",
        )

    def _run_c_parallel_group_probe(
        self,
        hw_cfg: HardwareConfig,
        lib_dir: Path,
        uri: str,
        tag: str,
        *,
        check_cross_dev: bool,
    ) -> None:
        if not self.has_gcc:
            self.skipTest("gcc/make unavailable")
        sub = self.work / tag
        sub.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(4242)
        m_rows, k_dim = 32, 128
        w0 = rng.normal(0.0, 0.15, size=(128, k_dim)).astype(np.float32)
        w1 = rng.normal(0.0, 0.15, size=(256, k_dim)).astype(np.float32)
        pkg0 = pb.compile_onnx_to_v6_package(
            _build_qdq_gemm_onnx(m_rows, k_dim, 128, w0, name="g0"),
            hw_config=hw_cfg,
            output_pkg_path=str(sub / "m0.pkg.bin"),
        )
        pkg1 = pb.compile_onnx_to_v6_package(
            _build_qdq_gemm_onnx(m_rows, k_dim, 256, w1, name="g1"),
            hw_config=hw_cfg,
            output_pkg_path=str(sub / "m1.pkg.bin"),
        )
        x0 = rng.integers(-100, 100, size=(m_rows, k_dim), dtype=np.int8)
        x1 = rng.integers(-100, 100, size=(m_rows, k_dim), dtype=np.int8)
        ref0 = list(GoldenTileEmulator(pkg0.pkg_bytes, hw_config=hw_cfg).run_multi([x0]).values())[0]
        ref1 = list(GoldenTileEmulator(pkg1.pkg_bytes, hw_config=hw_cfg).run_multi([x1]).values())[0]

        (sub / "in0.bin").write_bytes(np.ascontiguousarray(x0).tobytes())
        (sub / "in1.bin").write_bytes(np.ascontiguousarray(x1).tobytes())
        (sub / "ref0.bin").write_bytes(np.ascontiguousarray(ref0).tobytes())
        (sub / "ref1.bin").write_bytes(np.ascontiguousarray(ref1).tobytes())

        probe_c = sub / "probe.c"
        probe_bin = sub / "probe"
        probe_c.write_text(_PARALLEL_GROUP_PROBE_C, encoding="utf-8")
        cc = subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{get_driver_include_dir()}",
                str(probe_c),
                f"-L{lib_dir}",
                f"-Wl,-rpath,{lib_dir}",
                "-llitenpu",
                "-lpthread",
                "-lm",
                "-o",
                str(probe_bin),
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(cc.returncode, 0, f"probe compile failed:\n{cc.stdout}\n{cc.stderr}")

        run = subprocess.run(
            [
                str(probe_bin),
                uri,
                str(sub / "m0.pkg.bin"),
                str(sub / "m1.pkg.bin"),
                str(sub / "in0.bin"),
                str(sub / "in1.bin"),
                str(sub / "ref0.bin"),
                str(sub / "ref1.bin"),
                "1" if check_cross_dev else "0",
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(run.returncode, 0, f"probe ({tag}) failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")
        self.assertIn("PARALLEL_GROUP_OK", run.stdout)

    def test_run_parallel_group_mock(self) -> None:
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
        self._run_c_parallel_group_probe(
            hw_cfg,
            self.mock_dir,
            "mock://2?features=15&onchip_kb=64",
            "mock_2core",
            check_cross_dev=True,
        )

    def test_run_parallel_group_non_kernel_timeout_preserves_single_flight(self) -> None:
        """Deterministic non-kernel timeout probe: in-flight ring job preserves BUSY until retired."""
        if not self.has_gcc:
            self.skipTest("gcc/make unavailable")
        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=0,
            features=HWFeature.FULL,
        )
        sub = self.work / "mock_timeout"
        sub.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7711)
        m_rows, k_dim = 16, 64
        w0 = rng.normal(0.0, 0.15, size=(64, k_dim)).astype(np.float32)
        w1 = rng.normal(0.0, 0.15, size=(64, k_dim)).astype(np.float32)
        pb.compile_onnx_to_v6_package(
            _build_qdq_gemm_onnx(m_rows, k_dim, 64, w0, name="t0"),
            hw_config=hw_cfg,
            output_pkg_path=str(sub / "m0.pkg.bin"),
        )
        pb.compile_onnx_to_v6_package(
            _build_qdq_gemm_onnx(m_rows, k_dim, 64, w1, name="t1"),
            hw_config=hw_cfg,
            output_pkg_path=str(sub / "m1.pkg.bin"),
        )
        x0 = rng.integers(-64, 64, size=(m_rows, k_dim), dtype=np.int8)
        (sub / "in0.bin").write_bytes(np.ascontiguousarray(x0).tobytes())

        probe_c_src = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu_internal.h"
#include "litenpu_session.h"

static const litenpu_backend_ops_t *g_inner = NULL;

typedef struct {
    void    *inner;
    uint32_t hold_mask;
    uint32_t hold_rptr[2];
    uint32_t hold_seq[2];
    uint32_t held_wptr[2];
    int      has_held_wptr[2];
    uint32_t fake_perf[2];
    uint64_t fake_us;
} wrap_t;

static uint32_t w_num_cores(void *b) { return g_inner->get_num_cores(((wrap_t *)b)->inner); }
static int w_topo(void *b, uint32_t c, litenpu_core_caps_t *o) { return g_inner->get_core_topology(((wrap_t *)b)->inner, c, o); }
static uint32_t w_rd32(void *b, uint32_t c, uint32_t off) {
    wrap_t *w = (wrap_t *)b;
    if (c < 2u && (w->hold_mask & (1u << c)) != 0u) {
        if (off == LITENPU_REG_CMDQ_RPTR) return w->hold_rptr[c];
        if (off == LITENPU_REG_CMDQ_COMPLETED_SEQ) return w->hold_seq[c];
        if (off == LITENPU_REG_PERF_CYCLES) { w->fake_perf[c] += 10u; return w->fake_perf[c]; }
        if (off == LITENPU_REG_STATUS) return LITENPU_STATUS_BUSY;
        if (off == LITENPU_REG_CMDQ_STATUS) return LITENPU_CMDQ_STATUS_BUSY;
    }
    return g_inner->reg_read32(w->inner, c, off);
}
static void w_wr32(void *b, uint32_t c, uint32_t off, uint32_t v) {
    wrap_t *w = (wrap_t *)b;
    if (c < 2u && ((off == LITENPU_REG_CTRL && (v & LITENPU_CTRL_SOFT_RESET) != 0u) ||
                   (off == LITENPU_REG_CMDQ_CTRL && v != 0u))) {
        w->hold_mask &= ~(1u << c);
        w->has_held_wptr[c] = 0;
    }
    if (c < 2u && off == LITENPU_REG_CMDQ_WPTR && (w->hold_mask & (1u << c)) != 0u) {
        w->held_wptr[c] = v;
        w->has_held_wptr[c] = 1;
        return;
    }
    g_inner->reg_write32(w->inner, c, off, v);
}
static int w_alloc(void *b, uint64_t sz, uint64_t al, litenpu_dev_addr_t *da, void **hp) {
    return g_inner->mem_alloc64(((wrap_t *)b)->inner, sz, al, da, hp);
}
static void w_free(void *b, litenpu_dev_addr_t da, void *hp, uint64_t sz) {
    g_inner->mem_free64(((wrap_t *)b)->inner, da, hp, sz);
}
static int w_sync(void *b, litenpu_dev_addr_t da, void *hp, uint64_t sz, uint32_t dir) {
    return g_inner->mem_sync64(((wrap_t *)b)->inner, da, hp, sz, dir);
}
static uint64_t w_now(void *b) {
    wrap_t *w = (wrap_t *)b;
    w->fake_us += 1000ULL;
    return w->fake_us;
}

static const litenpu_backend_ops_t g_wops = {
    "wrap_pg_tmo", NULL, NULL, w_num_cores, w_topo,
    w_rd32, w_wr32, w_alloc, w_free, w_sync, NULL, w_now
};

static uint8_t *read_all(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    long sz;
    uint8_t *buf;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); sz = ftell(f); rewind(f);
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    fclose(f); *n = (size_t)sz; return buf;
}

int main(int argc, char **argv) {
    wrap_t w;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_model_t *m0 = NULL, *m1 = NULL;
    litenpu_context_t *c0 = NULL, *c1 = NULL;
    litenpu_io_info_t i0, o0, i1, o1;
    litenpu_tensor_view_t vi0, vo0, vi1, vo1;
    litenpu_parallel_item_t items[2];
    size_t p0_len = 0, p1_len = 0, in_len = 0;
    uint8_t *p0, *p1, *inb, *out0, *out1;
    int rc;

    if (argc < 4) return 2;
    p0 = read_all(argv[1], &p0_len);
    p1 = read_all(argv[2], &p1_len);
    inb = read_all(argv[3], &in_len);
    if (!p0 || !p1 || !inb) return 3;

    memset(&w, 0, sizeof(w));
    g_inner = litenpu_backend_mock_ops();
    if (g_inner->open("mock://2?features=15&onchip_kb=0", NULL, &w.inner) != LITENPU_OK) return 4;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    if (litenpu_open_with_backend(&g_wops, &w, false, &dcfg, &dev) != LITENPU_OK) return 5;

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    if (litenpu_model_load_buffer(dev, p0, p0_len, &mcfg, &m0) != LITENPU_OK) return 6;
    if (litenpu_model_load_buffer(dev, p1, p1_len, &mcfg, &m1) != LITENPU_OK) return 7;

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    ccfg.timeout_ms = 5u;
    ccfg.preferred_core = 0u;
    if (litenpu_model_create_context(m0, &ccfg, &c0) != LITENPU_OK) return 8;
    ccfg.preferred_core = 1u;
    if (litenpu_model_create_context(m1, &ccfg, &c1) != LITENPU_OK) return 9;

    litenpu_model_get_input_info(m0, 0u, &i0); litenpu_model_get_output_info(m0, 0u, &o0);
    litenpu_model_get_input_info(m1, 0u, &i1); litenpu_model_get_output_info(m1, 0u, &o1);
    out0 = (uint8_t *)calloc(1u, o0.byte_size);
    out1 = (uint8_t *)calloc(1u, o1.byte_size);

    litenpu_tensor_view_init(&vi0); vi0.data = inb; vi0.dtype = i0.dtype; vi0.ndim = i0.ndim;
    for (uint32_t d = 0; d < i0.ndim; ++d) vi0.shape[d] = i0.shape[d];
    litenpu_tensor_view_init(&vo0); vo0.data = out0; vo0.dtype = o0.dtype; vo0.ndim = o0.ndim;
    for (uint32_t d = 0; d < o0.ndim; ++d) vo0.shape[d] = o0.shape[d];
    litenpu_tensor_view_init(&vi1); vi1.data = inb; vi1.dtype = i1.dtype; vi1.ndim = i1.ndim;
    for (uint32_t d = 0; d < i1.ndim; ++d) vi1.shape[d] = i1.shape[d];
    litenpu_tensor_view_init(&vo1); vo1.data = out1; vo1.dtype = o1.dtype; vo1.ndim = o1.ndim;
    for (uint32_t d = 0; d < o1.ndim; ++d) vo1.shape[d] = o1.shape[d];

    items[0].ctx = c0; items[0].inputs = &vi0; items[0].num_in = 1u; items[0].outputs = &vo0; items[0].num_out = 1u;
    items[1].ctx = c1; items[1].inputs = &vi1; items[1].num_in = 1u; items[1].outputs = &vo1; items[1].num_out = 1u;

    /* Hold core 0 in-flight (progressing PERF_CYCLES so watchdog doesn't reset, triggering HAL_TIMEOUT). */
    w.hold_rptr[0] = g_inner->reg_read32(w.inner, 0u, LITENPU_REG_CMDQ_RPTR);
    w.hold_seq[0]  = g_inner->reg_read32(w.inner, 0u, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    w.fake_perf[0] = g_inner->reg_read32(w.inner, 0u, LITENPU_REG_PERF_CYCLES);
    w.hold_mask    = 1u;

    rc = litenpu_run_parallel_group(items, 2u, 0u, NULL);
    if (rc != LITENPU_ERR_HAL_TIMEOUT) {
        fprintf(stderr, "expected HAL_TIMEOUT, got %d\n", rc);
        return 10;
    }
    /* c0 still has live in-flight DMA on core 0 -> must preserve single-flight BUSY! */
    rc = litenpu_context_run(c0, &vi0, 1u, &vo0, 1u, NULL);
    if (rc != LITENPU_ERR_BUSY) {
        fprintf(stderr, "expected c0 to remain BUSY while DMA in-flight, got %d\n", rc);
        return 11;
    }
    /* c1 completed normally on core 1 -> must be released and immediately reusable! */
    rc = litenpu_context_run(c1, &vi1, 1u, &vo1, 1u, NULL);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "expected c1 reusable after core 0 timeout, got %d\n", rc);
        return 12;
    }

    /* Release core 0 hold so c0's in-flight job completes and context destroy retires cleanly. */
    w.hold_mask = 0u;
    if (w.has_held_wptr[0]) {
        g_inner->reg_write32(w.inner, 0u, LITENPU_REG_CMDQ_WPTR, w.held_wptr[0]);
        w.has_held_wptr[0] = 0;
    }
    litenpu_context_destroy(c0);
    litenpu_context_destroy(c1);
    litenpu_model_destroy(m0);
    litenpu_model_destroy(m1);
    litenpu_close(dev);
    g_inner->close(w.inner);
    free(out0); free(out1); free(p0); free(p1); free(inb);
    printf("TIMEOUT_SINGLE_FLIGHT_OK\n");
    return 0;
}
"""
        probe_c = sub / "timeout_probe.c"
        probe_bin = sub / "timeout_probe"
        probe_c.write_text(probe_c_src, encoding="utf-8")
        cc = subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{get_driver_common_dir()}",
                str(probe_c),
                str(self.mock_dir / "liblitenpu.a"),
                "-lpthread",
                "-lm",
                "-o",
                str(probe_bin),
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(cc.returncode, 0, f"timeout probe compile failed:\n{cc.stdout}\n{cc.stderr}")
        run = subprocess.run(
            [str(probe_bin), str(sub / "m0.pkg.bin"), str(sub / "m1.pkg.bin"), str(sub / "in0.bin")],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            run.returncode, 0,
            f"timeout probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("TIMEOUT_SINGLE_FLIGHT_OK", run.stdout)

    def test_run_parallel_group_live_hw(self) -> None:
        hw_uri, hw_path, _ = resolve_live_hw_ort_env(self, need_ort_plugin=False)
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_c_parallel_group_probe(
            hw_cfg,
            hw_path,
            hw_uri,
            "live_xcku5p",
            check_cross_dev=False,
        )


if __name__ == "__main__":
    unittest.main()
