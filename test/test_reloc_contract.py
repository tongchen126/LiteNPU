#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A relocation contract tests (Python schema + C validator parity).

Covers:
  * R1 `micro_gemm_odd_m1` v6 plan compilation through `plan_builder` with real
    64B `HWTileDesc` templates and 32-bit offset relocations;
  * independent template-field derivation from plan tensors/GemmParams/constants;
  * address-independent byte-exact relocation patching for multiple BO base maps;
  * synthetic `OP_SET_BASE` 64-bit `{w1,w2}` + TILE template byte patching;
  * template-aware and structural negative relocation rules with deterministic
    `PlanValidationError` codes/details;
  * Python/C parity against `lp_reloc_validate`/`lp_reloc_apply` via a tiny C probe.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import unittest

import numpy as np

from litenpu.common import (
    AddrSpaceID,
    DescOpcode,
    DType,
    HWFeature,
    HWTileDesc,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    align_up,
    get_build_dir,
    pack_addr_space_cfg,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.layout_normalize import (
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_COUNT,
    BUFFER_SLOT_EPILOGUE,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    BUFFER_SLOT_PARAMS,
    BUFFER_SLOT_WEIGHTS,
    BUFFER_SPACE_IDS,
)
from test.harness.validator_sources import _validator_sources
from test.test_plan_executor_serial import (
    build_micro_gemm_onnx,
    compile_v6_mock_ring_probe,
    geom_fields_from_hw_geometry,
    oracle_output_bytes,
    plan_single_span,
    run_v6_mock_ring_probe,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUILD_DIR = get_build_dir("refactor", "P3A", "contract_tests_1")
_PROBE_SRC = _REPO_ROOT / "test" / "c_fixtures" / "plan_contract_probe.c"
_SHARED_BINDING_SRC = (
    _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"
)

_TEMPLATE_BYTES = int(ps.LP_HW_TILE_DESC_BYTES)
_RELOC_BYTES = int(ps.LP_RELOC_BYTES)
_STEP_BYTES = int(ps.LP_STEP_BYTES)

_RELOC_BINDING_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_reloc_binding.h"

static int g_fail;

#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } \
} while (0)

int main(void)
{
    uint32_t words[LP_HWD_FIELD_COUNT];
    uint32_t w15;
    uint32_t nbytes;
    uint8_t space;
    uint32_t cfg;
    uint64_t value;
    uint64_t span;
    uint8_t access[LP_RELOC_BINDING_SPACE_COUNT];
    uint8_t templates[2u * LP_HWD_BYTES];
    lp_reloc_binding_reloc_t rel;
    lp_reloc_binding_reloc_t table[2];
    lp_reloc_binding_target_t target;
    lp_hwd_eval_result_t eval;
    uint32_t used_mask;
    int rc;

    CHECK("flag_parity_with_uapi",
          LP_RELOC_BINDING_FLAG_READ == 1u &&
          LP_RELOC_BINDING_FLAG_WRITE == 2u &&
          LP_RELOC_BINDING_FLAG_NO_SYNC == 4u &&
          LP_RELOC_BINDING_FLAG_MASK == 7u &&
          LP_RELOC_BINDING_SPACE_COUNT == 8u);

    CHECK("width_kind_flags_validators",
          lp_reloc_binding_width_valid((uint8_t)LP_RELOC_WIDTH_32) == 1 &&
          lp_reloc_binding_width_valid((uint8_t)LP_RELOC_WIDTH_64) == 1 &&
          lp_reloc_binding_width_valid(16u) == 0 &&
          lp_reloc_binding_kind_valid((uint8_t)LP_RELOC_KIND_ABS_BASE) == 1 &&
          lp_reloc_binding_kind_valid((uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) == 1 &&
          lp_reloc_binding_kind_valid(2u) == 0 &&
          lp_reloc_binding_flags_valid(0u) == 1 &&
          lp_reloc_binding_flags_valid(1u) == 0 &&
          lp_reloc_binding_expected_opcode(
              (uint8_t)LP_RELOC_WIDTH_32, &cfg) == LP_RELOC_BINDING_OK &&
          cfg == LP_HWD_DESC_OPCODE_TILE &&
          lp_reloc_binding_expected_opcode(
              (uint8_t)LP_RELOC_WIDTH_64, &cfg) == LP_RELOC_BINDING_OK &&
          cfg == LP_HWD_DESC_OPCODE_OP_SET_BASE &&
          lp_reloc_binding_expected_opcode(16u, &cfg) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_expected_opcode(
              (uint8_t)LP_RELOC_WIDTH_32, 0) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_opcode_valid(
              (uint8_t)LP_RELOC_WIDTH_32,
              (uint32_t)LP_HWD_DESC_OPCODE_TILE) == 1 &&
          lp_reloc_binding_opcode_valid(
              (uint8_t)LP_RELOC_WIDTH_32,
              (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) == 0 &&
          lp_reloc_binding_opcode_valid(
              (uint8_t)LP_RELOC_WIDTH_64,
              (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) == 1 &&
          lp_reloc_binding_opcode_valid(
              (uint8_t)LP_RELOC_WIDTH_64,
              (uint32_t)LP_HWD_DESC_OPCODE_TILE) == 0 &&
          lp_reloc_binding_opcode_valid(16u, 0u) == 0);
    CHECK("width_bytes_32_64",
          lp_reloc_binding_width_bytes((uint8_t)LP_RELOC_WIDTH_32, &nbytes) ==
              LP_RELOC_BINDING_OK && nbytes == 4u &&
          lp_reloc_binding_width_bytes((uint8_t)LP_RELOC_WIDTH_64, &nbytes) ==
              LP_RELOC_BINDING_OK && nbytes == 8u &&
          lp_reloc_binding_width_bytes(16u, &nbytes) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_width_bytes((uint8_t)LP_RELOC_WIDTH_32, 0) ==
              LP_RELOC_BINDING_ERR_INVALID);
    CHECK("validate_fields_structural",
          lp_reloc_binding_validate_fields((uint8_t)LP_RELOC_WIDTH_32,
              (uint8_t)LP_RELOC_KIND_ABS_BASE, 0u, 0u) == LP_RELOC_BINDING_OK &&
          lp_reloc_binding_validate_fields((uint8_t)LP_RELOC_WIDTH_64,
              (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET, 0u, 0u) ==
              LP_RELOC_BINDING_OK &&
          lp_reloc_binding_validate_fields((uint8_t)LP_RELOC_WIDTH_32,
              (uint8_t)LP_RELOC_KIND_ABS_BASE, 1u, 0u) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_validate_fields((uint8_t)LP_RELOC_WIDTH_64,
              (uint8_t)LP_RELOC_KIND_ABS_BASE, 0u, 1u) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_validate_fields(48u,
              (uint8_t)LP_RELOC_KIND_ABS_BASE, 0u, 0u) ==
              LP_RELOC_BINDING_ERR_INVALID);
    CHECK("space_policy",
          lp_reloc_binding_space_valid(0u) == 1 &&
          lp_reloc_binding_space_valid(7u) == 1 &&
          lp_reloc_binding_space_valid(8u) == 0 &&
          lp_reloc_binding_space_bindable(0u) == 0 &&
          lp_reloc_binding_space_bindable(1u) == 1 &&
          lp_reloc_binding_space_bindable(6u) == 1 &&
          lp_reloc_binding_space_bindable(7u) == 0 &&
          lp_reloc_binding_space_set_base_valid(0u) == 1 &&
          lp_reloc_binding_space_set_base_valid(6u) == 1 &&
          lp_reloc_binding_space_set_base_valid(7u) == 0);
    CHECK("alignment_and_fit",
          lp_reloc_binding_field_offset_aligned(
              (uint8_t)LP_RELOC_WIDTH_32, 16u) == 1 &&
          lp_reloc_binding_field_offset_aligned(
              (uint8_t)LP_RELOC_WIDTH_32, 18u) == 0 &&
          lp_reloc_binding_field_offset_aligned(
              (uint8_t)LP_RELOC_WIDTH_64, 4u) == 1 &&
          lp_reloc_binding_target_fits(56u, (uint8_t)LP_RELOC_WIDTH_64) == 1 &&
          lp_reloc_binding_target_fits(60u, (uint8_t)LP_RELOC_WIDTH_64) == 0 &&
          lp_reloc_binding_target_fits(61u, (uint8_t)LP_RELOC_WIDTH_32) == 0);

    CHECK("width32_field_whitelist",
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_IN_BASE_OFFSET) == 1 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_WEIGHT_BASE_OFFSET) == 1 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_EPI_BASE_OFFSET) == 1 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_OUT_BASE_OFFSET) == 1 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_IN2_BASE_OFFSET) == 1 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_IN2_STRIDE_OFFSET) == 1 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET) == 0 &&
          lp_reloc_binding_reloc32_field_allowed(
              LP_HWD_FIELD_K_LEN_OFFSET) == 0);
    {
        uint8_t index = 0xFFu;
        CHECK("width32_field_index_mapping",
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_IN_BASE_OFFSET, &index) ==
                  LP_RELOC_BINDING_OK && index == 0u &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_WEIGHT_BASE_OFFSET, &index) ==
                  LP_RELOC_BINDING_OK && index == 1u &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_EPI_BASE_OFFSET, &index) ==
                  LP_RELOC_BINDING_OK && index == 2u &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_OUT_BASE_OFFSET, &index) ==
                  LP_RELOC_BINDING_OK && index == 3u &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_IN2_BASE_OFFSET, &index) ==
                  LP_RELOC_BINDING_OK && index == 4u &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_IN2_STRIDE_OFFSET, &index) ==
                  LP_RELOC_BINDING_OK && index == 5u &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_K_LEN_OFFSET, &index) ==
                  LP_RELOC_BINDING_ERR_INVALID &&
              lp_reloc_binding_reloc32_field_index(
                  LP_HWD_FIELD_IN_BASE_OFFSET, 0) ==
                  LP_RELOC_BINDING_ERR_INVALID);
    }

    w15 = lp_hwd_pack_addr_space_cfg(
        (uint8_t)LP_HWD_SPACE_INPUT, (uint8_t)LP_HWD_SPACE_WEIGHTS,
        (uint8_t)LP_HWD_SPACE_LUT, (uint8_t)LP_HWD_SPACE_OUTPUT,
        (uint8_t)LP_HWD_SPACE_ARENA, (uint8_t)LP_HWD_SPACE_AUX_KV,
        0u, 0u, (uint8_t)LP_HWD_DESC_OPCODE_TILE);
    CHECK("width32_space_mapping",
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_IN_BASE_OFFSET, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_INPUT &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_WEIGHT_BASE_OFFSET, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_WEIGHTS &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_EPI_BASE_OFFSET, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_LUT &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_OUT_BASE_OFFSET, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_OUTPUT &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_IN2_BASE_OFFSET, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_ARENA &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_IN2_STRIDE_OFFSET, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_AUX_KV &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_K_LEN_OFFSET, &space) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_reloc32_space_get(
              w15, LP_HWD_FIELD_IN_BASE_OFFSET, 0) ==
              LP_RELOC_BINDING_ERR_INVALID);
    CHECK("width32_space_set_roundtrip",
          lp_reloc_binding_reloc32_space_set(
              w15, LP_HWD_FIELD_IN2_STRIDE_OFFSET,
              (uint8_t)LP_HWD_SPACE_ONCHIP, &cfg) == LP_RELOC_BINDING_OK &&
          lp_hwd_get_addr_space_cfg_lut_space(cfg) == LP_HWD_SPACE_ONCHIP &&
          lp_reloc_binding_reloc32_space_set(
              w15, LP_HWD_FIELD_K_LEN_OFFSET, 1u, &cfg) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_reloc32_space_set(
              w15, LP_HWD_FIELD_OUT_BASE_OFFSET, 8u, &cfg) ==
              LP_RELOC_BINDING_ERR_INVALID);
    CHECK("desc_slot_space_mapping",
          lp_reloc_binding_desc_slot_space_get(w15, 0u, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_INPUT &&
          lp_reloc_binding_desc_slot_space_get(w15, 1u, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_WEIGHTS &&
          lp_reloc_binding_desc_slot_space_get(w15, 2u, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_LUT &&
          lp_reloc_binding_desc_slot_space_get(w15, 3u, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_OUTPUT &&
          lp_reloc_binding_desc_slot_space_get(w15, 4u, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_ARENA &&
          lp_reloc_binding_desc_slot_space_get(w15, 5u, &space) ==
              LP_RELOC_BINDING_OK && space == LP_HWD_SPACE_AUX_KV &&
          lp_reloc_binding_desc_slot_space_get(w15, 6u, &space) ==
              LP_RELOC_BINDING_ERR_INVALID &&
          lp_reloc_binding_desc_slot_space_get(w15, 0u, 0) ==
              LP_RELOC_BINDING_ERR_INVALID);

    lp_hwd_words_zero(words);
    words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = w15;
    words[LP_HWD_FIELD_OUT_BASE_WORD] = 123u;
    memset(&rel, 0, sizeof(rel));
    rel.field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
    rel.width = (uint8_t)LP_RELOC_WIDTH_32;
    rel.kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    rel.space_id = (uint8_t)LP_HWD_SPACE_OUTPUT;
    rel.offset = 64u;
    rc = lp_reloc_binding_resolve_target(words, &rel, 0u, &target);
    CHECK("width32_base_plus_offset_resolve",
          rc == LP_RELOC_BINDING_OK && target.width == LP_RELOC_WIDTH_32 &&
          target.opcode == LP_HWD_DESC_OPCODE_TILE &&
          target.space_id == LP_HWD_SPACE_OUTPUT &&
          target.is_set_base == 0u && target.field_word ==
              LP_HWD_FIELD_OUT_BASE_WORD && target.value == 64u);
    CHECK("width32_patch_words",
          lp_reloc_binding_patch_words(words, &target) ==
              LP_RELOC_BINDING_OK &&
          lp_hwd_get_field_word(words, LP_HWD_FIELD_OUT_BASE_WORD) == 64u);
    rel.kind = (uint8_t)LP_RELOC_KIND_ABS_BASE;
    rel.offset = 0x1234u;
    rc = lp_reloc_binding_resolve_target(words, &rel, 0u, &target);
    CHECK("width32_abs_base_resolve_zero",
          rc == LP_RELOC_BINDING_OK && target.value == 0ULL &&
          lp_reloc_binding_patch_words(words, &target) ==
              LP_RELOC_BINDING_OK &&
          lp_hwd_get_field_word(words, LP_HWD_FIELD_OUT_BASE_WORD) == 0u);
    rel.space_id = (uint8_t)LP_HWD_SPACE_ARENA;
    CHECK("width32_space_mismatch_reject",
          lp_reloc_binding_resolve_target(words, &rel, 0u, &target) ==
              LP_RELOC_BINDING_ERR_INVALID);
    rel.space_id = LP_RELOC_BINDING_SPACE_ANY;
    CHECK("width32_space_any_accept",
          lp_reloc_binding_resolve_target(words, &rel, 0u, &target) ==
              LP_RELOC_BINDING_OK);
    rel.space_id = (uint8_t)LP_HWD_SPACE_OUTPUT;
    rel.offset = 0x100000000ULL;
    CHECK("width32_offset_u32_reject",
          lp_reloc_binding_resolve_target(words, &rel, 0u, &target) ==
              LP_RELOC_BINDING_ERR_INVALID);
    rel.offset = 0u;
    rel.field_offset = LP_HWD_FIELD_K_LEN_OFFSET;
    CHECK("width32_disallowed_field_reject",
          lp_reloc_binding_resolve_target(words, &rel, 0u, &target) ==
              LP_RELOC_BINDING_ERR_INVALID);

    lp_hwd_desc_make_set_base(words, (uint8_t)LP_HWD_SPACE_OUTPUT, 0ULL, 1u);
    memset(&rel, 0, sizeof(rel));
    rel.field_offset = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
    rel.width = (uint8_t)LP_RELOC_WIDTH_64;
    rel.kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    rel.space_id = (uint8_t)LP_HWD_SPACE_OUTPUT;
    rel.offset = 0x200ULL;
    rc = lp_reloc_binding_resolve_target(
        words, &rel,
        LP_RELOC_BINDING_CHECK_SPACE_BINDABLE |
        LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD, &target);
    CHECK("width64_set_base_resolve",
          rc == LP_RELOC_BINDING_OK && target.width == LP_RELOC_WIDTH_64 &&
          target.opcode == LP_HWD_DESC_OPCODE_OP_SET_BASE &&
          target.space_id == LP_HWD_SPACE_OUTPUT &&
          target.irq_fence == 1u && target.is_set_base == 1u &&
          target.value == 0x200ULL);
    CHECK("width64_patch_noop",
          lp_reloc_binding_patch_words(words, &target) == LP_RELOC_BINDING_OK &&
          lp_hwd_get_addr_space_cfg_opcode(
              lp_hwd_get_field_word(
                  words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD)) ==
              LP_HWD_DESC_OPCODE_OP_SET_BASE);
    {
        uint32_t emit_words[LP_HWD_FIELD_COUNT];
        uint32_t ref_words[LP_HWD_FIELD_COUNT];
        lp_hwd_words_zero(emit_words);
        lp_hwd_words_zero(ref_words);
        lp_reloc_binding_emit_set_base(
            emit_words, (uint8_t)LP_HWD_SPACE_OUTPUT, 0x200ULL, 0u);
        lp_hwd_desc_make_set_base(
            ref_words, (uint8_t)LP_HWD_SPACE_OUTPUT, 0x200ULL, 0u);
        CHECK("width64_emit_set_base_wrapper",
              memcmp(emit_words, ref_words, sizeof(emit_words)) == 0);
    }
    words[LP_HWD_FIELD_IN_BASE_WORD] = 1u;
    CHECK("width64_nonzero_payload_reject",
          lp_reloc_binding_resolve_target(
              words, &rel,
              LP_RELOC_BINDING_CHECK_SPACE_BINDABLE |
              LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD, &target) ==
              LP_RELOC_BINDING_ERR_INVALID);
    memset(words, 0, sizeof(words));
    words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = w15;
    rel.width = (uint8_t)LP_RELOC_WIDTH_64;
    rel.field_offset = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
    CHECK("width64_on_tile_reject",
          lp_reloc_binding_resolve_target(words, &rel, 0u, &target) ==
              LP_RELOC_BINDING_ERR_INVALID);
    rel.width = (uint8_t)LP_RELOC_WIDTH_32;
    rel.field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
    lp_hwd_desc_make_set_base(words, (uint8_t)LP_HWD_SPACE_OUTPUT, 0ULL, 0u);
    CHECK("width32_on_set_base_reject",
          lp_reloc_binding_resolve_target(words, &rel, 0u, &target) ==
              LP_RELOC_BINDING_ERR_INVALID);

    CHECK("resolve_value_abs_plus_offset_bias",
          lp_reloc_binding_resolve_value(
              (uint8_t)LP_RELOC_WIDTH_64, (uint8_t)LP_RELOC_KIND_ABS_BASE,
              0x1000ULL, 0x200ULL, -0x80, &value) == LP_RELOC_BINDING_OK &&
          value == 0x0F80ULL &&
          lp_reloc_binding_resolve_value(
              (uint8_t)LP_RELOC_WIDTH_64,
              (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET,
              0x1000ULL, 0x200ULL, 0x10, &value) == LP_RELOC_BINDING_OK &&
          value == 0x1210ULL &&
          lp_reloc_binding_resolve_value(
              (uint8_t)LP_RELOC_WIDTH_32, (uint8_t)LP_RELOC_KIND_ABS_BASE,
              0x100000000ULL, 0ULL, 0, &value) ==
              LP_RELOC_BINDING_ERR_BOUNDS &&
          lp_reloc_binding_resolve_value(
              (uint8_t)LP_RELOC_WIDTH_64,
              (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET,
              0xFFFFFFFFFFFFFFF0ULL, 0x20ULL, 0, &value) ==
              LP_RELOC_BINDING_ERR_BOUNDS &&
          lp_reloc_binding_resolve_value(
              (uint8_t)LP_RELOC_WIDTH_32, (uint8_t)LP_RELOC_KIND_ABS_BASE,
              0u, 0u, -1, &value) == LP_RELOC_BINDING_ERR_BOUNDS);

    {
        uint8_t tpl[LP_HWD_BYTES];
        memset(tpl, 0, sizeof(tpl));
        CHECK("template_store_le32_le64",
              lp_reloc_binding_store_template_value(
                  tpl, (uint32_t)sizeof(tpl), 16u,
                  (uint8_t)LP_RELOC_WIDTH_32, 0x11223344ULL) ==
                  LP_RELOC_BINDING_OK &&
              lp_hwd_load_le32(tpl + 16u) == 0x11223344u &&
              lp_reloc_binding_store_template_value(
                  tpl, (uint32_t)sizeof(tpl), 4u,
                  (uint8_t)LP_RELOC_WIDTH_64, 0x5566778899AABBCCULL) ==
                  LP_RELOC_BINDING_OK &&
              lp_hwd_load_le32(tpl + 4u) == 0x99AABBCCu &&
              lp_hwd_load_le32(tpl + 8u) == 0x55667788u &&
              lp_reloc_binding_store_template_value(
                  tpl, (uint32_t)sizeof(tpl), 60u,
                  (uint8_t)LP_RELOC_WIDTH_64, 1ULL) ==
                  LP_RELOC_BINDING_ERR_BOUNDS &&
              lp_reloc_binding_store_template_value(
                  tpl, (uint32_t)sizeof(tpl), 0u,
                  (uint8_t)LP_RELOC_WIDTH_32, 0x100000000ULL) ==
                  LP_RELOC_BINDING_ERR_BOUNDS);
    }

    CHECK("overlap_bounds_addr_span",
          lp_reloc_binding_ranges_overlap(0ULL, 4u, 4ULL, 4u) == 0 &&
          lp_reloc_binding_ranges_overlap(0ULL, 4u, 3ULL, 4u) == 1 &&
          lp_reloc_binding_ranges_overlap(
              0xFFFFFFFFFFFFFFFCULL, 8u, 0ULL, 1u) == 0 &&
          lp_reloc_binding_ranges_overlap(0ULL, 0u, 0ULL, 0u) == 0 &&
          lp_reloc_binding_bounds_check(0ULL, 128ULL, 64ULL, 64ULL) ==
              LP_RELOC_BINDING_OK &&
          lp_reloc_binding_bounds_check(1ULL, 128ULL, 64ULL, 64ULL) ==
              LP_RELOC_BINDING_ERR_BOUNDS &&
          lp_reloc_binding_bounds_check(128ULL, 128ULL, 0ULL, 0ULL) ==
              LP_RELOC_BINDING_ERR_BOUNDS &&
          lp_reloc_binding_range_fits(0ULL, 0ULL, 0ULL) == 1 &&
          lp_reloc_binding_range_fits(10ULL, 0ULL, 10ULL) == 1 &&
          lp_reloc_binding_range_fits(10ULL, 1ULL, 10ULL) == 0 &&
          lp_reloc_binding_range_fits(11ULL, 0ULL, 10ULL) == 0 &&
          lp_reloc_binding_range_fits(
              0ULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL) == 1 &&
          lp_reloc_binding_span_bytes(64ULL, 64ULL, &span) ==
              LP_RELOC_BINDING_OK && span == 128ULL &&
          lp_reloc_binding_span_bytes(
              0xFFFFFFFFFFFFFFFFULL, 1ULL, &span) ==
              LP_RELOC_BINDING_ERR_BOUNDS &&
          lp_reloc_binding_addr_fits(0ULL, 0x100ULL, 48u) == 1 &&
          lp_reloc_binding_addr_fits(0xFFFFFFFFFFFFULL, 1ULL, 48u) == 1 &&
          lp_reloc_binding_addr_fits(0xFFFFFFFFFFFFULL, 2ULL, 48u) == 0 &&
          lp_reloc_binding_addr_fits(0x1000000000000ULL, 1ULL, 48u) == 0 &&
          lp_reloc_binding_addr_fits(0xFFFFFFFFFFFFFFFFULL, 1ULL, 64u) == 1);

    /* Table-level validation shared by kernel-shared/userspace callers. */
    lp_hwd_words_zero(words);
    words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = w15;
    words[LP_HWD_FIELD_OUT_BASE_WORD] = 0u;
    lp_hwd_desc_pack(words, templates);
    lp_hwd_desc_make_set_base(words, (uint8_t)LP_HWD_SPACE_OUTPUT, 0ULL, 0u);
    lp_hwd_desc_pack(words, templates + LP_HWD_BYTES);
    memset(table, 0, sizeof(table));
    table[0].template_index = 0u;
    table[0].field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
    table[0].offset = 64u;
    table[0].width = (uint8_t)LP_RELOC_WIDTH_32;
    table[0].kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    table[0].space_id = (uint8_t)LP_HWD_SPACE_OUTPUT;
    table[1].template_index = 1u;
    table[1].field_offset = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
    table[1].offset = 0x200u;
    table[1].width = (uint8_t)LP_RELOC_WIDTH_64;
    table[1].kind = (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET;
    table[1].space_id = (uint8_t)LP_HWD_SPACE_OUTPUT;
    used_mask = 0u;
    rc = lp_reloc_binding_validate_reloc_table(
        table, 2u, 2u, templates, (uint32_t)sizeof(templates),
        LP_RELOC_BINDING_CHECK_SPACE_BINDABLE |
        LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD, &used_mask);
    CHECK("table_validate_ok",
          rc == LP_RELOC_BINDING_OK &&
          used_mask == (1u << LP_HWD_SPACE_OUTPUT));
    table[1].field_offset = 8u;
    CHECK("table_validate_width64_field_reject",
          lp_reloc_binding_validate_reloc_table(
              table, 2u, 2u, templates, (uint32_t)sizeof(templates),
              LP_RELOC_BINDING_CHECK_SPACE_BINDABLE, &used_mask) ==
              LP_RELOC_BINDING_ERR_INVALID);
    table[1] = table[0];
    CHECK("table_validate_overlap_reject",
          lp_reloc_binding_validate_reloc_table(
              table, 2u, 2u, templates, (uint32_t)sizeof(templates),
              LP_RELOC_BINDING_CHECK_SPACE_BINDABLE, &used_mask) ==
              LP_RELOC_BINDING_ERR_OVERLAP);
    table[0].space_id = 0u;
    CHECK("table_validate_space_reject",
          lp_reloc_binding_validate_reloc_table(
              table, 1u, 2u, templates, (uint32_t)sizeof(templates),
              LP_RELOC_BINDING_CHECK_SPACE_BINDABLE, &used_mask) ==
              LP_RELOC_BINDING_ERR_INVALID);

    memset(access, 0, sizeof(access));
    memset(&eval, 0, sizeof(eval));
    eval.used_operands = (1u << LP_HWD_ROLE_IN) |
                         (1u << LP_HWD_ROLE_WEIGHT) |
                         (1u << LP_HWD_ROLE_OUT) |
                         (1u << LP_HWD_ROLE_LUT);
    eval.operand_space[LP_HWD_ROLE_IN] = (uint8_t)LP_HWD_SPACE_INPUT;
    eval.operand_space[LP_HWD_ROLE_WEIGHT] = (uint8_t)LP_HWD_SPACE_WEIGHTS;
    eval.operand_space[LP_HWD_ROLE_OUT] = (uint8_t)LP_HWD_SPACE_OUTPUT;
    eval.operand_space[LP_HWD_ROLE_LUT] = (uint8_t)LP_HWD_SPACE_LUT;
    lp_reloc_binding_note_descriptor_access(access, &eval);
    CHECK("access_derivation_roles",
          access[LP_HWD_SPACE_INPUT] == LP_RELOC_BINDING_FLAG_READ &&
          access[LP_HWD_SPACE_WEIGHTS] == LP_RELOC_BINDING_FLAG_READ &&
          access[LP_HWD_SPACE_OUTPUT] == LP_RELOC_BINDING_FLAG_WRITE &&
          access[LP_HWD_SPACE_LUT] == LP_RELOC_BINDING_FLAG_READ &&
          access[LP_HWD_SPACE_ARENA] == 0u &&
          lp_reloc_binding_binding_flags_for_space(
              access, (uint8_t)LP_HWD_SPACE_OUTPUT, 0u) ==
              LP_RELOC_BINDING_FLAG_WRITE &&
          lp_reloc_binding_binding_flags_for_space(
              access, (uint8_t)LP_HWD_SPACE_OUTPUT, 1u) ==
              (LP_RELOC_BINDING_FLAG_WRITE | LP_RELOC_BINDING_FLAG_NO_SYNC) &&
          lp_reloc_binding_binding_flags_for_space(
              access, (uint8_t)LP_HWD_SPACE_ARENA, 0u) == 0u &&
          lp_reloc_binding_binding_flags_for_space(
              access, (uint8_t)LP_HWD_SPACE_ARENA, 1u) ==
              LP_RELOC_BINDING_FLAG_NO_SYNC &&
          lp_reloc_binding_binding_flags_for_space(
              access, 99u, 0u) == 0u &&
          lp_reloc_binding_binding_flags(
              LP_RELOC_BINDING_FLAG_READ |
              LP_RELOC_BINDING_FLAG_WRITE, 1u) ==
              (LP_RELOC_BINDING_FLAG_READ | LP_RELOC_BINDING_FLAG_WRITE |
               LP_RELOC_BINDING_FLAG_NO_SYNC));

    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
'''

_EXPECTED_SLOT_SPACE = {
    BUFFER_SLOT_INPUT: int(AddrSpaceID.INPUT),
    BUFFER_SLOT_WEIGHTS: int(AddrSpaceID.WEIGHTS),
    BUFFER_SLOT_EPILOGUE: int(AddrSpaceID.LUT),
    BUFFER_SLOT_PARAMS: int(AddrSpaceID.AUX_KV),
    BUFFER_SLOT_ARENA: int(AddrSpaceID.ARENA),
    BUFFER_SLOT_OUTPUT: int(AddrSpaceID.OUTPUT),
}

_BASES_MAPS: tuple[tuple[int, ...], ...] = (
    (0x10000000, 0x20000000, 0x30000000, 0x40000000, 0x50000000, 0x60000000),
    (0x08000000, 0x28000000, 0x18000000, 0x48000000, 0x38000000, 0x68000000),
)


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        argv = [gcc] if gcc else []
    if argv and shutil.which(argv[0]) is None:
        return []
    return argv


def _compile_probe(binary_name: str) -> Path | None:
    cc = _find_cc()
    if not cc:
        return None
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out = _BUILD_DIR / binary_name
    cmd = [
        *cc,
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
        str(_PROBE_SRC),
        *[str(src) for src in _validator_sources()],
        str(_SHARED_BINDING_SRC),
        "-o",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(
            "failed to compile plan_contract_probe.c:\n" + proc.stdout + proc.stderr
        )
    return out


@dataclass(frozen=True)
class _TileReference:
    step_index: int
    tile_index: int
    mt: int
    nt: int
    m_eff: int
    template_offset: int
    expected_fields: dict[str, int]
    expected_words: tuple[int, ...]
    reloc_specs: tuple[tuple[str, int, int, int], ...]
    params: pp.GemmParams
    input_buffer_slot: int
    weight_buffer_slot: int
    epilogue_buffer_slot: int
    output_buffer_slot: int
    input_offset: int
    weight_offset: int
    epilogue_offset: int
    output_offset: int
    in_space: int
    weight_space: int
    epilogue_space: int
    output_space: int
    weight_layer_offset: int = 0
    epilogue_layer_offset: int = 0
    weight_nt_bytes: int = 0


@dataclass(frozen=True)
class _SyntheticSpec:
    field_name: str
    intra_offset: int
    bo_slot: int
    bo_byte_offset: int
    width: int
    kind: int


@dataclass(frozen=True)
class _SyntheticCase:
    tile_ref: HWTileDesc
    set_base_ref: HWTileDesc
    templates: bytes
    set_base_reloc: ps.Reloc
    tile_specs: tuple[_SyntheticSpec, ...]
    relocs: tuple[ps.Reloc, ...]
    steps: tuple[ps.Step, ...]
    bases_sets: tuple[tuple[int, ...], ...]


def _derive_tile_references(parsed: ps.ParsedPackage) -> tuple[list[_TileReference], pp.ConstantsHeader]:
    """Independently derive expected HWTileDesc/reloc fields from plan tensors + GemmParams."""
    header = pp.unpack_constants_header(parsed.constants)
    refs: list[_TileReference] = []
    for step_index, step in enumerate(parsed.steps):
        if int(step.payload_size) != int(ps.LP_COMPUTE_PAYLOAD_BYTES):
            raise AssertionError(
                f"step {step_index} payload_size={step.payload_size} expected "
                f"{ps.LP_COMPUTE_PAYLOAD_BYTES}."
            )
        payload_bytes = parsed.constants[
            int(step.payload_offset): int(step.payload_offset) + int(step.payload_size)
        ]
        payload = ps.ComputePayload.unpack(payload_bytes)
        if int(payload.params_size) != int(pp.GEMM_PARAMS_BYTES):
            raise AssertionError(
                f"step {step_index} params_size={payload.params_size} expected {pp.GEMM_PARAMS_BYTES}."
            )
        params = pp.unpack_gemm_params(
            parsed.constants[
                int(payload.params_offset): int(payload.params_offset) + int(payload.params_size)
            ]
        )
        in_t = parsed.tensors[int(payload.input_tensor)]
        w_t = parsed.tensors[int(payload.weight_tensor)]
        epi_t = parsed.tensors[int(payload.epilogue_tensor)]
        out_t = parsed.tensors[int(payload.output_tensor)]
        for role, desc in (("input", in_t), ("weight", w_t), ("epilogue", epi_t), ("output", out_t)):
            if len(desc.spans) != 1:
                raise AssertionError(f"step {step_index} {role} tensor must have one span.")
        in_span = in_t.spans[0]
        w_span = w_t.spans[0]
        epi_span = epi_t.spans[0]
        out_span = out_t.spans[0]
        # Canonical GEMM params reference aux-resident row-major weights/epilogue,
        # while hardware templates must reference the slot-1/slot-2 lowering blobs.
        aux_lo = int(header.aux_offset)
        aux_hi = aux_lo + int(header.aux_size)
        if not (
            aux_lo <= int(params.weight_offset)
            and int(params.weight_offset) + int(params.weight_bytes) <= aux_hi
        ):
            raise AssertionError("GemmParams canonical weight_offset not in CONSTANTS aux region.")
        if not (
            aux_lo <= int(params.epilogue_offset)
            and int(params.epilogue_offset)
                + int(params.epilogue_count) * int(params.epilogue_record_bytes) <= aux_hi
        ):
            raise AssertionError("GemmParams canonical epilogue_offset not in CONSTANTS aux region.")
        if not (
            0 <= int(w_span.byte_offset)
            and int(w_span.byte_offset) + int(w_span.byte_len) <= int(header.weights_size)
        ):
            raise AssertionError("Hardware weight span outside LCP2 weights region.")
        if not (
            0 <= int(epi_span.byte_offset)
            and int(epi_span.byte_offset) + int(epi_span.byte_len) <= int(header.epilogue_size)
        ):
            raise AssertionError("Hardware epilogue span outside LCP2 epilogue region.")

        # Frozen LCP2 OpRecord carries the clean v6 layer semantics (logical dims/flags).
        oprec_off = int(header.op_records_offset) + step_index * int(pp.OP_RECORD_BYTES)
        oprec = pp.unpack_op_record(
            parsed.constants[oprec_off:oprec_off + int(pp.OP_RECORD_BYTES)]
        )
        layer_flags = int(oprec.layer_flags)
        per_ch = bool(layer_flags & int(LayerFlags.PER_CHANNEL_REQ))
        if not per_ch:
            raise AssertionError(f"step {step_index} micro GEMM expected PER_CHANNEL_REQ.")
        if int(oprec.in_dtype) in (int(DType.INT8), int(DType.UINT8)):
            if int(oprec.w_dtype) in (int(DType.INT8), int(DType.UINT8)):
                nt_w_bytes = int(params.k_padded) * int(params.tile_n)
            else:
                group_size = (
                    (1 << (int(oprec.param1) & 0x0F))
                    if (layer_flags & int(LayerFlags.GROUP_QUANT)) else 0
                )
                num_kt = int(params.k_padded) // int(params.tile_k)
                ktile_b = (int(params.tile_n) * int(params.tile_k)) // 2
                if group_size == 0:
                    nt_w_bytes = num_kt * ktile_b
                else:
                    num_grps = (int(params.k_padded) + group_size - 1) // group_size
                    hdr_b = align_up(2 * int(params.tile_n), 16)
                    nt_w_bytes = num_grps * hdr_b + num_kt * ktile_b
        else:
            raise AssertionError("micro GEMM expected 8-bit weights.")

        # Hardware descriptor row strides follow runner/cmd_builder formulas.
        if layer_flags & int(LayerFlags.STRIDED_IN):
            in_row_stride = align_up(int(oprec.in_c), int(params.tile_n))
        else:
            in_row_stride = int(oprec.in_c)
        if layer_flags & int(LayerFlags.PAD64_IN):
            if in_row_stride >= 1024 and (in_row_stride % 512) == 0:
                in_row_stride = align_up(in_row_stride, 64) + 64
        if layer_flags & int(LayerFlags.STRIDED_OUT):
            dst_stride = align_up(int(oprec.out_c), int(params.tile_n))
        else:
            dst_stride = int(oprec.out_c)
        if layer_flags & int(LayerFlags.PAD64_OUT):
            if dst_stride >= 1024 and (dst_stride % 512) == 0:
                dst_stride = align_up(dst_stride, 64) + 64
            out_row_stride = dst_stride
        else:
            out_row_stride = int(params.n_padded)

        in_slot = int(in_span.buffer_slot)
        w_slot = int(w_span.buffer_slot)
        epi_slot = int(epi_span.buffer_slot)
        out_slot = int(out_span.buffer_slot)
        in_space = _EXPECTED_SLOT_SPACE[in_slot]
        w_space = _EXPECTED_SLOT_SPACE[w_slot]
        epi_space = _EXPECTED_SLOT_SPACE[epi_slot]
        out_space = _EXPECTED_SLOT_SPACE[out_slot]
        addr_space_cfg = int(pack_addr_space_cfg(
            in_space=in_space,
            weight_space=w_space,
            epi_space=epi_space,
            out_space=out_space,
            in2_space=int(AddrSpaceID.RAW),
            lut_space=int(AddrSpaceID.RAW),
            irq_fence=0,
            op_space_id=0,
            desc_opcode=int(DescOpcode.TILE),
        ))

        m_tiles = int(params.m_tiles)
        n_tiles = int(params.n_tiles)
        if int(params.tile_count) != m_tiles * n_tiles:
            raise AssertionError("GemmParams tile_count != m_tiles * n_tiles.")
        if int(step.template_size) != int(params.tile_count) * _TEMPLATE_BYTES:
            raise AssertionError("step template_size != tile_count * 64.")

        asym_w_zp = bool(int(params.flags) & int(pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP))
        out_dtype = int(params.out_dtype)

        def clamp_byte(value: int) -> int:
            val = int(value)
            if out_dtype == int(DType.UINT8):
                return max(0, min(255, val)) & 0xFF
            return max(-128, min(127, val)) & 0xFF

        quant_cfg = (
            (int(params.out_zp) & 0xFF)
            | (clamp_byte(int(params.clamp_min)) << 8)
            | (clamp_byte(int(params.clamp_max)) << 16)
        )
        for mt in range(m_tiles):
            for nt in range(n_tiles):
                tile_index = mt * n_tiles + nt
                m_eff = min(int(params.tile_m), int(params.m) - mt * int(params.tile_m))
                n_eff = min(int(params.tile_n), int(params.n) - nt * int(params.tile_n))
                if m_eff <= 0 or n_eff <= 0:
                    raise AssertionError("Invalid tile effective M/N.")
                flags = (
                    (1 << 0)  # accum_init
                    | (1 << 1)  # accum_out
                    | (1 << 2)  # per_channel
                    | ((int(HWOpMode.GEMM) & 0x1F) << 3)
                    | ((int(params.in_dtype) & 0xF) << 8)
                    | ((int(params.w_dtype) & 0xF) << 12)
                    | ((int(m_eff) & 0xFF) << 16)
                    | ((out_dtype & 0xF) << 24)
                    | ((1 if asym_w_zp else 0) << 29)
                )
                in_off = int(in_span.byte_offset) + mt * int(params.tile_m) * int(in_row_stride)
                w_off = int(w_span.byte_offset) + nt * int(nt_w_bytes)
                out_off = (
                    int(out_span.byte_offset)
                    + mt * int(params.tile_m) * int(out_row_stride)
                    + nt * int(params.tile_n)
                )
                epi_off = int(epi_span.byte_offset) + nt * int(params.tile_n) * int(pp.EPILOGUE_RECORD_BYTES)
                expected_fields = {
                    "flags": int(flags),
                    "in_base": 0,
                    "weight_base": 0,
                    "epi_base": 0,
                    "out_base": 0,
                    "in_row_stride": int(in_row_stride),
                    "out_row_stride": int(out_row_stride),
                    "k_len": int(params.k_padded),
                    "quant_cfg": int(quant_cfg),
                    "in2_base": 0,
                    "in2_stride": 0,
                    "spatial_cfg": 0,
                    "window_cfg": 0,
                    "pad_zp_cfg": 0,
                    "tile_coord": 0,
                    "addr_space_cfg": int(addr_space_cfg),
                }
                template_offset = int(step.template_offset) + tile_index * _TEMPLATE_BYTES
                reloc_specs = (
                    ("in_base", pp.HW_TILE_DESC_OFFSET_IN_BASE, in_slot, in_off),
                    ("weight_base", pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE, w_slot, w_off),
                    ("epi_base", pp.HW_TILE_DESC_OFFSET_EPI_BASE, epi_slot, epi_off),
                    ("out_base", pp.HW_TILE_DESC_OFFSET_OUT_BASE, out_slot, out_off),
                )
                refs.append(_TileReference(
                    step_index=int(step_index),
                    tile_index=int(tile_index),
                    mt=int(mt),
                    nt=int(nt),
                    m_eff=int(m_eff),
                    template_offset=int(template_offset),
                    expected_fields=expected_fields,
                    expected_words=tuple(
                        int(expected_fields[name]) for name in pp.HW_TILE_DESC_FIELD_NAMES
                    ),
                    reloc_specs=tuple(reloc_specs),
                    params=params,
                    input_buffer_slot=in_slot,
                    weight_buffer_slot=w_slot,
                    epilogue_buffer_slot=epi_slot,
                    output_buffer_slot=out_slot,
                    input_offset=int(in_off),
                    weight_offset=int(w_off),
                    epilogue_offset=int(epi_off),
                    output_offset=int(out_off),
                    in_space=int(in_space),
                    weight_space=int(w_space),
                    epilogue_space=int(epi_space),
                    output_space=int(out_space),
                    weight_layer_offset=int(w_span.byte_offset),
                    epilogue_layer_offset=int(epi_span.byte_offset),
                    weight_nt_bytes=int(nt_w_bytes),
                ))
    return refs, header


def _build_synthetic_case() -> _SyntheticCase:
    tile_ref = HWTileDesc(
        flags=0x00000007,
        in_row_stride=20,
        out_row_stride=12,
        k_len=48,
        quant_cfg=0x11223344,
        spatial_cfg=0x55667788,
        window_cfg=0x99AABBCC,
        pad_zp_cfg=0x0F1E2D3C,
        tile_coord=0x13572468,
        addr_space_cfg=int(pack_addr_space_cfg(
            in_space=int(AddrSpaceID.INPUT),
            weight_space=int(AddrSpaceID.WEIGHTS),
            epi_space=int(AddrSpaceID.LUT),
            out_space=int(AddrSpaceID.OUTPUT),
            in2_space=int(AddrSpaceID.AUX_KV),
            lut_space=int(AddrSpaceID.ARENA),
            irq_fence=0,
            op_space_id=0,
            desc_opcode=int(DescOpcode.TILE),
        )),
    )
    set_base_ref = HWTileDesc.make_set_base(
        space_id=int(AddrSpaceID.OUTPUT),
        base_addr64=0,
        irq_fence=False,
    )
    templates = set_base_ref.pack() + tile_ref.pack()
    set_base_reloc = ps.Reloc(
        template_byte_offset=4,
        bo_slot=0,
        bo_byte_offset=0,
        width=int(ps.RelocWidth.W64),
        kind=int(ps.RelocKind.ABS_BASE),
        flags=0,
    )
    tile_specs = (
        _SyntheticSpec(
            field_name="in_base",
            intra_offset=pp.HW_TILE_DESC_OFFSET_IN_BASE,
            bo_slot=1,
            bo_byte_offset=0x10,
            width=int(ps.RelocWidth.W32),
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
        ),
        _SyntheticSpec(
            field_name="weight_base",
            intra_offset=pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE,
            bo_slot=2,
            bo_byte_offset=0x20,
            width=int(ps.RelocWidth.W32),
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
        ),
        _SyntheticSpec(
            field_name="epi_base",
            intra_offset=pp.HW_TILE_DESC_OFFSET_EPI_BASE,
            bo_slot=3,
            bo_byte_offset=0x30,
            width=int(ps.RelocWidth.W32),
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
        ),
        _SyntheticSpec(
            field_name="out_base",
            intra_offset=pp.HW_TILE_DESC_OFFSET_OUT_BASE,
            bo_slot=4,
            bo_byte_offset=0x40,
            width=int(ps.RelocWidth.W32),
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
        ),
    )
    relocs = (set_base_reloc,) + tuple(
        ps.Reloc(
            template_byte_offset=int(_TEMPLATE_BYTES) + spec.intra_offset,
            bo_slot=spec.bo_slot,
            bo_byte_offset=spec.bo_byte_offset,
            width=spec.width,
            kind=spec.kind,
            flags=0,
        )
        for spec in tile_specs
    )
    steps = (ps.Step(template_offset=0, template_size=len(templates)),)
    bases_sets = (
        (0x0000_0001_2345_6789, 0x2000_0000, 0x3000_0000, 0x4000_0000, 0x5000_0000),
        (0xFEDC_BA98_7654_3210, 0x2800_0000, 0x1800_0000, 0x4800_0000, 0x3800_0000),
    )
    return _SyntheticCase(
        tile_ref=tile_ref,
        set_base_ref=set_base_ref,
        templates=templates,
        set_base_reloc=set_base_reloc,
        tile_specs=tile_specs,
        relocs=relocs,
        steps=steps,
        bases_sets=bases_sets,
    )


class TestRelocContract(unittest.TestCase):
    """R1 and synthetic relocation contract tests."""

    @classmethod
    def setUpClass(cls) -> None:
        model = build_micro_gemm_onnx()
        cls.hw_config = HardwareConfig(features=HWFeature.CORE_BASE)
        cls.result = pb.compile_onnx_to_v6_package(model, hw_config=cls.hw_config)
        cls.parsed = cls.result.parsed
        cls.pkg_bytes = cls.result.pkg_bytes
        cls.synthetic = _build_synthetic_case()
        cls.probe = _compile_probe("plan_contract_probe_reloc")

    def _require_probe(self) -> Path:
        if self.probe is None:
            self.skipTest("no C compiler ($CC / gcc) available")
        return self.probe

    def _probe_validate(
        self,
        relocs,
        buffer_slot_count: int,
        steps=None,
        templates: bytes | None = None,
        *,
        templates_size: int | None = None,
    ) -> int:
        probe = self._require_probe()
        relocs_seq = tuple(relocs or ())
        steps_seq = tuple(steps or ())
        template_bytes = b"" if templates is None else bytes(templates)
        tsize = len(template_bytes) if templates_size is None else int(templates_size)
        if templates is None and templates_size is None:
            tsize = 0
        if templates is not None and tsize != len(template_bytes):
            raise AssertionError("templates_size must match templates length when templates supplied.")
        payload = bytearray(struct.pack(
            "<IIIII",
            len(relocs_seq),
            int(buffer_slot_count),
            len(steps_seq),
            tsize,
            1 if templates is not None else 0,
        ))
        for reloc in relocs_seq:
            raw = reloc.pack()
            if len(raw) != _RELOC_BYTES:
                raise AssertionError("reloc wire size mismatch.")
            payload += raw
        for step in steps_seq:
            raw = step.pack()
            if len(raw) != _STEP_BYTES:
                raise AssertionError("step wire size mismatch.")
            payload += raw
        payload += template_bytes
        proc = subprocess.run(
            [str(probe), "reloc_validate"],
            input=bytes(payload),
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        text = proc.stdout.decode("ascii").strip()
        self.assertTrue(text.startswith("rc="), text)
        return int(text.split("=", 1)[1])

    def _probe_apply(self, template_bytes: bytes, relocs, bo_bases) -> tuple[int, bytes | None]:
        probe = self._require_probe()
        relocs_seq = tuple(relocs or ())
        bases_seq = tuple(int(b) for b in bo_bases)
        payload = bytearray(struct.pack(
            "<III",
            len(template_bytes),
            len(relocs_seq),
            len(bases_seq),
        ))
        for base in bases_seq:
            payload += struct.pack("<Q", base)
        for reloc in relocs_seq:
            raw = reloc.pack()
            if len(raw) != _RELOC_BYTES:
                raise AssertionError("reloc wire size mismatch.")
            payload += raw
        payload += bytes(template_bytes)
        proc = subprocess.run(
            [str(probe), "reloc_apply"],
            input=bytes(payload),
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertGreaterEqual(len(proc.stdout), 4)
        rc = struct.unpack_from("<i", proc.stdout, 0)[0]
        if rc == 0:
            self.assertEqual(len(proc.stdout), 4 + len(template_bytes))
            return rc, proc.stdout[4:]
        self.assertEqual(len(proc.stdout), 4)
        return rc, None

    def _assert_reloc_error(
        self,
        relocs,
        *,
        templates: bytes | None,
        steps,
        buffer_count: int = BUFFER_SLOT_COUNT,
        templates_size: int | None = None,
        expected_code: int = ps.LP_ERR_BAD_PACKAGE,
        reason: str | None = None,
        message_part: str | None = None,
    ) -> ps.PlanValidationError:
        tsize = len(templates) if templates is not None else int(templates_size or 0)

        def call() -> ps.PlanValidationError:
            with self.assertRaises(ps.PlanValidationError) as cm:
                ps.validate_relocations(
                    relocs,
                    buffer_count=buffer_count,
                    templates_size=tsize,
                    steps=steps,
                    templates=templates,
                )
            return cm.exception

        err = call()
        self.assertEqual(err.code, expected_code)
        self.assertIsInstance(err.code, int)
        self.assertIsInstance(err.message, str)
        self.assertTrue(err.message)
        self.assertIsInstance(err.details, dict)
        if reason is not None:
            self.assertEqual(err.details.get("reason"), reason)
        if message_part is not None:
            self.assertIn(message_part, err.message)
        err2 = call()
        self.assertEqual(
            (err2.code, err2.message, err2.details),
            (err.code, err.message, err.details),
        )
        return err

    # Template / Plan Contract -----------------------------------------------------------------

    def test_r1_templates_and_space_bindings_match_plan_reference(self) -> None:
        self.assertEqual(len(self.parsed.templates), 192)
        self.assertEqual(len(self.parsed.templates) % _TEMPLATE_BYTES, 0)
        self.assertEqual(len(self.parsed.templates) // _TEMPLATE_BYTES, 3)
        self.assertEqual(int(self.parsed.plan_header.template_count), 3)
        self.assertEqual(int(self.parsed.plan_header.step_count), 2)
        explicit_parsed = ps.parse_v6_package(
            self.pkg_bytes,
            expected_hw_geometry=self.result.hw_geometry,
            feature_mask=int(self.hw_config.feature_mask),
        )
        self.assertEqual(explicit_parsed.plan_header, self.parsed.plan_header)
        self.assertEqual(explicit_parsed.templates, self.parsed.templates)
        self.assertEqual(explicit_parsed.relocs, self.parsed.relocs)
        self.assertEqual(explicit_parsed.steps, self.parsed.steps)

        expected_slots = (
            BUFFER_SLOT_INPUT,
            BUFFER_SLOT_WEIGHTS,
            BUFFER_SLOT_EPILOGUE,
            BUFFER_SLOT_PARAMS,
            BUFFER_SLOT_ARENA,
            BUFFER_SLOT_OUTPUT,
        )
        self.assertEqual(tuple(int(x) for x in BUFFER_SPACE_IDS), tuple(
            _EXPECTED_SLOT_SPACE[slot] for slot in expected_slots
        ))
        self.assertEqual(
            pp.BUFFER_ROLE_SPACE_IDS,
            {
                "input": int(AddrSpaceID.INPUT),
                "weights": int(AddrSpaceID.WEIGHTS),
                "epilogue": int(AddrSpaceID.LUT),
                "params": int(AddrSpaceID.AUX_KV),
                "arena": int(AddrSpaceID.ARENA),
                "output": int(AddrSpaceID.OUTPUT),
            },
        )
        bindings = pb.buffer_space_bindings()
        self.assertEqual(len(bindings), BUFFER_SLOT_COUNT)
        for slot, entry, role in zip(
            expected_slots,
            bindings,
            ("input", "weights", "epilogue", "params", "arena", "output"),
        ):
            self.assertEqual(int(entry["slot"]), slot)
            self.assertEqual(str(entry["role"]), role)
            self.assertEqual(int(entry["space_id"]), _EXPECTED_SLOT_SPACE[slot])

        refs, _header = _derive_tile_references(self.parsed)
        self.assertEqual(len(refs), 3)
        for ref in refs:
            raw = self.parsed.templates[ref.template_offset: ref.template_offset + _TEMPLATE_BYTES]
            self.assertEqual(len(raw), _TEMPLATE_BYTES)
            self.assertEqual(raw, struct.pack("<16I", *ref.expected_words))
            desc = HWTileDesc.unpack(raw)
            self.assertEqual(desc.to_words(), struct.unpack("<16I", raw))
            self.assertEqual(desc.to_words(), ref.expected_words)
            for name in pp.HW_TILE_DESC_FIELD_NAMES:
                self.assertEqual(
                    int(getattr(desc, name)),
                    int(ref.expected_fields[name]),
                    f"tile {ref.template_offset} field {name} mismatch",
                )
            self.assertEqual(pp.TileTemplate.unpack(raw).to_hw_desc(), desc)

            flags = int(desc.flags)
            self.assertEqual((flags >> 3) & 0x1F, int(HWOpMode.GEMM))
            self.assertEqual((flags >> 8) & 0xF, int(ref.params.in_dtype))
            self.assertEqual((flags >> 12) & 0xF, int(ref.params.w_dtype))
            self.assertEqual((flags >> 16) & 0xFF, ref.m_eff)
            self.assertEqual((flags >> 24) & 0xF, int(ref.params.out_dtype))
            self.assertEqual(int(desc.k_len), int(ref.params.k_padded))
            self.assertEqual(
                int(desc.in_row_stride),
                int(ref.expected_fields["in_row_stride"]),
            )
            self.assertEqual(
                int(desc.out_row_stride),
                int(ref.expected_fields["out_row_stride"]),
            )
            self.assertEqual(int(desc.quant_cfg), int(ref.expected_fields["quant_cfg"]))
            aw = int(desc.addr_space_cfg)
            self.assertEqual((aw >> 28) & 0xF, int(DescOpcode.TILE))
            self.assertEqual(aw & 0x7, ref.in_space)
            self.assertEqual((aw >> 3) & 0x7, ref.weight_space)
            self.assertEqual((aw >> 6) & 0x7, ref.epilogue_space)
            self.assertEqual((aw >> 9) & 0x7, ref.output_space)
            self.assertEqual((aw >> 12) & 0x7, int(AddrSpaceID.RAW))
            self.assertEqual((aw >> 15) & 0x7, int(AddrSpaceID.RAW))
            self.assertEqual((aw >> 25) & 0x7, 0)
            for name in (
                "in_base",
                "weight_base",
                "epi_base",
                "out_base",
                "in2_base",
                "in2_stride",
                "spatial_cfg",
                "window_cfg",
                "pad_zp_cfg",
                "tile_coord",
            ):
                self.assertEqual(int(getattr(desc, name)), 0, name)

    def test_r1_reloc_table_structure_offsets_slots_and_kind(self) -> None:
        refs, _header = _derive_tile_references(self.parsed)
        expected_relocs: list[ps.Reloc] = []
        for ref in refs:
            for _field_name, field_off, slot, byte_off in ref.reloc_specs:
                expected_relocs.append(ps.Reloc(
                    template_byte_offset=ref.template_offset + field_off,
                    bo_slot=slot,
                    bo_byte_offset=byte_off,
                    width=int(ps.RelocWidth.W32),
                    kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
                    flags=0,
                ))
        self.assertEqual(len(expected_relocs), 12)
        self.assertEqual(len(self.parsed.relocs), 12)
        self.assertEqual(list(self.parsed.relocs), expected_relocs)

        for reloc in self.parsed.relocs:
            self.assertEqual(int(reloc.width), int(ps.RelocWidth.W32))
            self.assertIn(int(reloc.width), (int(ps.RelocWidth.W32), int(ps.RelocWidth.W64)))
            self.assertNotEqual(int(reloc.width), int(ps.RelocWidth.W64))
            self.assertEqual(int(reloc.kind), int(ps.RelocKind.BASE_PLUS_OFFSET))
            self.assertIn(int(reloc.kind), (int(ps.RelocKind.ABS_BASE), int(ps.RelocKind.BASE_PLUS_OFFSET)))
            self.assertEqual(int(reloc.flags), 0)
        self.assertFalse(any(int(r.width) == int(ps.RelocWidth.W64) for r in self.parsed.relocs))

        for ref in refs:
            tile_relocs = [
                reloc for reloc in self.parsed.relocs
                if ref.template_offset <= int(reloc.template_byte_offset) < ref.template_offset + _TEMPLATE_BYTES
            ]
            self.assertEqual(
                [int(r.template_byte_offset) - ref.template_offset for r in tile_relocs],
                [4, 8, 12, 16],
            )
            self.assertEqual(
                [int(r.bo_slot) for r in tile_relocs],
                [
                    ref.input_buffer_slot,
                    ref.weight_buffer_slot,
                    ref.epilogue_buffer_slot,
                    ref.output_buffer_slot,
                ],
            )
            self.assertEqual(
                [int(r.bo_byte_offset) for r in tile_relocs],
                [
                    ref.input_offset,
                    ref.weight_offset,
                    ref.epilogue_offset,
                    ref.output_offset,
                ],
            )
            for reloc in tile_relocs:
                desc_start = (int(reloc.template_byte_offset) // _TEMPLATE_BYTES) * _TEMPLATE_BYTES
                raw = self.parsed.templates[desc_start: desc_start + _TEMPLATE_BYTES]
                desc = HWTileDesc.unpack(raw)
                self.assertEqual((int(desc.addr_space_cfg) >> 28) & 0xF, int(DescOpcode.TILE))

        ps.validate_relocations(
            self.parsed.relocs,
            buffer_count=len(self.parsed.buffers),
            templates_size=len(self.parsed.templates),
            steps=self.parsed.steps,
            templates=self.parsed.templates,
        )

    # Address Independence & Patching -----------------------------------------------------------

    def test_r1_patch_byte_exact_and_address_independent(self) -> None:
        refs, header = _derive_tile_references(self.parsed)
        patched_by_map: list[bytes] = []
        for bases_label, bases in (("A", _BASES_MAPS[0]), ("B", _BASES_MAPS[1])):
            with self.subTest(bases=bases_label):
                patched = ps.apply_relocations(
                    self.parsed.templates,
                    self.parsed.relocs,
                    list(bases),
                    steps=self.parsed.steps,
                    templates=self.parsed.templates,
                )
                patched_map = ps.apply_relocations(
                    self.parsed.templates,
                    self.parsed.relocs,
                    {slot: base for slot, base in enumerate(bases)},
                    buffer_count=len(self.parsed.buffers),
                    steps=self.parsed.steps,
                    templates=self.parsed.templates,
                )
                self.assertEqual(patched, patched_map)
                self.assertEqual(
                    patched,
                    ps.apply_relocations(
                        self.parsed.templates,
                        self.parsed.relocs,
                        list(bases),
                        steps=self.parsed.steps,
                        templates=None,
                    ),
                )
                patched_by_map.append(patched)

                expected_bytes = bytearray(self.parsed.templates)
                for ref in refs:
                    words = list(ref.expected_words)
                    original_words = struct.unpack_from("<16I", self.parsed.templates, ref.template_offset)
                    for field_name, field_off, slot, byte_off in ref.reloc_specs:
                        value = int(bases[slot]) + int(byte_off)
                        self.assertLessEqual(value, 0xFFFFFFFF)
                        words[field_off // 4] = value
                        self.assertEqual(
                            int(getattr(HWTileDesc.unpack(struct.pack("<16I", *words)), field_name)),
                            value,
                        )
                    expected_desc = HWTileDesc(**{
                        name: int(words[idx])
                        for idx, name in enumerate(pp.HW_TILE_DESC_FIELD_NAMES)
                    })
                    expected_slice = expected_desc.pack()
                    struct.pack_into("<16I", expected_bytes, ref.template_offset, *words)
                    patched_slice = patched[ref.template_offset: ref.template_offset + _TEMPLATE_BYTES]
                    self.assertEqual(patched_slice, expected_slice)
                    patched_words = struct.unpack_from("<16I", patched, ref.template_offset)
                    for idx, name in enumerate(pp.HW_TILE_DESC_FIELD_NAMES):
                        if name in ("in_base", "weight_base", "epi_base", "out_base"):
                            continue
                        self.assertEqual(patched_words[idx], original_words[idx], name)
                        self.assertEqual(patched_words[idx], ref.expected_words[idx], name)

                    desc = HWTileDesc.unpack(patched_slice)
                    # Address-independent semantics: resolve patched addresses against the chosen
                    # BO bases and compare with hardware-packed weight/epilogue + tensor spans.
                    self.assertEqual(
                        ref.weight_offset - ref.weight_layer_offset,
                        ref.nt * int(ref.weight_nt_bytes),
                    )
                    self.assertEqual(
                        ref.epilogue_offset - ref.epilogue_layer_offset,
                        ref.nt * int(ref.params.tile_n) * int(ref.params.epilogue_record_bytes),
                    )
                    self.assertEqual(
                        int(desc.in_base) - int(bases[ref.input_buffer_slot]),
                        ref.input_offset,
                    )
                    self.assertEqual(
                        int(desc.weight_base) - int(bases[ref.weight_buffer_slot]),
                        ref.weight_offset,
                    )
                    self.assertEqual(
                        int(desc.epi_base) - int(bases[ref.epilogue_buffer_slot]),
                        ref.epilogue_offset,
                    )
                    self.assertEqual(
                        int(desc.out_base) - int(bases[ref.output_buffer_slot]),
                        ref.output_offset,
                    )
                    self.assertEqual(int(desc.in_row_stride), int(ref.expected_fields["in_row_stride"]))
                    self.assertEqual(int(desc.out_row_stride), int(ref.expected_fields["out_row_stride"]))
                    self.assertEqual(int(desc.k_len), int(ref.expected_fields["k_len"]))
                    self.assertEqual(int(desc.quant_cfg), int(ref.expected_fields["quant_cfg"]))
                    self.assertEqual(int(desc.flags), int(ref.expected_fields["flags"]))
                    self.assertEqual(int(desc.addr_space_cfg), int(ref.expected_fields["addr_space_cfg"]))
                self.assertEqual(patched, bytes(expected_bytes))

        self.assertEqual(len(patched_by_map), 2)
        self.assertNotEqual(patched_by_map[0], patched_by_map[1])
        for ref in refs:
            words_a = struct.unpack_from("<16I", patched_by_map[0], ref.template_offset)
            words_b = struct.unpack_from("<16I", patched_by_map[1], ref.template_offset)
            for idx, name in enumerate(pp.HW_TILE_DESC_FIELD_NAMES):
                if name in ("in_base", "weight_base", "epi_base", "out_base"):
                    self.assertNotEqual(words_a[idx], words_b[idx], name)
                else:
                    self.assertEqual(words_a[idx], words_b[idx], name)

    def test_r1_patch_overflow_and_missing_base_rejected(self) -> None:
        # Overflow via 64-bit base on a 32-bit reloc.
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                [0x1_0000_0000, 0, 0, 0, 0, 0],
                steps=self.parsed.steps,
                templates=self.parsed.templates,
            )
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(err.code, -26)
        self.assertEqual(int(err.details["width"]), 32)
        self.assertEqual(int(err.details["value"]), 0x1_0000_0000)

        # Overflow via base + nonzero bo_byte_offset (slot 1 offset 384).
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                [0xFFFFFF00] * BUFFER_SLOT_COUNT,
                steps=self.parsed.steps,
                templates=self.parsed.templates,
            )
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertGreater(int(err.details["value"]), 0xFFFFFFFF)
        self.assertEqual(int(err.details["width"]), 32)

        # Missing bo base (mapping key absent).
        partial_map = {0: 0x10000000, 1: 0x20000000, 2: 0x30000000, 3: 0x40000000, 4: 0x50000000}
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                partial_map,
                buffer_count=len(self.parsed.buffers),
                steps=self.parsed.steps,
                templates=self.parsed.templates,
            )
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(int(err.details["bo_slot"]), BUFFER_SLOT_OUTPUT)
        self.assertIn("missing bo_base", err.message)

        # Missing bo base (list shorter than buffer_count).
        short_bases = [0x10000000 + i * 0x00010000 for i in range(BUFFER_SLOT_COUNT - 1)]
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                short_bases,
                buffer_count=len(self.parsed.buffers),
                steps=self.parsed.steps,
                templates=self.parsed.templates,
            )
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(int(err.details["bo_slot"]), BUFFER_SLOT_OUTPUT)
        self.assertIn("missing bo_base", err.message)

        # templates bytes length mismatch.
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                list(_BASES_MAPS[0]),
                steps=self.parsed.steps,
                templates=self.parsed.templates[:-1],
            )
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(int(err.details["templates_size"]), len(self.parsed.templates) - 1)
        self.assertEqual(int(err.details["template_bytes_size"]), len(self.parsed.templates))

        # Negative base is rejected as missing/invalid binding.
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                [-1] + [0] * (BUFFER_SLOT_COUNT - 1),
                steps=self.parsed.steps,
                templates=self.parsed.templates,
            )
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)

    # Synthetic OP_SET_BASE + TILE Templates -----------------------------------------------------

    def test_synthetic_set_base_width64_and_tile_width32_patch(self) -> None:
        case = self.synthetic
        self.assertEqual(len(case.templates), 2 * _TEMPLATE_BYTES)
        ps.validate_relocations(
            case.relocs,
            buffer_count=len(case.bases_sets[0]),
            templates_size=len(case.templates),
            steps=case.steps,
            templates=case.templates,
        )
        patched_by_bases: list[bytes] = []
        for bases in case.bases_sets:
            with self.subTest(set_base_base=hex(bases[0])):
                patched = ps.apply_relocations(
                    case.templates,
                    case.relocs,
                    bases,
                    steps=case.steps,
                    templates=case.templates,
                )
                patched_by_bases.append(patched)

                # OP_SET_BASE pseudo-descriptor: little-endian {w1,w2} at bytes 4..11.
                w1, w2 = struct.unpack_from("<II", patched, 4)
                self.assertEqual(w1, bases[0] & 0xFFFFFFFF)
                self.assertEqual(w2, (bases[0] >> 32) & 0xFFFFFFFF)
                self.assertEqual(patched[4:12], struct.pack("<II", w1, w2))
                set_base_desc = HWTileDesc.unpack(patched[: _TEMPLATE_BYTES])
                self.assertEqual(int(set_base_desc.in_base), w1)
                self.assertEqual(int(set_base_desc.weight_base), w2)
                self.assertEqual(
                    int(set_base_desc.addr_space_cfg),
                    int(case.set_base_ref.addr_space_cfg),
                )
                self.assertEqual(
                    (int(set_base_desc.addr_space_cfg) >> 28) & 0xF,
                    int(DescOpcode.OP_SET_BASE),
                )
                self.assertEqual(
                    (int(set_base_desc.addr_space_cfg) >> 25) & 0x7,
                    int(AddrSpaceID.OUTPUT),
                )
                for idx, name in enumerate(pp.HW_TILE_DESC_FIELD_NAMES):
                    if name in ("in_base", "weight_base"):
                        continue
                    self.assertEqual(
                        int(getattr(set_base_desc, name)),
                        int(getattr(case.set_base_ref, name)),
                        name,
                    )
                self.assertEqual(
                    patched[:4],
                    case.set_base_ref.pack()[:4],
                )
                self.assertEqual(
                    patched[12:_TEMPLATE_BYTES],
                    case.set_base_ref.pack()[12:],
                )

                # TILE descriptor: only the four 32-bit offset fields are patched.
                expected_words = list(case.tile_ref.to_words())
                for spec in case.tile_specs:
                    value = int(bases[spec.bo_slot]) + int(spec.bo_byte_offset)
                    self.assertLessEqual(value, 0xFFFFFFFF)
                    expected_words[spec.intra_offset // 4] = value
                tile_slice = patched[_TEMPLATE_BYTES: 2 * _TEMPLATE_BYTES]
                self.assertEqual(tile_slice, struct.pack("<16I", *expected_words))
                tile_desc = HWTileDesc.unpack(tile_slice)
                self.assertEqual(tile_desc.to_words(), tuple(expected_words))
                for spec in case.tile_specs:
                    self.assertEqual(
                        int(getattr(tile_desc, spec.field_name)) - int(bases[spec.bo_slot]),
                        int(spec.bo_byte_offset),
                    )
                for idx, name in enumerate(pp.HW_TILE_DESC_FIELD_NAMES):
                    if name in ("in_base", "weight_base", "epi_base", "out_base"):
                        continue
                    self.assertEqual(
                        int(getattr(tile_desc, name)),
                        int(getattr(case.tile_ref, name)),
                        name,
                    )

        self.assertEqual(len(patched_by_bases), 2)
        self.assertNotEqual(patched_by_bases[0][4:12], patched_by_bases[1][4:12])
        for idx, name in enumerate(pp.HW_TILE_DESC_FIELD_NAMES):
            tile_a = struct.unpack_from("<16I", patched_by_bases[0], _TEMPLATE_BYTES)[idx]
            tile_b = struct.unpack_from("<16I", patched_by_bases[1], _TEMPLATE_BYTES)[idx]
            if name in ("in_base", "weight_base", "epi_base", "out_base"):
                self.assertNotEqual(tile_a, tile_b, name)
            else:
                self.assertEqual(tile_a, tile_b, name)

        # Second OP_SET_BASE with max legal space_id=6 and BASE_PLUS_OFFSET 64-bit addition.
        set_base_alt = HWTileDesc.make_set_base(space_id=6, base_addr64=0, irq_fence=False)
        templates2 = set_base_alt.pack() + case.tile_ref.pack()
        relocs2 = (
            ps.Reloc(
                template_byte_offset=4,
                bo_slot=0,
                bo_byte_offset=0x200,
                width=int(ps.RelocWidth.W64),
                kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
                flags=0,
            ),
        )
        steps2 = (ps.Step(template_offset=0, template_size=len(templates2)),)
        ps.validate_relocations(
            relocs2,
            buffer_count=1,
            templates_size=len(templates2),
            steps=steps2,
            templates=templates2,
        )
        base_a = 0x0000_0002_0000_0000
        patched2 = ps.apply_relocations(
            templates2,
            relocs2,
            [base_a],
            steps=steps2,
            templates=templates2,
        )
        expected_alt = base_a + 0x200
        alt_w1, alt_w2 = struct.unpack_from("<II", patched2, 4)
        self.assertEqual((alt_w1, alt_w2), (expected_alt & 0xFFFFFFFF, (expected_alt >> 32) & 0xFFFFFFFF))
        alt_desc = HWTileDesc.unpack(patched2[: _TEMPLATE_BYTES])
        self.assertEqual((int(alt_desc.in_base), int(alt_desc.weight_base)), (alt_w1, alt_w2))
        self.assertEqual((int(alt_desc.addr_space_cfg) >> 25) & 0x7, 6)

        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                templates2,
                relocs2,
                [0xFFFFFFFFFFFFFF00],
                steps=steps2,
                templates=templates2,
            )
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)

        # All legal space ids 0..6 are accepted for width64 OP_SET_BASE templates.
        for space_id in range(int(ps.LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) + 1):
            sb = HWTileDesc.make_set_base(space_id=space_id, base_addr64=0, irq_fence=False)
            tpls = sb.pack() + case.tile_ref.pack()
            rel = ps.Reloc(
                template_byte_offset=4,
                bo_slot=0,
                bo_byte_offset=0,
                width=int(ps.RelocWidth.W64),
                kind=int(ps.RelocKind.ABS_BASE),
                flags=0,
            )
            ps.validate_relocations(
                [rel],
                buffer_count=1,
                templates_size=len(tpls),
                steps=[ps.Step(template_offset=0, template_size=len(tpls))],
                templates=tpls,
            )

    # Negative Template-Aware Cases -------------------------------------------------------------

    def test_negative_template_relocation_rules(self) -> None:
        case = self.synthetic
        parsed = self.parsed
        tpls = parsed.templates
        steps = parsed.steps

        # width64 on ordinary TILE template is rejected.
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                      width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls,
            steps=steps,
            reason="reloc64_requires_set_base",
        )

        # width32 allowed/forbidden HWTileDesc offsets.
        for off in (4, 8, 12, 16, 36, 40):
            with self.subTest(allowed_offset=off):
                ps.validate_relocations(
                    [ps.Reloc(template_byte_offset=off, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                    buffer_count=len(parsed.buffers),
                    templates_size=len(tpls),
                    steps=steps,
                    templates=tpls,
                )
        for off in (0, 2, 6, 20, 24, 28, 32, 44, 48, 52, 56, 58, 60):
            with self.subTest(forbidden_offset=off):
                self._assert_reloc_error(
                    [ps.Reloc(template_byte_offset=off, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                    templates=tpls,
                    steps=steps,
                    reason="invalid_reloc32_field",
                )

        # width32 crossing a 64B template boundary.
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=62, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls,
            steps=steps,
            reason="crosses_template_boundary",
        )

        # width32 on OP_SET_BASE template rejected (opcode mismatch).
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=case.templates,
            steps=case.steps,
            buffer_count=5,
            reason="reloc32_template_opcode",
        )

        # width64 wrong offset on OP_SET_BASE template.
        for off in (0, 8, 12, 32):
            with self.subTest(wrong_set_base_offset=off):
                self._assert_reloc_error(
                    [ps.Reloc(template_byte_offset=off, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.ABS_BASE), flags=0)],
                    templates=case.templates,
                    steps=case.steps,
                    buffer_count=5,
                    reason="reloc64_set_base_offset",
                )
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=60, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.ABS_BASE), flags=0)],
            templates=case.templates,
            steps=case.steps,
            buffer_count=5,
            reason="crosses_template_boundary",
        )

        # width64 on OP_SET_BASE with space_id=7 (ONCHIP/reserved) rejected.
        sb7 = HWTileDesc.make_set_base(space_id=7, base_addr64=0, irq_fence=False)
        tpls7 = sb7.pack() + case.tile_ref.pack()
        err = self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.ABS_BASE), flags=0)],
            templates=tpls7,
            steps=[ps.Step(template_offset=0, template_size=len(tpls7))],
            buffer_count=1,
            reason="reloc64_invalid_space_id",
        )
        self.assertEqual(int(err.details["space_id"]), 7)
        self.assertEqual(int(err.details["max_space_id"]), 6)

        # Duplicate/overlapping targets with and without template bytes.
        self._assert_reloc_error(
            [
                ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                         width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0),
                ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                         width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0),
            ],
            templates=tpls,
            steps=steps,
            reason="duplicate_reloc",
        )
        self._assert_reloc_error(
            [
                ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                         width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.ABS_BASE), flags=0),
                ps.Reloc(template_byte_offset=8, bo_slot=1, bo_byte_offset=0,
                         width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0),
            ],
            templates=None,
            templates_size=len(tpls),
            steps=steps,
            reason="duplicate_reloc",
        )

        # Dangling / no step template ownership.
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls,
            steps=[ps.Step(template_offset=0, template_size=0)],
            message_part="dangling relocations",
        )
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=128, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls,
            steps=[ps.Step(template_offset=0, template_size=64)],
            message_part="crosses template/tile boundary",
        )

        # bo_slot out of range.
        for bad_slot in (BUFFER_SLOT_COUNT, 99):
            with self.subTest(bo_slot=bad_slot):
                err = self._assert_reloc_error(
                    [ps.Reloc(template_byte_offset=4, bo_slot=bad_slot, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                    templates=tpls,
                    steps=steps,
                    message_part="out of range",
                )
                self.assertEqual(int(err.details["bo_slot"]), bad_slot)
                self.assertEqual(int(err.details["buffer_count"]), len(parsed.buffers))

        # Nonzero flags.
        for bad_flags in (1, 0x8000):
            with self.subTest(flags=bad_flags):
                self._assert_reloc_error(
                    [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
                             flags=bad_flags)],
                    templates=tpls,
                    steps=steps,
                    message_part="flags must be zero",
                )

        # Truncated / out-of-bounds templates.
        err = self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls[:32],
            steps=[ps.Step(template_offset=0, template_size=32)],
            message_part="truncated",
        )
        self.assertEqual(int(err.details["template_offset"]), 0)
        self.assertEqual(int(err.details["templates_size"]), 32)
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls[:63],
            steps=[ps.Step(template_offset=0, template_size=64)],
            message_part="truncated",
        )
        err = self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=192, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls,
            steps=None,
            message_part="out of template bounds",
        )
        self.assertEqual(int(err.details["templates_size"]), len(tpls))

        # Invalid width/kind/negative offset structural checks.
        for bad_width in (0, 16, 48, 128):
            with self.subTest(width=bad_width):
                self._assert_reloc_error(
                    [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                             width=bad_width, kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                    templates=tpls,
                    steps=steps,
                    message_part="invalid width",
                )
        for bad_kind in (2, 255):
            with self.subTest(kind=bad_kind):
                self._assert_reloc_error(
                    [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=bad_kind, flags=0)],
                    templates=tpls,
                    steps=steps,
                    message_part="invalid kind",
                )
        self._assert_reloc_error(
            [ps.Reloc(template_byte_offset=-4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
            templates=tpls,
            steps=None,
            message_part="negative",
        )

    # C Probe Parity ----------------------------------------------------------------------------

    def test_c_probe_valid_r1_and_synthetic_parity(self) -> None:
        self._require_probe()
        case = self.synthetic
        self.assertEqual(
            self._probe_validate(
                self.parsed.relocs,
                len(self.parsed.buffers),
                self.parsed.steps,
                self.parsed.templates,
            ),
            0,
        )
        # Structural validation without template bytes accepts R1 relocs in both.
        ps.validate_relocations(
            self.parsed.relocs,
            buffer_count=len(self.parsed.buffers),
            templates_size=len(self.parsed.templates),
            steps=self.parsed.steps,
            templates=None,
        )
        self.assertEqual(
            self._probe_validate(
                self.parsed.relocs,
                len(self.parsed.buffers),
                self.parsed.steps,
                None,
                templates_size=len(self.parsed.templates),
            ),
            0,
        )

        for bases in _BASES_MAPS:
            py_patched = ps.apply_relocations(
                self.parsed.templates,
                self.parsed.relocs,
                list(bases),
                steps=self.parsed.steps,
                templates=self.parsed.templates,
            )
            c_rc, c_patched = self._probe_apply(
                self.parsed.templates,
                self.parsed.relocs,
                bases,
            )
            self.assertEqual(c_rc, 0)
            self.assertEqual(c_patched, py_patched)

        self.assertEqual(
            self._probe_validate(case.relocs, 5, case.steps, case.templates),
            0,
        )
        for bases in case.bases_sets:
            py_patched = ps.apply_relocations(
                case.templates,
                case.relocs,
                bases,
                steps=case.steps,
                templates=case.templates,
            )
            c_rc, c_patched = self._probe_apply(case.templates, case.relocs, bases)
            self.assertEqual(c_rc, 0)
            self.assertEqual(c_patched, py_patched)

    def test_c_shared_reloc_binding_helper_single_authority_contract(self) -> None:
        cc = _find_cc()
        if not cc:
            self.skipTest("no C compiler ($CC / gcc) available")
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        probe_src = _BUILD_DIR / "reloc_binding_contract_probe.c"
        probe_src.write_text(_RELOC_BINDING_PROBE_SRC, encoding="utf-8")
        probe_bin = _BUILD_DIR / "reloc_binding_contract_probe"
        cmd = [
            *cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
            str(probe_src),
            str(_SHARED_BINDING_SRC),
            "-o",
            str(probe_bin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(
            proc.returncode,
            0,
            "failed to compile shared reloc/binding helper probe:\n"
            + proc.stdout + proc.stderr,
        )
        run = subprocess.run(
            [str(probe_bin)], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("RESULT OK", run.stdout)
        self.assertNotIn("FAIL ", run.stdout)
        # Single-authority helper registration/ownership (P7.S1).
        helper_h = (
            _REPO_ROOT / "driver" / "include" / "internal"
            / "litenpu_reloc_binding.h"
        ).read_text(encoding="utf-8")
        for symbol in (
            "lp_reloc_binding_validate_fields",
            "lp_reloc_binding_width_bytes",
            "lp_reloc_binding_reloc32_field_allowed",
            "lp_reloc_binding_reloc32_space_get",
            "lp_reloc_binding_reloc32_space_set",
            "lp_reloc_binding_resolve_target",
            "lp_reloc_binding_patch_words",
            "lp_reloc_binding_resolve_value",
            "lp_reloc_binding_store_template_value",
            "lp_reloc_binding_bounds_check",
            "lp_reloc_binding_span_bytes",
            "lp_reloc_binding_addr_fits",
            "lp_reloc_binding_emit_set_base",
            "lp_reloc_binding_note_descriptor_access",
            "lp_reloc_binding_binding_flags",
            "lp_reloc_binding_binding_flags_for_space",
        ):
            self.assertIn(symbol, helper_h)
        self.assertIn(
            "lp_reloc_binding_validate_reloc_table",
            _SHARED_BINDING_SRC.read_text(encoding="utf-8"),
        )

    def test_shared_reloc_binding_single_authority_static_guard(self) -> None:
        helper_h_rel = "driver/include/internal/litenpu_reloc_binding.h"
        helper_c_rel = "driver/common/litenpu_reloc_binding.c"
        driver_root = _REPO_ROOT / "driver"
        prod_files: dict[str, str] = {}
        for path in sorted(driver_root.rglob("*")):
            if not path.is_file() or path.suffix not in (".c", ".h"):
                continue
            rel = path.relative_to(_REPO_ROOT).as_posix()
            if "/build/" in rel or "/_stage/" in rel:
                continue
            prod_files[rel] = path.read_text(encoding="utf-8")
        self.assertIn(helper_h_rel, prod_files)
        self.assertIn(helper_c_rel, prod_files)
        # No legacy/duplicate relocation field/space/flag helper dialects remain.
        legacy_duplicate_names = (
            "lp_pv_reloc32_field_allowed",
            "lp_ld_reloc32_space",
            "lp_ld_desc_space_slot",
            "lp_ld_add_reloc_bias",
            "rt_reloc32_operand_shift",
            "npu_reloc_field_space",
            "lp_hv_reloc32_field_allowed",
            "lp_hd_desc_space_slot",
            "sched_desc_make_set_base",
        )
        legacy_re = re.compile(
            r"\b(?:" + "|".join(re.escape(n) for n in legacy_duplicate_names) + r")\b"
        )
        for rel, text in prod_files.items():
            self.assertIsNone(
                legacy_re.search(text),
                f"duplicate legacy reloc/binding helper remains in {rel}",
            )
        # Only the shared helper header/implementation define lp_reloc_binding_*,
        # and the implementation exports only the shared table validator.
        def_re = re.compile(
            r"\b(?:static\s+)?(?:inline\s+)?"
            r"(?:int|void|uint8_t|uint32_t|uint64_t|bool)\s+"
            r"(lp_reloc_binding_[A-Za-z0-9_]+)\s*\("
        )
        defined_by_file = {
            rel: set(def_re.findall(text))
            for rel, text in prod_files.items()
            if def_re.search(text)
        }
        self.assertEqual(
            set(defined_by_file), {helper_h_rel, helper_c_rel}
        )
        self.assertEqual(
            defined_by_file[helper_c_rel],
            {"lp_reloc_binding_validate_reloc_table"},
        )
        for required in (
            "lp_reloc_binding_validate_fields",
            "lp_reloc_binding_reloc32_field_allowed",
            "lp_reloc_binding_reloc32_field_index",
            "lp_reloc_binding_reloc32_space_get",
            "lp_reloc_binding_reloc32_space_set",
            "lp_reloc_binding_resolve_target",
            "lp_reloc_binding_patch_words",
            "lp_reloc_binding_resolve_value",
            "lp_reloc_binding_store_template_value",
            "lp_reloc_binding_bounds_check",
            "lp_reloc_binding_span_bytes",
            "lp_reloc_binding_range_fits",
            "lp_reloc_binding_addr_fits",
            "lp_reloc_binding_emit_set_base",
            "lp_reloc_binding_note_descriptor_access",
            "lp_reloc_binding_binding_flags",
            "lp_reloc_binding_binding_flags_for_space",
        ):
            self.assertIn(required, defined_by_file[helper_h_rel], required)
        # OP_SET_BASE descriptor emission is only wrapped by the shared helper.
        for rel, text in prod_files.items():
            if rel in (
                helper_h_rel,
                helper_c_rel,
                "driver/include/internal/litenpu_hw_desc_contract_gen.h",
            ):
                continue
            self.assertNotIn(
                "lp_hwd_desc_make_set_base(", text,
                f"{rel} must emit OP_SET_BASE via lp_reloc_binding_emit_set_base",
            )
        include_re = re.compile(
            r'^\s*#\s*include\s*"litenpu_reloc_binding\.h"', re.MULTILINE
        )
        required_c_includer_stems = (
            "driver/common/litenpu_reloc_binding",
            "driver/common/litenpu_plan_validator",
            "driver/common/litenpu_plan_validator_reloc",
            "driver/common/litenpu_plan_loader",
            "driver/common/litenpu_runtime",
            "driver/common/litenpu_scheduler",
            "driver/backends/backend_npu_dev",
        )
        required_includers = tuple(
            stem + ".c" for stem in required_c_includer_stems
        ) + (
            "driver/include/internal/litenpu_cmd_builder.h",
            "driver/include/internal/litenpu_scheduler.h",
            "driver/kernel/core/npu_drv.h",
        )
        for rel in required_includers:
            self.assertRegex(
                prod_files[rel], include_re,
                f"{rel} must include the shared reloc/binding helper",
            )
        required_calls = {
            "driver/common/litenpu_plan_validator.c": (
                "lp_reloc_binding_space_set_base_valid(",
            ),
            "driver/common/litenpu_plan_validator_reloc.c": (
                "lp_reloc_binding_resolve_target(",
                "lp_reloc_binding_validate_fields(",
            ),
            "driver/common/litenpu_plan_loader.c": (
                "lp_reloc_binding_reloc32_space_get(",
                "lp_reloc_binding_resolve_value(",
            ),
            "driver/common/litenpu_runtime.c": (
                "lp_reloc_binding_reloc32_space_get(",
                "lp_reloc_binding_reloc32_space_set(",
            ),
            "driver/common/litenpu_scheduler.c": (
                "lp_reloc_binding_resolve_value(",
                "lp_reloc_binding_emit_set_base(",
                "lp_reloc_binding_addr_fits(",
            ),
            "driver/backends/backend_npu_dev.c": (
                "lp_reloc_binding_bounds_check(",
            ),
            "driver/kernel/core/npu_graph.c": (
                "lp_reloc_binding_resolve_target(",
                "lp_reloc_binding_note_descriptor_access(",
            ),
            "driver/kernel/core/npu_queue.c": (
                "lp_reloc_binding_binding_flags_for_space(",
                "lp_reloc_binding_bounds_check(",
                "lp_reloc_binding_span_bytes(",
            ),
        }
        for rel, calls in required_calls.items():
            for call in calls:
                self.assertIn(call, prod_files[rel], f"{rel} missing {call}")
        # Kernel binding flags are independently derived; backend only forwards
        # BO identity/offset and does not synthesize READ/WRITE/NO_SYNC semantics.
        backend_text = prod_files["driver/backends/backend_npu_dev.c"]
        for token in ("NPU_BIND_READ", "NPU_BIND_WRITE", "NPU_BIND_NO_SYNC"):
            self.assertNotIn(token, backend_text)
        for token in ("cg->uapi_relocs", "ioc.relocs_ptr", "ioc.num_relocs"):
            self.assertIn(token, backend_text)
        self.assertIn("if (cg->num_relocs > 0u)", backend_text)
        graph_text = prod_files["driver/kernel/core/npu_graph.c"]
        for token in (
            "LP_RELOC_BINDING_FLAG_READ == NPU_BIND_READ",
            "LP_RELOC_BINDING_FLAG_WRITE == NPU_BIND_WRITE",
            "LP_RELOC_BINDING_FLAG_NO_SYNC == NPU_BIND_NO_SYNC",
        ):
            self.assertIn(token, graph_text)

    def test_c_probe_negative_validate_and_apply_parity(self) -> None:
        self._require_probe()
        case = self.synthetic
        parsed = self.parsed
        tpls = parsed.templates
        steps = parsed.steps
        synth_steps = case.steps

        sb7 = HWTileDesc.make_set_base(space_id=7, base_addr64=0, irq_fence=False)
        tpls7 = sb7.pack() + case.tile_ref.pack()
        rel7 = ps.Reloc(
            template_byte_offset=4,
            bo_slot=0,
            bo_byte_offset=0,
            width=int(ps.RelocWidth.W64),
            kind=int(ps.RelocKind.ABS_BASE),
            flags=0,
        )
        negative_cases = [
            (
                "width64_on_tile",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                "reloc64_requires_set_base",
            ),
            (
                "width32_non_address_field",
                [ps.Reloc(template_byte_offset=0, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                "invalid_reloc32_field",
            ),
            (
                "width32_unaligned_field",
                [ps.Reloc(template_byte_offset=6, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                "invalid_reloc32_field",
            ),
            (
                "width32_on_set_base",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                case.templates,
                synth_steps,
                5,
                len(case.templates),
                "reloc32_template_opcode",
            ),
            (
                "width64_wrong_set_base_offset",
                [ps.Reloc(template_byte_offset=8, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.ABS_BASE), flags=0)],
                case.templates,
                synth_steps,
                5,
                len(case.templates),
                "reloc64_set_base_offset",
            ),
            (
                "width64_space_id_7",
                [rel7],
                tpls7,
                [ps.Step(template_offset=0, template_size=len(tpls7))],
                1,
                len(tpls7),
                "reloc64_invalid_space_id",
            ),
            (
                "duplicate_target",
                [
                    ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0),
                    ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0),
                ],
                tpls,
                steps,
                6,
                len(tpls),
                "duplicate_reloc",
            ),
            (
                "overlapping_targets_structural",
                [
                    ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W64), kind=int(ps.RelocKind.ABS_BASE), flags=0),
                    ps.Reloc(template_byte_offset=8, bo_slot=1, bo_byte_offset=0,
                             width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0),
                ],
                None,
                steps,
                6,
                len(tpls),
                "duplicate_reloc",
            ),
            (
                "dangling_no_step_template_range",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                [ps.Step(template_offset=0, template_size=0)],
                6,
                len(tpls),
                None,
            ),
            (
                "outside_owned_step_range",
                [ps.Reloc(template_byte_offset=128, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                [ps.Step(template_offset=0, template_size=64)],
                6,
                len(tpls),
                None,
            ),
            (
                "bo_slot_out_of_range",
                [ps.Reloc(template_byte_offset=4, bo_slot=6, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                None,
            ),
            (
                "nonzero_flags",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=1)],
                tpls,
                steps,
                6,
                len(tpls),
                None,
            ),
            (
                "truncated_templates",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls[:32],
                [ps.Step(template_offset=0, template_size=32)],
                6,
                32,
                None,
            ),
            (
                "cross_template_boundary",
                [ps.Reloc(template_byte_offset=62, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                "crosses_template_boundary",
            ),
            (
                "out_of_template_bounds",
                [ps.Reloc(template_byte_offset=192, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                None,
                6,
                len(tpls),
                None,
            ),
            (
                "invalid_width",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=16, kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                None,
            ),
            (
                "invalid_kind",
                [ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                          width=int(ps.RelocWidth.W32), kind=2, flags=0)],
                tpls,
                steps,
                6,
                len(tpls),
                None,
            ),
        ]

        for name, relocs, templates, rel_steps, buf_count, tsize, reason in negative_cases:
            with self.subTest(case=name):
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.validate_relocations(
                        relocs,
                        buffer_count=buf_count,
                        templates_size=tsize,
                        steps=rel_steps,
                        templates=templates,
                    )
                err = cm.exception
                self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
                if reason is not None:
                    self.assertEqual(err.details.get("reason"), reason)
                c_rc = self._probe_validate(
                    relocs,
                    buf_count,
                    rel_steps,
                    templates,
                    templates_size=tsize if templates is None else None,
                )
                self.assertEqual(c_rc, err.code, f"C/Python code mismatch for {name}")
                self.assertEqual(c_rc, -26)

        # Apply parity negatives: 32-bit overflow, missing base, flags, 64-bit overflow.
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                tpls,
                parsed.relocs,
                [0x1_0000_0000, 0, 0, 0, 0, 0],
                steps=parsed.steps,
                templates=tpls,
            )
        py_overflow_code = cm.exception.code
        c_rc, c_patched = self._probe_apply(tpls, parsed.relocs, [0x1_0000_0000, 0, 0, 0, 0, 0])
        self.assertEqual(c_rc, py_overflow_code)
        self.assertEqual(c_rc, -26)
        self.assertIsNone(c_patched)

        short_bases = [0x10000000, 0x20000000, 0x30000000, 0x40000000]
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                tpls,
                parsed.relocs,
                short_bases,
                buffer_count=BUFFER_SLOT_COUNT,
                steps=parsed.steps,
                templates=tpls,
            )
        c_rc, c_patched = self._probe_apply(tpls, parsed.relocs, short_bases)
        self.assertEqual(c_rc, cm.exception.code)
        self.assertEqual(c_rc, -26)
        self.assertIsNone(c_patched)

        bad_flags_relocs = [
            ps.Reloc(template_byte_offset=4, bo_slot=0, bo_byte_offset=0,
                     width=int(ps.RelocWidth.W32), kind=int(ps.RelocKind.BASE_PLUS_OFFSET), flags=1)
        ]
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(tpls[:64], bad_flags_relocs, [0x10000000], templates=None)
        c_rc, c_patched = self._probe_apply(tpls[:64], bad_flags_relocs, [0x10000000])
        self.assertEqual(c_rc, cm.exception.code)
        self.assertEqual(c_rc, -26)
        self.assertIsNone(c_patched)

        near_max64 = [0xFFFFFFFFFFFFFF00, 0x20000000, 0x30000000, 0x40000000, 0x50000000]
        overflow_sb = HWTileDesc.make_set_base(space_id=6, base_addr64=0, irq_fence=False)
        overflow_tpls = overflow_sb.pack() + case.tile_ref.pack()
        overflow_relocs = [
            ps.Reloc(
                template_byte_offset=4,
                bo_slot=0,
                bo_byte_offset=0x200,
                width=int(ps.RelocWidth.W64),
                kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
                flags=0,
            )
        ]
        overflow_steps = (ps.Step(template_offset=0, template_size=len(overflow_tpls)),)
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                overflow_tpls,
                overflow_relocs,
                near_max64,
                steps=overflow_steps,
                templates=overflow_tpls,
            )
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)
        c_rc, c_patched = self._probe_apply(overflow_tpls, overflow_relocs, near_max64)
        self.assertEqual(c_rc, -26)
        self.assertIsNone(c_patched)

    # C Loader/Binder + Mock CommandRing 0-ULP Evidence ---------------------------------------

    def test_c_mock_ring_loader_binding_0ulp_on_emitted_package(self) -> None:
        _in_off, in_len = plan_single_span(self.parsed, 0)
        _out_off, out_len = plan_single_span(self.parsed, 5)
        rng = np.random.default_rng(424242)
        input_bytes = rng.integers(-128, 128, size=in_len).astype(np.int8).tobytes()
        expected = oracle_output_bytes(self.pkg_bytes, self.hw_config, input_bytes)
        self.assertEqual(len(expected), out_len)
        probe = compile_v6_mock_ring_probe()
        geom_fields = geom_fields_from_hw_geometry(self.result.hw_geometry)
        for label, extra in (
            ("map0_per_slot", ["--base-map", "0"]),
            ("map1_high_shared_window", ["--base-map", "1", "--shared-window"]),
        ):
            with self.subTest(case=label):
                fields, _emitted = run_v6_mock_ring_probe(
                    probe,
                    self.pkg_bytes,
                    geom_fields=geom_fields,
                    features=int(self.hw_config.feature_mask),
                    input_bytes=input_bytes,
                    expected_bytes=expected,
                    extra_args=extra,
                )
                self.assertEqual(fields["result"], "PASS")
                self.assertEqual(fields["load_rc"], "0")
                self.assertEqual(fields["bind_rc"], "0")
                self.assertEqual(fields["ring_ok"], "1")
                self.assertEqual(fields["templates"], "3")
                self.assertEqual(fields["relocs"], "12")
                self.assertEqual(fields["checked_bytes"], str(out_len))
                self.assertEqual(fields["expected_match"], "1")
                self.assertEqual(fields["output_hex"], expected.hex())


if __name__ == "__main__":
    unittest.main()
