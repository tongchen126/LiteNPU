#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P7-W0B read-only production boot-ROM contract parity tests.

Read-only parity check between the frozen production mirror headers
(``software/include/litenpu_abi.h``, ``software/include/litenpu_hal.h``) and the
generated single-source descriptor contract
(``compiler/_hw_desc_contract_gen.py`` /
``driver/include/internal/litenpu_hw_desc_contract_gen.h``), plus a small C
probe verifying packer/descriptor-init equivalence using the production headers
and generated header together.  No ``software/`` file is modified; no board or
simulation is used.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import HWFeature, get_build_dir  # noqa: E402
from litenpu.compiler import _contract_gen as contract_gen  # noqa: E402
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
import litenpu.common as common  # noqa: E402

_ABI_H = _REPO_ROOT / "software" / "include" / "litenpu_abi.h"
_HAL_H = _REPO_ROOT / "software" / "include" / "litenpu_hal.h"
_GEN_H = _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_hw_desc_contract_gen.h"
_WORK = Path(get_build_dir("refactor", "P7", "W0_B", "test_boot_rom_contract_parity"))


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _parse_defines(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    cleaned = _strip_comments(text)
    for line in cleaned.splitlines():
        m = re.match(r"^\s*#\s*define\s+([A-Za-z_]\w*)(\([^)]*\))?\s+(.+?)\s*$", line)
        if not m:
            continue
        if m.group(2) is not None:
            # Function-like macro; checked separately through the C probe.
            continue
        out[m.group(1)] = m.group(3).strip()
    return out


def _parse_enums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    cleaned = _strip_comments(text)
    for m in re.finditer(r"enum\s*\{(.*?)\}\s*[A-Za-z_]\w*\s*;", cleaned, flags=re.S):
        body = m.group(1)
        for entry in body.split(","):
            item = entry.strip()
            if not item or "=" not in item:
                continue
            name, expr = item.split("=", 1)
            name = name.strip()
            if re.match(r"^[A-Za-z_]\w*$", name):
                out[name] = expr.strip()
    return out


def _normalize_c_expr(expr: str) -> str:
    expr = re.sub(r"(?<![A-Za-z0-9_])(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", expr)
    return expr.strip()


class _CObject:
    """Resolve simple C integer constants from parsed #define/enum expressions."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.cache: dict[str, int] = {}

    def get(self, name: str) -> int:
        if name in self.cache:
            return self.cache[name]
        if name not in self.mapping:
            raise KeyError(name)
        value = self._eval_expr(self.mapping[name], {name})
        self.cache[name] = int(value)
        return int(value)

    def _eval_expr(self, expr: str, stack: set[str]) -> int:
        expr = _normalize_c_expr(expr)

        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, int):
                return int(node.value)
            if isinstance(node, ast.Name):
                if node.id in stack:
                    raise ValueError(f"cyclic C macro {node.id}")
                if node.id not in self.mapping:
                    raise KeyError(node.id)
                nxt = set(stack)
                nxt.add(node.id)
                return self._eval_expr(self.mapping[node.id], nxt)
            if isinstance(node, ast.UnaryOp):
                val = ev(node.operand)
                if isinstance(node.op, ast.USub):
                    return -val
                if isinstance(node.op, ast.UAdd):
                    return val
                if isinstance(node.op, ast.Invert):
                    return ~val
                raise ValueError(f"unsupported unary op {type(node.op).__name__}")
            if isinstance(node, ast.BinOp):
                lhs = ev(node.left)
                rhs = ev(node.right)
                if isinstance(node.op, ast.BitOr):
                    return lhs | rhs
                if isinstance(node.op, ast.BitAnd):
                    return lhs & rhs
                if isinstance(node.op, ast.BitXor):
                    return lhs ^ rhs
                if isinstance(node.op, ast.LShift):
                    return lhs << rhs
                if isinstance(node.op, ast.RShift):
                    return lhs >> rhs
                if isinstance(node.op, ast.Add):
                    return lhs + rhs
                if isinstance(node.op, ast.Sub):
                    return lhs - rhs
                if isinstance(node.op, ast.Mult):
                    return lhs * rhs
                if isinstance(node.op, ast.Div):
                    return lhs // rhs
                raise ValueError(f"unsupported binary op {type(node.op).__name__}")
            raise ValueError(f"unsupported C expr node {type(node).__name__}: {expr!r}")

        return int(ev(ast.parse(expr, mode="eval")))


_C_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_abi.h"
#include "litenpu_hal.h"
#include "litenpu_types.h"
#include "litenpu_hw_desc_contract_gen.h"

static int failures = 0;

static void check_eq(const char *name, uint64_t got, uint64_t exp)
{
    if (got != exp) {
        printf("FAIL %s got=0x%llx exp=0x%llx\n", name,
               (unsigned long long)got, (unsigned long long)exp);
        failures += 1;
    }
}

static void print_template(const char *tag, const litenpu_hw_tile_desc_t *d)
{
    uint32_t words[16];
    uint8_t raw[LP_HWD_BYTES];
    uint32_t i;
    lp_hwd_desc_unpack((const uint8_t *)d, words);
    (void)words;
    for (i = 0u; i < LP_HWD_BYTES; ++i) {
        raw[i] = ((const uint8_t *)d)[i];
    }
    printf("%s=", tag);
    for (i = 0u; i < LP_HWD_BYTES; ++i) {
        printf("%02x", (unsigned)raw[i]);
    }
    printf("\n");
}

int main(void)
{
    uint32_t i;
    uint32_t s;
    uint32_t op;
    uint32_t irq;
    uint32_t hash = 0x811C9DC5u;
    uint64_t base = 0x0000000212345678ULL;

    check_eq("sizeof_hwd", sizeof(litenpu_hw_tile_desc_t), LP_HWD_BYTES);
    check_eq("off_flags", offsetof(litenpu_hw_tile_desc_t, flags), LP_HWD_FIELD_FLAGS_OFFSET);
    check_eq("off_in_base", offsetof(litenpu_hw_tile_desc_t, in_base), LP_HWD_FIELD_IN_BASE_OFFSET);
    check_eq("off_weight_base", offsetof(litenpu_hw_tile_desc_t, weight_base), LP_HWD_FIELD_WEIGHT_BASE_OFFSET);
    check_eq("off_epi_base", offsetof(litenpu_hw_tile_desc_t, epi_base), LP_HWD_FIELD_EPI_BASE_OFFSET);
    check_eq("off_out_base", offsetof(litenpu_hw_tile_desc_t, out_base), LP_HWD_FIELD_OUT_BASE_OFFSET);
    check_eq("off_in_row_stride", offsetof(litenpu_hw_tile_desc_t, in_row_stride), LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET);
    check_eq("off_out_row_stride", offsetof(litenpu_hw_tile_desc_t, out_row_stride), LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET);
    check_eq("off_k_len", offsetof(litenpu_hw_tile_desc_t, k_len), LP_HWD_FIELD_K_LEN_OFFSET);
    check_eq("off_quant_cfg", offsetof(litenpu_hw_tile_desc_t, quant_cfg), LP_HWD_FIELD_QUANT_CFG_OFFSET);
    check_eq("off_in2_base", offsetof(litenpu_hw_tile_desc_t, in2_base), LP_HWD_FIELD_IN2_BASE_OFFSET);
    check_eq("off_in2_stride", offsetof(litenpu_hw_tile_desc_t, in2_stride), LP_HWD_FIELD_IN2_STRIDE_OFFSET);
    check_eq("off_spatial_cfg", offsetof(litenpu_hw_tile_desc_t, spatial_cfg), LP_HWD_FIELD_SPATIAL_CFG_OFFSET);
    check_eq("off_window_cfg", offsetof(litenpu_hw_tile_desc_t, window_cfg), LP_HWD_FIELD_WINDOW_CFG_OFFSET);
    check_eq("off_pad_zp_cfg", offsetof(litenpu_hw_tile_desc_t, pad_zp_cfg), LP_HWD_FIELD_PAD_ZP_CFG_OFFSET);
    check_eq("off_tile_coord", offsetof(litenpu_hw_tile_desc_t, tile_coord), LP_HWD_FIELD_TILE_COORD_OFFSET);
    check_eq("off_addr_space_cfg", offsetof(litenpu_hw_tile_desc_t, addr_space_cfg), LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);

    /* Software mirror constants vs generated header constants. */
    check_eq("w15_in_shift", LITENPU_W15_IN_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT);
    check_eq("w15_weight_shift", LITENPU_W15_WEIGHT_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT);
    check_eq("w15_epi_shift", LITENPU_W15_EPI_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT);
    check_eq("w15_out_shift", LITENPU_W15_OUT_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT);
    check_eq("w15_in2_shift", LITENPU_W15_IN2_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT);
    check_eq("w15_lut_shift", LITENPU_W15_LUT_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT);
    check_eq("w15_space_mask", LITENPU_W15_SPACE_MASK, LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK);
    check_eq("w15_irq", LITENPU_W15_IRQ_FENCE, LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK << LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT);
    check_eq("w15_op_space_shift", LITENPU_W15_OP_SPACE_ID_SHIFT, LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT);
    check_eq("w15_opcode_shift", LITENPU_W15_DESC_OPCODE_SHIFT, LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT);
    check_eq("w15_opcode_mask", LITENPU_W15_DESC_OPCODE_MASK, LP_HWD_ADDR_SPACE_CFG_OPCODE_MASK);
    check_eq("flag_accum_init", LITENPU_FLAG_ACCUM_INIT, LP_HWD_FLAGS_ACCUM_INIT_MASK << LP_HWD_FLAGS_ACCUM_INIT_SHIFT);
    check_eq("flag_accum_out", LITENPU_FLAG_ACCUM_OUT, LP_HWD_FLAGS_ACCUM_OUT_MASK << LP_HWD_FLAGS_ACCUM_OUT_SHIFT);
    check_eq("flag_per_channel", LITENPU_FLAG_PER_CHANNEL, LP_HWD_FLAGS_PER_CHANNEL_MASK << LP_HWD_FLAGS_PER_CHANNEL_SHIFT);
    check_eq("flag_fused_lut", LITENPU_FLAG_FUSED_LUT, LP_HWD_FLAGS_FUSED_LUT_MASK << LP_HWD_FLAGS_FUSED_LUT_SHIFT);
    check_eq("flag_asym_w_zp", LITENPU_FLAG_ASYM_W_ZP, LP_HWD_FLAGS_ASYM_W_ZP_MASK << LP_HWD_FLAGS_ASYM_W_ZP_SHIFT);
    check_eq("flag_modifier", LITENPU_FLAG_MODIFIER, LP_HWD_FLAGS_MODIFIER_MASK << LP_HWD_FLAGS_MODIFIER_SHIFT);
    check_eq("flag_spatial_im2col", LITENPU_FLAG_SPATIAL_IM2COL, LP_HWD_FLAGS_SPATIAL_IM2COL_MASK << LP_HWD_FLAGS_SPATIAL_IM2COL_SHIFT);
    check_eq("quant_reuse_epi", LITENPU_QUANT_REUSE_EPI, LP_HWD_QUANT_CFG_REUSE_EPI_MASK << LP_HWD_QUANT_CFG_REUSE_EPI_SHIFT);
    check_eq("quant_sp_cache_reset", LITENPU_QUANT_SP_CACHE_RESET, LP_HWD_QUANT_CFG_SP_CACHE_RESET_MASK << LP_HWD_QUANT_CFG_SP_CACHE_RESET_SHIFT);
    check_eq("quant_tile_blocked_in", LITENPU_QUANT_TILE_BLOCKED_IN, LP_HWD_QUANT_CFG_TILE_BLOCKED_IN_MASK << LP_HWD_QUANT_CFG_TILE_BLOCKED_IN_SHIFT);
    check_eq("quant_reuse_lut", LITENPU_QUANT_REUSE_LUT, LP_HWD_QUANT_CFG_REUSE_LUT_MASK << LP_HWD_QUANT_CFG_REUSE_LUT_SHIFT);
    check_eq("quant_win_sw_hi", LITENPU_QUANT_WIN_SW_HI, LP_HWD_QUANT_CFG_WIN_SW_HI_MASK << LP_HWD_QUANT_CFG_WIN_SW_HI_SHIFT);
    check_eq("quant_win_sh_hi", LITENPU_QUANT_WIN_SH_HI, LP_HWD_QUANT_CFG_WIN_SH_HI_MASK << LP_HWD_QUANT_CFG_WIN_SH_HI_SHIFT);
    check_eq("quant_win_kw_hi", LITENPU_QUANT_WIN_KW_HI, LP_HWD_QUANT_CFG_WIN_KW_HI_MASK << LP_HWD_QUANT_CFG_WIN_KW_HI_SHIFT);
    check_eq("quant_win_kh_hi", LITENPU_QUANT_WIN_KH_HI, LP_HWD_QUANT_CFG_WIN_KH_HI_MASK << LP_HWD_QUANT_CFG_WIN_KH_HI_SHIFT);
    check_eq("dtype_int8", LITENPU_DTYPE_INT8, LP_HWD_DTYPE_INT8);
    check_eq("dtype_uint8", LITENPU_DTYPE_UINT8, LP_HWD_DTYPE_UINT8);
    check_eq("dtype_int16", LITENPU_DTYPE_INT16, LP_HWD_DTYPE_INT16);
    check_eq("dtype_int32", LITENPU_DTYPE_INT32, LP_HWD_DTYPE_INT32);
    check_eq("dtype_int4", LITENPU_DTYPE_INT4, LP_HWD_DTYPE_INT4);
    check_eq("dtype_uint4", LITENPU_DTYPE_UINT4, LP_HWD_DTYPE_UINT4);
    check_eq("dtype_fp16", LITENPU_DTYPE_FP16, LP_HWD_DTYPE_FP16);
    check_eq("dtype_bf16", LITENPU_DTYPE_BF16, LP_HWD_DTYPE_BF16);
    check_eq("dtype_fp32", LITENPU_DTYPE_FP32, LP_HWD_DTYPE_FP32);
    check_eq("space_raw", LITENPU_SPACE_RAW, LP_HWD_SPACE_RAW);
    check_eq("space_weights", LITENPU_SPACE_WEIGHTS, LP_HWD_SPACE_WEIGHTS);
    check_eq("space_arena", LITENPU_SPACE_ARENA, LP_HWD_SPACE_ARENA);
    check_eq("space_input", LITENPU_SPACE_INPUT, LP_HWD_SPACE_INPUT);
    check_eq("space_output", LITENPU_SPACE_OUTPUT, LP_HWD_SPACE_OUTPUT);
    check_eq("space_aux_kv", LITENPU_SPACE_AUX_KV, LP_HWD_SPACE_AUX_KV);
    check_eq("space_lut", LITENPU_SPACE_LUT, LP_HWD_SPACE_LUT);
    check_eq("space_onchip", LITENPU_SPACE_ONCHIP, LP_HWD_SPACE_ONCHIP);
    check_eq("desc_tile", LITENPU_DESC_OP_TILE, LP_HWD_DESC_OPCODE_TILE);
    check_eq("desc_set_base", LITENPU_DESC_OP_SET_BASE, LP_HWD_DESC_OPCODE_OP_SET_BASE);
    check_eq("desc_nop", LITENPU_DESC_OP_NOP_FENCE, LP_HWD_DESC_OPCODE_OP_NOP_FENCE);
    check_eq("hw_op_gemm", LITENPU_HW_OP_GEMM, LP_HWD_OP_MODE_GEMM);
    check_eq("hw_op_dw", LITENPU_HW_OP_DW_CONV, LP_HWD_OP_MODE_DW_CONV);
    check_eq("hw_op_maxpool", LITENPU_HW_OP_MAXPOOL, LP_HWD_OP_MODE_MAXPOOL);
    check_eq("hw_op_avgpool", LITENPU_HW_OP_AVGPOOL, LP_HWD_OP_MODE_AVGPOOL);
    check_eq("hw_op_elem_add", LITENPU_HW_OP_ELEMWISE_ADD, LP_HWD_OP_MODE_ELEMWISE_ADD);
    check_eq("hw_op_elem_mul", LITENPU_HW_OP_ELEMWISE_MUL, LP_HWD_OP_MODE_ELEMWISE_MUL);
    check_eq("hw_op_lut_act", LITENPU_HW_OP_LUT_ACT, LP_HWD_OP_MODE_LUT_ACT);
    check_eq("hw_op_dma2d", LITENPU_HW_OP_DMA_2D_OP, LP_HWD_OP_MODE_DMA_2D_OP);
    check_eq("hw_op_transpose", LITENPU_HW_OP_TRANSPOSE_2D, LP_HWD_OP_MODE_TRANSPOSE_2D);
    check_eq("hw_op_bmm", LITENPU_HW_OP_BMM_DYN, LP_HWD_OP_MODE_BMM_DYN);
    check_eq("hw_op_layernorm", LITENPU_HW_OP_LAYERNORM, LP_HWD_OP_MODE_LAYERNORM);
    check_eq("hw_op_rmsnorm", LITENPU_HW_OP_RMSNORM, LP_HWD_OP_MODE_RMSNORM);
    check_eq("hw_op_row_softmax", LITENPU_HW_OP_ROW_SOFTMAX, LP_HWD_OP_MODE_ROW_SOFTMAX);
    check_eq("dma_copy", LITENPU_DMA_OP_COPY_2D, LP_HWD_DMA_SUBMODE_COPY_2D);
    check_eq("dma_fill", LITENPU_DMA_OP_FILL_CONST, LP_HWD_DMA_SUBMODE_FILL_CONST);
    check_eq("dma_resize", LITENPU_DMA_OP_RESIZE_NN, LP_HWD_DMA_SUBMODE_RESIZE_NN);
    check_eq("dma_gather", LITENPU_DMA_OP_GATHER_ROWS, LP_HWD_DMA_SUBMODE_GATHER_ROWS);
    check_eq("feat_pointwise", LITENPU_FEAT_POINTWISE, LP_HWD_FEAT_POINTWISE);
    check_eq("feat_spatial2d", LITENPU_FEAT_SPATIAL2D, LP_HWD_FEAT_SPATIAL2D);
    check_eq("feat_transformer", LITENPU_FEAT_TRANSFORMER, LP_HWD_FEAT_TRANSFORMER);
    check_eq("feat_lowbit", LITENPU_FEAT_LOWBIT, LP_HWD_FEAT_LOWBIT);
    check_eq("lowbit_group_entry", LITENPU_LOWBIT_GROUP_ENTRY_BYTES, LP_HWD_LOWBIT_GROUP_ENTRY_BYTES);
    check_eq("lowbit_group_max", LITENPU_LOWBIT_GROUP_MAX_MULT, LP_HWD_LOWBIT_GROUP_MAX_MULT);
    check_eq("window_grp_shift_off", LITENPU_WINDOW_GRP_KT_SHIFT(5), 5u << LP_HWD_WINDOW_CFG_GRP_KT_SH_SHIFT);
    check_eq("window_grp_shift_get", LITENPU_WINDOW_GET_GRP_KT_SHIFT(LITENPU_WINDOW_GRP_KT_SHIFT(5)), 5u);
    check_eq("spatial_aux_global", LITENPU_SPATIAL_AUX_GLOBAL_POOL, 1u << 0);
    check_eq("spatial_aux_exclude", LITENPU_SPATIAL_AUX_EXCLUDE_PAD, 1u << 1);
    check_eq("spatial_aux_pool_bypass", LITENPU_SPATIAL_AUX_POOL_BYPASS, 1u << 2);
    check_eq("spatial_aux_cache_reset", LITENPU_SPATIAL_AUX_CACHE_RESET, 1u << 3);
    check_eq("norm_aux_causal", LITENPU_NORM_AUX_CAUSAL_ROW_INC, 1u << 0);

    /* Packer equality over deterministic coverage. */
    for (i = 0u; i < 64u; ++i) {
        uint8_t sp[6];
        uint32_t w_sw;
        uint32_t w_gen;
        uint8_t opcode = (uint8_t)(i & 0xFu);
        uint8_t op_space = (uint8_t)((i >> 4) & 0x7u);
        irq = (uint32_t)((i >> 3) & 1u);
        sp[0] = (uint8_t)((i * 3u) & 7u);
        sp[1] = (uint8_t)((i * 5u + 1u) & 7u);
        sp[2] = (uint8_t)((i * 7u + 2u) & 7u);
        sp[3] = (uint8_t)((i * 11u + 3u) & 7u);
        sp[4] = (uint8_t)((i * 13u + 4u) & 7u);
        sp[5] = (uint8_t)((i * 17u + 5u) & 7u);
        w_sw = litenpu_pack_addr_space_cfg(
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5],
            (uint8_t)irq, op_space, opcode);
        w_gen = lp_hwd_pack_addr_space_cfg(
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5],
            (uint8_t)irq, op_space, opcode);
        if (w_sw != w_gen) {
            printf("FAIL pack_sample_%u sw=0x%08x gen=0x%08x\n", i, w_sw, w_gen);
            failures += 1;
        }
        hash = (hash ^ w_sw) * 16777619u;
    }
    for (s = 0u; s <= 7u; ++s) {
        for (op = 0u; op <= 15u; ++op) {
            for (irq = 0u; irq <= 1u; ++irq) {
                uint32_t w_sw = litenpu_pack_addr_space_cfg(
                    (uint8_t)s, (uint8_t)(7u - s), (uint8_t)s, (uint8_t)s,
                    (uint8_t)((s + 3u) & 7u), (uint8_t)((s + 5u) & 7u),
                    (uint8_t)irq, (uint8_t)s, (uint8_t)op);
                uint32_t w_gen = lp_hwd_pack_addr_space_cfg(
                    (uint8_t)s, (uint8_t)(7u - s), (uint8_t)s, (uint8_t)s,
                    (uint8_t)((s + 3u) & 7u), (uint8_t)((s + 5u) & 7u),
                    (uint8_t)irq, (uint8_t)s, (uint8_t)op);
                if (w_sw != w_gen) {
                    printf("FAIL pack_grid s=%u op=%u irq=%u\n", s, op, irq);
                    failures += 1;
                }
            }
        }
    }
    printf("pack_hash=0x%08x\n", hash);
    printf("c_probe_failures=%d\n", failures);

    /* Descriptor init helpers vs generated header. */
    for (s = 0u; s <= 6u; ++s) {
        for (irq = 0u; irq <= 1u; ++irq) {
            litenpu_hw_tile_desc_t d;
            uint32_t words[16];
            uint8_t gen_raw[LP_HWD_BYTES];
            uint32_t j;
            litenpu_hw_desc_init_set_base(&d, (uint8_t)s, base, (uint8_t)irq);
            lp_hwd_desc_make_set_base(words, (uint8_t)s, base, (uint8_t)irq);
            lp_hwd_desc_pack(words, gen_raw);
            if (memcmp(&d, gen_raw, LP_HWD_BYTES) != 0) {
                printf("FAIL set_base_%u_%u\n", s, irq);
                failures += 1;
            }
            litenpu_hw_desc_init_nop_fence(&d, (uint8_t)irq);
            lp_hwd_desc_make_nop_fence(words, (uint8_t)irq);
            lp_hwd_desc_pack(words, gen_raw);
            if (memcmp(&d, gen_raw, LP_HWD_BYTES) != 0) {
                printf("FAIL nop_fence_%u\n", irq);
                failures += 1;
            }
            (void)j;
        }
    }

    /* Emit sample templates for Python hwd byte-equality checks. */
    {
        litenpu_hw_tile_desc_t d;
        litenpu_hw_desc_init_set_base(&d, (uint8_t)LITENPU_SPACE_WEIGHTS, base, 1u);
        print_template("set_base_sample", &d);
        litenpu_hw_desc_init_nop_fence(&d, 0u);
        print_template("nop_fence_sample", &d);
    }
    printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
'''


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not gcc:
            raise AssertionError("host C compiler is required (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK.mkdir(parents=True, exist_ok=True)
    src = _WORK / "boot_rom_contract_probe.c"
    src.write_text(_C_PROBE_SRC, encoding="utf-8")
    binary = _WORK / "boot_rom_contract_probe"
    cmd = [
        *cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
        "-I", str(_REPO_ROOT / "software" / "include"),
        "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
        str(src), "-o", str(binary),
    ]
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
                          timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"probe compile failed:\n{proc.stdout}{proc.stderr}")
    return binary


class TestBootRomContractParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        abi_defs = _parse_defines(_ABI_H.read_text(encoding="utf-8"))
        hal_defs = _parse_defines(_HAL_H.read_text(encoding="utf-8"))
        gen_defs = _parse_defines(_GEN_H.read_text(encoding="utf-8"))
        cls.abi_consts = _CObject({**abi_defs, **_parse_enums(_ABI_H.read_text(encoding="utf-8"))})
        cls.hal_consts = _CObject({
            **abi_defs, **hal_defs,
            **_parse_enums(_ABI_H.read_text(encoding="utf-8")),
            **_parse_enums(_HAL_H.read_text(encoding="utf-8")),
        })
        cls.gen_consts = _CObject({
            **gen_defs,
            **_parse_enums(_GEN_H.read_text(encoding="utf-8")),
        })
        cls.probe = _compile_probe()
        proc = subprocess.run(
            [str(cls.probe)], cwd=str(_REPO_ROOT), capture_output=True, text=True,
            timeout=120, check=False,
        )
        cls.probe_text = proc.stdout
        if proc.returncode != 0:
            raise AssertionError(
                f"boot-ROM contract probe failed rc={proc.returncode}:\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        cls.probe_fields = dict(
            line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line
        )

    def test_01_w15_dtype_space_desc_feature_enum_parity_python_and_c(self) -> None:
        self.assertEqual(self.probe_fields.get("result"), "PASS", self.probe_text)
        self.assertEqual(int(self.probe_fields["c_probe_failures"]), 0)

        # W15 addr_space_cfg layout.
        abi = self.abi_consts
        gen = self.gen_consts
        pairs = {
            "LITENPU_W15_IN_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT"),
            "LITENPU_W15_WEIGHT_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT"),
            "LITENPU_W15_EPI_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT"),
            "LITENPU_W15_OUT_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT"),
            "LITENPU_W15_IN2_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT"),
            "LITENPU_W15_LUT_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT"),
            "LITENPU_W15_SPACE_MASK": ("HWD_ADDR_SPACE_CFG_IN_SPACE_MASK", "LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK"),
            "LITENPU_W15_OP_SPACE_ID_SHIFT": ("HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT", "LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT"),
            "LITENPU_W15_DESC_OPCODE_SHIFT": ("HWD_ADDR_SPACE_CFG_OPCODE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT"),
            "LITENPU_W15_DESC_OPCODE_MASK": ("HWD_ADDR_SPACE_CFG_OPCODE_MASK", "LP_HWD_ADDR_SPACE_CFG_OPCODE_MASK"),
        }
        for sw_name, (py_name, c_name) in pairs.items():
            with self.subTest(const=sw_name):
                self.assertEqual(abi.get(sw_name), int(getattr(hwd, py_name)))
                self.assertEqual(gen.get(c_name), int(getattr(hwd, py_name)))
        self.assertEqual(
            abi.get("LITENPU_W15_IRQ_FENCE"),
            int(hwd.HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK) << int(hwd.HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT),
        )

        # DType, space, desc opcode, feature macros, HW op / DMA submode enums.
        for name, py_name in hwd.HWD_DTYPES.items():
            self.assertEqual(abi.get(f"LITENPU_DTYPE_{name}"), int(py_name))
            self.assertEqual(gen.get(f"LP_HWD_DTYPE_{name}"), int(py_name))
        for name, py_val in hwd.HWD_SPACES.items():
            self.assertEqual(abi.get(f"LITENPU_SPACE_{name}"), int(py_val))
            self.assertEqual(gen.get(f"LP_HWD_SPACE_{name}"), int(py_val))
        self.assertEqual(abi.get("LITENPU_DESC_OP_TILE"), int(hwd.HWD_DESC_OPCODES["TILE"]))
        self.assertEqual(abi.get("LITENPU_DESC_OP_SET_BASE"), int(hwd.HWD_DESC_OPCODES["OP_SET_BASE"]))
        self.assertEqual(abi.get("LITENPU_DESC_OP_NOP_FENCE"), int(hwd.HWD_DESC_OPCODES["OP_NOP_FENCE"]))
        for name, py_val in hwd.HWD_DESC_OPCODES.items():
            self.assertEqual(gen.get(f"LP_HWD_DESC_OPCODE_{name}"), int(py_val))
        for name, py_val in hwd.HWD_OP_MODES.items():
            self.assertEqual(self.hal_consts.get(f"LITENPU_HW_OP_{name}"), int(py_val))
            self.assertEqual(gen.get(f"LP_HWD_OP_MODE_{name}"), int(py_val))
        for name, py_val in hwd.HWD_DMA_SUBMODES.items():
            self.assertEqual(self.hal_consts.get(f"LITENPU_DMA_OP_{name}"), int(py_val))
            self.assertEqual(gen.get(f"LP_HWD_DMA_SUBMODE_{name}"), int(py_val))

        self.assertEqual(abi.get("LITENPU_FEAT_CORE_BASE"), int(hwd.HWD_FEAT_CORE_BASE))
        for name in ("POINTWISE", "SPATIAL2D", "TRANSFORMER", "LOWBIT"):
            self.assertEqual(abi.get(f"LITENPU_FEAT_{name}"), int(hwd.HWD_FEATURES[name]))
            self.assertEqual(gen.get(f"LP_HWD_FEAT_{name}"), int(hwd.HWD_FEATURES[name]))
        for name in ("CNN", "SEQ_TF", "VIT", "FULL"):
            self.assertEqual(abi.get(f"LITENPU_FEAT_{name}"), int(contract_gen.FEATURE_PRESETS[name]))
        self.assertEqual(abi.get("LITENPU_FEAT_FULL"), int(hwd.HWD_FEATURE_FULL))
        self.assertEqual(int(HWFeature.FULL), int(hwd.HWD_FEATURE_FULL))

    def test_02_flags_quant_spatial_window_abi_constant_parity(self) -> None:
        abi = self.abi_consts
        hal = self.hal_consts
        gen = self.gen_consts
        flag_map = {
            "LITENPU_FLAG_ACCUM_INIT": "ACCUM_INIT",
            "LITENPU_FLAG_ACCUM_OUT": "ACCUM_OUT",
            "LITENPU_FLAG_PER_CHANNEL": "PER_CHANNEL",
            "LITENPU_FLAG_FUSED_LUT": "FUSED_LUT",
            "LITENPU_FLAG_ASYM_W_ZP": "ASYM_W_ZP",
            "LITENPU_FLAG_MODIFIER": "MODIFIER",
            "LITENPU_FLAG_SPATIAL_IM2COL": "SPATIAL_IM2COL",
        }
        for sw_name, bf in flag_map.items():
            exp = int(getattr(hwd, f"HWD_FLAGS_{bf}_MASK")) << int(
                getattr(hwd, f"HWD_FLAGS_{bf}_SHIFT")
            )
            with self.subTest(flag=sw_name):
                self.assertEqual(hal.get(sw_name), exp)
                self.assertEqual(
                    gen.get(f"LP_HWD_FLAGS_{bf}_MASK") << gen.get(f"LP_HWD_FLAGS_{bf}_SHIFT"),
                    exp,
                )
        quant_map = {
            "LITENPU_QUANT_REUSE_EPI": "REUSE_EPI",
            "LITENPU_QUANT_SP_CACHE_RESET": "SP_CACHE_RESET",
            "LITENPU_QUANT_TILE_BLOCKED_IN": "TILE_BLOCKED_IN",
            "LITENPU_QUANT_REUSE_LUT": "REUSE_LUT",
            "LITENPU_QUANT_WIN_SW_HI": "WIN_SW_HI",
            "LITENPU_QUANT_WIN_SH_HI": "WIN_SH_HI",
            "LITENPU_QUANT_WIN_KW_HI": "WIN_KW_HI",
            "LITENPU_QUANT_WIN_KH_HI": "WIN_KH_HI",
        }
        for sw_name, bf in quant_map.items():
            exp = int(getattr(hwd, f"HWD_QUANT_CFG_{bf}_MASK")) << int(
                getattr(hwd, f"HWD_QUANT_CFG_{bf}_SHIFT")
            )
            with self.subTest(quant=sw_name):
                self.assertEqual(hal.get(sw_name), exp)
                self.assertEqual(
                    gen.get(f"LP_HWD_QUANT_CFG_{bf}_MASK") << gen.get(f"LP_HWD_QUANT_CFG_{bf}_SHIFT"),
                    exp,
                )

        # Spatial / window generated bitfields match Python contract tables.
        for field, names in (
            ("SPATIAL_CFG", ("LO16", "HI16", "IN_W_OR_ROWS", "IN_H_OR_CVALID")),
            ("WINDOW_CFG", ("AUX", "DW", "DH", "SW_LO", "SH_LO", "KW_LO", "KH_LO", "GRP_KT_SH")),
            ("TILE_COORD", ("LO16", "HI16", "REQ_N", "MAX_C_VALID", "OUT_W", "VOCAB_ROWS")),
        ):
            for name in names:
                py_shift = int(getattr(hwd, f"HWD_{field}_{name}_SHIFT"))
                py_mask = int(getattr(hwd, f"HWD_{field}_{name}_MASK"))
                self.assertEqual(gen.get(f"LP_HWD_{field}_{name}_SHIFT"), py_shift)
                self.assertEqual(gen.get(f"LP_HWD_{field}_{name}_MASK"), py_mask)
        # Spatial aux / norm aux mirrors match compiler public constants.
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_GLOBAL_POOL"), int(common.SPATIAL_AUX_GLOBAL_POOL))
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_EXCLUDE_PAD"), int(common.SPATIAL_AUX_EXCLUDE_PAD))
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_POOL_BYPASS"), int(common.SPATIAL_AUX_POOL_BYPASS))
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_CACHE_RESET"), int(common.SPATIAL_AUX_CACHE_RESET))
        self.assertEqual(hal.get("LITENPU_NORM_AUX_CAUSAL_ROW_INC"), int(common.NORM_AUX_CAUSAL_ROW_INC))
        self.assertEqual(hal.get("LITENPU_LOWBIT_GROUP_ENTRY_BYTES"), int(hwd.HWD_LOWBIT_GROUP_ENTRY_BYTES))
        self.assertEqual(hal.get("LITENPU_LOWBIT_GROUP_MAX_MULT"), int(hwd.HWD_LOWBIT_GROUP_MAX_MULT))
        self.assertEqual(
            gen.get("LP_HWD_WINDOW_CFG_GRP_KT_SH_SHIFT"),
            int(common.LOWBIT_WIN_GRP_KT_SHIFT_OFF),
        )
        self.assertEqual(
            gen.get("LP_HWD_WINDOW_CFG_GRP_KT_SH_MASK"),
            int(common.LOWBIT_WIN_GRP_KT_SHIFT_MASK),
        )

        # ABI/plan constants shared with generated contract/capability artifacts.
        self.assertEqual(abi.get("LITENPU_PKG_MAGIC"), int(contract_gen.PKG_MAGIC))
        self.assertEqual(abi.get("LITENPU_HW_ABI_VERSION"), int(contract_gen.HW_ABI_VERSION))
        self.assertEqual(abi.get("LITENPU_PKG_ABI_VERSION"), int(contract_gen.PKG_ABI_VERSION))
        self.assertEqual(abi.get("LITENPU_ALIGN_BYTES"), int(contract_gen.GEOMETRY_DEFAULT_ALIGN_BYTES))
        self.assertEqual(abi.get("LITENPU_PHYS_ADDR_BITS"), int(contract_gen.GEOMETRY_DEFAULT_PHYS_ADDR_BITS))
        self.assertEqual(abi.get("LITENPU_DMA_TIMEOUT_DEFAULT"), int(contract_gen.GEOMETRY_DEFAULT_DMA_TIMEOUT))
        self.assertEqual(abi.get("LITENPU_PAD64_MIN_STRIDE"), int(contract_gen.GEOMETRY_DEFAULT_PAD64_MIN_STRIDE))
        self.assertEqual(abi.get("LITENPU_PAD64_CONFLICT_MOD"), int(contract_gen.GEOMETRY_DEFAULT_PAD64_CONFLICT_MOD))
        self.assertEqual(abi.get("LITENPU_PAD64_EXTRA_BYTES"), int(contract_gen.GEOMETRY_DEFAULT_PAD64_EXTRA_BYTES))

    def test_03_packer_and_descriptor_init_equality_c_and_python(self) -> None:
        self.assertEqual(self.probe_fields.get("result"), "PASS", self.probe_text)
        # Python hwd packer samples vs C probe's software packer hash.
        sample_hash = 0x811C9DC5
        golden = 0x0000000212345678
        for i in range(64):
            opcode = i & 0xF
            op_space = (i >> 4) & 0x7
            irq = (i >> 3) & 1
            spaces = [
                (i * 3) & 7, (i * 5 + 1) & 7, (i * 7 + 2) & 7,
                (i * 11 + 3) & 7, (i * 13 + 4) & 7, (i * 17 + 5) & 7,
            ]
            word = int(hwd.pack_addr_space_cfg(
                spaces[0], spaces[1], spaces[2], spaces[3], spaces[4], spaces[5],
                irq, op_space, opcode,
            ))
            sample_hash = ((sample_hash ^ word) * 16777619) & 0xFFFFFFFF
        self.assertEqual(int(self.probe_fields["pack_hash"], 16), sample_hash)

        # C software descriptor init bytes match Python hwd words/packing.
        set_base_hex = self.probe_fields["set_base_sample"]
        expected_set_base = hwd.pack_hwd_bytes(
            hwd.make_set_base_words(int(hwd.HWD_SPACE_WEIGHTS), golden, 1)
        )
        self.assertEqual(set_base_hex, expected_set_base.hex())
        nop_hex = self.probe_fields["nop_fence_sample"]
        expected_nop = hwd.pack_hwd_bytes(hwd.make_nop_fence_words(0))
        self.assertEqual(nop_hex, expected_nop.hex())
        # Also compare with struct bytes emitted by Python common helper (if same layout).
        self.assertEqual(len(bytes.fromhex(set_base_hex)), int(hwd.HWD_BYTES))
        self.assertEqual(len(bytes.fromhex(nop_hex)), int(hwd.HWD_BYTES))


if __name__ == "__main__":
    unittest.main()
