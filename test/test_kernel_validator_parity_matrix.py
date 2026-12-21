#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P7-W1 full Python/C/kernel/mock descriptor contract parity matrix.

Runs the generated positive/negative descriptor vectors (plus W4 group no-wrap
boundary and offset+span overflow vectors) through:

  * generated Python `evaluate_descriptor` (``compiler/_hw_desc_contract_gen.py``);
  * generated freestanding C header evaluator (`lp_hwd_eval_desc_ex`);
  * kernel wrapper `npu_validate_and_account_desc` from the real
    `driver/kernel/core/npu_graph.c` compiled against the host kernel shim with
    ASAN+UBSAN;
  * `mock_tile_exec` config acceptance/error-class parity.

The generated C harness sweeps DMA widths 16 / 64 / non-pow2 12 where the case
does not pin its own geometry, resolves `nd` fields from each vector's
geometry/dtype_mask/feature_mask_any/onchip_per_core_bytes overrides, and also
checks `GRAPH_CREATE` policy rejects (``num_relocs != 0``, ``OP_SET_BASE``,
``OP_NOP_FENCE``) and multi-descriptor merged features/mask/min-space accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
from pathlib import Path
import shutil
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    AddrSpaceID,
    DMAOpSubMode,
    DescOpcode,
    DType,
    HWOpMode,
    get_build_dir,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from test.harness.validator_sources import _validator_sources  # noqa: E402
from tools import check_layers as cl  # noqa: E402
from test import test_descriptor_contract_gen as dcg  # noqa: E402
from test.test_v4_kernel_graph_and_uapi import (  # noqa: E402
    KDIR,
    REPO_ROOT,
    KernelHostTestBase,
    _run,
)

_INT8 = int(DType.INT8)
_INT4 = int(DType.INT4)
_FULL_FEATS = 0x0F
_DTYPE_MASK = 0x3FE
_DMA_SWEEP = (16, 64, 12)
_WORK = get_build_dir("refactor", "P7", "W1_B", "test_kernel_validator_parity_matrix")


@dataclass(frozen=True)
class MatrixCase:
    name: str
    words: tuple[int, ...]
    overrides: dict
    expected: dict | None = None
    # "normal": execute mock math; "null_resolver": validate then abort in mock
    # resolver (safe config-acceptance probe for huge-k spans); "skip": mock caps
    # cannot represent this geometry (uint8_t tile dims in litenpu_core_caps_t).
    mock_mode: str = "normal"


@dataclass(frozen=True)
class MatrixRow:
    row: int
    case_idx: int
    case: MatrixCase
    dma: int
    inputs: dict


def _build_matrix_cases() -> list[MatrixCase]:
    S_IN = int(AddrSpaceID.INPUT)
    S_W = int(AddrSpaceID.WEIGHTS)
    S_OUT = int(AddrSpaceID.OUTPUT)
    S_LUT = int(AddrSpaceID.LUT)
    S_AUX = int(AddrSpaceID.AUX_KV)

    positives = dcg._build_positive_cases()
    positive_by_name = {name: words for name, words, _ov, _exp in positives}
    negatives = dcg._build_negative_cases(positive_by_name)

    S_ARENA = int(AddrSpaceID.ARENA)

    cases: list[MatrixCase] = []
    for name, words, overrides, expected in positives:
        cases.append(MatrixCase(name, tuple(words), dict(overrides), expected))
    for name, words, overrides, expected in negatives:
        cases.append(MatrixCase(name, tuple(words), dict(overrides), expected))

    # Extra positives: ARENA bindable space routing (space 2) and UINT4 weights.
    arena_words = dcg._desc({
        "flags": dcg._flags(accum_init=True, accum_out=True, per_channel=True,
                            op_mode=0, in_dtype=_INT8, w_dtype=_INT8, out_dtype=_INT8),
        "in_row_stride": 16, "out_row_stride": 16, "k_len": 16,
        "quant_cfg": dcg._quant(),
        "addr_space_cfg": dcg._addr(
            in_space=S_ARENA, weight_space=S_W, epi_space=S_ARENA, out_space=S_OUT,
        ),
    })
    cases.append(MatrixCase("gemm_arena_space_routing", arena_words, {}, None))
    uint4_words = dcg._desc({
        "flags": dcg._flags(op_mode=0, in_dtype=_INT8, w_dtype=int(DType.UINT4),
                            out_dtype=_INT8, modifier_flag=True),
        "in_row_stride": 64, "out_row_stride": 64, "k_len": 32,
        "quant_cfg": dcg._quant(),
        "window_cfg": dcg._window(0, 0, 1, 1, 1, 1, 4 << 4),
        "addr_space_cfg": dcg._addr(
            in_space=S_IN, weight_space=S_W, epi_space=S_LUT, out_space=S_OUT,
        ),
    })
    cases.append(MatrixCase("gemm_w4_uint4_group", uint4_words, {}, None))

    # Extra 1: W4 group-quant k_len near UINT32_MAX (num_grps udiv32 32-bit no-wrap).
    # Accepted across dma16/64/12; mock uses a null resolver so validation is exercised
    # without executing a multi-billion MAC loop.
    w4_huge = dcg._desc({
        "flags": dcg._flags(op_mode=0, in_dtype=_INT8, w_dtype=_INT4,
                            out_dtype=_INT8, modifier_flag=True),
        "in_row_stride": 64, "out_row_stride": 64, "k_len": 0xFFFFFFF0,
        "quant_cfg": dcg._quant(),
        "window_cfg": dcg._window(0, 0, 1, 1, 1, 1, 4 << 4),
        "addr_space_cfg": dcg._addr(
            in_space=S_IN, weight_space=S_W, epi_space=S_LUT, out_space=S_OUT,
        ),
    })
    cases.append(MatrixCase(
        "boundary_w4_group_k_len_fffffff0", w4_huge,
        {"_dma_sweep": True}, mock_mode="null_resolver",
    ))

    # Extra 2: W4 group offset+span u64 overflow boundary (geometry from the kernel
    # harness; tile_n exceeds uint8 caps -> mock skipped; Python/C/kernel must match).
    ov_tbl = {
        16: (0xAAAAAAB0, 0xFFFFFFF8),
        64: (0xAAAAAAC0, 0xFFFFFFE0),
        12: (0xAAAAAAB4, 0xFFFFFFF2),
    }
    for dma, (tn, klen) in ov_tbl.items():
        base_fields = {
            "flags": dcg._flags(op_mode=0, in_dtype=_INT8, w_dtype=_INT4,
                                out_dtype=_INT8, modifier_flag=True),
            "in_row_stride": 64, "out_row_stride": 64, "k_len": klen,
            "quant_cfg": dcg._quant(),
            "window_cfg": 0,
            "addr_space_cfg": dcg._addr(
                in_space=S_IN, weight_space=S_W, epi_space=S_LUT, out_space=S_OUT,
            ),
        }
        geom_ov = {
            "tile_m": 16, "tile_n": tn, "tile_k": 2, "simd_k": 1,
            "lanes_n": dma, "dma_bytes": dma,
        }
        pre_words = dcg._desc(dict(base_fields, weight_base=0))
        cases.append(MatrixCase(
            f"boundary_w4_group_offset_span_precondition_dma{dma}", pre_words,
            dict(geom_ov), {"error": None, "id": None}, mock_mode="skip",
        ))
        ov_words = dcg._desc(dict(base_fields, weight_base=0xFFFFFFFF))
        cases.append(MatrixCase(
            f"neg_w4_group_offset_span_overflow_dma{dma}", ov_words,
            dict(geom_ov), {"error": "EINVAL", "id": "account_weight_overflow"},
            mock_mode="skip",
        ))
    return cases


def _build_rows(cases: list[MatrixCase]) -> list[MatrixRow]:
    geometry_keys = ("tile_m", "tile_n", "tile_k", "simd_k", "lanes_n", "dma_bytes")
    rows: list[MatrixRow] = []
    for ci, mc in enumerate(cases):
        inputs = dcg._case_inputs(mc.overrides)
        if any(k in mc.overrides for k in geometry_keys):
            dmas = [inputs["dma_bytes"]]
        elif mc.overrides.get("_dma_sweep"):
            dmas = list(_DMA_SWEEP)
        else:
            dmas = list(_DMA_SWEEP)
        for dma in dmas:
            row_inputs = dict(inputs)
            row_inputs["dma_bytes"] = dma
            rows.append(MatrixRow(len(rows), ci, mc, dma, row_inputs))
    return rows


def _py_eval(words, inputs: dict, *, check_config: bool | None = None):
    kwargs = {
        "tile_m": inputs["tile_m"], "tile_n": inputs["tile_n"],
        "tile_k": inputs["tile_k"], "simd_k": inputs["simd_k"],
        "lanes_n": inputs["lanes_n"], "dma_bytes": inputs["dma_bytes"],
        "feature_mask": inputs["feature_mask"], "dtype_mask": inputs["dtype_mask"],
        "onchip_bytes": inputs["onchip_bytes"],
        "check_config": inputs["check_config"] if check_config is None else check_config,
    }
    return hwd.evaluate_descriptor(words, **kwargs)


def _err_code(res) -> int:
    if res.ok:
        return 0
    return 1 if res.error == "EINVAL" else 2


def _expected_kernel(words, inputs: dict) -> tuple[int, int, int, tuple[int, ...]]:
    # Kernel descriptor wrapper now covers TILE + generated pseudo descriptors; v1
    # GRAPH_CREATE keeps its TILE-only policy in the separate policy probe below.
    full = _py_eval(words, inputs, check_config=True)
    if full.ok:
        return 0, full.required_features, full.used_space_mask, tuple(full.min_space_bytes[1:7])
    rc = -errno.EACCES if full.error == "EACCES" else -errno.EINVAL
    return rc, 0, 0, (0,) * 6


def _expected_mock(words, inputs: dict, mock_mode: str) -> tuple[int, int]:
    """Expected `(rc, err_mask)` from mock_tile_exec for this row."""
    opcode = hwd.extract_bitfield("addr_space_cfg", "opcode", words[15])
    if opcode != hwd.HWD_DESC_OPCODE_TILE:
        return -12, (1 << 3)  # LITENPU_ERR_HAL_CFG / LITENPU_STATUS_CFG_ERR
    mock_inputs = dict(inputs)
    mock_inputs["check_config"] = True
    # mock_tile_exec treats caps.onchip_bytes == 0 as "optional onchip" (UINT64_MAX).
    if mock_inputs["onchip_bytes"] == 0:
        mock_inputs["onchip_bytes"] = 0xFFFFFFFFFFFFFFFF
    res = _py_eval(words, mock_inputs, check_config=True)
    if res.ok:
        if mock_mode == "null_resolver":
            return -11, (1 << 2)  # LITENPU_ERR_HAL_DMA / LITENPU_STATUS_DMA_ERR
        return 0, 0
    if res.error == "EACCES":
        return -11, (1 << 2)
    return -12, (1 << 3)


def _c_word_array(words) -> str:
    return ", ".join(f"0x{int(w):08x}u" for w in words)


class TestKernelValidatorParityMatrix(KernelHostTestBase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.cases = _build_matrix_cases()
        cls.case_by_name = {c.name: c for c in cls.cases}
        cls.case_index_by_name = {c.name: i for i, c in enumerate(cls.cases)}
        cls.rows = _build_rows(cls.cases)
        cls.rows_by_case = {i: [] for i in range(len(cls.cases))}
        for r in cls.rows:
            cls.rows_by_case[r.case_idx].append(r)
        cls.out = cls._build_run_kernel(
            "kernel_parity_matrix", cls._generate_kernel_harness(),
        )
        cls.h_lines = cls._parse_h_lines(cls.out)
        cls.k_lines = cls._parse_k_lines(cls.out)
        cls.policy = cls._parse_policy_lines(cls.out)
        cls.mock_out = cls._run_mock_harness()
        cls.m_lines = cls._parse_m_lines(cls.mock_out)

    @classmethod
    def _build_run_kernel(cls, name: str, source: str) -> str:
        src = cls.work / f"{name}.c"
        src.write_text(source, encoding="utf-8")
        exe = cls.work / name
        san = cls._sanitizer_flags()
        cmd = (cls.cc + ["-g", "-O1", "-Wall", "-Wextra",
                         "-Wno-unused-function", "-Wno-unused-parameter",
                         "-Wno-format"] + san + cls.kflags + [str(src), "-o", str(exe)])
        proc = _run(cmd)
        if proc.returncode != 0:
            raise AssertionError(
                f"compile {name} failed:\n{proc.stdout}{proc.stderr}"
            )
        run = _run([str(exe)])
        if run.returncode != 0 or "RESULT OK" not in run.stdout:
            raise AssertionError(
                f"{name} failed rc={run.returncode}:\n{run.stdout}{run.stderr}"
            )
        return run.stdout

    @classmethod
    def _generate_kernel_harness(cls) -> str:
        lines = [
            '#include "npu_graph.c"',
            '#include <stdio.h>',
            'unsigned long jiffies;',
            'void npu_file_put(struct npu_file *nf) { (void)nf; }',
            'struct mrow {',
            '    uint32_t row;',
            '    uint32_t words[16];',
            '    uint32_t tm, tn, tk, simd, lanes, dma;',
            '    uint32_t feat, dt;',
            '    uint64_t onchip;',
            '    uint32_t check_cfg;',
            '};',
            'static const struct mrow g_rows[] = {',
        ]
        for r in cls.rows:
            inp = r.inputs
            lines.append(
                f'    {{ {r.row}u, {{{_c_word_array(r.case.words)}}}, '
                f'{inp["tile_m"]}u, {inp["tile_n"]}u, {inp["tile_k"]}u, '
                f'{inp["simd_k"]}u, {inp["lanes_n"]}u, {inp["dma_bytes"]}u, '
                f'{inp["feature_mask"]}u, {inp["dtype_mask"]}u, '
                f'{inp["onchip_bytes"]}ULL, {1 if inp["check_config"] else 0}u }},'
            )
        lines += [
            '};',
        ]
        # Policy / merge probe descriptors (valid TILE / pseudo ops / merge pair).
        valid_names = ("gemm_w8", "lut_act", "layernorm_per_channel")
        for name in valid_names:
            words = cls.case_by_name[name].words
            sanitized = name.upper()
            lines.append(
                f'static const uint32_t POLICY_{sanitized}[16] = {{{_c_word_array(words)}}};'
            )
        lines += [
            'static void policy_create(struct npu_file *nf, const uint32_t *descs,',
            '                          uint32_t n, uint32_t num_relocs, uint32_t flags,',
            '                          uint32_t req_feats, const char *tag, int inspect)',
            '{',
            '    struct npu_ioc_graph_create ioc;',
            '    struct npu_ioc_graph_destroy di;',
            '    struct npu_graph *g;',
            '    long rc;',
            '    long drc = 0;',
            '    memset(&ioc, 0, sizeof(ioc));',
            '    ioc.num_descs = n;',
            '    ioc.descs_ptr = (uint64_t)(uintptr_t)descs;',
            '    ioc.num_relocs = num_relocs;',
            '    ioc.relocs_ptr = num_relocs ? 0x1234ULL : 0ULL;',
            '    ioc.flags = flags;',
            '    ioc.required_features = req_feats;',
            '    rc = npu_ioctl_graph_create(nf, (unsigned long)&ioc);',
            '    printf("POLICY %s %ld %u %d\\n", tag, rc, ioc.used_space_mask,',
            '           ioc.graph_handle != 0u ? 1 : 0);',
            '    if (rc == 0 && ioc.graph_handle != 0u) {',
            '        if (inspect) {',
            '            g = idr_find(&nf->nd->graph_idr, ioc.graph_handle);',
            '            if (g != NULL) {',
            '                printf("MERGE %s 0 %u %u", tag, g->required_features,',
            '                       g->used_space_mask);',
            '                for (int k = 1; k <= 6; ++k)',
            '                    printf(" %llu",',
            '                           (unsigned long long)g->min_space_bytes[k]);',
            '                printf("\\n");',
            '            } else {',
            '                printf("MERGE %s -1 0 0 0 0 0 0 0 0\\n", tag);',
            '            }',
            '        }',
            '        memset(&di, 0, sizeof(di));',
            '        di.graph_handle = ioc.graph_handle;',
            '        drc = npu_ioctl_graph_destroy(nf, (unsigned long)&di);',
            '    }',
            '    printf("DESTROY %s %ld\\n", tag, drc);',
            '}',
            '',
            'static void run_policy_probe(void)',
            '{',
            '    struct npu_dev nd;',
            '    struct npu_file nf;',
            '    uint32_t sb[16];',
            '    uint32_t nfence[16];',
            '    uint32_t merge[2][16];',
            '    memset(&nd, 0, sizeof(nd));',
            '    memset(&nf, 0, sizeof(nf));',
            '    nd.tile_m = 16u; nd.tile_n = 16u; nd.tile_k = 16u;',
            '    nd.simd_k = 8u; nd.lanes_n = 8u; nd.dma_bytes = 16u;',
            '    nd.feature_mask_any = 0x0Fu;',
            '    nd.dtype_mask = 0x3FEu;',
            '    nd.onchip_per_core_bytes = 0x10000ULL;',
            '    mutex_init(&nd.obj_lock);',
            '    idr_init(&nd.graph_idr);',
            '    kref_init(&nf.refcount);',
            '    nf.nd = &nd;',
            '    INIT_LIST_HEAD(&nf.graph_list);',
            '    lp_hwd_desc_make_set_base(sb, 2u, 0x123456789ABCDEF0ULL, 0u);',
            '    lp_hwd_desc_make_nop_fence(nfence, 0u);',
            '    memcpy(merge[0], POLICY_LUT_ACT, sizeof(merge[0]));',
            '    memcpy(merge[1], POLICY_LAYERNORM_PER_CHANNEL, sizeof(merge[1]));',
            '    policy_create(&nf, POLICY_GEMM_W8, 1u, 0u, 0u, 0u, "valid_tile", 0);',
            '    policy_create(&nf, POLICY_GEMM_W8, 1u, 1u, 0u, 0u, "num_relocs_nonzero", 0);',
            '    policy_create(&nf, POLICY_GEMM_W8, 1u, 0u, 1u, 0u, "flags_nonzero", 0);',
            '    policy_create(&nf, POLICY_GEMM_W8, 0u, 0u, 0u, 0u, "zero_descs", 0);',
            '    policy_create(&nf, sb, 1u, 0u, 0u, 0u, "op_set_base", 0);',
            '    policy_create(&nf, nfence, 1u, 0u, 0u, 0u, "op_nop_fence", 0);',
            '    policy_create(&nf, &merge[0][0], 2u, 0u, 0u, 0u, "merge_lut_ln", 1);',
            '    npu_graph_release_file(&nf);',
            '}',
            '',
            'int main(void)',
            '{',
            '    size_t i;',
            '    int k;',
            '    for (i = 0; i < sizeof(g_rows) / sizeof(g_rows[0]); ++i) {',
            '        const struct mrow *r = &g_rows[i];',
            '        lp_hwd_eval_inputs_t in;',
            '        lp_hwd_eval_result_t res;',
            '        struct npu_dev nd;',
            '        struct npu_graph g;',
            '        litenpu_hw_tile_desc_t d;',
            '        uint32_t feats = 0u;',
            '        int hrc, krc;',
            '        in.tile_m = r->tm; in.tile_n = r->tn; in.tile_k = r->tk;',
            '        in.simd_k = r->simd; in.lanes_n = r->lanes; in.dma_bytes = r->dma;',
            '        in.feature_mask = r->feat; in.dtype_mask = r->dt;',
            '        in.onchip_bytes = r->onchip;',
            '        hrc = lp_hwd_eval_desc_ex(r->words, &in, &res,',
            '            r->check_cfg ? LP_HWD_EVAL_FLAG_CHECK_CONFIG : 0u);',
            '        printf("H %u %d %d %d %d %d %u %u %u", (unsigned)r->row, hrc,',
            '               (int)res.error_code, (int)res.selected_desc_opcode,',
            '               (int)res.selected_op_mode, (int)res.selected_submode,',
            '               res.required_features, res.used_space_mask,',
            '               res.used_operands);',
            '        for (k = 0; k < 6; ++k) {',
            '            printf(" %u:%llu:%llu:%llu:%u",',
            '                   (unsigned)res.operand_space[k],',
            '                   (unsigned long long)res.operand_offset[k],',
            '                   (unsigned long long)res.operand_span[k],',
            '                   (unsigned long long)res.operand_align[k],',
            '                   (unsigned)((res.used_operands >> k) & 1u));',
            '        }',
            '        for (k = 0; k < 8; ++k)',
            '            printf(" %llu", (unsigned long long)res.min_space_bytes[k]);',
            '        printf("\\n");',
            '        memset(&nd, 0, sizeof(nd));',
            '        memset(&g, 0, sizeof(g));',
            '        nd.tile_m = r->tm; nd.tile_n = r->tn; nd.tile_k = r->tk;',
            '        nd.simd_k = r->simd; nd.lanes_n = r->lanes; nd.dma_bytes = r->dma;',
            '        nd.feature_mask_any = r->feat; nd.dtype_mask = r->dt;',
            '        nd.onchip_per_core_bytes = r->onchip;',
            '        memcpy(&d, r->words, sizeof(d));',
            '        krc = npu_validate_and_account_desc(&nd, &g, &d, &feats);',
            '        printf("K %u %d %u %u", (unsigned)r->row, krc, feats,',
            '               g.used_space_mask);',
            '        for (k = 1; k <= 6; ++k)',
            '            printf(" %llu", (unsigned long long)g.min_space_bytes[k]);',
            '        printf("\\n");',
            '    }',
            '    run_policy_probe();',
            '    printf("RESULT OK\\n");',
            '    return 0;',
            '}',
        ]
        return "\n".join(lines) + "\n"

    @classmethod
    def _run_mock_harness(cls) -> str:
        lines = [
            '#include "mock_tile_exec.h"',
            '#include <stdio.h>',
            '#include <string.h>',
            'static uint8_t g_mock_buf[1024u * 1024u];',
            'static void *mock_resolve(void *ctx, uint32_t cid, uint8_t sp, uint32_t off,',
            '                          uint64_t bytes, bool wr, uint32_t *err)',
            '{',
            '    (void)ctx; (void)cid; (void)sp; (void)off; (void)bytes; (void)wr;',
            '    if (err != (uint32_t *)0) { *err = 0u; }',
            '    return (void *)g_mock_buf;',
            '}',
            'static void *mock_resolve_null(void *ctx, uint32_t cid, uint8_t sp, uint32_t off,',
            '                               uint64_t bytes, bool wr, uint32_t *err)',
            '{',
            '    (void)ctx; (void)cid; (void)sp; (void)off; (void)bytes; (void)wr;',
            '    if (err != (uint32_t *)0) { *err = 0u; }',
            '    return (void *)0;',
            '}',
            'struct mrow {',
            '    uint32_t row;',
            '    uint32_t words[16];',
            '    uint8_t tm, tn, tk, simd, lanes, dma;',
            '    uint32_t feat, dt;',
            '    uint64_t onchip;',
            '    uint32_t null_resolver;',
            '};',
            'static const struct mrow g_rows[] = {',
        ]
        mock_rows = [r for r in cls.rows if r.case.mock_mode != "skip"]
        for r in mock_rows:
            inp = r.inputs
            for key in ("tile_m", "tile_n", "tile_k", "simd_k", "lanes_n", "dma_bytes"):
                if not 0 <= int(inp[key]) <= 255:
                    raise AssertionError(
                        f"mock caps field {key}={inp[key]} exceeds uint8 for {r.case.name}"
                    )
            lines.append(
                f'    {{ {r.row}u, {{{_c_word_array(r.case.words)}}}, '
                f'{inp["tile_m"]}u, {inp["tile_n"]}u, {inp["tile_k"]}u, '
                f'{inp["simd_k"]}u, {inp["lanes_n"]}u, {inp["dma_bytes"]}u, '
                f'{inp["feature_mask"]}u, {inp["dtype_mask"]}u, '
                f'{inp["onchip_bytes"]}ULL, '
                f'{1 if r.case.mock_mode == "null_resolver" else 0}u }},'
            )
        lines += [
            '};',
            'int main(void)',
            '{',
            '    size_t i;',
            '    int k;',
            '    for (i = 0; i < sizeof(g_rows) / sizeof(g_rows[0]); ++i) {',
            '        const struct mrow *r = &g_rows[i];',
            '        litenpu_core_caps_t caps;',
            '        litenpu_hw_tile_desc_t d;',
            '        litenpu_mock_tile_state_t st;',
            '        uint32_t err = 0u;',
            '        uint32_t cyc = 0u;',
            '        int rc;',
            '        memset(&caps, 0, sizeof(caps));',
            '        caps.abi_version = 3u; caps.num_engines = 1u;',
            '        caps.phys_addr_bits = 48u;',
            '        caps.simd_k = r->simd; caps.lanes_n = r->lanes;',
            '        caps.dma_bytes = r->dma; caps.tile_m = r->tm;',
            '        caps.tile_n = r->tn; caps.tile_k = r->tk;',
            '        caps.dtype_mask = r->dt; caps.feature_mask = r->feat;',
            '        caps.onchip_bytes = r->onchip;',
            '        memcpy(&d, r->words, sizeof(d));',
            '        for (k = 0; k < 4096; ++k) { g_mock_buf[k] = 0u; }',
            '        litenpu_mock_tile_state_reset(&st, false);',
            '        rc = litenpu_mock_exec_tile_desc(&st, &caps, 0u, &d,',
            '               r->null_resolver ? mock_resolve_null : mock_resolve,',
            '               0, &err, &cyc);',
            '        printf("M %u %d %u\\n", (unsigned)r->row, rc, err);',
            '    }',
            '    printf("RESULT OK\\n");',
            '    return 0;',
            '}',
        ]
        source = "\n".join(lines) + "\n"
        src_path = cls.work / "mock_parity_probe.c"
        exe_path = cls.work / "mock_parity_probe"
        src_path.write_text(source, encoding="utf-8")
        cmd = (cls.cc + ["-std=gnu99", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
                         "-g", "-O1", "-Wall", "-Wextra", "-Werror"]
               + cls._sanitizer_flags()
               + [f"-I{REPO_ROOT / 'driver' / 'include' / 'internal'}",
                  f"-I{REPO_ROOT / 'driver' / 'include'}",
                  f"-I{REPO_ROOT / 'driver' / 'common'}",
                  f"-I{REPO_ROOT / 'driver' / 'backends'}",
                  str(src_path),
                  str(REPO_ROOT / "driver" / "backends" / "mock_tile_exec.c"),
                  "-o", str(exe_path)])
        proc = _run(cmd)
        if proc.returncode != 0:
            raise AssertionError(
                f"mock parity probe compile failed:\n{proc.stdout}{proc.stderr}"
            )
        run = _run([str(exe_path)])
        if run.returncode != 0 or "RESULT OK" not in run.stdout:
            raise AssertionError(
                f"mock parity probe failed rc={run.returncode}:\n{run.stdout}{run.stderr}"
            )
        return run.stdout

    @staticmethod
    def _parse_h_lines(out: str) -> dict[int, dict]:
        parsed: dict[int, dict] = {}
        for line in out.splitlines():
            if not line.startswith("H "):
                continue
            parts = line.split()
            parsed[int(parts[1])] = {
                "rc": int(parts[2]),
                "error_code": int(parts[3]),
                "desc_opcode": int(parts[4]),
                "op_mode": int(parts[5]),
                "submode": int(parts[6]),
                "required_features": int(parts[7]),
                "used_space_mask": int(parts[8]),
                "used_operands": int(parts[9]),
                "operand_tokens": parts[10:16],
                "min_space_bytes": tuple(int(x) for x in parts[16:24]),
            }
        return parsed

    @staticmethod
    def _parse_k_lines(out: str) -> dict[int, dict]:
        parsed: dict[int, dict] = {}
        for line in out.splitlines():
            if not line.startswith("K "):
                continue
            parts = line.split()
            parsed[int(parts[1])] = {
                "rc": int(parts[2]),
                "feats": int(parts[3]),
                "mask": int(parts[4]),
                "min": tuple(int(x) for x in parts[5:11]),
            }
        return parsed

    @staticmethod
    def _parse_m_lines(out: str) -> dict[int, tuple[int, int]]:
        parsed: dict[int, tuple[int, int]] = {}
        for line in out.splitlines():
            if not line.startswith("M "):
                continue
            parts = line.split()
            parsed[int(parts[1])] = (int(parts[2]), int(parts[3]))
        return parsed

    @staticmethod
    def _parse_policy_lines(out: str) -> dict[str, dict]:
        parsed: dict[str, dict] = {}
        for line in out.splitlines():
            parts = line.split()
            if parts[:1] == ["POLICY"]:
                tag = parts[1]
                parsed.setdefault(tag, {})["policy"] = {
                    "rc": int(parts[2]),
                    "mask": int(parts[3]),
                    "handle_nonzero": bool(int(parts[4])),
                }
            elif parts[:1] == ["DESTROY"]:
                parsed.setdefault(parts[1], {})["destroy_rc"] = int(parts[2])
            elif parts[:1] == ["MERGE"]:
                parsed.setdefault(parts[1], {})["merge"] = {
                    "rc": int(parts[2]),
                    "feats": int(parts[3]),
                    "mask": int(parts[4]),
                    "min": tuple(int(x) for x in parts[5:11]),
                }
        return parsed

    # --- Parity assertions ----------------------------------------------------------------------

    def test_huge_k_group_no_wrap_boundary(self):
        mc = self.case_by_name["boundary_w4_group_k_len_fffffff0"]
        rows = self.rows_by_case[self.case_index_by_name[mc.name]]
        self.assertEqual([r.dma for r in rows], [16, 64, 12])
        for r in rows:
            with self.subTest(dma=r.dma):
                res = _py_eval(mc.words, r.inputs)
                self.assertTrue(res.ok, f"{res.error} {res.error_id}")
                self.assertEqual(res.required_features, 8)  # LOWBIT only (modifier W4)
                # Explicit W4 group span formula: num_grps * align(2*tn, dma) + num_kt * (tn*tk/2).
                k_len = 0xFFFFFFF0
                group_size = r.inputs["tile_k"] << 4
                num_grps = 1 + (k_len - 1) // group_size
                hdr = ((2 * r.inputs["tile_n"] + r.dma - 1) // r.dma) * r.dma
                ktile = (r.inputs["tile_n"] * r.inputs["tile_k"]) >> 1
                expect_w = num_grps * hdr + (k_len // r.inputs["tile_k"]) * ktile
                self.assertEqual(res.min_space_bytes[1], expect_w)
                self.assertGreater(expect_w, 0xFFFFFFFF)
                c = self.h_lines[r.row]
                self.assertEqual(c["rc"], 0)
                self.assertEqual(c["error_code"], 0)
                self.assertEqual(c["required_features"], res.required_features)
                self.assertEqual(c["used_space_mask"], res.used_space_mask)
                self.assertEqual(c["min_space_bytes"], tuple(res.min_space_bytes))
                weight_token = c["operand_tokens"][1].split(":")
                self.assertEqual(int(weight_token[2]), expect_w)
                k = self.k_lines[r.row]
                self.assertEqual(k["rc"], 0)
                self.assertEqual(k["feats"], res.required_features)
                self.assertEqual(k["mask"], res.used_space_mask)
                self.assertEqual(k["min"], tuple(res.min_space_bytes[1:7]))
                # Mock config acceptance via null resolver (no huge MAC loop): HAL_DMA, not CFG.
                mrc, merr = self.m_lines[r.row]
                self.assertEqual(mrc, -11)
                self.assertTrue(merr & (1 << 2))
                self.assertFalse(merr & (1 << 3))

    def test_offset_span_overflow_boundary(self):
        for dma in (16, 64, 12):
            with self.subTest(dma=dma):
                pre_name = f"boundary_w4_group_offset_span_precondition_dma{dma}"
                ov_name = f"neg_w4_group_offset_span_overflow_dma{dma}"
                pre_c = self.case_by_name[pre_name]
                ov_c = self.case_by_name[ov_name]
                pre_row = self.rows_by_case[self.case_index_by_name[pre_name]][0]
                ov_row = self.rows_by_case[self.case_index_by_name[ov_name]][0]
                self.assertEqual(pre_row.dma, dma)
                self.assertEqual(ov_row.dma, dma)
                pre_res = _py_eval(pre_c.words, pre_row.inputs)
                self.assertTrue(pre_res.ok, f"{pre_res.error} {pre_res.error_id}")
                self.assertGreater(pre_res.min_space_bytes[1], 0xFFFFFFFF00000000)
                self.assertEqual(self.h_lines[pre_row.row]["rc"], 0)
                self.assertEqual(self.h_lines[pre_row.row]["min_space_bytes"],
                                 tuple(pre_res.min_space_bytes))
                self.assertEqual(self.k_lines[pre_row.row]["rc"], 0)
                self.assertEqual(self.k_lines[pre_row.row]["min"],
                                 tuple(pre_res.min_space_bytes[1:7]))
                ov_res = _py_eval(ov_c.words, ov_row.inputs)
                self.assertFalse(ov_res.ok)
                self.assertEqual(ov_res.error, "EINVAL")
                self.assertEqual(ov_res.error_id, "account_weight_overflow")
                self.assertEqual(self.h_lines[ov_row.row]["rc"], 1)
                self.assertEqual(self.h_lines[ov_row.row]["error_code"], 1)
                self.assertEqual(self.k_lines[ov_row.row]["rc"], -errno.EINVAL)
                self.assertNotIn(pre_row.row, self.m_lines)
                self.assertNotIn(ov_row.row, self.m_lines)

    def test_python_c_header_evaluator_parity_all_rows(self):
        self.assertEqual(set(self.h_lines), {r.row for r in self.rows})
        for r in self.rows:
            with self.subTest(case=r.case.name, dma=r.dma):
                res = _py_eval(r.case.words, r.inputs)
                c = self.h_lines[r.row]
                exp_rc = _err_code(res)
                self.assertEqual(c["rc"], exp_rc)
                self.assertEqual(c["error_code"], exp_rc)
                self.assertEqual(c["required_features"], res.required_features)
                self.assertEqual(c["used_space_mask"], res.used_space_mask)
                self.assertEqual(c["min_space_bytes"], tuple(res.min_space_bytes))
                exp_desc = (-1 if res.selected_desc_opcode is None
                            else int(DescOpcode[res.selected_desc_opcode]))
                exp_op = (-1 if res.selected_op_mode is None
                          else int(HWOpMode[res.selected_op_mode]))
                exp_sub = (-1 if res.selected_submode is None
                           else int(DMAOpSubMode[res.selected_submode]))
                self.assertEqual(c["desc_opcode"], exp_desc)
                if res.error_id == "unknown_dma_submode":
                    # Generated C clears selected_op_mode when op/submode rule lookup fails;
                    # Python keeps the selected DMA mode name on this diagnostic-only error.
                    self.assertEqual(c["op_mode"], -1)
                    self.assertEqual(c["submode"], -1)
                else:
                    self.assertEqual(c["op_mode"], exp_op)
                    self.assertEqual(c["submode"], exp_sub)
                exp_used = 0
                for role_idx, role in enumerate(hwd._HWD_OPERAND_ROLES):
                    rr = res.operands[role]
                    token = f"{rr.space}:{rr.offset}:{rr.span}:{rr.align}:{1 if rr.used else 0}"
                    self.assertEqual(c["operand_tokens"][role_idx], token)
                    if rr.used:
                        exp_used |= 1 << role_idx
                self.assertEqual(c["used_operands"], exp_used)

    def test_kernel_wrapper_parity_all_rows(self):
        self.assertEqual(set(self.k_lines), {r.row for r in self.rows})
        self.assertEqual({r.dma for r in self.rows}, {16, 64, 12})
        for r in self.rows:
            with self.subTest(case=r.case.name, dma=r.dma):
                exp_rc, exp_feats, exp_mask, exp_min = _expected_kernel(
                    r.case.words, r.inputs
                )
                k = self.k_lines[r.row]
                self.assertEqual(k["rc"], exp_rc)
                self.assertEqual(k["feats"], exp_feats)
                self.assertEqual(k["mask"], exp_mask)
                self.assertEqual(k["min"], exp_min)
                # Deterministic errno mapping: only 0 / -EINVAL / -EACCES.
                self.assertIn(k["rc"], (0, -errno.EINVAL, -errno.EACCES))
                if k["rc"] != 0:
                    self.assertEqual((k["feats"], k["mask"], k["min"]),
                                     (0, 0, (0,) * 6))

    def test_negative_matrix_base_expected_errors(self):
        for ci, mc in enumerate(self.cases):
            if mc.expected is None or "error" not in mc.expected:
                continue
            base_inputs = dcg._case_inputs(mc.overrides)
            rows = self.rows_by_case[ci]
            base_rows = [
                r for r in rows
                if r.inputs["dma_bytes"] == base_inputs["dma_bytes"]
                and all(r.inputs[k] == base_inputs[k]
                        for k in ("tile_m", "tile_n", "tile_k", "simd_k", "lanes_n"))
            ]
            self.assertTrue(base_rows, mc.name)
            r = base_rows[0]
            with self.subTest(case=mc.name):
                res = _py_eval(mc.words, base_inputs)
                exp = mc.expected
                if exp["error"] is None:
                    self.assertTrue(res.ok, f"{mc.name}: {res.error} {res.error_id}")
                else:
                    self.assertFalse(res.ok, f"{mc.name} unexpectedly accepted")
                    self.assertEqual(res.error, exp["error"])
                    if exp["id"] is not None:
                        self.assertEqual(res.error_id, exp["id"])
                    # Kernel/C parity already checked; verify errno mapping here too.
                    k = self.k_lines[r.row]
                    exp_rc = -errno.EACCES if exp["error"] == "EACCES" else -errno.EINVAL
                    self.assertEqual(k["rc"], exp_rc)

    def test_mock_tile_exec_config_acceptance_parity(self):
        expected_mock_rows = {r.row for r in self.rows if r.case.mock_mode != "skip"}
        self.assertEqual(set(self.m_lines), expected_mock_rows)
        for r in self.rows:
            if r.case.mock_mode == "skip":
                self.assertNotIn(r.row, self.m_lines)
                continue
            with self.subTest(case=r.case.name, dma=r.dma):
                exp_rc, exp_err = _expected_mock(
                    r.case.words, r.inputs, r.case.mock_mode
                )
                rc, err = self.m_lines[r.row]
                self.assertEqual(rc, exp_rc)
                if exp_rc == 0:
                    self.assertEqual(err, 0)
                elif exp_rc == -12:
                    self.assertTrue(err & (1 << 3), hex(err))
                elif exp_rc == -11:
                    self.assertTrue(err & (1 << 2), hex(err))
                    self.assertFalse(err & (1 << 3), hex(err))

    def test_desc_pseudo_op_kernel_wrapper_and_unknown_rejects(self):
        # P7-W2: the table-driven wrapper accepts generated pseudo descriptors;
        # v1 GRAPH_CREATE retains its TILE-only policy in the policy probe below.
        for name in ("op_set_base", "op_nop_fence"):
            ci = self.case_index_by_name[name]
            rows = self.rows_by_case[ci]
            self.assertTrue(rows, name)
            for r in rows:
                with self.subTest(case=name, dma=r.dma):
                    k = self.k_lines[r.row]
                    self.assertEqual(k["rc"], 0)
                    self.assertEqual((k["feats"], k["mask"], k["min"]),
                                     (0, 0, (0,) * 6))
        ci = self.case_index_by_name["neg_unknown_desc_opcode"]
        rows = self.rows_by_case[ci]
        self.assertTrue(rows)
        for r in rows:
            with self.subTest(case="neg_unknown_desc_opcode", dma=r.dma):
                k = self.k_lines[r.row]
                self.assertEqual(k["rc"], -errno.EINVAL)
                self.assertEqual((k["feats"], k["mask"], k["min"]),
                                 (0, 0, (0,) * 6))

    def test_graph_create_policy_and_merged_accounting(self):
        self.assertEqual(self.policy["valid_tile"]["policy"]["rc"], 0)
        self.assertTrue(self.policy["valid_tile"]["policy"]["handle_nonzero"])
        self.assertEqual(self.policy["valid_tile"]["destroy_rc"], 0)
        gemm = self.case_by_name["gemm_w8"]
        gemm_res = _py_eval(gemm.words, dcg._case_inputs(gemm.overrides))
        self.assertTrue(gemm_res.ok)
        self.assertEqual(self.policy["valid_tile"]["policy"]["mask"],
                         gemm_res.used_space_mask)
        for tag in ("num_relocs_nonzero", "flags_nonzero", "zero_descs",
                    "op_set_base", "op_nop_fence"):
            with self.subTest(policy=tag):
                self.assertEqual(self.policy[tag]["policy"]["rc"], -errno.EINVAL)
                self.assertFalse(self.policy[tag]["policy"]["handle_nonzero"])
                self.assertEqual(self.policy[tag]["destroy_rc"], 0)
        # Multi-descriptor merge: LUT_ACT + LAYERNORM per-channel at dma16.
        merge = self.policy["merge_lut_ln"]
        self.assertEqual(merge["policy"]["rc"], 0)
        self.assertEqual(merge["destroy_rc"], 0)
        self.assertEqual(merge["merge"]["rc"], 0)
        r_lut = _py_eval(
            self.case_by_name["lut_act"].words,
            dcg._case_inputs(self.case_by_name["lut_act"].overrides),
        )
        r_ln = _py_eval(
            self.case_by_name["layernorm_per_channel"].words,
            dcg._case_inputs(self.case_by_name["layernorm_per_channel"].overrides),
        )
        self.assertTrue(r_lut.ok and r_ln.ok)
        self.assertEqual(merge["merge"]["feats"],
                         r_lut.required_features | r_ln.required_features)
        self.assertEqual(merge["merge"]["mask"],
                         r_lut.used_space_mask | r_ln.used_space_mask)
        exp_min = tuple(
            max(r_lut.min_space_bytes[sp], r_ln.min_space_bytes[sp])
            for sp in range(1, 7)
        )
        self.assertEqual(merge["merge"]["min"], exp_min)
        self.assertEqual(merge["policy"]["mask"],
                         r_lut.used_space_mask | r_ln.used_space_mask)


class TestKernelValidatorMatrixMetadata(unittest.TestCase):
    def test_matrix_covers_all_ops_submodes_pseudo_ops_and_negative_categories(self):
        cases = _build_matrix_cases()
        positive = [c for c in cases if not c.name.startswith(("neg_", "boundary_"))]
        # Positive generated vectors cover every HWOpMode, DMA submode, and desc pseudo op.
        seen_ops: set[int] = set()
        seen_subs: set[int] = set()
        seen_desc: set[int] = set()
        for c in positive:
            desc_code = hwd.extract_bitfield("addr_space_cfg", "opcode", c.words[15])
            seen_desc.add(desc_code)
            if desc_code != hwd.HWD_DESC_OPCODE_TILE:
                continue
            op = hwd.extract_bitfield("flags", "op_mode", c.words[0])
            seen_ops.add(op)
            if op == int(HWOpMode.DMA_2D_OP):
                seen_subs.add(hwd.extract_bitfield("window_cfg", "aux", c.words[12]) & 0xFF)
        self.assertEqual(seen_ops, {int(m) for m in HWOpMode})
        self.assertEqual(seen_subs, {int(s) for s in DMAOpSubMode})
        self.assertEqual(seen_desc, {int(DescOpcode.TILE),
                                     int(DescOpcode.OP_SET_BASE),
                                     int(DescOpcode.OP_NOP_FENCE)})
        # Flag/dtype/space coverage across the matrix.
        seen_flags: set[str] = set()
        in_dtypes: set[int] = set()
        w_dtypes: set[int] = set()
        seen_spaces: set[int] = set()
        flag_names = ("accum_init", "accum_out", "per_channel", "fused_lut",
                      "asym_w_zp", "modifier", "spatial_im2col")
        for c in cases:
            w15 = c.words[15]
            for role in ("in_space", "weight_space", "epi_space", "out_space",
                         "in2_space", "lut_space"):
                seen_spaces.add(hwd.extract_bitfield("addr_space_cfg", role, w15))
        for c in positive:
            if hwd.extract_bitfield("addr_space_cfg", "opcode", c.words[15]) != 0:
                continue
            fl = hwd.unpack_field_word("flags", c.words[0])
            for name in flag_names:
                if fl.get(name):
                    seen_flags.add(name)
            in_dtypes.add(int(fl["in_dtype"]))
            w_dtypes.add(int(fl["w_dtype"]))
        self.assertEqual(seen_flags, set(flag_names))
        self.assertTrue({int(DType.INT8), int(DType.UINT8)}.issubset(in_dtypes))
        self.assertTrue({int(DType.INT8), int(DType.INT4),
                         int(DType.UINT4)}.issubset(w_dtypes))
        self.assertEqual(seen_spaces, set(range(8)))
        neg_names = {c.name for c in cases if c.name.startswith("neg_")}
        required_neg_substrings = (
            "reserved", "unknown_desc_opcode", "unknown_op_mode",
            "unknown_submode", "bad_in_dtype", "bad_w_dtype",
            "k_len_zero", "k_len_not_multiple", "stride_unaligned",
            "span_overflow", "cblks_overflow", "feature_missing",
            "zero_dtype_mask", "raw_space", "raw_out_space",
            "raw_lut_space", "onchip_capacity_zero", "onchip_offset_overflow",
            "resize_pixel_bound", "resize_zero_scale", "layernorm_",
            "rmsnorm_", "softmax_", "spatial_", "w4_geometry",
            "group_shift_range", "set_base_space7", "gather_",
        )
        for needle in required_neg_substrings:
            with self.subTest(needle=needle):
                self.assertTrue(
                    any(needle in n for n in neg_names),
                    f"negative matrix missing {needle!r}: {sorted(neg_names)}",
                )

    def test_kernel_sources_have_no_compiler_runtime_runner_adapter_dependencies(self):
        forbidden_tokens = (
            "compiler/", "litenpu_runner", "litenpu_session", "litenpu_runtime",
            "litenpu_cmd_builder", "litenpu_diag", "litenpu_cpu_fallback",
            "litenpu_emitter", "adapters/", "litenpu_ort", "litenpu_et_backend",
        )
        forbidden_include_tokens = forbidden_tokens + (
            "backend_mock", "mock_tile_exec", "litenpu_backend.h",
        )
        include_re = cl._INCLUDE_RE
        kernel_files = sorted(
            p for p in (KDIR / "core").glob("*.[ch]")
        ) + sorted(
            p for p in (KDIR / "bus").glob("*.[ch]")
        ) + sorted(
            p for p in (KDIR / "include" / "uapi").glob("*.h")
        )
        self.assertGreaterEqual(len(kernel_files), 5)
        all_text = ""
        for path in kernel_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            all_text += text
            for lineno, line in enumerate(text.splitlines(), 1):
                match = include_re.match(line)
                if not match:
                    continue
                inc = match.group(1)
                with self.subTest(path=rel, line=lineno, include=inc):
                    for tok in forbidden_include_tokens:
                        self.assertNotIn(tok, inc)
            # Boundary scanners must report zero kernel violations. P7.S2 removed
            # npu_queue.c's litenpu_internal.h include and its legacy baseline
            # exception; kernel core/bus direct includes now use the explicit
            # kernel-shared allowlist and private scheduler/runner/session headers
            # remain forbidden.
            for v in cl.scan_c_source(rel, text, root=REPO_ROOT):
                self.assertNotIn(v.rule, (
                    cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
                    cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE,
                    cl.KERNEL_OP_BRANCH_RULE,
                    cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                    cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                ), f"{rel}:{v.line}: [{v.rule}] {v.message}")
        for tok in forbidden_tokens:
            with self.subTest(source_contains=tok):
                self.assertNotIn(tok, all_text)
        # Makefile stages only kernel core + the kernel-shared common subset.
        mk = (KDIR / "Makefile").read_text(encoding="utf-8")
        self.assertIn("LITENPU_DRIVER_KERNEL_SHARED_SRCS", mk)
        self.assertNotIn("LITENPU_DRIVER_COMMON_SRCS", mk)
        for tok in ("compiler/", "adapters/", "litenpu_runner", "litenpu_session"):
            self.assertNotIn(tok, mk)

    def test_p7s1_shared_reloc_binding_helper_kernel_subset_and_delegation(self):
        sources_mk = (REPO_ROOT / "driver" / "sources.mk").read_text(encoding="utf-8")
        kernel_shared = sources_mk.split(
            "LITENPU_DRIVER_KERNEL_SHARED_SRCS :=", 1
        )[1].split("LITENPU_DRIVER_KERNEL_SHARED_HDRS", 1)[0]
        self.assertIn("common/litenpu_reloc_binding.c", kernel_shared)
        npu_drv = (KDIR / "core" / "npu_drv.h").read_text(encoding="utf-8")
        self.assertIn('#include "litenpu_reloc_binding.h"', npu_drv)
        npu_graph = (KDIR / "core" / "npu_graph.c").read_text(encoding="utf-8")
        for symbol in (
            "lp_reloc_binding_validate_fields",
            "lp_reloc_binding_resolve_target",
            "lp_reloc_binding_patch_words",
            "lp_reloc_binding_note_descriptor_access",
        ):
            self.assertIn(symbol, npu_graph)
        self.assertNotIn("npu_reloc_field_space", npu_graph)
        npu_queue = (KDIR / "core" / "npu_queue.c").read_text(encoding="utf-8")
        for symbol in (
            "lp_reloc_binding_bounds_check",
            "lp_reloc_binding_span_bytes",
            "lp_reloc_binding_binding_flags_for_space",
        ):
            self.assertIn(symbol, npu_queue)
        validator_texts = {
            src.name: src.read_text(encoding="utf-8")
            for src in _validator_sources()
        }
        validator = "\n".join(validator_texts.values())
        self.assertIn('#include "litenpu_reloc_binding.h"', validator)
        for symbol in (
            "lp_reloc_binding_resolve_target",
            "lp_reloc_binding_resolve_value",
            "lp_reloc_binding_validate_fields",
        ):
            self.assertIn(symbol, validator)
        for text in validator_texts.values():
            self.assertNotIn("lp_pv_reloc32_field_allowed", text)

    def test_rv32_no_64bit_division_helper_check_retained(self):
        src = (REPO_ROOT / "test/test_v4_kernel_graph_and_uapi.py").read_text(encoding="utf-8")
        self.assertIn("def test_rv32_kernel_sources_no_64bit_div_helpers", src)
        for sym in ("__udivdi3", "__umoddi3", "__divdi3", "__moddi3"):
            self.assertIn(sym, src)
        # Generated header must provide freestanding align path without 64-bit division helpers.
        header = (REPO_ROOT / "driver/include/internal/litenpu_hw_desc_contract_gen.h").read_text(
            encoding="utf-8"
        )
        self.assertIn("lp_hwd_align_span", header)


if __name__ == "__main__":
    unittest.main()
