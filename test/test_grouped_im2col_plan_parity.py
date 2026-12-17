#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 6 `P6-GROUPED-IM2COL-PLAN` compiler/emulator parity tests.

Grouped 3x3 `CONV2D` layers that lower to HW with `IM2COL_NEEDED` materialize one dense
`[m_padded, k_padded]` activation scratch buffer per channel group at:

    in2_arena_off + g * (m_padded * k_padded)

The arena planner reserves `align_up(groups * m_padded * k_padded, 64)`, the v6 plan
emitter emits per-group descriptors with `in_base` at each group's scratch offset,
`in_row_stride = k_padded` and M-tile step `tm * k_padded`, and `GoldenTileEmulator`
materializes/reads the same layout (0-ULP vs the GraphIR reference).  Single-group plans
and grouped `SPATIAL_IM2COL` / direct paths keep their existing byte contracts.

Artifacts are written under the relative `build/` tree (`build/refactor/P6/GROUPED_IM2COL`).
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
from onnx import helper

from litenpu.common import (
    DType,
    HardwareConfig,
    LayerFlags,
    OpType,
    IO_DIR_OUTPUT,
    align_up,
    get_build_dir,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import (
    GoldenTileEmulator,
    emulate_single_tile,
    export_golden_tile_vectors,
    materialize_hw_input_buffer,
)
from litenpu.compiler.frontend_onnx import evaluate_graph_ir
from litenpu.compiler.layout_normalize import BUFFER_SLOT_ARENA
from litenpu.compiler.packer import compile_onnx_to_package
from test.harness import OnnxQDQGraphBuilder
from test.harness.distributions import quantize_for_graph


_WORK_DIR = Path(get_build_dir("refactor", "P6", "GROUPED_IM2COL", "test_artifacts"))

_CFG_CORE = HardwareConfig(features="CORE_BASE", onchip_arena_bytes=65536)
_CFG_CNN = HardwareConfig(features="CNN", onchip_arena_bytes=65536)


# Grouped Conv model builders ---------------------------------------------------------------------

def _build_grouped_conv_model(
    *,
    groups: int = 2,
    in_c: int = 16,
    out_c: int = 16,
    kh: int = 3,
    kw: int = 3,
    pad: int = 1,
    hw: int = 4,
    act_dtype: DType = DType.INT8,
    asym_w_zp: bool = False,
    act: str = "Relu",
    seed: int = 11,
):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(
        f"grouped_conv_{act_dtype.name.lower()}_{out_c}",
        act_dtype=act_dtype,
    )
    in_zp = -4 if act_dtype == DType.INT8 else 128
    out_zp = -2 if act_dtype == DType.INT8 else 130
    x = b.qdq("X", "in", 0.03, in_zp)
    wdq, w_sc = b.weight_conv_4d(
        rng, "conv_w", out_c, in_c // groups, kh, kw, asym_zp=asym_w_zp,
    )
    bdq = b.bias_dq(rng, "conv_b", out_c, 0.03, w_sc)
    b.nodes.append(helper.make_node(
        "Conv", [x, wdq, bdq], ["conv_raw"],
        kernel_shape=[kh, kw], strides=[1, 1],
        pads=[pad, pad, pad, pad], dilations=[1, 1],
        group=groups, name="conv0",
    ))
    if act == "Relu":
        b.nodes.append(helper.make_node("Relu", ["conv_raw"], ["act_raw"], name="act0"))
    else:
        raise ValueError(f"Unsupported test activation {act!r}.")
    y = b.qdq("act_raw", "out", 0.035, out_zp)
    return b.finalize("X", (1, in_c, hw, hw), y, (1, out_c, hw, hw))


def _build_grouped_fused_lut_model(
    *,
    groups: int = 2,
    in_c: int = 16,
    out_c: int = 16,
    hw: int = 4,
    seed: int = 21,
):
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder("grouped_conv_fused_lut", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -4)
    y = b.conv2d(
        rng, x, "cg", in_c, out_c,
        kh=3, kw=3, pad=1, groups=groups, act="hardswish", out_zp=-2,
    )
    return b.finalize("X", (1, in_c, hw, hw), y, (1, out_c, hw, hw))


# Shared helpers -----------------------------------------------------------------------------------

def _decoded_step(compiled):
    parsed = compiled.parsed_package
    assert len(parsed.steps) == 1
    step = parsed.steps[0]
    base = int(step.template_offset)
    size = int(step.template_size)
    n_tpl = size // pp.TILE_TEMPLATE_BYTES
    tpls = []
    for idx in range(n_tpl):
        raw = parsed.templates[base + idx * pp.TILE_TEMPLATE_BYTES:
                                 base + (idx + 1) * pp.TILE_TEMPLATE_BYTES]
        tpls.append(pp.TileTemplate.unpack(raw))
    relocs: list[dict[int, object]] = [{} for _ in range(n_tpl)]
    for rel in parsed.relocs:
        off = int(rel.template_byte_offset)
        if base <= off < base + size:
            di = (off - base) // pp.TILE_TEMPLATE_BYTES
            fo = (off - base) % pp.TILE_TEMPLATE_BYTES
            relocs[di][fo] = rel
    return step, tpls, relocs


def _reloc(relocs: list[dict[int, object]], di: int, field: str):
    fo = int(getattr(pp, f"HW_TILE_DESC_OFFSET_{field.upper()}"))
    rel = relocs[di].get(fo)
    if rel is None:
        raise AssertionError(f"descriptor {di} missing {field} relocation at offset {fo}.")
    return rel


def _reference_and_emulator(compiled, cfg: HardwareConfig, sample_fp: np.ndarray):
    graph_ir = compiled.graph_ir
    q_in = quantize_for_graph(graph_ir, sample_fp)
    _, env = evaluate_graph_ir(graph_ir, sample_fp, return_intermediates=True)
    out_dt = graph_ir.output_dtype
    np_dt = np.uint8 if out_dt == DType.UINT8 else np.int8
    ref = np.asarray(env[graph_ir.output_name], dtype=np_dt).reshape(-1).copy()
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
    out, arena = emu.run(q_in, return_arena=True)
    got = np.asarray(out, dtype=np_dt).reshape(-1).copy()
    return ref, got, q_in, arena, emu


# Representative grouped cases ---------------------------------------------------------------------

_GROUPED_CASES = {
    # Core grouped IM2COL (out_c/group=8 < tile_n -> padded grouped output layout).
    "core_int8_4x4": dict(
        cfg=_CFG_CORE,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=16, out_c=16, hw=4, act_dtype=DType.INT8,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED
        ),
        expect_required=int(0),
    ),
    # Same model under CNN: group c_in_g=8 < max(tile_k, dma)=16 keeps it on IM2COL_NEEDED.
    "cnn_int8_4x4": dict(
        cfg=_CFG_CNN,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=16, out_c=16, hw=4, act_dtype=DType.INT8,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED
        ),
        expect_required=int(0),
    ),
    # Multi-M-tile grouped IM2COL: verifies descriptor `act_mt_step = tm * k_padded`.
    "core_int8_6x6": dict(
        cfg=_CFG_CORE,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=16, out_c=16, hw=6, act_dtype=DType.INT8,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED
        ),
        expect_required=int(0),
    ),
    # Multi-N-tile + non-tile-aligned group output: verifies compact group out offsets
    # `out_base + g*c_out_g + nt*tn` (c_out_g=24, n_tile_pad=32, out_c=48).
    "core_int8_out48_4x4": dict(
        cfg=_CFG_CORE,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=16, out_c=48, hw=4, act_dtype=DType.INT8,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED
        ),
        expect_required=int(0),
    ),
    # UINT8 activation/additional zero-point path under CNN (requires POINTWISE).
    "cnn_uint8_4x4": dict(
        cfg=_CFG_CNN,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=16, out_c=16, hw=4, act_dtype=DType.UINT8,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED
        ),
        expect_required=int(1),
    ),
    # UINT8 + asymmetric weight zero-point (`ASYM_WEIGHT_ZP`) under CNN.
    "cnn_asym_uint8_4x4": dict(
        cfg=_CFG_CNN,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=16, out_c=16, hw=4, act_dtype=DType.UINT8, asym_w_zp=True,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED
            | LayerFlags.PER_CHANNEL_REQ
            | LayerFlags.IM2COL_NEEDED
            | LayerFlags.ASYM_WEIGHT_ZP
        ),
        expect_required=int(1),
    ),
    # Grouped Conv + fused LUT under CNN (LUT relocation after all group epilogue records).
    "cnn_fused_lut_int8_4x4": dict(
        cfg=_CFG_CNN,
        builder=lambda: _build_grouped_fused_lut_model(
            groups=2, in_c=16, out_c=16, hw=4,
        ),
        expect_im2col=True,
        expect_spatial=False,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED
            | LayerFlags.PER_CHANNEL_REQ
            | LayerFlags.IM2COL_NEEDED
            | LayerFlags.FUSED_LUT
        ),
        expect_required=int(1),
    ),
    # Grouped SPATIAL_IM2COL under CNN (c_in_g=16, c_out_g=16 aligned): existing non-scratch
    # group input/output offset contract must stay intact.
    "cnn_spatial_int8_4x4": dict(
        cfg=_CFG_CNN,
        builder=lambda: _build_grouped_conv_model(
            groups=2, in_c=32, out_c=32, hw=4, act_dtype=DType.INT8,
        ),
        expect_im2col=False,
        expect_spatial=True,
        expect_flags=int(
            LayerFlags.HW_ACCELERATED
            | LayerFlags.PER_CHANNEL_REQ
            | LayerFlags.SPATIAL_IM2COL
        ),
        expect_required=int(2),
    ),
}

_CASE_RESULTS: dict[str, object] = {}


class TestGroupedIm2colPlanParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        for name, spec in _GROUPED_CASES.items():
            comp = compile_onnx_to_package(spec["builder"](), hw_config=spec["cfg"])
            _CASE_RESULTS[name] = comp

            # Persist compact deterministic fixtures under the relative build tree.
            seed = sum((i + 1) * ord(ch) for i, ch in enumerate(name))
            rng = np.random.default_rng(seed)
            shape = tuple(int(x) for x in comp.graph_ir.input_nchw_shape)
            if comp.graph_ir.input_dtype == DType.UINT8:
                x_fp = rng.uniform(-0.5, 1.5, size=shape).astype(np.float32)
            else:
                x_fp = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
            q_in = quantize_for_graph(comp.graph_ir, x_fp)
            _, env = evaluate_graph_ir(comp.graph_ir, x_fp, return_intermediates=True)
            out_dt = comp.graph_ir.output_dtype
            np_dt = np.uint8 if out_dt == DType.UINT8 else np.int8
            ref = np.ascontiguousarray(env[comp.graph_ir.output_name], dtype=np_dt).reshape(-1)
            ( _WORK_DIR / f"{name}_pkg.bin").write_bytes(comp.pkg_bytes)
            ( _WORK_DIR / f"{name}_in.bin").write_bytes(
                np.ascontiguousarray(q_in).view(np.uint8).reshape(-1).tobytes()
            )
            ( _WORK_DIR / f"{name}_ref.bin").write_bytes(ref.view(np.uint8).tobytes())

    def test_01_plan_scratch_templates_relocs_and_bounds(self) -> None:
        summary: dict[str, dict] = {}
        for name, spec in _GROUPED_CASES.items():
            comp = _CASE_RESULTS[name]
            cfg = spec["cfg"]
            with self.subTest(case=name):
                self.assertEqual(len(comp.lowered.layer_descs), 1)
                desc = comp.lowered.layer_descs[0]
                ns = comp.normalized_layout.steps[0]
                parsed = comp.parsed_package
                self.assertEqual(int(desc.op_type), int(OpType.CONV2D))
                self.assertEqual(int(desc.flags), int(spec["expect_flags"]))
                self.assertEqual(int(comp.required_features), int(spec["expect_required"]))
                self.assertEqual(int(parsed.required_features), int(spec["expect_required"]))
                self.assertEqual(int(parsed.steps[0].kind), int(comp.plan.steps[0].kind))
                self.assertEqual(int(comp.plan.steps[0].kind), 0)  # COMPUTE_HW
                self.assertEqual(int(comp.plan.steps[0].engine_id), 0)  # TILE

                groups = 2
                self.assertEqual(int(desc.aux_u16), groups)
                self.assertEqual((int(desc.in_c) % groups, int(desc.out_c) % groups), (0, 0))
                c_in_g = int(desc.in_c) // groups
                c_out_g = int(desc.out_c) // groups
                m_logical = int(desc.out_h) * int(desc.out_w)
                tm, tn, tk = int(cfg.tile_m), int(cfg.tile_n), int(cfg.tile_k)
                m_tiles = (m_logical + tm - 1) // tm
                expected_m_pad = align_up(m_logical, tm)
                self.assertEqual(int(desc.m_padded), expected_m_pad)
                n_pad_g = align_up(c_out_g, tn)
                self.assertEqual(int(desc.n_padded), groups * n_pad_g)
                n_tiles_g = n_pad_g // tn
                kh, kw, _sh, _sw = desc.unpack_kernel()
                k_logical = int(kh) * int(kw) * (
                    align_up(c_in_g, tk) if spec["expect_spatial"] else c_in_g
                )
                self.assertEqual(int(desc.k_padded), align_up(k_logical, tk))
                group_scratch = expected_m_pad * int(desc.k_padded)

                # Arena scratch planner contract + exact bounds (no overlap with arena_top).
                if spec["expect_im2col"]:
                    expected_scratch = align_up(groups * group_scratch, 64)
                    self.assertEqual(int(comp.lowered.scratch_bytes), expected_scratch)
                    self.assertGreater(int(comp.lowered.scratch_offset), 0)
                    self.assertEqual(int(comp.lowered.scratch_offset) % 64, 0)
                    self.assertEqual(int(ns.in2_arena_offset), int(desc.in2_arena_off))
                    self.assertEqual(
                        int(desc.in2_arena_off), int(comp.lowered.scratch_offset)
                    )
                    self.assertEqual(int(parsed.plan_header.workspace_bytes), expected_scratch)
                    arena_top = max(
                        int(alloc.offset) + int(alloc.size_bytes)
                        for alloc in comp.lowered.arena_plan.values()
                    )
                    self.assertLessEqual(arena_top, int(comp.lowered.scratch_offset))
                    self.assertEqual(
                        int(comp.lowered.arena_bytes),
                        align_up(
                            max(64, int(comp.lowered.scratch_offset) + expected_scratch), 64
                        ),
                    )
                    self.assertEqual(
                        int(parsed.plan_header.total_arena_bytes), int(comp.lowered.arena_bytes)
                    )
                    self.assertGreaterEqual(
                        int(parsed.buffers[BUFFER_SLOT_ARENA].size),
                        int(comp.lowered.scratch_offset) + expected_scratch,
                    )
                    # Per-group scratch regions are disjoint and inside the reserved span.
                    for g in range(groups):
                        start = int(comp.lowered.scratch_offset) + g * group_scratch
                        end = start + group_scratch
                        self.assertLessEqual(end, int(comp.lowered.scratch_offset) + expected_scratch)
                        if g > 0:
                            self.assertGreaterEqual(start, int(comp.lowered.scratch_offset) + (g - 1) * group_scratch + group_scratch)
                    # Scratch read/write is visible in the frozen step access list on the
                    # DDR arena slot (slot 4 homogeneous, slot 6 mixed sibling).
                    scratch_slot = 6 if len(parsed.buffers) > 6 else 4
                    scratch_accesses = [
                        a for a in ns.accesses
                        if int(a.buffer_slot) == scratch_slot
                        and int(a.byte_offset) == int(comp.lowered.scratch_offset)
                        and int(a.byte_len) == groups * group_scratch
                        and int(a.mode) == int(ps.AccessMode.RW)
                    ]
                    self.assertEqual(len(scratch_accesses), 1)
                else:
                    self.assertEqual(int(comp.lowered.scratch_bytes), 0)
                    self.assertEqual(int(comp.lowered.scratch_offset), 0)
                    self.assertEqual(int(desc.in2_arena_off), 0)

                step, tpls, relocs = _decoded_step(comp)
                expected_templates = groups * n_tiles_g * m_tiles
                self.assertEqual(len(tpls), expected_templates)
                self.assertEqual(int(step.template_size), expected_templates * 64)
                self.assertEqual(
                    int(parsed.plan_header.template_count),
                    sum(int(s.template_size) // 64 for s in parsed.steps),
                )

                custom_lut_reloc = None
                if spec["expect_im2col"]:
                    # Non-spatial grouped raw path emits `for g: for nt: for mt:`.
                    di = 0
                    for g in range(groups):
                        for nt in range(n_tiles_g):
                            for mt in range(m_tiles):
                                tpl = tpls[di]
                                m_val = min(tm, m_logical - mt * tm)
                                self.assertEqual(int(tpl.in_row_stride), int(desc.k_padded))
                                self.assertEqual(int(tpl.out_row_stride), int(desc.n_padded))
                                self.assertEqual(int(tpl.k_len), int(desc.k_padded))
                                self.assertEqual(int(tpl.in2_base), 0)
                                self.assertEqual(int(tpl.spatial_cfg), 0)
                                self.assertEqual((int(tpl.flags) >> 16) & 0xFF, m_val)

                                r_in = _reloc(relocs, di, "in_base")
                                self.assertEqual(int(r_in.bo_slot), BUFFER_SLOT_ARENA)
                                self.assertEqual(
                                    int(r_in.bo_byte_offset),
                                    int(comp.lowered.scratch_offset)
                                    + g * group_scratch
                                    + mt * tm * int(desc.k_padded),
                                )
                                # Last row of this tile stays inside its group scratch leaf.
                                read_end = (
                                    int(r_in.bo_byte_offset)
                                    + (min(tm, m_logical - mt * tm) - 1) * int(desc.k_padded)
                                    + int(desc.k_padded)
                                )
                                self.assertLessEqual(
                                    read_end,
                                    int(comp.lowered.scratch_offset)
                                    + (g + 1) * group_scratch,
                                )

                                r_w = _reloc(relocs, di, "weight_base")
                                self.assertEqual(int(r_w.bo_slot), int(ns.weight_span.buffer_slot))
                                self.assertEqual(
                                    int(r_w.bo_byte_offset),
                                    int(ns.weight_span.byte_offset)
                                    + (g * n_pad_g + nt * tn) * int(desc.k_padded),
                                )
                                r_e = _reloc(relocs, di, "epi_base")
                                self.assertEqual(int(r_e.bo_slot), int(ns.epilogue_span.buffer_slot))
                                self.assertEqual(
                                    int(r_e.bo_byte_offset),
                                    int(ns.epilogue_span.byte_offset)
                                    + (g * n_pad_g + nt * tn) * 12,
                                )
                                r_o = _reloc(relocs, di, "out_base")
                                self.assertEqual(int(r_o.bo_slot), int(ns.output_span.buffer_slot))
                                self.assertEqual(
                                    int(r_o.bo_byte_offset),
                                    int(ns.output_span.byte_offset)
                                    + g * c_out_g
                                    + mt * tm * int(desc.n_padded)
                                    + nt * tn,
                                )
                                if int(desc.flags) & int(LayerFlags.FUSED_LUT):
                                    fo_lut = int(pp.HW_TILE_DESC_OFFSET_IN2_STRIDE)
                                    self.assertIn(fo_lut, relocs[di])
                                    r_lut = relocs[di][fo_lut]
                                    expected_lut = int(ns.epilogue_span.byte_offset) + align_up(
                                        int(desc.n_padded) * 12, 64
                                    )
                                    self.assertEqual(int(r_lut.bo_byte_offset), expected_lut)
                                    self.assertEqual(int(r_lut.bo_slot), int(ns.epilogue_span.buffer_slot))
                                    if custom_lut_reloc is None:
                                        custom_lut_reloc = expected_lut
                                    else:
                                        self.assertEqual(int(r_lut.bo_byte_offset), custom_lut_reloc)
                                di += 1
                    self.assertEqual(di, len(tpls))
                else:
                    # Grouped SPATIAL_IM2COL: per-group input offset `g*align_up(c_in_g,tk)`,
                    # output offset `g*c_out_g` (aligned here), bf16/fp32 no scratch.
                    self.assertEqual(len(tpls), groups)
                    for g in range(groups):
                        tpl = tpls[g]
                        self.assertEqual(int(tpl.in_row_stride), int(desc.in_c))
                        self.assertEqual(int(tpl.out_row_stride), int(desc.n_padded))
                        self.assertEqual(int(tpl.k_len), int(desc.k_padded))
                        self.assertEqual(int(tpl.flags) & (1 << 31), 1 << 31)  # spatial_im2col
                        r_in = _reloc(relocs, g, "in_base")
                        self.assertEqual(int(r_in.bo_slot), int(ns.input_span.buffer_slot))
                        self.assertEqual(
                            int(r_in.bo_byte_offset),
                            int(ns.input_span.byte_offset)
                            + g * align_up(c_in_g, tk),
                        )
                        r_w = _reloc(relocs, g, "weight_base")
                        self.assertEqual(
                            int(r_w.bo_byte_offset),
                            int(ns.weight_span.byte_offset)
                            + g * (n_tiles_g * tn * int(desc.k_padded)),
                        )
                        r_e = _reloc(relocs, g, "epi_base")
                        self.assertEqual(
                            int(r_e.bo_byte_offset),
                            int(ns.epilogue_span.byte_offset) + g * n_pad_g * 12,
                        )
                        r_o = _reloc(relocs, g, "out_base")
                        self.assertEqual(
                            int(r_o.bo_byte_offset),
                            int(ns.output_span.byte_offset) + g * c_out_g,
                        )

                summary[name] = {
                    "flags": int(desc.flags),
                    "aux_groups": int(desc.aux_u16),
                    "m_padded": int(desc.m_padded),
                    "n_padded": int(desc.n_padded),
                    "k_padded": int(desc.k_padded),
                    "scratch_offset": int(comp.lowered.scratch_offset),
                    "scratch_bytes": int(comp.lowered.scratch_bytes),
                    "arena_bytes": int(comp.lowered.arena_bytes),
                    "templates": len(tpls),
                    "reloc_count": len(parsed.relocs),
                }
        (_WORK_DIR / "plan_summary.json").write_text(json.dumps(summary, indent=2))

    def test_02_emulator_0ulp_and_per_group_scratch_materialization(self) -> None:
        for name, spec in _GROUPED_CASES.items():
            comp = _CASE_RESULTS[name]
            cfg = spec["cfg"]
            desc = comp.lowered.layer_descs[0]
            graph_ir = comp.graph_ir
            rng = np.random.default_rng(100 + len(name))
            shape = tuple(int(x) for x in graph_ir.input_nchw_shape)
            for sample_idx in range(2):
                with self.subTest(case=name, sample=sample_idx):
                    if graph_ir.input_dtype == DType.UINT8:
                        x_fp = rng.uniform(-0.5, 1.5, size=shape).astype(np.float32)
                    else:
                        x_fp = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
                    ref, got, q_in, arena, emu = _reference_and_emulator(comp, cfg, x_fp)
                    self.assertEqual(got.size, ref.size)
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertTrue(
                        np.array_equal(got, ref),
                        msg=f"{name} sample {sample_idx}: "
                            f"{int(np.count_nonzero(got != ref))}/{ref.size} mismatches",
                    )
                    out_rec = next(
                        r for r in comp.io_bindings
                        if int(r.direction) == int(IO_DIR_OUTPUT)
                    )
                    self.assertEqual(int(got.nbytes), int(out_rec.byte_size))

                    if spec["expect_im2col"]:
                        groups = 2
                        layer = emu.layers[0]
                        group_scratch = int(desc.m_padded) * int(desc.k_padded)
                        scratch_base = int(comp.lowered.scratch_offset)
                        self.assertGreaterEqual(len(arena), scratch_base + groups * group_scratch)
                        # Independently materialize each group into a fresh arena with the
                        # legacy default dst (then with explicit per-group dst) and compare.
                        in_arena_tmp, in_off_tmp = emu._prepack_primary_input(q_in)
                        for g in range(groups):
                            tmp = bytearray(len(arena))
                            tmp[in_off_tmp:in_off_tmp + len(in_arena_tmp)] = in_arena_tmp
                            materialize_hw_input_buffer(
                                tmp, layer, tile_n=int(cfg.tile_n),
                                group_idx=g, num_groups=groups,
                                dst_offset=scratch_base + g * group_scratch,
                            )
                            got_slice = bytes(
                                arena[scratch_base + g * group_scratch:
                                      scratch_base + (g + 1) * group_scratch]
                            )
                            self.assertEqual(
                                got_slice,
                                bytes(tmp[scratch_base + g * group_scratch:
                                           scratch_base + (g + 1) * group_scratch]),
                            )
                            # Legacy no-dst_offset call keeps writing at layer.in2_arena_off.
                            tmp_legacy = bytearray(len(arena))
                            tmp_legacy[in_off_tmp:in_off_tmp + len(in_arena_tmp)] = in_arena_tmp
                            materialize_hw_input_buffer(
                                tmp_legacy, layer, tile_n=int(cfg.tile_n),
                                group_idx=g, num_groups=groups,
                            )
                            self.assertEqual(
                                bytes(tmp_legacy[scratch_base:scratch_base + group_scratch]),
                                bytes(tmp[scratch_base + g * group_scratch:
                                           scratch_base + (g + 1) * group_scratch]),
                            )

    def test_03_export_golden_tile_vectors_grouped_contract(self) -> None:
        for name in ("core_int8_4x4", "core_int8_out48_4x4", "cnn_spatial_int8_4x4"):
            spec = _GROUPED_CASES[name]
            comp = _CASE_RESULTS[name]
            desc = comp.lowered.layer_descs[0]
            ns = comp.normalized_layout.steps[0]
            cfg = spec["cfg"]
            tm, tn, sk = int(cfg.tile_m), int(cfg.tile_n), 8
            groups = 2
            c_in_g = int(desc.in_c) // groups
            c_out_g = int(desc.out_c) // groups
            n_pad_g = align_up(c_out_g, tn)
            n_tiles_g = n_pad_g // tn
            n_tiles_total = n_tiles_g * groups
            m_tiles = int(desc.m_padded) // tm
            self.assertGreaterEqual(m_tiles, 1)
            shape = tuple(int(x) for x in comp.graph_ir.input_nchw_shape)
            rng = np.random.default_rng(700 + n_tiles_total + int(desc.out_c))
            if comp.graph_ir.input_dtype == DType.UINT8:
                x_fp = rng.uniform(-0.5, 1.5, size=shape).astype(np.float32)
            else:
                x_fp = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
            q_in = quantize_for_graph(comp.graph_ir, x_fp)
            emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg)
            group_scratch = int(desc.m_padded) * int(desc.k_padded)
            for n_tile in range(n_tiles_total):
                with self.subTest(case=name, n_tile=n_tile):
                    vec = export_golden_tile_vectors(
                        comp.pkg_bytes, q_in, layer_idx=0, m_tile=0, n_tile=n_tile,
                        hw_config=cfg,
                    )
                    g = n_tile // n_tiles_g
                    nt_in_g = n_tile % n_tiles_g
                    self.assertEqual(vec["k_padded"], int(desc.k_padded))
                    self.assertEqual(vec["in_row_stride"], (
                        int(desc.k_padded) if spec["expect_im2col"]
                        else int(ns.in_row_stride_bytes)
                    ))
                    if spec["expect_im2col"]:
                        expected_act_base = (
                            int(comp.lowered.scratch_offset) + g * group_scratch
                        )
                    elif spec["expect_spatial"]:
                        expected_act_base = (
                            int(ns.input_span.byte_offset) + g * align_up(c_in_g, int(cfg.tile_k))
                        )
                    else:
                        expected_act_base = int(ns.input_span.byte_offset) + g * c_in_g
                    self.assertEqual(vec["act_base_off"], expected_act_base)
                    if not (int(desc.flags) & int(LayerFlags.TILE_BLOCKED_OUT)):
                        expected_out_base = (
                            int(ns.output_span.byte_offset)
                            + g * c_out_g
                            + nt_in_g * tn
                        )
                    else:
                        expected_out_base = (
                            int(ns.output_span.byte_offset)
                            + (0 * n_tiles_total + n_tile) * (tm * tn)
                        )
                    self.assertEqual(vec["out_base_off"], expected_out_base)
                    nt_w_bytes = tn * int(desc.k_padded)
                    self.assertEqual(
                        vec["weight_base_off"],
                        int(emu.header.weights_offset)
                        + int(desc.weight_pkg_off)
                        + n_tile * nt_w_bytes,
                    )
                    self.assertEqual(
                        vec["epilogue_base_off"],
                        int(emu.header.epilogue_offset)
                        + int(desc.epilogue_pkg_off)
                        + n_tile * tn * 12,
                    )
                    self.assertEqual(vec["act_tile_i8"].shape, (tm, int(desc.k_padded)))
                    # Tile vector's single-tile emulation reproduces the exported output tile.
                    if not spec["expect_spatial"] and not (
                        int(desc.flags) & int(LayerFlags.FUSED_LUT)
                    ):
                        acc, out_t = emulate_single_tile(
                            act_rows_i8=vec["act_tile_i8"],
                            weight_tile_packed_i8=vec["weight_tile_packed_i8"],
                            epilogue_bytes=vec["epilogue_bytes"],
                            tile_m=tm, tile_n=tn, simd_k=sk,
                            per_channel=vec["per_channel"],
                            out_zp=vec["out_zp"],
                            clamp_min=vec["clamp_min"],
                            clamp_max=vec["clamp_max"],
                            in_dtype=int(desc.in_dtype),
                            w_dtype=int(desc.w_dtype),
                            out_dtype=int(DType.INT8),
                        )
                        np.testing.assert_array_equal(acc, vec["acc_i32"])
                        np.testing.assert_array_equal(out_t, vec["out_tile_i8"])


if __name__ == "__main__":
    unittest.main()
