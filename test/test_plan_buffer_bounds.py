#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 regression tests: compact-dimension plan buffer/output bounds.

Covers the MF-08 strided/padded output contract for unaligned output channels
(``conv3x3_28x28_c1 -> out_c=8`` and ``conv3x3_8x8x8 -> out_c=8``): canonical
output tensor descriptors use the physical hardware row stride
(``PADDED_ROW``), spans/accesses/slot buffers cover the padded writes, while
IO records keep logical output ``byte_size``/shape and the v6 numpy oracle
still returns bit-exact logical output bytes.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    HardwareConfig,
    IO_LAYOUT_NCHW,
    LayerFlags,
    OpType,
    align_up,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph  # noqa: E402
from litenpu.compiler.lowering import lower_graph_ir_with_diagnostics  # noqa: E402
from litenpu.compiler.packer import compile_onnx_to_package  # noqa: E402


def _cfg() -> HardwareConfig:
    return HardwareConfig(
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
    )


def _append_qdq(nodes, inits, src_name, tag, scale, zp):
    sc_n = f"{tag}_sc"
    zp_n = f"{tag}_zp"
    q_n = f"{tag}_q"
    dq_n = f"{tag}_dq"
    inits.extend([
        numpy_helper.from_array(np.array(scale, dtype=np.float32), sc_n),
        numpy_helper.from_array(np.array(zp, dtype=np.int8), zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src_name, sc_n, zp_n], [q_n]))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n]))
    return dq_n


def _add_conv_w_dq_4d(nodes, inits, rng, prefix, shape_4d):
    out_c, in_c, kh, kw = shape_4d
    w_fp = (rng.standard_normal(shape_4d) * 0.14).astype(np.float32)
    moved = np.moveaxis(w_fp, 0, 0).reshape(out_c, -1)
    sc_1d = np.maximum(np.max(np.abs(moved), axis=1) / 127.0, 1e-5).astype(np.float32)
    w_q = np.clip(np.rint(w_fp / sc_1d.reshape(out_c, 1, 1, 1)), -127, 127).astype(np.int8)
    inits.extend([
        numpy_helper.from_array(w_q, f"{prefix}_wq"),
        numpy_helper.from_array(sc_1d, f"{prefix}_wsc"),
        numpy_helper.from_array(np.zeros((out_c,), dtype=np.int8), f"{prefix}_wzp"),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
        [f"{prefix}_wdq"], axis=0,
    ))
    return f"{prefix}_wdq"


def _make_conv_model(in_h, in_w, in_c, out_c, kh, kw, stride, pad, seed):
    rng = np.random.default_rng(seed)
    in_zp, out_zp = -16, -8
    out_h = (in_h + 2 * pad - kh) // stride + 1
    out_w = (in_w + 2 * pad - kw) // stride + 1
    nodes, inits = [], []
    x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, in_zp)
    w_dq = _add_conv_w_dq_4d(nodes, inits, rng, "cw", (out_c, in_c, kh, kw))
    inits.append(numpy_helper.from_array(
        (rng.standard_normal((out_c,)) * 0.03).astype(np.float32), "cw_b",
    ))
    nodes.append(helper.make_node(
        "Conv", [x_dq, w_dq, "cw_b"], ["c_raw"],
        kernel_shape=[kh, kw], strides=[stride, stride], pads=[pad, pad, pad, pad],
    ))
    nodes.append(helper.make_node("Relu", ["c_raw"], ["c_relu"]))
    y_dq = _append_qdq(nodes, inits, "c_relu", "yout", 0.055, out_zp)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
    return helper.make_model(
        helper.make_graph(
            nodes, f"conv{kh}x{kw}_{in_h}x{in_w}_c{in_c}_o{out_c}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, in_c, in_h, in_w])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, out_c, out_h, out_w])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    ), out_h, out_w


def _make_gemm_model(m_rows, k_cols, n_cols, seed=701):
    rng = np.random.default_rng(seed)
    nodes, inits = [], []
    x_dq = _append_qdq(nodes, inits, "X", "xin", 0.04, -12)
    w = (rng.standard_normal((k_cols, n_cols)) * 0.16).astype(np.float32)
    sc = np.maximum(np.max(np.abs(w), axis=0) / 127.0, 1e-5).astype(np.float32)
    wq = np.clip(np.rint(w / sc[None, :]), -127, 127).astype(np.int8)
    inits.extend([
        numpy_helper.from_array(wq, "gw_q"),
        numpy_helper.from_array(sc, "gw_s"),
        numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), "gw_z"),
        numpy_helper.from_array((rng.standard_normal((n_cols,)) * 0.02).astype(np.float32), "gw_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["gw_q", "gw_s", "gw_z"], ["gw_dq"], axis=1))
    nodes.append(helper.make_node("Gemm", [x_dq, "gw_dq", "gw_b"], ["g_raw"], transB=0))
    nodes.append(helper.make_node("Relu", ["g_raw"], ["g_relu"]))
    y_dq = _append_qdq(nodes, inits, "g_relu", "yout", 0.06, -4)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
    return helper.make_model(
        helper.make_graph(
            nodes, f"gemm_{m_rows}x{k_cols}x{n_cols}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, k_cols])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, n_cols])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )


def _make_two_layer_k1024_gemm_model(m_rows=4, k_in=16, k_mid=1024, n_out=8, seed=903):
    rng = np.random.default_rng(seed)
    nodes, inits = [], []
    x_dq = _append_qdq(nodes, inits, "X", "in", 0.03, -6)

    def _linear_w(tag, k_cols, n_cols):
        w = (rng.standard_normal((k_cols, n_cols)) * 0.16).astype(np.float32)
        sc = np.maximum(np.max(np.abs(w), axis=0) / 127.0, 1e-5).astype(np.float32)
        wq = np.clip(np.rint(w / sc[None, :]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(wq, f"{tag}_wq"),
            numpy_helper.from_array(sc, f"{tag}_ws"),
            numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), f"{tag}_wz"),
            numpy_helper.from_array((rng.standard_normal((n_cols,)) * 0.02).astype(np.float32), f"{tag}_b"),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{tag}_wq", f"{tag}_ws", f"{tag}_wz"], [f"{tag}_wdq"], axis=1,
        ))
        return f"{tag}_wdq"

    w1 = _linear_w("w1", k_in, k_mid)
    nodes.append(helper.make_node("Gemm", [x_dq, w1, "w1_b"], ["g1_raw"], transB=0))
    nodes.append(helper.make_node("Relu", ["g1_raw"], ["g1_relu"]))
    h1 = _append_qdq(nodes, inits, "g1_relu", "h1", 0.05, -8)
    w2 = _linear_w("w2", k_mid, n_out)
    nodes.append(helper.make_node("Gemm", [h1, w2, "w2_b"], ["g2_raw"], transB=0))
    nodes.append(helper.make_node("Relu", ["g2_raw"], ["g2_relu"]))
    y = _append_qdq(nodes, inits, "g2_relu", "yout", 0.055, -8)
    nodes.append(helper.make_node("Identity", [y], ["Y"]))
    return helper.make_model(
        helper.make_graph(
            nodes, f"k1024_gemm_m{m_rows}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, k_in])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, n_out])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )


def _descriptor_out_writes(parsed: ps.ParsedPackage, step_index: int, cfg: HardwareConfig):
    step = parsed.steps[step_index]
    base = int(step.template_offset)
    size = int(step.template_size)
    step_relocs = [
        r for r in parsed.relocs
        if base <= int(r.template_byte_offset) < base + size
    ]
    for ti in range(size // pp.TILE_TEMPLATE_BYTES):
        toff = base + ti * pp.TILE_TEMPLATE_BYTES
        desc = pp.TileTemplate.unpack(parsed.templates[toff:toff + pp.TILE_TEMPLATE_BYTES])
        rmap = {
            int(r.template_byte_offset) - toff: r
            for r in step_relocs
            if toff <= int(r.template_byte_offset) < toff + pp.TILE_TEMPLATE_BYTES
        }
        if 16 not in rmap:
            continue
        rel = rmap[16]
        m_valid = (int(desc.flags) >> 16) & 0xFF
        eff_m = int(cfg.tile_m) if m_valid == 0 else int(m_valid)
        write_len = (eff_m - 1) * int(desc.out_row_stride) + int(cfg.tile_n) if eff_m > 1 else int(cfg.tile_n)
        yield int(rel.bo_slot), int(rel.bo_byte_offset), write_len


class TestPlanBufferBounds(unittest.TestCase):
    def _check_compact_conv(self, in_h, in_w, in_c, out_c, kh, kw, pad, seed):
        cfg = _cfg()
        proto, out_h, out_w = _make_conv_model(in_h, in_w, in_c, out_c, kh, kw, 1, pad, seed)
        compiled = pb.compile_onnx_to_v6_package(proto, hw_config=cfg)
        parsed = compiled.parsed
        ps.validate_plan(parsed)
        ps.validate_plan(compiled.plan)

        rows = out_h * out_w
        n_padded = align_up(out_c, int(cfg.tile_n))
        logical_bytes = rows * out_c
        self.assertGreater(rows, 1)
        self.assertGreater(n_padded, out_c)

        norm = compiled.normalized_layout
        out_idx = int(norm.output_tensor_indices[0])
        out_t = parsed.tensors[out_idx]
        self.assertEqual(tuple(int(x) for x in out_t.dims[:2]), (rows, out_c))
        self.assertEqual((int(out_t.valid_m), int(out_t.valid_n), int(out_t.valid_k)),
                         (rows, out_c, out_c))
        self.assertEqual(int(out_t.layout_kind), int(ps.LayoutKind.PADDED_ROW))
        self.assertEqual(int(out_t.row_stride_bytes), n_padded)
        self.assertEqual(int(out_t.byte_strides[0]), n_padded)
        self.assertEqual(int(out_t.byte_strides[1]), 1)

        # IO record remains logical output bytes/shape.
        out_records = [r for r in norm.io_records if int(r.direction) == 1]
        self.assertEqual(len(out_records), 1)
        rec = out_records[0]
        self.assertEqual(int(rec.byte_size), logical_bytes)
        self.assertEqual(int(rec.layout), int(IO_LAYOUT_NCHW))
        self.assertEqual(
            (int(rec.shape0), int(rec.shape1), int(rec.shape2), int(rec.shape3)),
            (1, out_c, out_h, out_w),
        )
        self.assertEqual(int(rec.row_stride_bytes), out_c)

        physical_span = rows * n_padded
        span = out_t.spans[0]
        self.assertEqual(int(span.buffer_slot), 5)
        self.assertEqual(int(span.byte_offset), int(rec.arena_offset))
        self.assertGreaterEqual(int(span.byte_len), physical_span)
        self.assertGreaterEqual(
            int(parsed.buffers[5].size), int(span.byte_offset) + int(span.byte_len),
        )
        # Step accesses stay in bounds and the output WRITE covers the physical write range.
        write_intervals = []
        for step in parsed.steps:
            for acc in step.access:
                slot = int(acc.buffer_slot)
                self.assertLessEqual(
                    int(acc.byte_offset) + int(acc.byte_len), int(parsed.buffers[slot].size),
                )
                if slot == 5 and int(acc.mode) == int(ps.AccessMode.WRITE):
                    write_intervals.append((int(acc.byte_offset), int(acc.byte_len)))
        self.assertTrue(
            any(
                off <= int(span.byte_offset) and off + length >= int(span.byte_offset) + physical_span
                for off, length in write_intervals
            ),
            f"no output WRITE access covers physical span {physical_span}: {write_intervals}",
        )

        # Every emitted reloc offset and every descriptor output write end is in bounds.
        for rel in parsed.relocs:
            self.assertLess(int(rel.bo_byte_offset), int(parsed.buffers[int(rel.bo_slot)].size))
        wrote_any = False
        for sidx, step in enumerate(parsed.steps):
            for slot, out_base, write_len in _descriptor_out_writes(parsed, sidx, cfg):
                wrote_any = True
                self.assertEqual(slot, 5)
                self.assertGreaterEqual(out_base, int(span.byte_offset))
                self.assertLessEqual(out_base + write_len, int(span.byte_offset) + int(span.byte_len))
                self.assertLessEqual(out_base + write_len, int(parsed.buffers[slot].size))
        self.assertTrue(wrote_any)

    def test_compact_conv_output_padded_buffer_bounds(self):
        cases = (
            ("conv3x3_28x28_c1_o8", 28, 28, 1, 8, 3, 3, 1, 802),
            ("conv3x3_8x8x8_o8", 8, 8, 8, 8, 3, 3, 1, 803),
            ("conv3x3_8x8x8_o20", 8, 8, 8, 20, 3, 3, 1, 804),
            ("conv1x1_16x16_c16_o24", 16, 16, 16, 24, 1, 1, 0, 805),
        )
        for label, in_h, in_w, in_c, out_c, kh, kw, pad, seed in cases:
            with self.subTest(case=label):
                self._check_compact_conv(in_h, in_w, in_c, out_c, kh, kw, pad, seed)

    def test_compact_conv_emulator_oracle_0ulp_logical_output(self):
        from test.harness.backends import run_golden_emulator, run_ir_reference
        from test.harness.distributions import generate_input_suite, quantize_for_graph

        cfg = _cfg()
        for label, in_h, in_w, in_c, out_c, out_h, out_w, seed in (
            ("conv3x3_8x8x8_o8", 8, 8, 8, 8, 8, 8, 803),
            ("conv3x3_28x28_c1_o8", 28, 28, 1, 8, 28, 28, 802),
        ):
            with self.subTest(case=label):
                proto, oh, ow = _make_conv_model(in_h, in_w, in_c, out_c, 3, 3, 1, 1, seed)
                self.assertEqual((oh, ow), (out_h, out_w))
                compiled = compile_onnx_to_package(proto, hw_config=cfg)
                sample = generate_input_suite(
                    compiled.graph_ir.input_nchw_shape,
                    compiled.graph_ir.input_scale,
                    compiled.graph_ir.input_zp,
                    compiled.graph_ir.input_dtype,
                    distributions=("uniform",),
                    seed=31,
                )[0]
                q_in = quantize_for_graph(compiled.graph_ir, sample.x_fp32)
                ir_q, _ = run_ir_reference(compiled, sample.x_fp32)
                emu_q = run_golden_emulator(compiled.pkg_bytes, q_in, cfg)
                logical_bytes = out_h * out_w * out_c
                self.assertEqual(ir_q.nbytes, logical_bytes)
                self.assertEqual(emu_q.nbytes, logical_bytes)
                np.testing.assert_array_equal(ir_q.view(np.uint8), emu_q.view(np.uint8))
                emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
                shaped = emu.run(q_in)
                self.assertEqual(shaped.shape, (out_h, out_w, out_c))
                self.assertEqual(shaped.nbytes, logical_bytes)
                out_rec = [r for r in emu.io_bindings if int(r.direction) == 1][0]
                self.assertEqual(int(out_rec.byte_size), logical_bytes)

    def test_pad64_anti_conflict_stride_normalizes_and_compiles(self):
        cfg = _cfg()
        proto = _make_two_layer_k1024_gemm_model(m_rows=4, k_in=16, k_mid=1024, n_out=8)
        graph_ir = extract_onnx_qdq_graph(proto)
        lowered, _ = lower_graph_ir_with_diagnostics(
            graph_ir, hw_config=cfg, allow_tile_blocked=False, allow_pad64=True,
        )
        self.assertTrue(int(lowered.layer_descs[0].flags) & int(LayerFlags.PAD64_OUT))
        self.assertTrue(int(lowered.layer_descs[1].flags) & int(LayerFlags.PAD64_IN))

        built = pb.build_v6_plan_from_graph_ir(graph_ir, lowered)
        res = pb.serialize_v6_plan(built)
        parsed = res.parsed
        ps.validate_plan(parsed)
        ps.validate_plan(built.plan)

        mid_name = str(lowered.layer_output_names[0])
        norm = built.normalized_layout
        mid_idx = norm.tensor_names.index(mid_name)
        mid_t = norm.tensors[mid_idx]
        expected_stride = align_up(1024, 64) + 64  # PAD64 anti-conflict stride = 1088
        self.assertEqual(expected_stride, 1088)
        self.assertEqual(int(mid_t.layout_kind), int(ps.LayoutKind.PADDED_ROW))
        self.assertEqual(int(mid_t.row_stride_bytes), expected_stride)
        self.assertEqual(int(mid_t.byte_strides[0]), expected_stride)
        self.assertEqual(tuple(int(x) for x in mid_t.dims[:2]), (4, 1024))
        self.assertGreaterEqual(int(mid_t.spans[0].byte_len), 4 * expected_stride)
        self.assertLessEqual(
            int(mid_t.spans[0].byte_offset) + int(mid_t.spans[0].byte_len),
            int(parsed.buffers[int(mid_t.spans[0].buffer_slot)].size),
        )

        # PAD64_OUT descriptor row stride is the anti-conflict stride; PAD64_IN consumer input ref
        # resolves to the same padded layout and every reloc/access stays in bounds.
        for step in parsed.steps:
            for acc in step.access:
                slot = int(acc.buffer_slot)
                self.assertLessEqual(
                    int(acc.byte_offset) + int(acc.byte_len), int(parsed.buffers[slot].size),
                )
        for rel in parsed.relocs:
            self.assertLess(int(rel.bo_byte_offset), int(parsed.buffers[int(rel.bo_slot)].size))
        step0_descs = _descriptor_out_writes(parsed, 0, cfg)
        out_writes = list(step0_descs)
        self.assertTrue(out_writes)
        for slot, out_base, write_len in out_writes:
            self.assertEqual(slot, 4)
            self.assertLessEqual(out_base + write_len, int(parsed.buffers[slot].size))

    def test_compact_gemm_output_and_im2col_arena_bounds(self):
        cfg = _cfg()
        for m_rows, k_cols, n_cols in ((8, 24, 8), (8, 16, 24)):
            with self.subTest(m=m_rows, k=k_cols, n=n_cols):
                proto = _make_gemm_model(m_rows, k_cols, n_cols)
                compiled = pb.compile_onnx_to_v6_package(proto, hw_config=cfg)
                parsed = compiled.parsed
                ps.validate_plan(parsed)
                n_padded = align_up(n_cols, int(cfg.tile_n))
                out_t = parsed.tensors[int(compiled.normalized_layout.output_tensor_indices[0])]
                self.assertEqual(int(out_t.layout_kind), int(ps.LayoutKind.PADDED_ROW))
                self.assertEqual(int(out_t.row_stride_bytes), n_padded)
                self.assertEqual(int(out_t.valid_n), n_cols)
                span = out_t.spans[0]
                self.assertGreaterEqual(int(span.byte_len), m_rows * n_padded)
                self.assertLessEqual(
                    int(span.byte_offset) + int(span.byte_len), int(parsed.buffers[5].size),
                )
                out_rec = [r for r in compiled.normalized_layout.io_records if int(r.direction) == 1][0]
                self.assertEqual(int(out_rec.byte_size), m_rows * n_cols)
                for step in parsed.steps:
                    for acc in step.access:
                        slot = int(acc.buffer_slot)
                        self.assertLessEqual(
                            int(acc.byte_offset) + int(acc.byte_len),
                            int(parsed.buffers[slot].size),
                        )
                for rel in parsed.relocs:
                    self.assertLess(int(rel.bo_byte_offset), int(parsed.buffers[int(rel.bo_slot)].size))


if __name__ == "__main__":
    unittest.main()
