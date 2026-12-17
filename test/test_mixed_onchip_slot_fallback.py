#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Mixed ONCHIP/DDR arena slot placement, deterministic fallback, and 0-ULP tests.

v6 buffer slots map one-to-one to runtime binding spaces.  Pure-HW roots are
eligible for ONCHIP placement by the arena planner (including pure-HW
TILE_BLOCKED roots, whose physical tile-blocked semantics remain encoded in
OpRecord layer flags while their storage layout is ONCHIP instead of the
loader-rejected TILED_BLOCKED layout kind).  When a graph mixes ONCHIP-eligible
roots with non-pure / CPU-fallback / capacity-excluded roots, the compiler emits:

  * slot 4 (`BUFFER_SLOT_ARENA`): exclusively ONCHIP tensor layouts (single
    per-core ONCHIP BO, space 7);
  * slot 6 (`BUFFER_SLOT_ARENA_DDR`): the non-ONCHIP DDR arena sibling and host
    IM2COL scratch region (single DDR ARENA BO, space 2).

Every buffer slot therefore remains single-space (no slot mixes ONCHIP and
non-ONCHIP layouts and at most one slot is ONCHIP), while preserving main-level
partial ONCHIP placement.  Pure all-ONCHIP and all-DDR graphs keep the canonical
6-slot plan.

Covered:
  * mixed HW + CPU-fallback representative CNN emits a 7-slot mixed plan:
    slot 4 ONCHIP-only (including the pure-HW TILE_BLOCKED root), slot 6
    DDR-only for the CPU-fallback root, truthful `arena_plan` diagnostics,
    deterministic byte-identical rebuilds;
  * mixed package executes 0-ULP against the independent GraphIR evaluator and
    matches the identical all-DDR (onchip=0) compilation in both the clean-room
    emulator and mechanical mockplan replay, with on-chip arena actually used;
  * representative 64 KiB CNN emits the pure 6-slot all-ONCHIP plan with its
    TILE_BLOCKED root in ONCHIP slot 4, DDR arena header sized from lowered
    DDR bytes, and 0-ULP emulator/mockplan parity;
  * capacity-limited partial placement emits a deterministic non-empty pure-HW
    ONCHIP subset with remaining roots in DDR slot 6 and 0-ULP parity;
  * pure all-ONCHIP plans (representative GEMM MLP) keep the canonical 6-slot
    exclusive ONCHIP slot 4 with nonzero `total_onchip_bytes` and 0-ULP parity.

All generated artifacts stay under the repository `build/` directory; no skips.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.frontend_onnx import (  # noqa: E402
    evaluate_graph_ir,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from test.harness.mock_plan_runtime import run_mock_plan  # noqa: E402

_DEMO_DIR = _REPO_ROOT / "demo" / "riscv_linux"
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_MIXED_ONCHIP", "test"))
_ONCHIP_BYTES = 64 * 1024


def _load_prepare_model_bundle():
    spec = importlib.util.spec_from_file_location(
        "prepare_model_bundle_mixed_mod",
        _DEMO_DIR / "prepare_model_bundle.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dtype_np(dtype: DType) -> type:
    if dtype == DType.UINT8:
        return np.uint8
    if dtype == DType.INT32:
        return np.int32
    return np.int8


def _make_input_pair(graph_ir, seed: int) -> tuple[np.ndarray, np.ndarray]:
    shape = tuple(graph_ir.input_nchw_shape)
    dt = graph_ir.input_dtype
    rng = np.random.default_rng(int(seed))
    n = int(np.prod(shape))
    qmin, qmax = dt.qmin_qmax
    tok = rng.integers(qmin, qmax + 1, size=n, dtype=np.int64)
    scale = float(graph_ir.input_scale)
    zp = int(graph_ir.input_zp)
    f_flat = (tok.astype(np.float32) - float(zp)) * scale
    shape_in = tuple(graph_ir.input_onnx_shapes[0]) if graph_ir.input_onnx_shapes else shape
    x_fp32 = f_flat.reshape(shape_in).astype(np.float32)
    in_is_nchw = graph_ir.input_tensor.orig_nchw_shape is not None
    is_ncl_3d = bool(in_is_nchw and len(shape) == 3)
    if in_is_nchw and not is_ncl_3d:
        q = quantize_input_nchw_to_nhwc(x_fp32, scale, zp, dt, nchw=True)
    else:
        q = quantize_input_sequence(x_fp32, scale, zp, dt)
    return x_fp32, q


def _ir_quantized_reference(graph_ir, x_input: np.ndarray) -> np.ndarray:
    _, env = evaluate_graph_ir(graph_ir, x_input, return_intermediates=True)
    out_dt = _dtype_np(graph_ir.output_dtype)
    return np.asarray(env[graph_ir.output_name], dtype=out_dt).reshape(-1).copy()


def _slot_layout_kinds(plan) -> dict[int, set[int]]:
    slot_kinds: dict[int, set[int]] = {}
    for tensor in plan.tensors:
        for span in tensor.spans:
            slot_kinds.setdefault(int(span.buffer_slot), set()).add(int(tensor.layout_kind))
    return slot_kinds


class TestMixedOnchipSlotFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.prep = _load_prepare_model_bundle()
        cls.cnn_onnx = _WORK_DIR / "mixed_cnn.onnx"
        cls.prep.build_representative_cnn_onnx(cls.cnn_onnx)
        cls.cnn_proto = onnx.load(str(cls.cnn_onnx))
        cls.mlp_onnx = _WORK_DIR / "pure_onchip_mlp.onnx"
        cls.prep.build_representative_mlp_onnx(cls.mlp_onnx)
        cls.mlp_proto = onnx.load(str(cls.mlp_onnx))

    def _cfg(self, features: HWFeature, onchip_bytes: int) -> HardwareConfig:
        return HardwareConfig(
            features=features,
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=int(onchip_bytes),
        )

    def test_01_mixed_cnn_cpu_fallback_uses_slot4_onchip_slot6_ddr_0ulp(self) -> None:
        cfg_onchip = self._cfg(HWFeature.CORE_BASE, _ONCHIP_BYTES)
        cfg_ddr = self._cfg(HWFeature.CORE_BASE, 0)
        res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_onchip)
        res_again = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_onchip)
        ref_res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_ddr)

        # Deterministic byte-identical compilation.
        self.assertEqual(res.pkg_bytes, res_again.pkg_bytes)

        parsed = res.parsed
        plan = parsed.plan
        self.assertEqual(len(plan.buffers), 7)
        self.assertEqual(int(parsed.plan_header.total_onchip_bytes), int(res.lowered.onchip_bytes_used))
        self.assertGreater(int(parsed.plan_header.total_onchip_bytes), 0)
        self.assertEqual(
            int(parsed.plan_header.total_arena_bytes),
            int(res.normalized_layout.arena_bytes),
        )
        self.assertEqual(res.normalized_layout.arena_ddr_slot, 6)
        self.assertEqual(
            res.normalized_layout.buffer_roles,
            ("input", "weights", "epilogue", "params", "arena", "output", "arena_ddr"),
        )
        self.assertEqual(int(plan.buffers[4].owner_class), int(ps.BufferOwner.ARENA))
        self.assertEqual(int(plan.buffers[6].owner_class), int(ps.BufferOwner.ARENA))

        slot_kinds = _slot_layout_kinds(plan)
        for slot, kinds in sorted(slot_kinds.items()):
            if int(ps.LayoutKind.ONCHIP) in kinds:
                self.assertEqual(
                    kinds,
                    {int(ps.LayoutKind.ONCHIP)},
                    f"buffer slot {slot} mixes ONCHIP and non-ONCHIP layouts",
                )
        self.assertEqual(slot_kinds.get(4), {int(ps.LayoutKind.ONCHIP)})
        slot6_kinds = slot_kinds.get(6, set())
        self.assertTrue(slot6_kinds, "mixed plan must populate DDR arena sibling slot 6")
        self.assertNotIn(int(ps.LayoutKind.ONCHIP), slot6_kinds)
        self.assertTrue(
            slot6_kinds <= {int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW)},
            f"unexpected slot 6 layouts: {sorted(slot6_kinds)}",
        )

        # Pure-HW TILE_BLOCKED root stays ONCHIP in slot 4 while preserving its
        # tile-blocked layer flags; the CPU-fallback (pool) root is in DDR slot 6.
        tb_names = set(res.normalized_layout.tile_blocked_tensor_names)
        self.assertTrue(tb_names, "representative CNN must exercise a TILE_BLOCKED root")
        name_to_tensor = dict(zip(res.normalized_layout.tensor_names, plan.tensors))
        for tb_name in tb_names:
            tensor = name_to_tensor[tb_name]
            self.assertEqual(int(tensor.layout_kind), int(ps.LayoutKind.ONCHIP))
            self.assertEqual(int(tensor.spans[0].buffer_slot), 4)
        pool_step = next(
            st for st in res.normalized_layout.steps if st.name.startswith("pool_")
        )
        self.assertFalse(int(pool_step.op_record.layer_flags) & 1)
        self.assertEqual(int(pool_step.op_record.input_slot), 6)
        self.assertEqual(int(pool_step.op_record.output_slot), 6)
        # Non-TILE_BLOCKED layout kind still never leaks into descriptors.
        self.assertTrue(
            all(int(t.layout_kind) != int(ps.LayoutKind.TILED_BLOCKED) for t in plan.tensors)
        )

        # Diagnostics truthfully report partial ONCHIP usage.
        arena_notes = {rec.pass_name: rec for rec in res.lowered.pass_diagnostics}.get("arena_plan")
        self.assertIsNotNone(arena_notes)
        assert arena_notes is not None
        self.assertIn(
            f"onchip_bytes_used={int(res.lowered.onchip_bytes_used)}",
            arena_notes.notes,
        )
        self.assertEqual(
            dict(arena_notes.metadata).get("onchip_bytes_used"),
            str(int(res.lowered.onchip_bytes_used)),
        )

        # Clean-room emulator: 0-ULP vs GraphIR oracle and vs all-DDR compilation.
        graph_ir = res.graph_ir
        x_fp32, q_in = _make_input_pair(graph_ir, seed=5150)
        ref = _ir_quantized_reference(graph_ir, x_fp32)
        emu_mixed = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg_onchip)
        emu_ref = GoldenTileEmulator(ref_res.pkg_bytes, hw_config=cfg_ddr)
        got_mixed = np.asarray(emu_mixed.run(q_in), dtype=ref.dtype).reshape(-1)
        got_ref = np.asarray(emu_ref.run(q_in), dtype=ref.dtype).reshape(-1)
        self.assertTrue(np.array_equal(got_mixed, ref), "mixed-slot emulator != GraphIR oracle")
        self.assertTrue(np.array_equal(got_ref, ref), "CNN no-onchip emulator != GraphIR oracle")
        self.assertTrue(np.array_equal(got_mixed, got_ref), "mixed-slot != all-DDR output")
        self.assertTrue(np.any(emu_mixed.last_onchip_arena), "mixed plan never touched on-chip arena")
        self.assertGreater(int(emu_mixed.last_hw_cycles), 0)

        # Mechanical mockplan replay: 0-ULP for both mixed and all-DDR packages.
        mock_mixed = run_mock_plan(res.pkg_bytes, q_in, hw_config=cfg_onchip, force_serial=True)
        mock_ddr = run_mock_plan(ref_res.pkg_bytes, q_in, hw_config=cfg_ddr, force_serial=True)
        self.assertTrue(
            np.array_equal(np.asarray(mock_mixed.output, dtype=ref.dtype).reshape(-1), ref),
            "mixed-slot mockplan != GraphIR oracle",
        )
        self.assertTrue(
            np.array_equal(np.asarray(mock_ddr.output, dtype=ref.dtype).reshape(-1), ref),
            "all-DDR mockplan != GraphIR oracle",
        )

    def test_02_representative_cnn_64k_all_onchip_tile_blocked_0ulp(self) -> None:
        cfg_onchip = self._cfg(HWFeature.VIT, _ONCHIP_BYTES)
        cfg_ddr = self._cfg(HWFeature.VIT, 0)
        res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_onchip)
        ref_res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_ddr)
        parsed = res.parsed
        plan = parsed.plan

        # All pure-HW roots fit: canonical pure 6-slot all-ONCHIP plan.
        self.assertEqual(len(plan.buffers), 6)
        self.assertEqual(res.normalized_layout.arena_ddr_slot, 4)
        self.assertGreater(int(parsed.plan_header.total_onchip_bytes), 0)
        self.assertEqual(
            int(parsed.plan_header.total_arena_bytes),
            int(res.lowered.arena_bytes),
        )
        self.assertGreaterEqual(
            int(plan.buffers[4].size),
            int(parsed.plan_header.total_onchip_bytes),
        )
        slot_kinds = _slot_layout_kinds(plan)
        self.assertEqual(slot_kinds.get(4), {int(ps.LayoutKind.ONCHIP)})
        tb_names = set(res.normalized_layout.tile_blocked_tensor_names)
        self.assertTrue(tb_names)
        name_to_tensor = dict(zip(res.normalized_layout.tensor_names, plan.tensors))
        for tb_name in tb_names:
            tensor = name_to_tensor[tb_name]
            self.assertEqual(int(tensor.layout_kind), int(ps.LayoutKind.ONCHIP))
            self.assertEqual(int(tensor.spans[0].buffer_slot), 4)
        # Tile-blocked layer flags are preserved even though descriptor layout is ONCHIP.
        tb_step = next(
            st for st in res.normalized_layout.steps
            if int(st.op_record.layer_flags) & int(0x8000)
        )
        self.assertTrue(int(tb_step.op_record.layer_flags) & int(0x8000))
        self.assertTrue(
            all(int(t.layout_kind) != int(ps.LayoutKind.TILED_BLOCKED) for t in plan.tensors)
        )

        graph_ir = res.graph_ir
        x_fp32, q_in = _make_input_pair(graph_ir, seed=5153)
        ref = _ir_quantized_reference(graph_ir, x_fp32)
        emu_onchip = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg_onchip)
        emu_ddr = GoldenTileEmulator(ref_res.pkg_bytes, hw_config=cfg_ddr)
        got_onchip = np.asarray(emu_onchip.run(q_in), dtype=ref.dtype).reshape(-1)
        got_ddr = np.asarray(emu_ddr.run(q_in), dtype=ref.dtype).reshape(-1)
        self.assertTrue(np.array_equal(got_onchip, ref), "all-ONCHIP CNN emulator != GraphIR oracle")
        self.assertTrue(np.array_equal(got_ddr, ref), "all-DDR CNN emulator != GraphIR oracle")
        self.assertTrue(np.array_equal(got_onchip, got_ddr))
        self.assertTrue(np.any(emu_onchip.last_onchip_arena))
        mock_onchip = run_mock_plan(res.pkg_bytes, q_in, hw_config=cfg_onchip, force_serial=True)
        mock_ddr = run_mock_plan(ref_res.pkg_bytes, q_in, hw_config=cfg_ddr, force_serial=True)
        self.assertTrue(
            np.array_equal(np.asarray(mock_onchip.output, dtype=ref.dtype).reshape(-1), ref),
            "all-ONCHIP CNN mockplan != GraphIR oracle",
        )
        self.assertTrue(
            np.array_equal(np.asarray(mock_ddr.output, dtype=ref.dtype).reshape(-1), ref),
            "all-DDR CNN mockplan != GraphIR oracle",
        )

    def test_02b_capacity_limited_partial_onchip_subset_and_0ulp(self) -> None:
        cfg_small = self._cfg(HWFeature.VIT, 1024)
        res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_small)
        parsed = res.parsed
        plan = parsed.plan

        self.assertEqual(len(plan.buffers), 7)
        self.assertEqual(int(parsed.plan_header.total_onchip_bytes), 1024)
        self.assertEqual(int(res.lowered.onchip_bytes_used), 1024)
        slot_kinds = _slot_layout_kinds(plan)
        self.assertEqual(slot_kinds.get(4), {int(ps.LayoutKind.ONCHIP)})
        self.assertTrue(slot_kinds.get(6))
        self.assertNotIn(int(ps.LayoutKind.ONCHIP), slot_kinds[6])
        self.assertLess(int(parsed.plan_header.total_onchip_bytes), _ONCHIP_BYTES)

        graph_ir = res.graph_ir
        x_fp32, q_in = _make_input_pair(graph_ir, seed=5151)
        ref = _ir_quantized_reference(graph_ir, x_fp32)
        emu_small = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg_small)
        got = np.asarray(emu_small.run(q_in), dtype=ref.dtype).reshape(-1)
        self.assertTrue(np.array_equal(got, ref), "capacity-limited mixed emulator != GraphIR oracle")
        self.assertTrue(np.any(emu_small.last_onchip_arena))
        mock_small = run_mock_plan(res.pkg_bytes, q_in, hw_config=cfg_small, force_serial=True)
        self.assertTrue(
            np.array_equal(np.asarray(mock_small.output, dtype=ref.dtype).reshape(-1), ref),
            "capacity-limited mixed mockplan != GraphIR oracle",
        )

    def test_03_pure_all_onchip_mlp_preserved_and_no_mixed_slots(self) -> None:
        cfg_onchip = self._cfg(HWFeature.CORE_BASE, _ONCHIP_BYTES)
        cfg_ddr = self._cfg(HWFeature.CORE_BASE, 0)
        res = pb.compile_onnx_to_v6_package(self.mlp_proto, hw_config=cfg_onchip)
        ref_res = pb.compile_onnx_to_v6_package(self.mlp_proto, hw_config=cfg_ddr)
        parsed = res.parsed
        plan = parsed.plan

        self.assertEqual(len(plan.buffers), 6)
        self.assertEqual(res.normalized_layout.arena_ddr_slot, 4)
        self.assertGreater(int(parsed.plan_header.total_onchip_bytes), 0)
        self.assertEqual(
            int(parsed.plan_header.total_onchip_bytes),
            int(res.normalized_layout.total_onchip_bytes),
        )
        slot_kinds = _slot_layout_kinds(plan)
        self.assertEqual(slot_kinds.get(4), {int(ps.LayoutKind.ONCHIP)})
        for slot, kinds in sorted(slot_kinds.items()):
            if int(ps.LayoutKind.ONCHIP) in kinds:
                self.assertEqual(kinds, {int(ps.LayoutKind.ONCHIP)}, f"slot {slot} mixed")
        self.assertTrue(
            any(int(t.layout_kind) == int(ps.LayoutKind.ONCHIP) for t in plan.tensors)
        )

        # Emulator parity for pure ONCHIP vs all-DDR compile on identical input bytes.
        in_binding = next(
            b for b in res.normalized_layout.io_records if int(b.direction) == 0
        )
        rng = np.random.default_rng(5152)
        q_in = rng.integers(-128, 128, size=int(in_binding.byte_size), dtype=np.int8)
        emu_onchip = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg_onchip)
        emu_ddr = GoldenTileEmulator(ref_res.pkg_bytes, hw_config=cfg_ddr)
        got_onchip = np.asarray(emu_onchip.run(q_in)).reshape(-1)
        got_ddr = np.asarray(emu_ddr.run(q_in)).reshape(-1)
        self.assertTrue(np.array_equal(got_onchip, got_ddr))
        self.assertTrue(np.any(emu_onchip.last_onchip_arena))
        self.assertTrue(np.array_equal(got_onchip, got_ddr))
        mock_onchip = run_mock_plan(res.pkg_bytes, q_in, hw_config=cfg_onchip, force_serial=True)
        self.assertTrue(
            np.array_equal(np.asarray(mock_onchip.output).reshape(-1), got_onchip),
            "pure all-ONCHIP mockplan != emulator output",
        )


if __name__ == "__main__":
    unittest.main()
