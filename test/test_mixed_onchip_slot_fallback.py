#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 5 V-SIM fix: mixed ONCHIP/DDR arena slot determinism and all-DDR fallback.

v6 buffer slot 4 (`BUFFER_SLOT_ARENA`) maps every intermediate activation through a
single runtime binding space: either an exclusively ONCHIP slot (per-core space 7) or
an all-DDR slot.  `plan_static_arena()` must therefore fall back deterministically to
all-DDR allocations whenever ONCHIP candidates coexist with non-ONCHIP slot-4 roots
(including TILE_BLOCKED roots whose descriptors are normalized to RAW).

Covered:
  * representative CNN with ONCHIP arena capacity emits zero ONCHIP tensors,
    `total_onchip_bytes == 0`, and truthful `arena_plan` diagnostics;
  * slot 4 contains only non-ONCHIP intermediate descriptors and no slot anywhere mixes
    ONCHIP and non-ONCHIP layouts;
  * the fallback package executes 0-ULP against the independent GraphIR evaluator and
    matches the identical all-DDR (onchip=0) compilation;
  * pure all-ONCHIP plans (representative GEMM MLP) still emit exclusively ONCHIP
    slot 4 layouts with nonzero `total_onchip_bytes` and 0-ULP emulator parity.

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

    def test_01_mixed_cnn_falls_back_to_all_ddr_and_emulates_0ulp(self) -> None:
        cfg_onchip = self._cfg(HWFeature.VIT, _ONCHIP_BYTES)
        cfg_ddr = self._cfg(HWFeature.VIT, 0)
        res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_onchip)
        ref_res = pb.compile_onnx_to_v6_package(self.cnn_proto, hw_config=cfg_ddr)

        parsed = res.parsed
        plan = parsed.plan
        self.assertEqual(int(parsed.plan_header.total_onchip_bytes), 0)
        self.assertEqual(int(res.lowered.onchip_bytes_used), 0)
        self.assertEqual(int(res.normalized_layout.total_onchip_bytes), 0)
        self.assertEqual(
            int(parsed.plan_header.total_arena_bytes),
            int(res.normalized_layout.arena_bytes),
        )
        self.assertTrue(
            all(int(t.layout_kind) != int(ps.LayoutKind.ONCHIP) for t in plan.tensors),
            "mixed ONCHIP/DDR plan must fall back to zero ONCHIP descriptors",
        )

        slot_kinds = _slot_layout_kinds(plan)
        for slot, kinds in sorted(slot_kinds.items()):
            if int(ps.LayoutKind.ONCHIP) in kinds:
                self.assertEqual(
                    kinds,
                    {int(ps.LayoutKind.ONCHIP)},
                    f"buffer slot {slot} mixes ONCHIP and non-ONCHIP layouts",
                )
        slot4_kinds = slot_kinds.get(4, set())
        self.assertTrue(slot4_kinds, "CNN fallback must still use arena slot 4")
        self.assertNotIn(int(ps.LayoutKind.ONCHIP), slot4_kinds)
        self.assertTrue(
            slot4_kinds <= {int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW)},
            f"unexpected slot 4 layouts: {sorted(slot4_kinds)}",
        )

        # Diagnostics must truthfully report the all-DDR fallback.
        arena_notes = {
            rec.pass_name: rec for rec in res.lowered.pass_diagnostics
        }.get("arena_plan")
        self.assertIsNotNone(arena_notes)
        assert arena_notes is not None
        self.assertIn("onchip_bytes_used=0", arena_notes.notes)
        self.assertEqual(dict(arena_notes.metadata).get("onchip_bytes_used"), "0")

        # The onchip-capacity compile must still execute 0-ULP against the GraphIR oracle
        # and produce the exact same output as the no-onchip compilation.
        graph_ir = res.graph_ir
        x_fp32, q_in = _make_input_pair(graph_ir, seed=5150)
        ref = _ir_quantized_reference(graph_ir, x_fp32)
        emu_mixed = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg_onchip)
        emu_ref = GoldenTileEmulator(ref_res.pkg_bytes, hw_config=cfg_ddr)
        got_mixed = np.asarray(emu_mixed.run(q_in), dtype=ref.dtype).reshape(-1)
        got_ref = np.asarray(emu_ref.run(q_in), dtype=ref.dtype).reshape(-1)
        self.assertTrue(np.array_equal(got_mixed, ref), "CNN fallback emulator != GraphIR oracle")
        self.assertTrue(np.array_equal(got_ref, ref), "CNN no-onchip emulator != GraphIR oracle")
        self.assertTrue(np.array_equal(got_mixed, got_ref), "CNN fallback != no-onchip output")
        self.assertGreater(int(emu_mixed.last_hw_cycles), 0)

    def test_02_pure_all_onchip_mlp_preserved_and_no_mixed_slots(self) -> None:
        cfg_onchip = self._cfg(HWFeature.CORE_BASE, _ONCHIP_BYTES)
        cfg_ddr = self._cfg(HWFeature.CORE_BASE, 0)
        res = pb.compile_onnx_to_v6_package(self.mlp_proto, hw_config=cfg_onchip)
        ref_res = pb.compile_onnx_to_v6_package(self.mlp_proto, hw_config=cfg_ddr)
        parsed = res.parsed
        plan = parsed.plan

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
        rng = np.random.default_rng(5151)
        q_in = rng.integers(-128, 128, size=int(in_binding.byte_size), dtype=np.int8)
        emu_onchip = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg_onchip)
        emu_ddr = GoldenTileEmulator(ref_res.pkg_bytes, hw_config=cfg_ddr)
        got_onchip = np.asarray(emu_onchip.run(q_in)).reshape(-1)
        got_ddr = np.asarray(emu_ddr.run(q_in)).reshape(-1)
        self.assertTrue(np.array_equal(got_onchip, got_ddr))
        self.assertTrue(np.any(emu_onchip.last_onchip_arena))


if __name__ == "__main__":
    unittest.main()
