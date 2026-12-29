#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1 WP L2.3 unit tests: Clean-Room Emulator & MockPlanRuntime 0-ULP ONCHIP Staging.

Verifies ADR-0026 / Plan §3.7.2 L2.3 across BOTH clean-room ``compiler/emulator.py``
(``GoldenTileEmulator``) AND synchronized mechanical ``test/harness/mock_plan_runtime.py``
(``MockPlanRuntime`` / ``run_mock_plan``):
  1. M=32 single GEMM (``OpType.SLICE`` and ``OpType.CONCAT`` COPY_2D staging): 0-ULP bit-exact
     match vs DDR baseline, strictly 1 ``COPY_2D`` descriptor executed, ``total_onchip_bytes > 0``.
  2. M=32 1-to-N fan-out (``gate_proj + up_proj``): 0-ULP on both outputs sharing 1 single
     ``COPY_2D`` ONCHIP root.
  3. M=32 ``COPY_IN`` + ``COPY_OUT`` chained GEMMs: 0-ULP on both outputs (2 ``COPY_2D`` steps).
  4. Mixed slot 4 ONCHIP + slot 6 DDR sibling + capacity overflow deterministic DDR fallback:
     0-ULP match across emulator and mockplan.
  5. M=1 ``TensorDMA`` ``rd_target_match`` gated to DDR (``auto`` = 0 ``COPY_2D``,
     ``force_m1`` = 1 ``COPY_2D``; both 0-ULP).
  6. Negative matrix: ONCHIP capacity exceeded (``ARENA_TOO_SMALL``), ``LayoutKind.TILED_BLOCKED=2``,
     external host ONCHIP / tile-blocked view binding, mixed-slot violation, scatter ``>1 COPY_2D``,
     and ``STATE_INOUT`` staying strictly non-ONCHIP ``HOST_VISIBLE``-only.
  7. Fault / recovery matrix: injected ``abort`` / ``error`` / ``timeout`` mid-execution (after
     ``COPY_IN`` populates ONCHIP) + ``reset()`` / ``soft_reset()`` verifies zero deadlock,
     zero leaked slots, zero stale commands, zero residual ONCHIP data, and 0-ULP next run.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct
import sys
import unittest
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    IO_DIR_STATE_INOUT,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import _plan_contract_gen as pg  # noqa: E402
from litenpu.compiler import packer  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import (  # noqa: E402
    GoldenTileEmulator,
    V6PackageError,
)
from litenpu.compiler.passes.activation_placement import (  # noqa: E402
    ActivationPlacementPolicy,
    StagingStepOpChoice,
)
from test.harness import mock_plan_runtime as mpr  # noqa: E402
from test.test_l2_2b_onchip_staging_emitter import (  # noqa: E402
    _build_copy_in_out_reuse_onnx,
    _build_fanout_gate_up_onnx,
    _build_mixed_slot4_slot6_onnx,
    _build_single_gemm_onnx,
    _hw_xcku5p_128k,
)


# Helpers ------------------------------------------------------------------------------------------

def _make_sample_inputs(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x_uniform = rng.integers(-64, 65, size=(int(rows), int(cols)), dtype=np.int8)
    pattern = np.array([-128, 127, 0, -1, 1, -64, 63, -127], dtype=np.int8)
    total = int(rows) * int(cols)
    x_boundary = pattern[np.arange(total) % len(pattern)].reshape(int(rows), int(cols)).copy()
    return x_uniform, x_boundary


def _fnv1a64(data: bytes) -> int:
    h = int(pg.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(pg.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _mutate_v6_section(pkg_bytes: bytes, section_id: int, mutator) -> bytes:
    """Mutate a v6 section payload in place and repair section CRC/FNV1a64 + payload CRC32."""
    bad = bytearray(pkg_bytes)
    dir_off, entry_size = struct.unpack_from("<2I", bad, 72)
    (section_count,) = struct.unpack_from("<I", bad, 16)
    (total_size,) = struct.unpack_from("<I", bad, 12)
    for idx in range(section_count):
        eoff = dir_off + idx * entry_size
        sid, _flags, sec_off, sec_size, _align, _crc, _res, _hash = struct.unpack_from(
            "<HHIIIIIQ", bad, eoff
        )
        if int(sid) != int(section_id):
            continue
        payload = bytearray(bad[sec_off : sec_off + sec_size])
        mutator(payload)
        bad[sec_off : sec_off + sec_size] = payload
        struct.pack_into("<I", bad, eoff + 16, zlib.crc32(bytes(payload)) & 0xFFFFFFFF)
        struct.pack_into("<Q", bad, eoff + 24, _fnv1a64(bytes(payload)))
        struct.pack_into(
            "<I", bad, 28, zlib.crc32(bytes(bad[128:total_size])) & 0xFFFFFFFF
        )
        return bytes(bad)
    raise AssertionError(f"section_id={section_id} not found in package")


def _rebuild_with_mutated_op_record(
    parsed: ps.ParsedPackage,
    step_idx: int,
    **op_updates,
) -> bytes:
    """Rebuild a valid v6 package with one OpRecord mutated (valid CRCs and LCP2 layout)."""
    hdr = pp.unpack_constants_header(parsed.constants)
    op_raw = parsed.constants[hdr.op_records_offset : hdr.op_records_offset + hdr.op_records_size]
    ops = list(pp.unpack_op_records(op_raw, int(hdr.record_count)))
    ops[step_idx] = replace(ops[step_idx], **op_updates)
    new_const = bytearray(parsed.constants)
    new_op_raw = pp.pack_op_records(ops)
    new_const[hdr.op_records_offset : hdr.op_records_offset + len(new_op_raw)] = new_op_raw
    new_plan = replace(parsed.plan, constants=bytes(new_const))
    return ps.build_v6_package(new_plan)


def _build_state_inout_gemm_add_onnx(
    m_rows: int = 32,
    cols: int = 256,
    *,
    seed: int = 901,
) -> onnx.ModelProto:
    """Pure-HW stateful model: X[M,C] -> GEMM -> H; state_out = H + state_in; Y = GEMM(H)."""
    rng = np.random.default_rng(int(seed))
    w0 = rng.integers(-24, 25, size=(cols, cols), dtype=np.int8)
    w1 = rng.integers(-24, 25, size=(cols, cols), dtype=np.int8)
    inits = [
        numpy_helper.from_array(np.array(0.05, dtype=np.float32), name="s_act"),
        numpy_helper.from_array(np.array(0.02, dtype=np.float32), name="s_w"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), name="zp_0"),
        numpy_helper.from_array(w0, name="W0_q"),
        numpy_helper.from_array(w1, name="W1_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["state_in", "s_act", "zp_0"], ["S_dq"], name="dq_s"),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"], name="dq_w0"),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H_fp"], name="proj_h"),
        helper.make_node("QuantizeLinear", ["H_fp", "s_act", "zp_0"], ["H_q"], name="q_h"),
        helper.make_node("DequantizeLinear", ["H_q", "s_act", "zp_0"], ["H_dq"], name="dq_h"),
        helper.make_node("Add", ["H_dq", "S_dq"], ["S_next_fp"], name="state_add"),
        helper.make_node("QuantizeLinear", ["S_next_fp", "s_act", "zp_0"], ["state_out"], name="q_s_next"),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"], name="dq_w1"),
        helper.make_node("MatMul", ["H_dq", "W1_dq"], ["Y_fp"], name="proj_y"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"], name="q_y"),
    ]
    graph = helper.make_graph(
        nodes,
        "state_inout_onchip_qdq",
        [
            helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, cols]),
            helper.make_tensor_value_info("state_in", TensorProto.INT8, [m_rows, cols]),
        ],
        [
            helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, cols]),
            helper.make_tensor_value_info("state_out", TensorProto.INT8, [m_rows, cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _assert_multi_outputs_0ulp(
    tc: unittest.TestCase,
    ref_map: dict[str, np.ndarray],
    got_map: dict[str, np.ndarray],
    *,
    label: str,
) -> None:
    tc.assertEqual(set(ref_map.keys()), set(got_map.keys()), f"{label}: output key mismatch")
    for key in sorted(ref_map.keys()):
        ref_flat = np.asarray(ref_map[key]).reshape(-1)
        got_flat = np.asarray(got_map[key]).reshape(-1)
        tc.assertEqual(ref_flat.dtype, got_flat.dtype, f"{label}[{key}]: dtype mismatch")
        tc.assertEqual(ref_flat.shape, got_flat.shape, f"{label}[{key}]: size mismatch")
        tc.assertTrue(
            np.array_equal(ref_flat, got_flat),
            f"{label}[{key}]: max abs diff = {int(np.max(np.abs(ref_flat.astype(np.int32) - got_flat.astype(np.int32))))}",
        )


def _nonzero_bo_bases(parsed: ps.ParsedPackage) -> tuple[int, ...]:
    return tuple(0x00100000 + slot * 0x00200000 for slot in range(len(parsed.buffers)))


# Test Suite ---------------------------------------------------------------------------------------

class TestL23OnchipStagingEmulator(unittest.TestCase):
    """End-to-end clean-room emulator + mechanical mockplan 0-ULP ONCHIP staging tests."""

    # 1. M=32 single GEMM (SLICE & CONCAT staging) -------------------------------------------------

    def test_01_m32_single_gemm_slice_and_concat_0ulp_emu_and_mockplan(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_single_gemm_onnx(32, 3584, 64, name="l23_m32_single_gemm", seed=101)

        ddr_base = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        staged_slice = packer.compile_onnx_to_package(
            model, hw_config=hw, onchip_io_staging="auto", strict_hw=True
        )
        staged_concat = pb.compile_onnx_to_v6_package(
            model,
            hw_config=hw,
            placement_policy=ActivationPlacementPolicy(staging_copy_op=StagingStepOpChoice.CONCAT),
        )

        emu_ddr = GoldenTileEmulator(ddr_base.pkg_bytes, hw_config=hw)
        emu_slice = GoldenTileEmulator(staged_slice.pkg_bytes, hw_config=hw)
        emu_concat = GoldenTileEmulator(staged_concat.pkg_bytes, hw_config=hw)
        rt_ddr = mpr.MockPlanRuntime(ddr_base.pkg_bytes, hw_config=hw)
        rt_slice = mpr.MockPlanRuntime(staged_slice.pkg_bytes, hw_config=hw)
        rt_concat = mpr.MockPlanRuntime(staged_concat.pkg_bytes, hw_config=hw)

        for tag, x in zip(("uniform", "boundary"), _make_sample_inputs(32, 3584, seed=1101)):
            with self.subTest(sample=tag):
                y_emu_ddr = np.asarray(emu_ddr.run(x), dtype=np.int8).reshape(-1)
                y_emu_slice = np.asarray(emu_slice.run(x), dtype=np.int8).reshape(-1)
                y_emu_concat = np.asarray(emu_concat.run(x), dtype=np.int8).reshape(-1)

                r_mpr_ddr = rt_ddr.run(x)
                r_mpr_slice = rt_slice.run(x, bo_bases=_nonzero_bo_bases(staged_slice.parsed_package))
                r_mpr_slice_serial = rt_slice.run(x, force_serial=True)
                r_mpr_concat = rt_concat.run(x, bo_bases=_nonzero_bo_bases(staged_concat.parsed))

                # 0-ULP across DDR baseline, ONCHIP SLICE, ONCHIP CONCAT, Emulator, and MockPlan.
                np.testing.assert_array_equal(y_emu_slice, y_emu_ddr)
                np.testing.assert_array_equal(y_emu_concat, y_emu_ddr)
                np.testing.assert_array_equal(r_mpr_ddr.output, y_emu_ddr)
                np.testing.assert_array_equal(r_mpr_slice.output, y_emu_ddr)
                np.testing.assert_array_equal(r_mpr_slice_serial.output, y_emu_ddr)
                np.testing.assert_array_equal(r_mpr_concat.output, y_emu_ddr)

                # Verify strictly 1 COPY_2D descriptor executed & total_onchip_bytes > 0.
                self.assertEqual(emu_ddr.last_copy2d_count, 0)
                self.assertEqual(emu_ddr.header.required_onchip_bytes, 0)
                self.assertEqual(emu_slice.last_copy2d_count, 1)
                self.assertEqual(emu_slice.last_copy2d_ops[0]["op_type"], "SLICE")
                self.assertEqual(emu_slice.last_copy2d_ops[0]["direction"], "copy_in")
                self.assertEqual(emu_slice.last_copy2d_ops[0]["in_space"], int(AddrSpaceID.INPUT))
                self.assertEqual(emu_slice.last_copy2d_ops[0]["out_space"], int(AddrSpaceID.ONCHIP))
                self.assertEqual(emu_slice.header.required_onchip_bytes, 32 * 3584)
                self.assertTrue(np.any(emu_slice.last_onchip_arena))

                self.assertEqual(emu_concat.last_copy2d_count, 1)
                self.assertEqual(emu_concat.last_copy2d_ops[0]["op_type"], "CONCAT")
                self.assertEqual(emu_concat.header.required_onchip_bytes, 32 * 3584)
                self.assertTrue(np.any(emu_concat.last_onchip_arena))

                self.assertEqual(r_mpr_ddr.metadata["copy2d_descriptors_executed"], 0)
                self.assertEqual(r_mpr_ddr.metadata["total_onchip_bytes"], 0)
                self.assertEqual(r_mpr_slice.metadata["copy2d_descriptors_executed"], 1)
                self.assertEqual(r_mpr_slice.metadata["total_onchip_bytes"], 32 * 3584)
                self.assertTrue(r_mpr_slice.metadata["slot4_is_onchip"])
                self.assertEqual(r_mpr_slice.step_stats[0]["math_execution_mode"], "copy2d_staging_template")
                self.assertTrue(np.any(r_mpr_slice.buffers[4]))
                self.assertEqual(r_mpr_concat.metadata["copy2d_descriptors_executed"], 1)
                self.assertEqual(r_mpr_concat.step_stats[0]["op_type"], "CONCAT")
                self.assertEqual(r_mpr_concat.step_stats[0]["math_execution_mode"], "copy2d_staging_template")

    # 2. M=32 1-to-N Fan-Out (`gate_proj + up_proj` sharing 1 COPY_2D ONCHIP root) -----------------

    def test_02_m32_fanout_gate_up_proj_single_copy2d_0ulp(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_fanout_gate_up_onnx(32, 3584, 64, seed=202)
        ddr_base = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        staged = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")

        emu_ddr = GoldenTileEmulator(ddr_base.pkg_bytes, hw_config=hw)
        emu_on = GoldenTileEmulator(staged.pkg_bytes, hw_config=hw)
        rt_ddr = mpr.MockPlanRuntime(ddr_base.pkg_bytes, hw_config=hw)
        rt_on = mpr.MockPlanRuntime(staged.pkg_bytes, hw_config=hw)

        for tag, x in zip(("uniform", "boundary"), _make_sample_inputs(32, 3584, seed=2202)):
            with self.subTest(sample=tag):
                out_emu_ddr = emu_ddr.run_multi({"X": x})
                out_emu_on = emu_on.run_multi({"X": x})
                r_mpr_ddr = rt_ddr.run({"X": x})
                r_mpr_on = rt_on.run({"X": x}, bo_bases=_nonzero_bo_bases(staged.parsed_package))
                r_mpr_on_serial = rt_on.run({"X": x}, force_serial=True)

                _assert_multi_outputs_0ulp(self, out_emu_ddr, out_emu_on, label="emu fanout")
                _assert_multi_outputs_0ulp(self, out_emu_ddr, r_mpr_ddr.output_by_name, label="mpr ddr fanout")
                _assert_multi_outputs_0ulp(self, out_emu_ddr, r_mpr_on.output_by_name, label="mpr on fanout")
                _assert_multi_outputs_0ulp(
                    self, out_emu_ddr, r_mpr_on_serial.output_by_name, label="mpr on serial fanout"
                )

                # Strictly 1 COPY_2D shared by BOTH gate_proj & up_proj.
                self.assertEqual(emu_on.last_copy2d_count, 1)
                self.assertEqual(emu_on.header.required_onchip_bytes, 32 * 3584)
                self.assertTrue(np.any(emu_on.last_onchip_arena))
                self.assertEqual(r_mpr_on.metadata["copy2d_descriptors_executed"], 1)
                self.assertEqual(r_mpr_on.metadata["copy2d_staging_steps"], [0])
                self.assertEqual(r_mpr_on.metadata["dispatch_waves"], [[0], [1, 2]])

    # 3. M=32 COPY_IN + COPY_OUT chained GEMMs -----------------------------------------------------

    def test_03_m32_copy_in_and_copy_out_chained_gemms_0ulp(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_copy_in_out_reuse_onnx(32, 256, seed=303)
        ddr_base = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        staged = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        staged_concat = pb.compile_onnx_to_v6_package(
            model,
            hw_config=hw,
            placement_policy=ActivationPlacementPolicy(staging_copy_op=StagingStepOpChoice.CONCAT),
        )

        emu_ddr = GoldenTileEmulator(ddr_base.pkg_bytes, hw_config=hw)
        emu_on = GoldenTileEmulator(staged.pkg_bytes, hw_config=hw)
        emu_concat = GoldenTileEmulator(staged_concat.pkg_bytes, hw_config=hw)
        rt_ddr = mpr.MockPlanRuntime(ddr_base.pkg_bytes, hw_config=hw)
        rt_on = mpr.MockPlanRuntime(staged.pkg_bytes, hw_config=hw)
        rt_concat = mpr.MockPlanRuntime(staged_concat.pkg_bytes, hw_config=hw)

        for tag, x in zip(("uniform", "boundary"), _make_sample_inputs(32, 256, seed=3303)):
            with self.subTest(sample=tag):
                out_emu_ddr = emu_ddr.run_multi({"X": x})
                out_emu_on = emu_on.run_multi({"X": x})
                out_emu_concat = emu_concat.run_multi({"X": x})
                r_mpr_ddr = rt_ddr.run({"X": x})
                r_mpr_on = rt_on.run({"X": x}, bo_bases=_nonzero_bo_bases(staged.parsed_package))
                r_mpr_on_serial = rt_on.run({"X": x}, force_serial=True)
                r_mpr_concat = rt_concat.run({"X": x})

                _assert_multi_outputs_0ulp(self, out_emu_ddr, out_emu_on, label="emu copy_in_out")
                _assert_multi_outputs_0ulp(self, out_emu_ddr, out_emu_concat, label="emu copy_in_out concat")
                _assert_multi_outputs_0ulp(self, out_emu_ddr, r_mpr_ddr.output_by_name, label="mpr ddr copy_in_out")
                _assert_multi_outputs_0ulp(self, out_emu_ddr, r_mpr_on.output_by_name, label="mpr on copy_in_out")
                _assert_multi_outputs_0ulp(
                    self, out_emu_ddr, r_mpr_on_serial.output_by_name, label="mpr serial copy_in_out"
                )
                _assert_multi_outputs_0ulp(
                    self, out_emu_ddr, r_mpr_concat.output_by_name, label="mpr concat copy_in_out"
                )

                # Strictly 2 COPY_2D descriptors: COPY_IN (step 0) + COPY_OUT (step 2).
                self.assertEqual(emu_on.last_copy2d_count, 2)
                self.assertEqual([op["direction"] for op in emu_on.last_copy2d_ops], ["copy_in", "copy_out"])
                self.assertEqual(emu_concat.last_copy2d_count, 2)
                self.assertEqual([op["op_type"] for op in emu_concat.last_copy2d_ops], ["CONCAT", "CONCAT"])
                self.assertEqual(r_mpr_on.metadata["copy2d_descriptors_executed"], 2)
                self.assertEqual(r_mpr_on.metadata["copy2d_staging_steps"], [0, 2])
                self.assertEqual(r_mpr_on.step_stats[0]["copy2d_direction"], "copy_in")
                self.assertEqual(r_mpr_on.step_stats[2]["copy2d_direction"], "copy_out")

    # 4. Mixed slot 4 ONCHIP + slot 6 DDR sibling + capacity overflow DDR fallback -----------------

    def test_04_mixed_slot4_slot6_and_capacity_overflow_fallback_0ulp(self) -> None:
        hw_128k = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        hw_ddr = _hw_xcku5p_128k(onchip_bytes=0)

        # A. Mixed slot 4 ONCHIP + slot 6 DDR sibling model (with RW-3.1 internal tile-blocked root).
        mixed_model = _build_mixed_slot4_slot6_onnx(32, 256, 5120, seed=606)
        c_ddr = packer.compile_onnx_to_package(mixed_model, hw_config=hw_ddr, onchip_io_staging="off")
        c_mix = packer.compile_onnx_to_package(mixed_model, hw_config=hw_128k, onchip_io_staging="auto")
        self.assertEqual(len(c_mix.parsed_package.buffers), 7)

        emu_ddr = GoldenTileEmulator(c_ddr.pkg_bytes, hw_config=hw_ddr)
        emu_mix = GoldenTileEmulator(c_mix.pkg_bytes, hw_config=hw_128k)
        rt_ddr = mpr.MockPlanRuntime(c_ddr.pkg_bytes, hw_config=hw_ddr)
        rt_mix = mpr.MockPlanRuntime(c_mix.pkg_bytes, hw_config=hw_128k)

        for tag, x in zip(("uniform", "boundary"), _make_sample_inputs(32, 256, seed=4404)):
            with self.subTest(case="mixed_4_6", sample=tag):
                y_emu_ddr = np.asarray(emu_ddr.run(x), dtype=np.int8).reshape(-1)
                y_emu_mix = np.asarray(emu_mix.run(x), dtype=np.int8).reshape(-1)
                r_mpr_ddr = rt_ddr.run(x)
                r_mpr_mix = rt_mix.run(x, bo_bases=_nonzero_bo_bases(c_mix.parsed_package))

                np.testing.assert_array_equal(y_emu_mix, y_emu_ddr)
                np.testing.assert_array_equal(r_mpr_ddr.output, y_emu_ddr)
                np.testing.assert_array_equal(r_mpr_mix.output, y_emu_ddr)

                self.assertEqual(emu_mix.last_copy2d_count, 1)
                self.assertTrue(np.any(emu_mix.last_onchip_arena))
                self.assertEqual(r_mpr_mix.metadata["copy2d_descriptors_executed"], 1)
                self.assertTrue(r_mpr_mix.metadata["slot4_is_onchip"])
                self.assertTrue(r_mpr_mix.metadata["has_slot6_ddr_sibling"])
                self.assertTrue(np.any(r_mpr_mix.buffers[4]))
                self.assertTrue(np.any(r_mpr_mix.buffers[6]))

        # B. Capacity overflow deterministic DDR fallback (32 * 4608 = 144 KiB > 128 KiB).
        ovf_model = _build_single_gemm_onnx(32, 4608, 64, name="l23_overflow_gemm", seed=404)
        c_ovf_off = packer.compile_onnx_to_package(ovf_model, hw_config=hw_128k, onchip_io_staging="off")
        c_ovf_auto = packer.compile_onnx_to_package(ovf_model, hw_config=hw_128k, onchip_io_staging="auto")
        self.assertEqual(int(c_ovf_auto.parsed_package.plan_header.total_onchip_bytes), 0)

        emu_ovf_off = GoldenTileEmulator(c_ovf_off.pkg_bytes, hw_config=hw_128k)
        emu_ovf_auto = GoldenTileEmulator(c_ovf_auto.pkg_bytes, hw_config=hw_128k)
        rt_ovf_off = mpr.MockPlanRuntime(c_ovf_off.pkg_bytes, hw_config=hw_128k)
        rt_ovf_auto = mpr.MockPlanRuntime(c_ovf_auto.pkg_bytes, hw_config=hw_128k)

        x_ovf, _ = _make_sample_inputs(32, 4608, seed=4405)
        y_off = np.asarray(emu_ovf_off.run(x_ovf), dtype=np.int8).reshape(-1)
        y_auto = np.asarray(emu_ovf_auto.run(x_ovf), dtype=np.int8).reshape(-1)
        r_off = rt_ovf_off.run(x_ovf)
        r_auto = rt_ovf_auto.run(x_ovf)

        np.testing.assert_array_equal(y_auto, y_off)
        np.testing.assert_array_equal(r_off.output, y_off)
        np.testing.assert_array_equal(r_auto.output, y_off)
        self.assertEqual(emu_ovf_auto.last_copy2d_count, 0)
        self.assertEqual(r_auto.metadata["copy2d_descriptors_executed"], 0)
        self.assertFalse(r_auto.metadata["slot4_is_onchip"])

    # 5. M=1 rd_target_match gated to DDR (`auto` = 0 COPY_2D, `force_m1` = 1 COPY_2D) -------------

    def test_05_m1_rd_target_match_gated_auto_and_force_m1_0ulp(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_single_gemm_onnx(1, 256, 256, name="l23_m1_gemm", seed=505)

        c_off = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        c_auto = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        c_m1 = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="force_m1")

        emu_off = GoldenTileEmulator(c_off.pkg_bytes, hw_config=hw)
        emu_auto = GoldenTileEmulator(c_auto.pkg_bytes, hw_config=hw)
        emu_m1 = GoldenTileEmulator(c_m1.pkg_bytes, hw_config=hw)
        rt_off = mpr.MockPlanRuntime(c_off.pkg_bytes, hw_config=hw)
        rt_auto = mpr.MockPlanRuntime(c_auto.pkg_bytes, hw_config=hw)
        rt_m1 = mpr.MockPlanRuntime(c_m1.pkg_bytes, hw_config=hw)

        for tag, x in zip(("uniform", "boundary"), _make_sample_inputs(1, 256, seed=5505)):
            with self.subTest(sample=tag):
                y_off = np.asarray(emu_off.run(x), dtype=np.int8).reshape(-1)
                y_auto = np.asarray(emu_auto.run(x), dtype=np.int8).reshape(-1)
                y_m1 = np.asarray(emu_m1.run(x), dtype=np.int8).reshape(-1)
                r_off = rt_off.run(x)
                r_auto = rt_auto.run(x)
                r_m1 = rt_m1.run(x, bo_bases=_nonzero_bo_bases(c_m1.parsed_package))

                np.testing.assert_array_equal(y_auto, y_off)
                np.testing.assert_array_equal(y_m1, y_off)
                np.testing.assert_array_equal(r_off.output, y_off)
                np.testing.assert_array_equal(r_auto.output, y_off)
                np.testing.assert_array_equal(r_m1.output, y_off)

                # `auto` gated to DDR (0 COPY_2D); `force_m1` stages via 1 COPY_2D.
                self.assertEqual(emu_auto.last_copy2d_count, 0)
                self.assertEqual(emu_auto.header.required_onchip_bytes, 0)
                self.assertEqual(r_auto.metadata["copy2d_descriptors_executed"], 0)
                self.assertFalse(r_auto.metadata["slot4_is_onchip"])

                self.assertEqual(emu_m1.last_copy2d_count, 1)
                self.assertEqual(emu_m1.last_copy2d_ops[0]["rows"], 1)
                self.assertEqual(emu_m1.last_copy2d_ops[0]["row_bytes"], 256)
                self.assertGreater(emu_m1.header.required_onchip_bytes, 0)
                self.assertTrue(np.any(emu_m1.last_onchip_arena))
                self.assertEqual(r_m1.metadata["copy2d_descriptors_executed"], 1)
                self.assertTrue(r_m1.metadata["slot4_is_onchip"])

    # 6. Negative Matrix (Capacity, TILED_BLOCKED=2, External Views, Mixed Slot, Scatter, STATE_INOUT)

    def test_06_negative_matrix_and_state_inout_non_onchip(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        model = _build_single_gemm_onnx(32, 256, 64, name="l23_neg_gemm", seed=606)
        staged = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        ddr_pkg = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        parsed_staged = staged.parsed_package
        parsed_ddr = ddr_pkg.parsed_package

        # 6A. ONCHIP capacity exceeded -> rejected with ARENA_TOO_SMALL (-7) in BOTH engines!
        over_cap_pkg = ps.build_v6_package(parsed_staged.plan, total_onchip_bytes=256 * 1024)
        with self.assertRaises(V6PackageError) as cm_emu_cap:
            GoldenTileEmulator(over_cap_pkg, hw_config=hw)
        self.assertEqual(cm_emu_cap.exception.code, int(pg.LITENPU_ERR_ARENA_TOO_SMALL))
        with self.assertRaises(V6PackageError) as cm_emu_cap_nocfg:
            GoldenTileEmulator(over_cap_pkg)
        self.assertEqual(cm_emu_cap_nocfg.exception.code, int(pg.LITENPU_ERR_ARENA_TOO_SMALL))
        with self.assertRaises(ps.PlanValidationError) as cm_mpr_cap:
            mpr.MockPlanRuntime(over_cap_pkg, hw_config=hw)
        self.assertEqual(cm_mpr_cap.exception.code, int(ps.LP_ERR_ARENA_TOO_SMALL))

        # 6A2. ONCHIP descriptor / buffer access on target with `onchip_arena_bytes == 0` rejected!
        geom_zero = ps.make_hw_geometry(
            tile_m=hw.tile_m, tile_n=hw.tile_n, tile_k=hw.tile_k,
            simd_k=hw.simd_k, lanes_n=hw.lanes_n, dma_bus_width=hw.dma_bus_width,
            onchip_arena_bytes=0,
        )
        zero_oc_plan = replace(parsed_staged.plan, hw_geometry=geom_zero, total_onchip_bytes=0)
        zero_oc_pkg = ps.build_v6_package(zero_oc_plan)
        hw_zero = _hw_xcku5p_128k(onchip_bytes=0)
        with self.assertRaises(V6PackageError) as cm_emu_z:
            GoldenTileEmulator(zero_oc_pkg, hw_config=hw_zero)
        self.assertEqual(cm_emu_z.exception.code, int(pg.LITENPU_ERR_ARENA_TOO_SMALL))
        with self.assertRaises(ps.PlanValidationError) as cm_mpr_z:
            mpr.MockPlanRuntime(zero_oc_pkg, hw_config=hw_zero)
        self.assertEqual(cm_mpr_z.exception.code, int(ps.LP_ERR_ARENA_TOO_SMALL))

        # 6A3. COPY_2D ONCHIP write range exceeding `onchip_arena_bytes` (even if total_onchip_bytes <= cap).
        bad_oc_relocs = list(parsed_staged.plan.relocs)
        for ri, rel in enumerate(bad_oc_relocs):
            if int(rel.template_byte_offset) == int(pp.HW_TILE_DESC_OFFSET_OUT_BASE) and int(rel.bo_slot) == 4:
                bad_oc_relocs[ri] = replace(rel, bo_byte_offset=124 * 1024)
                break
        oob_copy_plan = replace(parsed_staged.plan, relocs=tuple(bad_oc_relocs))
        oob_copy_pkg = ps.build_v6_package(oob_copy_plan)
        with self.assertRaises(V6PackageError) as cm_emu_oob:
            GoldenTileEmulator(oob_copy_pkg, hw_config=hw)
        self.assertEqual(cm_emu_oob.exception.code, int(pg.LITENPU_ERR_ARENA_TOO_SMALL))
        with self.assertRaises(ps.PlanValidationError) as cm_mpr_oob:
            mpr.MockPlanRuntime(oob_copy_pkg, hw_config=hw)
        self.assertEqual(cm_mpr_oob.exception.code, int(ps.LP_ERR_ARENA_TOO_SMALL))

        # 6B. LayoutKind.TILED_BLOCKED (2) rejected in BOTH engines!
        tb_tensors = list(parsed_ddr.plan.tensors)
        tb_tensors[0] = replace(tb_tensors[0], layout_kind=int(ps.LayoutKind.TILED_BLOCKED))
        tb_pkg = ps.build_v6_package(replace(parsed_ddr.plan, tensors=tuple(tb_tensors)))
        with self.assertRaises(V6PackageError) as cm_emu_tb:
            GoldenTileEmulator(tb_pkg, hw_config=hw)
        self.assertEqual(cm_emu_tb.exception.code, int(pg.LITENPU_ERR_UNSUPPORTED_OP))
        with self.assertRaises(ps.PlanValidationError) as cm_mpr_tb:
            mpr.MockPlanRuntime(tb_pkg, hw_config=hw)
        self.assertEqual(cm_mpr_tb.exception.code, int(ps.LP_ERR_UNSUPPORTED_OP))

        # 6C. External host binding directly to ONCHIP space (slot 0 / slot 5) rejected in BOTH!
        in_idx = mpr.plan_input_tensor_indices(parsed_ddr)[0]
        out_idx = mpr.plan_output_tensor_indices(parsed_ddr)[0]
        for label, tidx in (("ext_in_onchip", in_idx), ("ext_out_onchip", out_idx)):
            with self.subTest(negative=label):
                t_list = list(parsed_ddr.plan.tensors)
                t_list[tidx] = replace(t_list[tidx], layout_kind=int(ps.LayoutKind.ONCHIP))
                bad_ext_pkg = ps.build_v6_package(replace(parsed_ddr.plan, tensors=tuple(t_list)))
                with self.assertRaises(V6PackageError) as cm_e:
                    GoldenTileEmulator(bad_ext_pkg, hw_config=hw)
                self.assertEqual(cm_e.exception.code, int(pg.LITENPU_ERR_BAD_PLAN))
                with self.assertRaises(ps.PlanValidationError) as cm_m:
                    mpr.MockPlanRuntime(bad_ext_pkg, hw_config=hw)
                self.assertEqual(cm_m.exception.code, int(ps.LP_ERR_BAD_PLAN))

        # 6D. External host tile-blocked IO view (slot 0 TILE_BLOCKED_IN / slot 5 TILE_BLOCKED_OUT
        #     and HWTileDesc tile_blocked_in on INPUT space) rejected in BOTH!
        base_op0 = pp.unpack_op_records(
            parsed_ddr.constants[
                pp.unpack_constants_header(parsed_ddr.constants).op_records_offset :
                pp.unpack_constants_header(parsed_ddr.constants).op_records_offset + pp.OP_RECORD_BYTES
            ],
            1,
        )[0]
        for label, updates in (
            ("ext_in_tb_flag", {"layer_flags": int(base_op0.layer_flags) | int(LayerFlags.TILE_BLOCKED_IN)}),
            ("ext_out_tb_flag", {"layer_flags": int(base_op0.layer_flags) | int(LayerFlags.TILE_BLOCKED_OUT)}),
            ("ext_in_onchip_bit", {"out_dtype": int(base_op0.out_dtype) | int(LAYER_SPACE_IN_ONCHIP)}),
            ("ext_out_onchip_bit", {"out_dtype": int(base_op0.out_dtype) | int(LAYER_SPACE_OUT_ONCHIP)}),
        ):
            with self.subTest(negative=label):
                bad_op_pkg = _rebuild_with_mutated_op_record(parsed_ddr, 0, **updates)
                with self.assertRaises(V6PackageError):
                    GoldenTileEmulator(bad_op_pkg, hw_config=hw)
                with self.assertRaises(ps.PlanValidationError):
                    mpr.MockPlanRuntime(bad_op_pkg, hw_config=hw)

        # Descriptor-level tile_blocked_in on external INPUT space (3) rejected in BOTH!
        def _set_desc0_tb_in(tpl_buf: bytearray) -> None:
            (q_word,) = struct.unpack_from("<I", tpl_buf, 32)
            q_word |= int(hwd.pack_bitfield("quant_cfg", "tile_blocked_in", 1))
            struct.pack_into("<I", tpl_buf, 32, q_word)

        bad_desc_tb_pkg = _mutate_v6_section(ddr_pkg.pkg_bytes, int(pg.LP_SECTION_ID_TEMPLATES), _set_desc0_tb_in)
        with self.assertRaises(V6PackageError):
            GoldenTileEmulator(bad_desc_tb_pkg, hw_config=hw)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(bad_desc_tb_pkg, hw_config=hw)

        # 6E. Mixed-slot violation (slot 4 ONCHIP accessed without ONCHIP flag) rejected in BOTH!
        staged_op1 = pp.unpack_op_records(
            parsed_staged.constants[
                pp.unpack_constants_header(parsed_staged.constants).op_records_offset :
                pp.unpack_constants_header(parsed_staged.constants).op_records_offset + 2 * pp.OP_RECORD_BYTES
            ],
            2,
        )[1]
        bad_mixed_pkg = _rebuild_with_mutated_op_record(
            parsed_staged,
            1,
            out_dtype=int(staged_op1.out_dtype) & ~int(LAYER_SPACE_IN_ONCHIP),
        )
        with self.assertRaises(V6PackageError):
            GoldenTileEmulator(bad_mixed_pkg, hw_config=hw)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(bad_mixed_pkg, hw_config=hw)

        # 6F. Scatter >1 COPY_2D descriptors on standalone staging step rejected in BOTH!
        copy_tpl = parsed_staged.templates[:64]
        new_templates = copy_tpl + copy_tpl + parsed_staged.templates[64:]
        new_steps = list(parsed_staged.plan.steps)
        new_steps[0] = replace(new_steps[0], template_offset=0, template_size=128)
        new_steps[1] = replace(new_steps[1], template_offset=128)
        new_relocs: list[ps.Reloc] = []
        for r in parsed_staged.plan.relocs:
            if int(r.template_byte_offset) < 64:
                new_relocs.append(r)
                new_relocs.append(replace(r, template_byte_offset=int(r.template_byte_offset) + 64))
            else:
                new_relocs.append(replace(r, template_byte_offset=int(r.template_byte_offset) + 64))
        scatter_plan = replace(
            parsed_staged.plan,
            steps=tuple(new_steps),
            templates=new_templates,
            relocs=tuple(new_relocs),
        )
        scatter_pkg = ps.build_v6_package(scatter_plan)
        with self.assertRaises(V6PackageError):
            GoldenTileEmulator(scatter_pkg, hw_config=hw)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(scatter_pkg, hw_config=hw)

        # 6G. STATE_INOUT stays strictly non-ONCHIP (`HOST_VISIBLE`-only) and 0-ULP over 4 steps!
        state_model = _build_state_inout_gemm_add_onnx(32, 256, seed=901)
        st_off = packer.compile_onnx_to_package(
            state_model, hw_config=hw, state_inout="state_in=state_out", onchip_io_staging="off",
        )
        st_on = packer.compile_onnx_to_package(
            state_model, hw_config=hw, state_inout="state_in=state_out", onchip_io_staging="auto",
        )
        emu_st_off = GoldenTileEmulator(st_off.pkg_bytes, hw_config=hw)
        emu_st_on = GoldenTileEmulator(st_on.pkg_bytes, hw_config=hw)
        rt_st_off = mpr.MockPlanRuntime(st_off.pkg_bytes, hw_config=hw)
        rt_st_on = mpr.MockPlanRuntime(st_on.pkg_bytes, hw_config=hw)

        # Confirm STATE_INOUT tensors remain strictly RAW on slot 0 / slot 5 (never ONCHIP).
        self.assertTrue(emu_st_on.has_state_inout)
        st_in_t = st_on.parsed_package.tensors[int(emu_st_on.state_in_tensor_index)]
        st_out_t = st_on.parsed_package.tensors[int(emu_st_on.state_out_tensor_index)]
        self.assertEqual(int(st_in_t.layout_kind), int(ps.LayoutKind.RAW))
        self.assertEqual(int(st_out_t.layout_kind), int(ps.LayoutKind.RAW))
        self.assertEqual(int(st_in_t.spans[0].buffer_slot), 0)
        self.assertEqual(int(st_out_t.spans[0].buffer_slot), 5)
        self.assertTrue(any(int(b.direction) == int(IO_DIR_STATE_INOUT) for b in emu_st_on.io_bindings))

        # 4-step ping-pong stateful run: 0-ULP across off vs auto AND emulator vs mockplan.
        rng = np.random.default_rng(9901)
        s_off = np.zeros((32, 256), dtype=np.int8)
        s_on = s_off.copy()
        s_mpr_off = s_off.copy()
        s_mpr_on = s_off.copy()
        for step_k in range(4):
            x_k = rng.integers(-32, 33, size=(32, 256), dtype=np.int8)
            o_off = emu_st_off.run_multi({"X": x_k, "state_in": s_off})
            o_on = emu_st_on.run_multi({"X": x_k, "state_in": s_on})
            m_off = rt_st_off.run({"X": x_k, "state_in": s_mpr_off})
            m_on = rt_st_on.run({"X": x_k, "state_in": s_mpr_on})
            _assert_multi_outputs_0ulp(self, o_off, o_on, label=f"state emu step {step_k}")
            _assert_multi_outputs_0ulp(self, o_off, m_off.output_by_name, label=f"state mpr off step {step_k}")
            _assert_multi_outputs_0ulp(self, o_off, m_on.output_by_name, label=f"state mpr on step {step_k}")
            s_off = o_off["state_out"].reshape(32, 256).copy()
            s_on = o_on["state_out"].reshape(32, 256).copy()
            s_mpr_off = m_off.output_by_name["state_out"].reshape(32, 256).copy()
            s_mpr_on = m_on.output_by_name["state_out"].reshape(32, 256).copy()

        # Tampering STATE_INOUT tensor to ONCHIP must be rejected by BOTH engines.
        bad_st_tensors = list(st_on.parsed_package.plan.tensors)
        bad_st_tensors[int(emu_st_on.state_in_tensor_index)] = replace(
            bad_st_tensors[int(emu_st_on.state_in_tensor_index)],
            layout_kind=int(ps.LayoutKind.ONCHIP),
        )
        bad_st_pkg = ps.build_v6_package(replace(st_on.parsed_package.plan, tensors=tuple(bad_st_tensors)))
        with self.assertRaises(ValueError):
            GoldenTileEmulator(bad_st_pkg, hw_config=hw)
        with self.assertRaises(ps.PlanValidationError):
            mpr.MockPlanRuntime(bad_st_pkg, hw_config=hw)

    # 7. Abort / Error / Timeout / Soft-Reset Recovery Matrix (BOTH engines) -----------------------

    def test_07_abort_error_timeout_soft_reset_recovery_both_engines(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_copy_in_out_reuse_onnx(32, 256, seed=707)
        staged = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")

        x_a, x_b = _make_sample_inputs(32, 256, seed=7707)
        emu = GoldenTileEmulator(staged.pkg_bytes, hw_config=hw)
        rt = mpr.MockPlanRuntime(staged.pkg_bytes, hw_config=hw)

        ref_a = emu.run_multi({"X": x_a})
        ref_b = emu.run_multi({"X": x_b})
        self.assertTrue(np.any(emu.last_onchip_arena))
        r_ref_a = rt.run({"X": x_a})
        r_ref_b = rt.run({"X": x_b})
        _assert_multi_outputs_0ulp(self, ref_a, r_ref_a.output_by_name, label="recovery ref A")
        _assert_multi_outputs_0ulp(self, ref_b, r_ref_b.output_by_name, label="recovery ref B")

        fault_cases = (
            ("abort", int(pg.LITENPU_ERR_CORE_RESET)),
            ("error", int(pg.LITENPU_ERR_HAL_DMA)),
            ("timeout", int(pg.LITENPU_ERR_HAL_TIMEOUT)),
        )
        for kind, expected_code in fault_cases:
            with self.subTest(fault_kind=kind):
                # Inject fault at layer/step 1 (AFTER step 0 COPY_IN has written x_a into ONCHIP!).
                emu.inject_fault(kind, at_layer=1)
                with self.assertRaises(V6PackageError) as cm_e:
                    emu.run_multi({"X": x_a})
                self.assertEqual(cm_e.exception.code, expected_code)
                self.assertTrue(emu.aborted)
                self.assertEqual(emu.last_error_code, expected_code)
                # Zero residual ONCHIP data immediately after fault!
                self.assertFalse(any(emu.last_onchip_arena))

                # Explicit reset clears fault state cleanly; next run with x_b is 0-ULP!
                emu.reset()
                self.assertFalse(emu.aborted)
                self.assertEqual(emu.last_error_code, int(pg.LITENPU_OK))
                self.assertEqual(emu.last_copy2d_count, 0)
                self.assertEqual(len(emu.last_onchip_arena), 0)
                got_b_emu = emu.run_multi({"X": x_b})
                _assert_multi_outputs_0ulp(self, ref_b, got_b_emu, label=f"emu post-reset ({kind})")
                self.assertEqual(emu.last_copy2d_count, 2)
                self.assertFalse(emu.aborted)

                # Also verify clean recovery directly on next run without explicit reset().
                emu.inject_fault(kind, at_layer=2)
                with self.assertRaises(V6PackageError):
                    emu.run_multi({"X": x_b})
                self.assertFalse(any(emu.last_onchip_arena))
                got_a_emu = emu.run_multi({"X": x_a})
                _assert_multi_outputs_0ulp(self, ref_a, got_a_emu, label=f"emu auto-recover ({kind})")

                # Synchronized MockPlanRuntime fault injection + soft_reset recovery!
                prev_resets = rt.reset_count
                rt.inject_fault(kind, at_step=1)
                with self.assertRaises(mpr.MockPlanExecutionFault) as cm_m:
                    rt.run({"X": x_a})
                self.assertEqual(cm_m.exception.fault_kind, kind)
                self.assertEqual(cm_m.exception.code, expected_code)
                # Zero deadlock, zero leaked slots, zero stale commands, zero residual ONCHIP!
                self.assertFalse(rt.in_flight)
                self.assertEqual(rt.active_slots, ())
                self.assertEqual(rt.pending_commands, ())
                self.assertFalse(any(rt.last_onchip_buffer))
                self.assertTrue(rt.aborted)
                self.assertEqual(rt.last_error_code, expected_code)

                rt.soft_reset()
                self.assertEqual(rt.reset_count, prev_resets + 1)
                self.assertFalse(rt.in_flight)
                self.assertEqual(rt.active_slots, ())
                self.assertEqual(rt.pending_commands, ())
                self.assertEqual(rt.last_onchip_buffer, b"")
                self.assertFalse(rt.aborted)
                self.assertEqual(rt.last_error_code, int(ps.LP_ERR_OK))

                r_b_post = rt.run({"X": x_b}, bo_bases=_nonzero_bo_bases(staged.parsed_package))
                _assert_multi_outputs_0ulp(self, ref_b, r_b_post.output_by_name, label=f"mpr post-reset ({kind})")
                self.assertEqual(r_b_post.metadata["copy2d_descriptors_executed"], 2)
                self.assertFalse(rt.in_flight)
                self.assertEqual(rt.active_slots, ())
                self.assertEqual(rt.pending_commands, ())
                self.assertTrue(any(rt.last_onchip_buffer))

                # Verify direct next-run recovery without explicit soft_reset() too.
                rt.inject_fault(kind, at_step=2)
                with self.assertRaises(mpr.MockPlanExecutionFault):
                    rt.run({"X": x_b})
                self.assertFalse(rt.in_flight)
                self.assertEqual(rt.active_slots, ())
                self.assertEqual(rt.pending_commands, ())
                self.assertFalse(any(rt.last_onchip_buffer))
                r_a_post = rt.run({"X": x_a})
                _assert_multi_outputs_0ulp(self, ref_a, r_a_post.output_by_name, label=f"mpr auto-recover ({kind})")


if __name__ == "__main__":
    unittest.main()
