#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1 WP L2.2a unit tests: v6 layout normalization & standalone pure-HW COPY_2D step lowering.

Covers ADR-0026 / Plan §3.7.2 L2.2a:
  * Positive:
      - M=32 pure-HW GEMM graph input staged via 1 standalone OpType.SLICE (and OpType.CONCAT)
        COPY_2D step (DDR slot 0 -> ONCHIP slot 4), verifying exact 1:1 lp_step_t <-> lp_op_record_t,
        consumer input rewritten to slot 4 / ONCHIP shadow, external V6IoRecord untouched on slot 0
        row-major, required_features includes POINTWISE, and default legacy callers unchanged.
      - 1-to-N fan-out (gate_proj + up_proj) sharing 1 staged M=32 ONCHIP input root via 1 single
        COPY_2D step with parallel access-derived waits.
      - COPY_OUT staging (ONCHIP slot 4 -> DDR slot 5) for internally reused graph output +
        consumer/producer rewrite to slot 4 shadow.
      - Mixed slot 4 ONCHIP + optional slot 6 DDR arena sibling (including RW-3.1 internal
        tile-blocked flags preserved without LayoutKind.TILED_BLOCKED=2), capacity overflow
        deterministic DDR fallback, and allow_slot6_ddr_sibling=False fallback.
      - M=1 defaults to DDR (0 staging steps emitted per TensorDMA rd_target_match cost model)
        plus explicit opt-in verification.
      - compiler.passes.layout_normalize prepare/validate helpers.
  * Negative:
      - Rejects K/TK scatter COPY_2D (>1 descriptors, non-contiguous, strided, oversized rows).
      - Rejects external graph-IO ONCHIP / tile-blocked views and LayoutKind.TILED_BLOCKED (2).
      - STATE_INOUT never staged to ONCHIP (and forced staging rejected).
      - CPU-fallback / hybrid consumer graphs never staged to ONCHIP (and forced staging rejected).
      - Rejects OP_SET_BASE, host copy/pointer, missing POINTWISE, ONCHIP budget overflow, and
        conflicting activation_placement + placement_policy arguments.
"""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_RAW,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    ActType,
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    quantize_multiplier,
)
from litenpu.compiler import operators
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler.layout_normalize import (
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_ARENA_DDR,
    BUFFER_SLOT_COUNT,
    BUFFER_SLOT_EPILOGUE,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    BUFFER_SLOT_PARAMS,
    BUFFER_SLOT_WEIGHTS,
    LayoutNormalizeError,
    layout_normalize_full,
)
from litenpu.compiler.lowering import lower_graph_ir
from litenpu.compiler.lowering_context import LoweringContext, make_lowering_ir
from litenpu.compiler.passes import (
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    layout_normalize as pass_layout_normalize,
    plan_activation_placement,
)
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementError,
    PlacementTier,
    StagingDirection,
    StagingStepOpChoice,
)


def _hw_xcku5p_128k(
    *,
    features: HWFeature = HWFeature.FULL,
    onchip_bytes: int = 128 * 1024,
    tile_m: int = 32,
    tile_n: int = 32,
    tile_k: int = 32,
    dma_bus_width: int = 256,
) -> HardwareConfig:
    return HardwareConfig(
        features=features,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        simd_k=16,
        lanes_n=8,
        dma_bus_width=dma_bus_width,
        onchip_arena_bytes=onchip_bytes,
    )


def _tensor(
    name: str,
    m_rows: int,
    cols: int,
    *,
    dtype: DType = DType.INT8,
    scale: float = 0.05,
    zp: int = 0,
) -> TensorIR:
    return TensorIR(
        name=name,
        shape_nhwc=(int(m_rows), 1, int(cols)),
        dtype=dtype,
        scale=np.asarray([scale], dtype=np.float32),
        zero_point=int(zp),
        logical_shape=(int(m_rows), int(cols)),
    )


def _gemm_layer(
    name: str,
    inp: str,
    out: str,
    m_rows: int,
    k_cols: int,
    n_cols: int,
    *,
    in_scale: float = 0.05,
    out_scale: float = 0.05,
    in_zp: int = 0,
    out_zp: int = 0,
    seed: int = 7,
) -> LayerIR:
    rng = np.random.default_rng(seed)
    w_i8 = rng.integers(-64, 65, size=(int(n_cols), int(k_cols)), dtype=np.int8)
    w_scales = np.full((int(n_cols),), 0.02, dtype=np.float32)
    eff_scale = (float(in_scale) * 0.02) / float(out_scale)
    mult_s, rshift_s = quantize_multiplier(eff_scale)
    mult = np.full((int(n_cols),), mult_s, dtype=np.int32)
    rshift = np.full((int(n_cols),), rshift_s, dtype=np.uint8)
    eff_bias = np.zeros((int(n_cols),), dtype=np.int32)
    return LayerIR(
        name=name,
        op_type=OpType.GEMM,
        inputs=[inp],
        output=out,
        in_dtype=DType.INT8,
        w_dtype=DType.INT8,
        out_dtype=DType.INT8,
        act_type=ActType.NONE,
        in_h=int(m_rows),
        in_w=1,
        in_c=int(k_cols),
        out_h=int(m_rows),
        out_w=1,
        out_c=int(n_cols),
        in_zp=int(in_zp),
        out_zp=int(out_zp),
        clamp_min=-128,
        clamp_max=127,
        weights_nhwc_i8=w_i8,
        effective_bias_i32=eff_bias,
        mult_i32=mult,
        rshift_u8=rshift,
        in1_scale=float(in_scale),
        out_scale=float(out_scale),
        w_scales_ng=w_scales,
        w_zp_s8=np.zeros((int(n_cols),), dtype=np.int8),
    )


def _make_graph(
    name: str,
    tensors: dict[str, TensorIR],
    layers: list[LayerIR],
    input_names: list[str],
    output_names: list[str],
) -> GraphIR:
    t_in0 = tensors[input_names[0]]
    t_out0 = tensors[output_names[0]]
    return GraphIR(
        name=name,
        tensors=tensors,
        layers=layers,
        input_name=input_names[0],
        output_name=output_names[0],
        input_nchw_shape=(t_in0.shape_nhwc[0], t_in0.shape_nhwc[2]),
        output_onnx_shape=(t_out0.shape_nhwc[0], t_out0.shape_nhwc[2]),
        input_scale=float(np.asarray(t_in0.scale).reshape(-1)[0]),
        input_zp=int(t_in0.zero_point),
        output_scale=float(np.asarray(t_out0.scale).reshape(-1)[0]),
        output_zp=int(t_out0.zero_point),
        input_dtype=t_in0.dtype,
        output_dtype=t_out0.dtype,
        input_is_float=False,
        output_is_float=False,
        input_names=list(input_names),
        output_names=list(output_names),
        input_onnx_shapes=[(tensors[n].shape_nhwc[0], tensors[n].shape_nhwc[2]) for n in input_names],
        output_onnx_shapes=[(tensors[n].shape_nhwc[0], tensors[n].shape_nhwc[2]) for n in output_names],
        input_is_floats=[False for _ in input_names],
        output_is_floats=[False for _ in output_names],
        onnx_input_names=list(input_names),
        onnx_output_names=list(output_names),
    )


def _assert_v6_payload_and_validator_invariants(testcase: unittest.TestCase, plan) -> None:
    """Assert strict v6 LCP2 / 1:1 step<->OpRecord / hardening / single-space invariants."""
    ch = pp.unpack_constants_header(plan.constants)
    testcase.assertEqual(int(ch.magic), int(pp.CONSTANTS_MAGIC))
    testcase.assertEqual(int(ch.version), int(pp.CONSTANTS_VERSION))
    testcase.assertEqual(int(ch.total_size), len(plan.constants))
    testcase.assertEqual(len(plan.constants) % 64, 0)

    # Strict 1:1 lp_step_t <-> lp_op_record_t (litenpu_plan_validator_payload.c).
    testcase.assertEqual(int(ch.record_count), len(plan.steps))
    testcase.assertEqual(int(ch.op_records_size), len(plan.steps) * pp.OP_RECORD_BYTES)
    unpacked_ops = pp.unpack_op_records(
        plan.constants[ch.op_records_offset : ch.op_records_offset + ch.op_records_size],
        count=len(plan.steps),
    )
    testcase.assertEqual(len(unpacked_ops), len(plan.steps))

    for idx, (step, rec) in enumerate(zip(plan.steps, unpacked_ops)):
        testcase.assertEqual(rec, step.op_record)
        testcase.assertEqual(int(step.layer_index), idx)
        testcase.assertEqual(int(rec.magic), int(pp.OP_RECORD_MAGIC))
        testcase.assertEqual(int(rec.version), int(pp.OP_RECORD_VERSION))
        testcase.assertEqual(int(rec.reserved_u16), 0)
        testcase.assertEqual(int(rec.reserved_slot), 0)
        testcase.assertEqual(int(rec.out_dtype) & 0x1800, 0)
        testcase.assertLessEqual((int(rec.out_dtype) >> 8) & 0x07, 4)
        testcase.assertLess(int(rec.input_slot), len(plan.buffers))
        testcase.assertLess(int(rec.output_slot), len(plan.buffers))
        testcase.assertLess(int(rec.weight_slot), len(plan.buffers))
        testcase.assertLess(int(rec.epilogue_slot), len(plan.buffers))
        testcase.assertLessEqual(int(rec.in_arena_off), int(plan.buffers[int(rec.input_slot)].size))
        testcase.assertLessEqual(int(rec.out_arena_off), int(plan.buffers[int(rec.output_slot)].size))
        testcase.assertLessEqual(int(rec.weight_pkg_off), int(plan.buffers[int(rec.weight_slot)].size))
        testcase.assertLessEqual(int(rec.epilogue_pkg_off), int(plan.buffers[int(rec.epilogue_slot)].size))

        if int(step.payload_kind) == int(ps.PayloadKind.NONE):
            expected_off = int(ch.op_records_offset) + idx * pp.OP_RECORD_BYTES
            testcase.assertEqual(int(step.payload_offset), expected_off)
            testcase.assertEqual(int(step.payload_size), pp.OP_RECORD_BYTES)
        elif int(step.payload_kind) == int(ps.PayloadKind.GEMM):
            cp = ps.ComputePayload.unpack(
                plan.constants[step.payload_offset : step.payload_offset + int(ps.LP_COMPUTE_PAYLOAD_BYTES)]
            )
            testcase.assertEqual(int(cp.input_tensor), int(step.input_tensor_indices[0]))
            testcase.assertEqual(int(cp.output_tensor), int(step.output_tensor_index))
            gp = pp.unpack_gemm_params(
                plan.constants[cp.params_offset : cp.params_offset + cp.params_size]
            )
            testcase.assertGreater(int(gp.in_scale_ref), 0)
            testcase.assertGreater(int(gp.out_scale_ref), 0)
            testcase.assertLess(int(gp.in_scale_ref), len(plan.constants))
            testcase.assertLess(int(gp.out_scale_ref), len(plan.constants))

        for acc in step.accesses:
            testcase.assertLess(int(acc.buffer_slot), len(plan.buffers))
            testcase.assertLessEqual(
                int(acc.byte_offset) + int(acc.byte_len),
                int(plan.buffers[int(acc.buffer_slot)].size),
            )

    # V6IoRecord bounds against total_arena_bytes.
    unpacked_ios = pp.unpack_v6_io_records(
        plan.constants[ch.io_records_offset : ch.io_records_offset + ch.io_records_size],
        count=len(plan.io_records),
    )
    testcase.assertEqual(unpacked_ios, plan.io_records)
    for io_rec in plan.io_records:
        testcase.assertLessEqual(
            int(io_rec.arena_offset) + int(io_rec.byte_size),
            int(plan.arena_bytes),
        )

    # Never emit LayoutKind.TILED_BLOCKED (2), and enforce single-space-per-slot.
    slot_kinds: dict[int, set[int]] = {}
    for t_idx, tensor in enumerate(plan.tensors):
        testcase.assertNotEqual(int(tensor.layout_kind), int(ps.LayoutKind.TILED_BLOCKED))
        testcase.assertIn(
            int(tensor.layout_kind),
            (int(ps.LayoutKind.RAW), int(ps.LayoutKind.PADDED_ROW), int(ps.LayoutKind.ONCHIP)),
        )
        for sp in tensor.spans:
            slot = int(sp.buffer_slot)
            testcase.assertLess(slot, len(plan.buffers))
            testcase.assertLessEqual(int(sp.byte_offset) + int(sp.byte_len), int(plan.buffers[slot].size))
            slot_kinds.setdefault(slot, set()).add(
                int(ps.LayoutKind.ONCHIP)
                if int(tensor.layout_kind) == int(ps.LayoutKind.ONCHIP)
                else int(ps.LayoutKind.RAW)
            )
    for slot, kinds in slot_kinds.items():
        if int(ps.LayoutKind.ONCHIP) in kinds:
            testcase.assertEqual(slot, BUFFER_SLOT_ARENA)
            testcase.assertEqual(kinds, {int(ps.LayoutKind.ONCHIP)})
    # External graph IO tensors always stay slot 0 / slot 5 RAW.
    for in_idx in plan.input_tensor_indices:
        t = plan.tensors[in_idx]
        testcase.assertEqual(int(t.spans[0].buffer_slot), BUFFER_SLOT_INPUT)
        testcase.assertEqual(int(t.layout_kind), int(ps.LayoutKind.RAW))
    for out_idx in plan.output_tensor_indices:
        t = plan.tensors[out_idx]
        testcase.assertEqual(int(t.spans[0].buffer_slot), BUFFER_SLOT_OUTPUT)
        testcase.assertEqual(int(t.layout_kind), int(ps.LayoutKind.RAW))


def _derive_step_waits(plan) -> tuple[tuple[int, ...], ...]:
    draft_steps = tuple(
        ps.Step(
            kind=int(st.step_kind),
            engine_id=int(st.engine_id),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(st.payload_kind),
            source_op_index=int(st.source_op_index),
            name_ref=int(st.name_ref),
            waits_on=(),
            access=tuple(st.accesses),
            payload_offset=int(st.payload_offset),
            payload_size=int(st.payload_size),
        )
        for st in plan.steps
    )
    return ps.derive_waits_from_access(draft_steps)


class TestL22aCopy2DStepLowering(unittest.TestCase):
    # Positive Tests -------------------------------------------------------------------------------

    def test_01_m32_pure_hw_gemm_input_staged_single_slice_and_concat_copy2d_step(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
        }
        layers = [_gemm_layer("proj", "X", "Y", 32, 3584, 3584, seed=11)]
        graph = _make_graph("qwen_m32_proj", tensors, layers, ["X"], ["Y"])
        lowered = lower_graph_ir(graph, hw_config=hw)

        # Legacy default call stays 100% unchanged (0 staging steps).
        legacy_plan = layout_normalize_full(graph, lowered)
        _assert_v6_payload_and_validator_invariants(self, legacy_plan)
        self.assertEqual(len(legacy_plan.steps), 1)
        self.assertEqual(legacy_plan.staging_step_indices, ())
        self.assertEqual(legacy_plan.staging_copy_specs, ())
        self.assertIsNone(legacy_plan.activation_placement)

        # Opt-in via placement_policy (default SLICE COPY_2D).
        policy = ActivationPlacementPolicy()
        plan = layout_normalize_full(graph, lowered, placement_policy=policy)
        plan_again = layout_normalize_full(graph, lowered, placement_policy=policy)
        self.assertEqual(plan.constants, plan_again.constants)
        self.assertEqual(plan.steps, plan_again.steps)
        self.assertEqual(plan.tensors, plan_again.tensors)
        _assert_v6_payload_and_validator_invariants(self, plan)

        # Opt-in via explicit ActivationPlacementPlan produces identical constants & steps.
        explicit_placement = plan_activation_placement(
            list(lowered.effective_layers), tensors, "X", "Y", hw, policy=policy
        )
        plan_explicit = layout_normalize_full(graph, lowered, activation_placement=explicit_placement)
        self.assertEqual(plan_explicit.constants, plan.constants)
        self.assertEqual(len(plan_explicit.steps), 2)

        # Verify standalone COPY_2D step at index 0 + rewritten GEMM at index 1.
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.record_count, 2)
        self.assertEqual(plan.staging_step_indices, (0,))
        self.assertEqual(len(plan.staging_copy_in_steps), 1)
        self.assertEqual(len(plan.staging_copy_out_steps), 0)
        self.assertTrue(bool(plan.required_features & int(HWFeature.POINTWISE)))
        self.assertEqual(len(plan.buffers), BUFFER_SLOT_COUNT)
        self.assertEqual(plan.arena_ddr_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(plan.total_onchip_bytes, 112 * 1024)
        self.assertEqual(int(plan.buffers[BUFFER_SLOT_ARENA].size), 112 * 1024)

        copy_step = plan.steps[0]
        gemm_step = plan.steps[1]
        self.assertTrue(copy_step.is_staging_copy)
        self.assertTrue(copy_step.is_staging_copy_in)
        self.assertEqual(copy_step.staging_direction, "copy_in")
        self.assertEqual(copy_step.staging_root_name, "X")
        self.assertEqual(copy_step.op_type, int(OpType.SLICE))
        self.assertEqual(operators.liveness_family_for_op(OpType(copy_step.op_type).name), "DATA_MOVE")
        self.assertEqual(copy_step.step_kind, int(ps.StepKind.COMPUTE_HW))
        self.assertEqual(copy_step.engine_id, int(ps.EngineId.DMA2D))
        self.assertEqual(copy_step.payload_kind, int(ps.PayloadKind.NONE))
        self.assertEqual(copy_step.source_op_index, int(ps.SOURCE_OP_INDEX_NONE))
        self.assertEqual(copy_step.staging_copy_spec.copy_descriptors, 1)
        self.assertTrue(copy_step.staging_copy_spec.contiguous_row_major)
        self.assertFalse(copy_step.staging_copy_spec.uses_op_set_base)
        self.assertFalse(copy_step.staging_copy_spec.requires_host_copy)
        self.assertFalse(copy_step.staging_copy_spec.requires_host_pointer)
        self.assertEqual(copy_step.layer_desc.in_h, 32)
        self.assertEqual(copy_step.layer_desc.in_w, 1)
        self.assertEqual(copy_step.layer_desc.in_c, 3584)
        self.assertEqual(copy_step.layer_desc.out_h, 32)
        self.assertEqual(copy_step.layer_desc.out_w, 1)
        self.assertEqual(copy_step.layer_desc.out_c, 3584)
        self.assertEqual(copy_step.layer_desc.pads_packed, 0)
        self.assertEqual(copy_step.layer_desc.aux_u16, 0)
        self.assertEqual(copy_step.op_record.input_slot, BUFFER_SLOT_INPUT)
        self.assertEqual(copy_step.op_record.output_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(copy_step.op_record.in_arena_off, 0)
        self.assertEqual(copy_step.op_record.out_arena_off, 0)
        self.assertTrue(bool(copy_step.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))
        self.assertFalse(bool(copy_step.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))

        # Consumer GEMM reads staged ONCHIP shadow tensor (slot 4), NOT DDR slot 0.
        shadow_idx = copy_step.output_tensor_index
        shadow_tensor = plan.tensors[shadow_idx]
        self.assertEqual(int(shadow_tensor.layout_kind), int(ps.LayoutKind.ONCHIP))
        self.assertEqual(int(shadow_tensor.spans[0].buffer_slot), BUFFER_SLOT_ARENA)
        self.assertEqual(int(shadow_tensor.spans[0].byte_offset), 0)
        self.assertEqual(int(shadow_tensor.spans[0].byte_len), 112 * 1024)
        self.assertEqual(int(shadow_tensor.row_stride_bytes), 3584)

        self.assertFalse(gemm_step.is_staging_copy)
        self.assertEqual(gemm_step.input_tensor_indices, (shadow_idx,))
        self.assertEqual(gemm_step.op_record.input_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(gemm_step.op_record.in_arena_off, 0)
        self.assertEqual(gemm_step.op_record.output_slot, BUFFER_SLOT_OUTPUT)
        self.assertTrue(bool(gemm_step.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))
        self.assertFalse(bool(gemm_step.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))

        # External graph-IO V6IoRecords remain completely untouched (DDR slot 0 / slot 5 RAW).
        self.assertEqual(plan.io_records, legacy_plan.io_records)
        self.assertEqual(int(plan.io_records[0].direction), int(IO_DIR_INPUT))
        self.assertEqual(int(plan.io_records[0].layout), int(IO_LAYOUT_RAW))
        self.assertEqual(int(plan.io_records[1].direction), int(IO_DIR_OUTPUT))
        self.assertEqual(int(plan.io_records[1].layout), int(IO_LAYOUT_RAW))

        # Access-derived waits: GEMM waits strictly on COPY_IN step 0.
        waits = _derive_step_waits(plan)
        self.assertEqual(waits, ((), (0,)))

        # CONCAT choice also lowers cleanly as a standalone pure-HW COPY_2D DATA_MOVE step.
        concat_plan = layout_normalize_full(
            graph,
            lowered,
            placement_policy=ActivationPlacementPolicy(staging_copy_op=StagingStepOpChoice.CONCAT),
        )
        _assert_v6_payload_and_validator_invariants(self, concat_plan)
        self.assertEqual(len(concat_plan.steps), 2)
        self.assertEqual(concat_plan.steps[0].op_type, int(OpType.CONCAT))
        self.assertEqual(concat_plan.steps[0].engine_id, int(ps.EngineId.DMA2D))
        self.assertEqual(concat_plan.steps[0].layer_desc.reserved5, 0)
        self.assertEqual(concat_plan.steps[0].layer_desc.aux_u16, 0)
        self.assertEqual(
            operators.liveness_family_for_op(OpType(concat_plan.steps[0].op_type).name),
            "DATA_MOVE",
        )

    def test_02_fanout_1_to_n_gate_up_proj_shares_single_copy2d_step(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 3584),
            "G": _tensor("G", 32, 64),
            "U": _tensor("U", 32, 64),
        }
        layers = [
            _gemm_layer("gate_proj", "X", "G", 32, 3584, 64, seed=21),
            _gemm_layer("up_proj", "X", "U", 32, 3584, 64, seed=22),
        ]
        graph = _make_graph("qwen_ffn_fanout", tensors, layers, ["X"], ["G", "U"])
        lowered = lower_graph_ir(graph, hw_config=hw)
        plan = layout_normalize_full(graph, lowered, placement_policy=ActivationPlacementPolicy())
        _assert_v6_payload_and_validator_invariants(self, plan)

        # Strictly 1 COPY_2D step shared by both gate_proj and up_proj.
        self.assertEqual(len(plan.steps), 3)
        self.assertEqual(plan.record_count, 3)
        self.assertEqual(plan.staging_step_indices, (0,))
        self.assertEqual(len(plan.staging_copy_specs), 1)
        self.assertEqual(plan.staging_copy_specs[0].consumer_layer_names, ("gate_proj", "up_proj"))
        self.assertEqual(plan.total_onchip_bytes, 112 * 1024)

        copy_step, gate_step, up_step = plan.steps
        shadow_idx = copy_step.output_tensor_index
        self.assertEqual(gate_step.name, "gate_proj")
        self.assertEqual(up_step.name, "up_proj")
        self.assertEqual(gate_step.input_tensor_indices, (shadow_idx,))
        self.assertEqual(up_step.input_tensor_indices, (shadow_idx,))
        self.assertEqual(gate_step.op_record.input_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(up_step.op_record.input_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(gate_step.op_record.in_arena_off, copy_step.op_record.out_arena_off)
        self.assertEqual(up_step.op_record.in_arena_off, copy_step.op_record.out_arena_off)
        self.assertTrue(bool(gate_step.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))
        self.assertTrue(bool(up_step.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))

        # Both fan-out branches wait only on step 0 (no false gate_proj -> up_proj serialization).
        waits = _derive_step_waits(plan)
        self.assertEqual(waits, ((), (0,), (0,)))

    def test_03_copy_out_staging_for_internally_reused_graph_output(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 256),
            "Y": _tensor("Y", 32, 256),
            "Z": _tensor("Z", 32, 256),
        }
        layers = [
            _gemm_layer("gemm0", "X", "Y", 32, 256, 256, seed=31),
            _gemm_layer("gemm1", "Y", "Z", 32, 256, 256, seed=32),
        ]
        graph = _make_graph("copy_out_reuse", tensors, layers, ["X"], ["Y", "Z"])
        lowered = lower_graph_ir(graph, hw_config=hw)
        plan = layout_normalize_full(graph, lowered, placement_policy=ActivationPlacementPolicy())
        _assert_v6_payload_and_validator_invariants(self, plan)

        # Schedule: [COPY_IN(X), gemm0, COPY_OUT(Y), gemm1].
        self.assertEqual(len(plan.steps), 4)
        self.assertEqual(plan.record_count, 4)
        self.assertEqual(plan.staging_step_indices, (0, 2))
        self.assertEqual(len(plan.staging_copy_in_steps), 1)
        self.assertEqual(len(plan.staging_copy_out_steps), 1)

        copy_in, gemm0, copy_out, gemm1 = plan.steps
        self.assertTrue(copy_in.is_staging_copy_in)
        self.assertTrue(copy_out.is_staging_copy_out)
        self.assertEqual(copy_out.staging_root_name, "Y")
        self.assertEqual(copy_out.op_type, int(OpType.SLICE))
        self.assertEqual(copy_out.engine_id, int(ps.EngineId.DMA2D))
        self.assertEqual(copy_out.op_record.input_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(copy_out.op_record.output_slot, BUFFER_SLOT_OUTPUT)
        self.assertTrue(bool(copy_out.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))
        self.assertFalse(bool(copy_out.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))

        # gemm0 writes Y's ONCHIP shadow; both COPY_OUT and gemm1 read Y's ONCHIP shadow.
        y_shadow_idx = gemm0.output_tensor_index
        self.assertEqual(int(plan.tensors[y_shadow_idx].layout_kind), int(ps.LayoutKind.ONCHIP))
        self.assertEqual(int(plan.tensors[y_shadow_idx].spans[0].buffer_slot), BUFFER_SLOT_ARENA)
        self.assertEqual(copy_out.input_tensor_indices, (y_shadow_idx,))
        self.assertEqual(gemm1.input_tensor_indices, (y_shadow_idx,))
        self.assertTrue(bool(gemm0.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))
        self.assertTrue(bool(gemm0.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))
        self.assertTrue(bool(gemm1.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))
        self.assertFalse(bool(gemm1.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))

        # COPY_OUT writes the exact frozen external slot-5 offset of Y.
        y_ext_idx = plan.output_tensor_indices[0]
        self.assertEqual(copy_out.output_tensor_index, y_ext_idx)
        self.assertEqual(
            copy_out.op_record.out_arena_off,
            int(plan.tensors[y_ext_idx].spans[0].byte_offset),
        )
        self.assertEqual(
            copy_out.op_record.out_arena_off,
            int(plan.io_records[1].arena_offset),
        )
        # Non-overlapping ONCHIP offsets for X_shadow and Y_shadow (both live at gemm0).
        x_sh = plan.tensors[copy_in.output_tensor_index].spans[0]
        y_sh = plan.tensors[y_shadow_idx].spans[0]
        self.assertTrue(
            x_sh.byte_offset + x_sh.byte_len <= y_sh.byte_offset
            or y_sh.byte_offset + y_sh.byte_len <= x_sh.byte_offset
        )

        # Wait DAG: gemm0 waits on COPY_IN; COPY_OUT and gemm1 both wait on gemm0 (parallel).
        waits = _derive_step_waits(plan)
        self.assertEqual(waits, ((), (0,), (1,), (1,)))

    def test_04_mixed_slot4_onchip_slot6_ddr_sibling_and_capacity_overflow_fallback(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        # Case A: X (8 KiB staged ONCHIP slot 4) -> H_onchip (8 KiB ONCHIP slot 4, tile-blocked)
        #         -> H_ddr (160 KiB > 128 KiB DDR slot 6 sibling) -> Y (8 KiB DDR slot 5).
        tensors = {
            "X": _tensor("X", 32, 256),
            "H_onchip": _tensor("H_onchip", 32, 256),
            "H_ddr": _tensor("H_ddr", 32, 5120),
            "Y": _tensor("Y", 32, 256),
        }
        layers = [
            _gemm_layer("l0", "X", "H_onchip", 32, 256, 256, seed=41),
            _gemm_layer("l1", "H_onchip", "H_ddr", 32, 256, 5120, seed=42),
            _gemm_layer("l2", "H_ddr", "Y", 32, 5120, 256, seed=43),
        ]
        graph = _make_graph("mixed_slot4_slot6", tensors, layers, ["X"], ["Y"])
        lowered = lower_graph_ir(graph, hw_config=hw)
        plan = layout_normalize_full(graph, lowered, placement_policy=ActivationPlacementPolicy())
        _assert_v6_payload_and_validator_invariants(self, plan)

        self.assertEqual(len(plan.buffers), BUFFER_SLOT_COUNT + 1)
        self.assertEqual(plan.arena_ddr_slot, BUFFER_SLOT_ARENA_DDR)
        self.assertEqual(plan.buffer_roles[-1], "arena_ddr")
        self.assertEqual(len(plan.steps), 4)  # COPY_IN(X), l0, l1, l2
        self.assertEqual(plan.staging_step_indices, (0,))

        _, l0, l1, l2 = plan.steps
        # H_onchip lives in ONCHIP slot 4 and preserves RW-3.1 TILE_BLOCKED layer flags
        # without ever emitting LayoutKind.TILED_BLOCKED (2).
        h_oc_idx, h_oc_t = plan.tensor_by_name("H_onchip")
        self.assertEqual(int(h_oc_t.spans[0].buffer_slot), BUFFER_SLOT_ARENA)
        self.assertEqual(int(h_oc_t.layout_kind), int(ps.LayoutKind.ONCHIP))
        self.assertTrue(bool(l0.op_record.layer_flags & int(LayerFlags.TILE_BLOCKED_OUT)))
        self.assertTrue(bool(l1.op_record.layer_flags & int(LayerFlags.TILE_BLOCKED_IN)))
        self.assertEqual(l0.output_tensor_index, h_oc_idx)
        self.assertEqual(l0.op_record.output_slot, BUFFER_SLOT_ARENA)
        self.assertTrue(bool(l0.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))

        # H_ddr exceeds 128 KiB ONCHIP -> placed in DDR slot 6 sibling with RAW layout.
        h_ddr_idx, h_ddr_t = plan.tensor_by_name("H_ddr")
        self.assertEqual(int(h_ddr_t.spans[0].buffer_slot), BUFFER_SLOT_ARENA_DDR)
        self.assertEqual(int(h_ddr_t.layout_kind), int(ps.LayoutKind.RAW))
        self.assertEqual(l1.output_tensor_index, h_ddr_idx)
        self.assertEqual(l1.op_record.output_slot, BUFFER_SLOT_ARENA_DDR)
        self.assertFalse(bool(l1.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))
        self.assertEqual(l2.input_tensor_indices, (h_ddr_idx,))
        self.assertEqual(l2.op_record.input_slot, BUFFER_SLOT_ARENA_DDR)
        self.assertFalse(bool(l2.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))

        # Case B: Disabling slot 6 forces deterministic fallback to homogeneous 6-slot all-DDR.
        no_slot6_plan = layout_normalize_full(
            graph,
            lowered,
            placement_policy=ActivationPlacementPolicy(allow_slot6_ddr_sibling=False),
        )
        _assert_v6_payload_and_validator_invariants(self, no_slot6_plan)
        self.assertEqual(len(no_slot6_plan.buffers), BUFFER_SLOT_COUNT)
        self.assertEqual(no_slot6_plan.arena_ddr_slot, BUFFER_SLOT_ARENA)
        self.assertEqual(no_slot6_plan.total_onchip_bytes, 0)
        self.assertEqual(no_slot6_plan.staging_step_indices, ())
        self.assertEqual(len(no_slot6_plan.steps), 3)
        for st in no_slot6_plan.steps:
            self.assertFalse(bool(st.op_record.out_dtype & int(LAYER_SPACE_IN_ONCHIP)))
            self.assertFalse(bool(st.op_record.out_dtype & int(LAYER_SPACE_OUT_ONCHIP)))

        # Case C: Capacity overflow (144 KiB input > 128 KiB budget) -> deterministic DDR fallback.
        tensors_over = {
            "X": _tensor("X", 32, 4608),
            "Y": _tensor("Y", 32, 3584),
        }
        graph_over = _make_graph(
            "overflow_m32",
            tensors_over,
            [_gemm_layer("proj", "X", "Y", 32, 4608, 3584, seed=44)],
            ["X"],
            ["Y"],
        )
        lowered_over = lower_graph_ir(graph_over, hw_config=hw)
        plan_over = layout_normalize_full(
            graph_over, lowered_over, placement_policy=ActivationPlacementPolicy()
        )
        _assert_v6_payload_and_validator_invariants(self, plan_over)
        self.assertEqual(plan_over.staging_step_indices, ())
        self.assertEqual(len(plan_over.steps), 1)
        self.assertEqual(plan_over.total_onchip_bytes, 0)
        self.assertEqual(plan_over.steps[0].op_record.input_slot, BUFFER_SLOT_INPUT)

    def test_05_m1_defaults_to_ddr_zero_staging_steps_and_explicit_opt_in(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 1, 3584),
            "Y": _tensor("Y", 1, 3584),
        }
        graph = _make_graph(
            "qwen_m1_decode",
            tensors,
            [_gemm_layer("proj", "X", "Y", 1, 3584, 3584, seed=51)],
            ["X"],
            ["Y"],
        )
        lowered = lower_graph_ir(graph, hw_config=hw)

        # Default policy: M==1 gated OFF by TensorDMA rd_target_match cost model.
        plan_m1 = layout_normalize_full(graph, lowered, placement_policy=ActivationPlacementPolicy())
        _assert_v6_payload_and_validator_invariants(self, plan_m1)
        self.assertEqual(plan_m1.staging_step_indices, ())
        self.assertEqual(len(plan_m1.steps), 1)
        self.assertEqual(plan_m1.total_onchip_bytes, 0)
        self.assertEqual(plan_m1.steps[0].op_record.input_slot, BUFFER_SLOT_INPUT)
        self.assertTrue(plan_m1.activation_placement.rd_switch_costs["X"].m1_gated)
        self.assertEqual(
            plan_m1.activation_placement.rd_switch_costs["X"].reason,
            "gated_m1_rd_target_match",
        )

        # Explicit M==1 opt-in emits 1 standalone COPY_2D step cleanly.
        plan_m1_opt = layout_normalize_full(
            graph,
            lowered,
            placement_policy=ActivationPlacementPolicy(allow_m1_io_staging=True),
        )
        _assert_v6_payload_and_validator_invariants(self, plan_m1_opt)
        self.assertEqual(plan_m1_opt.staging_step_indices, (0,))
        self.assertEqual(len(plan_m1_opt.steps), 2)
        self.assertEqual(plan_m1_opt.steps[0].layer_desc.in_h, 1)
        self.assertEqual(plan_m1_opt.steps[0].layer_desc.in_c, 3584)
        self.assertEqual(plan_m1_opt.steps[1].op_record.input_slot, BUFFER_SLOT_ARENA)

    def test_06_passes_layout_normalize_prepare_and_validate_helpers(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
        }
        layers = [_gemm_layer("proj", "X", "Y", 32, 3584, 3584, seed=61)]
        ctx = LoweringContext.create(hw)
        ir = make_lowering_ir(
            graph_name="pass_prep_m32",
            layers=layers,
            tensors=tensors,
            input_names=("X",),
            output_names=("Y",),
        )
        ir_out, diag = pass_layout_normalize.apply(ir, ctx)
        self.assertIs(ir_out, ir)
        self.assertEqual(diag.pass_name, "layout_normalize")

        placement = pass_layout_normalize.prepare_activation_placement(ir, ctx)
        self.assertIsInstance(placement, ActivationPlacementPlan)
        self.assertEqual(len(placement.staging_copies), 1)
        notes = pass_layout_normalize.validate_activation_placement_for_ir(ir, ctx, placement)
        self.assertIn("placement_staging_copies=1", notes)
        self.assertIn(f"placement_onchip_bytes={112 * 1024}", notes)

        # Exceeding smaller hardware ONCHIP budget fails validation deterministically.
        small_ctx = LoweringContext.create(_hw_xcku5p_128k(onchip_bytes=64 * 1024))
        with self.assertRaises(ActivationPlacementError) as cm:
            pass_layout_normalize.validate_activation_placement_for_ir(ir, small_ctx, placement)
        self.assertEqual(cm.exception.code, "ONCHIP_CAPACITY_EXCEEDED")

    # Negative Tests -------------------------------------------------------------------------------

    def test_07_negative_rejects_ktk_scatter_copy2d_and_oversized_rows(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
        }
        layers = [_gemm_layer("proj", "X", "Y", 32, 3584, 3584, seed=71)]
        graph = _make_graph("scatter_neg", tensors, layers, ["X"], ["Y"])
        lowered = lower_graph_ir(graph, hw_config=hw)
        base_placement = plan_activation_placement(
            list(lowered.effective_layers), tensors, "X", "Y", hw
        )

        # Case 1: K/TK = 112 scattered COPY_2D descriptors -> rejected.
        bad_scatter = replace(base_placement)
        object.__setattr__(bad_scatter.staging_copies[0], "copy_descriptors", 3584 // 32)
        with self.assertRaises(LayoutNormalizeError) as cm1:
            layout_normalize_full(graph, lowered, activation_placement=bad_scatter)
        self.assertEqual(cm1.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        # Case 2: non-contiguous COPY_2D -> rejected.
        bad_noncontig = plan_activation_placement(
            list(lowered.effective_layers), tensors, "X", "Y", hw
        )
        object.__setattr__(bad_noncontig.staging_copies[0], "contiguous_row_major", False)
        with self.assertRaises(LayoutNormalizeError) as cm2:
            layout_normalize_full(graph, lowered, activation_placement=bad_noncontig)
        self.assertEqual(cm2.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        # Case 3: strided src_row_stride_bytes != row_bytes -> rejected.
        bad_strided = plan_activation_placement(
            list(lowered.effective_layers), tensors, "X", "Y", hw
        )
        object.__setattr__(bad_strided.staging_copies[0], "src_row_stride_bytes", 3648)
        with self.assertRaises(LayoutNormalizeError) as cm3:
            layout_normalize_full(graph, lowered, activation_placement=bad_strided)
        self.assertEqual(cm3.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        # Case 4: num_rows > 32768 (would split into >1 COPY_2D descriptor) -> rejected.
        hw_2m = _hw_xcku5p_128k(onchip_bytes=2 * 1024 * 1024)
        tensors_rows = {
            "X": _tensor("X", 32769, 32),
            "Y": _tensor("Y", 32769, 64),
        }
        layers_rows = [_gemm_layer("proj_rows", "X", "Y", 32769, 32, 64, seed=72)]
        graph_rows = _make_graph("scatter_rows_neg", tensors_rows, layers_rows, ["X"], ["Y"])
        lowered_rows = lower_graph_ir(graph_rows, hw_config=hw_2m)
        bad_rows = plan_activation_placement(
            list(lowered_rows.effective_layers), tensors_rows, "X", "Y", hw_2m
        )
        with self.assertRaises(LayoutNormalizeError) as cm4:
            layout_normalize_full(graph_rows, lowered_rows, activation_placement=bad_rows)
        self.assertEqual(cm4.exception.code, "SCATTER_COPY2D_FORBIDDEN")

    def test_08_negative_rejects_external_graph_io_onchip_tile_blocked_and_layout_kind_2(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 256),
            "Y": _tensor("Y", 32, 256),
        }
        layers = [_gemm_layer("proj", "X", "Y", 32, 256, 256, seed=81)]
        graph = _make_graph("ext_io_neg", tensors, layers, ["X"], ["Y"])
        lowered = lower_graph_ir(graph, hw_config=hw)

        # Case 1: External graph input marked TILE_BLOCKED_IN in lowered desc -> rejected.
        tb_in_desc = replace(
            lowered.layer_descs[0],
            flags=int(lowered.layer_descs[0].flags) | int(LayerFlags.TILE_BLOCKED_IN),
        )
        lowered_tb_in = replace(lowered, layer_descs=[tb_in_desc])
        with self.assertRaises(LayoutNormalizeError) as cm1:
            layout_normalize_full(graph, lowered_tb_in, placement_policy=ActivationPlacementPolicy())
        self.assertEqual(cm1.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        # Case 2: External graph output marked TILE_BLOCKED_OUT in lowered desc -> rejected.
        tb_out_desc = replace(
            lowered.layer_descs[0],
            flags=int(lowered.layer_descs[0].flags) | int(LayerFlags.TILE_BLOCKED_OUT),
        )
        lowered_tb_out = replace(lowered, layer_descs=[tb_out_desc])
        with self.assertRaises(LayoutNormalizeError) as cm2:
            layout_normalize_full(graph, lowered_tb_out, placement_policy=ActivationPlacementPolicy())
        self.assertEqual(cm2.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        # Case 3: External graph input tampered to ONCHIP tier in placement -> rejected.
        bad_oc = plan_activation_placement(list(lowered.effective_layers), tensors, "X", "Y", hw)
        object.__setattr__(bad_oc.roots["X"], "placement_tier", PlacementTier.ONCHIP_SCRATCHPAD)
        object.__setattr__(bad_oc.roots["X"], "buffer_slot", BUFFER_SLOT_ARENA)
        object.__setattr__(bad_oc.roots["X"], "space_id", int(AddrSpaceID.ONCHIP))
        object.__setattr__(bad_oc.roots["X"], "layout_kind", int(ps.LayoutKind.ONCHIP))
        with self.assertRaises(LayoutNormalizeError) as cm3:
            layout_normalize_full(graph, lowered, activation_placement=bad_oc)
        self.assertEqual(cm3.exception.code, "EXTERNAL_IO_ONCHIP_FORBIDDEN")

        # Case 4: Tampered LayoutKind.TILED_BLOCKED (2) in placement -> rejected.
        bad_lk2 = plan_activation_placement(list(lowered.effective_layers), tensors, "X", "Y", hw)
        object.__setattr__(bad_lk2.roots["X"], "layout_kind", int(ps.LayoutKind.TILED_BLOCKED))
        with self.assertRaises(LayoutNormalizeError) as cm4:
            layout_normalize_full(graph, lowered, activation_placement=bad_lk2)
        self.assertEqual(cm4.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

    def test_09_negative_state_inout_never_staged_and_forced_staging_rejected(self) -> None:
        hw = _hw_xcku5p_128k()
        # Case A: Pure STATE_INOUT graph -> never staged to ONCHIP.
        tensors_s = {
            "S_in": _tensor("S_in", 32, 256),
            "S_out": _tensor("S_out", 32, 256),
        }
        layers_s = [_gemm_layer("state_step", "S_in", "S_out", 32, 256, 256, seed=91)]
        graph_s = _make_graph("state_only", tensors_s, layers_s, ["S_in"], ["S_out"])
        lowered_s = lower_graph_ir(graph_s, hw_config=hw)

        plan_s = layout_normalize_full(
            graph_s,
            lowered_s,
            state_inout="S_in=S_out",
            placement_policy=ActivationPlacementPolicy(),
        )
        _assert_v6_payload_and_validator_invariants(self, plan_s)
        self.assertEqual(plan_s.staging_step_indices, ())
        self.assertEqual(len(plan_s.steps), 1)
        self.assertEqual(plan_s.total_onchip_bytes, 0)
        self.assertEqual(len(plan_s.io_records), 1)
        self.assertEqual(int(plan_s.io_records[0].direction), int(IO_DIR_STATE_INOUT))

        # Forced staging of S_in via an activation_placement unaware of state_inout -> rejected.
        naive_placement = plan_activation_placement(
            list(lowered_s.effective_layers), tensors_s, "S_in", "S_out", hw
        )
        self.assertEqual(len(naive_placement.staging_copies), 1)
        with self.assertRaises(LayoutNormalizeError) as cm:
            layout_normalize_full(
                graph_s,
                lowered_s,
                state_inout="S_in=S_out",
                activation_placement=naive_placement,
            )
        self.assertEqual(cm.exception.code, "STATE_INOUT_ONCHIP_FORBIDDEN")

        # Case B: Mixed STATE_INOUT + regular M=32 input X -> S_in/S_out untouched, X staged.
        tensors_mix = {
            "S_in": _tensor("S_in", 32, 256),
            "X": _tensor("X", 32, 256),
            "S_out": _tensor("S_out", 32, 256),
            "Y": _tensor("Y", 32, 256),
        }
        layers_mix = [
            _gemm_layer("state_step", "S_in", "S_out", 32, 256, 256, seed=92),
            _gemm_layer("proj_x", "X", "Y", 32, 256, 256, seed=93),
        ]
        graph_mix = _make_graph("state_plus_x", tensors_mix, layers_mix, ["S_in", "X"], ["S_out", "Y"])
        lowered_mix = lower_graph_ir(graph_mix, hw_config=hw)
        plan_mix = layout_normalize_full(
            graph_mix,
            lowered_mix,
            state_inout="S_in=S_out",
            placement_policy=ActivationPlacementPolicy(),
        )
        _assert_v6_payload_and_validator_invariants(self, plan_mix)
        self.assertEqual(len(plan_mix.staging_steps), 1)
        self.assertEqual(plan_mix.staging_steps[0].staging_root_name, "X")
        self.assertEqual(plan_mix.step_by_layer_name("state_step").op_record.input_slot, BUFFER_SLOT_INPUT)
        self.assertEqual(plan_mix.step_by_layer_name("state_step").op_record.output_slot, BUFFER_SLOT_OUTPUT)
        self.assertEqual(plan_mix.step_by_layer_name("proj_x").op_record.input_slot, BUFFER_SLOT_ARENA)
        self.assertTrue(any(int(r.direction) == int(IO_DIR_STATE_INOUT) for r in plan_mix.io_records))

    def test_10_negative_cpu_fallback_op_set_base_host_copy_pointwise_and_budget_rejected(self) -> None:
        hw = _hw_xcku5p_128k()
        # Case A: Hybrid CPU-fallback consumer (ARGMAX) -> never staged under policy, rejected if forced.
        tensors_cpu = {
            "X": _tensor("X", 32, 256),
            "Y": _tensor("Y", 32, 256),
            "IDX": _tensor("IDX", 32, 1, dtype=DType.INT32),
        }
        argmax_layer = LayerIR(
            name="cpu_argmax",
            op_type=OpType.ARGMAX,
            inputs=["X"],
            output="IDX",
            in_dtype=DType.INT8,
            out_dtype=DType.INT32,
            in_h=32,
            in_w=1,
            in_c=256,
            out_h=32,
            out_w=1,
            out_c=1,
        )
        layers_cpu = [
            _gemm_layer("proj", "X", "Y", 32, 256, 256, seed=101),
            argmax_layer,
        ]
        graph_cpu = _make_graph("hybrid_cpu", tensors_cpu, layers_cpu, ["X"], ["Y", "IDX"])
        lowered_cpu = lower_graph_ir(graph_cpu, hw_config=hw)
        plan_cpu = layout_normalize_full(
            graph_cpu, lowered_cpu, placement_policy=ActivationPlacementPolicy()
        )
        _assert_v6_payload_and_validator_invariants(self, plan_cpu)
        self.assertEqual(plan_cpu.staging_step_indices, ())
        self.assertEqual(plan_cpu.total_onchip_bytes, 0)

        # Forcing a pure-HW placement onto the hybrid CPU-consumer lowered graph -> rejected.
        pure_only_placement = plan_activation_placement(
            [layers_cpu[0]], {"X": tensors_cpu["X"], "Y": tensors_cpu["Y"]}, "X", "Y", hw
        )
        with self.assertRaises(LayoutNormalizeError) as cm_cpu:
            layout_normalize_full(graph_cpu, lowered_cpu, activation_placement=pure_only_placement)
        self.assertEqual(cm_cpu.exception.code, "HYBRID_CPU_CONSUMER_FORBIDDEN")

        # Case B: OP_SET_BASE and host-copy tampers rejected.
        tensors_ok = {"X": _tensor("X", 32, 256), "Y": _tensor("Y", 32, 256)}
        graph_ok = _make_graph(
            "ok_gemm",
            tensors_ok,
            [_gemm_layer("proj", "X", "Y", 32, 256, 256, seed=102)],
            ["X"],
            ["Y"],
        )
        lowered_ok = lower_graph_ir(graph_ok, hw_config=hw)

        bad_set_base = plan_activation_placement(
            list(lowered_ok.effective_layers), tensors_ok, "X", "Y", hw
        )
        object.__setattr__(bad_set_base.staging_copies[0], "uses_op_set_base", True)
        with self.assertRaises(LayoutNormalizeError) as cm_sb:
            layout_normalize_full(graph_ok, lowered_ok, activation_placement=bad_set_base)
        self.assertEqual(cm_sb.exception.code, "OP_SET_BASE_ONCHIP_FORBIDDEN")

        bad_host_copy = plan_activation_placement(
            list(lowered_ok.effective_layers), tensors_ok, "X", "Y", hw
        )
        object.__setattr__(bad_host_copy.staging_copies[0], "requires_host_copy", True)
        with self.assertRaises(LayoutNormalizeError) as cm_hc:
            layout_normalize_full(graph_ok, lowered_ok, activation_placement=bad_host_copy)
        self.assertEqual(cm_hc.exception.code, "HOST_COPY_FORBIDDEN")

        # Case C: Missing POINTWISE (CORE_BASE) -> policy emits 0 staging steps; forced plan rejected.
        hw_base = _hw_xcku5p_128k(features=HWFeature.CORE_BASE)
        lowered_base = lower_graph_ir(graph_ok, hw_config=hw_base)
        plan_base = layout_normalize_full(
            graph_ok, lowered_base, placement_policy=ActivationPlacementPolicy()
        )
        _assert_v6_payload_and_validator_invariants(self, plan_base)
        self.assertEqual(plan_base.staging_step_indices, ())

        good_full_placement = plan_activation_placement(
            list(lowered_ok.effective_layers), tensors_ok, "X", "Y", hw
        )
        with self.assertRaises(LayoutNormalizeError) as cm_pw:
            layout_normalize_full(graph_ok, lowered_base, activation_placement=good_full_placement)
        self.assertEqual(cm_pw.exception.code, "MISSING_POINTWISE_FEATURE")

        # Case D: ONCHIP budget overflow against smaller target -> rejected.
        hw_tiny = _hw_xcku5p_128k(onchip_bytes=4096)
        lowered_tiny = lower_graph_ir(graph_ok, hw_config=hw_tiny)
        with self.assertRaises(LayoutNormalizeError) as cm_cap:
            layout_normalize_full(graph_ok, lowered_tiny, activation_placement=good_full_placement)
        self.assertEqual(cm_cap.exception.code, "ONCHIP_CAPACITY_EXCEEDED")

        # Case E: Passing both activation_placement and placement_policy -> rejected.
        with self.assertRaises(LayoutNormalizeError) as cm_both:
            layout_normalize_full(
                graph_ok,
                lowered_ok,
                activation_placement=good_full_placement,
                placement_policy=ActivationPlacementPolicy(),
            )
        self.assertEqual(cm_both.exception.code, "INVALID_PLACEMENT")


if __name__ == "__main__":
    unittest.main()
