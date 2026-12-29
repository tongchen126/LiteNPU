#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1 WP L2.1 unit tests: ADR-0026 freeze and ActivationPlacementPlan single source of truth."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest

from litenpu.common import (
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
)
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.lowering_context import LoweringContext, make_lowering_ir
from litenpu.compiler.passes import (
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    arena_plan,
    plan_activation_placement,
    weight_plan,
)
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementError,
    ActivationRole,
    PlacementBufferSlot,
    PlacementTier,
    RootPlacementDecision,
    StagingCopySpec,
    StagingDirection,
    StagingStepOpChoice,
    TileBlockedRootDecision,
    reject_scatter_copy2d_request,
    validate_external_io_view,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_ADR_0026_PATH = _REPO_ROOT / "doc" / "adr" / "0026-activation-placement-plan-and-copy2d-step.md"
_MANIFEST_SW_PATH = Path(get_build_dir("verify", "adr", "manifest_sw.json"))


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


def _tensor(name: str, m_rows: int, cols: int, dtype: DType = DType.INT8) -> TensorIR:
    return TensorIR(name=name, shape_nhwc=(m_rows, 1, cols), dtype=dtype)


def _gemm(
    name: str,
    inp: str,
    out: str,
    m_rows: int,
    k_cols: int,
    n_cols: int,
    *,
    w_dtype: DType = DType.INT8,
) -> LayerIR:
    return LayerIR(
        name=name,
        op_type=OpType.GEMM,
        inputs=[inp],
        output=out,
        in_dtype=DType.INT8,
        w_dtype=w_dtype,
        out_dtype=DType.INT8,
        in_h=m_rows,
        in_w=1,
        in_c=k_cols,
        out_h=m_rows,
        out_w=1,
        out_c=n_cols,
    )


class TestL21ActivationPlacementPlan(unittest.TestCase):
    # Positive Tests -------------------------------------------------------------------------------

    def test_01_adr0026_frozen_and_manifest_sha256_matches(self) -> None:
        self.assertTrue(_ADR_0026_PATH.is_file(), "ADR-0026 markdown file missing")
        adr_bytes = _ADR_0026_PATH.read_bytes()
        adr_text = adr_bytes.decode("utf-8")
        self.assertIn("- **Status**: Frozen (PF1 Entry)", adr_text)

        self.assertTrue(_MANIFEST_SW_PATH.is_file(), "manifest_sw.json missing")
        manifest = json.loads(_MANIFEST_SW_PATH.read_text(encoding="utf-8"))
        entries = [entry for entry in manifest.get("adrs", []) if entry.get("id") == "ADR-0026"]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["status"], "Frozen (PF1 Entry)")
        self.assertEqual(entry["bytes"], len(adr_bytes))
        self.assertEqual(entry["sha256"], hashlib.sha256(adr_bytes).hexdigest())

    def test_02_qwen35_m32_graph_input_staged_single_contiguous_copy2d(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
        }
        layers = [_gemm("proj", "X", "Y", 32, 3584, 3584)]

        plan = plan_activation_placement(layers, tensors, "X", "Y", hw)
        plan_again = plan_activation_placement(layers, tensors, "X", "Y", hw)
        self.assertEqual(plan, plan_again)

        # External graph-IO stays host-visible DDR slot 0 / slot 5, NEVER ONCHIP.
        x_dec = plan.root_decision("X")
        y_dec = plan.root_decision("Y")
        self.assertIsNotNone(x_dec)
        self.assertIsNotNone(y_dec)
        assert x_dec is not None and y_dec is not None
        self.assertEqual(x_dec.role, ActivationRole.GRAPH_INPUT)
        self.assertEqual(x_dec.placement_tier, PlacementTier.HOST_VISIBLE_DDR)
        self.assertEqual(x_dec.buffer_slot, int(PlacementBufferSlot.INPUT))
        self.assertEqual(x_dec.space_id, int(AddrSpaceID.INPUT))
        self.assertEqual(x_dec.layout_kind, int(ps.LayoutKind.RAW))
        self.assertTrue(x_dec.host_visible)
        self.assertFalse(x_dec.is_onchip)
        self.assertTrue(x_dec.is_staged_to_onchip)
        self.assertFalse(plan.tensor_allocations["X"].onchip)

        self.assertEqual(y_dec.role, ActivationRole.GRAPH_OUTPUT)
        self.assertEqual(y_dec.buffer_slot, int(PlacementBufferSlot.OUTPUT))
        self.assertEqual(y_dec.space_id, int(AddrSpaceID.OUTPUT))
        self.assertEqual(y_dec.layout_kind, int(ps.LayoutKind.RAW))
        self.assertTrue(y_dec.host_visible)
        self.assertFalse(y_dec.is_staged_to_onchip)

        # Exactly 1 contiguous row-major COPY_2D (112 KiB <= 128 KiB).
        self.assertEqual(len(plan.staging_copies), 1)
        spec = plan.staging_copies[0]
        self.assertEqual(spec.direction, StagingDirection.COPY_IN)
        self.assertEqual(spec.copy_descriptors, 1)
        self.assertTrue(spec.contiguous_row_major)
        self.assertEqual(spec.num_rows, 32)
        self.assertEqual(spec.row_bytes, 3584)
        self.assertEqual(spec.src_row_stride_bytes, 3584)
        self.assertEqual(spec.dst_row_stride_bytes, 3584)
        self.assertEqual(spec.total_bytes, 112 * 1024)
        self.assertEqual(spec.aligned_bytes, 112 * 1024)
        self.assertEqual(spec.src_slot, int(PlacementBufferSlot.INPUT))
        self.assertEqual(spec.dst_slot, int(PlacementBufferSlot.ARENA))
        self.assertEqual(spec.src_space_id, int(AddrSpaceID.INPUT))
        self.assertEqual(spec.dst_space_id, int(AddrSpaceID.ONCHIP))
        self.assertEqual(spec.src_layout_kind, int(ps.LayoutKind.RAW))
        self.assertEqual(spec.dst_layout_kind, int(ps.LayoutKind.ONCHIP))
        self.assertEqual(spec.step_op_type, OpType.SLICE)
        self.assertEqual(spec.liveness_family, "DATA_MOVE")
        self.assertFalse(spec.uses_op_set_base)
        self.assertFalse(spec.requires_host_copy)
        self.assertFalse(spec.requires_host_pointer)
        self.assertEqual(spec.consumer_layer_names, ("proj",))

        self.assertEqual(plan.total_onchip_bytes, 112 * 1024)
        self.assertLessEqual(plan.total_onchip_bytes, plan.onchip_budget_bytes)
        self.assertTrue(plan.uses_onchip_slot4)
        self.assertFalse(plan.uses_slot6_ddr_sibling)
        self.assertEqual(plan.slot_count, 6)
        self.assertEqual(x_dec.active_slot, int(PlacementBufferSlot.ARENA))
        self.assertEqual(x_dec.active_space_id, int(AddrSpaceID.ONCHIP))
        self.assertIn(spec.staged_tensor_name, plan.staged_allocations)
        self.assertTrue(plan.staged_allocations[spec.staged_tensor_name].onchip)

        # Verify CONCAT choice is equally supported as approved DATA_MOVE COPY_2D op.
        concat_plan = plan_activation_placement(
            layers,
            tensors,
            "X",
            "Y",
            hw,
            policy=ActivationPlacementPolicy(staging_copy_op=StagingStepOpChoice.CONCAT),
        )
        self.assertEqual(concat_plan.staging_copies[0].step_op_type, OpType.CONCAT)
        self.assertEqual(concat_plan.staging_copies[0].liveness_family, "DATA_MOVE")

    def test_03_fanout_1_to_n_gate_up_proj_shares_single_staged_onchip_root(self) -> None:
        hw = _hw_xcku5p_128k()
        # Case A: Full Qwen3.5 [32, 3584] fan-out to gate_proj + up_proj.
        tensors_full = {
            "X": _tensor("X", 32, 3584),
            "G": _tensor("G", 32, 3584),
            "U": _tensor("U", 32, 3584),
        }
        layers_full = [
            _gemm("gate_proj", "X", "G", 32, 3584, 3584),
            _gemm("up_proj", "X", "U", 32, 3584, 3584),
        ]
        plan_full = plan_activation_placement(layers_full, tensors_full, "X", ["G", "U"], hw)
        self.assertEqual(len(plan_full.staging_copies), 1)
        spec_full = plan_full.staging_copies[0]
        self.assertEqual(spec_full.copy_descriptors, 1)
        self.assertEqual(spec_full.consumer_layer_names, ("gate_proj", "up_proj"))
        self.assertEqual(spec_full.first_step, 1)
        self.assertEqual(spec_full.last_step, 2)
        self.assertEqual(plan_full.total_onchip_bytes, 112 * 1024)
        self.assertEqual(plan_full.rd_switch_costs["X"].reason, "eligible_m_gt_1_fanout")
        self.assertEqual(plan_full.rd_switch_costs["X"].consumer_count, 2)
        self.assertEqual(plan_full.rd_switch_costs["X"].reuse_factor, 224)

        # Case B: Single N-tile per GEMM (N == TN == 32), where fan-out alone creates reuse_factor=2.
        tensors_small = {
            "X": _tensor("X", 32, 64),
            "G": _tensor("G", 32, 32),
            "U": _tensor("U", 32, 32),
        }
        layers_small = [
            _gemm("gate_proj", "X", "G", 32, 64, 32),
            _gemm("up_proj", "X", "U", 32, 64, 32),
        ]
        plan_small = plan_activation_placement(layers_small, tensors_small, "X", ["G", "U"], hw)
        self.assertEqual(len(plan_small.staging_copies), 1)
        self.assertEqual(plan_small.rd_switch_costs["X"].reuse_factor, 2)
        self.assertEqual(plan_small.staging_copies[0].consumer_layer_names, ("gate_proj", "up_proj"))

    def test_04_copy_out_staging_for_internally_reused_graph_output(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 256),
            "Y": _tensor("Y", 32, 256),
            "Z": _tensor("Z", 32, 256),
        }
        layers = [
            _gemm("gemm0", "X", "Y", 32, 256, 256),
            _gemm("gemm1", "Y", "Z", 32, 256, 256),
        ]
        plan = plan_activation_placement(layers, tensors, "X", ["Y", "Z"], hw)
        copy_in = plan.staging_copies_in()
        copy_out = plan.staging_copies_out()
        self.assertEqual(len(copy_in), 1)
        self.assertEqual(copy_in[0].root_name, "X")
        self.assertEqual(len(copy_out), 1)
        out_spec = copy_out[0]
        self.assertEqual(out_spec.root_name, "Y")
        self.assertEqual(out_spec.src_slot, int(PlacementBufferSlot.ARENA))
        self.assertEqual(out_spec.dst_slot, int(PlacementBufferSlot.OUTPUT))
        self.assertEqual(out_spec.src_space_id, int(AddrSpaceID.ONCHIP))
        self.assertEqual(out_spec.dst_space_id, int(AddrSpaceID.OUTPUT))
        self.assertEqual(out_spec.copy_descriptors, 1)
        self.assertTrue(out_spec.contiguous_row_major)
        self.assertEqual(out_spec.producer_layer_name, "gemm0")
        self.assertEqual(out_spec.consumer_layer_names, ("gemm1",))
        # Dead-end graph output Z (0 internal consumers) is not staged.
        self.assertFalse(plan.is_root_staged_onchip("Z"))
        self.assertEqual(plan.rd_switch_costs["Z"].reason, "no_consumers")

    def test_05_capacity_overflow_deterministic_ddr_fallback(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        # 32 * 4608 = 144 KiB > 128 KiB budget -> deterministic DDR fallback.
        tensors_over = {
            "X": _tensor("X", 32, 4608),
            "Y": _tensor("Y", 32, 3584),
        }
        layers_over = [_gemm("proj", "X", "Y", 32, 4608, 3584)]
        plan_over = plan_activation_placement(layers_over, tensors_over, "X", "Y", hw)
        self.assertEqual(plan_over.staging_copies, ())
        self.assertEqual(plan_over.total_onchip_bytes, 0)
        self.assertFalse(plan_over.uses_onchip_slot4)
        self.assertEqual(plan_over.slot_count, 6)
        self.assertEqual(plan_over.rd_switch_costs["X"].reason, "exceeds_onchip_budget")
        self.assertEqual(plan_over.root_decision("X").reason, "exceeds_onchip_budget")

        # Overlapping 112 KiB input + 32 KiB internal activation = 144 KiB > 128 KiB:
        # priority selects one for ONCHIP slot 4 and deterministically places the other in DDR.
        tensors_compete = {
            "X": _tensor("X", 32, 3584),
            "H": _tensor("H", 32, 1024),
            "Y": _tensor("Y", 32, 3584),
        }
        layers_compete = [
            _gemm("fc0", "X", "H", 32, 3584, 1024),
            _gemm("fc1", "H", "Y", 32, 1024, 3584),
        ]
        plan_compete = plan_activation_placement(layers_compete, tensors_compete, "X", "Y", hw)
        self.assertLessEqual(plan_compete.total_onchip_bytes, 128 * 1024)
        self.assertGreater(plan_compete.total_onchip_bytes, 0)
        # They overlap at step 1, so both cannot simultaneously reside in 128 KiB ONCHIP.
        self.assertFalse(plan_compete.is_root_staged_onchip("X") and plan_compete.is_root_onchip("H"))

        # Zero ONCHIP budget -> homogeneous all-DDR 6-slot plan.
        plan_zero = plan_activation_placement(
            layers_over, tensors_over, "X", "Y", _hw_xcku5p_128k(onchip_bytes=0)
        )
        self.assertEqual(plan_zero.total_onchip_bytes, 0)
        self.assertFalse(plan_zero.uses_onchip_slot4)
        self.assertEqual(plan_zero.rd_switch_costs["X"].reason, "onchip_disabled")

    def test_06_slot4_and_optional_slot6_single_space_accounting(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        # X (staged ONCHIP slot 4) -> H_onchip (pure-HW ONCHIP slot 4) -> H_ddr (oversized 160 KiB DDR slot 6) -> Y
        tensors = {
            "X": _tensor("X", 32, 256),
            "H_onchip": _tensor("H_onchip", 32, 256),
            "H_ddr": _tensor("H_ddr", 32, 5120),
            "Y": _tensor("Y", 32, 256),
        }
        layers = [
            _gemm("l0", "X", "H_onchip", 32, 256, 256),
            _gemm("l1", "H_onchip", "H_ddr", 32, 256, 5120),
            _gemm("l2", "H_ddr", "Y", 32, 5120, 256),
        ]
        mixed_plan = plan_activation_placement(layers, tensors, "X", "Y", hw)
        self.assertTrue(mixed_plan.uses_onchip_slot4)
        self.assertTrue(mixed_plan.uses_slot6_ddr_sibling)
        self.assertEqual(mixed_plan.slot_count, 7)
        self.assertEqual(mixed_plan.arena_ddr_slot(), 6)
        self.assertTrue(mixed_plan.is_root_staged_onchip("X"))
        self.assertTrue(mixed_plan.is_root_onchip("H_onchip"))
        self.assertFalse(mixed_plan.is_root_onchip("H_ddr"))
        self.assertEqual(mixed_plan.root_decision("H_onchip").buffer_slot, 4)
        self.assertEqual(mixed_plan.root_decision("H_ddr").buffer_slot, 6)
        self.assertEqual(mixed_plan.slot_summaries[4].space_id, int(AddrSpaceID.ONCHIP))
        self.assertTrue(mixed_plan.slot_summaries[4].onchip)
        self.assertEqual(mixed_plan.slot_summaries[6].space_id, int(AddrSpaceID.ARENA))
        self.assertFalse(mixed_plan.slot_summaries[6].onchip)

        # Disabling slot 6 forces deterministic fallback to homogeneous 6-slot DDR (never mixes slot 4).
        no_slot6_plan = plan_activation_placement(
            layers,
            tensors,
            "X",
            "Y",
            hw,
            policy=ActivationPlacementPolicy(allow_slot6_ddr_sibling=False),
        )
        self.assertFalse(no_slot6_plan.uses_onchip_slot4)
        self.assertFalse(no_slot6_plan.uses_slot6_ddr_sibling)
        self.assertEqual(no_slot6_plan.slot_count, 6)
        self.assertEqual(no_slot6_plan.arena_ddr_slot(), 4)
        self.assertEqual(no_slot6_plan.total_onchip_bytes, 0)
        self.assertEqual(no_slot6_plan.staging_copies, ())
        self.assertEqual(no_slot6_plan.root_decision("H_onchip").buffer_slot, 4)
        self.assertEqual(no_slot6_plan.root_decision("H_ddr").buffer_slot, 4)
        self.assertEqual(no_slot6_plan.root_decision("X").reason, "slot6_disabled_mixed_fallback_to_ddr")

    def test_07_rw31_internal_producer_consumer_tile_blocked_eligibility(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        tensors = {
            "X": _tensor("X", 32, 128),
            "H": _tensor("H", 32, 128),
            "Y": _tensor("Y", 32, 128),
        }
        layers = [
            _gemm("fc0", "X", "H", 32, 128, 128),
            _gemm("fc1", "H", "Y", 32, 128, 128),
        ]
        plan = plan_activation_placement(layers, tensors, "X", "Y", hw)
        # Single source of truth parity with weight_plan.compute_tile_blocked_roots.
        wp_tb = weight_plan.compute_tile_blocked_roots(layers, tensors, "X", "Y", hw, {}, set())
        self.assertEqual(wp_tb, {"H"})
        self.assertEqual(plan.tile_blocked_roots, frozenset({"H"}))

        tb_dec = plan.tile_blocked_decisions["H"]
        self.assertTrue(tb_dec.eligible)
        self.assertEqual(tb_dec.role, ActivationRole.INTERNAL)
        self.assertEqual(tb_dec.producer_layer, "fc0")
        self.assertEqual(tb_dec.consumer_layers, ("fc1",))
        self.assertEqual(tb_dec.producer_layer_flag, int(LayerFlags.TILE_BLOCKED_OUT))
        self.assertEqual(tb_dec.consumer_layer_flag, int(LayerFlags.TILE_BLOCKED_IN))
        self.assertEqual(tb_dec.extra_copy_descriptors, 0)
        self.assertEqual(tb_dec.descriptor_layout_kind, int(ps.LayoutKind.ONCHIP))
        self.assertNotEqual(tb_dec.descriptor_layout_kind, int(ps.LayoutKind.TILED_BLOCKED))

        # External graph-IO roots are never tile-blocked.
        self.assertNotIn("X", plan.tile_blocked_roots)
        self.assertNotIn("Y", plan.tile_blocked_roots)
        self.assertEqual(plan.tile_blocked_decisions["X"].reason, "external_io_root_forbidden")
        self.assertEqual(plan.tile_blocked_decisions["Y"].reason, "external_io_root_forbidden")

        # When ONCHIP is disabled, internal tile-blocked descriptor_layout_kind uses RAW (never TILED_BLOCKED=2).
        ddr_plan = plan_activation_placement(
            layers, tensors, "X", "Y", _hw_xcku5p_128k(onchip_bytes=0)
        )
        self.assertEqual(ddr_plan.tile_blocked_roots, frozenset({"H"}))
        self.assertEqual(ddr_plan.tile_blocked_decisions["H"].descriptor_layout_kind, int(ps.LayoutKind.RAW))

        # M == 1 internal root stays row-major (never tile-blocked).
        tensors_m1 = {
            "X": _tensor("X", 1, 128),
            "H": _tensor("H", 1, 128),
            "Y": _tensor("Y", 1, 128),
        }
        layers_m1 = [
            _gemm("fc0", "X", "H", 1, 128, 128),
            _gemm("fc1", "H", "Y", 1, 128, 128),
        ]
        plan_m1 = plan_activation_placement(layers_m1, tensors_m1, "X", "Y", hw)
        self.assertEqual(plan_m1.tile_blocked_roots, frozenset())
        self.assertEqual(plan_m1.tile_blocked_decisions["H"].reason, "m_eq_1_stays_row_major")

    def test_08_m1_explicit_policy_opt_in_and_net_cycle_gate(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 1, 3584),
            "Y": _tensor("Y", 1, 3584),
        }
        layers = [_gemm("proj", "X", "Y", 1, 3584, 3584)]

        # Explicit opt-in allows benchmarking M == 1 ONCHIP staging.
        opt_in_plan = plan_activation_placement(
            layers,
            tensors,
            "X",
            "Y",
            hw,
            policy=ActivationPlacementPolicy(allow_m1_io_staging=True),
        )
        self.assertEqual(len(opt_in_plan.staging_copies), 1)
        self.assertEqual(opt_in_plan.rd_switch_costs["X"].reason, "eligible_m1_policy_opt_in")

        # When cost-gated on modeled net cycles, M == 1 is rejected due to rd_target_match drain.
        cost_gated_plan = plan_activation_placement(
            layers,
            tensors,
            "X",
            "Y",
            hw,
            policy=ActivationPlacementPolicy(
                allow_m1_io_staging=True,
                require_net_cycle_gain_for_m1_opt_in=True,
            ),
        )
        self.assertEqual(cost_gated_plan.staging_copies, ())
        self.assertTrue(cost_gated_plan.rd_switch_costs["X"].m1_gated)
        self.assertLess(cost_gated_plan.rd_switch_costs["X"].net_cycle_benefit, 0)
        self.assertEqual(cost_gated_plan.rd_switch_costs["X"].reason, "gated_m1_net_cost_negative")

    def test_09_arena_plan_backward_compatibility_and_ir_helper(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
        }
        layers = [_gemm("proj", "X", "Y", 32, 3584, 3584)]

        # Legacy default arena_plan.plan_static_arena preserves pre-L2.2a behavior.
        allocs, arena_b, scratch_off, scratch_b, onchip_b = arena_plan.plan_static_arena(
            layers, tensors, "X", "Y", hw, {}, set()
        )
        self.assertEqual(onchip_b, 0)
        self.assertEqual(scratch_off, 0)
        self.assertEqual(scratch_b, 0)
        self.assertGreaterEqual(arena_b, 112 * 1024)
        self.assertFalse(allocs["X"].onchip)

        # Opting into ActivationPlacementPolicy via plan_static_arena enables ONCHIP staging accounting.
        allocs_s, _arena_s, _soff_s, _sb_s, onchip_s = arena_plan.plan_static_arena(
            layers, tensors, "X", "Y", hw, {}, set(),
            placement_policy=ActivationPlacementPolicy(),
        )
        self.assertEqual(onchip_s, 112 * 1024)
        self.assertFalse(allocs_s["X"].onchip)

        # LoweringIR integration helper for L2.2a consumers.
        ctx = LoweringContext.create(hw)
        ir = make_lowering_ir(
            graph_name="qwen_proj_m32",
            layers=layers,
            tensors=tensors,
            input_names=("X",),
            output_names=("Y",),
        )
        ir_out, diag = arena_plan.apply(ir, ctx)
        self.assertEqual(diag.pass_name, "arena_plan")
        self.assertEqual(ir_out.onchip_bytes_used, 0)

        ir_plan = arena_plan.plan_activation_placement_from_ir(ir_out, ctx)
        self.assertIsInstance(ir_plan, ActivationPlacementPlan)
        self.assertEqual(ir_plan.total_onchip_bytes, 112 * 1024)
        self.assertEqual(len(ir_plan.staging_copies), 1)

    # Negative Tests -------------------------------------------------------------------------------

    def test_10_negative_m1_defaults_to_ddr_rd_target_match_gate(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 1, 3584),
            "Y": _tensor("Y", 1, 3584),
        }
        layers = [_gemm("proj", "X", "Y", 1, 3584, 3584)]
        plan = plan_activation_placement(layers, tensors, "X", "Y", hw)
        self.assertEqual(plan.staging_copies, ())
        self.assertEqual(plan.total_onchip_bytes, 0)
        self.assertFalse(plan.uses_onchip_slot4)
        cost = plan.rd_switch_costs["X"]
        self.assertTrue(cost.m1_gated)
        self.assertFalse(cost.eligible)
        self.assertEqual(cost.reason, "gated_m1_rd_target_match")
        self.assertGreater(cost.estimated_switch_events, 0)

    def test_11_negative_single_ntile_no_reuse_not_staged(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "X": _tensor("X", 32, 64),
            "Y": _tensor("Y", 32, 32),
        }
        # Single GEMM with N=32 == TN=32 -> n_tiles=1 -> reuse_factor=1 (no reuse gain).
        layers = [_gemm("single_tile", "X", "Y", 32, 64, 32)]
        plan = plan_activation_placement(layers, tensors, "X", "Y", hw)
        self.assertEqual(plan.staging_copies, ())
        self.assertEqual(plan.total_onchip_bytes, 0)
        self.assertEqual(plan.rd_switch_costs["X"].reuse_factor, 1)
        self.assertEqual(plan.rd_switch_costs["X"].reason, "insufficient_reuse")

    def test_12_negative_ktk_scatter_copy2d_request_rejected(self) -> None:
        # K/TK = 3584 / 32 = 112 scattered COPY_2D descriptors MUST be rejected.
        with self.assertRaises(ActivationPlacementError) as cm:
            reject_scatter_copy2d_request(
                root_name="X",
                copy_descriptors=3584 // 32,
                k_cols=3584,
                tile_k=32,
            )
        self.assertEqual(cm.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        # Constructing StagingCopySpec with >1 descriptors or non-contiguous stride MUST fail.
        base_kwargs = dict(
            root_name="X",
            staged_tensor_name="__litenpu_onchip_in_X",
            direction=StagingDirection.COPY_IN,
            step_op_type=OpType.SLICE,
            liveness_family="DATA_MOVE",
            src_slot=int(PlacementBufferSlot.INPUT),
            dst_slot=int(PlacementBufferSlot.ARENA),
            src_space_id=int(AddrSpaceID.INPUT),
            dst_space_id=int(AddrSpaceID.ONCHIP),
            src_layout_kind=int(ps.LayoutKind.RAW),
            dst_layout_kind=int(ps.LayoutKind.ONCHIP),
            src_offset_bytes=0,
            dst_offset_bytes=0,
            num_rows=32,
            row_bytes=3584,
            src_row_stride_bytes=3584,
            dst_row_stride_bytes=3584,
            total_bytes=32 * 3584,
            aligned_bytes=32 * 3584,
            consumer_layer_names=("proj",),
            first_step=1,
            last_step=1,
        )
        with self.assertRaises(ActivationPlacementError) as cm2:
            StagingCopySpec(**base_kwargs, copy_descriptors=112)
        self.assertEqual(cm2.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm3:
            StagingCopySpec(**base_kwargs, contiguous_row_major=False)
        self.assertEqual(cm3.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        bad_stride = dict(base_kwargs, src_row_stride_bytes=3648)
        with self.assertRaises(ActivationPlacementError) as cm4:
            StagingCopySpec(**bad_stride)
        self.assertEqual(cm4.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        # Tile-blocked root requesting extra copy descriptors MUST fail.
        with self.assertRaises(ActivationPlacementError) as cm5:
            TileBlockedRootDecision(
                root_name="H",
                role=ActivationRole.INTERNAL,
                eligible=True,
                reason="test",
                m_rows=32,
                cols=128,
                producer_layer="fc0",
                consumer_layers=("fc1",),
                producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                descriptor_layout_kind=int(ps.LayoutKind.RAW),
                extra_copy_descriptors=4,
                span_bytes=4096,
            )
        self.assertEqual(cm5.exception.code, "SCATTER_COPY2D_FORBIDDEN")

    def test_13_negative_external_graph_io_onchip_or_tile_blocked_rejected(self) -> None:
        # External input directly in ONCHIP -> rejected.
        with self.assertRaises(ActivationPlacementError) as cm:
            validate_external_io_view(
                name="X",
                role=ActivationRole.GRAPH_INPUT,
                buffer_slot=int(PlacementBufferSlot.ARENA),
                space_id=int(AddrSpaceID.ONCHIP),
                layout_kind=int(ps.LayoutKind.ONCHIP),
            )
        self.assertEqual(cm.exception.code, "EXTERNAL_IO_ONCHIP_FORBIDDEN")

        # External output as tile-blocked view -> rejected.
        with self.assertRaises(ActivationPlacementError) as cm2:
            validate_external_io_view(
                name="Y",
                role=ActivationRole.GRAPH_OUTPUT,
                buffer_slot=int(PlacementBufferSlot.OUTPUT),
                space_id=int(AddrSpaceID.OUTPUT),
                layout_kind=int(ps.LayoutKind.RAW),
                tile_blocked=True,
            )
        self.assertEqual(cm2.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        # Passing an external graph-IO root in tile_blocked_roots -> rejected.
        hw = _hw_xcku5p_128k()
        tensors = {"X": _tensor("X", 32, 128), "Y": _tensor("Y", 32, 128)}
        layers = [_gemm("fc0", "X", "Y", 32, 128, 128)]
        with self.assertRaises(ActivationPlacementError) as cm3:
            plan_activation_placement(layers, tensors, "X", "Y", hw, tile_blocked_roots={"X"})
        self.assertEqual(cm3.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        # External graph-IO TileBlockedRootDecision eligible=True -> rejected.
        with self.assertRaises(ActivationPlacementError) as cm4:
            TileBlockedRootDecision(
                root_name="X",
                role=ActivationRole.GRAPH_INPUT,
                eligible=True,
                reason="illegal",
                m_rows=32,
                cols=128,
                producer_layer="ext",
                consumer_layers=("fc0",),
                producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                descriptor_layout_kind=int(ps.LayoutKind.RAW),
            )
        self.assertEqual(cm4.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

    def test_14_negative_layout_kind_tiled_blocked_2_rejected(self) -> None:
        with self.assertRaises(ActivationPlacementError) as cm:
            validate_external_io_view(
                name="X",
                role=ActivationRole.GRAPH_INPUT,
                buffer_slot=int(PlacementBufferSlot.INPUT),
                space_id=int(AddrSpaceID.INPUT),
                layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
            )
        self.assertEqual(cm.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm2:
            TileBlockedRootDecision(
                root_name="H",
                role=ActivationRole.INTERNAL,
                eligible=True,
                reason="bad_layout_kind",
                m_rows=32,
                cols=128,
                producer_layer="fc0",
                consumer_layers=("fc1",),
                producer_layer_flag=int(LayerFlags.TILE_BLOCKED_OUT),
                consumer_layer_flag=int(LayerFlags.TILE_BLOCKED_IN),
                descriptor_layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
            )
        self.assertEqual(cm2.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm3:
            RootPlacementDecision(
                root_name="H",
                role=ActivationRole.INTERNAL,
                placement_tier=PlacementTier.DDR_ARENA,
                buffer_slot=int(PlacementBufferSlot.ARENA),
                space_id=int(AddrSpaceID.ARENA),
                layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
                offset_bytes=0,
                size_bytes=4096,
                first_step=1,
                last_step=2,
                host_visible=False,
                pure_hw=True,
                uses_op_set_base=False,
                reason="illegal",
            )
        self.assertEqual(cm3.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

    def test_15_negative_state_inout_never_staged_and_onchip_rejected(self) -> None:
        hw = _hw_xcku5p_128k()
        tensors = {
            "S_in": _tensor("S_in", 32, 3584),
            "S_out": _tensor("S_out", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
        }
        layers = [
            _gemm("state_update", "S_in", "S_out", 32, 3584, 3584),
            _gemm("state_read", "S_in", "Y", 32, 3584, 3584),
        ]
        plan = plan_activation_placement(
            layers,
            tensors,
            "S_in",
            ["S_out", "Y"],
            hw,
            state_inout_pairs=[("S_in", "S_out")],
        )
        self.assertEqual(plan.staging_copies, ())
        self.assertEqual(plan.total_onchip_bytes, 0)
        s_in_dec = plan.root_decision("S_in")
        s_out_dec = plan.root_decision("S_out")
        self.assertEqual(s_in_dec.role, ActivationRole.STATE_INOUT)
        self.assertEqual(s_out_dec.role, ActivationRole.STATE_INOUT)
        self.assertTrue(s_in_dec.host_visible)
        self.assertTrue(s_out_dec.host_visible)
        self.assertFalse(s_in_dec.is_staged_to_onchip)
        self.assertFalse(s_out_dec.is_staged_to_onchip)
        self.assertEqual(s_in_dec.reason, "state_inout_host_visible_only")
        self.assertEqual(s_out_dec.reason, "state_inout_host_visible_only")

        with self.assertRaises(ActivationPlacementError) as cm:
            validate_external_io_view(
                name="S_in",
                role=ActivationRole.STATE_INOUT,
                buffer_slot=int(PlacementBufferSlot.ARENA),
                space_id=int(AddrSpaceID.ONCHIP),
                layout_kind=int(ps.LayoutKind.ONCHIP),
            )
        self.assertEqual(cm.exception.code, "STATE_INOUT_ONCHIP_FORBIDDEN")

    def test_16_negative_hybrid_cpu_fallback_consumer_and_missing_pointwise_never_staged(self) -> None:
        hw = _hw_xcku5p_128k()
        # Hybrid fan-out: pure-HW GEMM + CPU-only ARGMAX consuming X -> NEVER staged to ONCHIP.
        tensors = {
            "X": _tensor("X", 32, 3584),
            "Y": _tensor("Y", 32, 3584),
            "IDX": _tensor("IDX", 32, 1, dtype=DType.INT32),
        }
        argmax = LayerIR(
            name="cpu_argmax",
            op_type=OpType.ARGMAX,
            inputs=["X"],
            output="IDX",
            in_dtype=DType.INT8,
            out_dtype=DType.INT32,
            in_h=32,
            in_w=1,
            in_c=3584,
            out_h=32,
            out_w=1,
            out_c=1,
        )
        layers = [_gemm("proj", "X", "Y", 32, 3584, 3584), argmax]
        plan = plan_activation_placement(layers, tensors, "X", ["Y", "IDX"], hw)
        self.assertEqual(plan.staging_copies, ())
        self.assertEqual(plan.total_onchip_bytes, 0)
        self.assertEqual(plan.rd_switch_costs["X"].reason, "hybrid_cpu_consumer")

        # CORE_BASE (no POINTWISE -> no DMA2DOpEngine) -> NEVER staged to ONCHIP.
        hw_base = _hw_xcku5p_128k(features=HWFeature.CORE_BASE)
        plan_base = plan_activation_placement(
            [_gemm("proj", "X", "Y", 32, 3584, 3584)],
            {"X": tensors["X"], "Y": tensors["Y"]},
            "X",
            "Y",
            hw_base,
        )
        self.assertEqual(plan_base.staging_copies, ())
        self.assertEqual(plan_base.rd_switch_costs["X"].reason, "pointwise_required_for_copy2d")

        # W4 GEMM without LOWBIT feature -> CPU fallback consumer -> NEVER staged.
        hw_no_lowbit = _hw_xcku5p_128k(features=HWFeature.VIT)
        plan_w4 = plan_activation_placement(
            [_gemm("w4_proj", "X", "Y", 32, 3584, 3584, w_dtype=DType.INT4)],
            {"X": tensors["X"], "Y": tensors["Y"]},
            "X",
            "Y",
            hw_no_lowbit,
        )
        self.assertEqual(plan_w4.staging_copies, ())
        self.assertEqual(plan_w4.rd_switch_costs["X"].reason, "hybrid_cpu_consumer")

    def test_17_negative_op_set_base_host_copy_invalid_copy_op_and_plan_tamper_rejected(self) -> None:
        base_kwargs = dict(
            root_name="X",
            staged_tensor_name="__litenpu_onchip_in_X",
            direction=StagingDirection.COPY_IN,
            step_op_type=OpType.SLICE,
            liveness_family="DATA_MOVE",
            src_slot=int(PlacementBufferSlot.INPUT),
            dst_slot=int(PlacementBufferSlot.ARENA),
            src_space_id=int(AddrSpaceID.INPUT),
            dst_space_id=int(AddrSpaceID.ONCHIP),
            src_layout_kind=int(ps.LayoutKind.RAW),
            dst_layout_kind=int(ps.LayoutKind.ONCHIP),
            src_offset_bytes=0,
            dst_offset_bytes=0,
            num_rows=32,
            row_bytes=3584,
            src_row_stride_bytes=3584,
            dst_row_stride_bytes=3584,
            total_bytes=32 * 3584,
            aligned_bytes=32 * 3584,
            consumer_layer_names=("proj",),
            first_step=1,
            last_step=1,
        )

        with self.assertRaises(ActivationPlacementError) as cm:
            StagingCopySpec(**base_kwargs, uses_op_set_base=True)
        self.assertEqual(cm.exception.code, "OP_SET_BASE_ONCHIP_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm2:
            StagingCopySpec(**base_kwargs, requires_host_copy=True)
        self.assertEqual(cm2.exception.code, "HOST_COPY_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm3:
            StagingCopySpec(**base_kwargs, requires_host_pointer=True)
        self.assertEqual(cm3.exception.code, "HOST_COPY_FORBIDDEN")

        with self.assertRaises(ActivationPlacementError) as cm4:
            StagingCopySpec(**dict(base_kwargs, step_op_type=OpType.GEMM))
        self.assertEqual(cm4.exception.code, "INVALID_STAGING_COPY_OP")

        # Tampered plan exceeding ONCHIP budget or enabling slot 6 without ONCHIP slot 4 -> rejected.
        hw = _hw_xcku5p_128k()
        good_plan = plan_activation_placement(
            [_gemm("proj", "X", "Y", 32, 3584, 3584)],
            {"X": _tensor("X", 32, 3584), "Y": _tensor("Y", 32, 3584)},
            "X",
            "Y",
            hw,
        )
        with self.assertRaises(ActivationPlacementError) as cm5:
            replace(good_plan, total_onchip_bytes=good_plan.onchip_budget_bytes + 64)
        self.assertEqual(cm5.exception.code, "ONCHIP_CAPACITY_EXCEEDED")

        with self.assertRaises(ActivationPlacementError) as cm6:
            replace(good_plan, uses_onchip_slot4=False, uses_slot6_ddr_sibling=True, slot_count=7)
        self.assertEqual(cm6.exception.code, "INVALID_BUFFER_SLOT")


if __name__ == "__main__":
    unittest.main()
