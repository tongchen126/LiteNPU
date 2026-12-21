#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A tile_loop schema/validation, ABI v3 capability gate, and mock-only replay tests.

Evidence labels
---------------
All `tile_loop.pipe_depth > 0` execution in this suite is explicitly
schema/mock-simulator-only (`allow_pipelined=True`) and uses the host-only
mechanical mock runtime.  It is deterministic simulator/schema evidence only; it is
NOT hardware pipelining, hardware overlap, or performance evidence.  Runtime metadata
assertions below verify the mock-only labels (`mock_only=True`,
`hardware_overlap_measured=False`, and the explicit non-hardware semantics strings).

Active COMPUTE_HW `tile_loop` schema validation requires at least one stage and a
TILE lag-0 stage binding tile `i` to template/descriptor `i`; non-TILE stages are
future/simulator-only schema constructs, not hardware execution semantics.

Template checks verify that the synthetic packages carry real 64-byte hardware
`HWTileDesc` templates and relocations (no legacy custom descriptor fixture bytes).
"""

from __future__ import annotations

from dataclasses import replace
import ctypes
from pathlib import Path
import shutil
import struct
import subprocess
import unittest

from litenpu.common import DescOpcode, get_build_dir, get_tool_env
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from test.harness import mock_plan_runtime as mpr
from test.harness.validator_sources import _validator_sources


_REPO_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACT_DIR = get_build_dir("refactor", "P3A", "tests_tile_pipeline")


# Small Builder Helpers ---------------------------------------------------------------------------

def _buf(
    slot: int = 0,
    *,
    size: int = 256,
    copies: int = 1,
    owner: int | ps.BufferOwner = ps.BufferOwner.ARENA,
) -> ps.BufferSlot:
    return ps.BufferSlot(
        slot=int(slot),
        flags=0,
        owner_class=int(owner),
        copies=int(copies),
        size=int(size),
        alignment=64,
    )


def _acc(
    slot: int = 0,
    mode: int | ps.AccessMode = ps.AccessMode.READ,
    *,
    offset: int = 0,
    length: int = 64,
    flags: int = 0,
) -> ps.Access:
    return ps.Access(
        buffer_slot=int(slot),
        mode=int(mode),
        flags=int(flags),
        byte_offset=int(offset),
        byte_len=int(length),
        reserved=0,
    )


def _stage(
    engine_id: int | ps.EngineId = ps.EngineId.TILE,
    lag: int = 0,
    access: tuple[ps.Access, ...] | list[ps.Access] = (),
) -> ps.TileStage:
    return ps.TileStage(engine_id=int(engine_id), lag=int(lag), access=tuple(access))


def _loop(
    tile_count: int,
    pipe_depth: int,
    stages: tuple[ps.TileStage, ...] | list[ps.TileStage] = (),
) -> ps.TileLoop:
    return ps.TileLoop(tile_count=int(tile_count), pipe_depth=int(pipe_depth), stages=tuple(stages))


def _step(
    loop: ps.TileLoop,
    *,
    kind: int | ps.StepKind = ps.StepKind.COMPUTE_HW,
    access: tuple[ps.Access, ...] | list[ps.Access] = (),
) -> ps.Step:
    return ps.Step(
        kind=int(kind),
        engine_id=int(ps.EngineId.TILE),
        flags=0,
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=0,
        name_ref=int(ps.NAME_REF_NONE),
        waits_on=(),
        access=tuple(access),
        tile_loop=loop,
    )


def _section_offsets(parsed: ps.ParsedPackage) -> tuple[int, int, int]:
    ph = parsed.plan_header
    steps_off = 0
    waits_off = ph.step_count * int(ps.LP_STEP_BYTES)
    access_off = waits_off + ph.waits_count * 4
    stage_off = access_off + ph.access_count * int(ps.LP_ACCESS_BYTES)
    return steps_off, access_off, stage_off


def _mutated_steps_package(parsed: ps.ParsedPackage, mutate) -> bytes:
    payload = bytearray(parsed.sections[ps.SECTION_ID_STEPS])
    mutate(payload, parsed)
    sections = dict(parsed.sections)
    sections[ps.SECTION_ID_STEPS] = bytes(payload)
    return ps.build_v6_package(parsed.plan, sections=sections)


class _PlanErrorAssertions:
    def expect_plan_error(self, fn, code: int, *, reason: str | None = None) -> ps.PlanValidationError:
        with self.assertRaises(ps.PlanValidationError) as ctx:
            fn()
        err = ctx.exception
        self.assertEqual(
            err.code,
            int(code),
            f"unexpected error code {err.code} (expected {int(code)}): {err}; details={err.details}",
        )
        if reason is not None:
            self.assertEqual(
                err.details.get("reason"),
                reason,
                f"unexpected reason in {err.details}",
            )
        return err


# Contract Constants ------------------------------------------------------------------------------

class TileLoopContractConstantsTests(unittest.TestCase):
    def test_numeric_error_codes_capability_bit_and_limits(self) -> None:
        self.assertEqual(int(ps.LP_ERR_BAD_PLAN), -27)
        self.assertEqual(int(ps.LP_ERR_UNSUPPORTED_OP), -9)
        self.assertEqual(int(ps.LP_ERR_BAD_PACKAGE), -26)
        self.assertEqual(int(ps.LP_ERR_PKG_TRUNCATED), -5)
        self.assertEqual(int(ps.PLAN_CAP_PIPELINED_TILE_LOOP), 1 << 0)
        self.assertEqual(int(ps.LP_MAX_TILE_STAGES), 8)
        self.assertEqual(int(ps.LP_MAX_STAGE_ACCESS), 32)
        self.assertEqual(int(ps.LP_MAX_PIPE_DEPTH), 4)
        self.assertEqual(int(ps.ACCESS_FLAG_COPY_INDEX_SHIFT), 0)
        self.assertEqual(int(ps.ACCESS_FLAG_COPY_INDEX_MASK), 0xFF)
        self.assertEqual(int(ps.ACCESS_FLAGS_RESERVED_MASK), 0)


# Tile-Loop Schema Validation Negatives / Semantics -----------------------------------------------

class TileLoopSchemaValidationTests(_PlanErrorAssertions, unittest.TestCase):
    def test_same_engine_overlapping_windows_rejected_stage_engine_conflict(self) -> None:
        loop = _loop(
            4,
            1,
            [
                _stage(ps.EngineId.TILE, 0),
                _stage(ps.EngineId.TILE, 1),
            ],
        )
        buffers = [_buf(0, copies=2)]
        # Schema validation happens before the ABI v3 pipe_depth capability gate.
        for kwargs in ({}, {"allow_pipelined": True}):
            err = self.expect_plan_error(
                lambda kw=kwargs: ps.validate_tile_loop(loop, buffers, **kw),
                ps.LP_ERR_BAD_PLAN,
                reason="stage_engine_conflict",
            )
            self.assertEqual(err.details["stage_a"], 0)
            self.assertEqual(err.details["stage_b"], 1)
            self.assertEqual(err.details["engine_id"], int(ps.EngineId.TILE))
            self.assertEqual(err.details["lag_a"], 0)
            self.assertEqual(err.details["lag_b"], 1)
            self.assertEqual(err.details["lags"], [0, 1])
            self.assertEqual(err.details["tile_count"], 4)
            self.assertIn("share engine_id", str(err))

    def test_distinct_stages_access_conflict_diagnostics_include_slot_interval_lag_copy(self) -> None:
        buffers = [_buf(0, copies=2, size=256)]
        mode_pairs = [
            (ps.AccessMode.WRITE, ps.AccessMode.READ),
            (ps.AccessMode.READ, ps.AccessMode.WRITE),
            (ps.AccessMode.WRITE, ps.AccessMode.WRITE),
            (ps.AccessMode.RW, ps.AccessMode.WRITE),
        ]
        for mode_a, mode_b in mode_pairs:
            with self.subTest(mode_a=int(mode_a), mode_b=int(mode_b)):
                loop = _loop(
                    4,
                    1,
                    [
                        _stage(ps.EngineId.TILE, 0, [_acc(0, mode_a, offset=0, length=64, flags=0)]),
                        _stage(ps.EngineId.DMA2D, 1, [_acc(0, mode_b, offset=32, length=64, flags=0)]),
                    ],
                )
                err = self.expect_plan_error(
                    lambda: ps.validate_tile_loop(loop, buffers, allow_pipelined=True),
                    ps.LP_ERR_BAD_PLAN,
                    reason="stage_access_conflict",
                )
                details = err.details
                self.assertEqual(details["buffer_slot"], 0)
                self.assertEqual(details["stage_a"], 0)
                self.assertEqual(details["stage_b"], 1)
                self.assertEqual(details["lag_a"], 0)
                self.assertEqual(details["lag_b"], 1)
                self.assertEqual(details["lags"], [0, 1])
                self.assertEqual(details["copy_index"], 0)
                self.assertEqual(details["copy_index_a"], 0)
                self.assertEqual(details["copy_index_b"], 0)
                self.assertEqual(details["copy_indices"], [0, 0])
                self.assertEqual(details["interval_a"], [0, 64])
                self.assertEqual(details["interval_b"], [32, 96])
                self.assertEqual(details["interval"], [32, 64])
                self.assertEqual(details["intervals"], [[0, 64], [32, 96]])
                self.assertEqual(details["overlap"], [32, 64])
                self.assertEqual(details["mode_a"], int(mode_a))
                self.assertEqual(details["mode_b"], int(mode_b))
                self.assertEqual(details["tile_count"], 4)
                message = str(err)
                self.assertIn("buffer_slot=0", message)
                self.assertIn("copy_index=0", message)
                self.assertIn("lag=0", message)
                self.assertIn("[32,64)", message)

    def test_non_overlapping_windows_intervals_read_only_and_distinct_copies_allowed(self) -> None:
        # Same engine is allowed when active schedule windows do not overlap:
        # abs(0 - 2) == tile_count(2), so windows [0,1] and [2,3] are disjoint.
        disjoint_windows = _loop(
            2,
            2,
            [
                _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=64, flags=0)]),
                _stage(ps.EngineId.TILE, 2, [_acc(0, ps.AccessMode.WRITE, offset=0, length=64, flags=0)]),
            ],
        )
        ps.validate_tile_loop(disjoint_windows, [_buf(0, copies=2)], allow_pipelined=True)
        # Same schema-valid loop still hits the ABI v3 capability gate by default.
        self.expect_plan_error(
            lambda: ps.validate_tile_loop(disjoint_windows, [_buf(0, copies=2)]),
            ps.LP_ERR_UNSUPPORTED_OP,
            reason="pipelined_tile_loop_unsupported_abi_v3",
        )

        buffers = [_buf(0, copies=2, size=256)]
        allowed_cases = {
            "non_overlapping_intervals": _loop(
                4,
                1,
                [
                    _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=64, flags=0)]),
                    _stage(ps.EngineId.DMA2D, 1, [_acc(0, ps.AccessMode.WRITE, offset=64, length=64, flags=0)]),
                ],
            ),
            "read_only_overlap": _loop(
                4,
                1,
                [
                    _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, offset=0, length=64, flags=0)]),
                    _stage(ps.EngineId.DMA2D, 1, [_acc(0, ps.AccessMode.READ, offset=0, length=64, flags=0)]),
                ],
            ),
            "different_copy_index": _loop(
                4,
                1,
                [
                    _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=64, flags=0)]),
                    _stage(ps.EngineId.DMA2D, 1, [_acc(0, ps.AccessMode.RW, offset=0, length=64, flags=1)]),
                ],
            ),
            "write_vs_read_non_overlapping": _loop(
                4,
                1,
                [
                    _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=32, flags=0)]),
                    _stage(ps.EngineId.DMA2D, 1, [_acc(0, ps.AccessMode.READ, offset=32, length=32, flags=0)]),
                ],
            ),
        }
        for label, loop in allowed_cases.items():
            with self.subTest(case=label):
                ps.validate_tile_loop(loop, buffers, allow_pipelined=True)

        # Serial pipe_depth=0 path with a TILE lag-0 stage is accepted by default
        # (no capability gate).
        serial = _loop(4, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ)])])
        ps.validate_tile_loop(serial, [_buf(0, copies=1)])
        # Active loops with zero stages are rejected deterministically by schema.
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(1, 0, ()), [_buf(0)]),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_template_binding",
        )
        self.assertEqual(
            (err.details["expected_engine_id"], err.details["expected_lag"]),
            (int(ps.EngineId.TILE), 0),
        )
        self.assertEqual(err.details["stage_count"], 0)

    def test_active_empty_stages_rejected_stage_template_binding(self) -> None:
        buffers = [_buf(0)]
        for tile_count, pipe_depth in ((1, 0), (2, 1)):
            for kwargs in ({}, {"allow_pipelined": True}):
                with self.subTest(tile_count=tile_count, pipe_depth=pipe_depth, kwargs=kwargs):
                    err = self.expect_plan_error(
                        lambda tc=tile_count, pd=pipe_depth, kw=kwargs: ps.validate_tile_loop(
                            _loop(tc, pd, ()), buffers, **kw
                        ),
                        ps.LP_ERR_BAD_PLAN,
                        reason="stage_template_binding",
                    )
                    self.assertEqual(err.details["stage_count"], 0)
                    self.assertEqual(err.details["tile_count"], tile_count)
                    self.assertEqual(err.details["pipe_depth"], pipe_depth)
                    self.assertEqual(err.details["expected_engine_id"], int(ps.EngineId.TILE))
                    self.assertEqual(err.details["expected_lag"], 0)
                    self.assertIn("stage_count=0", str(err))
                    self.assertIn("TILE lag-0", str(err))

    def test_no_tile_lag0_stage_rejected_stage_template_binding(self) -> None:
        buffers = [_buf(0, copies=2, size=256)]
        cases = (
            (
                "no_tile_dma2d_only_pipe0",
                4,
                0,
                (_stage(ps.EngineId.DMA2D, 0),),
                (int(ps.EngineId.DMA2D),),
                (0,),
                {},
            ),
            (
                "no_tile_non_tile_stages_pipe1_schema_first",
                4,
                1,
                (
                    _stage(ps.EngineId.DMA2D, 0),
                    _stage(ps.EngineId.POINTWISE, 1),
                ),
                (int(ps.EngineId.DMA2D), int(ps.EngineId.POINTWISE)),
                (0, 1),
                {"allow_pipelined": True},
            ),
            (
                "tile_lag1_without_lag0_pipe1_schema_first",
                4,
                1,
                (_stage(ps.EngineId.TILE, 1),),
                (int(ps.EngineId.TILE),),
                (1,),
                {"allow_pipelined": True},
            ),
        )
        for label, tile_count, pipe_depth, stages, engine_ids, lags, kwargs in cases:
            with self.subTest(case=label):
                loop = _loop(tile_count, pipe_depth, stages)
                for call_kwargs in ({}, kwargs) if kwargs else ({},):
                    err = self.expect_plan_error(
                        lambda l=loop, kw=call_kwargs: ps.validate_tile_loop(l, buffers, **kw),
                        ps.LP_ERR_BAD_PLAN,
                        reason="stage_template_binding",
                    )
                    self.assertEqual(err.details["expected_engine_id"], int(ps.EngineId.TILE))
                    self.assertEqual(err.details["expected_lag"], 0)
                    self.assertEqual(err.details["stage_count"], len(stages))
                    self.assertEqual(err.details["tile_count"], tile_count)
                    self.assertEqual(err.details["pipe_depth"], pipe_depth)
                    self.assertEqual(err.details["engine_ids"], list(engine_ids))
                    self.assertEqual(err.details["lags"], list(lags))
                    self.assertIn("TILE lag-0", str(err))

        # Valid TILE lag-0 plus a future/simulator-only non-TILE stage remains
        # schema-accepted only via the explicit schema/mock opt-in; default still
        # hits the ABI v3 capability gate after schema validation.
        future_stage_loop = _loop(
            4,
            1,
            (
                _stage(ps.EngineId.TILE, 0),
                _stage(ps.EngineId.DMA2D, 1),
            ),
        )
        ps.validate_tile_loop(future_stage_loop, buffers, allow_pipelined=True)
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(future_stage_loop, buffers),
            ps.LP_ERR_UNSUPPORTED_OP,
            reason="pipelined_tile_loop_unsupported_abi_v3",
        )
        self.assertEqual(err.details["pipe_depth"], 1)

    def test_copy_index_bounds_and_pipe_depth_copies_mismatch(self) -> None:
        buffers2 = [_buf(0, copies=2, size=256)]
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(1, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, flags=2)])]),
                buffers2,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["buffer_slot"], 0)
        self.assertEqual(err.details["copy_index"], 2)
        self.assertEqual(err.details["copies"], 2)
        self.assertEqual(err.details["flags"], 2)
        self.assertEqual(err.details["owner"], "stage[0]")

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(1, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, flags=1)])]),
                [_buf(0, copies=1)],
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["copy_index"], err.details["copies"], err.details["flags"]), (1, 1, 1))

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(1, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, flags=0xFF)])]),
                buffers2,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["copy_index"], 255)
        self.assertEqual(err.details["copies"], 2)

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(1, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, flags=256)])]),
                buffers2,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["flags"], 256)

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(1, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, flags=0)])]),
                [_buf(0, copies=0)],
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["copies"], err.details["buffer_slot"]), (0, 0))

        # pipe_depth > 0 requires copies >= pipe_depth for every written slot.
        pipe2_write = _loop(
            2,
            2,
            [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=64, flags=0)])],
        )
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(pipe2_write, [_buf(0, copies=1)], allow_pipelined=True),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["buffer_slot"], 0)
        self.assertEqual(err.details["copies"], 1)
        self.assertEqual(err.details["pipe_depth"], 2)

        # Read-only slots do not trigger the copies >= pipe_depth check, and the
        # copy-index bound is only checked when buffers are supplied.
        pipe2_read = _loop(
            2,
            2,
            [_stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.READ, offset=0, length=64, flags=0)])],
        )
        ps.validate_tile_loop(pipe2_read, [_buf(0, copies=1)], allow_pipelined=True)
        ps.validate_tile_loop(pipe2_read, None, allow_pipelined=True)

    def test_stage_lag_order_range_kind_and_engine_rules(self) -> None:
        buffers = [_buf(0, copies=2, size=256)]

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(2, 2, [_stage(ps.EngineId.TILE, 1), _stage(ps.EngineId.DMA2D, 0)]),
                buffers,
                allow_pipelined=True,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["stage"], err.details["lag"], err.details["previous_lag"]), (1, 0, 1))

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(2, 1, [_stage(ps.EngineId.TILE, 2)]),
                buffers,
                allow_pipelined=True,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["stage"], err.details["lag"], err.details["pipe_depth"]), (0, 2, 1))

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(2, 0, [_stage(ps.EngineId.TILE, 1)]), buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["stage"], err.details["lag"]), (0, 1))

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(2, 1, ()), buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["tile_count"], err.details["pipe_depth"]), (2, 1))

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(1, 5, [_stage(ps.EngineId.TILE, 0)]), buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["pipe_depth"], 5)

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(1, -1, [_stage(ps.EngineId.TILE, 0)]), buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["pipe_depth"], -1)

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(0, 0, [_stage(ps.EngineId.TILE, 0)]), buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["tile_count"], 0)

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(_loop(-1, 0, []), buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["tile_count"], "-1")

        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(
                _loop(1, 0, [_stage(7, 0)]),
                buffers,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual((err.details["stage"], err.details["engine_id"]), (0, 7))

        non_compute = _step(
            _loop(1, 0, [_stage(ps.EngineId.TILE, 0)]),
            kind=ps.StepKind.COPY_STRIDED,
        )
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(non_compute, buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["step_kind"], int(ps.StepKind.COPY_STRIDED))
        # An inactive tile_loop (all zero) is vacuously accepted on a non-compute step.
        ps.validate_tile_loop(_step(_loop(0, 0, ()), kind=ps.StepKind.COPY_STRIDED), buffers)

    def test_oversized_stage_access_counts_and_nonstage_flags_rejected(self) -> None:
        buffers = [_buf(0, copies=2, size=256)]
        too_many_stages = {
            "tile_count": 1,
            "pipe_depth": 0,
            "stages": [{"engine_id": int(ps.EngineId.DMA2D), "lag": 0} for _ in range(9)],
        }
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(too_many_stages, buffers),
            ps.LP_ERR_BAD_PLAN,
            reason="invalid_tile_loop_schema",
        )
        self.assertIn("LP_MAX_TILE_STAGES", str(err))

        too_many_accesses = {
            "tile_count": 1,
            "pipe_depth": 0,
            "stages": [
                {
                    "engine_id": int(ps.EngineId.TILE),
                    "lag": 0,
                    "access": [
                        {"buffer_slot": 0, "mode": 0, "flags": 0, "byte_offset": 0, "byte_len": 4}
                        for _ in range(33)
                    ],
                }
            ],
        }
        err = self.expect_plan_error(
            lambda: ps.validate_tile_loop(too_many_accesses, buffers),
            ps.LP_ERR_BAD_PLAN,
            reason="invalid_tile_loop_schema",
        )
        self.assertIn("LP_MAX_STAGE_ACCESS", str(err))

        # Non-stage step accesses must have flags == 0.
        flagged_step = _step(_loop(1, 0, ()), access=[_acc(0, ps.AccessMode.READ, flags=1)])
        err = self.expect_plan_error(
            lambda: ps.validate_access_conflicts([flagged_step], buffers),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["flags"], 1)
        self.assertEqual(err.details["owner"], "step[0]")
        self.assertIn("stage-only", str(err))


# Plan/Package-Level Tile-Loop and Template Validation --------------------------------------------

class TileLoopPlanAndPackageValidationTests(_PlanErrorAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        common = dict(tile_m=16, tile_n=16, tile_k=16, simd_k=8)
        cls.multi = mpr.build_synthetic_gemm_package(
            num_steps=1, m=32, n=32, k=16, **common
        )
        cls.two = mpr.build_synthetic_gemm_package(
            num_steps=2, m=2, n=8, k=8, independent=True, **common
        )
        cls.pipe1 = mpr.build_synthetic_gemm_package(
            num_steps=1, m=32, n=32, k=16, pipe_depth=1, **common
        )
        cls.pipe2 = mpr.build_synthetic_gemm_package(
            num_steps=1, m=32, n=32, k=16, pipe_depth=2, **common
        )
        cls.many = mpr.build_synthetic_gemm_package(
            num_steps=7, m=2, n=8, k=8, independent=True, **common
        )

    def test_active_tile_loop_requires_template_size_tile_count_times_64(self) -> None:
        plan = self.multi.parsed.plan
        header = self.multi.parsed.plan_header
        ps.validate_plan(plan, plan_header=header)
        step = self.multi.parsed.steps[0]
        self.assertEqual(step.tile_loop.tile_count, 4)
        self.assertEqual(step.template_size, 256)

        for changes, expected_size, expected_tiles in (
            ({"template_size": 128}, 128, 4),
            ({"template_size": 0}, 0, 4),
            ({"tile_count": 2}, 256, 2),
        ):
            with self.subTest(changes=changes):
                loop = step.tile_loop
                if "tile_count" in changes:
                    loop = replace(loop, tile_count=changes["tile_count"])
                changes_wo_count = {k: v for k, v in changes.items() if k != "tile_count"}
                bad_step = replace(step, tile_loop=loop, **changes_wo_count)
                bad_plan = replace(plan, steps=(bad_step,))
                err = self.expect_plan_error(
                    lambda: ps.validate_plan(bad_plan, plan_header=header),
                    ps.LP_ERR_BAD_PLAN,
                )
                self.assertEqual(err.details["step"], 0)
                self.assertEqual(err.details["tile_count"], expected_tiles)
                self.assertEqual(err.details["template_size"], expected_size)
                self.assertEqual(
                    err.details["expected_template_size"],
                    expected_tiles * int(ps.LP_HW_TILE_DESC_BYTES),
                )
                pkg = ps.build_v6_package(bad_plan)
                self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)

    def test_template_alignment_range_header_count_and_section_size_rules(self) -> None:
        plan = self.two.parsed.plan
        header = self.two.parsed.plan_header
        step0, step1 = self.two.parsed.steps
        self.assertEqual(len(self.two.parsed.templates), 128)
        self.assertEqual(header.template_count, 2)

        err = self.expect_plan_error(
            lambda: ps.validate_plan(
                replace(plan, steps=(replace(step0, template_offset=32, template_size=64), step1)),
                plan_header=header,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["template_offset"], 32)
        self.assertEqual(err.details["template_size"], 64)
        self.assertEqual(err.details["template_bytes"], 64)

        err = self.expect_plan_error(
            lambda: ps.validate_plan(
                replace(plan, steps=(replace(step0, template_offset=0, template_size=96), step1)),
                plan_header=header,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["template_size"], 96)

        err = self.expect_plan_error(
            lambda: ps.validate_plan(
                replace(plan, steps=(replace(step0, template_offset=64, template_size=128), step1)),
                plan_header=header,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["interval"], [64, 192])
        self.assertEqual(err.details["templates_bytes"], 128)

        err = self.expect_plan_error(
            lambda: ps.validate_plan(
                replace(
                    plan,
                    steps=(
                        replace(
                            step0,
                            template_size=int(ps.LP_MAX_TEMPLATE_BYTES) + 64,
                        ),
                        step1,
                    ),
                ),
                plan_header=header,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(
            err.details["template_size"], int(ps.LP_MAX_TEMPLATE_BYTES) + 64
        )

        # TEMPLATES section total bytes must be a multiple of 64.
        err = self.expect_plan_error(
            lambda: ps.validate_plan(
                plan,
                plan_header=header,
                templates=plan.templates + b"\x00",
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["templates_bytes"], 129)
        self.assertEqual(err.details["template_bytes"], 64)

        # PlanHeader.template_count must match len(TEMPLATES)//64.
        for bad_count in (header.template_count + 1, header.template_count - 1):
            with self.subTest(template_count=bad_count):
                bad_header = replace(header, template_count=bad_count)
                err = self.expect_plan_error(
                    lambda: ps.validate_plan(plan, plan_header=bad_header),
                    ps.LP_ERR_BAD_PLAN,
                )
                self.assertEqual(err.details["header_value"], bad_count)
                self.assertEqual(err.details["actual"], 2)
                self.assertEqual(err.details["templates_bytes"], 128)
                self.assertEqual(err.details["template_bytes"], 64)
                pkg = ps.build_v6_package(plan, plan_header=bad_header)
                self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)

    def test_stage_conflicts_and_nonstage_flags_at_plan_and_package_level(self) -> None:
        pipe1_plan = self.pipe1.parsed.plan
        pipe1_header = self.pipe1.parsed.plan_header
        step = self.pipe1.parsed.steps[0]
        buffers = self.pipe1.parsed.buffers

        # Same engine overlap -> stage_engine_conflict; schema error beats ABI gate.
        eng_loop = replace(
            step.tile_loop,
            stages=(
                step.tile_loop.stages[0],
                _stage(ps.EngineId.TILE, 1),
            ),
        )
        eng_plan = replace(pipe1_plan, steps=(replace(step, tile_loop=eng_loop),))
        err = self.expect_plan_error(
            lambda: ps.validate_plan(eng_plan, plan_header=pipe1_header),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_engine_conflict",
        )
        self.assertEqual(err.details["lags"], [0, 1])
        err = self.expect_plan_error(
            lambda: ps.validate_plan(eng_plan, plan_header=pipe1_header, allow_pipelined=True),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_engine_conflict",
        )
        self.assertEqual(err.details["stage_a"], 0)
        eng_pkg = ps.build_v6_package(eng_plan)
        self.expect_plan_error(
            lambda: ps.parse_v6_package(eng_pkg),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_engine_conflict",
        )
        self.expect_plan_error(
            lambda: ps.parse_v6_package(eng_pkg, allow_pipelined=True),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_engine_conflict",
        )

        # Distinct engines with overlapping same-copy write access -> stage_access_conflict.
        self.assertEqual(buffers[0].size, 512)
        acc_loop = replace(
            step.tile_loop,
            stages=(
                _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=32, flags=0)]),
                _stage(ps.EngineId.DMA2D, 1, [_acc(0, ps.AccessMode.RW, offset=16, length=32, flags=0)]),
            ),
        )
        acc_plan = replace(pipe1_plan, steps=(replace(step, tile_loop=acc_loop),))
        err = self.expect_plan_error(
            lambda: ps.validate_plan(acc_plan, plan_header=pipe1_header),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_access_conflict",
        )
        self.assertEqual(err.details["buffer_slot"], 0)
        self.assertEqual(err.details["copy_index"], 0)
        self.assertEqual(err.details["interval"], [16, 32])
        self.assertEqual(err.details["lags"], [0, 1])
        acc_pkg = ps.build_v6_package(acc_plan)
        self.expect_plan_error(
            lambda: ps.parse_v6_package(acc_pkg),
            ps.LP_ERR_BAD_PLAN,
            reason="stage_access_conflict",
        )

        # Non-stage step access flags must be zero (plan and direct conflict API).
        plan_multi = self.multi.parsed.plan
        multi_header = self.multi.parsed.plan_header
        mstep = self.multi.parsed.steps[0]
        flagged_step = replace(
            mstep,
            access=(replace(mstep.access[0], flags=1),) + mstep.access[1:],
        )
        flagged_plan = replace(plan_multi, steps=(flagged_step,))
        err = self.expect_plan_error(
            lambda: ps.validate_plan(flagged_plan, plan_header=multi_header),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["flags"], 1)
        self.assertEqual(err.details["owner"], "step[0]")
        err = self.expect_plan_error(
            lambda: ps.validate_access_conflicts(flagged_plan),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["flags"], 1)

    def test_stage_copy_count_and_copy_index_mismatch_at_plan_level(self) -> None:
        plan = self.pipe2.parsed.plan
        header = self.pipe2.parsed.plan_header
        step = self.pipe2.parsed.steps[0]
        buffers = self.pipe2.parsed.buffers

        # Written slot copies=1 < pipe_depth=2 -> BAD_PLAN even with capability allowed.
        written_slot = next(
            int(a.buffer_slot)
            for a in step.tile_loop.stages[0].access
            if int(a.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW))
        )
        self.assertEqual(buffers[written_slot].copies, 2)
        bad_buffers = list(buffers)
        bad_buffers[written_slot] = replace(bad_buffers[written_slot], copies=1)
        bad_plan = replace(plan, buffers=tuple(bad_buffers))
        for kwargs in ({}, {"allow_pipelined": True}):
            err = self.expect_plan_error(
                lambda kw=kwargs: ps.validate_plan(bad_plan, plan_header=header, **kw),
                ps.LP_ERR_BAD_PLAN,
            )
            self.assertEqual(err.details["buffer_slot"], written_slot)
            self.assertEqual(err.details["copies"], 1)
            self.assertEqual(err.details["pipe_depth"], 2)

        bad_pkg = ps.build_v6_package(bad_plan)
        err = self.expect_plan_error(
            lambda: ps.parse_v6_package(bad_pkg, allow_pipelined=True),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["buffer_slot"], written_slot)
        self.assertEqual(err.details["copies"], 1)

        # Stage access flags carry the low-byte copy index; copy_index=2 >= copies=2.
        stage0 = step.tile_loop.stages[0]
        bad_stage = replace(
            stage0,
            access=(replace(stage0.access[0], flags=2),) + stage0.access[1:],
        )
        bad_acc_plan = replace(
            plan,
            steps=(replace(step, tile_loop=replace(step.tile_loop, stages=(bad_stage,))),),
        )
        err = self.expect_plan_error(
            lambda: ps.validate_plan(bad_acc_plan, plan_header=header, allow_pipelined=True),
            ps.LP_ERR_BAD_PLAN,
        )
        self.assertEqual(err.details["copy_index"], 2)
        self.assertEqual(err.details["copies"], 2)
        self.assertEqual(err.details["flags"], 2)
        self.assertEqual(err.details["buffer_slot"], int(stage0.access[0].buffer_slot))

    def test_malformed_package_stage_reserved_counts_bounds_and_truncation(self) -> None:
        parsed = self.multi.parsed
        header = parsed.plan_header
        steps_off, _access_off, stage_off = _section_offsets(parsed)
        self.assertEqual(steps_off, 0)

        # Nonzero stage reserved fields -> deterministic BAD_PLAN.
        for field_name, field_off in (("reserved0", 2), ("reserved1", 12)):
            with self.subTest(stage_reserved=field_name):
                def mutate(payload: bytearray, _parsed: ps.ParsedPackage, off=field_off) -> None:
                    struct.pack_into("<H", payload, stage_off + off, 1)

                pkg = _mutated_steps_package(parsed, mutate)
                err = self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)
                self.assertEqual(err.details["stage"], 0)
                self.assertIn("tile stage reserved fields must be zero", str(err))

        # Nonzero tile_loop reserved fields -> deterministic BAD_PLAN.
        for field_name in ("reserved0", "reserved1"):
            with self.subTest(tile_loop_reserved=field_name):
                def mutate(
                    payload: bytearray,
                    _parsed: ps.ParsedPackage,
                    name=field_name,
                ) -> None:
                    if name == "reserved0":
                        pos = ps.LP_STEP_OFFSET_TILE_LOOP + ps.LP_TILE_LOOP_OFFSET_RESERVED0
                    else:
                        pos = ps.LP_STEP_OFFSET_TILE_LOOP + ps.LP_TILE_LOOP_OFFSET_RESERVED1
                    payload[pos] = 1

                pkg = _mutated_steps_package(parsed, mutate)
                err = self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)
                self.assertEqual(err.details["step"], 0)
                self.assertIn("tile_loop reserved fields must be zero", str(err))

        # Step tile_loop stage_count above LP_MAX_TILE_STAGES -> BAD_PLAN.
        def mutate_stage_count(payload: bytearray, _parsed: ps.ParsedPackage) -> None:
            pos = ps.LP_STEP_OFFSET_TILE_LOOP + ps.LP_TILE_LOOP_OFFSET_STAGE_COUNT
            struct.pack_into("<H", payload, pos, int(ps.LP_MAX_TILE_STAGES) + 1)

        pkg = _mutated_steps_package(parsed, mutate_stage_count)
        err = self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)
        self.assertEqual(err.details["step"], 0)
        self.assertEqual(err.details["count"], int(ps.LP_MAX_TILE_STAGES) + 1)

        # Step tile_loop stage_offset/stage_count outside the stage pool -> BAD_PLAN.
        def mutate_stage_range(payload: bytearray, _parsed: ps.ParsedPackage) -> None:
            pos = ps.LP_STEP_OFFSET_TILE_LOOP + ps.LP_TILE_LOOP_OFFSET_STAGE_OFFSET
            struct.pack_into("<HH", payload, pos, 1, 1)

        pkg = _mutated_steps_package(parsed, mutate_stage_range)
        err = self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)
        self.assertEqual(err.details["step"], 0)
        self.assertEqual((err.details["offset"], err.details["count"]), (1, 1))

        # Stage access range outside the access pool -> BAD_PLAN.
        def mutate_stage_access_range(payload: bytearray, _parsed: ps.ParsedPackage) -> None:
            struct.pack_into(
                "<II",
                payload,
                stage_off + 4,
                int(header.access_count),
                1,
            )

        pkg = _mutated_steps_package(parsed, mutate_stage_access_range)
        err = self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)
        self.assertEqual(err.details["stage"], 0)
        self.assertEqual(err.details["offset"], int(header.access_count))
        self.assertEqual(err.details["count"], 1)

        # Stage access_count above LP_MAX_STAGE_ACCESS (needs a larger access pool).
        many = self.many.parsed
        _s_off, _a_off, many_stage_off = _section_offsets(many)
        self.assertGreaterEqual(int(many.plan_header.access_count), int(ps.LP_MAX_STAGE_ACCESS) + 1)

        def mutate_stage_access_count(payload: bytearray, _parsed: ps.ParsedPackage) -> None:
            struct.pack_into(
                "<II",
                payload,
                many_stage_off + 4,
                0,
                int(ps.LP_MAX_STAGE_ACCESS) + 1,
            )

        pkg = _mutated_steps_package(many, mutate_stage_access_count)
        err = self.expect_plan_error(lambda: ps.parse_v6_package(pkg), ps.LP_ERR_BAD_PLAN)
        self.assertEqual(err.details["stage"], 0)
        self.assertEqual(err.details["count"], int(ps.LP_MAX_STAGE_ACCESS) + 1)
        self.assertIn("tile stage access count exceeds limit", str(err))

        # Truncated STEPS payload vs header counts -> deterministic BAD_PACKAGE.
        short_sections = dict(parsed.sections)
        short_sections[ps.SECTION_ID_STEPS] = parsed.sections[ps.SECTION_ID_STEPS][:-4]
        short_pkg = ps.build_v6_package(parsed.plan, sections=short_sections)
        err = self.expect_plan_error(lambda: ps.parse_v6_package(short_pkg), ps.LP_ERR_BAD_PACKAGE)
        self.assertIn("STEPS section size does not match counts", str(err))

        # Oversized header stage_count -> deterministic BAD_PACKAGE count limit.
        bad_header = replace(
            header,
            stage_count=int(ps.LP_MAX_STEPS) * int(ps.LP_MAX_TILE_STAGES) + 1,
        )
        bad_pkg = ps.build_v6_package(parsed.plan, plan_header=bad_header)
        err = self.expect_plan_error(lambda: ps.parse_v6_package(bad_pkg), ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(err.details["field"], "stage_count")
        self.assertEqual(
            err.details["limit"],
            int(ps.LP_MAX_STEPS) * int(ps.LP_MAX_TILE_STAGES),
        )

        # Truncated package image -> PKG_TRUNCATED.
        self.expect_plan_error(
            lambda: ps.parse_v6_package(self.multi.pkg_bytes[:-1]),
            ps.LP_ERR_PKG_TRUNCATED,
        )

    def test_active_loop_stage_template_binding_rejected_at_plan_and_package_level(self) -> None:
        parsed = self.multi.parsed
        header = parsed.plan_header
        step = parsed.steps[0]
        self.assertEqual(step.tile_loop.tile_count, 4)
        cases = (
            (
                "dma2d_only_stage",
                (_stage(ps.EngineId.DMA2D, 0),),
                [int(ps.EngineId.DMA2D)],
                [0],
            ),
            (
                "non_tile_stages_only",
                (
                    _stage(ps.EngineId.DMA2D, 0),
                    _stage(ps.EngineId.POINTWISE, 0),
                ),
                [int(ps.EngineId.DMA2D), int(ps.EngineId.POINTWISE)],
                [0, 0],
            ),
            (
                "active_empty_stages",
                (),
                [],
                [],
            ),
        )
        for label, stages, engine_ids, lags in cases:
            with self.subTest(case=label):
                bad_loop = replace(step.tile_loop, stages=stages)
                bad_plan = replace(parsed.plan, steps=(replace(step, tile_loop=bad_loop),))
                err = self.expect_plan_error(
                    lambda p=bad_plan: ps.validate_plan(p, plan_header=header),
                    ps.LP_ERR_BAD_PLAN,
                    reason="stage_template_binding",
                )
                self.assertEqual(err.details["expected_engine_id"], int(ps.EngineId.TILE))
                self.assertEqual(err.details["expected_lag"], 0)
                self.assertEqual(err.details["stage_count"], len(stages))
                self.assertEqual(err.details["tile_count"], 4)
                self.assertEqual(err.details["pipe_depth"], 0)
                if stages:
                    self.assertEqual(err.details["engine_ids"], engine_ids)
                    self.assertEqual(err.details["lags"], lags)
                pkg = ps.build_v6_package(bad_plan)
                for kwargs in ({}, {"allow_pipelined": True}):
                    perr = self.expect_plan_error(
                        lambda p=pkg, kw=kwargs: ps.parse_v6_package(p, **kw),
                        ps.LP_ERR_BAD_PLAN,
                        reason="stage_template_binding",
                    )
                    self.assertEqual(perr.details["stage_count"], len(stages))
                    self.assertEqual(perr.details["expected_engine_id"], int(ps.EngineId.TILE))
                    self.assertEqual(perr.details["expected_lag"], 0)

        # TILE stage at lag=1 with pipe_depth=1 is schema shape-valid (lag <= depth)
        # but lacks the required lag-0 TILE template binding and must be rejected
        # as BAD_PLAN before the ABI v3 capability gate.
        pipe1_parsed = self.pipe1.parsed
        pipe1_step = pipe1_parsed.steps[0]
        lag1_only_loop = replace(
            pipe1_step.tile_loop,
            stages=(replace(pipe1_step.tile_loop.stages[0], lag=1),),
        )
        bad_lag_plan = replace(
            pipe1_parsed.plan,
            steps=(replace(pipe1_step, tile_loop=lag1_only_loop),),
        )
        for kwargs in ({}, {"allow_pipelined": True}):
            err = self.expect_plan_error(
                lambda kw=kwargs: ps.validate_plan(
                    bad_lag_plan,
                    plan_header=pipe1_parsed.plan_header,
                    **kw,
                ),
                ps.LP_ERR_BAD_PLAN,
                reason="stage_template_binding",
            )
            self.assertEqual(
                (err.details["engine_ids"], err.details["lags"]),
                ([int(ps.EngineId.TILE)], [1]),
            )
        bad_lag_pkg = ps.build_v6_package(bad_lag_plan)
        for kwargs in ({}, {"allow_pipelined": True}):
            err = self.expect_plan_error(
                lambda kw=kwargs: ps.parse_v6_package(bad_lag_pkg, **kw),
                ps.LP_ERR_BAD_PLAN,
                reason="stage_template_binding",
            )
            self.assertEqual(
                (err.details["engine_ids"], err.details["lags"]),
                ([int(ps.EngineId.TILE)], [1]),
            )


# ABI v3 Capability Gate ---------------------------------------------------------------------------

class TileLoopAbiV3CapabilityGateTests(_PlanErrorAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        common = dict(tile_m=16, tile_n=16, tile_k=16, simd_k=8, num_steps=1, m=32, n=32, k=16)
        cls.packages = {
            depth: mpr.build_synthetic_gemm_package(pipe_depth=depth, **common)
            for depth in (0, 1, 2)
        }

    def test_schema_valid_pipe_depth_rejected_by_default_with_unsupported_op(self) -> None:
        for depth in (1, 2):
            with self.subTest(pipe_depth=depth):
                pkg = self.packages[depth]
                step = pkg.parsed.steps[0]
                self.assertEqual(step.tile_loop.pipe_depth, depth)
                fns = [
                    lambda s=step: ps.validate_tile_loop(s),
                    lambda s=step: ps.validate_tile_loop(s.tile_loop),
                    lambda p=pkg: ps.validate_plan(p.parsed),
                    lambda p=pkg: ps.parse_v6_package(p.pkg_bytes),
                    lambda p=pkg: mpr.load_v6_package(p.pkg_bytes),
                    lambda p=pkg: mpr.run_mock_plan(p.pkg_bytes, p.input_data),
                ]
                for fn in fns:
                    err = self.expect_plan_error(
                        fn,
                        ps.LP_ERR_UNSUPPORTED_OP,
                        reason="pipelined_tile_loop_unsupported_abi_v3",
                    )
                    self.assertEqual(err.details["pipe_depth"], depth)
                    self.assertEqual(err.details["tile_count"], 4)
                    self.assertIs(err.details["unsupported_op"], True)
                    self.assertIn("frozen HW ABI v3", str(err))
                # Unrelated capability bits do not bypass the gate.
                self.expect_plan_error(
                    lambda p=pkg: ps.validate_plan(p.parsed, abi_capabilities=1 << 1),
                    ps.LP_ERR_UNSUPPORTED_OP,
                    reason="pipelined_tile_loop_unsupported_abi_v3",
                )

    def test_allow_pipelined_and_capability_bit_accept_schema_valid_loops(self) -> None:
        cap = int(ps.PLAN_CAP_PIPELINED_TILE_LOOP)
        self.assertEqual(cap, 1)
        for depth in (1, 2):
            with self.subTest(pipe_depth=depth):
                pkg = self.packages[depth]
                step = pkg.parsed.steps[0]
                ps.validate_tile_loop(step, allow_pipelined=True)
                ps.validate_tile_loop(step, abi_capabilities=cap)
                ps.validate_plan(pkg.parsed, allow_pipelined=True)
                ps.validate_plan(pkg.parsed, abi_capabilities=cap)
                parsed_allow = ps.parse_v6_package(pkg.pkg_bytes, allow_pipelined=True)
                parsed_cap = ps.parse_v6_package(pkg.pkg_bytes, abi_capabilities=cap)
                self.assertEqual(parsed_allow.steps[0].tile_loop.pipe_depth, depth)
                self.assertEqual(parsed_cap.steps[0].tile_loop.pipe_depth, depth)
                loaded_allow = mpr.load_v6_package(pkg.pkg_bytes, allow_pipelined=True)
                loaded_cap = mpr.load_v6_package(pkg.pkg_bytes, abi_capabilities=cap)
                self.assertEqual(loaded_allow.steps[0].tile_loop.pipe_depth, depth)
                self.assertEqual(loaded_cap.steps[0].tile_loop.pipe_depth, depth)
                result = mpr.run_mock_plan(pkg.pkg_bytes, pkg.input_data, abi_capabilities=cap)
                self.assertIs(result.metadata["allow_pipelined"], True)
                self.assertIs(result.metadata["mock_only"], True)
                self.assertIs(result.metadata["hardware_overlap_measured"], False)

        # Negative capability mask is rejected by the capability helper (after schema).
        with self.assertRaises(ValueError):
            ps.validate_tile_loop(
                self.packages[1].parsed.steps[0],
                abi_capabilities=-1,
            )

    def test_schema_errors_take_precedence_over_capability_gate(self) -> None:
        # validate_tile_loop schema-first ordering.
        buffers = [_buf(0, copies=1, size=256)]
        eng_conflict = _loop(
            4,
            1,
            [_stage(ps.EngineId.TILE, 0), _stage(ps.EngineId.TILE, 1)],
        )
        for kwargs in ({}, {"allow_pipelined": True}):
            self.expect_plan_error(
                lambda kw=kwargs: ps.validate_tile_loop(eng_conflict, buffers, **kw),
                ps.LP_ERR_BAD_PLAN,
                reason="stage_engine_conflict",
            )
        acc_conflict = _loop(
            4,
            1,
            [
                _stage(ps.EngineId.TILE, 0, [_acc(0, ps.AccessMode.WRITE, offset=0, length=64)]),
                _stage(ps.EngineId.DMA2D, 1, [_acc(0, ps.AccessMode.RW, offset=0, length=64)]),
            ],
        )
        for kwargs in ({}, {"allow_pipelined": True}):
            self.expect_plan_error(
                lambda kw=kwargs: ps.validate_tile_loop(acc_conflict, buffers, **kw),
                ps.LP_ERR_BAD_PLAN,
                reason="stage_access_conflict",
            )

        # Plan/package-level schema errors with pipe_depth>0 also stay BAD_PLAN.
        pkg = self.packages[2]
        step = pkg.parsed.steps[0]
        bad_template_plan = replace(
            pkg.parsed.plan,
            steps=(replace(step, template_size=64),),
        )
        for kwargs in ({}, {"allow_pipelined": True}):
            self.expect_plan_error(
                lambda kw=kwargs: ps.validate_plan(
                    bad_template_plan,
                    plan_header=pkg.parsed.plan_header,
                    **kw,
                ),
                ps.LP_ERR_BAD_PLAN,
            )
        bad_template_pkg = ps.build_v6_package(bad_template_plan)
        for kwargs in ({}, {"allow_pipelined": True}):
            self.expect_plan_error(
                lambda kw=kwargs: ps.parse_v6_package(bad_template_pkg, **kw),
                ps.LP_ERR_BAD_PLAN,
            )

        written_slot = next(
            int(a.buffer_slot)
            for a in step.tile_loop.stages[0].access
            if int(a.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW))
        )
        bad_buffers = list(pkg.parsed.buffers)
        bad_buffers[written_slot] = replace(bad_buffers[written_slot], copies=1)
        bad_copy_plan = replace(pkg.parsed.plan, buffers=tuple(bad_buffers))
        self.expect_plan_error(
            lambda: ps.validate_plan(
                bad_copy_plan,
                plan_header=pkg.parsed.plan_header,
                allow_pipelined=True,
            ),
            ps.LP_ERR_BAD_PLAN,
        )
        bad_copy_pkg = ps.build_v6_package(bad_copy_plan)
        self.expect_plan_error(
            lambda: ps.parse_v6_package(bad_copy_pkg, allow_pipelined=True),
            ps.LP_ERR_BAD_PLAN,
        )

    def test_pipe_depth_zero_accepted_by_default(self) -> None:
        pkg = self.packages[0]
        step = pkg.parsed.steps[0]
        self.assertEqual(step.tile_loop.pipe_depth, 0)
        ps.validate_tile_loop(step)
        ps.validate_plan(pkg.parsed)
        parsed = ps.parse_v6_package(pkg.pkg_bytes)
        self.assertEqual(parsed.steps[0].tile_loop.pipe_depth, 0)
        loaded = mpr.load_v6_package(pkg.pkg_bytes)
        self.assertEqual(loaded.steps[0].tile_loop.pipe_depth, 0)
        result = mpr.run_mock_plan(pkg.pkg_bytes, pkg.input_data)
        self.assertIs(result.metadata["allow_pipelined"], False)
        self.assertEqual(result.step_stats[0]["pipe_depth"], 0)


# C Validator Parity Probe (Optional, Compiler-Gated) ----------------------------------------------

class _CTileLoop(ctypes.Structure):
    _fields_ = [
        ("tile_count", ctypes.c_uint32),
        ("pipe_depth", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("stage_offset", ctypes.c_uint16),
        ("stage_count", ctypes.c_uint16),
        ("reserved1", ctypes.c_uint16),
    ]


class _CStep(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("engine_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("payload_kind", ctypes.c_uint8),
        ("source_op_index", ctypes.c_uint16),
        ("name_ref", ctypes.c_uint16),
        ("waits_offset", ctypes.c_uint32),
        ("waits_count", ctypes.c_uint32),
        ("access_offset", ctypes.c_uint32),
        ("access_count", ctypes.c_uint32),
        ("payload_offset", ctypes.c_uint32),
        ("payload_size", ctypes.c_uint32),
        ("template_offset", ctypes.c_uint32),
        ("template_size", ctypes.c_uint32),
        ("tile_loop", _CTileLoop),
        ("reserved", ctypes.c_uint32),
    ]


class _CTileStage(ctypes.Structure):
    _fields_ = [
        ("engine_id", ctypes.c_uint8),
        ("lag", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint16),
        ("access_offset", ctypes.c_uint32),
        ("access_count", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
    ]


class _CAccess(ctypes.Structure):
    _fields_ = [
        ("buffer_slot", ctypes.c_uint16),
        ("mode", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("byte_offset", ctypes.c_uint32),
        ("byte_len", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _CBufferSlot(ctypes.Structure):
    _fields_ = [
        ("slot", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("owner_class", ctypes.c_uint8),
        ("copies", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint16),
        ("size", ctypes.c_uint64),
        ("alignment", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
    ]


class _CHwGeometry(ctypes.Structure):
    _fields_ = [
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bus_width", ctypes.c_uint32),
        ("onchip_arena_bytes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("hash", ctypes.c_uint64),
    ]


class _CValidationContext(ctypes.Structure):
    _fields_ = [
        ("hw_geometry", _CHwGeometry),
        ("available_features", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("onchip_bytes", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class TileLoopCValidatorParityTests(_PlanErrorAssertions, unittest.TestCase):
    _lib = None

    @classmethod
    def setUpClass(cls) -> None:
        if (
            ctypes.sizeof(_CTileLoop) != int(ps.LP_TILE_LOOP_BYTES)
            or ctypes.sizeof(_CStep) != int(ps.LP_STEP_BYTES)
            or ctypes.sizeof(_CTileStage) != int(ps.LP_TILE_STAGE_BYTES)
            or ctypes.sizeof(_CAccess) != int(ps.LP_ACCESS_BYTES)
            or ctypes.sizeof(_CBufferSlot) != int(ps.LP_BUFFER_SLOT_BYTES)
            or _CStep.tile_loop.offset != int(ps.LP_STEP_OFFSET_TILE_LOOP)
        ):
            raise AssertionError("ctypes wire structs do not match plan_schema constants.")
        env = get_tool_env()
        cc = None
        for candidate in (env.get("CC"), "gcc", "cc", "clang"):
            if not candidate:
                continue
            resolved = shutil.which(candidate, path=env.get("PATH"))
            if resolved:
                cc = resolved
                break
        if cc is None:
            raise unittest.SkipTest("No host C compiler available for C validator parity probe.")
        _ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        lib_path = _ARTIFACT_DIR / "liblitenpu_plan_validator_probe.so"
        include = _REPO_ROOT / "driver" / "include" / "internal"
        proc = subprocess.run(
            [
                cc,
                "-shared",
                "-fPIC",
                "-std=c99",
                "-I",
                str(include),
                *[str(src) for src in _validator_sources()],
                str(_REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
                "-o",
                str(lib_path),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"failed to compile litenpu_plan_validator*.c probe:\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        lib = ctypes.CDLL(str(lib_path))
        lib.lp_plan_validate_tile_loop.argtypes = [
            ctypes.POINTER(_CStep),
            ctypes.POINTER(_CTileStage),
            ctypes.c_uint32,
            ctypes.POINTER(_CAccess),
            ctypes.c_uint32,
            ctypes.POINTER(_CBufferSlot),
            ctypes.c_uint32,
        ]
        lib.lp_plan_validate_tile_loop.restype = ctypes.c_int
        lib.lp_plan_validate_v6_package_ctx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.lp_plan_validate_v6_package_ctx.restype = ctypes.c_int
        cls._lib = lib

    @staticmethod
    def _python_rc(step: ps.Step, buffers: list[ps.BufferSlot]) -> int:
        try:
            ps.validate_tile_loop(step, buffers)
        except ps.PlanValidationError as exc:
            return int(exc.code)
        return int(ps.LP_ERR_OK)

    def _c_rc(self, step: ps.Step, buffers: list[ps.BufferSlot]) -> int:
        loop = step.tile_loop
        c_accesses: list[_CAccess] = []
        c_stages: list[_CTileStage] = []
        for stage in loop.stages:
            access_offset = len(c_accesses)
            for access in stage.access:
                c_accesses.append(
                    _CAccess(
                        int(access.buffer_slot),
                        int(access.mode),
                        int(access.flags),
                        int(access.byte_offset),
                        int(access.byte_len),
                        int(access.reserved),
                    )
                )
            c_stages.append(
                _CTileStage(
                    int(stage.engine_id),
                    int(stage.lag),
                    0,
                    access_offset,
                    len(stage.access),
                    0,
                )
            )
        c_step = _CStep()
        c_step.kind = int(step.kind)
        c_step.engine_id = int(step.engine_id)
        c_step.tile_loop = _CTileLoop(
            int(loop.tile_count),
            int(loop.pipe_depth),
            0,
            0,
            len(loop.stages),
            0,
        )
        stage_count = len(c_stages)
        access_count = len(c_accesses)
        c_stage_arr = (_CTileStage * stage_count)(*c_stages) if stage_count else None
        c_access_arr = (_CAccess * access_count)(*c_accesses) if access_count else None
        c_buffers = [
            _CBufferSlot(
                int(b.slot),
                int(b.flags),
                int(b.owner_class),
                int(b.copies),
                int(b.reserved0),
                int(b.size),
                int(b.alignment),
                int(b.reserved1),
            )
            for b in buffers
        ]
        c_buf_arr = (_CBufferSlot * len(c_buffers))(*c_buffers) if c_buffers else None
        return int(
            self._lib.lp_plan_validate_tile_loop(
                ctypes.byref(c_step),
                c_stage_arr,
                stage_count,
                c_access_arr,
                access_count,
                c_buf_arr,
                len(c_buffers),
            )
        )

    @staticmethod
    def _python_package_rc(pkg_bytes: bytes) -> int:
        try:
            ps.parse_v6_package(pkg_bytes)
        except ps.PlanValidationError as exc:
            return int(exc.code)
        return int(ps.LP_ERR_OK)

    def _c_package_rc(self, pkg_bytes: bytes) -> int:
        buf = (ctypes.c_char * len(pkg_bytes)).from_buffer_copy(pkg_bytes)
        ctx = _CValidationContext()
        # Structural-only compatibility path (ignore geometry, no desc config gate).
        ctx.flags = 1 << 1
        return int(
            self._lib.lp_plan_validate_v6_package_ctx(
                ctypes.cast(buf, ctypes.c_void_p),
                len(pkg_bytes),
                ctypes.byref(ctx),
            )
        )

    def test_c_raw_package_parity_for_stage_template_binding(self) -> None:
        common = dict(
            num_steps=1,
            m=32,
            n=32,
            k=16,
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
        )
        serial = mpr.build_synthetic_gemm_package(pipe_depth=0, **common)
        step = serial.parsed.steps[0]
        parsed_pipe1 = mpr.build_synthetic_gemm_package(pipe_depth=1, **common)
        pipe1_step = parsed_pipe1.parsed.steps[0]

        bad_stage_pkg = ps.build_v6_package(
            replace(
                serial.parsed.plan,
                steps=(
                    replace(
                        step,
                        tile_loop=replace(
                            step.tile_loop,
                            stages=(_stage(ps.EngineId.DMA2D, 0),),
                        ),
                    ),
                ),
            )
        )
        empty_stage_pkg = ps.build_v6_package(
            replace(
                serial.parsed.plan,
                steps=(replace(step, tile_loop=replace(step.tile_loop, stages=())),),
            )
        )
        lag1_only_pkg = ps.build_v6_package(
            replace(
                parsed_pipe1.parsed.plan,
                steps=(
                    replace(
                        pipe1_step,
                        tile_loop=replace(
                            pipe1_step.tile_loop,
                            stages=(
                                replace(pipe1_step.tile_loop.stages[0], lag=1),
                            ),
                        ),
                    ),
                ),
            )
        )
        future_stage = mpr.build_synthetic_gemm_package(
            pipe_depth=1,
            stage_specs=(
                (int(ps.EngineId.TILE), 0),
                (int(ps.EngineId.DMA2D), 1),
            ),
            **common,
        )

        cases = (
            ("valid_serial_package", serial.pkg_bytes, int(ps.LP_ERR_OK)),
            ("dma2d_only_package", bad_stage_pkg, int(ps.LP_ERR_BAD_PLAN)),
            ("active_empty_stage_package", empty_stage_pkg, int(ps.LP_ERR_BAD_PLAN)),
            ("tile_lag1_without_lag0_package", lag1_only_pkg, int(ps.LP_ERR_BAD_PLAN)),
            (
                "tile_lag0_plus_future_non_tile_package",
                future_stage.pkg_bytes,
                int(ps.LP_ERR_UNSUPPORTED_OP),
            ),
        )
        for label, pkg_bytes, expected in cases:
            with self.subTest(case=label):
                py_rc = self._python_package_rc(pkg_bytes)
                c_rc = self._c_package_rc(pkg_bytes)
                self.assertEqual(py_rc, expected, f"python package rc for {label}")
                self.assertEqual(c_rc, expected, f"C package rc for {label}")
                self.assertEqual(c_rc, py_rc, f"C/Python package parity for {label}")

    def test_c_python_parity_for_schema_and_abi_v3_gate(self) -> None:
        buffers = [_buf(0, copies=2, size=256)]
        cases = [
            (
                "serial_pipe0_valid",
                _step(_loop(2, 0, [_stage(ps.EngineId.TILE, 0)])),
                buffers,
                int(ps.LP_ERR_OK),
            ),
            (
                "schema_valid_pipe1_rejected_abi_v3",
                _step(_loop(2, 1, [_stage(ps.EngineId.TILE, 0)])),
                [_buf(0, copies=1, size=256)],
                int(ps.LP_ERR_UNSUPPORTED_OP),
            ),
            (
                "schema_valid_pipe2_rejected_abi_v3",
                _step(_loop(2, 2, [_stage(ps.EngineId.TILE, 0)])),
                [_buf(0, copies=2, size=256)],
                int(ps.LP_ERR_UNSUPPORTED_OP),
            ),
            (
                "engine_conflict_pipe1_schema_first",
                _step(_loop(4, 1, [_stage(ps.EngineId.TILE, 0), _stage(ps.EngineId.TILE, 1)])),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "access_conflict_pipe1_schema_first",
                _step(
                    _loop(
                        4,
                        1,
                        [
                            _stage(
                                ps.EngineId.TILE,
                                0,
                                [_acc(0, ps.AccessMode.WRITE, offset=0, length=64)],
                            ),
                            _stage(
                                ps.EngineId.DMA2D,
                                1,
                                [_acc(0, ps.AccessMode.RW, offset=32, length=64)],
                            ),
                        ],
                    )
                ),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "copy_index_out_of_range",
                _step(
                    _loop(1, 0, [_stage(ps.EngineId.TILE, 0, [_acc(0, flags=2)])]),
                ),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "written_copies_lt_pipe_depth",
                _step(
                    _loop(
                        2,
                        2,
                        [
                            _stage(
                                ps.EngineId.TILE,
                                0,
                                [_acc(0, ps.AccessMode.WRITE, offset=0, length=64)],
                            )
                        ],
                    )
                ),
                [_buf(0, copies=1, size=256)],
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "non_compute_step_active_loop",
                _step(
                    _loop(1, 0, [_stage(ps.EngineId.TILE, 0)]),
                    kind=ps.StepKind.COPY_STRIDED,
                ),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "dma2d_only_stage_rejected_stage_template_binding",
                _step(_loop(4, 0, [_stage(ps.EngineId.DMA2D, 0)])),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "active_empty_stages_pipe0_rejected",
                _step(_loop(1, 0, ())),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "active_empty_stages_pipe1_rejected_schema_first",
                _step(_loop(2, 1, ())),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "non_tile_stages_pipe1_rejected_schema_first",
                _step(
                    _loop(
                        4,
                        1,
                        [
                            _stage(ps.EngineId.DMA2D, 0),
                            _stage(ps.EngineId.POINTWISE, 1),
                        ],
                    )
                ),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "tile_lag1_without_lag0_pipe1_rejected_schema_first",
                _step(_loop(4, 1, [_stage(ps.EngineId.TILE, 1)])),
                buffers,
                int(ps.LP_ERR_BAD_PLAN),
            ),
            (
                "tile_lag0_plus_future_non_tile_pipe1_schema_valid_abi_gate",
                _step(
                    _loop(
                        4,
                        1,
                        [
                            _stage(ps.EngineId.TILE, 0),
                            _stage(ps.EngineId.DMA2D, 1),
                        ],
                    )
                ),
                buffers,
                int(ps.LP_ERR_UNSUPPORTED_OP),
            ),
        ]
        for label, step, bufs, expected in cases:
            with self.subTest(case=label):
                py_rc = self._python_rc(step, bufs)
                c_rc = self._c_rc(step, bufs)
                self.assertEqual(py_rc, expected, f"python rc for {label}")
                self.assertEqual(c_rc, expected, f"C rc for {label}")
                self.assertEqual(c_rc, py_rc, f"C/Python parity for {label}")


# Mock-Only Stage Replay / Pipe Depth Numeric Equality --------------------------------------------

class MockOnlyTileStageReplayTests(unittest.TestCase):
    """Host mock/schema-only replay checks; not hardware pipelining or overlap evidence.

    All `pipe_depth`/stage execution below is deterministic Python stage/wave replay
    using the mechanical mock runtime.  Output equality across `{0,1,2}` is numeric
    schema/replay regression evidence only, not hardware overlap or performance data.
    """

    @classmethod
    def setUpClass(cls) -> None:
        common = dict(tile_m=16, tile_n=16, tile_k=16, simd_k=8)
        cls.chain = mpr.build_synthetic_gemm_package(
            num_steps=2, m=2, n=8, k=8, independent=False, **common
        )
        cls.independent = mpr.build_synthetic_gemm_package(
            num_steps=2, m=2, n=8, k=8, independent=True, **common
        )
        cls.multi_base = mpr.build_synthetic_gemm_package(
            num_steps=1, m=32, n=32, k=16, **common
        )

    def _assert_mock_metadata_labels(self, metadata: dict, *, allow_pipelined: bool) -> None:
        self.assertIs(metadata["mock_only"], True)
        self.assertIs(metadata["hardware_overlap_measured"], False)
        self.assertIs(metadata["allow_pipelined"], bool(allow_pipelined))
        self.assertEqual(
            metadata["dispatch_semantics"],
            "deterministic_mock_wave_replay_not_hardware_overlap",
        )
        self.assertEqual(
            metadata["tile_loop_semantics"],
            "deterministic_mock_stage_replay_not_hardware_pipelining",
        )
        self.assertIn("overlap_potential_ratio", metadata)
        self.assertEqual(metadata["overlap_ratio"], metadata["overlap_potential_ratio"])

    def test_pipe_depths_0_1_2_mock_only_numeric_equality_with_set_tile_pipe_depth(self) -> None:
        outputs: dict[int, bytes] = {}
        step_events: list[tuple[tuple[int, int], ...]] = []
        for depth in (0, 1, 2):
            with self.subTest(pipe_depth=depth):
                pkg = (
                    self.chain.pkg_bytes
                    if depth == 0
                    else mpr.set_tile_pipe_depth(self.chain.pkg_bytes, depth)
                )
                if depth > 0:
                    # Default load rejects pipelined schema on frozen ABI v3.
                    with self.assertRaises(ps.PlanValidationError) as ctx:
                        mpr.load_v6_package(pkg)
                    self.assertEqual(ctx.exception.code, int(ps.LP_ERR_UNSUPPORTED_OP))
                result = mpr.run_mock_plan(pkg, self.chain.input_data, allow_pipelined=True)
                self._assert_mock_metadata_labels(result.metadata, allow_pipelined=True)
                self.assertEqual(result.parsed.plan_header.max_pipe_depth, depth)
                self.assertEqual(
                    [(int(s["pipe_depth"]), int(s["stage_events"]), int(s["tile_executions"]))
                     for s in result.step_stats],
                    [(depth, 1, 1), (depth, 1, 1)],
                )
                self.assertEqual(result.metadata["stage_events"], 2)
                self.assertEqual(result.metadata["tile_executions"], 2)
                outputs[depth] = result.output_bytes
                step_events.append(
                    tuple(
                        (int(s["step_index"]), int(s["stage_events"]))
                        for s in result.step_stats
                    )
                )
                # Deterministic repeated mock replay yields identical bytes.
                repeat = mpr.run_mock_plan(pkg, self.chain.input_data, allow_pipelined=True)
                self.assertEqual(repeat.output_bytes, result.output_bytes)
                self.assertEqual(repeat.step_stats, result.step_stats)

        self.assertEqual(len(set(outputs.values())), 1)
        self.assertEqual(len(set(step_events)), 1)

        # Serial pipe_depth=0 default execution also matches and is labeled unmodified.
        default_result = mpr.run_mock_plan(self.chain.pkg_bytes, self.chain.input_data)
        self._assert_mock_metadata_labels(default_result.metadata, allow_pipelined=False)
        self.assertEqual(default_result.output_bytes, outputs[0])

        # Static overlap potential is a dependency diagnostic, not measured overlap.
        self.assertEqual(default_result.metadata["overlap_potential_ratio"], 0.0)
        indep_result = mpr.run_mock_plan(self.independent.pkg_bytes, self.independent.input_data)
        self._assert_mock_metadata_labels(indep_result.metadata, allow_pipelined=False)
        self.assertEqual(indep_result.metadata["overlap_potential_ratio"], 1.0)

    def test_multi_stage_tile_dma2d_mock_noop_replay_matches_serial_output(self) -> None:
        serial = mpr.run_mock_plan(self.multi_base.pkg_bytes, self.multi_base.input_data)
        self._assert_mock_metadata_labels(serial.metadata, allow_pipelined=False)
        self.assertEqual(serial.step_stats[0]["tile_count"], 4)
        self.assertEqual(serial.step_stats[0]["pipe_depth"], 0)
        self.assertEqual(serial.step_stats[0]["stages"], [[0, 0]])
        self.assertEqual(serial.step_stats[0]["stage_events"], 4)
        self.assertEqual(serial.step_stats[0]["tile_executions"], 4)
        self.assertEqual(serial.step_stats[0]["non_tile_stage_events"], 0)
        self.assertEqual(serial.step_stats[0]["executed_tile_indices"], [0, 1, 2, 3])

        staged_specs = [
            ("tile_dma2d_lag1", 1, ((0, 0), (1, 1)), 8, 4),
            ("tile_dma2d_pointwise_lag2", 2, ((0, 0), (1, 1), (3, 2)), 12, 8),
        ]
        for label, depth, specs, expected_events, expected_non_tile in staged_specs:
            with self.subTest(case=label):
                staged = mpr.build_synthetic_gemm_package(
                    num_steps=1,
                    m=32,
                    n=32,
                    k=16,
                    tile_m=16,
                    tile_n=16,
                    tile_k=16,
                    simd_k=8,
                    pipe_depth=depth,
                    stage_specs=specs,
                )
                self.assertEqual(specs[0], (int(ps.EngineId.TILE), 0))
                # Valid TILE lag-0 plus future/simulator-only non-TILE stages is
                # schema-accepted only under explicit allow_pipelined; it is not a
                # hardware execution path.
                parsed_allow = ps.parse_v6_package(
                    staged.pkg_bytes,
                    allow_pipelined=True,
                )
                self.assertEqual(
                    tuple(
                        (int(s.engine_id), int(s.lag))
                        for s in parsed_allow.steps[0].tile_loop.stages
                    ),
                    specs,
                )
                with self.assertRaises(ps.PlanValidationError) as ctx:
                    mpr.load_v6_package(staged.pkg_bytes)
                self.assertEqual(ctx.exception.code, int(ps.LP_ERR_UNSUPPORTED_OP))
                result = mpr.run_mock_plan(
                    staged.pkg_bytes,
                    staged.input_data,
                    allow_pipelined=True,
                )
                self._assert_mock_metadata_labels(result.metadata, allow_pipelined=True)
                self.assertEqual(result.output_bytes, serial.output_bytes)
                stats = result.step_stats[0]
                self.assertEqual(stats["tile_count"], 4)
                self.assertEqual(stats["pipe_depth"], depth)
                self.assertEqual(stats["stages"], [[int(e), int(lag)] for e, lag in specs])
                self.assertEqual(stats["stage_events"], expected_events)
                self.assertEqual(stats["tile_executions"], 4)
                self.assertEqual(stats["non_tile_stage_events"], expected_non_tile)
                self.assertEqual(stats["executed_tile_indices"], [0, 1, 2, 3])
                self.assertEqual(stats["unique_tiles_executed"], 4)

    def test_stage_event_rotation_is_deterministic_mock_schedule_only(self) -> None:
        # Pure Python deterministic stage-rotation schedule check (mock simulator only).
        events = mpr.tile_stage_events(
            tile_count=2,
            stages=((int(ps.EngineId.TILE), 0), (int(ps.EngineId.DMA2D), 1)),
        )
        expected = (
            (0, 0, int(ps.EngineId.TILE), 0),
            (1, 0, int(ps.EngineId.TILE), 1),
            (1, 1, int(ps.EngineId.DMA2D), 0),
            (2, 1, int(ps.EngineId.DMA2D), 1),
        )
        self.assertEqual(events, expected)
        self.assertEqual(
            events,
            mpr.tile_stage_events(
                tile_count=2,
                stages=((int(ps.EngineId.TILE), 0), (int(ps.EngineId.DMA2D), 1)),
            ),
        )

    def test_synthetic_packages_use_real_64b_hw_tile_desc_templates(self) -> None:
        for label, pkg in (
            ("chain", self.chain),
            ("independent", self.independent),
            ("multi_base", self.multi_base),
        ):
            with self.subTest(package=label):
                parsed = pkg.parsed
                templates = parsed.templates
                self.assertEqual(len(templates) % int(pp.HW_TILE_DESC_BYTES), 0)
                self.assertEqual(
                    int(parsed.plan_header.template_count) * int(pp.HW_TILE_DESC_BYTES),
                    len(templates),
                )
                self.assertEqual(len(templates) // int(pp.HW_TILE_DESC_BYTES), parsed.plan_header.template_count)
                self.assertEqual(mpr.inspect_op_set_base_templates(templates), ())
                for idx in range(len(templates) // int(pp.HW_TILE_DESC_BYTES)):
                    desc = pp.unpack_hw_tile_desc(
                        templates[
                            idx * int(pp.HW_TILE_DESC_BYTES):
                            (idx + 1) * int(pp.HW_TILE_DESC_BYTES)
                        ]
                    )
                    opcode = (
                        int(desc.addr_space_cfg) >> int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)
                    ) & int(ps.LP_HW_TILE_DESC_OPCODE_MASK)
                    self.assertEqual(opcode, int(DescOpcode.TILE))


if __name__ == "__main__":
    unittest.main()
