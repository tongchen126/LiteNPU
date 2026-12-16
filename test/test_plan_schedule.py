#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A execution-plan schedule static validation and mock-only equivalence tests.

Scope and honesty boundary
--------------------------
This file is a **static-schema + mock-simulator-only** test suite for the
Phase 3A R1 schedule semantics.  It is explicitly **NOT hardware overlap
evidence**:

* ``engine_id`` is execution-resource classification metadata only; it does
  not create hardware queues, wait bits, barriers, or concurrent dispatch.
* ``waits_on`` / ``access[]`` are static safety/order metadata validated by
  conflict closure; frozen ABI v3 execution semantics are declared-array-order
  serial on one in-order ring/engine.
* Mock sequential equivalence checks (``waves`` vs ``force_serial``, chained or
  independent synthetic GEMM packages, tile stage replay) are simulator-only
  determinism/ordering tests.  No wave/force_serial hardware concurrency claim,
  no hardware overlap claim, and no hardware pipelining claim is made here.
  The mock runtime metadata must explicitly report ``mock_only=True`` and
  ``hardware_overlap_measured=False``.
* ``overlap_potential_ratio`` is a static plan-structure diagnostic, not a hard
  performance gate and not a measurement of achieved hardware overlap.
* ``tile_loop.pipe_depth > 0`` is schema-valid but deterministically rejected
  with ``LITENPU_ERR_UNSUPPORTED_OP`` on frozen HW ABI v3 unless the schema/
  mock-only capability opt-in is passed.  Deeper tile-pipeline coverage lives
  in ``test/test_tile_pipeline.py`` and is intentionally not duplicated here.
"""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from litenpu.common import DType
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from test.harness.mock_plan_runtime import (
    MockPlanRuntime,
    build_synthetic_gemm_package,
    load_v6_package,
    run_mock_plan,
)

EXPLICIT_DEPS = int(ps.STEP_FLAG_EXPLICIT_DEPS)
READ = int(ps.AccessMode.READ)
WRITE = int(ps.AccessMode.WRITE)
RW = int(ps.AccessMode.RW)


# Helpers ------------------------------------------------------------------------------------------

def _small_gemm_kwargs(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "m": 2,
        "n": 4,
        "k": 4,
        "tile_m": 4,
        "tile_n": 4,
        "tile_k": 4,
        "simd_k": 4,
    }
    kwargs.update(overrides)
    return kwargs


def _buffers(owners=None) -> tuple[ps.BufferSlot, ...]:
    if owners is None:
        owners = (
            ps.BufferOwner.INPUT,
            ps.BufferOwner.OUTPUT,
            ps.BufferOwner.ARENA,
        )
    return tuple(
        ps.BufferSlot(
            slot=idx,
            flags=0,
            owner_class=int(owner),
            copies=1,
            size=256,
            alignment=64,
        )
        for idx, owner in enumerate(owners)
    )


def _acc(
    slot: int = 0,
    mode: int = READ,
    *,
    offset: int = 0,
    length: int = 16,
) -> ps.Access:
    return ps.Access(
        buffer_slot=int(slot),
        mode=int(mode),
        flags=0,
        byte_offset=int(offset),
        byte_len=int(length),
        reserved=0,
    )


def _step(
    *,
    waits_on=(),
    access=(),
    flags: int = EXPLICIT_DEPS,
    kind: int = int(ps.StepKind.SYNC_RANGE),
    engine_id: int = int(ps.EngineId.SYNC),
    source_op_index: int = 0,
) -> ps.Step:
    return ps.Step(
        kind=int(kind),
        engine_id=int(engine_id),
        flags=int(flags),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(source_op_index),
        waits_on=tuple(waits_on),
        access=tuple(access),
    )


def _minimal_plan(steps, buffers=None) -> ps.Plan:
    return ps.Plan(
        tensors=(),
        steps=tuple(steps),
        buffers=_buffers() if buffers is None else buffers,
    )


def _capture_error(test: unittest.TestCase, fn):
    with test.assertRaises(ps.PlanValidationError) as cm:
        fn()
    exc = cm.exception
    return (int(exc.code), str(exc.message), dict(exc.details))


def _assert_deterministic_error(
    test: unittest.TestCase,
    fn,
    *,
    expected_code: int = ps.LP_ERR_BAD_PLAN,
    details_subset=None,
):
    first = _capture_error(test, fn)
    second = _capture_error(test, fn)
    test.assertEqual(first, second, "validation error must be deterministic across repeats")
    test.assertEqual(first[0], int(expected_code), first[1])
    if details_subset:
        for key, value in details_subset.items():
            test.assertEqual(
                first[2].get(key),
                value,
                f"unexpected details[{key!r}] in {first[2]!r}",
            )
    return first


def _gemm_fixture():
    input_arr = np.array(
        [[-3, 1, 2, -1], [2, -2, 0, 4]],
        dtype=np.int8,
    )
    weights = (
        np.array(
            [[1, 0, -1, 2], [0, 1, 2, -1], [-2, 1, 0, 1], [1, -1, 1, 0]],
            dtype=np.int8,
        ),
        np.array(
            [[0, 2, -1, 1], [1, 0, 1, -2], [-1, 1, 0, 2], [2, -1, 1, 0]],
            dtype=np.int8,
        ),
    )

    def _records(effs, wzps):
        return tuple(
            pp.EpilogueRecord(
                effective_bias=int(eff),
                mult=1 << 30,
                rshift=30,
                w_zp=int(wzp),
                flags=0,
                reserved=0,
            )
            for eff, wzp in zip(effs, wzps)
        )

    epilogues = (
        _records([0, 1, -1, 2], [0, 0, 0, 0]),
        _records([1, -2, 0, 1], [1, -1, 0, 2]),
    )
    return input_arr, weights, epilogues


def _wrap_i32(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.int64)
    return (((v + 0x80000000) & 0xFFFFFFFF) - 0x80000000).astype(np.int64)


def _to_signed(arr: np.ndarray, dtype_code: int) -> np.ndarray:
    raw = np.ascontiguousarray(arr)
    if int(dtype_code) == int(DType.UINT8):
        return raw.astype(np.int64) - 128
    return raw.view(np.int8).astype(np.int64)


def _reference_gemm(
    x: np.ndarray,
    weights: np.ndarray,
    records,
    *,
    in_dtype: int,
    w_dtype: int,
    out_dtype: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> np.ndarray:
    """Independent direct reference for the frozen R1 requantization contract."""
    x_s = _to_signed(x, in_dtype)
    w_s = _to_signed(weights, w_dtype)
    acc = _wrap_i32(x_s @ w_s.T)
    w_zp = np.asarray([int(r.w_zp) for r in records], dtype=np.int64)
    if np.any(w_zp != 0):
        row_sum = _wrap_i32(x_s.sum(axis=1))
        acc = _wrap_i32(acc - row_sum[:, None] * w_zp[None, :])
    scaled = np.empty_like(acc, dtype=np.int64)
    for col in range(acc.shape[1]):
        rec = records[col]
        prod = (acc[:, col] + int(rec.effective_bias)) * int(rec.mult)
        rshift = int(rec.rshift)
        nudge = (1 << (rshift - 1)) if rshift > 0 else 0
        scaled[:, col] = ((prod + nudge) >> rshift) + int(out_zp)
    clamped = np.clip(scaled, int(clamp_min), int(clamp_max))
    np_out = np.int8 if int(out_dtype) == int(DType.INT8) else np.uint8
    return clamped.astype(np_out)


# 1. Static waits_on validation --------------------------------------------------------------------

class WaitsStaticValidationTests(unittest.TestCase):
    def test_prior_waits_accepted_and_roundtripped(self) -> None:
        steps = (
            _step(source_op_index=0, access=(_acc(0, READ),)),
            _step(source_op_index=1, waits_on=(0,), access=(_acc(1, WRITE),)),
            _step(source_op_index=2, waits_on=(0, 1), access=(_acc(2, WRITE),)),
        )
        plan = _minimal_plan(steps)
        ps.validate_plan(plan)
        self.assertEqual(
            ps.effective_step_dependencies(steps),
            ((), (0,), (0, 1)),
        )
        parsed = ps.parse_v6_package(ps.build_v6_package(plan))
        ps.validate_waits(parsed.steps)
        self.assertEqual(tuple(s.waits_on for s in parsed.steps), ((), (0,), (0, 1)))

    def test_self_forward_cycle_and_out_of_range_waits_rejected_bad_plan(self) -> None:
        cases = (
            (
                "self",
                (_step(waits_on=(0,)),),
                {"step": 0, "wait": 0},
            ),
            (
                "forward",
                (_step(waits_on=(1,)), _step()),
                {"step": 0, "wait": 1},
            ),
            (
                "cycle_attempt",
                (
                    _step(waits_on=(2,)),
                    _step(waits_on=(0,)),
                    _step(waits_on=(1,)),
                ),
                {"step": 0, "wait": 2},
            ),
            (
                "out_of_range",
                (_step(), _step(waits_on=(2,))),
                {"step": 1, "wait": 2},
            ),
        )
        for label, steps, details in cases:
            with self.subTest(case=label):
                _assert_deterministic_error(
                    self,
                    lambda steps=steps: ps.validate_waits(steps),
                    expected_code=ps.LP_ERR_BAD_PLAN,
                    details_subset=details,
                )
                plan = _minimal_plan(steps)
                pkg = ps.build_v6_package(plan)
                _assert_deterministic_error(
                    self,
                    lambda pkg=pkg: ps.parse_v6_package(pkg),
                    expected_code=ps.LP_ERR_BAD_PLAN,
                    details_subset=details,
                )

    def test_invalid_wait_entries_and_reserved_step_flags_rejected(self) -> None:
        invalid_mappings = (
            ("string", {"flags": EXPLICIT_DEPS, "waits_on": ("0",)}, "'0'"),
            ("bool", {"flags": EXPLICIT_DEPS, "waits_on": (True,)}, "True"),
            ("float", {"flags": EXPLICIT_DEPS, "waits_on": (1.0,)}, "1.0"),
            ("negative", {"flags": EXPLICIT_DEPS, "waits_on": (-1,)}, -1),
        )
        for label, first_step, expected_wait in invalid_mappings:
            with self.subTest(case=label):
                steps = (first_step, {"flags": EXPLICIT_DEPS, "waits_on": ()})
                _assert_deterministic_error(
                    self,
                    lambda steps=steps: ps.validate_waits(steps),
                    details_subset={"step": 0, "wait": expected_wait},
                )
        _assert_deterministic_error(
            self,
            lambda: ps.validate_waits(({"flags": 2},)),
            details_subset={
                "step": 0,
                "flags": 2,
                "reserved_mask": ps.LP_STEP_FLAGS_RESERVED_MASK,
            },
        )

    def test_missing_waits_field_defaults_empty_and_flag_controls_implicit_serial(self) -> None:
        # Actual validator semantics: the waits_on field is optional; absent or
        # empty waits is authoritative empty under EXPLICIT_DEPS and defaults to
        # the previous-step serial dependency when EXPLICIT_DEPS is clear.
        explicit_steps = ({"flags": EXPLICIT_DEPS}, {"flags": EXPLICIT_DEPS})
        self.assertEqual(
            ps.effective_step_dependencies(explicit_steps),
            ((), ()),
        )
        implicit_steps = ({"flags": 0}, {"flags": 0, "access": (_acc(0, WRITE),)})
        self.assertEqual(
            ps.effective_step_dependencies(implicit_steps),
            ((), (0,)),
        )
        ps.validate_access_conflicts(implicit_steps)
        plan = _minimal_plan(
            (
                _step(access=(_acc(0, READ),), flags=0),
                _step(access=(_acc(0, WRITE),), flags=0),
            )
        )
        ps.validate_plan(plan)

    def test_duplicate_prior_waits_accepted_and_preserved_exactly(self) -> None:
        # Actual validator semantics: there is no uniqueness/dedup rule for
        # waits_on entries; duplicate prior indices are accepted and preserved.
        steps = (
            _step(access=(_acc(0, READ),)),
            _step(waits_on=(0, 0), access=(_acc(0, WRITE),)),
        )
        ps.validate_waits(steps)
        ps.validate_access_conflicts(steps)
        self.assertEqual(ps.effective_step_dependencies(steps), ((), (0, 0)))
        plan = _minimal_plan(steps)
        ps.validate_plan(plan)
        parsed = ps.parse_v6_package(ps.build_v6_package(plan))
        self.assertEqual(tuple(s.waits_on for s in parsed.steps), ((), (0, 0)))


# 2. Access conflict closure -----------------------------------------------------------------------

class AccessConflictClosureTests(unittest.TestCase):
    def test_raw_war_waw_hazards_accepted_when_waits_cover_true_hazards(self) -> None:
        hazards = (
            ("RAW", READ, WRITE),
            ("WAR", WRITE, READ),
            ("WAW", WRITE, WRITE),
            ("RW_READ", RW, READ),
            ("RW_RW", RW, RW),
            ("WRITE_RW", WRITE, RW),
        )
        for label, mode_a, mode_b in hazards:
            with self.subTest(hazard=label):
                steps = (
                    _step(access=(_acc(0, mode_a),)),
                    _step(waits_on=(0,), access=(_acc(0, mode_b),)),
                )
                ps.validate_waits(steps)
                ps.validate_access_conflicts(steps)
                plan = _minimal_plan(steps)
                ps.validate_plan(plan)
                parsed = ps.parse_v6_package(ps.build_v6_package(plan))
                self.assertEqual(tuple(s.waits_on for s in parsed.steps), ((), (0,)))

    def test_transitive_closure_covers_indirect_hazard(self) -> None:
        steps = (
            _step(access=(_acc(0, WRITE),)),
            _step(waits_on=(0,), access=(_acc(1, WRITE),)),
            _step(waits_on=(1,), access=(_acc(0, READ),)),
        )
        ps.validate_waits(steps)
        closure = ps.effective_dependency_closure(steps)
        self.assertEqual(closure, (frozenset(), frozenset({0}), frozenset({0, 1})))
        ps.validate_access_conflicts(steps)
        ps.validate_plan(_minimal_plan(steps))

    def test_uncovered_hazard_rejected_with_details_deterministically(self) -> None:
        hazards = (
            ("RAW", READ, WRITE),
            ("WAR", WRITE, READ),
            ("WAW", WRITE, WRITE),
            ("RW_READ", RW, READ),
        )
        expected_details_common = {
            "reason": "access_conflict",
            "buffer_slot": 0,
            "step_a": 0,
            "step_b": 1,
            "access_index_a": 0,
            "access_index_b": 0,
            "interval_a": [0, 16],
            "interval_b": [0, 16],
            "interval": [0, 16],
            "overlap": [0, 16],
        }
        for label, mode_a, mode_b in hazards:
            with self.subTest(hazard=label):
                steps = (
                    _step(access=(_acc(0, mode_a),)),
                    _step(waits_on=(), access=(_acc(0, mode_b),)),
                )
                ps.validate_waits(steps)
                details = dict(expected_details_common)
                details["mode_a"] = int(mode_a)
                details["mode_b"] = int(mode_b)
                _assert_deterministic_error(
                    self,
                    lambda steps=steps: ps.validate_access_conflicts(steps),
                    expected_code=ps.LP_ERR_BAD_PLAN,
                    details_subset=details,
                )

        # Clearing waits_on from a validly covered plan exposes the same hazard
        # and is deterministically rejected.
        covered = (
            _step(access=(_acc(0, READ),)),
            _step(waits_on=(0,), access=(_acc(0, WRITE),)),
        )
        ps.validate_access_conflicts(covered)
        cleared = (
            _step(access=(_acc(0, READ),)),
            _step(waits_on=(), access=(_acc(0, WRITE),)),
        )
        details = dict(expected_details_common)
        details.update({"mode_a": READ, "mode_b": WRITE})
        _assert_deterministic_error(
            self,
            lambda: ps.validate_access_conflicts(cleared),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset=details,
        )
        plan = _minimal_plan(cleared)
        _assert_deterministic_error(
            self,
            lambda: ps.validate_plan(plan),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset=details,
        )
        pkg = ps.build_v6_package(plan)
        _assert_deterministic_error(
            self,
            lambda: ps.parse_v6_package(pkg),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset=details,
        )

    def test_nonoverlapping_readonly_and_disjoint_slot_semantics(self) -> None:
        accepted_cases = (
            ("write_then_nonoverlap_read", 0, WRITE, 0, 16, 0, READ, 16, 16),
            ("write_then_nonoverlap_write", 0, WRITE, 0, 16, 0, WRITE, 16, 16),
            ("read_read_overlap", 0, READ, 0, 16, 0, READ, 8, 16),
            ("rw_then_nonoverlap_read", 0, RW, 0, 16, 0, READ, 16, 16),
            ("different_slot_same_interval", 0, WRITE, 0, 16, 1, READ, 0, 16),
        )
        for label, slot_a, mode_a, off_a, len_a, slot_b, mode_b, off_b, len_b in accepted_cases:
            with self.subTest(case=label):
                steps = (
                    _step(access=(_acc(slot_a, mode_a, offset=off_a, length=len_a),)),
                    _step(
                        waits_on=(),
                        access=(_acc(slot_b, mode_b, offset=off_b, length=len_b),),
                    ),
                )
                ps.validate_access_conflicts(steps)
                self.assertEqual(ps.effective_step_dependencies(steps), ((), ()))

    def test_validator_rejects_iff_real_hazard_property(self) -> None:
        modes = (READ, WRITE, RW)
        write_modes = {WRITE, RW}
        intervals_a = ((0, 16),)
        intervals_b = ((0, 16), (8, 16), (16, 16))
        slots_b = (0, 1)
        accepted = 0
        rejected = 0
        for mode_a in modes:
            for mode_b in modes:
                for slot_b in slots_b:
                    for off_a, len_a in intervals_a:
                        for off_b, len_b in intervals_b:
                            hazard_range = off_b < (off_a + len_a) and off_a < (off_b + len_b)
                            hazard = (
                                slot_b == 0
                                and (mode_a in write_modes or mode_b in write_modes)
                                and hazard_range
                            )
                            for wait_mode in ("explicit_empty", "explicit_wait0", "implicit_empty"):
                                if wait_mode == "explicit_wait0":
                                    flags = EXPLICIT_DEPS
                                    waits = (0,)
                                    expected_accept = True
                                    expected_deps = ((), (0,))
                                elif wait_mode == "explicit_empty":
                                    flags = EXPLICIT_DEPS
                                    waits = ()
                                    expected_accept = not hazard
                                    expected_deps = ((), ())
                                else:
                                    flags = 0
                                    waits = ()
                                    expected_accept = True
                                    expected_deps = ((), (0,))
                                steps = (
                                    _step(
                                        flags=flags,
                                        waits_on=(),
                                        access=(_acc(0, mode_a, offset=off_a, length=len_a),),
                                    ),
                                    _step(
                                        flags=flags,
                                        waits_on=waits,
                                        access=(_acc(slot_b, mode_b, offset=off_b, length=len_b),),
                                    ),
                                )
                                case_desc = (
                                    mode_a,
                                    mode_b,
                                    slot_b,
                                    off_a,
                                    len_a,
                                    off_b,
                                    len_b,
                                    wait_mode,
                                )
                                try:
                                    ps.validate_access_conflicts(steps)
                                    accepted += 1
                                except ps.PlanValidationError as exc:
                                    rejected += 1
                                    self.assertFalse(
                                        expected_accept,
                                        f"unexpected reject for {case_desc}: {exc}",
                                    )
                                    self.assertEqual(exc.code, ps.LP_ERR_BAD_PLAN)
                                    self.assertEqual(exc.details.get("reason"), "access_conflict")
                                    self.assertEqual(exc.details.get("buffer_slot"), 0)
                                    self.assertEqual(exc.details.get("step_a"), 0)
                                    self.assertEqual(exc.details.get("step_b"), 1)
                                    continue
                                self.assertTrue(
                                    expected_accept,
                                    f"expected hazard rejection for {case_desc}",
                                )
                                self.assertEqual(
                                    ps.effective_step_dependencies(steps),
                                    expected_deps,
                                    case_desc,
                                )
        self.assertGreater(accepted, 0)
        self.assertGreater(rejected, 0)

    def test_engine_id_classification_does_not_replace_memory_conflict_closure(self) -> None:
        tile_kind = int(ps.StepKind.COMPUTE_HW)
        dma_kind = int(ps.StepKind.COPY_STRIDED)
        tile_engine = int(ps.EngineId.TILE)
        dma_engine = int(ps.EngineId.DMA2D)

        # Same engine still rejects uncovered hazards.
        same_engine_hazard = (
            _step(kind=tile_kind, engine_id=tile_engine, access=(_acc(0, WRITE),)),
            _step(
                kind=tile_kind,
                engine_id=tile_engine,
                waits_on=(),
                access=(_acc(0, READ),),
            ),
        )
        _assert_deterministic_error(
            self,
            lambda: ps.validate_access_conflicts(same_engine_hazard),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset={
                "reason": "access_conflict",
                "buffer_slot": 0,
                "step_a": 0,
                "step_b": 1,
            },
        )

        # Different engines do not bypass memory conflict closure either.
        different_engine_hazard = (
            _step(kind=tile_kind, engine_id=tile_engine, access=(_acc(0, WRITE),)),
            _step(
                kind=dma_kind,
                engine_id=dma_engine,
                waits_on=(),
                access=(_acc(0, READ),),
            ),
        )
        _assert_deterministic_error(
            self,
            lambda: ps.validate_access_conflicts(different_engine_hazard),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset={
                "reason": "access_conflict",
                "buffer_slot": 0,
                "step_a": 0,
                "step_b": 1,
            },
        )

        # Covered different-engine hazard and independent same/different-engine
        # steps are accepted; engine_id remains classification metadata only.
        different_engine_covered = (
            _step(kind=tile_kind, engine_id=tile_engine, access=(_acc(0, WRITE),)),
            _step(
                kind=dma_kind,
                engine_id=dma_engine,
                waits_on=(0,),
                access=(_acc(0, READ),),
            ),
        )
        ps.validate_plan(_minimal_plan(different_engine_covered))
        same_engine_independent = (
            _step(kind=tile_kind, engine_id=tile_engine, access=(_acc(0, READ),)),
            _step(
                kind=tile_kind,
                engine_id=tile_engine,
                waits_on=(),
                access=(_acc(0, READ),),
            ),
        )
        different_engine_independent = (
            _step(kind=tile_kind, engine_id=tile_engine, access=(_acc(0, READ),)),
            _step(
                kind=dma_kind,
                engine_id=dma_engine,
                waits_on=(),
                access=(_acc(1, WRITE),),
            ),
        )
        for steps in (same_engine_independent, different_engine_independent):
            plan = _minimal_plan(steps)
            ps.validate_plan(plan)
            ps.parse_v6_package(ps.build_v6_package(plan))


# 3. Reverse proof: cleared waits on real hazards are rejected --------------------------------

class ReverseProofScheduleTests(unittest.TestCase):
    def test_clearing_all_waits_on_chained_gemm_package_rejected(self) -> None:
        sp = build_synthetic_gemm_package(
            num_steps=3,
            independent=False,
            seed=101,
            **_small_gemm_kwargs(),
        )
        parsed = load_v6_package(sp.pkg_bytes)
        self.assertTrue(all(ps.step_has_explicit_deps(step) for step in parsed.steps))
        self.assertEqual(parsed.steps[0].waits_on, ())
        self.assertTrue(all(len(step.waits_on) > 0 for step in parsed.steps[1:]))
        ps.validate_plan(parsed.plan)
        ps.parse_v6_package(sp.pkg_bytes)

        cleared_steps = tuple(replace(step, waits_on=()) for step in parsed.steps)
        cleared_plan = replace(parsed.plan, steps=cleared_steps)
        expected_details = {
            "reason": "access_conflict",
            "buffer_slot": 4,
            "step_a": 0,
            "step_b": 1,
            "mode_a": WRITE,
            "mode_b": READ,
        }
        _assert_deterministic_error(
            self,
            lambda: ps.validate_plan(cleared_plan),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset=expected_details,
        )
        cleared_pkg = ps.build_v6_package(cleared_plan)
        _assert_deterministic_error(
            self,
            lambda: ps.parse_v6_package(cleared_pkg),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset=expected_details,
        )

    def test_safe_plan_with_waits_passes_and_nonhazard_clearing_remains_valid(self) -> None:
        independent = build_synthetic_gemm_package(
            num_steps=2,
            independent=True,
            seed=102,
            **_small_gemm_kwargs(),
        )
        parsed = load_v6_package(independent.pkg_bytes)
        self.assertEqual(tuple(step.waits_on for step in parsed.steps), ((), ()))
        ps.validate_plan(parsed.plan)
        cleared_plan = replace(
            parsed.plan,
            steps=tuple(replace(step, waits_on=()) for step in parsed.steps),
        )
        ps.validate_plan(cleared_plan)
        ps.parse_v6_package(ps.build_v6_package(cleared_plan))

        # A non-hazard explicit wait on read-only overlapping access is valid
        # both with the wait present and after removing it (no false positive).
        with_wait = (
            _step(access=(_acc(0, READ),)),
            _step(waits_on=(0,), access=(_acc(0, READ),)),
        )
        without_wait = (
            _step(access=(_acc(0, READ),)),
            _step(waits_on=(), access=(_acc(0, READ),)),
        )
        for steps in (with_wait, without_wait):
            plan = _minimal_plan(steps)
            ps.validate_plan(plan)
            ps.parse_v6_package(ps.build_v6_package(plan))


# 4. Static ordering / ABI v3 contract and mock metadata -------------------------------------------

class StaticOrderingAndAbiV3ContractTests(unittest.TestCase):
    def test_steps_remain_in_declared_array_order_with_engine_classification(self) -> None:
        steps = (
            _step(
                kind=int(ps.StepKind.COMPUTE_HW),
                engine_id=int(ps.EngineId.TILE),
                source_op_index=0,
                access=(_acc(0, READ),),
            ),
            _step(
                kind=int(ps.StepKind.COPY_STRIDED),
                engine_id=int(ps.EngineId.DMA2D),
                source_op_index=1,
                waits_on=(0,),
                access=(_acc(1, WRITE),),
            ),
            _step(
                kind=int(ps.StepKind.SYNC_RANGE),
                engine_id=int(ps.EngineId.SYNC),
                source_op_index=2,
                waits_on=(0, 1),
                access=(_acc(2, WRITE),),
            ),
        )
        plan = _minimal_plan(steps)
        ps.validate_plan(plan)
        parsed = ps.parse_v6_package(ps.build_v6_package(plan))
        self.assertEqual(
            tuple(step.source_op_index for step in parsed.steps),
            (0, 1, 2),
        )
        self.assertEqual(
            tuple(step.engine_id for step in parsed.steps),
            (int(ps.EngineId.TILE), int(ps.EngineId.DMA2D), int(ps.EngineId.SYNC)),
        )
        self.assertEqual(
            tuple(step.waits_on for step in parsed.steps),
            ((), (0,), (0, 1)),
        )
        self.assertEqual(
            tuple(
                (step.access[0].buffer_slot, step.access[0].mode)
                for step in parsed.steps
            ),
            ((0, READ), (1, WRITE), (2, WRITE)),
        )
        self.assertEqual(parsed.plan_header.step_count, 3)
        self.assertEqual(parsed.plan_header.waits_count, 3)

    def test_mock_metadata_labels_simulator_only_no_hardware_overlap_claim(self) -> None:
        sp = build_synthetic_gemm_package(
            num_steps=2,
            independent=True,
            seed=103,
            **_small_gemm_kwargs(),
        )
        result = run_mock_plan(sp.pkg_bytes, sp.input_data)
        meta = result.metadata
        self.assertIs(meta["mock_only"], True)
        self.assertIs(meta["hardware_overlap_measured"], False)
        self.assertEqual(
            meta["dispatch_semantics"],
            "deterministic_mock_wave_replay_not_hardware_overlap",
        )
        self.assertEqual(
            meta["tile_loop_semantics"],
            "deterministic_mock_stage_replay_not_hardware_pipelining",
        )
        self.assertIs(meta["allow_pipelined"], False)
        self.assertEqual(meta["dispatch_mode"], "waves")
        self.assertIs(meta["force_serial"], False)
        self.assertEqual(result.dispatch_mode, "waves")
        self.assertIs(result.force_serial, False)
        self.assertIn("overlap_potential_ratio", meta)
        self.assertEqual(meta["overlap_potential_ratio"], meta["overlap_ratio"])

    def test_mock_waves_vs_force_serial_outputs_identical_simulator_only(self) -> None:
        # MOCK-ONLY ordering/determinism test: waves and force_serial are two
        # mock replay modes, NOT a hardware concurrency claim, NOT hardware
        # parallel/overlap evidence.  Frozen ABI v3 execution is declared-order
        # serial on one core; matching outputs here only show deterministic
        # simulator equivalence for topologically covered plans.
        for independent in (True, False):
            with self.subTest(independent=independent):
                sp = build_synthetic_gemm_package(
                    num_steps=2,
                    independent=independent,
                    seed=104,
                    **_small_gemm_kwargs(),
                )
                waves = run_mock_plan(
                    sp.pkg_bytes,
                    sp.input_data,
                    dispatch_mode="waves",
                    force_serial=False,
                )
                serial = run_mock_plan(
                    sp.pkg_bytes,
                    sp.input_data,
                    force_serial=True,
                )
                self.assertEqual(
                    tuple(arr.tobytes() for arr in waves.outputs),
                    tuple(arr.tobytes() for arr in serial.outputs),
                )
                self.assertEqual(
                    tuple(bytes(buf) for buf in waves.buffers),
                    tuple(bytes(buf) for buf in serial.buffers),
                )
                self.assertTrue(waves.metadata["mock_only"])
                self.assertFalse(waves.metadata["hardware_overlap_measured"])
                self.assertTrue(serial.metadata["mock_only"])
                self.assertFalse(serial.metadata["hardware_overlap_measured"])
                self.assertEqual(serial.metadata["dispatch_mode"], "serial")
                self.assertIs(serial.metadata["force_serial"], True)
                self.assertEqual(waves.dispatch_order, (0, 1))
                self.assertEqual(serial.dispatch_order, (0, 1))
                self.assertEqual(serial.dispatch_waves, ((0,), (1,)))
                if independent:
                    self.assertEqual(waves.dispatch_waves, ((0, 1),))
                else:
                    self.assertEqual(waves.dispatch_waves, ((0,), (1,)))

    def test_non_hazard_wait_metadata_does_not_change_mock_sequential_output(self) -> None:
        # MOCK-ONLY: only non-hazard metadata is edited here.  Hazard-clearing
        # rejection is proved in ReverseProofScheduleTests.  This asserts the
        # simulator output is deterministic and unchanged by a non-hazard wait
        # edge; it is not a hardware concurrency/overlap claim.
        sp = build_synthetic_gemm_package(
            num_steps=2,
            independent=True,
            seed=105,
            **_small_gemm_kwargs(),
        )
        baseline = run_mock_plan(sp.pkg_bytes, sp.input_data)
        parsed = load_v6_package(sp.pkg_bytes)
        mutated_steps = (
            parsed.steps[0],
            replace(parsed.steps[1], waits_on=(0,)),
        )
        mutated_plan = replace(parsed.plan, steps=mutated_steps)
        ps.validate_plan(mutated_plan)
        mutated_pkg = ps.build_v6_package(mutated_plan)
        mutated_parsed = ps.parse_v6_package(mutated_pkg)
        self.assertEqual(mutated_parsed.steps[1].waits_on, (0,))
        mutated_result = run_mock_plan(mutated_pkg, sp.input_data)
        self.assertEqual(mutated_result.metadata["step_dependencies"], [[], [0]])
        self.assertEqual(mutated_result.output_bytes, baseline.output_bytes)
        self.assertTrue(mutated_result.metadata["mock_only"])
        self.assertFalse(mutated_result.metadata["hardware_overlap_measured"])

        cleared_plan = replace(
            parsed.plan,
            steps=tuple(replace(step, waits_on=()) for step in parsed.steps),
        )
        ps.validate_plan(cleared_plan)
        cleared_pkg = ps.build_v6_package(cleared_plan)
        cleared_result = run_mock_plan(cleared_pkg, sp.input_data)
        self.assertEqual(cleared_result.metadata["step_dependencies"], [[], []])
        self.assertEqual(cleared_result.output_bytes, baseline.output_bytes)

    def test_overlap_potential_ratio_is_static_diagnostic_without_hard_gate(self) -> None:
        single = build_synthetic_gemm_package(
            num_steps=1,
            independent=False,
            seed=106,
            **_small_gemm_kwargs(),
        )
        chained = build_synthetic_gemm_package(
            num_steps=2,
            independent=False,
            seed=106,
            **_small_gemm_kwargs(),
        )
        independent = build_synthetic_gemm_package(
            num_steps=2,
            independent=True,
            seed=106,
            **_small_gemm_kwargs(),
        )
        ratio_by_name = {}
        for name, sp in (
            ("single", single),
            ("chained", chained),
            ("independent", independent),
        ):
            with self.subTest(plan=name):
                result = run_mock_plan(sp.pkg_bytes, sp.input_data)
                ratio = float(result.metadata["overlap_potential_ratio"])
                self.assertEqual(ratio, float(result.metadata["overlap_ratio"]))
                self.assertGreaterEqual(ratio, 0.0)
                self.assertLessEqual(ratio, 1.0)
                self.assertTrue(result.metadata["mock_only"])
                self.assertFalse(result.metadata["hardware_overlap_measured"])
                ratio_by_name[name] = ratio
        # Static diagnostic only: 0.0 ratio plans still execute; no hard >0 gate.
        self.assertEqual(ratio_by_name["single"], 0.0)
        self.assertEqual(ratio_by_name["chained"], 0.0)
        self.assertEqual(ratio_by_name["independent"], 1.0)


# 5. Mock-only sequential equivalence with real 64B HWTileDesc packages ----------------------------

class MockSequentialEquivalenceTests(unittest.TestCase):
    def test_independent_two_gemm_mock_matches_direct_reference(self) -> None:
        # MOCK-ONLY simulator equivalence check using real 64B HWTileDesc
        # templates/relocs; not hardware overlap/performance evidence.
        input_arr, weights, epilogues = _gemm_fixture()
        sp = build_synthetic_gemm_package(
            num_steps=2,
            independent=True,
            weights=weights,
            epilogues=epilogues,
            input_data=input_arr,
            in_dtype=DType.INT8,
            w_dtype=DType.INT8,
            out_dtype=DType.INT8,
            seed=7,
            **_small_gemm_kwargs(),
        )
        self.assertEqual(len(sp.parsed.templates), sp.tile_count_total * 64)
        self.assertEqual(len(sp.parsed.relocs), sp.tile_count_total * 4)
        self.assertEqual(tuple(step.waits_on for step in sp.parsed.steps), ((), ()))
        refs = tuple(
            _reference_gemm(
                input_arr,
                sp.weights[idx],
                epilogues[idx],
                in_dtype=int(DType.INT8),
                w_dtype=int(DType.INT8),
                out_dtype=int(DType.INT8),
                out_zp=0,
                clamp_min=-128,
                clamp_max=127,
            )
            for idx in range(2)
        )
        result = run_mock_plan(sp.pkg_bytes, sp.input_data)
        self.assertEqual(len(result.outputs), 2)
        for idx, ref in enumerate(refs):
            self.assertEqual(
                result.outputs[idx].tobytes(),
                ref.reshape(-1).tobytes(),
                f"independent GEMM step {idx} mismatch",
            )
        self.assertTrue(result.metadata["mock_only"])
        self.assertFalse(result.metadata["hardware_overlap_measured"])

        repeat = run_mock_plan(sp.pkg_bytes, sp.input_data)
        self.assertEqual(
            tuple(arr.tobytes() for arr in repeat.outputs),
            tuple(arr.tobytes() for arr in result.outputs),
        )
        runtime_result = MockPlanRuntime(sp.pkg_bytes).run(sp.input_data)
        self.assertEqual(
            tuple(arr.tobytes() for arr in runtime_result.outputs),
            tuple(arr.tobytes() for arr in result.outputs),
        )

    def test_chained_two_gemm_mock_matches_sequential_reference_zero_ulp(self) -> None:
        # MOCK-ONLY 0-ULP sequential equivalence: step 1 consumes the arena
        # intermediate written by step 0; output bytes must match an independent
        # direct reference implementation of the frozen requantization formula.
        input_i8, weights, epilogues = _gemm_fixture()
        dtype_cases = (
            (
                "int8",
                DType.INT8,
                DType.INT8,
                DType.INT8,
                input_i8,
                0,
                -128,
                127,
            ),
            (
                "uint8",
                DType.UINT8,
                DType.UINT8,
                DType.UINT8,
                (input_i8.astype(np.int16) + 128).astype(np.uint8),
                128,
                0,
                255,
            ),
        )
        for label, in_dt, w_dt, out_dt, x_arr, out_zp, clamp_min, clamp_max in dtype_cases:
            with self.subTest(dtype=label):
                sp = build_synthetic_gemm_package(
                    num_steps=2,
                    independent=False,
                    weights=weights,
                    epilogues=epilogues,
                    input_data=x_arr,
                    in_dtype=in_dt,
                    w_dtype=w_dt,
                    out_dtype=out_dt,
                    seed=9,
                    **_small_gemm_kwargs(),
                )
                y0 = _reference_gemm(
                    x_arr,
                    sp.weights[0],
                    epilogues[0],
                    in_dtype=int(in_dt),
                    w_dtype=int(w_dt),
                    out_dtype=int(out_dt),
                    out_zp=out_zp,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                )
                y1 = _reference_gemm(
                    y0,
                    sp.weights[1],
                    epilogues[1],
                    in_dtype=int(in_dt),
                    w_dtype=int(w_dt),
                    out_dtype=int(out_dt),
                    out_zp=out_zp,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                )
                result = run_mock_plan(sp.pkg_bytes, sp.input_data)
                self.assertEqual(result.output.tobytes(), y1.reshape(-1).tobytes())
                self.assertEqual(result.dependencies, ((), (0,)))
                self.assertListEqual(
                    result.metadata["step_dependencies"],
                    [[], [0]],
                )
                self.assertTrue(result.metadata["mock_only"])
                self.assertFalse(result.metadata["hardware_overlap_measured"])
                repeat = run_mock_plan(sp.pkg_bytes, sp.input_data)
                self.assertEqual(repeat.output_bytes, result.output_bytes)


# 6. ABI v3 pipe_depth capability gate (basic negative; deeper tests in test_tile_pipeline.py) ----

class CapabilityScheduleTests(unittest.TestCase):
    def test_pipe_depth_positive_rejected_unsupported_op_on_abi_v3(self) -> None:
        pipe = build_synthetic_gemm_package(
            num_steps=1,
            pipe_depth=1,
            seed=5,
            **_small_gemm_kwargs(),
        )
        depth0 = build_synthetic_gemm_package(
            num_steps=1,
            pipe_depth=0,
            seed=5,
            **_small_gemm_kwargs(),
        )
        expected_details = {
            "reason": "pipelined_tile_loop_unsupported_abi_v3",
            "pipe_depth": 1,
            "tile_count": 1,
            "unsupported_op": True,
        }
        for label, fn in (
            ("parse", lambda: ps.parse_v6_package(pipe.pkg_bytes)),
            ("load", lambda: load_v6_package(pipe.pkg_bytes)),
            ("run", lambda: run_mock_plan(pipe.pkg_bytes, pipe.input_data)),
        ):
            with self.subTest(entry=label):
                err = _assert_deterministic_error(
                    self,
                    fn,
                    expected_code=ps.LP_ERR_UNSUPPORTED_OP,
                    details_subset=expected_details,
                )
                self.assertIn("frozen HW ABI v3", err[1])

        # Mock/schema-only opt-in does not claim hardware pipelining support.
        baseline = run_mock_plan(depth0.pkg_bytes, depth0.input_data)
        allowed = run_mock_plan(
            pipe.pkg_bytes,
            pipe.input_data,
            allow_pipelined=True,
        )
        self.assertEqual(allowed.output_bytes, baseline.output_bytes)
        self.assertIs(allowed.metadata["allow_pipelined"], True)
        self.assertTrue(allowed.metadata["mock_only"])
        self.assertFalse(allowed.metadata["hardware_overlap_measured"])
        parsed_cap = ps.parse_v6_package(
            pipe.pkg_bytes,
            abi_capabilities=ps.PLAN_CAP_PIPELINED_TILE_LOOP,
        )
        self.assertEqual(parsed_cap.steps[0].tile_loop.pipe_depth, 1)

    def test_pipe_depth_schema_errors_remain_bad_plan(self) -> None:
        bad_lag_step = ps.Step(
            kind=int(ps.StepKind.COMPUTE_HW),
            engine_id=int(ps.EngineId.TILE),
            flags=EXPLICIT_DEPS,
            tile_loop=ps.TileLoop(
                tile_count=1,
                pipe_depth=1,
                stages=(ps.TileStage(engine_id=int(ps.EngineId.TILE), lag=2),),
            ),
        )
        _assert_deterministic_error(
            self,
            lambda: ps.validate_tile_loop(bad_lag_step, _buffers(), allow_pipelined=True),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset={"stage": 0, "lag": 2, "pipe_depth": 1},
        )
        missing_stages_step = ps.Step(
            kind=int(ps.StepKind.COMPUTE_HW),
            engine_id=int(ps.EngineId.TILE),
            flags=EXPLICIT_DEPS,
            tile_loop=ps.TileLoop(tile_count=1, pipe_depth=1, stages=()),
        )
        _assert_deterministic_error(
            self,
            lambda: ps.validate_tile_loop(missing_stages_step, _buffers(), allow_pipelined=True),
            expected_code=ps.LP_ERR_BAD_PLAN,
            details_subset={"tile_count": 1, "pipe_depth": 1},
        )


if __name__ == "__main__":
    unittest.main()
