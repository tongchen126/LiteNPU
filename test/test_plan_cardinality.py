#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A v6 package plan cardinality and structural validation tests.

Covers:
  * strict single-EXEC_PLAN cardinality (`LITENPU_ERR_PLAN_COUNT == -28`);
  * R1 plan-header IO counts and total-template semantics;
  * deterministic directory/header corruption rejection (bounds, alignment,
    overlap, duplicate/unknown/reserved PLAN_DIRECTORY ids, CRC/hash);
  * magic/truncation/CRC tamper deterministic codes;
  * v4/v5/unknown ABI rejection before header/payload parsing;
  * plan-header `template_count` mismatch rejection (`LITENPU_ERR_BAD_PLAN`).
"""

from __future__ import annotations

from dataclasses import replace
import struct
import unittest

from litenpu.common import HWFeature, HardwareConfig, compute_crc32
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from test.harness.models import build_parametric_gemm_onnx


def _entry_pos(raw: bytes | bytearray, section_id: int) -> int:
    count = struct.unpack_from(
        "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT)
    )[0]
    for idx in range(int(count)):
        pos = (
            int(ps.PKG_V6_DIRECTORY_OFFSET)
            + idx * int(ps.SECTION_ENTRY_BYTES)
        )
        sid = struct.unpack_from(
            "<H", raw, pos + int(ps.LP_SECTION_ENTRY_OFFSET_SECTION_ID)
        )[0]
        if int(sid) == int(section_id):
            return pos
    raise AssertionError(f"section_id {section_id} not found in directory.")


def _recompute_header_payload_crc(raw: bytearray) -> None:
    hdr_size = struct.unpack_from(
        "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE)
    )[0]
    total_size = struct.unpack_from(
        "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE)
    )[0]
    body = bytes(raw[int(hdr_size): int(total_size)])
    crc = int(compute_crc32(body))
    struct.pack_into(
        "<I",
        raw,
        int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
        crc,
    )


class TestPlanCardinality(unittest.TestCase):
    """v6 package cardinality/directory/ABI contract tests."""

    @classmethod
    def setUpClass(cls) -> None:
        model = build_parametric_gemm_onnx(
            m_rows=1,
            k_cols=24,
            n_cols=12,
            hidden_dim=24,
            seed=102,
        )
        cls.hw_config = HardwareConfig(features=HWFeature.CORE_BASE)
        cls.result = pb.compile_onnx_to_v6_package(model, hw_config=cls.hw_config)
        cls.parsed = cls.result.parsed
        cls.pkg = cls.result.pkg_bytes
        cls.minimal_pkg = ps.build_v6_package()
        cls.minimal_parsed = ps.parse_v6_package(cls.minimal_pkg)

    def _assert_parse_error(
        self,
        data: bytes | bytearray,
        *,
        expected_code: int,
        message_part: str | None = None,
        details_check=None,
    ) -> ps.PlanValidationError:
        def call() -> ps.PlanValidationError:
            with self.assertRaises(ps.PlanValidationError) as cm:
                ps.parse_v6_package(bytes(data))
            return cm.exception

        err = call()
        self.assertEqual(err.code, int(expected_code))
        self.assertIsInstance(err.code, int)
        self.assertNotIsInstance(err.code, bool)
        self.assertIsInstance(err.message, str)
        self.assertTrue(err.message)
        self.assertIsInstance(err.details, dict)
        if message_part is not None:
            self.assertIn(message_part, err.message)
        if details_check is not None:
            details_check(err.details)
        err2 = call()
        self.assertEqual(
            (err2.code, err2.message, err2.details),
            (err.code, err.message, err.details),
        )
        return err

    # Cardinality & Plan Header -----------------------------------------------------------------

    def test_single_exec_plan_accepted_minimal_and_r1(self) -> None:
        self.assertEqual(ps.LP_ERR_BAD_MAGIC, -3)
        self.assertEqual(ps.LP_ERR_BAD_ABI, -4)
        self.assertEqual(ps.LP_ERR_PKG_TRUNCATED, -5)
        self.assertEqual(ps.LP_ERR_CRC_MISMATCH, -6)
        self.assertEqual(ps.LP_ERR_HW_CAPS_MISMATCH, -8)
        self.assertEqual(ps.LP_ERR_UNSUPPORTED_OP, -9)
        self.assertEqual(ps.LP_ERR_BOUNDS, -14)
        self.assertEqual(ps.LP_ERR_BAD_PACKAGE, -26)
        self.assertEqual(ps.LP_ERR_BAD_PLAN, -27)
        self.assertEqual(ps.LP_ERR_PLAN_COUNT, -28)
        self.assertEqual(ps.ERROR_CODES["PLAN_COUNT"], -28)
        self.assertEqual(ps.SECTION_ID_EXEC_PLAN, 1)

        for label, parsed in (
            ("minimal", self.minimal_parsed),
            ("r1", self.parsed),
        ):
            with self.subTest(package=label):
                exec_entries = [
                    entry for entry in parsed.section_entries
                    if int(entry.section_id) == int(ps.SECTION_ID_EXEC_PLAN)
                ]
                self.assertEqual(len(exec_entries), 1)
                self.assertEqual(int(exec_entries[0].size), int(ps.LP_PLAN_HEADER_BYTES))
                exec_payload = parsed.sections[ps.SECTION_ID_EXEC_PLAN]
                self.assertEqual(len(exec_payload), int(ps.LP_PLAN_HEADER_BYTES))
                self.assertEqual(exec_payload, parsed.plan_header.pack())
                self.assertEqual(int(parsed.plan_header.schema_version), int(ps.PLAN_SCHEMA_VERSION))
                self.assertEqual(
                    int(parsed.plan_header.exec_plan_section_id),
                    int(ps.SECTION_ID_EXEC_PLAN),
                )
        self.assertEqual(len(self.minimal_pkg), 512)
        self.assertEqual(len(self.minimal_parsed.section_entries), 8)

        rebuilt = ps.build_v6_package(self.parsed.plan, exec_plan_count=1)
        self.assertEqual(rebuilt, self.pkg)
        rebuilt_parsed = ps.parse_v6_package(rebuilt)
        self.assertEqual(
            len([
                e for e in rebuilt_parsed.section_entries
                if int(e.section_id) == int(ps.SECTION_ID_EXEC_PLAN)
            ]),
            1,
        )

    def test_r1_plan_header_io_counts_and_template_count(self) -> None:
        ph = self.parsed.plan_header
        self.assertEqual(int(ph.num_inputs), 1)
        self.assertEqual(int(ph.num_outputs), 1)
        self.assertEqual(int(ph.num_io), 2)
        self.assertEqual(int(ph.num_inputs) + int(ph.num_outputs), int(ph.num_io))
        self.assertEqual(int(ph.template_count), 3)
        self.assertEqual(len(self.parsed.templates) // int(ps.LP_HW_TILE_DESC_BYTES), 3)
        self.assertEqual(len(self.parsed.templates), 192)
        self.assertEqual(int(ph.step_count), 2)
        self.assertNotEqual(int(ph.template_count), int(ph.step_count))
        self.assertEqual(int(ph.tile_count_total), 3)
        self.assertEqual(int(ph.max_pipe_depth), 0)
        self.assertEqual(int(ph.source_op_count), 2)
        self.assertEqual(int(ph.reloc_count), 12)
        self.assertEqual(int(ph.buffer_count), 6)
        self.assertEqual(int(ph.tensor_count), len(self.parsed.tensors))
        self.assertEqual(int(ph.constant_bytes), len(self.parsed.constants))
        # Phase 4 full-plan LCP2 CONSTANTS with per-step OpRecord table + IO records.
        hdr = pp.unpack_constants_header(self.parsed.constants)
        self.assertEqual(int(hdr.magic), int(pp.CONSTANTS_MAGIC))
        self.assertEqual(int(hdr.version), pp.CONSTANTS_VERSION)
        self.assertEqual(int(hdr.record_count), int(ph.step_count))
        self.assertEqual(int(hdr.op_records_size), int(ph.step_count) * int(pp.OP_RECORD_BYTES))
        self.assertEqual(int(hdr.io_records_size), 2 * int(pp.V6_IO_RECORD_BYTES))
        self.assertEqual(int(hdr.total_size), len(self.parsed.constants))
        op_records = pp.unpack_op_records(
            pp.split_constants_regions(self.parsed.constants)["op_records"],
            count=int(ph.step_count),
        )
        self.assertEqual(len(op_records), int(ph.step_count))
        self.assertTrue(all(r.magic == pp.OP_RECORD_MAGIC for r in op_records))

    def test_exec_plan_count_zero_and_two_rejected_plan_count(self) -> None:
        for count in (0, 2):
            with self.subTest(exec_plan_count=count):
                pkg = ps.build_v6_package(self.parsed.plan, exec_plan_count=count)
                err = self._assert_parse_error(
                    pkg,
                    expected_code=-28,
                    message_part="exactly one EXEC_PLAN",
                    details_check=lambda details, c=count: self.assertEqual(
                        int(details["exec_plan_count"]), c
                    ),
                )
                self.assertEqual(err.code, ps.LP_ERR_PLAN_COUNT)
                self.assertIn(str(count), err.message)
                # Cardinality is structural: validate=False must still reject it.
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.parse_v6_package(pkg, validate=False)
                self.assertEqual(cm.exception.code, ps.LP_ERR_PLAN_COUNT)
                self.assertEqual(int(cm.exception.details["exec_plan_count"]), count)

    def test_template_count_mismatch_rejected_bad_plan(self) -> None:
        for bad_count in (0, 2, 4):
            with self.subTest(template_count=bad_count):
                bad_header = replace(self.parsed.plan_header, template_count=bad_count)
                pkg = ps.build_v6_package(self.parsed.plan, plan_header=bad_header)
                err = self._assert_parse_error(
                    pkg,
                    expected_code=-27,
                    message_part="template_count",
                    details_check=lambda details, c=bad_count: (
                        self.assertEqual(int(details["header_value"]), c),
                        self.assertEqual(int(details["actual"]), 3),
                        self.assertEqual(int(details["templates_bytes"]), 192),
                        self.assertEqual(int(details["template_bytes"]), 64),
                    ),
                )
                self.assertEqual(err.code, ps.LP_ERR_BAD_PLAN)

    # Header / ABI / CRC / Truncation -----------------------------------------------------------

    def test_bad_magic_truncated_and_size_mismatch(self) -> None:
        bad_magic = bytearray(self.pkg)
        struct.pack_into(
            "<I", bad_magic, int(ps.LP_PKG_V6_HEADER_OFFSET_MAGIC), 0xDEADBEEF
        )
        err = self._assert_parse_error(
            bad_magic,
            expected_code=-3,
            message_part="magic",
            details_check=lambda d: (
                self.assertEqual(int(d["magic"]), 0xDEADBEEF),
                self.assertEqual(int(d["expected_magic"]), int(ps.PKG_V6_MAGIC)),
            ),
        )
        self.assertEqual(err.code, ps.LP_ERR_BAD_MAGIC)

        # Truncation at several levels: before magic/ABI, before header, mid-payload.
        for label, data in (
            ("empty", b""),
            ("short_7", b"\x00" * 7),
            ("magic_abi_only", struct.pack("<II", ps.PKG_V6_MAGIC, ps.PKG_V6_ABI_VERSION)),
            ("header_partial", self.pkg[:64]),
            ("half_payload", self.pkg[: len(self.pkg) // 2]),
            ("minus_one", self.pkg[:-1]),
        ):
            with self.subTest(truncated=label):
                err = self._assert_parse_error(
                    data,
                    expected_code=-5,
                    details_check=lambda d: self.assertIn("size", d),
                )
                self.assertEqual(err.code, ps.LP_ERR_PKG_TRUNCATED)

        extra = bytearray(self.pkg)
        extra.append(0)
        self._assert_parse_error(
            extra,
            expected_code=-26,
            message_part="does not match header total_size",
            details_check=lambda d: (
                self.assertEqual(int(d["size"]), len(self.pkg) + 1),
                self.assertEqual(int(d["total_size"]), len(self.pkg)),
            ),
        )

    def test_crc_and_section_hash_tamper(self) -> None:
        # Flip a payload byte: package payload CRC mismatch.
        payload_tampered = bytearray(self.pkg)
        payload_tampered[-1] ^= 0xFF
        expected_crc = int(struct.unpack_from(
            "<I", payload_tampered, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)
        )[0])
        err = self._assert_parse_error(
            payload_tampered,
            expected_code=-6,
            message_part="payload CRC32 mismatch",
            details_check=lambda d: (
                self.assertEqual(int(d["expected"]), expected_crc),
                self.assertEqual(
                    int(d["actual"]),
                    int(compute_crc32(bytes(payload_tampered[ps.PKG_V6_HEADER_BYTES:]))),
                ),
            ),
        )
        self.assertNotEqual(int(err.details["expected"]), int(err.details["actual"]))
        self.assertEqual(err.code, ps.LP_ERR_CRC_MISMATCH)

        # Tamper the stored package payload CRC field itself.
        crc_tampered = bytearray(self.pkg)
        old_crc = int(struct.unpack_from(
            "<I", crc_tampered, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)
        )[0])
        struct.pack_into(
            "<I",
            crc_tampered,
            int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
            old_crc ^ 0x1,
        )
        self._assert_parse_error(
            crc_tampered,
            expected_code=-6,
            message_part="payload CRC32 mismatch",
        )

        # Tamper a section payload while repairing the package CRC: section CRC mismatch.
        section_tampered = bytearray(self.pkg)
        tensors_entry = next(
            e for e in self.parsed.section_entries
            if int(e.section_id) == int(ps.SECTION_ID_TENSORS)
        )
        section_tampered[int(tensors_entry.offset)] ^= 0xFF
        _recompute_header_payload_crc(section_tampered)
        err = self._assert_parse_error(
            section_tampered,
            expected_code=-6,
            message_part="section",
            details_check=lambda d: self.assertEqual(
                int(d["section_id"]), int(ps.SECTION_ID_TENSORS)
            ),
        )
        self.assertEqual(err.code, ps.LP_ERR_CRC_MISMATCH)

        # Tamper directory section hash while repairing package CRC: FNV hash mismatch.
        hash_tampered = bytearray(self.pkg)
        pos = _entry_pos(hash_tampered, ps.SECTION_ID_TENSORS)
        old_hash = int(struct.unpack_from(
            "<Q", hash_tampered, pos + int(ps.LP_SECTION_ENTRY_OFFSET_HASH)
        )[0])
        struct.pack_into(
            "<Q",
            hash_tampered,
            pos + int(ps.LP_SECTION_ENTRY_OFFSET_HASH),
            old_hash ^ 0x1,
        )
        _recompute_header_payload_crc(hash_tampered)
        self._assert_parse_error(
            hash_tampered,
            expected_code=-26,
            message_part="FNV-1a64 hash mismatch",
            details_check=lambda d: self.assertEqual(
                int(d["section_id"]), int(ps.SECTION_ID_TENSORS)
            ),
        )

    def test_abi_versions_rejected_before_payload_parsing(self) -> None:
        self.assertEqual(int(ps.PKG_V6_ABI_VERSION), 6)
        for abi in (0, 4, 5, 99, 0xFFFFFFFF):
            with self.subTest(abi_version=abi):
                # Minimal 8-byte file: ABI rejection precedes header-length/payload parsing.
                minimal_bad_abi = struct.pack("<II", int(ps.PKG_V6_MAGIC), abi)
                err = self._assert_parse_error(
                    minimal_bad_abi,
                    expected_code=-4,
                    message_part="ABI version",
                    details_check=lambda d, a=abi: (
                        self.assertEqual(int(d["abi_version"]), a),
                        self.assertEqual(int(d["expected_abi_version"]), 6),
                    ),
                )
                self.assertEqual(err.code, ps.LP_ERR_BAD_ABI)

                # Full package with bad ABI plus corrupted payload: still BAD_ABI first.
                full_bad_abi = bytearray(self.pkg)
                struct.pack_into(
                    "<I", full_bad_abi, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi
                )
                full_bad_abi[-1] ^= 0xFF
                self._assert_parse_error(
                    full_bad_abi,
                    expected_code=-4,
                    message_part="ABI version",
                )

                # Truncated header with wrong ABI: BAD_ABI precedes PKG_TRUNCATED.
                truncated_bad_abi = struct.pack(
                    "<II", int(ps.PKG_V6_MAGIC), abi
                ) + b"\x00" * 24
                self._assert_parse_error(
                    truncated_bad_abi,
                    expected_code=-4,
                    message_part="ABI version",
                )

            # Correct ABI with only 8 bytes proceeds to header truncation check.
            self._assert_parse_error(
                struct.pack("<II", int(ps.PKG_V6_MAGIC), int(ps.PKG_V6_ABI_VERSION)),
                expected_code=-5,
            )
            # Bad magic with bad ABI rejects magic first.
            bad_magic_bad_abi = struct.pack("<II", 0x12345678, abi)
            self._assert_parse_error(
                bad_magic_bad_abi,
                expected_code=-3,
                message_part="magic",
            )

    # Directory Corruption ---------------------------------------------------------------------

    def test_directory_corruption_bounds_alignment_overlap_ids(self) -> None:
        pkg = self.pkg
        total_size = len(pkg)
        dir_end = int(ps.PKG_V6_DIRECTORY_OFFSET) + len(self.parsed.section_entries) * int(ps.SECTION_ENTRY_BYTES)
        self.assertEqual(dir_end, 384)

        # Directory end exceeds package total_size ("truncated directory").
        truncated_dir = bytearray(self.minimal_pkg)
        struct.pack_into(
            "<I",
            truncated_dir,
            int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT),
            13,
        )
        self._assert_parse_error(
            truncated_dir,
            expected_code=-14,
            message_part="directory end",
            details_check=lambda d: (
                self.assertEqual(int(d["directory_end"]), 128 + 13 * 32),
                self.assertEqual(int(d["total_size"]), len(self.minimal_pkg)),
            ),
        )

        # Consistent total_size/file length but directory physically beyond the truncated image.
        consistent_truncated = bytearray(pkg[:200])
        struct.pack_into(
            "<I", consistent_truncated, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE), 200
        )
        self._assert_parse_error(
            consistent_truncated,
            expected_code=-14,
            message_part="directory end",
            details_check=lambda d: (
                self.assertEqual(int(d["directory_end"]), dir_end),
                self.assertEqual(int(d["total_size"]), 200),
            ),
        )

        # Section offset overlaps the header/directory region.
        overlap_header = bytearray(pkg)
        pos = _entry_pos(overlap_header, ps.SECTION_ID_EXEC_PLAN)
        struct.pack_into(
            "<I", overlap_header, pos + int(ps.LP_SECTION_ENTRY_OFFSET_OFFSET), 0
        )
        self._assert_parse_error(
            overlap_header,
            expected_code=-14,
            message_part="overlaps header/directory",
            details_check=lambda d: (
                self.assertEqual(int(d["offset"]), 0),
                self.assertEqual(int(d["directory_end"]), dir_end),
            ),
        )

        # Section offset + size exceeds package total_size.
        oob = bytearray(pkg)
        pos = _entry_pos(oob, ps.SECTION_ID_EXEC_PLAN)
        aligned_oob = ((total_size + 63) // 64) * 64
        struct.pack_into(
            "<I", oob, pos + int(ps.LP_SECTION_ENTRY_OFFSET_OFFSET), aligned_oob
        )
        self._assert_parse_error(
            oob,
            expected_code=-14,
            message_part="exceeds total_size",
            details_check=lambda d: (
                self.assertEqual(int(d["offset"]), aligned_oob),
                self.assertEqual(int(d["total_size"]), total_size),
            ),
        )

        # Overlapping sections.
        overlap_sections = bytearray(pkg)
        pos_tensors = _entry_pos(overlap_sections, ps.SECTION_ID_TENSORS)
        pos_steps = _entry_pos(overlap_sections, ps.SECTION_ID_STEPS)
        tensors_offset = struct.unpack_from(
            "<I", overlap_sections, pos_tensors + int(ps.LP_SECTION_ENTRY_OFFSET_OFFSET)
        )[0]
        struct.pack_into(
            "<I",
            overlap_sections,
            pos_steps + int(ps.LP_SECTION_ENTRY_OFFSET_OFFSET),
            tensors_offset,
        )
        self._assert_parse_error(
            overlap_sections,
            expected_code=-26,
            message_part="overlapping sections",
            details_check=lambda d: (
                self.assertEqual(
                    sorted([int(d["section_a"]), int(d["section_b"])]),
                    sorted([int(ps.SECTION_ID_TENSORS), int(ps.SECTION_ID_STEPS)]),
                ),
                self.assertEqual(len(d["interval_a"]), 2),
                self.assertEqual(len(d["interval_b"]), 2),
            ),
        )

        # Bad alignment: non-power-of-two, above package alignment, zero, unaligned offset.
        for bad_align in (0, 3, 96, 128):
            with self.subTest(bad_alignment=bad_align):
                raw = bytearray(pkg)
                pos = _entry_pos(raw, ps.SECTION_ID_TENSORS)
                struct.pack_into(
                    "<I", raw, pos + int(ps.LP_SECTION_ENTRY_OFFSET_ALIGNMENT), bad_align
                )
                self._assert_parse_error(
                    raw,
                    expected_code=-26,
                    message_part="alignment",
                )

        unaligned = bytearray(pkg)
        pos = _entry_pos(unaligned, ps.SECTION_ID_EXEC_PLAN)
        old_offset = struct.unpack_from(
            "<I", unaligned, pos + int(ps.LP_SECTION_ENTRY_OFFSET_OFFSET)
        )[0]
        struct.pack_into(
            "<I",
            unaligned,
            pos + int(ps.LP_SECTION_ENTRY_OFFSET_OFFSET),
            old_offset + 1,
        )
        self._assert_parse_error(
            unaligned,
            expected_code=-26,
            message_part="not aligned",
            details_check=lambda d: self.assertEqual(int(d["offset"]), old_offset + 1),
        )

        # Duplicate section id.
        duplicate = bytearray(pkg)
        pos_names = _entry_pos(duplicate, ps.SECTION_ID_NAMES)
        struct.pack_into(
            "<H",
            duplicate,
            pos_names + int(ps.LP_SECTION_ENTRY_OFFSET_SECTION_ID),
            int(ps.SECTION_ID_TENSORS),
        )
        self._assert_parse_error(
            duplicate,
            expected_code=-26,
            message_part="duplicate section_id",
            details_check=lambda d: (
                self.assertEqual(int(d["section_id"]), int(ps.SECTION_ID_TENSORS)),
                self.assertEqual(int(d["first_index"]), 1),
                self.assertEqual(int(d["second_index"]), 6),
            ),
        )

        # Unknown section id (including just below reserved range).
        for unknown_id in (0x0009, 0x1234, int(ps.LP_SECTION_PLAN_DIRECTORY_MIN) - 1):
            with self.subTest(unknown_section_id=unknown_id):
                raw = bytearray(pkg)
                pos = _entry_pos(raw, ps.SECTION_ID_NAMES)
                struct.pack_into(
                    "<H", raw, pos + int(ps.LP_SECTION_ENTRY_OFFSET_SECTION_ID), unknown_id
                )
                err = self._assert_parse_error(
                    raw,
                    expected_code=-26,
                    message_part="unsupported section_id",
                    details_check=lambda d, sid=unknown_id: (
                        self.assertEqual(int(d["section_id"]), sid),
                        self.assertEqual(d["reason"], "unknown_section"),
                    ),
                )
                self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)

        # Reserved PLAN_DIRECTORY section ids 0xFF00..0xFFFF rejected deterministically.
        self.assertEqual(int(ps.LP_SECTION_PLAN_DIRECTORY_MIN), 0xFF00)
        self.assertEqual(int(ps.LP_SECTION_PLAN_DIRECTORY_MAX), 0xFFFF)
        for reserved_id in (0xFF00, 0xFF01, 0xFF7F, 0xFF80, 0xFFFE, 0xFFFF):
            with self.subTest(reserved_section_id=reserved_id):
                raw = bytearray(pkg)
                pos = _entry_pos(raw, ps.SECTION_ID_NAMES)
                struct.pack_into(
                    "<H", raw, pos + int(ps.LP_SECTION_ENTRY_OFFSET_SECTION_ID), reserved_id
                )
                err = self._assert_parse_error(
                    raw,
                    expected_code=-26,
                    message_part="plan_directory_reserved",
                    details_check=lambda d, sid=reserved_id: (
                        self.assertEqual(int(d["section_id"]), sid),
                        self.assertEqual(d["reason"], "plan_directory_reserved"),
                    ),
                )
                self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)

        # Section entry reserved field / unknown flags.
        reserved_field = bytearray(pkg)
        pos = _entry_pos(reserved_field, ps.SECTION_ID_TENSORS)
        struct.pack_into(
            "<I", reserved_field, pos + int(ps.LP_SECTION_ENTRY_OFFSET_RESERVED), 1
        )
        self._assert_parse_error(
            reserved_field,
            expected_code=-26,
            message_part="reserved",
            details_check=lambda d: self.assertEqual(int(d["index"]), 1),
        )

        bad_flags = bytearray(pkg)
        pos = _entry_pos(bad_flags, ps.SECTION_ID_TENSORS)
        struct.pack_into(
            "<H", bad_flags, pos + int(ps.LP_SECTION_ENTRY_OFFSET_FLAGS), 2
        )
        self._assert_parse_error(
            bad_flags,
            expected_code=-26,
            message_part="unknown flag bits",
            details_check=lambda d: (
                self.assertEqual(int(d["index"]), 1),
                self.assertEqual(int(d["flags"]), 2),
            ),
        )

    def test_header_field_validation_and_missing_sections(self) -> None:
        cases = (
            (
                "header_size",
                int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE),
                "<I",
                64,
                "invalid v6 header_size",
            ),
            (
                "directory_offset",
                int(ps.LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET),
                "<I",
                64,
                "invalid v6 directory_offset",
            ),
            (
                "directory_entry_size",
                int(ps.LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE),
                "<I",
                16,
                "invalid v6 directory_entry_size",
            ),
            (
                "total_size_too_small",
                int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE),
                "<I",
                64,
                "invalid total_size",
            ),
            (
                "section_count_limit",
                int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT),
                "<I",
                int(ps.LP_MAX_SECTIONS) + 1,
                "exceeds LP_MAX_SECTIONS",
            ),
            (
                "header_reserved_word",
                int(ps.LP_PKG_V6_HEADER_OFFSET_RESERVED),
                "<I",
                1,
                "reserved fields must be zero",
            ),
        )
        for label, offset, fmt, value, message_part in cases:
            with self.subTest(header_field=label):
                raw = bytearray(self.pkg)
                struct.pack_into(fmt, raw, offset, value)
                self._assert_parse_error(
                    raw,
                    expected_code=-26,
                    message_part=message_part,
                )

        # Missing required sections (single EXEC_PLAN is present).
        only_plan = ps.build_v6_package(
            raw_sections={ps.SECTION_ID_EXEC_PLAN: bytes(int(ps.LP_PLAN_HEADER_BYTES))}
        )
        err = self._assert_parse_error(
            only_plan,
            expected_code=-26,
            message_part="missing required v6 sections",
            details_check=lambda d: self.assertEqual(
                sorted(int(x) for x in d["missing"]),
                sorted([
                    int(ps.SECTION_ID_TENSORS),
                    int(ps.SECTION_ID_STEPS),
                    int(ps.SECTION_ID_BUFFERS),
                    int(ps.SECTION_ID_TEMPLATES),
                    int(ps.SECTION_ID_RELOCS),
                    int(ps.SECTION_ID_CONSTANTS),
                ]),
            ),
        )
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)


if __name__ == "__main__":
    unittest.main()
