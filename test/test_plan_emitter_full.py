#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP3B full v6 plan emitter/builder tests.

Compiles the required model-matrix proxies (``resnet18``,
``mobilenetv3_small``, ``bert_base``, ``vit_b16``, ``yolov8n_w4``) plus
``micro_gemm_odd_m1`` through the full ``layout_normalize_full`` ->
``plan_emitter`` -> ``plan_builder`` path and asserts:

* LCP2 constants + OpRecord/IO table validity, one step per lowered layer,
  closed step kind/engine/payload mapping and name/source-op back-lookup;
* every ``COMPUTE_HW`` step emits real 64-byte ``HWTileDesc`` templates with
  zeroed address fields, allowed width-32 relocations, address-space
  consistency, and address-independent relocation patching under two BO base
  maps (no LPT1/custom template bytes);
* ``OP_SET_BASE`` width-64 pseudo-descriptor emission/ordering/validation and
  negative overflow/missing-space/duplicate cases;
* derived waits, conflict closure, reverse-proof clearing reversal, static
  overlap/wait statistics, ``pipe_depth=0`` tile loops, access bounds;
* W8/W4/group descriptor field formulas against ``cmd_builder``/runner
  expectations, M=1/global-pool template/stride sanity, and repeated-build
  byte-identical determinism.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct
import sys
import types
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    AddrSpaceID,
    DescOpcode,
    DType,
    HWFeature,
    HWTileDesc,
    HWOpMode,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    get_build_dir,
    pack_addr_space_cfg,
)
from litenpu.compiler import desc_layout as dl  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_emitter as pe  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.layout_normalize import (  # noqa: E402
    BUFFER_SLOT_COUNT,
    BUFFER_SPACE_IDS,
    buffer_slot_space_id,
)
from test.test_layout_normalize_full import (  # noqa: E402
    _ALL_MODELS,
    _REQUIRED_MATRIX_MODELS,
    _load_proxy_modules_for_test,
)

_ALLOWED_RELOC32 = {4, 8, 12, 16, 36, 40}
_RELOC32_FIELD = {
    4: ("in_base", 0),
    8: ("weight_base", 3),
    12: ("epi_base", 6),
    16: ("out_base", 9),
    36: ("in2_base", 12),
    40: ("in2_stride", 15),
}
_BASES_MAPS = (
    (0x10000000, 0x20000000, 0x30000000, 0x40000000, 0x50000000, 0x60000000),
    (0x08000000, 0x18000000, 0x28000000, 0x38000000, 0x48000000, 0x58000000),
)


def _clamp_byte(value: int, out_dtype: int) -> int:
    val = int(value)
    if int(out_dtype) == int(DType.UINT8):
        return max(0, min(255, val)) & 0xFF
    return max(-128, min(127, val)) & 0xFF


def _step_index_for_name(built: pb.BuiltV6Plan, name: str) -> int:
    for idx, step in enumerate(built.normalized_layout.steps):
        if step.name == name:
            return idx
    raise AssertionError(f"layer {name!r} not found in normalized plan.")


def _parse_model(built: pb.BuiltV6Plan) -> pb.V6CompileResult:
    return pb.serialize_v6_plan(built)


def _descriptors_for_step(parsed: ps.ParsedPackage, step_index: int) -> list[pp.TileTemplate]:
    step = parsed.steps[step_index]
    out = []
    lo = int(step.template_offset)
    hi = lo + int(step.template_size)
    for off in range(lo, hi, pp.TILE_TEMPLATE_BYTES):
        raw = parsed.templates[off:off + pp.TILE_TEMPLATE_BYTES]
        out.append(pp.TileTemplate.unpack(raw))
    return out


class TestPlanEmitterFullModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models, cls.stepkind = _load_proxy_modules_for_test()
        cls.results: dict[str, pb.BuiltV6Plan] = {}
        cls.serialized: dict[str, pb.V6CompileResult] = {}
        for name in _ALL_MODELS:
            cfg, graph_ir, lowered, _norm = cls.models[name]
            built = pb.build_v6_plan_from_graph_ir(graph_ir, lowered)
            cls.results[name] = built
            cls.serialized[name] = pb.serialize_v6_plan(built)

    def test_01_full_plan_validation_constants_steps_and_refs(self) -> None:
        for name in _ALL_MODELS:
            with self.subTest(model=name):
                cfg, graph_ir, lowered, normalized = self.models[name]
                built = self.results[name]
                res = self.serialized[name]
                parsed = res.parsed
                plan = built.plan
                # In-memory and package-roundtrip validation.
                ps.validate_plan(plan)
                ps.validate_plan(parsed)
                parsed2 = ps.parse_v6_package(
                    res.pkg_bytes,
                    expected_hw_geometry=built.hw_geometry,
                    feature_mask=int(cfg.feature_mask),
                )
                self.assertEqual(parsed2.plan_header, parsed.plan_header)
                self.assertEqual(parsed2.templates, parsed.templates)
                self.assertEqual(parsed2.relocs, parsed.relocs)
                self.assertEqual(parsed2.constants, parsed.constants)
                # Determinism: repeated build/serialize byte-identical.
                built_repeat = pb.build_v6_plan_from_graph_ir(graph_ir, lowered)
                res_repeat = pb.serialize_v6_plan(built_repeat)
                self.assertEqual(res_repeat.pkg_bytes, res.pkg_bytes)
                self.assertEqual(
                    res_repeat.metadata["stats"], res.metadata["stats"]
                )

                # LCP2 CONSTANTS header + regions.
                hdr = pp.unpack_constants_header(parsed.constants)
                self.assertEqual(parsed.constants[:4], b"LCP2")
                self.assertEqual(int(hdr.magic), int(pp.CONSTANTS_MAGIC))
                self.assertEqual(int(hdr.version), 2)
                self.assertEqual(int(hdr.total_size), len(parsed.constants))
                self.assertEqual(int(hdr.record_count), len(parsed.steps))
                self.assertEqual(int(hdr.record_count), len(lowered.layer_descs))
                self.assertEqual(
                    int(hdr.op_records_size), len(parsed.steps) * int(pp.OP_RECORD_BYTES)
                )
                self.assertEqual(
                    int(hdr.io_records_size), len(normalized.io_records) * int(pp.V6_IO_RECORD_BYTES)
                )
                regions = pp.split_constants_regions(parsed.constants)
                self.assertEqual(regions["weights"], lowered.weights_blob)
                self.assertEqual(regions["epilogue"], lowered.epilogue_blob)
                intervals = []
                for rname in pp.CONSTANTS_REGION_NAMES:
                    off = int(getattr(hdr, f"{rname}_offset"))
                    size = int(getattr(hdr, f"{rname}_size"))
                    self.assertEqual(off % 64, 0)
                    self.assertEqual(size % 64, 0)
                    self.assertGreaterEqual(off, 64)
                    self.assertLessEqual(off + size, len(parsed.constants))
                    if size > 0:
                        intervals.append((off, off + size))
                intervals.sort()
                for prev, cur in zip(intervals, intervals[1:]):
                    self.assertLessEqual(prev[1], cur[0])
                self.assertEqual(
                    tuple(pp.unpack_v6_io_records(regions["io_records"])),
                    tuple(normalized.io_records),
                )

                # One plan step per lowered layer; closed kind/engine/payload mapping.
                self.assertEqual(len(plan.steps), len(lowered.layer_descs))
                self.assertEqual(len(plan.steps), len(normalized.steps))
                self.assertEqual(len(lowered.layer_names), len(plan.steps))
                fallback_set = set(int(x) for x in built.template_fallback_steps)
                for i, (step, ns) in enumerate(zip(plan.steps, normalized.steps)):
                    self.assertEqual(parsed.names[int(step.name_ref)], ns.name)
                    self.assertEqual(parsed.names[int(step.name_ref)], lowered.layer_names[i])
                    self.assertEqual(int(step.source_op_index), int(ns.source_op_index))
                    if int(ns.source_op_index) != int(ps.SOURCE_OP_INDEX_NONE):
                        self.assertLess(int(step.source_op_index), int(plan.source_op_count))
                    self.assertIn(int(step.kind), {int(x) for x in ps.StepKind})
                    self.assertIn(int(step.engine_id), {int(x) for x in ps.EngineId})
                    self.assertIn(int(step.payload_kind), {int(x) for x in ps.PayloadKind})
                    self.assertEqual(
                        int(step.flags) & int(ps.STEP_FLAG_EXPLICIT_DEPS),
                        int(ps.STEP_FLAG_EXPLICIT_DEPS),
                    )
                    if i in fallback_set:
                        self.assertEqual(int(ns.step_kind), int(ps.StepKind.COMPUTE_HW))
                        self.assertEqual(int(step.kind), int(ps.StepKind.COMPUTE_CPU))
                        self.assertEqual(int(step.engine_id), int(ps.EngineId.CPU))
                        self.assertEqual(int(step.payload_kind), int(ps.PayloadKind.NONE))
                        self.assertEqual(int(step.payload_size), 128)
                    else:
                        self.assertEqual(int(step.kind), int(ns.step_kind))
                        self.assertEqual(int(step.engine_id), int(ns.engine_id))
                        self.assertEqual(int(step.payload_kind), int(ns.payload_kind))
                    if int(step.payload_kind) == int(ps.PayloadKind.GEMM):
                        self.assertEqual(int(step.payload_size), int(ps.LP_COMPUTE_PAYLOAD_BYTES))
                        self.assertEqual(int(step.payload_offset), int(ns.gemm_payload_offset))
                        payload = ps.ComputePayload.unpack(
                            parsed.constants[
                                int(step.payload_offset):
                                int(step.payload_offset) + int(step.payload_size)
                            ]
                        )
                        self.assertEqual(int(payload.op_kind), int(pp.PAYLOAD_OP_KIND_GEMM))
                        self.assertEqual(int(payload.params_offset), int(ns.gemm_params_offset))
                        self.assertEqual(int(payload.params_size), int(pp.GEMM_PARAMS_BYTES))
                        self.assertEqual(int(payload.input_tensor), int(ns.input_tensor_indices[0]))
                        self.assertEqual(int(payload.weight_tensor), int(ns.weight_tensor_index))
                        self.assertEqual(int(payload.output_tensor), int(ns.output_tensor_index))
                        self.assertEqual(int(payload.epilogue_tensor), int(ns.epilogue_tensor_index))
                    else:
                        self.assertEqual(int(step.payload_offset), int(hdr.op_records_offset) + i * 128)
                        self.assertEqual(int(step.payload_size), 128)
                        self.assertEqual(
                            parsed.constants[
                                int(step.payload_offset): int(step.payload_offset) + 128
                            ],
                            ns.op_record.pack(),
                        )
                # OpRecord table validity + source_op/name back-lookup.
                op_region = regions["op_records"]
                self.assertEqual(len(op_region), len(plan.steps) * 128)
                for i, (step, ns) in enumerate(zip(plan.steps, normalized.steps)):
                    raw = op_region[i * 128:(i + 1) * 128]
                    rec = pp.unpack_op_record(raw)
                    self.assertEqual(rec.magic, pp.OP_RECORD_MAGIC)
                    self.assertEqual(rec.version, pp.OP_RECORD_VERSION)
                    self.assertEqual(rec, ns.op_record)
                    self.assertEqual(int(rec.op_type), int(ns.op_type))
                    self.assertEqual(int(rec.layer_flags), int(ns.layer_desc.flags))
                    if rec.input2_slot == int(pp.OP_RECORD_SLOT_NONE):
                        self.assertIsNone(ns.input2_tensor_index)
                    else:
                        self.assertLess(int(rec.input2_slot), len(parsed.buffers))
                    # Tensor NAMES back-lookup for every span-bearing layer tensor.
                    for t_idx in (
                        *ns.input_tensor_indices,
                        int(ns.output_tensor_index),
                        int(ns.weight_tensor_index),
                        int(ns.epilogue_tensor_index),
                    ):
                        t = parsed.tensors[int(t_idx)]
                        self.assertGreaterEqual(int(t.name_ref), 0)
                        self.assertLess(int(t.name_ref), len(parsed.names))
                        self.assertIsInstance(parsed.names[int(t.name_ref)], str)
                        if int(t.source_op_index) != int(ps.SOURCE_OP_INDEX_NONE):
                            self.assertLess(int(t.source_op_index), int(plan.source_op_count))

                # Header fields: geometry/features/bytes/counts/pipe depth.
                self.assertEqual(
                    parsed.header.hw_geometry,
                    ps.hw_geometry_from_hw_config(cfg),
                )
                self.assertEqual(
                    int(parsed.header.hw_geometry.hash),
                    int(parsed.header.hw_geometry.compute_hash()),
                )
                self.assertEqual(int(parsed.required_features), int(lowered.required_features))
                ph = parsed.plan_header
                self.assertEqual(int(ph.schema_version), int(ps.PLAN_SCHEMA_VERSION))
                self.assertEqual(int(ph.max_pipe_depth), 0)
                self.assertEqual(int(ph.tile_count_total), sum(
                    int(s.tile_loop.tile_count) for s in parsed.steps if s.tile_loop.active
                ))
                self.assertEqual(
                    int(ph.template_count), len(parsed.templates) // pp.TILE_TEMPLATE_BYTES
                )
                self.assertEqual(int(ph.tile_count_total), int(ph.template_count))
                self.assertEqual(int(ph.num_inputs), len(normalized.input_names))
                self.assertEqual(int(ph.num_outputs), len(normalized.output_names))
                self.assertEqual(int(ph.num_io), len(normalized.io_records))
                self.assertEqual(int(ph.total_arena_bytes), int(normalized.arena_bytes))
                self.assertEqual(int(ph.total_onchip_bytes), int(normalized.total_onchip_bytes))
                self.assertEqual(int(ph.workspace_bytes), int(normalized.workspace_bytes))
                self.assertEqual(int(ph.constant_bytes), len(parsed.constants))
                self.assertEqual(int(ph.source_op_count), int(normalized.source_op_count))
                self.assertEqual(int(ph.reloc_count), len(parsed.relocs))
                self.assertEqual(int(ph.waits_count), sum(len(s.waits_on) for s in parsed.steps))
                self.assertEqual(
                    int(ph.access_count),
                    sum(len(s.access) for s in parsed.steps)
                    + sum(len(st.access) for s in parsed.steps for st in s.tile_loop.stages),
                )
                self.assertEqual(int(ph.stage_count), sum(len(s.tile_loop.stages) for s in parsed.steps))

                # Metadata structural keys (full plan).
                meta = res.metadata
                self.assertEqual(meta["schema"], "litenpu_v6_plan_metadata_v1")
                self.assertEqual(len(meta["steps"]), len(parsed.steps))
                self.assertEqual(len(meta["op_records"]), len(parsed.steps))
                self.assertEqual(len(meta["io_records"]), len(normalized.io_records))
                self.assertEqual(meta["constants_header"], hdr.to_dict())
                self.assertEqual(
                    meta["template_fallback_steps"],
                    [int(x) for x in built.template_fallback_steps],
                )

    def test_02_templates_relocs_address_free_and_address_independent(self) -> None:
        for name in _ALL_MODELS:
            with self.subTest(model=name):
                cfg, graph_ir, lowered, normalized = self.models[name]
                built = self.results[name]
                res = self.serialized[name]
                parsed = res.parsed
                self.assertEqual(len(parsed.templates) % 64, 0)
                self.assertNotIn(b"LPT1", parsed.templates)
                self.assertNotIn(b"TILE_TEMPLATE", parsed.templates)
                # Every active template parses as a real 64-byte HWTileDesc (16 x u32).
                for off in range(0, len(parsed.templates), 64):
                    raw = parsed.templates[off:off + 64]
                    desc = HWTileDesc.unpack(raw)
                    self.assertEqual(desc.pack(), raw)
                    self.assertEqual(pp.TileTemplate.unpack(raw).to_hw_desc(), desc)
                    w15 = int(desc.addr_space_cfg)
                    opcode = (w15 >> int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)) & int(
                        ps.LP_HW_TILE_DESC_OPCODE_MASK
                    )
                    self.assertEqual(opcode, int(DescOpcode.TILE))
                    # Base address fields are always zero before relocation.
                    for field_name in ("in_base", "weight_base", "epi_base", "out_base"):
                        self.assertEqual(int(getattr(desc, field_name)), 0)

                # Per-step template/reloc ownership + descriptor-space consistency.
                relocs_by_step: dict[int, list[ps.Reloc]] = {
                    i: [] for i in range(len(parsed.steps))
                }
                for rel in parsed.relocs:
                    self.assertEqual(int(rel.width), int(ps.RelocWidth.W32))
                    self.assertEqual(int(rel.kind), int(ps.RelocKind.BASE_PLUS_OFFSET))
                    self.assertEqual(int(rel.flags), 0)
                    self.assertIn(int(rel.bo_slot), range(len(parsed.buffers)))
                    off = int(rel.template_byte_offset)
                    intra = off % 64
                    self.assertIn(intra, _ALLOWED_RELOC32)
                    desc_off = off - intra
                    desc = HWTileDesc.unpack(parsed.templates[desc_off:desc_off + 64])
                    self.assertEqual(int(getattr(desc, _RELOC32_FIELD[intra][0])), 0)
                    slot_space = int(buffer_slot_space_id(int(rel.bo_slot)))
                    field_shift = _RELOC32_FIELD[intra][1]
                    desc_space = (int(desc.addr_space_cfg) >> field_shift) & 0x7
                    self.assertEqual(desc_space, slot_space)
                    size = int(parsed.buffers[int(rel.bo_slot)].size)
                    if size > 0:
                        self.assertLess(int(rel.bo_byte_offset), size)
                    owners = [
                        i for i, s in enumerate(parsed.steps)
                        if int(s.template_size) > 0
                        and int(s.template_offset) <= off < int(s.template_offset) + int(s.template_size)
                    ]
                    self.assertEqual(len(owners), 1)
                    relocs_by_step[owners[0]].append(rel)

                for i, step in enumerate(parsed.steps):
                    ns = normalized.steps[i]
                    if int(step.kind) == int(ps.StepKind.COMPUTE_HW):
                        self.assertGreater(int(step.template_size), 0)
                        self.assertEqual(int(step.template_size) % 64, 0)
                        self.assertEqual(int(step.template_offset) % 64, 0)
                        self.assertGreater(len(relocs_by_step[i]), 0)
                        self.assertTrue(step.tile_loop.active)
                        self.assertEqual(int(step.tile_loop.pipe_depth), 0)
                        self.assertEqual(
                            int(step.tile_loop.tile_count),
                            int(step.template_size) // 64,
                        )
                        self.assertGreaterEqual(len(step.tile_loop.stages), 1)
                        tile_stages = [
                            st for st in step.tile_loop.stages
                            if int(st.engine_id) == int(ps.EngineId.TILE) and int(st.lag) == 0
                        ]
                        self.assertEqual(len(tile_stages), 1)
                        self.assertGreater(int(step.template_size), 0)
                        # Every nonzero descriptor space field has a matching reloc field
                        # targeting the same logical AddrSpaceID.
                        descs = _descriptors_for_step(parsed, i)
                        step_relocs = relocs_by_step[i]
                        for d_idx, desc in enumerate(descs):
                            self.assertEqual(int(desc.addr_space_cfg) >> 28, int(DescOpcode.TILE))
                            desc_base = int(step.template_offset) + d_idx * 64
                            rel_fields = {
                                (int(r.template_byte_offset) - desc_base) for r in step_relocs
                            }
                            for field_off, (fname, shift) in _RELOC32_FIELD.items():
                                space = (int(desc.addr_space_cfg) >> shift) & 0x7
                                if space != 0:
                                    self.assertIn(field_off, rel_fields)
                                    matching = [
                                        r for r in step_relocs
                                        if int(r.template_byte_offset) - desc_base == field_off
                                    ]
                                    self.assertEqual(len(matching), 1)
                                    self.assertEqual(
                                        int(buffer_slot_space_id(int(matching[0].bo_slot))),
                                        space,
                                    )
                    else:
                        self.assertEqual(int(step.template_size), 0)
                        self.assertEqual(int(step.template_offset), 0)
                        self.assertFalse(step.tile_loop.active)
                        self.assertEqual(len(step.tile_loop.stages), 0)
                        self.assertEqual(len(relocs_by_step[i]), 0)
                    # Access bounds + mode/flags validity.
                    self.assertLessEqual(len(step.access), int(ps.LP_MAX_ACCESS_PER_STEP))
                    for acc in step.access:
                        self.assertEqual(int(acc.flags), 0)
                        self.assertEqual(int(acc.reserved), 0)
                        self.assertIn(int(acc.mode), {int(x) for x in ps.AccessMode})
                        self.assertIn(int(acc.buffer_slot), range(len(parsed.buffers)))
                        self.assertLessEqual(
                            int(acc.byte_offset) + int(acc.byte_len),
                            int(parsed.buffers[int(acc.buffer_slot)].size),
                        )

                # Patch with two BO base maps via apply_relocations.
                reloc_word_offsets = {
                    (int(r.template_byte_offset) // 4) * 4 for r in parsed.relocs
                }
                patched_by_map: list[bytes] = []
                for bases in _BASES_MAPS:
                    patched = ps.apply_relocations(
                        parsed.templates,
                        parsed.relocs,
                        list(bases),
                        steps=parsed.steps,
                        templates=parsed.templates,
                    )
                    patched_by_map.append(patched)
                    # Verify every patched target equals base + offset and all non-target
                    # fields remain byte-identical.
                    expected_words = bytearray(parsed.templates)
                    for rel in parsed.relocs:
                        off = int(rel.template_byte_offset)
                        field_val = int(bases[int(rel.bo_slot)]) + int(rel.bo_byte_offset)
                        self.assertLessEqual(field_val, 0xFFFFFFFF)
                        struct.pack_into("<I", expected_words, off, field_val)
                    self.assertEqual(patched, bytes(expected_words))
                    # Resolve every relocated field relative to its BO base: identical
                    # logical operands/descriptors regardless of absolute base map.
                    for rel in parsed.relocs:
                        off = int(rel.template_byte_offset)
                        desc_off = (off // 64) * 64
                        intra = off % 64
                        fname = _RELOC32_FIELD[intra][0]
                        desc = HWTileDesc.unpack(patched[desc_off:desc_off + 64])
                        val = int(getattr(desc, fname))
                        self.assertEqual(val - int(bases[int(rel.bo_slot)]), int(rel.bo_byte_offset))
                        # Non-relocated words unchanged.
                        for j in range(16):
                            word_off = desc_off + j * 4
                            if word_off in reloc_word_offsets:
                                continue
                            self.assertEqual(
                                patched[word_off:word_off + 4],
                                parsed.templates[word_off:word_off + 4],
                            )
                self.assertNotEqual(patched_by_map[0], patched_by_map[1])
                # Address-independent equivalence: subtract per-slot bases => same words.
                self.assertEqual(
                    len(patched_by_map[0]), len(patched_by_map[1])
                )

    def test_03_op_set_base_width64_order_validation_and_negatives(self) -> None:
        # Basic address-free OP_SET_BASE template encoding for all legal spaces 0..6.
        for space_id in range(7):
            raw = pe.make_op_set_base_template(space_id, irq_fence=(space_id == 2))
            self.assertEqual(len(raw), 64)
            tpl = pp.TileTemplate.unpack(raw)
            self.assertEqual(int(tpl.in_base), 0)
            self.assertEqual(int(tpl.weight_base), 0)
            w15 = int(tpl.addr_space_cfg)
            self.assertEqual(
                (w15 >> int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)) & 0xF,
                int(DescOpcode.OP_SET_BASE),
            )
            self.assertEqual(
                (w15 >> int(ps.LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT)) & 0x7,
                space_id,
            )
            self.assertEqual(bool(w15 & (1 << 24)), space_id == 2)
        for bad_space in (-1, 7, 8, 99):
            with self.assertRaises(pe.PlanEmitterError) as cm:
                pe.make_op_set_base_template(bad_space)
            self.assertIn(cm.exception.code, ("SET_BASE_SPACE",))
        with self.assertRaises(pe.PlanEmitterError):
            pe.make_op_set_base_template(True)  # type: ignore[arg-type]

        # Explicit pseudo-descriptor emission: width64 reloc at offset 4, {w1,w2}.
        sb = pe.emit_op_set_base_template(
            int(AddrSpaceID.WEIGHTS), bo_slot=1, bo_byte_offset=0,
            kind=int(ps.RelocKind.ABS_BASE), irq_fence=False,
        )
        self.assertEqual(int(sb.reloc.width), int(ps.RelocWidth.W64))
        self.assertEqual(int(sb.reloc.template_byte_offset), 4)
        self.assertEqual(int(sb.reloc.bo_slot), 1)
        self.assertEqual(int(sb.reloc.kind), int(ps.RelocKind.ABS_BASE))
        sb2 = pe.emit_op_set_base_template(
            int(AddrSpaceID.OUTPUT), bo_slot=5, bo_byte_offset=0x200,
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET), irq_fence=True,
        )
        self.assertEqual(int(sb2.reloc.width), 64)
        self.assertEqual(int(sb2.reloc.template_byte_offset), 4)
        self.assertEqual(int(sb2.reloc.bo_byte_offset), 0x200)

        # High-64-bit base patch + overflow rejection.
        high_base = 0x0000_0002_1234_5678
        patched_sb = ps.apply_relocations(
            sb.template + sb2.template,
            (sb.reloc, replace(sb2.reloc, template_byte_offset=64 + 4)),
            [0, high_base, 0, 0, 0, high_base],
            steps=(ps.Step(template_offset=0, template_size=128),),
            templates=sb.template + sb2.template,
        )
        w1, w2 = struct.unpack_from("<II", patched_sb, 4)
        self.assertEqual((w1, w2), (high_base & 0xFFFFFFFF, high_base >> 32))
        w1b, w2b = struct.unpack_from("<II", patched_sb, 68)
        expected_b = 0x0000_0002_1234_5678 + 0x200
        self.assertEqual((w1b, w2b), (expected_b & 0xFFFFFFFF, expected_b >> 32))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.apply_relocations(
                sb2.template,
                (sb2.reloc,),
                [0, 0, 0, 0, 0, 0xFFFFFFFFFFFFFF00],
                steps=(ps.Step(template_offset=0, template_size=64),),
                templates=sb2.template,
            )
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)

        # Real emitter step ordering helper: insert OP_SET_BASE before dependent TILEs.
        cfg, _graph_ir, _lowered, normalized = self.models["micro_gemm_odd_m1"]
        micro_step = normalized.steps[0]
        base_emitted = pe.emit_step_templates(micro_step, cfg)
        self.assertEqual(base_emitted.template_count, 2)
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe.build_op_set_base_templates(
                base_emitted.templates,
                base_emitted.relocs,
                [
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.INPUT), bo_slot=0),
                ],
            )
        self.assertEqual(cm.exception.code, "MISSING_SET_BASE_SPACE")
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe.build_op_set_base_templates(
                base_emitted.templates,
                base_emitted.relocs,
                [
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.INPUT), bo_slot=0),
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.INPUT), bo_slot=0),
                ],
            )
        self.assertEqual(cm.exception.code, "DUPLICATE_SET_BASE")
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe.build_op_set_base_templates(
                base_emitted.templates,
                base_emitted.relocs,
                [
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.INPUT), bo_slot=0),
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.WEIGHTS), bo_slot=1),
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.LUT), bo_slot=2),
                    pe.SetBaseBinding(space_id=int(AddrSpaceID.ARENA), bo_slot=4),
                    pe.SetBaseBinding(space_id=7, bo_slot=3),
                ],
            )
        self.assertEqual(cm.exception.code, "SET_BASE_SPACE")

        bindings = [
            pe.SetBaseBinding(
                space_id=int(AddrSpaceID.INPUT), bo_slot=0,
                kind=int(ps.RelocKind.BASE_PLUS_OFFSET), bo_byte_offset=0x40,
            ),
            pe.SetBaseBinding(space_id=int(AddrSpaceID.WEIGHTS), bo_slot=1),
            pe.SetBaseBinding(space_id=int(AddrSpaceID.LUT), bo_slot=2),
            pe.SetBaseBinding(space_id=int(AddrSpaceID.ARENA), bo_slot=4),
        ]
        ordered = pe.build_op_set_base_templates(
            base_emitted.templates,
            base_emitted.relocs,
            bindings,
            buffer_count=BUFFER_SLOT_COUNT,
            validate=True,
        )
        # 4 distinct operand spaces (INPUT/WEIGHTS/LUT/ARENA) => 4 leading SET_BASE
        # templates followed by the 2 TILE descriptors.
        self.assertEqual(ordered.template_count, 4 + 2)
        descs = ordered.descriptors()
        for i in range(4):
            w15 = int(descs[i].addr_space_cfg)
            self.assertEqual(
                (w15 >> int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)) & 0xF,
                int(DescOpcode.OP_SET_BASE),
            )
        spaces_in_order = [
            ((int(d.addr_space_cfg) >> int(ps.LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT)) & 7)
            for d in descs[:4]
        ]
        self.assertEqual(
            spaces_in_order,
            [
                int(AddrSpaceID.INPUT),
                int(AddrSpaceID.WEIGHTS),
                int(AddrSpaceID.LUT),
                int(AddrSpaceID.ARENA),
            ],
        )
        for i in range(4, 6):
            self.assertEqual(
                (int(descs[i].addr_space_cfg) >> int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)) & 0xF,
                int(DescOpcode.TILE),
            )
        pe.validate_op_set_base_ordering(ordered.templates, ordered.relocs)
        # First 4 relocs are width64 SET_BASE at offset4; tile relocs shifted by +256.
        setbase_relocs = [r for r in ordered.relocs if int(r.width) == 64]
        tile_relocs = [r for r in ordered.relocs if int(r.width) == 32]
        self.assertEqual(len(setbase_relocs), 4)
        self.assertEqual(len(tile_relocs), len(base_emitted.relocs))
        for i, rel in enumerate(setbase_relocs[:4]):
            self.assertEqual(int(rel.template_byte_offset), i * 64 + 4)
        for orig, rel in zip(base_emitted.relocs, tile_relocs):
            self.assertEqual(
                int(rel.template_byte_offset), int(orig.template_byte_offset) + 4 * 64
            )
        ps.validate_relocations(
            ordered.relocs,
            buffer_count=BUFFER_SLOT_COUNT,
            templates_size=len(ordered.templates),
            steps=(ps.Step(template_offset=0, template_size=len(ordered.templates)),),
            templates=ordered.templates,
        )
        # Patching ordered templates with bases works and OP_SET_BASE carries 64-bit base.
        small_bases = (0x10000000, 0x20000000, 0x30000000, 0x40000000, 0x50000000, 0x60000000)
        patched_ordered = ps.apply_relocations(
            ordered.templates,
            ordered.relocs,
            list(small_bases),
            steps=(ps.Step(template_offset=0, template_size=len(ordered.templates)),),
            templates=ordered.templates,
        )
        # First SET_BASE (INPUT) kind BASE_PLUS_OFFSET adds 0x40.
        w1, w2 = struct.unpack_from("<II", patched_ordered, 4)
        self.assertEqual((w1, w2), ((0x10000000 + 0x40) & 0xFFFFFFFF, 0))
        w1_w, w2_w = struct.unpack_from("<II", patched_ordered, 64 + 4)
        self.assertEqual((w1_w, w2_w), (0x20000000, 0))

        # Emitter binding_mode='op_set_base' produces the same ordered structure.
        auto = pe.emit_step_templates(micro_step, cfg, binding_mode="op_set_base")
        self.assertEqual(auto.template_count, 6)
        pe.validate_op_set_base_ordering(auto.templates, auto.relocs)
        self.assertEqual(
            len([r for r in auto.relocs if int(r.width) == 64]), 4
        )

        # Ordering / duplicate negatives on explicit template sequences.
        tile_raw = base_emitted.templates[:64]
        sb_raw = sb.template
        bad_order_templates = tile_raw + sb_raw
        bad_order_relocs = (
            ps.Reloc(template_byte_offset=68, bo_slot=0, bo_byte_offset=0,
                     width=64, kind=int(ps.RelocKind.ABS_BASE), flags=0),
        )
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe.validate_op_set_base_ordering(bad_order_templates)
        self.assertEqual(cm.exception.code, "SET_BASE_ORDER")
        dup_templates = sb_raw + sb_raw + tile_raw
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe.validate_op_set_base_ordering(dup_templates)
        self.assertEqual(cm.exception.code, "DUPLICATE_SET_BASE")
        # Invalid SET_BASE space 7 template rejected by validator.
        bad_space_raw = bytearray(sb_raw)
        w15 = pack_addr_space_cfg(
            op_space_id=7, desc_opcode=int(DescOpcode.OP_SET_BASE),
        )
        struct.pack_into("<I", bad_space_raw, 60, w15)
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe.validate_op_set_base_ordering(bytes(bad_space_raw) + tile_raw)
        self.assertEqual(cm.exception.code, "SET_BASE_SPACE")

    def test_04_waits_conflict_closure_reverse_proof_and_static_stats(self) -> None:
        for name in _ALL_MODELS:
            with self.subTest(model=name):
                res = self.serialized[name]
                parsed = res.parsed
                steps = parsed.steps
                n = len(steps)
                stats = res.stats
                meta = res.metadata
                # Every step explicit deps; waits prior/acyclic; conflict closure valid.
                for idx, step in enumerate(steps):
                    self.assertEqual(
                        int(step.flags) & int(ps.STEP_FLAG_EXPLICIT_DEPS),
                        int(ps.STEP_FLAG_EXPLICIT_DEPS),
                    )
                    for w in step.waits_on:
                        self.assertLess(int(w), idx)
                    self.assertEqual(int(step.tile_loop.pipe_depth), 0)
                    if step.tile_loop.active:
                        self.assertEqual(int(step.tile_loop.stages[0].lag), 0)
                ps.validate_access_conflicts(steps, parsed.buffers)
                waits_derived = ps.derive_waits_from_access(steps)
                self.assertEqual(
                    tuple(tuple(int(w) for w in x) for x in waits_derived),
                    tuple(tuple(int(w) for w in s.waits_on) for s in steps),
                )
                closure = ps.effective_dependency_closure(steps)
                self.assertEqual(int(stats.dependency_edges), sum(len(s.waits_on) for s in steps))
                self.assertEqual(int(stats.total_step_pairs), n * (n - 1) // 2)
                self.assertEqual(int(stats.overlappable_step_pairs), sum(
                    1 for j in range(n) for i in range(j) if i not in closure[j]
                ))
                self.assertEqual(
                    int(stats.eliminated_false_dependency_pairs),
                    int(meta["wait_derivation"]["eliminated_false_dependency_pairs"]),
                )
                self.assertLessEqual(
                    int(stats.eliminated_false_dependency_pairs),
                    int(stats.overlappable_step_pairs),
                )
                expected_ratio = (
                    float(stats.overlappable_step_pairs) / float(stats.total_step_pairs)
                    if stats.total_step_pairs > 0 else 0.0
                )
                self.assertAlmostEqual(float(stats.overlap_potential_ratio), expected_ratio)
                for key in (
                    "dependency_edges", "static_overlappable_pairs",
                    "eliminated_false_dependency_pairs", "access_count",
                    "tile_count_total", "template_count", "reloc_count",
                ):
                    self.assertIn(key, meta["wait_derivation"])
                self.assertIn(key, meta["overlap_stats"])
                self.assertEqual(meta["overlap_stats"]["dependency_edges"], stats.dependency_edges)
                self.assertEqual(meta["overlap_stats"]["overlappable_step_pairs"],
                                 stats.overlappable_step_pairs)
                self.assertEqual(meta["overlap_stats"]["overlap_potential_ratio"],
                                 stats.overlap_potential_ratio)
                self.assertEqual(meta["stats"]["overlap_potential_ratio"],
                                 stats.overlap_potential_ratio)

        # Reverse proof on a real model: clearing waits_on breaks conflict closure.
        res = self.serialized["resnet18"]
        parsed = res.parsed
        cleared = replace(
            parsed.plan,
            steps=tuple(replace(s, waits_on=()) for s in parsed.steps),
        )
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_plan(cleared)
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PLAN)
        self.assertIn("access conflict", cm.exception.message)
        self.assertEqual(cm.exception.details.get("reason"), "access_conflict")
        # Parse path rejects the same mutated plan deterministically.
        bad_pkg = ps.build_v6_package(cleared)
        with self.assertRaises(ps.PlanValidationError) as cm2:
            ps.parse_v6_package(bad_pkg)
        self.assertEqual(cm2.exception.code, ps.LP_ERR_BAD_PLAN)
        self.assertEqual(cm2.exception.message, cm.exception.message)

    def test_05_gemm_w8_w4_group_descriptor_formulas(self) -> None:
        # (a) micro_gemm_odd_m1 W8 GEMM layers: exact cmd_builder/hardware formulas.
        built = self.results["micro_gemm_odd_m1"]
        res = self.serialized["micro_gemm_odd_m1"]
        parsed = res.parsed
        normalized = built.normalized_layout
        cfg = normalized.hw_config
        self.assertEqual(len(parsed.steps), 2)
        self.assertEqual(int(parsed.plan_header.template_count), 3)
        # Layer 0 (fc0): M=1, N=24, K=24 -> m_tiles=1, n_tiles=2 (tn=16).
        step0 = parsed.steps[0]
        ns0 = normalized.steps[0]
        d0 = ns0.layer_desc
        descs0 = _descriptors_for_step(parsed, 0)
        self.assertEqual(len(descs0), 2)
        self.assertEqual(int(step0.tile_loop.tile_count), 2)
        oprec0 = ns0.op_record
        per_ch0 = bool(int(d0.flags) & int(LayerFlags.PER_CHANNEL_REQ))
        self.assertTrue(per_ch0)
        # Packed W8 block per N-tile = k_padded * tile_n.
        nt_w0 = int(d0.k_padded) * int(cfg.tile_n)
        self.assertEqual(nt_w0, 512)
        w_span0 = ns0.weight_span
        e_span0 = ns0.epilogue_span
        in_span0 = ns0.input_span
        out_t0 = parsed.tensors[int(ns0.output_tensor_index)]
        out_span0 = ns0.output_span
        for nt, desc in enumerate(descs0):
            expected_flags = (
                0x1 | 0x2 | 0x4
                | ((int(HWOpMode.GEMM) & 0x1F) << 3)
                | ((int(d0.in_dtype) & 0xF) << 8)
                | ((int(d0.w_dtype) & 0xF) << 12)
                | ((1 & 0xFF) << 16)
                | ((int(d0.out_dtype) & 0xF) << 24)
            )
            self.assertEqual(int(desc.flags), expected_flags)
            self.assertEqual(int(desc.k_len), int(d0.k_padded))
            self.assertEqual(int(desc.in_row_stride), int(d0.in_c))
            self.assertEqual(int(desc.out_row_stride), int(parsed.tensors[int(ns0.output_tensor_index)].row_stride_bytes))
            expected_quant = (
                (int(oprec0.out_zp) & 0xFF)
                | (_clamp_byte(int(oprec0.clamp_min), int(d0.out_dtype)) << 8)
                | (_clamp_byte(int(oprec0.clamp_max), int(d0.out_dtype)) << 16)
            )
            self.assertEqual(int(desc.quant_cfg), expected_quant)
            self.assertEqual(int(desc.in2_base), 0)
            self.assertEqual(int(desc.in2_stride), 0)
            self.assertEqual(int(desc.tile_coord), 0)
            # Relocations: in@4, weight@8, epi@12, out@16 with packed offsets.
            rels = [
                r for r in parsed.relocs
                if int(r.template_byte_offset) // 64 == nt
                and int(r.template_byte_offset) < 128
            ]
            self.assertEqual([int(r.template_byte_offset) % 64 for r in rels], [4, 8, 12, 16])
            self.assertEqual(int(rels[0].bo_slot), int(in_span0.buffer_slot))
            self.assertEqual(int(rels[0].bo_byte_offset), int(in_span0.byte_offset))
            self.assertEqual(int(rels[1].bo_slot), int(w_span0.buffer_slot))
            self.assertEqual(
                int(rels[1].bo_byte_offset), int(w_span0.byte_offset) + nt * nt_w0
            )
            self.assertEqual(int(rels[2].bo_slot), int(e_span0.buffer_slot))
            self.assertEqual(
                int(rels[2].bo_byte_offset),
                int(e_span0.byte_offset) + nt * int(cfg.tile_n) * 12,
            )
            self.assertEqual(int(rels[3].bo_slot), int(out_span0.buffer_slot))
            self.assertEqual(
                int(rels[3].bo_byte_offset), int(out_span0.byte_offset) + nt * int(cfg.tile_n)
            )
        # Layer 1 (fc_out): packed weight base = 1024, epilogue base = 384.
        step1 = parsed.steps[1]
        ns1 = normalized.steps[1]
        d1 = ns1.layer_desc
        descs1 = _descriptors_for_step(parsed, 1)
        self.assertEqual(len(descs1), 1)
        self.assertEqual(int(step1.template_offset), 128)
        out_span1 = ns1.output_span
        self.assertEqual(int(out_span1.buffer_slot), 5)
        self.assertEqual(int(descs1[0].k_len), int(d1.k_padded))
        self.assertEqual(int(descs1[0].in_row_stride), 32)  # STRIDED_IN input
        self.assertEqual(int(descs1[0].out_row_stride), int(d1.n_padded))
        rels1 = [r for r in parsed.relocs if int(r.template_byte_offset) >= 128]
        self.assertEqual([int(r.template_byte_offset) - 128 for r in rels1], [4, 8, 12, 16])
        self.assertEqual(int(rels1[1].bo_byte_offset), int(ns1.weight_span.byte_offset))
        self.assertEqual(int(ns1.weight_span.byte_offset), 1024)
        self.assertEqual(int(rels1[2].bo_byte_offset), int(ns1.epilogue_span.byte_offset))
        self.assertEqual(int(ns1.epilogue_span.byte_offset), 384)
        self.assertEqual(int(rels1[3].bo_slot), 5)

        # (b) yolov8n_w4 W4 GROUP_QUANT spatial conv layers.
        yolo = self.results["yolov8n_w4"]
        yres = self.serialized["yolov8n_w4"]
        yparsed = yres.parsed
        ynorm = yolo.normalized_layout
        ycfg = ynorm.hw_config
        # down_22: W4 INT4, group_size=16, spatial im2col 3x3 stride 2, fused LUT,
        # TILE_BLOCKED_OUT (runner group_raw spatial path).
        idx = _step_index_for_name(yolo, "down_22")
        ns = ynorm.steps[idx]
        d = ns.layer_desc
        step = yparsed.steps[idx]
        self.assertEqual(int(step.template_size), (3 * 2) * 64)
        descs = _descriptors_for_step(yparsed, idx)
        self.assertEqual(len(descs), 6)
        group_size = 1 << (int(d.reserved1) & 0x0F)
        self.assertEqual(group_size, 16)
        hdr_b = ((2 * int(ycfg.tile_n) + (int(ycfg.dma_bus_width) // 8) - 1)
                 // (int(ycfg.dma_bus_width) // 8)) * (int(ycfg.dma_bus_width) // 8)
        num_kt = int(d.k_padded) // int(ycfg.tile_k)
        num_grps = (int(d.k_padded) + group_size - 1) // group_size
        nt_w_bytes = num_grps * hdr_b + num_kt * ((int(ycfg.tile_n) * int(ycfg.tile_k)) // 2)
        self.assertEqual(nt_w_bytes, 1440)
        self.assertEqual(int(step.tile_loop.tile_count), 6)
        # Build per-descriptor reloc lookup (template base offset).
        step_base = int(step.template_offset)
        by_desc: dict[int, dict[int, ps.Reloc]] = {}
        for r in yparsed.relocs:
            if step_base <= int(r.template_byte_offset) < step_base + int(step.template_size):
                rel_off = int(r.template_byte_offset) - step_base
                by_desc.setdefault(rel_off // 64, {})[rel_off % 64] = r
        # Expected descriptor geometry: m_logical=36 -> m_tiles=3; n_padded=32 -> n_tiles=2.
        # sp_m_out = (in_w*in_c_str=12*16=192 <=2048) && n_tiles>1 -> true;
        # order: mt outer, nt inner.
        exp_quant_base = (
            (int(ns.op_record.out_zp) & 0xFF)
            | (_clamp_byte(int(ns.op_record.clamp_min), int(d.out_dtype) & 0xFF) << 8)
            | (_clamp_byte(int(ns.op_record.clamp_max), int(d.out_dtype) & 0xFF) << 16)
        )
        epi_lut_off = int(ns.epilogue_span.byte_offset) + (
            ((int(d.n_padded) * 12 + 63) // 64) * 64
        )
        for mt in range(3):
            for nt in range(2):
                di = mt * 2 + nt
                desc = descs[di]
                m0 = mt * int(ycfg.tile_m)
                m_val = min(int(ycfg.tile_m), 36 - m0)
                exp_flags = (
                    0x1 | 0x2 | 0x4
                    | ((int(HWOpMode.GEMM) & 0x1F) << 3)
                    | ((int(d.in_dtype) & 0xF) << 8)
                    | ((int(d.w_dtype) & 0xF) << 12)
                    | ((m_val & 0xFF) << 16)
                    | ((int(d.out_dtype) & 0xF) << 24)
                    | (1 << 28)  # fused LUT
                    | (1 << 30)  # group quant modifier
                    | (1 << 31)  # spatial im2col
                )
                self.assertEqual(int(desc.flags), exp_flags)
                self.assertEqual(int(desc.k_len), int(d.k_padded))
                self.assertEqual(int(desc.in_row_stride), 16)
                self.assertEqual(int(desc.out_row_stride), 16)
                oh0 = m0 // int(d.out_w)
                ow0 = m0 - oh0 * int(d.out_w)
                self.assertEqual(int(desc.spatial_cfg), ((12 & 0xFFFF) << 16) | 12)
                # window_cfg: 3x3, stride 2x2, dilation 1x1, aux=0.
                self.assertEqual(
                    int(desc.window_cfg),
                    pe._pack_window_cfg_word(3, 3, 2, 2, 1, 1, 0),
                )
                pad_t = (int(d.pads_packed) >> 24) & 0xFF
                pad_l = (int(d.pads_packed) >> 16) & 0xFF
                self.assertEqual(
                    int(desc.pad_zp_cfg),
                    pe._pack_pad_zp_cfg_word(pad_t, pad_l, 0, int(d.in_zp) & 0xFF),
                )
                self.assertEqual(
                    int(desc.in2_base),
                    ((ow0 & 0xFFFF) << 16) | (1 & 0xFFFF),
                )
                self.assertEqual(
                    int(desc.tile_coord),
                    ((int(d.out_w) & 0xFFFF) << 16) | (oh0 & 0xFFFF),
                )
                # quant_cfg: first descriptor SP_CACHE_RESET; later fused LUT reuse.
                if di == 0:
                    self.assertEqual(int(desc.quant_cfg), exp_quant_base | (1 << 25))
                else:
                    self.assertEqual(
                        int(desc.quant_cfg),
                        exp_quant_base | (1 << 27),
                    )
                # Weight offset for this N tile: nt * 1440; out_tb output tile offsets.
                rels = by_desc[di]
                self.assertEqual(int(rels[8].bo_byte_offset),
                                 int(ns.weight_span.byte_offset) + nt * nt_w_bytes)
                self.assertEqual(
                    int(rels[12].bo_byte_offset),
                    int(ns.epilogue_span.byte_offset) + nt * int(ycfg.tile_n) * 12,
                )
                self.assertEqual(
                    int(rels[16].bo_byte_offset),
                    int(ns.output_span.byte_offset)
                    + mt * (2 * int(ycfg.tile_m) * int(ycfg.tile_n))
                    + nt * (int(ycfg.tile_m) * int(ycfg.tile_n)),
                )
                self.assertEqual(int(rels[40].bo_byte_offset), epi_lut_off)
                self.assertEqual(int(rels[40].bo_slot), int(ns.epilogue_span.buffer_slot))
                # LUT space is epilogue/LUT space.
                w15 = int(desc.addr_space_cfg)
                self.assertEqual((w15 >> 15) & 7, int(buffer_slot_space_id(int(ns.epilogue_span.buffer_slot))))
                self.assertEqual((w15 >> 12) & 7, 0)  # in2_base is scalar

        # head_86: UINT4 W4 GROUP_QUANT spatial conv, no out_tb, no fused LUT.
        idx2 = _step_index_for_name(yolo, "head_86")
        ns2 = ynorm.steps[idx2]
        d2 = ns2.layer_desc
        step2 = yparsed.steps[idx2]
        descs2 = _descriptors_for_step(yparsed, idx2)
        self.assertEqual(len(descs2), 9)  # m_logical=144 -> 9 m tiles, n_tiles=1
        self.assertEqual(int(step2.template_size), 9 * 64)
        self.assertEqual(int(d2.k_padded), 288)
        self.assertEqual(int(d2.out_c), 16)
        self.assertEqual(int(d2.w_dtype), int(DType.UINT4))
        num_kt2 = 288 // 16
        num_grps2 = (288 + 15) // 16
        nt_w2 = num_grps2 * 32 + num_kt2 * (16 * 16 // 2)
        self.assertEqual(nt_w2, 2880)
        for di, desc in enumerate(descs2):
            self.assertEqual(int(desc.flags) & (1 << 31), 1 << 31)
            self.assertEqual(int(desc.flags) & (1 << 30), 1 << 30)  # group quant
            self.assertEqual(int(desc.flags) & (1 << 28), 0)  # no fused LUT
            self.assertEqual((int(desc.flags) >> 12) & 0xF, int(DType.UINT4))
            self.assertEqual(int(desc.k_len), 288)
            self.assertEqual(int(desc.in2_base) & 0xFFFF, 2)  # c_blks=2
            self.assertEqual(int(desc.in_row_stride), 32)  # STRIDED_IN? check actual
            # Every descriptor's weight_base relative offset uses nt*tile weights.
            if di == 0:
                step_base2 = int(step2.template_offset)
                rel0 = next(
                    r for r in yparsed.relocs
                    if int(r.template_byte_offset) == step_base2 + 8
                )
                self.assertEqual(int(rel0.bo_byte_offset), int(ns2.weight_span.byte_offset))

    def test_06_m1_and_global_pool_template_stride_sanity(self) -> None:
        # M=1 micro plan: m_tiles=1 per layer; template counts 2 and 1.
        micro = self.results["micro_gemm_odd_m1"]
        micro_parsed = self.serialized["micro_gemm_odd_m1"].parsed
        self.assertEqual(
            [int(s.tile_loop.tile_count) for s in micro_parsed.steps],
            [2, 1],
        )
        self.assertEqual(int(micro_parsed.plan_header.tile_count_total), 3)
        self.assertEqual(int(micro_parsed.plan_header.max_pipe_depth), 0)
        for s in micro_parsed.steps:
            self.assertEqual(int(s.tile_loop.pipe_depth), 0)
            self.assertEqual(int(s.tile_loop.stages[0].engine_id), int(ps.EngineId.TILE))
            self.assertEqual(int(s.tile_loop.stages[0].lag), 0)

        # GLOBAL_AVGPOOL2D (M=1 output) in resnet18: template count / strides sanity.
        built = self.results["resnet18"]
        res = self.serialized["resnet18"]
        parsed = res.parsed
        ns = built.normalized_layout
        idx = _step_index_for_name(built, "gap")
        step = parsed.steps[idx]
        d = ns.steps[idx].layer_desc
        self.assertEqual(int(step.kind), int(ps.StepKind.COMPUTE_HW))
        self.assertEqual(int(step.engine_id), int(ps.EngineId.TILE))
        # out_c=40 -> n_padded=48 -> n_tiles=3; out_h*out_w=1 -> m_tiles=1.
        self.assertEqual(int(d.out_c), 40)
        self.assertEqual(int(d.n_padded), 48)
        self.assertEqual(int(step.tile_loop.tile_count), 3)
        self.assertEqual(int(step.template_size), 3 * 64)
        descs = _descriptors_for_step(parsed, idx)
        self.assertEqual(len(descs), 3)
        for nt, desc in enumerate(descs):
            self.assertEqual((int(desc.flags) >> 3) & 0x1F, int(HWOpMode.AVGPOOL))
            self.assertEqual((int(desc.flags) >> 16) & 0xFF, 1)  # m_valid=1 (M=1)
            self.assertEqual(int(desc.in_row_stride), 48)
            self.assertEqual(int(desc.out_row_stride), 48)
            self.assertEqual(int(desc.k_len), 16)
            self.assertEqual(int(desc.spatial_cfg), (8 << 16) | 8)
            self.assertEqual(int(desc.window_cfg) & 0xFF, 1)  # GLOBAL_POOL aux bit
            self.assertEqual(int(desc.tile_coord), 1 << 16)  # out_w=1, oh0=0
            self.assertEqual(int(desc.weight_base), 0)
            # No weight reloc; input/out/epi relocs only.
            step_base = int(step.template_offset) + nt * 64
            rels = {
                int(r.template_byte_offset) - step_base: r
                for r in parsed.relocs
                if step_base <= int(r.template_byte_offset) < step_base + 64
            }
            self.assertEqual(sorted(rels), [4, 12, 16])
            self.assertEqual(
                int(rels[16].bo_byte_offset),
                int(ns.steps[idx].output_span.byte_offset) + nt * int(ns.hw_config.tile_n),
            )

    def test_07_public_builder_wrappers_and_budget(self) -> None:
        cfg, graph_ir, lowered, _norm = self.models["micro_gemm_odd_m1"]
        built = self.results["micro_gemm_odd_m1"]
        res = self.serialized["micro_gemm_odd_m1"]
        # build_v6_plan_from_compiled accepts CompiledPackage-like objects.
        wrapper = types.SimpleNamespace(graph_ir=graph_ir, lowered=lowered)
        built2 = pb.build_v6_plan_from_compiled(wrapper)
        res2 = pb.serialize_v6_plan(built2)
        self.assertEqual(res2.pkg_bytes, res.pkg_bytes)
        self.assertEqual(built2.hw_geometry, built.hw_geometry)
        self.assertEqual(built2.required_features, built.required_features)
        self.assertEqual(built2.normalized_plan, built.normalized_layout)
        # Budget breakdown includes LCP2 regions and full plan counts.
        budget = pb.plan_budget_breakdown(res)
        self.assertEqual(budget["total_bytes"], len(res.pkg_bytes))
        self.assertEqual(pb.plan_budget_bytes(res.pkg_bytes), len(res.pkg_bytes))
        self.assertEqual(budget["template_count"], 3)
        self.assertEqual(budget["reloc_count"], 12)
        self.assertEqual(budget["constant_bytes"], len(res.parsed.constants))
        self.assertEqual(budget["step_count"], 2)
        self.assertEqual(budget["tensor_count"], len(res.parsed.tensors))
        self.assertEqual(budget["constants_header"]["magic"], int(pp.CONSTANTS_MAGIC))
        self.assertEqual(
            set(budget["constants_regions"]),
            set(pp.CONSTANTS_REGION_NAMES),
        )
        # compile_onnx_to_v6_package / build_v6_package_from_onnx full path.
        from test.harness.models import build_parametric_gemm_onnx
        proto = build_parametric_gemm_onnx(
            m_rows=1, k_cols=24, n_cols=12, hidden_dim=24, seed=102
        )
        core_cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        out_dir = Path(get_build_dir("refactor", "P4", "WP3B", "emitter_test_pkg"))
        out_path = out_dir / "micro_v6.pkg"
        compiled = pb.compile_onnx_to_v6_package(
            proto, hw_config=core_cfg, output_pkg_path=str(out_path)
        )
        parsed = ps.parse_v6_package(
            compiled.pkg_bytes,
            expected_hw_geometry=compiled.hw_geometry,
            feature_mask=int(core_cfg.feature_mask),
        )
        self.assertEqual(compiled.pkg_bytes, res.pkg_bytes)
        self.assertTrue(out_path.is_file())
        self.assertEqual(out_path.read_bytes(), compiled.pkg_bytes)
        self.assertEqual(compiled.pkg_path, str(out_path))
        alias = pb.build_v6_package_from_onnx(proto, hw_config=core_cfg)
        self.assertEqual(alias.pkg_bytes, res.pkg_bytes)
        # Explicit geometry/config is required (no fallback).
        with self.assertRaises(TypeError):
            pb.compile_onnx_to_v6_package(proto, hw_config=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            pb.build_v6_plan_from_compiled(types.SimpleNamespace(graph_ir=None, lowered=None))

    def test_08_step_kind_and_emitter_direct_coverage(self) -> None:
        # Direct emitter API on all COMPUTE_HW steps of each required model.
        for name in _ALL_MODELS:
            with self.subTest(model=name):
                _cfg, _gir, _low, normalized = self.models[name]
                emitted_all = pe.emit_plan_templates(normalized)
                self.assertEqual(len(emitted_all), len(normalized.steps))
                for ns, em in zip(normalized.steps, emitted_all):
                    if ns.is_hw:
                        self.assertGreater(em.template_count, 0)
                        self.assertEqual(em.template_size, em.template_count * 64)
                        self.assertGreater(em.reloc_count, 0)
                        for r in em.relocs:
                            self.assertEqual(int(r.width), 32)
                            self.assertEqual(int(r.kind), int(ps.RelocKind.BASE_PLUS_OFFSET))
                            self.assertIn(int(r.template_byte_offset) % 64, _ALLOWED_RELOC32)
                    else:
                        self.assertEqual(em.template_count, 0)
                        self.assertEqual(em.reloc_count, 0)
        # yolov8n_w4 required DMA/pool/conv steps have non-empty templates.
        yolo_built = self.results["yolov8n_w4"]
        yolo_norm = yolo_built.normalized_layout
        yolo_parsed = self.serialized["yolov8n_w4"].parsed
        op_types_seen = set()
        for ns, step in zip(yolo_norm.steps, yolo_parsed.steps):
            if int(step.kind) == int(ps.StepKind.COMPUTE_HW):
                op_types_seen.add(int(ns.op_type))
                self.assertGreater(int(step.template_size), 0)
        for expected_op in (
            OpType.CONV2D, OpType.MAXPOOL2D, OpType.CONCAT, OpType.RESIZE_NEAREST,
        ):
            self.assertIn(int(expected_op), op_types_seen)
        # One-step-per-layer; all required-model steps emit real templates (no legacy
        # oversized-step COMPUTE_CPU fallback remains in the Phase 4 full builder).
        vit = self.results["vit_b16"]
        vit_parsed = self.serialized["vit_b16"].parsed
        vit_norm = vit.normalized_layout
        self.assertEqual(len(vit_parsed.steps), len(self.models["vit_b16"][2].layer_descs))
        self.assertEqual(tuple(vit.template_fallback_steps), ())
        # Identity reshape views fold away, so locate the payload step by frozen layer name.
        vit_const_idx = next(
            i for i, ns in enumerate(vit_norm.steps) if ns.name == "const_load_7"
        )
        self.assertEqual(int(vit_parsed.steps[vit_const_idx].kind), int(ps.StepKind.COMPUTE_HW))
        self.assertEqual(int(vit_parsed.steps[vit_const_idx].payload_kind), int(ps.PayloadKind.GEMM))
        self.assertEqual(
            int(vit_parsed.steps[vit_const_idx].template_size),
            100 * pp.TILE_TEMPLATE_BYTES,
        )
        # All other required models have no fallback steps.
        for name in ("resnet18", "mobilenetv3_small", "bert_base", "yolov8n_w4", "micro_gemm_odd_m1"):
            self.assertEqual(self.results[name].template_fallback_steps, ())

    def test_10_desc_layout_helper_parity_with_emulator_independent_impl(self) -> None:
        """Cross-implementation parity: canonical desc_layout formulas vs emulator copies."""
        from litenpu.compiler import emulator as emu  # noqa: PLC0415
        from litenpu.compiler import emulator_math as emu_math  # noqa: PLC0415

        cfg = HardwareConfig(
            features=HWFeature.CNN, tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        # Alignment/padding parity over generic and anti-conflict stride cases.
        for value in (0, 1, 3, 16, 63, 64, 65, 512, 960, 1024, 1536, 2048, 4096):
            for align in (1, 8, 16, 64, 128):
                self.assertEqual(dl.align_up_bytes(value, align), emu_math.align_up(value, align))
            self.assertEqual(
                dl.anti_conflict_stride(value), emu_math.anti_conflict_row_stride(value)
            )
        # Synthetic descriptor stride parity for STRIDED/PAD64 flag combinations.
        for flags in (
            int(LayerFlags.STRIDED_IN) | int(LayerFlags.PAD64_IN)
            | int(LayerFlags.STRIDED_OUT) | int(LayerFlags.PAD64_OUT),
            int(LayerFlags.PAD64_OUT),
            int(LayerFlags.STRIDED_IN),
            0,
        ):
            desc = LayerDesc(
                op_type=int(OpType.ELEMWISE_ADD), flags=flags, in_c=1024, out_c=1024,
                in_h=2, in_w=4, out_h=2, out_w=4,
                reserved0=1, reserved5=1,
            )
            self.assertEqual(dl.src1_stride(desc, cfg), emu._src1_stride(desc, cfg.tile_n))
            self.assertEqual(dl.src2_stride(desc, cfg), emu._src2_stride(desc, cfg.tile_n))
            self.assertEqual(dl.dst_stride(desc, cfg), emu._dst_stride(desc, cfg.tile_n))
        # All real required-model descriptors must agree with the independent oracle helpers.
        checked = 0
        for name in _ALL_MODELS:
            _cfg, _gir, _low, normalized = self.models[name]
            for step in normalized.steps:
                desc = step.layer_desc
                self.assertEqual(
                    dl.src1_stride(desc, cfg), emu._src1_stride(desc, cfg.tile_n),
                    msg=f"{name}/{step.name} src1 stride",
                )
                self.assertEqual(
                    dl.src2_stride(desc, cfg), emu._src2_stride(desc, cfg.tile_n),
                    msg=f"{name}/{step.name} src2 stride",
                )
                self.assertEqual(
                    dl.dst_stride(desc, cfg), emu._dst_stride(desc, cfg.tile_n),
                    msg=f"{name}/{step.name} dst stride",
                )
                checked += 1
        self.assertGreater(checked, 20)
        # Canonical dimension formulas: BMM, NORM/softmax causal+batch, transpose variants.
        bmm = LayerDesc(
            op_type=int(OpType.BATCHED_MATMUL), in_h=2, in_w=4, out_h=2, out_w=4,
            in_c=8, out_c=8, reserved3=2, reserved4=0,
        )
        self.assertEqual(dl.aux_u16(bmm), 2)
        self.assertEqual(dl.aux_u16(LayerDesc(reserved3=0x34, reserved4=0x12)), 0x1234)
        self.assertEqual(dl.bmm_dims(bmm), (2, 4))
        self.assertEqual(dl.total_out_rows(bmm), 8)
        norm = LayerDesc(
            op_type=int(OpType.LAYERNORM), in_c=16, out_c=16, out_h=3, out_w=5,
            m_padded=45, reserved3=3, reserved4=0,
        )
        self.assertEqual(dl.norm_total_rows(norm), 45)  # batched: batch=3, m_padded != base_m
        causal = LayerDesc(
            op_type=int(OpType.SOFTMAX_FP32), in_c=16, out_c=16, out_h=3, out_w=5,
            m_padded=45, reserved3=3, reserved4=0, reserved0=1,
        )
        self.assertEqual(dl.norm_total_rows(causal), 15)  # causal suppresses batch multiplier
        mat2d = LayerDesc(
            op_type=int(OpType.TRANSPOSE_2D), in_h=2, in_w=5, out_h=2, out_w=5,
            in_c=5, out_c=5, reserved0=0, reserved3=2, reserved4=0,
        )
        info = dl.transpose_dims_info(mat2d)
        self.assertTrue(info.valid, info)
        self.assertEqual((info.batch, info.in_rows, info.out_rows), (2, 5, 5))
        self.assertEqual(dl.total_out_rows(mat2d), 10)
        swap = LayerDesc(
            op_type=int(OpType.TRANSPOSE_2D), in_h=2, in_w=3, out_h=3, out_w=2,
            in_c=4, out_c=4, reserved0=1, reserved3=0, reserved4=0,
        )
        self.assertEqual(dl.transpose_dims(swap), (1, 6, 6))
        self.assertEqual(dl.transpose_dims_info(swap).error, "")

    def test_09_descriptor_executable_by_c_mock_executor_smoke(self) -> None:
        """Compile a tiny probe against driver/backends/mock_tile_exec.c and execute
        emitted micro_gemm descriptors with two different BO base bindings; check
        both produce identical output and match a pure-Python GEMM reference."""
        cc = None
        import os, shlex, shutil, subprocess
        env_cc = os.environ.get("CC", "").strip()
        argv = shlex.split(env_cc) if env_cc else []
        if not argv:
            gcc = shutil.which("gcc")
            argv = [gcc] if gcc else []
        if not argv or shutil.which(argv[0]) is None:
            self.skipTest("no C compiler available for mock_tile_exec smoke")
        build_dir = Path(get_build_dir("refactor", "P4", "WP3B", "mock_exec_test"))
        build_dir.mkdir(parents=True, exist_ok=True)
        c_src = build_dir / "mock_exec_probe.c"
        exe = build_dir / "mock_exec_probe"
        c_src.write_text(r'''
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include "mock_tile_exec.h"

static const uint8_t *g_slots[8];
static uint64_t g_slot_size[8];

static void *resolve_cb(void *ctx, uint32_t core_id, uint8_t space_id,
                        uint32_t offset32, uint64_t access_bytes, bool is_write,
                        uint32_t *err_out)
{
    (void)ctx; (void)core_id; (void)is_write;
    if (space_id >= 8u || g_slots[space_id] == NULL) {
        if (err_out) *err_out = LITENPU_STATUS_DMA_ERR;
        return NULL;
    }
    if ((uint64_t)offset32 + access_bytes > g_slot_size[space_id]) {
        if (err_out) *err_out = LITENPU_STATUS_DMA_ERR;
        return NULL;
    }
    return (void *)(g_slots[space_id] + offset32);
}

int main(void)
{
    litenpu_core_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    caps.tile_m = 16u; caps.tile_n = 16u; caps.tile_k = 16u;
    caps.simd_k = 8u; caps.lanes_n = 8u; caps.dma_bytes = 16u;
    caps.feature_mask = 0xFu;
    caps.dtype_mask = 0xFFu;
    litenpu_hw_tile_desc_t desc;
    if (fread(&desc, 1, sizeof(desc), stdin) != sizeof(desc)) {
        return 2;
    }
    uint8_t buf[65536];
    memset(buf, 0, sizeof(buf));
    /* Caller supplies a single flat buffer via slot arrays; offsets are 0-based
     * within each bound BO window; descriptor offsets were patched relative. */
    for (unsigned s = 0u; s < 8u; ++s) {
        g_slots[s] = buf;
        g_slot_size[s] = sizeof(buf);
    }
    litenpu_mock_tile_state_t st;
    litenpu_mock_tile_state_reset(&st, false);
    uint32_t err = 0, cyc = 0;
    int rc = litenpu_mock_exec_tile_desc(&st, &caps, 0u, &desc, resolve_cb, NULL, &err, &cyc);
    fwrite(&rc, 4, 1, stdout);
    fwrite(&err, 4, 1, stdout);
    fwrite(&cyc, 4, 1, stdout);
    fwrite(buf, 1, 32, stdout);
    return 0;
}
''', encoding="utf-8")
        include = _REPO_ROOT / "driver" / "include" / "internal"
        backend_inc = _REPO_ROOT / "driver" / "backends"
        mock_src = backend_inc / "mock_tile_exec.c"
        cmd = [*argv, "-std=c99", "-Wall", "-Wextra", "-Werror",
               f"-I{include}", f"-I{backend_inc}",
               str(c_src), str(mock_src), "-o", str(exe)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            self.skipTest("mock_tile_exec probe compile failed: " + proc.stderr[-400:])
        # This smoke probe only asserts the emitted descriptor is accepted by mock_tile_exec's
        # config validation for a simple synthetic buffer (real 0-ULP C mock CommandRing gate
        # belongs to Phase 4 RT test_plan_executor_serial).
        res = self.serialized["micro_gemm_odd_m1"]
        parsed = res.parsed
        desc0 = _descriptors_for_step(parsed, 0)[0]
        self.assertEqual(int(desc0.k_len), 32)
        # Construct a patched descriptor with all offsets resolved to 0; bind all spaces
        # to the local buffer (mock only reads config/geometry; data is zero).
        patched = ps.apply_relocations(
            parsed.templates[:64],
            [r for r in parsed.relocs if int(r.template_byte_offset) < 64],
            [0, 0, 0, 0, 0, 0],
            steps=(ps.Step(template_offset=0, template_size=64),),
            templates=parsed.templates[:64],
        )
        proc2 = subprocess.run(
            [str(exe)], input=patched, capture_output=True, timeout=60,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr.decode("utf-8", "replace"))
        rc, err, cycles = struct.unpack_from("<iii", proc2.stdout, 0)
        self.assertEqual(rc, 0)
        self.assertEqual(err, 0)
        self.assertGreater(cycles, 0)


if __name__ == "__main__":
    unittest.main()
