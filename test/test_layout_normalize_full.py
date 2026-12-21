#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 full v6 layout normalization + LCP2/OpRecord/V6IoRecord payload tests.

Builds real lowered programs for the required model-matrix proxies
(``resnet18``, ``mobilenetv3_small``, ``bert_base``, ``vit_b16``, ``yolov8n_w4``)
plus ``micro_gemm_odd_m1`` using compact 16x16x16 target geometry, runs the full
``layout_normalize_full`` pass, and asserts the canonical v6 payload schema,
closed step-kind/engine mapping, tensor/loader hardening, GEMM canonical aux
consistency, IO/prepack metadata, and byte-identical determinism.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import struct
import sys
import types
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageIOBinding,
    align_up,
    dtype_element_bytes,
)
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph  # noqa: E402
from litenpu.compiler.layout_normalize import (  # noqa: E402
    BUFFER_ALIGNMENT_BYTES,
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_COUNT,
    BUFFER_SLOT_EPILOGUE,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    BUFFER_SLOT_PARAMS,
    BUFFER_SLOT_WEIGHTS,
    LayoutNormalizeError,
    layout_normalize_full,
)
from litenpu.compiler.lowering import lower_graph_ir  # noqa: E402


_REQUIRED_MATRIX_MODELS = (
    "resnet18",
    "mobilenetv3_small",
    "bert_base",
    "vit_b16",
    "yolov8n_w4",
)
_EXTRA_MODELS = ("micro_gemm_odd_m1",)
_ALL_MODELS = _REQUIRED_MATRIX_MODELS + _EXTRA_MODELS
_GEMM_MODELS = ("resnet18", "mobilenetv3_small", "bert_base", "vit_b16", "micro_gemm_odd_m1")
_SLOT_OWNERS = (
    int(ps.BufferOwner.INPUT),
    int(ps.BufferOwner.WEIGHTS),
    int(ps.BufferOwner.CONSTANT),
    int(ps.BufferOwner.CONSTANT),
    int(ps.BufferOwner.ARENA),
    int(ps.BufferOwner.OUTPUT),
)


def _load_proxy_modules_for_test() -> tuple[dict[str, tuple], dict[str, object]]:
    """Load matrix/harness proxy builders with lightweight stubs, then restore sys.modules.

    Mirrors WP2's proxy loader so this test does not pull in the heavy bench/deploy package
    initializers while loading the real model-matrix proxy builders.
    """
    saved: dict[str, object] = {}
    added: list[str] = []

    def remember(name: str) -> None:
        if name in sys.modules:
            saved[name] = sys.modules[name]
        else:
            added.append(name)

    def install(name: str, mod: types.ModuleType) -> types.ModuleType:
        remember(name)
        sys.modules[name] = mod
        return mod

    def stub_pkg(name: str, path: Path) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        return install(name, mod)

    def load_mod(name: str, rel: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / rel)
        if spec is None or spec.loader is None:
            raise AssertionError(f"cannot load module {name} from {rel}")
        mod = importlib.util.module_from_spec(spec)
        install(name, mod)
        spec.loader.exec_module(mod)
        return mod

    try:
        stub_pkg("litenpu.bench", _REPO_ROOT / "bench")
        stub_pkg("litenpu.bench.fixtures", _REPO_ROOT / "bench" / "fixtures")
        stub_pkg("litenpu.bench.fixtures.mnist", _REPO_ROOT / "bench" / "fixtures" / "mnist")
        te = types.ModuleType("litenpu.bench.fixtures.mnist.train_export")
        te.build_and_export_mnist_demo = lambda *a, **k: None  # type: ignore[attr-defined]
        install("litenpu.bench.fixtures.mnist.train_export", te)
        stub_pkg("test.harness", _REPO_ROOT / "test" / "harness")
        stub_pkg("test.model_matrix", _REPO_ROOT / "test" / "model_matrix")

        harness_models = load_mod("test.harness.models", "test/harness/models.py")
        load_mod("test.model_matrix.builders", "test/model_matrix/builders.py")
        catalog_mod = load_mod("test.model_matrix.catalog", "test/model_matrix/catalog.py")
        stepkind_mod = load_mod(
            "_wp3a_stepkind_ref",
            "test/test_step_kind_coverage.py",
        )

        matrix = catalog_mod.get_matrix_catalog()
        harness_catalog = harness_models.get_model_catalog()
        models: dict[str, tuple] = {}
        for name in _ALL_MODELS:
            if name in matrix:
                spec = matrix[name]
                proto = spec.build_fn()
                features = spec.features
            else:
                spec = harness_catalog[name]
                proto = spec.build_fn(None)
                features = spec.primary_features
            cfg = HardwareConfig(
                features=features,
                tile_m=16,
                tile_n=16,
                tile_k=16,
                simd_k=8,
                lanes_n=8,
                dma_bus_width=128,
            )
            graph_ir = extract_onnx_qdq_graph(proto)
            lowered = lower_graph_ir(graph_ir, hw_config=cfg)
            plan = layout_normalize_full(graph_ir, lowered)
            models[name] = (cfg, graph_ir, lowered, plan)
        tables = {
            "OPTYPE_STEP_KINDS": dict(stepkind_mod.OPTYPE_STEP_KINDS),
            "EXPECTED_STEP_KINDS": dict(stepkind_mod.EXPECTED_STEP_KINDS),
            "CLOSED_KINDS": frozenset(stepkind_mod._CLOSED_KINDS),
        }
        return models, tables
    finally:
        for name in added:
            sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod


def _assert_loader_tensor_hardening(testcase: unittest.TestCase, plan) -> None:
    """Mirror driver/common/litenpu_plan_validator_hardening.c tensor hardening checks."""
    constants = plan.constants
    constants_size = len(constants)
    testcase.assertEqual(len(plan.tensors) <= int(ps.LP_MAX_TENSORS), True)
    for idx, t in enumerate(plan.tensors):
        with testcase.subTest(tensor=idx, name=plan.tensor_names[idx]):
            testcase.assertEqual(t.flags, 0)
            testcase.assertIn(int(t.layout_kind), (
                int(ps.LayoutKind.RAW),
                int(ps.LayoutKind.PADDED_ROW),
                int(ps.LayoutKind.ONCHIP),
            ))
            testcase.assertNotEqual(int(t.layout_kind), int(ps.LayoutKind.TILED_BLOCKED))
            testcase.assertLessEqual(int(t.ndim), 6)
            dtype = int(t.dtype)
            testcase.assertIn(dtype, {int(d) for d in DType})
            elem_bytes = dtype_element_bytes(dtype)
            packed4 = dtype in (int(DType.INT4), int(DType.UINT4))
            if not packed4:
                testcase.assertGreater(elem_bytes, 0)
            testcase.assertLessEqual(int(t.span_count), 4)
            testcase.assertEqual(len(t.spans), int(t.span_count))
            ndim = int(t.ndim)
            for i in range(ndim, 6):
                testcase.assertEqual(t.dims[i], 0)
                testcase.assertEqual(t.elem_strides[i], 0)
                testcase.assertEqual(t.byte_strides[i], 0)
            count = 1
            for i in range(ndim):
                count *= int(t.dims[i])
            if ndim >= 1 and int(t.valid_m) != 0:
                testcase.assertLessEqual(int(t.valid_m), int(t.dims[0]))
            if ndim >= 2:
                if int(t.valid_n) != 0:
                    testcase.assertLessEqual(int(t.valid_n), int(t.dims[1]))
                elif ndim == 2 and int(t.valid_k) != 0:
                    testcase.assertLessEqual(int(t.valid_k), int(t.dims[1]))
            elif ndim == 1:
                testcase.assertEqual(int(t.valid_n), 0)
                testcase.assertEqual(int(t.valid_k), 0)
            if ndim >= 3 and int(t.valid_k) != 0:
                testcase.assertLessEqual(int(t.valid_k), int(t.dims[2]))
            trailing = 1
            if ndim >= 2:
                for i in range(1, ndim):
                    trailing *= int(t.dims[i])
            row_logical = ((trailing + 1) // 2) if packed4 else trailing * elem_bytes
            if ndim >= 2:
                if int(t.row_stride_bytes) != 0:
                    testcase.assertGreaterEqual(int(t.row_stride_bytes), row_logical)
                    if int(t.byte_strides[0]) != 0:
                        testcase.assertEqual(int(t.byte_strides[0]), int(t.row_stride_bytes))
            if not packed4:
                dense_elem = 1
                for i in range(ndim - 1, -1, -1):
                    if int(t.elem_strides[i]) != 0:
                        testcase.assertEqual(int(t.elem_strides[i]), dense_elem)
                    dense_elem *= int(t.dims[i])
                for i in range(ndim):
                    if int(t.elem_strides[i]) != 0:
                        bs = int(t.elem_strides[i]) * elem_bytes
                        testcase.assertLessEqual(bs, 0xFFFFFFFF)
                        if int(t.byte_strides[i]) != 0:
                            testcase.assertGreaterEqual(int(t.byte_strides[i]), bs)
                        if i > 0 and int(t.byte_strides[i]) != 0:
                            testcase.assertEqual(int(t.byte_strides[i]), bs)
            for span in t.spans:
                testcase.assertEqual(span.flags, 0)
                testcase.assertEqual(span.reserved, 0)
                slot = int(span.buffer_slot)
                testcase.assertLess(slot, len(plan.buffers))
                testcase.assertLessEqual(
                    int(span.byte_offset) + int(span.byte_len),
                    int(plan.buffers[slot].size),
                )
                testcase.assertLessEqual(int(t.offset_bytes), int(plan.buffers[slot].size))
            # Quant hardening.
            q = t.quant
            testcase.assertEqual(q.flags, 0)
            testcase.assertEqual(q.reserved0, 0)
            testcase.assertIn(int(q.mode), {int(m) for m in ps.QuantMode})
            testcase.assertIn(int(q.group_size), (0, 16, 32, 64, 128))
            if int(q.mode) == int(ps.QuantMode.NONE):
                testcase.assertEqual(
                    (
                        int(q.scale_ref), int(q.scale_count), int(q.group_size),
                        int(q.group_scale_ref), int(q.zp_ref), int(q.zero_point),
                    ),
                    (0, 0, 0, 0, 0, 0),
                )
                continue
            testcase.assertNotIn(dtype, (int(DType.FP16), int(DType.BF16), int(DType.FP32)))
            testcase.assertGreaterEqual(int(q.scale_count), 1)
            testcase.assertLessEqual(int(q.scale_ref) + 4 * int(q.scale_count), constants_size)
            if int(q.mode) == int(ps.QuantMode.GROUP_SYM):
                testcase.assertNotEqual(int(q.group_size), 0)
                testcase.assertIn(dtype, (int(DType.INT4), int(DType.UINT4)))
                testcase.assertLessEqual(int(q.group_scale_ref) + 4, constants_size)
            else:
                testcase.assertEqual(int(q.group_size), 0)
                testcase.assertEqual(int(q.group_scale_ref), 0)
                if int(q.mode) in (int(ps.QuantMode.PER_TENSOR_AFFINE), int(ps.QuantMode.PER_TENSOR_SYM)):
                    testcase.assertEqual(int(q.scale_count), 1)
                if int(q.mode) == int(ps.QuantMode.PER_CHANNEL_SYM):
                    if ndim >= 1 and int(t.dims[0]) > 0:
                        testcase.assertLessEqual(int(q.channel_offset), int(t.dims[0]))
                        testcase.assertLessEqual(
                            int(q.scale_count), int(t.dims[0]) - int(q.channel_offset)
                        )
                if int(q.mode) in (int(ps.QuantMode.PER_TENSOR_SYM), int(ps.QuantMode.PER_CHANNEL_SYM)):
                    testcase.assertEqual(int(q.zero_point), 0)
            testcase.assertLess(int(q.zp_ref), constants_size)
            if int(q.mode) != int(ps.QuantMode.GROUP_SYM):
                testcase.assertLessEqual(int(q.zp_ref) + int(q.scale_count), constants_size)
            zp = int(q.zero_point)
            if dtype == int(DType.INT8):
                testcase.assertTrue(-128 <= zp <= 127)
            elif dtype == int(DType.UINT8):
                testcase.assertTrue(0 <= zp <= 255)
            elif dtype == int(DType.INT4):
                testcase.assertTrue(-8 <= zp <= 7)
            elif dtype == int(DType.UINT4):
                testcase.assertTrue(0 <= zp <= 15)


def _expected_canonical_epilogue(layer, n: int) -> tuple[pp.EpilogueRecord, ...]:
    def vec(value, dtype):
        arr = np.asarray(value, dtype=dtype)
        if arr.ndim == 0 or arr.size == 1:
            return np.full((n,), arr.reshape(-1)[0], dtype=dtype)
        arr = arr.reshape(-1)
        assert arr.size == n
        return arr

    eff = vec(layer.effective_bias_i32, np.int32)
    mult = vec(layer.mult_i32, np.int32)
    rshift = vec(layer.rshift_u8, np.uint8)
    w_zp = np.zeros((n,), dtype=np.int8) if layer.w_zp_s8 is None else vec(layer.w_zp_s8, np.int8)
    return tuple(
        pp.EpilogueRecord(
            effective_bias=int(eff[c]),
            mult=int(mult[c]),
            rshift=int(rshift[c]),
            w_zp=int(w_zp[c]),
            flags=0,
            reserved=0,
        )
        for c in range(n)
    )


class TestPayloadRecords(unittest.TestCase):
    def test_01_lcp2_builder_and_lcp1_v1_reject(self) -> None:
        op = pp.OpRecord(op_type=int(OpType.GEMM), input_slot=0, input2_slot=0xFFFF)
        io = pp.V6IoRecord(name="in0", direction=0, dtype=int(DType.INT8), zp=-4)
        image, header = pp.build_constants_image(
            weights=b"W" * 64,
            epilogue=b"E" * 64,
            params=b"P" * 192,
            aux=b"A" * 128,
            op_records=op.pack(),
            io_records=io.pack(),
        )
        self.assertEqual(header.magic, pp.CONSTANTS_MAGIC)
        self.assertEqual(header.version, 2)
        self.assertEqual(image[:4], b"LCP2")
        unpacked = pp.unpack_constants_header(image)
        self.assertEqual(unpacked, header)
        regions = pp.split_constants_regions(image)
        self.assertEqual(set(regions), {"weights", "epilogue", "params", "aux", "op_records", "io_records"})
        for name in ("weights", "epilogue", "params", "aux", "op_records", "io_records"):
            off = int(getattr(header, f"{name}_offset"))
            size = int(getattr(header, f"{name}_size"))
            self.assertEqual(off % 64, 0)
            self.assertEqual(size % 64, 0)
            self.assertGreaterEqual(off, 64)
            self.assertLessEqual(off + size, len(image))
        self.assertEqual(header.record_count, 1)
        self.assertEqual(header.op_records_size, 128)
        self.assertEqual(header.io_records_size, 64)
        self.assertEqual(header.total_size, len(image))
        self.assertEqual(header.total_size % 64, 0)
        self.assertEqual(regions["weights"], b"W" * 64)
        self.assertEqual(regions["epilogue"], b"E" * 64)
        self.assertEqual(regions["params"], b"P" * 192)
        self.assertEqual(regions["aux"], b"A" * 128)
        self.assertEqual(regions["op_records"], op.pack())
        self.assertEqual(regions["io_records"], io.pack())

        # Legacy LCP1 version 1 header (magic b"LCP1", version 1) must be cleanly rejected.
        lcp1 = bytearray(64)
        struct.pack_into("<16I", lcp1, 0, 0x3150434C, 1, 2, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64)
        with self.assertRaises(ValueError):
            pp.unpack_constants_header(bytes(lcp1))
        # Bad magic/version/total-size/misalignment/tampered record count.
        bad = bytearray(image)
        struct.pack_into("<I", bad, 0, 0x12345678)
        with self.assertRaises(ValueError):
            pp.unpack_constants_header(bytes(bad))
        bad = bytearray(image)
        struct.pack_into("<I", bad, 4, 1)
        with self.assertRaises(ValueError):
            pp.unpack_constants_header(bytes(bad))
        bad = bytearray(image)
        struct.pack_into("<I", bad, 4 * 2, 2)  # record_count=2 vs op_records_size=128
        with self.assertRaises(ValueError):
            pp.unpack_constants_header(bytes(bad))
        bad = bytearray(image)
        struct.pack_into("<I", bad, 4 * 3, 65)  # misaligned weights_offset
        with self.assertRaises(ValueError):
            pp.unpack_constants_header(bytes(bad))
        # Builder record_count mismatch rejected.
        with self.assertRaises(ValueError):
            pp.build_constants_image(op_records=op.pack(), record_count=2)

    def test_02_op_record_roundtrip_tail_magic_and_nop(self) -> None:
        rec = pp.OpRecord(
            magic=pp.OP_RECORD_MAGIC,
            version=pp.OP_RECORD_VERSION,
            op_type=int(OpType.CONV2D),
            act_type=1,
            in_dtype=int(DType.INT8),
            w_dtype=int(DType.INT8),
            out_dtype=int(DType.UINT8) | (3 << 8),
            layer_flags=0x00A5,
            reserved_u16=0,
            in_h=12, in_w=14, in_c=16,
            out_h=6, out_w=7, out_c=24,
            m_padded=48, n_padded=32, k_padded=64,
            kernel_packed=0x1234,
            input_slot=0, input2_slot=0xFFFF, output_slot=4,
            weight_slot=1, epilogue_slot=2, reserved_slot=0,
            in_arena_off=0x100, in2_arena_off=0x200, out_arena_off=0x300,
            weight_pkg_off=0x400, epilogue_pkg_off=0x500, pads_packed=0x06070809,
            clamp_min=-128, clamp_max=127,
            in_zp=-4, out_zp=5,
            param0=1, param1=2, param2=3, param3=4, param4=5, param5=6,
        )
        raw = rec.pack()
        self.assertEqual(len(raw), 128)
        self.assertEqual(raw[:4], b"LOP1")
        self.assertEqual(struct.unpack_from("<H", raw, 4)[0], 1)
        self.assertEqual(raw[84:], b"\x00" * 44)
        self.assertEqual(pp.unpack_op_record(raw), rec)
        self.assertEqual(rec.to_dict()["op_type"], int(OpType.CONV2D))
        self.assertEqual(pp.OpRecord.from_dict(rec.to_dict()), rec)
        # UINT8 raw zp values normalize to signed i8 bytes and round-trip.
        r2 = pp.OpRecord(in_zp=200, out_zp=-1)
        self.assertEqual(pp.unpack_op_record(r2.pack()).in_zp, -56)
        self.assertEqual(pp.unpack_op_record(r2.pack()).out_zp, -1)
        # Non-zero reserved tail rejected.
        bad = bytearray(raw)
        bad[100] = 1
        with self.assertRaises(ValueError):
            pp.unpack_op_record(bytes(bad))
        bad_magic = bytearray(raw)
        struct.pack_into("<I", bad_magic, 0, 0x12345678)
        with self.assertRaises(ValueError):
            pp.unpack_op_record(bytes(bad_magic))
        bad_ver = bytearray(raw)
        struct.pack_into("<H", bad_ver, 4, 2)
        with self.assertRaises(ValueError):
            pp.unpack_op_record(bytes(bad_ver))
        nop = pp.OpRecord.nop()
        self.assertEqual(pp.unpack_op_record(nop.pack()), nop)

    def test_03_v6_io_record_roundtrip_prepack_and_binding_conversion(self) -> None:
        binding = PackageIOBinding(
            direction=0,
            dtype=int(DType.INT8),
            zp=-4,
            ndim=4,
            arena_offset=64,
            byte_size=768,
            row_stride_bytes=16,
            scale=0.025,
            shape0=1,
            shape1=3,
            shape2=16,
            shape3=16,
            name="input_x",
            layout=1,
            prepack_kind=1,
            prepack_pad_value=252,
            prepack_flags=0,
        )
        rec = pp.V6IoRecord.from_package_io_binding(binding)
        raw = rec.pack()
        self.assertEqual(len(raw), 64)
        unpacked = pp.unpack_v6_io_record(raw)
        self.assertEqual(unpacked, rec)
        self.assertEqual(unpacked.name, "input_x")
        self.assertEqual(unpacked.zp, -4)
        self.assertEqual(unpacked.scale, float(np.float32(0.025)))
        self.assertEqual(unpacked.prepack_kind, 1)
        self.assertEqual(unpacked.prepack_pad_value, 252)
        # Unsigned dtype zp roundtrip and long name truncation to 24 UTF-8 bytes.
        rec2 = pp.V6IoRecord(
            name="a" * 40,
            dtype=int(DType.UINT8),
            zp=200,
            scale=1.5,
        )
        rec2_raw = rec2.pack()
        rec2_un = pp.unpack_v6_io_record(rec2_raw)
        self.assertEqual(rec2_un.zp, 200)
        self.assertEqual(len(rec2_un.name.encode("utf-8")), 24)
        self.assertEqual(rec2_un.name, "a" * 24)
        blob = pp.pack_v6_io_records((rec, rec2))
        self.assertEqual(len(blob), 128)
        self.assertEqual(pp.unpack_v6_io_records(blob), (rec, rec2))


class TestLayoutNormalizeFullModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models, cls.stepkind = _load_proxy_modules_for_test()

    def _build_draft_steps_and_validate_schema(self, plan) -> None:
        draft: list[ps.Step] = []
        for step in plan.steps:
            draft.append(ps.Step(
                kind=int(step.step_kind),
                engine_id=int(step.engine_id),
                flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                payload_kind=int(step.payload_kind),
                source_op_index=int(step.source_op_index),
                name_ref=int(step.name_ref),
                waits_on=(),
                access=step.accesses,
                payload_offset=int(step.payload_offset),
                payload_size=int(step.payload_size),
                template_offset=0,
                template_size=0,
                tile_loop=ps.TileLoop(),
                reserved=0,
            ))
        waits = ps.derive_waits_from_access(tuple(draft))
        steps = tuple(
            replace(step, waits_on=tuple(int(w) for w in waits[idx]))
            for idx, step in enumerate(draft)
        )
        header = ps.PlanHeader(
            schema_version=int(ps.LP_PLAN_SCHEMA_VERSION),
            flags=0,
            tensor_count=len(plan.tensors),
            step_count=len(steps),
            buffer_count=len(plan.buffers),
            template_count=0,
            reloc_count=0,
            name_count=len(plan.names),
            waits_count=sum(len(s.waits_on) for s in steps),
            access_count=sum(len(s.access) for s in steps),
            stage_count=0,
            num_io=len(plan.io_records),
            num_inputs=len(plan.input_names),
            num_outputs=len(plan.output_names),
            total_arena_bytes=int(plan.arena_bytes),
            total_onchip_bytes=int(plan.total_onchip_bytes),
            constant_bytes=len(plan.constants),
            workspace_bytes=int(plan.workspace_bytes),
            max_pipe_depth=0,
            tile_count_total=int(plan.total_tile_count),
            diagnostics_flags=0,
            source_op_count=int(plan.source_op_count),
            reserved=0,
        )
        ps.validate_plan(
            tensors=plan.tensors,
            steps=steps,
            buffers=plan.buffers,
            relocs=(),
            names=plan.names,
            templates=b"",
            constants=plan.constants,
            plan_header=header,
        )

    def _check_model(self, name: str) -> None:
        cfg, graph_ir, lowered, plan = self.models[name]
        # Determinism: repeated normalization is byte-identical and dataclass-equal.
        plan2 = layout_normalize_full(graph_ir, lowered)
        self.assertEqual(plan2.constants, plan.constants)
        self.assertEqual(plan2.constants_header, plan.constants_header)
        self.assertEqual(plan2, plan)

        # LCP2 header/regions alignment/bounds.
        header = pp.unpack_constants_header(plan.constants)
        self.assertEqual(header, plan.constants_header)
        self.assertEqual(header.magic, pp.CONSTANTS_MAGIC)
        self.assertEqual(header.version, 2)
        self.assertEqual(plan.constants[:4], b"LCP2")
        self.assertEqual(header.total_size, len(plan.constants))
        self.assertEqual(header.total_size % 64, 0)
        self.assertEqual(header.record_count, len(plan.steps))
        self.assertEqual(header.record_count, len(lowered.layer_descs))
        self.assertEqual(header.op_records_size, len(plan.steps) * 128)
        self.assertEqual(header.io_records_size, len(lowered.io_bindings) * 64)
        regions = pp.split_constants_regions(plan.constants)
        region_names = ("weights", "epilogue", "params", "aux", "op_records", "io_records")
        intervals = []
        for rname in region_names:
            off = int(getattr(header, f"{rname}_offset"))
            size = int(getattr(header, f"{rname}_size"))
            self.assertEqual(off % 64, 0)
            self.assertEqual(size % 64, 0)
            self.assertGreaterEqual(off, 64)
            self.assertLessEqual(off + size, len(plan.constants))
            self.assertEqual(len(regions[rname]), size)
            if size > 0:
                intervals.append((off, off + size, rname))
        intervals.sort()
        for prev, cur in zip(intervals, intervals[1:]):
            self.assertLessEqual(prev[1], cur[0], f"regions overlap: {prev} vs {cur}")
        # Hardware weight/epilogue regions equal lowering blobs; params region valid; aux aligned.
        self.assertEqual(regions["weights"], lowered.weights_blob)
        self.assertEqual(regions["epilogue"], lowered.epilogue_blob)
        self.assertEqual(regions["params"], plan.constants[header.params_offset:header.params_offset + header.params_size])
        self.assertEqual(regions["aux"], plan.constants[header.aux_offset:header.aux_offset + header.aux_size])
        self.assertEqual(regions["op_records"], plan.constants[header.op_records_offset:header.op_records_offset + header.op_records_size])
        self.assertEqual(regions["io_records"], plan.constants[header.io_records_offset:header.io_records_offset + header.io_records_size])
        self.assertEqual(regions["io_records"], pp.pack_v6_io_records(plan.io_records))

        # Closed step kinds/engines and payload mapping.
        optype_kinds = self.stepkind["OPTYPE_STEP_KINDS"]
        closed_kinds = self.stepkind["CLOSED_KINDS"]
        self.assertEqual(set(self.stepkind["EXPECTED_STEP_KINDS"]), set(closed_kinds))
        op_record_bytes = regions["op_records"]
        self.assertEqual(len(op_record_bytes), len(plan.steps) * 128)
        for i, step in enumerate(plan.steps):
            with self.subTest(model=name, step=i, layer=step.name):
                self.assertEqual(step.layer_index, i)
                self.assertEqual(step.name, str(lowered.layer_names[i]))
                self.assertEqual(step.name_ref, plan.names.index(step.name))
                self.assertEqual(plan.names[step.name_ref], step.name)
                self.assertEqual(step.source_op_index, int(lowered.layer_source_op_indices[i]))
                if step.source_op_index != int(ps.SOURCE_OP_INDEX_NONE):
                    self.assertLess(step.source_op_index, plan.source_op_count)
                    self.assertLess(step.source_op_index, int(ps.LP_MAX_SOURCE_OPS))
                else:
                    self.assertEqual(step.source_op_index, int(ps.SOURCE_OP_INDEX_NONE))
                self.assertEqual(step.op_type, int(step.op_record.op_type))
                op = OpType(int(step.op_type))
                kind_name = ps.StepKind(int(step.step_kind)).name
                engine_name = ps.EngineId(int(step.engine_id)).name
                self.assertIn(kind_name, closed_kinds)
                self.assertIn(kind_name, optype_kinds[op.name])
                desc = lowered.layer_descs[i]
                flags = int(desc.flags)
                is_hw = bool(flags & int(LayerFlags.HW_ACCELERATED))
                effective_layer = lowered.effective_layers[i]
                if is_hw:
                    self.assertEqual(step.step_kind, int(ps.StepKind.COMPUTE_HW))
                    self.assertIn(engine_name, ("TILE", "DMA2D", "NORM_REDUCE", "POINTWISE", "TRANSPOSE"))
                    if op in (
                        OpType.GEMM, OpType.CONV2D, OpType.DEPTHWISE_CONV2D,
                        OpType.BATCHED_MATMUL, OpType.MAXPOOL2D, OpType.AVGPOOL2D,
                        OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D, OpType.GATHER,
                    ):
                        self.assertEqual(engine_name, "TILE")
                    elif op in (OpType.CONCAT, OpType.SLICE, OpType.PAD, OpType.RESIZE_NEAREST):
                        self.assertEqual(engine_name, "DMA2D")
                    elif op in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT):
                        self.assertEqual(engine_name, "POINTWISE")
                    elif op in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX_FP32):
                        self.assertEqual(engine_name, "NORM_REDUCE")
                    elif op == OpType.TRANSPOSE_2D:
                        self.assertEqual(engine_name, "TRANSPOSE")
                    expect_gemm = bool(
                        op == OpType.GEMM and
                        not bool(effective_layer.fused_lut) and
                        not bool(flags & int(LayerFlags.FUSED_LUT))
                    )
                    self.assertEqual(step.is_gemm_payload, expect_gemm)
                    if expect_gemm:
                        self.assertEqual(step.payload_kind, int(ps.PayloadKind.GEMM))
                        self.assertEqual(step.payload_size, 32)
                        self.assertEqual(step.payload_offset, step.gemm_payload_offset)
                        self.assertEqual(step.gemm_params_offset, step.gemm_payload_offset + 32)
                        self.assertEqual(step.payload_offset % 64, 0)
                        self.assertEqual(step.gemm_params_offset % 64, 32)
                    else:
                        self.assertEqual(step.payload_kind, int(ps.PayloadKind.NONE))
                        self.assertEqual(step.payload_size, 128)
                        self.assertEqual(step.payload_offset, header.op_records_offset + i * 128)
                        self.assertIsNone(step.gemm_params)
                else:
                    self.assertEqual(step.engine_id, int(ps.EngineId.CPU))
                    self.assertEqual(engine_name, "CPU")
                    self.assertEqual(step.payload_kind, int(ps.PayloadKind.NONE))
                    self.assertEqual(step.payload_size, 128)
                    self.assertEqual(step.payload_offset, header.op_records_offset + i * 128)
                    self.assertFalse(step.is_gemm_payload)
                    self.assertIsNone(step.gemm_params)
                    expected_kind = {
                        OpType.FLATTEN_RESHAPE: ps.StepKind.COPY_STRIDED,
                        OpType.QUANTIZE_INPUT: ps.StepKind.QUANTIZE,
                        OpType.DEQUANTIZE_OUTPUT: ps.StepKind.DEQUANTIZE,
                        OpType.TRANSPOSE_2D: ps.StepKind.TRANSPOSE,
                        OpType.PAD: ps.StepKind.PAD_TAIL,
                        OpType.CONCAT: ps.StepKind.COPY_STRIDED,
                        OpType.SLICE: ps.StepKind.COPY_STRIDED,
                        OpType.RESIZE_NEAREST: ps.StepKind.COPY_STRIDED,
                    }.get(op, ps.StepKind.COMPUTE_CPU)
                    self.assertEqual(step.step_kind, int(expected_kind))
                    self.assertEqual(plan.names[step.name_ref], step.name)

                # OpRecord region/byte-exact record + explicit field mapping.
                raw_rec = op_record_bytes[i * 128:(i + 1) * 128]
                unpacked = pp.unpack_op_record(raw_rec)
                self.assertEqual(unpacked, step.op_record)
                self.assertEqual(unpacked.magic, pp.OP_RECORD_MAGIC)
                self.assertEqual(unpacked.version, 1)
                self.assertEqual(unpacked.op_type, int(desc.op_type))
                self.assertEqual(unpacked.act_type, int(desc.act_type))
                self.assertEqual(unpacked.in_dtype, int(desc.in_dtype))
                self.assertEqual(unpacked.w_dtype, int(desc.w_dtype))
                self.assertEqual(unpacked.out_dtype, int(desc.out_dtype))
                self.assertEqual(unpacked.layer_flags, int(desc.flags))
                self.assertEqual(unpacked.reserved_u16, 0)
                self.assertEqual(unpacked.in_h, int(desc.in_h))
                self.assertEqual(unpacked.in_w, int(desc.in_w))
                self.assertEqual(unpacked.in_c, int(desc.in_c))
                self.assertEqual(unpacked.out_h, int(desc.out_h))
                self.assertEqual(unpacked.out_w, int(desc.out_w))
                self.assertEqual(unpacked.out_c, int(desc.out_c))
                self.assertEqual(unpacked.m_padded, int(desc.m_padded))
                self.assertEqual(unpacked.n_padded, int(desc.n_padded))
                self.assertEqual(unpacked.k_padded, int(desc.k_padded))
                self.assertEqual(unpacked.kernel_packed, int(desc.kernel_packed))
                self.assertEqual(unpacked.in_arena_off, int(desc.in_arena_off))
                self.assertEqual(unpacked.in2_arena_off, int(desc.in2_arena_off))
                self.assertEqual(unpacked.out_arena_off, int(desc.out_arena_off))
                self.assertEqual(unpacked.weight_pkg_off, int(desc.weight_pkg_off))
                self.assertEqual(unpacked.epilogue_pkg_off, int(desc.epilogue_pkg_off))
                self.assertEqual(unpacked.pads_packed, int(desc.pads_packed))
                self.assertEqual(unpacked.clamp_min, int(desc.clamp_min))
                self.assertEqual(unpacked.clamp_max, int(desc.clamp_max))
                self.assertEqual(unpacked.param0, int(desc.reserved0) & 0xFF)
                self.assertEqual(unpacked.param1, int(desc.reserved1) & 0xFF)
                self.assertEqual(unpacked.param2, int(desc.reserved2) & 0xFF)
                self.assertEqual(unpacked.param3, int(desc.reserved3) & 0xFF)
                self.assertEqual(unpacked.param4, int(desc.reserved4) & 0xFF)
                self.assertEqual(unpacked.param5, int(desc.reserved5) & 0xFF)
                self.assertEqual(step.layer_desc, desc)

                # Input/output/weight/epilogue tensor indexes and spans.
                input_names = lowered.layer_input_names[i]
                self.assertEqual(len(step.input_tensor_indices), len(input_names))
                for port, nm in enumerate(input_names):
                    t_idx = step.input_tensor_indices[port]
                    role = plan.tensor_roles[t_idx]
                    if role == "activation":
                        self.assertEqual(plan.tensor_names[t_idx], nm)
                    elif role == "input":
                        self.assertIn(nm, lowered.input_names)
                    elif role == "output":
                        self.assertIn(nm, lowered.output_names)
                    else:
                        self.fail(f"unexpected input tensor role {role!r} for layer '{step.name}'")
                    if port == 0:
                        self.assertEqual(step.input_span, plan.tensors[t_idx].spans[0])
                    if port == 1:
                        self.assertEqual(step.input2_tensor_index, t_idx)
                        self.assertEqual(step.input2_span, plan.tensors[t_idx].spans[0])
                if len(input_names) < 2:
                    self.assertIsNone(step.input2_tensor_index)
                    self.assertIsNone(step.input2_span)
                    self.assertEqual(step.in2_row_stride_bytes, 0)
                out_idx = step.output_tensor_index
                out_name = lowered.layer_output_names[i]
                self.assertTrue(
                    plan.tensor_names[out_idx] == out_name or
                    (plan.tensor_roles[out_idx] == "output" and out_name in lowered.output_names)
                )
                self.assertEqual(step.output_span, plan.tensors[out_idx].spans[0])
                self.assertEqual(step.in_row_stride_bytes, plan.tensors[step.input_tensor_indices[0]].row_stride_bytes)
                self.assertEqual(step.out_row_stride_bytes, plan.tensors[out_idx].row_stride_bytes)
                if step.input2_tensor_index is not None:
                    self.assertEqual(
                        step.in2_row_stride_bytes,
                        plan.tensors[step.input2_tensor_index].row_stride_bytes,
                    )
                w_idx = step.weight_tensor_index
                e_idx = step.epilogue_tensor_index
                self.assertEqual(plan.tensor_roles[w_idx], "weight")
                self.assertEqual(plan.tensor_roles[e_idx], "epilogue")
                self.assertEqual(step.weight_span, plan.tensors[w_idx].spans[0])
                self.assertEqual(step.epilogue_span, plan.tensors[e_idx].spans[0])
                w_off, w_len = lowered.layer_weight_ranges[i]
                e_off, e_len = lowered.layer_epilogue_ranges[i]
                self.assertEqual(step.weight_hw_offset, w_off)
                self.assertEqual(step.weight_hw_bytes, w_len)
                self.assertEqual(step.epilogue_hw_offset, e_off)
                self.assertEqual(step.epilogue_hw_bytes, e_len)
                self.assertEqual(int(step.weight_span.buffer_slot), BUFFER_SLOT_WEIGHTS)
                self.assertEqual(int(step.epilogue_span.buffer_slot), BUFFER_SLOT_EPILOGUE)
                self.assertEqual(int(step.weight_span.byte_offset), w_off)
                self.assertEqual(int(step.weight_span.byte_len), w_len)
                self.assertEqual(int(step.epilogue_span.byte_offset), e_off)
                self.assertEqual(int(step.epilogue_span.byte_len), e_len)
                self.assertEqual(int(step.output_span.buffer_slot), BUFFER_SLOT_OUTPUT if out_name in lowered.output_names else BUFFER_SLOT_ARENA)
                self.assertEqual(int(step.input_span.buffer_slot), BUFFER_SLOT_INPUT if input_names[0] in lowered.input_names else BUFFER_SLOT_ARENA)

                # Accesses: bounds, modes, required tensor/payload coverage.
                self.assertLessEqual(len(step.accesses), int(ps.LP_MAX_ACCESS_PER_STEP))
                access_keys = set()
                for acc_i, access in enumerate(step.accesses):
                    self.assertEqual(access.flags, 0)
                    self.assertEqual(access.reserved, 0)
                    self.assertIn(access.mode, (int(ps.AccessMode.READ), int(ps.AccessMode.WRITE), int(ps.AccessMode.RW)))
                    self.assertIn(int(access.buffer_slot), range(len(plan.buffers)))
                    self.assertLessEqual(
                        int(access.byte_offset) + int(access.byte_len),
                        int(plan.buffers[int(access.buffer_slot)].size),
                    )
                    access_keys.add((int(access.buffer_slot), int(access.mode), int(access.byte_offset), int(access.byte_len)))
                for idx in step.input_tensor_indices:
                    span = plan.tensors[idx].spans[0]
                    self.assertIn((int(span.buffer_slot), int(ps.AccessMode.READ), int(span.byte_offset), int(span.byte_len)), access_keys)
                self.assertIn((int(step.weight_span.buffer_slot), int(ps.AccessMode.READ), int(step.weight_span.byte_offset), int(step.weight_span.byte_len)), access_keys)
                self.assertIn((int(step.epilogue_span.buffer_slot), int(ps.AccessMode.READ), int(step.epilogue_span.byte_offset), int(step.epilogue_span.byte_len)), access_keys)
                self.assertIn((int(step.output_span.buffer_slot), int(ps.AccessMode.WRITE), int(step.output_span.byte_offset), int(step.output_span.byte_len)), access_keys)
                self.assertEqual(int(step.payload_span.buffer_slot), BUFFER_SLOT_PARAMS)
                self.assertIn((int(step.payload_span.buffer_slot), int(ps.AccessMode.READ), int(step.payload_span.byte_offset), int(step.payload_span.byte_len)), access_keys)
                if step.is_gemm_payload:
                    self.assertEqual(int(step.payload_span.byte_offset), step.gemm_payload_offset)
                    self.assertEqual(int(step.payload_span.byte_len), pp.GEMM_PARAMS_BYTES + 32)
                else:
                    self.assertEqual(int(step.payload_span.byte_offset), step.payload_offset)
                    self.assertEqual(int(step.payload_span.byte_len), 128)

        # Schema validator with derived waits (ensures tensor/buffer/step/access/payload schema).
        self._build_draft_steps_and_validate_schema(plan)

        # Tensors/loaders hardening + spans within buffers.
        self.assertEqual(len(plan.buffers), BUFFER_SLOT_COUNT)
        for slot_idx, buf in enumerate(plan.buffers):
            self.assertEqual(int(buf.slot), slot_idx)
            self.assertEqual(int(buf.owner_class), _SLOT_OWNERS[slot_idx])
            self.assertEqual(int(buf.copies), 1)
            self.assertEqual(int(buf.alignment), BUFFER_ALIGNMENT_BYTES)
            self.assertEqual(int(buf.flags), 0)
            self.assertEqual(int(buf.reserved0), 0)
            self.assertEqual(int(buf.reserved1), 0)
            self.assertEqual(int(buf.size) % 64, 0)
        self.assertEqual(int(plan.buffers[BUFFER_SLOT_WEIGHTS].size), int(header.weights_size))
        self.assertEqual(int(plan.buffers[BUFFER_SLOT_EPILOGUE].size), int(header.epilogue_size))
        self.assertEqual(int(plan.buffers[BUFFER_SLOT_PARAMS].size), len(plan.constants))
        self.assertEqual(int(plan.buffers[BUFFER_SLOT_ARENA].size), plan.arena_bytes)
        self.assertEqual(len(plan.tensors), len(plan.tensor_names), len(plan.tensor_roles))
        _assert_loader_tensor_hardening(self, plan)
        for t_idx, tensor in enumerate(plan.tensors):
            self.assertEqual(ps.TensorDesc.unpack(tensor.pack()), tensor)
            self.assertGreaterEqual(int(tensor.name_ref), 0)
            self.assertLess(int(tensor.name_ref), len(plan.names))
            name_val = plan.names[int(tensor.name_ref)]
            self.assertIsInstance(name_val, str)
            self.assertLessEqual(len(name_val.encode("utf-8")), 64)
            if int(tensor.source_op_index) != int(ps.SOURCE_OP_INDEX_NONE):
                self.assertLess(int(tensor.source_op_index), plan.source_op_count)
            self.assertEqual(int(tensor.span_count), len(tensor.spans))
            self.assertLessEqual(len(tensor.spans), 4)
        # MF-11 arena sizing/span bounds.
        inter_end = max(
            (
                int(t.spans[0].byte_offset) + int(t.spans[0].byte_len)
                for t, role in zip(plan.tensors, plan.tensor_roles)
                if role not in ("input", "output", "weight", "epilogue") and int(t.spans[0].buffer_slot) == BUFFER_SLOT_ARENA
            ),
            default=0,
        )
        self.assertLessEqual(inter_end, plan.arena_bytes)
        self.assertEqual(
            plan.arena_bytes,
            align_up(max(int(lowered.arena_bytes), inter_end), BUFFER_ALIGNMENT_BYTES),
        )
        self.assertEqual(plan.workspace_bytes, int(lowered.scratch_bytes))
        self.assertEqual(plan.total_onchip_bytes, int(lowered.onchip_bytes_used))
        # No tensor may use TILED_BLOCKED (loader hardening rejects it); report via warnings.
        for t in plan.tensors:
            self.assertNotEqual(int(t.layout_kind), int(ps.LayoutKind.TILED_BLOCKED))
        for tb_name in plan.tile_blocked_tensor_names:
            self.assertTrue(any(tb_name in w for w in plan.layout_warnings))

        # IO records match lowering io_bindings and prepack metadata reflected in descriptors.
        self.assertEqual(len(plan.io_records), len(lowered.io_bindings))
        expected_io = tuple(pp.V6IoRecord.from_package_io_binding(b) for b in lowered.io_bindings)
        self.assertEqual(plan.io_records, expected_io)
        self.assertEqual(
            tuple(pp.unpack_v6_io_records(regions["io_records"])),
            expected_io,
        )
        input_count = len(lowered.input_names)
        output_count = len(lowered.output_names)
        self.assertEqual(len(plan.input_tensor_indices), input_count)
        self.assertEqual(len(plan.output_tensor_indices), output_count)
        self.assertEqual(plan.input_names, tuple(lowered.input_names))
        self.assertEqual(plan.output_names, tuple(lowered.output_names))
        for b_idx, (binding, rec) in enumerate(zip(lowered.io_bindings, plan.io_records)):
            exp = expected_io[b_idx]
            self.assertEqual(rec, exp)
            self.assertEqual(rec.direction, int(binding.direction))
            self.assertEqual(rec.dtype, int(binding.dtype))
            self.assertEqual(rec.zp, int(binding.zp))
            self.assertEqual(rec.ndim, int(binding.ndim))
            self.assertEqual(rec.arena_offset, int(binding.arena_offset))
            self.assertEqual(rec.byte_size, int(binding.byte_size))
            self.assertEqual(rec.row_stride_bytes, int(binding.row_stride_bytes))
            self.assertEqual(rec.shape0, int(binding.shape0))
            self.assertEqual(rec.shape1, int(binding.shape1))
            self.assertEqual(rec.shape2, int(binding.shape2))
            self.assertEqual(rec.shape3, int(binding.shape3))
            self.assertEqual(rec.layout, int(binding.layout))
            self.assertEqual(rec.prepack_kind, int(binding.prepack_kind))
            self.assertEqual(rec.prepack_pad_value, int(binding.prepack_pad_value))
            self.assertEqual(rec.prepack_flags, int(binding.prepack_flags))
            self.assertLessEqual(len(rec.name.encode("utf-8")), 24)
            is_out = int(binding.direction) == 1
            if is_out:
                tensor_idx = plan.output_tensor_indices[b_idx - input_count]
                self.assertEqual(int(plan.tensors[tensor_idx].spans[0].buffer_slot), BUFFER_SLOT_OUTPUT)
            else:
                tensor_idx = plan.input_tensor_indices[b_idx]
                self.assertEqual(int(plan.tensors[tensor_idx].spans[0].buffer_slot), BUFFER_SLOT_INPUT)
            tensor = plan.tensors[tensor_idx]
            self.assertEqual(int(tensor.spans[0].byte_offset), int(binding.arena_offset))
            self.assertEqual(int(tensor.quant.mode), int(ps.QuantMode.PER_TENSOR_AFFINE))
            self.assertEqual(int(tensor.quant.zero_point), int(binding.zp))
            scale_unpacked = pp.unpack_f32_array(
                plan.constants[tensor.quant.scale_ref:tensor.quant.scale_ref + 4], 1
            )[0]
            self.assertEqual(np.float32(scale_unpacked), np.float32(binding.scale))
            if not is_out and (
                int(binding.prepack_kind) != 0 or
                lowered.input_names[b_idx] in lowered.entry_prepack_specs
            ):
                # MF-02 canonical prepack: PADDED_ROW layout, storage bytes = rows * row_stride.
                self.assertEqual(int(tensor.layout_kind), int(ps.LayoutKind.PADDED_ROW))
                self.assertGreaterEqual(int(tensor.row_stride_bytes), int(binding.row_stride_bytes))
                spec = lowered.entry_prepack_specs.get(lowered.input_names[b_idx])
                rows = int(spec.rows) if spec is not None else max(1, int(binding.byte_size) // max(1, int(binding.shape1)))
                self.assertGreaterEqual(int(tensor.spans[0].byte_len), rows * int(tensor.row_stride_bytes))
                self.assertGreaterEqual(int(tensor.spans[0].byte_len), int(binding.byte_size))

        # GEMM GemmParams / canonical aux consistency.
        aux_lo = int(header.aux_offset)
        aux_hi = aux_lo + int(header.aux_size)
        gemm_seen = 0
        for i, step in enumerate(plan.steps):
            if not step.is_gemm_payload:
                continue
            gemm_seen += 1
            desc = lowered.layer_descs[i]
            layer = lowered.effective_layers[i]
            g = step.gemm_params
            self.assertIsNotNone(g)
            self.assertEqual(step.gemm_canonical_weight_offset, int(g.weight_offset))
            self.assertEqual(step.gemm_canonical_weight_bytes, int(g.weight_bytes))
            self.assertEqual(step.gemm_canonical_epilogue_offset, int(g.epilogue_offset))
            self.assertEqual(step.gemm_canonical_epilogue_count, int(g.epilogue_count))
            cp_raw = plan.constants[step.payload_offset:step.payload_offset + 32]
            self.assertEqual(len(cp_raw), 32)
            cp = ps.ComputePayload.unpack(cp_raw)
            self.assertEqual(int(cp.op_kind), int(pp.PAYLOAD_OP_KIND_GEMM))
            self.assertEqual(int(cp.params_offset), int(step.gemm_params_offset))
            self.assertEqual(int(cp.params_size), 128)
            self.assertEqual(int(cp.input_tensor), int(step.input_tensor_indices[0]))
            self.assertEqual(int(cp.input2_tensor), int(ps.GEMM_TENSOR_REF_NONE))
            self.assertEqual(int(cp.weight_tensor), int(step.weight_tensor_index))
            self.assertEqual(int(cp.output_tensor), int(step.output_tensor_index))
            self.assertEqual(int(cp.epilogue_tensor), int(step.epilogue_tensor_index))
            self.assertEqual(int(cp.lut_tensor), int(ps.GEMM_TENSOR_REF_NONE))
            self.assertTrue(pp.decode_gemm_payload_flags(int(cp.flags))["per_channel"])
            self.assertTrue(pp.decode_gemm_payload_flags(int(cp.flags))["canonical_weights"])
            gp_raw = plan.constants[step.gemm_params_offset:step.gemm_params_offset + 128]
            self.assertEqual(len(gp_raw), 128)
            self.assertEqual(pp.unpack_gemm_params(gp_raw), g)
            # Padded block remainder bytes are zero.
            block_rel = step.gemm_payload_offset - int(header.params_offset)
            tail_start = block_rel + 32 + 128
            tail_end = block_rel + 192
            self.assertEqual(plan.constants[
                int(header.params_offset) + tail_start:int(header.params_offset) + tail_end
            ], b"\x00" * 32)
            m = int(desc.out_h) * int(desc.out_w)
            n = int(desc.out_c)
            k = int(desc.in_c)
            self.assertEqual((g.m, g.n, g.k), (m, n, k))
            self.assertEqual(
                (g.m_padded, g.n_padded, g.k_padded),
                (int(desc.m_padded), int(desc.n_padded), int(desc.k_padded)),
            )
            self.assertEqual((g.tile_m, g.tile_n, g.tile_k, g.simd_k), (16, 16, 16, 8))
            self.assertEqual(g.m_tiles, int(desc.m_padded) // 16)
            self.assertEqual(g.n_tiles, int(desc.n_padded) // 16)
            self.assertEqual(g.k_tiles, int(desc.k_padded) // 16)
            self.assertEqual(g.tile_count, g.m_tiles * g.n_tiles)
            self.assertEqual(
                g.flags & (
                    pp.GEMM_PARAMS_FLAG_PER_CHANNEL |
                    pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS |
                    pp.GEMM_PARAMS_FLAG_TAIL_FROZEN
                ),
                pp.GEMM_PARAMS_FLAG_PER_CHANNEL |
                pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS |
                pp.GEMM_PARAMS_FLAG_TAIL_FROZEN,
            )
            self.assertEqual(g.in_dtype, int(desc.in_dtype))
            self.assertEqual(g.w_dtype, int(desc.w_dtype))
            self.assertEqual(g.out_dtype, int(layer.out_dtype))
            self.assertEqual(g.act_type, int(desc.act_type))
            self.assertEqual(g.in_zp, int(layer.in_zp))
            self.assertEqual(g.out_zp, int(layer.out_zp))
            self.assertEqual(g.clamp_min, int(desc.clamp_min))
            self.assertEqual(g.clamp_max, int(desc.clamp_max))
            # All GemmParams aux offsets are absolute, inside aux region, 64B aligned.
            ref_ranges = (
                ("weight", g.weight_offset, g.weight_bytes),
                ("epilogue", g.epilogue_offset, g.epilogue_count * pp.EPILOGUE_RECORD_BYTES),
                ("weight_scale", g.weight_scale_ref, 4 * g.weight_scale_count),
                ("weight_zp", g.weight_zp_ref, g.weight_zp_count),
                ("in_scale", g.in_scale_ref, 4),
                ("out_scale", g.out_scale_ref, 4),
            )
            for label, off, length in ref_ranges:
                self.assertEqual(int(off) % 64, 0, f"{name} {step.name} {label} offset not 64B aligned")
                self.assertGreaterEqual(int(off), aux_lo, f"{name} {step.name} {label} below aux")
                self.assertLessEqual(int(off) + int(length), aux_hi, f"{name} {step.name} {label} exceeds aux")
            # Canonical row-major weights equal effective LayerIR weights.
            w_arr = np.asarray(layer.weights_nhwc_i8)
            self.assertEqual(tuple(w_arr.shape), (n, k))
            if int(layer.w_dtype) in (int(DType.INT4), int(DType.UINT4)):
                expected_w = np.ascontiguousarray(
                    __import__("litenpu.common", fromlist=["pack_int4_nibbles"]).pack_int4_nibbles(
                        w_arr, is_uint4=(int(layer.w_dtype) == int(DType.UINT4))
                    )
                ).tobytes()
                self.assertEqual(g.weight_row_stride_bytes, (k + 1) // 2)
            else:
                expected_w = np.ascontiguousarray(w_arr).view(np.uint8).tobytes()
                self.assertEqual(g.weight_row_stride_bytes, k)
            self.assertEqual(g.weight_bytes, len(expected_w))
            self.assertEqual(
                plan.constants[g.weight_offset:g.weight_offset + g.weight_bytes],
                expected_w,
            )
            # Canonical epilogue records match effective layer arrays.
            expected_epi = _expected_canonical_epilogue(layer, n)
            self.assertEqual(g.epilogue_count, n)
            self.assertEqual(g.epilogue_record_bytes, 12)
            parsed_epi = pp.unpack_epilogue_records(
                plan.constants[g.epilogue_offset:g.epilogue_offset + n * 12],
                count=n,
            )
            self.assertEqual(parsed_epi, expected_epi)
            any_wzp = any(int(r.w_zp) != 0 for r in parsed_epi)
            self.assertEqual(
                bool(int(g.flags) & pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP),
                any_wzp,
            )
            # Weight scale/zp aux values match effective-layer reconstruction.
            self.assertEqual(g.weight_scale_count, n)
            self.assertEqual(g.weight_zp_count, n)
            scales = np.asarray(
                pp.unpack_f32_array(
                    plan.constants[g.weight_scale_ref:g.weight_scale_ref + 4 * n], n
                ),
                dtype=np.float32,
            )
            self.assertEqual(scales.shape, (n,))
            self.assertTrue(np.all(np.isfinite(scales)))
            self.assertTrue(np.all(scales >= 0.0))
            if layer.w_scales_ng is not None and np.asarray(layer.w_scales_ng).ndim == 1:
                np.testing.assert_array_equal(scales, np.asarray(layer.w_scales_ng, dtype=np.float32))
            else:
                in_scale = float(np.float32(layer.in1_scale))
                out_scale = float(np.float32(layer.out_scale))
                mult_arr = np.asarray(layer.mult_i32, dtype=np.int64).reshape(-1)
                rsh_arr = np.asarray(layer.rshift_u8, dtype=np.uint8).reshape(-1)
                mult = np.full((n,), int(mult_arr[0]), dtype=np.int64) if mult_arr.size == 1 else mult_arr
                rsh = np.full((n,), int(rsh_arr[0]), dtype=np.uint8) if rsh_arr.size == 1 else rsh_arr
                for c in range(n):
                    eff = float(np.ldexp(float(mult[c]), -int(rsh[c]))) if int(rsh[c]) > 0 else float(mult[c])
                    exp_scale = np.float32((eff * out_scale) / in_scale)
                    self.assertEqual(np.float32(scales[c]), exp_scale)
            zp_unpacked = pp.unpack_i8_array(
                plan.constants[g.weight_zp_ref:g.weight_zp_ref + g.weight_zp_count],
                g.weight_zp_count,
            )
            self.assertEqual(zp_unpacked, tuple(int(r.w_zp) for r in parsed_epi))
            # Input/output scale refs equal activation tensor aux scales.
            in_t = plan.tensors[step.input_tensor_indices[0]]
            out_t = plan.tensors[step.output_tensor_index]
            self.assertEqual(g.in_scale_ref, int(in_t.quant.scale_ref))
            self.assertEqual(g.out_scale_ref, int(out_t.quant.scale_ref))
            self.assertEqual(g.in_scale_ref % 64, 0)
            self.assertEqual(g.out_scale_ref % 64, 0)
            # Source op/tensor names back-lookup for tensor refs.
            for ref_idx in (
                int(cp.input_tensor), int(cp.weight_tensor),
                int(cp.output_tensor), int(cp.epilogue_tensor),
            ):
                self.assertLess(ref_idx, len(plan.tensors))
                self.assertLess(int(plan.tensors[ref_idx].name_ref), len(plan.names))
        # Every GEMM without fused LUT should have been seen.
        expected_gemm_count = sum(
            1 for i, d in enumerate(lowered.layer_descs)
            if (int(d.flags) & int(LayerFlags.HW_ACCELERATED)) and
            OpType(int(d.op_type)) == OpType.GEMM and
            not (int(d.flags) & int(LayerFlags.FUSED_LUT)) and
            not bool(lowered.effective_layers[i].fused_lut)
        )
        self.assertEqual(gemm_seen, expected_gemm_count)
        # Weight/epilogue tensors exist per layer and match lowering ranges.
        for i in range(len(lowered.layer_descs)):
            step = plan.steps[i]
            w_off, w_len = lowered.layer_weight_ranges[i]
            e_off, e_len = lowered.layer_epilogue_ranges[i]
            self.assertEqual(int(plan.tensors[step.weight_tensor_index].spans[0].byte_offset), w_off)
            self.assertEqual(int(plan.tensors[step.weight_tensor_index].spans[0].byte_len), w_len)
            self.assertEqual(int(plan.tensors[step.epilogue_tensor_index].spans[0].byte_offset), e_off)
            self.assertEqual(int(plan.tensors[step.epilogue_tensor_index].spans[0].byte_len), e_len)
        # Tensor roles: 2 weight/epilogue tensors per layer + IO/intermediate activations.
        self.assertEqual(sum(1 for r in plan.tensor_roles if r == "weight"), len(lowered.layer_descs))
        self.assertEqual(sum(1 for r in plan.tensor_roles if r == "epilogue"), len(lowered.layer_descs))
        self.assertEqual(sum(1 for r in plan.tensor_roles if r == "input"), input_count)
        self.assertEqual(sum(1 for r in plan.tensor_roles if r == "output"), output_count)
        self.assertGreaterEqual(len(plan.tensors), len(lowered.layer_descs) * 2 + input_count + output_count)
        # Every graph input/output has a tensor in the right slot.
        for t_idx in plan.input_tensor_indices:
            self.assertEqual(plan.tensor_roles[t_idx], "input")
            self.assertEqual(int(plan.tensors[t_idx].spans[0].buffer_slot), BUFFER_SLOT_INPUT)
        for t_idx in plan.output_tensor_indices:
            self.assertEqual(plan.tensor_roles[t_idx], "output")
            self.assertEqual(int(plan.tensors[t_idx].spans[0].buffer_slot), BUFFER_SLOT_OUTPUT)
        # Names table sanity.
        self.assertEqual(len(plan.names), len(set(plan.names)))
        for nm in plan.names:
            self.assertLessEqual(len(nm.encode("utf-8")), 64)
            self.assertNotIn("\x00", nm)
        # Deterministic metrics sanity per model.
        self.assertGreater(len(plan.steps), 0)
        self.assertGreaterEqual(plan.total_tile_count, 0)
        self.assertGreaterEqual(len(plan.constants), int(pp.CONSTANTS_HEADER_BYTES))

    def test_required_proxies_full_normalization(self) -> None:
        for name in _ALL_MODELS:
            with self.subTest(model=name):
                self._check_model(name)
        # Required proxies fold provably identity reshape views into adjacent HW descriptors, so
        # their normalized steps are pure COMPUTE_HW while still covering all HW engine classes.
        kinds = {
            ps.StepKind(int(s.step_kind)).name
            for name in _REQUIRED_MATRIX_MODELS
            for s in self.models[name][3].steps
        }
        self.assertIn("COMPUTE_HW", kinds)
        self.assertEqual(kinds, {"COMPUTE_HW"})
        self.assertTrue(kinds <= set(self.stepkind["CLOSED_KINDS"]))
        engines = {
            ps.EngineId(int(s.engine_id)).name
            for name in _REQUIRED_MATRIX_MODELS
            for s in self.models[name][3].steps
        }
        self.assertTrue(
            {"TILE", "DMA2D", "POINTWISE", "NORM_REDUCE", "TRANSPOSE"} <= engines
        )

    def test_prepack_and_tile_blocked_fallback_metadata(self) -> None:
        # MF-02: prepack models carry canonical PADDED_ROW input descriptors + IO prepack metadata.
        for name in ("resnet18", "mobilenetv3_small", "vit_b16"):
            cfg, gir, lowered, plan = self.models[name]
            self.assertTrue(lowered.entry_prepack_specs)
            for t_idx in plan.input_tensor_indices:
                t = plan.tensors[t_idx]
                self.assertEqual(int(t.layout_kind), int(ps.LayoutKind.PADDED_ROW))
                rec = next(r for r in plan.io_records if r.direction == 0)
                self.assertEqual(rec.prepack_kind, 1)
                spec = next(iter(lowered.entry_prepack_specs.values()))
                self.assertGreaterEqual(int(t.row_stride_bytes), int(spec.row_stride_bytes))
                self.assertGreaterEqual(int(t.spans[0].byte_len), int(spec.rows) * int(t.row_stride_bytes))
        # Tile-blocked lowering roots are reported as RAW fallback (loader rejects TILED_BLOCKED).
        for name in ("mobilenetv3_small", "bert_base", "vit_b16", "yolov8n_w4"):
            cfg, gir, lowered, plan = self.models[name]
            self.assertEqual(len(plan.tile_blocked_tensor_names), len(set(plan.tile_blocked_tensor_names)))
            self.assertGreaterEqual(len(plan.tile_blocked_tensor_names), 1)
            for t in plan.tensors:
                self.assertNotEqual(int(t.layout_kind), int(ps.LayoutKind.TILED_BLOCKED))
            self.assertTrue(plan.layout_warnings)

    def test_micro_gemm_canonical_matches_r1_shape(self) -> None:
        cfg, gir, lowered, plan = self.models["micro_gemm_odd_m1"]
        self.assertEqual(len(plan.steps), 2)
        self.assertTrue(all(s.is_gemm_payload for s in plan.steps))
        self.assertEqual(plan.steps[0].gemm_params.m, 1)
        self.assertEqual(plan.steps[0].gemm_params.n, 24)
        self.assertEqual(plan.steps[0].gemm_params.k, 24)
        self.assertEqual(plan.steps[0].gemm_params.m_padded, 16)
        self.assertEqual(plan.steps[0].gemm_params.n_padded, 32)
        self.assertEqual(plan.steps[0].gemm_params.k_padded, 32)
        self.assertEqual(plan.steps[1].gemm_params.n, 12)
        self.assertEqual(plan.steps[1].gemm_params.n_padded, 16)
        self.assertEqual(plan.steps[1].gemm_params.k, 24)
        self.assertEqual(plan.constants_header.record_count, 2)
        self.assertEqual(plan.constants_header.params_size, 2 * 192)
        self.assertEqual(plan.arena_bytes, align_up(lowered.arena_bytes, 64))


if __name__ == "__main__":
    unittest.main()
