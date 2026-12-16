#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP5C targeted tests for v6-only harness / mockplan execution."""

from __future__ import annotations

import ctypes
import unittest

import numpy as np
from onnx import helper

from litenpu.common import DType, HWFeature, HardwareConfig, OpType, get_build_dir
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.packer import compile_onnx_to_package
from test.harness.backends import CPackageIOBinding
from test.harness.distributions import generate_input_suite, quantize_for_graph
from test.harness.mock_plan_runtime import (
    build_synthetic_gemm_package,
    load_v6_package,
    run_mock_plan,
    run_mockplan_tier,
    set_tile_pipe_depth,
)
from test.harness.models import (
    OnnxQDQGraphBuilder,
    build_parametric_deconv_onnx,
    build_parametric_gemm_onnx,
)
from test.harness.pipeline import VerificationPipeline


_REQUIRED_PROXY_NAMES = (
    "resnet18",
    "mobilenetv3_small",
    "bert_base",
    "vit_b16",
    "yolov8n_w4",
)


def _cfg_for(features: HWFeature, **overrides) -> HardwareConfig:
    base = dict(
        features=features,
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
    )
    base.update(overrides)
    return HardwareConfig(**base)


def _sample_from_graph(graph_ir, *, seed: int = 1234):
    return generate_input_suite(
        graph_ir.input_nchw_shape,
        graph_ir.input_scale,
        graph_ir.input_zp,
        graph_ir.input_dtype,
        distributions=("uniform",),
        seed=seed,
    )[0]


class TestHarnessV6MockPlan(unittest.TestCase):
    def test_v6_io_binding_ctypes_is_64_bytes_and_has_prepack_fields(self) -> None:
        self.assertEqual(ctypes.sizeof(CPackageIOBinding), 64)
        names = [name for name, _ in CPackageIOBinding._fields_]
        self.assertIn("layout", names)
        self.assertIn("prepack_kind", names)
        self.assertIn("prepack_pad_value", names)
        self.assertIn("prepack_flags", names)
        self.assertNotIn("reserved", names)

    def test_micro_v6_pipeline_uses_compiled_lcp2_package_and_reports_metrics(self) -> None:
        proto = build_parametric_gemm_onnx(
            m_rows=1, k_cols=24, n_cols=12, hidden_dim=24, seed=102
        )
        cfg = _cfg_for(HWFeature.CORE_BASE)
        compiled = compile_onnx_to_package(proto, hw_config=cfg, include_io_bindings=True)
        parsed = compiled.parsed
        self.assertIsNotNone(parsed)
        hdr = pp.unpack_constants_header(parsed.constants)
        self.assertEqual(int(hdr.magic), int(pp.CONSTANTS_MAGIC))
        self.assertEqual(int(hdr.version), 2)
        self.assertEqual(int(hdr.record_count), len(parsed.steps))
        self.assertEqual(len(parsed.steps), 2)
        self.assertEqual(len(pp.unpack_op_records(
            parsed.constants[hdr.op_records_offset:hdr.op_records_offset + hdr.op_records_size],
            hdr.record_count,
        )), 2)
        self.assertEqual(len(compiled.io_bindings), 2)

        sample = _sample_from_graph(compiled.graph_ir, seed=2026)
        pipeline = VerificationPipeline(get_build_dir("refactor", "P4", "WP5C", "tests"))
        records, _fb, _caps = pipeline.verify_compiled_model(
            name="micro_gemm_odd_m1",
            compiled=compiled,
            hw_cfg=cfg,
            samples=[sample],
            tiers=("ir", "emulator", "mockplan"),
        )
        self.assertEqual(len(records), 1)
        telemetry = records[0].telemetry
        pkg_meta = telemetry["package"]
        self.assertEqual(pkg_meta["plan_bytes"], len(compiled.pkg_bytes))
        self.assertEqual(pkg_meta["template_count"], len(parsed.templates) // 64)
        self.assertEqual(pkg_meta["reloc_count"], len(parsed.relocs))
        self.assertEqual(pkg_meta["op_record_count"], 2)
        self.assertEqual(pkg_meta["io_record_count"], 2)
        self.assertTrue(pkg_meta["mock_only"])
        self.assertFalse(pkg_meta["hardware_overlap_measured"])
        mp = telemetry["mockplan"]
        self.assertTrue(mp["mock_only"])
        self.assertFalse(mp["hardware_overlap_measured"])
        self.assertEqual(mp["op_record_count"], 2)
        self.assertEqual(mp["io_record_count"], 2)
        self.assertEqual(mp["tile_count_total"], len(parsed.templates) // 64)
        self.assertEqual(
            mp["dispatch_semantics"],
            "deterministic_mock_wave_replay_not_hardware_overlap",
        )

    def test_required_proxies_v6_three_tier_0ulp_mock_only(self) -> None:
        from test.model_matrix.catalog import get_matrix_catalog

        matrix = get_matrix_catalog()
        pipeline = VerificationPipeline(get_build_dir("refactor", "P4", "WP5C", "tests_models"))
        for name in _REQUIRED_PROXY_NAMES:
            with self.subTest(model=name):
                spec = matrix[name]
                proto = spec.build_fn()
                cfg = _cfg_for(spec.features)
                compiled = compile_onnx_to_package(proto, hw_config=cfg)
                sample = _sample_from_graph(compiled.graph_ir, seed=77)
                records, _fb, _caps = pipeline.verify_compiled_model(
                    name=name,
                    compiled=compiled,
                    hw_cfg=cfg,
                    samples=[sample],
                    tiers=("ir", "emulator", "mockplan"),
                )
                self.assertEqual(len(records), 1)
                self.assertGreater(records[0].checked_bytes, 0)
                mp = records[0].telemetry["mockplan"]
                self.assertTrue(mp["mock_only"])
                self.assertFalse(mp["hardware_overlap_measured"])
                self.assertEqual(mp["op_record_count"], len(compiled.parsed.steps))

    def test_synthetic_gemm_package_emits_lcp2_op_and_io_records(self) -> None:
        sp = build_synthetic_gemm_package(
            num_steps=2,
            m=2,
            n=8,
            k=8,
            tile_m=4,
            tile_n=4,
            tile_k=4,
            simd_k=4,
            independent=True,
            seed=7,
        )
        parsed = sp.parsed
        hdr = pp.unpack_constants_header(parsed.constants)
        self.assertEqual(int(hdr.magic), int(pp.CONSTANTS_MAGIC))
        self.assertEqual(int(hdr.version), 2)
        self.assertEqual(int(hdr.record_count), 2)
        ops = pp.unpack_op_records(
            parsed.constants[hdr.op_records_offset:hdr.op_records_offset + hdr.op_records_size],
            hdr.record_count,
        )
        ios = pp.unpack_v6_io_records(
            parsed.constants[hdr.io_records_offset:hdr.io_records_offset + hdr.io_records_size]
        )
        self.assertEqual(len(ops), 2)
        self.assertEqual(len(ios), 3)
        self.assertEqual(len(ios), int(parsed.plan_header.num_io))
        self.assertEqual(parsed.buffers[3].size, len(parsed.constants))
        result = run_mock_plan(sp.pkg_bytes, sp.input_data)
        self.assertEqual(len(result.outputs), 2)
        self.assertTrue(result.metadata["mock_only"])
        self.assertFalse(result.metadata["hardware_overlap_measured"])
        self.assertEqual(result.metadata["op_record_count"], 2)
        self.assertEqual(result.metadata["io_record_count"], 3)
        # Declaration-only pipelining is opt-in and still mock-only.
        piped = set_tile_pipe_depth(sp.pkg_bytes, 1)
        with self.assertRaises(ps.PlanValidationError) as cm:
            load_v6_package(piped)
        self.assertEqual(cm.exception.code, int(ps.LP_ERR_UNSUPPORTED_OP))
        allowed = run_mock_plan(piped, sp.input_data, allow_pipelined=True)
        self.assertTrue(allowed.metadata["allow_pipelined"])
        self.assertTrue(allowed.metadata["mock_only"])
        self.assertEqual(
            tuple(a.tobytes() for a in allowed.outputs),
            tuple(a.tobytes() for a in result.outputs),
        )

    def _compact_conv_onnx(
        self,
        *,
        in_c: int,
        out_c: int,
        in_h: int,
        in_w: int,
        num_convs: int = 1,
        seed: int = 901,
    ):
        rng = np.random.default_rng(seed)
        b = OnnxQDQGraphBuilder(f"compact_conv_{in_h}x{in_w}_o{out_c}", act_dtype=DType.INT8)
        cur = b.qdq("X", "in", 0.02, -8)
        in_k = in_c
        for idx in range(num_convs):
            cur = b.conv2d(
                rng, cur, f"c{idx}", in_k, out_c, kh=3, kw=3, stride=1, pad=1,
                act=("relu" if idx == num_convs - 1 else None), out_scale=0.03,
            )
            in_k = out_c
        return b.finalize("X", (1, in_c, in_h, in_w), cur, (1, out_c, in_h, in_w))

    def test_compact_m_greater_than_1_conv_padded_stride_mockplan_0ulp(self) -> None:
        cfg = _cfg_for(HWFeature.CNN)
        pipeline = VerificationPipeline(get_build_dir("refactor", "P4", "WP5C", "tests_compact_conv"))
        cases = (
            ("conv3x3_28x28_c1_o8", 1, 8, 28, 28, 1, 802),
            ("conv3x3_8x8x8_o8", 8, 8, 8, 8, 1, 803),
            ("conv3x3_8x8x8_chain_o8", 8, 8, 8, 8, 2, 804),
        )
        for label, in_c, out_c, in_h, in_w, num_convs, seed in cases:
            with self.subTest(case=label):
                proto = self._compact_conv_onnx(
                    in_c=in_c, out_c=out_c, in_h=in_h, in_w=in_w,
                    num_convs=num_convs, seed=seed,
                )
                compiled = compile_onnx_to_package(proto, hw_config=cfg)
                parsed = compiled.parsed
                assert parsed is not None
                out_idx = int(compiled.normalized_layout.output_tensor_indices[0])
                out_t = parsed.tensors[out_idx]
                self.assertGreater(int(out_t.valid_m) * int(out_t.valid_n), int(out_c))
                self.assertEqual(int(out_t.valid_n), int(out_c))
                self.assertGreater(int(out_t.valid_m), 1)
                self.assertEqual(int(out_t.layout_kind), int(ps.LayoutKind.PADDED_ROW))
                self.assertEqual(int(out_t.row_stride_bytes), 16)
                hdr = pp.unpack_constants_header(parsed.constants)
                io_records = pp.unpack_v6_io_records(
                    parsed.constants[
                        hdr.io_records_offset:hdr.io_records_offset + hdr.io_records_size
                    ]
                )
                out_rec = [r for r in io_records if int(r.direction) == 1][0]
                self.assertEqual(int(out_rec.byte_size), int(out_t.valid_m * out_c))
                self.assertEqual(int(out_rec.row_stride_bytes), int(out_c))
                sample = _sample_from_graph(compiled.graph_ir, seed=seed)
                records, _fb, _caps = pipeline.verify_compiled_model(
                    name=label,
                    compiled=compiled,
                    hw_cfg=cfg,
                    samples=[sample],
                    tiers=("ir", "emulator", "mockplan"),
                )
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].checked_bytes, int(out_t.valid_m * out_c))
                mp = records[0].telemetry["mockplan"]
                self.assertTrue(mp["mock_only"])
                self.assertFalse(mp["hardware_overlap_measured"])

    def test_w4_per_channel_gemm_payload_mockplan_0ulp(self) -> None:
        cfg = _cfg_for(HWFeature.CNN | HWFeature.LOWBIT)
        pipeline = VerificationPipeline(get_build_dir("refactor", "P4", "WP5C", "tests_w4_pc"))
        cases = (
            ("int4_pc_m1_k33", dict(
                m_rows=1, k_cols=33, n_cols=13, w_bits=4,
                is_uint_w=False, asym_w_zp=True, group_size=0, seed=311,
            )),
            ("uint4_pc_m1_k32", dict(
                m_rows=1, k_cols=32, n_cols=16, w_bits=4,
                is_uint_w=True, group_size=0, seed=312,
            )),
            ("int4_pc_m8_k32", dict(
                m_rows=8, k_cols=32, n_cols=16, w_bits=4,
                is_uint_w=False, group_size=0, seed=313,
            )),
        )
        for label, kwargs in cases:
            with self.subTest(case=label):
                proto = build_parametric_gemm_onnx(**kwargs)
                compiled = compile_onnx_to_package(proto, hw_config=cfg)
                parsed = compiled.parsed
                assert parsed is not None
                hdr = pp.unpack_constants_header(parsed.constants)
                ops = pp.unpack_op_records(
                    parsed.constants[
                        hdr.op_records_offset:hdr.op_records_offset + hdr.op_records_size
                    ],
                    hdr.record_count,
                )
                w4_payload_steps = 0
                for step, rec in zip(parsed.steps, ops):
                    if int(step.payload_kind) != int(ps.PayloadKind.GEMM):
                        continue
                    if int(rec.w_dtype) not in (int(DType.INT4), int(DType.UINT4)):
                        continue
                    cp = ps.ComputePayload.unpack(
                        parsed.constants[step.payload_offset:step.payload_offset + 32]
                    )
                    gp = pp.unpack_gemm_params(
                        parsed.constants[cp.params_offset:cp.params_offset + int(cp.params_size)]
                    )
                    self.assertEqual(int(gp.weight_row_stride_bytes), (int(gp.k) + 1) // 2)
                    self.assertLess(int(gp.weight_row_stride_bytes), int(gp.k))
                    self.assertGreaterEqual(
                        int(gp.weight_bytes), int(gp.n) * int(gp.weight_row_stride_bytes)
                    )
                    w4_payload_steps += 1
                self.assertGreater(w4_payload_steps, 0)
                samples = generate_input_suite(
                    compiled.graph_ir.input_nchw_shape,
                    compiled.graph_ir.input_scale,
                    compiled.graph_ir.input_zp,
                    compiled.graph_ir.input_dtype,
                    distributions=("uniform", "boundary"),
                    seed=44,
                )
                records, _fb, _caps = pipeline.verify_compiled_model(
                    name=label,
                    compiled=compiled,
                    hw_cfg=cfg,
                    samples=samples,
                    tiers=("ir", "emulator", "mockplan"),
                )
                self.assertEqual(len(records), 2)
                for rec in records:
                    mp = rec.telemetry["mockplan"]
                    self.assertTrue(mp["mock_only"])
                    self.assertFalse(mp["hardware_overlap_measured"])
                if label == "int4_pc_m1_k33":
                    modes = {
                        s["math_execution_mode"]
                        for s in records[0].telemetry["mockplan"]["step_stats"]
                        if int(s["payload_kind"]) == int(ps.PayloadKind.GEMM)
                    }
                    self.assertIn("gemm_tile_templates_with_gemmpayload", modes)

    def test_w4_matrix_proxies_mockplan_0ulp(self) -> None:
        from test.model_matrix.catalog import get_matrix_catalog

        matrix = get_matrix_catalog()
        pipeline = VerificationPipeline(get_build_dir("refactor", "P4", "WP5C", "tests_w4_proxies"))
        for name in ("vit_w4", "resnet18_w4", "smollm2_w4", "yolov8n_w4"):
            with self.subTest(model=name):
                spec = matrix[name]
                compiled = compile_onnx_to_package(spec.build_fn(), hw_config=_cfg_for(spec.features))
                sample = _sample_from_graph(compiled.graph_ir, seed=55)
                records, _fb, _caps = pipeline.verify_compiled_model(
                    name=name,
                    compiled=compiled,
                    hw_cfg=_cfg_for(spec.features),
                    samples=[sample],
                    tiers=("ir", "emulator", "mockplan"),
                )
                self.assertEqual(len(records), 1)
                self.assertGreater(records[0].checked_bytes, 0)
                mp = records[0].telemetry["mockplan"]
                self.assertTrue(mp["mock_only"])
                self.assertFalse(mp["hardware_overlap_measured"])

    def test_cpu_fallback_ops_mockplan_0ulp(self) -> None:
        cfg = _cfg_for(HWFeature.FULL)
        pipeline = VerificationPipeline(get_build_dir("refactor", "P4", "WP5C", "tests_cpu_ops"))
        rng = np.random.default_rng(7)
        protos = {
            "conv_transpose": build_parametric_deconv_onnx(seed=5),
        }
        b = OnnxQDQGraphBuilder("resize_bilinear", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, 0)
        roi = b.const("roi", np.array([], dtype=np.float32))
        sc = b.const("sc", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        b.nodes.append(helper.make_node(
            "Resize", [x, roi, sc], ["rsz_r"], mode="linear",
            coordinate_transformation_mode="half_pixel", name="rsz_lin",
        ))
        out = b.qdq("rsz_r", "out", 0.03)
        protos["resize_bilinear"] = b.finalize("X", (1, 2, 4, 4), out, (1, 2, 8, 8))

        b = OnnxQDQGraphBuilder("groupnorm", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, 0)
        gamma = b.const("gamma", np.ones(8, dtype=np.float32))
        beta = b.const("beta", np.zeros(8, dtype=np.float32))
        b.nodes.append(helper.make_node(
            "GroupNormalization", [x, gamma, beta], ["gn_r"],
            num_groups=2, epsilon=1e-5, name="gn",
        ))
        out = b.qdq("gn_r", "out", 0.03)
        protos["groupnorm"] = b.finalize("X", (1, 8, 4, 4), out, (1, 8, 4, 4))

        b = OnnxQDQGraphBuilder("prelu", act_dtype=DType.INT8)
        x = b.qdq("X", "in", 0.03, 0)
        slopes = b.const("slopes", np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
        b.nodes.append(helper.make_node("PRelu", [x, slopes], ["pr_r"], name="pr"))
        out = b.qdq("pr_r", "out", 0.03)
        protos["prelu"] = b.finalize("X", (1, 4, 4, 4), out, (1, 4, 4, 4))

        for label, proto in protos.items():
            with self.subTest(case=label):
                compiled = compile_onnx_to_package(proto, hw_config=cfg)
                sample = _sample_from_graph(compiled.graph_ir, seed=19)
                records, _fb, _caps = pipeline.verify_compiled_model(
                    name=label,
                    compiled=compiled,
                    hw_cfg=cfg,
                    samples=[sample],
                    tiers=("ir", "emulator", "mockplan"),
                )
                self.assertEqual(len(records), 1)
                self.assertGreater(records[0].checked_bytes, 0)
                mp = records[0].telemetry["mockplan"]
                self.assertTrue(mp["mock_only"])
                self.assertFalse(mp["hardware_overlap_measured"])
        _ = rng

    def _manual_where_package(self):
        cfg = _cfg_for(HWFeature.FULL)
        in_bytes = 8
        rec = pp.OpRecord(
            op_type=int(OpType.WHERE_SELECT),
            act_type=0,
            in_dtype=int(DType.UINT8),
            w_dtype=int(DType.INT8),
            out_dtype=int(DType.INT8),
            layer_flags=0,
            in_h=2, in_w=2, in_c=2,
            out_h=2, out_w=2, out_c=2,
            m_padded=4, n_padded=2, k_padded=2,
            kernel_packed=2,
            input_slot=0,
            input2_slot=0,
            output_slot=5,
            weight_slot=1,
            epilogue_slot=2,
            reserved_slot=0,
            in_arena_off=0,
            in2_arena_off=64,
            out_arena_off=0,
            weight_pkg_off=2,
            epilogue_pkg_off=0,
            pads_packed=128,
            clamp_min=-128,
            clamp_max=127,
            in_zp=0,
            out_zp=0,
        )
        io_records = (
            pp.V6IoRecord(
                direction=0, dtype=int(DType.UINT8), zp=0, ndim=2,
                arena_offset=0, byte_size=in_bytes, row_stride_bytes=2,
                scale=1.0, shape0=4, shape1=2, shape2=1, shape3=1, name="cond",
            ),
            pp.V6IoRecord(
                direction=0, dtype=int(DType.INT8), zp=0, ndim=2,
                arena_offset=64, byte_size=in_bytes, row_stride_bytes=2,
                scale=1.0, shape0=4, shape1=2, shape2=1, shape3=1, name="x",
            ),
            pp.V6IoRecord(
                direction=0, dtype=int(DType.INT8), zp=0, ndim=2,
                arena_offset=128, byte_size=in_bytes, row_stride_bytes=2,
                scale=1.0, shape0=4, shape1=2, shape2=1, shape3=1, name="y",
            ),
            pp.V6IoRecord(
                direction=1, dtype=int(DType.INT8), zp=0, ndim=2,
                arena_offset=0, byte_size=in_bytes, row_stride_bytes=2,
                scale=1.0, shape0=4, shape1=2, shape2=1, shape3=1, name="out",
            ),
        )
        constants, hdr = pp.build_constants_image(
            op_records=pp.pack_op_records([rec]),
            io_records=pp.pack_v6_io_records(io_records),
            record_count=1,
        )
        names = ("where_graph", "cond", "x", "y", "out")

        def _tensor(idx, dt, slot, off, name_ref):
            return ps.TensorDesc(
                offset_bytes=off, row_stride_bytes=2, valid_m=4, valid_n=2, valid_k=2,
                dtype=dt, layout_kind=int(ps.LayoutKind.RAW), ndim=2, span_count=1,
                quant=ps.QuantDesc(), flags=0,
                source_op_index=int(ps.SOURCE_OP_INDEX_NONE), name_ref=name_ref,
                dims=(4, 2), elem_strides=(2, 1), byte_strides=(2, 1),
                spans=(ps.MemorySpan(buffer_slot=slot, byte_offset=off, byte_len=in_bytes),),
            )

        tensors = (
            _tensor(0, int(DType.UINT8), 0, 0, 1),
            _tensor(1, int(DType.INT8), 0, 64, 2),
            _tensor(2, int(DType.INT8), 0, 128, 3),
            _tensor(3, int(DType.INT8), 5, 0, 4),
        )
        step = ps.Step(
            kind=int(ps.StepKind.COMPUTE_CPU),
            engine_id=int(ps.EngineId.CPU),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.NONE),
            source_op_index=0,
            name_ref=0,
            waits_on=(),
            access=(
                ps.Access(buffer_slot=0, mode=int(ps.AccessMode.READ), byte_offset=0, byte_len=192),
                ps.Access(buffer_slot=5, mode=int(ps.AccessMode.WRITE), byte_offset=0, byte_len=64),
            ),
            payload_offset=int(hdr.op_records_offset),
            payload_size=int(pp.OP_RECORD_BYTES),
            template_offset=0,
            template_size=0,
            tile_loop=ps.TileLoop(),
            reserved=0,
        )
        owner = (
            int(ps.BufferOwner.INPUT),
            int(ps.BufferOwner.WEIGHTS),
            int(ps.BufferOwner.CONSTANT),
            int(ps.BufferOwner.CONSTANT),
            int(ps.BufferOwner.ARENA),
            int(ps.BufferOwner.OUTPUT),
        )
        sizes = (192, 64, 64, len(constants), 64, 64)
        buffers = tuple(
            ps.BufferSlot(
                slot=i, flags=0, owner_class=owner[i], copies=1, size=sizes[i], alignment=64,
            )
            for i in range(6)
        )
        plan = ps.Plan(
            tensors=tensors,
            steps=(step,),
            buffers=buffers,
            relocs=(),
            names=names,
            templates=b"",
            constants=constants,
            num_inputs=3,
            num_outputs=1,
            num_io=4,
            total_arena_bytes=64,
            total_onchip_bytes=0,
            workspace_bytes=0,
            max_pipe_depth=0,
            tile_count_total=0,
            diagnostics_flags=0,
            source_op_count=1,
            flags=0,
            schema_version=int(ps.PLAN_SCHEMA_VERSION),
            hw_geometry=ps.hw_geometry_from_hw_config(cfg),
            required_features=0,
            pkg_flags=0,
        )
        ps.validate_plan(plan)
        pkg = ps.build_v6_package(plan)
        ps.parse_v6_package(pkg)
        return pkg, cfg

    def test_where_select_mockplan_0ulp(self) -> None:
        pkg, cfg = self._manual_where_package()
        cond = (np.arange(8).reshape(4, 2) % 2 == 0).astype(np.uint8)
        x = np.array(
            [[1, -2], [3, -4], [5, -6], [7, -8]], dtype=np.int8,
        )
        y = np.array(
            [[-1, 2], [-3, 4], [-5, 6], [-7, 8]], dtype=np.int8,
        )
        out, meta = run_mockplan_tier(
            pkg, {"cond": cond, "x": x, "y": y}, cfg,
        )
        self.assertEqual(out.dtype, np.dtype(np.int8))
        expected = np.where(cond.astype(bool), x, y).reshape(-1).view(np.uint8)
        self.assertEqual(out.view(np.uint8).tobytes(), expected.tobytes())
        self.assertTrue(meta["mock_only"])
        self.assertFalse(meta["hardware_overlap_measured"])

    def test_load_v6_package_rejects_legacy_abi_before_payload(self) -> None:
        proto = build_parametric_gemm_onnx(
            m_rows=1, k_cols=24, n_cols=12, hidden_dim=24, seed=102
        )
        cfg = _cfg_for(HWFeature.CORE_BASE)
        compiled = compile_onnx_to_package(proto, hw_config=cfg)
        for bad_abi in (4, 5, 7):
            pkg = bytearray(compiled.pkg_bytes)
            pkg[4:8] = int(bad_abi).to_bytes(4, "little")
            with self.subTest(abi=bad_abi):
                with self.assertRaises(ps.PlanValidationError) as cm:
                    load_v6_package(bytes(pkg), hw_config=cfg)
                self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_ABI))
        sample = _sample_from_graph(compiled.graph_ir)
        q_in = quantize_for_graph(compiled.graph_ir, sample.x_fp32, sample.q_override)
        out, meta = run_mockplan_tier(compiled.pkg_bytes, q_in, cfg)
        self.assertGreater(out.nbytes, 0)
        self.assertEqual(meta["plan_bytes"], len(compiled.pkg_bytes))
        self.assertTrue(meta["mock_only"])


if __name__ == "__main__":
    unittest.main()
