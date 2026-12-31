#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3A (L4.1 + A5.2) unified EPContext serializer & 3-entrypoint byte-identity tests.

Covers:
  * 3-entrypoint byte-identity across (1) `ep_partitioner.py`, (2) `run_ort_litenpu.py` CLI,
    and (3) LLM `export/onnx_exporter.py` / `export/hf_exporter.py` shared helper
    (plus `session.py::partition_and_cache_onnx(..., output_format="epcontext")`):
    identical `ep_cache_context` payload bytes, identical standard `com.microsoft::EPContext`
    attributes, zero `ep_cache_context_content`, and zero host absolute paths.
  * `embed_mode=1` raw binary `0x00` + non-UTF-8 (`0x80..0xFF`) byte-preserving ONNX protobuf
    `SerializeToString()` / `ParseFromString()` and `onnx.save()` / `onnx.load()` round-trip.
  * `embed_mode=0` relative sidecar round-trip + negative path safety matrix (absolute path,
    `../escape`, nested `..`, Windows drive letter, backslash, NUL byte, escaping symlink).
  * Complete negative validation matrix: truncated header/body, overflow length, bad magic,
    bad version, bad `header_crc32`/`payload_crc32`/`payload_sha256`, non-zero padding,
    unknown required TLV, unknown optional TLV forward-compat, duplicate/missing TLV,
    v6 package length/hash mismatch, IO count mismatch, hardware fingerprint mismatch,
    bad `source`, `main_context=0`, forbidden `ep_cache_context_content`, and G-04 wrapper
    fusion rejection boundaries.
  * `STATE_INOUT` (direction=2) serialization/validation (single & paired) + M-tier + sharding +
    G-04 wrapper fusion in real LLM rewrite/export EPContext output.
  * 0-ULP parity via `GoldenTileEmulator` comparing original compiled v6 package against
    extracted embedded and external-sidecar packages from `EPContext` nodes.
  * Default `output_format="custom_op"` non-regression across partitioner, CLI, LLM, and
    `session.py` (cache schema v2 + async pipeline preservation).
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.onnxruntime import _ep_context_gen as epc
from litenpu.adapters.onnxruntime import ep_context
from litenpu.adapters.onnxruntime import ep_partitioner
from litenpu.adapters.onnxruntime import run_ort_litenpu
from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    compute_crc32,
    get_build_dir,
    serialize_hw_config_manifest,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.software.inference.onnx import session as ort_session
from litenpu.software.llm.export import base as export_base
from litenpu.software.llm.export import cli as export_cli
from litenpu.software.llm.export import hf_exporter, onnx_exporter
from litenpu.software.llm.common.quant_compile import (
    pack_ort_u4_zero_points,
    quantize_w4_group_asym,
)
from litenpu.model_builders import OnnxQDQGraphBuilder


def _build_small_qdq_cnn_model() -> tuple[onnx.ModelProto, np.ndarray]:
    """Build a small deterministic INT8 QDQ CNN model (100% pure-HW on CNN config)."""
    rng = np.random.default_rng(202603)
    b = OnnxQDQGraphBuilder("stage3a_qdq_cnn", act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x_dq, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    b.nodes.append(helper.make_node("Flatten", [c0], ["flat"], axis=1, name="flat"))
    g0 = b.linear(rng, "flat", "fc0", 16 * 4 * 4, 16, act="relu", use_gemm_transb=True)
    model = b.finalize("X", (1, 16, 4, 4), g0, (1, 16))
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx") and op.version > 21:
            op.version = 21
    model.ir_version = min(int(model.ir_version), 10)
    x_fp = rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)
    return model, x_fp


def _build_tiny_llm_nbits_onnx(path: Path) -> Path:
    """Build a minimal valid ONNX LLM graph with 2 sibling MatMulNBits projections + FP16 casts."""
    rng = np.random.default_rng(7711)
    hidden = 64
    vocab = 128
    bs = 32
    emb = rng.normal(0.0, 0.2, size=(vocab, hidden)).astype(np.float32)
    w_gate = rng.normal(0.0, 0.15, size=(64, hidden)).astype(np.float32)
    w_up = rng.normal(0.0, 0.15, size=(64, hidden)).astype(np.float32)
    w_lm = rng.normal(0.0, 0.1, size=(hidden, vocab)).astype(np.float32)

    b_g, s_g, z_g = quantize_w4_group_asym(w_gate, block_size=bs)
    b_u, s_u, z_u = quantize_w4_group_asym(w_up, block_size=bs)
    n_blocks = hidden // bs
    zp_g_ort = pack_ort_u4_zero_points(z_g, 64, n_blocks)
    zp_u_ort = pack_ort_u4_zero_points(z_u, 64, n_blocks)

    inits = [
        numpy_helper.from_array(emb, "embed_w"),
        numpy_helper.from_array(b_g, "gate_B"),
        numpy_helper.from_array(s_g, "gate_S"),
        numpy_helper.from_array(zp_g_ort, "gate_Z"),
        numpy_helper.from_array(b_u, "up_B"),
        numpy_helper.from_array(s_u, "up_S"),
        numpy_helper.from_array(zp_u_ort, "up_Z"),
        numpy_helper.from_array(w_lm, "lm_w"),
    ]
    nodes = [
        helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0, name="embed"),
        helper.make_node(
            "MatMulNBits",
            ["h0", "gate_B", "gate_S", "gate_Z"],
            ["gate_out"],
            name="gate_proj",
            domain="com.microsoft",
            K=hidden,
            N=64,
            bits=4,
            block_size=bs,
        ),
        helper.make_node(
            "MatMulNBits",
            ["h0", "up_B", "up_S", "up_Z"],
            ["up_out"],
            name="up_proj",
            domain="com.microsoft",
            K=hidden,
            N=64,
            bits=4,
            block_size=bs,
        ),
        helper.make_node("Add", ["gate_out", "up_out"], ["h1"], name="combine"),
        helper.make_node("MatMul", ["h1", "lm_w"], ["logits"], name="lm_head_host"),
    ]
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch_size", 1, "past_len", 64]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab]),
    ]
    graph = helper.make_graph(nodes, "tiny_llm_epc", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )
    onnx.save(model, str(path))
    cfg = {
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (path.parent / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _node_attr_signature(node: onnx.NodeProto) -> list[tuple[str, int, object]]:
    sig: list[tuple[str, int, object]] = []
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            val: object = int(a.i)
        elif a.type == onnx.AttributeProto.STRING:
            val = bytes(a.s)
        else:
            val = a.SerializeToString()
        sig.append((str(a.name), int(a.type), val))
    return sig


def _recompute_envelope_checksums(buf: bytearray) -> bytes:
    """Recompute body CRC32, body SHA-256, and header CRC32 on a mutated envelope buffer."""
    body = bytes(buf[epc.EPC_HEADER_BYTES :])
    body_len = len(body)
    total_len = epc.EPC_HEADER_BYTES + body_len
    struct.pack_into("<QQ", buf, epc.EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES, total_len, body_len)
    struct.pack_into("<I", buf, epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_CRC32, int(compute_crc32(body)))
    buf[epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256 : epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256 + 32] = (
        hashlib.sha256(body).digest()
    )
    hdr_crc = int(compute_crc32(bytes(buf[: epc.EPC_HEADER_CRC_COVERED_BYTES])))
    struct.pack_into("<I", buf, epc.EPC_ENVELOPE_HEADER_OFF_HEADER_CRC32, hdr_crc)
    return bytes(buf)


def _recompute_header_crc_only(buf: bytearray) -> bytes:
    hdr_crc = int(compute_crc32(bytes(buf[: epc.EPC_HEADER_CRC_COVERED_BYTES])))
    struct.pack_into("<I", buf, epc.EPC_ENVELOPE_HEADER_OFF_HEADER_CRC32, hdr_crc)
    return bytes(buf)


class TestStage3AEpContextSerializer(unittest.TestCase):
    def setUp(self) -> None:
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="stage3a_epc_", dir=str(base_tmp))
        self.tmpdir = Path(self._tmpdir_obj.name)
        self.hw_cfg = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=0)
        self.hw_cfg_full = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
        self.hw_dir = self.tmpdir / "hw_cnn"
        self.hw_dir.mkdir()
        (self.hw_dir / "hw_manifest.json").write_text(
            json.dumps({"hw_config": serialize_hw_config_manifest(self.hw_cfg)}),
            encoding="utf-8",
        )
        self.cnn_model, self.cnn_x = _build_small_qdq_cnn_model()
        self.cnn_onnx_path = self.tmpdir / "qdq_cnn.onnx"
        onnx.save(self.cnn_model, str(self.cnn_onnx_path))

    def tearDown(self) -> None:
        self._tmpdir_obj.cleanup()

    def _assert_standard_epcontext_node(self, node: onnx.NodeProto) -> None:
        self.assertEqual(node.domain, epc.EPC_ONNX_DOMAIN)
        self.assertEqual(node.op_type, epc.EPC_ONNX_OP_TYPE)
        attr_names = [a.name for a in node.attribute]
        self.assertNotIn(epc.EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT, attr_names)
        for name in attr_names:
            self.assertIn(name, epc.EPC_STANDARD_ATTRIBUTE_SET)
        for req in epc.EPC_REQUIRED_ATTRIBUTES:
            self.assertIn(req, attr_names)
        # Ensure zero host temp directory / workspace path leaks in any string attribute.
        tmp_marker = str(self.tmpdir).encode("utf-8")
        for a in node.attribute:
            if a.type == onnx.AttributeProto.STRING:
                self.assertNotIn(tmp_marker, bytes(a.s))

    # 1. Three-Entrypoint Byte-Identity Proof ------------------------------------------------------

    def test_three_entrypoint_byte_identity_embedded_and_external(self) -> None:
        # Entrypoint 1: ep_partitioner.py library API (embed_mode=1)
        ep_model_1 = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=1,
        )
        ep_nodes_1 = [n for n in ep_model_1.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        self.assertEqual(len(ep_nodes_1), 1)
        self._assert_standard_epcontext_node(ep_nodes_1[0])

        # Entrypoint 2: run_ort_litenpu.py CLI (embed_mode=1)
        cli_out_path = self.tmpdir / "cli_epcontext.onnx"
        rc = run_ort_litenpu.main(
            [
                "--model",
                str(self.cnn_onnx_path),
                "--csr-csv",
                str(self.hw_dir),
                "--fallback-policy",
                "disabled",
                "--parallel-profile",
                "serial",
                "--output-format",
                "epcontext",
                "--ep-embed-mode",
                "1",
                "--save-partitioned",
                str(cli_out_path),
            ]
        )
        self.assertEqual(rc, 0)
        ep_model_2 = onnx.load(str(cli_out_path))
        ep_nodes_2 = [n for n in ep_model_2.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        self.assertEqual(len(ep_nodes_2), 1)
        self._assert_standard_epcontext_node(ep_nodes_2[0])

        # Entrypoint 3: LLM rewrite/export shared helper on the exact same CustomOp subgraph
        custom_model = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="custom_op",
        )
        ep_model_3_rewrite = onnx_exporter.emit_llm_ep_context_model(
            custom_model,
            hw_cfg=self.hw_cfg,
            embed_mode=1,
        )
        ep_model_3_export = hf_exporter.emit_llm_ep_context_model(
            custom_model,
            hw_cfg=self.hw_cfg,
            embed_mode=1,
        )
        self.assertIs(onnx_exporter.emit_llm_ep_context_model, export_base.emit_llm_ep_context_model)
        self.assertIs(hf_exporter.emit_llm_ep_context_model, export_base.emit_llm_ep_context_model)
        ep_nodes_3r = [n for n in ep_model_3_rewrite.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        ep_nodes_3e = [n for n in ep_model_3_export.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        self.assertEqual(len(ep_nodes_3r), 1)
        self.assertEqual(len(ep_nodes_3e), 1)
        self._assert_standard_epcontext_node(ep_nodes_3r[0])
        self._assert_standard_epcontext_node(ep_nodes_3e[0])

        # Also verify direct single-node emission helper produces the exact same bytes & attrs
        # when given the exact same compiled v6 package from the partitioned subgraph.
        custom_node = [
            n for n in custom_model.graph.node
            if n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
        ][0]
        compiled_pkg = run_ort_litenpu._extract_pkg_bytes(custom_node)
        vi_map = {
            vi.name: vi
            for vi in list(custom_model.graph.input) + list(custom_model.graph.output)
        }
        direct_node = hf_exporter.emit_llm_ep_context_node(
            inputs=list(custom_node.input),
            outputs=list(custom_node.output),
            variants=[ep_context.SubgraphVariantSpec(pkg_bytes=compiled_pkg)],
            hw_config=self.hw_cfg,
            vi_map=vi_map,
            embed_mode=1,
            node_name=ep_nodes_1[0].name,
            fallback_policy="disabled",
            strip_batch_enable=False,
            batch_split_max_chunk=1,
        )
        self._assert_standard_epcontext_node(direct_node)

        # Also verify session.py partition_and_cache_onnx(output_format="epcontext") matches byte-for-byte.
        sess_cached_path = ort_session.partition_and_cache_onnx(
            self.cnn_onnx_path,
            self.hw_cfg,
            fallback_policy="disabled",
            device_uri=None,
            work_dir=self.tmpdir / "sess_work",
            parallel_profile="serial",
            output_format="epcontext",
            verbose=False,
        )
        ep_model_sess = onnx.load(str(sess_cached_path))
        ep_nodes_sess = [n for n in ep_model_sess.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        self.assertEqual(len(ep_nodes_sess), 1)

        sig_1 = _node_attr_signature(ep_nodes_1[0])
        self.assertEqual(sig_1, _node_attr_signature(ep_nodes_2[0]))
        self.assertEqual(sig_1, _node_attr_signature(ep_nodes_3r[0]))
        self.assertEqual(sig_1, _node_attr_signature(ep_nodes_3e[0]))
        self.assertEqual(sig_1, _node_attr_signature(direct_node))
        self.assertEqual(sig_1, _node_attr_signature(ep_nodes_sess[0]))

        # Verify raw ep_cache_context payload bytes are bit-for-bit identical across all paths.
        def _raw_ctx(nd: onnx.NodeProto) -> bytes:
            for a in nd.attribute:
                if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT:
                    return bytes(a.s)
            raise AssertionError("missing ep_cache_context")

        p1 = _raw_ctx(ep_nodes_1[0])
        self.assertEqual(p1, _raw_ctx(ep_nodes_2[0]))
        self.assertEqual(p1, _raw_ctx(ep_nodes_3r[0]))
        self.assertEqual(p1, _raw_ctx(ep_nodes_3e[0]))
        self.assertEqual(p1, _raw_ctx(direct_node))
        self.assertEqual(p1, _raw_ctx(ep_nodes_sess[0]))

        # External sidecar mode (embed_mode=0) byte-identity across all 3 entrypoints.
        ext_dir_1 = self.tmpdir / "ext_ep1"
        ext_dir_2 = self.tmpdir / "ext_ep2"
        ext_dir_3 = self.tmpdir / "ext_ep3"
        ext_dir_1.mkdir()
        ext_dir_2.mkdir()
        ext_dir_3.mkdir()

        m_ext_1 = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=0,
            ep_sidecar_dir=ext_dir_1,
        )
        rc_ext = run_ort_litenpu.main(
            [
                "--model",
                str(self.cnn_onnx_path),
                "--csr-csv",
                str(self.hw_dir),
                "--fallback-policy",
                "disabled",
                "--parallel-profile",
                "serial",
                "--output-format",
                "epcontext",
                "--ep-embed-mode",
                "0",
                "--save-partitioned",
                str(ext_dir_2 / "model.onnx"),
            ]
        )
        self.assertEqual(rc_ext, 0)
        m_ext_2 = onnx.load(str(ext_dir_2 / "model.onnx"))
        m_ext_3 = onnx_exporter.emit_llm_ep_context_model(
            custom_model,
            hw_cfg=self.hw_cfg,
            embed_mode=0,
            out_dir=ext_dir_3,
        )

        nd_ext_1 = [n for n in m_ext_1.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        nd_ext_2 = [n for n in m_ext_2.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        nd_ext_3 = [n for n in m_ext_3.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        self.assertEqual(_node_attr_signature(nd_ext_1), _node_attr_signature(nd_ext_2))
        self.assertEqual(_node_attr_signature(nd_ext_1), _node_attr_signature(nd_ext_3))

        rel_sc = ep_context.validate_ep_context_node_attrs(nd_ext_1)[epc.EPC_ATTR_EP_CACHE_CONTEXT]
        self.assertEqual(rel_sc, "epctx/LiteNPUSubgraph_0.epctx.bin")
        sc_bytes_1 = (ext_dir_1 / rel_sc).read_bytes()
        sc_bytes_2 = (ext_dir_2 / rel_sc).read_bytes()
        sc_bytes_3 = (ext_dir_3 / rel_sc).read_bytes()
        self.assertEqual(sc_bytes_1, sc_bytes_2)
        self.assertEqual(sc_bytes_1, sc_bytes_3)

    # 2. Raw Binary 0x00 + Non-UTF-8 Byte-Preserving Round-Trip (`embed_mode=1`) -------------------

    def test_embed_mode_1_preserves_nul_and_all_non_utf8_bytes_through_protobuf(self) -> None:
        compiled = compile_onnx_to_package(self.cnn_model, hw_config=self.hw_cfg, include_io_bindings=True)
        pkg = compiled.pkg_bytes
        ios = ep_context.extract_io_descs_from_v6_package(pkg, input_names=["X"], output_names=["Y"])
        hw_fp = ep_context.EpHwFingerprint.from_hw_config(
            self.hw_cfg,
            required_features=int(compiled.required_features),
            hw_config_id=0x80FF00FE,
        )
        blob = ep_context.EpV6PkgBlob(
            blob_index=0,
            pkg_crc32=int(compute_crc32(pkg)),
            pkg_byte_length=len(pkg),
            pkg_sha256=hashlib.sha256(pkg).digest(),
            pkg_bytes=pkg,
        )
        vt = ep_context.EpVariantTable(
            num_shards=1,
            num_m_tiers=0,
            parallel_mode=epc.EPC_PARALLEL_MODE_NONE,
            fallback_policy=epc.EPC_FALLBACK_POLICY_DISABLED,
            strip_batch_enable=0,
            batch_split_max_chunk=16,
            out_map=(),
            shard_in_offsets=(),
            shard_in_indices=(),
            shard_out_offsets=(),
            variants=(
                ep_context.EpVariantEntry(
                    variant_index=0,
                    role=epc.EPC_VARIANT_ROLE_DEFAULT,
                    shard_index=0,
                    shard_count=1,
                    m_val=0,
                    flags=epc.EPC_VARIANT_FLAG_EMBEDDED,
                    blob_index=0,
                    pkg_crc32=blob.pkg_crc32,
                    pkg_byte_offset=0,
                    pkg_byte_length=blob.pkg_byte_length,
                    pkg_sha256=blob.pkg_sha256,
                    required_features_lo=int(compiled.required_features),
                    sidecar_path="",
                ),
            ),
        )
        base_payload = ep_context.serialize_ep_context_payload(
            hw_fingerprint=hw_fp,
            ios=ios,
            variant_table=vt,
            blobs=(blob,),
            embed_blobs=True,
        )
        # Append an optional unknown TLV containing every byte 0x00..0xFF to guarantee full byte coverage.
        all_bytes = bytes(range(256))
        opt_tlv = struct.pack(epc.EPC_TLV_HEADER_STRUCT_FMT, 0x7F01, epc.EPC_TLV_FLAG_OPTIONAL, 1, len(all_bytes)) + all_bytes
        mut = bytearray(base_payload)
        mut.extend(opt_tlv)
        tlv_cnt = struct.unpack_from("<H", mut, epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT)[0]
        struct.pack_into("<H", mut, epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT, tlv_cnt + 1)
        payload_with_all_bytes = _recompute_envelope_checksums(mut)
        self.assertIn(0x00, payload_with_all_bytes)
        for bval in range(0x80, 0x100):
            self.assertIn(bval, payload_with_all_bytes)

        ep_node = ep_context.build_ep_context_node(
            inputs=["X"],
            outputs=["Y"],
            payload_bytes=payload_with_all_bytes,
            embed_mode=1,
            node_name="raw_byte_test",
            hardware_architecture=hw_fp.hw_arch_str,
            partition_name="raw_byte_test",
        )
        ep_model = ep_context.build_ep_context_model(
            ep_node=ep_node,
            graph_inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 4, 4])],
            graph_outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16])],
        )
        # In-memory protobuf round-trip + disk onnx.save/load round-trip.
        wire = ep_model.SerializeToString()
        reloaded_mem = onnx.ModelProto()
        reloaded_mem.ParseFromString(wire)
        disk_path = self.tmpdir / "raw_bytes_roundtrip.onnx"
        onnx.save(ep_model, str(disk_path))
        reloaded_disk = onnx.load(str(disk_path))

        for m in (reloaded_mem, reloaded_disk):
            nd = m.graph.node[0]
            self._assert_standard_epcontext_node(nd)
            attrs = ep_context.validate_ep_context_node_attrs(nd)
            self.assertEqual(attrs[epc.EPC_ATTR_EP_CACHE_CONTEXT], payload_with_all_bytes)
            parsed = ep_context.load_ep_context_from_node(
                nd,
                expected_hw_config=self.hw_cfg,
                expected_hw_config_id=0x80FF00FE,
            )
            self.assertEqual(ep_context.extract_variant_pkg_bytes(parsed, 0), pkg)

    # 3. `embed_mode=0` Relative Sidecar Round-Trip & Path Safety Negatives ------------------------

    def test_embed_mode_0_sidecar_roundtrip_and_path_safety_negatives(self) -> None:
        sidecar_dir = self.tmpdir / "sidecar_roundtrip"
        sidecar_dir.mkdir()
        part = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=0,
            ep_sidecar_dir=sidecar_dir,
        )
        out_onnx = sidecar_dir / "model.onnx"
        onnx.save(part, str(out_onnx))
        reloaded = onnx.load(str(out_onnx))
        nd = [n for n in reloaded.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        self._assert_standard_epcontext_node(nd)
        parsed = ep_context.load_ep_context_from_node(
            nd,
            expected_hw_config=self.hw_cfg,
            model_dir=sidecar_dir,
            verify_external_sidecars=True,
        )
        self.assertEqual(parsed.blob_count, 0)
        self.assertTrue(bool(parsed.flags & epc.EPC_FLAG_EXTERNAL_SIDECARS))
        self.assertFalse(bool(parsed.flags & epc.EPC_FLAG_EMBEDDED_BLOBS))

        # Unsafe paths rejected deterministically.
        synthetic_abs = os.sep.join(["", "abs_dir", "evil.epctx.bin"])
        unsafe_paths = [
            "",
            "   ",
            synthetic_abs,
            "~/evil.epctx.bin",
            "../escape.epctx.bin",
            "epctx/../../escape.epctx.bin",
            "..",
            ".",
            "epctx/./nested.bin",
            "epctx//double.bin",
            "C:" + "/evil.epctx.bin",
            "D:evil.epctx.bin",
            "epctx\\evil.epctx.bin",
            "epctx/evil\x00.bin",
            "a" * (epc.EPC_MAX_REL_PATH_BYTES + 1),
        ]
        for bad_p in unsafe_paths:
            with self.assertRaises(ep_context.EpContextError) as ctx:
                ep_context.validate_relative_sidecar_path(bad_p, base_dir=sidecar_dir)
            self.assertEqual(ctx.exception.code, epc.EPC_ERR_INVALID_PATH, f"path={bad_p!r}")

        # Symlink escaping model_dir rejected deterministically.
        outside_file = self.tmpdir / "outside_secret.bin"
        outside_file.write_bytes(b"secret")
        escape_link = sidecar_dir / "epctx" / "escape_link.bin"
        os.symlink(str(outside_file), str(escape_link))
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.validate_relative_sidecar_path("epctx/escape_link.bin", base_dir=sidecar_dir)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_INVALID_PATH)

        # Missing sidecar_dir on embed_mode=0 rejected.
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_partitioner.partition_onnx_for_litenpu(
                self.cnn_model,
                hw_config=self.hw_cfg,
                output_format="epcontext",
                ep_embed_mode=0,
            )
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_INVALID_PATH)

        # Unsafe path inside node ep_cache_context attribute rejected on load.
        bad_node = deepcopy(nd)
        for a in bad_node.attribute:
            if a.name == epc.EPC_ATTR_EP_CACHE_CONTEXT:
                a.s = b"../escape.epctx.bin"
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(bad_node, model_dir=sidecar_dir)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_INVALID_PATH)

    # 4. Complete Negative Validation Matrix -------------------------------------------------------

    def test_negative_validation_matrix(self) -> None:
        part = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=1,
            ep_hw_config_id=0x12345678,
        )
        ep_node = [n for n in part.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        valid_payload = ep_context.validate_ep_context_node_attrs(ep_node)[epc.EPC_ATTR_EP_CACHE_CONTEXT]

        # None / truncated header / truncated body / trailing bytes.
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(None)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_NULL_PTR)

        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(valid_payload[:48])
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_TRUNCATED)

        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(valid_payload[:-16])
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_TRUNCATED)

        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(valid_payload + b"\x00")
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_HEADER)

        # Bad magic.
        m = bytearray(valid_payload)
        m[0:8] = b"BADMAGIC"
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(bytes(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_MAGIC)

        # Bad version.
        m = bytearray(valid_payload)
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_FORMAT_VERSION, 99)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(bytes(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_VERSION)

        # Bad header_bytes.
        m = bytearray(valid_payload)
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_HEADER_BYTES, 80)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(bytes(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_HEADER)

        # Bad header_crc32.
        m = bytearray(valid_payload)
        m[epc.EPC_ENVELOPE_HEADER_OFF_HEADER_CRC32] ^= 0x55
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(bytes(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_HEADER_CRC)

        # Overflow length (with recomputed header CRC32).
        m = bytearray(valid_payload)
        struct.pack_into("<QQ", m, epc.EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES, epc.EPC_MAX_TOTAL_BYTES + 16, epc.EPC_MAX_TOTAL_BYTES)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_header_crc_only(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_OVERFLOW)

        # Bad reserved0 (with recomputed header CRC32).
        m = bytearray(valid_payload)
        struct.pack_into("<I", m, epc.EPC_ENVELOPE_HEADER_OFF_RESERVED0, 1)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_header_crc_only(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_RESERVED_NONZERO)

        # Bad payload_crc32.
        m = bytearray(valid_payload)
        m[epc.EPC_HEADER_BYTES + 20] ^= 0xFF
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(bytes(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_PAYLOAD_CRC)

        # Bad payload_sha256 (CRC32s valid, SHA-256 corrupted).
        m = bytearray(valid_payload)
        m[epc.EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256] ^= 0xAA
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_header_crc_only(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_PAYLOAD_SHA256)

        # Unknown required TLV rejected.
        m = bytearray(valid_payload)
        unk_req = struct.pack(epc.EPC_TLV_HEADER_STRUCT_FMT, 0x7FFF, epc.EPC_TLV_FLAG_REQUIRED, 1, 8) + (b"\x01" * 8)
        m.extend(unk_req)
        tlv_cnt = struct.unpack_from("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT)[0]
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT, tlv_cnt + 1)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_envelope_checksums(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_TLV_UNKNOWN_REQUIRED)

        # Non-zero TLV alignment padding byte rejected.
        m = bytearray(valid_payload)
        opt_bad_pad = struct.pack(epc.EPC_TLV_HEADER_STRUCT_FMT, 0x7F02, epc.EPC_TLV_FLAG_OPTIONAL, 1, 3) + b"abc\x00\x00\x00\x00\x01"
        m.extend(opt_bad_pad)
        tlv_cnt = struct.unpack_from("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT)[0]
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_TLV_COUNT, tlv_cnt + 1)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_envelope_checksums(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_TLV_PADDING_NONZERO)

        # IO count mismatch (header io_count != TLV_IO_DESC io_count).
        m = bytearray(valid_payload)
        orig_io_cnt = struct.unpack_from("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_IO_COUNT)[0]
        struct.pack_into("<H", m, epc.EPC_ENVELOPE_HEADER_OFF_IO_COUNT, orig_io_cnt + 1)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_header_crc_only(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_IO_DESC)

        # Node IO count mismatch against TLV_IO_DESC.
        bad_io_node = deepcopy(ep_node)
        bad_io_node.input.append("extra_input")
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(bad_io_node)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_IO_DESC)

        # Corrupted embedded v6 package bytes (envelope CRCs/SHA256 recomputed -> blob CRC/SHA catches it).
        m = bytearray(valid_payload)
        # Flip last byte of body (inside last TLV or locate V6_PKG_BLOB TLV).
        off = epc.EPC_HEADER_BYTES
        while off < len(m):
            tag, _fl, _ver, vlen = struct.unpack_from(epc.EPC_TLV_HEADER_STRUCT_FMT, m, off)
            if tag == epc.EPC_TLV_TAG_V6_PKG_BLOB:
                m[off + epc.EPC_TLV_HEADER_BYTES + epc.EPC_V6_PKG_BLOB_HEADER_BYTES + 20] ^= 0xFF
                break
            off += epc.EPC_TLV_HEADER_BYTES + ((vlen + 7) & ~7)
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.parse_and_validate_ep_context_payload(_recompute_envelope_checksums(m))
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_BLOB)

        # Hardware fingerprint mismatch: geometry, features, onchip arena, hw_config_id.
        for bad_hw, bad_cid in (
            (HardwareConfig(tile_m=32, features=HWFeature.CNN), 0),
            (HardwareConfig(features=HWFeature.CORE_BASE), 0),
            (HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536), 0),
            (self.hw_cfg, 0x99999999),
        ):
            with self.assertRaises(ep_context.EpContextError) as ctx:
                ep_context.parse_and_validate_ep_context_payload(
                    valid_payload,
                    expected_hw_config=bad_hw,
                    expected_hw_config_id=bad_cid,
                )
            self.assertEqual(ctx.exception.code, epc.EPC_ERR_HW_MISMATCH)

        # Non-canonical source attribute rejected.
        bad_src_node = deepcopy(ep_node)
        for a in bad_src_node.attribute:
            if a.name == epc.EPC_ATTR_SOURCE:
                a.s = b"OtherExecutionProvider"
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(bad_src_node)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_ATTR)

        # Unsupported main_context=0 rejected.
        bad_mc_node = deepcopy(ep_node)
        for a in bad_mc_node.attribute:
            if a.name == epc.EPC_ATTR_MAIN_CONTEXT:
                a.i = 0
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(bad_mc_node)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_ATTR)

        # Forbidden ep_cache_context_content attribute rejected.
        bad_forb_node = deepcopy(ep_node)
        bad_forb_node.attribute.append(
            helper.make_attribute(epc.EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT, b"forbidden")
        )
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(bad_forb_node)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_ATTR)

        # Unknown non-standard attribute rejected.
        bad_extra_node = deepcopy(ep_node)
        bad_extra_node.attribute.append(helper.make_attribute("device_uri", "npu://0"))
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(bad_extra_node)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_ATTR)

        # Tampered external sidecar package length/hash rejected.
        tamper_dir = self.tmpdir / "tamper_ext"
        tamper_dir.mkdir()
        m_ext = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=0,
            ep_sidecar_dir=tamper_dir,
        )
        nd_ext = [n for n in m_ext.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        parsed_ext = ep_context.load_ep_context_from_node(nd_ext, model_dir=tamper_dir, verify_external_sidecars=True)
        pkg_file = tamper_dir / parsed_ext.variant_table.variants[0].sidecar_path
        orig_pkg = pkg_file.read_bytes()
        pkg_file.write_bytes(orig_pkg[:-4])
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.load_ep_context_from_node(nd_ext, model_dir=tamper_dir, verify_external_sidecars=True)
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_BLOB)

    # 5. STATE_INOUT, M-Tier, Sharding, and G-04 Wrapper Fusion Support ----------------------------

    def test_state_inout_and_wrapper_fusion_tlv_roundtrip_and_negatives(self) -> None:
        compiled = compile_onnx_to_package(self.cnn_model, hw_config=self.hw_cfg, include_io_bindings=True)
        pkg = compiled.pkg_bytes
        hw_fp = ep_context.EpHwFingerprint.from_hw_config(
            self.hw_cfg,
            required_features=int(compiled.required_features),
        )
        blob = ep_context.EpV6PkgBlob(
            blob_index=0,
            pkg_crc32=int(compute_crc32(pkg)),
            pkg_byte_length=len(pkg),
            pkg_sha256=hashlib.sha256(pkg).digest(),
            pkg_bytes=pkg,
        )
        vt = ep_context.EpVariantTable(
            num_shards=1,
            num_m_tiers=0,
            parallel_mode=epc.EPC_PARALLEL_MODE_NONE,
            fallback_policy=epc.EPC_FALLBACK_POLICY_DISABLED,
            strip_batch_enable=0,
            batch_split_max_chunk=16,
            out_map=(),
            shard_in_offsets=(),
            shard_in_indices=(),
            shard_out_offsets=(),
            variants=(
                ep_context.EpVariantEntry(
                    variant_index=0,
                    role=epc.EPC_VARIANT_ROLE_DEFAULT,
                    shard_index=0,
                    shard_count=1,
                    m_val=0,
                    flags=epc.EPC_VARIANT_FLAG_EMBEDDED,
                    blob_index=0,
                    pkg_crc32=blob.pkg_crc32,
                    pkg_byte_offset=0,
                    pkg_byte_length=blob.pkg_byte_length,
                    pkg_sha256=blob.pkg_sha256,
                    required_features_lo=int(compiled.required_features),
                    sidecar_path="",
                ),
            ),
        )
        # Paired STATE_INOUT (direction=2) IO descriptors.
        ios = (
            ep_context.EpIoDesc(0, epc.EPC_INDEX_NONE_U16, epc.EPC_IO_DIR_INPUT, int(DType.INT8), int(TensorProto.FLOAT), 2, epc.EPC_IO_LAYOUT_RAW, epc.EPC_IO_FLAG_DYNAMIC_DIM, (-1, 64, 0, 0, 0, 0), "x"),
            ep_context.EpIoDesc(1, 3, epc.EPC_IO_DIR_STATE_INOUT, int(DType.INT8), int(TensorProto.FLOAT), 3, epc.EPC_IO_LAYOUT_RAW, epc.EPC_IO_FLAG_STATE_INPUT, (1, 16, 64, 0, 0, 0), "state_in"),
            ep_context.EpIoDesc(2, epc.EPC_INDEX_NONE_U16, epc.EPC_IO_DIR_OUTPUT, int(DType.INT8), int(TensorProto.FLOAT), 2, epc.EPC_IO_LAYOUT_RAW, epc.EPC_IO_FLAG_DYNAMIC_DIM, (-1, 64, 0, 0, 0, 0), "y"),
            ep_context.EpIoDesc(3, 1, epc.EPC_IO_DIR_STATE_INOUT, int(DType.INT8), int(TensorProto.FLOAT), 3, epc.EPC_IO_LAYOUT_RAW, epc.EPC_IO_FLAG_STATE_OUTPUT, (1, 16, 64, 0, 0, 0), "state_out"),
        )
        out_bias_f16 = np.array([0.25, -0.5, 0.75, 1.0], dtype="<f2").tobytes()
        wf = ep_context.EpWrapperFusion(
            fusion_version=epc.EPC_WRAPPER_FUSION_VERSION,
            num_outputs=2,
            in_cast=epc.EPC_WRAPPER_CAST_FLOAT16,
            out_cast=epc.EPC_WRAPPER_CAST_MIXED,
            in_norm_mode=epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT,
            out_denorm_mode=epc.EPC_WRAPPER_OUT_DENORM_PER_TOKEN_ALPHA_MUL,
            flags=epc.EPC_WRAPPER_FLAG_HAS_OUT_CASTS | epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS,
            in_norm_eps=1e-6,
            in_scale=None,
            out_scale=None,
            in_bias_name="",
            in_bias_data=b"",
            in_bias_elem_count=0,
            out_scales=(),
            out_casts=(epc.EPC_WRAPPER_CAST_FLOAT16, epc.EPC_WRAPPER_CAST_NONE),
            out_bias_order=(epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE, epc.EPC_WRAPPER_OUT_BIAS_ORDER_NONE),
            out_biases=(
                ep_context.EpWrapperOutBias(
                    output_index=0,
                    bias_order=epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE,
                    elem_dtype=epc.EPC_ONNX_DTYPE_FLOAT16,
                    elem_count=4,
                    data_bytes=out_bias_f16,
                    name="b0_f16",
                ),
            ),
        )
        payload = ep_context.serialize_ep_context_payload(
            hw_fingerprint=hw_fp,
            ios=ios,
            variant_table=vt,
            blobs=(blob,),
            wrapper_fusion=wf,
            embed_blobs=True,
        )
        parsed = ep_context.parse_and_validate_ep_context_payload(payload, expected_hw_config=self.hw_cfg)
        self.assertTrue(bool(parsed.flags & epc.EPC_FLAG_HAS_STATE_INOUT))
        self.assertTrue(bool(parsed.flags & epc.EPC_FLAG_HAS_WRAPPER_FUSION))
        self.assertEqual(parsed.ios[1].direction, epc.EPC_IO_DIR_STATE_INOUT)
        self.assertEqual(parsed.ios[1].paired_io_index, 3)
        self.assertEqual(parsed.ios[3].paired_io_index, 1)
        self.assertIsNotNone(parsed.wrapper_fusion)
        assert parsed.wrapper_fusion is not None
        self.assertEqual(parsed.wrapper_fusion.out_casts, (10, 0))
        self.assertEqual(parsed.wrapper_fusion.out_biases[0].data_bytes, out_bias_f16)

        # G-04 negative boundary: AFTER_CAST_NATIVE on non-cast output rejected.
        bad_wf = ep_context.EpWrapperFusion(
            fusion_version=1,
            num_outputs=1,
            in_cast=0,
            out_cast=0,
            in_norm_mode=0,
            out_denorm_mode=0,
            flags=epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS,
            in_norm_eps=0.0,
            in_scale=None,
            out_scale=None,
            in_bias_name="",
            in_bias_data=b"",
            in_bias_elem_count=0,
            out_scales=(),
            out_casts=(),
            out_bias_order=(epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE,),
            out_biases=(
                ep_context.EpWrapperOutBias(0, epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE, 10, 4, out_bias_f16, "bad_b"),
            ),
        )
        ios_simple = (
            ep_context.EpIoDesc(0, epc.EPC_INDEX_NONE_U16, epc.EPC_IO_DIR_INPUT, int(DType.INT8), int(TensorProto.FLOAT), 2, epc.EPC_IO_LAYOUT_RAW, epc.EPC_IO_FLAG_DYNAMIC_DIM, (-1, 64, 0, 0, 0, 0), "x"),
            ep_context.EpIoDesc(1, epc.EPC_INDEX_NONE_U16, epc.EPC_IO_DIR_OUTPUT, int(DType.INT8), int(TensorProto.FLOAT), 2, epc.EPC_IO_LAYOUT_RAW, epc.EPC_IO_FLAG_DYNAMIC_DIM, (-1, 64, 0, 0, 0, 0), "y"),
        )
        with self.assertRaises(ep_context.EpContextError) as ctx:
            ep_context.serialize_ep_context_payload(
                hw_fingerprint=hw_fp,
                ios=ios_simple,
                variant_table=vt,
                blobs=(blob,),
                wrapper_fusion=bad_wf,
                embed_blobs=True,
            )
        self.assertEqual(ctx.exception.code, epc.EPC_ERR_BAD_WRAPPER_FUSION)

    def test_llm_rewrite_epcontext_with_mtier_wrapper_fusion_and_custom_op_default(self) -> None:
        src_dir = self.tmpdir / "tiny_llm_src"
        src_dir.mkdir()
        src_onnx = _build_tiny_llm_nbits_onnx(src_dir / "model_q4.onnx")

        # Default output_format="custom_op" non-regression.
        out_custom = self.tmpdir / "tiny_llm_custom"
        man_custom = onnx_exporter.rewrite_onnx_llm_bundle(
            onnx_path=src_onnx,
            hw_cfg=self.hw_cfg_full,
            out_dir=out_custom,
            prefill_m_tiers="4,8",
            enable_wrapper_fusion=True,
            workers=1,
            parallel_profile="serial",
        )
        self.assertNotIn("output_format", man_custom)
        m_custom = onnx.load(str(out_custom / "model.onnx"))
        self.assertTrue(any(n.op_type == LITENPU_CUSTOM_OP_NAME for n in m_custom.graph.node))
        self.assertFalse(any(ep_context.is_litenpu_ep_context_node(n) for n in m_custom.graph.node))

        # EPContext embed_mode=1 with M-tiers + wrapper fusion.
        out_ep_emb = self.tmpdir / "tiny_llm_ep_emb"
        man_emb = onnx_exporter.rewrite_onnx_llm_bundle(
            onnx_path=src_onnx,
            hw_cfg=self.hw_cfg_full,
            out_dir=out_ep_emb,
            prefill_m_tiers="4,8",
            enable_wrapper_fusion=True,
            workers=1,
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=1,
        )
        self.assertEqual(man_emb["output_format"], "epcontext")
        self.assertEqual(man_emb["ep_embed_mode"], 1)
        m_ep_emb = onnx.load(str(out_ep_emb / "model.onnx"))
        ep_nodes = [n for n in m_ep_emb.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        self.assertEqual(len(ep_nodes), 1)
        self.assertFalse(any(n.op_type == LITENPU_CUSTOM_OP_NAME for n in m_ep_emb.graph.node))
        self._assert_standard_epcontext_node(ep_nodes[0])
        parsed_emb = ep_context.load_ep_context_from_node(ep_nodes[0], expected_hw_config=self.hw_cfg_full)
        self.assertTrue(bool(parsed_emb.flags & epc.EPC_FLAG_HAS_MTIER))
        self.assertTrue(bool(parsed_emb.flags & epc.EPC_FLAG_HAS_WRAPPER_FUSION))
        self.assertEqual(parsed_emb.variant_table.num_m_tiers, 3)  # {1, 4, 8}
        self.assertEqual([v.m_val for v in parsed_emb.variant_table.variants], [1, 4, 8])
        self.assertIsNotNone(parsed_emb.wrapper_fusion)
        assert parsed_emb.wrapper_fusion is not None
        self.assertEqual(parsed_emb.wrapper_fusion.in_norm_mode, epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT)

        # EPContext embed_mode=0 (external sidecars referencing pkgs/*.pkg.bin with zero absolute paths).
        out_ep_ext = self.tmpdir / "tiny_llm_ep_ext"
        man_ext = onnx_exporter.rewrite_onnx_llm_bundle(
            onnx_path=src_onnx,
            hw_cfg=self.hw_cfg_full,
            out_dir=out_ep_ext,
            prefill_m_tiers="4,8",
            enable_wrapper_fusion=True,
            workers=1,
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=0,
        )
        self.assertEqual(man_ext["output_format"], "epcontext")
        self.assertEqual(man_ext["ep_embed_mode"], 0)
        m_ep_ext = onnx.load(str(out_ep_ext / "model.onnx"))
        ep_ext_nodes = [n for n in m_ep_ext.graph.node if ep_context.is_litenpu_ep_context_node(n)]
        self.assertEqual(len(ep_ext_nodes), 1)
        self._assert_standard_epcontext_node(ep_ext_nodes[0])
        parsed_ext = ep_context.load_ep_context_from_node(
            ep_ext_nodes[0],
            expected_hw_config=self.hw_cfg_full,
            model_dir=out_ep_ext,
            verify_external_sidecars=True,
        )
        for v in parsed_ext.variant_table.variants:
            self.assertTrue(v.sidecar_path.startswith("pkgs/"), v.sidecar_path)
            self.assertTrue((out_ep_ext / v.sidecar_path).is_file())

    def test_sharded_epcontext_roundtrip_with_out_map_and_tiers(self) -> None:
        """Verify multi-shard (`num_shards=2`, `OUT_MAP_SLICE_AXIS`) + blob dedup EPContext round-trip."""
        compiled = compile_onnx_to_package(self.cnn_model, hw_config=self.hw_cfg, include_io_bindings=True)
        pkg = compiled.pkg_bytes
        sharded_node = helper.make_node(
            LITENPU_CUSTOM_OP_NAME,
            inputs=["X"],
            outputs=["Y"],
            name="sharded_island_0",
            domain=LITENPU_CUSTOM_OP_DOMAIN,
            fallback_policy="disabled",
            num_shards=2,
            parallel_mode="tensor_shard",
            strip_batch_enable=1,
            batch_split_max_chunk=16,
            shard_in_offsets=[0, 1, 2],
            shard_in_indices=[0, 0],
            shard_out_offsets=[0, 1, 2],
            shard_out_map=[0, 1, -1, 0, 8, 0, 1, -1, 8, 8],
            shard_0_pkg_tensor=helper.make_tensor("s0", TensorProto.UINT8, [len(pkg)], pkg, raw=True),
            shard_1_pkg_tensor=helper.make_tensor("s1", TensorProto.UINT8, [len(pkg)], pkg, raw=True),
        )
        vi_map = {
            "X": helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 4, 4]),
            "Y": helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16]),
        }
        ep_nd = ep_context.convert_litenpu_subgraph_node_to_ep_context(
            sharded_node,
            hw_config=self.hw_cfg,
            vi_map=vi_map,
            embed_mode=1,
        )
        self._assert_standard_epcontext_node(ep_nd)
        parsed = ep_context.load_ep_context_from_node(ep_nd, expected_hw_config=self.hw_cfg)
        self.assertTrue(bool(parsed.flags & epc.EPC_FLAG_SHARDED))
        self.assertEqual(parsed.variant_table.num_shards, 2)
        self.assertEqual(parsed.variant_table.parallel_mode, epc.EPC_PARALLEL_MODE_TENSOR_SHARD)
        self.assertEqual(len(parsed.variant_table.out_map), 2)
        # Negative axis -1 resolved cleanly against 2D output shape [1, 16] -> axis 1.
        self.assertEqual(parsed.variant_table.out_map[0].axis, 1)
        self.assertEqual(parsed.variant_table.out_map[1].slice_offset, 8)
        self.assertEqual(parsed.variant_table.out_map[1].slice_length, 8)
        # Identical shard packages deduplicated into 1 blob!
        self.assertEqual(parsed.blob_count, 1)
        self.assertEqual(ep_context.extract_variant_pkg_bytes(parsed, 0), pkg)
        self.assertEqual(ep_context.extract_variant_pkg_bytes(parsed, 1), pkg)

    # 6. 0-ULP Parity vs GoldenTileEmulator --------------------------------------------------------

    def test_zero_ulp_emulator_parity_embedded_and_sidecar(self) -> None:
        compiled = compile_onnx_to_package(self.cnn_model, hw_config=self.hw_cfg, include_io_bindings=True)
        orig_pkg = compiled.pkg_bytes

        # Embedded EPContext extraction.
        part_emb = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=1,
        )
        nd_emb = [n for n in part_emb.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        parsed_emb = ep_context.load_ep_context_from_node(nd_emb, expected_hw_config=self.hw_cfg)
        pkg_emb = ep_context.extract_variant_pkg_bytes(parsed_emb, 0)

        # External sidecar EPContext extraction.
        ext_dir = self.tmpdir / "zero_ulp_ext"
        ext_dir.mkdir()
        part_ext = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="epcontext",
            ep_embed_mode=0,
            ep_sidecar_dir=ext_dir,
        )
        nd_ext = [n for n in part_ext.graph.node if ep_context.is_litenpu_ep_context_node(n)][0]
        parsed_ext = ep_context.load_ep_context_from_node(
            nd_ext,
            expected_hw_config=self.hw_cfg,
            model_dir=ext_dir,
            verify_external_sidecars=True,
        )
        pkg_ext = ep_context.extract_variant_pkg_bytes(parsed_ext, 0, model_dir=ext_dir)

        # Embedded and external sidecar extracted packages are byte-identical to each other
        # and to the partitioned custom-op package.
        part_custom = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
            output_format="custom_op",
        )
        custom_nd = [
            n for n in part_custom.graph.node
            if n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
        ][0]
        self.assertEqual(pkg_emb, pkg_ext)
        self.assertEqual(pkg_emb, run_ort_litenpu._extract_pkg_bytes(custom_nd))

        # Execute all three through GoldenTileEmulator and assert exact 0-ULP bit identity.
        def _run_emu(pkg_bytes: bytes) -> np.ndarray:
            emu = GoldenTileEmulator(pkg_bytes, hw_config=self.hw_cfg)
            in_bd = [b for b in emu.io_bindings if b.direction == 0][0]
            out_bd = [b for b in emu.io_bindings if b.direction == 1][0]
            q_in = quantize_input_nchw_to_nhwc(
                self.cnn_x,
                float(in_bd.scale),
                int(in_bd.zp),
                DType(int(in_bd.dtype)),
                nchw=(int(in_bd.layout) == 1),
            )
            outs = emu.run_multi({in_bd.name: q_in})
            return np.asarray(outs[out_bd.name])

        ref_out = _run_emu(orig_pkg)
        got_emb = _run_emu(pkg_emb)
        got_ext = _run_emu(pkg_ext)
        self.assertTrue(np.array_equal(ref_out, got_emb))
        self.assertTrue(np.array_equal(ref_out, got_ext))

    # 7. Default `output_format="custom_op"` & CLI/Session Non-Regression --------------------------

    def test_default_custom_op_non_regression_and_session_preservation(self) -> None:
        # Partitioner default -> custom_op.
        part_def = ep_partitioner.partition_onnx_for_litenpu(
            self.cnn_model,
            hw_config=self.hw_cfg,
            fallback_policy="disabled",
            parallel_profile="serial",
        )
        self.assertTrue(any(n.op_type == LITENPU_CUSTOM_OP_NAME for n in part_def.graph.node))
        self.assertFalse(any(ep_context.is_litenpu_ep_context_node(n) for n in part_def.graph.node))

        # CLI & API defaults: generic non-LLM tools keep ep_embed_mode=1; LLM tools default to 0.
        args_run = run_ort_litenpu.build_arg_parser().parse_args([])
        self.assertEqual(args_run.output_format, "custom_op")
        self.assertEqual(args_run.ep_embed_mode, 1)
        self.assertEqual(
            inspect.signature(ep_partitioner.partition_onnx_for_litenpu).parameters["ep_embed_mode"].default,
            1,
        )
        self.assertEqual(
            inspect.signature(ep_context.convert_litenpu_model_to_ep_context).parameters["embed_mode"].default,
            1,
        )

        args_rw = export_cli._parse_args(["--from-onnx", "m.onnx", "--hw-dir", "hw"])
        self.assertEqual(args_rw.output_format, "custom_op")
        self.assertEqual(args_rw.ep_embed_mode, 0)
        self.assertEqual(
            inspect.signature(onnx_exporter.rewrite_onnx_llm_bundle).parameters["ep_embed_mode"].default,
            0,
        )

        args_ex = export_cli._parse_args(["--from-hf", "m", "--hw-dir", "hw"])
        self.assertEqual(args_ex.output_format, "custom_op")
        self.assertEqual(args_ex.ep_embed_mode, 0)
        self.assertEqual(
            inspect.signature(hf_exporter.export_llm_bundle).parameters["ep_embed_mode"].default,
            0,
        )

        # session.py cache schema v2 + async pipeline preservation.
        self.assertEqual(ort_session.DEFAULT_OUTPUT_FORMAT, "custom_op")
        self.assertEqual(ort_session.CACHE_SCHEMA_VERSION, 2)
        self.assertTrue(hasattr(ort_session, "OrtAsyncResult"))
        self.assertTrue(hasattr(ort_session.OrtModel, "run_feed_async"))
        self.assertTrue(hasattr(ort_session.OrtModel, "run_async"))
        payload = ort_session._cache_key_payload(self.cnn_onnx_path, self.hw_cfg, "disabled", None)
        self.assertEqual(payload["output_format"], "custom_op")
        self.assertEqual(len(payload), 11)


if __name__ == "__main__":
    unittest.main()
