#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF0.2 unit tests for LLM hardware/config fingerprint telemetry,
optional ORT profiling, H2C/C2H telemetry propagation, path sanitization,
and backward-compatible CLI / stdout / manifest contracts.
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HardwareConfig,
    HWFeature,
    load_hw_config_from_dir,
    serialize_hw_config_manifest,
)
from litenpu.software.llm.backend import ort as ort_backend
from litenpu.software.llm.common import telemetry
from litenpu.software.llm.common.telemetry import (
    _HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC,
    _HW_INFO_FLAG_CLOCKS_VALID,
    _HW_INFO_FLAG_CONFIG_ID_VALID,
    _HW_INFO_FLAG_MONOTONIC_TELEMETRY,
    _HW_INFO_SIZE,
    _LitenpuHwInfo,
    _LitenpuMonitorCore,
    _LitenpuMonitorSnapshot,
    _MONITOR_CORE_SIZE,
    _MONITOR_SNAPSHOT_SIZE,
    collect_hw_fingerprint,
    query_device_hw_info,
    query_device_telemetry,
    query_monitor_telemetry,
    sanitize_telemetry_path,
    summarize_hw_telemetry_delta,
    summarize_ort_profile_json,
)
from litenpu.software.llm.frontend import cli as llm_cli
from litenpu.software.llm.frontend.chat_session import (
    BaseChatSession,
    ChatConfig,
)
from litenpu.software.llm.frontend.cli import (
    build_unified_arg_parser,
    run_chat_cli,
)
from test.harness.llm_fixtures import write_minimal_hf_tokenizer


_REPO_ROOT = Path(__file__).resolve().parent.parent
_VOCAB = 256
_HIDDEN = 8


def _collect_string_values(obj: object, prefix: str = "") -> list[tuple[str, str]]:
    """Recursively collect `(key_path, str_value)` pairs from a JSON-like structure."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_collect_string_values(v, sub))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            out.extend(_collect_string_values(v, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        out.append((prefix, obj))
    return out


def _assert_no_absolute_paths(
    tc: unittest.TestCase,
    payload: object,
    *,
    forbidden_roots: tuple[Path, ...] = (),
) -> None:
    root_strs = [str(p.resolve()) for p in forbidden_roots]
    for path_key, val in _collect_string_values(payload):
        if val.startswith("/") and not val.startswith("//"):
            tc.fail(f"Absolute path emitted at {path_key!r}: {val!r}")
        for rstr in root_strs:
            if rstr and rstr in val:
                tc.fail(f"Absolute root {rstr!r} leaked at {path_key!r}: {val!r}")


def _write_fake_hw_dir(
    hw_dir: Path,
    *,
    write_csr: bool = True,
    write_manifest: bool = False,
    bitstream_rel: str | None = "gateware/board.bit",
    bitstream_bytes: bytes = b"LITENPU_SYNTHETIC_BITSTREAM_V1",
    num_cores: int = 2,
    sys_clk_hz: int = 100_000_000,
    npu_clk_hz: int = 200_000_000,
    clock_domain: str = "npu",
    explicit_hw_config_id: int | None = None,
) -> dict[str, object]:
    hw_dir.mkdir(parents=True, exist_ok=True)
    bit_sha256: str | None = None
    if bitstream_rel is not None:
        bit_path = hw_dir / bitstream_rel
        bit_path.parent.mkdir(parents=True, exist_ok=True)
        bit_path.write_bytes(bitstream_bytes)
        bit_sha256 = hashlib.sha256(bitstream_bytes).hexdigest()

    if write_csr:
        lines = [
            "constant,config_clock_frequency," + str(sys_clk_hz) + ",,",
            "constant,litenpu_hw_abi_version,3,,",
            "constant,litenpu_tile_m,32,,",
            "constant,litenpu_tile_n,32,,",
            "constant,litenpu_tile_k,32,,",
            "constant,litenpu_simd_k,16,,",
            "constant,litenpu_lanes_n,16,,",
            "constant,litenpu_dma_bus_width,256,,",
            "constant,litenpu_num_engines,1,,",
            "constant,litenpu_num_cores," + str(num_cores) + ",,",
            "constant,litenpu_feature_mask,15,,",
            "constant,litenpu_features_expr,FULL,,",
            "constant,litenpu_dtype_mask,102,,",
            "constant,litenpu_onchip_arena_bytes,131072,,",
            "constant,litenpu_onchip_arena_kb,128,,",
            "constant,litenpu_phys_addr_bits,48,,",
            "constant,litenpu_mem_is_device_local,1,,",
            "constant,litenpu_vram_bytes_lo,2147483648,,",
            "constant,litenpu_vram_bytes_hi,0,,",
            "constant,litenpu_cmdq_depth,32,,",
            "constant,litenpu_max_ring_order,16,,",
            "constant,litenpu_clock_domain," + clock_domain + ",,",
            "constant,litenpu_npu_clk_freq," + str(npu_clk_hz) + ",,",
        ]
        if explicit_hw_config_id is not None:
            lines.append(f"constant,litenpu_hw_config_id,0x{explicit_hw_config_id:08x},,")
        (hw_dir / "csr.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if write_manifest:
        cfg = HardwareConfig(
            tile_m=32,
            tile_n=32,
            tile_k=32,
            simd_k=16,
            lanes_n=16,
            dma_bus_width=256,
            num_engines=1,
            features=HWFeature.FULL,
            onchip_arena_bytes=131072,
            phys_addr_width=48,
            mem_is_device_local=True,
            vram_bytes=2147483648,
        )
        man: dict[str, object] = {
            "hw_config": serialize_hw_config_manifest(cfg),
            "num_cores": num_cores,
            "sys_clk_freq": sys_clk_hz,
            "npu_clk_freq": npu_clk_hz,
            "clock_domain": clock_domain,
            "artifacts": {
                "bitstream": bitstream_rel,
            },
        }
        if explicit_hw_config_id is not None:
            man["hw_config_id"] = f"0x{explicit_hw_config_id:08x}"
        (hw_dir / "hw_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    return {"bitstream_sha256": bit_sha256, "bitstream_rel": bitstream_rel}


def _write_tiny_cpu_llm_bundle(bundle_dir: Path) -> tuple[Path, str]:
    """Write a minimal pure-CPU stateful KV-cache ONNX bundle for ORT runner tests."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "pkgs").mkdir(parents=True, exist_ok=True)
    write_minimal_hf_tokenizer(bundle_dir, vocab_size=_VOCAB)

    embed_w = np.ones((_VOCAB, _HIDDEN), dtype=np.float32) * 0.25
    lm_w = np.zeros((_HIDDEN, _VOCAB), dtype=np.float32)
    lm_w[:, 5] = 2.0  # deterministic argmax -> token id 5 (not EOS 2)
    unsq_axes = np.array([1], dtype=np.int64)

    nodes = [
        helper.make_node("Gather", ["embed_w", "input_ids"], ["h"], name="embed_gather", axis=0),
        helper.make_node("Unsqueeze", ["h", "unsq_axes"], ["k_new"], name="kv_unsq"),
        helper.make_node(
            "Concat",
            ["past_key_values.0.key", "k_new"],
            ["present.0.key"],
            name="kv_concat_k",
            axis=2,
        ),
        helper.make_node(
            "Concat",
            ["past_key_values.0.value", "k_new"],
            ["present.0.value"],
            name="kv_concat_v",
            axis=2,
        ),
        helper.make_node("MatMul", ["h", "lm_w"], ["logits"], name="lm_matmul"),
    ]
    inits = [
        numpy_helper.from_array(embed_w, "embed_w"),
        numpy_helper.from_array(lm_w, "lm_w"),
        numpy_helper.from_array(unsq_axes, "unsq_axes"),
    ]
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["B", 1, "P", _HIDDEN]),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, ["B", 1, "P", _HIDDEN]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "S", _VOCAB]),
        helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, ["B", 1, "T", _HIDDEN]),
        helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, ["B", 1, "T", _HIDDEN]),
    ]
    graph = helper.make_graph(nodes, "tiny_pf0_llm", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(bundle_dir / "model.onnx"))

    manifest = {
        "architecture": "onnx_llm_rewrite_w4a8",
        "repo_id": "synthetic-pf0-tiny-llm",
        "parallel_profile": "llm_decoder",
        "target_cores": 2,
        "prefill_m": 32,
        "estimated_vram_1x_bytes": 4 * 1024 * 1024,
        "hw_geometry": {
            "tile_m": 32,
            "tile_n": 32,
            "tile_k": 32,
            "simd_k": 16,
            "lanes_n": 16,
            "dma_bus_width": 256,
            "onchip_arena_bytes": 131072,
            "feature_mask": 15,
        },
        "llm_config": {
            "model_type": "llama",
            "hidden_size": _HIDDEN,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": _HIDDEN,
            "vocab_size": _VOCAB,
            "max_position_embeddings": 128,
            "bos_token_id": 1,
            "eos_token_ids": [2],
        },
    }
    manifest_text = json.dumps(manifest, indent=2)
    (bundle_dir / "llm_manifest.json").write_text(manifest_text, encoding="utf-8")
    return bundle_dir, manifest_text


class _FakeChatBackend:
    """Minimal chat backend fixture for `BaseChatSession` tests."""

    def __init__(
        self,
        manifest: dict[str, object],
        telemetry_seq: list[dict[str, object] | None] | None = None,
    ) -> None:
        self.manifest = manifest
        self.load_s = 0.123
        self.vram_allocated_mib = 12.5
        self.device_name = "litenpu-pcie-fake"
        self._tele_seq = list(telemetry_seq or ())
        self._tele_idx = 0
        self._kv = 0

    def __enter__(self) -> _FakeChatBackend:
        return self

    def close(self) -> None:
        pass

    def __exit__(self, *args: object) -> None:
        self.close()

    def query_hw_telemetry(self) -> dict[str, object] | None:
        if not self._tele_seq:
            return None
        idx = min(self._tele_idx, len(self._tele_seq) - 1)
        self._tele_idx += 1
        return self._tele_seq[idx]

    def encode(self, text: str) -> list[int]:
        return [1, 3, 4]

    def decode(self, ids: list[int]) -> str:
        return "ok"

    def token_to_id(self, tok_str: str) -> int | None:
        return 2

    def kv_token_count(self) -> int:
        return self._kv

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        return False

    def snapshot(self) -> int:
        return self._kv

    def can_rollback(self, snap: int) -> bool:
        return True

    def rollback(self, snap: int) -> None:
        self._kv = int(snap)

    def reset(self) -> None:
        self._kv = 0

    def kv_stats(self) -> dict[str, object]:
        return {
            "kv_tokens": self._kv,
            "kv_cached_tokens": self._kv,
            "kv_ram_mib": 0.01,
            "kv_dtype": "float32",
        }

    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
    ) -> dict[str, object]:
        reused = self._kv
        self._kv += len(delta_ids) + 2
        if stream:
            print("hello", flush=True)
        return {
            "response": "hello",
            "generated_ids": [5, 6],
            "kv_reused_tokens": reused,
            "prefill_new_tokens": len(delta_ids),
            "interrupted": False,
            "ttft_s": 0.010,
            "decode_s": 0.004,
            "decode_steps": 1,
        }


class TestPf0LlmTelemetry(unittest.TestCase):
    """PF0.2 hardware fingerprint, ORT profiling, H2C/C2H telemetry, and isolation checks."""

    def test_public_abi_ctypes_layouts(self) -> None:
        self.assertEqual(ctypes.sizeof(_LitenpuHwInfo), _HW_INFO_SIZE)
        self.assertEqual(_LitenpuHwInfo.hw_config_id.offset, 76)
        self.assertEqual(_LitenpuHwInfo.sys_clk_hz.offset, 88)
        self.assertEqual(_LitenpuHwInfo.npu_clk_hz.offset, 96)
        self.assertEqual(_LitenpuHwInfo.onchip_per_core_bytes.offset, 112)
        self.assertEqual(_LitenpuHwInfo.onchip_total_bytes.offset, 120)
        self.assertEqual(ctypes.sizeof(_LitenpuMonitorCore), _MONITOR_CORE_SIZE)
        self.assertEqual(ctypes.sizeof(_LitenpuMonitorSnapshot), _MONITOR_SNAPSHOT_SIZE)
        self.assertEqual(_LitenpuMonitorSnapshot.h2c_bytes.offset, 40)
        self.assertEqual(_LitenpuMonitorSnapshot.c2h_bytes.offset, 48)
        self.assertEqual(_LitenpuMonitorSnapshot.cores.offset, 96)

    def test_sanitize_telemetry_path_never_emits_absolute_paths(self) -> None:
        self.assertIsNone(sanitize_telemetry_path(None))
        self.assertEqual(sanitize_telemetry_path("build/pf0/bundle"), "build/pf0/bundle")

        repo_child = _REPO_ROOT / "build" / "pf0" / "sample_dir"
        rel_repo = sanitize_telemetry_path(repo_child)
        self.assertEqual(rel_repo, "build/pf0/sample_dir")
        self.assertFalse(Path(str(rel_repo)).is_absolute())

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bit_p = td_path / "gateware" / "demo.bit"
            rel_base = sanitize_telemetry_path(bit_p, base_dir=td_path)
            self.assertEqual(rel_base, "gateware/demo.bit")
            self.assertFalse(Path(str(rel_base)).is_absolute())

            ext_only = sanitize_telemetry_path(td_path / "my_bundle")
            self.assertEqual(ext_only, "my_bundle")
            self.assertFalse(Path(str(ext_only)).is_absolute())
            self.assertNotIn(str(td_path), str(ext_only))

    def test_collect_hw_fingerprint_sources_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hw_dir = tmp / "hw_csr_only"
            meta = _write_fake_hw_dir(hw_dir, write_csr=True, write_manifest=False)

            # 1. Offline hw_dir (csr.csv + bitstream) with unavailable live device.
            fp_dir = collect_hw_fingerprint(
                lib_so=tmp / "missing_liblitenpu.so",
                uri="npu://",
                hw_dir=hw_dir,
            )
            self.assertEqual(fp_dir["source"], "hw_dir")
            self.assertEqual(fp_dir["sources"], ["hw_dir"])
            self.assertEqual(fp_dir["feature_mask"], 15)
            self.assertEqual(fp_dir["features"], "FULL")
            self.assertEqual(fp_dir["num_cores"], 2)
            self.assertEqual(fp_dir["npu_clk_hz"], 200_000_000)
            self.assertEqual(fp_dir["sys_clk_hz"], 100_000_000)
            self.assertTrue(fp_dir["clock_domain_async"])
            self.assertEqual(fp_dir["onchip_arena_bytes"], 131072)
            self.assertEqual(fp_dir["onchip_total_bytes"], 262144)
            self.assertEqual(fp_dir["geometry"]["tile_m"], 32)
            self.assertEqual(fp_dir["geometry"]["dma_bus_width"], 256)
            self.assertEqual(fp_dir["geometry"]["dma_bytes"], 32)
            self.assertEqual(fp_dir["bitstream_sha256"], meta["bitstream_sha256"])
            self.assertEqual(fp_dir["bitstream_file"], "gateware/board.bit")

            # Verify computed offline hw_config_id matches canonical CRC32 payload.
            loaded_cfg = load_hw_config_from_dir(hw_dir)
            canonical_payload = {
                "clock_domain_async": True,
                "hw_config": serialize_hw_config_manifest(loaded_cfg),
                "npu_clk_hz": 200_000_000,
                "sys_clk_hz": 100_000_000,
            }
            expected_crc = zlib.crc32(
                json.dumps(
                    canonical_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
                ).encode("ascii")
            ) & 0xFFFFFFFF
            self.assertEqual(fp_dir["hw_config_id_u32"], expected_crc)
            self.assertEqual(fp_dir["hw_config_id"], f"0x{expected_crc:08x}")
            self.assertEqual(fp_dir["hw_config_id_source"], "hw_dir_computed")
            _assert_no_absolute_paths(self, fp_dir, forbidden_roots=(tmp,))

            # 2. Full live hw_info overrides silicon config_id/clocks while keeping bitstream_sha256.
            live_full = {
                "info_flags": (
                    _HW_INFO_FLAG_CLOCKS_VALID
                    | _HW_INFO_FLAG_MONOTONIC_TELEMETRY
                    | _HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC
                    | _HW_INFO_FLAG_CONFIG_ID_VALID
                ),
                "clocks_valid": True,
                "config_id_valid": True,
                "clock_domain_async": True,
                "num_cores": 2,
                "tile_m": 32,
                "tile_n": 32,
                "tile_k": 32,
                "simd_k": 16,
                "lanes_n": 16,
                "dma_bytes": 32,
                "dma_bus_width": 256,
                "feature_mask": 15,
                "dtype_mask": 102,
                "hw_config_id_u32": 0xA8404980,
                "hw_config_id": "0xa8404980",
                "sys_clk_hz": 100_000_000,
                "npu_clk_hz": 225_000_000,
                "vram_bytes": 2147483648,
                "onchip_per_core_bytes": 131072,
                "onchip_total_bytes": 262144,
            }
            fp_live = collect_hw_fingerprint(hw_dir=hw_dir, hw_info=live_full)
            self.assertEqual(fp_live["source"], "hw_info")
            self.assertEqual(fp_live["hw_config_id"], "0xa8404980")
            self.assertEqual(fp_live["hw_config_id_source"], "hw_info")
            self.assertEqual(fp_live["npu_clk_hz"], 225_000_000)
            self.assertEqual(fp_live["clk_source"], "hw_info")
            self.assertEqual(fp_live["bitstream_sha256"], meta["bitstream_sha256"])

            # 3. Live hw_info with CONFIG_ID_VALID=1 and legal CRC value 0 must keep 0x00000000.
            live_zero_crc = dict(live_full, hw_config_id_u32=0, hw_config_id="0x00000000")
            fp_zero_crc = collect_hw_fingerprint(hw_dir=hw_dir, hw_info=live_zero_crc)
            self.assertEqual(fp_zero_crc["hw_config_id"], "0x00000000")
            self.assertEqual(fp_zero_crc["hw_config_id_u32"], 0)
            self.assertEqual(fp_zero_crc["hw_config_id_source"], "hw_info")

            # 4. Legacy live hw_info (info_flags=0, clocks=0, config_id=0) falls back to hw_dir.
            live_legacy = {
                "info_flags": 0,
                "clocks_valid": False,
                "config_id_valid": False,
                "clock_domain_async": None,
                "num_cores": 2,
                "tile_m": 32,
                "tile_n": 32,
                "tile_k": 32,
                "simd_k": 16,
                "lanes_n": 16,
                "dma_bytes": 32,
                "feature_mask": 15,
                "hw_config_id_u32": None,
                "hw_config_id": None,
                "sys_clk_hz": None,
                "npu_clk_hz": None,
                "onchip_per_core_bytes": 131072,
                "onchip_total_bytes": 262144,
            }
            fp_legacy = collect_hw_fingerprint(hw_dir=hw_dir, hw_info=live_legacy)
            self.assertEqual(fp_legacy["source"], "hw_info")
            self.assertEqual(fp_legacy["clk_source"], "hw_dir")
            self.assertEqual(fp_legacy["npu_clk_hz"], 200_000_000)
            self.assertEqual(fp_legacy["sys_clk_hz"], 100_000_000)
            self.assertEqual(fp_legacy["hw_config_id_u32"], expected_crc)
            self.assertEqual(fp_legacy["hw_config_id_source"], "hw_dir_computed")

            # 5. Manifest-only fallback (no live device, no hw_dir).
            bundle_dir, _ = _write_tiny_cpu_llm_bundle(tmp / "bundle_only")
            fp_man = collect_hw_fingerprint(
                lib_so=tmp / "missing.so",
                uri="npu://",
                bundle_dir=bundle_dir,
            )
            self.assertEqual(fp_man["source"], "manifest")
            self.assertEqual(fp_man["feature_mask"], 15)
            self.assertEqual(fp_man["num_cores"], 2)
            self.assertEqual(fp_man["onchip_arena_bytes"], 131072)
            self.assertEqual(fp_man["geometry"]["tile_m"], 32)
            self.assertIsNone(fp_man["hw_config_id"])
            self.assertIsNone(fp_man["npu_clk_hz"])
            self.assertIsNone(fp_man["bitstream_sha256"])

            # 6. Total unavailability & corrupt hw_dir never raise.
            bad_hw = tmp / "corrupt_hw"
            bad_hw.mkdir()
            (bad_hw / "hw_manifest.json").write_text("{not valid json", encoding="utf-8")
            (bad_hw / "csr.csv").write_text("garbage,line\n", encoding="utf-8")
            fp_empty = collect_hw_fingerprint(
                lib_so=tmp / "missing.so",
                uri="npu://",
                hw_dir=bad_hw,
                bundle_dir=tmp / "no_such_bundle",
            )
            self.assertEqual(fp_empty["source"], "unavailable")
            self.assertEqual(fp_empty["sources"], [])
            self.assertIsNone(fp_empty["hw_config_id"])
            self.assertIsNone(fp_empty["bitstream_sha256"])
            _assert_no_absolute_paths(self, fp_empty, forbidden_roots=(tmp,))

            # 7. hw_manifest.json + fpga.bit explicit hw_config_id.
            hw_man_dir = tmp / "hw_manifest_dir"
            meta_m = _write_fake_hw_dir(
                hw_man_dir,
                write_csr=False,
                write_manifest=True,
                bitstream_rel="fpga.bit",
                bitstream_bytes=b"MANIFEST_BITSTREAM_CONTENT",
                explicit_hw_config_id=0xCAFEBABE,
            )
            fp_hw_man = collect_hw_fingerprint(hw_dir=hw_man_dir)
            self.assertEqual(fp_hw_man["hw_config_id"], "0xcafebabe")
            self.assertEqual(fp_hw_man["hw_config_id_source"], "hw_dir_manifest")
            self.assertEqual(fp_hw_man["bitstream_sha256"], meta_m["bitstream_sha256"])
            self.assertEqual(fp_hw_man["bitstream_file"], "fpga.bit")
            _assert_no_absolute_paths(self, fp_hw_man, forbidden_roots=(tmp,))

    def test_ctypes_probes_graceful_fallback_and_h2c_c2h_delta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_so = Path(td) / "liblitenpu.so"
            fake_so.write_bytes(b"")

            # Missing symbols (legacy liblitenpu.so) -> graceful None without raising.
            class _LegacyCdll:
                pass

            with mock.patch.object(telemetry.ctypes, "CDLL", return_value=_LegacyCdll()):
                self.assertIsNone(query_device_hw_info(fake_so, "npu://"))
                self.assertIsNone(query_monitor_telemetry(fake_so, "npu://"))
                self.assertIsNone(query_device_telemetry(fake_so, "npu://"))

            # Mock monitor snapshot returning live H2C/C2H counters.
            class _MonitorCdll:
                class _Fn:
                    def __init__(self, impl):
                        self._impl = impl
                        self.argtypes = None
                        self.restype = None

                    def __call__(self, *args):
                        return self._impl(*args)

                def __init__(self) -> None:
                    self.litenpu_monitor_open = self._Fn(self._open)
                    self.litenpu_monitor_query = self._Fn(self._query)
                    self.litenpu_monitor_close = self._Fn(lambda _m: None)

                @staticmethod
                def _open(_uri, out_ptr):
                    out_ptr._obj.value = 0x1234
                    return 0

                @staticmethod
                def _query(_mon, snap_ptr):
                    s = snap_ptr._obj
                    s.timestamp_ns = 999
                    s.num_cores = 2
                    s.bus_type = 1
                    s.mem_total_bytes = 2 * 1024 * 1024 * 1024
                    s.mem_free_bytes = 1 * 1024 * 1024 * 1024
                    s.mem_used_bytes = 1 * 1024 * 1024 * 1024
                    s.h2c_bytes = 123456
                    s.c2h_bytes = 654321
                    s.completed_jobs = 10
                    s.cores[0].busy_cycles = 1000
                    s.cores[0].stall_cycles = 100
                    s.cores[0].completed_jobs = 5
                    s.cores[1].busy_cycles = 1100
                    s.cores[1].stall_cycles = 150
                    s.cores[1].completed_jobs = 5
                    return 0

            with mock.patch.object(telemetry.ctypes, "CDLL", return_value=_MonitorCdll()):
                mon = query_monitor_telemetry(fake_so, "npu://")
                self.assertIsNotNone(mon)
                assert mon is not None
                self.assertEqual(mon["h2c_bytes"], 123456)
                self.assertEqual(mon["c2h_bytes"], 654321)
                self.assertEqual(mon["per_core_stall_cycles"], [100, 150])
                self.assertIsNone(query_monitor_telemetry(fake_so, "mock://2"))

            # Telemetry delta calculation with and without H2C/C2H.
            t0 = {
                "name": "xcku5p",
                "num_cores": 2,
                "completed_jobs": 10,
                "failed_jobs": 0,
                "total_hw_cycles": 5000,
                "total_stall_cycles": 400,
                "per_core_completed": [5, 5],
                "h2c_bytes": 10_000,
                "c2h_bytes": 20_000,
            }
            t1 = {
                "name": "xcku5p",
                "num_cores": 2,
                "completed_jobs": 22,
                "failed_jobs": 0,
                "total_hw_cycles": 15000,
                "total_stall_cycles": 950,
                "per_core_completed": [11, 11],
                "h2c_bytes": 50_000,
                "c2h_bytes": 32_000,
            }
            delta = summarize_hw_telemetry_delta(
                t0, t1, device_name="xcku5p", vram_allocated_mib=420.5, vram_total_mib=2048.0
            )
            assert delta is not None
            self.assertEqual(delta["jobs_completed"], 12)
            self.assertEqual(delta["per_core_jobs"], [6, 6])
            self.assertEqual(delta["hw_cycles"], 10000)
            self.assertEqual(delta["stall_cycles"], 550)
            self.assertEqual(delta["h2c_bytes"], 40_000)
            self.assertEqual(delta["c2h_bytes"], 12_000)

            t0_no_mon = {k: v for k, v in t0.items() if k not in ("h2c_bytes", "c2h_bytes")}
            t1_no_mon = {k: v for k, v in t1.items() if k not in ("h2c_bytes", "c2h_bytes")}
            delta_legacy = summarize_hw_telemetry_delta(t0_no_mon, t1_no_mon)
            assert delta_legacy is not None
            self.assertNotIn("h2c_bytes", delta_legacy)
            self.assertNotIn("c2h_bytes", delta_legacy)

    def test_run_ort_cli_default_compat_profile_and_nonfatal_failure(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime unavailable")

        created_session_opts: list[ort.SessionOptions] = []

        class _NoPluginSessionOptions(ort.SessionOptions):
            def __init__(self) -> None:
                super().__init__()
                created_session_opts.append(self)

            def register_custom_ops_library(self, _path: str) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bundle_dir, orig_manifest_text = _write_tiny_cpu_llm_bundle(tmp / "bundle")
            hw_dir = tmp / "hw_dir"
            hw_meta = _write_fake_hw_dir(hw_dir, write_csr=True, write_manifest=False)
            fake_plugin = tmp / "liblitenpu_ort.so"
            fake_plugin.write_bytes(b"")

            # Simulated live telemetry sequence: open-before, open-loaded, run-start, run-end.
            tele_seq = [
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "mem_total_bytes": 2 * 1024 * 1024 * 1024,
                    "mem_free_bytes": 2 * 1024 * 1024 * 1024,
                    "mem_used_bytes": 0,
                    "completed_jobs": 0,
                    "failed_jobs": 0,
                    "total_hw_cycles": 0,
                    "total_stall_cycles": 0,
                    "per_core_completed": [0, 0],
                    "h2c_bytes": 1000,
                    "c2h_bytes": 2000,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "mem_total_bytes": 2 * 1024 * 1024 * 1024,
                    "mem_free_bytes": (2 * 1024 - 16) * 1024 * 1024,
                    "mem_used_bytes": 16 * 1024 * 1024,
                    "completed_jobs": 0,
                    "failed_jobs": 0,
                    "total_hw_cycles": 0,
                    "total_stall_cycles": 0,
                    "per_core_completed": [0, 0],
                    "h2c_bytes": 1000,
                    "c2h_bytes": 2000,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "mem_total_bytes": 2 * 1024 * 1024 * 1024,
                    "mem_free_bytes": (2 * 1024 - 16) * 1024 * 1024,
                    "mem_used_bytes": 16 * 1024 * 1024,
                    "completed_jobs": 0,
                    "failed_jobs": 0,
                    "total_hw_cycles": 0,
                    "total_stall_cycles": 0,
                    "per_core_completed": [0, 0],
                    "h2c_bytes": 1000,
                    "c2h_bytes": 2000,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "mem_total_bytes": 2 * 1024 * 1024 * 1024,
                    "mem_free_bytes": (2 * 1024 - 16) * 1024 * 1024,
                    "mem_used_bytes": 16 * 1024 * 1024,
                    "completed_jobs": 8,
                    "failed_jobs": 0,
                    "total_hw_cycles": 4000,
                    "total_stall_cycles": 300,
                    "per_core_completed": [4, 4],
                    "h2c_bytes": 21000,
                    "c2h_bytes": 11000,
                },
            ]

            def _make_tele_iter():
                it = iter(tele_seq)
                last = tele_seq[-1]

                def _fn(_lib_so, _uri):
                    return next(it, last)

                return _fn

            # 1. Default mode (--ort-profile omitted): profiling OFF, stdout backward-compatible,
            #    manifest untouched, JSON metrics + fingerprint + H2C/C2H present, zero absolute paths.
            out_default_json = tmp / "default_metrics.json"
            stdout_default = io.StringIO()
            with (
                mock.patch.object(ort_backend.ort, "SessionOptions", _NoPluginSessionOptions),
                mock.patch.object(ort_backend, "query_device_telemetry", side_effect=_make_tele_iter()),
                contextlib.redirect_stdout(stdout_default),
            ):
                rc_def = llm_cli.main(
                    [
                        "--backend",
                        "ort",
                        "--mode",
                        "run",
                        "--bundle-dir",
                        str(bundle_dir),
                        "--plugin",
                        str(fake_plugin),
                        "--hw-dir",
                        str(hw_dir),
                        "--uri",
                        "npu://",
                        "--prompt",
                        "hello fpga",
                        "--raw-prompt",
                        "--max-new-tokens",
                        "3",
                        "--json-out",
                        str(out_default_json),
                    ]
                )
            self.assertEqual(rc_def, 0)
            self.assertEqual(len(created_session_opts), 1)
            self.assertFalse(created_session_opts[-1].enable_profiling)
            def_text = stdout_default.getvalue()
            self.assertIn("[metrics] engine=onnxruntime", def_text)
            self.assertIn("[hw] device=xcku5p", def_text)
            self.assertNotIn("[ort-profile]", def_text)
            # LLM manifest must remain byte-for-byte untouched.
            self.assertEqual(
                (bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"),
                orig_manifest_text,
            )

            rep_def = json.loads(out_default_json.read_text(encoding="utf-8"))
            self.assertNotIn("ort_profile", rep_def)
            self.assertEqual(rep_def["hw_fingerprint"]["bitstream_sha256"], hw_meta["bitstream_sha256"])
            self.assertEqual(rep_def["hw_fingerprint"]["num_cores"], 2)
            self.assertEqual(rep_def["hw_fingerprint"]["npu_clk_hz"], 200_000_000)
            self.assertEqual(rep_def["hw_fingerprint"]["sys_clk_hz"], 100_000_000)
            self.assertEqual(rep_def["metrics_summary"]["model"], "synthetic-pf0-tiny-llm")
            self.assertEqual(rep_def["metrics_summary"]["runs_count"], 1)
            self.assertEqual(rep_def["metrics_summary"]["h2c_bytes_total"], 20000)
            self.assertEqual(rep_def["metrics_summary"]["c2h_bytes_total"], 9000)
            self.assertEqual(rep_def["metrics_summary"]["vram_allocated_mib"], 16.0)
            self.assertFalse(rep_def["metrics_summary"]["ort_profile_enabled"])
            self.assertEqual(rep_def["runs"][0]["hw_telemetry"]["h2c_bytes"], 20000)
            self.assertEqual(rep_def["runs"][0]["hw_telemetry"]["c2h_bytes"], 9000)
            self.assertEqual(rep_def["runs"][0]["generated_ids"], [5, 5, 5])
            _assert_no_absolute_paths(self, rep_def, forbidden_roots=(tmp, _REPO_ROOT))

            # 2. Opt-in --ort-profile ON with --metrics-json alias: generates real ORT trace JSON.
            prof_dir = tmp / "profiles"
            out_prof_json = tmp / "prof_metrics.json"
            stdout_prof = io.StringIO()
            with (
                mock.patch.object(ort_backend.ort, "SessionOptions", _NoPluginSessionOptions),
                mock.patch.object(ort_backend, "query_device_telemetry", return_value=None),
                contextlib.redirect_stdout(stdout_prof),
            ):
                rc_prof = llm_cli.main(
                    [
                        "--backend",
                        "ort",
                        "--mode",
                        "run",
                        "--bundle-dir",
                        str(bundle_dir),
                        "--plugin",
                        str(fake_plugin),
                        "--hw-dir",
                        str(hw_dir),
                        "--uri",
                        "mock://2",
                        "--prompt",
                        "hello fpga",
                        "--raw-prompt",
                        "--max-new-tokens",
                        "3",
                        "--ort-profile",
                        "--ort-profile-dir",
                        str(prof_dir),
                        "--metrics-json",
                        str(out_prof_json),
                    ]
                )
            self.assertEqual(rc_prof, 0)
            self.assertTrue(created_session_opts[-1].enable_profiling)
            self.assertIn("[ort-profile] status=ok", stdout_prof.getvalue())
            rep_prof = json.loads(out_prof_json.read_text(encoding="utf-8"))
            self.assertTrue(rep_prof["metrics_summary"]["ort_profile_enabled"])
            self.assertEqual(rep_prof["runs"][0]["generated_ids"], [5, 5, 5])
            op_sum = rep_prof["ort_profile"]
            self.assertEqual(op_sum["status"], "ok")
            self.assertTrue(op_sum["enabled"])
            self.assertGreater(op_sum["total_node_events"], 0)
            self.assertGreater(len(op_sum["top_ops"]), 0)
            self.assertIsNotNone(op_sum["profile_file"])
            self.assertTrue((prof_dir / op_sum["profile_file"]).is_file())
            _assert_no_absolute_paths(self, rep_prof, forbidden_roots=(tmp, _REPO_ROOT))

            # 3. Non-fatal profiling setup failure (profile dir is an existing file) must not break run.
            not_a_dir = tmp / "not_a_dir_file"
            not_a_dir.write_text("blocker", encoding="utf-8")
            out_fail_setup = tmp / "fail_setup.json"
            with (
                mock.patch.object(ort_backend.ort, "SessionOptions", _NoPluginSessionOptions),
                mock.patch.object(ort_backend, "query_device_telemetry", return_value=None),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_fail_setup = llm_cli.main(
                    [
                        "--backend",
                        "ort",
                        "--mode",
                        "run",
                        "--bundle-dir",
                        str(bundle_dir),
                        "--plugin",
                        str(fake_plugin),
                        "--uri",
                        "mock://2",
                        "--prompt",
                        "hello fpga",
                        "--raw-prompt",
                        "--max-new-tokens",
                        "3",
                        "--ort-profile",
                        "--ort-profile-dir",
                        str(not_a_dir),
                        "--json-out",
                        str(out_fail_setup),
                    ]
                )
            self.assertEqual(rc_fail_setup, 0)
            rep_fs = json.loads(out_fail_setup.read_text(encoding="utf-8"))
            self.assertEqual(rep_fs["runs"][0]["generated_ids"], [5, 5, 5])
            self.assertEqual(rep_fs["ort_profile"]["status"], "error")
            _assert_no_absolute_paths(self, rep_fs, forbidden_roots=(tmp, _REPO_ROOT))

            # 4. Non-fatal end_profiling() failure must still complete cleanly and scrub paths.
            out_fail_end = tmp / "fail_end.json"
            with (
                mock.patch.object(ort_backend.ort, "SessionOptions", _NoPluginSessionOptions),
                mock.patch.object(ort_backend, "query_device_telemetry", return_value=None),
                mock.patch.object(
                    ort_backend,
                    "summarize_ort_profile_json",
                    side_effect=RuntimeError(f"boom reading {tmp / 'secret_trace.json'}"),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_fail_end = llm_cli.main(
                    [
                        "--backend",
                        "ort",
                        "--mode",
                        "run",
                        "--bundle-dir",
                        str(bundle_dir),
                        "--plugin",
                        str(fake_plugin),
                        "--uri",
                        "mock://2",
                        "--prompt",
                        "hello fpga",
                        "--raw-prompt",
                        "--max-new-tokens",
                        "2",
                        "--ort-profile",
                        "--ort-profile-dir",
                        str(prof_dir),
                        "--json-out",
                        str(out_fail_end),
                    ]
                )
            self.assertEqual(rc_fail_end, 0)
            rep_fe = json.loads(out_fail_end.read_text(encoding="utf-8"))
            self.assertEqual(rep_fe["runs"][0]["generated_ids"], [5, 5])
            self.assertEqual(rep_fe["ort_profile"]["status"], "error")
            self.assertIn("secret_trace.json", rep_fe["ort_profile"]["error"])
            _assert_no_absolute_paths(self, rep_fe, forbidden_roots=(tmp, _REPO_ROOT))

    def test_summarize_ort_profile_json_separates_custom_and_host_ops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trace.json"
            events = [
                {"cat": "Session", "name": "model_loading", "dur": 1000},
                {"cat": "Node", "name": "n0", "dur": 400, "args": {"op_name": "LiteNPUSubgraph"}},
                {"cat": "Node", "name": "n1", "dur": 600, "args": {"op_name": "LiteNPUSubgraph"}},
                {"cat": "Node", "name": "n2", "dur": 250, "args": {"op_name": "SimplifiedLayerNormalization"}},
                {"cat": "Node", "name": "n3", "dur": 50, "args": {"op_name": "Cast"}},
            ]
            p.write_text(json.dumps(events), encoding="utf-8")
            summary = summarize_ort_profile_json(p, base_dir=Path(td), top_k=2)
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["profile_file"], "trace.json")
            self.assertEqual(summary["total_node_events"], 4)
            self.assertEqual(summary["total_node_us"], 1300)
            self.assertEqual(summary["litenpu_custom_op_count"], 2)
            self.assertEqual(summary["litenpu_custom_op_us"], 1000)
            self.assertEqual(summary["host_op_count"], 2)
            self.assertEqual(summary["host_op_us"], 300)
            self.assertEqual([op["op_name"] for op in summary["top_ops"]], [
                "LiteNPUSubgraph",
                "SimplifiedLayerNormalization",
            ])

    def test_chat_session_fingerprint_h2c_c2h_and_sanitized_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bundle_dir, _ = _write_tiny_cpu_llm_bundle(tmp / "chat_bundle")
            hw_dir = tmp / "chat_hw"
            hw_meta = _write_fake_hw_dir(hw_dir, write_csr=True, write_manifest=False)
            manifest = json.loads((bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))

            # Calls: (1) __enter__, (2) startup stats(), (3) send() start, (4) send() end, (5) final stats().
            tele_seq = [
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "completed_jobs": 0,
                    "failed_jobs": 0,
                    "total_hw_cycles": 0,
                    "total_stall_cycles": 0,
                    "per_core_completed": [0, 0],
                    "h2c_bytes": 100,
                    "c2h_bytes": 200,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "completed_jobs": 0,
                    "failed_jobs": 0,
                    "total_hw_cycles": 0,
                    "total_stall_cycles": 0,
                    "per_core_completed": [0, 0],
                    "h2c_bytes": 100,
                    "c2h_bytes": 200,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "completed_jobs": 0,
                    "failed_jobs": 0,
                    "total_hw_cycles": 0,
                    "total_stall_cycles": 0,
                    "per_core_completed": [0, 0],
                    "h2c_bytes": 100,
                    "c2h_bytes": 200,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "completed_jobs": 4,
                    "failed_jobs": 0,
                    "total_hw_cycles": 2000,
                    "total_stall_cycles": 120,
                    "per_core_completed": [2, 2],
                    "h2c_bytes": 4100,
                    "c2h_bytes": 2200,
                },
                {
                    "name": "xcku5p",
                    "num_cores": 2,
                    "completed_jobs": 4,
                    "failed_jobs": 0,
                    "total_hw_cycles": 2000,
                    "total_stall_cycles": 120,
                    "per_core_completed": [2, 2],
                    "h2c_bytes": 4100,
                    "c2h_bytes": 2200,
                },
            ]
            backend = _FakeChatBackend(manifest, telemetry_seq=tele_seq)
            parser = build_unified_arg_parser()
            json_out = tmp / "chat_report.json"

            def _factory(args, cfg: ChatConfig) -> BaseChatSession:
                return BaseChatSession(
                    args.bundle_dir,
                    args.plugin,
                    args.uri,
                    engine="ort-fake",
                    backend=backend,
                    config=cfg,
                )

            with contextlib.redirect_stdout(io.StringIO()):
                rc = run_chat_cli(
                    _factory,
                    parser,
                    [
                        "--bundle-dir",
                        str(bundle_dir),
                        "--plugin",
                        str(tmp / "missing_plugin.so"),
                        "--hw-dir",
                        str(hw_dir),
                        "--turn",
                        "hi there",
                        "--json-out",
                        str(json_out),
                    ],
                )
            self.assertEqual(rc, 0)
            rep = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(rep["bundle_dir"], "chat_bundle")
            self.assertEqual(rep["hw_fingerprint"]["bitstream_sha256"], hw_meta["bitstream_sha256"])
            self.assertEqual(rep["hw_fingerprint"]["num_cores"], 2)
            self.assertEqual(rep["final_stats"]["hw_fingerprint"], rep["hw_fingerprint"])
            self.assertEqual(rep["final_stats"]["hw_session"]["h2c_bytes"], 4000)
            self.assertEqual(rep["final_stats"]["hw_session"]["c2h_bytes"], 2000)
            turn_ev = [e for e in rep["events"] if "generated_ids" in e][0]
            self.assertEqual(turn_ev["hw_telemetry"]["h2c_bytes"], 4000)
            self.assertEqual(turn_ev["hw_telemetry"]["c2h_bytes"], 2000)
            self.assertEqual(turn_ev["hw_telemetry"]["stall_cycles"], 120)
            _assert_no_absolute_paths(self, rep, forbidden_roots=(tmp, _REPO_ROOT))

    def test_import_isolation_and_no_targets_import(self) -> None:
        llm_dir = _REPO_ROOT / "software" / "llm"
        targets = (
            "common/telemetry.py",
            "common/streaming.py",
            "common/quant_compile.py",
            "backend/ort.py",
            "frontend/cli.py",
        )

        for rel_path in targets:
            src = (llm_dir / rel_path).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel_path)
            imports: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module)
            for imp in imports:
                self.assertFalse(
                    imp == "targets" or imp.startswith("targets.") or ".targets" in imp,
                    f"{rel_path} must never import targets/: {imp}",
                )
            llm_subpkgs = {
                imp.split(".")[3]
                for imp in imports
                if imp.startswith("litenpu.software.llm.") and len(imp.split(".")) >= 4
            }
            if rel_path in ("common/telemetry.py", "common/streaming.py"):
                self.assertEqual(llm_subpkgs, set(), f"{rel_path} must stay a leaf module: {llm_subpkgs}")
                for imp in imports:
                    self.assertNotIn("onnxruntime", imp)
            elif rel_path == "common/quant_compile.py":
                self.assertTrue(
                    llm_subpkgs.issubset({"common"}),
                    f"unexpected {rel_path} subpackage imports: {llm_subpkgs}",
                )
                for imp in imports:
                    self.assertNotIn("onnxruntime_genai", imp)
            elif rel_path == "backend/ort.py":
                for imp in imports:
                    self.assertNotIn("genai", imp)
            elif rel_path == "frontend/cli.py":
                for imp in imports:
                    self.assertNotIn("onnxruntime", imp)


if __name__ == "__main__":
    unittest.main()
