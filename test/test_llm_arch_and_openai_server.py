#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Architecture, registry, multi-slot KV cache, and OpenAI FastAPI server tests.

Covers the refactored `software/llm/` 4-layer architecture:
  1. Acyclic DAG & strict lazy import isolation (AST + fresh-interpreter checks).
  2. Model adapter hierarchy, prompt rendering across all 9 families, vision
     attachment, and dynamic registration/unregistration.
  3. Backend & frontend class hierarchies and dynamic registries.
  4. Multi-slot host-RAM LRU KV/state prefix cache (`HostLruKvCachePool` +
     `OrtKvSlotState` + `OpenAIServerService`) with interleaved multi-user turns,
     non-destructive prefix forking, LRU/RAM eviction, hybrid GDN safety, and
     stateless (`max_kv_slots=0`) mode.
  5. OpenAI-compatible FastAPI server (`/health`, `/v1/models`,
     `/v1/chat/completions`, `/v1/completions`, SSE streaming + `include_usage`,
     `<think>...</think>` reasoning separation, multimodal base64 `image_url`,
     Bearer auth) via `TestClient` and a real ephemeral `uvicorn` socket test.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from typing import Any, Callable, Mapping, Sequence
import zlib

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LLM_DIR = _REPO_ROOT / "software" / "llm"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _make_minimal_png_bytes(width: int = 2, height: int = 2) -> bytes:
    """Create a valid minimal RGB PNG byte buffer using Python stdlib only."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + (b"\x10\x80\xf0" * width) for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )


def _make_png_data_uri(width: int = 2, height: int = 2) -> str:
    b64 = base64.b64encode(_make_minimal_png_bytes(width, height)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_sse_lines(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse OpenAI SSE response body into `(json_frames, saw_done_marker)`."""
    frames: list[dict[str, Any]] = []
    saw_done = False
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        frames.append(json.loads(payload))
    return frames, saw_done


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _prefix_checksum(ids: Sequence[int]) -> float:
    """Deterministic float fingerprint of a token prefix for KV integrity checks."""
    digest = hashlib.sha256(bytes(int(x) & 0xFF for x in ids)).digest()
    return float(int.from_bytes(digest[:4], "little") % 100000)


# --------------------------------------------------------------------------- #
# Deterministic Stateful Fake Multi-Turn Backend                              #
# --------------------------------------------------------------------------- #


from litenpu.software.llm.backend.base import BaseMultiTurnBackend, ChatImageRecord
from litenpu.software.llm.backend.ort import OrtKvSlotState
from litenpu.software.llm.frontend.openai_server import _ServerRuntimeConfig


class _FakeStatefulKvBackend(BaseMultiTurnBackend):
    """Deterministic stateful fake `BaseMultiTurnBackend` with real numpy KV arrays.

    * Uses byte-level tokenization (`b + 1` for each UTF-8 byte) so shared prompt
      prefixes produce exact shared integer token-ID prefixes.
    * Stores real `np.ndarray` KV tensors (`(1, 2, seq_len, kv_dim)`, float32)
      encoding each position's token ID and cumulative prefix checksum, proving
      zero cross-user KV contamination across interleaved slots and forks.
    * Supports configurable `has_fixed_states`, `supports_vision`, custom
      `reply_fn(full_text, images, call_idx)`, and chunked streaming via `on_delta`.
    """

    supports_kv_slot_export: bool = True
    engine: str = "ort"

    def __init__(
        self,
        *,
        kv_dim: int = 8,
        has_fixed_states: bool = False,
        supports_vision: bool = False,
        reply_fn: Callable[[str, list[ChatImageRecord], int], str] | None = None,
        chunk_size: int = 6,
    ) -> None:
        self.kv_dim = int(kv_dim)
        self.has_fixed_states = bool(has_fixed_states)
        self._supports_vision = bool(supports_vision)
        self._reply_fn = reply_fn
        self._chunk_size = max(1, int(chunk_size))

        self.manifest: dict[str, Any] = {"source_model_id": "fake/litenpu-test-model"}
        self.device_name: str = "mock-fpga-0"
        self.vram_allocated_mib: float = 16.0
        self.cfg = _ServerRuntimeConfig()
        self.rng = np.random.default_rng(42)

        self.cached_ids: list[int] = []
        self.pending_ids: list[int] = []
        self.past_kv: dict[str, np.ndarray] = {}
        self.mm_token_type_ids: list[int] = []
        self.image_signatures: tuple[str, ...] = ()
        self.rope_delta: int = 0

        self.calls: list[dict[str, Any]] = []
        self.prepared_images_log: list[list[ChatImageRecord]] = []
        self.import_calls: list[dict[str, Any]] = []
        self.reset_count: int = 0
        self.closed: bool = False

    def close(self) -> None:
        self.closed = True

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        return {"device": self.device_name, "calls": len(self.calls)}

    def encode(self, text: str) -> list[int]:
        return [int(b) + 1 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        raw = bytes(max(0, min(255, int(t) - 1)) for t in ids)
        return raw.decode("utf-8", errors="replace")

    def token_to_id(self, tok_str: str) -> int | None:
        enc = self.encode(tok_str)
        return enc[0] if len(enc) == 1 else None

    def kv_token_count(self) -> int:
        return len(self.cached_ids) + len(self.pending_ids)

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        if turn_end_tok_id is None:
            return False
        full = self.cached_ids + self.pending_ids
        return bool(full and full[-1] == turn_end_tok_id)

    def kv_stats(self) -> dict[str, Any]:
        nbytes = sum(int(arr.nbytes) for arr in self.past_kv.values())
        return {
            "cached_tokens": len(self.cached_ids),
            "pending_tokens": len(self.pending_ids),
            "ram_mib": round(nbytes / (1024 * 1024), 4),
            "dtype": "float32",
        }

    def snapshot(self) -> tuple[int, list[int]]:
        return (len(self.cached_ids), list(self.pending_ids))

    def can_rollback(self, snap: Any) -> bool:
        return bool(snap and int(snap[0]) >= 0)

    def rollback(self, snap: Any) -> None:
        keep_len, pend = int(snap[0]), list(snap[1])
        self.cached_ids = self.cached_ids[:keep_len]
        self.pending_ids = pend
        if self.past_kv:
            self.past_kv = {
                k: v[:, :, :keep_len, :].copy() for k, v in self.past_kv.items()
            }

    def reset(self) -> None:
        self.reset_count += 1
        self.cached_ids = []
        self.pending_ids = []
        self.past_kv = {}
        self.mm_token_type_ids = []
        self.image_signatures = ()
        self.rope_delta = 0

    def rebuild_from_ids(
        self,
        full_ids: list[int],
        *,
        images: Sequence[Any] | None = None,
    ) -> None:
        del images
        self.reset()
        self._append_tokens_to_kv(list(full_ids))

    def image_support(self) -> dict[str, Any]:
        if self._supports_vision:
            return {"supported": True, "reason": None, "engine": "fake-vision"}
        return {"supported": False, "reason": "fake backend has vision disabled"}

    def prepare_images(
        self,
        images: Sequence[Any],
        *,
        max_pixels: int | None = None,
    ) -> list[ChatImageRecord]:
        items = list(images)
        if not items:
            return []
        if not self._supports_vision:
            raise ValueError("vision input unavailable on this fake backend")
        records: list[ChatImageRecord] = []
        for idx, item in enumerate(items):
            key = hashlib.sha256(str(item).encode("utf-8")).hexdigest()[:12]
            records.append(
                ChatImageRecord(
                    path=str(item)[:64],
                    orig_height=2,
                    orig_width=2,
                    resized_height=2,
                    resized_width=2,
                    grid_h=1,
                    grid_w=1,
                    grid_thw=(1, 1, 1),
                    visual_tokens=4,
                    max_pixels_used=int(max_pixels or 4),
                    feature_key=f"fake-img-{idx}-{key}",
                )
            )
        self.prepared_images_log.append(records)
        return records

    def _build_kv_rows(self, prefix_before: list[int], new_tokens: list[int]) -> tuple[np.ndarray, np.ndarray]:
        n = len(new_tokens)
        k_arr = np.zeros((1, 2, n, self.kv_dim), dtype=np.float32)
        v_arr = np.zeros((1, 2, n, self.kv_dim), dtype=np.float32)
        running = list(prefix_before)
        for i, tok in enumerate(new_tokens):
            running.append(int(tok))
            k_arr[:, :, i, 0] = float(tok)
            v_arr[:, :, i, 0] = _prefix_checksum(running)
        return k_arr, v_arr

    def _append_tokens_to_kv(self, new_tokens: list[int]) -> None:
        if not new_tokens:
            return
        k_new, v_new = self._build_kv_rows(self.cached_ids, new_tokens)
        if not self.past_kv:
            self.past_kv = {"present.0.key": k_new, "present.0.value": v_new}
        else:
            self.past_kv = {
                "present.0.key": np.concatenate(
                    [self.past_kv["present.0.key"], k_new], axis=2
                ),
                "present.0.value": np.concatenate(
                    [self.past_kv["present.0.value"], v_new], axis=2
                ),
            }
        self.cached_ids.extend(int(t) for t in new_tokens)
        self.mm_token_type_ids.extend([0] * len(new_tokens))

    def verify_kv_integrity(self) -> None:
        """Assert that every cached KV slot matches `self.cached_ids` with zero corruption."""
        n = len(self.cached_ids)
        if n == 0:
            return
        k = self.past_kv["present.0.key"]
        v = self.past_kv["present.0.value"]
        assert k.shape[2] == n and v.shape[2] == n, (
            f"KV shape mismatch: k={k.shape}, v={v.shape}, len(cached_ids)={n}"
        )
        for i in range(n):
            expected_tok = float(self.cached_ids[i])
            expected_chk = _prefix_checksum(self.cached_ids[: i + 1])
            assert float(k[0, 0, i, 0]) == expected_tok, (
                f"KV key token mismatch at pos {i}: got {k[0, 0, i, 0]} != {expected_tok}"
            )
            assert float(v[0, 0, i, 0]) == expected_chk, (
                f"KV value checksum mismatch at pos {i}: got {v[0, 0, i, 0]} != {expected_chk}"
            )

    def export_kv_slot(
        self,
        *,
        copy_arrays: bool = True,
        image_signatures: Sequence[str] = (),
    ) -> OrtKvSlotState:
        self.verify_kv_integrity()
        kv_out = {
            k: (v.copy() if copy_arrays else v) for k, v in self.past_kv.items()
        }
        nbytes = sum(int(arr.nbytes) for arr in kv_out.values())
        return OrtKvSlotState(
            past_kv=kv_out,
            cached_ids=list(self.cached_ids),
            pending_ids=list(self.pending_ids),
            mm_token_type_ids=list(self.mm_token_type_ids),
            cached_grids=(),
            cached_image_features=(),
            image_signatures=tuple(str(s) for s in image_signatures),
            rope_delta=int(self.rope_delta),
            has_fixed_states=bool(self.has_fixed_states),
            nbytes=nbytes,
        )

    def import_kv_slot(
        self,
        slot: OrtKvSlotState,
        *,
        truncate_len: int | None = None,
        copy_arrays: bool = True,
    ) -> None:
        keep = (
            len(slot.cached_ids)
            if truncate_len is None
            else min(int(truncate_len), len(slot.cached_ids))
        )
        if self.has_fixed_states and keep < len(slot.cached_ids):
            raise ValueError("Cannot truncate fixed recurrent states mid-sequence.")
        self.cached_ids = list(slot.cached_ids[:keep])
        self.pending_ids = []
        self.mm_token_type_ids = list(slot.mm_token_type_ids[:keep])
        self.image_signatures = tuple(slot.image_signatures)
        self.rope_delta = int(slot.rope_delta)
        self.past_kv = {
            k: (v[:, :, :keep, :].copy() if copy_arrays else v[:, :, :keep, :])
            for k, v in slot.past_kv.items()
        }
        self.verify_kv_integrity()
        self.import_calls.append(
            {
                "imported_len": keep,
                "slot_cached_len": len(slot.cached_ids),
                "imported_ids": list(self.cached_ids),
            }
        )

    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
        images: Sequence[Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        del stop_strings, stream
        self.verify_kv_integrity()
        cached_before = len(self.cached_ids)
        prefix_ids_before = list(self.cached_ids)

        # Prefill delta_ids into the KV arrays.
        self._append_tokens_to_kv(list(delta_ids))
        full_prompt_text = self.decode(self.cached_ids)
        img_recs = list(images) if images else []
        call_idx = len(self.calls)

        if self._reply_fn is not None:
            reply_text = self._reply_fn(full_prompt_text, img_recs, call_idx)
        else:
            chk = int(_prefix_checksum(self.cached_ids))
            reply_text = f"reply[{call_idx}|chk={chk}|imgs={len(img_recs)}]"

        gen_ids = self.encode(reply_text)
        max_new = int(getattr(self.cfg, "max_new_tokens", 256))
        stopped_by_eos = True
        if len(gen_ids) > max_new:
            gen_ids = gen_ids[:max_new]
            reply_text = self.decode(gen_ids)
            stopped_by_eos = False

        # Append generated tokens into KV arrays.
        self._append_tokens_to_kv(gen_ids)
        self.verify_kv_integrity()

        if on_delta is not None and reply_text:
            for i in range(0, len(reply_text), self._chunk_size):
                on_delta(reply_text[i : i + self._chunk_size])

        self.calls.append(
            {
                "call_idx": call_idx,
                "cached_before": cached_before,
                "prefix_ids_before": prefix_ids_before,
                "delta_len": len(delta_ids),
                "delta_ids": list(delta_ids),
                "full_len_after": len(self.cached_ids),
                "images_count": len(img_recs),
                "reply_text": reply_text,
            }
        )
        return {
            "response": reply_text,
            "generated_ids": gen_ids,
            "prefill_new_tokens": len(delta_ids),
            "stopped_by_eos": stopped_by_eos,
        }


# --------------------------------------------------------------------------- #
# Section 1: Acyclic DAG & Lazy Import Isolation                              #
# --------------------------------------------------------------------------- #


class TestLlmArchDagAndLazyImports(unittest.TestCase):
    """AST dependency-direction, isolation, and fresh-interpreter lazy import checks."""

    _DELETED_LEGACY_FLAT_STEMS: tuple[str, ...] = (
        "llm_common",
        "chat_common",
        "run_ort_llm_litenpu",
        "run_genai_litenpu",
        "chat_ort_litenpu",
        "chat_genai_litenpu",
        *(f"export_from_{src}" for src in ("hf", "onnx")),
    )

    @staticmethod
    def _mod_name(path: Path) -> str:
        rel = path.relative_to(_LLM_DIR).with_suffix("")
        parts = list(rel.parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(["litenpu", "software", "llm", *parts])

    @staticmethod
    def _pkg_parts(path: Path) -> list[str]:
        rel = path.relative_to(_LLM_DIR).with_suffix("")
        parts = list(rel.parts)
        return ["litenpu", "software", "llm", *parts[:-1]]

    @classmethod
    def _collect_imports(cls, nodes: Sequence[ast.AST], pkg: list[str]) -> set[str]:
        mods: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    base = pkg[: max(0, len(pkg) - (node.level - 1))]
                    if node.module:
                        mods.add(".".join([*base, node.module]))
                        for alias in node.names:
                            mods.add(".".join([*base, node.module, alias.name]))
                    else:
                        for alias in node.names:
                            mods.add(".".join([*base, alias.name]))
                elif node.module:
                    mods.add(node.module)
                    for alias in node.names:
                        mods.add(f"{node.module}.{alias.name}")
        return mods

    @classmethod
    def _iter_top_level_stmts(cls, stmts: Sequence[ast.stmt]) -> list[ast.AST]:
        out: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                out.append(stmt)
            elif isinstance(stmt, (ast.If, ast.Try, ast.With)):
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list):
                        out.extend(cls._iter_top_level_stmts(sub))
                for handler in getattr(stmt, "handlers", []):
                    out.extend(cls._iter_top_level_stmts(handler.body))
        return out

    def test_ast_dag_layer_direction_and_isolation(self) -> None:
        py_files = sorted(p for p in _LLM_DIR.rglob("*.py") if "__pycache__" not in p.parts)
        self.assertGreaterEqual(len(py_files), 20)

        all_mod_names = {self._mod_name(p) for p in py_files}
        imports_by_mod: dict[str, set[str]] = {}
        top_level_edges: dict[str, set[str]] = {}

        for p in py_files:
            mname = self._mod_name(p)
            pkg = self._pkg_parts(p)
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            all_imps = self._collect_imports(list(ast.walk(tree)), pkg)
            top_imps = self._collect_imports(self._iter_top_level_stmts(tree.body), pkg)
            imports_by_mod[mname] = all_imps
            top_level_edges[mname] = {
                imp for imp in top_imps if imp in all_mod_names and imp != mname
            }

        layer_rank = {"common": 0, "model": 1, "backend": 2, "frontend": 3}
        all_layers = set(layer_rank) | {"export"}

        def _layer_of(mod_name: str) -> str | None:
            parts = mod_name.split(".")
            if len(parts) >= 4 and parts[:3] == ["litenpu", "software", "llm"]:
                if parts[3] in all_layers:
                    return parts[3]
            return None

        # 1. Cross-layer DAG across ALL imports (including function-level lazy imports):
        #    common <- model <- backend <- frontend
        #    common <- model <- export (with sole lazy helper export.base -> backend.genai)
        for mod_name, imps in imports_by_mod.items():
            src_layer = _layer_of(mod_name)
            top_imps_for_mod = top_level_edges[mod_name]
            for imp in imps:
                dst_layer = _layer_of(imp)
                if src_layer is not None and dst_layer is not None:
                    if src_layer == "export":
                        self.assertNotEqual(
                            dst_layer,
                            "frontend",
                            f"Layer violation: export module {mod_name} imported frontend {imp}",
                        )
                        if dst_layer == "backend":
                            self.assertEqual(
                                mod_name,
                                "litenpu.software.llm.export.base",
                                f"Only export.base may lazily import backend.genai, got {mod_name} -> {imp}",
                            )
                            self.assertTrue(
                                imp == "litenpu.software.llm.backend.genai"
                                or imp.startswith("litenpu.software.llm.backend.genai."),
                                f"export.base may only import backend.genai helper, got {imp}",
                            )
                            self.assertNotIn(
                                imp,
                                top_imps_for_mod,
                                f"export.base must not import {imp} at top level",
                            )
                    elif dst_layer == "export":
                        self.fail(
                            f"Layer violation: {mod_name} ({src_layer}) must not import export ({imp})"
                        )
                    else:
                        self.assertLessEqual(
                            layer_rank[dst_layer],
                            layer_rank[src_layer],
                            f"Layer violation: {mod_name} ({src_layer}) -> {imp} ({dst_layer})",
                        )

                # Zero imports of `targets` anywhere under software/llm/.
                imp_parts = imp.split(".")
                self.assertFalse(
                    imp_parts[0] == "targets"
                    or (len(imp_parts) >= 2 and imp_parts[:2] == ["litenpu", "targets"]),
                    f"{mod_name} must not import board targets ({imp})",
                )

                # Zero imports of the deleted legacy flat modules.
                for legacy in self._DELETED_LEGACY_FLAT_STEMS:
                    self.assertNotIn(
                        legacy,
                        imp_parts,
                        f"{mod_name} imported deleted legacy module {imp}",
                    )
                # Bare flat `software.llm.qwen35_vision` (replaced by `software.llm.model.qwen35_vision`).
                self.assertFalse(
                    imp == "qwen35_vision"
                    or imp.startswith("qwen35_vision.")
                    or imp == "litenpu.software.llm.qwen35_vision"
                    or imp.startswith("litenpu.software.llm.qwen35_vision.")
                    or imp == "software.llm.qwen35_vision"
                    or imp.startswith("software.llm.qwen35_vision."),
                    f"{mod_name} imported deleted flat qwen35_vision path: {imp}",
                )

        # 1b. Export package dependency isolation (no ORT in lightweight/HF modules, no GenAI/FastAPI anywhere).
        for exp_light in (
            "litenpu.software.llm.export",
            "litenpu.software.llm.export.base",
            "litenpu.software.llm.export.registry",
            "litenpu.software.llm.export.cli",
            "litenpu.software.llm.export.hf_exporter",
        ):
            self.assertIn(exp_light, imports_by_mod)
            for imp in imports_by_mod[exp_light]:
                top_pkg = imp.split(".")[0]
                self.assertNotIn(
                    top_pkg,
                    ("onnxruntime", "onnxruntime_genai", "fastapi", "uvicorn"),
                    f"{exp_light} must not import {imp}",
                )
        for imp in imports_by_mod["litenpu.software.llm.export.onnx_exporter"]:
            top_pkg = imp.split(".")[0]
            self.assertNotIn(
                top_pkg,
                ("onnxruntime_genai", "fastapi", "uvicorn"),
                f"export.onnx_exporter must not import {imp}",
            )

        # 2. Backend ORT vs GenAI strict isolation.
        ort_imps = imports_by_mod["litenpu.software.llm.backend.ort"]
        for imp in ort_imps:
            self.assertNotIn("onnxruntime_genai", imp)
            self.assertFalse(
                imp == "litenpu.software.llm.backend.genai"
                or imp.startswith("litenpu.software.llm.backend.genai."),
                f"backend.ort imported {imp}",
            )

        genai_imps = imports_by_mod["litenpu.software.llm.backend.genai"]
        for imp in genai_imps:
            self.assertFalse(
                imp == "onnxruntime" or imp.startswith("onnxruntime."),
                f"backend.genai imported {imp}",
            )
            self.assertFalse(
                imp == "litenpu.software.llm.backend.ort"
                or imp.startswith("litenpu.software.llm.backend.ort."),
                f"backend.genai imported {imp}",
            )

        # 3. Pure stdlib leaves (`common/telemetry.py`, `common/streaming.py`).
        forbidden_heavy = (
            "numpy",
            "onnx",
            "onnxruntime",
            "onnxruntime_genai",
            "cv2",
            "fastapi",
            "uvicorn",
        )
        for leaf in (
            "litenpu.software.llm.common.telemetry",
            "litenpu.software.llm.common.streaming",
        ):
            self.assertIn(leaf, imports_by_mod)
            for imp in imports_by_mod[leaf]:
                top_pkg = imp.split(".")[0]
                self.assertNotIn(
                    top_pkg,
                    forbidden_heavy,
                    f"Pure stdlib leaf {leaf} imported heavy dep {imp}",
                )

        # 4. Top-level import graph across all non-__init__ files is strictly acyclic.
        non_init = {self._mod_name(p) for p in py_files if p.name != "__init__.py"}
        color: dict[str, int] = {m: 0 for m in non_init}

        def _dfs(u: str) -> None:
            color[u] = 1
            for v in sorted(top_level_edges[u]):
                if v not in non_init:
                    continue
                self.assertNotEqual(color[v], 1, f"Top-level import cycle: {u} -> {v}")
                if color[v] == 0:
                    _dfs(v)
            color[u] = 2

        for mod in sorted(non_init):
            if color[mod] == 0:
                _dfs(mod)

    def _run_fresh_import_probe(self, code: str) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", code, str(_REPO_ROOT)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh-interpreter lazy import probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_fresh_interpreter_lazy_model_import(self) -> None:
        self._run_fresh_import_probe(
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import litenpu.software.llm.model as m; "
            "assert len(m.list_model_adapters()) >= 9; "
            "forbidden = {'cv2', 'onnxruntime', 'onnxruntime_genai', 'fastapi', 'uvicorn'}; "
            "loaded = sorted(k for k in sys.modules if k.split('.')[0] in forbidden); "
            "assert not loaded, f'eager heavy imports in model: {loaded}'"
        )

    def test_fresh_interpreter_lazy_backend_import(self) -> None:
        self._run_fresh_import_probe(
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import litenpu.software.llm.backend as b; "
            "names = b.list_backends(); "
            "assert 'ort' in names and 'genai' in names; "
            "forbidden = {'onnxruntime', 'onnxruntime_genai'}; "
            "loaded = sorted(k for k in sys.modules if k.split('.')[0] in forbidden); "
            "assert not loaded, f'eager backend deps loaded: {loaded}'"
        )

    def test_fresh_interpreter_lazy_frontend_import(self) -> None:
        self._run_fresh_import_probe(
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import litenpu.software.llm.frontend as f; "
            "names = f.list_frontends(); "
            "assert 'cli' in names and 'openai' in names; "
            "forbidden = {'fastapi', 'uvicorn', 'onnxruntime', 'onnxruntime_genai'}; "
            "loaded = sorted(k for k in sys.modules if k.split('.')[0] in forbidden); "
            "assert not loaded, f'eager frontend deps loaded: {loaded}'"
        )

    def test_fresh_interpreter_lazy_export_import(self) -> None:
        self._run_fresh_import_probe(
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import litenpu.software.llm.export as ex; "
            "assert ex.list_exporters() == ['hf', 'onnx'], ex.list_exporters(); "
            "forbidden = {'onnxruntime', 'onnxruntime_genai', 'fastapi', 'uvicorn'}; "
            "loaded = sorted(k for k in sys.modules if k.split('.')[0] in forbidden); "
            "assert not loaded, f'eager export deps loaded: {loaded}'; "
            "assert 'litenpu.software.llm.export.hf_exporter' not in sys.modules; "
            "assert 'litenpu.software.llm.export.onnx_exporter' not in sys.modules"
        )


# --------------------------------------------------------------------------- #
# Section 2: Model Adapter Hierarchy & Registry                               #
# --------------------------------------------------------------------------- #


class TestModelAdapterHierarchyAndRegistry(unittest.TestCase):
    """Verify all 9 concrete model adapters, rendering, vision attachment, and extensibility."""

    EXPECTED_ADAPTERS: tuple[str, ...] = (
        "qwen2.5",
        "qwen3",
        "qwen3.5",
        "gemma",
        "llama3",
        "mistral",
        "zephyr",
        "deepseek",
        "plain",
    )

    def test_all_nine_adapters_registered_and_subclass_base(self) -> None:
        from litenpu.software.llm.model import (
            BaseModelAdapter,
            create_model_adapter,
            get_model_adapter_class,
            list_model_adapters,
        )

        registered = list_model_adapters()
        for name in self.EXPECTED_ADAPTERS:
            self.assertIn(name, registered)
            cls = get_model_adapter_class(name)
            self.assertTrue(issubclass(cls, BaseModelAdapter))
            inst = create_model_adapter(name)
            self.assertIsInstance(inst, BaseModelAdapter)
            self.assertEqual(inst.name, name)

    def test_render_single_turn_and_messages_across_all_families(self) -> None:
        from litenpu.software.llm.model import create_model_adapter

        msgs = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "2+2?"},
        ]

        # Mistral: <s>[INST] system\n\nuser [/INST]assistant</s>[INST] user2 [/INST]
        mistral = create_model_adapter("mistral")
        self.assertEqual(
            mistral.render_single_turn("Hi", system_prompt="Be terse."),
            "<s>[INST] Be terse.\n\nHi [/INST]",
        )
        self.assertEqual(
            mistral.render_messages(msgs),
            "<s>[INST] Be terse.\n\nHi [/INST]Hello</s>[INST] 2+2? [/INST]",
        )

        # Gemma: <bos>, folds system into first user turn, maps assistant -> model.
        gemma = create_model_adapter("gemma")
        g_single = gemma.render_single_turn("Hi", system_prompt="Be terse.")
        self.assertEqual(
            g_single,
            "<bos><start_of_turn>user\nBe terse.\n\nHi<end_of_turn>\n<start_of_turn>model\n",
        )
        g_msgs = gemma.render_messages(msgs)
        self.assertIn("<start_of_turn>model\nHello<end_of_turn>\n", g_msgs)
        self.assertTrue(g_msgs.endswith("<start_of_turn>model\n"))
        self.assertNotIn("<start_of_turn>system", g_msgs)

        # Qwen2.5: non-thinking ChatML.
        q25 = create_model_adapter("qwen2.5")
        self.assertTrue(
            q25.render_single_turn("Hi", system_prompt="Be terse.").endswith(
                "<|im_start|>assistant\n"
            )
        )
        self.assertIn("<|im_start|>assistant\nHello<|im_end|>\n", q25.render_messages(msgs))

        # Qwen3: closed_on_false thinking polarity.
        q3 = create_model_adapter("qwen3")
        self.assertTrue(
            q3.render_single_turn("Hi", enable_thinking=True).endswith(
                "<|im_start|>assistant\n"
            )
        )
        self.assertTrue(
            q3.render_single_turn("Hi", enable_thinking=False).endswith(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        )
        self.assertTrue(
            q3.render_messages(msgs, enable_thinking=False).endswith(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        )

        # Qwen3.5: open_on_true thinking polarity.
        q35 = create_model_adapter("qwen3.5")
        self.assertTrue(
            q35.render_single_turn("Hi", enable_thinking=True).endswith(
                "<|im_start|>assistant\n<think>\n"
            )
        )
        self.assertTrue(
            q35.render_single_turn("Hi", enable_thinking=False).endswith(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        )
        self.assertTrue(
            q35.render_messages(msgs, enable_thinking=True).endswith(
                "<|im_start|>assistant\n<think>\n"
            )
        )

        # Llama3
        llama3 = create_model_adapter("llama3")
        l_single = llama3.render_single_turn("Hi", system_prompt="Be terse.")
        self.assertTrue(l_single.startswith("<|begin_of_text|><|start_header_id|>system"))
        self.assertTrue(l_single.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n"))
        self.assertIn("<|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>", llama3.render_messages(msgs))

        # DeepSeek
        ds = create_model_adapter("deepseek")
        ds_single = ds.render_single_turn("Hi", system_prompt="Be terse.")
        self.assertIn("<｜User｜>Hi<｜Assistant｜>", ds_single)
        ds_msgs = ds.render_messages(msgs)
        self.assertIn("<｜Assistant｜>Hello<｜end▁of▁sentence｜>", ds_msgs)
        self.assertTrue(ds_msgs.endswith("<｜Assistant｜>"))

        # Zephyr
        zephyr = create_model_adapter("zephyr")
        self.assertIn("<|user|>\nHi</s>\n<|assistant|>\n", zephyr.render_single_turn("Hi"))
        self.assertIn("<|assistant|>\nHello</s>\n", zephyr.render_messages(msgs))

        # Plain
        plain = create_model_adapter("plain")
        self.assertEqual(
            plain.render_single_turn("Hi", system_prompt="Be terse."),
            "System: Be terse.\n\nUser: Hi\nAssistant: ",
        )
        self.assertIn("Assistant: Hello\nUser: 2+2?\nAssistant: ", plain.render_messages(msgs))

    def test_qwen35_attaches_vision_adapter(self) -> None:
        from litenpu.software.llm.model import (
            BaseVisionAdapter,
            Qwen35ModelAdapter,
            Qwen35VisionAdapter,
            create_model_adapter,
        )

        adapter = create_model_adapter("qwen3.5")
        self.assertIsInstance(adapter, Qwen35ModelAdapter)
        self.assertIsNotNone(adapter.vision_adapter)
        self.assertIsInstance(adapter.vision_adapter, BaseVisionAdapter)
        self.assertIsInstance(adapter.vision_adapter, Qwen35VisionAdapter)

    def test_custom_model_adapter_register_and_cleanup(self) -> None:
        from litenpu.software.llm.model import (
            BaseModelAdapter,
            create_model_adapter,
            list_model_adapters,
            register_model_adapter,
            registry as model_reg,
        )

        custom_name = "custom_test_toy_v1"
        custom_alias = "toy_alias_v1"

        def _cleanup() -> None:
            model_reg._REGISTRY.pop(custom_name, None)
            for k in [k for k, v in model_reg._ALIASES.items() if v == custom_name]:
                model_reg._ALIASES.pop(k, None)

        self.addCleanup(_cleanup)

        @register_model_adapter
        class _ToyAdapter(BaseModelAdapter):
            name = custom_name
            family = "toy"
            aliases = (custom_alias,)

            @classmethod
            def matches(cls, model_config=None, tokenizer_config=None, tokenizer_chat_template=None) -> int:
                return 0

            def format_assistant_prefix(self, *, enable_thinking=None, effort="off") -> str:
                return "TOY:"

            def render_first_turn(self, system_prompt, user_prompt, *, enable_thinking=None, effort="off", num_images=0) -> str:
                return f"[S:{system_prompt}][U:{user_prompt}]TOY:"

            def render_next_turn(self, user_prompt, *, prev_closed=False, enable_thinking=None, effort="off", num_images=0) -> str:
                return f"[U:{user_prompt}]TOY:"

            def render_messages(self, messages, *, add_generation_prompt=True, enable_thinking=None, effort="off") -> str:
                body = "".join(f"[{m['role']}:{m['content']}]" for m in messages)
                return body + ("TOY:" if add_generation_prompt else "")

        self.assertIn(custom_name, list_model_adapters())
        inst = create_model_adapter(custom_alias)
        self.assertIsInstance(inst, _ToyAdapter)
        self.assertEqual(inst.render_single_turn("ping", system_prompt="sys"), "[S:sys][U:ping]TOY:")

        _cleanup()
        self.assertNotIn(custom_name, list_model_adapters())


# --------------------------------------------------------------------------- #
# Section 3: Backend & Frontend Hierarchies & Registries                      #
# --------------------------------------------------------------------------- #


class TestBackendAndFrontendRegistries(unittest.TestCase):
    """Verify concrete backend/frontend inheritance and dynamic registration."""

    def test_builtin_backend_and_frontend_hierarchies(self) -> None:
        from litenpu.software.llm.backend import (
            BaseLlmRunner,
            BaseMultiTurnBackend,
            get_multiturn_backend_class,
            get_runner_class,
        )
        from litenpu.software.llm.frontend import (
            BaseLlmFrontend,
            get_frontend_class,
        )

        self.assertTrue(issubclass(get_runner_class("ort"), BaseLlmRunner))
        self.assertTrue(issubclass(get_multiturn_backend_class("ort"), BaseMultiTurnBackend))
        self.assertTrue(issubclass(get_runner_class("genai"), BaseLlmRunner))
        self.assertTrue(issubclass(get_multiturn_backend_class("genai"), BaseMultiTurnBackend))

        self.assertTrue(issubclass(get_frontend_class("cli"), BaseLlmFrontend))
        self.assertTrue(issubclass(get_frontend_class("openai"), BaseLlmFrontend))

    def test_dynamic_backend_registration_and_unregistration(self) -> None:
        from litenpu.software.llm.backend import (
            BaseLlmRunner,
            BaseMultiTurnBackend,
            get_multiturn_backend_class,
            get_runner_class,
            list_backends,
            register_backend,
            unregister_backend,
        )

        bname = "custom_dummy_backend"
        self.addCleanup(lambda: unregister_backend(bname))

        class _DummyRunner(BaseLlmRunner):
            engine = bname

            def close(self) -> None:
                pass

            def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                return {"response": f"echo:{prompt}"}

        class _DummyMultiTurn(_FakeStatefulKvBackend):
            engine = bname

        register_backend(
            bname,
            runner_cls=_DummyRunner,
            multiturn_cls=_DummyMultiTurn,
            supports_vision=False,
            supports_kv_slot_export=True,
        )
        self.assertIn(bname, list_backends())
        self.assertIs(get_runner_class(bname), _DummyRunner)
        self.assertIs(get_multiturn_backend_class(bname), _DummyMultiTurn)

        unregister_backend(bname)
        self.assertNotIn(bname, list_backends())

    def test_dynamic_frontend_registration_and_unregistration(self) -> None:
        from litenpu.software.llm.frontend import (
            BaseLlmFrontend,
            create_frontend,
            get_frontend_class,
            list_frontends,
            register_frontend,
            unregister_frontend,
        )

        fname = "custom_dummy_frontend"
        self.addCleanup(lambda: unregister_frontend(fname))

        @register_frontend(fname)
        class _DummyFrontend(BaseLlmFrontend):
            name = fname

            def run(self, args: Any) -> int:
                del args
                return 0

        self.assertIn(fname, list_frontends())
        self.assertIs(get_frontend_class(fname), _DummyFrontend)
        self.assertIsInstance(create_frontend(fname), _DummyFrontend)

        unregister_frontend(fname)
        self.assertNotIn(fname, list_frontends())


# --------------------------------------------------------------------------- #
# Section 4: Multi-Slot Host-RAM LRU KV Cache Pool                            #
# --------------------------------------------------------------------------- #


class TestMultiSlotHostLruKvCache(unittest.TestCase):
    """Verify multi-user prefix reuse, forking, LRU/RAM eviction, GDN safety, and stateless mode."""

    def _make_service(
        self,
        *,
        max_kv_slots: int = 3,
        max_kv_ram_mib: float = 0.0,
        kv_dim: int = 8,
        has_fixed_states: bool = False,
        adapter_name: str = "qwen2.5",
        reply_fn: Callable[[str, list[ChatImageRecord], int], str] | None = None,
    ) -> tuple[Any, _FakeStatefulKvBackend]:
        from litenpu.software.llm.frontend.openai_server import (
            OpenAIServerConfig,
            OpenAIServerService,
        )
        from litenpu.software.llm.model import create_model_adapter

        backend = _FakeStatefulKvBackend(
            kv_dim=kv_dim,
            has_fixed_states=has_fixed_states,
            reply_fn=reply_fn,
        )
        adapter = create_model_adapter(adapter_name)
        cfg = OpenAIServerConfig(
            bundle_dir=_REPO_ROOT,
            model_id="test-model",
            max_kv_slots=max_kv_slots,
            max_kv_ram_mib=max_kv_ram_mib,
        )
        svc = OpenAIServerService(cfg, backend=backend, model_adapter=adapter)
        return svc, backend

    @staticmethod
    def _chat(
        svc: Any,
        messages: list[dict[str, Any]],
        *,
        user: str | None = None,
    ) -> dict[str, Any]:
        from litenpu.software.llm.frontend.openai_server import ChatCompletionRequest

        req = ChatCompletionRequest(model="test-model", messages=messages, user=user)
        prep = svc.prepare_chat_request(req)
        return svc.run_chat_sync(prep)

    def test_interleaved_multi_user_and_unnamed_lcp_zero_contamination(self) -> None:
        svc, backend = self._make_service(max_kv_slots=3)

        # Turn 1 for alice, bob, and an unnamed client (distinct system prompts sharing only ChatML header).
        alice_t1 = [
            {"role": "system", "content": "ALPHA_ALICE_ROLE"},
            {"role": "user", "content": "Hello from Alice"},
        ]
        bob_t1 = [
            {"role": "system", "content": "BETA_BOB_ROLE"},
            {"role": "user", "content": "Hello from Bob"},
        ]
        anon_t1 = [
            {"role": "system", "content": "GAMMA_ANON_ROLE"},
            {"role": "user", "content": "Hello from Anon"},
        ]

        r_a1 = self._chat(svc, alice_t1, user="alice")
        r_b1 = self._chat(svc, bob_t1, user="bob")
        r_u1 = self._chat(svc, anon_t1, user=None)

        chatml_hdr_len = len(backend.encode("<|im_start|>system\n"))
        self.assertEqual(r_a1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(r_b1["usage"]["prompt_tokens_details"]["cached_tokens"], chatml_hdr_len)
        self.assertEqual(r_u1["usage"]["prompt_tokens_details"]["cached_tokens"], chatml_hdr_len)
        self.assertEqual(svc.kv_pool.stats()["active_slots"], 3)

        a1_ans = r_a1["choices"][0]["message"]["content"]
        b1_ans = r_b1["choices"][0]["message"]["content"]
        u1_ans = r_u1["choices"][0]["message"]["content"]
        a1_full_len = r_a1["usage"]["total_tokens"]
        b1_full_len = r_b1["usage"]["total_tokens"]
        u1_full_len = r_u1["usage"]["total_tokens"]

        # Turn 2 interleaved: bob -> alice -> unnamed.
        bob_t2 = bob_t1 + [
            {"role": "assistant", "content": b1_ans},
            {"role": "user", "content": "Bob follow-up"},
        ]
        alice_t2 = alice_t1 + [
            {"role": "assistant", "content": a1_ans},
            {"role": "user", "content": "Alice follow-up"},
        ]
        anon_t2 = anon_t1 + [
            {"role": "assistant", "content": u1_ans},
            {"role": "user", "content": "Anon follow-up"},
        ]

        r_b2 = self._chat(svc, bob_t2, user="bob")
        r_a2 = self._chat(svc, alice_t2, user="alice")
        r_u2 = self._chat(svc, anon_t2, user=None)

        # Each user hits their own exact Turn-1 KV prefix and prefills ONLY the Turn-2 delta.
        self.assertEqual(r_b2["usage"]["prompt_tokens_details"]["cached_tokens"], b1_full_len)
        self.assertEqual(r_a2["usage"]["prompt_tokens_details"]["cached_tokens"], a1_full_len)
        self.assertEqual(r_u2["usage"]["prompt_tokens_details"]["cached_tokens"], u1_full_len)

        self.assertEqual(
            backend.calls[3]["delta_len"],
            r_b2["usage"]["prompt_tokens"] - b1_full_len,
        )
        self.assertEqual(
            backend.calls[4]["delta_len"],
            r_a2["usage"]["prompt_tokens"] - a1_full_len,
        )
        self.assertEqual(
            backend.calls[5]["delta_len"],
            r_u2["usage"]["prompt_tokens"] - u1_full_len,
        )

        # Verify zero cross-user KV state contamination by inspecting imported prefix text.
        self.assertIn("BETA_BOB_ROLE", backend.decode(backend.calls[3]["prefix_ids_before"]))
        self.assertNotIn("ALPHA_ALICE", backend.decode(backend.calls[3]["prefix_ids_before"]))
        self.assertIn("ALPHA_ALICE_ROLE", backend.decode(backend.calls[4]["prefix_ids_before"]))
        self.assertNotIn("BETA_BOB", backend.decode(backend.calls[4]["prefix_ids_before"]))
        self.assertIn("GAMMA_ANON_ROLE", backend.decode(backend.calls[5]["prefix_ids_before"]))
        self.assertNotIn("ALPHA_ALICE", backend.decode(backend.calls[5]["prefix_ids_before"]))

    def test_nondestructive_shared_system_prompt_forking(self) -> None:
        svc, _backend = self._make_service(max_kv_slots=4)
        shared_sys = "You are a deeply detailed domain expert for LiteNPU FPGA accelerators."

        alice_t1 = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Alice asks a long question about TileEngine DMA bursts."},
        ]
        r_a1 = self._chat(svc, alice_t1, user="alice")
        a1_ans = r_a1["choices"][0]["message"]["content"]
        a1_full_len = r_a1["usage"]["total_tokens"]

        # Bob shares the exact system prompt prefix, forcing a fork off Alice's slot.
        bob_t1 = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Bob asks a totally different question about VexRiscv."},
        ]
        r_b1 = self._chat(svc, bob_t1, user="bob")
        bob_cached = r_b1["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(bob_cached, len(shared_sys))
        self.assertLess(bob_cached, a1_full_len)

        stats_after_fork = svc.kv_pool.stats()
        self.assertGreaterEqual(stats_after_fork["forks"], 1)
        self.assertEqual(stats_after_fork["active_slots"], 2)

        # Alice's original slot MUST remain intact so Alice's Turn 2 hits her FULL Turn-1 KV length.
        alice_t2 = alice_t1 + [
            {"role": "assistant", "content": a1_ans},
            {"role": "user", "content": "Alice continues her conversation."},
        ]
        r_a2 = self._chat(svc, alice_t2, user="alice")
        self.assertEqual(
            r_a2["usage"]["prompt_tokens_details"]["cached_tokens"],
            a1_full_len,
        )

    def test_lru_eviction_max_kv_slots_two(self) -> None:
        svc, _backend = self._make_service(max_kv_slots=2)

        a_t1 = [{"role": "system", "content": "SA"}, {"role": "user", "content": "UA1"}]
        b_t1 = [{"role": "system", "content": "SB"}, {"role": "user", "content": "UB1"}]
        c_t1 = [{"role": "system", "content": "SC"}, {"role": "user", "content": "UC1"}]

        r_a1 = self._chat(svc, a_t1, user="alice")
        r_b1 = self._chat(svc, b_t1, user="bob")
        r_c1 = self._chat(svc, c_t1, user="charlie")

        st = svc.kv_pool.stats()
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["active_slots"], 2)

        # Bob and Charlie should hit; Alice was evicted and must miss.
        b_t2 = b_t1 + [
            {"role": "assistant", "content": r_b1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "UB2"},
        ]
        c_t2 = c_t1 + [
            {"role": "assistant", "content": r_c1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "UC2"},
        ]
        a_t2 = a_t1 + [
            {"role": "assistant", "content": r_a1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "UA2"},
        ]

        r_b2 = self._chat(svc, b_t2, user="bob")
        r_c2 = self._chat(svc, c_t2, user="charlie")
        self.assertGreater(r_b2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertGreater(r_c2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # Touching Bob & Charlie kept them; Alice's Turn-2 must have cached_tokens == 0
        # (unless it accidentally shared the leading `<|im_start|>system\n` header —
        # use distinct user prompts with plain adapter? Wait: ChatML shares `<|im_start|>system\n`!).
        # Verify via direct pool test with disjoint prefixes AND check slot owners cleanly.
        self.assertLess(
            self._chat(svc, a_t2, user="alice")["usage"]["prompt_tokens_details"]["cached_tokens"],
            r_a1["usage"]["total_tokens"],
        )

    def test_lru_eviction_disjoint_prefixes_exact_miss(self) -> None:
        from litenpu.software.llm.frontend.kv_cache_pool import HostLruKvCachePool

        pool = HostLruKvCachePool(max_slots=2)

        def _make_slot(ids: list[int], nbytes: int = 1024) -> OrtKvSlotState:
            return OrtKvSlotState(
                past_kv={},
                cached_ids=list(ids),
                pending_ids=[],
                mm_token_type_ids=[0] * len(ids),
                cached_grids=(),
                cached_image_features=(),
                image_signatures=(),
                rope_delta=0,
                has_fixed_states=False,
                nbytes=nbytes,
            )

        pool.commit(_make_slot([10, 11, 12]), user_key="alice")
        pool.commit(_make_slot([20, 21, 22]), user_key="bob")
        pool.commit(_make_slot([30, 31, 32]), user_key="charlie")

        st = pool.stats()
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["active_slots"], 2)

        self.assertIsNotNone(pool.match_prefix([20, 21, 22, 23], user_key="bob"))
        self.assertIsNotNone(pool.match_prefix([30, 31, 32, 33], user_key="charlie"))
        self.assertIsNone(pool.match_prefix([10, 11, 12, 13], user_key="alice"))

    def test_ram_cap_eviction_and_oversized_single_slot_skip(self) -> None:
        from litenpu.software.llm.frontend.kv_cache_pool import HostLruKvCachePool

        pool = HostLruKvCachePool(max_slots=8, max_ram_bytes=2500)

        def _slot(ids: list[int], nbytes: int) -> OrtKvSlotState:
            return OrtKvSlotState(
                past_kv={},
                cached_ids=list(ids),
                pending_ids=[],
                mm_token_type_ids=[0] * len(ids),
                cached_grids=(),
                cached_image_features=(),
                image_signatures=(),
                rope_delta=0,
                has_fixed_states=False,
                nbytes=nbytes,
            )

        # Two 1000B slots fit (2000B <= 2500B).
        self.assertIsNotNone(pool.commit(_slot([1, 2, 3], 1000), user_key="u1"))
        self.assertIsNotNone(pool.commit(_slot([4, 5, 6], 1000), user_key="u2"))
        self.assertEqual(pool.stats()["active_slots"], 2)
        self.assertEqual(pool.stats()["evictions"], 0)

        # Adding a third 1000B slot (3000B > 2500B) evicts u1.
        self.assertIsNotNone(pool.commit(_slot([7, 8, 9], 1000), user_key="u3"))
        st = pool.stats()
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["active_slots"], 2)
        self.assertLessEqual(st["total_nbytes"], 2500)
        self.assertIsNone(pool.match_prefix([1, 2, 3, 99], user_key="u1"))

        # Single slot exceeding max_ram_bytes is skipped cleanly without evicting existing slots.
        skipped_id = pool.commit(_slot([50, 51, 52], 3000), user_key="huge")
        self.assertIsNone(skipped_id)
        self.assertEqual(pool.stats()["active_slots"], 2)
        self.assertIsNotNone(pool.match_prefix([4, 5, 6, 99], user_key="u2"))

    def test_hybrid_gdn_fixed_states_safety(self) -> None:
        svc, backend = self._make_service(max_kv_slots=4, has_fixed_states=True)
        shared_sys = "Hybrid GDN system prompt."

        a_t1 = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "First hybrid turn"},
        ]
        r_a1 = self._chat(svc, a_t1, user="alice")
        a1_ans = r_a1["choices"][0]["message"]["content"]
        a1_full_len = r_a1["usage"]["total_tokens"]

        # Exact continuation MUST hit safely.
        a_t2 = a_t1 + [
            {"role": "assistant", "content": a1_ans},
            {"role": "user", "content": "Second hybrid turn"},
        ]
        r_a2 = self._chat(svc, a_t2, user="alice")
        self.assertEqual(
            r_a2["usage"]["prompt_tokens_details"]["cached_tokens"],
            a1_full_len,
        )

        # Proper-prefix mid-sequence match (different user sharing only system prompt)
        # MUST be rejected safely (cached_tokens == 0, full prefill instead of slicing fixed states).
        b_t1 = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Divergent hybrid turn"},
        ]
        r_b1 = self._chat(svc, b_t1, user="bob")
        self.assertEqual(r_b1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(backend.calls[-1]["delta_len"], r_b1["usage"]["prompt_tokens"])

    def test_stateless_mode_max_kv_slots_zero(self) -> None:
        svc, _backend = self._make_service(max_kv_slots=0)
        t1 = [{"role": "user", "content": "Stateless hello"}]
        r1 = self._chat(svc, t1, user="alice")
        t2 = t1 + [
            {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "Stateless follow-up"},
        ]
        r2 = self._chat(svc, t2, user="alice")

        self.assertEqual(r1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(r2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        st = svc.kv_pool.stats()
        self.assertFalse(st["enabled"])
        self.assertEqual(st["active_slots"], 0)


# --------------------------------------------------------------------------- #
# Section 5: OpenAI FastAPI Server (`TestClient` + Ephemeral `uvicorn`)       #
# --------------------------------------------------------------------------- #


class TestOpenAIServerEndpointsAndUvicorn(unittest.TestCase):
    """Verify FastAPI OpenAI endpoints, SSE, thinking split, multimodal, auth, and live uvicorn."""

    def _build_app(
        self,
        *,
        api_key: str | None = None,
        supports_vision: bool = False,
        adapter_name: str = "qwen2.5",
        max_kv_slots: int = 4,
        reply_fn: Callable[[str, list[ChatImageRecord], int], str] | None = None,
    ) -> tuple[Any, Any, _FakeStatefulKvBackend]:
        from litenpu.software.llm.frontend.openai_server import (
            OpenAIServerConfig,
            OpenAIServerService,
            create_openai_app,
        )
        from litenpu.software.llm.model import create_model_adapter

        backend = _FakeStatefulKvBackend(
            supports_vision=supports_vision,
            reply_fn=reply_fn,
            chunk_size=5,
        )
        adapter = create_model_adapter(adapter_name)
        cfg = OpenAIServerConfig(
            bundle_dir=_REPO_ROOT,
            model_id="litenpu-demo-model",
            api_key=api_key,
            max_kv_slots=max_kv_slots,
        )
        svc = OpenAIServerService(cfg, backend=backend, model_adapter=adapter)
        app = create_openai_app(svc)
        return app, svc, backend

    def test_health_models_and_404(self) -> None:
        from fastapi.testclient import TestClient

        app, _svc, _backend = self._build_app()
        with TestClient(app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            h_json = h.json()
            self.assertEqual(h_json["status"], "ok")
            self.assertEqual(h_json["model_id"], "litenpu-demo-model")
            self.assertIn("kv_cache", h_json)
            self.assertEqual(h_json["kv_cache"]["max_slots"], 4)

            m_list = client.get("/v1/models")
            self.assertEqual(m_list.status_code, 200)
            self.assertEqual(m_list.json()["object"], "list")
            self.assertEqual(len(m_list.json()["data"]), 1)
            self.assertEqual(m_list.json()["data"][0]["id"], "litenpu-demo-model")

            m_one = client.get("/v1/models/litenpu-demo-model")
            self.assertEqual(m_one.status_code, 200)
            self.assertEqual(m_one.json()["id"], "litenpu-demo-model")

            m_404 = client.get("/v1/models/does-not-exist")
            self.assertEqual(m_404.status_code, 404)
            self.assertEqual(m_404.json()["error"]["code"], "model_not_found")

    def test_chat_completions_sync_sse_and_prefix_cache(self) -> None:
        from fastapi.testclient import TestClient

        app, _svc, _backend = self._build_app(
            reply_fn=lambda _txt, _imgs, idx: f"answer-turn-{idx}"
        )
        with TestClient(app) as client:
            msgs1 = [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hello world"},
            ]
            r1 = client.post(
                "/v1/chat/completions",
                json={"model": "litenpu-demo-model", "messages": msgs1, "user": "u1"},
            )
            self.assertEqual(r1.status_code, 200)
            j1 = r1.json()
            self.assertEqual(j1["object"], "chat.completion")
            self.assertEqual(j1["choices"][0]["message"]["content"], "answer-turn-0")
            self.assertEqual(j1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # Turn 2 over SSE with include_usage=True -> prefix hit + usage chunk + [DONE].
            msgs2 = msgs1 + [
                {"role": "assistant", "content": "answer-turn-0"},
                {"role": "user", "content": "Follow up"},
            ]
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "litenpu-demo-model",
                    "messages": msgs2,
                    "user": "u1",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("text/event-stream", r2.headers.get("content-type", ""))
            frames, saw_done = _parse_sse_lines(r2.text)
            self.assertTrue(saw_done)
            self.assertTrue(all(f["object"] == "chat.completion.chunk" for f in frames))

            streamed_content = "".join(
                c["delta"].get("content", "")
                for f in frames
                for c in f.get("choices", [])
            )
            self.assertEqual(streamed_content, "answer-turn-1")

            usage_frames = [f for f in frames if "usage" in f]
            self.assertEqual(len(usage_frames), 1)
            self.assertEqual(usage_frames[0]["choices"], [])
            self.assertEqual(
                usage_frames[0]["usage"]["prompt_tokens_details"]["cached_tokens"],
                j1["usage"]["total_tokens"],
            )

    def test_chat_completions_thinking_separation_sync_and_sse(self) -> None:
        from fastapi.testclient import TestClient

        app, _svc, _backend = self._build_app(
            adapter_name="qwen3.5",
            reply_fn=lambda _txt, _imgs, _idx: "<think>step 1 + step 2</think>42",
        )
        with TestClient(app) as client:
            # Sync
            r_sync = client.post(
                "/v1/chat/completions",
                json={
                    "model": "litenpu-demo-model",
                    "messages": [{"role": "user", "content": "What is 6*7?"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            self.assertEqual(r_sync.status_code, 200)
            msg = r_sync.json()["choices"][0]["message"]
            self.assertEqual(msg["reasoning_content"], "step 1 + step 2")
            self.assertEqual(msg["content"], "42")

            # SSE streaming
            r_sse = client.post(
                "/v1/chat/completions",
                json={
                    "model": "litenpu-demo-model",
                    "messages": [{"role": "user", "content": "What is 6*7?"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": True,
                },
            )
            self.assertEqual(r_sse.status_code, 200)
            frames, saw_done = _parse_sse_lines(r_sse.text)
            self.assertTrue(saw_done)
            reasoning_out = "".join(
                c["delta"].get("reasoning_content", "")
                for f in frames
                for c in f.get("choices", [])
            )
            content_out = "".join(
                c["delta"].get("content", "")
                for f in frames
                for c in f.get("choices", [])
            )
            self.assertEqual(reasoning_out, "step 1 + step 2")
            self.assertEqual(content_out, "42")

    def test_multimodal_base64_image_routing_and_error_guards(self) -> None:
        from fastapi.testclient import TestClient

        data_uri = _make_png_data_uri()

        # 1. Vision-enabled backend accepts base64 data:image/png;base64,... and rejects https://.
        app_vis, _svc_vis, backend_vis = self._build_app(
            supports_vision=True,
            adapter_name="qwen3.5",
            reply_fn=lambda _txt, imgs, _idx: f"saw-{len(imgs)}-image(s)",
        )
        with TestClient(app_vis) as client:
            r_ok = client.post(
                "/v1/chat/completions",
                json={
                    "model": "litenpu-demo-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_uri}},
                                {"type": "text", "text": "Describe this image."},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["choices"][0]["message"]["content"], "saw-1-image(s)")
            self.assertEqual(len(backend_vis.prepared_images_log), 1)

            r_https = client.post(
                "/v1/chat/completions",
                json={
                    "model": "litenpu-demo-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "https://example.com/cat.png"},
                                },
                                {"type": "text", "text": "Describe."},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(r_https.status_code, 400)
            err = r_https.json()["error"]
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertIn("HTTP(S)", err["message"])

        # 2. Vision-disabled backend returns HTTP 400 OpenAI error JSON on base64 image.
        app_novis, _svc_novis, _backend_novis = self._build_app(
            supports_vision=False,
            adapter_name="qwen2.5",
        )
        with TestClient(app_novis) as client:
            r_unsupported = client.post(
                "/v1/chat/completions",
                json={
                    "model": "litenpu-demo-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_uri}},
                                {"type": "text", "text": "Describe."},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(r_unsupported.status_code, 400)
            err = r_unsupported.json()["error"]
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertIn("not supported", err["message"].lower())

    def test_optional_api_key_authentication(self) -> None:
        from fastapi.testclient import TestClient

        secret = "litenpu-secret-key-123"
        app, _svc, _backend = self._build_app(api_key=secret)
        with TestClient(app) as client:
            # /health stays open without Authorization header.
            self.assertEqual(client.get("/health").status_code, 200)

            # /v1/* rejects missing and wrong Bearer tokens with HTTP 401.
            r_missing = client.get("/v1/models")
            self.assertEqual(r_missing.status_code, 401)
            self.assertEqual(r_missing.json()["error"]["type"], "authentication_error")

            r_wrong = client.post(
                "/v1/completions",
                headers={"Authorization": "Bearer wrong-key"},
                json={"model": "litenpu-demo-model", "prompt": "hi"},
            )
            self.assertEqual(r_wrong.status_code, 401)

            # Correct Bearer token succeeds.
            good_hdr = {"Authorization": f"Bearer {secret}"}
            self.assertEqual(client.get("/v1/models", headers=good_hdr).status_code, 200)
            r_ok = client.post(
                "/v1/completions",
                headers=good_hdr,
                json={"model": "litenpu-demo-model", "prompt": "hi"},
            )
            self.assertEqual(r_ok.status_code, 200)

    def test_completions_endpoint_sync_sse_and_prefix_hit(self) -> None:
        from fastapi.testclient import TestClient

        app, _svc, _backend = self._build_app(
            reply_fn=lambda _txt, _imgs, idx: f" world-{idx}"
        )
        with TestClient(app) as client:
            r1 = client.post(
                "/v1/completions",
                json={
                    "model": "litenpu-demo-model",
                    "prompt": "Once upon a time in FPGA land",
                    "user": "writer",
                },
            )
            self.assertEqual(r1.status_code, 200)
            j1 = r1.json()
            self.assertEqual(j1["object"], "text_completion")
            self.assertEqual(j1["choices"][0]["text"], " world-0")
            self.assertEqual(j1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # Extended prompt hits the cached prefix over SSE streaming.
            r2 = client.post(
                "/v1/completions",
                json={
                    "model": "litenpu-demo-model",
                    "prompt": "Once upon a time in FPGA land world-0, then",
                    "user": "writer",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            self.assertEqual(r2.status_code, 200)
            frames, saw_done = _parse_sse_lines(r2.text)
            self.assertTrue(saw_done)
            text_out = "".join(
                c.get("text", "") for f in frames for c in f.get("choices", [])
            )
            self.assertEqual(text_out, " world-1")
            usage_frames = [f for f in frames if "usage" in f]
            self.assertEqual(len(usage_frames), 1)
            self.assertEqual(
                usage_frames[0]["usage"]["prompt_tokens_details"]["cached_tokens"],
                j1["usage"]["total_tokens"],
            )

    def test_real_ephemeral_uvicorn_socket_smoke(self) -> None:
        import httpx
        import uvicorn

        app, _svc, _backend = self._build_app(
            reply_fn=lambda _txt, _imgs, _idx: "socket-stream-ok"
        )
        port = _find_free_port()
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Prevent uvicorn from trying to install POSIX signal handlers in a worker thread.
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 10.0
            while not server.started:
                if not thread.is_alive():
                    self.fail("uvicorn server thread exited before starting")
                if time.monotonic() > deadline:
                    self.fail("timed out waiting for uvicorn server startup")
                time.sleep(0.05)

            with httpx.Client(base_url=base_url, timeout=10.0, trust_env=False) as client:
                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertEqual(r_health.json()["status"], "ok")

                r_models = client.get("/v1/models")
                self.assertEqual(r_models.status_code, 200)
                self.assertEqual(r_models.json()["data"][0]["id"], "litenpu-demo-model")

                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": "litenpu-demo-model",
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    body = "".join(resp.iter_text())

                frames, saw_done = _parse_sse_lines(body)
                self.assertTrue(saw_done)
                streamed = "".join(
                    c["delta"].get("content", "")
                    for f in frames
                    for c in f.get("choices", [])
                )
                self.assertEqual(streamed, "socket-stream-ok")
                self.assertTrue(any("usage" in f for f in frames))
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)
            self.assertFalse(thread.is_alive(), "uvicorn server thread did not shut down cleanly")


# --------------------------------------------------------------------------- #
# Section 6: Exporter Registry, Unified Export CLI & Help Demo Verification   #
# --------------------------------------------------------------------------- #


class TestExporterRegistryCliAndHelpDemos(unittest.TestCase):
    """Verify `software/llm/export/` registry, unified `export_llm` CLI, and `--help` demos."""

    def test_builtin_exporters_and_custom_registration(self) -> None:
        from litenpu.common import HardwareConfig
        from litenpu.software.llm.export import (
            BaseLlmExporter,
            LlmExportOptions,
            create_exporter,
            get_exporter_class,
            get_exporter_spec,
            list_exporters,
            register_exporter,
            unregister_exporter,
        )
        from litenpu.software.llm.export.hf_exporter import HfSafetensorsExporter
        from litenpu.software.llm.export.onnx_exporter import OnnxRewriteExporter

        self.assertEqual(list_exporters(), ["hf", "onnx"])
        self.assertEqual(get_exporter_spec("hf").default_lm_head_dtype, "fp16")
        self.assertEqual(get_exporter_spec("onnx").default_lm_head_dtype, "keep")
        self.assertIs(get_exporter_class("hf"), HfSafetensorsExporter)
        self.assertIs(get_exporter_class("onnx"), OnnxRewriteExporter)
        self.assertTrue(issubclass(HfSafetensorsExporter, BaseLlmExporter))
        self.assertTrue(issubclass(OnnxRewriteExporter, BaseLlmExporter))

        self.assertEqual(HfSafetensorsExporter.resolve_lm_head_dtype(None), "fp16")
        self.assertEqual(HfSafetensorsExporter.resolve_lm_head_dtype("fp16"), "fp16")
        self.assertEqual(HfSafetensorsExporter.resolve_lm_head_dtype("w4"), "w4")
        self.assertEqual(OnnxRewriteExporter.resolve_lm_head_dtype(None), "keep")
        self.assertEqual(OnnxRewriteExporter.resolve_lm_head_dtype("keep"), "keep")
        self.assertEqual(OnnxRewriteExporter.resolve_lm_head_dtype("w4"), "w4")
        with self.assertRaises(ValueError):
            HfSafetensorsExporter.resolve_lm_head_dtype("int8")

        custom_name = "custom_toy_exporter_v1"
        self.addCleanup(unregister_exporter, custom_name)

        @register_exporter(custom_name)
        class _ToyExporter(BaseLlmExporter):
            name = custom_name
            default_lm_head_dtype = "w4"
            description = "Toy custom exporter for unit tests"

            def export(
                self,
                source: Path | str,
                hw_cfg: HardwareConfig,
                out_dir: Path,
                options: LlmExportOptions | None = None,
            ) -> dict[str, Any]:
                return {
                    "exporter": self.name,
                    "source": str(source),
                    "out_dir": str(out_dir),
                    "tile_m": hw_cfg.tile_m,
                    "lm_head_dtype": self.resolve_lm_head_dtype(
                        options.lm_head_dtype if options else None
                    ),
                }

        self.assertEqual(list_exporters(), ["hf", "onnx", custom_name])
        inst = create_exporter(custom_name)
        self.assertIsInstance(inst, _ToyExporter)
        res = inst.export("dummy_src", HardwareConfig(), Path("dummy_out"))
        self.assertEqual(res["exporter"], custom_name)
        self.assertEqual(res["lm_head_dtype"], "w4")

        unregister_exporter(custom_name)
        self.assertEqual(list_exporters(), ["hf", "onnx"])
        with self.assertRaises(KeyError):
            create_exporter(custom_name)
        for builtin_name in ("hf", "onnx"):
            with self.assertRaises(ValueError):
                unregister_exporter(builtin_name)

    def test_export_cli_mutual_exclusion_defaults_and_routing(self) -> None:
        from litenpu.common import HWFeature, HardwareConfig
        from litenpu.software.llm.export import cli as export_cli
        from litenpu.software.llm.export import hf_exporter, onnx_exporter

        parser = export_cli.build_export_arg_parser()
        full_hw = HardwareConfig(features=HWFeature.FULL)

        # 1. Reject neither --from-hf nor --from-onnx.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm_none:
                parser.parse_args(["--hw-dir", "hw_dir"])
        self.assertEqual(cm_none.exception.code, 2)

        # 2. Reject both --from-hf and --from-onnx.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm_both:
                parser.parse_args([
                    "--from-hf", "Qwen/Qwen3.5-0.8B",
                    "--from-onnx", "model.onnx",
                    "--hw-dir", "hw_dir",
                ])
        self.assertEqual(cm_both.exception.code, 2)

        # 3. Reject --from-hf combined with --onnx-subpath.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm_subpath:
                export_cli.main([
                    "--from-hf", "Qwen/Qwen3.5-0.8B",
                    "--onnx-subpath", "onnx/model_q4f16.onnx",
                    "--hw-dir", "hw_dir",
                ])
        self.assertEqual(cm_subpath.exception.code, 2)

        # 4. Local ONNX file routing & default lm_head_dtype='keep'.
        captured_rw_local: dict[str, Any] = {}
        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=full_hw),
            mock.patch.object(
                onnx_exporter,
                "download_hf_onnx_llm",
                side_effect=AssertionError("should not download local .onnx"),
            ),
            mock.patch.object(
                onnx_exporter,
                "rewrite_onnx_llm_bundle",
                side_effect=lambda **kw: captured_rw_local.update(kw) or {},
            ),
        ):
            rc = export_cli.main(["--from-onnx", "local_model.onnx", "--hw-dir", "hw_dir"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured_rw_local["onnx_path"], Path("local_model.onnx"))
        self.assertEqual(captured_rw_local["lm_head_dtype"], "keep")
        self.assertIsNone(captured_rw_local["repo_id"])

        # 5. Local ONNX directory routing (auto-resolves onnx/model_q4f16.onnx).
        with tempfile.TemporaryDirectory() as tmpd:
            local_onnx_dir = Path(tmpd)
            onnx_file = local_onnx_dir / "onnx" / "model_q4f16.onnx"
            onnx_file.parent.mkdir(parents=True, exist_ok=True)
            onnx_file.write_bytes(b"")
            captured_rw_dir: dict[str, Any] = {}
            with (
                mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=full_hw),
                mock.patch.object(
                    onnx_exporter,
                    "download_hf_onnx_llm",
                    side_effect=AssertionError("should not download local ONNX directory"),
                ),
                mock.patch.object(
                    onnx_exporter,
                    "rewrite_onnx_llm_bundle",
                    side_effect=lambda **kw: captured_rw_dir.update(kw) or {},
                ),
            ):
                rc = export_cli.main(["--from-onnx", str(local_onnx_dir), "--hw-dir", "hw_dir"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured_rw_dir["onnx_path"], onnx_file)
            self.assertEqual(captured_rw_dir["tokenizer_dir"], local_onnx_dir)
            self.assertIsNone(captured_rw_dir["repo_id"])
            self.assertEqual(captured_rw_dir["lm_head_dtype"], "keep")

        # 6. Hub ONNX repo ID routing -> calls download_hf_onnx_llm with onnx_subpath.
        captured_rw_hub: dict[str, Any] = {}
        dl_onnx_calls: list[dict[str, Any]] = []

        def _fake_dl_onnx(repo_id: str, dst_dir: Path, **kw: Any) -> Path:
            dl_onnx_calls.append({"repo_id": repo_id, "dst_dir": dst_dir, **kw})
            return dst_dir / "onnx" / "model_q4f16.onnx"

        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=full_hw),
            mock.patch.object(onnx_exporter, "download_hf_onnx_llm", side_effect=_fake_dl_onnx),
            mock.patch.object(
                onnx_exporter,
                "rewrite_onnx_llm_bundle",
                side_effect=lambda **kw: captured_rw_hub.update(kw) or {},
            ),
        ):
            rc = export_cli.main([
                "--from-onnx", "onnx-community/Qwen3.5-0.8B-ONNX",
                "--onnx-subpath", "onnx/model_q4f16.onnx",
                "--hw-dir", "hw_dir",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(len(dl_onnx_calls), 1)
        self.assertEqual(dl_onnx_calls[0]["repo_id"], "onnx-community/Qwen3.5-0.8B-ONNX")
        self.assertEqual(dl_onnx_calls[0]["onnx_subpath"], "onnx/model_q4f16.onnx")
        self.assertEqual(captured_rw_hub["repo_id"], "onnx-community/Qwen3.5-0.8B-ONNX")
        self.assertEqual(captured_rw_hub["lm_head_dtype"], "keep")

        # 7. Local HF SafeTensors directory routing & default lm_head_dtype='fp16'.
        captured_hf_local: dict[str, Any] = {}
        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=full_hw),
            mock.patch.object(
                hf_exporter,
                "download_hf_model",
                side_effect=AssertionError("should not download local HF dir"),
            ),
            mock.patch.object(
                hf_exporter,
                "export_llm_bundle",
                side_effect=lambda **kw: captured_hf_local.update(kw) or {},
            ),
        ):
            rc = export_cli.main(["--from-hf", "local_hf_dir", "--hw-dir", "hw_dir"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured_hf_local["model_dir"], Path("local_hf_dir"))
        self.assertEqual(captured_hf_local["lm_head_dtype"], "fp16")
        self.assertIsNone(captured_hf_local["repo_id"])

        # 8. Hub HF SafeTensors repo ID routing & explicit --lm-head-dtype w4 override.
        captured_hf_hub: dict[str, Any] = {}
        dl_hf_calls: list[dict[str, Any]] = []

        def _fake_dl_hf(repo_id: str, dst_dir: Path, **kw: Any) -> Path:
            dl_hf_calls.append({"repo_id": repo_id, "dst_dir": dst_dir, **kw})
            return dst_dir

        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=full_hw),
            mock.patch.object(hf_exporter, "download_hf_model", side_effect=_fake_dl_hf),
            mock.patch.object(
                hf_exporter,
                "export_llm_bundle",
                side_effect=lambda **kw: captured_hf_hub.update(kw) or {},
            ),
        ):
            rc = export_cli.main([
                "--from-hf", "Qwen/Qwen3.5-0.8B",
                "--hw-dir", "hw_dir",
                "--lm-head-dtype", "w4",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(len(dl_hf_calls), 1)
        self.assertEqual(dl_hf_calls[0]["repo_id"], "Qwen/Qwen3.5-0.8B")
        self.assertEqual(captured_hf_hub["repo_id"], "Qwen/Qwen3.5-0.8B")
        self.assertEqual(captured_hf_hub["lm_head_dtype"], "w4")

    def test_w4_hw_support_fail_fast_rejects_non_lowbit_before_download_or_calib(self) -> None:
        from litenpu.common import DType, HWFeature, HardwareConfig, serialize_hw_config_manifest
        from litenpu.software.llm.common.quant_compile import validate_w4_hw_support
        from litenpu.software.llm.export import cli as export_cli
        from litenpu.software.llm.export import hf_exporter, onnx_exporter

        vit_hw = HardwareConfig(features=HWFeature.VIT)
        cnn_hw = HardwareConfig(features=HWFeature.CNN)
        no_w4_dtype_hw = HardwareConfig(
            features=HWFeature.FULL,
            supported_dtypes=(DType.INT8, DType.UINT8),
        )
        full_hw = HardwareConfig(features=HWFeature.FULL)

        # Positive check: LOWBIT + INT4/UINT4 passes.
        validate_w4_hw_support(full_hw)

        # Direct validator rejects non-LOWBIT and missing W4 dtypes with a clear LOWBIT ValueError.
        for label, bad_hw in (
            ("VIT", vit_hw),
            ("CNN", cnn_hw),
            ("FULL_without_w4_dtype", no_w4_dtype_hw),
        ):
            with self.subTest(case=label):
                with self.assertRaises(ValueError) as cm:
                    validate_w4_hw_support(bad_hw, hw_dir=Path("build/fake_non_lowbit_hw"))
                self.assertIn("LOWBIT", str(cm.exception))

        # export_llm_bundle & rewrite_onnx_llm_bundle reject non-LOWBIT before touching files or calibrating.
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_root = Path(tmpd)
            out_hf = tmp_root / "should_not_exist_hf"
            out_onnx = tmp_root / "should_not_exist_onnx"

            with mock.patch.object(
                hf_exporter,
                "calibrate_llm_layers",
                side_effect=AssertionError("must not calibrate on non-LOWBIT hardware"),
            ):
                with self.assertRaises(ValueError) as cm_hf:
                    hf_exporter.export_llm_bundle(
                        tmp_root / "missing_hf_dir",
                        vit_hw,
                        out_hf,
                    )
            self.assertIn("LOWBIT", str(cm_hf.exception))
            self.assertFalse(out_hf.exists())

            with mock.patch.object(
                onnx_exporter,
                "_calibrate_via_ort_taps",
                side_effect=AssertionError("must not calibrate on non-LOWBIT hardware"),
            ):
                with self.assertRaises(ValueError) as cm_onnx:
                    onnx_exporter.rewrite_onnx_llm_bundle(
                        tmp_root / "missing_model.onnx",
                        vit_hw,
                        out_onnx,
                    )
            self.assertIn("LOWBIT", str(cm_onnx.exception))
            self.assertFalse(out_onnx.exists())

            # export_cli.main rejects non-LOWBIT BEFORE downloading for both --from-hf and --from-onnx.
            for cli_argv in (
                ["--from-hf", "Qwen/Qwen3.5-0.8B", "--hw-dir", "fake_vit_hw", "--out-dir", str(out_hf)],
                ["--from-onnx", "onnx-community/Qwen3.5-0.8B-ONNX", "--hw-dir", "fake_vit_hw", "--out-dir", str(out_onnx)],
            ):
                with (
                    mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=vit_hw),
                    mock.patch.object(
                        hf_exporter,
                        "download_hf_model",
                        side_effect=AssertionError("must not download HF model on non-LOWBIT hardware"),
                    ),
                    mock.patch.object(
                        onnx_exporter,
                        "download_hf_onnx_llm",
                        side_effect=AssertionError("must not download ONNX model on non-LOWBIT hardware"),
                    ),
                ):
                    with self.assertRaises(ValueError) as cm_cli:
                        export_cli.main(cli_argv)
                self.assertIn("LOWBIT", str(cm_cli.exception))

            # Subprocess CLI smoke with a real non-LOWBIT hw_manifest.json fails fast without creating out_dir.
            vit_hw_dir = tmp_root / "vit_hw_dir"
            vit_hw_dir.mkdir(parents=True, exist_ok=True)
            (vit_hw_dir / "hw_manifest.json").write_text(
                json.dumps({"hw_config": serialize_hw_config_manifest(vit_hw)}, indent=2),
                encoding="utf-8",
            )
            sub_out = tmp_root / "cli_vit_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    "software/llm/export_llm.py",
                    "--from-hf",
                    "Qwen/Qwen3.5-0.8B",
                    "--hw-dir",
                    str(vit_hw_dir),
                    "--out-dir",
                    str(sub_out),
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LOWBIT", proc.stderr + proc.stdout)
            self.assertFalse(sub_out.exists())

    def test_validate_hf_exporter_config_rejects_unsupported_architectures(self) -> None:
        from litenpu.software.llm.export.hf_exporter import validate_hf_exporter_config
        from litenpu.software.llm.model.config import LlmConfig

        def _base_qwen2_raw(**overrides: Any) -> dict[str, Any]:
            raw: dict[str, Any] = {
                "model_type": "qwen2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 256,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "max_position_embeddings": 512,
                "hidden_act": "silu",
            }
            raw.update(overrides)
            return raw

        # Supported standard KV-only and Qwen3.5 hybrid GDN configs pass.
        q2_raw = _base_qwen2_raw()
        validate_hf_exporter_config(LlmConfig.from_hf_dict(q2_raw), q2_raw)
        q35_raw = {
            "model_type": "qwen3_5",
            "text_config": {
                **_base_qwen2_raw(model_type="qwen3_5_text"),
                "attn_output_gate": True,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": True,
                },
            },
        }
        validate_hf_exporter_config(LlmConfig.from_hf_dict(q35_raw), q35_raw)

        # Unsupported architectures fail fast with ValueError recommending --from-onnx.
        unsupported_cases: list[tuple[str, dict[str, Any]]] = [
            ("moe_num_experts", _base_qwen2_raw(num_experts=8)),
            ("moe_nested_num_experts", {"model_type": "qwen3_5", "text_config": _base_qwen2_raw(model_type="qwen3_5_text", num_experts=8)}),
            ("moe_model_type", _base_qwen2_raw(model_type="qwen3_moe")),
            ("gemma3_model_type", _base_qwen2_raw(model_type="gemma3")),
            ("gemma3_text_subconfig", {"model_type": "gemma3", "text_config": _base_qwen2_raw(model_type="gemma3_text")}),
            ("attn_logit_softcapping", _base_qwen2_raw(attn_logit_softcapping=50.0)),
            ("final_logit_softcapping", _base_qwen2_raw(final_logit_softcapping=30.0)),
            ("query_pre_attn_scalar", _base_qwen2_raw(query_pre_attn_scalar=256)),
            ("sliding_window", _base_qwen2_raw(sliding_window=4096)),
            ("unsupported_activation", _base_qwen2_raw(hidden_act="gelu_pytorch_tanh")),
            (
                "invalid_linear_attn_geometry",
                _base_qwen2_raw(
                    layer_types=["linear_attention", "full_attention"],
                    linear_conv_kernel_dim=1,
                    linear_num_key_heads=2,
                    linear_num_value_heads=4,
                    linear_key_head_dim=16,
                    linear_value_head_dim=16,
                ),
            ),
        ]
        for label, raw_cfg in unsupported_cases:
            with self.subTest(case=label):
                cfg = LlmConfig.from_hf_dict(raw_cfg)
                with self.assertRaises(ValueError) as cm:
                    validate_hf_exporter_config(cfg, raw_cfg)
                self.assertIn("--from-onnx", str(cm.exception))

    def test_cli_help_contains_qwen35_demos_and_zero_abs_paths(self) -> None:
        from litenpu.tools import check_layers

        cases = [
            (
                "export_llm.py --help",
                [sys.executable, "software/llm/export_llm.py", "--help"],
                ("Qwen3.5-0.8B", "software/llm/export_llm.py", "--from-onnx", "--from-hf", "LOWBIT"),
            ),
            (
                "chat_llm.py --help",
                [sys.executable, "software/llm/chat_llm.py", "--help"],
                ("Qwen3.5-0.8B", "software/llm/chat_llm.py"),
            ),
            (
                "serve_llm.py --help",
                [sys.executable, "software/llm/serve_llm.py", "--help"],
                ("Qwen3.5-0.8B", "software/llm/serve_llm.py"),
            ),
            (
                "python3 -m litenpu.software.llm export --help",
                [sys.executable, "-m", "litenpu.software.llm", "export", "--help"],
                ("Qwen3.5-0.8B", "software/llm/export_llm.py", "--from-onnx", "--from-hf", "LOWBIT"),
            ),
        ]
        for label, cmd, required_tokens in cases:
            with self.subTest(cmd=label):
                proc = subprocess.run(
                    cmd,
                    cwd=str(_REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{label} exited {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                for tok in required_tokens:
                    self.assertIn(tok, proc.stdout, f"{label} missing {tok!r} in --help output")
                abs_hits = check_layers.find_absolute_paths_in_text(proc.stdout, rel_path=label)
                self.assertEqual(abs_hits, [], f"{label} --help contains absolute paths: {abs_hits}")


if __name__ == "__main__":
    unittest.main()
