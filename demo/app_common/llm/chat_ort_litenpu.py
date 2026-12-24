#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone Pure-`onnxruntime` Multi-Turn LLM Chat Demo for LiteNPU.

Keeps live `past_key_values` tensors (`float16`/`float32`) resident across
conversation turns, prefilling ONLY each new turn's delta tokens, with O(1)
KV-cache rollback (`/undo`, `/retry`), RoPE-safe sliding-window context
compaction, live sampling controls, dual-core FPGA telemetry, and optional
Qwen3.5 image input (`--image` / `/image`) with 3D MRoPE position tracking and
cached visual features for rollback/rebuild.

Completely independent of `onnxruntime-genai` (see `chat_genai_litenpu.py` for
the standalone `onnxruntime-genai` multi-turn chat demo).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

_LLM_DIR = Path(__file__).resolve().parent
_LITENPU_ROOT = _LLM_DIR.parents[2]
if str(_LITENPU_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT.parent))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", str(_LITENPU_ROOT / "__init__.py"), submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.demo.app_common.llm.chat_common import (
    BaseChatSession,
    ChatConfig,
    ChatImageRecord,
    build_chat_arg_parser,
    clean_prefix_token_count,
    image_unsupported_hint,
    run_chat_cli,
    stream_holdback_chars,
    trim_stop_strings,
)
from litenpu.demo.app_common.llm.llm_common import encode_hf_ids, query_device_telemetry
from litenpu.demo.app_common.llm.qwen35_vision import (
    build_mrope_position_ids,
    expand_image_placeholders,
    load_vision_processor_config,
    merge_image_embeddings,
)
from litenpu.demo.app_common.llm.run_ort_llm_litenpu import LitenpuOrtRunner


def sample_token_ort(
    logits: np.ndarray,
    recent_ids: list[int],
    cfg: ChatConfig,
    rng: np.random.Generator,
) -> int:
    vec = logits.astype(np.float64).copy()
    if cfg.repetition_penalty > 1.0 and recent_ids:
        for tid in set(recent_ids[-128:]):
            if 0 <= tid < vec.size:
                if vec[tid] > 0.0:
                    vec[tid] /= cfg.repetition_penalty
                else:
                    vec[tid] *= cfg.repetition_penalty
    if cfg.temperature <= 1e-6:
        return int(np.argmax(vec))
    vec /= float(cfg.temperature)
    if cfg.top_k > 0 and cfg.top_k < vec.size:
        kth = np.argpartition(vec, -cfg.top_k)[-cfg.top_k :]
        mask = np.ones(vec.size, dtype=bool)
        mask[kth] = False
        vec[mask] = -1e30
    vec -= np.max(vec)
    probs = np.exp(vec)
    probs /= np.sum(probs)
    order = np.argsort(probs)[::-1]
    sorted_p = probs[order]
    cdf = np.cumsum(sorted_p)
    cutoff = int(np.searchsorted(cdf, cfg.top_p)) + 1
    top_idx = order[: max(1, cutoff)]
    top_probs = probs[top_idx]
    top_probs /= np.sum(top_probs)
    return int(rng.choice(top_idx, p=top_probs))


@dataclass
class OrtStateSnapshot:
    """Opaque ORT multi-turn state snapshot.

    `keep_len` and `pending_ids` mirror the historical `(len, pending)` tuple
    (unpacking still yields those two values); `fixed_states` holds deep copies
    of non-token-sliceable conv/recurrent states when present. Optional
    multimodal fields capture `rope_delta`, per-token modality types and the
    ordered image grid/feature registry so rollback/undo restores positions.
    """

    keep_len: int
    pending_ids: list[int]
    fixed_states: dict[str, np.ndarray]
    rope_delta: int | None = None
    mm_token_type_ids: list[int] | None = None
    cached_grids: tuple[tuple[int, int, int], ...] | None = None
    cached_image_features: tuple[np.ndarray, ...] | None = None

    def __iter__(self):
        yield self.keep_len
        yield self.pending_ids

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: Any) -> Any:
        values = (self.keep_len, self.pending_ids)
        return values[idx]


@dataclass
class _ParsedSnapshot:
    keep_len: int
    pending_ids: list[int]
    fixed_states: dict[str, np.ndarray] | None
    rope_delta: int | None
    mm_token_type_ids: list[int] | None
    cached_grids: tuple[tuple[int, int, int], ...] | None
    cached_image_features: tuple[np.ndarray, ...] | None


class OrtMultiTurnBackend:
    """Pure `onnxruntime` incremental KV-cache backend reusing one `LitenpuOrtRunner`."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        cfg: ChatConfig,
        *,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.engine = "ort"
        self.bundle_dir = Path(bundle_dir)
        self.runner = LitenpuOrtRunner(
            bundle_dir, plugin_so, uri, intra_op_num_threads=intra_op_num_threads
        )
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.past_kv: dict[str, np.ndarray] = {}
        self.cached_ids: list[int] = []
        self.pending_ids: list[int] = []
        self._template_owns_special_tokens = False
        self._template_family = ""
        # Multimodal sequence bookkeeping (all aligned with cached KV prefix).
        self.mm_token_type_ids: list[int] = []
        self.cached_grids: list[tuple[int, int, int]] = []
        self.cached_image_features: list[np.ndarray] = []
        self.rope_delta: int = 0
        # Opaque vision feature cache (persists across reset/rebuild for this session).
        self._image_features_by_key: dict[str, np.ndarray] = {}
        self._image_records_by_key: dict[str, ChatImageRecord] = {}
        self._image_metrics_by_key: dict[str, dict[str, float]] = {}
        self._merge_size_cache: int | None = None

    def __enter__(self) -> OrtMultiTurnBackend:
        self.runner.__enter__()
        self.reset()
        return self

    def close(self) -> None:
        self.past_kv.clear()
        self.cached_ids.clear()
        self.pending_ids.clear()
        self.mm_token_type_ids.clear()
        self.cached_grids.clear()
        self.cached_image_features.clear()
        self._image_features_by_key.clear()
        self._image_records_by_key.clear()
        self._image_metrics_by_key.clear()
        self.runner.close()

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def manifest(self) -> dict[str, Any]:
        return self.runner.manifest

    @property
    def load_s(self) -> float:
        return self.runner.load_s

    @property
    def vram_allocated_mib(self) -> float | None:
        return self.runner.vram_allocated_mib

    @property
    def device_name(self) -> str | None:
        return self.runner.device_name

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        return query_device_telemetry(self.runner.lib_so, self.runner.uri)

    def set_template_spec(self, spec: Any) -> None:
        self._template_owns_special_tokens = bool(
            getattr(spec, "template_owns_special_tokens", False)
        )
        self._template_family = str(getattr(spec, "family", "") or "")

    def encode(self, text: str) -> list[int]:
        return encode_hf_ids(
            self.runner.tok,
            text,
            add_special_tokens=not self._template_owns_special_tokens,
        )

    def decode(self, ids: list[int]) -> str:
        return str(self.runner.tok.decode(ids, skip_special_tokens=True)) if ids else ""

    def token_to_id(self, tok_str: str) -> int | None:
        tid = self.runner.tok.token_to_id(tok_str)
        return int(tid) if tid is not None else None

    def kv_token_count(self) -> int:
        return len(self.cached_ids) + len(self.pending_ids)

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        if turn_end_tok_id is None:
            return False
        if self.pending_ids:
            return self.pending_ids[-1] == turn_end_tok_id
        if self.cached_ids:
            return self.cached_ids[-1] == turn_end_tok_id
        return False

    # ------------------------------------------------------------------ #
    # Multimodal Capability, Vision Feature Cache & Token Expansion      #
    # ------------------------------------------------------------------ #
    def image_support(self) -> dict[str, Any]:
        """Return engine/image capability metadata for this bundle."""
        return self.runner.image_support(max_pixels=self.cfg.image_max_pixels)

    def _make_feature_key(self, path_str: str, meta: Any) -> str:
        p = Path(path_str)
        try:
            resolved = str(p.resolve())
            st = p.stat()
            stamp = f"{int(st.st_mtime_ns)}:{int(st.st_size)}"
        except OSError:
            resolved = str(p)
            stamp = "nofile"
        return (
            f"{resolved}|{stamp}|{int(meta.resized_height)}x{int(meta.resized_width)}|"
            f"{int(meta.visual_tokens)}|{int(meta.max_pixels_used)}|"
            f"{meta.image_grid_thw[0].tolist()}"
        )

    @staticmethod
    def _record_from_preprocessed(pre: Any, path_str: str, feature_key: str) -> ChatImageRecord:
        grid = tuple(int(x) for x in pre.image_grid_thw[0].tolist())
        return ChatImageRecord(
            path=path_str,
            orig_height=int(pre.orig_height),
            orig_width=int(pre.orig_width),
            resized_height=int(pre.resized_height),
            resized_width=int(pre.resized_width),
            grid_h=int(pre.grid_h),
            grid_w=int(pre.grid_w),
            grid_thw=grid,
            visual_tokens=int(pre.visual_tokens),
            max_pixels_used=int(pre.max_pixels_used),
            feature_key=feature_key,
        )

    def prepare_images(
        self,
        images: Sequence[Any],
        *,
        max_pixels: int | None = None,
    ) -> list[ChatImageRecord]:
        """Preprocess/encode image paths (or validate cached records) into records.

        Vision features are cached per content/grid key so retry/rebuild/undo
        reuse them without re-running the vision encoder.
        """
        support = self.image_support()
        if not support["supported"]:
            raise ValueError(image_unsupported_hint(support.get("reason")))
        items = list(images)
        if not items:
            return []
        requested = self.cfg.image_max_pixels if max_pixels is None else max_pixels
        out: list[ChatImageRecord | None] = [None] * len(items)
        pending_paths: list[Path] = []
        pending_slots: list[int] = []
        for idx, item in enumerate(items):
            if isinstance(item, ChatImageRecord):
                if item.feature_key and item.feature_key in self._image_features_by_key:
                    out[idx] = item
                    continue
                if not item.path:
                    raise FileNotFoundError(
                        "Image record has no cached vision features and no path to re-encode."
                    )
                p = Path(item.path)
                if not p.is_file():
                    raise FileNotFoundError(
                        f"Image file not found for cached record '{item.path}'."
                    )
                pending_paths.append(p)
                pending_slots.append(idx)
            elif isinstance(item, (str, Path)):
                p = Path(item)
                if not p.is_file():
                    raise FileNotFoundError(f"Image file not found: {p}")
                pending_paths.append(p)
                pending_slots.append(idx)
            else:
                raise TypeError(
                    f"Unsupported image input type {type(item).__name__}; expected path or ChatImageRecord."
                )
        if pending_paths:
            encoded, _cfg, _cap, pre_s, enc_s = self.runner.encode_image_paths(
                pending_paths, max_pixels=requested
            )
            first_metric = True
            for slot, p, (pre, feat) in zip(pending_slots, pending_paths, encoded):
                key = self._make_feature_key(str(p), pre)
                feat_arr = np.ascontiguousarray(np.asarray(feat, dtype=np.float32))
                self._image_features_by_key[key] = feat_arr
                rec = self._record_from_preprocessed(pre, str(p), key)
                self._image_records_by_key[key] = rec
                if first_metric:
                    self._image_metrics_by_key[key] = {
                        "vision_preprocess_s": float(pre_s),
                        "vision_encode_s": float(enc_s),
                    }
                    first_metric = False
                else:
                    self._image_metrics_by_key[key] = {
                        "vision_preprocess_s": 0.0,
                        "vision_encode_s": 0.0,
                    }
                out[slot] = rec
        records: list[ChatImageRecord] = []
        for rec in out:
            if rec is None:
                raise RuntimeError("Internal error: missing prepared image record.")
            records.append(rec)
        return records

    def _ensure_record_features(
        self, records: Sequence[ChatImageRecord]
    ) -> list[ChatImageRecord]:
        out = list(records)
        missing = [
            idx
            for idx, rec in enumerate(out)
            if not rec.feature_key or rec.feature_key not in self._image_features_by_key
        ]
        if missing:
            updated = self.prepare_images([out[idx] for idx in missing])
            for idx, rec in zip(missing, updated):
                out[idx] = rec
        return out

    def _vision_merge_size(self) -> int:
        if self._merge_size_cache is None:
            cfg = load_vision_processor_config(self.runner.bundle_dir, self.runner.manifest)
            self._merge_size_cache = int(cfg.merge_size)
        return int(self._merge_size_cache)

    def _validate_image_prompt_base(
        self,
        base_ids: Sequence[int],
        records: Sequence[ChatImageRecord],
    ) -> Any:
        spec = self.runner.vision_token_spec()
        self.runner.validate_image_placeholders(base_ids, len(records), spec)
        return spec

    def expanded_token_count(
        self,
        base_ids: Sequence[int],
        images: Sequence[ChatImageRecord],
    ) -> int:
        records = list(images)
        if not records:
            return len(base_ids)
        spec = self._validate_image_prompt_base(base_ids, records)
        cfg = load_vision_processor_config(self.runner.bundle_dir, self.runner.manifest)
        grids = np.asarray([rec.grid_thw for rec in records], dtype=np.int64)
        expanded = expand_image_placeholders(
            list(base_ids),
            grids,
            image_token_id=spec.image_token_id,
            spatial_merge_size=cfg.merge_size,
        )
        return int(expanded.seq_len)

    def _expand_with_records(
        self,
        base_ids: Sequence[int],
        records: Sequence[ChatImageRecord],
    ) -> tuple[Any, np.ndarray, list[np.ndarray], Any, list[ChatImageRecord]]:
        records_list = self._ensure_record_features(records)
        spec = self._validate_image_prompt_base(base_ids, records_list)
        cfg = load_vision_processor_config(self.runner.bundle_dir, self.runner.manifest)
        grids = np.asarray([rec.grid_thw for rec in records_list], dtype=np.int64)
        expanded = expand_image_placeholders(
            list(base_ids),
            grids,
            image_token_id=spec.image_token_id,
            spatial_merge_size=cfg.merge_size,
        )
        feats: list[np.ndarray] = []
        for rec in records_list:
            feat = self._image_features_by_key.get(rec.feature_key)
            if feat is None:
                raise RuntimeError(
                    f"Vision features missing for image '{rec.path}' (key={rec.feature_key})."
                )
            if int(feat.shape[0]) != int(rec.visual_tokens):
                raise RuntimeError(
                    f"Cached vision features for '{rec.path}' have {feat.shape[0]} rows; "
                    f"expected {rec.visual_tokens} visual tokens."
                )
            feats.append(feat)
        if int(expanded.num_image_tokens) != int(sum(f.shape[0] for f in feats)):
            raise RuntimeError(
                f"Expanded image tokens {expanded.num_image_tokens} != vision feature rows "
                f"{sum(f.shape[0] for f in feats)}."
            )
        return expanded, grids, feats, cfg, records_list

    def _vision_metrics_for_records(self, records: Sequence[ChatImageRecord]) -> dict[str, Any]:
        pre_s = 0.0
        enc_s = 0.0
        for rec in records:
            m = self._image_metrics_by_key.get(rec.feature_key, {})
            pre_s += float(m.get("vision_preprocess_s", 0.0))
            enc_s += float(m.get("vision_encode_s", 0.0))
        return {
            "vision_preprocess_s": round(pre_s, 3),
            "vision_encode_s": round(enc_s, 3),
        }

    def image_stats(self) -> dict[str, Any]:
        grids = [[int(x) for x in g] for g in self.cached_grids]
        vision_model = None
        if self.runner.vision_model_path is not None:
            vision_model = self.runner.vision_model_path.name
        elif self.runner.vision_encoder is not None:
            vision_model = self.runner.vision_encoder.model_path.name
        return {
            "rope_delta": int(self.rope_delta),
            "has_images": bool(self.cached_grids or any(self.mm_token_type_ids)),
            "images_in_kv": len(self.cached_grids),
            "image_tokens_in_kv": int(sum(1 for t in self.mm_token_type_ids if int(t) == 1)),
            "cached_image_grids": grids,
            "vision_model": vision_model,
        }

    # ------------------------------------------------------------------ #
    # State Snapshot / Rollback / Rebuild                                #
    # ------------------------------------------------------------------ #
    def _capture_fixed_states(self) -> dict[str, np.ndarray]:
        return {
            spec.input_name: np.array(self.past_kv[spec.input_name], copy=True)
            for spec in self.runner.state_specs
            if spec.dynamic_len_axis is None
        }

    @staticmethod
    def _parse_snapshot(snap: Any) -> _ParsedSnapshot:
        if isinstance(snap, OrtStateSnapshot):
            return _ParsedSnapshot(
                keep_len=int(snap.keep_len),
                pending_ids=list(snap.pending_ids),
                fixed_states=snap.fixed_states,
                rope_delta=None if snap.rope_delta is None else int(snap.rope_delta),
                mm_token_type_ids=(
                    None
                    if snap.mm_token_type_ids is None
                    else [int(x) for x in snap.mm_token_type_ids]
                ),
                cached_grids=snap.cached_grids,
                cached_image_features=snap.cached_image_features,
            )
        if isinstance(snap, (tuple, list)) and len(snap) >= 2:
            fixed = snap[2] if len(snap) > 2 and isinstance(snap[2], dict) else None
            return _ParsedSnapshot(
                keep_len=int(snap[0]),
                pending_ids=list(snap[1]),
                fixed_states=fixed,
                rope_delta=None,
                mm_token_type_ids=None,
                cached_grids=None,
                cached_image_features=None,
            )
        if isinstance(snap, int):
            return _ParsedSnapshot(
                keep_len=int(snap),
                pending_ids=[],
                fixed_states=None,
                rope_delta=None,
                mm_token_type_ids=None,
                cached_grids=None,
                cached_image_features=None,
            )
        raise TypeError(f"Unsupported ORT state snapshot type: {type(snap).__name__}")

    def snapshot(self) -> OrtStateSnapshot:
        return OrtStateSnapshot(
            keep_len=len(self.cached_ids),
            pending_ids=list(self.pending_ids),
            fixed_states=self._capture_fixed_states(),
            rope_delta=int(self.rope_delta),
            mm_token_type_ids=list(self.mm_token_type_ids),
            cached_grids=tuple(self.cached_grids),
            cached_image_features=tuple(self.cached_image_features),
        )

    def can_rollback(self, snap: Any) -> bool:
        p = self._parse_snapshot(snap)
        return int(p.keep_len) > 0 or len(p.pending_ids) > 0

    def _grids_for_mm_prefix(
        self,
        mm_types: Sequence[int],
        grids: Sequence[tuple[int, int, int]],
        features: Sequence[np.ndarray],
    ) -> tuple[list[tuple[int, int, int]], list[np.ndarray]]:
        merge = self._vision_merge_size()
        merge_area = merge * merge
        image_tokens = int(sum(1 for t in mm_types if int(t) == 1))
        runs = 0
        prev = 0
        for t in mm_types:
            typ = int(t)
            if typ == 1 and prev != 1:
                runs += 1
            prev = typ
        if runs > len(grids) or runs > len(features):
            raise ValueError(
                f"Cannot slice multimodal prefix: {runs} image run(s) but only "
                f"{len(grids)} grid(s) / {len(features)} feature block(s) available."
            )
        kept_grids = [tuple(int(x) for x in g) for g in grids[:runs]]
        kept_feats = list(features[:runs])
        expected = int(
            sum((int(g[0]) * int(g[1]) * int(g[2])) // merge_area for g in kept_grids)
        )
        if image_tokens != expected:
            raise ValueError(
                f"Cannot slice multimodal prefix: {image_tokens} image token(s) in prefix "
                f"do not form complete image block(s) ({expected} expected from {runs} grid(s)); "
                f"refusing to split an image token block."
            )
        return kept_grids, kept_feats

    def _recompute_prefix_state(
        self,
        ids: list[int],
        mm_types: list[int],
        grids: list[tuple[int, int, int]],
        features: list[np.ndarray],
        *,
        past_kv: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], int]:
        if not grids:
            assert past_kv is not None
            _, next_kv = self.runner.run_step(ids, 0, past_kv)
            return next_kv, 0
        cfg = load_vision_processor_config(self.runner.bundle_dir, self.runner.manifest)
        spec = self.runner.vision_token_spec()
        grids_np = np.asarray(grids, dtype=np.int64)
        positions, rope_delta = build_mrope_position_ids(
            ids,
            mm_types,
            grids_np,
            spatial_merge_size=cfg.merge_size,
        )
        token_embeds = self.runner.embed_token_ids(ids)
        merged = merge_image_embeddings(
            token_embeds,
            features,
            ids,
            image_token_id=spec.image_token_id,
        )
        states = past_kv if past_kv is not None else self.runner.init_states()
        _, next_kv = self.runner.run_step(
            None,
            0,
            states,
            inputs_embeds=merged,
            position_ids=positions[:, None, :],
            attention_mask=np.ones((1, len(ids)), dtype=np.int64),
        )
        return next_kv, int(rope_delta)

    def rollback(self, snap: Any) -> None:
        p = self._parse_snapshot(snap)
        keep_len = int(p.keep_len)
        if keep_len < 0:
            raise ValueError(f"Invalid state rollback length: {keep_len}")
        if keep_len > len(self.cached_ids):
            raise ValueError(
                f"Snapshot keep_len {keep_len} exceeds current cached token count {len(self.cached_ids)}."
            )
        if p.mm_token_type_ids is not None and len(p.mm_token_type_ids) < keep_len:
            raise ValueError(
                f"Snapshot mm_token_type_ids length {len(p.mm_token_type_ids)} < keep_len {keep_len}."
            )
        # Validate every state and multimodal precondition before mutating anything,
        # so a malformed snapshot leaves the live KV/state cache untouched.
        state_plan: list[tuple[str, np.ndarray]] = []
        for spec in self.runner.state_specs:
            cur = self.past_kv[spec.input_name]
            if spec.dynamic_len_axis is not None:
                axis = int(spec.dynamic_len_axis)
                if axis >= cur.ndim:
                    raise ValueError(
                        f"State '{spec.input_name}' rank {cur.ndim} has no token axis {axis}."
                    )
                idx = [slice(None)] * cur.ndim
                idx[axis] = slice(0, keep_len)
                state_plan.append((spec.input_name, np.ascontiguousarray(cur[tuple(idx)])))
            else:
                if p.fixed_states is None or spec.input_name not in p.fixed_states:
                    raise ValueError(
                        f"Rollback of fixed hybrid state '{spec.input_name}' requires a "
                        f"snapshot captured by OrtMultiTurnBackend.snapshot()."
                    )
                state_plan.append((
                    spec.input_name,
                    np.ascontiguousarray(np.array(p.fixed_states[spec.input_name], copy=True)),
                ))
        if p.mm_token_type_ids is not None:
            new_mm = list(p.mm_token_type_ids[:keep_len])
        else:
            new_mm = list(self.mm_token_type_ids[:keep_len])
            if len(new_mm) < keep_len:
                new_mm.extend([0] * (keep_len - len(new_mm)))
        new_cached_ids = list(self.cached_ids[:keep_len])
        if p.cached_grids is not None:
            grids = [tuple(int(x) for x in g) for g in p.cached_grids]
            feats = list(p.cached_image_features or ())
            if len(grids) != len(feats):
                raise ValueError(
                    "Invalid multimodal snapshot: cached_grids/cached_image_features length mismatch."
                )
        else:
            grids = list(self.cached_grids)
            feats = list(self.cached_image_features)
        grids, feats = self._grids_for_mm_prefix(new_mm, grids, feats)
        if p.rope_delta is not None:
            new_rope_delta = int(p.rope_delta)
        elif grids:
            grids_np = np.asarray(grids, dtype=np.int64)
            _, delta = build_mrope_position_ids(
                new_cached_ids,
                new_mm,
                grids_np,
                spatial_merge_size=self._vision_merge_size(),
            )
            new_rope_delta = int(delta)
        else:
            new_rope_delta = 0
        new_pending = list(p.pending_ids)
        # Apply all validated mutations.
        for name, arr in state_plan:
            self.past_kv[name] = arr
        self.mm_token_type_ids = new_mm
        self.cached_ids = new_cached_ids
        self.cached_grids = grids
        self.cached_image_features = feats
        self.rope_delta = new_rope_delta
        self.pending_ids = new_pending

    def reset(self) -> None:
        self.past_kv = self.runner.init_states()
        self.cached_ids = []
        self.pending_ids = []
        self.mm_token_type_ids = []
        self.cached_grids = []
        self.cached_image_features = []
        self.rope_delta = 0

    def rebuild_from_ids(
        self,
        full_ids: list[int],
        *,
        images: Sequence[ChatImageRecord] | None = None,
    ) -> None:
        ids_in = [int(t) for t in full_ids]
        records = list(images) if images else []
        if records:
            records = self._ensure_record_features(records)
            expanded, grids_np, feats, cfg, records = self._expand_with_records(ids_in, records)
            ids = [int(x) for x in expanded.input_ids.tolist()]
            mm = [int(x) for x in expanded.mm_token_type_ids.tolist()]
            self.reset()
            if not ids:
                return
            self.past_kv, rope_delta = self._recompute_prefix_state(
                ids,
                mm,
                [tuple(r.grid_thw) for r in records],
                feats,
                past_kv=self.past_kv,
            )
            self.cached_ids = ids
            self.pending_ids = []
            self.mm_token_type_ids = mm
            self.cached_grids = [tuple(r.grid_thw) for r in records]
            self.cached_image_features = list(feats)
            self.rope_delta = int(rope_delta)
            return
        self.reset()
        if not ids_in:
            return
        _, self.past_kv = self.runner.run_step(ids_in, 0, self.past_kv)
        self.cached_ids = ids_in
        self.pending_ids = []
        self.mm_token_type_ids = [0] * len(ids_in)

    def _restore_token_length(
        self,
        target_len: int,
        *,
        fixed_states: dict[str, np.ndarray] | None,
    ) -> None:
        target_len = int(target_len)
        if target_len < 0 or target_len > len(self.cached_ids):
            raise ValueError(
                f"Invalid token rollback length {target_len} for {len(self.cached_ids)} cached tokens."
            )
        for spec in self.runner.state_specs:
            cur = self.past_kv[spec.input_name]
            if spec.dynamic_len_axis is not None:
                axis = int(spec.dynamic_len_axis)
                idx = [slice(None)] * cur.ndim
                idx[axis] = slice(0, target_len)
                self.past_kv[spec.input_name] = np.ascontiguousarray(cur[tuple(idx)])
            else:
                if fixed_states is None or spec.input_name not in fixed_states:
                    raise ValueError(
                        f"Rollback of fixed hybrid state '{spec.input_name}' requires fixed states."
                    )
                self.past_kv[spec.input_name] = np.ascontiguousarray(
                    np.array(fixed_states[spec.input_name], copy=True)
                )
        self.cached_ids = list(self.cached_ids[:target_len])
        self.pending_ids = []
        self.mm_token_type_ids = list(self.mm_token_type_ids[:target_len])
        self.cached_grids, self.cached_image_features = self._grids_for_mm_prefix(
            self.mm_token_type_ids, self.cached_grids, self.cached_image_features
        )
        if self.cached_grids:
            grids_np = np.asarray(self.cached_grids, dtype=np.int64)
            _, delta = build_mrope_position_ids(
                self.cached_ids,
                self.mm_token_type_ids,
                grids_np,
                spatial_merge_size=self._vision_merge_size(),
            )
            self.rope_delta = int(delta)
        else:
            self.rope_delta = 0

    def _rebuild_prefix_to_length(self, target_len: int) -> None:
        target_len = int(target_len)
        if target_len < 0 or target_len > len(self.cached_ids):
            raise ValueError(
                f"Invalid prefix rebuild length {target_len} for {len(self.cached_ids)} cached tokens."
            )
        ids = list(self.cached_ids[:target_len])
        mm = list(self.mm_token_type_ids[:target_len])
        grids, feats = self._grids_for_mm_prefix(
            mm, self.cached_grids, self.cached_image_features
        )
        fresh_states = self.runner.init_states()
        self.past_kv, rope_delta = self._recompute_prefix_state(
            ids, mm, grids, feats, past_kv=fresh_states
        )
        self.cached_ids = ids
        self.pending_ids = []
        self.mm_token_type_ids = mm
        self.cached_grids = grids
        self.cached_image_features = feats
        self.rope_delta = int(rope_delta)

    def _rollback_to_token_length(
        self,
        target_len: int,
        *,
        reference_len: int | None = None,
        reference_fixed_states: dict[str, np.ndarray] | None = None,
    ) -> None:
        target_len = int(target_len)
        has_images = bool(self.cached_grids) or any(
            int(t) == 1 for t in self.mm_token_type_ids[:target_len]
        )
        if not self.runner.has_fixed_states:
            self._restore_token_length(target_len, fixed_states=None)
            return
        if (
            reference_len is not None
            and target_len == int(reference_len)
            and reference_fixed_states
        ):
            self._restore_token_length(target_len, fixed_states=reference_fixed_states)
            return
        if not has_images:
            prefix = [int(t) for t in self.cached_ids[:target_len]]
            self.rebuild_from_ids(prefix)
            return
        # Fixed recurrent/conv state cannot be sliced: recompute exactly at prefix.
        self._rebuild_prefix_to_length(target_len)

    def on_sampling_updated(self) -> None:
        # Pure-ORT reads `self.cfg` dynamically on every step — zero generator rebuild needed.
        pass

    def kv_stats(self) -> dict[str, Any]:
        kv_bytes = int(sum(arr.nbytes for arr in self.past_kv.values()))
        if not self.past_kv:
            kv_dt = "float32"
        else:
            dtypes = sorted({str(arr.dtype) for arr in self.past_kv.values()})
            kv_dt = dtypes[0] if len(dtypes) == 1 else f"mixed({','.join(dtypes)})"
        return {
            "kv_tokens": self.kv_token_count(),
            "kv_cached_tokens": len(self.cached_ids),
            "kv_ram_mib": round(kv_bytes / (1024 * 1024), 2),
            "kv_dtype": kv_dt,
        }

    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
        images: Sequence[ChatImageRecord] | None = None,
    ) -> dict[str, Any]:
        assert self.runner.sess is not None
        t_pre0 = time.monotonic()
        turn_records = list(images) if images else []
        if turn_records:
            turn_records = self._ensure_record_features(turn_records)
        had_multimodal_before = bool(self.cached_grids) or any(
            int(t) == 1 for t in self.mm_token_type_ids
        )
        if self.pending_ids:
            pend_len = len(self.cached_ids)
            if had_multimodal_before:
                pend_pos = (
                    np.arange(pend_len, pend_len + len(self.pending_ids), dtype=np.int64)
                    + int(self.rope_delta)
                )
                pos3d = np.broadcast_to(
                    pend_pos.reshape(1, 1, -1),
                    (3, 1, len(self.pending_ids)),
                ).copy()
                _, self.past_kv = self.runner.run_step(
                    self.pending_ids,
                    pend_len,
                    self.past_kv,
                    position_ids=pos3d,
                )
            else:
                _, self.past_kv = self.runner.run_step(
                    self.pending_ids, pend_len, self.past_kv
                )
            self.cached_ids.extend(self.pending_ids)
            self.mm_token_type_ids.extend([0] * len(self.pending_ids))
            self.pending_ids = []

        expanded = None
        delta_grids: list[tuple[int, int, int]] = []
        delta_feats: list[np.ndarray] = []
        spec = None
        if turn_records:
            expanded, grids_np, delta_feats, cfg, turn_records = self._expand_with_records(
                delta_ids, turn_records
            )
            step_in = [int(x) for x in expanded.input_ids.tolist()]
            delta_mm = [int(x) for x in expanded.mm_token_type_ids.tolist()]
            delta_grids = [tuple(int(x) for x in r.grid_thw) for r in turn_records]
            spec = self.runner.vision_token_spec()
            merge_size = int(cfg.merge_size)
        else:
            step_in = [int(x) for x in delta_ids]
            delta_mm = [0] * len(step_in)
            merge_size = self._vision_merge_size()

        kv_reused = len(self.cached_ids)
        prefill_new = len(step_in)
        multimodal_after = had_multimodal_before or bool(turn_records)

        if turn_records:
            full_ids = self.cached_ids + step_in
            full_mm = self.mm_token_type_ids + delta_mm
            all_grids = list(self.cached_grids) + delta_grids
            all_grids_np = np.asarray(all_grids, dtype=np.int64).reshape(-1, 3)
            pos_full, new_rope_delta = build_mrope_position_ids(
                full_ids,
                full_mm,
                all_grids_np,
                spatial_merge_size=merge_size,
            )
            delta_pos = pos_full[:, kv_reused : kv_reused + len(step_in)]
            assert spec is not None
            token_embeds = self.runner.embed_token_ids(step_in)
            merged = merge_image_embeddings(
                token_embeds,
                delta_feats,
                step_in,
                image_token_id=spec.image_token_id,
            )
            logits, self.past_kv = self.runner.run_step(
                None,
                kv_reused,
                self.past_kv,
                inputs_embeds=merged,
                position_ids=delta_pos[:, None, :],
                attention_mask=np.ones((1, kv_reused + len(step_in)), dtype=np.int64),
            )
            self.cached_ids.extend(step_in)
            self.mm_token_type_ids.extend(delta_mm)
            self.cached_grids.extend(delta_grids)
            self.cached_image_features.extend(delta_feats)
            self.rope_delta = int(new_rope_delta)
        elif had_multimodal_before:
            delta_len = len(step_in)
            base_pos = (
                np.arange(kv_reused, kv_reused + delta_len, dtype=np.int64)
                + int(self.rope_delta)
            )
            delta_pos = np.broadcast_to(
                base_pos.reshape(1, 1, delta_len),
                (3, 1, delta_len),
            ).copy()
            logits, self.past_kv = self.runner.run_step(
                step_in,
                kv_reused,
                self.past_kv,
                position_ids=delta_pos,
            )
            self.cached_ids.extend(step_in)
            self.mm_token_type_ids.extend(delta_mm)
        else:
            logits, self.past_kv = self.runner.run_step(
                step_in, kv_reused, self.past_kv
            )
            self.cached_ids.extend(step_in)
            self.mm_token_type_ids.extend(delta_mm)

        ttft_s = time.monotonic() - t_pre0
        self.pending_ids = []
        prefill_end_len = len(self.cached_ids)
        prefill_fixed_snap = (
            self._capture_fixed_states() if self.runner.has_fixed_states else {}
        )

        generated: list[int] = []
        prev_text = ""
        prev_printed = ""
        holdback = stream_holdback_chars(stop_strings)
        interrupted = False
        stopped_by_eos = False
        decode_steps = 0
        max_gen = min(
            int(self.cfg.max_new_tokens),
            max(1, int(self.cfg.max_context_len) - len(self.cached_ids)),
        )

        next_tok = sample_token_ort(logits, self.cached_ids, self.cfg, self.rng)
        t_dec0 = time.monotonic()
        try:
            while len(generated) < max_gen:
                if next_tok in self.runner.eos_ids:
                    stopped_by_eos = True
                    break
                generated.append(next_tok)
                cur_text = self.decode(generated)
                trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                prev_text = trimmed
                if hit_stop:
                    keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                    generated = generated[:keep_k]
                    target_cached = prefill_end_len + keep_k
                    if target_cached < len(self.cached_ids):
                        self._rollback_to_token_length(
                            target_cached,
                            reference_len=prefill_end_len,
                            reference_fixed_states=prefill_fixed_snap,
                        )
                    else:
                        self.pending_ids = []
                    break
                if stream:
                    safe = trimmed.rstrip("\ufffd")
                    printable = (safe[:-holdback] if len(safe) > holdback else "") if holdback > 0 else safe
                    if len(printable) > len(prev_printed):
                        print(printable[len(prev_printed) :], end="", flush=True)
                        prev_printed = printable
                if len(generated) >= max_gen or (len(self.cached_ids) + 1) >= self.cfg.max_context_len:
                    self.pending_ids = [next_tok]
                    break

                if multimodal_after:
                    dec_pos = np.full(
                        (3, 1, 1),
                        len(self.cached_ids) + int(self.rope_delta),
                        dtype=np.int64,
                    )
                    logits, self.past_kv = self.runner.run_step(
                        [next_tok],
                        len(self.cached_ids),
                        self.past_kv,
                        position_ids=dec_pos,
                    )
                else:
                    logits, self.past_kv = self.runner.run_step(
                        [next_tok], len(self.cached_ids), self.past_kv
                    )
                decode_steps += 1
                self.cached_ids.append(next_tok)
                self.mm_token_type_ids.append(0)
                next_tok = sample_token_ort(logits, self.cached_ids, self.cfg, self.rng)
        except KeyboardInterrupt:
            interrupted = True
            if generated and (not self.cached_ids or self.cached_ids[-1] != generated[-1]):
                self.pending_ids = [generated[-1]]

        dec_s = time.monotonic() - t_dec0
        if stream:
            final_printable = prev_text.rstrip("\ufffd")
            if len(final_printable) > len(prev_printed):
                print(final_printable[len(prev_printed) :], end="", flush=True)
            print("", flush=True)

        result: dict[str, Any] = {
            "response": prev_text,
            "generated_ids": generated,
            "kv_reused_tokens": kv_reused,
            "prefill_new_tokens": prefill_new,
            "ttft_s": ttft_s,
            "decode_steps": decode_steps,
            "decode_s": dec_s,
            "interrupted": interrupted,
            "stopped_by_eos": stopped_by_eos,
        }
        if expanded is not None and turn_records:
            result["text_prompt_tokens"] = int(expanded.base_token_count)
            result["image_tokens"] = int(expanded.num_image_tokens)
            result["image_grids"] = [[int(x) for x in g] for g in delta_grids]
            result["image_token_spans"] = [
                [int(s[0]), int(s[1])] for s in expanded.image_token_spans
            ]
            result.update(self._vision_metrics_for_records(turn_records))
            if self.runner.vision_model_path is not None:
                result["vision_model"] = self.runner.vision_model_path.name
            elif self.runner.vision_encoder is not None:
                result["vision_model"] = self.runner.vision_encoder.model_path.name
        if multimodal_after:
            result["rope_delta"] = int(self.rope_delta)
        return result


class LitenpuOrtChatSession(BaseChatSession):
    """Standalone pure-`onnxruntime` multi-turn chat session with incremental KV-cache."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str = "npu://",
        *,
        config: ChatConfig | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        cfg = config if config is not None else ChatConfig()
        backend = OrtMultiTurnBackend(
            bundle_dir, plugin_so, uri, cfg, intra_op_num_threads=intra_op_num_threads
        )
        super().__init__(bundle_dir, plugin_so, uri, engine="ort", backend=backend, config=cfg)


def main(argv: list[str] | None = None) -> int:
    parser = build_chat_arg_parser(
        "ort",
        "Interactive & scripted multi-turn LLM chat demo on LiteNPU (pure onnxruntime).",
    )
    parser.add_argument(
        "--intra-threads",
        type=int,
        default=None,
        help="ORT intra-op CPU thread cap (default: min(4, cpu_count)).",
    )
    return run_chat_cli(
        lambda args, cfg: LitenpuOrtChatSession(
            args.bundle_dir,
            args.plugin,
            args.uri,
            config=cfg,
            intra_op_num_threads=args.intra_threads,
        ),
        parser,
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
