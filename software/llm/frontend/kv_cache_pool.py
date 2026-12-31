#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Thread-safe multi-slot host-RAM LRU KV/state prefix cache pool.

Pure standard-library module (zero imports of `fastapi`, `uvicorn`,
`pydantic`, `onnxruntime`, `onnxruntime_genai`, `cv2`, or `numpy`).
Operates on `OrtKvSlotState` (or any duck-typed slot state exposing
`cached_ids`, `pending_ids`, `full_token_ids`, `mm_token_type_ids`,
`image_signatures`, `has_fixed_states`, and `nbytes`).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
import time
from typing import Any, Sequence


@dataclass
class KvCacheSlotEntry:
    """One host-RAM KV/state slot tracked inside `HostLruKvCachePool`."""

    slot_id: str
    user_key: str | None
    state: Any
    created_at: float
    last_used_at: float
    last_access_seq: int
    hits: int = 0


@dataclass(frozen=True)
class KvPrefixMatch:
    """Result of matching a request prompt prefix against `HostLruKvCachePool`."""

    slot_id: str
    user_key: str | None
    state: Any
    usable_lcp: int
    is_exact_continuation: bool
    user_key_matched: bool


class HostLruKvCachePool:
    """Thread-safe multi-slot host-RAM LRU pool for reusable KV/hybrid states.

    Supports:
      * Longest-common-prefix matching across multiple concurrent sessions/users.
      * Exact-continuation in-place updates vs non-destructive slot forking
        when a different user or branching prefix matches an existing slot.
      * Multimodal safety: never splits inside an `mm_token_type_ids == 1`
        image token run and verifies leading image signatures match before reuse.
      * Hybrid GDN safety (`has_fixed_states=True`): disallows proper-prefix
        slicing below `len(state.cached_ids)` and only reuses exact continuations.
      * Slot-count and optional total host-RAM byte caps with LRU eviction.
    """

    def __init__(
        self,
        *,
        max_slots: int = 8,
        max_ram_bytes: int | None = None,
    ) -> None:
        self.max_slots: int = max(0, int(max_slots))
        if max_ram_bytes is None or int(max_ram_bytes) <= 0:
            self.max_ram_bytes: int | None = None
        else:
            self.max_ram_bytes = int(max_ram_bytes)
        self._lock = threading.RLock()
        self._slots: OrderedDict[str, KvCacheSlotEntry] = OrderedDict()
        self._next_slot_num: int = 1
        self._access_seq: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._forks: int = 0
        self._evictions: int = 0
        self._reused_tokens: int = 0
        self._prefilled_tokens: int = 0

    @property
    def enabled(self) -> bool:
        return self.max_slots > 0

    @staticmethod
    def _slot_full_token_ids(state: Any) -> list[int]:
        full = getattr(state, "full_token_ids", None)
        if full is not None:
            return [int(t) for t in full]
        cached = getattr(state, "cached_ids", ()) or ()
        pending = getattr(state, "pending_ids", ()) or ()
        return [int(t) for t in cached] + [int(t) for t in pending]

    @staticmethod
    def _state_nbytes(state: Any) -> int:
        return max(0, int(getattr(state, "nbytes", 0) or 0))

    def _total_nbytes(self) -> int:
        return sum(self._state_nbytes(e.state) for e in self._slots.values())

    def _compute_usable_lcp(
        self,
        prompt_ids: Sequence[int],
        state: Any,
        *,
        image_signatures: Sequence[str] = (),
        has_fixed_states: bool = False,
    ) -> int:
        """Compute the exact safe reusable prefix token count for `state`.

        Always guarantees `0 <= usable_lcp < len(prompt_ids)` so at least 1
        prompt token remains for prefill to produce next-token logits.
        """
        prompt_len = len(prompt_ids)
        if prompt_len <= 1:
            return 0
        slot_tokens = self._slot_full_token_ids(state)
        limit = min(prompt_len - 1, len(slot_tokens))
        if limit <= 0:
            return 0

        raw_lcp = 0
        while raw_lcp < limit and int(prompt_ids[raw_lcp]) == int(slot_tokens[raw_lcp]):
            raw_lcp += 1
        if raw_lcp <= 0:
            return 0

        cached_ids = getattr(state, "cached_ids", ()) or ()
        cached_len = len(cached_ids)

        # Multimodal boundary & image-signature safety.
        slot_sigs = tuple(str(s) for s in (getattr(state, "image_signatures", ()) or ()))
        req_sigs = tuple(str(s) for s in image_signatures)
        mm_raw = getattr(state, "mm_token_type_ids", ()) or ()
        mm = tuple(int(x) for x in mm_raw)
        slot_has_mm = bool(slot_sigs) or any(x == 1 for x in mm)

        if slot_has_mm or req_sigs:
            if not mm and slot_sigs:
                # Fallback when a slot tracks image signatures without per-token mm mask.
                if len(req_sigs) < len(slot_sigs) or req_sigs[: len(slot_sigs)] != slot_sigs:
                    return 0
            elif mm:
                # Never split inside an image token run (`mm[i] == 1`).
                if raw_lcp < len(mm) and mm[raw_lcp] == 1:
                    while raw_lcp > 0 and mm[raw_lcp - 1] == 1:
                        raw_lcp -= 1
                if raw_lcp <= 0:
                    return 0

                # Enumerate complete image token runs inside `mm[:min(raw_lcp, len(mm))]`.
                scan_end = min(raw_lcp, len(mm))
                runs: list[tuple[int, int]] = []
                idx = 0
                while idx < scan_end:
                    if mm[idx] == 1:
                        start = idx
                        while idx < scan_end and mm[idx] == 1:
                            idx += 1
                        runs.append((start, idx))
                    else:
                        idx += 1

                # Every retained image run must match both slot and request signatures.
                for run_idx, (run_start, _run_end) in enumerate(runs):
                    if (
                        run_idx >= len(slot_sigs)
                        or run_idx >= len(req_sigs)
                        or slot_sigs[run_idx] != req_sigs[run_idx]
                    ):
                        raw_lcp = run_start
                        break

                if raw_lcp <= 0:
                    return 0

        # Hybrid GDN safety: fixed conv/recurrent states cannot be sliced to a
        # proper prefix shorter than `cached_len`.
        effective_fixed = bool(
            has_fixed_states or getattr(state, "has_fixed_states", False)
        )
        if effective_fixed and raw_lcp < cached_len:
            return 0

        return raw_lcp

    def match_prefix(
        self,
        prompt_ids: Sequence[int],
        *,
        user_key: str | None = None,
        image_signatures: Sequence[str] = (),
        has_fixed_states: bool = False,
    ) -> KvPrefixMatch | None:
        """Select the highest-scoring cached slot matching a prefix of `prompt_ids`."""
        with self._lock:
            if not self.enabled or len(prompt_ids) <= 1 or not self._slots:
                self._misses += 1
                return None

            best_score: tuple[int, int, int, int] | None = None
            best_entry: KvCacheSlotEntry | None = None
            best_lcp: int = 0
            best_exact: bool = False
            best_user_matched: bool = False

            for entry in self._slots.values():
                usable_lcp = self._compute_usable_lcp(
                    prompt_ids,
                    entry.state,
                    image_signatures=image_signatures,
                    has_fixed_states=has_fixed_states,
                )
                if usable_lcp <= 0:
                    continue
                cached_len = len(getattr(entry.state, "cached_ids", ()) or ())
                is_exact = bool(usable_lcp >= cached_len)
                user_matched = bool(user_key is not None and entry.user_key == user_key)
                score = (
                    usable_lcp,
                    int(user_matched),
                    int(is_exact),
                    entry.last_access_seq,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_entry = entry
                    best_lcp = usable_lcp
                    best_exact = is_exact
                    best_user_matched = user_matched

            if best_entry is None:
                self._misses += 1
                return None

            self._access_seq += 1
            best_entry.last_used_at = time.monotonic()
            best_entry.last_access_seq = self._access_seq
            best_entry.hits += 1
            self._slots.move_to_end(best_entry.slot_id, last=True)
            self._hits += 1
            self._reused_tokens += best_lcp
            return KvPrefixMatch(
                slot_id=best_entry.slot_id,
                user_key=best_entry.user_key,
                state=best_entry.state,
                usable_lcp=best_lcp,
                is_exact_continuation=best_exact,
                user_key_matched=best_user_matched,
            )

    def commit(
        self,
        new_state: Any,
        *,
        user_key: str | None = None,
        matched: KvPrefixMatch | None = None,
        prefilled_tokens: int = 0,
    ) -> str | None:
        """Store `new_state` in-place (exact same-owner continuation) or as a forked slot."""
        with self._lock:
            self._prefilled_tokens += max(0, int(prefilled_tokens))
            if not self.enabled:
                return None
            state_nbytes = self._state_nbytes(new_state)
            if (
                self.max_ram_bytes is not None
                and self.max_ram_bytes > 0
                and state_nbytes > self.max_ram_bytes
            ):
                return None

            now = time.monotonic()
            self._access_seq += 1
            in_place = (
                matched is not None
                and matched.slot_id in self._slots
                and matched.is_exact_continuation
                and (matched.user_key == user_key)
            )
            if in_place:
                assert matched is not None
                entry = self._slots[matched.slot_id]
                entry.state = new_state
                entry.last_used_at = now
                entry.last_access_seq = self._access_seq
                self._slots.move_to_end(matched.slot_id, last=True)
                stored_id = matched.slot_id
            else:
                if matched is not None:
                    self._forks += 1
                stored_id = f"slot-{self._next_slot_num}"
                self._next_slot_num += 1
                self._slots[stored_id] = KvCacheSlotEntry(
                    slot_id=stored_id,
                    user_key=user_key,
                    state=new_state,
                    created_at=now,
                    last_used_at=now,
                    last_access_seq=self._access_seq,
                    hits=0,
                )
                self._slots.move_to_end(stored_id, last=True)

            while len(self._slots) > self.max_slots or (
                self.max_ram_bytes is not None
                and self.max_ram_bytes > 0
                and self._total_nbytes() > self.max_ram_bytes
                and len(self._slots) > 1
            ):
                self._slots.popitem(last=False)
                self._evictions += 1

            return stored_id

    def record_prefill_only(self, prefilled_tokens: int) -> None:
        """Record newly prefilled tokens when state caching is skipped."""
        with self._lock:
            self._prefilled_tokens += max(0, int(prefilled_tokens))

    def clear(self, *, reset_stats: bool = False) -> None:
        """Drop all cached slots (and optionally zero cumulative counters)."""
        with self._lock:
            self._slots.clear()
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._forks = 0
                self._evictions = 0
                self._reused_tokens = 0
                self._prefilled_tokens = 0

    def stats(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of pool usage and hit/eviction counters."""
        with self._lock:
            total_nbytes = self._total_nbytes()
            return {
                "enabled": self.enabled,
                "supported": True,
                "max_slots": self.max_slots,
                "max_ram_mib": (
                    None
                    if not self.max_ram_bytes
                    else round(self.max_ram_bytes / (1024 * 1024), 2)
                ),
                "active_slots": len(self._slots),
                "total_nbytes": total_nbytes,
                "total_ram_mib": round(total_nbytes / (1024 * 1024), 2),
                "hits": self._hits,
                "misses": self._misses,
                "forks": self._forks,
                "evictions": self._evictions,
                "reused_tokens": self._reused_tokens,
                "prefilled_tokens": self._prefilled_tokens,
                "slots": [
                    {
                        "slot_id": e.slot_id,
                        "user_key": e.user_key,
                        "cached_tokens": (
                            len(getattr(e.state, "cached_ids", ()) or ())
                            + len(getattr(e.state, "pending_ids", ()) or ())
                        ),
                        "ram_mib": round(
                            self._state_nbytes(e.state) / (1024 * 1024), 2
                        ),
                        "hits": e.hits,
                    }
                    for e in self._slots.values()
                ],
            }


__all__ = [
    "HostLruKvCachePool",
    "KvCacheSlotEntry",
    "KvPrefixMatch",
]
