#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Declarative multi-tile parallelism policy loader (`spec/parallel_policy.json`).

Single-source compile/partition-time policy reader shared by:
  * `adapters/onnxruntime/ep_partitioner.py` (general CNN / ViT / MLP ONNX models)
  * `software/llm/export/hf_exporter.py` and `software/llm/export/onnx_exporter.py`

All operator names referenced by `spec/parallel_policy.json` are validated against
the single-source operator registry (`litenpu.compiler.operators.onnx_op_exists`).
Policy decisions are baked into typed ONNX `LiteNPUSubgraph` node attributes so
the C99 `liblitenpu_ort.so` runtime needs zero JSON parsing or model heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from litenpu.common import HardwareConfig, read_board_constant
from litenpu.compiler import operators as op_reg


_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARALLEL_POLICY_PATH = _REPO_ROOT / "spec" / "parallel_policy.json"

# Canonical `LiteNPUSubgraph` wire-protocol constants (parity-guarded against
# `adapters/onnxruntime/litenpu_ort_custom_op.h` in `test_parallel_group_and_policy.py`).
MAX_PARALLEL_SHARDS_HARD_LIMIT = 8
MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT = 16
OUT_MAP_WHOLE = 0
OUT_MAP_SLICE_AXIS = 1
OUT_MAP_TUPLE_LEN = 5

PARALLEL_MODE_NONE = "none"
PARALLEL_MODE_ROW_STRIP = "row_strip"
PARALLEL_MODE_DAG_BRANCH = "dag_branch"
PARALLEL_MODE_TENSOR_SHARD = "tensor_shard"
VALID_SHARDED_PARALLEL_MODES = frozenset({
    PARALLEL_MODE_DAG_BRANCH,
    PARALLEL_MODE_TENSOR_SHARD,
})
VALID_PARALLEL_MODES = frozenset({
    PARALLEL_MODE_NONE,
    PARALLEL_MODE_ROW_STRIP,
    PARALLEL_MODE_DAG_BRANCH,
    PARALLEL_MODE_TENSOR_SHARD,
})

_ALLOWED_ROOT_KEYS = frozenset({
    "schema_version",
    "default_profile",
    "target_cores",
    "global_limits",
    "auto_rules",
    "profiles",
})
_ALLOWED_GLOBAL_LIMIT_KEYS = frozenset({
    "max_parallel_shards",
    "channel_align",
    "max_batch_submit_items",
})
_ALLOWED_AUTO_RULE_KEYS = frozenset({
    "profile",
    "when",
})
_ALLOWED_WHEN_KEYS = frozenset({
    "has_kv_cache_io",
    "has_3d_token_activations",
    "any_ops",
})
_ALLOWED_PROFILE_KEYS = frozenset({
    "description",
    "batch_split",
    "row_strip",
    "dag_branch",
    "tensor_shard",
})
_ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "batch_split": frozenset({"enabled", "max_batch_chunk"}),
    "row_strip": frozenset({"enabled", "strip_rows", "batch_across_cores"}),
    "dag_branch": frozenset({"enabled", "max_branches", "min_branch_macs"}),
    "tensor_shard": frozenset({
        "enabled",
        "allowed_ops",
        "prefer_sibling_split",
        "min_out_channels",
        "min_macs",
        "max_shards",
    }),
}


@dataclass(frozen=True)
class ResolvedParallelProfile:
    """Concrete, hardware-bound parallel execution policy for one compilation target."""

    name: str
    num_cores: int
    tile_n: int
    max_parallel_shards: int
    batch_split_enabled: bool
    batch_split_max_chunk: int
    row_strip_enabled: bool
    row_strip_rows: int
    row_strip_batch_across_cores: bool
    dag_branch_enabled: bool
    dag_branch_max_branches: int
    dag_branch_min_macs: int
    tensor_shard_enabled: bool
    tensor_shard_allowed_ops: frozenset[str]
    tensor_shard_prefer_sibling_split: bool
    tensor_shard_min_out_channels: int
    tensor_shard_min_macs: int
    tensor_shard_max_shards: int


@dataclass(frozen=True)
class ShardOutputBinding:
    """Mapping from one shard output index to a parent `LiteNPUSubgraph` output."""

    node_out_idx: int
    map_mode: int = OUT_MAP_WHOLE
    axis: int = 0
    slice_offset: int = 0
    slice_extent: int = 0

    def to_5tuple(self) -> tuple[int, int, int, int, int]:
        return (
            int(self.node_out_idx),
            int(self.map_mode),
            int(self.axis),
            int(self.slice_offset),
            int(self.slice_extent),
        )


def _check_allowed_keys(obj: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        raise ValueError(f"{ctx} contains unsupported/unconsumed key(s): {extra!r}")


def _validate_onnx_op_list(ops: Any, ctx: str) -> None:
    if not isinstance(ops, list):
        raise ValueError(f"{ctx} must be a list of ONNX operator names.")
    for item in ops:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{ctx} contains invalid operator entry: {item!r}")
        if not op_reg.onnx_op_exists(item):
            raise ValueError(f"{ctx} references unknown ONNX operator {item!r} not in spec/ops.json.")


def _validate_positive_or_num_cores(val: Any, ctx: str, max_shards: int) -> None:
    if val == "num_cores":
        return
    if not isinstance(val, int) or isinstance(val, bool) or val < 1 or val > max_shards:
        raise ValueError(f"{ctx} must be 'num_cores' or int in [1, {max_shards}], got {val!r}.")


def validate_parallel_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a loaded `spec/parallel_policy.json` mapping and return a normalized dict."""
    if not isinstance(policy, Mapping):
        raise ValueError("Parallel policy root must be a JSON object.")
    _check_allowed_keys(policy, _ALLOWED_ROOT_KEYS, "parallel_policy")
    if policy.get("schema_version") != 1:
        raise ValueError(f"Unsupported parallel_policy schema_version: {policy.get('schema_version')!r}")

    limits = policy.get("global_limits")
    if not isinstance(limits, Mapping):
        raise ValueError("parallel_policy missing 'global_limits' object.")
    _check_allowed_keys(limits, _ALLOWED_GLOBAL_LIMIT_KEYS, "parallel_policy.global_limits")
    max_shards = limits.get("max_parallel_shards")
    if (
        not isinstance(max_shards, int)
        or isinstance(max_shards, bool)
        or not (1 <= max_shards <= MAX_PARALLEL_SHARDS_HARD_LIMIT)
    ):
        raise ValueError(
            f"global_limits.max_parallel_shards must be int in [1, {MAX_PARALLEL_SHARDS_HARD_LIMIT}], "
            f"got {max_shards!r}"
        )
    max_batch = limits.get("max_batch_submit_items", MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT)
    if (
        not isinstance(max_batch, int)
        or isinstance(max_batch, bool)
        or not (1 <= max_batch <= MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT)
    ):
        raise ValueError(
            f"global_limits.max_batch_submit_items must be int in [1, {MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT}], "
            f"got {max_batch!r}"
        )
    if limits.get("channel_align") not in ("tile_n",):
        raise ValueError(f"Unsupported global_limits.channel_align: {limits.get('channel_align')!r}")

    target_cores = policy.get("target_cores", "auto")
    if target_cores != "auto":
        if not isinstance(target_cores, int) or isinstance(target_cores, bool) or target_cores < 1:
            raise ValueError(f"parallel_policy.target_cores must be 'auto' or positive int, got {target_cores!r}")

    profiles = policy.get("profiles")
    if not isinstance(profiles, Mapping) or "serial" not in profiles:
        raise ValueError("parallel_policy must define 'profiles' including 'serial'.")

    default_profile = policy.get("default_profile", "auto")
    if default_profile != "auto" and default_profile not in profiles:
        raise ValueError(f"default_profile {default_profile!r} not found in profiles.")

    rules = policy.get("auto_rules", [])
    if not isinstance(rules, list):
        raise ValueError("parallel_policy.auto_rules must be a list.")
    for idx, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise ValueError(f"auto_rules[{idx}] must be an object.")
        _check_allowed_keys(rule, _ALLOWED_AUTO_RULE_KEYS, f"auto_rules[{idx}]")
        pname = rule.get("profile")
        if pname not in profiles:
            raise ValueError(f"auto_rules[{idx}] references unknown profile {pname!r}.")
        when = rule.get("when")
        if not isinstance(when, Mapping) or not when:
            raise ValueError(f"auto_rules[{idx}].when must be a non-empty object.")
        _check_allowed_keys(when, _ALLOWED_WHEN_KEYS, f"auto_rules[{idx}].when")
        for bkey in ("has_kv_cache_io", "has_3d_token_activations"):
            if bkey in when and not isinstance(when[bkey], bool):
                raise ValueError(f"auto_rules[{idx}].when.{bkey} must be a boolean, got {when[bkey]!r}.")
        if "any_ops" in when:
            _validate_onnx_op_list(when["any_ops"], f"auto_rules[{idx}].when.any_ops")

    for pname, prof in profiles.items():
        if not isinstance(prof, Mapping):
            raise ValueError(f"profiles.{pname} must be an object.")
        _check_allowed_keys(prof, _ALLOWED_PROFILE_KEYS, f"profiles.{pname}")
        for sec, sec_keys in _ALLOWED_SECTION_KEYS.items():
            sec_obj = prof.get(sec)
            if not isinstance(sec_obj, Mapping):
                raise ValueError(f"profiles.{pname}.{sec} must be an object.")
            _check_allowed_keys(sec_obj, sec_keys, f"profiles.{pname}.{sec}")
        chunk_val = prof["batch_split"].get("max_batch_chunk", max_batch)
        if not isinstance(chunk_val, int) or isinstance(chunk_val, bool) or not (1 <= chunk_val <= max_batch):
            raise ValueError(
                f"profiles.{pname}.batch_split.max_batch_chunk must be int in [1, {max_batch}], got {chunk_val!r}"
            )
        _validate_positive_or_num_cores(
            prof["dag_branch"].get("max_branches", 1),
            f"profiles.{pname}.dag_branch.max_branches",
            max_shards,
        )
        _validate_positive_or_num_cores(
            prof["tensor_shard"].get("max_shards", 1),
            f"profiles.{pname}.tensor_shard.max_shards",
            max_shards,
        )
        _validate_onnx_op_list(
            prof["tensor_shard"].get("allowed_ops", []),
            f"profiles.{pname}.tensor_shard.allowed_ops",
        )
    return dict(policy)


def load_parallel_policy(policy_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate `spec/parallel_policy.json` (or an explicit override path)."""
    path = Path(policy_path) if policy_path is not None else DEFAULT_PARALLEL_POLICY_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    return validate_parallel_policy(raw)


def list_parallel_profile_choices(policy_path: Path | str | None = None) -> tuple[str, ...]:
    """Return canonical CLI `--parallel-profile` choices derived from `spec/parallel_policy.json`."""
    pol = load_parallel_policy(policy_path)
    return ("auto", *tuple(str(k) for k in pol["profiles"].keys()))


def resolve_hw_num_cores(
    hw_config: HardwareConfig | None = None,
    *,
    hw_dir: Path | str | None = None,
    num_cores: int | None = None,
    policy: Mapping[str, Any] | None = None,
    policy_path: Path | str | None = None,
) -> int:
    """Resolve target physical NPU core count (`--num-cores` > policy `target_cores` > `csr.csv` > 1).

    Note: `HardwareConfig` describes per-core tile geometry (`num_engines` is per-core,
    not the SoC physical core count `litenpu_num_cores`), so `hw_config` is accepted
    only for API compatibility and never conflated with SoC core count.
    """
    _ = hw_config
    pol = validate_parallel_policy(policy) if policy is not None else load_parallel_policy(policy_path)
    max_shards = int(pol["global_limits"]["max_parallel_shards"])

    resolved: int | None = None
    if num_cores is not None:
        resolved = int(num_cores)
    else:
        cfg_target = pol.get("target_cores", "auto")
        if isinstance(cfg_target, int) and not isinstance(cfg_target, bool) and cfg_target > 0:
            resolved = int(cfg_target)
        elif hw_dir is not None:
            for key in ("litenpu_num_cores", "num_cores"):
                val = read_board_constant(hw_dir, key)
                if isinstance(val, int) and val > 0:
                    resolved = int(val)
                    break
        if resolved is None:
            resolved = 1
    return max(1, min(int(resolved), max_shards))


_LLM_STATE_IO_TOKENS: tuple[str, ...] = (
    "key",
    "value",
    "conv",
    "recurrent",
    "state",
    "ssm",
    "cache",
)


def _extract_state_pair_suffix(name: str, prefix: str) -> str | None:
    """Return normalized state suffix if `name` starts with `prefix` at a token boundary."""
    low = name.lower()
    if not low.startswith(prefix):
        return None
    rest = low[len(prefix) :]
    if not rest or rest[0] in (".", "_", "/", "-") or rest[0].isdigit():
        return rest
    return None


def inspect_onnx_model_signals(model: Any) -> dict[str, Any]:
    """Extract lightweight topology signals from an `onnx.ModelProto` for `auto_rules` matching."""
    op_types: set[str] = set()
    has_past = False
    has_present = False
    past_suffixes: set[str] = set()
    present_suffixes: set[str] = set()
    has_input_ids = False
    has_logits = False
    has_3d_act = False

    graph = model.graph
    for nd in graph.node:
        if nd.op_type:
            op_types.add(str(nd.op_type))
    for inp in graph.input:
        nm = inp.name.lower()
        if "past" in nm and any(tok in nm for tok in _LLM_STATE_IO_TOKENS):
            has_past = True
        p_suf = _extract_state_pair_suffix(nm, "past")
        if p_suf is not None:
            past_suffixes.add(p_suf)
        if nm == "input_ids":
            has_input_ids = True
        if inp.type.HasField("tensor_type") and len(inp.type.tensor_type.shape.dim) == 3:
            has_3d_act = True
    for out in graph.output:
        nm = out.name.lower()
        if "present" in nm and any(tok in nm for tok in _LLM_STATE_IO_TOKENS):
            has_present = True
        pr_suf = _extract_state_pair_suffix(nm, "present")
        if pr_suf is not None:
            present_suffixes.add(pr_suf)
        if nm == "logits":
            has_logits = True
    if not has_3d_act:
        for vi in graph.value_info:
            if vi.type.HasField("tensor_type") and len(vi.type.tensor_type.shape.dim) == 3:
                has_3d_act = True
                break

    has_state_io = bool((has_past and has_present) or (past_suffixes & present_suffixes))
    has_causal_lm_io = bool(has_input_ids and has_logits)
    return {
        "op_types": op_types,
        "has_kv_cache_io": bool(has_state_io or has_causal_lm_io),
        "has_3d_token_activations": bool(has_3d_act and "Conv" not in op_types),
    }


def _match_auto_profile(model: Any, policy: Mapping[str, Any]) -> str:
    if model is None:
        return "serial"
    sig = inspect_onnx_model_signals(model)
    op_types: set[str] = sig["op_types"]
    for rule in policy.get("auto_rules", ()):
        when = rule["when"]
        matched = True
        if "has_kv_cache_io" in when and bool(when["has_kv_cache_io"]) != bool(sig["has_kv_cache_io"]):
            matched = False
        if "has_3d_token_activations" in when and (
            bool(when["has_3d_token_activations"]) != bool(sig["has_3d_token_activations"])
        ):
            matched = False
        if "any_ops" in when and not any(op in op_types for op in when["any_ops"]):
            matched = False
        if matched:
            return str(rule["profile"])
    return "serial"


def _resolve_count(raw: Any, num_cores: int, max_shards: int) -> int:
    val = num_cores if raw == "num_cores" else int(raw)
    return max(1, min(val, num_cores, max_shards))


def resolve_parallel_profile(
    profile_name: str | None = None,
    *,
    model: Any = None,
    hw_config: HardwareConfig | None = None,
    num_cores: int | None = None,
    hw_dir: Path | str | None = None,
    policy: Mapping[str, Any] | None = None,
    policy_path: Path | str | None = None,
) -> ResolvedParallelProfile:
    """Resolve an explicit or `"auto"` profile into concrete hardware-aligned limits."""
    pol = validate_parallel_policy(policy) if policy is not None else load_parallel_policy(policy_path)
    max_shards = int(pol["global_limits"]["max_parallel_shards"])
    max_batch_global = int(pol["global_limits"].get("max_batch_submit_items", MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT))
    eff_cores = resolve_hw_num_cores(hw_config, hw_dir=hw_dir, num_cores=num_cores, policy=pol)
    tile_n = int(hw_config.tile_n) if hw_config is not None else int(HardwareConfig().tile_n)

    req = (profile_name or pol.get("default_profile") or "auto").strip()
    if req == "auto":
        chosen = _match_auto_profile(model, pol)
    else:
        chosen = req
    if chosen not in pol["profiles"]:
        raise ValueError(
            f"Unknown parallel profile {chosen!r}; available: {sorted(pol['profiles'].keys())}"
        )

    p = pol["profiles"][chosen]
    bs = p["batch_split"]
    rs = p["row_strip"]
    db = p["dag_branch"]
    ts = p["tensor_shard"]

    db_max = _resolve_count(db.get("max_branches", 1), eff_cores, max_shards) if db.get("enabled") else 1
    ts_max = _resolve_count(ts.get("max_shards", 1), eff_cores, max_shards) if ts.get("enabled") else 1

    return ResolvedParallelProfile(
        name=chosen,
        num_cores=eff_cores,
        tile_n=tile_n,
        max_parallel_shards=max_shards,
        batch_split_enabled=bool(bs.get("enabled", False)),
        batch_split_max_chunk=max(1, min(int(bs.get("max_batch_chunk", max_batch_global)), max_batch_global)),
        row_strip_enabled=bool(rs.get("enabled", False)),
        row_strip_rows=max(1, int(rs.get("strip_rows", 32))),
        row_strip_batch_across_cores=bool(rs.get("batch_across_cores", False)),
        dag_branch_enabled=bool(db.get("enabled", False)) and db_max >= 2,
        dag_branch_max_branches=db_max,
        dag_branch_min_macs=max(0, int(db.get("min_branch_macs", 0))),
        tensor_shard_enabled=bool(ts.get("enabled", False)) and ts_max >= 2,
        tensor_shard_allowed_ops=frozenset(str(x) for x in ts.get("allowed_ops", ())),
        tensor_shard_prefer_sibling_split=bool(ts.get("prefer_sibling_split", False)),
        tensor_shard_min_out_channels=max(0, int(ts.get("min_out_channels", 0))),
        tensor_shard_min_macs=max(0, int(ts.get("min_macs", 0))),
        tensor_shard_max_shards=ts_max,
    )


def compute_balanced_channel_slices(
    total_channels: int,
    num_shards: int,
    align: int,
) -> list[tuple[int, int]]:
    """Split `total_channels` into `<= num_shards` contiguous `align`-multiple `[start, end)` ranges.

    Returns `[(0, total_channels)]` when splitting is impossible or non-beneficial.
    """
    n = int(total_channels)
    p = int(num_shards)
    a = max(1, int(align))
    if p <= 1 or n <= 0 or (n % a) != 0:
        return [(0, n)]
    total_blocks = n // a
    if total_blocks < 2:
        return [(0, n)]
    eff_p = min(p, total_blocks)
    base_blk = total_blocks // eff_p
    rem_blk = total_blocks % eff_p
    slices: list[tuple[int, int]] = []
    cursor = 0
    for s in range(eff_p):
        blks = base_blk + (1 if s < rem_blk else 0)
        end = cursor + blks * a
        slices.append((cursor, end))
        cursor = end
    return slices


def encode_sharded_subgraph_attrs(
    parallel_mode: str,
    shard_input_indices: Sequence[Sequence[int]],
    shard_output_bindings: Sequence[Sequence[ShardOutputBinding]],
    *,
    batch_split_enable: bool = True,
    batch_split_max_chunk: int | None = None,
    strip_batch_enable: bool = True,
) -> dict[str, Any]:
    """Build canonical typed ONNX attribute dict for a multi-shard `LiteNPUSubgraph` node."""
    if parallel_mode not in VALID_SHARDED_PARALLEL_MODES:
        raise ValueError(f"Invalid sharded parallel_mode {parallel_mode!r}")
    num_shards = len(shard_input_indices)
    if num_shards < 2 or num_shards != len(shard_output_bindings):
        raise ValueError("Sharded LiteNPUSubgraph requires >= 2 shards with matching IO maps.")

    in_offsets: list[int] = [0]
    in_indices: list[int] = []
    for s_ins in shard_input_indices:
        in_indices.extend(int(i) for i in s_ins)
        in_offsets.append(len(in_indices))

    out_offsets: list[int] = [0]
    out_map: list[int] = []
    for s_outs in shard_output_bindings:
        for b in s_outs:
            out_map.extend(b.to_5tuple())
        out_offsets.append(len(out_map) // OUT_MAP_TUPLE_LEN)

    attrs: dict[str, Any] = {
        "parallel_mode": str(parallel_mode),
        "num_shards": int(num_shards),
        "batch_split_enable": 1 if batch_split_enable else 0,
        "strip_batch_enable": 1 if strip_batch_enable else 0,
        "shard_in_offsets": in_offsets,
        "shard_in_indices": in_indices,
        "shard_out_offsets": out_offsets,
        "shard_out_map": out_map,
    }
    if batch_split_max_chunk is not None:
        attrs["batch_split_max_chunk"] = int(batch_split_max_chunk)
    return attrs
