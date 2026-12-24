#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared helpers for `demo/app_common/llm/` (strict acyclic DAG, engine-neutral).

Depends only on `litenpu.adapters` (top-level public op-name constants),
`litenpu.adapters.parallel_policy`, `litenpu.common`,
`litenpu.compiler.plan_builder`, `litenpu.compiler.plan_schema`,
`litenpu.demo.app_common.llm.chat_common` (pure-Python chat template leaf),
`numpy`, and `onnx` — zero sibling imports from `export_llm_litenpu`,
`rewrite_onnx_llm_litenpu`, `run_ort_llm_litenpu`, `run_genai_litenpu`,
`chat_ort_litenpu`, or `chat_genai_litenpu`.
"""

from __future__ import annotations

from copy import deepcopy
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Sequence
import urllib.error
import urllib.request

import numpy as np
import onnx

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.parallel_policy import (
    MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
    OUT_MAP_SLICE_AXIS,
    OUT_MAP_WHOLE,
    PARALLEL_MODE_TENSOR_SHARD,
    ShardOutputBinding,
    encode_sharded_subgraph_attrs,
)
from litenpu.common import HardwareConfig
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from litenpu.demo.app_common.llm.chat_common import (
    ChatConfig,
    detect_chat_template,
)


DEFAULT_HF_ENDPOINT = "https://modelscope.cn/models"
UNIT_INPUT_SCALE = float(1.0 / 127.0)

SPECIAL_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "</s>",
)

CALIBRATION_PROMPTS: tuple[str, ...] = (
    "Explain how a CPU cache improves memory access latency in modern computers.",
    "Write a Python function that computes the Fibonacci sequence iteratively.",
    "What are the main differences between TCP and UDP networking protocols?",
    "Summarize the water cycle in three concise sentences.",
    "The capital of France is Paris, and the capital of Japan is Tokyo.",
    "In linear algebra, matrix multiplication combines rows and columns via dot products.",
    "Calculate 17 * 24 step by step and verify the final result.",
    "Briefly describe how neural network quantization reduces memory bandwidth.",
    "请用简洁的中文解释什么是人工智能以及它的常见应用场景。",
    "FPGA 硬件加速器通过流水线与并行计算提升神经网络推理效率。",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:",
    "Question: Why is the sky blue during a clear day? Answer: Rayleigh scattering",
)

_KNOWN_GENAI_MODEL_TYPES: dict[str, str] = {
    "llama": "llama",
    "llama3": "llama",
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "mistral": "mistral",
    "phi": "phi",
    "phi3": "phi3",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gpt2": "gpt2",
}


# --------------------------------------------------------------------------- #
# Shared Model Config & Hub Download Helper                                   #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LlmConfig:
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    bos_token_id: int | None
    eos_token_ids: tuple[int, ...]
    rope_scaling: dict[str, Any] | None = None

    @classmethod
    def from_hf_dict(cls, cfg: dict[str, Any], max_layers: int | None = None) -> LlmConfig:
        hidden = int(cfg["hidden_size"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg.get("num_key_value_heads", n_heads))
        head_dim = int(cfg.get("head_dim", hidden // n_heads))
        n_layers = int(cfg["num_hidden_layers"])
        if max_layers is not None and max_layers > 0:
            n_layers = min(n_layers, int(max_layers))
        raw_eos = cfg.get("eos_token_id", 2)
        if isinstance(raw_eos, list):
            eos_ids = tuple(int(x) for x in raw_eos)
        elif raw_eos is None:
            eos_ids = (2,)
        else:
            eos_ids = (int(raw_eos),)
        raw_bos = cfg.get("bos_token_id")
        bos_id = int(raw_bos) if raw_bos is not None else None
        raw_rs = cfg.get("rope_scaling")
        rope_scaling = dict(raw_rs) if isinstance(raw_rs, dict) else None
        return cls(
            model_type=str(cfg.get("model_type", "llama")),
            hidden_size=hidden,
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            vocab_size=int(cfg["vocab_size"]),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 4096)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            bos_token_id=bos_id,
            eos_token_ids=eos_ids,
            rope_scaling=rope_scaling,
        )


def download_hub_file(url: str, dst: Path, optional: bool = False) -> bool:
    """Download one file atomically with progress reporting for >10 MB artifacts."""
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LiteNPU-LLM-Exporter/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            done = 0
            last_pct = -10
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 10_000_000:
                    pct = int((done * 100) // total)
                    if pct >= last_pct + 20:
                        print(
                            f"  [download] {dst.name}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)",
                            flush=True,
                        )
                        last_pct = pct
        tmp.replace(dst)
        return True
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink()
        if optional and exc.code in (404, 403):
            return False
        raise


# --------------------------------------------------------------------------- #
# W4A8 Asymmetric Group Quantization & Pure-HW Island Compilation             #
# --------------------------------------------------------------------------- #

def quantize_w4_group_asym(
    w_nk: np.ndarray, block_size: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric per-group UINT4 quantization (`zp in [0..15]`) for `MatMulNBits`."""
    n_dim, k_dim = w_nk.shape
    if k_dim % block_size != 0:
        raise ValueError(f"Weight K={k_dim} must be divisible by block_size={block_size}.")
    n_blocks = k_dim // block_size
    w_grp = w_nk.reshape(n_dim, n_blocks, block_size).astype(np.float32)
    w_min = np.min(w_grp, axis=2)
    w_max = np.max(w_grp, axis=2)
    span = np.maximum(w_max - w_min, 1e-6)
    scales = (span / 15.0).astype(np.float32)
    zp = np.clip(np.round(-w_min / scales), 0.0, 15.0).astype(np.uint8)
    q = np.clip(np.round(w_grp / scales[:, :, None]) + zp[:, :, None], 0.0, 15.0).astype(np.uint8)
    pairs = q.reshape(n_dim, k_dim // 2, 2)
    packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)
    return (
        packed.reshape(n_dim, n_blocks, block_size // 2),
        scales.reshape(n_dim * n_blocks),
        zp.reshape(n_dim * n_blocks),
    )


def pack_ort_u4_zero_points(zp: np.ndarray, n_dim: int, n_blocks: int) -> np.ndarray:
    """Pack unpacked uint8 zero-points into 4-bit nibble pairs for ORT CPU `MatMulNBits`."""
    zp_2d = zp.reshape(n_dim, n_blocks).astype(np.uint8)
    if n_blocks % 2 != 0:
        zp_2d = np.pad(zp_2d, ((0, 0), (0, 1)), constant_values=0)
    return np.ascontiguousarray((zp_2d[:, 0::2] | (zp_2d[:, 1::2] << 4)).astype(np.uint8))


def dequant_w4_group_asym(
    b_pack: np.ndarray, scales: np.ndarray, zp: np.ndarray, n_dim: int, k_dim: int, block_size: int = 32
) -> np.ndarray:
    """Dequantize packed UINT4 per-group weights back to float32 `[N, K]`."""
    n_blocks = k_dim // block_size
    raw = b_pack.reshape(n_dim, k_dim // 2)
    lo = (raw & 0x0F).astype(np.float32)
    hi = ((raw >> 4) & 0x0F).astype(np.float32)
    q = np.stack([lo, hi], axis=2).reshape(n_dim, n_blocks, block_size)
    sc = scales.reshape(n_dim, n_blocks, 1)
    zv = zp.reshape(n_dim, n_blocks, 1).astype(np.float32)
    return ((q - zv) * sc).reshape(n_dim, k_dim)


def unit_output_scale(arr: np.ndarray) -> float:
    """Calibrate symmetric INT8 output scale for unit-normalized linear output."""
    abs_v = np.abs(arr.astype(np.float32)).reshape(-1)
    if abs_v.size == 0:
        return 1e-3
    p9995 = float(np.percentile(abs_v, 99.95))
    vmax = float(np.max(abs_v))
    clip_v = min(vmax, max(p9995 * 1.15, vmax * 0.85))
    return max(clip_v / 127.0, 1e-6)


def assert_pure_hw_package(res: pb.V6CompileResult, label: str) -> dict[str, int]:
    """Assert 100% HW_ACCELERATED compilation and extract compact v6 package stats."""
    non_hw = [s for s in res.plan.steps if int(s.kind) != int(ps.StepKind.COMPUTE_HW)]
    if non_hw:
        raise RuntimeError(
            f"Compiled island '{label}' contains {len(non_hw)} non-HW step(s); "
            f"expected 100% HW_ACCELERATED."
        )
    # Fixed v6 ABI buffer slots: slot[1]=WEIGHTS, slot[2]=EPILOGUE (see spec/plan_contract.json).
    w_bytes = int(res.plan.buffers[1].size) if len(res.plan.buffers) > 1 else 0
    e_bytes = int(res.plan.buffers[2].size) if len(res.plan.buffers) > 2 else 0
    return {
        "steps": len(res.plan.steps),
        "templates": int(res.stats.template_count),
        "relocs": int(res.stats.reloc_count),
        "pkg_bytes": len(res.pkg_bytes),
        "vram_1x_bytes": w_bytes + e_bytes,
    }


def compile_island_worker(
    args: tuple[bytes, HardwareConfig, str, str],
) -> dict[str, int]:
    """Process-pool worker compiling one ONNX island into a validated v6 `.pkg.bin`."""
    onnx_bytes, hw_cfg, out_path_str, label = args
    model = onnx.load_from_string(onnx_bytes)
    res = pb.compile_onnx_to_v6_package(
        model, hw_config=hw_cfg, output_pkg_path=out_path_str
    )
    return assert_pure_hw_package(res, label)


def load_hf_tokenizer(tokenizer_json: Path | str) -> Any:
    """Load a HuggingFace Rust `tokenizer.json` with a clear dependency error message."""
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python dependency 'tokenizers'; install via 'pip install tokenizers'."
        ) from exc

    tok = Tokenizer.from_file(str(tokenizer_json))
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    return tok


def make_llm_policy_signal_model() -> onnx.ModelProto:
    """Build a minimal in-memory ONNX LLM signal stub for `resolve_parallel_profile()` `auto_rules`."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("MatMulNBits", ["x", "w", "s"], ["y"], domain="com.microsoft")],
        "llm_policy_signal",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1]),
            helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, [1, 1, 0, 1]),
        ],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 1]),
            helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, [1, 1, 1, 1]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])


def build_llm_island_subgraph_attrs(
    shard_files: Sequence[tuple[str, str]],
    shard_bindings: Sequence[Sequence[ShardOutputBinding]],
    *,
    strip_batch_enable: bool = True,
    batch_split_max_chunk: int = MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
) -> dict[str, Any]:
    """Build canonical `LiteNPUSubgraph` node attributes for a 1-shard or N-shard W4A8 island."""
    if len(shard_files) == 1:
        m1_file, mp_file = shard_files[0]
        attrs: dict[str, Any] = {
            "fallback_policy": "disabled",
            "litenpu_pkg_path": str(m1_file),
            "strip_batch_enable": 1 if strip_batch_enable else 0,
            "batch_split_max_chunk": int(batch_split_max_chunk),
        }
        if mp_file:
            attrs["litenpu_pkg_prefill_path"] = str(mp_file)
        return attrs

    attrs = {"fallback_policy": "disabled"}
    for s_i, (m1_file, mp_file) in enumerate(shard_files):
        attrs[f"shard_{s_i}_pkg_path"] = str(m1_file)
        if mp_file:
            attrs[f"shard_{s_i}_prefill_path"] = str(mp_file)
    attrs.update(
        encode_sharded_subgraph_attrs(
            PARALLEL_MODE_TENSOR_SHARD,
            [[0] for _ in shard_files],
            shard_bindings,
            batch_split_enable=False,
            batch_split_max_chunk=int(batch_split_max_chunk),
            strip_batch_enable=strip_batch_enable,
        )
    )
    return attrs


def compile_planned_w4_islands_batch(
    islands: Sequence[tuple[str, str, int, list[W4ProjectionSpec]]],
    *,
    pkgs_dir: Path,
    hw_cfg: HardwareConfig,
    par_prof: Any,
    prefill_m: int,
    pool: Any = None,
) -> list[dict[str, Any]]:
    """Plan shards, compile `{M=1, M=prefill_m}` v6 packages, and assemble attrs/manifests.

    Each entry in `islands` is `(island_key, file_stem, in_dim, projs_packed)`.
    Shared by both `export_llm_litenpu.py` and `rewrite_onnx_llm_litenpu.py`.
    """
    shard_target = par_prof.tensor_shard_max_shards if par_prof.tensor_shard_enabled else 1
    strip_batch_enable = bool(par_prof.row_strip_enabled and par_prof.row_strip_batch_across_cores)

    raw_jobs: list[tuple[bytes, HardwareConfig, str, str]] = []
    planned: list[tuple[str, list[tuple[str, str, list[ShardOutputBinding], int]]]] = []
    for island_key, file_stem, in_d, projs_packed in islands:
        shard_specs = plan_llm_w4_island_shards(
            projs_packed,
            tile_n=hw_cfg.tile_n,
            num_shards=shard_target,
            min_out_channels=par_prof.tensor_shard_min_out_channels,
            min_macs=par_prof.tensor_shard_min_macs,
            prefer_sibling_split=par_prof.tensor_shard_prefer_sibling_split,
        )
        shard_entries: list[tuple[str, str, list[ShardOutputBinding], int]] = []
        if len(shard_specs) == 1:
            m1_file = f"{file_stem}_m1.pkg.bin"
            mp_file = f"{file_stem}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
            m1_idx = len(raw_jobs)
            m1_onnx = build_prepacked_w4_island_onnx(1, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m1")
            raw_jobs.append((m1_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / m1_file), m1_file))
            if prefill_m > 1:
                mp_onnx = build_prepacked_w4_island_onnx(
                    prefill_m, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m{prefill_m}"
                )
                raw_jobs.append((mp_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / mp_file), mp_file))
            shard_entries.append((m1_file, mp_file, shard_specs[0][1], m1_idx))
        else:
            for s_i, (s_projs, s_binds) in enumerate(shard_specs):
                m1_file = f"{file_stem}_s{s_i}_m1.pkg.bin"
                mp_file = f"{file_stem}_s{s_i}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                m1_idx = len(raw_jobs)
                m1_onnx = build_prepacked_w4_island_onnx(
                    1, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m1"
                )
                raw_jobs.append((m1_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / m1_file), m1_file))
                if prefill_m > 1:
                    mp_onnx = build_prepacked_w4_island_onnx(
                        prefill_m, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m{prefill_m}"
                    )
                    raw_jobs.append((mp_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / mp_file), mp_file))
                shard_entries.append((m1_file, mp_file, s_binds, m1_idx))
        planned.append((island_key, shard_entries))

    if pool is not None:
        futs = [pool.submit(compile_island_worker, j) for j in raw_jobs]
        res_list = [f.result() for f in futs]
    else:
        res_list = [
            assert_pure_hw_package(
                pb.compile_onnx_to_v6_package(onnx.load_from_string(mb), hw_config=hc, output_pkg_path=p),
                lbl,
            )
            for mb, hc, p, lbl in raw_jobs
        ]

    compiled_out: list[dict[str, Any]] = []
    for island_key, shard_entries in planned:
        shard_files = [(m1_f, mp_f) for m1_f, mp_f, _b, _idx in shard_entries]
        shard_binds = [s_b for _m1, _mp, s_b, _idx in shard_entries]
        attrs = build_llm_island_subgraph_attrs(
            shard_files,
            shard_binds,
            strip_batch_enable=strip_batch_enable,
            batch_split_max_chunk=int(par_prof.batch_split_max_chunk),
        )
        if len(shard_entries) == 1:
            m1_file, mp_file, _binds, m1_idx = shard_entries[0]
            st_m1 = res_list[m1_idx]
            compiled_out.append({
                "key": island_key,
                "attrs": attrs,
                "m1_file": m1_file,
                "prefill_file": mp_file,
                "m1_stats": st_m1,
                "shards_manifest": None,
                "num_shards": 1,
                "vram_1x_bytes": int(st_m1["vram_1x_bytes"]),
                "steps": int(st_m1["steps"]),
            })
        else:
            shards_manifest: list[dict[str, Any]] = []
            isl_vram = 0
            isl_steps = 0
            for s_i, (m1_file, mp_file, s_binds, m1_idx) in enumerate(shard_entries):
                st_m1 = res_list[m1_idx]
                isl_vram += int(st_m1["vram_1x_bytes"])
                isl_steps += int(st_m1["steps"])
                shards_manifest.append({
                    "shard": s_i,
                    "m1_pkg": m1_file,
                    "prefill_pkg": mp_file,
                    "out_bindings": [
                        {
                            "node_out_idx": b.node_out_idx,
                            "map_mode": b.map_mode,
                            "axis": b.axis,
                            "slice_offset": b.slice_offset,
                            "slice_extent": b.slice_extent,
                        }
                        for b in s_binds
                    ],
                    "m1_stats": st_m1,
                })
            compiled_out.append({
                "key": island_key,
                "attrs": attrs,
                "m1_file": "",
                "prefill_file": "",
                "m1_stats": {"steps": isl_steps, "vram_1x_bytes": isl_vram},
                "shards_manifest": shards_manifest,
                "num_shards": len(shard_entries),
                "vram_1x_bytes": isl_vram,
                "steps": isl_steps,
            })
    return compiled_out


# --------------------------------------------------------------------------- #
# Prepacked W4A8 Island Builder & Multi-Core Tile-Aligned Projection Sharding #
# --------------------------------------------------------------------------- #

W4ProjectionSpec = tuple[str, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, float]


def build_prepacked_w4_island_onnx(
    m_rows: int,
    in_dim: int,
    projections: list[W4ProjectionSpec],
    *,
    graph_name: str = "linear_w4_rewrite",
) -> onnx.ModelProto:
    """Build a pure-linear 1-homogeneous W4A8 `MatMulNBits` island from prepacked weights.

    Each projection tuple is `(out_name, b_pack_u8, scales_f32, zp_or_None, n_dim, k_dim, block_size, out_scale_f32)`.
    """
    from onnx import TensorProto, helper, numpy_helper

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array(UNIT_INPUT_SCALE, dtype=np.float32), "u_in_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "u_in_zp"),
    ]
    nodes.append(helper.make_node("QuantizeLinear", ["u", "u_in_sc", "u_in_zp"], ["u_q"]))
    nodes.append(helper.make_node("DequantizeLinear", ["u_q", "u_in_sc", "u_in_zp"], ["u_dq"]))

    out_infos: list[onnx.ValueInfoProto] = []
    for out_name, b_pack, scales, zp_opt, n_dim, k_dim, bs, out_scale in projections:
        if k_dim != int(in_dim):
            raise ValueError(f"Projection '{out_name}' K={k_dim} != in_dim={in_dim}.")
        inits.extend([
            numpy_helper.from_array(np.ascontiguousarray(b_pack, dtype=np.uint8), f"{out_name}_B"),
            numpy_helper.from_array(np.ascontiguousarray(scales, dtype=np.float32), f"{out_name}_S"),
            numpy_helper.from_array(np.array(float(out_scale), dtype=np.float32), f"{out_name}_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), f"{out_name}_zp"),
        ])
        mm_inputs = ["u_dq", f"{out_name}_B", f"{out_name}_S"]
        if zp_opt is not None:
            inits.append(numpy_helper.from_array(np.ascontiguousarray(zp_opt, dtype=np.uint8), f"{out_name}_Z"))
            mm_inputs.append(f"{out_name}_Z")
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                mm_inputs,
                [f"{out_name}_mm"],
                name=f"{out_name}_proj",
                domain="com.microsoft",
                K=int(k_dim),
                N=int(n_dim),
                bits=4,
                block_size=int(bs),
            )
        )
        nodes.append(
            helper.make_node("QuantizeLinear", [f"{out_name}_mm", f"{out_name}_sc", f"{out_name}_zp"], [f"{out_name}_q"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", [f"{out_name}_q", f"{out_name}_sc", f"{out_name}_zp"], [out_name])
        )
        out_infos.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [m_rows, int(n_dim)]))

    graph = helper.make_graph(
        nodes,
        graph_name,
        [helper.make_tensor_value_info("u", TensorProto.FLOAT, [m_rows, int(in_dim)])],
        out_infos,
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )


def plan_llm_w4_island_shards(
    projections: list[W4ProjectionSpec],
    *,
    tile_n: int,
    num_shards: int,
    min_out_channels: int,
    min_macs: int,
    prefer_sibling_split: bool = True,
) -> list[tuple[list[W4ProjectionSpec], list[ShardOutputBinding]]]:
    """Partition prepacked W4A8 island projections across `<= num_shards` cores at 0-ULP & 1x VRAM.

    Guarantees:
      * Exact 1.0x total weight VRAM (every output channel belongs to exactly one shard).
      * Zero re-quantization loss (slices prepacked `(b_pack, scales, zp)` along `N` while
        preserving identical scalar `out_scale`).
      * Every local slice offset is aligned to `tile_n` (`hw_cfg.tile_n`), delivering bit-exact
        0-ULP equality with the unsharded single-core island.
      * Sibling-projection islands (e.g. `gate_proj` + `up_proj` on 2 cores) assign 1 whole
        projection per shard (`OUT_MAP_WHOLE`) for 100% zero-copy on both Prefill and Decode.
    """
    if not projections:
        return []
    unsharded = [(list(projections), [ShardOutputBinding(j, OUT_MAP_WHOLE) for j in range(len(projections))])]
    p_req = int(num_shards)
    if p_req <= 1:
        return unsharded

    n_dims = [int(p[4]) for p in projections]
    total_n = sum(n_dims)
    k_dim = int(projections[0][5])
    if total_n < int(min_out_channels) or (total_n * k_dim) < int(min_macs):
        return unsharded

    # Fast zero-copy sibling split (e.g., gate_proj || up_proj on 2 cores).
    if (
        prefer_sibling_split
        and len(projections) == p_req
        and min(n_dims) > 0
        and float(max(n_dims)) <= 1.25 * float(min(n_dims))
    ):
        return [
            ([projections[s]], [ShardOutputBinding(s, OUT_MAP_WHOLE)])
            for s in range(len(projections))
        ]

    # Tile-N aligned output-channel chunk partitioning across single or multi-output islands.
    step = max(1, int(tile_n))
    chunks: list[tuple[int, int, int]] = []
    for j, proj in enumerate(projections):
        n_j = int(proj[4])
        for c0 in range(0, n_j, step):
            chunks.append((j, c0, min(c0 + step, n_j)))

    if len(chunks) < 2:
        return unsharded

    eff_shards = min(p_req, len(chunks))
    base = len(chunks) // eff_shards
    rem = len(chunks) % eff_shards

    shard_specs: list[tuple[list[W4ProjectionSpec], list[ShardOutputBinding]]] = []
    cursor = 0
    for s in range(eff_shards):
        cnt = base + (1 if s < rem else 0)
        s_chunks = chunks[cursor : cursor + cnt]
        cursor += cnt

        # Merge contiguous chunks belonging to the same projection `j`.
        merged_spans: list[tuple[int, int, int]] = []
        for j, c0, c1 in s_chunks:
            if merged_spans and merged_spans[-1][0] == j and merged_spans[-1][2] == c0:
                merged_spans[-1] = (j, merged_spans[-1][1], c1)
            else:
                merged_spans.append((j, c0, c1))

        s_projs: list[W4ProjectionSpec] = []
        s_binds: list[ShardOutputBinding] = []
        for j, c0, c1 in merged_spans:
            o_name, b_pack, scales, zp_opt, n_j, k_j, bs, osc = projections[j]
            if c0 == 0 and c1 == n_j:
                s_projs.append(projections[j])
                s_binds.append(ShardOutputBinding(j, OUT_MAP_WHOLE))
            else:
                sub_n = c1 - c0
                n_blocks = k_j // bs
                b_sub = np.ascontiguousarray(
                    np.asarray(b_pack, dtype=np.uint8).reshape(n_j, n_blocks, bs // 2)[c0:c1]
                )
                s_sub = np.ascontiguousarray(
                    np.asarray(scales, dtype=np.float32).reshape(n_j, n_blocks)[c0:c1].reshape(-1)
                )
                if zp_opt is None:
                    z_sub: np.ndarray | None = None
                else:
                    z_arr = np.asarray(zp_opt, dtype=np.uint8)
                    z_2d = np.ascontiguousarray(z_arr.reshape(n_j, -1)[c0:c1])
                    z_sub = z_2d.reshape(-1) if z_arr.ndim == 1 else z_2d
                s_projs.append((f"{o_name}_s{s}", b_sub, s_sub, z_sub, sub_n, k_j, bs, osc))
                s_binds.append(
                    ShardOutputBinding(
                        node_out_idx=j,
                        map_mode=OUT_MAP_SLICE_AXIS,
                        axis=-1,
                        slice_offset=c0,
                        slice_extent=sub_n,
                    )
                )
        shard_specs.append((s_projs, s_binds))

    return shard_specs


# --------------------------------------------------------------------------- #
# Portable `genai_config.json` Synthesis & Normalization                      #
# --------------------------------------------------------------------------- #

def build_genai_config_dict(
    onnx_path: Path,
    llm_cfg: dict[str, Any],
    existing_genai_cfg: dict[str, Any] | None = None,
    *,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Build or normalize a portable `genai_config.json` dict matching `model.onnx` IO.

    When `existing_genai_cfg` already defines `model.decoder.inputs` or `outputs`
    (e.g., upstream `onnxruntime-genai` models with packed KV / `seqlens_k` /
    `past_present_share_buffer`), those mappings are preserved intact while
    `filename` is normalized and any machine-local `custom_ops_library` path is
    removed so the on-disk JSON stays 100% portable.
    """
    m = onnx.load(str(onnx_path), load_external_data=False)
    in_names = [i.name for i in m.graph.input]
    out_names = [o.name for o in m.graph.output]
    in_set = set(in_names)

    past_key_fmt = "past_key_values.%d.key"
    past_val_fmt = "past_key_values.%d.value"
    pres_key_fmt = "present.%d.key"
    pres_val_fmt = "present.%d.value"
    for nm in in_names:
        if "past" in nm and "0" in nm and (
            nm.endswith(".key") or nm.endswith("_key")
            or ("key" in nm and not nm.endswith("value") and not nm.endswith("values"))
        ):
            past_key_fmt = nm.replace("0", "%d", 1)
            break
    for nm in in_names:
        if "past" in nm and "0" in nm and (
            nm.endswith(".value") or nm.endswith("_value") or nm.endswith(".val")
        ):
            past_val_fmt = nm.replace("0", "%d", 1)
            break
    for nm in out_names:
        if "present" in nm and "0" in nm and (
            nm.endswith(".key") or nm.endswith("_key")
            or ("key" in nm and not nm.endswith("value"))
        ):
            pres_key_fmt = nm.replace("0", "%d", 1)
            break
    for nm in out_names:
        if "present" in nm and "0" in nm and (
            nm.endswith(".value") or nm.endswith("_value") or nm.endswith(".val")
        ):
            pres_val_fmt = nm.replace("0", "%d", 1)
            break

    inputs_cfg: dict[str, str] = {
        "input_ids": "input_ids",
        "past_key_names": past_key_fmt,
        "past_value_names": past_val_fmt,
    }
    if "attention_mask" in in_set:
        inputs_cfg["attention_mask"] = "attention_mask"
    if "position_ids" in in_set:
        inputs_cfg["position_ids"] = "position_ids"

    logits_name = "logits" if "logits" in out_names else out_names[0]
    outputs_cfg: dict[str, str] = {
        "logits": logits_name,
        "present_key_names": pres_key_fmt,
        "present_value_names": pres_val_fmt,
    }

    if existing_genai_cfg is not None:
        cfg = deepcopy(existing_genai_cfg)
        model_sec = cfg.setdefault("model", {})
        dec_sec = model_sec.setdefault("decoder", {})
        dec_sec["filename"] = onnx_path.name
        sess_opts = dec_sec.setdefault("session_options", {})
        sess_opts.pop("custom_ops_library", None)
        sess_opts.setdefault("log_id", "onnxruntime-genai")
        sess_opts.setdefault("provider_options", [])
        if not dec_sec.get("inputs"):
            dec_sec["inputs"] = inputs_cfg
        if not dec_sec.get("outputs"):
            dec_sec["outputs"] = outputs_cfg
        if max_seq_len is not None and max_seq_len > 0:
            cur_ctx = int(model_sec.get("context_length", max_seq_len))
            clamped_ctx = min(cur_ctx, int(max_seq_len))
            model_sec["context_length"] = clamped_ctx
            search_sec = cfg.get("search")
            if isinstance(search_sec, dict) and search_sec.get("max_length") is not None:
                search_sec["max_length"] = min(int(search_sec["max_length"]), clamped_ctx)
        return cfg

    raw_type = str(llm_cfg.get("model_type", "llama")).lower()
    genai_type = _KNOWN_GENAI_MODEL_TYPES.get(raw_type, "llama")
    raw_eos = llm_cfg.get("eos_token_ids", [2])
    eos_set: set[int] = set(int(x) for x in raw_eos) if isinstance(raw_eos, (list, tuple)) else {int(raw_eos)}
    tok_json = onnx_path.parent / "tokenizer.json"
    if tok_json.is_file():
        try:
            tok = load_hf_tokenizer(tok_json)
            for sp in SPECIAL_STOP_TOKENS:
                tid = tok.token_to_id(sp)
                if tid is not None:
                    eos_set.add(int(tid))
        except Exception:
            pass
    eos_list = sorted(eos_set)
    bos_id = int(llm_cfg["bos_token_id"]) if llm_cfg.get("bos_token_id") is not None else eos_list[0]
    pad_id = eos_list[0]
    ctx_len = int(llm_cfg.get("max_position_embeddings", 4096))
    if max_seq_len is not None and max_seq_len > 0:
        ctx_len = min(ctx_len, int(max_seq_len))

    return {
        "model": {
            "bos_token_id": bos_id,
            "context_length": ctx_len,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [],
                },
                "filename": onnx_path.name,
                "head_size": int(llm_cfg["head_dim"]),
                "hidden_size": int(llm_cfg["hidden_size"]),
                "inputs": inputs_cfg,
                "outputs": outputs_cfg,
                "num_attention_heads": int(llm_cfg["num_attention_heads"]),
                "num_hidden_layers": int(llm_cfg["num_hidden_layers"]),
                "num_key_value_heads": int(llm_cfg["num_key_value_heads"]),
            },
            "eos_token_id": eos_list if len(eos_list) > 1 else eos_list[0],
            "pad_token_id": pad_id,
            "type": genai_type,
            "vocab_size": int(llm_cfg["vocab_size"]),
        },
        "search": {
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": 1.0,
            "max_length": min(ctx_len, 4096),
            "min_length": 0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": False,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.9,
        },
    }


# --------------------------------------------------------------------------- #
# Public `liblitenpu.so` Telemetry, Prompt Template & 0-ULP Parity Helpers    #
# --------------------------------------------------------------------------- #

class _LitenpuDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint8),
        ("address_bits", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 6),
        ("mem_total_bytes", ctypes.c_uint64),
        ("mem_free_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("name", ctypes.c_char * 32),
    ]


class _LitenpuDeviceStats(ctypes.Structure):
    _fields_ = [
        ("num_cores", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("submitted_jobs", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("peak_qdepth", ctypes.c_uint32),
        ("total_hw_cycles", ctypes.c_uint64),
        ("total_stall_cycles", ctypes.c_uint64),
        ("per_core_completed", ctypes.c_uint64 * 8),
    ]


def query_device_telemetry(lib_so: Path, uri: str) -> dict[str, Any] | None:
    """Query live VRAM and per-core job telemetry through public `liblitenpu.so`."""
    if not lib_so.is_file() or uri.startswith("mock://"):
        return None
    try:
        lib = ctypes.CDLL(str(lib_so))
        lib.litenpu_open_uri.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.litenpu_open_uri.restype = ctypes.c_int
        lib.litenpu_close.argtypes = [ctypes.c_void_p]
        lib.litenpu_get_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuDeviceInfo)]
        lib.litenpu_get_device_info.restype = ctypes.c_int
        lib.litenpu_get_device_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuDeviceStats)]
        lib.litenpu_get_device_stats.restype = ctypes.c_int

        dev = ctypes.c_void_p()
        if lib.litenpu_open_uri(uri.encode("utf-8"), None, ctypes.byref(dev)) != 0 or not dev:
            return None
        try:
            info = _LitenpuDeviceInfo()
            stats = _LitenpuDeviceStats()
            lib.litenpu_get_device_info(dev, ctypes.byref(info))
            lib.litenpu_get_device_stats(dev, ctypes.byref(stats))
            return {
                "name": info.name.decode("utf-8", errors="replace"),
                "num_cores": int(info.num_cores),
                "mem_total_bytes": int(info.mem_total_bytes),
                "mem_free_bytes": int(info.mem_free_bytes),
                "mem_used_bytes": int(info.mem_total_bytes - info.mem_free_bytes),
                "completed_jobs": int(stats.completed_jobs),
                "failed_jobs": int(stats.failed_jobs),
                "total_hw_cycles": int(stats.total_hw_cycles),
                "per_core_completed": [int(stats.per_core_completed[c]) for c in range(int(info.num_cores))],
            }
        finally:
            lib.litenpu_close(dev)
    except Exception:
        return None


def format_chat_prompt(prompt: str, bundle_dir: Path, raw_prompt: bool = False) -> str:
    """Format a single-turn chat prompt using the shared `chat_common` template protocol."""
    if raw_prompt:
        return prompt
    spec = detect_chat_template(Path(bundle_dir))
    if spec.family == "plain":
        return prompt
    return spec.format_first_turn(ChatConfig.system_prompt, prompt)


def verify_bundle_hw_parity(
    bundle_dir: Path,
    plugin_so: Path,
    hw_dir: Path | None,
    uri: str,
    max_layers_check: int = 2,
    seq_lens: tuple[int, ...] = (1, 35),
) -> dict[str, Any]:
    """Verify 0-ULP bit-exact parity between live ORT `LiteNPUSubgraph` and `GoldenTileEmulator`."""
    from onnx import TensorProto, helper
    import onnxruntime as ort

    from litenpu.common import HWFeature, load_hw_config_from_dir
    from litenpu.compiler.emulator import GoldenTileEmulator

    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))
    if hw_dir is not None:
        hw_cfg = load_hw_config_from_dir(hw_dir)
    else:
        g = manifest["hw_geometry"]
        hw_cfg = HardwareConfig(
            tile_m=int(g["tile_m"]),
            tile_n=int(g["tile_n"]),
            tile_k=int(g["tile_k"]),
            simd_k=int(g["simd_k"]),
            lanes_n=int(g["lanes_n"]),
            dma_bus_width=int(g["dma_bus_width"]),
            onchip_arena_bytes=int(g["onchip_arena_bytes"]),
            features=HWFeature(int(g["feature_mask"])),
        )

    pkgs_dir = bundle_dir / "pkgs"
    unit_in_scale = float(UNIT_INPUT_SCALE)

    # Build unified list of `(label, m1_pkg, prefill_pkg, shards_meta, in_dim, [(out_name, out_dim, out_scale)])`.
    probe_islands: list[
        tuple[str, str, str, list[dict[str, Any]] | None, int, list[tuple[str, int, float]]]
    ] = []
    if "islands" in manifest:
        n_check = min(len(manifest["islands"]), max(1, int(max_layers_check) * 4))
        n_layers = min(int(manifest["llm_config"]["num_hidden_layers"]), int(max_layers_check))
        for rec in manifest["islands"][:n_check]:
            shards_rec = rec.get("shards") if int(rec.get("num_shards", 1)) >= 2 else None
            probe_islands.append((
                str(rec["name"]),
                str(rec.get("m1_pkg", "")),
                str(rec.get("prefill_pkg", "")),
                shards_rec,
                int(rec["in_dim"]),
                [(str(o["name"]), int(o["out_dim"]), float(o["out_scale"])) for o in rec["outputs"]],
            ))
    else:
        lcfg = manifest["llm_config"]
        d_model = int(lcfg["hidden_size"])
        d_ffn = int(lcfg["intermediate_size"])
        q_dim = int(lcfg["num_attention_heads"]) * int(lcfg["head_dim"])
        kv_dim = int(lcfg["num_key_value_heads"]) * int(lcfg["head_dim"])
        n_layers = min(int(lcfg["num_hidden_layers"]), max_layers_check)
        prefill_m = int(manifest.get("prefill_m", 32))
        for i in range(n_layers):
            layer_rec = manifest["layers"][i]
            sc = layer_rec["out_scales"]
            layer_shards = layer_rec.get("islands_shards", {})
            for iname, in_d, outs_meta in (
                ("qkv", d_model, [("q", q_dim, sc["q"]), ("k", kv_dim, sc["k"]), ("v", kv_dim, sc["v"])]),
                ("o", q_dim, [("o", d_model, sc["o"])]),
                ("gate_up", d_model, [("gate", d_ffn, sc["gate"]), ("up", d_ffn, sc["up"])]),
                ("down", d_ffn, [("down", d_model, sc["down"])]),
            ):
                shards_rec = layer_shards.get(iname)
                if shards_rec and len(shards_rec) >= 2:
                    probe_islands.append((f"l{i}_{iname}", "", "", shards_rec, in_d, outs_meta))
                else:
                    m1_name = f"layer_{i:02d}_{iname}_m1.pkg.bin"
                    mp_name = f"layer_{i:02d}_{iname}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                    probe_islands.append((f"l{i}_{iname}", m1_name, mp_name, None, in_d, outs_meta))

    prev_uri = os.environ.get("LITENPU_DEVICE_URI")
    prev_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
    os.environ["LITENPU_DEVICE_URI"] = uri
    os.environ["LITENPU_ORT_PKG_DIR"] = str(pkgs_dir)
    checked = 0
    max_diff_all = 0.0
    rng = np.random.default_rng(999)

    try:
        for label, m1_name, mp_name, shards_rec, in_d, outs_meta in probe_islands:
            if shards_rec is not None and len(shards_rec) >= 2:
                shard_files = [(str(s_info["m1_pkg"]), str(s_info.get("prefill_pkg") or "")) for s_info in shards_rec]
                all_binds = [
                    [
                        ShardOutputBinding(
                            node_out_idx=int(b["node_out_idx"]),
                            map_mode=int(b["map_mode"]),
                            axis=int(b["axis"]),
                            slice_offset=int(b["slice_offset"]),
                            slice_extent=int(b["slice_extent"]),
                        )
                        for b in s_info["out_bindings"]
                    ]
                    for s_info in shards_rec
                ]
                attrs = build_llm_island_subgraph_attrs(shard_files, all_binds, strip_batch_enable=True)
            else:
                attrs = build_llm_island_subgraph_attrs([(m1_name, mp_name)], [[]], strip_batch_enable=True)

            out_names = [om[0] for om in outs_meta]
            probe_g = helper.make_graph(
                [helper.make_node(LITENPU_CUSTOM_OP_NAME, ["u"], out_names, domain=LITENPU_CUSTOM_OP_DOMAIN, **attrs)],
                f"parity_{label}",
                [helper.make_tensor_value_info("u", TensorProto.FLOAT, ["B", "S", in_d])],
                [helper.make_tensor_value_info(n, TensorProto.FLOAT, ["B", "S", od]) for n, od, _ in outs_meta],
            )
            probe_m = helper.make_model(
                probe_g,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
                ir_version=8,
            )
            so = ort.SessionOptions()
            so.register_custom_ops_library(str(plugin_so))
            sess = ort.InferenceSession(probe_m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])

            if shards_rec is not None and len(shards_rec) >= 2:
                shard_emus = [
                    GoldenTileEmulator(str(pkgs_dir / str(s_info["m1_pkg"])), hw_config=hw_cfg)
                    for s_info in shards_rec
                ]
                for seq_len in seq_lens:
                    uq_all = rng.integers(-127, 128, size=(1, seq_len, in_d), dtype=np.int8)
                    u = uq_all.astype(np.float32) * np.float32(unit_in_scale)
                    got_list = sess.run(None, {"u": u})
                    for r in range(seq_len):
                        uq = uq_all[0, r : r + 1]
                        for s_i, s_info in enumerate(shards_rec):
                            ref_list = list(shard_emus[s_i].run_multi([uq]).values())
                            for local_j, b in enumerate(s_info["out_bindings"]):
                                oi = int(b["node_out_idx"])
                                _, od, osc = outs_meta[oi]
                                if int(b["map_mode"]) == OUT_MAP_WHOLE:
                                    y_ref = ref_list[local_j].reshape(1, od).astype(np.float32) * np.float32(osc)
                                    got_slice = got_list[oi][0, r : r + 1]
                                else:
                                    c0 = int(b["slice_offset"])
                                    ext = int(b["slice_extent"])
                                    y_ref = ref_list[local_j].reshape(1, ext).astype(np.float32) * np.float32(osc)
                                    got_slice = got_list[oi][0, r : r + 1, c0 : c0 + ext]
                                diff = float(np.max(np.abs(got_slice - y_ref)))
                                max_diff_all = max(max_diff_all, diff)
                                if diff > 0.0:
                                    raise AssertionError(
                                        f"Sharded island {label} shard={s_i} out={oi} seq_len={seq_len} row={r} mismatch: diff={diff}"
                                    )
                    checked += 1
            else:
                emu = GoldenTileEmulator(str(pkgs_dir / m1_name), hw_config=hw_cfg)
                for seq_len in seq_lens:
                    # Sample exact INT8-grid FP32 inputs so FP32->INT8 rounding has zero
                    # half-tie ambiguity between Python float64 and C float32 quantization.
                    uq_all = rng.integers(-127, 128, size=(1, seq_len, in_d), dtype=np.int8)
                    u = uq_all.astype(np.float32) * np.float32(unit_in_scale)
                    got_list = sess.run(None, {"u": u})
                    for r in range(seq_len):
                        uq = uq_all[0, r : r + 1]
                        ref_list = list(emu.run_multi([uq]).values())
                        for j, (_, od, osc) in enumerate(outs_meta):
                            y_ref = ref_list[j].reshape(1, od).astype(np.float32) * np.float32(osc)
                            diff = float(np.max(np.abs(got_list[j][0, r : r + 1] - y_ref)))
                            max_diff_all = max(max_diff_all, diff)
                            if diff > 0.0:
                                raise AssertionError(
                                    f"Island {label} out={j} seq_len={seq_len} row={r} mismatch: diff={diff}"
                                )
                    checked += 1
            del sess
    finally:
        if prev_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = prev_uri
        if prev_pkg_dir is None:
            os.environ.pop("LITENPU_ORT_PKG_DIR", None)
        else:
            os.environ["LITENPU_ORT_PKG_DIR"] = prev_pkg_dir

    return {
        "layers_checked": n_layers,
        "cases_checked": checked,
        "max_abs_diff": max_diff_all,
        "verdict": "PASS (0-ULP)" if max_diff_all == 0.0 else "FAIL",
    }
